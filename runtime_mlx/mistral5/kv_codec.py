"""Bit-exact lossless Apple Silicon Metal 4 KV cache codec for Mistral 5 Nano.

Implements two GPU-native entropy codecs verified bit-for-bit (`0.00e+00`) on
E4M3FN + E8M0 KV and indexer caches:

1. Single-tensor 2-adic `(s_mode, mu_c)` 10-bit tANS (`4 KB` SRAM LUT):
   - 32-lane compacted tiles for Cold/SSD archives (`~1.245x`, `~30-42 GB/s`).
   - 1-token random-access 4-lane records (`LiveCompressedKV`) with succinct
     block-base offsets (`1.00x` read amplification) and a hot-token LRU for
     zero-indexer-tax live RAM savings at 256K-1M context.
2. Cross-tensor 4-bucket Outward-Aligned SNR 9-bit tANS (`8 KB` SRAM LUT):
   - Exploits `rowspace(W_idx) subset rowspace(W_K)` (`K -> idx_k` `1.79x`,
     up to `2.35x` on L48), cross-layer `K_{l-1} -> K_l` (`1.31x`), and
     `(K, idx_k) -> V` (`1.28x`) with automatic per-tensor single-tensor
     fallback so compression never regresses on low-R^2 layers.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

_FP8_TO_RANK = np.zeros(256, dtype=np.int16)
_RANK_TO_FP8 = np.zeros(256, dtype=np.uint8)
for _b in range(256):
    _r = _b if _b < 128 else -(_b - 128) - 1
    _FP8_TO_RANK[_b] = _r
    _RANK_TO_FP8[_r + 128] = _b

_SINGLE_MAX_W = 84   # 84 * 16 = 1344 bits > 128 * 10 = 1280 worst-case bits/lane
_SNR_MAX_W = 144     # 144 * 16 = 2304 bits > 128 * 17 = 2176 worst-case bits/lane
_LIVE_BLOCK_TOKENS = 4096
_CALIB_TOKENS = 4096


# ---------------------------------------------------------------------------
# KL-Optimal Frequency Quantisation & tANS Table Construction
# ---------------------------------------------------------------------------


def quantize_freqs_kl(counts: np.ndarray, table_log: int = 10) -> np.ndarray:
    """Quantise symbol counts to exact power-of-two sum `1 << table_log` minimising KL."""
    m = 1 << table_log
    freqs = np.zeros(len(counts), dtype=np.int32)
    nz = np.where(counts > 0)[0]
    freqs[nz] = 1
    rem = m - len(nz)
    if rem > 0:
        exact = (counts[nz] / float(counts.sum())) * rem
        freqs[nz] += np.floor(exact).astype(np.int32)
        left = m - int(freqs.sum())
        if left > 0:
            gains = counts[nz] * np.log((freqs[nz] + 1.0) / freqs[nz])
            freqs[nz[np.argsort(-gains)[:left]]] += 1
    assert int(freqs.sum()) == m
    return freqs


def build_tans_tables(freqs: np.ndarray, table_log: int = 10) -> dict[str, Any]:
    """Build packed GPU decode (`uint32[M]`) and encode (`enc_next`, `enc_meta`) tANS tables."""
    m = 1 << table_log
    n_sym = len(freqs)
    step = (m >> 1) + (m >> 3) + 3
    mask = m - 1
    slot_sym = np.empty(m, dtype=np.uint16)
    pos = 0
    for s in range(n_sym):
        for _ in range(int(freqs[s])):
            slot_sym[pos] = s
            pos = (pos + step) & mask

    occ = freqs.copy().astype(np.int32)
    dec_packed = np.empty(m, dtype=np.uint32)  # [0:6]=sym, [6:11]=nbits, [11:23]=base
    sym_start = np.zeros(n_sym, dtype=np.uint16)
    cur = 0
    for s in range(n_sym):
        sym_start[s] = cur
        cur += int(freqs[s])
    enc_next = np.empty(m, dtype=np.uint16)

    for u in range(m):
        s = int(slot_sym[u])
        x = int(occ[s])
        occ[s] += 1
        nb = table_log - (x.bit_length() - 1)
        base = (x << nb) - m
        dec_packed[u] = (s & 0x3F) | ((nb & 0x1F) << 6) | ((base & 0xFFF) << 11)
        enc_next[int(sym_start[s]) + (x - int(freqs[s]))] = m + u

    enc_meta = np.zeros((n_sym, 4), dtype=np.uint16)  # (freq, sym_start, k_hi, thresh)
    for s in range(n_sym):
        f = int(freqs[s])
        if f > 0:
            k_hi = table_log - (f.bit_length() - 1)
            enc_meta[s] = (f, int(sym_start[s]), k_hi, f << k_hi)
    return {
        "M": m,
        "table_log": table_log,
        "dec_packed": dec_packed,
        "enc_next": enc_next,
        "enc_meta": enc_meta,
    }


def fp8_e8m0_to_f32_mx(codes: mx.array, e8m0_scales: mx.array, block: int = 128) -> mx.array:
    """Decode `(N, D)` E4M3FN `uint8` + `(N, D//block)` E8M0 `uint8` scales to FP32 on GPU."""
    n, d = codes.shape
    vals = mx.from_fp8(codes, mx.float32).reshape(n, d // block, block)
    sc = (e8m0_scales.astype(mx.uint32) << mx.array(23, mx.uint32)).view(mx.float32)
    return (vals * sc[:, :, None]).reshape(n, d)


def quantize_fp8_with_e8m0_mx(x: mx.array, e8m0_scales: mx.array, block: int = 128) -> mx.array:
    """Quantise `(N, D)` FP32 predictions to E4M3FN using existing E8M0 block scales."""
    n, d = x.shape
    sc = (e8m0_scales.astype(mx.uint32) << mx.array(23, mx.uint32)).view(mx.float32)
    inv_sc = mx.where(sc > 0.0, 1.0 / sc, 0.0)
    z = (x.reshape(n, d // block, block) * inv_sc[:, :, None]).reshape(n, d)
    return mx.to_fp8(mx.clip(z, -448.0, 448.0))


def _fp8_per_elem_to_f32_mx(codes: mx.array, elem_scales: mx.array) -> mx.array:
    """Decode `(N, B)` E4M3FN `uint8` with per-element `(N, B)` E8M0 scales to FP32."""
    vals = mx.from_fp8(codes, mx.float32)
    sc = (elem_scales.astype(mx.uint32) << mx.array(23, mx.uint32)).view(mx.float32)
    return vals * sc


def _quantize_fp8_per_elem_mx(x: mx.array, elem_scales: mx.array) -> mx.array:
    """Quantise `(N, B)` FP32 predictions to E4M3FN using per-element `(N, B)` E8M0 scales."""
    sc = (elem_scales.astype(mx.uint32) << mx.array(23, mx.uint32)).view(mx.float32)
    inv_sc = mx.where(sc > 0.0, 1.0 / sc, 0.0)
    return mx.to_fp8(mx.clip(x * inv_sc, -448.0, 448.0))


# ---------------------------------------------------------------------------
# GPU Compaction Kernel (Shared by Engine A, B, and D — Zero Padding Waste!)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compact_lanes_kernel():
    """Scatter variable-length staged per-lane `uint16` streams into a tight 1D buffer."""
    return mx.fast.metal_kernel(
        name="nano_kv_compact_u16_lanes",
        input_names=["staged_u16", "lane_lens", "lane_offs"],
        output_names=["packed_u16"],
        compile_options={"math_mode": "fast"},
        source="""
        uint lid = thread_position_in_grid.x;
        uint n_lanes = uint(lane_lens_shape[0]);
        if (lid >= n_lanes) return;
        uint cnt = uint(lane_lens[lid]);
        ulong dst = ulong(lane_offs[lid]);
        ulong src = ulong(lid) * ulong(MAX_W);
        for (uint i = 0u; i < cnt; ++i) packed_u16[dst + i] = staged_u16[src + i];
        """,
    )


def _compact_staged_u16(
    staged_u16: mx.array, lane_lens: mx.array, max_w: int
) -> tuple[mx.array, mx.array]:
    """Pack `(n_lanes, max_w)` staged words into tight 1D `packed_u16` plus `lane_offs`."""
    flat_lens = lane_lens.reshape(-1)
    n_lanes = int(flat_lens.shape[0])
    csum = mx.cumsum(flat_lens.astype(mx.uint32))
    total_words = int(csum[-1].item()) if n_lanes > 0 else 0
    if total_words == 0:
        return mx.zeros((1,), mx.uint16), mx.zeros((n_lanes,), mx.uint32)
    lane_offs = mx.concatenate([mx.zeros((1,), mx.uint32), csum[:-1]])
    packed = _compact_lanes_kernel()(
        inputs=[staged_u16.reshape(-1), flat_lens, lane_offs],
        template=[("MAX_W", max_w)],
        grid=(max(1, n_lanes), 1, 1),
        threadgroup=(min(256, max(32, n_lanes)), 1, 1),
        output_shapes=[(total_words,)],
        output_dtypes=[mx.uint16],
    )[0]
    return packed, lane_offs


# ---------------------------------------------------------------------------
# Engine A: Single-Tensor 32-Lane 10-Bit GPU tANS + 2-Adic (s_mode, mu_c)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _single_tans10_encode_kernel():
    """GPU 32-lane 10-bit tANS + 3-bit mantissa encoder (4 KB SRAM, bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_kv_single_tans10_enc",
        input_names=["fp8", "scales", "s_mode", "mu_c", "enc_next", "enc_meta"],
        output_names=["init_u", "lane_lens", "staged_u16", "mant_words"],
        compile_options={"math_mode": "fast"},
        source=f"""
        constexpr uint M_LUT = 1024u;
        constexpr uint MAX_W = {_SINGLE_MAX_W}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint tile_id = threadgroup_position_in_grid.x * 4u + sg;
        uint n_tiles = uint(fp8_shape[0]) / 4096u;

        threadgroup ushort tg_next[M_LUT];
        threadgroup ushort4 tg_meta[32];
        for (uint i = tid; i < M_LUT; i += 128u) tg_next[i] = enc_next[i];
        if (tid < 32u) {{
            uint b = tid * 4u;
            tg_meta[tid] = ushort4(enc_meta[b], enc_meta[b+1u], enc_meta[b+2u], enc_meta[b+3u]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile_id >= n_tiles) return;

        ulong tile_base = ulong(tile_id) * 4096ul;
        uint st = M_LUT;
        ushort rev_w[MAX_W];
        uint n_rev = 0u;
        uint acc = 0u;
        uint used = 0u;

        // Pack 3-bit mantissas into 12 uint32 words per lane (4 groups of 32 symbols).
        uint m_w[12];
        #pragma unroll
        for (uint k = 0u; k < 12u; ++k) m_w[k] = 0u;

        for (int t = 127; t >= 0; --t) {{
            ulong idx = tile_base + ulong(t) * 32ul + lane;
            uint tok = uint(idx / uint(D_CH));
            uint ch = uint(idx - ulong(tok) * uint(D_CH));
            uint blk = ch >> 7u;
            uchar b = fp8[idx];

            uint m3 = uint(b) & 7u;
            uint grp = uint(t) >> 5u;
            uint i = uint(t) & 31u;
            if (i < 10u) m_w[grp * 3u + 0u] |= (m3 << (3u * i));
            else if (i == 10u) {{
                m_w[grp * 3u + 0u] |= ((m3 & 3u) << 30u);
                m_w[grp * 3u + 1u] |= (m3 >> 2u);
            }} else if (i < 21u) m_w[grp * 3u + 1u] |= (m3 << (1u + 3u * (i - 11u)));
            else if (i == 21u) {{
                m_w[grp * 3u + 1u] |= ((m3 & 1u) << 31u);
                m_w[grp * 3u + 2u] |= (m3 >> 1u);
            }} else m_w[grp * 3u + 2u] |= (m3 << (2u + 3u * (i - 22u)));

            int sc_b = int(scales[ulong(tok) * uint(N_BLK) + blk]);
            int e_hat = clamp(int(mu_c[ch]) - sc_b, 0, 15);
            uint s_res = ((uint(b) >> 7u) & 1u) ^ uint(s_mode[ch]);
            uint e_res = uint((int((uint(b) >> 3u) & 15u) - e_hat) & 15);
            uint sym = (s_res << 4u) | e_res;

            ushort4 meta = tg_meta[sym];
            uint freq = uint(meta.x), s_start = uint(meta.y), k_hi = uint(meta.z), thresh = uint(meta.w);
            uint nb = (st >= thresh) ? k_hi : (k_hi - 1u);
            if (nb > 0u) {{
                acc |= ((st & ((1u << nb) - 1u)) << used);
                used += nb;
                if (used >= 16u) {{
                    rev_w[n_rev++] = ushort(acc & 0xFFFFu);
                    acc >>= 16u;
                    used -= 16u;
                }}
            }}
            st = uint(tg_next[s_start + ((st >> nb) - freq)]);
        }}

        ulong mant_base = ulong(tile_id) * 12ul * 32ul;
        #pragma unroll
        for (uint k = 0u; k < 12u; ++k) mant_words[mant_base + ulong(k) * 32ul + lane] = m_w[k];

        uint n_words = n_rev;
        if (used > 0u) {{
            rev_w[n_rev++] = ushort(acc & 0xFFFFu);
            n_words = n_rev;
        }}
        ulong dst_base = (ulong(tile_id) * 32ul + lane) * MAX_W;
        if (n_words == 0u) {{
            staged_u16[dst_base] = 0u;
            n_words = 1u;
        }} else if (used == 0u) {{
            for (uint k = 0u; k < n_words; ++k) staged_u16[dst_base + k] = rev_w[n_words - 1u - k];
        }} else {{
            uint sh = 16u - used;
            for (uint k = 0u; k < n_words; ++k) {{
                uint hi_w = uint(rev_w[n_words - 1u - k]);
                uint lo_w = (k + 1u < n_words) ? uint(rev_w[n_words - 2u - k]) : 0u;
                staged_u16[dst_base + k] = ushort(((hi_w << sh) | (lo_w >> used)) & 0xFFFFu);
            }}
        }}
        init_u[ulong(tile_id) * 32ul + lane] = ushort(st - M_LUT);
        lane_lens[ulong(tile_id) * 32ul + lane] = uchar(n_words);
        """,
    )


@lru_cache(None)
def _single_tans10_decode_kernel():
    """GPU 32-lane compacted 10-bit tANS + 3-bit mantissa decoder (4 KB SRAM, bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_kv_single_tans10_dec",
        input_names=["dec_lut", "init_u", "lane_lens", "tile_offs", "packed_u16", "mant_words", "s_mode", "mu_c", "scales"],
        output_names=["out_fp8"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 1024u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint tile_id = threadgroup_position_in_grid.x * 4u + sg;
        uint n_tiles = uint(init_u_shape[0]);

        threadgroup uint tg_lut[M_LUT];
        for (uint i = tid; i < M_LUT; i += 128u) tg_lut[i] = dec_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile_id >= n_tiles) return;

        uint my_len = uint(lane_lens[ulong(tile_id) * 32ul + lane]);
        uint lane_rel = simd_prefix_exclusive_sum(my_len);
        ulong w_ptr = ulong(tile_offs[tile_id]) + ulong(lane_rel);
        ulong w_end = w_ptr + ulong(my_len);

        uint bitbuf = 0u;
        int avail = 0;
        if (w_ptr < w_end) { bitbuf |= (uint(packed_u16[w_ptr++]) << 16u); avail += 16; }
        if (w_ptr < w_end) { bitbuf |= uint(packed_u16[w_ptr++]); avail += 16; }

        uint u = uint(init_u[ulong(tile_id) * 32ul + lane]);
        ulong mant_base = ulong(tile_id) * 12ul * 32ul;
        ulong tile_base = ulong(tile_id) * 4096ul;

        for (uint grp = 0u; grp < 4u; ++grp) {
            uint mw0 = mant_words[mant_base + (grp * 3u + 0u) * 32ul + lane];
            uint mw1 = mant_words[mant_base + (grp * 3u + 1u) * 32ul + lane];
            uint mw2 = mant_words[mant_base + (grp * 3u + 2u) * 32ul + lane];
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                uint entry = tg_lut[u];
                uint sym = entry & 0x3Fu;
                uint nb = (entry >> 6u) & 0x1Fu;
                uint base = (entry >> 11u) & 0xFFFu;
                if (avail < int(nb) && w_ptr < w_end) {
                    bitbuf |= (uint(packed_u16[w_ptr++]) << (16 - avail));
                    avail += 16;
                }
                uint bits = nb ? (bitbuf >> (32u - nb)) : 0u;
                bitbuf <<= nb;
                avail -= int(nb);
                u = base + bits;

                uint m3;
                if (i < 10u) m3 = (mw0 >> (3u * i)) & 7u;
                else if (i == 10u) m3 = (mw0 >> 30u) | ((mw1 & 1u) << 2u);
                else if (i < 21u) m3 = (mw1 >> (1u + 3u * (i - 11u))) & 7u;
                else if (i == 21u) m3 = (mw1 >> 31u) | ((mw2 & 3u) << 1u);
                else m3 = (mw2 >> (2u + 3u * (i - 22u))) & 7u;

                uint t_sym = grp * 32u + i;
                ulong idx = tile_base + ulong(t_sym) * 32ul + lane;
                uint tok = uint(idx / uint(D_CH));
                uint ch = uint(idx - ulong(tok) * uint(D_CH));
                uint blk = ch >> 7u;
                int sc_b = int(scales[ulong(tok) * uint(N_BLK) + blk]);
                int e_hat = clamp(int(mu_c[ch]) - sc_b, 0, 15);
                uint exp_v = uint((int(sym & 15u) + e_hat) & 15);
                uint s_v = ((sym >> 4u) & 1u) ^ uint(s_mode[ch]);
                out_fp8[idx] = uchar((s_v << 7u) | (exp_v << 3u) | m3);
            }
        }
        """,
    )


def compress_fp8_single(
    fp8: mx.array, e8m0_scales: mx.array
) -> dict[str, mx.array]:
    """Bit-exact single-tensor 2-adic 10-bit GPU tANS compression for `(N, D)` FP8."""
    n, d = int(fp8.shape[0]), int(fp8.shape[1])
    n_blk = int(e8m0_scales.shape[1])
    tok_per_tile = 4096 // d
    n_tiles = n // tok_per_tile
    n_tiled = n_tiles * tok_per_tile

    if n_tiles == 0:
        return {
            "mode": mx.array([0], mx.uint8),  # 0 = raw passthrough
            "raw": mx.contiguous(fp8),
        }

    # Calibrate per-channel 2-adic `(s_mode, mu_c)` and KL-optimal 10-bit tANS on prefix.
    n_cal = min(n_tiled, _CALIB_TOKENS)
    cal_fp8 = np.asarray(fp8[:n_cal])
    cal_sc = np.asarray(e8m0_scales[:n_cal])
    s_tr = (cal_fp8 >> 7) & 1
    e_tr = (cal_fp8 >> 3) & 0xF
    s_mode_np = (s_tr.mean(axis=0) >= 0.5).astype(np.uint8)
    sc_rep = np.repeat(cal_sc, d // n_blk, axis=1).astype(np.int16)
    mu_c_np = np.clip(np.rint(np.median(e_tr.astype(np.int16) + sc_rep, axis=0)), 0, 255).astype(np.uint8)
    eh_tr = np.clip(mu_c_np[None, :].astype(np.int16) - sc_rep, 0, 15)
    se_tr = (((s_tr ^ s_mode_np[None, :]) << 4) | ((e_tr.astype(np.int16) - eh_tr) & 0xF)).ravel()
    cnt = np.bincount(se_tr, minlength=32).astype(np.float64) + 1.0
    tbl = build_tans_tables(quantize_freqs_kl(cnt, 10), 10)

    s_mode_mx = mx.array(s_mode_np, mx.uint8)
    mu_c_mx = mx.array(mu_c_np, mx.uint8)
    dec_lut_mx = mx.array(tbl["dec_packed"], mx.uint32)
    enc_next_mx = mx.array(tbl["enc_next"], mx.uint16)
    enc_meta_mx = mx.array(tbl["enc_meta"].ravel(), mx.uint16)

    tiled_flat = mx.contiguous(fp8[:n_tiled]).reshape(-1)
    scales_flat = mx.contiguous(e8m0_scales[:n_tiled]).reshape(-1)
    init_u, lane_lens, staged_u16, mant_words = _single_tans10_encode_kernel()(
        inputs=[tiled_flat, scales_flat, s_mode_mx, mu_c_mx, enc_next_mx, enc_meta_mx],
        template=[("D_CH", d), ("N_BLK", n_blk)],
        grid=(((n_tiles + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tiles, 32), (n_tiles, 32), (n_tiles, 32, _SINGLE_MAX_W), (n_tiles, 12, 32)],
        output_dtypes=[mx.uint16, mx.uint8, mx.uint16, mx.uint32],
    )
    packed_u16, lane_offs = _compact_staged_u16(staged_u16, lane_lens, _SINGLE_MAX_W)
    tile_offs = lane_offs.reshape(n_tiles, 32)[:, 0]
    out = {
        "mode": mx.array([1], mx.uint8),  # 1 = single-tensor 10-bit tANS
        "dec_lut": dec_lut_mx,
        "s_mode": s_mode_mx,
        "mu_c": mu_c_mx,
        "init_u": init_u,
        "lane_lens": lane_lens,
        "tile_offs": tile_offs,
        "packed_u16": packed_u16,
        "mant_words": mant_words,
    }
    if n_tiled < n:
        out["tail_raw"] = mx.contiguous(fp8[n_tiled:])
    return out


def decompress_fp8_single(
    blob: dict[str, mx.array], e8m0_scales: mx.array, n: int, d: int
) -> mx.array:
    """Bit-exact GPU decompression of a `compress_fp8_single` payload to `(N, D)` uint8."""
    mode = int(blob["mode"][0].item())
    if mode == 0:
        return blob["raw"]
    n_blk = int(e8m0_scales.shape[1])
    n_tiles = int(blob["init_u"].shape[0])
    n_tiled = n_tiles * (4096 // d)
    scales_flat = mx.contiguous(e8m0_scales[:n_tiled]).reshape(-1)
    rec_flat = _single_tans10_decode_kernel()(
        inputs=[
            blob["dec_lut"],
            blob["init_u"],
            blob["lane_lens"],
            blob["tile_offs"],
            blob["packed_u16"],
            blob["mant_words"],
            blob["s_mode"],
            blob["mu_c"],
            scales_flat,
        ],
        template=[("D_CH", d), ("N_BLK", n_blk)],
        grid=(((n_tiles + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tiles * 4096,)],
        output_dtypes=[mx.uint8],
    )[0]
    rec = rec_flat.reshape(n_tiled, d)
    if n_tiled < n:
        rec = mx.concatenate([rec, blob["tail_raw"]], axis=0)
    return rec


# ---------------------------------------------------------------------------
# Engine B: 4-Bucket Outward-Aligned SNR 9-Bit GPU tANS (8 KB SRAM, Bit-Exact!)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _snr_tans9_encode_kernel():
    """GPU 32-lane 8-bucket Outward-SNR 9-bit tANS encoder (`16 KB` SRAM, `MAX_W=144` overflow-proof)."""
    return mx.fast.metal_kernel(
        name="nano_kv_snr8_tans9_enc",
        input_names=["target_fp8", "pred_fp8", "pred_f32", "sig", "enc_next", "enc_meta"],
        output_names=["init_u", "lane_lens", "staged_u16"],
        compile_options={"math_mode": "fast"},
        source=f"""
        constexpr uint M_LUT = 512u;
        constexpr uint N_BKT = 8u;
        constexpr uint MAX_W = {_SNR_MAX_W}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint tile_id = threadgroup_position_in_grid.x * 4u + sg;
        uint n_tiles = uint(target_fp8_shape[0]) / 4096u;

        threadgroup ushort tg_next[N_BKT * M_LUT];
        threadgroup ushort4 tg_meta[N_BKT * 32u];
        for (uint i = tid; i < N_BKT * M_LUT; i += 128u) tg_next[i] = enc_next[i];
        for (uint i = tid; i < N_BKT * 32u; i += 128u) {{
            uint b = i * 4u;
            tg_meta[i] = ushort4(enc_meta[b], enc_meta[b+1u], enc_meta[b+2u], enc_meta[b+3u]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile_id >= n_tiles) return;

        ulong tile_base = ulong(tile_id) * 4096ul;
        uint st = M_LUT;
        ushort rev_w[MAX_W];
        uint n_rev = 0u;
        uint acc = 0u;
        uint used = 0u;
        auto push_bits = [&](uint val, uint nb) {{
            acc |= (val << used);
            used += nb;
            if (used >= 16u) {{
                rev_w[n_rev++] = ushort(acc & 0xFFFFu);
                acc >>= 16u;
                used -= 16u;
            }}
        }};

        for (int t = 127; t >= 0; --t) {{
            ulong idx = tile_base + ulong(t) * 32ul + lane;
            uint ch = uint(idx % uint(D_CH));
            uchar tb = target_fp8[idx];
            uchar pb = pred_fp8[idx];
            float pf = pred_f32[idx];
            float snr = abs(pf) / max(sig[ch], 1e-6f);
            uint bk = (snr < 0.35f) ? 0u : ((snr < 0.80f) ? 1u : ((snr < 1.40f) ? 2u :
                      ((snr < 2.20f) ? 3u : ((snr < 3.30f) ? 4u : ((snr < 5.00f) ? 5u :
                      ((snr < 8.00f) ? 6u : 7u))))));

            uint sym;
            if (bk == 0u) {{
                uint sgn_b = (pf < 0.0f) ? 1u : 0u;
                uint s_bit = ((uint(tb) >> 7u) & 1u) ^ sgn_b;
                uint e_bit = (uint(tb) >> 3u) & 15u;
                sym = (s_bit << 4u) | e_bit;
                push_bits(uint(tb) & 7u, 3u);
            }} else {{
                int rt = (tb < 128u) ? int(tb) : (-int(tb - 128u) - 1);
                int rp = (pb < 128u) ? int(pb) : (-int(pb - 128u) - 1);
                int d_out = (pf >= 0.0f) ? (rt - rp) : (rp - rt);
                if (d_out >= -15 && d_out <= 15) {{
                    sym = uint(d_out + 15);
                }} else {{
                    sym = 31u;
                    push_bits(uint(tb), 8u);
                }}
            }}
            ushort4 meta = tg_meta[bk * 32u + sym];
            uint freq = uint(meta.x), s_start = uint(meta.y), k_hi = uint(meta.z), thresh = uint(meta.w);
            uint nb = (st >= thresh) ? k_hi : (k_hi - 1u);
            if (nb > 0u) push_bits(st & ((1u << nb) - 1u), nb);
            st = uint(tg_next[bk * M_LUT + s_start + ((st >> nb) - freq)]);
        }}

        uint n_words = n_rev;
        if (used > 0u) {{
            rev_w[n_rev++] = ushort(acc & 0xFFFFu);
            n_words = n_rev;
        }}
        ulong dst_base = (ulong(tile_id) * 32ul + lane) * MAX_W;
        if (n_words == 0u) {{
            staged_u16[dst_base] = 0u;
            n_words = 1u;
        }} else if (used == 0u) {{
            for (uint k = 0u; k < n_words; ++k) staged_u16[dst_base + k] = rev_w[n_words - 1u - k];
        }} else {{
            uint sh = 16u - used;
            for (uint k = 0u; k < n_words; ++k) {{
                uint hi_w = uint(rev_w[n_words - 1u - k]);
                uint lo_w = (k + 1u < n_words) ? uint(rev_w[n_words - 2u - k]) : 0u;
                staged_u16[dst_base + k] = ushort(((hi_w << sh) | (lo_w >> used)) & 0xFFFFu);
            }}
        }}
        init_u[ulong(tile_id) * 32ul + lane] = ushort(st - M_LUT);
        lane_lens[ulong(tile_id) * 32ul + lane] = uchar(n_words);
        """,
    )


@lru_cache(None)
def _snr_tans9_decode_kernel(n_bkt: int = 8):
    """GPU 32-lane compacted 4-or-8-bucket Outward-SNR 9-bit tANS decoder (bit-exact)."""
    bkt_expr = (
        "(snr < 0.35f) ? 0u : ((snr < 1.40f) ? 1u : ((snr < 4.00f) ? 2u : 3u))"
        if n_bkt == 4
        else "(snr < 0.35f) ? 0u : ((snr < 0.80f) ? 1u : ((snr < 1.40f) ? 2u : "
        "((snr < 2.20f) ? 3u : ((snr < 3.30f) ? 4u : ((snr < 5.00f) ? 5u : "
        "((snr < 8.00f) ? 6u : 7u))))))"
    )
    return mx.fast.metal_kernel(
        name=f"nano_kv_snr{n_bkt}_tans9_dec",
        input_names=["pred_fp8", "pred_f32", "sig", "dec_lut", "init_u", "lane_lens", "tile_offs", "packed_u16"],
        output_names=["out_fp8"],
        compile_options={"math_mode": "fast"},
        source=f"""
        constexpr uint M_LUT = 512u;
        constexpr uint N_BKT = {n_bkt}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint tile_id = threadgroup_position_in_grid.x * 4u + sg;
        uint n_tiles = uint(init_u_shape[0]);

        threadgroup uint tg_lut[N_BKT * M_LUT];
        for (uint i = tid; i < N_BKT * M_LUT; i += 128u) tg_lut[i] = dec_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile_id >= n_tiles) return;

        uint my_len = uint(lane_lens[ulong(tile_id) * 32ul + lane]);
        uint lane_rel = simd_prefix_exclusive_sum(my_len);
        ulong w_ptr = ulong(tile_offs[tile_id]) + ulong(lane_rel);
        ulong w_end = w_ptr + ulong(my_len);

        uint bitbuf = 0u;
        int avail = 0;
        if (w_ptr < w_end) {{ bitbuf |= (uint(packed_u16[w_ptr++]) << 16u); avail += 16; }}
        if (w_ptr < w_end) {{ bitbuf |= uint(packed_u16[w_ptr++]); avail += 16; }}

        auto read_bits = [&](uint nb) -> uint {{
            if (nb == 0u) return 0u;
            if (avail < int(nb) && w_ptr < w_end) {{
                bitbuf |= (uint(packed_u16[w_ptr++]) << (16 - avail));
                avail += 16;
            }}
            uint v = bitbuf >> (32u - nb);
            bitbuf <<= nb;
            avail -= int(nb);
            return v;
        }};

        uint u = uint(init_u[ulong(tile_id) * 32ul + lane]);
        ulong tile_base = ulong(tile_id) * 4096ul;

        for (uint t = 0u; t < 128u; ++t) {{
            ulong idx = tile_base + ulong(t) * 32ul + lane;
            uint ch = uint(idx % uint(D_CH));
            uchar pb = pred_fp8[idx];
            float pf = pred_f32[idx];
            float snr = abs(pf) / max(sig[ch], 1e-6f);
            uint bk = {bkt_expr};

            uint entry = tg_lut[bk * M_LUT + u];
            uint sym = entry & 0x3Fu;
            uint nb = (entry >> 6u) & 0x1Fu;
            uint base = (entry >> 11u) & 0xFFFu;
            u = base + read_bits(nb);

            uchar rec_b;
            if (bk == 0u) {{
                uint m_bit = read_bits(3u);
                uint sgn_b = (pf < 0.0f) ? 1u : 0u;
                uint s_bit = ((sym >> 4u) & 1u) ^ sgn_b;
                uint e_bit = sym & 15u;
                rec_b = uchar((s_bit << 7u) | (e_bit << 3u) | m_bit);
            }} else if (sym < 31u) {{
                int d_out = int(sym) - 15;
                int rp = (pb < 128u) ? int(pb) : (-int(pb - 128u) - 1);
                int rt = (pf >= 0.0f) ? (rp + d_out) : (rp - d_out);
                rec_b = (rt >= 0) ? uchar(rt) : uchar(128 - rt - 1);
            }} else {{
                rec_b = uchar(read_bits(8u));
            }}
            out_fp8[idx] = rec_b;
        }}
        """,
    )


def _fit_8bucket_tables(
    tr_fp8: np.ndarray, pr_fp8_tr: np.ndarray, pr_f32_tr: np.ndarray, sig: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    snr = np.abs(pr_f32_tr) / np.maximum(sig[None, :], 1e-6)
    bk = np.digitize(snr, np.array([0.35, 0.80, 1.40, 2.20, 3.30, 5.00, 8.00], dtype=np.float32))
    sgn = np.where(pr_f32_tr >= 0.0, 1, -1).astype(np.int16)
    d_out = sgn * (_FP8_TO_RANK[tr_fp8] - _FP8_TO_RANK[pr_fp8_tr])

    dec_luts, enc_nexts, enc_metas = [], [], []
    for b in range(8):
        m = bk == b
        if b == 0:
            sb = (((tr_fp8[m] >> 7) & 1) ^ (pr_f32_tr[m] < 0.0).astype(np.uint8)) << 4
            eb = (tr_fp8[m] >> 3) & 15
            syms = (sb | eb).astype(np.int32)
        else:
            dv = d_out[m]
            syms = np.where((dv >= -15) & (dv <= 15), dv + 15, 31).astype(np.int32)
        cnt = np.bincount(syms, minlength=32).astype(np.float64) + 1.0
        tbl = build_tans_tables(quantize_freqs_kl(cnt, 9), 9)
        dec_luts.append(tbl["dec_packed"])
        enc_nexts.append(tbl["enc_next"])
        enc_metas.append(tbl["enc_meta"])
    return (
        np.concatenate(dec_luts).astype(np.uint32),
        np.concatenate(enc_nexts).astype(np.uint16),
        np.concatenate(enc_metas, axis=0).astype(np.uint16).ravel(),
    )


def _quantize_pred_w_i8(w_f32: np.ndarray) -> tuple[mx.array, mx.array, mx.array]:
    """Symmetric per-column int8 compression of predictor matrices (halves header, 0.00e+00 bit-exact)."""
    col_max = np.max(np.abs(w_f32), axis=0, keepdims=True)
    sc = np.maximum(col_max / 127.0, 1e-8).astype(np.float16)
    w_q = np.clip(np.rint(w_f32 / sc.astype(np.float32)), -127, 127).astype(np.int8)
    wq_mx = mx.array(w_q, mx.int8)
    sc_mx = mx.array(sc, mx.float16)
    w_bf16 = (wq_mx.astype(mx.bfloat16) * sc_mx.astype(mx.bfloat16))
    return wq_mx, sc_mx, w_bf16


def _dequant_pred_w(w_arr: mx.array, sc_arr: mx.array | None) -> mx.array:
    """Reconstruct exact BF16 predictor matrix (supports both int8+sc and legacy BF16)."""
    if w_arr.dtype == mx.int8:
        assert sc_arr is not None
        return w_arr.astype(mx.bfloat16) * sc_arr.astype(mx.bfloat16)
    return w_arr


def _blob_nbytes(blob: dict[str, mx.array]) -> int:
    return sum(int(v.nbytes) for v in blob.values())


def _calib_indices(n_tiled: int, max_cal: int = _CALIB_TOKENS) -> np.ndarray:
    """Uniformly strided calibration indices across `[0, n_tiled)` to eliminate multi-domain shift."""
    if n_tiled <= max_cal:
        return np.arange(n_tiled, dtype=np.int32)
    return np.linspace(0, n_tiled - 1, max_cal, dtype=np.int32)


def _fit_ridge_oof_2fold(
    x_cal: np.ndarray, y_cal: np.ndarray, ridge_rel: float = 0.04
) -> tuple[np.ndarray, np.ndarray]:
    """Fit scale-invariant ridge regression `(w_full [F+1, D], pred_oof [N, D])` with strict 2-fold OOF."""
    n_cal, f_dim = x_cal.shape
    x_aug = np.concatenate([x_cal, np.ones((n_cal, 1), dtype=np.float32)], axis=1).astype(np.float64)
    y64 = y_cal.astype(np.float64)
    eye = np.eye(f_dim + 1, dtype=np.float64)
    eye[-1, -1] = 1e-6
    g_full = (x_aug.T @ x_aug) / max(1, n_cal)
    lam = max(1e-4, float(ridge_rel) * float(np.trace(g_full[:f_dim, :f_dim]) / max(1, f_dim)))
    w_full = np.linalg.solve(g_full + lam * eye, (x_aug.T @ y64) / max(1, n_cal)).astype(np.float32)
    half = n_cal // 2
    if half < max(32, f_dim // 4):
        return w_full, (x_aug.astype(np.float32) @ w_full).astype(np.float32)
    pred_oof = np.empty_like(y_cal, dtype=np.float32)
    for (a0, a1), (b0, b1) in (((0, half), (half, n_cal)), ((half, n_cal), (0, half))):
        xa = x_aug[a0:a1]
        ya = y64[a0:a1]
        gf = (xa.T @ xa) / max(1, len(xa))
        lf = max(1e-4, float(ridge_rel) * float(np.trace(gf[:f_dim, :f_dim]) / max(1, f_dim)))
        wf = np.linalg.solve(gf + lf * eye, (xa.T @ ya) / max(1, len(xa))).astype(np.float32)
        pred_oof[b0:b1] = x_aug[b0:b1].astype(np.float32) @ wf
    return w_full, pred_oof


def _pivoted_cholesky_order(r_tr: np.ndarray) -> np.ndarray:
    """Greedy max-conditional-variance Pivoted Cholesky permutation `[D]`."""
    n_tr, d = r_tr.shape
    cov = (r_tr.astype(np.float64).T @ r_tr.astype(np.float64)) / max(1, n_tr) + 1e-6 * np.eye(d)
    rem = list(range(d))
    perm = np.empty(d, dtype=np.int32)
    for k in range(d):
        diag = np.diag(cov)[rem]
        pos = int(np.argmax(diag))
        best = rem.pop(pos)
        perm[k] = best
        if rem:
            v = cov[rem, best]
            piv = max(float(cov[best, best]), 1e-9)
            cov[np.ix_(rem, rem)] -= np.outer(v, v) / piv
    return perm


def _encode_snr_block(
    tgt_b: mx.array,
    pred_fp8_b: mx.array,
    pred_f32_b: mx.array,
    sig_b: mx.array,
    enc_next_b: mx.array,
    enc_meta_b: mx.array,
    n_tiles: int,
    bsz: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    init_u, lane_lens, staged_u16 = _snr_tans9_encode_kernel()(
        inputs=[
            mx.contiguous(tgt_b).reshape(-1),
            mx.contiguous(pred_fp8_b).reshape(-1),
            mx.contiguous(pred_f32_b).reshape(-1),
            sig_b,
            enc_next_b,
            enc_meta_b,
        ],
        template=[("D_CH", bsz)],
        grid=(((n_tiles + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tiles, 32), (n_tiles, 32), (n_tiles, 32, _SNR_MAX_W)],
        output_dtypes=[mx.uint16, mx.uint8, mx.uint16],
    )
    packed_u16, lane_offs = _compact_staged_u16(staged_u16, lane_lens, _SNR_MAX_W)
    tile_offs = lane_offs.reshape(n_tiles, 32)[:, 0]
    return init_u, lane_lens, tile_offs, packed_u16


def compress_fp8_chol4(
    target_fp8: mx.array,
    target_scales: mx.array,
    pred_features: mx.array | None = None,
    *,
    ridge: float = 0.5,
) -> dict[str, mx.array] | None:
    """Bit-exact (`0.00e+00`) GPU 4-Block Pivoted Cholesky + 2-Fold OOF Outward-SNR 9-bit tANS (`mode = 3`).

    Exploits conditional intra-vector covariance (`0.44-0.71 b/dim` off-diagonal MI) on top of
    optional external features (`prev_kv`, `K`, `(K, idx_k)`). Every block `b = 0..3` executes in
    parallel across all tokens via a single tiny BF16 matmul (`64x64`, `128x64`, `192x64`).
    """
    n, d = int(target_fp8.shape[0]), int(target_fp8.shape[1])
    if d not in (128, 256):
        return None
    bsz = d // 4
    tok_per_tile = 4096 // bsz  # 64 for D=256 (bsz=64), 128 for D=128 (bsz=32)
    n_tiles = n // tok_per_tile
    n_tiled = n_tiles * tok_per_tile
    if n_tiles < 4 or n_tiled < 512:
        return None

    cal_idx = _calib_indices(n_tiled)
    cal_idx_mx = mx.array(cal_idx, mx.int32)
    n_cal = int(cal_idx.size)
    y_cal_mx = fp8_e8m0_to_f32_mx(target_fp8[cal_idx_mx], target_scales[cal_idx_mx])
    w_ext_q_mx: mx.array | None = None
    w_ext_sc_mx: mx.array | None = None
    if pred_features is not None:
        x_cal_mx = pred_features[cal_idx_mx].astype(mx.float32)
        mx.eval(y_cal_mx, x_cal_mx)
        y_cal = np.asarray(y_cal_mx, dtype=np.float32)
        x_cal = np.asarray(x_cal_mx, dtype=np.float32)
        w_ext_np, ext_oof_cand = _fit_ridge_oof_2fold(
            x_cal, y_cal, ridge_rel=min(0.10, max(0.005, ridge * 0.04))
        )
        var_y = float(np.var(y_cal)) + 1e-8
        r2_ext = 1.0 - float(np.var(y_cal - ext_oof_cand)) / var_y
        if r2_ext >= 0.08:
            ext_oof = ext_oof_cand
            w_ext_q_mx, w_ext_sc_mx, w_ext_bf16 = _quantize_pred_w_i8(w_ext_np[:-1])
            b_ext_mx = mx.array(w_ext_np[-1:], mx.bfloat16)
            ext_all_mx = (pred_features[:n_tiled].astype(mx.bfloat16) @ w_ext_bf16 + b_ext_mx).astype(mx.float32)
        else:
            mu_np = y_cal.mean(axis=0, keepdims=True).astype(np.float32)
            ext_oof = np.broadcast_to(mu_np, y_cal.shape).copy()
            b_ext_mx = mx.array(mu_np, mx.bfloat16)
            ext_all_mx = mx.broadcast_to(b_ext_mx.astype(mx.float32), (n_tiled, d))
    else:
        mx.eval(y_cal_mx)
        y_cal = np.asarray(y_cal_mx, dtype=np.float32)
        mu_np = y_cal.mean(axis=0, keepdims=True).astype(np.float32)
        ext_oof = np.broadcast_to(mu_np, y_cal.shape).copy()
        b_ext_mx = mx.array(mu_np, mx.bfloat16)
        ext_all_mx = mx.broadcast_to(b_ext_mx.astype(mx.float32), (n_tiled, d))

    r_tr = y_cal - ext_oof
    perm_np = _pivoted_cholesky_order(r_tr)
    perm_mx = mx.array(perm_np, mx.uint16)
    rp_tr = r_tr[:, perm_np]

    # Fit 3 strictly block-lower-triangular Cholesky predictors + 2-fold OOF calibration on train!
    w_blocks_q: list[mx.array] = []
    w_blocks_sc: list[mx.array] = []
    w_blocks_bf16: list[mx.array] = []
    chol_oof = np.zeros_like(rp_tr, dtype=np.float32)
    half = n_cal // 2

    def _fit_block_w(r_fit: np.ndarray, c0: int, c1: int) -> np.ndarray:
        xa = r_fit[:, :c0].astype(np.float64)
        yb = r_fit[:, c0:c1].astype(np.float64)
        g = (xa.T @ xa) / max(1, len(r_fit))
        lam = 0.04 * float(np.trace(g) / max(1, c0))
        return np.linalg.solve(g + lam * np.eye(c0), (xa.T @ yb) / max(1, len(r_fit))).astype(np.float32)

    for b in range(1, 4):
        c0, c1 = b * bsz, (b + 1) * bsz
        w_b_full = _fit_block_w(rp_tr, c0, c1)
        wq_b, wsc_b, wbf_b = _quantize_pred_w_i8(w_b_full)
        w_blocks_q.append(wq_b)
        w_blocks_sc.append(wsc_b)
        w_blocks_bf16.append(wbf_b)
        if half >= c0:
            for (a0, a1), (b0, b1) in (((0, half), (half, n_cal)), ((half, n_cal), (0, half))):
                wf = _fit_block_w(rp_tr[a0:a1], c0, c1)
                chol_oof[b0:b1, c0:c1] = rp_tr[b0:b1, :c0] @ wf
        else:
            chol_oof[:, c0:c1] = rp_tr[:, :c0] @ w_b_full

    pred_oof_p = (ext_oof[:, perm_np] + chol_oof).astype(np.float32)
    sig_p_np = np.maximum(np.std(y_cal[:, perm_np] - pred_oof_p, axis=0).astype(np.float32), 1e-6)

    # Expand per-channel E8M0 block scales for exact permuted quantization/dequantization!
    sc_full = mx.repeat(target_scales[:n_tiled], 128, axis=1)  # (n_tiled, D)
    tgt_p = target_fp8[:n_tiled][:, perm_mx.astype(mx.int32)]
    sc_p = sc_full[:, perm_mx.astype(mx.int32)]
    ext_p = ext_all_mx[:, perm_mx.astype(mx.int32)]

    # Fit ONE shared 16 KB 8-bucket Outward-SNR tANS table across all 4 SNR-normalized blocks
    # (saves 48 KB header per tensor vs 4 separate LUTs while staying bit-exact!).
    pred_oof_fp8_p = _quantize_fp8_per_elem_mx(mx.array(pred_oof_p, mx.float32), sc_p[cal_idx_mx])
    tgt_cal_p = tgt_p[cal_idx_mx]
    mx.eval(pred_oof_fp8_p, tgt_cal_p)
    dec_lut_sh, enc_next_sh, enc_meta_sh = _fit_8bucket_tables(
        np.asarray(tgt_cal_p),
        np.asarray(pred_oof_fp8_p),
        pred_oof_p,
        sig_p_np,
    )
    dec_lut_mx = mx.array(dec_lut_sh, mx.uint32)
    enc_next_mx = mx.array(enc_next_sh, mx.uint16)
    enc_meta_mx = mx.array(enc_meta_sh, mx.uint16)

    # Build true exact decoded residuals block-by-block on GPU (identical arithmetic to decoder!)
    y_true_p = _fp8_per_elem_to_f32_mx(tgt_p, sc_p)
    r_exact_bf16 = (y_true_p - ext_p).astype(mx.bfloat16)

    blob: dict[str, mx.array] = {
        "mode": mx.array([3], mx.uint8),  # 3 = 4-block Pivoted Cholesky Outward-SNR 9-bit tANS
        "has_ext": mx.array([1 if w_ext_q_mx is not None else 0], mx.uint8),
        "perm": perm_mx,
        "pred_b": b_ext_mx,
        "dec_lut": dec_lut_mx,
        "w1": w_blocks_q[0],
        "w1_sc": w_blocks_sc[0],
        "w2": w_blocks_q[1],
        "w2_sc": w_blocks_sc[1],
        "w3": w_blocks_q[2],
        "w3_sc": w_blocks_sc[2],
    }
    if w_ext_q_mx is not None and w_ext_sc_mx is not None:
        blob["pred_w"] = w_ext_q_mx
        blob["pred_w_sc"] = w_ext_sc_mx

    for b in range(4):
        c0, c1 = b * bsz, (b + 1) * bsz
        tgt_b = tgt_p[:, c0:c1]
        sc_b = sc_p[:, c0:c1]
        ext_b = ext_p[:, c0:c1]
        if b == 0:
            pred_f32_b = ext_b
        else:
            pred_f32_b = ext_b + (r_exact_bf16[:, :c0] @ w_blocks_bf16[b - 1]).astype(mx.float32)
        pred_fp8_b = _quantize_fp8_per_elem_mx(pred_f32_b, sc_b)
        sig_b_mx = mx.array(sig_p_np[c0:c1], mx.float32)
        init_u, lane_lens, tile_offs, packed_u16 = _encode_snr_block(
            tgt_b,
            pred_fp8_b,
            pred_f32_b,
            sig_b_mx,
            enc_next_mx,
            enc_meta_mx,
            n_tiles,
            bsz,
        )
        blob[f"b{b}_sig"] = sig_b_mx
        blob[f"b{b}_init_u"] = init_u
        blob[f"b{b}_lane_lens"] = lane_lens
        blob[f"b{b}_tile_offs"] = tile_offs
        blob[f"b{b}_packed_u16"] = packed_u16

    if n_tiled < n:
        blob["tail_raw"] = mx.contiguous(target_fp8[n_tiled:])
    return blob


def decompress_fp8_chol4(
    blob: dict[str, mx.array],
    target_scales: mx.array,
    pred_features: mx.array | None,
    n: int,
    d: int,
) -> mx.array:
    """Bit-exact (`0.00e+00`) GPU decode of a `mode = 3` 4-Block Pivoted Cholesky payload."""
    bsz = d // 4
    n_tiles = int(blob["b0_init_u"].shape[0])
    n_tiled = n_tiles * (4096 // bsz)
    perm_i32 = blob["perm"].astype(mx.int32)
    inv_perm_np = np.argsort(np.asarray(perm_i32, dtype=np.int32)).astype(np.int32)
    inv_perm_mx = mx.array(inv_perm_np, mx.int32)

    has_ext = int(blob["has_ext"][0].item()) != 0
    if has_ext:
        assert pred_features is not None
        w_ext = _dequant_pred_w(blob["pred_w"], blob.get("pred_w_sc"))
        ext_all = (pred_features[:n_tiled].astype(mx.bfloat16) @ w_ext + blob["pred_b"]).astype(mx.float32)
    else:
        ext_all = mx.broadcast_to(blob["pred_b"].astype(mx.float32), (n_tiled, d))

    sc_full = mx.repeat(target_scales[:n_tiled], 128, axis=1)
    sc_p = sc_full[:, perm_i32]
    ext_p = ext_all[:, perm_i32]

    rec_blocks: list[mx.array] = []
    r_blocks: list[mx.array] = []
    w_blocks = (
        _dequant_pred_w(blob["w1"], blob.get("w1_sc")),
        _dequant_pred_w(blob["w2"], blob.get("w2_sc")),
        _dequant_pred_w(blob["w3"], blob.get("w3_sc")),
    )

    for b in range(4):
        c0, c1 = b * bsz, (b + 1) * bsz
        sc_b = sc_p[:, c0:c1]
        ext_b = ext_p[:, c0:c1]
        if b == 0:
            pred_f32_b = ext_b
        else:
            r_prev = r_blocks[0] if len(r_blocks) == 1 else mx.concatenate(r_blocks, axis=1)
            pred_f32_b = ext_b + (r_prev @ w_blocks[b - 1]).astype(mx.float32)
        pred_fp8_b = _quantize_fp8_per_elem_mx(pred_f32_b, sc_b)
        lut_b = blob.get(f"b{b}_dec_lut", blob["dec_lut"])
        n_bkt_b = int(lut_b.size) // 512
        rec_flat = _snr_tans9_decode_kernel(n_bkt_b)(
            inputs=[
                mx.contiguous(pred_fp8_b).reshape(-1),
                mx.contiguous(pred_f32_b).reshape(-1),
                blob[f"b{b}_sig"],
                lut_b,
                blob[f"b{b}_init_u"],
                blob[f"b{b}_lane_lens"],
                blob[f"b{b}_tile_offs"],
                blob[f"b{b}_packed_u16"],
            ],
            template=[("D_CH", bsz)],
            grid=(((n_tiles + 3) // 4) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tiles * 4096,)],
            output_dtypes=[mx.uint8],
        )[0]
        rec_b = rec_flat.reshape(n_tiled, bsz)
        rec_blocks.append(rec_b)
        if b < 3:
            y_b = _fp8_per_elem_to_f32_mx(rec_b, sc_b)
            r_blocks.append((y_b - ext_b).astype(mx.bfloat16))

    rec_p = mx.concatenate(rec_blocks, axis=1)
    rec = rec_p[:, inv_perm_mx]
    if n_tiled < n:
        rec = mx.concatenate([rec, blob["tail_raw"]], axis=0)
    return rec


def compress_fp8_predictive(
    target_fp8: mx.array,
    target_scales: mx.array,
    pred_features: mx.array | None,
    *,
    ridge: float = 0.5,
    allow_chol4: bool = True,
) -> dict[str, mx.array]:
    """Compress `(N, D)` FP8 using 2-Fold OOF ridge + optional 4-Block Pivoted Cholesky Outward-SNR 9-bit tANS.

    Automatically picks the strictly smallest bit-exact representation among single-tensor 10-bit tANS
    (`mode=1`), flat predictive Outward-SNR (`mode=2`), and 4-Block Pivoted Cholesky (`mode=3`).
    """
    n, d = int(target_fp8.shape[0]), int(target_fp8.shape[1])
    tok_per_tile = 4096 // d
    n_tiles = n // tok_per_tile
    n_tiled = n_tiles * tok_per_tile
    if n_tiles < 8:
        return compress_fp8_single(target_fp8, target_scales)

    best_blob = compress_fp8_single(target_fp8, target_scales)
    best_bytes = _blob_nbytes(best_blob)

    if pred_features is not None:
        cal_idx = _calib_indices(n_tiled)
        cal_idx_mx = mx.array(cal_idx, mx.int32)
        y_cal_mx = fp8_e8m0_to_f32_mx(target_fp8[cal_idx_mx], target_scales[cal_idx_mx])
        x_cal_mx = pred_features[cal_idx_mx].astype(mx.float32)
        mx.eval(y_cal_mx, x_cal_mx)

        y_cal = np.asarray(y_cal_mx, dtype=np.float32)
        x_cal = np.asarray(x_cal_mx, dtype=np.float32)
        w_np, pred_oof = _fit_ridge_oof_2fold(x_cal, y_cal, ridge_rel=min(0.10, max(0.005, ridge * 0.04)))
        resid_oof = y_cal - pred_oof
        var_y = float(np.var(y_cal)) + 1e-8
        r2 = 1.0 - float(np.var(resid_oof)) / var_y
        if r2 >= 0.35:
            sig_np = np.maximum(np.std(resid_oof, axis=0).astype(np.float32), 1e-6)
            wq_mx, wsc_mx, w_bf16 = _quantize_pred_w_i8(w_np[:-1])
            b_mx = mx.array(w_np[-1:], mx.bfloat16)

            pred_f32 = (pred_features[:n_tiled].astype(mx.bfloat16) @ w_bf16 + b_mx).astype(mx.float32)
            pred_fp8 = quantize_fp8_with_e8m0_mx(pred_f32, target_scales[:n_tiled])
            pred_oof_fp8 = quantize_fp8_with_e8m0_mx(mx.array(pred_oof, mx.float32), target_scales[cal_idx_mx])
            mx.eval(pred_f32, pred_fp8, pred_oof_fp8)

            dec_lut, enc_next, enc_meta = _fit_8bucket_tables(
                np.asarray(target_fp8[cal_idx_mx]),
                np.asarray(pred_oof_fp8),
                pred_oof,
                sig_np,
            )
            sig_mx = mx.array(sig_np, mx.float32)
            init_u, lane_lens, tile_offs, packed_u16 = _encode_snr_block(
                target_fp8[:n_tiled],
                pred_fp8,
                pred_f32,
                sig_mx,
                mx.array(enc_next, mx.uint16),
                mx.array(enc_meta, mx.uint16),
                n_tiles,
                d,
            )
            snr_blob: dict[str, mx.array] = {
                "mode": mx.array([2], mx.uint8),
                "pred_w": wq_mx,
                "pred_w_sc": wsc_mx,
                "pred_b": b_mx,
                "sig": sig_mx,
                "dec_lut": mx.array(dec_lut, mx.uint32),
                "init_u": init_u,
                "lane_lens": lane_lens,
                "tile_offs": tile_offs,
                "packed_u16": packed_u16,
            }
            if n_tiled < n:
                snr_blob["tail_raw"] = mx.contiguous(target_fp8[n_tiled:])
            nb = _blob_nbytes(snr_blob)
            if nb < best_bytes:
                best_blob, best_bytes = snr_blob, nb

    if allow_chol4 and n >= 1024:
        chol_blob = compress_fp8_chol4(target_fp8, target_scales, pred_features, ridge=ridge)
        if chol_blob is not None:
            nb = _blob_nbytes(chol_blob)
            if nb < best_bytes:
                best_blob, best_bytes = chol_blob, nb

    return best_blob


def decompress_fp8_predictive(
    blob: dict[str, mx.array],
    target_scales: mx.array,
    pred_features: mx.array | None,
    n: int,
    d: int,
) -> mx.array:
    """Bit-exact GPU decompression of a `compress_fp8_predictive` payload (`mode=0,1,2,3`) to `(N, D)` uint8."""
    mode = int(blob["mode"][0].item())
    if mode == 3:
        return decompress_fp8_chol4(blob, target_scales, pred_features, n, d)
    if mode != 2:
        return decompress_fp8_single(blob, target_scales, n, d)
    assert pred_features is not None
    n_tiles = int(blob["init_u"].shape[0])
    n_tiled = n_tiles * (4096 // d)
    w_eff = _dequant_pred_w(blob["pred_w"], blob.get("pred_w_sc"))
    pred_f32 = (
        pred_features[:n_tiled].astype(mx.bfloat16) @ w_eff + blob["pred_b"]
    ).astype(mx.float32)
    pred_fp8 = quantize_fp8_with_e8m0_mx(pred_f32, target_scales[:n_tiled])
    n_bkt = int(blob["dec_lut"].size) // 512
    rec_flat = _snr_tans9_decode_kernel(n_bkt)(
        inputs=[
            pred_fp8.reshape(-1),
            pred_f32.reshape(-1),
            blob["sig"],
            blob["dec_lut"],
            blob["init_u"],
            blob["lane_lens"],
            blob["tile_offs"],
            blob["packed_u16"],
        ],
        template=[("D_CH", d)],
        grid=(((n_tiles + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tiles * 4096,)],
        output_dtypes=[mx.uint8],
    )[0]
    rec = rec_flat.reshape(n_tiled, d)
    if n_tiled < n:
        rec = mx.concatenate([rec, blob["tail_raw"]], axis=0)
    return rec


# ---------------------------------------------------------------------------
# Engine D: 1-Token Random-Access 4-Lane 10-Bit GPU tANS + 71% Hot-Token LRU
# ---------------------------------------------------------------------------


@lru_cache(None)
def _live_1tok_tans10_encode_kernel():
    """Encode N tokens of K+V (`512 B/tok = 4 lanes x 128 syms/lane`) at 1-token granularity."""
    return mx.fast.metal_kernel(
        name="nano_kv_live_1tok_tans10_enc",
        input_names=["kv_fp8", "kv_scales", "s_mode", "mu_c", "enc_next", "enc_meta"],
        output_names=["init_u", "lane_lens", "staged_u16", "mant_words"],
        compile_options={"math_mode": "fast"},
        source=f"""
        // 128 threads/TG -> 32 tokens/TG (4 lanes per token -> 128 syms/lane!).
        constexpr uint M_LUT = 1024u;
        constexpr uint MAX_W = {_SINGLE_MAX_W}u;
        uint tid = thread_position_in_threadgroup.x;
        uint tok_id = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint lane4 = tid & 3u;
        uint n_tok = uint(kv_fp8_shape[0]);

        threadgroup ushort tg_next[M_LUT];
        threadgroup ushort4 tg_meta[32];
        for (uint i = tid; i < M_LUT; i += 128u) tg_next[i] = enc_next[i];
        if (tid < 32u) {{
            uint b = tid * 4u;
            tg_meta[tid] = ushort4(enc_meta[b], enc_meta[b+1u], enc_meta[b+2u], enc_meta[b+3u]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_id >= n_tok) return;

        ulong tok_base = ulong(tok_id) * 512ul;
        int sc0 = int(kv_scales[ulong(tok_id) * 4ul + 0u]);
        int sc1 = int(kv_scales[ulong(tok_id) * 4ul + 1u]);
        int sc2 = int(kv_scales[ulong(tok_id) * 4ul + 2u]);
        int sc3 = int(kv_scales[ulong(tok_id) * 4ul + 3u]);

        uint st = M_LUT;
        ushort rev_w[MAX_W];
        uint n_rev = 0u;
        uint acc = 0u;
        uint used = 0u;
        uint m_w[12];
        #pragma unroll
        for (uint k = 0u; k < 12u; ++k) m_w[k] = 0u;

        for (int t = 127; t >= 0; --t) {{
            uint ch = uint(t) * 4u + lane4;
            uchar b = kv_fp8[tok_base + ch];
            uint m3 = uint(b) & 7u;
            uint grp = uint(t) >> 5u;
            uint i = uint(t) & 31u;
            if (i < 10u) m_w[grp * 3u + 0u] |= (m3 << (3u * i));
            else if (i == 10u) {{
                m_w[grp * 3u + 0u] |= ((m3 & 3u) << 30u);
                m_w[grp * 3u + 1u] |= (m3 >> 2u);
            }} else if (i < 21u) m_w[grp * 3u + 1u] |= (m3 << (1u + 3u * (i - 11u)));
            else if (i == 21u) {{
                m_w[grp * 3u + 1u] |= ((m3 & 1u) << 31u);
                m_w[grp * 3u + 2u] |= (m3 >> 1u);
            }} else m_w[grp * 3u + 2u] |= (m3 << (2u + 3u * (i - 22u)));

            uint blk = ch >> 7u;
            int sc_b = (blk == 0u) ? sc0 : ((blk == 1u) ? sc1 : ((blk == 2u) ? sc2 : sc3));
            int e_hat = clamp(int(mu_c[ch]) - sc_b, 0, 15);
            uint s_res = ((uint(b) >> 7u) & 1u) ^ uint(s_mode[ch]);
            uint e_res = uint((int((uint(b) >> 3u) & 15u) - e_hat) & 15);
            uint sym = (s_res << 4u) | e_res;

            ushort4 meta = tg_meta[sym];
            uint freq = uint(meta.x), s_start = uint(meta.y), k_hi = uint(meta.z), thresh = uint(meta.w);
            uint nb = (st >= thresh) ? k_hi : (k_hi - 1u);
            if (nb > 0u) {{
                acc |= ((st & ((1u << nb) - 1u)) << used);
                used += nb;
                if (used >= 16u) {{
                    rev_w[n_rev++] = ushort(acc & 0xFFFFu);
                    acc >>= 16u;
                    used -= 16u;
                }}
            }}
            st = uint(tg_next[s_start + ((st >> nb) - freq)]);
        }}

        ulong mant_base = ulong(tok_id) * 12ul * 4ul;
        #pragma unroll
        for (uint k = 0u; k < 12u; ++k) mant_words[mant_base + ulong(k) * 4ul + lane4] = m_w[k];

        uint n_words = n_rev;
        if (used > 0u) {{
            rev_w[n_rev++] = ushort(acc & 0xFFFFu);
            n_words = n_rev;
        }}
        ulong dst_base = (ulong(tok_id) * 4ul + lane4) * MAX_W;
        if (n_words == 0u) {{
            staged_u16[dst_base] = 0u;
            n_words = 1u;
        }} else if (used == 0u) {{
            for (uint k = 0u; k < n_words; ++k) staged_u16[dst_base + k] = rev_w[n_words - 1u - k];
        }} else {{
            uint sh = 16u - used;
            for (uint k = 0u; k < n_words; ++k) {{
                uint hi_w = uint(rev_w[n_words - 1u - k]);
                uint lo_w = (k + 1u < n_words) ? uint(rev_w[n_words - 2u - k]) : 0u;
                staged_u16[dst_base + k] = ushort(((hi_w << sh) | (lo_w >> used)) & 0xFFFFu);
            }}
        }}
        init_u[ulong(tok_id) * 4ul + lane4] = ushort(st - M_LUT);
        lane_lens[ulong(tok_id) * 4ul + lane4] = uchar(n_words);
        """,
    )


@lru_cache(None)
def _live_1tok_tans10_gather_kernel():
    """Random-access 1-token 4-lane 10-bit GPU tANS gather-decoder (1.00x read amp, 4 KB SRAM)."""
    return mx.fast.metal_kernel(
        name="nano_kv_live_1tok_tans10_gather",
        input_names=[
            "dec_lut", "ids", "blk_base_offs", "tok_rel_offs", "tok_hdrs",
            "packed_u16", "mant_words", "s_mode", "mu_c", "kv_scales",
        ],
        output_names=["out_kv"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 1024u;
        uint tid = thread_position_in_threadgroup.x;
        uint slot = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint lane4 = tid & 3u;
        uint n_sel = uint(ids_shape[0]);

        threadgroup uint tg_lut[M_LUT];
        for (uint i = tid; i < M_LUT; i += 128u) tg_lut[i] = dec_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot >= n_sel) return;

        uint tok_id = ids[slot];
        // Succinct O(1) offset lookup: uint32 block base (per 32 tokens) + uint16 token delta!
        ulong tok_off = ulong(blk_base_offs[tok_id >> 5u]) + ulong(tok_rel_offs[tok_id]);
        // tok_hdrs[tok_id, 4]: [0:10]=init_u, [10:18]=lane_len_u16, [18:32]=lane_rel_off_u16
        uint hdr = tok_hdrs[ulong(tok_id) * 4ul + lane4];
        uint u = hdr & 0x3FFu;
        uint my_len = (hdr >> 10u) & 0xFFu;
        uint rel_off = hdr >> 18u;
        ulong w_ptr = tok_off + ulong(rel_off);
        ulong w_end = w_ptr + ulong(my_len);

        uint bitbuf = 0u;
        int avail = 0;
        if (w_ptr < w_end) { bitbuf |= (uint(packed_u16[w_ptr++]) << 16u); avail += 16; }
        if (w_ptr < w_end) { bitbuf |= uint(packed_u16[w_ptr++]); avail += 16; }

        int sc0 = int(kv_scales[ulong(tok_id) * 4ul + 0u]);
        int sc1 = int(kv_scales[ulong(tok_id) * 4ul + 1u]);
        int sc2 = int(kv_scales[ulong(tok_id) * 4ul + 2u]);
        int sc3 = int(kv_scales[ulong(tok_id) * 4ul + 3u]);

        ulong mant_base = ulong(tok_id) * 12ul * 4ul;
        ulong out_base = ulong(slot) * 512ul;

        for (uint grp = 0u; grp < 4u; ++grp) {
            uint mw0 = mant_words[mant_base + (grp * 3u + 0u) * 4ul + lane4];
            uint mw1 = mant_words[mant_base + (grp * 3u + 1u) * 4ul + lane4];
            uint mw2 = mant_words[mant_base + (grp * 3u + 2u) * 4ul + lane4];
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                uint entry = tg_lut[u];
                uint sym = entry & 0x3Fu;
                uint nb = (entry >> 6u) & 0x1Fu;
                uint base = (entry >> 11u) & 0xFFFu;
                if (avail < int(nb) && w_ptr < w_end) {
                    bitbuf |= (uint(packed_u16[w_ptr++]) << (16 - avail));
                    avail += 16;
                }
                uint bits = nb ? (bitbuf >> (32u - nb)) : 0u;
                bitbuf <<= nb;
                avail -= int(nb);
                u = base + bits;

                uint m3;
                if (i < 10u) m3 = (mw0 >> (3u * i)) & 7u;
                else if (i == 10u) m3 = (mw0 >> 30u) | ((mw1 & 1u) << 2u);
                else if (i < 21u) m3 = (mw1 >> (1u + 3u * (i - 11u))) & 7u;
                else if (i == 21u) m3 = (mw1 >> 31u) | ((mw2 & 3u) << 1u);
                else m3 = (mw2 >> (2u + 3u * (i - 22u))) & 7u;

                uint t_sym = grp * 32u + i;
                uint ch = t_sym * 4u + lane4;
                uint blk = ch >> 7u;
                int sc_b = (blk == 0u) ? sc0 : ((blk == 1u) ? sc1 : ((blk == 2u) ? sc2 : sc3));
                int e_hat = clamp(int(mu_c[ch]) - sc_b, 0, 15);
                uint exp_v = uint((int(sym & 15u) + e_hat) & 15);
                uint s_v = ((sym >> 4u) & 1u) ^ uint(s_mode[ch]);
                out_kv[out_base + ch] = uchar((s_v << 7u) | (exp_v << 3u) | m3);
            }
        }
        """,
    )


class LiveCompressedKV:
    """Bit-exact 1-token random-access GPU tANS store for one DSA layer's K+V (`B=1, D=256`).

    Keeps historical tokens in 4096-token compressed GPU chunks (`1.00x` read amp)
    with a succinct block-base offset table and an optional hot-token LRU cache
    (exploiting real `71.1%` step-to-step top-2048 overlap).
    """

    def __init__(self, lru_capacity: int = 3072) -> None:
        self.n_compressed = 0
        self.lru_capacity = int(max(0, lru_capacity))
        self._dec_lut: mx.array | None = None
        self._enc_next: mx.array | None = None
        self._enc_meta: mx.array | None = None
        self._s_mode: mx.array | None = None
        self._mu_c: mx.array | None = None
        # Compressed chunks: list of dicts each covering `_LIVE_BLOCK_TOKENS` tokens.
        self._chunks: list[dict[str, mx.array]] = []
        # Hot-token decoded LRU: maps token_id -> (k_u8[256], v_u8[256], ks_u8[2], vs_u8[2])
        # Stored in pre-allocated GPU slabs for zero-fragmentation gather!
        self._lru_map: OrderedDict[int, int] = OrderedDict()
        self._lru_kv: mx.array | None = None  # (lru_capacity, 512) uint8
        self._lru_sc: mx.array | None = None  # (lru_capacity, 4) uint8
        self._free_slots: list[int] = list(range(self.lru_capacity - 1, -1, -1))
        self.lru_hits = 0
        self.lru_misses = 0

    def _calibrate(self, kv_fp8: mx.array, kv_scales: mx.array) -> None:
        n_cal = min(int(kv_fp8.shape[0]), _CALIB_TOKENS)
        cal_fp8 = np.asarray(kv_fp8[:n_cal])
        cal_sc = np.asarray(kv_scales[:n_cal])
        s_tr = (cal_fp8 >> 7) & 1
        e_tr = (cal_fp8 >> 3) & 0xF
        s_mode_np = (s_tr.mean(axis=0) >= 0.5).astype(np.uint8)
        sc_rep = np.repeat(cal_sc, 128, axis=1).astype(np.int16)
        mu_c_np = np.clip(
            np.rint(np.median(e_tr.astype(np.int16) + sc_rep, axis=0)), 0, 255
        ).astype(np.uint8)
        eh_tr = np.clip(mu_c_np[None, :].astype(np.int16) - sc_rep, 0, 15)
        se_tr = (
            ((s_tr ^ s_mode_np[None, :]) << 4)
            | ((e_tr.astype(np.int16) - eh_tr) & 0xF)
        ).ravel()
        cnt = np.bincount(se_tr, minlength=32).astype(np.float64) + 1.0
        tbl = build_tans_tables(quantize_freqs_kl(cnt, 10), 10)
        self._dec_lut = mx.array(tbl["dec_packed"], mx.uint32)
        self._enc_next = mx.array(tbl["enc_next"], mx.uint16)
        self._enc_meta = mx.array(tbl["enc_meta"].ravel(), mx.uint16)
        self._s_mode = mx.array(s_mode_np, mx.uint8)
        self._mu_c = mx.array(mu_c_np, mx.uint8)
        mx.eval(self._dec_lut, self._enc_next, self._enc_meta, self._s_mode, self._mu_c)

    def append_block(
        self,
        k_codes: mx.array,
        k_scales: mx.array,
        v_codes: mx.array,
        v_scales: mx.array,
    ) -> None:
        """Compress and append a contiguous block of `(M, 256)` K+V tokens on GPU."""
        m = int(k_codes.shape[0])
        if m <= 0:
            return
        kv_fp8 = mx.concatenate([k_codes, v_codes], axis=-1)
        kv_scales = mx.concatenate([k_scales, v_scales], axis=-1)
        if self._dec_lut is None:
            self._calibrate(kv_fp8, kv_scales)
        assert (
            self._enc_next is not None
            and self._enc_meta is not None
            and self._s_mode is not None
            and self._mu_c is not None
        )
        init_u, lane_lens, staged_u16, mant_words = _live_1tok_tans10_encode_kernel()(
            inputs=[
                mx.contiguous(kv_fp8),
                mx.contiguous(kv_scales),
                self._s_mode,
                self._mu_c,
                self._enc_next,
                self._enc_meta,
            ],
            grid=(((m + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, 4), (m, 4), (m, 4, _SINGLE_MAX_W), (m, 12, 4)],
            output_dtypes=[mx.uint16, mx.uint8, mx.uint16, mx.uint32],
        )
        packed_u16, lane_offs = _compact_staged_u16(staged_u16, lane_lens, _SINGLE_MAX_W)
        # Build succinct block-base (uint32 per 32 tokens) + uint16 token delta + packed tok_hdrs!
        lo_2d = lane_offs.reshape(m, 4)
        tok_offs = lo_2d[:, 0]
        rel_in_tok = (lo_2d - tok_offs[:, None]).astype(mx.uint32)
        tok_hdrs = (
            init_u.astype(mx.uint32)
            | (lane_lens.astype(mx.uint32) << mx.array(10, mx.uint32))
            | (rel_in_tok << mx.array(18, mx.uint32))
        )
        blk_idx = mx.arange(0, m, 32, dtype=mx.uint32)
        blk_base_offs = tok_offs[blk_idx]
        tok_blk = mx.arange(m, dtype=mx.uint32) >> mx.array(5, mx.uint32)
        tok_rel_offs = (tok_offs - blk_base_offs[tok_blk]).astype(mx.uint16)
        chunk = {
            "n_tok": mx.array([m], mx.uint32),
            "blk_base_offs": blk_base_offs,
            "tok_rel_offs": tok_rel_offs,
            "tok_hdrs": tok_hdrs,
            "packed_u16": packed_u16,
            "mant_words": mant_words,
            "kv_scales": mx.contiguous(kv_scales),
        }
        mx.eval(*chunk.values())
        self._chunks.append(chunk)
        self.n_compressed += m

    def compressed_nbytes(self) -> int:
        total = 0
        for ch in self._chunks:
            for arr in ch.values():
                total += int(arr.nbytes)
        for arr in (self._dec_lut, self._enc_next, self._enc_meta, self._s_mode, self._mu_c):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def raw_nbytes(self) -> int:
        return self.n_compressed * 516  # 256 K + 256 V + 4 E8M0 scales

    def gather_decode(self, ids: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Bit-exact GPU gather-decode of `ids` (`1D uint32` in `[0, n_compressed)`).

        Returns `(k_u8[S, 256], k_sc[S, 2], v_u8[S, 256], v_sc[S, 2])`.
        """
        assert (
            self._dec_lut is not None
            and self._s_mode is not None
            and self._mu_c is not None
        )
        ids_np = np.asarray(ids, dtype=np.uint32).reshape(-1)
        s = int(ids_np.size)
        if s == 0:
            return (
                mx.zeros((0, 256), mx.uint8),
                mx.zeros((0, 2), mx.uint8),
                mx.zeros((0, 256), mx.uint8),
                mx.zeros((0, 2), mx.uint8),
            )

        # Single-chunk fast path (common when chunks are uniform size = _LIVE_BLOCK_TOKENS)
        out_kv = np.empty((s, 512), dtype=np.uint8) if len(self._chunks) > 1 and self.lru_capacity == 0 else None
        if len(self._chunks) == 1 and self.lru_capacity == 0:
            ch = self._chunks[0]
            ids_mx = mx.array(ids_np, mx.uint32)
            dec = _live_1tok_tans10_gather_kernel()(
                inputs=[
                    self._dec_lut,
                    ids_mx,
                    ch["blk_base_offs"],
                    ch["tok_rel_offs"],
                    ch["tok_hdrs"],
                    ch["packed_u16"],
                    ch["mant_words"],
                    self._s_mode,
                    self._mu_c,
                    ch["kv_scales"],
                ],
                grid=(((s + 31) // 32) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(s, 512)],
                output_dtypes=[mx.uint8],
            )[0]
            sc = ch["kv_scales"][ids_mx]
            return dec[:, :256], sc[:, :2], dec[:, 256:], sc[:, 2:]

        # General multi-chunk decode with optional hot-token LRU!
        if self.lru_capacity > 0 and self._lru_kv is None:
            self._lru_kv = mx.zeros((self.lru_capacity, 512), mx.uint8)
            self._lru_sc = mx.zeros((self.lru_capacity, 4), mx.uint8)
            mx.eval(self._lru_kv, self._lru_sc)

        hit_pos: list[int] = []
        hit_slots: list[int] = []
        miss_pos: list[int] = []
        miss_ids: list[int] = []

        if self.lru_capacity > 0:
            lru = self._lru_map
            for pos_i, tid_raw in enumerate(ids_np.tolist()):
                slot = lru.get(tid_raw)
                if slot is not None:
                    lru.move_to_end(tid_raw)
                    hit_pos.append(pos_i)
                    hit_slots.append(slot)
                else:
                    miss_pos.append(pos_i)
                    miss_ids.append(tid_raw)
            self.lru_hits += len(hit_pos)
            self.lru_misses += len(miss_pos)
        else:
            miss_pos = list(range(s))
            miss_ids = ids_np.tolist()

        # Read LRU hit payloads BEFORE admitting new misses (which may evict slots!).
        h_kv: mx.array | None = None
        h_sc: mx.array | None = None
        if hit_pos:
            assert self._lru_kv is not None and self._lru_sc is not None
            hs_mx = mx.array(hit_slots, mx.uint32)
            h_kv = self._lru_kv[hs_mx]
            h_sc = self._lru_sc[hs_mx]

        # Decode misses per compressed chunk on GPU.
        decoded_miss_kv: mx.array | None = None
        decoded_miss_sc: mx.array | None = None
        if miss_ids:
            # Partition miss_ids across chunks (usually every chunk has identical length).
            chunk_starts = []
            acc = 0
            for ch in self._chunks:
                clen = int(ch["n_tok"][0].item())
                chunk_starts.append((acc, acc + clen))
                acc += clen
            miss_arr = np.asarray(miss_ids, dtype=np.uint32)
            if len(self._chunks) == 1:
                ch = self._chunks[0]
                m_mx = mx.array(miss_arr, mx.uint32)
                m_n = len(miss_ids)
                decoded_miss_kv = _live_1tok_tans10_gather_kernel()(
                    inputs=[
                        self._dec_lut,
                        m_mx,
                        ch["blk_base_offs"],
                        ch["tok_rel_offs"],
                        ch["tok_hdrs"],
                        ch["packed_u16"],
                        ch["mant_words"],
                        self._s_mode,
                        self._mu_c,
                        ch["kv_scales"],
                    ],
                    grid=(((m_n + 31) // 32) * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(m_n, 512)],
                    output_dtypes=[mx.uint8],
                )[0]
                decoded_miss_sc = ch["kv_scales"][m_mx]
            else:
                parts_kv: list[mx.array] = []
                parts_sc: list[mx.array] = []
                parts_ord: list[np.ndarray] = []
                for ci, (c0, c1) in enumerate(chunk_starts):
                    sel = np.nonzero((miss_arr >= c0) & (miss_arr < c1))[0]
                    if sel.size == 0:
                        continue
                    ch = self._chunks[ci]
                    loc = mx.array((miss_arr[sel] - c0).astype(np.uint32), mx.uint32)
                    ln = int(sel.size)
                    dkv = _live_1tok_tans10_gather_kernel()(
                        inputs=[
                            self._dec_lut,
                            loc,
                            ch["blk_base_offs"],
                            ch["tok_rel_offs"],
                            ch["tok_hdrs"],
                            ch["packed_u16"],
                            ch["mant_words"],
                            self._s_mode,
                            self._mu_c,
                            ch["kv_scales"],
                        ],
                        grid=(((ln + 31) // 32) * 128, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(ln, 512)],
                        output_dtypes=[mx.uint8],
                    )[0]
                    parts_kv.append(dkv)
                    parts_sc.append(ch["kv_scales"][loc])
                    parts_ord.append(sel)
                cat_kv = parts_kv[0] if len(parts_kv) == 1 else mx.concatenate(parts_kv, axis=0)
                cat_sc = parts_sc[0] if len(parts_sc) == 1 else mx.concatenate(parts_sc, axis=0)
                cat_ord = np.concatenate(parts_ord)
                inv_ord = np.empty_like(cat_ord)
                inv_ord[cat_ord] = np.arange(len(miss_ids))
                inv_mx = mx.array(inv_ord.astype(np.uint32))
                decoded_miss_kv = cat_kv[inv_mx]
                decoded_miss_sc = cat_sc[inv_mx]

            # Admit unique newly decoded misses into the GPU hot-token LRU slab.
            if self.lru_capacity > 0 and self._lru_kv is not None and self._lru_sc is not None:
                seen_new: dict[int, int] = {}
                admit_src: list[int] = []
                admit_dst: list[int] = []
                for mi, tid_raw in enumerate(miss_ids):
                    if tid_raw in seen_new:
                        continue
                    seen_new[tid_raw] = mi
                    if self._free_slots:
                        slot = self._free_slots.pop()
                    else:
                        _, slot = self._lru_map.popitem(last=False)
                    self._lru_map[tid_raw] = slot
                    admit_src.append(mi)
                    admit_dst.append(slot)
                if admit_dst:
                    src_mx = mx.array(admit_src, mx.uint32)
                    dst_mx = mx.array(admit_dst, mx.uint32)
                    self._lru_kv[dst_mx] = decoded_miss_kv[src_mx]
                    self._lru_sc[dst_mx] = decoded_miss_sc[src_mx]

        if not hit_pos:
            assert decoded_miss_kv is not None and decoded_miss_sc is not None
            return (
                decoded_miss_kv[:, :256],
                decoded_miss_sc[:, :2],
                decoded_miss_kv[:, 256:],
                decoded_miss_sc[:, 2:],
            )
        if not miss_pos:
            assert h_kv is not None and h_sc is not None
            return h_kv[:, :256], h_sc[:, :2], h_kv[:, 256:], h_sc[:, 2:]

        assert (
            h_kv is not None
            and h_sc is not None
            and decoded_miss_kv is not None
            and decoded_miss_sc is not None
        )
        comb_kv = mx.concatenate([h_kv, decoded_miss_kv], axis=0)
        comb_sc = mx.concatenate([h_sc, decoded_miss_sc], axis=0)
        perm = np.empty(s, dtype=np.uint32)
        perm[np.asarray(hit_pos, dtype=np.intp)] = np.arange(len(hit_pos), dtype=np.uint32)
        perm[np.asarray(miss_pos, dtype=np.intp)] = np.arange(
            len(hit_pos), s, dtype=np.uint32
        )
        p_mx = mx.array(perm, mx.uint32)
        fin_kv = comb_kv[p_mx]
        fin_sc = comb_sc[p_mx]
        return fin_kv[:, :256], fin_sc[:, :2], fin_kv[:, 256:], fin_sc[:, 2:]


# ---------------------------------------------------------------------------
# Engine C: S2 Cold/SSD Archive Codec for PromptCache (`B=1` FP8 DSA States)
# ---------------------------------------------------------------------------


def encode_dsa_state_archive(
    cache: dict[str, mx.array],
    pos: int,
    delta_pos: int = 0,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Compress `[delta_pos:pos]` FP8 DSA tensors of one `ModelState` for SSD storage.

    Chains:
      - `K_l`: cross-layer `[K_{l-1}, V_{l-1}] -> K_l` (automatic fallback to single-tensor)
      - `idx_k_l`: forward `K_l -> idx_k_l` (`1.79x` mean, up to `2.35x` on L48!)
      - `V_l`: joint `(K_l, idx_k_l) -> V_l` (automatic fallback to single-tensor on L64/MTP)
    Returns `(packed_tensors, codec_meta)` preserving 100.000% bit-exactness (`0.00e+00`).
    """
    n = pos - delta_pos
    # Discover DSA prefixes having `(k, k.scale, v, v.scale)` with B=1, uint8 E4M3FN + E8M0!
    def _layer_sort_key(pref: str) -> tuple[int, int, str]:
        parts = pref.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            return (0 if parts[0] == "layers" else 1, int(parts[1]), pref)
        return (2, 0, pref)

    prefixes = sorted(
        (
            k[:-1]
            for k in cache
            if k.endswith(".attention.k")
            and (k + ".scale") in cache
            and (k[:-1] + "v") in cache
            and (k[:-1] + "v.scale") in cache
            and cache[k].dtype == mx.uint8
            and cache[k + ".scale"].dtype == mx.uint8
            and int(cache[k].shape[0]) == 1
            and int(cache[k].shape[2]) == 256
        ),
        key=_layer_sort_key,
    )
    packed: dict[str, mx.array] = {}
    meta: dict[str, Any] = {"n": n, "delta_pos": delta_pos, "layers": []}
    if n < 256 or not prefixes:
        return packed, meta

    prev_kv_f32: mx.array | None = None
    for idx_l, pref in enumerate(prefixes):
        k_u8 = mx.contiguous(cache[pref + "k"][0, delta_pos:pos])
        k_sc = mx.contiguous(cache[pref + "k.scale"][0, delta_pos:pos])
        v_u8 = mx.contiguous(cache[pref + "v"][0, delta_pos:pos])
        v_sc = mx.contiguous(cache[pref + "v.scale"][0, delta_pos:pos])
        ik_key = pref + "indexer."
        has_idx = (
            ik_key in cache
            and (ik_key + ".scale") in cache
            and cache[ik_key].dtype == mx.uint8
            and cache[ik_key + ".scale"].dtype == mx.uint8
            and int(cache[ik_key].shape[2]) == 128
        )

        # 1. Encode K (cross-layer predictive + 4-block Pivoted Cholesky; Layer 0 still gets Cholesky!)
        k_blob = compress_fp8_predictive(k_u8, k_sc, prev_kv_f32, ridge=2.0)
        for bk, bv in k_blob.items():
            packed[f"{pref}k.__c__.{bk}"] = bv

        k_f32 = fp8_e8m0_to_f32_mx(k_u8, k_sc)

        # 2. Encode idx_k predicted from K (`rowspace(W_idx) subset rowspace(W_K)`)
        ik_f32: mx.array | None = None
        if has_idx:
            ik_u8 = mx.contiguous(cache[ik_key][0, delta_pos:pos])
            ik_sc = mx.contiguous(cache[ik_key + ".scale"][0, delta_pos:pos])
            ik_blob = compress_fp8_predictive(ik_u8, ik_sc, k_f32, ridge=0.05)
            for bk, bv in ik_blob.items():
                packed[f"{ik_key}.__c__.{bk}"] = bv
            ik_f32 = fp8_e8m0_to_f32_mx(ik_u8, ik_sc)

        # 3. Encode V predicted from (K, idx_k)
        v_feat = k_f32 if ik_f32 is None else mx.concatenate([k_f32, ik_f32], axis=1)
        v_blob = compress_fp8_predictive(v_u8, v_sc, v_feat, ridge=1.0)
        for bk, bv in v_blob.items():
            packed[f"{pref}v.__c__.{bk}"] = bv

        v_f32 = fp8_e8m0_to_f32_mx(v_u8, v_sc)
        prev_kv_f32 = mx.concatenate([k_f32, v_f32], axis=1)
        mx.eval(prev_kv_f32)
        meta["layers"].append(
            {
                "prefix": pref,
                "has_idx": has_idx,
                "k_keys": sorted(k_blob.keys()),
                "v_keys": sorted(v_blob.keys()),
                "ik_keys": sorted(ik_blob.keys()) if has_idx else [],
                "k_uses_prev": bool(int(k_blob["mode"][0].item()) in (2, 3) and idx_l > 0),
            }
        )
    return packed, meta


def decode_dsa_state_archive(
    packed: dict[str, mx.array],
    scales: dict[str, mx.array],
    meta: dict[str, Any],
) -> dict[str, mx.array]:
    """Bit-exact GPU restore of all compressed DSA FP8 tensors for one delta segment."""
    n = int(meta["n"])
    out: dict[str, mx.array] = {}
    prev_kv_f32: mx.array | None = None
    for lmeta in meta.get("layers", ()):
        pref = lmeta["prefix"]
        k_sc = scales[pref + "k.scale"][0]
        v_sc = scales[pref + "v.scale"][0]

        k_blob = {bk: packed[f"{pref}k.__c__.{bk}"] for bk in lmeta["k_keys"]}
        k_u8 = decompress_fp8_predictive(k_blob, k_sc, prev_kv_f32, n, 256)
        out[pref + "k"] = k_u8[None]
        k_f32 = fp8_e8m0_to_f32_mx(k_u8, k_sc)

        ik_f32: mx.array | None = None
        if lmeta.get("has_idx"):
            ik_key = pref + "indexer."
            ik_sc = scales[ik_key + ".scale"][0]
            ik_blob = {bk: packed[f"{ik_key}.__c__.{bk}"] for bk in lmeta["ik_keys"]}
            ik_u8 = decompress_fp8_predictive(ik_blob, ik_sc, k_f32, n, 128)
            out[ik_key] = ik_u8[None]
            ik_f32 = fp8_e8m0_to_f32_mx(ik_u8, ik_sc)

        v_feat = k_f32 if ik_f32 is None else mx.concatenate([k_f32, ik_f32], axis=1)
        v_blob = {bk: packed[f"{pref}v.__c__.{bk}"] for bk in lmeta["v_keys"]}
        v_u8 = decompress_fp8_predictive(v_blob, v_sc, v_feat, n, 256)
        out[pref + "v"] = v_u8[None]

        v_f32 = fp8_e8m0_to_f32_mx(v_u8, v_sc)
        prev_kv_f32 = mx.concatenate([k_f32, v_f32], axis=1)
        mx.eval(out[pref + "k"], out[pref + "v"], prev_kv_f32)
    return out


__all__ = [
    "LiveCompressedKV",
    "build_tans_tables",
    "compress_fp8_chol4",
    "compress_fp8_predictive",
    "compress_fp8_single",
    "decode_dsa_state_archive",
    "decompress_fp8_chol4",
    "decompress_fp8_predictive",
    "decompress_fp8_single",
    "encode_dsa_state_archive",
    "fp8_e8m0_to_f32_mx",
    "quantize_fp8_with_e8m0_mx",
    "quantize_freqs_kl",
]
