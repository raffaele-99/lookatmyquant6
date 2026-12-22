"""Model-agnostic GPU tANS9, Conway-Sloane E8 lattice, FP8 E4M3/E8M0, and zero-sync LRU primitives."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

E8_LANE_MAX_W = 144  # 144 * 16 = 2304 bits > 128 * 17 = 2176 worst-case bits/lane


def quantize_freqs_kl(counts: np.ndarray, table_log: int = 9) -> np.ndarray:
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


def build_tans_tables(freqs: np.ndarray, table_log: int = 9) -> dict[str, Any]:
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


def pack_fp8_e4m3_e8m0(x: mx.array, block: int = 128) -> tuple[mx.array, mx.array]:
    """Pack `x[..., D]` into E4M3FN `uint8` codes and upward-rounded E8M0 `uint8` block scales."""
    z = x.astype(mx.float32).reshape(*x.shape[:-1], -1, block)
    peak = mx.max(mx.abs(z), -1) / 448.0
    s_u32 = (peak.view(mx.uint32) + 0x7FFFFF) & 0x7F800000
    s_u32 = mx.where(s_u32 == 0, mx.array(0x3F800000, mx.uint32), s_u32)
    s = s_u32.view(mx.float32)
    e8m0 = (s_u32 >> 23).astype(mx.uint8)
    return mx.to_fp8(mx.clip(z / s[..., None], -448.0, 448.0)).reshape(x.shape), e8m0


def fp8_e8m0_to_f32_mx(codes: mx.array, e8m0_scales: mx.array, block: int = 128) -> mx.array:
    """Decode `(..., D)` E4M3FN `uint8` + `(..., D//block)` E8M0 `uint8` scales to FP32 on GPU."""
    lead = codes.shape[:-1]
    d = codes.shape[-1]
    vals = mx.from_fp8(codes, mx.float32).reshape(*lead, d // block, block)
    sc = (e8m0_scales.astype(mx.uint32) << mx.array(23, mx.uint32)).view(mx.float32)
    return (vals * sc[..., None]).reshape(*lead, d)


def nearest_e8_np(x_8d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Conway-Sloane nearest `E_8` quantiser on `(..., 8)` FP32 -> `(u_enc, coset_h, p_hat)`."""
    p0 = np.rint(x_8d)
    d0 = x_8d - p0
    par0 = (np.sum(p0.astype(np.int32), axis=-1) & 1) != 0
    if np.any(par0):
        idx0 = np.argmax(np.abs(d0[par0]), axis=-1)
        rows = np.nonzero(par0)
        sign0 = np.where(d0[(*rows, idx0)] >= 0.0, 1.0, -1.0)
        p0[(*rows, idx0)] += sign0
    err0 = np.sum((x_8d - p0) ** 2, axis=-1)

    y = x_8d - 0.5
    q1 = np.rint(y)
    d1 = y - q1
    par1 = (np.sum(q1.astype(np.int32), axis=-1) & 1) != 0
    if np.any(par1):
        idx1 = np.argmax(np.abs(d1[par1]), axis=-1)
        rows = np.nonzero(par1)
        sign1 = np.where(d1[(*rows, idx1)] >= 0.0, 1.0, -1.0)
        q1[(*rows, idx1)] += sign1
    p1 = q1 + 0.5
    err1 = np.sum((x_8d - p1) ** 2, axis=-1)

    use1 = err1 < err0
    h = use1.astype(np.uint8)
    u = np.where(use1[..., None], q1, p0).astype(np.int32)
    u = np.clip(u, -2047, 2047)
    odd_after = (np.sum(u, axis=-1) & 1) != 0
    if np.any(odd_after):
        u[..., 7] = np.where(odd_after, u[..., 7] - np.where(u[..., 7] > 0, 1, -1), u[..., 7])
    p_hat = u.astype(np.float32) + 0.5 * h[..., None].astype(np.float32)
    u_enc = u.copy()
    u_enc[..., 7] = (u_enc[..., 7] - (u_enc[..., 7] & 1)) // 2
    return u_enc, h, p_hat


def calib_indices(n: int, max_n: int = 4096) -> np.ndarray:
    """Evenly strided calibration sample indices covering `[0, n)`."""
    if n <= max_n:
        return np.arange(n, dtype=np.int32)
    return np.linspace(0, n - 1, max_n, dtype=np.int32)


def fit_ridge_oof_2fold(
    x: np.ndarray, y: np.ndarray, ridge_rel: float = 0.04
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ridge linear map `[x, 1] -> y` and return `(w_full, oof_pred)` for honest OOF R^2 gating."""
    n = x.shape[0]
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    d = x64.shape[1]
    aug = np.concatenate([x64, np.ones((n, 1), dtype=np.float64)], axis=1)
    reg = np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0

    def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        gram = a.T @ a
        tr = float(np.trace(gram[:d, :d])) / max(1, d)
        lam = max(1e-6, ridge_rel * tr)
        return np.linalg.solve(gram + lam * reg, a.T @ b)

    mid = n // 2
    oof = np.empty_like(y64)
    w0 = _solve(aug[:mid], y64[:mid])
    w1 = _solve(aug[mid:], y64[mid:])
    oof[mid:] = aug[mid:] @ w0
    oof[:mid] = aug[:mid] @ w1
    w_full = _solve(aug, y64)
    return w_full.astype(np.float32), oof.astype(np.float32)


@lru_cache(None)
def _compact_lanes_kernel():
    """Scatter variable-length staged per-lane `uint16` streams into a tight 1D buffer."""
    return mx.fast.metal_kernel(
        name="lamq_kv_compact_u16_lanes",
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


def compact_staged_u16(
    staged_u16: mx.array, lane_lens: mx.array, max_w: int = E8_LANE_MAX_W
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


@lru_cache(None)
def ec_e8_encode_kernel():
    """Pure-GPU Conway-Sloane `E_8` quantiser + 4-lane 8-bucket 9-bit tANS encoder (`1.00x` read amp)."""
    return mx.fast.metal_kernel(
        name="lamq_kv_ec_e8_encode",
        input_names=["y_f32", "inv_deltas", "enc_next", "enc_meta"],
        output_names=["init_u", "lane_lens", "staged_u16", "coset_h_u16"],
        compile_options={"math_mode": "fast"},
        source=f"""
        constexpr uint M_LUT = 512u;
        constexpr uint N_BKT = 8u;
        constexpr uint MAX_W = {E8_LANE_MAX_W}u;
        uint tid = thread_position_in_threadgroup.x;
        uint tok_id = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint lane4 = tid & 3u;
        uint n_tok = uint(y_f32_shape[0]);

        threadgroup ushort tg_next[N_BKT * M_LUT];
        threadgroup ushort4 tg_meta[N_BKT * 32u];
        for (uint i = tid; i < N_BKT * M_LUT; i += 128u) tg_next[i] = enc_next[i];
        for (uint i = tid; i < N_BKT * 32u; i += 128u) {{
            uint b = i * 4u;
            tg_meta[i] = ushort4(enc_meta[b], enc_meta[b+1u], enc_meta[b+2u], enc_meta[b+3u]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_id >= n_tok) return;

        uint is_v = lane4 >> 1u;
        float inv_d = inv_deltas[is_v];
        uint blk_start = lane4 * 16u;
        ulong base_y = ulong(tok_id) * 512ul + ulong(blk_start) * 8ul;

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

        uint h_mask = 0u;
        for (int b_loc = 15; b_loc >= 0; --b_loc) {{
            ulong off = base_y + ulong(b_loc) * 8ul;
            float x[8];
            float p0[8], q1[8];
            int s0 = 0, s1 = 0;
            float best_d0 = -1.0f, best_d1 = -1.0f;
            int j0 = 0, j1 = 0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {{
                float xv = y_f32[off + uint(c)] * inv_d;
                x[c] = xv;
                float r0 = rint(xv);
                p0[c] = r0;
                s0 += int(r0);
                float ad0 = abs(xv - r0);
                if (ad0 > best_d0) {{ best_d0 = ad0; j0 = c; }}

                float yv = xv - 0.5f;
                float r1 = rint(yv);
                q1[c] = r1;
                s1 += int(r1);
                float ad1 = abs(yv - r1);
                if (ad1 > best_d1) {{ best_d1 = ad1; j1 = c; }}
            }}
            if ((s0 & 1) != 0) p0[j0] += (x[j0] - p0[j0] >= 0.0f) ? 1.0f : -1.0f;
            if ((s1 & 1) != 0) q1[j1] += ((x[j1] - 0.5f) - q1[j1] >= 0.0f) ? 1.0f : -1.0f;

            float e0 = 0.0f, e1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {{
                float d0 = x[c] - p0[c];
                float d1 = x[c] - (q1[c] + 0.5f);
                e0 += d0 * d0;
                e1 += d1 * d1;
            }}
            bool use1 = (e1 < e0);
            if (use1) h_mask |= (1u << uint(b_loc));

            int u[8];
            int par = 0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {{
                int iv = clamp(int(use1 ? q1[c] : p0[c]), -2047, 2047);
                u[c] = iv;
                par ^= (iv & 1);
            }}
            if (par != 0) u[7] -= (u[7] > 0) ? 1 : -1;
            u[7] = (u[7] - (u[7] & 1)) / 2;

            uint bkt = (is_v * 4u) + ((lane4 & 1u) * 2u) + (uint(b_loc) >> 3u);
            for (int c = 7; c >= 0; --c) {{
                int v = u[c];
                uint sym;
                if (v >= -15 && v <= 15) {{
                    sym = uint(v + 15);
                }} else {{
                    sym = 31u;
                    push_bits(uint(v) & 0xFFFu, 12u);
                }}
                ushort4 meta = tg_meta[bkt * 32u + sym];
                uint freq = uint(meta.x), s_start = uint(meta.y), k_hi = uint(meta.z), thresh = uint(meta.w);
                uint nb = (st >= thresh) ? k_hi : (k_hi - 1u);
                if (nb > 0u) push_bits(st & ((1u << nb) - 1u), nb);
                st = uint(tg_next[bkt * M_LUT + s_start + ((st >> nb) - freq)]);
            }}
        }}

        coset_h_u16[ulong(tok_id) * 4ul + lane4] = ushort(h_mask);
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
def ec_e8_gather_decode_kernel():
    """Random-access 1-token 4-lane 8-bucket 9-bit GPU tANS + exact `E_8` parity gather-decoder."""
    return mx.fast.metal_kernel(
        name="lamq_kv_ec_e8_gather_dec",
        input_names=[
            "ids", "dec_lut", "blk_base_offs", "tok_rel_offs", "init_u4",
            "lens_u8x4", "packed_u16", "coset_h_u16", "deltas_f32",
        ],
        output_names=["out_y_bf16"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 512u;
        uint tid = thread_position_in_threadgroup.x;
        uint slot = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint lane4 = tid & 3u;
        uint n_sel = uint(ids_shape[0]);

        threadgroup uint tg_lut[8u * M_LUT];
        for (uint i = tid; i < 8u * M_LUT; i += 128u) tg_lut[i] = dec_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot >= n_sel) return;

        uint tok_id = ids[slot];
        ulong lbase = ulong(tok_id) * 4ul;
        uint l0 = uint(lens_u8x4[lbase + 0u]);
        uint l1 = uint(lens_u8x4[lbase + 1u]);
        uint l2 = uint(lens_u8x4[lbase + 2u]);
        uint l3 = uint(lens_u8x4[lbase + 3u]);

        uint rel_in_tok = (lane4 == 0u) ? 0u : ((lane4 == 1u) ? l0 : ((lane4 == 2u) ? (l0 + l1) : (l0 + l1 + l2)));
        uint my_len = (lane4 == 0u) ? l0 : ((lane4 == 1u) ? l1 : ((lane4 == 2u) ? l2 : l3));
        uint u = uint(init_u4[lbase + lane4]) & 0x1FFu;
        ulong w_ptr = ulong(blk_base_offs[tok_id >> 5u]) + ulong(tok_rel_offs[tok_id]) + ulong(rel_in_tok);
        ulong w_end = w_ptr + ulong(my_len);

        uint bitbuf = 0u;
        int avail = 0;
        if (w_ptr < w_end) { bitbuf |= (uint(packed_u16[w_ptr++]) << 16u); avail += 16; }
        if (w_ptr < w_end) { bitbuf |= uint(packed_u16[w_ptr++]); avail += 16; }
        auto read_bits = [&](uint nb) -> uint {
            if (nb == 0u) return 0u;
            if (avail < int(nb) && w_ptr < w_end) {
                bitbuf |= (uint(packed_u16[w_ptr++]) << (16 - avail));
                avail += 16;
            }
            uint v = bitbuf >> (32u - nb);
            bitbuf <<= nb;
            avail -= int(nb);
            return v;
        };

        uint h_bits = uint(coset_h_u16[lbase + lane4]);
        uint is_v = lane4 >> 1u;
        float delta = deltas_f32[is_v];
        uint blk_start = lane4 * 16u;
        ulong out_base = ulong(slot) * 512ul + ulong(blk_start) * 8ul;

        for (uint b_loc = 0u; b_loc < 16u; ++b_loc) {
            uint bkt = (is_v * 4u) + ((lane4 & 1u) * 2u) + (b_loc >> 3u);
            float half_shift = ((h_bits >> b_loc) & 1u) ? 0.5f : 0.0f;
            int parity = 0;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                uint entry = tg_lut[bkt * M_LUT + u];
                uint sym = entry & 0x3Fu;
                uint nb = (entry >> 6u) & 0x1Fu;
                uint b_base = (entry >> 11u) & 0xFFFu;
                u = b_base + read_bits(nb);
                int v;
                if (sym < 31u) {
                    v = int(sym) - 15;
                } else {
                    uint raw12 = read_bits(12u);
                    v = (raw12 < 2048u) ? int(raw12) : (int(raw12) - 4096);
                }
                if (c < 7u) {
                    parity ^= (v & 1);
                } else {
                    v = (v * 2) + parity;
                }
                out_y_bf16[out_base + b_loc * 8u + c] = bfloat((float(v) + half_shift) * delta);
            }
        }
        """,
    )


@lru_cache(None)
def ec_e8_decode_compact_kernel():
    """Persistent miss-only EC-E8 decoder (decodes only `miss_cnt[0]` rows with zero CPU syncs)."""
    return mx.fast.metal_kernel(
        name="lamq_kv_ec_e8_dec_compact",
        input_names=[
            "miss_ids", "miss_cnt",
            "dec_lut", "blk_base_offs", "tok_rel_offs", "init_u4",
            "lens_u8x4", "packed_u16", "coset_h_u16", "deltas_f32",
        ],
        output_names=["out_y"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 512u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane4 = tid & 3u;
        uint tok_stride = threads_per_grid.x >> 2u;
        uint tok_start = (threadgroup_position_in_grid.x * 32u) + (tid >> 2u);
        uint n_miss = min(miss_cnt[0], uint(CAP_M));
        if (threadgroup_position_in_grid.x * 32u >= n_miss) return;

        threadgroup uint tg_lut[8u * M_LUT];
        for (uint i = tid; i < 8u * M_LUT; i += 128u) tg_lut[i] = dec_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = tok_start; m < n_miss; m += tok_stride) {
            uint log_id = miss_ids[m];
            uint tok_id = log_id - uint(N_SINK);
            ulong lbase = ulong(tok_id) * 4ul;
            uint l0 = uint(lens_u8x4[lbase + 0u]);
            uint l1 = uint(lens_u8x4[lbase + 1u]);
            uint l2 = uint(lens_u8x4[lbase + 2u]);
            uint l3 = uint(lens_u8x4[lbase + 3u]);

            uint rel_in_tok = (lane4 == 0u) ? 0u : ((lane4 == 1u) ? l0 : ((lane4 == 2u) ? (l0 + l1) : (l0 + l1 + l2)));
            uint my_len = (lane4 == 0u) ? l0 : ((lane4 == 1u) ? l1 : ((lane4 == 2u) ? l2 : l3));
            uint u = uint(init_u4[lbase + lane4]) & 0x1FFu;
            ulong w_ptr = ulong(blk_base_offs[tok_id >> 5u]) + ulong(tok_rel_offs[tok_id]) + ulong(rel_in_tok);
            ulong w_end = w_ptr + ulong(my_len);

            uint bitbuf = 0u;
            int avail = 0;
            if (w_ptr < w_end) { bitbuf |= (uint(packed_u16[w_ptr++]) << 16u); avail += 16; }
            if (w_ptr < w_end) { bitbuf |= uint(packed_u16[w_ptr++]); avail += 16; }
            auto read_bits = [&](uint nb) -> uint {
                if (nb == 0u) return 0u;
                if (avail < int(nb) && w_ptr < w_end) {
                    bitbuf |= (uint(packed_u16[w_ptr++]) << (16 - avail));
                    avail += 16;
                }
                uint v = bitbuf >> (32u - nb);
                bitbuf <<= nb;
                avail -= int(nb);
                return v;
            };

            uint h_bits = uint(coset_h_u16[lbase + lane4]);
            uint is_v = lane4 >> 1u;
            float delta = deltas_f32[is_v];
            uint blk_start = lane4 * 16u;
            ulong out_base = ulong(m) * 512ul + ulong(blk_start) * 8ul;

            for (uint b_loc = 0u; b_loc < 16u; ++b_loc) {
                uint bkt = (is_v * 4u) + ((lane4 & 1u) * 2u) + (b_loc >> 3u);
                float half_shift = ((h_bits >> b_loc) & 1u) ? 0.5f : 0.0f;
                int parity = 0;
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) {
                    uint entry = tg_lut[bkt * M_LUT + u];
                    uint sym = entry & 0x3Fu;
                    uint nb = (entry >> 6u) & 0x1Fu;
                    uint b_base = (entry >> 11u) & 0xFFFu;
                    u = b_base + read_bits(nb);
                    int v;
                    if (sym < 31u) { v = int(sym) - 15; }
                    else { uint raw12 = read_bits(12u); v = (raw12 < 2048u) ? int(raw12) : (int(raw12) - 4096); }
                    if (c < 7u) parity ^= (v & 1);
                    else v = (v * 2) + parity;
                    out_y[out_base + b_loc * 8u + c] = bfloat((float(v) + half_shift) * delta);
                }
            }
        }
        """,
    )


@lru_cache(None)
def gpu_kv_probe_dedupe_256s_kernel():
    """Lock-free deterministic 8-way 2048-slot (+2048 pigeonhole overflow) GPU LRU probe + dedupe."""
    return mx.fast.metal_kernel(
        name="lamq_gpu_kv_probe_dedupe_256s_8w",
        input_names=["selected", "tags_in", "stamps_in", "step_u32", "meta_u32"],
        output_names=[
            "out_slots", "miss_ids", "miss_slots", "miss_cnt",
            "tags_out", "stamps_out", "hit_cnt",
            "scratch_idx", "scratch_j",
        ],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint N_SETS = 256u;
        constexpr uint WAYS = 8u;
        constexpr uint N_SLOTS = N_SETS * WAYS; // 2048
        constexpr uint OV_CAP = 2048u;
        constexpr uint NT = 256u;

        uint lid = thread_position_in_threadgroup.x;
        uint lane = lid & 31u, sg = lid >> 5u;
        uint n_sel = uint(N_SEL);
        uint n_sink = meta_u32[0];
        uint n_comp = meta_u32[1];
        uint limit = meta_u32[2];
        ushort cur_step = ushort(step_u32[0] & 0xFFFFu);

        threadgroup uint tg_tags[N_SLOTS];          //  8 KB
        threadgroup ushort tg_stamps[N_SLOTS];      //  4 KB
        threadgroup atomic_uint tg_set_cnt[N_SETS]; //  1 KB
        threadgroup uint tg_set_off[N_SETS];        //  1 KB
        threadgroup uint tg_scan[9];
        threadgroup atomic_uint tg_hits;
        threadgroup atomic_uint tg_misses;
        threadgroup atomic_uint tg_ovf;

        for (uint i = lid; i < N_SLOTS; i += NT) {
            tg_tags[i] = tags_in[i];
            tg_stamps[i] = stamps_in[i];
        }
        atomic_store_explicit(&tg_set_cnt[lid], 0u, memory_order_relaxed);
        if (lid == 0u) {
            atomic_store_explicit(&tg_hits, 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_misses, 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto hash_set = [&](uint j) -> uint {
            return ((j * 2654435761u) >> 24u) & (N_SETS - 1u);
        };

        uint local_hits = 0u;
        for (uint idx = lid; idx < n_sel; idx += NT) {
            uint j = selected[idx];
            if (j >= limit) {
                out_slots[idx] = 0xFFFFFFFFu;
            } else if (j < n_sink) {
                out_slots[idx] = 0x10000000u | j;
            } else if (j >= n_comp) {
                out_slots[idx] = 0x20000000u | (j - n_comp);
            } else {
                uint st = hash_set(j);
                uint base = st * WAYS;
                uint found = 0xFFFFFFFFu;
                #pragma unroll
                for (uint w = 0u; w < WAYS; ++w) {
                    if (tg_tags[base + w] == j) {
                        found = base + w;
                        break;
                    }
                }
                if (found != 0xFFFFFFFFu) {
                    tg_stamps[found] = cur_step;
                    out_slots[idx] = found;
                    local_hits++;
                } else {
                    out_slots[idx] = 0x80000000u | j;
                    atomic_fetch_add_explicit(&tg_set_cnt[st], 1u, memory_order_relaxed);
                }
            }
        }
        uint sg_h = simd_sum(local_hits);
        if (lane == 0u && sg_h > 0u) atomic_fetch_add_explicit(&tg_hits, sg_h, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Single-pass 256-set prefix scan (1 set per thread!).
        uint c = atomic_load_explicit(&tg_set_cnt[lid], memory_order_relaxed);
        uint sg_ex = simd_prefix_exclusive_sum(c);
        uint sg_tot = simd_sum(c);
        if (lane == 0u) tg_scan[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? tg_scan[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) tg_scan[lane] = ex;
            if (lane == 7u) tg_scan[8] = ex + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_set_off[lid] = tg_scan[sg] + sg_ex;
        uint carry = tg_scan[8];
        atomic_store_explicit(&tg_set_cnt[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (carry > 0u) {
            for (uint idx = lid; idx < n_sel; idx += NT) {
                uint v = out_slots[idx];
                if ((v & 0x80000000u) != 0u && v != 0xFFFFFFFFu) {
                    uint j = v & 0x7FFFFFFFu;
                    uint st = hash_set(j);
                    uint pos = tg_set_off[st] + atomic_fetch_add_explicit(&tg_set_cnt[st], 1u, memory_order_relaxed);
                    scratch_idx[pos] = idx;
                    scratch_j[pos] = j;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            uint st = lid;
            uint cnt = atomic_load_explicit(&tg_set_cnt[st], memory_order_relaxed);
            if (cnt > 0u) {
                uint off = tg_set_off[st];
                uint base = st * WAYS;
                uint ov_j[16];
                uint ov_slot[16];
                uint n_ov_loc = 0u;

                for (uint k = 0u; k < cnt; ++k) {
                    uint idx = scratch_idx[off + k];
                    uint j = scratch_j[off + k];
                    uint slot = 0xFFFFFFFFu;
                    #pragma unroll
                    for (uint w = 0u; w < WAYS; ++w) {
                        if (tg_tags[base + w] == j) { slot = base + w; break; }
                    }
                    if (slot == 0xFFFFFFFFu) {
                        for (uint o = 0u; o < n_ov_loc; ++o) {
                            if (ov_j[o] == j) { slot = ov_slot[o]; break; }
                        }
                    }
                    if (slot != 0xFFFFFFFFu) {
                        out_slots[idx] = slot;
                        continue;
                    }
                    uint best_w = 0xFFFFFFFFu;
                    ushort best_age = 0u;
                    #pragma unroll
                    for (uint w = 0u; w < WAYS; ++w) {
                        uint tag = tg_tags[base + w];
                        if (tag == 0xFFFFFFFFu) { best_w = w; break; }
                        ushort stp = tg_stamps[base + w];
                        if (stp == cur_step) continue;
                        ushort age = ushort(cur_step - stp);
                        if (best_w == 0xFFFFFFFFu || age > best_age) {
                            best_w = w;
                            best_age = age;
                        }
                    }
                    if (best_w != 0xFFFFFFFFu) {
                        slot = base + best_w;
                        tg_tags[slot] = j;
                        tg_stamps[slot] = cur_step;
                    } else {
                        uint ov_p = atomic_fetch_add_explicit(&tg_ovf, 1u, memory_order_relaxed);
                        slot = N_SLOTS + min(ov_p, OV_CAP - 1u);
                        if (n_ov_loc < 16u) { ov_j[n_ov_loc] = j; ov_slot[n_ov_loc] = slot; n_ov_loc++; }
                    }
                    out_slots[idx] = slot;
                    uint mp = atomic_fetch_add_explicit(&tg_misses, 1u, memory_order_relaxed);
                    if (mp < uint(MAX_MISS)) {
                        miss_ids[mp] = j;
                        miss_slots[mp] = slot;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = lid; i < N_SLOTS; i += NT) {
            tags_out[i] = tg_tags[i];
            stamps_out[i] = tg_stamps[i];
        }
        if (lid == 0u) {
            miss_cnt[0] = atomic_load_explicit(&tg_misses, memory_order_relaxed);
            hit_cnt[0] = atomic_load_explicit(&tg_hits, memory_order_relaxed);
        }
        """,
    )


__all__ = [
    "E8_LANE_MAX_W",
    "build_tans_tables",
    "calib_indices",
    "compact_staged_u16",
    "ec_e8_decode_compact_kernel",
    "ec_e8_encode_kernel",
    "ec_e8_gather_decode_kernel",
    "fit_ridge_oof_2fold",
    "fp8_e8m0_to_f32_mx",
    "gpu_kv_probe_dedupe_256s_kernel",
    "nearest_e8_np",
    "pack_fp8_e4m3_e8m0",
    "quantize_freqs_kl",
]
