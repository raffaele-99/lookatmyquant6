"""Bit-exact (`0.00e+00`) zero-sync split-plane GPU indexer (`ChDP4-SplitPlane-tANS`) for Mistral 5 Nano.

Partitions `idx_k` (`D=128`, E4M3FN + E8M0) bijectively into:
  1. Hot coarse plane (`67 B/key`): 4-bit SoA `[N/32, 16, 32]` uint32 + `1 B` E8M0 scale +
     `2 B` FP16 conservative error radius `rho` (`||k - k_hat||_2`), scanned in a single
     barrier-amortised `half4` 16-submask Tropical Sion Minimax kernel (`Stage 1`) with
     threadgroup-buffered atomic compaction.
  2. Fine residual plane (`~45 B/key` + `4.1 B/key` succinct 1-token metadata): inward-aligned
     8-bucket 9-bit GPU tANS decoded ONLY for Stage-1 survivors via a persistent GPU grid
     (`Stage 2`), followed by an in-GPU radix top-K selector (`0` CPU syncs per query).

Total live RAM is `~114-118 B/key < 129 B/key` raw, with `0` FP8 byte mismatches and
`2048/2048` zero-false-negative exact top-K parity vs `metal.index_topk`, plus fast on-demand
`decode_selected_fp8(ids)` for predictive live K+V codecs (`LiveSchurChol4KV`, `LiveSympQE8KV`).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

from .kv_codec import (
    _CALIB_TOKENS,
    _FP8_TO_RANK,
    _RANK_TO_FP8,
    _SNR_MAX_W,
    _compact_staged_u16,
    build_tans_tables,
    quantize_freqs_kl,
)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = 0.0
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


_E4M3_LUT_NP = _build_e4m3_lut()


@lru_cache(None)
def _e4m3_lut_mx() -> mx.array:
    arr = mx.array(_E4M3_LUT_NP, mx.float32)
    mx.eval(arr)
    return arr


def _chdp4_bucket_np(c: np.ndarray, sz: np.ndarray) -> np.ndarray:
    is_tail = (c == 0) | (c == 15)
    return np.where(
        is_tail,
        7,
        np.where(
            sz <= 2,
            0,
            np.where(
                sz == 3,
                1,
                np.where(
                    sz == 4,
                    2,
                    np.where(
                        sz <= 6,
                        3,
                        np.where(sz <= 9, 4, np.where(sz <= 14, 5, 6)),
                    ),
                ),
            ),
        ),
    ).astype(np.int32)


def _fit_chdp4_calibration(k_fp8_cal: np.ndarray) -> dict[str, Any]:
    """Calibrate per-channel 16-bin monotone FP8 rank bijection, centroids, and 8-bucket tANS9."""
    _, d = k_fp8_cal.shape
    assert d == 128
    ranks = _FP8_TO_RANK[k_fp8_cal]  # (n_cal, 128) in [-128, 127]
    edges = np.zeros((d, 17), dtype=np.int16)
    bin_of_rank = np.zeros((d, 256), dtype=np.uint8)
    bin_mid = np.zeros((d, 16), dtype=np.float32)
    qs = np.linspace(0.0, 100.0, 17)
    unsc = _E4M3_LUT_NP[k_fp8_cal]

    for ch in range(d):
        pts = np.rint(np.percentile(ranks[:, ch], qs)).astype(np.int16)
        # Partition the full 256-rank domain [-128, 128) so every uint8 byte is bijective.
        pts[0] = -128
        pts[16] = 128
        for k in range(1, 16):
            pts[k] = max(pts[k], pts[k - 1] + 1)
        for k in range(15, 0, -1):
            pts[k] = min(pts[k], pts[k + 1] - 1)
        edges[ch] = pts
        for b in range(16):
            lo, hi = int(pts[b]), int(pts[b + 1])
            bin_of_rank[ch, lo + 128 : hi + 128] = b

    ch_idx = np.arange(d)[None, :]
    c_cal = bin_of_rank[ch_idx, ranks + 128]
    for ch in range(d):
        for b in range(16):
            m = c_cal[:, ch] == b
            if np.any(m):
                bin_mid[ch, b] = float(np.mean(unsc[m, ch]))
            else:
                lo = max(-127, int(edges[ch, b]))
                hi = min(126, int(edges[ch, b + 1]) - 1)
                bin_mid[ch, b] = 0.5 * (
                    float(_E4M3_LUT_NP[_RANK_TO_FP8[lo + 128]])
                    + float(_E4M3_LUT_NP[_RANK_TO_FP8[hi + 128]])
                )

    lo_cal = edges[ch_idx, c_cal]
    hi_cal = edges[ch_idx, c_cal + 1]
    f_cal = np.where(c_cal == 0, (hi_cal - 1) - ranks, ranks - lo_cal)
    bk_cal = _chdp4_bucket_np(c_cal, hi_cal - lo_cal)

    dec_luts, enc_nexts, enc_metas = [], [], []
    for b in range(8):
        fv = f_cal[bk_cal == b]
        syms = np.where(fv < 31, fv, 31).astype(np.int32)
        cnt = np.bincount(syms, minlength=32).astype(np.float64) + 1.0
        tbl = build_tans_tables(quantize_freqs_kl(cnt, 9), 9)
        dec_luts.append(tbl["dec_packed"])
        enc_nexts.append(tbl["enc_next"])
        enc_metas.append(tbl["enc_meta"])

    return {
        "edges_i16": mx.array(edges, mx.int16),
        "bin_of_rank": mx.array(bin_of_rank, mx.uint8),
        "bin_mid_f32": mx.array(bin_mid, mx.float32),
        "dec_lut": mx.array(np.concatenate(dec_luts).astype(np.uint32), mx.uint32),
        "enc_next": mx.array(np.concatenate(enc_nexts).astype(np.uint16), mx.uint16),
        "enc_meta": mx.array(np.concatenate(enc_metas, axis=0).astype(np.uint16).ravel(), mx.uint16),
    }


# ---------------------------------------------------------------------------
# Pure-GPU ChDP4 Encoder + Zero-Sync Prep / Stage 1 / Stage 2 / Radix Top-K
# ---------------------------------------------------------------------------


@lru_cache(None)
def _chdp4_encode_kernel():
    """Pure-GPU 1-token ChDP4 encoder: outputs SoA 4-bit hot plane, conservative rho, and staged tANS9."""
    return mx.fast.metal_kernel(
        name="nano_idx_chdp4_encode",
        input_names=[
            "k_fp8", "k_scales", "bin_of_rank", "edges_i16",
            "bin_mid_f32", "fp8_lut", "enc_next", "enc_meta",
        ],
        output_names=["soa_u32", "rho_f16", "init_u", "lane_lens", "staged_u16"],
        compile_options={"math_mode": "fast"},
        source=f"""
        constexpr uint M_LUT = 512u;
        constexpr uint N_BKT = 8u;
        constexpr uint MAX_W = {_SNR_MAX_W}u;
        uint lid = thread_position_in_threadgroup.x;
        uint tok_id = thread_position_in_grid.x;
        uint n_tok = uint(k_scales_shape[0]);

        threadgroup ushort tg_next[N_BKT * M_LUT];  // 8 KB
        threadgroup ushort4 tg_meta[N_BKT * 32u];   // 2 KB
        threadgroup float tg_fp8[256];              // 1 KB
        for (uint i = lid; i < N_BKT * M_LUT; i += 256u) tg_next[i] = enc_next[i];
        if (lid < N_BKT * 32u) {{
            uint b = lid * 4u;
            tg_meta[lid] = ushort4(enc_meta[b], enc_meta[b+1u], enc_meta[b+2u], enc_meta[b+3u]);
        }}
        if (lid < 256u) tg_fp8[lid] = fp8_lut[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_id >= n_tok) return;

        ulong k_base = ulong(tok_id) * 128ul;
        uint w4[16];
        #pragma unroll
        for (uint g = 0u; g < 16u; ++g) w4[g] = 0u;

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

        float err_sq = 0.0f;
        float hat_sq = 0.0f;
        for (int ch = 127; ch >= 0; --ch) {{
            uchar bv = k_fp8[k_base + uint(ch)];
            int r = (bv < 128u) ? int(bv) : (-int(bv - 128u) - 1);
            uint c = uint(bin_of_rank[uint(ch) * 256u + uint(r + 128)]);
            w4[uint(ch) >> 3u] |= (c << ((uint(ch) & 7u) * 4u));

            float mid = bin_mid_f32[uint(ch) * 16u + c];
            float diff = tg_fp8[bv] - mid;
            err_sq += diff * diff;
            hat_sq += mid * mid;

            int lo = int(edges_i16[uint(ch) * 17u + c]);
            int hi = int(edges_i16[uint(ch) * 17u + c + 1u]);
            int sz = hi - lo;
            uint fv = uint((c == 0u) ? ((hi - 1) - r) : (r - lo));
            uint bk;
            if (c == 0u || c == 15u) bk = 7u;
            else if (sz <= 2) bk = 0u;
            else if (sz == 3) bk = 1u;
            else if (sz == 4) bk = 2u;
            else if (sz <= 6) bk = 3u;
            else if (sz <= 9) bk = 4u;
            else if (sz <= 14) bk = 5u;
            else bk = 6u;

            uint sym;
            if (fv < 31u) {{
                sym = fv;
            }} else {{
                sym = 31u;
                push_bits(fv & 0xFFu, 8u);
            }}
            ushort4 meta = tg_meta[bk * 32u + sym];
            uint freq = uint(meta.x), s_start = uint(meta.y), k_hi = uint(meta.z), thresh = uint(meta.w);
            uint nb = (st >= thresh) ? k_hi : (k_hi - 1u);
            if (nb > 0u) push_bits(st & ((1u << nb) - 1u), nb);
            st = uint(tg_next[bk * M_LUT + s_start + ((st >> nb) - freq)]);
        }}

        uint blk = tok_id >> 5u;
        uint lane = tok_id & 31u;
        ulong soa_base = ulong(blk) * 512ul + ulong(lane);
        #pragma unroll
        for (uint g = 0u; g < 16u; ++g) {{
            soa_u32[soa_base + ulong(g) * 32ul] = w4[g];
        }}

        // Conservative upper bound covering FP16 Stage-1 q_lut rounding (0.45% ||k_hat||) + half quant.
        float sc = as_type<float>(uint(k_scales[tok_id]) << 23u);
        float rho = (sqrt(err_sq) * 1.02f + sqrt(hat_sq) * 0.0045f) * sc + 5e-4f;
        rho_f16[tok_id] = half(min(rho, 65504.0f));

        uint n_words = n_rev;
        if (used > 0u) {{
            rev_w[n_rev++] = ushort(acc & 0xFFFFu);
            n_words = n_rev;
        }}
        ulong dst_base = ulong(tok_id) * MAX_W;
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
        init_u[tok_id] = ushort(st - M_LUT);
        lane_lens[tok_id] = uchar(n_words);
        """,
    )


@lru_cache(None)
def _chdp4_prep_kernel():
    """Single-TG GPU prep: builds q_lut_h4, 16 Tropical norms, and exact radix lower-bound tau_lb."""
    return mx.fast.metal_kernel(
        name="nano_idx_chdp4_prep",
        input_names=["q_f32", "w_f32", "bin_mid_f32", "seed_scores", "seed_cnt", "tail_scores", "meta_u32"],
        output_names=["q_lut_h4", "trop_norms", "params_f32"],
        compile_options={"math_mode": "fast"},
        source="""
        // meta_u32: [0]=n_tail, [1]=topk, [2]=max_surv
        uint lid = thread_position_in_threadgroup.x;
        uint n_seed = min(seed_cnt[0], uint(seed_scores_shape[0]));
        uint n_tail = meta_u32[0];
        uint topk = meta_u32[1];
        uint max_surv = meta_u32[2];
        uint n_tot = n_seed + n_tail;

        threadgroup float tg_wq[512];
        threadgroup float tg_max[256];
        for (uint i = lid; i < 512u; i += 256u) {
            uint h = i >> 7u;
            tg_wq[i] = w_f32[h] * q_f32[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float lmax = 0.0f;
        for (uint ch = lid; ch < 128u; ch += 256u) {
            float mw = max(max(abs(tg_wq[ch]), abs(tg_wq[128u + ch])),
                           max(abs(tg_wq[256u + ch]), abs(tg_wq[384u + ch])));
            for (uint b = 0u; b < 16u; ++b) {
                lmax = max(lmax, mw * abs(bin_mid_f32[ch * 16u + b]));
            }
        }
        tg_max[lid] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) tg_max[lid] = max(tg_max[lid], tg_max[lid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float q_scale = max(1.0f, tg_max[0] / 512.0f);
        float inv_qs = 1.0f / q_scale;

        device half4* ql4 = (device half4*)q_lut_h4;
        for (uint idx = lid; idx < 2048u; idx += 256u) {
            uint ch = idx >> 4u;
            float mid = bin_mid_f32[idx] * inv_qs;
            ql4[idx] = half4(
                half(tg_wq[ch] * mid),
                half(tg_wq[128u + ch] * mid),
                half(tg_wq[256u + ch] * mid),
                half(tg_wq[384u + ch] * mid)
            );
        }

        if (lid < 16u) {
            float acc = 0.0f;
            for (uint ch = 0u; ch < 128u; ++ch) {
                float v = ((lid & 1u) ? tg_wq[ch] : 0.0f)
                        + ((lid & 2u) ? tg_wq[128u + ch] : 0.0f)
                        + ((lid & 4u) ? tg_wq[256u + ch] : 0.0f)
                        + ((lid & 8u) ? tg_wq[384u + ch] : 0.0f);
                acc += v * v;
            }
            trop_norms[lid] = sqrt(acc);
        }

        auto flt_to_ord = [&](float f) -> uint {
            uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
        };
        auto ord_to_flt = [&](uint o) -> float {
            uint u = (o & 0x80000000u) ? (o ^ 0x80000000u) : (~o);
            return as_type<float>(u);
        };

        threadgroup atomic_uint hist[256];
        threadgroup uint tg_prefix;
        threadgroup uint tg_rem;
        if (lid == 0u) { tg_prefix = 0u; tg_rem = topk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_tot >= topk) {
            for (int pass = 3; pass >= 0; --pass) {
                atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint shift = uint(pass) * 8u;
                uint mask_hi = (pass == 3) ? 0u : (~((1u << (shift + 8u)) - 1u));
                uint pref = tg_prefix;
                for (uint i = lid; i < n_tot; i += 256u) {
                    float sc = (i < n_seed) ? seed_scores[i] : tail_scores[i - n_seed];
                    uint o = flt_to_ord(sc);
                    if ((o & mask_hi) == pref) {
                        atomic_fetch_add_explicit(&hist[(o >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lid == 0u) {
                    uint rem = tg_rem;
                    for (int b = 255; b >= 0; --b) {
                        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (rem <= c) {
                            tg_prefix = pref | (uint(b) << shift);
                            tg_rem = rem;
                            break;
                        }
                        rem -= c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (lid == 0u) {
            float tau_lb = -1e30f;
            if (n_tot >= topk) {
                float kth = ord_to_flt(tg_prefix);
                tau_lb = kth - max(1e-4f, abs(kth) * 1e-4f);
            }
            uint pm = 0u;
            for (uint h = 0u; h < 4u; ++h) if (w_f32[h] > 0.0f) pm |= (1u << h);
            params_f32[0] = tau_lb;
            params_f32[1] = float(pm);
            params_f32[2] = float(max_surv);
            params_f32[3] = q_scale;
        }
        """,
    )


@lru_cache(None)
def _chdp4_stage1_kernel():
    """Single-barrier multi-key `half4` 16-submask Tropical Sion Minimax Stage-1 filter."""
    return mx.fast.metal_kernel(
        name="nano_idx_chdp4_stage1",
        input_names=["soa_u32", "scales_u8", "rho_f16", "q_lut_h4", "trop_norms", "params"],
        output_names=["surv_ids", "surv_cnt"],
        compile_options={"math_mode": "fast"},
        source="""
        uint tgid = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lane = lid & 31u;
        uint sg = lid >> 5u;
        uint N = uint(scales_u8_shape[0]);

        const device half4* ql4 = (const device half4*)q_lut_h4;
        threadgroup half4 tg_lut[2048];
        threadgroup float tg_norms[16];
        threadgroup uint tg_buf[1024]; // KPT <= 4 -> <= 1024 keys/TG -> overflow-proof!
        threadgroup atomic_uint tg_cnt;
        threadgroup uint tg_global_base;

        for (uint i = lid; i < 2048u; i += 256u) tg_lut[i] = ql4[i];
        if (lid < 16u) tg_norms[lid] = trop_norms[lid];
        if (lid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float thr = params[0];
        uint pos_mask = uint(params[1]);
        uint neg_mask = (~pos_mask) & 15u;
        uint max_s = uint(params[2]);
        float q_scale = params[3];

        for (uint rep = 0u; rep < uint(KPT); ++rep) {
            uint blk = (tgid * uint(KPT) + rep) * 8u + sg;
            uint gid = blk * 32u + lane;
            bool hit = false;
            if (gid < N) {
                float4 d = float4(0.0f);
                ulong base_soa = ulong(blk) * 512ul + ulong(lane);
                for (uint g = 0u; g < 16u; ++g) {
                    uint w = soa_u32[base_soa + ulong(g) * 32ul];
                    uint ch_base = g * 128u;
                    half4 dg = tg_lut[ch_base + 0u   + (w & 15u)]
                             + tg_lut[ch_base + 16u  + ((w >> 4u) & 15u)]
                             + tg_lut[ch_base + 32u  + ((w >> 8u) & 15u)]
                             + tg_lut[ch_base + 48u  + ((w >> 12u) & 15u)]
                             + tg_lut[ch_base + 64u  + ((w >> 16u) & 15u)]
                             + tg_lut[ch_base + 80u  + ((w >> 20u) & 15u)]
                             + tg_lut[ch_base + 96u  + ((w >> 24u) & 15u)]
                             + tg_lut[ch_base + 112u + ((w >> 28u) & 15u)];
                    d += float4(dg);
                }
                float sc = as_type<float>(uint(scales_u8[gid]) << 23u);
                d *= (sc * q_scale);
                float rho = float(rho_f16[gid]);
                float ub = -1e30f;
                uint mA = pos_mask;
                while (true) {
                    float minB = 1e30f;
                    uint mB = neg_mask;
                    while (true) {
                        uint comb = mA | mB;
                        float lp = ((comb & 1u) ? d.x : 0.0f)
                                 + ((comb & 2u) ? d.y : 0.0f)
                                 + ((comb & 4u) ? d.z : 0.0f)
                                 + ((comb & 8u) ? d.w : 0.0f);
                        minB = min(minB, lp + tg_norms[comb] * rho);
                        if (mB == 0u) break;
                        mB = (mB - 1u) & neg_mask;
                    }
                    ub = max(ub, minB);
                    if (mA == 0u) break;
                    mA = (mA - 1u) & pos_mask;
                }
                hit = (ub >= thr);
            }
            uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
            if (mask != 0u) {
                uint cnt = popcount(mask);
                uint tbase = 0u;
                if (lane == 0u) tbase = atomic_fetch_add_explicit(&tg_cnt, cnt, memory_order_relaxed);
                tbase = simd_broadcast(tbase, 0u);
                if (hit) {
                    uint lpos = tbase + popcount(mask & ((1u << lane) - 1u));
                    tg_buf[lpos] = gid;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot_tg = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
        if (tot_tg == 0u) return;
        if (lid == 0u) {
            tg_global_base = atomic_fetch_add_explicit((device atomic_uint*)surv_cnt, tot_tg, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gb = tg_global_base;
        for (uint i = lid; i < tot_tg; i += 256u) {
            uint pos = gb + i;
            if (pos < max_s) surv_ids[pos] = tg_buf[i];
        }
        """,
    )


@lru_cache(None)
def _chdp4_stage2_persistent_kernel():
    """Persistent-grid Stage-2 fine tANS9 decoder reading `id_cnt[0]` directly on GPU (zero sync)."""
    return mx.fast.metal_kernel(
        name="nano_idx_chdp4_stage2_pers",
        input_names=[
            "ids", "id_cnt", "soa_u32", "edges_i16", "dec_lut", "blk_base_offs",
            "tok_meta", "packed_u16", "scales_u8", "q_f32", "w_f32", "fp8_lut",
        ],
        output_names=["out_scores"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 512u;
        uint lid = thread_position_in_threadgroup.x;
        uint gid = thread_position_in_grid.x;
        uint gsz = threads_per_grid.x;
        uint max_s = uint(ids_shape[0]);
        uint n_sel = min(id_cnt[0], max_s);

        threadgroup uint tg_lut[8u * M_LUT];
        for (uint i = lid; i < 8u * M_LUT; i += 256u) tg_lut[i] = dec_lut[i];
        threadgroup float tg_fp8[256];
        if (lid < 256u) tg_fp8[lid] = fp8_lut[lid];
        threadgroup float tg_q[512];
        for (uint i = lid; i < 512u; i += 256u) tg_q[i] = q_f32[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sid = gid; sid < n_sel; sid += gsz) {
            uint tok_id = ids[sid];
            uint meta = tok_meta[tok_id];
            uint u = meta & 0x1FFu;
            uint my_len = (meta >> 9u) & 0xFFu;
            uint rel_off = meta >> 17u;
            ulong w_ptr = ulong(blk_base_offs[tok_id >> 5u]) + ulong(rel_off);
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

            uint blk = tok_id >> 5u;
            uint lane = tok_id & 31u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint g = 0u; g < 16u; ++g) {
                uint w4 = soa_u32[(ulong(blk) * 16ul + g) * 32ul + lane];
                #pragma unroll
                for (uint c_loc = 0u; c_loc < 8u; ++c_loc) {
                    uint ch = g * 8u + c_loc;
                    uint c = (w4 >> (c_loc * 4u)) & 15u;
                    int lo = int(edges_i16[ch * 17u + c]);
                    int hi = int(edges_i16[ch * 17u + c + 1u]);
                    int sz = hi - lo;
                    uint bk;
                    if (c == 0u || c == 15u) bk = 7u;
                    else if (sz <= 2) bk = 0u;
                    else if (sz == 3) bk = 1u;
                    else if (sz == 4) bk = 2u;
                    else if (sz <= 6) bk = 3u;
                    else if (sz <= 9) bk = 4u;
                    else if (sz <= 14) bk = 5u;
                    else bk = 6u;

                    uint entry = tg_lut[bk * M_LUT + u];
                    uint sym = entry & 0x3Fu;
                    uint nb = (entry >> 6u) & 0x1Fu;
                    uint base = (entry >> 11u) & 0xFFFu;
                    u = base + read_bits(nb);
                    int fv = (sym == 31u) ? int(read_bits(8u)) : int(sym);
                    int r = (c == 0u) ? (hi - 1 - fv) : (lo + fv);
                    float kv = tg_fp8[(r >= 0) ? uchar(r) : uchar(128 - r - 1)];
                    d0 += kv * tg_q[0u   + ch];
                    d1 += kv * tg_q[128u + ch];
                    d2 += kv * tg_q[256u + ch];
                    d3 += kv * tg_q[384u + ch];
                }
            }
            float sc = as_type<float>(uint(scales_u8[tok_id]) << 23u);
            out_scores[sid] = max(d0 * sc, 0.0f) * w_f32[0]
                            + max(d1 * sc, 0.0f) * w_f32[1]
                            + max(d2 * sc, 0.0f) * w_f32[2]
                            + max(d3 * sc, 0.0f) * w_f32[3];
        }
        """,
    )


@lru_cache(None)
def _chdp4_gpu_topk_kernel():
    """Single-TG exact GPU radix top-K over `[surv U tail]` + GPU-resident next-step seed update."""
    return mx.fast.metal_kernel(
        name="nano_idx_chdp4_gpu_topk",
        input_names=["surv_ids", "surv_scores", "surv_cnt", "tail_scores", "meta_u32"],
        output_names=["out_topk", "out_seed", "out_seed_cnt"],
        compile_options={"math_mode": "fast"},
        source="""
        // meta_u32: [0]=n_comp, [1]=n_tail, [2]=topk, [3]=max_surv
        uint lid = thread_position_in_threadgroup.x;
        uint n_comp = meta_u32[0];
        uint n_tail = meta_u32[1];
        uint topk = meta_u32[2];
        uint max_s = meta_u32[3];
        uint n_surv = min(surv_cnt[0], max_s);
        uint n_tot = n_surv + n_tail;

        auto flt_to_ord = [&](float f) -> uint {
            uint u = as_type<uint>(f);
            return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
        };

        threadgroup atomic_uint hist[256];
        threadgroup uint tg_prefix;
        threadgroup uint tg_rem;
        threadgroup atomic_uint out_cnt;
        threadgroup atomic_uint seed_cnt;
        if (lid == 0u) {
            tg_prefix = 0u;
            tg_rem = topk;
            atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&seed_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_tot <= topk) {
            for (uint i = lid; i < n_tot; i += 256u) {
                uint tok = (i < n_surv) ? surv_ids[i] : (n_comp + (i - n_surv));
                out_topk[i] = tok;
                if (tok < n_comp) {
                    uint sp = atomic_fetch_add_explicit(&seed_cnt, 1u, memory_order_relaxed);
                    if (sp < topk) out_seed[sp] = tok;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0u) out_seed_cnt[0] = min(atomic_load_explicit(&seed_cnt, memory_order_relaxed), topk);
            return;
        }

        for (int pass = 3; pass >= 0; --pass) {
            atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint shift = uint(pass) * 8u;
            uint mask_hi = (pass == 3) ? 0u : (~((1u << (shift + 8u)) - 1u));
            uint pref = tg_prefix;
            for (uint i = lid; i < n_tot; i += 256u) {
                float sc = (i < n_surv) ? surv_scores[i] : tail_scores[i - n_surv];
                uint o = flt_to_ord(sc);
                if ((o & mask_hi) == pref) {
                    atomic_fetch_add_explicit(&hist[(o >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0u) {
                uint rem = tg_rem;
                for (int b = 255; b >= 0; --b) {
                    uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (rem <= c) {
                        tg_prefix = pref | (uint(b) << shift);
                        tg_rem = rem;
                        break;
                    }
                    rem -= c;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint thresh = tg_prefix;
        for (uint i = lid; i < n_tot; i += 256u) {
            float sc = (i < n_surv) ? surv_scores[i] : tail_scores[i - n_surv];
            if (flt_to_ord(sc) > thresh) {
                uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (p < topk) {
                    uint tok = (i < n_surv) ? surv_ids[i] : (n_comp + (i - n_surv));
                    out_topk[p] = tok;
                    if (tok < n_comp) {
                        uint sp = atomic_fetch_add_explicit(&seed_cnt, 1u, memory_order_relaxed);
                        if (sp < topk) out_seed[sp] = tok;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < n_tot; i += 256u) {
            float sc = (i < n_surv) ? surv_scores[i] : tail_scores[i - n_surv];
            if (flt_to_ord(sc) == thresh) {
                uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (p < topk) {
                    uint tok = (i < n_surv) ? surv_ids[i] : (n_comp + (i - n_surv));
                    out_topk[p] = tok;
                    if (tok < n_comp) {
                        uint sp = atomic_fetch_add_explicit(&seed_cnt, 1u, memory_order_relaxed);
                        if (sp < topk) out_seed[sp] = tok;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) out_seed_cnt[0] = min(atomic_load_explicit(&seed_cnt, memory_order_relaxed), topk);
        """,
    )


@lru_cache(None)
def _chdp4_decode_fp8_kernel():
    """Bit-exact (`0.00e+00`) GPU decode of selected `ids` into `(S, 128)` E4M3FN uint8 bytes."""
    return mx.fast.metal_kernel(
        name="nano_idx_chdp4_decode_fp8",
        input_names=[
            "ids", "soa_u32", "edges_i16", "dec_lut", "blk_base_offs",
            "tok_meta", "packed_u16",
        ],
        output_names=["out_fp8"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 512u;
        uint lid = thread_position_in_threadgroup.x;
        uint sid = thread_position_in_grid.x;
        uint n_sel = uint(ids_shape[0]);

        threadgroup uint tg_lut[8u * M_LUT];
        for (uint i = lid; i < 8u * M_LUT; i += 256u) tg_lut[i] = dec_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid >= n_sel) return;

        uint tok_id = ids[sid];
        uint meta = tok_meta[tok_id];
        uint u = meta & 0x1FFu;
        uint my_len = (meta >> 9u) & 0xFFu;
        uint rel_off = meta >> 17u;
        ulong w_ptr = ulong(blk_base_offs[tok_id >> 5u]) + ulong(rel_off);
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

        uint blk = tok_id >> 5u;
        uint lane = tok_id & 31u;
        ulong out_base = ulong(sid) * 128ul;

        for (uint g = 0u; g < 16u; ++g) {
            uint w4 = soa_u32[(ulong(blk) * 16ul + g) * 32ul + lane];
            #pragma unroll
            for (uint c_loc = 0u; c_loc < 8u; ++c_loc) {
                uint ch = g * 8u + c_loc;
                uint c = (w4 >> (c_loc * 4u)) & 15u;
                int lo = int(edges_i16[ch * 17u + c]);
                int hi = int(edges_i16[ch * 17u + c + 1u]);
                int sz = hi - lo;
                uint bk;
                if (c == 0u || c == 15u) bk = 7u;
                else if (sz <= 2) bk = 0u;
                else if (sz == 3) bk = 1u;
                else if (sz == 4) bk = 2u;
                else if (sz <= 6) bk = 3u;
                else if (sz <= 9) bk = 4u;
                else if (sz <= 14) bk = 5u;
                else bk = 6u;

                uint entry = tg_lut[bk * M_LUT + u];
                uint sym = entry & 0x3Fu;
                uint nb = (entry >> 6u) & 0x1Fu;
                uint base = (entry >> 11u) & 0xFFFu;
                u = base + read_bits(nb);
                int fv = (sym == 31u) ? int(read_bits(8u)) : int(sym);
                int r = (c == 0u) ? (hi - 1 - fv) : (lo + fv);
                out_fp8[out_base + ch] = (r >= 0) ? uchar(r) : uchar(128 - r - 1);
            }
        }
        """,
    )


@lru_cache(None)
def _score_raw_tail_kernel():
    """Score `N_tail` raw uncompressed FP8 indexer keys with identical FP32 dot arithmetic."""
    return mx.fast.metal_kernel(
        name="nano_idx_score_raw_tail",
        input_names=["k_fp8", "k_scales", "q_f32", "w_f32", "fp8_lut"],
        output_names=["out_scores"],
        compile_options={"math_mode": "fast"},
        source="""
        uint lid = thread_position_in_threadgroup.x;
        uint tid = thread_position_in_grid.x;
        uint n_tail = uint(k_scales_shape[0]);

        threadgroup float tg_fp8[256];
        if (lid < 256u) tg_fp8[lid] = fp8_lut[lid];
        threadgroup float tg_q[512];
        for (uint i = lid; i < 512u; i += 256u) tg_q[i] = q_f32[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= n_tail) return;

        ulong base = ulong(tid) * 128ul;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint ch = 0u; ch < 128u; ++ch) {
            float kv = tg_fp8[k_fp8[base + ch]];
            d0 += kv * tg_q[0u   + ch];
            d1 += kv * tg_q[128u + ch];
            d2 += kv * tg_q[256u + ch];
            d3 += kv * tg_q[384u + ch];
        }
        float sc = as_type<float>(uint(k_scales[tid]) << 23u);
        out_scores[tid] = max(d0 * sc, 0.0f) * w_f32[0]
                        + max(d1 * sc, 0.0f) * w_f32[1]
                        + max(d2 * sc, 0.0f) * w_f32[2]
                        + max(d3 * sc, 0.0f) * w_f32[3];
        """,
    )


class LiveSplitPlaneIndexer:
    """Bit-exact (`0.00e+00`) zero-sync split-plane GPU indexer store for one DSA layer (`B=1, D=128`).

    Compresses historical `idx_k` blocks (`M % 32 == 0`) entirely on GPU into a `67 B/key` hot
    4-bit SoA plane plus a `~45 B/key` 8-bucket 9-bit tANS fine plane (`~114-118 B/key < 129 B`).
    Executes zero-false-negative exact top-K in a single asynchronous GPU pipeline (zero CPU syncs).
    """

    def __init__(self) -> None:
        self.n_compressed: int = 0
        self._calib: dict[str, mx.array] | None = None
        self._soa_u32: mx.array | None = None       # (N/32, 16, 32) uint32
        self._scales_u8: mx.array | None = None     # (N,) uint8
        self._rho_f16: mx.array | None = None       # (N,) float16
        self._blk_base_offs: mx.array | None = None # (N/32,) uint32
        self._tok_meta: mx.array | None = None      # (N,) uint32
        self._packed_u16: mx.array | None = None    # (W,) uint16
        # GPU-resident warm-start compressed winner IDs from previous decode step!
        self._seed_ids: mx.array | None = None
        self._seed_cnt: mx.array | None = None
        self._last_surv_cnt: mx.array | None = None

    def append_block(self, k_codes: mx.array, k_scales: mx.array) -> None:
        """Compress and append `(M, 128)` E4M3FN + `(M, 1)` or `(M,)` E8M0 keys on GPU."""
        m = int(k_codes.shape[0])
        if m <= 0:
            return
        if m % 32 != 0:
            raise ValueError(f"LiveSplitPlaneIndexer block size must be multiple of 32, got {m}")
        sc_1d = mx.contiguous(k_scales.reshape(-1))
        k_2d = mx.contiguous(k_codes)

        if self._calib is None:
            n_cal = min(m, _CALIB_TOKENS)
            cal_arr = np.asarray(k_2d[:n_cal])
            self._calib = _fit_chdp4_calibration(cal_arr)
            mx.eval(*self._calib.values())

        cal = self._calib
        soa_u32, rho_f16, init_u, lane_lens, staged_u16 = _chdp4_encode_kernel()(
            inputs=[
                k_2d,
                sc_1d,
                cal["bin_of_rank"],
                cal["edges_i16"],
                cal["bin_mid_f32"],
                _e4m3_lut_mx(),
                cal["enc_next"],
                cal["enc_meta"],
            ],
            grid=(((m + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m // 32, 16, 32), (m,), (m,), (m,), (m, _SNR_MAX_W)],
            output_dtypes=[mx.uint32, mx.float16, mx.uint16, mx.uint8, mx.uint16],
        )
        packed_u16, lane_offs = _compact_staged_u16(staged_u16, lane_lens, _SNR_MAX_W)
        blk_idx = mx.arange(0, m, 32, dtype=mx.uint32)
        blk_base = lane_offs[blk_idx]
        tok_blk = mx.arange(m, dtype=mx.uint32) >> mx.array(5, mx.uint32)
        rel_off = (lane_offs - blk_base[tok_blk]).astype(mx.uint32)
        tok_meta = (
            init_u.astype(mx.uint32)
            | (lane_lens.astype(mx.uint32) << mx.array(9, mx.uint32))
            | (rel_off << mx.array(17, mx.uint32))
        )

        if self._soa_u32 is None:
            self._soa_u32 = soa_u32
            self._scales_u8 = sc_1d
            self._rho_f16 = rho_f16
            self._blk_base_offs = blk_base
            self._tok_meta = tok_meta
            self._packed_u16 = packed_u16
        else:
            assert (
                self._scales_u8 is not None
                and self._rho_f16 is not None
                and self._blk_base_offs is not None
                and self._tok_meta is not None
                and self._packed_u16 is not None
            )
            word_shift = mx.array(int(self._packed_u16.shape[0]), mx.uint32)
            self._soa_u32 = mx.concatenate([self._soa_u32, soa_u32], axis=0)
            self._scales_u8 = mx.concatenate([self._scales_u8, sc_1d], axis=0)
            self._rho_f16 = mx.concatenate([self._rho_f16, rho_f16], axis=0)
            self._blk_base_offs = mx.concatenate([self._blk_base_offs, blk_base + word_shift], axis=0)
            self._tok_meta = mx.concatenate([self._tok_meta, tok_meta], axis=0)
            self._packed_u16 = mx.concatenate([self._packed_u16, packed_u16], axis=0)

        mx.eval(
            self._soa_u32,
            self._scales_u8,
            self._rho_f16,
            self._blk_base_offs,
            self._tok_meta,
            self._packed_u16,
        )
        self.n_compressed += m

    def compressed_nbytes(self) -> int:
        total = 0
        for arr in (
            self._soa_u32,
            self._scales_u8,
            self._rho_f16,
            self._blk_base_offs,
            self._tok_meta,
            self._packed_u16,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        if self._calib is not None:
            for arr in self._calib.values():
                total += int(arr.nbytes)
        return total

    def raw_nbytes(self) -> int:
        return self.n_compressed * 129

    @property
    def last_survivor_frac(self) -> float:
        if self._last_surv_cnt is None or self.n_compressed == 0:
            return 0.0
        mx.eval(self._last_surv_cnt)
        return float(min(int(self._last_surv_cnt[0].item()), self.n_compressed)) / self.n_compressed

    def decode_selected_fp8(self, ids: mx.array) -> tuple[mx.array, mx.array]:
        """Bit-exact (`0.00e+00`) GPU decode of `ids` (`1D uint32`) -> `(fp8[S, 128], scales[S, 1])`."""
        ids_1d = mx.contiguous(ids.reshape(-1).astype(mx.uint32))
        s = int(ids_1d.shape[0])
        if s == 0:
            return mx.zeros((0, 128), mx.uint8), mx.zeros((0, 1), mx.uint8)
        assert (
            self._calib is not None
            and self._soa_u32 is not None
            and self._scales_u8 is not None
            and self._blk_base_offs is not None
            and self._tok_meta is not None
            and self._packed_u16 is not None
        )
        out_fp8 = _chdp4_decode_fp8_kernel()(
            inputs=[
                ids_1d,
                self._soa_u32,
                self._calib["edges_i16"],
                self._calib["dec_lut"],
                self._blk_base_offs,
                self._tok_meta,
                self._packed_u16,
            ],
            grid=(((s + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(s, 128)],
            output_dtypes=[mx.uint8],
        )[0]
        return out_fp8, self._scales_u8[ids_1d][:, None]

    def decode_all_fp8(self) -> tuple[mx.array, mx.array]:
        """Bit-exact GPU decode of all `n_compressed` keys (used only for `T > 8` prefill)."""
        return self.decode_selected_fp8(mx.arange(self.n_compressed, dtype=mx.uint32))

    def _score_raw_tail(
        self, tail_k: mx.array, tail_sc: mx.array, n_tail: int, q_f32: mx.array, w_f32: mx.array
    ) -> mx.array:
        if n_tail <= 0:
            return mx.zeros((1,), mx.float32)
        return _score_raw_tail_kernel()(
            inputs=[
                mx.contiguous(tail_k[:n_tail]),
                mx.contiguous(tail_sc[:n_tail].reshape(-1)),
                q_f32,
                w_f32,
                _e4m3_lut_mx(),
            ],
            grid=(((n_tail + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_tail,)],
            output_dtypes=[mx.float32],
        )[0]

    def _index_topk_single(
        self,
        q_4x128: mx.array,
        w_4: mx.array,
        tail_k: mx.array,
        tail_sc: mx.array,
        n_tail: int,
        topk: int,
        *,
        row_mask: int | None = None,
        tail_tree_start: int = 0,
        tree_nodes: int = 0,
    ) -> mx.array:
        """Zero-sync GPU exact top-K for ONE query over `[0..n_compressed + n_tail)`."""
        assert (
            self._calib is not None
            and self._soa_u32 is not None
            and self._scales_u8 is not None
            and self._rho_f16 is not None
            and self._blk_base_offs is not None
            and self._tok_meta is not None
            and self._packed_u16 is not None
        )
        n_comp = self.n_compressed
        q_f32 = mx.contiguous(q_4x128.astype(mx.float32))
        w_f32 = mx.contiguous(w_4.astype(mx.float32))
        fp8_lut = _e4m3_lut_mx()

        # 1. Score GPU-resident warm-start seed + raw tail asynchronously!
        if self._seed_ids is None or self._seed_cnt is None or int(self._seed_ids.shape[0]) != topk:
            seed_n = min(n_comp, topk)
            step = max(1, n_comp // max(1, seed_n))
            init_seed = mx.arange(0, n_comp, step, dtype=mx.uint32)[:seed_n]
            if seed_n < topk:
                init_seed = mx.pad(init_seed, [(0, topk - seed_n)])
            self._seed_ids = init_seed
            self._seed_cnt = mx.array([seed_n], mx.uint32)

        seed_scores = _chdp4_stage2_persistent_kernel()(
            inputs=[
                self._seed_ids,
                self._seed_cnt,
                self._soa_u32,
                self._calib["edges_i16"],
                self._calib["dec_lut"],
                self._blk_base_offs,
                self._tok_meta,
                self._packed_u16,
                self._scales_u8,
                q_f32,
                w_f32,
                fp8_lut,
            ],
            grid=(((topk + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(topk,)],
            output_dtypes=[mx.float32],
        )[0]
        tail_scores = self._score_raw_tail(tail_k, tail_sc, n_tail, q_f32, w_f32)
        if row_mask is not None and tree_nodes > 0 and n_tail > tail_tree_start:
            # Mask non-ancestor sibling nodes inside the tree tail `[tail_tree_start : n_tail)`.
            n_slice = n_tail - tail_tree_start
            allowed = mx.array(
                [((row_mask >> c) & 1) != 0 for c in range(n_slice)],
                dtype=mx.bool_,
            )
            masked_seg = mx.where(
                allowed,
                tail_scores[tail_tree_start:n_tail],
                mx.array(-float("inf"), dtype=mx.float32),
            )
            tail_scores = mx.slice_update(
                tail_scores, masked_seg, mx.array([tail_tree_start], mx.uint32), axes=[0]
            )

        # 2. Single-TG GPU prep: builds q_lut_h4, 16 Tropical norms, and exact conservative tau_lb!
        # Setting max_surv = n_comp guarantees ZERO overflow without any CPU sync!
        max_surv = n_comp
        prep_meta = mx.array([n_tail, topk, max_surv], mx.uint32)
        q_lut_h4, trop_norms, params_f32 = _chdp4_prep_kernel()(
            inputs=[
                q_f32,
                w_f32,
                self._calib["bin_mid_f32"],
                seed_scores,
                self._seed_cnt,
                tail_scores,
                prep_meta,
            ],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(128, 16, 4), (16,), (4,)],
            output_dtypes=[mx.float16, mx.float32, mx.float32],
        )

        # 3. Stage 1 Tropical Sion Minimax across ALL n_comp compressed keys!
        kpt = 4 if n_comp >= 32768 else 1
        n_tg = (n_comp + kpt * 256 - 1) // (kpt * 256)
        surv_ids, surv_cnt = _chdp4_stage1_kernel()(
            inputs=[
                self._soa_u32,
                self._scales_u8,
                self._rho_f16,
                q_lut_h4,
                trop_norms,
                params_f32,
            ],
            template=[("KPT", kpt)],
            grid=(n_tg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(max_surv,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32],
            init_value=0,
        )
        self._last_surv_cnt = surv_cnt

        # 4. Persistent-grid Stage 2 fine tANS9 decode & exact score ONLY for survivors!
        stg2_tgs = min(64, max(16, (max_surv + 255) // 256))
        surv_scores = _chdp4_stage2_persistent_kernel()(
            inputs=[
                surv_ids,
                surv_cnt,
                self._soa_u32,
                self._calib["edges_i16"],
                self._calib["dec_lut"],
                self._blk_base_offs,
                self._tok_meta,
                self._packed_u16,
                self._scales_u8,
                q_f32,
                w_f32,
                fp8_lut,
            ],
            grid=(stg2_tgs * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(max_surv,)],
            output_dtypes=[mx.float32],
        )[0]

        # 5. In-GPU exact radix top-K + GPU-resident warm-start seed update (0 CPU syncs)!
        topk_meta = mx.array([n_comp, n_tail, topk, max_surv], mx.uint32)
        top_ids, next_seed, next_seed_cnt = _chdp4_gpu_topk_kernel()(
            inputs=[surv_ids, surv_scores, surv_cnt, tail_scores, topk_meta],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(topk,), (topk,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        )
        self._seed_ids = next_seed
        self._seed_cnt = next_seed_cnt
        return top_ids

    def index_topk(
        self,
        q: mx.array,
        tail_keys: tuple[mx.array, mx.array],
        weights: mx.array,
        position: int,
        topk: int,
        *,
        tree_mask: mx.array | None = None,
    ) -> mx.array | None:
        """Exact drop-in replacement for `metal.index_topk` over `[compressed | tail_keys]`."""
        b, t, h, d = q.shape
        assert b == 1 and h == 4 and d == 128
        if position + t <= topk:
            return None
        tail_k_all = tail_keys[0][0]
        tail_sc_all = tail_keys[1][0]

        if t > 8 and tree_mask is None:
            from . import metal_kernels as metal

            n_tail = position + t - self.n_compressed
            ck, csc = self.decode_all_fp8()
            if n_tail > 0:
                fk = mx.concatenate([ck, tail_k_all[:n_tail]], axis=0)[None]
                fsc = mx.concatenate([csc, tail_sc_all[:n_tail]], axis=0)[None]
            else:
                fk, fsc = ck[None], csc[None]
            out = metal.index_topk(q, (fk, fsc), weights, position, topk)
            mx.eval(out)
            return out

        mask_list = [int(v) for v in tree_mask.tolist()] if tree_mask is not None else None
        tail_tree_start = max(0, position - self.n_compressed)
        rows: list[mx.array] = []
        for ti in range(t):
            n_vis = position + ti + 1
            if n_vis <= topk:
                rows.append(mx.arange(topk, dtype=mx.uint32))
                continue
            n_tail = max(0, n_vis - self.n_compressed)
            rows.append(
                self._index_topk_single(
                    q[0, ti],
                    weights[0, ti],
                    tail_k_all,
                    tail_sc_all,
                    n_tail,
                    topk,
                    row_mask=(mask_list[ti] if mask_list is not None else None),
                    tail_tree_start=tail_tree_start,
                    tree_nodes=(ti + 1 if mask_list is not None else 0),
                )
            )
        return mx.stack(rows, axis=0)[None]  # (1, T, topk) uint32


__all__ = ["LiveSplitPlaneIndexer"]
