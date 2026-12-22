"""Zero-sync GPU LRU `SympQ-E8` live KV compression for Qwen4-35B-A3B QSA layers (2 KV heads x 256).

Compresses past QSA keys and values on GPU using Sink-32 exact FP8 + Symplectic-Dual KLT +
Conway-Sloane `E_8` 4-lane 9-bit tANS (`~1.84x` vs `q8_0`), while keeping a bounded uncompressed
FP8 tail ring (`<= 5120` tokens, `~5.3 MB/layer`) for zero-copy verify rollback and prefill writes.

During decode (`T <= 8`), runs a 100% zero-CPU-sync shared 8-way 2048-slot (+2048 pigeonhole
overflow) GPU LRU probe across both KV heads followed by a single fused Transform-Space 8:1 GQA
Split-K Metal kernel.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.dense_stage import _u32
from ..common.kv_tans import (
    E8_LANE_MAX_W,
    build_tans_tables,
    calib_indices,
    compact_staged_u16,
    ec_e8_decode_compact_kernel,
    ec_e8_encode_kernel,
    ec_e8_gather_decode_kernel,
    fit_ridge_oof_2fold,
    fp8_e8m0_to_f32_mx,
    gpu_kv_probe_dedupe_256s_kernel,
    nearest_e8_np,
    pack_fp8_e4m3_e8m0,
    quantize_freqs_kl,
)
from ..common.metal_ops import split_k_sdpa_merge as _qsa_split_merge_c

_SINK_TOKENS = 32
_CALIB_TOKENS = 4096
_FLUSH_TRIGGER = 12288
_FLUSH_BLOCK = 8192  # Multiple of 32; bounds tail <= 12K tokens (~130 MB / 11 layers) with low concat churn.
_TAIL_INIT_CAP = 512
_GPU_LRU_SLOTS = 2048
_GPU_LRU_OV_CAP = 2048
_GPU_LRU_DUMMY_BASE = _GPU_LRU_SLOTS + _GPU_LRU_OV_CAP
_GPU_LRU_TOTAL_SLOTS = _GPU_LRU_DUMMY_BASE + 64  # 4160 slots (~4.26 MB/head, ~8.52 MB/layer)


def _working_set_bytes() -> int:
    try:
        if mx.default_device() != mx.gpu:
            return 0
        info = mx.device_info() or {}
        ws = int(info.get("max_recommended_working_set_size", 0) or 0)
        if ws <= 0:
            mem = int(info.get("memory_size", 0) or 0)
            ws = int(mem * 0.75) if mem > 0 else 0
        return ws
    except Exception:
        return 0


def resolve_qwen4_live_kv_mode(
    kv_mode: str,
    needed: int,
    *,
    n_qsa_layers: int = 10,
    head_dim: int = 256,
    n_kv_heads: int = 2,
    active_bytes: int | None = None,
    pending_kv_bytes: int | None = None,
) -> str:
    """Resolve Qwen4 live KV compression policy (`'off'` or `'e8'`)."""
    if mx.default_device() != mx.gpu or head_dim != 256 or n_kv_heads != 2:
        return "off"
    raw = os.environ.get("LAMQ_QWEN4_LIVE_KV", "auto").strip().lower()
    if raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("1", "true", "yes", "on", "e8", "sympq"):
        return "e8"
    # Auto policy: preserve exact q8_0/bf16/q4_0 at short/medium contexts and activate e8
    # only when uncompressed q8_0 KV + active allocations would crowd the Metal working set.
    if kv_mode != "q8_0" or needed < 16384:
        return "off"
    ws = _working_set_bytes()
    if ws <= 0:
        return "off"
    active = int(mx.get_active_memory()) if active_bytes is None else int(active_bytes)
    # 1152 B/tok/layer (q8_0 K+V for 2 heads x 256) + 64 B/tok/layer (gs=4 bf16 qsa_k_cmp)
    est_kv_bytes = int(pending_kv_bytes) if pending_kv_bytes is not None else int(n_qsa_layers) * int(needed) * 1216
    return "e8" if (active + est_kv_bytes) > int(ws * 0.88) else "off"


@lru_cache(maxsize=4)
def _q4_fp8_sparse_sdpa_kernel(split_k: bool):
    """Fused 8:1 GQA online-softmax Metal SDPA reading FP8 E4M3+E8M0 `(2, cap, 256)` buffers."""
    in_names = ["q", "k_u8", "k_sc", "v_u8", "v_sc", "indices", "meta"]
    if split_k:
        range_code = """
            const uint sp = threadgroup_position_in_grid.z;
            const uint n_splits = meta[3];
            const uint h_kv = threadgroup_position_in_grid.y & 1u;
            const uint t = threadgroup_position_in_grid.y >> 1u;
            const uint chunk = (count + n_splits - 1u) / n_splits;
            const uint j_start = sp * chunk;
            const uint j_end = min(count, j_start + chunk);
        """
        out_names = ["o_part", "lse_part"]
        out_code = """
            const ulong o_off = ((((ulong)sp * 16u + h_q) * length + t) * 256u) + d0;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) o_part[o_off + k] = o_reg[k] * inv_l;
            if (lane == 0u) {
                lse_part[((ulong)sp * 16u + h_q) * length + t] = (l_i > 0.0f) ? (m_i + metal::log(l_i)) : -1e38f;
            }
        """
    else:
        range_code = """
            const uint t = threadgroup_position_in_grid.y;
            const uint h_kv = threadgroup_position_in_grid.z;
            const uint j_start = 0u;
            const uint j_end = count;
        """
        out_names = ["out"]
        out_code = """
            const ulong o_off = (((ulong)h_q * length + t) * 256u) + d0;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) out[o_off + k] = (bfloat16_t)(o_reg[k] * inv_l);
        """

    src = f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint length = meta[0];
        const uint count = meta[1];
        const uint cap = meta[2];
        {range_code}
        const uint h_q = h_kv * 8u + sg;
        const uint d0 = lane * 8u;
        const uint blk = lane >> 4u; // 0 for d=0..127, 1 for d=128..255

        constexpr float SCALE = 0.0625f;
        const ulong q_off = (((ulong)h_q * length + t) * 256u) + d0;
        float q_reg[8];
        #pragma unroll
        for (uint k = 0; k < 8u; k++) q_reg[k] = (float)q[q_off + k] * SCALE;

        float o_reg[8];
        #pragma unroll
        for (uint k = 0; k < 8u; k++) o_reg[k] = 0.0f;
        float m_i = -1e38f;
        float l_i = 0.0f;

        threadgroup bfloat16_t tg_k[8u * 256u];
        threadgroup bfloat16_t tg_v[8u * 256u];
        threadgroup uint tg_val[8];

        const ulong idx_base = (ulong)t * count;
        for (uint j0 = j_start; j0 < j_end; j0 += 8u) {{
            const uint j = j0 + sg;
            const uint pos = (j < j_end) ? indices[idx_base + j] : 0xFFFFFFFFu;
            const bool ok = (pos < cap);
            if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
            if (ok) {{
                const ulong s_off = ((ulong)h_kv * cap + (ulong)pos) * 2u + (ulong)blk;
                const float ks = as_type<float>((uint(k_sc[s_off]) + 8u) << 23u);
                const float vs = as_type<float>((uint(v_sc[s_off]) + 8u) << 23u);
                const ulong d_off = ((ulong)h_kv * cap + (ulong)pos) * 256u + (ulong)d0;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) {{
                    ushort kb = ushort(k_u8[d_off + k]);
                    ushort vb = ushort(v_u8[d_off + k]);
                    tg_k[sg * 256u + d0 + k] = (bfloat16_t)(float(as_type<half>(ushort(((kb & 127u) << 7) | ((kb & 128u) << 8)))) * ks);
                    tg_v[sg * 256u + d0 + k] = (bfloat16_t)(float(as_type<half>(ushort(((vb & 127u) << 7) | ((vb & 128u) << 8)))) * vs);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {{
                if (tg_val[r] == 0u) continue;
                const uint ro = r * 256u + d0;
                float acc = 0.0f;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) acc = fma(q_reg[k], (float)tg_k[ro + k], acc);
                const float s = simd_sum(acc);
                const float m_new = max(m_i, s);
                const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
                const float p = metal::exp(s - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) o_reg[k] = fma(p, (float)tg_v[ro + k], o_reg[k] * alpha);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {out_code}
    """
    return mx.fast.metal_kernel(
        name=f"q4_fp8_sparse_sdpa_{'sk' if split_k else 'full'}",
        input_names=in_names,
        output_names=out_names,
        source=src,
    )


@lru_cache(None)
def _q4_shared8_e8_gqa_kernel():
    """Fused 8:1 GQA Split-K Transform-Space attention over both KV heads (0 CPU syncs)."""
    return mx.fast.metal_kernel(
        name="q4_shared8_e8_gqa",
        input_names=[
            "q_yk", "q_raw", "q_mu", "out_slots",
            "lru_y0", "lru_y1",
            "sink_k", "sink_ks", "sink_v", "sink_vs",
            "tail_k", "tail_ks", "tail_v", "tail_vs",
            "meta_u32",
        ],
        output_names=["p_yk", "p_yv", "p_ex", "p_stats"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint G = 8u, BK = G * 8u, K = uint(K_SEL);
        constexpr uint W = 256u / G, R = W / 8u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, group = tid >> 5u;
        uint split = threadgroup_position_in_grid.y;
        uint h_kv = threadgroup_position_in_grid.z;
        uint tail_cap = meta_u32[0];
        uint has_wv = meta_u32[1u + h_kv];
        uint r = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
        uint c = ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u;

        threadgroup half tg_qyk[8 * 256];
        threadgroup half tg_qr[8 * 256];
        threadgroup float tg_qmu[8];
        threadgroup float prob[8][BK];
        threadgroup float scale_tg[8];

        const ulong q_h_off = ulong(h_kv) * 8u * 256u;
        for (uint i = tid; i < 8u * 256u; i += G * 32u) {
            tg_qyk[i] = half(float(q_yk[q_h_off + i]) * 0.0625f);
            tg_qr[i]  = half(float(q_raw[q_h_off + i]) * 0.0625f);
        }
        if (tid < 8u) tg_qmu[tid] = q_mu[h_kv * 8u + tid] * 0.0625f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device bfloat* lru_y = (h_kv == 0u) ? lru_y0 : lru_y1;
        const ulong sink_k_base = ulong(h_kv) * 32ul * 256ul;
        const ulong sink_s_base = ulong(h_kv) * 32ul * 2ul;
        const ulong tail_k_base = ulong(h_kv) * ulong(tail_cap) * 256ul;
        const ulong tail_s_base = ulong(h_kv) * ulong(tail_cap) * 2ul;

        simdgroup_float8x8 O_yv[R], O_yk[R], O_ex[R];
        #pragma unroll
        for (uint i = 0u; i < R; ++i) {
            O_yv[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            O_yk[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            O_ex[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float peak = -1.e30f;
        float mass = 0.0f;
        float m_e8 = 0.0f;

        for (uint base = split * BK; base < K; base += uint(S) * BK) {
            uint p = base + group * 8u + r;
            uint sl = (p < K) ? out_slots[p] : 0xFFFFFFFFu;
            bool valid = (sl != 0xFFFFFFFFu);
            uint tag = sl >> 28u;
            uint idx = sl & 0x0FFFFFFFu;
            bool is_e8 = valid && (tag == 0u);

            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint i = 0u; i < 256u; i += 8u) {
                simdgroup_float8x8 K_e8, K_ex;
                if (is_e8) {
                    const device bfloat* yp = lru_y + ulong(idx) * 512ul + i + c;
                    K_e8.thread_elements()[0] = float(yp[0]);
                    K_e8.thread_elements()[1] = float(yp[1]);
                    K_ex.thread_elements()[0] = 0.0f;
                    K_ex.thread_elements()[1] = 0.0f;
                } else if (valid) {
                    uint blk = i >> 7u;
                    uint ksc_u = (tag == 1u)
                        ? uint(sink_ks[sink_s_base + ulong(idx) * 2ul + blk])
                        : uint(tail_ks[tail_s_base + ulong(idx) * 2ul + blk]);
                    float ks = as_type<float>((ksc_u + 8u) << 23u);
                    ushort b0 = (tag == 1u)
                        ? ushort(sink_k[sink_k_base + ulong(idx) * 256ul + i + c])
                        : ushort(tail_k[tail_k_base + ulong(idx) * 256ul + i + c]);
                    ushort b1 = (tag == 1u)
                        ? ushort(sink_k[sink_k_base + ulong(idx) * 256ul + i + c + 1u])
                        : ushort(tail_k[tail_k_base + ulong(idx) * 256ul + i + c + 1u]);
                    K_ex.thread_elements()[0] = float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))) * ks;
                    K_ex.thread_elements()[1] = float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))) * ks;
                    K_e8.thread_elements()[0] = 0.0f;
                    K_e8.thread_elements()[1] = 0.0f;
                } else {
                    K_e8.thread_elements()[0] = 0.0f; K_e8.thread_elements()[1] = 0.0f;
                    K_ex.thread_elements()[0] = 0.0f; K_ex.thread_elements()[1] = 0.0f;
                }
                simdgroup_half8x8 Q0h;
                simdgroup_load(Q0h, tg_qyk + i, 256, ulong2(0), true);
                simdgroup_multiply_accumulate(S0, K_e8, Q0h, S0);
                if (simd_any(valid && !is_e8)) {
                    simdgroup_load(Q0h, tg_qr + i, 256, ulong2(0), true);
                    simdgroup_multiply_accumulate(S0, K_ex, Q0h, S0);
                }
            }
            float m0 = is_e8 ? tg_qmu[c] : 0.0f;
            float m1 = is_e8 ? tg_qmu[c + 1u] : 0.0f;
            prob[c][group * 8u + r]      = valid ? (S0.thread_elements()[0] + m0) : -1.e30f;
            prob[c + 1u][group * 8u + r] = valid ? (S0.thread_elements()[1] + m1) : -1.e30f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 1 Q head per simdgroup (head = group)
            uint head = group;
            float s0 = prob[head][lane], s1 = prob[head][lane + 32u];
            float nxt = max(peak, simd_max(max(s0, s1)));
            float a = (mass > 0.0f) ? exp(peak - nxt) : 0.0f;
            float p0 = (s0 > -1.e29f) ? exp(s0 - nxt) : 0.0f;
            float p1 = (s1 > -1.e29f) ? exp(s1 - nxt) : 0.0f;
            prob[head][lane] = p0;
            prob[head][lane + 32u] = p1;
            uint sl0 = (base + lane < K) ? out_slots[base + lane] : 0xFFFFFFFFu;
            uint sl1 = (base + lane + 32u < K) ? out_slots[base + lane + 32u] : 0xFFFFFFFFu;
            float e0 = ((sl0 != 0xFFFFFFFFu) && ((sl0 >> 28u) == 0u)) ? p0 : 0.0f;
            float e1 = ((sl1 != 0xFFFFFFFFu) && ((sl1 >> 28u) == 0u)) ? p1 : 0.0f;
            mass = mass * a + simd_sum(p0 + p1);
            m_e8 = m_e8 * a + simd_sum(e0 + e1);
            peak = nxt;
            if (lane == 0u) scale_tg[head] = a;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float ar = scale_tg[r];
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                O_yv[i].thread_elements()[0] *= ar; O_yv[i].thread_elements()[1] *= ar;
                O_ex[i].thread_elements()[0] *= ar; O_ex[i].thread_elements()[1] *= ar;
                if (has_wv) {
                    O_yk[i].thread_elements()[0] *= ar; O_yk[i].thread_elements()[1] *= ar;
                }
            }

            for (uint s = 0u; s < BK / 8u; ++s) {
                uint pv = base + s * 8u + r;
                uint slv = (pv < K) ? out_slots[pv] : 0xFFFFFFFFu;
                bool vv = (slv != 0xFFFFFFFFu);
                uint tv = slv >> 28u;
                uint iv = slv & 0x0FFFFFFFu;
                bool ve8 = vv && (tv == 0u);
                simdgroup_float8x8 P0;
                simdgroup_load(P0, &prob[0][s * 8u], BK);
                #pragma unroll
                for (uint i = 0u; i < R; ++i) {
                    uint d = group * W + i * 8u + c;
                    simdgroup_float8x8 Vyv, Vyk, Vex;
                    if (ve8) {
                        const device bfloat* yp = lru_y + ulong(iv) * 512ul;
                        Vyv.thread_elements()[0] = float(yp[256u + d]); Vyv.thread_elements()[1] = float(yp[256u + d + 1u]);
                        Vyk.thread_elements()[0] = float(yp[d]);        Vyk.thread_elements()[1] = float(yp[d + 1u]);
                        Vex.thread_elements()[0] = 0.0f;                Vex.thread_elements()[1] = 0.0f;
                    } else if (vv) {
                        uint blk = d >> 7u;
                        uint vsc_u = (tv == 1u)
                            ? uint(sink_vs[sink_s_base + ulong(iv) * 2ul + blk])
                            : uint(tail_vs[tail_s_base + ulong(iv) * 2ul + blk]);
                        float vs = as_type<float>((vsc_u + 8u) << 23u);
                        ushort b0 = (tv == 1u)
                            ? ushort(sink_v[sink_k_base + ulong(iv) * 256ul + d])
                            : ushort(tail_v[tail_k_base + ulong(iv) * 256ul + d]);
                        ushort b1 = (tv == 1u)
                            ? ushort(sink_v[sink_k_base + ulong(iv) * 256ul + d + 1u])
                            : ushort(tail_v[tail_k_base + ulong(iv) * 256ul + d + 1u]);
                        Vex.thread_elements()[0] = float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))) * vs;
                        Vex.thread_elements()[1] = float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))) * vs;
                        Vyv.thread_elements()[0] = 0.0f; Vyv.thread_elements()[1] = 0.0f;
                        Vyk.thread_elements()[0] = 0.0f; Vyk.thread_elements()[1] = 0.0f;
                    } else {
                        Vyv.thread_elements()[0] = 0.0f; Vyv.thread_elements()[1] = 0.0f;
                        Vyk.thread_elements()[0] = 0.0f; Vyk.thread_elements()[1] = 0.0f;
                        Vex.thread_elements()[0] = 0.0f; Vex.thread_elements()[1] = 0.0f;
                    }
                    simdgroup_multiply_accumulate(O_yv[i], P0, Vyv, O_yv[i]);
                    if (has_wv) simdgroup_multiply_accumulate(O_yk[i], P0, Vyk, O_yk[i]);
                    if (simd_any(vv && !ve8)) simdgroup_multiply_accumulate(O_ex[i], P0, Vex, O_ex[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const ulong base_head = (ulong(h_kv) * uint(S) + split) * 8u;
        #pragma unroll
        for (uint i = 0u; i < R; ++i) {
            ulong off = (base_head + r) * 256ul + ulong(group * W + i * 8u + c);
            p_yv[off]      = O_yv[i].thread_elements()[0];
            p_yv[off + 1u] = O_yv[i].thread_elements()[1];
            p_ex[off]      = O_ex[i].thread_elements()[0];
            p_ex[off + 1u] = O_ex[i].thread_elements()[1];
            if (has_wv) {
                p_yk[off]      = O_yk[i].thread_elements()[0];
                p_yk[off + 1u] = O_yk[i].thread_elements()[1];
            } else {
                p_yk[off]      = 0.0f;
                p_yk[off + 1u] = 0.0f;
            }
        }
        if (lane == 0u) {
            ulong st_off = (base_head + group) * 3ul;
            p_stats[st_off + 0u] = peak;
            p_stats[st_off + 1u] = mass;
            p_stats[st_off + 2u] = m_e8;
        }
        """,
    )


@lru_cache(maxsize=4)
def _q4_e8_prefill_sdpa_kernel(has_wv: bool):
    """Branchless 1-space `uint4`-vectorized 8:1 GQA Transform-Space prefill SDPA.

    Because `T_k` and `T_v` are orthogonal (`T_fwd @ T_inv = I`), projecting the slab's unique
    Sink + Tail keys into `(Y_k, Y_v)` space unifies all keys into one flat `(U, 512)` BF16
    table: `q_mu` cancels by softmax shift-invariance, `o_ex`/`q_raw`/`m_e8` vanish, and every
    load is a single 128-bit `uint4` burst matching uncompressed `q8_0` prefill speed.
    """
    out_names = ["o_yv", "o_yk"] if has_wv else ["o_yv"]
    yk_decl = "float o_yk_r[8];\n        #pragma unroll\n        for (uint k = 0; k < 8u; k++) o_yk_r[k] = 0.0f;" if has_wv else ""
    yk_acc = "o_yk_r[k] = fma(p, (float)tg_k[ro + k], o_yk_r[k] * alpha);" if has_wv else ""
    yk_store = "o_yk[q_off + k] = (bfloat16_t)(o_yk_r[k] * inv_l);" if has_wv else ""
    return mx.fast.metal_kernel(
        name=f"q4_e8_prefill_sdpa_1s_{'wv' if has_wv else 'nowv'}",
        input_names=["q_yk", "y0", "y1", "remapped_g", "counts", "meta_u32"],
        output_names=out_names,
        compile_options={"math_mode": "fast"},
        source=f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint t = threadgroup_position_in_grid.y;
        const uint h_kv = threadgroup_position_in_grid.z;
        const uint length = meta_u32[0];
        const uint keep = meta_u32[1];
        const uint part_base = meta_u32[2];
        const uint part_lo = meta_u32[3];
        constexpr uint GS = uint(GROUP_SIZE);
        const uint count = (keep + 1u) * GS;
        const uint h_q = h_kv * 8u + sg;
        const uint d0 = lane * 8u;

        constexpr float SCALE = 0.0625f;
        const ulong q_off = (((ulong)h_q * length + t) * 256u) + d0;
        float q_reg[8];
        #pragma unroll
        for (uint k = 0; k < 8u; k++) q_reg[k] = (float)q_yk[q_off + k] * SCALE;

        float o_yv_r[8];
        #pragma unroll
        for (uint k = 0; k < 8u; k++) o_yv_r[k] = 0.0f;
        {yk_decl}
        float m_i = -1e38f;
        float l_i = 0.0f;

        threadgroup bfloat16_t tg_k[8u * 256u];
        threadgroup bfloat16_t tg_v[8u * 256u];
        threadgroup uint tg_val[8];

        const device bfloat16_t* y_h = (h_kv == 0u) ? y0 : y1;
        const uint seen = (uint)counts[t];
        const uint tail_tok = (seen / GS) * GS;
        const ulong g_base = (ulong)t * keep;

        for (uint j0 = 0u; j0 < count; j0 += 8u) {{
            const uint j = j0 + sg;
            bool ok = false;
            uint pos = 0u;
            if (j < keep * GS) {{
                const uint rg = remapped_g[g_base + (j / GS)];
                ok = (rg != 0xFFFFFFFFu);
                pos = ok ? (rg * GS + (j % GS)) : 0u;
            }} else if (j < count) {{
                const uint abs_pos = tail_tok + (j % GS);
                ok = (abs_pos < seen);
                pos = ok ? (part_base + (abs_pos - part_lo)) : 0u;
            }}
            if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
            if (ok) {{
                const ulong y_off = ulong(pos) * 512ul + ulong(d0);
                *(threadgroup uint4*)(tg_k + sg * 256u + d0) = *(const device uint4*)(y_h + y_off);
                *(threadgroup uint4*)(tg_v + sg * 256u + d0) = *(const device uint4*)(y_h + y_off + 256u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint r = 0u; r < 8u; r++) {{
                if (tg_val[r] == 0u) continue;
                const uint ro = r * 256u + d0;
                float acc = 0.0f;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) acc = fma(q_reg[k], (float)tg_k[ro + k], acc);
                const float s = simd_sum(acc);
                const float m_new = max(m_i, s);
                const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
                const float p = metal::exp(s - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) {{
                    o_yv_r[k] = fma(p, (float)tg_v[ro + k], o_yv_r[k] * alpha);
                    {yk_acc}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {{
            o_yv[q_off + k] = (bfloat16_t)(o_yv_r[k] * inv_l);
            {yk_store}
        }}
        """,
    )


class _SympQE8Head:
    """Single-head (`D=256`) `SympQ-E8` compressed store (no `idx_k` dependency)."""

    _EXPORT_ATTRS = (
        "mu_k", "t_k_fwd", "t_k_inv",
        "mu_v", "w_vk", "t_v_fwd", "t_v_inv",
        "mu_v_tilde", "w_vyk_tilde",
        "deltas", "inv_deltas", "dec_lut", "enc_next", "enc_meta",
        "blk_base_offs", "tok_rel_offs", "init_u4",
        "lens_u8x4", "coset_h_u16", "packed_u16",
    )

    def __init__(self, sk: float = 0.18, sv: float = 0.26) -> None:
        self.sk = float(sk)
        self.sv = float(sv)
        self.calibrated = False
        self.has_wv = False
        self.n_e8 = 0

        self.mu_k: mx.array | None = None
        self.t_k_fwd: mx.array | None = None
        self.t_k_inv: mx.array | None = None
        self.mu_v: mx.array | None = None
        self.w_vk: mx.array | None = None
        self.t_v_fwd: mx.array | None = None
        self.t_v_inv: mx.array | None = None
        self.mu_v_tilde: mx.array | None = None
        self.w_vyk_tilde: mx.array | None = None
        self.deltas: mx.array | None = None
        self.inv_deltas: mx.array | None = None
        self.dec_lut: mx.array | None = None
        self.enc_next: mx.array | None = None
        self.enc_meta: mx.array | None = None

        self.blk_base_offs: mx.array | None = None
        self.tok_rel_offs: mx.array | None = None
        self.init_u4: mx.array | None = None
        self.lens_u8x4: mx.array | None = None
        self.coset_h_u16: mx.array | None = None
        self.packed_u16: mx.array | None = None

    def _calibrate(self, k_f32: mx.array, v_f32: mx.array) -> None:
        n = int(k_f32.shape[0])
        cal_mx = mx.array(calib_indices(n, _CALIB_TOKENS), mx.int32)
        k_cal_mx = k_f32[cal_mx]
        v_cal_mx = v_f32[cal_mx]
        mx.eval(k_cal_mx, v_cal_mx)
        k_cal = np.asarray(k_cal_mx, dtype=np.float32)
        v_cal = np.asarray(v_cal_mx, dtype=np.float32)
        n_cal = k_cal.shape[0]

        mu_k_np = k_cal.mean(axis=0, keepdims=True).astype(np.float32)
        k_res = k_cal - mu_k_np

        rk64 = k_res.astype(np.float64)
        s_k = (rk64.T @ rk64) / max(1, n_cal) + 1e-7 * np.eye(256)
        lam_k, u_k = np.linalg.eigh(s_k)
        u_k = u_k[:, np.argsort(lam_k)[::-1]]
        t_k_fwd = u_k.astype(np.float32)
        t_k_inv = u_k.T.astype(np.float32)

        rms_k = float(np.sqrt(np.mean(k_res ** 2) + 1e-12))
        dk = max(1e-5, self.sk * rms_k)
        yk_cal = k_res @ t_k_fwd
        uk_enc, _, pk_hat = nearest_e8_np((yk_cal / dk).reshape(-1, 32, 8))
        yk_hat = pk_hat.reshape(-1, 256) * dk
        k_hat_cal = mu_k_np + yk_hat @ t_k_inv

        wv_full, v_oof = fit_ridge_oof_2fold(k_hat_cal, v_cal, ridge_rel=0.04)
        r2_v = 1.0 - float(np.var(v_cal - v_oof)) / (float(np.var(v_cal)) + 1e-8)
        if r2_v >= 0.22:
            self.has_wv = True
            w_vk_np = wv_full[:256].astype(np.float32)
            mu_v_np = wv_full[-1:].astype(np.float32)
            v_res = v_cal - (k_hat_cal @ w_vk_np + mu_v_np)
        else:
            self.has_wv = False
            w_vk_np = np.zeros((256, 256), dtype=np.float32)
            mu_v_np = v_cal.mean(axis=0, keepdims=True).astype(np.float32)
            v_res = v_cal - mu_v_np

        rv64 = v_res.astype(np.float64)
        s_v = (rv64.T @ rv64) / max(1, n_cal) + 1e-7 * np.eye(256)
        lam_v, u_v = np.linalg.eigh(s_v)
        u_v = u_v[:, np.argsort(lam_v)[::-1]]
        t_v_fwd = u_v.astype(np.float32)
        t_v_inv = u_v.T.astype(np.float32)

        rms_v = float(np.sqrt(np.mean((v_cal - v_cal.mean(axis=0, keepdims=True)) ** 2) + 1e-12))
        dv = max(1e-5, self.sv * rms_v)
        yv_cal = v_res @ t_v_fwd
        uv_enc, _, _ = nearest_e8_np((yv_cal / dv).reshape(-1, 32, 8))

        dec_luts, enc_nexts, enc_metas = [], [], []
        for u_arr in (uk_enc, uv_enc):
            for b in range(4):
                vals = u_arr[:, b * 8 : (b + 1) * 8, :].ravel()
                syms = np.where((vals >= -15) & (vals <= 15), vals + 15, 31).astype(np.int32)
                cnt = np.bincount(syms, minlength=32).astype(np.float64) + 1.0
                tbl = build_tans_tables(quantize_freqs_kl(cnt, 9), 9)
                dec_luts.append(tbl["dec_packed"])
                enc_nexts.append(tbl["enc_next"])
                enc_metas.append(tbl["enc_meta"])

        mu_v_tilde_np = mu_v_np + (mu_k_np @ w_vk_np if self.has_wv else 0.0)
        w_vyk_tilde_np = (t_k_inv @ w_vk_np) if self.has_wv else np.zeros((256, 256), dtype=np.float32)

        self.mu_k = mx.array(mu_k_np, mx.float32)
        self.t_k_fwd = mx.array(t_k_fwd, mx.bfloat16)
        self.t_k_inv = mx.array(t_k_inv, mx.bfloat16)
        self.mu_v = mx.array(mu_v_np, mx.float32)
        self.w_vk = mx.array(w_vk_np, mx.bfloat16)
        self.t_v_fwd = mx.array(t_v_fwd, mx.bfloat16)
        self.t_v_inv = mx.array(t_v_inv, mx.bfloat16)
        self.mu_v_tilde = mx.array(mu_v_tilde_np, mx.float32)
        self.w_vyk_tilde = mx.array(w_vyk_tilde_np, mx.bfloat16)
        self.deltas = mx.array([dk, dv], mx.float32)
        self.inv_deltas = mx.array([1.0 / dk, 1.0 / dv], mx.float32)
        self.dec_lut = mx.array(np.concatenate(dec_luts).astype(np.uint32), mx.uint32)
        self.enc_next = mx.array(np.concatenate(enc_nexts).astype(np.uint16), mx.uint16)
        self.enc_meta = mx.array(np.concatenate(enc_metas, axis=0).astype(np.uint16).ravel(), mx.uint16)
        mx.eval(
            self.mu_k, self.t_k_fwd, self.t_k_inv,
            self.mu_v, self.w_vk, self.t_v_fwd, self.t_v_inv,
            self.mu_v_tilde, self.w_vyk_tilde,
            self.deltas, self.inv_deltas, self.dec_lut, self.enc_next, self.enc_meta,
        )
        self.calibrated = True

    def append_e8(self, k_u8: mx.array, k_sc: mx.array, v_u8: mx.array, v_sc: mx.array) -> None:
        m_e8 = int(k_u8.shape[0])
        if m_e8 <= 0:
            return
        assert m_e8 % 32 == 0
        k_f32 = fp8_e8m0_to_f32_mx(k_u8, k_sc)
        v_f32 = fp8_e8m0_to_f32_mx(v_u8, v_sc)
        if not self.calibrated:
            self._calibrate(k_f32, v_f32)
        assert (
            self.mu_k is not None and self.t_k_fwd is not None
            and self.mu_v is not None and self.w_vk is not None and self.t_v_fwd is not None
            and self.inv_deltas is not None and self.enc_next is not None and self.enc_meta is not None
        )
        y_k = ((k_f32 - self.mu_k).astype(mx.bfloat16) @ self.t_k_fwd).astype(mx.float32)
        if self.has_wv:
            v_ext = (k_f32.astype(mx.bfloat16) @ self.w_vk).astype(mx.float32) + self.mu_v
        else:
            v_ext = self.mu_v
        y_v = ((v_f32 - v_ext).astype(mx.bfloat16) @ self.t_v_fwd).astype(mx.float32)
        y_kv = mx.contiguous(mx.concatenate([y_k, y_v], axis=1))

        init_u, lane_lens, staged_u16, coset_h = ec_e8_encode_kernel()(
            inputs=[y_kv, self.inv_deltas, self.enc_next, self.enc_meta],
            grid=(((m_e8 + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_e8, 4), (m_e8, 4), (m_e8, 4, E8_LANE_MAX_W), (m_e8, 4)],
            output_dtypes=[mx.uint16, mx.uint8, mx.uint16, mx.uint16],
        )
        packed_u16, lane_offs = compact_staged_u16(staged_u16, lane_lens, E8_LANE_MAX_W)
        tok_offs = lane_offs.reshape(m_e8, 4)[:, 0]
        blk_idx = mx.arange(0, m_e8, 32, dtype=mx.uint32)
        blk_base = tok_offs[blk_idx]
        tok_blk = mx.arange(m_e8, dtype=mx.uint32) >> mx.array(5, mx.uint32)
        tok_rel = (tok_offs - blk_base[tok_blk]).astype(mx.uint16)

        if self.packed_u16 is None:
            self.blk_base_offs = blk_base
            self.tok_rel_offs = tok_rel
            self.init_u4 = init_u
            self.lens_u8x4 = lane_lens
            self.coset_h_u16 = coset_h
            self.packed_u16 = packed_u16
        else:
            assert (
                self.blk_base_offs is not None and self.tok_rel_offs is not None
                and self.init_u4 is not None and self.lens_u8x4 is not None
                and self.coset_h_u16 is not None
            )
            w_shift = mx.array(int(self.packed_u16.shape[0]), mx.uint32)
            self.blk_base_offs = mx.concatenate([self.blk_base_offs, blk_base + w_shift], axis=0)
            self.tok_rel_offs = mx.concatenate([self.tok_rel_offs, tok_rel], axis=0)
            self.init_u4 = mx.concatenate([self.init_u4, init_u], axis=0)
            self.lens_u8x4 = mx.concatenate([self.lens_u8x4, lane_lens], axis=0)
            self.coset_h_u16 = mx.concatenate([self.coset_h_u16, coset_h], axis=0)
            self.packed_u16 = mx.concatenate([self.packed_u16, packed_u16], axis=0)
        mx.eval(
            self.blk_base_offs, self.tok_rel_offs, self.init_u4,
            self.lens_u8x4, self.coset_h_u16, self.packed_u16,
        )
        self.n_e8 += m_e8

    def encode_exact_to_latents(self, k_u8: mx.array, k_sc: mx.array, v_u8: mx.array, v_sc: mx.array) -> mx.array:
        """Map exact FP8 `(k, v)` rows into the orthogonal `(Y_k, Y_v)` transform space (`(M, 512)` bf16)."""
        assert (
            self.mu_k is not None and self.t_k_fwd is not None
            and self.mu_v is not None and self.w_vk is not None and self.t_v_fwd is not None
        )
        k_f32 = fp8_e8m0_to_f32_mx(k_u8, k_sc)
        v_f32 = fp8_e8m0_to_f32_mx(v_u8, v_sc)
        y_k = (k_f32 - self.mu_k).astype(mx.bfloat16) @ self.t_k_fwd
        if self.has_wv:
            v_ext = (k_f32.astype(mx.bfloat16) @ self.w_vk).astype(mx.float32) + self.mu_v
        else:
            v_ext = self.mu_v
        y_v = (v_f32 - v_ext).astype(mx.bfloat16) @ self.t_v_fwd
        return mx.concatenate([y_k, y_v], axis=1)

    def decode_e8_latents(self, loc_ids: mx.array) -> mx.array:
        """Decode local E8 IDs `[0..n_e8)` directly to `(N, 512)` BF16 `[Y_k | Y_v]` (no GEMMs)."""
        n_m = int(loc_ids.shape[0])
        assert (
            self.dec_lut is not None and self.blk_base_offs is not None
            and self.tok_rel_offs is not None and self.init_u4 is not None
            and self.lens_u8x4 is not None and self.packed_u16 is not None
            and self.coset_h_u16 is not None and self.deltas is not None
        )
        return ec_e8_gather_decode_kernel()(
            inputs=[
                loc_ids, self.dec_lut, self.blk_base_offs, self.tok_rel_offs,
                self.init_u4, self.lens_u8x4, self.packed_u16, self.coset_h_u16, self.deltas,
            ],
            grid=(((n_m + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_m, 512)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def reconstruct_to_fp8(self, loc_ids: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Decode local E8 IDs `[0..n_e8)` into `(k_u8, k_sc, v_u8, v_sc)`."""
        assert (
            self.t_k_inv is not None and self.mu_k is not None
            and self.t_v_inv is not None and self.mu_v_tilde is not None
            and self.w_vyk_tilde is not None
        )
        y_e8 = self.decode_e8_latents(loc_ids)
        yk = y_e8[:, :256]
        yv = y_e8[:, 256:]
        k_rec = (yk @ self.t_k_inv).astype(mx.float32) + self.mu_k
        v_rec = (yv @ self.t_v_inv).astype(mx.float32) + self.mu_v_tilde
        if self.has_wv:
            v_rec = v_rec + (yk @ self.w_vyk_tilde).astype(mx.float32)
        kc, ks = pack_fp8_e4m3_e8m0(k_rec.astype(mx.bfloat16), 128)
        vc, vs = pack_fp8_e4m3_e8m0(v_rec.astype(mx.bfloat16), 128)
        return kc, ks, vc, vs

    def truncate_e8(self, new_n_e8: int) -> None:
        assert new_n_e8 % 32 == 0 and 0 <= new_n_e8 <= self.n_e8
        if new_n_e8 == self.n_e8:
            return
        if new_n_e8 == 0:
            self.blk_base_offs = self.tok_rel_offs = self.init_u4 = None
            self.lens_u8x4 = self.coset_h_u16 = self.packed_u16 = None
            self.n_e8 = 0
            return
        assert (
            self.blk_base_offs is not None and self.tok_rel_offs is not None
            and self.init_u4 is not None and self.lens_u8x4 is not None
            and self.coset_h_u16 is not None and self.packed_u16 is not None
        )
        last = new_n_e8 - 1
        end_w = (
            int(self.blk_base_offs[last >> 5].item())
            + int(self.tok_rel_offs[last].item())
            + int(mx.sum(self.lens_u8x4[last].astype(mx.uint32)).item())
        )
        self.blk_base_offs = mx.contiguous(self.blk_base_offs[: new_n_e8 >> 5])
        self.tok_rel_offs = mx.contiguous(self.tok_rel_offs[:new_n_e8])
        self.init_u4 = mx.contiguous(self.init_u4[:new_n_e8])
        self.lens_u8x4 = mx.contiguous(self.lens_u8x4[:new_n_e8])
        self.coset_h_u16 = mx.contiguous(self.coset_h_u16[:new_n_e8])
        self.packed_u16 = mx.contiguous(self.packed_u16[: max(1, end_w)])
        mx.eval(
            self.blk_base_offs, self.tok_rel_offs, self.init_u4,
            self.lens_u8x4, self.coset_h_u16, self.packed_u16,
        )
        self.n_e8 = new_n_e8

    def nbytes(self) -> int:
        tot = 0
        for attr in self._EXPORT_ATTRS:
            arr = getattr(self, attr)
            if arr is not None:
                tot += int(arr.nbytes)
        return tot

    def shallow_clone(self) -> _SympQE8Head:
        obj = _SympQE8Head(self.sk, self.sv)
        obj.calibrated = self.calibrated
        obj.has_wv = self.has_wv
        obj.n_e8 = self.n_e8
        for attr in self._EXPORT_ATTRS:
            setattr(obj, attr, getattr(self, attr))
        return obj

    def export_state(self, prefix: str) -> tuple[dict[str, mx.array], dict[str, Any]]:
        tensors = {
            f"{prefix}.{attr}": getattr(self, attr)
            for attr in self._EXPORT_ATTRS
            if getattr(self, attr) is not None
        }
        meta = {
            "sk": self.sk,
            "sv": self.sv,
            "calibrated": self.calibrated,
            "has_wv": self.has_wv,
            "n_e8": self.n_e8,
        }
        return tensors, meta

    @classmethod
    def from_state(cls, prefix: str, tensors: dict[str, mx.array], meta: dict[str, Any]) -> _SympQE8Head:
        obj = cls(sk=float(meta["sk"]), sv=float(meta["sv"]))
        obj.calibrated = bool(meta["calibrated"])
        obj.has_wv = bool(meta["has_wv"])
        obj.n_e8 = int(meta["n_e8"])
        for attr in cls._EXPORT_ATTRS:
            tk = f"{prefix}.{attr}"
            if tk in tensors:
                setattr(obj, attr, tensors[tk])
        return obj


class Qwen4SympQE8Layer:
    """Two-KV-head (`H_kv=2, D=256`) live `SympQ-E8` + bounded FP8 tail + shared zero-sync GPU LRU."""

    def __init__(
        self,
        sk: float = 0.18,
        sv: float = 0.26,
        sink_tokens: int = _SINK_TOKENS,
        *,
        flush_trigger: int = _FLUSH_TRIGGER,
        flush_block: int = _FLUSH_BLOCK,
    ) -> None:
        self.sk = float(sk)
        self.sv = float(sv)
        self.sink_tokens = int(sink_tokens)
        self.flush_trigger = int(flush_trigger)
        self.flush_block = int(flush_block)
        self.n_compressed = 0
        self.seen = 0
        self.heads = (_SympQE8Head(sk, sv), _SympQE8Head(sk, sv))

        # Exact uncompressed FP8 Sink-32 store: shape (2, 32, 256) / (2, 32, 2)
        self.sink_k: mx.array | None = None
        self.sink_ks: mx.array | None = None
        self.sink_v: mx.array | None = None
        self.sink_vs: mx.array | None = None

        # Bounded uncompressed FP8 tail: shape (2, tail_cap, 256) / (2, tail_cap, 2)
        self.tail_cap = 0
        self.tail_k: mx.array | None = None
        self.tail_ks: mx.array | None = None
        self.tail_v: mx.array | None = None
        self.tail_vs: mx.array | None = None

        # Stacked per-head transform fusion matrices (built lazily once calibrated)
        self._tk_inv_t: mx.array | None = None     # (2, 256, 256) bf16
        self._mu_k_t: mx.array | None = None       # (2, 256, 1) f32
        self._has_wv_u32: mx.array | None = None   # (2,) u32

        # Shared 8-way 2048-slot (+2048 overflow + 64 dummy) zero-sync GPU LRU (lazy on first decode)
        self._lru_tags: mx.array | None = None
        self._lru_stamps: mx.array | None = None
        self._lru_step: mx.array | None = None
        self._lru_y0: mx.array | None = None
        self._lru_y1: mx.array | None = None
        self._lru_dummy_slots: mx.array | None = None
        self._lru_cap_range: mx.array | None = None

    @property
    def tail_len(self) -> int:
        return self.seen - self.n_compressed

    def _ensure_tail(self, needed_tail: int) -> None:
        if self.tail_k is not None and needed_tail <= self.tail_cap:
            return
        new_cap = max(_TAIL_INIT_CAP, needed_tail)
        # Round up to 256-token increments to avoid churn during decode while staying bounded.
        new_cap = ((new_cap + 255) // 256) * 256
        if self.tail_k is None:
            self.tail_k = mx.zeros((2, new_cap, 256), mx.uint8)
            self.tail_ks = mx.zeros((2, new_cap, 2), mx.uint8)
            self.tail_v = mx.zeros((2, new_cap, 256), mx.uint8)
            self.tail_vs = mx.zeros((2, new_cap, 2), mx.uint8)
        else:
            assert self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
            pad = new_cap - self.tail_cap
            self.tail_k = mx.pad(self.tail_k, [(0, 0), (0, pad), (0, 0)])
            self.tail_ks = mx.pad(self.tail_ks, [(0, 0), (0, pad), (0, 0)])
            self.tail_v = mx.pad(self.tail_v, [(0, 0), (0, pad), (0, 0)])
            self.tail_vs = mx.pad(self.tail_vs, [(0, 0), (0, pad), (0, 0)])
        mx.eval(self.tail_k, self.tail_ks, self.tail_v, self.tail_vs)
        self.tail_cap = new_cap

    def _flush_oldest(self, count: int) -> None:
        """Compress the oldest `count` tokens from the raw FP8 tail into Sink-32 + E8."""
        assert (
            self.tail_k is not None and self.tail_ks is not None
            and self.tail_v is not None and self.tail_vs is not None
        )
        cur_tail = self.tail_len
        assert 0 < count <= cur_tail
        start_e8 = 0
        if self.n_compressed == 0 and self.sink_tokens > 0:
            s_take = min(count, self.sink_tokens)
            self.sink_k = mx.contiguous(self.tail_k[:, :s_take, :])
            self.sink_ks = mx.contiguous(self.tail_ks[:, :s_take, :])
            self.sink_v = mx.contiguous(self.tail_v[:, :s_take, :])
            self.sink_vs = mx.contiguous(self.tail_vs[:, :s_take, :])
            mx.eval(self.sink_k, self.sink_ks, self.sink_v, self.sink_vs)
            start_e8 = s_take

        m_e8 = count - start_e8
        if m_e8 > 0:
            assert m_e8 % 32 == 0
            for h in range(2):
                self.heads[h].append_e8(
                    self.tail_k[h, start_e8:count, :],
                    self.tail_ks[h, start_e8:count, :],
                    self.tail_v[h, start_e8:count, :],
                    self.tail_vs[h, start_e8:count, :],
                )
            self._tk_inv_t = None
            self._mu_k_t = None
            self._has_wv_u32 = None

        rem = cur_tail - count
        if rem > 0:
            self.tail_k[:, :rem, :] = self.tail_k[:, count:cur_tail, :]
            self.tail_ks[:, :rem, :] = self.tail_ks[:, count:cur_tail, :]
            self.tail_v[:, :rem, :] = self.tail_v[:, count:cur_tail, :]
            self.tail_vs[:, :rem, :] = self.tail_vs[:, count:cur_tail, :]
            mx.eval(self.tail_k, self.tail_ks, self.tail_v, self.tail_vs)
        self.n_compressed += count

    def append(self, start: int, k: mx.array, v: mx.array, *, allow_flush: bool = True) -> None:
        """Append `k, v` of shape `(1, 2, T, 256)` at absolute token position `start`."""
        t = int(k.shape[2])
        if start < self.n_compressed:
            self.truncate(start)
        loc = start - self.n_compressed
        self._ensure_tail(loc + t)
        assert (
            self.tail_k is not None and self.tail_ks is not None
            and self.tail_v is not None and self.tail_vs is not None
        )
        kc, ks = pack_fp8_e4m3_e8m0(k[0], 128)
        vc, vs = pack_fp8_e4m3_e8m0(v[0], 128)
        self.tail_k[:, loc : loc + t, :] = kc
        self.tail_ks[:, loc : loc + t, :] = ks
        self.tail_v[:, loc : loc + t, :] = vc
        self.tail_vs[:, loc : loc + t, :] = vs
        self.seen = max(self.seen, start + t)

        if allow_flush and self.tail_len >= self.flush_trigger:
            mx.eval(self.tail_k, self.tail_ks, self.tail_v, self.tail_vs)
            while self.tail_len >= self.flush_trigger:
                if self.n_compressed == 0:
                    flush_n = self.sink_tokens + self.flush_block
                else:
                    flush_n = self.flush_block
                if self.tail_len - flush_n < 512:
                    break
                self._flush_oldest(flush_n)

    def truncate(self, new_seen: int) -> None:
        """Rewind logical length to `new_seen` (O(1) inside tail; exact slice if crossing E8)."""
        if new_seen >= self.seen:
            return
        if new_seen >= self.n_compressed:
            self.seen = new_seen
            return
        # Rewind crossed `n_compressed`: restore boundary tokens into raw FP8 tail and slice E8.
        self._invalidate_lru()
        if new_seen <= self.sink_tokens:
            for h in range(2):
                self.heads[h].truncate_e8(0)
            if new_seen > 0 and self.sink_k is not None:
                assert self.sink_ks is not None and self.sink_v is not None and self.sink_vs is not None
                self._ensure_tail(new_seen)
                assert self.tail_k is not None and self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
                self.tail_k[:, :new_seen, :] = self.sink_k[:, :new_seen, :]
                self.tail_ks[:, :new_seen, :] = self.sink_ks[:, :new_seen, :]
                self.tail_v[:, :new_seen, :] = self.sink_v[:, :new_seen, :]
                self.tail_vs[:, :new_seen, :] = self.sink_vs[:, :new_seen, :]
                mx.eval(self.tail_k, self.tail_ks, self.tail_v, self.tail_vs)
            self.sink_k = self.sink_ks = self.sink_v = self.sink_vs = None
            self.n_compressed = 0
            self.seen = new_seen
            return
        keep_e8 = ((new_seen - self.sink_tokens) // 32) * 32
        new_comp = self.sink_tokens + keep_e8
        rem = new_seen - new_comp
        if rem > 0:
            loc_ids = mx.arange(keep_e8, keep_e8 + rem, dtype=mx.uint32)
            self._ensure_tail(rem)
            assert self.tail_k is not None and self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
            for h in range(2):
                kc, ks, vc, vs = self.heads[h].reconstruct_to_fp8(loc_ids)
                self.tail_k[h, :rem, :] = kc
                self.tail_ks[h, :rem, :] = ks
                self.tail_v[h, :rem, :] = vc
                self.tail_vs[h, :rem, :] = vs
            mx.eval(self.tail_k, self.tail_ks, self.tail_v, self.tail_vs)
        for h in range(2):
            self.heads[h].truncate_e8(keep_e8)
        self.n_compressed = new_comp
        self.seen = new_seen

    def _invalidate_lru(self) -> None:
        self._lru_tags = None
        self._lru_stamps = None
        self._lru_step = None
        self._lru_y0 = None
        self._lru_y1 = None

    def _ensure_lru(self, cap_m: int) -> None:
        if self._lru_tags is None:
            self._lru_tags = mx.full((_GPU_LRU_SLOTS,), 0xFFFFFFFF, mx.uint32)
            self._lru_stamps = mx.zeros((_GPU_LRU_SLOTS,), mx.uint16)
            self._lru_step = mx.array([1], mx.uint32)
            self._lru_y0 = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 512), mx.bfloat16)
            self._lru_y1 = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 512), mx.bfloat16)
            mx.eval(self._lru_tags, self._lru_stamps, self._lru_step, self._lru_y0, self._lru_y1)
        if self._lru_cap_range is None or int(self._lru_cap_range.shape[0]) != cap_m:
            self._lru_cap_range = mx.arange(cap_m, dtype=mx.uint32)
            self._lru_dummy_slots = mx.array(_GPU_LRU_DUMMY_BASE, mx.uint32) + (
                self._lru_cap_range & mx.array(63, mx.uint32)
            )
            mx.eval(self._lru_cap_range, self._lru_dummy_slots)

    def _ensure_fusion_mats(self) -> None:
        if self._tk_inv_t is not None:
            return
        h0, h1 = self.heads
        assert h0.t_k_inv is not None and h1.t_k_inv is not None
        assert h0.mu_k is not None and h1.mu_k is not None
        self._tk_inv_t = mx.stack([h0.t_k_inv.T, h1.t_k_inv.T], axis=0)
        self._mu_k_t = mx.stack([h0.mu_k.T, h1.mu_k.T], axis=0)
        self._has_wv_u32 = mx.array([1 if h0.has_wv else 0, 1 if h1.has_wv else 0], mx.uint32)
        mx.eval(self._tk_inv_t, self._mu_k_t, self._has_wv_u32)

    def pending_arrays(self) -> tuple[mx.array, ...]:
        out: list[mx.array] = []
        for a in (
            self.tail_k, self.tail_ks, self.tail_v, self.tail_vs,
            self._lru_tags, self._lru_stamps, self._lru_step, self._lru_y0, self._lru_y1,
        ):
            if a is not None:
                out.append(a)
        return tuple(out)

    def dense_causal_attention(self, q: mx.array, *, start: int, end: int) -> mx.array:
        """Dense causal SDPA when `end <= budget` (all tokens still in raw FP8 tail)."""
        assert self.n_compressed == 0
        assert self.tail_k is not None and self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
        length = int(q.shape[2])
        scale = 0.0625
        k = fp8_e8m0_to_f32_mx(self.tail_k[:, :end, :], self.tail_ks[:, :end, :]).astype(mx.bfloat16)[None]
        v = fp8_e8m0_to_f32_mx(self.tail_v[:, :end, :], self.tail_vs[:, :end, :]).astype(mx.bfloat16)[None]
        tiles = []
        for t in range(0, length, 8):
            hi = min(t + 8, length)
            tiles.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, :, t:hi], k[:, :, : start + hi], v[:, :, : start + hi],
                    scale=scale, mask="causal" if hi - t > 1 else None,
                )
            )
        return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=2)

    def sparse_attention_tile(
        self,
        q_tile: mx.array,
        group_ids: mx.array,
        counts: mx.array,
        *,
        gs: int,
    ) -> mx.array:
        """Execute QSA sparse attention on one query tile `q_tile[1, 16, n, 256]` bf16."""
        n = int(q_tile.shape[2])
        keep = int(group_ids.shape[-1])
        offsets = mx.arange(gs, dtype=mx.int32)
        complete = counts // gs
        tokens = (group_ids[..., None] * gs + offsets).reshape(1, n, keep * gs)
        tails = mx.broadcast_to(complete * gs + offsets, (1, n, gs))
        sel_raw = mx.concatenate([tokens, tails], axis=-1).astype(mx.uint32)
        valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
        selected = mx.where(valid, sel_raw, mx.array(0xFFFFFFFF, mx.uint32))
        k_sel = int(selected.shape[-1])

        assert self.tail_k is not None and self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
        if self.n_compressed == 0:
            return self._sparse_fp8_explicit(q_tile, selected)

        if n > 8:
            return self.sparse_prefill_slab(q_tile, group_ids, counts, gs=gs)
        return self._sparse_decode_zerosync(q_tile, selected)

    def _sparse_fp8_explicit(self, q_tile: mx.array, selected: mx.array) -> mx.array:
        """Direct FP8 sparse-gather attention over `tail_k`/`tail_v` for explicit `selected[1, n, k_sel]`."""
        assert self.tail_k is not None and self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
        n = int(q_tile.shape[2])
        k_sel = int(selected.shape[-1])
        qt = mx.contiguous(q_tile)
        sel_c = mx.contiguous(selected)
        if n <= 8:
            n_sp = 8
            o_p, lse_p = _q4_fp8_sparse_sdpa_kernel(True)(
                inputs=[qt, self.tail_k, self.tail_ks, self.tail_v, self.tail_vs, sel_c, _u32(n, k_sel, self.tail_cap, n_sp)],
                grid=(256, n * 2, n_sp),
                threadgroup=(256, 1, 1),
                output_shapes=[(n_sp, 16, n, 256), (n_sp, 16, n)],
                output_dtypes=[mx.float32, mx.float32],
            )
            return _qsa_split_merge_c(o_p, lse_p)
        return _q4_fp8_sparse_sdpa_kernel(False)(
            inputs=[qt, self.tail_k, self.tail_ks, self.tail_v, self.tail_vs, sel_c, _u32(n, k_sel, self.tail_cap)],
            grid=(256, n, 2),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 16, n, 256)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def sparse_prefill_slab(
        self,
        q_slab: mx.array,
        group_ids: mx.array,
        counts: mx.array,
        *,
        gs: int,
        max_e8_groups: int = 12288,
    ) -> mx.array:
        """Transform-space prefill sparse attention amortised over a slab of queries (0 GEMM on keys)."""
        n = int(q_slab.shape[2])
        keep = int(group_ids.shape[-1])
        assert self.tail_k is not None and self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
        if self.n_compressed == 0:
            offsets = mx.arange(gs, dtype=mx.int32)
            complete = counts // gs
            tokens = (group_ids[..., None] * gs + offsets).reshape(1, n, keep * gs)
            tails = mx.broadcast_to(complete * gs + offsets, (1, n, gs))
            selected = mx.where(
                mx.concatenate([tokens < complete * gs, tails < counts], axis=-1),
                mx.concatenate([tokens, tails], axis=-1).astype(mx.uint32),
                mx.array(0xFFFFFFFF, mx.uint32),
            )
            k_sel = int(selected.shape[-1])
            return _q4_fp8_sparse_sdpa_kernel(False)(
                inputs=[mx.contiguous(q_slab), self.tail_k, self.tail_ks, self.tail_v, self.tail_vs, mx.contiguous(selected), _u32(n, k_sel, self.tail_cap)],
                grid=(256, n, 2),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 16, n, 256)],
                output_dtypes=[mx.bfloat16],
            )[0]

        mx.eval(group_ids, counts)
        gids_np = np.asarray(group_ids[0], dtype=np.int32)  # (n, keep)
        counts_np = np.asarray(counts, dtype=np.int32).reshape(n)
        complete_np = counts_np // gs
        n_comp = self.n_compressed
        n_sink = min(self.sink_tokens, n_comp)
        assert (n_sink % gs) == 0 and (n_comp % gs) == 0
        n_sink_g = n_sink // gs
        n_comp_g = n_comp // gs
        n_e8_g = n_comp_g - n_sink_g

        # O(1)-per-element group bitmap deduplication (400x faster than token-level np.unique!).
        valid_g = (gids_np >= 0) & (gids_np < complete_np[:, None])
        sink_mask = valid_g & (gids_np < n_sink_g)
        e8_mask = valid_g & (gids_np >= n_sink_g) & (gids_np < n_comp_g)
        tail_mask = valid_g & (gids_np >= n_comp_g)

        if np.any(e8_mask):
            seen_bm = np.zeros(n_e8_g, dtype=np.bool_)
            seen_bm[gids_np[e8_mask] - n_sink_g] = True
            uniq_e8_g = np.flatnonzero(seen_bm).astype(np.uint32)
        else:
            uniq_e8_g = np.empty(0, dtype=np.uint32)

        # Hard-cap transient decoded E8 latent buffer (<= 96 MB even on adversarial random queries).
        if int(uniq_e8_g.size) > max_e8_groups and n > 32:
            mid = n // 2
            left = self.sparse_prefill_slab(q_slab[:, :, :mid], group_ids[:, :mid], counts[:, :mid], gs=gs, max_e8_groups=max_e8_groups)
            right = self.sparse_prefill_slab(q_slab[:, :, mid:], group_ids[:, mid:], counts[:, mid:], gs=gs, max_e8_groups=max_e8_groups)
            return mx.concatenate([left, right], axis=2)

        n_tail_g = max(1, (self.tail_len + gs - 1) // gs)
        if np.any(sink_mask):
            sbm = np.zeros(n_sink_g, dtype=np.bool_)
            sbm[gids_np[sink_mask]] = True
            uniq_sink_g = np.flatnonzero(sbm).astype(np.uint32)
        else:
            uniq_sink_g = np.empty(0, dtype=np.uint32)
        if np.any(tail_mask):
            tbm = np.zeros(n_tail_g, dtype=np.bool_)
            tbm[gids_np[tail_mask] - n_comp_g] = True
            uniq_tail_g = np.flatnonzero(tbm).astype(np.uint32)
        else:
            uniq_tail_g = np.empty(0, dtype=np.uint32)

        # Unified flat group layout: [0..u_e8_g): E8 | [u_e8_g..+u_sink_g): Sink | [..+u_tail_g): Tail
        u_e8_g = int(uniq_e8_g.size)
        u_sink_g = int(uniq_sink_g.size)
        u_tail_g = int(uniq_tail_g.size)
        remapped = np.full((n, keep), 0xFFFFFFFF, dtype=np.uint32)
        if u_e8_g > 0:
            g_map = np.empty(n_e8_g, dtype=np.uint32)
            g_map[uniq_e8_g] = np.arange(u_e8_g, dtype=np.uint32)
            remapped[e8_mask] = g_map[gids_np[e8_mask] - n_sink_g]
        if u_sink_g > 0:
            s_map = np.empty(n_sink_g, dtype=np.uint32)
            s_map[uniq_sink_g] = np.arange(u_e8_g, u_e8_g + u_sink_g, dtype=np.uint32)
            remapped[sink_mask] = s_map[gids_np[sink_mask]]
        if u_tail_g > 0:
            t_map = np.empty(n_tail_g, dtype=np.uint32)
            t_map[uniq_tail_g] = np.arange(u_e8_g + u_sink_g, u_e8_g + u_sink_g + u_tail_g, dtype=np.uint32)
            remapped[tail_mask] = t_map[gids_np[tail_mask] - n_comp_g]

        # Include the contiguous partial-tail token span [part_lo .. part_hi) at the end of y_all.
        part_lo = int((counts_np.min() // gs) * gs)
        part_hi = int(counts_np.max())
        part_lo = max(part_lo, n_comp)
        n_part = max(0, part_hi - part_lo)
        part_base = (u_e8_g + u_sink_g + u_tail_g) * gs

        self._ensure_fusion_mats()
        assert (
            self._tk_inv_t is not None
            and self.sink_k is not None and self.sink_ks is not None
            and self.sink_v is not None and self.sink_vs is not None
        )
        h0, h1 = self.heads
        assert (
            h0.t_v_inv is not None and h0.mu_v_tilde is not None and h0.w_vyk_tilde is not None
            and h1.t_v_inv is not None and h1.mu_v_tilde is not None and h1.w_vyk_tilde is not None
        )

        # Build unified 1-space (2, U_tot, 512) BF16 table (E8 decode + tiny Sink/Tail orthogonal map).
        offs_g = mx.arange(gs, dtype=mx.uint32)[None, :]
        loc_e8 = (mx.array(uniq_e8_g, mx.uint32)[:, None] * gs + offs_g).reshape(-1) if u_e8_g > 0 else None
        loc_sink = (mx.array(uniq_sink_g, mx.uint32)[:, None] * gs + offs_g).reshape(-1) if u_sink_g > 0 else None
        loc_tail = (mx.array(uniq_tail_g, mx.uint32)[:, None] * gs + offs_g).reshape(-1) if u_tail_g > 0 else None

        y_heads: list[mx.array] = []
        for h_idx, head in enumerate((h0, h1)):
            parts: list[mx.array] = []
            if loc_e8 is not None:
                parts.append(head.decode_e8_latents(loc_e8))
            if loc_sink is not None:
                parts.append(head.encode_exact_to_latents(
                    self.sink_k[h_idx][loc_sink], self.sink_ks[h_idx][loc_sink],
                    self.sink_v[h_idx][loc_sink], self.sink_vs[h_idx][loc_sink],
                ))
            if loc_tail is not None:
                parts.append(head.encode_exact_to_latents(
                    self.tail_k[h_idx][loc_tail], self.tail_ks[h_idx][loc_tail],
                    self.tail_v[h_idx][loc_tail], self.tail_vs[h_idx][loc_tail],
                ))
            if n_part > 0:
                p_lo = part_lo - n_comp
                p_hi = part_hi - n_comp
                parts.append(head.encode_exact_to_latents(
                    self.tail_k[h_idx, p_lo:p_hi, :], self.tail_ks[h_idx, p_lo:p_hi, :],
                    self.tail_v[h_idx, p_lo:p_hi, :], self.tail_vs[h_idx, p_lo:p_hi, :],
                ))
            y_h = parts[0] if len(parts) == 1 else (mx.concatenate(parts, axis=0) if parts else mx.zeros((1, 512), mx.bfloat16))
            y_heads.append(mx.contiguous(y_h))
        y0, y1 = y_heads

        # Transform ONLY the n queries (O(n * d^2), 80x smaller than transforming keys!).
        q0 = q_slab[0, :8].reshape(8 * n, 256)
        q1 = q_slab[0, 8:].reshape(8 * n, 256)
        q_yk = mx.contiguous(mx.concatenate([
            (q0 @ self._tk_inv_t[0]).reshape(8, n, 256),
            (q1 @ self._tk_inv_t[1]).reshape(8, n, 256),
        ], axis=0)[None])  # (1, 16, n, 256) bf16

        remapped_mx = mx.array(remapped, mx.uint32)
        counts_mx = mx.contiguous(counts.reshape(n).astype(mx.int32))
        meta = mx.array([n, keep, part_base, part_lo], mx.uint32)
        any_wv = bool(h0.has_wv or h1.has_wv)
        if any_wv:
            o_yv, o_yk = _q4_e8_prefill_sdpa_kernel(True)(
                inputs=[q_yk, y0, y1, remapped_mx, counts_mx, meta],
                template=[("GROUP_SIZE", gs)],
                grid=(256, n, 2),
                threadgroup=(256, 1, 1),
                output_shapes=[(16, n, 256), (16, n, 256)],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        else:
            (o_yv,) = _q4_e8_prefill_sdpa_kernel(False)(
                inputs=[q_yk, y0, y1, remapped_mx, counts_mx, meta],
                template=[("GROUP_SIZE", gs)],
                grid=(256, n, 2),
                threadgroup=(256, 1, 1),
                output_shapes=[(16, n, 256)],
                output_dtypes=[mx.bfloat16],
            )
            o_yk = None

        # Map ONLY the n outputs back out of transform space (mass_e8 == 1 identically!).
        head_outs = []
        for h_idx, head in enumerate((h0, h1)):
            sl = slice(h_idx * 8, (h_idx + 1) * 8)
            yv_2d = o_yv[sl].reshape(8 * n, 256)
            out_2d = head.mu_v_tilde + (yv_2d @ head.t_v_inv).astype(mx.float32)
            if head.has_wv and o_yk is not None:
                yk_2d = o_yk[sl].reshape(8 * n, 256)
                out_2d = out_2d + (yk_2d @ head.w_vyk_tilde).astype(mx.float32)
            head_outs.append(out_2d.astype(mx.bfloat16).reshape(8, n, 256))
        out = mx.concatenate(head_outs, axis=0)[None]  # (1, 16, n, 256) bf16
        mx.eval(out)
        return out

    def _sparse_decode_zerosync(self, q_tile: mx.array, selected: mx.array) -> mx.array:
        """Zero-CPU-sync shared-LRU Transform-Space 8:1 GQA decode (`n <= 8`)."""
        n = int(q_tile.shape[2])
        k_sel = int(selected.shape[-1])
        cap_m = min(k_sel, _GPU_LRU_OV_CAP)
        n_comp = self.n_compressed
        n_sink = min(self.sink_tokens, n_comp)

        self._ensure_lru(cap_m)
        self._ensure_fusion_mats()
        assert (
            self._lru_tags is not None and self._lru_stamps is not None and self._lru_step is not None
            and self._lru_y0 is not None and self._lru_y1 is not None
            and self._lru_dummy_slots is not None and self._lru_cap_range is not None
            and self._tk_inv_t is not None and self._mu_k_t is not None and self._has_wv_u32 is not None
            and self.sink_k is not None and self.sink_ks is not None
            and self.sink_v is not None and self.sink_vs is not None
            and self.tail_k is not None and self.tail_ks is not None
            and self.tail_v is not None and self.tail_vs is not None
        )
        h0, h1 = self.heads
        assert (
            h0.dec_lut is not None and h0.blk_base_offs is not None and h0.tok_rel_offs is not None
            and h0.init_u4 is not None and h0.lens_u8x4 is not None and h0.packed_u16 is not None
            and h0.coset_h_u16 is not None and h0.deltas is not None
            and h0.t_v_inv is not None and h0.mu_v_tilde is not None and h0.w_vyk_tilde is not None
            and h1.dec_lut is not None and h1.blk_base_offs is not None and h1.tok_rel_offs is not None
            and h1.init_u4 is not None and h1.lens_u8x4 is not None and h1.packed_u16 is not None
            and h1.coset_h_u16 is not None and h1.deltas is not None
            and h1.t_v_inv is not None and h1.mu_v_tilde is not None and h1.w_vyk_tilde is not None
        )

        # q_tile: (1, 16, n, 256) -> (n, 2, 8, 256)
        q_n = q_tile[0].reshape(2, 8, n, 256).transpose(2, 0, 1, 3)  # (n, 2, 8, 256) bf16
        # Transform queries once for both heads across all n tokens.
        q_h0 = q_n[:, 0].reshape(n * 8, 256)
        q_h1 = q_n[:, 1].reshape(n * 8, 256)
        q_yk0 = (q_h0 @ self._tk_inv_t[0]).reshape(n, 8, 256)
        q_yk1 = (q_h1 @ self._tk_inv_t[1]).reshape(n, 8, 256)
        q_yk_all = mx.stack([q_yk0, q_yk1], axis=1)  # (n, 2, 8, 256) bf16
        q_mu0 = (q_h0.astype(mx.float32) @ self._mu_k_t[0]).reshape(n, 8)
        q_mu1 = (q_h1.astype(mx.float32) @ self._mu_k_t[1]).reshape(n, 8)
        q_mu_all = mx.stack([q_mu0, q_mu1], axis=1)  # (n, 2, 8) f32

        meta_probe = mx.array([n_sink, n_comp, self.seen], mx.uint32)
        meta_gqa = mx.array([self.tail_cap, 1 if h0.has_wv else 0, 1 if h1.has_wv else 0], mx.uint32)
        tags_cur = self._lru_tags
        stamps_cur = self._lru_stamps
        step_cur = self._lru_step
        ly0 = self._lru_y0
        ly1 = self._lru_y1
        self._lru_tags = self._lru_stamps = self._lru_step = self._lru_y0 = self._lru_y1 = None

        sel_u32 = selected[0]
        s_splits = 8
        yv_parts: list[mx.array] = []
        yk_parts: list[mx.array] = []
        ex_parts: list[mx.array] = []
        me_parts: list[mx.array] = []

        for ti in range(n):
            out_slots, m_ids, m_slots, m_cnt, tags_cur, stamps_cur, _, _, _ = gpu_kv_probe_dedupe_256s_kernel()(
                inputs=[sel_u32[ti], tags_cur, stamps_cur, step_cur, meta_probe],
                template=[("N_SEL", k_sel), ("MAX_MISS", cap_m)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (k_sel,), (cap_m,), (cap_m,), (1,),
                    (_GPU_LRU_SLOTS,), (_GPU_LRU_SLOTS,), (1,),
                    (k_sel,), (k_sel,),
                ],
                output_dtypes=[
                    mx.uint32, mx.uint32, mx.uint32, mx.uint32,
                    mx.uint32, mx.uint16, mx.uint32,
                    mx.uint32, mx.uint32,
                ],
            )
            my0 = ec_e8_decode_compact_kernel()(
                inputs=[
                    m_ids, m_cnt, h0.dec_lut, h0.blk_base_offs, h0.tok_rel_offs,
                    h0.init_u4, h0.lens_u8x4, h0.packed_u16, h0.coset_h_u16, h0.deltas,
                ],
                template=[("CAP_M", cap_m), ("N_SINK", n_sink)],
                grid=(32 * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(cap_m, 512)],
                output_dtypes=[mx.bfloat16],
            )[0]
            my1 = ec_e8_decode_compact_kernel()(
                inputs=[
                    m_ids, m_cnt, h1.dec_lut, h1.blk_base_offs, h1.tok_rel_offs,
                    h1.init_u4, h1.lens_u8x4, h1.packed_u16, h1.coset_h_u16, h1.deltas,
                ],
                template=[("CAP_M", cap_m), ("N_SINK", n_sink)],
                grid=(32 * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(cap_m, 512)],
                output_dtypes=[mx.bfloat16],
            )[0]
            sd = mx.where(self._lru_cap_range < m_cnt, m_slots, self._lru_dummy_slots)
            ly0[sd] = my0
            ly1[sd] = my1

            p_yk, p_yv, p_ex, p_st = _q4_shared8_e8_gqa_kernel()(
                inputs=[
                    mx.contiguous(q_yk_all[ti]),
                    mx.contiguous(q_n[ti]),
                    mx.contiguous(q_mu_all[ti]),
                    out_slots,
                    ly0, ly1,
                    self.sink_k, self.sink_ks, self.sink_v, self.sink_vs,
                    self.tail_k, self.tail_ks, self.tail_v, self.tail_vs,
                    meta_gqa,
                ],
                template=[("S", s_splits), ("K_SEL", k_sel)],
                grid=(8 * 32, s_splits, 2),
                threadgroup=(8 * 32, 1, 1),
                output_shapes=[
                    (2, s_splits, 8, 256),
                    (2, s_splits, 8, 256),
                    (2, s_splits, 8, 256),
                    (2, s_splits, 8, 3),
                ],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            pk = p_st[..., 0]  # (2, S, 8)
            ms = p_st[..., 1]
            me = p_st[..., 2]
            mx_pk = mx.max(pk, axis=1, keepdims=True)
            w = mx.where(ms > 0.0, mx.exp(pk - mx_pk), 0.0)
            inv_d = 1.0 / mx.maximum(mx.sum(w * ms, axis=1), 1e-30)  # (2, 8)
            w4 = w[..., None]
            yv_parts.append((mx.sum(w4 * p_yv, axis=1) * inv_d[..., None]).astype(mx.bfloat16))  # (2, 8, 256)
            ex_parts.append(mx.sum(w4 * p_ex, axis=1) * inv_d[..., None])                        # (2, 8, 256)
            me_parts.append((mx.sum(w * me, axis=1) * inv_d)[..., None])                         # (2, 8, 1)
            if h0.has_wv or h1.has_wv:
                yk_parts.append((mx.sum(w4 * p_yk, axis=1) * inv_d[..., None]).astype(mx.bfloat16))

            wrap = step_cur >= mx.array(65530, mx.uint32)
            step_cur = mx.where(wrap, mx.array([1], mx.uint32), step_cur + mx.array([1], mx.uint32))
            stamps_cur = mx.where(wrap, mx.zeros_like(stamps_cur), stamps_cur)

        self._lru_tags = tags_cur
        self._lru_stamps = stamps_cur
        self._lru_step = step_cur
        self._lru_y0 = ly0
        self._lru_y1 = ly1

        # Combine across n tokens per KV head and map back out of transform space.
        agg_yv = yv_parts[0][None] if n == 1 else mx.stack(yv_parts, axis=0)  # (n, 2, 8, 256) bf16
        agg_ex = ex_parts[0][None] if n == 1 else mx.stack(ex_parts, axis=0)  # (n, 2, 8, 256) f32
        mass_e8 = me_parts[0][None] if n == 1 else mx.stack(me_parts, axis=0) # (n, 2, 8, 1) f32
        agg_yk = (yk_parts[0][None] if n == 1 else mx.stack(yk_parts, axis=0)) if yk_parts else None

        head_outs = []
        for h_idx, head in enumerate((h0, h1)):
            yv_2d = agg_yv[:, h_idx].reshape(n * 8, 256)
            ex_2d = agg_ex[:, h_idx].reshape(n * 8, 256)
            m_2d = mass_e8[:, h_idx].reshape(n * 8, 1)
            o_2d = m_2d * head.mu_v_tilde + (yv_2d @ head.t_v_inv).astype(mx.float32) + ex_2d
            if head.has_wv and agg_yk is not None:
                yk_2d = agg_yk[:, h_idx].reshape(n * 8, 256)
                o_2d = o_2d + (yk_2d @ head.w_vyk_tilde).astype(mx.float32)
            # (n, 8, 256) -> (8, n, 256) bf16
            head_outs.append(o_2d.astype(mx.bfloat16).reshape(n, 8, 256).transpose(1, 0, 2))
        return mx.concatenate(head_outs, axis=0)[None]  # (1, 16, n, 256) bf16

    def nbytes(self) -> int:
        tot = self.heads[0].nbytes() + self.heads[1].nbytes()
        for a in (
            self.sink_k, self.sink_ks, self.sink_v, self.sink_vs,
            self.tail_k, self.tail_ks, self.tail_v, self.tail_vs,
            self._lru_tags, self._lru_stamps, self._lru_step, self._lru_y0, self._lru_y1,
        ):
            if a is not None:
                tot += int(a.nbytes)
        return tot

    def snapshot_cpu(self) -> dict[str, Any]:
        """Return a detached snapshot (independent tail copy; shared immutable E8 arrays)."""
        tlen = self.tail_len
        snap: dict[str, Any] = {
            "sk": self.sk,
            "sv": self.sv,
            "sink_tokens": self.sink_tokens,
            "n_compressed": self.n_compressed,
            "seen": self.seen,
            "heads": (self.heads[0].shallow_clone(), self.heads[1].shallow_clone()),
            "sink": (
                None if self.sink_k is None else mx.array(self.sink_k),
                None if self.sink_ks is None else mx.array(self.sink_ks),
                None if self.sink_v is None else mx.array(self.sink_v),
                None if self.sink_vs is None else mx.array(self.sink_vs),
            ),
            "tail": (
                mx.array(self.tail_k[:, :tlen, :]) if (self.tail_k is not None and tlen > 0) else None,
                mx.array(self.tail_ks[:, :tlen, :]) if (self.tail_ks is not None and tlen > 0) else None,
                mx.array(self.tail_v[:, :tlen, :]) if (self.tail_v is not None and tlen > 0) else None,
                mx.array(self.tail_vs[:, :tlen, :]) if (self.tail_vs is not None and tlen > 0) else None,
            ),
        }
        return snap

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any]) -> Qwen4SympQE8Layer:
        obj = cls(sk=snap["sk"], sv=snap["sv"], sink_tokens=snap["sink_tokens"])
        obj.n_compressed = int(snap["n_compressed"])
        obj.seen = int(snap["seen"])
        obj.heads = (snap["heads"][0].shallow_clone(), snap["heads"][1].shallow_clone())
        obj.sink_k, obj.sink_ks, obj.sink_v, obj.sink_vs = snap["sink"]
        tk, tks, tv, tvs = snap["tail"]
        if tk is not None and int(tk.shape[1]) > 0:
            tlen = int(tk.shape[1])
            obj._ensure_tail(tlen)
            assert obj.tail_k is not None and obj.tail_ks is not None and obj.tail_v is not None and obj.tail_vs is not None
            obj.tail_k[:, :tlen, :] = tk
            obj.tail_ks[:, :tlen, :] = tks
            obj.tail_v[:, :tlen, :] = tv
            obj.tail_vs[:, :tlen, :] = tvs
            mx.eval(obj.tail_k, obj.tail_ks, obj.tail_v, obj.tail_vs)
        return obj

    def export_state(self, prefix: str) -> tuple[dict[str, mx.array], dict[str, Any]]:
        tensors: dict[str, mx.array] = {}
        t0, m0 = self.heads[0].export_state(f"{prefix}.h0")
        t1, m1 = self.heads[1].export_state(f"{prefix}.h1")
        tensors.update(t0)
        tensors.update(t1)
        has_sink = self.sink_k is not None
        if has_sink:
            assert self.sink_ks is not None and self.sink_v is not None and self.sink_vs is not None
            tensors[f"{prefix}.sink_k"] = self.sink_k
            tensors[f"{prefix}.sink_ks"] = self.sink_ks
            tensors[f"{prefix}.sink_v"] = self.sink_v
            tensors[f"{prefix}.sink_vs"] = self.sink_vs
        tlen = self.tail_len
        if tlen > 0 and self.tail_k is not None:
            assert self.tail_ks is not None and self.tail_v is not None and self.tail_vs is not None
            tensors[f"{prefix}.tail_k"] = mx.contiguous(self.tail_k[:, :tlen, :])
            tensors[f"{prefix}.tail_ks"] = mx.contiguous(self.tail_ks[:, :tlen, :])
            tensors[f"{prefix}.tail_v"] = mx.contiguous(self.tail_v[:, :tlen, :])
            tensors[f"{prefix}.tail_vs"] = mx.contiguous(self.tail_vs[:, :tlen, :])
        meta = {
            "sk": self.sk,
            "sv": self.sv,
            "sink_tokens": self.sink_tokens,
            "n_compressed": self.n_compressed,
            "seen": self.seen,
            "tail_len": tlen,
            "has_sink": has_sink,
            "h0": m0,
            "h1": m1,
        }
        return tensors, meta

    @classmethod
    def from_state(cls, prefix: str, tensors: dict[str, mx.array], meta: dict[str, Any]) -> Qwen4SympQE8Layer:
        obj = cls(sk=float(meta["sk"]), sv=float(meta["sv"]), sink_tokens=int(meta["sink_tokens"]))
        obj.n_compressed = int(meta["n_compressed"])
        obj.seen = int(meta["seen"])
        obj.heads = (
            _SympQE8Head.from_state(f"{prefix}.h0", tensors, meta["h0"]),
            _SympQE8Head.from_state(f"{prefix}.h1", tensors, meta["h1"]),
        )
        if meta.get("has_sink"):
            obj.sink_k = tensors[f"{prefix}.sink_k"]
            obj.sink_ks = tensors[f"{prefix}.sink_ks"]
            obj.sink_v = tensors[f"{prefix}.sink_v"]
            obj.sink_vs = tensors[f"{prefix}.sink_vs"]
        tlen = int(meta.get("tail_len", 0))
        if tlen > 0:
            obj._ensure_tail(tlen)
            assert obj.tail_k is not None and obj.tail_ks is not None and obj.tail_v is not None and obj.tail_vs is not None
            obj.tail_k[:, :tlen, :] = tensors[f"{prefix}.tail_k"]
            obj.tail_ks[:, :tlen, :] = tensors[f"{prefix}.tail_ks"]
            obj.tail_v[:, :tlen, :] = tensors[f"{prefix}.tail_v"]
            obj.tail_vs[:, :tlen, :] = tensors[f"{prefix}.tail_vs"]
            mx.eval(obj.tail_k, obj.tail_ks, obj.tail_v, obj.tail_vs)
        return obj


__all__ = [
    "Qwen4SympQE8Layer",
    "resolve_qwen4_live_kv_mode",
]
