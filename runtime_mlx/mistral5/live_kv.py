"""Live 1-token random-access KV codecs for Mistral 5 Nano (`LiveSchurChol4KV` and `LiveSympQE8KV`).

Sprint 8b implements `LiveSchurChol4KV`:
  - Strictly `0.00e+00` bit-exact 1-token random-access GPU codec for `(K, V)` (`D=256`).
  - Uses exact `idx_k` (`I`, `D=128`, reconstructed on-demand by `LiveSplitPlaneIndexer`) to
    predict `K` (`I -> K`), and `(K, I) -> V` (automatically bypassing external predictors when
    OOF `R^2 < 0.08`, such as `L64.V`), followed by GPU-parallel 4-Block Pivoted Cholesky
    (`64 -> 64 -> 64 -> 64`) and shared-LUT 8-bucket Outward-SNR 9-bit GPU tANS.
  - Fuses FP8 predictor quantisation, 9-bit tANS decode, unpermuted byte output, and BF16
    residual writeback inside one Metal kernel per block (`14` launches/layer vs `128`).
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache

import mlx.core as mx
import numpy as np

from .kv_codec import (
    _CALIB_TOKENS,
    _calib_indices,
    _compact_staged_u16,
    _fit_8bucket_tables,
    _fit_ridge_oof_2fold,
    _fp8_per_elem_to_f32_mx,
    _pivoted_cholesky_order,
    _quantize_fp8_per_elem_mx,
    _quantize_pred_w_i8,
    build_tans_tables,
    fp8_e8m0_to_f32_mx,
    quantize_freqs_kl,
)
from .live_indexer import LiveSplitPlaneIndexer, _e4m3_lut_mx

# 4096 8-way LRU + 2048 pigeonhole-proof overflow (== K_SEL) + 64 branchless dummy scatter slots
_GPU_LRU_OV_CAP = 2048
_GPU_LRU_DUMMY_BASE = 4096 + _GPU_LRU_OV_CAP
_GPU_LRU_TOTAL_SLOTS = _GPU_LRU_DUMMY_BASE + 64


@lru_cache(None)
def _gpu_kv_probe_dedupe_kernel():
    """Single-TG lock-free deterministic 8-way 4096-slot GPU KV cache probe + dedupe (0 CPU syncs)."""
    return mx.fast.metal_kernel(
        name="nano_gpu_kv_probe_dedupe_8w",
        input_names=["selected", "tags_in", "stamps_in", "step_u32", "meta_u32"],
        output_names=[
            "out_slots", "miss_ids", "miss_slots", "miss_cnt",
            "tags_out", "stamps_out", "hit_cnt",
            "scratch_idx", "scratch_j",
        ],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint N_SETS = 512u;
        constexpr uint WAYS = 8u;
        constexpr uint N_SLOTS = N_SETS * WAYS; // 4096
        constexpr uint OV_CAP = 2048u;
        constexpr uint NT = 256u;

        uint lid = thread_position_in_threadgroup.x;
        uint lane = lid & 31u, sg = lid >> 5u;
        uint n_sel = uint(N_SEL);
        uint n_sink = meta_u32[0];
        uint n_comp = meta_u32[1];
        uint limit = meta_u32[2];
        ushort cur_step = ushort(step_u32[0] & 0xFFFFu);

        threadgroup uint tg_tags[N_SLOTS];          // 16 KB
        threadgroup ushort tg_stamps[N_SLOTS];      //  8 KB
        threadgroup atomic_uint tg_set_cnt[N_SETS]; //  2 KB
        threadgroup uint tg_set_off[N_SETS];        //  2 KB
        threadgroup uint tg_scan[9];
        threadgroup atomic_uint tg_hits;
        threadgroup atomic_uint tg_misses;
        threadgroup atomic_uint tg_ovf;

        for (uint i = lid; i < N_SLOTS; i += NT) {
            tg_tags[i] = tags_in[i];
            tg_stamps[i] = stamps_in[i];
        }
        for (uint s = lid; s < N_SETS; s += NT) {
            atomic_store_explicit(&tg_set_cnt[s], 0u, memory_order_relaxed);
        }
        if (lid == 0u) {
            atomic_store_explicit(&tg_hits, 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_misses, 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_ovf, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto hash_set = [&](uint j) -> uint {
            return ((j * 2654435761u) >> 23u) & (N_SETS - 1u);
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

        uint carry = 0u;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint s = half_i * 256u + lid;
            uint c = atomic_load_explicit(&tg_set_cnt[s], memory_order_relaxed);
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
            tg_set_off[s] = carry + tg_scan[sg] + sg_ex;
            carry += tg_scan[8];
            atomic_store_explicit(&tg_set_cnt[s], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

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

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint st = half_i * 256u + lid;
                uint cnt = atomic_load_explicit(&tg_set_cnt[st], memory_order_relaxed);
                if (cnt == 0u) continue;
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


@lru_cache(None)
def _e8_decode_compact_kernel():
    """Persistent miss-only EC-E8 + raw FP8 idx_k decoder (decodes only `miss_cnt[0]` rows, 0 CPU sync)."""
    return mx.fast.metal_kernel(
        name="nano_e8_decode_compact_pers",
        input_names=[
            "miss_ids", "miss_cnt",
            "dec_lut", "blk_base_offs", "tok_rel_offs", "init_u4",
            "lens_u8x4", "packed_u16", "coset_h_u16", "deltas_f32",
            "ik_fp8", "ik_sc",
        ],
        output_names=["out_y", "out_i"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 512u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane4 = tid & 3u;
        uint tok_stride = threads_per_grid.x >> 2u;
        uint tok_start = (threadgroup_position_in_grid.x * 32u) + (tid >> 2u);
        uint n_miss = min(miss_cnt[0], uint(CAP_M));

        threadgroup uint tg_lut[8u * M_LUT]; // 16 KB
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
            if (NEED_I) {
                float isc = as_type<float>((uint(ik_sc[log_id]) + 8u) << 23u);
                uint d0 = lane4 * 32u;
                const device uchar* kp = ik_fp8 + ulong(log_id) * 128ul + d0;
                device bfloat* op = out_i + ulong(m) * 128ul + d0;
                #pragma unroll
                for (uint c = 0u; c < 32u; ++c) {
                    ushort kb = ushort(kp[c]);
                    op[c] = bfloat(float(as_type<half>(ushort(((kb & 127u) << 7) | ((kb & 128u) << 8)))) * isc);
                }
            }
        }
        """,
    )


@lru_cache(None)
def _shared16_e8_mqa_kernel():
    """Shared-16-Head Split-K Transform-Fusion attention kernel over GPU 8-way E8 LRU + Sink + Tail."""
    return mx.fast.metal_kernel(
        name="nano_shared16_e8_mqa",
        input_names=[
            "q_yk", "q_i", "q_raw", "q_mu",
            "out_slots", "lru_y", "lru_i",
            "sink_k", "sink_ks", "sink_v", "sink_vs",
            "tail_k", "tail_ks", "tail_v", "tail_vs",
        ],
        output_names=["p_yk", "p_yv", "p_i", "p_ex", "p_stats"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint G = 8u, BK = G * 8u, K = uint(K_SEL);
        constexpr uint W = 256u / G, R = W / 8u;
        constexpr uint WI = 128u / G, RI = WI / 8u;
        constexpr uint HEADS = 16u / G;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, group = tid >> 5u;
        uint tok = threadgroup_position_in_grid.x;
        uint split = threadgroup_position_in_grid.y;
        uint r = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
        uint c = ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u;

        threadgroup half tg_qyk[16 * 256];
        threadgroup half tg_qr[16 * 256];
        threadgroup half tg_qi[16 * 128];
        threadgroup float tg_qmu[16];
        threadgroup float prob[16][BK];
        threadgroup float scale_tg[16];

        for (uint i = tid; i < 16u * 256u; i += G * 32u) {
            tg_qyk[i] = half(float(q_yk[ulong(tok) * 16u * 256u + i]) * 0.0625f);
            tg_qr[i]  = half(float(q_raw[ulong(tok) * 16u * 256u + i]) * 0.0625f);
        }
        if (HAS_WK) {
            for (uint i = tid; i < 16u * 128u; i += G * 32u)
                tg_qi[i] = half(float(q_i[ulong(tok) * 16u * 128u + i]) * 0.0625f);
        }
        if (tid < 16u) tg_qmu[tid] = q_mu[tok * 16u + tid] * 0.0625f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 O_yv[2][R], O_yk[2][R], O_ex[2][R], O_i[2][RI];
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                O_yv[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                O_yk[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                O_ex[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma unroll
            for (uint i = 0u; i < RI; ++i)
                O_i[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float peak[HEADS], mass[HEADS], m_e8[HEADS];
        #pragma unroll
        for (uint h = 0u; h < HEADS; ++h) { peak[h] = -1.e30f; mass[h] = 0.0f; m_e8[h] = 0.0f; }

        const device uint* row_slots = out_slots + ulong(tok) * K;

        for (uint base = split * BK; base < K; base += uint(S) * BK) {
            uint p = base + group * 8u + r;
            uint sl = (p < K) ? row_slots[p] : 0xFFFFFFFFu;
            bool valid = (sl != 0xFFFFFFFFu);
            uint tag = sl >> 28u;
            uint idx = sl & 0x0FFFFFFFu;
            bool is_e8 = valid && (tag == 0u);

            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint i = 0u; i < 256u; i += 8u) {
                simdgroup_float8x8 K_e8, K_ex;
                if (is_e8) {
                    const device bfloat* yp = lru_y + ulong(idx) * 512ul + i + c;
                    K_e8.thread_elements()[0] = float(yp[0]);
                    K_e8.thread_elements()[1] = float(yp[1]);
                    K_ex.thread_elements()[0] = 0.0f; K_ex.thread_elements()[1] = 0.0f;
                } else if (valid) {
                    uint ksc_u = (tag == 1u) ? uint(sink_ks[ulong(idx) * 2ul + (i >> 7u)]) : uint(tail_ks[ulong(idx) * 2ul + (i >> 7u)]);
                    float ks = as_type<float>((ksc_u + 8u) << 23u);
                    ushort b0 = (tag == 1u) ? ushort(sink_k[ulong(idx) * 256ul + i + c]) : ushort(tail_k[ulong(idx) * 256ul + i + c]);
                    ushort b1 = (tag == 1u) ? ushort(sink_k[ulong(idx) * 256ul + i + c + 1u]) : ushort(tail_k[ulong(idx) * 256ul + i + c + 1u]);
                    K_ex.thread_elements()[0] = float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))) * ks;
                    K_ex.thread_elements()[1] = float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))) * ks;
                    K_e8.thread_elements()[0] = 0.0f; K_e8.thread_elements()[1] = 0.0f;
                } else {
                    K_e8.thread_elements()[0] = 0.0f; K_e8.thread_elements()[1] = 0.0f;
                    K_ex.thread_elements()[0] = 0.0f; K_ex.thread_elements()[1] = 0.0f;
                }
                simdgroup_half8x8 Q0h, Q1h;
                simdgroup_load(Q0h, tg_qyk + i, 256, ulong2(0), true);
                simdgroup_multiply_accumulate(S0, K_e8, Q0h, S0);
                simdgroup_load(Q1h, tg_qyk + 8u * 256u + i, 256, ulong2(0), true);
                simdgroup_multiply_accumulate(S1, K_e8, Q1h, S1);
                if (simd_any(valid && !is_e8)) {
                    simdgroup_load(Q0h, tg_qr + i, 256, ulong2(0), true);
                    simdgroup_multiply_accumulate(S0, K_ex, Q0h, S0);
                    simdgroup_load(Q1h, tg_qr + 8u * 256u + i, 256, ulong2(0), true);
                    simdgroup_multiply_accumulate(S1, K_ex, Q1h, S1);
                }
            }
            if (HAS_WK && simd_any(is_e8)) {
                for (uint i = 0u; i < 128u; i += 8u) {
                    simdgroup_float8x8 Ki;
                    if (is_e8) {
                        const device bfloat* ip = lru_i + ulong(idx) * 128ul + i + c;
                        Ki.thread_elements()[0] = float(ip[0]);
                        Ki.thread_elements()[1] = float(ip[1]);
                    } else {
                        Ki.thread_elements()[0] = 0.0f; Ki.thread_elements()[1] = 0.0f;
                    }
                    simdgroup_half8x8 Q0h, Q1h;
                    simdgroup_load(Q0h, tg_qi + i, 128, ulong2(0), true);
                    simdgroup_multiply_accumulate(S0, Ki, Q0h, S0);
                    simdgroup_load(Q1h, tg_qi + 8u * 128u + i, 128, ulong2(0), true);
                    simdgroup_multiply_accumulate(S1, Ki, Q1h, S1);
                }
            }
            float m0 = is_e8 ? tg_qmu[c] : 0.0f;
            float m1 = is_e8 ? tg_qmu[c + 1u] : 0.0f;
            float m2 = is_e8 ? tg_qmu[8u + c] : 0.0f;
            float m3 = is_e8 ? tg_qmu[8u + c + 1u] : 0.0f;
            prob[c][group * 8u + r]          = valid ? (S0.thread_elements()[0] + m0) : -1.e30f;
            prob[c + 1u][group * 8u + r]     = valid ? (S0.thread_elements()[1] + m1) : -1.e30f;
            prob[8u + c][group * 8u + r]     = valid ? (S1.thread_elements()[0] + m2) : -1.e30f;
            prob[8u + c + 1u][group * 8u + r] = valid ? (S1.thread_elements()[1] + m3) : -1.e30f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint h = 0u; h < HEADS; ++h) {
                uint head = group * HEADS + h;
                float s0 = prob[head][lane], s1 = prob[head][lane + 32u];
                float nxt = max(peak[h], simd_max(max(s0, s1)));
                float a = (mass[h] > 0.0f) ? exp(peak[h] - nxt) : 0.0f;
                float p0 = (s0 > -1.e29f) ? exp(s0 - nxt) : 0.0f;
                float p1 = (s1 > -1.e29f) ? exp(s1 - nxt) : 0.0f;
                prob[head][lane] = p0;
                prob[head][lane + 32u] = p1;
                uint sl0 = (base + lane < K) ? row_slots[base + lane] : 0xFFFFFFFFu;
                uint sl1 = (base + lane + 32u < K) ? row_slots[base + lane + 32u] : 0xFFFFFFFFu;
                float e0 = ((sl0 != 0xFFFFFFFFu) && ((sl0 >> 28u) == 0u)) ? p0 : 0.0f;
                float e1 = ((sl1 != 0xFFFFFFFFu) && ((sl1 >> 28u) == 0u)) ? p1 : 0.0f;
                mass[h] = mass[h] * a + simd_sum(p0 + p1);
                m_e8[h] = m_e8[h] * a + simd_sum(e0 + e1);
                peak[h] = nxt;
                if (lane == 0u) scale_tg[head] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                float a = scale_tg[h * 8u + r];
                #pragma unroll
                for (uint i = 0u; i < R; ++i) {
                    O_yv[h][i].thread_elements()[0] *= a; O_yv[h][i].thread_elements()[1] *= a;
                    O_yk[h][i].thread_elements()[0] *= a; O_yk[h][i].thread_elements()[1] *= a;
                    O_ex[h][i].thread_elements()[0] *= a; O_ex[h][i].thread_elements()[1] *= a;
                }
                #pragma unroll
                for (uint i = 0u; i < RI; ++i) {
                    O_i[h][i].thread_elements()[0] *= a; O_i[h][i].thread_elements()[1] *= a;
                }
            }

            for (uint s = 0u; s < BK / 8u; ++s) {
                uint pv = base + s * 8u + r;
                uint slv = (pv < K) ? row_slots[pv] : 0xFFFFFFFFu;
                bool vv = (slv != 0xFFFFFFFFu);
                uint tv = slv >> 28u;
                uint iv = slv & 0x0FFFFFFFu;
                bool ve8 = vv && (tv == 0u);
                simdgroup_float8x8 P0, P1;
                simdgroup_load(P0, &prob[0][s * 8u], BK);
                simdgroup_load(P1, &prob[8][s * 8u], BK);
                #pragma unroll
                for (uint i = 0u; i < R; ++i) {
                    uint d = group * W + i * 8u + c;
                    simdgroup_float8x8 Vyv, Vyk, Vex;
                    if (ve8) {
                        const device bfloat* yp = lru_y + ulong(iv) * 512ul;
                        Vyv.thread_elements()[0] = float(yp[256u + d]); Vyv.thread_elements()[1] = float(yp[256u + d + 1u]);
                        Vyk.thread_elements()[0] = float(yp[d]);        Vyk.thread_elements()[1] = float(yp[d + 1u]);
                        Vex.thread_elements()[0] = 0.0f; Vex.thread_elements()[1] = 0.0f;
                    } else if (vv) {
                        uint vsc_u = (tv == 1u) ? uint(sink_vs[ulong(iv) * 2ul + (d >> 7u)]) : uint(tail_vs[ulong(iv) * 2ul + (d >> 7u)]);
                        float vs = as_type<float>((vsc_u + 8u) << 23u);
                        ushort b0 = (tv == 1u) ? ushort(sink_v[ulong(iv) * 256ul + d]) : ushort(tail_v[ulong(iv) * 256ul + d]);
                        ushort b1 = (tv == 1u) ? ushort(sink_v[ulong(iv) * 256ul + d + 1u]) : ushort(tail_v[ulong(iv) * 256ul + d + 1u]);
                        Vex.thread_elements()[0] = float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))) * vs;
                        Vex.thread_elements()[1] = float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))) * vs;
                        Vyv.thread_elements()[0] = 0.0f; Vyv.thread_elements()[1] = 0.0f;
                        Vyk.thread_elements()[0] = 0.0f; Vyk.thread_elements()[1] = 0.0f;
                    } else {
                        Vyv.thread_elements()[0] = 0.0f; Vyv.thread_elements()[1] = 0.0f;
                        Vyk.thread_elements()[0] = 0.0f; Vyk.thread_elements()[1] = 0.0f;
                        Vex.thread_elements()[0] = 0.0f; Vex.thread_elements()[1] = 0.0f;
                    }
                    simdgroup_multiply_accumulate(O_yv[0][i], P0, Vyv, O_yv[0][i]);
                    simdgroup_multiply_accumulate(O_yv[1][i], P1, Vyv, O_yv[1][i]);
                    if (HAS_WV) {
                        simdgroup_multiply_accumulate(O_yk[0][i], P0, Vyk, O_yk[0][i]);
                        simdgroup_multiply_accumulate(O_yk[1][i], P1, Vyk, O_yk[1][i]);
                    }
                    if (simd_any(vv && !ve8)) {
                        simdgroup_multiply_accumulate(O_ex[0][i], P0, Vex, O_ex[0][i]);
                        simdgroup_multiply_accumulate(O_ex[1][i], P1, Vex, O_ex[1][i]);
                    }
                }
                if (HAS_WV && HAS_I && simd_any(ve8)) {
                    #pragma unroll
                    for (uint i = 0u; i < RI; ++i) {
                        uint d = group * WI + i * 8u + c;
                        simdgroup_float8x8 Vi;
                        if (ve8) {
                            const device bfloat* ip = lru_i + ulong(iv) * 128ul + d;
                            Vi.thread_elements()[0] = float(ip[0]); Vi.thread_elements()[1] = float(ip[1]);
                        } else {
                            Vi.thread_elements()[0] = 0.0f; Vi.thread_elements()[1] = 0.0f;
                        }
                        simdgroup_multiply_accumulate(O_i[0][i], P0, Vi, O_i[0][i]);
                        simdgroup_multiply_accumulate(O_i[1][i], P1, Vi, O_i[1][i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0u) {
            #pragma unroll
            for (uint h = 0u; h < HEADS; ++h) {
                uint head = group * HEADS + h;
                ulong st_off = ((ulong(tok) * uint(S) + split) * 16u + head) * 3ul;
                p_stats[st_off + 0u] = peak[h];
                p_stats[st_off + 1u] = mass[h];
                p_stats[st_off + 2u] = m_e8[h];
            }
        }
        ulong off256 = ((ulong(tok) * uint(S) + split) * 16u + r) * 256ul + group * W + c;
        ulong off128 = ((ulong(tok) * uint(S) + split) * 16u + r) * 128ul + group * WI + c;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                ulong o = off256 + h * 8u * 256u + i * 8u;
                p_yv[o] = O_yv[h][i].thread_elements()[0]; p_yv[o + 1u] = O_yv[h][i].thread_elements()[1];
                p_yk[o] = O_yk[h][i].thread_elements()[0]; p_yk[o + 1u] = O_yk[h][i].thread_elements()[1];
                p_ex[o] = O_ex[h][i].thread_elements()[0]; p_ex[o + 1u] = O_ex[h][i].thread_elements()[1];
            }
            #pragma unroll
            for (uint i = 0u; i < RI; ++i) {
                ulong o = off128 + h * 8u * 128u + i * 8u;
                p_i[o] = O_i[h][i].thread_elements()[0]; p_i[o + 1u] = O_i[h][i].thread_elements()[1];
            }
        }
        """,
    )


@lru_cache(None)
def _unified_fp8_mqa_kernel():
    """Shared-16-Head Split-K FP8 MQA over GPU 8-way FP8-LRU (`tag=0`) + Sink (`tag=1`) + Tail (`tag=2`)."""
    return mx.fast.metal_kernel(
        name="nano_unified_fp8_mqa",
        input_names=[
            "q", "out_slots",
            "lru_k", "lru_ks", "lru_v", "lru_vs",
            "sink_k", "sink_ks", "sink_v", "sink_vs",
            "tail_k", "tail_ks", "tail_v", "tail_vs",
        ],
        output_names=["part_out", "part_stats"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint G = 16u, BK = G * 8u, K = uint(K_SEL);
        constexpr uint W = 256u / G, R = W / 8u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, group = tid >> 5u;
        uint tok = threadgroup_position_in_grid.x;
        uint split = threadgroup_position_in_grid.y;
        uint r = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
        uint c = ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u;

        threadgroup half tg_q[16 * 256];
        threadgroup float prob[16][BK];
        threadgroup float scale_tg[16];
        for (uint i = tid; i < 16u * 256u; i += G * 32u)
            tg_q[i] = half(float(q[ulong(tok) * 16u * 256u + i]) * 0.0625f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 O[2][R];
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h)
            #pragma unroll
            for (uint i = 0u; i < R; ++i)
                O[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float peak = -1.e30f, mass = 0.0f;
        const device uint* row_slots = out_slots + ulong(tok) * K;

        for (uint base = split * BK; base < K; base += uint(S) * BK) {
            uint p = base + group * 8u + r;
            uint sl = (p < K) ? row_slots[p] : 0xFFFFFFFFu;
            bool valid = (sl != 0xFFFFFFFFu);
            uint tag = sl >> 28u;
            uint idx = sl & 0x0FFFFFFFu;

            uint ksc0_u = (tag == 0u) ? uint(lru_ks[ulong(idx) * 2ul + 0u])
                                      : ((tag == 1u) ? uint(sink_ks[ulong(idx) * 2ul + 0u]) : uint(tail_ks[ulong(idx) * 2ul + 0u]));
            uint ksc1_u = (tag == 0u) ? uint(lru_ks[ulong(idx) * 2ul + 1u])
                                      : ((tag == 1u) ? uint(sink_ks[ulong(idx) * 2ul + 1u]) : uint(tail_ks[ulong(idx) * 2ul + 1u]));
            float ks0 = valid ? as_type<float>((ksc0_u + 8u) << 23u) : 0.0f;
            float ks1 = valid ? as_type<float>((ksc1_u + 8u) << 23u) : 0.0f;

            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint i = 0u; i < 256u; i += 8u) {
                simdgroup_float8x8 Km;
                if (valid) {
                    float ks = (i < 128u) ? ks0 : ks1;
                    ulong kpos = ulong(idx) * 256ul + i + c;
                    ushort b0 = (tag == 0u) ? ushort(lru_k[kpos])
                                            : ((tag == 1u) ? ushort(sink_k[kpos]) : ushort(tail_k[kpos]));
                    ushort b1 = (tag == 0u) ? ushort(lru_k[kpos + 1u])
                                            : ((tag == 1u) ? ushort(sink_k[kpos + 1u]) : ushort(tail_k[kpos + 1u]));
                    Km.thread_elements()[0] = float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))) * ks;
                    Km.thread_elements()[1] = float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))) * ks;
                } else {
                    Km.thread_elements()[0] = 0.0f; Km.thread_elements()[1] = 0.0f;
                }
                simdgroup_half8x8 Q0h, Q1h;
                simdgroup_load(Q0h, tg_q + i, 256, ulong2(0), true);
                simdgroup_multiply_accumulate(S0, Km, Q0h, S0);
                simdgroup_load(Q1h, tg_q + 8u * 256u + i, 256, ulong2(0), true);
                simdgroup_multiply_accumulate(S1, Km, Q1h, S1);
            }
            prob[c][group * 8u + r]          = valid ? S0.thread_elements()[0] : -1.e30f;
            prob[c + 1u][group * 8u + r]     = valid ? S0.thread_elements()[1] : -1.e30f;
            prob[8u + c][group * 8u + r]     = valid ? S1.thread_elements()[0] : -1.e30f;
            prob[8u + c + 1u][group * 8u + r] = valid ? S1.thread_elements()[1] : -1.e30f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s0 = prob[group][lane], s1 = prob[group][lane + 32u];
            float s2 = prob[group][lane + 64u], s3 = prob[group][lane + 96u];
            float nxt = max(peak, simd_max(max(max(s0, s1), max(s2, s3))));
            float a = (mass > 0.0f) ? exp(peak - nxt) : 0.0f;
            float p0 = (s0 > -1.e29f) ? exp(s0 - nxt) : 0.0f;
            float p1 = (s1 > -1.e29f) ? exp(s1 - nxt) : 0.0f;
            float p2 = (s2 > -1.e29f) ? exp(s2 - nxt) : 0.0f;
            float p3 = (s3 > -1.e29f) ? exp(s3 - nxt) : 0.0f;
            prob[group][lane] = p0; prob[group][lane + 32u] = p1;
            prob[group][lane + 64u] = p2; prob[group][lane + 96u] = p3;
            mass = mass * a + simd_sum(p0 + p1 + p2 + p3);
            peak = nxt;
            if (lane == 0u) scale_tg[group] = a;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                float ah = scale_tg[h * 8u + r];
                #pragma unroll
                for (uint i = 0u; i < R; ++i) {
                    O[h][i].thread_elements()[0] *= ah;
                    O[h][i].thread_elements()[1] *= ah;
                }
            }

            uint d0 = group * W + c;
            for (uint s = 0u; s < BK / 8u; ++s) {
                uint pv = base + s * 8u + r;
                uint slv = (pv < K) ? row_slots[pv] : 0xFFFFFFFFu;
                bool vv = (slv != 0xFFFFFFFFu);
                uint tv = slv >> 28u;
                uint iv = slv & 0x0FFFFFFFu;
                uint vsc_u = (tv == 0u) ? uint(lru_vs[ulong(iv) * 2ul + (d0 >> 7u)])
                                        : ((tv == 1u) ? uint(sink_vs[ulong(iv) * 2ul + (d0 >> 7u)]) : uint(tail_vs[ulong(iv) * 2ul + (d0 >> 7u)]));
                float vs = vv ? as_type<float>((vsc_u + 8u) << 23u) : 0.0f;

                simdgroup_float8x8 P0, P1;
                simdgroup_load(P0, &prob[0][s * 8u], BK);
                simdgroup_load(P1, &prob[8][s * 8u], BK);
                #pragma unroll
                for (uint i = 0u; i < R; ++i) {
                    simdgroup_float8x8 Vm;
                    if (vv) {
                        ulong vpos = ulong(iv) * 256ul + d0 + i * 8u;
                        ushort b0 = (tv == 0u) ? ushort(lru_v[vpos])
                                               : ((tv == 1u) ? ushort(sink_v[vpos]) : ushort(tail_v[vpos]));
                        ushort b1 = (tv == 0u) ? ushort(lru_v[vpos + 1u])
                                               : ((tv == 1u) ? ushort(sink_v[vpos + 1u]) : ushort(tail_v[vpos + 1u]));
                        Vm.thread_elements()[0] = float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))) * vs;
                        Vm.thread_elements()[1] = float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))) * vs;
                    } else {
                        Vm.thread_elements()[0] = 0.0f; Vm.thread_elements()[1] = 0.0f;
                    }
                    simdgroup_multiply_accumulate(O[0][i], P0, Vm, O[0][i]);
                    simdgroup_multiply_accumulate(O[1][i], P1, Vm, O[1][i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0u) {
            ulong st = ((ulong(tok) * uint(S) + split) * 16u + group) * 2ul;
            part_stats[st] = peak;
            part_stats[st + 1u] = mass;
        }
        ulong off = ((ulong(tok) * uint(S) + split) * 16u + r) * 256ul + group * W + c;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                part_out[off + h * 8u * 256u + i * 8u] = O[h][i].thread_elements()[0];
                part_out[off + h * 8u * 256u + i * 8u + 1u] = O[h][i].thread_elements()[1];
            }
        }
        """,
    )

# Worst-case 64 symbols * (9-bit tANS + 8-bit raw escape) = 1088 bits = 68 uint16 words < 72!
_CHOL4_BLK_MAX_W = 72

_METAL_FLOAT_TO_E4M3FN = """
static inline uchar float_to_e4m3fn(float x) {
    uint sign = (as_type<uint>(x) >> 24u) & 0x80u;
    float ax = min(abs(x), 448.0f);
    if (ax < 0.015625f) {
        uint m = uint(rint(ax * 512.0f));
        return uchar(sign | m);
    }
    uint bits = as_type<uint>(ax);
    uint lsb = (bits >> 20u) & 1u;
    uint rounded = bits + ((1u << 19u) - 1u) + lsb;
    uint e8 = ((rounded >> 23u) & 0xFFu) - 120u;
    uint m3 = (rounded >> 20u) & 7u;
    return uchar(sign | min((e8 << 3u) | m3, 0x7Eu));
}
"""


@lru_cache(None)
def _chol4_1tok_encode_kernel():
    """Pure-GPU 1-token 4-block (4 lanes/tok, 64 syms/lane) 8-bucket Outward-SNR 9-bit tANS encoder."""
    return mx.fast.metal_kernel(
        name="nano_kv_live_chol4_enc_v2",
        input_names=["tgt_fp8", "pred_f32", "scales_u8", "perm_u16", "sig_p", "enc_next", "enc_meta"],
        output_names=["init_u", "lane_lens", "staged_u16"],
        header=_METAL_FLOAT_TO_E4M3FN,
        compile_options={"math_mode": "fast"},
        source=f"""
        // 128 threads/TG -> 32 tokens/TG, 4 lanes/token (lane b encodes block b: 64 contiguous permuted channels!).
        constexpr uint M_LUT = 512u;
        constexpr uint N_BKT = 8u;
        constexpr uint MAX_W = {_CHOL4_BLK_MAX_W}u;
        uint tid = thread_position_in_threadgroup.x;
        uint tok_id = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint blk = tid & 3u;
        uint n_tok = uint(tgt_fp8_shape[0]);

        threadgroup ushort tg_next[N_BKT * M_LUT];  // 8 KB
        threadgroup ushort4 tg_meta[N_BKT * 32u];   // 2 KB
        for (uint i = tid; i < N_BKT * M_LUT; i += 128u) tg_next[i] = enc_next[i];
        for (uint i = tid; i < N_BKT * 32u; i += 128u) {{
            uint b = i * 4u;
            tg_meta[i] = ushort4(enc_meta[b], enc_meta[b+1u], enc_meta[b+2u], enc_meta[b+3u]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_id >= n_tok) return;

        uint c0 = blk * 64u;
        ulong base_tok = ulong(tok_id) * 256ul;
        float sc0 = as_type<float>(uint(scales_u8[ulong(tok_id) * 2ul + 0u]) << 23u);
        float sc1 = as_type<float>(uint(scales_u8[ulong(tok_id) * 2ul + 1u]) << 23u);
        float inv_sc0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        float inv_sc1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;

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

        for (int c = 63; c >= 0; --c) {{
            uint ch = c0 + uint(c);
            uint orig_ch = uint(perm_u16[ch]);
            uchar tb = tgt_fp8[base_tok + orig_ch];
            float pf = pred_f32[base_tok + ch];
            float inv_sc = (orig_ch < 128u) ? inv_sc0 : inv_sc1;
            uchar pb = float_to_e4m3fn(pf * inv_sc);
            float snr = abs(pf) / max(sig_p[ch], 1e-6f);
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
        ulong dst_base = (ulong(tok_id) * 4ul + blk) * MAX_W;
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
        init_u[ulong(tok_id) * 4ul + blk] = ushort(st - M_LUT);
        lane_lens[ulong(tok_id) * 4ul + blk] = uchar(n_words);
        """,
    )


@lru_cache(None)
def _chol4_1tok_decode_block_fused_kernel():
    """Fused 1-token Cholesky block decoder: quantises pred, decodes tANS9, writes both FP8 and BF16 resid."""
    return mx.fast.metal_kernel(
        name="nano_kv_live_chol4_dec_blk_fused",
        input_names=[
            "ids", "n_valid_arr", "ext_p", "delta_b", "scales_u8", "perm_b", "sig_b",
            "dec_lut", "blk_base_offs", "tok_rel_offs", "blk_hdrs", "packed_u16", "fp8_lut",
        ],
        output_names=["out_fp8_b", "out_r_bf16"],
        header=_METAL_FLOAT_TO_E4M3FN,
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint M_LUT = 512u;
        uint lid = thread_position_in_threadgroup.x;
        uint sid = thread_position_in_grid.x;
        uint n_sel = min(uint(ids_shape[0]), n_valid_arr[0]);

        threadgroup uint tg_lut[8u * M_LUT]; // 16 KB
        for (uint i = lid; i < 8u * M_LUT; i += 256u) tg_lut[i] = dec_lut[i];
        threadgroup float tg_fp8[256];
        if (lid < 256u) tg_fp8[lid] = fp8_lut[lid];
        threadgroup float tg_sig[64];
        threadgroup ushort tg_perm[64];
        if (lid < 64u) {
            tg_sig[lid] = max(sig_b[lid], 1e-6f);
            tg_perm[lid] = perm_b[lid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sid >= n_sel) return;

        uint tok_id = ids[sid];
        ulong hdr_base = ulong(tok_id) * 4ul;
        uint h0 = uint(blk_hdrs[hdr_base + 0u]);
        uint h1 = uint(blk_hdrs[hdr_base + 1u]);
        uint h2 = uint(blk_hdrs[hdr_base + 2u]);
        uint h3 = uint(blk_hdrs[hdr_base + 3u]);

        uint rel_in_tok = 0u;
        uint my_hdr = h0;
        if (uint(BLK) == 1u) { rel_in_tok = (h0 >> 9u); my_hdr = h1; }
        else if (uint(BLK) == 2u) { rel_in_tok = (h0 >> 9u) + (h1 >> 9u); my_hdr = h2; }
        else if (uint(BLK) == 3u) { rel_in_tok = (h0 >> 9u) + (h1 >> 9u) + (h2 >> 9u); my_hdr = h3; }

        uint u = my_hdr & 0x1FFu;
        uint my_len = my_hdr >> 9u;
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

        float sc0 = as_type<float>(uint(scales_u8[ulong(tok_id) * 2ul + 0u]) << 23u);
        float sc1 = as_type<float>(uint(scales_u8[ulong(tok_id) * 2ul + 1u]) << 23u);
        float inv_sc0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        float inv_sc1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;

        uint c0 = uint(BLK) * 64u;
        ulong ext_base = ulong(sid) * 256ul + ulong(c0);
        ulong out_base = ulong(sid) * 64ul;

        for (uint c = 0u; c < 64u; ++c) {
            float ext_v = ext_p[ext_base + c];
            float pf = (uint(BLK) == 0u) ? ext_v : (ext_v + float(delta_b[out_base + c]));
            uint orig_ch = uint(tg_perm[c]);
            float sc = (orig_ch < 128u) ? sc0 : sc1;
            float inv_sc = (orig_ch < 128u) ? inv_sc0 : inv_sc1;
            uchar pb = float_to_e4m3fn(pf * inv_sc);

            float snr = abs(pf) / tg_sig[c];
            uint bk = (snr < 0.35f) ? 0u : ((snr < 0.80f) ? 1u : ((snr < 1.40f) ? 2u :
                      ((snr < 2.20f) ? 3u : ((snr < 3.30f) ? 4u : ((snr < 5.00f) ? 5u :
                      ((snr < 8.00f) ? 6u : 7u))))));

            uint entry = tg_lut[bk * M_LUT + u];
            uint sym = entry & 0x3Fu;
            uint nb = (entry >> 6u) & 0x1Fu;
            uint b_base = (entry >> 11u) & 0xFFFu;
            u = b_base + read_bits(nb);

            uchar rec_b;
            if (bk == 0u) {
                uint m_bit = read_bits(3u);
                uint sgn_b = (pf < 0.0f) ? 1u : 0u;
                uint s_bit = ((sym >> 4u) & 1u) ^ sgn_b;
                uint e_bit = sym & 15u;
                rec_b = uchar((s_bit << 7u) | (e_bit << 3u) | m_bit);
            } else if (sym < 31u) {
                int d_out = int(sym) - 15;
                int rp = (pb < 128u) ? int(pb) : (-int(pb - 128u) - 1);
                int rt = (pf >= 0.0f) ? (rp + d_out) : (rp - d_out);
                rec_b = (rt >= 0) ? uchar(rt) : uchar(128 - rt - 1);
            } else {
                rec_b = uchar(read_bits(8u));
            }
            out_fp8_b[out_base + c] = rec_b;
            if (uint(BLK) < 3u) {
                out_r_bf16[out_base + c] = bfloat(tg_fp8[rec_b] * sc - ext_v);
            }
        }
        """,
    )


@lru_cache(None)
def _chol4_unperm_and_f32_kernel():
    """Fused 4-block unpermute -> `(S, 256)` uint8 AND optional FP32 decode in one single launch!"""
    return mx.fast.metal_kernel(
        name="nano_kv_live_chol4_unperm",
        input_names=["b0", "b1", "b2", "b3", "n_valid_arr", "inv_perm_u16", "scales_sel", "fp8_lut"],
        output_names=["out_fp8", "out_f32"],
        compile_options={"math_mode": "fast"},
        source="""
        uint lid = thread_position_in_threadgroup.x;
        uint tok = threadgroup_position_in_grid.x;
        uint n_sel = min(uint(b0_shape[0]), n_valid_arr[0]);
        threadgroup float tg_fp8[256];
        if (lid < 256u) tg_fp8[lid] = fp8_lut[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok >= n_sel) return;

        // 256 threads/TG -> 1 thread per output channel ch = lid!
        uint p_pos = uint(inv_perm_u16[lid]);
        uint blk = p_pos >> 6u;
        uint c = p_pos & 63u;
        ulong src = ulong(tok) * 64ul + ulong(c);
        uchar bv = (blk == 0u) ? b0[src] : ((blk == 1u) ? b1[src] : ((blk == 2u) ? b2[src] : b3[src]));
        ulong dst = ulong(tok) * 256ul + ulong(lid);
        out_fp8[dst] = bv;
        if (uint(WANT_F32) != 0u) {
            float sc = as_type<float>(uint(scales_sel[ulong(tok) * 2ul + (lid >> 7u)]) << 23u);
            out_f32[dst] = tg_fp8[bv] * sc;
        }
        """,
    )


class _LiveChol4Tensor:
    """1-token random-access bit-exact 4-Block Pivoted Cholesky store for one `(N, 256)` FP8 tensor."""

    def __init__(self, ridge: float = 0.5) -> None:
        self.ridge = float(ridge)
        self.n_compressed = 0
        self._calibrated = False
        self._has_ext = False
        self._perm_i32: mx.array | None = None
        self._perm_u16: mx.array | None = None
        self._inv_perm_u16: mx.array | None = None
        self._w_ext_bf16: mx.array | None = None
        self._b_ext_p: mx.array | None = None  # already permuted!
        self._w_bf16: list[mx.array] = []
        self._sig_p: mx.array | None = None
        self._dec_lut: mx.array | None = None
        self._enc_next: mx.array | None = None
        self._enc_meta: mx.array | None = None
        # Flat contiguous compressed GPU store.
        self._blk_base_offs: mx.array | None = None
        self._tok_rel_offs: mx.array | None = None
        self._blk_hdrs: mx.array | None = None
        self._packed_u16: mx.array | None = None
        self._scales: mx.array | None = None

    def _calibrate(
        self, tgt_fp8: mx.array, tgt_sc: mx.array, ext_f32: mx.array | None
    ) -> None:
        n = int(tgt_fp8.shape[0])
        cal_idx = _calib_indices(n, _CALIB_TOKENS)
        cal_idx_mx = mx.array(cal_idx, mx.int32)
        n_cal = int(cal_idx.size)
        y_cal_mx = fp8_e8m0_to_f32_mx(tgt_fp8[cal_idx_mx], tgt_sc[cal_idx_mx])

        w_ext_bf16_raw: mx.array | None = None
        if ext_f32 is not None:
            x_cal_mx = ext_f32[cal_idx_mx].astype(mx.float32)
            mx.eval(y_cal_mx, x_cal_mx)
            y_cal = np.asarray(y_cal_mx, dtype=np.float32)
            x_cal = np.asarray(x_cal_mx, dtype=np.float32)
            w_ext_np, ext_oof_cand = _fit_ridge_oof_2fold(
                x_cal, y_cal, ridge_rel=min(0.10, max(0.005, self.ridge * 0.04))
            )
            var_y = float(np.var(y_cal)) + 1e-8
            r2_ext = 1.0 - float(np.var(y_cal - ext_oof_cand)) / var_y
            if r2_ext >= 0.08:
                self._has_ext = True
                ext_oof = ext_oof_cand
                _, _, w_ext_bf16_raw = _quantize_pred_w_i8(w_ext_np[:-1])
                b_ext_np = w_ext_np[-1:]
            else:
                self._has_ext = False
                mu_np = y_cal.mean(axis=0, keepdims=True).astype(np.float32)
                ext_oof = np.broadcast_to(mu_np, y_cal.shape).copy()
                b_ext_np = mu_np
        else:
            mx.eval(y_cal_mx)
            y_cal = np.asarray(y_cal_mx, dtype=np.float32)
            self._has_ext = False
            mu_np = y_cal.mean(axis=0, keepdims=True).astype(np.float32)
            ext_oof = np.broadcast_to(mu_np, y_cal.shape).copy()
            b_ext_np = mu_np

        r_tr = y_cal - ext_oof
        perm_np = _pivoted_cholesky_order(r_tr)
        inv_perm_np = np.argsort(perm_np).astype(np.uint16)
        self._perm_i32 = mx.array(perm_np, mx.int32)
        self._perm_u16 = mx.array(perm_np.astype(np.uint16), mx.uint16)
        self._inv_perm_u16 = mx.array(inv_perm_np, mx.uint16)
        # Pre-permute external predictor columns directly into Cholesky order (zero runtime gather!).
        self._b_ext_p = mx.array(b_ext_np[:, perm_np], mx.bfloat16)
        if w_ext_bf16_raw is not None:
            self._w_ext_bf16 = mx.contiguous(w_ext_bf16_raw[:, self._perm_i32])
        rp_tr = r_tr[:, perm_np]

        chol_oof = np.zeros_like(rp_tr, dtype=np.float32)
        half = n_cal // 2

        def _fit_blk(r_fit: np.ndarray, c0: int, c1: int) -> np.ndarray:
            xa = r_fit[:, :c0].astype(np.float64)
            yb = r_fit[:, c0:c1].astype(np.float64)
            g = (xa.T @ xa) / max(1, len(r_fit))
            lam = 0.04 * float(np.trace(g) / max(1, c0))
            return np.linalg.solve(g + lam * np.eye(c0), (xa.T @ yb) / max(1, len(r_fit))).astype(np.float32)

        self._w_bf16 = []
        for b in range(1, 4):
            c0, c1 = b * 64, (b + 1) * 64
            wb_full = _fit_blk(rp_tr, c0, c1)
            _, _, wbf = _quantize_pred_w_i8(wb_full)
            self._w_bf16.append(mx.contiguous(wbf))
            if half >= c0:
                for (a0, a1), (b0, b1) in (((0, half), (half, n_cal)), ((half, n_cal), (0, half))):
                    wf = _fit_blk(rp_tr[a0:a1], c0, c1)
                    chol_oof[b0:b1, c0:c1] = rp_tr[b0:b1, :c0] @ wf
            else:
                chol_oof[:, c0:c1] = rp_tr[:, :c0] @ wb_full

        pred_oof_p = (ext_oof[:, perm_np] + chol_oof).astype(np.float32)
        sig_p_np = np.maximum(np.std(y_cal[:, perm_np] - pred_oof_p, axis=0).astype(np.float32), 1e-6)
        self._sig_p = mx.array(sig_p_np, mx.float32)

        sc_cal_p = mx.repeat(tgt_sc[cal_idx_mx], 128, axis=1)[:, self._perm_i32]
        tgt_cal_p = tgt_fp8[cal_idx_mx][:, self._perm_i32]
        pred_oof_fp8_p = _quantize_fp8_per_elem_mx(mx.array(pred_oof_p, mx.float32), sc_cal_p)
        mx.eval(tgt_cal_p, pred_oof_fp8_p)
        dec_lut, enc_next, enc_meta = _fit_8bucket_tables(
            np.asarray(tgt_cal_p),
            np.asarray(pred_oof_fp8_p),
            pred_oof_p,
            sig_p_np,
        )
        self._dec_lut = mx.array(dec_lut, mx.uint32)
        self._enc_next = mx.array(enc_next, mx.uint16)
        self._enc_meta = mx.array(enc_meta, mx.uint16)
        eval_list = [
            self._perm_i32,
            self._perm_u16,
            self._inv_perm_u16,
            self._b_ext_p,
            self._sig_p,
            self._dec_lut,
            self._enc_next,
            self._enc_meta,
            *self._w_bf16,
        ]
        if self._w_ext_bf16 is not None:
            eval_list.append(self._w_ext_bf16)
        mx.eval(*eval_list)
        self._calibrated = True

    def append_block(
        self, tgt_fp8: mx.array, tgt_sc: mx.array, ext_f32: mx.array | None
    ) -> None:
        m = int(tgt_fp8.shape[0])
        if m <= 0:
            return
        if m % 32 != 0:
            raise ValueError(f"LiveSchurChol4KV block size must be multiple of 32, got {m}")
        if not self._calibrated:
            self._calibrate(tgt_fp8, tgt_sc, ext_f32)
        assert (
            self._perm_i32 is not None
            and self._perm_u16 is not None
            and self._b_ext_p is not None
            and self._sig_p is not None
            and self._enc_next is not None
            and self._enc_meta is not None
        )

        if self._has_ext:
            assert ext_f32 is not None and self._w_ext_bf16 is not None
            ext_p = (ext_f32.astype(mx.bfloat16) @ self._w_ext_bf16 + self._b_ext_p).astype(mx.float32)
        else:
            ext_p = mx.broadcast_to(self._b_ext_p.astype(mx.float32), (m, 256))

        sc_p = mx.repeat(tgt_sc, 128, axis=1)[:, self._perm_i32]
        tgt_p = tgt_fp8[:, self._perm_i32]
        y_true_p = _fp8_per_elem_to_f32_mx(tgt_p, sc_p)
        r_exact = (y_true_p - ext_p).astype(mx.bfloat16)

        p0 = ext_p[:, 0:64]
        p1 = ext_p[:, 64:128] + (r_exact[:, 0:64] @ self._w_bf16[0]).astype(mx.float32)
        p2 = ext_p[:, 128:192] + (r_exact[:, 0:128] @ self._w_bf16[1]).astype(mx.float32)
        p3 = ext_p[:, 192:256] + (r_exact[:, 0:192] @ self._w_bf16[2]).astype(mx.float32)
        pred_f32_p = mx.concatenate([p0, p1, p2, p3], axis=1)

        init_u, lane_lens, staged_u16 = _chol4_1tok_encode_kernel()(
            inputs=[
                mx.contiguous(tgt_fp8),
                mx.contiguous(pred_f32_p),
                mx.contiguous(tgt_sc),
                self._perm_u16,
                self._sig_p,
                self._enc_next,
                self._enc_meta,
            ],
            grid=(((m + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, 4), (m, 4), (m, 4, _CHOL4_BLK_MAX_W)],
            output_dtypes=[mx.uint16, mx.uint8, mx.uint16],
        )
        packed_u16, lane_offs = _compact_staged_u16(staged_u16, lane_lens, _CHOL4_BLK_MAX_W)
        tok_offs = lane_offs.reshape(m, 4)[:, 0]
        blk_idx = mx.arange(0, m, 32, dtype=mx.uint32)
        blk_base = tok_offs[blk_idx]
        tok_blk = mx.arange(m, dtype=mx.uint32) >> mx.array(5, mx.uint32)
        tok_rel = (tok_offs - blk_base[tok_blk]).astype(mx.uint16)
        blk_hdrs = init_u | (lane_lens.astype(mx.uint16) << mx.array(9, mx.uint16))
        sc_contig = mx.contiguous(tgt_sc)

        if self._packed_u16 is None:
            self._blk_base_offs = blk_base
            self._tok_rel_offs = tok_rel
            self._blk_hdrs = blk_hdrs
            self._packed_u16 = packed_u16
            self._scales = sc_contig
        else:
            assert (
                self._blk_base_offs is not None
                and self._tok_rel_offs is not None
                and self._blk_hdrs is not None
                and self._scales is not None
            )
            w_shift = mx.array(int(self._packed_u16.shape[0]), mx.uint32)
            self._blk_base_offs = mx.concatenate([self._blk_base_offs, blk_base + w_shift], axis=0)
            self._tok_rel_offs = mx.concatenate([self._tok_rel_offs, tok_rel], axis=0)
            self._blk_hdrs = mx.concatenate([self._blk_hdrs, blk_hdrs], axis=0)
            self._packed_u16 = mx.concatenate([self._packed_u16, packed_u16], axis=0)
            self._scales = mx.concatenate([self._scales, sc_contig], axis=0)

        mx.eval(
            self._blk_base_offs,
            self._tok_rel_offs,
            self._blk_hdrs,
            self._packed_u16,
            self._scales,
        )
        self.n_compressed += m

    def gather_decode(
        self,
        ids: mx.array,
        ext_f32: mx.array | None,
        *,
        want_f32: bool = False,
        n_valid: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Fused bit-exact (`0.00e+00`) GPU gather-decode -> `(fp8[S,256], sc[S,2], opt f32[S,256])`."""
        ids_1d = mx.contiguous(ids.reshape(-1).astype(mx.uint32))
        s = int(ids_1d.shape[0])
        if s == 0:
            return (
                mx.zeros((0, 256), mx.uint8),
                mx.zeros((0, 2), mx.uint8),
                mx.zeros((0, 256), mx.float32) if want_f32 else None,
            )
        assert (
            self._perm_u16 is not None
            and self._inv_perm_u16 is not None
            and self._b_ext_p is not None
            and self._sig_p is not None
            and self._dec_lut is not None
            and self._blk_base_offs is not None
            and self._tok_rel_offs is not None
            and self._blk_hdrs is not None
            and self._packed_u16 is not None
            and self._scales is not None
        )
        n_val_mx = (
            mx.array([s], mx.uint32)
            if n_valid is None
            else n_valid.reshape(1).astype(mx.uint32)
        )
        sc_sel = self._scales[ids_1d]
        if self._has_ext:
            assert ext_f32 is not None and self._w_ext_bf16 is not None
            ext_p = (ext_f32.astype(mx.bfloat16) @ self._w_ext_bf16 + self._b_ext_p).astype(mx.float32)
        else:
            ext_p = mx.broadcast_to(self._b_ext_p.astype(mx.float32), (s, 256))
        ext_p = mx.contiguous(ext_p)

        fp8_lut = _e4m3_lut_mx()
        grid = (((s + 255) // 256) * 256, 1, 1)
        dummy_d = mx.zeros((1,), mx.bfloat16)

        rec_b0, r0 = _chol4_1tok_decode_block_fused_kernel()(
            inputs=[
                ids_1d, n_val_mx, ext_p, dummy_d, self._scales, self._perm_u16[0:64], self._sig_p[0:64],
                self._dec_lut, self._blk_base_offs, self._tok_rel_offs, self._blk_hdrs, self._packed_u16, fp8_lut,
            ],
            template=[("BLK", 0)],
            grid=grid, threadgroup=(256, 1, 1),
            output_shapes=[(s, 64), (s, 64)], output_dtypes=[mx.uint8, mx.bfloat16],
        )
        d1 = r0 @ self._w_bf16[0]
        rec_b1, r1 = _chol4_1tok_decode_block_fused_kernel()(
            inputs=[
                ids_1d, n_val_mx, ext_p, d1, self._scales, self._perm_u16[64:128], self._sig_p[64:128],
                self._dec_lut, self._blk_base_offs, self._tok_rel_offs, self._blk_hdrs, self._packed_u16, fp8_lut,
            ],
            template=[("BLK", 1)],
            grid=grid, threadgroup=(256, 1, 1),
            output_shapes=[(s, 64), (s, 64)], output_dtypes=[mx.uint8, mx.bfloat16],
        )
        r01 = mx.concatenate([r0, r1], axis=1)
        d2 = r01 @ self._w_bf16[1]
        rec_b2, r2 = _chol4_1tok_decode_block_fused_kernel()(
            inputs=[
                ids_1d, n_val_mx, ext_p, d2, self._scales, self._perm_u16[128:192], self._sig_p[128:192],
                self._dec_lut, self._blk_base_offs, self._tok_rel_offs, self._blk_hdrs, self._packed_u16, fp8_lut,
            ],
            template=[("BLK", 2)],
            grid=grid, threadgroup=(256, 1, 1),
            output_shapes=[(s, 64), (s, 64)], output_dtypes=[mx.uint8, mx.bfloat16],
        )
        r012 = mx.concatenate([r01, r2], axis=1)
        d3 = r012 @ self._w_bf16[2]
        rec_b3, _ = _chol4_1tok_decode_block_fused_kernel()(
            inputs=[
                ids_1d, n_val_mx, ext_p, d3, self._scales, self._perm_u16[192:256], self._sig_p[192:256],
                self._dec_lut, self._blk_base_offs, self._tok_rel_offs, self._blk_hdrs, self._packed_u16, fp8_lut,
            ],
            template=[("BLK", 3)],
            grid=grid, threadgroup=(256, 1, 1),
            output_shapes=[(s, 64), (1,)], output_dtypes=[mx.uint8, mx.bfloat16],
        )

        out_fp8, out_f32 = _chol4_unperm_and_f32_kernel()(
            inputs=[rec_b0, rec_b1, rec_b2, rec_b3, n_val_mx, self._inv_perm_u16, sc_sel, fp8_lut],
            template=[("WANT_F32", 1 if want_f32 else 0)],
            grid=(s * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(s, 256), (s, 256) if want_f32 else (1,)],
            output_dtypes=[mx.uint8, mx.float32],
        )
        return out_fp8, sc_sel, (out_f32 if want_f32 else None)

    def compressed_nbytes(self) -> int:
        total = 0
        for arr in (
            self._blk_base_offs,
            self._tok_rel_offs,
            self._blk_hdrs,
            self._packed_u16,
            self._scales,
            self._perm_i32,
            self._perm_u16,
            self._inv_perm_u16,
            self._b_ext_p,
            self._sig_p,
            self._dec_lut,
            self._enc_next,
            self._enc_meta,
            self._w_ext_bf16,
            *self._w_bf16,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def shallow_clone(self) -> _LiveChol4Tensor:
        obj = _LiveChol4Tensor(ridge=self.ridge)
        obj.n_compressed = self.n_compressed
        obj._calibrated = self._calibrated
        obj._has_ext = self._has_ext
        obj._perm_i32 = self._perm_i32
        obj._perm_u16 = self._perm_u16
        obj._inv_perm_u16 = self._inv_perm_u16
        obj._w_ext_bf16 = self._w_ext_bf16
        obj._b_ext_p = self._b_ext_p
        obj._w_bf16 = list(self._w_bf16)
        obj._sig_p = self._sig_p
        obj._dec_lut = self._dec_lut
        obj._enc_next = self._enc_next
        obj._enc_meta = self._enc_meta
        obj._blk_base_offs = self._blk_base_offs
        obj._tok_rel_offs = self._tok_rel_offs
        obj._blk_hdrs = self._blk_hdrs
        obj._packed_u16 = self._packed_u16
        obj._scales = self._scales
        return obj

    def export_state(self, prefix: str = "") -> tuple[dict[str, mx.array], dict]:
        tensors: dict[str, mx.array] = {}
        for attr in (
            "_perm_i32",
            "_perm_u16",
            "_inv_perm_u16",
            "_w_ext_bf16",
            "_b_ext_p",
            "_sig_p",
            "_dec_lut",
            "_enc_next",
            "_enc_meta",
            "_blk_base_offs",
            "_tok_rel_offs",
            "_blk_hdrs",
            "_packed_u16",
            "_scales",
        ):
            val = getattr(self, attr)
            if val is not None:
                tensors[prefix + attr] = val
        for idx, w in enumerate(self._w_bf16):
            tensors[f"{prefix}_w_bf16_{idx}"] = w
        meta = {
            "ridge": self.ridge,
            "n_compressed": self.n_compressed,
            "_calibrated": self._calibrated,
            "_has_ext": self._has_ext,
            "n_w_bf16": len(self._w_bf16),
        }
        return tensors, meta

    @classmethod
    def from_state(cls, tensors: dict[str, mx.array], meta: dict, prefix: str = "") -> _LiveChol4Tensor:
        obj = cls(ridge=float(meta["ridge"]))
        obj.n_compressed = int(meta["n_compressed"])
        obj._calibrated = bool(meta["_calibrated"])
        obj._has_ext = bool(meta["_has_ext"])
        for attr in (
            "_perm_i32",
            "_perm_u16",
            "_inv_perm_u16",
            "_w_ext_bf16",
            "_b_ext_p",
            "_sig_p",
            "_dec_lut",
            "_enc_next",
            "_enc_meta",
            "_blk_base_offs",
            "_tok_rel_offs",
            "_blk_hdrs",
            "_packed_u16",
            "_scales",
        ):
            k = prefix + attr
            if k in tensors:
                setattr(obj, attr, tensors[k])
        obj._w_bf16 = [tensors[f"{prefix}_w_bf16_{i}"] for i in range(int(meta.get("n_w_bf16", 0)))]
        return obj


class LiveSchurChol4KV:
    """Bit-exact (`0.00e+00`) 1-token random-access GPU KV store (`idx_k -> K`, `(K, idx_k) -> V`).

    Exploits cross-tensor predictive lifting from `LiveSplitPlaneIndexer` plus 4-Block Pivoted
    Cholesky and a pre-allocated hot-token GPU LRU slab (`~71%` step-to-step hit rate).
    """

    def __init__(self, lru_capacity: int = 3072) -> None:
        self.n_compressed = 0
        self.lru_capacity = int(max(0, lru_capacity))
        self._k_store = _LiveChol4Tensor(ridge=0.5)
        self._v_store = _LiveChol4Tensor(ridge=1.0)
        self._uses_idx = False
        self._lru_map: OrderedDict[int, int] = OrderedDict()
        self._lru_kv: mx.array | None = None  # (lru_capacity, 512) uint8
        self._lru_sc: mx.array | None = None  # (lru_capacity, 4) uint8
        self._free_slots: list[int] = list(range(self.lru_capacity - 1, -1, -1))
        self.lru_hits = 0
        self.lru_misses = 0

    def append_block(
        self,
        k_codes: mx.array,
        k_scales: mx.array,
        v_codes: mx.array,
        v_scales: mx.array,
        ik_codes: mx.array | None = None,
        ik_scales: mx.array | None = None,
    ) -> None:
        """Compress and append `(M, 256)` K+V tokens (`M % 32 == 0`) conditioned on optional `idx_k`."""
        m = int(k_codes.shape[0])
        if m <= 0:
            return
        if self.n_compressed == 0:
            self._uses_idx = ik_codes is not None and ik_scales is not None
        ik_f32: mx.array | None = None
        if self._uses_idx:
            assert ik_codes is not None and ik_scales is not None
            ik_sc_2d = ik_scales if ik_scales.ndim == 2 else ik_scales[:, None]
            ik_f32 = fp8_e8m0_to_f32_mx(ik_codes, ik_sc_2d)
        k_f32 = fp8_e8m0_to_f32_mx(k_codes, k_scales)
        v_feat = k_f32 if ik_f32 is None else mx.concatenate([k_f32, ik_f32], axis=1)

        self._k_store.append_block(k_codes, k_scales, ik_f32)
        self._v_store.append_block(v_codes, v_scales, v_feat)
        self.n_compressed += m

    def compressed_nbytes(self) -> int:
        return self._k_store.compressed_nbytes() + self._v_store.compressed_nbytes()

    def shallow_clone(self) -> LiveSchurChol4KV:
        obj = LiveSchurChol4KV(lru_capacity=self.lru_capacity)
        obj.n_compressed = self.n_compressed
        obj._uses_idx = self._uses_idx
        obj._k_store = self._k_store.shallow_clone()
        obj._v_store = self._v_store.shallow_clone()
        return obj

    def export_state(self) -> tuple[dict[str, mx.array], dict]:
        kt, km = self._k_store.export_state("k.")
        vt, vm = self._v_store.export_state("v.")
        tensors = {**kt, **vt}
        meta = {
            "cls": "LiveSchurChol4KV",
            "n_compressed": self.n_compressed,
            "lru_capacity": self.lru_capacity,
            "_uses_idx": self._uses_idx,
            "k": km,
            "v": vm,
        }
        return tensors, meta

    @classmethod
    def from_state(cls, tensors: dict[str, mx.array], meta: dict) -> LiveSchurChol4KV:
        obj = cls(lru_capacity=int(meta.get("lru_capacity", 3072)))
        obj.n_compressed = int(meta["n_compressed"])
        obj._uses_idx = bool(meta["_uses_idx"])
        obj._k_store = _LiveChol4Tensor.from_state(tensors, meta["k"], "k.")
        obj._v_store = _LiveChol4Tensor.from_state(tensors, meta["v"], "v.")
        return obj

    def raw_nbytes(self) -> int:
        return self.n_compressed * 516  # 256 K + 256 V + 4 E8M0 scales

    def _decode_misses(
        self,
        miss_ids_mx: mx.array,
        indexer: LiveSplitPlaneIndexer | None,
        ik_raw: tuple[mx.array, mx.array] | None,
        *,
        n_valid: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        ik_f32: mx.array | None = None
        if self._uses_idx:
            if indexer is not None:
                ik_c, ik_s = indexer.decode_selected_fp8(miss_ids_mx)
            else:
                assert ik_raw is not None
                ik_c = ik_raw[0][miss_ids_mx]
                ik_s = ik_raw[1][miss_ids_mx]
                if ik_s.ndim == 1:
                    ik_s = ik_s[:, None]
            ik_f32 = fp8_e8m0_to_f32_mx(ik_c, ik_s)
        k_u8, k_sc, k_f32 = self._k_store.gather_decode(
            miss_ids_mx, ik_f32, want_f32=True, n_valid=n_valid
        )
        assert k_f32 is not None
        v_feat = k_f32 if ik_f32 is None else mx.concatenate([k_f32, ik_f32], axis=1)
        v_u8, v_sc, _ = self._v_store.gather_decode(
            miss_ids_mx, v_feat, want_f32=False, n_valid=n_valid
        )
        return mx.concatenate([k_u8, v_u8], axis=1), mx.concatenate([k_sc, v_sc], axis=1)

    def init_gpu_lru_cache(self, cache: dict, pref: str) -> None:
        """Allocate zero-sync 8-way 4096-slot (+512 ovf +64 dummy) Unified FP8-LRU in `state.cache`."""
        if (pref + "gpu_lru_tags") not in cache:
            cache[pref + "gpu_lru_tags"] = mx.full((4096,), 0xFFFFFFFF, mx.uint32)
            cache[pref + "gpu_lru_stamps"] = mx.zeros((4096,), mx.uint16)
            cache[pref + "gpu_lru_step"] = mx.array([1], mx.uint32)
            cache[pref + "gpu_lru_k"] = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 256), mx.uint8)
            cache[pref + "gpu_lru_ks"] = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 2), mx.uint8)
            cache[pref + "gpu_lru_v"] = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 256), mx.uint8)
            cache[pref + "gpu_lru_vs"] = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 2), mx.uint8)
            mx.eval(
                cache[pref + "gpu_lru_tags"],
                cache[pref + "gpu_lru_stamps"],
                cache[pref + "gpu_lru_step"],
                cache[pref + "gpu_lru_k"],
                cache[pref + "gpu_lru_ks"],
                cache[pref + "gpu_lru_v"],
                cache[pref + "gpu_lru_vs"],
            )

    def sparse_mqa_zerosync(
        self,
        q: mx.array,
        tail_k: tuple[mx.array, mx.array],
        tail_v: tuple[mx.array, mx.array],
        selected: mx.array,
        cache: dict,
        pref: str,
        *,
        limit_mx: mx.array,
        ik_raw: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """100% zero-sync compiled Unified FP8-LRU sparse MQA (`0.00e+00` bit-exact K/V decode!)."""
        b, t, h, d = q.shape
        assert b == 1 and h == 16 and d == 256
        k_sel = int(selected.shape[-1])
        cap_m = k_sel
        meta = mx.concatenate(
            [
                mx.array([0, self.n_compressed], mx.uint32),
                limit_mx.reshape(1).astype(mx.uint32),
            ],
            axis=0,
        )
        tags_cur = cache.pop(pref + "gpu_lru_tags")
        stamps_cur = cache.pop(pref + "gpu_lru_stamps")
        step_cur = cache.pop(pref + "gpu_lru_step")
        lk_in = cache.pop(pref + "gpu_lru_k")
        lks_in = cache.pop(pref + "gpu_lru_ks")
        lv_in = cache.pop(pref + "gpu_lru_v")
        lvs_in = cache.pop(pref + "gpu_lru_vs")

        dummy_slots = mx.array(_GPU_LRU_DUMMY_BASE, mx.uint32) + (
            mx.arange(cap_m, dtype=mx.uint32) & mx.array(63, mx.uint32)
        )
        cap_range = mx.arange(cap_m, dtype=mx.uint32)
        s_splits = 4
        dummy_s = mx.zeros((1, 256), mx.uint8)
        dummy_ss = mx.zeros((1, 2), mx.uint8)
        out_parts: list[mx.array] = []
        sel_u32 = selected[0].astype(mx.uint32)
        q0 = q[0]

        for ti in range(t):
            out_slots, m_ids, m_slots, m_cnt, tags_cur, stamps_cur, _, _, _ = _gpu_kv_probe_dedupe_kernel()(
                inputs=[sel_u32[ti], tags_cur, stamps_cur, step_cur, meta],
                template=[("N_SEL", k_sel), ("MAX_MISS", cap_m)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (1, k_sel), (cap_m,), (cap_m,), (1,),
                    (4096,), (4096,), (1,),
                    (k_sel,), (k_sel,),
                ],
                output_dtypes=[
                    mx.uint32, mx.uint32, mx.uint32, mx.uint32,
                    mx.uint32, mx.uint16, mx.uint32,
                    mx.uint32, mx.uint32,
                ],
                init_value=0,
            )
            kv_dec, sc_dec = self._decode_misses(m_ids, None, ik_raw, n_valid=m_cnt)
            sd = mx.where(cap_range < m_cnt, m_slots, dummy_slots)
            lk_in[sd] = kv_dec[:, :256]
            lks_in[sd] = sc_dec[:, :2]
            lv_in[sd] = kv_dec[:, 256:]
            lvs_in[sd] = sc_dec[:, 2:]

            p_out, p_st = _unified_fp8_mqa_kernel()(
                inputs=[
                    q0[ti : ti + 1], out_slots,
                    lk_in, lks_in, lv_in, lvs_in,
                    dummy_s, dummy_ss, dummy_s, dummy_ss,
                    tail_k[0][0], tail_k[1][0], tail_v[0][0], tail_v[1][0],
                ],
                template=[("S", s_splits), ("K_SEL", k_sel)],
                grid=(16 * 32, s_splits, 1),
                threadgroup=(16 * 32, 1, 1),
                output_shapes=[(1, s_splits, 16, 256), (1, s_splits, 16, 2)],
                output_dtypes=[mx.float32, mx.float32],
            )
            pk = p_st[..., 0]
            ms = p_st[..., 1]
            mx_pk = mx.max(pk, axis=1, keepdims=True)
            w = mx.where(ms > 0.0, mx.exp(pk - mx_pk), 0.0)
            inv_d = 1.0 / mx.maximum(mx.sum(w * ms, axis=1), 1e-30)
            out_parts.append((mx.sum(w[..., None] * p_out, axis=1) * inv_d[..., None]).astype(q.dtype))

            wrap = step_cur >= mx.array(65530, mx.uint32)
            step_cur = mx.where(wrap, mx.array([1], mx.uint32), step_cur + mx.array([1], mx.uint32))
            stamps_cur = mx.where(wrap, mx.zeros_like(stamps_cur), stamps_cur)

        out = out_parts[0] if t == 1 else mx.concatenate(out_parts, axis=0)
        cache[pref + "gpu_lru_tags"] = tags_cur
        cache[pref + "gpu_lru_stamps"] = stamps_cur
        cache[pref + "gpu_lru_step"] = step_cur
        cache[pref + "gpu_lru_k"] = lk_in
        cache[pref + "gpu_lru_ks"] = lks_in
        cache[pref + "gpu_lru_v"] = lv_in
        cache[pref + "gpu_lru_vs"] = lvs_in
        return out[None]

    def gather_decode(
        self,
        ids: mx.array,
        indexer: LiveSplitPlaneIndexer | None = None,
        ik_raw: tuple[mx.array, mx.array] | None = None,
        *,
        bypass_lru: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Bit-exact (`0.00e+00`) GPU gather-decode of `ids` -> `(k_u8, k_sc, v_u8, v_sc)`."""
        ids_np = np.asarray(ids, dtype=np.uint32).reshape(-1)
        s = int(ids_np.size)
        if s == 0:
            return (
                mx.zeros((0, 256), mx.uint8),
                mx.zeros((0, 2), mx.uint8),
                mx.zeros((0, 256), mx.uint8),
                mx.zeros((0, 2), mx.uint8),
            )
        if self.lru_capacity == 0 or bypass_lru:
            kv, sc = self._decode_misses(mx.array(ids_np, mx.uint32), indexer, ik_raw)
            return kv[:, :256], sc[:, :2], kv[:, 256:], sc[:, 2:]

        if self._lru_kv is None:
            self._lru_kv = mx.zeros((self.lru_capacity, 512), mx.uint8)
            self._lru_sc = mx.zeros((self.lru_capacity, 4), mx.uint8)
            mx.eval(self._lru_kv, self._lru_sc)

        hit_pos: list[int] = []
        hit_slots: list[int] = []
        miss_pos: list[int] = []
        miss_ids: list[int] = []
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

        h_kv: mx.array | None = None
        h_sc: mx.array | None = None
        if hit_pos:
            assert self._lru_kv is not None and self._lru_sc is not None
            hs_mx = mx.array(hit_slots, mx.uint32)
            h_kv = self._lru_kv[hs_mx]
            h_sc = self._lru_sc[hs_mx]

        m_kv: mx.array | None = None
        m_sc: mx.array | None = None
        if miss_ids:
            m_kv, m_sc = self._decode_misses(mx.array(miss_ids, mx.uint32), indexer, ik_raw)
            assert self._lru_kv is not None and self._lru_sc is not None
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
                self._lru_kv[dst_mx] = m_kv[src_mx]
                self._lru_sc[dst_mx] = m_sc[src_mx]

        if not hit_pos:
            assert m_kv is not None and m_sc is not None
            return m_kv[:, :256], m_sc[:, :2], m_kv[:, 256:], m_sc[:, 2:]
        if not miss_pos:
            assert h_kv is not None and h_sc is not None
            return h_kv[:, :256], h_sc[:, :2], h_kv[:, 256:], h_sc[:, 2:]

        assert h_kv is not None and h_sc is not None and m_kv is not None and m_sc is not None
        comb_kv = mx.concatenate([h_kv, m_kv], axis=0)
        comb_sc = mx.concatenate([h_sc, m_sc], axis=0)
        perm = np.empty(s, dtype=np.uint32)
        perm[np.asarray(hit_pos, dtype=np.intp)] = np.arange(len(hit_pos), dtype=np.uint32)
        perm[np.asarray(miss_pos, dtype=np.intp)] = np.arange(len(hit_pos), s, dtype=np.uint32)
        p_mx = mx.array(perm, mx.uint32)
        fin_kv = comb_kv[p_mx]
        fin_sc = comb_sc[p_mx]
        return fin_kv[:, :256], fin_sc[:, :2], fin_kv[:, 256:], fin_sc[:, 2:]


# ---------------------------------------------------------------------------
# Sprint 8c: Zero-Quality-Loss `LiveSympQE8KV` (SympQ-E8 + Sink-32 + Transform Fusion)
# ---------------------------------------------------------------------------

# Worst-case 128 coords/lane * (9-bit tANS + 12-bit escape) = 2688 bits = 168 uint16 words < 176.
_E8_LANE_MAX_W = 176
_SINK_TOKENS = 32


def _nearest_e8_np(x_8d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Conway-Sloane nearest `E_8` quantiser on `(..., 8)` FP32 -> `(u_int, coset_h, p_hat)`."""
    # Candidate 0: D_8 (integer coords with even sum).
    p0 = np.rint(x_8d)
    d0 = x_8d - p0
    par0 = (np.sum(p0.astype(np.int32), axis=-1) & 1) != 0
    if np.any(par0):
        idx0 = np.argmax(np.abs(d0[par0]), axis=-1)
        rows = np.nonzero(par0)
        sign0 = np.where(d0[(*rows, idx0)] >= 0.0, 1.0, -1.0)
        p0[(*rows, idx0)] += sign0
    err0 = np.sum((x_8d - p0) ** 2, axis=-1)

    # Candidate 1: D_8 + 0.5 (half-integer coords with even sum of floor integers).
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
    # Keep even-sum parity invariant after clamping (only matters for >300-sigma synthetic tests).
    odd_after = (np.sum(u, axis=-1) & 1) != 0
    if np.any(odd_after):
        u[..., 7] = np.where(odd_after, u[..., 7] - np.where(u[..., 7] > 0, 1, -1), u[..., 7])
    p_hat = u.astype(np.float32) + 0.5 * h[..., None].astype(np.float32)
    u_enc = u.copy()
    u_enc[..., 7] = (u_enc[..., 7] - (u_enc[..., 7] & 1)) // 2
    return u_enc, h, p_hat


@lru_cache(None)
def _ec_e8_encode_kernel():
    """Pure-GPU Conway-Sloane `E_8` quantiser + 4-lane 8-bucket 9-bit tANS encoder (`1.00x` read amp)."""
    return mx.fast.metal_kernel(
        name="nano_kv_ec_e8_encode",
        input_names=["y_f32", "inv_deltas", "enc_next", "enc_meta"],
        output_names=["init_u", "lane_lens", "staged_u16", "coset_h_u16"],
        compile_options={"math_mode": "fast"},
        source=f"""
        // 128 threads/TG -> 32 tokens/TG, 4 lanes/token!
        // Lane 0: K blocks 0..15, Lane 1: K blocks 16..31, Lane 2: V blocks 0..15, Lane 3: V blocks 16..31.
        // Each lane handles 16 contiguous E_8 blocks (128 dims), emitting 16 coset bits (1 uint16).
        constexpr uint M_LUT = 512u;
        constexpr uint N_BKT = 8u;
        constexpr uint MAX_W = {_E8_LANE_MAX_W}u;
        uint tid = thread_position_in_threadgroup.x;
        uint tok_id = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint lane4 = tid & 3u;
        uint n_tok = uint(y_f32_shape[0]);

        threadgroup ushort tg_next[N_BKT * M_LUT];  // 8 KB
        threadgroup ushort4 tg_meta[N_BKT * 32u];   // 2 KB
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
            // Exact even-sum parity compression on coordinate 7: u[7] = 2*q7 + parity(u[0..6])!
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
def _ec_e8_gather_decode_kernel():
    """Random-access 1-token 4-lane 8-bucket 9-bit GPU tANS + exact `E_8` parity gather-decoder."""
    return mx.fast.metal_kernel(
        name="nano_kv_ec_e8_gather_dec",
        input_names=[
            "ids", "dec_lut", "blk_base_offs", "tok_rel_offs", "init_u4",
            "lens_u8x4", "packed_u16", "coset_h_u16", "deltas_f32",
        ],
        output_names=["out_y_bf16"],
        compile_options={"math_mode": "fast"},
        source="""
        // 128 threads/TG -> 32 tokens/TG, 4 lanes/token (16 contiguous E_8 blocks per lane!).
        constexpr uint M_LUT = 512u;
        uint tid = thread_position_in_threadgroup.x;
        uint slot = threadgroup_position_in_grid.x * 32u + (tid >> 2u);
        uint lane4 = tid & 3u;
        uint n_sel = uint(ids_shape[0]);

        threadgroup uint tg_lut[8u * M_LUT]; // 16 KB SRAM!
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
                    v = (v * 2) + parity; // Exact E_8 D_8 even-sum parity restoration!
                }
                out_y_bf16[out_base + b_loc * 8u + c] = bfloat((float(v) + half_shift) * delta);
            }
        }
        """,
    )


class LiveSympQE8KV:
    """Zero-quality-loss 1-token random-access `SympQ-E8` KV store with Sink-32 + Transform Fusion.

    Achieves `2.16x-2.70x` real packed KV compression (`~1.82x-2.10x` total pure RAM incl.
    `LiveSplitPlaneIndexer`) while preserving `100%` greedy parity on real 95B Mistral 5 Nano:
      - Keeps `pos < 32` (`Sink-32`) in exact uncompressed FP8 (`16.5 KB/layer`).
      - Compresses `pos >= 32` via cross-tensor predictive lifting (`I -> K_res`, `(K_hat, I) -> V_res`),
        Symplectic-Dual Mahalanobis-KLT (`M = Sigma_Q^{1/2}`), and pure-GPU 4-lane `EC-E8` tANS9.
      - Executes Algebraic Transform Fusion (`O(16 d^2)` vs `O(2048 d^2)`) directly in attention
        (`sparse_mqa_fused`), eliminating 100% of 2048-key dense reconstruction GEMMs.
    """

    def __init__(
        self,
        *,
        sk: float = 0.18,
        sv: float = 0.26,
        lru_capacity: int = 3072,
        sink_tokens: int = _SINK_TOKENS,
    ) -> None:
        self.sk = float(sk)
        self.sv = float(sv)
        self.lru_capacity = int(max(0, lru_capacity))
        self.sink_tokens = int(max(0, sink_tokens))
        self.n_compressed = 0
        self._calibrated = False
        self._uses_idx = False
        self._has_wk = False
        self._has_wv = False

        # Sink-32 exact uncompressed FP8 store (pos < sink_tokens).
        self._sink_k_fp8: mx.array | None = None
        self._sink_k_sc: mx.array | None = None
        self._sink_v_fp8: mx.array | None = None
        self._sink_v_sc: mx.array | None = None

        # Calibration transforms & pre-folded Transform-Fusion matrices (BF16 / FP32).
        self._mu_k: mx.array | None = None          # (1, 256) f32
        self._w_k: mx.array | None = None           # (128, 256) bf16
        self._t_k_fwd: mx.array | None = None       # (256, 256) f32
        self._t_k_inv: mx.array | None = None       # (256, 256) bf16
        self._mu_v: mx.array | None = None          # (1, 256) f32
        self._w_vk: mx.array | None = None          # (256, 256) bf16
        self._w_vi: mx.array | None = None          # (128, 256) bf16
        self._t_v_fwd: mx.array | None = None       # (256, 256) f32
        self._t_v_inv: mx.array | None = None       # (256, 256) bf16
        # Pre-folded fused matrices for O(16 d^2) attention!
        self._mu_v_tilde: mx.array | None = None    # (1, 256) f32
        self._w_vi_tilde: mx.array | None = None    # (128, 256) bf16
        self._w_vyk_tilde: mx.array | None = None   # (256, 256) bf16
        self._deltas: mx.array | None = None        # (2,) f32 [dk, dv]
        self._inv_deltas: mx.array | None = None    # (2,) f32 [1/dk, 1/dv]
        self._dec_lut: mx.array | None = None
        self._enc_next: mx.array | None = None
        self._enc_meta: mx.array | None = None

        # Flat contiguous compressed E8 payload covering logical tokens [sink_tokens .. n_compressed).
        self._n_e8 = 0
        self._blk_base_offs: mx.array | None = None
        self._tok_rel_offs: mx.array | None = None
        self._init_u4: mx.array | None = None       # (N_e8, 4) uint16
        self._lens_u8x4: mx.array | None = None     # (N_e8, 4) uint8
        self._coset_h_u16: mx.array | None = None   # (N_e8, 4) uint16
        self._packed_u16: mx.array | None = None    # (W,) uint16

        # Hot-token GPU LRU slab storing decoded latents (Y_K[256], Y_V[256], I[128]) in BF16!
        self._lru_map: OrderedDict[int, int] = OrderedDict()
        self._lru_y: mx.array | None = None         # (lru_capacity, 512) bf16
        self._lru_i: mx.array | None = None         # (lru_capacity, 128) bf16
        self._free_slots: list[int] = list(range(self.lru_capacity - 1, -1, -1))
        self.lru_hits = 0
        self.lru_misses = 0

    def _calibrate(
        self,
        k_f32: mx.array,
        v_f32: mx.array,
        ik_f32: mx.array | None,
        q_cov: np.ndarray | None = None,
    ) -> None:
        n = int(k_f32.shape[0])
        cal_idx = _calib_indices(n, _CALIB_TOKENS)
        cal_mx = mx.array(cal_idx, mx.int32)
        k_cal_mx = k_f32[cal_mx]
        v_cal_mx = v_f32[cal_mx]
        if ik_f32 is not None:
            i_cal_mx = ik_f32[cal_mx]
            mx.eval(k_cal_mx, v_cal_mx, i_cal_mx)
            i_cal = np.asarray(i_cal_mx, dtype=np.float32)
        else:
            mx.eval(k_cal_mx, v_cal_mx)
            i_cal = None
        k_cal = np.asarray(k_cal_mx, dtype=np.float32)
        v_cal = np.asarray(v_cal_mx, dtype=np.float32)
        n_cal = k_cal.shape[0]

        # 1. Cross-tensor predictive lifting I -> K (skip if OOF R^2 < 0.15).
        if i_cal is not None:
            wk_full, k_oof = _fit_ridge_oof_2fold(i_cal, k_cal, ridge_rel=0.02)
            r2_k = 1.0 - float(np.var(k_cal - k_oof)) / (float(np.var(k_cal)) + 1e-8)
            if r2_k >= 0.15:
                self._has_wk = True
                w_k_np = wk_full[:-1].astype(np.float32)
                mu_k_np = wk_full[-1:].astype(np.float32)
                k_res = k_cal - (i_cal @ w_k_np + mu_k_np)
            else:
                self._has_wk = False
                w_k_np = np.zeros((128, 256), dtype=np.float32)
                mu_k_np = k_cal.mean(axis=0, keepdims=True).astype(np.float32)
                k_res = k_cal - mu_k_np
        else:
            self._has_wk = False
            w_k_np = np.zeros((128, 256), dtype=np.float32)
            mu_k_np = k_cal.mean(axis=0, keepdims=True).astype(np.float32)
            k_res = k_cal - mu_k_np

        # 2. Symplectic-Dual Mahalanobis-KLT on K_res (M = Sigma_Q^{1/2} if q_cov provided, else I).
        rk64 = k_res.astype(np.float64)
        s_k = (rk64.T @ rk64) / max(1, n_cal) + 1e-7 * np.eye(256)
        if q_cov is not None:
            sq = np.asarray(q_cov, dtype=np.float64)
            sq = 0.5 * (sq + sq.T)
            tr_q = float(np.trace(sq)) / 256.0
            if tr_q > 1e-10:
                sq = 0.80 * (sq / tr_q) + 0.20 * np.eye(256)
                wq, vq = np.linalg.eigh(sq)
                wq = np.maximum(wq, 1e-6)
                m_mat = (vq * np.sqrt(wq)[None, :]) @ vq.T
                m_inv = (vq * (1.0 / np.sqrt(wq))[None, :]) @ vq.T
            else:
                m_mat = m_inv = np.eye(256)
        else:
            m_mat = m_inv = np.eye(256)

        lam_k, u_k = np.linalg.eigh(m_mat @ s_k @ m_mat.T)
        u_k = u_k[:, np.argsort(lam_k)[::-1]]
        t_k_fwd = (m_mat.T @ u_k).astype(np.float32)
        t_k_inv = (u_k.T @ m_inv).astype(np.float32)

        # Match Track 4 verified physical step definition: sk * RMS(K_raw), sv * RMS(V_raw)!
        rms_k = float(np.sqrt(np.mean((k_cal - k_cal.mean(axis=0, keepdims=True)) ** 2) + 1e-12))
        dk = max(1e-5, self.sk * rms_k)
        yk_cal = k_res @ t_k_fwd
        uk_enc, _, pk_hat = _nearest_e8_np((yk_cal / dk).reshape(-1, 32, 8))
        yk_hat = pk_hat.reshape(-1, 256) * dk
        k_hat_cal = mu_k_np + (i_cal @ w_k_np if self._has_wk and i_cal is not None else 0.0) + yk_hat @ t_k_inv

        # 3. Cross-tensor predictive lifting (K_hat, I) -> V (skip low-R^2 layers like L64.V!).
        v_feat_cal = k_hat_cal if i_cal is None else np.concatenate([k_hat_cal, i_cal], axis=1)
        wv_full, v_oof = _fit_ridge_oof_2fold(v_feat_cal, v_cal, ridge_rel=0.04)
        r2_v = 1.0 - float(np.var(v_cal - v_oof)) / (float(np.var(v_cal)) + 1e-8)
        if r2_v >= 0.22:
            self._has_wv = True
            w_vk_np = wv_full[:256].astype(np.float32)
            w_vi_np = wv_full[256:384].astype(np.float32) if i_cal is not None else np.zeros((128, 256), dtype=np.float32)
            mu_v_np = wv_full[-1:].astype(np.float32)
            v_res = v_cal - (k_hat_cal @ w_vk_np + (i_cal @ w_vi_np if i_cal is not None else 0.0) + mu_v_np)
        else:
            self._has_wv = False
            w_vk_np = np.zeros((256, 256), dtype=np.float32)
            w_vi_np = np.zeros((128, 256), dtype=np.float32)
            mu_v_np = v_cal.mean(axis=0, keepdims=True).astype(np.float32)
            v_res = v_cal - mu_v_np

        # 4. KLT + EC-E8 calibration on V_res.
        rv64 = v_res.astype(np.float64)
        s_v = (rv64.T @ rv64) / max(1, n_cal) + 1e-7 * np.eye(256)
        lam_v, u_v = np.linalg.eigh(s_v)
        u_v = u_v[:, np.argsort(lam_v)[::-1]]
        t_v_fwd = u_v.astype(np.float32)
        t_v_inv = u_v.T.astype(np.float32)

        rms_v = float(np.sqrt(np.mean((v_cal - v_cal.mean(axis=0, keepdims=True)) ** 2) + 1e-12))
        dv = max(1e-5, self.sv * rms_v)
        yv_cal = v_res @ t_v_fwd
        uv_enc, _, _ = _nearest_e8_np((yv_cal / dv).reshape(-1, 32, 8))

        # 5. Build 8-bucket 9-bit tANS tables (4 variance buckets for K + 4 for V).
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

        # Pre-fold algebraic Transform-Fusion matrices once at calibration!
        # V = (mu_V + mu_K @ W_VK) + I @ (W_VI + W_K @ W_VK) + Y_K @ (T_K_inv @ W_VK) + Y_V @ T_V_inv
        mu_v_tilde_np = mu_v_np + (mu_k_np @ w_vk_np if self._has_wv else 0.0)
        w_vi_tilde_np = (w_vi_np + (w_k_np @ w_vk_np if self._has_wk else 0.0)) if self._has_wv else np.zeros((128, 256), dtype=np.float32)
        w_vyk_tilde_np = (t_k_inv @ w_vk_np) if self._has_wv else np.zeros((256, 256), dtype=np.float32)

        self._mu_k = mx.array(mu_k_np, mx.float32)
        self._w_k = mx.array(w_k_np, mx.bfloat16)
        self._t_k_fwd = mx.array(t_k_fwd, mx.bfloat16)
        self._t_k_inv = mx.array(t_k_inv, mx.bfloat16)
        self._mu_v = mx.array(mu_v_np, mx.float32)
        self._w_vk = mx.array(w_vk_np, mx.bfloat16)
        self._w_vi = mx.array(w_vi_np, mx.bfloat16)
        self._t_v_fwd = mx.array(t_v_fwd, mx.bfloat16)
        self._t_v_inv = mx.array(t_v_inv, mx.bfloat16)
        self._mu_v_tilde = mx.array(mu_v_tilde_np, mx.float32)
        self._w_vi_tilde = mx.array(w_vi_tilde_np, mx.bfloat16)
        self._w_vyk_tilde = mx.array(w_vyk_tilde_np, mx.bfloat16)
        self._deltas = mx.array([dk, dv], mx.float32)
        self._inv_deltas = mx.array([1.0 / dk, 1.0 / dv], mx.float32)
        self._dec_lut = mx.array(np.concatenate(dec_luts).astype(np.uint32), mx.uint32)
        self._enc_next = mx.array(np.concatenate(enc_nexts).astype(np.uint16), mx.uint16)
        self._enc_meta = mx.array(np.concatenate(enc_metas, axis=0).astype(np.uint16).ravel(), mx.uint16)
        mx.eval(
            self._mu_k, self._w_k, self._t_k_fwd, self._t_k_inv,
            self._mu_v, self._w_vk, self._w_vi, self._t_v_fwd, self._t_v_inv,
            self._mu_v_tilde, self._w_vi_tilde, self._w_vyk_tilde,
            self._deltas, self._inv_deltas, self._dec_lut, self._enc_next, self._enc_meta,
        )
        self._calibrated = True

    def append_block(
        self,
        k_codes: mx.array,
        k_scales: mx.array,
        v_codes: mx.array,
        v_scales: mx.array,
        ik_codes: mx.array | None = None,
        ik_scales: mx.array | None = None,
        *,
        q_cov: np.ndarray | None = None,
    ) -> None:
        """Compress and append `(M, 256)` K+V tokens (`M >= 32, M % 32 == 0`) on GPU."""
        m = int(k_codes.shape[0])
        if m <= 0:
            return
        if m % 32 != 0:
            raise ValueError(f"LiveSympQE8KV block size must be multiple of 32, got {m}")

        # Keep first `sink_tokens` (pos 0..31) in exact uncompressed FP8!
        start_e8 = 0
        if self.n_compressed == 0:
            self._uses_idx = ik_codes is not None and ik_scales is not None
            if self.sink_tokens > 0:
                s_take = min(m, self.sink_tokens)
                self._sink_k_fp8 = mx.contiguous(k_codes[:s_take])
                self._sink_k_sc = mx.contiguous(k_scales[:s_take])
                self._sink_v_fp8 = mx.contiguous(v_codes[:s_take])
                self._sink_v_sc = mx.contiguous(v_scales[:s_take])
                mx.eval(self._sink_k_fp8, self._sink_k_sc, self._sink_v_fp8, self._sink_v_sc)
                start_e8 = s_take

        k_slice = k_codes[start_e8:]
        ks_slice = k_scales[start_e8:]
        v_slice = v_codes[start_e8:]
        vs_slice = v_scales[start_e8:]
        m_e8 = int(k_slice.shape[0])
        if m_e8 == 0:
            self.n_compressed += m
            return

        ik_f32: mx.array | None = None
        if self._uses_idx:
            assert ik_codes is not None and ik_scales is not None
            ik_sc_2d = ik_scales[start_e8:]
            if ik_sc_2d.ndim == 1:
                ik_sc_2d = ik_sc_2d[:, None]
            ik_f32 = fp8_e8m0_to_f32_mx(ik_codes[start_e8:], ik_sc_2d)
        k_f32 = fp8_e8m0_to_f32_mx(k_slice, ks_slice)
        v_f32 = fp8_e8m0_to_f32_mx(v_slice, vs_slice)

        if not self._calibrated:
            self._calibrate(k_f32, v_f32, ik_f32, q_cov=q_cov)
        assert (
            self._mu_k is not None
            and self._w_k is not None
            and self._t_k_fwd is not None
            and self._t_k_inv is not None
            and self._mu_v is not None
            and self._w_vk is not None
            and self._w_vi is not None
            and self._t_v_fwd is not None
            and self._inv_deltas is not None
            and self._enc_next is not None
            and self._enc_meta is not None
        )

        # Compute latent Y_K on GPU, then encode K & V latents together in ONE Metal kernel!
        if self._has_wk and ik_f32 is not None:
            k_ext = (ik_f32.astype(mx.bfloat16) @ self._w_k).astype(mx.float32) + self._mu_k
        else:
            k_ext = self._mu_k
        y_k = ((k_f32 - k_ext).astype(mx.bfloat16) @ self._t_k_fwd).astype(mx.float32)

        if self._has_wv:
            v_ext = (k_f32.astype(mx.bfloat16) @ self._w_vk).astype(mx.float32) + self._mu_v
            if ik_f32 is not None:
                v_ext = v_ext + (ik_f32.astype(mx.bfloat16) @ self._w_vi).astype(mx.float32)
        else:
            v_ext = self._mu_v
        y_v = ((v_f32 - v_ext).astype(mx.bfloat16) @ self._t_v_fwd).astype(mx.float32)
        y_kv = mx.contiguous(mx.concatenate([y_k, y_v], axis=1))

        init_u, lane_lens, staged_u16, coset_h = _ec_e8_encode_kernel()(
            inputs=[y_kv, self._inv_deltas, self._enc_next, self._enc_meta],
            grid=(((m_e8 + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_e8, 4), (m_e8, 4), (m_e8, 4, _E8_LANE_MAX_W), (m_e8, 4)],
            output_dtypes=[mx.uint16, mx.uint8, mx.uint16, mx.uint16],
        )
        packed_u16, lane_offs = _compact_staged_u16(staged_u16, lane_lens, _E8_LANE_MAX_W)
        tok_offs = lane_offs.reshape(m_e8, 4)[:, 0]
        blk_idx = mx.arange(0, m_e8, 32, dtype=mx.uint32)
        blk_base = tok_offs[blk_idx]
        tok_blk = mx.arange(m_e8, dtype=mx.uint32) >> mx.array(5, mx.uint32)
        tok_rel = (tok_offs - blk_base[tok_blk]).astype(mx.uint16)

        if self._packed_u16 is None:
            self._blk_base_offs = blk_base
            self._tok_rel_offs = tok_rel
            self._init_u4 = init_u
            self._lens_u8x4 = lane_lens
            self._coset_h_u16 = coset_h
            self._packed_u16 = packed_u16
        else:
            assert (
                self._blk_base_offs is not None
                and self._tok_rel_offs is not None
                and self._init_u4 is not None
                and self._lens_u8x4 is not None
                and self._coset_h_u16 is not None
            )
            w_shift = mx.array(int(self._packed_u16.shape[0]), mx.uint32)
            self._blk_base_offs = mx.concatenate([self._blk_base_offs, blk_base + w_shift], axis=0)
            self._tok_rel_offs = mx.concatenate([self._tok_rel_offs, tok_rel], axis=0)
            self._init_u4 = mx.concatenate([self._init_u4, init_u], axis=0)
            self._lens_u8x4 = mx.concatenate([self._lens_u8x4, lane_lens], axis=0)
            self._coset_h_u16 = mx.concatenate([self._coset_h_u16, coset_h], axis=0)
            self._packed_u16 = mx.concatenate([self._packed_u16, packed_u16], axis=0)

        mx.eval(
            self._blk_base_offs,
            self._tok_rel_offs,
            self._init_u4,
            self._lens_u8x4,
            self._coset_h_u16,
            self._packed_u16,
        )
        self._n_e8 += m_e8
        self.n_compressed += m

    def compressed_nbytes(self) -> int:
        total = 0
        for arr in (
            self._sink_k_fp8, self._sink_k_sc, self._sink_v_fp8, self._sink_v_sc,
            self._mu_k, self._w_k, self._t_k_fwd, self._t_k_inv,
            self._mu_v, self._w_vk, self._w_vi, self._t_v_fwd, self._t_v_inv,
            self._mu_v_tilde, self._w_vi_tilde, self._w_vyk_tilde,
            self._deltas, self._inv_deltas, self._dec_lut, self._enc_next, self._enc_meta,
            self._blk_base_offs, self._tok_rel_offs, self._init_u4,
            self._lens_u8x4, self._coset_h_u16, self._packed_u16,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    _EXPORT_ATTRS = (
        "_sink_k_fp8",
        "_sink_k_sc",
        "_sink_v_fp8",
        "_sink_v_sc",
        "_mu_k",
        "_w_k",
        "_t_k_fwd",
        "_t_k_inv",
        "_mu_v",
        "_w_vk",
        "_w_vi",
        "_t_v_fwd",
        "_t_v_inv",
        "_mu_v_tilde",
        "_w_vi_tilde",
        "_w_vyk_tilde",
        "_deltas",
        "_inv_deltas",
        "_dec_lut",
        "_enc_next",
        "_enc_meta",
        "_blk_base_offs",
        "_tok_rel_offs",
        "_init_u4",
        "_lens_u8x4",
        "_coset_h_u16",
        "_packed_u16",
    )

    def shallow_clone(self) -> LiveSympQE8KV:
        obj = LiveSympQE8KV(
            sk=self.sk,
            sv=self.sv,
            lru_capacity=self.lru_capacity,
            sink_tokens=self.sink_tokens,
        )
        obj.n_compressed = self.n_compressed
        obj._n_e8 = self._n_e8
        obj._calibrated = self._calibrated
        obj._uses_idx = self._uses_idx
        obj._has_wk = self._has_wk
        obj._has_wv = self._has_wv
        for attr in self._EXPORT_ATTRS:
            setattr(obj, attr, getattr(self, attr))
        return obj

    def export_state(self) -> tuple[dict[str, mx.array], dict]:
        tensors = {
            attr: getattr(self, attr)
            for attr in self._EXPORT_ATTRS
            if getattr(self, attr) is not None
        }
        meta = {
            "cls": "LiveSympQE8KV",
            "sk": self.sk,
            "sv": self.sv,
            "lru_capacity": self.lru_capacity,
            "sink_tokens": self.sink_tokens,
            "n_compressed": self.n_compressed,
            "_n_e8": self._n_e8,
            "_calibrated": self._calibrated,
            "_uses_idx": self._uses_idx,
            "_has_wk": self._has_wk,
            "_has_wv": self._has_wv,
        }
        return tensors, meta

    @classmethod
    def from_state(cls, tensors: dict[str, mx.array], meta: dict) -> LiveSympQE8KV:
        obj = cls(
            sk=float(meta["sk"]),
            sv=float(meta["sv"]),
            lru_capacity=int(meta.get("lru_capacity", 3072)),
            sink_tokens=int(meta.get("sink_tokens", _SINK_TOKENS)),
        )
        obj.n_compressed = int(meta["n_compressed"])
        obj._n_e8 = int(meta["_n_e8"])
        obj._calibrated = bool(meta["_calibrated"])
        obj._uses_idx = bool(meta["_uses_idx"])
        obj._has_wk = bool(meta["_has_wk"])
        obj._has_wv = bool(meta["_has_wv"])
        for attr in cls._EXPORT_ATTRS:
            if attr in tensors:
                setattr(obj, attr, tensors[attr])
        return obj

    def raw_nbytes(self) -> int:
        return self.n_compressed * 516

    def _gather_e8_latents(
        self,
        e8_logical_ids: np.ndarray,
        indexer: LiveSplitPlaneIndexer | None,
        ik_raw: tuple[mx.array, mx.array] | None,
        *,
        bypass_lru: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Gather `(Y_kv[S, 512] bf16, opt I[S, 128] bf16)` for logical IDs in `[sink, n_compressed)`."""
        s = int(e8_logical_ids.size)
        if s == 0:
            return mx.zeros((0, 512), mx.bfloat16), (mx.zeros((0, 128), mx.bfloat16) if self._uses_idx else None)
        assert (
            self._dec_lut is not None
            and self._blk_base_offs is not None
            and self._tok_rel_offs is not None
            and self._init_u4 is not None
            and self._lens_u8x4 is not None
            and self._coset_h_u16 is not None
            and self._packed_u16 is not None
            and self._deltas is not None
        )
        need_i = self._uses_idx and (self._has_wk or self._has_wv)

        def _decode_raw(log_ids_np: np.ndarray) -> tuple[mx.array, mx.array | None]:
            n_m = int(log_ids_np.size)
            loc_ids = mx.array((log_ids_np - self.sink_tokens).astype(np.uint32), mx.uint32)
            y_dec = _ec_e8_gather_decode_kernel()(
                inputs=[
                    loc_ids,
                    self._dec_lut,
                    self._blk_base_offs,
                    self._tok_rel_offs,
                    self._init_u4,
                    self._lens_u8x4,
                    self._packed_u16,
                    self._coset_h_u16,
                    self._deltas,
                ],
                grid=(((n_m + 31) // 32) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(n_m, 512)],
                output_dtypes=[mx.bfloat16],
            )[0]
            i_dec: mx.array | None = None
            if need_i:
                log_mx = mx.array(log_ids_np.astype(np.uint32), mx.uint32)
                if indexer is not None:
                    ic, isc = indexer.decode_selected_fp8(log_mx)
                else:
                    assert ik_raw is not None
                    ic = ik_raw[0][log_mx]
                    isc = ik_raw[1][log_mx]
                    if isc.ndim == 1:
                        isc = isc[:, None]
                i_dec = fp8_e8m0_to_f32_mx(ic, isc).astype(mx.bfloat16)
            return y_dec, i_dec

        if self.lru_capacity == 0 or bypass_lru:
            return _decode_raw(e8_logical_ids)

        if self._lru_y is None:
            self._lru_y = mx.zeros((self.lru_capacity, 512), mx.bfloat16)
            if need_i:
                self._lru_i = mx.zeros((self.lru_capacity, 128), mx.bfloat16)
                mx.eval(self._lru_y, self._lru_i)
            else:
                mx.eval(self._lru_y)

        hit_pos: list[int] = []
        hit_slots: list[int] = []
        miss_pos: list[int] = []
        miss_ids: list[int] = []
        lru = self._lru_map
        for pos_i, tid_raw in enumerate(e8_logical_ids.tolist()):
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

        h_y = h_i = None
        if hit_pos:
            hs_mx = mx.array(hit_slots, mx.uint32)
            h_y = self._lru_y[hs_mx]
            if need_i and self._lru_i is not None:
                h_i = self._lru_i[hs_mx]

        m_y = m_i = None
        if miss_ids:
            m_y, m_i = _decode_raw(np.asarray(miss_ids, dtype=np.uint32))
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
                self._lru_y[dst_mx] = m_y[src_mx]
                if need_i and self._lru_i is not None and m_i is not None:
                    self._lru_i[dst_mx] = m_i[src_mx]

        if not hit_pos:
            assert m_y is not None
            return m_y, m_i
        if not miss_pos:
            assert h_y is not None
            return h_y, h_i

        assert h_y is not None and m_y is not None
        comb_y = mx.concatenate([h_y, m_y], axis=0)
        perm = np.empty(s, dtype=np.uint32)
        perm[np.asarray(hit_pos, dtype=np.intp)] = np.arange(len(hit_pos), dtype=np.uint32)
        perm[np.asarray(miss_pos, dtype=np.intp)] = np.arange(len(hit_pos), s, dtype=np.uint32)
        p_mx = mx.array(perm, mx.uint32)
        out_y = comb_y[p_mx]
        out_i = None
        if need_i and h_i is not None and m_i is not None:
            out_i = mx.concatenate([h_i, m_i], axis=0)[p_mx]
        return out_y, out_i

    def sparse_mqa_fused(
        self,
        q: mx.array,
        tail_k: tuple[mx.array, mx.array],
        tail_v: tuple[mx.array, mx.array],
        selected: mx.array,
        *,
        limit: int | None = None,
        indexer: LiveSplitPlaneIndexer | None = None,
        ik_raw: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """Transform-Fused `O(16 d^2)` sparse MQA over `[Sink-32 | E8-compressed | raw tail]`.

        Handles sentinel `0xFFFFFFFF` slots safely and micro-chunks `T > 16` prefill slabs
        so transient logit scratch stays bounded (`<= 16 MB`) even at 512K-1M context.
        """
        assert (
            self._mu_k is not None
            and self._w_k is not None
            and self._t_k_inv is not None
            and self._t_v_inv is not None
            and self._mu_v_tilde is not None
            and self._w_vi_tilde is not None
            and self._w_vyk_tilde is not None
        )
        b, t, h, d = q.shape
        assert b == 1 and d == 256
        n_comp = self.n_compressed
        n_sink = min(self.sink_tokens, n_comp)
        max_valid = (
            int(limit)
            if limit is not None
            else (n_comp + int(tail_k[0].shape[1]))
        )

        # Prefill fast path (T > 8): reconstruct the slab's unique E8 keys ONCE (~1 ms, ~8 MB)
        # and delegate directly to fused Metal `sparse_mqa` (avoids dense (T, H, U) logit matrices
        # and redundant micro-chunk decodes during 128K-1M multi-window prefill!).
        if t > 8:
            from . import metal_kernels as metal

            sel_np = np.asarray(selected, dtype=np.uint32)
            valid_mask = sel_np < max_valid
            valid_vals = sel_np[valid_mask]
            if valid_vals.size == 0:
                return mx.zeros_like(q)
            uniq, inv_valid = np.unique(valid_vals, return_inverse=True)
            sink_mask = uniq < n_sink
            e8_mask = (uniq >= n_sink) & (uniq < n_comp)
            tail_mask = uniq >= n_comp
            sink_ids = uniq[sink_mask]
            e8_ids = uniq[e8_mask]
            tail_ids = uniq[tail_mask]
            u = int(uniq.size)

            k_u8_parts: list[mx.array] = []
            k_sc_parts: list[mx.array] = []
            v_u8_parts: list[mx.array] = []
            v_sc_parts: list[mx.array] = []
            if sink_ids.size > 0:
                assert (
                    self._sink_k_fp8 is not None
                    and self._sink_k_sc is not None
                    and self._sink_v_fp8 is not None
                    and self._sink_v_sc is not None
                )
                smx = mx.array(sink_ids, mx.uint32)
                k_u8_parts.append(self._sink_k_fp8[smx])
                k_sc_parts.append(self._sink_k_sc[smx])
                v_u8_parts.append(self._sink_v_fp8[smx])
                v_sc_parts.append(self._sink_v_sc[smx])
            if e8_ids.size > 0:
                y_e8, i_e8 = self._gather_e8_latents(
                    e8_ids, indexer, ik_raw, bypass_lru=True
                )
                yk_e8 = y_e8[:, :256]
                yv_e8 = y_e8[:, 256:]
                k_rec = (yk_e8 @ self._t_k_inv).astype(mx.float32) + self._mu_k
                if self._has_wk and i_e8 is not None:
                    k_rec = k_rec + (i_e8 @ self._w_k).astype(mx.float32)
                v_rec = (yv_e8 @ self._t_v_inv).astype(mx.float32) + self._mu_v_tilde
                if self._has_wv:
                    v_rec = v_rec + (yk_e8 @ self._w_vyk_tilde).astype(mx.float32)
                    if i_e8 is not None:
                        v_rec = v_rec + (i_e8 @ self._w_vi_tilde).astype(mx.float32)
                kc_e8, ks_e8 = metal.pack_fp8(k_rec.astype(mx.bfloat16)[None], 128)
                vc_e8, vs_e8 = metal.pack_fp8(v_rec.astype(mx.bfloat16)[None], 128)
                k_u8_parts.append(kc_e8[0])
                k_sc_parts.append(ks_e8[0])
                v_u8_parts.append(vc_e8[0])
                v_sc_parts.append(vs_e8[0])
            if tail_ids.size > 0:
                t_loc = mx.array((tail_ids - n_comp).astype(np.uint32), mx.uint32)
                k_u8_parts.append(tail_k[0][0][t_loc])
                k_sc_parts.append(tail_k[1][0][t_loc])
                v_u8_parts.append(tail_v[0][0][t_loc])
                v_sc_parts.append(tail_v[1][0][t_loc])

            # `uniq` is sorted, so [sink | e8 | tail] matches `inv_valid` order identically!
            k_cat = k_u8_parts[0] if len(k_u8_parts) == 1 else mx.concatenate(k_u8_parts, axis=0)
            ks_cat = k_sc_parts[0] if len(k_sc_parts) == 1 else mx.concatenate(k_sc_parts, axis=0)
            v_cat = v_u8_parts[0] if len(v_u8_parts) == 1 else mx.concatenate(v_u8_parts, axis=0)
            vs_cat = v_sc_parts[0] if len(v_sc_parts) == 1 else mx.concatenate(v_sc_parts, axis=0)
            k_sub = (
                mx.pad(k_cat[None], [(0, 0), (0, t), (0, 0)]),
                mx.pad(ks_cat[None], [(0, 0), (0, t), (0, 0)]),
            )
            v_sub = (
                mx.pad(v_cat[None], [(0, 0), (0, t), (0, 0)]),
                mx.pad(vs_cat[None], [(0, 0), (0, t), (0, 0)]),
            )
            remapped_np = np.full(sel_np.shape, 0xFFFFFFFF, dtype=np.uint32)
            remapped_np[valid_mask] = inv_valid.astype(np.uint32)
            return metal.sparse_mqa(q, k_sub, v_sub, u, mx.array(remapped_np, mx.uint32), None)

        scale = 1.0 / 16.0  # 256 ** -0.5
        sel_np = np.asarray(selected, dtype=np.uint32)  # (1, T, K)
        valid_mask = sel_np < max_valid
        valid_vals = sel_np[valid_mask]
        if valid_vals.size == 0:
            return mx.zeros_like(q)
        uniq, inv_valid = np.unique(valid_vals, return_inverse=True)

        # Partition unique selected IDs into: Sink (< n_sink), Cold E8 ([n_sink, n_comp)), Hot Tail (>= n_comp).
        sink_mask = uniq < n_sink
        e8_mask = (uniq >= n_sink) & (uniq < n_comp)
        tail_mask = uniq >= n_comp
        sink_ids = uniq[sink_mask]
        e8_ids = uniq[e8_mask]
        tail_ids = uniq[tail_mask]
        u_sink = int(sink_ids.size)
        u_e8 = int(e8_ids.size)
        u_tail = int(tail_ids.size)

        exact_k_parts: list[mx.array] = []
        exact_v_parts: list[mx.array] = []
        if u_sink > 0:
            assert (
                self._sink_k_fp8 is not None
                and self._sink_k_sc is not None
                and self._sink_v_fp8 is not None
                and self._sink_v_sc is not None
            )
            s_mx = mx.array(sink_ids, mx.uint32)
            exact_k_parts.append(fp8_e8m0_to_f32_mx(self._sink_k_fp8[s_mx], self._sink_k_sc[s_mx]).astype(mx.bfloat16))
            exact_v_parts.append(fp8_e8m0_to_f32_mx(self._sink_v_fp8[s_mx], self._sink_v_sc[s_mx]).astype(mx.bfloat16))
        if u_tail > 0:
            t_loc = mx.array((tail_ids - n_comp).astype(np.uint32), mx.uint32)
            exact_k_parts.append(fp8_e8m0_to_f32_mx(tail_k[0][0][t_loc], tail_k[1][0][t_loc]).astype(mx.bfloat16))
            exact_v_parts.append(fp8_e8m0_to_f32_mx(tail_v[0][0][t_loc], tail_v[1][0][t_loc]).astype(mx.bfloat16))
        u_exact = u_sink + u_tail
        if u_exact > 0:
            k_ex = exact_k_parts[0] if len(exact_k_parts) == 1 else mx.concatenate(exact_k_parts, axis=0)
            v_ex = exact_v_parts[0] if len(exact_v_parts) == 1 else mx.concatenate(exact_v_parts, axis=0)
        else:
            k_ex = v_ex = None

        y_e8, i_e8 = self._gather_e8_latents(
            e8_ids, indexer, ik_raw, bypass_lru=(t > 8)
        )
        yk_e8 = y_e8[:, :256]
        yv_e8 = y_e8[:, 256:]

        q_t = q[0]  # (T, H, 256) bf16
        q_2d = q_t.reshape(t * h, 256)

        logits_parts: list[mx.array] = []
        if u_e8 > 0:
            q_yk = q_2d @ self._t_k_inv.T
            lg_e8 = (q_yk @ yk_e8.T).astype(mx.float32)
            if self._has_wk and i_e8 is not None:
                q_i = q_2d @ self._w_k.T
                lg_e8 = lg_e8 + (q_i @ i_e8.T).astype(mx.float32)
            q_mu = q_2d.astype(mx.float32) @ self._mu_k.T
            lg_e8 = (lg_e8 + q_mu) * scale
            logits_parts.append(lg_e8.reshape(t, h, u_e8))
        if u_exact > 0 and k_ex is not None:
            lg_ex = (q_2d @ k_ex.T).astype(mx.float32) * scale
            logits_parts.append(lg_ex.reshape(t, h, u_exact))

        logits_all = logits_parts[0] if len(logits_parts) == 1 else mx.concatenate(logits_parts, axis=-1)

        # For T > 1, mask keys not selected by each query ti (including any sentinel slots!).
        if t > 1:
            u_tot = u_e8 + u_exact
            u_to_slot = np.empty(u_tot, dtype=np.int32)
            u_to_slot[e8_mask] = np.arange(u_e8, dtype=np.int32)
            u_to_slot[sink_mask] = np.arange(u_e8, u_e8 + u_sink, dtype=np.int32)
            u_to_slot[tail_mask] = np.arange(u_e8 + u_sink, u_tot, dtype=np.int32)
            slot_grid = np.full(sel_np.shape, -1, dtype=np.int32)
            slot_grid[valid_mask] = u_to_slot[inv_valid]
            mask_np = np.full((t, 1, u_tot), -1e30, dtype=np.float32)
            for ti in range(t):
                row_slots = slot_grid[0, ti]
                row_valid = row_slots[row_slots >= 0]
                if row_valid.size > 0:
                    mask_np[ti, 0, row_valid] = 0.0
            logits_all = logits_all + mx.array(mask_np, mx.float32)

        probs = mx.softmax(logits_all, axis=-1)  # (T, H, u_e8 + u_exact) f32

        out_2d = mx.zeros((t * h, 256), mx.float32)
        if u_e8 > 0:
            p_e8 = probs[:, :, :u_e8].reshape(t * h, u_e8)  # f32
            p_e8_bf = p_e8.astype(mx.bfloat16)
            mass_e8 = mx.sum(p_e8, axis=-1, keepdims=True)  # (T*H, 1) f32
            agg_yv = p_e8_bf @ yv_e8                        # (T*H, 256) bf16
            out_e8 = mass_e8 * self._mu_v_tilde + (agg_yv @ self._t_v_inv).astype(mx.float32)
            if self._has_wv:
                agg_yk = p_e8_bf @ yk_e8
                out_e8 = out_e8 + (agg_yk @ self._w_vyk_tilde).astype(mx.float32)
                if i_e8 is not None:
                    agg_i = p_e8_bf @ i_e8
                    out_e8 = out_e8 + (agg_i @ self._w_vi_tilde).astype(mx.float32)
            out_2d = out_2d + out_e8
        if u_exact > 0 and v_ex is not None:
            p_ex = probs[:, :, u_e8:].reshape(t * h, u_exact).astype(mx.bfloat16)
            out_2d = out_2d + (p_ex @ v_ex).astype(mx.float32)

        return out_2d.astype(mx.bfloat16).reshape(1, t, h, 256)

    def init_gpu_lru_cache(self, cache: dict, pref: str) -> None:
        """Allocate zero-sync 8-way 4096-slot (+512 ovf +64 dummy) BF16 E8 LRU in `state.cache`."""
        if (pref + "gpu_lru_tags") not in cache:
            need_i = self._uses_idx and (self._has_wk or self._has_wv)
            cache[pref + "gpu_lru_tags"] = mx.full((4096,), 0xFFFFFFFF, mx.uint32)
            cache[pref + "gpu_lru_stamps"] = mx.zeros((4096,), mx.uint16)
            cache[pref + "gpu_lru_step"] = mx.array([1], mx.uint32)
            cache[pref + "gpu_lru_y"] = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 512), mx.bfloat16)
            if need_i:
                cache[pref + "gpu_lru_i"] = mx.zeros((_GPU_LRU_TOTAL_SLOTS, 128), mx.bfloat16)
                mx.eval(
                    cache[pref + "gpu_lru_tags"],
                    cache[pref + "gpu_lru_stamps"],
                    cache[pref + "gpu_lru_step"],
                    cache[pref + "gpu_lru_y"],
                    cache[pref + "gpu_lru_i"],
                )
            else:
                mx.eval(
                    cache[pref + "gpu_lru_tags"],
                    cache[pref + "gpu_lru_stamps"],
                    cache[pref + "gpu_lru_step"],
                    cache[pref + "gpu_lru_y"],
                )

    def sparse_mqa_zerosync(
        self,
        q: mx.array,
        tail_k: tuple[mx.array, mx.array],
        tail_v: tuple[mx.array, mx.array],
        selected: mx.array,
        cache: dict,
        pref: str,
        *,
        limit_mx: mx.array,
        ik_raw: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """100% zero-sync compiled Shared-16-Head E8 sparse MQA (BF16 exact vs `sparse_mqa_fused`!)."""
        assert (
            self._dec_lut is not None
            and self._blk_base_offs is not None
            and self._tok_rel_offs is not None
            and self._init_u4 is not None
            and self._lens_u8x4 is not None
            and self._coset_h_u16 is not None
            and self._packed_u16 is not None
            and self._deltas is not None
            and self._mu_k is not None
            and self._w_k is not None
            and self._t_k_inv is not None
            and self._t_v_inv is not None
            and self._mu_v_tilde is not None
            and self._w_vi_tilde is not None
            and self._w_vyk_tilde is not None
        )
        b, t, h, d = q.shape
        assert b == 1 and h == 16 and d == 256
        k_sel = int(selected.shape[-1])
        n_comp = self.n_compressed
        n_sink = min(self.sink_tokens, n_comp)
        cap_m = k_sel
        need_i = self._uses_idx and (self._has_wk or self._has_wv)

        meta = mx.concatenate(
            [
                mx.array([n_sink, n_comp], mx.uint32),
                limit_mx.reshape(1).astype(mx.uint32),
            ],
            axis=0,
        )
        tags_cur = cache.pop(pref + "gpu_lru_tags")
        stamps_cur = cache.pop(pref + "gpu_lru_stamps")
        step_cur = cache.pop(pref + "gpu_lru_step")
        ly_in = cache.pop(pref + "gpu_lru_y")
        li_in = cache.pop(pref + "gpu_lru_i") if need_i else mx.zeros((1, 128), mx.bfloat16)

        ik_c = ik_raw[0] if (need_i and ik_raw is not None) else mx.zeros((1, 128), mx.uint8)
        ik_s = (
            ik_raw[1].reshape(-1)
            if (need_i and ik_raw is not None)
            else mx.zeros((1,), mx.uint8)
        )
        dummy_slots = mx.array(_GPU_LRU_DUMMY_BASE, mx.uint32) + (
            mx.arange(cap_m, dtype=mx.uint32) & mx.array(63, mx.uint32)
        )
        cap_range = mx.arange(cap_m, dtype=mx.uint32)

        # Batch all T query projections once before the pigeonhole-proof per-query loop!
        q_2d = q[0].reshape(t * 16, 256)
        q_yk_all = (q_2d @ self._t_k_inv.T).reshape(t, 16, 256)
        q_i_all = (
            (q_2d @ self._w_k.T).reshape(t, 16, 128)
            if self._has_wk
            else mx.zeros((t, 16, 128), mx.bfloat16)
        )
        q_mu_all = (q_2d.astype(mx.float32) @ self._mu_k.T).reshape(t, 16)
        q_raw_all = q[0]
        sink_k = self._sink_k_fp8 if self._sink_k_fp8 is not None else mx.zeros((1, 256), mx.uint8)
        sink_ks = self._sink_k_sc if self._sink_k_sc is not None else mx.zeros((1, 2), mx.uint8)
        sink_v = self._sink_v_fp8 if self._sink_v_fp8 is not None else mx.zeros((1, 256), mx.uint8)
        sink_vs = self._sink_v_sc if self._sink_v_sc is not None else mx.zeros((1, 2), mx.uint8)
        sel_u32 = selected[0].astype(mx.uint32)
        s_splits = 4

        yv_parts: list[mx.array] = []
        yk_parts: list[mx.array] = []
        i_parts: list[mx.array] = []
        ex_parts: list[mx.array] = []
        me_parts: list[mx.array] = []

        for ti in range(t):
            out_slots, m_ids, m_slots, m_cnt, tags_cur, stamps_cur, _, _, _ = _gpu_kv_probe_dedupe_kernel()(
                inputs=[sel_u32[ti], tags_cur, stamps_cur, step_cur, meta],
                template=[("N_SEL", k_sel), ("MAX_MISS", cap_m)],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[
                    (1, k_sel), (cap_m,), (cap_m,), (1,),
                    (4096,), (4096,), (1,),
                    (k_sel,), (k_sel,),
                ],
                output_dtypes=[
                    mx.uint32, mx.uint32, mx.uint32, mx.uint32,
                    mx.uint32, mx.uint16, mx.uint32,
                    mx.uint32, mx.uint32,
                ],
                init_value=0,
            )
            my, mi = _e8_decode_compact_kernel()(
                inputs=[
                    m_ids, m_cnt,
                    self._dec_lut, self._blk_base_offs, self._tok_rel_offs, self._init_u4,
                    self._lens_u8x4, self._packed_u16, self._coset_h_u16, self._deltas,
                    ik_c, ik_s,
                ],
                template=[("CAP_M", cap_m), ("N_SINK", n_sink), ("NEED_I", 1 if need_i else 0)],
                grid=(32 * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(cap_m, 512), (cap_m, 128) if need_i else (1, 128)],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
            sd = mx.where(cap_range < m_cnt, m_slots, dummy_slots)
            ly_in[sd] = my
            if need_i:
                li_in[sd] = mi

            p_yk, p_yv, p_i, p_ex, p_st = _shared16_e8_mqa_kernel()(
                inputs=[
                    q_yk_all[ti].reshape(16, 256),
                    q_i_all[ti].reshape(16, 128),
                    q_raw_all[ti].reshape(16, 256),
                    q_mu_all[ti],
                    out_slots, ly_in, li_in,
                    sink_k, sink_ks, sink_v, sink_vs,
                    tail_k[0][0], tail_k[1][0], tail_v[0][0], tail_v[1][0],
                ],
                template=[
                    ("S", s_splits),
                    ("K_SEL", k_sel),
                    ("HAS_WK", 1 if self._has_wk else 0),
                    ("HAS_WV", 1 if self._has_wv else 0),
                    ("HAS_I", 1 if self._uses_idx else 0),
                ],
                grid=(8 * 32, s_splits, 1),
                threadgroup=(8 * 32, 1, 1),
                output_shapes=[
                    (1, s_splits, 16, 256),
                    (1, s_splits, 16, 256),
                    (1, s_splits, 16, 128),
                    (1, s_splits, 16, 256),
                    (1, s_splits, 16, 3),
                ],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
            )
            pk = p_st[..., 0]
            ms = p_st[..., 1]
            me = p_st[..., 2]
            mx_pk = mx.max(pk, axis=1, keepdims=True)
            w = mx.where(ms > 0.0, mx.exp(pk - mx_pk), 0.0)
            inv_d = 1.0 / mx.maximum(mx.sum(w * ms, axis=1), 1e-30)
            w4 = w[..., None]
            yv_parts.append((mx.sum(w4 * p_yv, axis=1) * inv_d[..., None]).reshape(16, 256).astype(mx.bfloat16))
            ex_parts.append((mx.sum(w4 * p_ex, axis=1) * inv_d[..., None]).reshape(16, 256))
            me_parts.append((mx.sum(w * me, axis=1) * inv_d).reshape(16, 1))
            if self._has_wv:
                yk_parts.append((mx.sum(w4 * p_yk, axis=1) * inv_d[..., None]).reshape(16, 256).astype(mx.bfloat16))
                if self._uses_idx:
                    i_parts.append((mx.sum(w4 * p_i, axis=1) * inv_d[..., None]).reshape(16, 128).astype(mx.bfloat16))

            wrap = step_cur >= mx.array(65530, mx.uint32)
            step_cur = mx.where(wrap, mx.array([1], mx.uint32), step_cur + mx.array([1], mx.uint32))
            stamps_cur = mx.where(wrap, mx.zeros_like(stamps_cur), stamps_cur)

        agg_yv = yv_parts[0] if t == 1 else mx.concatenate(yv_parts, axis=0)
        agg_ex = ex_parts[0] if t == 1 else mx.concatenate(ex_parts, axis=0)
        mass_e8 = me_parts[0] if t == 1 else mx.concatenate(me_parts, axis=0)
        out_2d = mass_e8 * self._mu_v_tilde + (agg_yv @ self._t_v_inv).astype(mx.float32) + agg_ex
        if self._has_wv:
            agg_yk = yk_parts[0] if t == 1 else mx.concatenate(yk_parts, axis=0)
            out_2d = out_2d + (agg_yk @ self._w_vyk_tilde).astype(mx.float32)
            if self._uses_idx:
                agg_i = i_parts[0] if t == 1 else mx.concatenate(i_parts, axis=0)
                out_2d = out_2d + (agg_i @ self._w_vi_tilde).astype(mx.float32)

        cache[pref + "gpu_lru_tags"] = tags_cur
        cache[pref + "gpu_lru_stamps"] = stamps_cur
        cache[pref + "gpu_lru_step"] = step_cur
        cache[pref + "gpu_lru_y"] = ly_in
        if need_i:
            cache[pref + "gpu_lru_i"] = li_in
        return out_2d.astype(mx.bfloat16).reshape(1, t, 16, 256)


__all__ = ["LiveSchurChol4KV", "LiveSympQE8KV"]
