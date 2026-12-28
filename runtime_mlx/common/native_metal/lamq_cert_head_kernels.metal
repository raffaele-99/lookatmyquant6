#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// Reusable Apple Silicon Metal 4 Certified Progressive LM Head Kernels
// Supports BOTH Cert5p1 (5+1 bitplane, 64-entry LUT) and Cert4p1 (4+1 bitplane,
// 32-entry LUT), arbitrary hidden dim K % 32 == 0 (including Muse Glimmer
// K=6656 and Mistral 5 K=3072), optional monotone output_multiplier +
// final_logit_softcapping, and optional non-contiguous shortlist_ids gather!
// ============================================================================

struct LamqCertCfg {
    uint  T;          // batch size (1..8)
    uint  M;          // number of rows (full vocab or shortlist_size)
    uint  K;          // hidden dim (multiple of 32; NAX requires K % 64 == 0)
    uint  aux;        // k_seed / cand_cap / per_t_cap
    float out_mult;   // logit multiplier (1.0f if identity; 0.196116135f for Muse Glimmer)
    float softcap;    // <= 0.0f disables softcap (20.0f for Muse Glimmer)
    float log_margin; // <= 0.0f certified margin (0 for greedy, temp*log(min_p) for min_p)
    uint  flags;      // bit 0: has_shortlist_ids
};

// Monotone strictly increasing post-processing when out_mult > 0, softcap > 0:
// preserves exact soundness of upper-bound pruning: z <= ub => f(z) <= f(ub)!
inline float lamq_cert_postprocess(float z, float out_mult, float softcap) {
    float v = z * out_mult;
    if (softcap > 0.0f) {
        v = metal::precise::tanh(v / softcap) * softcap;
    }
    return v;
}

// Zero-register streaming 5-bit unpacker for Cert5p1 `hi5_u32` (32 cols = 5 uint32 words).
inline uint4 lamq_hi5_group4(uint w0, uint w1, uint w2, uint w3, uint w4, uint g) {
    switch (g) {
        case 0u: return uint4(extract_bits(w0, 0u, 5u), extract_bits(w0, 5u, 5u), extract_bits(w0, 10u, 5u), extract_bits(w0, 15u, 5u));
        case 1u: return uint4(extract_bits(w0, 20u, 5u), extract_bits(w0, 25u, 5u), insert_bits(extract_bits(w0, 30u, 2u), w1, 2u, 3u), extract_bits(w1, 3u, 5u));
        case 2u: return uint4(extract_bits(w1, 8u, 5u), extract_bits(w1, 13u, 5u), extract_bits(w1, 18u, 5u), extract_bits(w1, 23u, 5u));
        case 3u: return uint4(insert_bits(extract_bits(w1, 28u, 4u), w2, 4u, 1u), extract_bits(w2, 1u, 5u), extract_bits(w2, 6u, 5u), extract_bits(w2, 11u, 5u));
        case 4u: return uint4(extract_bits(w2, 16u, 5u), extract_bits(w2, 21u, 5u), extract_bits(w2, 26u, 5u), insert_bits(extract_bits(w2, 31u, 1u), w3, 1u, 4u));
        case 5u: return uint4(extract_bits(w3, 4u, 5u), extract_bits(w3, 9u, 5u), extract_bits(w3, 14u, 5u), extract_bits(w3, 19u, 5u));
        case 6u: return uint4(extract_bits(w3, 24u, 5u), insert_bits(extract_bits(w3, 29u, 3u), w4, 3u, 2u), extract_bits(w4, 2u, 5u), extract_bits(w4, 7u, 5u));
        default: return uint4(extract_bits(w4, 12u, 5u), extract_bits(w4, 17u, 5u), extract_bits(w4, 22u, 5u), extract_bits(w4, 27u, 5u));
    }
}

// Coalesced 4-bit nibble unpacker for Cert4p1 `hi4_u32` (32 cols = 4 uint32 words = 1 uint4).
inline uint4 lamq_hi4_group4(uint4 ww, uint g) {
    const uint w = ww[g >> 1u];
    const uint sh = (g & 1u) * 16u;
    return uint4(
        (w >> (sh + 0u)) & 15u,
        (w >> (sh + 4u)) & 15u,
        (w >> (sh + 8u)) & 15u,
        (w >> (sh + 12u)) & 15u
    );
}

inline uint lamq_cert_map_row(uint row_idx, uint flags, const device int* shortlist_ids) {
    return ((flags & 1u) != 0u) ? (uint)shortlist_ids[row_idx] : row_idx;
}

// ============================================================================
// Shared Preparation & Post-Reduction Helpers
// ============================================================================

// Cast x_f32 [T, K] -> x_f16 [T, K] and compute x_norm[t] = ||x_f32[t]||_2.
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void lamq_cert_f32_to_f16_norm(
    const device float* x_f32  [[buffer(0)]],
    device half*        x_f16  [[buffer(1)]],
    device float*       x_norm [[buffer(2)]],
    constant uint&      K      [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const ulong base = (ulong)t * K;
    float sq = 0.0f;
    for (uint i = tid; i < K; i += 256u) {
        const float v = x_f32[base + i];
        x_f16[base + i] = (half)v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
        if (lane == 0u) x_norm[t] = sqrt(tot);
    }
}

// Fast vector fill for sparse-refined dense logit buffers (`-1e30f`).
kernel void lamq_cert_fill_neg_inf_f32(
    device float4* out [[buffer(0)]],
    constant uint& n4  [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n4) out[gid] = float4(-1e30f);
}

// Prepare indirect dispatch grid for refinement (4 candidates per TG). Grid: (1,1,1), TG: (1,1,1).
kernel void lamq_cert_prep_refine(
    device uint*   surv_meta [[buffer(0)]],
    constant uint& cand_cap  [[buffer(1)]]
) {
    const uint c = min(surv_meta[0], cand_cap);
    surv_meta[4] = (c + 3u) / 4u;
    surv_meta[5] = 1u;
    surv_meta[6] = 1u;
}

// 1-TG-per-token exact argmax over refined survivors. Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void lamq_cert_argmax_surv(
    const device float*  surv_vals [[buffer(0)]],
    const device uint*   surv_ids  [[buffer(1)]],
    const device uint*   surv_meta [[buffer(2)]], // [8+t] = count
    const device int*    seed_best [[buffer(3)]], // [24+t] = seed_best_id fallback
    device uint*         out_ids   [[buffer(4)]],
    device float*        out_vals  [[buffer(5)]],
    constant LamqCertCfg& cfg      [[buffer(6)]], // T=T, aux=per_t_cap
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= cfg.T) return;
    const uint per_t_cap = cfg.aux;
    const uint cnt = min(surv_meta[8u + t], per_t_cap);
    const device float* vp = surv_vals + (ulong)t * per_t_cap;
    const device uint*  ip = surv_ids  + (ulong)t * per_t_cap;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < cnt; i += 256u) {
        const float v = vp[i];
        const uint id = ip[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    const float sm = simd_max(best_v);
    const uint si = simd_min((best_v == sm) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0];
        uint  gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        if (gi == 0xFFFFFFFFu) {
            gi = (uint)max(seed_best[24u + t], 0);
            gv = -INFINITY;
        }
        out_ids[t] = gi;
        out_vals[t] = gv;
    }
}

// ============================================================================
// Templated Core Implementations for Cert5p1 (HI_BITS=5) and Cert4p1 (HI_BITS=4)
// Supports ANY K % 32 == 0 (e.g., K=6656 for Muse Glimmer, K=3072 for Mistral 5).
// ============================================================================

template <uint HI_BITS>
inline float lamq_cert_exact_row_dot(
    const device float* x_row,
    const device uint*  hi_u32,
    const device uint*  lo1_u32,
    uint row,
    uint K,
    uint lane,
    const threadgroup half* tg_book
) {
    const uint rlo1 = K >> 5u;
    const uint w_per_32 = (HI_BITS == 5u) ? 5u : 4u;
    const uint ru32 = rlo1 * w_per_32;
    float acc = 0.0f;
    for (uint blk = 0u; blk < K; blk += 1024u) {
        const uint col = blk + lane * 32u;
        if (col < K) {
            const uint l_off = (blk >> 5u) + lane;
            const uint w_off = l_off * w_per_32;
            const device uint* p = hi_u32 + (ulong)row * ru32 + w_off;
            const uint b32 = lo1_u32[(ulong)row * rlo1 + l_off];
            if constexpr (HI_BITS == 5u) {
                const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint p0 = g * 4u;
                    const uint4 h4 = lamq_hi5_group4(w0, w1, w2, w3, w4, g);
                    const float4 wv = float4(
                        tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                    );
                    const device float4* vx = (const device float4*)(x_row + col + p0);
                    acc += dot(vx[0], wv);
                }
            } else {
                const uint4 ww = *(const device uint4*)p;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint p0 = g * 4u;
                    const uint4 h4 = lamq_hi4_group4(ww, g);
                    const float4 wv = float4(
                        tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                    );
                    const device float4* vx = (const device float4*)(x_row + col + p0);
                    acc += dot(vx[0], wv);
                }
            }
        }
    }
    return simd_sum(acc);
}

// Full exact GEMV (full vocab or shortlist) with optional postprocess.
// Grid: (ceil(M / 8), 1, 1), TG: (128, 1, 1) [4 SGs x 2 rows].
template <uint HI_BITS, uint TT>
inline void impl_lamq_cert_full_f32(
    const device float*  x,
    const device uint*   hi_u32,
    const device uint*   lo1_u32,
    const device half*   scales,
    const device half*   book,
    const device int*    shortlist_ids,
    device float*        out,
    LamqCertCfg          cfg,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half*    tg_book
) {
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (tid < BOOK_N) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_idx = (tg_idx * 4u + sg_id) * 2u;
    if (base_idx >= cfg.M) return;

    const uint K = cfg.K;
    const uint rlo1 = K >> 5u;
    const uint w_per_32 = (HI_BITS == 5u) ? 5u : 4u;
    const uint ru32 = rlo1 * w_per_32;

    float acc[2][TT];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[r][t] = 0.0f;

    const uint rows[2] = {
        lamq_cert_map_row(base_idx, cfg.flags, shortlist_ids),
        (base_idx + 1u < cfg.M) ? lamq_cert_map_row(base_idx + 1u, cfg.flags, shortlist_ids) : 0u
    };

    for (uint blk = 0u; blk < K; blk += 1024u) {
        const uint col = blk + lane * 32u;
        if (col < K) {
            const uint l_off = (blk >> 5u) + lane;
            const uint w_off = l_off * w_per_32;
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                if (base_idx + r >= cfg.M) break;
                const uint row = rows[r];
                const device uint* p = hi_u32 + (ulong)row * ru32 + w_off;
                const uint b32 = lo1_u32[(ulong)row * rlo1 + l_off];
                if constexpr (HI_BITS == 5u) {
                    const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                    #pragma unroll
                    for (uint g = 0u; g < 8u; ++g) {
                        const uint p0 = g * 4u;
                        const uint4 h4 = lamq_hi5_group4(w0, w1, w2, w3, w4, g);
                        const float4 wv = float4(
                            tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                            tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                            tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                            tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                        );
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) {
                            const device float4* vx = (const device float4*)(x + (ulong)t * K + col + p0);
                            acc[r][t] += dot(vx[0], wv);
                        }
                    }
                } else {
                    const uint4 ww = *(const device uint4*)p;
                    #pragma unroll
                    for (uint g = 0u; g < 8u; ++g) {
                        const uint p0 = g * 4u;
                        const uint4 h4 = lamq_hi4_group4(ww, g);
                        const float4 wv = float4(
                            tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                            tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                            tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                            tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                        );
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) {
                            const device float4* vx = (const device float4*)(x + (ulong)t * K + col + p0);
                            acc[r][t] += dot(vx[0], wv);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint ridx = base_idx + r;
        if (ridx >= cfg.M) break;
        const float sc = (float)scales[rows[r]];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float raw = simd_sum(acc[r][t]) * sc;
            if (lane == 0u) {
                out[(ulong)t * cfg.M + ridx] = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
            }
        }
    }
}

// Seed threshold computation: evaluates K_seed static seeds + optional extra_seeds[t],
// writes post-processed `thresh[t] = f(best) + log_margin` and zeroes surv_meta counters.
// Grid: (T, 1, 1), TG: (256, 1, 1).
template <uint HI_BITS>
inline void impl_lamq_cert_seed_thresh(
    const device float* x_f32,
    const device uint*  hi_u32,
    const device uint*  lo1_u32,
    const device half*  scales,
    const device half*  book,
    const device int*   seed_ids,
    device float*       thresh,
    device int*         extra_seeds, // [0..7]=extra_seeds, [8..23]=surv_meta[0..15], [24..31]=seed_best_id, [32..39]=best_hi_packed
    LamqCertCfg         cfg,
    uint t,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*   tg_book,
    threadgroup float*  red,
    threadgroup uint*   red_id
) {
    if (t == 0u && tid < 16u) extra_seeds[8u + tid] = 0;
    if (t == 0u && tid < 8u)  extra_seeds[32u + tid] = 0;
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (tid < BOOK_N) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= cfg.T) return;

    const uint k_seed = cfg.aux;
    const int ex_id = extra_seeds[t];
    const uint tot_seeds = k_seed + ((ex_id >= 0) ? 1u : 0u);
    const device float* xt = x_f32 + (ulong)t * cfg.K;

    float best = -1e30f;
    uint best_id = 0u;
    for (uint si = sg; si < tot_seeds; si += 8u) {
        const uint row = (si < k_seed) ? (uint)seed_ids[si] : (uint)ex_id;
        const float raw = lamq_cert_exact_row_dot<HI_BITS>(xt, hi_u32, lo1_u32, row, cfg.K, lane, tg_book) * (float)scales[row];
        const float val = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
        if (val > best || (val == best && row < best_id)) { best = val; best_id = row; }
    }
    if (lane == 0u) { red[sg] = best; red_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = red[0];
        uint mid = red_id[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (red[s] > m || (red[s] == m && red_id[s] < mid)) { m = red[s]; mid = red_id[s]; }
        }
        thresh[t] = m + cfg.log_margin;
        extra_seeds[24u + t] = (int)mid;
    }
}

// Stage 1 Filter (T=1..3 regx): Preloads xreg[TT][8] once per 1024-col block across RPS=4 rows.
// Grid: (ceil(M / (8 * RPS)), 1, 1), TG: (256, 1, 1).
template <uint HI_BITS, uint TT, uint RPS>
inline void impl_lamq_cert_filter_regx(
    const device half*  x_f16,
    const device uint*  hi_u32,
    const device half*  scales,
    const device half*  book,
    const device float* thresh_arr,
    const device half*  row_r2,
    const device float* x_norm,
    const device int*   shortlist_ids,
    device uint2*       cand_list,
    device atomic_uint* surv_meta,
    device float*       cand_ub,
    LamqCertCfg         cfg,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half*   tg_mid,
    threadgroup float*  tg_th,
    threadgroup float*  tg_xn
) {
    constexpr uint MID_N = 1u << HI_BITS;
    if (tid < MID_N) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid < TT) { tg_th[tid] = thresh_arr[tid]; tg_xn[tid] = x_norm[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_idx = (tg_idx * 8u + sg_id) * RPS;
    if (base_idx >= cfg.M) return;

    const uint K = cfg.K;
    const uint w_per_32 = (HI_BITS == 5u) ? 5u : 4u;
    const uint ru32 = (K >> 5u) * w_per_32;

    uint rows[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        rows[r] = (base_idx + r < cfg.M) ? lamq_cert_map_row(base_idx + r, cfg.flags, shortlist_ids) : 0u;
    }

    float acc_c[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc_c[r][t] = 0.0f;

    for (uint blk = 0u; blk < K; blk += 1024u) {
        const uint col = blk + lane * 32u;
        if (col < K) {
            const uint w_off = ((blk >> 5u) + lane) * w_per_32;
            half4 xreg[TT][8];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* vx = (const device half4*)(x_f16 + (ulong)t * K + col);
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) xreg[t][g] = vx[g];
            }
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                if (base_idx + r >= cfg.M) break;
                const device uint* p = hi_u32 + (ulong)rows[r] * ru32 + w_off;
                half4 hc[TT];
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
                if constexpr (HI_BITS == 5u) {
                    const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                    #pragma unroll
                    for (uint g = 0u; g < 8u; ++g) {
                        const uint4 h4 = lamq_hi5_group4(w0, w1, w2, w3, w4, g);
                        const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) hc[t] = fma(xreg[t][g], mv, hc[t]);
                    }
                } else {
                    const uint4 ww = *(const device uint4*)p;
                    #pragma unroll
                    for (uint g = 0u; g < 8u; ++g) {
                        const uint4 h4 = lamq_hi4_group4(ww, g);
                        const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) hc[t] = fma(xreg[t][g], mv, hc[t]);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < TT; ++t)
                    acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        const uint ridx = base_idx + r;
        if (ridx >= cfg.M) break;
        const uint row = rows[r];
        const float sc = (float)scales[row];
        const float rr = (float)row_r2[row];
        uint surv = 0u;
        float ubs[TT], cs[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float c_raw = simd_sum(acc_c[r][t]) * sc;
            const float ub_raw = c_raw + rr * tg_xn[t] + 5e-2f;
            const float ub_post = lamq_cert_postprocess(ub_raw, cfg.out_mult, cfg.softcap);
            cs[t] = lamq_cert_postprocess(c_raw, cfg.out_mult, cfg.softcap);
            ubs[t] = ub_post;
            if (lane == 0u && ub_post >= tg_th[t]) surv |= (1u << t);
        }
        if (lane == 0u && surv != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < cfg.aux) {
                cand_list[slot] = uint2(ridx, surv);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) cand_ub[(ulong)slot * 8u + t] = ubs[t];
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    if (surv & (1u << t)) {
                        const uint q = (uint)clamp((cs[t] + 256.0f) * 32.0f, 1.0f, 16383.0f);
                        atomic_fetch_max_explicit(&surv_meta[24u + t], (q << 18u) | row, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

// Stage 1 Filter (T=4..8 rxh): Splits 32 cols into two 16-col halves so activations stay in registers.
// Grid: (ceil(M / (8 * RPS)), 1, 1), TG: (256, 1, 1).
template <uint HI_BITS, uint TT, uint RPS>
inline void impl_lamq_cert_filter_rxh(
    const device half*  x_f16,
    const device uint*  hi_u32,
    const device half*  scales,
    const device half*  book,
    const device float* thresh_arr,
    const device half*  row_r2,
    const device float* x_norm,
    const device int*   shortlist_ids,
    device uint2*       cand_list,
    device atomic_uint* surv_meta,
    device float*       cand_ub,
    LamqCertCfg         cfg,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half*   tg_mid,
    threadgroup float*  tg_th,
    threadgroup float*  tg_xn
) {
    constexpr uint MID_N = 1u << HI_BITS;
    if (tid < MID_N) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid < TT) { tg_th[tid] = thresh_arr[tid]; tg_xn[tid] = x_norm[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_idx = (tg_idx * 8u + sg_id) * RPS;
    if (base_idx >= cfg.M) return;

    const uint K = cfg.K;
    const uint w_per_32 = (HI_BITS == 5u) ? 5u : 4u;
    const uint ru32 = (K >> 5u) * w_per_32;

    uint rows[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        rows[r] = (base_idx + r < cfg.M) ? lamq_cert_map_row(base_idx + r, cfg.flags, shortlist_ids) : 0u;
    }

    float acc_c[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc_c[r][t] = 0.0f;

    for (uint blk = 0u; blk < K; blk += 1024u) {
        const uint col = blk + lane * 32u;
        if (col < K) {
            const uint w_off = ((blk >> 5u) + lane) * w_per_32;
            half4 xlo[TT][4];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* vx = (const device half4*)(x_f16 + (ulong)t * K + col);
                xlo[t][0] = vx[0]; xlo[t][1] = vx[1]; xlo[t][2] = vx[2]; xlo[t][3] = vx[3];
            }
            uint w_save[RPS][3];
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                if (base_idx + r >= cfg.M) break;
                const device uint* p = hi_u32 + (ulong)rows[r] * ru32 + w_off;
                half4 hc[TT];
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
                if constexpr (HI_BITS == 5u) {
                    const uint w0 = p[0], w1 = p[1], w2 = p[2];
                    w_save[r][0] = w2; w_save[r][1] = p[3]; w_save[r][2] = p[4];
                    #pragma unroll
                    for (uint g = 0u; g < 4u; ++g) {
                        const uint4 h4 = lamq_hi5_group4(w0, w1, w2, 0u, 0u, g);
                        const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) hc[t] = fma(xlo[t][g], mv, hc[t]);
                    }
                } else {
                    const uint4 ww = *(const device uint4*)p;
                    w_save[r][0] = ww.z; w_save[r][1] = ww.w; w_save[r][2] = 0u;
                    #pragma unroll
                    for (uint g = 0u; g < 4u; ++g) {
                        const uint4 h4 = lamq_hi4_group4(ww, g);
                        const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) hc[t] = fma(xlo[t][g], mv, hc[t]);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < TT; ++t)
                    acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* vx = (const device half4*)(x_f16 + (ulong)t * K + col + 16u);
                xlo[t][0] = vx[0]; xlo[t][1] = vx[1]; xlo[t][2] = vx[2]; xlo[t][3] = vx[3];
            }
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                if (base_idx + r >= cfg.M) break;
                half4 hc[TT];
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
                if constexpr (HI_BITS == 5u) {
                    const uint w2 = w_save[r][0], w3 = w_save[r][1], w4 = w_save[r][2];
                    #pragma unroll
                    for (uint g = 4u; g < 8u; ++g) {
                        const uint4 h4 = lamq_hi5_group4(0u, 0u, w2, w3, w4, g);
                        const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) hc[t] = fma(xlo[t][g - 4u], mv, hc[t]);
                    }
                } else {
                    const uint4 ww = uint4(0u, 0u, w_save[r][0], w_save[r][1]);
                    #pragma unroll
                    for (uint g = 4u; g < 8u; ++g) {
                        const uint4 h4 = lamq_hi4_group4(ww, g);
                        const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                        #pragma unroll
                        for (uint t = 0u; t < TT; ++t) hc[t] = fma(xlo[t][g - 4u], mv, hc[t]);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < TT; ++t)
                    acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        const uint ridx = base_idx + r;
        if (ridx >= cfg.M) break;
        const uint row = rows[r];
        const float sc = (float)scales[row];
        const float rr = (float)row_r2[row];
        uint surv = 0u;
        float ubs[TT], cs[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float c_raw = simd_sum(acc_c[r][t]) * sc;
            const float ub_raw = c_raw + rr * tg_xn[t] + 5e-2f;
            const float ub_post = lamq_cert_postprocess(ub_raw, cfg.out_mult, cfg.softcap);
            cs[t] = lamq_cert_postprocess(c_raw, cfg.out_mult, cfg.softcap);
            ubs[t] = ub_post;
            if (lane == 0u && ub_post >= tg_th[t]) surv |= (1u << t);
        }
        if (lane == 0u && surv != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < cfg.aux) {
                cand_list[slot] = uint2(ridx, surv);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) cand_ub[(ulong)slot * 8u + t] = ubs[t];
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    if (surv & (1u << t)) {
                        const uint q = (uint)clamp((cs[t] + 256.0f) * 32.0f, 1.0f, 16383.0f);
                        atomic_fetch_max_explicit(&surv_meta[24u + t], (q << 18u) | row, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

// Stage 2A-Tight: Exact evaluation of best coarse row + sound threshold tightening + indirect grid prep.
// Grid: (T, 1, 1), TG: (64, 1, 1).
template <uint HI_BITS>
inline void impl_lamq_cert_tighten_prep(
    const device float* x_f32,
    const device uint*  hi_u32,
    const device uint*  lo1_u32,
    const device half*  scales,
    const device half*  book,
    device float*       thresh,
    device uint*        surv_meta,
    LamqCertCfg         cfg, // aux=cand_cap
    uint t,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*   tg_book
) {
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (tid < BOOK_N) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0u && tid == 0u) {
        const uint c = min(surv_meta[0], cfg.aux);
        surv_meta[4] = (c + 3u) / 4u;
        surv_meta[5] = 1u;
        surv_meta[6] = 1u;
    }
    if (t >= cfg.T || sg != 0u) return;
    const uint pk = surv_meta[24u + t];
    if (pk == 0u) return;
    const uint row = pk & 0x3FFFFu;
    const device float* xt = x_f32 + (ulong)t * cfg.K;
    const float raw = lamq_cert_exact_row_dot<HI_BITS>(xt, hi_u32, lo1_u32, row, cfg.K, lane, tg_book) * (float)scales[row];
    if (lane == 0u) {
        const float val = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
        const float nt = val + cfg.log_margin - 1e-4f;
        if (nt > thresh[t]) thresh[t] = nt;
    }
}

// Stage 2B-Tight: Exact refinement of tightened survivors -> compact (surv_vals, surv_ids).
// Indirect Grid: (ceil(c / 4), 1, 1), TG: (128, 1, 1).
template <uint HI_BITS>
inline void impl_lamq_cert_refine_f32(
    const device float* x_f32,
    const device uint*  hi_u32,
    const device uint*  lo1_u32,
    const device half*  scales,
    const device half*  book,
    const device int*   shortlist_ids,
    const device uint2* cand_list,
    device atomic_uint* surv_meta,
    device float*       surv_vals,
    device uint*        surv_ids,
    const device float* cand_ub,
    const device float* thresh,
    LamqCertCfg         cfg, // M=cand_cap, K=K, aux=per_t_cap
    uint tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*   tg_book,
    threadgroup float*  tg_th
) {
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (tid < BOOK_N) tg_book[tid] = book[tid];
    if (tid < cfg.T) tg_th[tid] = thresh[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_tot = min(atomic_load_explicit(&surv_meta[0], memory_order_relaxed), cfg.M);
    const uint c_idx = tg * 4u + sg;
    if (c_idx >= c_tot) return;

    const uint2 entry = cand_list[c_idx];
    const uint ridx = entry.x;
    const uint orig_surv = entry.y;
    const uint T = cfg.T, K = cfg.K, per_t_cap = cfg.aux;
    uint surv = 0u;
    for (uint t = 0u; t < T; ++t) {
        if ((orig_surv & (1u << t)) && cand_ub[(ulong)c_idx * 8u + t] >= tg_th[t]) {
            surv |= (1u << t);
        }
    }
    if (surv == 0u) return;

    const uint row = lamq_cert_map_row(ridx, cfg.flags, shortlist_ids);
    const float sc = (float)scales[row];
    for (uint t = 0u; t < T; ++t) {
        if (surv & (1u << t)) {
            const float raw = lamq_cert_exact_row_dot<HI_BITS>(
                x_f32 + (ulong)t * K, hi_u32, lo1_u32, row, K, lane, tg_book
            ) * sc;
            if (lane == 0u) {
                const float val = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
                const uint slot = atomic_fetch_add_explicit(&surv_meta[8u + t], 1u, memory_order_relaxed);
                if (slot < per_t_cap) {
                    surv_vals[(ulong)t * per_t_cap + slot] = val;
                    surv_ids[(ulong)t * per_t_cap + slot] = row;
                } else {
                    atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
                }
            }
        }
    }
}

// Stage 2B-Dense: Exact refinement directly into dense `out_lg[T, M]`.
// Indirect Grid: (ceil(c / 4), 1, 1), TG: (128, 1, 1).
template <uint HI_BITS>
inline void impl_lamq_cert_refine_to_lg_f32(
    const device float* x_f32,
    const device uint*  hi_u32,
    const device uint*  lo1_u32,
    const device half*  scales,
    const device half*  book,
    const device int*   shortlist_ids,
    const device uint2* cand_list,
    const device uint*  surv_meta,
    device float*       out_lg,
    LamqCertCfg         cfg, // T=T, M=V_or_shortlist, K=K, aux=cand_cap
    uint tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*   tg_book
) {
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (tid < BOOK_N) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_tot = min(surv_meta[0], cfg.aux);
    const uint c_idx = tg * 4u + sg;
    if (c_idx >= c_tot) return;

    const uint2 entry = cand_list[c_idx];
    const uint ridx = entry.x;
    const uint surv = entry.y;
    const uint row = lamq_cert_map_row(ridx, cfg.flags, shortlist_ids);
    const float sc = (float)scales[row];

    for (uint t = 0u; t < cfg.T; ++t) {
        if (surv & (1u << t)) {
            const float raw = lamq_cert_exact_row_dot<HI_BITS>(
                x_f32 + (ulong)t * cfg.K, hi_u32, lo1_u32, row, cfg.K, lane, tg_book
            ) * sc;
            if (lane == 0u) {
                out_lg[(ulong)t * cfg.M + ridx] = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
            }
        }
    }
}

// ============================================================================
// Cert5p1 Kernel Instantiations (6-bit = 5 hi + 1 lo, 64-entry LUT)
// ============================================================================

#define DEF_LAMQ_CERT5P1_FULL(TT) \
kernel void lamq_cert5p1_full_t##TT##_f32( \
    const device float* x [[buffer(0)]], const device uint* hi5 [[buffer(1)]], \
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* book [[buffer(4)]], const device int* shortlist_ids [[buffer(5)]], \
    device float* out [[buffer(6)]], constant LamqCertCfg& cfg [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_book[64]; \
    impl_lamq_cert_full_f32<5u, TT>(x, hi5, lo1, scales, book, shortlist_ids, out, cfg, tg, tid, sg, lane, tg_book); \
}

DEF_LAMQ_CERT5P1_FULL(1)
DEF_LAMQ_CERT5P1_FULL(2)
DEF_LAMQ_CERT5P1_FULL(3)
DEF_LAMQ_CERT5P1_FULL(4)
DEF_LAMQ_CERT5P1_FULL(5)
DEF_LAMQ_CERT5P1_FULL(6)
DEF_LAMQ_CERT5P1_FULL(7)
DEF_LAMQ_CERT5P1_FULL(8)

kernel void lamq_cert5p1_seed_thresh(
    const device float* x_f32 [[buffer(0)]], const device uint* hi5 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], const device int* seed_ids [[buffer(5)]],
    device float* thresh [[buffer(6)]], device int* extra_seeds [[buffer(7)]],
    constant LamqCertCfg& cfg [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    threadgroup float red[8];
    threadgroup uint red_id[8];
    impl_lamq_cert_seed_thresh<5u>(x_f32, hi5, lo1, scales, book, seed_ids, thresh, extra_seeds, cfg, t, tid, sg, lane, tg_book, red, red_id);
}

#define DEF_LAMQ_CERT5P1_FILTER(TT, RPS, IMPL) \
kernel void lamq_cert5p1_filter_t##TT##_f32( \
    const device half* x_f16 [[buffer(0)]], const device uint* hi5 [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]], \
    const device float* thresh [[buffer(4)]], const device half* row_r2 [[buffer(5)]], \
    const device float* x_norm [[buffer(6)]], const device int* shortlist_ids [[buffer(7)]], \
    device uint2* cand_list [[buffer(8)]], device atomic_uint* surv_meta [[buffer(9)]], \
    device float* cand_ub [[buffer(10)]], constant LamqCertCfg& cfg [[buffer(11)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_mid[32]; \
    threadgroup float tg_th[8]; \
    threadgroup float tg_xn[8]; \
    IMPL<5u, TT, RPS>(x_f16, hi5, scales, book, thresh, row_r2, x_norm, shortlist_ids, cand_list, surv_meta, cand_ub, cfg, tg, tid, sg, lane, tg_mid, tg_th, tg_xn); \
}

DEF_LAMQ_CERT5P1_FILTER(1, 4, impl_lamq_cert_filter_regx)
DEF_LAMQ_CERT5P1_FILTER(2, 4, impl_lamq_cert_filter_regx)
DEF_LAMQ_CERT5P1_FILTER(3, 4, impl_lamq_cert_filter_regx)
DEF_LAMQ_CERT5P1_FILTER(4, 4, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT5P1_FILTER(5, 4, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT5P1_FILTER(6, 2, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT5P1_FILTER(7, 2, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT5P1_FILTER(8, 2, impl_lamq_cert_filter_rxh)

kernel void lamq_cert5p1_tighten_prep(
    const device float* x_f32 [[buffer(0)]], const device uint* hi5 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], device float* thresh [[buffer(5)]],
    device uint* surv_meta [[buffer(6)]], constant LamqCertCfg& cfg [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    impl_lamq_cert_tighten_prep<5u>(x_f32, hi5, lo1, scales, book, thresh, surv_meta, cfg, t, tid, sg, lane, tg_book);
}

kernel void lamq_cert5p1_refine_f32(
    const device float* x_f32 [[buffer(0)]], const device uint* hi5 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], const device int* shortlist_ids [[buffer(5)]],
    const device uint2* cand_list [[buffer(6)]], device atomic_uint* surv_meta [[buffer(7)]],
    device float* surv_vals [[buffer(8)]], device uint* surv_ids [[buffer(9)]],
    const device float* cand_ub [[buffer(10)]], const device float* thresh [[buffer(11)]],
    constant LamqCertCfg& cfg [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    threadgroup float tg_th[8];
    impl_lamq_cert_refine_f32<5u>(x_f32, hi5, lo1, scales, book, shortlist_ids, cand_list, surv_meta, surv_vals, surv_ids, cand_ub, thresh, cfg, tg, tid, sg, lane, tg_book, tg_th);
}

kernel void lamq_cert5p1_refine_to_lg_f32(
    const device float* x_f32 [[buffer(0)]], const device uint* hi5 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], const device int* shortlist_ids [[buffer(5)]],
    const device uint2* cand_list [[buffer(6)]], const device uint* surv_meta [[buffer(7)]],
    device float* out_lg [[buffer(8)]], constant LamqCertCfg& cfg [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    impl_lamq_cert_refine_to_lg_f32<5u>(x_f32, hi5, lo1, scales, book, shortlist_ids, cand_list, surv_meta, out_lg, cfg, tg, tid, sg, lane, tg_book);
}

// ============================================================================
// Cert4p1 Kernel Instantiations (5-bit = 4 hi + 1 lo, 32-entry LUT)
// ============================================================================

#define DEF_LAMQ_CERT4P1_FULL(TT) \
kernel void lamq_cert4p1_full_t##TT##_f32( \
    const device float* x [[buffer(0)]], const device uint* hi4 [[buffer(1)]], \
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* book [[buffer(4)]], const device int* shortlist_ids [[buffer(5)]], \
    device float* out [[buffer(6)]], constant LamqCertCfg& cfg [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_book[32]; \
    impl_lamq_cert_full_f32<4u, TT>(x, hi4, lo1, scales, book, shortlist_ids, out, cfg, tg, tid, sg, lane, tg_book); \
}

DEF_LAMQ_CERT4P1_FULL(1)
DEF_LAMQ_CERT4P1_FULL(2)
DEF_LAMQ_CERT4P1_FULL(3)
DEF_LAMQ_CERT4P1_FULL(4)
DEF_LAMQ_CERT4P1_FULL(5)
DEF_LAMQ_CERT4P1_FULL(6)
DEF_LAMQ_CERT4P1_FULL(7)
DEF_LAMQ_CERT4P1_FULL(8)

kernel void lamq_cert4p1_seed_thresh(
    const device float* x_f32 [[buffer(0)]], const device uint* hi4 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], const device int* seed_ids [[buffer(5)]],
    device float* thresh [[buffer(6)]], device int* extra_seeds [[buffer(7)]],
    constant LamqCertCfg& cfg [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[32];
    threadgroup float red[8];
    threadgroup uint red_id[8];
    impl_lamq_cert_seed_thresh<4u>(x_f32, hi4, lo1, scales, book, seed_ids, thresh, extra_seeds, cfg, t, tid, sg, lane, tg_book, red, red_id);
}

#define DEF_LAMQ_CERT4P1_FILTER(TT, RPS, IMPL) \
kernel void lamq_cert4p1_filter_t##TT##_f32( \
    const device half* x_f16 [[buffer(0)]], const device uint* hi4 [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]], \
    const device float* thresh [[buffer(4)]], const device half* row_r2 [[buffer(5)]], \
    const device float* x_norm [[buffer(6)]], const device int* shortlist_ids [[buffer(7)]], \
    device uint2* cand_list [[buffer(8)]], device atomic_uint* surv_meta [[buffer(9)]], \
    device float* cand_ub [[buffer(10)]], constant LamqCertCfg& cfg [[buffer(11)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_mid[16]; \
    threadgroup float tg_th[8]; \
    threadgroup float tg_xn[8]; \
    IMPL<4u, TT, RPS>(x_f16, hi4, scales, book, thresh, row_r2, x_norm, shortlist_ids, cand_list, surv_meta, cand_ub, cfg, tg, tid, sg, lane, tg_mid, tg_th, tg_xn); \
}

DEF_LAMQ_CERT4P1_FILTER(1, 4, impl_lamq_cert_filter_regx)
DEF_LAMQ_CERT4P1_FILTER(2, 4, impl_lamq_cert_filter_regx)
DEF_LAMQ_CERT4P1_FILTER(3, 4, impl_lamq_cert_filter_regx)
DEF_LAMQ_CERT4P1_FILTER(4, 4, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT4P1_FILTER(5, 4, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT4P1_FILTER(6, 2, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT4P1_FILTER(7, 2, impl_lamq_cert_filter_rxh)
DEF_LAMQ_CERT4P1_FILTER(8, 2, impl_lamq_cert_filter_rxh)

kernel void lamq_cert4p1_tighten_prep(
    const device float* x_f32 [[buffer(0)]], const device uint* hi4 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], device float* thresh [[buffer(5)]],
    device uint* surv_meta [[buffer(6)]], constant LamqCertCfg& cfg [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[32];
    impl_lamq_cert_tighten_prep<4u>(x_f32, hi4, lo1, scales, book, thresh, surv_meta, cfg, t, tid, sg, lane, tg_book);
}

kernel void lamq_cert4p1_refine_f32(
    const device float* x_f32 [[buffer(0)]], const device uint* hi4 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], const device int* shortlist_ids [[buffer(5)]],
    const device uint2* cand_list [[buffer(6)]], device atomic_uint* surv_meta [[buffer(7)]],
    device float* surv_vals [[buffer(8)]], device uint* surv_ids [[buffer(9)]],
    const device float* cand_ub [[buffer(10)]], const device float* thresh [[buffer(11)]],
    constant LamqCertCfg& cfg [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[32];
    threadgroup float tg_th[8];
    impl_lamq_cert_refine_f32<4u>(x_f32, hi4, lo1, scales, book, shortlist_ids, cand_list, surv_meta, surv_vals, surv_ids, cand_ub, thresh, cfg, tg, tid, sg, lane, tg_book, tg_th);
}

kernel void lamq_cert4p1_refine_to_lg_f32(
    const device float* x_f32 [[buffer(0)]], const device uint* hi4 [[buffer(1)]],
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]],
    const device half* book [[buffer(4)]], const device int* shortlist_ids [[buffer(5)]],
    const device uint2* cand_list [[buffer(6)]], const device uint* surv_meta [[buffer(7)]],
    device float* out_lg [[buffer(8)]], constant LamqCertCfg& cfg [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[32];
    impl_lamq_cert_refine_to_lg_f32<4u>(x_f32, hi4, lo1, scales, book, shortlist_ids, cand_list, surv_meta, out_lg, cfg, tg, tid, sg, lane, tg_book);
}

// ============================================================================
// Metal 4 NAX BM=8, BN=64, BK=64 Certified Filter Kernels (Cert5p1 & Cert4p1)
// Supports K % 64 == 0 (including Muse Glimmer K=6656 = 104*64) and arbitrary M.
// Grid: (ceil(M / 64), 1, 1), TG: (128, 1, 1).
// ============================================================================
#if __METAL_VERSION__ >= 400
template <uint HI_BITS>
inline void impl_lamq_nax8_cert_filter_f32(
    const device half*  x_f16,
    const device uint*  hi_u32,
    const device half*  scales,
    const device half*  book,
    const device float* thresh,
    const device half*  row_r2,
    const device float* x_norm,
    const device int*   shortlist_ids,
    device uint2*       cand_list,
    device atomic_uint* surv_meta,
    device float*       cand_ub,
    LamqCertCfg         cfg,
    uint tg_id,
    uint tid,
    threadgroup half*        tg_mid,
    threadgroup half*        tg_w,
    threadgroup half*        tg_x,
    threadgroup float*       tg_th,
    threadgroup float*       tg_xn,
    threadgroup float*       tg_sc,
    threadgroup float*       tg_r2,
    threadgroup uint*        tg_row,
    threadgroup float*       tg_ub,
    threadgroup float*       tg_cs,
    threadgroup atomic_uint* tg_surv
) {
    const uint T = cfg.T, M = cfg.M, K = cfg.K, cand_cap = cfg.aux;
    const uint m0 = tg_id * 64u;
    if (m0 >= M || T == 0u) return;
    const uint w_per_32 = (HI_BITS == 5u) ? 5u : 4u;
    const uint ru32 = (K >> 5u) * w_per_32;

    constexpr uint MID_N = 1u << HI_BITS;

    if (tid < MID_N) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid < T) { tg_th[tid] = thresh[tid]; tg_xn[tid] = x_norm[tid]; }
    if (tid < 64u) {
        const uint ridx = m0 + tid;
        if (ridx < M) {
            const uint row = lamq_cert_map_row(ridx, cfg.flags, shortlist_ids);
            tg_row[tid] = row;
            tg_sc[tid] = (float)scales[row];
            tg_r2[tid] = (float)row_r2[row];
        } else {
            tg_row[tid] = 0u;
            tg_sc[tid] = 0.0f;
            tg_r2[tid] = 0.0f;
        }
        atomic_store_explicit(&tg_surv[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using tg_x_ext_t = extents<int, 32, 8>;
    using tg_w_ext_t = extents<int, 32, 64>;
    using str_t      = array<int64_t, 2>;
    using tg_x_t     = tensor<threadgroup half, tg_x_ext_t, tensor_inline>;
    using tg_w_t     = tensor<threadgroup half, tg_w_ext_t, tensor_inline>;

    tg_x_t tX0(tg_x,      tg_x_ext_t(), str_t{1, 64});
    tg_x_t tX1(tg_x + 32, tg_x_ext_t(), str_t{1, 64});
    tg_w_t tW0(tg_w,      tg_w_ext_t(), str_t{1, 64});
    tg_w_t tW1(tg_w + 32, tg_w_ext_t(), str_t{1, 64});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<tg_x_t, tg_w_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    const uint x_t_idx = tid >> 4u;
    const uint x_c4    = (tid & 15u) * 4u;
    const uint r_loc   = tid >> 1u;
    const uint c_half  = tid & 1u;
    const bool valid_r = (m0 + r_loc) < M;
    const device uint* row_hi = valid_r ? (hi_u32 + (ulong)tg_row[r_loc] * ru32 + c_half * w_per_32) : hi_u32;

    for (uint k = 0u; k < K; k += 64u) {
        threadgroup half4* xd = (threadgroup half4*)(tg_x + x_t_idx * 64u + x_c4);
        if (x_t_idx < T) {
            *xd = *(const device half4*)(x_f16 + (ulong)x_t_idx * K + k + x_c4);
        } else {
            *xd = half4(0.0h);
        }
        threadgroup half4* wd = (threadgroup half4*)(tg_w + r_loc * 64u + c_half * 32u);
        if (valid_r) {
            const device uint* p = row_hi + (k >> 5u) * w_per_32;
            if constexpr (HI_BITS == 5u) {
                const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint4 h4 = lamq_hi5_group4(w0, w1, w2, w3, w4, g);
                    wd[g] = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                }
            } else {
                const uint4 ww = *(const device uint4*)p;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint4 h4 = lamq_hi4_group4(ww, g);
                    wd[g] = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                }
            }
        } else {
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) wd[g] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint col = (uint)idx[0];
            const uint tok = (uint)idx[1];
            if (tok < T && (m0 + col) < M) {
                const float c_raw = D[i] * tg_sc[col];
                const float ub_raw = c_raw + (tg_r2[col] + 2e-3f) * tg_xn[tok] + 5e-2f;
                const float ub_post = lamq_cert_postprocess(ub_raw, cfg.out_mult, cfg.softcap);
                if (ub_post >= tg_th[tok]) {
                    tg_ub[col * 8u + tok] = ub_post;
                    tg_cs[col * 8u + tok] = lamq_cert_postprocess(c_raw, cfg.out_mult, cfg.softcap);
                    atomic_fetch_or_explicit(&tg_surv[col], 1u << tok, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && (m0 + tid) < M) {
        const uint surv = atomic_load_explicit(&tg_surv[tid], memory_order_relaxed);
        if (surv != 0u) {
            const uint ridx = m0 + tid;
            const uint row = tg_row[tid];
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(ridx, surv);
                for (uint t = 0u; t < T; ++t) {
                    cand_ub[(ulong)slot * 8u + t] = (surv & (1u << t)) ? tg_ub[tid * 8u + t] : -1e30f;
                }
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                for (uint t = 0u; t < T; ++t) {
                    if (surv & (1u << t)) {
                        const uint q = (uint)clamp((tg_cs[tid * 8u + t] + 256.0f) * 32.0f, 1.0f, 16383.0f);
                        atomic_fetch_max_explicit(&surv_meta[24u + t], (q << 18u) | row, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

kernel void lamq_nax8_cert5p1_filter_f32(
    const device half* x_f16 [[buffer(0)]], const device uint* hi5 [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]],
    const device float* thresh [[buffer(4)]], const device half* row_r2 [[buffer(5)]],
    const device float* x_norm [[buffer(6)]], const device int* shortlist_ids [[buffer(7)]],
    device uint2* cand_list [[buffer(8)]], device atomic_uint* surv_meta [[buffer(9)]],
    device float* cand_ub [[buffer(10)]], constant LamqCertCfg& cfg [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half  tg_mid[32];
    threadgroup half  tg_w[64u * 64u];
    threadgroup half  tg_x[8u * 64u];
    threadgroup float tg_th[8];
    threadgroup float tg_xn[8];
    threadgroup float tg_sc[64];
    threadgroup float tg_r2[64];
    threadgroup uint  tg_row[64];
    threadgroup float tg_ub[64u * 8u];
    threadgroup float tg_cs[64u * 8u];
    threadgroup atomic_uint tg_surv[64];
    impl_lamq_nax8_cert_filter_f32<5u>(
        x_f16, hi5, scales, book, thresh, row_r2, x_norm, shortlist_ids, cand_list, surv_meta, cand_ub, cfg,
        tg_id, tid, tg_mid, tg_w, tg_x, tg_th, tg_xn, tg_sc, tg_r2, tg_row, tg_ub, tg_cs, tg_surv
    );
}

kernel void lamq_nax8_cert4p1_filter_f32(
    const device half* x_f16 [[buffer(0)]], const device uint* hi4 [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]],
    const device float* thresh [[buffer(4)]], const device half* row_r2 [[buffer(5)]],
    const device float* x_norm [[buffer(6)]], const device int* shortlist_ids [[buffer(7)]],
    device uint2* cand_list [[buffer(8)]], device atomic_uint* surv_meta [[buffer(9)]],
    device float* cand_ub [[buffer(10)]], constant LamqCertCfg& cfg [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half  tg_mid[16];
    threadgroup half  tg_w[64u * 64u];
    threadgroup half  tg_x[8u * 64u];
    threadgroup float tg_th[8];
    threadgroup float tg_xn[8];
    threadgroup float tg_sc[64];
    threadgroup float tg_r2[64];
    threadgroup uint  tg_row[64];
    threadgroup float tg_ub[64u * 8u];
    threadgroup float tg_cs[64u * 8u];
    threadgroup atomic_uint tg_surv[64];
    impl_lamq_nax8_cert_filter_f32<4u>(
        x_f16, hi4, scales, book, thresh, row_r2, x_norm, shortlist_ids, cand_list, surv_meta, cand_ub, cfg,
        tg_id, tid, tg_mid, tg_w, tg_x, tg_th, tg_xn, tg_sc, tg_r2, tg_row, tg_ub, tg_cs, tg_surv
    );
}
#endif
