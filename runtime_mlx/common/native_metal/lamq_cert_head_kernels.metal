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
    uint  T;          // batch size (1..16)
    uint  M;          // number of rows (full vocab or shortlist_size)
    uint  K;          // hidden dim (multiple of 32; NAX requires K % 64 == 0)
    uint  aux;        // k_seed / cand_cap / per_t_cap
    float out_mult;   // logit multiplier (1.0f if identity; 0.196116135f for Muse Glimmer)
    float softcap;    // <= 0.0f disables softcap (20.0f for Muse Glimmer)
    float log_margin; // <= 0.0f certified margin (0 for greedy, temp*log(min_p) for min_p)
    uint  flags;      // bit 0: shortlist, 1: signs, 2: FWHT, 3/4: FP16 scale/bias,
                      // 5: compact, 6: FP16 input, 8+: affine group size / 32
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

// One TG per row. Each SIMD group rotates, converts and accumulates one FWHT block.
kernel void lamq_cert_prep_bf16_x(
    const device bfloat4* x     [[buffer(0)]],
    const device float4* signs  [[buffer(1)]],
    device float4* x_f32        [[buffer(2)]],
    device half4* x_f16         [[buffer(3)]],
    device float* x_norm        [[buffer(4)]],
    constant LamqCertCfg& cfg   [[buffer(5)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint width = cfg.K >> 2u;
    float sq = 0.0f;
    for (uint c = tid; c < width; c += 256u) {
        const uint i = t * width + c;
        float4 v = float4(x[i]);
        if (cfg.flags & 2u) v *= signs[c];
        if (cfg.flags & 4u) {
            const float2 a = v.xz + v.yw, b = v.xz - v.yw;
            v = float4(a.x + a.y, b.x + b.y, a.x - a.y, b.x - b.y);
            #pragma unroll
            for (ushort step = 1; step <= 16; step <<= 1) {
                v = simd_shuffle_xor(v, step) + ((lane & step) ? -v : v);
            }
            v *= 0.08838834764831845f;
        }
        // The FP16 rotation contract uses identical inputs for NAX and
        // FP32 refinement, including near-ties at the sampling boundary.
        const half4 packed = half4(v);
        if (cfg.flags & 64u) v = float4(packed);
        x_f32[i] = v;
        x_f16[i] = packed;
        if ((cfg.flags >> 8u) && (cfg.flags & 32u)) {
            // The residual magnitude is constant within each 32-column
            // block. Apply Cauchy to the block L1 sums, a tighter bound
            // than ||x||2 that also covers groups spanning several blocks.
            float a = dot(abs(v), float4(1.0f));
            #pragma unroll
            for (ushort step = 1; step < 8; step <<= 1) a += simd_shuffle_xor(a, step);
            if (!(lane & 7u)) sq += a * a * (1.0f / 32.0f);
        } else {
            sq += dot(v, v);
        }
    }
    threadgroup float red[8];
    sq = simd_sum(sq);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
        if (lane == 0u) x_norm[t] = sqrt(tot);
    }
}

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
    const device int*    seed_best [[buffer(3)]], // [24+t] or [56+t] for T > 8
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
            gi = (uint)max(seed_best[(cfg.T > 8u ? 56u : 24u) + t], 0);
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

// Each lane unpacks one 32-column block. Affine scale and bias can independently
// be stored as half or bfloat. Group sizes must be multiples of 32.
inline float lamq_cert_param(const device half* p, uint i, bool fp16) {
    return fp16 ? float(p[i]) : float(((const device bfloat*)p)[i]);
}

// Dense callers can still supply the group size in aux. The progressive
// path reserves aux for seed counts, candidate limits and gather phases.
inline uint lamq_affine_groups(LamqCertCfg cfg) {
    return (cfg.flags >> 8u) ? (cfg.flags >> 8u) : (cfg.aux >> 5u);
}

template <uint BITS>
inline uint4 lamq_cert_unpack4(uint4 h, uint h4, uint low, uint g) {
    const uint4 hi = BITS == 5u ? lamq_hi5_group4(h.x, h.y, h.z, h.w, h4, g)
                                 : lamq_hi4_group4(h, g);
    const uint4 shifts = uint4(0u, 1u, 2u, 3u) + g * 4u;
    return (hi << 1u) | ((uint4(low) >> shifts) & 1u);
}

// A true threshold and a refined logit must use the same dot product as
// dense GEMV. The midpoint specialisation never accesses the low bitplane.
template <uint BITS, uint TT, bool Mid>
inline float lamq_affine_dot(
    const device float4* x, const device uint* hi, const device uint* lo,
    const device half* scales, const device half* biases, LamqCertCfg cfg,
    uint row, uint lane, thread float* acc
) {
    const uint groups = lamq_affine_groups(cfg);
    float envelope = 0.0f;
    for (uint c = lane; c < cfg.K / 32u; c += 32u) {
        const uint i = row * (cfg.K / 32u) + c;
        const uint j = groups == 2u ? (i >> 1u) : i / groups;
        const float s = lamq_cert_param(scales, j, cfg.flags & 8u);
        const float b = lamq_cert_param(biases, j, cfg.flags & 16u);
        if constexpr (Mid) {
            const float peak = max(abs(b), abs(fma(s, float((2u << BITS) - 1u), b)));
            envelope = fma(peak, peak, envelope);
        }
        const device uint* p = hi + (ulong)i * BITS;
        const uint4 h = (BITS == 4u) ? *(const device uint4*)p : uint4(p[0], p[1], p[2], p[3]);
        const uint h4 = BITS == 5u ? p[4] : 0u;
        const uint l = Mid ? 0u : lo[i];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float4 q = float4(lamq_cert_unpack4<BITS>(h, h4, l, g));
            const float4 w = fma(q, s, Mid ? fma(0.5f, s, b) : b);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) acc[t] += dot(w, x[t * (cfg.K / 4u) + c * 8u + g]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = simd_sum(acc[t]);
    return Mid ? simd_sum(envelope) : 0.f;
}

template <uint BITS>
inline float lamq_cert_score(
    const device float* x, const device uint* hi, const device uint* lo,
    const device half* scales, const device half* book, const threadgroup half* lut,
    LamqCertCfg cfg, uint row, uint lane
) {
    if (cfg.flags >> 8u) {
        float acc[1] = {};
        lamq_affine_dot<BITS, 1, false>((const device float4*)x, hi, lo, scales, book,
                                       cfg, row, lane, acc);
        return acc[0];
    }
    return lamq_cert_exact_row_dot<BITS>(x, hi, lo, row, cfg.K, lane, lut) * float(scales[row]);
}

inline float lamq_cert_threshold(float score, float margin) {
    // Leave room for rounding in both the host min-p test and score + margin.
    return margin == 0.f ? score : score + margin - 1e-5f * (1.f + abs(score) + abs(margin));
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

// One seed per vocabulary shard. Large absolute scales favour useful lower
// bounds. This choice affects the work of refinement, never its correctness.
kernel void lamq_cert_select_seeds(
    const device half* scales [[buffer(0)]],
    device uint* ids          [[buffer(1)]],
    constant LamqCertCfg& cfg [[buffer(2)]],
    uint shard [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint start = shard * cfg.M / cfg.aux;
    const uint end = (shard + 1u) * cfg.M / cfg.aux;
    uint id = start;
    half best = -1.0h;
    for (uint i = start + lane; i < end; i += 32u) {
        const half s = abs(scales[i]);
        if (s > best) { best = s; id = i; }
    }
    const half top = simd_max(best);
    const uint winner = simd_min(best == top ? id : 0xffffffffu);
    if (lane == 0u) ids[shard] = winner;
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
    device int*         extra_seeds, // T<=8: legacy layout. T>8: extra[16], meta[40], best[16].
    LamqCertCfg         cfg,
    uint t,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*   tg_book,
    threadgroup float*  red,
    threadgroup uint*   red_id
) {
    if (t == 0u) {
        if (cfg.T > 8u) {
            if (tid < 40u) extra_seeds[16u + tid] = 0;
        } else {
            if (tid < 16u) extra_seeds[8u + tid] = 0;
            if (tid < 8u) extra_seeds[32u + tid] = 0;
        }
    }
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (!(cfg.flags >> 8u) && tid < BOOK_N) tg_book[tid] = book[tid];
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
        const float raw = lamq_cert_score<HI_BITS>(xt, hi_u32, lo1_u32, scales, book, tg_book, cfg, row, lane);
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
        thresh[t] = lamq_cert_threshold(m, cfg.log_margin);
        extra_seeds[(cfg.T > 8u ? 56u : 24u) + t] = (int)mid;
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
    if (!(cfg.flags >> 8u) && tid < BOOK_N) tg_book[tid] = book[tid];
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
    const float raw = lamq_cert_score<HI_BITS>(xt, hi_u32, lo1_u32, scales, book, tg_book, cfg, row, lane);
    if (lane == 0u) {
        const float val = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
        const float nt = lamq_cert_threshold(val, cfg.log_margin) - 1e-4f;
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
    if (!(cfg.flags >> 8u) && tid < BOOK_N) tg_book[tid] = book[tid];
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
        if ((orig_surv & (1u << t)) && cand_ub[(ulong)c_idx * (T > 8u ? 16u : 8u) + t] >= tg_th[t]) {
            surv |= (1u << t);
        }
    }
    if (surv == 0u) return;

    const uint row = lamq_cert_map_row(ridx, cfg.flags, shortlist_ids);
    for (uint t = 0u; t < T; ++t) {
        if (surv & (1u << t)) {
            const float raw = lamq_cert_score<HI_BITS>(
                x_f32 + (ulong)t * K, hi_u32, lo1_u32, scales, book, tg_book, cfg, row, lane
            );
            if (lane == 0u) {
                const float val = lamq_cert_postprocess(raw, cfg.out_mult, cfg.softcap);
                if ((cfg.flags & 32u) && val < tg_th[t]) continue;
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
    threadgroup float tg_th[16];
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
    threadgroup float tg_th[16];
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
template <uint BITS, uint TT>
inline void impl_lamq_cert_affine(
    const device float4* x, const device uint* hi, const device uint* lo,
    const device half* scales, const device half* biases, device float* out,
    LamqCertCfg cfg, uint row, uint lane
) {
    if (row >= cfg.M) return;
    float acc[TT] = {};
    lamq_affine_dot<BITS, TT, false>(x, hi, lo, scales, biases, cfg, row, lane, acc);
    if (lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < TT; ++t)
            out[t * cfg.M + row] = lamq_cert_postprocess(acc[t], cfg.out_mult, cfg.softcap);
    }
}

#define DEF_CERT_AFFINE(BITS, TT) \
kernel void glimmer_cert##BITS##p1_full_t##TT##_f32( \
    const device float4* x [[buffer(0)]], const device uint* hi [[buffer(1)]], \
    const device uint* lo [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* biases [[buffer(4)]], device float* out [[buffer(6)]], \
    constant LamqCertCfg& cfg [[buffer(7)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_lamq_cert_affine<BITS, TT>(x, hi, lo, scales, biases, out, cfg, tg * 4u + sg, lane); }

DEF_CERT_AFFINE(4, 1)
DEF_CERT_AFFINE(4, 2)
DEF_CERT_AFFINE(4, 3)
DEF_CERT_AFFINE(4, 4)
DEF_CERT_AFFINE(5, 1)
DEF_CERT_AFFINE(5, 2)
DEF_CERT_AFFINE(5, 3)
DEF_CERT_AFFINE(5, 4)

// Each envelope entry bounds |bias + scale * q| on the full code interval.
// Use the same block Cauchy bound for the rounding error of both dot products.
// NAX rounds each weight to half (unit roundoff 2^-11) and accumulates in
// float. GEMV has at most ceil(K/32) lane adds followed by a SIMD reduction.
template <bool Nax>
inline float lamq_affine_radius(half radius, float envelope, uint K) {
    const float steps = Nax ? float(K) : float((K + 31u) / 32u);
    const float u = (steps + 16.f) * 0x1p-24f;
    const float error = 2.01f * (u / (1.f - u) + (Nax ? 0x1p-11f : 0.f));
    // Bound a flushed subnormal radius and both half weight conversions.
    const float floor = (Nax ? 2.f * sqrt(float(K)) + 1.f : 1.f) * 0x1p-14f;
    return 1.0001f * (float(radius) + error * sqrt(32.f * envelope) + floor);
}

template <uint TT>
inline void lamq_affine_emit(
    thread const float* mid, float rr, const device float* norm, const device float* thresh,
    device uint2* cand, device atomic_uint* meta, device float* ub,
    LamqCertCfg cfg, uint row
) {
    uint mask = 0u;
    float upper[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        if (t >= cfg.T) break;
        const float z = mid[t];
        upper[t] = lamq_cert_postprocess(fma(rr, norm[t], z), cfg.out_mult, cfg.softcap);
        if (upper[t] >= thresh[t]) {
            mask |= 1u << t;
            // Only the best coarse score in each SIMD group can tighten.
            if (z == simd_max(z) && row < 262144u) {
                const float score = lamq_cert_postprocess(z, cfg.out_mult, cfg.softcap);
                const uint q = uint(clamp((score + 256.f) * 32.f, 1.f, 16383.f));
                atomic_fetch_max_explicit(meta + 24u + t, (q << 18u) | row, memory_order_relaxed);
            }
        }
    }
    if (!mask) return;
    const uint slot = atomic_fetch_add_explicit(meta, 1u, memory_order_relaxed);
    cand[slot] = uint2(row, mask);
    #pragma unroll
    for (uint t = 0u; t < TT; ++t)
        if (mask & (1u << t)) ub[slot * (TT > 8 ? 16u : 8u) + t] = upper[t];
}

#define DEF_AFFINE_FILTER(BITS, TT) \
kernel void lamq_cert##BITS##p1_affine_filter_t##TT##_f32( \
    const device float4* x [[buffer(0)]], const device uint* hi [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* biases [[buffer(3)]], \
    const device float* thresh [[buffer(4)]], const device half* radius [[buffer(5)]], \
    const device float* norm [[buffer(6)]], device uint2* cand [[buffer(8)]], \
    device atomic_uint* meta [[buffer(9)]], device float* ub [[buffer(10)]], \
    constant LamqCertCfg& cfg [[buffer(11)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    const uint row = tg * 4u + sg; \
    if (row >= cfg.M) return; \
    float acc[TT] = {}; \
    const float peak = lamq_affine_dot<BITS, TT, true>(x, hi, nullptr, scales, biases, cfg, row, lane, acc); \
    if (!lane) lamq_affine_emit<TT>(acc, lamq_affine_radius<false>(radius[row], peak, cfg.K), \
                                    norm, thresh, cand, meta, ub, cfg, row); \
}

DEF_AFFINE_FILTER(4, 1)
DEF_AFFINE_FILTER(4, 2)
DEF_AFFINE_FILTER(4, 3)
DEF_AFFINE_FILTER(4, 4)
DEF_AFFINE_FILTER(5, 1)
DEF_AFFINE_FILTER(5, 2)
DEF_AFFINE_FILTER(5, 3)
DEF_AFFINE_FILTER(5, 4)

#if __METAL_VERSION__ >= 400
// One TG of 128 threads per 64 vocabulary rows. Both NAX halves consume
// the same unpacked tile. The filter reuses the weight tile for its epilogue.
// Gather runs the same NAX dots for seeds, coarse winners and refined rows.
// In particular, FP32 GEMV cannot reproduce the half-rounded NAX logits.
template <uint BITS, int BM, bool Filter, bool Affine, bool Gather = false>
inline void impl_lamq_nax_cert(
    const device half* x, const device uint* hi, const device uint* lo,
    const device half* scales, const device half* book, const device int* shortlist,
    device float* out, device float* thresh, const device half* radius,
    const device float* norm, device uint2* candidates, device atomic_uint* meta,
    LamqCertCfg cfg, uint tg, uint tid,
    threadgroup half* lut, threadgroup half* wbuf, threadgroup half* xbuf, device uint* ids = nullptr
) {
    const uint base = tg * 64u;
    const uint K = cfg.K;
    const uint col = tid >> 1u;
    uint count = cfg.M;
    if constexpr (Gather) {
        count = cfg.aux == 0u ? min(64u, cfg.M) : cfg.aux == 1u ? cfg.T :
                atomic_load_explicit(meta + 2u, memory_order_relaxed);
    }
    auto row_id = [&](uint index) {
        if constexpr (Gather) {
            return cfg.aux == 1u ? (atomic_load_explicit(meta + 24u + index, memory_order_relaxed) & 0x3ffffu)
                                 : uint(shortlist[index]);
        }
        return lamq_cert_map_row(index, cfg.flags, shortlist);
    };
    const uint row = row_id(min(base + col, count - 1u));
    if constexpr (Filter && !Affine) {
        if (tid < (1u << BITS))
            lut[tid] = half(0.5f * (float(book[tid * 2u]) + float(book[tid * 2u + 1u])));
    } else if constexpr (!Affine) {
        if (tid < (2u << BITS)) lut[tid] = book[tid];
    }
    if constexpr (!Affine) threadgroup_barrier(mem_flags::mem_threadgroup);

    using XE = extents<int, 32, BM>;
    using WE = extents<int, 32, 64>;
    using XT = tensor<threadgroup half, XE, tensor_inline>;
    using WT = tensor<threadgroup half, WE, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<XT, WT, float>();
    #pragma unroll
    for (ushort i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    using XV = conditional_t<BM == 16, uint4, uint2>;
    constexpr uint stride = 128 / BM;
    const uint xt = min(tid / stride, cfg.T - 1u);
    const device XV* xp = (const device XV*)(x + xt * K) + tid % stride;
    const uint i0 = row * (K >> 5u) + (tid & 1u);
    const device uint* hptr = hi + (ulong)i0 * BITS;
    const array<int64_t, 2> str{1, 64};
    auto multiply = [&](uint slot) {
        threadgroup half* a = xbuf + slot * (BM * 64u);
        threadgroup half* b = wbuf + slot * (64u * 64u);
        XT x0(a, XE(), str), x1(a + 32, XE(), str);
        WT w0(b, WE(), str), w1(b + 32, WE(), str);
        op.run(x0, w0, D);
        op.run(x1, w1, D);
    };
    float envelope = 0.f;
    uint slot = 0u;
    auto stage = [&](uint k, uint4 h, uint h4) {
        const uint i = i0 + (k >> 5u);
        const uint l = Filter ? 0u : lo[i];
        const XV a = xp[(k >> 6u) * stride];
        float s = 1.0f, b = 0.0f;
        if constexpr (Affine) {
            const uint groups = lamq_affine_groups(cfg);
            if (groups == 2u) {
                // The two lanes of a 64-column group fetch one parameter each.
                const bool odd = tid & 1u;
                const float v = lamq_cert_param(odd ? book : scales, i >> 1u,
                                                cfg.flags & (odd ? 16u : 8u));
                const float other = simd_shuffle_xor(v, 1u);
                s = odd ? other : v;
                b = odd ? v : other;
            } else {
                s = lamq_cert_param(scales, i / groups, cfg.flags & 8u);
                b = lamq_cert_param(book, i / groups, cfg.flags & 16u);
            }
            if constexpr (Filter) {
                const float peak = max(abs(b), abs(fma(s, float((2u << BITS) - 1u), b)));
                envelope = fma(peak, peak, envelope);
                b = fma(0.5f, s, b);
            }
            // Stage the next affine tile while NAX consumes the previous one.
            if (k) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                multiply(slot);
                slot ^= 1u;
            }
        }
        ((threadgroup XV*)xbuf)[slot * 128u + tid] = a;
        threadgroup half4* dst = (threadgroup half4*)(wbuf + slot * 4096u + tid * 32u);
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            uint4 v = lamq_cert_unpack4<BITS>(h, h4, l, g);
            if constexpr (Filter && !Affine) v >>= 1u;
            if constexpr (Affine) dst[g] = half4(fma(float4(v), s, b));
            else dst[g] = half4(lut[v.x], lut[v.y], lut[v.z], lut[v.w]);
        }
        if constexpr (!Affine) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            multiply(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    };
    uint k = 0u;
    if constexpr (Affine && BITS == 5u && !Gather) {
        // A lane pair reads 40 bytes per tile. Issue four consecutive
        // reads per row before the first barrier, then unpack in K order.
        for (; k + 256u <= K; k += 256u) {
            uint4 words[4];
            uint last[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const device uint* p = hptr + ((k >> 5u) + 2u * j) * BITS;
                words[j] = uint4(p[0], p[1], p[2], p[3]);
                last[j] = p[4];
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) stage(k + 64u * j, words[j], last[j]);
        }
    }
    for (; k < K; k += 64u) {
        const device uint* p = hptr + (k >> 5u) * BITS;
        if constexpr (BITS == 4u) stage(k, *(const device uint4*)p, 0u);
        else stage(k, uint4(p[0], p[1], p[2], p[3]), p[4]);
    }
    if constexpr (Affine) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply(slot);
        if constexpr (Gather || Filter) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* peaks = (threadgroup float*)xbuf;
    if constexpr (Affine && Filter) {
        envelope += simd_shuffle_xor(envelope, 1u);
        if (!(tid & 1u)) peaks[col] = envelope;
    }
    threadgroup float* coarse = (threadgroup float*)wbuf;
    #pragma unroll
    for (ushort i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint c = idx[0], t = idx[1];
            if constexpr (Gather) {
                if (base + c >= count || t >= cfg.T) continue;
                const float z = Affine ? D[i] : D[i] * float(scales[row_id(base + c)]);
                if (cfg.aux < 2u) {
                    coarse[c * BM + t] = z;
                } else {
                    const float v = lamq_cert_postprocess(z, cfg.out_mult, cfg.softcap);
                    if (v >= thresh[t]) {
                        const uint j = atomic_fetch_add_explicit(meta + 8u + t, 1u, memory_order_relaxed);
                        out[t * cfg.M + j] = v;
                        ids[t * cfg.M + j] = uint(shortlist[base + c]);
                    }
                }
            } else if constexpr (Filter) {
                coarse[c * BM + t] = D[i];
            } else if (t < cfg.T && base + c < cfg.M) {
                const float s = Affine ? 1.0f : float(scales[row_id(base + c)]);
                out[t * cfg.M + base + c] = lamq_cert_postprocess(D[i] * s, cfg.out_mult, cfg.softcap);
            }
        }
    }
    if constexpr (Gather) {
        if (cfg.aux >= 2u) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= cfg.T) return;
        uint winner = 0u;
        for (uint c = 1u; c < count; ++c)
            if (coarse[c * BM + tid] > coarse[winner * BM + tid]) winner = c;
        const float score = lamq_cert_postprocess(coarse[winner * BM + tid], cfg.out_mult, cfg.softcap);
        const float lower = lamq_cert_threshold(score, cfg.log_margin);
        if (cfg.aux == 0u || lower > thresh[tid]) {
            thresh[tid] = lower;
            atomic_store_explicit(meta + (BM == 16 ? 40u : 16u) + tid, row_id(winner), memory_order_relaxed);
        }
    } else if constexpr (Filter && Affine) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 64u || base + tid >= cfg.M) return;
        float mid[BM];
        #pragma unroll
        for (uint t = 0u; t < BM; ++t) mid[t] = coarse[tid * BM + t];
        const float rr = lamq_affine_radius<true>(radius[base + tid], peaks[tid], K);
        lamq_affine_emit<BM>(mid, rr, norm, thresh, candidates, meta, out, cfg, base + tid);
    } else if constexpr (Filter) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 64u || base + tid >= cfg.M) return;
        const uint r = lamq_cert_map_row(base + tid, cfg.flags, shortlist);
        const float sc = float(scales[r]);
        const float rr = float(radius[r]) + 2e-3f;
        uint mask = 0u;
        float ub[BM];
        #pragma unroll
        for (uint t = 0u; t < BM; ++t) {
            if (t < cfg.T) {
                const float z = coarse[tid * BM + t] * sc;
                ub[t] = lamq_cert_postprocess(z + rr * norm[t] + 5e-2f, cfg.out_mult, cfg.softcap);
                if (ub[t] >= thresh[t]) {
                    mask |= 1u << t;
                    if (r < 262144u) {
                        const float score = lamq_cert_postprocess(z, cfg.out_mult, cfg.softcap);
                        const uint q = uint(clamp((score + 256.0f) * 32.0f, 1.0f, 16383.0f));
                        atomic_fetch_max_explicit(meta + 24u + t, (q << 18u) | r, memory_order_relaxed);
                    }
                }
            }
        }
        if (mask == 0u) return;
        const uint slot = atomic_fetch_add_explicit(meta, 1u, memory_order_relaxed);
        if (slot >= cfg.aux) {
            atomic_store_explicit(meta + 1u, 1u, memory_order_relaxed);
            return;
        }
        candidates[slot] = uint2(base + tid, mask);
        #pragma unroll
        for (uint t = 0u; t < BM; ++t)
            if (t < cfg.T) out[slot * BM + t] = ub[t];
    }
}

#define DEF_CERT_NAX_FULL(BITS, BM, MODE, AFF) \
kernel void lamq_nax##BM##_cert##BITS##p1_##MODE##_f32( \
    const device half* x [[buffer(0)]], const device uint* hi [[buffer(1)]], \
    const device uint* lo [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* book [[buffer(4)]], const device int* shortlist [[buffer(5)]], \
    device float* out [[buffer(6)]], constant LamqCertCfg& cfg [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]] \
) { \
    threadgroup half lut[2u << BITS], w[(AFF ? 2u : 1u) * 64u * 64u], xt[(AFF ? 2u : 1u) * BM * 64u]; \
    impl_lamq_nax_cert<BITS, BM, false, AFF>(x, hi, lo, scales, book, shortlist, out, \
         nullptr, nullptr, nullptr, nullptr, nullptr, cfg, tg, tid, lut, w, xt); \
}

#define DEF_CERT_NAX_FILTER(BITS, BM, MODE, AFF) \
kernel void lamq_nax##BM##_cert##BITS##p1_##MODE##_f32( \
    const device half* x [[buffer(0)]], const device uint* hi [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]], \
    device float* thresh [[buffer(4)]], const device half* radius [[buffer(5)]], \
    const device float* norm [[buffer(6)]], const device int* shortlist [[buffer(7)]], \
    device uint2* cand [[buffer(8)]], device atomic_uint* meta [[buffer(9)]], \
    device float* ub [[buffer(10)]], constant LamqCertCfg& cfg [[buffer(11)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]] \
) { \
    threadgroup half lut[1u << BITS], w[(AFF ? 2u : 1u) * 64u * 64u], xt[(AFF ? 2u : 1u) * BM * 64u]; \
    impl_lamq_nax_cert<BITS, BM, true, AFF>(x, hi, nullptr, scales, book, shortlist, ub, \
        thresh, radius, norm, cand, meta, cfg, tg, tid, lut, w, xt); \
}

// A row surviving for several tokens needs only one NAX gather. Reserve a
// threadgroup for every 64 unique rows directly in the indirect command.
kernel void lamq_cert_affine_compact(
    const device uint2* cand [[buffer(0)]], const device float* ub [[buffer(1)]],
    const device float* thresh [[buffer(2)]], device atomic_uint* meta [[buffer(3)]],
    device uint* rows [[buffer(4)]], constant LamqCertCfg& cfg [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= atomic_load_explicit(meta, memory_order_relaxed)) return;
    const uint2 item = cand[i];
    for (uint mask = item.y; mask; mask &= mask - 1u) {
        const uint t = ctz(mask);
        if (ub[i * (cfg.T > 8u ? 16u : 8u) + t] >= thresh[t]) {
            const uint j = atomic_fetch_add_explicit(meta + 2u, 1u, memory_order_relaxed);
            rows[j] = item.x;
            if (!(j & 63u)) atomic_fetch_add_explicit(meta + 4u, 1u, memory_order_relaxed);
            break;
        }
    }
}

#define DEF_CERT_NAX_GATHER(BITS, BM, MODE, AFF) \
kernel void lamq_nax##BM##_cert##BITS##p1_##MODE##_f32( \
    const device half* x [[buffer(0)]], const device uint* hi [[buffer(1)]], \
    const device uint* lo [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* book [[buffer(4)]], const device int* rows [[buffer(5)]], \
    device float* out [[buffer(6)]], constant LamqCertCfg& cfg [[buffer(7)]], \
    device float* thresh [[buffer(8)]], device atomic_uint* meta [[buffer(9)]], \
    device uint* ids [[buffer(10)]], uint tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_position_in_threadgroup]] \
) { \
    threadgroup half lut[2u << BITS], w[(AFF ? 2u : 1u) * 64u * 64u], xt[(AFF ? 2u : 1u) * BM * 64u]; \
    impl_lamq_nax_cert<BITS, BM, false, AFF, true>(x, hi, lo, scales, book, rows, out, \
        thresh, nullptr, nullptr, nullptr, meta, cfg, tg, tid, lut, w, xt, ids); \
}

#define DEF_CERT_NAX(BITS, BM) \
DEF_CERT_NAX_FULL(BITS, BM, full, false) \
DEF_CERT_NAX_FULL(BITS, BM, affine, true) \
DEF_CERT_NAX_FILTER(BITS, BM, filter, false) \
DEF_CERT_NAX_FILTER(BITS, BM, affine_filter, true) \
DEF_CERT_NAX_GATHER(BITS, BM, gather, false) \
DEF_CERT_NAX_GATHER(BITS, BM, affine_gather, true)

DEF_CERT_NAX(4, 8)
DEF_CERT_NAX(5, 8)
DEF_CERT_NAX(4, 16)
DEF_CERT_NAX(5, 16)
#endif
