#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Common Apple Silicon Metal 4 Decode Primitives
// Zero-tg_x SRAM, FP32 Accumulators, Static-T Template Instantiations (T=1..8)
// ============================================================================
// Convention: 4 simdgroups x 32 lanes = 128 threads/TG, 2 rows/simdgroup = 8 rows/TG.
// Quantized layouts match MLX `mx.quantize(..., group_size=64, bits={4,6,8})`
// and `BF12Matrix` bit-for-bit -> zero-copy MLX weight wrapping with 0 B extra RAM.

struct Dims4 {
    uint T;
    uint M;
    uint K;
    uint aux;
};

// ----------------------------------------------------------------------------
// 1. Q8_G64 (group_size=64, bits=8): 16 uint32 words/group, bf16 scale + bias
// ----------------------------------------------------------------------------
template <uint TT>
inline void impl_q8_g64(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = K >> 2u;
    const uint gpr = K >> 6u;

    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = has1 ? (sc0 + gpr) : sc0;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = has1 ? (bi0 + gpr) : bi0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    const uint lg = lane >> 4u;
    const uint lw = lane & 15u;
    for (uint col = 0u; col < K; col += 128u) {
        const uint c = col + lane * 4u;
        if (c < K) {
            const uint g = (col >> 6u) + lg;
            const uint wi = (g << 4u) + lw;
            const uint p0 = w0[wi];
            const float s0 = (float)sc0[g];
            const float b0 = (float)bi0[g];
            const float4 q0 = float4((float)(p0 & 255u), (float)((p0 >> 8u) & 255u),
                                     (float)((p0 >> 16u) & 255u), (float)(p0 >> 24u));
            float4 q1 = float4(0.0f);
            float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                const uint p1 = w1[wi];
                s1 = (float)sc1[g];
                b1 = (float)bi1[g];
                q1 = float4((float)(p1 & 255u), (float)((p1 >> 8u) & 255u),
                            (float)((p1 >> 16u) & 255u), (float)(p1 >> 24u));
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * K + c));
                const float xs = (xv.x + xv.y) + (xv.z + xv.w);
                a0[t] += fma(dot(q0, xv), s0, xs * b0);
                if (has1) a1[t] += fma(dot(q1, xv), s1, xs * b1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
        }
    }
}

#define DEF_Q8_KERNEL(TT) \
kernel void lamq_q8_g64_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q8_g64<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q8_KERNEL(1)
DEF_Q8_KERNEL(2)
DEF_Q8_KERNEL(3)
DEF_Q8_KERNEL(4)
DEF_Q8_KERNEL(5)
DEF_Q8_KERNEL(6)
DEF_Q8_KERNEL(7)
DEF_Q8_KERNEL(8)

// Large-K (K % 512 == 0, e.g., HC dn_q8 [260, 8192]) Q8_G64 GEMV/GEMM:
// 4 SGs x 1 row = 4 rows/TG (65 TGs for M=260, eliminates 10-core wave-4 tail!),
// coalesced uint4 loads (16 weights/lane), factored s*dot(q,x) + b*xsum, ZERO spills!
template <uint TT>
inline void impl_q8_g64_widek(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint rr = tg_id * 4u + sg;
    if (rr >= M) return;
    const uint wpr = K >> 2u;
    const uint gpr = K >> 6u;
    const device uint4* wp = (const device uint4*)(wq + (ulong)rr * wpr);
    const device bfloat* scp = scales + (ulong)rr * gpr;
    const device bfloat* bip = biases + (ulong)rr * gpr;

    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        const uint g = c >> 6u;
        const uint4 p = wp[c >> 4u];
        const float s = (float)scp[g];
        const float b = (float)bip[g];
        const float4 q0 = float4((float)(p.x & 255u), (float)((p.x >> 8u) & 255u), (float)((p.x >> 16u) & 255u), (float)(p.x >> 24u));
        const float4 q1 = float4((float)(p.y & 255u), (float)((p.y >> 8u) & 255u), (float)((p.y >> 16u) & 255u), (float)(p.y >> 24u));
        const float4 q2 = float4((float)(p.z & 255u), (float)((p.z >> 8u) & 255u), (float)((p.z >> 16u) & 255u), (float)(p.z >> 24u));
        const float4 q3 = float4((float)(p.w & 255u), (float)((p.w >> 8u) & 255u), (float)((p.w >> 16u) & 255u), (float)(p.w >> 24u));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            acc[t] += fma(dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), s, xsum * b);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float ss = simd_sum(acc[t]);
        if (lane == 0u) y[(ulong)t * M + rr] = (bfloat)ss;
    }
}

#define DEF_Q8_SPLITK_KERNEL(TT) \
kernel void lamq_q8_g64_sk_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q8_g64_widek<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q8_SPLITK_KERNEL(1)
DEF_Q8_SPLITK_KERNEL(2)
DEF_Q8_SPLITK_KERNEL(3)
DEF_Q8_SPLITK_KERNEL(4)
DEF_Q8_SPLITK_KERNEL(5)
DEF_Q8_SPLITK_KERNEL(6)
DEF_Q8_SPLITK_KERNEL(7)
DEF_Q8_SPLITK_KERNEL(8)

// ----------------------------------------------------------------------------
// 2. Q6_G64 (group_size=64, bits=6): 12 uint32 words/group (3 words/16 weights)
// Factored s*dot(q,x) + b*xsum, single-pass over x for ALL T=1..8, zero spills!
// ----------------------------------------------------------------------------
inline void unpack_q6_16_raw(
    uint u0, uint u1, uint u2,
    thread float4 &q0, thread float4 &q1, thread float4 &q2, thread float4 &q3
) {
    q0 = float4((float)(u0 & 63u), (float)((u0 >> 6u) & 63u), (float)((u0 >> 12u) & 63u), (float)((u0 >> 18u) & 63u));
    const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    q1 = float4((float)(c4 & 63u), (float)((c4 >> 6u) & 63u), (float)((c4 >> 12u) & 63u), (float)((c4 >> 18u) & 63u));
    const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    q2 = float4((float)(c8 & 63u), (float)((c8 >> 6u) & 63u), (float)((c8 >> 12u) & 63u), (float)((c8 >> 18u) & 63u));
    const uint c12 = u2 >> 8u;
    q3 = float4((float)(c12 & 63u), (float)((c12 >> 6u) & 63u), (float)((c12 >> 12u) & 63u), (float)((c12 >> 18u) & 63u));
}

inline float q6_dot16_raw(uint u0, uint u1, uint u2, float4 x0, float4 x1, float4 x2, float4 x3) {
    float d = dot(float4((float)(u0 & 63u), (float)((u0 >> 6u) & 63u), (float)((u0 >> 12u) & 63u), (float)((u0 >> 18u) & 63u)), x0);
    const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    d += dot(float4((float)(c4 & 63u), (float)((c4 >> 6u) & 63u), (float)((c4 >> 12u) & 63u), (float)((c4 >> 18u) & 63u)), x1);
    const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    d += dot(float4((float)(c8 & 63u), (float)((c8 >> 6u) & 63u), (float)((c8 >> 12u) & 63u), (float)((c8 >> 18u) & 63u)), x2);
    const uint c12 = u2 >> 8u;
    d += dot(float4((float)(c12 & 63u), (float)((c12 >> 6u) & 63u), (float)((c12 >> 12u) & 63u), (float)((c12 >> 18u) & 63u)), x3);
    return d;
}

template <uint TT>
inline void impl_q6_g64(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = (K * 3u) >> 4u;
    const uint gpr = K >> 6u;

    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = has1 ? (sc0 + gpr) : sc0;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = has1 ? (bi0 + gpr) : bi0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = (c >> 4u) * 3u;
            if (TT <= 2u) {
                // Cache x[0..1] in registers and reuse across both rows (halves x loads, 0 spills!)
                float4 x0[TT], x1[TT], x2[TT], x3[TT];
                float xsum[TT];
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                    x0[t] = float4(xp[0]); x1[t] = float4(xp[1]); x2[t] = float4(xp[2]); x3[t] = float4(xp[3]);
                    const float4 xs = (x0[t] + x1[t]) + (x2[t] + x3[t]);
                    xsum[t] = (xs.x + xs.y) + (xs.z + xs.w);
                }
                {
                    float4 q0, q1, q2, q3;
                    unpack_q6_16_raw(w0[wi], w0[wi + 1u], w0[wi + 2u], q0, q1, q2, q3);
                    const float s0 = (float)sc0[g], b0 = (float)bi0[g];
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) {
                        a0[t] += fma(dot(q0, x0[t]) + dot(q1, x1[t]) + dot(q2, x2[t]) + dot(q3, x3[t]), s0, xsum[t] * b0);
                    }
                }
                if (has1) {
                    float4 q0, q1, q2, q3;
                    unpack_q6_16_raw(w1[wi], w1[wi + 1u], w1[wi + 2u], q0, q1, q2, q3);
                    const float s1 = (float)sc1[g], b1 = (float)bi1[g];
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) {
                        a1[t] += fma(dot(q0, x0[t]) + dot(q1, x1[t]) + dot(q2, x2[t]) + dot(q3, x3[t]), s1, xsum[t] * b1);
                    }
                }
            } else if (TT <= 6u) {
                // T=3..6: unpack q0..q3 once per row, single-pass stream over x[t] from L1!
                float4 q0, q1, q2, q3;
                unpack_q6_16_raw(w0[wi], w0[wi + 1u], w0[wi + 2u], q0, q1, q2, q3);
                const float s0 = (float)sc0[g], b0 = (float)bi0[g];
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    a0[t] += fma(dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), s0, xsum * b0);
                }
                if (has1) {
                    unpack_q6_16_raw(w1[wi], w1[wi + 1u], w1[wi + 2u], q0, q1, q2, q3);
                    const float s1 = (float)sc1[g], b1 = (float)bi1[g];
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) {
                        const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                        const float4 xs = (x0 + x1) + (x2 + x3);
                        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                        a1[t] += fma(dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), s1, xsum * b1);
                    }
                }
            } else {
                // T=7..8: keep only 3 packed uints live per row (zero register spills!) AND single-pass x load!
                const uint u0 = w0[wi], u1 = w0[wi + 1u], u2 = w0[wi + 2u];
                const float s0 = (float)sc0[g], b0 = (float)bi0[g];
                const uint p0 = has1 ? w1[wi] : 0u;
                const uint p1 = has1 ? w1[wi + 1u] : 0u;
                const uint p2 = has1 ? w1[wi + 2u] : 0u;
                const float s1 = has1 ? (float)sc1[g] : 0.0f;
                const float b1 = has1 ? (float)bi1[g] : 0.0f;
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    a0[t] += fma(q6_dot16_raw(u0, u1, u2, x0, x1, x2, x3), s0, xsum * b0);
                    if (has1) a1[t] += fma(q6_dot16_raw(p0, p1, p2, x0, x1, x2, x3), s1, xsum * b1);
                }
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
        }
    }
}

#define DEF_Q6_KERNEL(TT) \
kernel void lamq_q6_g64_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q6_g64<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q6_KERNEL(1)
DEF_Q6_KERNEL(2)
DEF_Q6_KERNEL(3)
DEF_Q6_KERNEL(4)
DEF_Q6_KERNEL(5)
DEF_Q6_KERNEL(6)
DEF_Q6_KERNEL(7)
DEF_Q6_KERNEL(8)

// ----------------------------------------------------------------------------
// 3. Q4_G64 (group_size=64, bits=4): 8 uint32 words/group (1 word/8 weights)
// ----------------------------------------------------------------------------
template <uint TT>
inline void impl_q4_g64(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = K >> 3u;
    const uint gpr = K >> 6u;

    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = has1 ? (sc0 + gpr) : sc0;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = has1 ? (bi0 + gpr) : bi0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 256u) {
        const uint c = col + lane * 8u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = c >> 3u;
            const uint p0 = w0[wi];
            const float s0 = (float)sc0[g], b0 = (float)bi0[g];
            const float4 q0a = float4((float)(p0 & 15u), (float)((p0 >> 4u) & 15u), (float)((p0 >> 8u) & 15u), (float)((p0 >> 12u) & 15u));
            const float4 q0b = float4((float)((p0 >> 16u) & 15u), (float)((p0 >> 20u) & 15u), (float)((p0 >> 24u) & 15u), (float)(p0 >> 28u));
            float4 q1a = float4(0.0f), q1b = float4(0.0f);
            float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                const uint p1 = w1[wi];
                s1 = (float)sc1[g]; b1 = (float)bi1[g];
                q1a = float4((float)(p1 & 15u), (float)((p1 >> 4u) & 15u), (float)((p1 >> 8u) & 15u), (float)((p1 >> 12u) & 15u));
                q1b = float4((float)((p1 >> 16u) & 15u), (float)((p1 >> 20u) & 15u), (float)((p1 >> 24u) & 15u), (float)(p1 >> 28u));
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
                const float4 xs = x0 + x1;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[t] += fma(dot(q0a, x0) + dot(q0b, x1), s0, xsum * b0);
                if (has1) a1[t] += fma(dot(q1a, x0) + dot(q1b, x1), s1, xsum * b1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
        }
    }
}

#define DEF_Q4_KERNEL(TT) \
kernel void lamq_q4_g64_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q4_g64<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q4_KERNEL(1)
DEF_Q4_KERNEL(2)
DEF_Q4_KERNEL(3)
DEF_Q4_KERNEL(4)
DEF_Q4_KERNEL(5)
DEF_Q4_KERNEL(6)
DEF_Q4_KERNEL(7)
DEF_Q4_KERNEL(8)

// Wide-K (K % 512 == 0) Q4_G64 GEMV/GEMM: coalesced uint2 loads (16 weights/lane, col += 512), 4 SGs x 2 rows = 8 rows/TG.
template <uint TT>
inline void impl_q4_g64_widek(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint w2pr = K >> 4u;
    const uint gpr = K >> 6u;

    const device uint2* w0 = (const device uint2*)wq + (ulong)r0 * w2pr;
    const device uint2* w1 = has1 ? (w0 + w2pr) : w0;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = has1 ? (sc0 + gpr) : sc0;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = has1 ? (bi0 + gpr) : bi0;

    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        const uint g = c >> 6u;
        const uint wi = c >> 4u;
        const uint2 p0 = w0[wi];
        const float s0 = (float)sc0[g], b0 = (float)bi0[g];
        const float4 q0a = float4((float)(p0.x & 15u), (float)((p0.x >> 4u) & 15u), (float)((p0.x >> 8u) & 15u), (float)((p0.x >> 12u) & 15u));
        const float4 q0b = float4((float)((p0.x >> 16u) & 15u), (float)((p0.x >> 20u) & 15u), (float)((p0.x >> 24u) & 15u), (float)(p0.x >> 28u));
        const float4 q0c = float4((float)(p0.y & 15u), (float)((p0.y >> 4u) & 15u), (float)((p0.y >> 8u) & 15u), (float)((p0.y >> 12u) & 15u));
        const float4 q0d = float4((float)((p0.y >> 16u) & 15u), (float)((p0.y >> 20u) & 15u), (float)((p0.y >> 24u) & 15u), (float)(p0.y >> 28u));

        uint2 p1 = uint2(0u);
        float s1 = 0.0f, b1 = 0.0f;
        if (has1) { p1 = w1[wi]; s1 = (float)sc1[g]; b1 = (float)bi1[g]; }
        const float4 q1a = float4((float)(p1.x & 15u), (float)((p1.x >> 4u) & 15u), (float)((p1.x >> 8u) & 15u), (float)((p1.x >> 12u) & 15u));
        const float4 q1b = float4((float)((p1.x >> 16u) & 15u), (float)((p1.x >> 20u) & 15u), (float)((p1.x >> 24u) & 15u), (float)(p1.x >> 28u));
        const float4 q1c = float4((float)(p1.y & 15u), (float)((p1.y >> 4u) & 15u), (float)((p1.y >> 8u) & 15u), (float)((p1.y >> 12u) & 15u));
        const float4 q1d = float4((float)((p1.y >> 16u) & 15u), (float)((p1.y >> 20u) & 15u), (float)((p1.y >> 24u) & 15u), (float)(p1.y >> 28u));

        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            a0[t] += fma(dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3), s0, xsum * b0);
            if (has1) a1[t] += fma(dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3), s1, xsum * b1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
        }
    }
}

#define DEF_Q4_WIDEK_KERNEL(TT) \
kernel void lamq_q4_g64_wk_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q4_g64_widek<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q4_WIDEK_KERNEL(1)
DEF_Q4_WIDEK_KERNEL(2)
DEF_Q4_WIDEK_KERNEL(3)
DEF_Q4_WIDEK_KERNEL(4)
DEF_Q4_WIDEK_KERNEL(5)
DEF_Q4_WIDEK_KERNEL(6)
DEF_Q4_WIDEK_KERNEL(7)
DEF_Q4_WIDEK_KERNEL(8)

// ----------------------------------------------------------------------------
// 4. Dense BF16 GEMV/GEMM (T=1..8) -> BF16
// ----------------------------------------------------------------------------
template <uint TT>
inline void impl_bf16_dense(
    const device bfloat* x,
    const device bfloat* w,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const device bfloat* w0 = w + (ulong)r0 * K;
    const device bfloat* w1 = has1 ? (w0 + K) : w0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint c = lane * 4u; c < K; c += 128u) {
        const float4 v0 = float4(*(const device bfloat4*)(w0 + c));
        float4 v1 = float4(0.0f);
        if (has1) v1 = float4(*(const device bfloat4*)(w1 + c));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * K + c));
            a0[t] += dot(v0, xv);
            if (has1) a1[t] += dot(v1, xv);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
        }
    }
}

#define DEF_BF16_KERNEL(TT) \
kernel void lamq_bf16_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]], \
    device bfloat* y [[buffer(2)]], constant Dims4& d [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_bf16_dense<TT>(x, w, y, d.M, d.K, tg_id, sg, lane); }

DEF_BF16_KERNEL(1)
DEF_BF16_KERNEL(2)
DEF_BF16_KERNEL(3)
DEF_BF16_KERNEL(4)
DEF_BF16_KERNEL(5)
DEF_BF16_KERNEL(6)
DEF_BF16_KERNEL(7)
DEF_BF16_KERNEL(8)

// Dense BF16 input x FP16 weight -> FP32 output (used for LM head special-token bucket 0)
template <uint TT>
inline void impl_fp16_lm(
    const device bfloat* x,
    const device half*   w,
    device float*        y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const device half* w0 = w + (ulong)r0 * K;
    const device half* w1 = has1 ? (w0 + K) : w0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint c = lane * 4u; c < K; c += 128u) {
        const float4 v0 = float4(*(const device half4*)(w0 + c));
        float4 v1 = float4(0.0f);
        if (has1) v1 = float4(*(const device half4*)(w1 + c));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * K + c));
            a0[t] += dot(v0, xv);
            if (has1) a1[t] += dot(v1, xv);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_FP16LM_KERNEL(TT) \
kernel void lamq_fp16_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device half* w [[buffer(1)]], \
    device float* y [[buffer(2)]], constant Dims4& d [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_fp16_lm<TT>(x, w, y, d.M, d.K, tg_id, sg, lane); }

DEF_FP16LM_KERNEL(1)
DEF_FP16LM_KERNEL(2)
DEF_FP16LM_KERNEL(3)
DEF_FP16LM_KERNEL(4)
DEF_FP16LM_KERNEL(5)
DEF_FP16LM_KERNEL(6)
DEF_FP16LM_KERNEL(7)
DEF_FP16LM_KERNEL(8)

// Dense BF16 input x BF16 weight -> FP32 output (LM head bucket 0 on Qwen4 11.8GB/14.0GB)
template <uint TT>
inline void impl_bf16_lm(
    const device bfloat* x,
    const device bfloat* w,
    device float*        y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const device bfloat* w0 = w + (ulong)r0 * K;
    const device bfloat* w1 = has1 ? (w0 + K) : w0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint c = lane * 4u; c < K; c += 128u) {
        const float4 v0 = float4(*(const device bfloat4*)(w0 + c));
        float4 v1 = float4(0.0f);
        if (has1) v1 = float4(*(const device bfloat4*)(w1 + c));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * K + c));
            a0[t] += dot(v0, xv);
            if (has1) a1[t] += dot(v1, xv);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_BF16LM_KERNEL(TT) \
kernel void lamq_bf16_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]], \
    device float* y [[buffer(2)]], constant Dims4& d [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_bf16_lm<TT>(x, w, y, d.M, d.K, tg_id, sg, lane); }

DEF_BF16LM_KERNEL(1)
DEF_BF16LM_KERNEL(2)
DEF_BF16LM_KERNEL(3)
DEF_BF16LM_KERNEL(4)
DEF_BF16LM_KERNEL(5)
DEF_BF16LM_KERNEL(6)
DEF_BF16LM_KERNEL(7)
DEF_BF16LM_KERNEL(8)

// Dense BF16 input x FP16 weight -> BF16 output (for FP16 dense linears)
template <uint TT>
inline void impl_fp16_to_bf16(
    const device bfloat* x,
    const device half*   w,
    device bfloat*       y,
    uint M,
    uint K,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const device half* w0 = w + (ulong)r0 * K;
    const device half* w1 = has1 ? (w0 + K) : w0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint c = lane * 4u; c < K; c += 128u) {
        const float4 v0 = float4(*(const device half4*)(w0 + c));
        float4 v1 = float4(0.0f);
        if (has1) v1 = float4(*(const device half4*)(w1 + c));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * K + c));
            a0[t] += dot(v0, xv);
            if (has1) a1[t] += dot(v1, xv);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
        }
    }
}

#define DEF_FP16BF16_KERNEL(TT) \
kernel void lamq_fp16_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device half* w [[buffer(1)]], \
    device bfloat* y [[buffer(2)]], constant Dims4& d [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_fp16_to_bf16<TT>(x, w, y, d.M, d.K, tg_id, sg, lane); }

DEF_FP16BF16_KERNEL(1)
DEF_FP16BF16_KERNEL(2)
DEF_FP16BF16_KERNEL(3)
DEF_FP16BF16_KERNEL(4)
DEF_FP16BF16_KERNEL(5)
DEF_FP16BF16_KERNEL(6)
DEF_FP16BF16_KERNEL(7)
DEF_FP16BF16_KERNEL(8)

// ----------------------------------------------------------------------------
// 5. BF12-Exact (--swift): bit-exact 2-adic 12-bit + CSR escape GEMV/GEMM (T=1..8)
// ----------------------------------------------------------------------------
inline float bf12_dec(uint sm_b, uint code, uint e_base) {
    const uint u = (code < 15u)
        ? ((((sm_b & 0x80u) << 8u) | ((e_base + code) << 7u) | (sm_b & 0x7Fu)) << 16u)
        : 0u;
    return as_type<float>(u);
}

template <uint TT>
inline void impl_bf12_exact(
    const device bfloat* x,
    const device uint*   sm,
    const device uint*   c4,
    const device uint*   esc,
    const device uint*   row_ptr,
    device bfloat*       y,
    uint M,
    uint K,
    uint e_base,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint k4 = K >> 2u;
    const uint k8 = K >> 3u;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = lane * 8u; col < K; col += 256u) {
        const uint col4 = col >> 2u;
        const uint col8 = col >> 3u;

        const uint2 sm0 = *(const device uint2*)(sm + (ulong)r0 * k4 + col4);
        const uint cc0 = c4[(ulong)r0 * k8 + col8];
        const float4 w0a = float4(
            bf12_dec(sm0.x & 0xFFu, cc0 & 15u, e_base),
            bf12_dec((sm0.x >> 8u) & 0xFFu, (cc0 >> 4u) & 15u, e_base),
            bf12_dec((sm0.x >> 16u) & 0xFFu, (cc0 >> 8u) & 15u, e_base),
            bf12_dec(sm0.x >> 24u, (cc0 >> 12u) & 15u, e_base)
        );
        const float4 w0b = float4(
            bf12_dec(sm0.y & 0xFFu, (cc0 >> 16u) & 15u, e_base),
            bf12_dec((sm0.y >> 8u) & 0xFFu, (cc0 >> 20u) & 15u, e_base),
            bf12_dec((sm0.y >> 16u) & 0xFFu, (cc0 >> 24u) & 15u, e_base),
            bf12_dec(sm0.y >> 24u, cc0 >> 28u, e_base)
        );

        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has1) {
            const uint2 sm1 = *(const device uint2*)(sm + (ulong)(r0 + 1u) * k4 + col4);
            const uint cc1 = c4[(ulong)(r0 + 1u) * k8 + col8];
            w1a = float4(
                bf12_dec(sm1.x & 0xFFu, cc1 & 15u, e_base),
                bf12_dec((sm1.x >> 8u) & 0xFFu, (cc1 >> 4u) & 15u, e_base),
                bf12_dec((sm1.x >> 16u) & 0xFFu, (cc1 >> 8u) & 15u, e_base),
                bf12_dec(sm1.x >> 24u, (cc1 >> 12u) & 15u, e_base)
            );
            w1b = float4(
                bf12_dec(sm1.y & 0xFFu, (cc1 >> 16u) & 15u, e_base),
                bf12_dec((sm1.y >> 8u) & 0xFFu, (cc1 >> 20u) & 15u, e_base),
                bf12_dec((sm1.y >> 16u) & 0xFFu, (cc1 >> 24u) & 15u, e_base),
                bf12_dec(sm1.y >> 24u, cc1 >> 28u, e_base)
            );
        }

        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + col);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            a0[t] += dot(x0, w0a) + dot(x1, w0b);
            if (has1) a1[t] += dot(x0, w1a) + dot(x1, w1b);
        }
    }

    const uint p0_a = row_ptr[r0], p1_a = row_ptr[r0 + 1u];
    const uint p0_b = has1 ? p1_a : 0u;
    const uint p1_b = has1 ? row_ptr[r0 + 2u] : 0u;
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        float s0 = simd_sum(a0[t]);
        float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            for (uint p = p0_a; p < p1_a; ++p) {
                const uint ep = esc[p];
                s0 += as_type<float>(ep & 0xFFFF0000u) * (float)x[(ulong)t * K + (ep & 0xFFFFu)];
            }
            y[(ulong)t * M + r0] = (bfloat)s0;
            if (has1) {
                for (uint p = p0_b; p < p1_b; ++p) {
                    const uint ep = esc[p];
                    s1 += as_type<float>(ep & 0xFFFF0000u) * (float)x[(ulong)t * K + (ep & 0xFFFFu)];
                }
                y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
            }
        }
    }
}

#define DEF_BF12_KERNEL(TT) \
kernel void lamq_bf12_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* sm [[buffer(1)]], \
    const device uint* c4 [[buffer(2)]], const device uint* esc [[buffer(3)]], \
    const device uint* row_ptr [[buffer(4)]], device bfloat* y [[buffer(5)]], \
    constant Dims4& d [[buffer(6)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_bf12_exact<TT>(x, sm, c4, esc, row_ptr, y, d.M, d.K, d.aux, tg_id, sg, lane); }

DEF_BF12_KERNEL(1)
DEF_BF12_KERNEL(2)
DEF_BF12_KERNEL(3)
DEF_BF12_KERNEL(4)
DEF_BF12_KERNEL(5)
DEF_BF12_KERNEL(6)
DEF_BF12_KERNEL(7)
DEF_BF12_KERNEL(8)

// ----------------------------------------------------------------------------
// 6. Zero-tg_x LM5 / LM6 / LM8 Bucketed Kernels (Static-T, FP16 X -> FP32 Y)
// ----------------------------------------------------------------------------
template <uint TT>
inline void impl_lm5(
    const device half* x, const device uint* codes, const device half* scales, const device half* lut,
    device float* y, uint M, uint K, uint tg_id, uint tid, uint sg, uint lane, threadgroup half* tg_lut
) {
    if (tid < 32u) tg_lut[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = (K * 5u) >> 5u;
    const device uint* c0 = codes + (ulong)r0 * wpr;
    const device uint* c1 = has1 ? (c0 + wpr) : c0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = (col >> 4u) + lane;
        const uint col0 = c << 4u;
        if (col0 < K) {
            const uint b0 = c * 80u;
            const uint odd = c & 1u;
            const uint wi = b0 >> 5u;
            const uint w0 = c0[wi], w1 = c0[wi + 1u], w2 = c0[wi + 2u];
            const uint lo = odd ? ((w0 >> 16u) | (w1 << 16u)) : w0;
            const uint mid = odd ? ((w1 >> 16u) | (w2 << 16u)) : w1;
            const uint hi = odd ? (w2 >> 16u) : (w2 & 0xFFFFu);
            const uint v0 = lo & 0xFFFFFu;
            const uint v1 = (lo >> 20u) | ((mid & 0xFFu) << 12u);
            const uint v2 = (mid >> 8u) & 0xFFFFFu;
            const uint v3 = (mid >> 28u) | (hi << 4u);
            const half4 q0a = half4(tg_lut[v0 & 31u], tg_lut[(v0 >> 5u) & 31u], tg_lut[(v0 >> 10u) & 31u], tg_lut[(v0 >> 15u) & 31u]);
            const half4 q0b = half4(tg_lut[v1 & 31u], tg_lut[(v1 >> 5u) & 31u], tg_lut[(v1 >> 10u) & 31u], tg_lut[(v1 >> 15u) & 31u]);
            const half4 q0c = half4(tg_lut[v2 & 31u], tg_lut[(v2 >> 5u) & 31u], tg_lut[(v2 >> 10u) & 31u], tg_lut[(v2 >> 15u) & 31u]);
            const half4 q0d = half4(tg_lut[v3 & 31u], tg_lut[(v3 >> 5u) & 31u], tg_lut[(v3 >> 10u) & 31u], tg_lut[(v3 >> 15u) & 31u]);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* xp = (const device half4*)(x + (ulong)t * K + col0);
                a0[t] += dot(float4(q0a), float4(xp[0])) + dot(float4(q0b), float4(xp[1]))
                       + dot(float4(q0c), float4(xp[2])) + dot(float4(q0d), float4(xp[3]));
            }
            if (has1) {
                const uint u0 = c1[wi], u1 = c1[wi + 1u], u2 = c1[wi + 2u];
                const uint lo1 = odd ? ((u0 >> 16u) | (u1 << 16u)) : u0;
                const uint mid1 = odd ? ((u1 >> 16u) | (u2 << 16u)) : u1;
                const uint hi1 = odd ? (u2 >> 16u) : (u2 & 0xFFFFu);
                const uint z0 = lo1 & 0xFFFFFu;
                const uint z1 = (lo1 >> 20u) | ((mid1 & 0xFFu) << 12u);
                const uint z2 = (mid1 >> 8u) & 0xFFFFFu;
                const uint z3 = (mid1 >> 28u) | (hi1 << 4u);
                const half4 q1a = half4(tg_lut[z0 & 31u], tg_lut[(z0 >> 5u) & 31u], tg_lut[(z0 >> 10u) & 31u], tg_lut[(z0 >> 15u) & 31u]);
                const half4 q1b = half4(tg_lut[z1 & 31u], tg_lut[(z1 >> 5u) & 31u], tg_lut[(z1 >> 10u) & 31u], tg_lut[(z1 >> 15u) & 31u]);
                const half4 q1c = half4(tg_lut[z2 & 31u], tg_lut[(z2 >> 5u) & 31u], tg_lut[(z2 >> 10u) & 31u], tg_lut[(z2 >> 15u) & 31u]);
                const half4 q1d = half4(tg_lut[z3 & 31u], tg_lut[(z3 >> 5u) & 31u], tg_lut[(z3 >> 10u) & 31u], tg_lut[(z3 >> 15u) & 31u]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device half4* xp = (const device half4*)(x + (ulong)t * K + col0);
                    a1[t] += dot(float4(q1a), float4(xp[0])) + dot(float4(q1b), float4(xp[1]))
                           + dot(float4(q1c), float4(xp[2])) + dot(float4(q1d), float4(xp[3]));
                }
            }
        }
    }
    const float sc0 = (float)scales[r0];
    const float sc1 = has1 ? (float)scales[r0 + 1u] : 0.0f;
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]) * sc0;
        const float s1 = simd_sum(a1[t]) * sc1;
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

template <uint TT>
inline void impl_lm6(
    const device half* x, const device uint* codes, const device half* scales, const device half* lut,
    device float* y, uint M, uint K, uint tg_id, uint tid, uint sg, uint lane, threadgroup half* tg_lut
) {
    if (tid < 64u) tg_lut[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = (K * 3u) >> 4u;
    const device uint* c0 = codes + (ulong)r0 * wpr;
    const device uint* c1 = has1 ? (c0 + wpr) : c0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = (col >> 4u) + lane;
        const uint col0 = c << 4u;
        if (col0 < K) {
            const uint wi = c * 3u;
            const uint u0 = c0[wi], u1 = c0[wi + 1u], u2 = c0[wi + 2u];
            const uint v0 = u0 & 0xFFFFFFu;
            const uint v1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
            const uint v2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
            const uint v3 = u2 >> 8u;
            const half4 q0a = half4(tg_lut[v0 & 63u], tg_lut[(v0 >> 6u) & 63u], tg_lut[(v0 >> 12u) & 63u], tg_lut[(v0 >> 18u) & 63u]);
            const half4 q0b = half4(tg_lut[v1 & 63u], tg_lut[(v1 >> 6u) & 63u], tg_lut[(v1 >> 12u) & 63u], tg_lut[(v1 >> 18u) & 63u]);
            const half4 q0c = half4(tg_lut[v2 & 63u], tg_lut[(v2 >> 6u) & 63u], tg_lut[(v2 >> 12u) & 63u], tg_lut[(v2 >> 18u) & 63u]);
            const half4 q0d = half4(tg_lut[v3 & 63u], tg_lut[(v3 >> 6u) & 63u], tg_lut[(v3 >> 12u) & 63u], tg_lut[(v3 >> 18u) & 63u]);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* xp = (const device half4*)(x + (ulong)t * K + col0);
                a0[t] += dot(float4(q0a), float4(xp[0])) + dot(float4(q0b), float4(xp[1]))
                       + dot(float4(q0c), float4(xp[2])) + dot(float4(q0d), float4(xp[3]));
            }
            if (has1) {
                const uint p0 = c1[wi], p1 = c1[wi + 1u], p2 = c1[wi + 2u];
                const uint z0 = p0 & 0xFFFFFFu;
                const uint z1 = (p0 >> 24u) | ((p1 & 0xFFFFu) << 8u);
                const uint z2 = (p1 >> 16u) | ((p2 & 0xFFu) << 16u);
                const uint z3 = p2 >> 8u;
                const half4 q1a = half4(tg_lut[z0 & 63u], tg_lut[(z0 >> 6u) & 63u], tg_lut[(z0 >> 12u) & 63u], tg_lut[(z0 >> 18u) & 63u]);
                const half4 q1b = half4(tg_lut[z1 & 63u], tg_lut[(z1 >> 6u) & 63u], tg_lut[(z1 >> 12u) & 63u], tg_lut[(z1 >> 18u) & 63u]);
                const half4 q1c = half4(tg_lut[z2 & 63u], tg_lut[(z2 >> 6u) & 63u], tg_lut[(z2 >> 12u) & 63u], tg_lut[(z2 >> 18u) & 63u]);
                const half4 q1d = half4(tg_lut[z3 & 63u], tg_lut[(z3 >> 6u) & 63u], tg_lut[(z3 >> 12u) & 63u], tg_lut[(z3 >> 18u) & 63u]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device half4* xp = (const device half4*)(x + (ulong)t * K + col0);
                    a1[t] += dot(float4(q1a), float4(xp[0])) + dot(float4(q1b), float4(xp[1]))
                           + dot(float4(q1c), float4(xp[2])) + dot(float4(q1d), float4(xp[3]));
                }
            }
        }
    }
    const float sc0 = (float)scales[r0];
    const float sc1 = has1 ? (float)scales[r0 + 1u] : 0.0f;
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]) * sc0;
        const float s1 = simd_sum(a1[t]) * sc1;
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

template <uint TT>
inline void impl_lm8(
    const device half* x, const device uint* codes, const device half* scales, const device half* lut,
    device float* y, uint M, uint K, uint tg_id, uint tid, uint sg, uint lane, threadgroup half* tg_lut
) {
    tg_lut[tid] = lut[tid];
    tg_lut[tid + 128u] = lut[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = K >> 2u;
    const device uint* c0 = codes + (ulong)r0 * wpr;
    const device uint* c1 = has1 ? (c0 + wpr) : c0;

    float a0[TT];
    float a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = (col >> 4u) + lane;
        const uint col0 = c << 4u;
        if (col0 < K) {
            const uint wi = c << 2u;
            const uint u0 = c0[wi], u1 = c0[wi + 1u], u2 = c0[wi + 2u], u3 = c0[wi + 3u];
            const half4 q0a = half4(tg_lut[u0 & 255u], tg_lut[(u0 >> 8u) & 255u], tg_lut[(u0 >> 16u) & 255u], tg_lut[u0 >> 24u]);
            const half4 q0b = half4(tg_lut[u1 & 255u], tg_lut[(u1 >> 8u) & 255u], tg_lut[(u1 >> 16u) & 255u], tg_lut[u1 >> 24u]);
            const half4 q0c = half4(tg_lut[u2 & 255u], tg_lut[(u2 >> 8u) & 255u], tg_lut[(u2 >> 16u) & 255u], tg_lut[u2 >> 24u]);
            const half4 q0d = half4(tg_lut[u3 & 255u], tg_lut[(u3 >> 8u) & 255u], tg_lut[(u3 >> 16u) & 255u], tg_lut[u3 >> 24u]);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* xp = (const device half4*)(x + (ulong)t * K + col0);
                a0[t] += dot(float4(q0a), float4(xp[0])) + dot(float4(q0b), float4(xp[1]))
                       + dot(float4(q0c), float4(xp[2])) + dot(float4(q0d), float4(xp[3]));
            }
            if (has1) {
                const uint p0 = c1[wi], p1 = c1[wi + 1u], p2 = c1[wi + 2u], p3 = c1[wi + 3u];
                const half4 q1a = half4(tg_lut[p0 & 255u], tg_lut[(p0 >> 8u) & 255u], tg_lut[(p0 >> 16u) & 255u], tg_lut[p0 >> 24u]);
                const half4 q1b = half4(tg_lut[p1 & 255u], tg_lut[(p1 >> 8u) & 255u], tg_lut[(p1 >> 16u) & 255u], tg_lut[p1 >> 24u]);
                const half4 q1c = half4(tg_lut[p2 & 255u], tg_lut[(p2 >> 8u) & 255u], tg_lut[(p2 >> 16u) & 255u], tg_lut[p2 >> 24u]);
                const half4 q1d = half4(tg_lut[p3 & 255u], tg_lut[(p3 >> 8u) & 255u], tg_lut[(p3 >> 16u) & 255u], tg_lut[p3 >> 24u]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device half4* xp = (const device half4*)(x + (ulong)t * K + col0);
                    a1[t] += dot(float4(q1a), float4(xp[0])) + dot(float4(q1b), float4(xp[1]))
                           + dot(float4(q1c), float4(xp[2])) + dot(float4(q1d), float4(xp[3]));
                }
            }
        }
    }
    const float sc0 = (float)scales[r0];
    const float sc1 = has1 ? (float)scales[r0 + 1u] : 0.0f;
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]) * sc0;
        const float s1 = simd_sum(a1[t]) * sc1;
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_LM_KERNELS(BITS, LUTSZ, FN) \
kernel void lamq_lm##BITS##_t1_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<1>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t2_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<2>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t3_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<3>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t4_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<4>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t5_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<5>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t6_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<6>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t7_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<7>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); } \
kernel void lamq_lm##BITS##_t8_f32(const device half* x [[buffer(0)]], const device uint* c [[buffer(1)]], const device half* s [[buffer(2)]], const device half* l [[buffer(3)]], device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { threadgroup half tg_lut[LUTSZ]; FN<8>(x,c,s,l,y,d.M,d.K,tg,tid,sg,lane,tg_lut); }

DEF_LM_KERNELS(5, 32, impl_lm5)
DEF_LM_KERNELS(6, 64, impl_lm6)
DEF_LM_KERNELS(8, 256, impl_lm8)

// ----------------------------------------------------------------------------
// 7. Randomized Hadamard Transforms: RHT-2048, Multi-Sign RHT-2048, SwiGLU+RHT-512
// ----------------------------------------------------------------------------
inline void rht2048_core(
    const device bfloat* xp,
    const device float*  sp,
    device half*         yp,
    uint tid,
    uint lane,
    threadgroup float* tg
) {
    const uint base = tid * 8u;
    float v[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) v[k] = (float)xp[base + k] * sp[base + k];
    {
        float a, b;
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 2u) { a = v[k]; b = v[k + 1u]; v[k] = a + b; v[k + 1u] = a - b; }
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 4u) {
            a = v[k]; b = v[k + 2u]; v[k] = a + b; v[k + 2u] = a - b;
            a = v[k + 1u]; b = v[k + 3u]; v[k + 1u] = a + b; v[k + 3u] = a - b;
        }
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) { a = v[k]; b = v[k + 4u]; v[k] = a + b; v[k + 4u] = a - b; }
    }
    #pragma unroll
    for (uint s = 0u; s < 5u; ++s) {
        const uint d = 1u << s;
        const bool hi = (lane & d) != 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float o = simd_shuffle_xor(v[k], (ushort)d);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) tg[base + k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) v[s] = tg[s * 256u + tid];
    {
        float a, b;
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 2u) { a = v[k]; b = v[k + 1u]; v[k] = a + b; v[k + 1u] = a - b; }
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 4u) {
            a = v[k]; b = v[k + 2u]; v[k] = a + b; v[k + 2u] = a - b;
            a = v[k + 1u]; b = v[k + 3u]; v[k + 1u] = a + b; v[k + 3u] = a - b;
        }
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) { a = v[k]; b = v[k + 4u]; v[k] = a + b; v[k + 4u] = a - b; }
    }
    constexpr float INV_S = 1.0f / 45.254833995939045f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) yp[s * 256u + tid] = (half)(v[s] * INV_S);
}

kernel void lamq_rht2048_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         y     [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[2048];
    rht2048_core(x + (ulong)row * 2048u, signs, y + (ulong)row * 2048u, tid, lane, tg);
}

kernel void lamq_rht2048_multi_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         y     [[buffer(2)]],
    constant Dims4&      d     [[buffer(3)]], // d.T = T
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[2048];
    const uint T = d.T;
    const uint mi = blk / T;
    const uint t = blk - mi * T;
    rht2048_core(x + (ulong)t * 2048u, signs + (ulong)mi * 2048u, y + (ulong)blk * 2048u, tid, lane, tg);
}

kernel void lamq_swiglu_rht512_f16(
    const device float* gu   [[buffer(0)]],
    const device float* s_dn [[buffer(1)]],
    const device uint*  eids [[buffer(2)]],
    device half*        y    [[buffer(3)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint eid = eids[slot];
    const device float* sp = s_dn + (ulong)eid * 512u;
    const uint base = tid * 2u;
    const device float* gp = gu + (ulong)slot * 1024u;
    const device float* up = gp + 512u;
    const float g0 = (float)(bfloat)gp[base];
    const float u0 = (float)(bfloat)up[base];
    float v0 = (float)(bfloat)((g0 / (1.0f + metal::precise::exp(-g0))) * u0) * sp[base];
    const float g1 = (float)(bfloat)gp[base + 1u];
    const float u1 = (float)(bfloat)up[base + 1u];
    float v1 = (float)(bfloat)((g1 / (1.0f + metal::precise::exp(-g1))) * u1) * sp[base + 1u];

    { float a = v0; v0 = a + v1; v1 = a - v1; }
    #pragma unroll
    for (uint s = 0u; s < 5u; ++s) {
        const uint d = 1u << s;
        const bool hi = (lane & d) != 0u;
        const float o0 = simd_shuffle_xor(v0, (ushort)d);
        const float o1 = simd_shuffle_xor(v1, (ushort)d);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    threadgroup float tg[512];
    tg[base] = v0;
    tg[base + 1u] = v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float w[8];
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) w[b] = tg[b * 64u + tid];
        float a, b;
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 2u) { a = w[k]; b = w[k + 1u]; w[k] = a + b; w[k + 1u] = a - b; }
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 4u) {
            a = w[k]; b = w[k + 2u]; w[k] = a + b; w[k + 2u] = a - b;
            a = w[k + 1u]; b = w[k + 3u]; w[k + 1u] = a + b; w[k + 3u] = a - b;
        }
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) { a = w[k]; b = w[k + 4u]; w[k] = a + b; w[k + 4u] = a - b; }
        constexpr float INV_S = 1.0f / 22.627416997969522f;
        device half* yp = y + (ulong)slot * 512u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) yp[s * 64u + tid] = (half)(w[s] * INV_S);
    }
}

// ----------------------------------------------------------------------------
// 8. RMSNorm (BF16 x -> BF16 y with FP32 weight and eps), Argmax & Top-2 Probs
// ----------------------------------------------------------------------------
kernel void lamq_rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device float*  w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant float&      eps [[buffer(3)]],
    constant uint&       D   [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const device bfloat* xr = x + (ulong)row * D;
    device bfloat* yr = y + (ulong)row * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        const float v = (float)xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot / (float)D + eps);
    for (uint i = tid; i < D; i += 256u) {
        yr[i] = (bfloat)((float)xr[i] * inv * w[i]);
    }
}

// Fast 2-pass multi-TG argmax (64 TGs/row -> 150 GB/s DRAM bandwidth -> ~10 us on 248K vocab!).
// Pass 1: Grid (64, T, 1), TG (256, 1, 1) -> part_ids[T*64 + blk], part_vals[T*64 + blk].
kernel void lamq_argmax_part_f32(
    const device float* logits    [[buffer(0)]],
    device uint*        part_ids  [[buffer(1)]],
    device float*       part_vals [[buffer(2)]],
    constant Dims4&     d         [[buffer(3)]], // T=rows, M=V, K=n_parts(64)
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    if (t >= d.T) return;
    const uint V = d.M;
    const uint n_parts = d.K;
    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const device float* row = logits + (ulong)t * V;

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = lo + tid; i < hi; i += 256u) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    const float sm = simd_max(best_v);
    const uint cand = (best_v == sm) ? best_i : 0xFFFFFFFFu;
    const uint si = simd_min(cand);
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0];
        uint gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) {
                gv = tg_v[s];
                gi = tg_i[s];
            }
        }
        part_ids[t * n_parts + blk] = gi;
        part_vals[t * n_parts + blk] = gv;
    }
}

// Pass 2: Grid (T, 1, 1), TG (64, 1, 1) -> out_ids[T], out_vals[T].
kernel void lamq_argmax_reduce_f32(
    const device uint*  part_ids  [[buffer(0)]],
    const device float* part_vals [[buffer(1)]],
    device uint*        out_ids   [[buffer(2)]],
    device float*       out_vals  [[buffer(3)]],
    constant Dims4&     d         [[buffer(4)]], // T=rows, K=n_parts(64)
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= d.T) return;
    const uint n_parts = d.K;
    const float v = (tid < n_parts) ? part_vals[t * n_parts + tid] : -INFINITY;
    const uint idx = (tid < n_parts) ? part_ids[t * n_parts + tid] : 0xFFFFFFFFu;
    const float sm = simd_max(v);
    const uint si = simd_min((v == sm) ? idx : 0xFFFFFFFFu);
    threadgroup float tg_v[2];
    threadgroup uint tg_i[2];
    if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const bool pick1 = (tg_v[1] > tg_v[0]) || (tg_v[1] == tg_v[0] && tg_i[1] < tg_i[0]);
        out_ids[t] = pick1 ? tg_i[1] : tg_i[0];
        out_vals[t] = pick1 ? tg_v[1] : tg_v[0];
    }
}

kernel void lamq_argmax_f32(
    const device float* logits   [[buffer(0)]],
    device uint*        out_ids  [[buffer(1)]],
    device float*       out_vals [[buffer(2)]],
    constant Dims4&     d        [[buffer(3)]], // T=rows, M=V
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint t = tg_id;
    if (t >= d.T) return;
    const uint V = d.M;
    const device float* row = logits + (ulong)t * V;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < V; i += 256u) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    const float sm = simd_max(best_v);
    const uint cand = (best_v == sm) ? best_i : 0xFFFFFFFFu;
    const uint si = simd_min(cand);
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0];
        uint gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) {
                gv = tg_v[s];
                gi = tg_i[s];
            }
        }
        out_ids[t] = gi;
        out_vals[t] = gv;
    }
}

// Single-pass top-2 + exact softmax probability (for speculative drafting confidence & tree branching).
kernel void lamq_top2_prob_f32(
    const device float* logits   [[buffer(0)]],
    device uint*        out_ids  [[buffer(1)]], // [T, 2]
    device float*       out_prob [[buffer(2)]], // [T, 2]
    constant Dims4&     d        [[buffer(3)]], // T=rows, M=V
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint t = tg_id;
    if (t >= d.T) return;
    const uint V = d.M;
    const device float* row = logits + (ulong)t * V;
    float b1 = -INFINITY, b2 = -INFINITY;
    uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    for (uint i = tid; i < V; i += 256u) {
        const float v = row[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    threadgroup float tg_b1[8], tg_b2[8], tg_sum[8];
    threadgroup uint tg_i1[8], tg_i2[8];
    // Reduce top-1 within simdgroup
    const float sm1 = simd_max(b1);
    const uint si1 = simd_min((b1 == sm1) ? i1 : 0xFFFFFFFFu);
    const float c2 = (i1 == si1) ? b2 : b1;
    const uint ci2 = (i1 == si1) ? i2 : i1;
    const float sm2 = simd_max(c2);
    const uint si2 = simd_min((c2 == sm2) ? ci2 : 0xFFFFFFFFu);
    if (lane == 0u) {
        tg_b1[sg] = sm1; tg_i1[sg] = si1;
        tg_b2[sg] = sm2; tg_i2[sg] = si2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float g_b1;
    threadgroup uint g_i1, g_i2;
    threadgroup float g_b2;
    if (tid == 0u) {
        float v1 = -INFINITY, v2 = -INFINITY;
        uint id1 = 0u, id2 = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const float a = tg_b1[s]; const uint ia = tg_i1[s];
            const float b = tg_b2[s]; const uint ib = tg_i2[s];
            if (a > v1 || (a == v1 && ia < id1)) { v2 = v1; id2 = id1; v1 = a; id1 = ia; }
            else if (a > v2 || (a == v2 && ia < id2)) { v2 = a; id2 = ia; }
            if (b > v2 || (b == v2 && ib < id2)) { v2 = b; id2 = ib; }
        }
        g_b1 = v1; g_i1 = id1; g_b2 = v2; g_i2 = id2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = g_b1;
    float sum_e = 0.0f;
    for (uint i = tid; i < V; i += 256u) {
        sum_e += metal::precise::exp(row[i] - m);
    }
    sum_e = simd_sum(sum_e);
    if (lane == 0u) tg_sum[sg] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_sum[s];
        const float inv = 1.0f / max(tot, 1e-30f);
        out_ids[t * 2u + 0u] = g_i1;
        out_ids[t * 2u + 1u] = g_i2;
        out_prob[t * 2u + 0u] = inv;
        out_prob[t * 2u + 1u] = metal::precise::exp(g_b2 - m) * inv;
    }
}
