#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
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
        const half4 q0 = half4((half)(p.x & 255u), (half)((p.x >> 8u) & 255u), (half)((p.x >> 16u) & 255u), (half)(p.x >> 24u));
        const half4 q1 = half4((half)(p.y & 255u), (half)((p.y >> 8u) & 255u), (half)((p.y >> 16u) & 255u), (half)(p.y >> 24u));
        const half4 q2 = half4((half)(p.z & 255u), (half)((p.z >> 8u) & 255u), (half)((p.z >> 16u) & 255u), (half)(p.z >> 24u));
        const half4 q3 = half4((half)(p.w & 255u), (half)((p.w >> 8u) & 255u), (half)((p.w >> 16u) & 255u), (half)(p.w >> 24u));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            acc[t] += fma(dot(float4(q0), x0) + dot(float4(q1), x1) + dot(float4(q2), x2) + dot(float4(q3), x3), s, xsum * b);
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
            } else {
                // T=3..8: unpack both rows ONCE into compact half4 and share every x[t] load across r0 & r1!
                auto unpack_h = [](uint u0, uint u1, uint u2, thread half4& h0, thread half4& h1, thread half4& h2, thread half4& h3) {
                    h0 = half4((half)(u0 & 63u), (half)((u0 >> 6u) & 63u), (half)((u0 >> 12u) & 63u), (half)((u0 >> 18u) & 63u));
                    const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
                    h1 = half4((half)(c4 & 63u), (half)((c4 >> 6u) & 63u), (half)((c4 >> 12u) & 63u), (half)((c4 >> 18u) & 63u));
                    const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
                    h2 = half4((half)(c8 & 63u), (half)((c8 >> 6u) & 63u), (half)((c8 >> 12u) & 63u), (half)((c8 >> 18u) & 63u));
                    const uint c12 = u2 >> 8u;
                    h3 = half4((half)(c12 & 63u), (half)((c12 >> 6u) & 63u), (half)((c12 >> 12u) & 63u), (half)((c12 >> 18u) & 63u));
                };
                half4 h0a, h1a, h2a, h3a;
                unpack_h(w0[wi], w0[wi + 1u], w0[wi + 2u], h0a, h1a, h2a, h3a);
                const float s0 = (float)sc0[g], b0 = (float)bi0[g];
                half4 h0b = half4(0), h1b = half4(0), h2b = half4(0), h3b = half4(0);
                float s1 = 0.0f, b1 = 0.0f;
                if (has1) {
                    unpack_h(w1[wi], w1[wi + 1u], w1[wi + 2u], h0b, h1b, h2b, h3b);
                    s1 = (float)sc1[g]; b1 = (float)bi1[g];
                }
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                    const float4 xs = (x0 + x1) + (x2 + x3);
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    a0[t] += fma(dot(float4(h0a), x0) + dot(float4(h1a), x1) + dot(float4(h2a), x2) + dot(float4(h3a), x3), s0, xsum * b0);
                    if (has1) {
                        a1[t] += fma(dot(float4(h0b), x0) + dot(float4(h1b), x1) + dot(float4(h2b), x2) + dot(float4(h3b), x3), s1, xsum * b1);
                    }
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

// Large-K (K % 512 == 0, e.g., HC dn_q6 [260, 8192], gdn_out/qsa_o [2048, 4096]) Q6_G64 GEMV/GEMM:
// 4 SGs x 1 row = 4 rows/TG -> halves register pressure & eliminates wave-tail on M=260!
template <uint TT>
inline void impl_q6_g64_widek(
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
    const uint wpr = (K * 3u) >> 4u;
    const uint gpr = K >> 6u;
    const device uint* wp = wq + (ulong)rr * wpr;
    const device bfloat* scp = scales + (ulong)rr * gpr;
    const device bfloat* bip = biases + (ulong)rr * gpr;

    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        const uint g = c >> 6u;
        const uint wi = (c >> 4u) * 3u;
        const uint u0 = wp[wi], u1 = wp[wi + 1u], u2 = wp[wi + 2u];
        const float s = (float)scp[g];
        const float b = (float)bip[g];
        const half4 h0 = half4((half)(u0 & 63u), (half)((u0 >> 6u) & 63u), (half)((u0 >> 12u) & 63u), (half)((u0 >> 18u) & 63u));
        const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
        const half4 h1 = half4((half)(c4 & 63u), (half)((c4 >> 6u) & 63u), (half)((c4 >> 12u) & 63u), (half)((c4 >> 18u) & 63u));
        const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
        const half4 h2 = half4((half)(c8 & 63u), (half)((c8 >> 6u) & 63u), (half)((c8 >> 12u) & 63u), (half)((c8 >> 18u) & 63u));
        const uint c12 = u2 >> 8u;
        const half4 h3 = half4((half)(c12 & 63u), (half)((c12 >> 6u) & 63u), (half)((c12 >> 12u) & 63u), (half)((c12 >> 18u) & 63u));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            acc[t] += fma(dot(float4(h0), x0) + dot(float4(h1), x1) + dot(float4(h2), x2) + dot(float4(h3), x3), s, xsum * b);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float ss = simd_sum(acc[t]);
        if (lane == 0u) y[(ulong)t * M + rr] = (bfloat)ss;
    }
}

#define DEF_Q6_SPLITK_KERNEL(TT) \
kernel void lamq_q6_g64_sk_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q6_g64_widek<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q6_SPLITK_KERNEL(1)
DEF_Q6_SPLITK_KERNEL(2)
DEF_Q6_SPLITK_KERNEL(3)
DEF_Q6_SPLITK_KERNEL(4)
DEF_Q6_SPLITK_KERNEL(5)
DEF_Q6_SPLITK_KERNEL(6)
DEF_Q6_SPLITK_KERNEL(7)
DEF_Q6_SPLITK_KERNEL(8)
// Narrow outputs with long input vectors reuse one weight pass for a full verification batch.
DEF_Q6_SPLITK_KERNEL(9)
DEF_Q6_SPLITK_KERNEL(10)
DEF_Q6_SPLITK_KERNEL(11)
DEF_Q6_SPLITK_KERNEL(12)
DEF_Q6_SPLITK_KERNEL(13)
DEF_Q6_SPLITK_KERNEL(14)
DEF_Q6_SPLITK_KERNEL(15)
DEF_Q6_SPLITK_KERNEL(16)

// Q6_G64 LM-Head Prefix GEMV/GEMM writing FP32 logits [T, M] directly (eliminates 7x RHT + DenseStage + barrier!).
template <uint TT>
inline void impl_q6_g64_lm(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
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

    auto unpack_h = [](uint u0, uint u1, uint u2, thread half4& h0, thread half4& h1, thread half4& h2, thread half4& h3) {
        h0 = half4((half)(u0 & 63u), (half)((u0 >> 6u) & 63u), (half)((u0 >> 12u) & 63u), (half)((u0 >> 18u) & 63u));
        const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
        h1 = half4((half)(c4 & 63u), (half)((c4 >> 6u) & 63u), (half)((c4 >> 12u) & 63u), (half)((c4 >> 18u) & 63u));
        const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
        h2 = half4((half)(c8 & 63u), (half)((c8 >> 6u) & 63u), (half)((c8 >> 12u) & 63u), (half)((c8 >> 18u) & 63u));
        const uint c12 = u2 >> 8u;
        h3 = half4((half)(c12 & 63u), (half)((c12 >> 6u) & 63u), (half)((c12 >> 12u) & 63u), (half)((c12 >> 18u) & 63u));
    };

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = (c >> 4u) * 3u;
            half4 h0a, h1a, h2a, h3a;
            unpack_h(w0[wi], w0[wi + 1u], w0[wi + 2u], h0a, h1a, h2a, h3a);
            const float s0 = (float)sc0[g], b0 = (float)bi0[g];
            half4 h0b = half4(0), h1b = half4(0), h2b = half4(0), h3b = half4(0);
            float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                unpack_h(w1[wi], w1[wi + 1u], w1[wi + 2u], h0b, h1b, h2b, h3b);
                s1 = (float)sc1[g]; b1 = (float)bi1[g];
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                const float4 xs = (x0 + x1) + (x2 + x3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[t] += fma(dot(float4(h0a), x0) + dot(float4(h1a), x1) + dot(float4(h2a), x2) + dot(float4(h3a), x3), s0, xsum * b0);
                if (has1) {
                    a1[t] += fma(dot(float4(h0b), x0) + dot(float4(h1b), x1) + dot(float4(h2b), x2) + dot(float4(h3b), x3), s1, xsum * b1);
                }
            }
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

#define DEF_Q6_LM_KERNEL(TT) \
kernel void lamq_q6_g64_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q6_g64_lm<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q6_LM_KERNEL(1)
DEF_Q6_LM_KERNEL(2)
DEF_Q6_LM_KERNEL(3)
DEF_Q6_LM_KERNEL(4)
DEF_Q6_LM_KERNEL(5)
DEF_Q6_LM_KERNEL(6)
DEF_Q6_LM_KERNEL(7)
DEF_Q6_LM_KERNEL(8)

// ----------------------------------------------------------------------------
// 2b. Q5_G64 (group_size=64, bits=5): 10 uint32 words/group (5 words/32 weights)
// Factored s*dot(q,x) + b*xsum, single-pass over x for ALL T=1..8, zero spills!
// ----------------------------------------------------------------------------
inline void unpack_q5_16_raw(
    uint v0, uint v1, uint v2,
    thread float4 &q0, thread float4 &q1, thread float4 &q2, thread float4 &q3
) {
    q0 = float4((float)(v0 & 31u), (float)((v0 >> 5u) & 31u), (float)((v0 >> 10u) & 31u), (float)((v0 >> 15u) & 31u));
    q1 = float4((float)((v0 >> 20u) & 31u), (float)((v0 >> 25u) & 31u), (float)((v0 >> 30u) | ((v1 & 7u) << 2u)), (float)((v1 >> 3u) & 31u));
    q2 = float4((float)((v1 >> 8u) & 31u), (float)((v1 >> 13u) & 31u), (float)((v1 >> 18u) & 31u), (float)((v1 >> 23u) & 31u));
    q3 = float4((float)((v1 >> 28u) | ((v2 & 1u) << 4u)), (float)((v2 >> 1u) & 31u), (float)((v2 >> 6u) & 31u), (float)((v2 >> 11u) & 31u));
}

inline void unpack_q5_16h(
    const device uint* wp, uint half_idx,
    thread half4 &h0, thread half4 &h1, thread half4 &h2, thread half4 &h3
) {
    // Sixteen Q5 weights span five aligned halfwords. Read only this lane's block.
    const device ushort* w16 = ((const device ushort*)wp) + 5u * half_idx;
    const uint v0 = uint(w16[0]) | (uint(w16[1]) << 16u);
    const uint v1 = uint(w16[2]) | (uint(w16[3]) << 16u);
    const uint v2 = uint(w16[4]);
    h0 = half4((half)(v0 & 31u), (half)((v0 >> 5u) & 31u), (half)((v0 >> 10u) & 31u), (half)((v0 >> 15u) & 31u));
    h1 = half4((half)((v0 >> 20u) & 31u), (half)((v0 >> 25u) & 31u), (half)((v0 >> 30u) | ((v1 & 7u) << 2u)), (half)((v1 >> 3u) & 31u));
    h2 = half4((half)((v1 >> 8u) & 31u), (half)((v1 >> 13u) & 31u), (half)((v1 >> 18u) & 31u), (half)((v1 >> 23u) & 31u));
    h3 = half4((half)((v1 >> 28u) | ((v2 & 1u) << 4u)), (half)((v2 >> 1u) & 31u), (half)((v2 >> 6u) & 31u), (half)((v2 >> 11u) & 31u));
}

template <uint TT>
inline void impl_q5_g64(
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
    const uint wpr = (K * 5u) >> 5u;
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
            const uint hidx = c >> 4u;
            half4 h0a, h1a, h2a, h3a;
            unpack_q5_16h(w0, hidx, h0a, h1a, h2a, h3a);
            const float s0 = (float)sc0[g], b0 = (float)bi0[g];
            half4 h0b = half4(0), h1b = half4(0), h2b = half4(0), h3b = half4(0);
            float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                unpack_q5_16h(w1, hidx, h0b, h1b, h2b, h3b);
                s1 = (float)sc1[g]; b1 = (float)bi1[g];
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                const float4 xs = (x0 + x1) + (x2 + x3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[t] += fma(dot(float4(h0a), x0) + dot(float4(h1a), x1) + dot(float4(h2a), x2) + dot(float4(h3a), x3), s0, xsum * b0);
                if (has1) {
                    a1[t] += fma(dot(float4(h0b), x0) + dot(float4(h1b), x1) + dot(float4(h2b), x2) + dot(float4(h3b), x3), s1, xsum * b1);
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

#define DEF_Q5_KERNEL(TT) \
kernel void lamq_q5_g64_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q5_g64<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q5_KERNEL(1)
DEF_Q5_KERNEL(2)
DEF_Q5_KERNEL(3)
DEF_Q5_KERNEL(4)
DEF_Q5_KERNEL(5)
DEF_Q5_KERNEL(6)
DEF_Q5_KERNEL(7)
DEF_Q5_KERNEL(8)

template <uint TT>
inline void impl_q5_g64_widek(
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
    const uint wpr = (K * 5u) >> 5u;
    const uint gpr = K >> 6u;
    const device uint* wp = wq + (ulong)rr * wpr;
    const device bfloat* scp = scales + (ulong)rr * gpr;
    const device bfloat* bip = biases + (ulong)rr * gpr;

    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;

    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        const uint g = c >> 6u;
        const uint hidx = c >> 4u;
        half4 h0, h1, h2, h3;
        unpack_q5_16h(wp, hidx, h0, h1, h2, h3);
        const float s = (float)scp[g], b = (float)bip[g];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            acc[t] += fma(dot(float4(h0), x0) + dot(float4(h1), x1) + dot(float4(h2), x2) + dot(float4(h3), x3), s, xsum * b);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float ss = simd_sum(acc[t]);
        if (lane == 0u) y[(ulong)t * M + rr] = (bfloat)ss;
    }
}

#define DEF_Q5_SPLITK_KERNEL(TT) \
kernel void lamq_q5_g64_sk_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q5_g64_widek<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q5_SPLITK_KERNEL(1)
DEF_Q5_SPLITK_KERNEL(2)
DEF_Q5_SPLITK_KERNEL(3)
DEF_Q5_SPLITK_KERNEL(4)
DEF_Q5_SPLITK_KERNEL(5)
DEF_Q5_SPLITK_KERNEL(6)
DEF_Q5_SPLITK_KERNEL(7)
DEF_Q5_SPLITK_KERNEL(8)

template <uint TT>
inline void impl_q5_g64_lm(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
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
    const uint wpr = (K * 5u) >> 5u;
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
        const uint g = c >> 6u;
        const uint hidx = c >> 4u;
        half4 h0a, h1a, h2a, h3a;
        unpack_q5_16h(w0, hidx, h0a, h1a, h2a, h3a);
        const float s0 = (float)sc0[g], b0 = (float)bi0[g];
        half4 h0b = half4(0), h1b = half4(0), h2b = half4(0), h3b = half4(0);
        float s1 = 0.0f, b1 = 0.0f;
        if (has1) {
            unpack_q5_16h(w1, hidx, h0b, h1b, h2b, h3b);
            s1 = (float)sc1[g]; b1 = (float)bi1[g];
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            a0[t] += fma(dot(float4(h0a), x0) + dot(float4(h1a), x1) + dot(float4(h2a), x2) + dot(float4(h3a), x3), s0, xsum * b0);
            if (has1) {
                a1[t] += fma(dot(float4(h0b), x0) + dot(float4(h1b), x1) + dot(float4(h2b), x2) + dot(float4(h3b), x3), s1, xsum * b1);
            }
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

#define DEF_Q5_LM_KERNEL(TT) \
kernel void lamq_q5_g64_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], constant Dims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_q5_g64_lm<TT>(x, wq, scales, biases, y, d.M, d.K, tg_id, sg, lane); }

DEF_Q5_LM_KERNEL(1)
DEF_Q5_LM_KERNEL(2)
DEF_Q5_LM_KERNEL(3)
DEF_Q5_LM_KERNEL(4)
DEF_Q5_LM_KERNEL(5)
DEF_Q5_LM_KERNEL(6)
DEF_Q5_LM_KERNEL(7)
DEF_Q5_LM_KERNEL(8)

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
        const half4 q0a = half4(ushort4(p0.x, p0.x >> 4u, p0.x >> 8u, p0.x >> 12u) & ushort(15u));
        const half4 q0b = half4(ushort4(p0.x >> 16u, p0.x >> 20u, p0.x >> 24u, p0.x >> 28u) & ushort(15u));
        const half4 q0c = half4(ushort4(p0.y, p0.y >> 4u, p0.y >> 8u, p0.y >> 12u) & ushort(15u));
        const half4 q0d = half4(ushort4(p0.y >> 16u, p0.y >> 20u, p0.y >> 24u, p0.y >> 28u) & ushort(15u));

        uint2 p1 = uint2(0u);
        float s1 = 0.0f, b1 = 0.0f;
        if (has1) { p1 = w1[wi]; s1 = (float)sc1[g]; b1 = (float)bi1[g]; }
        const half4 q1a = half4(ushort4(p1.x, p1.x >> 4u, p1.x >> 8u, p1.x >> 12u) & ushort(15u));
        const half4 q1b = half4(ushort4(p1.x >> 16u, p1.x >> 20u, p1.x >> 24u, p1.x >> 28u) & ushort(15u));
        const half4 q1c = half4(ushort4(p1.y, p1.y >> 4u, p1.y >> 8u, p1.y >> 12u) & ushort(15u));
        const half4 q1d = half4(ushort4(p1.y >> 16u, p1.y >> 20u, p1.y >> 24u, p1.y >> 28u) & ushort(15u));

        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
            a0[t] += fma(dot(float4(q0a), x0) + dot(float4(q0b), x1) + dot(float4(q0c), x2) + dot(float4(q0d), x3), s0, xsum * b0);
            if (has1) a1[t] += fma(dot(float4(q1a), x0) + dot(float4(q1b), x1) + dot(float4(q1c), x2) + dot(float4(q1d), x3), s1, xsum * b1);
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
inline float4 bf12_unpack4_u16(uint s, uint c16, ushort eb7) {
    const ushort4 sv = ushort4(as_type<uchar4>(s));
    const ushort4 cv = ushort4(
        ushort(c16 & 15u),
        ushort((c16 >> 4u) & 15u),
        ushort((c16 >> 8u) & 15u),
        ushort((c16 >> 12u) & 15u)
    );
    const ushort4 h = ((sv & ushort(0x80u)) << 8u) | (sv & ushort(0x7Fu)) | (eb7 + (cv << 7u));
    return float4(as_type<bfloat4>(select(h, ushort4(0u), cv == ushort(15u))));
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
    // 4 SGs x 2 rows = 8 rows/TG (TG=128): 8x fewer TGs and 2x less x bandwidth!
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const ushort eb7 = ushort(e_base << 7u);
    const ulong sm_str = (ulong)(K >> 2u);
    const ulong c4_str = (ulong)(K >> 3u);
    const device uint* sm0 = sm + (ulong)r0 * sm_str;
    const device uint* c40 = c4 + (ulong)r0 * c4_str;
    const device uint* sm1 = has1 ? (sm0 + sm_str) : sm0;
    const device uint* c41 = has1 ? (c40 + c4_str) : c40;

    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    const uint k_vec = K & ~511u;
    for (uint col = lane * 16u; col < k_vec; col += 512u) {
        const uint4 smv0 = *(const device uint4*)(sm0 + (col >> 2u));
        const uint2 ccv0 = *(const device uint2*)(c40 + (col >> 3u));
        const float4 w0 = bf12_unpack4_u16(smv0.x, ccv0.x & 0xFFFFu, eb7);
        const float4 w1 = bf12_unpack4_u16(smv0.y, ccv0.x >> 16u, eb7);
        const float4 w2 = bf12_unpack4_u16(smv0.z, ccv0.y & 0xFFFFu, eb7);
        const float4 w3 = bf12_unpack4_u16(smv0.w, ccv0.y >> 16u, eb7);

        float4 u0 = float4(0.0f), u1 = float4(0.0f), u2 = float4(0.0f), u3 = float4(0.0f);
        if (has1) {
            const uint4 smv1 = *(const device uint4*)(sm1 + (col >> 2u));
            const uint2 ccv1 = *(const device uint2*)(c41 + (col >> 3u));
            u0 = bf12_unpack4_u16(smv1.x, ccv1.x & 0xFFFFu, eb7);
            u1 = bf12_unpack4_u16(smv1.y, ccv1.x >> 16u, eb7);
            u2 = bf12_unpack4_u16(smv1.z, ccv1.y & 0xFFFFu, eb7);
            u3 = bf12_unpack4_u16(smv1.w, ccv1.y >> 16u, eb7);
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + col);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            a0[t] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
            if (has1) a1[t] += dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3);
        }
    }
    for (uint col = k_vec + lane * 8u; col < K; col += 256u) {
        const uint2 smv0 = *(const device uint2*)(sm0 + (col >> 2u));
        const uint cc0 = c40[col >> 3u];
        const float4 w0 = bf12_unpack4_u16(smv0.x, cc0 & 0xFFFFu, eb7);
        const float4 w1 = bf12_unpack4_u16(smv0.y, cc0 >> 16u, eb7);
        float4 u0 = float4(0.0f), u1 = float4(0.0f);
        if (has1) {
            const uint2 smv1 = *(const device uint2*)(sm1 + (col >> 2u));
            const uint cc1 = c41[col >> 3u];
            u0 = bf12_unpack4_u16(smv1.x, cc1 & 0xFFFFu, eb7);
            u1 = bf12_unpack4_u16(smv1.y, cc1 >> 16u, eb7);
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + col);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            a0[t] += dot(x0, w0) + dot(x1, w1);
            if (has1) a1[t] += dot(x0, u0) + dot(x1, u1);
        }
    }

    const uint p0 = row_ptr[r0], p1 = row_ptr[r0 + 1u];
    const uint q0 = has1 ? p1 : 0u, q1 = has1 ? row_ptr[r0 + 2u] : 0u;
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const device bfloat* xt = x + (ulong)t * K;
        float s0 = a0[t];
        for (uint p = p0 + lane; p < p1; p += 32u) {
            const uint ep = esc[p];
            s0 += as_type<float>(ep & 0xFFFF0000u) * (float)xt[ep & 0xFFFFu];
        }
        s0 = simd_sum(s0);
        if (lane == 0u) y[(ulong)t * M + r0] = (bfloat)s0;
        if (has1) {
            float s1 = a1[t];
            for (uint p = q0 + lane; p < q1; p += 32u) {
                const uint ep = esc[p];
                s1 += as_type<float>(ep & 0xFFFF0000u) * (float)xt[ep & 0xFFFFu];
            }
            s1 = simd_sum(s1);
            if (lane == 0u) y[(ulong)t * M + r0 + 1u] = (bfloat)s1;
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

// ============================================================================
// 9. Exact Metal 4 GPU Sampling (temp / min_p / top_p / top_k) &
//    Lossless Leviathan Speculative Verification + Residual Sampling
// ============================================================================
struct LamqSampleParams {
    uint  T;
    uint  V;
    float temp;
    float min_p;
    float top_p;
    uint  top_k;
    uint  flags;      // bit0: inclusive_top_p (1=Qwen4 <=, 0=Mistral <); bit1: has_forbid; bit2: write_sparse_q; bit3: has_eval_tok
    uint  n_parts;    // 64
};

// Order-preserving float32 <-> uint32 bijective key (NaN/inf handled cleanly; higher float -> higher uint)
inline uint lamq_f32_to_ord(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float lamq_ord_to_f32(uint k) {
    uint u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    return as_type<float>(u);
}

// Pass 1: Multi-TG max logit per chunk (Grid: (n_parts, T, 1), TG: (256, 1, 1)).
kernel void lamq_sample_max_part_f32(
    const device float* logits     [[buffer(0)]],
    const device uint*  forbid_tok [[buffer(1)]],
    device float*       part_max   [[buffer(2)]], // [T * n_parts]
    constant LamqSampleParams& sp  [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    if (t >= sp.T) return;
    const uint V = sp.V;
    const uint n_parts = sp.n_parts;
    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const bool has_forbid = (sp.flags & 2u) != 0u;
    const uint ftok = has_forbid ? forbid_tok[t] : 0xFFFFFFFFu;
    const device float* row = logits + (ulong)t * V;

    float best = -INFINITY;
    for (uint i = lo + tid; i < hi; i += 256u) {
        if (i == ftok) continue;
        float v = row[i];
        if (v > best) best = v;
    }
    float sm = simd_max(best);
    threadgroup float tg_m[8];
    if (lane == 0u) tg_m[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = tg_m[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        part_max[t * n_parts + blk] = gm;
    }
}

// Pass 1B: Reduce chunk maxes -> row_max[T] and zero atomic cand_cnt[T] + need_radix[T].
// Grid: (T, 1, 1), TG: (64, 1, 1).
kernel void lamq_sample_max_reduce_f32(
    const device float* part_max   [[buffer(0)]],
    device float*       row_max    [[buffer(1)]],
    device uint*        cand_cnt   [[buffer(2)]],
    device uint*        need_radix [[buffer(3)]],
    constant LamqSampleParams& sp  [[buffer(4)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= sp.T) return;
    const uint n_parts = sp.n_parts;
    float v = (tid < n_parts) ? part_max[t * n_parts + tid] : -INFINITY;
    float sm = simd_max(v);
    threadgroup float tg_m[2];
    if (lane == 0u) tg_m[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        row_max[t] = max(tg_m[0], tg_m[1]);
        cand_cnt[t] = 0u;
        need_radix[t] = 0u;
    }
}

// Pass 2: Compute chunk exp sums + collect fast candidates (z >= max(log_min_p, -10.5f), cap 1024/row).
// Grid: (n_parts, T, 1), TG: (256, 1, 1).
kernel void lamq_sample_collect_part_f32(
    const device float* logits     [[buffer(0)]],
    const device uint*  forbid_tok [[buffer(1)]],
    const device float* row_max    [[buffer(2)]],
    device float*       chunk_sum  [[buffer(3)]], // [T * n_parts]: filtered sum (if !need_sort) or unfilt Z (if need_sort)
    device float*       chunk_cmass[[buffer(4)]], // [T * n_parts]: sum exp of collected candidates
    device atomic_uint* cand_cnt   [[buffer(5)]], // [T]
    device uint*        cand_ids   [[buffer(6)]], // [T * 1024]
    device float*       cand_z     [[buffer(7)]], // [T * 1024]
    constant LamqSampleParams& sp  [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    if (t >= sp.T) return;
    const uint V = sp.V;
    const uint n_parts = sp.n_parts;
    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const bool has_forbid = (sp.flags & 2u) != 0u;
    const uint ftok = has_forbid ? forbid_tok[t] : 0xFFFFFFFFu;
    const bool need_sort = (sp.top_k > 0u && sp.top_k < V) || (sp.top_p < 1.0f);
    const bool want_q = (sp.flags & 4u) != 0u;
    const float inv_t = 1.0f / sp.temp;
    const float rm = row_max[t];
    const float log_min_p = (sp.min_p > 0.0f) ? metal::precise::log(sp.min_p) : -1e30f;
    // Collect threshold: when top_k==0 && min_p>0 we can prune below log_min_p; otherwise collect z >= -10.5f.
    const float collect_thr = (!need_sort)
        ? log_min_p
        : ((sp.top_k == 0u && sp.min_p > 0.0f) ? max(log_min_p, -10.5f) : -10.5f);
    const bool do_collect = need_sort || want_q;

    const device float* row = logits + (ulong)t * V;
    float sum_main = 0.0f;
    float sum_cand = 0.0f;
    for (uint i = lo + tid; i < hi; i += 256u) {
        if (i == ftok) continue;
        float z = (row[i] - rm) * inv_t;
        if (!need_sort) {
            if (z >= log_min_p) {
                float e = metal::precise::exp(z);
                sum_main += e;
                if (want_q) {
                    uint pos = atomic_fetch_add_explicit(&cand_cnt[t], 1u, memory_order_relaxed);
                    if (pos < 1024u) {
                        cand_ids[t * 1024u + pos] = i;
                        cand_z[t * 1024u + pos] = z;
                    }
                    sum_cand += e;
                }
            }
        } else {
            float e = metal::precise::exp(z);
            sum_main += e;
            if (z >= collect_thr) {
                uint pos = atomic_fetch_add_explicit(&cand_cnt[t], 1u, memory_order_relaxed);
                if (pos < 1024u) {
                    cand_ids[t * 1024u + pos] = i;
                    cand_z[t * 1024u + pos] = z;
                }
                sum_cand += e;
            }
        }
    }
    float sm = simd_sum(sum_main);
    float sc = simd_sum(sum_cand);
    threadgroup float tg_m[8], tg_c[8];
    if (lane == 0u) { tg_m[sg] = sm; tg_c[sg] = sc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tm = 0.0f, tc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) { tm += tg_m[s]; tc += tg_c[s]; }
        chunk_sum[t * n_parts + blk] = tm;
        chunk_cmass[t * n_parts + blk] = tc;
    }
}

// Pass 3: Fast exact draw (handles 100% of direct min_p/temp cases AND 99.9%+ of top_k/top_p cases via 1024-elem TG bitonic sort!).
// Sets need_radix[t] = 1 ONLY for flat distributions where >1024 tokens are needed for top_p/top_k.
// Also populates row_tau[t], row_zkept[t] so speculative verify can reuse exact distribution parameters!
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void lamq_sample_fast_draw_f32(
    const device float* logits       [[buffer(0)]],
    const device uint*  forbid_tok   [[buffer(1)]],
    const device float* row_max      [[buffer(2)]],
    const device float* chunk_sum    [[buffer(3)]], // [T * n_parts]
    const device float* chunk_cmass  [[buffer(4)]], // [T * n_parts]
    const device uint*  cand_cnt     [[buffer(5)]], // [T]
    const device uint*  cand_ids     [[buffer(6)]], // [T * 1024]
    const device float* cand_z       [[buffer(7)]], // [T * 1024]
    const device float* u_sample     [[buffer(8)]], // [T]
    const device uint*  eval_tok     [[buffer(9)]], // [T] (optional)
    device uint*        out_tok      [[buffer(10)]], // [T]
    device float*       out_prob     [[buffer(11)]], // [T]
    device float*       out_eval_p   [[buffer(12)]], // [T]
    device float*       row_tau      [[buffer(13)]], // [T]: exact logit cutoff (for verify/radix)
    device float*       row_zkept    [[buffer(14)]], // [T]: exact kept exp sum
    device uint*        need_radix   [[buffer(15)]], // [T]
    device uint*        out_q_cnt    [[buffer(16)]], // [T] (optional)
    device uint*        out_q_ids    [[buffer(17)]], // [T * 1024] (optional)
    device float*       out_q_probs  [[buffer(18)]], // [T * 1024] (optional)
    constant LamqSampleParams& sp    [[buffer(19)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= sp.T) return;
    const uint V = sp.V;
    const uint n_parts = sp.n_parts;
    const bool need_sort = (sp.top_k > 0u && sp.top_k < V) || (sp.top_p < 1.0f);
    const bool inclusive_tp = (sp.flags & 1u) != 0u;
    const bool has_forbid = (sp.flags & 2u) != 0u;
    const bool want_q = (sp.flags & 4u) != 0u;
    const bool has_eval = (sp.flags & 8u) != 0u;
    const uint ftok = has_forbid ? forbid_tok[t] : 0xFFFFFFFFu;
    const float inv_t = 1.0f / sp.temp;
    const float rm = row_max[t];
    const float log_min_p = (sp.min_p > 0.0f) ? metal::precise::log(sp.min_p) : -1e30f;

    threadgroup float tg_z[1024];
    threadgroup uint  tg_id[1024];
    threadgroup float tg_cs[64];
    threadgroup float tg_red[8];
    threadgroup uint  tg_win_blk;
    threadgroup float tg_target_rem;
    threadgroup float tg_Z;

    if (!need_sort) {
        // Direct exact fast path: prefix-sum the 64 chunks, then scan ONLY the single winning chunk (~4096 tokens)!
        if (tid < n_parts) tg_cs[tid] = chunk_sum[t * n_parts + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint b = 0u; b < n_parts; ++b) tot += tg_cs[b];
            tg_Z = tot;
            float u = clamp(u_sample[t], 0.0f, 0.99999994f) * tot;
            float acc = 0.0f;
            uint wb = n_parts - 1u;
            for (uint b = 0u; b < n_parts; ++b) {
                if (acc + tg_cs[b] > u || b + 1u == n_parts) { wb = b; break; }
                acc += tg_cs[b];
            }
            tg_win_blk = wb;
            tg_target_rem = max(u - acc, 0.0f);
            row_tau[t] = (sp.min_p > 0.0f) ? (rm + log_min_p * sp.temp) : -INFINITY;
            row_zkept[t] = tot;
            if (has_eval) {
                uint et = eval_tok[t];
                if (et < V && et != ftok) {
                    float ez = (logits[(ulong)t * V + et] - rm) * inv_t;
                    out_eval_p[t] = (ez >= log_min_p && tot > 0.0f) ? (metal::precise::exp(ez) / tot) : 0.0f;
                } else {
                    out_eval_p[t] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scan winning chunk in parallel using 256 threads (each thread scans a contiguous sub-slice of the chunk!)
        const uint chunk = (V + n_parts - 1u) / n_parts;
        const uint wb = tg_win_blk;
        const uint lo = wb * chunk;
        const uint hi = min(V, lo + chunk);
        const uint len = (hi > lo) ? (hi - lo) : 0u;
        const uint per_t = (len + 255u) / 256u;
        const uint t_lo = lo + min(len, tid * per_t);
        const uint t_hi = lo + min(len, (tid + 1u) * per_t);
        const device float* row = logits + (ulong)t * V;

        float my_s = 0.0f;
        uint last_valid = lo;
        float last_e = 0.0f;
        for (uint i = t_lo; i < t_hi; ++i) {
            if (i == ftok) continue;
            float z = (row[i] - rm) * inv_t;
            if (z >= log_min_p) {
                float e = metal::precise::exp(z);
                my_s += e;
                last_valid = i;
                last_e = e;
            }
        }
        // Prefix sum across 256 threads in TG
        float spfx = simd_prefix_exclusive_sum(my_s);
        float ssum = simd_sum(my_s);
        if (lane == 0u) tg_red[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sg_off = 0.0f;
        for (uint s = 0u; s < sg; ++s) sg_off += tg_red[s];
        float start_p = sg_off + spfx;
        float end_p = start_p + my_s;
        float rem = tg_target_rem;

        // First thread with end_p > rem (or last non-empty thread if rounding pushed rem >= sum) wins!
        bool hit = (my_s > 0.0f) && (start_p <= rem && rem < end_p);
        uint hit_tid = hit ? tid : 999u;
        uint min_hit = simd_min(hit_tid);
        uint last_nz = simd_max((my_s > 0.0f) ? tid : 0u);
        if (lane == 0u) {
            tg_id[sg] = min_hit;
            tg_id[8u + sg] = last_nz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint win_tid = 999u, fb_tid = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            win_tid = min(win_tid, tg_id[s]);
            fb_tid = max(fb_tid, tg_id[8u + s]);
        }
        if (win_tid == 999u) win_tid = fb_tid;
        if (tid == win_tid) {
            float acc = start_p;
            uint chosen = last_valid;
            float chosen_e = last_e;
            for (uint i = t_lo; i < t_hi; ++i) {
                if (i == ftok) continue;
                float z = (row[i] - rm) * inv_t;
                if (z >= log_min_p) {
                    float e = metal::precise::exp(z);
                    acc += e;
                    chosen = i;
                    chosen_e = e;
                    if (acc > rem) break;
                }
            }
            out_tok[t] = chosen;
            out_prob[t] = (tg_Z > 0.0f) ? (chosen_e / tg_Z) : 1.0f;
        }
        if (want_q) {
            const uint cnt = cand_cnt[t];
            if (cnt <= 1024u) {
                if (tid == 0u) out_q_cnt[t] = cnt;
                const float inv_z = (tg_Z > 0.0f) ? (1.0f / tg_Z) : 0.0f;
                for (uint i = tid; i < cnt; i += 256u) {
                    out_q_ids[t * 1024u + i] = cand_ids[t * 1024u + i];
                    out_q_probs[t * 1024u + i] = metal::precise::exp(cand_z[t * 1024u + i]) * inv_z;
                }
            } else if (tid == 0u) {
                out_q_cnt[t] = 0xFFFFFFFFu; // signal dense/overflow
            }
        }
        return;
    }

    // Need top_k and/or top_p: check whether collected candidates (<=1024) cover everything exactly!
    if (tid < n_parts) {
        tg_cs[tid] = chunk_sum[t * n_parts + tid];
        tg_z[tid] = chunk_cmass[t * n_parts + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint tg_ok;
    threadgroup float tg_Z_unfilt;
    if (tid == 0u) {
        float zu = 0.0f, cm = 0.0f;
        for (uint b = 0u; b < n_parts; ++b) { zu += tg_cs[b]; cm += tg_z[b]; }
        tg_Z_unfilt = zu;
        uint cnt = cand_cnt[t];
        bool ok = (cnt > 0u) && (cnt <= 1024u);
        if (sp.top_k > 0u && sp.top_k < V) {
            // Exact fast path when cnt >= top_k, OR when all remaining V-cnt tokens sum to <1e-7 of cm (exact FP32 Z_topk == cm) and top_p < 1!
            bool exact_spiky = (sp.top_p < 1.0f) && ((zu - cm) <= 1e-7f * cm) && (cm > sp.top_p * zu);
            if ((cnt < sp.top_k && !exact_spiky) || sp.top_k > 1024u) ok = false;
        } else if (sp.top_p < 1.0f) {
            // If min_p >= exp(-10.5) we already collected 100% of tokens surviving min_p; otherwise require cm > top_p * zu.
            if (!(sp.min_p > 0.0f && log_min_p >= -10.5f) && cm <= sp.top_p * zu) ok = false;
        }
        tg_ok = ok ? 1u : 0u;
        if (!ok) {
            need_radix[t] = 1u;
            row_zkept[t] = zu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_ok == 0u) return;

    // Exact TG-SRAM bitonic sort on N <= 1024 candidates!
    const uint cnt = cand_cnt[t];
    uint N = 1u;
    while (N < cnt) N <<= 1u;
    if (N < 256u) N = 256u; // ensures stride fits neatly across 256 threads (1..4 elems/thread)
    for (uint i = tid; i < N; i += 256u) {
        if (i < cnt) {
            tg_z[i] = cand_z[t * 1024u + i];
            tg_id[i] = cand_ids[t * 1024u + i];
        } else {
            tg_z[i] = -INFINITY;
            tg_id[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel bitonic sort descending by (z, -id)
    for (uint k = 2u; k <= N; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < N; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) != 0u); // i&k==0 -> descending!
                    float za = tg_z[i], zb = tg_z[ixj];
                    uint ia = tg_id[i], ib = tg_id[ixj];
                    bool a_less_b = (za < zb) || (za == zb && ia > ib);
                    bool do_swap = asc ? !a_less_b : a_less_b;
                    if (do_swap) {
                        tg_z[i] = zb; tg_z[ixj] = za;
                        tg_id[i] = ib; tg_id[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Apply exact top_k, top_p, min_p & draw! (Single-threaded scan over <=1024 sorted items in TG SRAM = ~3 us!)
    if (tid == 0u) {
        uint limit = cnt;
        if (sp.top_k > 0u && sp.top_k < limit) limit = sp.top_k;
        float z_denom = tg_Z_unfilt;
        if (sp.top_k > 0u && sp.top_k < V) {
            float ztk = 0.0f;
            for (uint i = 0u; i < limit; ++i) ztk += metal::precise::exp(tg_z[i]);
            z_denom = ztk;
        }
        const float inv_denom = (z_denom > 0.0f) ? (1.0f / z_denom) : 0.0f;
        float prior = 0.0f;
        float z_kept = 0.0f;
        uint n_kept = 0u;
        float last_kept_z = tg_z[0];
        for (uint i = 0u; i < limit; ++i) {
            float zi = tg_z[i];
            float ei = metal::precise::exp(zi);
            float pi = ei * inv_denom;
            bool keep_tp = (sp.top_p >= 1.0f) || (i == 0u) || (inclusive_tp ? (prior <= sp.top_p) : (prior < sp.top_p));
            bool keep_mp = (sp.min_p <= 0.0f) || (zi >= log_min_p);
            prior += pi;
            if (keep_tp && keep_mp) {
                tg_z[n_kept] = ei;
                tg_id[n_kept] = tg_id[i];
                z_kept += ei;
                last_kept_z = zi;
                ++n_kept;
            } else if (!keep_tp && !keep_mp) {
                break;
            }
        }
        if (n_kept == 0u) {
            tg_z[0] = 1.0f;
            n_kept = 1u;
            z_kept = 1.0f;
        }
        row_tau[t] = rm + last_kept_z * sp.temp;
        row_zkept[t] = z_kept;
        const float inv_zk = 1.0f / max(z_kept, 1e-30f);
        float u = clamp(u_sample[t], 0.0f, 0.99999994f) * z_kept;
        float acc = 0.0f;
        uint chosen = tg_id[n_kept - 1u];
        float chosen_e = tg_z[n_kept - 1u];
        for (uint i = 0u; i < n_kept; ++i) {
            acc += tg_z[i];
            if (acc > u) {
                chosen = tg_id[i];
                chosen_e = tg_z[i];
                break;
            }
        }
        out_tok[t] = chosen;
        out_prob[t] = chosen_e * inv_zk;
        if (has_eval) {
            uint et = eval_tok[t];
            float ep = 0.0f;
            for (uint i = 0u; i < n_kept; ++i) {
                if (tg_id[i] == et) { ep = tg_z[i] * inv_zk; break; }
            }
            out_eval_p[t] = ep;
        }
        if (want_q) {
            out_q_cnt[t] = n_kept;
            for (uint i = 0u; i < n_kept; ++i) {
                out_q_ids[t * 1024u + i] = tg_id[i];
                out_q_probs[t * 1024u + i] = tg_z[i] * inv_zk;
            }
        }
    }
}

// ============================================================================
// Exact 256-bin Radix Threshold Fallback (runs ONLY for rare flat distributions
// where >1024 tokens participate in top_p or top_k > 1024!)
// ============================================================================
struct LamqRadixState {
    uint  prefix;       // known upper bits of threshold ord key
    uint  shift;        // 24, 16, 8, 0
    uint  cnt_above;    // count strictly above current prefix
    float mass_above;   // exp mass strictly above current prefix
    uint  mode;         // 0 = find top_k cutoff, 1 = find top_p cutoff
    uint  k_target;     // top_k
    float p_target;     // top_p * Z_denom
    uint  tau_k_ord;    // resolved top_k ord key (0 if disabled)
    uint  tau_k_ties;   // how many ties at tau_k_ord to keep
    float z_denom;      // Z_unfilt (or Z_topk)
    uint  tau_p_ord;    // resolved top_p ord key
    uint  tau_p_ties;   // how many ties at tau_p_ord to keep
};

// Clear histogram buffers [T * 256] (cnt + mass)
kernel void lamq_radix_zero_hist(
    device uint*  hist_cnt  [[buffer(0)]],
    device float* hist_mass [[buffer(1)]],
    constant uint& total    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < total) { hist_cnt[gid] = 0u; hist_mass[gid] = 0.0f; }
}

// Histogram one byte (shift = 24, 16, 8, 0) for rows with need_radix[t] != 0.
// Grid: (n_parts, T, 1), TG: (256, 1, 1).
kernel void lamq_radix_hist_pass(
    const device float*         logits     [[buffer(0)]],
    const device uint*          forbid_tok [[buffer(1)]],
    const device float*         row_max    [[buffer(2)]],
    const device uint*          need_radix [[buffer(3)]],
    const device LamqRadixState* rstate    [[buffer(4)]],
    device atomic_uint*         hist_cnt   [[buffer(5)]], // [T * 256]
    device atomic_float*        hist_mass  [[buffer(6)]], // [T * 256]
    constant LamqSampleParams&  sp         [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    if (t >= sp.T || need_radix[t] == 0u) return;

    const LamqRadixState st = rstate[t];
    const uint V = sp.V;
    const uint chunk = (V + sp.n_parts - 1u) / sp.n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const bool has_forbid = (sp.flags & 2u) != 0u;
    const uint ftok = has_forbid ? forbid_tok[t] : 0xFFFFFFFFu;
    const float rm = row_max[t];
    const float inv_t = 1.0f / sp.temp;
    const uint mask = (st.shift == 24u) ? 0u : (~((1u << (st.shift + 8u)) - 1u));
    const device float* row = logits + (ulong)t * V;

    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_mass[256];
    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_mass[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lo + tid; i < hi; i += 256u) {
        if (i == ftok) continue;
        float v = row[i];
        uint ord = lamq_f32_to_ord(v);
        if (st.mode == 1u && sp.top_k > 0u && sp.top_k < V && ord < st.tau_k_ord) continue;
        if ((ord & mask) == st.prefix) {
            uint bin = (ord >> st.shift) & 255u;
            atomic_fetch_add_explicit(&tg_cnt[bin], 1u, memory_order_relaxed);
            if (st.mode == 1u || sp.top_p < 1.0f) {
                float e = metal::precise::exp((v - rm) * inv_t);
                uint expected = atomic_load_explicit(&tg_mass[bin], memory_order_relaxed);
                while (!atomic_compare_exchange_weak_explicit(
                    &tg_mass[bin], &expected, as_type<uint>(as_type<float>(expected) + e),
                    memory_order_relaxed, memory_order_relaxed)) {}
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
    if (c > 0u) atomic_fetch_add_explicit(&hist_cnt[t * 256u + tid], c, memory_order_relaxed);
    float m = as_type<float>(atomic_load_explicit(&tg_mass[tid], memory_order_relaxed));
    if (m != 0.0f) atomic_fetch_add_explicit(&hist_mass[t * 256u + tid], m, memory_order_relaxed);
}

// Advance radix state one byte (Grid: (T, 1, 1), TG: (1, 1, 1)).
kernel void lamq_radix_step(
    const device uint*         need_radix [[buffer(0)]],
    const device uint*         hist_cnt   [[buffer(1)]],
    const device float*        hist_mass  [[buffer(2)]],
    device LamqRadixState*     rstate     [[buffer(3)]],
    constant LamqSampleParams& sp         [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]]
) {
    if (t >= sp.T || need_radix[t] == 0u) return;
    LamqRadixState st = rstate[t];
    const bool inclusive_tp = (sp.flags & 1u) != 0u;
    uint ca = st.cnt_above;
    float ma = st.mass_above;
    uint chosen_bin = 0u;
    if (st.mode == 0u) {
        // Finding top_k cutoff
        for (int b = 255; b >= 0; --b) {
            uint c = hist_cnt[t * 256u + (uint)b];
            float m = hist_mass[t * 256u + (uint)b];
            if (ca + c >= st.k_target) {
                chosen_bin = (uint)b;
                break;
            }
            ca += c;
            ma += m;
        }
        st.prefix |= (chosen_bin << st.shift);
        st.cnt_above = ca;
        st.mass_above = ma;
        if (st.shift == 0u) {
            st.tau_k_ord = st.prefix;
            st.tau_k_ties = (st.k_target > ca) ? (st.k_target - ca) : 0u;
            // Compute exact Z over top_k items (strictly above + tie fraction)
            float tie_v = lamq_ord_to_f32(st.tau_k_ord);
            uint tie_c = hist_cnt[t * 256u + chosen_bin];
            float tie_m = hist_mass[t * 256u + chosen_bin];
            float tie_each = (tie_c > 0u) ? (tie_m / (float)tie_c) : 0.0f;
            st.z_denom = ma + (float)st.tau_k_ties * tie_each;
            (void)tie_v;
            if (sp.top_p < 1.0f) {
                st.mode = 1u;
                st.prefix = 0u;
                st.shift = 24u;
                st.cnt_above = 0u;
                st.mass_above = 0.0f;
                st.p_target = sp.top_p * st.z_denom;
            }
        } else {
            st.shift -= 8u;
        }
    } else {
        // Finding top_p cutoff
        for (int b = 255; b >= 0; --b) {
            uint c = hist_cnt[t * 256u + (uint)b];
            float m = hist_mass[t * 256u + (uint)b];
            bool crossed = inclusive_tp ? (ma + m > st.p_target) : (ma + m >= st.p_target);
            if (crossed || b == 0) {
                chosen_bin = (uint)b;
                break;
            }
            ca += c;
            ma += m;
        }
        st.prefix |= (chosen_bin << st.shift);
        st.cnt_above = ca;
        st.mass_above = ma;
        if (st.shift == 0u) {
            st.tau_p_ord = st.prefix;
            uint tie_c = hist_cnt[t * 256u + chosen_bin];
            float tie_m = hist_mass[t * 256u + chosen_bin];
            float tie_each = (tie_c > 0u) ? (tie_m / (float)tie_c) : 0.0f;
            float rem_m = max(st.p_target - ma, 0.0f);
            uint keep_ties = (tie_each > 0.0f) ? (uint)ceil(rem_m / tie_each) : 1u;
            if (inclusive_tp && tie_each > 0.0f && ma + (float)keep_ties * tie_each <= st.p_target) keep_ties += 1u;
            st.tau_p_ties = clamp(keep_ties, 1u, max(tie_c, 1u));
        } else {
            st.shift -= 8u;
        }
    }
    rstate[t] = st;
}

// Compute chunk sums after radix threshold resolved (Grid: (n_parts, T, 1), TG: (256, 1, 1)).
kernel void lamq_radix_sum_part_f32(
    const device float*          logits     [[buffer(0)]],
    const device uint*           forbid_tok [[buffer(1)]],
    const device float*          row_max    [[buffer(2)]],
    const device uint*           need_radix [[buffer(3)]],
    const device LamqRadixState* rstate     [[buffer(4)]],
    device float*                chunk_sum  [[buffer(5)]],
    device uint*                 chunk_ties [[buffer(6)]],
    constant LamqSampleParams&   sp         [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    if (t >= sp.T || need_radix[t] == 0u) return;
    const LamqRadixState st = rstate[t];
    const uint V = sp.V;
    const uint chunk = (V + sp.n_parts - 1u) / sp.n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const bool has_forbid = (sp.flags & 2u) != 0u;
    const uint ftok = has_forbid ? forbid_tok[t] : 0xFFFFFFFFu;
    const float rm = row_max[t];
    const float inv_t = 1.0f / sp.temp;
    const float min_v_mp = (sp.min_p > 0.0f) ? (rm + metal::precise::log(sp.min_p) * sp.temp) : -INFINITY;
    const uint mp_ord = (sp.min_p > 0.0f) ? lamq_f32_to_ord(min_v_mp) : 0u;

    uint cut_ord = mp_ord;
    if (sp.top_k > 0u && sp.top_k < V && st.tau_k_ord > cut_ord) cut_ord = st.tau_k_ord;
    if (sp.top_p < 1.0f && st.tau_p_ord > cut_ord) cut_ord = st.tau_p_ord;

    const device float* row = logits + (ulong)t * V;
    float sm = 0.0f;
    uint tc = 0u;
    for (uint i = lo + tid; i < hi; i += 256u) {
        if (i == ftok) continue;
        float v = row[i];
        uint ord = lamq_f32_to_ord(v);
        if (ord > cut_ord) {
            sm += metal::precise::exp((v - rm) * inv_t);
        } else if (ord == cut_ord) {
            tc += 1u;
        }
    }
    float s = simd_sum(sm);
    uint c = simd_sum(tc);
    threadgroup float tg_s[8];
    threadgroup uint  tg_c[8];
    if (lane == 0u) { tg_s[sg] = s; tg_c[sg] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ts = 0.0f; uint tcc = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) { ts += tg_s[k]; tcc += tg_c[k]; }
        chunk_sum[t * sp.n_parts + blk] = ts;
        chunk_ties[t * sp.n_parts + blk] = tcc;
    }
}

// Finalize draw for radix fallback rows (Grid: (T, 1, 1), TG: (256, 1, 1)).
kernel void lamq_radix_draw_f32(
    const device float*          logits     [[buffer(0)]],
    const device uint*           forbid_tok [[buffer(1)]],
    const device float*          row_max    [[buffer(2)]],
    const device uint*           need_radix [[buffer(3)]],
    const device LamqRadixState* rstate     [[buffer(4)]],
    const device float*          chunk_sum  [[buffer(5)]],
    const device uint*           chunk_ties [[buffer(6)]],
    const device float*          u_sample   [[buffer(7)]],
    const device uint*           eval_tok   [[buffer(8)]],
    device uint*                 out_tok    [[buffer(9)]],
    device float*                out_prob   [[buffer(10)]],
    device float*                out_eval_p [[buffer(11)]],
    device float*                row_tau    [[buffer(12)]],
    device float*                row_zkept  [[buffer(13)]],
    constant LamqSampleParams&   sp         [[buffer(14)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= sp.T || need_radix[t] == 0u) return;
    const LamqRadixState st = rstate[t];
    const uint V = sp.V;
    const uint n_parts = sp.n_parts;
    const bool has_forbid = (sp.flags & 2u) != 0u;
    const bool has_eval = (sp.flags & 8u) != 0u;
    const uint ftok = has_forbid ? forbid_tok[t] : 0xFFFFFFFFu;
    const float rm = row_max[t];
    const float inv_t = 1.0f / sp.temp;
    const float min_v_mp = (sp.min_p > 0.0f) ? (rm + metal::precise::log(sp.min_p) * sp.temp) : -INFINITY;
    const uint mp_ord = (sp.min_p > 0.0f) ? lamq_f32_to_ord(min_v_mp) : 0u;

    uint cut_ord = mp_ord;
    uint tie_budget = 0xFFFFFFFFu;
    if (sp.top_k > 0u && sp.top_k < V && st.tau_k_ord >= cut_ord) {
        if (st.tau_k_ord > cut_ord) tie_budget = st.tau_k_ties;
        else tie_budget = min(tie_budget, st.tau_k_ties);
        cut_ord = st.tau_k_ord;
    }
    if (sp.top_p < 1.0f && st.tau_p_ord >= cut_ord) {
        if (st.tau_p_ord > cut_ord) tie_budget = st.tau_p_ties;
        else tie_budget = min(tie_budget, st.tau_p_ties);
        cut_ord = st.tau_p_ord;
    }
    const float cut_val = lamq_ord_to_f32(cut_ord);
    const float tie_exp = metal::precise::exp((cut_val - rm) * inv_t);

    threadgroup float tg_cs[64];
    threadgroup uint  tg_ties_before[64];
    threadgroup uint  tg_win_blk;
    threadgroup float tg_target_rem;
    threadgroup float tg_Z;

    if (tid == 0u) {
        float tot = 0.0f;
        uint ties_acc = 0u;
        for (uint b = 0u; b < n_parts; ++b) {
            uint bt = chunk_ties[t * n_parts + b];
            uint kept_t = (ties_acc < tie_budget) ? min(bt, tie_budget - ties_acc) : 0u;
            tg_ties_before[b] = ties_acc;
            float bsum = chunk_sum[t * n_parts + b] + (float)kept_t * tie_exp;
            tg_cs[b] = bsum;
            tot += bsum;
            ties_acc += bt;
        }
        tg_Z = tot;
        row_tau[t] = cut_val;
        row_zkept[t] = tot;
        float u = clamp(u_sample[t], 0.0f, 0.99999994f) * tot;
        float acc = 0.0f;
        uint wb = n_parts - 1u;
        for (uint b = 0u; b < n_parts; ++b) {
            if (acc + tg_cs[b] > u || b + 1u == n_parts) { wb = b; break; }
            acc += tg_cs[b];
        }
        tg_win_blk = wb;
        tg_target_rem = max(u - acc, 0.0f);
        if (has_eval) {
            uint et = eval_tok[t];
            float ep = 0.0f;
            if (et < V && et != ftok && tot > 0.0f) {
                float ev = logits[(ulong)t * V + et];
                uint eord = lamq_f32_to_ord(ev);
                if (eord > cut_ord) ep = metal::precise::exp((ev - rm) * inv_t) / tot;
                else if (eord == cut_ord && tie_budget > 0u) {
                    // Exact rank check among ties before et
                    uint chunk = (V + n_parts - 1u) / n_parts;
                    uint eblk = et / chunk;
                    uint tb = tg_ties_before[eblk];
                    const device float* row = logits + (ulong)t * V;
                    for (uint i = eblk * chunk; i < et; ++i) {
                        if (i != ftok && lamq_f32_to_ord(row[i]) == cut_ord) ++tb;
                    }
                    if (tb < tie_budget) ep = tie_exp / tot;
                }
            }
            out_eval_p[t] = ep;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scan winning chunk sequentially in tid==0 (<=4096 items, ~10 us, rare flat fallback only!)
    if (tid == 0u) {
        const uint chunk = (V + n_parts - 1u) / n_parts;
        const uint wb = tg_win_blk;
        const uint lo = wb * chunk;
        const uint hi = min(V, lo + chunk);
        uint tb = tg_ties_before[wb];
        float acc = 0.0f;
        float rem = tg_target_rem;
        uint chosen = lo;
        float chosen_e = 0.0f;
        const device float* row = logits + (ulong)t * V;
        for (uint i = lo; i < hi; ++i) {
            if (i == ftok) continue;
            float v = row[i];
            uint ord = lamq_f32_to_ord(v);
            float e = 0.0f;
            if (ord > cut_ord) {
                e = metal::precise::exp((v - rm) * inv_t);
            } else if (ord == cut_ord) {
                if (tb < tie_budget) e = tie_exp;
                ++tb;
            }
            if (e > 0.0f) {
                acc += e;
                chosen = i;
                chosen_e = e;
                if (acc > rem) break;
            }
        }
        out_tok[t] = chosen;
        out_prob[t] = (tg_Z > 0.0f) ? (chosen_e / tg_Z) : 1.0f;
    }
}

// ============================================================================
// Exact GPU Residual Distribution Sampler for Leviathan Speculative Rejection
// Given rejected row m (with row_max[m], row_tau[m], row_zkept[m]) and dense
// draft probabilities q_dense[V] (scattered from sparse/subset q_m), draws from
// max(p_m(x) - q_m(x), 0) in 2 tiny multi-TG passes (~20 us on 262K vocab)!
// ============================================================================
kernel void lamq_scatter_q_f32(
    const device uint*  q_ids   [[buffer(0)]],
    const device float* q_probs [[buffer(1)]],
    device float*       q_dense [[buffer(2)]],
    constant uint4&     cfg     [[buffer(3)]], // x=count, y=V
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.x) return;
    uint id = q_ids[gid];
    if (id < cfg.y) q_dense[id] = q_probs[gid];
}

// Pass 1: Compute per-chunk residual sum max(p_m(i) - q_dense[i], 0) (Grid: (64, 1, 1), TG: (256, 1, 1)).
kernel void lamq_residual_sum_part_f32(
    const device float* logits    [[buffer(0)]], // row m base pointer
    const device float* q_dense   [[buffer(1)]], // [V]
    device float*       chunk_sum [[buffer(2)]], // [64]
    constant float4&    fcfg      [[buffer(3)]], // x=row_max, y=inv_t, z=row_tau, w=inv_zkept
    constant uint4&     ucfg      [[buffer(4)]], // x=V, y=n_parts, z=has_tau(1), w=0
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint V = ucfg.x;
    const uint n_parts = ucfg.y;
    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const float rm = fcfg.x, inv_t = fcfg.y, tau = fcfg.z, inv_zk = fcfg.w;
    float s = 0.0f;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float v = logits[i];
        float p = (v >= tau) ? (metal::precise::exp((v - rm) * inv_t) * inv_zk) : 0.0f;
        float r = max(p - q_dense[i], 0.0f);
        s += r;
    }
    s = simd_sum(s);
    threadgroup float tg_s[8];
    if (lane == 0u) tg_s[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tot += tg_s[k];
        chunk_sum[blk] = tot;
    }
}

// Pass 2: Draw exact token from residual chunk (Grid: (1, 1, 1), TG: (256, 1, 1)).
kernel void lamq_residual_draw_f32(
    const device float* logits       [[buffer(0)]],
    const device float* q_dense      [[buffer(1)]],
    const device float* chunk_sum    [[buffer(2)]],
    device uint*        out_tok      [[buffer(3)]],
    device float*       out_res_sum  [[buffer(4)]],
    constant float4&    fcfg         [[buffer(5)]], // x=row_max, y=inv_t, z=row_tau, w=inv_zkept
    constant float4&    fcfg2        [[buffer(6)]], // x=u_final
    constant uint4&     ucfg         [[buffer(7)]], // x=V, y=n_parts, z=fallback_tok
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint V = ucfg.x;
    const uint n_parts = ucfg.y;
    const float rm = fcfg.x, inv_t = fcfg.y, tau = fcfg.z, inv_zk = fcfg.w;
    threadgroup float tg_cs[64];
    threadgroup float tg_red[8];
    threadgroup uint  tg_id[16];
    threadgroup uint  tg_win_blk;
    threadgroup float tg_rem;
    threadgroup float tg_tot;
    if (tid < n_parts) tg_cs[tid] = chunk_sum[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint b = 0u; b < n_parts; ++b) tot += tg_cs[b];
        tg_tot = tot;
        out_res_sum[0] = tot;
        if (tot <= 0.0f) {
            out_tok[0] = ucfg.z;
            tg_win_blk = 0xFFFFFFFFu;
        } else {
            float u = clamp(fcfg2.x, 0.0f, 0.99999994f) * tot;
            float acc = 0.0f;
            uint wb = n_parts - 1u;
            for (uint b = 0u; b < n_parts; ++b) {
                if (acc + tg_cs[b] > u || b + 1u == n_parts) { wb = b; break; }
                acc += tg_cs[b];
            }
            tg_win_blk = wb;
            tg_rem = max(u - acc, 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_win_blk == 0xFFFFFFFFu) return;

    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = tg_win_blk * chunk;
    const uint hi = min(V, lo + chunk);
    const uint len = (hi > lo) ? (hi - lo) : 0u;
    const uint per_t = (len + 255u) / 256u;
    const uint t_lo = lo + min(len, tid * per_t);
    const uint t_hi = lo + min(len, (tid + 1u) * per_t);

    float my_s = 0.0f;
    uint last_valid = ucfg.z;
    for (uint i = t_lo; i < t_hi; ++i) {
        float v = logits[i];
        float p = (v >= tau) ? (metal::precise::exp((v - rm) * inv_t) * inv_zk) : 0.0f;
        float r = max(p - q_dense[i], 0.0f);
        if (r > 0.0f) { my_s += r; last_valid = i; }
    }
    float spfx = simd_prefix_exclusive_sum(my_s);
    float ssum = simd_sum(my_s);
    if (lane == 0u) tg_red[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sg_off = 0.0f;
    for (uint s = 0u; s < sg; ++s) sg_off += tg_red[s];
    float start_p = sg_off + spfx;
    float end_p = start_p + my_s;
    float rem = tg_rem;
    uint min_hit = simd_min((my_s > 0.0f && start_p <= rem && rem < end_p) ? tid : 999u);
    uint last_nz = simd_max((my_s > 0.0f) ? tid : 0u);
    if (lane == 0u) { tg_id[sg] = min_hit; tg_id[8u + sg] = last_nz; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint win_tid = 999u, fb_tid = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        win_tid = min(win_tid, tg_id[s]);
        fb_tid = max(fb_tid, tg_id[8u + s]);
    }
    if (win_tid == 999u) win_tid = fb_tid;
    if (tid == win_tid) {
        float acc = start_p;
        uint chosen = last_valid;
        for (uint i = t_lo; i < t_hi; ++i) {
            float v = logits[i];
            float p = (v >= tau) ? (metal::precise::exp((v - rm) * inv_t) * inv_zk) : 0.0f;
            float r = max(p - q_dense[i], 0.0f);
            if (r > 0.0f) {
                acc += r;
                chosen = i;
                if (acc > rem) break;
            }
        }
        out_tok[0] = chosen;
    }
}

#if __METAL_VERSION__ >= 400
// ============================================================================
// Apple Silicon Metal 4 Neural Accelerator (NAX) GEMM Primitives (T >= 8)
// Uses `mpp::tensor_ops::matmul2d` for BF16 and on-the-fly dequantized
// Q8_G64 / Q6_G64 / Q4_G64 (group_size=64) linear projections.
// Grid: (ceil(M / 256), ceil(T / 16), 1), TG: (128, 1, 1) [BF16]
// Grid: (ceil(M / 64),  ceil(T / 16), 1), TG: (128, 1, 1) [Q8/Q6/Q4]
// ============================================================================

// Dense BF16 GEMM: Y[T, M] = X[T, K] @ W[M, K]^T (exact FP32 accumulation -> BF16)
template <int BM>
inline void impl_nax_bf16_gemm(
    const device bfloat* X,
    const device bfloat* W,
    device bfloat*       Y,
    Dims4                d,
    uint2                tg,
    uint                 sg
) {
    const int T = (int)d.T, M = (int)d.M, K = (int)d.K;
    const int t0 = (int)tg.y * BM;
    const int m0 = (int)(tg.x * 4u + sg) * 64;
    if (t0 >= T || m0 >= M) return;
    const int rows = min(BM, T - t0);
    const int cols = min(64, M - m0);

    using ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using str_t = array<int64_t, 2>;
    using tens_t = tensor<device bfloat, ext_t, tensor_inline>;

    tens_t tX((device bfloat*)(X + (int64_t)t0 * K), ext_t(K, rows), str_t{1, K});
    tens_t tW((device bfloat*)(W + (int64_t)m0 * K), ext_t(K, cols), str_t{1, K});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto x0 = tX.template slice<32, BM>(0, 0);
    auto w0 = tW.template slice<32, 64>(0, 0);
    using x_t = decltype(x0);
    using w_t = decltype(w0);
    auto D = op.template get_destination_cooperative_tensor<x_t, w_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    if (rows == BM && cols == 64 && (K & 31) == 0) {
        for (int k = 0; k < K; k += 32) {
            auto xk = tX.template slice<32, BM>(k, 0);
            auto wk = tW.template slice<32, 64>(k, 0);
            op.run(xk, wk, D);
        }
        auto Dout = op.template get_destination_cooperative_tensor<x_t, w_t, bfloat>();
        #pragma unroll
        for (uint16_t i = 0; i < D.get_capacity(); ++i) Dout[i] = (bfloat)D[i];
        using out_t = tensor<device bfloat, extents<int, 64, BM>, tensor_inline>;
        out_t tY(Y + (int64_t)t0 * M + m0, extents<int, 64, BM>(), str_t{1, M});
        Dout.store(tY);
    } else {
        for (int k = 0; k < K; k += 32) {
            const int klen = min(32, K - k);
            tens_t vX((device bfloat*)(X + (int64_t)t0 * K + k), ext_t(klen, rows), str_t{1, K});
            tens_t vW((device bfloat*)(W + (int64_t)m0 * K + k), ext_t(klen, cols), str_t{1, K});
            op.run(vX, vW, D);
        }
        auto Dout = op.template get_destination_cooperative_tensor<x_t, w_t, bfloat>();
        #pragma unroll
        for (uint16_t i = 0; i < D.get_capacity(); ++i) Dout[i] = (bfloat)D[i];
        tens_t tY(Y + (int64_t)t0 * M + m0, ext_t(cols, rows), str_t{1, M});
        Dout.store(tY);
    }
}

kernel void lamq_nax_bf16_gemm(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Dims4& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]
) { impl_nax_bf16_gemm<16>(X, W, Y, d, tg, sg); }

kernel void lamq_nax8_bf16_gemm(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Dims4& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]
) { impl_nax_bf16_gemm<8>(X, W, Y, d, tg, sg); }

// Quantized Q8/Q6/Q4 (group_size=64) NAX GEMM: dequantizes 1 quant group (64 cols x 64 rows = 8 KiB)
// cooperatively across 4 simdgroups (128 threads -> 2 threads/row, 32 weights/thread), then runs
// two BMx64x32 `mpp::tensor_ops::matmul2d` NAX steps directly from threadgroup SRAM!
template <uint BITS, int BM>
inline void impl_nax_quant_g64_gemm(
    const device bfloat* X,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       Y,
    Dims4                d,
    uint2                tg,
    uint                 tid,
    threadgroup bfloat*  tg_w // [64 * 64]
) {
    const int T = (int)d.T, M = (int)d.M, K = (int)d.K;
    const int t0 = (int)tg.y * BM;
    const int m0 = (int)tg.x * 64;
    if (t0 >= T || m0 >= M) return;
    const int rows = min(BM, T - t0);
    const int cols = min(64, M - m0);
    const uint gpr = d.K >> 6u;

    const uint local_row = tid >> 1u;   // 0..63
    const uint half_c    = tid & 1u;    // 0 -> cols 0..31, 1 -> cols 32..63
    const uint row_idx   = (uint)m0 + local_row;
    const bool valid_r   = (row_idx < d.M);

    using dev_ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using tg_ext_t  = extents<int, 32, 64>;
    using str_t     = array<int64_t, 2>;
    using dev_t     = tensor<device bfloat, dev_ext_t, tensor_inline>;
    using tg_t      = tensor<threadgroup bfloat, tg_ext_t, tensor_inline>;

    dev_t tX((device bfloat*)(X + (int64_t)t0 * K), dev_ext_t(K, rows), str_t{1, K});
    tg_t tW0(tg_w, tg_ext_t(), str_t{1, 64});
    tg_t tW1(tg_w + 32, tg_ext_t(), str_t{1, 64});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto x_ref = tX.template slice<32, BM>(0, 0);
    using x_t = decltype(x_ref);
    auto D = op.template get_destination_cooperative_tensor<x_t, tg_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    const uint wpr_q8 = d.K >> 2u;
    const uint wpr_q6 = (d.K * 3u) >> 4u;
    const uint wpr_q5 = (d.K * 5u) >> 5u;
    const uint wpr_q4 = d.K >> 3u;

    for (uint g = 0u; g < gpr; ++g) {
        threadgroup bfloat* dst = tg_w + local_row * 64u + half_c * 32u;
        if (valid_r) {
            const float s = (float)scales[(ulong)row_idx * gpr + g];
            const float b = (float)biases[(ulong)row_idx * gpr + g];
            if (BITS == 8u) {
                const device uint4* wp = (const device uint4*)(wq + (ulong)row_idx * wpr_q8 + g * 16u + half_c * 8u);
                const uint4 p0 = wp[0], p1 = wp[1];
                const uint words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uint w = words[i];
                    dst[i * 4u + 0u] = (bfloat)fma((float)(w & 255u), s, b);
                    dst[i * 4u + 1u] = (bfloat)fma((float)((w >> 8u) & 255u), s, b);
                    dst[i * 4u + 2u] = (bfloat)fma((float)((w >> 16u) & 255u), s, b);
                    dst[i * 4u + 3u] = (bfloat)fma((float)(w >> 24u), s, b);
                }
            } else if (BITS == 6u) {
                const device uint* wp = wq + (ulong)row_idx * wpr_q6 + g * 12u + half_c * 6u;
                #pragma unroll
                for (uint p = 0u; p < 2u; ++p) {
                    const uint u0 = wp[p * 3u + 0u], u1 = wp[p * 3u + 1u], u2 = wp[p * 3u + 2u];
                    float4 q0, q1, q2, q3;
                    unpack_q6_16_raw(u0, u1, u2, q0, q1, q2, q3);
                    const uint o = p * 16u;
                    dst[o +  0u] = (bfloat)fma(q0.x, s, b); dst[o +  1u] = (bfloat)fma(q0.y, s, b);
                    dst[o +  2u] = (bfloat)fma(q0.z, s, b); dst[o +  3u] = (bfloat)fma(q0.w, s, b);
                    dst[o +  4u] = (bfloat)fma(q1.x, s, b); dst[o +  5u] = (bfloat)fma(q1.y, s, b);
                    dst[o +  6u] = (bfloat)fma(q1.z, s, b); dst[o +  7u] = (bfloat)fma(q1.w, s, b);
                    dst[o +  8u] = (bfloat)fma(q2.x, s, b); dst[o +  9u] = (bfloat)fma(q2.y, s, b);
                    dst[o + 10u] = (bfloat)fma(q2.z, s, b); dst[o + 11u] = (bfloat)fma(q2.w, s, b);
                    dst[o + 12u] = (bfloat)fma(q3.x, s, b); dst[o + 13u] = (bfloat)fma(q3.y, s, b);
                    dst[o + 14u] = (bfloat)fma(q3.z, s, b); dst[o + 15u] = (bfloat)fma(q3.w, s, b);
                }
            } else if (BITS == 5u) {
                const device uint* wp = wq + (ulong)row_idx * wpr_q5 + g * 10u + half_c * 5u;
                const uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3], u4 = wp[4];
                float4 q0, q1, q2, q3;
                unpack_q5_16_raw(u0, u1, u2, q0, q1, q2, q3);
                dst[ 0u] = (bfloat)fma(q0.x, s, b); dst[ 1u] = (bfloat)fma(q0.y, s, b);
                dst[ 2u] = (bfloat)fma(q0.z, s, b); dst[ 3u] = (bfloat)fma(q0.w, s, b);
                dst[ 4u] = (bfloat)fma(q1.x, s, b); dst[ 5u] = (bfloat)fma(q1.y, s, b);
                dst[ 6u] = (bfloat)fma(q1.z, s, b); dst[ 7u] = (bfloat)fma(q1.w, s, b);
                dst[ 8u] = (bfloat)fma(q2.x, s, b); dst[ 9u] = (bfloat)fma(q2.y, s, b);
                dst[10u] = (bfloat)fma(q2.z, s, b); dst[11u] = (bfloat)fma(q2.w, s, b);
                dst[12u] = (bfloat)fma(q3.x, s, b); dst[13u] = (bfloat)fma(q3.y, s, b);
                dst[14u] = (bfloat)fma(q3.z, s, b); dst[15u] = (bfloat)fma(q3.w, s, b);
                unpack_q5_16_raw((u2 >> 16u) | (u3 << 16u), (u3 >> 16u) | (u4 << 16u), u4 >> 16u, q0, q1, q2, q3);
                dst[16u] = (bfloat)fma(q0.x, s, b); dst[17u] = (bfloat)fma(q0.y, s, b);
                dst[18u] = (bfloat)fma(q0.z, s, b); dst[19u] = (bfloat)fma(q0.w, s, b);
                dst[20u] = (bfloat)fma(q1.x, s, b); dst[21u] = (bfloat)fma(q1.y, s, b);
                dst[22u] = (bfloat)fma(q1.z, s, b); dst[23u] = (bfloat)fma(q1.w, s, b);
                dst[24u] = (bfloat)fma(q2.x, s, b); dst[25u] = (bfloat)fma(q2.y, s, b);
                dst[26u] = (bfloat)fma(q2.z, s, b); dst[27u] = (bfloat)fma(q2.w, s, b);
                dst[28u] = (bfloat)fma(q3.x, s, b); dst[29u] = (bfloat)fma(q3.y, s, b);
                dst[30u] = (bfloat)fma(q3.z, s, b); dst[31u] = (bfloat)fma(q3.w, s, b);
            } else {
                const uint4 p = *(const device uint4*)(wq + (ulong)row_idx * wpr_q4 + g * 8u + half_c * 4u);
                const uint words[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint w = words[i];
                    dst[i * 8u + 0u] = (bfloat)fma((float)(w & 15u), s, b);
                    dst[i * 8u + 1u] = (bfloat)fma((float)((w >> 4u) & 15u), s, b);
                    dst[i * 8u + 2u] = (bfloat)fma((float)((w >> 8u) & 15u), s, b);
                    dst[i * 8u + 3u] = (bfloat)fma((float)((w >> 12u) & 15u), s, b);
                    dst[i * 8u + 4u] = (bfloat)fma((float)((w >> 16u) & 15u), s, b);
                    dst[i * 8u + 5u] = (bfloat)fma((float)((w >> 20u) & 15u), s, b);
                    dst[i * 8u + 6u] = (bfloat)fma((float)((w >> 24u) & 15u), s, b);
                    dst[i * 8u + 7u] = (bfloat)fma((float)(w >> 28u), s, b);
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) dst[i] = (bfloat)0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int k0 = (int)(g * 64u);
        if (rows == BM) {
            auto xk0 = tX.template slice<32, BM>(k0, 0);
            auto xk1 = tX.template slice<32, BM>(k0 + 32, 0);
            op.run(xk0, tW0, D);
            op.run(xk1, tW1, D);
        } else {
            dev_t vX0((device bfloat*)(X + (int64_t)t0 * K + k0), dev_ext_t(32, rows), str_t{1, K});
            dev_t vX1((device bfloat*)(X + (int64_t)t0 * K + k0 + 32), dev_ext_t(32, rows), str_t{1, K});
            op.run(vX0, tW0, D);
            op.run(vX1, tW1, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto Dout = op.template get_destination_cooperative_tensor<x_t, tg_t, bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) Dout[i] = (bfloat)D[i];
    if (rows == BM && cols == 64) {
        using out_t = tensor<device bfloat, extents<int, 64, BM>, tensor_inline>;
        out_t tY(Y + (int64_t)t0 * M + m0, extents<int, 64, BM>(), str_t{1, M});
        Dout.store(tY);
    } else {
        dev_t tY(Y + (int64_t)t0 * M + m0, dev_ext_t(cols, rows), str_t{1, M});
        Dout.store(tY);
    }
}

kernel void lamq_nax_q8_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_nax_quant_g64_gemm<8u, 16>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w); }

kernel void lamq_nax_q6_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_nax_quant_g64_gemm<6u, 16>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w); }

kernel void lamq_nax_q5_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_nax_quant_g64_gemm<5u, 16>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w); }

kernel void lamq_nax_q4_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_nax_quant_g64_gemm<4u, 16>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w); }

// Double-buffered static `tg_x[2][8*64]` + `tg_w[2][64*64]` + `bfloat4` stores NAX8 GEMM (1 barrier/group + SWP prefetch!).
template <uint BITS>
inline void impl_nax8_quant_g64_dbuf(
    const device bfloat* X,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       Y,
    Dims4                d,
    uint2                tg,
    uint                 tid,
    threadgroup bfloat   tg_w[2u][64u * 64u],
    threadgroup bfloat   tg_x[2u][8u * 64u]
) {
    const int T = (int)d.T, M = (int)d.M, K = (int)d.K;
    const int t0 = (int)tg.y * 8;
    const int m0 = (int)tg.x * 64;
    const uint gpr = d.K >> 6u;
    if (t0 >= T || m0 >= M || gpr == 0u) return;
    const int rows = min(8, T - t0);
    const int cols = min(64, M - m0);

    const uint local_row = tid >> 1u;
    const uint half_c    = tid & 1u;
    const uint row_idx   = (uint)m0 + local_row;
    const bool valid_r   = (row_idx < d.M);
    const uint x_t       = tid >> 4u;
    const uint x_c4      = (tid & 15u) * 4u;
    const bool valid_x   = ((int)x_t < rows);

    using x_ext_t = extents<int, 32, 8>;
    using w_ext_t = extents<int, 32, 64>;
    using str_t   = array<int64_t, 2>;
    using x_t_t   = tensor<threadgroup bfloat, x_ext_t, tensor_inline>;
    using w_t_t   = tensor<threadgroup bfloat, w_ext_t, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<x_t_t, w_t_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    const uint wpr = (BITS == 8u) ? (d.K >> 2u) : ((BITS == 6u) ? ((d.K * 3u) >> 4u) : ((BITS == 5u) ? ((d.K * 5u) >> 5u) : (d.K >> 3u)));
    const device uint* row_wq = valid_r ? (wq + (ulong)row_idx * wpr + half_c * ((BITS == 8u) ? 8u : ((BITS == 6u) ? 6u : ((BITS == 5u) ? 5u : 4u)))) : wq;
    const device bfloat* row_sc = valid_r ? (scales + (ulong)row_idx * gpr) : scales;
    const device bfloat* row_bi = valid_r ? (biases + (ulong)row_idx * gpr) : biases;

    auto unpack_buf = [&](uint g, uint buf) {
        *(threadgroup bfloat4*)(tg_x[buf] + x_t * 64u + x_c4) = valid_x
            ? *(const device bfloat4*)(X + (ulong)(t0 + (int)x_t) * K + g * 64u + x_c4)
            : bfloat4(0.0bf);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w[buf] + local_row * 64u + half_c * 32u);
        if (!valid_r) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(0.0bf);
            return;
        }
        const float s = (float)row_sc[g], b = (float)row_bi[g];
        if constexpr (BITS == 8u) {
            const device uint4* wp = (const device uint4*)(row_wq + g * 16u);
            const uint4 p0 = wp[0], p1 = wp[1];
            const uint ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint w = ws[i];
                dst[i] = bfloat4(fma(float4((float)(w & 255u), (float)((w >> 8u) & 255u), (float)((w >> 16u) & 255u), (float)(w >> 24u)), s, b));
            }
        } else if constexpr (BITS == 6u) {
            const device uint* wp = row_wq + g * 12u;
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                float4 q0, q1, q2, q3;
                unpack_q6_16_raw(wp[p * 3u], wp[p * 3u + 1u], wp[p * 3u + 2u], q0, q1, q2, q3);
                dst[p * 4u + 0u] = bfloat4(fma(q0, s, b));
                dst[p * 4u + 1u] = bfloat4(fma(q1, s, b));
                dst[p * 4u + 2u] = bfloat4(fma(q2, s, b));
                dst[p * 4u + 3u] = bfloat4(fma(q3, s, b));
            }
        } else if constexpr (BITS == 5u) {
            const device uint* wp = row_wq + g * 10u;
            const uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3], u4 = wp[4];
            float4 q0, q1, q2, q3;
            unpack_q5_16_raw(u0, u1, u2, q0, q1, q2, q3);
            dst[0u] = bfloat4(fma(q0, s, b)); dst[1u] = bfloat4(fma(q1, s, b));
            dst[2u] = bfloat4(fma(q2, s, b)); dst[3u] = bfloat4(fma(q3, s, b));
            unpack_q5_16_raw((u2 >> 16u) | (u3 << 16u), (u3 >> 16u) | (u4 << 16u), u4 >> 16u, q0, q1, q2, q3);
            dst[4u] = bfloat4(fma(q0, s, b)); dst[5u] = bfloat4(fma(q1, s, b));
            dst[6u] = bfloat4(fma(q2, s, b)); dst[7u] = bfloat4(fma(q3, s, b));
        } else {
            const uint4 p = *(const device uint4*)(row_wq + g * 8u);
            const uint ws[4] = {p.x, p.y, p.z, p.w};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint w = ws[i];
                dst[i * 2u + 0u] = bfloat4(fma(float4(ushort4(w, w >> 4u, w >> 8u, w >> 12u) & ushort(15u)), s, b));
                dst[i * 2u + 1u] = bfloat4(fma(float4(ushort4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & ushort(15u)), s, b));
            }
        }
    };

    unpack_buf(0u, 0u);
    uint cur = 0u;
    for (uint g = 1u; g < gpr; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = cur ^ 1u;
        const bfloat4 xv = valid_x
            ? *(const device bfloat4*)(X + (ulong)(t0 + (int)x_t) * K + g * 64u + x_c4)
            : bfloat4(0.0bf);
        const float s = valid_r ? (float)row_sc[g] : 0.0f;
        const float b = valid_r ? (float)row_bi[g] : 0.0f;
        uint4 p0_8 = uint4(0u), p1_8 = uint4(0u), p_4 = uint4(0u);
        uint w6[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        if (valid_r) {
            if constexpr (BITS == 8u) {
                const device uint4* wp = (const device uint4*)(row_wq + g * 16u);
                p0_8 = wp[0]; p1_8 = wp[1];
            } else if constexpr (BITS == 6u) {
                const device uint* wp = row_wq + g * 12u;
                w6[0] = wp[0]; w6[1] = wp[1]; w6[2] = wp[2]; w6[3] = wp[3]; w6[4] = wp[4]; w6[5] = wp[5];
            } else if constexpr (BITS == 5u) {
                const device uint* wp = row_wq + g * 10u;
                w6[0] = wp[0]; w6[1] = wp[1]; w6[2] = wp[2]; w6[3] = wp[3]; w6[4] = wp[4];
            } else {
                p_4 = *(const device uint4*)(row_wq + g * 8u);
            }
        }
        x_t_t tX0(tg_x[cur], x_ext_t(), str_t{1, 64}), tX1(tg_x[cur] + 32, x_ext_t(), str_t{1, 64});
        w_t_t tW0(tg_w[cur], w_ext_t(), str_t{1, 64}), tW1(tg_w[cur] + 32, w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
        *(threadgroup bfloat4*)(tg_x[nxt] + x_t * 64u + x_c4) = xv;
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w[nxt] + local_row * 64u + half_c * 32u);
        if (!valid_r) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(0.0bf);
        } else if constexpr (BITS == 8u) {
            const uint ws[8] = {p0_8.x, p0_8.y, p0_8.z, p0_8.w, p1_8.x, p1_8.y, p1_8.z, p1_8.w};
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint w = ws[i];
                dst[i] = bfloat4(fma(float4((float)(w & 255u), (float)((w >> 8u) & 255u), (float)((w >> 16u) & 255u), (float)(w >> 24u)), s, b));
            }
        } else if constexpr (BITS == 6u) {
            float4 q0, q1, q2, q3;
            unpack_q6_16_raw(w6[0], w6[1], w6[2], q0, q1, q2, q3);
            dst[0] = bfloat4(fma(q0, s, b)); dst[1] = bfloat4(fma(q1, s, b)); dst[2] = bfloat4(fma(q2, s, b)); dst[3] = bfloat4(fma(q3, s, b));
            unpack_q6_16_raw(w6[3], w6[4], w6[5], q0, q1, q2, q3);
            dst[4] = bfloat4(fma(q0, s, b)); dst[5] = bfloat4(fma(q1, s, b)); dst[6] = bfloat4(fma(q2, s, b)); dst[7] = bfloat4(fma(q3, s, b));
        } else if constexpr (BITS == 5u) {
            float4 q0, q1, q2, q3;
            unpack_q5_16_raw(w6[0], w6[1], w6[2], q0, q1, q2, q3);
            dst[0] = bfloat4(fma(q0, s, b)); dst[1] = bfloat4(fma(q1, s, b)); dst[2] = bfloat4(fma(q2, s, b)); dst[3] = bfloat4(fma(q3, s, b));
            unpack_q5_16_raw((w6[2] >> 16u) | (w6[3] << 16u), (w6[3] >> 16u) | (w6[4] << 16u), w6[4] >> 16u, q0, q1, q2, q3);
            dst[4] = bfloat4(fma(q0, s, b)); dst[5] = bfloat4(fma(q1, s, b)); dst[6] = bfloat4(fma(q2, s, b)); dst[7] = bfloat4(fma(q3, s, b));
        } else {
            const uint ws[4] = {p_4.x, p_4.y, p_4.z, p_4.w};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint w = ws[i];
                dst[i * 2u + 0u] = bfloat4(fma(float4(ushort4(w, w >> 4u, w >> 8u, w >> 12u) & ushort(15u)), s, b));
                dst[i * 2u + 1u] = bfloat4(fma(float4(ushort4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & ushort(15u)), s, b));
            }
        }
        cur = nxt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        x_t_t tX0(tg_x[cur], x_ext_t(), str_t{1, 64}), tX1(tg_x[cur] + 32, x_ext_t(), str_t{1, 64});
        w_t_t tW0(tg_w[cur], w_ext_t(), str_t{1, 64}), tW1(tg_w[cur] + 32, w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
    }
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const int col = (int)idx[0], tok = (int)idx[1];
            if (tok < rows && col < cols) Y[(ulong)(t0 + tok) * M + (m0 + col)] = (bfloat)D[i];
        }
    }
}

// Coalesced 4-thread-per-row BN=32 double-buffered Q5/Q6 NAX GEMM (BM=8 or BM=16, OutT=bfloat or float).
// Grid: (ceil(M / 32), ceil(T / BM), 1), TG: (128, 1, 1).
template <uint BITS, int BM, typename OutT>
inline void impl_nax_quant_bn32_gemm(
    const device bfloat* X,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device OutT*         Y,
    Dims4                d,
    uint2                tg,
    uint                 tid,
    threadgroup bfloat   tg_w[2u][32u * 64u],
    threadgroup bfloat   tg_x[2u][BM * 64u]
) {
    const int T = (int)d.T, M = (int)d.M, K = (int)d.K;
    const int t0 = (int)tg.y * BM;
    const int m0 = (int)tg.x * 32;
    const uint gpr = d.K >> 6u;
    if (t0 >= T || m0 >= M || gpr == 0u) return;
    const int rows = min(BM, T - t0);
    const int cols = min(32, M - m0);

    const uint local_row = tid >> 2u;
    const uint q_c       = tid & 3u;
    const uint row_idx   = (uint)m0 + local_row;
    const bool valid_r   = (row_idx < d.M);
    const uint x_t0      = tid >> 4u;
    const uint x_c4      = (tid & 15u) * 4u;
    const bool valid_x0  = ((int)x_t0 < rows);
    const bool valid_x1  = (BM == 16) && ((int)(x_t0 + 8u) < rows);

    using x_ext_t = extents<int, 32, BM>;
    using w_ext_t = extents<int, 32, 32>;
    using str_t   = array<int64_t, 2>;
    using x_t_t   = tensor<threadgroup bfloat, x_ext_t, tensor_inline>;
    using w_t_t   = tensor<threadgroup bfloat, w_ext_t, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<x_t_t, w_t_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    const uint wpr = (BITS == 6u) ? ((d.K * 3u) >> 4u) : ((d.K * 5u) >> 5u);
    const uint q_off = (BITS == 6u) ? (q_c * 3u) : ((q_c >> 1u) * 5u + (q_c & 1u) * 2u);
    const uint g_stride = (BITS == 6u) ? 12u : 10u;
    const device uint* row_wq = valid_r ? (wq + (ulong)row_idx * wpr + q_off) : wq;
    const device bfloat* row_sc = valid_r ? (scales + (ulong)row_idx * gpr) : scales;
    const device bfloat* row_bi = valid_r ? (biases + (ulong)row_idx * gpr) : biases;

    auto unpack_w = [&](uint w0, uint w1, uint w2, float s, float b, threadgroup bfloat4* dst) {
        float4 q0, q1, q2, q3;
        if constexpr (BITS == 6u) {
            unpack_q6_16_raw(w0, w1, w2, q0, q1, q2, q3);
        } else {
            if (q_c & 1u) {
                w0 = (w0 >> 16u) | (w1 << 16u);
                w1 = (w1 >> 16u) | (w2 << 16u);
                w2 = w2 >> 16u;
            }
            unpack_q5_16_raw(w0, w1, w2, q0, q1, q2, q3);
        }
        dst[0] = bfloat4(fma(q0, s, b)); dst[1] = bfloat4(fma(q1, s, b));
        dst[2] = bfloat4(fma(q2, s, b)); dst[3] = bfloat4(fma(q3, s, b));
    };

    {
        *(threadgroup bfloat4*)(tg_x[0] + x_t0 * 64u + x_c4) = valid_x0
            ? *(const device bfloat4*)(X + (ulong)(t0 + (int)x_t0) * K + x_c4)
            : bfloat4(0.0bf);
        if constexpr (BM == 16) {
            *(threadgroup bfloat4*)(tg_x[0] + (x_t0 + 8u) * 64u + x_c4) = valid_x1
                ? *(const device bfloat4*)(X + (ulong)(t0 + (int)(x_t0 + 8u)) * K + x_c4)
                : bfloat4(0.0bf);
        }
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w[0] + local_row * 64u + q_c * 16u);
        uint w0_0 = valid_r ? row_wq[0] : 0u;
        uint w1_0 = valid_r ? row_wq[1] : 0u;
        uint w2_0 = 0u;
        if constexpr (BITS == 5u) {
            const uint sh0 = simd_shuffle_down(w0_0, 1u);
            w2_0 = (valid_r && (q_c & 1u) != 0u) ? row_wq[2] : sh0;
        } else {
            w2_0 = valid_r ? row_wq[2] : 0u;
        }
        if (valid_r) {
            unpack_w(w0_0, w1_0, w2_0, (float)row_sc[0], (float)row_bi[0], dst);
        } else {
            dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
        }
    }
    uint cur = 0u;
    for (uint g = 1u; g < gpr; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = cur ^ 1u;
        const bfloat4 xv0 = valid_x0
            ? *(const device bfloat4*)(X + (ulong)(t0 + (int)x_t0) * K + g * 64u + x_c4)
            : bfloat4(0.0bf);
        bfloat4 xv1 = bfloat4(0.0bf);
        if constexpr (BM == 16) {
            if (valid_x1) xv1 = *(const device bfloat4*)(X + (ulong)(t0 + (int)(x_t0 + 8u)) * K + g * 64u + x_c4);
        }
        const float s = valid_r ? (float)row_sc[g] : 0.0f;
        const float b = valid_r ? (float)row_bi[g] : 0.0f;
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        if (valid_r) {
            const device uint* wp = row_wq + g * g_stride;
            w0 = wp[0]; w1 = wp[1];
            if constexpr (BITS == 6u) {
                w2 = wp[2];
            } else if ((q_c & 1u) != 0u) {
                w2 = wp[2];
            }
        }
        if constexpr (BITS == 5u) {
            const uint sh = simd_shuffle_down(w0, 1u);
            if ((q_c & 1u) == 0u) w2 = sh;
        }
        x_t_t tX0(tg_x[cur], x_ext_t(), str_t{1, 64}), tX1(tg_x[cur] + 32, x_ext_t(), str_t{1, 64});
        w_t_t tW0(tg_w[cur], w_ext_t(), str_t{1, 64}), tW1(tg_w[cur] + 32, w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
        *(threadgroup bfloat4*)(tg_x[nxt] + x_t0 * 64u + x_c4) = xv0;
        if constexpr (BM == 16) {
            *(threadgroup bfloat4*)(tg_x[nxt] + (x_t0 + 8u) * 64u + x_c4) = xv1;
        }
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w[nxt] + local_row * 64u + q_c * 16u);
        if (valid_r) {
            unpack_w(w0, w1, w2, s, b, dst);
        } else {
            dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
        }
        cur = nxt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        x_t_t tX0(tg_x[cur], x_ext_t(), str_t{1, 64}), tX1(tg_x[cur] + 32, x_ext_t(), str_t{1, 64});
        w_t_t tW0(tg_w[cur], w_ext_t(), str_t{1, 64}), tW1(tg_w[cur] + 32, w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
    }
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const int col = (int)idx[0], tok = (int)idx[1];
            if (tok < rows && col < cols) Y[(ulong)(t0 + tok) * M + (m0 + col)] = (OutT)D[i];
        }
    }
}

kernel void lamq_nax8_q6_g64_bn32_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][32u * 64u]; threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax_quant_bn32_gemm<6u, 8, bfloat>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax8_q5_g64_bn32_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][32u * 64u]; threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax_quant_bn32_gemm<5u, 8, bfloat>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax_q6_g64_bn32_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][32u * 64u]; threadgroup bfloat tg_x[2u][16u * 64u];
    impl_nax_quant_bn32_gemm<6u, 16, bfloat>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax_q5_g64_bn32_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][32u * 64u]; threadgroup bfloat tg_x[2u][16u * 64u];
    impl_nax_quant_bn32_gemm<5u, 16, bfloat>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax8_q6_g64_lm_bn32_f32(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][32u * 64u]; threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax_quant_bn32_gemm<6u, 8, float>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax_q6_g64_lm_bn32_f32(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device float* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][32u * 64u]; threadgroup bfloat tg_x[2u][16u * 64u];
    impl_nax_quant_bn32_gemm<6u, 16, float>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax8_q8_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][64u * 64u];
    threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax8_quant_g64_dbuf<8u>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax8_q6_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][64u * 64u];
    threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax8_quant_g64_dbuf<6u>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax8_q5_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][64u * 64u];
    threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax8_quant_g64_dbuf<5u>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}

kernel void lamq_nax8_q4_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Dims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_w[2u][64u * 64u];
    threadgroup bfloat tg_x[2u][8u * 64u];
    impl_nax8_quant_g64_dbuf<4u>(X, wq, scales, biases, Y, d, tg, tid2.x, tg_w, tg_x);
}
#endif
