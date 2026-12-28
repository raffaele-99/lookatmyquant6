#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// MIT-Compatible Apple Silicon Metal 4 STQ PAIR1 Trellis Decode Kernels
// Zero-LUT 3-op ALU pair decode + zero-barrier register FWHT-128 (K % 128 == 0)
// + direct register-to-GEMV and direct register-to-NAX `matmul2d` tiles (T=1..16+).
//
// Format & PAIR1 constants: Sushi STQ, (c) 2026 Theinruj Toranavikrai (MIT).
// Linear map: y = H_128(H_128(x * suh) @ C) * svh, sliced to [:, :dout], where:
//   - trellis layout: [OP, IT, 2, N / 2] uint32  (OP = M_pad / 32, IT = K_pad / 16)
//   - N = 16 * bpw (N=48 for 3-bit, N=64 for 4-bit; also 32=2b, 40=2.5b, 56=3.5b)
//   - suh: [K_pad] half, svh: [M_pad] half (K_pad, M_pad multiples of 128)
// ============================================================================

struct LamqStqCfg {
    uint T;     // batch / sequence rows (1..512)
    uint din;   // unpadded input features (K_pad = IT * 16, multiple of 128)
    uint dout;  // unpadded output features (M_pad = OP * 32, multiple of 128)
    uint IT;    // K_pad / 16 (multiple of 8)
    uint OP;    // M_pad / 32 (multiple of 4)
    uint pad0;
    uint pad1;
    uint pad2;
};

// MIT Sushi PAIR1 constants per rate N = 16 * bpw.
template <uint N> struct LamqStqPair1;

template <> struct LamqStqPair1<32u> { // 2.0 bpw
    static constant constexpr uint MULT = 0x3B22BE15u;
    static constant constexpr uint ROT  = 3u;
    static constant constexpr uint M0   = 0x8ED78C13u;
    static constant constexpr uint M1   = 0x8ECE8C03u;
};
template <> struct LamqStqPair1<40u> { // 2.5 bpw
    static constant constexpr uint MULT = 0x46C63E17u;
    static constant constexpr uint ROT  = 19u;
    static constant constexpr uint M0   = 0x8F9A8E6Eu;
    static constant constexpr uint M1   = 0x8E258FFEu;
};
template <> struct LamqStqPair1<48u> { // 3.0 bpw
    static constant constexpr uint MULT = 0xF75D60FFu;
    static constant constexpr uint ROT  = 19u;
    static constant constexpr uint M0   = 0x8E6E8F9Au;
    static constant constexpr uint M1   = 0x8E258FFEu;
};
template <> struct LamqStqPair1<56u> { // 3.5 bpw
    static constant constexpr uint MULT = 0x82439F67u;
    static constant constexpr uint ROT  = 19u;
    static constant constexpr uint M0   = 0x8E6E8F9Au;
    static constant constexpr uint M1   = 0x8E258FAEu;
};
template <> struct LamqStqPair1<64u> { // 4.0 bpw
    static constant constexpr uint MULT = 0xE2C7FC0Du;
    static constant constexpr uint ROT  = 19u;
    static constant constexpr uint M0   = 0x8F408FA0u;
    static constant constexpr uint M1   = 0x8F118FC9u;
};

// Zero-barrier 128-point orthonormal Fast Walsh-Hadamard Transform across 32 SIMD lanes.
// Lane `l` holds elements [4*l .. 4*l + 3]. Scale = 1 / sqrt(128).
inline void lamq_fwht128(thread float4& v, uint l) {
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    float4 p = simd_shuffle_xor(v, 1u);  v = (l & 1u)  ? (p - v) : (v + p);
    p        = simd_shuffle_xor(v, 2u);  v = (l & 2u)  ? (p - v) : (v + p);
    p        = simd_shuffle_xor(v, 4u);  v = (l & 4u)  ? (p - v) : (v + p);
    p        = simd_shuffle_xor(v, 8u);  v = (l & 8u)  ? (p - v) : (v + p);
    p        = simd_shuffle_xor(v, 16u); v = (l & 16u) ? (p - v) : (v + p);
    v *= 0.08838834764831845f;
}

// Bit-window locator for lane `l` (8 weights = 4 pairs per 16x16 trellis tile).
struct LamqStqPos {
    uint last;
    uint prev;
    uint sh;
    uint end;
    uint l;
};

template <uint N>
inline LamqStqPos lamq_stq_pos(uint l) {
    LamqStqPos p;
    p.l = l;
    p.end = ((8u * l + 8u) * N) >> 4u;
    p.last = (p.end - 1u) >> 5u;
    p.prev = p.last ? (p.last - 1u) : ((N >> 1u) - 1u);
    p.sh = 32u * (p.last + 1u) - p.end;
    return p;
}

template <uint N>
inline half2 lamq_stq_pair_alu(uint win16) {
    constexpr uint MULT = LamqStqPair1<N>::MULT;
    constexpr uint ROT  = LamqStqPair1<N>::ROT;
    constexpr uint M0   = LamqStqPair1<N>::M0;
    constexpr uint M1   = LamqStqPair1<N>::M1;
    const uint prod = (win16 & 0xFFFFu) * MULT;
    const half2 a = as_type<half2>(prod & M0);
    const half2 b = as_type<half2>(rotate(prod, ROT) & M1);
    return half2(a.x + a.y, b.x + b.y);
}

// Wide fetch/decode for 3-bit (N=48) and 4-bit (N=64) where 4 windows span 34 / 40 bits.
template <uint N>
inline uint2 lamq_stq_fetch2(const device uint* w, LamqStqPos p) {
    const ulong f = ((ulong(w[p.prev]) << 32u) | ulong(w[p.last])) >> p.sh;
    return uint2(uint(f >> (N >> 2u)), uint(f));
}

template <uint N>
inline void lamq_stq_dec2(uint2 f, thread half2* v) {
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint w16 = (f[j >> 1u] >> ((j & 1u) ? 0u : (N >> 3u))) & 0xFFFFu;
        v[j] = lamq_stq_pair_alu<N>(w16);
    }
}

// Compact 32-bit fetch/decode for N <= 42 (2.0b / 2.5b) where all 4 windows fit in 32 bits.
inline uint lamq_stq_fetch1(const device uint* w, LamqStqPos p) {
    return uint(((ulong(w[p.prev]) << 32u) | ulong(w[p.last])) >> p.sh);
}

template <uint N>
inline void lamq_stq_dec1(uint f, LamqStqPos p, thread half2* v) {
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint sh = p.end - (((8u * p.l + 2u * j + 2u) * N) >> 4u);
        v[j] = lamq_stq_pair_alu<N>(f >> sh);
    }
}

// Universal lane decoder (handles 2.0b, 2.5b, 3.0b, 3.5b, 4.0b).
template <uint N>
inline void lamq_stq_lane(const device uint* w, uint l, thread half2* v) {
    constexpr uint NW = N >> 1u;
    if constexpr (N == 48u || N == 64u) {
        lamq_stq_dec2<N>(lamq_stq_fetch2<N>(w, lamq_stq_pos<N>(l)), v);
    } else if constexpr (6u * N <= 256u) {
        const LamqStqPos ps = lamq_stq_pos<N>(l);
        lamq_stq_dec1<N>(lamq_stq_fetch1(w, ps), ps, v);
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint end = ((8u * l + 2u * j + 2u) * N) >> 4u;
            const uint last = (end - 1u) >> 5u;
            const uint prev = last ? (last - 1u) : (NW - 1u);
            const uint sh = 32u * (last + 1u) - end;
            const uint f = sh ? ((w[last] >> sh) | (w[prev] << (32u - sh))) : w[last];
            v[j] = lamq_stq_pair_alu<N>(f);
        }
    }
}

// ============================================================================
// 1. Standalone Block-128 FWHT Pre/Post Rotation & NAX Input Packing Kernels
// ============================================================================

// Pre-rotate: out[r, b] = fwht128(x[r, b] * suh[b]). Grid: (K_pad / 128, T, 1), TG: (32, 1, 1).
kernel void lamq_stq_fwht128_pre_bf16_to_f32(
    const device bfloat* x   [[buffer(0)]],
    const device half*   suh [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg.y;
    if (r >= cfg.T) return;
    const uint b = tg.x * 128u + lane * 4u;
    const uint k_pad = cfg.IT * 16u;
    const device bfloat* xr = x + (ulong)r * cfg.din;
    float4 v = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (b + j < cfg.din) v[j] = (float)xr[b + j] * (float)suh[b + j];
    }
    lamq_fwht128(v, lane);
    *(device float4*)(out + (ulong)r * k_pad + b) = v;
}

kernel void lamq_stq_fwht128_pre_bf16_to_f16(
    const device bfloat* x   [[buffer(0)]],
    const device half*   suh [[buffer(1)]],
    device half*         out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg.y;
    if (r >= cfg.T) return;
    const uint b = tg.x * 128u + lane * 4u;
    const uint k_pad = cfg.IT * 16u;
    const device bfloat* xr = x + (ulong)r * cfg.din;
    float4 v = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (b + j < cfg.din) v[j] = (float)xr[b + j] * (float)suh[b + j];
    }
    lamq_fwht128(v, lane);
    *(device half4*)(out + (ulong)r * k_pad + b) = half4(v);
}

// Post-rotate: out[r, b] = bf16(fwht128(y[r, b]) * svh[b])[:, :dout].
// Grid: (M_pad / 128, T, 1), TG: (32, 1, 1).
kernel void lamq_stq_fwht128_post_f32_to_bf16(
    const device float*  y   [[buffer(0)]],
    const device half*   svh [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg.y;
    if (r >= cfg.T) return;
    const uint b = tg.x * 128u + lane * 4u;
    const uint m_pad = cfg.OP * 32u;
    float4 v = *(const device float4*)(y + (ulong)r * m_pad + b);
    lamq_fwht128(v, lane);
    device bfloat* dst = out + (ulong)r * cfg.dout + b;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (b + j < cfg.dout) dst[j] = (bfloat)(v[j] * (float)svh[b + j]);
    }
}

// Fuse pre-FWHT-128 and pack activations directly into NAX left-operand layout [B, IT, 256] half.
// Grid: (IT / 8, B * 16, 1), TG: (32, 1, 1), where B = ceil(T / (16 * TM)) * TM.
kernel void lamq_stq_pack_nax_in_bf16(
    const device bfloat* x   [[buffer(0)]],
    const device half*   suh [[buffer(1)]],
    device half*         out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint b = tg.x * 128u + lane * 4u;
    const uint r = tg.y;
    float4 v = float4(0.0f);
    if (r < cfg.T) {
        const device bfloat* xr = x + (ulong)r * cfg.din;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (b + j < cfg.din) v[j] = (float)xr[b + j] * (float)suh[b + j];
        }
        lamq_fwht128(v, lane);
    }
    const uint tile = b >> 4u;
    const uint q = b & 15u;
    const uint fm = r & 7u;
    const uint hi = (r & 15u) >> 3u;
    const ulong base = ((ulong)(r >> 4u) * cfg.IT + tile) * 256u;
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        const uint p = q + 2u * h;
        const uint g = (p & 7u) >> 1u;
        const uint L = ((fm & 4u) << 2u) | ((g & 2u) << 2u) | ((fm & 3u) << 1u) | (g & 1u);
        device half* dst = out + base + L * 8u + hi * 4u + (p >> 3u) * 2u;
        dst[0] = (half)v[2u * h];
        dst[1] = (half)v[2u * h + 1u];
    }
}

// ============================================================================
// 2. Direct Decode-to-Dense Materialization (C [K_pad, M_pad] half)
// Grid: (OP, IT, 1), TG: (32, 1, 1).
// ============================================================================
template <uint N>
inline void impl_lamq_stq_decode_dense(
    const device uint* t,
    device half*       out,
    LamqStqCfg         cfg,
    uint2              tg,
    uint               lane
) {
    const uint op = tg.x;
    const uint i = tg.y;
    if (op >= cfg.OP || i >= cfg.IT) return;
    const uint r = (lane & 3u) * 2u;
    const uint c = lane >> 2u;
    const ulong row_stride = (ulong)cfg.OP * 32u;
    half2 v[4];
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        lamq_stq_lane<N>(t + ((ulong)op * cfg.IT + i) * N + p * (N >> 1u), lane, v);
        device half* y = out + (ulong)(i * 16u + r) * row_stride + op * 32u + p * 16u + c;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            device half* z = y + (ulong)(j & 1u) * 8u * row_stride + (j >> 1u) * 8u;
            z[0] = v[j].x * 4096.0h;
            z[row_stride] = v[j].y * 4096.0h;
        }
    }
}

#define DEF_LAMQ_STQ_DENSE(SUFFIX, NVAL) \
kernel void lamq_stq_decode_dense_##SUFFIX##_f16( \
    const device uint* trellis [[buffer(0)]], \
    device half* out [[buffer(1)]], \
    constant LamqStqCfg& cfg [[buffer(2)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]] \
) { impl_lamq_stq_decode_dense<NVAL>(trellis, out, cfg, tg, lane); }

DEF_LAMQ_STQ_DENSE(2bit,   32u)
DEF_LAMQ_STQ_DENSE(2p5bit, 40u)
DEF_LAMQ_STQ_DENSE(3bit,   48u)
DEF_LAMQ_STQ_DENSE(3p5bit, 56u)
DEF_LAMQ_STQ_DENSE(4bit,   64u)

// ============================================================================
// 3. Direct Decode-to-GEMV + Fused Output FWHT-128 & svh Scaling (T=1..16)
// Takes pre-rotated `x_rot [T, K_pad]` FP32, decodes PAIR1 weights in registers,
// accumulates across S input slices, runs zero-barrier `fwht128`, multiplies `svh`,
// and writes `out [T, dout]` BF16!
// Grid: (OP / 4, T, 1), TG: (4 * S * 32, 1, 1) [S=4 -> 512 threads, S=2 -> 256 threads].
// ============================================================================
template <uint N, uint S>
inline void impl_lamq_stq_gemv_bf16(
    const device float* x_rot,
    const device uint*  trellis,
    const device half*  svh,
    device bfloat*      out,
    LamqStqCfg          cfg,
    uint2               tg,
    uint                sg,
    uint                lane,
    threadgroup float*  buf // [S * 128]
) {
    const uint ob = tg.x;
    const uint row = tg.y;
    const uint q = sg & 3u;
    const uint sp = sg >> 2u;
    const uint op = ob * 4u + q;
    if (row >= cfg.T || op >= cfg.OP) return;

    const uint IT = cfg.IT;
    const uint r = (lane & 3u) * 2u;
    const uint i0 = (sp * IT) / S;
    const uint i1 = ((sp + 1u) * IT) / S;
    const device float* xr = x_rot + (ulong)row * (IT * 16u);
    const device uint* w = trellis + ((ulong)op * IT + i0) * N;
    float4 acc = float4(0.0f);

    uint i = i0;
    if constexpr (N == 48u || N == 64u) {
        const LamqStqPos ps = lamq_stq_pos<N>(lane);
        for (; i + 4u <= i1; i += 4u, w += 4u * N) {
            uint2 f[8];
            float2 a[4], b[4];
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z) {
                f[2u * z]      = lamq_stq_fetch2<N>(w + z * N, ps);
                f[2u * z + 1u] = lamq_stq_fetch2<N>(w + z * N + (N >> 1u), ps);
                const device float* xt = xr + (i + z) * 16u + r;
                a[z] = float2(xt[0], xt[1]);
                b[z] = float2(xt[8], xt[9]);
            }
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z) {
                half2 v[4];
                lamq_stq_dec2<N>(f[2u * z], v);
                acc.x += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.y += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
                lamq_stq_dec2<N>(f[2u * z + 1u], v);
                acc.z += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.w += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
            }
        }
    } else if constexpr (6u * N <= 256u) {
        const LamqStqPos ps = lamq_stq_pos<N>(lane);
        for (; i + 4u <= i1; i += 4u, w += 4u * N) {
            uint f[8];
            float2 a[4], b[4];
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z) {
                f[2u * z]      = lamq_stq_fetch1(w + z * N, ps);
                f[2u * z + 1u] = lamq_stq_fetch1(w + z * N + (N >> 1u), ps);
                const device float* xt = xr + (i + z) * 16u + r;
                a[z] = float2(xt[0], xt[1]);
                b[z] = float2(xt[8], xt[9]);
            }
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z) {
                half2 v[4];
                lamq_stq_dec1<N>(f[2u * z], ps, v);
                acc.x += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.y += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
                lamq_stq_dec1<N>(f[2u * z + 1u], ps, v);
                acc.z += dot(a[z], float2(v[0])) + dot(b[z], float2(v[1]));
                acc.w += dot(a[z], float2(v[2])) + dot(b[z], float2(v[3]));
            }
        }
    }
    for (; i < i1; ++i, w += N) {
        const device float* xt = xr + i * 16u + r;
        const float2 a = float2(xt[0], xt[1]);
        const float2 b = float2(xt[8], xt[9]);
        half2 v[4];
        lamq_stq_lane<N>(w, lane, v);
        acc.x += dot(a, float2(v[0])) + dot(b, float2(v[1]));
        acc.y += dot(a, float2(v[2])) + dot(b, float2(v[3]));
        lamq_stq_lane<N>(w + (N >> 1u), lane, v);
        acc.z += dot(a, float2(v[0])) + dot(b, float2(v[1]));
        acc.w += dot(a, float2(v[2])) + dot(b, float2(v[3]));
    }

    acc = quad_sum(acc) * 4096.0f;
    if ((lane & 3u) == 0u) {
        const uint c = lane >> 2u;
        threadgroup float* y = buf + sp * 128u + q * 32u + c;
        y[0] = acc.x; y[8] = acc.y; y[16] = acc.z; y[24] = acc.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < S; ++s) {
            threadgroup float* z = buf + s * 128u + lane * 4u;
            v += float4(z[0], z[1], z[2], z[3]);
        }
        lamq_fwht128(v, lane);
        const uint b = ob * 128u + lane * 4u;
        device bfloat* y = out + (ulong)row * cfg.dout + b;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (b + j < cfg.dout) y[j] = (bfloat)(v[j] * (float)svh[b + j]);
        }
    }
}

#define DEF_LAMQ_STQ_GEMV(SUFFIX, NVAL, SVAL) \
kernel void lamq_stq_gemv_##SUFFIX##_bf16( \
    const device float* x_rot [[buffer(0)]], \
    const device uint* trellis [[buffer(1)]], \
    const device half* svh [[buffer(2)]], \
    device bfloat* out [[buffer(3)]], \
    constant LamqStqCfg& cfg [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float buf[SVAL * 128u]; \
    impl_lamq_stq_gemv_bf16<NVAL, SVAL>(x_rot, trellis, svh, out, cfg, tg, sg, lane, buf); \
}

DEF_LAMQ_STQ_GEMV(2bit,      32u, 4u)
DEF_LAMQ_STQ_GEMV(2p5bit,    40u, 4u)
DEF_LAMQ_STQ_GEMV(3bit,      48u, 4u)
DEF_LAMQ_STQ_GEMV(3p5bit,    56u, 4u)
DEF_LAMQ_STQ_GEMV(4bit,      64u, 4u)
DEF_LAMQ_STQ_GEMV(3bit_s2,   48u, 2u)
DEF_LAMQ_STQ_GEMV(4bit_s2,   64u, 2u)

// ============================================================================
// 4. Direct Register-to-NAX Metal 4 `matmul2d` STQ Kernels (T=1..16 & T>16)
// Decodes PAIR1 weights straight into `matmul2d` cooperative tensor registers
// (ZERO threadgroup SRAM weight materialization!).
// Output `y [B * 16, OP * 32]` FP32 is passed to `lamq_stq_fwht128_post_f32_to_bf16`.
// Grid: (OP, ceil(T / (16 * TM)), 1), TG: (S * 32, 1, 1) [S=4 -> 128 threads].
// ============================================================================
#if __METAL_VERSION__ >= 400
template <uint N, uint TM, uint S>
inline void impl_lamq_stq_nax_f32(
    const device half* x_packed, // [B, IT, 256] half from `lamq_stq_pack_nax_in_bf16`
    const device uint* trellis,  // [OP, IT, 2, N / 2] uint32
    device float*      out,      // [B * 16, OP * 32] float32
    LamqStqCfg         cfg,
    uint2              tg,
    uint               sp,
    uint               L,
    threadgroup metal::vec<float, 8>* buf // [S * TM * 64]
) {
    const uint op = tg.x;
    const uint k0 = tg.y * TM;
    if (op >= cfg.OP) return;

    const uint IT = cfg.IT;
    const uint OP = cfg.OP;
    const uint qid = L >> 2u;
    const uint l = ((qid & 4u) | ((L >> 1u) & 3u)) * 4u + ((qid & 2u) | (L & 1u));
    const uint i0 = (sp * IT) / S;
    const uint i1 = ((sp + 1u) * IT) / S;
    const device uint* w = trellis + ((ulong)op * IT + i0) * N;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mat_op;

    metal::vec<float, 8> C0[TM], C1[TM];
    #pragma unroll
    for (uint k = 0u; k < TM; ++k) {
        C0[k] = metal::vec<float, 8>(0.0f);
        C1[k] = metal::vec<float, 8>(0.0f);
    }

    const device half4* xt = (const device half4*)x_packed + ((ulong)k0 * IT + i0) * 64u + L * 2u;
    for (uint i = i0; i < i1; ++i, w += N, xt += 64u) {
        half2 u[4], v[4];
        lamq_stq_lane<N>(w, l, u);
        lamq_stq_lane<N>(w + (N >> 1u), l, v);

        auto cb = mat_op.template get_right_input_cooperative_tensor<half, half, float>();
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            cb[2u * j]      = u[j].x * 4096.0h;
            cb[2u * j + 1u] = u[j].y * 4096.0h;
            cb[8u + 2u * j] = v[j].x * 4096.0h;
            cb[9u + 2u * j] = v[j].y * 4096.0h;
        }

        #pragma unroll
        for (uint k = 0u; k < TM; ++k) {
            using left_ct_t = decltype(mat_op.template get_left_input_cooperative_tensor<half, half, float>());
            using right_ct_t = decltype(mat_op.template get_right_input_cooperative_tensor<half, half, float>());
            auto ca = mat_op.template get_left_input_cooperative_tensor<half, half, float>();
            auto cc = mat_op.template get_destination_cooperative_tensor<left_ct_t, right_ct_t, float>();
            const device half4* xk = xt + (ulong)k * IT * 64u;
            const half4 a = xk[0];
            const half4 b = xk[1];
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                ca[e]      = a[e];
                ca[4u + e] = b[e];
            }
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                cc[e]      = C0[k][e];
                cc[8u + e] = C1[k][e];
            }
            mat_op.run(ca, cb, cc);
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                C0[k][e] = cc[e];
                C1[k][e] = cc[8u + e];
            }
        }
    }

    if constexpr (S > 1u) {
        #pragma unroll
        for (uint k = 0u; k < TM; ++k) {
            buf[(sp * TM + k) * 64u + L * 2u]      = C0[k];
            buf[(sp * TM + k) * 64u + L * 2u + 1u] = C1[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp != 0u) return;
        for (uint s = 1u; s < S; ++s) {
            #pragma unroll
            for (uint k = 0u; k < TM; ++k) {
                C0[k] += buf[(s * TM + k) * 64u + L * 2u];
                C1[k] += buf[(s * TM + k) * 64u + L * 2u + 1u];
            }
        }
    }

    const uint fm = (qid & 4u) | ((L >> 1u) & 3u);
    const uint fn = (qid & 2u) | (L & 1u);
    const ulong row_stride = (ulong)OP * 32u;
    #pragma unroll
    for (uint k = 0u; k < TM; ++k) {
        #pragma unroll
        for (uint e = 0u; e < 2u; ++e) {
            device float* y = out + (ulong)((k0 + k) * 16u + fm + e * 8u) * row_stride + op * 32u + fn * 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                y[j]       = C0[k][4u * e + j];
                y[16u + j] = C1[k][4u * e + j];
            }
        }
    }
}

#define DEF_LAMQ_STQ_NAX(SUFFIX, NVAL, TMVAL, SVAL) \
kernel void lamq_stq_nax_##SUFFIX##_f32( \
    const device half* x_packed [[buffer(0)]], \
    const device uint* trellis [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant LamqStqCfg& cfg [[buffer(3)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint sp [[simdgroup_index_in_threadgroup]], \
    uint L [[thread_index_in_simdgroup]] \
) { \
    threadgroup metal::vec<float, 8> buf[SVAL * TMVAL * 64u]; \
    impl_lamq_stq_nax_f32<NVAL, TMVAL, SVAL>(x_packed, trellis, out, cfg, tg, sp, L, buf); \
}

// T=1..16 (single 16-row NAX tile per block, S=4 -> 128 threads/TG, 8 KiB SRAM)
DEF_LAMQ_STQ_NAX(2bit,       32u, 1u, 4u)
DEF_LAMQ_STQ_NAX(2p5bit,     40u, 1u, 4u)
DEF_LAMQ_STQ_NAX(3bit,       48u, 1u, 4u)
DEF_LAMQ_STQ_NAX(3p5bit,     56u, 1u, 4u)
DEF_LAMQ_STQ_NAX(4bit,       64u, 1u, 4u)
// T=17..512 prefill (TM=2 -> 32 rows/block, S=4 -> 128 threads/TG, 16 KiB SRAM)
DEF_LAMQ_STQ_NAX(3bit_tm2,   48u, 2u, 4u)
DEF_LAMQ_STQ_NAX(4bit_tm2,   64u, 2u, 4u)
#endif
