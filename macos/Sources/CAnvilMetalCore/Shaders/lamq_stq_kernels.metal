#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// MIT-Compatible Apple Silicon Metal 4 STQ PAIR1 Trellis Decode Kernels
// Zero-LUT 3-op ALU pair decode + zero-barrier register FWHT-128 (K % 128 == 0)
// + two-word circular bit windows (one extra bit for N=56)
// + direct register-to-GEMV and fused register-to-NAX `matmul2d` tiles (T=1..512).
//
// Format & PAIR1 constants: Sushi STQ, (c) 2026 Theinruj Toranavikrai (MIT).
// Linear map: y = H_128(H_128(x * suh) @ C) * svh, sliced to [:, :dout], where:
//   - trellis layout: [OP, IT, 2, N / 2] uint32  (OP = M_pad / 32, IT = K_pad / 16)
//   - N = 16 * bpw (32=2.0b, 40=2.5b, 48=3.0b, 56=3.5b, 64=4.0b)
//   - suh: [K_pad] half|float, svh: [M_pad] half|float (selected via cfg.flags)
// ============================================================================

struct LamqStqCfg {
    uint T;     // batch / sequence rows (1..512)
    uint din;   // unpadded input features (K_pad = IT * 16, multiple of 128)
    uint dout;  // unpadded output features (M_pad = OP * 32, multiple of 128)
    uint IT;    // K_pad / 16 (multiple of 8)
    uint OP;    // M_pad / 32 (multiple of 4)
    uint flags; // bits 0/1: f32 suh/svh, bit 2: LM head, bit 3: fused GateUp, bit 4: split GateUp
    float multiplier;
    float softcap;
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
    uint prev2;
    uint sh;
    uint end;
    uint l;
};

template <uint N>
inline LamqStqPos lamq_stq_pos(uint l) {
    constexpr uint NW = N >> 1u;
    LamqStqPos p;
    p.l = l;
    p.end = ((8u * l + 8u) * N) >> 4u;
    p.last = (p.end - 1u) >> 5u;
    p.prev = p.last ? (p.last - 1u) : (NW - 1u);
    p.prev2 = p.prev ? (p.prev - 1u) : (NW - 1u);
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

// A lane consumes four overlapping 16-bit windows, ending at p.end.
// Use 32-bit shifts. Splitting the left shift handles p.sh == 0 without shifting by 32.
template <uint N>
inline uint2 lamq_stq_windows(uint last, uint prev, LamqStqPos p, uint carry) {
    const uint lo = (last >> p.sh) | ((prev << 1u) << (31u - p.sh));
    uint hi = (lo >> (N / 4u)) | ((prev >> p.sh) << (32u - N / 4u));
    // At 3.5 bpw, the last bit of the 37-bit window crosses a second word boundary.
    if constexpr (N == 56u) hi |= (carry & 1u) << 22u;
    return uint2(hi, lo);
}

template <uint N>
inline uint2 lamq_stq_fetch2(const device uint* w, LamqStqPos p) {
    const uint carry = (N == 56u && p.sh == 28u) ? w[p.prev2] : 0u;
    return lamq_stq_windows<N>(w[p.last], w[p.prev], p, carry);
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

// Each half of an OP is a separate circular bitstream.
template <uint N>
inline void lamq_stq_lane(const device uint* w, uint l, thread half2* v) {
    const LamqStqPos p = lamq_stq_pos<N>(l);
    if constexpr (N <= 40u) lamq_stq_dec1<N>(lamq_stq_fetch1(w, p), p, v);
    else lamq_stq_dec2<N>(lamq_stq_fetch2<N>(w, p), v);
}

// Prefetch both half-tiles together. For long K, read adjacent words in one
// instruction. The first word wraps inside the same circular half-tile.
template <uint N, bool Packed = false>
inline void lamq_stq_tile_pair(
    const device uint* w, uint l, thread half2* u, thread half2* v
) {
    constexpr uint NW = N / 2u;
    if constexpr (Packed && (N == 48u || N == 56u)) {
        const LamqStqPos p = lamq_stq_pos<N>(l);
        const uint r = p.last ? p.prev : 0u;
        const uint2 a = *(const device packed_uint2*)(w + r);
        const uint2 b = *(const device packed_uint2*)(w + NW + r);
        uint2 prev = uint2(a.x, b.x);
        uint2 last = uint2(a.y, b.y);
        if (p.last == 0u) {
            last = prev;
            prev = uint2(w[NW - 1u], w[N - 1u]);
        }
        uint2 carry = uint2(0u);
        if (N == 56u && p.sh == 28u) carry = uint2(w[p.prev2], w[NW + p.prev2]);
        lamq_stq_dec2<N>(lamq_stq_windows<N>(last.x, prev.x, p, carry.x), u);
        lamq_stq_dec2<N>(lamq_stq_windows<N>(last.y, prev.y, p, carry.y), v);
    } else {
        lamq_stq_lane<N>(w, l, u);
        lamq_stq_lane<N>(w + NW, l, v);
    }
}

inline float4 lamq_stq_load_scale4(const device void* ptr, uint idx, uint limit, bool is_f32) {
    float4 s = float4(0.0f);
    if (idx + 4u <= limit) {
        if (is_f32) {
            s = *(const device float4*)((const device float*)ptr + idx);
        } else {
            s = float4(*(const device half4*)((const device half*)ptr + idx));
        }
    } else if (idx < limit) {
        if (is_f32) {
            const device float* p = (const device float*)ptr + idx;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) if (idx + j < limit) s[j] = p[j];
        } else {
            const device half* p = (const device half*)ptr + idx;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) if (idx + j < limit) s[j] = (float)p[j];
        }
    }
    return s;
}

// ============================================================================
// 1. Standalone Block-128 FWHT Pre/Post Rotation & NAX Input Packing Kernels
// ============================================================================

inline float4 lamq_stq_pre(
    const device bfloat* x, const device void* suh, LamqStqCfg cfg,
    uint r, uint b, uint lane
) {
    const bool fused = (cfg.flags & 8u) != 0u;
    const bool split = (cfg.flags & 16u) != 0u;
    const device bfloat* xr = x + (ulong)r * cfg.din * (fused ? 2u : 1u);
    float4 xv = float4(0.0f);
    if ((cfg.din & 3u) == 0u && b + 4u <= cfg.din) {
        xv = float4(*(const device bfloat4*)(xr + b));
        if (fused || split) {
            // Preserve the BF16 SwiGLU rounding without rereading a [T, I] temporary.
            const ulong up_off = (ulong)cfg.din * (split ? cfg.T : 1u);
            const float4 up = float4(*(const device bfloat4*)(xr + b + up_off));
            xv = float4(bfloat4((xv / (1.0f + metal::precise::exp(-xv))) * up));
        }
    } else if (b < cfg.din) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) if (b + j < cfg.din) xv[j] = (float)xr[b + j];
    }
    const float4 sv = lamq_stq_load_scale4(suh, b, cfg.din, (cfg.flags & 1u) != 0u);
    float4 v = xv * sv;
    lamq_fwht128(v, lane);
    return v;
}

// Pre-rotate: out[r, b] = fwht128(x[r, b] * suh[b]). Grid: (K_pad / 128, T, 1), TG: (32, 1, 1).
kernel void lamq_stq_fwht128_pre_bf16_to_f32(
    const device bfloat* x   [[buffer(0)]],
    const device void*   suh [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg.y;
    if (r >= cfg.T) return;
    const uint b = tg.x * 128u + lane * 4u;
    const uint k_pad = cfg.IT * 16u;
    const float4 v = lamq_stq_pre(x, suh, cfg, r, b, lane);
    *(device float4*)(out + (ulong)r * k_pad + b) = v;
}

kernel void lamq_stq_fwht128_pre_bf16_to_f16(
    const device bfloat* x   [[buffer(0)]],
    const device void*   suh [[buffer(1)]],
    device half*         out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg.y;
    if (r >= cfg.T) return;
    const uint b = tg.x * 128u + lane * 4u;
    const uint k_pad = cfg.IT * 16u;
    const float4 v = lamq_stq_pre(x, suh, cfg, r, b, lane);
    *(device half4*)(out + (ulong)r * k_pad + b) = half4(v);
}

// Post-rotate: out[r, b] = bf16(fwht128(y[r, b]) * svh[b])[:, :dout].
// Grid: (M_pad / 128, T, 1), TG: (32, 1, 1).
kernel void lamq_stq_fwht128_post_f32_to_bf16(
    const device float*  y   [[buffer(0)]],
    const device void*   svh [[buffer(1)]],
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
    const float4 sv = lamq_stq_load_scale4(svh, b, cfg.dout, (cfg.flags & 2u) != 0u);
    v *= sv;
    device bfloat* dst = out + (ulong)r * cfg.dout + b;
    if ((cfg.dout & 3u) == 0u && b + 4u <= cfg.dout) {
        *(device bfloat4*)dst = bfloat4(v);
    } else if (b < cfg.dout) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) if (b + j < cfg.dout) dst[j] = (bfloat)v[j];
    }
}

// Fuse pre-FWHT-128 and pack activations directly into NAX left-operand layout [B, IT, 256] half.
// Grid: (IT / 8, B * 16, 1), TG: (32, 1, 1), where B = ceil(T / (16 * TM)) * TM.
kernel void lamq_stq_pack_nax_in_bf16(
    const device bfloat* x   [[buffer(0)]],
    const device void*   suh [[buffer(1)]],
    device half*         out [[buffer(2)]],
    constant LamqStqCfg& cfg [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint b = tg.x * 128u + lane * 4u;
    const uint r = tg.y;
    const float4 v = r < cfg.T ? lamq_stq_pre(x, suh, cfg, r, b, lane) : float4(0.0f);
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
        *(device half2*)dst = half2(v[2u * h], v[2u * h + 1u]);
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
// 3. Direct Decode-to-GEMV + Fused Output FWHT-128 & svh Scaling (T=1)
// Grid: (OP / 4, T, 1), TG: (4 * S * 32, 1, 1).
// ============================================================================
template <typename OutT>
inline void lamq_stq_store(device OutT* out, float4 v, uint row, uint b, LamqStqCfg cfg) {
    if ((cfg.flags & 4u) != 0u) {
        v *= cfg.multiplier;
        if (cfg.softcap > 0.0f) v = cfg.softcap * fast::tanh(v / cfg.softcap);
    }
    if (b >= cfg.dout) return;
    device OutT* y = out + (ulong)row * cfg.dout + b;
    if ((cfg.dout & 3u) == 0u) {
        *(device vec<OutT, 4>*)y = vec<OutT, 4>(v);
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) if (b + j < cfg.dout) y[j] = (OutT)v[j];
    }
}

template <uint N, uint S, typename OutT>
inline void impl_lamq_stq_gemv(
    const device float* x_rot,
    const device uint*  trellis,
    const device void*  svh,
    device OutT*        out,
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
    #pragma unroll 4
    for (uint i = i0; i < i1; ++i, w += N) {
        half2 u[4], v[4];
        lamq_stq_tile_pair<N>(w, lane, u, v);
        const device float* xt = xr + i * 16u + r;
        const float2 a = *(const device float2*)xt;
        const float2 b = *(const device float2*)(xt + 8u);
        acc.x += dot(a, float2(u[0])) + dot(b, float2(u[1]));
        acc.y += dot(a, float2(u[2])) + dot(b, float2(u[3]));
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
        const float4 sv = lamq_stq_load_scale4(svh, b, cfg.dout, (cfg.flags & 2u) != 0u);
        lamq_stq_store(out, v * sv, row, b, cfg);
    }
}

#define DEF_LAMQ_STQ_GEMV(SUFFIX, NVAL, SVAL, KIND, OUT) \
kernel void lamq_stq_gemv_##SUFFIX##_##KIND( \
    const device float* x_rot [[buffer(0)]], \
    const device uint* trellis [[buffer(1)]], \
    const device void* svh [[buffer(2)]], \
    device OUT* out [[buffer(3)]], \
    constant LamqStqCfg& cfg [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float buf[SVAL * 128u]; \
    impl_lamq_stq_gemv<NVAL, SVAL, OUT>(x_rot, trellis, svh, out, cfg, tg, sg, lane, buf); \
}

// Preserve the four-split GEMV entry points. The Glimmer engine uses two splits.
#define LAMQ_STQ_GEMV_RATE(NAME, N) \
    DEF_LAMQ_STQ_GEMV(NAME, N, 4u, bf16, bfloat) \
    DEF_LAMQ_STQ_GEMV(NAME##_s2, N, 2u, bf16, bfloat) \
    DEF_LAMQ_STQ_GEMV(NAME, N, 2u, f32, float)

LAMQ_STQ_GEMV_RATE(2bit,   32u)
LAMQ_STQ_GEMV_RATE(2p5bit, 40u)
LAMQ_STQ_GEMV_RATE(3bit,   48u)
LAMQ_STQ_GEMV_RATE(3p5bit, 56u)
LAMQ_STQ_GEMV_RATE(4bit,   64u)

// ============================================================================
// 4. Direct register-to-NAX PAIR1 decode (16 or 32 input rows per tile).
// ============================================================================
#if __METAL_VERSION__ >= 400

// The packed left operand and the PAIR1 order both match the MPP lane layout.
// Each SIMD group accumulates a disjoint K slice without threadgroup barriers.
template <uint N, uint TM, uint S>
inline void lamq_stq_tile(
    const device half* x_packed, const device uint* trellis,
    uint IT, uint op, uint block, uint sp, uint L, thread float4* acc
) {
    const uint qid = L >> 2u;
    const uint fm = (qid & 4u) | ((L >> 1u) & 3u);
    const uint fn = (qid & 2u) | (L & 1u);
    const uint lane = fm * 4u + fn;
    // Group four 224-byte tiles per split for aligned 3.5-bit trellis reads.
    constexpr bool interleave = N == 56u && TM == 1u && S == 2u;
    constexpr uint PACK = interleave ? 4u : 1u;
    constexpr uint STEP = interleave ? S * PACK : 1u;
    const uint i0 = interleave ? sp * PACK : (sp * IT) / S;
    const uint i1 = interleave ? IT : ((sp + 1u) * IT) / S;
    const device uint* w = trellis + ((ulong)op * IT + i0) * N;
    const device half4* xt = (const device half4*)x_packed + ((ulong)block * IT + i0) * 64u + L * 2u;
    // Prefill amortises PAIR1 decode across 32 rows and uses two adjacent K tiles.
    // IT is a multiple of eight. Each of four K splits contains whole tile pairs.
    constexpr uint KT = TM == 2u ? 2u : 1u;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16 * KT, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> mat_op;
    using left_t = decltype(mat_op.template get_left_input_cooperative_tensor<half, half, float>());
    using right_t = decltype(mat_op.template get_right_input_cooperative_tensor<half, half, float>());
    // Cooperative tensors are opaque. They cannot be elements of a C array.
    auto cc0 = mat_op.template get_destination_cooperative_tensor<left_t, right_t, float>();
    auto cc1 = mat_op.template get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (uint e = 0; e < 16u; ++e) {
        cc0[e] = 0.0f;
        if constexpr (TM == 2u) cc1[e] = 0.0f;
    }

    #pragma unroll 2
    for (uint i = i0; i < i1; i += KT * STEP, w += N * KT * STEP, xt += 64u * KT * STEP) {
        #pragma unroll
        for (uint off = 0u; off < PACK; ++off) {
            right_t cb;
            #pragma unroll
            for (uint tile = 0u; tile < KT; ++tile) {
                half2 u[4], v[4];
                lamq_stq_tile_pair<N, true>(w + (off + tile) * N, lane, u, v);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint e = 16u * tile + 2u * j;
                    cb[e]      = u[j].x;
                    cb[e + 1u] = u[j].y;
                    cb[e + 8u] = v[j].x;
                    cb[e + 9u] = v[j].y;
                }
            }
            #pragma unroll
            for (uint k = 0u; k < TM; ++k) {
                left_t ca;
                #pragma unroll
                for (uint tile = 0u; tile < KT; ++tile) {
                    const device half4* xk = xt + ((ulong)k * IT + off + tile) * 64u;
                    const half4 a = xk[0], b = xk[1];
                    #pragma unroll
                    for (uint e = 0u; e < 4u; ++e) {
                        ca[8u * tile + e]      = a[e];
                        ca[8u * tile + e + 4u] = b[e];
                    }
                }
                if (k == 0u) mat_op.run(ca, cb, cc0);
                else if constexpr (TM == 2u) mat_op.run(ca, cb, cc1);
            }
        }
    }

    #pragma unroll
    for (uint e = 0u; e < 16u; ++e) {
        acc[e / 4u][e % 4u] = cc0[e];
        if constexpr (TM == 2u) acc[4u + e / 4u][e % 4u] = cc1[e];
    }
}

// Raw FP32 output for prefill. Serialise the two reductions into the same 6 KiB.
// Grid: (OP, ceil(T / (16 * TM)), 1), TG: (128, 1, 1).
template <uint N, uint TM, uint S>
inline void impl_lamq_stq_nax_f32(
    const device half* x_packed, const device uint* trellis, device float* out,
    LamqStqCfg cfg, uint2 tg, uint sp, uint L, threadgroup metal::vec<float, 8>* buf
) {
    if (tg.x >= cfg.OP) return;
    float4 acc[TM * 4u];
    lamq_stq_tile<N, TM, S>(x_packed, trellis, cfg.IT, tg.x, tg.y * TM, sp, L, acc);
    const uint fm = ((L >> 2u) & 4u) | ((L >> 1u) & 3u);
    const uint fn = ((L >> 2u) & 2u) | (L & 1u);
    threadgroup float4* partial = (threadgroup float4*)buf + L * 4u;
    #pragma unroll
    for (uint k = 0u; k < TM; ++k) {
        if (k) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp != 0u) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) partial[(sp - 1u) * 128u + j] = acc[k * 4u + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 v = acc[k * 4u + j];
                #pragma unroll
                for (uint s = 1u; s < S; ++s) v += partial[(s - 1u) * 128u + j];
                const uint row = (tg.y * TM + k) * 16u + fm + (j & 1u) * 8u;
                const uint col = tg.x * 32u + fn * 4u + (j >> 1u) * 16u;
                // Move the exact power-of-two weight scale outside the K loop.
                *(device float4*)(out + (ulong)row * cfg.OP * 32u + col) = v * 4096.0f;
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
    threadgroup metal::vec<float, 8> buf[(SVAL - 1u) * 64u]; \
    impl_lamq_stq_nax_f32<NVAL, TMVAL, SVAL>(x_packed, trellis, out, cfg, tg, sp, L, buf); \
}


// Fused output: four adjacent OPs make a complete 128-column Hadamard block.
// Process eight rows at a time. All splits and both row panels share 4 KiB.
// Grid: (OP / 4, ceil(T / 16), 1), TG: (4 * S * 32, 1, 1).
template <uint N, uint S, typename OutT>
inline void impl_lamq_stq_nax_fused(
    const device half* x_packed, const device uint* trellis, const device void* svh,
    device OutT* out, LamqStqCfg cfg, uint2 tg, uint sg, uint L, threadgroup float* tg_y
) {
    const uint r0 = tg.y * 16u;
    const uint q = N == 56u ? (sg >> 1u) : (sg & 3u);
    const uint sp = N == 56u ? (sg & 1u) : (sg >> 2u);
    if (r0 >= cfg.T || tg.x * 4u >= cfg.OP) return;
    float4 acc[4];
    lamq_stq_tile<N, 1u, S>(x_packed, trellis, cfg.IT, tg.x * 4u + q, tg.y, sp, L, acc);
    const uint fm = ((L >> 2u) & 4u) | ((L >> 1u) & 3u);
    const uint fn = ((L >> 2u) & 2u) | (L & 1u);
    const uint b = tg.x * 128u + L * 4u;
    const float4 sv = lamq_stq_load_scale4(svh, b, cfg.dout, (cfg.flags & 2u) != 0u);
    const uint rows = min(16u, cfg.T - r0);
    threadgroup float4* dst = (threadgroup float4*)(tg_y + fm * 128u + q * 32u + fn * 4u);
    #pragma unroll
    for (uint e = 0u; e < 2u; ++e) {
        if (e * 8u >= rows) break;
        if (e) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s = 0u; s < S; ++s) {
            if (sp == s) {
                dst[0] = s == 0u ? acc[e] : dst[0] + acc[e];
                dst[4] = s == 0u ? acc[2u + e] : dst[4] + acc[2u + e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = sg; r < min(8u, rows - e * 8u); r += S * 4u) {
            float4 v = *(threadgroup float4*)(tg_y + r * 128u + L * 4u);
            lamq_fwht128(v, L);
            lamq_stq_store(out, v * (sv * 4096.0f), r0 + e * 8u + r, b, cfg);
        }
    }
}

#define DEF_LAMQ_STQ_NAX_FUSED(SUFFIX, NVAL, KIND, OUT) \
kernel void lamq_stq_nax_##SUFFIX##_##KIND( \
    const device half* x_packed [[buffer(0)]], \
    const device uint* trellis [[buffer(1)]], \
    const device void* svh [[buffer(2)]], \
    device OUT* out [[buffer(3)]], \
    constant LamqStqCfg& cfg [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint L [[thread_index_in_simdgroup]] \
) { \
    threadgroup float tg_y[8u * 128u]; \
    impl_lamq_stq_nax_fused<NVAL, 2u, OUT>(x_packed, trellis, svh, out, cfg, tg, sg, L, tg_y); \
}

// Raw tiles use 128 threads. Fused tiles use two K splits across 256 threads.
#define LAMQ_STQ_RATE(NAME, N) \
    DEF_LAMQ_STQ_NAX(NAME, N, 1u, 4u) \
    DEF_LAMQ_STQ_NAX(NAME##_tm2, N, 2u, 4u) \
    DEF_LAMQ_STQ_NAX_FUSED(NAME, N, bf16, bfloat) \
    DEF_LAMQ_STQ_NAX_FUSED(NAME, N, fused_f32, float)

LAMQ_STQ_RATE(2bit,   32u)
LAMQ_STQ_RATE(2p5bit, 40u)
LAMQ_STQ_RATE(3bit,   48u)
LAMQ_STQ_RATE(3p5bit, 56u)
LAMQ_STQ_RATE(4bit,   64u)
#endif
