#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Only the K dimension is dynamic on interior NAX tiles. No partial K sums
// or floating-point cooperative accumulators survive the matrix operation.
struct Params {
    uint m, k, din, dout;
    uint start, width, kind, flags;
    uint row0, total_k, k0;
};

inline float unpack16(ushort x, bool fp16) {
    return fp16 ? float(as_type<half>(x)) : as_type<float>(uint(x) << 16);
}

inline ushort pack16(float x, bool fp16) {
    return fp16 ? as_type<ushort>(half(x)) : as_type<ushort>(bfloat(x));
}

inline float diagonal(const device ushort *d, uint i, bool fp32) {
    return fp32 ? ((const device float *)d)[i] : float(as_type<half>(d[i]));
}

// Contiguous slices can start at a scalar offset within the MLX allocation.
inline float4 diagonal4(const device ushort *d, uint i, bool fp32) {
    if (fp32) return float4(((const device packed_float4 *)d)[i]);
    return float4(half4(((const device packed_half4 *)d)[i]));
}

inline float4 fwht128(float4 x, uint lane) {
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(x.xy + x.zw, x.xy - x.zw);
    #pragma unroll
    for (uint s = 1; s < 32; s <<= 1) {
        float4 other = simd_shuffle_xor(x, s);
        x = (lane & s) ? other - x : x + other;
    }
    return x * 0.08838834764831845f;
}

inline float4 swiglu(float4 gate, float4 up) {
    return gate * (1.0f / (1.0f + fast::exp(-gate))) * up;
}

template<bool STQ, bool GLU>
inline float4 load_x(const device ushort *x, const device ushort *suh, Params p, uint k, uint lane) {
    float4 v = 0;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        if (!STQ || k + j < p.din) v[j] = unpack16(x[k + j], p.flags & 1);
    }
    if constexpr (GLU) {
        float4 up = 0;
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            if (k + j < p.din) up[j] = unpack16(x[p.k0 + k + j], p.flags & 1);
        v = swiglu(v, up);
    }
    if constexpr (STQ) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) v[j] *= diagonal(suh, k + j, p.flags & 4);
        v = fwht128(v, lane);
    }
    return v;
}

// One threadgroup per token. Keep the first four blocks in registers.
// For wider rows recompute the remaining blocks rather than spill X_rot to DRAM.
template<bool STQ, bool GLU>
inline void quant_x(const device ushort *x, const device ushort *suh,
                    device char4 *out, device float *xs, Params p, uint row,
                    uint tid, uint lane, uint sg, threadgroup float *maxima) {
    x += ulong(p.row0 + row) * p.din * (GLU && (p.flags & 16) ? 2 : 1);
    out += ulong(row) * (p.k / 4);
    float4 vmax = 0;
    float4 cache[4];
    for (uint k = tid * 4, i = 0; k < p.k; k += 2048, ++i) {
        const float4 v = load_x<STQ, GLU>(x, suh, p, k, lane);
        if (i < 4) cache[i] = v;
        vmax = max(vmax, abs(v));
    }
    float peak = simd_max(max(max(vmax.x, vmax.y), max(vmax.z, vmax.w)));
    if (!lane) maxima[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(maxima[lane & 15]);
    const float inv = peak > 0 ? 127.0f / peak : 0;
    if (!tid) xs[row] = peak / 127.0f;
    for (uint k = tid * 4, i = 0; k < p.k; k += 2048, ++i) {
        const float4 v = i < 4 ? cache[i] : load_x<STQ, GLU>(x, suh, p, k, lane);
        out[k / 4] = char4(rint(v * inv));
    }
}

#define DEFINE_QUANT(NAME, STQ, GLU) \
kernel void glimmer_##NAME##_quant( \
    const device ushort *x [[buffer(0)]], const device ushort *suh [[buffer(1)]], \
    device char4 *out [[buffer(2)]], device float *xs [[buffer(3)]], \
    constant Params &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float maxima[16]; \
    quant_x<STQ, GLU>(x, suh, out, xs, p, row, tid, lane, sg, maxima); \
}

DEFINE_QUANT(affine, false, false)
DEFINE_QUANT(stq, true, false)
DEFINE_QUANT(affine_swiglu, false, true)
DEFINE_QUANT(stq_swiglu, true, true)

// Sushi STQ PAIR1, (c) 2026 Theinruj Toranavikrai (MIT).
// The bounds cover all 65536 possible cyclic bit windows.
template<uint N> struct Pair1;
#define PAIR(N, MULT, ROT, M0, M1, PEAK) \
template<> struct Pair1<N> { \
    static constant constexpr uint mul = MULT, rot = ROT, m0 = M0, m1 = M1; \
    static constant constexpr float peak = PEAK; \
};
PAIR(32, 0x3B22BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u, 2.728516f)
PAIR(40, 0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu, 3.533203f)
PAIR(48, 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu, 3.534180f)
PAIR(56, 0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu, 3.507812f)
PAIR(64, 0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u, 3.718750f)

template<uint N>
inline ushort pair_i8(uint window) {
    const uint prod = (window & 65535u) * Pair1<N>::mul;
    const half2 a = as_type<half2>(prod & Pair1<N>::m0);
    const half2 b = as_type<half2>(rotate(prod, Pair1<N>::rot) & Pair1<N>::m1);
    const float2 v = float2(a.x + a.y, b.x + b.y);
    return as_type<ushort>(char2(rint(v * (4096.0f * 127.0f / Pair1<N>::peak))));
}

template<uint N>
inline void stq_dequant_to_i8_slab(const device uint *w, device uint4 *out, Params p,
                                   uint2 tg, uint lane, uint sg, threadgroup uint4 *tiles) {
    const uint it = tg.x * 4 + sg;
    const uint op = p.start / 32 + tg.y;
    w += (ulong(op) * (p.total_k / 16) + p.k0 / 16 + it) * N;
    constexpr uint words = N / 2;
    const uint end = (lane + 1) * words;
    const uint last = (end - 1) / 32;
    const uint prev = last ? last - 1 : words - 1;
    const uint sh = 32 * (last + 1) - end;
    const uint r = lane & 3, c = lane >> 2;
    threadgroup ushort *tile = (threadgroup ushort *)(tiles + sg * 32);
    #pragma unroll
    for (uint half_tile = 0; half_tile < 2; ++half_tile) {
        const device uint *src = w + half_tile * words;
        ulong bits;
        if constexpr (N == 64) {
            const uint cur_w = src[lane];
            const uint prev_w = simd_shuffle(cur_w, (lane + 31u) & 31u);
            bits = (ulong(prev_w) << 32) | cur_w;
        } else {
            bits = ((ulong(src[prev]) << 32) | src[last]) >> sh;
            if constexpr (N == 56) {
                // Four 7-bit steps require 37 bits. Only sh=28 needs the 37th bit.
                if (sh == 28) bits |= ulong(src[prev ? prev - 1 : words - 1] & 1) << 36;
            }
        }
        const uint hi = uint(bits >> (N / 4)), lo = uint(bits);
        const uint idx = (half_tile * 16 + c) * 8 + r;
        tile[idx]      = pair_i8<N>(hi >> (N / 8));
        tile[idx + 4]  = pair_i8<N>(hi);
        tile[idx + 64] = pair_i8<N>(lo >> (N / 8));
        tile[idx + 68] = pair_i8<N>(lo);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Transpose in 512 bytes per SIMD group. Four adjacent stores cover 64 bytes.
    const uint row = sg * 8 + c;
    out[(tg.y * 32 + row) * (p.k / 16) + tg.x * 4 + r] = tiles[r * 32 + row];
}

#define DEFINE_STQ(N) \
kernel void glimmer_dequant_i8_##N( \
    const device uint *w [[buffer(0)]], device uint4 *out [[buffer(1)]], \
    constant Params &p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 tiles[4 * 32]; \
    stq_dequant_to_i8_slab<N>(w, out, p, tg, lane, sg, tiles); \
}
DEFINE_STQ(32)
DEFINE_STQ(40)
DEFINE_STQ(48)
DEFINE_STQ(56)
DEFINE_STQ(64)

// ZP16 reconstructs the BF16-rounded product before applying the signed ULP delta.
template<bool ZP>
inline float2 unpack_sb(const device ushort *a, const device ushort *b,
                        threadgroup const uint *lut, ulong i, bool f16) {
    if constexpr (!ZP) return float2(unpack16(a[i], f16), unpack16(b[i], f16));
    const uint code = a[i], e = lut[code >> 8];
    const uint sb = ((code & 0x80) << 8) | ((e & 255) << 7) | (code & 127);
    const float s = as_type<float>(sb << 16);
    const uint z = (e >> 8) & 255;
    const uint raw = as_type<uint>(-float(z) * s);
    const int delta = int(char((e >> 16) & 255));
    const uint bias = z ? ((raw + 0x7fffu + ((raw >> 16) & 1)) >> 16) + uint(delta) : 0;
    return float2(s, as_type<float>(bias << 16));
}

inline void load_lut(const device ushort *b, threadgroup uint *lut, uint tid) {
    lut[tid] = ((const device uint *)b)[tid];
    lut[tid + 128] = ((const device uint *)b)[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<bool ZP>
inline void affine_amax(const device ushort *a, const device ushort *b, device float *ws,
                        Params p, uint row, uint tid, threadgroup uint *lut) {
    if constexpr (ZP) load_lut(b, lut, tid);
    if (row >= p.width) return;
    const uint ng = p.k / 64;
    const float qmax = ZP ? 15.0f : float((1u << p.kind) - 1);
    float peak = 0;
    for (uint g = tid & 31; g < ng; g += 32) {
        float2 sb = unpack_sb<ZP>(a, b, lut, ulong(row + p.start) * ng + g, p.flags & 2);
        peak = max(peak, max(abs(sb.y), abs(fma(qmax, sb.x, sb.y))));
    }
    peak = simd_max(peak);
    if (!(tid & 31)) ws[row] = peak / 127.0f;
}

#define DEFINE_AMAX(NAME, ZP) \
kernel void glimmer_##NAME##_amax( \
    const device ushort *a [[buffer(0)]], const device ushort *b [[buffer(1)]], \
    device float *ws [[buffer(2)]], constant Params &p [[buffer(3)]], \
    uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    threadgroup uint lut[ZP ? 256 : 1]; \
    affine_amax<ZP>(a, b, ws, p, tg * 4 + tid / 32, tid, lut); \
}
DEFINE_AMAX(affine, false)
DEFINE_AMAX(zp16, true)

template<bool ZP>
inline void affine_dequant_q4_group(const device uint *w, device uint4 *out,
                                    const device ushort *a, const device ushort *b,
                                    const device float *ws, Params p, uint2 gid,
                                    uint tid, threadgroup uint *lut) {
    if constexpr (ZP) load_lut(b, lut, tid);
    const uint g = gid.x, row = gid.y;
    const uint ng = p.k / 64;
    if (g >= ng || row >= p.width) return;
    const ulong grp = ulong(p.start + row) * (p.total_k / 64) + p.k0 / 64 + g;
    const float scale = ws[row];
    const float2 sb = unpack_sb<ZP>(a, b, lut, grp, p.flags & 2) * (scale ? 1.0f / scale : 0);
    const device uint *wp = w + grp * 8;
    const uint4 w0 = uint4(*(const device packed_uint4 *)(wp));
    const uint4 w1 = uint4(*(const device packed_uint4 *)(wp + 4));
    const uint words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    device uint4 *dst = out + (ulong(row) * ng + g) * 4;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint p0 = words[i * 2], p1 = words[i * 2 + 1];
        const float4 a0 = float4(ushort4(p0, p0 >> 4, p0 >> 8, p0 >> 12) & ushort(15));
        const float4 a1 = float4(ushort4(p0 >> 16, p0 >> 20, p0 >> 24, p0 >> 28) & ushort(15));
        const float4 b0 = float4(ushort4(p1, p1 >> 4, p1 >> 8, p1 >> 12) & ushort(15));
        const float4 b1 = float4(ushort4(p1 >> 16, p1 >> 20, p1 >> 24, p1 >> 28) & ushort(15));
        uint4 packed;
        packed.x = as_type<uint>(char4(rint(fma(a0, float4(sb.x), float4(sb.y)))));
        packed.y = as_type<uint>(char4(rint(fma(a1, float4(sb.x), float4(sb.y)))));
        packed.z = as_type<uint>(char4(rint(fma(b0, float4(sb.x), float4(sb.y)))));
        packed.w = as_type<uint>(char4(rint(fma(b1, float4(sb.x), float4(sb.y)))));
        dst[i] = packed;
    }
}

template<uint BITS, bool ZP>
inline void affine_dequant_to_i8_slab(const device uint *w, device uint4 *out,
                                      const device ushort *a, const device ushort *b,
                                      const device float *ws, Params p, uint idx,
                                      uint tid, threadgroup uint *lut) {
    if constexpr (ZP) load_lut(b, lut, tid);
    const uint stride = p.k / 32;
    if (idx >= p.width * stride) return;
    const uint row = idx / stride;
    const ulong src = ulong(p.start + row) * (p.total_k / 32) + p.k0 / 32 + idx - row * stride;
    const float scale = ws[row];
    const float2 sb = unpack_sb<ZP>(a, b, lut, src / 2, p.flags & 2) * (scale ? 1.0f / scale : 0);
    const device uint *wp = w + src * BITS;
    uint words[BITS];
    #pragma unroll
    for (uint j = 0; j < BITS; ++j) words[j] = wp[j];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint4 packed;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            float4 q;
            #pragma unroll
            for (uint l = 0; l < 4; ++l) {
                const uint pos = (i * 16 + j * 4 + l) * BITS;
                const uint off = pos & 31;
                uint val = words[pos / 32] >> off;
                if (off + BITS > 32) val |= words[pos / 32 + 1] << (32 - off);
                q[l] = float(val & ((1u << BITS) - 1));
            }
            packed[j] = as_type<uint>(char4(rint(fma(q, float4(sb.x), float4(sb.y)))));
        }
        out[idx * 2 + i] = packed;
    }
}

kernel void glimmer_dequant_i8_4(
    const device uint *w [[buffer(0)]], device uint4 *out [[buffer(1)]],
    const device ushort *a [[buffer(2)]], const device ushort *b [[buffer(3)]],
    const device float *ws [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint lut[1];
    affine_dequant_q4_group<false>(w, out, a, b, ws, p, gid, tid, lut);
}

kernel void glimmer_dequant_i8_16(
    const device uint *w [[buffer(0)]], device uint4 *out [[buffer(1)]],
    const device ushort *a [[buffer(2)]], const device ushort *b [[buffer(3)]],
    const device float *ws [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint lut[256];
    affine_dequant_q4_group<true>(w, out, a, b, ws, p, gid, tid, lut);
}

#define DEFINE_AFFINE(KIND, BITS, ZP) \
kernel void glimmer_dequant_i8_##KIND( \
    const device uint *w [[buffer(0)]], device uint4 *out [[buffer(1)]], \
    const device ushort *a [[buffer(2)]], const device ushort *b [[buffer(3)]], \
    const device float *ws [[buffer(4)]], constant Params &p [[buffer(5)]], \
    uint idx [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup uint lut[ZP ? 256 : 1]; \
    affine_dequant_to_i8_slab<BITS, ZP>(w, out, a, b, ws, p, idx, tid, lut); \
}
DEFINE_AFFINE(5, 5, false)
DEFINE_AFFINE(6, 6, false)

template<int BM, int BN, bool ADD, bool TAIL>
inline void matmul_i8(device int8_t *x, device int8_t *w, device int32_t *y, Params p, uint2 tg) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        ADD ? mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate :
              mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    using str = array<int64_t, 2>;
    const int m = tg.y * BM, n = tg.x * BN;
    const int k = p.k, width = p.width;
    const int rows = min(BM, int(p.m) - m), cols = min(BN, width - n);
    x += m * p.total_k + p.k0;
    w += n * k;
    y += m * width + n;
    if constexpr (!TAIL) {
        using xm = extents<int, dynamic_extent, BM>;
        using wn = extents<int, dynamic_extent, BN>;
        using mn = extents<int, BN, BM>;
        tensor<device int8_t, xm, tensor_inline> tx(x, xm(k), str{1, p.total_k});
        tensor<device int8_t, wn, tensor_inline> tw(w, wn(k), str{1, k});
        tensor<device int32_t, mn, tensor_inline> ty(y, mn(), str{1, width});
        auto dot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), int32_t>();
        if constexpr (ADD) dot.load(ty);
        op.run(tx, tw, dot);
        dot.store(ty);
    } else {
        using ext = extents<int, dynamic_extent, dynamic_extent>;
        tensor<device int8_t, ext, tensor_inline> tx(x, ext(k, rows), str{1, p.total_k});
        tensor<device int8_t, ext, tensor_inline> tw(w, ext(k, cols), str{1, k});
        tensor<device int32_t, ext, tensor_inline> ty(y, ext(cols, rows), str{1, width});
        auto dot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), int32_t>();
        if constexpr (ADD) dot.load(ty);
        op.run(tx, tw, dot);
        dot.store(ty);
    }
}

#define DEFINE_GEMM(BM, BN, ADD, TAIL, NAME) \
kernel void glimmer_i8_##NAME( \
    device int8_t *x [[buffer(0)]], device int8_t *w [[buffer(1)]], \
    device int32_t *y [[buffer(2)]], constant Params &p [[buffer(3)]], \
    uint2 tg [[threadgroup_position_in_grid]]) { matmul_i8<BM, BN, ADD, TAIL>(x, w, y, p, tg); }
DEFINE_GEMM(64, 64, false, false, 64x64)
DEFINE_GEMM(64, 128, false, false, 64x128)
DEFINE_GEMM(128, 64, false, false, 128x64)
DEFINE_GEMM(64, 128, true, false, add_64x128)
DEFINE_GEMM(128, 64, true, false, add_128x64)
DEFINE_GEMM(64, 128, false, true, tail_64x128)
DEFINE_GEMM(128, 64, false, true, tail_128x64)
DEFINE_GEMM(64, 128, true, true, tail_add_64x128)
DEFINE_GEMM(128, 64, true, true, tail_add_128x64)

// Single-chunk affine/ZP16 epilogue fused directly into NAX matmul2d (zero int32 slab traffic!).
template<int BM, int BN, bool TAIL, typename OutT>
inline void matmul_i8_fused(device int8_t *x, device int8_t *w, const device float *xs,
                            const device float *ws, device OutT *out, Params p, uint2 tg) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    using str = array<int64_t, 2>;
    const int m = tg.y * BM, n = tg.x * BN;
    const int k = p.k, width = p.width;
    const int rows = min(BM, int(p.m) - m), cols = min(BN, width - n);
    x += int64_t(m) * p.total_k + p.k0;
    w += int64_t(n) * k;
    out += int64_t(m + int(p.row0)) * p.dout + p.start + n;
    if constexpr (!TAIL) {
        using xm = extents<int, dynamic_extent, BM>;
        using wn = extents<int, dynamic_extent, BN>;
        using mn = extents<int, BN, BM>;
        tensor<device int8_t, xm, tensor_inline> tx(x, xm(k), str{1, p.total_k});
        tensor<device int8_t, wn, tensor_inline> tw(w, wn(k), str{1, k});
        auto dot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), int32_t>();
        op.run(tx, tw, dot);
        auto dout = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), OutT>();
        #pragma unroll
        for (uint16_t i = 0; i < dot.get_capacity(); ++i) {
            if (dot.is_valid_element(i)) {
                auto idx = dot.get_multidimensional_index(i);
                const int col = int(idx[0]), row = int(idx[1]);
                dout[i] = OutT(float(dot[i]) * xs[m + row] * ws[n + col]);
            }
        }
        tensor<device OutT, mn, tensor_inline> ty(out, mn(), str{1, int64_t(p.dout)});
        dout.store(ty);
    } else {
        using ext = extents<int, dynamic_extent, dynamic_extent>;
        tensor<device int8_t, ext, tensor_inline> tx(x, ext(k, rows), str{1, p.total_k});
        tensor<device int8_t, ext, tensor_inline> tw(w, ext(k, cols), str{1, k});
        auto dot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), int32_t>();
        op.run(tx, tw, dot);
        auto dout = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), OutT>();
        #pragma unroll
        for (uint16_t i = 0; i < dot.get_capacity(); ++i) {
            if (dot.is_valid_element(i)) {
                auto idx = dot.get_multidimensional_index(i);
                const int col = int(idx[0]), row = int(idx[1]);
                const float s = (row < rows && col < cols) ? (xs[m + row] * ws[n + col]) : 0.0f;
                dout[i] = OutT(float(dot[i]) * s);
            }
        }
        tensor<device OutT, ext, tensor_inline> ty(out, ext(cols, rows), str{1, int64_t(p.dout)});
        dout.store(ty);
    }
}

#define DEFINE_FUSED_GEMM(BM, BN, TAIL, SUF, OUTT, NAME) \
kernel void glimmer_i8_fused_##NAME##_##SUF( \
    device int8_t *x [[buffer(0)]], device int8_t *w [[buffer(1)]], \
    const device float *xs [[buffer(2)]], const device float *ws [[buffer(3)]], \
    device OUTT *out [[buffer(4)]], constant Params &p [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]]) { \
    matmul_i8_fused<BM, BN, TAIL, OUTT>(x, w, xs, ws, out, p, tg); \
}
DEFINE_FUSED_GEMM(64, 128, false, bf16, bfloat, 64x128)
DEFINE_FUSED_GEMM(64, 128, true,  bf16, bfloat, tail_64x128)
DEFINE_FUSED_GEMM(128, 64, false, bf16, bfloat, 128x64)
DEFINE_FUSED_GEMM(128, 64, true,  bf16, bfloat, tail_128x64)
DEFINE_FUSED_GEMM(64, 128, false, f16,  half,   64x128)
DEFINE_FUSED_GEMM(64, 128, true,  f16,  half,   tail_64x128)
DEFINE_FUSED_GEMM(128, 64, false, f16,  half,   128x64)
DEFINE_FUSED_GEMM(128, 64, true,  f16,  half,   tail_128x64)

kernel void glimmer_affine_post(
    const device int *y [[buffer(0)]], const device float *xs [[buffer(1)]],
    const device float *ws [[buffer(2)]], device ushort *out [[buffer(3)]],
    constant Params &p [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    const uint col = id.x * 4, row = id.y;
    if (col >= p.width) return;
    const float scale = xs[row];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        if (col + j < p.width) {
            float v = float(y[row * p.width + col + j]) * scale * ws[col + j];
            out[ulong(row + p.row0) * p.dout + p.start + col + j] = pack16(v, p.flags & 1);
        }
    }
}

inline float4 stq_post(int4 dot, float scale, Params p, uint lane) {
    const float bound = p.kind == 32 ? Pair1<32>::peak : p.kind == 40 ? Pair1<40>::peak :
                        p.kind == 48 ? Pair1<48>::peak : p.kind == 56 ? Pair1<56>::peak : Pair1<64>::peak;
    // Both scales commute with the transform. Convert the hot int32 slab only once.
    return fwht128(float4(dot), lane) * (scale * (bound / 127.0f));
}

kernel void glimmer_stq_post_fwht128_slab(
    const device int4 *y [[buffer(0)]], const device float *xs [[buffer(1)]],
    const device ushort *svh [[buffer(2)]], device ushort *out [[buffer(3)]],
    constant Params &p [[buffer(4)]], uint2 id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = id.x * 4, row = id.y;
    if (col >= p.width) return;
    float4 v = stq_post(y[(row * p.width + col) / 4], xs[row], p, lane);
    const uint base = p.start + col;
    const bool svh_f32 = (p.flags & 8) != 0;
    const bool out_f16 = (p.flags & 1) != 0;
    if (base + 3 < p.dout) {
        v *= diagonal4(svh, base / 4, svh_f32);
        device ushort *dst = out + ulong(row + p.row0) * p.dout + base;
        if (out_f16) *(device packed_half4 *)dst = packed_half4(half4(v));
        else *(device packed_ushort4 *)dst = packed_ushort4(as_type<ushort4>(bfloat4(v)));
    } else {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint i = base + j;
            if (i < p.dout)
                out[ulong(row + p.row0) * p.dout + i] = pack16(v[j] * diagonal(svh, i, svh_f32), out_f16);
        }
    }
}

// The up wave consumes the preceding gate slab. Each SIMD group owns a
// complete 128-element Hadamard block, including its temporary INT8 scale.
kernel void glimmer_stq_swiglu_slab(
    const device int4 *dot [[buffer(0)]], const device float *xs [[buffer(1)]],
    const device ushort *svh [[buffer(2)]], device ushort4 *gate [[buffer(3)]],
    const device ushort *suh [[buffer(4)]], device char4 *x [[buffer(5)]],
    device float *peaks [[buffer(6)]], constant Params &p [[buffer(7)]],
    uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint i = id.y * (p.width / 4) + id.x;
    const uint k = p.start / 4 + id.x;
    float4 v = stq_post(dot[i], xs[id.y], p, lane) * diagonal4(svh, k, p.flags & 8);
    if (!(p.flags & 16)) {
        gate[i] = (p.flags & 1) ? as_type<ushort4>(half4(v)) : as_type<ushort4>(bfloat4(v));
        return;
    }
    const float4 g = (p.flags & 1) ? float4(as_type<half4>(gate[i])) : float4(as_type<bfloat4>(gate[i]));
    v = fwht128(swiglu(g, v) * diagonal4(suh, k, p.flags & 32), lane);
    const float4 a = abs(v);
    const float peak = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    const uint idx = id.y * (p.dout / 4) + k;
    if (!lane) peaks[idx / 32] = peak;
    x[idx] = char4(rint(v * (peak > 0 ? 127.0f / peak : 0.0f)));
}

// Convert block scales to the single row scale expected by the down GEMM.
// Only one threadgroup touches each row, so this conversion is in place.
kernel void glimmer_stq_rescale(
    device char4 *x [[buffer(0)]], const device float *peaks [[buffer(1)]],
    device float *xs [[buffer(2)]], constant Params &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[16];
    const uint blocks = p.dout / 128;
    peaks += row * blocks;
    x += row * (p.dout / 4);
    float peak = simd_max(tid < blocks ? peaks[tid] : 0.0f);
    if (!lane) maxima[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(maxima[lane & 15]);
    if (!tid) xs[row] = peak / 127.0f;
    const float inv = peak > 0 ? 1.0f / peak : 0.0f;
    for (uint i = tid; i < p.dout / 4; i += 512)
        x[i] = char4(rint(float4(x[i]) * (peaks[i / 32] * inv)));
}
