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

struct BF12Params {
    uint m, k, n, start, width, e_base, esc_count;
};

// One threadgroup owns a complete row. Expand eight codes per lane, then
// patch escaped columns in place before handing the slab to NAX.
template<typename T>
inline void dequant_bf12(const device uint *sm, const device uint *c4,
                         const device uint *esc, const device uint *row_ptr,
                         device T *dst, BF12Params p, uint row, uint tid) {
    const uint src = p.start + row;
    const ulong offset = ulong(src) * (p.k / 8);
    dst += row * p.k;
    for (uint i = tid; i < p.k / 8; i += 256) {
        const uint2 s = uint2(((const device packed_uint2 *)sm)[offset + i]);
        const uint code = c4[offset + i];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const ushort4 b = ushort4(as_type<uchar4>(s[j]));
            const uint e = code >> (16 * j);
            const ushort4 exp = ushort4(e, e >> 4, e >> 8, e >> 12) & 15;
            const ushort4 bits = ((b & 128) << 8) | (b & 127) | ((exp + ushort(p.e_base)) << 7);
            const bfloat4 w = as_type<bfloat4>(select(bits, ushort4(0), exp == 15));
            ((device vec<T, 4> *)dst)[2 * i + j] = vec<T, 4>(w);
        }
    }
    const uint begin = row_ptr[src], end = min(row_ptr[src + 1], p.esc_count);
    if (begin >= end) return;
    threadgroup_barrier(mem_flags::mem_device);
    for (ulong i = ulong(begin) + tid; i < end; i += 256) {
        const uint v = esc[i], col = v & 0xffffu;
        if (col < p.k) dst[col] = T(as_type<bfloat>(ushort(v >> 16)));
    }
}

#define DEFINE_BF12_DEQUANT(SUF, T) \
kernel void glimmer_dequant_bf12_##SUF( \
    const device uint *sm [[buffer(0)]], const device uint *c4 [[buffer(1)]], \
    const device uint *esc [[buffer(2)]], const device uint *row_ptr [[buffer(3)]], \
    device T *w [[buffer(4)]], constant BF12Params &p [[buffer(5)]], \
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    dequant_bf12(sm, c4, esc, row_ptr, w, p, row, tid); \
}
DEFINE_BF12_DEQUANT(bf16, bfloat)
DEFINE_BF12_DEQUANT(f16, half)

template<int BM, int BN, bool TAIL, typename T>
inline void matmul_bf12(device T *x, device T *w, device T *y, BF12Params p, uint2 tg) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    const uint m = tg.y * BM, n = tg.x * BN;
    x += ulong(m) * p.k;
    w += n * p.k;
    y += ulong(m) * p.n + p.start + n;
    using str = array<int64_t, 2>;
    if constexpr (TAIL) {
        const int rows = min(uint(BM), p.m - m), cols = min(uint(BN), p.width - n);
        using ext = extents<int, dynamic_extent, dynamic_extent>;
        tensor<device T, ext, tensor_inline> tx(x, ext(p.k, rows), str{1, p.k});
        tensor<device T, ext, tensor_inline> tw(w, ext(p.k, cols), str{1, p.k});
        tensor<device T, ext, tensor_inline> ty(y, ext(cols, rows), str{1, p.n});
        op.run(tx, tw, ty);
    } else {
        using xm = extents<int, dynamic_extent, BM>;
        using wn = extents<int, dynamic_extent, BN>;
        using mn = extents<int, BN, BM>;
        tensor<device T, xm, tensor_inline> tx(x, xm(p.k), str{1, p.k});
        tensor<device T, wn, tensor_inline> tw(w, wn(p.k), str{1, p.k});
        tensor<device T, mn, tensor_inline> ty(y, mn(), str{1, p.n});
        op.run(tx, tw, ty);
    }
}

#define DEFINE_BF12_GEMM(BM, BN, TAIL, SUF, T, NAME) \
kernel void glimmer_bf12_##NAME##_##SUF( \
    device T *x [[buffer(0)]], device T *w [[buffer(1)]], device T *y [[buffer(2)]], \
    constant BF12Params &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    matmul_bf12<BM, BN, TAIL>(x, w, y, p, tg); \
}
#define BF12_TILES(BM, BN, NAME) \
    DEFINE_BF12_GEMM(BM, BN, false, bf16, bfloat, NAME) \
    DEFINE_BF12_GEMM(BM, BN, true, bf16, bfloat, tail_##NAME) \
    DEFINE_BF12_GEMM(BM, BN, false, f16, half, NAME) \
    DEFINE_BF12_GEMM(BM, BN, true, f16, half, tail_##NAME)
BF12_TILES(64, 64, 64x64)
BF12_TILES(64, 128, 64x128)
BF12_TILES(128, 64, 128x64)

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

// Pack one 16x32 left operand as 32 lane vectors. The PAIR1 lane holds
// two pairs eight channels apart. Apply the same K permutation to X once.
inline void pack_stq_x(device char4 *out, char4 q, uint row, uint k, uint stride) {
    const ushort2 pair = as_type<ushort2>(q);
    const ushort2 peer = simd_shuffle_xor(pair, 2);
    const ushort2 v = (k & 8) ? ushort2(peer.y, pair.y) : ushort2(pair.x, peer.x);
    const uint lane = ((row & 4) << 2) | ((k & 4) << 1) | ((row & 3) << 1) | ((k >> 3) & 1);
    const uint tile = (row / 16) * stride + (k & ~31u);
    out[(tile + lane) * 4 + ((k & 16) >> 3) + ((row & 8) >> 3)] = as_type<char4>(v);
}

// One threadgroup per token. Keep the first four blocks in registers.
// For wider rows recompute the remaining blocks rather than spill X_rot to DRAM.
template<bool STQ, bool GLU, bool PACK>
inline void quant_x(const device ushort *x, const device ushort *suh,
                    device char4 *out, device float *xs, Params p, uint row,
                    uint tid, uint lane, uint sg, threadgroup float *maxima) {
    if constexpr (PACK) {
        if (row >= p.m) {
            for (uint k = tid * 4; k < p.k; k += 2048) pack_stq_x(out, char4(0), row, k, p.k);
            return;
        }
    }
    x += ulong(p.row0 + row) * p.din * (GLU && (p.flags & 16) ? 2 : 1);
    if constexpr (!PACK) out += ulong(row) * (p.k / 4);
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
        const char4 q = char4(rint(v * inv));
        if constexpr (PACK) pack_stq_x(out, q, row, k, p.k);
        else out[k / 4] = q;
    }
}

#define DEFINE_QUANT(NAME, STQ, GLU, PACK) \
kernel void glimmer_##NAME##_quant( \
    const device ushort *x [[buffer(0)]], const device ushort *suh [[buffer(1)]], \
    device char4 *out [[buffer(2)]], device float *xs [[buffer(3)]], \
    constant Params &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float maxima[16]; \
    quant_x<STQ, GLU, PACK>(x, suh, out, xs, p, row, tid, lane, sg, maxima); \
}

DEFINE_QUANT(affine, false, false, false)
DEFINE_QUANT(stq, true, false, false)
DEFINE_QUANT(affine_swiglu, false, true, false)
DEFINE_QUANT(stq_swiglu, true, true, false)
DEFINE_QUANT(stq_pack, true, false, true)
DEFINE_QUANT(rotated_pack, false, false, true)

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

template<uint N, bool DIRECT = false>
inline ushort pair_i8(uint window) {
    const uint prod = (window & 65535u) * Pair1<N>::mul;
    const half2 a = as_type<half2>(prod & Pair1<N>::m0);
    const half2 b = as_type<half2>(rotate(prod, Pair1<N>::rot) & Pair1<N>::m1);
    const float2 v = float2(a.x + a.y, b.x + b.y);
    if constexpr (DIRECT) {
        // FP32 spacing is one around 1.5 * 2^23. The low byte holds the
        // rounded signed result throughout the bounded range [-127, 127].
        const uint2 q = as_type<uint2>(fma(v, float2(4096.0f * 127.0f / Pair1<N>::peak),
                                           float2(12582912.0f)));
        return as_type<ushort>(uchar2(q));
    }
    return as_type<ushort>(char2(rint(v * (4096.0f * 127.0f / Pair1<N>::peak))));
}

// One circular 16x16 stream. The four overlapping windows produce two
// contiguous INT8 quads in the K order chosen by pack_stq_x.
template<uint N>
inline uint2 stq_quads(const device uint *src, uint lane) {
    constexpr uint words = N / 2;
    const uint end = (lane + 1) * words;
    const uint last = (end - 1) / 32;
    const uint prev = last ? last - 1 : words - 1;
    const uint sh = 32 * (last + 1) - end;
    const ulong bits = ((ulong(src[prev]) << 32) | src[last]) >> sh;
    uint hi = uint(bits >> (N / 4));
    const uint lo = uint(bits);
    if constexpr (N == 56) {
        if (sh == 28) hi |= (src[prev ? prev - 1 : words - 1] & 1) << 22;
    }
    return uint2(as_type<uint>(ushort2(pair_i8<N, true>(hi >> (N / 8)), pair_i8<N, true>(hi))),
                 as_type<uint>(ushort2(pair_i8<N, true>(lo >> (N / 8)), pair_i8<N, true>(lo))));
}

// Each SIMD group decodes two adjacent K tiles into the right operand.
// Reuse it across two 32-row panels without threadgroup traffic.
template<uint N>
inline void stq_direct(const device uint4 *x, const device uint *w, device int *y,
                       Params p, uint2 tg, uint l) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>());
    using right_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>());
    auto c0 = op.template get_destination_cooperative_tensor<left_t, right_t, int>();
    auto c1 = op.template get_destination_cooperative_tensor<left_t, right_t, int>();
    #pragma unroll
    for (ushort i = 0; i < c0.get_capacity(); ++i) {
        c0[i] = c1[i] = 0;
    }
    const uint fm = ((l >> 2) & 4) | ((l >> 1) & 3);
    const uint fn = ((l >> 2) & 2) | (l & 1);
    const uint lane = fm * 4 + fn;
    const uint m = tg.x * 64, n = tg.y * 16;
    w += ulong((p.start + n) / 32) * (p.k / 16) * N + (tg.y & 1) * (N / 2);
    x += m * (p.k / 16) + l;
    y += m * p.width + n;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < p.k; i += 32, w += 2 * N, x += 32) {
        right_t b;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint2 v = stq_quads<N>(w + j * N, lane);
            #pragma unroll
            for (uint e = 0; e < 8; ++e) b[j * 8 + e] = as_type<char4>(v[e / 4])[e % 4];
        }
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            left_t a;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const uint4 v = x[(2 * r + j) * p.k];
                #pragma unroll
                for (uint e = 0; e < 16; ++e) a[j * 16 + e] = as_type<char4>(v[e / 4])[e % 4];
            }
            if (r == 0) op.run(a, b, c0);
            else op.run(a, b, c1);
        }
    }
    using shape = extents<int, 16, 32>;
    using panel = tensor<device int, shape, tensor_inline>;
    const array<int64_t, 2> stride{1, p.width};
    panel out0(y, shape(), stride), out1(y + 32 * p.width, shape(), stride);
    c0.store(out0);
    c1.store(out1);
}

#define DIRECT_STQ(N) \
kernel void glimmer_stq_direct_##N( \
    const device uint4 *x [[buffer(0)]], const device uint *w [[buffer(1)]], \
    device int *y [[buffer(2)]], constant Params &p [[buffer(3)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) { \
    stq_direct<N>(x, w, y, p, tg, l); \
}
DIRECT_STQ(32)
DIRECT_STQ(40)
DIRECT_STQ(48)
DIRECT_STQ(56)
DIRECT_STQ(64)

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

inline float4 stq_post(float4 dot, float scale, Params p, uint lane) {
    const float bound = p.kind == 32 ? Pair1<32>::peak : p.kind == 40 ? Pair1<40>::peak :
                        p.kind == 48 ? Pair1<48>::peak : p.kind == 56 ? Pair1<56>::peak : Pair1<64>::peak;
    return fwht128(dot, lane) * (scale * (bound / 127.0f));
}

kernel void glimmer_stq_post_fwht128_slab(
    const device int4 *y [[buffer(0)]], const device float *xs [[buffer(1)]],
    const device ushort *svh [[buffer(2)]], device ushort *out [[buffer(3)]],
    constant Params &p [[buffer(4)]], uint2 id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = id.x * 4, row = id.y;
    if (col >= p.width) return;
    const int4 dot = y[(row * p.width + col) / 4];
    float4 v = stq_post(float4(dot), xs[row], p, lane);
    const uint base = p.start + col;
    const bool svh_f32 = (p.flags & 8) != 0;
    const bool out_f16 = (p.flags & 1) != 0;
    if (base + 3 < p.dout) {
        v *= diagonal4(svh, base / 4, svh_f32);
        device ushort *dst = out + ulong(row + p.row0) * p.dout + base;
        if (p.flags & 32) {
            const ushort4 prev = ushort4(*(device packed_ushort4 *)dst);
            v += out_f16 ? float4(as_type<half4>(prev)) : float4(as_type<bfloat4>(prev));
        }
        if (out_f16) *(device packed_half4 *)dst = packed_half4(half4(v));
        else *(device packed_ushort4 *)dst = packed_ushort4(as_type<ushort4>(bfloat4(v)));
    } else {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint i = base + j;
            if (i < p.dout) {
                device ushort *dst = out + ulong(row + p.row0) * p.dout + i;
                const float prev = (p.flags & 32) ? unpack16(*dst, out_f16) : 0;
                *dst = pack16(prev + v[j] * diagonal(svh, i, svh_f32), out_f16);
            }
        }
    }
}

// One threadgroup owns both INT32 products for one row of a slab.
// Packed gate-up can split a Hadamard block. Only that case needs a shuffle.
struct GluParams {
    Params gate, up;
    uint inter, down_f32, shift, chunk;
};

kernel void glimmer_stq_swiglu_slab(
    const device int4 *gate [[buffer(0)]], const device int4 *up [[buffer(1)]],
    const device float *gs [[buffer(2)]], const device float *us [[buffer(3)]],
    const device ushort *gv [[buffer(4)]], const device ushort *uv [[buffer(5)]],
    const device ushort *suh [[buffer(6)]], device ushort4 *x [[buffer(7)]],
    constant GluParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    // Direct tiles use one SIMD group per 128 columns. Only the staged
    // path shifts a packed boundary, within a single 384+128 channel group.
    threadgroup float4 shifted[(384 + 128) / 4];
    const uint row = tg.x;
    tid += tg.y * 32;
    const uint offset = p.gate.start / 4 + tid;
    const uint size = p.gate.width / 4;
    float4 u = stq_post(float4(up[row * (p.up.width / 4) + tid]), us[row], p.up, lane)
               * diagonal4(uv, p.up.start / 4 + tid, p.up.flags & 8);
    if (p.shift) {
        shifted[tid] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < size) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint j = tid * 4 + p.shift + i;
                u[i] = j < p.up.width ? shifted[j / 4][j % 4] : 0;
            }
        }
    }
    if (tid < size) {
        float4 g = stq_post(float4(gate[row * size + tid]), gs[row], p.gate, lane)
                   * diagonal4(gv, offset, p.gate.flags & 8);
        float4 a = swiglu(g, u) * diagonal4(suh, offset, p.down_f32);
        if (offset * 4 + 3 >= p.inter) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) if (offset * 4 + j >= p.inter) a[j] = 0;
        }
        const float4 v = fwht128(a, lane);
        x[row * (p.chunk / 4) + tid] = p.gate.flags & 1 ? as_type<ushort4>(half4(v))
                                                       : as_type<ushort4>(bfloat4(v));
    }
}

struct FlashParams {
    uint q_len, kv_len, n_heads, n_kv;
    uint start_pos, causal, window_size, ring_size;
    uint gated, sparse_block_size, sparse_num_blocks, kv_stride;
    float scale;
    uint q_token_major, staged_len;
};

// Each tile contains four tokens and all 16 query heads per KV head.
kernel void glimmer_flash_prepare_q(
    const device packed_uint4 *q [[buffer(0)]], device uint4 *tiles [[buffer(1)]],
    constant FlashParams &p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint offset = (tg.y * ((p.q_len + 3) / 4) + tg.x) * (64 * 16);
    const uint h = tg.y * 16 + tid / 16;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint t = min(tg.x * 4 + i, p.q_len - 1);
        const uint src = p.q_token_major ? t * p.n_heads + h : h * p.q_len + t;
        tiles[offset + i * 256 + tid] = q[src * 16 + tid % 16];
    }
}

template<typename T, uint BITS, typename Pointer>
inline void unpack_flash_group(const device void *cache, const device T *scales, const device T *biases,
                               uint g, Pointer dst) {
    const float4 scale = float4(scales[g]);
    const float4 bias = float4(biases[g]);
    using V = vec<T, 4>;
    const device packed_uint4 *src = (const device packed_uint4 *)cache + g * (BITS / 4);
    #pragma unroll
    for (uint j = 0; j < BITS / 4; ++j) {
        const uint4 packed = src[j];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint word = packed[i];
            if constexpr (BITS == 8) {
                dst[j * 4 + i] = V(fma(float4(as_type<uchar4>(word)), scale, bias));
            } else {
                constexpr uint4 shifts(0, 4, 8, 12);
                const float4 lo = float4((uint4(word) >> shifts) & 15u);
                const float4 hi = float4((uint4(word >> 16) >> shifts) & 15u);
                dst[i * 2] = V(fma(lo, scale, bias));
                dst[i * 2 + 1] = V(fma(hi, scale, bias));
            }
        }
    }
}

template<typename T, uint BITS>
inline void stage_flash_tile(
    const device void *k, const device T *ks, const device T *kb,
    const device void *v, const device T *vs, const device T *vb,
    const device T *staged_k, const device T *staged_v,
    constant FlashParams &p, uint head, uint base, uint end, uint tid,
    threadgroup T *tile) {
    constexpr uint BN = 64;
    constexpr uint width = BITS ? 4 : 16;
    constexpr uint count = BN * width;
    #pragma unroll
    for (uint id = tid; id < 2 * count; id += 256) {
        const bool value = id >= count;
        const uint idx = id % count;
        const uint pos = min(base + idx / width, end - 1);
        const uint col = idx % width;
        const device void *cache = value ? v : k;
        uint row = head * p.kv_stride + pos;
        if constexpr (!BITS) {
            if (p.ring_size) {
                const uint staged_len = p.staged_len ? p.staged_len : p.q_len;
                const uint staged_start = p.kv_len - staged_len;
                if (pos >= staged_start) {
                    cache = value ? staged_v : staged_k;
                    row = head * staged_len + (pos - staged_start);
                } else {
                    row = head * p.kv_stride + pos % p.ring_size;
                }
            }
            ((threadgroup uint4 *)tile)[id] = ((const device packed_uint4 *)cache)[row * width + col];
        } else {
            const uint g = row * width + col;
            unpack_flash_group<T, BITS>(cache, value ? vs : ks, value ? vb : kb, g,
                                       (threadgroup vec<T, 4> *)tile + id * 8);
        }
    }
}

// The command encoder expands one aligned KV window for all query tiles.
// Carry the online softmax across windows without rounding its FP32 state.
struct FlashWindow {
    FlashParams p;
    uint start, span;
};

// Lanes differing by bits 0 and 3 share a row. Four SIMD groups contribute to it.
template<bool SUM = false>
inline float4 flash_reduce(float4 x, uint4 rows, threadgroup float *stats, uint col, uint sub) {
    x = SUM ? x + simd_shuffle_xor(x, 1) : max(x, simd_shuffle_xor(x, 1));
    x = SUM ? x + simd_shuffle_xor(x, 8) : max(x, simd_shuffle_xor(x, 8));
    if (!col) {
        #pragma unroll
        for (ushort i = 0; i < 4; ++i) stats[rows[i] * 4 + sub] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (ushort i = 0; i < 4; ++i) {
        const float4 v = ((threadgroup float4 *)stats)[rows[i]];
        x[i] = SUM ? dot(v, float4(1)) : max(max(v.x, v.y), max(v.z, v.w));
    }
    return x;
}

template<typename T, bool RING>
inline auto flash_tile(const device void *cache, threadgroup T *tile, uint offset) {
    using Shape = extents<int, 128, 64>;
    if constexpr (RING) return tensor<device T, Shape, tensor_inline>((device T *)cache + offset, Shape());
    else return tensor<threadgroup T, Shape, tensor_inline>(tile, Shape());
}

// Eight SIMD groups split the 64-by-64 scores into a 2-by-4 grid.
// Each lane owns four rows, shared with lanes differing by bits 0 and 3.
// A row spans four groups. Exchange only its peak until the final reduction.
template<typename T, uint BITS, bool RING>
inline void flash_prefill(
    const device T *q, const device void *k, const device T *ks, const device T *kb,
    const device void *v, const device T *vs, const device T *vb,
    const device T *staged_k, const device T *staged_v, const device T *gate,
    const device uint *sparse_blocks, device T *out, constant FlashParams &p,
    uint2 tg, uint sg, uint lane, threadgroup T *tile) {
    using namespace mpp::tensor_ops;
    constexpr uint D = 128, BM = 64, BN = 64;
    constexpr auto qkd = matmul2d_descriptor(BM, BN, D, false, true, true);
    constexpr auto pvd = matmul2d_descriptor(BM, D, BN, false, false, true,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkd, execution_simdgroups<8>> qk;
    matmul2d<pvd, execution_simdgroups<8>> pv;
    using Q = tensor<device T, extents<int, D, BM>, tensor_inline>;
    using P = tensor<threadgroup half, extents<int, BN, BM>, tensor_inline>;
    using KV = decltype(flash_tile<T, RING>(k, tile, 0));
    using V = vec<T, 4>;
    const uint first = tg.x * 4;
    const uint first_pos = p.start_pos + first;
    const uint last_pos = p.start_pos + min(first + 4, p.q_len);
    const uint lo = p.window_size ? first_pos + 1 - min(first_pos + 1, p.window_size) : 0;
    const uint hi = p.causal ? min(last_pos, p.kv_len) : p.kv_len;
    const uint row = (sg / 4) * 16 + ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint col = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const uint sub = sg % 4;
    const uint4 rows = row + uint4(0, 8, 32, 40);
    const uint4 upper = first_pos + rows / 16 + 1;
    const uint4 lower = p.window_size ? upper - min(upper, p.window_size) : uint4(0);
    const float scale = p.scale * M_LOG2E_F;
    const uint q_tile = tg.y * ((p.q_len + 3) / 4) + tg.x;
    Q query((device T *)q + q_tile * BM * D, extents<int, D, BM>());
    auto acc = pv.template get_destination_cooperative_tensor<P, KV, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    float4 peak(-1e30f), mass(0.0f);

    // After QK, reuse the K tile for probabilities and cross-group statistics.
    threadgroup half *ptile = (threadgroup half *)tile;
    threadgroup float *stats = (threadgroup float *)(ptile + BM * BN);
    const uint blocks = !RING && p.sparse_block_size ? p.sparse_num_blocks : 1;
    for (uint block = 0; block < blocks; ++block) {
        uint begin = lo, end = hi;
        if constexpr (RING) {
            begin = lo / BN * BN;
        } else if (p.sparse_block_size) {
            const ulong start = ulong(sparse_blocks[block]) * p.sparse_block_size;
            if (start >= hi) continue;
            begin = max(begin, uint(start));
            end = uint(min(ulong(end), start + p.sparse_block_size));
        }
        for (uint base = begin; base < end; base += BN) {
            if constexpr (!RING) {
                stage_flash_tile<T, BITS>(k, ks, kb, v, vs, vb, staged_k, staged_v,
                                         p, tg.y, base, end, sg * 32 + lane, tile);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const device void *keys = k, *values = v;
            uint offset = 0;
            if constexpr (RING) {
                // Aligned blocks never straddle the wrap or the staged suffix.
                const uint staged = p.staged_len ? p.staged_len : p.q_len;
                const uint boundary = p.kv_len - staged;
                if (base >= boundary) {
                    keys = staged_k;
                    values = staged_v;
                    offset = (tg.y * staged + base - boundary) * D;
                } else {
                    offset = (tg.y * p.kv_stride + base % p.ring_size) * D;
                }
            }
            auto kt = flash_tile<T, RING>(keys, tile, offset);
            auto vt = flash_tile<T, RING>(values, tile + (RING ? 0 : D * BN), offset);
            auto scores = qk.template get_destination_cooperative_tensor<Q, KV, float>();
            qk.run(query, kt, scores);
            if constexpr (!RING) threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (ushort i = 0; i < scores.get_capacity(); ++i) scores[i] *= scale;
            if (base < lower.w || base + BN > end || (p.causal && base + BN > upper.x)) {
                #pragma unroll
                for (ushort i = 0; i < scores.get_capacity(); ++i) {
                    const uint key = base + sub * 16 + col + (i & 3);
                    if (key < lower[i / 4] || key >= end || (p.causal && key >= upper[i / 4]))
                        scores[i] = -1e35f;
                }
            }
            float4 next = peak;
            #pragma unroll
            for (ushort i = 0; i < scores.get_capacity(); ++i)
                next[i / 4] = max(next[i / 4], scores[i]);
            next = flash_reduce(next, rows, stats, col, sub);
            if (simd_any(any(next > peak))) {
                const float4 alpha = fast::exp2(peak - next);
                mass *= alpha;
                peak = next;
                #pragma unroll
                for (ushort i = 0; i < acc.get_capacity(); ++i)
                    acc[i] *= alpha[(i / 16) * 2 + ((i / 4) & 1)];
            }
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                float4 a;
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) a[j] = fast::exp2(scores[i * 4 + j] - peak[i]);
                mass[i] += dot(a, float4(1));
                *(threadgroup half4 *)(ptile + rows[i] * BN + sub * 16 + col) = half4(a);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            P probs(ptile, extents<int, BN, BM>());
            pv.run(probs, vt, acc);
            // Direct tiles do not overwrite P before the next peak exchange.
            if constexpr (!RING) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mass = flash_reduce<true>(mass, rows, stats, col, sub);
    const float4 inv = 1.0f / max(mass, 1e-30f);
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); i += 4) {
        const uint r = (i / 16) * 2 + ((i / 4) & 1);
        const uint h = tg.y * 16 + rows[r] % 16;
        const uint t = first + rows[r] / 16;
        if (t >= p.q_len) continue;
        const uint dst = p.gated ? t * p.n_heads + h : h * p.q_len + t;
        const uint offset = dst * D + col + sub * 16 + ((i / 8) & 1) * 64;
        float4 y;
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) y[j] = acc[i + j] * inv[r];
        if (p.gated) y /= 1.0f + precise::exp(-float4(*(const device V *)(gate + offset)));
        *(device V *)(out + offset) = V(y);
    }
}

#define DEFINE_FLASH(BITS, T, SUF, RING) \
kernel void glimmer_flash_##SUF( \
    const device T *q [[buffer(0)]], const device void *k [[buffer(1)]], \
    const device T *ks [[buffer(2)]], const device T *kb [[buffer(3)]], \
    const device void *v [[buffer(4)]], const device T *vs [[buffer(5)]], \
    const device T *vb [[buffer(6)]], const device T *staged_k [[buffer(7)]], \
    const device T *staged_v [[buffer(8)]], const device T *gate [[buffer(9)]], \
    const device uint *sparse_blocks [[buffer(10)]], device T *out [[buffer(11)]], \
    constant FlashParams &p [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 tile[RING ? (64 * 64 / 8 + 64) : 2 * 64 * 128 / 8]; \
    flash_prefill<T, BITS, RING>(q, k, ks, kb, v, vs, vb, staged_k, staged_v, gate, sparse_blocks, \
                              out, p, tg, sg, lane, (threadgroup T *)tile); \
}

DEFINE_FLASH(0, bfloat, 0_bf16, false)
DEFINE_FLASH(4, bfloat, 4_bf16, false)
DEFINE_FLASH(8, bfloat, 8_bf16, false)
DEFINE_FLASH(0, half, 0_f16, false)
DEFINE_FLASH(4, half, 4_f16, false)
DEFINE_FLASH(8, half, 8_f16, false)
DEFINE_FLASH(0, bfloat, ring_bf16, true)
DEFINE_FLASH(0, half, ring_f16, true)

// Spread channel outliers before row quantisation. Q and K share the same orthogonal transform.
inline float4 flash_rotate(float4 x, uint lane) {
    const uint4 d = lane * 4 + uint4(0, 1, 2, 3);
    return fwht128(select(-x, x, d % 7 < 4), lane);
}

// Use 16-channel blocks for V. The inverse then needs no exchange between SIMD groups.
// NAX distributes each output block across lanes with XOR distances 1 and 8.
template<bool INVERSE>
inline float4 rotate_v(float4 x, uint lane) {
    const uint4 d = (lane % 4) * 4 + uint4(0, 1, 2, 3);
    if constexpr (!INVERSE) x = select(-x, x, d % 7 < 4);
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(x.xy + x.zw, x.xy - x.zw);
    float4 y = simd_shuffle_xor(x, 1);
    x = lane & 1 ? y - x : x + y;
    y = simd_shuffle_xor(x, INVERSE ? 8 : 2);
    x = lane & 2 ? y - x : x + y;
    if constexpr (INVERSE) x = select(-x, x, d % 7 < 4);
    return x * 0.25f;
}

// Store head-major rows followed by one FP32 scale per row.
inline char4 flash_pack_i8(float4 x, device char4 *dst, uint rows, uint row, uint lane, float factor) {
    const float4 a = abs(x);
    const float peak = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    const float inv = peak > 0 ? 127.0f / peak : 0.0f;
    const char4 code = char4(rint(x * inv));
    dst[row * 32 + lane] = code;
    if (!lane) ((device float *)(dst + rows * 32))[row] = peak * (factor / 127.0f);
    return code;
}

struct FlashQuery {
    FlashParams p;
    uint tiled;
};

#define DEFINE_PREPARE_I8(T, SUF) \
kernel void glimmer_flash_prepare_q_i8_##SUF( \
    const device vec<T, 4> *q [[buffer(0)]], device char4 *tiles [[buffer(1)]], \
    constant FlashQuery &query [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    constant FlashParams &p = query.p; \
    const uint t = min(tg.x / 2, p.q_len - 1), h = tg.y * 16 + tg.x % 2 * 8 + tid / 32; \
    const uint padded = (p.q_len + 3) / 4 * 4; \
    const uint dst = tg.y * padded * 16 + tg.x * 8 + tid / 32; \
    const uint src = query.tiled ? dst : p.q_token_major ? t * p.n_heads + h : h * p.q_len + t; \
    const float4 x = flash_rotate(float4(q[src * 32 + tid % 32]), tid % 32); \
    flash_pack_i8(x, tiles, padded * p.n_heads, dst, tid % 32, p.scale * M_LOG2E_F); \
}

DEFINE_PREPARE_I8(bfloat, bf16)
DEFINE_PREPARE_I8(half, f16)

template<typename T, uint BITS>
inline float4 flash_row4(const device void *data, const device T *scale, const device T *bias,
                         uint row, uint lane) {
    const uint i = row * 32 + lane;
    if constexpr (!BITS) return float4(((const device vec<T, 4> *)data)[i]);
    const uint word = BITS == 8 ? ((const device uint *)data)[i] : ((const device ushort *)data)[i];
    const uint4 code = (uint4(word) >> (uint4(0, 1, 2, 3) * BITS)) & ((1u << BITS) - 1);
    return fma(float4(code), float(scale[i / 8]), float(bias[i / 8]));
}

template<typename T, uint BITS>
inline void expand_flash_window_i8(const device void *k, const device T *ks, const device T *kb,
                                   const device void *v, const device T *vs, const device T *vb,
                                   device char4 *dst, constant FlashWindow &w, uint2 tg, uint tid,
                                   threadgroup short4 *sums) {
    const bool value = tg.y >= w.p.n_kv;
    const uint head = tg.y % w.p.n_kv;
    const uint lane = tid % 32, sg = tid / 32;
    const uint rows = w.span * w.p.n_kv;
    const uint start = head * w.span + tg.x * 64;
    dst += value ? rows * 33 : 0;
    short4 sum = 0;
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) {
        const uint pos = tg.x * 64 + sg + i * 8;
        const uint src = head * w.p.kv_stride + min(w.start + pos, w.p.kv_len - 1);
        float4 x = flash_row4<T, BITS>(value ? v : k, value ? vs : ks, value ? vb : kb, src, lane);
        x = value ? rotate_v<false>(x, lane) : flash_rotate(x, lane);
        sum += short4(flash_pack_i8(x, dst, rows, head * w.span + pos, lane, 1.0f));
    }
    // Precompute the column sums for the signed probability offset. Include padded keys.
    if (value) {
        sums[tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            for (ushort i = 1; i < 8; ++i) sum += sums[i * 32 + lane];
            ((device short4 *)(dst + rows * 33))[start / 2 + lane] = sum;
        }
    }
}

#define DEFINE_EXPAND_I8(BITS, T, SUF) \
kernel void glimmer_flash_expand_i8_##BITS##_##SUF( \
    const device void *k [[buffer(0)]], const device T *ks [[buffer(1)]], \
    const device T *kb [[buffer(2)]], const device void *v [[buffer(3)]], \
    const device T *vs [[buffer(4)]], const device T *vb [[buffer(5)]], \
    device char4 *dst [[buffer(6)]], constant FlashWindow &w [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup short4 sums[256]; \
    expand_flash_window_i8<T, BITS>(k, ks, kb, v, vs, vb, dst, w, tg, tid, sums); \
}

DEFINE_EXPAND_I8(0, bfloat, bf16)
DEFINE_EXPAND_I8(4, bfloat, bf16)
DEFINE_EXPAND_I8(8, bfloat, bf16)
DEFINE_EXPAND_I8(0, half, f16)
DEFINE_EXPAND_I8(4, half, f16)
DEFINE_EXPAND_I8(8, half, f16)

// Each thread owns four rows of four scores. Two groups of four outputs belong to each row.
inline uint pv_row(uint i) { return i / 4 * 2 + i % 2; }

template<typename T>
inline void flash_window_i8(device int8_t *q, device int8_t *k, device int8_t *v,
                            const device T *gate, device T *out, device float4 *state,
                            constant FlashWindow &w, uint2 tg, uint sg, uint lane,
                            threadgroup int8_t *ptile, threadgroup float *stats) {
    using namespace mpp::tensor_ops;
    constexpr uint BM = 64, BN = 64, D = 128;
    constexpr auto qkd = matmul2d_descriptor(BM, BN, D, false, true, true);
    constexpr auto pvd = matmul2d_descriptor(BM, D, BN, false, false, true);
    matmul2d<qkd, execution_simdgroups<8>> qk;
    matmul2d<pvd, execution_simdgroups<8>> pv;
    using Q = tensor<device int8_t, extents<int, D, BM>, tensor_inline>;
    using P = tensor<threadgroup int8_t, extents<int, BN, BM>, tensor_inline>;
    using KV = tensor<device int8_t, extents<int, D, BN>, tensor_inline>;

    constant FlashParams &p = w.p;
    const uint first = tg.x * 4, padded = (p.q_len + 3) / 4 * 4;
    const uint tile = (tg.y * padded + first) * 16;
    const uint row = sg / 4 * 16 + ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint col = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const uint sub = sg % 4, tid = sg * 32 + lane, j = col + sub * 16;
    const uint4 rows = row + uint4(0, 8, 32, 40);
    const uint4 upper = p.start_pos + first + rows / 16 + 1;
    const uint hi = p.causal ? min(p.start_pos + first + 4, p.kv_len) : p.kv_len;
    const uint end = min(w.start + w.span, hi);
    const device float *qscale = (const device float *)(q + padded * p.n_heads * D);
    const device float *ks = (const device float *)(k + p.n_kv * w.span * D);
    const device float *vs = (const device float *)(v + p.n_kv * w.span * D);
    const device short4 *sums = (const device short4 *)(vs + p.n_kv * w.span);
    Q query(q + tile * D, extents<int, D, BM>());
    float4 qs, peak(-1e30f), mass(0.0f), acc[8];
    state += tile * (D + 2) / 4;
    device float2 *carry = (device float2 *)(state + BM * D / 4);
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) acc[i] = w.start ? state[i * 256 + tid] : float4(0);
    #pragma unroll
    for (ushort i = 0; i < 4; ++i) {
        qs[i] = qscale[tile + rows[i]];
        if (w.start) {
            const float2 m = carry[rows[i]];
            peak[i] = m.x;
            // Only one lane contributes the previous normaliser to the next reduction.
            if (!j) mass[i] = m.y;
        }
    }

    for (uint base = w.start; base < end; base += BN) {
        const uint offset = tg.y * w.span + base - w.start;
        KV kt(k + offset * D, extents<int, D, BN>());
        KV vt(v + offset * D, extents<int, D, BN>());
        auto dot_q = qk.template get_destination_cooperative_tensor<Q, KV, int32_t>();
        qk.run(query, kt, dot_q);
        const float4 scale = *(const device float4 *)(ks + offset + j);
        float4 score[4], next = peak;
        #pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            const ushort d = 4 * i;
            float4 x = float4(dot_q[d], dot_q[d + 1], dot_q[d + 2], dot_q[d + 3]) * qs[i] * scale;
            if (base + BN > end || (p.causal && base + BN > upper.x)) {
                const uint bound = p.causal ? min(end, upper[i]) : end;
                x = select(x, float4(-1e35f), base + j + uint4(0, 1, 2, 3) >= bound);
            }
            score[i] = x;
            next[i] = max(next[i], max(max(x.x, x.y), max(x.z, x.w)));
        }
        next = flash_reduce(next, rows, stats, col, sub);
        if (simd_any(any(next > peak))) {
            const float4 alpha = fast::exp2(peak - next);
            mass *= alpha;
            peak = next;
            #pragma unroll
            for (ushort i = 0; i < 8; ++i) acc[i] *= alpha[pv_row(i)];
        }

        const float4 vscale = *(const device float4 *)(vs + offset + j);
        float4 maximum;
        #pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            const float4 prob = fast::exp2(score[i] - peak[i]);
            mass[i] += dot(prob, float4(1));
            const float4 x = prob * vscale;
            score[i] = x;
            maximum[i] = max(max(x.x, x.y), max(x.z, x.w));
        }
        maximum = flash_reduce(maximum, rows, stats + BM * 4, col, sub);
        // Map [0, 254] onto signed INT8. Undo the offset with the exact tile sums after PV.
        const float4 inv = select(float4(0), 254.0f / maximum, maximum > 0);
        #pragma unroll
        for (ushort i = 0; i < 4; ++i)
            *(threadgroup char4 *)(ptile + rows[i] * BN + j) = char4(rint(score[i] * inv[i]) - 127.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        P probs(ptile, extents<int, BN, BM>());
        auto dot_v = pv.template get_destination_cooperative_tensor<P, KV, int32_t>();
        pv.run(probs, vt, dot_v);
        #pragma unroll
        for (ushort i = 0; i < 8; ++i) {
            const ushort d = 4 * i;
            const int4 dot(dot_v[d], dot_v[d + 1], dot_v[d + 2], dot_v[d + 3]);
            const int4 bias = int4(sums[offset / 2 + j / 4 + (i / 2 % 2) * 16]);
            acc[i] += float4(dot + 127 * bias) * (maximum[pv_row(i)] / 254.0f);
        }
    }
    mass = flash_reduce<true>(mass, rows, stats, col, sub);
    if (w.start + w.span < p.kv_len) {
        if (!j) {
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) carry[rows[i]] = float2(peak[i], mass[i]);
        }
        #pragma unroll
        for (ushort i = 0; i < 8; ++i) state[i * 256 + tid] = acc[i];
        return;
    }

    const float4 inv_mass = 1.0f / max(mass, 1e-30f);
    using V = vec<T, 4>;
    #pragma unroll
    for (ushort i = 0; i < 8; ++i) {
        const uint r = pv_row(i);
        const uint h = tg.y * 16 + rows[r] % 16;
        const uint t = first + rows[r] / 16;
        if (t >= p.q_len) continue;
        const uint dst = p.gated ? t * p.n_heads + h : h * p.q_len + t;
        const uint offset = dst * D + j + (i / 2 % 2) * 64;
        float4 y = rotate_v<true>(acc[i] * inv_mass[r], col / 4);
        if (p.gated) y /= 1.0f + precise::exp(-float4(*(const device V *)(gate + offset)));
        *(device V *)(out + offset) = V(y);
    }
}

#define DEFINE_WINDOW_I8(T, SUF) \
kernel void glimmer_flash_window_i8_##SUF( \
    device int8_t *q [[buffer(0)]], device int8_t *k [[buffer(1)]], device int8_t *v [[buffer(2)]], \
    const device T *gate [[buffer(3)]], device T *out [[buffer(4)]], device float4 *state [[buffer(5)]], \
    constant FlashWindow &w [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup int8_t tile[64 * 64]; \
    threadgroup float stats[2 * 64 * 4]; \
    flash_window_i8<T>(q, k, v, gate, out, state, w, tg, sg, lane, tile, stats); \
}

DEFINE_WINDOW_I8(bfloat, bf16)
DEFINE_WINDOW_I8(half, f16)

// One threadgroup per hidden row. Keep the intermediate residual in registers.
struct NormParams {
    uint width, flags; // FP32 weights, FP32 next weights, tap, next normalisation
    float eps, next_eps;
};

inline float norm_inv(float sum, uint width, float eps, threadgroup float *partial, uint tid) {
    sum = simd_sum(sum);
    if (!(tid % 32)) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(tid % 32 < 8 ? partial[tid % 32] : 0.0f);
    return precise::rsqrt(sum / float(width) + eps);
}

template<typename T>
inline float4 centered_weight(const device void *weight, uint i, bool fp32) {
    using V = vec<T, 4>;
    float4 w = fp32 ? ((const device float4 *)weight)[i] : float4(((const device V *)weight)[i]);
    return float4(V(1.0f + w));
}

template<typename T, bool ADD>
inline void prefill_norm(const device T *sub, const device void *w, const device T *res,
                         const device void *next_w, device T *out, device T *norm, device T *tap,
                         constant NormParams &p, uint row, uint tid, threadgroup float *partial) {
    using V = vec<T, 4>;
    const uint base = row * (p.width / 4);
    float sum = 0;
    V x[8];
    for (uint j = 0, i = tid; i < p.width / 4; ++j, i += 256) {
        x[j] = ((const device V *)sub)[base + i];
        sum += dot(float4(x[j]), float4(x[j]));
    }
    const float inv = norm_inv(sum, p.width, p.eps, partial, tid);
    sum = 0;
    for (uint j = 0, i = tid; i < p.width / 4; ++j, i += 256) {
        // MLX rounds the normalised row to the activation dtype before applying the weight.
        V y = V(float4(V(float4(x[j]) * inv)) * centered_weight<T>(w, i, p.flags & 1));
        if constexpr (ADD) {
            x[j] = V(float4(((const device V *)res)[base + i]) + float4(y));
            ((device V *)out)[base + i] = x[j];
            if (p.flags & 4) ((device V *)tap)[base + i] = x[j];
            sum += dot(float4(x[j]), float4(x[j]));
        } else {
            ((device V *)norm)[base + i] = y;
        }
    }
    if (ADD && (p.flags & 8)) {
        const float scale = norm_inv(sum, p.width, p.next_eps, partial + 8, tid);
        for (uint j = 0, i = tid; i < p.width / 4; ++j, i += 256)
            ((device V *)norm)[base + i] = V(float4(V(float4(x[j]) * scale)) * centered_weight<T>(next_w, i, p.flags & 2));
    }
}

#define DEFINE_PREFILL_NORM(SUF, T) \
kernel void glimmer_prefill_centered_rmsnorm_##SUF( \
    const device T *x [[buffer(0)]], const device void *w [[buffer(1)]], device T *y [[buffer(2)]], \
    constant NormParams &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float partial[8]; \
    prefill_norm<T, false>(x, w, nullptr, nullptr, nullptr, y, nullptr, p, row, tid, partial); \
} \
kernel void glimmer_prefill_add_rms_res_rms_##SUF( \
    const device T *x [[buffer(0)]], const device void *w [[buffer(1)]], \
    const device T *res [[buffer(2)]], const device void *next_w [[buffer(3)]], \
    device T *y [[buffer(4)]], device T *norm [[buffer(5)]], device T *tap [[buffer(6)]], \
    constant NormParams &p [[buffer(7)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float partial[16]; \
    prefill_norm<T, true>(x, w, res, next_w, y, norm, tap, p, row, tid, partial); \
}

DEFINE_PREFILL_NORM(bf16, bfloat)
DEFINE_PREFILL_NORM(f16, half)

struct PrepParams {
    uint m, q_len, n_kv, start, stride, sliding, rope;
    float eps, qk_scale;
};

// Map each SIMD group to a head. Each lane owns one element of all four G32 groups.
template<typename T, uint BITS>
inline void store_prefill_kv(device void *dst, device T *scales, device T *biases,
                             uint row, uint lane, float4 x) {
    if constexpr (BITS == 0) {
        for (uint i = 0; i < 4; ++i) ((device T *)dst)[row * 128 + i * 32 + lane] = T(x[i]);
    } else {
        // MLX affine uses the endpoint furthest from zero and an exactly representable zero point.
        constexpr float bins = float((1u << BITS) - 1);
        const float4 lo = simd_min(x), hi = simd_max(x);
        const bool4 low = abs(lo) > abs(hi);
        const float4 edge = select(hi, lo, low);
        const float4 step = max(precise::divide(hi - lo, float4(bins)), 1e-7f);
        const float4 initial = select(-step, step, low);
        const float4 zero = round(precise::divide(edge, initial));
        const float4 bias = select(float4(0), edge, zero != 0);
        const float4 scale = select(initial, precise::divide(edge, zero), zero != 0);
        const uint4 code = uint4(clamp(round(precise::divide(x - bias, scale)), 0.0f, bins));
        constexpr uint pack = 32 / BITS;
        uint4 packed = code;
        #pragma unroll
        for (uint shift = 1; shift < pack; shift *= 2)
            packed |= simd_shuffle_down(packed, ushort(shift)) << (shift * BITS);
        if (lane % pack == 0) {
            for (uint i = 0; i < 4; ++i)
                ((device uint *)dst)[(row * 4 + i) * BITS + lane / pack] = packed[i];
        }
        if (!lane) {
            ((device vec<T, 4> *)scales)[row] = vec<T, 4>(scale);
            ((device vec<T, 4> *)biases)[row] = vec<T, 4>(bias);
        }
    }
}

template<typename T, uint BITS>
inline void prefill_qkvg(const device T *q, const device T *k, const device T *v,
                         const device float *freq, device T *tiles,
                         device void *kc, device T *ks, device T *kb,
                         device void *vc, device T *vs, device T *vb,
                         constant PrepParams &p, uint id, uint lane) {
    const uint kv_rows = p.m * p.n_kv, heads = p.n_kv * 16;
    const bool query = id >= kv_rows;
    const uint i = query ? id - kv_rows : id;
    const uint t = i / (query ? heads : p.n_kv);
    if (query && t >= p.q_len) return;
    const uint src = i * 128 + lane;
    const device T *plane = query ? q : k;
    float4 x;
    for (uint j = 0; j < 4; ++j) x[j] = float(plane[src + j * 32]);
    const float inv = precise::rsqrt(simd_sum(dot(x, x)) / 128.0f + p.eps);
    using V = vec<T, 4>;
    x = float4(V(x * inv));
    if (query) x = float4(V(x * float(T(p.qk_scale))));
    if (p.rope) {
        const uint pos = p.start + t + (query ? p.m - p.q_len : 0);
        const float2 angle = float(pos) * float2(freq[lane], freq[lane + 32]);
        const float2 cs = precise::cos(angle), sn = precise::sin(angle);
        x = float4(V(float4(x.xy * cs - x.zw * sn, x.zw * cs + x.xy * sn)));
    }
    if (query) {
        const uint head = i % heads;
        const uint padded = ((p.q_len + 3) / 4) * 4;
        const uint stop = t + 1 == p.q_len ? padded : t + 1;
        for (uint r = t; r < stop; ++r) {
            const uint dest = ((head / 16) * padded + r) * 16 + head % 16;
            for (uint j = 0; j < 4; ++j) tiles[dest * 128 + lane + j * 32] = T(x[j]);
        }
        return;
    }
    float4 y;
    for (uint j = 0; j < 4; ++j) y[j] = float(v[src + j * 32]);
    const uint row = (i % p.n_kv) * p.stride + t + (p.sliding ? 0 : p.start);
    store_prefill_kv<T, BITS>(kc, ks, kb, row, lane, x);
    store_prefill_kv<T, BITS>(vc, vs, vb, row, lane, y);
}

// A zero q_len dispatches only the KV rows.
#define DEFINE_PREP(BITS, T, SUF) \
kernel void glimmer_prefill_prep_qkvg_##SUF( \
    const device T *q [[buffer(0)]], const device T *k [[buffer(1)]], const device T *v [[buffer(2)]], \
    const device float *freq [[buffer(3)]], device T *tiles [[buffer(4)]], \
    device void *kc [[buffer(5)]], device T *ks [[buffer(6)]], device T *kb [[buffer(7)]], \
    device void *vc [[buffer(8)]], device T *vs [[buffer(9)]], device T *vb [[buffer(10)]], \
    constant PrepParams &p [[buffer(11)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    prefill_qkvg<T, BITS>(q, k, v, freq, tiles, kc, ks, kb, vc, vs, vb, p, tg * 4 + sg, lane); \
}

DEFINE_PREP(0, bfloat, bf16)
DEFINE_PREP(0, half, f16)
DEFINE_PREP(4, bfloat, q4)
DEFINE_PREP(8, bfloat, q8)
DEFINE_PREP(4, half, q4_f16)
DEFINE_PREP(8, half, q8_f16)

#define DEFINE_COMMIT(SUF) \
kernel void glimmer_prefill_swa_commit_ring_##SUF( \
    const device uint4 *k [[buffer(0)]], const device uint4 *v [[buffer(1)]], \
    device uint4 *ring_k [[buffer(2)]], device uint4 *ring_v [[buffer(3)]], \
    constant FlashParams &p [[buffer(4)]], uint2 id [[thread_position_in_grid]]) { \
    const uint m = p.staged_len; \
    const uint t = id.x / 16; \
    if (t >= min(m, p.ring_size)) return; \
    const uint src = (id.y * m + m - 1 - t) * 16 + id.x % 16; \
    const uint dst = (id.y * p.ring_size + (p.kv_len - 1 - t) % p.ring_size) * 16 + id.x % 16; \
    ring_k[dst] = k[src]; \
    ring_v[dst] = v[src]; \
}

DEFINE_COMMIT(bf16)
DEFINE_COMMIT(f16)

// Rebuild candidate envelopes in registers from live KV. This also covers restored and trimmed prefixes.
struct SparseParams {
    uint candidates, take, recent, n_kv, stride, padded_q, bits;
};

template<typename T>
inline void prefill_bound(const device void *kc, const device T *ks, const device T *kb,
                          const device T *q, device float *scores, constant SparseParams &p,
                          uint block, uint lane) {
    using V = vec<T, 4>;
    float best = -INFINITY;
    for (uint h = 0; h < p.n_kv; ++h) {
        // Score two 32-token centroids per 64-token block to avoid min/max box inflation.
        float4 m0(0.0f), m1(0.0f);
        for (uint i = 0; i < 64; ++i) {
            const uint row = h * p.stride + (block + 1) * 64 + i;
            float4 x;
            if (!p.bits) {
                x = float4(((const device V *)kc)[row * 32 + lane]);
            } else {
                const uint g = row * 4 + lane / 8;
                const uint idx = row * 32 + lane;
                const uint word = p.bits == 8 ? ((const device uint *)kc)[idx] : ((const device ushort *)kc)[idx];
                const uint4 code = (uint4(word) >> (uint4(0, 1, 2, 3) * p.bits)) & ((1u << p.bits) - 1);
                x = float4(code) * float(ks[g]) + float(kb[g]);
            }
            if (i < 32) m0 += x;
            else m1 += x;
        }
        m0 *= (1.0f / 32.0f);
        m1 *= (1.0f / 32.0f);
        // Use only the first query to avoid conditioning earlier outputs on later tokens.
        for (uint j = 0; j < 16; ++j) {
            const float4 a = float4(((const device V *)q)[(h * p.padded_q * 16 + j) * 32 + lane]);
            const float s0 = simd_sum(dot(a, m0));
            const float s1 = simd_sum(dot(a, m1));
            best = max(best, max(s0, s1));
        }
    }
    if (!lane) scores[block] = best;
}

#define DEFINE_BOUND(SUF, T) \
kernel void glimmer_prefill_bound_##SUF( \
    const device void *k [[buffer(0)]], const device T *ks [[buffer(1)]], const device T *kb [[buffer(2)]], \
    const device T *q [[buffer(3)]], device float *scores [[buffer(4)]], constant SparseParams &p [[buffer(5)]], \
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    prefill_bound(k, ks, kb, q, scores, p, block, lane); \
}
DEFINE_BOUND(bf16, bfloat)
DEFINE_BOUND(f16, half)

// One SIMD group ranks each candidate. Ties prefer the lower block number.
kernel void glimmer_prefill_select(const device float *scores [[buffer(0)]], device uint *blocks [[buffer(1)]],
                                   constant SparseParams &p [[buffer(2)]], uint i [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (!i) {
        if (!lane) blocks[0] = 0;
        for (uint j = lane; j < p.recent; j += 32) blocks[1 + p.take + j] = 1 + p.candidates + j;
    }
    uint rank = 0;
    const float s = scores[i];
    for (uint j = lane; j < p.candidates; j += 32)
        rank += uint(scores[j] > s || (scores[j] == s && j < i));
    rank = simd_sum(rank);
    if (!lane && rank < p.take) blocks[1 + rank] = i + 1;
}
