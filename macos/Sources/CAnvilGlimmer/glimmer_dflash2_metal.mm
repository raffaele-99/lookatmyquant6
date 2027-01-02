#import "glimmer_dflash2_metal.h"
#import "glimmer_metal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>

namespace {
using U = uint32_t;
using B = LamqBufRef;
using Grid = MTLSize;
using PSO = id<MTLComputePipelineState>;

constexpr U BF = 16, ZP = 17, CERT4 = 104, CERT5 = 105;
constexpr U splits = 16, max_extra = 512;

U div_up(U n, U d) { return (n + d - 1) / d; }
U bits(float f) { return std::bit_cast<U>(f); }
Grid grid(U x, U y = 1, U z = 1) { return MTLSizeMake(x, y, z); }

void check(bool ok, const char *what) {
    if (!ok) throw std::invalid_argument(what);
}

struct Linear {
    U kind = 0, M = 0, K = 0, flags = 0;
    B w[6]{};
    PSO short_batch = nil, tile8 = nil, tile16 = nil;
    bool tiled() const { return (kind == 4 || kind == ZP) && (flags & 4); }
    bool stq() const { return kind >= 32 && kind <= 64; }
    bool stq_s4() const { return kind == 48 && M % 128 == 0; }
    bool reg_q4(U t) const {
        return tiled() || ((kind == 4 || kind == ZP) && K % 256 == 0 && t > 2);
    }
    bool cert() const { return kind == CERT4 || kind == CERT5; }
    bool cert_reg() const { return (kind == CERT4 || kind == CERT5) && (flags & 64); }
    bool cert4_affine() const { return kind == CERT4 && (flags & 1) && !(flags & 32) && !(flags & 64); }
    bool cert5_affine() const { return kind == CERT5 && (flags & 1) && !(flags & 32) && !(flags & 64); }
};

struct Projection {
    const Linear &linear;
    B dst;
};

struct Layer {
    B input_ln, post_ln, q_norm, k_norm, att_base, mlp_base;
    Linear qkv, kv, q, k, v, o, gate_up, gate, up, down, att_conv, mlp_conv;
};

// Use a separate scratch arena. A target rollback can still need the target's scratch.
struct Arena {
    B tree;
    id<MTLBuffer> storage = nil;
    B x, norm, u, coeff, qkv, k, v, q_rot, k_blk, v_blk, partial, lse, attn;
    B proj, gate_up, act, taps, logits, ids_part, vals_part, ids, unary, sel, scores, extra_ids;
    std::vector<B> packed, kv;

    void create(LamqMetalContext *ctx, const GlimmerDF2Model &c, U parts) {
        size_t off = 0;
        auto take = [&](size_t n) -> B {
            B b{nil, off, n};
            off += lamq_align_up(n, 256);
            return b;
        };
        const U H = c.H, I = c.I, Q = c.Q * c.D, V = c.KV * c.D;
        const size_t T = 16, g = c.max_block - 1;
        x = take(2*T*H);
        norm = take(2*T*H);
        u = take(2*T*H);
        coeff = take(c.conv_group ? 8*T*(H / c.conv_group) : 0);
        qkv = take(2*T*(Q+2*V));
        k = take(2*T*V);
        v = take(2*T*V);
        q_rot = take(2*T*Q);
        k_blk = take(2*T*V);
        v_blk = take(2*T*V);
        partial = take(4*T*Q*splits);
        lse = take(4*T*c.Q*splits);
        attn = take(2*T*Q);
        proj = take(2*T*H);
        gate_up = take(4*T*I);
        act = take(2*T*I);
        taps = take(2*T*c.fc.K);
        // A single large slot handles FC, O and down. All parallel inputs have width H.
        packed.push_back(take(2*T*lamq_align_up(std::max({H, I, Q, c.fc.K}), 128)));
        while (packed.size() < std::max(3u, 2*c.layers))
            packed.push_back(take(2*T*lamq_align_up(H, 128)));
        for (U i = 0; i < c.layers; ++i) kv.push_back(take(4*T*V));
        logits = take(std::max<size_t>(4*g*c.vocab, 1u << 20));
        extra_ids = take(4*max_extra);
        ids_part = take(4*g*parts*c.top_k);
        vals_part = take(4*g*parts*c.top_k);
        ids = take(4*g*c.top_k);
        unary = take(4*g*c.top_k);
        sel = take(2*g*c.rank);
        scores = take(4*g*c.top_k*c.top_k);
        tree = take(16*8*sizeof(float));
        storage = [ctx->device newBufferWithLength:off options:MTLResourceStorageModeShared];
        check(storage != nil, "Failed to allocate DFlash-2 scratch");
        ctx->ensure_resident_static(storage);
        for (B *b : {&x,&norm,&u,&coeff,&qkv,&k,&v,&q_rot,&k_blk,&v_blk,&partial,&lse,
                     &attn,&proj,&gate_up,&act,&taps,&extra_ids,&logits,&ids_part,&vals_part,
                     &ids,&unary,&sel,&scores,&tree}) b->buf = storage;
        for (B &b : packed) b.buf = storage;
        for (B &b : kv) b.buf = storage;
    }
};

// Embedded Apple M6 Metal 4.1 decode specialisations for DFlash-2 (STQ 3-bit, fused
// gconv/norm/SDPA-merge/reduce3 pipelines, and 2-pass exact top-K Cert5p1 Tier-1).
static const char *const kM6Df2MetalSource = R"M6DF2(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline float4 m6_df2_fwht(float4 v, uint lane) {
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    #pragma unroll
    for (uint s = 1; s < 32; s <<= 1) {
        const float4 p = simd_shuffle_xor(v, ushort(s));
        v = (lane & s) ? p - v : v + p;
    }
    return v * 0.08838834764831845f;
}

inline void m6_df2_rotate_pack(float4 x, const device void* suh, bool suh_f32, device void* out,
                               bool gemv, uint row, uint i, uint lane) {
    const float4 sc = suh_f32 ? ((const device float4*)suh)[i]
                              : float4(((const device half4*)suh)[i]);
    const float4 v = m6_df2_fwht(x * sc, lane);
    if (gemv) {
        ((device float4*)out)[i] = v;
    } else {
        const uint base = (i >> 2u) * 128u + (row & 4u) * 16u + (i & 1u) * 32u
                        + (row & 3u) * 8u + (row >> 3u) * 2u + ((i >> 1u) & 1u);
        ((device half2*)out)[base] = half2(v.xy);
        ((device half2*)out)[base + 4u] = half2(v.zw);
    }
}

inline half2 m6_df2_pair1_48(uint w) {
    const uint p = (w & 0xFFFFu) * 0xF75D60FFu;
    const half2 a = as_type<half2>(p & 0x8E6E8F9Au);
    const half2 b = as_type<half2>(rotate(p, 19u) & 0x8E258FFEu);
    return half2(a.x + a.y, b.x + b.y);
}

struct M6Df2Win48 {
    static constexpr constant uint W = 24;
    uint last, prev, sh;
    M6Df2Win48(uint l) {
        const uint end = (l + 1u) * W;
        last = (end - 1u) >> 5u;
        prev = last ? last - 1u : W - 1u;
        sh = (-end) & 31u;
    }
    inline void read(const device uint* w, thread half2* pairs) const {
        const uint a = w[last];
        const uint b = w[prev];
        const uint lo = (a >> sh) | ((b << 1u) << (31u - sh));
        const uint hi = (lo >> 12u) | ((b >> sh) << 20u);
        pairs[0] = m6_df2_pair1_48(hi >> 6u);
        pairs[1] = m6_df2_pair1_48(hi);
        pairs[2] = m6_df2_pair1_48(lo >> 6u);
        pairs[3] = m6_df2_pair1_48(lo);
    }
};

template<uint BM>
inline void m6_df2_stq48_s4(
    const device void* x, const device uint* trellis, const device void* svh,
    device bfloat4* out, constant uint* cfg, uint tg, uint sg, uint lane,
    threadgroup float4* partial
) {
    constexpr uint S = 4, KT = 2;
    const uint q = sg / S, sp = sg % S;
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    const M6Df2Win48 pos(BM == 1 ? lane : fm * 4 + fn);
    const uint it = cfg[3], count = it / S, start = sp * count;
    const device uint* w = trellis + ((tg * 4 + q) * it + start) * 48u;

    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using right_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto acc = op.template get_destination_cooperative_tensor<left_t, right_t, float>();
    float4 sum = 0.0f;
    if constexpr (BM != 1) {
        #pragma unroll
        for (uint j = 0; j < 16; ++j) acc[j] = 0.0f;
    }
    const device float2* xv = (const device float2*)x + start * 8 + (lane & 3);
    const device half4* xp = (const device half4*)x + start * 64 + lane * 2;
    for (uint i = 0; i < count; i += KT, w += KT * 48u) {
        left_t a;
        right_t b;
        #pragma unroll
        for (uint t = 0; t < 2; ++t) {
            half2 pair[8];
            pos.read(w + t * 48u, pair);
            pos.read(w + t * 48u + 24u, pair + 4);
            if constexpr (BM == 1) {
                const float2 x0 = xv[(i + t) * 8], x1 = xv[(i + t) * 8 + 4];
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    sum[j] += dot(x0, float2(pair[2*j])) + dot(x1, float2(pair[2*j+1]));
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    b[16*t + 2*j] = pair[j].x;
                    b[16*t + 2*j + 1] = pair[j].y;
                }
                #pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const half4 v = p < BM / 8 ? xp[(i + t) * 64 + p] : half4(0);
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) a[t*8 + p*4 + j] = v[j];
                }
            }
        }
        if constexpr (BM != 1) op.run(a, b, acc);
    }
    if constexpr (BM == 1) {
        sum = quad_sum(sum);
        if (!(lane & 3)) {
            threadgroup float* dst = (threadgroup float*)partial + sp * 128 + q * 32 + lane / 4;
            dst[0] = sum.x; dst[8] = sum.y; dst[16] = sum.z; dst[24] = sum.w;
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < BM / 4; ++j) {
            const uint row = fm + (j % (BM / 8)) * 8;
            const uint col = q * 8 + fn + (j / (BM / 8)) * 4;
            const uint e = BM == 8 ? 8 * j : 4 * j;
            partial[(sp * BM + row) * 32 + col] = float4(acc[e], acc[e+1], acc[e+2], acc[e+3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = tg * 32 + lane;
    const float4 scale = cfg[5] & 2u ? ((const device float4*)svh)[col]
                                     : float4(((const device half4*)svh)[col]);
    for (uint r = sg; r < cfg[0]; r += 4 * S) {
        float4 v = partial[r * 32 + lane];
        #pragma unroll
        for (uint s = 1; s < S; ++s) v += partial[(s * BM + r) * 32 + lane];
        out[r * (cfg[2] / 4u) + col] = bfloat4(m6_df2_fwht(v, lane) * (4096.0f * scale));
    }
}

kernel void m6_df2_stq_48_s4_m1(
    const device void* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device void* svh [[buffer(2)]], device bfloat4* y [[buffer(3)]],
    constant uint* cfg [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 partial[4 * 32];
    m6_df2_stq48_s4<1>(x, w, svh, y, cfg, tg, sg, lane, partial);
}

kernel void m6_df2_stq_48_s4_m8(
    const device void* x [[buffer(0)]], const device uint* w [[buffer(1)]],
    const device void* svh [[buffer(2)]], device bfloat4* y [[buffer(3)]],
    constant uint* cfg [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 partial[4 * 8 * 32];
    m6_df2_stq48_s4<8>(x, w, svh, y, cfg, tg, sg, lane, partial);
}

// 3-way grid K-split for M=6656, K=19968 down_proj (52 * 3 = 156 = 13 * 12 M6 cores).
kernel void m6_df2_stq_48_s3_m16(
    const device void* x [[buffer(0)]], const device uint* trellis [[buffer(1)]],
    device float4* partial_out [[buffer(2)]], constant uint* cfg [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint S = 4, BM = 16, KT = 2;
    const uint q = sg / S, sp = sg % S;
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    const M6Df2Win48 pos(fm * 4 + fn);
    const uint it = cfg[3], chunk_it = it / 3u, count = chunk_it / S;
    const uint start = tg.y * chunk_it + sp * count;
    const device uint* w = trellis + ((tg.x * 4 + q) * it + start) * 48u;

    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using right_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto acc = op.template get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (uint j = 0; j < 16; ++j) acc[j] = 0.0f;

    const device half4* xp = (const device half4*)x + start * 64 + lane * 2;
    for (uint i = 0; i < count; i += KT, w += KT * 48u) {
        left_t a;
        right_t b;
        #pragma unroll
        for (uint t = 0; t < 2; ++t) {
            half2 pair[8];
            pos.read(w + t * 48u, pair);
            pos.read(w + t * 48u + 24u, pair + 4);
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                b[16*t + 2*j] = pair[j].x;
                b[16*t + 2*j + 1] = pair[j].y;
            }
            #pragma unroll
            for (uint p = 0; p < 2; ++p) {
                const half4 v = xp[(i + t) * 64 + p];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) a[t*8 + p*4 + j] = v[j];
            }
        }
        op.run(a, b, acc);
    }
    threadgroup float4 partial[S * BM * 32];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j & 1u) * 8u;
        const uint col = q * 8u + fn + (j >> 1u) * 4u;
        partial[(sp * BM + row) * 32u + col] = float4(acc[4*j], acc[4*j+1], acc[4*j+2], acc[4*j+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = tg.x * 32u + lane;
    const uint stride4 = cfg[2] / 4u;
    const uint chunk_off = tg.y * cfg[0] * stride4;
    for (uint r = sg; r < cfg[0]; r += 4 * S) {
        float4 v = partial[r * 32u + lane];
        #pragma unroll
        for (uint s = 1; s < S; ++s) v += partial[(s * BM + r) * 32u + lane];
        partial_out[chunk_off + r * stride4 + col] = v;
    }
}

// Fast 256-thread STQ FWHT + pack (supports optional fused/split SwiGLU and T=1..16).
// Grid: (ceil(K / 1024), T, 1), TG: (256, 1, 1). Requires K % 128 == 0.
kernel void m6_df2_pack_stq(
    const device bfloat4* x [[buffer(0)]],
    const device void* suh [[buffer(1)]],
    device void* out [[buffer(2)]],
    constant uint* cfg [[buffer(3)]], // T, K, M, IT, OP, flags
    uint2 id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint width = cfg[1] >> 2u;
    if (id.x >= width || id.y >= cfg[0]) return;
    const uint flags = cfg[5];
    const bool fused = (flags & 8u) != 0u;
    const bool split = (flags & 16u) != 0u;
    const uint j = id.y * width * (fused ? 2u : 1u) + id.x;
    float4 xv = float4(x[j]);
    if (fused || split) {
        const float4 up = float4(x[j + width * (split ? cfg[0] : 1u)]);
        xv = float4(bfloat4((xv / (1.0f + precise::exp(-xv))) * up));
    }
    m6_df2_rotate_pack(xv, suh, (flags & 1u) != 0u, out, cfg[0] == 1u, id.y, id.x, lane);
}

// Fused RMSNorm + STQ FWHT-pack for layer 0 input (writes both norm and packed[0]).
// Grid: (T, 1, 1), TG: (256, 1, 1). Requires H % 128 == 0.
kernel void m6_df2_rmsnorm_stq_pack1(
    const device bfloat4* x [[buffer(0)]],
    const device bfloat4* w [[buffer(1)]],
    device bfloat4* norm_out [[buffer(2)]],
    const device void* suh [[buffer(3)]],
    device void* packed_out [[buffer(4)]],
    constant uint* cfg [[buffer(5)]], // T, H, eps_bits, flags (bit0=suh_f32, bit1=gemv)
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= cfg[0]) return;
    const uint H = cfg[1], H4 = H >> 2u;
    const float eps = as_type<float>(cfg[2]);
    const bool suh_f32 = (cfg[3] & 1u) != 0u;
    const bool gemv = (cfg[3] & 2u) != 0u;
    const uint off = row * H4;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        const float4 v = float4(x[off + i]);
        ss += dot(v, v);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (!lane) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) tot += red[i];
    const float inv = precise::rsqrt(tot / float(H) + eps);
    for (uint i = tid; i < H4; i += 256u) {
        const bfloat4 v = bfloat4(float4(x[off + i]) * inv * float4(w[i]));
        norm_out[off + i] = v;
        m6_df2_rotate_pack(float4(v), suh, suh_f32, packed_out, gemv, row, i, lane);
    }
}

// Fused 2-tap grouped conv (half_sel=0, no residual) + 2 or 3 STQ FWHT-packs.
// Grid: (ceil(H/1024), T, 1), TG: (256, 1, 1). Requires H % 128 == 0, conv_group % 4 == 0.
template<uint N>
inline void m6_df2_gconv_pack(
    const device bfloat4* x, const device bfloat* coeffs, const device bfloat4* base_k,
    const device void* suh0, const device void* suh1, const device void* suh2,
    device void* out0, device void* out1, device void* out2,
    constant uint* cfg, // T, H, group_size, flags (bits 0..2 = suh_f32, bit 3 = gemv)
    uint2 id, uint lane
) {
    const uint H = cfg[1], H4 = H >> 2u;
    const uint t = id.y, j4 = id.x;
    if (t >= cfg[0] || j4 >= H4) return;
    const uint gs = cfg[2], num_groups = H / gs;
    const uint j = j4 << 2u;
    const uint grp = (gs == 16u) ? (j >> 4u) : (j / gs);
    const ulong c_base = (ulong)t * (4u * num_groups);
    const float d0 = float(coeffs[c_base + grp]);
    float4 acc = (float4(base_k[j4]) + d0) * float4(x[t * H4 + j4]);
    if (t > 0u) {
        const float d1 = float(coeffs[c_base + num_groups + grp]);
        acc = fma(float4(base_k[H4 + j4]) + d1, float4(x[(t - 1u) * H4 + j4]), acc);
    }
    const float4 v = float4(bfloat4(acc));
    const uint fl = cfg[3];
    const bool gemv = (fl & 8u) != 0u;
    m6_df2_rotate_pack(v, suh0, (fl & 1u) != 0u, out0, gemv, t, j4, lane);
    m6_df2_rotate_pack(v, suh1, (fl & 2u) != 0u, out1, gemv, t, j4, lane);
    if constexpr (N == 3)
        m6_df2_rotate_pack(v, suh2, (fl & 4u) != 0u, out2, gemv, t, j4, lane);
}

kernel void m6_df2_gconv_stq_pack2(
    const device bfloat4* x [[buffer(0)]], const device bfloat* coeffs [[buffer(1)]],
    const device bfloat4* base_k [[buffer(2)]],
    const device void* suh0 [[buffer(3)]], const device void* suh1 [[buffer(4)]],
    device void* out0 [[buffer(5)]], device void* out1 [[buffer(6)]],
    constant uint* cfg [[buffer(7)]], uint2 id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    m6_df2_gconv_pack<2>(x, coeffs, base_k, suh0, suh1, nullptr, out0, out1, nullptr, cfg, id, lane);
}

kernel void m6_df2_gconv_stq_pack3(
    const device bfloat4* x [[buffer(0)]], const device bfloat* coeffs [[buffer(1)]],
    const device bfloat4* base_k [[buffer(2)]],
    const device void* suh0 [[buffer(3)]], const device void* suh1 [[buffer(4)]],
    const device void* suh2 [[buffer(5)]],
    device void* out0 [[buffer(6)]], device void* out1 [[buffer(7)]],
    device void* out2 [[buffer(8)]],
    constant uint* cfg [[buffer(9)]], uint2 id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    m6_df2_gconv_pack<3>(x, coeffs, base_k, suh0, suh1, suh2, out0, out1, out2, cfg, id, lane);
}

// Fused SDPA merge + o_proj STQ FWHT-pack (D=128 => 32 lanes = 1 exact FWHT-128 block/head).
// Grid: (T * n_heads, 1, 1), TG: (32, 1, 1).
kernel void m6_df2_sdpa_merge_stq_pack(
    const device float4* o_part [[buffer(0)]],
    const device float* lse_part [[buffer(1)]],
    const device void* o_suh [[buffer(2)]],
    device void* packed_out [[buffer(3)]],
    constant uint* cfg [[buffer(4)]], // T, n_splits, n_heads, flags (bit0=suh_f32, bit1=gemv)
    uint blk_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = cfg[0], n_sp = cfg[1], n_heads = cfg[2];
    const uint t = blk_id / n_heads;
    const uint h = blk_id - t * n_heads;
    if (t >= blk) return;
    float lse[16];
    float mx = -1e38f;
    for (uint s = 0u; s < n_sp; ++s) {
        lse[s] = lse_part[((ulong)s * n_heads + h) * blk + t];
        mx = max(mx, lse[s]);
    }
    float w[16];
    float wsum = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        w[s] = fast::exp2((lse[s] - mx) * M_LOG2E_F);
        wsum += w[s];
    }
    const float inv_w = 1.0f / max(wsum, 1e-30f);
    float4 acc = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const uint row = (s * n_heads + h) * blk + t;
        acc = fma(o_part[row * 32u + lane], w[s] * inv_w, acc);
    }
    const float4 v = float4(bfloat4(acc));
    m6_df2_rotate_pack(v, o_suh, (cfg[3] & 1u) != 0u, packed_out, (cfg[3] & 2u) != 0u,
                       t, h * 32u + lane, lane);
}

// Fused (optional down_proj reduce3+FWHT) + 2-tap output gconv + residual add + RMSNorm
// + optional next conv STQ FWHT-pack. Grid: (T, 1, 1), TG: (256, 1, 1). H % 128 == 0.
kernel void m6_df2_gconv_res_rms_stq_pack1(
    const device void* x_in [[buffer(0)]],
    const device bfloat* coeffs [[buffer(1)]],
    const device bfloat4* base_k [[buffer(2)]],
    device bfloat4* res_io [[buffer(3)]],
    const device bfloat4* norm_w [[buffer(4)]],
    device bfloat4* norm_out [[buffer(5)]],
    const device void* svh [[buffer(6)]],
    const device void* next_suh [[buffer(7)]],
    device void* packed_out [[buffer(8)]],
    constant uint* cfg [[buffer(9)]], // T, H, group_size, eps_bits, flags
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint blk = cfg[0], H = cfg[1], H4 = H >> 2u;
    if (t >= blk) return;
    const uint gs = cfg[2], num_groups = H / gs;
    const float eps = as_type<float>(cfg[3]);
    const uint fl = cfg[4];
    const bool do_pack = (fl & 1u) != 0u;
    const bool do_red3 = (fl & 2u) != 0u;
    const bool svh_f32 = (fl & 4u) != 0u;
    const bool suh_f32 = (fl & 8u) != 0u;
    const bool gemv = (fl & 16u) != 0u;

    const ulong c_base = (ulong)t * (4u * num_groups) + (2u * num_groups);
    const device bfloat4* bk0 = base_k + 2u * H4;
    const device bfloat4* bk1 = base_k + 3u * H4;
    const uint row_off = t * H4;
    const uint prev_off = (t > 0u ? t - 1u : 0u) * H4;
    const uint plane = blk * H4;
    device bfloat4* r4 = res_io + row_off;

    float ss = 0.0f;
    for (uint j4 = tid; j4 < H4; j4 += 256u) {
        const uint j = j4 << 2u;
        const uint grp = (gs == 16u) ? (j >> 4u) : (j / gs);
        float4 x0, x1 = 0.0f;
        if (do_red3) {
            const device float4* p4 = (const device float4*)x_in;
            const float4 sc = svh_f32 ? ((const device float4*)svh)[j4]
                                      : float4(((const device half4*)svh)[j4]);
            const uint i0 = row_off + j4;
            const float4 v0 = p4[i0] + p4[plane + i0] + p4[2u * plane + i0];
            x0 = float4(bfloat4(m6_df2_fwht(v0, lane) * (4096.0f * sc)));
            if (t > 0u) {
                const uint i1 = prev_off + j4;
                const float4 v1 = p4[i1] + p4[plane + i1] + p4[2u * plane + i1];
                x1 = float4(bfloat4(m6_df2_fwht(v1, lane) * (4096.0f * sc)));
            }
        } else {
            const device bfloat4* xb = (const device bfloat4*)x_in;
            x0 = float4(xb[row_off + j4]);
            if (t > 0u) x1 = float4(xb[prev_off + j4]);
        }
        const float d0 = float(coeffs[c_base + grp]);
        float4 acc = (float4(bk0[j4]) + d0) * x0;
        if (t > 0u) {
            const float d1 = float(coeffs[c_base + num_groups + grp]);
            acc = fma(float4(bk1[j4]) + d1, x1, acc);
        }
        acc += float4(r4[j4]);
        const bfloat4 nv = bfloat4(acc);
        r4[j4] = nv;
        const float4 nf = float4(nv);
        ss += dot(nf, nf);
    }

    threadgroup float red[8];
    ss = simd_sum(ss);
    if (!lane) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) tot += red[i];
    const float inv = precise::rsqrt(tot / float(H) + eps);

    device bfloat4* y4 = norm_out + row_off;
    for (uint j4 = tid; j4 < H4; j4 += 256u) {
        const bfloat4 v = bfloat4(float4(r4[j4]) * inv * float4(norm_w[j4]));
        y4[j4] = v;
        if (do_pack) m6_df2_rotate_pack(float4(v), next_suh, suh_f32, packed_out, gemv, t, j4, lane);
    }
}

// ============================================================================
// Apple M6 Affine Cert5p1 Full-Vocabulary Head (Tier-1, half NAX 16x16x32, uint2 loads)
// ============================================================================

inline float m6_df2_read_sb(const device void* ptr, ulong idx, bool sc_f16) {
    return sc_f16 ? float(((const device half*)ptr)[idx])
                  : float(((const device bfloat*)ptr)[idx]);
}

inline uint4 m6_df2_cert_unpack4(uint4 hi, uint last, uint lo, uint g) {
    const uint s = g * 4u, l = lo >> s;
    const uint4 h =
        g == 0u ? uint4(hi[0], hi[0] >> 5, hi[0] >> 10, hi[0] >> 15) :
        g == 1u ? uint4(hi[0] >> 20, hi[0] >> 25, (hi[0] >> 30) | (hi[1] << 2), hi[1] >> 3) :
        g == 2u ? uint4(hi[1] >> 8, hi[1] >> 13, hi[1] >> 18, hi[1] >> 23) :
        g == 3u ? uint4((hi[1] >> 28) | (hi[2] << 4), hi[2] >> 1, hi[2] >> 6, hi[2] >> 11) :
        g == 4u ? uint4(hi[2] >> 16, hi[2] >> 21, hi[2] >> 26, (hi[2] >> 31) | (hi[3] << 1)) :
        g == 5u ? uint4(hi[3] >> 4, hi[3] >> 9, hi[3] >> 14, hi[3] >> 19) :
        g == 6u ? uint4(hi[3] >> 24, (hi[3] >> 29) | (last << 3), last >> 2, last >> 7) :
                  uint4(last >> 12, last >> 17, last >> 22, last >> 27);
    return ((h & 31u) << 1u) | ((uint4(l, l >> 1, l >> 2, l >> 3)) & 1u);
}

inline uint4 m6_df2_cert4_unpack4(uint4 hi, uint lo, uint g) {
    const uint w = hi[g >> 1u];
    const uint sh = (g & 1u) * 16u;
    const uint4 h = uint4(w >> sh, w >> (sh + 4u), w >> (sh + 8u), w >> (sh + 12u)) & 15u;
    const uint l = lo >> (g * 4u);
    return (h << 1u) | (uint4(l, l >> 1u, l >> 2u, l >> 3u) & 1u);
}

// Convert [g, H] BF16 -> row-major FP16 for M6 half NAX Cert4p1/Cert5p1 Tier-1.
// Grid: (ceil(g * (H/4) / 256), 1, 1), TG: (256, 1, 1).
kernel void m6_df2_x_to_f16(
    const device bfloat4* x [[buffer(0)]],
    device half4* x16 [[buffer(1)]],
    constant uint* cfg [[buffer(2)]], // total_vec4
    uint gid [[thread_position_in_grid]]
) {
    if (gid < cfg[0]) x16[gid] = half4(float4(x[gid]));
}

template<uint Bits>
inline void m6_df2_cert_full_s4_body(
    const device half* x, const device uint* hi, const device uint* lo,
    const device void* scales, const device void* biases, device float* y,
    constant uint* cfg, uint tg, uint sp, uint lane, threadgroup float4* tg_acc
) {
    constexpr uint BM = 16, BN = 16, HBLK = 2, R = 2;
    const uint T = cfg[0], V = cfg[1], H = cfg[2];
    const bool sc_f16 = (cfg[3] & 2u) != 0u;
    const uint base = tg * 16u;
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(BM, BN, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using A = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using B = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto acc = op.template get_destination_cooperative_tensor<A, B, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    const uint b32_per_row = H >> 5u;
    const uint n_g = H >> 8u;
    ulong offsets[R];
    #pragma unroll
    for (uint j = 0; j < R; ++j)
        offsets[j] = ulong(min(base + fm + j * 8u, V - 1u)) * b32_per_row;

    const uint g0 = (sp * n_g) / 4u;
    const uint g1 = ((sp + 1u) * n_g) / 4u;
    #pragma unroll 1
    for (uint g = g0; g < g1; ++g) {
        uint2 words[R][Bits];
        uint low[R][2];
        float scale[R], bias[R];
        #pragma unroll
        for (uint j = 0; j < R; ++j) {
            const ulong i = offsets[j] + ulong(g * 4u + fn) * HBLK;
            const device uint2* p = (const device uint2*)(hi + i * Bits);
            #pragma unroll
            for (uint k = 0; k < Bits; ++k) words[j][k] = p[k];
            low[j][0] = lo[i];
            low[j][1] = lo[i + 1u];
            scale[j] = m6_df2_read_sb(scales, i >> 1u, sc_f16);
            bias[j] = m6_df2_read_sb(biases, i >> 1u, sc_f16);
        }
        #pragma unroll
        for (uint tile = 0; tile < HBLK; ++tile) {
            #pragma unroll
            for (uint sub = 0; sub < 4; ++sub) {
                A a;
                B w;
                #pragma unroll
                for (uint i = 0; i < BM; i += 4) {
                    const uint t = min(fm + ((i & 4) ? 8u : 0u), T - 1u);
                    const uint off = fn * 64u + tile * 32u + sub * 8u + (i / 8u) * 4u;
                    const half4 v = *((const device half4*)(x + ulong(t) * H + g * 256u + off));
                    #pragma unroll
                    for (uint k = 0; k < 4; ++k) a[i + k] = v[k];
                }
                #pragma unroll
                for (uint j = 0; j < R; ++j) {
                    const uint off = Bits * tile;
                    uint4 high4;
                    #pragma unroll
                    for (uint k = 0; k < 4; ++k) high4[k] = words[j][(off + k) / 2u][(off + k) % 2u];
                    const uint last = Bits == 5u ? words[j][(off + 4u) / 2u][off % 2u] : 0u;
                    #pragma unroll
                    for (uint h = 0; h < 2; ++h) {
                        const uint4 q = Bits == 5u
                            ? m6_df2_cert_unpack4(high4, last, low[j][tile], sub * 2u + h)
                            : m6_df2_cert4_unpack4(high4, low[j][tile], sub * 2u + h);
                        const half4 v = half4(fma(float4(q), scale[j], bias[j]));
                        #pragma unroll
                        for (uint k = 0; k < 4; ++k) w[(h * R + j) * 4u + k] = v[k];
                    }
                }
                op.run(a, w, acc);
            }
        }
    }
    if (sp > 0u) {
        tg_acc[(sp - 1u) * 64u + lane * 2u] = float4(acc[0], acc[1], acc[2], acc[3]);
        tg_acc[(sp - 1u) * 64u + lane * 2u + 1u] = float4(acc[4], acc[5], acc[6], acc[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sp != 0u) return;
    #pragma unroll
    for (uint s = 0u; s < 3u; ++s) {
        const float4 a0 = tg_acc[s * 64u + lane * 2u];
        const float4 a1 = tg_acc[s * 64u + lane * 2u + 1u];
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            acc[k] += a0[k];
            acc[4 + k] += a1[k];
        }
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        auto idx = acc.get_multidimensional_index(i);
        const uint col = base + uint(idx[0]);
        if (uint(idx[1]) < T && col < V) y[ulong(idx[1]) * V + col] = acc[i];
    }
}

kernel void m6_df2_cert5_full_s4_f32(
    const device half* x [[buffer(0)]], const device uint* hi [[buffer(1)]],
    const device uint* lo [[buffer(2)]], const device void* scales [[buffer(3)]],
    const device void* biases [[buffer(4)]], device float* y [[buffer(5)]],
    constant uint* cfg [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
    uint sp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 tg_acc[3 * 64];
    m6_df2_cert_full_s4_body<5u>(x, hi, lo, scales, biases, y, cfg, tg, sp, lane, tg_acc);
}

kernel void m6_df2_cert4_full_s4_f32(
    const device half* x [[buffer(0)]], const device uint* hi [[buffer(1)]],
    const device uint* lo [[buffer(2)]], const device void* scales [[buffer(3)]],
    const device void* biases [[buffer(4)]], device float* y [[buffer(5)]],
    constant uint* cfg [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
    uint sp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 tg_acc[3 * 64];
    m6_df2_cert_full_s4_body<4u>(x, hi, lo, scales, biases, y, cfg, tg, sp, lane, tg_acc);
}
)M6DF2";

// Timestamp the actual command stream, not the CPU interval around queue submission.
struct Timer {
    id<NSObject> heap = nil;
    double frequency = 0, ms = 0;
    void setup(id<MTLDevice> device) {
        if (@available(macOS 26.0, *)) {
            auto desc = [MTL4CounterHeapDescriptor new];
            desc.type = MTL4CounterHeapTypeTimestamp;
            desc.count = 2;
            heap = [device newCounterHeapWithDescriptor:desc error:nullptr];
            frequency = [device queryTimestampFrequency];
        }
    }
    void mark(LamqMtl4Pass &pass, U i) {
        if (@available(macOS 26.0, *)) {
            if (heap && pass.use_mtl4)
                [(id<MTL4ComputeCommandEncoder>)pass.enc4_obj
                    writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                    intoHeap:(id<MTL4CounterHeap>)heap atIndex:i];
        }
    }
    void resolve() {
        ms = 0;
        if (@available(macOS 26.0, *)) {
            if (!heap || frequency <= 0) return;
            NSData *d = [(id<MTL4CounterHeap>)heap resolveCounterRange:NSMakeRange(0, 2)];
            if (d.length != 2*sizeof(MTL4TimestampHeapEntry)) return;
            auto t = static_cast<const MTL4TimestampHeapEntry *>(d.bytes);
            if (t[0].timestamp && t[1].timestamp > t[0].timestamp)
                ms = 1000.0 * (t[1].timestamp - t[0].timestamp) / frequency;
        }
    }
};

struct Invocation {
    LamqMtl4Pass pass;
    std::vector<B> kr, vr;
    B aux{}, anchor{}, embed{}, out{};
    // Optional and disabled buffers still need a valid Metal address.
    B dummy{};
    void run(PSO p, Grid groups, U threads, std::initializer_list<B> inputs,
             std::initializer_list<U> params, bool fence = true) {
        check(p != nil, "Missing DFlash-2 pipeline");
        pass.set_pso(p);
        U i = 0;
        for (const auto &b : inputs) pass.set_buf(i++, b.buf ? b : dummy);
        pass.set_bytes(i, params.begin(), params.size() * sizeof(U));
        pass.dispatch_tgs(groups, grid(threads));
        if (fence) pass.barrier();
    }
    void run(const char *name, Grid groups, U threads, std::initializer_list<B> inputs,
             std::initializer_list<U> params, bool fence = true) {
        run(pass.ctx->pso(name), groups, threads, inputs, params, fence);
    }
};

const char *format(U kind) {
    switch (kind) {
        case 4: return "q4_g64";
        case 6: return "q6_g64";
        case 8: return "q8_g64";
        case BF: return "bf16";
        case ZP: return "zp16";
        case 32: return "2bit";
        case 40: return "2p5bit";
        case 48: return "3bit";
        case 56: return "3p5bit";
        case 64: return "4bit";
        case CERT4: return "cert4p1";
        case CERT5: return "cert5p1";
        default: throw std::invalid_argument("Unsupported DFlash-2 linear kind");
    }
}

enum class Mode { Append, Forward, Propose, Sync };
} // namespace

struct GlimmerDF2Engine {
    LamqMetalContext *ctx;
    GlimmerDF2Model c;
    U eps, log_theta;
    bool m6_df2 = false;
    B hidden_norm, norm, mask, ids;
    Linear fc, selector, pred, succ, head, shortlist_head;
    std::vector<Projection> append_ops;
    std::vector<Layer> layers;
    Arena s;
    Timer timer;
    std::vector<id<MTLBuffer>> owned;

    ~GlimmerDF2Engine() {
        if (!ctx) return;
        for (auto buf : owned) {
            ctx->remove_resident_file(buf);
            ctx->remove_resident_static(buf);
        }
        ctx->remove_resident_static(s.storage);
        ctx->flush_file_residency();
        ctx->flush_static_residency();
    }

    B bind(GlimmerDF2Tensor t, size_t min_bytes) {
        check(t.data.ptr && t.data.nbytes >= min_bytes, "Truncated DFlash-2 weight");
        const size_t n = ctx->mapped_static.size();
        auto ref = ctx->wrap(t.data, false, t.is_file_backed != 0);
        check(ref.buf != nil, "Cannot wrap DFlash-2 weight");
        if (ctx->mapped_static.size() != n) {
            // The common context can outlive the runner. Keep target-owned ranges
            // in its map but never leave a borrowed drafter address there.
            owned.push_back(ref.buf);
            ctx->mapped_static_cache.erase(ctx->mapped_static.back().base);
            ctx->mapped_static.pop_back();
        }
        return ref;
    }

    Linear bind(const GlimmerDF2Linear &d, U m, U k, bool lm = false, bool table = false) {
        check(m && k && d.M == m && d.K == k, "Bad DFlash-2 linear dimensions");
        Linear l{d.kind, m, k, d.flags};
        std::string fmt = format(d.kind);
        const size_t n = (size_t)m * k;
        if (l.cert_reg()) {
            check(lm && (d.flags & 1) && m % 64 == 0 && k % 64 == 0, "Invalid Cert tiles");
            l.w[0] = bind(d.w[0], n * (d.kind == CERT4 ? 11 : 13) / 16);
            return l;
        }
        if (l.tiled()) check(m % 32 == 0 && k % 256 == 0, "Invalid DFlash-2 NAX tile dimensions");
        if (l.stq()) {
            check(!lm && !table, "Unsupported PAIR1 head");
            const size_t kp = lamq_align_up(k, 128), mp = lamq_align_up(m, 128);
            l.w[0] = bind(d.w[0], kp * mp * d.kind / 128);
            l.w[1] = bind(d.w[1], kp * (d.flags & 1u ? 4 : 2));
            l.w[2] = bind(d.w[2], mp * (d.flags & 2u ? 4 : 2));
            l.short_batch = ctx->pso(("lamq_stq_gemv_" + fmt + "_bf16").c_str());
            l.tile16 = l.stq_s4() ? ctx->pso("lamq_df2_stq_nax_3bit_bf16")
                                  : ctx->pso(("lamq_stq_nax_" + fmt + "_bf16").c_str());
            check(l.tile16 && l.short_batch, "Missing PAIR1 pipeline");
            return l;
        }
        if (d.kind == BF) {
            l.w[0] = bind(d.w[0], 2*n);
        } else {
            check(k % 64 == 0, "DFlash-2 packed widths require whole groups");
            if (l.cert()) {
                check(lm, "Cert bitplanes require an LM head");
                l.w[0] = bind(d.w[0], n * (d.kind - 100) / 8);
                l.w[1] = bind(d.w[1], n / 8);
                if (d.flags & 1) {
                    l.w[2] = bind(d.w[2], n / 32);
                    l.w[3] = bind(d.w[3], n / 32);
                } else {
                    l.w[2] = bind(d.w[2], 2*m);
                    l.w[4] = bind(d.w[4], d.kind == CERT5 ? 128 : 64);
                    if (d.flags & 8) l.w[5] = bind(d.w[5], 4*k);
                    if (d.flags & 16) check(k % 128 == 0, "Cert FWHT needs whole 128-element blocks");
                }
            } else {
                l.w[0] = bind(d.w[0], n * (d.kind == ZP ? 4 : d.kind) / 8);
                l.w[1] = bind(d.w[1], n / 32);
                l.w[2] = bind(d.w[2], d.kind == ZP ? 1024 : n / 32);
            }
        }
        if (table) {
            check(d.kind == BF || d.kind == 4 || d.kind == 8, "Invalid codebook precision");
            return l;
        }
        std::string prefix = lm ? "lamq_df2_shortlist_nax" : "lamq_df2_nax";
        std::string suffix = "_" + fmt + (lm ? "_f32" : "_bf16");
        l.tile8 = ctx->pso((prefix + "8" + suffix).c_str());
        l.tile16 = ctx->pso((prefix + "16" + suffix).c_str());
        l.short_batch = ctx->pso(d.kind == 4 ? "lamq_df2_q4_gemv_bf16" :
                                 d.kind == ZP ? "lamq_df2_zp16_gemv_bf16" :
                                 "lamq_df2_small_gemv_bf16");
        check(l.tile8 && l.tile16 && l.short_batch, "Missing DFlash-2 GEMM pipeline");
        return l;
    }

    void setup(const GlimmerDF2Model &d) {
        c = d;
        c.layer = nullptr;
        const U H = c.H, Q = c.Q * c.D, V = c.KV * c.D, I = c.I;
        check(H && I && c.Q && c.KV && c.Q % c.KV == 0 && c.D && c.D <= 256 && c.D % 32 == 0 &&
              c.layers && d.layer && c.window && c.max_block >= 2 && c.max_block <= 16 &&
              (!c.conv_group || H % c.conv_group == 0) && c.top_k && c.top_k <= 32 &&
              c.top_k <= c.shortlist && c.vocab <= 64 * 4096 && c.shortlist <= c.vocab && d.fc.K && d.fc.K % H == 0,
              "Invalid DFlash-2 dimensions");
        eps = bits(c.eps);
        log_theta = bits(std::log(c.theta));
        const U parts = std::min(64u, div_up(c.vocab, 512));
        hidden_norm = bind(d.hidden_norm, H*2);
        norm = bind(d.norm, H*2);
        mask = bind(d.mask, H*2);
        if (d.ids.data.ptr) ids = bind(d.ids, c.shortlist*4);
        fc = bind(d.fc, H, d.fc.K);
        selector = bind(d.selector, c.rank, H);
        pred = bind(d.pred, c.vocab, c.rank, false, true);
        succ = bind(d.succ, c.vocab, c.rank, false, true);
        check(pred.kind == succ.kind && pred.flags == succ.flags, "Incompatible Markov tables");
        head = bind(d.head, c.vocab, H, true);
        check(!head.tiled(), "Full-vocabulary head must support row gathers");
        if (d.shortlist_head.kind) {
            shortlist_head = bind(d.shortlist_head, c.shortlist, H, true);
            const bool cert_tiles = head.cert() && (head.flags & 1) && !(c.shortlist % 64)
                                    && (shortlist_head.flags & 32);
            check(head.kind == shortlist_head.kind && (head.flags ^ shortlist_head.flags) ==
                  (shortlist_head.tiled() ? 4u : cert_tiles ? 32u : shortlist_head.cert_reg() ? 64u : 0u),
                  "Incompatible shortlist head");
        }
        layers.resize(c.layers);
        for (U i = 0; i < c.layers; ++i) {
            auto &l = layers[i];
            const auto &a = d.layer[i];
            l.input_ln = bind(a.input_ln, 2*H);
            l.post_ln = bind(a.post_ln, 2*H);
            l.q_norm = bind(a.q_norm, 2*c.D);
            l.k_norm = bind(a.k_norm, 2*c.D);
            if (a.qkv.kind) {
                l.qkv = bind(a.qkv, Q+2*V, H);
                l.kv = bind(a.kv, 2*V, H);
            } else {
                l.q = bind(a.q, Q, H);
                l.k = bind(a.k, V, H);
                l.v = bind(a.v, V, H);
            }
            l.o = bind(a.o, H, Q);
            if (a.gate_up.kind) {
                l.gate_up = bind(a.gate_up, 2*I, H);
            } else {
                l.gate = bind(a.gate, I, H);
                l.up = bind(a.up, I, H);
            }
            l.down = bind(a.down, H, I);
            if (c.conv_group) {
                l.att_base = bind(a.att_base, 8*H);
                l.mlp_base = bind(a.mlp_base, 8*H);
                l.att_conv = bind(a.att_conv, 4*H/c.conv_group, H);
                l.mlp_conv = bind(a.mlp_conv, 4*H/c.conv_group, H);
            }
        }
        ctx->flush_file_residency();
        s.create(ctx, c, parts);
        if (ctx->supports_metal4 && [ctx->device.name isEqualToString:@"Apple M6"]) {
            std::string compile_err;
            if (ctx->compile_source("m6_df2", kM6Df2MetalSource, compile_err) == 0 &&
                ctx->pso("m6_df2_cert5_full_s4_f32") != nil) {
                m6_df2 = true;
            }
        }
        if (shortlist_head.cert_reg()) {
            Invocation cb;
            cb.dummy = s.x;
            const auto &w = head.w;
            check(cb.pass.begin(ctx, true), "Cannot start Cert head packing");
            cb.run(head.kind == CERT4 ? "lamq_df2_pack_cert4" : "lamq_df2_pack_cert5",
                   grid(c.shortlist/32, H/64), 32,
                   {w[0], w[1], w[2], w[3], ids, shortlist_head.w[0]},
                   {H/64, ids.buf ? 1u : 0u}, false);
            check(cb.pass.commit_and_wait() == 0, "Cannot pack Cert head");
        }
        for (U i = 0; i < c.layers; ++i) {
            const Layer &l = layers[i];
            B kv = s.kv[i];
            if (l.kv.kind) {
                append_ops.push_back({l.kv, kv});
            } else {
                kv.length /= 2;
                append_ops.push_back({l.k, kv});
                kv.offset += kv.length;
                append_ops.push_back({l.v, kv});
            }
        }
        timer.setup(ctx->device);
    }

    void q4(Invocation &cb, const Linear &l, U t, B packed, B out, U rows,
            U stride = 0, U offset = 0, B remap = {}) {
        const char *name = stride
            ? (l.kind == ZP ? "lamq_df2_zp16_reg_f32" : "lamq_df2_q4_reg_f32")
            : (l.kind == ZP ? "lamq_df2_zp16_reg_bf16" : "lamq_df2_q4_reg_bf16");
        cb.run(name, grid(div_up(rows, 32)), 128, {packed,l.w[0],l.w[1],l.w[2],remap,out},
               {t, rows, l.K, l.flags | (remap.buf ? 2u : 0u), stride ? stride : rows, offset}, false);
    }

    void dispatch_stq(Invocation &cb, const Linear &l, U t, B packed_x, B out) {
        const U m = l.M, k = l.K;
        const U it = div_up(k, 128)*8, op = div_up(m, 128)*4;
        const bool m6_fast = m6_df2 && l.kind == 48 && m % 128 == 0 && k % 128 == 0;
        if (m6_fast && t == 1) {
            cb.run("m6_df2_stq_48_s4_m1", grid(op/4), 512,
                   {packed_x, l.w[0], l.w[2], out}, {t, k, m, it, op, l.flags, 0, 0}, false);
        } else if (m6_fast && t <= 8) {
            cb.run("m6_df2_stq_48_s4_m8", grid(op/4), 512,
                   {packed_x, l.w[0], l.w[2], out}, {t, k, m, it, op, l.flags, 0, 0}, false);
        } else {
            cb.run(t == 1 ? l.short_batch : l.tile16, grid(op/4), t == 1 || l.stq_s4() ? 512 : 256,
                   {packed_x, l.w[0], l.w[2], out}, {t, k, m, it, op, l.flags, 0, 0}, false);
        }
    }

    // All projections in a batch read the same input. STQ requires one FWHT per
    // scale vector, whereas Q4 and ZP16 can share a single swizzled activation.
    void project(Invocation &cb, U t, B x, std::span<const Projection> ops,
                 U gate_flags = 0, bool fence = true, bool already_packed = false) {
        B shared{};
        bool packed = false;
        if (!already_packed) {
            for (U i = 0; i < ops.size(); ++i) {
                const Linear &l = ops[i].linear;
                if (l.stq()) {
                    const U it = div_up(l.K, 128)*8, op = div_up(l.M, 128)*4;
                    if (m6_df2 && l.K % 128 == 0) {
                        cb.run("m6_df2_pack_stq", grid(div_up(l.K, 1024), t), 256,
                               {x, l.w[1], s.packed[i]},
                               {t, l.K, l.M, it, op, l.flags | gate_flags, 0, 0}, false);
                    } else {
                        cb.run(t == 1 ? "lamq_stq_fwht128_pre_bf16_to_f32" : "lamq_stq_pack_nax_in_bf16",
                               grid(it/8, t == 1 ? 1 : 16), 32, {x, l.w[1], s.packed[i]},
                               {t, l.K, l.M, it, op, l.flags | gate_flags, 0, 0}, false);
                    }
                    packed = true;
                } else if (l.reg_q4(t) && !shared.buf) {
                    shared = s.packed[i];
                    cb.run("lamq_df2_pack_q4_x", grid(l.K/64), 128, {x, shared},
                           {t, l.M, l.K, 0}, false);
                    packed = true;
                }
            }
            if (packed) cb.pass.barrier();
        }
        for (U i = 0; i < ops.size(); ++i) {
            const auto &[l, out] = ops[i];
            const U m = l.M, k = l.K, fmt = l.kind;
            if (l.stq()) {
                dispatch_stq(cb, l, t, s.packed[i], out);
            } else if (l.reg_q4(t)) {
                q4(cb, l, t, shared, out, m);
            } else if (t <= 2 || k % 64) {
                const U rows = fmt == 4 || fmt == ZP ? 8 : 4;
                cb.run(l.short_batch, grid(div_up(m, rows), div_up(t, 4)), 128,
                       {x, l.w[0], l.w[1], l.w[2], out}, {t, m, k, l.flags | (fmt << 8)}, false);
            } else {
                PSO p = t <= 8 ? l.tile8 : l.tile16;
                if (fmt == BF)
                    cb.run(p, grid(div_up(m, 64)), 128, {x, l.w[0], out}, {t, m, k, 0}, false);
                else
                    cb.run(p, grid(div_up(m, 64)), 128, {x, l.w[0], l.w[1], l.w[2], out},
                           {t, m, k, l.flags}, false);
            }
        }
        if (fence) cb.pass.barrier();
    }

    void linear(Invocation &cb, const Linear &l, U t, B x, B out, U gate_flags = 0,
                bool fence = true, bool already_packed = false) {
        const Projection op{l, out};
        project(cb, t, x, {&op, 1}, gate_flags, fence, already_packed);
    }

    void rms(Invocation &cb, U t, B x, B w, B y) {
        cb.run("lamq_df2_rmsnorm_bf16", grid(t), 256, {x,w,y}, {t,c.H,eps,0});
    }

    void append(Invocation &cb, const GlimmerDF2Args &a) {
        const U t = a.n_keep;
        if (a.tap_mtl_buf && a.tap_rows[t-1]) {
            auto &pass = cb.pass;
            pass.set_pso(ctx->pso("lamq_df2_gather_taps_bf16"));
            pass.set_buf(0, cb.aux);
            pass.set_buf(1, s.taps);
            pass.set_bytes(2, a.tap_rows, sizeof(a.tap_rows));
            pass.set_bytes(3, &fc.K, sizeof(U));
            pass.dispatch_tgs(grid(div_up(fc.K, 256), t), grid(256));
            pass.barrier();
            cb.aux = s.taps;
        }
        linear(cb, fc, t, cb.aux, s.proj);
        rms(cb, t, s.proj, hidden_norm, s.norm);
        std::initializer_list<U> cfg{t, a.seen, a.seen + a.rope_delta, a.cap, a.ring_cap,
                                     c.KV, c.D, eps, log_theta, 3, 0, 0};
        project(cb, t, s.norm, append_ops);
        U next = 0;
        for (U i = 0; i < c.layers; ++i) {
            const auto &l = layers[i];
            B k = append_ops[next++].dst;
            if (l.kv.kind) {
                cb.run("lamq_df2_store_kv_ring_bf16", grid(t*c.KV), c.D,
                       {k, l.k_norm, cb.kr[i], cb.vr[i]}, cfg, false);
            } else {
                B v = append_ops[next++].dst;
                cb.run("lamq_df2_store_kv_split_ring_bf16", grid(t*c.KV), c.D,
                       {k, v, l.k_norm, cb.kr[i], cb.vr[i]}, cfg, false);
            }
        }
        cb.pass.barrier();
    }

    void conv(Invocation &cb, U t, B input, B base, B output, U residual) {
        bool vec = !(c.conv_group % 4);
        cb.run(vec ? "lamq_df2_gconv_2tap_v4_bf16" : "lamq_df2_gconv_2tap_bf16",
               grid(div_up(t*c.H, vec ? 1024 : 256)), 256,
               {input, s.coeff, base, s.x, output}, {t, c.H, c.conv_group, residual, residual, 0, 0, 0});
    }

    void post(Invocation &cb, U t, B base) {
        if (c.conv_group) conv(cb, t, s.proj, base, s.x, 1);
        else cb.run("lamq_df2_res_add_bf16", grid(div_up(t*c.H, 256)), 256,
                    {s.x, s.proj, s.x}, {t*c.H,0,0,0});
    }

    bool can_m6_conv() const {
        return m6_df2 && c.conv_group && !(c.H % 128) && !(c.conv_group % 4);
    }

    void post_rms(Invocation &cb, U t, B base, B next_ln, B next_out,
                  const Linear *next_conv = nullptr, bool *out_packed = nullptr,
                  const Linear *down_red3 = nullptr) {
        if (out_packed) *out_packed = false;
        const bool can_pack_next = next_conv && next_conv->stq() && next_conv->K == c.H;
        if (can_m6_conv() && (can_pack_next || down_red3)) {
            const U fl = (can_pack_next ? 1u : 0u) | (down_red3 ? 2u : 0u) |
                         (down_red3 && (down_red3->flags & 2u) ? 4u : 0u) |
                         (can_pack_next && (next_conv->flags & 1u) ? 8u : 0u) |
                         (t == 1u ? 16u : 0u);
            cb.run("m6_df2_gconv_res_rms_stq_pack1", grid(t), 256,
                   {down_red3 ? s.logits : s.proj, s.coeff, base, s.x, next_ln, next_out,
                    down_red3 ? down_red3->w[2] : B{},
                    can_pack_next ? next_conv->w[1] : B{},
                    can_pack_next ? s.packed[0] : B{}},
                   {t, c.H, c.conv_group, eps, fl, 0, 0, 0});
            if (out_packed) *out_packed = can_pack_next;
        } else if (c.conv_group && !(c.H % 4) && !(c.conv_group % 4)) {
            cb.run("lamq_df2_gconv_res_rms_bf16", grid(t), 256,
                   {s.proj, s.coeff, base, s.x, next_ln, next_out},
                   {t, c.H, c.conv_group, 1, 1, eps, 0, 0});
        } else {
            post(cb, t, base);
            rms(cb, t, s.x, next_ln, next_out);
        }
    }

    bool attention(Invocation &cb, const GlimmerDF2Args &a, U i, U seen, bool conv_packed) {
        const Layer &l = layers[i];
        const U t = a.block;
        std::initializer_list<U> cfg{t, c.Q, c.KV, c.D, seen + a.rope_delta, eps, log_theta, 7};
        Grid prep = grid(t*(c.Q+c.KV));
        if (!l.qkv.kind && can_m6_conv() && l.q.stq() && l.k.stq() && l.v.stq()) {
            linear(cb, l.att_conv, t, s.norm, s.coeff, 0, true, conv_packed);
            const U fl = (l.q.flags & 1u) | ((l.k.flags & 1u) << 1u) |
                         ((l.v.flags & 1u) << 2u) | (t == 1u ? 8u : 0u);
            cb.run("m6_df2_gconv_stq_pack3", grid(div_up(c.H, 1024), t), 256,
                   {s.norm, s.coeff, l.att_base, l.q.w[1], l.k.w[1], l.v.w[1],
                    s.packed[0], s.packed[1], s.packed[2]},
                   {t, c.H, c.conv_group, fl});
            const Projection ops[] = {{l.q, s.qkv}, {l.k, s.k}, {l.v, s.v}};
            project(cb, t, s.u, ops, 0, true, true);
            cb.run("lamq_df2_prep_qkv_split_rope_bf16", prep, c.D,
                   {s.qkv, s.k, s.v, l.q_norm, l.k_norm, s.q_rot, s.k_blk, s.v_blk}, cfg);
        } else {
            B x = s.norm;
            if (c.conv_group) {
                linear(cb, l.att_conv, t, s.norm, s.coeff, 0, true, conv_packed);
                conv(cb, t, s.norm, l.att_base, s.u, 0);
                x = s.u;
            }
            if (l.qkv.kind) {
                linear(cb, l.qkv, t, x, s.qkv);
                cb.run("lamq_df2_prep_qkv_rope_bf16", prep, c.D,
                       {s.qkv, l.q_norm, l.k_norm, s.q_rot, s.k_blk, s.v_blk}, cfg);
            } else {
                const Projection ops[] = {{l.q, s.qkv}, {l.k, s.k}, {l.v, s.v}};
                project(cb, t, x, ops);
                cb.run("lamq_df2_prep_qkv_split_rope_bf16", prep, c.D,
                       {s.qkv, s.k, s.v, l.q_norm, l.k_norm, s.q_rot, s.k_blk, s.v_blk}, cfg);
            }
        }
        const U gqa = c.Q / c.KV;
        const bool nax = c.D == 128 && t*gqa >= 16;
        const U context = std::min(seen, nax ? c.window : a.ring_cap);
        const U n = std::min(nax ? 8u : splits, div_up(context + t, 128));
        const Grid groups = nax ? grid(div_up(t*gqa, 64), c.KV, n) : grid(div_up(gqa, 8), t*c.KV, n);
        cb.run(nax ? "lamq_df2_sw_sdpa_nax_bf16" : "lamq_df2_sw_sdpa_splitk_bf16",
               groups, nax ? 128 : 256, {s.q_rot, cb.kr[i], cb.vr[i], s.k_blk, s.v_blk, s.partial, s.lse},
               {t, seen, a.cap, a.ring_cap, c.window, c.causal, n, c.Q, c.KV, c.D,
                bits(1.0f / std::sqrt((float)c.D)), 0});
        if (m6_df2 && c.D == 128 && l.o.stq() && l.o.K == c.Q * c.D) {
            cb.run("m6_df2_sdpa_merge_stq_pack", grid(t*c.Q), 32,
                   {s.partial, s.lse, l.o.w[1], s.packed[0]},
                   {t, n, c.Q, (l.o.flags & 1u) | (t == 1u ? 2u : 0u)});
            linear(cb, l.o, t, s.attn, s.proj, 0, true, true);
        } else {
            cb.run("lamq_df2_sw_sdpa_merge_bf16", grid(t*c.Q), c.D/4,
                   {s.partial, s.lse, s.attn}, {t, n, c.Q, c.D});
            linear(cb, l.o, t, s.attn, s.proj);
        }
        bool mlp_conv_packed = false;
        post_rms(cb, t, l.att_base, l.post_ln, s.norm, c.conv_group ? &l.mlp_conv : nullptr,
                 &mlp_conv_packed);
        return mlp_conv_packed;
    }

    bool mlp(Invocation &cb, U i, U t, bool conv_packed) {
        const Layer &l = layers[i];
        const bool vec = c.I % 4 == 0;
        const Grid groups = grid(div_up(t*c.I, vec ? 1024 : 256));
        const size_t bytes = 2ull*t*c.I;
        B up{s.storage, s.gate_up.offset + bytes, bytes};
        if (!l.gate_up.kind && can_m6_conv() && l.gate.stq() && l.up.stq()) {
            linear(cb, l.mlp_conv, t, s.norm, s.coeff, 0, true, conv_packed);
            const U fl = (l.gate.flags & 1u) | ((l.up.flags & 1u) << 1u) | (t == 1u ? 8u : 0u);
            cb.run("m6_df2_gconv_stq_pack2", grid(div_up(c.H, 1024), t), 256,
                   {s.norm, s.coeff, l.mlp_base, l.gate.w[1], l.up.w[1],
                    s.packed[0], s.packed[1]},
                   {t, c.H, c.conv_group, fl});
            const Projection ops[] = {{l.gate, s.gate_up}, {l.up, up}};
            project(cb, t, s.u, ops, 0, true, true);
        } else {
            B x = s.norm;
            if (c.conv_group) {
                linear(cb, l.mlp_conv, t, s.norm, s.coeff, 0, true, conv_packed);
                conv(cb, t, s.norm, l.mlp_base, s.u, 0);
                x = s.u;
            }
            if (l.gate_up.kind) {
                linear(cb, l.gate_up, t, x, s.gate_up);
            } else {
                const Projection ops[] = {{l.gate, s.gate_up}, {l.up, up}};
                project(cb, t, x, ops);
            }
        }
        const bool use_down_s3 = can_m6_conv() && l.down.kind == 48 && l.down.M == 6656 &&
                                 c.I == 19968 && t > 8 && t <= 16 &&
                                 s.logits.length >= 3ull * t * c.H * 4ull;
        if (use_down_s3) {
            const U it = div_up(c.I, 128)*8, op = div_up(c.H, 128)*4;
            const U gf = l.gate_up.kind ? 8u : 16u;
            cb.run("m6_df2_pack_stq", grid(div_up(c.I, 1024), t), 256,
                   {s.gate_up, l.down.w[1], s.packed[0]},
                   {t, c.I, c.H, it, op, l.down.flags | gf, 0, 0});
            cb.run("m6_df2_stq_48_s3_m16", grid(op/4, 3), 512,
                   {s.packed[0], l.down.w[0], s.logits},
                   {t, c.I, c.H, it, op, l.down.flags, 0, 0});
        } else if (l.down.stq() && vec) {
            linear(cb, l.down, t, s.gate_up, s.proj, l.gate_up.kind ? 8u : 16u);
        } else {
            if (l.gate_up.kind)
                cb.run(vec ? "lamq_df2_swiglu_v4_bf16" : "lamq_df2_swiglu_bf16",
                       groups, 256, {s.gate_up, s.act}, {t, c.I, 0, 0});
            else
                cb.run(vec ? "lamq_df2_swiglu_split_v4_bf16" : "lamq_df2_swiglu_split_bf16",
                       groups, 256, {s.gate_up, up, s.act}, {t, c.I, 0, 0});
            linear(cb, l.down, t, s.act, s.proj);
        }
        const bool last = i + 1 == c.layers;
        bool next_att_packed = false;
        post_rms(cb, t, l.mlp_base, last ? norm : layers[i + 1].input_ln,
                 last && cb.out.buf ? cb.out : s.norm,
                 (!last && c.conv_group) ? &layers[i + 1].att_conv : nullptr,
                 &next_att_packed, use_down_s3 ? &l.down : nullptr);
        return next_att_packed;
    }

    void forward(Invocation &cb, const GlimmerDF2Args &a) {
        bool att_packed = false;
        if (can_m6_conv() && layers[0].att_conv.stq() && layers[0].att_conv.K == c.H) {
            const U fl = (layers[0].att_conv.flags & 1u) | (a.block == 1u ? 2u : 0u);
            cb.run("m6_df2_rmsnorm_stq_pack1", grid(a.block), 256,
                   {s.x, layers[0].input_ln, s.norm, layers[0].att_conv.w[1], s.packed[0]},
                   {a.block, c.H, eps, fl});
            att_packed = true;
        } else {
            rms(cb, a.block, s.x, layers[0].input_ln, s.norm);
        }
        for (U i = 0; i < c.layers; ++i) {
            const bool mlp_packed = attention(cb, a, i, a.seen + a.n_keep, att_packed);
            att_packed = mlp(cb, i, a.block, mlp_packed);
        }
    }

    void shortlist(Invocation &cb, const Linear &l, B x, U g, U m, U stride, U offset, B remap) {
        const auto &w = l.w;
        const Grid groups = grid(div_up(m, 64));
        PSO p = g <= 8 ? l.tile8 : l.tile16;
        const U flags = l.flags | (l.cert() && (l.flags & 24u) ? 4u : 0u);
        // Rank raw logits. Only the final top-K merge applies the multiplier and softcap.
        std::initializer_list<U> cfg{g, m, c.H, remap.buf ? 1u : 0u, bits(1.f), 0,
                                     l.kind, flags, stride, offset};
        if (l.cert_reg()) {
            cb.run(l.kind == CERT4 ? "lamq_df2_cert4_reg_f32" : "lamq_df2_cert5_reg_f32",
                   grid(div_up(m, 128)), 128, {x,w[0],s.logits}, cfg, false);
        } else if ((l.cert5_affine() || l.cert4_affine()) && c.H % 64 == 0) {
            cb.run(l.cert4_affine() ? "lamq_df2_cert4_full_reg_f32" : "lamq_df2_cert5_full_reg_f32",
                   grid(div_up(m, 128)), 128,
                   {x,w[0],w[1],w[2],w[3],remap,s.logits}, cfg, false);
        } else if ((l.kind == 4 || l.kind == ZP) && c.H % 256 == 0) {
            q4(cb, l, g, x, s.logits, m, stride, offset, remap);
        } else if (l.kind == BF) {
            if (c.H % 64)
                cb.run("lamq_df2_shortlist_score_bf16", grid(div_up(m, 8), div_up(g, 4)), 128,
                       {x,w[0],remap,s.logits}, cfg, false);
            else
                cb.run(p, groups, 128, {x,w[0],remap,s.logits}, cfg, false);
        } else if (l.cert()) {
            cb.run(p, groups, 128, {x,w[0],w[1],w[2],w[3],w[4],remap,s.logits}, cfg, false);
        } else {
            cb.run(p, groups, 128, {x,w[0],w[1],w[2],remap,s.logits}, cfg, false);
        }
    }

    void propose(Invocation &cb, const GlimmerDF2Args &a) {
        const U g = a.block - 1, k = c.top_k;
        const bool full = a.vocab_tier == 1;
        const U base = full ? c.vocab : c.shortlist;
        const U count = base + (full ? 0 : a.extra_count);
        const U parts = std::min(64u, div_up(count, 512));
        const bool compact = !full && shortlist_head.kind;
        const bool reg = compact && shortlist_head.cert_reg();
        const bool cert_full_reg = (head.cert5_affine() || head.cert4_affine()) && c.H % 64 == 0;
        const bool m6_tier1 = full && m6_df2 && (head.cert5_affine() || head.cert4_affine()) && c.H % 256 == 0 && g <= 16;
        B x{s.storage, s.norm.offset + 2*c.H, 2*g*c.H}, input = x;
        bool selector_ran = false;
        if (m6_tier1) {
            linear(cb, selector, g, x, s.sel, 0, false);
            selector_ran = true;
            const U vec4s = g * (c.H >> 2u);
            cb.run("m6_df2_x_to_f16", grid(div_up(vec4s, 256)), 256, {x, s.u}, {vec4s, 0, 0, 0});
        } else if (head.cert() && (head.flags & 24u)) {
            input = s.u;
            cb.run("lamq_df2_cert_input_f16", grid(div_up(c.H, 128), g), 32,
                   {x,head.w[5],input}, {g,base,c.H,head.flags >> 3});
        } else if (reg || cert_full_reg || ((head.kind == 4 || head.kind == ZP) && c.H % 256 == 0)) {
            if (selector.reg_q4(g)) {
                input = s.packed[0]; // Selector packs this same activation below.
            } else {
                // Run BF16/STQ selector concurrently with Q4/Cert input packing.
                linear(cb, selector, g, x, s.sel, 0, false);
                selector_ran = true;
                input = s.packed[1];
                cb.run("lamq_df2_pack_q4_x", grid(c.H/64), 128, {x,input}, {g,base,c.H,0});
            }
        }
        if (m6_tier1) {
            const auto &w = head.w;
            const char *pso_name = head.cert4_affine() ? "m6_df2_cert4_full_s4_f32" : "m6_df2_cert5_full_s4_f32";
            cb.run(pso_name, grid(div_up(c.vocab, 16)), 128,
                   {s.u, w[0], w[1], w[2], w[3], s.logits}, {g, c.vocab, c.H, head.flags});
        } else {
            if (!selector_ran) linear(cb, selector, g, x, s.sel, 0, false);
            const Linear &primary = compact ? shortlist_head : head;
            const bool primary_uses_packed = reg || ((primary.cert5_affine() || primary.cert4_affine()) && c.H % 64 == 0)
                || ((primary.kind == 4 || primary.kind == ZP) && c.H % 256 == 0)
                || (head.cert() && (head.flags & 24u));
            shortlist(cb, primary, primary_uses_packed ? input : x, g, base, count, 0,
                      full || compact ? B{} : ids);
            if (count > base) {
                const bool tail_uses_packed = cert_full_reg || ((head.kind == 4 || head.kind == ZP) && c.H % 256 == 0)
                    || (head.cert() && (head.flags & 24u));
                shortlist(cb, head, tail_uses_packed ? input : x, g, a.extra_count, count, base, s.extra_ids);
            }
            cb.pass.barrier();
        }
        std::initializer_list<U> cfg{g, count, parts, k, !full && ids.buf ? 1u : 0u,
                                     bits(c.out_mult), bits(c.softcap), base};
        cb.run("lamq_df2_topk_part_f32", grid(parts,g), 256, {s.logits, s.ids_part, s.vals_part}, cfg);
        cb.run("lamq_df2_topk_merge_f32", grid(g), 256,
               {s.ids_part, s.vals_part, ids, s.ids, s.unary, s.extra_ids}, cfg);
        cb.run("lamq_df2_lattice_scores_f32", grid(g,k), 256,
               {s.sel, s.ids, s.unary, pred.w[0], pred.w[1], pred.w[2],
                succ.w[0], succ.w[1], succ.w[2], s.scores},
               {g, a.anchor_id, pred.kind, c.rank, k, pred.flags, 0, 0}, a.tree_cfg != nullptr);
    }

    void select_tree(LamqMtl4Pass &pass, const U *config) {
        PSO p = ctx->pso("lamq_df2_select_tree");
        check(p != nil, "Missing greedy DFlash-2 tree pipeline");
        pass.set_pso(p);
        pass.set_buf(0, s.ids);
        pass.set_buf(1, s.scores);
        pass.set_buf(2, s.tree);
        pass.set_bytes(3, config, 128*sizeof(U));
        pass.dispatch_tgs(grid(1), grid(256));
    }

    B input(void *buffer, size_t offset, size_t bytes) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
        check(b && b.device == ctx->device && offset <= b.length && bytes <= b.length - offset,
              "Invalid target Metal buffer");
        return B{b, offset, bytes};
    }

    int rollback(Invocation &cb, const GlimmerDF2Args &a) {
        auto &pass = cb.pass;
        auto restore = [&]() {
            // The target ends its SWA restore dispatches with a barrier.
            return a.encode_rollback_fn(a.target_eng, &pass, a.target_cache_desc,
                                        a.n_keep, a.target_start_pos);
        };
        if (!a.compact_target_kv) return restore();

        const auto &cache = *static_cast<const GlimmerCacheDesc *>(a.target_cache_desc);
        const U n = a.target_num_layers, h = a.target_n_kv_heads, d = a.target_head_dim;
        const U bits = cache.global_bits, last = a.tap_rows[a.n_keep - 1];
        const U swa = std::popcount(a.target_swa_mask);
        if (!n || n > 64 || (n < 64 && (a.target_swa_mask >> n)) ||
            !h || !d || d > 256 || d % 32 || (bits && bits != 4 && bits != 8) ||
            !a.tap_mtl_buf || last < a.n_keep || last >= 16 ||
            (swa && (cache.swa_window <= last || 4ull*swa*h*d*a.n_keep > s.logits.length)) ||
            (swa < n && cache.global_cap <= uint64_t(a.target_start_pos) + last)) return -2;

        // Match LamqDf2TargetKV. Each dispatch covers every layer of its kind.
        struct TargetKV {
            U start, keep, heads, dim, window, cap, bits, n_swa, rows[16];
            struct { uint64_t k, v, ks, kb, vs, vb; } layers[64];
        } kv{a.target_start_pos, a.n_keep, h, d, cache.swa_window, cache.global_cap, bits, swa};
        std::memcpy(kv.rows, a.tap_rows, sizeof(kv.rows));
        auto address = [&](const LamqPtrView *table, U i, size_t bytes) {
            check(table && table[i].ptr && table[i].nbytes >= bytes, "Invalid target cache");
            auto b = ctx->wrap(table[i], true);
            check(b.buf != nil, "Cannot bind target cache");
            return b.buf.gpuAddress + b.offset;
        };
        const U width = bits ? d*bits/16 : d;
        for (U i = 0, si = 0, gi = swa; i < n; ++i) {
            const bool sliding = (a.target_swa_mask >> i) & 1;
            auto &v = kv.layers[sliding ? si++ : gi++];
            const size_t bytes = sliding ? 2ull*h*d*kv.window : 2ull*h*width*kv.cap;
            v.k = address(cache.k_cache, i, bytes);
            v.v = address(cache.v_cache, i, bytes);
            if (!sliding && bits) {
                const size_t meta = 2ull*h*(d/32)*kv.cap;
                v.ks = address(cache.k_scale, i, meta);
                v.kb = address(cache.k_bias, i, meta);
                v.vs = address(cache.v_scale, i, meta);
                v.vb = address(cache.v_bias, i, meta);
            }
        }
        auto dispatch = [&](const char *name, Grid groups, U threads, bool ring) {
            PSO p = ctx->pso(name);
            check(p != nil, "Missing target compaction pipeline");
            pass.set_pso(p);
            pass.set_bytes(0, &kv, sizeof(kv));
            // The logit arena stays idle until after the entire draft forward pass.
            if (ring) pass.set_buf(1, s.logits);
            pass.dispatch_tgs(groups, grid(threads));
        };
        const Grid rings = grid(a.n_keep, h, swa);
        if (swa) {
            dispatch("lamq_df2_compact_swa_gather_bf16", rings, d, true);
            pass.barrier();
        }
        if (int rc = restore()) return rc;
        if (swa) dispatch("lamq_df2_compact_swa_scatter_bf16", rings, d, true);
        if (swa < n) dispatch("lamq_df2_compact_global_kv", grid(1, h, n-swa), width, false);
        pass.barrier();
        return 0;
    }

    int execute(const GlimmerDF2Args &a, Mode mode) {
        std::lock_guard<std::mutex> lock(ctx->mu);
        const bool sync = mode == Mode::Sync || mode == Mode::Append;
        const bool draft = mode != Mode::Append;
        const bool score = mode == Mode::Propose || mode == Mode::Sync;
        if (a.tree_cfg) {
            const auto *cfg = a.tree_cfg;
            if (!score || !a.tree_out || cfg[0] != a.block - 1 || cfg[1] != c.top_k || c.top_k > 16 ||
                cfg[2] > 15 || !cfg[3] || cfg[3] > cfg[2] || cfg[4] > 15 || cfg[5] > 16) return -2;
        }
        if (!a.k || !a.v || a.cap > a.ring_cap || a.ring_cap < c.window ||
            a.cap < std::min(a.ring_cap, a.seen + a.n_keep) ||
            (draft && (!a.block || a.block > c.max_block || a.anchor_id >= c.vocab)) ||
            (score && (a.block < 2 || !a.cand_ids_out || !a.scores_out)) ||
            (sync ? (!a.n_keep || a.n_keep > 16) : (a.n_keep != 0)) ||
            (a.compact_target_kv && !a.encode_rollback_fn) ||
            (a.encode_rollback_fn && (!sync || !a.target_eng || !a.target_cache_desc))) return -2;

        if (score) {
            if (a.vocab_tier > 1 || a.extra_count > max_extra) return -2;
            if (a.vocab_tier == 0 && a.extra_count) {
                if (!a.extra_ids || a.extra_count > c.vocab - c.shortlist) return -2;
                for (U i = 0; i < a.extra_count; ++i)
                    if (U(a.extra_ids[i]) >= c.vocab) return -2;
                auto *ptr = static_cast<uint8_t *>(s.storage.contents);
                std::memcpy(ptr + s.extra_ids.offset, a.extra_ids, a.extra_count * sizeof(int32_t));
            }
        }
        Invocation cb;
        cb.dummy = s.x;
        std::vector<id<MTLBuffer>> borrowed;
        auto wrap = [&](LamqPtrView v, size_t bytes, bool ring = false) -> B {
            check(v.ptr && v.nbytes >= bytes, "Invalid input buffer");
            auto ref = ring ? ctx->wrap(v, true) : ctx->wrap_fresh(v, true);
            check(ref.buf != nil, "Cannot bind input buffer");
            if (!ring) borrowed.push_back(ref.buf);
            return ref;
        };
        auto run = [&]() -> int {
            const size_t kv_bytes = (size_t)c.KV * a.cap * c.D * 2;
            for (U i = 0; i < c.layers; i++) {
                cb.kr.push_back(wrap(a.k[i], kv_bytes, true));
                cb.vr.push_back(wrap(a.v[i], kv_bytes, true));
            }
            if (sync) {
                U rows = a.n_keep;
                if (a.tap_mtl_buf && a.tap_rows[a.n_keep-1]) {
                    rows = a.tap_rows[a.n_keep-1] + 1;
                    if (rows > 16 || a.tap_rows[0]) return -2;
                    for (U i = 1; i < a.n_keep; ++i)
                        if (a.tap_rows[i] <= a.tap_rows[i-1]) return -2;
                }
                const size_t bytes = 2ull * rows * fc.K;
                cb.aux = a.tap_mtl_buf ? input(a.tap_mtl_buf, a.tap_offset, bytes) : wrap(a.aux_hidden, bytes);
            }
            if (draft) {
                if (a.embed_mtl_buf) cb.embed = input(a.embed_mtl_buf, a.embed_offset, 2ull*c.H*c.vocab);
                else cb.anchor = wrap(a.anchor_emb, 2*c.H);
                if (!score) cb.out = wrap(a.hidden_out, 2*a.block*c.H);
            }
            auto &pass = cb.pass;
            if (!pass.begin(ctx, true)) return -3;
            timer.mark(pass, 0);
            if (draft) {
                // Append and target rollback do not read the masked block.
                cb.run("lamq_df2_init_block_bf16", grid(div_up(a.block*c.H, 256)), 256,
                       {cb.anchor, cb.embed, {}, mask, s.x},
                       {a.block, c.H, cb.embed.buf ? 1u : 0u, 0, a.anchor_id}, !sync);
            }
            if (a.encode_rollback_fn) {
                const int rc = rollback(cb, a);
                if (rc) { pass.discard(); return rc; }
            }
            if (sync) append(cb, a); // The final ring write includes a dispatch barrier.
            if (draft) forward(cb, a);
            if (score) propose(cb, a);
            if (a.tree_cfg) select_tree(pass, a.tree_cfg);
            timer.mark(pass, 1);
            int rc = pass.commit_and_wait();
            if (rc) return rc;
            timer.resolve();
            if (score) {
                const auto *ptr = static_cast<const uint8_t *>(s.storage.contents);
                const size_t count = (a.block - 1)*c.top_k;
                std::memcpy(a.cand_ids_out, ptr + s.ids.offset, count * sizeof(int32_t));
                std::memcpy(a.scores_out, ptr + s.scores.offset, count * c.top_k * sizeof(float));
                if (a.tree_cfg) std::memcpy(a.tree_out, ptr + s.tree.offset, 16*8*sizeof(float));
            }
            return 0;
        };
        int result;
        try {
            result = run();
        } catch (const std::exception &) {
            if (cb.pass.enc4_obj || cb.pass.enc3) cb.pass.discard();
            result = -4;
        }
        for (auto buf : borrowed) ctx->remove_resident_dynamic(buf);
        if (!borrowed.empty()) ctx->commit_residency_sets();
        return result;
    }
};

GlimmerDF2Engine *glimmer_df2_create(LamqMetalContext *ctx, const GlimmerDF2Model *model,
                                     char *error, size_t error_size) {
    if (!ctx || !ctx->supports_metal4 || !model) return nullptr;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->mu);
        try {
            auto eng = std::make_unique<GlimmerDF2Engine>();
            eng->ctx = ctx;
            eng->setup(*model);
            return eng.release();
        } catch (const std::exception &e) {
            if (error && error_size) std::snprintf(error, error_size, "%s", e.what());
            return nullptr;
        }
    }
}

void glimmer_df2_destroy(GlimmerDF2Engine *eng, int context_alive) {
    if (!eng) return;
    @autoreleasepool {
        if (!context_alive) {
            eng->ctx = nullptr;
            delete eng;
        } else {
            std::lock_guard<std::mutex> lock(eng->ctx->mu);
            delete eng;
        }
    }
}

int glimmer_df2_append_kv(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Append) : -1; }
}
int glimmer_df2_forward_block(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Forward) : -1; }
}
int glimmer_df2_propose(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Propose) : -1; }
}
int glimmer_df2_sync_propose(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Sync) : -1; }
}
double glimmer_df2_last_gpu_ms(const GlimmerDF2Engine *eng) {
    return eng ? eng->timer.ms : 0.0;
}

// The Hessian couples each position only to the common slope. Eliminate the
// 15 independent intercepts before solving for the slope (Schur complement).
extern "C" void glimmer_df2_fit_tree(const double (*labels)[4], uint32_t count, double *theta,
                                     const double *prior, const double *precision) {
    using Vec = std::array<double, 16>;
    auto loss = [&](const double *x) {
        double sum = 0;
        for (uint32_t j = 0; j < 16; ++j) {
            double d = x[j] - prior[j];
            sum += .5 * precision[j] * d * d;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto &r = labels[i]; // offset index, logit(q), accepted, cap
            double z = x[0] * r[1] + x[uint32_t(r[0])];
            double e = std::exp(-std::abs(z));
            double p = z < 0 ? e / (1 + e) : 1 / (1 + e);
            if (r[3] < 1 && p >= r[3]) {
                double cap = std::clamp(r[3], 1e-6, 1 - 1e-6);
                sum -= std::log(r[2] ? cap : 1 - cap);
            } else {
                sum += std::log1p(e) + std::max(0., r[2] ? -z : z);
            }
        }
        return sum;
    };
    double current = loss(theta);
    for (int iter = 0; iter < 16; ++iter) {
        Vec diag, cross{}, grad, step, trial;
        for (uint32_t j = 0; j < 16; ++j) {
            diag[j] = precision[j];
            grad[j] = precision[j] * (theta[j] - prior[j]);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto &r = labels[i];
            uint32_t j = uint32_t(r[0]);
            double p = 1 / (1 + std::exp(-theta[0] * r[1] - theta[j]));
            if (r[3] < 1 && p >= r[3]) continue;
            double w = p * (1 - p), d = p - r[2];
            diag[0] += w * r[1] * r[1];
            diag[j] += w;
            cross[j] += w * r[1];
            grad[0] += d * r[1];
            grad[j] += d;
        }
        for (unsigned j = 1; j < 16; ++j) {
            diag[0] -= cross[j] * cross[j] / diag[j];
            grad[0] -= cross[j] * grad[j] / diag[j];
        }
        step[0] = grad[0] / diag[0];
        double largest = std::abs(step[0]);
        for (unsigned j = 1; j < 16; ++j) {
            step[j] = (grad[j] - cross[j] * step[0]) / diag[j];
            largest = std::max(largest, std::abs(step[j]));
        }
        for (double scale = 1;; scale *= .5) {
            if (scale * largest <= 1e-8) return;
            for (unsigned j = 0; j < 16; ++j) trial[j] = theta[j] - scale * step[j];
            double value = loss(trial.data());
            if (value <= current) {
                std::copy(trial.begin(), trial.end(), theta);
                current = value;
                break;
            }
        }
    }
}
