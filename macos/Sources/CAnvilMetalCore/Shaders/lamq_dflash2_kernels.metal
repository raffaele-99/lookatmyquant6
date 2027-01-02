#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// Parameterized Apple Silicon Metal 4 DFlash-2 Block-Diffusion Drafter Kernels
// Supports arbitrary (H, H_Q, H_KV, head_dim, I, blk, window, R, K, V) at
// runtime — zero hardcoded model dimensions (handles Muse Glimmer 1.5
// H=6656/32Q/8KV/I=19968/blk=16/is_causal=0/mask=201818/draftSoftcap=0,
// Qwen4 H=2048/16Q/2KV, and synthetic sizes).
// ============================================================================

struct LamqDf2ElemCfg {
    uint a;
    uint b;
    uint c;
    uint d;
};

// Select a winning DFS path directly from the target's token-major taps.
kernel void lamq_df2_gather_taps_bf16(
    device const ushort *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant uint *rows [[buffer(2)]],
    constant uint &width [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    if (pos.x < width)
        dst[pos.y * width + pos.x] = src[rows[pos.y] * width + pos.x];
}

// Target cache views use raw 16-bit words, including the packed Q4/Q8 planes.
// The host groups SWA layers before global layers in this argument buffer.
struct LamqDf2TargetLayer {
    device ushort *k, *v, *ks, *kb, *vs, *vb;
};

struct LamqDf2TargetKV {
    uint start, keep, heads, dim, window, cap, bits, n_swa;
    uint rows[16];
    LamqDf2TargetLayer layers[64];
};

kernel void lamq_df2_compact_swa_gather_bf16(
    constant LamqDf2TargetKV &c [[buffer(0)]],
    device ushort *saved [[buffer(1)]],
    uint3 p [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint slot = (c.start + c.rows[p.x]) % c.window;
    const uint i = (p.y * c.window + slot) * c.dim + d;
    const uint j = ((p.z * c.heads + p.y) * c.keep + p.x) * (2 * c.dim) + d;
    saved[j] = c.layers[p.z].k[i];
    saved[j + c.dim] = c.layers[p.z].v[i];
}

kernel void lamq_df2_compact_swa_scatter_bf16(
    constant LamqDf2TargetKV &c [[buffer(0)]],
    device const ushort *saved [[buffer(1)]],
    uint3 p [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint slot = (c.start + p.x) % c.window;
    const uint i = (p.y * c.window + slot) * c.dim + d;
    const uint j = ((p.z * c.heads + p.y) * c.keep + p.x) * (2 * c.dim) + d;
    c.layers[p.z].k[i] = saved[j];
    c.layers[p.z].v[i] = saved[j + c.dim];
}

kernel void lamq_df2_compact_global_kv(
    constant LamqDf2TargetKV &c [[buffer(0)]],
    uint3 p [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    constant LamqDf2TargetLayer &l = c.layers[c.n_swa + p.z];
    const uint width = c.bits ? c.dim * c.bits / 16 : c.dim;
    const uint groups = c.dim / 32;
    const uint base = p.y * c.cap + c.start;
    // Each lane owns its column. Increasing sources never alias an earlier destination.
    for (uint j = 1; j < c.keep; ++j) {
        if (c.rows[j] == j) continue;
        const uint src = base + c.rows[j], dst = base + j;
        l.k[dst * width + d] = l.k[src * width + d];
        l.v[dst * width + d] = l.v[src * width + d];
        if (c.bits && d < groups) {
            const uint from = src * groups + d, to = dst * groups + d;
            l.ks[to] = l.ks[from];
            l.kb[to] = l.kb[from];
            l.vs[to] = l.vs[from];
            l.vb[to] = l.vb[from];
        }
    }
}

struct LamqDf2ConvCfg {
    uint blk;
    uint H;
    uint group_size;
    uint half_sel;
    uint add_res;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct LamqDf2QkvCfg {
    uint blk;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rope_off;
    uint eps_bits;
    uint log_theta_bits;
    uint flags; // bit0: has_q_norm, bit1: has_k_norm, bit2: apply_rope
};

struct LamqDf2KvRingCfg {
    uint T;
    uint start_pos;
    uint rope_off;
    uint cap;
    uint ring_cap;
    uint n_kv_heads;
    uint head_dim;
    uint eps_bits;
    uint log_theta_bits;
    uint flags; // bit0: has_k_norm, bit1: apply_rope
    uint pad0;
    uint pad1;
};

struct LamqDf2SdpaCfg {
    uint blk;
    uint seen;
    uint cap;
    uint ring_cap;
    uint window;
    uint is_causal;
    uint n_splits;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint scale_bits;
    uint pad0;
};

struct LamqDf2TopkCfg {
    uint gamma;
    uint V;
    uint n_parts;
    uint K;             // <= 32 (default 16)
    uint has_d_ids;
    uint out_mult_bits;
    uint softcap_bits;  // <= 0.0f disables softcap
    uint base_count;    // entries after this prefix use the dynamic ID table
};

struct LamqDf2LatticeCfg {
    uint gamma;
    uint anchor_id;
    uint cb_bits;       // 4, 8, or 16
    uint rank;          // multiple of 64 for Q4/Q8; arbitrary for BF16
    uint K;             // <= 32 (default 16)
    uint flags;         // bit0: scales/biases are float16 instead of bfloat16
    uint pad1;
    uint pad2;
};

struct LamqDf2ShortlistCfg {
    uint  T;
    uint  V_short;
    uint  H;
    uint  has_ids;      // 1: gather via shortlist_ids[row_idx]; 0: contiguous [0..V_short)
    float out_mult;
    float softcap;      // <= 0.0f disables softcap
    uint  bits;         // 4, 5, 6, 8, or 16
    uint  flags;        // bit0: scales_is_f16 (or cert affine_mode); bit1: cert_scales_f16; bit2: x_is_f16
    uint  out_stride;
    uint  out_col_offset;
};

struct LamqDf2RegCfg {
    uint T, M, K, flags;
    uint out_stride, out_col_offset;
};

struct LamqDf2LinearCfg {
    uint T;
    uint M;
    uint K;
    uint flags;         // bit0: F16 scales, bit1: gather, bit2: tiled Q4
};

inline float lamq_df2_postprocess_logit(float v, float out_mult, float softcap) {
    float out = v * out_mult;
    if (softcap > 0.0f) {
        out = metal::precise::tanh(out / softcap) * softcap;
    }
    return out;
}

inline float lamq_df2_read_sb(const device void* ptr, ulong idx, bool is_f16) {
    return is_f16 ? (float)((const device half*)ptr)[idx] : (float)((const device bfloat*)ptr)[idx];
}

// Exact 2-adic ZP16 scale+bias decode (matches runtime_mlx/common/weight_codecs.py bit-for-bit).
inline void lamq_df2_zp16_unpack(uint packed_u16, threadgroup const uint* tg_lut, thread float& sc, thread float& bi) {
    const uint entry = tg_lut[packed_u16 >> 8u];
    const uint s_u16 = ((packed_u16 & 0x80u) << 8u) | ((entry & 0xFFu) << 7u) | (packed_u16 & 0x7Fu);
    sc = as_type<float>(s_u16 << 16u);
    const uint z = (entry >> 8u) & 0xFFu;
    const int delta = int(char((entry >> 16u) & 0xFFu));
    uint b_u16 = 0u;
    if (z != 0u) {
        const uint p_u32 = as_type<uint>(-float(z) * sc);
        b_u16 = (((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) + uint(delta)) & 0xFFFFu;
    }
    bi = as_type<float>(b_u16 << 16u);
}

inline void lamq_df2_unpack_q6_16(
    uint u0, uint u1, uint u2,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3
) {
    q0 = float4(
        (float)(u0 & 63u),
        (float)((u0 >> 6u) & 63u),
        (float)((u0 >> 12u) & 63u),
        (float)((u0 >> 18u) & 63u)
    );
    q1 = float4(
        (float)((u0 >> 24u) & 63u),
        (float)(((u0 >> 30u) | (u1 << 2u)) & 63u),
        (float)((u1 >> 4u) & 63u),
        (float)((u1 >> 10u) & 63u)
    );
    q2 = float4(
        (float)((u1 >> 16u) & 63u),
        (float)((u1 >> 22u) & 63u),
        (float)(((u1 >> 28u) | (u2 << 4u)) & 63u),
        (float)((u2 >> 2u) & 63u)
    );
    q3 = float4(
        (float)((u2 >> 8u) & 63u),
        (float)((u2 >> 14u) & 63u),
        (float)((u2 >> 20u) & 63u),
        (float)((u2 >> 26u) & 63u)
    );
}

inline uint4 lamq_df2_hi5_group4(uint w0, uint w1, uint w2, uint w3, uint w4, uint g) {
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

// ----------------------------------------------------------------------------
// 1. Parameterized Multiplicative RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w
// Grid: (T, 1, 1), TG: (256, 1, 1). Vectorized bfloat4 fast path when H % 4 == 0.
// ----------------------------------------------------------------------------
kernel void lamq_df2_rmsnorm_bf16(
    const device bfloat*    x   [[buffer(0)]],
    const device bfloat*    w   [[buffer(1)]],
    device bfloat*          y   [[buffer(2)]],
    constant LamqDf2ElemCfg& cfg [[buffer(3)]], // a=T, b=H, c=as_type<uint>(eps)
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= cfg.a) return;
    const uint H = cfg.b;
    const float eps = as_type<float>(cfg.c);
    const ulong off = (ulong)t * H;

    float ss = 0.0f;
    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        const device bfloat4* x4 = (const device bfloat4*)(x + off);
        for (uint j = tid; j < H4; j += 256u) {
            const float4 v = float4(x4[j]);
            ss += dot(v, v);
        }
    } else {
        for (uint j = tid; j < H; j += 256u) {
            const float v = (float)x[off + j];
            ss = fma(v, v, ss);
        }
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot / (float)H + eps);
    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        const device bfloat4* x4 = (const device bfloat4*)(x + off);
        const device bfloat4* w4 = (const device bfloat4*)w;
        device bfloat4* y4 = (device bfloat4*)(y + off);
        for (uint j = tid; j < H4; j += 256u) {
            y4[j] = bfloat4(float4(x4[j]) * inv * float4(w4[j]));
        }
    } else {
        for (uint j = tid; j < H; j += 256u) {
            y[off + j] = (bfloat)((float)x[off + j] * inv * (float)w[j]);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Parameterized 2-Tap Token-Conditioned Grouped Causal Conv (default g=16)
// coeffs layout: [blk, 2 (in/out), 2 (tap0/tap1), num_groups]
// base_k layout: [2 (in/out), 2 (tap0/tap1), H]
// Optional fused residual add (`add_res != 0`): out = bf16(res_in + conv_out).
// Grid: (ceil(blk * H / 256), 1, 1), TG: (256, 1, 1).
// ----------------------------------------------------------------------------
kernel void lamq_df2_gconv_2tap_bf16(
    const device bfloat*    x      [[buffer(0)]],
    const device bfloat*    coeffs [[buffer(1)]],
    const device bfloat*    base_k [[buffer(2)]],
    const device bfloat*    res_in [[buffer(3)]],
    device bfloat*          out    [[buffer(4)]],
    constant LamqDf2ConvCfg& cfg   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint H = cfg.H;
    const uint total = cfg.blk * H;
    if (gid >= total) return;
    const uint t = gid / H;
    const uint j = gid - t * H;
    const uint gs = cfg.group_size;
    const uint num_groups = H / gs;
    const uint grp = (gs == 16u) ? (j >> 4u) : (j / gs);
    const uint half_sel = cfg.half_sel;

    const ulong c_base = (ulong)t * (4u * num_groups) + (ulong)half_sel * (2u * num_groups);
    const ulong b_base = (ulong)half_sel * (2u * H);
    const float c0 = (float)base_k[b_base + j] + (float)coeffs[c_base + grp];
    const float x0 = (float)x[(ulong)t * H + j];
    float acc = c0 * x0;
    if (t > 0u) {
        const float c1 = (float)base_k[b_base + H + j] + (float)coeffs[c_base + num_groups + grp];
        const float x1 = (float)x[(ulong)(t - 1u) * H + j];
        acc += c1 * x1;
    }
    if (cfg.add_res) acc += float(res_in[gid]);
    out[gid] = bfloat(acc);
}

// Vectorized bfloat4 2-tap grouped conv (when H % 4 == 0 and group_size % 4 == 0).
// Grid: (ceil(blk * (H/4) / 256), 1, 1), TG: (256, 1, 1).
kernel void lamq_df2_gconv_2tap_v4_bf16(
    const device bfloat*    x      [[buffer(0)]],
    const device bfloat*    coeffs [[buffer(1)]],
    const device bfloat*    base_k [[buffer(2)]],
    const device bfloat*    res_in [[buffer(3)]],
    device bfloat*          out    [[buffer(4)]],
    constant LamqDf2ConvCfg& cfg   [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint H4 = cfg.H >> 2u;
    const uint total = cfg.blk * H4;
    if (gid >= total) return;
    const uint t = gid / H4;
    const uint j4 = gid - t * H4;
    const uint j = j4 << 2u;
    const uint gs = cfg.group_size;
    const uint num_groups = cfg.H / gs;
    const uint grp = (gs == 16u) ? (j >> 4u) : (j / gs);
    const uint half_sel = cfg.half_sel;

    const ulong c_base = (ulong)t * (4u * num_groups) + (ulong)half_sel * (2u * num_groups);
    const ulong b_base = (ulong)half_sel * (2u * cfg.H);
    const float d0 = (float)coeffs[c_base + grp];
    const float4 bk0 = float4(*(const device bfloat4*)(base_k + b_base + j));
    const float4 c0 = bk0 + d0;
    const float4 x0 = float4(*(const device bfloat4*)(x + (ulong)t * cfg.H + j));
    float4 acc = c0 * x0;
    if (t > 0u) {
        const float d1 = (float)coeffs[c_base + num_groups + grp];
        const float4 bk1 = float4(*(const device bfloat4*)(base_k + b_base + cfg.H + j));
        const float4 c1 = bk1 + d1;
        const float4 x1 = float4(*(const device bfloat4*)(x + (ulong)(t - 1u) * cfg.H + j));
        acc += c1 * x1;
    }
    if (cfg.add_res) acc += float4(((const device bfloat4*)res_in)[gid]);
    ((device bfloat4*)out)[gid] = bfloat4(acc);
}

// Fused 2-tap output grouped conv + residual add (in-place on res_io) + next RMSNorm.
// Eliminates 10 barriers + 10 dispatches + 2.1 MB s.x roundtrip per 5-layer draft block.
// Grid: (blk, 1, 1), TG: (256, 1, 1). Requires H % 4 == 0 and group_size % 4 == 0.
kernel void lamq_df2_gconv_res_rms_bf16(
    const device bfloat*    x        [[buffer(0)]],
    const device bfloat*    coeffs   [[buffer(1)]],
    const device bfloat*    base_k   [[buffer(2)]],
    device bfloat*          res_io   [[buffer(3)]],
    const device bfloat*    norm_w   [[buffer(4)]],
    device bfloat*          norm_out [[buffer(5)]],
    constant LamqDf2ConvCfg& cfg     [[buffer(6)]], // pad0 = as_type<uint>(eps)
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= cfg.blk) return;
    const uint H = cfg.H;
    const uint H4 = H >> 2u;
    const uint gs = cfg.group_size;
    const uint num_groups = H / gs;
    const uint half_sel = cfg.half_sel;
    const float eps = as_type<float>(cfg.pad0);

    const ulong c_base = (ulong)t * (4u * num_groups) + (ulong)half_sel * (2u * num_groups);
    const ulong b_base = (ulong)half_sel * (2u * H);
    const ulong row_off = (ulong)t * H;
    const device bfloat4* x0_4 = (const device bfloat4*)(x + row_off);
    const device bfloat4* x1_4 = (t > 0u) ? (const device bfloat4*)(x + (ulong)(t - 1u) * H) : x0_4;
    const device bfloat4* bk0_4 = (const device bfloat4*)(base_k + b_base);
    const device bfloat4* bk1_4 = (const device bfloat4*)(base_k + b_base + H);
    device bfloat4* r4 = (device bfloat4*)(res_io + row_off);

    float ss = 0.0f;
    for (uint j4 = tid; j4 < H4; j4 += 256u) {
        const uint j = j4 << 2u;
        const uint grp = (gs == 16u) ? (j >> 4u) : (j / gs);
        const float d0 = (float)coeffs[c_base + grp];
        float4 acc = (float4(bk0_4[j4]) + d0) * float4(x0_4[j4]);
        if (t > 0u) {
            const float d1 = (float)coeffs[c_base + num_groups + grp];
            acc = fma(float4(bk1_4[j4]) + d1, float4(x1_4[j4]), acc);
        }
        acc += float4(r4[j4]);
        const bfloat4 nv = bfloat4(acc);
        r4[j4] = nv;
        const float4 nf = float4(nv);
        ss += dot(nf, nf);
    }

    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot / (float)H + eps);

    const device bfloat4* w4 = (const device bfloat4*)norm_w;
    device bfloat4* y4 = (device bfloat4*)(norm_out + row_off);
    for (uint j4 = tid; j4 < H4; j4 += 256u) {
        y4[j4] = bfloat4(float4(r4[j4]) * inv * float4(w4[j4]));
    }
}

// ----------------------------------------------------------------------------
// 3A. Parameterized Prep Q/K/V for Draft Block: Q/K RMSNorm + NeoX RoPE
// qkv layout: [blk, n_heads*D + 2*n_kv_heads*D].
// Grid: (blk * (n_heads + n_kv_heads), 1, 1), TG: (head_dim, 1, 1).
// ----------------------------------------------------------------------------
kernel void lamq_df2_prep_qkv_rope_bf16(
    const device bfloat*   qkv    [[buffer(0)]],
    const device bfloat*   q_norm [[buffer(1)]],
    const device bfloat*   k_norm [[buffer(2)]],
    device bfloat*         q_rot  [[buffer(3)]], // [n_heads, blk, head_dim]
    device bfloat*         k_blk  [[buffer(4)]], // [n_kv_heads, blk, head_dim]
    device bfloat*         v_blk  [[buffer(5)]], // [n_kv_heads, blk, head_dim]
    constant LamqDf2QkvCfg& cfg   [[buffer(6)]],
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint blk = cfg.blk;
    const uint n_heads = cfg.n_heads;
    const uint n_kv_heads = cfg.n_kv_heads;
    const uint D = cfg.head_dim;
    const uint total_h = n_heads + n_kv_heads;
    const uint t = blk_id / total_h;
    const uint h_all = blk_id - t * total_h;
    if (t >= blk || tid >= D) return;

    const uint q_size = n_heads * D;
    const uint kv_size = n_kv_heads * D;
    const uint qkv_stride = q_size + 2u * kv_size;
    const bool is_q = (h_all < n_heads);
    const uint h = is_q ? h_all : (h_all - n_heads);

    const ulong row_base = (ulong)t * qkv_stride;
    const ulong src_off = row_base + (is_q ? ((ulong)h * D) : (q_size + (ulong)h * D));
    float v = (float)qkv[src_off + tid];
    if (!is_q) {
        v_blk[((ulong)h * blk + t) * D + tid] = qkv[row_base + q_size + kv_size + (ulong)h * D + tid];
    }

    const bool do_norm = is_q ? ((cfg.flags & 1u) != 0u) : ((cfg.flags & 2u) != 0u);
    bfloat vn = (bfloat)v;
    if (do_norm) {
        const float eps = as_type<float>(cfg.eps_bits);
        const uint n_sg = D >> 5u;
        threadgroup float red[8];
        float ss = simd_sum(v * v);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += red[s];
        const float inv = metal::precise::rsqrt(tot / (float)D + eps);
        const device bfloat* nw = is_q ? q_norm : k_norm;
        vn = (bfloat)(v * inv * (float)nw[tid]);
    }

    bfloat out_v = vn;
    if ((cfg.flags & 4u) != 0u) {
        threadgroup float tg_x[256];
        tg_x[tid] = (float)vn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_d = D >> 1u;
        const uint pair_i = (tid < half_d) ? tid : (tid - half_d);
        const float log_theta = as_type<float>(cfg.log_theta_bits);
        const float inv_freq = metal::precise::exp(-((float)(pair_i * 2u) / (float)D) * log_theta);
        const float angle = (float)(cfg.rope_off + t) * inv_freq;
        const float cs = metal::precise::cos(angle);
        const float sn = metal::precise::sin(angle);
        const float x_cur = tg_x[tid];
        const float x_par = (tid < half_d) ? -tg_x[tid + half_d] : tg_x[tid - half_d];
        out_v = (bfloat)(x_cur * cs + x_par * sn);
    }

    if (is_q) {
        q_rot[((ulong)h * blk + t) * D + tid] = out_v;
    } else {
        k_blk[((ulong)h * blk + t) * D + tid] = out_v;
    }
}

// Unfused Q, K, V variant (zero pack copy for unfused STQ PAIR1 draft linears!).
kernel void lamq_df2_prep_qkv_split_rope_bf16(
    const device bfloat*   q_in   [[buffer(0)]], // [blk, n_heads * D]
    const device bfloat*   k_in   [[buffer(1)]], // [blk, n_kv_heads * D]
    const device bfloat*   v_in   [[buffer(2)]], // [blk, n_kv_heads * D]
    const device bfloat*   q_norm [[buffer(3)]],
    const device bfloat*   k_norm [[buffer(4)]],
    device bfloat*         q_rot  [[buffer(5)]], // [n_heads, blk, head_dim]
    device bfloat*         k_blk  [[buffer(6)]], // [n_kv_heads, blk, head_dim]
    device bfloat*         v_blk  [[buffer(7)]], // [n_kv_heads, blk, head_dim]
    constant LamqDf2QkvCfg& cfg   [[buffer(8)]],
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint blk = cfg.blk;
    const uint n_heads = cfg.n_heads;
    const uint n_kv_heads = cfg.n_kv_heads;
    const uint D = cfg.head_dim;
    const uint total_h = n_heads + n_kv_heads;
    const uint t = blk_id / total_h;
    const uint h_all = blk_id - t * total_h;
    if (t >= blk || tid >= D) return;

    const bool is_q = (h_all < n_heads);
    const uint h = is_q ? h_all : (h_all - n_heads);
    float v;
    if (is_q) {
        v = (float)q_in[((ulong)t * n_heads + h) * D + tid];
    } else {
        const ulong kv_off = ((ulong)t * n_kv_heads + h) * D + tid;
        v = (float)k_in[kv_off];
        v_blk[((ulong)h * blk + t) * D + tid] = v_in[kv_off];
    }

    const bool do_norm = is_q ? ((cfg.flags & 1u) != 0u) : ((cfg.flags & 2u) != 0u);
    bfloat vn = (bfloat)v;
    if (do_norm) {
        const float eps = as_type<float>(cfg.eps_bits);
        const uint n_sg = D >> 5u;
        threadgroup float red[8];
        float ss = simd_sum(v * v);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += red[s];
        const float inv = metal::precise::rsqrt(tot / (float)D + eps);
        const device bfloat* nw = is_q ? q_norm : k_norm;
        vn = (bfloat)(v * inv * (float)nw[tid]);
    }

    bfloat out_v = vn;
    if ((cfg.flags & 4u) != 0u) {
        threadgroup float tg_x[256];
        tg_x[tid] = (float)vn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_d = D >> 1u;
        const uint pair_i = (tid < half_d) ? tid : (tid - half_d);
        const float log_theta = as_type<float>(cfg.log_theta_bits);
        const float inv_freq = metal::precise::exp(-((float)(pair_i * 2u) / (float)D) * log_theta);
        const float angle = (float)(cfg.rope_off + t) * inv_freq;
        const float cs = metal::precise::cos(angle);
        const float sn = metal::precise::sin(angle);
        const float x_cur = tg_x[tid];
        const float x_par = (tid < half_d) ? -tg_x[tid + half_d] : tg_x[tid - half_d];
        out_v = (bfloat)(x_cur * cs + x_par * sn);
    }

    if (is_q) {
        q_rot[((ulong)h * blk + t) * D + tid] = out_v;
    } else {
        k_blk[((ulong)h * blk + t) * D + tid] = out_v;
    }
}

// ----------------------------------------------------------------------------
// 3B. Parameterized Prep & Store K/V into Sliding-Window Ring
// kv layout: [T, 2 * n_kv_heads * head_dim].
// Grid: (T * n_kv_heads, 1, 1), TG: (head_dim, 1, 1).
// ----------------------------------------------------------------------------
kernel void lamq_df2_store_kv_ring_bf16(
    const device bfloat*      kv     [[buffer(0)]],
    const device bfloat*      k_norm [[buffer(1)]],
    device bfloat*            k_ring [[buffer(2)]], // [n_kv_heads, cap, head_dim]
    device bfloat*            v_ring [[buffer(3)]], // [n_kv_heads, cap, head_dim]
    constant LamqDf2KvRingCfg& cfg   [[buffer(4)]],
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint T = cfg.T;
    const uint n_kv = cfg.n_kv_heads;
    const uint D = cfg.head_dim;
    const uint t = blk_id / n_kv;
    const uint h = blk_id - t * n_kv;
    if (t >= T || tid >= D) return;

    const uint pos = cfg.start_pos + t;
    const uint cap = cfg.cap;
    const uint ring_cap = cfg.ring_cap;
    const uint slot = (pos < cap) ? pos : (pos % ring_cap);
    const uint kv_size = n_kv * D;
    const ulong row_base = (ulong)t * (2u * kv_size);

    const float v = (float)kv[row_base + (ulong)h * D + tid];
    v_ring[((ulong)h * cap + slot) * D + tid] = kv[row_base + kv_size + (ulong)h * D + tid];

    bfloat vn = (bfloat)v;
    if ((cfg.flags & 1u) != 0u) {
        const float eps = as_type<float>(cfg.eps_bits);
        const uint n_sg = D >> 5u;
        threadgroup float red[8];
        float ss = simd_sum(v * v);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += red[s];
        const float inv = metal::precise::rsqrt(tot / (float)D + eps);
        vn = (bfloat)(v * inv * (float)k_norm[tid]);
    }

    bfloat out_k = vn;
    if ((cfg.flags & 2u) != 0u) {
        threadgroup float tg_x[256];
        tg_x[tid] = (float)vn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_d = D >> 1u;
        const uint pair_i = (tid < half_d) ? tid : (tid - half_d);
        const float log_theta = as_type<float>(cfg.log_theta_bits);
        const float inv_freq = metal::precise::exp(-((float)(pair_i * 2u) / (float)D) * log_theta);
        const float angle = (float)(cfg.rope_off + t) * inv_freq;
        const float cs = metal::precise::cos(angle);
        const float sn = metal::precise::sin(angle);
        const float x_cur = tg_x[tid];
        const float x_par = (tid < half_d) ? -tg_x[tid + half_d] : tg_x[tid - half_d];
        out_k = (bfloat)(x_cur * cs + x_par * sn);
    }

    k_ring[((ulong)h * cap + slot) * D + tid] = out_k;
}

// Unfused K, V store variant (for unfused STQ PAIR1 k_proj / v_proj).
kernel void lamq_df2_store_kv_split_ring_bf16(
    const device bfloat*      k_in   [[buffer(0)]], // [T, n_kv_heads * D]
    const device bfloat*      v_in   [[buffer(1)]], // [T, n_kv_heads * D]
    const device bfloat*      k_norm [[buffer(2)]],
    device bfloat*            k_ring [[buffer(3)]], // [n_kv_heads, cap, head_dim]
    device bfloat*            v_ring [[buffer(4)]], // [n_kv_heads, cap, head_dim]
    constant LamqDf2KvRingCfg& cfg   [[buffer(5)]],
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint T = cfg.T;
    const uint n_kv = cfg.n_kv_heads;
    const uint D = cfg.head_dim;
    const uint t = blk_id / n_kv;
    const uint h = blk_id - t * n_kv;
    if (t >= T || tid >= D) return;

    const uint pos = cfg.start_pos + t;
    const uint cap = cfg.cap;
    const uint ring_cap = cfg.ring_cap;
    const uint slot = (pos < cap) ? pos : (pos % ring_cap);
    const ulong src_off = ((ulong)t * n_kv + h) * D + tid;

    const float v = (float)k_in[src_off];
    v_ring[((ulong)h * cap + slot) * D + tid] = v_in[src_off];

    bfloat vn = (bfloat)v;
    if ((cfg.flags & 1u) != 0u) {
        const float eps = as_type<float>(cfg.eps_bits);
        const uint n_sg = D >> 5u;
        threadgroup float red[8];
        float ss = simd_sum(v * v);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += red[s];
        const float inv = metal::precise::rsqrt(tot / (float)D + eps);
        vn = (bfloat)(v * inv * (float)k_norm[tid]);
    }

    bfloat out_k = vn;
    if ((cfg.flags & 2u) != 0u) {
        threadgroup float tg_x[256];
        tg_x[tid] = (float)vn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_d = D >> 1u;
        const uint pair_i = (tid < half_d) ? tid : (tid - half_d);
        const float log_theta = as_type<float>(cfg.log_theta_bits);
        const float inv_freq = metal::precise::exp(-((float)(pair_i * 2u) / (float)D) * log_theta);
        const float angle = (float)(cfg.rope_off + t) * inv_freq;
        const float cs = metal::precise::cos(angle);
        const float sn = metal::precise::sin(angle);
        const float x_cur = tg_x[tid];
        const float x_par = (tid < half_d) ? -tg_x[tid + half_d] : tg_x[tid - half_d];
        out_k = (bfloat)(x_cur * cs + x_par * sn);
    }

    k_ring[((ulong)h * cap + slot) * D + tid] = out_k;
}

// ----------------------------------------------------------------------------
// 4A. Parameterized Split-K Sliding-Window Online-Softmax SDPA
// Handles arbitrary (n_heads, n_kv_heads, head_dim in {32..256}, blk,
// window, is_causal in {0, 1}, n_splits <= 16).
// Grid: (ceil(gqa / 8), blk * n_kv_heads, n_splits), TG: (256, 1, 1).
// ----------------------------------------------------------------------------
kernel void lamq_df2_sw_sdpa_splitk_bf16(
    const device bfloat*    q_rot    [[buffer(0)]], // [n_heads, blk, head_dim]
    const device bfloat*    k_ring   [[buffer(1)]], // [n_kv_heads, cap, head_dim]
    const device bfloat*    v_ring   [[buffer(2)]], // [n_kv_heads, cap, head_dim]
    const device bfloat*    k_blk    [[buffer(3)]], // [n_kv_heads, blk, head_dim]
    const device bfloat*    v_blk    [[buffer(4)]], // [n_kv_heads, blk, head_dim]
    device float*           o_part   [[buffer(5)]], // [n_splits, n_heads, blk, head_dim]
    device float*           lse_part [[buffer(6)]], // [n_splits, n_heads, blk]
    constant LamqDf2SdpaCfg& cfg     [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint blk = cfg.blk;
    const uint seen = cfg.seen;
    const uint cap = cfg.cap;
    const uint ring_cap = cfg.ring_cap;
    const uint window = cfg.window;
    const bool is_causal = (cfg.is_causal != 0u);
    const uint n_splits = cfg.n_splits;
    const uint n_heads = cfg.n_heads;
    const uint n_kv = cfg.n_kv_heads;
    const uint D = cfg.head_dim;
    const uint gqa = n_heads / n_kv;

    const uint sp = tg_id.z;
    const uint t = tg_id.y / n_kv;
    const uint h_kv = tg_id.y - t * n_kv;
    const uint q_local = tg_id.x * 8u + sg;
    const bool q_active = (q_local < gqa) && (t < blk);
    const uint h_q = h_kv * gqa + min(q_local, gqa - 1u);

    const uint l_ctx = min(seen, ring_cap);
    const uint total_k = l_ctx + blk;
    const uint chunk = (total_k + n_splits - 1u) / n_splits;
    const uint j_start = sp * chunk;
    const uint j_end = min(total_k, j_start + chunk);

    const float scale = (cfg.scale_bits != 0u) ? as_type<float>(cfg.scale_bits) : metal::rsqrt((float)D);
    const int q_pos = (int)(seen + t);
    const int min_k_pos = q_pos - (int)window;
    const uint ring_head = (seen > ring_cap) ? (seen % ring_cap) : 0u;

    if (D == 128u) {
        const uint d0 = lane * 4u;
        float4 q_reg = float4(0.0f);
        if (q_active) {
            const ulong q_off = ((ulong)h_q * blk + t) * 128u + d0;
            q_reg = float4(*(const device bfloat4*)(q_rot + q_off)) * scale;
        }
        float4 o_reg = float4(0.0f);
        float m_i = -1e38f;
        float l_i = 0.0f;

        threadgroup bfloat tg_k[8u * 128u];
        threadgroup bfloat tg_v[8u * 128u];
        threadgroup uint   tg_val[8];

        for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
            const uint j = j0 + sg;
            bool ok = false;
            const device bfloat* kp = nullptr;
            const device bfloat* vp = nullptr;
            if (j < j_end) {
                if (j < l_ctx) {
                    const int k_pos = (seen <= ring_cap)
                        ? (int)j
                        : ((int)(seen - ring_cap) + (int)((j + ring_cap - ring_head) % ring_cap));
                    if (k_pos > min_k_pos && k_pos < (int)seen) {
                        ok = true;
                        const ulong ro = ((ulong)h_kv * cap + j) * 128u + d0;
                        kp = k_ring + ro;
                        vp = v_ring + ro;
                    }
                } else {
                    const uint bi = j - l_ctx;
                    if (!is_causal || bi <= t) {
                        ok = true;
                        const ulong bo = ((ulong)h_kv * blk + bi) * 128u + d0;
                        kp = k_blk + bo;
                        vp = v_blk + bo;
                    }
                }
            }
            if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
            if (ok) {
                *(threadgroup bfloat4*)(tg_k + sg * 128u + d0) = *(const device bfloat4*)kp;
                *(threadgroup bfloat4*)(tg_v + sg * 128u + d0) = *(const device bfloat4*)vp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (q_active) {
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    if (tg_val[r] == 0u) continue;
                    const uint ro = r * 128u + d0;
                    const float4 kv = float4(*(threadgroup bfloat4*)(tg_k + ro));
                    const float s = simd_sum(dot(q_reg, kv));
                    const float m_new = max(m_i, s);
                    const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
                    const float p = metal::exp(s - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                    const float4 vv = float4(*(threadgroup bfloat4*)(tg_v + ro));
                    o_reg = fma(float4(p), vv, o_reg * alpha);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (q_active) {
            const ulong o_off = (((ulong)sp * n_heads + h_q) * blk + t) * 128u + d0;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            *(device float4*)(o_part + o_off) = o_reg * inv_l;
            if (lane == 0u) {
                lse_part[((ulong)sp * n_heads + h_q) * blk + t] = (l_i > 0.0f) ? (m_i + metal::log(l_i)) : -1e38f;
            }
        }
        return;
    }

    const uint d_per_lane = D >> 5u;
    float q_reg[8];
    float o_reg[8];
    #pragma unroll
    for (uint u = 0u; u < 8u; ++u) { q_reg[u] = 0.0f; o_reg[u] = 0.0f; }
    if (q_active) {
        const ulong q_base = ((ulong)h_q * blk + t) * D;
        for (uint u = 0u; u < d_per_lane; ++u) {
            q_reg[u] = (float)q_rot[q_base + u * 32u + lane] * scale;
        }
    }
    float m_i = -1e38f;
    float l_i = 0.0f;

    threadgroup bfloat tg_k[8u * 256u];
    threadgroup bfloat tg_v[8u * 256u];
    threadgroup uint   tg_val[8];

    for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
        const uint j = j0 + sg;
        bool ok = false;
        const device bfloat* kp = nullptr;
        const device bfloat* vp = nullptr;
        if (j < j_end) {
            if (j < l_ctx) {
                const int k_pos = (seen <= ring_cap)
                    ? (int)j
                    : ((int)(seen - ring_cap) + (int)((j + ring_cap - ring_head) % ring_cap));
                if (k_pos > min_k_pos && k_pos < (int)seen) {
                    ok = true;
                    const ulong ro = ((ulong)h_kv * cap + j) * D;
                    kp = k_ring + ro;
                    vp = v_ring + ro;
                }
            } else {
                const uint bi = j - l_ctx;
                if (!is_causal || bi <= t) {
                    ok = true;
                    const ulong bo = ((ulong)h_kv * blk + bi) * D;
                    kp = k_blk + bo;
                    vp = v_blk + bo;
                }
            }
        }
        if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
        if (ok) {
            for (uint u = 0u; u < d_per_lane; ++u) {
                const uint dd = u * 32u + lane;
                tg_k[sg * D + dd] = kp[dd];
                tg_v[sg * D + dd] = vp[dd];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q_active) {
            for (uint r = 0u; r < 8u; ++r) {
                if (tg_val[r] == 0u) continue;
                float qk = 0.0f;
                for (uint u = 0u; u < d_per_lane; ++u) {
                    qk = fma(q_reg[u], (float)tg_k[r * D + u * 32u + lane], qk);
                }
                const float s = simd_sum(qk);
                const float m_new = max(m_i, s);
                const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
                const float p = metal::exp(s - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                for (uint u = 0u; u < d_per_lane; ++u) {
                    o_reg[u] = fma(p, (float)tg_v[r * D + u * 32u + lane], o_reg[u] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_active) {
        const ulong o_base = (((ulong)sp * n_heads + h_q) * blk + t) * D;
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint u = 0u; u < d_per_lane; ++u) {
            o_part[o_base + u * 32u + lane] = o_reg[u] * inv_l;
        }
        if (lane == 0u) {
            lse_part[((ulong)sp * n_heads + h_q) * blk + t] = (l_i > 0.0f) ? (m_i + metal::log(l_i)) : -1e38f;
        }
    }
}

// ----------------------------------------------------------------------------
// NAX Flash SDPA for D=128. Four SIMD groups stream the same physical
// key tiles in lockstep. Read the ring without rolling or copying it.
// Each group holds sixteen queries and FP32 online-softmax state.
// Grid: (ceil(gqa*blk/64), KV, splits), TG: 128.
// ----------------------------------------------------------------------------
#if __METAL_VERSION__ >= 400
kernel void lamq_df2_sw_sdpa_nax_bf16(
    const device bfloat* q_rot    [[buffer(0)]],
    const device bfloat* k_ring   [[buffer(1)]],
    const device bfloat* v_ring   [[buffer(2)]],
    const device bfloat* k_blk    [[buffer(3)]],
    const device bfloat* v_blk    [[buffer(4)]],
    device float*        o_part   [[buffer(5)]],
    device float*        lse_part [[buffer(6)]],
    constant LamqDf2SdpaCfg& cfg  [[buffer(7)]],
    uint3 tg    [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    constexpr int BK = 32, D = 128;
    const uint h = tg.y, split = tg.z;
    const uint n = cfg.blk * (cfg.n_heads / cfg.n_kv_heads);
    const uint pair = tg.x * 64 + sg * 16;
    const uint qbase = h * n + pair;
    if (pair >= n) return;
    const uint ctx = min(cfg.seen, cfg.cap);
    const uint ring_tiles = (ctx + BK - 1) / BK;
    const uint begin = (ring_tiles + 1) * split / cfg.n_splits;
    const uint end = (ring_tiles + 1) * (split + 1) / cfg.n_splits;
    const uint head = cfg.seen % cfg.ring_cap;
    const float scale_log2 = as_type<float>(cfg.scale_bits) * M_LOG2E_F;

    constexpr auto qkd = matmul2d_descriptor(16, BK, D, false, true, true);
    constexpr auto pvd = matmul2d_descriptor(16, D, BK, false, false, true,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkd, execution_simdgroup> qk;
    matmul2d<pvd, execution_simdgroup> pv;
    using qa = decltype(qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using pa = decltype(pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using kv = tensor<device bfloat, extents<int, D, dynamic_extent>, tensor_inline>;
    auto q = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto out = pv.get_destination_cooperative_tensor<pa, kv, float>();
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    #pragma unroll
    for (ushort i = 0; i < q.get_capacity(); i+=4) {
        const uint r = pair + fm + (i & 4) * 2;
        const uint col = (i >> 3) * 16 + fn * 4;
        const bfloat4 vals = *(const device bfloat4*)(q_rot + (h*n + min(r,n-1)) * D + col);
        #pragma unroll
        for (ushort e = 0; e < 4; ++e) q[i+e] = vals[e];
    }
    #pragma unroll
    for (ushort i = 0; i < out.get_capacity(); ++i) out[i] = 0;

    // Each NAX fragment owns two rows. Four lanes share each row.
    float2 row_max(-1e30f), denom(0.0f);
    const uint2 t = (pair + fm + uint2(0,8)) % cfg.blk;
    for (uint tile = begin; tile < end; ++tile) {
        const bool ring = tile < ring_tiles;
        const uint base = tile * BK;
        const uint count = ring ? min(ctx - base, uint(BK)) : cfg.blk;
        const uint off = (ring ? h * cfg.cap + base : h * cfg.blk) * D;
        kv kt((device bfloat*)(ring ? k_ring : k_blk) + off,
              extents<int, D, dynamic_extent>(count), array<int64_t, 2>{1, D});
        kv vt((device bfloat*)(ring ? v_ring : v_blk) + off,
              extents<int, D, dynamic_extent>(count), array<int64_t, 2>{1, D});
        auto scores = qk.get_destination_cooperative_tensor<qa, kv, float>();
        qk.run(q, kt, scores);

        float2 hi = row_max;
        // Visible keys have age + t < window. Only boundary tiles need masking.
        const uint age = (base < head ? head : head + cfg.ring_cap) - base;
        const bool interior = ring && count == BK && age >= BK && age + cfg.blk <= cfg.window;
        #pragma unroll
        for (ushort i = 0; i < scores.get_capacity(); ++i) {
            const uint r = (i / 4) % 2;
            const uint col = (i >> 3)*16 + fn*4 + (i & 3);
            float x = scores[i] * scale_log2;
            if (!interior) {
                const uint dist = (age <= col ? age + cfg.ring_cap : age) - col;
                const bool valid = ring ? dist + t[r] < cfg.window : (!cfg.is_causal || col <= t[r]);
                if (col >= count || !valid) x = -1e35f;
            }
            scores[i] = x;
            hi[r] = max(hi[r], x);
        }
        hi = max(hi, simd_shuffle_xor(hi, 1));
        hi = max(hi, simd_shuffle_xor(hi, 8));
        auto p = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        float2 sum(0.0f);
        #pragma unroll
        for (ushort i = 0; i < scores.get_capacity(); ++i) {
            const uint r = (i / 4) % 2;
            const float e = fast::exp2(scores[i] - hi[r]);
            sum[r] += e;
            p[i] = (bfloat)e;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        if (simd_any(hi.x > row_max.x || hi.y > row_max.y)) {
            const float2 alpha = fast::exp2(row_max - hi);
            denom = fma(alpha, denom, sum);
            row_max = hi;
            #pragma unroll
            for (ushort i = 0; i < out.get_capacity(); ++i) out[i] *= alpha[(i/4)%2];
        } else {
            denom += sum;
        }
        pv.run(p, vt, out);
    }

    const float2 inv = 1.0f / max(denom, 1e-30f);
    const float2 lse = (row_max + fast::log2(max(denom, 1e-30f))) * M_LN2_F;
    #pragma unroll
    for (ushort i = 0; i < out.get_capacity(); i += 4) {
        const uint r = fm + (i & 4) * 2;
        if (pair + r < n) {
            const uint row = split * cfg.n_heads * cfg.blk + qbase + r;
            const uint col = (i >> 3) * 16 + fn * 4;
            float4 val;
            #pragma unroll
            for (ushort e = 0; e < 4; ++e) val[e] = out[i + e];
            *(device float4*)(o_part + row * D + col) = val * inv[(i/4)%2];
            if (col == 0) lse_part[row] = lse[(i/4)%2];
        }
    }
}
#endif

// ----------------------------------------------------------------------------
// 4B. Parameterized Merge SDPA Splits -> att_out [blk, n_heads * head_dim] bf16
// One SIMD group merges each D=128 vector. Supports n_splits <= 16.
// ----------------------------------------------------------------------------
kernel void lamq_df2_sw_sdpa_merge_bf16(
    const device float*     o_part   [[buffer(0)]],
    const device float*     lse_part [[buffer(1)]],
    device bfloat*          out      [[buffer(2)]],
    constant LamqDf2ElemCfg& cfg     [[buffer(3)]], // a=blk, b=n_splits, c=n_heads, d=head_dim
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]]
) {
    const uint blk = cfg.a;
    const uint n_sp = cfg.b;
    const uint n_heads = cfg.c;
    const uint D = cfg.d;
    const uint t = blk_id / n_heads;
    const uint h = blk_id - t * n_heads;
    if (t >= blk || tid >= D/4) return;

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
        acc = fma(((const device float4*)o_part)[row * (D/4) + tid], w[s] * inv_w, acc);
    }
    ((device bfloat4*)out)[blk_id * (D/4) + tid] = bfloat4(acc);
}

// ----------------------------------------------------------------------------
// 5. Parameterized SwiGLU (fused + unfused), Residual Add, and Block Builder
// ----------------------------------------------------------------------------
kernel void lamq_df2_swiglu_bf16(
    const device bfloat*    gu  [[buffer(0)]],
    device bfloat*          out [[buffer(1)]],
    constant LamqDf2ElemCfg& cfg [[buffer(2)]], // a=blk, b=inter
    uint gid [[thread_position_in_grid]]
) {
    const uint inter = cfg.b;
    const uint total = cfg.a * inter;
    if (gid >= total) return;
    const uint t = gid / inter;
    const uint j = gid - t * inter;
    const float g = (float)gu[(ulong)t * (inter * 2u) + j];
    const float u = (float)gu[(ulong)t * (inter * 2u) + inter + j];
    out[gid] = (bfloat)((g / (1.0f + metal::precise::exp(-g))) * u);
}

// Unfused SwiGLU for unfused STQ gate_proj / up_proj (bfloat4-vectorized when inter % 4 == 0).
// Grid: (ceil(blk * (inter/4) / 256), 1, 1), TG: (256, 1, 1).
kernel void lamq_df2_swiglu_split_v4_bf16(
    const device bfloat*    gate_in [[buffer(0)]],
    const device bfloat*    up_in   [[buffer(1)]],
    device bfloat*          out     [[buffer(2)]],
    constant LamqDf2ElemCfg& cfg    [[buffer(3)]], // a=blk, b=inter
    uint gid [[thread_position_in_grid]]
) {
    const uint total4 = (cfg.a * cfg.b) >> 2u;
    if (gid >= total4) return;
    const float4 g = float4(((const device bfloat4*)gate_in)[gid]);
    const float4 u = float4(((const device bfloat4*)up_in)[gid]);
    const float4 s = (g / (float4(1.0f) + metal::precise::exp(-g))) * u;
    ((device bfloat4*)out)[gid] = bfloat4(s);
}

// Vectorized fused SwiGLU (when inter % 4 == 0).
// Grid: (ceil(blk * (inter/4) / 256), 1, 1), TG: (256, 1, 1).
kernel void lamq_df2_swiglu_v4_bf16(
    const device bfloat*    gu  [[buffer(0)]],
    device bfloat*          out [[buffer(1)]],
    constant LamqDf2ElemCfg& cfg [[buffer(2)]], // a=blk, b=inter
    uint gid [[thread_position_in_grid]]
) {
    const uint inter4 = cfg.b >> 2u;
    const uint total4 = cfg.a * inter4;
    if (gid >= total4) return;
    const uint t = gid / inter4;
    const uint j4 = gid - t * inter4;
    const ulong base4 = (ulong)t * (inter4 * 2u);
    const float4 g = float4(((const device bfloat4*)gu)[base4 + j4]);
    const float4 u = float4(((const device bfloat4*)gu)[base4 + inter4 + j4]);
    ((device bfloat4*)out)[gid] = bfloat4((g / (float4(1.0f) + metal::precise::exp(-g))) * u);
}

kernel void lamq_df2_res_add_bf16(
    const device bfloat*    a   [[buffer(0)]],
    const device bfloat*    b   [[buffer(1)]],
    device bfloat*          dst [[buffer(2)]],
    constant LamqDf2ElemCfg& cfg [[buffer(3)]], // a=total_elems
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.a) return;
    dst[gid] = (bfloat)((float)a[gid] + (float)b[gid]);
}

// Build initial block input: x[0] = anchor_emb (or embed_table[anchor_id]), x[1..blk-1] = mask_emb.
// Grid: (ceil(blk * H / 256), 1, 1), TG: (256, 1, 1).
kernel void lamq_df2_init_block_bf16(
    const device bfloat*    anchor_emb  [[buffer(0)]],
    const device bfloat*    embed_table [[buffer(1)]],
    const device int*       gpu_rows    [[buffer(2)]],
    const device bfloat*    mask_emb    [[buffer(3)]],
    device bfloat*          x_out       [[buffer(4)]],
    constant uint*          meta        [[buffer(5)]], // [blk, H, use_gpu_embed, has_gpu_rows, anchor_id]
    uint gid [[thread_position_in_grid]]
) {
    const uint blk = meta[0];
    const uint H = meta[1];
    const uint total = blk * H;
    if (gid >= total) return;
    const uint t = gid / H;
    const uint j = gid - t * H;
    if (t == 0u) {
        if (meta[2] != 0u) {
            int row = (int)meta[4];
            if (meta[3] != 0u) row = gpu_rows[row];
            x_out[gid] = embed_table[(ulong)(uint)row * H + j];
        } else {
            x_out[gid] = anchor_emb[j];
        }
    } else {
        x_out[gid] = mask_emb[j];
    }
}

// ----------------------------------------------------------------------------
// 6. Exact 2-Pass Top-K (K <= 32, default 16) over [gamma, V] Logits
// Handles full vocab (202,048) or shortlist (65,536) with optional
// output_multiplier, final_logit_softcapping, and shortlist ID remap.
// ----------------------------------------------------------------------------
// The eight SIMD groups each select K winners in registers. One barrier
// publishes these sorted runs. The first SIMD group merges eight run heads.
template <uint ITEMS, bool MERGE>
inline void df2_topk_tile(
    const device float* values, const device uint* ids, const device int* remap,
    device float* out, device uint* indices, uint lo, uint hi, uint K,
    uint tid, uint sg, uint lane, threadgroup float* tv, threadgroup uint* ti,
    float mult = 1.0f, float cap = 0.0f, uint base = 0, const device int* extra = nullptr
) {
    float v[ITEMS];
    uint id[ITEMS];
    #pragma unroll
    for (uint i = 0; i < ITEMS; ++i) {
        const uint j = lo + tid + i * 256;
        v[i] = j < hi && !isnan(values[j]) ? values[j] : -INFINITY;
        id[i] = j < hi ? (MERGE ? ids[j] : j) : UINT_MAX;
    }
    for (uint rank = 0; rank < K; ++rank) {
        float best = v[0];
        uint idx = id[0];
        #pragma unroll
        for (uint i = 1; i < ITEMS; ++i) {
            const bool win = v[i] > best || (v[i] == best && id[i] < idx);
            best = win ? v[i] : best;
            idx = win ? id[i] : idx;
        }
        const float score = simd_max(best);
        const uint winner = simd_min(best == score ? idx : UINT_MAX);
        if (lane == 0) {
            tv[rank*8 + sg] = score;
            ti[rank*8 + sg] = winner;
        }
        #pragma unroll
        for (uint i = 0; i < ITEMS; ++i) {
            if (id[i] == winner) {
                v[i] = -INFINITY;
                id[i] = UINT_MAX;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    uint pos = lane;
    for (uint rank = 0; rank < K; ++rank) {
        float value = lane < 8 ? tv[pos] : -INFINITY;
        uint idx = lane < 8 ? ti[pos] : UINT_MAX;
        const float score = simd_max(value);
        const uint winner = simd_min(value == score ? idx : UINT_MAX);
        if (idx == winner) pos += 8;
        if (lane == 0) {
            out[rank] = MERGE ? lamq_df2_postprocess_logit(score, mult, cap) : score;
            uint token = winner;
            if constexpr (MERGE) {
                if (winner != UINT_MAX)
                    token = winner >= base ? uint(extra[winner - base]) : (remap ? uint(remap[winner]) : winner);
            }
            indices[rank] = token;
        }
    }
}

kernel void lamq_df2_topk_part_f32(
    const device float* logits     [[buffer(0)]],
    device uint*        part_ids   [[buffer(1)]],
    device float*       part_vals  [[buffer(2)]],
    constant LamqDf2TopkCfg& cfg   [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint chunk = (cfg.V + cfg.n_parts - 1) / cfg.n_parts;
    const uint lo = tg.x * chunk, hi = min(cfg.V, lo + chunk);
    const device float* row = logits + (ulong)tg.y * cfg.V;
    const ulong dst = ((ulong)tg.y * cfg.n_parts + tg.x) * cfg.K;
    threadgroup float tv[32 * 8];
    threadgroup uint ti[32 * 8];
    if (chunk <= 1024)
        df2_topk_tile<4, false>(row, nullptr, nullptr, part_vals+dst, part_ids+dst,
                                lo, hi, cfg.K, tid, sg, lane, tv, ti);
    else if (chunk <= 1280)
        df2_topk_tile<5, false>(row, nullptr, nullptr, part_vals+dst, part_ids+dst,
                                lo, hi, cfg.K, tid, sg, lane, tv, ti);
    else
        df2_topk_tile<16, false>(row, nullptr, nullptr, part_vals+dst, part_ids+dst,
                                 lo, hi, cfg.K, tid, sg, lane, tv, ti);
}

kernel void lamq_df2_topk_merge_f32(
    const device uint*  part_ids   [[buffer(0)]],
    const device float* part_vals  [[buffer(1)]],
    const device int*   d_ids      [[buffer(2)]],
    device uint*        cand_ids   [[buffer(3)]],
    device float*       unary_vals [[buffer(4)]],
    const device int*   extra_ids  [[buffer(5)]],
    constant LamqDf2TopkCfg& cfg   [[buffer(6)]],
    uint g    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint count = cfg.n_parts * cfg.K, src = g * count;
    threadgroup float tv[32 * 8];
    threadgroup uint ti[32 * 8];
    df2_topk_tile<8, true>(part_vals+src, part_ids+src, cfg.has_d_ids ? d_ids : nullptr,
                           unary_vals+g*cfg.K, cand_ids+g*cfg.K, 0, count, cfg.K,
                           tid, sg, lane, tv, ti, as_type<float>(cfg.out_mult_bits),
                           as_type<float>(cfg.softcap_bits), cfg.base_count, extra_ids);
}

// ----------------------------------------------------------------------------
// 7. Parameterized Rank-R Bilinear Markov Path-Selector Lattice Scoring
// scores[e, p, c] = unary[e, c] + dot(pred[e, p] * h_sel[e], succ[e, c])
// Caches pred[pid, d] * h_sel[e, d] in registers across all K successors (16x
// fewer pred codebook reads!). Supports BF16 (16), Q8_G64 (8), Q4_G64 (4).
// Grid: (gamma, K, 1), TG: (256, 1, 1).
// ----------------------------------------------------------------------------
kernel void lamq_df2_lattice_scores_f32(
    const device bfloat*       h_sel      [[buffer(0)]], // [gamma, R]
    const device int*          cand_ids   [[buffer(1)]], // [gamma, K]
    const device float*        unary_vals [[buffer(2)]], // [gamma, K]
    const device void*         pred_w     [[buffer(3)]],
    const device void*         pred_sc    [[buffer(4)]],
    const device void*         pred_bi    [[buffer(5)]],
    const device void*         succ_w     [[buffer(6)]],
    const device void*         succ_sc    [[buffer(7)]],
    const device void*         succ_bi    [[buffer(8)]],
    device float*              scores_out [[buffer(9)]], // [gamma, K, K]
    constant LamqDf2LatticeCfg& cfg       [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint e = tg_id.x;
    const uint p = tg_id.y;
    const uint K = min(cfg.K, 32u);
    if (e >= cfg.gamma || p >= K || (e == 0u && p > 0u)) return;

    const uint anchor_id = cfg.anchor_id;
    const uint bits = cfg.cb_bits;
    const uint R = cfg.rank;
    const bool sc_f16 = (cfg.flags & 1u) != 0u;
    const uint gpr = R >> 6u;
    const uint wpr_q8 = R >> 2u;
    const uint wpr_q4 = R >> 3u;

    auto deq_elem = [&](const device void* w, const device void* sc, const device void* bi, uint vid, uint d) -> float {
        if (bits == 16u) {
            return (float)((const device bfloat*)w)[(ulong)vid * R + d];
        } else if (bits == 8u) {
            const uint g = d >> 6u;
            const uint word = ((const device uint*)w)[(ulong)vid * wpr_q8 + (d >> 2u)];
            const uint q = (word >> ((d & 3u) * 8u)) & 255u;
            const ulong so = (ulong)vid * gpr + g;
            return (float)(bfloat)((float)q * lamq_df2_read_sb(sc, so, sc_f16) + lamq_df2_read_sb(bi, so, sc_f16));
        } else {
            const uint g = d >> 6u;
            const uint word = ((const device uint*)w)[(ulong)vid * wpr_q4 + (d >> 3u)];
            const uint q = (word >> ((d & 7u) * 4u)) & 15u;
            const ulong so = (ulong)vid * gpr + g;
            return (float)(bfloat)((float)q * lamq_df2_read_sb(sc, so, sc_f16) + lamq_df2_read_sb(bi, so, sc_f16));
        }
    };

    const uint pid = (e == 0u) ? anchor_id : (uint)cand_ids[(ulong)(e - 1u) * K + p];

    // Precompute pred[pid, d] * h_sel[e, d] once into registers (covers R <= 1024).
    float pv_cache[4];
    uint n_reg = 0u;
    if (R <= 1024u) {
        for (uint d = tid; d < R; d += 256u) {
            const float hs = (float)h_sel[(ulong)e * R + d];
            pv_cache[n_reg++] = deq_elem(pred_w, pred_sc, pred_bi, pid, d) * hs;
        }
    }

    threadgroup float red[32][8];
    for (uint c = 0u; c < K; ++c) {
        const uint cid = (uint)cand_ids[(ulong)e * K + c];
        float acc = 0.0f;
        if (R <= 1024u) {
            uint idx = 0u;
            for (uint d = tid; d < R; d += 256u) {
                acc = fma(pv_cache[idx++], deq_elem(succ_w, succ_sc, succ_bi, cid, d), acc);
            }
        } else {
            for (uint d = tid; d < R; d += 256u) {
                const float hs = (float)h_sel[(ulong)e * R + d];
                const float pv = deq_elem(pred_w, pred_sc, pred_bi, pid, d) * hs;
                acc = fma(pv, deq_elem(succ_w, succ_sc, succ_bi, cid, d), acc);
            }
        }
        const float ss = simd_sum(acc);
        if (lane == 0u) red[c][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < K) {
        const uint c = tid;
        const float dot_v = (red[c][0] + red[c][1]) + (red[c][2] + red[c][3]) +
                            (red[c][4] + red[c][5]) + (red[c][6] + red[c][7]);
        const float val = unary_vals[(ulong)e * K + c] + dot_v;
        if (e == 0u) {
            for (uint pr = 0u; pr < K; ++pr) {
                scores_out[(ulong)pr * K + c] = val;
            }
        } else {
            scores_out[((ulong)e * K + p) * K + c] = val;
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Zero-Copy Shortlist Scoring Kernels (Non-NAX Fallbacks: BF16, Q4, ZP16, Q6, Q8, Cert)
// Grid: (ceil(V_short / 8), ceil(T / 4), 1), TG: (128, 1, 1) [4 SGs x 2 rows].
// ----------------------------------------------------------------------------
kernel void lamq_df2_shortlist_score_bf16(
    const device bfloat*         x             [[buffer(0)]], // [T, H]
    const device bfloat*         lm_head_w     [[buffer(1)]], // [V_full, H]
    const device int*            shortlist_ids [[buffer(2)]], // [V_short] (when has_ids != 0)
    device float*                logits_out    [[buffer(3)]], // [T, V_short]
    constant LamqDf2ShortlistCfg& cfg          [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint s0 = tg_id.x * 8u + sg * 2u;
    const uint t0 = tg_id.y * 4u;
    if (s0 >= cfg.V_short || t0 >= cfg.T) return;
    const bool has1 = (s0 + 1u) < cfg.V_short;
    const uint t_cnt = min(4u, cfg.T - t0);
    const uint H = cfg.H;

    const uint r0 = (cfg.has_ids != 0u) ? (uint)shortlist_ids[s0] : s0;
    const uint r1 = has1 ? ((cfg.has_ids != 0u) ? (uint)shortlist_ids[s0 + 1u] : (s0 + 1u)) : r0;
    const device bfloat* w0 = lm_head_w + (ulong)r0 * H;
    const device bfloat* w1 = lm_head_w + (ulong)r1 * H;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint col = 0u; col < H; col += 128u) {
        const uint c = col + lane * 4u;
        if ((H & 3u) == 0u && c + 3u < H) {
            const float4 wv0 = float4(*(const device bfloat4*)(w0 + c));
            const float4 wv1 = has1 ? float4(*(const device bfloat4*)(w1 + c)) : float4(0.0f);
            for (uint dt = 0u; dt < t_cnt; ++dt) {
                const float4 xv = float4(*(const device bfloat4*)(x + (ulong)(t0 + dt) * H + c));
                a0[dt] += dot(wv0, xv);
                if (has1) a1[dt] += dot(wv1, xv);
            }
        } else if (c < H) {
            for (uint j = c; j < min(H, c + 4u); ++j) {
                const float fw0 = (float)w0[j];
                const float fw1 = has1 ? (float)w1[j] : 0.0f;
                for (uint dt = 0u; dt < t_cnt; ++dt) {
                    const float fx = (float)x[(ulong)(t0 + dt) * H + j];
                    a0[dt] = fma(fw0, fx, a0[dt]);
                    if (has1) a1[dt] = fma(fw1, fx, a1[dt]);
                }
            }
        }
    }

    for (uint dt = 0u; dt < t_cnt; ++dt) {
        const float v0 = simd_sum(a0[dt]);
        const float v1 = has1 ? simd_sum(a1[dt]) : 0.0f;
        if (lane == 0u) {
            logits_out[(ulong)(t0 + dt) * cfg.out_stride + cfg.out_col_offset + s0] =
                lamq_df2_postprocess_logit(v0, cfg.out_mult, cfg.softcap);
            if (has1) {
                logits_out[(ulong)(t0 + dt) * cfg.out_stride + cfg.out_col_offset + s0 + 1u] =
                    lamq_df2_postprocess_logit(v1, cfg.out_mult, cfg.softcap);
            }
        }
    }
}

kernel void lamq_df2_shortlist_score_q4_g64(
    const device bfloat*         x             [[buffer(0)]], // [T, H]
    const device uint*           wq            [[buffer(1)]], // [V_full, H / 8]
    const device void*           scales        [[buffer(2)]], // [V_full, H / 64] bf16|f16
    const device void*           biases        [[buffer(3)]], // [V_full, H / 64] bf16|f16
    const device int*            shortlist_ids [[buffer(4)]], // [V_short] (when has_ids != 0)
    device float*                logits_out    [[buffer(5)]], // [T, V_short]
    constant LamqDf2ShortlistCfg& cfg          [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint s0 = tg_id.x * 8u + sg * 2u;
    const uint t0 = tg_id.y * 4u;
    if (s0 >= cfg.V_short || t0 >= cfg.T) return;
    const bool has1 = (s0 + 1u) < cfg.V_short;
    const bool sc_f16 = (cfg.flags & 1u) != 0u;
    const uint t_cnt = min(4u, cfg.T - t0);
    const uint H = cfg.H;
    const uint wpr = H >> 3u;
    const uint gpr = H >> 6u;

    const uint r0 = (cfg.has_ids != 0u) ? (uint)shortlist_ids[s0] : s0;
    const uint r1 = has1 ? ((cfg.has_ids != 0u) ? (uint)shortlist_ids[s0 + 1u] : (s0 + 1u)) : r0;
    const device uint* wp0 = wq + (ulong)r0 * wpr;
    const device uint* wp1 = wq + (ulong)r1 * wpr;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint col = 0u; col < H; col += 256u) {
        const uint c = col + lane * 8u;
        if (c < H) {
            const uint g = c >> 6u;
            const uint wi = c >> 3u;
            const uint p0 = wp0[wi];
            const float scv0 = lamq_df2_read_sb(scales, (ulong)r0 * gpr + g, sc_f16);
            const float biv0 = lamq_df2_read_sb(biases, (ulong)r0 * gpr + g, sc_f16);
            const float4 q0a = float4((float)(p0 & 15u), (float)((p0 >> 4u) & 15u),
                                      (float)((p0 >> 8u) & 15u), (float)((p0 >> 12u) & 15u));
            const float4 q0b = float4((float)((p0 >> 16u) & 15u), (float)((p0 >> 20u) & 15u),
                                      (float)((p0 >> 24u) & 15u), (float)(p0 >> 28u));
            float4 q1a = float4(0.0f), q1b = float4(0.0f);
            float scv1 = 0.0f, biv1 = 0.0f;
            if (has1) {
                const uint p1 = wp1[wi];
                scv1 = lamq_df2_read_sb(scales, (ulong)r1 * gpr + g, sc_f16);
                biv1 = lamq_df2_read_sb(biases, (ulong)r1 * gpr + g, sc_f16);
                q1a = float4((float)(p1 & 15u), (float)((p1 >> 4u) & 15u),
                             (float)((p1 >> 8u) & 15u), (float)((p1 >> 12u) & 15u));
                q1b = float4((float)((p1 >> 16u) & 15u), (float)((p1 >> 20u) & 15u),
                             (float)((p1 >> 24u) & 15u), (float)(p1 >> 28u));
            }
            for (uint dt = 0u; dt < t_cnt; ++dt) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)(t0 + dt) * H + c);
                const float4 xa = float4(xp[0]);
                const float4 xb = float4(xp[1]);
                const float4 xs = xa + xb;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[dt] += fma(dot(q0a, xa) + dot(q0b, xb), scv0, xsum * biv0);
                if (has1) a1[dt] += fma(dot(q1a, xa) + dot(q1b, xb), scv1, xsum * biv1);
            }
        }
    }

    for (uint dt = 0u; dt < t_cnt; ++dt) {
        const float v0 = simd_sum(a0[dt]);
        const float v1 = has1 ? simd_sum(a1[dt]) : 0.0f;
        if (lane == 0u) {
            logits_out[(ulong)(t0 + dt) * cfg.out_stride + cfg.out_col_offset + s0] =
                lamq_df2_postprocess_logit(v0, cfg.out_mult, cfg.softcap);
            if (has1) {
                logits_out[(ulong)(t0 + dt) * cfg.out_stride + cfg.out_col_offset + s0 + 1u] =
                    lamq_df2_postprocess_logit(v1, cfg.out_mult, cfg.softcap);
            }
        }
    }
}

// Non-NAX GEMV fallback for ZP16 and F16-scale Q4_G64 trunk linears (small T or small M).
// Grid: (ceil(M / 8), ceil(T / 4), 1), TG: (128, 1, 1).
kernel void lamq_df2_zp16_gemv_bf16(
    const device bfloat*    x         [[buffer(0)]],
    const device uint*      wq        [[buffer(1)]],
    const device ushort*    packed_sb [[buffer(2)]],
    const device uint*      zp_lut    [[buffer(3)]],
    device bfloat*          y         [[buffer(4)]],
    constant LamqDf2LinearCfg& cfg    [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    threadgroup uint tg_lut[256];
    for (uint i = tid; i < 256u; i += 128u) tg_lut[i] = zp_lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id.x * 8u + sg * 2u;
    const uint t0 = tg_id.y * 4u;
    if (r0 >= cfg.M || t0 >= cfg.T) return;
    const bool has1 = (r0 + 1u) < cfg.M;
    const uint t_cnt = min(4u, cfg.T - t0);
    const uint K = cfg.K;
    const uint wpr = K >> 3u;
    const uint gpr = K >> 6u;
    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device ushort* sb0 = packed_sb + (ulong)r0 * gpr;
    const device ushort* sb1 = has1 ? (sb0 + gpr) : sb0;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = 0u; col < K; col += 256u) {
        const uint c = col + lane * 8u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = c >> 3u;
            float s0 = 0.0f, b0 = 0.0f;
            if ((lane & 7u) == 0u) lamq_df2_zp16_unpack((uint)sb0[g], tg_lut, s0, b0);
            s0 = simd_shuffle(s0, lane & ~7u);
            b0 = simd_shuffle(b0, lane & ~7u);
            const uint p0 = w0[wi];
            const float4 q0a = float4((float)(p0 & 15u), (float)((p0 >> 4u) & 15u),
                                      (float)((p0 >> 8u) & 15u), (float)((p0 >> 12u) & 15u));
            const float4 q0b = float4((float)((p0 >> 16u) & 15u), (float)((p0 >> 20u) & 15u),
                                      (float)((p0 >> 24u) & 15u), (float)(p0 >> 28u));
            float s1 = 0.0f, b1 = 0.0f;
            float4 q1a = float4(0.0f), q1b = float4(0.0f);
            if (has1) {
                if ((lane & 7u) == 0u) lamq_df2_zp16_unpack((uint)sb1[g], tg_lut, s1, b1);
                s1 = simd_shuffle(s1, lane & ~7u);
                b1 = simd_shuffle(b1, lane & ~7u);
                const uint p1 = w1[wi];
                q1a = float4((float)(p1 & 15u), (float)((p1 >> 4u) & 15u),
                             (float)((p1 >> 8u) & 15u), (float)((p1 >> 12u) & 15u));
                q1b = float4((float)((p1 >> 16u) & 15u), (float)((p1 >> 20u) & 15u),
                             (float)((p1 >> 24u) & 15u), (float)(p1 >> 28u));
            }
            for (uint dt = 0u; dt < t_cnt; ++dt) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)(t0 + dt) * K + c);
                const float4 xa = float4(xp[0]), xb = float4(xp[1]);
                const float4 xs = xa + xb;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[dt] += fma(dot(q0a, xa) + dot(q0b, xb), s0, xsum * b0);
                if (has1) a1[dt] += fma(dot(q1a, xa) + dot(q1b, xb), s1, xsum * b1);
            }
        }
    }
    for (uint dt = 0u; dt < t_cnt; ++dt) {
        const float v0 = simd_sum(a0[dt]);
        const float v1 = has1 ? simd_sum(a1[dt]) : 0.0f;
        if (lane == 0u) {
            y[(ulong)(t0 + dt) * cfg.M + r0] = (bfloat)v0;
            if (has1) y[(ulong)(t0 + dt) * cfg.M + r0 + 1u] = (bfloat)v1;
        }
    }
}

// Q4 GEMV supports BF16 or F16 scales and biases.
// Grid: (ceil(M / 8), ceil(T / 4), 1), TG: (128, 1, 1).
kernel void lamq_df2_q4_gemv_bf16(
    const device bfloat*    x      [[buffer(0)]],
    const device uint*      wq     [[buffer(1)]],
    const device void*      scales [[buffer(2)]],
    const device void*      biases [[buffer(3)]],
    device bfloat*          y      [[buffer(4)]],
    constant LamqDf2LinearCfg& cfg [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint r0 = tg_id.x * 8u + sg * 2u;
    const uint t0 = tg_id.y * 4u;
    if (r0 >= cfg.M || t0 >= cfg.T) return;
    const bool has1 = (r0 + 1u) < cfg.M;
    const bool sc_f16 = (cfg.flags & 1u) != 0u;
    const uint t_cnt = min(4u, cfg.T - t0);
    const uint K = cfg.K;
    const uint wpr = K >> 3u;
    const uint gpr = K >> 6u;
    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = 0u; col < K; col += 256u) {
        const uint c = col + lane * 8u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = c >> 3u;
            const float s0 = lamq_df2_read_sb(scales, (ulong)r0 * gpr + g, sc_f16);
            const float b0 = lamq_df2_read_sb(biases, (ulong)r0 * gpr + g, sc_f16);
            const uint p0 = w0[wi];
            const float4 q0a = float4((float)(p0 & 15u), (float)((p0 >> 4u) & 15u),
                                      (float)((p0 >> 8u) & 15u), (float)((p0 >> 12u) & 15u));
            const float4 q0b = float4((float)((p0 >> 16u) & 15u), (float)((p0 >> 20u) & 15u),
                                      (float)((p0 >> 24u) & 15u), (float)(p0 >> 28u));
            float s1 = 0.0f, b1 = 0.0f;
            float4 q1a = float4(0.0f), q1b = float4(0.0f);
            if (has1) {
                s1 = lamq_df2_read_sb(scales, (ulong)(r0 + 1u) * gpr + g, sc_f16);
                b1 = lamq_df2_read_sb(biases, (ulong)(r0 + 1u) * gpr + g, sc_f16);
                const uint p1 = w1[wi];
                q1a = float4((float)(p1 & 15u), (float)((p1 >> 4u) & 15u),
                             (float)((p1 >> 8u) & 15u), (float)((p1 >> 12u) & 15u));
                q1b = float4((float)((p1 >> 16u) & 15u), (float)((p1 >> 20u) & 15u),
                             (float)((p1 >> 24u) & 15u), (float)(p1 >> 28u));
            }
            for (uint dt = 0u; dt < t_cnt; ++dt) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)(t0 + dt) * K + c);
                const float4 xa = float4(xp[0]), xb = float4(xp[1]);
                const float4 xs = xa + xb;
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[dt] += fma(dot(q0a, xa) + dot(q0b, xb), s0, xsum * b0);
                if (has1) a1[dt] += fma(dot(q1a, xa) + dot(q1b, xb), s1, xsum * b1);
            }
        }
    }
    for (uint dt = 0u; dt < t_cnt; ++dt) {
        const float v0 = simd_sum(a0[dt]);
        const float v1 = has1 ? simd_sum(a1[dt]) : 0.0f;
        if (lane == 0u) {
            y[(ulong)(t0 + dt) * cfg.M + r0] = (bfloat)v0;
            if (has1) y[(ulong)(t0 + dt) * cfg.M + r0 + 1u] = (bfloat)v1;
        }
    }
}

// BF16 tails and Q6/Q8 short batches. Each SIMD group shares a weight row across four tokens.
kernel void lamq_df2_small_gemv_bf16(
    const device bfloat* x       [[buffer(0)]],
    const device void*   weights [[buffer(1)]],
    const device void*   scales  [[buffer(2)]],
    const device void*   biases  [[buffer(3)]],
    device bfloat*       y       [[buffer(4)]],
    constant LamqDf2LinearCfg& cfg [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tg.x * 4u + sg;
    const uint t0 = tg.y * 4u;
    const uint bits = cfg.flags >> 8u;
    if (m >= cfg.M || t0 >= cfg.T) return;
    const uint count = min(4u, cfg.T - t0);
    float acc[4] = {0, 0, 0, 0};
    for (uint k = lane; k < cfg.K; k += 32u) {
        const ulong i = (ulong)m * cfg.K + k;
        float w;
        if (bits == 16u) {
            w = float(((const device bfloat*)weights)[i]);
        } else {
            const device uchar* bytes = (const device uchar*)weights;
            uint code;
            if (bits == 8u) {
                code = bytes[i];
            } else {
                const ulong j = (i * 6u) >> 3u;
                const uint shift = (k & 3u) * 2u;
                const uint word = uint(bytes[j]) | ((shift == 2u || shift == 4u) ? (uint(bytes[j+1]) << 8u) : 0u);
                code = (word >> ((k * 6u) & 7u)) & 63u;
            }
            const bool f16 = (cfg.flags & 1u) != 0u;
            w = fma(float(code), lamq_df2_read_sb(scales, i >> 6u, f16), lamq_df2_read_sb(biases, i >> 6u, f16));
        }
        for (uint dt = 0; dt < count; ++dt) {
            acc[dt] = fma(w, float(x[(ulong)(t0 + dt) * cfg.K + k]), acc[dt]);
        }
    }
    for (uint dt = 0; dt < count; ++dt) {
        const float sum = simd_sum(acc[dt]);
        if (lane == 0) y[(ulong)(t0 + dt) * cfg.M + m] = bfloat(sum);
    }
}

// Unfused, non-vector-aligned intermediate widths.
kernel void lamq_df2_swiglu_split_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up   [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant LamqDf2ElemCfg& cfg [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < cfg.a * cfg.b) {
        const float g = float(gate[gid]);
        out[gid] = bfloat((g / (1.0f + metal::precise::exp(-g))) * float(up[gid]));
    }
}

inline float4 df2_hadamard(float4 v, uint lane) {
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        const float4 p = simd_shuffle_xor(v, (ushort)s);
        v = (lane & s) ? (p - v) : (v + p);
    }
    return v * 0.08838834764831845f;
}

// Optional Cert LUT input signs and block rotation. Each SIMD group covers 128 inputs.
kernel void lamq_df2_cert_input_f16(
    const device bfloat* x [[buffer(0)]],
    const device float* signs [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant LamqDf2LinearCfg& cfg [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint col = tg.x * 128u + lane * 4u;
    if (col >= cfg.K || tg.y >= cfg.T) return;
    ulong i = (ulong)tg.y * cfg.K + col;
    float4 v = float4(*(const device bfloat4*)(x + i));
    if (cfg.flags & 1u) v *= *(const device float4*)(signs + col);
    if (cfg.flags & 2u) v = df2_hadamard(v, lane);
    *(device half4*)(out + i) = half4(v);
}

// ============================================================================
// 9. Pipelined 64-column NAX. Each thread fetches half a group from one
// weight row. Issue all device loads for g+1 before running g. Both 32-wide
// K steps reuse the same SRAM tile. Padding rows alias row zero until store.
// ============================================================================
#if __METAL_VERSION__ >= 400

// PAIR1 3-bit: decode two consecutive K tiles per NAX instruction. Each
// lane fetches one word per circular half and borrows its predecessor
// via shuffle. The four K splits publish all rows with a single barrier.
inline half2 df2_pair1_3bit(uint bits) {
    const uint p = (bits & 0xffffu) * 0xF75D60FFu;
    const half2 a = as_type<half2>(p & 0x8E6E8F9Au);
    const half2 b = as_type<half2>(rotate(p, 19u) & 0x8E258FFEu);
    return half2(a.x + a.y, b.x + b.y);
}

kernel void lamq_df2_stq_nax_3bit_bf16(
    const device half4* x [[buffer(0)]],
    const device uint* trellis [[buffer(1)]],
    const device void* svh [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant uint* cfg [[buffer(4)]], // T, din, dout, IT, OP, flags
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint S = 4;
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.get_left_input_cooperative_tensor<half, half, float>());
    using right_t = decltype(op.get_right_input_cooperative_tensor<half, half, float>());
    auto acc = op.get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (uint i = 0; i < 16; ++i) acc[i] = 0;

    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    const uint word = fm * 3 + min(fn, 2u);
    const uint sh = ((fn + 1) & 3) * 8;
    const uint pm = fn ? fm : (fm+7) & 7;
    const uint pn = fn ? min(fn-1, 1u) : 2;
    const ushort prev = ((pm & 4) << 2) | ((pm & 3) << 1) | ((pn & 2) << 2) | (pn & 1);
    const uint q = sg & 3, sp = sg / 4;
    const uint n = cfg[3] / S, start = n * sp;
    const device uint* wp = trellis + ((tg*4 + q)*cfg[3] + start)*48 + word;
    const device half4* xp = x + start*64 + lane*2;
    for (uint i = 0; i < n; i += 2, wp += 96, xp += 128) {
        left_t a;
        right_t b;
        #pragma unroll
        for (uint t = 0; t < 2; ++t) {
            const half4 x0 = xp[64*t], x1 = xp[64*t+1];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                a[8*t+j] = x0[j];
                a[8*t+j+4] = x1[j];
            }
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const uint last = wp[48*t + 24*h];
                const uint prior = simd_shuffle(last, prev);
                const uint lo = (last >> sh) | ((prior << 1) << (31-sh));
                const uint hi = (lo >> 12) | ((prior >> sh) << 20);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const half2 pair = df2_pair1_3bit((j < 2 ? hi : lo) >> (j & 1 ? 0 : 6));
                    const uint offset = t*16 + h*8 + j*2;
                    b[offset] = pair.x;
                    b[offset+1] = pair.y;
                }
            }
        }
        op.run(a, b, acc);
    }
    threadgroup float4 partial[S * 512];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j & 1)*8, col = q*8 + fn + (j >> 1)*4;
        partial[sp*512 + row*32 + col] = float4(acc[4*j], acc[4*j+1], acc[4*j+2], acc[4*j+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = tg*32 + lane;
    const float4 scale = cfg[5] & 2 ? ((const device float4*)svh)[col] :
                                      float4(((const device half4*)svh)[col]);
    for (uint row = sg; row < cfg[0]; row += 4*S) {
        float4 v = partial[row*32 + lane];
        #pragma unroll
        for (uint i = 1; i < S; ++i) v += partial[i*512 + row*32 + lane];
        out[row*(cfg[2]/4) + col] = bfloat4(df2_hadamard(v, lane) * (4096.0f * scale));
    }
}


template <uint BITS, int BM, typename OutT, bool SHORT, typename Scale = bfloat>
inline void df2_nax_bn64(
    const device bfloat* X, const device void* weights, const device void* scales,
    const device void* biases, const device int* ids, device OutT* Y,
    uint T, uint M, uint K, bool gather, float mult, float cap, uint2 tg, uint tid,
    threadgroup bfloat tw[2][64 * 64], threadgroup bfloat tx[2][BM * 64],
    threadgroup uint* lut = nullptr, uint stride = 0, uint offset = 0
) {
    constexpr uint bits = BITS == 17 ? 4 : BITS;
    const uint m0 = tg.x * 64, t0 = tg.y * BM, groups = K / 64;
    if (m0 >= M || t0 >= T || !groups) return;

    const uint out_row = min(m0 + tid / 2, M - 1);
    const uint row = SHORT && gather ? uint(ids[out_row]) : out_row;
    const ulong base = ulong(row) * groups;
    const device uint* wp = (const device uint*)weights + (2 * base + tid % 2) * bits;
    using xv_t = conditional_t<BM == 16, uint4, uint2>;
    constexpr uint xstride = 128 / BM;
    const uint xt = min(t0 + tid / xstride, T - 1);
    const device xv_t* xp = (const device xv_t*)X + ulong(xt)*groups*xstride + tid % xstride;
    if constexpr (BITS == 17) {
        lut[tid] = ((const device uint*)biases)[tid];
        lut[tid + 128] = ((const device uint*)biases)[tid + 128];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    using xe = extents<int, 32, BM>;
    using we = extents<int, 32, 64>;
    using xtile = tensor<threadgroup bfloat, xe, tensor_inline>;
    using wtile = tensor<threadgroup bfloat, we, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<xtile, wtile, float>();
    #pragma unroll
    for (ushort i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    struct Tile {
        xv_t x;
        uint w[bits];
        float scale, bias;
        ushort sb;
    };
    auto fetch = [&](uint g) {
        Tile tile;
        const device uint* p = wp + g * (2 * bits);
        if constexpr (bits == 6) {
            #pragma unroll
            for (uint i = 0; i < 3; ++i) {
                uint2 v = ((const device uint2*)p)[i];
                tile.w[2*i] = v.x;
                tile.w[2*i+1] = v.y;
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < bits / 4; ++i) {
                uint4 v = ((const device uint4*)p)[i];
                #pragma unroll
                for (uint j = 0; j < 4; ++j) tile.w[4*i+j] = v[j];
            }
        }
        if constexpr (BITS == 17) {
            tile.sb = ((const device ushort*)scales)[base + g];
        } else if constexpr (bits != 16) {
            tile.scale = (float)((const device Scale*)scales)[base + g];
            tile.bias = (float)((const device Scale*)biases)[base + g];
        }
        tile.x = xp[g*xstride];
        return tile;
    };
    auto unpack = [&](Tile tile, uint buf) {
        ((threadgroup xv_t*)tx[buf])[tid] = tile.x;
        threadgroup bfloat4* dst = (threadgroup bfloat4*)tw[buf] + tid * 8;
        if constexpr (BITS == 17)
            lamq_df2_zp16_unpack(tile.sb, lut, tile.scale, tile.bias);
        if constexpr (bits == 16) {
            #pragma unroll
            for (uint i = 0; i < 8; ++i)
                dst[i] = as_type<bfloat4>(uint2(tile.w[2*i], tile.w[2*i+1]));
        } else if constexpr (bits == 6) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                float4 q[4];
                lamq_df2_unpack_q6_16(tile.w[j*3], tile.w[j*3+1], tile.w[j*3+2], q[0], q[1], q[2], q[3]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    dst[4*j+i] = bfloat4(fma(q[i], tile.scale, tile.bias));
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                float4 q;
                if constexpr (bits == 4) {
                    ushort w = ushort(tile.w[i/2] >> ((i%2)*16));
                    q = float4((ushort4(w) >> ushort4(0, 4, 8, 12)) & 15);
                } else {
                    q = float4(as_type<uchar4>(tile.w[i]));
                }
                dst[i] = bfloat4(fma(q, tile.scale, tile.bias));
            }
        }
    };
    auto mac = [&](uint buf) {
        const array<int64_t, 2> stride{1, 64};
        #pragma unroll
        for (uint j = 0; j < 64; j += 32) {
            xtile a(tx[buf] + j, xe(), stride);
            wtile b(tw[buf] + j, we(), stride);
            op.run(a, b, D);
        }
    };
    unpack(fetch(0), 0);
    for (uint g = 1; g < groups; ++g) {
        Tile tile = fetch(g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mac((g-1) & 1);
        unpack(tile, g & 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mac((groups-1) & 1);

    #pragma unroll
    for (ushort i = 0; i < D.get_capacity(); ++i) {
        if (!D.is_valid_element(i)) continue;
        auto idx = D.get_multidimensional_index(i);
        uint col = m0 + idx[0], tok = t0 + idx[1];
        if (tok < T && col < M) {
            float val = D[i];
            if constexpr (SHORT) val = lamq_df2_postprocess_logit(val, mult, cap);
            Y[ulong(tok) * (SHORT ? stride : M) + offset + col] = (OutT)val;
        }
    }
}


// Swizzle the 64-feature activation groups once so each Q4 row contributes
// a contiguous uint2 per lane to a register-resident NAX operand.
kernel void lamq_df2_pack_q4_x(
    const device bfloat4* X [[buffer(0)]],
    device bfloat4* packed [[buffer(1)]],
    constant LamqDf2LinearCfg& cfg [[buffer(2)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint l = tid % 32, k = tid / 32;
    const uint row = ((l >> 2) & 4) | ((l >> 1) & 3);
    const uint col = ((l >> 2) & 2) | (l & 1);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        const uint t = row + j * 8;
        packed[(g*128+tid)*2+j] = t < cfg.T
            ? X[t*(cfg.K/4) + g*16 + col*4 + k] : bfloat4(0);
    }
}

// Four adjacent K groups per threadgroup, one group per SIMD, coalesce
// the full 128-byte DRAM line. The only barrier reduces the four partials.
template <typename Scale, bool ZP, typename Out>
inline void df2_nax_q4_register(
    const device bfloat4* X, const device uint2* W, const device void* scales,
    const device void* biases, const device int* ids, device Out* Y,
    uint T, uint M, uint K, bool tiled, uint tg, uint sp, uint L, threadgroup float4* sum,
    threadgroup uint* lut, uint stride, uint offset
) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using Left = decltype(op.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using Right = decltype(op.get_right_input_cooperative_tensor<bfloat, bfloat, float>());
    auto acc = op.get_destination_cooperative_tensor<Left, Right, float>();
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) acc[i] = 0;
    const uint m0 = tg*32;
    const uint fm = ((L >> 2) & 4) | ((L >> 1) & 3);
    const uint fn = ((L >> 2) & 2) | (L & 1);
    const uint groups = K / 64;
    uint base[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint r = min(m0 + fm + j * 8, M-1);
        base[j] = (ids ? uint(ids[r]) : r) * groups;
    }
    if constexpr (ZP) {
        const uint tid = sp*32+L;
        lut[tid] = ((const device uint*)biases)[tid];
        lut[tid+128] = ((const device uint*)biases)[tid+128];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint g = sp; g < groups; g += 4) {
        uint2 words[4];
        const uint tile = tg * groups + g;
        if (tiled) {
            const device uint4* src = (const device uint4*)W + tile*64 + fm*4 + fn;
            uint4 w0 = src[0], w1 = src[32];
            words[0] = w0.xy; words[1] = w0.zw;
            words[2] = w1.xy; words[3] = w1.zw;
        } else {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) words[j] = W[(base[j]+g)*4 + fn];
        }
        float s, bias;
        const uint sb = tiled ? tile*32 + fm + fn*8 : base[fn]+g;
        if constexpr (ZP) {
            lamq_df2_zp16_unpack(((const device ushort*)scales)[sb], lut, s, bias);
        } else {
            s = (float)((const device Scale*)scales)[sb];
            bias = (float)((const device Scale*)biases)[sb];
        }
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            #pragma unroll
            for (uint k = 0; k < 2; ++k) {
                const device bfloat4* xp = X + (g*128+(sub*2+k)*32+L)*2;
                bfloat4 a0 = xp[0], a1 = xp[1];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    a[k*8+i] = a0[i];
                    a[k*8+i+4] = a1[i];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const ushort owner = (L & ~9u) | (j & 1u) | ((j & 2u) << 2u);
                const float scale = simd_shuffle(s, owner);
                const float off = simd_shuffle(bias, owner);
                #pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    ushort u = ushort(words[j][sub] >> (k*16));
                    const float4 q = float4((ushort4(u) >> ushort4(0, 4, 8, 12)) & 15);
                    const bfloat4 v = bfloat4(fma(q, scale, off));
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) b[16*k + j*4 + i] = v[i];
                }
            }
            op.run(a, b, acc);
        }
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j)
        sum[sp*128 + L*4 + j] = float4(acc[4*j], acc[4*j+1], acc[4*j+2], acc[4*j+3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sp) return;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j%2)*8, col = m0 + fn*4 + (j/2)*16;
        if (row >= T) continue;
        float4 v = sum[L*4+j];
        #pragma unroll
        for (uint i = 1; i < 4; ++i) v += sum[i*128+L*4+j];
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (col+i < M) Y[row*stride+offset+col+i] = (Out)v[i];
    }
}

#define DEF_DF2_REG_Q4(NAME, OUT, ZP) \
kernel void NAME( \
    const device bfloat4* X [[buffer(0)]], const device uint2* W [[buffer(1)]], \
    const device void* scales [[buffer(2)]], const device void* biases [[buffer(3)]], \
    const device int* ids [[buffer(4)]], device OUT* Y [[buffer(5)]], \
    constant LamqDf2RegCfg& cfg [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sp [[simdgroup_index_in_threadgroup]], uint L [[thread_index_in_simdgroup]] \
) { \
    threadgroup float4 sum[512]; \
    threadgroup uint lut[ZP ? 256 : 1]; \
    const device int* map = cfg.flags & 2 ? ids : nullptr; \
    if (cfg.flags & 1) \
        df2_nax_q4_register<half, ZP>(X,W,scales,biases,map,Y,cfg.T,cfg.M,cfg.K,cfg.flags & 4,tg,sp,L,sum,lut,cfg.out_stride,cfg.out_col_offset); \
    else \
        df2_nax_q4_register<bfloat, ZP>(X,W,scales,biases,map,Y,cfg.T,cfg.M,cfg.K,cfg.flags & 4,tg,sp,L,sum,lut,cfg.out_stride,cfg.out_col_offset); \
}

DEF_DF2_REG_Q4(lamq_df2_q4_reg_bf16, bfloat, false)
DEF_DF2_REG_Q4(lamq_df2_zp16_reg_bf16, bfloat, true)
DEF_DF2_REG_Q4(lamq_df2_q4_reg_f32, float, false)
DEF_DF2_REG_Q4(lamq_df2_zp16_reg_f32, float, true)

// Reorder affine Cert4p1 once at bind time. One lane holds four 16-code
// 5-bit strips as two uint4s + one uint2, plus one scale-bias pair per row (11 uints/lane).
kernel void lamq_df2_pack_cert4(
    device const uint* hi [[buffer(0)]], device const uint* lo [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device const uint* ids [[buffer(4)]], device uint* packed [[buffer(5)]],
    constant uint2& cfg [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    device uint* dst = packed + (tile.x * cfg.x + tile.y) * (11 * 32);
    uint4 a, b;
    uint hi3[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint row = tile.x * 32 + fm + j * 8;
        uint group = (cfg.y ? ids[row] : row) * cfg.x + tile.y;
        if (fn == j) dst[320 + lane] = uint(scales[group]) | (uint(biases[group]) << 16);
        uint block = group * 2 + fn / 2;
        device const uint* p = hi + 4 * block;
        uint4 v;
        #pragma unroll
        for (uint sub = 0; sub < 4; ++sub) {
            const uint r = (fn & 1) * 4 + sub;
            const uint w16 = p[r >> 1] >> ((r & 1) * 16);
            uint4 q = (uint4(w16) >> uint4(0, 4, 8, 12)) & 15u;
            q = (q << 1u) | ((uint4(lo[block] >> (r * 4)) >> uint4(0, 1, 2, 3)) & 1u);
            v[sub] = q[0] | (q[1] << 5) | (q[2] << 10) | (q[3] << 15);
        }
        a[j] = v[0] | (v[1] << 20);
        b[j] = (v[1] >> 12) | (v[2] << 8) | (v[3] << 28);
        hi3[j] = v[3] >> 4;
    }
    ((device uint4*)dst)[lane] = a;
    ((device uint4*)dst)[32 + lane] = b;
    ((device uint2*)(dst + 256))[lane] = uint2(hi3[0] | (hi3[1] << 16), hi3[2] | (hi3[3] << 16));
}

// Four independent SIMD groups per BN=128 tile share L1-cached swizzled X (Cert4p1 register-ordered).
kernel void lamq_df2_cert4_reg_f32(
    device const bfloat4* x [[buffer(0)]], device const uint4* packed [[buffer(1)]],
    device float* y [[buffer(2)]], constant LamqDf2ShortlistCfg& cfg [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    const uint m = tg*4 + sg;
    if (m * 32u >= cfg.V_short) return;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using right_t = decltype(op.get_right_input_cooperative_tensor<bfloat, bfloat, float>());
    auto acc = op.get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) acc[i] = 0;
    const uint groups = cfg.H/64;
    for (uint g = 0; g < groups; ++g) {
        device const uint4* src = packed + (m*groups + g)*88;
        const uint4 a = src[lane], b = src[32+lane];
        const uint2 c = ((device const uint2*)(src+64))[lane];
        const uint sb = ((device const uint*)(src+80))[lane];
        const float2 meta = cfg.flags & 2 ? float2(as_type<half2>(sb)) : float2(as_type<bfloat2>(sb));
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            left_t lhs;
            right_t rhs;
            #pragma unroll
            for (uint k = 0; k < 2; ++k) {
                device const bfloat4* xp = x + (g*128+(sub*2+k)*32+lane)*2;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    lhs[k*8+i] = xp[0][i];
                    lhs[k*8+i+4] = xp[1][i];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const ushort owner = (lane & ~9u) | (j & 1u) | ((j & 2u) << 2u);
                const float2 scale = simd_shuffle(meta, owner);
                const uint cj = (j < 2u ? c.x : c.y) >> ((j & 1u) * 16u);
                const uint v0 = sub ? (b[j] >> 8u) : a[j];
                const uint v1 = sub ? ((b[j] >> 28u) | (cj << 4u)) : ((a[j] >> 20u) | (b[j] << 12u));
                #pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    const float4 q = float4((uint4(k ? v1 : v0) >> uint4(0, 5, 10, 15)) & 31u);
                    const bfloat4 v = bfloat4(fma(q, scale.x, scale.y));
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) rhs[k*16+j*4+i] = v[i];
                }
            }
            op.run(lhs, rhs, acc);
        }
    }
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j%2)*8, col = m*32 + fn*4 + (j/2)*16;
        if (row >= cfg.T) continue;
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (col + i < cfg.V_short) y[ulong(row)*cfg.out_stride+cfg.out_col_offset+col+i] = acc[j*4+i];
    }
}

// Zero-SRAM register-direct NAX for row-major affine Cert4p1 (OOV tail + full fallback).
// Grid: (ceil(V_short / 128), 1, 1), TG: (128, 1, 1). Reuses lamq_df2_pack_q4_x input.
kernel void lamq_df2_cert4_full_reg_f32(
    device const bfloat4* x       [[buffer(0)]],
    device const uint*    high    [[buffer(1)]],
    device const uint*    low     [[buffer(2)]],
    device const void*    scales  [[buffer(3)]],
    device const void*    biases  [[buffer(4)]],
    device const int*     ids     [[buffer(5)]],
    device float*         y       [[buffer(6)]],
    constant LamqDf2ShortlistCfg& cfg [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    const uint m = tg*4 + sg;
    if (m * 32u >= cfg.V_short) return;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using right_t = decltype(op.get_right_input_cooperative_tensor<bfloat, bfloat, float>());
    auto acc = op.get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) acc[i] = 0;

    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    const uint groups = cfg.H / 64u;
    const bool sc_f16 = (cfg.flags & 2u) != 0u;
    const uint hi_off = (fn & 1u) * 2u;
    const uint b_off = fn >> 1u;
    const uint r_base = (fn & 1u) * 4u;

    ulong row_base[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint out_r = min(m*32u + fm + j*8u, cfg.V_short - 1u);
        const uint phys_r = cfg.has_ids ? uint(ids[out_r]) : out_r;
        row_base[j] = ulong(phys_r) * groups;
    }

    for (uint g = 0; g < groups; ++g) {
        const ulong mg = row_base[fn] + g;
        const float s_own = lamq_df2_read_sb(scales, mg, sc_f16);
        const float b_own = lamq_df2_read_sb(biases, mg, sc_f16);

        uint2 hp_pair[4];
        uint lo_w[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const ulong b32 = (row_base[j] + g) * 2u + b_off;
            hp_pair[j] = *(device const uint2*)(high + b32 * 4u + hi_off);
            lo_w[j] = low[b32];
        }

        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            left_t lhs;
            right_t rhs;
            #pragma unroll
            for (uint k = 0; k < 2; ++k) {
                device const bfloat4* xp = x + (g*128u + (sub*2u + k)*32u + lane)*2u;
                const bfloat4 a0 = xp[0], a1 = xp[1];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    lhs[k*8u + i] = a0[i];
                    lhs[k*8u + i + 4u] = a1[i];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const ushort owner = (lane & ~9u) | (j & 1u) | ((j & 2u) << 2u);
                const float scale = simd_shuffle(s_own, owner);
                const float bias = simd_shuffle(b_own, owner);
                const uint hw = sub ? hp_pair[j].y : hp_pair[j].x;
                #pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    const uint r = r_base + sub*2u + k;
                    const uint w16 = hw >> (k * 16u);
                    const uint4 hi4 = (uint4(w16) >> uint4(0u, 4u, 8u, 12u)) & 15u;
                    const uint4 q = (hi4 << 1u) | ((uint4(lo_w[j] >> (r * 4u)) >> uint4(0u, 1u, 2u, 3u)) & 1u);
                    const bfloat4 v = bfloat4(fma(float4(q), scale, bias));
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) rhs[k*16u + j*4u + i] = v[i];
                }
            }
            op.run(lhs, rhs, acc);
        }
    }

    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j%2)*8u, col = m*32u + fn*4u + (j/2)*16u;
        if (row >= cfg.T) continue;
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (col + i < cfg.V_short) y[ulong(row)*cfg.out_stride + cfg.out_col_offset + col + i] = acc[j*4u + i];
    }
}

// Reorder affine Cert5p1 once at bind time. One lane holds four 16-code
// strips as three uint4s. The fourth plane contains one scale-bias pair per row.
kernel void lamq_df2_pack_cert5(
    device const uint* hi [[buffer(0)]], device const uint* lo [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device const uint* ids [[buffer(4)]], device uint* packed [[buffer(5)]],
    constant uint2& cfg [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    device uint* dst = packed + (tile.x * cfg.x + tile.y) * (13 * 32);
    uint4 a, b, c;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint row = tile.x * 32 + fm + j * 8;
        uint group = (cfg.y ? ids[row] : row) * cfg.x + tile.y;
        if (fn == j) dst[384 + lane] = uint(scales[group]) | (uint(biases[group]) << 16);
        uint block = group * 2 + fn / 2;
        device const uint* p = hi + 5 * block;
        uint4 v;
        #pragma unroll
        for (uint sub = 0; sub < 4; ++sub) {
            const uint r = (fn & 1) * 4 + sub;
            uint4 q = lamq_df2_hi5_group4(p[0], p[1], p[2], p[3], p[4], r);
            q = (q << 1) | ((uint4(lo[block] >> (r * 4)) >> uint4(0,1,2,3)) & 1);
            v[sub] = q[0] | (q[1] << 6) | (q[2] << 12) | (q[3] << 18);
        }
        a[j] = v[0] | (v[1] << 24);
        b[j] = (v[1] >> 8) | (v[2] << 16);
        c[j] = (v[2] >> 16) | (v[3] << 8);
    }
    ((device uint4*)dst)[lane] = a;
    ((device uint4*)dst)[32 + lane] = b;
    ((device uint4*)dst)[64 + lane] = c;
}

// Four independent SIMD groups per BN=128 tile share L1-cached swizzled X.
kernel void lamq_df2_cert5_reg_f32(
    device const bfloat4* x [[buffer(0)]], device const uint4* packed [[buffer(1)]],
    device float* y [[buffer(2)]], constant LamqDf2ShortlistCfg& cfg [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    const uint m = tg*4 + sg;
    if (m * 32u >= cfg.V_short) return;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using right_t = decltype(op.get_right_input_cooperative_tensor<bfloat, bfloat, float>());
    auto acc = op.get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) acc[i] = 0;
    const uint groups = cfg.H/64;
    for (uint g = 0; g < groups; ++g) {
        device const uint4* src = packed + (m*groups + g)*104;
        const uint4 a = src[lane], b = src[32+lane], c = src[64+lane];
        const uint sb = ((device const uint*)(src+96))[lane];
        const float2 meta = cfg.flags & 2 ? float2(as_type<half2>(sb)) : float2(as_type<bfloat2>(sb));
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            left_t lhs;
            right_t rhs;
            #pragma unroll
            for (uint k = 0; k < 2; ++k) {
                device const bfloat4* xp = x + (g*128+(sub*2+k)*32+lane)*2;
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    lhs[k*8+i] = xp[0][i];
                    lhs[k*8+i+4] = xp[1][i];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const ushort owner = (lane & ~9u) | (j & 1u) | ((j & 2u) << 2u);
                const float2 scale = simd_shuffle(meta, owner);
                const uint v0 = sub ? (b[j] >> 16) | (c[j] << 16) : a[j];
                const uint v1 = sub ? c[j] >> 8 : (a[j] >> 24) | (b[j] << 8);
                #pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    const float4 q = float4((uint4(k ? v1 : v0) >> uint4(0,6,12,18)) & 63);
                    const bfloat4 v = bfloat4(fma(q, scale.x, scale.y));
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) rhs[k*16+j*4+i] = v[i];
                }
            }
            op.run(lhs, rhs, acc);
        }
    }
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j%2)*8, col = m*32 + fn*4 + (j/2)*16;
        if (row >= cfg.T) continue;
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (col + i < cfg.V_short) y[ulong(row)*cfg.out_stride+cfg.out_col_offset+col+i] = acc[j*4+i];
    }
}

// Zero-SRAM register-direct NAX for row-major affine Cert5p1 (full 202K vocab + OOV tail).
// Grid: (ceil(V_short / 128), 1, 1), TG: (128, 1, 1). Reuses lamq_df2_pack_q4_x input!
kernel void lamq_df2_cert5_full_reg_f32(
    device const bfloat4* x       [[buffer(0)]],
    device const uint*    high    [[buffer(1)]],
    device const uint*    low     [[buffer(2)]],
    device const void*    scales  [[buffer(3)]],
    device const void*    biases  [[buffer(4)]],
    device const int*     ids     [[buffer(5)]],
    device float*         y       [[buffer(6)]],
    constant LamqDf2ShortlistCfg& cfg [[buffer(7)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    const uint m = tg*4 + sg;
    if (m * 32u >= cfg.V_short) return;
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using left_t = decltype(op.get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using right_t = decltype(op.get_right_input_cooperative_tensor<bfloat, bfloat, float>());
    auto acc = op.get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) acc[i] = 0;

    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2) & 2) | (lane & 1);
    const uint groups = cfg.H / 64u;
    const bool sc_f16 = (cfg.flags & 2u) != 0u;
    const bool hi_half = (fn & 1u) != 0u;
    const uint b_off = fn >> 1u;
    const uint r_base = (fn & 1u) * 4u;

    ulong row_base[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint out_r = min(m*32u + fm + j*8u, cfg.V_short - 1u);
        const uint phys_r = cfg.has_ids ? uint(ids[out_r]) : out_r;
        row_base[j] = ulong(phys_r) * groups;
    }

    for (uint g = 0; g < groups; ++g) {
        const ulong mg = row_base[fn] + g;
        const float s_own = lamq_df2_read_sb(scales, mg, sc_f16);
        const float b_own = lamq_df2_read_sb(biases, mg, sc_f16);

        uint h0[4], h1[4], h2[4], lo_w[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const ulong b32 = (row_base[j] + g) * 2u + b_off;
            device const uint* hp = high + b32 * 5u;
            if (hi_half) {
                h0[j] = hp[2]; h1[j] = hp[3]; h2[j] = hp[4];
            } else {
                h0[j] = hp[0]; h1[j] = hp[1]; h2[j] = hp[2];
            }
            lo_w[j] = low[b32];
        }

        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            left_t lhs;
            right_t rhs;
            #pragma unroll
            for (uint k = 0; k < 2; ++k) {
                device const bfloat4* xp = x + (g*128u + (sub*2u + k)*32u + lane)*2u;
                const bfloat4 a0 = xp[0], a1 = xp[1];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    lhs[k*8u + i] = a0[i];
                    lhs[k*8u + i + 4u] = a1[i];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const ushort owner = (lane & ~9u) | (j & 1u) | ((j & 2u) << 2u);
                const float scale = simd_shuffle(s_own, owner);
                const float bias = simd_shuffle(b_own, owner);
                #pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    const uint r = r_base + sub*2u + k;
                    const uint4 hi4 = hi_half
                        ? lamq_df2_hi5_group4(0u, 0u, h0[j], h1[j], h2[j], r)
                        : lamq_df2_hi5_group4(h0[j], h1[j], h2[j], 0u, 0u, r);
                    const uint4 q = (hi4 << 1u) | ((uint4(lo_w[j] >> (r * 4u)) >> uint4(0,1,2,3)) & 1u);
                    const bfloat4 v = bfloat4(fma(float4(q), scale, bias));
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) rhs[k*16u + j*4u + i] = v[i];
                }
            }
            op.run(lhs, rhs, acc);
        }
    }

    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint row = fm + (j%2)*8u, col = m*32u + fn*4u + (j/2)*16u;
        if (row >= cfg.T) continue;
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            if (col + i < cfg.V_short) y[ulong(row)*cfg.out_stride + cfg.out_col_offset + col + i] = acc[j*4u + i];
    }
}

// One thread owns a 32-column bitplane block. Two threads reconstruct a
// complete group, reusing the same device words across both K steps.
template <uint HI_BITS, int BM, bool TILED>
inline void impl_df2_shortlist_nax_cert_bn64(
    const device void* X, const device uint* high, const device uint* low,
    const device void* scales, const device void* biases, const device half* book,
    const device int* ids, device float* Y, LamqDf2ShortlistCfg cfg, uint2 tg, uint tid,
    threadgroup bfloat tw[2][64 * 64], threadgroup bfloat tx[2][BM * 64],
    threadgroup float lut[64], threadgroup float row_scale[64]
) {
    const bool affine = TILED || (cfg.flags & 1u);
    const bool sc_f16 = cfg.flags & 2u;
    const bool x_f16 = !TILED && (cfg.flags & 4u);
    const uint m0 = tg.x * 64, t0 = tg.y * BM, groups = cfg.H / 64;
    const uint out_row = min(m0 + tid / 2, cfg.V_short - 1);
    const uint row = cfg.has_ids ? uint(ids[out_row]) : out_row;
    const ulong base = ulong(row) * groups;
    if (!affine) {
        if (tid < (2u << HI_BITS)) lut[tid] = float(book[tid]);
        if (!(tid & 1)) row_scale[tid / 2] = float(((const device half*)scales)[row]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    using xe = extents<int, 32, BM>;
    using we = extents<int, 32, 64>;
    using xtile = tensor<threadgroup bfloat, xe, tensor_inline>;
    using wtile = tensor<threadgroup bfloat, we, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<xtile, wtile, float>();
    #pragma unroll
    for (ushort i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    constexpr uint xstride = 128 / BM;
    const uint xt = min(t0 + tid / xstride, cfg.T - 1);
    const device uint2* xp = (const device uint2*)X + ulong(xt)*groups*16 + (tid % xstride)*(BM/8);
    struct Tile {
        uint2 x[BM/8];
        uint hi[HI_BITS], lo;
        float scale, bias;
    };
    auto fetch = [&](uint g) {
        Tile tile;
        const ulong group = TILED ? (tg.x * groups + g) * 64 + tid / 2 : base + g;
        const ulong b32 = group * 2 + (tid & 1);
        const device uint* p = high + b32 * HI_BITS;
        #pragma unroll
        for (uint i = 0; i < HI_BITS; ++i) tile.hi[i] = p[i];
        tile.lo = low[b32];
        if (affine) {
            tile.scale = lamq_df2_read_sb(scales, group, sc_f16);
            tile.bias = lamq_df2_read_sb(biases, group, sc_f16);
        }
        #pragma unroll
        for (uint i = 0; i < BM/8; ++i) tile.x[i] = xp[g*16 + i];
        return tile;
    };
    auto unpack = [&](Tile tile, uint buf) {
        #pragma unroll
        for (uint i = 0; i < BM/8; ++i)
            ((threadgroup bfloat4*)tx[buf])[tid*(BM/8) + i] = x_f16
                ? bfloat4(float4(as_type<half4>(tile.x[i]))) : as_type<bfloat4>(tile.x[i]);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)tw[buf] + tid * 8;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint4 q;
            if constexpr (HI_BITS == 4) {
                const ushort word = ushort(tile.hi[i/2] >> ((i&1)*16));
                q = uint4((ushort4(word) >> ushort4(0,4,8,12)) & 15);
            } else {
                q = lamq_df2_hi5_group4(tile.hi[0], tile.hi[1], tile.hi[2], tile.hi[3], tile.hi[4], i);
            }
            q = (q << 1u) | ((uint4(tile.lo >> (i*4)) >> uint4(0,1,2,3)) & 1u);
            if (affine) dst[i] = bfloat4(fma(float4(q), tile.scale, tile.bias));
            else dst[i] = bfloat4(float4(lut[q.x], lut[q.y], lut[q.z], lut[q.w]));
        }
    };
    auto mac = [&](uint buf) {
        const array<int64_t, 2> stride{1, 64};
        #pragma unroll
        for (uint j = 0; j < 64; j += 32) {
            xtile a(tx[buf] + j, xe(), stride);
            wtile b(tw[buf] + j, we(), stride);
            op.run(a, b, D);
        }
    };
    unpack(fetch(0), 0);
    for (uint g = 1; g < groups; ++g) {
        Tile next = fetch(g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mac((g-1) & 1);
        unpack(next, g & 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mac((groups-1) & 1);

    #pragma unroll
    for (ushort i = 0; i < D.get_capacity(); ++i) {
        if (!D.is_valid_element(i)) continue;
        auto idx = D.get_multidimensional_index(i);
        const uint col = m0 + idx[0], tok = t0 + idx[1];
        if (tok < cfg.T && col < cfg.V_short) {
            const float val = affine ? D[i] : D[i] * row_scale[idx[0]];
            Y[ulong(tok) * cfg.out_stride + cfg.out_col_offset + col] =
                lamq_df2_postprocess_logit(val, cfg.out_mult, cfg.softcap);
        }
    }
}

// --- Trunk NAX BN=64 kernels (BM=16 for T=9..16, BM=8 for T=1..8) ---
#define DEF_DF2_NAX_AFFINE_TRUNK(NAME, BITS, BM) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device void* scales [[buffer(2)]], const device void* biases [[buffer(3)]], \
    device bfloat* Y [[buffer(4)]], constant LamqDf2LinearCfg& cfg [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    if (cfg.flags & 1) \
        df2_nax_bn64<BITS, BM, bfloat, false, half>(X, wq, scales, biases, \
            nullptr, Y, cfg.T, cfg.M, cfg.K, false, 1.0f, 0.0f, tg, tid2.x, tg_w, tg_x); \
    else \
        df2_nax_bn64<BITS, BM, bfloat, false, bfloat>(X, wq, scales, biases, \
            nullptr, Y, cfg.T, cfg.M, cfg.K, false, 1.0f, 0.0f, tg, tid2.x, tg_w, tg_x); \
}

DEF_DF2_NAX_AFFINE_TRUNK(lamq_df2_nax16_q4_g64_bf16, 4u, 16)
DEF_DF2_NAX_AFFINE_TRUNK(lamq_df2_nax8_q4_g64_bf16,  4u, 8)
DEF_DF2_NAX_AFFINE_TRUNK(lamq_df2_nax16_q6_g64_bf16, 6u, 16)
DEF_DF2_NAX_AFFINE_TRUNK(lamq_df2_nax8_q6_g64_bf16,  6u, 8)
DEF_DF2_NAX_AFFINE_TRUNK(lamq_df2_nax16_q8_g64_bf16, 8u, 16)
DEF_DF2_NAX_AFFINE_TRUNK(lamq_df2_nax8_q8_g64_bf16,  8u, 8)

#define DEF_DF2_NAX_ZP16_TRUNK(NAME, BM) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device ushort* packed_sb [[buffer(2)]], const device uint* zp_lut [[buffer(3)]], \
    device bfloat* Y [[buffer(4)]], constant LamqDf2LinearCfg& cfg [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    threadgroup uint   tg_lut[256]; \
    df2_nax_bn64<17, BM, bfloat, false>( \
        X, wq, packed_sb, zp_lut, nullptr, Y, cfg.T, cfg.M, cfg.K, false, \
        1.0f, 0.0f, tg, tid2.x, tg_w, tg_x, tg_lut); \
}

DEF_DF2_NAX_ZP16_TRUNK(lamq_df2_nax16_zp16_bf16, 16)
DEF_DF2_NAX_ZP16_TRUNK(lamq_df2_nax8_zp16_bf16,  8)

#define DEF_DF2_NAX_BF16_TRUNK(NAME, BM) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], \
    device bfloat* Y [[buffer(2)]], constant LamqDf2LinearCfg& cfg [[buffer(3)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    df2_nax_bn64<16, BM, bfloat, false>( \
        X, W, nullptr, nullptr, nullptr, Y, cfg.T, cfg.M, cfg.K, false, \
        1.0f, 0.0f, tg, tid2.x, tg_w, tg_x); \
}

DEF_DF2_NAX_BF16_TRUNK(lamq_df2_nax16_bf16_bf16, 16)
DEF_DF2_NAX_BF16_TRUNK(lamq_df2_nax8_bf16_bf16,  8)

// --- 65K Shortlist NAX BN=64 LM Head kernels (T=1..16 single weight pass!) ---
#define DEF_DF2_SHORTLIST_NAX_AFFINE(NAME, BITS, BM) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device void* scales [[buffer(2)]], const device void* biases [[buffer(3)]], \
    const device int* shortlist_ids [[buffer(4)]], device float* logits_out [[buffer(5)]], \
    constant LamqDf2ShortlistCfg& cfg [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    if (cfg.flags & 1) \
        df2_nax_bn64<BITS, BM, float, true, half>(X, wq, scales, biases, \
            shortlist_ids, logits_out, cfg.T, cfg.V_short, cfg.H, cfg.has_ids, cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x, nullptr, cfg.out_stride, cfg.out_col_offset); \
    else \
        df2_nax_bn64<BITS, BM, float, true, bfloat>(X, wq, scales, biases, \
            shortlist_ids, logits_out, cfg.T, cfg.V_short, cfg.H, cfg.has_ids, cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x, nullptr, cfg.out_stride, cfg.out_col_offset); \
}

DEF_DF2_SHORTLIST_NAX_AFFINE(lamq_df2_shortlist_nax16_q4_g64_f32, 4u, 16)
DEF_DF2_SHORTLIST_NAX_AFFINE(lamq_df2_shortlist_nax8_q4_g64_f32,  4u, 8)
DEF_DF2_SHORTLIST_NAX_AFFINE(lamq_df2_shortlist_nax16_q6_g64_f32, 6u, 16)
DEF_DF2_SHORTLIST_NAX_AFFINE(lamq_df2_shortlist_nax8_q6_g64_f32,  6u, 8)
DEF_DF2_SHORTLIST_NAX_AFFINE(lamq_df2_shortlist_nax16_q8_g64_f32, 8u, 16)
DEF_DF2_SHORTLIST_NAX_AFFINE(lamq_df2_shortlist_nax8_q8_g64_f32,  8u, 8)

#define DEF_DF2_SHORTLIST_NAX_ZP16(NAME, BM) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device ushort* packed_sb [[buffer(2)]], const device uint* zp_lut [[buffer(3)]], \
    const device int* shortlist_ids [[buffer(4)]], device float* logits_out [[buffer(5)]], \
    constant LamqDf2ShortlistCfg& cfg [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    threadgroup uint   tg_lut[256]; \
    df2_nax_bn64<17, BM, float, true>( \
        X, wq, packed_sb, zp_lut, shortlist_ids, logits_out, cfg.T, cfg.V_short, cfg.H, \
        (cfg.has_ids != 0u), cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x, tg_lut, cfg.out_stride, cfg.out_col_offset); \
}

DEF_DF2_SHORTLIST_NAX_ZP16(lamq_df2_shortlist_nax16_zp16_f32, 16)
DEF_DF2_SHORTLIST_NAX_ZP16(lamq_df2_shortlist_nax8_zp16_f32,  8)

#define DEF_DF2_SHORTLIST_NAX_BF16(NAME, BM) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], \
    const device int* shortlist_ids [[buffer(2)]], device float* logits_out [[buffer(3)]], \
    constant LamqDf2ShortlistCfg& cfg [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    df2_nax_bn64<16, BM, float, true>( \
        X, W, nullptr, nullptr, shortlist_ids, logits_out, cfg.T, cfg.V_short, cfg.H, \
        (cfg.has_ids != 0u), cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x, nullptr, cfg.out_stride, cfg.out_col_offset); \
}

DEF_DF2_SHORTLIST_NAX_BF16(lamq_df2_shortlist_nax16_bf16_f32, 16)
DEF_DF2_SHORTLIST_NAX_BF16(lamq_df2_shortlist_nax8_bf16_f32,  8)

#define DEF_DF2_SHORTLIST_NAX_CERT(NAME, HI_BITS, BM) \
kernel void NAME( \
    const device void* X_in [[buffer(0)]], const device uint* hi_u32 [[buffer(1)]], \
    const device uint* lo1_u32 [[buffer(2)]], const device void* scales [[buffer(3)]], \
    const device void* biases [[buffer(4)]], const device half* book [[buffer(5)]], \
    const device int* shortlist_ids [[buffer(6)]], device float* logits_out [[buffer(7)]], \
    constant LamqDf2ShortlistCfg& cfg [[buffer(8)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]] \
) { \
    threadgroup bfloat tg_w[2u][64u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    threadgroup float  tg_book[64]; \
    threadgroup float  tg_rscale[64]; \
    if (cfg.flags & 32u) \
        impl_df2_shortlist_nax_cert_bn64<HI_BITS, BM, true>( \
            X_in, hi_u32, lo1_u32, scales, biases, book, shortlist_ids, logits_out, cfg, tg, tid2.x, tg_w, tg_x, tg_book, tg_rscale); \
    else impl_df2_shortlist_nax_cert_bn64<HI_BITS, BM, false>( \
        X_in, hi_u32, lo1_u32, scales, biases, book, shortlist_ids, logits_out, cfg, tg, tid2.x, tg_w, tg_x, tg_book, tg_rscale); \
}

DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax16_cert4p1_f32, 4u, 16)
DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax8_cert4p1_f32,  4u, 8)
DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax16_cert5p1_f32, 5u, 16)
DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax8_cert5p1_f32,  5u, 8)

#endif // __METAL_VERSION__ >= 400

// One thread per Markov row prepares its four strongest children. A single
// SIMD group then grows the bounded frontier with stable insertion-order ties.
struct LamqDf2TreeCfg {
    uint positions, k, limit, minimum, chained, nstop;
    float slope, intercept[15], rates[15][4], costs[15];
    uint chain[15], stops[16];
};

struct LamqDf2TreeRow {
    float parent, token, gain, q, cap, agreement, depth, col;
};

struct LamqDf2TreeLattice {
    uchar4 rank[240];
    float4 probability[240], estimate[240];
};

inline void df2_tree_expand(
    constant LamqDf2TreeCfg &cfg, device const int *ids,
    threadgroup const LamqDf2TreeLattice &lattice, threadgroup LamqDf2TreeRow *queue,
    threadgroup uint &end, uint parent, uint pos, int prev, float joint, bool on_chain
) {
    bool chained = on_chain && pos < cfg.chained;
    float agreement = -1.f, rate = 0.f;
    uint token = 0;
    if (chained) {
        token = cfg.chain[pos];
        uint match = 3;
        if (pos < cfg.positions) {
            match = 2;
            for (uint i = 0; i < cfg.k; ++i) {
                if (uint(ids[pos * cfg.k + i]) == token) {
                    match = i == 0 ? 0 : 1;
                    break;
                }
            }
        }
        agreement = float(match);
        rate = cfg.rates[pos][match];
    }
    float left = 1.f - rate;
    if (pos < cfg.positions && prev >= 0) {
        uint row = pos * cfg.k + uint(prev);
        for (uint rank = 0; rank < min(cfg.k, 4u); ++rank) {
            float q = lattice.probability[row][rank];
            if (!(q > 0.f)) break;
            uint col = lattice.rank[row][rank];
            uint candidate = ids[pos * cfg.k + col];
            bool joins = chained && candidate == token;
            float cap = joins ? left + rate : left;
            float own = min(cap, lattice.estimate[row][rank]);
            if (joins) own = max(own, rate);
            queue[end++] = LamqDf2TreeRow{float(parent), float(candidate), joint * own, q, cap,
                                          joins ? agreement : -1.f, float(pos + 1), float(col)};
            left = cap - own;
            if (joins) chained = false;
        }
    }
    if (chained) {
        queue[end++] = LamqDf2TreeRow{float(parent), float(token), joint * rate, -1.f, 1.f,
                                      agreement, float(pos + 1), -1.f};
    }
}

kernel void lamq_df2_select_tree(
    device const int *ids [[buffer(0)]], device const float *scores [[buffer(1)]],
    device LamqDf2TreeRow *out [[buffer(2)]], constant LamqDf2TreeCfg &cfg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]
) {
    threadgroup LamqDf2TreeLattice lattice;
    threadgroup LamqDf2TreeRow queue[75]; // <= 15 expanded parents x (4 draft + 1 lookup)
    threadgroup uint end, made;
    if (tid < cfg.positions * cfg.k && (tid == 0 || tid >= cfg.k)) {
        device const float *row = scores + tid * cfg.k;
        float4 top = float4(-INFINITY);
        uchar4 rank = uchar4(0);
        for (uint i = 0; i < cfg.k; ++i) {
            float s = row[i];
            if (s <= top.w) continue;
            uint r = 3;
            while (r && s > top[r - 1]) {
                top[r] = top[r - 1];
                rank[r] = rank[r - 1];
                --r;
            }
            top[r] = s;
            rank[r] = uchar(i);
        }
        float mass = 0;
        for (uint i = 0; i < cfg.k; ++i) mass += exp(row[i] - top.x);
        float4 q = exp(top - top.x) / mass;
        lattice.rank[tid] = rank;
        lattice.probability[tid] = q;
        q = clamp(q, 1.e-6f, 1.f - 1.e-6f);
        float4 z = cfg.slope * log(q / (1.f - q)) + cfg.intercept[tid / cfg.k];
        lattice.estimate[tid] = 1.f / (1.f + exp(-z));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0) return;
    if (lane == 0) {
        end = 0;
        made = 0;
        df2_tree_expand(cfg, ids, lattice, queue, end, 0, 0, 0, 1.f, true);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float reward = 1.f, best_rate = -1.f;
    uint width = 0;
    while (made < cfg.limit && end > made) {
        float best = -1.f;
        uint index = 75;
        for (uint i = lane; i < end; i += 32) {
            float gain = queue[i].gain;
            if (gain > best) {
                best = gain;
                index = i;
            }
        }
        float peak = simd_max(best);
        uint winner = simd_min(peak == best ? index : 75u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            LamqDf2TreeRow row = queue[winner];
            queue[winner].gain = -1.f;
            out[++made] = row;
            reward += row.gain;
            float rate = reward / cfg.costs[made - 1];
            if (made <= cfg.minimum || rate > best_rate) {
                best_rate = rate;
                width = made;
            }
            bool stop = false;
            for (uint i = 0; i < cfg.nstop; ++i) stop |= uint(row.token) == cfg.stops[i];
            if (!stop && made < cfg.limit && uint(row.depth) < cfg.limit) {
                df2_tree_expand(cfg, ids, lattice, queue, end, made, uint(row.depth),
                                int(row.col), row.gain, row.agreement >= 0.f);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        out[0] = LamqDf2TreeRow{float(width + 1), float(ids[lattice.rank[0].x]),
                                lattice.probability[0].x, -1.f, 1.f, -1.f, 0.f, 0.f};
    }
}
