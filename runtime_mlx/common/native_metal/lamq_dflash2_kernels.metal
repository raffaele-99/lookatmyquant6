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
    uint pad0;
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
    const float c0 = (float)(bfloat)((float)base_k[b_base + j] + (float)coeffs[c_base + grp]);
    const float x0 = (float)x[(ulong)t * H + j];
    float acc = c0 * x0;
    if (t > 0u) {
        const float c1 = (float)(bfloat)((float)base_k[b_base + H + j] + (float)coeffs[c_base + num_groups + grp]);
        const float x1 = (float)x[(ulong)(t - 1u) * H + j];
        acc = (float)(bfloat)acc + (float)(bfloat)(c1 * x1);
    }
    bfloat cv = (bfloat)acc;
    if (cfg.add_res != 0u) {
        cv = (bfloat)((float)res_in[(ulong)t * H + j] + (float)cv);
    }
    out[(ulong)t * H + j] = cv;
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
    const float4 c0 = float4(bfloat4(bk0 + d0));
    const float4 x0 = float4(*(const device bfloat4*)(x + (ulong)t * cfg.H + j));
    float4 acc = float4(bfloat4(c0 * x0));
    if (t > 0u) {
        const float d1 = (float)coeffs[c_base + num_groups + grp];
        const float4 bk1 = float4(*(const device bfloat4*)(base_k + b_base + cfg.H + j));
        const float4 c1 = float4(bfloat4(bk1 + d1));
        const float4 x1 = float4(*(const device bfloat4*)(x + (ulong)(t - 1u) * cfg.H + j));
        acc = acc + float4(bfloat4(c1 * x1));
    }
    bfloat4 cv = bfloat4(acc);
    if (cfg.add_res != 0u) {
        const float4 rv = float4(*(const device bfloat4*)(res_in + (ulong)t * cfg.H + j));
        cv = bfloat4(rv + float4(cv));
    }
    *(device bfloat4*)(out + (ulong)t * cfg.H + j) = cv;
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
        const float2 alpha = fast::exp2(row_max - hi);
        denom = fma(alpha, denom, sum);
        row_max = hi;
        #pragma unroll
        for (ushort i = 0; i < out.get_capacity(); ++i) out[i] *= alpha[(i/4)%2];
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
    float mult = 1.0f, float cap = 0.0f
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
            indices[rank] = MERGE && remap && winner != UINT_MAX ? remap[winner] : winner;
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
    constant LamqDf2TopkCfg& cfg   [[buffer(5)]],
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
                           as_type<float>(cfg.softcap_bits));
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
            pv_cache[n_reg++] = (float)(bfloat)(deq_elem(pred_w, pred_sc, pred_bi, pid, d) * hs);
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
                const float pv = (float)(bfloat)(deq_elem(pred_w, pred_sc, pred_bi, pid, d) * hs);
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
            logits_out[(ulong)(t0 + dt) * cfg.V_short + s0] =
                lamq_df2_postprocess_logit(v0, cfg.out_mult, cfg.softcap);
            if (has1) {
                logits_out[(ulong)(t0 + dt) * cfg.V_short + s0 + 1u] =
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
            logits_out[(ulong)(t0 + dt) * cfg.V_short + s0] =
                lamq_df2_postprocess_logit(v0, cfg.out_mult, cfg.softcap);
            if (has1) {
                logits_out[(ulong)(t0 + dt) * cfg.V_short + s0 + 1u] =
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

// Preserve FP32 channel factors when a PAIR1 checkpoint has not rounded them to half.
kernel void lamq_df2_stq_pack_float(
    const device bfloat* x [[buffer(0)]],
    const device float* suh [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint* cfg [[buffer(3)]], // T, din, dout, IT, OP
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tg.x * 128u + lane * 4u;
    uint r = tg.y;
    float4 v = 0.0f;
    if (r < cfg[0]) {
        for (uint j = 0; j < 4; ++j)
            if (b+j < cfg[1]) v[j] = float(x[(ulong)r * cfg[1] + b+j]) * suh[b+j];
        v = df2_hadamard(v, lane);
    }
    for (uint h = 0; h < 2; ++h) {
        const uint p = (b & 15u) + h * 2u, g = (p & 7u) >> 1u;
        const uint L = ((r & 4u) << 2u) | ((g & 2u) << 2u) | ((r & 3u) << 1u) | (g & 1u);
        const uint i = (b >> 4u) * 256u + L * 8u + ((r & 8u) >> 1u) + (p >> 3u) * 2u;
        *(device half2*)(out + i) = half2(v[2u*h], v[2u*h+1u]);
    }
}

kernel void lamq_df2_stq_post_float(
    const device float* y [[buffer(0)]],
    const device float* svh [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint* cfg [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint b = tg.x * 128u + lane * 4u;
    float4 v = df2_hadamard(*(const device float4*)(y + (ulong)tg.y * cfg[4] * 32u + b), lane);
    for (uint j = 0; j < 4; ++j)
        if (b+j < cfg[2]) out[(ulong)tg.y * cfg[2] + b+j] = bfloat(v[j] * svh[b+j]);
}

// ============================================================================
// 9. Pipelined 64-column NAX. Each thread fetches half a group from one
// weight row. Issue all device loads for g+1 before running g. Both 32-wide
// K steps reuse the same SRAM tile. Padding rows alias row zero until store.
// ============================================================================
#if __METAL_VERSION__ >= 400

template <uint BITS, int BM, typename OutT, bool SHORT, typename Scale = bfloat>
inline void df2_nax_bn64(
    const device bfloat* X, const device void* weights, const device void* scales,
    const device void* biases, const device int* ids, device OutT* Y,
    uint T, uint M, uint K, bool gather, float mult, float cap, uint2 tg, uint tid,
    threadgroup bfloat tw[2][64 * 64], threadgroup bfloat tx[2][BM * 64],
    threadgroup uint* lut = nullptr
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
            Y[ulong(tok) * M + col] = (OutT)val;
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
    threadgroup uint* lut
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
            if (col+i < M) Y[row*M+col+i] = (Out)v[i];
    }
}

#define DEF_DF2_REG_Q4(NAME, OUT, ZP) \
kernel void NAME( \
    const device bfloat4* X [[buffer(0)]], const device uint2* W [[buffer(1)]], \
    const device void* scales [[buffer(2)]], const device void* biases [[buffer(3)]], \
    const device int* ids [[buffer(4)]], device OUT* Y [[buffer(5)]], \
    constant LamqDf2LinearCfg& cfg [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sp [[simdgroup_index_in_threadgroup]], uint L [[thread_index_in_simdgroup]] \
) { \
    threadgroup float4 sum[512]; \
    threadgroup uint lut[ZP ? 256 : 1]; \
    const device int* map = cfg.flags & 2 ? ids : nullptr; \
    if (cfg.flags & 1) \
        df2_nax_q4_register<half, ZP>(X,W,scales,biases,map,Y,cfg.T,cfg.M,cfg.K,cfg.flags & 4,tg,sp,L,sum,lut); \
    else \
        df2_nax_q4_register<bfloat, ZP>(X,W,scales,biases,map,Y,cfg.T,cfg.M,cfg.K,cfg.flags & 4,tg,sp,L,sum,lut); \
}

DEF_DF2_REG_Q4(lamq_df2_q4_reg_bf16, bfloat, false)
DEF_DF2_REG_Q4(lamq_df2_zp16_reg_bf16, bfloat, true)
DEF_DF2_REG_Q4(lamq_df2_q4_reg_f32, float, false)
DEF_DF2_REG_Q4(lamq_df2_zp16_reg_f32, float, true)

// Double-buffered NAX BN=32 for Cert4p1 (HI_BITS=4) / Cert5p1 (HI_BITS=5) Shortlist Head!
// Supports BOTH LUT mode (flags bit0 == 0: book[32|64] + per-row f16 scale) AND
// affine bitplane mode (flags bit0 == 1: group-64 scales + biases).
template <uint HI_BITS, int BM>
inline void impl_df2_shortlist_nax_cert_bn32(
    const device void*   X_in,          // [T, K] bfloat (or half if flags bit2)
    const device uint*   hi_u32,        // [V_full, (K/32) * HI_BITS]
    const device uint*   lo1_u32,       // [V_full, K/32]
    const device void*   scales,        // affine: [V_full, K/64] bf16|f16; LUT: [V_full] f16
    const device void*   biases,        // affine: [V_full, K/64] bf16|f16
    const device half*   book,          // LUT: [32|64] f16
    const device int*    shortlist_ids, // [V_short]
    device float*        Y,             // [T, V_short]
    LamqDf2ShortlistCfg  cfg,
    uint2 tg, uint tid,
    threadgroup bfloat tg_w[2u][32u * 64u],
    threadgroup bfloat tg_x[2u][BM * 64u],
    threadgroup float  tg_book[64],
    threadgroup float  tg_rscale[32]
) {
    const bool affine_mode = (cfg.flags & 1u) != 0u;
    const bool sc_f16 = (cfg.flags & 2u) != 0u;
    const bool x_f16 = (cfg.flags & 4u) != 0u;
    constexpr uint BOOK_N = 1u << (HI_BITS + 1u);
    if (!affine_mode && tid < BOOK_N) {
        tg_book[tid] = (float)book[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int t0 = (int)tg.y * BM;
    const int m0 = (int)tg.x * 32;
    const uint K = cfg.H;
    const uint M = cfg.V_short;
    const uint gpr = K >> 6u;
    if (t0 >= (int)cfg.T || m0 >= (int)M || gpr == 0u) return;
    const int rows = min(BM, (int)cfg.T - t0);
    const int cols = min(32, (int)M - m0);

    const uint local_row = tid >> 2u;   // 0..31
    const uint q_c       = tid & 3u;    // 0..3 -> 16 cols each; b32 = g*2 + (q_c>>1), half32 = q_c & 1
    const uint out_row   = (uint)m0 + local_row;
    const bool valid_r   = (out_row < M);
    const uint phys_row  = valid_r
        ? ((cfg.has_ids != 0u) ? (uint)shortlist_ids[out_row] : out_row)
        : 0u;

    const uint x_t0     = tid >> 4u;
    const uint x_c4     = (tid & 15u) * 4u;
    const bool valid_x0 = ((int)x_t0 < rows);
    const bool valid_x1 = (BM == 16) && ((int)(x_t0 + 8u) < rows);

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

    const uint nb32 = K >> 5u;
    const uint ru32 = nb32 * HI_BITS;
    const device uint* row_hi = hi_u32 + (ulong)phys_row * ru32;
    const device uint* row_lo = lo1_u32 + (ulong)phys_row * nb32;
    const uint sub_b = q_c >> 1u;   // 0 or 1 (which 32-col block in the 64-col group)
    const uint half_b = q_c & 1u;   // 0 (cols 0..15) or 1 (cols 16..31)
    const float lut_row_sc = (!affine_mode && valid_r) ? (float)((const device half*)scales)[phys_row] : 1.0f;

    auto load_x4 = [&](int tok, uint col) -> bfloat4 {
        if (x_f16) {
            return bfloat4(float4(*(const device half4*)((const device half*)X_in + (ulong)tok * K + col)));
        }
        return *(const device bfloat4*)((const device bfloat*)X_in + (ulong)tok * K + col);
    };

    auto unpack_group = [&](uint g, uint buf) {
        *(threadgroup bfloat4*)(tg_x[buf] + x_t0 * 64u + x_c4) = valid_x0
            ? load_x4(t0 + (int)x_t0, g * 64u + x_c4)
            : bfloat4(0.0bf);
        if constexpr (BM == 16) {
            *(threadgroup bfloat4*)(tg_x[buf] + (x_t0 + 8u) * 64u + x_c4) = valid_x1
                ? load_x4(t0 + (int)(x_t0 + 8u), g * 64u + x_c4)
                : bfloat4(0.0bf);
        }
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w[buf] + local_row * 64u + q_c * 16u);
        if (!valid_r) {
            dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
            dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
            return;
        }
        const uint b32 = g * 2u + sub_b;
        const uint lo_word = row_lo[b32] >> (half_b * 16u);
        const float sc = affine_mode ? lamq_df2_read_sb(scales, (ulong)phys_row * gpr + g, sc_f16) : 1.0f;
        const float bi = affine_mode ? lamq_df2_read_sb(biases, (ulong)phys_row * gpr + g, sc_f16) : 0.0f;

        if constexpr (HI_BITS == 4u) {
            const device uint* hp = row_hi + b32 * 4u + half_b * 2u;
            const uint w0 = hp[0], w1 = hp[1];
            const uint ws[2] = {w0, w1};
            #pragma unroll
            for (uint wi = 0u; wi < 2u; ++wi) {
                const uint ww = ws[wi];
                const uint lo8 = (lo_word >> (wi * 8u)) & 0xFFu;
                const uint c0 = ((ww & 15u) << 1u) | (lo8 & 1u);
                const uint c1 = (((ww >> 4u) & 15u) << 1u) | ((lo8 >> 1u) & 1u);
                const uint c2 = (((ww >> 8u) & 15u) << 1u) | ((lo8 >> 2u) & 1u);
                const uint c3 = (((ww >> 12u) & 15u) << 1u) | ((lo8 >> 3u) & 1u);
                const uint c4 = (((ww >> 16u) & 15u) << 1u) | ((lo8 >> 4u) & 1u);
                const uint c5 = (((ww >> 20u) & 15u) << 1u) | ((lo8 >> 5u) & 1u);
                const uint c6 = (((ww >> 24u) & 15u) << 1u) | ((lo8 >> 6u) & 1u);
                const uint c7 = ((ww >> 28u) << 1u) | ((lo8 >> 7u) & 1u);
                if (affine_mode) {
                    dst[wi * 2u + 0u] = bfloat4(fma(float4(c0, c1, c2, c3), sc, bi));
                    dst[wi * 2u + 1u] = bfloat4(fma(float4(c4, c5, c6, c7), sc, bi));
                } else {
                    dst[wi * 2u + 0u] = bfloat4(float4(tg_book[c0], tg_book[c1], tg_book[c2], tg_book[c3]));
                    dst[wi * 2u + 1u] = bfloat4(float4(tg_book[c4], tg_book[c5], tg_book[c6], tg_book[c7]));
                }
            }
        } else {
            const device uint* hp = row_hi + b32 * 5u;
            const uint w0 = hp[0], w1 = hp[1], w2 = hp[2], w3 = hp[3], w4 = hp[4];
            #pragma unroll
            for (uint gi = 0u; gi < 4u; ++gi) {
                const uint4 h4 = lamq_df2_hi5_group4(w0, w1, w2, w3, w4, half_b * 4u + gi);
                const uint lo4 = (lo_word >> (gi * 4u)) & 15u;
                const uint c0 = (h4.x << 1u) | (lo4 & 1u);
                const uint c1 = (h4.y << 1u) | ((lo4 >> 1u) & 1u);
                const uint c2 = (h4.z << 1u) | ((lo4 >> 2u) & 1u);
                const uint c3 = (h4.w << 1u) | ((lo4 >> 3u) & 1u);
                if (affine_mode) {
                    dst[gi] = bfloat4(fma(float4(c0, c1, c2, c3), sc, bi));
                } else {
                    dst[gi] = bfloat4(float4(tg_book[c0], tg_book[c1], tg_book[c2], tg_book[c3]));
                }
            }
        }
    };

    unpack_group(0u, 0u);
    uint cur = 0u;
    for (uint g = 1u; g < gpr; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = cur ^ 1u;
        x_t_t tX0(tg_x[cur], x_ext_t(), str_t{1, 64}), tX1(tg_x[cur] + 32, x_ext_t(), str_t{1, 64});
        w_t_t tW0(tg_w[cur], w_ext_t(), str_t{1, 64}), tW1(tg_w[cur] + 32, w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
        unpack_group(g, nxt);
        cur = nxt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        x_t_t tX0(tg_x[cur], x_ext_t(), str_t{1, 64}), tX1(tg_x[cur] + 32, x_ext_t(), str_t{1, 64});
        w_t_t tW0(tg_w[cur], w_ext_t(), str_t{1, 64}), tW1(tg_w[cur] + 32, w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
    }

    // Store per-row LUT scale into shared memory so any thread writing D[i] gets exact row scale.
    if (q_c == 0u) tg_rscale[local_row] = lut_row_sc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const int col = (int)idx[0], tok = (int)idx[1];
            if (tok < rows && col < cols) {
                float val = D[i] * (affine_mode ? 1.0f : tg_rscale[col]);
                val = lamq_df2_postprocess_logit(val, cfg.out_mult, cfg.softcap);
                Y[(ulong)(t0 + tok) * M + (m0 + col)] = val;
            }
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
            shortlist_ids, logits_out, cfg.T, cfg.V_short, cfg.H, cfg.has_ids, cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x); \
    else \
        df2_nax_bn64<BITS, BM, float, true, bfloat>(X, wq, scales, biases, \
            shortlist_ids, logits_out, cfg.T, cfg.V_short, cfg.H, cfg.has_ids, cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x); \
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
        (cfg.has_ids != 0u), cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x, tg_lut); \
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
        (cfg.has_ids != 0u), cfg.out_mult, cfg.softcap, tg, tid2.x, tg_w, tg_x); \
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
    threadgroup bfloat tg_w[2u][32u * 64u]; \
    threadgroup bfloat tg_x[2u][BM * 64u]; \
    threadgroup float  tg_book[64]; \
    threadgroup float  tg_rscale[32]; \
    impl_df2_shortlist_nax_cert_bn32<HI_BITS, BM>( \
        X_in, hi_u32, lo1_u32, scales, biases, book, shortlist_ids, logits_out, cfg, tg, tid2.x, tg_w, tg_x, tg_book, tg_rscale); \
}

DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax16_cert4p1_f32, 4u, 16)
DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax8_cert4p1_f32,  4u, 8)
DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax16_cert5p1_f32, 5u, 16)
DEF_DF2_SHORTLIST_NAX_CERT(lamq_df2_shortlist_nax8_cert5p1_f32,  5u, 8)

#endif // __METAL_VERSION__ >= 400
