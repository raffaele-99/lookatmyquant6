#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Parameterized Apple Silicon Metal 4 DFlash-2 Block-Diffusion Drafter Kernels
// Supports arbitrary (H, H_Q, H_KV, head_dim, I, blk, window, R, K, V) at
// runtime — zero hardcoded model dimensions (handles Qwen4 H=2048/16Q/2KV,
// Muse Glimmer 1.5 H=6656/32Q/8KV/blk=16/is_causal=0, and synthetic sizes).
// ============================================================================

struct LamqDf2ElemCfg {
    uint a;
    uint b;
    uint c;
    uint d;
};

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
    uint pad0;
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
    uint  bits;         // 4, 6, 8, or 16
    uint  pad0;
};

inline float lamq_df2_postprocess_logit(float v, float out_mult, float softcap) {
    float out = v * out_mult;
    if (softcap > 0.0f) {
        out = metal::precise::tanh(out / softcap) * softcap;
    }
    return out;
}

// ----------------------------------------------------------------------------
// 1. Parameterized Multiplicative RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w
// Grid: (T, 1, 1), TG: (256, 1, 1). Supports any hidden size H.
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
    for (uint j = tid; j < H; j += 256u) {
        const float v = (float)x[off + j];
        ss = fma(v, v, ss);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot / (float)H + eps);
    for (uint j = tid; j < H; j += 256u) {
        y[off + j] = (bfloat)((float)x[off + j] * inv * (float)w[j]);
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

// ----------------------------------------------------------------------------
// 3A. Parameterized Prep Q/K/V for Draft Block: Q/K RMSNorm + NeoX RoPE
// qkv layout: [blk, n_heads*D + 2*n_kv_heads*D].
// Grid: (blk * (n_heads + n_kv_heads), 1, 1), TG: (head_dim, 1, 1) (head_dim <= 256, multiple of 32).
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

// ----------------------------------------------------------------------------
// 4A. Parameterized Split-K Sliding-Window Online-Softmax SDPA
// Handles arbitrary (n_heads, n_kv_heads, head_dim in {64, 128, 256}, blk,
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

    // Fast vectorized path for head_dim == 128 (Qwen4 & Muse Glimmer 1.5).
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

    // Generic path for any head_dim <= 256 (multiple of 32, e.g., 32, 64, 96, 192, 256).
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
// 4B. Parameterized Merge SDPA Splits -> att_out [blk, n_heads * head_dim] bf16
// Grid: (blk * n_heads, 1, 1), TG: (head_dim, 1, 1). Supports n_splits <= 16.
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
    if (t >= blk || tid >= D) return;

    float lse[16];
    float mx = -1e38f;
    for (uint s = 0u; s < n_sp; ++s) {
        lse[s] = lse_part[((ulong)s * n_heads + h) * blk + t];
        mx = max(mx, lse[s]);
    }
    float w[16];
    float wsum = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        w[s] = metal::exp(lse[s] - mx);
        wsum += w[s];
    }
    const float inv_w = 1.0f / max(wsum, 1e-30f);
    float acc = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        acc = fma(o_part[(((ulong)s * n_heads + h) * blk + t) * D + tid], w[s] * inv_w, acc);
    }
    out[((ulong)t * n_heads + h) * D + tid] = (bfloat)acc;
}

// ----------------------------------------------------------------------------
// 5. Parameterized SwiGLU, Residual Add, and Initial Block Builder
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
// Pass 1: Grid (n_parts, gamma, 1), TG (256, 1, 1) -> part_ids/part_vals [gamma, n_parts * K].
kernel void lamq_df2_topk_part_f32(
    const device float*     logits    [[buffer(0)]],
    device uint*            part_ids  [[buffer(1)]],
    device float*           part_vals [[buffer(2)]],
    constant LamqDf2TopkCfg& cfg      [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint g = tg_id.y;
    if (g >= cfg.gamma) return;

    const uint V = cfg.V;
    const uint n_parts = cfg.n_parts;
    const uint K = min(cfg.K, 32u);
    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const device float* row = logits + (ulong)g * V;
    const ulong dst = ((ulong)g * n_parts + blk) * K;

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];

    if (hi <= lo) {
        if (tid < K) {
            part_ids[dst + tid] = 0xFFFFFFFFu;
            part_vals[dst + tid] = -INFINITY;
        }
        return;
    }

    const uint per_thread = (hi - lo + 255u) >> 8u;
    if (per_thread <= 16u) {
        float lv[16];
        uint  li[16];
        uint cnt = 0u;
        for (uint i = lo + tid; i < hi; i += 256u) {
            lv[cnt] = row[i];
            li[cnt] = i;
            ++cnt;
        }
        for (uint r = 0u; r < K; ++r) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            uint bk = 0u;
            for (uint k = 0u; k < cnt; ++k) {
                if (lv[k] > bv) { bv = lv[k]; bi = li[k]; bk = k; }
            }
            const float sm = simd_max(bv);
            const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gv = tg_v[0];
            uint gi = tg_i[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
            }
            if (bi == gi && cnt > 0u) lv[bk] = -INFINITY;
            if (tid == 0u) {
                part_ids[dst + r] = gi;
                part_vals[dst + r] = gv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Fallback streaming path when chunk > 4096 (arbitrary V / small n_parts).
    threadgroup uint chosen[32];
    for (uint r = 0u; r < K; ++r) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = lo + tid; i < hi; i += 256u) {
            bool skip = false;
            for (uint p = 0u; p < r; ++p) {
                if (chosen[p] == i) { skip = true; break; }
            }
            if (skip) continue;
            const float v = row[i];
            if (v > bv) { bv = v; bi = i; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = tg_v[0];
        uint gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        if (tid == 0u) {
            chosen[r] = gi;
            part_ids[dst + r] = gi;
            part_vals[dst + r] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 2: Grid (gamma, 1, 1), TG (256, 1, 1) -> exact top-K [gamma, K] with optional postprocess & remap.
kernel void lamq_df2_topk_merge_f32(
    const device uint*      part_ids   [[buffer(0)]],
    const device float*     part_vals  [[buffer(1)]],
    const device int*       d_ids      [[buffer(2)]],
    device int*             cand_ids   [[buffer(3)]],
    device float*           unary_vals [[buffer(4)]],
    constant LamqDf2TopkCfg& cfg       [[buffer(5)]],
    uint g    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (g >= cfg.gamma) return;
    const uint K = min(cfg.K, 32u);
    const uint n_in = cfg.n_parts * K;
    const bool has_d = (cfg.has_d_ids != 0u);
    const float out_mult = as_type<float>(cfg.out_mult_bits);
    const float softcap = as_type<float>(cfg.softcap_bits);
    const ulong src = (ulong)g * n_in;

    float lv[16];
    uint  li[16];
    uint cnt = 0u;
    for (uint idx = tid; idx < n_in && cnt < 16u; idx += 256u) {
        lv[cnt] = part_vals[src + idx];
        li[cnt] = part_ids[src + idx];
        ++cnt;
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    for (uint r = 0u; r < K; ++r) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bk = 0u;
        for (uint k = 0u; k < cnt; ++k) {
            if (lv[k] > bv) { bv = lv[k]; bi = li[k]; bk = k; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = tg_v[0];
        uint gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        if (bi == gi && cnt > 0u) lv[bk] = -INFINITY;
        if (tid == 0u) {
            const float v_out = lamq_df2_postprocess_logit(gv, out_mult, softcap);
            cand_ids[(ulong)g * K + r] = (has_d && gi != 0xFFFFFFFFu) ? d_ids[gi] : (int)gi;
            unary_vals[(ulong)g * K + r] = v_out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 7. Parameterized Rank-R Bilinear Markov Path-Selector Lattice Scoring
// scores[e, p, c] = unary[e, c] + dot(pred[e, p] * h_sel[e], succ[e, c])
// Supports BF16 (bits=16), Q8_G64 (bits=8), and Q4_G64 (bits=4), arbitrary
// rank R (multiple of 64 for Q4/Q8) and K <= 32.
// Grid: (gamma, K, 1), TG: (256, 1, 1).
// ----------------------------------------------------------------------------
kernel void lamq_df2_lattice_scores_f32(
    const device bfloat*       h_sel      [[buffer(0)]], // [gamma, R]
    const device int*          cand_ids   [[buffer(1)]], // [gamma, K]
    const device float*        unary_vals [[buffer(2)]], // [gamma, K]
    const device void*         pred_w     [[buffer(3)]],
    const device bfloat*       pred_sc    [[buffer(4)]],
    const device bfloat*       pred_bi    [[buffer(5)]],
    const device void*         succ_w     [[buffer(6)]],
    const device bfloat*       succ_sc    [[buffer(7)]],
    const device bfloat*       succ_bi    [[buffer(8)]],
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
    const uint gpr = R >> 6u;
    const uint wpr_q8 = R >> 2u;
    const uint wpr_q4 = R >> 3u;

    auto deq_elem = [&](const device void* w, const device bfloat* sc, const device bfloat* bi, uint vid, uint d) -> float {
        if (bits == 16u) {
            return (float)((const device bfloat*)w)[(ulong)vid * R + d];
        } else if (bits == 8u) {
            const uint g = d >> 6u;
            const uint word = ((const device uint*)w)[(ulong)vid * wpr_q8 + (d >> 2u)];
            const uint q = (word >> ((d & 3u) * 8u)) & 255u;
            const ulong so = (ulong)vid * gpr + g;
            return (float)(bfloat)((float)q * (float)sc[so] + (float)bi[so]);
        } else {
            const uint g = d >> 6u;
            const uint word = ((const device uint*)w)[(ulong)vid * wpr_q4 + (d >> 3u)];
            const uint q = (word >> ((d & 7u) * 4u)) & 15u;
            const ulong so = (ulong)vid * gpr + g;
            return (float)(bfloat)((float)q * (float)sc[so] + (float)bi[so]);
        }
    };

    const uint pid = (e == 0u) ? anchor_id : (uint)cand_ids[(ulong)(e - 1u) * K + p];

    threadgroup float red[32][8];
    for (uint c = 0u; c < K; ++c) {
        const uint cid = (uint)cand_ids[(ulong)e * K + c];
        float acc = 0.0f;
        for (uint d = tid; d < R; d += 256u) {
            const float hs = (float)h_sel[(ulong)e * R + d];
            const float pv = (float)(bfloat)(deq_elem(pred_w, pred_sc, pred_bi, pid, d) * hs);
            acc = fma(pv, deq_elem(succ_w, succ_sc, succ_bi, cid, d), acc);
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
// 8. Zero-Copy Shortlist Scoring Kernels (BF16 & Q4_G64)
// Scores [T, H] directly against V_short rows of lm_head (gathered via
// shortlist_ids when has_ids != 0, or contiguous [0..V_short) when has_ids == 0)
// with optional fused output_multiplier and final_logit_softcapping.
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
        if (c + 3u < H) {
            const float4 wv0 = float4(*(const device bfloat4*)(w0 + c));
            const float4 wv1 = has1 ? float4(*(const device bfloat4*)(w1 + c)) : float4(0.0f);
            for (uint dt = 0u; dt < t_cnt; ++dt) {
                const float4 xv = float4(*(const device bfloat4*)(x + (ulong)(t0 + dt) * H + c));
                a0[dt] += dot(wv0, xv);
                if (has1) a1[dt] += dot(wv1, xv);
            }
        } else if (c < H) {
            for (uint j = c; j < H; ++j) {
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
    const device bfloat*         scales        [[buffer(2)]], // [V_full, H / 64]
    const device bfloat*         biases        [[buffer(3)]], // [V_full, H / 64]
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
    const uint t_cnt = min(4u, cfg.T - t0);
    const uint H = cfg.H;
    const uint wpr = H >> 3u;
    const uint gpr = H >> 6u;

    const uint r0 = (cfg.has_ids != 0u) ? (uint)shortlist_ids[s0] : s0;
    const uint r1 = has1 ? ((cfg.has_ids != 0u) ? (uint)shortlist_ids[s0 + 1u] : (s0 + 1u)) : r0;
    const device uint*   wp0 = wq + (ulong)r0 * wpr;
    const device uint*   wp1 = wq + (ulong)r1 * wpr;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = scales + (ulong)r1 * gpr;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = biases + (ulong)r1 * gpr;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint col = 0u; col < H; col += 256u) {
        const uint c = col + lane * 8u;
        if (c < H) {
            const uint g = c >> 6u;
            const uint wi = c >> 3u;
            const uint p0 = wp0[wi];
            const float scv0 = (float)sc0[g];
            const float biv0 = (float)bi0[g];
            const float4 q0a = float4((float)(p0 & 15u), (float)((p0 >> 4u) & 15u),
                                      (float)((p0 >> 8u) & 15u), (float)((p0 >> 12u) & 15u));
            const float4 q0b = float4((float)((p0 >> 16u) & 15u), (float)((p0 >> 20u) & 15u),
                                      (float)((p0 >> 24u) & 15u), (float)(p0 >> 28u));
            float4 q1a = float4(0.0f), q1b = float4(0.0f);
            float scv1 = 0.0f, biv1 = 0.0f;
            if (has1) {
                const uint p1 = wp1[wi];
                scv1 = (float)sc1[g];
                biv1 = (float)bi1[g];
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
