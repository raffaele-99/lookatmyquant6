#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// Muse Glimmer 1.5 Native Apple Silicon Metal 4 Kernels
// ============================================================================
// Ground-truth math matching `mlx_lm.models.muse_glimmer`:
//   1. Scaleless RMSNorm on token embeddings (eps=1e-5, no sqrt(H) scaling)
//   2. CenteredRMSNorm: rms_norm(x, eps) * (1.0f + w) in FP32 accumulation
//      (eps=1e-5 pre-norm, eps=1e-8 post-norm) with fused residual add
//   3. Standard RMSNorm on final model.norm: rms_norm(x, eps) * w
//   4. Fused QKVG split + scaleless QK-norm + qk_scale_factor (3.87) +
//      conditional NeoX RoPE (theta=500,000) on SWA layers / NoPE on global
//      layers + direct write into SWA-2048 ring OR global BF16/Q8/Q4 KV cache
//   5. 16:1 GQA (parameterized) split-K online-softmax SDPA for SWA-2048 ring
//      and global NoPE (BF16 / q8_0 / q4_0), fused with `* sigmoid(gate)`,
//      supporting T=1 decode and T=2..16 causal block verification
//   6. Fused SwiGLU splitting fused [T, 2*I] Gate+Up output
//   7. Exact logit softcapping: tanh(x * output_multiplier / softcap) * softcap
//      with optional fused argmax chunk reduction and top-K extraction
//   8. Linear weight kernels complementing `lamq_common_kernels.metal`:
//      Affine, ZP16, BF12-Exact and dense heads with fused logit transforms.

struct GlimmerNormParams {
    uint  N_rows;
    uint  D;
    float eps;
    float scale_mult;
    uint  w_is_f32;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

struct GlimmerAddRmsResRmsParams {
    uint D, w1_type, w2_type, flags; // bit 0: centred second norm, bit 1: capture residual
    float eps1, eps2;
    uint tap_start, tap_stride;     // rows, for either tap layout
};

struct GlimmerEmbedParams {
    uint  T;
    uint  H;
    uint  vocab_size;
    float eps;
    uint  token_ids[16];
};

struct GlimmerPrepQkvgParams {
    uint  T;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  start_pos;
    uint  swa_window;
    uint  kv_cap;
    uint  flags; // bit0: is_sliding, bit1: use_rope, bit2: stage_swa, bit3: write_gate, bit4: tree, bit5: split
    float eps;
    float qk_scale_factor;
    ushort tree_pos_offsets[16];
};

struct GlimmerSwaRingParams {
    uint T;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint swa_window;
    uint n_keep;
    uint save_rb;
    uint _pad;
};

struct GlimmerSdpaParams {
    uint  T;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  start_pos;
    uint  swa_window;
    uint  kv_cap;
    uint  n_splits;
    uint  flags; // bit0: is_sliding, bit1: stage_swa, bit2: tree
    uint  gate_stride;
    uint  gate_off;
    float scale_log2;
    uint  n_selected; // Selected 64-token blocks per KV head, or zero for dense.
    ushort tree_mask[16];
    ushort tree_pos_offsets[16];
};

struct GlimmerSwiGLUParams {
    uint T;
    uint I;
    uint gu_stride;
    uint up_offset;
};

struct GlimmerSoftcapParams {
    uint  T;
    uint  V;
    float output_multiplier;
    float softcap;
    uint  n_parts;
    uint  write_argmax;
    uint  top_k;
    uint  _pad;
};

struct GlimmerTapCopyParams {
    uint T;
    uint H;
    uint n_taps;
    uint tap_slot;
    uint layout; // 0: [n_taps, T, H], 1: [T, n_taps, H]
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// ============================================================================
// 1. Embedding Gather + Scaleless RMSNorm, CenteredRMSNorm, Final RMSNorm
// ============================================================================

inline float4 glimmer_norm_weight(const device void* w, uint dtype, uint i) {
    return dtype == 1u ? ((const device float4*)w)[i]
         : dtype == 2u ? float4(((const device half4*)w)[i])
                       : float4(((const device bfloat4*)w)[i]);
}

inline float glimmer_inv_rms(
    float ss, uint D, float eps, threadgroup float* red, uint sg, uint lane
) {
    ss = simd_sum(ss);
    if (!lane) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) total += red[i];
    return metal::precise::rsqrt(total / float(D) + eps);
}

// A thread owns eight vectors for D <= 8192. Larger rows reload only the tail.
inline float glimmer_norm_load(
    const device bfloat4* xr, thread bfloat4* reg, uint D, uint tid
) {
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint i = tid + 256u * j;
        if (4u * i < D) {
            reg[j] = xr[i];
            ss += dot(float4(reg[j]), float4(reg[j]));
        }
    }
    for (uint i = 2048u + tid; 4u * i < D; i += 256u) {
        float4 v = float4(xr[i]);
        ss += dot(v, v);
    }
    return ss;
}

template <bool Weighted, bool Residual>
inline void glimmer_norm_store(
    const device bfloat4* xr, thread const bfloat4* reg, const device void* w,
    const device bfloat4* residual, device bfloat4* y, uint D, float inv,
    uint w_dtype, bool centered, uint tid
) {
    auto store = [&](uint i, bfloat4 v) {
        float4 out = float4(v) * inv;
        if constexpr (Weighted) {
            const float4 weight = glimmer_norm_weight(w, w_dtype, i);
            out *= centered ? weight + 1.0f : weight;
        }
        if constexpr (Residual) out += float4(residual[i]);
        y[i] = bfloat4(out);
    };
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint i = tid + 256u * j;
        if (4u * i < D) store(i, reg[j]);
    }
    for (uint i = 2048u + tid; 4u * i < D; i += 256u) store(i, xr[i]);
}

template <bool Weighted, bool Centered, bool Residual>
inline void glimmer_norm_row(
    const device bfloat* x, const device void* w, const device bfloat* residual, device bfloat* y,
    uint D, float eps, float scale, uint w_dtype, threadgroup float* red,
    uint tid, uint sg, uint lane
) {
    const device bfloat4* xr = (const device bfloat4*)x;
    bfloat4 reg[8];
    const float ss = glimmer_norm_load(xr, reg, D, tid);
    const float inv = glimmer_inv_rms(ss, D, eps, red, sg, lane) * scale;
    glimmer_norm_store<Weighted, Residual>(
        xr, reg, w, (const device bfloat4*)residual, (device bfloat4*)y, D, inv, w_dtype, Centered, tid);
}

kernel void glimmer_add_rms_res_rms_bf16(
    const device bfloat4* x        [[buffer(0)]],
    const device bfloat4* residual [[buffer(1)]],
    const device void*    w1       [[buffer(2)]],
    const device void*    w2       [[buffer(3)]],
    device bfloat4*       res_out  [[buffer(4)]],
    device bfloat4*       y_norm   [[buffer(5)]],
    device bfloat4*       tap_out  [[buffer(6)]],
    constant GlimmerAddRmsResRmsParams& p [[buffer(7)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const ulong off = (ulong)row * (p.D / 4u);
    const ulong tap_off = (ulong)(p.tap_start + row * p.tap_stride) * (p.D / 4u);
    // Separate reduction buffers avoid a barrier between reading red1 and writing red2.
    threadgroup float red1[8], red2[8];
    bfloat4 reg[8];
    const float ss1 = glimmer_norm_load(x + off, reg, p.D, tid);
    const float inv1 = glimmer_inv_rms(ss1, p.D, p.eps1, red1, sg, lane);
    auto add_res = [&](uint i, bfloat4 v) {
        float4 out = float4(v) * inv1;
        out *= glimmer_norm_weight(w1, p.w1_type, i) + 1.0f;
        // Match the BF16 store between the two standalone normalisations.
        const bfloat4 r = bfloat4(out + float4(residual[off + i]));
        res_out[off + i] = r;
        if (p.flags & 2u) tap_out[tap_off + i] = r;
        return r;
    };
    float ss2 = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint i = tid + 256u * j;
        if (4u * i < p.D) {
            reg[j] = add_res(i, reg[j]);
            ss2 += dot(float4(reg[j]), float4(reg[j]));
        }
    }
    for (uint i = 2048u + tid; 4u * i < p.D; i += 256u) {
        const float4 r = float4(add_res(i, x[off + i]));
        ss2 += dot(r, r);
    }
    const float inv2 = glimmer_inv_rms(ss2, p.D, p.eps2, red2, sg, lane);
    glimmer_norm_store<true, false>(res_out + off, reg, w2, nullptr, y_norm + off,
                                    p.D, inv2, p.w2_type, p.flags & 1u, tid);
}

kernel void glimmer_embed_gather_scaleless_rmsnorm_bf16(
    const device bfloat*         embed_table [[buffer(0)]],
    device bfloat*               out         [[buffer(1)]],
    constant GlimmerEmbedParams& p           [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.T) return;
    const uint tok = min(p.token_ids[row], p.vocab_size - 1u);
    threadgroup float red[8];
    glimmer_norm_row<false, false, false>(
        embed_table + (ulong)tok * p.H, nullptr, nullptr, out + (ulong)row * p.H,
        p.H, p.eps, 1.0f, 0, red, tid, sg, lane);
}

kernel void glimmer_scaleless_rmsnorm_bf16(
    const device bfloat*        x [[buffer(0)]],
    device bfloat*              y [[buffer(1)]],
    constant GlimmerNormParams& p [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.N_rows) return;
    const ulong off = (ulong)row * p.D;
    threadgroup float red[8];
    glimmer_norm_row<false, false, false>(
        x + off, nullptr, nullptr, y + off,
        p.D, p.eps, p.scale_mult, p.w_is_f32, red, tid, sg, lane);
}

kernel void glimmer_centered_rmsnorm_bf16(
    const device bfloat*        x [[buffer(0)]],
    const device void*          w [[buffer(1)]],
    device bfloat*              y [[buffer(2)]],
    constant GlimmerNormParams& p [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.N_rows) return;
    const ulong off = (ulong)row * p.D;
    threadgroup float red[8];
    glimmer_norm_row<true, true, false>(
        x + off, w, nullptr, y + off,
        p.D, p.eps, p.scale_mult, p.w_is_f32, red, tid, sg, lane);
}

kernel void glimmer_centered_rmsnorm_res_add_bf16(
    const device bfloat*        x        [[buffer(0)]],
    const device bfloat*        residual [[buffer(1)]],
    const device void*          w        [[buffer(2)]],
    device bfloat*              out      [[buffer(3)]],
    constant GlimmerNormParams& p        [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.N_rows) return;
    const ulong off = (ulong)row * p.D;
    threadgroup float red[8];
    glimmer_norm_row<true, true, true>(
        x + off, w, residual + off, out + off,
        p.D, p.eps, p.scale_mult, p.w_is_f32, red, tid, sg, lane);
}

kernel void glimmer_rmsnorm_bf16(
    const device bfloat*        x [[buffer(0)]],
    const device void*          w [[buffer(1)]],
    device bfloat*              y [[buffer(2)]],
    constant GlimmerNormParams& p [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.N_rows) return;
    const ulong off = (ulong)row * p.D;
    threadgroup float red[8];
    glimmer_norm_row<true, false, false>(
        x + off, w, nullptr, y + off,
        p.D, p.eps, p.scale_mult, p.w_is_f32, red, tid, sg, lane);
}

// ============================================================================
// 2. Fused or split QKVG preparation (QK-norm + RoPE/NoPE + KV Store)
// ============================================================================
// Grid: (T * (n_heads + n_kv_heads), 1, 1), TG: (head_dim, 1, 1) (head_dim in {64, 128, 256})
template <uint BITS>
inline void impl_glimmer_prep_qkvg(
    const device bfloat* qkvg,
    const device float*  inv_freq,
    device bfloat*       q_out,
    device bfloat*       gate_out,
    device void*         k_cache,
    device bfloat*       k_scale,
    device bfloat*       k_bias,
    device void*         v_cache,
    device bfloat*       v_scale,
    device bfloat*       v_bias,
    device bfloat*       blk_k,
    device bfloat*       blk_v,
    constant GlimmerPrepQkvgParams& p,
    uint blk,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* red,
    threadgroup float* tg_h
) {
    const uint n_heads = p.n_heads;
    const uint n_kv = p.n_kv_heads;
    const uint hd = p.head_dim;
    const uint total_h = n_heads + n_kv;
    const uint t = blk / total_h;
    const uint h_blk = blk - t * total_h;
    if (t >= p.T || tid >= hd) return;

    const uint n_sg = hd >> 5u;
    const uint Q_dim = n_heads * hd;
    const uint KV_dim = n_kv * hd;
    // Separate projections write contiguous [T,Q], [T,KV], [T,KV], [T,Q] planes.
    const bool split = (p.flags & 32u) != 0u;
    const uint stride = split ? Q_dim : 2u * Q_dim + 2u * KV_dim;
    const uint plane_rows = split ? p.T : 1u;
    const ulong row_base = (ulong)t * stride;

    const bool is_sliding = (p.flags & 1u) != 0u;
    const bool use_rope = (p.flags & 2u) != 0u;
    const bool stage_swa = (p.flags & 4u) != 0u;
    const bool write_gate = (p.flags & 8u) != 0u;
    const uint rope_pos = p.start_pos + ((p.flags & 16u) ? p.tree_pos_offsets[t] : t);

    if (h_blk < n_heads) {
        const uint h = h_blk;
        const float qv = (float)qkvg[row_base + (ulong)h * hd + tid];
        if (write_gate) {
            const ulong gate_off = (ulong)plane_rows * (Q_dim + 2u * KV_dim);
            gate_out[((ulong)t * n_heads + h) * hd + tid] = qkvg[row_base + gate_off + (ulong)h * hd + tid];
        }
        float ss = simd_sum(qv * qv);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) tot += red[s];
        const float inv = metal::precise::rsqrt(tot / (float)hd + p.eps);
        float qn = qv * inv * p.qk_scale_factor;

        if (use_rope) {
            tg_h[tid] = qn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint half_d = hd >> 1u;
            const bool hi = (tid >= half_d);
            const uint f_idx = hi ? (tid - half_d) : tid;
            const float theta = float(rope_pos) * inv_freq[f_idx];
            const float cs = metal::precise::cos(theta);
            const float sn = metal::precise::sin(theta);
            const float partner = hi ? tg_h[tid - half_d] : -tg_h[tid + half_d];
            qn = tg_h[tid] * cs + partner * sn;
        }
        q_out[((ulong)h * p.T + t) * hd + tid] = (bfloat)qn;
        return;
    }

    // KV head
    const uint h_kv = h_blk - n_heads;
    const ulong k_base = split ? (ulong)p.T * Q_dim + (ulong)t * KV_dim : row_base + Q_dim;
    const ulong k_idx = k_base + (ulong)h_kv * hd + tid;
    const float kv_raw = (float)qkvg[k_idx];
    const bfloat vv = qkvg[k_idx + (ulong)plane_rows * KV_dim];

    float ss = simd_sum(kv_raw * kv_raw);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot += red[s];
    const float inv = metal::precise::rsqrt(tot / (float)hd + p.eps);
    float kn = kv_raw * inv;

    if (use_rope) {
        tg_h[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_d = hd >> 1u;
        const bool hi = (tid >= half_d);
        const uint f_idx = hi ? (tid - half_d) : tid;
        const float theta = float(rope_pos) * inv_freq[f_idx];
        const float cs = metal::precise::cos(theta);
        const float sn = metal::precise::sin(theta);
        const float partner = hi ? tg_h[tid - half_d] : -tg_h[tid + half_d];
        kn = tg_h[tid] * cs + partner * sn;
    }
    const bfloat kf = (bfloat)kn;

    if (is_sliding) {
        if (stage_swa) {
            const ulong dst = ((ulong)h_kv * p.T + t) * hd + tid;
            blk_k[dst] = kf;
            blk_v[dst] = vv;
        } else {
            const uint slot = (p.start_pos + t) % p.swa_window;
            const ulong dst = ((ulong)h_kv * p.swa_window + slot) * hd + tid;
            ((device bfloat*)k_cache)[dst] = kf;
            ((device bfloat*)v_cache)[dst] = vv;
        }
        return;
    }

    // Global NoPE KV store
    const uint pos = p.start_pos + t;
    const uint cap = p.kv_cap;
    if (BITS == 0u) {
        const ulong dst = ((ulong)h_kv * cap + pos) * hd + tid;
        ((device bfloat*)k_cache)[dst] = kf;
        ((device bfloat*)v_cache)[dst] = vv;
    } else if (BITS == 8u) {
        const float fk = (float)kf;
        const float kmin = simd_min(fk), kmax = simd_max(fk);
        const float ks_f = max((kmax - kmin) * (1.0f / 255.0f), 1e-7f);
        const bfloat ks_b = (bfloat)ks_f;
        const bfloat kb_b = (bfloat)kmin;
        const float ks_inv = 1.0f / max((float)ks_b, 1e-7f);
        const uint qk = (uint)clamp(rint((fk - (float)kb_b) * ks_inv), 0.0f, 255.0f);

        const float fv = (float)vv;
        const float vmin = simd_min(fv), vmax = simd_max(fv);
        const float vs_f = max((vmax - vmin) * (1.0f / 255.0f), 1e-7f);
        const bfloat vs_b = (bfloat)vs_f;
        const bfloat vb_b = (bfloat)vmin;
        const float vs_inv = 1.0f / max((float)vs_b, 1e-7f);
        const uint qv = (uint)clamp(rint((fv - (float)vb_b) * vs_inv), 0.0f, 255.0f);

        const uint k1 = simd_shuffle_down(qk, 1u);
        const uint k2 = simd_shuffle_down(qk, 2u);
        const uint k3 = simd_shuffle_down(qk, 3u);
        const uint v1 = simd_shuffle_down(qv, 1u);
        const uint v2 = simd_shuffle_down(qv, 2u);
        const uint v3 = simd_shuffle_down(qv, 3u);
        const uint wpr = hd >> 2u;
        if ((lane & 3u) == 0u) {
            const ulong woff = ((ulong)h_kv * cap + pos) * wpr + sg * 8u + (lane >> 2u);
            ((device uint*)k_cache)[woff] = qk | (k1 << 8u) | (k2 << 16u) | (k3 << 24u);
            ((device uint*)v_cache)[woff] = qv | (v1 << 8u) | (v2 << 16u) | (v3 << 24u);
        }
        if (lane == 0u) {
            const ulong soff = ((ulong)h_kv * cap + pos) * n_sg + sg;
            k_scale[soff] = ks_b; k_bias[soff] = kb_b;
            v_scale[soff] = vs_b; v_bias[soff] = vb_b;
        }
    } else if (BITS == 4u) {
        const float fk = (float)kf;
        const float kmin = simd_min(fk), kmax = simd_max(fk);
        const float ks_f = max((kmax - kmin) * (1.0f / 15.0f), 1e-7f);
        const bfloat ks_b = (bfloat)ks_f;
        const bfloat kb_b = (bfloat)kmin;
        const float ks_inv = 1.0f / max((float)ks_b, 1e-7f);
        const uint qk = (uint)clamp(rint((fk - (float)kb_b) * ks_inv), 0.0f, 15.0f);

        const float fv = (float)vv;
        const float vmin = simd_min(fv), vmax = simd_max(fv);
        const float vs_f = max((vmax - vmin) * (1.0f / 15.0f), 1e-7f);
        const bfloat vs_b = (bfloat)vs_f;
        const bfloat vb_b = (bfloat)vmin;
        const float vs_inv = 1.0f / max((float)vs_b, 1e-7f);
        const uint qv = (uint)clamp(rint((fv - (float)vb_b) * vs_inv), 0.0f, 15.0f);

        uint pk = qk, pv = qv;
        #pragma unroll
        for (uint sh = 1u; sh < 8u; ++sh) {
            pk |= (simd_shuffle_down(qk, (ushort)sh) << (sh * 4u));
            pv |= (simd_shuffle_down(qv, (ushort)sh) << (sh * 4u));
        }
        const uint wpr = hd >> 3u;
        if ((lane & 7u) == 0u) {
            const ulong woff = ((ulong)h_kv * cap + pos) * wpr + sg * 4u + (lane >> 3u);
            ((device uint*)k_cache)[woff] = pk;
            ((device uint*)v_cache)[woff] = pv;
        }
        if (lane == 0u) {
            const ulong soff = ((ulong)h_kv * cap + pos) * n_sg + sg;
            k_scale[soff] = ks_b; k_bias[soff] = kb_b;
            v_scale[soff] = vs_b; v_bias[soff] = vb_b;
        }
    }
}

#define DEF_GLIMMER_PREP_QKVG(NAME, BITS) \
kernel void NAME( \
    const device bfloat* qkvg [[buffer(0)]], \
    const device float* inv_freq [[buffer(1)]], \
    device bfloat* q_out [[buffer(2)]], \
    device bfloat* gate_out [[buffer(3)]], \
    device void* k_cache [[buffer(4)]], \
    device bfloat* k_scale [[buffer(5)]], \
    device bfloat* k_bias [[buffer(6)]], \
    device void* v_cache [[buffer(7)]], \
    device bfloat* v_scale [[buffer(8)]], \
    device bfloat* v_bias [[buffer(9)]], \
    device bfloat* blk_k [[buffer(10)]], \
    device bfloat* blk_v [[buffer(11)]], \
    constant GlimmerPrepQkvgParams& p [[buffer(12)]], \
    uint blk [[threadgroup_position_in_grid]], \
    uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float red[8]; \
    threadgroup float tg_h[256]; \
    impl_glimmer_prep_qkvg<BITS>(qkvg, inv_freq, q_out, gate_out, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias, blk_k, blk_v, p, blk, tid, sg, lane, red, tg_h); \
}

DEF_GLIMMER_PREP_QKVG(glimmer_prep_qkvg_bf16, 0u)
DEF_GLIMMER_PREP_QKVG(glimmer_prep_qkvg_q8,   8u)
DEF_GLIMMER_PREP_QKVG(glimmer_prep_qkvg_q4,   4u)

// Commit staged SWA block K/V into ring buffer (saving overwritten entries for rollback).
// Grid: (T * n_kv_heads, 1, 1), TG: (head_dim, 1, 1)
kernel void glimmer_swa_commit_ring_bf16(
    const device bfloat*           blk_k [[buffer(0)]],
    const device bfloat*           blk_v [[buffer(1)]],
    device bfloat*                 swa_k [[buffer(2)]],
    device bfloat*                 swa_v [[buffer(3)]],
    device bfloat*                 rb_k  [[buffer(4)]],
    device bfloat*                 rb_v  [[buffer(5)]],
    constant GlimmerSwaRingParams& p     [[buffer(6)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint t = blk / p.n_kv_heads;
    const uint h = blk - t * p.n_kv_heads;
    if (t >= p.T || tid >= p.head_dim) return;
    // If T > swa_window (e.g. tiny synthetic window), only the latest swa_window entries survive.
    const uint keep_start = (p.T > p.swa_window) ? (p.T - p.swa_window) : 0u;
    if (t < keep_start) return;
    const uint slot = (p.start_pos + t) % p.swa_window;
    const ulong ring_off = ((ulong)h * p.swa_window + slot) * p.head_dim + tid;
    const ulong blk_off = ((ulong)h * p.T + t) * p.head_dim + tid;
    if (p.save_rb != 0u) {
        // When T exceeds a small ring, one thread saves all writes to its slot.
        ulong off = blk_off;
        for (uint j = t; j >= p.swa_window; j -= p.swa_window) {
            const ulong prev = off - p.swa_window * p.head_dim;
            rb_k[off] = blk_k[prev];
            rb_v[off] = blk_v[prev];
            off = prev;
        }
        rb_k[off] = swa_k[ring_off];
        rb_v[off] = swa_v[ring_off];
    }
    swa_k[ring_off] = blk_k[blk_off];
    swa_v[ring_off] = blk_v[blk_off];
}

// Restore overwritten SWA ring slots [n_keep .. T-1] on speculative rollback.
// Grid: (T * n_kv_heads, 1, 1), TG: (head_dim, 1, 1)
kernel void glimmer_swa_restore_ring_bf16(
    const device bfloat*           rb_k  [[buffer(0)]],
    const device bfloat*           rb_v  [[buffer(1)]],
    device bfloat*                 swa_k [[buffer(2)]],
    device bfloat*                 swa_v [[buffer(3)]],
    constant GlimmerSwaRingParams& p     [[buffer(4)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint t = blk / p.n_kv_heads;
    const uint h = blk - t * p.n_kv_heads;
    if (t < p.n_keep || t >= min(p.T, p.n_keep + p.swa_window) || tid >= p.head_dim) return;
    // Only restore if this write actually wrapped over a previous valid ring slot.
    if (p.start_pos + t < p.swa_window) return;
    const uint slot = (p.start_pos + t) % p.swa_window;
    const ulong ring_off = ((ulong)h * p.swa_window + slot) * p.head_dim + tid;
    const ulong rb_off = ((ulong)h * p.T + t) * p.head_dim + tid;
    swa_k[ring_off] = rb_k[rb_off];
    swa_v[ring_off] = rb_v[rb_off];
}

// ============================================================================
// 3. 16:1 GQA Split-K Online-Softmax SDPA + Fused `* sigmoid(gate)`
// ============================================================================
#if __METAL_VERSION__ >= 400
// Dense spans use token offsets. Sparse spans use offsets into the compact block list.
// Keep the physical end separate so an incomplete final block cannot read stale KV.
struct GlimmerKeySpan {
    uint begin, stop, end;
};

template <bool Sparse>
inline GlimmerKeySpan glimmer_key_span(constant GlimmerSdpaParams& p, uint split) {
    const uint total = p.start_pos + p.T;
    if constexpr (Sparse) {
        const uint first = (split * p.n_selected) / p.n_splits;
        const uint last = ((split + 1u) * p.n_selected) / p.n_splits;
        const uint tail = last == p.n_selected ? ((0u - total) & 63u) : 0u;
        return {first * 64u, last * 64u - tail, total};
    }
    const uint lo = (p.flags & 1u) && p.start_pos >= p.swa_window
        ? p.start_pos + 1u - p.swa_window : 0u;
    const uint keys = total - lo;
    // Keep short SWA reductions on the same absolute boundaries during verification and decode.
    if (keys <= 32u + p.T - 1u && p.n_splits == 4u) {
        const uint begin = (lo & ~15u) + split * 16u;
        const uint end = min(begin + 16u, total);
        return {begin, end, end};
    }
    const uint end = lo + ((split + 1u) * keys) / p.n_splits;
    return {lo + (split * keys) / p.n_splits, end, end};
}

template <bool Sparse>
inline uint glimmer_panel_base(const device uint* selected, uint head, uint count, uint pos) {
    if constexpr (Sparse) return selected[head * count + pos / 64u] * 64u + (pos & 63u);
    return pos;
}

// A lane loads sixteen contiguous dimensions. The two halves of a quantisation
// group use the same BF16 affine parameters as the cache writer.
template <uint Bits, uint HD>
inline void glimmer_load_panel(
    const device void* cache, const device bfloat* scale, const device bfloat* bias,
    const device bfloat* staged, constant GlimmerSdpaParams& p, uint head,
    uint base, uint end, uint tid, thread bfloat4 (&data)[4]
) {
    constexpr uint width = HD / 16u;
    const uint token = min(base + tid / width, end - 1u);
    uint row = head * p.kv_cap + token;
    if constexpr (Bits == 0u) {
        if ((p.flags & 2u) && token >= p.start_pos) {
            cache = staged;
            row = head * p.T + token - p.start_pos;
        } else if (p.flags & 1u) {
            row = head * p.swa_window + token % p.swa_window;
        }
    }
    const uint idx = row * width + tid % width;
    if constexpr (Bits == 0u) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            data[i] = ((const device bfloat4*)cache)[idx * 4u + i];
    } else {
        const float4 s = float4(scale[idx / 2u]), b = float4(bias[idx / 2u]);
        using Packed = conditional_t<Bits == 8u, uint4, ushort4>;
        const Packed packed = ((const device Packed*)cache)[idx];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float4 code;
            if constexpr (Bits == 8u) code = float4(as_type<uchar4>(uint(packed[i])));
            else code = float4((ushort4(packed[i]) >> ushort4(0, 4, 8, 12)) & 15u);
            data[i] = bfloat4(fma(code, s, b));
        }
    }
}

inline void glimmer_store_panel(threadgroup bfloat* dst, uint tid, thread const bfloat4 (&data)[4]) {
    #pragma unroll
    for (uint i = 0; i < 4; ++i) ((threadgroup bfloat4*)dst)[tid * 4u + i] = data[i];
}

// Each SIMD group processes sixteen (head, token) rows. Four lanes share a row.
// Keep Q and the FP32 output in cooperative tensors throughout the online reduction.
template <uint BITS, uint HD, bool Sparse>
inline void impl_glimmer_sdpa_nax_splitk_gate(
    const device bfloat* q,
    const device void*   k_cache,
    const device bfloat* k_scale,
    const device bfloat* k_bias,
    const device void*   v_cache,
    const device bfloat* v_scale,
    const device bfloat* v_bias,
    const device bfloat* blk_k,
    const device bfloat* blk_v,
    const device bfloat* gate,
    device float*        o_part,
    device float*        lse_part,
    device bfloat*       out_bf16,
    constant GlimmerSdpaParams& p,
    const device uint* selected, uint3 tg, uint sg, uint lane, uint nsg,
    threadgroup bfloat* tg_k, threadgroup bfloat* tg_v
) {
    constexpr uint BK = 32;
    const uint rows = (p.n_heads / p.n_kv_heads) * p.T;
    const uint first_row = (tg.x * nsg + sg) * 16u;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 2u) & 2u) | (lane & 1u);
    const uint hbase = tg.y * rows;

    const bool sliding = (p.flags & 1u) != 0;
    const bool tree = (p.flags & 4u) != 0;
    const GlimmerKeySpan span = glimmer_key_span<Sparse>(p, tg.z);
    const uint end = span.end;
    const uint whole_end = min(end, p.start_pos);

    using namespace mpp::tensor_ops;
    constexpr auto qkd = matmul2d_descriptor(16, 32, HD, false, true, true);
    constexpr auto pvd = matmul2d_descriptor(16, HD, 32, false, false, true,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkd, execution_simdgroup> qk;
    matmul2d<pvd, execution_simdgroup> pv;
    using qt = decltype(qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using pt = decltype(pv.template get_left_input_cooperative_tensor<half, bfloat, float>());
    using kv = tensor<threadgroup bfloat, extents<int, HD, 32>, tensor_inline>;
    constexpr auto stride = array<int64_t, 2>{1, HD};
    auto acc = pv.template get_destination_cooperative_tensor<pt, kv, float>();
    #pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0;
    qt qr;
    uint2 first, last, visible;
    float2 mx(-1e38f), z(0.0f);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint r = min(first_row + fm + i * 8u, rows - 1u);
        const uint t = r % p.T;
        const uint logical = p.start_pos + (tree ? p.tree_pos_offsets[t] : t);
        first[i] = sliding && logical >= p.swa_window ? logical + 1u - p.swa_window : 0u;
        last[i] = tree ? p.start_pos + p.T : logical + 1u;
        visible[i] = tree ? p.tree_mask[t] : 0xffffu;
        #pragma unroll
        for (uint d = 0; d < HD / 16; ++d) {
            const bfloat4 v = *(const device bfloat4*)(q + (hbase + r) * HD + d * 16 + fn * 4);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) qr[8*d + i*4 + j] = v[j];
        }
    }
    const uint whole_begin = sliding ? max(first.x, first.y) : 0u;
    for (uint pos = span.begin; pos < span.stop; pos += BK) {
        const uint base = glimmer_panel_base<Sparse>(selected, tg.y, p.n_selected, pos);
        for (uint idx = sg * 32u + lane; idx < 32u * (HD / 16u); idx += nsg * 32u) {
            bfloat4 key[4], value[4];
            glimmer_load_panel<BITS, HD>(k_cache, k_scale, k_bias, blk_k, p, tg.y, base, end, idx, key);
            glimmer_load_panel<BITS, HD>(v_cache, v_scale, v_bias, blk_v, p, tg.y, base, end, idx, value);
            glimmer_store_panel(tg_k, idx, key);
            glimmer_store_panel(tg_v, idx, value);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv kt(tg_k, extents<int, HD, 32>(), stride);
        kv vt(tg_v, extents<int, HD, 32>(), stride);
        auto s = qk.template get_destination_cooperative_tensor<qt, kv, float>();
        qk.run(qr, kt, s);
        // Only the two ends of the visible span can contain partially masked tiles.
        if (base + BK > whole_end || base < whole_begin) {
            #pragma unroll
            for (ushort e = 0; e < 16; ++e) {
                const uint i = (e >> 2u) & 1u;
                const uint k = base + (e / 8u) * 16u + fn * 4u + (e & 3u);
                const uint slot = (k - p.start_pos) & 15u;
                const bool keep = tree && k >= p.start_pos
                    ? (visible[i] & (1u << slot)) && p.start_pos + p.tree_pos_offsets[slot] >= first[i]
                    : k >= first[i] && k < last[i];
                if (k >= end || !keep) s[e] = -1e38f;
            }
        }
        float2 hi = mx;
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) {
            const uint i = (e >> 2u) & 1u;
            s[e] *= p.scale_log2;
            hi[i] = max(hi[i], s[e]);
        }
        hi = max(hi, simd_shuffle_xor(hi, 1u));
        hi = max(hi, simd_shuffle_xor(hi, 8u));
        const float2 shift = max(hi, -1e30f);
        float2 sum(0.0f);
        pt prob;
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) {
            const uint i = (e >> 2u) & 1u;
            const float v = fast::exp2(s[e] - shift[i]);
            sum[i] += v;
            prob[e] = half(v);
        }
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 8u);
        if (simd_any(hi.x != mx.x || hi.y != mx.y)) {
            const float2 alpha = fast::exp2(mx - hi);
            z *= alpha;
            #pragma unroll
            for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] *= alpha[(e >> 2u) & 1u];
            mx = hi;
        }
        z += sum;
        pv.run(prob, vt, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint r = first_row + fm + i * 8;
        if (r >= rows) continue;
        const uint row = hbase + r;
        const uint t = row % p.T, h = row / p.T;
        const uint part = tg.z * p.n_heads * p.T + row;
        const float inv = 1.0f / max(z[i], 1e-30f);
        if (p.n_splits > 1 && !fn) lse_part[part] = mx[i] + log2(max(z[i], 1e-30f));
        #pragma unroll
        for (uint d = 0; d < HD / 16; ++d) {
            const uint col = d * 16 + fn * 4;
            float4 y;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) y[j] = acc[d*8 + i*4 + j] * inv;
            if (p.n_splits == 1) {
                const uint g = t * p.gate_stride + p.gate_off + h * HD + col;
                const float4 gate4 = float4(*(const device bfloat4*)(gate + g));
                const uint dst = (t * p.n_heads + h) * HD + col;
                *(device bfloat4*)(out_bf16 + dst) = bfloat4(y / (1.0f + precise::exp(-gate4)));
            } else {
                *(device float4*)(o_part + part * HD + col) = y;
            }
        }
    }
}

// Eight cooperating SIMD groups cover 64 queries. Two 8 KiB planes alternate
// between keys, scores and values. Probabilities need a further 4 KiB.
template <uint Bits, bool Sparse>
inline void glimmer_sdpa_64(
    device bfloat* q,
    const device void* kc, const device bfloat* ks, const device bfloat* kb,
    const device void* vc, const device bfloat* vs, const device bfloat* vb,
    const device bfloat* blk_k, const device bfloat* blk_v, const device bfloat* gate,
    device float* partial, device float* lse, device bfloat* out,
    constant GlimmerSdpaParams& p, const device uint* selected, uint3 tg, uint tid,
    threadgroup bfloat* stage, threadgroup bfloat* other, threadgroup half* probs,
    threadgroup float* alpha, threadgroup float* inv_sum, threadgroup atomic_uint* rescale
) {
    using namespace mpp::tensor_ops;
    constexpr auto qkd = matmul2d_descriptor(64, 32, 128, false, true, false);
    constexpr auto pvd = matmul2d_descriptor(64, 128, 32, false, false, true,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkd, execution_simdgroups<8>> qk;
    matmul2d<pvd, execution_simdgroups<8>> pv;
    using KV = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>;
    using P = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
    using S = tensor<threadgroup float, extents<int, 32, 64>, tensor_inline>;
    const uint rows = p.n_heads / p.n_kv_heads * p.T;
    // Back up the last tile to avoid reading beyond Q. Only store its new rows.
    const uint offset = min(tg.x * 64u, rows - 64u);
    const uint first_row = tg.y * rows + offset;
    const uint skip = tg.x * 64u - offset;
    const uint r = tid / 4u, col = (tid & 3u) * 4u;
    const uint t = (offset + r) % p.T;
    const bool tree = (p.flags & 4u) != 0;
    const uint logical = p.start_pos + (tree ? p.tree_pos_offsets[t] : t);
    const uint first = (p.flags & 1u) && logical >= p.swa_window ? logical + 1u - p.swa_window : 0u;
    const uint last = tree ? p.start_pos + p.T : logical + 1u;
    const uint visible = tree ? p.tree_mask[t] : 0xffffu;
    const GlimmerKeySpan span = glimmer_key_span<Sparse>(p, tg.z);
    const uint whole_end = min(span.end, p.start_pos);
    auto queries = tensor(q + first_row * 128u, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
    auto qt = queries.slice<128, 64>(0, 0);
    P pt(probs, extents<int, 32, 64>(), array<int64_t, 2>{1, 32});
    auto acc = pv.template get_destination_cooperative_tensor<P, KV, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    float mx = -1e38f, z = 0.0f;
    uint base = 0;
    if (span.begin < span.stop) {
        base = glimmer_panel_base<Sparse>(selected, tg.y, p.n_selected, span.begin);
        bfloat4 key[4];
        glimmer_load_panel<Bits, 128u>(kc, ks, kb, blk_k, p, tg.y, base, span.end, tid, key);
        glimmer_store_panel(stage, tid, key);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pos = span.begin; pos < span.stop; pos += 32u) {
        KV panel(stage, extents<int, 128, 32>(), array<int64_t, 2>{1, 128});
        auto scores = qk.template get_destination_cooperative_tensor<decltype(qt), KV, float>();
        qk.run(qt, panel, scores);
        S st((threadgroup float*)other, extents<int, 32, 64>(), array<int64_t, 2>{1, 32});
        scores.store(st);
        bfloat4 value[4];
        glimmer_load_panel<Bits, 128u>(vc, vs, vb, blk_v, p, tg.y, base, span.end, tid, value);
        if (!tid) atomic_store_explicit(rescale, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Match the single-token reduction order: four keys from each half per lane.
        const uint vec = r * 8u + (tid & 3u);
        const threadgroup float4* score = (const threadgroup float4*)other + vec;
        float4 a = score[0] * p.scale_log2, b = score[4] * p.scale_log2;
        if (base + 32u > whole_end || base < first) {
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const uint k = base + col + (j < 4u ? j : j + 12u);
                const uint slot = (k - p.start_pos) & 15u;
                const bool keep = tree && k >= p.start_pos
                    ? (visible & (1u << slot)) && p.start_pos + p.tree_pos_offsets[slot] >= first
                    : k >= first && k < last;
                if (k >= span.end || !keep) {
                    if (j < 4u) a[j] = -1e38f;
                    else b[j - 4u] = -1e38f;
                }
            }
        }
        const float4 ab = max(a, b);
        float hi = max(max(ab.x, ab.y), max(ab.z, ab.w));
        hi = max(hi, simd_shuffle_xor(hi, 1u));
        hi = max(hi, simd_shuffle_xor(hi, 2u));
        // The normaliser need not be the exact maximum. Allow eight bits of
        // headroom before shifting it. FP16 weights stay below 256, and the
        // common factor cancels in both O / z and the split log-normaliser.
        hi = hi > mx + 8.0f ? hi : mx;
        const float shift = max(hi, -1e30f);
        a = fast::exp2(a - shift);
        b = fast::exp2(b - shift);
        ((threadgroup half4*)probs)[vec] = half4(a);
        ((threadgroup half4*)probs)[vec + 4u] = half4(b);
        float sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        const float factor = fast::exp2(mx - hi);
        z = fma(z, factor, sum);
        if (!col) {
            alpha[r] = factor;
            if (hi != mx && pos != span.begin)
                atomic_store_explicit(rescale, 1u, memory_order_relaxed);
        }
        mx = hi;
        glimmer_store_panel(stage, tid, value);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Overlap the next K expansion with PV. No lane needs the scores now.
        if (pos + 32u < span.stop) {
            base = glimmer_panel_base<Sparse>(selected, tg.y, p.n_selected, pos + 32u);
            bfloat4 key[4];
            glimmer_load_panel<Bits, 128u>(kc, ks, kb, blk_k, p, tg.y, base, span.end, tid, key);
            glimmer_store_panel(other, tid, key);
        }
        if (atomic_load_explicit(rescale, memory_order_relaxed)) {
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i)
                acc[i] *= alpha[acc.get_multidimensional_index(i)[1]];
        }
        // The value panel has replaced the key panel at the same address.
        pv.run(pt, panel, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat* tmp = stage;
        stage = other;
        other = tmp;
    }

    const uint part = tg.z * p.n_heads * p.T + first_row;
    if (!col) {
        inv_sum[r] = 1.0f / max(z, 1e-30f);
        if (p.n_splits > 1u && r >= skip) lse[part + r] = mx + log2(max(z, 1e-30f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint row = idx[1], d = idx[0];
        if (row < skip) continue;
        const float y = acc[i] * inv_sum[row];
        if (p.n_splits > 1u) {
            partial[(part + row) * 128u + d] = y;
        } else {
            const uint token = (first_row + row) % p.T;
            const uint head = (first_row + row) / p.T;
            const float g = float(gate[token * p.gate_stride + p.gate_off + head * 128u + d]);
            out[(token * p.n_heads + head) * 128u + d] = bfloat(y / (1.0f + precise::exp(-g)));
        }
    }
}

#define GLIMMER_SDPA_ARGS \
    device bfloat* q [[buffer(0)]], \
    const device void* k_cache [[buffer(1)]], \
    const device bfloat* k_scale [[buffer(2)]], \
    const device bfloat* k_bias [[buffer(3)]], \
    const device void* v_cache [[buffer(4)]], \
    const device bfloat* v_scale [[buffer(5)]], \
    const device bfloat* v_bias [[buffer(6)]], \
    const device bfloat* blk_k [[buffer(7)]], \
    const device bfloat* blk_v [[buffer(8)]], \
    const device bfloat* gate [[buffer(9)]], \
    device float* o_part [[buffer(10)]], \
    device float* lse_part [[buffer(11)]], \
    device bfloat* out_bf16 [[buffer(12)]], \
    constant GlimmerSdpaParams& p [[buffer(13)]], \
    const device uint* selected [[buffer(14)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint nsg [[simdgroups_per_threadgroup]]

#define GLIMMER_SDPA_INPUTS q, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias, blk_k, blk_v, \
    gate, o_part, lse_part, out_bf16, p, selected, tg_id

#define DEF_GLIMMER_SDPA(NAME, BITS, HD, SPARSE) \
kernel void NAME(GLIMMER_SDPA_ARGS) { \
    threadgroup uint4 tg_k[4u * HD], tg_v[4u * HD]; \
    impl_glimmer_sdpa_nax_splitk_gate<BITS, HD, SPARSE>(GLIMMER_SDPA_INPUTS, sg, lane, nsg, \
        (threadgroup bfloat*)tg_k, (threadgroup bfloat*)tg_v); \
}

#define DEF_GLIMMER_SDPA64(NAME, BITS, HD, SPARSE) \
kernel void NAME(GLIMMER_SDPA_ARGS) { \
    threadgroup uint4 plane[2][512]; \
    threadgroup half probs[64 * 32]; \
    threadgroup float alpha[64], inv_sum[64]; \
    threadgroup atomic_uint rescale; \
    glimmer_sdpa_64<BITS, SPARSE>(GLIMMER_SDPA_INPUTS, sg * 32u + lane, \
        (threadgroup bfloat*)plane[0], (threadgroup bfloat*)plane[1], probs, alpha, inv_sum, &rescale); \
}

#define GLIMMER_SDPA_KV(DEF, PREFIX, HD) \
    DEF(PREFIX##_bf16, 0u, HD, false) \
    DEF(PREFIX##_q8,   8u, HD, false) \
    DEF(PREFIX##_q4,   4u, HD, false) \
    DEF(PREFIX##_sparse_bf16, 0u, HD, true) \
    DEF(PREFIX##_sparse_q8,   8u, HD, true) \
    DEF(PREFIX##_sparse_q4,   4u, HD, true)

GLIMMER_SDPA_KV(DEF_GLIMMER_SDPA, glimmer_sdpa_nax_splitk_gate_hd64,   64u)
GLIMMER_SDPA_KV(DEF_GLIMMER_SDPA, glimmer_sdpa_nax_splitk_gate,       128u)
GLIMMER_SDPA_KV(DEF_GLIMMER_SDPA, glimmer_sdpa_nax_splitk_gate_hd256, 256u)
GLIMMER_SDPA_KV(DEF_GLIMMER_SDPA64, glimmer_sdpa_nax_splitk_gate_m64, 128u)
#endif

// Merge up to 64 base-2 log-normalisers, with two split weights per lane.
kernel void glimmer_sdpa_merge_gate_bf16(
    const device float*         o_part   [[buffer(0)]],
    const device float*         lse_part [[buffer(1)]],
    const device bfloat*        gate     [[buffer(2)]],
    device bfloat*              out_bf16 [[buffer(3)]],
    constant GlimmerSdpaParams& p        [[buffer(4)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk / p.n_heads;
    const uint h = blk % p.n_heads;
    const uint row = h * p.T + t;
    const uint stride = p.n_heads * p.T;
    const uint n = p.n_splits;
    const float x0 = lane < n ? lse_part[lane * stride + row] : -1e38f;
    const float x1 = lane + 32u < n ? lse_part[(lane + 32u) * stride + row] : -1e38f;
    const float peak = simd_max(max(x0, x1));
    const float w0 = x0 > -1e30f ? fast::exp2(x0 - peak) : 0.0f;
    const float w1 = x1 > -1e30f ? fast::exp2(x1 - peak) : 0.0f;
    const float mass = max(simd_sum(w0 + w1), 1e-30f);
    const float norm0 = w0 / mass;
    const float norm1 = w1 / mass;
    float y = 0;
    for (uint s = 0; s < min(n, 32u); ++s) {
        const float v = o_part[(row + s * stride) * p.head_dim + tid];
        y = fma(v, simd_shuffle(norm0, ushort(s)), y);
    }
    for (uint s = 32u; s < n; ++s) {
        const float v = o_part[(row + s * stride) * p.head_dim + tid];
        y = fma(v, simd_shuffle(norm1, ushort(s - 32u)), y);
    }
    const float g = float(gate[t * p.gate_stride + p.gate_off + h * p.head_dim + tid]);
    out_bf16[blk * p.head_dim + tid] = bfloat(y / (1.0f + precise::exp(-g)));
}

// ============================================================================
// 4. Fused SwiGLU (fused [T, 2*I] Gate+Up OR split Gate, Up)
// ============================================================================

// Grid: (ceil(I / 1024), T, 1), TG: (256, 1, 1)
kernel void glimmer_swiglu_bf16(
    const device bfloat4*          gate_up [[buffer(0)]],
    device bfloat4*                out     [[buffer(1)]],
    constant GlimmerSwiGLUParams& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.y;
    const uint i = gid.x;
    if (t >= p.T || i >= (p.I / 4)) return;
    const ulong row = (ulong)t * (p.gu_stride / 4);
    const float4 g = (float4)gate_up[row + i];
    const float4 u = (float4)gate_up[row + (p.up_offset / 4) + i];
    const float4 silu_g = g / (1.0f + metal::precise::exp(-g));
    out[(ulong)t * (p.I / 4) + i] = bfloat4(silu_g * u);
}

// ============================================================================
// 5. Exact Logit Softcap + Optional Fused Argmax & Top-K
// ============================================================================

// Exact `tanh(x * output_multiplier / softcap) * softcap` (safe in-place: out == in).
// When `write_argmax != 0`, also outputs per-chunk argmax into part_ids[T, n_parts] / part_vals[T, n_parts].
// Grid: (n_parts, T, 1), TG: (256, 1, 1)
kernel void glimmer_logit_softcap_f32(
    const device float*            in_logits  [[buffer(0)]],
    device float*                  out_logits [[buffer(1)]],
    device uint*                   part_ids   [[buffer(2)]],
    device float*                  part_vals  [[buffer(3)]],
    constant GlimmerSoftcapParams& p          [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    const uint tid = tid2.x;
    if (t >= p.T || blk >= p.n_parts) return;

    const uint V = p.V;
    const uint chunk = ((V + p.n_parts - 1u) / p.n_parts + 3u) & ~3u;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const device float* src = in_logits + (ulong)t * V;
    device float* dst = out_logits + (ulong)t * V;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    const float cap = p.softcap;
    for (uint i = lo + 4u * tid; i < hi; i += 1024u) {
        if ((V & 3u) == 0u) {
            float4 v = *(const device float4*)(src + i) * p.output_multiplier;
            if (cap > 0.0f) v = metal::precise::tanh(v / cap) * cap;
            *(device float4*)(dst + i) = v;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                if (v[j] > best_v) { best_v = v[j]; best_i = i + j; }
            }
        } else {
            for (uint j = i; j < min(hi, i + 4u); ++j) {
                const float v = src[j] * p.output_multiplier;
                dst[j] = cap > 0.0f ? metal::precise::tanh(v / cap) * cap : v;
                if (dst[j] > best_v) { best_v = dst[j]; best_i = j; }
            }
        }
    }

    if (p.write_argmax == 0u) return;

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
        part_ids[(ulong)t * p.n_parts + blk] = gi;
        part_vals[(ulong)t * p.n_parts + blk] = gv;
    }
}

// 2-Pass Top-K (K <= 32) on softcapped logits:
// Pass 1: Grid (n_parts, T, 1), TG (256, 1, 1) -> part_ids[T, n_parts, K], part_vals[T, n_parts, K].
kernel void glimmer_logit_topk_part_f32(
    const device float*            logits    [[buffer(0)]],
    device uint*                   part_ids  [[buffer(1)]],
    device float*                  part_vals [[buffer(2)]],
    constant GlimmerSoftcapParams& p         [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    const uint tid = tid2.x;
    if (t >= p.T || blk >= p.n_parts) return;

    const uint K = min(p.top_k, 32u);
    const uint V = p.V;
    const uint chunk = (V + p.n_parts - 1u) / p.n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const device float* row = logits + (ulong)t * V;

    // Iterative top-K selection inside chunk using 256 threads + TG reduction
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup float chosen_v[32];
    threadgroup uint chosen_i[32];

    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = lo + tid; i < hi; i += 256u) {
            bool skip = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (i == chosen_i[prev]) { skip = true; break; }
            }
            if (!skip) {
                const float v = row[i];
                if (v > bv) { bv = v; bi = i; }
            }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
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
            chosen_v[k] = gv;
            chosen_i[k] = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < K) {
        const ulong off = ((ulong)t * p.n_parts + blk) * K + tid;
        part_ids[off] = chosen_i[tid];
        part_vals[off] = chosen_v[tid];
    }
}

// Pass 2: Grid (T, 1, 1), TG (256, 1, 1) -> out_ids[T, K], out_vals[T, K].
kernel void glimmer_logit_topk_merge_f32(
    const device uint*             part_ids  [[buffer(0)]],
    const device float*            part_vals [[buffer(1)]],
    device uint*                   out_ids   [[buffer(2)]],
    device float*                  out_vals  [[buffer(3)]],
    constant GlimmerSoftcapParams& p         [[buffer(4)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const uint K = min(p.top_k, 32u);
    const uint total = p.n_parts * K;
    const device uint* pi = part_ids + (ulong)t * total;
    const device float* pv = part_vals + (ulong)t * total;

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup uint tg_pos[8];
    threadgroup uint used_pos[32];

    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bp = 0xFFFFFFFFu;
        for (uint idx = tid; idx < total; idx += 256u) {
            bool skip = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (idx == used_pos[prev]) { skip = true; break; }
            }
            if (!skip) {
                const float v = pv[idx];
                const uint id = pi[idx];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = idx; }
            }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        const uint sp = simd_min((bv == sm && bi == si) ? bp : 0xFFFFFFFFu);
        if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; tg_pos[sg] = sp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = tg_v[0];
            uint gi = tg_i[0];
            uint gp = tg_pos[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) {
                    gv = tg_v[s];
                    gi = tg_i[s];
                    gp = tg_pos[s];
                }
            }
            used_pos[k] = gp;
            out_ids[(ulong)t * K + k] = gi;
            out_vals[(ulong)t * K + k] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 6. Zero-Copy Target Layer Tap Capture (`LayerOutputs` for DFlash-2)
// ============================================================================

// Grid: (ceil(H / 1024), T, 1), TG: (256, 1, 1)
kernel void glimmer_copy_tap_bf16(
    const device bfloat4*          h_in    [[buffer(0)]],
    device bfloat4*                tap_out [[buffer(1)]],
    constant GlimmerTapCopyParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.y;
    const uint d = gid.x;
    if (t >= p.T || d >= (p.H / 4)) return;
    const ulong dst = (p.layout == 0u)
        ? ((((ulong)p.tap_slot * p.T + t) * (p.H / 4)) + d)
        : ((((ulong)t * p.n_taps + p.tap_slot) * (p.H / 4)) + d);
    tap_out[dst] = h_in[(ulong)t * (p.H / 4) + d];
}

// ============================================================================
// 7. Eight-weight vector decoders shared by GEMV and NAX
// ============================================================================

// Modes 1 and 2 are dense BF16 and FP16. Modes 3 and 4 specialise affine
// unpacking. The variable-rate path handles 5/6/8. Modes 12 and 16 are BF12
// and ZP16. The output flag selects storage, never the parameter precision.
struct GlimmerLinearParams {
    uint T, M, K, aux;
    uint bits, flags;
    float multiplier, softcap;
};

inline void glimmer_store_linear(device void* y, ulong i, float v, constant GlimmerLinearParams& d) {
    if (d.flags & 4u) {
        v *= d.multiplier;
        if (d.softcap > 0.f) v = metal::precise::tanh(v / d.softcap) * d.softcap;
        ((device float*)y)[i] = v;
    } else {
        ((device bfloat*)y)[i] = bfloat(v);
    }
}

inline float glimmer_parameter(const device uint* p, ulong i, uint fp16) {
    return fp16 ? float(((const device half*)p)[i]) : float(((const device bfloat*)p)[i]);
}

// Reconstruct both BF16 bit patterns, including the signed one-ULP correction.
inline float2 glimmer_zp16_unpack_sb(ushort raw, const device uint* lut) {
    const uint code = raw;
    const uint entry = lut[code >> 8u];
    const uint s = ((code & 0x80u) << 8u) | ((entry & 255u) << 7u) | (code & 127u);
    const float scale = as_type<float>(s << 16u);
    const uint z = (entry >> 8u) & 255u;
    const int delta = int(char(entry >> 16u));
    const uint product = as_type<uint>(-float(z) * scale);
    const uint b = ((product + 0x7fffu + ((product >> 16u) & 1u)) >> 16u) + uint(delta);
    return float2(scale, z ? as_type<float>(b << 16u) : 0.0f);
}

inline bfloat4 glimmer_bf12_unpack(uint sm, uint c, ushort base) {
    ushort4 s = ushort4(as_type<uchar4>(sm));
    ushort4 e = ushort4(c, c >> 4u, c >> 8u, c >> 12u) & ushort(15u);
    ushort4 h = ((s & ushort(128u)) << 8u) | (s & ushort(127u)) | (base + (e << 7u));
    return as_type<bfloat4>(select(h, ushort4(0), e == ushort(15)));
}

struct GlimmerWeight8 {
    float4 lo, hi;
};

template <uint Mode, bool Nax>
inline GlimmerWeight8 glimmer_weights(
    const device uint* codes, const device uint* scales, const device uint* bias,
    constant GlimmerLinearParams& d, uint row, uint col, uint lane
) {
    const ulong i = (ulong)row * d.K + col;
    if constexpr (Mode == 1 || Mode == 2) {
        if constexpr (Mode == 1) {
            auto v = (const device bfloat4*)codes + (i >> 2);
            return {float4(v[0]), float4(v[1])};
        } else {
            auto v = (const device half4*)codes + (i >> 2);
            return {float4(v[0]), float4(v[1])};
        }
    } else if constexpr (Mode == 12) {
        uint2 sm = ((const device uint2*)codes)[i >> 3];
        uint c = scales[i >> 3];
        ushort base = ushort(d.aux << 7);
        return {float4(glimmer_bf12_unpack(sm.x, c, base)),
                float4(glimmer_bf12_unpack(sm.y, c >> 16, base))};
    } else {
        float2 sb = 0;
        if constexpr (Mode == 16) {
            // Eight lanes per G64 group in GEMV, four per 32-column NAX panel.
            const uint leader = lane & ~(Nax ? 3u : 7u);
            if (lane == leader)
                sb = glimmer_zp16_unpack_sb(((const device ushort*)scales)[i >> 6], bias);
            sb = simd_shuffle(sb, leader);
        } else {
            // G32/G64/G128 align to 4/8/16 lanes. Never divide a 64-bit
            // weight index by a runtime group size on the GPU.
            const uint leader = lane & ~(Nax ? 3u : ((d.aux >> 3u) - 1u));
            if (lane == leader) {
                const ulong g = i >> ctz(d.aux);
                sb = float2(glimmer_parameter(scales, g, d.flags & 1u),
                            glimmer_parameter(bias, g, d.flags & 2u));
            }
            sb = simd_shuffle(sb, leader);
        }

        if constexpr (Mode == 3 || Mode == 4 || Mode == 16) {
            constexpr uint b = Mode == 3 ? 3 : 4;
            constexpr ushort mask = (1u << b) - 1;
            uint pack;
            if constexpr (Mode == 3) {
                // Four lanes consume three aligned words. The last lane only
                // needs the upper 24 bits of the third word.
                const uint sub = lane & 3u;
                const uint word = codes[(i >> 5) * 3 + min(sub, 2u)];
                const uint prev = simd_shuffle_up(word, 1u);
                const uint shift = sub * 8u;
                pack = sub ? (prev >> (32u - shift)) | (word << shift) : word;
            } else {
                pack = codes[i >> 3];
            }
            const ushort4 lo = ushort4(pack, pack >> b, pack >> (2*b), pack >> (3*b)) & mask;
            const ushort4 hi = ushort4(pack >> (4*b), pack >> (5*b), pack >> (6*b), pack >> (7*b)) & mask;
            if constexpr (Mode == 16) {
                return {float4(fma(half4(lo), half(sb.x), half(sb.y))),
                        float4(fma(half4(hi), half(sb.x), half(sb.y)))};
            } else {
                return {fma(float4(lo), sb.x, sb.y), fma(float4(hi), sb.x, sb.y)};
            }
        } else {
            const uint bits = d.bits;
            const device uchar* q = (const device uchar*)codes + (i >> 3) * bits;
            uint a = uint(q[0]) | (uint(q[1]) << 8) | (uint(q[2]) << 16) | (uint(q[3]) << 24);
            uint b = q[4];
            if (bits >= 6) b |= uint(q[5]) << 8;
            if (bits == 8) b |= (uint(q[6]) << 16) | (uint(q[7]) << 24);
            else b = (b << (32u - 4u * bits)) | (a >> (4u * bits));
            const uint4 shifts = uint4(0, 1, 2, 3) * bits;
            const uint mask = (1u << bits) - 1u;
            return {fma(float4((uint4(a) >> shifts) & mask), sb.x, sb.y),
                    fma(float4((uint4(b) >> shifts) & mask), sb.x, sb.y)};
        }
    }
}

inline float glimmer_escape_sum(
    const device bfloat* x, const device uint* esc, const device uint* ptr,
    uint row, uint lane, uint stride
) {
    float sum = 0.0f;
    for (uint i = ptr[row] + lane; i < ptr[row + 1]; i += stride) {
        const uint e = esc[i];
        sum = fma(as_type<float>(e & 0xffff0000u), float(x[e & 65535u]), sum);
    }
    return sum;
}

// Two rows per SIMD group. Decode each weight vector once for the whole panel.
template <uint Mode, uint TT>
inline void glimmer_gemv(
    const device bfloat* x, const device uint* codes, const device uint* scales,
    const device uint* bias, const device uint* ptr, device void* y,
    constant GlimmerLinearParams& d, uint tg, uint tid
) {
    const uint r = tg * 8u + (tid >> 5u) * 2u;
    if (r >= d.M) return;
    const uint lane = tid & 31u;
    float2 acc[TT] = {};
    for (uint c = lane * 8u; c < d.K; c += 256u) {
        const auto a = glimmer_weights<Mode, false>(codes, scales, bias, d, r, c, lane);
        const auto b = glimmer_weights<Mode, false>(codes, scales, bias, d, min(r + 1, d.M - 1), c, lane);
        #pragma unroll
        for (uint t = 0; t < TT; ++t) {
            const device bfloat4* v = (const device bfloat4*)(x + (ulong)t * d.K + c);
            const float4 lo = float4(v[0]), hi = float4(v[1]);
            acc[t] += float2(dot(a.lo, lo) + dot(a.hi, hi), dot(b.lo, lo) + dot(b.hi, hi));
        }
    }
    #pragma unroll
    for (uint t = 0; t < TT; ++t) {
        if constexpr (Mode == 12) {
            const device bfloat* xt = x + (ulong)t * d.K;
            acc[t].x += glimmer_escape_sum(xt, bias, ptr, r, lane, 32);
            if (r + 1 < d.M) acc[t].y += glimmer_escape_sum(xt, bias, ptr, r + 1, lane, 32);
        }
        float2 v = simd_sum(acc[t]);
        if (!lane) {
            glimmer_store_linear(y, (ulong)t * d.M + r, v.x, d);
            if (r + 1 < d.M) glimmer_store_linear(y, (ulong)t * d.M + r + 1, v.y, d);
        }
    }
}

#define GLIMMER_LINEAR_ARGS \
    const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]], \
    const device uint* sc [[buffer(2)]], const device uint* bi [[buffer(3)]], \
    const device uint* ptr [[buffer(4)]], device void* y [[buffer(5)]], \
    constant GlimmerLinearParams& d [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_position_in_threadgroup]]

#define GLIMMER_GEMV(NAME, MODE, TT) \
kernel void NAME(GLIMMER_LINEAR_ARGS) { glimmer_gemv<MODE, TT>(x, w, sc, bi, ptr, y, d, tg, tid); }

#define GLIMMER_GEMV_PANEL(TT) \
    GLIMMER_GEMV(glimmer_zp16_q4_g64_t##TT##_bf16, 16, TT) \
    GLIMMER_GEMV(glimmer_bf12_t##TT, 12, TT) \
    GLIMMER_GEMV(glimmer_q3_t##TT, 3, TT) \
    GLIMMER_GEMV(glimmer_q4_t##TT, 4, TT) \
    GLIMMER_GEMV(glimmer_affine_gvar_t##TT, 0, TT) \
    GLIMMER_GEMV(glimmer_dense_bf16_t##TT, 1, TT) \
    GLIMMER_GEMV(glimmer_dense_f16_t##TT, 2, TT)

GLIMMER_GEMV_PANEL(1)
GLIMMER_GEMV_PANEL(2)
GLIMMER_GEMV_PANEL(3)
GLIMMER_GEMV_PANEL(4)
GLIMMER_GEMV_PANEL(5)
GLIMMER_GEMV_PANEL(6)
GLIMMER_GEMV_PANEL(7)
GLIMMER_GEMV_PANEL(8)

#if __METAL_VERSION__ >= 400
// Double-buffered BM x 32 x 32. Four lanes produce one contiguous row.
// The next tile can be decoded while NAX consumes the previous tile.
template <uint Mode, int BM, typename Scalar>
inline void glimmer_linear_nax(
    const device bfloat* x, const device uint* codes, const device uint* scales,
    const device uint* bias, const device uint* ptr, device void* y,
    constant GlimmerLinearParams& d, uint tg, uint tid,
    threadgroup Scalar weights[2][32 * 32], threadgroup Scalar inputs[2][BM * 32]
) {
    using V4 = metal::vec<Scalar, 4>;
    using X = tensor<threadgroup Scalar, extents<int, 32, BM>, tensor_inline>;
    using W = tensor<threadgroup Scalar, extents<int, 32, 32>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto out = op.template get_destination_cooperative_tensor<X, W, float>();
    #pragma unroll
    for (uint i = 0; i < out.get_capacity(); ++i) out[i] = 0.f;

    const uint row = tg * 32 + (tid >> 2);
    const uint c = (tid & 3u) * 8u;
    const uint t = tid >> 3;
    const uint xc = (tid & 7u) * 4u;
    auto fill_tile = [&](uint slot, uint k) {
        if (t < BM) {
            *(threadgroup V4*)(inputs[slot] + tid * 4u) = t < d.T
                ? V4(*(const device bfloat4*)(x + (ulong)t * d.K + k + xc)) : V4(0);
        }
        const auto w = glimmer_weights<Mode, true>(
            codes, scales, bias, d, min(row, d.M - 1u), k + c, tid & 31u);
        threadgroup V4* dest = (threadgroup V4*)(weights[slot] + tid * 8u);
        dest[0] = V4(w.lo);
        dest[1] = V4(w.hi);
    };
    auto multiply = [&](uint slot) {
        X a(inputs[slot], extents<int, 32, BM>(), array<int64_t, 2>{1, 32});
        W b(weights[slot], extents<int, 32, 32>(), array<int64_t, 2>{1, 32});
        op.run(a, b, out);
    };
    uint cur = 0;
    fill_tile(cur, 0);
    for (uint k = 32u; k < d.K; k += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fill_tile(cur ^ 1u, k);
        multiply(cur);
        cur ^= 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    multiply(cur);
    #pragma unroll
    for (uint i = 0; i < out.get_capacity(); ++i) {
        if (!out.is_valid_element(i)) continue;
        const auto idx = out.get_multidimensional_index(i);
        const uint m = tg * 32 + idx[0], tok = idx[1];
        if (tok < d.T && m < d.M) {
            float v = out[i];
            if constexpr (Mode == 12)
                v += glimmer_escape_sum(x + (ulong)tok * d.K, bias, ptr, m, 0, 1);
            glimmer_store_linear(y, (ulong)tok * d.M + m, v, d);
        }
    }
}

#define GLIMMER_NAX(NAME, MODE, BM, SCALAR) \
kernel void glimmer_nax##BM##_##NAME(GLIMMER_LINEAR_ARGS) { \
    threadgroup SCALAR w_tile[2][32 * 32], x_tile[2][BM * 32]; \
    glimmer_linear_nax<MODE, BM, SCALAR>(x, w, sc, bi, ptr, y, d, tg, tid, w_tile, x_tile); \
}
#define GLIMMER_NAX_PANEL(BM) \
    GLIMMER_NAX(zp16, 16, BM, half) \
    GLIMMER_NAX(bf12, 12, BM, bfloat) \
    GLIMMER_NAX(q3, 3, BM, half) \
    GLIMMER_NAX(q4, 4, BM, half) \
    GLIMMER_NAX(affine_gvar, 0, BM, half) \
    GLIMMER_NAX(dense_bf16, 1, BM, bfloat) \
    GLIMMER_NAX(dense_f16, 2, BM, half)

GLIMMER_NAX_PANEL(8)
GLIMMER_NAX_PANEL(16)
#endif

// ============================================================================
// Global NoPE block envelopes and query-dependent selection
// ============================================================================

struct GlimmerEnvParams {
    uint rows, head_dim, kv_cap, valid_len;  // Query rows per KV head
    uint from_blk, n_blocks, env_stride;     // Allocated stride in blocks
    uint sink, recent, k_mid;                // All three budgets count blocks
};

// One SIMD group writes 32-dim min/max bitplanes plus two 32-token INT8 centroids.
struct GlimmerEnvGroup {
    half2 base_step;
    uint lower[3], upper[3];
    half2 mean_scale;
    char mean0[32], mean1[32];
};
static_assert(sizeof(GlimmerEnvGroup) == 96, "Unexpected envelope padding");

template <uint Bits>
inline void glimmer_build_env(
    const device void* k, const device bfloat* scales, const device bfloat* biases,
    device GlimmerEnvGroup* env, constant GlimmerEnvParams& p, uint2 tg, uint sg, uint lane
) {
    const uint groups = p.head_dim / 32u;
    const uint block = p.from_blk + tg.x;
    const uint base_t = block * 64u;
    const uint end = min(base_t + 64u, p.valid_len);
    const uint c0 = min(32u, end - base_t);
    const uint c1 = end > base_t + 32u ? (end - base_t - 32u) : 0u;
    for (uint g = sg; g < groups; g += 4u) {
        float mn = INFINITY, mx = -INFINITY;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint t = base_t; t < end; ++t) {
            const uint i = (tg.y * p.kv_cap + t) * groups + g;
            float x;
            if constexpr (Bits == 0u) {
                x = float(((const device bfloat*)k)[i * 32u + lane]);
            } else {
                const uint word = ((const device uint*)k)[i * Bits + (lane * Bits / 32u)];
                const uint code = (word >> (lane * Bits % 32u)) & ((1u << Bits) - 1u);
                x = fma(float(code), float(scales[i]), float(biases[i]));
            }
            mn = min(mn, x);
            mx = max(mx, x);
            if (t - base_t < 32u) s0 += x;
            else s1 += x;
        }
        const float m0 = s0 / float(max(c0, 1u));
        const float m1 = c1 ? (s1 / float(c1)) : m0;
        const half sc0 = half(max(simd_max(abs(m0)) / 127.0f, 0x1p-14f));
        const half sc1 = half(max(simd_max(abs(m1)) / 127.0f, 0x1p-14f));
        const char q0 = char(int(clamp(rint(m0 / float(sc0)), -127.0f, 127.0f)));
        const char q1 = char(int(clamp(rint(m1 / float(sc1)), -127.0f, 127.0f)));
        // Enclose both the affine reconstruction and its BF16 value in the SDPA tile.
        if constexpr (Bits != 0u) {
            mn = min(mn, float(bfloat(mn)));
            mx = max(mx, float(bfloat(mx)));
        }
        const float lo = simd_min(mn), hi = simd_max(mx);
        half base = half(lo);
        if (float(base) > lo) base = nextafter(base, half(-INFINITY));
        const float a = float(base);
        half step = half(max((hi - a) / 7.0f, 0x1p-14f));
        // A small negative base can disappear when the FP32 sum rounds to hi.
        if (fma(7.0f, float(step), a) <= hi) step = nextafter(step, half(INFINITY));
        const float s = float(step);
        uint l = uint(clamp(floor((mn - a) / s), 0.0f, 7.0f));
        uint h = uint(clamp(ceil((mx - a) / s), 0.0f, 7.0f));
        // Correct a quotient that rounded onto the wrong side of an integer.
        if (l && fma(float(l), s, a) >= mn) --l;
        if (h < 7u && mx > a && fma(float(h), s, a) <= mx) ++h;
        device GlimmerEnvGroup& dst = env[(tg.y * p.env_stride + block) * groups + g];
        if (lane == 0u) {
            dst.base_step = half2(base, step);
            dst.mean_scale = half2(sc0, sc1);
        }
        dst.mean0[lane] = q0;
        dst.mean1[lane] = q1;
        #pragma unroll
        for (uint bit = 0; bit < 3; ++bit) {
            const uint low = (uint)(simd_vote::vote_t)simd_ballot((l & (1u << bit)) != 0u);
            const uint high = (uint)(simd_vote::vote_t)simd_ballot((h & (1u << bit)) != 0u);
            if (lane == 0u) {
                dst.lower[bit] = low;
                dst.upper[bit] = high;
            }
        }
    }
}

#define GLIMMER_ENV_BUILD(NAME, BITS) \
kernel void glimmer_global_env_build_##NAME( \
    const device void* k [[buffer(0)]], const device bfloat* scales [[buffer(1)]], \
    const device bfloat* biases [[buffer(2)]], device GlimmerEnvGroup* env [[buffer(3)]], \
    constant GlimmerEnvParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { glimmer_build_env<BITS>(k, scales, biases, env, p, tg, sg, lane); }

GLIMMER_ENV_BUILD(bf16, 0u)
GLIMMER_ENV_BUILD(q8, 8u)
GLIMMER_ENV_BUILD(q4, 4u)
#undef GLIMMER_ENV_BUILD

#if __METAL_VERSION__ >= 400
// Spread four successive bits of each plane to the low bit of four bytes.
inline uint glimmer_env_spread(uint bits, uint offset) {
    return (((bits >> offset) & 15u) * 0x00204081u) & 0x01010101u;
}

inline float4 glimmer_env_codes(const device uint* planes, uint offset) {
    const uint codes = glimmer_env_spread(planes[0], offset)
                    | (glimmer_env_spread(planes[1], offset) << 1u)
                    | (glimmer_env_spread(planes[2], offset) << 2u);
    return float4(as_type<uchar4>(codes));
}

// Score both [Q, |Q|] x [centre, radius]^T and max(Q x mean0^T, Q x mean1^T) in one pass.
// Plane 2*h holds box upper bounds; plane 2*h+1 holds 32-token centroid scores.
template <uint HD>
inline void glimmer_score_env_tiles(
    const device bfloat* q, const device GlimmerEnvGroup* env, device float* upper,
    constant GlimmerEnvParams& p, uint3 tg, uint tid,
    threadgroup bfloat* qt, threadgroup half* kt
) {
    using namespace mpp::tensor_ops;
    using tile = extents<int, 64, 64>;
    using tile32 = extents<int, 32, 64>;
    using Q = tensor<threadgroup bfloat, tile, tensor_inline>;
    using K = tensor<threadgroup half, tile, tensor_inline>;
    using Q32 = tensor<threadgroup bfloat, tile32, tensor_inline>;
    using K32 = tensor<threadgroup half, tile32, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc32 = matmul2d_descriptor(64, 64, 32, false, true, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> mm;
    matmul2d<desc32, execution_simdgroups<8>> mm32;
    auto acc = mm.template get_destination_cooperative_tensor<Q, K, float>();
    auto acc_m0 = mm32.template get_destination_cooperative_tensor<Q32, K32, float>();
    auto acc_m1 = mm32.template get_destination_cooperative_tensor<Q32, K32, float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    #pragma unroll
    for (uint i = 0; i < acc_m0.get_capacity(); ++i) { acc_m0[i] = 0.0f; acc_m1[i] = 0.0f; }

    const uint dim = HD == 0u ? p.head_dim : HD;
    const uint row = tg.y * 64u, col = tg.x * 64u;
    const uint r = tg.z * p.rows + min(row + tid / 4u, p.rows - 1u);
    const uint b = tg.z * p.env_stride + min(col + tid / 4u, p.n_blocks - 1u);
    const uint d = (tid & 3u) * 8u;
    const uint dst = (tid / 4u) * 64u + d;
    for (uint g = 0; g < dim / 32u; ++g) {
        const device GlimmerEnvGroup& e = env[b * (dim / 32u) + g];
        const float2 a = float2(e.base_step);
        const float2 ms = float2(e.mean_scale);
        const ushort4 signless(0x7fffu);
        #pragma unroll
        for (uint j = 0; j < 8u; j += 4u) {
            const ushort4 x = *(const device ushort4*)(q + r * dim + g * 32u + d + j);
            *(threadgroup ushort4*)(qt + dst + j) = x;
            *(threadgroup ushort4*)(qt + dst + j + 32u) = x & signless;
            const float4 l = glimmer_env_codes(e.lower, d + j);
            const float4 h = glimmer_env_codes(e.upper, d + j);
            const float4 c = a.x + (0.5f * a.y) * (h + l);
            const half4 centre = half4(c);
            // Compensate for centre rounding, then round the radius outwards.
            const float4 rad = (0.5f * a.y) * (h - l) + abs(c - float4(centre));
            const half4 radius = half4(rad);
            *(threadgroup half4*)(kt + dst + j) = centre;
            *(threadgroup ushort4*)(kt + dst + j + 32u) =
                as_type<ushort4>(radius) + ushort4(float4(radius) < rad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q x(qt, tile(), array<int64_t, 2>{1, 64});
        K y(kt, tile(), array<int64_t, 2>{1, 64});
        mm.run(x, y, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0; j < 8u; j += 4u) {
            const char4 m0c = *(const device char4*)(e.mean0 + d + j);
            const char4 m1c = *(const device char4*)(e.mean1 + d + j);
            *(threadgroup half4*)(kt + dst + j) = half4(float4(m0c) * ms.x);
            *(threadgroup half4*)(kt + dst + j + 32u) = half4(float4(m1c) * ms.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q32 x32(qt, tile32(), array<int64_t, 2>{1, 64});
        K32 k0(kt, tile32(), array<int64_t, 2>{1, 64});
        K32 k1(kt + 32u, tile32(), array<int64_t, 2>{1, 64});
        mm32.run(x32, k0, acc_m0);
        mm32.run(x32, k1, acc_m1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < acc_m0.get_capacity(); ++i) acc_m0[i] = max(acc_m0[i], acc_m1[i]);
    const uint nr = min(64u, p.rows - row), nc = min(64u, p.n_blocks - col);
    auto out_box = tensor(upper + ((2u * tg.z) * p.rows + row) * p.n_blocks + col,
                          dextents<int, 2>{int(nc), int(nr)}, array<int, 2>{1, int(p.n_blocks)});
    auto out_mean = tensor(upper + ((2u * tg.z + 1u) * p.rows + row) * p.n_blocks + col,
                           dextents<int, 2>{int(nc), int(nr)}, array<int, 2>{1, int(p.n_blocks)});
    if (nr == 64u && nc == 64u) {
        acc.store(out_box.slice<64, 64>(0, 0));
        acc_m0.store(out_mean.slice<64, 64>(0, 0));
    } else {
        acc.store(out_box);
        acc_m0.store(out_mean);
    }
}

#define GLIMMER_ENV_SCORE(NAME, HD) \
kernel void NAME( \
    const device bfloat* q [[buffer(0)]], const device GlimmerEnvGroup* env [[buffer(1)]], \
    device float* upper [[buffer(2)]], constant GlimmerEnvParams& p [[buffer(3)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]] \
) { \
    threadgroup bfloat qt[64 * 64]; \
    threadgroup half kt[64 * 64]; \
    glimmer_score_env_tiles<HD>(q, env, upper, p, tg, tid, qt, kt); \
}

GLIMMER_ENV_SCORE(glimmer_global_env_score_nax, 128u)
GLIMMER_ENV_SCORE(glimmer_global_env_score, 0u)
#undef GLIMMER_ENV_SCORE
#endif

// Subtract an anchor before accumulating moments to avoid cancellation on flat rows.
// The common 1/sqrt(D) score scale cancels except in the z-score epsilon.
kernel void glimmer_global_env_stats(
    const device float* upper [[buffer(0)]], device float2* stats [[buffer(1)]],
    constant GlimmerEnvParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg.y * p.rows + tg.x;
    const device float* row = upper + r * p.n_blocks;
    const float anchor = row[0];
    float2 moments(0.0f);
    for (uint b = tid; b < p.n_blocks; b += 256u) {
        const float x = row[b] - anchor;
        moments += float2(x, x * x);
    }
    threadgroup float2 partial[8];
    moments = simd_sum(moments);
    if (lane == 0u) partial[sg] = moments;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        moments = simd_sum(lane < 8u ? partial[lane] : float2(0)) / float(p.n_blocks);
        const float sd = sqrt(max(0.0f, moments.y - moments.x * moments.x));
        if (lane == 0u) stats[r] = float2(anchor + moments.x, 1.0f / (sd + 1e-5f * sqrt(float(p.head_dim))));
    }
}

kernel void glimmer_global_env_reduce(
    const device float* upper [[buffer(0)]], const device float2* stats [[buffer(1)]],
    device float* scores [[buffer(2)]], constant GlimmerEnvParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint b = tg.x * 32u + lane;
    const bool middle = b >= p.sink && b < p.n_blocks - p.recent;
    float best = -INFINITY;
    if (middle) {
        for (uint i = sg; i < p.rows; i += 8u) {
            const uint rb = (2u * tg.y) * p.rows + i;
            const uint rm = (2u * tg.y + 1u) * p.rows + i;
            const float2 sb = stats[rb];
            const float2 sm = stats[rm];
            const float zb = (upper[rb * p.n_blocks + b] - sb.x) * sb.y;
            const float zm = (upper[rm * p.n_blocks + b] - sm.x) * sm.y;
            best = max(best, max(zm, 0.7f * zb));
        }
    }
    threadgroup float maxima[8][32];
    maxima[sg][lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && b < p.n_blocks) {
        #pragma unroll
        for (uint i = 1u; i < 8u; ++i) best = max(best, maxima[i][lane]);
        scores[tg.y * p.n_blocks + b] = best;
    }
}

// Monotone IEEE-754 key with a single rank for both signs of zero.
inline uint glimmer_float_to_ord_u32(float x) {
    const uint bits = as_type<uint>(x);
    return x == 0.0f ? 0x80000000u : ((bits >> 31u) ? ~bits : (bits | 0x80000000u));
}

inline uint glimmer_block_prefix(uint n, threadgroup uint* counts, uint sg, uint lane) {
    const uint prefix = simd_prefix_exclusive_sum(n);
    if (lane == 31u) counts[sg] = prefix + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint before = simd_sum(lane < sg ? counts[lane] : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before + prefix;
}

// Keep up to 4096 middle scores in registers. Stream larger contexts from memory.
// Consecutive thread ranges give stable ties and ascending output without a sort.
kernel void glimmer_global_block_topk_select(
    const device float* scores [[buffer(0)]], device uint* selected [[buffer(1)]],
    device uint* selected_count [[buffer(2)]], constant GlimmerEnvParams& p [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = p.sink + p.k_mid + p.recent;
    device uint* out = selected + head * n;
    if (head == 0u && tid == 0u) *selected_count = n;
    for (uint i = tid; i < p.sink; i += 512u) out[i] = i;
    for (uint i = tid; i < p.recent; i += 512u) out[p.sink + p.k_mid + i] = p.n_blocks - p.recent + i;
    if (p.k_mid == 0u) return;

    const uint middle = p.n_blocks - p.sink - p.recent;
    const uint width = max(8u, (middle + 511u) / 512u);
    const uint base = tid * width;
    const device float* src = scores + head * p.n_blocks + p.sink;
    uint keys[8];
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        keys[j] = base + j < middle ? glimmer_float_to_ord_u32(src[base + j]) : 0u;
    }
    auto key = [&](uint j) {
        return j < 8u ? keys[j] : glimmer_float_to_ord_u32(src[base + j]);
    };
    const uint len = min(width, middle - min(middle, base));
    threadgroup uint counts[16];
    uint cutoff = 0u, above = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint probe = cutoff | (1u << bit);
        uint count = 0u;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) count += uint(keys[j] >= probe);
        for (uint j = 8u; j < len; ++j) count += uint(key(j) >= probe);
        count = simd_sum(count);
        if (lane == 0u) counts[sg] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total = simd_sum(lane < 16u ? counts[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (total >= p.k_mid) cutoff = probe;
        else above = total;
    }

    uint equal = 0u, greater = 0u;
    for (uint j = 0; j < len; ++j) {
        const uint k = key(j);
        equal += uint(k == cutoff);
        greater += uint(k > cutoff);
    }
    const uint prior = glimmer_block_prefix(equal, counts, sg, lane);
    const uint ties = min(equal, p.k_mid - min(p.k_mid, above + prior));
    uint pos = p.sink + glimmer_block_prefix(greater + ties, counts, sg, lane);
    uint seen = 0u;
    for (uint j = 0; j < len; ++j) {
        const uint k = key(j);
        if (k > cutoff || (k == cutoff && seen < ties)) out[pos++] = p.sink + base + j;
        seen += uint(k == cutoff);
    }
}
