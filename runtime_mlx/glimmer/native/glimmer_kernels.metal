#include <metal_stdlib>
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
//      ZP16 Q4_G64, F32-output LM heads (Q8/Q4/BF12/ZP16), variable group-size
//      affine fallback, FWHT-128 input transform, and Cert4p1 / Cert5p1 heads

struct GlimmerDims4 {
    uint T;
    uint M;
    uint K;
    uint aux;
};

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

struct GlimmerEmbedParams {
    uint  T;
    uint  H;
    uint  vocab_size;
    float eps;
    uint  token_ids[16];
};

struct GlimmerPackQkvgParams {
    uint T;
    uint Q_dim;
    uint KV_dim;
    uint _pad;
};

struct GlimmerPrepQkvgParams {
    uint  T;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  start_pos;
    uint  swa_window;
    uint  kv_cap;
    uint  flags; // bit0: is_sliding, bit1: use_rope, bit2: stage_swa, bit3: write_gate
    float eps;
    float qk_scale_factor;
    uint  _pad0;
    uint  _pad1;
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
    uint  flags; // bit0: is_sliding, bit1: stage_swa
    uint  gate_stride;
    uint  gate_off;
    float scale_log2;
};

struct GlimmerSwiGLUParams {
    uint T;
    uint I;
    uint gu_stride;
    uint _pad;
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

struct GlimmerCertParams {
    uint T;
    uint M;
    uint K;
    uint flags;      // bit0: affine_mode (uses biases + group_size), bit1: x_is_f16
    uint group_size; // 64 for affine mode
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct GlimmerAffineVarParams {
    uint T;
    uint M;
    uint K;
    uint bits;
    uint group_size;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// ============================================================================
// 1. Embedding Gather + Scaleless RMSNorm, CenteredRMSNorm, Final RMSNorm
// ============================================================================

// Grid: (T, 1, 1), TG: (256, 1, 1)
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
    const uint H = p.H;
    const device bfloat* src = embed_table + (ulong)tok * H;
    device bfloat* dst = out + (ulong)row * H;

    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float v = (float)src[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) tot += red[s];
    const float inv = metal::precise::rsqrt(tot / (float)H + p.eps);
    for (uint i = tid; i < H; i += 256u) {
        dst[i] = (bfloat)((float)src[i] * inv);
    }
}

// Scaleless RMSNorm: y = rms_norm(x, eps) * scale_mult (FP32 accum).
// Grid: (N_rows, 1, 1), TG: (256, 1, 1)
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
    const uint D = p.D;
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
    for (uint s = 0u; s < 8u; ++s) tot += red[s];
    const float inv = metal::precise::rsqrt(tot / (float)D + p.eps) * p.scale_mult;
    for (uint i = tid; i < D; i += 256u) {
        yr[i] = (bfloat)((float)xr[i] * inv);
    }
}

// CenteredRMSNorm: y = rms_norm(x, eps) * (1.0f + w) in FP32 accumulation.
// Grid: (N_rows, 1, 1), TG: (256, 1, 1)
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
    const uint D = p.D;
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
    for (uint s = 0u; s < 8u; ++s) tot += red[s];
    const float inv = metal::precise::rsqrt(tot / (float)D + p.eps);

    if (p.w_is_f32 != 0u) {
        const device float* wf = (const device float*)w;
        for (uint i = tid; i < D; i += 256u) {
            yr[i] = (bfloat)((float)xr[i] * inv * (1.0f + wf[i]));
        }
    } else {
        const device bfloat* wb = (const device bfloat*)w;
        for (uint i = tid; i < D; i += 256u) {
            yr[i] = (bfloat)((float)xr[i] * inv * (1.0f + (float)wb[i]));
        }
    }
}

// Fused CenteredRMSNorm + residual add: out = residual + rms_norm(x, eps) * (1.0f + w) in FP32.
// Safe when `out == residual` (in-place update).
// Grid: (N_rows, 1, 1), TG: (256, 1, 1)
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
    const uint D = p.D;
    const device bfloat* xr = x + (ulong)row * D;
    const device bfloat* rr = residual + (ulong)row * D;
    device bfloat* yr = out + (ulong)row * D;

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
    for (uint s = 0u; s < 8u; ++s) tot += red[s];
    const float inv = metal::precise::rsqrt(tot / (float)D + p.eps);

    if (p.w_is_f32 != 0u) {
        const device float* wf = (const device float*)w;
        for (uint i = tid; i < D; i += 256u) {
            const float n = (float)xr[i] * inv * (1.0f + wf[i]);
            yr[i] = (bfloat)((float)rr[i] + n);
        }
    } else {
        const device bfloat* wb = (const device bfloat*)w;
        for (uint i = tid; i < D; i += 256u) {
            const float n = (float)xr[i] * inv * (1.0f + (float)wb[i]);
            yr[i] = (bfloat)((float)rr[i] + n);
        }
    }
}

// Standard (non-centered) RMSNorm for final `model.norm`: y = rms_norm(x, eps) * w in FP32.
// Grid: (N_rows, 1, 1), TG: (256, 1, 1)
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
    const uint D = p.D;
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
    for (uint s = 0u; s < 8u; ++s) tot += red[s];
    const float inv = metal::precise::rsqrt(tot / (float)D + p.eps);

    if (p.w_is_f32 != 0u) {
        const device float* wf = (const device float*)w;
        for (uint i = tid; i < D; i += 256u) {
            yr[i] = (bfloat)((float)xr[i] * inv * wf[i]);
        }
    } else {
        const device bfloat* wb = (const device bfloat*)w;
        for (uint i = tid; i < D; i += 256u) {
            yr[i] = (bfloat)((float)xr[i] * inv * (float)wb[i]);
        }
    }
}

// ============================================================================
// 2. Pack Unfused Q, K, V, Gate + Fused Prep QKVG (QK-norm + RoPE/NoPE + KV Store)
// ============================================================================

// Packs separate [T, Q_dim], [T, KV_dim], [T, KV_dim], [T, Q_dim] -> [T, 2*Q_dim + 2*KV_dim].
// Grid: (ceil(stride / 256), T, 1), TG: (256, 1, 1)
kernel void glimmer_pack_qkvg_bf16(
    const device bfloat*            q_in [[buffer(0)]],
    const device bfloat*            k_in [[buffer(1)]],
    const device bfloat*            v_in [[buffer(2)]],
    const device bfloat*            g_in [[buffer(3)]],
    device bfloat*                  qkvg [[buffer(4)]],
    constant GlimmerPackQkvgParams& p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.y;
    const uint c = gid.x;
    const uint Q = p.Q_dim;
    const uint KV = p.KV_dim;
    const uint stride = 2u * Q + 2u * KV;
    if (t >= p.T || c >= stride) return;

    bfloat val;
    if (c < Q) {
        val = q_in[(ulong)t * Q + c];
    } else if (c < Q + KV) {
        val = k_in[(ulong)t * KV + (c - Q)];
    } else if (c < Q + 2u * KV) {
        val = v_in[(ulong)t * KV + (c - Q - KV)];
    } else {
        val = g_in[(ulong)t * Q + (c - Q - 2u * KV)];
    }
    qkvg[(ulong)t * stride + c] = val;
}

// Fused QKVG prep: splits [T, Q_dim + 2*KV_dim + Q_dim], scaleless QK-norm + qk_scale_factor,
// conditional NeoX half-split RoPE (SWA) / NoPE (global), writes SWA ring or global BF16/Q8/Q4 KV!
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
    const uint stride = 2u * Q_dim + 2u * KV_dim;
    const ulong row_base = (ulong)t * stride;

    const bool is_sliding = (p.flags & 1u) != 0u;
    const bool use_rope = (p.flags & 2u) != 0u;
    const bool stage_swa = (p.flags & 4u) != 0u;
    const bool write_gate = (p.flags & 8u) != 0u;

    if (h_blk < n_heads) {
        const uint h = h_blk;
        const float qv = (float)qkvg[row_base + (ulong)h * hd + tid];
        if (write_gate) {
            gate_out[((ulong)t * n_heads + h) * hd + tid] = qkvg[row_base + Q_dim + 2u * KV_dim + (ulong)h * hd + tid];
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
            const float theta = (float)(p.start_pos + t) * inv_freq[f_idx];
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
    const float kv_raw = (float)qkvg[row_base + Q_dim + (ulong)h_kv * hd + tid];
    const bfloat vv = qkvg[row_base + Q_dim + KV_dim + (ulong)h_kv * hd + tid];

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
        const float theta = (float)(p.start_pos + t) * inv_freq[f_idx];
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
        rb_k[blk_off] = swa_k[ring_off];
        rb_v[blk_off] = swa_v[ring_off];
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
    if (t < p.n_keep || t >= p.T || tid >= p.head_dim) return;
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
// Supports SWA-2048 ring (BF16) AND global NoPE (BF16 / q8_0 / q4_0),
// T=1 single-token decode AND T=2..16 causal block verify.
// Each TG has 8 simdgroups (256 threads) covering up to 16 Q-heads (2 Q-heads/SG),
// amortizing K/V DRAM reads 16x across all 16 Q-heads per KV head!
// When n_splits == 1: fuses `* sigmoid(gate)` directly into `out_bf16[T, Q_dim]`.
// When n_splits > 1: writes `o_part[n_splits, n_heads, T, HD]` + `lse_part[n_splits, n_heads, T]`,
//                    followed by `glimmer_sdpa_merge_gate_bf16`.
// Grid: (n_q_groups, T * n_kv_heads, n_splits), TG: (256, 1, 1).

template <uint BITS, uint HD>
inline void impl_glimmer_sdpa_splitk_gate(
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
    uint3 tg_id,
    uint sg,
    uint lane,
    threadgroup float*   tg_k,
    threadgroup float*   tg_v
) {
    constexpr uint VEC = HD / 32u; // 2 (hd=64), 4 (hd=128), 8 (hd=256)
    constexpr uint NGRP = HD / 32u;

    const uint T = p.T;
    const uint n_heads = p.n_heads;
    const uint n_kv = p.n_kv_heads;
    const uint gqa = n_heads / n_kv;
    const uint q_grp = tg_id.x;
    const uint t = tg_id.y / n_kv;
    const uint h_kv = tg_id.y - t * n_kv;
    const uint sp = tg_id.z;
    if (t >= T || sp >= p.n_splits) return;

    const uint loc0 = q_grp * 16u + sg;
    const uint loc1 = loc0 + 8u;
    const bool has0 = (loc0 < gqa);
    const bool has1 = (loc1 < gqa);
    const uint hq0 = h_kv * gqa + min(loc0, gqa - 1u);
    const uint hq1 = h_kv * gqa + min(loc1, gqa - 1u);

    const uint d0 = lane * VEC;
    float q0[VEC], q1[VEC];
    float o0[VEC], o1[VEC];
    #pragma unroll
    for (uint e = 0u; e < VEC; ++e) {
        q0[e] = has0 ? (float)q[(((ulong)hq0 * T + t) * HD) + d0 + e] : 0.0f;
        q1[e] = has1 ? (float)q[(((ulong)hq1 * T + t) * HD) + d0 + e] : 0.0f;
        o0[e] = 0.0f;
        o1[e] = 0.0f;
    }
    float m0 = -1e38f, l0 = 0.0f;
    float m1 = -1e38f, l1 = 0.0f;

    const bool is_sliding = (p.flags & 1u) != 0u;
    const bool stage_swa = (p.flags & 2u) != 0u;
    const uint hi_k = p.start_pos + t + 1u;
    const uint lo_k = (is_sliding && hi_k > p.swa_window) ? (hi_k - p.swa_window) : 0u;
    const uint count = hi_k - lo_k;
    const uint chunk = (count + p.n_splits - 1u) / p.n_splits;
    const uint j_start = sp * chunk;
    const uint j_end = min(count, j_start + chunk);

    for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
        const uint j = j0 + sg;
        if (j < j_end) {
            const uint pk = lo_k + j;
            threadgroup float* dk = tg_k + sg * HD + d0;
            threadgroup float* dv = tg_v + sg * HD + d0;
            if (is_sliding) {
                if (stage_swa && pk >= p.start_pos) {
                    const ulong off = ((ulong)h_kv * T + (pk - p.start_pos)) * HD + d0;
                    #pragma unroll
                    for (uint e = 0u; e < VEC; ++e) {
                        dk[e] = (float)blk_k[off + e];
                        dv[e] = (float)blk_v[off + e];
                    }
                } else {
                    const uint slot = pk % p.swa_window;
                    const ulong off = ((ulong)h_kv * p.swa_window + slot) * HD + d0;
                    const device bfloat* kc = (const device bfloat*)k_cache + off;
                    const device bfloat* vc = (const device bfloat*)v_cache + off;
                    #pragma unroll
                    for (uint e = 0u; e < VEC; ++e) {
                        dk[e] = (float)kc[e];
                        dv[e] = (float)vc[e];
                    }
                }
            } else if (BITS == 0u) {
                const ulong off = ((ulong)h_kv * p.kv_cap + pk) * HD + d0;
                const device bfloat* kc = (const device bfloat*)k_cache + off;
                const device bfloat* vc = (const device bfloat*)v_cache + off;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) {
                    dk[e] = (float)kc[e];
                    dv[e] = (float)vc[e];
                }
            } else if (BITS == 8u) {
                const ulong row_kv = (ulong)h_kv * p.kv_cap + pk;
                const uint grp = d0 >> 5u;
                const ulong soff = row_kv * NGRP + grp;
                const float ks = (float)k_scale[soff], kb = (float)k_bias[soff];
                const float vs = (float)v_scale[soff], vb = (float)v_bias[soff];
                const device uint* kcu = (const device uint*)k_cache + row_kv * (HD >> 2u);
                const device uint* vcu = (const device uint*)v_cache + row_kv * (HD >> 2u);
                if constexpr (HD == 64u) {
                    const uint kw = (kcu[lane >> 1u] >> ((lane & 1u) * 16u));
                    const uint vw = (vcu[lane >> 1u] >> ((lane & 1u) * 16u));
                    dk[0] = (float)(kw & 255u) * ks + kb;
                    dk[1] = (float)((kw >> 8u) & 255u) * ks + kb;
                    dv[0] = (float)(vw & 255u) * vs + vb;
                    dv[1] = (float)((vw >> 8u) & 255u) * vs + vb;
                } else if constexpr (HD == 128u) {
                    const uint kw = kcu[lane];
                    const uint vw = vcu[lane];
                    dk[0] = (float)(kw & 255u) * ks + kb;
                    dk[1] = (float)((kw >> 8u) & 255u) * ks + kb;
                    dk[2] = (float)((kw >> 16u) & 255u) * ks + kb;
                    dk[3] = (float)(kw >> 24u) * ks + kb;
                    dv[0] = (float)(vw & 255u) * vs + vb;
                    dv[1] = (float)((vw >> 8u) & 255u) * vs + vb;
                    dv[2] = (float)((vw >> 16u) & 255u) * vs + vb;
                    dv[3] = (float)(vw >> 24u) * vs + vb;
                } else {
                    const uint2 kw = ((const device uint2*)kcu)[lane];
                    const uint2 vw = ((const device uint2*)vcu)[lane];
                    dk[0] = (float)(kw.x & 255u) * ks + kb;
                    dk[1] = (float)((kw.x >> 8u) & 255u) * ks + kb;
                    dk[2] = (float)((kw.x >> 16u) & 255u) * ks + kb;
                    dk[3] = (float)(kw.x >> 24u) * ks + kb;
                    dk[4] = (float)(kw.y & 255u) * ks + kb;
                    dk[5] = (float)((kw.y >> 8u) & 255u) * ks + kb;
                    dk[6] = (float)((kw.y >> 16u) & 255u) * ks + kb;
                    dk[7] = (float)(kw.y >> 24u) * ks + kb;
                    dv[0] = (float)(vw.x & 255u) * vs + vb;
                    dv[1] = (float)((vw.x >> 8u) & 255u) * vs + vb;
                    dv[2] = (float)((vw.x >> 16u) & 255u) * vs + vb;
                    dv[3] = (float)(vw.x >> 24u) * vs + vb;
                    dv[4] = (float)(vw.y & 255u) * vs + vb;
                    dv[5] = (float)((vw.y >> 8u) & 255u) * vs + vb;
                    dv[6] = (float)((vw.y >> 16u) & 255u) * vs + vb;
                    dv[7] = (float)(vw.y >> 24u) * vs + vb;
                }
            } else if (BITS == 4u) {
                const ulong row_kv = (ulong)h_kv * p.kv_cap + pk;
                const uint grp = d0 >> 5u;
                const ulong soff = row_kv * NGRP + grp;
                const float ks = (float)k_scale[soff], kb = (float)k_bias[soff];
                const float vs = (float)v_scale[soff], vb = (float)v_bias[soff];
                const device uint* kcu = (const device uint*)k_cache + row_kv * (HD >> 3u);
                const device uint* vcu = (const device uint*)v_cache + row_kv * (HD >> 3u);
                if constexpr (HD == 64u) {
                    const uint kw = (kcu[lane >> 2u] >> ((lane & 3u) * 8u));
                    const uint vw = (vcu[lane >> 2u] >> ((lane & 3u) * 8u));
                    dk[0] = (float)(kw & 15u) * ks + kb;
                    dk[1] = (float)((kw >> 4u) & 15u) * ks + kb;
                    dv[0] = (float)(vw & 15u) * vs + vb;
                    dv[1] = (float)((vw >> 4u) & 15u) * vs + vb;
                } else if constexpr (HD == 128u) {
                    const uint kw = (kcu[lane >> 1u] >> ((lane & 1u) * 16u));
                    const uint vw = (vcu[lane >> 1u] >> ((lane & 1u) * 16u));
                    dk[0] = (float)(kw & 15u) * ks + kb;
                    dk[1] = (float)((kw >> 4u) & 15u) * ks + kb;
                    dk[2] = (float)((kw >> 8u) & 15u) * ks + kb;
                    dk[3] = (float)((kw >> 12u) & 15u) * ks + kb;
                    dv[0] = (float)(vw & 15u) * vs + vb;
                    dv[1] = (float)((vw >> 4u) & 15u) * vs + vb;
                    dv[2] = (float)((vw >> 8u) & 15u) * vs + vb;
                    dv[3] = (float)((vw >> 12u) & 15u) * vs + vb;
                } else {
                    const uint kw = kcu[lane];
                    const uint vw = vcu[lane];
                    #pragma unroll
                    for (uint e = 0u; e < 8u; ++e) {
                        dk[e] = (float)((kw >> (e * 4u)) & 15u) * ks + kb;
                        dv[e] = (float)((vw >> (e * 4u)) & 15u) * vs + vb;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_tile = min(8u, j_end - j0);
        if (has0) {
            float sc[8];
            float mt = m0;
            for (uint r = 0u; r < n_tile; ++r) {
                const threadgroup float* kr = tg_k + r * HD + d0;
                float acc = 0.0f;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) acc = fma(q0[e], kr[e], acc);
                const float s = simd_sum(acc) * p.scale_log2;
                sc[r] = s;
                mt = max(mt, s);
            }
            if (mt > m0 && l0 > 0.0f) {
                const float alpha = metal::fast::exp2(m0 - mt);
                l0 *= alpha;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) o0[e] *= alpha;
            }
            m0 = mt;
            for (uint r = 0u; r < n_tile; ++r) {
                const float pr = metal::fast::exp2(sc[r] - m0);
                l0 += pr;
                const threadgroup float* vr = tg_v + r * HD + d0;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) o0[e] = fma(pr, vr[e], o0[e]);
            }
        }
        if (has1) {
            float sc[8];
            float mt = m1;
            for (uint r = 0u; r < n_tile; ++r) {
                const threadgroup float* kr = tg_k + r * HD + d0;
                float acc = 0.0f;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) acc = fma(q1[e], kr[e], acc);
                const float s = simd_sum(acc) * p.scale_log2;
                sc[r] = s;
                mt = max(mt, s);
            }
            if (mt > m1 && l1 > 0.0f) {
                const float alpha = metal::fast::exp2(m1 - mt);
                l1 *= alpha;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) o1[e] *= alpha;
            }
            m1 = mt;
            for (uint r = 0u; r < n_tile; ++r) {
                const float pr = metal::fast::exp2(sc[r] - m1);
                l1 += pr;
                const threadgroup float* vr = tg_v + r * HD + d0;
                #pragma unroll
                for (uint e = 0u; e < VEC; ++e) o1[e] = fma(pr, vr[e], o1[e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n_splits == 1u) {
        if (has0) {
            const float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            const ulong dst_base = ((ulong)t * n_heads + hq0) * HD + d0;
            const ulong g_base = (ulong)t * p.gate_stride + p.gate_off + (ulong)hq0 * HD + d0;
            #pragma unroll
            for (uint e = 0u; e < VEC; ++e) {
                const float g = (float)gate[g_base + e];
                const float sig = 1.0f / (1.0f + metal::precise::exp(-g));
                out_bf16[dst_base + e] = (bfloat)((o0[e] * inv_l) * sig);
            }
        }
        if (has1) {
            const float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            const ulong dst_base = ((ulong)t * n_heads + hq1) * HD + d0;
            const ulong g_base = (ulong)t * p.gate_stride + p.gate_off + (ulong)hq1 * HD + d0;
            #pragma unroll
            for (uint e = 0u; e < VEC; ++e) {
                const float g = (float)gate[g_base + e];
                const float sig = 1.0f / (1.0f + metal::precise::exp(-g));
                out_bf16[dst_base + e] = (bfloat)((o1[e] * inv_l) * sig);
            }
        }
    } else {
        if (has0) {
            const float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            const ulong o_off = ((((ulong)sp * n_heads + hq0) * T + t) * HD) + d0;
            #pragma unroll
            for (uint e = 0u; e < VEC; ++e) o_part[o_off + e] = o0[e] * inv_l;
            if (lane == 0u) {
                lse_part[((ulong)sp * n_heads + hq0) * T + t] = (l0 > 0.0f) ? (m0 * 0.6931471805599453f + metal::log(l0)) : -1e38f;
            }
        }
        if (has1) {
            const float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            const ulong o_off = ((((ulong)sp * n_heads + hq1) * T + t) * HD) + d0;
            #pragma unroll
            for (uint e = 0u; e < VEC; ++e) o_part[o_off + e] = o1[e] * inv_l;
            if (lane == 0u) {
                lse_part[((ulong)sp * n_heads + hq1) * T + t] = (l1 > 0.0f) ? (m1 * 0.6931471805599453f + metal::log(l1)) : -1e38f;
            }
        }
    }
}

#define DEF_GLIMMER_SDPA(NAME, BITS, HD) \
kernel void NAME( \
    const device bfloat* q [[buffer(0)]], \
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
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float tg_k[8u * HD]; \
    threadgroup float tg_v[8u * HD]; \
    impl_glimmer_sdpa_splitk_gate<BITS, HD>(q, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias, blk_k, blk_v, gate, o_part, lse_part, out_bf16, p, tg_id, sg, lane, tg_k, tg_v); \
}

// Primary HD=128 (Muse Glimmer 1.5 exact) + HD=64 / HD=256 specializations
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_bf16,       0u, 128u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_q8,         8u, 128u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_q4,         4u, 128u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_hd64_bf16,  0u,  64u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_hd64_q8,    8u,  64u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_hd64_q4,    4u,  64u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_hd256_bf16, 0u, 256u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_hd256_q8,   8u, 256u)
DEF_GLIMMER_SDPA(glimmer_sdpa_splitk_gate_hd256_q4,   4u, 256u)

// Multi-split LSE merge + fused `* sigmoid(gate)` -> out_bf16[T, Q_dim].
// Grid: (T * n_heads, 1, 1), TG: (head_dim, 1, 1)
kernel void glimmer_sdpa_merge_gate_bf16(
    const device float*         o_part   [[buffer(0)]],
    const device float*         lse_part [[buffer(1)]],
    const device bfloat*        gate     [[buffer(2)]],
    device bfloat*              out_bf16 [[buffer(3)]],
    constant GlimmerSdpaParams& p        [[buffer(4)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint n_heads = p.n_heads;
    const uint hd = p.head_dim;
    const uint t = blk / n_heads;
    const uint h = blk - t * n_heads;
    if (t >= p.T || tid >= hd) return;

    const uint n_sp = min(p.n_splits, 32u);
    float lse[32];
    float mx = -1e38f;
    for (uint s = 0u; s < n_sp; ++s) {
        lse[s] = lse_part[((ulong)s * n_heads + h) * p.T + t];
        mx = max(mx, lse[s]);
    }
    float w[32];
    float wsum = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        w[s] = (lse[s] > -1e30f) ? metal::exp(lse[s] - mx) : 0.0f;
        wsum += w[s];
    }
    const float inv_w = 1.0f / max(wsum, 1e-30f);
    float acc = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        if (w[s] > 0.0f) {
            acc = fma(o_part[((((ulong)s * n_heads + h) * p.T + t) * hd) + tid], w[s] * inv_w, acc);
        }
    }
    const ulong dst = ((ulong)t * n_heads + h) * hd + tid;
    const ulong g_off = (ulong)t * p.gate_stride + p.gate_off + (ulong)h * hd + tid;
    const float g = (float)gate[g_off];
    const float sig = 1.0f / (1.0f + metal::precise::exp(-g));
    out_bf16[dst] = (bfloat)(acc * sig);
}

// ============================================================================
// 4. Fused SwiGLU (fused [T, 2*I] Gate+Up OR split Gate, Up)
// ============================================================================

// Grid: (ceil(I / 256), T, 1), TG: (256, 1, 1)
kernel void glimmer_swiglu_bf16(
    const device bfloat*          gate_up [[buffer(0)]],
    device bfloat*                out     [[buffer(1)]],
    constant GlimmerSwiGLUParams& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.y;
    const uint i = gid.x;
    if (t >= p.T || i >= p.I) return;
    const ulong row = (ulong)t * p.gu_stride;
    const float g = (float)gate_up[row + i];
    const float u = (float)gate_up[row + p.I + i];
    const float silu_g = g / (1.0f + metal::precise::exp(-g));
    out[(ulong)t * p.I + i] = (bfloat)(silu_g * u);
}

// Grid: (ceil(I / 256), T, 1), TG: (256, 1, 1)
kernel void glimmer_swiglu_split_bf16(
    const device bfloat*          gate_in [[buffer(0)]],
    const device bfloat*          up_in   [[buffer(1)]],
    device bfloat*                out     [[buffer(2)]],
    constant GlimmerSwiGLUParams& p       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.y;
    const uint i = gid.x;
    if (t >= p.T || i >= p.I) return;
    const ulong off = (ulong)t * p.I + i;
    const float g = (float)gate_in[off];
    const float u = (float)up_in[off];
    const float silu_g = g / (1.0f + metal::precise::exp(-g));
    out[off] = (bfloat)(silu_g * u);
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
    const uint chunk = (V + p.n_parts - 1u) / p.n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const device float* src = in_logits + (ulong)t * V;
    device float* dst = out_logits + (ulong)t * V;

    const bool do_cap = (p.softcap > 0.0f);
    const float mult = p.output_multiplier;
    const float cap = p.softcap;
    const float inv_cap = do_cap ? (1.0f / cap) : 0.0f;

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = lo + tid; i < hi; i += 256u) {
        const float scaled = src[i] * mult;
        const float val = do_cap ? (metal::precise::tanh(scaled * inv_cap) * cap) : scaled;
        dst[i] = val;
        if (val > best_v) { best_v = val; best_i = i; }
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
// 6. Zero-Copy Target Layer Tap Capture (`LayerInputs` for DFlash-2)
// ============================================================================

// Grid: (ceil(H / 256), T, 1), TG: (256, 1, 1)
kernel void glimmer_copy_tap_bf16(
    const device bfloat*          h_in    [[buffer(0)]],
    device bfloat*                tap_out [[buffer(1)]],
    constant GlimmerTapCopyParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.y;
    const uint d = gid.x;
    if (t >= p.T || d >= p.H) return;
    const ulong dst = (p.layout == 0u)
        ? ((((ulong)p.tap_slot * p.T + t) * p.H) + d)
        : ((((ulong)t * p.n_taps + p.tap_slot) * p.H) + d);
    tap_out[dst] = h_in[(ulong)t * p.H + d];
}

// ============================================================================
// 7. Linear Weight Kernels: ZP16, F32-out LM Heads, Variable-GS Affine,
//    FWHT-128 Input Transform, Cert4p1 & Cert5p1
// ============================================================================

// Exact 2-Adic ZP16 Q4_G64 decode helper (matches `weight_codecs.py` bit-for-bit!)
inline void glimmer_zp16_unpack_sb(uint packed_u16, threadgroup const uint* tg_lut, thread float& sc, thread float& bi) {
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

template <uint TT, typename OutT>
inline void impl_glimmer_zp16_q4_g64(
    const device bfloat* x,
    const device uint*   wq,
    const device ushort* packed_sb,
    const device uint*   zp_lut,
    device OutT*         y,
    uint M,
    uint K,
    uint tg_id,
    uint tid,
    uint sg,
    uint lane,
    threadgroup uint*    tg_lut
) {
    for (uint i = tid; i < 256u; i += 128u) tg_lut[i] = zp_lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = K >> 3u;
    const uint gpr = K >> 6u;

    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device ushort* sb0 = packed_sb + (ulong)r0 * gpr;
    const device ushort* sb1 = has1 ? (sb0 + gpr) : sb0;

    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 256u) {
        const uint c = col + lane * 8u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = c >> 3u;
            const uint p0 = w0[wi];
            float s0, b0;
            glimmer_zp16_unpack_sb((uint)sb0[g], tg_lut, s0, b0);
            const float4 q0a = float4((float)(p0 & 15u), (float)((p0 >> 4u) & 15u), (float)((p0 >> 8u) & 15u), (float)((p0 >> 12u) & 15u));
            const float4 q0b = float4((float)((p0 >> 16u) & 15u), (float)((p0 >> 20u) & 15u), (float)((p0 >> 24u) & 15u), (float)(p0 >> 28u));

            float4 q1a = float4(0.0f), q1b = float4(0.0f);
            float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                const uint p1 = w1[wi];
                glimmer_zp16_unpack_sb((uint)sb1[g], tg_lut, s1, b1);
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
        const float v0 = simd_sum(a0[t]);
        const float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = (OutT)v0;
            if (has1) y[(ulong)t * M + r0 + 1u] = (OutT)v1;
        }
    }
}

#define DEF_ZP16_KERNELS(TT) \
kernel void glimmer_zp16_q4_g64_t##TT##_bf16( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device ushort* packed_sb [[buffer(2)]], const device uint* zp_lut [[buffer(3)]], \
    device bfloat* y [[buffer(4)]], constant GlimmerDims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup uint tg_lut[256]; impl_glimmer_zp16_q4_g64<TT, bfloat>(x, wq, packed_sb, zp_lut, y, d.M, d.K, tg_id, tid, sg, lane, tg_lut); } \
kernel void glimmer_zp16_q4_g64_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device ushort* packed_sb [[buffer(2)]], const device uint* zp_lut [[buffer(3)]], \
    device float* y [[buffer(4)]], constant GlimmerDims4& d [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup uint tg_lut[256]; impl_glimmer_zp16_q4_g64<TT, float>(x, wq, packed_sb, zp_lut, y, d.M, d.K, tg_id, tid, sg, lane, tg_lut); }

DEF_ZP16_KERNELS(1)
DEF_ZP16_KERNELS(2)
DEF_ZP16_KERNELS(3)
DEF_ZP16_KERNELS(4)
DEF_ZP16_KERNELS(5)
DEF_ZP16_KERNELS(6)
DEF_ZP16_KERNELS(7)
DEF_ZP16_KERNELS(8)

// F32-output LM head kernels for Q8_G64, Q4_G64, BF12-Exact
template <uint TT>
inline void impl_glimmer_q8_g64_lm(
    const device bfloat* x, const device uint* wq,
    const device bfloat* scales, const device bfloat* biases,
    device float* y, uint M, uint K, uint tg_id, uint sg, uint lane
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

    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = 0u; col < K; col += 128u) {
        const uint c = col + lane * 4u;
        if (c < K) {
            const uint g = c >> 6u;
            const uint wi = c >> 2u;
            const uint p0 = w0[wi];
            const float s0 = (float)sc0[g], b0 = (float)bi0[g];
            const float4 q0 = float4((float)(p0 & 255u), (float)((p0 >> 8u) & 255u), (float)((p0 >> 16u) & 255u), (float)(p0 >> 24u));
            float4 q1 = float4(0.0f);
            float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                const uint p1 = w1[wi];
                s1 = (float)sc1[g]; b1 = (float)bi1[g];
                q1 = float4((float)(p1 & 255u), (float)((p1 >> 8u) & 255u), (float)((p1 >> 16u) & 255u), (float)(p1 >> 24u));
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
        const float v0 = simd_sum(a0[t]);
        const float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = v0;
            if (has1) y[(ulong)t * M + r0 + 1u] = v1;
        }
    }
}

template <uint TT>
inline void impl_glimmer_q4_g64_lm(
    const device bfloat* x, const device uint* wq,
    const device bfloat* scales, const device bfloat* biases,
    device float* y, uint M, uint K, uint tg_id, uint sg, uint lane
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

    float a0[TT], a1[TT];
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
        const float v0 = simd_sum(a0[t]);
        const float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = v0;
            if (has1) y[(ulong)t * M + r0 + 1u] = v1;
        }
    }
}

inline float4 glimmer_bf12_unpack4_u16(uint s, uint c16, ushort eb7) {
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
inline void impl_glimmer_bf12_lm(
    const device bfloat* x, const device uint* sm, const device uint* c4,
    const device uint* esc, const device uint* row_ptr,
    device float* y, uint M, uint K, uint e_base, uint tg_id, uint sg, uint lane
) {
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

    for (uint col = lane * 8u; col < K; col += 256u) {
        const uint2 smv0 = *(const device uint2*)(sm0 + (col >> 2u));
        const uint cc0 = c40[col >> 3u];
        const float4 w0 = glimmer_bf12_unpack4_u16(smv0.x, cc0 & 0xFFFFu, eb7);
        const float4 w1 = glimmer_bf12_unpack4_u16(smv0.y, cc0 >> 16u, eb7);
        float4 u0 = float4(0.0f), u1 = float4(0.0f);
        if (has1) {
            const uint2 smv1 = *(const device uint2*)(sm1 + (col >> 2u));
            const uint cc1 = c41[col >> 3u];
            u0 = glimmer_bf12_unpack4_u16(smv1.x, cc1 & 0xFFFFu, eb7);
            u1 = glimmer_bf12_unpack4_u16(smv1.y, cc1 >> 16u, eb7);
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
        if (lane == 0u) y[(ulong)t * M + r0] = s0;
        if (has1) {
            float s1 = a1[t];
            for (uint p = q0 + lane; p < q1; p += 32u) {
                const uint ep = esc[p];
                s1 += as_type<float>(ep & 0xFFFF0000u) * (float)xt[ep & 0xFFFFu];
            }
            s1 = simd_sum(s1);
            if (lane == 0u) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_GLIMMER_LM_KERNELS(TT) \
kernel void glimmer_q8_g64_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]], \
    device float* y [[buffer(4)]], constant GlimmerDims4& d [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_glimmer_q8_g64_lm<TT>(x, wq, sc, bi, y, d.M, d.K, tg, sg, lane); } \
kernel void glimmer_q4_g64_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]], \
    device float* y [[buffer(4)]], constant GlimmerDims4& d [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_glimmer_q4_g64_lm<TT>(x, wq, sc, bi, y, d.M, d.K, tg, sg, lane); } \
kernel void glimmer_bf12_lm_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* sm [[buffer(1)]], \
    const device uint* c4 [[buffer(2)]], const device uint* esc [[buffer(3)]], \
    const device uint* row_ptr [[buffer(4)]], device float* y [[buffer(5)]], \
    constant GlimmerDims4& d [[buffer(6)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_glimmer_bf12_lm<TT>(x, sm, c4, esc, row_ptr, y, d.M, d.K, d.aux, tg, sg, lane); }

DEF_GLIMMER_LM_KERNELS(1)
DEF_GLIMMER_LM_KERNELS(2)
DEF_GLIMMER_LM_KERNELS(3)
DEF_GLIMMER_LM_KERNELS(4)
DEF_GLIMMER_LM_KERNELS(5)
DEF_GLIMMER_LM_KERNELS(6)
DEF_GLIMMER_LM_KERNELS(7)
DEF_GLIMMER_LM_KERNELS(8)

// Generic variable group_size (32/64/128) affine quantized linear fallback (bits in {4,5,6,8}).
// Grid: (ceil(M / 4), 1, 1), TG: (128, 1, 1) -> 4 SGs x 1 row/SG
template <typename OutT>
inline void impl_glimmer_affine_gvar(
    const device bfloat* x,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device OutT*         y,
    constant GlimmerAffineVarParams& p,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint row = tg_id * 4u + sg;
    if (row >= p.M) return;
    const uint K = p.K;
    const uint bits = p.bits;
    const uint gs = p.group_size;
    const uint mask = (1u << bits) - 1u;
    const uint wpr = (K * bits) >> 5u;
    const uint gpr = K / gs;
    const device uint* wp = wq + (ulong)row * wpr;
    const device bfloat* scp = scales + (ulong)row * gpr;
    const device bfloat* bip = biases + (ulong)row * gpr;

    for (uint t = 0u; t < p.T; ++t) {
        const device bfloat* xt = x + (ulong)t * K;
        float acc = 0.0f;
        for (uint c = lane; c < K; c += 32u) {
            const uint bit_off = c * bits;
            const uint wi = bit_off >> 5u;
            const uint sh = bit_off & 31u;
            uint q = (wp[wi] >> sh) & mask;
            if (sh + bits > 32u) {
                q |= (wp[wi + 1u] << (32u - sh)) & mask;
            }
            const uint g = c / gs;
            const float w = (float)q * (float)scp[g] + (float)bip[g];
            acc = fma(w, (float)xt[c], acc);
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) y[(ulong)t * p.M + row] = (OutT)sum;
    }
}

kernel void glimmer_affine_gvar_bf16(
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device bfloat* y [[buffer(4)]], constant GlimmerAffineVarParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { impl_glimmer_affine_gvar<bfloat>(x, wq, sc, bi, y, p, tg, sg, lane); }

kernel void glimmer_affine_gvar_lm_f32(
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device float* y [[buffer(4)]], constant GlimmerAffineVarParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { impl_glimmer_affine_gvar<float>(x, wq, sc, bi, y, p, tg, sg, lane); }

// Block-128 Walsh-Hadamard transform with optional signs (BF16 -> FP16), 0 barriers!
// Each simdgroup processes 128 elements (4 elements/lane).
// Grid: ((K / 128), T, 1), TG: (32, 1, 1)
kernel void glimmer_fwht128_signs_f16(
    const device bfloat*  x     [[buffer(0)]],
    const device float*   signs [[buffer(1)]],
    device half*          y     [[buffer(2)]],
    constant GlimmerDims4& d    [[buffer(3)]], // T=rows, K=cols, aux=has_signs (bit0), do_fwht (bit1)
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint blk = tg_id.x;
    const uint t = tg_id.y;
    if (t >= d.T) return;
    const uint base = blk * 128u;
    const ulong off = (ulong)t * d.K + base + lane * 4u;
    const bool has_signs = (d.aux & 1u) != 0u;
    const bool do_fwht = (d.aux & 2u) != 0u;

    float v0 = (float)x[off + 0u];
    float v1 = (float)x[off + 1u];
    float v2 = (float)x[off + 2u];
    float v3 = (float)x[off + 3u];
    if (has_signs) {
        const uint s_off = base + lane * 4u;
        v0 *= signs[s_off + 0u];
        v1 *= signs[s_off + 1u];
        v2 *= signs[s_off + 2u];
        v3 *= signs[s_off + 3u];
    }
    if (do_fwht) {
        // 4-point local FWHT
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
        // 32-lane simd_shuffle_xor FWHT (stages 1, 2, 4, 8, 16)
        #pragma unroll
        for (uint step = 1u; step <= 16u; step <<= 1u) {
            const float sgn = ((lane & step) == 0u) ? 1.0f : -1.0f;
            v0 = sgn * v0 + simd_shuffle_xor(v0, (ushort)step);
            v1 = sgn * v1 + simd_shuffle_xor(v1, (ushort)step);
            v2 = sgn * v2 + simd_shuffle_xor(v2, (ushort)step);
            v3 = sgn * v3 + simd_shuffle_xor(v3, (ushort)step);
        }
        constexpr float INV_SQRT128 = 0.08838834764831845f;
        v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;
    }
    y[off + 0u] = (half)v0;
    y[off + 1u] = (half)v1;
    y[off + 2u] = (half)v2;
    y[off + 3u] = (half)v3;
}

// Cert5p1 (hi5_u32 + lo1_u32 -> 6-bit LUT or group-affine) -> FP32 logits.
// Grid: (ceil(M / 4), 1, 1), TG: (128, 1, 1) -> 4 SGs x 1 row/SG, works for ANY K % 32 == 0!
template <uint TT>
inline void impl_glimmer_cert5p1_full(
    const device void*         x_in,
    const device uint*         hi5_u32,
    const device uint*         lo1_u32,
    const device void*         scales,
    const device bfloat*       biases,
    const device half*         book64,
    device float*              y_out,
    constant GlimmerCertParams& p,
    uint tg_id,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float*         tg_book
) {
    const bool affine_mode = (p.flags & 1u) != 0u;
    const bool x_is_f16 = (p.flags & 2u) != 0u;
    if (!affine_mode && tid < 64u) {
        tg_book[tid] = (float)book64[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * 4u + sg;
    if (row >= p.M) return;

    const uint K = p.K;
    const uint nb32 = K >> 5u;
    const uint ru32 = nb32 * 5u;
    const device uint* hp = hi5_u32 + (ulong)row * ru32;
    const device uint* lp = lo1_u32 + (ulong)row * nb32;
    const uint gs = max(p.group_size, 32u);
    const uint gpr = K / gs;
    const device bfloat* sc_bf = (const device bfloat*)scales + (ulong)row * gpr;
    const device bfloat* bi_bf = biases + (ulong)row * gpr;

    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;

    // Each lane handles position `lane` (0..31) inside each 32-weight block!
    const uint bit_off = lane * 5u;
    const uint w_idx = bit_off >> 5u;
    const uint sh = bit_off & 31u;

    for (uint b = 0u; b < nb32; ++b) {
        const device uint* bw = hp + b * 5u;
        uint h5 = (bw[w_idx] >> sh) & 31u;
        if (sh > 27u) {
            h5 |= (bw[w_idx + 1u] << (32u - sh)) & 31u;
        }
        const uint lo1 = (lp[b] >> lane) & 1u;
        const uint c6 = (h5 << 1u) | lo1;
        const uint col = b * 32u + lane;
        float w;
        if (affine_mode) {
            const uint g = col / gs;
            w = (float)c6 * (float)sc_bf[g] + (float)bi_bf[g];
        } else {
            w = tg_book[c6];
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float xv = x_is_f16
                ? (float)(((const device half*)x_in)[(ulong)t * K + col])
                : (float)(((const device bfloat*)x_in)[(ulong)t * K + col]);
            acc[t] = fma(w, xv, acc[t]);
        }
    }

    const float row_sc = affine_mode ? 1.0f : (float)(((const device half*)scales)[row]);
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float sum = simd_sum(acc[t]) * row_sc;
        if (lane == 0u) y_out[(ulong)t * p.M + row] = sum;
    }
}

// Cert4p1 (hi4_u32 + lo1_u32 -> 5-bit LUT or group-affine) -> FP32 logits.
// Grid: (ceil(M / 4), 1, 1), TG: (128, 1, 1) -> 4 SGs x 1 row/SG, works for ANY K % 32 == 0!
template <uint TT>
inline void impl_glimmer_cert4p1_full(
    const device void*         x_in,
    const device uint*         hi4_u32,
    const device uint*         lo1_u32,
    const device void*         scales,
    const device bfloat*       biases,
    const device half*         book32,
    device float*              y_out,
    constant GlimmerCertParams& p,
    uint tg_id,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float*         tg_book
) {
    const bool affine_mode = (p.flags & 1u) != 0u;
    const bool x_is_f16 = (p.flags & 2u) != 0u;
    if (!affine_mode && tid < 32u) {
        tg_book[tid] = (float)book32[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * 4u + sg;
    if (row >= p.M) return;

    const uint K = p.K;
    const uint nb32 = K >> 5u;
    const uint ru32 = nb32 * 4u;
    const device uint* hp = hi4_u32 + (ulong)row * ru32;
    const device uint* lp = lo1_u32 + (ulong)row * nb32;
    const uint gs = max(p.group_size, 32u);
    const uint gpr = K / gs;
    const device bfloat* sc_bf = (const device bfloat*)scales + (ulong)row * gpr;
    const device bfloat* bi_bf = biases + (ulong)row * gpr;

    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;

    const uint w_idx = lane >> 3u;
    const uint sh = (lane & 7u) * 4u;

    for (uint b = 0u; b < nb32; ++b) {
        const uint h4 = (hp[b * 4u + w_idx] >> sh) & 15u;
        const uint lo1 = (lp[b] >> lane) & 1u;
        const uint c5 = (h4 << 1u) | lo1;
        const uint col = b * 32u + lane;
        float w;
        if (affine_mode) {
            const uint g = col / gs;
            w = (float)c5 * (float)sc_bf[g] + (float)bi_bf[g];
        } else {
            w = tg_book[c5];
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float xv = x_is_f16
                ? (float)(((const device half*)x_in)[(ulong)t * K + col])
                : (float)(((const device bfloat*)x_in)[(ulong)t * K + col]);
            acc[t] = fma(w, xv, acc[t]);
        }
    }

    const float row_sc = affine_mode ? 1.0f : (float)(((const device half*)scales)[row]);
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float sum = simd_sum(acc[t]) * row_sc;
        if (lane == 0u) y_out[(ulong)t * p.M + row] = sum;
    }
}

#define DEF_GLIMMER_CERT_KERNELS(TT) \
kernel void glimmer_cert5p1_full_t##TT##_f32( \
    const device void* x [[buffer(0)]], const device uint* hi5 [[buffer(1)]], \
    const device uint* lo1 [[buffer(2)]], const device void* scales [[buffer(3)]], \
    const device bfloat* biases [[buffer(4)]], const device half* book64 [[buffer(5)]], \
    device float* y [[buffer(6)]], constant GlimmerCertParams& p [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float tg_book[64]; impl_glimmer_cert5p1_full<TT>(x, hi5, lo1, scales, biases, book64, y, p, tg, tid, sg, lane, tg_book); } \
kernel void glimmer_cert4p1_full_t##TT##_f32( \
    const device void* x [[buffer(0)]], const device uint* hi4 [[buffer(1)]], \
    const device uint* lo1 [[buffer(2)]], const device void* scales [[buffer(3)]], \
    const device bfloat* biases [[buffer(4)]], const device half* book32 [[buffer(5)]], \
    device float* y [[buffer(6)]], constant GlimmerCertParams& p [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float tg_book[32]; impl_glimmer_cert4p1_full<TT>(x, hi4, lo1, scales, biases, book32, y, p, tg, tid, sg, lane, tg_book); }

DEF_GLIMMER_CERT_KERNELS(1)
DEF_GLIMMER_CERT_KERNELS(2)
DEF_GLIMMER_CERT_KERNELS(3)
DEF_GLIMMER_CERT_KERNELS(4)
DEF_GLIMMER_CERT_KERNELS(5)
DEF_GLIMMER_CERT_KERNELS(6)
DEF_GLIMMER_CERT_KERNELS(7)
DEF_GLIMMER_CERT_KERNELS(8)
