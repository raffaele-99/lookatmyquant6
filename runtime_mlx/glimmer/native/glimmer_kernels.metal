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

// A thread owns eight vectors for D <= 8192. Larger rows reload only the tail.
// The reduction uses FP32. Keep original BF16 values in registers across the barrier.
template <bool Weighted, bool Centered, bool Residual>
inline void glimmer_norm_row(
    const device bfloat* x, const device void* w, const device bfloat* residual, device bfloat* y,
    uint D, float eps, float scale, uint w_dtype, threadgroup float* red,
    uint tid, uint sg, uint lane
) {
    const device bfloat4* xr = (const device bfloat4*)x;
    bfloat4 reg[8];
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
    ss = simd_sum(ss);
    if (!lane) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) total += red[i];
    const float inv = metal::precise::rsqrt(total / float(D) + eps) * scale;
    auto store = [&](uint i, bfloat4 v) {
        float4 out = float4(v) * inv;
        if constexpr (Weighted) {
            const float4 weight = w_dtype == 1u ? ((const device float4*)w)[i]
                : w_dtype == 2u ? float4(((const device half4*)w)[i])
                                : float4(((const device bfloat4*)w)[i]);
            out *= Centered ? weight + 1.0f : weight;
        }
        if constexpr (Residual) out += float4(((const device bfloat4*)residual)[i]);
        ((device bfloat4*)y)[i] = bfloat4(out);
    };
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint i = tid + 256u * j;
        if (4u * i < D) store(i, reg[j]);
    }
    for (uint i = 2048u + tid; 4u * i < D; i += 256u) store(i, xr[i]);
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
// Share both panels across the SIMD groups. For HD=128 and eight groups,
// 128 threads unpack K and the other 128 unpack V, one group of 32 per thread.
template <uint BITS, uint HD>
inline void glimmer_stage_kv(
    const device void* k_cache, const device bfloat* k_scale, const device bfloat* k_bias,
    const device void* v_cache, const device bfloat* v_scale, const device bfloat* v_bias,
    const device bfloat* blk_k, const device bfloat* blk_v,
    constant GlimmerSdpaParams& p, uint head, uint base, uint end,
    uint tid, uint nsg, threadgroup bfloat* tg_k, threadgroup bfloat* tg_v
) {
    constexpr uint width = BITS == 0u ? HD / 8u : HD / 32u;
    constexpr uint count = width * 32u;
    for (uint id = tid; id < 2u * count; id += nsg * 32u) {
        const bool value = id >= count;
        const uint idx = id % count;
        const uint pos = min(base + idx / width, end - 1u);
        const uint d = idx % width;
        const device void* cache = value ? v_cache : k_cache;
        threadgroup bfloat* dst = value ? tg_v : tg_k;
        if constexpr (BITS == 0u) {
            // Use physical positions for both the SWA ring and the staged block.
            uint row;
            if ((p.flags & 2u) && pos >= p.start_pos) {
                cache = value ? blk_v : blk_k;
                row = head * p.T + pos - p.start_pos;
            } else {
                row = (p.flags & 1u) ? head * p.swa_window + pos % p.swa_window
                                     : head * p.kv_cap + pos;
            }
            ((threadgroup uint4*)dst)[idx] = ((const device uint4*)cache)[row * width + d];
        } else {
            const uint group = (head * p.kv_cap + pos) * width + d;
            const float4 scale = float4((value ? v_scale : k_scale)[group]);
            const float4 bias = float4((value ? v_bias : k_bias)[group]);
            threadgroup bfloat4* out = (threadgroup bfloat4*)dst + idx * 8u;
            const device uint4* src = (const device uint4*)cache + group * (BITS / 4u);
            #pragma unroll
            for (uint j = 0; j < BITS / 4u; ++j) {
                const uint4 packed = src[j];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    const uint word = packed[i];
                    if constexpr (BITS == 8u) {
                        const float4 code = float4(as_type<uchar4>(word));
                        out[j * 4u + i] = bfloat4(fma(code, scale, bias));
                    } else {
                        const uint4 shift(0u, 4u, 8u, 12u);
                        const float4 lo = float4((uint4(word) >> shift) & 15u);
                        const float4 hi = float4((uint4(word >> 16u) >> shift) & 15u);
                        out[i * 2u] = bfloat4(fma(lo, scale, bias));
                        out[i * 2u + 1u] = bfloat4(fma(hi, scale, bias));
                    }
                }
            }
        }
    }
}

// Each SIMD group processes sixteen (head, token) rows. Four lanes share a row.
// Keep Q and the FP32 output in cooperative tensors throughout the online reduction.
template <uint BITS, uint HD>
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
    uint3 tg, uint sg, uint lane, uint nsg,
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
    const uint lo = sliding && p.start_pos >= p.swa_window ? p.start_pos + 1u - p.swa_window : 0u;
    const uint keys = p.start_pos + p.T - lo;
    // Short prompts use the same absolute split boundaries during decode and verification.
    // A moving SWA boundary only changes the mask, not the FP32 reduction order.
    const bool short_range = keys <= 32u + p.T - 1u && p.n_splits == 4u;
    const uint begin = short_range ? (lo & ~15u) + tg.z * 16u : lo + (tg.z * keys) / p.n_splits;
    const uint end = short_range ? min(begin + 16u, lo + keys)
                                 : lo + ((tg.z + 1u) * keys) / p.n_splits;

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
    for (uint base = begin; base < end; base += BK) {
        glimmer_stage_kv<BITS, HD>(k_cache, k_scale, k_bias, v_cache, v_scale, v_bias,
                                   blk_k, blk_v, p, tg.y, base, end, sg * 32u + lane, nsg, tg_k, tg_v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv kt(tg_k, extents<int, HD, 32>(), stride);
        kv vt(tg_v, extents<int, HD, 32>(), stride);
        auto s = qk.template get_destination_cooperative_tensor<qt, kv, float>();
        qk.run(qr, kt, s);
        // Only the two ends of the visible span can contain partially masked tiles.
        if (base + BK > min(end, p.start_pos) || (sliding && base < max(first.x, first.y))) {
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
        const float2 alpha = fast::exp2(mx - hi);
        mx = hi;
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
        z = fma(alpha, z, sum);
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] *= alpha[(e >> 2u) & 1u];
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
    uint lane [[thread_index_in_simdgroup]], \
    uint nsg [[simdgroups_per_threadgroup]] \
) { \
    threadgroup uint4 tg_k[4u * HD]; \
    threadgroup uint4 tg_v[4u * HD]; \
    impl_glimmer_sdpa_nax_splitk_gate<BITS, HD>(q, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias, blk_k, blk_v, \
        gate, o_part, lse_part, out_bf16, p, tg_id, sg, lane, nsg, (threadgroup bfloat*)tg_k, (threadgroup bfloat*)tg_v); \
}

#define GLIMMER_SDPA_KV(PREFIX, HD) \
    DEF_GLIMMER_SDPA(PREFIX##_bf16, 0u, HD) \
    DEF_GLIMMER_SDPA(PREFIX##_q8,   8u, HD) \
    DEF_GLIMMER_SDPA(PREFIX##_q4,   4u, HD)

GLIMMER_SDPA_KV(glimmer_sdpa_nax_splitk_gate_hd64,   64u)
GLIMMER_SDPA_KV(glimmer_sdpa_nax_splitk_gate,       128u)
GLIMMER_SDPA_KV(glimmer_sdpa_nax_splitk_gate_hd256, 256u)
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
