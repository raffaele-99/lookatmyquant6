#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// Qwen4-35B-A3B Pure Metal 4 Decode Kernels
// Zero-copy unified-memory in-place cache updates, single-CB decode (T = 1..8)
// ============================================================================

struct Q4Dims {
    uint a;
    uint b;
    uint c;
    uint d;
};

// ----------------------------------------------------------------------------
// 1. Token Embed Lookup / Copy + Tile [T, 2048] -> h[T, 8192] + optional h_norm
// ----------------------------------------------------------------------------
// Grid: (T * 4, 1, 1), TG: (256, 1, 1).
// If has_embed_table != 0: reads embed_table[row_idx * 2048 + j] using token_ids[t] (and optional gpu_rows).
// Else: reads x_emb[t * 2048 + j].
// Always writes h[t * 8192 + c * 2048 + j], and if has_norm != 0 writes h_norm[t * 8192 + c * 2048 + j].
kernel void q4_embed_tile_bf16(
    const device bfloat* x_emb       [[buffer(0)]],
    const device bfloat* embed_table [[buffer(1)]],
    const device int*    gpu_rows    [[buffer(2)]],
    const device int*    token_ids   [[buffer(3)]],
    const device bfloat* norm_w      [[buffer(4)]],
    device bfloat*       h_out       [[buffer(5)]],
    device bfloat*       h_norm_out  [[buffer(6)]],
    constant Q4Dims&     cfg         [[buffer(7)]], // a=T, b=has_embed_table, c=has_gpu_rows, d=has_norm
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    if (t >= cfg.a) return;
    const uint c = blk & 3u;
    const device bfloat* src;
    if (cfg.b != 0u) {
        int tok = token_ids[t];
        if (cfg.c != 0u) tok = gpu_rows[tok];
        src = embed_table + (ulong)(uint)tok * 2048u;
    } else {
        src = x_emb + (ulong)t * 2048u;
    }
    const ulong h_off = (ulong)blk * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        const bfloat vb = src[idx];
        h_out[h_off + idx] = vb;
        const float vf = (float)vb;
        vals[k] = vf;
        ss = fma(vf, vf, ss);
    }
    if (cfg.d != 0u) {
        threadgroup float red[8];
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) tot += red[i];
        const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
        const ulong w_off = (ulong)c * 2048u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint idx = tid + k * 256u;
            h_norm_out[h_off + idx] = (bfloat)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
        }
    }
}

// ----------------------------------------------------------------------------
// 2. PLE (Layer 1): Gate + Norm + Dilated Conv1d(K=4, dil=3) + Add + Next hc_norm
// ----------------------------------------------------------------------------
// Pass 2A: Compute gv[T, 8192] and gv_norm[T, 8192] (exact `_ple_gate_val_c`).
// Grid: (T * 4, 1, 1), TG: (256, 1, 1).
kernel void q4_ple_gate_val_bf16(
    const device bfloat* k_raw      [[buffer(0)]], // [T, 8192]
    const device bfloat* h_in       [[buffer(1)]], // [T, 8192]
    const device bfloat* val        [[buffer(2)]], // [T, 2048]
    const device bfloat* norm_key   [[buffer(3)]], // [8192]
    const device bfloat* norm_query [[buffer(4)]], // [8192]
    const device bfloat* norm_conv  [[buffer(5)]], // [8192]
    device bfloat*       gv_out     [[buffer(6)]], // [T, 8192]
    device bfloat*       gv_norm    [[buffer(7)]], // [T, 8192]
    constant Q4Dims&     cfg        [[buffer(8)]], // a=T
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    if (t >= cfg.a) return;
    const uint c = blk & 3u;
    const ulong off = (ulong)blk * 2048u;
    const ulong w_off = (ulong)c * 2048u;
    const ulong v_off = (ulong)t * 2048u;

    float kv[8], qv[8];
    float sk = 0.0f, sq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = tid + i * 256u;
        kv[i] = (float)k_raw[off + idx];
        qv[i] = (float)h_in[off + idx];
        sk = fma(kv[i], kv[i], sk);
        sq = fma(qv[i], qv[i], sq);
    }
    threadgroup float red_k[8], red_q[8], red_dot[8];
    sk = simd_sum(sk);
    sq = simd_sum(sq);
    if (lane == 0u) { red_k[sg] = sk; red_q[sg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = 0.0f, tq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) { tk += red_k[i]; tq += red_q[i]; }
    const float ik = metal::precise::rsqrt(tk * (1.0f / 2048.0f) + 1e-6f);
    const float iq = metal::precise::rsqrt(tq * (1.0f / 2048.0f) + 1e-6f);

    float dot_kq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = tid + i * 256u;
        const float kn = (float)(bfloat)(kv[i] * ik * (1.0f + (float)norm_key[w_off + idx]));
        const float qn = (float)(bfloat)(qv[i] * iq * (1.0f + (float)norm_query[w_off + idx]));
        dot_kq = fma(kn, qn, dot_kq);
    }
    dot_kq = simd_sum(dot_kq);
    if (lane == 0u) red_dot[sg] = dot_kq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) g += red_dot[i];
    g *= (1.0f / 45.254833995939045f); // 1 / sqrt(2048)
    const float sg_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    const float g_act = metal::sqrt(max(metal::abs(g), 1e-6f)) * sg_sign;
    const float sig_g = 1.0f / (1.0f + metal::precise::exp(-g_act));

    float gv_reg[8];
    float sgv = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = tid + i * 256u;
        const bfloat gvb = (bfloat)(sig_g * (float)val[v_off + idx]);
        gv_out[off + idx] = gvb;
        const float gvf = (float)gvb;
        gv_reg[i] = gvf;
        sgv = fma(gvf, gvf, sgv);
    }
    sgv = simd_sum(sgv);
    if (lane == 0u) red_q[sg] = sgv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tgv = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tgv += red_q[i];
    const float igv = metal::precise::rsqrt(tgv * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = tid + i * 256u;
        gv_norm[off + idx] = (bfloat)(gv_reg[i] * igv * (1.0f + (float)norm_conv[w_off + idx]));
    }
}

// Pass 2B: Dilated causal conv1d(K=4, dilation=3, st_len=9) in-place on `ple_conv[9, 8192]`
// + residual `h += gv + silu(conv)` + optional rollback snapshot (`prev_conv[9, 8192]`).
// Grid: (32, 1, 1), TG: (256, 1, 1) -> 8192 channels.
kernel void q4_ple_conv_add_bf16(
    const device bfloat* gv         [[buffer(0)]], // [T, 8192]
    const device bfloat* gv_norm    [[buffer(1)]], // [T, 8192]
    const device float*  conv_w     [[buffer(2)]], // [4, 8192]
    device bfloat*       ple_conv   [[buffer(3)]], // [9, 8192] in-place!
    device bfloat*       h_io       [[buffer(4)]], // [T, 8192] in-place!
    device bfloat*       prev_conv  [[buffer(5)]], // [9, 8192] snapshot when record_hist != 0
    constant Q4Dims&     cfg        [[buffer(6)]], // a=T, b=record_hist
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    const uint T = cfg.a;
    // Load 9 state slots + up to 16 incoming slots into registers (25 floats max!).
    float buf[25];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const bfloat v = ple_conv[(ulong)s * 8192u + gid];
        buf[s] = (float)v;
        if (cfg.b != 0u) prev_conv[(ulong)s * 8192u + gid] = v;
    }
    for (uint t = 0u; t < T; ++t) {
        buf[9u + t] = (float)gv_norm[(ulong)t * 8192u + gid];
    }
    const float w0 = conv_w[0u * 8192u + gid];
    const float w1 = conv_w[1u * 8192u + gid];
    const float w2 = conv_w[2u * 8192u + gid];
    const float w3 = conv_w[3u * 8192u + gid];
    for (uint t = 0u; t < T; ++t) {
        const float acc = buf[t] * w0 + buf[t + 3u] * w1 + buf[t + 6u] * w2 + buf[t + 9u] * w3;
        const bfloat co = (bfloat)(acc / (1.0f + metal::precise::exp(-acc)));
        const ulong idx = (ulong)t * 8192u + gid;
        const bfloat ple_res = (bfloat)((float)gv[idx] + (float)co);
        h_io[idx] = (bfloat)((float)h_io[idx] + (float)ple_res);
    }
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        ple_conv[(ulong)s * 8192u + gid] = (bfloat)buf[T + s];
    }
}

// Rollback PLE conv state to exact boundary `n_keep`.
kernel void q4_ple_conv_rollback_bf16(
    const device bfloat* prev_conv [[buffer(0)]], // [9, 8192]
    const device bfloat* gv_norm   [[buffer(1)]], // [T_orig, 8192]
    device bfloat*       ple_conv  [[buffer(2)]], // [9, 8192]
    constant Q4Dims&     cfg       [[buffer(3)]], // a=n_keep
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    const uint nk = cfg.a;
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const uint src = nk + s;
        const bfloat v = (src < 9u)
            ? prev_conv[(ulong)src * 8192u + gid]
            : gv_norm[(ulong)(src - 9u) * 8192u + gid];
        ple_conv[(ulong)s * 8192u + gid] = v;
    }
}

// Tree-mode PLE dilated causal conv1d(K=4, dilation=3, st_len=9) along `parents[16]`.
// Does NOT overwrite `ple_conv` (only snapshots to `prev_conv`; committed later along accepted path!).
// Grid: (32, 1, 1), TG: (256, 1, 1).
kernel void q4_ple_conv_add_tree_bf16(
    const device bfloat* gv        [[buffer(0)]], // [T, 8192]
    const device bfloat* gv_norm   [[buffer(1)]], // [T, 8192]
    const device float*  conv_w    [[buffer(2)]], // [4, 8192]
    const device bfloat* ple_conv  [[buffer(3)]], // [9, 8192] read-only
    device bfloat*       h_io      [[buffer(4)]], // [T, 8192] in-place!
    device bfloat*       prev_conv [[buffer(5)]], // [9, 8192] snapshot
    constant int*        meta      [[buffer(6)]], // [T, parents[0..15]]
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    const uint T = (uint)meta[0];
    float buf[25];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const bfloat v = ple_conv[(ulong)s * 8192u + gid];
        buf[s] = (float)v;
        prev_conv[(ulong)s * 8192u + gid] = v;
    }
    for (uint t = 0u; t < T; ++t) {
        buf[9u + t] = (float)gv_norm[(ulong)t * 8192u + gid];
    }
    const float w0 = conv_w[0u * 8192u + gid];
    const float w1 = conv_w[1u * 8192u + gid];
    const float w2 = conv_w[2u * 8192u + gid];
    const float w3 = conv_w[3u * 8192u + gid];
    for (uint u = 0u; u < T; ++u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint ki = 0u; ki < 4u; ++ki) {
            int cur = (int)u;
            int rem = (int)((3u - ki) * 3u);
            while (rem > 0 && cur >= 0) {
                cur = meta[1 + cur];
                rem -= 1;
            }
            const uint si = (cur >= 0) ? (9u + (uint)cur) : (uint)(9 - (1 + rem));
            const float wk = (ki == 0u) ? w0 : ((ki == 1u) ? w1 : ((ki == 2u) ? w2 : w3));
            acc = fma(buf[si], wk, acc);
        }
        const bfloat co = (bfloat)(acc / (1.0f + metal::precise::exp(-acc)));
        const ulong idx = (ulong)u * 8192u + gid;
        const bfloat ple_res = (bfloat)((float)gv[idx] + (float)co);
        h_io[idx] = (bfloat)((float)h_io[idx] + (float)ple_res);
    }
}

// Commit PLE conv state along accepted tree path `path_nodes[0..n_keep-1]` (`n_keep <= 16`).
kernel void q4_ple_conv_commit_path_bf16(
    const device bfloat* prev_conv [[buffer(0)]], // [9, 8192]
    const device bfloat* gv_norm   [[buffer(1)]], // [T, 8192]
    device bfloat*       ple_conv  [[buffer(2)]], // [9, 8192]
    constant uint*       meta      [[buffer(3)]], // [n_keep, path[0..15]]
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    const uint nk = meta[0];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const uint src = nk + s;
        const bfloat v = (src < 9u)
            ? prev_conv[(ulong)src * 8192u + gid]
            : gv_norm[(ulong)meta[1u + (src - 9u)] * 8192u + gid];
        ple_conv[(ulong)s * 8192u + gid] = v;
    }
}

// Standalone group-2048 zero-centered RMSNorm on h[T, 8192] -> h_norm[T, 8192].
// Grid: (T * 4, 1, 1), TG: (256, 1, 1).
kernel void q4_hc_group_norm_2048(
    const device bfloat* h_in       [[buffer(0)]],
    const device bfloat* norm_w     [[buffer(1)]],
    device bfloat*       h_norm_out [[buffer(2)]],
    constant Q4Dims&     cfg        [[buffer(3)]], // a=T
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    if (t >= cfg.a) return;
    const uint c = blk & 3u;
    const ulong h_off = (ulong)blk * 2048u;
    const ulong w_off = (ulong)c * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        const float vf = (float)h_in[h_off + idx];
        vals[k] = vf;
        ss = fma(vf, vf, ss);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        h_norm_out[h_off + idx] = (bfloat)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
    }
}

// ----------------------------------------------------------------------------
// 3. Hyper-Connection Mixer Ops
// ----------------------------------------------------------------------------
// Grid: (T, 1, 1), TG: (256, 1, 1) (assumes down_m <= 256).
kernel void q4_hc_silu_inj_bf16(
    const device bfloat* dn_all [[buffer(0)]], // [T, dn_stride] where dn_stride = down_m + (use_combine ? 4 : 0)
    device bfloat*       mix_w  [[buffer(1)]], // [T, down_m]
    device bfloat*       inj    [[buffer(2)]], // [T, 4] (unused if use_combine == 0)
    constant Q4Dims&     cfg    [[buffer(3)]], // a=T, b=down_m, c=dn_stride, d=use_combine
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (t >= cfg.a) return;
    const uint dm = cfg.b;
    const uint st = cfg.c;
    const device bfloat* row = dn_all + (ulong)t * st;
    for (uint i = tid; i < dm; i += 256u) {
        const float v = (float)row[i] * 0.25f;
        mix_w[(ulong)t * dm + i] = (bfloat)(v / (1.0f + metal::precise::exp(-v)));
    }
    if (cfg.d != 0u && tid < 4u) {
        const float v = (float)row[dm + tid] * 0.25f;
        inj[(ulong)t * 4u + tid] = (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
    }
}

// Grid: (T * 8, 1, 1), TG: (256, 1, 1) -> 2048 output elements per token.
kernel void q4_hc_mix_bf16(
    const device bfloat* up_out [[buffer(0)]], // [T, 8192]
    const device bfloat* h_norm [[buffer(1)]], // [T, 8192]
    device bfloat*       mixed  [[buffer(2)]], // [T, 2048]
    constant Q4Dims&     cfg    [[buffer(3)]], // a=T
    uint gid [[thread_position_in_grid]]
) {
    const uint t = gid >> 11u;
    if (t >= cfg.a) return;
    const uint j = gid & 2047u;
    const ulong base = (ulong)t * 8192u + j;
    float acc = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const ulong idx = base + c * 2048u;
        const float u = (float)up_out[idx];
        const float sig = 1.0f / (1.0f + metal::precise::exp(-u));
        acc = fma(sig, (float)h_norm[idx], acc);
    }
    mixed[(ulong)t * 2048u + j] = (bfloat)(acc * 0.25f);
}

// Fused HC residual combine + optional next group-2048 RMSNorm (exact `_QWEN4_HC_COMBINE_NORM_SRC`).
// Grid: (T * 4, 1, 1), TG: (256, 1, 1).
kernel void q4_hc_combine_norm_2048(
    const device bfloat* hyper_in   [[buffer(0)]],
    const device bfloat* delta      [[buffer(1)]],
    const device bfloat* inj        [[buffer(2)]],
    const device bfloat* norm_w     [[buffer(3)]],
    device bfloat*       h_out      [[buffer(4)]],
    device bfloat*       h_norm_out [[buffer(5)]],
    constant Q4Dims&     cfg        [[buffer(6)]], // a=T, b=has_next_norm
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    if (t >= cfg.a) return;
    const uint c = blk & 3u;
    const float inj_v = (float)inj[t * 4u + c];
    const ulong h_off = (ulong)blk * 2048u;
    const ulong d_off = (ulong)t * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        const bfloat vb = (bfloat)((float)hyper_in[h_off + idx] + (float)delta[d_off + idx] * inj_v);
        h_out[h_off + idx] = vb;
        const float vf = (float)vb;
        vals[k] = vf;
        ss = fma(vf, vf, ss);
    }
    if (cfg.b != 0u) {
        threadgroup float red[8];
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) tot += red[i];
        const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
        const ulong w_off = (ulong)c * 2048u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint idx = tid + k * 256u;
            h_norm_out[h_off + idx] = (bfloat)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Gated DeltaNet (GDN): Pre-Conv + In-Place Recurrence + Post-Gate + Rollback
// ----------------------------------------------------------------------------
// CD=8192, HK=16, HV=32, DK=128, DV=128.
// Reads qkv from strided `qkvz[T, qkvz_stride]` (`qkvz_stride = 12288`).
// Updates `gdn_conv[3, 8192]` in-place; if `record_hist != 0`, snapshots `prev_conv[3, 8192]` & `qkv_hist[T, 8192]`.
// Grid: (64, 1, 1), TG: (128, 1, 1) -> 1 TG per head (DK=128).
kernel void q4_gdn_pre_bf16(
    const device bfloat* qkvz      [[buffer(0)]], // [T, qkvz_stride]
    device bfloat*       conv_st   [[buffer(1)]], // [3, 8192] in-place!
    const device float*  conv_w    [[buffer(2)]], // [4, 8192]
    device float*        x_gdn     [[buffer(3)]], // [T, 8192]
    device bfloat*       prev_conv [[buffer(4)]], // [3, 8192] if record_hist
    device bfloat*       qkv_hist  [[buffer(5)]], // [T, 8192] if record_hist
    constant Q4Dims&     cfg       [[buffer(6)]], // a=T, b=qkvz_stride, c=record_hist
    uint head [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = head * 128u + tid;
    const uint T = cfg.a;
    const uint stride = cfg.b;
    const bool rec = (cfg.c != 0u);
    const bool norm_qk = head < 32u; // 2 * HK = 32

    const bfloat b0 = conv_st[c];
    const bfloat b1 = conv_st[8192u + c];
    const bfloat b2 = conv_st[16384u + c];
    if (rec) {
        prev_conv[c] = b0;
        prev_conv[8192u + c] = b1;
        prev_conv[16384u + c] = b2;
    }
    float s0 = (float)b0, s1 = (float)b1, s2 = (float)b2;
    const float w0 = conv_w[c], w1 = conv_w[8192u + c], w2 = conv_w[16384u + c], w3 = conv_w[24576u + c];
    threadgroup float red[4]; // 128 / 32 = 4 simdgroups

    for (uint t = 0u; t < T; ++t) {
        const bfloat b3 = qkvz[(ulong)t * stride + c];
        if (rec) qkv_hist[(ulong)t * 8192u + c] = b3;
        const float s3 = (float)b3;
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = (float)(bfloat)(v / (1.0f + metal::precise::exp(-v)));
        s0 = s1; s1 = s2; s2 = s3;
        if (norm_qk) {
            float ss = simd_sum(v * v);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = (red[0] + red[1]) + (red[2] + red[3]);
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < 16u ? (1.0f / 11.313708498984761f) : 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        x_gdn[(ulong)t * 8192u + c] = v;
    }
    conv_st[c] = (bfloat)s0;
    conv_st[8192u + c] = (bfloat)s1;
    conv_st[16384u + c] = (bfloat)s2;
}

// Rollback GDN conv state to `n_keep`.
kernel void q4_gdn_conv_rollback_bf16(
    const device bfloat* prev_conv [[buffer(0)]], // [3, 8192]
    const device bfloat* qkv_hist  [[buffer(1)]], // [T_orig, 8192]
    device bfloat*       conv_st   [[buffer(2)]], // [3, 8192]
    constant Q4Dims&     cfg       [[buffer(3)]], // a=n_keep
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    const uint nk = cfg.a;
    #pragma unroll
    for (uint s = 0u; s < 3u; ++s) {
        const uint src = nk + s;
        conv_st[(ulong)s * 8192u + gid] = (src < 3u)
            ? prev_conv[(ulong)src * 8192u + gid]
            : qkv_hist[(ulong)(src - 3u) * 8192u + gid];
    }
}

// Tree-mode GDN pre-conv + Q/K L2 norm along precomputed 3 ancestors `anc_idx[T*3]` (`T <= 16`)!
// Leaves `conv_st` untouched; snapshots `prev_conv` + `qkv_hist` for `commit_tree`.
// Grid: (64, 1, 1), TG: (128, 1, 1).
kernel void q4_gdn_pre_tree_bf16(
    const device bfloat* qkvz      [[buffer(0)]], // [T, qkvz_stride]
    const device bfloat* conv_st   [[buffer(1)]], // [3, 8192] read-only
    const device float*  conv_w    [[buffer(2)]], // [4, 8192]
    device float*        x_gdn     [[buffer(3)]], // [T, 8192]
    device bfloat*       prev_conv [[buffer(4)]], // [3, 8192]
    device bfloat*       qkv_hist  [[buffer(5)]], // [T, 8192]
    constant int*        meta      [[buffer(6)]], // [T, qkvz_stride, anc_idx[48]]
    uint head [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c = head * 128u + tid;
    const uint T = (uint)meta[0];
    const uint stride = (uint)meta[1];
    const bool norm_qk = head < 32u;

    const bfloat b0 = conv_st[c];
    const bfloat b1 = conv_st[8192u + c];
    const bfloat b2 = conv_st[16384u + c];
    prev_conv[c] = b0;
    prev_conv[8192u + c] = b1;
    prev_conv[16384u + c] = b2;

    float cs[3] = {(float)b0, (float)b1, (float)b2};
    float qv[16];
    for (uint t = 0u; t < T; ++t) {
        const bfloat bt = qkvz[(ulong)t * stride + c];
        qkv_hist[(ulong)t * 8192u + c] = bt;
        qv[t] = (float)bt;
    }
    const float w0 = conv_w[c], w1 = conv_w[8192u + c], w2 = conv_w[16384u + c], w3 = conv_w[24576u + c];
    threadgroup float red[4];

    for (uint t = 0u; t < T; ++t) {
        const int a0 = meta[2u + t * 3u + 0u];
        const int a1 = meta[2u + t * 3u + 1u];
        const int a2 = meta[2u + t * 3u + 2u];
        const float s0 = (a0 < 0) ? cs[3 + a0] : qv[a0];
        const float s1 = (a1 < 0) ? cs[3 + a1] : qv[a1];
        const float s2 = (a2 < 0) ? cs[3 + a2] : qv[a2];
        const float s3 = qv[t];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = (float)(bfloat)(v / (1.0f + metal::precise::exp(-v)));
        if (norm_qk) {
            float ss = simd_sum(v * v);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = (red[0] + red[1]) + (red[2] + red[3]);
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < 16u ? (1.0f / 11.313708498984761f) : 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        x_gdn[(ulong)t * 8192u + c] = v;
    }
}

// Commit GDN conv state along accepted tree path `path_nodes[0..n_keep-1]` (`n_keep <= 16`).
kernel void q4_gdn_conv_commit_path_bf16(
    const device bfloat* prev_conv [[buffer(0)]], // [3, 8192]
    const device bfloat* qkv_hist  [[buffer(1)]], // [T, 8192]
    device bfloat*       conv_st   [[buffer(2)]], // [3, 8192]
    constant uint*       meta      [[buffer(3)]], // [n_keep, path[0..15]]
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 8192u) return;
    const uint nk = meta[0];
    #pragma unroll
    for (uint s = 0u; s < 3u; ++s) {
        const uint src = nk + s;
        conv_st[(ulong)s * 8192u + gid] = (src < 3u)
            ? prev_conv[(ulong)src * 8192u + gid]
            : qkv_hist[(ulong)meta[1u + (src - 3u)] * 8192u + gid];
    }
}

// DFS-preorder tree GDN recurrence in registers (T <= 16, MAX_STACK=8 -> 0 B extra DRAM, bit-exact per branch!).
// Supports 2-half ping-pong deferred GDN: replays `n_pending` accepted slots from previous round's half,
// commits them into `state_io` while hot in L2/SLC, then runs current tree from `write_off` in registers!
// Grid: (1, 16, 32), TG: (32, 8, 1).
kernel void q4_gdn_step_tree_ab_f32(
    const device float*  x         [[buffer(0)]], // [32, 8192]
    const device bfloat* ab_p      [[buffer(1)]], // [32, 64]
    const device float*  A_exp_neg [[buffer(2)]], // [32]
    const device float*  dt_bias   [[buffer(3)]], // [32]
    device float*        state_io  [[buffer(4)]], // [32, 128, 128] (commits prev pending only!)
    device float*        y         [[buffer(5)]], // [T, 4096]
    constant int*        meta      [[buffer(6)]], // [T, parents[0..15], child_counts[0..15], write_off, n_pending, pend[0..3]]
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint hv = gid.z;
    const uint hk = hv >> 1u;
    const uint dk_idx = tid.x;
    const uint dv_idx = gid.y;
    const uint T = (uint)meta[0];
    const uint write_off = (uint)meta[33];
    const uint n_pending = (uint)meta[34];

    const ulong s_off = ((ulong)hv * 128u + dv_idx) * 128u + dk_idx * 4u;
    float4 st = *(device float4*)(state_io + s_off);
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];

    if (n_pending > 0u) {
        for (uint p = 0u; p < n_pending; ++p) {
            const uint sl = ((uint)meta[35u + (p >> 2u)] >> ((p & 3u) * 8u)) & 0xFFu;
            float g = 0.0f, beta = 0.0f;
            if (dk_idx == 0u) {
                const float sp_v = (float)ab_p[(ulong)sl * 64u + hv] + dtb;
                const float softp = sp_v > 20.0f ? sp_v : metal::precise::log(1.0f + metal::precise::exp(sp_v));
                g = metal::precise::exp(a_en * softp);
                beta = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)sl * 64u + 32u + hv]));
            }
            g = simd_broadcast_first(g);
            beta = simd_broadcast_first(beta);
            const device float* xt = x + (ulong)sl * 8192u;
            const float4 k4 = *(const device float4*)(xt + 2048u + hk * 128u + dk_idx * 4u);
            st *= g;
            const float kv_mem = simd_sum(dot(st, k4));
            const float delta = (xt[4096u + hv * 128u + dv_idx] - kv_mem) * beta;
            st = fma(k4, float4(delta), st);
        }
        *(device float4*)(state_io + s_off) = st;
    }

    float4 st_stk[8];
    uchar rem[16];
    for (uint u = 0u; u < T; ++u) rem[u] = (uchar)meta[17u + u];
    uint sp = 0u;
    int prev = -1;

    for (uint t = 0u; t < T; ++t) {
        if (t > 0u) {
            const int par = meta[1u + t];
            if (par != prev) {
                const uint top = sp - 1u;
                st = st_stk[top];
                rem[par] -= 1u;
                if (rem[par] == 0u) sp -= 1u;
            } else {
                rem[par] -= 1u;
                if (rem[par] > 0u) {
                    st_stk[sp] = st;
                    sp += 1u;
                }
            }
        }
        const uint ht = write_off + t;
        float g = 0.0f, beta = 0.0f;
        if (dk_idx == 0u) {
            const float sp_v = (float)ab_p[(ulong)ht * 64u + hv] + dtb;
            const float softp = sp_v > 20.0f ? sp_v : metal::precise::log(1.0f + metal::precise::exp(sp_v));
            g = metal::precise::exp(a_en * softp);
            beta = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)ht * 64u + 32u + hv]));
        }
        g = simd_broadcast_first(g);
        beta = simd_broadcast_first(beta);
        const device float* xt = x + (ulong)ht * 8192u;
        const float4 k4 = *(const device float4*)(xt + 2048u + hk * 128u + dk_idx * 4u);
        st *= g;
        const float kv_mem = simd_sum(dot(st, k4));
        const float delta = (xt[4096u + hv * 128u + dv_idx] - kv_mem) * beta;
        st = fma(k4, float4(delta), st);
        const float4 q4 = *(const device float4*)(xt + hk * 128u + dk_idx * 4u);
        const float o = simd_sum(dot(st, q4));
        if (dk_idx == 0u) y[(ulong)t * 4096u + hv * 128u + dv_idx] = o;
        prev = (int)t;
    }
}

// Replay GDN recurrence IN-PLACE along accepted path `path_nodes[0..n_keep-1]` (slots in 0..31, n_keep <= 16).
// Grid: (1, 16, 32), TG: (32, 8, 1).
kernel void q4_gdn_step_path_ab_f32(
    const device float*  x         [[buffer(0)]], // [32, 8192]
    const device bfloat* ab_p      [[buffer(1)]], // [32, 64]
    const device float*  A_exp_neg [[buffer(2)]], // [32]
    const device float*  dt_bias   [[buffer(3)]], // [32]
    device float*        state_io  [[buffer(4)]], // [32, 128, 128] in-place!
    constant uint*       meta      [[buffer(5)]], // [n_keep, path[0..15]]
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint hv = gid.z;
    const uint hk = hv >> 1u;
    const uint dk_idx = tid.x;
    const uint dv_idx = gid.y;
    const uint nk = meta[0];

    const ulong s_off = ((ulong)hv * 128u + dv_idx) * 128u + dk_idx * 4u;
    float4 st = *(device float4*)(state_io + s_off);
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];

    for (uint s = 0u; s < nk; ++s) {
        const uint t = meta[1u + s];
        float g = 0.0f, beta = 0.0f;
        if (dk_idx == 0u) {
            const float sp_v = (float)ab_p[(ulong)t * 64u + hv] + dtb;
            const float softp = sp_v > 20.0f ? sp_v : metal::precise::log(1.0f + metal::precise::exp(sp_v));
            g = metal::precise::exp(a_en * softp);
            beta = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)t * 64u + 32u + hv]));
        }
        g = simd_broadcast_first(g);
        beta = simd_broadcast_first(beta);
        const device float* xt = x + (ulong)t * 8192u;
        const float4 k4 = *(const device float4*)(xt + 2048u + hk * 128u + dk_idx * 4u);
        st *= g;
        const float kv_mem = simd_sum(dot(st, k4));
        const float delta = (xt[4096u + hv * 128u + dv_idx] - kv_mem) * beta;
        st = fma(k4, float4(delta), st);
    }
    *(device float4*)(state_io + s_off) = st;
}

// Fused GDN recurrence for T=1..16 with 2-half ping-pong deferred commit support.
// Each SIMD group owns four DV rows and shares Q, K and the gates. Grid (1, 4, 32), TG (32, 8, 1).
struct Q4GdnCfg {
    uint T;
    uint flags;     // bit0=state_only, bit1=commit_pending_to_in, bit2=save_delta, bit3=replay_delta
    uint write_off; // First slot for the new rows within one 16-row half
    uint n_pending; // 0..16
    uint pend[4];   // 8 bits x 16 pending slots (0..31)
};

kernel void q4_gdn_step_ab_f32(
    const device float*  x         [[buffer(0)]], // [32, 8192]
    const device bfloat* ab_p      [[buffer(1)]], // [32, 64]
    const device float*  A_exp_neg [[buffer(2)]], // [32]
    const device float*  dt_bias   [[buffer(3)]], // [32]
    device float*        state_in  [[buffer(4)]], // [32, 128, 128]
    device float*        y         [[buffer(5)]], // [T, 4096]
    device float*        state_out [[buffer(6)]], // [32, 128, 128] (may alias state_in!)
    constant Q4GdnCfg&   cfg       [[buffer(7)]],
    device float*        updates   [[buffer(8)]], // [32, 4096 + 32] deltas and decays
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint hv = gid.z;
    const uint hk = hv >> 1u;
    const uint lane = tid.x;
    const uint dv = gid.y * 4u;
    const uint vi = hv * 128u + dv;
    const uint si = vi * 128u + lane * 4u;
    const bool state_only = (cfg.flags & 1u) != 0u;
    const bool commit_in = (cfg.flags & 2u) != 0u;
    const bool save_delta = (cfg.flags & 4u) != 0u;
    const bool replay_delta = (cfg.flags & 8u) != 0u;
    float4 st[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r)
        st[r] = *(device float4*)(state_in + si + r * 128u);
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];

    // One lane prepares each row. At most 16 old and 16 new rows share this SIMD group.
    const uint lane_slot = lane < cfg.n_pending
        ? (cfg.pend[lane / 4u] >> (8u * (lane % 4u))) & 255u
        : cfg.write_off + lane - cfg.n_pending;
    float decay = 0.0f, rate = 0.0f;
    if (lane < cfg.T + cfg.n_pending && (!replay_delta || lane >= cfg.n_pending)) {
        const float sp = float(ab_p[lane_slot * 64u + hv]) + dtb;
        const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
        decay = metal::precise::exp(a_en * softp);
        rate = 1.0f / (1.0f + metal::precise::exp(-float(ab_p[lane_slot * 64u + 32u + hv])));
    }
    for (uint i = 0u; i < cfg.n_pending + cfg.T; ++i) {
        const bool prev = i < cfg.n_pending;
        const uint t = i - cfg.n_pending;
        const uint slot = simd_shuffle(lane_slot, ushort(i));
        const device float* xt = x + slot * 8192u;
        const float4 k = *(const device float4*)(xt + 2048u + hk * 128u + lane * 4u);
        const uint u = slot * 4128u;
        if (prev && replay_delta) {
            // The exact same prefix and input state produced these FP32 updates.
            // Apply the decay and FMA separately, as in the original recurrence.
            const float g = updates[u + 4096u + hv];
            const float4 d = *(device float4*)(updates + u + vi);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st[r] *= g;
                st[r] = fma(k, float4(d[r]), st[r]);
            }
        } else {
            const float g = simd_shuffle(decay, ushort(i));
            const float beta = simd_shuffle(rate, ushort(i));
            const float4 v = *(const device float4*)(xt + 4096u + vi);
            float4 d;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st[r] *= g;
                const float kv = simd_sum(dot(st[r], k));
                d[r] = (v[r] - kv) * beta;
                st[r] = fma(k, float4(d[r]), st[r]);
            }
            if (!prev && save_delta && lane == 0u) {
                *(device float4*)(updates + u + vi) = d;
                if (dv == 0u) updates[u + 4096u + hv] = g;
            }
        }
        if (prev) {
            if (commit_in && i + 1u == cfg.n_pending) {
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r)
                    *(device float4*)(state_in + si + r * 128u) = st[r];
            }
        } else if (!state_only) {
            const float4 q = *(const device float4*)(xt + hk * 128u + lane * 4u);
            float4 o;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) o[r] = simd_sum(dot(st[r], q));
            if (lane == 0u) *(device float4*)(y + t * 4096u + vi) = o;
        }
    }
    if (!save_delta) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r)
            *(device float4*)(state_out + si + r * 128u) = st[r];
    }
}

// Fused per-head GDN RMSNorm + sigmoid/silu gate reading strided `qkvz[T, 12288] + 8192`.
// Grid: (T * 32, 1, 1), TG: (128, 1, 1).
kernel void q4_gdn_post_bf16(
    const device float*  y       [[buffer(0)]], // [T, 4096]
    const device bfloat* qkvz    [[buffer(1)]], // [T, qkvz_stride]
    const device float*  norm_w  [[buffer(2)]], // [128]
    device bfloat*       out     [[buffer(3)]], // [T, 4096]
    constant Q4Dims&     cfg     [[buffer(4)]], // a=T, b=qkvz_stride, c=z_offset(8192), d=gate_sigmoid(1)
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 5u;
    if (t >= cfg.a) return;
    const uint hv = blk & 31u;
    const ulong y_idx = (ulong)blk * 128u + tid;
    const float v = (float)(bfloat)y[y_idx];
    threadgroup float red[4];
    float ss = simd_sum(v * v);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = (red[0] + red[1]) + (red[2] + red[3]);
    const float zz = (float)qkvz[(ulong)t * cfg.b + cfg.c + hv * 128u + tid];
    const float g = (cfg.d != 0u)
        ? (1.0f / (1.0f + metal::precise::exp(-zz)))
        : (zz / (1.0f + metal::precise::exp(-zz)));
    const bfloat norm = (bfloat)(v * metal::precise::rsqrt(ss * (1.0f / 128.0f) + 1e-6f));
    out[y_idx] = (bfloat)((float)(bfloat)((float)norm * norm_w[tid]) * g);
}

// ----------------------------------------------------------------------------
// 5. QSA Full Attention: Prep Q/K/V/Indexer + KV Store + Dense/Sparse Split-K SDPA
// ----------------------------------------------------------------------------
// Prep Q + Gate from `q_raw[T, 8192]` (= [T, 16, 512]):
//   q_norm (1+w) + partial RoPE (64 dims) -> `q_rot[16, T, 256]`, `gate[T, 4096]`.
// Grid: (T * 16, 1, 1), TG: (256, 1, 1).
kernel void q4_qsa_prep_q_bf16(
    const device bfloat* q_raw  [[buffer(0)]], // [T, 8192]
    const device bfloat* q_norm [[buffer(1)]], // [256]
    const device bfloat* cos_tb [[buffer(2)]], // [max_pos, 64]
    const device bfloat* sin_tb [[buffer(3)]], // [max_pos, 64]
    device bfloat*       q_rot  [[buffer(4)]], // [16, T, 256]
    device bfloat*       gate   [[buffer(5)]], // [T, 4096]
    constant uint*       meta   [[buffer(6)]], // [T, rope_start_pos, depths_lo, depths_hi, is_tree]
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = meta[0];
    const uint t = blk >> 4u;
    const uint h = blk & 15u;
    if (t >= T) return;
    const ulong src = ((ulong)t * 16u + h) * 512u;
    const float v = (float)q_raw[src + tid];
    gate[((ulong)t * 16u + h) * 256u + tid] = q_raw[src + 256u + tid];

    threadgroup float red[8];
    float ss = simd_sum(v * v);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
    const bfloat vn = (bfloat)(v * inv * (1.0f + (float)q_norm[tid]));

    threadgroup float tg_r[64];
    if (tid < 64u) tg_r[tid] = (float)vn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat out_v = vn;
    if (tid < 64u) {
        const uint d_off = (meta[4] != 0u || meta[2] != 0u || meta[3] != 0u)
            ? (((t < 8u ? meta[2] : meta[3]) >> ((t & 7u) * 4u)) & 15u)
            : t;
        const ulong rpos = (ulong)(meta[1] + d_off) * 64u + tid;
        const float cs = (float)cos_tb[rpos];
        const float sn = (float)sin_tb[rpos];
        const float partner = (tid < 32u) ? -tg_r[tid + 32u] : tg_r[tid - 32u];
        out_v = (bfloat)(tg_r[tid] * cs + partner * sn);
    }
    q_rot[((ulong)h * T + t) * 256u + tid] = out_v;
}

// Match mx.quantize for a group of 32 values. Anchor the scale at the
// larger absolute endpoint and keep it in FP32 until all codes are known.
template <uint BITS>
inline void q4_store_quantized_kv(
    bfloat value, device uint* words, device bfloat* scales, device bfloat* biases,
    ulong group, uint lane
) {
    constexpr uint pack = 32u / BITS;
    constexpr float levels = float((1u << BITS) - 1u);
    const float x = float(value);
    const float lo = simd_min(x), hi = simd_max(x);
    const bool use_lo = abs(lo) > abs(hi);
    const float edge = use_lo ? lo : hi;
    // Fast division can move a halfway code across a rounding boundary.
    const float step = max(metal::precise::divide(hi - lo, levels), 1e-7f);
    const float initial = use_lo ? step : -step;
    const float q0 = round(metal::precise::divide(edge, initial));
    const float scale = q0 == 0.0f ? initial : metal::precise::divide(edge, q0);
    const float bias = q0 == 0.0f ? 0.0f : edge;
    uint word = uint(clamp(round(metal::precise::divide(x - bias, scale)), 0.0f, levels));
    #pragma unroll
    for (uint i = 1u; i < pack; i <<= 1u) {
        word |= simd_shuffle_down(word, (ushort)i) << (i * BITS);
    }
    if (lane % pack == 0u) words[group * BITS + lane / pack] = word;
    if (lane == 0u) {
        scales[group] = bfloat(scale);
        biases[group] = bfloat(bias);
    }
}

// Prep K (k_norm + partial RoPE) & V from strided `kv_idx[T, 1664]` -> store directly into KV cache!
// Supports bits=0 (bf16), bits=8 (q8_0 group32), bits=4 (q4_0 group32).
// Grid: (T * 2, 1, 1), TG: (256, 1, 1) -> 8 simdgroups of 32 lanes = 8 quant groups of 32!
template <uint BITS>
inline void impl_qsa_prep_kv_store(
    const device bfloat* kv_idx  ,
    const device bfloat* k_norm  ,
    const device bfloat* cos_tb  ,
    const device bfloat* sin_tb  ,
    device void*         k_cache ,
    device bfloat*       k_scale ,
    device bfloat*       k_bias  ,
    device void*         v_cache ,
    device bfloat*       v_scale ,
    device bfloat*       v_bias  ,
    constant uint*       meta    , // [T, start_pos, rope_start_pos, cap, depths_lo, depths_hi, is_tree]
    uint blk, uint tid, uint sg, uint lane,
    threadgroup float* red,
    threadgroup float* tg_r
) {
    const uint t = blk >> 1u;
    const uint h = blk & 1u;
    if (t >= meta[0]) return;
    const ulong kv_base = (ulong)t * 1664u;
    const float kv_raw = (float)kv_idx[kv_base + h * 256u + tid];
    const bfloat vv = kv_idx[kv_base + 512u + h * 256u + tid];

    float ss = simd_sum(kv_raw * kv_raw);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
    const bfloat kn = (bfloat)(kv_raw * inv * (1.0f + (float)k_norm[tid]));

    if (tid < 64u) tg_r[tid] = (float)kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat kf = kn;
    if (tid < 64u) {
        const uint d_off = (meta[6] != 0u || meta[4] != 0u || meta[5] != 0u)
            ? (((t < 8u ? meta[4] : meta[5]) >> ((t & 7u) * 4u)) & 15u)
            : t;
        const ulong rpos = (ulong)(meta[2] + d_off) * 64u + tid;
        const float cs = (float)cos_tb[rpos];
        const float sn = (float)sin_tb[rpos];
        const float partner = (tid < 32u) ? -tg_r[tid + 32u] : tg_r[tid - 32u];
        kf = (bfloat)(tg_r[tid] * cs + partner * sn);
    }

    const uint pos = meta[1] + t;
    const uint cap = meta[3];
    if constexpr (BITS == 0u) {
        device bfloat* kc = (device bfloat*)k_cache;
        device bfloat* vc = (device bfloat*)v_cache;
        const ulong off = ((ulong)h * cap + pos) * 256u + tid;
        kc[off] = kf;
        vc[off] = vv;
    } else {
        const ulong group = ((ulong)h * cap + pos) * 8u + sg;
        q4_store_quantized_kv<BITS>(kf, (device uint*)k_cache, k_scale, k_bias, group, lane);
        q4_store_quantized_kv<BITS>(vv, (device uint*)v_cache, v_scale, v_bias, group, lane);
    }
}

#define DEF_KV_STORE(NAME, BITS) \
kernel void NAME( \
    const device bfloat* kv_idx [[buffer(0)]], const device bfloat* k_norm [[buffer(1)]], \
    const device bfloat* cos_tb [[buffer(2)]], const device bfloat* sin_tb [[buffer(3)]], \
    device void* k_cache [[buffer(4)]], device bfloat* k_scale [[buffer(5)]], device bfloat* k_bias [[buffer(6)]], \
    device void* v_cache [[buffer(7)]], device bfloat* v_scale [[buffer(8)]], device bfloat* v_bias [[buffer(9)]], \
    constant uint* meta [[buffer(10)]], \
    uint blk [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float red[8]; threadgroup float tg_r[64]; \
    impl_qsa_prep_kv_store<BITS>(kv_idx,k_norm,cos_tb,sin_tb,k_cache,k_scale,k_bias,v_cache,v_scale,v_bias,meta,blk,tid,sg,lane,red,tg_r); }

DEF_KV_STORE(q4_qsa_prep_kv_store_bf16, 0u)
DEF_KV_STORE(q4_qsa_prep_kv_store_q8, 8u)
DEF_KV_STORE(q4_qsa_prep_kv_store_q4, 4u)

// Prep Indexer IQ (4 heads x 128) + update QSA raw ring & completed 4-token pooled groups.
// Kernel 5A: iq[T, 4, 128] norm + partial RoPE (64 dims). Grid: (T * 4, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_prep_iq_bf16(
    const device bfloat* kv_idx     [[buffer(0)]], // [T, 1664], iq at offset 1024
    const device bfloat* idx_q_norm [[buffer(1)]], // [128]
    const device bfloat* cos_tb     [[buffer(2)]],
    const device bfloat* sin_tb     [[buffer(3)]],
    device bfloat*       iq_out     [[buffer(4)]], // [T, 4, 128]
    constant uint*       meta       [[buffer(5)]], // [T, rope_start_pos, depths_lo, depths_hi, is_tree]
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    const uint h = blk & 3u;
    if (t >= meta[0]) return;
    const float v = (float)kv_idx[(ulong)t * 1664u + 1024u + h * 128u + tid];
    threadgroup float red[4];
    float ss = simd_sum(v * v);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = (red[0] + red[1]) + (red[2] + red[3]);
    const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
    const bfloat vn = (bfloat)(v * inv * (1.0f + (float)idx_q_norm[tid]));
    threadgroup float tg_r[64];
    if (tid < 64u) tg_r[tid] = (float)vn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat out_v = vn;
    if (tid < 64u) {
        const uint d_off = (meta[4] != 0u || meta[2] != 0u || meta[3] != 0u)
            ? (((t < 8u ? meta[2] : meta[3]) >> ((t & 7u) * 4u)) & 15u)
            : t;
        const ulong rpos = (ulong)(meta[1] + d_off) * 64u + tid;
        const float cs = (float)cos_tb[rpos];
        const float sn = (float)sin_tb[rpos];
        const float partner = (tid < 32u) ? -tg_r[tid + 32u] : tg_r[tid - 32u];
        out_v = (bfloat)(tg_r[tid] * cs + partner * sn);
    }
    iq_out[((ulong)t * 4u + h) * 128u + tid] = out_v;
}

// Kernel 5B: Update `qsa_k_raw[raw_ring, 128]` + pool any newly completed 4-token groups into `qsa_k_cmp[G, 128]`.
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_update_ik_bf16(
    const device bfloat* kv_idx     [[buffer(0)]], // [T, 1664], ik at offset 1536
    const device bfloat* idx_k_norm [[buffer(1)]], // [128]
    const device bfloat* cos_tb     [[buffer(2)]],
    const device bfloat* sin_tb     [[buffer(3)]],
    device bfloat*       k_raw_ring [[buffer(4)]], // [raw_ring, 128] in-place!
    device bfloat*       k_cmp      [[buffer(5)]], // [cap/4, 128] in-place!
    device bfloat*       prev_ring  [[buffer(6)]], // [raw_ring, 128] if record_hist
    device bfloat*       ik_hist    [[buffer(7)]], // [T, 128] if record_hist
    constant uint*       meta       [[buffer(8)]], // [T, start_pos, raw_ring, record_hist, rope_off, raw_width(128 or 256)]
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = meta[0];
    const uint start_pos = meta[1];
    const uint raw_ring = meta[2];
    const bool rec = (meta[3] != 0u);
    const uint rope_off = meta[4];
    const uint raw_width = meta[5]; // 128 (target text-only) or 256 (MTP custom_rope storing [ik, cos, sin])

    if (rec) {
        for (uint r = 0u; r < raw_ring; ++r) {
            prev_ring[(ulong)r * 128u + tid] = k_raw_ring[(ulong)r * raw_width + tid];
        }
    }
    threadgroup float red[4];
    threadgroup float tg_r[64];
    // Write each token and immediately pool any completed 4-token group so raw_ring=8 never wraps before pooling!
    for (uint t = 0u; t < T; ++t) {
        const uint pos = start_pos + t;
        const uint slot = pos % raw_ring;
        const bfloat v = kv_idx[(ulong)t * 1664u + 1536u + tid];
        if (rec) ik_hist[(ulong)t * 128u + tid] = v;
        k_raw_ring[(ulong)slot * raw_width + tid] = v;
        if (raw_width == 256u && tid < 64u) {
            const ulong rp = (ulong)(pos + rope_off) * 64u + tid;
            k_raw_ring[(ulong)slot * 256u + 128u + tid] = cos_tb[rp];
            k_raw_ring[(ulong)slot * 256u + 192u + tid] = sin_tb[rp];
        }
        if ((pos & 3u) == 3u) {
            const uint g = pos >> 2u;
            const uint p0 = g * 4u;
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                sum += (float)k_raw_ring[(ulong)((p0 + j) % raw_ring) * raw_width + tid];
            }
            const float pooled = (float)(bfloat)(sum * 0.25f);
            float ss = simd_sum(pooled * pooled);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = (red[0] + red[1]) + (red[2] + red[3]);
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
            const bfloat vn = (bfloat)(pooled * inv * (1.0f + (float)idx_k_norm[tid]));
            if (tid < 64u) tg_r[tid] = (float)vn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bfloat out_v = vn;
            if (tid < 64u) {
                float cs, sn;
                if (raw_width == 256u) {
                    const uint gslot = p0 % raw_ring;
                    cs = (float)k_raw_ring[(ulong)gslot * 256u + 128u + tid];
                    sn = (float)k_raw_ring[(ulong)gslot * 256u + 192u + tid];
                } else {
                    const ulong rpos = (ulong)(p0 + rope_off) * 64u + tid;
                    cs = (float)cos_tb[rpos];
                    sn = (float)sin_tb[rpos];
                }
                const float partner = (tid < 32u) ? -tg_r[tid + 32u] : tg_r[tid - 32u];
                out_v = (bfloat)(tg_r[tid] * cs + partner * sn);
            }
            k_cmp[(ulong)g * 128u + tid] = out_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Rollback QSA raw ring to `n_keep` tokens from `start_pos`.
kernel void q4_qsa_raw_rollback_bf16(
    const device bfloat* prev_ring  [[buffer(0)]],
    const device bfloat* ik_hist    [[buffer(1)]],
    device bfloat*       k_raw_ring [[buffer(2)]],
    constant Q4Dims&     cfg        [[buffer(3)]], // a=n_keep, b=start_pos, c=raw_ring
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint nk = cfg.a, start_pos = cfg.b, raw_ring = cfg.c;
    for (uint r = 0u; r < raw_ring; ++r) {
        k_raw_ring[(ulong)r * 128u + tid] = prev_ring[(ulong)r * 128u + tid];
    }
    for (uint t = 0u; t < nk; ++t) {
        const uint slot = (start_pos + t) % raw_ring;
        k_raw_ring[(ulong)slot * 128u + tid] = ik_hist[(ulong)t * 128u + tid];
    }
}

// Tree-mode QSA: copy raw ik[0..T-1] from kv_idx -> ik_hist[T, 128] (leaves raw ring & cmp untouched until commit_tree!).
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_save_ik_tree_bf16(
    const device bfloat* kv_idx  [[buffer(0)]], // [T, 1664]
    device bfloat*       ik_hist [[buffer(1)]], // [T, 128]
    constant Q4Dims&     cfg     [[buffer(2)]], // a=T
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint T = cfg.a;
    for (uint t = 0u; t < T; ++t) {
        ik_hist[(ulong)t * 128u + tid] = kv_idx[(ulong)t * 1664u + 1536u + tid];
    }
}

// Commit QSA indexer raw ring + pooled groups along accepted tree path `path_nodes[0..n_keep-1]` (`n_keep <= 16`).
// Grid: (1, 1, 1), TG: (128, 1, 1).
kernel void q4_qsa_commit_ik_path_bf16(
    const device bfloat* ik_hist    [[buffer(0)]], // [T, 128]
    const device bfloat* idx_k_norm [[buffer(1)]], // [128]
    const device bfloat* cos_tb     [[buffer(2)]],
    const device bfloat* sin_tb     [[buffer(3)]],
    device bfloat*       k_raw_ring [[buffer(4)]], // [raw_ring, 128] in-place!
    device bfloat*       k_cmp      [[buffer(5)]], // [cap/4, 128] in-place!
    constant uint*       meta       [[buffer(6)]], // [n_keep, start_pos, raw_ring, path[0..15]]
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint nk = meta[0];
    const uint start_pos = meta[1];
    const uint raw_ring = meta[2];
    threadgroup float red[4];
    threadgroup float tg_r[64];
    for (uint s = 0u; s < nk; ++s) {
        const uint pos = start_pos + s;
        const uint slot = pos % raw_ring;
        const uint u = meta[3u + s];
        k_raw_ring[(ulong)slot * 128u + tid] = ik_hist[(ulong)u * 128u + tid];
        if ((pos & 3u) == 3u) {
            const uint g = pos >> 2u;
            const uint p0 = g * 4u;
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                sum += (float)k_raw_ring[(ulong)((p0 + j) % raw_ring) * 128u + tid];
            }
            const float pooled = (float)(bfloat)(sum * 0.25f);
            float ss = simd_sum(pooled * pooled);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = (red[0] + red[1]) + (red[2] + red[3]);
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
            const bfloat vn = (bfloat)(pooled * inv * (1.0f + (float)idx_k_norm[tid]));
            if (tid < 64u) tg_r[tid] = (float)vn;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bfloat out_v = vn;
            if (tid < 64u) {
                const ulong rpos = (ulong)p0 * 64u + tid;
                const float cs = (float)cos_tb[rpos];
                const float sn = (float)sin_tb[rpos];
                const float partner = (tid < 32u) ? -tg_r[tid + 32u] : tg_r[tid - 32u];
                out_v = (bfloat)(tg_r[tid] * cs + partner * sn);
            }
            k_cmp[(ulong)g * 128u + tid] = out_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Compact QSA KV cache in-place along strictly-increasing `path_nodes[0..n_keep-1]` (`n_keep <= 16`, called ONLY when !is_linear_prefix!).
// Grid: (2, 1, 1) -> 2 KV heads, TG: (256, 1, 1).
kernel void q4_qsa_compact_kv_path(
    device void*   k_cache [[buffer(0)]],
    device bfloat* k_scale [[buffer(1)]],
    device bfloat* k_bias  [[buffer(2)]],
    device void*   v_cache [[buffer(3)]],
    device bfloat* v_scale [[buffer(4)]],
    device bfloat* v_bias  [[buffer(5)]],
    constant uint* meta    [[buffer(6)]], // [n_keep, start_pos, cap, bits(0/8/4), path[0..15]]
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint nk = meta[0];
    const uint start_pos = meta[1];
    const uint cap = meta[2];
    const uint bits = meta[3];
    for (uint s = 0u; s < nk; ++s) {
        const uint src_off = meta[4u + s];
        if (src_off == s) continue;
        const uint dst_pos = start_pos + s;
        const uint src_pos = start_pos + src_off;
        if (bits == 0u) {
            device bfloat* kc = (device bfloat*)k_cache;
            device bfloat* vc = (device bfloat*)v_cache;
            kc[((ulong)h * cap + dst_pos) * 256u + tid] = kc[((ulong)h * cap + src_pos) * 256u + tid];
            vc[((ulong)h * cap + dst_pos) * 256u + tid] = vc[((ulong)h * cap + src_pos) * 256u + tid];
        } else {
            const uint w_dim = (bits == 8u) ? 64u : 32u;
            if (tid < w_dim) {
                device uint* kc = (device uint*)k_cache;
                device uint* vc = (device uint*)v_cache;
                kc[((ulong)h * cap + dst_pos) * w_dim + tid] = kc[((ulong)h * cap + src_pos) * w_dim + tid];
                vc[((ulong)h * cap + dst_pos) * w_dim + tid] = vc[((ulong)h * cap + src_pos) * w_dim + tid];
            }
            if (tid < 8u) {
                const ulong d_s = ((ulong)h * cap + dst_pos) * 8u + tid;
                const ulong s_s = ((ulong)h * cap + src_pos) * 8u + tid;
                k_scale[d_s] = k_scale[s_s]; k_bias[d_s] = k_bias[s_s];
                v_scale[d_s] = v_scale[s_s]; v_bias[d_s] = v_bias[s_s];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. QSA index scores and stable top-k selection
// ----------------------------------------------------------------------------
inline float q4_qsa_dot4(thread const float4 (&q)[4], float4 k) {
    float total = 0.0f;
    #pragma unroll
    for (uint h = 0; h < 4; ++h) {
        const float d = simd_sum(dot(q[h], k));
        if (d > 0.0f) total += d;
    }
    return total;
}

// Each SIMD group holds four keys while it scores the query rows.
// The head order and the four adjacent coordinates per lane match scalar decode.
kernel void q4_qsa_score_f32(
    const device bfloat4* iq     [[buffer(0)]],
    const device bfloat4* groups [[buffer(1)]],
    device float*         scores [[buffer(2)]],
    constant Q4Dims&      cfg    [[buffer(3)]], // a=T, b=start_pos, c=n_groups, d=is_tree
    uint block [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint base = block * 32u + sg * 4u;
    if (base >= cfg.c) return;
    bfloat4 keys[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint g = min(base + j, cfg.c - 1u);
        keys[j] = groups[g * 32u + lane];
    }
    for (uint r = 0; r < cfg.a; ++r) {
        const uint complete = (cfg.b + (cfg.d ? 0u : r + 1u)) >> 2;
        float4 q[4];
        #pragma unroll
        for (uint h = 0; h < 4; ++h) q[h] = float4(iq[(r * 4u + h) * 32u + lane]);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float total = q4_qsa_dot4(q, float4(keys[j]));
            const uint g = base + j;
            if (lane == 0 && g < cfg.c) scores[r * cfg.c + g] = g < complete ? total : -INFINITY;
        }
    }
}

// IEEE-754 order-preserving float -> uint32 key (monotone increasing on [-inf, +inf]).
inline uint float_to_ord_u32(float f) {
    const uint u = as_type<uint>(f);
    if (u == 0x80000000u) return 0x80000000u; // Both zero signs share a rank.
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// A skipped block has at least 512 better maxima. Lower IDs win ties in both selections.
// Compare the full FP32 keys, including negative values and the causal mask.
kernel void q4_qsa_peaks_u32(
    const device float* scores [[buffer(0)]],
    device uint* peaks         [[buffer(1)]],
    constant Q4Dims& cfg       [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]
) {
    const uint blocks = (cfg.b + 15u) / 16u;
    if (pos.x >= blocks) return;
    uint best = 0;
    const uint start = pos.x * 16u;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        if (start + j < cfg.b) best = max(best, float_to_ord_u32(scores[pos.y * cfg.b + start + j]));
    }
    peaks[pos.y * blocks + pos.x] = best;
}

// Stopping above bit zero gives a lower bound on the 512th key.
template <int low_bit, uint N>
inline uint q4_qsa_cutoff(
    thread const uint (&keys)[N], threadgroup uint* counts, uint sg, uint lane, thread uint& above
) {
    uint cutoff = 0;
    for (int bit = 31; bit >= low_bit; --bit) {
        const uint probe = cutoff | (1u << bit);
        uint count = 0;
        #pragma unroll
        for (uint j = 0; j < N; ++j) count += uint(keys[j] >= probe);
        count = simd_sum(count);
        if (lane == 0) counts[sg] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total = simd_sum(lane < 16 ? counts[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (total >= 512u) cutoff = probe;
        else above = total;
    }
    return cutoff;
}

// Prefix sums resolve ties and emit groups in KV order without a final sort.
template <uint N>
inline void q4_qsa_select512(
    thread const uint (&keys)[N], thread const uint (&ids)[N],
    threadgroup uint* selected, threadgroup uint* counts, uint sg, uint lane
) {
    uint above = 0, equal = 0;
    const uint cutoff = q4_qsa_cutoff<0>(keys, counts, sg, lane, above);
    #pragma unroll
    for (uint j = 0; j < N; ++j) equal += uint(keys[j] == cutoff);
    const uint prefix = simd_prefix_exclusive_sum(equal);
    if (lane == 31) counts[sg] = prefix + equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prior = simd_sum(lane < sg ? counts[lane] : 0u) + prefix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = 0;
    #pragma unroll
    for (uint j = 0; j < N; ++j) {
        const bool tie = keys[j] == cutoff;
        mask |= uint(keys[j] > cutoff || (tie && prior + above < 512u)) << j;
        prior += uint(tie);
    }
    const uint n = popcount(mask);
    const uint local = simd_prefix_exclusive_sum(n);
    if (lane == 31) counts[sg] = local + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = simd_sum(lane < sg ? counts[lane] : 0u) + local;
    #pragma unroll
    for (uint j = 0; j < N; ++j) if (mask & (1u << j)) selected[pos++] = ids[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One 512-thread group selects up to 8192 block maxima, then their 8192 scores.
// Zero pads the final block below the ordered key for negative infinity.
kernel void q4_qsa_top512_u32(
    const device float* scores [[buffer(0)]],
    const device uint* peaks   [[buffer(1)]],
    device uint* group_ids     [[buffer(2)]],
    constant Q4Dims& cfg       [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint selected[512], counts[16];
    const uint nb = (cfg.b + 15u) / 16u;
    // Most screened rows retain fewer than 2048 candidates. Compact their
    // masks in KV order so a single selection suffices. Large ties fall through.
    threadgroup uint candidates[2048];
    if (cfg.d) {
        const uint stride = (cfg.b + 31u) / 32u;
        uint masks[8], n = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint b = tid * 8u + j;
            masks[j] = b < stride ? peaks[cfg.a * nb + t * stride + b] : 0u;
            n += popcount(masks[j]);
        }
        const uint local = simd_prefix_exclusive_sum(n);
        if (lane == 31u) counts[sg] = local + n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total = simd_sum(lane < 16u ? counts[lane] : 0u);
        if (total <= 2048u) {
            uint pos = simd_sum(lane < sg ? counts[lane] : 0u) + local;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                uint mask = masks[j];
                while (mask) {
                    candidates[pos++] = (tid * 8u + j) * 32u + ctz(mask);
                    mask &= mask - 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint keys[4], ids[4];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint r = tid * 4u + j;
                ids[j] = r < total ? candidates[r] : 0u;
                keys[j] = r < total ? float_to_ord_u32(scores[t * cfg.b + ids[j]]) : 0u;
            }
            q4_qsa_select512(keys, ids, selected, counts, sg, lane);
            group_ids[t * 512u + tid] = selected[tid];
            return;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint keys[16], ids[16];
    if (nb > 512u) {
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const uint b = tid * 16u + j;
            ids[j] = b;
            keys[j] = b < nb ? peaks[t * nb + b] : 0u;
        }
        q4_qsa_select512(keys, ids, selected, counts, sg, lane);
    }
    const uint block = nb > 512u ? selected[tid] : tid;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const uint i = block * 16u + j;
        ids[j] = i;
        keys[j] = i < cfg.b ? float_to_ord_u32(scores[t * cfg.b + i]) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q4_qsa_select512(keys, ids, selected, counts, sg, lane);
    group_ids[t * 512u + tid] = selected[tid];
}

#if __METAL_VERSION__ >= 400
inline void q4_qsa_tile_peaks(device uint* peaks, float v, uint base, uint n, uint t, uint lane) {
    const uint blocks = (n + 15u) / 16u;
    const uint b = base / 16u;
    const uint key = float_to_ord_u32(v);
    const uint lo = simd_max(lane < 16u ? key : 0u);
    const uint hi = simd_max(lane >= 16u ? key : 0u);
    if (lane == 0u) {
        peaks[t * blocks + b] = lo;
        if (b + 1u < blocks) peaks[t * blocks + b + 1u] = hi;
    }
}

// The packed copy only screens groups. Keep the BF16 keys for the final score.
// Each SIMD group packs one changed key and/or measures one query head.
kernel void q4_qsa_pack(
    const device bfloat4* iq     [[buffer(0)]],
    const device bfloat4* keys   [[buffer(1)]],
    device char4* packed         [[buffer(2)]],
    device float2* norms         [[buffer(3)]],
    device float* qm             [[buffer(4)]],
    constant Q4Dims& cfg         [[buffer(5)]],
    constant uint& first         [[buffer(6)]],
    uint pos  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = pos / 32u;
    if (row < cfg.a * 4u) {
        const float4 q = float4(iq[pos]);
        const float norm = sqrt(simd_sum(dot(q, q)));
        if (lane == 0u) qm[row] = norm <= 0x1p32f ? norm + 0x1p-48f : -1.0f;
    }
    if (first + row >= cfg.c) return;
    const uint off = first * 32u + pos;
    const float4 k = float4(keys[off]);
    const float4 a = abs(k);
    const float hi = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    if (!(hi <= 0x1p32f)) {
        packed[off] = char4(0);
        if (lane == 0u) norms[first + row] = float2(0.0f, -1.0f);
        return;
    }
    const float scale = max(hi / 127.0f, 0x1p-60f);
    const char4 code = char4(clamp(rint(k / scale), -127.0f, 127.0f));
    packed[off] = code;
    const float4 residual = fma(-float4(code), scale, k);
    const float2 norm = sqrt(simd_sum(float2(dot(residual, residual), dot(k, k))));
    // Cauchy-Schwarz bounds the packing error by ||q|| * ||residual||.
    // 1e-4 covers both 128-term FP32 dot products, norms and head sums.
    // The additive floor covers flushed subnormals in the squared norms.
    const float radius = norm.x + 0.0001f * (norm.x + norm.y) + 0x1p-48f;
    if (lane == 0u) norms[first + row] = float2(scale, radius);
}

// Two query rows share 32 keys. Keep an upper bound per score and a lower bound per block.
kernel void q4_qsa_screen_nax(
    const device bfloat* iq     [[buffer(0)]],
    const device int8_t* groups [[buffer(1)]],
    device float* scores        [[buffer(2)]],
    constant Q4Dims& cfg        [[buffer(3)]],
    const device float2* norms  [[buffer(4)]],
    device uint* peaks          [[buffer(5)]],
    const device float* qm      [[buffer(6)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint row = block.y * 8u, base = (block.x * 4u + sg) * 32u;
    if (base >= cfg.c) return;
    const int rows = int(min(cfg.a * 4u - row, 8u));
    const int cols = int(min(cfg.c - base, 32u));
    using shape = extents<int, dynamic_extent, dynamic_extent>;
    using matrix = tensor<device bfloat, shape, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    const auto strides = array<int64_t, 2>{1, 128};
    matrix q((device bfloat*)(iq + row * 128u), shape(128, rows), strides);
    using wmatrix = tensor<device int8_t, shape, tensor_inline>;
    wmatrix k((device int8_t*)(groups + base * 128u), shape(128, cols), strides);
    auto q0 = q.slice<32, 8>(0, 0);
    auto k0 = k.slice<32, 32>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    if (rows == 8 && cols == 32) {
        #pragma unroll
        for (int i = 0; i < 128; i += 32) {
            auto qi = q.slice<32, 8>(i, 0);
            auto ki = k.slice<32, 32>(i, 0);
            op.run(qi, ki, acc);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 128; i += 32) {
            matrix qi((device bfloat*)(iq + row * 128u + i), shape(32, rows), strides);
            wmatrix ki((device int8_t*)(groups + base * 128u + i), shape(32, cols), strides);
            op.run(qi, ki, acc);
        }
    }

    threadgroup float tile[4][8][32];
    using output = tensor<threadgroup float, extents<int, 32, 8>, tensor_inline>;
    output partial(&tile[sg][0][0], extents<int, 32, 8>(), array<int64_t, 2>{1, 32});
    acc.store(partial);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < rows; i += 4) {
        const uint t = (row + i) / 4u;
        const uint complete = (cfg.b + (cfg.d ? 0u : t + 1u)) / 4u;

        const float2 key = norms[min(cfg.c - 1u, base + lane)];
        bool safe = key.y >= 0.0f;
        float lo = 0.0f, hi = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float qn = qm[t * 4u + h];
            safe = safe && qn >= 0.0f;
            const float v = tile[sg][i + h][lane] * key.x;
            const float radius = qn * key.y;
            lo += max(0.0f, v - radius);
            hi += max(0.0f, v + radius);
        }
        if (!safe) { lo = 0.0f; hi = INFINITY; }
        if (base + lane >= min(cfg.c, complete)) lo = hi = -INFINITY;
        if (base + lane < cfg.c) scores[t * cfg.c + base + lane] = hi;
        q4_qsa_tile_peaks(peaks, lo, base, cfg.c, t, lane);
    }
}

// The 512th largest block lower bound cannot exceed the 512th true score.
// Rounding the threshold down saves iterations and can only add candidates.
kernel void q4_qsa_screen_bound(
    const device uint* peaks   [[buffer(0)]],
    constant Q4Dims& cfg       [[buffer(1)]],
    device float* bound        [[buffer(2)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint counts[16];
    const uint nb = (cfg.c + 15u) / 16u;
    uint keys[16];
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const uint b = tid * 16u + j;
        keys[j] = b < nb ? peaks[t * nb + b] : 0u;
    }
    uint above = 0;
    const uint cutoff = q4_qsa_cutoff<14>(keys, counts, sg, lane, above);
    if (tid == 0u) bound[t] = cutoff <= 0x80000000u ? 0.0f : as_type<float>(cutoff ^ 0x80000000u);
}

// All possible winners use the same dot products and head order as single-token decode.
kernel void q4_qsa_rescore(
    const device bfloat4* iq     [[buffer(0)]],
    const device bfloat4* groups [[buffer(1)]],
    device float* scores         [[buffer(2)]],
    constant Q4Dims& cfg         [[buffer(3)]],
    const device float* bound    [[buffer(4)]],
    device uint* peaks           [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint base = pos.x - lane;
    if (base >= cfg.c) return;
    const uint j = pos.y * cfg.c + pos.x;
    const uint complete = (cfg.b + (cfg.d ? 0u : pos.y + 1u)) / 4u;
    float x = pos.x < cfg.c ? scores[j] : -INFINITY;
    const float floor = bound[pos.y];
    const bool candidate = pos.x < min(cfg.c, complete) && (floor == 0.0f || x >= floor);
    uint mask = simd_or(candidate ? 1u << lane : 0u);
    if (mask) {
        float4 q[4];
        #pragma unroll
        for (uint h = 0; h < 4; ++h) q[h] = float4(iq[(pos.y * 4u + h) * 32u + lane]);
        while (mask) {
            const uint i = ctz(mask);
            mask &= mask - 1u;
            const float exact = q4_qsa_dot4(q, float4(groups[(base + i) * 32u + lane]));
            if (lane == i) {
                x = exact;
                scores[j] = exact;
            }
        }
    }
    const uint winners = simd_or(x >= floor && pos.x < min(cfg.c, complete) ? 1u << lane : 0u);
    if (lane == 0u) {
        const uint off = ((cfg.c + 15u) / 16u) * cfg.a;
        peaks[off + pos.y * ((cfg.c + 31u) / 32u) + base / 32u] = winners;
    }
    q4_qsa_tile_peaks(peaks, x, base, cfg.c, pos.y, lane);
}
#endif

// Single-launch exact top-`keep` (e.g., 512) selector via 3-stage 11+11+10-bit radix threshold!
// 100% exact & deterministic (ascending group-id order, lowest-index tie-break). Works for ANY n_groups >= keep.
// Grid: (T, 1, 1), TG: (256, 1, 1). Uses 8 KB TG SRAM, ZERO extra global scratch!
// Parallel 256-thread descending k-th histogram bucket finder (bit-exact to serial high-to-low scan).
template <uint NBINS>
inline void q4_hist_find_kth_desc(
    const threadgroup atomic_uint* hist,
    uint need,
    threadgroup uint* out_thresh,
    threadgroup uint* out_rem,
    threadgroup uint* tg_sg,
    uint tid
) {
    constexpr uint B = NBINS / 256u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint b_hi = (255u - tid) * B + (B - 1u);
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < B; ++j) {
        my_sum += atomic_load_explicit(&hist[b_hi - j], memory_order_relaxed);
    }
    const uint lpfx = simd_prefix_exclusive_sum(my_sum);
    const uint wsum = simd_sum(my_sum);
    if (lane == 0u) tg_sg[sg] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gpfx = lpfx;
    #pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
        if (w < sg) gpfx += tg_sg[w];
    }
    if (gpfx < need && gpfx + my_sum >= need) {
        uint acc = gpfx;
        #pragma unroll
        for (uint j = 0u; j < B; ++j) {
            const uint b = b_hi - j;
            const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + cnt >= need) {
                *out_thresh = b;
                if (out_rem) *out_rem = need - acc;
                break;
            }
            acc += cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void q4_qsa_topk_groups_u32(
    const device float* scores    [[buffer(0)]], // [T, n_groups]
    device uint*        group_ids [[buffer(1)]], // [T, keep]
    constant Q4Dims&    cfg       [[buffer(2)]], // a=T, b=n_groups, c=keep
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (t >= cfg.a) return;
    const uint N = cfg.b;
    const uint K = cfg.c;
    const device float* row = scores + (ulong)t * N;
    device uint* out = group_ids + (ulong)t * K;

    if (N <= K) {
        for (uint i = tid; i < N; i += 256u) out[i] = i;
        return;
    }

    threadgroup atomic_uint hist[2048];
    threadgroup atomic_uint out_pos;
    threadgroup uint tg_out[512];
    threadgroup uint tg_sg[8];
    threadgroup uint tg_thresh_hi;
    threadgroup uint tg_thresh_mid;
    threadgroup uint tg_thresh_lo;
    threadgroup uint tg_need_mid;
    threadgroup uint tg_need_lo;

    const bool use_tg_sort = (K <= 512u);

    // --- Stage 1: top 11 bits (bits 31..21) ---
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&out_pos, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < N; i += 256u) {
        const uint k = float_to_ord_u32(row[i]);
        atomic_fetch_add_explicit(&hist[k >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q4_hist_find_kth_desc<2048u>(hist, K, &tg_thresh_hi, &tg_need_mid, tg_sg, tid);
    const uint b_hi = tg_thresh_hi;

    // --- Stage 2: mid 11 bits (bits 20..10), emitting strictly-greater from Stage 1 ---
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < N; i += 256u) {
        const uint k = float_to_ord_u32(row[i]);
        const uint hi = k >> 21u;
        if (hi > b_hi) {
            const uint dst = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (dst < K) {
                if (use_tg_sort) tg_out[dst] = i;
                else out[dst] = i;
            }
        } else if (hi == b_hi) {
            atomic_fetch_add_explicit(&hist[(k >> 10u) & 2047u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q4_hist_find_kth_desc<2048u>(hist, tg_need_mid, &tg_thresh_mid, &tg_need_lo, tg_sg, tid);
    const uint b_mid = tg_thresh_mid;

    // --- Stage 3: low 10 bits (bits 9..0), emitting strictly-greater from Stage 2 ---
    for (uint b = tid; b < 1024u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < N; i += 256u) {
        const uint k = float_to_ord_u32(row[i]);
        if ((k >> 21u) == b_hi) {
            const uint mid = (k >> 10u) & 2047u;
            if (mid > b_mid) {
                const uint dst = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
                if (dst < K) {
                    if (use_tg_sort) tg_out[dst] = i;
                    else out[dst] = i;
                }
            } else if (mid == b_mid) {
                atomic_fetch_add_explicit(&hist[k & 1023u], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    q4_hist_find_kth_desc<1024u>(hist, tg_need_lo, &tg_thresh_lo, nullptr, tg_sg, tid);
    const uint b_lo = tg_thresh_lo;
    const uint exact_key = (b_hi << 21u) | (b_mid << 10u) | b_lo;

    // Emit strictly > exact_key within (b_hi, b_mid)
    for (uint i = tid; i < N; i += 256u) {
        const uint k = float_to_ord_u32(row[i]);
        if ((k >> 10u) == ((b_hi << 11u) | b_mid) && (k & 1023u) > b_lo) {
            const uint dst = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (dst < K) {
                if (use_tg_sort) tg_out[dst] = i;
                else out[dst] = i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic lowest-index tie-break for exact ties (exits early as soon as pos == K!)
    uint pos = atomic_load_explicit(&out_pos, memory_order_relaxed);
    if (pos < K) {
        const uint sg = tid >> 5u;
        const uint lane = tid & 31u;
        threadgroup uint tg_tie_w[8];
        for (uint base = 0u; base < N && pos < K; base += 256u) {
            const uint idx = base + tid;
            const uint m = (idx < N && float_to_ord_u32(row[idx]) == exact_key) ? 1u : 0u;
            const uint lpfx = simd_prefix_exclusive_sum(m);
            const uint wsum = simd_sum(m);
            if (lane == 0u) tg_tie_w[sg] = wsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint gpfx = lpfx;
            uint blk_tot = 0u;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                if (w < sg) gpfx += tg_tie_w[w];
                blk_tot += tg_tie_w[w];
            }
            if (m != 0u && (pos + gpfx) < K) {
                if (use_tg_sort) tg_out[pos + gpfx] = idx;
                else out[pos + gpfx] = idx;
            }
            pos += blk_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // O(K log^2 K) in-SRAM bitonic sort (2 KB TG SRAM, ~3 us, independent of N up to 512K!)
    // Guarantees 100% bit-exact determinism and strictly-ascending KV gather order.
    if (use_tg_sort) {
        for (uint i = K + tid; i < 512u; i += 256u) tg_out[i] = 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_sz = 2u; k_sz <= 512u; k_sz <<= 1u) {
            for (uint j_st = k_sz >> 1u; j_st > 0u; j_st >>= 1u) {
                const uint block = tid / j_st;
                const uint offset = tid & (j_st - 1u);
                const uint i0 = block * (j_st << 1u) + offset;
                const uint i1 = i0 + j_st;
                const bool asc = ((i0 & k_sz) == 0u);
                const uint a = tg_out[i0];
                const uint b = tg_out[i1];
                if (asc ? (a > b) : (a < b)) {
                    tg_out[i0] = b;
                    tg_out[i1] = a;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < K; i += 256u) out[i] = tg_out[i];
    }
}

// ----------------------------------------------------------------------------
// 7. QSA Split-K Online-Softmax SDPA (Dense & Sparse, BF16 / Q8_0 / Q4_0) + Merge+Gate
// ----------------------------------------------------------------------------
// Grid: (1, T * 2, n_splits=8), TG: (256, 1, 1) -> 8 simdgroups = 8 Q heads per KV head!
template <uint BITS, bool SPARSE, typename TgVec4>
inline void impl_qsa_sdpa_splitk(
    const device bfloat* q,
    const device void*   k_cache,
    const device bfloat* k_scale,
    const device bfloat* k_bias,
    const device void*   v_cache,
    const device bfloat* v_scale,
    const device bfloat* v_bias,
    const device uint*   group_ids, // [T, keep] when SPARSE
    device float*        o_part,    // [n_splits, 16, T, 256]
    device float*        lse_part,  // [n_splits, 16, T]
    constant uint*       meta,      // [T, start_pos, cap, n_splits, keep]
    uint3 tg_id,
    uint sg,
    uint lane,
    threadgroup TgVec4* tg_k4,
    threadgroup TgVec4* tg_v4,
    threadgroup uint*   tg_val
) {
    const uint T = meta[0];
    const uint start_pos = meta[1];
    const uint cap = meta[2];
    const uint n_splits = meta[3];
    const uint keep = meta[4];
    const uint tree_total = meta[13]; // 0 = causal, >0 = tree mode with `tree_total` nodes starting at `start_pos`
    const bool is_tree = (tree_total != 0u);

    const uint sp = tg_id.z;
    const uint h_kv = tg_id.y & 1u;
    const uint t = tg_id.y >> 1u;
    const uint h_q = h_kv * 8u + sg;
    const uint d0 = lane * 8u;
    const uint v_idx = lane * 2u;

    const uint anc_mask_t = is_tree
        ? ((meta[5u + (t >> 1u)] >> ((t & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;
    const uint seen = is_tree ? (start_pos + tree_total) : (start_pos + t + 1u);
    const uint tail = is_tree ? ((start_pos >> 2u) << 2u) : ((seen >> 2u) << 2u);
    const uint tail_len = seen - tail;
    const uint count = SPARSE ? (keep * 4u + tail_len) : seen;
    const uint chunk = (count + n_splits - 1u) / n_splits;
    const uint j_start = sp * chunk;
    const uint j_end = min(count, j_start + chunk);

    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e)
    const ulong q_off = (((ulong)h_q * T + t) * 256u) + d0;
    const device bfloat4* qp4 = (const device bfloat4*)(q + q_off);
    const float4 q0 = float4(qp4[0]) * SCALE_LOG2;
    const float4 q1 = float4(qp4[1]) * SCALE_LOG2;

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_i = -1e38f;
    float l_i = 0.0f;

    const ulong idx_base = (ulong)t * keep;

    for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
        const uint j = j0 + sg;
        uint pos = 0u;
        bool ok = false;
        if (SPARSE) {
            const bool grouped = j < (keep * 4u);
            pos = grouped ? (group_ids[idx_base + (j >> 2u)] * 4u + (j & 3u)) : (tail + (j - keep * 4u));
            ok = (j < j_end) && (pos < (grouped ? tail : seen));
        } else {
            pos = j;
            ok = (j < j_end);
        }
        if (ok && is_tree && pos >= start_pos) {
            ok = ((anc_mask_t >> (pos - start_pos)) & 1u) != 0u;
        }
        if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
        if (ok) {
            const uint dst_v = sg * 64u + v_idx;
            if (BITS == 0u) {
                const device bfloat4* kc4 = (const device bfloat4*)((const device bfloat*)k_cache + ((ulong)h_kv * cap + pos) * 256u + d0);
                const device bfloat4* vc4 = (const device bfloat4*)((const device bfloat*)v_cache + ((ulong)h_kv * cap + pos) * 256u + d0);
                tg_k4[dst_v + 0u] = TgVec4(kc4[0]);
                tg_k4[dst_v + 1u] = TgVec4(kc4[1]);
                tg_v4[dst_v + 0u] = TgVec4(vc4[0]);
                tg_v4[dst_v + 1u] = TgVec4(vc4[1]);
            } else if (BITS == 8u) {
                const ulong row_kv = (ulong)h_kv * cap + pos;
                const uint2 kw = ((const device uint2*)k_cache)[row_kv * 32u + lane];
                const uint2 vw = ((const device uint2*)v_cache)[row_kv * 32u + lane];
                const ulong s_off = row_kv * 8u + (lane >> 2u);
                const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
                const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
                const float4 k0 = float4((float)(kw.x & 255u), (float)((kw.x >> 8u) & 255u), (float)((kw.x >> 16u) & 255u), (float)(kw.x >> 24u)) * ks + kb;
                const float4 k1 = float4((float)(kw.y & 255u), (float)((kw.y >> 8u) & 255u), (float)((kw.y >> 16u) & 255u), (float)(kw.y >> 24u)) * ks + kb;
                const float4 v0 = float4((float)(vw.x & 255u), (float)((vw.x >> 8u) & 255u), (float)((vw.x >> 16u) & 255u), (float)(vw.x >> 24u)) * vs + vb;
                const float4 v1 = float4((float)(vw.y & 255u), (float)((vw.y >> 8u) & 255u), (float)((vw.y >> 16u) & 255u), (float)(vw.y >> 24u)) * vs + vb;
                tg_k4[dst_v + 0u] = TgVec4(clamp(k0, -65504.0f, 65504.0f));
                tg_k4[dst_v + 1u] = TgVec4(clamp(k1, -65504.0f, 65504.0f));
                tg_v4[dst_v + 0u] = TgVec4(clamp(v0, -65504.0f, 65504.0f));
                tg_v4[dst_v + 1u] = TgVec4(clamp(v1, -65504.0f, 65504.0f));
            } else if (BITS == 4u) {
                const ulong row_kv = (ulong)h_kv * cap + pos;
                const uint kw = ((const device uint*)k_cache)[row_kv * 32u + lane];
                const uint vw = ((const device uint*)v_cache)[row_kv * 32u + lane];
                const ulong s_off = row_kv * 8u + (lane >> 2u);
                const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
                const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
                const float4 k0 = float4((float)(kw & 15u), (float)((kw >> 4u) & 15u), (float)((kw >> 8u) & 15u), (float)((kw >> 12u) & 15u)) * ks + kb;
                const float4 k1 = float4((float)((kw >> 16u) & 15u), (float)((kw >> 20u) & 15u), (float)((kw >> 24u) & 15u), (float)(kw >> 28u)) * ks + kb;
                const float4 v0 = float4((float)(vw & 15u), (float)((vw >> 4u) & 15u), (float)((vw >> 8u) & 15u), (float)((vw >> 12u) & 15u)) * vs + vb;
                const float4 v1 = float4((float)((vw >> 16u) & 15u), (float)((vw >> 20u) & 15u), (float)((vw >> 24u) & 15u), (float)(vw >> 28u)) * vs + vb;
                tg_k4[dst_v + 0u] = TgVec4(clamp(k0, -65504.0f, 65504.0f));
                tg_k4[dst_v + 1u] = TgVec4(clamp(k1, -65504.0f, 65504.0f));
                tg_v4[dst_v + 0u] = TgVec4(clamp(v0, -65504.0f, 65504.0f));
                tg_v4[dst_v + 1u] = TgVec4(clamp(v1, -65504.0f, 65504.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scores[8];
        float m_tile = m_i;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (tg_val[r] == 0u) {
                scores[r] = -1e38f;
                continue;
            }
            const uint ro = r * 64u + v_idx;
            const float acc = dot(q0, float4(tg_k4[ro])) + dot(q1, float4(tg_k4[ro + 1u]));
            const float s = simd_sum(acc);
            scores[r] = s;
            m_tile = max(m_tile, s);
        }
        if (m_tile > m_i && l_i > 0.0f) {
            const float alpha = metal::fast::exp2(m_i - m_tile);
            l_i *= alpha;
            o0 *= alpha;
            o1 *= alpha;
        }
        m_i = m_tile;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (tg_val[r] == 0u) continue;
            const uint ro = r * 64u + v_idx;
            const float p = metal::fast::exp2(scores[r] - m_i);
            l_i += p;
            o0 = fma(float4(p), float4(tg_v4[ro]), o0);
            o1 = fma(float4(p), float4(tg_v4[ro + 1u]), o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong o_off = ((((ulong)sp * 16u + h_q) * T + t) * 256u) + d0;
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device float4* op4 = (device float4*)(o_part + o_off);
    op4[0] = o0 * inv_l;
    op4[1] = o1 * inv_l;
    if (lane == 0u) {
        lse_part[((ulong)sp * 16u + h_q) * T + t] = (l_i > 0.0f) ? (m_i * 0.6931471805599453f + metal::log(l_i)) : -1e38f;
    }
}

#define DEF_SDPA_SPLITK(NAME, BITS, SPARSE, TGVEC) \
kernel void NAME( \
    const device bfloat* q [[buffer(0)]], \
    const device void* k_cache [[buffer(1)]], const device bfloat* k_scale [[buffer(2)]], const device bfloat* k_bias [[buffer(3)]], \
    const device void* v_cache [[buffer(4)]], const device bfloat* v_scale [[buffer(5)]], const device bfloat* v_bias [[buffer(6)]], \
    const device uint* group_ids [[buffer(7)]], \
    device float* o_part [[buffer(8)]], device float* lse_part [[buffer(9)]], constant uint* meta [[buffer(10)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup TGVEC tg_k4[8u * 64u]; threadgroup TGVEC tg_v4[8u * 64u]; threadgroup uint tg_val[8]; \
    impl_qsa_sdpa_splitk<BITS, SPARSE, TGVEC>(q,k_cache,k_scale,k_bias,v_cache,v_scale,v_bias,group_ids,o_part,lse_part,meta,tg_id,sg,lane,tg_k4,tg_v4,tg_val); }

DEF_SDPA_SPLITK(q4_qsa_dense_sdpa_splitk_bf16, 0u, false, bfloat4)
DEF_SDPA_SPLITK(q4_qsa_dense_sdpa_splitk_q8, 8u, false, half4)
DEF_SDPA_SPLITK(q4_qsa_dense_sdpa_splitk_q4, 4u, false, half4)
DEF_SDPA_SPLITK(q4_qsa_sparse_sdpa_splitk_bf16, 0u, true, bfloat4)
DEF_SDPA_SPLITK(q4_qsa_sparse_sdpa_splitk_q8, 8u, true, half4)
DEF_SDPA_SPLITK(q4_qsa_sparse_sdpa_splitk_q4, 4u, true, half4)

// Hardware simdgroup_matrix<bfloat, 8, 8> Split-K QSA SDPA (Dense & Sparse, BF16 / Q8 / Q4, Linear & Tree).
// Exploits the 8:1 GQA head group natively: 4 simdgroups (128 threads) tile D=256 in 64-dim slices,
// keeping Q[8,64] and O[8,64] in simdgroup_matrix registers over 16-row K/V tiles (1.5x-2.0x faster on M6!).
// Grid: (1, T * 2, n_splits), TG: (128, 1, 1).
template <uint BITS, bool SPARSE>
inline void impl_qsa_sdpa_sgm(
    const device bfloat* q,
    const device void*   k_cache,
    const device bfloat* k_scale,
    const device bfloat* k_bias,
    const device void*   v_cache,
    const device bfloat* v_scale,
    const device bfloat* v_bias,
    const device uint*   group_ids,
    device float*        o_part,
    device float*        lse_part,
    constant uint*       meta,
    uint3 tg_id,
    uint sg,
    uint lane,
    threadgroup bfloat*  tg_kv,
    threadgroup float*   tg_sp,
    threadgroup bfloat*  tg_p,
    threadgroup float*   tg_m,
    threadgroup float*   tg_l,
    threadgroup float*   tg_alpha,
    threadgroup uint*    tg_valid
) {
    const uint T = meta[0];
    const uint start_pos = meta[1];
    const uint cap = meta[2];
    const uint n_splits = meta[3];
    const uint keep = meta[4];
    const uint tree_total = meta[13];
    const bool is_tree = (tree_total != 0u);

    const uint sp = tg_id.z;
    const uint h_kv = tg_id.y & 1u;
    const uint t = tg_id.y >> 1u;
    const uint tid = sg * 32u + lane;

    const uint anc_mask_t = is_tree
        ? ((meta[5u + (t >> 1u)] >> ((t & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;
    const uint seen = is_tree ? (start_pos + tree_total) : (start_pos + t + 1u);
    const uint tail = is_tree ? ((start_pos >> 2u) << 2u) : ((seen >> 2u) << 2u);
    const uint tail_len = seen - tail;
    const uint count = SPARSE ? (keep * 4u + tail_len) : seen;
    const uint chunk = (count + n_splits - 1u) / n_splits;
    const uint j_start = sp * chunk;
    const uint j_end = min(count, j_start + chunk);

    // Stage Q[8, 256] into tg_kv, then load each SG's Q[8, 64] slice into simdgroup_matrix registers!
    for (uint i = tid; i < 8u * 64u; i += 128u) {
        const uint hq_loc = i >> 6u;
        const uint d4 = (i & 63u) * 4u;
        const ulong q_off = (((ulong)(h_kv * 8u + hq_loc) * T + t) * 256u) + d4;
        *(threadgroup bfloat4*)(tg_kv + hq_loc * 256u + d4) = *(const device bfloat4*)(q + q_off);
    }
    if (tid < 8u) {
        tg_m[tid] = -1e38f;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<bfloat, 8, 8> qm[8];
    simdgroup_matrix<float, 8, 8> om[8];
    const uint d_base = sg * 64u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        simdgroup_load(qm[k], tg_kv + d_base + k * 8u, 256u);
        om[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;
    const ulong idx_base = (ulong)t * keep;
    threadgroup float* tg_om = (threadgroup float*)tg_kv; // 8 KiB = 2048 floats = 4 SGs x 8 om[k] x 64 floats!

    for (uint j0 = j_start; j0 < j_end; j0 += 16u) {
        // Compute valid pos directly per SG (eliminates tg_valid barrier!) and load K[16, 256] into tg_kv!
        uint sg_pv[4];
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint r = sg + ri * 4u;
            const uint j = j0 + r;
            uint pos = 0u;
            bool ok = false;
            if (SPARSE) {
                const bool grouped = j < (keep * 4u);
                pos = grouped ? (group_ids[idx_base + (j >> 2u)] * 4u + (j & 3u)) : (tail + (j - keep * 4u));
                ok = (j < j_end) && (pos < (grouped ? tail : seen));
            } else {
                pos = j;
                ok = (j < j_end);
            }
            if (ok && is_tree && pos >= start_pos) {
                ok = ((anc_mask_t >> (pos - start_pos)) & 1u) != 0u;
            }
            const uint pv = ok ? (pos + 1u) : 0u;
            sg_pv[ri] = pv;
            if (lane == 0u) tg_valid[r] = pv;

            threadgroup bfloat4* dk = (threadgroup bfloat4*)(tg_kv + r * 256u + lane * 8u);
            if (pv != 0u) {
                if (BITS == 0u) {
                    const ulong row_off = ((ulong)h_kv * cap + pos) * 256u + lane * 8u;
                    const device bfloat4* kc4 = (const device bfloat4*)((const device bfloat*)k_cache + row_off);
                    dk[0] = kc4[0]; dk[1] = kc4[1];
                } else if (BITS == 8u) {
                    const ulong row_kv = (ulong)h_kv * cap + pos;
                    const uint2 kw = ((const device uint2*)k_cache)[row_kv * 32u + lane];
                    const ulong s_off = row_kv * 8u + (lane >> 2u);
                    const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
                    dk[0] = bfloat4(float4((float)(kw.x & 255u), (float)((kw.x >> 8u) & 255u), (float)((kw.x >> 16u) & 255u), (float)(kw.x >> 24u)) * ks + kb);
                    dk[1] = bfloat4(float4((float)(kw.y & 255u), (float)((kw.y >> 8u) & 255u), (float)((kw.y >> 16u) & 255u), (float)(kw.y >> 24u)) * ks + kb);
                } else if (BITS == 4u) {
                    const ulong row_kv = (ulong)h_kv * cap + pos;
                    const uint kw = ((const device uint*)k_cache)[row_kv * 32u + lane];
                    const ulong s_off = row_kv * 8u + (lane >> 2u);
                    const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
                    dk[0] = bfloat4(float4((float)(kw & 15u), (float)((kw >> 4u) & 15u), (float)((kw >> 8u) & 15u), (float)((kw >> 12u) & 15u)) * ks + kb);
                    dk[1] = bfloat4(float4((float)((kw >> 16u) & 15u), (float)((kw >> 20u) & 15u), (float)((kw >> 24u) & 15u), (float)(kw >> 28u)) * ks + kb);
                }
            } else {
                dk[0] = bfloat4(0.0bf); dk[1] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: S_part[sg] = Q[8, 64] @ K[16, 64]^T -> [8, 16] via 16 hardware 8x8x8 MMAs!
        simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            simdgroup_matrix<bfloat, 8, 8> km0, km1;
            simdgroup_load(km0, tg_kv + 0u * 256u + d_base + k * 8u, 256u, ulong2(0, 0), true);
            simdgroup_load(km1, tg_kv + 8u * 256u + d_base + k * 8u, 256u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm[k], km0, s0);
            simdgroup_multiply_accumulate(s1, qm[k], km1, s1);
        }
        simdgroup_store(s0, tg_sp + sg * 128u + 0u, 16u);
        simdgroup_store(s1, tg_sp + sg * 128u + 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Sum 4 D-partials + online softmax over [8, 16] (128 threads = 8 Q-heads x 16 cols)
        {
            const uint hq_l = tid >> 4u;
            const uint col = tid & 15u;
            float sc = -1e38f;
            if (tg_valid[col] != 0u) {
                sc = (tg_sp[0u * 128u + tid] + tg_sp[1u * 128u + tid] + tg_sp[2u * 128u + tid] + tg_sp[3u * 128u + tid]) * SCALE_LOG2;
            }
            float rmax = sc;
            rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
            const float m_old = tg_m[hq_l];
            const float m_new = max(m_old, rmax);
            const float p_val = (tg_valid[col] != 0u) ? metal::fast::exp2(sc - m_new) : 0.0f;
            float psum = p_val;
            psum += simd_shuffle_xor(psum, 1u);
            psum += simd_shuffle_xor(psum, 2u);
            psum += simd_shuffle_xor(psum, 4u);
            psum += simd_shuffle_xor(psum, 8u);
            const float alpha = (m_new > m_old && tg_l[hq_l] > 0.0f) ? metal::fast::exp2(m_old - m_new) : 1.0f;
            if (col == 0u) {
                tg_l[hq_l] = tg_l[hq_l] * alpha + psum;
                tg_m[hq_l] = m_new;
                tg_alpha[hq_l] = alpha;
            }
            tg_p[tid] = (bfloat)p_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2b: Batch-rescale ALL 8 om[k] in tg_om (2 simdgroup_barriers instead of 16!) BEFORE loading V into tg_kv!
        bool need_rescale = false;
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {
            if (tg_alpha[h] != 1.0f) need_rescale = true;
        }
        if (need_rescale) {
            const uint r0 = lane >> 2u;
            const uint c0 = lane & 3u;
            const float a0 = tg_alpha[r0];
            threadgroup float* sg_om = tg_om + sg * 512u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) simdgroup_store(om[k], sg_om + k * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                sg_om[k * 64u + r0 * 8u + c0] *= a0;
                sg_om[k * 64u + r0 * 8u + c0 + 4u] *= a0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) simdgroup_load(om[k], sg_om + k * 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 3a: Load V[16, 256] directly into reused tg_kv (halves TG SRAM to 10 KiB -> 2x occupancy!)
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint r = sg + ri * 4u;
            const uint pv = sg_pv[ri];
            threadgroup bfloat4* dv = (threadgroup bfloat4*)(tg_kv + r * 256u + lane * 8u);
            if (pv != 0u) {
                const uint pos = pv - 1u;
                if (BITS == 0u) {
                    const ulong row_off = ((ulong)h_kv * cap + pos) * 256u + lane * 8u;
                    const device bfloat4* vc4 = (const device bfloat4*)((const device bfloat*)v_cache + row_off);
                    dv[0] = vc4[0]; dv[1] = vc4[1];
                } else if (BITS == 8u) {
                    const ulong row_kv = (ulong)h_kv * cap + pos;
                    const uint2 vw = ((const device uint2*)v_cache)[row_kv * 32u + lane];
                    const ulong s_off = row_kv * 8u + (lane >> 2u);
                    const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
                    dv[0] = bfloat4(float4((float)(vw.x & 255u), (float)((vw.x >> 8u) & 255u), (float)((vw.x >> 16u) & 255u), (float)(vw.x >> 24u)) * vs + vb);
                    dv[1] = bfloat4(float4((float)(vw.y & 255u), (float)((vw.y >> 8u) & 255u), (float)((vw.y >> 16u) & 255u), (float)(vw.y >> 24u)) * vs + vb);
                } else if (BITS == 4u) {
                    const ulong row_kv = (ulong)h_kv * cap + pos;
                    const uint vw = ((const device uint*)v_cache)[row_kv * 32u + lane];
                    const ulong s_off = row_kv * 8u + (lane >> 2u);
                    const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
                    dv[0] = bfloat4(float4((float)(vw & 15u), (float)((vw >> 4u) & 15u), (float)((vw >> 8u) & 15u), (float)((vw >> 12u) & 15u)) * vs + vb);
                    dv[1] = bfloat4(float4((float)((vw >> 16u) & 15u), (float)((vw >> 20u) & 15u), (float)((vw >> 24u) & 15u), (float)(vw >> 28u)) * vs + vb);
                }
            } else {
                dv[0] = bfloat4(0.0bf); dv[1] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3b: O[8, 64] += P[8, 16] @ V[16, 64] (16 hardware MMAs!)
        simdgroup_matrix<bfloat, 8, 8> pm0, pm1;
        simdgroup_load(pm0, tg_p + 0u, 16u);
        simdgroup_load(pm1, tg_p + 8u, 16u);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            simdgroup_matrix<bfloat, 8, 8> vm0, vm1;
            simdgroup_load(vm0, tg_kv + 0u * 256u + d_base + k * 8u, 256u);
            simdgroup_load(vm1, tg_kv + 8u * 256u + d_base + k * 8u, 256u);
            simdgroup_multiply_accumulate(om[k], pm0, vm0, om[k]);
            simdgroup_multiply_accumulate(om[k], pm1, vm1, om[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint r0 = lane >> 2u;
    const uint c0 = lane & 3u;
    const float inv_l = (tg_l[r0] > 0.0f) ? (1.0f / tg_l[r0]) : 0.0f;
    threadgroup float* sg_om = tg_om + sg * 512u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) simdgroup_store(om[k], sg_om + k * 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const ulong base_o = ((((ulong)sp * 16u + h_kv * 8u + r0) * T + t) * 256u) + d_base + k * 8u;
        o_part[base_o + c0] = sg_om[k * 64u + r0 * 8u + c0] * inv_l;
        o_part[base_o + c0 + 4u] = sg_om[k * 64u + r0 * 8u + c0 + 4u] * inv_l;
    }
    if (tid < 8u) {
        lse_part[((ulong)sp * 16u + h_kv * 8u + tid) * T + t] = (tg_l[tid] > 0.0f) ? (tg_m[tid] * 0.6931471805599453f + metal::log(tg_l[tid])) : -1e38f;
    }
}

#define DEF_SDPA_SGM(NAME, BITS, SPARSE) \
kernel void NAME( \
    const device bfloat* q [[buffer(0)]], \
    const device void* k_cache [[buffer(1)]], const device bfloat* k_scale [[buffer(2)]], const device bfloat* k_bias [[buffer(3)]], \
    const device void* v_cache [[buffer(4)]], const device bfloat* v_scale [[buffer(5)]], const device bfloat* v_bias [[buffer(6)]], \
    const device uint* group_ids [[buffer(7)]], \
    device float* o_part [[buffer(8)]], device float* lse_part [[buffer(9)]], constant uint* meta [[buffer(10)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup bfloat tg_kv[16u * 256u]; \
    threadgroup float tg_sp[4u * 128u]; \
    threadgroup bfloat tg_p[128u]; \
    threadgroup float tg_m[8]; \
    threadgroup float tg_l[8]; \
    threadgroup float tg_alpha[8]; \
    threadgroup uint tg_valid[16]; \
    impl_qsa_sdpa_sgm<BITS, SPARSE>(q,k_cache,k_scale,k_bias,v_cache,v_scale,v_bias,group_ids,o_part,lse_part,meta,tg_id,sg,lane,tg_kv,tg_sp,tg_p,tg_m,tg_l,tg_alpha,tg_valid); \
}

DEF_SDPA_SGM(q4_qsa_dense_sdpa_sgm_bf16, 0u, false)
DEF_SDPA_SGM(q4_qsa_dense_sdpa_sgm_q8, 8u, false)
DEF_SDPA_SGM(q4_qsa_dense_sdpa_sgm_q4, 4u, false)
DEF_SDPA_SGM(q4_qsa_sparse_sdpa_sgm_bf16, 0u, true)
DEF_SDPA_SGM(q4_qsa_sparse_sdpa_sgm_q8, 8u, true)
DEF_SDPA_SGM(q4_qsa_sparse_sdpa_sgm_q4, 4u, true)

// Multi-token Shared-KV Dense QSA Split-K SDPA (TB = 2, 3, 4 tokens/TG):
// Reads K/V ONCE per TB tokens into 8 KiB half4 TG SRAM -> eliminates 3x-4x KV DRAM re-reads at 4K/8K!
// Grid: (1, n_tb_groups * 2, n_splits), TG: (256, 1, 1).
template <uint BITS, uint TB>
inline void impl_qsa_dense_sdpa_multi(
    const device bfloat* q,
    const device void*   k_cache,
    const device bfloat* k_scale,
    const device bfloat* k_bias,
    const device void*   v_cache,
    const device bfloat* v_scale,
    const device bfloat* v_bias,
    const device uint*   group_ids, // unused (keeps buffer bindings identical to impl_qsa_sdpa_splitk)
    device float*        o_part,    // [n_splits, 16, T, 256]
    device float*        lse_part,  // [n_splits, 16, T]
    constant uint*       meta,      // [T, start_pos, cap, n_splits, keep, tree_anc[0..7], tree_total]
    uint3 tg_id,
    uint sg,
    uint lane,
    threadgroup half4*   tg_k4,
    threadgroup half4*   tg_v4
) {
    (void)group_ids;
    const uint T = meta[0];
    const uint start_pos = meta[1];
    const uint cap = meta[2];
    const uint n_splits = meta[3];
    const uint tree_total = meta[13];
    const bool is_tree = (tree_total != 0u);

    const uint sp = tg_id.z;
    const uint h_kv = tg_id.y & 1u;
    const uint g_t = tg_id.y >> 1u;
    const uint t_base = g_t * TB;
    if (t_base >= T) return;

    const uint h_q = h_kv * 8u + sg;
    const uint d0 = lane * 8u;
    const uint v_idx = lane * 2u;

    const uint seen_max = is_tree ? (start_pos + tree_total) : (start_pos + min(t_base + TB, T));
    const uint chunk = (seen_max + n_splits - 1u) / n_splits;
    const uint j_start = sp * chunk;
    const uint j_end = min(seen_max, j_start + chunk);

    constexpr float SCALE_LOG2 = 0.0625f * 1.4426950408889634f;
    half4 q0[TB], q1[TB];
    uint anc_m[TB];
    uint t_id[TB];
    float4 o0[TB], o1[TB];
    float m_i[TB], l_i[TB];
    #pragma unroll
    for (uint b = 0u; b < TB; ++b) {
        const uint tb = min(t_base + b, T - 1u);
        t_id[b] = tb;
        anc_m[b] = is_tree
            ? ((meta[5u + (tb >> 1u)] >> ((tb & 1u) * 16u)) & 0xFFFFu)
            : 0xFFFFu;
        const ulong q_off = (((ulong)h_q * T + tb) * 256u) + d0;
        const device bfloat4* qp4 = (const device bfloat4*)(q + q_off);
        q0[b] = half4(clamp(float4(qp4[0]), -65504.0f, 65504.0f));
        q1[b] = half4(clamp(float4(qp4[1]), -65504.0f, 65504.0f));
        o0[b] = float4(0.0f);
        o1[b] = float4(0.0f);
        m_i[b] = -1e38f;
        l_i[b] = 0.0f;
    }

    for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
        const uint pos = j0 + sg;
        if (pos < j_end) {
            const uint dst_v = sg * 64u + v_idx;
            if (BITS == 0u) {
                const device bfloat4* kc4 = (const device bfloat4*)((const device bfloat*)k_cache + ((ulong)h_kv * cap + pos) * 256u + d0);
                const device bfloat4* vc4 = (const device bfloat4*)((const device bfloat*)v_cache + ((ulong)h_kv * cap + pos) * 256u + d0);
                tg_k4[dst_v + 0u] = half4(clamp(float4(kc4[0]), -65504.0f, 65504.0f));
                tg_k4[dst_v + 1u] = half4(clamp(float4(kc4[1]), -65504.0f, 65504.0f));
                tg_v4[dst_v + 0u] = half4(clamp(float4(vc4[0]), -65504.0f, 65504.0f));
                tg_v4[dst_v + 1u] = half4(clamp(float4(vc4[1]), -65504.0f, 65504.0f));
            } else if (BITS == 8u) {
                const ulong row_kv = (ulong)h_kv * cap + pos;
                const uint2 kw = ((const device uint2*)k_cache)[row_kv * 32u + lane];
                const uint2 vw = ((const device uint2*)v_cache)[row_kv * 32u + lane];
                const ulong s_off = row_kv * 8u + (lane >> 2u);
                const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
                const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
                const float4 k0 = float4((float)(kw.x & 255u), (float)((kw.x >> 8u) & 255u), (float)((kw.x >> 16u) & 255u), (float)(kw.x >> 24u)) * ks + kb;
                const float4 k1 = float4((float)(kw.y & 255u), (float)((kw.y >> 8u) & 255u), (float)((kw.y >> 16u) & 255u), (float)(kw.y >> 24u)) * ks + kb;
                const float4 v0 = float4((float)(vw.x & 255u), (float)((vw.x >> 8u) & 255u), (float)((vw.x >> 16u) & 255u), (float)(vw.x >> 24u)) * vs + vb;
                const float4 v1 = float4((float)(vw.y & 255u), (float)((vw.y >> 8u) & 255u), (float)((vw.y >> 16u) & 255u), (float)(vw.y >> 24u)) * vs + vb;
                tg_k4[dst_v + 0u] = half4(clamp(k0, -65504.0f, 65504.0f));
                tg_k4[dst_v + 1u] = half4(clamp(k1, -65504.0f, 65504.0f));
                tg_v4[dst_v + 0u] = half4(clamp(v0, -65504.0f, 65504.0f));
                tg_v4[dst_v + 1u] = half4(clamp(v1, -65504.0f, 65504.0f));
            } else if (BITS == 4u) {
                const ulong row_kv = (ulong)h_kv * cap + pos;
                const uint kw = ((const device uint*)k_cache)[row_kv * 32u + lane];
                const uint vw = ((const device uint*)v_cache)[row_kv * 32u + lane];
                const ulong s_off = row_kv * 8u + (lane >> 2u);
                const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
                const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
                const float4 k0 = float4((float)(kw & 15u), (float)((kw >> 4u) & 15u), (float)((kw >> 8u) & 15u), (float)((kw >> 12u) & 15u)) * ks + kb;
                const float4 k1 = float4((float)((kw >> 16u) & 15u), (float)((kw >> 20u) & 15u), (float)((kw >> 24u) & 15u), (float)(kw >> 28u)) * ks + kb;
                const float4 v0 = float4((float)(vw & 15u), (float)((vw >> 4u) & 15u), (float)((vw >> 8u) & 15u), (float)((vw >> 12u) & 15u)) * vs + vb;
                const float4 v1 = float4((float)((vw >> 16u) & 15u), (float)((vw >> 20u) & 15u), (float)((vw >> 24u) & 15u), (float)(vw >> 28u)) * vs + vb;
                tg_k4[dst_v + 0u] = half4(clamp(k0, -65504.0f, 65504.0f));
                tg_k4[dst_v + 1u] = half4(clamp(k1, -65504.0f, 65504.0f));
                tg_v4[dst_v + 0u] = half4(clamp(v0, -65504.0f, 65504.0f));
                tg_v4[dst_v + 1u] = half4(clamp(v1, -65504.0f, 65504.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_prefix = (j0 + 8u <= j_end) && (j0 + 8u <= start_pos);
        if (full_prefix) {
            #pragma unroll
            for (uint b = 0u; b < TB; ++b) {
                const float4 qb0 = float4(q0[b]);
                const float4 qb1 = float4(q1[b]);
                float scores[8];
                float m_tile = m_i[b];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    const uint ro = r * 64u + v_idx;
                    const float acc = dot(qb0, float4(tg_k4[ro])) + dot(qb1, float4(tg_k4[ro + 1u]));
                    const float s = simd_sum(acc) * SCALE_LOG2;
                    scores[r] = s;
                    m_tile = max(m_tile, s);
                }
                if (m_tile > m_i[b] && l_i[b] > 0.0f) {
                    const float alpha = metal::fast::exp2(m_i[b] - m_tile);
                    l_i[b] *= alpha;
                    o0[b] *= alpha;
                    o1[b] *= alpha;
                }
                m_i[b] = m_tile;
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    const uint ro = r * 64u + v_idx;
                    const float p = metal::fast::exp2(scores[r] - m_i[b]);
                    l_i[b] += p;
                    o0[b] = fma(float4(p), float4(tg_v4[ro]), o0[b]);
                    o1[b] = fma(float4(p), float4(tg_v4[ro + 1u]), o1[b]);
                }
            }
        } else {
            #pragma unroll
            for (uint b = 0u; b < TB; ++b) {
                const float4 qb0 = float4(q0[b]);
                const float4 qb1 = float4(q1[b]);
                const uint tb = t_id[b];
                const uint am = anc_m[b];
                float scores[8];
                uint valid_mask = 0u;
                float m_tile = m_i[b];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    const uint p_idx = j0 + r;
                    bool ok_r = (p_idx < j_end);
                    if (ok_r && p_idx >= start_pos) {
                        ok_r = is_tree ? (((am >> (p_idx - start_pos)) & 1u) != 0u) : (p_idx <= start_pos + tb);
                    }
                    if (!ok_r) {
                        scores[r] = -1e38f;
                        continue;
                    }
                    valid_mask |= (1u << r);
                    const uint ro = r * 64u + v_idx;
                    const float acc = dot(qb0, float4(tg_k4[ro])) + dot(qb1, float4(tg_k4[ro + 1u]));
                    const float s = simd_sum(acc) * SCALE_LOG2;
                    scores[r] = s;
                    m_tile = max(m_tile, s);
                }
                if (valid_mask != 0u) {
                    if (m_tile > m_i[b] && l_i[b] > 0.0f) {
                        const float alpha = metal::fast::exp2(m_i[b] - m_tile);
                        l_i[b] *= alpha;
                        o0[b] *= alpha;
                        o1[b] *= alpha;
                    }
                    m_i[b] = m_tile;
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) {
                        if ((valid_mask & (1u << r)) == 0u) continue;
                        const uint ro = r * 64u + v_idx;
                        const float p = metal::fast::exp2(scores[r] - m_i[b]);
                        l_i[b] += p;
                        o0[b] = fma(float4(p), float4(tg_v4[ro]), o0[b]);
                        o1[b] = fma(float4(p), float4(tg_v4[ro + 1u]), o1[b]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint b = 0u; b < TB; ++b) {
        if (t_base + b >= T) break;
        const uint tb = t_base + b;
        const ulong o_off = ((((ulong)sp * 16u + h_q) * T + tb) * 256u) + d0;
        const float inv_l = (l_i[b] > 0.0f) ? (1.0f / l_i[b]) : 0.0f;
        device float4* op4 = (device float4*)(o_part + o_off);
        op4[0] = o0[b] * inv_l;
        op4[1] = o1[b] * inv_l;
        if (lane == 0u) {
            lse_part[((ulong)sp * 16u + h_q) * T + tb] = (l_i[b] > 0.0f) ? (m_i[b] * 0.6931471805599453f + metal::log(l_i[b])) : -1e38f;
        }
    }
}

#define DEF_DENSE_SDPA_MULTI(NAME, BITS, TB) \
kernel void NAME( \
    const device bfloat* q [[buffer(0)]], \
    const device void* k_cache [[buffer(1)]], const device bfloat* k_scale [[buffer(2)]], const device bfloat* k_bias [[buffer(3)]], \
    const device void* v_cache [[buffer(4)]], const device bfloat* v_scale [[buffer(5)]], const device bfloat* v_bias [[buffer(6)]], \
    const device uint* group_ids [[buffer(7)]], \
    device float* o_part [[buffer(8)]], device float* lse_part [[buffer(9)]], constant uint* meta [[buffer(10)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup half4 tg_k4[8u * 64u]; threadgroup half4 tg_v4[8u * 64u]; \
    impl_qsa_dense_sdpa_multi<BITS, TB>(q,k_cache,k_scale,k_bias,v_cache,v_scale,v_bias,group_ids,o_part,lse_part,meta,tg_id,sg,lane,tg_k4,tg_v4); }

DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m2_bf16, 0u, 2u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m3_bf16, 0u, 3u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m4_bf16, 0u, 4u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m2_q8,   8u, 2u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m3_q8,   8u, 3u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m4_q8,   8u, 4u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m2_q4,   4u, 2u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m3_q4,   4u, 3u)
DEF_DENSE_SDPA_MULTI(q4_qsa_dense_sdpa_m4_q4,   4u, 4u)

// MLX evaluates BF16 gates in BF16, including the intermediate sigmoid.
inline bfloat q4_sigmoid_bf16(bfloat x) {
    const bfloat p = 1.0bf / (1.0bf + bfloat(metal::precise::exp(abs(float(x)))));
    return x < 0.0bf ? p : 1.0bf - p;
}

inline bfloat q4_silu_bf16(bfloat x) {
    return x * q4_sigmoid_bf16(x);
}

// Fused Split-K LSE merge + transpose [16, T, 256] -> [T, 4096] + `* sigmoid(gate)`.
// Grid: (T * 16, 1, 1), TG: (256, 1, 1).
kernel void q4_qsa_split_merge_gate_bf16(
    const device float*  o_part   [[buffer(0)]], // [n_sp, 16, T, 256]
    const device float*  lse_part [[buffer(1)]], // [n_sp, 16, T]
    const device bfloat* gate     [[buffer(2)]], // [T, 4096]
    device bfloat*       out      [[buffer(3)]], // [T, 4096]
    constant Q4Dims&     cfg      [[buffer(4)]], // a=T, b=n_splits(<=16)
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint t = blk >> 4u;
    const uint h = blk & 15u;
    const uint T = cfg.a;
    if (t >= T) return;
    const uint n_sp = cfg.b;

    float lse[16];
    float mx = -1e38f;
    for (uint s = 0u; s < n_sp; ++s) {
        lse[s] = lse_part[((ulong)s * 16u + h) * T + t];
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
        acc = fma(o_part[(((ulong)s * 16u + h) * T + t) * 256u + tid], w[s] * inv_w, acc);
    }
    const ulong dst = ((ulong)t * 16u + h) * 256u + tid;
    out[dst] = bfloat(acc) * q4_sigmoid_bf16(gate[dst]);
}

// ----------------------------------------------------------------------------
// 8. MoE Router (FP32 / BF16), Top-8 Softmax, Shared SwiGLU, Fused MoE Reduce
// ----------------------------------------------------------------------------
template <uint TT, bool W_BF16>
inline void impl_q4_router_256(
    const device bfloat* x,
    const device void*   w,
    device float*        logits,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint e = tg_id * 4u + sg; // SG=4 -> 64 TGs cover 256 experts
    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;
    #pragma unroll 4
    for (uint it = 0u; it < 16u; ++it) {
        const uint c4 = it * 32u + lane;
        const uint col = c4 * 4u;
        float4 wv;
        if (W_BF16) {
            const device bfloat* wp = (const device bfloat*)w + (ulong)e * 2048u + col;
            wv = float4(*(const device bfloat4*)wp);
        } else {
            const device float4* wp = (const device float4*)((const device float*)w + (ulong)e * 2048u);
            wv = wp[c4];
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * 2048u + col));
            acc[t] += dot(wv, xv);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) logits[(ulong)t * 256u + e] = s;
    }
}

#define DEF_ROUTER_KERNELS(TT) \
kernel void q4_router_f32_t##TT(const device bfloat* x [[buffer(0)]], const device void* w [[buffer(1)]], device float* lg [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { impl_q4_router_256<TT, false>(x, w, lg, tg, sg, lane); } \
kernel void q4_router_bf16_t##TT(const device bfloat* x [[buffer(0)]], const device void* w [[buffer(1)]], device float* lg [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { impl_q4_router_256<TT, true>(x, w, lg, tg, sg, lane); }

DEF_ROUTER_KERNELS(1)
DEF_ROUTER_KERNELS(2)
DEF_ROUTER_KERNELS(3)
DEF_ROUTER_KERNELS(4)
DEF_ROUTER_KERNELS(5)
DEF_ROUTER_KERNELS(6)
DEF_ROUTER_KERNELS(7)
DEF_ROUTER_KERNELS(8)

// Exact `router_top8_256_kernel` writing uint32 eids[T*8] + float32 top_w[T*8].
kernel void q4_router_top8_256_u32(
    const device float* logits [[buffer(0)]],
    device uint*        eids   [[buffer(1)]],
    device float*       top_w  [[buffer(2)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const float lg = logits[(ulong)t * 256u + tid];
    threadgroup float tg_max[8], tg_sum[8], tg_v[2][8];
    threadgroup uint tg_i[2][8];

    const float sm = simd_max(lg);
    if (lane == 0u) tg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx_lg = tg_max[0];
    #pragma unroll
    for (uint i = 1u; i < 8u; ++i) mx_lg = max(mx_lg, tg_max[i]);

    const float ex = metal::precise::exp(lg - mx_lg);
    const float ss = simd_sum(ex);
    if (lane == 0u) tg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_ex = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) sum_ex += tg_sum[i];
    const float p = ex / sum_ex;

    bool taken = false;
    uint win_e[8];
    float win_p[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint buf = r & 1u;
        const float v = taken ? -INFINITY : p;
        const float vm = simd_max(v);
        const uint cand = (v == vm) ? tid : 999u;
        const uint best_sg = simd_min(cand);
        if (lane == 0u) { tg_v[buf][sg] = vm; tg_i[buf][sg] = best_sg; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = tg_v[buf][0];
        uint best_e = tg_i[buf][0];
        #pragma unroll
        for (uint i = 1u; i < 8u; ++i) {
            const float vi = tg_v[buf][i];
            const uint ei = tg_i[buf][i];
            if (vi > gm || (vi == gm && ei < best_e)) { gm = vi; best_e = ei; }
        }
        if (tid == best_e) taken = true;
        win_e[r] = best_e;
        win_p[r] = gm;
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) wsum += win_p[r];
        const float inv = 1.0f / wsum;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            eids[(ulong)t * 8u + r] = win_e[r];
            top_w[(ulong)t * 8u + r] = win_p[r] * inv;
        }
    }
}

// Fused shared expert SwiGLU on `[T, 1024]` -> `[T, 512]`. Grid: (T * 2, 1, 1), TG: (256, 1, 1).
kernel void q4_shared_swiglu_bf16(
    const device bfloat* sh_gu [[buffer(0)]], // [T, 1024]
    device bfloat*       out   [[buffer(1)]], // [T, 512]
    constant Q4Dims&     cfg   [[buffer(2)]], // a=T
    uint gid [[thread_position_in_grid]]
) {
    const uint t = gid >> 9u;
    if (t >= cfg.a) return;
    const uint j = gid & 511u;
    const bfloat g = sh_gu[(ulong)t * 1024u + j];
    const bfloat u = sh_gu[(ulong)t * 1024u + 512u + j];
    out[(ulong)t * 512u + j] = q4_silu_bf16(g) * u;
}

// Fused MoE weighted-sum reduce + gated shared expert add:
//   m_out[t, h] = bf16(sum_{k=0..7}(dn_out[t*8+k, h] * top_w[t, k])) + bf16(sh_dn[t, h] * sigmoid(sh_gate[t]))
// Grid: (T * 8, 1, 1), TG: (256, 1, 1).
kernel void q4_moe_reduce_bf16(
    const device float*  dn_out  [[buffer(0)]], // [T * 8, 2048]
    const device float*  top_w   [[buffer(1)]], // [T, 8]
    const device bfloat* sh_dn   [[buffer(2)]], // [T, 2048]
    const device bfloat* sh_gate [[buffer(3)]], // [T, 1]
    device bfloat*       m_out   [[buffer(4)]], // [T, 2048]
    constant Q4Dims&     cfg     [[buffer(5)]], // a=T
    uint gid [[thread_position_in_grid]]
) {
    const uint t = gid >> 11u;
    if (t >= cfg.a) return;
    const uint j = gid & 2047u;
    float acc = 0.0f;
    const ulong base_slot = (ulong)t * 8u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        acc = fma(dn_out[(base_slot + k) * 2048u + j], top_w[base_slot + k], acc);
    }
    const bfloat sh = sh_dn[(ulong)t * 2048u + j] * q4_sigmoid_bf16(sh_gate[t]);
    m_out[(ulong)t * 2048u + j] = (bfloat)((float)(bfloat)acc + (float)sh);
}

// FUSED MoE Reduce + Gated Shared Add + Post-MLP HC Residual Combine + Optional Next Group-2048 RMSNorm!
// Eliminates 40 kernel launches + 40 full-GPU barriers + m_out DRAM round-trip per forward!
// Bit-exact match to `q4_moe_reduce_bf16` -> `q4_hc_combine_norm_2048`.
// Grid: (T * 4, 1, 1), TG: (256, 1, 1).
kernel void q4_moe_reduce_hc_combine_norm_bf16(
    const device float*  dn_out     [[buffer(0)]], // [T * 8, 2048]
    const device float*  top_w      [[buffer(1)]], // [T, 8]
    const device bfloat* sh_dn      [[buffer(2)]], // [T, 2048]
    const device bfloat* sh_gate    [[buffer(3)]], // [T, 1]
    const device bfloat* hyper_in   [[buffer(4)]], // [T, 8192]
    const device bfloat* inj        [[buffer(5)]], // [T, 4]
    const device bfloat* norm_w     [[buffer(6)]], // [8192]
    device bfloat*       h_out      [[buffer(7)]], // [T, 8192]
    device bfloat*       h_norm_out [[buffer(8)]], // [T, 8192]
    constant Q4Dims&     cfg        [[buffer(9)]], // a=T, b=has_next_norm, c=round_injection
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    if (t >= cfg.a) return;
    const uint c = blk & 3u;
    const float inj_v = (float)inj[t * 4u + c];
    const ulong h_off = (ulong)blk * 2048u;
    const ulong d_off = (ulong)t * 2048u;
    const ulong base_slot = (ulong)t * 8u;

    const float sig = float(q4_sigmoid_bf16(sh_gate[t]));
    float tw[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) tw[e] = top_w[base_slot + e];

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        float acc = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < 8u; ++e) {
            acc = fma(dn_out[(base_slot + e) * 2048u + idx], tw[e], acc);
        }
        const bfloat sh = (bfloat)((float)sh_dn[d_off + idx] * sig);
        const bfloat delta = (bfloat)((float)(bfloat)acc + (float)sh);
        const float prod = float(delta) * inj_v;
        const bfloat vb = bfloat(float(hyper_in[h_off + idx]) + (cfg.c ? float(bfloat(prod)) : prod));
        h_out[h_off + idx] = vb;
        const float vf = (float)vb;
        vals[k] = vf;
        ss = fma(vf, vf, ss);
    }
    if (cfg.b != 0u) {
        threadgroup float red[8];
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) tot += red[i];
        const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
        const ulong w_off = (ulong)c * 2048u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint idx = tid + k * 256u;
            h_norm_out[h_off + idx] = (bfloat)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
        }
    }
}

// Single-read T >= 4 variant: computes MoE+shared delta ONCE per token (4x fewer dn_out reads,
// coalesced float4 loads, 4 registers for delta_reg[8], 0 extra TG SRAM!) then updates all 4 HC streams.
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void q4_moe_reduce_hc_combine_norm_shared_bf16(
    const device float*  dn_out     [[buffer(0)]], // [T * 8, 2048]
    const device float*  top_w      [[buffer(1)]], // [T, 8]
    const device bfloat* sh_dn      [[buffer(2)]], // [T, 2048]
    const device bfloat* sh_gate    [[buffer(3)]], // [T, 1]
    const device bfloat* hyper_in   [[buffer(4)]], // [T, 8192]
    const device bfloat* inj        [[buffer(5)]], // [T, 4]
    const device bfloat* norm_w     [[buffer(6)]], // [8192]
    device bfloat*       h_out      [[buffer(7)]], // [T, 8192]
    device bfloat*       h_norm_out [[buffer(8)]], // [T, 8192]
    constant Q4Dims&     cfg        [[buffer(9)]], // a=T, b=has_next_norm, c=round_injection
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= cfg.a) return;
    const ulong d_off = (ulong)t * 2048u;
    const ulong base_slot = (ulong)t * 8u;
    const float sig = float(q4_sigmoid_bf16(sh_gate[t]));
    float tw[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) tw[e] = top_w[base_slot + e];

    // Vectorized coalesced float4 reads: 2x float4 = 8 elements per thread (tid*4 and 1024 + tid*4)
    const uint idx0 = tid * 4u;
    const uint idx1 = 1024u + tid * 4u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const ulong row_base = (base_slot + e) * 2048u;
        acc0 = fma(*(const device float4*)(dn_out + row_base + idx0), tw[e], acc0);
        acc1 = fma(*(const device float4*)(dn_out + row_base + idx1), tw[e], acc1);
    }
    const bfloat4 sh0 = *(const device bfloat4*)(sh_dn + d_off + idx0);
    const bfloat4 sh1 = *(const device bfloat4*)(sh_dn + d_off + idx1);
    const bfloat4 d0 = bfloat4(
        (bfloat)((float)(bfloat)acc0.x + (float)(bfloat)((float)sh0.x * sig)),
        (bfloat)((float)(bfloat)acc0.y + (float)(bfloat)((float)sh0.y * sig)),
        (bfloat)((float)(bfloat)acc0.z + (float)(bfloat)((float)sh0.z * sig)),
        (bfloat)((float)(bfloat)acc0.w + (float)(bfloat)((float)sh0.w * sig))
    );
    const bfloat4 d1 = bfloat4(
        (bfloat)((float)(bfloat)acc1.x + (float)(bfloat)((float)sh1.x * sig)),
        (bfloat)((float)(bfloat)acc1.y + (float)(bfloat)((float)sh1.y * sig)),
        (bfloat)((float)(bfloat)acc1.z + (float)(bfloat)((float)sh1.z * sig)),
        (bfloat)((float)(bfloat)acc1.w + (float)(bfloat)((float)sh1.w * sig))
    );
    const float4 df0 = float4(d0);
    const float4 df1 = float4(d1);

    threadgroup float red[8];
    const ulong t_h_base = (ulong)t * 8192u;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float inj_v = (float)inj[t * 4u + c];
        const ulong h_off = t_h_base + (ulong)c * 2048u;
        const float4 hi0 = float4(*(const device bfloat4*)(hyper_in + h_off + idx0));
        const float4 hi1 = float4(*(const device bfloat4*)(hyper_in + h_off + idx1));
        const float4 p0 = df0 * inj_v, p1 = df1 * inj_v;
        const bfloat4 vb0 = bfloat4(hi0 + (cfg.c ? float4(bfloat4(p0)) : p0));
        const bfloat4 vb1 = bfloat4(hi1 + (cfg.c ? float4(bfloat4(p1)) : p1));
        *(device bfloat4*)(h_out + h_off + idx0) = vb0;
        *(device bfloat4*)(h_out + h_off + idx1) = vb1;
        if (cfg.b != 0u) {
            const float4 vf0 = float4(vb0);
            const float4 vf1 = float4(vb1);
            float ss = dot(vf0, vf0) + dot(vf1, vf1);
            ss = simd_sum(ss);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
            const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
            const ulong w_off = (ulong)c * 2048u;
            const float4 nw0 = float4(*(const device bfloat4*)(norm_w + w_off + idx0)) + 1.0f;
            const float4 nw1 = float4(*(const device bfloat4*)(norm_w + w_off + idx1)) + 1.0f;
            *(device bfloat4*)(h_norm_out + h_off + idx0) = bfloat4(vf0 * inv * nw0);
            *(device bfloat4*)(h_norm_out + h_off + idx1) = bfloat4(vf1 * inv * nw1);
            if (c < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// 9. LM Head Scatter / Inverse Permutation: [y_fp16(M0) | y_stage(M1)] -> logits[T, V]
// ----------------------------------------------------------------------------
// Grid: (ceil(V / 256), T, 1), TG: (256, 1, 1).
kernel void q4_lm_scatter_inv_perm_f32(
    const device float* y0       [[buffer(0)]], // [T, M0]
    const device float* y1       [[buffer(1)]], // [T, M1]
    const device int*   inv_perm [[buffer(2)]], // [V]
    device float*       logits   [[buffer(3)]], // [T, V]
    constant Q4Dims&    cfg      [[buffer(4)]], // a=T, b=V, c=M0, d=M1
    uint2 gid [[thread_position_in_grid]]
) {
    const uint v = gid.x;
    const uint t = gid.y;
    if (v >= cfg.b || t >= cfg.a) return;
    const uint src = (uint)inv_perm[v];
    const float val = (src < cfg.c)
        ? y0[(ulong)t * cfg.c + src]
        : y1[(ulong)t * cfg.d + (src - cfg.c)];
    logits[(ulong)t * cfg.b + v] = val;
}

// Standalone HC injection activation when block_inject is separate from dn: inj = 2 * sigmoid(raw * 0.25).
kernel void q4_hc_inj_only_bf16(
    const device bfloat* raw [[buffer(0)]],
    device bfloat*       inj [[buffer(1)]],
    constant Q4Dims&     cfg [[buffer(2)]], // a=T*4
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.a) return;
    const float v = (float)raw[gid] * 0.25f;
    inj[gid] = (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
}

// Contiguous or strided BF16 copy inside the compute encoder (zero encoder switch).
// Copies src[t, j] (width W) -> dst[t * dst_stride + dst_col_off + j].
kernel void q4_copy_strided_bf16(
    const device bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant Q4Dims&     cfg [[buffer(2)]], // a=T, b=W, c=dst_stride, d=dst_col_off
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x;
    const uint t = gid.y;
    if (j >= cfg.b || t >= cfg.a) return;
    dst[(ulong)t * cfg.c + cfg.d + j] = src[(ulong)t * cfg.b + j];
}

// ----------------------------------------------------------------------------
// 10. Fused Hyper-Connection Silu + Up(Q8_G64, K=256) + Mix (Eliminates 160 launches & 160 GPU barriers!)
// ----------------------------------------------------------------------------
// Computes in ONE kernel:
//   mix_w[t, 0..255] = silu(dn_all[t, 0..255] * 0.25)   (in TG SRAM!)
//   inj[t, 0..3]     = 2 * sigmoid(dn_all[t, 256..259] * 0.25)   (when use_combine != 0)
//   mixed[t, j]      = 0.25 * sum_{c=0..3} sigmoid(up_q8[c*2048 + j] . mix_w[t]) * h_norm[t, c*2048 + j]
// Grid: (256, 1, 1), TG: (128, 1, 1) -> 4 simdgroups x 2 output channels j = 8 channels/TG -> 2048 channels!
template <uint TT>
inline void impl_hc_up_mix_q8(
    const device bfloat* dn_all,   // [T, dn_stride] (260 or 256)
    const device uint*   up_wq,    // [8192, 64] uint32 (K=256 -> 64 words/row)
    const device bfloat* up_sc,    // [8192, 4] bf16
    const device bfloat* up_bi,    // [8192, 4] bf16
    const device bfloat* h_norm,   // [T, 8192] bf16
    device bfloat*       mixed,    // [T, 2048] bf16
    device bfloat*       inj,      // [T, 4] bf16
    constant Q4Dims&     cfg,      // a=dn_stride, b=use_combine
    uint tg_id, uint tid, uint sg, uint lane,
    threadgroup float* tg_mix,     // [TT * 256]
    threadgroup float* tg_xsum     // [TT * 32]
) {
    const uint dn_stride = cfg.a;
    // Load & activate mix_w[TT, 256] once into TG SRAM for TT <= 2 (TT >= 3 loads directly into compact half4 SRAM below).
    if (TT <= 2u) {
        for (uint idx = tid; idx < TT * 256u; idx += 128u) {
            const uint t = idx >> 8u;
            const uint k = idx & 255u;
            const float v = (float)dn_all[(ulong)t * dn_stride + k] * 0.25f;
            tg_mix[idx] = (float)(bfloat)(v / (1.0f + metal::precise::exp(-v)));
        }
    }
    if (cfg.b != 0u && tg_id == 0u && tid < TT * 4u) {
        const uint t = tid >> 2u;
        const uint c = tid & 3u;
        const float v = (float)dn_all[(ulong)t * dn_stride + 256u + c] * 0.25f;
        inj[tid] = (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
    }
    if (TT <= 2u) threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes x 8 weights (uint2) = 256 weights -> ONE SINGLE COALESCED LOAD, ZERO LOOP!
    const uint j0 = tg_id * 8u + sg * 2u;
    const uint j1 = j0 + 1u;
    const uint c_off = lane * 8u;
    const uint g = lane >> 3u; // 0..3 (which group of 64 out of 256)
    const uint wi = lane * 2u; // uint32 word index inside row (0..62)

    float my_acc = 0.0f;

    if (TT <= 2u) {
        float4 x0[TT], x1[TT];
        float xsum[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const threadgroup float* mp = tg_mix + t * 256u + c_off;
            x0[t] = float4(mp[0], mp[1], mp[2], mp[3]);
            x1[t] = float4(mp[4], mp[5], mp[6], mp[7]);
            const float4 xs = x0[t] + x1[t];
            xsum[t] = (xs.x + xs.y) + (xs.z + xs.w);
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint r0 = c * 2048u + j0;
            const uint r1 = c * 2048u + j1;
            const uint2 p0 = *(const device uint2*)(up_wq + (ulong)r0 * 64u + wi);
            const float s0 = (float)up_sc[(ulong)r0 * 4u + g];
            const float b0 = (float)up_bi[(ulong)r0 * 4u + g];
            const float4 q0a = float4((float)(p0.x & 255u), (float)((p0.x >> 8u) & 255u), (float)((p0.x >> 16u) & 255u), (float)(p0.x >> 24u));
            const float4 q0b = float4((float)(p0.y & 255u), (float)((p0.y >> 8u) & 255u), (float)((p0.y >> 16u) & 255u), (float)(p0.y >> 24u));

            const uint2 p1 = *(const device uint2*)(up_wq + (ulong)r1 * 64u + wi);
            const float s1 = (float)up_sc[(ulong)r1 * 4u + g];
            const float b1 = (float)up_bi[(ulong)r1 * 4u + g];
            const float4 q1a = float4((float)(p1.x & 255u), (float)((p1.x >> 8u) & 255u), (float)((p1.x >> 16u) & 255u), (float)(p1.x >> 24u));
            const float4 q1b = float4((float)(p1.y & 255u), (float)((p1.y >> 8u) & 255u), (float)((p1.y >> 16u) & 255u), (float)(p1.y >> 24u));

            float my_u = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float u0 = simd_sum(fma(dot(q0a, x0[t]) + dot(q0b, x1[t]), s0, xsum[t] * b0));
                const float u1 = simd_sum(fma(dot(q1a, x0[t]) + dot(q1b, x1[t]), s1, xsum[t] * b1));
                if (lane == 2u * t) my_u = u0;
                if (lane == 2u * t + 1u) my_u = u1;
            }
            if (lane < 2u * TT) {
                const uint lt = lane >> 1u;
                const uint rr = (lane & 1u) ? r1 : r0;
                const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u));
                my_acc = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc);
            }
        }
    } else {
        // TT = 3..8: compact bfloat4 TG SRAM (half SRAM footprint, 100% bit-exact!) + shared x read across r0 & r1!
        // Integer uint8 weights [0..255] are exact in half4 (halves weight reg pressure) with full FP32 dot accumulation.
        threadgroup bfloat4* tg_mix4 = (threadgroup bfloat4*)tg_mix;
        for (uint idx = tid; idx < TT * 64u; idx += 128u) {
            const uint t = idx >> 6u;
            const uint k4 = (idx & 63u) * 4u;
            const device bfloat4* dp = (const device bfloat4*)(dn_all + (ulong)t * dn_stride + k4);
            const float4 v = float4(*dp) * 0.25f;
            tg_mix4[idx] = bfloat4(
                (bfloat)(v.x / (1.0f + metal::precise::exp(-v.x))),
                (bfloat)(v.y / (1.0f + metal::precise::exp(-v.y))),
                (bfloat)(v.z / (1.0f + metal::precise::exp(-v.z))),
                (bfloat)(v.w / (1.0f + metal::precise::exp(-v.w)))
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < TT * 32u; idx += 128u) {
            const float4 a0 = float4(tg_mix4[idx * 2u]);
            const float4 a1 = float4(tg_mix4[idx * 2u + 1u]);
            const float4 xs = a0 + a1;
            tg_xsum[idx] = (xs.x + xs.y) + (xs.z + xs.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint v_off = lane * 2u;

        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint r0 = c * 2048u + j0;
            const uint r1 = c * 2048u + j1;
            const uint2 p0 = *(const device uint2*)(up_wq + (ulong)r0 * 64u + wi);
            const float s0 = (float)up_sc[(ulong)r0 * 4u + g];
            const float b0 = (float)up_bi[(ulong)r0 * 4u + g];
            const half4 q0a = half4((half)(p0.x & 255u), (half)((p0.x >> 8u) & 255u), (half)((p0.x >> 16u) & 255u), (half)(p0.x >> 24u));
            const half4 q0b = half4((half)(p0.y & 255u), (half)((p0.y >> 8u) & 255u), (half)((p0.y >> 16u) & 255u), (half)(p0.y >> 24u));

            const uint2 p1 = *(const device uint2*)(up_wq + (ulong)r1 * 64u + wi);
            const float s1 = (float)up_sc[(ulong)r1 * 4u + g];
            const float b1 = (float)up_bi[(ulong)r1 * 4u + g];
            const half4 q1a = half4((half)(p1.x & 255u), (half)((p1.x >> 8u) & 255u), (half)((p1.x >> 16u) & 255u), (half)(p1.x >> 24u));
            const half4 q1b = half4((half)(p1.y & 255u), (half)((p1.y >> 8u) & 255u), (half)((p1.y >> 16u) & 255u), (half)(p1.y >> 24u));

            float my_u = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float4 xa = float4(tg_mix4[t * 64u + v_off]);
                const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
                const float xs = tg_xsum[t * 32u + lane];
                const float u0 = simd_sum(fma(dot(float4(q0a), xa) + dot(float4(q0b), xb), s0, xs * b0));
                const float u1 = simd_sum(fma(dot(float4(q1a), xa) + dot(float4(q1b), xb), s1, xs * b1));
                if (lane == 2u * t) my_u = u0;
                if (lane == 2u * t + 1u) my_u = u1;
            }
            if (lane < 2u * TT) {
                const uint lt = lane >> 1u;
                const uint rr = (lane & 1u) ? r1 : r0;
                const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u));
                my_acc = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc);
            }
        }
    }
    if (lane < 2u * TT) {
        const uint lt = lane >> 1u;
        const uint jj = (lane & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = (bfloat)(my_acc * 0.25f);
    }
}

#define DEF_HC_UPMIX_Q8(TT) \
kernel void q4_hc_up_mix_q8_t##TT( \
    const device bfloat* dn_all [[buffer(0)]], const device uint* up_wq [[buffer(1)]], \
    const device bfloat* up_sc [[buffer(2)]], const device bfloat* up_bi [[buffer(3)]], \
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]], \
    device bfloat* inj [[buffer(6)]], constant Q4Dims& cfg [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float tg_mix[(TT <= 2u) ? (TT * 256u) : (TT * 128u)]; threadgroup float tg_xsum[TT * 32u]; impl_hc_up_mix_q8<TT>(dn_all,up_wq,up_sc,up_bi,h_norm,mixed,inj,cfg,tg,tid,sg,lane,tg_mix,tg_xsum); }

DEF_HC_UPMIX_Q8(1)
DEF_HC_UPMIX_Q8(2)
DEF_HC_UPMIX_Q8(3)
DEF_HC_UPMIX_Q8(4)
DEF_HC_UPMIX_Q8(5)
DEF_HC_UPMIX_Q8(6)
DEF_HC_UPMIX_Q8(7)
DEF_HC_UPMIX_Q8(8)

// Single-pass T=9..16 Hyper-Connection Silu + Up(Q8_G64, K=256) + Mix (reads up_wq ONCE instead of twice!).
// Grid: (256, 1, 1), TG: (128, 1, 1). cfg = {dn_stride, use_combine, T, 0}.
kernel void q4_hc_up_mix_q8_wide(
    const device bfloat* dn_all [[buffer(0)]], const device uint* up_wq [[buffer(1)]],
    const device bfloat* up_sc [[buffer(2)]], const device bfloat* up_bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    device bfloat* inj [[buffer(6)]], constant Q4Dims& cfg [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint dn_stride = cfg.a;
    const uint T = cfg.c;
    if (cfg.b != 0u && tg_id == 0u && tid < T * 4u) {
        const uint t = tid >> 2u;
        const uint c = tid & 3u;
        const float v = (float)dn_all[(ulong)t * dn_stride + 256u + c] * 0.25f;
        inj[tid] = (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
    }
    threadgroup bfloat4 tg_mix4[16u * 64u];
    threadgroup float tg_xsum[16u * 32u];
    for (uint idx = tid; idx < T * 64u; idx += 128u) {
        const uint t = idx >> 6u;
        const uint k4 = (idx & 63u) * 4u;
        const device bfloat4* dp = (const device bfloat4*)(dn_all + (ulong)t * dn_stride + k4);
        const float4 v = float4(*dp) * 0.25f;
        tg_mix4[idx] = bfloat4(
            (bfloat)(v.x / (1.0f + metal::precise::exp(-v.x))),
            (bfloat)(v.y / (1.0f + metal::precise::exp(-v.y))),
            (bfloat)(v.z / (1.0f + metal::precise::exp(-v.z))),
            (bfloat)(v.w / (1.0f + metal::precise::exp(-v.w)))
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < T * 32u; idx += 128u) {
        const float4 a0 = float4(tg_mix4[idx * 2u]);
        const float4 a1 = float4(tg_mix4[idx * 2u + 1u]);
        const float4 xs = a0 + a1;
        tg_xsum[idx] = (xs.x + xs.y) + (xs.z + xs.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint j0 = tg_id * 8u + sg * 2u;
    const uint j1 = j0 + 1u;
    const uint g = lane >> 3u;
    const uint wi = lane * 2u;
    const uint v_off = lane * 2u;
    float my_acc = 0.0f;

    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint r0 = c * 2048u + j0;
        const uint r1 = c * 2048u + j1;
        const uint2 p0 = *(const device uint2*)(up_wq + (ulong)r0 * 64u + wi);
        const float s0 = (float)up_sc[(ulong)r0 * 4u + g];
        const float b0 = (float)up_bi[(ulong)r0 * 4u + g];
        const half4 q0a = half4((half)(p0.x & 255u), (half)((p0.x >> 8u) & 255u), (half)((p0.x >> 16u) & 255u), (half)(p0.x >> 24u));
        const half4 q0b = half4((half)(p0.y & 255u), (half)((p0.y >> 8u) & 255u), (half)((p0.y >> 16u) & 255u), (half)(p0.y >> 24u));

        const uint2 p1 = *(const device uint2*)(up_wq + (ulong)r1 * 64u + wi);
        const float s1 = (float)up_sc[(ulong)r1 * 4u + g];
        const float b1 = (float)up_bi[(ulong)r1 * 4u + g];
        const half4 q1a = half4((half)(p1.x & 255u), (half)((p1.x >> 8u) & 255u), (half)((p1.x >> 16u) & 255u), (half)(p1.x >> 24u));
        const half4 q1b = half4((half)(p1.y & 255u), (half)((p1.y >> 8u) & 255u), (half)((p1.y >> 16u) & 255u), (half)(p1.y >> 24u));

        float my_u = 0.0f;
        for (uint t = 0u; t < T; ++t) {
            const float4 xa = float4(tg_mix4[t * 64u + v_off]);
            const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
            const float xs = tg_xsum[t * 32u + lane];
            const float u0 = simd_sum(fma(dot(float4(q0a), xa) + dot(float4(q0b), xb), s0, xs * b0));
            const float u1 = simd_sum(fma(dot(float4(q1a), xa) + dot(float4(q1b), xb), s1, xs * b1));
            if (lane == 2u * t) my_u = u0;
            if (lane == 2u * t + 1u) my_u = u1;
        }
        if (lane < 2u * T) {
            const uint lt = lane >> 1u;
            const uint rr = (lane & 1u) ? r1 : r0;
            const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u));
            my_acc = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc);
        }
    }
    if (lane < 2u * T) {
        const uint lt = lane >> 1u;
        const uint jj = (lane & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = (bfloat)(my_acc * 0.25f);
    }
}

inline float q4_hc_red16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Fused Hyper-Connection Silu + Up(Q4_G64, K=256) + Mix:
// lpr=16 (1 uint2 = 16 nibbles/lane, coalesced!), 2 rows/half-warp = 16 rows/TG -> Grid (128, 1, 1)!
template <uint TT>
inline void impl_hc_up_mix_q4(
    const device bfloat* dn_all,   // [T, dn_stride]
    const device uint*   up_wq,    // [8192, 32] uint32 (K=256 -> 16 uint2/row, 16 nibbles/uint2)
    const device bfloat* up_sc,    // [8192, 4] bf16
    const device bfloat* up_bi,    // [8192, 4] bf16
    const device bfloat* h_norm,   // [T, 8192] bf16
    device bfloat*       mixed,    // [T, 2048] bf16
    device bfloat*       inj,      // [T, 4] bf16
    constant Q4Dims&     cfg,      // a=dn_stride, b=use_combine
    uint tg_id, uint tid, uint sg, uint lane,
    threadgroup float* tg_mix,
    threadgroup float* tg_xsum
) {
    const uint dn_stride = cfg.a;
    if (cfg.b != 0u && tg_id == 0u && tid < TT * 4u) {
        const uint t = tid >> 2u;
        const uint c = tid & 3u;
        const float v = (float)dn_all[(ulong)t * dn_stride + 256u + c] * 0.25f;
        inj[tid] = (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
    }

    const uint hw = lane >> 4u;
    const uint hl = lane & 15u;
    const uint j0 = tg_id * 16u + sg * 4u + hw * 2u;
    const uint j1 = j0 + 1u;
    const uint g = hl >> 2u;
    const device uint2* up_w2 = (const device uint2*)up_wq;
    float my_acc = 0.0f;

    auto unpack_q4_16h = [](uint2 p, thread half4& q0, thread half4& q1, thread half4& q2, thread half4& q3) {
        q0 = half4(ushort4(p.x, p.x >> 4u, p.x >> 8u, p.x >> 12u) & ushort(15u));
        q1 = half4(ushort4(p.x >> 16u, p.x >> 20u, p.x >> 24u, p.x >> 28u) & ushort(15u));
        q2 = half4(ushort4(p.y, p.y >> 4u, p.y >> 8u, p.y >> 12u) & ushort(15u));
        q3 = half4(ushort4(p.y >> 16u, p.y >> 20u, p.y >> 24u, p.y >> 28u) & ushort(15u));
    };

    if (TT <= 2u) {
        for (uint idx = tid; idx < TT * 256u; idx += 128u) {
            const uint t = idx >> 8u;
            const uint k = idx & 255u;
            const float v = (float)dn_all[(ulong)t * dn_stride + k] * 0.25f;
            tg_mix[idx] = (float)(bfloat)(v / (1.0f + metal::precise::exp(-v)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_off = hl * 16u;
        float4 x0[TT], x1[TT], x2[TT], x3[TT];
        float xsum[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const threadgroup float* mp = tg_mix + t * 256u + c_off;
            x0[t] = float4(mp[0], mp[1], mp[2], mp[3]);
            x1[t] = float4(mp[4], mp[5], mp[6], mp[7]);
            x2[t] = float4(mp[8], mp[9], mp[10], mp[11]);
            x3[t] = float4(mp[12], mp[13], mp[14], mp[15]);
            const float4 xs = (x0[t] + x1[t]) + (x2[t] + x3[t]);
            xsum[t] = (xs.x + xs.y) + (xs.z + xs.w);
        }

        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint r0 = c * 2048u + j0;
            const uint r1 = c * 2048u + j1;
            half4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q4_16h(up_w2[(ulong)r0 * 16u + hl], q0a, q0b, q0c, q0d);
            unpack_q4_16h(up_w2[(ulong)r1 * 16u + hl], q1a, q1b, q1c, q1d);
            const float s0 = (float)up_sc[(ulong)r0 * 4u + g], b0 = (float)up_bi[(ulong)r0 * 4u + g];
            const float s1 = (float)up_sc[(ulong)r1 * 4u + g], b1 = (float)up_bi[(ulong)r1 * 4u + g];

            float my_u = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float u0 = q4_hc_red16(fma(dot(float4(q0a), x0[t]) + dot(float4(q0b), x1[t]) + dot(float4(q0c), x2[t]) + dot(float4(q0d), x3[t]), s0, xsum[t] * b0));
                const float u1 = q4_hc_red16(fma(dot(float4(q1a), x0[t]) + dot(float4(q1b), x1[t]) + dot(float4(q1c), x2[t]) + dot(float4(q1d), x3[t]), s1, xsum[t] * b1));
                if (hl == 2u * t) my_u = u0;
                if (hl == 2u * t + 1u) my_u = u1;
            }
            if (hl < 2u * TT) {
                const uint lt = hl >> 1u;
                const uint rr = (hl & 1u) ? r1 : r0;
                const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u));
                my_acc = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc);
            }
        }
    } else {
        threadgroup bfloat4* tg_mix4 = (threadgroup bfloat4*)tg_mix;
        for (uint idx = tid; idx < TT * 64u; idx += 128u) {
            const uint t = idx >> 6u;
            const uint k4 = (idx & 63u) * 4u;
            const device bfloat4* dp = (const device bfloat4*)(dn_all + (ulong)t * dn_stride + k4);
            const float4 v = float4(*dp) * 0.25f;
            tg_mix4[idx] = bfloat4(
                (bfloat)(v.x / (1.0f + metal::precise::exp(-v.x))),
                (bfloat)(v.y / (1.0f + metal::precise::exp(-v.y))),
                (bfloat)(v.z / (1.0f + metal::precise::exp(-v.z))),
                (bfloat)(v.w / (1.0f + metal::precise::exp(-v.w)))
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < TT * 16u; idx += 128u) {
            const float4 a0 = float4(tg_mix4[idx * 4u + 0u]);
            const float4 a1 = float4(tg_mix4[idx * 4u + 1u]);
            const float4 a2 = float4(tg_mix4[idx * 4u + 2u]);
            const float4 a3 = float4(tg_mix4[idx * 4u + 3u]);
            const float4 xs = (a0 + a1) + (a2 + a3);
            tg_xsum[idx] = (xs.x + xs.y) + (xs.z + xs.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint v_off = hl * 4u;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint r0 = c * 2048u + j0;
            const uint r1 = c * 2048u + j1;
            half4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
            unpack_q4_16h(up_w2[(ulong)r0 * 16u + hl], q0a, q0b, q0c, q0d);
            unpack_q4_16h(up_w2[(ulong)r1 * 16u + hl], q1a, q1b, q1c, q1d);
            const float s0 = (float)up_sc[(ulong)r0 * 4u + g], b0 = (float)up_bi[(ulong)r0 * 4u + g];
            const float s1 = (float)up_sc[(ulong)r1 * 4u + g], b1 = (float)up_bi[(ulong)r1 * 4u + g];

            float my_u = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float4 xa = float4(tg_mix4[t * 64u + v_off + 0u]);
                const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
                const float4 xc = float4(tg_mix4[t * 64u + v_off + 2u]);
                const float4 xd = float4(tg_mix4[t * 64u + v_off + 3u]);
                const float xs = tg_xsum[t * 16u + hl];
                const float u0 = q4_hc_red16(fma(dot(float4(q0a), xa) + dot(float4(q0b), xb) + dot(float4(q0c), xc) + dot(float4(q0d), xd), s0, xs * b0));
                const float u1 = q4_hc_red16(fma(dot(float4(q1a), xa) + dot(float4(q1b), xb) + dot(float4(q1c), xc) + dot(float4(q1d), xd), s1, xs * b1));
                if (hl == 2u * t) my_u = u0;
                if (hl == 2u * t + 1u) my_u = u1;
            }
            if (hl < 2u * TT) {
                const uint lt = hl >> 1u;
                const uint rr = (hl & 1u) ? r1 : r0;
                const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u));
                my_acc = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc);
            }
        }
    }
    if (hl < 2u * TT) {
        const uint lt = hl >> 1u;
        const uint jj = (hl & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = (bfloat)(my_acc * 0.25f);
    }
}

#define DEF_HC_UPMIX_Q4(TT) \
kernel void q4_hc_up_mix_q4_t##TT( \
    const device bfloat* dn_all [[buffer(0)]], const device uint* up_wq [[buffer(1)]], \
    const device bfloat* up_sc [[buffer(2)]], const device bfloat* up_bi [[buffer(3)]], \
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]], \
    device bfloat* inj [[buffer(6)]], constant Q4Dims& cfg [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float tg_mix[(TT <= 2u) ? (TT * 256u) : (TT * 128u)]; threadgroup float tg_xsum[TT * 16u]; impl_hc_up_mix_q4<TT>(dn_all,up_wq,up_sc,up_bi,h_norm,mixed,inj,cfg,tg,tid,sg,lane,tg_mix,tg_xsum); }

DEF_HC_UPMIX_Q4(1)
DEF_HC_UPMIX_Q4(2)
DEF_HC_UPMIX_Q4(3)
DEF_HC_UPMIX_Q4(4)
DEF_HC_UPMIX_Q4(5)
DEF_HC_UPMIX_Q4(6)
DEF_HC_UPMIX_Q4(7)
DEF_HC_UPMIX_Q4(8)

// Single-pass T=9..16 Hyper-Connection Silu + Up(Q4_G64, K=256) + Mix (reads up_wq ONCE!).
// Grid: (128, 1, 1), TG: (128, 1, 1). cfg = {dn_stride, use_combine, T, 0}.
kernel void q4_hc_up_mix_q4_wide(
    const device bfloat* dn_all [[buffer(0)]], const device uint* up_wq [[buffer(1)]],
    const device bfloat* up_sc [[buffer(2)]], const device bfloat* up_bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    device bfloat* inj [[buffer(6)]], constant Q4Dims& cfg [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint dn_stride = cfg.a;
    const uint T = cfg.c;
    const uint T2 = (T > 8u) ? (T - 8u) : 0u;
    if (cfg.b != 0u && tg_id == 0u && tid < T * 4u) {
        const uint t = tid >> 2u;
        const uint c = tid & 3u;
        const float v = (float)dn_all[(ulong)t * dn_stride + 256u + c] * 0.25f;
        inj[tid] = (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
    }
    threadgroup bfloat4 tg_mix4[16u * 64u];
    threadgroup float tg_xsum[16u * 16u];
    for (uint idx = tid; idx < T * 64u; idx += 128u) {
        const uint t = idx >> 6u;
        const uint k4 = (idx & 63u) * 4u;
        const device bfloat4* dp = (const device bfloat4*)(dn_all + (ulong)t * dn_stride + k4);
        const float4 v = float4(*dp) * 0.25f;
        tg_mix4[idx] = bfloat4(
            (bfloat)(v.x / (1.0f + metal::precise::exp(-v.x))),
            (bfloat)(v.y / (1.0f + metal::precise::exp(-v.y))),
            (bfloat)(v.z / (1.0f + metal::precise::exp(-v.z))),
            (bfloat)(v.w / (1.0f + metal::precise::exp(-v.w)))
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < T * 16u; idx += 128u) {
        const float4 a0 = float4(tg_mix4[idx * 4u + 0u]);
        const float4 a1 = float4(tg_mix4[idx * 4u + 1u]);
        const float4 a2 = float4(tg_mix4[idx * 4u + 2u]);
        const float4 a3 = float4(tg_mix4[idx * 4u + 3u]);
        const float4 xs = (a0 + a1) + (a2 + a3);
        tg_xsum[idx] = (xs.x + xs.y) + (xs.z + xs.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hw = lane >> 4u;
    const uint hl = lane & 15u;
    const uint j0 = tg_id * 16u + sg * 4u + hw * 2u;
    const uint j1 = j0 + 1u;
    const uint g = hl >> 2u;
    const uint v_off = hl * 4u;
    const device uint2* up_w2 = (const device uint2*)up_wq;
    float my_acc0 = 0.0f, my_acc1 = 0.0f;

    auto unpack_q4_16h = [](uint2 p, thread half4& q0, thread half4& q1, thread half4& q2, thread half4& q3) {
        q0 = half4(ushort4(p.x, p.x >> 4u, p.x >> 8u, p.x >> 12u) & ushort(15u));
        q1 = half4(ushort4(p.x >> 16u, p.x >> 20u, p.x >> 24u, p.x >> 28u) & ushort(15u));
        q2 = half4(ushort4(p.y, p.y >> 4u, p.y >> 8u, p.y >> 12u) & ushort(15u));
        q3 = half4(ushort4(p.y >> 16u, p.y >> 20u, p.y >> 24u, p.y >> 28u) & ushort(15u));
    };

    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint r0 = c * 2048u + j0;
        const uint r1 = c * 2048u + j1;
        half4 q0a, q0b, q0c, q0d, q1a, q1b, q1c, q1d;
        unpack_q4_16h(up_w2[(ulong)r0 * 16u + hl], q0a, q0b, q0c, q0d);
        unpack_q4_16h(up_w2[(ulong)r1 * 16u + hl], q1a, q1b, q1c, q1d);
        const float s0 = (float)up_sc[(ulong)r0 * 4u + g], b0 = (float)up_bi[(ulong)r0 * 4u + g];
        const float s1 = (float)up_sc[(ulong)r1 * 4u + g], b1 = (float)up_bi[(ulong)r1 * 4u + g];

        float my_u0 = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            const float4 xa = float4(tg_mix4[t * 64u + v_off + 0u]);
            const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
            const float4 xc = float4(tg_mix4[t * 64u + v_off + 2u]);
            const float4 xd = float4(tg_mix4[t * 64u + v_off + 3u]);
            const float xs = tg_xsum[t * 16u + hl];
            const float u0 = q4_hc_red16(fma(dot(float4(q0a), xa) + dot(float4(q0b), xb) + dot(float4(q0c), xc) + dot(float4(q0d), xd), s0, xs * b0));
            const float u1 = q4_hc_red16(fma(dot(float4(q1a), xa) + dot(float4(q1b), xb) + dot(float4(q1c), xc) + dot(float4(q1d), xd), s1, xs * b1));
            if (hl == 2u * t) my_u0 = u0;
            if (hl == 2u * t + 1u) my_u0 = u1;
        }
        {
            const uint lt = hl >> 1u;
            const uint rr = (hl & 1u) ? r1 : r0;
            const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u0));
            my_acc0 = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc0);
        }
        float my_u1 = 0.0f;
        for (uint dt = 0u; dt < T2; ++dt) {
            const uint t = 8u + dt;
            const float4 xa = float4(tg_mix4[t * 64u + v_off + 0u]);
            const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
            const float4 xc = float4(tg_mix4[t * 64u + v_off + 2u]);
            const float4 xd = float4(tg_mix4[t * 64u + v_off + 3u]);
            const float xs = tg_xsum[t * 16u + hl];
            const float u0 = q4_hc_red16(fma(dot(float4(q0a), xa) + dot(float4(q0b), xb) + dot(float4(q0c), xc) + dot(float4(q0d), xd), s0, xs * b0));
            const float u1 = q4_hc_red16(fma(dot(float4(q1a), xa) + dot(float4(q1b), xb) + dot(float4(q1c), xc) + dot(float4(q1d), xd), s1, xs * b1));
            if (hl == 2u * dt) my_u1 = u0;
            if (hl == 2u * dt + 1u) my_u1 = u1;
        }
        if (hl < 2u * T2) {
            const uint lt = 8u + (hl >> 1u);
            const uint rr = (hl & 1u) ? r1 : r0;
            const float gt = 1.0f / (1.0f + metal::precise::exp(-(float)(bfloat)my_u1));
            my_acc1 = fma(gt, (float)h_norm[(ulong)lt * 8192u + rr], my_acc1);
        }
    }
    {
        const uint lt = hl >> 1u;
        const uint jj = (hl & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = (bfloat)(my_acc0 * 0.25f);
    }
    if (hl < 2u * T2) {
        const uint lt = 8u + (hl >> 1u);
        const uint jj = (hl & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = (bfloat)(my_acc1 * 0.25f);
    }
}

struct Q4HCBlockQ6 {
    bfloat4 a, b, c, d;
};

inline bfloat4 q4_hc_q6x4(uint w, float scale, float bias) {
    const uint4 q = uint4(w, w >> 6u, w >> 12u, w >> 18u) & 63u;
    return bfloat4(fma(float4(q), scale, bias));
}

// Sixteen consecutive 6-bit codes occupy three 32-bit words.
inline Q4HCBlockQ6 q4_hc_unpack_q6(const device uint* w, float scale, float bias) {
    const uint a = w[0], b = w[1], c = w[2];
    return {
        q4_hc_q6x4(a, scale, bias),
        q4_hc_q6x4((a >> 24u) | (b << 8u), scale, bias),
        q4_hc_q6x4((b >> 16u) | (c << 16u), scale, bias),
        q4_hc_q6x4(c >> 8u, scale, bias)
    };
}

struct Q4HCUpQ6 {
    Q4HCBlockQ6 w;
    float scale, bias;
};

// For the 8192 by 256 up projection, MLX rounds decoded weights to
// BF16 from eight rows. Smaller batches apply the affine terms in FP32.
template <bool GEMM>
inline Q4HCUpQ6 q4_hc_up_q6(
    const device uint* w, const device bfloat* scales, const device bfloat* biases,
    uint row, uint lane
) {
    const uint group = row * 4u + (lane >> 2u);
    const float s = float(scales[group]), b = float(biases[group]);
    const device uint* p = w + row * 48u + lane * 3u;
    if constexpr (GEMM) return {q4_hc_unpack_q6(p, s, b), 1.0f, 0.0f};
    return {q4_hc_unpack_q6(p, 1.0f, 0.0f), s, b};
}

inline float q4_hc_up_dot(Q4HCUpQ6 row, float4 a, float4 b, float4 c, float4 d, float sum) {
    const float v = dot(float4(row.w.a), a) + dot(float4(row.w.b), b)
                  + dot(float4(row.w.c), c) + dot(float4(row.w.d), d);
    return q4_hc_red16(fma(v, row.scale, sum * row.bias));
}

// Keep the four products and their running sum in BF16, as in MLX mean.
inline bfloat q4_hc_mix_add(bfloat acc, bfloat gate, bfloat h) {
    #pragma clang fp contract(off) reassociate(off)
    return acc + q4_sigmoid_bf16(gate) * h;
}

// Fused Hyper-Connection Silu + Up(Q6_G64, K=256) + Mix:
// lpr=16 (3 uint32 words/lane -> ZERO duplicate word loads!), 2 rows/half-warp = 16 rows/TG -> Grid (128, 1, 1)!
template <uint TT>
inline void impl_hc_up_mix_q6(
    const device bfloat* dn_all,   // [TT, dn_stride]
    const device uint*   up_wq,    // [8192, 48] uint32 (K=256 -> 48 words/row, 3 words/16 weights)
    const device bfloat* up_sc,    // [8192, 4] bf16
    const device bfloat* up_bi,    // [8192, 4] bf16
    const device bfloat* h_norm,   // [T, 8192] bf16
    device bfloat*       mixed,    // [T, 2048] bf16
    device bfloat*       inj,      // [T, 4] bf16
    constant Q4Dims&     cfg,      // a=dn_stride, b=use_combine
    uint tg_id, uint tid, uint sg, uint lane,
    threadgroup float* tg_mix,
    threadgroup float* tg_xsum
) {
    const uint dn_stride = cfg.a;
    if (cfg.b != 0u && tg_id == 0u && tid < TT * 4u) {
        const uint t = tid >> 2u;
        const uint c = tid & 3u;
        const float dv = (float)dn_all[(ulong)t * dn_stride + 256u + c];
        const float v = dv * 0.25f;
        inj[tid] = 2.0bf * q4_sigmoid_bf16(bfloat(v));
    }

    const uint hw = lane >> 4u;
    const uint hl = lane & 15u;
    const uint j0 = tg_id * 16u + sg * 4u + hw * 2u;
    const uint j1 = j0 + 1u;
    bfloat my_acc = 0.0bf;

    if (TT <= 2u) {
        for (uint idx = tid; idx < TT * 256u; idx += 128u) {
            const uint t = idx >> 8u;
            const uint k = idx & 255u;
            const float dv = (float)dn_all[(ulong)t * dn_stride + k];
            const float v = dv * 0.25f;
            tg_mix[idx] = float(q4_silu_bf16(bfloat(v)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_off = hl * 16u;
        float4 x0[TT], x1[TT], x2[TT], x3[TT];
        float xsum[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const threadgroup float* mp = tg_mix + t * 256u + c_off;
            x0[t] = float4(mp[0], mp[1], mp[2], mp[3]);
            x1[t] = float4(mp[4], mp[5], mp[6], mp[7]);
            x2[t] = float4(mp[8], mp[9], mp[10], mp[11]);
            x3[t] = float4(mp[12], mp[13], mp[14], mp[15]);
            const float4 xs = (x0[t] + x1[t]) + (x2[t] + x3[t]);
            xsum[t] = (xs.x + xs.y) + (xs.z + xs.w);
        }

        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint r0 = c * 2048u + j0;
            const uint r1 = c * 2048u + j1;
            const auto w0 = q4_hc_up_q6<(TT >= 8u)>(up_wq, up_sc, up_bi, r0, hl);
            const auto w1 = q4_hc_up_q6<(TT >= 8u)>(up_wq, up_sc, up_bi, r1, hl);

            float my_u = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float u0 = q4_hc_up_dot(w0, x0[t], x1[t], x2[t], x3[t], xsum[t]);
                const float u1 = q4_hc_up_dot(w1, x0[t], x1[t], x2[t], x3[t], xsum[t]);
                if (hl == 2u * t) my_u = u0;
                if (hl == 2u * t + 1u) my_u = u1;
            }
            if (hl < 2u * TT) {
                const uint lt = hl >> 1u;
                const uint rr = (hl & 1u) ? r1 : r0;
                my_acc = q4_hc_mix_add(my_acc, bfloat(my_u), h_norm[(ulong)lt * 8192u + rr]);
            }
        }
    } else {
        threadgroup bfloat4* tg_mix4 = (threadgroup bfloat4*)tg_mix;
        for (uint idx = tid; idx < TT * 64u; idx += 128u) {
            const uint t = idx >> 6u;
            const uint k4 = (idx & 63u) * 4u;
            const device bfloat4* dp = (const device bfloat4*)(dn_all + (ulong)t * dn_stride + k4);
            const float4 dv = float4(*dp);
            const float4 v = dv * 0.25f;
            tg_mix4[idx] = bfloat4(
                q4_silu_bf16(bfloat(v.x)),
                q4_silu_bf16(bfloat(v.y)),
                q4_silu_bf16(bfloat(v.z)),
                q4_silu_bf16(bfloat(v.w))
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (TT < 8u) {
            for (uint idx = tid; idx < TT * 16u; idx += 128u) {
                const float4 a0 = float4(tg_mix4[idx * 4u + 0u]);
                const float4 a1 = float4(tg_mix4[idx * 4u + 1u]);
                const float4 a2 = float4(tg_mix4[idx * 4u + 2u]);
                const float4 a3 = float4(tg_mix4[idx * 4u + 3u]);
                const float4 xs = (a0 + a1) + (a2 + a3);
                tg_xsum[idx] = (xs.x + xs.y) + (xs.z + xs.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint v_off = hl * 4u;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint r0 = c * 2048u + j0;
            const uint r1 = c * 2048u + j1;
            const auto w0 = q4_hc_up_q6<(TT >= 8u)>(up_wq, up_sc, up_bi, r0, hl);
            const auto w1 = q4_hc_up_q6<(TT >= 8u)>(up_wq, up_sc, up_bi, r1, hl);

            float my_u = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float4 xa = float4(tg_mix4[t * 64u + v_off + 0u]);
                const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
                const float4 xc = float4(tg_mix4[t * 64u + v_off + 2u]);
                const float4 xd = float4(tg_mix4[t * 64u + v_off + 3u]);
                const float xs = TT < 8u ? tg_xsum[t * 16u + hl] : 0.0f;
                const float u0 = q4_hc_up_dot(w0, xa, xb, xc, xd, xs);
                const float u1 = q4_hc_up_dot(w1, xa, xb, xc, xd, xs);
                if (hl == 2u * t) my_u = u0;
                if (hl == 2u * t + 1u) my_u = u1;
            }
            if (hl < 2u * TT) {
                const uint lt = hl >> 1u;
                const uint rr = (hl & 1u) ? r1 : r0;
                my_acc = q4_hc_mix_add(my_acc, bfloat(my_u), h_norm[(ulong)lt * 8192u + rr]);
            }
        }
    }
    if (hl < 2u * TT) {
        const uint lt = hl >> 1u;
        const uint jj = (hl & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = my_acc * 0.25bf;
    }
}

#define DEF_HC_UPMIX_Q6(TT) \
kernel void q4_hc_up_mix_q6_t##TT( \
    const device bfloat* dn_all [[buffer(0)]], const device uint* up_wq [[buffer(1)]], \
    const device bfloat* up_sc [[buffer(2)]], const device bfloat* up_bi [[buffer(3)]], \
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]], \
    device bfloat* inj [[buffer(6)]], constant Q4Dims& cfg [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float tg_mix[(TT <= 2u) ? (TT * 256u) : (TT * 128u)]; threadgroup float tg_xsum[TT * 16u]; impl_hc_up_mix_q6<TT>(dn_all,up_wq,up_sc,up_bi,h_norm,mixed,inj,cfg,tg,tid,sg,lane,tg_mix,tg_xsum); }

DEF_HC_UPMIX_Q6(1)
DEF_HC_UPMIX_Q6(2)
DEF_HC_UPMIX_Q6(3)
DEF_HC_UPMIX_Q6(4)
DEF_HC_UPMIX_Q6(5)
DEF_HC_UPMIX_Q6(6)
DEF_HC_UPMIX_Q6(7)
DEF_HC_UPMIX_Q6(8)

// Single-pass T=9..16 Hyper-Connection Silu + Up(Q6_G64, K=256) + Mix (reads up_wq ONCE instead of twice!).
// Grid: (128, 1, 1), TG: (128, 1, 1). cfg = {dn_stride, use_combine, T, 0}.
kernel void q4_hc_up_mix_q6_wide(
    const device bfloat* dn_all [[buffer(0)]], const device uint* up_wq [[buffer(1)]],
    const device bfloat* up_sc [[buffer(2)]], const device bfloat* up_bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    device bfloat* inj [[buffer(6)]], constant Q4Dims& cfg [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint dn_stride = cfg.a;
    const uint T = cfg.c;
    const uint T2 = (T > 8u) ? (T - 8u) : 0u;
    if (cfg.b != 0u && tg_id == 0u && tid < T * 4u) {
        const uint t = tid >> 2u;
        const uint c = tid & 3u;
        const float dv = (float)dn_all[(ulong)t * dn_stride + 256u + c];
        const float v = dv * 0.25f;
        inj[tid] = 2.0bf * q4_sigmoid_bf16(bfloat(v));
    }
    threadgroup bfloat4 tg_mix4[16u * 64u];
    for (uint idx = tid; idx < T * 64u; idx += 128u) {
        const uint t = idx >> 6u;
        const uint k4 = (idx & 63u) * 4u;
        const device bfloat4* dp = (const device bfloat4*)(dn_all + (ulong)t * dn_stride + k4);
        const float4 dv = float4(*dp);
        const float4 v = dv * 0.25f;
        tg_mix4[idx] = bfloat4(
            q4_silu_bf16(bfloat(v.x)),
            q4_silu_bf16(bfloat(v.y)),
            q4_silu_bf16(bfloat(v.z)),
            q4_silu_bf16(bfloat(v.w))
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hw = lane >> 4u;
    const uint hl = lane & 15u;
    const uint j0 = tg_id * 16u + sg * 4u + hw * 2u;
    const uint j1 = j0 + 1u;
    const uint v_off = hl * 4u;
    bfloat my_acc0 = 0.0bf, my_acc1 = 0.0bf;

    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint r0 = c * 2048u + j0;
        const uint r1 = c * 2048u + j1;
        const auto w0 = q4_hc_up_q6<true>(up_wq, up_sc, up_bi, r0, hl);
        const auto w1 = q4_hc_up_q6<true>(up_wq, up_sc, up_bi, r1, hl);

        float my_u0 = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            const float4 xa = float4(tg_mix4[t * 64u + v_off + 0u]);
            const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
            const float4 xc = float4(tg_mix4[t * 64u + v_off + 2u]);
            const float4 xd = float4(tg_mix4[t * 64u + v_off + 3u]);
            const float u0 = q4_hc_up_dot(w0, xa, xb, xc, xd, 0.0f);
            const float u1 = q4_hc_up_dot(w1, xa, xb, xc, xd, 0.0f);
            if (hl == 2u * t) my_u0 = u0;
            if (hl == 2u * t + 1u) my_u0 = u1;
        }
        {
            const uint lt = hl >> 1u;
            const uint rr = (hl & 1u) ? r1 : r0;
            my_acc0 = q4_hc_mix_add(my_acc0, bfloat(my_u0), h_norm[(ulong)lt * 8192u + rr]);
        }
        float my_u1 = 0.0f;
        for (uint dt = 0u; dt < T2; ++dt) {
            const uint t = 8u + dt;
            const float4 xa = float4(tg_mix4[t * 64u + v_off + 0u]);
            const float4 xb = float4(tg_mix4[t * 64u + v_off + 1u]);
            const float4 xc = float4(tg_mix4[t * 64u + v_off + 2u]);
            const float4 xd = float4(tg_mix4[t * 64u + v_off + 3u]);
            const float u0 = q4_hc_up_dot(w0, xa, xb, xc, xd, 0.0f);
            const float u1 = q4_hc_up_dot(w1, xa, xb, xc, xd, 0.0f);
            if (hl == 2u * dt) my_u1 = u0;
            if (hl == 2u * dt + 1u) my_u1 = u1;
        }
        if (hl < 2u * T2) {
            const uint lt = 8u + (hl >> 1u);
            const uint rr = (hl & 1u) ? r1 : r0;
            my_acc1 = q4_hc_mix_add(my_acc1, bfloat(my_u1), h_norm[(ulong)lt * 8192u + rr]);
        }
    }
    {
        const uint lt = hl >> 1u;
        const uint jj = (hl & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = my_acc0 * 0.25bf;
    }
    if (hl < 2u * T2) {
        const uint lt = 8u + (hl >> 1u);
        const uint jj = (hl & 1u) ? j1 : j0;
        mixed[(ulong)lt * 2048u + jj] = my_acc1 * 0.25bf;
    }
}

// ----------------------------------------------------------------------------
// 11. Qwen4 Native MTP Pre-FC Kernels (1-CB MTP Step + Cache Update + 65K Draft Head)
// ----------------------------------------------------------------------------
// Grid: (T * 5, 1, 1), TG: (256, 1, 1).
// blk < T:         zero-centered RMSNorm(tok_emb[t], norm_emb) -> en_out[t, 2048]
//   (when cfg.b != 0: looks up token_ids[t] directly from GPU embed_table + optional gpu_rows!)
// blk = T + t*4+c: zero-centered RMSNorm(h_wide[t, c], norm_hid[c]) -> hn_out[c * T + t, 2048] (stream-major!)
kernel void q4_mtp_pre_norm_bf16(
    const device bfloat* tok_emb     [[buffer(0)]], // [T, 2048] (when cfg.b == 0)
    const device bfloat* h_wide      [[buffer(1)]], // [T, 8192]
    const device bfloat* norm_emb    [[buffer(2)]], // [2048]
    const device bfloat* norm_hid    [[buffer(3)]], // [8192]
    device bfloat*       en_out      [[buffer(4)]], // [T, 2048]
    device bfloat*       hn_out      [[buffer(5)]], // [4, T, 2048]
    const device bfloat* embed_table [[buffer(6)]], // [V_gpu, 2048] (when cfg.b != 0)
    const device int*    gpu_rows    [[buffer(7)]], // [V] (when cfg.c != 0)
    constant int*        token_ids   [[buffer(8)]], // [8]
    constant Q4Dims&     cfg         [[buffer(9)]], // a=T, b=use_gpu_embed, c=has_gpu_rows
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = cfg.a;
    const bool is_emb = (blk < T);
    const uint t = is_emb ? blk : ((blk - T) >> 2u);
    const uint c = is_emb ? 0u : ((blk - T) & 3u);
    if (t >= T) return;

    const device bfloat* src;
    if (is_emb) {
        if (cfg.b != 0u) {
            int row = (cfg.b == 2u) ? ((const device int*)tok_emb)[t] : token_ids[t];
            if (cfg.c != 0u) row = gpu_rows[row];
            src = embed_table + (ulong)(uint)row * 2048u;
        } else {
            src = tok_emb + (ulong)t * 2048u;
        }
    } else {
        src = h_wide + ((ulong)t * 4u + c) * 2048u;
    }
    const device bfloat* nw  = is_emb ? norm_emb : (norm_hid + (ulong)c * 2048u);
    device bfloat* dst       = is_emb ? (en_out + (ulong)t * 2048u) : (hn_out + ((ulong)c * T + t) * 2048u);

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        const float vf = (float)src[idx];
        vals[k] = vf;
        ss = fma(vf, vf, ss);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        dst[idx] = (bfloat)(vals[k] * inv * (1.0f + (float)nw[idx]));
    }
}

// Fused MTP FC add: h_flat[t, c, j] = bf16(pe[t, j] + ph[c, t, j]) + attn_hc.hc_norm -> h_norm[t, c, j]!
// Grid: (T * 4, 1, 1), TG: (256, 1, 1).
kernel void q4_mtp_fc_add_norm_2048(
    const device bfloat* pe         [[buffer(0)]], // [T, 2048]
    const device bfloat* ph         [[buffer(1)]], // [4, T, 2048]
    const device bfloat* norm_w     [[buffer(2)]], // [8192]
    device bfloat*       h_out      [[buffer(3)]], // [T, 8192]
    device bfloat*       h_norm_out [[buffer(4)]], // [T, 8192]
    constant Q4Dims&     cfg        [[buffer(5)]], // a=T
    uint blk  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = blk >> 2u;
    if (t >= cfg.a) return;
    const uint c = blk & 3u;
    const uint T = cfg.a;
    const ulong pe_off = (ulong)t * 2048u;
    const ulong ph_off = ((ulong)c * T + t) * 2048u;
    const ulong h_off = (ulong)blk * 2048u;
    const ulong w_off = (ulong)c * 2048u;

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        const bfloat vb = (bfloat)((float)pe[pe_off + idx] + (float)ph[ph_off + idx]);
        h_out[h_off + idx] = vb;
        const float vf = (float)vb;
        vals[k] = vf;
        ss = fma(vf, vf, ss);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx = tid + k * 256u;
        h_norm_out[h_off + idx] = (bfloat)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
    }
}

// Concatenate [y0(M0), y1(M1)] into flat draft logits [T, M0 + M1] (zero inv_perm!).
// Grid: (ceil((M0 + M1) / 256), T, 1), TG: (256, 1, 1).
kernel void q4_concat_logits_f32(
    const device float* y0  [[buffer(0)]], // [T, M0]
    const device float* y1  [[buffer(1)]], // [T, M1]
    device float*       out [[buffer(2)]], // [T, M0 + M1]
    constant Q4Dims&    cfg [[buffer(3)]], // a=T, b=M0, c=M1
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x;
    const uint t = gid.y;
    const uint M0 = cfg.b, M1 = cfg.c, tot = M0 + M1;
    if (j >= tot || t >= cfg.a) return;
    out[(ulong)t * tot + j] = (j < M0) ? y0[(ulong)t * M0 + j] : y1[(ulong)t * M1 + (j - M0)];
}

// ============================================================================
// 12. Expert projections for RTR2, RTR3 and RTR4
// Each dispatch uses one table of at most 128 KiB. Both projections use
// 16 threadgroups per single slot and 64 per group of two to four slots.
// ============================================================================

inline float4 q4_dot16_parts(half4 v0, half4 v1, half4 v2, half4 v3, half4 x0, half4 x1, half4 x2, half4 x3) {
    float4 a = float4(v0) * float4(x0);
    a = fma(float4(v1), float4(x1), a);
    a = fma(float4(v2), float4(x2), a);
    return fma(float4(v3), float4(x3), a);
}

inline float q4_dot16(half4 v0, half4 v1, half4 v2, half4 v3, half4 x0, half4 x1, half4 x2, half4 x3) {
    const float4 a = q4_dot16_parts(v0, v1, v2, v3, x0, x1, x2, x3);
    return (a.x + a.y) + (a.z + a.w);
}

// The scalar RTR4 kernel adds each component to the running sum in order.
// Prevent fast math from changing that order when the pair loads are inlined.
inline float q4_r4_add(float prior, float4 part) {
    #pragma clang fp reassociate(off)
    return prior + part.x + part.y + part.z + part.w;
}

struct Q4F128Half8 { half4 lo; half4 hi; };

inline half q4_f128_sel4(half4 h, uint c) {
    const half a = (c & 1u) ? h.y : h.x;
    const half b = (c & 1u) ? h.w : h.z;
    return (c & 2u) ? b : a;
}
inline half3 q4_f128_dec(const device Q4F128Half8* F, uint w16) {
    const Q4F128Half8 e = F[(w16 >> 2u) & 8191u];
    return half3((w16 & 32768u) ? e.lo.z : e.lo.y, e.lo.x, q4_f128_sel4(e.hi, w16 & 3u));
}
inline uint q4_ex16_w4(uint4 w, uint w4, uint bit) {
    const uint wi = bit >> 5u, off = bit & 31u;
    const uint a = (wi == 0u) ? w.x : ((wi == 1u) ? w.y : ((wi == 2u) ? w.z : w.w));
    if (off <= 16u) return extract_bits(a, off, 16u);
    const uint b = (wi == 0u) ? w.y : ((wi == 1u) ? w.z : ((wi == 2u) ? w.w : w4));
    const uint lo = 32u - off;
    return insert_bits(extract_bits(a, off, lo), b, lo, 16u - lo);
}

inline void q4_r2_word(
    const device Q4F128Half8* F2, uint w0v, uint w1v,
    thread half4& v0, thread half4& v1, thread half4& v2, thread half4& v3
) {
    const half3 t0 = q4_f128_dec(F2, insert_bits(extract_bits(w0v, 26u, 6u), w1v, 6u, 10u));
    const half3 t1 = q4_f128_dec(F2, insert_bits(extract_bits(w0v, 20u, 12u), w1v, 12u, 4u));
    const half3 t2 = q4_f128_dec(F2, extract_bits(w0v, 14u, 16u));
    const half3 t3 = q4_f128_dec(F2, extract_bits(w0v, 8u, 16u));
    const half3 t4 = q4_f128_dec(F2, extract_bits(w0v, 2u, 16u));
    const half w15 = F2[w0v & 4095u].lo.x;
    v0 = half4(t0.x, t0.y, t0.z, t1.x);
    v1 = half4(t1.y, t1.z, t2.x, t2.y);
    v2 = half4(t2.z, t3.x, t3.y, t3.z);
    v3 = half4(t4.x, t4.y, t4.z, w15);
}

inline float4 q4_r2_dot64(const device Q4F128Half8* F2, uint4 w, uint w4, thread const half4* xv) {
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint grp = 0u; grp < 5u; ++grp) {
        const uint col = grp * 12u;
        const half3 t0 = q4_f128_dec(F2, q4_ex16_w4(w, w4, (63u - (col + 2u)) * 2u));
        const half3 t1 = q4_f128_dec(F2, q4_ex16_w4(w, w4, (63u - (col + 5u)) * 2u));
        const half3 t2 = q4_f128_dec(F2, q4_ex16_w4(w, w4, (63u - (col + 8u)) * 2u));
        const half3 t3 = q4_f128_dec(F2, q4_ex16_w4(w, w4, (63u - (col + 11u)) * 2u));
        acc = fma(float4(half4(t0.x, t0.y, t0.z, t1.x)), float4(xv[grp * 3u + 0u]), acc);
        acc = fma(float4(half4(t1.y, t1.z, t2.x, t2.y)), float4(xv[grp * 3u + 1u]), acc);
        acc = fma(float4(half4(t2.z, t3.x, t3.y, t3.z)), float4(xv[grp * 3u + 2u]), acc);
    }
    const half3 tl = q4_f128_dec(F2, q4_ex16_w4(w, w4, 2u));
    acc = fma(float4(half4(tl.x, tl.y, tl.z, F2[w.x & 4095u].lo.x)), float4(xv[15]), acc);
    return acc;
}

inline half2 q4_r3_pair(const device half4* table, uint w) {
    const half4 h = table[(w >> 1u) & 8191u];
    return half2((w & 16384u) ? h.y : h.x, (w & 1u) ? h.w : h.z);
}

inline half2 q4_r4_pair(const device Q4F128Half8* table, uint w) {
    const Q4F128Half8 h = table[(w >> 1u) & 8191u];
    return half2(q4_f128_sel4(h.lo, w >> 14u), (w & 1u) ? h.hi.y : h.hi.x);
}

inline half4 q4_r4_four(const device Q4F128Half8* table, uint bits) {
    return half4(q4_r4_pair(table, bits >> 8u), q4_r4_pair(table, bits));
}

inline uint q4_ex15_c(uint a, uint b, uint off) {
    if (off <= 17u) return extract_bits(a, off, 15u);
    const uint lo = 32u - off;
    return insert_bits(extract_bits(a, off, lo), b, lo, 15u - lo);
}

// Twelve lists of uint4(expert, count, packed slots, unused) follow twelve
// aligned indirect grid descriptors. Keep slots in token order within a unit.
// The order of independent experts is immaterial to the final top-8 reduction.
struct Q4RoutePlan {
    atomic_uint masks[256];
    atomic_uint counts[12];
    uchar slots[16 * 256];
};

inline void q4_route_init(threadgroup Q4RoutePlan& plan, uint tid) {
    atomic_store_explicit(&plan.masks[tid], 0u, memory_order_relaxed);
    if (tid < 12u) atomic_store_explicit(&plan.counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void q4_route_add(threadgroup Q4RoutePlan& plan, uint eid, uint slot) {
    // Top-8 emits each expert at most once per token.
    const uint tok = slot >> 3u;
    plan.slots[256u * tok + eid] = uchar(slot);
    atomic_fetch_or_explicit(&plan.masks[eid], 1u << tok, memory_order_relaxed);
}

inline void q4_route_emit(threadgroup Q4RoutePlan& plan, device uint* out, uint bucket, uint4 unit) {
    const uint i = atomic_fetch_add_explicit(&plan.counts[bucket], 1u, memory_order_relaxed);
    ((device uint4*)out)[12u + bucket * 128u + i] = unit;
}

inline void q4_route_finish(
    threadgroup Q4RoutePlan& plan, device uint* out, const device uint* gu_fid,
    const device uint* dn_fid, constant Q4Dims& cfg, uint tid
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = atomic_load_explicit(&plan.masks[tid], memory_order_relaxed);
    if (mask != 0u) {
        const uint gu = cfg.b ? gu_fid[tid] - 4u : 3u;
        const uint dn = cfg.c ? dn_fid[tid] - 4u : 3u;
        while (mask != 0u) {
            uint slots = 0u, n = 0u;
            do {
                const uint tok = ctz(mask);
                slots |= uint(plan.slots[256u * tok + tid]) << (8u * n);
                mask &= mask - 1u;
                ++n;
            } while (n < 4u && mask != 0u);
            const uint base = n == 1u ? 0u : 6u;
            const uint4 unit(tid, n, slots, 0u);
            if (gu < 3u) q4_route_emit(plan, out, base + gu, unit);
            if (dn < 3u) q4_route_emit(plan, out, base + 3u + dn, unit);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 12u) {
        const uint n = atomic_load_explicit(&plan.counts[tid], memory_order_relaxed);
        const uint mult = tid < 6u ? 16u : 64u;
        ((device uint4*)out)[tid] = uint4(n * mult, 1u, 1u, n);
        if (cfg.d != 0u) out[cfg.d + tid] = n;
    }
}

kernel void q4_moe_plan_f456(
    const device uint* r_eids [[buffer(0)]],
    const device uint* gu_fid [[buffer(1)]],
    const device uint* dn_fid [[buffer(2)]],
    device uint*       out    [[buffer(3)]],
    constant Q4Dims&   cfg    [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup Q4RoutePlan plan;
    q4_route_init(plan, tid);
    if (tid < cfg.a) q4_route_add(plan, r_eids[tid], tid);
    q4_route_finish(plan, out, gu_fid, dn_fid, cfg, tid);
}

// One SIMD group per token, with a second pass for tokens 8 to 15.
kernel void q4_router_top8_plan_f456(
    const device float* logits [[buffer(0)]], // [T, 256]
    const device uint*  gu_fid [[buffer(1)]], // [256]
    const device uint*  dn_fid [[buffer(2)]], // [256]
    device uint*        eids   [[buffer(3)]], // [T * 8]
    device float*       top_w  [[buffer(4)]], // [T * 8]
    device uint*        out    [[buffer(5)]], // [48 + 12*512] uint32
    constant Q4Dims&    cfg    [[buffer(6)]], // a=T, b=gu_mask, c=dn_mask
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint T = cfg.a;
    // The one-layer, uniform-format MTP needs only eight single units.
    const bool direct = T == 1u && cfg.b == 2u && cfg.c == 2u;
    threadgroup Q4RoutePlan plan;
    if (!direct) q4_route_init(plan, tid);
    for (uint tok = sg; tok < T; tok += 8u) {
        const ulong base = (ulong)tok * 256u;
        float lg[8];
        float lmax = -INFINITY;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float v = logits[base + k * 32u + lane];
            lg[k] = v;
            lmax = max(lmax, v);
        }
        const float mx_lg = simd_max(lmax);
        float p[8];
        float lsum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float ex = metal::precise::exp(lg[k] - mx_lg);
            p[k] = ex;
            lsum += ex;
        }
        const float inv_sum = 1.0f / simd_sum(lsum);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) p[k] *= inv_sum;

        uint winner = 0u;
        float weight = 0.0f, wsum = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float bv = p[0];
            uint be = lane;
            #pragma unroll
            for (uint k = 1u; k < 8u; ++k) {
                const float vk = p[k];
                const uint ek = k * 32u + lane;
                if (vk > bv || (vk == bv && ek < be)) { bv = vk; be = ek; }
            }
            const float gm = simd_max(bv);
            const uint best_e = simd_min((bv == gm) ? be : 999u);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k)
                if (best_e == k * 32u + lane) p[k] = -INFINITY;
            if (lane == r) { winner = best_e; weight = gm; }
            wsum += gm;
        }
        if (lane < 8u) {
            const uint slot = tok * 8u + lane;
            eids[slot] = winner;
            top_w[slot] = weight * (1.0f / wsum);
            if (direct) {
                const uint4 unit(winner, 1u, slot, 0u);
                ((device uint4*)out)[12u + 128u + lane] = unit;
                ((device uint4*)out)[12u + 4u * 128u + lane] = unit;
            } else {
                q4_route_add(plan, winner, slot);
            }
        }
    }
    if (!direct) {
        q4_route_finish(plan, out, gu_fid, dn_fid, cfg, tid);
    } else if (cfg.d != 0u && tid < 12u) {
        out[cfg.d + tid] = tid == 1u || tid == 4u ? 8u : 0u;
    }
}

// Safetensors code slabs have eight-byte alignment. Keep both reads naturally aligned.
struct Q4CodeBlock { uint2 lo, hi; };
inline uint4 q4_code_block(Q4CodeBlock block) {
    return uint4(block.lo, block.hi);
}

// Gate and up projections use 32 lanes per row.
// The single-slot path processes eight rows per SIMD group.
kernel void q4_moe_gu_r2_t1(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]],
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]],
    const device Q4F128Half8* F2 [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tg >> 4u;
    const uint r0 = (((tg & 15u) << 3u) + simd) * 8u;
    const uint4 uv = units[u];
    const uint eid = uv.x, sl0 = uv.z & 0xFFu;
    const device Q4CodeBlock* ec4 = (const device Q4CodeBlock*)(codes + exp_code_off[eid]);
    const device half* esc = scales + exp_scale_off[eid];
    const device half4* xp = (const device half4*)(x + (ulong)(sl0 >> 3u) * 2048u + lane * 64u);
    half4 xv[16];
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) xv[q] = xp[q];
    const uint w4_idx = 31u - lane;
    uint4 w_cur = q4_code_block(ec4[(ulong)r0 * 32u + w4_idx]);
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = r0 + r;
        const uint4 w = w_cur;
        if (r < 7u) w_cur = q4_code_block(ec4[(ulong)(row + 1u) * 32u + w4_idx]);
        const uint next_word = simd_shuffle_up(w.x, 1u);
        const uint w4 = (lane == 0u) ? 0u : next_word;
        const float4 acc = q4_r2_dot64(F2, w, w4, xv);
        const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) y[(ulong)sl0 * 1024u + row] = s * (float)esc[row];
    }
}

inline float q4_reduce16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

template <bool down>
inline float q4_group_reduce(float v) {
    if constexpr (down) return q4_reduce16(v);
    return simd_sum(v);
}

// A unit contains two to four tokens that use the same expert.
// Each SIMD group computes two gate/up rows or four down rows.
// Decode a 16-weight span once and reuse it for every slot in the unit.
template <uint bits, bool down, uint cnt, typename Table>
inline void q4_moe_group_rows(
    const device half* x, const device uint* codes, const device half* scales,
    const device uint* exp_code_off, const device uint* exp_scale_off,
    const device Table* lut, const device uint4* units, device float* y,
    uint tg, uint simd, uint lane
) {
    constexpr uint cols = down ? 512u : 2048u;
    constexpr uint rows = down ? 2048u : 1024u;
    constexpr uint lanes = down ? 16u : 32u;
    constexpr uint words = cols * bits / 32u;
    const uint hl = lane % lanes;
    const uint u = tg >> 6u;
    const uint r0 = (((tg & 63u) * 8u + simd) * (32u / lanes) + lane / lanes) * 2u;
    const uint4 uv = units[u];
    const uint eid = uv.x, pk = uv.z;
    const uint sl0 = pk & 0xFFu, sl1 = (pk >> 8u) & 0xFFu, sl2 = (pk >> 16u) & 0xFFu, sl3 = pk >> 24u;
    const device half* xb0 = x + (ulong)(down ? sl0 : (sl0 >> 3u)) * cols;
    const device half* xb1 = x + (ulong)(down ? sl1 : (sl1 >> 3u)) * cols;
    const device half* xb2 = x + (ulong)(down ? sl2 : (sl2 >> 3u)) * cols;
    const device half* xb3 = x + (ulong)(down ? sl3 : (sl3 >> 3u)) * cols;
    const device uint* ec = codes + exp_code_off[eid];
    const device half* esc = scales + exp_scale_off[eid];
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
    for (uint it = 0u; it < cols / (lanes * 16u); ++it) {
        const uint c = it * lanes + hl;
        const uint col0 = c * 16u;
        const device half4* p0 = (const device half4*)(xb0 + col0);
        const device half4* p1 = (const device half4*)(xb1 + col0);
        const half4 x00 = p0[0], x01 = p0[1], x02 = p0[2], x03 = p0[3];
        const half4 x10 = p1[0], x11 = p1[1], x12 = p1[2], x13 = p1[3];
        constexpr uint blocks = cols / 16u;
        const uint offset = (blocks - c - 1u) * 16u * bits;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const device uint* rowp = ec + (ulong)(r0 + r) * words;
            half4 v0, v1, v2, v3;
            if constexpr (bits == 2u) {
                const uint w0_idx = offset >> 5u;
                const uint w0v = rowp[w0_idx];
                const uint sh = simd_shuffle_up(w0v, 1u);
                const uint w1v = (hl == 0u) ? ((it == 0u) ? 0u : rowp[w0_idx + 1u]) : sh;
                q4_r2_word(lut, w0v, w1v, v0, v1, v2, v3);
            } else if constexpr (bits == 3u) {
                const uint w0_i = offset >> 5u;
                const bool odd = (offset & 16u) != 0u;
                const uint lo = rowp[w0_i];
                const uint sh = simd_shuffle_up(lo, 1u);
                uint w0v, w1v;
                if (odd) {
                    const uint hi = rowp[w0_i + 1u];
                    const uint w2v = (hl == 0u) ? ((it == 0u) ? 0u : rowp[w0_i + 2u]) : sh;
                    w0v = (lo >> 16u) | (hi << 16u);
                    w1v = (hi >> 16u) | (w2v << 16u);
                } else {
                    w0v = lo;
                    w1v = sh;
                }
                v0 = half4(q4_r3_pair(lut, extract_bits(w1v, 10u, 15u)), q4_r3_pair(lut, extract_bits(w1v, 4u, 15u)));
                v1 = half4(q4_r3_pair(lut, insert_bits(extract_bits(w0v, 30u, 2u), w1v, 2u, 13u)), q4_r3_pair(lut, insert_bits(extract_bits(w0v, 24u, 8u), w1v, 8u, 7u)));
                v2 = half4(q4_r3_pair(lut, insert_bits(extract_bits(w0v, 18u, 14u), w1v, 14u, 1u)), q4_r3_pair(lut, extract_bits(w0v, 12u, 15u)));
                v3 = half4(q4_r3_pair(lut, extract_bits(w0v, 6u, 15u)), q4_r3_pair(lut, extract_bits(w0v, 0u, 15u)));
            } else {
                const device uint* p = rowp + (offset >> 5u);
                const uint2 w01 = *(const device uint2*)p;
                const uint w0v = w01.x, w1v = w01.y;
                const uint sh = simd_shuffle_up(w0v, 1u);
                const uint w2v = (hl == 0u) ? ((it == 0u) ? 0u : p[2]) : sh;
                v0 = q4_r4_four(lut, (w1v >> 16u) | (w2v << 16u));
                v1 = q4_r4_four(lut, w1v);
                v2 = q4_r4_four(lut, (w0v >> 16u) | (w1v << 16u));
                v3 = q4_r4_four(lut, w0v);
            }
            if constexpr (bits == 4u) {
                // Preserve the original RTR4 order for the first two slots.
                const float4 d0 = q4_dot16_parts(v0, v1, v2, v3, x00, x01, x02, x03);
                const float4 d1 = q4_dot16_parts(v0, v1, v2, v3, x10, x11, x12, x13);
                if (r == 0u) {
                    a00 = q4_r4_add(a00, d0);
                    a10 = q4_r4_add(a10, d1);
                } else {
                    a01 = q4_r4_add(a01, d0);
                    a11 = q4_r4_add(a11, d1);
                }
            } else {
                const float d0 = q4_dot16(v0, v1, v2, v3, x00, x01, x02, x03);
                const float d1 = q4_dot16(v0, v1, v2, v3, x10, x11, x12, x13);
                if (r == 0u) { a00 += d0; a10 += d1; } else { a01 += d0; a11 += d1; }
            }
            if (cnt > 2u) {
                const device half4* p2 = (const device half4*)(xb2 + col0);
                const float d2 = q4_dot16(v0, v1, v2, v3, p2[0], p2[1], p2[2], p2[3]);
                if (r == 0u) a20 += d2; else a21 += d2;
            }
            if (cnt > 3u) {
                const device half4* p3 = (const device half4*)(xb3 + col0);
                const float d3 = q4_dot16(v0, v1, v2, v3, p3[0], p3[1], p3[2], p3[3]);
                if (r == 0u) a30 += d3; else a31 += d3;
            }
        }
    }
    const float sc0 = (float)esc[r0], sc1 = (float)esc[r0 + 1u];
    const float r00 = q4_group_reduce<down>(a00), r01 = q4_group_reduce<down>(a01);
    const float r10 = q4_group_reduce<down>(a10), r11 = q4_group_reduce<down>(a11);
    if (hl == 0u) {
        y[(ulong)sl0 * rows + r0] = r00 * sc0; y[(ulong)sl0 * rows + r0 + 1u] = r01 * sc1;
        y[(ulong)sl1 * rows + r0] = r10 * sc0; y[(ulong)sl1 * rows + r0 + 1u] = r11 * sc1;
    }
    if (cnt > 2u) {
        const float r20 = q4_group_reduce<down>(a20), r21 = q4_group_reduce<down>(a21);
        if (hl == 0u) { y[(ulong)sl2 * rows + r0] = r20 * sc0; y[(ulong)sl2 * rows + r0 + 1u] = r21 * sc1; }
    }
    if (cnt > 3u) {
        const float r30 = q4_group_reduce<down>(a30), r31 = q4_group_reduce<down>(a31);
        if (hl == 0u) { y[(ulong)sl3 * rows + r0] = r30 * sc0; y[(ulong)sl3 * rows + r0 + 1u] = r31 * sc1; }
    }
}

#define DEF_Q4_MOE_GROUP(NAME, BITS, DOWN, TABLE) \
kernel void NAME( \
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]], \
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]], \
    const device TABLE* lut [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    const uint count = units[tg >> 6u].y; \
    if (count == 2u) q4_moe_group_rows<BITS, DOWN, 2u>(x, codes, scales, exp_code_off, exp_scale_off, lut, units, y, tg, simd, lane); \
    else if (count == 3u) q4_moe_group_rows<BITS, DOWN, 3u>(x, codes, scales, exp_code_off, exp_scale_off, lut, units, y, tg, simd, lane); \
    else q4_moe_group_rows<BITS, DOWN, 4u>(x, codes, scales, exp_code_off, exp_scale_off, lut, units, y, tg, simd, lane); \
}

DEF_Q4_MOE_GROUP(q4_moe_gu_r2_g, 2u, false, Q4F128Half8)
DEF_Q4_MOE_GROUP(q4_moe_gu_r3_g, 3u, false, half4)
DEF_Q4_MOE_GROUP(q4_moe_gu_r4_g, 4u, false, Q4F128Half8)
DEF_Q4_MOE_GROUP(q4_moe_dn_r2_g, 2u, true, Q4F128Half8)
DEF_Q4_MOE_GROUP(q4_moe_dn_r3_g, 3u, true, half4)
DEF_Q4_MOE_GROUP(q4_moe_dn_r4_g, 4u, true, Q4F128Half8)
#undef DEF_Q4_MOE_GROUP

// RTR3 stores 64 weights in three pairs of 32-bit words.
kernel void q4_moe_gu_r3_t1(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]],
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]],
    const device half4* G3 [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tg >> 4u;
    const uint r0 = (((tg & 15u) << 3u) + simd) * 8u;
    const uint4 uv = units[u];
    const uint eid = uv.x, sl0 = uv.z & 0xFFu;
    const device uint2* ec2 = (const device uint2*)(codes + exp_code_off[eid]);
    const device half* esc = scales + exp_scale_off[eid];
    const device half4* xp = (const device half4*)(x + (ulong)(sl0 >> 3u) * 2048u + lane * 64u);
    half4 xv[16];
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) xv[q] = xp[q];
    const uint w2_off = (31u - lane) * 3u;
    const device uint2* p0 = ec2 + (ulong)r0 * 96u + w2_off;
    uint2 na = p0[0], nb = p0[1], nc = p0[2];
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = r0 + r;
        const uint2 a = na, b = nb, c = nc;
        if (r < 7u) {
            const device uint2* pn = ec2 + (ulong)(row + 1u) * 96u + w2_off;
            na = pn[0]; nb = pn[1]; nc = pn[2];
        }
        const uint next_word = simd_shuffle_up(a.x, 1u);
        const uint w6 = (lane == 0u) ? 0u : next_word;
        const uint w[7] = {a.x, a.y, b.x, b.y, c.x, c.y, w6};
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint q = 0u; q < 16u; ++q) {
            const uint b0 = (63u - (4u * q + 1u)) * 3u;
            const uint b1 = (63u - (4u * q + 3u)) * 3u;
            const uint i0 = q4_ex15_c(w[b0 >> 5u], w[(b0 >> 5u) + 1u], b0 & 31u);
            const uint i1 = q4_ex15_c(w[b1 >> 5u], w[(b1 >> 5u) + 1u], b1 & 31u);
            acc = fma(float4(half4(q4_r3_pair(G3, i0), q4_r3_pair(G3, i1))), float4(xv[q]), acc);
        }
        const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) y[(ulong)sl0 * 1024u + row] = s * (float)esc[row];
    }
}

// RTR4 stores 64 weights in two vectors of four words.
kernel void q4_moe_gu_r4_t1(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]],
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]],
    const device Q4F128Half8* L4 [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tg >> 4u;
    const uint r0 = (((tg & 15u) << 3u) + simd) * 8u;
    const uint4 uv = units[u];
    const uint eid = uv.x, sl0 = uv.z & 0xFFu;
    const device Q4CodeBlock* ec4 = (const device Q4CodeBlock*)(codes + exp_code_off[eid]);
    const device half* esc = scales + exp_scale_off[eid];
    const device half4* xp = (const device half4*)(x + (ulong)(sl0 >> 3u) * 2048u + lane * 64u);
    half4 xv[16];
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) xv[q] = xp[q];
    const uint w8_off = (31u - lane) * 2u;
    const device Q4CodeBlock* p0 = ec4 + (ulong)r0 * 64u + w8_off;
    uint4 nwa = q4_code_block(p0[0]), nwb = q4_code_block(p0[1]);
    for (uint r = 0u; r < 8u; ++r) {
        const uint row = r0 + r;
        const uint4 wa = nwa, wb = nwb;
        if (r < 7u) {
            const device Q4CodeBlock* pn = ec4 + (ulong)(row + 1u) * 64u + w8_off;
            nwa = q4_code_block(pn[0]); nwb = q4_code_block(pn[1]);
        }
        const uint next_word = simd_shuffle_up(wa.x, 1u);
        const uint w8 = (lane == 0u) ? 0u : next_word;
        const uint w[9] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w, w8};
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint q = 0u; q < 16u; ++q) {
            const uint wi = 7u - (q >> 1u);
            const uint bits = (q & 1u) ? w[wi] : ((w[wi] >> 16u) | (w[wi + 1u] << 16u));
            const half4 wv = q4_r4_four(L4, bits);
            acc = fma(float4(wv), float4(xv[q]), acc);
        }
        const float s = simd_sum(q4_r4_add(0.0f, acc));
        if (lane == 0u) y[(ulong)sl0 * 1024u + row] = s * (float)esc[row];
    }
}

// Down projections use eight lanes per single-slot row and 16 per grouped row.
// The single-slot path processes four rows per group of eight lanes.
inline float q4_reduce8(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

kernel void q4_moe_dn_r2_t1(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]],
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]],
    const device Q4F128Half8* F2 [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint hw = lane >> 3u, hl = lane & 7u;
    const uint u = tg >> 4u;
    const uint r0 = (((tg & 15u) << 5u) + (simd << 2u) + hw) * 4u;
    const uint4 uv = units[u];
    const uint eid = uv.x, sl0 = uv.z & 0xFFu;
    const device Q4CodeBlock* ec4 = (const device Q4CodeBlock*)(codes + exp_code_off[eid]);
    const device half* esc = scales + exp_scale_off[eid];
    const device half4* xp = (const device half4*)(x + (ulong)sl0 * 512u + hl * 64u);
    half4 xv[16];
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) xv[q] = xp[q];
    const uint w4_idx = 7u - hl;
    uint4 w_cur = q4_code_block(ec4[(ulong)r0 * 8u + w4_idx]);
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        const uint4 w = w_cur;
        if (r < 3u) w_cur = q4_code_block(ec4[(ulong)(row + 1u) * 8u + w4_idx]);
        const uint next_word = simd_shuffle_up(w.x, 1u);
        const uint w4 = (hl == 0u) ? 0u : next_word;
        const float4 acc = q4_r2_dot64(F2, w, w4, xv);
        const float s = q4_reduce8((acc.x + acc.y) + (acc.z + acc.w));
        if (hl == 0u) y[(ulong)sl0 * 2048u + row] = s * (float)esc[row];
    }
}

kernel void q4_moe_dn_r3_t1(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]],
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]],
    const device half4* G3 [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint hw = lane >> 3u, hl = lane & 7u;
    const uint u = tg >> 4u;
    const uint r0 = (((tg & 15u) << 5u) + (simd << 2u) + hw) * 4u;
    const uint4 uv = units[u];
    const uint eid = uv.x, sl0 = uv.z & 0xFFu;
    const device uint2* ec2 = (const device uint2*)(codes + exp_code_off[eid]);
    const device half* esc = scales + exp_scale_off[eid];
    const device half4* xp = (const device half4*)(x + (ulong)sl0 * 512u + hl * 64u);
    half4 xv[16];
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) xv[q] = xp[q];
    const uint w2_off = (7u - hl) * 3u;
    const device uint2* p0 = ec2 + (ulong)r0 * 24u + w2_off;
    uint2 na = p0[0], nb = p0[1], nc = p0[2];
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        const uint2 a = na, b = nb, c = nc;
        if (r < 3u) {
            const device uint2* pn = ec2 + (ulong)(row + 1u) * 24u + w2_off;
            na = pn[0]; nb = pn[1]; nc = pn[2];
        }
        const uint next_word = simd_shuffle_up(a.x, 1u);
        const uint w6 = (hl == 0u) ? 0u : next_word;
        const uint w[7] = {a.x, a.y, b.x, b.y, c.x, c.y, w6};
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint q = 0u; q < 16u; ++q) {
            const uint b0 = (63u - (4u * q + 1u)) * 3u;
            const uint b1 = (63u - (4u * q + 3u)) * 3u;
            const uint i0 = q4_ex15_c(w[b0 >> 5u], w[(b0 >> 5u) + 1u], b0 & 31u);
            const uint i1 = q4_ex15_c(w[b1 >> 5u], w[(b1 >> 5u) + 1u], b1 & 31u);
            acc = fma(float4(half4(q4_r3_pair(G3, i0), q4_r3_pair(G3, i1))), float4(xv[q]), acc);
        }
        const float s = q4_reduce8((acc.x + acc.y) + (acc.z + acc.w));
        if (hl == 0u) y[(ulong)sl0 * 2048u + row] = s * (float)esc[row];
    }
}

kernel void q4_moe_dn_r4_t1(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]], const device half* scales [[buffer(2)]],
    const device uint* exp_code_off [[buffer(3)]], const device uint* exp_scale_off [[buffer(4)]],
    const device Q4F128Half8* L4 [[buffer(5)]], const device uint4* units [[buffer(6)]], device float* y [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint hw = lane >> 3u, hl = lane & 7u;
    const uint u = tg >> 4u;
    const uint r0 = (((tg & 15u) << 5u) + (simd << 2u) + hw) * 4u;
    const uint4 uv = units[u];
    const uint eid = uv.x, sl0 = uv.z & 0xFFu;
    const device Q4CodeBlock* ec4 = (const device Q4CodeBlock*)(codes + exp_code_off[eid]);
    const device half* esc = scales + exp_scale_off[eid];
    const device half4* xp = (const device half4*)(x + (ulong)sl0 * 512u + hl * 64u);
    half4 xv[16];
    #pragma unroll
    for (uint q = 0u; q < 16u; ++q) xv[q] = xp[q];
    const uint w8_off = (7u - hl) * 2u;
    const device Q4CodeBlock* p0 = ec4 + (ulong)r0 * 16u + w8_off;
    uint4 nwa = q4_code_block(p0[0]), nwb = q4_code_block(p0[1]);
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        const uint4 wa = nwa, wb = nwb;
        if (r < 3u) {
            const device Q4CodeBlock* pn = ec4 + (ulong)(row + 1u) * 16u + w8_off;
            nwa = q4_code_block(pn[0]); nwb = q4_code_block(pn[1]);
        }
        const uint next_word = simd_shuffle_up(wa.x, 1u);
        const uint w8 = (hl == 0u) ? 0u : next_word;
        const uint w[9] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w, w8};
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint q = 0u; q < 16u; ++q) {
            const uint wi = 7u - (q >> 1u);
            const uint bits = (q & 1u) ? w[wi] : ((w[wi] >> 16u) | (w[wi + 1u] << 16u));
            const half4 wv = q4_r4_four(L4, bits);
            acc = fma(float4(wv), float4(xv[q]), acc);
        }
        const float s = q4_reduce8(q4_r4_add(0.0f, acc));
        if (hl == 0u) y[(ulong)sl0 * 2048u + row] = s * (float)esc[row];
    }
}

// 1-bit sign SwiGLU + RHT-512 over an arbitrary subset of MoE slots (for Split hot/cold passes).
// Split MLX experts round SwiGLU in BF16 before the signed Hadamard transform.
// Grid: (n_sub, 1, 1), TG: (256, 1, 1).
kernel void q4_swiglu_rht512_bits_sub_f16(
    const device float* gu        [[buffer(0)]], // [T * 8, 1024]
    const device uint*  s_bits    [[buffer(1)]], // bit-packed uint32 signs (word-addressed)
    const device uint*  sign_offs [[buffer(2)]], // [n_exp] uint32 word offset into s_bits
    const device uint*  sub_slots [[buffer(3)]], // [n_sub] global slot index in [0..T*8-1]
    const device uint*  sub_eids  [[buffer(4)]], // [n_sub] expert index for sign_offs[]
    device half*        y         [[buffer(5)]], // [T * 8, 512]
    uint idx  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint slot = sub_slots[idx];
    const uint eid = sub_eids[idx];
    const uint base = tid * 2u;
    const uint sw = s_bits[sign_offs[eid] + (base >> 5u)];
    const float s0 = ((sw >> (base & 31u)) & 1u) ? 1.0f : -1.0f;
    const float s1 = ((sw >> ((base + 1u) & 31u)) & 1u) ? 1.0f : -1.0f;

    const device float* gp = gu + (ulong)slot * 1024u;
    const device float* up = gp + 512u;
    const bfloat g0 = bfloat(gp[base]), g1 = bfloat(gp[base + 1u]);
    const bfloat u0 = bfloat(up[base]), u1 = bfloat(up[base + 1u]);
    float v0 = float(q4_silu_bf16(g0) * u0) * s0;
    float v1 = float(q4_silu_bf16(g1) * u1) * s1;

    { float a = v0; v0 = a + v1; v1 = a - v1; }
    #pragma unroll
    for (uint s = 0u; s < 5u; ++s) {
        const uint d = 1u << s;
        const bool hi = (lane & d) != 0u;
        const float o0 = simd_shuffle_xor(v0, (ushort)d);
        const float o1 = simd_shuffle_xor(v1, (ushort)d);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    threadgroup float tg[512];
    tg[base] = v0;
    tg[base + 1u] = v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float w[8];
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) w[b] = tg[b * 64u + tid];
        float a, b;
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 2u) { a = w[k]; b = w[k + 1u]; w[k] = a + b; w[k + 1u] = a - b; }
        #pragma unroll
        for (uint k = 0u; k < 8u; k += 4u) {
            a = w[k]; b = w[k + 2u]; w[k] = a + b; w[k + 2u] = a - b;
            a = w[k + 1u]; b = w[k + 3u]; w[k + 1u] = a + b; w[k + 3u] = a - b;
        }
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) { a = w[k]; b = w[k + 4u]; w[k] = a + b; w[k + 4u] = a - b; }
        constexpr float INV_S = 1.0f / 22.627416997969522f;
        device half* yp = y + (ulong)slot * 512u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) yp[s * 64u + tid] = (half)(w[s] * INV_S);
    }
}

// ============================================================================
// 13. Certified 4+1 (`Cert4p1`) LM Head Pruning + 1-CB Fused Top-K Sampling
// ============================================================================
// Splits Qwen4 `lm5` tail buckets (`b8..b11`, 231,660 rows = 91.9% of LM head)
// into 4-bit coalesced `hi4` (256 u32/row = 80% DRAM) + 1-bit `lo1` (64 u32/row
// = 20% DRAM) + FP16 Cauchy-Schwarz residual norm `r2_norm` (+0.44 MB).
// Because D = 2048 = 32 lanes x 64 cols/lane, the entire dot product executes
// in ONE pass with ZERO outer `blk` loop and ZERO register spills for T=1..8!

inline uint q4_float_to_ord(float f) {
    if (isnan(f)) f = -INFINITY;
    if (f == 0.0f) f = 0.0f;
    const uint u = as_type<uint>(f);
    const uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// 13a. Compute L2 norms of rotated tail inputs x_rot[n_mats, T, 2048] and zero survivor/overflow counters.
// Grid: (n_mats * T, 1, 1), TG: (256, 1, 1).
kernel void q4_cert4p1_x_norm_f16(
    const device half* x_rot     [[buffer(0)]],
    device float*      x_norm    [[buffer(1)]],
    device uint*       surv_cnt  [[buffer(2)]],
    device uint*       overflow  [[buffer(3)]],
    constant uint*     meta      [[buffer(4)]], // [n_mats, T, seed_cand_cnt]
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg == 0u && tid < 24u) {
        surv_cnt[tid] = (tid == 16u) ? meta[2] : 0u;
        if (tid < 16u) overflow[tid] = 0u;
    }
    const uint total = meta[0] * meta[1];
    if (tg >= total) return;
    const device half4* xp = (const device half4*)(x_rot + (ulong)tg * 2048ul) + tid * 2u;
    const float4 v0 = float4(xp[0]);
    const float4 v1 = float4(xp[1]);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float red[8];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        x_norm[tg] = sqrt(tot);
    }
}

// Bitonic compare within a SIMD group. Ties always favour smaller vocabulary IDs.
inline void q4_rank_exchange(thread float& v, thread uint& id, uint distance, bool take_max) {
    const float other = simd_shuffle_xor(v, ushort(distance));
    const uint other_id = simd_shuffle_xor(id, ushort(distance));
    const bool less = v < other || (v == other && id > other_id);
    if (take_max == less) { v = other; id = other_id; }
}

// One SIMD group sorts two runs and merges them. The caller synchronises the threadgroup.
inline void q4_sort64(threadgroup float* vals, threadgroup uint* ids, uint lane) {
    float a = vals[lane], b = vals[lane + 32u];
    uint ia = ids[lane], ib = ids[lane + 32u];
    #pragma unroll
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        #pragma unroll
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const bool high = ((lane & k) == 0u) == ((lane & j) == 0u);
            q4_rank_exchange(a, ia, j, high);
            q4_rank_exchange(b, ib, j, k == 32u ? !high : high);
        }
    }
    if (a < b || (a == b && ia > ib)) {
        const float v = a; a = b; b = v;
        const uint id = ia; ia = ib; ib = id;
    }
    #pragma unroll
    for (uint j = 16u; j > 0u; j >>= 1u) {
        q4_rank_exchange(a, ia, j, (lane & j) == 0u);
        q4_rank_exchange(b, ib, j, (lane & j) == 0u);
    }
    vals[lane] = a; vals[lane + 32u] = b;
    ids[lane] = ia; ids[lane + 32u] = ib;
}

// 13b. Exact prefix top-K (1 <= K <= 64) over b0..b7 (y0[T, m0] + y1[T, m1]) -> descending (pre_vals, pre_ids) + thresh[T].
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void q4_cert4p1_prefix_topk_f32(
    const device float* y0           [[buffer(0)]], // [T, m0]
    const device float* y1           [[buffer(1)]], // [T, m1]
    const device int*   top_to_vocab [[buffer(2)]], // [m0 + m1]
    device float*       pre_vals     [[buffer(3)]], // [T, 64]
    device uint*        pre_ids      [[buffer(4)]], // [T, 64]
    device float*       thresh       [[buffer(5)]], // [T]
    constant uint*      meta         [[buffer(6)]], // [T, m0, m1, K, map_vocab]
    constant float*     fcfg         [[buffer(7)]], // [temp, top_p, min_p, enable_tighten]
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= meta[0]) return;
    const uint m0 = meta[1];
    const uint m1 = meta[2];
    const uint P = m0 + m1;
    const uint K = min(max(meta[3], 1u), min(64u, P));
    const bool map_v = (meta[4] != 0u);
    const device float* r0 = y0 + (ulong)t * m0;
    const device float* r1 = y1 + (ulong)t * m1;

    threadgroup float tg_v[64];
    threadgroup uint  tg_i[64];

    // Fast path for K == 1 (greedy!)
    if (K == 1u) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = tid; i < P; i += 256u) {
            const float v = (i < m0) ? r0[i] : r1[i - m0];
            const uint id = map_v ? (uint)top_to_vocab[i] : i;
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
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
                if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
            }
            pre_vals[(ulong)t * 64u] = gv;
            pre_ids[(ulong)t * 64u] = gi;
            thresh[t] = gv;
        }
        return;
    }

    // The Kth of 32 disjoint column maxima is a lower bound on the true
    // Kth logit. Collect every tie. Fall back to radix selection on overflow.
    threadgroup uint maxima[256];
    threadgroup uint bound;
    threadgroup atomic_uint tg_cnt;
    uint n_sort = 0u;
    if (K <= 24u) {
        uint peak = 0u;
        for (uint i = tid; i < P; i += 256u) {
            const float v = i < m0 ? r0[i] : r1[i - m0];
            peak = max(peak, q4_float_to_ord(v));
        }
        maxima[tid] = peak;
        if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = maxima[lane];
            #pragma unroll
            for (uint b = 1u; b < 8u; ++b) v = max(v, maxima[b * 32u + lane]);
            #pragma unroll
            for (uint k = 2u; k <= 32u; k <<= 1u) {
                #pragma unroll
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    const uint other = simd_shuffle_xor(v, ushort(j));
                    const bool high = ((lane & k) == 0u) == ((lane & j) == 0u);
                    v = high ? max(v, other) : min(v, other);
                }
            }
            if (lane == K - 1u) bound = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < P; i += 256u) {
            const float v = i < m0 ? r0[i] : r1[i - m0];
            if (q4_float_to_ord(v) >= bound) {
                const uint slot = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (slot < 64u) {
                    tg_v[slot] = v;
                    tg_i[slot] = map_v ? uint(top_to_vocab[i]) : i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n_sort = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup atomic_uint tg_hist[256];
    threadgroup uint tg_sg[8];
    threadgroup uint tg_bin, tg_prefix, tg_rem;
    threadgroup uint tg_sg_min[8];
    threadgroup float tg_tie_val;
    threadgroup uint tg_best_id;
    if (n_sort < K || n_sort > 64u) {
        if (tid == 0u) { tg_prefix = 0u; tg_rem = K; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int pass_idx = 0; pass_idx < 4; ++pass_idx) {
            const uint shift = (uint)(24 - pass_idx * 8);
            const uint mask_hi = (pass_idx == 0) ? 0u : (~0u << (shift + 8u));
            const uint cur_pfx = tg_prefix;
            atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < P; i += 256u) {
                const float v = (i < m0) ? r0[i] : r1[i - m0];
                const uint o = q4_float_to_ord(v);
                if (pass_idx == 0 || (o & mask_hi) == cur_pfx) {
                    atomic_fetch_add_explicit(&tg_hist[(o >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q4_hist_find_kth_desc<256u>(tg_hist, tg_rem, &tg_bin, &tg_rem, tg_sg, tid);
            if (tid == 0u) tg_prefix = cur_pfx | (tg_bin << shift);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint kth_ord = tg_prefix;
        if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Collect all strictly-greater elements (guaranteed < K <= 64)
        for (uint i = tid; i < P; i += 256u) {
            const float v = (i < m0) ? r0[i] : r1[i - m0];
            const uint o = q4_float_to_ord(v);
            if (o > kth_ord) {
                const uint slot = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (slot < 64u) {
                    tg_v[slot] = v;
                    tg_i[slot] = map_v ? (uint)top_to_vocab[i] : i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fill remaining K - n_gt slots from elements with ord == kth_ord using smallest ID tie-breaking!
        const uint n_gt = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
        const uint need = (n_gt < K) ? (K - n_gt) : 0u;
        uint prev_min_id = 0u;
        bool has_prev = false;
        for (uint r = 0u; r < need; ++r) {
            uint my_id = 0xFFFFFFFFu;
            float my_v = -INFINITY;
            for (uint i = tid; i < P; i += 256u) {
                const float v = (i < m0) ? r0[i] : r1[i - m0];
                if (q4_float_to_ord(v) == kth_ord) {
                    const uint id = map_v ? (uint)top_to_vocab[i] : i;
                    if ((!has_prev || id > prev_min_id) && id < my_id) {
                        my_id = id;
                        my_v = v;
                    }
                }
            }
            const uint sm_id = simd_min(my_id);
            if (lane == 0u) tg_sg_min[sg] = sm_id;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint best = tg_sg_min[0];
                #pragma unroll
                for (uint s = 1u; s < 8u; ++s) best = min(best, tg_sg_min[s]);
                tg_best_id = best;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chosen_id = tg_best_id;
            if (my_id == chosen_id && chosen_id != 0xFFFFFFFFu) tg_tie_val = my_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                tg_v[n_gt + r] = tg_tie_val;
                tg_i[n_gt + r] = chosen_id;
            }
            prev_min_id = chosen_id;
            has_prev = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        n_sort = K;
    }
    if (tid < 64u && tid >= n_sort) {
        tg_v[tid] = -INFINITY;
        tg_i[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) q4_sort64(tg_v, tg_i, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < K) {
        pre_vals[(ulong)t * 64u + tid] = tg_v[tid];
        pre_ids[(ulong)t * 64u + tid] = tg_i[tid];
    }
    if (tid == 0u) {
        float th = tg_v[K - 1u];
        // Propose a tighter cut from the prefix. The final target merge checks
        // it again because a new tail winner can change the top-p boundary.
        if (fcfg[3] > 0.5f && K > 1u) {
            const float temp = fcfg[0];
            const float top_p = fcfg[1];
            const float min_p = fcfg[2];
            if (temp > 0.0f) {
                const float v0 = tg_v[0];
                const float inv_t = 1.0f / temp;
                if (top_p > 0.0f && top_p < 1.0f) {
                    float e_arr[64];
                    float z_pre = 0.0f;
                    for (uint i = 0u; i < K; ++i) {
                        const float ei = metal::precise::exp((tg_v[i] - v0) * inv_t);
                        e_arr[i] = ei;
                        z_pre += ei;
                    }
                    float s_prev = 0.0f;
                    for (uint m = 1u; m < K; ++m) {
                        const float s_before_last = s_prev;
                        s_prev += e_arr[m - 1u];
                        const float z_max = s_prev + (float)(K - m) * e_arr[m];
                        if (s_before_last <= (top_p - 1e-4f) * z_pre && s_prev > (top_p + 1e-4f) * z_max) {
                            th = max(th, tg_v[m]);
                            break;
                        }
                    }
                }
                if (min_p > 0.0f) {
                    th = max(th, v0 + temp * metal::precise::log(min_p) - 1e-3f);
                }
            }
        }
        thresh[t] = th;
    }
}

// 13c. Certified 4+1 Stage-1 Filter (`hi4` ONLY, 256-entry half2 2-nibble LUT -> half the SRAM loads!).
// Grid: (ceil(m_sub / (8 * RPS)), 1, 1), TG: (256, 1, 1) -> 8 SGs x RPS rows/SG.
template <uint TT, uint RPS>
inline void impl_q4_cert4p1_filter(
    const device half*     x_rot,
    const device float*    x_norm,
    const device uint*     hi4,
    const device half*     scales,
    const device half*     r2_norm,
    const device half*     lut32,
    const device uint*     mat_ends,
    const device float*    thresh,
    device uint2*          cand_list,
    device atomic_uint*    surv_cnt, // [16] = cand_cnt
    device atomic_uint*    overflow, // [0..15]
    constant uint*         meta,     // [m_sub, n_mats, cand_cap, 0]
    uint tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half2*     tg_mid2,
    threadgroup float*     tg_th
) {
    const uint m_sub = meta[0];
    const uint n_mats = meta[1];
    const uint cand_cap = meta[2];
    const uint t_off = meta[3] & 0xFFu;
    const uint T_tot = ((meta[3] >> 8u) != 0u) ? (meta[3] >> 8u) : TT;
    {
        const uint lo = tid & 15u;
        const uint hi = tid >> 4u;
        const half m_lo = (half)(0.5f * ((float)lut32[lo * 2u] + (float)lut32[lo * 2u + 1u]));
        const half m_hi = (half)(0.5f * ((float)lut32[hi * 2u] + (float)lut32[hi * 2u + 1u]));
        tg_mid2[tid] = half2(m_lo, m_hi);
    }
    if (tid < TT) tg_th[tid] = thresh[t_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = (tg * 8u + sg) * RPS;
    if (r0 >= m_sub) return;

    uint mi0 = 0u;
    while (mi0 + 1u < n_mats && r0 >= mat_ends[mi0]) mi0++;
    const bool same_mat = (mi0 + 1u >= n_mats) || ((r0 + RPS - 1u) < mat_ends[mi0]);

    if (same_mat) {
        float acc[RPS][TT];
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) acc[r][t] = 0.0f;
        }

        const ulong x_mat_base = ((ulong)mi0 * T_tot + t_off) * 2048ul;
        for (uint k = 0u; k < 8u; ++k) {
            const uint wi = k * 32u + lane;
            const ulong x_col = (ulong)wi * 8ul;
            if constexpr (TT <= 3u) {
                half4 x0[TT];
                half4 x1[TT];
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device half4* xp = (const device half4*)(x_rot + x_mat_base + (ulong)t * 2048ul + x_col);
                    x0[t] = xp[0];
                    x1[t] = xp[1];
                }
                #pragma unroll
                for (uint r = 0u; r < RPS; ++r) {
                    const uint row = min(r0 + r, m_sub - 1u);
                    const uint h = hi4[(ulong)row * 256ul + wi];
                    const half4 m0 = half4(tg_mid2[h & 255u], tg_mid2[(h >> 8u) & 255u]);
                    const half4 m1 = half4(tg_mid2[(h >> 16u) & 255u], tg_mid2[h >> 24u]);
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) {
                        acc[r][t] += dot(float4(x0[t]), float4(m0)) + dot(float4(x1[t]), float4(m1));
                    }
                }
            } else {
                for (uint r = 0u; r < RPS; ++r) {
                    const uint row = min(r0 + r, m_sub - 1u);
                    const uint h = hi4[(ulong)row * 256ul + wi];
                    const half4 m0 = half4(tg_mid2[h & 255u], tg_mid2[(h >> 8u) & 255u]);
                    const half4 m1 = half4(tg_mid2[(h >> 16u) & 255u], tg_mid2[h >> 24u]);
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) {
                        const device half4* xp = (const device half4*)(x_rot + x_mat_base + (ulong)t * 2048ul + x_col);
                        acc[r][t] += dot(float4(xp[0]), float4(m0)) + dot(float4(xp[1]), float4(m1));
                    }
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            const uint row = r0 + r;
            if (row >= m_sub) break;
            const float sc = (float)scales[row];
            const float r2 = (float)r2_norm[row];
            uint surv_mask = 0u;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float y_hat = simd_sum(acc[r][t]) * sc;
                if (lane == 0u) {
                    const float ub = fma(r2, x_norm[mi0 * T_tot + t_off + t], y_hat) + 5e-3f;
                    if (ub >= tg_th[t]) surv_mask |= (1u << (t_off + t));
                }
            }
            if (lane == 0u && surv_mask != 0u) {
                const uint slot = atomic_fetch_add_explicit(&surv_cnt[16], 1u, memory_order_relaxed);
                if (slot < cand_cap) {
                    cand_list[slot] = uint2(row, surv_mask | (mi0 << 16u));
                } else {
                    atomic_store_explicit(&overflow[0], 1u, memory_order_relaxed);
                }
            }
        }
        return;
    }

    // Rare boundary fallback when a bucket boundary falls inside [r0, r0 + RPS)
    uint mi = mi0;
    for (uint r = 0u; r < RPS; ++r) {
        const uint row = r0 + r;
        if (row >= m_sub) break;
        while (mi + 1u < n_mats && row >= mat_ends[mi]) mi++;
        float acc[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;
        const ulong x_mat_base = ((ulong)mi * T_tot + t_off) * 2048ul;
        for (uint k = 0u; k < 8u; ++k) {
            const uint wi = k * 32u + lane;
            const uint h = hi4[(ulong)row * 256ul + wi];
            const half4 m0 = half4(tg_mid2[h & 255u], tg_mid2[(h >> 8u) & 255u]);
            const half4 m1 = half4(tg_mid2[(h >> 16u) & 255u], tg_mid2[h >> 24u]);
            const ulong x_col = (ulong)wi * 8ul;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* xp = (const device half4*)(x_rot + x_mat_base + (ulong)t * 2048ul + x_col);
                acc[t] += dot(float4(xp[0]), float4(m0)) + dot(float4(xp[1]), float4(m1));
            }
        }
        const float sc = (float)scales[row];
        const float r2 = (float)r2_norm[row];
        uint surv_mask = 0u;
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float y_hat = simd_sum(acc[t]) * sc;
            if (lane == 0u) {
                const float ub = fma(r2, x_norm[mi * T_tot + t_off + t], y_hat) + 5e-3f;
                if (ub >= tg_th[t]) surv_mask |= (1u << (t_off + t));
            }
        }
        if (lane == 0u && surv_mask != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_cnt[16], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(row, surv_mask | (mi << 16u));
            } else {
                atomic_store_explicit(&overflow[0], 1u, memory_order_relaxed);
            }
        }
    }
}

#define DEF_CERT4P1_FILTER(TT, RPS) \
kernel void q4_cert4p1_filter_t##TT##_f32( \
    const device half* x_rot [[buffer(0)]], const device float* x_norm [[buffer(1)]], \
    const device uint* hi4 [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* r2_norm [[buffer(4)]], const device half* lut32 [[buffer(5)]], \
    const device uint* mat_ends [[buffer(6)]], const device float* thresh [[buffer(7)]], \
    device uint2* cand_list [[buffer(8)]], device atomic_uint* surv_cnt [[buffer(9)]], \
    device atomic_uint* overflow [[buffer(10)]], constant uint* meta [[buffer(11)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half2 tg_mid2[256]; \
    threadgroup float tg_th[8]; \
    impl_q4_cert4p1_filter<TT, RPS>(x_rot, x_norm, hi4, scales, r2_norm, lut32, mat_ends, thresh, cand_list, surv_cnt, overflow, meta, tg, tid, sg, lane, tg_mid2, tg_th); \
}

DEF_CERT4P1_FILTER(1, 4)
DEF_CERT4P1_FILTER(2, 4)
DEF_CERT4P1_FILTER(3, 4)
DEF_CERT4P1_FILTER(4, 2)
DEF_CERT4P1_FILTER(5, 2)
DEF_CERT4P1_FILTER(6, 2)
DEF_CERT4P1_FILTER(7, 2)
DEF_CERT4P1_FILTER(8, 2)

#if __METAL_VERSION__ >= 400
// 13c-1a. Metal 4 Double-Buffered NAX `BN=32, BK=64` Certified 4+1 Stage-1 Filter (`BM=8` or `BM=16`).
// 4 threads/row = 128 threads/TG, coalesced uint2 hi4 loads overlapped with NAX matmul2d, 1 barrier/K-step!
// Grid: (ceil(m_sub / 32), 1, 1), TG: (128, 1, 1). Requires internal `mat_ends` bucket boundaries 32-aligned.
template <int BM>
inline void impl_q4_nax_cert4p1_filter_bn32(
    const device half*     x_rot,
    const device float*    x_norm,
    const device uint*     hi4,
    const device half*     scales,
    const device half*     r2_norm,
    const device half*     lut32,
    const device uint*     mat_ends,
    const device float*    thresh,
    device uint2*          cand_list,
    device atomic_uint*    surv_cnt,
    device atomic_uint*    overflow,
    constant uint*         meta, // [m_sub, n_mats, cand_cap, T]
    uint                   tg_id,
    uint                   tid,
    threadgroup half       tg_w[2u][32u * 64u],
    threadgroup half       tg_x[2u][BM * 64u],
    threadgroup half2*     tg_mid2,
    threadgroup float*     tg_th,
    threadgroup float*     tg_xn,
    threadgroup float*     tg_sc,
    threadgroup float*     tg_r2,
    threadgroup atomic_uint* tg_surv
) {
    const uint m_sub = meta[0];
    const uint n_mats = meta[1];
    const uint cand_cap = meta[2];
    const uint T = meta[3];
    const uint m0 = tg_id * 32u;
    if (m0 >= m_sub || T == 0u) return;

    uint mi = 0u;
    while (mi + 1u < n_mats && m0 >= mat_ends[mi]) ++mi;

    for (uint b = tid; b < 256u; b += 128u) {
        const uint lo = b & 15u;
        const uint hi = b >> 4u;
        const half m_lo = (half)(0.5f * ((float)lut32[lo * 2u] + (float)lut32[lo * 2u + 1u]));
        const half m_hi = (half)(0.5f * ((float)lut32[hi * 2u] + (float)lut32[hi * 2u + 1u]));
        tg_mid2[b] = half2(m_lo, m_hi);
    }
    if (tid < T) {
        tg_th[tid] = thresh[tid];
        tg_xn[tid] = x_norm[mi * T + tid];
    }
    if (tid < 32u) {
        const uint r_cl = min(m0 + tid, m_sub - 1u);
        tg_sc[tid] = (float)scales[r_cl];
        tg_r2[tid] = (float)r2_norm[r_cl];
        atomic_store_explicit(&tg_surv[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using tg_x_ext_t = extents<int, 32, BM>;
    using tg_w_ext_t = extents<int, 32, 32>;
    using str_t      = array<int64_t, 2>;
    using tg_x_t     = tensor<threadgroup half, tg_x_ext_t, tensor_inline>;
    using tg_w_t     = tensor<threadgroup half, tg_w_ext_t, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<tg_x_t, tg_w_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    const ulong x_mat_base = (ulong)mi * T * 2048ul;
    const uint x_t0     = tid >> 4u;        // 0..7
    const uint x_c4     = (tid & 15u) * 4u; // 0..60 step 4
    const bool valid_x0 = (x_t0 < T);
    const bool valid_x1 = (BM == 16) && ((x_t0 + 8u) < T);

    const uint local_row = tid >> 2u;       // 0..31
    const uint q_c       = tid & 3u;        // 0..3 (x16 cols = 1 uint2)
    const uint row_idx   = m0 + local_row;
    const bool valid_r   = (row_idx < m_sub);
    const device uint2* row_hi4 = valid_r
        ? ((const device uint2*)(hi4 + (ulong)row_idx * 256ul) + q_c)
        : (const device uint2*)hi4;

    auto unpack_hi4 = [&](uint2 hw, threadgroup half4* wd) {
        wd[0] = half4(tg_mid2[hw.x & 255u],          tg_mid2[(hw.x >> 8u) & 255u]);
        wd[1] = half4(tg_mid2[(hw.x >> 16u) & 255u], tg_mid2[hw.x >> 24u]);
        wd[2] = half4(tg_mid2[hw.y & 255u],          tg_mid2[(hw.y >> 8u) & 255u]);
        wd[3] = half4(tg_mid2[(hw.y >> 16u) & 255u], tg_mid2[hw.y >> 24u]);
    };

    // Prologue: load K-group 0 into buffer 0
    {
        *(threadgroup half4*)(tg_x[0] + x_t0 * 64u + x_c4) = valid_x0
            ? *(const device half4*)(x_rot + x_mat_base + (ulong)x_t0 * 2048ul + x_c4)
            : half4(0.0h);
        if constexpr (BM == 16) {
            *(threadgroup half4*)(tg_x[0] + (x_t0 + 8u) * 64u + x_c4) = valid_x1
                ? *(const device half4*)(x_rot + x_mat_base + (ulong)(x_t0 + 8u) * 2048ul + x_c4)
                : half4(0.0h);
        }
        threadgroup half4* wd = (threadgroup half4*)(tg_w[0] + local_row * 64u + q_c * 16u);
        if (valid_r) {
            unpack_hi4(row_hi4[0], wd);
        } else {
            wd[0] = half4(0.0h); wd[1] = half4(0.0h); wd[2] = half4(0.0h); wd[3] = half4(0.0h);
        }
    }

    uint cur = 0u;
    for (uint g = 1u; g < 32u; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nxt = cur ^ 1u;
        const ulong k_off = (ulong)g * 64ul;
        const half4 xv0 = valid_x0
            ? *(const device half4*)(x_rot + x_mat_base + (ulong)x_t0 * 2048ul + k_off + x_c4)
            : half4(0.0h);
        half4 xv1 = half4(0.0h);
        if constexpr (BM == 16) {
            if (valid_x1) xv1 = *(const device half4*)(x_rot + x_mat_base + (ulong)(x_t0 + 8u) * 2048ul + k_off + x_c4);
        }
        const uint2 hw = valid_r ? row_hi4[g * 4u] : uint2(0u);

        tg_x_t tX0(tg_x[cur],      tg_x_ext_t(), str_t{1, 64});
        tg_x_t tX1(tg_x[cur] + 32, tg_x_ext_t(), str_t{1, 64});
        tg_w_t tW0(tg_w[cur],      tg_w_ext_t(), str_t{1, 64});
        tg_w_t tW1(tg_w[cur] + 32, tg_w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);

        *(threadgroup half4*)(tg_x[nxt] + x_t0 * 64u + x_c4) = xv0;
        if constexpr (BM == 16) {
            *(threadgroup half4*)(tg_x[nxt] + (x_t0 + 8u) * 64u + x_c4) = xv1;
        }
        threadgroup half4* wd = (threadgroup half4*)(tg_w[nxt] + local_row * 64u + q_c * 16u);
        if (valid_r) {
            unpack_hi4(hw, wd);
        } else {
            wd[0] = half4(0.0h); wd[1] = half4(0.0h); wd[2] = half4(0.0h); wd[3] = half4(0.0h);
        }
        cur = nxt;
    }

    // Epilogue: final K-group 31
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        tg_x_t tX0(tg_x[cur],      tg_x_ext_t(), str_t{1, 64});
        tg_x_t tX1(tg_x[cur] + 32, tg_x_ext_t(), str_t{1, 64});
        tg_w_t tW0(tg_w[cur],      tg_w_ext_t(), str_t{1, 64});
        tg_w_t tW1(tg_w[cur] + 32, tg_w_ext_t(), str_t{1, 64});
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
    }

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint col = (uint)idx[0];
            const uint tok = (uint)idx[1];
            if (tok < T && (m0 + col) < m_sub) {
                const float y_hat = D[i] * tg_sc[col];
                const float ub = fma(tg_r2[col], tg_xn[tok], y_hat) + 1e-2f;
                if (ub >= tg_th[tok]) {
                    atomic_fetch_or_explicit(&tg_surv[col], 1u << tok, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u && (m0 + tid) < m_sub) {
        const uint surv = atomic_load_explicit(&tg_surv[tid], memory_order_relaxed);
        if (surv != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_cnt[16], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(m0 + tid, surv | (mi << 16u));
            } else {
                atomic_store_explicit(&overflow[0], 1u, memory_order_relaxed);
            }
        }
    }
}

kernel void q4_nax8_cert4p1_filter_bn32_f32(
    const device half*     x_rot     [[buffer(0)]],
    const device float*    x_norm    [[buffer(1)]],
    const device uint*     hi4       [[buffer(2)]],
    const device half*     scales    [[buffer(3)]],
    const device half*     r2_norm   [[buffer(4)]],
    const device half*     lut32     [[buffer(5)]],
    const device uint*     mat_ends  [[buffer(6)]],
    const device float*    thresh    [[buffer(7)]],
    device uint2*          cand_list [[buffer(8)]],
    device atomic_uint*    surv_cnt  [[buffer(9)]],
    device atomic_uint*    overflow  [[buffer(10)]],
    constant uint*         meta      [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    threadgroup half        tg_w[2u][32u * 64u];
    threadgroup half        tg_x[2u][8u * 64u];
    threadgroup half2       tg_mid2[256];
    threadgroup float       tg_th[16];
    threadgroup float       tg_xn[16];
    threadgroup float       tg_sc[32];
    threadgroup float       tg_r2[32];
    threadgroup atomic_uint tg_surv[32];
    impl_q4_nax_cert4p1_filter_bn32<8>(
        x_rot, x_norm, hi4, scales, r2_norm, lut32, mat_ends, thresh,
        cand_list, surv_cnt, overflow, meta, tg_id, tid,
        tg_w, tg_x, tg_mid2, tg_th, tg_xn, tg_sc, tg_r2, tg_surv
    );
}

kernel void q4_nax16_cert4p1_filter_bn32_f32(
    const device half*     x_rot     [[buffer(0)]],
    const device float*    x_norm    [[buffer(1)]],
    const device uint*     hi4       [[buffer(2)]],
    const device half*     scales    [[buffer(3)]],
    const device half*     r2_norm   [[buffer(4)]],
    const device half*     lut32     [[buffer(5)]],
    const device uint*     mat_ends  [[buffer(6)]],
    const device float*    thresh    [[buffer(7)]],
    device uint2*          cand_list [[buffer(8)]],
    device atomic_uint*    surv_cnt  [[buffer(9)]],
    device atomic_uint*    overflow  [[buffer(10)]],
    constant uint*         meta      [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    threadgroup half        tg_w[2u][32u * 64u];
    threadgroup half        tg_x[2u][16u * 64u];
    threadgroup half2       tg_mid2[256];
    threadgroup float       tg_th[16];
    threadgroup float       tg_xn[16];
    threadgroup float       tg_sc[32];
    threadgroup float       tg_r2[32];
    threadgroup atomic_uint tg_surv[32];
    impl_q4_nax_cert4p1_filter_bn32<16>(
        x_rot, x_norm, hi4, scales, r2_norm, lut32, mat_ends, thresh,
        cand_list, surv_cnt, overflow, meta, tg_id, tid,
        tg_w, tg_x, tg_mid2, tg_th, tg_xn, tg_sc, tg_r2, tg_surv
    );
}
#endif

// 13c-1b. Fast 2-Stage Coarse Partial-K hi4 Filter for MTP DraftHead (T=1..4, 65K draft vocab ONLY).
// Scans ONLY the first `n_u32` uint32s/row (64 -> K=512 = 4x less DRAM; 128 -> K=1024 = 2x less DRAM)
// in Hadamard space and hands survivors to exact 5-bit `q4_cert4p1_refine_f32`!
template <uint TT, uint RPS>
inline void impl_q4_mtp_cert4p1_coarse_filter(
    const device half*     x_rot,
    const device float*    x_norm,
    const device uint*     hi4,
    const device half*     scales,
    const device half*     lut32,
    const device uint*     mat_ends,
    const device float*    thresh,
    device uint2*          cand_list,
    device atomic_uint*    surv_cnt,
    device atomic_uint*    overflow,
    constant uint*         meta,     // [m_sub, n_mats, cand_cap, n_k_steps (2=512, 4=1024)]
    constant float*        fmeta,    // [scale_k, sig_fac, 0, 0]
    uint tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half2*     tg_mid2,
    threadgroup float*     tg_th
) {
    {
        const uint lo = tid & 15u;
        const uint hi = tid >> 4u;
        const half m_lo = (half)(0.5f * ((float)lut32[lo * 2u] + (float)lut32[lo * 2u + 1u]));
        const half m_hi = (half)(0.5f * ((float)lut32[hi * 2u] + (float)lut32[hi * 2u + 1u]));
        tg_mid2[tid] = half2(m_lo, m_hi);
    }
    if (tid < TT) tg_th[tid] = thresh[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_sub = meta[0];
    const uint n_mats = meta[1];
    const uint cand_cap = meta[2];
    const uint n_k = meta[3]; // 2 (K=512) or 4 (K=1024)
    const float scale_k = fmeta[0];
    const float sig_fac = fmeta[1];
    const uint r0 = (tg * 8u + sg) * RPS;
    if (r0 >= m_sub) return;

    uint mi0 = 0u;
    while (mi0 + 1u < n_mats && r0 >= mat_ends[mi0]) mi0++;
    const ulong x_mat_base = (ulong)mi0 * TT * 2048ul;

    float acc[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[r][t] = 0.0f;
    }

    for (uint k = 0u; k < n_k; ++k) {
        const uint wi = k * 32u + lane;
        const ulong x_col = (ulong)wi * 8ul;
        half4 x0[TT];
        half4 x1[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device half4* xp = (const device half4*)(x_rot + x_mat_base + (ulong)t * 2048ul + x_col);
            x0[t] = xp[0];
            x1[t] = xp[1];
        }
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            const uint row = min(r0 + r, m_sub - 1u);
            const uint h = hi4[(ulong)row * 256ul + wi];
            const half4 m0 = half4(tg_mid2[h & 255u], tg_mid2[(h >> 8u) & 255u]);
            const half4 m1 = half4(tg_mid2[(h >> 16u) & 255u], tg_mid2[h >> 24u]);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const half4 p = fma(x1[t], m1, x0[t] * m0);
                acc[r][t] += ((float)p.x + (float)p.y) + ((float)p.z + (float)p.w);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        const uint row = r0 + r;
        if (row >= m_sub) break;
        const float sc = (float)scales[row];
        uint surv_mask = 0u;
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float y_est = simd_sum(acc[r][t]) * sc * scale_k;
            if (lane == 0u) {
                const float ub = fma(sc * sig_fac, x_norm[mi0 * TT + t], y_est);
                if (ub >= tg_th[t]) surv_mask |= (1u << t);
            }
        }
        if (lane == 0u && surv_mask != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_cnt[16], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(row, surv_mask | (mi0 << 16u));
            } else {
                atomic_store_explicit(&overflow[0], 1u, memory_order_relaxed);
            }
        }
    }
}

#define DEF_MTP_COARSE_FILTER(TT, RPS) \
kernel void q4_mtp_cert4p1_coarse_filter_t##TT##_f32( \
    const device half* x_rot [[buffer(0)]], const device float* x_norm [[buffer(1)]], \
    const device uint* hi4 [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* lut32 [[buffer(4)]], const device uint* mat_ends [[buffer(5)]], \
    const device float* thresh [[buffer(6)]], device uint2* cand_list [[buffer(7)]], \
    device atomic_uint* surv_cnt [[buffer(8)]], device atomic_uint* overflow [[buffer(9)]], \
    constant uint* meta [[buffer(10)]], constant float* fmeta [[buffer(11)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half2 tg_mid2[256]; \
    threadgroup float tg_th[4]; \
    impl_q4_mtp_cert4p1_coarse_filter<TT, RPS>(x_rot, x_norm, hi4, scales, lut32, mat_ends, thresh, cand_list, surv_cnt, overflow, meta, fmeta, tg, tid, sg, lane, tg_mid2, tg_th); \
}

DEF_MTP_COARSE_FILTER(1, 4)
DEF_MTP_COARSE_FILTER(2, 4)
DEF_MTP_COARSE_FILTER(3, 2)
DEF_MTP_COARSE_FILTER(4, 2)

// 13c-2. Build indirect dispatch arguments for q4_cert4p1_refine_f32 (0 TGs when 0 candidates!).
// Grid: (1, 1, 1), TG: (1, 1, 1).
kernel void q4_cert4p1_prep_refine(
    device uint*   surv_cnt [[buffer(0)]], // [16] = cand_cnt; writes indirect args at [20..22]
    constant uint* meta     [[buffer(1)]]  // [cand_cap]
) {
    const uint c = min(surv_cnt[16], meta[0]);
    surv_cnt[20] = (c + 3u) / 4u;
    surv_cnt[21] = 1u;
    surv_cnt[22] = 1u;
}

// Both head paths visit word 32*k + lane. Keep products and reductions
// in FP32 so a retry cannot change top-k or the inclusive top-p boundary.
inline half4 q4_cert_decode4(threadgroup const half* lut, uint h, uint lb) {
    return half4(
        lut[((h & 15u) << 1u) | (lb & 1u)],
        lut[(((h >> 4u) & 15u) << 1u) | ((lb >> 1u) & 1u)],
        lut[(((h >> 8u) & 15u) << 1u) | ((lb >> 2u) & 1u)],
        lut[(((h >> 12u) & 15u) << 1u) | ((lb >> 3u) & 1u)]
    );
}

inline float q4_cert_acc8(float acc, half4 x0, half4 x1, half4 w0, half4 w1) {
    #pragma clang fp reassociate(off)
    const float4 p = fma(float4(x1), float4(w1), float4(x0) * float4(w0));
    return acc + ((p.x + p.y) + (p.z + p.w));
}

// 13c-3. Certified 4+1 Stage-2 Exact 5-Bit Refinement (runs ONLY on surviving candidates!).
// Indirect Grid: (ceil(cand_cnt / 4), 1, 1), TG: (128, 1, 1) -> 4 SGs, 1 candidate row/SG.
kernel void q4_cert4p1_refine_f32(
    const device half*  x_rot         [[buffer(0)]],
    const device uint*  hi4           [[buffer(1)]],
    const device uint*  lo1           [[buffer(2)]],
    const device half*  scales        [[buffer(3)]],
    const device half*  lut32         [[buffer(4)]],
    const device int*   tail_to_vocab [[buffer(5)]],
    const device float* thresh        [[buffer(6)]],
    const device uint2* cand_list     [[buffer(7)]],
    device float*       surv_vals     [[buffer(8)]],
    device uint*        surv_ids      [[buffer(9)]],
    device atomic_uint* surv_cnt      [[buffer(10)]],
    device atomic_uint* overflow      [[buffer(11)]],
    constant uint*      meta          [[buffer(12)]], // [T, cand_cap, prefix_m, map_vocab]
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half  tg_lut[32];
    threadgroup float tg_th[16];
    const uint T = meta[0];
    if (tid < 32u) tg_lut[tid] = lut32[tid];
    if (tid < T) tg_th[tid] = thresh[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_tot = min(atomic_load_explicit(&surv_cnt[16], memory_order_relaxed), meta[1]);
    const uint c_idx = tg * 4u + sg;
    if (c_idx >= c_tot) return;

    const uint2 entry = cand_list[c_idx];
    const uint row = entry.x;
    const uint surv_mask = entry.y & 0xFFFFu;
    const uint mi = entry.y >> 16u;
    const uint prefix_m = meta[2];
    const bool map_v = (meta[3] != 0u);

    const float sc = (float)scales[row];
    const uint out_id = map_v ? (uint)tail_to_vocab[row] : (prefix_m + row);
    const device uint* hp = hi4 + (ulong)row * 256ul;
    const device uint* lp = lo1 + (ulong)row * 64ul;
    for (uint mask = surv_mask; mask != 0u; mask &= mask - 1u) {
        const uint t = ctz(mask);
        const device half4* xb = (const device half4*)(x_rot + ((ulong)mi * T + t) * 2048ul);
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint wi = k * 32u + lane;
            const uint h = hp[wi];
            const uint lb = lp[wi >> 2u] >> ((wi & 3u) * 8u);
            const half4 w0 = q4_cert_decode4(tg_lut, h, lb);
            const half4 w1 = q4_cert_decode4(tg_lut, h >> 16u, lb >> 4u);
            acc = q4_cert_acc8(acc, xb[2u * wi], xb[2u * wi + 1u], w0, w1);
        }
        const float y_ex = simd_sum(acc) * sc;
        if (lane == 0u && y_ex >= tg_th[t]) {
            const uint slot = atomic_fetch_add_explicit(&surv_cnt[t], 1u, memory_order_relaxed);
            if (slot < 2048u) {
                surv_vals[(ulong)t * 2048ul + slot] = y_ex;
                surv_ids[(ulong)t * 2048ul + slot] = out_id;
            } else {
                atomic_store_explicit(&overflow[t], 1u, memory_order_relaxed);
            }
        }
    }
}

// 13d. Exact Full 5-Bit Tail GEMM (direct scatter into b_logits OR contiguous write for draft!).
// Grid: (ceil(m_sub / 16), 1, 1), TG: (256, 1, 1) -> 8 SGs x 2 rows/SG, coalesced stride-32 loads!
template <uint TT>
inline void impl_q4_cert4p1_full(
    const device half* x_rot,
    const device uint* hi4,
    const device uint* lo1,
    const device half* scales,
    const device half* lut32,
    const device uint* mat_ends,
    const device int*  tail_to_vocab,
    device float*      y_out,
    constant uint*     meta, // [m_sub, n_mats, out_stride, out_col_off, scatter_vocab]
    uint tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half*  tg_lut
) {
    if (tid < 32u) tg_lut[tid] = lut32[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_sub = meta[0];
    const uint n_mats = meta[1];
    const uint out_stride = meta[2];
    const uint out_col_off = meta[3];
    const bool scatter_v = (meta[4] != 0u);
    const uint r0 = (tg * 8u + sg) * 2u;
    if (r0 >= m_sub) return;

    uint mi0 = 0u;
    while (mi0 + 1u < n_mats && r0 >= mat_ends[mi0]) mi0++;
    const bool has1 = (r0 + 1u < m_sub);
    const bool same_mat = !has1 || (mi0 + 1u >= n_mats) || ((r0 + 1u) < mat_ends[mi0]);

    if (same_mat) {
        float acc0[TT];
        float acc1[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        const ulong x_mat_base = (ulong)mi0 * TT * 2048ul;
        const uint r1 = has1 ? (r0 + 1u) : r0;

        for (uint k = 0u; k < 8u; ++k) {
            const uint wi = k * 32u + lane;
            const ulong x_col = (ulong)wi * 8ul;
            half4 x0[TT];
            half4 x1[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* xp = (const device half4*)(x_rot + x_mat_base + (ulong)t * 2048ul + x_col);
                x0[t] = xp[0];
                x1[t] = xp[1];
            }
            const uint h0 = hi4[(ulong)r0 * 256ul + wi];
            const uint lb0 = (lo1[(ulong)r0 * 64ul + (wi >> 2u)] >> ((wi & 3u) * 8u)) & 255u;
            const half4 w0a = q4_cert_decode4(tg_lut, h0, lb0);
            const half4 w0b = q4_cert_decode4(tg_lut, h0 >> 16u, lb0 >> 4u);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                acc0[t] = q4_cert_acc8(acc0[t], x0[t], x1[t], w0a, w0b);
            }
            if (has1) {
                const uint h1 = hi4[(ulong)r1 * 256ul + wi];
                const uint lb1 = (lo1[(ulong)r1 * 64ul + (wi >> 2u)] >> ((wi & 3u) * 8u)) & 255u;
                const half4 w1a = q4_cert_decode4(tg_lut, h1, lb1);
                const half4 w1b = q4_cert_decode4(tg_lut, h1 >> 16u, lb1 >> 4u);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    acc1[t] = q4_cert_acc8(acc1[t], x0[t], x1[t], w1a, w1b);
                }
            }
        }
        const float sc0 = (float)scales[r0];
        const uint dst0 = scatter_v ? (uint)tail_to_vocab[r0] : (out_col_off + r0);
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float res = simd_sum(acc0[t]) * sc0;
            if (lane == 0u) y_out[(ulong)t * out_stride + dst0] = res;
        }
        if (has1) {
            const float sc1 = (float)scales[r1];
            const uint dst1 = scatter_v ? (uint)tail_to_vocab[r1] : (out_col_off + r1);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const float res = simd_sum(acc1[t]) * sc1;
                if (lane == 0u) y_out[(ulong)t * out_stride + dst1] = res;
            }
        }
        return;
    }

    uint mi = mi0;
    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint row = r0 + rr;
        if (row >= m_sub) break;
        while (mi + 1u < n_mats && row >= mat_ends[mi]) mi++;
        float acc[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;
        const ulong x_mat_base = (ulong)mi * TT * 2048ul;
        for (uint k = 0u; k < 8u; ++k) {
            const uint wi = k * 32u + lane;
            const uint h = hi4[(ulong)row * 256ul + wi];
            const uint lb = (lo1[(ulong)row * 64ul + (wi >> 2u)] >> ((wi & 3u) * 8u)) & 255u;
            const half4 wa = q4_cert_decode4(tg_lut, h, lb);
            const half4 wb = q4_cert_decode4(tg_lut, h >> 16u, lb >> 4u);
            const ulong x_col = (ulong)wi * 8ul;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device half4* xp = (const device half4*)(x_rot + x_mat_base + (ulong)t * 2048ul + x_col);
                acc[t] = q4_cert_acc8(acc[t], xp[0], xp[1], wa, wb);
            }
        }
        const float sc = (float)scales[row];
        const uint dst = scatter_v ? (uint)tail_to_vocab[row] : (out_col_off + row);
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float res = simd_sum(acc[t]) * sc;
            if (lane == 0u) y_out[(ulong)t * out_stride + dst] = res;
        }
    }
}

#define DEF_CERT4P1_FULL(TT) \
kernel void q4_cert4p1_full_t##TT##_f32( \
    const device half* x_rot [[buffer(0)]], const device uint* hi4 [[buffer(1)]], \
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* lut32 [[buffer(4)]], const device uint* mat_ends [[buffer(5)]], \
    const device int* tail_to_vocab [[buffer(6)]], device float* y_out [[buffer(7)]], \
    constant uint* meta [[buffer(8)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_lut[32]; \
    impl_q4_cert4p1_full<TT>(x_rot, hi4, lo1, scales, lut32, mat_ends, tail_to_vocab, y_out, meta, tg, tid, sg, lane, tg_lut); \
}

DEF_CERT4P1_FULL(1)
DEF_CERT4P1_FULL(2)
DEF_CERT4P1_FULL(3)
DEF_CERT4P1_FULL(4)
DEF_CERT4P1_FULL(5)
DEF_CERT4P1_FULL(6)
DEF_CERT4P1_FULL(7)
DEF_CERT4P1_FULL(8)

// 13e. Prefix Scatter / Concat (16,660 rows -> b_logits directly; pairs with q4_cert4p1_full!).
// Grid: (ceil((m0 + m1) / 256), T, 1), TG: (256, 1, 1).
kernel void q4_cert4p1_scatter_prefix_f32(
    const device float* y0           [[buffer(0)]],
    const device float* y1           [[buffer(1)]],
    const device int*   top_to_vocab [[buffer(2)]],
    device float*       logits_out   [[buffer(3)]],
    constant uint*      meta         [[buffer(4)]], // [T, out_stride, m0, m1, scatter_vocab]
    uint2 gid [[thread_position_in_grid]]
) {
    const uint idx = gid.x;
    const uint t = gid.y;
    const uint m0 = meta[2];
    const uint m1 = meta[3];
    if (t >= meta[0] || idx >= m0 + m1) return;
    const float v = (idx < m0) ? y0[(ulong)t * m0 + idx] : y1[(ulong)t * m1 + (idx - m0)];
    const uint dst_col = (meta[4] != 0u) ? (uint)top_to_vocab[idx] : idx;
    logits_out[(ulong)t * meta[1] + dst_col] = v;
}

// 13f. Merge exact prefix top-K + exact tail survivors ->
//   out_mode == 0: Greedy Argmax (out_tok[T], out_prob[T] = max logit)
//   out_mode == 1: DFlash2 Top-16 (out_q_ids[T, 16] as int32 vocab IDs, out_q_probs[T, 16] as unary scores)
//   out_mode == 2: 1-CB Fused Top-K Sampler (out_tok[T], out_prob[T], optional sparse q in out_q_cnt/ids/probs)
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void q4_cert4p1_merge_f32(
    const device float* pre_vals    [[buffer(0)]], // [T, 64]
    const device uint*  pre_ids     [[buffer(1)]], // [T, 64]
    const device float* surv_vals   [[buffer(2)]], // [T, 2048]
    const device uint*  surv_ids    [[buffer(3)]], // [T, 2048]
    const device uint*  surv_cnt    [[buffer(4)]], // [T]
    device uint*        overflow    [[buffer(5)]], // [T]
    constant float*     u_sample    [[buffer(6)]], // [T]
    device uint*        out_tok     [[buffer(7)]], // [16]
    device float*       out_prob    [[buffer(8)]], // [16]
    device uint*        out_q_cnt   [[buffer(9)]], // [16]
    device uint*        out_q_ids   [[buffer(10)]], // [T, 64] (or [T, 16] for mode 1)
    device float*       out_q_probs [[buffer(11)]], // [T, 64] (or [T, 16] for mode 1)
    constant uint*      meta        [[buffer(12)]], // [T, K, out_mode, flags | (out_slot<<8)]
    constant float*     fcfg        [[buffer(13)]], // mode 1: [out_mult, softcap, 0, 0]; mode 2: [temp, top_p, min_p, 0]
    const device float* thresholds  [[buffer(14)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= meta[0]) return;
    const bool no_tail = (meta[3] & 2u) != 0u;
    if (no_tail) {
        if (tid == 0u) overflow[t] = 0u;
    } else if (overflow[t] != 0u) {
        return; // host triggers exact full fallback!
    }
    const uint K = min(max(meta[1], 1u), 64u);
    const uint out_mode = meta[2];
    const bool write_q = (meta[3] & 1u) != 0u;
    const uint out_slot = (meta[3] >> 8u) + t;
    const uint cnt = no_tail ? 0u : min(surv_cnt[t], 2048u);
    const uint total = K + cnt;

    threadgroup float tg_v[256];
    threadgroup uint  tg_i[256];
    threadgroup float top_v[64];
    threadgroup uint  top_i[64];

    if (cnt == 0u) {
        if (tid < K) {
            top_v[tid] = pre_vals[(ulong)t * 64u + tid];
            top_i[tid] = pre_ids[(ulong)t * 64u + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (total <= 256u) {
        if (tid < K) {
            tg_v[tid] = pre_vals[(ulong)t * 64u + tid];
            tg_i[tid] = pre_ids[(ulong)t * 64u + tid];
        } else if (tid < total) {
            const uint s = tid - K;
            tg_v[tid] = surv_vals[(ulong)t * 2048ul + s];
            tg_i[tid] = surv_ids[(ulong)t * 2048ul + s];
        } else {
            tg_v[tid] = -INFINITY;
            tg_i[tid] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (total <= 64u) {
            if (sg == 0u) q4_sort64(tg_v, tg_i, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else for (uint bk = 2u; bk <= 256u; bk <<= 1u) {
            for (uint bj = bk >> 1u; bj > 0u; bj >>= 1u) {
                const uint ixj = tid ^ bj;
                if (ixj > tid) {
                    const bool asc = ((tid & bk) != 0u);
                    const float va = tg_v[tid], vb = tg_v[ixj];
                    const uint ia = tg_i[tid], ib = tg_i[ixj];
                    const bool a_less = (va < vb) || (va == vb && ia > ib);
                    if (asc ? !a_less : a_less) {
                        tg_v[tid] = vb; tg_v[ixj] = va;
                        tg_i[tid] = ib; tg_i[ixj] = ia;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid < K) {
            top_v[tid] = tg_v[tid];
            top_i[tid] = tg_i[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        float lv[9];
        uint  li[9];
        uint n_loc = 0u;
        for (uint idx = tid; idx < total && n_loc < 9u; idx += 256u) {
            if (idx < K) {
                lv[n_loc] = pre_vals[(ulong)t * 64u + idx];
                li[n_loc] = pre_ids[(ulong)t * 64u + idx];
            } else {
                const uint s = idx - K;
                lv[n_loc] = surv_vals[(ulong)t * 2048ul + s];
                li[n_loc] = surv_ids[(ulong)t * 2048ul + s];
            }
            ++n_loc;
        }
        threadgroup float red_v[8];
        threadgroup uint  red_i[8];
        for (uint r = 0u; r < K; ++r) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            uint bk = 0u;
            for (uint j = 0u; j < n_loc; ++j) {
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bk = j; }
            }
            const float sm = simd_max(bv);
            const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) { red_v[sg] = sm; red_i[sg] = si; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gv = red_v[0];
            uint gi = red_i[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                if (red_v[s] > gv || (red_v[s] == gv && red_i[s] < gi)) { gv = red_v[s]; gi = red_i[s]; }
            }
            if (bi == gi && n_loc > 0u) lv[bk] = -INFINITY;
            if (tid == 0u) { top_v[r] = gv; top_i[r] = gi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid != 0u) return;

    if (out_mode == 0u) {
        out_tok[out_slot] = top_i[0];
        out_prob[out_slot] = top_v[0];
        return;
    }

    if (out_mode == 1u) {
        const float out_mult = fcfg[0];
        const float softcap = fcfg[1];
        for (uint r = 0u; r < 16u; ++r) {
            float v_out = top_v[r] * out_mult;
            if (softcap > 0.0f) v_out = metal::precise::tanh(v_out / softcap) * softcap;
            out_q_ids[(ulong)out_slot * 16u + r] = top_i[r];
            out_q_probs[(ulong)out_slot * 16u + r] = v_out;
        }
        return;
    }

    // out_mode == 2: 1-CB Fused Top-K Sampler (bit-exact to lamq_sample_fast_draw_f32!)
    const float temp = fcfg[0];
    const float top_p = fcfg[1];
    const float min_p = fcfg[2];
    const float inv_t = 1.0f / temp;
    const float rm = top_v[0];
    const float log_min_p = (min_p > 0.0f) ? metal::precise::log(min_p) : -1e30f;

    float z_denom = 0.0f;
    float zi_arr[64];
    float ei_arr[64];
    for (uint i = 0u; i < K; ++i) {
        const float zi = (top_v[i] - rm) * inv_t;
        const float ei = metal::precise::exp(zi);
        zi_arr[i] = zi;
        ei_arr[i] = ei;
        z_denom += ei;
    }
    const float inv_denom = (z_denom > 0.0f) ? (1.0f / z_denom) : 0.0f;
    float prior = 0.0f;
    float z_kept = 0.0f;
    uint n_kept = 0u;
    float kept_e[64];
    uint  kept_id[64];
    for (uint i = 0u; i < K; ++i) {
        const float zi = zi_arr[i];
        const float ei = ei_arr[i];
        const float pi = ei * inv_denom;
        const bool keep_tp = (top_p >= 1.0f) || (i == 0u) || (prior <= top_p);
        const bool keep_mp = (min_p <= 0.0f) || (zi >= log_min_p);
        prior += pi;
        if (keep_tp && keep_mp) {
            kept_e[n_kept] = ei;
            kept_id[n_kept] = top_i[i];
            z_kept += ei;
            ++n_kept;
        } else if (!keep_tp && !keep_mp) {
            break;
        }
    }
    if (n_kept == 0u) {
        kept_e[0] = 1.0f;
        kept_id[0] = top_i[0];
        z_kept = 1.0f;
        n_kept = 1u;
    }
    // A missing target logit is strictly below cut. Bound the full denominator
    // by filling every uncertain slot at cut. Increasing Z can only add tokens
    // to the nucleus. Require all retained tokens and the first exclusion to
    // be invariant throughout this interval. Otherwise use the full head.
    if ((meta[3] & 4u) != 0u && !no_tail) {
        const float cut = thresholds[t];
        if (top_v[K - 1u] < cut) {
            const float cut_z = (cut - rm) * inv_t;
            const float cap = metal::precise::exp(cut_z);
            float upper = 0.0f;
            for (uint i = 0u; i < K; ++i) upper += max(ei_arr[i], cap);
            const bool stop_p = top_p < 1.0f && z_kept > (top_p + 1e-4f) * upper;
            const bool stop_min = min_p > 0.0f && n_kept < K &&
                max(zi_arr[n_kept], cut_z) < log_min_p - 1e-5f;
            if (top_v[n_kept - 1u] < cut || !(stop_p || stop_min)) {
                overflow[t] = 1u;
                return;
            }
        }
    }
    const float inv_zk = 1.0f / max(z_kept, 1e-30f);
    const float u = clamp(u_sample[t], 0.0f, 0.99999994f) * z_kept;
    float acc = 0.0f;
    uint chosen = kept_id[n_kept - 1u];
    float chosen_e = kept_e[n_kept - 1u];
    for (uint i = 0u; i < n_kept; ++i) {
        acc += kept_e[i];
        if (acc > u) {
            chosen = kept_id[i];
            chosen_e = kept_e[i];
            break;
        }
    }
    out_tok[out_slot] = chosen;
    out_prob[out_slot] = chosen_e * inv_zk;
    if (write_q) {
        out_q_cnt[out_slot] = n_kept;
        for (uint i = 0u; i < n_kept; ++i) {
            out_q_ids[(ulong)out_slot * 64u + i] = kept_id[i];
            out_q_probs[(ulong)out_slot * 64u + i] = kept_e[i] * inv_zk;
        }
    }
}

// 13g. Copy per-request prompt-active Cert4p1 tail candidates into cand_list[0..n_cands-1] with active token bitmask.
// Runs in parallel with q4_cert4p1_x_norm_f16 + q4_cert4p1_prefix_topk_f32 (0 extra barriers!).
kernel void q4_cert4p1_copy_cands_u32(
    const device uint2* src_cands [[buffer(0)]],
    device uint2*       dst_cands [[buffer(1)]],
    constant uint*      meta      [[buffer(2)]], // [n_cands, t_mask]
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= meta[0]) return;
    const uint2 e = src_cands[gid];
    dst_cands[gid] = uint2(e.x, (e.y & 0xFFFF0000u) | meta[1]);
}

// 13h. Single-CB GPU Indirect-Dispatch Early-Exit Gate for q4_engine_mtp_chain_sample_ex.
// Evaluates overflow, EOS, and Dinkelbach renewal stopping in 1 TG (64 threads, < 3 us) and updates
// all 64 indirect dispatch slots (+ zeroes all 16 MoE f456 buckets and cert_refine args when stopped!).
struct Q4MTPChainGateMeta {
    uint  step;
    uint  write_args;
    uint  use_cal_samp;
    uint  n_eos;
    uint  eos_ids[8];
    float ema_step_acc;
    float cal;
    float tau_s;
    float rho_next;
    uint  next_qsa_score_tgs;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

inline float q4_cal_samp_step_accept(float p_sel, uint mode, uint depth) {
    const float p = clamp(p_sel, 0.0f, 1.0f);
    // Match _SampledMTPPolicy.step_accept. Do not change the proposal distribution.
    if (mode == 2u || mode == 3u) {
        if (mode == 3u && p >= 0.999f) return 0.96f;
        if (p >= 0.999f) return 0.96f - 0.015f * float(min(depth, 5u));
        return 0.40f + 0.40f * p - 0.06f * float(min(depth, 4u));
    }
    if (p >= 0.88f) return 0.94f + 0.35f * (p - 0.88f);
    if (p >= 0.65f) return 0.80f + 0.6087f * (p - 0.65f);
    if (p >= 0.35f) return 0.68f + 0.40f * (p - 0.35f);
    if (p >= 0.12f) return 0.54f + 0.6087f * (p - 0.12f);
    return 0.44f + 0.8333f * p;
}

kernel void q4_mtp_chain_gate_f32(
    const device uint*  out_tok       [[buffer(0)]], // io_amx_ids_off [16]
    const device float* out_prob      [[buffer(1)]], // io_amx_vals_off [16]
    const device float* out_q_probs   [[buffer(2)]], // io_topk_probs_off [16, 64]
    const device uint*  out_q_cnt     [[buffer(3)]], // io_cert_qcnt_off [16]
    const device uint*  ovf_step      [[buffer(4)]], // io_cert_ovf_off + step * 64
    device uint*        gate_state    [[buffer(5)]], // io_mtp_gate_state_off [8]: [0]=alive,[1]=n_done,[2]=cum_bits,[3]=reason
    const device uint*  gate_tpl      [[buffer(6)]], // io_mtp_gate_tpl_off [64 * 4]
    device uint*        gate_args     [[buffer(7)]], // scr.mtp_gate_args [64 * 4]
    device uint*        moe_f456_plan [[buffer(8)]], // 12 indirect grids followed by their per-format units
    device uint*        cert_surv_cnt [[buffer(9)]], // scr.cert_surv_cnt [32]
    constant Q4MTPChainGateMeta& gm   [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint tg_alive;
    threadgroup uint tg_just_died;
    if (tid == 0u) {
        uint alive = (gm.step == 0u) ? 1u : gate_state[0];
        uint n_done = (gm.step == 0u) ? 0u : gate_state[1];
        float cum_conf = (gm.step == 0u) ? 1.0f : as_type<float>(gate_state[2]);
        uint stop_reason = (gm.step == 0u) ? 0u : gate_state[3];
        uint just_died = 0u;
        if (alive != 0u) {
            if (ovf_step[0] != 0u) {
                alive = 0u;
                stop_reason = 1u;
                just_died = 1u;
            } else {
                n_done = gm.step + 1u;
                const uint tok = out_tok[gm.step];
                const float p_sel = out_prob[gm.step];
                const uint qc = out_q_cnt[gm.step];
                const float q_top1 = (qc > 0u) ? out_q_probs[(ulong)gm.step * 64u] : p_sel;
                bool hit_eos = false;
                for (uint i = 0u; i < gm.n_eos; ++i) {
                    if (tok == gm.eos_ids[i]) { hit_eos = true; break; }
                }
                const float s_acc = (gm.use_cal_samp != 0u) ? q4_cal_samp_step_accept(p_sel, gm.use_cal_samp, gm.step) : q_top1;
                cum_conf *= s_acc;
                if (hit_eos) {
                    alive = 0u;
                    stop_reason = 2u;
                    just_died = 1u;
                } else if (gm.write_args != 0u) {
                    float exp_next_p;
                    if (gm.use_cal_samp >= 2u) {
                        exp_next_p = (s_acc > 0.85f ? 0.80f : 0.66f) - 0.02f * float(min(gm.step, 4u));
                    } else if (gm.use_cal_samp == 1u) {
                        exp_next_p = min(0.94f, max(0.50f, 0.55f * gm.ema_step_acc + 0.45f * s_acc) * gm.rho_next);
                    } else {
                        exp_next_p = min(0.95f, (0.50f + 0.45f * s_acc) * gm.rho_next);
                    }
                    const float expected_marginal_acc = gm.cal * cum_conf * exp_next_p;
                    // The host rechecks every sampled row. Let it settle close
                    // comparisons when the GPU rounds the estimate down.
                    const float tolerance = gm.use_cal_samp >= 2u ? 2e-6f : 0.0f;
                    if (expected_marginal_acc + tolerance < gm.tau_s) {
                        alive = 0u;
                        stop_reason = 3u;
                        just_died = 1u;
                    }
                }
            }
            gate_state[0] = alive;
            gate_state[1] = n_done;
            gate_state[2] = as_type<uint>(cum_conf);
            gate_state[3] = stop_reason;
        }
        tg_alive = alive;
        tg_just_died = just_died;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint alive = tg_alive;
    if (gm.write_args != 0u && tid < 64u) {
        if (alive != 0u) {
            if (tid == 0u) {
                gate_args[0] = gm.next_qsa_score_tgs;
                gate_args[1] = 1u;
                gate_args[2] = 1u;
            } else {
                gate_args[tid * 4u + 0u] = gate_tpl[tid * 4u + 0u];
                gate_args[tid * 4u + 1u] = gate_tpl[tid * 4u + 1u];
                gate_args[tid * 4u + 2u] = gate_tpl[tid * 4u + 2u];
            }
        } else {
            gate_args[tid * 4u + 0u] = 0u;
            gate_args[tid * 4u + 1u] = 0u;
            gate_args[tid * 4u + 2u] = 0u;
        }
    }
    if (alive == 0u && (tg_just_died != 0u || gm.step == 0u)) {
        if (tid < 12u) {
            moe_f456_plan[tid * 4u + 0u] = 0u;
            moe_f456_plan[tid * 4u + 1u] = 0u;
            moe_f456_plan[tid * 4u + 2u] = 0u;
        }
        if (tid == 0u) {
            cert_surv_cnt[20] = 0u;
            cert_surv_cnt[21] = 0u;
            cert_surv_cnt[22] = 0u;
        }
    }
}
