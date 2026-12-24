#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Mistral 5 Nano Pure Metal 4 Decode Kernels
// Covers BOTH pinned 1-layer `mtp_rtr2` drafter AND 40-block target decoder:
//   - Wide residual (3-stream) fused write/read/norm
//   - Multi-seed Paley-12 x Sylvester-H RHT & FWHT-4096
//   - Zero-tg_x FusedLM6 (BF16 out) & Cert5p1LM6 (full + Coord-L1 pruned F32)
//   - BF12-Exact & BF16 -> FP32 router/indexer projections
//   - GDP 3-step Householder Delta Product + O(1) rank-3 delta journal/replay
//   - DSA FP8 E4M3FN/E8M0 in-place append, coalesced uint32 indexer,
//     4-pass & 4-stage parallel radix top-K, 16-head shared-KV Split-K MQA
//   - 512-expert routing + Fiber128-Triple MoE (rtr2, rtr1p75 fast-path, all 7 mixed rates)
//   - HotEmbedCache GPU gather + Lookup-Gate probability/rank scoring
// ============================================================================

struct M5Dims4 {
    uint T;
    uint M;
    uint K;
    uint aux;
};

struct M5NormParams {
    uint D;
    float eps;
};

// ============================================================================
// Section 1: Norms, Residual / Wide-Residual Ops, Activations, Embed Gather
// ============================================================================

kernel void m5_rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant M5NormParams& p [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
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
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = rsqrt(tot / (float)D + p.eps);
    for (uint i = tid; i < D; i += 256u) {
        yr[i] = (bfloat)((float)xr[i] * inv * (float)w[i]);
    }
}

// Fused MTP entry: concat(rmsnorm(emb, w_e), rmsnorm(hid, w_h)) -> [T, 2*D]
// Grid: (2 * T, 1, 1), TG: (256, 1, 1); even tg = emb half, odd tg = hid half.
kernel void m5_mtp_concat_rmsnorm_bf16(
    const device bfloat* emb [[buffer(0)]],
    const device bfloat* hid [[buffer(1)]],
    const device bfloat* we  [[buffer(2)]],
    const device bfloat* wh  [[buffer(3)]],
    device bfloat*       out [[buffer(4)]],
    constant M5NormParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint D = p.D;
    const uint t = tg_id >> 1u;
    const uint half_id = tg_id & 1u;
    const device bfloat* xr = (half_id == 0u ? emb : hid) + (ulong)t * D;
    const device bfloat* wr = (half_id == 0u ? we : wh);
    device bfloat* yr = out + (ulong)t * (2u * D) + (ulong)half_id * D;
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
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = rsqrt(tot / (float)D + p.eps);
    for (uint i = tid; i < D; i += 256u) {
        yr[i] = (bfloat)((float)xr[i] * inv * (float)wr[i]);
    }
}

// LayerNorm (BF16 weight + bias, FP32 stats) for DSA indexer k_norm (D=128) & q_input_norm (D=3072).
kernel void m5_layernorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* b [[buffer(2)]],
    device bfloat*       y [[buffer(3)]],
    constant M5NormParams& p [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint D = p.D;
    const device bfloat* xr = x + (ulong)row * D;
    device bfloat* yr = y + (ulong)row * D;
    float s1 = 0.0f;
    for (uint i = tid; i < D; i += 256u) s1 += (float)xr[i];
    s1 = simd_sum(s1);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mean += red[i];
    mean /= (float)D;
    float s2 = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        const float d = (float)xr[i] - mean;
        s2 = fma(d, d, s2);
    }
    s2 = simd_sum(s2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) var += red[i];
    const float inv = rsqrt(var / (float)D + p.eps);
    for (uint i = tid; i < D; i += 256u) {
        yr[i] = (bfloat)(((float)xr[i] - mean) * inv * (float)w[i] + (float)b[i]);
    }
}

kernel void m5_add_inplace_bf16(
    device bfloat*       x [[buffer(0)]],
    const device bfloat* a [[buffer(1)]],
    constant uint&       N [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) x[gid] = (bfloat)((float)x[gid] + (float)a[gid]);
}

kernel void m5_add2_inplace_bf16(
    device bfloat*       x [[buffer(0)]],
    const device bfloat* a [[buffer(1)]],
    const device bfloat* b [[buffer(2)]],
    constant uint&       N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) x[gid] = (bfloat)((float)x[gid] + ((float)a[gid] + (float)b[gid]));
}

// Interleave 2 row-major BF16 matrices [T, M0] and [T, M1] -> [T, M0+M1] (for split decay/beta or kv)
struct M5Pack2Params { uint T; uint M0; uint M1; };
kernel void m5_pack2_bf16(
    const device bfloat* a [[buffer(0)]],
    const device bfloat* b [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant M5Pack2Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint tot = p.M0 + p.M1;
    if (gid >= p.T * tot) return;
    const uint t = gid / tot;
    const uint c = gid - t * tot;
    y[gid] = (c < p.M0) ? a[(ulong)t * p.M0 + c] : b[(ulong)t * p.M1 + (c - p.M0)];
}

// Interleave 4 row-major BF16 matrices [T, M0..M3] -> [T, sum] (for split GDP q/k/v/gate fallback)
struct M5Pack4Params { uint T; uint M0; uint M1; uint M2; uint M3; };
kernel void m5_pack4_bf16(
    const device bfloat* a [[buffer(0)]],
    const device bfloat* b [[buffer(1)]],
    const device bfloat* c [[buffer(2)]],
    const device bfloat* d [[buffer(3)]],
    device bfloat*       y [[buffer(4)]],
    constant M5Pack4Params& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint s1 = p.M0 + p.M1, s2 = s1 + p.M2, tot = s2 + p.M3;
    if (gid >= p.T * tot) return;
    const uint t = gid / tot;
    const uint col = gid - t * tot;
    if (col < p.M0)      y[gid] = a[(ulong)t * p.M0 + col];
    else if (col < s1)   y[gid] = b[(ulong)t * p.M1 + (col - p.M0)];
    else if (col < s2)   y[gid] = c[(ulong)t * p.M2 + (col - s1)];
    else                 y[gid] = d[(ulong)t * p.M3 + (col - s2)];
}

kernel void m5_clamped_relu2_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat*       y [[buffer(1)]],
    constant uint&       N [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        float v = clamp((float)x[gid] * (1.0f / 16.0f), -10.0f, 10.0f);
        float z = 16.0f * tanh(v);
        float r = max(z, 0.0f);
        y[gid] = (bfloat)(r * r);
    }
}

kernel void m5_embed_gather_bf16(
    const device bfloat* table [[buffer(0)]],
    const device uint*   ids   [[buffer(1)]],
    device bfloat*       out   [[buffer(2)]],
    constant uint&       D     [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint tok = ids[row];
    const device bfloat4* src = (const device bfloat4*)(table + (ulong)tok * D);
    device bfloat4* dst = (device bfloat4*)(out + (ulong)row * D);
    const uint d4 = D >> 2u;
    for (uint i = tid; i < d4; i += 256u) dst[i] = src[i];
}

// Broadcast [T, D] -> [T, 3, D]
kernel void m5_wide_init_bf16(
    const device bfloat* x       [[buffer(0)]],
    device bfloat*       streams [[buffer(1)]],
    constant uint&       D       [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const device bfloat4* src = (const device bfloat4*)(x + (ulong)row * D);
    device bfloat4* dst0 = (device bfloat4*)(streams + (ulong)row * 3ul * D);
    const uint d4 = D >> 2u;
    for (uint i = tid; i < d4; i += 256u) {
        bfloat4 v = src[i];
        dst0[i] = v;
        dst0[i + d4] = v;
        dst0[i + 2u * d4] = v;
    }
}

// 3-stream wide residual read + BF16 round + RMSNorm (eps=1e-5, D multiple of 256)
kernel void m5_read_norm_bf16(
    const device bfloat* streams [[buffer(0)]],
    const device bfloat* factors [[buffer(1)]],
    const device bfloat* norm    [[buffer(2)]],
    device bfloat*       out     [[buffer(3)]],
    constant uint&       N       [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const device bfloat* x = streams + (ulong)row * 3ul * N;
    const float f0 = (float)factors[0], f1 = (float)factors[1], f2 = (float)factors[2];
    threadgroup float block[8];
    float sum = 0.0f;
    for (uint i = tid; i < N; i += 256u) {
        float f = (float)x[i] * f0 + (float)x[i + N] * f1 + (float)x[i + 2u * N] * f2;
        float a = (float)(bfloat)f;
        sum += a * a;
    }
    sum = simd_sum(sum);
    if (lane == 0u) block[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8u ? block[lane] : 0.0f) / (float)N + 1e-5f);
    for (uint i = tid; i < N; i += 256u) {
        float f = (float)x[i] * f0 + (float)x[i + N] * f1 + (float)x[i + 2u * N] * f2;
        float a = (float)(bfloat)f;
        out[(ulong)row * N + i] = (bfloat)(a * inv * (float)norm[i]);
    }
}

// In-place wide residual write: streams[s] = streams[s]*keep[s] + update*write[s]
kernel void m5_residual_write_inplace_bf16(
    device bfloat*       streams [[buffer(0)]],
    const device bfloat* update  [[buffer(1)]],
    const device float*  write_w [[buffer(2)]],
    const device float*  keep_w  [[buffer(3)]],
    constant uint&       N       [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    device bfloat* s = streams + (ulong)row * 3ul * N;
    const device bfloat* u_in = update + (ulong)row * N;
    const float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    for (uint i = tid; i < N; i += 256u) {
        float u = (float)u_in[i];
        s[i]          = (bfloat)((float)s[i] * k0 + u * w0);
        s[i + N]      = (bfloat)((float)s[i + N] * k1 + u * w1);
        s[i + 2u * N] = (bfloat)((float)s[i + 2u * N] * k2 + u * w2);
    }
}

// Fused in-place residual_write + next read_norm (saves 1 full streams round-trip!)
kernel void m5_fused_write_read_norm_inplace_bf16(
    device bfloat*       streams [[buffer(0)]],
    const device bfloat* update  [[buffer(1)]],
    const device float*  write_w [[buffer(2)]],
    const device float*  keep_w  [[buffer(3)]],
    const device bfloat* factors [[buffer(4)]],
    const device bfloat* norm    [[buffer(5)]],
    device bfloat*       r_out   [[buffer(6)]],
    constant uint&       N       [[buffer(7)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device bfloat* s = streams + (ulong)row * 3ul * N;
    const device bfloat* u_in = update + (ulong)row * N;
    device bfloat* ro = r_out + (ulong)row * N;
    const float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    const float f0 = (float)factors[0], f1 = (float)factors[1], f2 = (float)factors[2];

    threadgroup float block[8];
    float sum = 0.0f;
    for (uint i = tid; i < N; i += 256u) {
        float u = (float)u_in[i];
        bfloat ns0 = (bfloat)((float)s[i] * k0 + u * w0);
        bfloat ns1 = (bfloat)((float)s[i + N] * k1 + u * w1);
        bfloat ns2 = (bfloat)((float)s[i + 2u * N] * k2 + u * w2);
        s[i] = ns0; s[i + N] = ns1; s[i + 2u * N] = ns2;
        float a = (float)(bfloat)((float)ns0 * f0 + (float)ns1 * f1 + (float)ns2 * f2);
        sum += a * a;
    }
    sum = simd_sum(sum);
    if (lane == 0u) block[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8u ? block[lane] : 0.0f) / (float)N + 1e-5f);
    for (uint i = tid; i < N; i += 256u) {
        float a = (float)(bfloat)((float)s[i] * f0 + (float)s[i + N] * f1 + (float)s[i + 2u * N] * f2);
        ro[i] = (bfloat)(a * inv * (float)norm[i]);
    }
}

// Fused (routed + shared) + in-place residual_write
kernel void m5_fused_combine_write_inplace_bf16(
    device bfloat*       streams [[buffer(0)]],
    const device bfloat* routed  [[buffer(1)]],
    const device bfloat* shared  [[buffer(2)]],
    const device float*  write_w [[buffer(3)]],
    const device float*  keep_w  [[buffer(4)]],
    constant uint&       N       [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    device bfloat* s = streams + (ulong)row * 3ul * N;
    const device bfloat* rt = routed + (ulong)row * N;
    const device bfloat* sh = shared + (ulong)row * N;
    const float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    for (uint i = tid; i < N; i += 256u) {
        float u = (float)rt[i] + (float)sh[i];
        s[i]          = (bfloat)((float)s[i] * k0 + u * w0);
        s[i + N]      = (bfloat)((float)s[i + N] * k1 + u * w1);
        s[i + 2u * N] = (bfloat)((float)s[i + 2u * N] * k2 + u * w2);
    }
}

// Fused (routed + shared) + in-place residual_write + next read_norm
kernel void m5_fused_combine_write_read_norm_inplace_bf16(
    device bfloat*       streams [[buffer(0)]],
    const device bfloat* routed  [[buffer(1)]],
    const device bfloat* shared  [[buffer(2)]],
    const device float*  write_w [[buffer(3)]],
    const device float*  keep_w  [[buffer(4)]],
    const device bfloat* factors [[buffer(5)]],
    const device bfloat* norm    [[buffer(6)]],
    device bfloat*       r_out   [[buffer(7)]],
    constant uint&       N       [[buffer(8)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device bfloat* s = streams + (ulong)row * 3ul * N;
    const device bfloat* rt = routed + (ulong)row * N;
    const device bfloat* sh = shared + (ulong)row * N;
    device bfloat* ro = r_out + (ulong)row * N;
    const float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
    const float f0 = (float)factors[0], f1 = (float)factors[1], f2 = (float)factors[2];

    threadgroup float block[8];
    float sum = 0.0f;
    for (uint i = tid; i < N; i += 256u) {
        float u = (float)rt[i] + (float)sh[i];
        bfloat ns0 = (bfloat)((float)s[i] * k0 + u * w0);
        bfloat ns1 = (bfloat)((float)s[i + N] * k1 + u * w1);
        bfloat ns2 = (bfloat)((float)s[i + 2u * N] * k2 + u * w2);
        s[i] = ns0; s[i + N] = ns1; s[i + 2u * N] = ns2;
        float a = (float)(bfloat)((float)ns0 * f0 + (float)ns1 * f1 + (float)ns2 * f2);
        sum += a * a;
    }
    sum = simd_sum(sum);
    if (lane == 0u) block[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8u ? block[lane] : 0.0f) / (float)N + 1e-5f);
    for (uint i = tid; i < N; i += 256u) {
        float a = (float)(bfloat)((float)s[i] * f0 + (float)s[i + N] * f1 + (float)s[i + 2u * N] * f2);
        ro[i] = (bfloat)(a * inv * (float)norm[i]);
    }
}

// ============================================================================
// Section 2: Rotations (Paley-12 x Sylvester-H & FWHT-4096), FusedLM6, Cert5p1LM6,
//            BF12-Exact->F32, BF16->F32, Q6/Q8->F32
// ============================================================================

template <uint H>
inline void impl_multi_rotate12_bf16(
    const device bfloat* x,
    const device float*  signs_all,
    device float*        out,
    uint B,
    uint tg,
    uint tid,
    threadgroup float buf[12][H]
) {
    const uint k = tg / B;
    const uint b = tg - k * B;
    const ulong x_start = (ulong)b * (H * 12u) + tid * 12u;
    const ulong s_start = (ulong)k * (H * 12u) + tid * 12u;
    const ulong o_start = (ulong)tg * (H * 12u) + tid * 12u;
    float val[12];
    #pragma unroll
    for (uint j = 0u; j < 12u; ++j) val[j] = (float)x[x_start + j] * signs_all[s_start + j];
    #pragma unroll
    for (uint step = 1u; step < 32u; step *= 2u) {
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) {
            float other = simd_shuffle_xor(val[j], (ushort)step);
            val[j] = other + ((tid & step) ? -val[j] : val[j]);
        }
    }
    #pragma unroll
    for (uint step = 32u; step < H; step *= 2u) {
        for (uint j = 0u; j < 12u; ++j) buf[j][tid] = val[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 12u; ++j) val[j] = buf[j][tid ^ step] + ((tid & step) ? -val[j] : val[j]);
        if (step * 2u < H) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_s = rsqrt((float)(12u * H));
    #pragma unroll
    for (uint j = 0u; j < 12u; ++j) val[j] *= inv_s;
    float u0=val[1], u1=val[2], u2=val[3], u3=val[4], u4=val[5], u5=val[6];
    float u6=val[7], u7=val[8], u8=val[9], u9=val[10], u10=val[11];
    float s11 = u0+u1+u2+u3+u4+u5+u6+u7+u8+u9+u10;
    float Bv = s11 - val[0];
    float a0=u0+u1, a1=u1+u2, a2=u2+u3, a3=u3+u4, a4=u4+u5, a5=u5+u6;
    float a6=u6+u7, a7=u7+u8, a8=u8+u9, a9=u9+u10, a10=u10+u0;
    float b0=u0+u4, b1=u1+u5, b2=u2+u6, b3=u3+u7, b4=u4+u8, b5=u5+u9;
    float b6=u6+u10, b7=u7+u0, b8=u8+u1, b9=u9+u2, b10=u10+u3;
    out[o_start+0u]  = val[0] + s11;
    out[o_start+1u]  = Bv - 2.0f*(b2 + a7 + u10);
    out[o_start+2u]  = Bv - 2.0f*(b3 + a8 + u0);
    out[o_start+3u]  = Bv - 2.0f*(b4 + a9 + u1);
    out[o_start+4u]  = Bv - 2.0f*(b5 + a10 + u2);
    out[o_start+5u]  = Bv - 2.0f*(b6 + a0 + u3);
    out[o_start+6u]  = Bv - 2.0f*(b7 + a1 + u4);
    out[o_start+7u]  = Bv - 2.0f*(b8 + a2 + u5);
    out[o_start+8u]  = Bv - 2.0f*(b9 + a3 + u6);
    out[o_start+9u]  = Bv - 2.0f*(b10 + a4 + u7);
    out[o_start+10u] = Bv - 2.0f*(b0 + a5 + u8);
    out[o_start+11u] = Bv - 2.0f*(b1 + a6 + u9);
}

kernel void m5_multi_rotate12_h128_bf16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][128]; impl_multi_rotate12_bf16<128u>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h256_bf16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][256]; impl_multi_rotate12_bf16<256u>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h512_bf16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][512]; impl_multi_rotate12_bf16<512u>(x, s, out, B, tg, tid, buf); }

// 4096-point FWHT (BF16 input -> FP32 output, 256 threads/TG, 2 barriers).
kernel void m5_fwht4096_bf16_to_f32(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device float*        out   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const ulong base = (ulong)row * 4096ul;
    threadgroup float tg[4096];
    #pragma unroll
    for (uint blk = 0u; blk < 16u; ++blk) {
        uint idx = blk * 256u + tid;
        float v = (float)x[base + idx] * signs[idx];
        #pragma unroll
        for (uint st = 1u; st < 32u; st *= 2u) {
            float o = simd_shuffle_xor(v, (ushort)st);
            v = o + ((tid & st) ? -v : v);
        }
        tg[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid & 31u, sg = tid >> 5u;
    #pragma unroll
    for (uint g = 0u; g < 2u; ++g) {
        uint off = (g * 8u + sg) * 256u + lane;
        float v[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) v[k] = tg[off + k * 32u];
        #pragma unroll
        for (uint st = 1u; st < 8u; st *= 2u) {
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                if (!(k & st)) {
                    float a = v[k], b = v[k | st];
                    v[k] = a + b; v[k | st] = a - b;
                }
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tg[off + k * 32u] = v[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) v[k] = tg[tid + k * 256u];
    #pragma unroll
    for (uint st = 1u; st < 16u; st *= 2u) {
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (!(k & st)) {
                float a = v[k], b = v[k | st];
                v[k] = a + b; v[k | st] = a - b;
            }
        }
    }
    constexpr float inv_sq = 0.015625f;
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) out[base + tid + k * 256u] = v[k] * inv_sq;
}

// Generic power-of-2 Sylvester RHT for small synthetic dims (N = 256, 512, 1024, 2048)
kernel void m5_fwht_small_bf16_to_f32(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device float*        out   [[buffer(2)]],
    constant uint&       N     [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    // 256 threads/TG, handles N up to 2048 (<=8 elems/thread)
    threadgroup float tg[2048];
    const ulong base = (ulong)row * N;
    for (uint i = tid; i < N; i += 256u) tg[i] = (float)x[base + i] * signs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 1u; st < N; st <<= 1u) {
        for (uint idx = tid; idx < (N >> 1u); idx += 256u) {
            uint blk = idx / st;
            uint off = idx - blk * st;
            uint i0 = blk * (st << 1u) + off;
            uint i1 = i0 + st;
            float a = tg[i0], b = tg[i1];
            tg[i0] = a + b;
            tg[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_s = rsqrt((float)N);
    for (uint i = tid; i < N; i += 256u) out[base + i] = tg[i] * inv_s;
}

// Zero-tg_x bit-exact FP32-input FusedLM6 GEMV -> BF16 output (T=2..4: SG=4, RPS=2 -> TG=128; T=5..8: SG=2, RPS=4/3 -> TG=64)
template <uint TT, uint SG, uint RPS>
inline void impl_m5_lm6_fused_bf16(
    const device float* x,
    const device uchar* data,
    const device half*  scales,
    const device half*  book,
    const device uchar* tg_part8,
    device bfloat*      out,
    uint M,
    uint N,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* tg_lut
) {
    const uint stride_b = (N * 6u) >> 3u;
    const uint base_row = (tg_idx * SG + sg_id) * RPS;
    if (tid < 64u) tg_lut[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base_row >= M) return;

    float acc[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[r][t] = 0.0f;

    const uint p0 = (uint)tg_part8[base_row >> 3u];
    const uint plast = (uint)tg_part8[min(base_row + RPS - 1u, M - 1u) >> 3u];
    if (p0 == plast) {
        const device float* x_part = x + (ulong)p0 * (ulong)TT * (ulong)N;
        for (uint blk = 0u; blk < N; blk += 512u) {
            const uint col = blk + lane * 16u;
            const uint byte_off = (col >> 2u) * 3u;
            uint wa[RPS], wb[RPS], wc[RPS];
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint row = base_row + r;
                if (row < M) {
                    const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
                    wa[r] = words[0]; wb[r] = words[1]; wc[r] = words[2];
                } else { wa[r] = wb[r] = wc[r] = 0u; }
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device float4* vx = (const device float4*)(x_part + (ulong)t * N + col);
                const float4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
                #pragma unroll
                for (uint r = 0u; r < RPS; ++r) {
                    const uint a = wa[r], b = wb[r], c = wc[r];
                    const float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                    const float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                    const float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                    const float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                    acc[r][t] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                }
            }
        }
    } else {
        for (uint blk = 0u; blk < N; blk += 512u) {
            const uint col = blk + lane * 16u;
            const uint byte_off = (col >> 2u) * 3u;
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                uint pr = (uint)tg_part8[row >> 3u];
                const device float* x_part = x + (ulong)pr * (ulong)TT * (ulong)N;
                const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
                const uint a = words[0], b = words[1], c = words[2];
                const float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                const float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                const float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                const float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device float4* vx = (const device float4*)(x_part + (ulong)t * N + col);
                    acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        uint row = base_row + r;
        if (row >= M) break;
        float sc = (float)scales[row];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            float s = simd_sum(acc[r][t]) * sc;
            if (lane == 0u) out[(ulong)t * M + row] = (bfloat)s;
        }
    }
}

#define DEF_M5_LM6_FUSED(TT, SG, RPS) \
kernel void m5_lm6_fused_t##TT##_bf16( \
    const device float* x [[buffer(0)]], const device uchar* data [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]], \
    const device uchar* tg_part8 [[buffer(4)]], device bfloat* out [[buffer(5)]], \
    constant M5Dims4& d [[buffer(6)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup half tg_lut[64]; impl_m5_lm6_fused_bf16<TT, SG, RPS>(x, data, scales, book, tg_part8, out, d.M, d.K, tg, tid, sg, lane, tg_lut); }

// High-occupancy T=1 FusedLM6 (single-row streaming, zero 12-reg preload!)
// Large (M > 4096, e.g. qkv_gate [18432, 3072]): SG=8, RPS=4 (256 threads/TG = 32 rows/TG)
// Small (M <= 4096, e.g. gdp_wo, dsa_wq, dsa_wo): SG=4, RPS=2 (128 threads/TG = 8 rows/TG)
template <uint SG, uint RPS>
inline void impl_m5_lm6_fused_t1_bf16(
    const device float* x,
    const device uchar* data,
    const device half*  scales,
    const device half*  book,
    const device uchar* tg_part8,
    device bfloat*      out,
    uint M,
    uint N,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* tg_lut
) {
    const uint stride_b = (N * 6u) >> 3u;
    const uint base_row = (tg_idx * SG + sg_id) * RPS;
    if (tid < 64u) tg_lut[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base_row >= M) return;

    float acc[RPS];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) acc[r] = 0.0f;

    const uint p0 = (uint)tg_part8[base_row >> 3u];
    const uint plast = (uint)tg_part8[min(base_row + RPS - 1u, M - 1u) >> 3u];
    if (p0 == plast) {
        const device float* x_part = x + (ulong)p0 * (ulong)N;
        for (uint blk = 0u; blk < N; blk += 512u) {
            const uint col = blk + lane * 16u;
            const uint byte_off = (col >> 2u) * 3u;
            const device float4* vx = (const device float4*)(x_part + col);
            const float4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
                const uint a = words[0], b = words[1], c = words[2];
                const float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                const float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                const float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                const float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                acc[r] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
            }
        }
    } else {
        for (uint blk = 0u; blk < N; blk += 512u) {
            const uint col = blk + lane * 16u;
            const uint byte_off = (col >> 2u) * 3u;
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                uint pr = (uint)tg_part8[row >> 3u];
                const device float4* vx = (const device float4*)(x + (ulong)pr * N + col);
                const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
                const uint a = words[0], b = words[1], c = words[2];
                const float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                const float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                const float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                const float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                acc[r] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        uint row = base_row + r;
        if (row >= M) break;
        float s = simd_sum(acc[r]) * (float)scales[row];
        if (lane == 0u) out[row] = (bfloat)s;
    }
}

kernel void m5_lm6_fused_t1_large_bf16(
    const device float* x [[buffer(0)]], const device uchar* data [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]],
    const device uchar* tg_part8 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant M5Dims4& d [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup half tg_lut[64]; impl_m5_lm6_fused_t1_bf16<8u, 4u>(x, data, scales, book, tg_part8, out, d.M, d.K, tg, tid, sg, lane, tg_lut); }

kernel void m5_lm6_fused_t1_small_bf16(
    const device float* x [[buffer(0)]], const device uchar* data [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]],
    const device uchar* tg_part8 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant M5Dims4& d [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup half tg_lut[64]; impl_m5_lm6_fused_t1_bf16<4u, 2u>(x, data, scales, book, tg_part8, out, d.M, d.K, tg, tid, sg, lane, tg_lut); }

DEF_M5_LM6_FUSED(1, 2, 4)
DEF_M5_LM6_FUSED(2, 4, 2)
DEF_M5_LM6_FUSED(3, 4, 2)
DEF_M5_LM6_FUSED(4, 4, 2)
DEF_M5_LM6_FUSED(5, 2, 4)
DEF_M5_LM6_FUSED(6, 2, 4)
DEF_M5_LM6_FUSED(7, 2, 3)
DEF_M5_LM6_FUSED(8, 2, 3)

// Raw LM6 FP32-output GEMV (for non-Cert5p1 output.weight / DraftHead, TG=128 = 4 SGs x 2 rows = 8 rows/TG)
template <uint TT>
inline void impl_m5_lm6_f32(
    const device float* x,
    const device uchar* data,
    const device half*  scales,
    const device half*  book,
    device float*       out,
    uint M,
    uint N,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* tg_lut
) {
    const uint stride_b = (N * 6u) >> 3u;
    const uint base_row = (tg_idx * 4u + sg_id) * 2u;
    if (tid < 64u) tg_lut[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base_row >= M) return;

    float acc[2][TT];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[r][t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 512u) {
        const uint col = blk + lane * 16u;
        const uint byte_off = (col >> 2u) * 3u;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            uint row = base_row + r;
            if (row >= M) break;
            const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
            const uint a = words[0], b = words[1], c = words[2];
            const float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
            const float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
            const float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
            const float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device float4* vx = (const device float4*)(x + (ulong)t * N + col);
                acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        uint row = base_row + r;
        if (row >= M) break;
        float sc = (float)scales[row];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            float s = simd_sum(acc[r][t]) * sc;
            if (lane == 0u) out[(ulong)t * M + row] = s;
        }
    }
}

#define DEF_M5_LM6_F32(TT) \
kernel void m5_lm6_t##TT##_f32( \
    const device float* x [[buffer(0)]], const device uchar* data [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]], \
    device float* out [[buffer(4)]], constant M5Dims4& d [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup half tg_lut[64]; impl_m5_lm6_f32<TT>(x, data, scales, book, out, d.M, d.K, tg, tid, sg, lane, tg_lut); }

DEF_M5_LM6_F32(1)
DEF_M5_LM6_F32(2)
DEF_M5_LM6_F32(3)
DEF_M5_LM6_F32(4)
DEF_M5_LM6_F32(5)
DEF_M5_LM6_F32(6)
DEF_M5_LM6_F32(7)
DEF_M5_LM6_F32(8)

// Cert5p1LM6 exact full-row FP32 GEMV (aligned 32-bit hi5_u32 for N%1024==0, fallback N%512==0)
template <uint TT>
inline void impl_m5_cert5p1_full_f32(
    const device float* x,
    const device uint*  hi5_u32,
    const device uint*  lo1_u32,
    const device half*  scales,
    const device half*  book,
    device float*       out,
    uint M,
    uint N,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* tg_book
) {
    const uint base_row = (tg_idx * 4u + sg_id) * 2u;
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base_row >= M) return;

    float acc[2][TT];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc[r][t] = 0.0f;

    const uint rlo1 = N >> 5u;
    if ((N & 1023u) == 0u) {
        const uint ru32 = (N >> 5u) * 5u;
        for (uint blk = 0u; blk < N; blk += 1024u) {
            const uint col = blk + lane * 32u;
            const uint w_off = (blk >> 5u) * 5u + lane * 5u;
            const uint l_off = (blk >> 5u) + lane;
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
                uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                uint h[32] = {
                    w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                    (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                    (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                    ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                    (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                    (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                    (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                    (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
                };
                uint b32 = lo1_u32[(ulong)row * rlo1 + l_off];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    uint p0 = g * 4u;
                    float4 wv = float4(
                        tg_book[(h[p0 + 0u] << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h[p0 + 1u] << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h[p0 + 2u] << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h[p0 + 3u] << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                    );
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) {
                        const device float4* vx = (const device float4*)(x + (ulong)t * N + col + p0);
                        acc[r][t] += dot(vx[0], wv);
                    }
                }
            }
        }
    } else {
        const uint ru16 = (N >> 4u) * 5u;
        const device ushort* hi5_u16 = (const device ushort*)hi5_u32;
        for (uint blk = 0u; blk < N; blk += 512u) {
            const uint col = blk + lane * 16u;
            const uint u_off = (blk >> 4u) * 5u + lane * 5u;
            const uint l_off = col >> 5u;
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                const device ushort* p = hi5_u16 + (ulong)row * ru16 + u_off;
                uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
                uint w32 = lo1_u32[(ulong)row * rlo1 + l_off];
                uint b16 = (lane & 1u) ? (w32 >> 16u) : (w32 & 0xFFFFu);
                float4 w0 = float4(
                    tg_book[((u0 & 31u)<<1u)|((b16>>0u)&1u)], tg_book[(((u0>>5u)&31u)<<1u)|((b16>>1u)&1u)],
                    tg_book[(((u0>>10u)&31u)<<1u)|((b16>>2u)&1u)], tg_book[((((u0>>15u)|(u1<<1u))&31u)<<1u)|((b16>>3u)&1u)]
                );
                float4 w1 = float4(
                    tg_book[(((u1>>4u)&31u)<<1u)|((b16>>4u)&1u)], tg_book[(((u1>>9u)&31u)<<1u)|((b16>>5u)&1u)],
                    tg_book[((((u1>>14u)|(u2<<2u))&31u)<<1u)|((b16>>6u)&1u)], tg_book[(((u2>>3u)&31u)<<1u)|((b16>>7u)&1u)]
                );
                float4 w2 = float4(
                    tg_book[(((u2>>8u)&31u)<<1u)|((b16>>8u)&1u)], tg_book[((((u2>>13u)|(u3<<3u))&31u)<<1u)|((b16>>9u)&1u)],
                    tg_book[(((u3>>2u)&31u)<<1u)|((b16>>10u)&1u)], tg_book[(((u3>>7u)&31u)<<1u)|((b16>>11u)&1u)]
                );
                float4 w3 = float4(
                    tg_book[((((u3>>12u)|(u4<<4u))&31u)<<1u)|((b16>>12u)&1u)], tg_book[(((u4>>1u)&31u)<<1u)|((b16>>13u)&1u)],
                    tg_book[(((u4>>6u)&31u)<<1u)|((b16>>14u)&1u)], tg_book[(((u4>>11u)&31u)<<1u)|((b16>>15u)&1u)]
                );
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device float4* vx = (const device float4*)(x + (ulong)t * N + col);
                    acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        uint row = base_row + r;
        if (row >= M) break;
        float sc = (float)scales[row];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            float s = simd_sum(acc[r][t]) * sc;
            if (lane == 0u) out[(ulong)t * M + row] = s;
        }
    }
}

#define DEF_M5_CERT5P1_FULL(TT) \
kernel void m5_cert5p1_full_t##TT##_f32( \
    const device float* x [[buffer(0)]], const device uint* hi5 [[buffer(1)]], \
    const device uint* lo1 [[buffer(2)]], const device half* scales [[buffer(3)]], \
    const device half* book [[buffer(4)]], device float* out [[buffer(5)]], \
    constant M5Dims4& d [[buffer(6)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup half tg_book[64]; impl_m5_cert5p1_full_f32<TT>(x, hi5, lo1, scales, book, out, d.M, d.K, tg, tid, sg, lane, tg_book); }

DEF_M5_CERT5P1_FULL(1)
DEF_M5_CERT5P1_FULL(2)
DEF_M5_CERT5P1_FULL(3)
DEF_M5_CERT5P1_FULL(4)
DEF_M5_CERT5P1_FULL(5)
DEF_M5_CERT5P1_FULL(6)
DEF_M5_CERT5P1_FULL(7)
DEF_M5_CERT5P1_FULL(8)

// Certified 5+1 Pruned LM Head (exact argmax, dual-issue half4 FMA Pass-1, 5/6 DRAM, ~0.9ms on 262K!)
// 1. Cast x_f32 [T, N] -> x_f16 [T, N] and compute x_norm[t] = ||x_f32[t]||_2. Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void m5_cert5p1_f32_to_f16_norm(
    const device float* x_f32  [[buffer(0)]],
    device half*        x_f16  [[buffer(1)]],
    device float*       x_norm [[buffer(2)]],
    constant uint&      N      [[buffer(3)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const ulong base = (ulong)t * N;
    float sq = 0.0f;
    for (uint i = tid; i < N; i += 256u) {
        float v = x_f32[base + i];
        x_f16[base + i] = (half)v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
        if (lane == 0u) x_norm[t] = sqrt(tot);
    }
}

// 2. Score K_seed static seeds + optional per-token extra_seed[t] (drafted guess) in exact 6-bit FP32,
//    then apply optional log_margin = as_type<float>(d.aux) (<= 0, e.g. temp*log(min_p)) -> thresh[t].
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void m5_cert5p1_seed_thresh(
    const device float* x_f32       [[buffer(0)]],
    const device uint*  hi5_u32     [[buffer(1)]],
    const device uint*  lo1_u32     [[buffer(2)]],
    const device half*  scales      [[buffer(3)]],
    const device half*  book        [[buffer(4)]],
    const device int*   seed_ids    [[buffer(5)]],
    device float*       thresh      [[buffer(6)]],
    constant M5Dims4&   d           [[buffer(7)]], // M=K_seed, K=N, aux=as_type<uint>(log_margin)
    const device int*   extra_seeds [[buffer(8)]], // [T] per-token extra seed ID (<0 -> none)
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k_seed = d.M;
    const uint N = d.K;
    const float log_margin = as_type<float>(d.aux);
    const int ex_id = extra_seeds[t];
    const uint tot_seeds = k_seed + ((ex_id >= 0) ? 1u : 0u);
    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* xt = x_f32 + (ulong)t * N;
    float best = -1e30f;
    for (uint si = sg; si < tot_seeds; si += 8u) {
        uint row = (si < k_seed) ? (uint)seed_ids[si] : (uint)ex_id;
        float acc = 0.0f;
        for (uint blk = 0u; blk < N; blk += 1024u) {
            uint col = blk + lane * 32u;
            uint w_off = (blk >> 5u) * 5u + lane * 5u;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            uint h[32] = {
                w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
            };
            uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                uint p0 = g * 4u;
                float4 wv = float4(
                    tg_book[(h[p0 + 0u] << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                    tg_book[(h[p0 + 1u] << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                    tg_book[(h[p0 + 2u] << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                    tg_book[(h[p0 + 3u] << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                );
                const device float4* vx = (const device float4*)(xt + col + p0);
                acc += dot(vx[0], wv);
            }
        }
        float val = simd_sum(acc) * (float)scales[row];
        if (val > best) best = val;
    }
    threadgroup float red[8];
    if (lane == 0u) red[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max(lane < 8u ? red[lane] : -1e30f);
        if (lane == 0u) thresh[t] = m + log_margin;
    }
}

// 3. Certified 5+1 Pruned GEMV (N % 1024 == 0): SG=4, RPS=4 (T<=4) or RPS=2 (T=5..8), 128 threads/TG.
template <uint TT, uint RPS>
inline void impl_m5_cert5p1_pruned_f32(
    const device float* x_f32,
    const device half*  x_f16,
    const device uint*  hi5_u32,
    const device uint*  lo1_u32,
    const device half*  scales,
    const device half*  book,
    const device float* thresh_arr,
    const device half*  row_r2,
    const device float* x_norm,
    device float*       out,
    uint M,
    uint N,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* tg_book,
    threadgroup half* tg_mid
) {
    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;
    const uint base_row = (tg_idx * 4u + sg_id) * RPS;
    if (tid < 64u) tg_book[tid] = book[tid];
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base_row >= M) return;

    float thresh[TT], xn[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { thresh[t] = thresh_arr[t]; xn[t] = x_norm[t]; }

    float acc_c[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc_c[r][t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            uint row = base_row + r;
            if (row >= M) break;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            uint h[32] = {
                w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
            };
            half4 hc[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                half4 mv = half4(tg_mid[h[g * 4u]], tg_mid[h[g * 4u + 1u]], tg_mid[h[g * 4u + 2u]], tg_mid[h[g * 4u + 3u]]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device half4* vx = (const device half4*)(x_f16 + (ulong)t * N + col + g * 4u);
                    hc[t] = fma(vx[0], mv, hc[t]);
                }
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t)
                acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        uint row = base_row + r;
        if (row >= M) break;
        float sc = (float)scales[row];
        float rr = (float)row_r2[row];
        uint surv = 0u;
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            if (simd_sum(acc_c[r][t]) * sc + rr * xn[t] + 5e-2f >= thresh[t]) surv |= (1u << t);
            else if (lane == 0u) out[(ulong)t * M + row] = -1e30f;
        }
        if (surv) {
            float ea[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) ea[t] = 0.0f;
            for (uint blk = 0u; blk < N; blk += 1024u) {
                uint col = blk + lane * 32u;
                uint w_off = (blk >> 5u) * 5u + lane * 5u;
                const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
                uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                uint h[32] = {
                    w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                    (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                    (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                    ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                    (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                    (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                    (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                    (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
                };
                uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    uint p0 = g * 4u;
                    float4 wv = float4(
                        tg_book[(h[p0 + 0u] << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h[p0 + 1u] << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h[p0 + 2u] << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h[p0 + 3u] << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                    );
                    #pragma unroll
                    for (uint t = 0u; t < TT; ++t) if (surv & (1u << t)) {
                        const device float4* vx = (const device float4*)(x_f32 + (ulong)t * N + col + p0);
                        ea[t] += dot(vx[0], wv);
                    }
                }
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) if (surv & (1u << t)) {
                float el = simd_sum(ea[t]) * sc;
                if (lane == 0u) out[(ulong)t * M + row] = el;
            }
        }
    }
}

#define DEF_M5_CERT5P1_PRUNED(TT, RPS) \
kernel void m5_cert5p1_pruned_t##TT##_f32( \
    const device float* x_f32 [[buffer(0)]], const device half* x_f16 [[buffer(1)]], \
    const device uint* hi5 [[buffer(2)]], const device uint* lo1 [[buffer(3)]], \
    const device half* scales [[buffer(4)]], const device half* book [[buffer(5)]], \
    const device float* thresh [[buffer(6)]], const device half* row_r2 [[buffer(7)]], \
    const device float* x_norm [[buffer(8)]], device float* out [[buffer(9)]], \
    constant M5Dims4& d [[buffer(10)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_book[64]; \
    threadgroup half tg_mid[32]; \
    impl_m5_cert5p1_pruned_f32<TT, RPS>(x_f32, x_f16, hi5, lo1, scales, book, thresh, row_r2, x_norm, out, d.M, d.K, tg, tid, sg, lane, tg_book, tg_mid); \
}

DEF_M5_CERT5P1_PRUNED(1, 4)
DEF_M5_CERT5P1_PRUNED(2, 4)
DEF_M5_CERT5P1_PRUNED(3, 4)
DEF_M5_CERT5P1_PRUNED(4, 4)
DEF_M5_CERT5P1_PRUNED(5, 2)
DEF_M5_CERT5P1_PRUNED(6, 2)
DEF_M5_CERT5P1_PRUNED(7, 2)
DEF_M5_CERT5P1_PRUNED(8, 2)

// BF12-Exact -> FP32 output (router gate.weight [512, 3072], TG=128 = 4 SGs x 2 rows)
inline float m5_bf12_dec(uint sm_b, uint code, uint e_base) {
    const uint u = (code < 15u)
        ? ((((sm_b & 0x80u) << 8u) | ((e_base + code) << 7u) | (sm_b & 0x7Fu)) << 16u)
        : 0u;
    return as_type<float>(u);
}

template <uint TT>
inline void impl_m5_bf12_f32(
    const device bfloat* x,
    const device uint*   sm,
    const device uint*   c4,
    const device uint*   esc,
    const device uint*   row_ptr,
    device float*        y,
    uint M,
    uint K,
    uint e_base,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint k4 = K >> 2u;
    const uint k8 = K >> 3u;
    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint col = lane * 8u; col < K; col += 256u) {
        const uint col4 = col >> 2u, col8 = col >> 3u;
        const uint2 sm0 = *(const device uint2*)(sm + (ulong)r0 * k4 + col4);
        const uint cc0 = c4[(ulong)r0 * k8 + col8];
        const float4 w0a = float4(
            m5_bf12_dec(sm0.x & 0xFFu, cc0 & 15u, e_base),
            m5_bf12_dec((sm0.x >> 8u) & 0xFFu, (cc0 >> 4u) & 15u, e_base),
            m5_bf12_dec((sm0.x >> 16u) & 0xFFu, (cc0 >> 8u) & 15u, e_base),
            m5_bf12_dec(sm0.x >> 24u, (cc0 >> 12u) & 15u, e_base)
        );
        const float4 w0b = float4(
            m5_bf12_dec(sm0.y & 0xFFu, (cc0 >> 16u) & 15u, e_base),
            m5_bf12_dec((sm0.y >> 8u) & 0xFFu, (cc0 >> 20u) & 15u, e_base),
            m5_bf12_dec((sm0.y >> 16u) & 0xFFu, (cc0 >> 24u) & 15u, e_base),
            m5_bf12_dec(sm0.y >> 24u, cc0 >> 28u, e_base)
        );
        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has1) {
            const uint2 sm1 = *(const device uint2*)(sm + (ulong)(r0 + 1u) * k4 + col4);
            const uint cc1 = c4[(ulong)(r0 + 1u) * k8 + col8];
            w1a = float4(
                m5_bf12_dec(sm1.x & 0xFFu, cc1 & 15u, e_base),
                m5_bf12_dec((sm1.x >> 8u) & 0xFFu, (cc1 >> 4u) & 15u, e_base),
                m5_bf12_dec((sm1.x >> 16u) & 0xFFu, (cc1 >> 8u) & 15u, e_base),
                m5_bf12_dec(sm1.x >> 24u, (cc1 >> 12u) & 15u, e_base)
            );
            w1b = float4(
                m5_bf12_dec(sm1.y & 0xFFu, (cc1 >> 16u) & 15u, e_base),
                m5_bf12_dec((sm1.y >> 8u) & 0xFFu, (cc1 >> 20u) & 15u, e_base),
                m5_bf12_dec((sm1.y >> 16u) & 0xFFu, (cc1 >> 24u) & 15u, e_base),
                m5_bf12_dec(sm1.y >> 24u, cc1 >> 28u, e_base)
            );
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + col);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
            a0[t] += dot(x0, w0a) + dot(x1, w0b);
            if (has1) a1[t] += dot(x0, w1a) + dot(x1, w1b);
        }
    }
    const uint p0_a = row_ptr[r0], p1_a = row_ptr[r0 + 1u];
    const uint p0_b = has1 ? p1_a : 0u;
    const uint p1_b = has1 ? row_ptr[r0 + 2u] : 0u;
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        float s0 = simd_sum(a0[t]);
        float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            for (uint p = p0_a; p < p1_a; ++p) {
                uint ep = esc[p];
                s0 += as_type<float>(ep & 0xFFFF0000u) * (float)x[(ulong)t * K + (ep & 0xFFFFu)];
            }
            y[(ulong)t * M + r0] = s0;
            if (has1) {
                for (uint p = p0_b; p < p1_b; ++p) {
                    uint ep = esc[p];
                    s1 += as_type<float>(ep & 0xFFFF0000u) * (float)x[(ulong)t * K + (ep & 0xFFFFu)];
                }
                y[(ulong)t * M + r0 + 1u] = s1;
            }
        }
    }
}

#define DEF_M5_BF12_F32(TT) \
kernel void m5_bf12_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* sm [[buffer(1)]], \
    const device uint* c4 [[buffer(2)]], const device uint* esc [[buffer(3)]], \
    const device uint* row_ptr [[buffer(4)]], device float* y [[buffer(5)]], \
    constant M5Dims4& d [[buffer(6)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_m5_bf12_f32<TT>(x, sm, c4, esc, row_ptr, y, d.M, d.K, d.aux, tg, sg, lane); }

DEF_M5_BF12_F32(1)
DEF_M5_BF12_F32(2)
DEF_M5_BF12_F32(3)
DEF_M5_BF12_F32(4)
DEF_M5_BF12_F32(5)
DEF_M5_BF12_F32(6)
DEF_M5_BF12_F32(7)
DEF_M5_BF12_F32(8)

// Scaled BF16 -> FP32 GEMV (for indexer.weights_proj [4, 3072] with scale = (128*4)^-0.5, or router fallback scale=1.0)
struct M5ScaledDims {
    uint T;
    uint M;
    uint K;
    float scale;
};

template <uint TT>
inline void impl_m5_bf16_scaled_f32(
    const device bfloat* x,
    const device bfloat* w,
    device float*        y,
    uint M,
    uint K,
    float scale,
    uint tg_id,
    uint sg,
    uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const device bfloat* w0 = w + (ulong)r0 * K;
    const device bfloat* w1 = has1 ? (w0 + K) : w0;
    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint c = lane * 4u; c < K; c += 128u) {
        const float4 v0 = float4(*(const device bfloat4*)(w0 + c));
        float4 v1 = float4(0.0f);
        if (has1) v1 = float4(*(const device bfloat4*)(w1 + c));
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)t * K + c));
            a0[t] += dot(v0, xv);
            if (has1) a1[t] += dot(v1, xv);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]) * scale;
        const float s1 = simd_sum(a1[t]) * scale;
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_M5_BF16_SF32(TT) \
kernel void m5_bf16_scaled_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]], \
    device float* y [[buffer(2)]], constant M5ScaledDims& d [[buffer(3)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_m5_bf16_scaled_f32<TT>(x, w, y, d.M, d.K, d.scale, tg, sg, lane); }

DEF_M5_BF16_SF32(1)
DEF_M5_BF16_SF32(2)
DEF_M5_BF16_SF32(3)
DEF_M5_BF16_SF32(4)
DEF_M5_BF16_SF32(5)
DEF_M5_BF16_SF32(6)
DEF_M5_BF16_SF32(7)
DEF_M5_BF16_SF32(8)

// Q6_G64 / Q8_G64 -> FP32 output (in case output.weight / DraftHead is Q6/Q8 repacked)
template <uint TT>
inline void impl_m5_q8_f32(
    const device bfloat* x, const device uint* wq, const device bfloat* scales, const device bfloat* biases,
    device float* y, uint M, uint K, uint tg_id, uint sg, uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = K >> 2u, gpr = K >> 6u;
    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = has1 ? (sc0 + gpr) : sc0;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = has1 ? (bi0 + gpr) : bi0;
    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    const uint lg = lane >> 4u, lw = lane & 15u;
    for (uint col = 0u; col < K; col += 128u) {
        const uint c = col + lane * 4u;
        if (c < K) {
            const uint g = (col >> 6u) + lg, wi = (g << 4u) + lw;
            const uint p0 = w0[wi];
            const float s0 = (float)sc0[g], b0 = (float)bi0[g];
            const float4 q0 = float4((float)(p0 & 255u), (float)((p0 >> 8u) & 255u), (float)((p0 >> 16u) & 255u), (float)(p0 >> 24u));
            float4 q1 = float4(0.0f); float s1 = 0.0f, b1 = 0.0f;
            if (has1) {
                const uint p1 = w1[wi]; s1 = (float)sc1[g]; b1 = (float)bi1[g];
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
        const float s0 = simd_sum(a0[t]), s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_M5_Q8_F32(TT) \
kernel void m5_q8_g64_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], constant M5Dims4& d [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_m5_q8_f32<TT>(x, wq, scales, biases, y, d.M, d.K, tg, sg, lane); }

DEF_M5_Q8_F32(1) DEF_M5_Q8_F32(2) DEF_M5_Q8_F32(3) DEF_M5_Q8_F32(4)
DEF_M5_Q8_F32(5) DEF_M5_Q8_F32(6) DEF_M5_Q8_F32(7) DEF_M5_Q8_F32(8)

inline float m5_q6_dot16(uint u0, uint u1, uint u2, float4 x0, float4 x1, float4 x2, float4 x3) {
    float d = dot(float4((float)(u0 & 63u), (float)((u0 >> 6u) & 63u), (float)((u0 >> 12u) & 63u), (float)((u0 >> 18u) & 63u)), x0);
    const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    d += dot(float4((float)(c4 & 63u), (float)((c4 >> 6u) & 63u), (float)((c4 >> 12u) & 63u), (float)((c4 >> 18u) & 63u)), x1);
    const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    d += dot(float4((float)(c8 & 63u), (float)((c8 >> 6u) & 63u), (float)((c8 >> 12u) & 63u), (float)((c8 >> 18u) & 63u)), x2);
    const uint c12 = u2 >> 8u;
    d += dot(float4((float)(c12 & 63u), (float)((c12 >> 6u) & 63u), (float)((c12 >> 12u) & 63u), (float)((c12 >> 18u) & 63u)), x3);
    return d;
}

template <uint TT>
inline void impl_m5_q6_f32(
    const device bfloat* x, const device uint* wq, const device bfloat* scales, const device bfloat* biases,
    device float* y, uint M, uint K, uint tg_id, uint sg, uint lane
) {
    const uint r0 = tg_id * 8u + sg * 2u;
    if (r0 >= M) return;
    const bool has1 = (r0 + 1u) < M;
    const uint wpr = (K * 3u) >> 4u, gpr = K >> 6u;
    const device uint* w0 = wq + (ulong)r0 * wpr;
    const device uint* w1 = has1 ? (w0 + wpr) : w0;
    const device bfloat* sc0 = scales + (ulong)r0 * gpr;
    const device bfloat* sc1 = has1 ? (sc0 + gpr) : sc0;
    const device bfloat* bi0 = biases + (ulong)r0 * gpr;
    const device bfloat* bi1 = has1 ? (bi0 + gpr) : bi0;
    float a0[TT], a1[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint col = 0u; col < K; col += 512u) {
        const uint c = col + lane * 16u;
        if (c < K) {
            const uint g = c >> 6u, wi = (c >> 4u) * 3u;
            const uint u0 = w0[wi], u1 = w0[wi + 1u], u2 = w0[wi + 2u];
            const float s0 = (float)sc0[g], b0 = (float)bi0[g];
            const uint p0 = has1 ? w1[wi] : 0u, p1 = has1 ? w1[wi + 1u] : 0u, p2 = has1 ? w1[wi + 2u] : 0u;
            const float s1 = has1 ? (float)sc1[g] : 0.0f, b1 = has1 ? (float)bi1[g] : 0.0f;
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) {
                const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + c);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                const float4 xs = (x0 + x1) + (x2 + x3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                a0[t] += fma(m5_q6_dot16(u0, u1, u2, x0, x1, x2, x3), s0, xsum * b0);
                if (has1) a1[t] += fma(m5_q6_dot16(p0, p1, p2, x0, x1, x2, x3), s1, xsum * b1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {
        const float s0 = simd_sum(a0[t]), s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[(ulong)t * M + r0] = s0;
            if (has1) y[(ulong)t * M + r0 + 1u] = s1;
        }
    }
}

#define DEF_M5_Q6_F32(TT) \
kernel void m5_q6_g64_t##TT##_f32( \
    const device bfloat* x [[buffer(0)]], const device uint* wq [[buffer(1)]], \
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], constant M5Dims4& d [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { impl_m5_q6_f32<TT>(x, wq, scales, biases, y, d.M, d.K, tg, sg, lane); }

DEF_M5_Q6_F32(1) DEF_M5_Q6_F32(2) DEF_M5_Q6_F32(3) DEF_M5_Q6_F32(4)
DEF_M5_Q6_F32(5) DEF_M5_Q6_F32(6) DEF_M5_Q6_F32(7) DEF_M5_Q6_F32(8)

// ============================================================================
// Section 3: GDP 3-Step Householder Delta Product + O(1) Delta Journal & Replay
// ============================================================================
// Handles fused qkv_gate [T, H*128 + 3*H*128 + 3*H*64 + H*64] AND decay_beta [T, H + 3*H]
// directly with ZERO split copies!

struct M5GdpParams {
    uint L;      // T (1..8)
    uint H;      // 24
    uint save_delta; // 1 = write wlog/flog/klog/elog + out-of-place final state; 0 = in-place update!
    uint qkv_stride; // row stride of packed qkv_gate buffer (= H*(128+384+192+64) = 18432 for H=24)
};

kernel void m5_gdp_step_fused(
    const device bfloat* qkv_gate   [[buffer(0)]], // [L, qkv_stride] = [q | k | v | gate]
    const device bfloat* decay_beta [[buffer(1)]], // [L, 4*H] = [decay (H) | beta (3*H)]
    const device bfloat* conv       [[buffer(2)]], // [H*704, 4]
    const device bfloat* a_log      [[buffer(3)]], // [H]
    const device bfloat* dt         [[buffer(4)]], // [H]
    const device bfloat* o_norm_w   [[buffer(5)]], // [H*64]
    device bfloat*       window     [[buffer(6)]], // [3, H*704] (read & updated in-place if !save_delta)
    device float*        state      [[buffer(7)]], // [H, 128, 64] (read & updated in-place if !save_delta)
    device bfloat*       out        [[buffer(8)]], // [L, H*64]
    device bfloat*       win_log    [[buffer(9)]], // [L, H*704] (written when save_delta=1)
    device float*        f_log      [[buffer(10)]], // [L, H]
    device float*        k_log      [[buffer(11)]], // [L, H, 3, 128]
    device float*        e_log      [[buffer(12)]], // [L, H, 3, 64]
    device bfloat*       old_window [[buffer(13)]], // [3, H*704] snapshot saved before mutation when save_delta=1
    device float*        old_state  [[buffer(14)]], // [H, 128, 64] snapshot saved before mutation when save_delta=1
    constant M5GdpParams& p         [[buffer(15)]],
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint K = 128u, V = 64u, W = 4u * K + 3u * V; // 704
    const uint H = p.H;
    const uint L = p.L;
    const uint D = H * W;
    const uint lane = tid & 31u;
    const uint group = tid >> 5u;

    threadgroup float work[W], z[V];
    threadgroup float st_tg[32 * 65];
    float s[4][4];
    const uint ld_r = tid >> 4u;
    const uint ld_c = (tid & 15u) * 4u;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        ulong s_off = ((ulong)h * K + r * 32u + ld_r) * V + ld_c;
        float4 v4 = *(const device float4*)(state + s_off);
        if (p.save_delta) *(device float4*)(old_state + s_off) = v4;
        uint base_tg = ld_r * 65u + ld_c;
        st_tg[base_tg + 0u] = v4.x;
        st_tg[base_tg + 1u] = v4.y;
        st_tg[base_tg + 2u] = v4.z;
        st_tg[base_tg + 3u] = v4.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) s[r][c] = st_tg[lane * 65u + group + 16u * c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float hist[2][3];
    uint columns[2];
    #pragma unroll
    for (uint u = 0u; u < 2u; ++u) {
        uint j = tid + 512u * u;
        uint col = j < K ? (h * K + j)
                 : (j < 4u * K ? (H * K + h * 3u * K + j - K)
                               : (4u * H * K + h * 3u * V + j - 4u * K));
        columns[u] = col;
        if (j < W) {
            for (uint l = 0u; l < 3u; ++l) {
                bfloat wv = window[l * D + col];
                if (p.save_delta) old_window[l * D + col] = wv;
                hist[u][l] = (float)wv;
            }
        }
    }

    const uint q_off_base = 0u;
    const uint k_off_base = H * K;
    const uint v_off_base = 4u * H * K;
    const uint g_off_base = 4u * H * K + 3u * H * V;
    const uint qkv_s = p.qkv_stride;
    const uint db_s = 4u * H;

    for (uint t = 0u; t < L; ++t) {
        const device bfloat* row_qkv = qkv_gate + (ulong)t * qkv_s;
        const device bfloat* row_db = decay_beta + (ulong)t * db_s;
        const bool log_step = (p.save_delta != 0u) && (t + 1u < L);

        #pragma unroll
        for (uint u = 0u; u < 2u; ++u) {
            uint j = tid + 512u * u, col = columns[u];
            if (j < W) {
                float x = (j < K) ? (float)row_qkv[q_off_base + col]
                        : ((j < 4u * K) ? (float)row_qkv[k_off_base + col - H * K]
                                        : (float)row_qkv[v_off_base + col - 4u * H * K]);
                if (log_step) win_log[(ulong)t * D + col] = (bfloat)x;
                float sum = 0.0f;
                #pragma unroll
                for (uint l = 0u; l < 3u; ++l) sum += hist[u][l] * (float)conv[col * 4u + l];
                sum += x * (float)conv[col * 4u + 3u];
                work[j] = (float)(bfloat)(sum / (1.0f + exp(-sum)));
                hist[u][0] = hist[u][1]; hist[u][1] = hist[u][2]; hist[u][2] = x;
            }
        }
        float d = (float)row_db[h] + (float)dt[h];
        float forget = exp(-exp((float)a_log[h]) * (max(d, 0.0f) + log(1.0f + exp(-fabs(d)))));
        if (log_step && tid == 0u) f_log[(ulong)t * H + h] = forget;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r)
            for (uint c = 0u; c < 4u; ++c) s[r][c] *= forget;

        #pragma unroll
        for (uint step = 0u; step < 3u; ++step) {
            float key[4], nrm = 0.0f;
            for (uint r = 0u; r < 4u; ++r) {
                key[r] = work[(1u + step) * K + 32u * r + lane];
                nrm += key[r] * key[r];
            }
            float inv = rsqrt(simd_sum(nrm) + 1e-6f);
            for (uint r = 0u; r < 4u; ++r) key[r] *= inv;
            if (log_step && group == 0u) {
                ulong kb = ((ulong)t * H + h) * 3ul * K + step * K;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) k_log[kb + 32u * r + lane] = key[r];
            }
            float coef = 1.0f / (1.0f + exp(-(float)row_db[H + h * 3u + step]));
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float sum = 0.0f;
                for (uint r = 0u; r < 4u; ++r) sum += s[r][c] * key[r];
                float err = (work[4u * K + step * V + group + 16u * c] - simd_sum(sum)) * coef;
                if (log_step && lane == 0u) {
                    ulong eb = ((ulong)t * H + h) * 3ul * V + step * V;
                    e_log[eb + group + 16u * c] = err;
                }
                for (uint r = 0u; r < 4u; ++r) s[r][c] += key[r] * err;
            }
        }
        float nrm = 0.0f;
        for (uint r = 0u; r < 4u; ++r) nrm += work[32u * r + lane] * work[32u * r + lane];
        float inv = rsqrt(simd_sum(nrm) + 1e-6f) * rsqrt((float)K);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float sum = 0.0f;
            for (uint r = 0u; r < 4u; ++r) sum += work[32u * r + lane] * s[r][c];
            uint i = group + 16u * c;
            float y = (float)(bfloat)(simd_sum(sum) * inv);
            float g = (float)row_qkv[g_off_base + h * V + i];
            if (lane == 0u) z[i] = y * (g / (1.0f + exp(-g)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            float sc = rsqrt(simd_sum(z[lane] * z[lane] + z[32u + lane] * z[32u + lane]) / (float)V + 1e-5f);
            for (uint i = lane; i < V; i += 32u) {
                out[((ulong)t * H + h) * V + i] = (bfloat)(z[i] * sc * (float)o_norm_w[h * V + i]);
            }
        }
        if (t + 1u == L) {
            #pragma unroll
            for (uint u = 0u; u < 2u; ++u) {
                if (tid + 512u * u < W) {
                    for (uint l = 0u; l < 3u; ++l) window[l * D + columns[u]] = (bfloat)hist[u][l];
                }
            }
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) st_tg[lane * 65u + group + 16u * c] = s[r][c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint base_tg = ld_r * 65u + ld_c;
                ulong s_off = ((ulong)h * K + r * 32u + ld_r) * V + ld_c;
                *(device float4*)(state + s_off) = float4(
                    st_tg[base_tg + 0u], st_tg[base_tg + 1u], st_tg[base_tg + 2u], st_tg[base_tg + 3u]
                );
                if (r < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (L > 1u && t + 1u < L) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Replay `count` logged GDP rank-3 deltas from `old_state` -> `state` (and window) in ONE CB!
kernel void m5_gdp_replay_deltas(
    const device float* old_state [[buffer(0)]],
    const device float* f_log     [[buffer(1)]],
    const device float* k_log     [[buffer(2)]],
    const device float* e_log     [[buffer(3)]],
    device float*       out_state [[buffer(4)]],
    constant M5Dims4&   d         [[buffer(5)]], // T=count, M=H
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint K = 128u, V = 64u;
    const uint H = d.M;
    const uint count = d.T;
    const uint row0 = tid >> 4u;
    const uint col4 = (tid & 15u) * 4u;

    float4 s[8];
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        uint r = row0 + g * 16u;
        s[g] = *(const device float4*)(old_state + ((ulong)h * K + r) * V + col4);
    }
    threadgroup float tg_k[3 * K];
    threadgroup float4 tg_e[3 * 16];

    for (uint t = 0u; t < count; ++t) {
        float forget = f_log[(ulong)t * H + h];
        ulong kb = ((ulong)t * H + h) * 3ul * K;
        ulong eb = ((ulong)t * H + h) * 3ul * V;
        for (uint i = tid; i < 3u * K; i += 256u) tg_k[i] = k_log[kb + i];
        if (tid < 48u) tg_e[tid] = *(const device float4*)(e_log + eb + tid * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c_idx = tid & 15u;
        float4 e0 = tg_e[0u * 16u + c_idx];
        float4 e1 = tg_e[1u * 16u + c_idx];
        float4 e2 = tg_e[2u * 16u + c_idx];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            uint r = row0 + g * 16u;
            float4 cur = s[g] * forget;
            cur += tg_k[0u * K + r] * e0;
            cur += tg_k[1u * K + r] * e1;
            cur += tg_k[2u * K + r] * e2;
            s[g] = cur;
        }
        if (t + 1u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        uint r = row0 + g * 16u;
        *(device float4*)(out_state + ((ulong)h * K + r) * V + col4) = s[g];
    }
}

kernel void m5_gdp_replay_window(
    const device bfloat* old_win [[buffer(0)]], // [3, D]
    const device bfloat* win_log [[buffer(1)]], // [L, D]
    device bfloat*       out_win [[buffer(2)]], // [3, D]
    constant M5Dims4&    d       [[buffer(3)]], // T=count, M=D
    uint gid [[thread_position_in_grid]]
) {
    const uint D = d.M;
    const uint count = d.T;
    if (gid >= D) return;
    #pragma unroll
    for (uint l = 0u; l < 3u; ++l) {
        uint src_idx = count + l;
        out_win[(ulong)l * D + gid] = (src_idx < 3u)
            ? old_win[(ulong)src_idx * D + gid]
            : win_log[(ulong)(src_idx - 3u) * D + gid];
    }
}

// ============================================================================
// Section 4: DSA FP8 Pack/Append, FP8 Round, Indexer, Radix Top-K, Shared MQA
// ============================================================================

inline uchar m5_f32_to_e4m3fn(float v) {
    v = clamp(v, -448.0f, 448.0f);
    uint bits = as_type<uint>(v);
    uint sign = (bits >> 24u) & 0x80u;
    uint abs_b = bits & 0x7FFFFFFFu;
    if (abs_b < 0x3C800000u) {
        uint m = (uint)rint(fabs(v) * 512.0f);
        return (uchar)(sign | m);
    }
    uint e4 = ((abs_b >> 23u) & 0xFFu) - 120u;
    uint mant23 = abs_b & 0x7FFFFFu;
    uint lsb = (mant23 >> 20u) & 1u;
    uint rounded = ((e4 << 23u) | mant23) + (0x7FFFFu + lsb);
    uint code = min(rounded >> 20u, 0x7Eu);
    return (uchar)(sign | code);
}

inline float m5_e4m3fn_to_f32(uchar b) {
    ushort u = (ushort)b;
    return (float)as_type<half>((ushort)(((u & 127u) << 7u) | ((u & 128u) << 8u))) * 256.0f;
}

struct M5AppendParams {
    uint T;
    uint D;       // e.g. 256 for K/V, 128 for indexer K
    uint pos;     // write start position in cache
    uint stride;  // input row stride (>= D; e.g. 512 for fused KV, D for contiguous)
    uint col_off; // column offset in input row (0 for K, 256 for V)
};

// Grid: (T * (D / 128), 1, 1), TG: (32, 1, 1) — 1 SIMD group per 128-element FP8 block!
kernel void m5_pack_fp8_append_128(
    const device bfloat* x         [[buffer(0)]],
    device uchar*        dst_codes [[buffer(1)]], // [cap, D]
    device uchar*        dst_scale [[buffer(2)]], // [cap, D/128]
    constant M5AppendParams& p     [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint n_blk = p.D >> 7u;
    const uint t = tg_id / n_blk;
    const uint blk = tg_id - t * n_blk;
    const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * p.stride + p.col_off + blk * 128u + lane * 4u);
    float4 v = float4(xp[0]);
    float m = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    float peak = simd_max(m) * (1.0f / 448.0f);
    uint s_u32 = (as_type<uint>(peak) + 0x7FFFFFu) & 0x7F800000u;
    if (s_u32 == 0u) s_u32 = 0x3F800000u;
    float inv_s = 1.0f / as_type<float>(s_u32);
    uchar4 packed = uchar4(
        m5_f32_to_e4m3fn(v.x * inv_s),
        m5_f32_to_e4m3fn(v.y * inv_s),
        m5_f32_to_e4m3fn(v.z * inv_s),
        m5_f32_to_e4m3fn(v.w * inv_s)
    );
    const ulong row = (ulong)(p.pos + t);
    *(device uchar4*)(dst_codes + row * p.D + blk * 128u + lane * 4u) = packed;
    if (lane == 0u) dst_scale[row * n_blk + blk] = (uchar)(s_u32 >> 23u);
}

// BF16 cache append fallback (when fp8_kv=False). Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void m5_bf16_append(
    const device bfloat* x   [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant M5AppendParams& p [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const device bfloat* src = x + (ulong)t * p.stride + p.col_off;
    device bfloat* d = dst + (ulong)(p.pos + t) * p.D;
    for (uint i = tid; i < p.D; i += 256u) d[i] = src[i];
}

// In-place FP8 E4M3FN block-128 rounding for indexer query `iq` [T*H, 128]
// Grid: (T * H, 1, 1), TG: (32, 1, 1).
kernel void m5_fp8_round_128_inplace_bf16(
    device bfloat* x [[buffer(0)]],
    uint blk  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device bfloat4* xp = (device bfloat4*)(x + (ulong)blk * 128u + lane * 4u);
    float4 v = float4(xp[0]);
    float m = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    float peak = simd_max(m) * (1.0f / 448.0f);
    uint s_u32 = (as_type<uint>(peak) + 0x7FFFFFu) & 0x7F800000u;
    if (s_u32 == 0u) s_u32 = 0x3F800000u;
    float s = as_type<float>(s_u32);
    float inv_s = 1.0f / s;
    xp[0] = bfloat4(
        (bfloat)(m5_e4m3fn_to_f32(m5_f32_to_e4m3fn(v.x * inv_s)) * s),
        (bfloat)(m5_e4m3fn_to_f32(m5_f32_to_e4m3fn(v.y * inv_s)) * s),
        (bfloat)(m5_e4m3fn_to_f32(m5_f32_to_e4m3fn(v.z * inv_s)) * s),
        (bfloat)(m5_e4m3fn_to_f32(m5_f32_to_e4m3fn(v.w * inv_s)) * s)
    );
}

// Coalesced uint32 FP8 E4M3FN indexer scorer (D=128, H=4, T=1..8, E8M0 scale).
// Grid: (ceil(n_keys / 8), 1, 1), TG: (256, 1, 1).
struct M5IndexParams {
    uint pos0;
    uint n_keys;
    uint stride;
    uint H;
};

template <uint TT>
inline void impl_m5_index_u32(
    const device bfloat* q,
    const device uchar*  k,
    const device uchar*  k_scale,
    const device float*  weights,
    device float*        scores,
    M5IndexParams p,
    uint tg_x,
    uint tid,
    threadgroup float* tg_q,
    threadgroup float* tg_w
) {
    constexpr uint KPG = 8u;
    constexpr uint H = 4u;
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint j = tg_x * KPG + sg;

    for (uint i = tid; i < TT * H * 128u; i += KPG * 32u) tg_q[i] = (float)q[i];
    for (uint i = tid; i < TT * H; i += KPG * 32u) tg_w[i] = weights[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (j >= p.n_keys) return;
    const float ks = as_type<float>(((uint)k_scale[j] + 8u) << 23u);
    const uint packed = ((const device uint*)(k + (ulong)j * 128ul))[lane];
    const ushort b0 = (ushort)(packed & 255u);
    const ushort b1 = (ushort)((packed >> 8u) & 255u);
    const ushort b2 = (ushort)((packed >> 16u) & 255u);
    const ushort b3 = (ushort)((packed >> 24u) & 255u);
    const float4 kv = float4(
        (float)as_type<half>((ushort)(((b0 & 127u) << 7u) | ((b0 & 128u) << 8u))),
        (float)as_type<half>((ushort)(((b1 & 127u) << 7u) | ((b1 & 128u) << 8u))),
        (float)as_type<half>((ushort)(((b2 & 127u) << 7u) | ((b2 & 128u) << 8u))),
        (float)as_type<half>((ushort)(((b3 & 127u) << 7u) | ((b3 & 128u) << 8u)))
    );
    #pragma unroll
    for (uint tok = 0u; tok < TT; ++tok) {
        if (j > p.pos0 + tok) {
            if (lane == 0u) scores[(ulong)tok * p.stride + j] = -INFINITY;
            continue;
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < H; ++h) {
            uint qoff = (tok * H + h) * 128u + lane * 4u;
            float4 qv = *(const threadgroup float4*)(tg_q + qoff);
            float d = simd_sum(dot(kv, qv));
            sum += max(0.0f, d) * tg_w[tok * H + h];
        }
        if (lane == 0u) scores[(ulong)tok * p.stride + j] = sum * ks;
    }
}

#define DEF_M5_INDEX_U32(TT) \
kernel void m5_index_scores_u32_t##TT( \
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]], \
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]], \
    device float* scores [[buffer(4)]], constant M5IndexParams& p [[buffer(5)]], \
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]] \
) { threadgroup float tg_q[TT * 4u * 128u]; threadgroup float tg_w[TT * 4u]; impl_m5_index_u32<TT>(q, k, ks, w, scores, p, tg_x, tid, tg_q, tg_w); }

DEF_M5_INDEX_U32(1) DEF_M5_INDEX_U32(2) DEF_M5_INDEX_U32(3) DEF_M5_INDEX_U32(4)
DEF_M5_INDEX_U32(5) DEF_M5_INDEX_U32(6) DEF_M5_INDEX_U32(7) DEF_M5_INDEX_U32(8)

// Exact 4-pass IEEE-754 32-bit radix top-K (Grid: (T, 1, 1), TG: (256, 1, 1))
struct M5TopkParams {
    uint n_keys;
    uint stride;
    uint K;
    uint P;      // for parallel top-K (32)
    uint eq_cap; // for parallel top-K (8192)
};

kernel void m5_radix_topk_f32(
    const device float* scores  [[buffer(0)]],
    device uint*        out_ids [[buffer(1)]],
    constant M5TopkParams& p    [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NT = 256u;
    const uint n_keys = p.n_keys;
    const uint K = p.K;
    const device float* row_scores = scores + (ulong)row * p.stride;
    device uint* row_out = out_ids + (ulong)row * K;

    if (n_keys <= K) {
        for (uint j = tid; j < K; j += NT) row_out[j] = (j < n_keys) ? j : 0u;
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint scan_buf[9];
    threadgroup uint prefix_tg, rem_tg, gt_count_tg;
    if (tid == 0u) { prefix_tg = 0u; rem_tg = K; gt_count_tg = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        uint mask_hi = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
        uint pref = prefix_tg, rem = rem_tg;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < n_keys; j += NT) {
            uint bits = as_type<uint>(row_scores[j]);
            if (bits == 0x80000000u) bits = 0u;
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if ((key & mask_hi) == pref) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rbin = 255u - tid;
        uint c = atomic_load_explicit(&hist[rbin], memory_order_relaxed);
        uint sg_inc = simd_prefix_inclusive_sum(c);
        if (lane == 31u) scan_buf[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint inc_hi = sg_inc + scan_buf[sg];
        uint exc_hi = inc_hi - c;
        if (exc_hi < rem && inc_hi >= rem) {
            prefix_tg = pref | (rbin << shift);
            rem_tg = rem - exc_hi;
            gt_count_tg += exc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thr = prefix_tg, n_gt = gt_count_tg, need_eq = K - n_gt;
    uint gt_so_far = 0u, eq_so_far = 0u;
    for (uint base = 0u; base < n_keys; base += NT) {
        if (gt_so_far >= n_gt && eq_so_far >= need_eq) break;
        uint j = base + tid;
        bool is_gt = false, is_eq = false;
        if (j < n_keys) {
            uint bits = as_type<uint>(row_scores[j]);
            if (bits == 0x80000000u) bits = 0u;
            uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            is_gt = (key > thr);
            is_eq = (key == thr);
        }
        uint my_gt = (is_gt && gt_so_far < n_gt) ? 1u : 0u;
        uint my_eq = (is_eq && eq_so_far < need_eq) ? 1u : 0u;
        uint packed = my_gt | (my_eq << 16u);
        uint sg_ex = simd_prefix_exclusive_sum(packed);
        uint sg_tot = simd_sum(packed);
        if (lane == 0u) scan_buf[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
            if (lane == 7u) scan_buf[8] = ex + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = scan_buf[sg] + sg_ex;
        if (my_gt) {
            uint rank = gt_so_far + (off & 0xFFFFu);
            if (rank < n_gt) row_out[rank] = j;
        } else if (my_eq) {
            uint rank = eq_so_far + (off >> 16u);
            if (rank < need_eq) row_out[n_gt + rank] = j;
        }
        uint tot = scan_buf[8];
        gt_so_far += (tot & 0xFFFFu);
        eq_so_far += (tot >> 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4-stage parallel 11-bit histogram top-K for long contexts (>= 16K)
kernel void m5_topk_hist11_s1(
    const device float* scores    [[buffer(0)]],
    device uint*        part_hist [[buffer(1)]],
    constant M5TopkParams& pp     [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint NT = 256u;
    const uint tid = tid2.x;
    const uint p = tg_id.x, row = tg_id.y;
    const uint n_keys = pp.n_keys;
    if (n_keys <= pp.K) return;
    const uint chunk = (n_keys + pp.P - 1u) / pp.P;
    const uint s0 = min(p * chunk, n_keys), s1 = min(s0 + chunk, n_keys);
    const device float* row_scores = scores + (ulong)row * pp.stride;
    threadgroup atomic_uint hist[2048];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) atomic_store_explicit(&hist[tid + i * NT], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = s0 + tid; j < s1; j += NT) {
        uint bits = as_type<uint>(row_scores[j]);
        if (bits == 0x80000000u) bits = 0u;
        uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        atomic_fetch_add_explicit(&hist[key >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* dst = part_hist + ((ulong)row * pp.P + p) * 2048ul;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) dst[tid + i * NT] = atomic_load_explicit(&hist[tid + i * NT], memory_order_relaxed);
}

kernel void m5_topk_hist11_s2(
    const device uint* part_hist [[buffer(0)]],
    device uint*       meta      [[buffer(1)]],
    device uint*       tg_offs   [[buffer(2)]],
    constant M5TopkParams& pp    [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NT = 256u;
    const uint tid = tid2.x;
    const uint row = tg_id.y;
    const uint n_keys = pp.n_keys, K = pp.K, P = pp.P;
    if (n_keys <= K) {
        if (tid == 0u) { meta[row*4u]=0u; meta[row*4u+1u]=0u; meta[row*4u+2u]=0u; meta[row*4u+3u]=n_keys; }
        return;
    }
    const device uint* ph = part_hist + (ulong)row * P * 2048ul;
    threadgroup uint scan_buf[9], thr_tg, ngt_tg, neq_tg, tg_gt_cnt[32], tg_eq_cnt[32];
    if (tid == 0u) { thr_tg = 0u; ngt_tg = 0u; neq_tg = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gt_acc = 0u;
    for (uint blk = 0u; blk < 8u; ++blk) {
        uint rbin = 2047u - (blk * NT + tid);
        uint c = 0u;
        for (uint p = 0u; p < P; ++p) c += ph[(ulong)p * 2048ul + rbin];
        uint sg_inc = simd_prefix_inclusive_sum(c);
        if (lane == 31u) scan_buf[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
            if (lane == 7u) scan_buf[8] = ex + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint inc_hi = gt_acc + sg_inc + scan_buf[sg];
        uint exc_hi = inc_hi - c;
        if (exc_hi < K && inc_hi >= K) { thr_tg = rbin; ngt_tg = exc_hi; neq_tg = c; }
        gt_acc += scan_buf[8];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gt_acc >= K) break;
    }
    uint thr = thr_tg, p_idx = tid >> 3u, sub = tid & 7u, gt_part = 0u;
    if (p_idx < P) {
        const device uint* php = ph + (ulong)p_idx * 2048ul;
        for (uint b = thr + 1u + sub; b < 2048u; b += 8u) gt_part += php[b];
    }
    gt_part += simd_shuffle_xor(gt_part, 1u);
    gt_part += simd_shuffle_xor(gt_part, 2u);
    gt_part += simd_shuffle_xor(gt_part, 4u);
    if (sub == 0u && p_idx < P) { tg_gt_cnt[p_idx] = gt_part; tg_eq_cnt[p_idx] = ph[(ulong)p_idx * 2048ul + thr]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P) {
        uint go = simd_prefix_exclusive_sum(tg_gt_cnt[tid]);
        uint eo = simd_prefix_exclusive_sum(tg_eq_cnt[tid]);
        device uint* dst = tg_offs + ((ulong)row * P + tid) * 2ul;
        dst[0] = go; dst[1] = eo;
    }
    if (tid == 0u) { meta[row*4u]=thr; meta[row*4u+1u]=ngt_tg; meta[row*4u+2u]=neq_tg; meta[row*4u+3u]=n_keys; }
}

kernel void m5_topk_hist11_s3(
    const device float* scores  [[buffer(0)]],
    const device uint*  meta    [[buffer(1)]],
    const device uint*  tg_offs [[buffer(2)]],
    device uint*        gt_ids  [[buffer(3)]],
    device uint*        eq_keys [[buffer(4)]],
    device uint*        eq_ids  [[buffer(5)]],
    constant M5TopkParams& pp   [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NT = 256u;
    const uint tid = tid2.x;
    const uint p = tg_id.x, row = tg_id.y;
    const uint thr = meta[row*4u], n_eq = meta[row*4u+2u], n_keys = meta[row*4u+3u];
    if (n_keys <= pp.K) return;
    const uint gt_base = tg_offs[((ulong)row * pp.P + p) * 2ul + 0u];
    const uint eq_base = tg_offs[((ulong)row * pp.P + p) * 2ul + 1u];
    const bool collect_eq = (n_eq <= pp.eq_cap);
    const uint chunk = (n_keys + pp.P - 1u) / pp.P;
    const uint s0 = min(p * chunk, n_keys), s1 = min(s0 + chunk, n_keys);
    const device float* row_scores = scores + (ulong)row * pp.stride;
    device uint* row_gt = gt_ids + (ulong)row * pp.K;
    device uint* row_eqk = eq_keys + (ulong)row * pp.eq_cap;
    device uint* row_eqi = eq_ids + (ulong)row * pp.eq_cap;
    threadgroup uint scan_buf[9];
    uint gt_so_far = 0u, eq_so_far = 0u;
    for (uint base = s0; base < s1; base += NT) {
        uint j = base + tid, key = 0u;
        bool is_gt = false, is_eq = false;
        if (j < s1) {
            uint bits = as_type<uint>(row_scores[j]);
            if (bits == 0x80000000u) bits = 0u;
            key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            uint bin = key >> 21u;
            is_gt = (bin > thr);
            is_eq = collect_eq && (bin == thr);
        }
        uint packed = (is_gt ? 1u : 0u) | (is_eq ? (1u << 16u) : 0u);
        uint sg_ex = simd_prefix_exclusive_sum(packed);
        uint sg_tot = simd_sum(packed);
        if (lane == 0u) scan_buf[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
            if (lane == 7u) scan_buf[8] = ex + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = scan_buf[sg] + sg_ex;
        if (is_gt) row_gt[gt_base + gt_so_far + (off & 0xFFFFu)] = j;
        else if (is_eq) {
            uint pos = eq_base + eq_so_far + (off >> 16u);
            row_eqk[pos] = key; row_eqi[pos] = j;
        }
        uint tot = scan_buf[8];
        gt_so_far += (tot & 0xFFFFu);
        eq_so_far += (tot >> 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void m5_topk_hist11_s4(
    const device float* scores  [[buffer(0)]],
    const device uint*  meta    [[buffer(1)]],
    const device uint*  gt_ids  [[buffer(2)]],
    const device uint*  eq_keys [[buffer(3)]],
    const device uint*  eq_ids  [[buffer(4)]],
    device uint*        out_ids [[buffer(5)]],
    constant M5TopkParams& pp   [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint NT = 256u;
    const uint tid = tid2.x;
    const uint row = tg_id.y, K = pp.K;
    const uint thr_bin = meta[row*4u], n_gt = meta[row*4u+1u], n_eq = meta[row*4u+2u], n_keys = meta[row*4u+3u];
    device uint* row_out = out_ids + (ulong)row * K;
    if (n_keys <= K) {
        for (uint j = tid; j < K; j += NT) row_out[j] = (j < n_keys) ? j : 0u;
        return;
    }
    const device uint* row_gt = gt_ids + (ulong)row * K;
    for (uint j = tid; j < n_gt; j += NT) row_out[j] = row_gt[j];
    uint need = K - n_gt;
    if (need == 0u) return;
    bool compact = (n_eq <= pp.eq_cap);
    const device uint* row_eqk = eq_keys + (ulong)row * pp.eq_cap;
    const device uint* row_eqi = eq_ids + (ulong)row * pp.eq_cap;
    if (compact && n_eq == need) {
        for (uint j = tid; j < need; j += NT) row_out[n_gt + j] = row_eqi[j];
        return;
    }
    const device float* row_scores = scores + (ulong)row * pp.stride;
    threadgroup atomic_uint hist[128];
    threadgroup uint scan_buf[9], prefix_tg, rem_tg, eq_gt_tg;
    if (tid == 0u) { prefix_tg = thr_bin << 21u; rem_tg = need; eq_gt_tg = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 3u; ++pass) {
        uint shift = 14u - pass * 7u, mask_hi = (~0u << (21u - pass * 7u));
        uint pref = prefix_tg, rem = rem_tg;
        if (tid < 128u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (compact) {
            for (uint j = tid; j < n_eq; j += NT) {
                uint key = row_eqk[j];
                if ((key & mask_hi) == pref) atomic_fetch_add_explicit(&hist[(key >> shift) & 127u], 1u, memory_order_relaxed);
            }
        } else {
            for (uint j = tid; j < n_keys; j += NT) {
                uint bits = as_type<uint>(row_scores[j]);
                if (bits == 0x80000000u) bits = 0u;
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                if ((key & mask_hi) == pref) atomic_fetch_add_explicit(&hist[(key >> shift) & 127u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c = (tid < 128u) ? atomic_load_explicit(&hist[127u - tid], memory_order_relaxed) : 0u;
        uint sg_inc = simd_prefix_inclusive_sum(c);
        if (lane == 31u) scan_buf[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint inc_hi = sg_inc + scan_buf[sg], exc_hi = inc_hi - c;
        if (tid < 128u && exc_hi < rem && inc_hi >= rem) {
            prefix_tg = pref | ((127u - tid) << shift);
            rem_tg = rem - exc_hi;
            eq_gt_tg += exc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thr_key = prefix_tg, n_eq_gt = eq_gt_tg, need_tie = need - n_eq_gt;
    uint gt_so_far = 0u, tie_so_far = 0u, scan_len = compact ? n_eq : n_keys;
    for (uint base = 0u; base < scan_len; base += NT) {
        if (gt_so_far >= n_eq_gt && tie_so_far >= need_tie) break;
        uint i = base + tid, idx_val = i;
        bool is_gt = false, is_tie = false;
        if (i < scan_len) {
            uint key;
            if (compact) { key = row_eqk[i]; idx_val = row_eqi[i]; is_gt = (key > thr_key); is_tie = (key == thr_key); }
            else {
                uint bits = as_type<uint>(row_scores[i]);
                if (bits == 0x80000000u) bits = 0u;
                key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                if ((key >> 21u) == thr_bin) { is_gt = (key > thr_key); is_tie = (key == thr_key); }
            }
        }
        uint my_gt = (is_gt && gt_so_far < n_eq_gt) ? 1u : 0u;
        uint my_tie = (is_tie && tie_so_far < need_tie) ? 1u : 0u;
        uint packed = my_gt | (my_tie << 16u);
        uint sg_ex = simd_prefix_exclusive_sum(packed);
        uint sg_tot = simd_sum(packed);
        if (lane == 0u) scan_buf[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
            if (lane == 7u) scan_buf[8] = ex + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = scan_buf[sg] + sg_ex;
        if (my_gt) { uint rk = gt_so_far + (off & 0xFFFFu); if (rk < n_eq_gt) row_out[n_gt + rk] = idx_val; }
        else if (my_tie) { uint rk = tie_so_far + (off >> 16u); if (rk < need_tie) row_out[n_gt + n_eq_gt + rk] = idx_val; }
        uint tot = scan_buf[8];
        gt_so_far += (tot & 0xFFFFu); tie_so_far += (tot >> 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 16-head shared-KV MQA (D=256, G=16 -> TG=512, BK=128, W=16, R=2, HEADS=1).
// Supports FP8 E4M3FN/E8M0 (`block=128`) AND BF16 KV, dense & sparse (`topk`), Split-K `S=1` or `S=4`!
struct M5MqaParams {
    uint pos0;
    uint T;
    uint topk;
    uint sparse;
    uint splits; // 1 or 4
};

template <bool FP8, bool SPLIT>
inline void impl_m5_shared_mqa_d256(
    const device bfloat* q,
    const device void*   k_raw,
    const device uchar*  k_scale,
    const device void*   v_raw,
    const device uchar*  v_scale,
    const device uint*   ids,
    device void*         part_out_raw,
    device float*        part_stats,
    M5MqaParams p,
    uint2 tg_id,
    uint tid,
    threadgroup float* query,
    threadgroup float prob[16][128],
    threadgroup float* scale
) {
    constexpr uint D = 256u, G = 16u, BK = 128u, W = 16u, R = 2u;
    const uint lane = tid & 31u, group = tid >> 5u;
    const uint row = tg_id.x;
    const uint split = tg_id.y;
    const uint S = SPLIT ? p.splits : 1u;
    const uint end = p.pos0 + row + 1u;
    const bool ranked = (p.sparse != 0u) && (end > p.topk);
    const uint count = ranked ? p.topk : end;
    const uint r = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint c = ((lane >> 2u) & 2u) * 2u + (lane & 1u) * 2u;

    if (split * BK >= count) {
        if (SPLIT && lane == 0u) {
            part_stats[((row * S + split) * 16u + group) * 2u + 0u] = -1.e30f;
            part_stats[((row * S + split) * 16u + group) * 2u + 1u] = 0.0f;
        }
        return;
    }

    for (uint i = tid; i < 16u * D; i += G * 32u) {
        query[i] = (float)q[(ulong)row * 16u * D + i] * rsqrt((float)D);
    }
    simdgroup_float8x8 O[2][R];
    float peak = -1.e30f, mass = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h)
        #pragma unroll
        for (uint i = 0u; i < R; ++i) O[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uchar* k_u8 = (const device uchar*)k_raw;
    const device uchar* v_u8 = (const device uchar*)v_raw;
    const device bfloat* k_bf = (const device bfloat*)k_raw;
    const device bfloat* v_bf = (const device bfloat*)v_raw;

    for (uint base = split * BK; base < count; base += S * BK) {
        uint pos = base + group * 8u + r;
        uint idx = pos < count ? (ranked ? ids[(ulong)row * count + pos] : pos) : end;
        bool valid_k = idx < end;
        ulong key = (ulong)idx;
        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll_count(16)
        for (uint i = 0u; i < D; i += 8u) {
            simdgroup_float8x8 K;
            if (valid_k) {
                float2 kv;
                if (FP8) {
                    float ks = as_type<float>(((uint)k_scale[key * 2ul + (i >> 7u)] + 8u) << 23u);
                    ushort b0 = (ushort)k_u8[key * D + i + c];
                    ushort b1 = (ushort)k_u8[key * D + i + c + 1u];
                    kv = float2(
                        (float)as_type<half>((ushort)(((b0 & 127u) << 7u) | ((b0 & 128u) << 8u))),
                        (float)as_type<half>((ushort)(((b1 & 127u) << 7u) | ((b1 & 128u) << 8u)))
                    ) * ks;
                } else {
                    kv = float2((float)k_bf[key * D + i + c], (float)k_bf[key * D + i + c + 1u]);
                }
                K.thread_elements()[0] = kv.x;
                K.thread_elements()[1] = kv.y;
            } else {
                K.thread_elements()[0] = 0.0f;
                K.thread_elements()[1] = 0.0f;
            }
            simdgroup_float8x8 Q0, Q1;
            simdgroup_load(Q0, query + i, D, ulong2(0), true);
            simdgroup_multiply_accumulate(S0, K, Q0, S0);
            simdgroup_load(Q1, query + 8u * D + i, D, ulong2(0), true);
            simdgroup_multiply_accumulate(S1, K, Q1, S1);
        }
        prob[c][group * 8u + r] = valid_k ? S0.thread_elements()[0] : -1.e30f;
        prob[c + 1u][group * 8u + r] = valid_k ? S0.thread_elements()[1] : -1.e30f;
        prob[8u + c][group * 8u + r] = valid_k ? S1.thread_elements()[0] : -1.e30f;
        prob[8u + c + 1u][group * 8u + r] = valid_k ? S1.thread_elements()[1] : -1.e30f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint head = group;
            float scv[4], next = peak;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                scv[j] = prob[head][lane + 32u * j];
                next = max(next, scv[j]);
            }
            next = simd_max(next);
            float a = mass > 0.0f ? exp(peak - next) : 0.0f;
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float val = scv[j] > -1.e29f ? exp(scv[j] - next) : 0.0f;
                prob[head][lane + 32u * j] = val;
                sum += val;
            }
            mass = mass * a + simd_sum(sum);
            peak = next;
            if (lane == 0u) scale[head] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            float a = scale[h * 8u + r];
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                O[h][i].thread_elements()[0] *= a;
                O[h][i].thread_elements()[1] *= a;
            }
        }
        #pragma clang loop unroll_count(2)
        for (uint s = 0u; s < BK / 8u; ++s) {
            uint pv = base + s * 8u + r;
            uint idxv = pv < count ? (ranked ? ids[(ulong)row * count + pv] : pv) : end;
            bool valid_v = idxv < end;
            ulong keyv = (ulong)idxv;
            simdgroup_float8x8 P0, P1;
            simdgroup_load(P0, &prob[0][s * 8u], BK);
            simdgroup_load(P1, &prob[8][s * 8u], BK);
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                uint d_col = group * W + i * 8u;
                simdgroup_float8x8 V;
                if (valid_v) {
                    float2 vv;
                    if (FP8) {
                        float vs = as_type<float>(((uint)v_scale[keyv * 2ul + (d_col >> 7u)] + 8u) << 23u);
                        ushort b0 = (ushort)v_u8[keyv * D + d_col + c];
                        ushort b1 = (ushort)v_u8[keyv * D + d_col + c + 1u];
                        vv = float2(
                            (float)as_type<half>((ushort)(((b0 & 127u) << 7u) | ((b0 & 128u) << 8u))),
                            (float)as_type<half>((ushort)(((b1 & 127u) << 7u) | ((b1 & 128u) << 8u)))
                        ) * vs;
                    } else {
                        vv = float2((float)v_bf[keyv * D + d_col + c], (float)v_bf[keyv * D + d_col + c + 1u]);
                    }
                    V.thread_elements()[0] = vv.x;
                    V.thread_elements()[1] = vv.y;
                } else {
                    V.thread_elements()[0] = 0.0f;
                    V.thread_elements()[1] = 0.0f;
                }
                simdgroup_multiply_accumulate(O[0][i], P0, V, O[0][i]);
                simdgroup_multiply_accumulate(O[1][i], P1, V, O[1][i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!SPLIT) {
        if (lane == 0u) scale[group] = 1.0f / mass;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* out = (device bfloat*)part_out_raw;
        ulong offset = ((ulong)row * 16u + r) * D + group * W + c;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            float inv = scale[h * 8u + r];
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                out[offset + h * 8u * D + i * 8u]      = (bfloat)(O[h][i].thread_elements()[0] * inv);
                out[offset + h * 8u * D + i * 8u + 1u] = (bfloat)(O[h][i].thread_elements()[1] * inv);
            }
        }
    } else {
        if (lane == 0u) {
            part_stats[((row * S + split) * 16u + group) * 2u + 0u] = peak;
            part_stats[((row * S + split) * 16u + group) * 2u + 1u] = mass;
        }
        device float* out = (device float*)part_out_raw;
        ulong offset = (((ulong)row * S + split) * 16u + r) * D + group * W + c;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            #pragma unroll
            for (uint i = 0u; i < R; ++i) {
                out[offset + h * 8u * D + i * 8u]      = O[h][i].thread_elements()[0];
                out[offset + h * 8u * D + i * 8u + 1u] = O[h][i].thread_elements()[1];
            }
        }
    }
}

kernel void m5_shared_mqa_fp8_s1(
    const device bfloat* q [[buffer(0)]], const device void* k [[buffer(1)]], const device uchar* ks [[buffer(2)]],
    const device void* v [[buffer(3)]], const device uchar* vs [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device void* out [[buffer(6)]], device float* st [[buffer(7)]], constant M5MqaParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup float query[16 * 256], prob[16][128], scale[16]; impl_m5_shared_mqa_d256<true, false>(q, k, ks, v, vs, ids, out, st, p, tg, tid2.x, query, prob, scale); }

kernel void m5_shared_mqa_fp8_sk(
    const device bfloat* q [[buffer(0)]], const device void* k [[buffer(1)]], const device uchar* ks [[buffer(2)]],
    const device void* v [[buffer(3)]], const device uchar* vs [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device void* out [[buffer(6)]], device float* st [[buffer(7)]], constant M5MqaParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup float query[16 * 256], prob[16][128], scale[16]; impl_m5_shared_mqa_d256<true, true>(q, k, ks, v, vs, ids, out, st, p, tg, tid2.x, query, prob, scale); }

kernel void m5_shared_mqa_bf16_s1(
    const device bfloat* q [[buffer(0)]], const device void* k [[buffer(1)]], const device uchar* ks [[buffer(2)]],
    const device void* v [[buffer(3)]], const device uchar* vs [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device void* out [[buffer(6)]], device float* st [[buffer(7)]], constant M5MqaParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup float query[16 * 256], prob[16][128], scale[16]; impl_m5_shared_mqa_d256<false, false>(q, k, ks, v, vs, ids, out, st, p, tg, tid2.x, query, prob, scale); }

kernel void m5_shared_mqa_bf16_sk(
    const device bfloat* q [[buffer(0)]], const device void* k [[buffer(1)]], const device uchar* ks [[buffer(2)]],
    const device void* v [[buffer(3)]], const device uchar* vs [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device void* out [[buffer(6)]], device float* st [[buffer(7)]], constant M5MqaParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]
) { threadgroup float query[16 * 256], prob[16][128], scale[16]; impl_m5_shared_mqa_d256<false, true>(q, k, ks, v, vs, ids, out, st, p, tg, tid2.x, query, prob, scale); }

kernel void m5_shared_mqa_reduce_d256(
    const device float* part_out   [[buffer(0)]],
    const device float* part_stats [[buffer(1)]],
    device bfloat*      out        [[buffer(2)]],
    constant uint&      S          [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint D = 256u, R = 8u;
    const uint head_g = gid >> 5u;
    const uint lane = gid & 31u;
    const uint row = head_g >> 4u, head = head_g & 15u;
    float maxval = -1.e30f;
    float peaks[8], masses[8];
    for (uint s = 0u; s < S; ++s) {
        ulong st_idx = ((ulong)(row * S + s) * 16u + head) * 2u;
        peaks[s] = part_stats[st_idx];
        masses[s] = part_stats[st_idx + 1u];
        if (masses[s] > 0.0f) maxval = max(maxval, peaks[s]);
    }
    float denom = 0.0f;
    float acc[R] = {0.0f};
    for (uint s = 0u; s < S; ++s) {
        if (masses[s] > 0.0f) {
            float a = exp(peaks[s] - maxval);
            denom += a * masses[s];
            ulong base = ((ulong)(row * S + s) * 16u + head) * D;
            #pragma unroll
            for (uint r = 0u; r < R; ++r) acc[r] += a * part_out[base + r * 32u + lane];
        }
    }
    float inv = 1.0f / denom;
    ulong out_base = ((ulong)row * 16u + head) * D;
    #pragma unroll
    for (uint r = 0u; r < R; ++r) out[out_base + r * 32u + lane] = (bfloat)(acc[r] * inv);
}

// ============================================================================
// Section 5: 512-Expert Routing + Fiber128-Triple MoE (rtr2, r3, all 7 mixed)
// ============================================================================

// Grid: (T, 1, 1), TG: (32, 1, 1)
kernel void m5_route_512_top10(
    const device float* logits  [[buffer(0)]],
    const device float* bias    [[buffer(1)]],
    device uint*        ids     [[buffer(2)]],
    device float*       weights [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float scores[16], ranks[16], selected[10], total = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint id = i * 32u + lane;
        scores[i] = 1.0f / (1.0f + exp(-logits[(ulong)row * 512u + id]));
        ranks[i] = scores[i] + bias[id];
    }
    for (uint k = 0u; k < 10u; ++k) {
        float best = ranks[0]; uint pos = 0u;
        #pragma unroll
        for (uint i = 1u; i < 16u; ++i) {
            if (ranks[i] > best) { best = ranks[i]; pos = i; }
        }
        uint id = pos * 32u + lane;
        uint winner = simd_min(best == simd_max(best) ? id : 512u);
        selected[k] = simd_broadcast(scores[pos], winner & 31u);
        total += selected[k];
        if (id == winner) ranks[pos] = -INFINITY;
        if (lane == 0u) ids[row * 10u + k] = winner;
    }
    if (lane < 10u) weights[row * 10u + lane] = selected[lane] / total * 3.16f;
}

// Lookahead scores: sigmoid(logits) + bias -> [T, 512] FP32. Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void m5_la_scores_512(
    const device float* logits [[buffer(0)]],
    const device float* bias   [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    for (uint i = tid; i < 512u; i += 256u) {
        float lg = logits[(ulong)row * 512u + i];
        out[(ulong)row * 512u + i] = 1.0f / (1.0f + exp(-lg)) + bias[i];
    }
}

// Fused 32-elem E4M3 quant + signs + Paley-12 x Sylvester-64 -> FP16. Grid: (T, 1, 1), TG: (64, 1, 1).
kernel void m5_qrot768_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         out   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const ulong base = (ulong)row * 768ul;
    threadgroup float tg[768];
    #pragma unroll
    for (uint blk = 0u; blk < 12u; ++blk) {
        uint idx = blk * 64u + tid;
        float a = (float)x[base + idx];
        float peak = simd_max(fabs(a)) * (1.0f / 448.0f);
        float s = as_type<float>((as_type<uint>(peak) + 0x7FFFFFu) & 0x7F800000u);
        float step = max(
            as_type<float>(as_type<uint>(fabs(a)) & 0x7F800000u) * 0.125f,
            s == 0.0f ? 1.0f : s * (1.0f / 512.0f)
        );
        tg[idx] = (rint(a / step) * step) * signs[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float val[12];
    #pragma unroll
    for (uint j = 0u; j < 12u; ++j) val[j] = tg[tid * 12u + j];
    #pragma unroll
    for (uint st = 1u; st < 32u; st *= 2u) {
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) {
            float other = simd_shuffle_xor(val[j], (ushort)st);
            val[j] = other + ((tid & st) ? -val[j] : val[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0u; j < 12u; ++j) tg[j * 64u + tid] = val[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float inv_sq = 0.03608439182435161f;
    #pragma unroll
    for (uint j = 0u; j < 12u; ++j)
        val[j] = (tg[j * 64u + (tid ^ 32u)] + ((tid & 32u) ? -val[j] : val[j])) * inv_sq;
    float u0=val[1], u1=val[2], u2=val[3], u3=val[4], u4=val[5], u5=val[6];
    float u6=val[7], u7=val[8], u8=val[9], u9=val[10], u10=val[11];
    float s11 = u0+u1+u2+u3+u4+u5+u6+u7+u8+u9+u10;
    float B = s11 - val[0];
    float a0=u0+u1, a1=u1+u2, a2=u2+u3, a3=u3+u4, a4=u4+u5, a5=u5+u6;
    float a6=u6+u7, a7=u7+u8, a8=u8+u9, a9=u9+u10, a10=u10+u0;
    float b0=u0+u4, b1=u1+u5, b2=u2+u6, b3=u3+u7, b4=u4+u8, b5=u5+u9;
    float b6=u6+u10, b7=u7+u0, b8=u8+u1, b9=u9+u2, b10=u10+u3;
    ulong o = base + tid * 12u;
    out[o + 0u]  = (half)clamp(val[0] + s11, -65504.0f, 65504.0f);
    out[o + 1u]  = (half)clamp(B - 2.0f*(b2 + a7 + u10), -65504.0f, 65504.0f);
    out[o + 2u]  = (half)clamp(B - 2.0f*(b3 + a8 + u0), -65504.0f, 65504.0f);
    out[o + 3u]  = (half)clamp(B - 2.0f*(b4 + a9 + u1), -65504.0f, 65504.0f);
    out[o + 4u]  = (half)clamp(B - 2.0f*(b5 + a10 + u2), -65504.0f, 65504.0f);
    out[o + 5u]  = (half)clamp(B - 2.0f*(b6 + a0 + u3), -65504.0f, 65504.0f);
    out[o + 6u]  = (half)clamp(B - 2.0f*(b7 + a1 + u4), -65504.0f, 65504.0f);
    out[o + 7u]  = (half)clamp(B - 2.0f*(b8 + a2 + u5), -65504.0f, 65504.0f);
    out[o + 8u]  = (half)clamp(B - 2.0f*(b9 + a3 + u6), -65504.0f, 65504.0f);
    out[o + 9u]  = (half)clamp(B - 2.0f*(b10 + a4 + u7), -65504.0f, 65504.0f);
    out[o + 10u] = (half)clamp(B - 2.0f*(b0 + a5 + u8), -65504.0f, 65504.0f);
    out[o + 11u] = (half)clamp(B - 2.0f*(b1 + a6 + u9), -65504.0f, 65504.0f);
}

// Fused 32-elem E4M3 quant + signs + 4096-point FWHT -> FP16. Grid: (N_routes, 1, 1), TG: (256, 1, 1).
kernel void m5_qhad4096_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         out   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const ulong base = (ulong)row * 4096ul;
    threadgroup float tg[4096];
    #pragma unroll
    for (uint blk = 0u; blk < 16u; ++blk) {
        uint idx = blk * 256u + tid;
        float a = (float)x[base + idx];
        float peak = simd_max(fabs(a)) * (1.0f / 448.0f);
        float s = as_type<float>((as_type<uint>(peak) + 0x7FFFFFu) & 0x7F800000u);
        float step = max(
            as_type<float>(as_type<uint>(fabs(a)) & 0x7F800000u) * 0.125f,
            s == 0.0f ? 1.0f : s * (1.0f / 512.0f)
        );
        float v = (rint(a / step) * step) * signs[idx];
        #pragma unroll
        for (uint st = 1u; st < 32u; st *= 2u) {
            float o = simd_shuffle_xor(v, (ushort)st);
            v = o + ((tid & st) ? -v : v);
        }
        tg[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid & 31u, sg = tid >> 5u;
    #pragma unroll
    for (uint g = 0u; g < 2u; ++g) {
        uint off = (g * 8u + sg) * 256u + lane;
        float v[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) v[k] = tg[off + k * 32u];
        #pragma unroll
        for (uint st = 1u; st < 8u; st *= 2u) {
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                if (!(k & st)) { float a = v[k], b = v[k | st]; v[k] = a + b; v[k | st] = a - b; }
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tg[off + k * 32u] = v[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) v[k] = tg[tid + k * 256u];
    #pragma unroll
    for (uint st = 1u; st < 16u; st *= 2u) {
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (!(k & st)) { float a = v[k], b = v[k | st]; v[k] = a + b; v[k | st] = a - b; }
        }
    }
    constexpr float inv_sq = 0.015625f;
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) out[base + tid + k * 256u] = (half)clamp(v[k] * inv_sq, -65504.0f, 65504.0f);
}

// Fiber128-Triple helpers (128 KiB De Bruijn LUT, exact)
struct M5Half8 { half4 lo; half4 hi; };
inline half m5_sel4(half4 h, uint c) {
    half a = (c & 1u) ? h.y : h.x;
    half b = (c & 1u) ? h.w : h.z;
    return (c & 2u) ? b : a;
}
inline half3 m5_dec_t22(const device M5Half8* F, uint w16) {
    M5Half8 e = F[(w16 >> 2u) & 8191u];
    return half3((w16 & 32768u) ? e.lo.z : e.lo.y, e.lo.x, m5_sel4(e.hi, w16 & 3u));
}
inline half3 m5_dec_t12(const device M5Half8* F, uint w15) {
    M5Half8 e = F[(w15 >> 2u) & 8191u];
    return half3(e.lo.w, e.lo.x, m5_sel4(e.hi, w15 & 3u));
}
inline half2 m5_dec_p2(const device M5Half8* F, uint w14) {
    M5Half8 e = F[w14 & 8191u];
    return half2((w14 & 8192u) ? e.lo.z : e.lo.y, e.lo.x);
}
inline half3 m5_dec_r1_11(const device M5Half8* F, uint w14) {
    M5Half8 e = F[(w14 >> 1u) & 8191u];
    return half3(e.lo.y, e.lo.x, (w14 & 1u) ? e.lo.w : e.lo.z);
}
inline half3 m5_dec_r1_12(const device M5Half8* F, uint w15) {
    M5Half8 e = F[(w15 >> 2u) & 8191u];
    return half3(e.lo.y, e.lo.x, m5_sel4(e.hi, w15 & 3u));
}

// Uniform pinned `rtr2` Fiber128-Triple W1 (`4096x768`, `mtp_rtr2`).
// Grid: (64, T * 10, 1), TG: (128, 1, 1) (SG=4, RPS=16 -> 64 rows/TG, aligned uint32 + SWP prefetch!).
kernel void m5_rtr2_f128_w1(
    const device half*    x        [[buffer(0)]],
    const device uint*    bank     [[buffer(1)]],
    const device uint*    ids      [[buffer(2)]],
    const device M5Half8* F        [[buffer(3)]],
    device bfloat*        out      [[buffer(4)]],
    constant uint&        top_k    [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 4u, RPS = 16u;
    constexpr ulong EB_WORDS = 395648ul; // expert_bytes(768, 4096, "rtr2") / 4
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint route = tg_id.y;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 4096u) return;
    const device uint* raw = bank + (ulong)ids[route] * EB_WORDS;
    const device half* scale = (const device half*)(raw + 4096u * 48u);
    const uint rl = 31u - lane;
    const device half4* vh = (const device half4*)(x + (ulong)(route / top_k) * 768u + rl * 24u);
    const float4 x0 = float4(vh[0]), x1 = float4(vh[1]), x2 = float4(vh[2]);
    const float4 x3 = float4(vh[3]), x4 = float4(vh[4]), x5 = float4(vh[5]);
    const uint b_min = lane * 48u;
    const uint j_base = b_min >> 5u;
    const uint o_base = b_min & 31u; // 0 or 16
    const device uint* rd0 = raw + base_row * 48u + j_base;
    uint nw0 = rd0[0], nw1 = rd0[1], nw2 = (j_base + 2u < 48u) ? rd0[2] : 0u;
    for (uint ri = 0u; ri < RPS; ++ri) {
        const uint row = base_row + ri;
        const uint w0 = nw0, w1 = nw1, w2 = nw2;
        if (ri + 1u < RPS) {
            const device uint* rdn = raw + (row + 1u) * 48u + j_base;
            nw0 = rdn[0]; nw1 = rdn[1]; nw2 = (j_base + 2u < 48u) ? rdn[2] : 0u;
        }
        const uint q0 = (o_base == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
        const uint q1 = (o_base == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
        const uint bits2 = q0;
        const uint bits1 = (q0 >> 16u) | (q1 << 16u);
        const uint bits0 = q1;
        const half3 a0 = m5_dec_t22(F, bits0 >> 10u), b0v = m5_dec_t22(F, bits0 >> 4u); const half2 c0 = m5_dec_p2(F, bits0);
        const half3 a1 = m5_dec_t22(F, bits1 >> 10u), b1v = m5_dec_t22(F, bits1 >> 4u); const half2 c1 = m5_dec_p2(F, bits1);
        const half3 a2 = m5_dec_t22(F, bits2 >> 10u), b2v = m5_dec_t22(F, bits2 >> 4u); const half2 c2 = m5_dec_p2(F, bits2);
        float4 acc = x0 * float4(a0.x, a0.y, a0.z, b0v.x);
        acc = fma(x1, float4(b0v.y, b0v.z, c0.x, c0.y), acc);
        acc = fma(x2, float4(a1.x, a1.y, a1.z, b1v.x), acc);
        acc = fma(x3, float4(b1v.y, b1v.z, c1.x, c1.y), acc);
        acc = fma(x4, float4(a2.x, a2.y, a2.z, b2v.x), acc);
        acc = fma(x5, float4(b2v.y, b2v.z, c2.x, c2.y), acc);
        const float sum = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * (float)scale[row];
        if (lane == 0u) {
            float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
            out[(ulong)route * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
        }
    }
}

// Uniform pinned `rtr2` Fiber128-Triple W2 (`768x4096`, `mtp_rtr2`).
// Grid: (24, T * 10, 1), TG: (128, 1, 1) (SG=4, RPS=8 -> 32 rows/TG, 2x coalesced uint4/lane, zero byte loads!).
kernel void m5_rtr2_f128_w2(
    const device half*    x    [[buffer(0)]],
    const device uint*    bank [[buffer(1)]],
    const device uint*    ids  [[buffer(2)]],
    const device M5Half8* F    [[buffer(3)]],
    device bfloat*        out  [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 4u, RPS = 8u;
    constexpr ulong EB_WORDS = 395648ul;
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint route = tg_id.y;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 768u) return;
    const device uint* raw = bank + (ulong)ids[route] * EB_WORDS + (4096u * 48u + 2048u);
    const device half* scale = (const device half*)(raw + 768u * 256u);
    const uint rl = 31u - lane;
    const device half4* xp = (const device half4*)(x + (ulong)route * 4096u + rl * 128u);
    const device uint4* rd4 = (const device uint4*)raw;
    for (uint ri = 0u; ri < RPS; ++ri) {
        const uint row = base_row + ri;
        const device uint4* r4 = rd4 + (ulong)row * 64u + lane * 2u;
        const uint4 wa = r4[0], wb = r4[1];
        const uint w8 = (lane < 31u) ? simd_shuffle_down(wa.x, 1u) : 0u;
        const uint ws[9] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w, w8};
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint m = 7u - j;
            const uint b_hi = (ws[m] >> 16u) | (ws[m + 1u] << 16u);
            const uint b_lo = ws[m];
            const half3 a0 = m5_dec_t22(F, b_hi >> 10u), b0v = m5_dec_t22(F, b_hi >> 4u); const half2 c0 = m5_dec_p2(F, b_hi);
            const half3 a1 = m5_dec_t22(F, b_lo >> 10u), b1v = m5_dec_t22(F, b_lo >> 4u); const half2 c1 = m5_dec_p2(F, b_lo);
            acc = fma(float4(xp[j * 4u + 0u]), float4(a0.x, a0.y, a0.z, b0v.x), acc);
            acc = fma(float4(xp[j * 4u + 1u]), float4(b0v.y, b0v.z, c0.x, c0.y), acc);
            acc = fma(float4(xp[j * 4u + 2u]), float4(a1.x, a1.y, a1.z, b1v.x), acc);
            acc = fma(float4(xp[j * 4u + 3u]), float4(b1v.y, b1v.z, c1.x, c1.y), acc);
        }
        const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * (float)scale[row];
        if (lane == 0u) out[(ulong)route * 768u + row] = (bfloat)s;
    }
}

// Target Split-MoE Fiber128-Triple W1 & W2: dedicated r==3 (`rtr1p75`, 83.7% of experts) + generic all-7-rates!
struct M5MoeDedupParams {
    uint max_m;  // stride of u_slots (=4 for T<=4, =8 for T<=8)
    uint n_u;
};

// High-throughput r==3 (`rtr1p75`, 83.7% of Mistral 5 Nano experts) W1 (`4096x768`, 42 uint32/row).
// Grid: (256, n3u, 1), TG: (128, 1, 1) -> SG=4, RPS=4 -> 16 rows/TG, coalesced 42-word load + simd_shuffle!
kernel void m5_f128_r3_w1_dedup_tok(
    const device half*    x        [[buffer(0)]],
    const device uint*    slab     [[buffer(1)]],
    const device uint*    u_blocks [[buffer(2)]],
    const device uint*    u_cnt    [[buffer(3)]],
    const device uchar*   u_slots  [[buffer(4)]],
    const device uchar*   slot_tok [[buffer(5)]],
    const device M5Half8* F        [[buffer(6)]],
    device bfloat*        out      [[buffer(7)]],
    constant M5MoeDedupParams& mp  [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 4u, RPS = 4u;
    const uint tid = tid2.x;
    const uint MM = mp.max_m;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul;
    const device half* scale = (const device half*)(raw + 4096u * 42u);
    const uint b0 = 95u * 14u - lane * 14u, j0 = b0 >> 5u, o0 = b0 & 31u;
    const uint b1 = 63u * 14u - lane * 14u, j1 = b1 >> 5u, o1 = b1 & 31u;
    const uint b2 = 31u * 14u - lane * 14u, j2 = b2 >> 5u, o2 = b2 & 31u;

    if (cnt == 1u) {
        uint s0 = (uint)u_slots[u * MM];
        const device half* xb = x + (ulong)slot_tok[s0] * 768u;
        const device half4* vh0 = (const device half4*)(xb + lane * 8u);
        const device half4* vh1 = (const device half4*)(xb + (lane + 32u) * 8u);
        const device half4* vh2 = (const device half4*)(xb + (lane + 64u) * 8u);
        half4 x0a=vh0[0], x0b=vh0[1], x1a=vh1[0], x1b=vh1[1], x2a=vh2[0], x2b=vh2[1];
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            uint row = base_row + ri; if (row >= 4096u) break;
            float sc = (float)scale[row];
            const device uint* rd = raw + row * 42u;
            uint w_lo = rd[lane], w_hi = (lane < 10u) ? rd[32u + lane] : 0u;
            float acc;
            {
                uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, (ushort)j0) : simd_shuffle(w_hi, (ushort)(j0 - 32u));
                uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, (ushort)(j0 + 1u))
                                           : ((j0 + 1u < 42u) ? simd_shuffle(w_hi, (ushort)(j0 - 31u)) : 0u);
                uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
                half3 a0 = m5_dec_t22(F, bits0 >> 9u), b0v = m5_dec_t12(F, bits0 >> 4u); half2 c0 = m5_dec_p2(F, bits0);
                acc = dot(float4(x0a), float4(a0.x, a0.y, a0.z, b0v.x)) + dot(float4(x0b), float4(b0v.y, b0v.z, c0.x, c0.y));
            }
            {
                uint bits1 = (simd_shuffle(w_lo, (ushort)j1) >> o1) | (o1 ? simd_shuffle(w_lo, (ushort)(j1 + 1u)) << (32u - o1) : 0u);
                half3 a1 = m5_dec_t22(F, bits1 >> 9u), b1v = m5_dec_t12(F, bits1 >> 4u); half2 c1 = m5_dec_p2(F, bits1);
                acc += dot(float4(x1a), float4(a1.x, a1.y, a1.z, b1v.x)) + dot(float4(x1b), float4(b1v.y, b1v.z, c1.x, c1.y));
            }
            {
                uint bits2 = (simd_shuffle(w_lo, (ushort)j2) >> o2) | (o2 ? simd_shuffle(w_lo, (ushort)(j2 + 1u)) << (32u - o2) : 0u);
                half3 a2 = m5_dec_t22(F, bits2 >> 9u), b2v = m5_dec_t12(F, bits2 >> 4u); half2 c2 = m5_dec_p2(F, bits2);
                acc += dot(float4(x2a), float4(a2.x, a2.y, a2.z, b2v.x)) + dot(float4(x2b), float4(b2v.y, b2v.z, c2.x, c2.y));
            }
            float sum = simd_sum(acc) * sc;
            if (lane == 0u) {
                float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)s0 * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
        }
        return;
    }
    if (cnt == 2u) {
        uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
        const device half* xa = x + (ulong)slot_tok[s0] * 768u;
        const device half* xb = x + (ulong)slot_tok[s1] * 768u;
        const device half4* v00 = (const device half4*)(xa + lane * 8u);
        const device half4* v01 = (const device half4*)(xa + (lane + 32u) * 8u);
        const device half4* v02 = (const device half4*)(xa + (lane + 64u) * 8u);
        const device half4* v10 = (const device half4*)(xb + lane * 8u);
        const device half4* v11 = (const device half4*)(xb + (lane + 32u) * 8u);
        const device half4* v12 = (const device half4*)(xb + (lane + 64u) * 8u);
        half4 a0a=v00[0],a0b=v00[1],a1a=v01[0],a1b=v01[1],a2a=v02[0],a2b=v02[1];
        half4 b0a=v10[0],b0b=v10[1],b1a=v11[0],b1b=v11[1],b2a=v12[0],b2b=v12[1];
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            uint row = base_row + ri; if (row >= 4096u) break;
            float sc = (float)scale[row];
            const device uint* rd = raw + row * 42u;
            uint w_lo = rd[lane], w_hi = (lane < 10u) ? rd[32u + lane] : 0u;
            float sum0, sum1;
            {
                uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, (ushort)j0) : simd_shuffle(w_hi, (ushort)(j0 - 32u));
                uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, (ushort)(j0 + 1u))
                                           : ((j0 + 1u < 42u) ? simd_shuffle(w_hi, (ushort)(j0 - 31u)) : 0u);
                uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
                half3 a0 = m5_dec_t22(F, bits0 >> 9u), b0v = m5_dec_t12(F, bits0 >> 4u); half2 c0 = m5_dec_p2(F, bits0);
                float4 wa = float4(a0.x, a0.y, a0.z, b0v.x), wb = float4(b0v.y, b0v.z, c0.x, c0.y);
                sum0 = dot(float4(a0a), wa) + dot(float4(a0b), wb);
                sum1 = dot(float4(b0a), wa) + dot(float4(b0b), wb);
            }
            {
                uint bits1 = (simd_shuffle(w_lo, (ushort)j1) >> o1) | (o1 ? simd_shuffle(w_lo, (ushort)(j1 + 1u)) << (32u - o1) : 0u);
                half3 a1 = m5_dec_t22(F, bits1 >> 9u), b1v = m5_dec_t12(F, bits1 >> 4u); half2 c1 = m5_dec_p2(F, bits1);
                float4 wa = float4(a1.x, a1.y, a1.z, b1v.x), wb = float4(b1v.y, b1v.z, c1.x, c1.y);
                sum0 += dot(float4(a1a), wa) + dot(float4(a1b), wb);
                sum1 += dot(float4(b1a), wa) + dot(float4(b1b), wb);
            }
            {
                uint bits2 = (simd_shuffle(w_lo, (ushort)j2) >> o2) | (o2 ? simd_shuffle(w_lo, (ushort)(j2 + 1u)) << (32u - o2) : 0u);
                half3 a2 = m5_dec_t22(F, bits2 >> 9u), b2v = m5_dec_t12(F, bits2 >> 4u); half2 c2 = m5_dec_p2(F, bits2);
                float4 wa = float4(a2.x, a2.y, a2.z, b2v.x), wb = float4(b2v.y, b2v.z, c2.x, c2.y);
                sum0 += dot(float4(a2a), wa) + dot(float4(a2b), wb);
                sum1 += dot(float4(b2a), wa) + dot(float4(b2b), wb);
            }
            sum0 = simd_sum(sum0) * sc; sum1 = simd_sum(sum1) * sc;
            if (lane == 0u) {
                float z0 = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum0 * (1.0f / 16.0f), -10.0f, 10.0f)));
                float z1 = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum1 * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)s0 * 4096u + row] = (bfloat)(max(z0, 0.0f) * max(z0, 0.0f));
                out[(ulong)s1 * 4096u + row] = (bfloat)(max(z1, 0.0f) * max(z1, 0.0f));
            }
        }
        return;
    }
    #pragma unroll
    for (uint ri = 0u; ri < RPS; ++ri) {
        uint row = base_row + ri; if (row >= 4096u) break;
        float sc = (float)scale[row];
        const device uint* rd = raw + row * 42u;
        uint w_lo = rd[lane], w_hi = (lane < 10u) ? rd[32u + lane] : 0u;
        float acc[8];
        for (uint mi = 0u; mi < cnt; ++mi) acc[mi] = 0.0f;
        {
            uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, (ushort)j0) : simd_shuffle(w_hi, (ushort)(j0 - 32u));
            uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, (ushort)(j0 + 1u))
                                       : ((j0 + 1u < 42u) ? simd_shuffle(w_hi, (ushort)(j0 - 31u)) : 0u);
            uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
            half3 a0 = m5_dec_t22(F, bits0 >> 9u), b0v = m5_dec_t12(F, bits0 >> 4u); half2 c0 = m5_dec_p2(F, bits0);
            float4 wa = float4(a0.x, a0.y, a0.z, b0v.x), wb = float4(b0v.y, b0v.z, c0.x, c0.y);
            for (uint mi = 0u; mi < cnt; ++mi) {
                uint sm = (uint)u_slots[u * MM + mi];
                const device half4* vh = (const device half4*)(x + (ulong)slot_tok[sm] * 768u + lane * 8u);
                acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
            }
        }
        {
            uint bits1 = (simd_shuffle(w_lo, (ushort)j1) >> o1) | (o1 ? simd_shuffle(w_lo, (ushort)(j1 + 1u)) << (32u - o1) : 0u);
            half3 a1 = m5_dec_t22(F, bits1 >> 9u), b1v = m5_dec_t12(F, bits1 >> 4u); half2 c1 = m5_dec_p2(F, bits1);
            float4 wa = float4(a1.x, a1.y, a1.z, b1v.x), wb = float4(b1v.y, b1v.z, c1.x, c1.y);
            for (uint mi = 0u; mi < cnt; ++mi) {
                uint sm = (uint)u_slots[u * MM + mi];
                const device half4* vh = (const device half4*)(x + (ulong)slot_tok[sm] * 768u + (lane + 32u) * 8u);
                acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
            }
        }
        {
            uint bits2 = (simd_shuffle(w_lo, (ushort)j2) >> o2) | (o2 ? simd_shuffle(w_lo, (ushort)(j2 + 1u)) << (32u - o2) : 0u);
            half3 a2 = m5_dec_t22(F, bits2 >> 9u), b2v = m5_dec_t12(F, bits2 >> 4u); half2 c2 = m5_dec_p2(F, bits2);
            float4 wa = float4(a2.x, a2.y, a2.z, b2v.x), wb = float4(b2v.y, b2v.z, c2.x, c2.y);
            for (uint mi = 0u; mi < cnt; ++mi) {
                uint sm = (uint)u_slots[u * MM + mi];
                const device half4* vh = (const device half4*)(x + (ulong)slot_tok[sm] * 768u + (lane + 64u) * 8u);
                acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
            }
        }
        for (uint mi = 0u; mi < cnt; ++mi) {
            uint sm = (uint)u_slots[u * MM + mi];
            float sum = simd_sum(acc[mi]) * sc;
            if (lane == 0u) {
                float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)sm * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
        }
    }
}

// High-throughput r==3 (`rtr1p75`) W2 (`768x4096`, 224 uint32/row).
// Grid: (48, n3u, 1), TG: (128, 1, 1) -> SG=4, RPS=4 -> 16 rows/TG, zero TG-SRAM, 4-way cnt batching!
kernel void m5_f128_r3_w2_dedup(
    const device half*    x        [[buffer(0)]],
    const device uint*    slab     [[buffer(1)]],
    const device uint*    u_blocks [[buffer(2)]],
    const device uint*    u_cnt    [[buffer(3)]],
    const device uchar*   u_slots  [[buffer(4)]],
    const device M5Half8* F        [[buffer(5)]],
    device bfloat*        out      [[buffer(6)]],
    constant M5MoeDedupParams& mp  [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 4u, RPS = 4u;
    const uint tid = tid2.x;
    constexpr uint BIT_W = 14u, STRIDE_C = 224u, START_W2 = 4096u * 42u + 2048u, W_SPAN = 16u;
    const uint MM = mp.max_m;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul + START_W2;
    const device half* scale = (const device half*)(raw + 768u * STRIDE_C);

    if (cnt == 1u) {
        uint s0 = (uint)u_slots[u * MM];
        float acc[RPS] = {0.0f};
        for (uint col = lane * 8u; col < 4096u; col += 256u) {
            const device half4* vh = (const device half4*)(x + (ulong)s0 * 4096u + col);
            float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
            uint bit_min = 511u * BIT_W - ((col - lane * 8u + 248u) >> 3u) * BIT_W;
            uint w_base = bit_min >> 5u;
            uint bit = 511u * BIT_W - (col >> 3u) * BIT_W;
            uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                uint row = base_row + ri; if (row >= 768u) break;
                const device uint* rd = raw + row * STRIDE_C;
                uint w_in = (lane < W_SPAN && (w_base + lane) < STRIDE_C) ? rd[w_base + lane] : 0u;
                uint lo = simd_shuffle(w_in, (ushort)j_rel);
                uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                half3 a = m5_dec_t22(F, bits >> 9u); half3 bv = m5_dec_t12(F, bits >> 4u); half2 c = m5_dec_p2(F, bits);
                float4 w0 = float4(a.x, a.y, a.z, bv.x), w1 = float4(bv.y, bv.z, c.x, c.y);
                acc[ri] += dot(x0, w0) + dot(x1, w1);
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            uint row = base_row + ri; if (row >= 768u) break;
            float s = simd_sum(acc[ri]) * (float)scale[row];
            if (lane == 0u) out[(ulong)s0 * 768u + row] = (bfloat)s;
        }
        return;
    }
    if (cnt == 2u) {
        uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
        float a0[RPS] = {0.0f}, a1[RPS] = {0.0f};
        for (uint col = lane * 8u; col < 4096u; col += 256u) {
            const device half4* v0 = (const device half4*)(x + (ulong)s0 * 4096u + col);
            const device half4* v1 = (const device half4*)(x + (ulong)s1 * 4096u + col);
            float4 x0a = float4(v0[0]), x0b = float4(v0[1]), x1a = float4(v1[0]), x1b = float4(v1[1]);
            uint bit_min = 511u * BIT_W - ((col - lane * 8u + 248u) >> 3u) * BIT_W;
            uint w_base = bit_min >> 5u;
            uint bit = 511u * BIT_W - (col >> 3u) * BIT_W;
            uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                uint row = base_row + ri; if (row >= 768u) break;
                const device uint* rd = raw + row * STRIDE_C;
                uint w_in = (lane < W_SPAN && (w_base + lane) < STRIDE_C) ? rd[w_base + lane] : 0u;
                uint lo = simd_shuffle(w_in, (ushort)j_rel);
                uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                half3 a = m5_dec_t22(F, bits >> 9u); half3 bv = m5_dec_t12(F, bits >> 4u); half2 c = m5_dec_p2(F, bits);
                float4 w0 = float4(a.x, a.y, a.z, bv.x), w1 = float4(bv.y, bv.z, c.x, c.y);
                a0[ri] += dot(x0a, w0) + dot(x0b, w1);
                a1[ri] += dot(x1a, w0) + dot(x1b, w1);
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            uint row = base_row + ri; if (row >= 768u) break;
            float sc = (float)scale[row];
            float r0 = simd_sum(a0[ri]) * sc, r1 = simd_sum(a1[ri]) * sc;
            if (lane == 0u) {
                out[(ulong)s0 * 768u + row] = (bfloat)r0;
                out[(ulong)s1 * 768u + row] = (bfloat)r1;
            }
        }
        return;
    }
    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint rem = cnt - m0;
        uint s0 = (uint)u_slots[u * MM + m0];
        uint s1 = (rem > 1u) ? (uint)u_slots[u * MM + m0 + 1u] : s0;
        uint s2 = (rem > 2u) ? (uint)u_slots[u * MM + m0 + 2u] : s0;
        uint s3 = (rem > 3u) ? (uint)u_slots[u * MM + m0 + 3u] : s0;
        float a0[RPS]={0}, a1[RPS]={0}, a2[RPS]={0}, a3[RPS]={0};
        for (uint col = lane * 8u; col < 4096u; col += 256u) {
            const device half4* v0 = (const device half4*)(x + (ulong)s0 * 4096u + col);
            const device half4* v1 = (const device half4*)(x + (ulong)s1 * 4096u + col);
            const device half4* v2 = (const device half4*)(x + (ulong)s2 * 4096u + col);
            const device half4* v3 = (const device half4*)(x + (ulong)s3 * 4096u + col);
            half4 x0a=v0[0],x0b=v0[1], x1a=v1[0],x1b=v1[1], x2a=v2[0],x2b=v2[1], x3a=v3[0],x3b=v3[1];
            uint bit_min = 511u * BIT_W - ((col - lane * 8u + 248u) >> 3u) * BIT_W;
            uint w_base = bit_min >> 5u;
            uint bit = 511u * BIT_W - (col >> 3u) * BIT_W;
            uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                uint row = base_row + ri; if (row >= 768u) break;
                const device uint* rd = raw + row * STRIDE_C;
                uint w_in = (lane < W_SPAN && (w_base + lane) < STRIDE_C) ? rd[w_base + lane] : 0u;
                uint lo = simd_shuffle(w_in, (ushort)j_rel);
                uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                half3 a = m5_dec_t22(F, bits >> 9u); half3 bv = m5_dec_t12(F, bits >> 4u); half2 c = m5_dec_p2(F, bits);
                float4 w0 = float4(a.x, a.y, a.z, bv.x), w1 = float4(bv.y, bv.z, c.x, c.y);
                a0[ri] += dot(float4(x0a), w0) + dot(float4(x0b), w1);
                a1[ri] += dot(float4(x1a), w0) + dot(float4(x1b), w1);
                a2[ri] += dot(float4(x2a), w0) + dot(float4(x2b), w1);
                a3[ri] += dot(float4(x3a), w0) + dot(float4(x3b), w1);
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            uint row = base_row + ri; if (row >= 768u) break;
            float sc = (float)scale[row];
            float r0 = simd_sum(a0[ri]) * sc;
            float r1 = simd_sum(a1[ri]) * sc;
            float r2 = simd_sum(a2[ri]) * sc;
            float r3 = simd_sum(a3[ri]) * sc;
            if (lane == 0u) {
                out[(ulong)s0 * 768u + row] = (bfloat)r0;
                if (rem > 1u) out[(ulong)s1 * 768u + row] = (bfloat)r1;
                if (rem > 2u) out[(ulong)s2 * 768u + row] = (bfloat)r2;
                if (rem > 3u) out[(ulong)s3 * 768u + row] = (bfloat)r3;
            }
        }
    }
}

// Generic all-7-rates (r=0..6) mixed MoE dedup W1 & W2 (weights decoded ONCE across all cnt slots!)
kernel void m5_f128_mixed_w1_dedup_tok(
    const device half*    x        [[buffer(0)]],
    const device uint*    slab     [[buffer(1)]],
    const device uint*    u_blocks [[buffer(2)]],
    const device uchar*   u_rates  [[buffer(3)]],
    const device uint*    u_cnt    [[buffer(4)]],
    const device uchar*   u_slots  [[buffer(5)]],
    const device uchar*   slot_tok [[buffer(6)]],
    const device uchar*   shifts   [[buffer(7)]],
    const device half*    book     [[buffer(8)]],
    const device M5Half8* F        [[buffer(9)]],
    const device M5Half8* Fr1      [[buffer(10)]],
    device bfloat*        out      [[buffer(11)]],
    constant M5MoeDedupParams& mp  [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 4u, RPS = 4u;
    const uint tid = tid2.x;
    const uint MM = mp.max_m;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    const uint r = (uint)u_rates[u];
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul;
    const uint width = 8u + 2u * r;
    const uint stride = (768u * width + 255u) / 256u;
    const device half* scale = (const device half*)(raw + 4096u * stride);
    const device half* lut = book + 4096u * r;
    const device uchar* delta = shifts + 8u * r;

    // Fast zero-shuffle Fiber128 path for r == 4 (rtr2, 48 uint32/row -> exact 48 bits/lane!)
    if (r == 4u) {
        const uint rl = 31u - lane;
        const uint b_min = lane * 48u;
        const uint j_base = b_min >> 5u;
        const uint o_base = b_min & 31u; // 0 or 16!
        for (uint ri = 0u; ri < RPS; ++ri) {
            const uint row = base_row + ri; if (row >= 4096u) break;
            const float sc = (float)scale[row];
            const device uint* rd = raw + row * 48u + j_base;
            const uint w0 = rd[0], w1 = rd[1], w2 = (j_base + 2u < 48u) ? rd[2] : 0u;
            const uint q0 = (o_base == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
            const uint q1 = (o_base == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
            const uint bits2 = q0;
            const uint bits1 = (q0 >> 16u) | (q1 << 16u);
            const uint bits0 = q1;
            const half3 a0 = m5_dec_t22(F, bits0 >> 10u), b0v = m5_dec_t22(F, bits0 >> 4u); const half2 c0 = m5_dec_p2(F, bits0);
            const half3 a1 = m5_dec_t22(F, bits1 >> 10u), b1v = m5_dec_t22(F, bits1 >> 4u); const half2 c1 = m5_dec_p2(F, bits1);
            const half3 a2 = m5_dec_t22(F, bits2 >> 10u), b2v = m5_dec_t22(F, bits2 >> 4u); const half2 c2 = m5_dec_p2(F, bits2);
            const float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, c0.x, c0.y);
            const float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, c1.x, c1.y);
            const float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, c2.x, c2.y);
            for (uint mi = 0u; mi < cnt; ++mi) {
                const uint sm = (uint)u_slots[u * MM + mi];
                const device half4* xp = (const device half4*)(x + (ulong)slot_tok[sm] * 768u + rl * 24u);
                float4 acc = float4(xp[0]) * w0a;
                acc = fma(float4(xp[1]), w0b, acc);
                acc = fma(float4(xp[2]), w1a, acc);
                acc = fma(float4(xp[3]), w1b, acc);
                acc = fma(float4(xp[4]), w2a, acc);
                acc = fma(float4(xp[5]), w2b, acc);
                const float sum = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * sc;
                if (lane == 0u) {
                    float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
                    out[(ulong)sm * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
                }
            }
        }
        return;
    }

    // Generic exact path for all remaining rates r ∈ {0, 1, 2, 3, 5, 6}: decode weights ONCE across all cnt slots!
    const uint d0 = delta[0], d1 = delta[1], d2 = delta[2], d3 = delta[3];
    const uint d4 = delta[4], d5 = delta[5], d6 = delta[6], d7 = delta[7];
    for (uint ri = 0u; ri < RPS; ++ri) {
        const uint row = base_row + ri; if (row >= 4096u) break;
        const float sc = (float)scale[row];
        const device uint* rd = raw + row * stride;
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint k = 0u; k < 3u; ++k) {
            const uint g = lane + k * 32u;
            const uint bit = (95u - g) * width;
            const uint j = bit >> 5u, off = bit & 31u;
            const uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
            const uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            const float4 wa = float4(lut[(bits>>d0)&4095u], lut[(bits>>d1)&4095u], lut[(bits>>d2)&4095u], lut[(bits>>d3)&4095u]);
            const float4 wb = float4(lut[(bits>>d4)&4095u], lut[(bits>>d5)&4095u], lut[(bits>>d6)&4095u], lut[(bits>>d7)&4095u]);
            for (uint mi = 0u; mi < cnt; ++mi) {
                const uint sm = (uint)u_slots[u * MM + mi];
                const device half4* vh = (const device half4*)(x + (ulong)slot_tok[sm] * 768u + g * 8u);
                acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
            }
        }
        for (uint mi = 0u; mi < cnt; ++mi) {
            const uint sm = (uint)u_slots[u * MM + mi];
            const float sum = simd_sum(acc[mi]) * sc;
            if (lane == 0u) {
                float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)sm * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
        }
    }
}

kernel void m5_f128_mixed_w2_dedup(
    const device half*    x        [[buffer(0)]],
    const device uint*    slab     [[buffer(1)]],
    const device uint*    u_blocks [[buffer(2)]],
    const device uchar*   u_rates  [[buffer(3)]],
    const device uint*    u_cnt    [[buffer(4)]],
    const device uchar*   u_slots  [[buffer(5)]],
    const device uchar*   shifts   [[buffer(6)]],
    const device half*    book     [[buffer(7)]],
    const device M5Half8* F        [[buffer(8)]],
    const device M5Half8* Fr1      [[buffer(9)]],
    device bfloat*        out      [[buffer(10)]],
    constant M5MoeDedupParams& mp  [[buffer(11)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 4u, RPS = 4u;
    const uint tid = tid2.x;
    const uint MM = mp.max_m;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    const uint r = (uint)u_rates[u];
    const device uint* base_slab = slab + (ulong)u_blocks[u] * 4ul;
    const uint width = 8u + 2u * r;
    const uint stride = (4096u * width + 255u) / 256u;
    const uint start_w2 = 4096u * ((768u * width + 255u) / 256u) + 2048u;
    const device uint* raw = base_slab + start_w2;
    const device half* scale = (const device half*)(raw + 768u * stride);
    const device half* lut = book + 4096u * r;
    const device half* lut_s = book + 4096u * 3u;
    const device uchar* delta = shifts + 8u * r;

    // Fast coalesced Fiber128-Triple W2 path for r == 4, 5, 6 (covers ~98% of non-r3 experts!)
    if (r == 4u || r == 5u || r == 6u) {
        const uint w_span = (32u * width + 31u) / 32u + 2u;
        for (uint m0 = 0u; m0 < cnt; m0 += 2u) {
            uint rem = cnt - m0;
            uint s0 = (uint)u_slots[u * MM + m0];
            uint s1 = (rem > 1u) ? (uint)u_slots[u * MM + m0 + 1u] : s0;
            float a0[RPS] = {0.0f}, a1[RPS] = {0.0f};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {
                const device half4* v0 = (const device half4*)(x + (ulong)s0 * 4096u + col);
                float4 x0a = float4(v0[0]), x0b = float4(v0[1]);
                float4 x1a = float4(0.0f), x1b = float4(0.0f);
                if (rem > 1u) {
                    const device half4* v1 = (const device half4*)(x + (ulong)s1 * 4096u + col);
                    x1a = float4(v1[0]); x1b = float4(v1[1]);
                }
                uint bit_min = 511u * width - ((col - lane * 8u + 248u) >> 3u) * width;
                uint w_base = bit_min >> 5u;
                uint bit = 511u * width - (col >> 3u) * width;
                uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    uint row = base_row + ri; if (row >= 768u) break;
                    const device uint* rd = raw + row * stride;
                    uint w_in = (lane < w_span && (w_base + lane) < stride) ? rd[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, (ushort)j_rel);
                    uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    float4 w0, w1;
                    if (r == 4u) {
                        half3 a = m5_dec_t22(F, bits >> 10u); half3 bv = m5_dec_t22(F, bits >> 4u); half2 c = m5_dec_p2(F, bits);
                        w0 = float4(a.x, a.y, a.z, bv.x); w1 = float4(bv.y, bv.z, c.x, c.y);
                    } else if (r == 5u) {
                        half3 a = m5_dec_t22(F, bits >> 12u); half3 bv = m5_dec_t22(F, bits >> 5u);
                        w0 = float4(a.x, a.y, a.z, bv.x); w1 = float4(bv.y, bv.z, lut_s[(bits >> 3u) & 4095u], lut_s[bits & 4095u]);
                    } else {
                        half2 pa = m5_dec_p2(F, bits >> 13u); half2 pb = m5_dec_p2(F, bits >> 8u); half2 pc = m5_dec_p2(F, bits >> 3u);
                        w0 = float4(lut_s[(bits >> 18u) & 4095u], pa.x, pa.y, pb.x); w1 = float4(pb.y, pc.x, pc.y, lut_s[bits & 4095u]);
                    }
                    a0[ri] += dot(x0a, w0) + dot(x0b, w1);
                    if (rem > 1u) a1[ri] += dot(x1a, w0) + dot(x1b, w1);
                }
            }
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                uint row = base_row + ri; if (row >= 768u) break;
                float sc = (float)scale[row];
                float r0 = simd_sum(a0[ri]) * sc;
                float r1 = (rem > 1u) ? (simd_sum(a1[ri]) * sc) : 0.0f;
                if (lane == 0u) {
                    out[(ulong)s0 * 768u + row] = (bfloat)r0;
                    if (rem > 1u) out[(ulong)s1 * 768u + row] = (bfloat)r1;
                }
            }
        }
        return;
    }

    // Generic exact path for r ∈ {0, 1, 2, 3}: decode weights ONCE across all cnt slots!
    const uint d0 = delta[0], d1 = delta[1], d2 = delta[2], d3 = delta[3];
    const uint d4 = delta[4], d5 = delta[5], d6 = delta[6], d7 = delta[7];
    for (uint ri = 0u; ri < RPS; ++ri) {
        const uint row = base_row + ri; if (row >= 768u) break;
        const device uint* rd = raw + row * stride;
        const float sc = (float)scale[row];
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint col = lane * 8u; col < 4096u; col += 256u) {
            const uint bit = (511u - (col >> 3u)) * width;
            const uint j = bit >> 5u, off = bit & 31u;
            const uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
            const uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            const float4 w0 = float4(lut[(bits>>d0)&4095u], lut[(bits>>d1)&4095u], lut[(bits>>d2)&4095u], lut[(bits>>d3)&4095u]);
            const float4 w1 = float4(lut[(bits>>d4)&4095u], lut[(bits>>d5)&4095u], lut[(bits>>d6)&4095u], lut[(bits>>d7)&4095u]);
            for (uint mi = 0u; mi < cnt; ++mi) {
                const uint sm = (uint)u_slots[u * MM + mi];
                const device half4* vh = (const device half4*)(x + (ulong)sm * 4096u + col);
                acc[mi] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
            }
        }
        for (uint mi = 0u; mi < cnt; ++mi) {
            const uint sm = (uint)u_slots[u * MM + mi];
            const float s = simd_sum(acc[mi]) * sc;
            if (lane == 0u) out[(ulong)sm * 768u + row] = (bfloat)s;
        }
    }
}

// Fused MoE weighted sum + BF16 cast + RMSNorm (D=768, eps=1e-5, top_k=10). Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void m5_weighted_sum_rmsnorm(
    const device bfloat* outputs [[buffer(0)]],
    const device float*  weights [[buffer(1)]],
    const device bfloat* norm_w  [[buffer(2)]],
    device bfloat*       out     [[buffer(3)]],
    constant uint&       top_k   [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 768u;
    threadgroup float tg_w[16];
    if (tid < top_k) tg_w[tid] = weights[row * top_k + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    ulong base = (ulong)row * top_k * D;
    for (uint k = 0u; k < top_k; ++k) {
        float wk = tg_w[k];
        ulong off = base + (ulong)k * D;
        a0 += (float)outputs[off + tid] * wk;
        a1 += (float)outputs[off + tid + 256u] * wk;
        a2 += (float)outputs[off + tid + 512u] * wk;
    }
    a0 = (float)(bfloat)a0; a1 = (float)(bfloat)a1; a2 = (float)(bfloat)a2;
    float sq = simd_sum(a0 * a0 + a1 * a1 + a2 * a2);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
    float inv = rsqrt(tot * (1.0f / (float)D) + 1e-5f);
    out[(ulong)row * D + tid]        = (bfloat)(a0 * inv * (float)norm_w[tid]);
    out[(ulong)row * D + tid + 256u] = (bfloat)(a1 * inv * (float)norm_w[tid + 256u]);
    out[(ulong)row * D + tid + 512u] = (bfloat)(a2 * inv * (float)norm_w[tid + 512u]);
}

// Split-MoE inverse-permuted weighted sum + BF16 cast + RMSNorm (D=768, eps=1e-5)
kernel void m5_weighted_sum_rmsnorm_perm(
    const device bfloat* outputs  [[buffer(0)]],
    const device uint*   inv_perm [[buffer(1)]],
    const device float*  weights  [[buffer(2)]],
    const device bfloat* norm_w   [[buffer(3)]],
    device bfloat*       out      [[buffer(4)]],
    constant uint&       top_k    [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 768u;
    threadgroup float tg_w[16];
    threadgroup uint tg_p[16];
    if (tid < top_k) {
        uint ridx = row * top_k + tid;
        tg_w[tid] = weights[ridx];
        tg_p[tid] = inv_perm[ridx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint k = 0u; k < top_k; ++k) {
        float wk = tg_w[k];
        ulong off = (ulong)tg_p[k] * D;
        a0 += (float)outputs[off + tid] * wk;
        a1 += (float)outputs[off + tid + 256u] * wk;
        a2 += (float)outputs[off + tid + 512u] * wk;
    }
    a0 = (float)(bfloat)a0; a1 = (float)(bfloat)a1; a2 = (float)(bfloat)a2;
    float sq = simd_sum(a0 * a0 + a1 * a1 + a2 * a2);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
    float inv = rsqrt(tot * (1.0f / (float)D) + 1e-5f);
    out[(ulong)row * D + tid]        = (bfloat)(a0 * inv * (float)norm_w[tid]);
    out[(ulong)row * D + tid + 256u] = (bfloat)(a1 * inv * (float)norm_w[tid + 256u]);
    out[(ulong)row * D + tid + 512u] = (bfloat)(a2 * inv * (float)norm_w[tid + 512u]);
}

// ============================================================================
// Section 6: Lookup-Gate Exact Softmax Prob + Rank in 1 Tiny Dispatch
// ============================================================================
struct M5LookupGateParams {
    uint V;
    uint n_cands;
    float inv_temp;
};

// Grid: (1, 1, 1), TG: (256, 1, 1) -> writes out[c*2 + 0] = prob, out[c*2 + 1] = rank
kernel void m5_lookup_gate_f32(
    const device float* logits   [[buffer(0)]],
    const device uint*  cand_ids [[buffer(1)]],
    device float*       out      [[buffer(2)]], // [n_cands, 2]
    constant M5LookupGateParams& p [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint V = p.V, nc = p.n_cands;
    const float inv_t = p.inv_temp;
    threadgroup float tg_max[8], tg_sum[8], tg_cv[8];
    threadgroup uint tg_rk[8][8];

    if (tid < nc) tg_cv[tid] = logits[cand_ids[tid]] * inv_t;
    float my_max = -INFINITY;
    for (uint i = tid; i < V; i += 256u) {
        float v = logits[i] * inv_t;
        if (v > my_max) my_max = v;
    }
    my_max = simd_max(my_max);
    if (lane == 0u) tg_max[sg] = my_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = tg_max[0];
    #pragma unroll
    for (uint s = 1u; s < 8u; ++s) gmax = max(gmax, tg_max[s]);

    float my_sum = 0.0f;
    uint my_rk[8] = {0,0,0,0,0,0,0,0};
    for (uint i = tid; i < V; i += 256u) {
        float v = logits[i] * inv_t;
        my_sum += exp(v - gmax);
        for (uint c = 0u; c < nc; ++c) {
            if (v > tg_cv[c]) my_rk[c] += 1u;
        }
    }
    my_sum = simd_sum(my_sum);
    if (lane == 0u) tg_sum[sg] = my_sum;
    for (uint c = 0u; c < nc; ++c) {
        uint rs = simd_sum(my_rk[c]);
        if (lane == 0u) tg_rk[c][sg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_sum[s];
        float inv_tot = 1.0f / max(tot, 1e-30f);
        for (uint c = 0u; c < nc; ++c) {
            uint rk = 0u;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) rk += tg_rk[c][s];
            out[c * 2u + 0u] = exp(tg_cv[c] - gmax) * inv_tot;
            out[c * 2u + 1u] = (float)rk;
        }
    }
}
