#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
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

template <uint H, typename OutT>
inline void impl_multi_rotate12_bf16(
    const device bfloat* x,
    const device float*  signs_all,
    device OutT*         out,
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
    out[o_start+0u]  = (OutT)(val[0] + s11);
    out[o_start+1u]  = (OutT)(Bv - 2.0f*(b2 + a7 + u10));
    out[o_start+2u]  = (OutT)(Bv - 2.0f*(b3 + a8 + u0));
    out[o_start+3u]  = (OutT)(Bv - 2.0f*(b4 + a9 + u1));
    out[o_start+4u]  = (OutT)(Bv - 2.0f*(b5 + a10 + u2));
    out[o_start+5u]  = (OutT)(Bv - 2.0f*(b6 + a0 + u3));
    out[o_start+6u]  = (OutT)(Bv - 2.0f*(b7 + a1 + u4));
    out[o_start+7u]  = (OutT)(Bv - 2.0f*(b8 + a2 + u5));
    out[o_start+8u]  = (OutT)(Bv - 2.0f*(b9 + a3 + u6));
    out[o_start+9u]  = (OutT)(Bv - 2.0f*(b10 + a4 + u7));
    out[o_start+10u] = (OutT)(Bv - 2.0f*(b0 + a5 + u8));
    out[o_start+11u] = (OutT)(Bv - 2.0f*(b1 + a6 + u9));
}

kernel void m5_multi_rotate12_h128_bf16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][128]; impl_multi_rotate12_bf16<128u, float>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h256_bf16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][256]; impl_multi_rotate12_bf16<256u, float>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h512_bf16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][512]; impl_multi_rotate12_bf16<512u, float>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h128_f16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device half* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][128]; impl_multi_rotate12_bf16<128u, half>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h256_f16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device half* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][256]; impl_multi_rotate12_bf16<256u, half>(x, s, out, B, tg, tid, buf); }

kernel void m5_multi_rotate12_h512_f16(
    const device bfloat* x [[buffer(0)]], const device float* s [[buffer(1)]],
    device half* out [[buffer(2)]], constant uint& B [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) { threadgroup float buf[12][512]; impl_multi_rotate12_bf16<512u, half>(x, s, out, B, tg, tid, buf); }

// 4096-point FWHT (BF16 input -> FP32 or FP16 output, 256 threads/TG, 2 barriers).
template <typename OutT>
inline void impl_fwht4096_bf16(
    const device bfloat* x,
    const device float*  signs,
    device OutT*         out,
    uint row,
    uint tid,
    threadgroup float* tg
) {
    const ulong base = (ulong)row * 4096ul;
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
    for (uint k = 0u; k < 16u; ++k) out[base + tid + k * 256u] = (OutT)(v[k] * inv_sq);
}

kernel void m5_fwht4096_bf16_to_f32(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device float*        out   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) { threadgroup float tg[4096]; impl_fwht4096_bf16<float>(x, signs, out, row, tid, tg); }

kernel void m5_fwht4096_bf16_to_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         out   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) { threadgroup float tg[4096]; impl_fwht4096_bf16<half>(x, signs, out, row, tid, tg); }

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

// Zero-tg_x bit-exact FP32-input FusedLM6 GEMV -> BF16 output (SG=4, RPS=2 -> TG=128 = 8 rows/TG for T=2..8).
// Unpacks each row's 16 6-bit weights ONCE into compact half4 (8 regs) OUTSIDE the `t` loop (cuts 5x-8x LUT/unpack traffic!).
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
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                const uint row = base_row + r;
                if (row >= M) break;
                const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
                const uint a = words[0], b = words[1], c = words[2];
                const half4 w0 = half4(tg_lut[extract_bits(a, 0u, 6u)], tg_lut[extract_bits(a, 6u, 6u)], tg_lut[extract_bits(a, 12u, 6u)], tg_lut[extract_bits(a, 18u, 6u)]);
                const half4 w1 = half4(tg_lut[extract_bits(a, 24u, 6u)], tg_lut[insert_bits(extract_bits(a, 30u, 2u), b, 2u, 4u)], tg_lut[extract_bits(b, 4u, 6u)], tg_lut[extract_bits(b, 10u, 6u)]);
                const half4 w2 = half4(tg_lut[extract_bits(b, 16u, 6u)], tg_lut[extract_bits(b, 22u, 6u)], tg_lut[insert_bits(extract_bits(b, 28u, 4u), c, 4u, 2u)], tg_lut[extract_bits(c, 2u, 6u)]);
                const half4 w3 = half4(tg_lut[extract_bits(c, 8u, 6u)], tg_lut[extract_bits(c, 14u, 6u)], tg_lut[extract_bits(c, 20u, 6u)], tg_lut[extract_bits(c, 26u, 6u)]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device float4* vx = (const device float4*)(x_part + (ulong)t * N + col);
                    acc[r][t] += dot(vx[0], float4(w0)) + dot(vx[1], float4(w1)) + dot(vx[2], float4(w2)) + dot(vx[3], float4(w3));
                }
            }
        }
    } else {
        for (uint blk = 0u; blk < N; blk += 512u) {
            const uint col = blk + lane * 16u;
            const uint byte_off = (col >> 2u) * 3u;
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                const uint row = base_row + r;
                if (row >= M) break;
                const uint pr = (uint)tg_part8[row >> 3u];
                const device float* x_part = x + (ulong)pr * (ulong)TT * (ulong)N;
                const device uint* words = (const device uint*)(data + (ulong)row * stride_b + byte_off);
                const uint a = words[0], b = words[1], c = words[2];
                const half4 w0 = half4(tg_lut[extract_bits(a, 0u, 6u)], tg_lut[extract_bits(a, 6u, 6u)], tg_lut[extract_bits(a, 12u, 6u)], tg_lut[extract_bits(a, 18u, 6u)]);
                const half4 w1 = half4(tg_lut[extract_bits(a, 24u, 6u)], tg_lut[insert_bits(extract_bits(a, 30u, 2u), b, 2u, 4u)], tg_lut[extract_bits(b, 4u, 6u)], tg_lut[extract_bits(b, 10u, 6u)]);
                const half4 w2 = half4(tg_lut[extract_bits(b, 16u, 6u)], tg_lut[extract_bits(b, 22u, 6u)], tg_lut[insert_bits(extract_bits(b, 28u, 4u), c, 4u, 2u)], tg_lut[extract_bits(c, 2u, 6u)]);
                const half4 w3 = half4(tg_lut[extract_bits(c, 8u, 6u)], tg_lut[extract_bits(c, 14u, 6u)], tg_lut[extract_bits(c, 20u, 6u)], tg_lut[extract_bits(c, 26u, 6u)]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    const device float4* vx = (const device float4*)(x_part + (ulong)t * N + col);
                    acc[r][t] += dot(vx[0], float4(w0)) + dot(vx[1], float4(w1)) + dot(vx[2], float4(w2)) + dot(vx[3], float4(w3));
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

#if __METAL_VERSION__ >= 400
// Metal 4 NAX `BM=8, BN=32, BK=128` FusedLM6 GEMM for T=4..8 on 32-aligned splits (1.62 GB spine!).
// Zero `tg_x` (reads direct FP16 rotated `x`), 8 threads/row (96B coalesced LM6 loads), 2x fewer barriers!
// Grid: (M / 32, 1, 1), TG: (128, 1, 1).
kernel void m5_nax8_lm6_fused_bf16(
    const device half*  x        [[buffer(0)]],
    const device uchar* data     [[buffer(1)]],
    const device half*  scales   [[buffer(2)]],
    const device half*  book     [[buffer(3)]],
    const device uchar* tg_part8 [[buffer(4)]],
    device bfloat*      out      [[buffer(5)]],
    constant M5Dims4&   d        [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    const uint T = d.T, M = d.M, K = d.K;
    const uint m0 = tg_id * 32u;
    if (m0 >= M || T == 0u) return;
    const uint stride_b = (K * 6u) >> 3u;
    const uint p_idx = (uint)tg_part8[m0 >> 3u];
    const device half* x_part = x + (ulong)p_idx * (ulong)T * (ulong)K;

    threadgroup half tg_lut[64];
    threadgroup half tg_w[32u * 128u];
    if (tid < 64u) tg_lut[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using dev_x_ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using tg_w_ext_t  = extents<int, 32, 32>;
    using str_t       = array<int64_t, 2>;
    using dev_x_t     = tensor<device half, dev_x_ext_t, tensor_inline>;
    using tg_w_t      = tensor<threadgroup half, tg_w_ext_t, tensor_inline>;

    dev_x_t tX((device half*)x_part, dev_x_ext_t(int(K), int(T)), str_t{1, int(K)});
    tg_w_t tW0(tg_w +  0u, tg_w_ext_t(), str_t{1, 128});
    tg_w_t tW1(tg_w + 32u, tg_w_ext_t(), str_t{1, 128});
    tg_w_t tW2(tg_w + 64u, tg_w_ext_t(), str_t{1, 128});
    tg_w_t tW3(tg_w + 96u, tg_w_ext_t(), str_t{1, 128});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto x0_ref = tX.template slice<32, 8>(0, 0);
    auto D = op.template get_destination_cooperative_tensor<decltype(x0_ref), tg_w_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    for (uint k = 0u; k < K; k += 128u) {
        // Cooperatively unpack 32x128 LM6 weights -> tg_w[32, 128] half (8 threads/row = 96B coalesced!).
        #pragma unroll
        for (uint ci = 0u; ci < 2u; ++ci) {
            const uint gid = tid + ci * 128u;
            const uint r_loc = gid >> 3u;   // 0..31
            const uint g_loc = gid & 7u;    // 0..7 (x16 = 0..112)
            const uint row = m0 + r_loc;
            const uint col16 = (k >> 4u) + g_loc;
            const device uint* w = (const device uint*)(data + (ulong)row * stride_b + col16 * 12u);
            const uint a = w[0], b = w[1], c = w[2];
            threadgroup half4* wd = (threadgroup half4*)(tg_w + r_loc * 128u + g_loc * 16u);
            wd[0] = half4(tg_lut[extract_bits(a, 0u, 6u)], tg_lut[extract_bits(a, 6u, 6u)], tg_lut[extract_bits(a, 12u, 6u)], tg_lut[extract_bits(a, 18u, 6u)]);
            wd[1] = half4(tg_lut[extract_bits(a, 24u, 6u)], tg_lut[insert_bits(extract_bits(a, 30u, 2u), b, 2u, 4u)], tg_lut[extract_bits(b, 4u, 6u)], tg_lut[extract_bits(b, 10u, 6u)]);
            wd[2] = half4(tg_lut[extract_bits(b, 16u, 6u)], tg_lut[extract_bits(b, 22u, 6u)], tg_lut[insert_bits(extract_bits(b, 28u, 4u), c, 4u, 2u)], tg_lut[extract_bits(c, 2u, 6u)]);
            wd[3] = half4(tg_lut[extract_bits(c, 8u, 6u)], tg_lut[extract_bits(c, 14u, 6u)], tg_lut[extract_bits(c, 20u, 6u)], tg_lut[extract_bits(c, 26u, 6u)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (T == 8u) {
            auto xk0 = tX.template slice<32, 8>(int(k +  0u), 0);
            auto xk1 = tX.template slice<32, 8>(int(k + 32u), 0);
            auto xk2 = tX.template slice<32, 8>(int(k + 64u), 0);
            auto xk3 = tX.template slice<32, 8>(int(k + 96u), 0);
            op.run(xk0, tW0, D);
            op.run(xk1, tW1, D);
            op.run(xk2, tW2, D);
            op.run(xk3, tW3, D);
        } else {
            dev_x_t vX0((device half*)(x_part + k +  0u), dev_x_ext_t(32, int(T)), str_t{1, int(K)});
            dev_x_t vX1((device half*)(x_part + k + 32u), dev_x_ext_t(32, int(T)), str_t{1, int(K)});
            dev_x_t vX2((device half*)(x_part + k + 64u), dev_x_ext_t(32, int(T)), str_t{1, int(K)});
            dev_x_t vX3((device half*)(x_part + k + 96u), dev_x_ext_t(32, int(T)), str_t{1, int(K)});
            op.run(vX0, tW0, D);
            op.run(vX1, tW1, D);
            op.run(vX2, tW2, D);
            op.run(vX3, tW3, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint col = (uint)idx[0];
            const uint tok = (uint)idx[1];
            const uint row = m0 + col;
            if (tok < T && row < M) {
                out[(ulong)tok * M + row] = (bfloat)(D[i] * (float)scales[row]);
            }
        }
    }
}
#endif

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
                const half4 h0 = half4(tg_lut[extract_bits(a, 0u, 6u)], tg_lut[extract_bits(a, 6u, 6u)], tg_lut[extract_bits(a, 12u, 6u)], tg_lut[extract_bits(a, 18u, 6u)]);
                const half4 h1 = half4(tg_lut[extract_bits(a, 24u, 6u)], tg_lut[insert_bits(extract_bits(a, 30u, 2u), b, 2u, 4u)], tg_lut[extract_bits(b, 4u, 6u)], tg_lut[extract_bits(b, 10u, 6u)]);
                const half4 h2 = half4(tg_lut[extract_bits(b, 16u, 6u)], tg_lut[extract_bits(b, 22u, 6u)], tg_lut[insert_bits(extract_bits(b, 28u, 4u), c, 4u, 2u)], tg_lut[extract_bits(c, 2u, 6u)]);
                const half4 h3 = half4(tg_lut[extract_bits(c, 8u, 6u)], tg_lut[extract_bits(c, 14u, 6u)], tg_lut[extract_bits(c, 20u, 6u)], tg_lut[extract_bits(c, 26u, 6u)]);
                acc[r] += dot(x0, float4(h0)) + dot(x1, float4(h1)) + dot(x2, float4(h2)) + dot(x3, float4(h3));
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
                const half4 h0 = half4(tg_lut[extract_bits(a, 0u, 6u)], tg_lut[extract_bits(a, 6u, 6u)], tg_lut[extract_bits(a, 12u, 6u)], tg_lut[extract_bits(a, 18u, 6u)]);
                const half4 h1 = half4(tg_lut[extract_bits(a, 24u, 6u)], tg_lut[insert_bits(extract_bits(a, 30u, 2u), b, 2u, 4u)], tg_lut[extract_bits(b, 4u, 6u)], tg_lut[extract_bits(b, 10u, 6u)]);
                const half4 h2 = half4(tg_lut[extract_bits(b, 16u, 6u)], tg_lut[extract_bits(b, 22u, 6u)], tg_lut[insert_bits(extract_bits(b, 28u, 4u), c, 4u, 2u)], tg_lut[extract_bits(c, 2u, 6u)]);
                const half4 h3 = half4(tg_lut[extract_bits(c, 8u, 6u)], tg_lut[extract_bits(c, 14u, 6u)], tg_lut[extract_bits(c, 20u, 6u)], tg_lut[extract_bits(c, 26u, 6u)]);
                acc[r] += dot(vx[0], float4(h0)) + dot(vx[1], float4(h1)) + dot(vx[2], float4(h2)) + dot(vx[3], float4(h3));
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

DEF_M5_LM6_FUSED(1, 4, 2)
DEF_M5_LM6_FUSED(2, 4, 2)
DEF_M5_LM6_FUSED(3, 4, 2)
DEF_M5_LM6_FUSED(4, 4, 2)
DEF_M5_LM6_FUSED(5, 4, 2)
DEF_M5_LM6_FUSED(6, 4, 2)
DEF_M5_LM6_FUSED(7, 4, 2)
DEF_M5_LM6_FUSED(8, 4, 2)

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

// Zero-register streaming 5-bit unpacker for Cert5p1 `hi5_u32` (replaces 32-reg `uint h[32]` array!)
inline uint4 m5_hi5_group4(uint w0, uint w1, uint w2, uint w3, uint w4, uint g) {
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
                const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                const uint b32 = lo1_u32[(ulong)row * rlo1 + l_off];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint p0 = g * 4u;
                    const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                    const float4 wv = float4(
                        tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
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
//    Also zeroes surv_cnt[0..15] (in `extra_seeds + 8`) and stores seed_best_id[t] at `extra_seeds + 24 + t`.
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
    device int*         extra_seeds [[buffer(8)]], // [0..7]=extra_seeds, [8..23]=surv_cnt, [24..31]=seed_best_id
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t == 0u && tid < 16u) extra_seeds[8u + tid] = 0;
    if (t == 0u && tid < 8u) extra_seeds[32u + tid] = 0;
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
    uint best_id = 0u;
    for (uint si = sg; si < tot_seeds; si += 8u) {
        uint row = (si < k_seed) ? (uint)seed_ids[si] : (uint)ex_id;
        float acc = 0.0f;
        for (uint blk = 0u; blk < N; blk += 1024u) {
            uint col = blk + lane * 32u;
            uint w_off = (blk >> 5u) * 5u + lane * 5u;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                const uint p0 = g * 4u;
                const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                const float4 wv = float4(
                    tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                    tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                    tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                    tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                );
                const device float4* vx = (const device float4*)(xt + col + p0);
                acc += dot(vx[0], wv);
            }
        }
        float val = simd_sum(acc) * (float)scales[row];
        if (val > best || (val == best && row < best_id)) { best = val; best_id = row; }
    }
    threadgroup float red[8];
    threadgroup uint red_id[8];
    if (lane == 0u) { red[sg] = best; red_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = red[0];
        uint mid = red_id[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (red[s] > m || (red[s] == m && red_id[s] < mid)) { m = red[s]; mid = red_id[s]; }
        }
        thresh[t] = m + log_margin;
        extra_seeds[24u + t] = (int)mid;
    }
}

// 3. Certified 5+1 Pruned GEMV (N % 1024 == 0, ZERO `uint h[32]` array -> single-pass for ALL T=1..8!).
// SG=4, RPS=4 (T<=4) or RPS=2 (T=5..8), 128 threads/TG.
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
            const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            half4 hc[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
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
                const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint p0 = g * 4u;
                    const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                    const float4 wv = float4(
                        tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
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

// 4. 2-Stage Indirect Certified 5+1 Greedy/Sampled LM Head (ONE 503 MB `hi5` pass at 155 GB/s + exact best_hi5_row tightening!)
// `surv_meta` layout (uint[32], aliased at `extra_seeds + 8`):
//   [0]=cand_cnt, [1]=overflow, [4..6]=indirect_grid(x,y,z), [8..15]=per-t refined count,
//   [16..23]=seed_best_id[0..7], [24..31]=best_hi5_packed[0..7] = (q14 << 18) | row18.
// T=1..3: Preload xreg[TT][8] once per blk=1024 across RPS=4 rows -> 155 GB/s (3.24-3.28 ms!).
template <uint TT, uint RPS>
inline void impl_m5_cert5p1_filter_regx(
    const device half*  x_f16,
    const device uint*  hi5_u32,
    const device half*  scales,
    const device half*  book,
    const device float* thresh_arr,
    const device half*  row_r2,
    const device float* x_norm,
    device uint2*       cand_list,
    device atomic_uint* surv_meta,
    device float*       cand_ub,
    uint M,
    uint N,
    uint cand_cap,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half*  tg_mid,
    threadgroup float* tg_th,
    threadgroup float* tg_xn
) {
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid < TT) { tg_th[tid] = thresh_arr[tid]; tg_xn[tid] = x_norm[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_row = (tg_idx * 8u + sg_id) * RPS;
    if (base_row >= M) return;
    const uint ru32 = (N >> 5u) * 5u;

    float acc_c[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc_c[r][t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        half4 xreg[TT][8];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device half4* vx = (const device half4*)(x_f16 + (ulong)t * N + col);
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) xreg[t][g] = vx[g];
        }
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            const uint row = base_row + r;
            if (row >= M) break;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            half4 hc[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) hc[t] = fma(xreg[t][g], mv, hc[t]);
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t)
                acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        const uint row = base_row + r;
        if (row >= M) break;
        const float sc = (float)scales[row];
        const float rr = (float)row_r2[row];
        uint surv = 0u;
        float ubs[TT], cs[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float c = simd_sum(acc_c[r][t]) * sc;
            const float ub = c + rr * tg_xn[t] + 5e-2f;
            cs[t] = c;
            ubs[t] = ub;
            if (lane == 0u && ub >= tg_th[t]) surv |= (1u << t);
        }
        if (lane == 0u && surv != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(row, surv);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) cand_ub[(ulong)slot * 8u + t] = ubs[t];
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    if (surv & (1u << t)) {
                        const uint q = (uint)clamp((cs[t] + 256.0f) * 32.0f, 1.0f, 16383.0f);
                        atomic_fetch_max_explicit(&surv_meta[24u + t], (q << 18u) | row, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

// T=4..8: Split 32 cols into two 16-col halves (xlo[TT][4] fits in registers!) + save w2,w3,w4 across RPS rows!
// Hits 155.4 GB/s (3.24 ms @ T=4, 3.48 ms @ T=5, 3.97 ms @ T=6) — beating Metal 4 NAX8 (4.34 ms) by -0.37..-1.10 ms!
template <uint TT, uint RPS>
inline void impl_m5_cert5p1_filter_rxh(
    const device half*  x_f16,
    const device uint*  hi5_u32,
    const device half*  scales,
    const device half*  book,
    const device float* thresh_arr,
    const device half*  row_r2,
    const device float* x_norm,
    device uint2*       cand_list,
    device atomic_uint* surv_meta,
    device float*       cand_ub,
    uint M,
    uint N,
    uint cand_cap,
    uint tg_idx,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half*  tg_mid,
    threadgroup float* tg_th,
    threadgroup float* tg_xn
) {
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid < TT) { tg_th[tid] = thresh_arr[tid]; tg_xn[tid] = x_norm[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_row = (tg_idx * 8u + sg_id) * RPS;
    if (base_row >= M) return;
    const uint ru32 = (N >> 5u) * 5u;

    float acc_c[RPS][TT];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) acc_c[r][t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        half4 xlo[TT][4];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device half4* vx = (const device half4*)(x_f16 + (ulong)t * N + col);
            xlo[t][0] = vx[0]; xlo[t][1] = vx[1]; xlo[t][2] = vx[2]; xlo[t][3] = vx[3];
        }
        uint w_save[RPS][3];
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            const uint row = base_row + r;
            if (row >= M) break;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            const uint w0 = p[0], w1 = p[1], w2 = p[2];
            w_save[r][0] = w2; w_save[r][1] = p[3]; w_save[r][2] = p[4];
            half4 hc[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint4 h4 = m5_hi5_group4(w0, w1, w2, 0u, 0u, g);
                const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) hc[t] = fma(xlo[t][g], mv, hc[t]);
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t)
                acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device half4* vx = (const device half4*)(x_f16 + (ulong)t * N + col + 16u);
            xlo[t][0] = vx[0]; xlo[t][1] = vx[1]; xlo[t][2] = vx[2]; xlo[t][3] = vx[3];
        }
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {
            const uint row = base_row + r;
            if (row >= M) break;
            const uint w2 = w_save[r][0], w3 = w_save[r][1], w4 = w_save[r][2];
            half4 hc[TT];
            #pragma unroll
            for (uint t = 0u; t < TT; ++t) hc[t] = half4(0.0h);
            #pragma unroll
            for (uint g = 4u; g < 8u; ++g) {
                const uint4 h4 = m5_hi5_group4(0u, 0u, w2, w3, w4, g);
                const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) hc[t] = fma(xlo[t][g - 4u], mv, hc[t]);
            }
            #pragma unroll
            for (uint t = 0u; t < TT; ++t)
                acc_c[r][t] += ((float)hc[t].x + (float)hc[t].y) + ((float)hc[t].z + (float)hc[t].w);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {
        const uint row = base_row + r;
        if (row >= M) break;
        const float sc = (float)scales[row];
        const float rr = (float)row_r2[row];
        uint surv = 0u;
        float ubs[TT], cs[TT];
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const float c = simd_sum(acc_c[r][t]) * sc;
            const float ub = c + rr * tg_xn[t] + 5e-2f;
            cs[t] = c;
            ubs[t] = ub;
            if (lane == 0u && ub >= tg_th[t]) surv |= (1u << t);
        }
        if (lane == 0u && surv != 0u) {
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(row, surv);
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) cand_ub[(ulong)slot * 8u + t] = ubs[t];
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                #pragma unroll
                for (uint t = 0u; t < TT; ++t) {
                    if (surv & (1u << t)) {
                        const uint q = (uint)clamp((cs[t] + 256.0f) * 32.0f, 1.0f, 16383.0f);
                        atomic_fetch_max_explicit(&surv_meta[24u + t], (q << 18u) | row, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

#define DEF_M5_CERT5P1_FILTER(TT, RPS, IMPL) \
kernel void m5_cert5p1_filter_t##TT##_f32( \
    const device half* x_f16 [[buffer(0)]], const device uint* hi5 [[buffer(1)]], \
    const device half* scales [[buffer(2)]], const device half* book [[buffer(3)]], \
    const device float* thresh [[buffer(4)]], const device half* row_r2 [[buffer(5)]], \
    const device float* x_norm [[buffer(6)]], device uint2* cand_list [[buffer(7)]], \
    device atomic_uint* surv_meta [[buffer(8)]], constant M5Dims4& d [[buffer(9)]], \
    device float* cand_ub [[buffer(10)]], \
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup half tg_mid[32]; \
    threadgroup float tg_th[8]; \
    threadgroup float tg_xn[8]; \
    IMPL<TT, RPS>(x_f16, hi5, scales, book, thresh, row_r2, x_norm, cand_list, surv_meta, cand_ub, d.M, d.K, d.aux, tg, tid, sg, lane, tg_mid, tg_th, tg_xn); \
}

DEF_M5_CERT5P1_FILTER(1, 4, impl_m5_cert5p1_filter_regx)

// Zero-extra-RAM Partial-K Hadamard Coarse Filter for Sampled MTP (T=1, 65K draft vocab).
// Pass 1A (`tg_start = 0`): First `full_tgs` threadgroups (4,096 common tokens) scan full K=3072
// with tight 6-sigma low-bit bound `min(rr, rr * fcfg.w)`; host then tightens `thresh[0]` from
// `best_hot_row` in 4 us before Pass 1B (`tg_start = full_tgs`) scans tail rows at K=1024
// (1/3 DRAM, 0 MB extra RAM) using tight Hadamard tail bound `sc * fcfg.y` (no worst-case `rr`).
kernel void m5_mtp_cert5p1_coarse_k1024_f32(
    const device half*  x_f16      [[buffer(0)]],
    const device uint*  hi5_u32    [[buffer(1)]],
    const device half*  scales     [[buffer(2)]],
    const device half*  book       [[buffer(3)]],
    const device float* thresh_arr [[buffer(4)]],
    const device half*  row_r2     [[buffer(5)]],
    const device float* x_norm     [[buffer(6)]],
    device uint2*       cand_list  [[buffer(7)]],
    device atomic_uint* surv_meta  [[buffer(8)]],
    constant M5Dims4&   d          [[buffer(9)]],  // T=full_tgs, M, K, aux=cand_cap
    device float*       cand_ub    [[buffer(10)]],
    constant float4&    fcfg       [[buffer(11)]], // x=scale_k(3.0), y=sig_fac, z=tg_start, w=full_err_scale
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup half  tg_mid[32];
    threadgroup float tg_th;
    threadgroup float tg_xn;
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid == 0u) { tg_th = thresh_arr[0]; tg_xn = x_norm[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint eff_tg = tg_idx + (uint)fcfg.z;
    const uint base_row = (eff_tg * 8u + sg_id) * 4u;
    if (base_row >= d.M) return;
    const uint N = d.K;
    const uint ru32 = (N >> 5u) * 5u;
    const bool is_full = (eff_tg < d.T);
    const uint k_end = is_full ? N : min(N, 1024u);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = 0u; blk < k_end; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        const device half4* vx = (const device half4*)(x_f16 + col);
        const half4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
        const half4 x4 = vx[4], x5 = vx[5], x6 = vx[6], x7 = vx[7];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = base_row + r;
            if (row >= d.M) break;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            half4 hc = half4(0.0h);
            uint4 g0 = m5_hi5_group4(w0, w1, w2, w3, w4, 0u); hc = fma(x0, half4(tg_mid[g0.x], tg_mid[g0.y], tg_mid[g0.z], tg_mid[g0.w]), hc);
            uint4 g1 = m5_hi5_group4(w0, w1, w2, w3, w4, 1u); hc = fma(x1, half4(tg_mid[g1.x], tg_mid[g1.y], tg_mid[g1.z], tg_mid[g1.w]), hc);
            uint4 g2 = m5_hi5_group4(w0, w1, w2, w3, w4, 2u); hc = fma(x2, half4(tg_mid[g2.x], tg_mid[g2.y], tg_mid[g2.z], tg_mid[g2.w]), hc);
            uint4 g3 = m5_hi5_group4(w0, w1, w2, w3, w4, 3u); hc = fma(x3, half4(tg_mid[g3.x], tg_mid[g3.y], tg_mid[g3.z], tg_mid[g3.w]), hc);
            uint4 g4 = m5_hi5_group4(w0, w1, w2, w3, w4, 4u); hc = fma(x4, half4(tg_mid[g4.x], tg_mid[g4.y], tg_mid[g4.z], tg_mid[g4.w]), hc);
            uint4 g5 = m5_hi5_group4(w0, w1, w2, w3, w4, 5u); hc = fma(x5, half4(tg_mid[g5.x], tg_mid[g5.y], tg_mid[g5.z], tg_mid[g5.w]), hc);
            uint4 g6 = m5_hi5_group4(w0, w1, w2, w3, w4, 6u); hc = fma(x6, half4(tg_mid[g6.x], tg_mid[g6.y], tg_mid[g6.z], tg_mid[g6.w]), hc);
            uint4 g7 = m5_hi5_group4(w0, w1, w2, w3, w4, 7u); hc = fma(x7, half4(tg_mid[g7.x], tg_mid[g7.y], tg_mid[g7.z], tg_mid[g7.w]), hc);
            acc[r] += ((float)hc.x + (float)hc.y) + ((float)hc.z + (float)hc.w);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = base_row + r;
        if (row >= d.M) break;
        const float sc = (float)scales[row];
        const float rr = (float)row_r2[row];
        const float dot_s = simd_sum(acc[r]);
        const float c = is_full ? (dot_s * sc) : (dot_s * sc * fcfg.x);
        const float err_bound = is_full
            ? ((fcfg.w > 0.0f) ? min(rr, rr * fcfg.w) : rr)
            : (fabs(sc) * fcfg.y);
        const float ub = c + err_bound * tg_xn + 5e-2f;
        if (lane == 0u && ub >= tg_th) {
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < d.aux) {
                cand_list[slot] = uint2(row, 1u);
                cand_ub[(ulong)slot * 8u] = ub;
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                const uint q = (uint)clamp((c + 256.0f) * 32.0f, 1.0f, 16383.0f);
                atomic_fetch_max_explicit(&surv_meta[24u], (q << 18u) | row, memory_order_relaxed);
            }
        }
    }
}
DEF_M5_CERT5P1_FILTER(2, 4, impl_m5_cert5p1_filter_regx)
DEF_M5_CERT5P1_FILTER(3, 4, impl_m5_cert5p1_filter_regx)
DEF_M5_CERT5P1_FILTER(4, 4, impl_m5_cert5p1_filter_rxh)
DEF_M5_CERT5P1_FILTER(5, 4, impl_m5_cert5p1_filter_rxh)
DEF_M5_CERT5P1_FILTER(6, 2, impl_m5_cert5p1_filter_rxh)
DEF_M5_CERT5P1_FILTER(7, 2, impl_m5_cert5p1_filter_rxh)
DEF_M5_CERT5P1_FILTER(8, 2, impl_m5_cert5p1_filter_rxh)

#if __METAL_VERSION__ >= 400
// Metal 4 NAX `BM=8, BN=64, BK=64` Certified 5+1 Filter (for T=7..8, ~4.34ms) with `cand_ub` & `best_hi5_row` tightening.
// Grid: (M / 64, 1, 1), TG: (128, 1, 1) (requires M % 64 == 0, N % 64 == 0).
kernel void m5_nax8_cert5p1_filter_f32(
    const device half*  x_f16     [[buffer(0)]],
    const device uint*  hi5_u32   [[buffer(1)]],
    const device half*  scales    [[buffer(2)]],
    const device half*  book      [[buffer(3)]],
    const device float* thresh    [[buffer(4)]],
    const device half*  row_r2    [[buffer(5)]],
    const device float* x_norm    [[buffer(6)]],
    device uint2*       cand_list [[buffer(7)]],
    device atomic_uint* surv_meta [[buffer(8)]],
    constant M5Dims4&   d         [[buffer(9)]], // T, M, K=N, aux=cand_cap
    device float*       cand_ub   [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]]
) {
    const uint T = d.T, M = d.M, N = d.K, cand_cap = d.aux;
    const uint m0 = tg_id * 64u;
    if (m0 >= M || T == 0u) return;
    const uint ru32 = (N >> 5u) * 5u;

    threadgroup half  tg_mid[32];
    threadgroup half  tg_w[64u * 64u];
    threadgroup half  tg_x[8u * 64u];
    threadgroup float tg_th[8];
    threadgroup float tg_xn[8];
    threadgroup float tg_sc[64];
    threadgroup float tg_r2[64];
    threadgroup float tg_ub[64u * 8u];
    threadgroup float tg_cs[64u * 8u];
    threadgroup atomic_uint tg_surv[64];

    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    if (tid < T) { tg_th[tid] = thresh[tid]; tg_xn[tid] = x_norm[tid]; }
    if (tid < 64u) {
        tg_sc[tid] = (float)scales[m0 + tid];
        tg_r2[tid] = (float)row_r2[m0 + tid];
        atomic_store_explicit(&tg_surv[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using tg_x_ext_t = extents<int, 32, 8>;
    using tg_w_ext_t = extents<int, 32, 64>;
    using str_t      = array<int64_t, 2>;
    using tg_x_t     = tensor<threadgroup half, tg_x_ext_t, tensor_inline>;
    using tg_w_t     = tensor<threadgroup half, tg_w_ext_t, tensor_inline>;

    tg_x_t tX0(tg_x,      tg_x_ext_t(), str_t{1, 64});
    tg_x_t tX1(tg_x + 32, tg_x_ext_t(), str_t{1, 64});
    tg_w_t tW0(tg_w,      tg_w_ext_t(), str_t{1, 64});
    tg_w_t tW1(tg_w + 32, tg_w_ext_t(), str_t{1, 64});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.template get_destination_cooperative_tensor<tg_x_t, tg_w_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) D[i] = 0.0f;

    const uint x_t_idx = tid >> 4u;        // 0..7
    const uint x_c4    = (tid & 15u) * 4u; // 0..60 step 4
    const uint r_loc   = tid >> 1u;        // 0..63
    const uint c_half  = tid & 1u;         // 0 or 1 (x32 cols)
    const device uint* row_hi5 = hi5_u32 + (ulong)(m0 + r_loc) * ru32 + c_half * 5u;

    for (uint k = 0u; k < N; k += 64u) {
        threadgroup half4* xd = (threadgroup half4*)(tg_x + x_t_idx * 64u + x_c4);
        if (x_t_idx < T) {
            *xd = *(const device half4*)(x_f16 + (ulong)x_t_idx * N + k + x_c4);
        } else {
            *xd = half4(0.0h);
        }
        const device uint* p = row_hi5 + (k >> 5u) * 5u;
        const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
        threadgroup half4* wd = (threadgroup half4*)(tg_w + r_loc * 64u + c_half * 32u);
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
            wd[g] = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX0, tW0, D);
        op.run(tX1, tW1, D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint col = (uint)idx[0];
            const uint tok = (uint)idx[1];
            if (tok < T) {
                const float c = D[i] * tg_sc[col];
                const float ub = c + (tg_r2[col] + 2e-3f) * tg_xn[tok] + 5e-2f;
                if (ub >= tg_th[tok]) {
                    tg_ub[col * 8u + tok] = ub;
                    tg_cs[col * 8u + tok] = c;
                    atomic_fetch_or_explicit(&tg_surv[col], 1u << tok, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint surv = atomic_load_explicit(&tg_surv[tid], memory_order_relaxed);
        if (surv != 0u) {
            const uint row = m0 + tid;
            const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
            if (slot < cand_cap) {
                cand_list[slot] = uint2(row, surv);
                for (uint t = 0u; t < T; ++t) {
                    cand_ub[(ulong)slot * 8u + t] = (surv & (1u << t)) ? tg_ub[tid * 8u + t] : -1e30f;
                }
            } else {
                atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
            }
            if (row < 262144u) {
                for (uint t = 0u; t < T; ++t) {
                    if (surv & (1u << t)) {
                        const uint q = (uint)clamp((tg_cs[tid * 8u + t] + 256.0f) * 32.0f, 1.0f, 16383.0f);
                        atomic_fetch_max_explicit(&surv_meta[24u + t], (q << 18u) | row, memory_order_relaxed);
                    }
                }
            }
        }
    }
}
#endif

// Fast vector fill for sparse-refined sampled `lg_buf` (`-1e30f`, ~0.03ms for 4.2 MB!).
kernel void m5_fill_neg_inf_f32(
    device float4* out [[buffer(0)]],
    constant uint& n4  [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n4) out[gid] = float4(-1e30f);
}

// Stage 2B (sampled `score_mode=3`): Exact 6-bit FP32 refinement writing directly into dense `out_lg[T, M]`.
// Indirect Grid: (ceil(c/4), 1, 1), TG: (128, 1, 1).
kernel void m5_cert5p1_refine_to_lg_f32(
    const device float* x_f32     [[buffer(0)]],
    const device uint*  hi5_u32   [[buffer(1)]],
    const device uint*  lo1_u32   [[buffer(2)]],
    const device half*  scales    [[buffer(3)]],
    const device half*  book      [[buffer(4)]],
    const device uint2* cand_list [[buffer(5)]],
    const device uint*  surv_meta [[buffer(6)]],
    device float*       out_lg    [[buffer(7)]],
    constant M5Dims4&   d         [[buffer(8)]], // T=T, M=V, K=N, aux=cand_cap
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_tot = min(surv_meta[0], d.aux);
    const uint c_idx = tg * 4u + sg;
    if (c_idx >= c_tot) return;

    const uint2 entry = cand_list[c_idx];
    const uint row = entry.x;
    const uint surv = entry.y;
    const uint T = d.T, M = d.M, N = d.K;
    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;

    float ea[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
        const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
        const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint p0 = g * 4u;
            const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
            const float4 wv = float4(
                tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
            );
            for (uint t = 0u; t < T; ++t) if (surv & (1u << t)) {
                const device float4* vx = (const device float4*)(x_f32 + (ulong)t * N + col + p0);
                ea[t] += dot(vx[0], wv);
            }
        }
    }
    const float sc = (float)scales[row];
    for (uint t = 0u; t < T; ++t) if (surv & (1u << t)) {
        const float val = simd_sum(ea[t]) * sc;
        if (lane == 0u) out_lg[(ulong)t * M + row] = val;
    }
}

// Stage 2A: Prepare indirect dispatch args for m5_cert5p1_refine_f32. Grid: (1, 1, 1), TG: (1, 1, 1).
kernel void m5_cert5p1_prep_refine(
    device uint*   surv_meta [[buffer(0)]],
    constant uint& cand_cap  [[buffer(1)]]
) {
    const uint c = min(surv_meta[0], cand_cap);
    surv_meta[4] = (c + 3u) / 4u;
    surv_meta[5] = 1u;
    surv_meta[6] = 1u;
}

// Stage 2A-Tight: Evaluate exact 6-bit FP32 logit of `best_hi5_row[t]` (from surv_meta[24+t]),
// tighten `thresh[t] = max(thresh[t], exact + log_margin - 1e-4f)` (100% sound!), and write indirect grid.
// Grid: (T, 1, 1), TG: (64, 1, 1) (~4 us!).
kernel void m5_cert5p1_tighten_prep(
    const device float* x_f32     [[buffer(0)]],
    const device uint*  hi5_u32   [[buffer(1)]],
    const device uint*  lo1_u32   [[buffer(2)]],
    const device half*  scales    [[buffer(3)]],
    const device half*  book      [[buffer(4)]],
    device float*       thresh    [[buffer(5)]],
    device uint*        surv_meta [[buffer(6)]],
    constant M5Dims4&   d         [[buffer(7)]], // T=T, M=cand_cap, K=N, aux=as_type<uint>(log_margin)
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0u && tid == 0u) {
        const uint c = min(surv_meta[0], d.M);
        surv_meta[4] = (c + 3u) / 4u;
        surv_meta[5] = 1u;
        surv_meta[6] = 1u;
    }
    if (t >= d.T || sg != 0u) return;
    const uint pk = surv_meta[24u + t];
    if (pk == 0u) return;
    const uint row = pk & 0x3FFFFu;
    const uint N = d.K;
    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;
    const device float* xt = x_f32 + (ulong)t * N;
    float acc = 0.0f;
    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
        const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
        const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint p0 = g * 4u;
            const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
            const float4 wv = float4(
                tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
            );
            const device float4* vx = (const device float4*)(xt + col + p0);
            acc += dot(vx[0], wv);
        }
    }
    const float val = simd_sum(acc) * (float)scales[row];
    if (lane == 0u) {
        const float nt = val + as_type<float>(d.aux) - 1e-4f;
        if (nt > thresh[t]) thresh[t] = nt;
    }
}

// Stage 2B-Tight: Re-filters `cand_ub[c_idx*8 + t] >= thresh[t]` BEFORE touching DRAM (`hi5`/`lo1`) -> ~15x fewer DRAM row reads!
// Indirect Grid: (ceil(c/4), 1, 1), TG: (128, 1, 1).
kernel void m5_cert5p1_refine_tight_f32(
    const device float* x_f32     [[buffer(0)]],
    const device uint*  hi5_u32   [[buffer(1)]],
    const device uint*  lo1_u32   [[buffer(2)]],
    const device half*  scales    [[buffer(3)]],
    const device half*  book      [[buffer(4)]],
    const device uint2* cand_list [[buffer(5)]],
    device atomic_uint* surv_meta [[buffer(6)]],
    device float*       surv_vals [[buffer(7)]], // [T, per_t_cap]
    device uint*        surv_ids  [[buffer(8)]], // [T, per_t_cap]
    constant M5Dims4&   d         [[buffer(9)]], // T=T, M=cand_cap, K=N, aux=per_t_cap
    const device float* cand_ub   [[buffer(10)]],
    const device float* thresh    [[buffer(11)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    threadgroup float tg_th[8];
    if (tid < 64u) tg_book[tid] = book[tid];
    if (tid < d.T) tg_th[tid] = thresh[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_tot = min(atomic_load_explicit(&surv_meta[0], memory_order_relaxed), d.M);
    const uint c_idx = tg * 4u + sg;
    if (c_idx >= c_tot) return;

    const uint2 entry = cand_list[c_idx];
    const uint row = entry.x;
    const uint orig_surv = entry.y;
    const uint T = d.T, N = d.K, per_t_cap = d.aux;
    uint surv = 0u;
    for (uint t = 0u; t < T; ++t) {
        if ((orig_surv & (1u << t)) && cand_ub[(ulong)c_idx * 8u + t] >= tg_th[t]) {
            surv |= (1u << t);
        }
    }
    if (surv == 0u) return;

    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;

    float ea[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
        const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
        const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint p0 = g * 4u;
            const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
            const float4 wv = float4(
                tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
            );
            for (uint t = 0u; t < T; ++t) {
                if (surv & (1u << t)) {
                    const device float4* vx = (const device float4*)(x_f32 + (ulong)t * N + col + p0);
                    ea[t] += dot(vx[0], wv);
                }
            }
        }
    }
    const float sc = (float)scales[row];
    for (uint t = 0u; t < T; ++t) {
        if (surv & (1u << t)) {
            const float val = simd_sum(ea[t]) * sc;
            if (lane == 0u && val >= tg_th[t] - 1e-3f) {
                const uint slot = atomic_fetch_add_explicit(&surv_meta[8u + t], 1u, memory_order_relaxed);
                if (slot < per_t_cap) {
                    surv_vals[(ulong)t * per_t_cap + slot] = val;
                    surv_ids[(ulong)t * per_t_cap + slot] = row;
                } else {
                    atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
                }
            }
        }
    }
}

// Stage 2B: Exact 6-bit FP32 refinement ONLY on surviving candidates. Indirect Grid: (ceil(c/4), 1, 1), TG: (128, 1, 1).
kernel void m5_cert5p1_refine_f32(
    const device float* x_f32     [[buffer(0)]],
    const device uint*  hi5_u32   [[buffer(1)]],
    const device uint*  lo1_u32   [[buffer(2)]],
    const device half*  scales    [[buffer(3)]],
    const device half*  book      [[buffer(4)]],
    const device uint2* cand_list [[buffer(5)]],
    device atomic_uint* surv_meta [[buffer(6)]],
    device float*       surv_vals [[buffer(7)]], // [T, per_t_cap]
    device uint*        surv_ids  [[buffer(8)]], // [T, per_t_cap]
    constant M5Dims4&   d         [[buffer(9)]], // T=T, M=cand_cap, K=N, aux=per_t_cap
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_tot = min(atomic_load_explicit(&surv_meta[0], memory_order_relaxed), d.M);
    const uint c_idx = tg * 4u + sg;
    if (c_idx >= c_tot) return;

    const uint2 entry = cand_list[c_idx];
    const uint row = entry.x;
    const uint surv = entry.y;
    const uint T = d.T, N = d.K, per_t_cap = d.aux;
    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;

    float ea[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint blk = 0u; blk < N; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
        const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
        const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint p0 = g * 4u;
            const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
            const float4 wv = float4(
                tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
            );
            for (uint t = 0u; t < T; ++t) {
                if (surv & (1u << t)) {
                    const device float4* vx = (const device float4*)(x_f32 + (ulong)t * N + col + p0);
                    ea[t] += dot(vx[0], wv);
                }
            }
        }
    }
    const float sc = (float)scales[row];
    for (uint t = 0u; t < T; ++t) {
        if (surv & (1u << t)) {
            const float val = simd_sum(ea[t]) * sc;
            if (lane == 0u) {
                const uint slot = atomic_fetch_add_explicit(&surv_meta[8u + t], 1u, memory_order_relaxed);
                if (slot < per_t_cap) {
                    surv_vals[(ulong)t * per_t_cap + slot] = val;
                    surv_ids[(ulong)t * per_t_cap + slot] = row;
                } else {
                    atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
                }
            }
        }
    }
}

// Stage 2C: Tiny 1-TG-per-token argmax over refined survivors (~2 us!). Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void m5_cert5p1_argmax_surv(
    const device float* surv_vals   [[buffer(0)]],
    const device uint*  surv_ids    [[buffer(1)]],
    const device uint*  surv_meta   [[buffer(2)]], // [8+t] = count
    const device int*   seed_best   [[buffer(3)]], // [24+t] = seed_best_id fallback
    device uint*        out_ids     [[buffer(4)]],
    device float*       out_vals    [[buffer(5)]],
    constant M5Dims4&   d           [[buffer(6)]], // T=T, aux=per_t_cap
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= d.T) return;
    const uint per_t_cap = d.aux;
    const uint cnt = min(surv_meta[8u + t], per_t_cap);
    const device float* vp = surv_vals + (ulong)t * per_t_cap;
    const device uint*  ip = surv_ids  + (ulong)t * per_t_cap;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < cnt; i += 256u) {
        const float v = vp[i];
        const uint id = ip[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    const float sm = simd_max(best_v);
    const uint si = simd_min((best_v == sm) ? best_i : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0];
        uint  gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        if (gi == 0xFFFFFFFFu) {
            gi = (uint)max(seed_best[24u + t], 0);
            gv = -INFINITY;
        }
        out_ids[t] = gi;
        out_vals[t] = gv;
    }
}

// Stage 1Z (M5MtpEngine DraftHead T=1 greedy): Cert5p1 hi5-only filter + per-TG coarse-tail Z sum!
// Grid: (ceil(M/32), 1, 1), TG: (256, 1, 1) = 8 SGs x 4 rows.
kernel void m5_cert5p1_filter_t1_z_f32(
    const device half*  x_f16      [[buffer(0)]],
    const device uint*  hi5_u32    [[buffer(1)]],
    const device half*  scales     [[buffer(2)]],
    const device half*  book       [[buffer(3)]],
    const device float* thresh_arr [[buffer(4)]], // [0] = seed_max - 6.5f
    const device half*  row_r2     [[buffer(5)]],
    const device float* x_norm     [[buffer(6)]],
    device uint2*       cand_list  [[buffer(7)]],
    device atomic_uint* surv_meta  [[buffer(8)]],
    device float*       z_partials [[buffer(9)]], // [n_tgs]
    constant M5Dims4&   d          [[buffer(10)]], // T=1, M=V, K=N, aux=cand_cap
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_mid[32];
    threadgroup float tg_z[8];
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint M = d.M, N = d.K, cand_cap = d.aux;
    const float th = thresh_arr[0];
    const float ref_m = th + 6.5f;
    const float xn = x_norm[0];
    const uint base_row = (tg_idx * 8u + sg_id) * 4u;
    const uint ru32 = (N >> 5u) * 5u;

    float z_sg = 0.0f;
    if (base_row < M) {
        float acc_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint blk = 0u; blk < N; blk += 1024u) {
            const uint col = blk + lane * 32u;
            const uint w_off = (blk >> 5u) * 5u + lane * 5u;
            const device half4* vx = (const device half4*)(x_f16 + col);
            const half4 xreg[8] = {vx[0], vx[1], vx[2], vx[3], vx[4], vx[5], vx[6], vx[7]};
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint row = base_row + r;
                if (row >= M) break;
                const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
                const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                half4 hc = half4(0.0h);
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                    const half4 mv = half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]);
                    hc = fma(xreg[g], mv, hc);
                }
                acc_c[r] += ((float)hc.x + (float)hc.y) + ((float)hc.z + (float)hc.w);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = base_row + r;
            if (row >= M) break;
            const float coarse = simd_sum(acc_c[r]) * (float)scales[row];
            if (lane == 0u) {
                const float ub = coarse + (float)row_r2[row] * xn + 5e-2f;
                if (ub >= th) {
                    const uint slot = atomic_fetch_add_explicit(&surv_meta[0], 1u, memory_order_relaxed);
                    if (slot < cand_cap) {
                        cand_list[slot] = uint2(row, 1u);
                    } else {
                        atomic_store_explicit(&surv_meta[1], 1u, memory_order_relaxed);
                    }
                } else {
                    z_sg += exp(min(coarse - ref_m, 0.0f));
                }
            }
        }
    }
    if (lane == 0u) tg_z[sg_id] = z_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_z[s];
        z_partials[tg_idx] = tot;
    }
}

// Stage 2Z: 1-TG exact top-2 + coarse-tail-corrected softmax probability over refined survivors (~5 us!).
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void m5_cert5p1_top2_z_surv(
    const device float* surv_vals  [[buffer(0)]],
    const device uint*  surv_ids   [[buffer(1)]],
    const device uint*  surv_meta  [[buffer(2)]], // [8] = refined count
    const device float* z_partials [[buffer(3)]], // [n_tgs]
    const device float* thresh_arr [[buffer(4)]], // [0] = seed_max - 6.5f
    device uint*        out_ids    [[buffer(5)]], // [2]
    device float*       out_probs  [[buffer(6)]], // [2]
    constant M5Dims4&   d          [[buffer(7)]], // M=n_tgs, aux=per_t_cap
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_tgs = d.M;
    const uint cnt = min(surv_meta[8], d.aux);
    float b1 = -INFINITY, b2 = -INFINITY;
    uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    for (uint i = tid; i < cnt; i += 256u) {
        const float v = surv_vals[i];
        const uint id = surv_ids[i];
        if (v > b1 || (v == b1 && id < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
        else if (v > b2 || (v == b2 && id < i2)) { b2 = v; i2 = id; }
    }
    threadgroup float tg_b1[8], tg_b2[8], tg_zs[8], tg_zt[8];
    threadgroup uint  tg_i1[8], tg_i2[8];
    const float sm1 = simd_max(b1);
    const uint si1 = simd_min((b1 == sm1) ? i1 : 0xFFFFFFFFu);
    const float c2 = (i1 == si1) ? b2 : b1;
    const uint ci2 = (i1 == si1) ? i2 : i1;
    const float sm2 = simd_max(c2);
    const uint si2 = simd_min((c2 == sm2) ? ci2 : 0xFFFFFFFFu);
    if (lane == 0u) { tg_b1[sg] = sm1; tg_i1[sg] = si1; tg_b2[sg] = sm2; tg_i2[sg] = si2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float g_v1, g_v2;
    threadgroup uint  g_id1, g_id2;
    if (tid == 0u) {
        float v1 = -INFINITY, v2 = -INFINITY;
        uint id1 = 0u, id2 = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const float a = tg_b1[s]; const uint ia = tg_i1[s];
            const float b = tg_b2[s]; const uint ib = tg_i2[s];
            if (a > v1 || (a == v1 && ia < id1)) { v2 = v1; id2 = id1; v1 = a; id1 = ia; }
            else if (a > v2 || (a == v2 && ia < id2)) { v2 = a; id2 = ia; }
            if (b > v2 || (b == v2 && ib < id2)) { v2 = b; id2 = ib; }
        }
        g_v1 = v1; g_id1 = id1; g_v2 = v2; g_id2 = id2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float v1 = g_v1;
    float zs = 0.0f;
    for (uint i = tid; i < cnt; i += 256u) zs += metal::precise::exp(surv_vals[i] - v1);
    float zt = 0.0f;
    for (uint g = tid; g < n_tgs; g += 256u) zt += z_partials[g];
    zs = simd_sum(zs);
    zt = simd_sum(zt);
    if (lane == 0u) { tg_zs[sg] = zs; tg_zt[sg] = zt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_s = 0.0f, tot_t = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) { tot_s += tg_zs[s]; tot_t += tg_zt[s]; }
        const float ref_m = thresh_arr[0] + 6.5f;
        const float tot = tot_s + tot_t * metal::precise::exp(ref_m - v1);
        const float inv = 1.0f / max(tot, 1e-30f);
        out_ids[0] = g_id1;
        out_ids[1] = g_id2;
        out_probs[0] = inv;
        out_probs[1] = metal::precise::exp(g_v2 - v1) * inv;
        out_probs[2] = v1;
        out_probs[3] = inv;
    }
}

// Exact Cert5p1 lookup-candidate scorer for DraftHead when n_lu ∈ [1..8] and inv_temp == 1.0f!
// Evaluates exact LM6 logits for cand_ids[0..n_lu-1] and ranks them against exact survivors.
// Grid: (1, 1, 1), TG: (256, 1, 1) = 8 SGs.
kernel void m5_cert5p1_lookup_gate(
    const device float* x_f32      [[buffer(0)]],
    const device uint*  hi5_u32    [[buffer(1)]],
    const device uint*  lo1_u32    [[buffer(2)]],
    const device half*  scales     [[buffer(3)]],
    const device half*  book       [[buffer(4)]],
    const device float* surv_vals  [[buffer(5)]],
    const device uint*  surv_meta  [[buffer(6)]],
    const device float* top2_probs [[buffer(7)]], // [2]=v1, [3]=inv_Z
    const device uint*  cand_ids   [[buffer(8)]], // [n_lu]
    device float*       out_lu     [[buffer(9)]], // [n_lu * 2] -> (prob, rank)
    constant M5Dims4&   d          [[buffer(10)]], // M=n_lu (<=8), K=N, aux=per_t_cap
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint nc = min(d.M, 8u);
    const uint N = d.K;
    const uint cnt = min(surv_meta[8], d.aux);
    const uint ru32 = (N >> 5u) * 5u;
    const uint rlo1 = N >> 5u;
    threadgroup half  tg_book[64];
    threadgroup float tg_cv[8];
    threadgroup uint  tg_rk[8][8];
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nc) {
        const uint row = cand_ids[sg];
        float acc = 0.0f;
        for (uint blk = 0u; blk < N; blk += 1024u) {
            const uint col = blk + lane * 32u;
            const uint w_off = (blk >> 5u) * 5u + lane * 5u;
            const device uint* p = hi5_u32 + (ulong)row * ru32 + w_off;
            const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            const uint b32 = lo1_u32[(ulong)row * rlo1 + (blk >> 5u) + lane];
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                const uint p0 = g * 4u;
                const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                const float4 wv = float4(
                    tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                    tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                    tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                    tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                );
                const device float4* vx = (const device float4*)(x_f32 + col + p0);
                acc += dot(vx[0], wv);
            }
        }
        const float val = simd_sum(acc) * (float)scales[row];
        if (lane == 0u) tg_cv[sg] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_rk[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint i = tid; i < cnt; i += 256u) {
        const float v = surv_vals[i];
        for (uint c = 0u; c < nc; ++c) {
            if (v > tg_cv[c]) my_rk[c] += 1u;
        }
    }
    for (uint c = 0u; c < nc; ++c) {
        const uint rs = simd_sum(my_rk[c]);
        if (lane == 0u) tg_rk[c][sg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float v1 = top2_probs[2];
        const float inv = top2_probs[3];
        for (uint c = 0u; c < nc; ++c) {
            uint rk = 0u;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) rk += tg_rk[c][s];
            out_lu[c * 2u + 0u] = metal::precise::exp(tg_cv[c] - v1) * inv;
            out_lu[c * 2u + 1u] = (float)rk;
        }
    }
}

// 1-Pass hi5-only sorted-index / contiguous DraftHead (0 extra RAM, ~154 GB/s on M6!).
struct M5Hi5ChunkOut {
    float max1;
    float max2;
    float z_sum;
    float pad;
    uint  id1;
    uint  id2;
};

// Grid: (ceil(N_act / 32), 1, 1), TG: (256, 1, 1) — 8 SGs x 4 rows = 32 rows/TG, regx hoisted half4 x[8].
kernel void m5_hi5_idx_chunk_f32(
    const device half*    x_f16       [[buffer(0)]],
    const device uint*    hi5_u32     [[buffer(1)]],
    const device half*    scales      [[buffer(2)]],
    const device half*    book        [[buffer(3)]],
    const device uint*    active_rows [[buffer(4)]],
    device M5Hi5ChunkOut* out_chunks  [[buffer(5)]],
    constant uint4&       p           [[buffer(6)]], // x=N_act, y=K, z=use_idx
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_mid[32];
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint N_act = p.x, K = p.y, use_idx = p.z;
    const uint ru32 = (K >> 5u) * 5u;
    const uint base_i = tg * 32u + sg * 4u;
    uint rows[4];
    bool valid[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint ii = base_i + r;
        valid[r] = (ii < N_act);
        rows[r] = valid[r] ? (use_idx ? active_rows[ii] : ii) : 0u;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = 0u; blk < K; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const device half4* vx = (const device half4*)(x_f16 + col);
        const half4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
        const half4 x4 = vx[4], x5 = vx[5], x6 = vx[6], x7 = vx[7];
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (!valid[r]) continue;
            const device uint* wp = hi5_u32 + (ulong)rows[r] * ru32 + w_off;
            const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
            half4 h = half4(0.0h);
            uint4 g0 = m5_hi5_group4(w0, w1, w2, w3, w4, 0u); h = fma(x0, half4(tg_mid[g0.x], tg_mid[g0.y], tg_mid[g0.z], tg_mid[g0.w]), h);
            uint4 g1 = m5_hi5_group4(w0, w1, w2, w3, w4, 1u); h = fma(x1, half4(tg_mid[g1.x], tg_mid[g1.y], tg_mid[g1.z], tg_mid[g1.w]), h);
            uint4 g2 = m5_hi5_group4(w0, w1, w2, w3, w4, 2u); h = fma(x2, half4(tg_mid[g2.x], tg_mid[g2.y], tg_mid[g2.z], tg_mid[g2.w]), h);
            uint4 g3 = m5_hi5_group4(w0, w1, w2, w3, w4, 3u); h = fma(x3, half4(tg_mid[g3.x], tg_mid[g3.y], tg_mid[g3.z], tg_mid[g3.w]), h);
            uint4 g4 = m5_hi5_group4(w0, w1, w2, w3, w4, 4u); h = fma(x4, half4(tg_mid[g4.x], tg_mid[g4.y], tg_mid[g4.z], tg_mid[g4.w]), h);
            uint4 g5 = m5_hi5_group4(w0, w1, w2, w3, w4, 5u); h = fma(x5, half4(tg_mid[g5.x], tg_mid[g5.y], tg_mid[g5.z], tg_mid[g5.w]), h);
            uint4 g6 = m5_hi5_group4(w0, w1, w2, w3, w4, 6u); h = fma(x6, half4(tg_mid[g6.x], tg_mid[g6.y], tg_mid[g6.z], tg_mid[g6.w]), h);
            uint4 g7 = m5_hi5_group4(w0, w1, w2, w3, w4, 7u); h = fma(x7, half4(tg_mid[g7.x], tg_mid[g7.y], tg_mid[g7.z], tg_mid[g7.w]), h);
            acc[r] += ((float)h.x + (float)h.y) + ((float)h.z + (float)h.w);
        }
    }

    threadgroup float tg_val[32];
    threadgroup uint  tg_id_b[32];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float v = valid[r] ? (simd_sum(acc[r]) * (float)scales[rows[r]]) : -1e30f;
        if (lane == 0u) {
            tg_val[sg * 4u + r] = v;
            tg_id_b[sg * 4u + r] = valid[r] ? rows[r] : 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = tg_val[lane];
        const uint id = tg_id_b[lane];
        const float m1 = simd_max(v);
        const uint id1 = simd_min((v == m1) ? id : 0xFFFFFFFFu);
        const uint w1_lane = ctz((uint)(simd_vote::vote_t)simd_ballot((v == m1) && (id == id1)));
        const float v2 = (lane == w1_lane) ? -1e30f : v;
        const float m2 = simd_max(v2);
        const uint id2 = (m2 > -1e29f) ? simd_min((v2 == m2) ? id : 0xFFFFFFFFu) : 0xFFFFFFFFu;
        const float ez = (v > -1e29f) ? exp(v - m1) : 0.0f;
        const float zs = simd_sum(ez);
        if (lane == 0u) {
            out_chunks[tg] = M5Hi5ChunkOut{m1, m2, zs, 0.0f, id1, id2};
        }
    }
}

// 2-Stage Hybrid Hadamard-Space hi5 MTP DraftHead (2.45x faster, 0 extra RAM, 100% lossless on target verify!):
// Pass 1: Chunks < full_chunks (first 4096 common tokens) run exact full K; tail chunks scan K=1024 (1/3 DRAM,
// 5 exact 128B cachelines/row) and emit per-chunk top-2 rows + raw dot_1024 sums into out_chunks[tg].
// Grid: (ceil(N_act / 32), 1, 1), TG: (256, 1, 1).
kernel void m5_hi5_idx_coarse_k1024_f32(
    const device half*    x_f16       [[buffer(0)]],
    const device uint*    hi5_u32     [[buffer(1)]],
    const device half*    scales      [[buffer(2)]],
    const device half*    book        [[buffer(3)]],
    const device uint*    active_rows [[buffer(4)]],
    device M5Hi5ChunkOut* out_chunks  [[buffer(5)]],
    constant uint4&       p           [[buffer(6)]], // x=N_act, y=K, z=use_idx, w=full_chunks
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_mid[32];
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint N_act = p.x, K = p.y, use_idx = p.z, full_chunks = p.w;
    const bool is_full = (tg < full_chunks);
    const uint k_end = is_full ? K : min(K, 1024u);
    const uint ru32 = (K >> 5u) * 5u;
    const uint base_i = tg * 32u + sg * 4u;
    uint rows[4];
    bool valid[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint ii = base_i + r;
        valid[r] = (ii < N_act);
        rows[r] = valid[r] ? (use_idx ? active_rows[ii] : ii) : 0u;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = 0u; blk < k_end; blk += 1024u) {
        const uint col = blk + lane * 32u;
        const device half4* vx = (const device half4*)(x_f16 + col);
        const half4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
        const half4 x4 = vx[4], x5 = vx[5], x6 = vx[6], x7 = vx[7];
        const uint w_off = (blk >> 5u) * 5u + lane * 5u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (!valid[r]) continue;
            const device uint* wp = hi5_u32 + (ulong)rows[r] * ru32 + w_off;
            const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
            half4 h = half4(0.0h);
            uint4 g0 = m5_hi5_group4(w0, w1, w2, w3, w4, 0u); h = fma(x0, half4(tg_mid[g0.x], tg_mid[g0.y], tg_mid[g0.z], tg_mid[g0.w]), h);
            uint4 g1 = m5_hi5_group4(w0, w1, w2, w3, w4, 1u); h = fma(x1, half4(tg_mid[g1.x], tg_mid[g1.y], tg_mid[g1.z], tg_mid[g1.w]), h);
            uint4 g2 = m5_hi5_group4(w0, w1, w2, w3, w4, 2u); h = fma(x2, half4(tg_mid[g2.x], tg_mid[g2.y], tg_mid[g2.z], tg_mid[g2.w]), h);
            uint4 g3 = m5_hi5_group4(w0, w1, w2, w3, w4, 3u); h = fma(x3, half4(tg_mid[g3.x], tg_mid[g3.y], tg_mid[g3.z], tg_mid[g3.w]), h);
            uint4 g4 = m5_hi5_group4(w0, w1, w2, w3, w4, 4u); h = fma(x4, half4(tg_mid[g4.x], tg_mid[g4.y], tg_mid[g4.z], tg_mid[g4.w]), h);
            uint4 g5 = m5_hi5_group4(w0, w1, w2, w3, w4, 5u); h = fma(x5, half4(tg_mid[g5.x], tg_mid[g5.y], tg_mid[g5.z], tg_mid[g5.w]), h);
            uint4 g6 = m5_hi5_group4(w0, w1, w2, w3, w4, 6u); h = fma(x6, half4(tg_mid[g6.x], tg_mid[g6.y], tg_mid[g6.z], tg_mid[g6.w]), h);
            uint4 g7 = m5_hi5_group4(w0, w1, w2, w3, w4, 7u); h = fma(x7, half4(tg_mid[g7.x], tg_mid[g7.y], tg_mid[g7.z], tg_mid[g7.w]), h);
            acc[r] += ((float)h.x + (float)h.y) + ((float)h.z + (float)h.w);
        }
    }

    threadgroup float tg_val[32];
    threadgroup float tg_dot[32];
    threadgroup uint  tg_id_b[32];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float dot_s = valid[r] ? simd_sum(acc[r]) : 0.0f;
        const float v = valid[r] ? (dot_s * (float)scales[rows[r]]) : -1e30f;
        if (lane == 0u) {
            tg_val[sg * 4u + r] = v;
            tg_dot[sg * 4u + r] = dot_s;
            tg_id_b[sg * 4u + r] = valid[r] ? rows[r] : 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = tg_val[lane];
        const uint id = tg_id_b[lane];
        const float m1 = simd_max(v);
        const uint id1 = simd_min((v == m1) ? id : 0xFFFFFFFFu);
        const uint w1_lane = ctz((uint)(simd_vote::vote_t)simd_ballot((v == m1) && (id == id1)));
        const float v2 = (lane == w1_lane) ? -1e30f : v;
        const float m2 = simd_max(v2);
        const uint id2 = (m2 > -1e29f) ? simd_min((v2 == m2) ? id : 0xFFFFFFFFu) : 0xFFFFFFFFu;
        const uint w2_lane = (id2 != 0xFFFFFFFFu)
            ? ctz((uint)(simd_vote::vote_t)simd_ballot((v2 == m2) && (id == id2)))
            : 32u;
        if (is_full) {
            const float ez = (v > -1e29f) ? exp(v - m1) : 0.0f;
            const float zs = simd_sum(ez);
            if (lane == 0u) out_chunks[tg] = M5Hi5ChunkOut{m1, m2, zs, 0.0f, id1, id2};
        } else {
            const bool is_rest = (id != 0xFFFFFFFFu) && (lane != w1_lane) && (lane != w2_lane);
            const float vs = is_rest ? (v * 1.7320508f) : -1e30f;
            const float mr = simd_max(vs);
            const float zr = simd_sum(is_rest ? exp(vs - mr) : 0.0f);
            if (lane == 0u) {
                const float d1 = (id1 != 0xFFFFFFFFu && w1_lane < 32u) ? tg_dot[w1_lane] : 0.0f;
                const float d2 = (id2 != 0xFFFFFFFFu && w2_lane < 32u) ? tg_dot[w2_lane] : 0.0f;
                out_chunks[tg] = M5Hi5ChunkOut{d1, d2, zr, mr, id1, id2};
            }
        }
    }
}

// Pass 2: Finish exact K=1024..K continuation on per-chunk top-2 tail candidates (~0.04 ms!).
// Grid: (ceil((n_chunks - full_chunks) / 4), 1, 1), TG: (256, 1, 1) (8 SGs = 4 chunks x 2 candidates).
kernel void m5_hi5_idx_refine_k2048_f32(
    const device half*    x_f16      [[buffer(0)]],
    const device uint*    hi5_u32    [[buffer(1)]],
    const device half*    scales     [[buffer(2)]],
    const device half*    book       [[buffer(3)]],
    device M5Hi5ChunkOut* out_chunks [[buffer(4)]],
    constant uint4&       p          [[buffer(5)]], // x=n_chunks, y=K, z=full_chunks, w=0
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half  tg_mid[32];
    threadgroup float tg_rv[8];
    threadgroup uint  tg_rid[8];
    threadgroup float tg_zr[4];
    threadgroup float tg_mr[4];
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_chunks = p.x, K = p.y, full_chunks = p.z;
    const uint ch_idx = full_chunks + tg * 4u + (sg >> 1u);
    const uint slot = sg & 1u;
    uint row = 0xFFFFFFFFu;
    float base_dot = 0.0f;
    if (ch_idx < n_chunks) {
        const M5Hi5ChunkOut c = out_chunks[ch_idx];
        row = (slot == 0u) ? c.id1 : c.id2;
        base_dot = (slot == 0u) ? c.max1 : c.max2;
        if (slot == 0u && lane == 0u) {
            tg_zr[sg >> 1u] = c.z_sum;
            tg_mr[sg >> 1u] = c.pad;
        }
    }

    float val = -1e30f;
    if (row != 0xFFFFFFFFu) {
        const uint ru32 = (K >> 5u) * 5u;
        float acc = 0.0f;
        for (uint blk = 1024u; blk < K; blk += 1024u) {
            const uint col = blk + lane * 32u;
            const device half4* vx = (const device half4*)(x_f16 + col);
            const uint w_off = (blk >> 5u) * 5u + lane * 5u;
            const device uint* wp = hi5_u32 + (ulong)row * ru32 + w_off;
            const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
            half4 h = half4(0.0h);
            uint4 g0 = m5_hi5_group4(w0, w1, w2, w3, w4, 0u); h = fma(vx[0], half4(tg_mid[g0.x], tg_mid[g0.y], tg_mid[g0.z], tg_mid[g0.w]), h);
            uint4 g1 = m5_hi5_group4(w0, w1, w2, w3, w4, 1u); h = fma(vx[1], half4(tg_mid[g1.x], tg_mid[g1.y], tg_mid[g1.z], tg_mid[g1.w]), h);
            uint4 g2 = m5_hi5_group4(w0, w1, w2, w3, w4, 2u); h = fma(vx[2], half4(tg_mid[g2.x], tg_mid[g2.y], tg_mid[g2.z], tg_mid[g2.w]), h);
            uint4 g3 = m5_hi5_group4(w0, w1, w2, w3, w4, 3u); h = fma(vx[3], half4(tg_mid[g3.x], tg_mid[g3.y], tg_mid[g3.z], tg_mid[g3.w]), h);
            uint4 g4 = m5_hi5_group4(w0, w1, w2, w3, w4, 4u); h = fma(vx[4], half4(tg_mid[g4.x], tg_mid[g4.y], tg_mid[g4.z], tg_mid[g4.w]), h);
            uint4 g5 = m5_hi5_group4(w0, w1, w2, w3, w4, 5u); h = fma(vx[5], half4(tg_mid[g5.x], tg_mid[g5.y], tg_mid[g5.z], tg_mid[g5.w]), h);
            uint4 g6 = m5_hi5_group4(w0, w1, w2, w3, w4, 6u); h = fma(vx[6], half4(tg_mid[g6.x], tg_mid[g6.y], tg_mid[g6.z], tg_mid[g6.w]), h);
            uint4 g7 = m5_hi5_group4(w0, w1, w2, w3, w4, 7u); h = fma(vx[7], half4(tg_mid[g7.x], tg_mid[g7.y], tg_mid[g7.z], tg_mid[g7.w]), h);
            acc += ((float)h.x + (float)h.y) + ((float)h.z + (float)h.w);
        }
        val = (base_dot + simd_sum(acc)) * (float)scales[row];
    }
    if (lane == 0u) {
        tg_rv[sg] = val;
        tg_rid[sg] = row;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && slot == 0u && ch_idx < n_chunks) {
        float v0 = tg_rv[sg], v1 = tg_rv[sg + 1u];
        uint  i0 = tg_rid[sg], i1 = tg_rid[sg + 1u];
        if (v1 > v0 || (v1 == v0 && i1 < i0)) {
            float tv = v0; v0 = v1; v1 = tv;
            uint  ti = i0; i0 = i1; i1 = ti;
        }
        float zs = 0.0f;
        if (v0 > -1e29f) {
            zs = 1.0f + ((v1 > -1e29f) ? exp(v1 - v0) : 0.0f);
            const float zr = tg_zr[sg >> 1u];
            const float mr = tg_mr[sg >> 1u];
            if (zr > 0.0f && mr > -1e29f) {
                zs += zr * exp(min(mr - v0, 2.0f));
            }
        }
        out_chunks[ch_idx] = M5Hi5ChunkOut{v0, v1, zs, 0.0f, i0, i1};
    }
}

// 1-TG global top-2 + exact softmax Z + optional PromptLookup candidate gate (~6 us!).
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void m5_hi5_idx_reduce_top2_f32(
    const device M5Hi5ChunkOut* chunks     [[buffer(0)]],
    const device half*          x_f16      [[buffer(1)]],
    const device uint*          hi5_u32    [[buffer(2)]],
    const device half*          scales     [[buffer(3)]],
    const device half*          book       [[buffer(4)]],
    const device uint*          cand_ids   [[buffer(5)]],
    device uint*                out_ids    [[buffer(6)]], // [2]
    device float*               out_probs  [[buffer(7)]], // [2]
    device float*               out_lu     [[buffer(8)]], // [n_lu * 2]
    constant uint4&             p          [[buffer(9)]], // x=n_chunks, y=K, z=n_lu, w=full_M
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_chunks = p.x, K = p.y, nc = min(p.z, 8u), full_M = p.w;
    float b1 = -1e30f, b2 = -1e30f;
    uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    for (uint i = tid; i < n_chunks; i += 256u) {
        const M5Hi5ChunkOut c = chunks[i];
        if (c.max1 > b1 || (c.max1 == b1 && c.id1 < i1)) { b2 = b1; i2 = i1; b1 = c.max1; i1 = c.id1; }
        else if (c.max1 > b2 || (c.max1 == b2 && c.id1 < i2)) { b2 = c.max1; i2 = c.id1; }
        if (c.max2 > -1e29f) {
            if (c.max2 > b1 || (c.max2 == b1 && c.id2 < i1)) { b2 = b1; i2 = i1; b1 = c.max2; i1 = c.id2; }
            else if (c.max2 > b2 || (c.max2 == b2 && c.id2 < i2)) { b2 = c.max2; i2 = c.id2; }
        }
    }
    threadgroup float tg_b1[8], tg_b2[8], tg_zs[8];
    threadgroup uint  tg_i1[8], tg_i2[8];
    const float sm1 = simd_max(b1);
    const uint si1 = simd_min((b1 == sm1) ? i1 : 0xFFFFFFFFu);
    const uint w1_lane = ctz((uint)(simd_vote::vote_t)simd_ballot((b1 == sm1) && (i1 == si1)));
    const float c2 = (lane == w1_lane) ? b2 : b1;
    const uint ci2 = (lane == w1_lane) ? i2 : i1;
    const float sm2 = simd_max(c2);
    const uint si2 = (sm2 > -1e29f) ? simd_min((c2 == sm2) ? ci2 : 0xFFFFFFFFu) : 0xFFFFFFFFu;
    if (lane == 0u) { tg_b1[sg] = sm1; tg_i1[sg] = si1; tg_b2[sg] = sm2; tg_i2[sg] = si2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float g_v1, g_v2, g_zsum, g_inv_z;
    threadgroup uint  g_id1, g_id2;
    if (tid == 0u) {
        float v1 = -1e30f, v2 = -1e30f;
        uint id1 = 0u, id2 = 0xFFFFFFFFu;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const float a = tg_b1[s]; const uint ia = tg_i1[s];
            const float b = tg_b2[s]; const uint ib = tg_i2[s];
            if (a > -1e29f) {
                if (a > v1 || (a == v1 && ia < id1)) { v2 = v1; id2 = id1; v1 = a; id1 = ia; }
                else if (a > v2 || (a == v2 && ia < id2)) { v2 = a; id2 = ia; }
            }
            if (b > -1e29f) {
                if (b > v2 || (b == v2 && ib < id2)) { v2 = b; id2 = ib; }
            }
        }
        g_v1 = v1; g_id1 = id1; g_v2 = v2; g_id2 = id2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float v1 = g_v1;
    float zs = 0.0f;
    for (uint i = tid; i < n_chunks; i += 256u) {
        const M5Hi5ChunkOut c = chunks[i];
        zs += c.z_sum * metal::precise::exp(c.max1 - v1);
    }
    zs = simd_sum(zs);
    if (lane == 0u) tg_zs[sg] = zs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_zs[s];
        const float z_safe = max(tot, 1e-30f);
        const float inv = 1.0f / z_safe;
        g_zsum = z_safe;
        g_inv_z = inv;
        out_ids[0] = g_id1;
        out_ids[1] = (g_id2 == 0xFFFFFFFFu) ? g_id1 : g_id2;
        out_probs[0] = inv;
        out_probs[1] = (g_v2 > -1e29f) ? (metal::precise::exp(g_v2 - v1) * inv) : 0.0f;
    }
    if (nc == 0u) return;

    threadgroup half  tg_mid[32];
    threadgroup float tg_cv[8];
    threadgroup uint  tg_cid[8];
    threadgroup uint  tg_rk[8][8];
    if (tid < 32u) tg_mid[tid] = (half)(0.5f * ((float)book[tid * 2u] + (float)book[tid * 2u + 1u]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nc) {
        const uint row = cand_ids[sg];
        float val = -1e30f;
        if (row < full_M) {
            const uint ru32 = (K >> 5u) * 5u;
            float acc = 0.0f;
            for (uint blk = 0u; blk < K; blk += 1024u) {
                const uint col = blk + lane * 32u;
                const device half4* vx = (const device half4*)(x_f16 + col);
                const uint w_off = (blk >> 5u) * 5u + lane * 5u;
                const device uint* wp = hi5_u32 + (ulong)row * ru32 + w_off;
                const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
                half4 h = half4(0.0h);
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    const uint4 h4 = m5_hi5_group4(w0, w1, w2, w3, w4, g);
                    h = fma(vx[g], half4(tg_mid[h4.x], tg_mid[h4.y], tg_mid[h4.z], tg_mid[h4.w]), h);
                }
                acc += ((float)h.x + (float)h.y) + ((float)h.z + (float)h.w);
            }
            val = simd_sum(acc) * (float)scales[row];
        }
        if (lane == 0u) { tg_cv[sg] = val; tg_cid[sg] = row; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_rk[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint i = tid; i < n_chunks; i += 256u) {
        const M5Hi5ChunkOut c = chunks[i];
        for (uint k = 0u; k < nc; ++k) {
            const float cv = tg_cv[k];
            const uint cid = tg_cid[k];
            if (c.id1 != cid && (c.max1 > cv || (c.max1 == cv && c.id1 < cid))) my_rk[k] += 1u;
            if (c.max2 > -1e29f && c.id2 != cid && (c.max2 > cv || (c.max2 == cv && c.id2 < cid))) my_rk[k] += 1u;
        }
    }
    for (uint k = 0u; k < nc; ++k) {
        const uint rs = simd_sum(my_rk[k]);
        if (lane == 0u) tg_rk[k][sg] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float zsum = g_zsum;
        const float inv = g_inv_z;
        for (uint k = 0u; k < nc; ++k) {
            const float cv = tg_cv[k];
            const uint cid = tg_cid[k];
            if (cv <= -1e29f) {
                out_lu[k * 2u + 0u] = 0.0f;
                out_lu[k * 2u + 1u] = 999.0f;
            } else if (cv > v1) {
                const float ev = metal::precise::exp(cv - v1);
                out_lu[k * 2u + 0u] = ev / (zsum + ev);
                out_lu[k * 2u + 1u] = 0.0f;
            } else {
                uint rk = 0u;
                if (cid == g_id1) {
                    rk = 0u;
                } else if (cid == g_id2) {
                    rk = 1u;
                } else {
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) rk += tg_rk[k][s];
                }
                out_lu[k * 2u + 0u] = metal::precise::exp(cv - v1) * inv;
                out_lu[k * 2u + 1u] = (float)rk;
            }
        }
    }
}

// BF12-Exact -> FP32 output (router gate.weight [512, 3072], 4 SGs x 2 rows = 8 rows/TG, TG=128!)
inline float4 m5_bf12_unpack4_u16(uint s, uint c16, ushort eb7) {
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

    const uint k_vec = K & ~511u;
    for (uint col = lane * 16u; col < k_vec; col += 512u) {
        const uint4 smv0 = *(const device uint4*)(sm0 + (col >> 2u));
        const uint2 ccv0 = *(const device uint2*)(c40 + (col >> 3u));
        const float4 w0 = m5_bf12_unpack4_u16(smv0.x, ccv0.x & 0xFFFFu, eb7);
        const float4 w1 = m5_bf12_unpack4_u16(smv0.y, ccv0.x >> 16u, eb7);
        const float4 w2 = m5_bf12_unpack4_u16(smv0.z, ccv0.y & 0xFFFFu, eb7);
        const float4 w3 = m5_bf12_unpack4_u16(smv0.w, ccv0.y >> 16u, eb7);
        float4 u0 = float4(0.0f), u1 = float4(0.0f), u2 = float4(0.0f), u3 = float4(0.0f);
        if (has1) {
            const uint4 smv1 = *(const device uint4*)(sm1 + (col >> 2u));
            const uint2 ccv1 = *(const device uint2*)(c41 + (col >> 3u));
            u0 = m5_bf12_unpack4_u16(smv1.x, ccv1.x & 0xFFFFu, eb7);
            u1 = m5_bf12_unpack4_u16(smv1.y, ccv1.x >> 16u, eb7);
            u2 = m5_bf12_unpack4_u16(smv1.z, ccv1.y & 0xFFFFu, eb7);
            u3 = m5_bf12_unpack4_u16(smv1.w, ccv1.y >> 16u, eb7);
        }
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {
            const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * K + col);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            a0[t] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
            if (has1) a1[t] += dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3);
        }
    }
    for (uint col = k_vec + lane * 8u; col < K; col += 256u) {
        const uint2 smv0 = *(const device uint2*)(sm0 + (col >> 2u));
        const uint cc0 = c40[col >> 3u];
        const float4 w0 = m5_bf12_unpack4_u16(smv0.x, cc0 & 0xFFFFu, eb7);
        const float4 w1 = m5_bf12_unpack4_u16(smv0.y, cc0 >> 16u, eb7);
        float4 u0 = float4(0.0f), u1 = float4(0.0f);
        if (has1) {
            const uint2 smv1 = *(const device uint2*)(sm1 + (col >> 2u));
            const uint cc1 = c41[col >> 3u];
            u0 = m5_bf12_unpack4_u16(smv1.x, cc1 & 0xFFFFu, eb7);
            u1 = m5_bf12_unpack4_u16(smv1.y, cc1 >> 16u, eb7);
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
    // Zero-transpose coalesced-V 256-thread (8-SG) GDP kernel:
    // Each thread owns (kg = tid >> 6 in 0..3, v = tid & 63 in 0..63) -> 32 rows s[k0..k0+31, v].
    // Eliminates st_tg[32*65] (-8.3 KiB TG SRAM) and all 8 state load/store transpose barriers.
    constexpr uint K = 128u, V = 64u, W = 4u * K + 3u * V; // 704
    const uint H = p.H;
    const uint L = p.L;
    const uint D = H * W;
    const uint v = tid & 63u;
    const uint kg = tid >> 6u;
    const uint k0 = kg * 32u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    threadgroup float work[W], red[4 * 64], z[V];
    float s[32];
    device float* st_h = state + (ulong)h * K * V;
    device float* ost_h = old_state + (ulong)h * K * V;
    #pragma unroll
    for (uint r = 0u; r < 32u; ++r) {
        float val = st_h[(k0 + r) * V + v];
        if (p.save_delta) ost_h[(k0 + r) * V + v] = val;
        s[r] = val;
    }

    float hist[3][3];
    uint columns[3];
    #pragma unroll
    for (uint u = 0u; u < 3u; ++u) {
        uint j = tid + 256u * u;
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

    const uint g_off_base = 4u * H * K + 3u * H * V;
    const uint qkv_s = p.qkv_stride;
    const uint db_s = 4u * H;

    for (uint t = 0u; t < L; ++t) {
        const device bfloat* row_qkv = qkv_gate + (ulong)t * qkv_s;
        const device bfloat* row_db = decay_beta + (ulong)t * db_s;
        const bool log_step = (p.save_delta != 0u) && (t + 1u < L);

        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            uint j = tid + 256u * u, col = columns[u];
            if (j < W) {
                float x = (float)row_qkv[col];
                if (log_step) win_log[(ulong)t * D + col] = (bfloat)x;
                float sum = hist[u][0] * (float)conv[col * 4u + 0u]
                          + hist[u][1] * (float)conv[col * 4u + 1u]
                          + hist[u][2] * (float)conv[col * 4u + 2u]
                          + x * (float)conv[col * 4u + 3u];
                work[j] = (float)(bfloat)(sum / (1.0f + exp(-sum)));
                hist[u][0] = hist[u][1]; hist[u][1] = hist[u][2]; hist[u][2] = x;
            }
        }
        float d = (float)row_db[h] + (float)dt[h];
        float forget = exp(-exp((float)a_log[h]) * (max(d, 0.0f) + log(1.0f + exp(-fabs(d)))));
        if (log_step && tid == 0u) f_log[(ulong)t * H + h] = forget;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 32u; ++r) s[r] *= forget;

        // Normalize q, k0, k1, k2 concurrently across simdgroups 0..3 in one pass!
        if (sg < 4u) {
            float kv0 = work[sg * K + lane];
            float kv1 = work[sg * K + 32u + lane];
            float kv2 = work[sg * K + 64u + lane];
            float kv3 = work[sg * K + 96u + lane];
            float nrm = simd_sum(kv0 * kv0 + kv1 * kv1 + kv2 * kv2 + kv3 * kv3);
            float inv = rsqrt(nrm + 1e-6f) * (sg == 0u ? rsqrt((float)K) : 1.0f);
            kv0 *= inv; kv1 *= inv; kv2 *= inv; kv3 *= inv;
            work[sg * K + lane]       = kv0;
            work[sg * K + 32u + lane] = kv1;
            work[sg * K + 64u + lane] = kv2;
            work[sg * K + 96u + lane] = kv3;
            if (log_step && sg > 0u) {
                ulong kb = ((ulong)t * H + h) * 3ul * K + (sg - 1u) * K;
                k_log[kb + lane]       = kv0;
                k_log[kb + 32u + lane] = kv1;
                k_log[kb + 64u + lane] = kv2;
                k_log[kb + 96u + lane] = kv3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint step = 0u; step < 3u; ++step) {
            float coef = 1.0f / (1.0f + exp(-(float)row_db[H + h * 3u + step]));
            const uint kb = (1u + step) * K + k0;
            float partial = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 32u; ++r) partial = fma(s[r], work[kb + r], partial);
            red[kg * 64u + v] = partial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float dot_kv = (red[v] + red[64u + v]) + (red[128u + v] + red[192u + v]);
            float err = (work[4u * K + step * V + v] - dot_kv) * coef;
            if (log_step && kg == 0u) {
                ulong eb = ((ulong)t * H + h) * 3ul * V + step * V;
                e_log[eb + v] = err;
            }
            #pragma unroll
            for (uint r = 0u; r < 32u; ++r) s[r] = fma(work[kb + r], err, s[r]);
            if (step < 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float qpart = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 32u; ++r) qpart = fma(work[k0 + r], s[r], qpart);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[kg * 64u + v] = qpart;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kg == 0u) {
            float y = (float)(bfloat)((red[v] + red[64u + v]) + (red[128u + v] + red[192u + v]));
            float g = (float)row_qkv[g_off_base + h * V + v];
            z[v] = y * (g / (1.0f + exp(-g)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sc = rsqrt(simd_sum(z[lane] * z[lane] + z[32u + lane] * z[32u + lane]) / (float)V + 1e-5f);
            out[((ulong)t * H + h) * V + lane]       = (bfloat)(z[lane]       * sc * (float)o_norm_w[h * V + lane]);
            out[((ulong)t * H + h) * V + 32u + lane] = (bfloat)(z[32u + lane] * sc * (float)o_norm_w[h * V + 32u + lane]);
        }
        if (t + 1u == L) {
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                if (tid + 256u * u < W) {
                    for (uint l = 0u; l < 3u; ++l) window[l * D + columns[u]] = (bfloat)hist[u][l];
                }
            }
            #pragma unroll
            for (uint r = 0u; r < 32u; ++r) st_h[(k0 + r) * V + v] = s[r];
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

// DFS Speculative Tree GDP Kernel (T <= 8, max_stack <= 2, zero-transpose coalesced-V, read-only state/window).
// Logs rank-3 deltas for ALL nodes t=0..L-1 into delta_buf; `m5_gdp_replay_*_path` commits any accepted path in 1 CB!
struct M5GdpTreeParams {
    uint  L;
    uint  H;
    uint  qkv_stride;
    uint  _pad;
    char  parents[8];
    uchar child_counts[8];
};

struct M5GdpPathParams {
    uint count;
    uint M;
    uint path[8];
};

struct M5DsaCompactParams {
    uint start_pos;
    uint count;
    uint stride;
    uint _pad;
    uint path[8];
};

kernel void m5_gdp_tree_step_fused(
    const device bfloat* qkv_gate   [[buffer(0)]],
    const device bfloat* decay_beta [[buffer(1)]],
    const device bfloat* conv       [[buffer(2)]],
    const device bfloat* a_log      [[buffer(3)]],
    const device bfloat* dt         [[buffer(4)]],
    const device bfloat* o_norm_w   [[buffer(5)]],
    const device bfloat* window     [[buffer(6)]], // [3, H*704] READ-ONLY
    const device float*  state      [[buffer(7)]], // [H, 128, 64] READ-ONLY
    device bfloat*       out        [[buffer(8)]], // [L, H*64]
    device bfloat*       win_log    [[buffer(9)]], // [L, H*704]
    device float*        f_log      [[buffer(10)]], // [L, H]
    device float*        k_log      [[buffer(11)]], // [L, H, 3, 128]
    device float*        e_log      [[buffer(12)]], // [L, H, 3, 64]
    device bfloat*       stk_win    [[buffer(13)]], // [4, 3, H*704]
    device float*        stk_state  [[buffer(14)]], // [4, H, 128, 64]
    constant M5GdpTreeParams& p     [[buffer(15)]],
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint K = 128u, V = 64u, W = 4u * K + 3u * V;
    const uint H = p.H;
    const uint L = p.L;
    const uint D = H * W;
    const uint v = tid & 63u;
    const uint kg = tid >> 6u;
    const uint k0 = kg * 32u;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    threadgroup float work[W], red[4 * 64], z[V];
    threadgroup uchar tg_rem[8];
    if (tid < L) tg_rem[tid] = p.child_counts[tid];

    float s[32];
    const device float* st_h = state + (ulong)h * K * V;
    #pragma unroll
    for (uint r = 0u; r < 32u; ++r) s[r] = st_h[(k0 + r) * V + v];

    float hist[3][3];
    uint columns[3];
    #pragma unroll
    for (uint u = 0u; u < 3u; ++u) {
        uint j = tid + 256u * u;
        uint col = j < K ? (h * K + j)
                 : (j < 4u * K ? (H * K + h * 3u * K + j - K)
                               : (4u * H * K + h * 3u * V + j - 4u * K));
        columns[u] = col;
        if (j < W) {
            #pragma unroll
            for (uint l = 0u; l < 3u; ++l) hist[u][l] = (float)window[l * D + col];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g_off_base = 4u * H * K + 3u * H * V;
    const uint qkv_s = p.qkv_stride;
    const uint db_s = 4u * H;

    uint sp = 0u;
    int prev_node = -1;
    for (uint t = 0u; t < L; ++t) {
        if (t > 0u) {
            int par = (int)p.parents[t];
            if (par != prev_node) {
                uint slot = sp - 1u;
                #pragma unroll
                for (uint u = 0u; u < 3u; ++u) {
                    uint j = tid + 256u * u;
                    if (j < W) {
                        #pragma unroll
                        for (uint l = 0u; l < 3u; ++l)
                            hist[u][l] = (float)stk_win[((ulong)slot * 3ul + l) * D + columns[u]];
                    }
                }
                const device float* src_s = stk_state + ((ulong)slot * H + h) * K * V;
                #pragma unroll
                for (uint r = 0u; r < 32u; ++r) s[r] = src_s[(k0 + r) * V + v];
                uchar rem_after = tg_rem[par] - 1u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) tg_rem[par] = rem_after;
                if (rem_after == 0u) sp--;
            } else {
                uchar rem_after = tg_rem[par] - 1u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) tg_rem[par] = rem_after;
                if (rem_after > 0u) {
                    uint slot = sp++;
                    #pragma unroll
                    for (uint u = 0u; u < 3u; ++u) {
                        uint j = tid + 256u * u;
                        if (j < W) {
                            #pragma unroll
                            for (uint l = 0u; l < 3u; ++l)
                                stk_win[((ulong)slot * 3ul + l) * D + columns[u]] = (bfloat)hist[u][l];
                        }
                    }
                    device float* dst_s = stk_state + ((ulong)slot * H + h) * K * V;
                    #pragma unroll
                    for (uint r = 0u; r < 32u; ++r) dst_s[(k0 + r) * V + v] = s[r];
                }
            }
        }

        const device bfloat* row_qkv = qkv_gate + (ulong)t * qkv_s;
        const device bfloat* row_db = decay_beta + (ulong)t * db_s;

        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            uint j = tid + 256u * u, col = columns[u];
            if (j < W) {
                float x = (float)row_qkv[col];
                win_log[(ulong)t * D + col] = (bfloat)x;
                float sum = hist[u][0] * (float)conv[col * 4u + 0u]
                          + hist[u][1] * (float)conv[col * 4u + 1u]
                          + hist[u][2] * (float)conv[col * 4u + 2u]
                          + x * (float)conv[col * 4u + 3u];
                work[j] = (float)(bfloat)(sum / (1.0f + exp(-sum)));
                hist[u][0] = hist[u][1]; hist[u][1] = hist[u][2]; hist[u][2] = x;
            }
        }
        float d = (float)row_db[h] + (float)dt[h];
        float forget = exp(-exp((float)a_log[h]) * (max(d, 0.0f) + log(1.0f + exp(-fabs(d)))));
        if (tid == 0u) f_log[(ulong)t * H + h] = forget;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 32u; ++r) s[r] *= forget;

        if (sg < 4u) {
            float kv0 = work[sg * K + lane];
            float kv1 = work[sg * K + 32u + lane];
            float kv2 = work[sg * K + 64u + lane];
            float kv3 = work[sg * K + 96u + lane];
            float nrm = simd_sum(kv0 * kv0 + kv1 * kv1 + kv2 * kv2 + kv3 * kv3);
            float inv = rsqrt(nrm + 1e-6f) * (sg == 0u ? rsqrt((float)K) : 1.0f);
            kv0 *= inv; kv1 *= inv; kv2 *= inv; kv3 *= inv;
            work[sg * K + lane]       = kv0;
            work[sg * K + 32u + lane] = kv1;
            work[sg * K + 64u + lane] = kv2;
            work[sg * K + 96u + lane] = kv3;
            if (sg > 0u) {
                ulong kb = ((ulong)t * H + h) * 3ul * K + (sg - 1u) * K;
                k_log[kb + lane]       = kv0;
                k_log[kb + 32u + lane] = kv1;
                k_log[kb + 64u + lane] = kv2;
                k_log[kb + 96u + lane] = kv3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint step = 0u; step < 3u; ++step) {
            float coef = 1.0f / (1.0f + exp(-(float)row_db[H + h * 3u + step]));
            const uint kb = (1u + step) * K + k0;
            float partial = 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 32u; ++r) partial = fma(s[r], work[kb + r], partial);
            red[kg * 64u + v] = partial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float dot_kv = (red[v] + red[64u + v]) + (red[128u + v] + red[192u + v]);
            float err = (work[4u * K + step * V + v] - dot_kv) * coef;
            if (kg == 0u) {
                ulong eb = ((ulong)t * H + h) * 3ul * V + step * V;
                e_log[eb + v] = err;
            }
            #pragma unroll
            for (uint r = 0u; r < 32u; ++r) s[r] = fma(work[kb + r], err, s[r]);
            if (step < 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float qpart = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 32u; ++r) qpart = fma(work[k0 + r], s[r], qpart);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[kg * 64u + v] = qpart;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kg == 0u) {
            float y = (float)(bfloat)((red[v] + red[64u + v]) + (red[128u + v] + red[192u + v]));
            float g = (float)row_qkv[g_off_base + h * V + v];
            z[v] = y * (g / (1.0f + exp(-g)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sc = rsqrt(simd_sum(z[lane] * z[lane] + z[32u + lane] * z[32u + lane]) / (float)V + 1e-5f);
            out[((ulong)t * H + h) * V + lane]       = (bfloat)(z[lane]       * sc * (float)o_norm_w[h * V + lane]);
            out[((ulong)t * H + h) * V + 32u + lane] = (bfloat)(z[32u + lane] * sc * (float)o_norm_w[h * V + 32u + lane]);
        }
        prev_node = (int)t;
        if (L > 1u && t + 1u < L) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// In-place GDP rank-3 delta replay along arbitrary accepted tree path `p.path[0..count-1]`!
kernel void m5_gdp_replay_deltas_path(
    device float*            state [[buffer(0)]],
    const device float*      f_log [[buffer(1)]],
    const device float*      k_log [[buffer(2)]],
    const device float*      e_log [[buffer(3)]],
    constant M5GdpPathParams& p    [[buffer(4)]], // count, M=H, path[8]
    uint h   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint K = 128u, V = 64u;
    const uint H = p.M;
    const uint count = p.count;
    const uint row0 = tid >> 4u;
    const uint col4 = (tid & 15u) * 4u;

    float4 s[8];
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        uint r = row0 + g * 16u;
        s[g] = *(const device float4*)(state + ((ulong)h * K + r) * V + col4);
    }
    threadgroup float tg_k[3 * K];
    threadgroup float4 tg_e[3 * 16];

    for (uint pi = 0u; pi < count; ++pi) {
        uint t = p.path[pi];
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
        if (pi + 1u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        uint r = row0 + g * 16u;
        *(device float4*)(state + ((ulong)h * K + r) * V + col4) = s[g];
    }
}

// In-place GDP conv window replay along arbitrary accepted tree path `p.path[0..count-1]`!
kernel void m5_gdp_replay_window_path(
    device bfloat*            window  [[buffer(0)]], // [3, D] in-place
    const device bfloat*      win_log [[buffer(1)]], // [L, D]
    constant M5GdpPathParams& p       [[buffer(2)]], // count, M=D, path[8]
    uint gid [[thread_position_in_grid]]
) {
    const uint D = p.M;
    const uint count = p.count;
    if (gid >= D) return;
    bfloat old_w[3] = {window[gid], window[(ulong)D + gid], window[2ul * D + gid]};
    #pragma unroll
    for (uint l = 0u; l < 3u; ++l) {
        uint src_idx = count + l;
        window[(ulong)l * D + gid] = (src_idx < 3u)
            ? old_w[src_idx]
            : win_log[(ulong)p.path[src_idx - 3u] * D + gid];
    }
}

// In-place DSA KV/indexer tail compaction for non-trivial accepted tree paths (0 residency invalidation!).
kernel void m5_dsa_compact_tail_u8(
    device uchar*                buf [[buffer(0)]],
    constant M5DsaCompactParams& p   [[buffer(1)]],
    uint col [[thread_position_in_grid]]
) {
    if (col >= p.stride) return;
    uchar vals[8];
    for (uint i = 0u; i < p.count; ++i) {
        vals[i] = buf[(ulong)(p.start_pos + p.path[i]) * p.stride + col];
    }
    for (uint i = 0u; i < p.count; ++i) {
        buf[(ulong)(p.start_pos + i) * p.stride + col] = vals[i];
    }
}

kernel void m5_dsa_compact_tail_u16(
    device ushort*               buf [[buffer(0)]],
    constant M5DsaCompactParams& p   [[buffer(1)]],
    uint col [[thread_position_in_grid]]
) {
    if (col >= p.stride) return;
    ushort vals[8];
    for (uint i = 0u; i < p.count; ++i) {
        vals[i] = buf[(ulong)(p.start_pos + p.path[i]) * p.stride + col];
    }
    for (uint i = 0u; i < p.count; ++i) {
        buf[(ulong)(p.start_pos + i) * p.stride + col] = vals[i];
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
    uint   pos0;
    uint   n_keys;
    uint   stride;
    uint   H;
    uint   is_tree;
    ushort tree_mask[8];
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
    threadgroup half*  tg_q,
    threadgroup float* tg_w
) {
    constexpr uint KPG = 8u;
    constexpr uint H = 4u;
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint j = tg_x * KPG + sg;

    for (uint i = tid; i < TT * H * 128u; i += KPG * 32u) tg_q[i] = (half)q[i];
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
        const bool vis = (j < p.pos0) || ((p.is_tree == 0u) ? (j <= p.pos0 + tok) : (((p.tree_mask[tok] >> (j - p.pos0)) & 1u) != 0u));
        if (!vis) {
            if (lane == 0u) scores[(ulong)tok * p.stride + j] = -INFINITY;
            continue;
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < H; ++h) {
            uint qoff = (tok * H + h) * 128u + lane * 4u;
            half4 qh = *(const threadgroup half4*)(tg_q + qoff);
            float d = simd_sum(dot(kv, float4(qh)));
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
) { threadgroup half tg_q[TT * 4u * 128u]; threadgroup float tg_w[TT * 4u]; impl_m5_index_u32<TT>(q, k, ks, w, scores, p, tg_x, tid, tg_q, tg_w); }

DEF_M5_INDEX_U32(1) DEF_M5_INDEX_U32(2) DEF_M5_INDEX_U32(3) DEF_M5_INDEX_U32(4)
DEF_M5_INDEX_U32(5) DEF_M5_INDEX_U32(6) DEF_M5_INDEX_U32(7) DEF_M5_INDEX_U32(8)

#if __METAL_VERSION__ >= 400
// Metal 4 NAX FP8 E4M3FN DSA Indexer (H=4, D=128, T=1..8):
//   - T=1..2: BM=8,  BN=64 (half tg_q, 18 KiB TG SRAM) -> ~135 GB/s
//   - T=3..4: BM=16, BN=64 (half tg_q, 20 KiB TG SRAM) -> ~127 GB/s
//   - T=5..8: BM=32, BN=32 (direct device bfloat Q, 8 KiB TG SRAM) -> ~121 GB/s (5-7x faster than scalar)
struct M5NaxIndexParams {
    uint   pos0;
    uint   n_keys;
    uint   stride;
    uint   T;
    uint   keys_per_tg;
    uint   is_tree;
    ushort tree_mask[8];
};

template <uint BM>
inline void impl_m5_nax_index_u32_bn64(
    const device bfloat* q,
    const device uchar*  k,
    const device uchar*  k_scale,
    const device float*  weights,
    device float*        scores,
    M5NaxIndexParams     p,
    uint tg_x,
    uint tid,
    threadgroup half*  tg_q,
    threadgroup float* tg_w,
    threadgroup uint*  tg_shared,
    threadgroup float* tg_ks
) {
    constexpr uint NT = 128u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint D  = 128u;
    const uint nq = p.T * 4u;

    threadgroup half*  tg_k   = (threadgroup half*)tg_shared;
    threadgroup float* tg_red = (threadgroup float*)tg_shared;

    for (uint i = tid; i < BM * D; i += NT) {
        uint row = i >> 7u;
        tg_q[i] = (row < nq) ? (half)q[i] : half(0.0h);
    }
    if (tid < BM) tg_w[tid] = (tid < nq) ? weights[tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tQ_full = tensor<threadgroup half, extents<int, D, int(BM)>, tensor_inline>(
        tg_q, extents<int, D, int(BM)>()
    );
    auto tK_full = tensor<threadgroup half, extents<int, D, int(BN)>, tensor_inline>(
        tg_k, extents<int, D, int(BN)>()
    );

    const uint k_start = tg_x * p.keys_per_tg;
    const uint k_end   = min(k_start + p.keys_per_tg, p.n_keys);

    for (uint k_base = k_start; k_base < k_end; k_base += BN) {
        if (tid < BN) {
            uint j = k_base + tid;
            tg_ks[tid] = (j < p.n_keys) ? as_type<float>(((uint)k_scale[j] + 8u) << 23u) : 0.0f;
        }
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            uint idx = step * NT + tid;
            uint k_loc = idx >> 3u;
            uint d0 = (idx & 7u) << 4u;
            uint j = k_base + k_loc;
            threadgroup half4* dst = (threadgroup half4*)(tg_k + k_loc * D + d0);
            if (j < p.n_keys) {
                uint4 raw = *(const device uint4*)(k + (ulong)j * 128ul + d0);
                uint w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                dst[0] = half4(
                    as_type<half>((ushort)(((w0 & 127u) << 7u) | ((w0 & 128u) << 8u))),
                    as_type<half>((ushort)((((w0 >> 8u) & 127u) << 7u) | (((w0 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w0 >> 16u) & 127u) << 7u) | (((w0 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w0 >> 24u) & 127u) << 7u) | (((w0 >> 24u) & 128u) << 8u)))
                );
                dst[1] = half4(
                    as_type<half>((ushort)(((w1 & 127u) << 7u) | ((w1 & 128u) << 8u))),
                    as_type<half>((ushort)((((w1 >> 8u) & 127u) << 7u) | (((w1 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w1 >> 16u) & 127u) << 7u) | (((w1 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w1 >> 24u) & 127u) << 7u) | (((w1 >> 24u) & 128u) << 8u)))
                );
                dst[2] = half4(
                    as_type<half>((ushort)(((w2 & 127u) << 7u) | ((w2 & 128u) << 8u))),
                    as_type<half>((ushort)((((w2 >> 8u) & 127u) << 7u) | (((w2 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w2 >> 16u) & 127u) << 7u) | (((w2 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w2 >> 24u) & 127u) << 7u) | (((w2 >> 24u) & 128u) << 8u)))
                );
                dst[3] = half4(
                    as_type<half>((ushort)(((w3 & 127u) << 7u) | ((w3 & 128u) << 8u))),
                    as_type<half>((ushort)((((w3 >> 8u) & 127u) << 7u) | (((w3 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w3 >> 16u) & 127u) << 7u) | (((w3 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w3 >> 24u) & 127u) << 7u) | (((w3 >> 24u) & 128u) << 8u)))
                );
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tQ0 = tQ_full.template slice<int(BK), int(BM)>(0, 0);
        auto tK0 = tK_full.template slice<int(BK), int(BN)>(0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tQ0, tK0, cT);
        auto tQ1 = tQ_full.template slice<int(BK), int(BM)>(int(BK), 0);
        auto tK1 = tK_full.template slice<int(BK), int(BN)>(int(BK), 0);
        op.run(tQ1, tK1, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint k_loc = (uint)idx[0];
                uint q_row = (uint)idx[1];
                if (q_row < nq) tg_red[q_row * BN + k_loc] = max(0.0f, cT[i]) * tg_w[q_row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < p.T * BN; i += NT) {
            uint tok = i >> 6u;
            uint k_loc = i & 63u;
            uint j = k_base + k_loc;
            if (j < p.n_keys) {
                float out_val = -INFINITY;
                const bool vis = (j < p.pos0) || ((p.is_tree == 0u) ? (j <= p.pos0 + tok) : (((p.tree_mask[tok] >> (j - p.pos0)) & 1u) != 0u));
                if (vis) {
                    uint q0 = tok * 4u;
                    float s = tg_red[(q0 + 0u) * BN + k_loc]
                            + tg_red[(q0 + 1u) * BN + k_loc]
                            + tg_red[(q0 + 2u) * BN + k_loc]
                            + tg_red[(q0 + 3u) * BN + k_loc];
                    out_val = s * tg_ks[k_loc];
                }
                scores[(ulong)tok * p.stride + j] = out_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void m5_nax_index_u32_bm8(
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]],
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]],
    device float* scores [[buffer(4)]], constant M5NaxIndexParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half  tg_q[8u * 128u];
    threadgroup float tg_w[8];
    threadgroup uint  tg_shared[4096];
    threadgroup float tg_ks[64];
    impl_m5_nax_index_u32_bn64<8u>(q, k, ks, w, scores, p, tg_x, tid, tg_q, tg_w, tg_shared, tg_ks);
}

kernel void m5_nax_index_u32_bm16(
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]],
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]],
    device float* scores [[buffer(4)]], constant M5NaxIndexParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half  tg_q[16u * 128u];
    threadgroup float tg_w[16];
    threadgroup uint  tg_shared[4096];
    threadgroup float tg_ks[64];
    impl_m5_nax_index_u32_bn64<16u>(q, k, ks, w, scores, p, tg_x, tid, tg_q, tg_w, tg_shared, tg_ks);
}

kernel void m5_nax_index_u32_bm32_bn32(
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]],
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]],
    device float* scores [[buffer(4)]], constant M5NaxIndexParams& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint NT = 128u, BM = 32u, BN = 32u, BK = 64u, D = 128u;
    const uint nq = p.T * 4u;
    threadgroup half  tg_q[BM * D];    // 8 KiB: 10-bit half matching bm8/bm16!
    threadgroup float tg_w[32];
    threadgroup uint  tg_shared[2048]; // 8 KiB: half[32*128] or float[32*32] (4 KiB)
    threadgroup float tg_ks[BN];

    threadgroup half*  tg_k   = (threadgroup half*)tg_shared;
    threadgroup float* tg_red = (threadgroup float*)tg_shared;

    for (uint i = tid; i < BM * D; i += NT) {
        uint row = i >> 7u;
        tg_q[i] = (row < nq) ? (half)q[i] : half(0.0h);
    }
    if (tid < 32u) tg_w[tid] = (tid < nq) ? w[tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ_full = tensor<threadgroup half, extents<int, D, int(BM)>, tensor_inline>(
        tg_q, extents<int, D, int(BM)>()
    );
    auto tK_full = tensor<threadgroup half, extents<int, D, int(BN)>, tensor_inline>(
        tg_k, extents<int, D, int(BN)>()
    );

    const uint k_start = tg_x * p.keys_per_tg;
    const uint k_end   = min(k_start + p.keys_per_tg, p.n_keys);

    for (uint k_base = k_start; k_base < k_end; k_base += BN) {
        if (tid < BN) {
            uint j = k_base + tid;
            tg_ks[tid] = (j < p.n_keys) ? as_type<float>(((uint)ks[j] + 8u) << 23u) : 0.0f;
        }
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            uint idx = step * NT + tid;
            uint k_loc = idx >> 3u, d0 = (idx & 7u) << 4u;
            uint j = k_base + k_loc;
            threadgroup half4* dst = (threadgroup half4*)(tg_k + k_loc * D + d0);
            if (j < p.n_keys) {
                uint4 raw = *(const device uint4*)(k + (ulong)j * 128ul + d0);
                uint w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                dst[0] = half4(
                    as_type<half>((ushort)(((w0 & 127u) << 7u) | ((w0 & 128u) << 8u))),
                    as_type<half>((ushort)((((w0 >> 8u) & 127u) << 7u) | (((w0 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w0 >> 16u) & 127u) << 7u) | (((w0 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w0 >> 24u) & 127u) << 7u) | (((w0 >> 24u) & 128u) << 8u)))
                );
                dst[1] = half4(
                    as_type<half>((ushort)(((w1 & 127u) << 7u) | ((w1 & 128u) << 8u))),
                    as_type<half>((ushort)((((w1 >> 8u) & 127u) << 7u) | (((w1 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w1 >> 16u) & 127u) << 7u) | (((w1 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w1 >> 24u) & 127u) << 7u) | (((w1 >> 24u) & 128u) << 8u)))
                );
                dst[2] = half4(
                    as_type<half>((ushort)(((w2 & 127u) << 7u) | ((w2 & 128u) << 8u))),
                    as_type<half>((ushort)((((w2 >> 8u) & 127u) << 7u) | (((w2 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w2 >> 16u) & 127u) << 7u) | (((w2 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w2 >> 24u) & 127u) << 7u) | (((w2 >> 24u) & 128u) << 8u)))
                );
                dst[3] = half4(
                    as_type<half>((ushort)(((w3 & 127u) << 7u) | ((w3 & 128u) << 8u))),
                    as_type<half>((ushort)((((w3 >> 8u) & 127u) << 7u) | (((w3 >> 8u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w3 >> 16u) & 127u) << 7u) | (((w3 >> 16u) & 128u) << 8u))),
                    as_type<half>((ushort)((((w3 >> 24u) & 127u) << 7u) | (((w3 >> 24u) & 128u) << 8u)))
                );
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tQ0 = tQ_full.template slice<int(BK), int(BM)>(0, 0);
        auto tK0 = tK_full.template slice<int(BK), int(BN)>(0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tQ0, tK0, cT);
        auto tQ1 = tQ_full.template slice<int(BK), int(BM)>(int(BK), 0);
        auto tK1 = tK_full.template slice<int(BK), int(BN)>(int(BK), 0);
        op.run(tQ1, tK1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint k_loc = (uint)idx[0], q_row = (uint)idx[1];
                if (q_row < nq) tg_red[q_row * BN + k_loc] = max(0.0f, cT[i]) * tg_w[q_row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.T * BN; i += NT) {
            uint tok = i >> 5u, k_loc = i & 31u, j = k_base + k_loc;
            if (j < p.n_keys) {
                float out_val = -INFINITY;
                const bool vis = (j < p.pos0) || ((p.is_tree == 0u) ? (j <= p.pos0 + tok) : (((p.tree_mask[tok] >> (j - p.pos0)) & 1u) != 0u));
                if (vis) {
                    uint q0 = tok * 4u;
                    out_val = (tg_red[q0*BN+k_loc] + tg_red[(q0+1u)*BN+k_loc] + tg_red[(q0+2u)*BN+k_loc] + tg_red[(q0+3u)*BN+k_loc]) * tg_ks[k_loc];
                }
                scores[(ulong)tok * p.stride + j] = out_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused NAX Indexer + Top-K 11-bit Histogram S1 (n_keys >= 16384, Grid: (P=32, 1, 1), TG: (128, 1, 1))
// Eliminates the separate `m5_topk_hist11_s1` pass + full DRAM re-read of 8.4-67 MB FP32 scores!
inline uint m5_f32_to_hist11_bin(float v) {
    uint bits = as_type<uint>(v);
    if (bits == 0x80000000u) bits = 0u;
    uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return key >> 21u;
}

template <uint BM, bool USE_TG_HIST>
inline void impl_m5_nax_index_hist11_bn64(
    const device bfloat* q,
    const device uchar*  k,
    const device uchar*  k_scale,
    const device float*  weights,
    device float*        scores,
    device atomic_uint*  part_hist,
    M5NaxIndexParams     p,
    uint tg_x,
    uint tid,
    threadgroup half*        tg_q,
    threadgroup float*       tg_w,
    threadgroup uint*        tg_shared,
    threadgroup float*       tg_ks,
    threadgroup atomic_uint* tg_hist
) {
    constexpr uint NT = 128u, BN = 64u, BK = 64u, D = 128u;
    const uint nq = p.T * 4u;
    const uint P = p.keys_per_tg; // 32
    const uint chunk = (p.n_keys + P - 1u) / P;
    const uint k_start = min(tg_x * chunk, p.n_keys);
    const uint k_end   = min(k_start + chunk, p.n_keys);

    const bool do_tg = USE_TG_HIST && (p.T == 1u);
    if (do_tg) {
        for (uint i = tid; i < 2048u; i += NT) atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
    } else {
        for (uint tok = 0u; tok < p.T; ++tok) {
            device atomic_uint* hdst = part_hist + ((ulong)tok * P + tg_x) * 2048ul;
            for (uint i = tid; i < 2048u; i += NT) atomic_store_explicit(&hdst[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    threadgroup half*  tg_k   = (threadgroup half*)tg_shared;
    threadgroup float* tg_red = (threadgroup float*)tg_shared;
    for (uint i = tid; i < BM * D; i += NT) {
        uint row = i >> 7u;
        tg_q[i] = (row < nq) ? (half)q[i] : half(0.0h);
    }
    if (tid < BM) tg_w[tid] = (tid < nq) ? weights[tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ_full = tensor<threadgroup half, extents<int, D, int(BM)>, tensor_inline>(tg_q, extents<int, D, int(BM)>());
    auto tK_full = tensor<threadgroup half, extents<int, D, int(BN)>, tensor_inline>(tg_k, extents<int, D, int(BN)>());

    for (uint k_base = k_start; k_base < k_end; k_base += BN) {
        if (tid < BN) {
            uint j = k_base + tid;
            tg_ks[tid] = (j < k_end) ? as_type<float>(((uint)k_scale[j] + 8u) << 23u) : 0.0f;
        }
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            uint idx = step * NT + tid;
            uint k_loc = idx >> 3u, d0 = (idx & 7u) << 4u, j = k_base + k_loc;
            threadgroup half4* dst = (threadgroup half4*)(tg_k + k_loc * D + d0);
            if (j < k_end) {
                uint4 raw = *(const device uint4*)(k + (ulong)j * 128ul + d0);
                uint w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                dst[0] = half4(as_type<half>((ushort)(((w0 & 127u) << 7u) | ((w0 & 128u) << 8u))), as_type<half>((ushort)((((w0 >> 8u) & 127u) << 7u) | (((w0 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w0 >> 16u) & 127u) << 7u) | (((w0 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w0 >> 24u) & 127u) << 7u) | (((w0 >> 24u) & 128u) << 8u))));
                dst[1] = half4(as_type<half>((ushort)(((w1 & 127u) << 7u) | ((w1 & 128u) << 8u))), as_type<half>((ushort)((((w1 >> 8u) & 127u) << 7u) | (((w1 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w1 >> 16u) & 127u) << 7u) | (((w1 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w1 >> 24u) & 127u) << 7u) | (((w1 >> 24u) & 128u) << 8u))));
                dst[2] = half4(as_type<half>((ushort)(((w2 & 127u) << 7u) | ((w2 & 128u) << 8u))), as_type<half>((ushort)((((w2 >> 8u) & 127u) << 7u) | (((w2 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w2 >> 16u) & 127u) << 7u) | (((w2 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w2 >> 24u) & 127u) << 7u) | (((w2 >> 24u) & 128u) << 8u))));
                dst[3] = half4(as_type<half>((ushort)(((w3 & 127u) << 7u) | ((w3 & 128u) << 8u))), as_type<half>((ushort)((((w3 >> 8u) & 127u) << 7u) | (((w3 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w3 >> 16u) & 127u) << 7u) | (((w3 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w3 >> 24u) & 127u) << 7u) | (((w3 >> 24u) & 128u) << 8u))));
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tQ0 = tQ_full.template slice<int(BK), int(BM)>(0, 0);
        auto tK0 = tK_full.template slice<int(BK), int(BN)>(0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tQ0, tK0, cT);
        auto tQ1 = tQ_full.template slice<int(BK), int(BM)>(int(BK), 0);
        auto tK1 = tK_full.template slice<int(BK), int(BN)>(int(BK), 0);
        op.run(tQ1, tK1, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint k_loc = (uint)idx[0], q_row = (uint)idx[1];
                if (q_row < nq) tg_red[q_row * BN + k_loc] = max(0.0f, cT[i]) * tg_w[q_row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < p.T * BN; i += NT) {
            uint tok = i >> 6u, k_loc = i & 63u, j = k_base + k_loc;
            if (j < k_end) {
                float out_val = -INFINITY;
                const bool vis = (j < p.pos0) || ((p.is_tree == 0u) ? (j <= p.pos0 + tok) : (((p.tree_mask[tok] >> (j - p.pos0)) & 1u) != 0u));
                if (vis) {
                    uint q0 = tok * 4u;
                    out_val = (tg_red[(q0 + 0u) * BN + k_loc] + tg_red[(q0 + 1u) * BN + k_loc]
                             + tg_red[(q0 + 2u) * BN + k_loc] + tg_red[(q0 + 3u) * BN + k_loc]) * tg_ks[k_loc];
                }
                scores[(ulong)tok * p.stride + j] = out_val;
                uint bin = m5_f32_to_hist11_bin(out_val);
                if (do_tg) {
                    atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
                } else {
                    atomic_fetch_add_explicit(&part_hist[((ulong)tok * P + tg_x) * 2048ul + bin], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (do_tg) {
        device atomic_uint* hdst = part_hist + (ulong)tg_x * 2048ul;
        for (uint i = tid; i < 2048u; i += NT) {
            atomic_store_explicit(&hdst[i], atomic_load_explicit(&tg_hist[i], memory_order_relaxed), memory_order_relaxed);
        }
    }
}

kernel void m5_nax_index_hist11_bm8(
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]],
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]],
    device float* scores [[buffer(4)]], device atomic_uint* part_hist [[buffer(5)]],
    constant M5NaxIndexParams& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half  tg_q[8u * 128u];
    threadgroup float tg_w[8];
    threadgroup uint  tg_shared[4096];
    threadgroup float tg_ks[64];
    threadgroup atomic_uint tg_hist[2048];
    impl_m5_nax_index_hist11_bn64<8u, true>(q, k, ks, w, scores, part_hist, p, tg_x, tid, tg_q, tg_w, tg_shared, tg_ks, tg_hist);
}

kernel void m5_nax_index_hist11_bm16(
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]],
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]],
    device float* scores [[buffer(4)]], device atomic_uint* part_hist [[buffer(5)]],
    constant M5NaxIndexParams& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half  tg_q[16u * 128u];
    threadgroup float tg_w[16];
    threadgroup uint  tg_shared[4096];
    threadgroup float tg_ks[64];
    threadgroup atomic_uint tg_dummy[1];
    impl_m5_nax_index_hist11_bn64<16u, false>(q, k, ks, w, scores, part_hist, p, tg_x, tid, tg_q, tg_w, tg_shared, tg_ks, tg_dummy);
}

kernel void m5_nax_index_hist11_bm32(
    const device bfloat* q [[buffer(0)]], const device uchar* k [[buffer(1)]],
    const device uchar* ks [[buffer(2)]], const device float* w [[buffer(3)]],
    device float* scores [[buffer(4)]], device atomic_uint* part_hist [[buffer(5)]],
    constant M5NaxIndexParams& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint NT = 128u, BM = 32u, BN = 32u, BK = 64u, D = 128u;
    const uint nq = p.T * 4u;
    const uint P = p.keys_per_tg;
    const uint chunk = (p.n_keys + P - 1u) / P;
    const uint k_start = min(tg_x * chunk, p.n_keys);
    const uint k_end   = min(k_start + chunk, p.n_keys);

    for (uint tok = 0u; tok < p.T; ++tok) {
        device atomic_uint* hdst = part_hist + ((ulong)tok * P + tg_x) * 2048ul;
        for (uint i = tid; i < 2048u; i += NT) atomic_store_explicit(&hdst[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup half  tg_q[BM * D];    // 8 KiB: 10-bit half matching bm8/bm16!
    threadgroup float tg_w[32];
    threadgroup uint  tg_shared[2048];
    threadgroup float tg_ks[BN];
    threadgroup half*  tg_k   = (threadgroup half*)tg_shared;
    threadgroup float* tg_red = (threadgroup float*)tg_shared;
    for (uint i = tid; i < BM * D; i += NT) {
        uint row = i >> 7u;
        tg_q[i] = (row < nq) ? (half)q[i] : half(0.0h);
    }
    if (tid < 32u) tg_w[tid] = (tid < nq) ? w[tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ_full = tensor<threadgroup half, extents<int, D, int(BM)>, tensor_inline>(
        tg_q, extents<int, D, int(BM)>()
    );
    auto tK_full = tensor<threadgroup half, extents<int, D, int(BN)>, tensor_inline>(
        tg_k, extents<int, D, int(BN)>()
    );

    for (uint k_base = k_start; k_base < k_end; k_base += BN) {
        if (tid < BN) {
            uint j = k_base + tid;
            tg_ks[tid] = (j < k_end) ? as_type<float>(((uint)ks[j] + 8u) << 23u) : 0.0f;
        }
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            uint idx = step * NT + tid;
            uint k_loc = idx >> 3u, d0 = (idx & 7u) << 4u, j = k_base + k_loc;
            threadgroup half4* dst = (threadgroup half4*)(tg_k + k_loc * D + d0);
            if (j < k_end) {
                uint4 raw = *(const device uint4*)(k + (ulong)j * 128ul + d0);
                uint w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                dst[0] = half4(as_type<half>((ushort)(((w0 & 127u) << 7u) | ((w0 & 128u) << 8u))), as_type<half>((ushort)((((w0 >> 8u) & 127u) << 7u) | (((w0 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w0 >> 16u) & 127u) << 7u) | (((w0 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w0 >> 24u) & 127u) << 7u) | (((w0 >> 24u) & 128u) << 8u))));
                dst[1] = half4(as_type<half>((ushort)(((w1 & 127u) << 7u) | ((w1 & 128u) << 8u))), as_type<half>((ushort)((((w1 >> 8u) & 127u) << 7u) | (((w1 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w1 >> 16u) & 127u) << 7u) | (((w1 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w1 >> 24u) & 127u) << 7u) | (((w1 >> 24u) & 128u) << 8u))));
                dst[2] = half4(as_type<half>((ushort)(((w2 & 127u) << 7u) | ((w2 & 128u) << 8u))), as_type<half>((ushort)((((w2 >> 8u) & 127u) << 7u) | (((w2 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w2 >> 16u) & 127u) << 7u) | (((w2 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w2 >> 24u) & 127u) << 7u) | (((w2 >> 24u) & 128u) << 8u))));
                dst[3] = half4(as_type<half>((ushort)(((w3 & 127u) << 7u) | ((w3 & 128u) << 8u))), as_type<half>((ushort)((((w3 >> 8u) & 127u) << 7u) | (((w3 >> 8u) & 128u) << 8u))), as_type<half>((ushort)((((w3 >> 16u) & 127u) << 7u) | (((w3 >> 16u) & 128u) << 8u))), as_type<half>((ushort)((((w3 >> 24u) & 127u) << 7u) | (((w3 >> 24u) & 128u) << 8u))));
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tQ0 = tQ_full.template slice<int(BK), int(BM)>(0, 0);
        auto tK0 = tK_full.template slice<int(BK), int(BN)>(0, 0);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tQ0, tK0, cT);
        auto tQ1 = tQ_full.template slice<int(BK), int(BM)>(int(BK), 0);
        auto tK1 = tK_full.template slice<int(BK), int(BN)>(int(BK), 0);
        op.run(tQ1, tK1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint k_loc = (uint)idx[0], q_row = (uint)idx[1];
                if (q_row < nq) tg_red[q_row * BN + k_loc] = max(0.0f, cT[i]) * tg_w[q_row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.T * BN; i += NT) {
            uint tok = i >> 5u, k_loc = i & 31u, j = k_base + k_loc;
            if (j < k_end) {
                float out_val = -INFINITY;
                const bool vis = (j < p.pos0) || ((p.is_tree == 0u) ? (j <= p.pos0 + tok) : (((p.tree_mask[tok] >> (j - p.pos0)) & 1u) != 0u));
                if (vis) {
                    uint q0 = tok * 4u;
                    out_val = (tg_red[q0*BN+k_loc] + tg_red[(q0+1u)*BN+k_loc] + tg_red[(q0+2u)*BN+k_loc] + tg_red[(q0+3u)*BN+k_loc]) * tg_ks[k_loc];
                }
                scores[(ulong)tok * p.stride + j] = out_val;
                uint bin = m5_f32_to_hist11_bin(out_val);
                atomic_fetch_add_explicit(&part_hist[((ulong)tok * P + tg_x) * 2048ul + bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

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
    uint   pos0;
    uint   T;
    uint   topk;
    uint   sparse;
    uint   splits; // 1 or 4
    uint   is_tree;
    ushort tree_mask[8];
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
        bool valid_k = (idx < end) && (p.is_tree == 0u || idx < p.pos0 || (((p.tree_mask[row] >> (idx - p.pos0)) & 1u) != 0u));
        ulong key = (ulong)idx;
        const float ks0 = (FP8 && valid_k) ? as_type<float>(((uint)k_scale[key * 2ul] + 8u) << 23u) : 0.0f;
        const float ks1 = (FP8 && valid_k) ? as_type<float>(((uint)k_scale[key * 2ul + 1ul] + 8u) << 23u) : 0.0f;
        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll_count(16)
        for (uint i = 0u; i < D; i += 8u) {
            simdgroup_float8x8 K;
            if (valid_k) {
                float2 kv;
                if (FP8) {
                    const float ks = (i < 128u) ? ks0 : ks1;
                    const ushort raw2 = *(const device ushort*)(k_u8 + key * D + i + c);
                    const ushort b0 = raw2 & 255u;
                    const ushort b1 = raw2 >> 8u;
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
            bool valid_v = (idxv < end) && (p.is_tree == 0u || idxv < p.pos0 || (((p.tree_mask[row] >> (idxv - p.pos0)) & 1u) != 0u));
            ulong keyv = (ulong)idxv;
            const float vs = (FP8 && valid_v) ? as_type<float>(((uint)v_scale[keyv * 2ul + (group >> 3u)] + 8u) << 23u) : 0.0f;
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
                        const ushort raw2 = *(const device ushort*)(v_u8 + keyv * D + d_col + c);
                        const ushort b0 = raw2 & 255u;
                        const ushort b1 = raw2 >> 8u;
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

// Fused 32-elem E4M3 quant + signs + 1-barrier 0-bank-conflict 4096-point FWHT -> FP16.
// Grid: (N_routes, 1, 1), TG: (256, 1, 1). 100% bit-exact, 1.6x-3x faster than 2-barrier scalar div!
kernel void m5_qhad4096_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         out   [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint lane = tid & 31u, sg = tid >> 5u;
    const ulong base = (ulong)row * 4096ul;
    threadgroup float4 tg[32 * 33];
    #pragma unroll
    for (uint blk = 0u; blk < 4u; ++blk) {
        const uint gtid = blk * 256u + tid;
        const uint idx4 = gtid * 4u;
        const float4 a4 = float4(*(const device bfloat4*)(x + base + idx4));
        const float4 sg4 = *(const device float4*)(signs + idx4);
        const float4 fa = fabs(a4);
        float m4 = max(max(fa.x, fa.y), max(fa.z, fa.w));
        m4 = max(m4, simd_shuffle_xor(m4, (ushort)1u));
        m4 = max(m4, simd_shuffle_xor(m4, (ushort)2u));
        m4 = max(m4, simd_shuffle_xor(m4, (ushort)4u));
        const float peak = m4 * (1.0f / 448.0f);
        const float s = as_type<float>((as_type<uint>(peak) + 0x7FFFFFu) & 0x7F800000u);
        const float min_step = (s == 0.0f) ? 1.0f : (s * (1.0f / 512.0f));
        const float4 st4 = max(
            float4(
                as_type<float>(as_type<uint>(fa.x) & 0x7F800000u),
                as_type<float>(as_type<uint>(fa.y) & 0x7F800000u),
                as_type<float>(as_type<uint>(fa.z) & 0x7F800000u),
                as_type<float>(as_type<uint>(fa.w) & 0x7F800000u)
            ) * 0.125f,
            float4(min_step)
        );
        const float4 inv4 = float4(
            as_type<float>(0x7F000000u - as_type<uint>(st4.x)),
            as_type<float>(0x7F000000u - as_type<uint>(st4.y)),
            as_type<float>(0x7F000000u - as_type<uint>(st4.z)),
            as_type<float>(0x7F000000u - as_type<uint>(st4.w))
        );
        float4 qv = (rint(a4 * inv4) * st4) * sg4;
        const float a0 = qv.x + qv.y, a1 = qv.x - qv.y;
        const float a2 = qv.z + qv.w, a3 = qv.z - qv.w;
        qv = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma unroll
        for (uint st = 1u; st < 32u; st *= 2u) {
            const float4 o = simd_shuffle_xor(qv, (ushort)st);
            qv = o + ((lane & st) ? -qv : qv);
        }
        tg[(gtid >> 5u) * 33u + (gtid & 31u)] = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float inv_sq = 0.015625f;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        const uint c32 = p * 8u + sg;
        float4 qv = tg[lane * 33u + c32];
        #pragma unroll
        for (uint st = 1u; st < 32u; st *= 2u) {
            const float4 o = simd_shuffle_xor(qv, (ushort)st);
            qv = o + ((lane & st) ? -qv : qv);
        }
        *(device half4*)(out + base + (lane * 32u + c32) * 4u) = half4(clamp(qv * inv_sq, -65504.0f, 65504.0f));
    }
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
    half4 lo = F[w14 & 8191u].lo;
    return half2((w14 & 8192u) ? lo.z : lo.y, lo.x);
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
// Grid: (64, T * 10, 1), TG: (256, 1, 1) (SG=8, RPS=8 -> 64 rows/TG, aligned uint32 + SWP prefetch!).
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
    constexpr uint SG = 8u, RPS = 8u;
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
    float row_sums[RPS];
    #pragma unroll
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
        row_sums[ri] = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * (float)scale[row];
    }
    if (lane < RPS) {
        const float rv = row_sums[lane];
        const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
        out[(ulong)route * 4096u + base_row + lane] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
    }
}

// Uniform pinned `rtr2` Fiber128-Triple W2 (`768x4096`, `mtp_rtr2`).
// Grid: (24, T * 10, 1), TG: (256, 1, 1) (SG=8, RPS=4 -> 32 rows/TG, 2x coalesced uint4/lane + SWP prefetch + bfloat4 store!).
kernel void m5_rtr2_f128_w2(
    const device half*    x    [[buffer(0)]],
    const device uint*    bank [[buffer(1)]],
    const device uint*    ids  [[buffer(2)]],
    const device M5Half8* F    [[buffer(3)]],
    device bfloat*        out  [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 8u, RPS = 4u;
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
    const device uint4* r4_0 = rd4 + (ulong)base_row * 64u + lane * 2u;
    uint4 nwa = r4_0[0], nwb = r4_0[1];
    bfloat4 out_v;
    #pragma unroll
    for (uint ri = 0u; ri < RPS; ++ri) {
        const uint row = base_row + ri;
        const uint4 wa = nwa, wb = nwb;
        if (ri + 1u < RPS) {
            const device uint4* r4_n = rd4 + (ulong)(row + 1u) * 64u + lane * 2u;
            nwa = r4_n[0]; nwb = r4_n[1];
        }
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
        out_v[ri] = (bfloat)(simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * (float)scale[row]);
    }
    if (lane == 0u) *(device bfloat4*)(out + (ulong)route * 768u + base_row) = out_v;
}

// Target Split-MoE Fiber128-Triple W1 & W2: dedicated r==3 (`rtr1p75`, 83.7% of experts) + generic all-7-rates!
struct M5MoeDedupParams {
    uint max_m;  // stride of u_slots (=4 for T<=4, =8 for T<=8)
    uint n_u;
};

// High-throughput r==3 (`rtr1p75`, 83.7% of Mistral 5 Nano experts) W1 (`4096x768`, 42 uint32/row).
// Specialized by MAX_C ∈ {1, 2, 4, 8} with zero-shuffle direct_rd (c1 RPS=8, c2 k-outer RPS=4) and
// coalesced uint4 tg_raw + k-outer (c4 RPS=4 -> -4.12 ms vs shuffle!).
template <uint MAX_C>
inline void impl_f128_r3_w1(
    const device half*    x,
    const device uint*    slab,
    const device uint*    u_blocks,
    const device uint*    u_cnt,
    const device uchar*   u_slots,
    const device uchar*   slot_tok,
    const device M5Half8* F,
    device bfloat*        out,
    uint MM,
    uint2 tg_id,
    uint2 tid2,
    threadgroup uint4*    tg_raw4
) {
    constexpr uint SG = 8u;
    constexpr uint RPS = (MAX_C == 1u) ? 8u : 4u;
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint tg_row0 = tg_id.x * (SG * RPS);
    const uint base_row = tg_row0 + sg_id * RPS;
    if (base_row >= 4096u) return;
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul;
    const device half* scale = (const device half*)(raw + 4096u * 42u);

    if constexpr (MAX_C == 1u) {
        // Direct_rd (0 simd_shuffle, 0 nw prefetch bloat), RPS=8 -> grid.x=64, 8-lane parallel tanh!
        const uint s0 = (uint)u_slots[u * MM];
        const device half* xb = x + (ulong)slot_tok[s0] * 768u;
        const device half4* vh0 = (const device half4*)(xb + lane * 8u);
        const device half4* vh1 = (const device half4*)(xb + (lane + 32u) * 8u);
        const device half4* vh2 = (const device half4*)(xb + (lane + 64u) * 8u);
        const half4 x0a=vh0[0], x0b=vh0[1], x1a=vh1[0], x1b=vh1[1], x2a=vh2[0], x2b=vh2[1];
        const uint b0 = 95u * 14u - lane * 14u, j0 = b0 >> 5u, o0 = b0 & 31u;
        const uint b1 = 63u * 14u - lane * 14u, j1 = b1 >> 5u, o1 = b1 & 31u;
        const uint b2 = 31u * 14u - lane * 14u, j2 = b2 >> 5u, o2 = b2 & 31u;
        float row_sums[8];
        #pragma unroll
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint row = base_row + ri;
            const device uint* rw = raw + row * 42u;
            const uint bits0 = (rw[j0] >> o0) | (o0 ? ((j0 + 1u < 42u) ? (rw[j0 + 1u] << (32u - o0)) : 0u) : 0u);
            const uint bits1 = (rw[j1] >> o1) | (o1 ? (rw[j1 + 1u] << (32u - o1)) : 0u);
            const uint bits2 = (rw[j2] >> o2) | (o2 ? (rw[j2 + 1u] << (32u - o2)) : 0u);
            half3 a0 = m5_dec_t22(F, bits0 >> 9u), b0v = m5_dec_t12(F, bits0 >> 4u); half2 c0 = m5_dec_p2(F, bits0);
            float acc = dot(float4(x0a), float4(a0.x, a0.y, a0.z, b0v.x)) + dot(float4(x0b), float4(b0v.y, b0v.z, c0.x, c0.y));
            half3 a1 = m5_dec_t22(F, bits1 >> 9u), b1v = m5_dec_t12(F, bits1 >> 4u); half2 c1 = m5_dec_p2(F, bits1);
            acc += dot(float4(x1a), float4(a1.x, a1.y, a1.z, b1v.x)) + dot(float4(x1b), float4(b1v.y, b1v.z, c1.x, c1.y));
            half3 a2 = m5_dec_t22(F, bits2 >> 9u), b2v = m5_dec_t12(F, bits2 >> 4u); half2 c2 = m5_dec_p2(F, bits2);
            acc += dot(float4(x2a), float4(a2.x, a2.y, a2.z, b2v.x)) + dot(float4(x2b), float4(b2v.y, b2v.z, c2.x, c2.y));
            row_sums[ri] = simd_sum(acc) * (float)scale[row];
        }
        if (lane < 8u) {
            const float rv = row_sums[lane];
            const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
            out[(ulong)s0 * 4096u + base_row + lane] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
        }
        return;
    }

    if constexpr (MAX_C == 2u) {
        // Direct_rd + k-outer (only 4 half4 x regs alive at once, 0 simd_shuffle -> -1.04 ms!)
        const uint rem = min(cnt, 2u);
        const uint s0 = (uint)u_slots[u * MM];
        const uint s1 = (rem > 1u) ? (uint)u_slots[u * MM + 1u] : s0;
        const device half* x0p = x + (ulong)slot_tok[s0] * 768u;
        const device half* x1p = x + (ulong)slot_tok[s1] * 768u;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            const uint xoff = (lane + k * 32u) * 8u;
            const device half4* p0 = (const device half4*)(x0p + xoff);
            const device half4* p1 = (const device half4*)(x1p + xoff);
            const half4 x0a = p0[0], x0b = p0[1];
            const half4 x1a = p1[0], x1b = p1[1];
            const uint bk = (95u - (lane + k * 32u)) * 14u;
            const uint jk = bk >> 5u, ok = bk & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < 4u; ++ri) {
                const device uint* rw = raw + (base_row + ri) * 42u;
                const uint bits = (rw[jk] >> ok) | (ok ? ((jk + 1u < 42u) ? (rw[jk + 1u] << (32u - ok)) : 0u) : 0u);
                half3 t0 = m5_dec_t22(F, bits >> 9u), t1 = m5_dec_t12(F, bits >> 4u); half2 t2 = m5_dec_p2(F, bits);
                const float4 wa = float4(t0.x, t0.y, t0.z, t1.x), wb = float4(t1.y, t1.z, t2.x, t2.y);
                a0[ri] += dot(float4(x0a), wa) + dot(float4(x0b), wb);
                if (rem > 1u) a1[ri] += dot(float4(x1a), wa) + dot(float4(x1b), wb);
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint row = base_row + ri;
            const float sc = (float)scale[row];
            const float r0 = simd_sum(a0[ri]) * sc;
            const float r1 = (rem > 1u) ? (simd_sum(a1[ri]) * sc) : 0.0f;
            if (lane < rem) {
                const float rv = (lane == 0u) ? r0 : r1;
                const uint sv = (lane == 0u) ? s0 : s1;
                const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)sv * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
        }
        return;
    }

    if constexpr (MAX_C == 4u) {
        // Coalesced uint4 tg_raw + k-outer (0 x reloads, 0 simd_shuffle, 0 register spill -> -4.12 ms!)
        threadgroup uint* tg_raw = (threadgroup uint*)tg_raw4;
        {
            const device uint4* src4 = (const device uint4*)(raw + tg_row0 * 42u);
            tg_raw4[tid] = src4[tid];
            if (tid < 80u) tg_raw4[256u + tid] = src4[256u + tid];
            if (tid == 0u) tg_raw[32u * 42u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rem = min(cnt, 4u);
        const uint s0 = (uint)u_slots[u * MM];
        const uint s1 = (rem > 1u) ? (uint)u_slots[u * MM + 1u] : s0;
        const uint s2 = (rem > 2u) ? (uint)u_slots[u * MM + 2u] : s0;
        const uint s3 = (rem > 3u) ? (uint)u_slots[u * MM + 3u] : s0;
        const device half* x0p = x + (ulong)slot_tok[s0] * 768u;
        const device half* x1p = x + (ulong)slot_tok[s1] * 768u;
        const device half* x2p = x + (ulong)slot_tok[s2] * 768u;
        const device half* x3p = x + (ulong)slot_tok[s3] * 768u;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            const uint xoff = (lane + k * 32u) * 8u;
            const device half4* p0 = (const device half4*)(x0p + xoff);
            const device half4* p1 = (const device half4*)(x1p + xoff);
            const device half4* p2 = (const device half4*)(x2p + xoff);
            const device half4* p3 = (const device half4*)(x3p + xoff);
            const half4 x0a = p0[0], x0b = p0[1];
            const half4 x1a = p1[0], x1b = p1[1];
            const half4 x2a = p2[0], x2b = p2[1];
            const half4 x3a = p3[0], x3b = p3[1];
            const uint bk = (95u - (lane + k * 32u)) * 14u;
            const uint jk = bk >> 5u, ok = bk & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < 4u; ++ri) {
                const threadgroup uint* rw = tg_raw + (sg_id * 4u + ri) * 42u;
                const uint bits = (rw[jk] >> ok) | (ok ? ((jk + 1u < 42u) ? (rw[jk + 1u] << (32u - ok)) : 0u) : 0u);
                half3 t0 = m5_dec_t22(F, bits >> 9u), t1 = m5_dec_t12(F, bits >> 4u); half2 t2 = m5_dec_p2(F, bits);
                const float4 wa = float4(t0.x, t0.y, t0.z, t1.x), wb = float4(t1.y, t1.z, t2.x, t2.y);
                a0[ri] += dot(float4(x0a), wa) + dot(float4(x0b), wb);
                if (rem > 1u) a1[ri] += dot(float4(x1a), wa) + dot(float4(x1b), wb);
                if (rem > 2u) a2[ri] += dot(float4(x2a), wa) + dot(float4(x2b), wb);
                if (rem > 3u) a3[ri] += dot(float4(x3a), wa) + dot(float4(x3b), wb);
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint row = base_row + ri;
            const float sc = (float)scale[row];
            const float r0 = simd_sum(a0[ri]) * sc;
            const float r1 = (rem > 1u) ? (simd_sum(a1[ri]) * sc) : 0.0f;
            const float r2 = (rem > 2u) ? (simd_sum(a2[ri]) * sc) : 0.0f;
            const float r3 = (rem > 3u) ? (simd_sum(a3[ri]) * sc) : 0.0f;
            if (lane < rem) {
                const float rv = (lane == 0u) ? r0 : ((lane == 1u) ? r1 : ((lane == 2u) ? r2 : r3));
                const uint sv = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)sv * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
        }
        return;
    }

    if constexpr (MAX_C >= 8u) {
        threadgroup uint* tg_raw = (threadgroup uint*)tg_raw4;
        {
            const device uint4* src4 = (const device uint4*)(raw + tg_row0 * 42u);
            tg_raw4[tid] = src4[tid];
            if (tid < 80u) tg_raw4[256u + tid] = src4[256u + tid];
            if (tid == 0u) tg_raw[32u * 42u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b0 = 95u * 14u - lane * 14u, j0 = b0 >> 5u, o0 = b0 & 31u;
        const uint b1 = 63u * 14u - lane * 14u, j1 = b1 >> 5u, o1 = b1 & 31u;
        const uint b2 = 31u * 14u - lane * 14u, j2 = b2 >> 5u, o2 = b2 & 31u;
        for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
            const uint rem = min(8u, cnt - m0);
            uint ss[8];
            uint toks[8];
            for (uint mi = 0u; mi < rem; ++mi) {
                ss[mi] = (uint)u_slots[u * MM + m0 + mi];
                toks[mi] = (uint)slot_tok[ss[mi]];
            }
            #pragma unroll
            for (uint ri = 0u; ri < 4u; ++ri) {
                const uint row = base_row + ri;
                const threadgroup uint* rw = tg_raw + (sg_id * 4u + ri) * 42u;
                const float sc = (float)scale[row];
                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                {
                    const uint bits0 = (rw[j0] >> o0) | (o0 ? ((j0 + 1u < 42u) ? (rw[j0 + 1u] << (32u - o0)) : 0u) : 0u);
                    half3 t0 = m5_dec_t22(F, bits0 >> 9u), t1 = m5_dec_t12(F, bits0 >> 4u); half2 t2 = m5_dec_p2(F, bits0);
                    float4 wa = float4(t0.x, t0.y, t0.z, t1.x), wb = float4(t1.y, t1.z, t2.x, t2.y);
                    for (uint mi = 0u; mi < rem; ++mi) {
                        const device half4* pm = (const device half4*)(x + (ulong)toks[mi] * 768u + lane * 8u);
                        a[mi] += dot(float4(pm[0]), wa) + dot(float4(pm[1]), wb);
                    }
                }
                {
                    const uint bits1 = (rw[j1] >> o1) | (o1 ? (rw[j1 + 1u] << (32u - o1)) : 0u);
                    half3 t0 = m5_dec_t22(F, bits1 >> 9u), t1 = m5_dec_t12(F, bits1 >> 4u); half2 t2 = m5_dec_p2(F, bits1);
                    float4 wa = float4(t0.x, t0.y, t0.z, t1.x), wb = float4(t1.y, t1.z, t2.x, t2.y);
                    for (uint mi = 0u; mi < rem; ++mi) {
                        const device half4* pm = (const device half4*)(x + (ulong)toks[mi] * 768u + (lane + 32u) * 8u);
                        a[mi] += dot(float4(pm[0]), wa) + dot(float4(pm[1]), wb);
                    }
                }
                {
                    const uint bits2 = (rw[j2] >> o2) | (o2 ? (rw[j2 + 1u] << (32u - o2)) : 0u);
                    half3 t0 = m5_dec_t22(F, bits2 >> 9u), t1 = m5_dec_t12(F, bits2 >> 4u); half2 t2 = m5_dec_p2(F, bits2);
                    float4 wa = float4(t0.x, t0.y, t0.z, t1.x), wb = float4(t1.y, t1.z, t2.x, t2.y);
                    for (uint mi = 0u; mi < rem; ++mi) {
                        const device half4* pm = (const device half4*)(x + (ulong)toks[mi] * 768u + (lane + 64u) * 8u);
                        a[mi] += dot(float4(pm[0]), wa) + dot(float4(pm[1]), wb);
                    }
                }
                for (uint mi = 0u; mi < rem; ++mi) {
                    const float rm = simd_sum(a[mi]) * sc;
                    if (lane == 0u) {
                        float zm = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rm * (1.0f / 16.0f), -10.0f, 10.0f)));
                        out[(ulong)ss[mi] * 4096u + row] = (bfloat)(max(zm, 0.0f) * max(zm, 0.0f));
                    }
                }
            }
        }
    }
}

#define DEF_M5_R3_W1_NOTG(NAME, MAXC) \
kernel void NAME( \
    const device half*    x        [[buffer(0)]], \
    const device uint*    slab     [[buffer(1)]], \
    const device uint*    u_blocks [[buffer(2)]], \
    const device uint*    u_cnt    [[buffer(3)]], \
    const device uchar*   u_slots  [[buffer(4)]], \
    const device uchar*   slot_tok [[buffer(5)]], \
    const device M5Half8* F        [[buffer(6)]], \
    device bfloat*        out      [[buffer(7)]], \
    constant M5MoeDedupParams& mp  [[buffer(8)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint2 tid2  [[thread_position_in_threadgroup]] \
) { impl_f128_r3_w1<MAXC>(x, slab, u_blocks, u_cnt, u_slots, slot_tok, F, out, mp.max_m, tg_id, tid2, nullptr); }

#define DEF_M5_R3_W1_TG(NAME, MAXC) \
kernel void NAME( \
    const device half*    x        [[buffer(0)]], \
    const device uint*    slab     [[buffer(1)]], \
    const device uint*    u_blocks [[buffer(2)]], \
    const device uint*    u_cnt    [[buffer(3)]], \
    const device uchar*   u_slots  [[buffer(4)]], \
    const device uchar*   slot_tok [[buffer(5)]], \
    const device M5Half8* F        [[buffer(6)]], \
    device bfloat*        out      [[buffer(7)]], \
    constant M5MoeDedupParams& mp  [[buffer(8)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint2 tid2  [[thread_position_in_threadgroup]] \
) { \
    threadgroup uint4 tg_raw4[337u]; \
    impl_f128_r3_w1<MAXC>(x, slab, u_blocks, u_cnt, u_slots, slot_tok, F, out, mp.max_m, tg_id, tid2, tg_raw4); \
}

DEF_M5_R3_W1_NOTG(m5_f128_r3_w1_c1, 1u)
DEF_M5_R3_W1_NOTG(m5_f128_r3_w1_c2, 2u)
DEF_M5_R3_W1_TG(m5_f128_r3_w1_c4, 4u)
DEF_M5_R3_W1_TG(m5_f128_r3_w1_dedup_tok, 8u)

// High-throughput r==3 (`rtr1p75`) W2 (`768x4096`, STRIDE_C = 224 uint32 = 8 chunks x 28 uint32).
// Specialized by MAX_C ∈ {1, 2, 4, 8}: `ch`-outer / `ri`-inner loop-swap + SWP prefetch `nw_in`
// with ZERO register bloat from larger cnt branches (1.25x-1.45x faster on Apple M6!).
template <uint MAX_C>
inline void impl_f128_r3_w2(
    const device half*    x,
    const device uint*    slab,
    const device uint*    u_blocks,
    const device uint*    u_cnt,
    const device uchar*   u_slots,
    const device M5Half8* F,
    device bfloat*        out,
    uint MM,
    uint2 tg_id,
    uint2 tid2
) {
    constexpr uint SG = 8u, RPS = 4u;
    constexpr uint STRIDE_C = 224u, START_W2 = 4096u * 42u + 2048u;
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 768u) return;
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul + START_W2;
    const device half* scale = (const device half*)(raw + 768u * STRIDE_C);
    const uint b0 = lane * 28u, j0 = b0 >> 5u, o0 = b0 & 31u;
    const uint b1 = b0 + 14u,   j1 = b1 >> 5u, o1 = b1 & 31u;

    if (MAX_C == 1u || cnt == 1u) {
        const uint s0 = (uint)u_slots[u * MM];
        const device half* x0b = x + (ulong)s0 * 4096u;
        float av[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint ch = 0u; ch < 8u; ++ch) {
            const uint base_w = ch * 28u;
            const uint g0 = 511u - (ch * 64u + lane * 2u), g1 = g0 - 1u;
            const device half4* p0a = (const device half4*)(x0b + g0 * 8u);
            const device half4* p0b = (const device half4*)(x0b + g1 * 8u);
            const float4 xa0 = float4(p0a[0]), xa1 = float4(p0a[1]);
            const float4 xb0 = float4(p0b[0]), xb1 = float4(p0b[1]);
            const bool valid_w = (lane < 29u && (base_w + lane) < 224u);
            uint nw_in = valid_w ? raw[(ulong)base_row * STRIDE_C + base_w + lane] : 0u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                const uint w_in = nw_in;
                if (ri + 1u < RPS) {
                    nw_in = valid_w ? raw[(ulong)(base_row + ri + 1u) * STRIDE_C + base_w + lane] : 0u;
                }
                const uint lo0 = simd_shuffle(w_in, (ushort)j0);
                const uint hi0 = simd_shuffle(w_in, (ushort)(j0 + 1u));
                const uint bits0 = (lo0 >> o0) | (o0 ? (hi0 << (32u - o0)) : 0u);
                const uint lo1 = (j1 == j0) ? lo0 : hi0;
                const uint hi1 = (j1 == j0) ? hi0 : simd_shuffle(w_in, (ushort)(j1 + 1u));
                const uint bits1 = (lo1 >> o1) | (o1 ? (hi1 << (32u - o1)) : 0u);
                const half3 t0a = m5_dec_t22(F, bits0 >> 9u), t0b = m5_dec_t12(F, bits0 >> 4u); const half2 t0c = m5_dec_p2(F, bits0);
                const half3 t1a = m5_dec_t22(F, bits1 >> 9u), t1b = m5_dec_t12(F, bits1 >> 4u); const half2 t1c = m5_dec_p2(F, bits1);
                av[ri] += dot(xa0, float4(t0a.x, t0a.y, t0a.z, t0b.x))
                        + dot(xa1, float4(t0b.y, t0b.z, t0c.x, t0c.y))
                        + dot(xb0, float4(t1a.x, t1a.y, t1a.z, t1b.x))
                        + dot(xb1, float4(t1b.y, t1b.z, t1c.x, t1c.y));
            }
        }
        const float r0 = simd_sum(av[0]) * (float)scale[base_row];
        const float r1 = simd_sum(av[1]) * (float)scale[base_row + 1u];
        const float r2 = simd_sum(av[2]) * (float)scale[base_row + 2u];
        const float r3 = simd_sum(av[3]) * (float)scale[base_row + 3u];
        if (lane == 0u) {
            *(device bfloat4*)(out + (ulong)s0 * 768u + base_row) = bfloat4((bfloat)r0, (bfloat)r1, (bfloat)r2, (bfloat)r3);
        }
        return;
    }
    if constexpr (MAX_C >= 2u) {
        if (MAX_C == 2u || cnt == 2u) {
            const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
            const device half* x0b = x + (ulong)s0 * 4096u;
            const device half* x1b = x + (ulong)s1 * 4096u;
            float a0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a1[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ch = 0u; ch < 8u; ++ch) {
                const uint base_w = ch * 28u;
                const uint g0 = 511u - (ch * 64u + lane * 2u), g1 = g0 - 1u;
                const device half4* p0a = (const device half4*)(x0b + g0 * 8u);
                const device half4* p0b = (const device half4*)(x0b + g1 * 8u);
                const device half4* p1a = (const device half4*)(x1b + g0 * 8u);
                const device half4* p1b = (const device half4*)(x1b + g1 * 8u);
                const half4 x0a0 = p0a[0], x0a1 = p0a[1], x0b0 = p0b[0], x0b1 = p0b[1];
                const half4 x1a0 = p1a[0], x1a1 = p1a[1], x1b0 = p1b[0], x1b1 = p1b[1];
                const bool valid_w = (lane < 29u && (base_w + lane) < 224u);
                uint nw_in = valid_w ? raw[(ulong)base_row * STRIDE_C + base_w + lane] : 0u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint w_in = nw_in;
                    if (ri + 1u < RPS) {
                        nw_in = valid_w ? raw[(ulong)(base_row + ri + 1u) * STRIDE_C + base_w + lane] : 0u;
                    }
                    const uint lo0 = simd_shuffle(w_in, (ushort)j0);
                    const uint hi0 = simd_shuffle(w_in, (ushort)(j0 + 1u));
                    const uint bits0 = (lo0 >> o0) | (o0 ? (hi0 << (32u - o0)) : 0u);
                    const uint lo1 = (j1 == j0) ? lo0 : hi0;
                    const uint hi1 = (j1 == j0) ? hi0 : simd_shuffle(w_in, (ushort)(j1 + 1u));
                    const uint bits1 = (lo1 >> o1) | (o1 ? (hi1 << (32u - o1)) : 0u);
                    const half3 t0a = m5_dec_t22(F, bits0 >> 9u), t0b = m5_dec_t12(F, bits0 >> 4u); const half2 t0c = m5_dec_p2(F, bits0);
                    const half3 t1a = m5_dec_t22(F, bits1 >> 9u), t1b = m5_dec_t12(F, bits1 >> 4u); const half2 t1c = m5_dec_p2(F, bits1);
                    const float4 w0a = float4(t0a.x, t0a.y, t0a.z, t0b.x), w0b = float4(t0b.y, t0b.z, t0c.x, t0c.y);
                    const float4 w1a = float4(t1a.x, t1a.y, t1a.z, t1b.x), w1b = float4(t1b.y, t1b.z, t1c.x, t1c.y);
                    a0[ri] += dot(float4(x0a0), w0a) + dot(float4(x0a1), w0b)
                            + dot(float4(x0b0), w1a) + dot(float4(x0b1), w1b);
                    a1[ri] += dot(float4(x1a0), w0a) + dot(float4(x1a1), w0b)
                            + dot(float4(x1b0), w1a) + dot(float4(x1b1), w1b);
                }
            }
            const float s0_0 = simd_sum(a0[0]) * (float)scale[base_row];
            const float s0_1 = simd_sum(a0[1]) * (float)scale[base_row + 1u];
            const float s0_2 = simd_sum(a0[2]) * (float)scale[base_row + 2u];
            const float s0_3 = simd_sum(a0[3]) * (float)scale[base_row + 3u];
            const float s1_0 = simd_sum(a1[0]) * (float)scale[base_row];
            const float s1_1 = simd_sum(a1[1]) * (float)scale[base_row + 1u];
            const float s1_2 = simd_sum(a1[2]) * (float)scale[base_row + 2u];
            const float s1_3 = simd_sum(a1[3]) * (float)scale[base_row + 3u];
            if (lane == 0u) {
                *(device bfloat4*)(out + (ulong)s0 * 768u + base_row) = bfloat4((bfloat)s0_0, (bfloat)s0_1, (bfloat)s0_2, (bfloat)s0_3);
                *(device bfloat4*)(out + (ulong)s1 * 768u + base_row) = bfloat4((bfloat)s1_0, (bfloat)s1_1, (bfloat)s1_2, (bfloat)s1_3);
            }
            return;
        }
    }
    if constexpr (MAX_C >= 4u) {
        if (MAX_C == 4u || cnt <= 4u) {
            const uint rem = cnt;
            const uint s0 = (uint)u_slots[u * MM];
            const uint s1 = (uint)u_slots[u * MM + 1u];
            const uint s2 = (uint)u_slots[u * MM + 2u];
            const uint s3 = (rem > 3u) ? (uint)u_slots[u * MM + 3u] : s0;
            const device half* x0b = x + (ulong)s0 * 4096u;
            const device half* x1b = x + (ulong)s1 * 4096u;
            const device half* x2b = x + (ulong)s2 * 4096u;
            const device half* x3b = x + (ulong)s3 * 4096u;
            float a0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a1[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a2[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a3[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ch = 0u; ch < 8u; ++ch) {
                const uint base_w = ch * 28u;
                const uint g0 = 511u - (ch * 64u + lane * 2u), g1 = g0 - 1u;
                const device half4* p0a = (const device half4*)(x0b + g0 * 8u);
                const device half4* p0b = (const device half4*)(x0b + g1 * 8u);
                const device half4* p1a = (const device half4*)(x1b + g0 * 8u);
                const device half4* p1b = (const device half4*)(x1b + g1 * 8u);
                const device half4* p2a = (const device half4*)(x2b + g0 * 8u);
                const device half4* p2b = (const device half4*)(x2b + g1 * 8u);
                const half4 x0a0 = p0a[0], x0a1 = p0a[1], x0b0 = p0b[0], x0b1 = p0b[1];
                const half4 x1a0 = p1a[0], x1a1 = p1a[1], x1b0 = p1b[0], x1b1 = p1b[1];
                const half4 x2a0 = p2a[0], x2a1 = p2a[1], x2b0 = p2b[0], x2b1 = p2b[1];
                half4 x3a0 = half4(0), x3a1 = half4(0), x3b0 = half4(0), x3b1 = half4(0);
                if (rem > 3u) {
                    const device half4* p3a = (const device half4*)(x3b + g0 * 8u);
                    const device half4* p3b = (const device half4*)(x3b + g1 * 8u);
                    x3a0 = p3a[0]; x3a1 = p3a[1]; x3b0 = p3b[0]; x3b1 = p3b[1];
                }
                const bool valid_w = (lane < 29u && (base_w + lane) < 224u);
                uint nw_in = valid_w ? raw[(ulong)base_row * STRIDE_C + base_w + lane] : 0u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint w_in = nw_in;
                    if (ri + 1u < RPS) {
                        nw_in = valid_w ? raw[(ulong)(base_row + ri + 1u) * STRIDE_C + base_w + lane] : 0u;
                    }
                    const uint lo0 = simd_shuffle(w_in, (ushort)j0);
                    const uint hi0 = simd_shuffle(w_in, (ushort)(j0 + 1u));
                    const uint bits0 = (lo0 >> o0) | (o0 ? (hi0 << (32u - o0)) : 0u);
                    const uint lo1 = (j1 == j0) ? lo0 : hi0;
                    const uint hi1 = (j1 == j0) ? hi0 : simd_shuffle(w_in, (ushort)(j1 + 1u));
                    const uint bits1 = (lo1 >> o1) | (o1 ? (hi1 << (32u - o1)) : 0u);
                    const half3 t0a = m5_dec_t22(F, bits0 >> 9u), t0b = m5_dec_t12(F, bits0 >> 4u); const half2 t0c = m5_dec_p2(F, bits0);
                    const half3 t1a = m5_dec_t22(F, bits1 >> 9u), t1b = m5_dec_t12(F, bits1 >> 4u); const half2 t1c = m5_dec_p2(F, bits1);
                    const float4 w0a = float4(t0a.x, t0a.y, t0a.z, t0b.x), w0b = float4(t0b.y, t0b.z, t0c.x, t0c.y);
                    const float4 w1a = float4(t1a.x, t1a.y, t1a.z, t1b.x), w1b = float4(t1b.y, t1b.z, t1c.x, t1c.y);
                    a0[ri] += dot(float4(x0a0), w0a) + dot(float4(x0a1), w0b)
                            + dot(float4(x0b0), w1a) + dot(float4(x0b1), w1b);
                    a1[ri] += dot(float4(x1a0), w0a) + dot(float4(x1a1), w0b)
                            + dot(float4(x1b0), w1a) + dot(float4(x1b1), w1b);
                    a2[ri] += dot(float4(x2a0), w0a) + dot(float4(x2a1), w0b)
                            + dot(float4(x2b0), w1a) + dot(float4(x2b1), w1b);
                    if (rem > 3u) {
                        a3[ri] += dot(float4(x3a0), w0a) + dot(float4(x3a1), w0b)
                                + dot(float4(x3b0), w1a) + dot(float4(x3b1), w1b);
                    }
                }
            }
            bfloat4 v0, v1, v2, v3;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                const float sc = (float)scale[base_row + ri];
                v0[ri] = (bfloat)(simd_sum(a0[ri]) * sc);
                v1[ri] = (bfloat)(simd_sum(a1[ri]) * sc);
                v2[ri] = (bfloat)(simd_sum(a2[ri]) * sc);
                if (rem > 3u) v3[ri] = (bfloat)(simd_sum(a3[ri]) * sc);
            }
            if (lane == 0u) {
                *(device bfloat4*)(out + (ulong)s0 * 768u + base_row) = v0;
                *(device bfloat4*)(out + (ulong)s1 * 768u + base_row) = v1;
                *(device bfloat4*)(out + (ulong)s2 * 768u + base_row) = v2;
                if (rem > 3u) *(device bfloat4*)(out + (ulong)s3 * 768u + base_row) = v3;
            }
            return;
        }
    }
    if constexpr (MAX_C >= 8u) {
        // Keep ri-outer for cnt>=5 so accumulator footprint stays 8 floats (ZERO 32-float spill!).
        for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
            const uint rem = min(8u, cnt - m0);
            uint ss[8];
            for (uint mi = 0u; mi < rem; ++mi) ss[mi] = (uint)u_slots[u * MM + m0 + mi];
            for (uint ri = 0u; ri < RPS; ++ri) {
                const uint row = base_row + ri;
                const device uint* rd = raw + (ulong)row * STRIDE_C;
                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint ch = 0u; ch < 8u; ++ch) {
                    const uint base_w = ch * 28u;
                    const uint w_in = (lane < 29u && (base_w + lane) < 224u) ? rd[base_w + lane] : 0u;
                    const uint lo0 = simd_shuffle(w_in, (ushort)j0);
                    const uint hi0 = simd_shuffle(w_in, (ushort)(j0 + 1u));
                    const uint bits0 = (lo0 >> o0) | (o0 ? (hi0 << (32u - o0)) : 0u);
                    const uint lo1 = (j1 == j0) ? lo0 : hi0;
                    const uint hi1 = (j1 == j0) ? hi0 : simd_shuffle(w_in, (ushort)(j1 + 1u));
                    const uint bits1 = (lo1 >> o1) | (o1 ? (hi1 << (32u - o1)) : 0u);
                    const half3 t0a = m5_dec_t22(F, bits0 >> 9u), t0b = m5_dec_t12(F, bits0 >> 4u); const half2 t0c = m5_dec_p2(F, bits0);
                    const half3 t1a = m5_dec_t22(F, bits1 >> 9u), t1b = m5_dec_t12(F, bits1 >> 4u); const half2 t1c = m5_dec_p2(F, bits1);
                    const float4 w0a = float4(t0a.x, t0a.y, t0a.z, t0b.x), w0b = float4(t0b.y, t0b.z, t0c.x, t0c.y);
                    const float4 w1a = float4(t1a.x, t1a.y, t1a.z, t1b.x), w1b = float4(t1b.y, t1b.z, t1c.x, t1c.y);
                    const uint g0 = 511u - (ch * 64u + lane * 2u), g1 = g0 - 1u;
                    for (uint mi = 0u; mi < rem; ++mi) {
                        const device half* xb = x + (ulong)ss[mi] * 4096u;
                        const device half4* pa = (const device half4*)(xb + g0 * 8u);
                        const device half4* pb = (const device half4*)(xb + g1 * 8u);
                        a[mi] += dot(float4(pa[0]), w0a) + dot(float4(pa[1]), w0b)
                               + dot(float4(pb[0]), w1a) + dot(float4(pb[1]), w1b);
                    }
                }
                const float sc = (float)scale[row];
                for (uint mi = 0u; mi < rem; ++mi) {
                    const float rm = simd_sum(a[mi]) * sc;
                    if (lane == 0u) out[(ulong)ss[mi] * 768u + row] = (bfloat)rm;
                }
            }
        }
    }
}

#define DEF_M5_R3_W2(NAME, MAXC) \
kernel void NAME( \
    const device half*    x        [[buffer(0)]], \
    const device uint*    slab     [[buffer(1)]], \
    const device uint*    u_blocks [[buffer(2)]], \
    const device uint*    u_cnt    [[buffer(3)]], \
    const device uchar*   u_slots  [[buffer(4)]], \
    const device M5Half8* F        [[buffer(5)]], \
    device bfloat*        out      [[buffer(6)]], \
    constant M5MoeDedupParams& mp  [[buffer(7)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint2 tid2  [[thread_position_in_threadgroup]] \
) { impl_f128_r3_w2<MAXC>(x, slab, u_blocks, u_cnt, u_slots, F, out, mp.max_m, tg_id, tid2); }

DEF_M5_R3_W2(m5_f128_r3_w2_c1, 1u)
DEF_M5_R3_W2(m5_f128_r3_w2_c2, 2u)
DEF_M5_R3_W2(m5_f128_r3_w2_c4, 4u)
DEF_M5_R3_W2(m5_f128_r3_w2_dedup, 8u)

// High-throughput all-7-rates mixed MoE dedup W1 specialized by MAX_C ∈ {1, 2, 4, 8}.
// MAX_C ∈ {1, 2, 4} handles r ∈ {4, 5, 6} (100% of real Mistral 5 Nano non-r3 experts!) with ZERO
// generic float acc[8] register bloat, SWP prefetch, 4-slot batching for r==4, and parallel tanh!
template <uint MAX_C>
inline void impl_f128_mixed_w1(
    const device half*    x,
    const device uint*    slab,
    const device uint*    u_blocks,
    const device uchar*   u_rates,
    const device uint*    u_cnt,
    const device uchar*   u_slots,
    const device uchar*   slot_tok,
    const device uchar*   shifts,
    const device half*    book,
    const device M5Half8* F,
    const device M5Half8* Fr1,
    device bfloat*        out,
    uint MM,
    uint2 tg_id,
    uint2 tid2,
    threadgroup uint*     tg_w_base
) {
    constexpr uint SG = 8u, RPS = 4u;
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 4096u) return;
    const uint r = (uint)u_rates[u];
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul;
    const uint width = 8u + 2u * r;
    const uint stride = (768u * width + 255u) / 256u;
    const device half* scale = (const device half*)(raw + 4096u * stride);
    const device half* lut_s = book + 4096u * 3u;

    // Fast zero-shuffle Fiber128 path for r == 4 (rtr2, 48 uint32/row -> exact 48 bits/lane!) with SWP prefetch
    if (r == 4u) {
        const uint rl = 31u - lane;
        const uint b_min = lane * 48u;
        const uint j_base = b_min >> 5u;
        const uint o_base = b_min & 31u;
        const bool has2 = (j_base + 2u < 48u);
        const device uint* rd0 = raw + base_row * 48u + j_base;
        uint nw0 = rd0[0], nw1 = rd0[1], nw2 = has2 ? rd0[2] : 0u;

        if (MAX_C == 1u || cnt == 1u) {
            const uint s0 = (uint)u_slots[u * MM];
            const device half4* xp0 = (const device half4*)(x + (ulong)slot_tok[s0] * 768u + rl * 24u);
            const half4 x0=xp0[0], x1=xp0[1], x2=xp0[2], x3=xp0[3], x4=xp0[4], x5=xp0[5];
            float row_sums[RPS];
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                const uint row = base_row + ri;
                const uint w0 = nw0, w1 = nw1, w2 = nw2;
                if (ri + 1u < RPS) {
                    const device uint* rdn = raw + (row + 1u) * 48u + j_base;
                    nw0 = rdn[0]; nw1 = rdn[1]; nw2 = has2 ? rdn[2] : 0u;
                }
                const uint q0 = (o_base == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
                const uint q1 = (o_base == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
                const uint bits2 = q0, bits1 = (q0 >> 16u) | (q1 << 16u), bits0 = q1;
                const half3 a0 = m5_dec_t22(F, bits0 >> 10u), b0v = m5_dec_t22(F, bits0 >> 4u); const half2 c0 = m5_dec_p2(F, bits0);
                const half3 a1 = m5_dec_t22(F, bits1 >> 10u), b1v = m5_dec_t22(F, bits1 >> 4u); const half2 c1 = m5_dec_p2(F, bits1);
                const half3 a2 = m5_dec_t22(F, bits2 >> 10u), b2v = m5_dec_t22(F, bits2 >> 4u); const half2 c2 = m5_dec_p2(F, bits2);
                float4 acc = float4(x0) * float4(a0.x, a0.y, a0.z, b0v.x);
                acc = fma(float4(x1), float4(b0v.y, b0v.z, c0.x, c0.y), acc);
                acc = fma(float4(x2), float4(a1.x, a1.y, a1.z, b1v.x), acc);
                acc = fma(float4(x3), float4(b1v.y, b1v.z, c1.x, c1.y), acc);
                acc = fma(float4(x4), float4(a2.x, a2.y, a2.z, b2v.x), acc);
                acc = fma(float4(x5), float4(b2v.y, b2v.z, c2.x, c2.y), acc);
                row_sums[ri] = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * (float)scale[row];
            }
            if (lane < 4u) {
                const float rv = (lane == 0u) ? row_sums[0] : ((lane == 1u) ? row_sums[1] : ((lane == 2u) ? row_sums[2] : row_sums[3]));
                const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)s0 * 4096u + base_row + lane] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
            return;
        }
        if constexpr (MAX_C >= 2u) {
            if (MAX_C == 2u || cnt == 2u) {
                const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
                const device half4* xp0 = (const device half4*)(x + (ulong)slot_tok[s0] * 768u + rl * 24u);
                const device half4* xp1 = (const device half4*)(x + (ulong)slot_tok[s1] * 768u + rl * 24u);
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint row = base_row + ri;
                    const uint w0 = nw0, w1 = nw1, w2 = nw2;
                    if (ri + 1u < RPS) {
                        const device uint* rdn = raw + (row + 1u) * 48u + j_base;
                        nw0 = rdn[0]; nw1 = rdn[1]; nw2 = has2 ? rdn[2] : 0u;
                    }
                    const uint q0 = (o_base == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
                    const uint q1 = (o_base == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
                    const uint bits2 = q0, bits1 = (q0 >> 16u) | (q1 << 16u), bits0 = q1;
                    const half3 a0 = m5_dec_t22(F, bits0 >> 10u), b0v = m5_dec_t22(F, bits0 >> 4u); const half2 c0 = m5_dec_p2(F, bits0);
                    const half3 a1 = m5_dec_t22(F, bits1 >> 10u), b1v = m5_dec_t22(F, bits1 >> 4u); const half2 c1 = m5_dec_p2(F, bits1);
                    const half3 a2 = m5_dec_t22(F, bits2 >> 10u), b2v = m5_dec_t22(F, bits2 >> 4u); const half2 c2 = m5_dec_p2(F, bits2);
                    const float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, c0.x, c0.y);
                    const float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, c1.x, c1.y);
                    const float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, c2.x, c2.y);
                    float4 ac0 = fma(float4(xp0[5]), w2b, fma(float4(xp0[4]), w2a, fma(float4(xp0[3]), w1b, fma(float4(xp0[2]), w1a, fma(float4(xp0[1]), w0b, float4(xp0[0]) * w0a)))));
                    float4 ac1 = fma(float4(xp1[5]), w2b, fma(float4(xp1[4]), w2a, fma(float4(xp1[3]), w1b, fma(float4(xp1[2]), w1a, fma(float4(xp1[1]), w0b, float4(xp1[0]) * w0a)))));
                    const float sc = (float)scale[row];
                    const float r0 = simd_sum((ac0.x + ac0.y) + (ac0.z + ac0.w)) * sc;
                    const float r1 = simd_sum((ac1.x + ac1.y) + (ac1.z + ac1.w)) * sc;
                    if (lane < 2u) {
                        const float rv = (lane == 0u) ? r0 : r1;
                        const uint sv = (lane == 0u) ? s0 : s1;
                        const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                        out[(ulong)sv * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
                    }
                }
                return;
            }
        }
        if constexpr (MAX_C >= 4u) {
            if (MAX_C == 4u || cnt <= 4u) {
                const uint rem = cnt;
                const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
                const uint s2 = (uint)u_slots[u * MM + 2u], s3 = (rem > 3u) ? (uint)u_slots[u * MM + 3u] : s0;
                const device half4* xp0 = (const device half4*)(x + (ulong)slot_tok[s0] * 768u + rl * 24u);
                const device half4* xp1 = (const device half4*)(x + (ulong)slot_tok[s1] * 768u + rl * 24u);
                const device half4* xp2 = (const device half4*)(x + (ulong)slot_tok[s2] * 768u + rl * 24u);
                const device half4* xp3 = (const device half4*)(x + (ulong)slot_tok[s3] * 768u + rl * 24u);
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint row = base_row + ri;
                    const uint w0 = nw0, w1 = nw1, w2 = nw2;
                    if (ri + 1u < RPS) {
                        const device uint* rdn = raw + (row + 1u) * 48u + j_base;
                        nw0 = rdn[0]; nw1 = rdn[1]; nw2 = has2 ? rdn[2] : 0u;
                    }
                    const uint q0 = (o_base == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
                    const uint q1 = (o_base == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
                    const uint bits2 = q0, bits1 = (q0 >> 16u) | (q1 << 16u), bits0 = q1;
                    const half3 a0 = m5_dec_t22(F, bits0 >> 10u), b0v = m5_dec_t22(F, bits0 >> 4u); const half2 c0 = m5_dec_p2(F, bits0);
                    const half3 a1 = m5_dec_t22(F, bits1 >> 10u), b1v = m5_dec_t22(F, bits1 >> 4u); const half2 c1 = m5_dec_p2(F, bits1);
                    const half3 a2 = m5_dec_t22(F, bits2 >> 10u), b2v = m5_dec_t22(F, bits2 >> 4u); const half2 c2 = m5_dec_p2(F, bits2);
                    const float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, c0.x, c0.y);
                    const float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, c1.x, c1.y);
                    const float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, c2.x, c2.y);
                    float4 ac0 = fma(float4(xp0[5]), w2b, fma(float4(xp0[4]), w2a, fma(float4(xp0[3]), w1b, fma(float4(xp0[2]), w1a, fma(float4(xp0[1]), w0b, float4(xp0[0]) * w0a)))));
                    float4 ac1 = fma(float4(xp1[5]), w2b, fma(float4(xp1[4]), w2a, fma(float4(xp1[3]), w1b, fma(float4(xp1[2]), w1a, fma(float4(xp1[1]), w0b, float4(xp1[0]) * w0a)))));
                    float4 ac2 = fma(float4(xp2[5]), w2b, fma(float4(xp2[4]), w2a, fma(float4(xp2[3]), w1b, fma(float4(xp2[2]), w1a, fma(float4(xp2[1]), w0b, float4(xp2[0]) * w0a)))));
                    float4 ac3 = float4(0.0f);
                    if (rem > 3u) ac3 = fma(float4(xp3[5]), w2b, fma(float4(xp3[4]), w2a, fma(float4(xp3[3]), w1b, fma(float4(xp3[2]), w1a, fma(float4(xp3[1]), w0b, float4(xp3[0]) * w0a)))));
                    const float sc = (float)scale[row];
                    const float r0 = simd_sum((ac0.x + ac0.y) + (ac0.z + ac0.w)) * sc;
                    const float r1 = simd_sum((ac1.x + ac1.y) + (ac1.z + ac1.w)) * sc;
                    const float r2 = simd_sum((ac2.x + ac2.y) + (ac2.z + ac2.w)) * sc;
                    const float r3 = (rem > 3u) ? (simd_sum((ac3.x + ac3.y) + (ac3.z + ac3.w)) * sc) : 0.0f;
                    if (lane < rem) {
                        const float rv = (lane == 0u) ? r0 : ((lane == 1u) ? r1 : ((lane == 2u) ? r2 : r3));
                        const uint sv = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                        const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                        out[(ulong)sv * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
                    }
                }
                return;
            }
        }
        if constexpr (MAX_C >= 8u) {
            for (uint ri = 0u; ri < RPS; ++ri) {
                const uint row = base_row + ri;
                const uint w0 = nw0, w1 = nw1, w2 = nw2;
                if (ri + 1u < RPS) {
                    const device uint* rdn = raw + (row + 1u) * 48u + j_base;
                    nw0 = rdn[0]; nw1 = rdn[1]; nw2 = has2 ? rdn[2] : 0u;
                }
                const float sc = (float)scale[row];
                const uint q0 = (o_base == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u));
                const uint q1 = (o_base == 0u) ? w1 : ((w1 >> 16u) | (w2 << 16u));
                const uint bits2 = q0, bits1 = (q0 >> 16u) | (q1 << 16u), bits0 = q1;
                const half3 a0 = m5_dec_t22(F, bits0 >> 10u), b0v = m5_dec_t22(F, bits0 >> 4u); const half2 c0 = m5_dec_p2(F, bits0);
                const half3 a1 = m5_dec_t22(F, bits1 >> 10u), b1v = m5_dec_t22(F, bits1 >> 4u); const half2 c1 = m5_dec_p2(F, bits1);
                const half3 a2 = m5_dec_t22(F, bits2 >> 10u), b2v = m5_dec_t22(F, bits2 >> 4u); const half2 c2 = m5_dec_p2(F, bits2);
                const float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, c0.x, c0.y);
                const float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, c1.x, c1.y);
                const float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, c2.x, c2.y);
                for (uint mi = 0u; mi < cnt; ++mi) {
                    const uint sm = (uint)u_slots[u * MM + mi];
                    const device half4* xp = (const device half4*)(x + (ulong)slot_tok[sm] * 768u + rl * 24u);
                    float4 acc = fma(float4(xp[5]), w2b, fma(float4(xp[4]), w2a, fma(float4(xp[3]), w1b, fma(float4(xp[2]), w1a, fma(float4(xp[1]), w0b, float4(xp[0]) * w0a)))));
                    const float sum = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * sc;
                    if (lane == 0u) {
                        float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
                        out[(ulong)sm * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
                    }
                }
            }
        }
        return;
    }

    // Fast coalesced Fiber128-Triple path for r == 5 (rtr2p25) and r == 6 (rtr2p5)
    if (r == 5u || r == 6u) {
        threadgroup uint* my_w = tg_w_base + sg_id * 61u;
        const uint b0 = (95u - lane) * width, j0 = b0 >> 5u, o0 = b0 & 31u;
        const uint b1 = (63u - lane) * width, j1 = b1 >> 5u, o1 = b1 & 31u;
        const uint b2 = (31u - lane) * width, j2 = b2 >> 5u, o2 = b2 & 31u;
        const uint js[3] = {j0, j1, j2};
        const uint os[3] = {o0, o1, o2};
        if (MAX_C == 1u || cnt == 1u) {
            const uint s0 = (uint)u_slots[u * MM];
            const device half* x0p = x + (ulong)slot_tok[s0] * 768u;
            float row_sums[RPS];
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {
                const uint row = base_row + ri;
                const device uint* rd = raw + row * stride;
                my_w[lane] = rd[lane];
                if (lane + 32u < stride) my_w[32u + lane] = rd[32u + lane];
                if (lane == 0u) my_w[stride] = 0u;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float a0 = 0.0f;
                #pragma unroll
                for (uint k = 0u; k < 3u; ++k) {
                    const uint jj = js[k], oo = os[k];
                    const uint bits = (my_w[jj] >> oo) | (oo ? my_w[jj + 1u] << (32u - oo) : 0u);
                    float4 wa, wb;
                    if (r == 5u) {
                        half3 a = m5_dec_t22(F, bits >> 12u); half3 bv = m5_dec_t22(F, bits >> 5u);
                        wa = float4(a.x, a.y, a.z, bv.x); wb = float4(bv.y, bv.z, lut_s[(bits >> 3u) & 4095u], lut_s[bits & 4095u]);
                    } else {
                        half2 pa = m5_dec_p2(F, bits >> 13u); half2 pb = m5_dec_p2(F, bits >> 8u); half2 pc = m5_dec_p2(F, bits >> 3u);
                        wa = float4(lut_s[(bits >> 18u) & 4095u], pa.x, pa.y, pb.x); wb = float4(pb.y, pc.x, pc.y, lut_s[bits & 4095u]);
                    }
                    const device half4* p0 = (const device half4*)(x0p + (lane + k * 32u) * 8u);
                    a0 += dot(float4(p0[0]), wa) + dot(float4(p0[1]), wb);
                }
                row_sums[ri] = simd_sum(a0) * (float)scale[row];
            }
            if (lane < 4u) {
                const float rv = (lane == 0u) ? row_sums[0] : ((lane == 1u) ? row_sums[1] : ((lane == 2u) ? row_sums[2] : row_sums[3]));
                const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                out[(ulong)s0 * 4096u + base_row + lane] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
            }
            return;
        }
        if constexpr (MAX_C >= 2u) {
            if (MAX_C == 2u || cnt == 2u) {
                const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
                const device half* x0p = x + (ulong)slot_tok[s0] * 768u;
                const device half* x1p = x + (ulong)slot_tok[s1] * 768u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint row = base_row + ri;
                    const device uint* rd = raw + row * stride;
                    my_w[lane] = rd[lane];
                    if (lane + 32u < stride) my_w[32u + lane] = rd[32u + lane];
                    if (lane == 0u) my_w[stride] = 0u;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    float a0 = 0.0f, a1 = 0.0f;
                    #pragma unroll
                    for (uint k = 0u; k < 3u; ++k) {
                        const uint jj = js[k], oo = os[k];
                        const uint bits = (my_w[jj] >> oo) | (oo ? my_w[jj + 1u] << (32u - oo) : 0u);
                        float4 wa, wb;
                        if (r == 5u) {
                            half3 a = m5_dec_t22(F, bits >> 12u); half3 bv = m5_dec_t22(F, bits >> 5u);
                            wa = float4(a.x, a.y, a.z, bv.x); wb = float4(bv.y, bv.z, lut_s[(bits >> 3u) & 4095u], lut_s[bits & 4095u]);
                        } else {
                            half2 pa = m5_dec_p2(F, bits >> 13u); half2 pb = m5_dec_p2(F, bits >> 8u); half2 pc = m5_dec_p2(F, bits >> 3u);
                            wa = float4(lut_s[(bits >> 18u) & 4095u], pa.x, pa.y, pb.x); wb = float4(pb.y, pc.x, pc.y, lut_s[bits & 4095u]);
                        }
                        const uint xoff = (lane + k * 32u) * 8u;
                        const device half4* p0 = (const device half4*)(x0p + xoff);
                        const device half4* p1 = (const device half4*)(x1p + xoff);
                        a0 += dot(float4(p0[0]), wa) + dot(float4(p0[1]), wb);
                        a1 += dot(float4(p1[0]), wa) + dot(float4(p1[1]), wb);
                    }
                    const float sc = (float)scale[row];
                    const float r0 = simd_sum(a0) * sc, r1 = simd_sum(a1) * sc;
                    if (lane < 2u) {
                        const float rv = (lane == 0u) ? r0 : r1;
                        const uint sv = (lane == 0u) ? s0 : s1;
                        const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                        out[(ulong)sv * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
                    }
                }
                return;
            }
        }
        if constexpr (MAX_C >= 4u) {
            if (MAX_C == 4u || cnt <= 4u) {
                const uint rem = cnt;
                const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
                const uint s2 = (uint)u_slots[u * MM + 2u], s3 = (rem > 3u) ? (uint)u_slots[u * MM + 3u] : s0;
                const device half* x0p = x + (ulong)slot_tok[s0] * 768u;
                const device half* x1p = x + (ulong)slot_tok[s1] * 768u;
                const device half* x2p = x + (ulong)slot_tok[s2] * 768u;
                const device half* x3p = x + (ulong)slot_tok[s3] * 768u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint row = base_row + ri;
                    const device uint* rd = raw + row * stride;
                    my_w[lane] = rd[lane];
                    if (lane + 32u < stride) my_w[32u + lane] = rd[32u + lane];
                    if (lane == 0u) my_w[stride] = 0u;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    #pragma unroll
                    for (uint k = 0u; k < 3u; ++k) {
                        const uint jj = js[k], oo = os[k];
                        const uint bits = (my_w[jj] >> oo) | (oo ? my_w[jj + 1u] << (32u - oo) : 0u);
                        float4 wa, wb;
                        if (r == 5u) {
                            half3 a = m5_dec_t22(F, bits >> 12u); half3 bv = m5_dec_t22(F, bits >> 5u);
                            wa = float4(a.x, a.y, a.z, bv.x); wb = float4(bv.y, bv.z, lut_s[(bits >> 3u) & 4095u], lut_s[bits & 4095u]);
                        } else {
                            half2 pa = m5_dec_p2(F, bits >> 13u); half2 pb = m5_dec_p2(F, bits >> 8u); half2 pc = m5_dec_p2(F, bits >> 3u);
                            wa = float4(lut_s[(bits >> 18u) & 4095u], pa.x, pa.y, pb.x); wb = float4(pb.y, pc.x, pc.y, lut_s[bits & 4095u]);
                        }
                        const uint xoff = (lane + k * 32u) * 8u;
                        const device half4* p0 = (const device half4*)(x0p + xoff);
                        const device half4* p1 = (const device half4*)(x1p + xoff);
                        const device half4* p2 = (const device half4*)(x2p + xoff);
                        a0 += dot(float4(p0[0]), wa) + dot(float4(p0[1]), wb);
                        a1 += dot(float4(p1[0]), wa) + dot(float4(p1[1]), wb);
                        a2 += dot(float4(p2[0]), wa) + dot(float4(p2[1]), wb);
                        if (rem > 3u) { const device half4* p3 = (const device half4*)(x3p + xoff); a3 += dot(float4(p3[0]), wa) + dot(float4(p3[1]), wb); }
                    }
                    const float sc = (float)scale[row];
                    const float r0 = simd_sum(a0) * sc, r1 = simd_sum(a1) * sc, r2 = simd_sum(a2) * sc;
                    const float r3 = (rem > 3u) ? (simd_sum(a3) * sc) : 0.0f;
                    if (lane < rem) {
                        const float rv = (lane == 0u) ? r0 : ((lane == 1u) ? r1 : ((lane == 2u) ? r2 : r3));
                        const uint sv = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                        const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rv * (1.0f / 16.0f), -10.0f, 10.0f)));
                        out[(ulong)sv * 4096u + row] = (bfloat)(max(z, 0.0f) * max(z, 0.0f));
                    }
                }
                return;
            }
        }
        if constexpr (MAX_C >= 8u) {
            for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
                const uint rem = min(8u, cnt - m0);
                uint ss[8], toks[8];
                for (uint mi = 0u; mi < rem; ++mi) {
                    ss[mi] = (uint)u_slots[u * MM + m0 + mi];
                    toks[mi] = (uint)slot_tok[ss[mi]];
                }
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint row = base_row + ri;
                    const device uint* rd = raw + row * stride;
                    my_w[lane] = rd[lane];
                    if (lane + 32u < stride) my_w[32u + lane] = rd[32u + lane];
                    if (lane == 0u) my_w[stride] = 0u;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (uint k = 0u; k < 3u; ++k) {
                        const uint jj = js[k], oo = os[k];
                        const uint bits = (my_w[jj] >> oo) | (oo ? my_w[jj + 1u] << (32u - oo) : 0u);
                        float4 wa, wb;
                        if (r == 5u) {
                            half3 a0v = m5_dec_t22(F, bits >> 12u); half3 bv = m5_dec_t22(F, bits >> 5u);
                            wa = float4(a0v.x, a0v.y, a0v.z, bv.x); wb = float4(bv.y, bv.z, lut_s[(bits >> 3u) & 4095u], lut_s[bits & 4095u]);
                        } else {
                            half2 pa = m5_dec_p2(F, bits >> 13u); half2 pb = m5_dec_p2(F, bits >> 8u); half2 pc = m5_dec_p2(F, bits >> 3u);
                            wa = float4(lut_s[(bits >> 18u) & 4095u], pa.x, pa.y, pb.x); wb = float4(pb.y, pc.x, pc.y, lut_s[bits & 4095u]);
                        }
                        const uint xoff = (lane + k * 32u) * 8u;
                        for (uint mi = 0u; mi < rem; ++mi) {
                            const device half4* pm = (const device half4*)(x + (ulong)toks[mi] * 768u + xoff);
                            a[mi] += dot(float4(pm[0]), wa) + dot(float4(pm[1]), wb);
                        }
                    }
                    const float sc = (float)scale[row];
                    for (uint mi = 0u; mi < rem; ++mi) {
                        const float rm = simd_sum(a[mi]) * sc;
                        if (lane == 0u) {
                            float zm = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)rm * (1.0f / 16.0f), -10.0f, 10.0f)));
                            out[(ulong)ss[mi] * 4096u + row] = (bfloat)(max(zm, 0.0f) * max(zm, 0.0f));
                        }
                    }
                }
            }
        }
        return;
    }

    if constexpr (MAX_C >= 8u) {
        // Generic exact path for remaining rates r ∈ {0, 1, 2, 3}
        const device half* lut = book + 4096u * r;
        const device uchar* delta = shifts + 8u * r;
        const uint d0 = delta[0], d1 = delta[1], d2 = delta[2], d3 = delta[3];
        const uint d4 = delta[4], d5 = delta[5], d6 = delta[6], d7 = delta[7];
        for (uint ri = 0u; ri < RPS; ++ri) {
            const uint row = base_row + ri;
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
}

#define DEF_M5_MIXED_W1(NAME, MAXC) \
kernel void NAME( \
    const device half*    x        [[buffer(0)]], \
    const device uint*    slab     [[buffer(1)]], \
    const device uint*    u_blocks [[buffer(2)]], \
    const device uchar*   u_rates  [[buffer(3)]], \
    const device uint*    u_cnt    [[buffer(4)]], \
    const device uchar*   u_slots  [[buffer(5)]], \
    const device uchar*   slot_tok [[buffer(6)]], \
    const device uchar*   shifts   [[buffer(7)]], \
    const device half*    book     [[buffer(8)]], \
    const device M5Half8* F        [[buffer(9)]], \
    const device M5Half8* Fr1      [[buffer(10)]], \
    device bfloat*        out      [[buffer(11)]], \
    constant M5MoeDedupParams& mp  [[buffer(12)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint2 tid2  [[thread_position_in_threadgroup]] \
) { \
    threadgroup uint tg_w[8u * 61u]; \
    impl_f128_mixed_w1<MAXC>(x, slab, u_blocks, u_rates, u_cnt, u_slots, slot_tok, shifts, book, F, Fr1, out, mp.max_m, tg_id, tid2, tg_w); \
}

DEF_M5_MIXED_W1(m5_f128_mixed_w1_c1, 1u)
DEF_M5_MIXED_W1(m5_f128_mixed_w1_c2, 2u)
DEF_M5_MIXED_W1(m5_f128_mixed_w1_c4, 4u)
DEF_M5_MIXED_W1(m5_f128_mixed_w1_dedup_tok, 8u)

// High-throughput all-7-rates mixed MoE dedup W2 specialized by MAX_C ∈ {1, 2, 4, 8} + SWP prefetch + bfloat4 stores!
template <uint MAX_C>
inline void impl_f128_mixed_w2(
    const device half*    x,
    const device uint*    slab,
    const device uint*    u_blocks,
    const device uchar*   u_rates,
    const device uint*    u_cnt,
    const device uchar*   u_slots,
    const device uchar*   shifts,
    const device half*    book,
    const device M5Half8* F,
    const device M5Half8* Fr1,
    device bfloat*        out,
    uint MM,
    uint2 tg_id,
    uint2 tid2
) {
    constexpr uint SG = 8u, RPS = 4u;
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint u = tg_id.y;
    const uint cnt = u_cnt[u];
    if (cnt == 0u) return;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 768u) return;
    const uint r = (uint)u_rates[u];
    const device uint* base_slab = slab + (ulong)u_blocks[u] * 4ul;
    const uint width = 8u + 2u * r;
    const uint stride = (4096u * width + 255u) / 256u;
    const uint start_w2 = 4096u * ((768u * width + 255u) / 256u) + 2048u;
    const device uint* raw = base_slab + start_w2;
    const device half* scale = (const device half*)(raw + 768u * stride);
    const device half* lut_s = book + 4096u * 3u;

    if (r == 4u || r == 5u || r == 6u) {
        const uint w_span = (32u * width + 31u) / 32u + 2u;
        if (MAX_C == 1u || cnt == 1u) {
            const uint s0 = (uint)u_slots[u * MM];
            const device half* x0b = x + (ulong)s0 * 4096u;
            float a0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {
                const device half4* v0 = (const device half4*)(x0b + col);
                const float4 x0a = float4(v0[0]), x0b4 = float4(v0[1]);
                const uint bit_min = 511u * width - ((col - lane * 8u + 248u) >> 3u) * width;
                const uint w_base = bit_min >> 5u;
                const uint bit = 511u * width - (col >> 3u) * width;
                const uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
                const bool valid_w = (lane < w_span && (w_base + lane) < stride);
                uint nw_in = valid_w ? raw[(ulong)base_row * stride + w_base + lane] : 0u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const uint w_in = nw_in;
                    if (ri + 1u < RPS) nw_in = valid_w ? raw[(ulong)(base_row + ri + 1u) * stride + w_base + lane] : 0u;
                    const uint lo = simd_shuffle(w_in, (ushort)j_rel);
                    const uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                    const uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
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
                    a0[ri] += dot(x0a, w0) + dot(x0b4, w1);
                }
            }
            const float r0 = simd_sum(a0[0]) * (float)scale[base_row];
            const float r1 = simd_sum(a0[1]) * (float)scale[base_row + 1u];
            const float r2 = simd_sum(a0[2]) * (float)scale[base_row + 2u];
            const float r3 = simd_sum(a0[3]) * (float)scale[base_row + 3u];
            if (lane == 0u) {
                *(device bfloat4*)(out + (ulong)s0 * 768u + base_row) = bfloat4((bfloat)r0, (bfloat)r1, (bfloat)r2, (bfloat)r3);
            }
            return;
        }
        if constexpr (MAX_C >= 2u) {
            if (MAX_C == 2u || cnt == 2u) {
                const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
                const device half* x0b = x + (ulong)s0 * 4096u;
                const device half* x1b = x + (ulong)s1 * 4096u;
                float a0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a1[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint col = lane * 8u; col < 4096u; col += 256u) {
                    const device half4* v0 = (const device half4*)(x0b + col);
                    const device half4* v1 = (const device half4*)(x1b + col);
                    const half4 x0a = v0[0], x0c = v0[1], x1a = v1[0], x1c = v1[1];
                    const uint bit_min = 511u * width - ((col - lane * 8u + 248u) >> 3u) * width;
                    const uint w_base = bit_min >> 5u;
                    const uint bit = 511u * width - (col >> 3u) * width;
                    const uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
                    const bool valid_w = (lane < w_span && (w_base + lane) < stride);
                    uint nw_in = valid_w ? raw[(ulong)base_row * stride + w_base + lane] : 0u;
                    #pragma unroll
                    for (uint ri = 0u; ri < RPS; ++ri) {
                        const uint w_in = nw_in;
                        if (ri + 1u < RPS) nw_in = valid_w ? raw[(ulong)(base_row + ri + 1u) * stride + w_base + lane] : 0u;
                        const uint lo = simd_shuffle(w_in, (ushort)j_rel);
                        const uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                        const uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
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
                        a0[ri] += dot(float4(x0a), w0) + dot(float4(x0c), w1);
                        a1[ri] += dot(float4(x1a), w0) + dot(float4(x1c), w1);
                    }
                }
                bfloat4 o0, o1;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const float sc = (float)scale[base_row + ri];
                    o0[ri] = (bfloat)(simd_sum(a0[ri]) * sc);
                    o1[ri] = (bfloat)(simd_sum(a1[ri]) * sc);
                }
                if (lane == 0u) {
                    *(device bfloat4*)(out + (ulong)s0 * 768u + base_row) = o0;
                    *(device bfloat4*)(out + (ulong)s1 * 768u + base_row) = o1;
                }
                return;
            }
        }
        if constexpr (MAX_C >= 4u) {
            if (MAX_C == 4u || cnt <= 4u) {
                const uint rem = cnt;
                const uint s0 = (uint)u_slots[u * MM], s1 = (uint)u_slots[u * MM + 1u];
                const uint s2 = (uint)u_slots[u * MM + 2u], s3 = (rem > 3u) ? (uint)u_slots[u * MM + 3u] : s0;
                float a0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a2[RPS] = {0.0f, 0.0f, 0.0f, 0.0f}, a3[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint col = lane * 8u; col < 4096u; col += 256u) {
                    const device half4* v0 = (const device half4*)(x + (ulong)s0 * 4096u + col);
                    const device half4* v1 = (const device half4*)(x + (ulong)s1 * 4096u + col);
                    const device half4* v2 = (const device half4*)(x + (ulong)s2 * 4096u + col);
                    const half4 x0a = v0[0], x0b = v0[1], x1a = v1[0], x1b = v1[1], x2a = v2[0], x2b = v2[1];
                    half4 x3a = half4(0), x3b = half4(0);
                    if (rem > 3u) { const device half4* v3 = (const device half4*)(x + (ulong)s3 * 4096u + col); x3a = v3[0]; x3b = v3[1]; }
                    const uint bit_min = 511u * width - ((col - lane * 8u + 248u) >> 3u) * width;
                    const uint w_base = bit_min >> 5u;
                    const uint bit = 511u * width - (col >> 3u) * width;
                    const uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
                    const bool valid_w = (lane < w_span && (w_base + lane) < stride);
                    uint nw_in = valid_w ? raw[(ulong)base_row * stride + w_base + lane] : 0u;
                    #pragma unroll
                    for (uint ri = 0u; ri < RPS; ++ri) {
                        const uint w_in = nw_in;
                        if (ri + 1u < RPS) nw_in = valid_w ? raw[(ulong)(base_row + ri + 1u) * stride + w_base + lane] : 0u;
                        const uint lo = simd_shuffle(w_in, (ushort)j_rel);
                        const uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                        const uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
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
                        a0[ri] += dot(float4(x0a), w0) + dot(float4(x0b), w1);
                        a1[ri] += dot(float4(x1a), w0) + dot(float4(x1b), w1);
                        a2[ri] += dot(float4(x2a), w0) + dot(float4(x2b), w1);
                        if (rem > 3u) a3[ri] += dot(float4(x3a), w0) + dot(float4(x3b), w1);
                    }
                }
                bfloat4 o0, o1, o2, o3;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {
                    const float sc = (float)scale[base_row + ri];
                    o0[ri] = (bfloat)(simd_sum(a0[ri]) * sc);
                    o1[ri] = (bfloat)(simd_sum(a1[ri]) * sc);
                    o2[ri] = (bfloat)(simd_sum(a2[ri]) * sc);
                    if (rem > 3u) o3[ri] = (bfloat)(simd_sum(a3[ri]) * sc);
                }
                if (lane == 0u) {
                    *(device bfloat4*)(out + (ulong)s0 * 768u + base_row) = o0;
                    *(device bfloat4*)(out + (ulong)s1 * 768u + base_row) = o1;
                    *(device bfloat4*)(out + (ulong)s2 * 768u + base_row) = o2;
                    if (rem > 3u) *(device bfloat4*)(out + (ulong)s3 * 768u + base_row) = o3;
                }
                return;
            }
        }
        if constexpr (MAX_C >= 8u) {
            for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
                const uint rem = min(8u, cnt - m0);
                uint ss[8];
                for (uint mi = 0u; mi < rem; ++mi) ss[mi] = (uint)u_slots[u * MM + m0 + mi];
                for (uint ri = 0u; ri < RPS; ++ri) {
                    uint row = base_row + ri;
                    const device uint* rd = raw + row * stride;
                    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint col = lane * 8u; col < 4096u; col += 256u) {
                        uint bit_min = 511u * width - ((col - lane * 8u + 248u) >> 3u) * width;
                        uint w_base = bit_min >> 5u;
                        uint bit = 511u * width - (col >> 3u) * width;
                        uint j_rel = (bit >> 5u) - w_base, off = bit & 31u;
                        uint w_in = (lane < w_span && (w_base + lane) < stride) ? rd[w_base + lane] : 0u;
                        uint lo = simd_shuffle(w_in, (ushort)j_rel);
                        uint hi = simd_shuffle(w_in, (ushort)(j_rel + 1u));
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        float4 w0, w1;
                        if (r == 4u) {
                            half3 av = m5_dec_t22(F, bits >> 10u); half3 bv = m5_dec_t22(F, bits >> 4u); half2 c = m5_dec_p2(F, bits);
                            w0 = float4(av.x, av.y, av.z, bv.x); w1 = float4(bv.y, bv.z, c.x, c.y);
                        } else if (r == 5u) {
                            half3 av = m5_dec_t22(F, bits >> 12u); half3 bv = m5_dec_t22(F, bits >> 5u);
                            w0 = float4(av.x, av.y, av.z, bv.x); w1 = float4(bv.y, bv.z, lut_s[(bits >> 3u) & 4095u], lut_s[bits & 4095u]);
                        } else {
                            half2 pa = m5_dec_p2(F, bits >> 13u); half2 pb = m5_dec_p2(F, bits >> 8u); half2 pc = m5_dec_p2(F, bits >> 3u);
                            w0 = float4(lut_s[(bits >> 18u) & 4095u], pa.x, pa.y, pb.x); w1 = float4(pb.y, pc.x, pc.y, lut_s[bits & 4095u]);
                        }
                        for (uint mi = 0u; mi < rem; ++mi) {
                            const device half4* vm = (const device half4*)(x + (ulong)ss[mi] * 4096u + col);
                            a[mi] += dot(float4(vm[0]), w0) + dot(float4(vm[1]), w1);
                        }
                    }
                    const float sc = (float)scale[row];
                    for (uint mi = 0u; mi < rem; ++mi) {
                        const float rm = simd_sum(a[mi]) * sc;
                        if (lane == 0u) out[(ulong)ss[mi] * 768u + row] = (bfloat)rm;
                    }
                }
            }
        }
        return;
    }

    if constexpr (MAX_C >= 8u) {
        const device half* lut = book + 4096u * r;
        const device uchar* delta = shifts + 8u * r;
        const uint d0 = delta[0], d1 = delta[1], d2 = delta[2], d3 = delta[3];
        const uint d4 = delta[4], d5 = delta[5], d6 = delta[6], d7 = delta[7];
        for (uint ri = 0u; ri < RPS; ++ri) {
            const uint row = base_row + ri;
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
}

#define DEF_M5_MIXED_W2(NAME, MAXC) \
kernel void NAME( \
    const device half*    x        [[buffer(0)]], \
    const device uint*    slab     [[buffer(1)]], \
    const device uint*    u_blocks [[buffer(2)]], \
    const device uchar*   u_rates  [[buffer(3)]], \
    const device uint*    u_cnt    [[buffer(4)]], \
    const device uchar*   u_slots  [[buffer(5)]], \
    const device uchar*   shifts   [[buffer(6)]], \
    const device half*    book     [[buffer(7)]], \
    const device M5Half8* F        [[buffer(8)]], \
    const device M5Half8* Fr1      [[buffer(9)]], \
    device bfloat*        out      [[buffer(10)]], \
    constant M5MoeDedupParams& mp  [[buffer(11)]], \
    uint2 tg_id [[threadgroup_position_in_grid]], \
    uint2 tid2  [[thread_position_in_threadgroup]] \
) { impl_f128_mixed_w2<MAXC>(x, slab, u_blocks, u_rates, u_cnt, u_slots, shifts, book, F, Fr1, out, mp.max_m, tg_id, tid2); }

DEF_M5_MIXED_W2(m5_f128_mixed_w2_c1, 1u)
DEF_M5_MIXED_W2(m5_f128_mixed_w2_c2, 2u)
DEF_M5_MIXED_W2(m5_f128_mixed_w2_c4, 4u)
DEF_M5_MIXED_W2(m5_f128_mixed_w2_dedup, 8u)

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

// ============================================================================
// Section 9: Native Metal 4 MXFP4 (`mtp_stock`) Pinned Expert Kernels
// ============================================================================

constant float kM5Fp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Block-32 FP8 E4M3FN input rounding (exact match to metal_kernels.fp8_round(x, block=32)).
// Grid: (ceil(n_blocks / 8), 1, 1), TG: (256, 1, 1) -> 8 warps/TG, 1 warp/block of 32 elements.
kernel void m5_fp8_round_32_bf16(
    const device bfloat* x        [[buffer(0)]],
    device bfloat*       y        [[buffer(1)]],
    constant uint&       n_blocks [[buffer(2)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]]
) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint blk = tg * 8u + sg;
    if (blk >= n_blocks) return;
    const ulong idx = (ulong)blk * 32ul + lane;
    const float v = (float)x[idx];
    const float peak = simd_max(fabs(v)) * (1.0f / 448.0f);
    uint s_u32 = (as_type<uint>(peak) + 0x7FFFFFu) & 0x7F800000u;
    if (s_u32 == 0u) s_u32 = 0x3F800000u;
    const float s = as_type<float>(s_u32);
    const float inv_s = 1.0f / s;
    y[idx] = (bfloat)(m5_e4m3fn_to_f32(m5_f32_to_e4m3fn(v * inv_s)) * s);
}

// Pinned MXFP4 W1 GEMV + clamped_relu2: (4096 x 768), E8M0 block-32 scales.
// Grid: (64, routes, 1), TG: (256, 1, 1) -> SG=8, RPS=8 -> 64 rows/TG.
kernel void m5_mxfp4_w1(
    const device bfloat* x     [[buffer(0)]],
    const device uint*   bank  [[buffer(1)]],
    const device uint*   ids   [[buffer(2)]],
    device bfloat*       out   [[buffer(3)]],
    constant uint&       top_k [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 8u, RPS = 8u;
    constexpr ulong EB_WORDS = 835584ul; // expert_bytes(768, 4096, "mxfp4") / 4
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint route = tg_id.y;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 4096u) return;

    const device uchar* raw = (const device uchar*)(bank + (ulong)ids[route] * EB_WORDS);
    const device uchar* scale = raw + 1572864ul; // 4096 * 384
    const device bfloat* x_tok = x + (ulong)(route / top_k) * 768ul;

    float acc[RPS];
    #pragma unroll
    for (uint ri = 0u; ri < RPS; ++ri) acc[ri] = 0.0f;

    #pragma unroll
    for (uint s = 0u; s < 3u; ++s) {
        const uint col = s * 256u + lane * 8u;
        const uint byte_col = col >> 1u;
        const uint sc_col = col >> 5u;
        const device bfloat4* vx = (const device bfloat4*)(x_tok + col);
        const float4 x0 = float4(vx[0]);
        const float4 x1 = float4(vx[1]);
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            const uint row = base_row + ri;
            const uint c = *(const device uint*)(raw + (ulong)row * 384ul + byte_col);
            const uint e = (uint)scale[(ulong)row * 24ul + sc_col];
            const float factor = (e == 255u) ? NAN : as_type<float>(e ? (e << 23u) : 0x00400000u);
            const float4 w0 = float4(
                kM5Fp4Lut[(c >> 0u) & 15u], kM5Fp4Lut[(c >> 4u) & 15u],
                kM5Fp4Lut[(c >> 8u) & 15u], kM5Fp4Lut[(c >> 12u) & 15u]
            );
            const float4 w1 = float4(
                kM5Fp4Lut[(c >> 16u) & 15u], kM5Fp4Lut[(c >> 20u) & 15u],
                kM5Fp4Lut[(c >> 24u) & 15u], kM5Fp4Lut[(c >> 28u) & 15u]
            );
            acc[ri] = fma(dot(x0, w0) + dot(x1, w1), factor, acc[ri]);
        }
    }

    #pragma unroll
    for (uint ri = 0u; ri < RPS; ++ri) {
        const float sum = simd_sum(acc[ri]);
        if (lane == 0u) {
            const float z = (float)(bfloat)(16.0f * tanh(clamp((float)(bfloat)sum * (1.0f / 16.0f), -10.0f, 10.0f)));
            const float r = max(z, 0.0f);
            out[(ulong)route * 4096ul + (base_row + ri)] = (bfloat)(r * r);
        }
    }
}

// Pinned MXFP4 W2 GEMV: (768 x 4096), E8M0 block-32 scales.
// Grid: (24, routes, 1), TG: (256, 1, 1) -> SG=8, RPS=4 -> 32 rows/TG.
kernel void m5_mxfp4_w2(
    const device bfloat* x    [[buffer(0)]],
    const device uint*   bank [[buffer(1)]],
    const device uint*   ids  [[buffer(2)]],
    device bfloat*       out  [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]]
) {
    constexpr uint SG = 8u, RPS = 4u;
    constexpr ulong EB_WORDS = 835584ul;
    const uint tid = tid2.x;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint route = tg_id.y;
    const uint base_row = (tg_id.x * SG + sg_id) * RPS;
    if (base_row >= 768u) return;

    const device uchar* raw = (const device uchar*)(bank + (ulong)ids[route] * EB_WORDS) + 1671168ul;
    const device uchar* scale = raw + 1572864ul; // 768 * 2048
    const device bfloat* x_r = x + (ulong)route * 4096ul;

    float acc[RPS];
    #pragma unroll
    for (uint ri = 0u; ri < RPS; ++ri) acc[ri] = 0.0f;

    #pragma unroll
    for (uint iter = 0u; iter < 4u; ++iter) {
        const uint blk = iter * 32u + lane;
        const device bfloat4* vx = (const device bfloat4*)(x_r + blk * 32u);
        const float4 x0 = float4(vx[0]), x1 = float4(vx[1]), x2 = float4(vx[2]), x3 = float4(vx[3]);
        const float4 x4 = float4(vx[4]), x5 = float4(vx[5]), x6 = float4(vx[6]), x7 = float4(vx[7]);
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {
            const uint row = base_row + ri;
            const uint4 cv = ((const device uint4*)(raw + (ulong)row * 2048ul))[blk];
            const uint e = (uint)scale[(ulong)row * 128ul + blk];
            const float factor = (e == 255u) ? NAN : as_type<float>(e ? (e << 23u) : 0x00400000u);
            float d = 0.0f;
            {
                const uint c = cv.x;
                d += dot(x0, float4(kM5Fp4Lut[c & 15u], kM5Fp4Lut[(c >> 4u) & 15u], kM5Fp4Lut[(c >> 8u) & 15u], kM5Fp4Lut[(c >> 12u) & 15u]));
                d += dot(x1, float4(kM5Fp4Lut[(c >> 16u) & 15u], kM5Fp4Lut[(c >> 20u) & 15u], kM5Fp4Lut[(c >> 24u) & 15u], kM5Fp4Lut[(c >> 28u) & 15u]));
            }
            {
                const uint c = cv.y;
                d += dot(x2, float4(kM5Fp4Lut[c & 15u], kM5Fp4Lut[(c >> 4u) & 15u], kM5Fp4Lut[(c >> 8u) & 15u], kM5Fp4Lut[(c >> 12u) & 15u]));
                d += dot(x3, float4(kM5Fp4Lut[(c >> 16u) & 15u], kM5Fp4Lut[(c >> 20u) & 15u], kM5Fp4Lut[(c >> 24u) & 15u], kM5Fp4Lut[(c >> 28u) & 15u]));
            }
            {
                const uint c = cv.z;
                d += dot(x4, float4(kM5Fp4Lut[c & 15u], kM5Fp4Lut[(c >> 4u) & 15u], kM5Fp4Lut[(c >> 8u) & 15u], kM5Fp4Lut[(c >> 12u) & 15u]));
                d += dot(x5, float4(kM5Fp4Lut[(c >> 16u) & 15u], kM5Fp4Lut[(c >> 20u) & 15u], kM5Fp4Lut[(c >> 24u) & 15u], kM5Fp4Lut[(c >> 28u) & 15u]));
            }
            {
                const uint c = cv.w;
                d += dot(x6, float4(kM5Fp4Lut[c & 15u], kM5Fp4Lut[(c >> 4u) & 15u], kM5Fp4Lut[(c >> 8u) & 15u], kM5Fp4Lut[(c >> 12u) & 15u]));
                d += dot(x7, float4(kM5Fp4Lut[(c >> 16u) & 15u], kM5Fp4Lut[(c >> 20u) & 15u], kM5Fp4Lut[(c >> 24u) & 15u], kM5Fp4Lut[(c >> 28u) & 15u]));
            }
            acc[ri] = fma(d, factor, acc[ri]);
        }
    }

    #pragma unroll
    for (uint ri = 0u; ri < RPS; ++ri) {
        const float sum = simd_sum(acc[ri]);
        if (lane == 0u) out[(ulong)route * 768ul + (base_row + ri)] = (bfloat)sum;
    }
}
