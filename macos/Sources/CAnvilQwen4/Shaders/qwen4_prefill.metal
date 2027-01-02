#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// Qwen4-35B-A3B Native Metal 4 NAX Batched GPU Prefill Kernels (T <= 512)
// ============================================================================

struct Q4PDims {
    uint a;
    uint b;
    uint c;
    uint d;
};

inline bfloat q4p_sigmoid_bf16(bfloat x) {
    const bfloat p = 1.0bf / (1.0bf + bfloat(metal::precise::exp(abs(float(x)))));
    return x < 0.0bf ? p : 1.0bf - p;
}

inline bfloat q4p_silu_bf16(bfloat x) {
    return x * q4p_sigmoid_bf16(x);
}

inline bfloat4 q4p_hc_add_bf16(bfloat4 sum, float4 x, bfloat4 h) {
    #pragma clang fp contract(off) reassociate(off)
    const bfloat4 p = bfloat4(1.0bf) / (bfloat4(1.0bf) + bfloat4(metal::precise::exp(abs(x))));
    return sum + select(bfloat4(1.0bf) - p, p, x < 0.0f) * h;
}

inline uint q4p_float_to_ord_u32(float f) {
    const uint u = as_type<uint>(f);
    if (u == 0x80000000u) return 0x80000000u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ----------------------------------------------------------------------------
// Quantized Affine Group-64 Unpack Helpers (exact match to lamq_common_kernels)
// ----------------------------------------------------------------------------
inline void q4p_unpack_q6_16_raw(
    uint u0, uint u1, uint u2,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3
) {
    const uint a0 = u0;
    const uint a1 = (u0 >> 24u) | (u1 << 8u);
    const uint a2 = (u1 >> 16u) | (u2 << 16u);
    const uint a3 = u2 >> 8u;
    q0 = float4((float)(a0 & 63u), (float)((a0 >> 6u) & 63u), (float)((a0 >> 12u) & 63u), (float)((a0 >> 18u) & 63u));
    q1 = float4((float)(a1 & 63u), (float)((a1 >> 6u) & 63u), (float)((a1 >> 12u) & 63u), (float)((a1 >> 18u) & 63u));
    q2 = float4((float)(a2 & 63u), (float)((a2 >> 6u) & 63u), (float)((a2 >> 12u) & 63u), (float)((a2 >> 18u) & 63u));
    q3 = float4((float)(a3 & 63u), (float)((a3 >> 6u) & 63u), (float)((a3 >> 12u) & 63u), (float)((a3 >> 18u) & 63u));
}

inline void q4p_unpack_q5_16_raw(
    uint u0, uint u1, uint u2,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3
) {
    const uint a0 = u0;
    const uint a1 = (u0 >> 20u) | (u1 << 12u);
    const uint a2 = (u1 >> 8u);
    const uint a3 = (u1 >> 28u) | (u2 << 4u);
    q0 = float4((float)(a0 & 31u), (float)((a0 >> 5u) & 31u), (float)((a0 >> 10u) & 31u), (float)((a0 >> 15u) & 31u));
    q1 = float4((float)(a1 & 31u), (float)((a1 >> 5u) & 31u), (float)((a1 >> 10u) & 31u), (float)((a1 >> 15u) & 31u));
    q2 = float4((float)(a2 & 31u), (float)((a2 >> 5u) & 31u), (float)((a2 >> 10u) & 31u), (float)((a2 >> 15u) & 31u));
    q3 = float4((float)(a3 & 31u), (float)((a3 >> 5u) & 31u), (float)((a3 >> 10u) & 31u), (float)((a3 >> 15u) & 31u));
}

// ----------------------------------------------------------------------------
// Fiber128 / Paired RTR2/3/4 LUT Decode Helpers (exact match to qwen4_kernels)
// ----------------------------------------------------------------------------
struct Q4PF128Half8 {
    half4 lo;
    half4 hi;
};

inline half q4p_f128_sel4(half4 h, uint c) {
    const half a = (c & 1u) ? h.y : h.x;
    const half b = (c & 1u) ? h.w : h.z;
    return (c & 2u) ? b : a;
}

inline half3 q4p_f128_dec(const device Q4PF128Half8* F, uint w16) {
    const Q4PF128Half8 e = F[(w16 >> 2u) & 8191u];
    return half3((w16 & 32768u) ? e.lo.z : e.lo.y, e.lo.x, q4p_f128_sel4(e.hi, w16 & 3u));
}

inline void q4p_r2_word(
    const device Q4PF128Half8* F2, uint w0v, uint w1v,
    thread half4& v0, thread half4& v1, thread half4& v2, thread half4& v3
) {
    const half3 t0 = q4p_f128_dec(F2, insert_bits(extract_bits(w0v, 26u, 6u), w1v, 6u, 10u));
    const half3 t1 = q4p_f128_dec(F2, insert_bits(extract_bits(w0v, 20u, 12u), w1v, 12u, 4u));
    const half3 t2 = q4p_f128_dec(F2, extract_bits(w0v, 14u, 16u));
    const half3 t3 = q4p_f128_dec(F2, extract_bits(w0v, 8u, 16u));
    const half3 t4 = q4p_f128_dec(F2, extract_bits(w0v, 2u, 16u));
    const half w15 = F2[w0v & 4095u].lo.x;
    v0 = half4(t0.x, t0.y, t0.z, t1.x);
    v1 = half4(t1.y, t1.z, t2.x, t2.y);
    v2 = half4(t2.z, t3.x, t3.y, t3.z);
    v3 = half4(t4.x, t4.y, t4.z, w15);
}

inline half2 q4p_r3_pair(const device half4* table, uint w) {
    const half4 h = table[(w >> 1u) & 8191u];
    return half2((w & 16384u) ? h.y : h.x, (w & 1u) ? h.w : h.z);
}

inline half2 q4p_r4_pair(const device Q4PF128Half8* table, uint w) {
    const Q4PF128Half8 h = table[(w >> 1u) & 8191u];
    return half2(q4p_f128_sel4(h.lo, w >> 14u), (w & 1u) ? h.hi.y : h.hi.x);
}

inline half4 q4p_r4_four(const device Q4PF128Half8* table, uint bits) {
    return half4(q4p_r4_pair(table, bits >> 8u), q4p_r4_pair(table, bits));
}

// ============================================================================
// 1. Batched Non-NAX Utilities (Shared Gate, FP32 Router, HC Act, PLE, GDN Pre)
// ============================================================================

// Shared expert scalar gate [T, 2048] @ [1, 2048]^T -> [T] bf16.
// Grid: (ceil(T / 4), 1, 1), TG: (128, 1, 1).
kernel void q4_prefill_sh_gate_bf16(
    const device bfloat* x   [[buffer(0)]],
    const device bfloat* w   [[buffer(1)]],
    device bfloat*       y   [[buffer(2)]],
    constant Q4PDims&    cfg [[buffer(3)]], // a=T
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint t = tg * 4u + sg;
    if (t >= cfg.a) return;
    const device bfloat4* xp = (const device bfloat4*)(x + (ulong)t * 2048u);
    const device bfloat4* wp = (const device bfloat4*)w;
    float acc = 0.0f;
    #pragma unroll 4
    for (uint it = 0u; it < 16u; ++it) {
        const uint c4 = it * 32u + lane;
        acc += dot(float4(xp[c4]), float4(wp[c4]));
    }
    const float s = simd_sum(acc);
    if (lane == 0u) y[t] = (bfloat)s;
}

// Batched FP32 router [T, 2048] bf16 @ [256, 2048]^T f32 -> [T, 256] f32.
// Grid: (64, ceil(T / 8), 1), TG: (128, 1, 1) -> 4 experts x 8 tokens per TG.
kernel void q4_prefill_router_f32(
    const device bfloat* x   [[buffer(0)]],
    const device float*  w   [[buffer(1)]],
    device float*        lg  [[buffer(2)]],
    constant Q4PDims&    cfg [[buffer(3)]], // a=T
    uint2 tg  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint e = tg.x * 4u + sg;
    const uint t0 = tg.y * 8u;
    if (e >= 256u || t0 >= cfg.a) return;
    const uint tc = min(8u, cfg.a - t0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const device float4* wp = (const device float4*)(w + (ulong)e * 2048u);
    #pragma unroll 4
    for (uint it = 0u; it < 16u; ++it) {
        const uint c4 = it * 32u + lane;
        const float4 wv = wp[c4];
        const uint col = c4 * 4u;
        for (uint lt = 0u; lt < tc; ++lt) {
            const float4 xv = float4(*(const device bfloat4*)(x + (ulong)(t0 + lt) * 2048u + col));
            acc[lt] += dot(wv, xv);
        }
    }
    for (uint lt = 0u; lt < tc; ++lt) {
        const float s = simd_sum(acc[lt]);
        if (lane == 0u) lg[(ulong)(t0 + lt) * 256u + e] = s;
    }
}

// HC SiLU + Injection activation matching decode q4_hc_up_mix_q6_wide (bf16_act=1) or FP32 (bf16_act=0).
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void q4_prefill_hc_silu_inj_bf16(
    const device bfloat* dn_all [[buffer(0)]], // [T, dn_stride]
    device bfloat*       mix_w  [[buffer(1)]], // [T, down_m]
    device bfloat*       inj    [[buffer(2)]], // [T, 4]
    constant Q4PDims&    cfg    [[buffer(3)]], // a=T, b=down_m, c=dn_stride, d=flags (bit0: use_combine, bit1: bf16_act)
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (t >= cfg.a) return;
    const uint dm = cfg.b;
    const uint st = cfg.c;
    const bool use_comb = (cfg.d & 1u) != 0u;
    const bool bf16_act = (cfg.d & 2u) != 0u;
    const device bfloat* row = dn_all + (ulong)t * st;
    for (uint i = tid; i < dm; i += 256u) {
        const float v = (float)row[i] * 0.25f;
        mix_w[(ulong)t * dm + i] = bf16_act
            ? q4p_silu_bf16((bfloat)v)
            : (bfloat)(v / (1.0f + metal::precise::exp(-v)));
    }
    if (use_comb && tid < 4u) {
        const float v = (float)row[dm + tid] * 0.25f;
        inj[(ulong)t * 4u + tid] = bf16_act
            ? (2.0bf * q4p_sigmoid_bf16((bfloat)v))
            : (bfloat)(2.0f / (1.0f + metal::precise::exp(-v)));
    }
}

// Batched PLE dilated causal conv1d(K=4, dilation=3, st_len=9) + residual add (arbitrary T!).
// Pass A: Grid: (32, T, 1), TG: (256, 1, 1) -> reads ple_conv read-only, updates h_io in-place.
kernel void q4_prefill_ple_conv_add_bf16(
    const device bfloat* gv       [[buffer(0)]], // [T, 8192]
    const device bfloat* gv_norm  [[buffer(1)]], // [T, 8192]
    const device float*  conv_w   [[buffer(2)]], // [4, 8192]
    const device bfloat* ple_conv [[buffer(3)]], // [9, 8192] read-only
    device bfloat*       h_io     [[buffer(4)]], // [T, 8192] in-place
    constant Q4PDims&    cfg      [[buffer(5)]], // a=T
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= 8192u || t >= cfg.a) return;
    const float s0 = (t < 9u) ? (float)ple_conv[(ulong)t * 8192u + c] : (float)gv_norm[(ulong)(t - 9u) * 8192u + c];
    const float s1 = (t < 6u) ? (float)ple_conv[(ulong)(t + 3u) * 8192u + c] : (float)gv_norm[(ulong)(t - 6u) * 8192u + c];
    const float s2 = (t < 3u) ? (float)ple_conv[(ulong)(t + 6u) * 8192u + c] : (float)gv_norm[(ulong)(t - 3u) * 8192u + c];
    const float s3 = (float)gv_norm[(ulong)t * 8192u + c];
    const float acc = s0 * conv_w[c] + s1 * conv_w[8192u + c] + s2 * conv_w[16384u + c] + s3 * conv_w[24576u + c];
    const bfloat co = (bfloat)(acc / (1.0f + metal::precise::exp(-acc)));
    const ulong idx = (ulong)t * 8192u + c;
    const bfloat ple_res = (bfloat)((float)gv[idx] + (float)co);
    h_io[idx] = (bfloat)((float)h_io[idx] + (float)ple_res);
}

// Pass B: Update ple_conv[9, 8192] in-place after Pass A. Grid: (32, 1, 1), TG: (256, 1, 1).
kernel void q4_prefill_ple_conv_update_bf16(
    const device bfloat* gv_norm  [[buffer(0)]], // [T, 8192]
    device bfloat*       ple_conv [[buffer(1)]], // [9, 8192]
    constant Q4PDims&    cfg      [[buffer(2)]], // a=T
    uint c [[thread_position_in_grid]]
) {
    if (c >= 8192u) return;
    const uint T = cfg.a;
    bfloat old_st[9];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) old_st[s] = ple_conv[(ulong)s * 8192u + c];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const uint src = T + s;
        ple_conv[(ulong)s * 8192u + c] = (src < 9u) ? old_st[src] : gv_norm[(ulong)(src - 9u) * 8192u + c];
    }
}

// Batched GDN Pre-Conv (K=4) + SiLU + Q/K L2-Norm (parallel over both head & token!).
// Pass A: Grid: (64, T, 1), TG: (128, 1, 1). Reads conv_st read-only.
kernel void q4_prefill_gdn_pre_bf16(
    const device bfloat* qkvz    [[buffer(0)]], // [T, stride]
    const device bfloat* conv_st [[buffer(1)]], // [3, 8192] read-only
    const device float*  conv_w  [[buffer(2)]], // [4, 8192]
    device float*        x_gdn   [[buffer(3)]], // [T, 8192]
    constant Q4PDims&    cfg     [[buffer(4)]], // a=T, b=stride
    uint2 tg   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint head = tg.x;
    const uint t = tg.y;
    if (head >= 64u || t >= cfg.a) return;
    const uint c = head * 128u + tid;
    const uint stride = cfg.b;
    const float s0 = (t < 3u) ? (float)conv_st[(ulong)t * 8192u + c] : (float)qkvz[(ulong)(t - 3u) * stride + c];
    const float s1 = (t < 2u) ? (float)conv_st[(ulong)(t + 1u) * 8192u + c] : (float)qkvz[(ulong)(t - 2u) * stride + c];
    const float s2 = (t < 1u) ? (float)conv_st[(ulong)(t + 2u) * 8192u + c] : (float)qkvz[(ulong)(t - 1u) * stride + c];
    const float s3 = (float)qkvz[(ulong)t * stride + c];
    float v = s0 * conv_w[c] + s1 * conv_w[8192u + c] + s2 * conv_w[16384u + c] + s3 * conv_w[24576u + c];
    v = (float)(bfloat)(v / (1.0f + metal::precise::exp(-v)));
    if (head < 32u) {
        threadgroup float red[4];
        float ss = simd_sum(v * v);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = (red[0] + red[1]) + (red[2] + red[3]);
        v *= metal::precise::rsqrt(ss + 1e-6f) * (head < 16u ? (1.0f / 11.313708498984761f) : 1.0f);
    }
    x_gdn[(ulong)t * 8192u + c] = v;
}

// Pass B: Update GDN conv_st[3, 8192] in-place after Pass A. Grid: (32, 1, 1), TG: (256, 1, 1).
kernel void q4_prefill_gdn_conv_update_bf16(
    const device bfloat* qkvz    [[buffer(0)]], // [T, stride]
    device bfloat*       conv_st [[buffer(1)]], // [3, 8192]
    constant Q4PDims&    cfg     [[buffer(2)]], // a=T, b=stride
    uint c [[thread_position_in_grid]]
) {
    if (c >= 8192u) return;
    const uint T = cfg.a;
    const uint stride = cfg.b;
    bfloat old_st[3] = {conv_st[c], conv_st[8192u + c], conv_st[16384u + c]};
    #pragma unroll
    for (uint s = 0u; s < 3u; ++s) {
        const uint src = T + s;
        conv_st[(ulong)s * 8192u + c] = (src < 3u) ? old_st[src] : qkvz[(ulong)(src - 3u) * stride + c];
    }
}

// Scalar GDN recurrence fallback for arbitrary T (used only when Metal 4 NAX is unavailable).
// Grid: (1, 4, 32), TG: (32, 8, 1).
kernel void q4_prefill_gdn_step_scalar_f32(
    const device float*  x         [[buffer(0)]], // [T, 8192]
    const device bfloat* ab_p      [[buffer(1)]], // [T, 64]
    const device float*  A_exp_neg [[buffer(2)]], // [32]
    const device float*  dt_bias   [[buffer(3)]], // [32]
    device float*        state_io  [[buffer(4)]], // [32, 128, 128]
    device float*        y         [[buffer(5)]], // [T, 4096]
    constant Q4PDims&    cfg       [[buffer(6)]], // a=T
    uint3 gid [[thread_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    const uint hv = gid.z;
    const uint hk = hv >> 1u;
    const uint lane = tid.x;
    const uint dv = gid.y * 4u;
    const uint vi = hv * 128u + dv;
    const uint si = vi * 128u + lane * 4u;
    float4 st[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) st[r] = *(device float4*)(state_io + si + r * 128u);
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];
    for (uint t = 0u; t < cfg.a; ++t) {
        const float sp = (float)ab_p[(ulong)t * 64u + hv] + dtb;
        const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
        const float g = metal::precise::exp(a_en * softp);
        const float beta = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)t * 64u + 32u + hv]));
        const device float* xt = x + (ulong)t * 8192u;
        const float4 k = *(const device float4*)(xt + 2048u + hk * 128u + lane * 4u);
        const float4 v = *(const device float4*)(xt + 4096u + vi);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            st[r] *= g;
            const float kv = simd_sum(dot(st[r], k));
            st[r] = fma(k, float4((v[r] - kv) * beta), st[r]);
        }
        const float4 q = *(const device float4*)(xt + hk * 128u + lane * 4u);
        float4 o;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) o[r] = simd_sum(dot(st[r], q));
        if (lane == 0u) *(device float4*)(y + (ulong)t * 4096u + vi) = o;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) *(device float4*)(state_io + si + r * 128u) = st[r];
}

// ============================================================================
// 2. Batched QSA 2-Query Exact Group Union (keep <= 512)
// ============================================================================
// Grid: (ceil(T / 2), 1, 1), TG: (256, 1, 1).
kernel void q4_prefill_qsa_union_bq2_u32(
    const device uint* group_ids [[buffer(0)]], // [T, keep]
    device uint*       u_packed  [[buffer(1)]], // [n_pairs, max_u]
    device uint*       u_counts  [[buffer(2)]], // [n_pairs]
    constant uint*     meta      [[buffer(3)]], // [T, start_pos, keep, max_u]
    uint pair [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint N_PAD = 1024u;
    const uint length = meta[0];
    const uint start_pos = meta[1];
    const uint keep = meta[2];
    const uint max_u = meta[3];
    const uint t0 = pair * 2u;
    const uint t1 = t0 + 1u;
    const bool has_q1 = t1 < length;
    const uint tail_g0 = (start_pos + t0 + 1u) >> 2u;
    const uint tail_g1 = has_q1 ? ((start_pos + t1 + 1u) >> 2u) : 0u;

    threadgroup uint tg_k[N_PAD];
    const ulong base0 = (ulong)t0 * keep;
    const ulong base1 = (ulong)t1 * keep;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint i = pass * 256u + tid;
        uint v0 = 0xFFFFFFFFu;
        if (i < keep) {
            const uint g = group_ids[base0 + i];
            if (g < tail_g0) v0 = (g << 2u) | 1u;
        }
        tg_k[i] = v0;
        uint v1 = 0xFFFFFFFFu;
        if (has_q1 && i < keep) {
            const uint g = group_ids[base1 + i];
            if (g < tail_g1) v1 = (g << 2u) | 2u;
        }
        tg_k[512u + i] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= N_PAD; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint p = pass * 256u + tid;
                const uint i0 = ((p & ~(j - 1u)) << 1u) | (p & (j - 1u));
                const uint i1 = i0 | j;
                const uint a = tg_k[i0];
                const uint b = tg_k[i1];
                const bool asc = (i0 & k) == 0u;
                if ((a > b) == asc) {
                    tg_k[i0] = b;
                    tg_k[i1] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint base4 = tid * 4u;
    uint out_v[4];
    uint is_h[4];
    uint local_cnt = 0u;
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint idx = base4 + m;
        const uint kv = tg_k[idx];
        uint h = 0u;
        uint packed = 0u;
        if (kv != 0xFFFFFFFFu) {
            const uint g = kv >> 2u;
            const bool prev_same = (idx > 0u) && ((tg_k[idx - 1u] >> 2u) == g);
            if (!prev_same) {
                h = 1u;
                uint mask = kv & 3u;
                if (idx + 1u < N_PAD) {
                    const uint nxt = tg_k[idx + 1u];
                    if (nxt != 0xFFFFFFFFu && (nxt >> 2u) == g) mask |= (nxt & 3u);
                }
                packed = (g << 2u) | mask;
            }
        }
        is_h[m] = h;
        out_v[m] = packed;
        local_cnt += h;
    }

    const uint sg_ex = simd_prefix_exclusive_sum(local_cnt);
    const uint sg_tot = simd_sum(local_cnt);
    threadgroup uint tg_sg[8];
    if (lane == 0u) tg_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_base = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_base += tg_sg[s];
    }
    uint dst = sg_base + sg_ex;
    const ulong pair_off = (ulong)pair * max_u;
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (is_h[m] != 0u) {
            u_packed[pair_off + dst] = out_v[m];
            dst += 1u;
        }
    }
    if (tid == 0u) {
        uint total_u = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) total_u += tg_sg[s];
        u_counts[pair] = total_u;
    }
}

// ============================================================================
// 3. Batched MoE Token-to-Expert Sort + Format-Grouped Unit Planner + SwiGLU
// ============================================================================
// Sorts all n_slots = T * 8 expert routes by eid in [0..255] and emits format-grouped
// uint4(eid, base, cnt, fid) work units + indirect dispatch descriptors in ONE launch!
// Grid: (1, 1, 1), TG: (256, 1, 1).
inline uint q4p_fid_bucket(uint fid) {
    return (fid < 12u) ? (fid - 4u) : (fid - 9u); // maps {4,5,6,12,13,14,15,16} -> 0..7
}

kernel void q4_prefill_moe_sort_plan_256(
    const device uint* r_eids        [[buffer(0)]], // [n_slots]
    const device uint* gu_fid        [[buffer(1)]], // [256]
    const device uint* dn_fid        [[buffer(2)]], // [256]
    device uint*       slot_order    [[buffer(3)]], // [n_slots]
    device uint*       sorted_eids   [[buffer(4)]], // [n_slots]
    device uint4*      gu_units      [[buffer(5)]], // [max_u]
    device uint4*      dn_units      [[buffer(6)]], // [max_u]
    device uint4*      indirect_args [[buffer(7)]], // [2]: [0]=GU {n_gu,16,1,n_gu}, [1]=DN {n_dn,32,1,n_dn}
    constant Q4PDims&  cfg           [[buffer(8)]], // a=n_slots, b=tile_t(32)
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_slots = cfg.a;
    const uint tile_t = cfg.b;

    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint cursor[256];
    threadgroup uint offsets[257];
    threadgroup uint tg_wsum[8];
    threadgroup uint tg_fsum[8][8];
    threadgroup uint tg_fbase[8];

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < n_slots; s += 256u) {
        const uint e = r_eids[s] & 255u;
        atomic_fetch_add_explicit(&hist[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_cnt = atomic_load_explicit(&hist[tid], memory_order_relaxed);
    const uint sg_ex = simd_prefix_exclusive_sum(my_cnt);
    const uint sg_tot = simd_sum(my_cnt);
    if (lane == 0u) tg_wsum[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_base += tg_wsum[s];
    }
    const uint off0 = sg_base + sg_ex;
    const uint off1 = off0 + my_cnt;
    offsets[tid] = off0;
    if (tid == 255u) offsets[256u] = off1;
    atomic_store_explicit(&cursor[tid], off0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < n_slots; s += 256u) {
        const uint e = r_eids[s] & 255u;
        const uint dst = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        slot_order[dst] = s;
        sorted_eids[dst] = e;
    }

    const uint my_nu = (my_cnt > 0u) ? ((my_cnt + tile_t - 1u) / tile_t) : 0u;
    const uint gf = gu_fid[tid];
    const uint df = dn_fid[tid];
    const uint gb = (my_nu > 0u) ? q4p_fid_bucket(gf) : 99u;
    const uint db = (my_nu > 0u) ? q4p_fid_bucket(df) : 99u;

    // Emit GU units grouped by format bucket
    {
        uint my_pfx = 0u;
        #pragma unroll
        for (uint fb = 0u; fb < 8u; ++fb) {
            const uint u_f = (gb == fb) ? my_nu : 0u;
            const uint pfx = simd_prefix_exclusive_sum(u_f);
            const uint ws = simd_sum(u_f);
            if (lane == 0u) tg_fsum[fb][sg] = ws;
            if (gb == fb) my_pfx = pfx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            #pragma unroll
            for (uint fb = 0u; fb < 8u; ++fb) {
                tg_fbase[fb] = acc;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) acc += tg_fsum[fb][s];
            }
            indirect_args[0] = uint4(acc, 16u, 1u, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_nu > 0u) {
            uint dst = tg_fbase[gb] + my_pfx;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) dst += tg_fsum[gb][s];
            }
            for (uint b = off0; b < off1; b += tile_t) {
                gu_units[dst++] = uint4(tid, b, min(tile_t, off1 - b), gf);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit DN units grouped by format bucket
    {
        uint my_pfx = 0u;
        #pragma unroll
        for (uint fb = 0u; fb < 8u; ++fb) {
            const uint u_f = (db == fb) ? my_nu : 0u;
            const uint pfx = simd_prefix_exclusive_sum(u_f);
            const uint ws = simd_sum(u_f);
            if (lane == 0u) tg_fsum[fb][sg] = ws;
            if (db == fb) my_pfx = pfx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            #pragma unroll
            for (uint fb = 0u; fb < 8u; ++fb) {
                tg_fbase[fb] = acc;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) acc += tg_fsum[fb][s];
            }
            indirect_args[1] = uint4(acc, 32u, 1u, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_nu > 0u) {
            uint dst = tg_fbase[db] + my_pfx;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) dst += tg_fsum[db][s];
            }
            for (uint b = off0; b < off1; b += tile_t) {
                dn_units[dst++] = uint4(tid, b, min(tile_t, off1 - b), df);
            }
        }
    }
}

// Sorted-order SwiGLU + RHT-512 (Packed FP32 sign table, exact match to lamq_swiglu_rht512_f16).
// Grid: (n_slots, 1, 1), TG: (256, 1, 1).
kernel void q4_prefill_swiglu_rht512_f16(
    const device float* gu          [[buffer(0)]], // [n_slots, 1024] sorted
    const device float* s_dn        [[buffer(1)]], // [256, 512]
    const device uint*  sorted_eids [[buffer(2)]], // [n_slots]
    device half*        y           [[buffer(3)]], // [n_slots, 512] sorted
    uint idx  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint eid = sorted_eids[idx];
    const device float* sp = s_dn + (ulong)eid * 512u;
    const uint base = tid * 2u;
    const device float* gp = gu + (ulong)idx * 1024u;
    const device float* up = gp + 512u;
    const float g0 = (float)(bfloat)gp[base];
    const float u0 = (float)(bfloat)up[base];
    float v0 = (float)(bfloat)((g0 / (1.0f + metal::precise::exp(-g0))) * u0) * sp[base];
    const float g1 = (float)(bfloat)gp[base + 1u];
    const float u1 = (float)(bfloat)up[base + 1u];
    float v1 = (float)(bfloat)((g1 / (1.0f + metal::precise::exp(-g1))) * u1) * sp[base + 1u];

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
        device half* yp = y + (ulong)idx * 512u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) yp[s * 64u + tid] = (half)(w[s] * INV_S);
    }
}

// Sorted-order SwiGLU + RHT-512 (Split 1-bit packed signs, exact match to q4_swiglu_rht512_bits_sub_f16).
// Grid: (n_sub, 1, 1), TG: (256, 1, 1).
kernel void q4_prefill_swiglu_rht512_bits_f16(
    const device float* gu          [[buffer(0)]], // [n_sub, 1024] sorted
    const device uint*  s_bits      [[buffer(1)]], // bit-packed uint32 signs
    const device uint*  sign_offs   [[buffer(2)]], // [n_exp] uint32 word offset
    const device uint*  sorted_eids [[buffer(3)]], // [n_sub] local/global eid for sign_offs[]
    device half*        y           [[buffer(4)]], // [n_sub, 512] sorted
    uint idx  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint eid = sorted_eids[idx];
    const uint base = tid * 2u;
    const uint sw = s_bits[sign_offs[eid] + (base >> 5u)];
    const float s0 = ((sw >> (base & 31u)) & 1u) ? 1.0f : -1.0f;
    const float s1 = ((sw >> ((base + 1u) & 31u)) & 1u) ? 1.0f : -1.0f;

    const device float* gp = gu + (ulong)idx * 1024u;
    const device float* up = gp + 512u;
    const bfloat g0 = bfloat(gp[base]), g1 = bfloat(gp[base + 1u]);
    const bfloat u0 = bfloat(up[base]), u1 = bfloat(up[base + 1u]);
    float v0 = float(q4p_silu_bf16(g0) * u0) * s0;
    float v1 = float(q4p_silu_bf16(g1) * u1) * s1;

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
        device half* yp = y + (ulong)idx * 512u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) yp[s * 64u + tid] = (half)(w[s] * INV_S);
    }
}

#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;

// ============================================================================
// 4. Metal 4 NAX Large-Tile Linear GEMMs (BM=64, BN=64, BK=64 -> 4x less DRAM!)
// ============================================================================

template <typename OutT>
inline void impl_q4p_nax_bf16_gemm(
    const device bfloat* X,
    const device bfloat* W,
    device OutT*         Y,
    Q4PDims              d,
    uint2                tg,
    uint                 tid,
    threadgroup bfloat*  tg_x, // [64 * 64]
    threadgroup bfloat*  tg_w  // [64 * 64]
) {
    const uint T = d.a, M = d.b, K = d.c;
    const uint t0 = tg.y * 64u;
    const uint m0 = tg.x * 64u;
    if (t0 >= T || m0 >= M) return;
    const uint rows = min(64u, T - t0);
    const uint cols = min(64u, M - m0);
    const uint gpr = K >> 6u;

    const uint local_r = tid >> 1u; // 0..63
    const uint half_c = tid & 1u;   // 0..1 (32 elems per thread)
    const bool valid_x = local_r < rows;
    const bool valid_w = local_r < cols;

    using ext_t = extents<int, 64, 64>;
    using str_t = array<int64_t, 2>;
    using tg_t = tensor<threadgroup bfloat, ext_t, tensor_inline>;

    tg_t tX(tg_x, ext_t(), str_t{1, 64});
    tg_t tW(tg_w, ext_t(), str_t{1, 64});

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) if (D.is_valid_element(i)) D[i] = 0.0f;

    for (uint g = 0u; g < gpr; ++g) {
        const uint k_off = g * 64u + half_c * 32u;
        threadgroup bfloat4* dx = (threadgroup bfloat4*)(tg_x + local_r * 64u + half_c * 32u);
        threadgroup bfloat4* dw = (threadgroup bfloat4*)(tg_w + local_r * 64u + half_c * 32u);
        if (valid_x) {
            const device bfloat4* sx = (const device bfloat4*)(X + (ulong)(t0 + local_r) * K + k_off);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dx[i] = sx[i];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dx[i] = bfloat4(0.0bf);
        }
        if (valid_w) {
            const device bfloat4* sw = (const device bfloat4*)(W + (ulong)(m0 + local_r) * K + k_off);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dw[i] = sw[i];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dw[i] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint col = (uint)idx[0], tok = (uint)idx[1];
            if (tok < rows && col < cols) {
                Y[(ulong)(t0 + tok) * M + (m0 + col)] = (OutT)D[i];
            }
        }
    }
}

kernel void q4_prefill_nax_bf16_gemm(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Q4PDims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup bfloat tg_x[64u * 64u];
    alignas(16) threadgroup bfloat tg_w[64u * 64u];
    impl_q4p_nax_bf16_gemm<bfloat>(X, W, Y, d, tg, tid, tg_x, tg_w);
}

kernel void q4_prefill_nax_router_bf16_f32(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant Q4PDims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup bfloat tg_x[64u * 64u];
    alignas(16) threadgroup bfloat tg_w[64u * 64u];
    impl_q4p_nax_bf16_gemm<float>(X, W, Y, d, tg, tid, tg_x, tg_w);
}

// Quantized Q8/Q6/Q5/Q4 (group_size=64) NAX GEMM (BM=64, BN=64, BK=64, 16 KiB SRAM).
// Grid: (ceil(M / 64), ceil(T / 64), 1), TG: (128, 1, 1).
template <uint BITS>
inline void impl_q4p_nax_quant_g64_gemm(
    const device bfloat* X,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat*       Y,
    Q4PDims              d,
    uint2                tg,
    uint                 tid,
    threadgroup bfloat*  tg_x, // [64 * 64]
    threadgroup bfloat*  tg_w  // [64 * 64]
) {
    const uint T = d.a, M = d.b, K = d.c;
    const uint t0 = tg.y * 64u;
    const uint m0 = tg.x * 64u;
    if (t0 >= T || m0 >= M) return;
    const uint rows = min(64u, T - t0);
    const uint cols = min(64u, M - m0);
    const uint gpr = K >> 6u;

    const uint local_r = tid >> 1u;
    const uint half_c = tid & 1u;
    const uint row_idx = m0 + local_r;
    const bool valid_x = local_r < rows;
    const bool valid_r = row_idx < M;

    using ext_t = extents<int, 64, 64>;
    using str_t = array<int64_t, 2>;
    using tg_t = tensor<threadgroup bfloat, ext_t, tensor_inline>;

    tg_t tX(tg_x, ext_t(), str_t{1, 64});
    tg_t tW(tg_w, ext_t(), str_t{1, 64});

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto D = op.get_destination_cooperative_tensor<tg_t, tg_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) if (D.is_valid_element(i)) D[i] = 0.0f;

    const uint wpr = (BITS == 8u) ? (K >> 2u) : ((BITS == 6u) ? ((K * 3u) >> 4u) : ((BITS == 5u) ? ((K * 5u) >> 5u) : (K >> 3u)));

    for (uint g = 0u; g < gpr; ++g) {
        threadgroup bfloat4* dx = (threadgroup bfloat4*)(tg_x + local_r * 64u + half_c * 32u);
        if (valid_x) {
            const device bfloat4* sx = (const device bfloat4*)(X + (ulong)(t0 + local_r) * K + g * 64u + half_c * 32u);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dx[i] = sx[i];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dx[i] = bfloat4(0.0bf);
        }

        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w + local_r * 64u + half_c * 32u);
        if (valid_r) {
            const float s = (float)scales[(ulong)row_idx * gpr + g];
            const float b = (float)biases[(ulong)row_idx * gpr + g];
            if constexpr (BITS == 8u) {
                const device uint4* wp = (const device uint4*)(wq + (ulong)row_idx * wpr + g * 16u + half_c * 8u);
                const uint4 p0 = wp[0], p1 = wp[1];
                const uint ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uint w = ws[i];
                    dst[i] = bfloat4(fma(float4((float)(w & 255u), (float)((w >> 8u) & 255u), (float)((w >> 16u) & 255u), (float)(w >> 24u)), s, b));
                }
            } else if constexpr (BITS == 6u) {
                const device uint* wp = wq + (ulong)row_idx * wpr + g * 12u + half_c * 6u;
                #pragma unroll
                for (uint p = 0u; p < 2u; ++p) {
                    float4 q0, q1, q2, q3;
                    q4p_unpack_q6_16_raw(wp[p * 3u], wp[p * 3u + 1u], wp[p * 3u + 2u], q0, q1, q2, q3);
                    dst[p * 4u + 0u] = bfloat4(fma(q0, s, b));
                    dst[p * 4u + 1u] = bfloat4(fma(q1, s, b));
                    dst[p * 4u + 2u] = bfloat4(fma(q2, s, b));
                    dst[p * 4u + 3u] = bfloat4(fma(q3, s, b));
                }
            } else if constexpr (BITS == 5u) {
                const device uint* wp = wq + (ulong)row_idx * wpr + g * 10u + half_c * 5u;
                const uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3], u4 = wp[4];
                float4 q0, q1, q2, q3;
                q4p_unpack_q5_16_raw(u0, u1, u2, q0, q1, q2, q3);
                dst[0u] = bfloat4(fma(q0, s, b)); dst[1u] = bfloat4(fma(q1, s, b));
                dst[2u] = bfloat4(fma(q2, s, b)); dst[3u] = bfloat4(fma(q3, s, b));
                q4p_unpack_q5_16_raw((u2 >> 16u) | (u3 << 16u), (u3 >> 16u) | (u4 << 16u), u4 >> 16u, q0, q1, q2, q3);
                dst[4u] = bfloat4(fma(q0, s, b)); dst[5u] = bfloat4(fma(q1, s, b));
                dst[6u] = bfloat4(fma(q2, s, b)); dst[7u] = bfloat4(fma(q3, s, b));
            } else {
                const uint4 p = *(const device uint4*)(wq + (ulong)row_idx * wpr + g * 8u + half_c * 4u);
                const uint ws[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint w = ws[i];
                    dst[i * 2u + 0u] = bfloat4(fma(float4(ushort4(w, w >> 4u, w >> 8u, w >> 12u) & ushort(15u)), s, b));
                    dst[i * 2u + 1u] = bfloat4(fma(float4(ushort4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & ushort(15u)), s, b));
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const uint col = (uint)idx[0], tok = (uint)idx[1];
            if (tok < rows && col < cols) {
                Y[(ulong)(t0 + tok) * M + (m0 + col)] = (bfloat)D[i];
            }
        }
    }
}

kernel void q4_prefill_nax_q8_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Q4PDims& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup bfloat tg_x[64u * 64u]; alignas(16) threadgroup bfloat tg_w[64u * 64u]; impl_q4p_nax_quant_g64_gemm<8u>(X, wq, scales, biases, Y, d, tg, tid, tg_x, tg_w); }

kernel void q4_prefill_nax_q6_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Q4PDims& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup bfloat tg_x[64u * 64u]; alignas(16) threadgroup bfloat tg_w[64u * 64u]; impl_q4p_nax_quant_g64_gemm<6u>(X, wq, scales, biases, Y, d, tg, tid, tg_x, tg_w); }

kernel void q4_prefill_nax_q5_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Q4PDims& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup bfloat tg_x[64u * 64u]; alignas(16) threadgroup bfloat tg_w[64u * 64u]; impl_q4p_nax_quant_g64_gemm<5u>(X, wq, scales, biases, Y, d, tg, tid, tg_x, tg_w); }

kernel void q4_prefill_nax_q4_g64_gemm(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant Q4PDims& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup bfloat tg_x[64u * 64u]; alignas(16) threadgroup bfloat tg_w[64u * 64u]; impl_q4p_nax_quant_g64_gemm<4u>(X, wq, scales, biases, Y, d, tg, tid, tg_x, tg_w); }

// ============================================================================
// 5. Fused NAX Hyper-Connection Up + 4-Stream Mix (Zero [T, 8192] Intermediate!)
// ============================================================================
// Grid: (32, ceil(T / 64), 1), TG: (128, 1, 1). Uses 16 KiB SRAM total by aliasing tg_s with tg_w+tg_x.
template <uint BITS, typename AccT>
inline void impl_q4p_hc_up_mix_nax(
    const device bfloat* mix_w,   // [T, 256]
    const device void*   w0_ptr,  // dense bfloat[8192,256] if BITS==16, else uint wq
    const device bfloat* scales,  // [8192, 4] (unused if BITS==16)
    const device bfloat* biases,  // [8192, 4] (unused if BITS==16)
    const device bfloat* h_norm,  // [T, 8192]
    device bfloat*       mixed,   // [T, 2048]
    Q4PDims              cfg,     // a=T
    uint2                tg,
    uint                 tid,
    threadgroup float*   tg_buf   // [64 * 64] = 16 KiB
) {
    const uint T_len = cfg.a;
    constexpr uint H = 2048u, GPR = 4u;
    const uint h0 = tg.x * 64u;
    const uint t0 = tg.y * 64u;
    if (h0 >= H || t0 >= T_len) return;
    const uint rows = min(64u, T_len - t0);

    threadgroup bfloat* tg_w = (threadgroup bfloat*)tg_buf;            // 8 KiB
    threadgroup bfloat* tg_x = ((threadgroup bfloat*)tg_buf) + 4096u;  // 8 KiB
    const uint local_r = tid >> 1u;
    const uint half_c = tid & 1u;
    const bool valid_x = local_r < rows;

    using ext_t = extents<int, 64, 64>;
    using str_t = array<int64_t, 2>;
    using tg_bf_t = tensor<threadgroup bfloat, ext_t, tensor_inline>;
    using tg_f_t = tensor<threadgroup float, ext_t, tensor_inline>;

    tg_bf_t tX(tg_x, ext_t(), str_t{1, 64});
    tg_bf_t tW(tg_w, ext_t(), str_t{1, 64});
    tg_f_t tS(tg_buf, ext_t(), str_t{1, 64});

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cUp = op.get_destination_cooperative_tensor<tg_bf_t, tg_bf_t, float>();

    const uint tok_g = tid >> 4u;      // 0..7
    const uint h_q = (tid & 15u) * 4u; // 0, 4, ..., 60
    vec<AccT, 4> acc[8];
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) acc[p] = vec<AccT, 4>(0);

    const uint wpr = (BITS == 8u) ? 64u : ((BITS == 6u) ? 48u : 32u);
    const device uint* wq = (const device uint*)w0_ptr;
    const device bfloat* w_bf16 = (const device bfloat*)w0_ptr;

    for (uint c = 0u; c < 4u; ++c) {
        #pragma unroll
        for (uint16_t i = 0; i < cUp.get_capacity(); ++i) if (cUp.is_valid_element(i)) cUp[i] = 0.0f;
        const uint row_idx = c * H + h0 + local_r;
        for (uint g = 0u; g < GPR; ++g) {
            threadgroup bfloat4* dx = (threadgroup bfloat4*)(tg_x + local_r * 64u + half_c * 32u);
            if (valid_x) {
                const device bfloat4* sx = (const device bfloat4*)(mix_w + (ulong)(t0 + local_r) * 256u + g * 64u + half_c * 32u);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dx[i] = sx[i];
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dx[i] = bfloat4(0.0bf);
            }
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w + local_r * 64u + half_c * 32u);
            if constexpr (BITS == 16u) {
                const device bfloat4* sw = (const device bfloat4*)(w_bf16 + (ulong)row_idx * 256u + g * 64u + half_c * 32u);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dst[i] = sw[i];
            } else {
                const float s = (float)scales[(ulong)row_idx * GPR + g];
                const float b = (float)biases[(ulong)row_idx * GPR + g];
                if constexpr (BITS == 8u) {
                    const device uint4* wp = (const device uint4*)(wq + (ulong)row_idx * wpr + g * 16u + half_c * 8u);
                    const uint4 p0 = wp[0], p1 = wp[1];
                    const uint ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint w = ws[i];
                        dst[i] = bfloat4(fma(float4((float)(w & 255u), (float)((w >> 8u) & 255u), (float)((w >> 16u) & 255u), (float)(w >> 24u)), s, b));
                    }
                } else if constexpr (BITS == 6u) {
                    const device uint* wp = wq + (ulong)row_idx * wpr + g * 12u + half_c * 6u;
                    #pragma unroll
                    for (uint p = 0u; p < 2u; ++p) {
                        float4 q0, q1, q2, q3;
                        q4p_unpack_q6_16_raw(wp[p * 3u], wp[p * 3u + 1u], wp[p * 3u + 2u], q0, q1, q2, q3);
                        dst[p * 4u + 0u] = bfloat4(fma(q0, s, b));
                        dst[p * 4u + 1u] = bfloat4(fma(q1, s, b));
                        dst[p * 4u + 2u] = bfloat4(fma(q2, s, b));
                        dst[p * 4u + 3u] = bfloat4(fma(q3, s, b));
                    }
                } else {
                    const uint4 p = *(const device uint4*)(wq + (ulong)row_idx * wpr + g * 8u + half_c * 4u);
                    const uint ws[4] = {p.x, p.y, p.z, p.w};
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint w = ws[i];
                        dst[i * 2u + 0u] = bfloat4(fma(float4(ushort4(w, w >> 4u, w >> 8u, w >> 12u) & ushort(15u)), s, b));
                        dst[i * 2u + 1u] = bfloat4(fma(float4(ushort4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & ushort(15u)), s, b));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tX, tW, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cUp.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const uint tl = p * 8u + tok_g;
            const uint tok = t0 + tl;
            if (tok < T_len) {
                const float4 uv = float4(bfloat4(*(const threadgroup float4*)(tg_buf + tl * 64u + h_q)));
                const bfloat4 hv = *(const device bfloat4*)(h_norm + (ulong)tok * 8192u + (ulong)c * H + h0 + h_q);
                if constexpr (BITS == 6u || BITS == 4u) {
                    acc[p] = q4p_hc_add_bf16(acc[p], uv, hv);
                } else {
                    const float4 wv = float4(1.0f) / (float4(1.0f) + metal::precise::exp(-uv));
                    acc[p] = fma(wv, float4(hv), acc[p]);
                }
            }
        }
        if (c < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        const uint tl = p * 8u + tok_g;
        const uint tok = t0 + tl;
        if (tok < T_len) {
            *(device bfloat4*)(mixed + (ulong)tok * H + h0 + h_q) = bfloat4(acc[p] * AccT(0.25f));
        }
    }
}

kernel void q4_prefill_hc_up_mix_nax_q6(
    const device bfloat* mix_w [[buffer(0)]], const device void* w0 [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    constant Q4PDims& cfg [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup float tg_buf[64u * 64u]; impl_q4p_hc_up_mix_nax<6u, bfloat>(mix_w, w0, sc, bi, h_norm, mixed, cfg, tg, tid, tg_buf); }

kernel void q4_prefill_hc_up_mix_nax_q8(
    const device bfloat* mix_w [[buffer(0)]], const device void* w0 [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    constant Q4PDims& cfg [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup float tg_buf[64u * 64u]; impl_q4p_hc_up_mix_nax<8u, float>(mix_w, w0, sc, bi, h_norm, mixed, cfg, tg, tid, tg_buf); }

kernel void q4_prefill_hc_up_mix_nax_q4(
    const device bfloat* mix_w [[buffer(0)]], const device void* w0 [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    constant Q4PDims& cfg [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup float tg_buf[64u * 64u]; impl_q4p_hc_up_mix_nax<4u, bfloat>(mix_w, w0, sc, bi, h_norm, mixed, cfg, tg, tid, tg_buf); }

kernel void q4_prefill_hc_up_mix_nax_bf16(
    const device bfloat* mix_w [[buffer(0)]], const device void* w0 [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    const device bfloat* h_norm [[buffer(4)]], device bfloat* mixed [[buffer(5)]],
    constant Q4PDims& cfg [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { alignas(16) threadgroup float tg_buf[64u * 64u]; impl_q4p_hc_up_mix_nax<16u, float>(mix_w, w0, sc, bi, h_norm, mixed, cfg, tg, tid, tg_buf); }

// ============================================================================
// 6. Chunkwise WY-Representation Metal 4 NAX GDN Recurrence (C=32, HK=16, HV=32, D=128)
// ============================================================================

// Stage 1: Build lower-triangular inverse T_h, causal AQK_h, decay factors, and packed K_h / Q_h.
// Grid: (n_chunks, 32, 1), TG: (128, 1, 1).
kernel void q4_prefill_gdn_chunk_s1_c32(
    const device float*  x         [[buffer(0)]], // [T, 8192]
    const device bfloat* ab_p      [[buffer(1)]], // [T, 64]
    const device float*  A_exp_neg [[buffer(2)]], // [32]
    const device float*  dt_bias   [[buffer(3)]], // [32]
    device half*         T_h       [[buffer(4)]], // [32, nc, 32, 32]
    device half*         AQK_h     [[buffer(5)]], // [32, nc, 32, 32]
    device float*        factors   [[buffer(6)]], // [32, nc, 32, 4]
    device half*         K_h       [[buffer(7)]], // [16, nc*32, 128]
    device half*         Q_h       [[buffer(8)]], // [16, nc*32, 128]
    constant Q4PDims&    cfg       [[buffer(9)]], // a=T
    uint2 tg  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    constexpr uint HK = 16u, HV = 32u, D = 128u, CD = 8192u;
    const uint c = tg.x;
    const uint hv = tg.y;
    const uint hk = hv >> 1u;
    const bool write_qk = (hv == hk * 2u);
    const uint T_len = cfg.a;
    const uint n_chunks = (T_len + 31u) >> 5u;
    if (c >= n_chunks || hv >= HV) return;
    const uint t_base = c * 32u;
    const uint t_cnt = (t_base < T_len) ? min(32u, T_len - t_base) : 0u;

    alignas(16) threadgroup half  tg_K[32u * 128u];
    alignas(16) threadgroup half  tg_Q[32u * 128u];
    threadgroup float tg_L[32u * 32u];
    threadgroup float tg_A[256u];
    threadgroup float tg_g[32u];
    threadgroup float tg_cs[32u];
    threadgroup float tg_beta[32u];

    if (tid < 32u) {
        const uint tok = t_base + tid;
        if (tok < T_len) {
            const float sp = (float)ab_p[(ulong)tok * 64u + hv] + dt_bias[hv];
            const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
            tg_g[tid] = A_exp_neg[hv] * softp;
            tg_beta[tid] = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)tok * 64u + 32u + hv]));
        } else {
            tg_g[tid] = 0.0f;
            tg_beta[tid] = 0.0f;
        }
    }
    const uint q_off = hk * D;
    const uint k_off = HK * D + hk * D;
    const ulong pack_base = ((ulong)hk * (n_chunks * 32u) + t_base) * D;
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        const uint idx4 = tid + p * 128u;
        const uint r = idx4 >> 5u;
        const uint c4 = (idx4 & 31u) * 4u;
        const uint tok = t_base + r;
        half4 kh = half4(0.0h), qh = half4(0.0h);
        if (tok < T_len) {
            kh = half4(clamp(*(const device float4*)(x + (ulong)tok * CD + k_off + c4), -65504.0f, 65504.0f));
            qh = half4(clamp(*(const device float4*)(x + (ulong)tok * CD + q_off + c4), -65504.0f, 65504.0f));
        }
        *(threadgroup half4*)(tg_K + r * 128u + c4) = kh;
        *(threadgroup half4*)(tg_Q + r * 128u + c4) = qh;
        if (write_qk) {
            *(device half4*)(K_h + pack_base + r * 128u + c4) = kh;
            *(device half4*)(Q_h + pack_base + r * 128u + c4) = qh;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        tg_cs[tid] = simd_prefix_inclusive_sum(tg_g[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tKf = metal::tensor<threadgroup half, metal::extents<int, 128, 32>, metal::tensor_inline>(tg_K, metal::extents<int, 128, 32>());
    auto tQf = metal::tensor<threadgroup half, metal::extents<int, 128, 32>, metal::tensor_inline>(tg_Q, metal::extents<int, 128, 32>());
    auto k0 = tKf.slice<32, 32>(0, 0);
    auto q0 = tQf.slice<32, 32>(0, 0);
    auto cKK = op.get_destination_cooperative_tensor<decltype(k0), decltype(k0), float>();
    auto cQK = op.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) { cKK[i] = 0.0f; cQK[i] = 0.0f; }
    #pragma unroll
    for (uint dk = 0u; dk < 128u; dk += 32u) {
        auto tk = tKf.slice<32, 32>(int(dk), 0);
        auto tq = tQf.slice<32, 32>(int(dk), 0);
        op.run(tk, tk, cKK);
        op.run(tq, tk, cQK);
    }

    const ulong blk_off = ((ulong)hv * n_chunks + c) * 1024ul;
    #pragma unroll
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
        auto idx = cKK.get_multidimensional_index(i);
        const uint j = (uint)idx[0], r = (uint)idx[1];
        float l_val = (r == j) ? 1.0f : 0.0f;
        float aqk_val = 0.0f;
        if (r < t_cnt && j <= r) {
            const float decay_rj = metal::precise::exp(tg_cs[r] - tg_cs[j]);
            aqk_val = decay_rj * cQK[i];
            if (r > j) l_val = tg_beta[r] * decay_rj * cKK[i];
        }
        tg_L[r * 32u + j] = l_val;
        AQK_h[blk_off + r * 32u + j] = (half)clamp(aqk_val, -65504.0f, 65504.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Blockwise 32x32 unit-lower-triangular inversion: 8x8 -> 16x16 -> 32x32
    if (tid < 32u) {
        const uint blk = tid >> 3u, c_loc = tid & 7u, b0 = blk * 8u;
        float col_t[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) col_t[r] = (r == c_loc) ? 1.0f : 0.0f;
        for (uint r = c_loc + 1u; r < 8u; ++r) {
            float s = 0.0f;
            for (uint k_i = c_loc; k_i < r; ++k_i) s -= tg_L[(b0 + r) * 32u + (b0 + k_i)] * col_t[k_i];
            col_t[r] = s;
        }
        #pragma unroll
        for (uint r = c_loc + 1u; r < 8u; ++r) tg_L[(b0 + r) * 32u + (b0 + c_loc)] = col_t[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint blk = tid >> 6u, rem = tid & 63u, r = rem >> 3u, col = rem & 7u, off = blk * 16u;
        float acc = 0.0f;
        for (uint k_i = col; k_i < 8u; ++k_i) acc += tg_L[(off + 8u + r) * 32u + (off + k_i)] * tg_L[(off + k_i) * 32u + (off + col)];
        tg_A[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint blk = tid >> 6u, rem = tid & 63u, r = rem >> 3u, col = rem & 7u, off = blk * 16u;
        float acc = 0.0f;
        for (uint k_i = 0u; k_i <= r; ++k_i) acc -= tg_L[(off + 8u + r) * 32u + (off + 8u + k_i)] * tg_A[blk * 64u + k_i * 8u + col];
        tg_L[(off + 8u + r) * 32u + (off + col)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint idx = tid + p * 128u, r = idx >> 4u, col = idx & 15u;
        float acc = 0.0f;
        for (uint k_i = col; k_i < 16u; ++k_i) acc += tg_L[(16u + r) * 32u + k_i] * tg_L[k_i * 32u + col];
        tg_A[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint idx = tid + p * 128u, r = idx >> 4u, col = idx & 15u;
        float acc = 0.0f;
        for (uint k_i = 0u; k_i <= r; ++k_i) acc -= tg_L[(16u + r) * 32u + (16u + k_i)] * tg_A[k_i * 16u + col];
        tg_L[(16u + r) * 32u + col] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        const uint idx = tid + p * 128u;
        T_h[blk_off + idx] = (half)clamp(tg_L[idx], -65504.0f, 65504.0f);
    }
    if (tid < 32u) {
        const float cs_end = (t_cnt > 0u) ? tg_cs[t_cnt - 1u] : 0.0f;
        device float* f_dst = factors + (((ulong)hv * n_chunks + c) * 32ul + tid) * 4ul;
        f_dst[0] = tg_beta[tid];
        f_dst[1] = (tid < t_cnt) ? metal::precise::exp(tg_cs[tid]) : 0.0f;
        f_dst[2] = (tid < t_cnt) ? metal::precise::exp(cs_end - tg_cs[tid]) : 0.0f;
        f_dst[3] = metal::precise::exp(cs_end);
    }
}

// Stage 2: Chunkwise state evolution & output (updates state_io [32, 128, 128] IN-PLACE!).
// Grid: (128, 1, 1), TG: (128, 1, 1) -> 32 heads x 4 dv-tiles of 32.
kernel void q4_prefill_gdn_chunk_s2_c32(
    const device float* x        [[buffer(0)]], // [T, 8192]
    const device half*  T_h      [[buffer(1)]], // [32, nc, 32, 32]
    const device half*  AQK_h    [[buffer(2)]], // [32, nc, 32, 32]
    const device float* factors  [[buffer(3)]], // [32, nc, 32, 4]
    const device half*  K_h      [[buffer(4)]], // [16, nc*32, 128]
    const device half*  Q_h      [[buffer(5)]], // [16, nc*32, 128]
    device float*       state_io [[buffer(6)]], // [32, 128, 128] in-place!
    device float*       y_out    [[buffer(7)]], // [T, 4096]
    constant Q4PDims&   cfg      [[buffer(8)]], // a=T
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    constexpr uint HK = 16u, HV = 32u, D = 128u, CD = 8192u;
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint hv = gid >> 2u;
    const uint v0 = (gid & 3u) * 32u;
    if (hv >= HV) return;
    const uint hk = hv >> 1u;
    const uint T_len = cfg.a;
    const uint n_chunks = (T_len + 31u) >> 5u;

    threadgroup half  tg_S[128u * 32u];
    threadgroup half  tg_B[32u * 32u];
    threadgroup half  tg_U[32u * 32u];
    threadgroup float tg_F[32u * 32u];
    threadgroup float tg_f[32u * 4u];

    constexpr auto desc_mm = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mm, execution_simdgroups<4>> op_mm;
    constexpr auto desc_su = matmul2d_descriptor(32, 32, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_su, execution_simdgroup> op_su;

    auto tS_full = metal::tensor<threadgroup half, metal::extents<int, 32, 128>, metal::tensor_inline>(tg_S, metal::extents<int, 32, 128>());
    auto tB = metal::tensor<threadgroup half, metal::extents<int, 32, 32>, metal::tensor_inline>(tg_B, metal::extents<int, 32, 32>());
    auto tU = metal::tensor<threadgroup half, metal::extents<int, 32, 32>, metal::tensor_inline>(tg_U, metal::extents<int, 32, 32>());
    auto tF = metal::tensor<threadgroup float, metal::extents<int, 32, 32>, metal::tensor_inline>(tg_F, metal::extents<int, 32, 32>());

    auto tK_all = metal::tensor<device half, metal::extents<int, 128, metal::dynamic_extent>, metal::tensor_inline>(
        (device half*)(K_h + (ulong)hk * (n_chunks * 32u) * 128ul), metal::extents<int, 128, metal::dynamic_extent>(int(n_chunks * 32u))
    );
    auto tQ_all = metal::tensor<device half, metal::extents<int, 128, metal::dynamic_extent>, metal::tensor_inline>(
        (device half*)(Q_h + (ulong)hk * (n_chunks * 32u) * 128ul), metal::extents<int, 128, metal::dynamic_extent>(int(n_chunks * 32u))
    );

    auto ks_i = tK_all.slice<32, 32>(int(sg_id * 32u), 0);
    auto cT_S = op_su.get_destination_cooperative_tensor<decltype(ks_i), decltype(tB), float>();
    device float* st_ptr = state_io + ((ulong)hv * D + v0) * D;
    for (uint s = 0u; s < 4u; ++s) {
        #pragma unroll
        for (uint dv_l = sg_id; dv_l < 32u; dv_l += 4u) {
            const float v = st_ptr[(ulong)dv_l * D + s * 32u + lane];
            tg_F[lane * 32u + dv_l] = v;
            tg_S[(s * 32u + lane) * 32u + dv_l] = (half)clamp(v, -65504.0f, 65504.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == s) cT_S.load(tF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint v_off = 2u * HK * D + hv * D + v0;

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint t_base = c * 32u;
        tg_f[tid] = factors[((ulong)hv * n_chunks + c) * 128ul + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto k0 = tK_all.slice<32, 32>(0, int(t_base));
        auto s0 = tS_full.slice<32, 32>(0, 0);
        auto cKS = op_mm.get_destination_cooperative_tensor<decltype(k0), decltype(s0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cKS.get_capacity(); ++i) if (cKS.is_valid_element(i)) cKS[i] = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 128u; d += 32u) {
            auto kd = tK_all.slice<32, 32>(int(d), int(t_base));
            auto sd = tS_full.slice<32, 32>(0, int(d));
            op_mm.run(kd, sd, cKS);
        }
        cKS.store(tF);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = sg_id; r < 32u; r += 4u) {
            const uint tok = t_base + r;
            float val = 0.0f;
            if (tok < T_len) {
                val = tg_f[r * 4u + 0u] * (x[(ulong)tok * CD + v_off + lane] - tg_f[r * 4u + 1u] * tg_F[r * 32u + lane]);
            }
            tg_B[r * 32u + lane] = (half)clamp(val, -65504.0f, 65504.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tT_dev = metal::tensor<device half, metal::extents<int, 32, 32>, metal::tensor_inline>(
            (device half*)(T_h + ((ulong)hv * n_chunks + c) * 1024ul), metal::extents<int, 32, 32>()
        );
        auto cU = op_mm.get_destination_cooperative_tensor<decltype(tT_dev), decltype(tB), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) cU[i] = 0.0f;
        op_mm.run(tT_dev, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            const uint col = (uint)idx[0], row = (uint)idx[1];
            const float u = cU[i];
            tg_U[row * 32u + col] = (half)clamp(u, -65504.0f, 65504.0f);
            tg_B[row * 32u + col] = (half)clamp(u * tg_f[row * 4u + 2u], -65504.0f, 65504.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto q0 = tQ_all.slice<32, 32>(0, int(t_base));
        auto cQS = op_mm.get_destination_cooperative_tensor<decltype(q0), decltype(s0), float>();
        auto tAQK_dev = metal::tensor<device half, metal::extents<int, 32, 32>, metal::tensor_inline>(
            (device half*)(AQK_h + ((ulong)hv * n_chunks + c) * 1024ul), metal::extents<int, 32, 32>()
        );
        auto cAU = op_mm.get_destination_cooperative_tensor<decltype(tAQK_dev), decltype(tU), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cQS.get_capacity(); ++i) if (cQS.is_valid_element(i)) { cQS[i] = 0.0f; cAU[i] = 0.0f; }
        #pragma unroll
        for (uint d = 0u; d < 128u; d += 32u) {
            auto qd = tQ_all.slice<32, 32>(int(d), int(t_base));
            auto sd = tS_full.slice<32, 32>(0, int(d));
            op_mm.run(qd, sd, cQS);
        }
        op_mm.run(tAQK_dev, tU, cAU);
        #pragma unroll
        for (uint16_t i = 0; i < cQS.get_capacity(); ++i) if (cQS.is_valid_element(i)) {
            auto idx = cQS.get_multidimensional_index(i);
            const uint col = (uint)idx[0], row = (uint)idx[1];
            const uint tok = t_base + row;
            if (tok < T_len) y_out[(ulong)tok * (HV * D) + hv * D + v0 + col] = tg_f[row * 4u + 1u] * cQS[i] + cAU[i];
        }

        const float gam_end = tg_f[3u];
        #pragma unroll
        for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) cT_S[i] *= gam_end;
        auto ks = tK_all.slice<32, 32>(int(sg_id * 32u), int(t_base));
        op_su.run(ks, tB, cT_S);
        if (c + 1u < n_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) {
                auto idx = cT_S.get_multidimensional_index(i);
                const uint col = (uint)idx[0], r = sg_id * 32u + (uint)idx[1];
                tg_S[r * 32u + col] = (half)clamp(cT_S[i], -65504.0f, 65504.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint s = 0u; s < 4u; ++s) {
        if (sg_id == s) cT_S.store(tF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint dv_l = sg_id; dv_l < 32u; dv_l += 4u) {
            st_ptr[(ulong)dv_l * D + s * 32u + lane] = tg_F[lane * 32u + dv_l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7. Metal 4 NAX QSA Indexer Scorer + Dense & Sparse BQ=2 NAX Flash SDPA
// ============================================================================

// QSA Indexer Scorer (BM=64 groups x BN=32 query-heads x BK=64) + fused 16-group ordered uint peaks!
// Grid: (ceil(n_groups / 64), ceil(n_rows / 64), 1), TG: (128, 1, 1).
// Note: caller allocates iq with >= (n_rows + 8) * 4 * 128 padding so slice<64, 32> stays in bounds.
kernel void q4_prefill_qsa_score_nax_peaks_f32(
    const device bfloat* iq     [[buffer(0)]], // [n_rows, 4, 128] (padded +8 rows)
    const device bfloat* groups [[buffer(1)]], // [n_groups, 128]
    device float*        scores [[buffer(2)]], // [n_rows, n_groups]
    device uint*         peaks  [[buffer(3)]], // [n_rows, ceil(n_groups/16)] when write_peaks != 0
    constant Q4PDims&    cfg    [[buffer(4)]], // a=n_rows, b=start_pos_sub, c=n_groups, d=write_peaks
    uint2 tg  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BG = 64u, NT = 128u;
    const uint n_rows = cfg.a;
    const uint start_pos = cfg.b;
    const uint n_groups = cfg.c;
    const bool write_peaks = (cfg.d != 0u);
    const uint g_base = tg.x * BG;
    const uint r_base = tg.y * 64u;
    if (g_base >= n_groups || r_base >= n_rows) return;
    const uint r_cnt = min(64u, n_rows - r_base);
    const uint nb = (n_groups + 15u) >> 4u;
    const uint max_comp = (start_pos + r_base + r_cnt) >> 2u;

    // Causal early exit: entire 64-group tile is past every query's complete prefix.
    if (g_base >= max_comp) {
        const uint g_end = min(BG, n_groups - g_base);
        for (uint idx = tid; idx < r_cnt * g_end; idx += NT) {
            const uint rl = idx / g_end;
            const uint gl = idx - rl * g_end;
            scores[(ulong)(r_base + rl) * n_groups + g_base + gl] = -INFINITY;
        }
        if (write_peaks) {
            const uint b_base = g_base >> 4u;
            const uint b_end = min(4u, nb - b_base);
            for (uint idx = tid; idx < r_cnt * b_end; idx += NT) {
                const uint rl = idx / b_end;
                const uint bl = idx - rl * b_end;
                peaks[(ulong)(r_base + rl) * nb + b_base + bl] = 0x007FFFFFu; // float_to_ord_u32(-INFINITY)
            }
        }
        return;
    }

    alignas(16) threadgroup bfloat tg_k[BG * 128u]; // 16 KiB
    alignas(16) threadgroup float  tg_s[BG * 32u];  // 8 KiB -> 24 KiB total
    for (uint idx4 = tid; idx4 < (BG * 128u) / 4u; idx4 += NT) {
        const uint gl = idx4 >> 5u;
        const uint d4 = (idx4 & 31u) * 4u;
        const uint g = g_base + gl;
        if (g < n_groups && g < max_comp) {
            *(threadgroup bfloat4*)(tg_k + gl * 128u + d4) = *(const device bfloat4*)(groups + (ulong)g * 128ul + d4);
        } else {
            *(threadgroup bfloat4*)(tg_k + gl * 128u + d4) = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tK_full = metal::tensor<threadgroup bfloat, metal::extents<int, 128, 64>, metal::tensor_inline>(
        tg_k, metal::extents<int, 128, 64>()
    );
    auto tQ_all = metal::tensor<device bfloat, metal::extents<int, 128, metal::dynamic_extent>, metal::tensor_inline>(
        (device bfloat*)iq, metal::extents<int, 128, metal::dynamic_extent>(int(((n_rows + 7u) & ~7u) * 4u))
    );
    auto tS_f32 = metal::tensor<threadgroup float, metal::extents<int, 32, 64>, metal::tensor_inline>(
        tg_s, metal::extents<int, 32, 64>()
    );
    auto tK0 = tK_full.slice<64, 64>(0, 0);
    auto tK1 = tK_full.slice<64, 64>(64, 0);

    for (uint sub = 0u; sub < r_cnt; sub += 8u) {
        const uint sub_cnt = min(8u, r_cnt - sub);
        const uint q_row0 = (r_base + sub) * 4u;
        auto tQ0 = tQ_all.slice<64, 32>(0, int(q_row0));
        auto tQ1 = tQ_all.slice<64, 32>(64, int(q_row0));
        auto cT = op.get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tK0, tQ0, cT);
        op.run(tK1, tQ1, cT);
        cT.store(tS_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rp = 0u; rp < 2u; ++rp) {
            const uint tp = sg * 2u + rp;
            if (tp >= sub_cnt) continue;
            const uint r = r_base + sub + tp;
            const uint comp = (start_pos + r + 1u) >> 2u;
            const uint g0 = g_base + lane;
            const uint g1 = g_base + lane + 32u;

            float sc0 = -INFINITY;
            if (g0 < comp && g0 < n_groups) {
                const float4 h4 = *(const threadgroup float4*)(tg_s + lane * 32u + tp * 4u);
                sc0 = max(h4.x, 0.0f) + max(h4.y, 0.0f) + max(h4.z, 0.0f) + max(h4.w, 0.0f);
            }
            if (g0 < n_groups) scores[(ulong)r * n_groups + g0] = sc0;

            float sc1 = -INFINITY;
            if (g1 < comp && g1 < n_groups) {
                const float4 h4 = *(const threadgroup float4*)(tg_s + (lane + 32u) * 32u + tp * 4u);
                sc1 = max(h4.x, 0.0f) + max(h4.y, 0.0f) + max(h4.z, 0.0f) + max(h4.w, 0.0f);
            }
            if (g1 < n_groups) scores[(ulong)r * n_groups + g1] = sc1;

            if (write_peaks) {
                uint o0 = (g0 < n_groups) ? q4p_float_to_ord_u32(sc0) : 0u;
                uint o1 = (g1 < n_groups) ? q4p_float_to_ord_u32(sc1) : 0u;
                o0 = max(o0, simd_shuffle_xor(o0, 1u));  o1 = max(o1, simd_shuffle_xor(o1, 1u));
                o0 = max(o0, simd_shuffle_xor(o0, 2u));  o1 = max(o1, simd_shuffle_xor(o1, 2u));
                o0 = max(o0, simd_shuffle_xor(o0, 4u));  o1 = max(o1, simd_shuffle_xor(o1, 4u));
                o0 = max(o0, simd_shuffle_xor(o0, 8u));  o1 = max(o1, simd_shuffle_xor(o1, 8u));
                if ((lane & 15u) == 0u) {
                    const uint b0 = (g_base + lane) >> 4u;
                    const uint b1 = (g_base + lane + 32u) >> 4u;
                    if (b0 < nb) peaks[(ulong)r * nb + b0] = o0;
                    if (b1 < nb) peaks[(ulong)r * nb + b1] = o1;
                }
            }
        }
        if (sub + 8u < r_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Shared KV half-head dequantization helper (128 dims = 8 threads x 16 elems) for BITS in {0, 4, 8}.
template <uint BITS>
inline void q4p_load_kv_half128(
    const device void*   cache,
    const device bfloat* scale,
    const device bfloat* bias,
    uint h_kv, uint cap, uint pos, uint dh, uint lan8,
    threadgroup bfloat4* dst_ptr
) {
    if constexpr (BITS == 0u) {
        const device bfloat* c = (const device bfloat*)cache;
        const ulong row_off = ((ulong)h_kv * cap + pos) * 256ul + (ulong)(dh * 128u + lan8 * 16u);
        dst_ptr[0] = *(const device bfloat4*)(c + row_off + 0u);
        dst_ptr[1] = *(const device bfloat4*)(c + row_off + 4u);
        dst_ptr[2] = *(const device bfloat4*)(c + row_off + 8u);
        dst_ptr[3] = *(const device bfloat4*)(c + row_off + 12u);
    } else if constexpr (BITS == 8u) {
        const device uint* c = (const device uint*)cache;
        const ulong row_id = (ulong)h_kv * cap + pos;
        const ulong w_off = row_id * 64ul + (ulong)(dh * 32u + lan8 * 4u);
        const ulong s_off = row_id * 8ul + (ulong)(dh * 4u + (lan8 >> 1u));
        const uint4 kw = *(const device uint4*)(c + w_off);
        const float ks = (float)scale[s_off], kb = (float)bias[s_off];
        dst_ptr[0] = bfloat4(fma(float4(as_type<uchar4>(kw.x)), float4(ks), float4(kb)));
        dst_ptr[1] = bfloat4(fma(float4(as_type<uchar4>(kw.y)), float4(ks), float4(kb)));
        dst_ptr[2] = bfloat4(fma(float4(as_type<uchar4>(kw.z)), float4(ks), float4(kb)));
        dst_ptr[3] = bfloat4(fma(float4(as_type<uchar4>(kw.w)), float4(ks), float4(kb)));
    } else {
        const device uint* c = (const device uint*)cache;
        const ulong row_id = (ulong)h_kv * cap + pos;
        const ulong w_off = row_id * 32ul + (ulong)(dh * 16u + lan8 * 2u);
        const ulong s_off = row_id * 8ul + (ulong)(dh * 4u + (lan8 >> 1u));
        const uint2 kw = *(const device uint2*)(c + w_off);
        const float ks = (float)scale[s_off], kb = (float)bias[s_off];
        dst_ptr[0] = bfloat4(fma(float4((float)(kw.x & 15u), (float)((kw.x >> 4u) & 15u), (float)((kw.x >> 8u) & 15u), (float)((kw.x >> 12u) & 15u)), float4(ks), float4(kb)));
        dst_ptr[1] = bfloat4(fma(float4((float)((kw.x >> 16u) & 15u), (float)((kw.x >> 20u) & 15u), (float)((kw.x >> 24u) & 15u), (float)((kw.x >> 28u) & 15u)), float4(ks), float4(kb)));
        dst_ptr[2] = bfloat4(fma(float4((float)(kw.y & 15u), (float)((kw.y >> 4u) & 15u), (float)((kw.y >> 8u) & 15u), (float)((kw.y >> 12u) & 15u)), float4(ks), float4(kb)));
        dst_ptr[3] = bfloat4(fma(float4((float)((kw.y >> 16u) & 15u), (float)((kw.y >> 20u) & 15u), (float)((kw.y >> 24u) & 15u), (float)((kw.y >> 28u) & 15u)), float4(ks), float4(kb)));
    }
}

// Unified Metal 4 NAX BQ=2 Flash SDPA (Dense Causal OR Sparse Union) with Fused * sigmoid(gate)!
// Reads q_rot[16, T, 256], gate[T, 4096], KV cache -> writes attn_gated[T, 4096] directly!
// Grid: (1, ceil(T / 2), 2), TG: (128, 1, 1).
template <uint BITS, bool SPARSE>
inline void impl_q4p_qsa_sdpa_nax_bq2(
    const device bfloat* q,
    const device void*   k_cache,
    const device bfloat* k_scale,
    const device bfloat* k_bias,
    const device void*   v_cache,
    const device bfloat* v_scale,
    const device bfloat* v_bias,
    const device uint*   u_packed, // unused if !SPARSE
    const device uint*   u_counts, // unused if !SPARSE
    const device bfloat* gate,     // [T, 4096]
    device bfloat*       out,      // [T, 4096]
    constant uint*       meta,     // [T, start_pos, cap, max_u]
    uint3 tg_id, uint tid, uint sg, uint lane,
    threadgroup bfloat* tg_q,      // [16 * 256]
    threadgroup bfloat* tg_kv,     // [64 * 128]
    threadgroup bfloat* tg_p,      // [16 * 64]
    threadgroup uint*   tg_pos,    // [64]
    threadgroup uint*   tg_ok,     // [64]
    threadgroup float*  tg_alpha,  // [16]
    threadgroup float*  tg_inv_l   // [16]
) {
    constexpr uint BK = 64u, MQ = 16u, D = 256u, NT = 128u, GS = 4u;
    constexpr float SCALE = 0.0625f;
    const uint pair = tg_id.y;
    const uint h_kv = tg_id.z;
    const uint length = meta[0];
    const uint start_pos = meta[1];
    const uint cap = meta[2];
    const uint max_u = meta[3];
    const uint t0 = pair * 2u;
    if (t0 >= length) return;
    const uint t1 = t0 + 1u;
    const bool has_q1 = t1 < length;
    const uint seen0 = start_pos + t0 + 1u;
    const uint seen1 = has_q1 ? (start_pos + t1 + 1u) : 0u;
    const uint tail0 = (seen0 / GS) * GS;
    const uint tail1 = (seen1 / GS) * GS;
    const bool same_tail = has_q1 && (tail0 == tail1);
    const uint u_cnt = SPARSE ? u_counts[pair] : 0u;
    const uint u_toks = u_cnt * GS;
    const uint total_toks = SPARSE
        ? (u_toks + ((has_q1 && !same_tail) ? (2u * GS) : GS))
        : (has_q1 ? seen1 : seen0);
    const ulong u_base = (ulong)pair * max_u;
    const uint h_q0 = h_kv * 8u;

    for (uint idx4 = tid; idx4 < (MQ * D) / 4u; idx4 += NT) {
        const uint qr = idx4 >> 6u;
        const uint d0 = (idx4 & 63u) * 4u;
        bfloat4 qv = bfloat4(0.0bf);
        if (qr < 8u) {
            const ulong q_off = ((ulong)(h_q0 + qr) * length + t0) * D + d0;
            qv = bfloat4(float4(*(const device bfloat4*)(q + q_off)) * SCALE);
        } else if (has_q1) {
            const ulong q_off = ((ulong)(h_q0 + (qr - 8u)) * length + t1) * D + d0;
            qv = bfloat4(float4(*(const device bfloat4*)(q + q_off)) * SCALE);
        }
        *(threadgroup bfloat4*)(tg_q + qr * D + d0) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_peak[4] = {-1.e30f, -1.e30f, -1.e30f, -1.e30f};
    float row_mass[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint q_bit = (sg < 2u) ? 1u : 2u;

    constexpr auto desc_qk = matmul2d_descriptor(
        64, 16, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 128, 64, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ_full = metal::tensor<threadgroup bfloat, metal::extents<int, D, MQ>, metal::tensor_inline>(
        tg_q, metal::extents<int, D, MQ>()
    );
    auto tK_half = metal::tensor<threadgroup bfloat, metal::extents<int, 128, BK>, metal::tensor_inline>(
        tg_kv, metal::extents<int, 128, BK>()
    );
    auto tS_f32 = metal::tensor<threadgroup float, metal::extents<int, MQ, BK>, metal::tensor_inline>(
        reinterpret_cast<threadgroup float*>(tg_kv), metal::extents<int, MQ, BK>()
    );
    auto tP = metal::tensor<threadgroup bfloat, metal::extents<int, BK, MQ>, metal::tensor_inline>(
        tg_p, metal::extents<int, BK, MQ>()
    );
    auto tV = metal::tensor<threadgroup bfloat, metal::extents<int, 128, BK>, metal::tensor_inline>(
        tg_kv, metal::extents<int, 128, BK>()
    );

    auto oT0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto oT1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT0.get_capacity(); ++i)
        if (oT0.is_valid_element(i)) { oT0[i] = 0.0f; oT1[i] = 0.0f; }

    const uint grp8 = tid >> 3u;
    const uint lan8 = tid & 7u;

    for (uint j0 = 0u; j0 < total_toks; j0 += BK) {
        if (tid < BK) {
            const uint j = j0 + tid;
            if constexpr (!SPARSE) {
                uint mask = (j < seen0) ? 1u : 0u;
                if (has_q1 && j < seen1) mask |= 2u;
                tg_pos[tid] = (mask != 0u) ? j : 0u;
                tg_ok[tid] = mask;
            } else {
                if (j < u_toks) {
                    const uint pk = u_packed[u_base + (j / GS)];
                    tg_pos[tid] = (pk >> 2u) * GS + (j % GS);
                    tg_ok[tid] = pk & 3u;
                } else if (j < u_toks + GS) {
                    const uint pos = tail0 + (j - u_toks);
                    uint mask = (pos < seen0) ? 1u : 0u;
                    if (same_tail && pos < seen1) mask |= 2u;
                    tg_pos[tid] = (mask != 0u) ? pos : 0u;
                    tg_ok[tid] = mask;
                } else if (j < total_toks) {
                    const uint pos = tail1 + (j - u_toks - GS);
                    const bool ok1 = has_q1 && (pos < seen1);
                    tg_pos[tid] = ok1 ? pos : 0u;
                    tg_ok[tid] = ok1 ? 2u : 0u;
                } else {
                    tg_pos[tid] = 0u;
                    tg_ok[tid] = 0u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tQ0 = tQ_full.slice<128, MQ>(0, 0);
        auto cT = op_qk.get_destination_cooperative_tensor<decltype(tK_half), decltype(tQ0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        #pragma unroll
        for (uint dh = 0u; dh < 2u; ++dh) {
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                const uint k_loc = p * 16u + grp8;
                threadgroup bfloat4* dst_ptr = reinterpret_cast<threadgroup bfloat4*>(tg_kv + k_loc * 128u + lan8 * 16u);
                if (tg_ok[k_loc] != 0u) {
                    q4p_load_kv_half128<BITS>(k_cache, k_scale, k_bias, h_kv, cap, tg_pos[k_loc], dh, lan8, dst_ptr);
                } else {
                    dst_ptr[0] = bfloat4(0.0bf); dst_ptr[1] = bfloat4(0.0bf);
                    dst_ptr[2] = bfloat4(0.0bf); dst_ptr[3] = bfloat4(0.0bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQ_dh = tQ_full.slice<128, MQ>(int(dh * 128u), 0);
            op_qk.run(tK_half, tQ_dh, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tS_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup float* s_buf = reinterpret_cast<const threadgroup float*>(tg_kv);
        const bool v0 = (tg_ok[lane] & q_bit) != 0u;
        const bool v1 = (tg_ok[lane + 32u] & q_bit) != 0u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint qr = sg * 4u + r;
            const float s0 = v0 ? s_buf[lane * MQ + qr] : -1.e30f;
            const float s1 = v1 ? s_buf[(lane + 32u) * MQ + qr] : -1.e30f;
            const float blk_max = simd_max(max(s0, s1));
            const float next_peak = max(row_peak[r], blk_max);
            const float a = (row_mass[r] > 0.0f) ? metal::exp(row_peak[r] - next_peak) : 0.0f;
            const float p0 = v0 ? metal::exp(s0 - next_peak) : 0.0f;
            const float p1 = v1 ? metal::exp(s1 - next_peak) : 0.0f;
            row_mass[r] = row_mass[r] * a + simd_sum(p0 + p1);
            row_peak[r] = next_peak;
            tg_p[qr * BK + lane] = (bfloat)p0;
            tg_p[qr * BK + lane + 32u] = (bfloat)p1;
            if (lane == 0u) tg_alpha[qr] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
                if (oT0.is_valid_element(i)) {
                    auto idx = oT0.get_multidimensional_index(i);
                    const float a = tg_alpha[(uint)idx[1]];
                    oT0[i] *= a;
                    oT1[i] *= a;
                }
            }
        }

        #pragma unroll
        for (uint dh = 0u; dh < 2u; ++dh) {
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                const uint k_loc = p * 16u + grp8;
                threadgroup bfloat4* dst_ptr = reinterpret_cast<threadgroup bfloat4*>(tg_kv + k_loc * 128u + lan8 * 16u);
                if (tg_ok[k_loc] != 0u) {
                    q4p_load_kv_half128<BITS>(v_cache, v_scale, v_bias, h_kv, cap, tg_pos[k_loc], dh, lan8, dst_ptr);
                } else {
                    dst_ptr[0] = bfloat4(0.0bf); dst_ptr[1] = bfloat4(0.0bf);
                    dst_ptr[2] = bfloat4(0.0bf); dst_ptr[3] = bfloat4(0.0bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_pv.run(tP, tV, oT0);
            else          op_pv.run(tP, tV, oT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r)
        if (lane == 0u) tg_inv_l[sg * 4u + r] = (row_mass[r] > 0.0f) ? (1.0f / row_mass[r]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused transpose [16, T, 256] -> [T, 4096] + `* sigmoid(gate)`!
    #pragma unroll
    for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
        if (oT0.is_valid_element(i)) {
            auto idx = oT0.get_multidimensional_index(i);
            const uint d_loc = (uint)idx[0], qr = (uint)idx[1];
            const float inv = tg_inv_l[qr];
            if (qr < 8u) {
                const ulong dst = ((ulong)t0 * 16u + (h_q0 + qr)) * D + d_loc;
                out[dst + 0u]   = (bfloat)(oT0[i] * inv) * q4p_sigmoid_bf16(gate[dst + 0u]);
                out[dst + 128u] = (bfloat)(oT1[i] * inv) * q4p_sigmoid_bf16(gate[dst + 128u]);
            } else if (has_q1) {
                const ulong dst = ((ulong)t1 * 16u + (h_q0 + (qr - 8u))) * D + d_loc;
                out[dst + 0u]   = (bfloat)(oT0[i] * inv) * q4p_sigmoid_bf16(gate[dst + 0u]);
                out[dst + 128u] = (bfloat)(oT1[i] * inv) * q4p_sigmoid_bf16(gate[dst + 128u]);
            }
        }
    }
}

#define DEF_Q4P_SDPA(NAME, BITS, SPARSE) \
kernel void NAME( \
    const device bfloat* q [[buffer(0)]], \
    const device void* k_cache [[buffer(1)]], const device bfloat* k_scale [[buffer(2)]], const device bfloat* k_bias [[buffer(3)]], \
    const device void* v_cache [[buffer(4)]], const device bfloat* v_scale [[buffer(5)]], const device bfloat* v_bias [[buffer(6)]], \
    const device uint* u_packed [[buffer(7)]], const device uint* u_counts [[buffer(8)]], \
    const device bfloat* gate [[buffer(9)]], device bfloat* out [[buffer(10)]], constant uint* meta [[buffer(11)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    alignas(16) threadgroup bfloat tg_q[16u * 256u]; \
    alignas(16) threadgroup bfloat tg_kv[64u * 128u]; \
    alignas(16) threadgroup bfloat tg_p[16u * 64u]; \
    threadgroup uint tg_pos[64u]; \
    threadgroup uint tg_ok[64u]; \
    threadgroup float tg_alpha[16u]; \
    threadgroup float tg_inv_l[16u]; \
    impl_q4p_qsa_sdpa_nax_bq2<BITS, SPARSE>(q, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias, u_packed, u_counts, gate, out, meta, tg_id, tid, sg, lane, tg_q, tg_kv, tg_p, tg_pos, tg_ok, tg_alpha, tg_inv_l); \
}

DEF_Q4P_SDPA(q4_prefill_qsa_dense_sdpa_nax_bf16,  0u, false)
DEF_Q4P_SDPA(q4_prefill_qsa_dense_sdpa_nax_q8,    8u, false)
DEF_Q4P_SDPA(q4_prefill_qsa_dense_sdpa_nax_q4,    4u, false)
DEF_Q4P_SDPA(q4_prefill_qsa_sparse_sdpa_nax_bf16, 0u, true)
DEF_Q4P_SDPA(q4_prefill_qsa_sparse_sdpa_nax_q8,   8u, true)
DEF_Q4P_SDPA(q4_prefill_qsa_sparse_sdpa_nax_q4,   4u, true)
#undef DEF_Q4P_SDPA

// ============================================================================
// 8. Grouped Metal 4 NAX Batched MoE Kernels (Packed F456, Split F456, Periodic)
// ============================================================================
// Each unit is uint4(eid, base, cnt, fid) with cnt <= 32.
// Grid: (n_units, M / 64, 1) (direct or indirect!), TG: (128, 1, 1).
// MTILE=64, KTILE=32, adaptive N_SUB in {16, 32} -> 6 KiB SRAM total!

template <uint K_COLS, bool PERIODIC>
inline void q4p_decode_moe_tile64x32(
    const device uint*          ecodes,
    const device Q4PF128Half8*  lut_r2,
    const device half4*         lut_r3,
    const device Q4PF128Half8*  lut_r4,
    const device half*          scalar_levels,
    uint fid, uint rbase, uint s_step, uint tid,
    threadgroup half*           tg_w // [64 * 32]
) {
    constexpr uint BLOCKS16 = K_COLS / 16u;
    const uint r_loc = tid >> 1u;  // 0..63
    const uint c_loc = tid & 1u;   // 0..1
    const uint row = rbase + r_loc;
    const uint c = s_step * 2u + c_loc;
    threadgroup half4* dst4 = (threadgroup half4*)(tg_w + r_loc * 32u + c_loc * 16u);

    if constexpr (!PERIODIC) {
        if (fid == 4u) {
            constexpr uint WORDS = K_COLS / 16u;
            const device uint* rowp = ecodes + (ulong)row * WORDS;
            const uint w0_idx = BLOCKS16 - c - 1u;
            const uint w0v = rowp[w0_idx];
            const uint w1v = (w0_idx + 1u < WORDS) ? rowp[w0_idx + 1u] : 0u;
            half4 v0, v1, v2, v3;
            q4p_r2_word(lut_r2, w0v, w1v, v0, v1, v2, v3);
            dst4[0] = v0; dst4[1] = v1; dst4[2] = v2; dst4[3] = v3;
        } else if (fid == 5u) {
            constexpr uint WORDS = (K_COLS * 3u) / 32u;
            const device uint* rowp = ecodes + (ulong)row * WORDS;
            const uint offset = (BLOCKS16 - c - 1u) * 48u;
            const uint w0_i = offset >> 5u;
            const bool odd = (offset & 16u) != 0u;
            const uint lo = rowp[w0_i];
            const uint hi = (w0_i + 1u < WORDS) ? rowp[w0_i + 1u] : 0u;
            uint w0v, w1v;
            if (odd) {
                const uint w2v = (w0_i + 2u < WORDS) ? rowp[w0_i + 2u] : 0u;
                w0v = (lo >> 16u) | (hi << 16u);
                w1v = (hi >> 16u) | (w2v << 16u);
            } else {
                w0v = lo;
                w1v = hi;
            }
            dst4[0] = half4(q4p_r3_pair(lut_r3, extract_bits(w1v, 10u, 15u)), q4p_r3_pair(lut_r3, extract_bits(w1v, 4u, 15u)));
            dst4[1] = half4(q4p_r3_pair(lut_r3, insert_bits(extract_bits(w0v, 30u, 2u), w1v, 2u, 13u)), q4p_r3_pair(lut_r3, insert_bits(extract_bits(w0v, 24u, 8u), w1v, 8u, 7u)));
            dst4[2] = half4(q4p_r3_pair(lut_r3, insert_bits(extract_bits(w0v, 18u, 14u), w1v, 14u, 1u)), q4p_r3_pair(lut_r3, extract_bits(w0v, 12u, 15u)));
            dst4[3] = half4(q4p_r3_pair(lut_r3, extract_bits(w0v, 6u, 15u)), q4p_r3_pair(lut_r3, extract_bits(w0v, 0u, 15u)));
        } else {
            constexpr uint WORDS = K_COLS / 8u;
            const device uint* rowp = ecodes + (ulong)row * WORDS;
            const uint w0_i = (BLOCKS16 - c - 1u) * 2u;
            const uint w0v = rowp[w0_i];
            const uint w1v = rowp[w0_i + 1u];
            const uint w2v = (w0_i + 2u < WORDS) ? rowp[w0_i + 2u] : 0u;
            dst4[0] = q4p_r4_four(lut_r4, (w1v >> 16u) | (w2v << 16u));
            dst4[1] = q4p_r4_four(lut_r4, w1v);
            dst4[2] = q4p_r4_four(lut_r4, (w0v >> 16u) | (w1v << 16u));
            dst4[3] = q4p_r4_four(lut_r4, w0v);
        }
    } else {
        constexpr uint4 schedules[8] = {
            uint4(8, 6, 4, 2), uint4(12, 9, 6, 3), uint4(16, 12, 8, 4),
            uint4(6, 5, 3, 2), uint4(9, 7, 5, 3), uint4(10, 8, 5, 3),
            uint4(11, 9, 6, 3), uint4(14, 11, 7, 4)
        };
        const uint table = (fid < 12u) ? (fid - 4u) : (fid - 9u);
        const uint4 sched = schedules[table];
        const uint words = sched.x * (K_COLS / 128u);
        const device uint* rowp = ecodes + (ulong)row * words;
        const device half* lut = scalar_levels + 4096u * table;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint col4 = c * 4u + q;
            const uint bit = (K_COLS / 4u - col4 - 1u) * sched.x;
            const uint offset = bit >> 5u, shift = bit & 31u;
            uint states = rowp[offset] >> shift;
            if (shift != 0u && offset + 1u < words) states |= rowp[offset + 1u] << (32u - shift);
            dst4[q] = half4(
                lut[(states >> sched.y) & 4095u],
                lut[(states >> sched.z) & 4095u],
                lut[(states >> sched.w) & 4095u],
                lut[states & 4095u]
            );
        }
    }
}

template <uint K_COLS, uint M_ROWS, uint N_SUB, bool PERIODIC>
inline void impl_q4p_moe_nax_sub(
    const device half*          x,
    const device uint*          ecodes,
    const device half*          escales,
    const device Q4PF128Half8*  lut_r2,
    const device half4*         lut_r3,
    const device Q4PF128Half8*  lut_r4,
    const device half*          scalar_levels,
    const threadgroup uint*     tg_xrow,
    const threadgroup uint*     tg_out_slot,
    device float*               y,
    uint fid, uint rbase, uint cnt, uint tid,
    threadgroup half*           tg_w, // [64 * 32]
    threadgroup half*           tg_x  // [32 * 32]
) {
    constexpr uint STEPS = K_COLS / 32u;
    constexpr auto desc = matmul2d_descriptor(
        64, N_SUB, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tW = metal::tensor<threadgroup half, metal::extents<int, 32, 64>, metal::tensor_inline>(
        tg_w, metal::extents<int, 32, 64>()
    );
    auto tX = metal::tensor<threadgroup half, metal::extents<int, 32, N_SUB>, metal::tensor_inline>(
        tg_x, metal::extents<int, 32, N_SUB>()
    );
    auto cT = op.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint s = 0u; s < STEPS; ++s) {
        q4p_decode_moe_tile64x32<K_COLS, PERIODIC>(
            ecodes, lut_r2, lut_r3, lut_r4, scalar_levels, fid, rbase, s, tid, tg_w
        );
        // Load N_SUB x 32 halfs into tg_x (N_SUB=16 -> 128 half4 = 1/thr; N_SUB=32 -> 256 half4 = 2/thr)
        constexpr uint H4_PASSES = (N_SUB * 8u) / 128u;
        #pragma unroll
        for (uint p = 0u; p < H4_PASSES; ++p) {
            const uint idx = tid + p * 128u;
            const uint t_loc = idx >> 3u;
            const uint k4 = idx & 7u;
            *(threadgroup half4*)(tg_x + t_loc * 32u + k4 * 4u) = (t_loc < cnt)
                ? *(const device half4*)(x + (ulong)tg_xrow[t_loc] * K_COLS + s * 32u + k4 * 4u)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tW, tX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint t_loc = (uint)idx[0], row = rbase + (uint)idx[1];
            if (t_loc < cnt && row < M_ROWS) {
                y[(ulong)tg_out_slot[t_loc] * M_ROWS + row] = cT[i] * (float)escales[row];
            }
        }
    }
}

template <uint K_COLS, uint M_ROWS, bool SORTED_IN, bool SORTED_OUT, bool PERIODIC>
inline void impl_q4p_moe_nax(
    const device half*          x,
    const device uint*          codes,
    const device half*          scales,
    const device uint*          exp_code_off,
    const device uint*          exp_scale_off,
    const device Q4PF128Half8*  lut_r2,
    const device half4*         lut_r3,
    const device Q4PF128Half8*  lut_r4,
    const device half*          scalar_levels,
    const device uint4*         units,
    const device uint*          slot_order,
    device float*               y,
    uint2 tg_id, uint tid,
    threadgroup half*           tg_w,
    threadgroup half*           tg_x,
    threadgroup uint*           tg_xrow,
    threadgroup uint*           tg_out_slot
) {
    const uint4 uv = units[tg_id.x];
    const uint eid = uv.x, base = uv.y, cnt = uv.z, fid = uv.w;
    const uint rbase = tg_id.y * 64u;
    if (cnt == 0u || rbase >= M_ROWS) return;

    if (tid < cnt) {
        if constexpr (SORTED_IN) {
            tg_xrow[tid] = base + tid;
        } else {
            tg_xrow[tid] = slot_order[base + tid] >> 3u;
        }
        if constexpr (SORTED_OUT) {
            tg_out_slot[tid] = base + tid;
        } else {
            tg_out_slot[tid] = slot_order[base + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* ec = codes + exp_code_off[eid];
    const device half* es = scales + exp_scale_off[eid];

    if (cnt <= 16u) {
        impl_q4p_moe_nax_sub<K_COLS, M_ROWS, 16u, PERIODIC>(
            x, ec, es, lut_r2, lut_r3, lut_r4, scalar_levels, tg_xrow, tg_out_slot, y, fid, rbase, cnt, tid, tg_w, tg_x
        );
    } else {
        impl_q4p_moe_nax_sub<K_COLS, M_ROWS, 32u, PERIODIC>(
            x, ec, es, lut_r2, lut_r3, lut_r4, scalar_levels, tg_xrow, tg_out_slot, y, fid, rbase, cnt, tid, tg_w, tg_x
        );
    }
}

kernel void q4_prefill_moe_f456_gu_nax(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device uint* exp_code_off [[buffer(3)]],
    const device uint* exp_scale_off [[buffer(4)]], const device Q4PF128Half8* lut_r2 [[buffer(5)]],
    const device half4* lut_r3 [[buffer(6)]], const device Q4PF128Half8* lut_r4 [[buffer(7)]],
    const device uint4* units [[buffer(8)]], const device uint* slot_order [[buffer(9)]],
    device float* y [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup half tg_w[64u * 32u];
    alignas(16) threadgroup half tg_x[32u * 32u];
    threadgroup uint tg_xrow[32u];
    threadgroup uint tg_out_slot[32u];
    impl_q4p_moe_nax<2048u, 1024u, false, true, false>(
        x, codes, scales, exp_code_off, exp_scale_off, lut_r2, lut_r3, lut_r4, nullptr, units, slot_order, y, tg_id, tid,
        tg_w, tg_x, tg_xrow, tg_out_slot
    );
}

kernel void q4_prefill_moe_f456_dn_nax(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device uint* exp_code_off [[buffer(3)]],
    const device uint* exp_scale_off [[buffer(4)]], const device Q4PF128Half8* lut_r2 [[buffer(5)]],
    const device half4* lut_r3 [[buffer(6)]], const device Q4PF128Half8* lut_r4 [[buffer(7)]],
    const device uint4* units [[buffer(8)]], const device uint* slot_order [[buffer(9)]],
    device float* y [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup half tg_w[64u * 32u];
    alignas(16) threadgroup half tg_x[32u * 32u];
    threadgroup uint tg_xrow[32u];
    threadgroup uint tg_out_slot[32u];
    impl_q4p_moe_nax<512u, 2048u, true, false, false>(
        x, codes, scales, exp_code_off, exp_scale_off, lut_r2, lut_r3, lut_r4, nullptr, units, slot_order, y, tg_id, tid,
        tg_w, tg_x, tg_xrow, tg_out_slot
    );
}

kernel void q4_prefill_moe_periodic_gu_nax(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device uint* exp_code_off [[buffer(3)]],
    const device uint* exp_scale_off [[buffer(4)]], const device half* scalar_levels [[buffer(5)]],
    const device uint4* units [[buffer(6)]], const device uint* slot_order [[buffer(7)]],
    device float* y [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup half tg_w[64u * 32u];
    alignas(16) threadgroup half tg_x[32u * 32u];
    threadgroup uint tg_xrow[32u];
    threadgroup uint tg_out_slot[32u];
    impl_q4p_moe_nax<2048u, 1024u, false, true, true>(
        x, codes, scales, exp_code_off, exp_scale_off, nullptr, nullptr, nullptr, scalar_levels, units, slot_order, y, tg_id, tid,
        tg_w, tg_x, tg_xrow, tg_out_slot
    );
}

kernel void q4_prefill_moe_periodic_dn_nax(
    const device half* x [[buffer(0)]], const device uint* codes [[buffer(1)]],
    const device half* scales [[buffer(2)]], const device uint* exp_code_off [[buffer(3)]],
    const device uint* exp_scale_off [[buffer(4)]], const device half* scalar_levels [[buffer(5)]],
    const device uint4* units [[buffer(6)]], const device uint* slot_order [[buffer(7)]],
    device float* y [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup half tg_w[64u * 32u];
    alignas(16) threadgroup half tg_x[32u * 32u];
    threadgroup uint tg_xrow[32u];
    threadgroup uint tg_out_slot[32u];
    impl_q4p_moe_nax<512u, 2048u, true, false, true>(
        x, codes, scales, exp_code_off, exp_scale_off, nullptr, nullptr, nullptr, scalar_levels, units, slot_order, y, tg_id, tid,
        tg_w, tg_x, tg_xrow, tg_out_slot
    );
}
#endif // __METAL_VERSION__ >= 400

// ============================================================================
// 8. Rank 7: Qwen4 ANE Bridge Kernels (Weight Bank Builder, X Quant, Unpack+Transpose)
// ============================================================================

inline float q4a_amax4(float4 v) {
    v = abs(v);
    return max(max(v.x, v.y), max(v.z, v.w));
}

inline char4 q4a_quant4(float4 v, float inv_s) {
    return char4(clamp(rint(v * inv_s), -127.0f, 127.0f));
}

// Fast single-pass row-wise INT8 weight bank builder for K == 2048 (gpr == 32).
// Grid: (M_rows, 1, 1), TG: (128, 1, 1) -> 4 threads per group-64 (16 elements/thread).
// cfg: a = M_rows, b = K (must be 2048), c = dst_row_off, d = dst_row_stride_bytes (multiple of 64).
// Stores row scale as amax * (128.0f / 127.0f) so ANE dequantize(1/128) cancels cleanly in FP32.
template <uint KIND>
inline void impl_q4_ane_build_wbank_2048(
    const device void*   w0,
    const device bfloat* scales,
    const device bfloat* biases,
    device char*         dst_w,
    device float*        dst_scale,
    Q4PDims              cfg,
    uint row,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float*   sg_max
) {
    if (row >= cfg.a) return;
    constexpr uint K = 2048u;
    constexpr uint GPR = 32u;
    const uint g = tid >> 2u;    // 0..31 (group of 64)
    const uint sub = tid & 3u;   // 0..3 (16 elements within group)

    float4 v0, v1, v2, v3;
    if constexpr (KIND == 1u) { // Q4_LIN_BF16
        const device bfloat4* src = (const device bfloat4*)((const device bfloat*)w0 + (ulong)row * K + g * 64u + sub * 16u);
        v0 = float4(src[0]);
        v1 = float4(src[1]);
        v2 = float4(src[2]);
        v3 = float4(src[3]);
    } else if constexpr (KIND == 2u) { // Q4_LIN_FP16
        const device half4* src = (const device half4*)((const device half*)w0 + (ulong)row * K + g * 64u + sub * 16u);
        v0 = float4(src[0]);
        v1 = float4(src[1]);
        v2 = float4(src[2]);
        v3 = float4(src[3]);
    } else {
        const device uint* wq = (const device uint*)w0;
        const float s = (float)scales[(ulong)row * GPR + g];
        const float b = (float)biases[(ulong)row * GPR + g];
        if constexpr (KIND == 3u) { // Q4_LIN_Q8
            constexpr uint WPR = K >> 2u;
            const uint4 p = *(const device uint4*)(wq + (ulong)row * WPR + g * 16u + sub * 4u);
            v0 = fma(float4((float)(p.x & 255u), (float)((p.x >> 8u) & 255u), (float)((p.x >> 16u) & 255u), (float)(p.x >> 24u)), s, b);
            v1 = fma(float4((float)(p.y & 255u), (float)((p.y >> 8u) & 255u), (float)((p.y >> 16u) & 255u), (float)(p.y >> 24u)), s, b);
            v2 = fma(float4((float)(p.z & 255u), (float)((p.z >> 8u) & 255u), (float)((p.z >> 16u) & 255u), (float)(p.z >> 24u)), s, b);
            v3 = fma(float4((float)(p.w & 255u), (float)((p.w >> 8u) & 255u), (float)((p.w >> 16u) & 255u), (float)(p.w >> 24u)), s, b);
        } else if constexpr (KIND == 4u) { // Q4_LIN_Q6
            constexpr uint WPR = (K * 3u) >> 4u;
            const device uint* wp = wq + (ulong)row * WPR + g * 12u + sub * 3u;
            float4 q0, q1, q2, q3;
            q4p_unpack_q6_16_raw(wp[0], wp[1], wp[2], q0, q1, q2, q3);
            v0 = fma(q0, s, b);
            v1 = fma(q1, s, b);
            v2 = fma(q2, s, b);
            v3 = fma(q3, s, b);
        } else if constexpr (KIND == 7u) { // Q4_LIN_Q5
            constexpr uint WPR = (K * 5u) >> 5u;
            const uint half_c = sub >> 1u;
            const device uint* wp = wq + (ulong)row * WPR + g * 10u + half_c * 5u;
            float4 q0, q1, q2, q3;
            if ((sub & 1u) == 0u) {
                q4p_unpack_q5_16_raw(wp[0], wp[1], wp[2], q0, q1, q2, q3);
            } else {
                const uint u2 = wp[2], u3 = wp[3], u4 = wp[4];
                q4p_unpack_q5_16_raw((u2 >> 16u) | (u3 << 16u), (u3 >> 16u) | (u4 << 16u), u4 >> 16u, q0, q1, q2, q3);
            }
            v0 = fma(q0, s, b);
            v1 = fma(q1, s, b);
            v2 = fma(q2, s, b);
            v3 = fma(q3, s, b);
        } else { // Q4_LIN_Q4 (KIND == 5u)
            constexpr uint WPR = K >> 3u;
            const uint2 p = *(const device uint2*)(wq + (ulong)row * WPR + g * 8u + sub * 2u);
            v0 = fma(float4(ushort4(p.x, p.x >> 4u, p.x >> 8u, p.x >> 12u) & ushort(15u)), s, b);
            v1 = fma(float4(ushort4(p.x >> 16u, p.x >> 20u, p.x >> 24u, p.x >> 28u) & ushort(15u)), s, b);
            v2 = fma(float4(ushort4(p.y, p.y >> 4u, p.y >> 8u, p.y >> 12u) & ushort(15u)), s, b);
            v3 = fma(float4(ushort4(p.y >> 16u, p.y >> 20u, p.y >> 24u, p.y >> 28u) & ushort(15u)), s, b);
        }
    }

    float amax = max(max(q4a_amax4(v0), q4a_amax4(v1)), max(q4a_amax4(v2), q4a_amax4(v3)));
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));

    const uint dst_row = cfg.c + row;
    const bool nonzero = (amax > 1e-8f);
    const float inv_s = nonzero ? (127.0f / amax) : 0.0f;
    if (tid == 0u) {
        dst_scale[dst_row] = nonzero ? (amax * (128.0f / 127.0f)) : 0.0f;
    }

    device char4* dst4 = (device char4*)(dst_w + (ulong)dst_row * cfg.d + g * 64u + sub * 16u);
    dst4[0] = q4a_quant4(v0, inv_s);
    dst4[1] = q4a_quant4(v1, inv_s);
    dst4[2] = q4a_quant4(v2, inv_s);
    dst4[3] = q4a_quant4(v3, inv_s);
}

#define Q4_ANE_WBANK_KERNEL(NAME, KIND) \
kernel void NAME( \
    const device void* w0 [[buffer(0)]], const device bfloat* scales [[buffer(1)]], \
    const device bfloat* biases [[buffer(2)]], device char* dst_w [[buffer(3)]], \
    device float* dst_scale [[buffer(4)]], constant Q4PDims& cfg [[buffer(5)]], \
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { threadgroup float sg_max[4]; impl_q4_ane_build_wbank_2048<KIND>(w0, scales, biases, dst_w, dst_scale, cfg, row, tid, sg, lane, sg_max); }

Q4_ANE_WBANK_KERNEL(q4_ane_build_wbank_bf16, 1u)
Q4_ANE_WBANK_KERNEL(q4_ane_build_wbank_fp16, 2u)
Q4_ANE_WBANK_KERNEL(q4_ane_build_wbank_q8,   3u)
Q4_ANE_WBANK_KERNEL(q4_ane_build_wbank_q6,   4u)
Q4_ANE_WBANK_KERNEL(q4_ane_build_wbank_q4,   5u)
Q4_ANE_WBANK_KERNEL(q4_ane_build_wbank_q5,   7u)
#undef Q4_ANE_WBANK_KERNEL

// Row-wise symmetric INT8 activation quantizer: bf16[M, 2048] -> int8[M, stride] + float[M].
// Grid: (M, 1, 1), TG: (128, 1, 1). cfg: a = M, b = 2048, c = dst_row_stride_bytes.
kernel void q4_ane_quant_x_bf16(
    const device bfloat* x         [[buffer(0)]],
    device char*         dst_x     [[buffer(1)]],
    device float*        dst_scale [[buffer(2)]],
    constant Q4PDims&    cfg       [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= cfg.a) return;
    const device bfloat4* src = (const device bfloat4*)(x + (ulong)row * 2048u + tid * 16u);
    const float4 v0 = float4(src[0]);
    const float4 v1 = float4(src[1]);
    const float4 v2 = float4(src[2]);
    const float4 v3 = float4(src[3]);

    float amax = max(max(q4a_amax4(v0), q4a_amax4(v1)), max(q4a_amax4(v2), q4a_amax4(v3)));
    amax = simd_max(amax);
    threadgroup float sg_max[4];
    if (lane == 0u) sg_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));

    const bool nonzero = (amax > 1e-8f);
    const float inv_s = nonzero ? (127.0f / amax) : 0.0f;
    if (tid == 0u) {
        dst_scale[row] = nonzero ? (amax * (128.0f / 127.0f)) : 0.0f;
    }

    device char4* dst4 = (device char4*)(dst_x + (ulong)row * cfg.c + tid * 16u);
    dst4[0] = q4a_quant4(v0, inv_s);
    dst4[1] = q4a_quant4(v1, inv_s);
    dst4[2] = q4a_quant4(v2, inv_s);
    dst4[3] = q4a_quant4(v3, inv_s);
}

// Coalesced 32x32 tiled ANE fp16[N_total, y_stride] -> FP32 scale -> bf16[M, N_a] (+ optional bf16[M, N_b]).
// Detects any non-finite FP16 input or BF16 output and flags status[0] = 1.
// Grid: (ceil((N_a + N_b) / 32), ceil(M / 32), 1), TG: (32, 8, 1).
// meta: [0]=M, [1]=N_a, [2]=N_b, [3]=y_stride_elems, [4]=flags (bit0: inject NaN fault test).
kernel void q4_ane_unpack_transpose_bf16(
    const device ushort* y_ane   [[buffer(0)]],
    const device float*  w_scale [[buffer(1)]],
    const device float*  x_scale [[buffer(2)]],
    device bfloat*       dst_a   [[buffer(3)]],
    device bfloat*       dst_b   [[buffer(4)]],
    device atomic_uint*  status  [[buffer(5)]],
    constant uint*       meta    [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    const uint M = meta[0];
    const uint N_a = meta[1];
    const uint N_b = meta[2];
    const uint N_tot = N_a + N_b;
    const uint y_stride = meta[3];
    const uint flags = meta[4];

    const uint n0 = tg.x * 32u;
    const uint t0 = tg.y * 32u;
    threadgroup half tile[32][33];

    bool fault = false;
    const uint t_in = t0 + tid.x;
    #pragma unroll
    for (uint r = 0u; r < 32u; r += 8u) {
        const uint local_n = r + tid.y;
        const uint n_in = n0 + local_n;
        ushort bits = 0u;
        if (n_in < N_tot && t_in < M) {
            bits = y_ane[(ulong)n_in * y_stride + t_in];
            if ((flags & 1u) && n_in == 0u && t_in == 0u) bits = 0x7e00u;
            if ((bits & 0x7c00u) == 0x7c00u) fault = true;
        }
        tile[local_n][tid.x] = as_type<half>(bits);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_out = n0 + tid.x;
    if (n_out < N_tot) {
        const float ws = w_scale[n_out];
        const bool in_b = (n_out >= N_a);
        const uint col_out = in_b ? (n_out - N_a) : n_out;
        const uint row_stride = in_b ? N_b : N_a;
        device bfloat* dst = in_b ? dst_b : dst_a;
        #pragma unroll
        for (uint r = 0u; r < 32u; r += 8u) {
            const uint local_t = r + tid.y;
            const uint t_out = t0 + local_t;
            if (t_out < M) {
                const float val = float(tile[tid.x][local_t]) * ws * x_scale[t_out];
                const bfloat bv = bfloat(val);
                if ((as_type<ushort>(bv) & 0x7f80u) == 0x7f80u) fault = true;
                dst[(ulong)t_out * row_stride + col_out] = bv;
            }
        }
    }
    if (fault) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
}
