"""Reusable Apple Silicon Metal kernels and unified-memory helpers for MLX runtimes."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

HIGH_RAM_BYTES = 28 * 1024**3  # >=32 GB unified-memory Macs default to higher-RAM settings


def apple_silicon_memory_bytes() -> int:
    """Return GPU unified-memory size in bytes, or 0 if unavailable / running on CPU."""
    try:
        if mx.default_device() == mx.gpu:
            return int(mx.device_info().get("memory_size", 0))
    except Exception:
        pass
    return 0


def is_high_ram_mac(threshold_bytes: int = HIGH_RAM_BYTES) -> bool:
    """Return True when running on an Apple Silicon GPU with at least `threshold_bytes` unified memory."""
    return apple_silicon_memory_bytes() >= threshold_bytes


# ---------------------------------------------------------------------------
# Randomized Hadamard Transform (WHT-2048, multi-sign WHT-2048) & SwiGLU+WHT-512
# ---------------------------------------------------------------------------

_RHT2048_SRC = """
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = thread_index_in_simdgroup; // 0..31
    const device bfloat16_t* xp = x + (ulong)row * 2048u;
    const uint base = tid * 8u;
    float v[8];
    #pragma unroll
    for (uint k = 0; k < 8u; k++) v[k] = (float)xp[base + k] * signs[base + k];
    { float a, b;
      #pragma unroll
      for (uint k = 0; k < 8u; k += 2u) { a = v[k]; b = v[k+1]; v[k] = a+b; v[k+1] = a-b; }
      #pragma unroll
      for (uint k = 0; k < 8u; k += 4u) {
        a=v[k]; b=v[k+2]; v[k]=a+b; v[k+2]=a-b;
        a=v[k+1]; b=v[k+3]; v[k+1]=a+b; v[k+3]=a-b;
      }
      #pragma unroll
      for (uint k = 0; k < 4u; k++) { a = v[k]; b = v[k+4]; v[k] = a+b; v[k+4] = a-b; }
    }
    #pragma unroll
    for (uint s = 0; s < 5u; s++) {
        const uint d = 1u << s;
        const bool hi = (lane & d) != 0u;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {
            float o = simd_shuffle_xor(v[k], (ushort)d);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    threadgroup float tg[2048];
    #pragma unroll
    for (uint k = 0; k < 8u; k++) tg[base + k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0; s < 8u; s++) v[s] = tg[s * 256u + tid];
    { float a, b;
      #pragma unroll
      for (uint k = 0; k < 8u; k += 2u) { a = v[k]; b = v[k+1]; v[k] = a+b; v[k+1] = a-b; }
      #pragma unroll
      for (uint k = 0; k < 8u; k += 4u) {
        a=v[k]; b=v[k+2]; v[k]=a+b; v[k+2]=a-b;
        a=v[k+1]; b=v[k+3]; v[k+1]=a+b; v[k+3]=a-b;
      }
      #pragma unroll
      for (uint k = 0; k < 4u; k++) { a = v[k]; b = v[k+4]; v[k] = a+b; v[k+4] = a-b; }
    }
    constexpr float INV_S = 1.0f / 45.254833995939045f;
    device half* yp = y + (ulong)row * 2048u;
    #pragma unroll
    for (uint s = 0; s < 8u; s++) yp[s * 256u + tid] = (half)(v[s] * INV_S);
"""

_RHT2048_MULTI_SRC = """
    const uint blk = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = thread_index_in_simdgroup; // 0..31
    const uint T = meta[0];
    const uint mi = blk / T;
    const uint t = blk - mi * T;
    const device bfloat16_t* xp = x + (ulong)t * 2048u;
    const device float* sp = signs + (ulong)mi * 2048u;
    const uint base = tid * 8u;
    float v[8];
    #pragma unroll
    for (uint k = 0; k < 8u; k++) v[k] = (float)xp[base + k] * sp[base + k];
    { float a, b;
      #pragma unroll
      for (uint k = 0; k < 8u; k += 2u) { a = v[k]; b = v[k+1]; v[k] = a+b; v[k+1] = a-b; }
      #pragma unroll
      for (uint k = 0; k < 8u; k += 4u) {
        a=v[k]; b=v[k+2]; v[k]=a+b; v[k+2]=a-b;
        a=v[k+1]; b=v[k+3]; v[k+1]=a+b; v[k+3]=a-b;
      }
      #pragma unroll
      for (uint k = 0; k < 4u; k++) { a = v[k]; b = v[k+4]; v[k] = a+b; v[k+4] = a-b; }
    }
    #pragma unroll
    for (uint s = 0; s < 5u; s++) {
        const uint d = 1u << s;
        const bool hi = (lane & d) != 0u;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {
            float o = simd_shuffle_xor(v[k], (ushort)d);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    threadgroup float tg[2048];
    #pragma unroll
    for (uint k = 0; k < 8u; k++) tg[base + k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0; s < 8u; s++) v[s] = tg[s * 256u + tid];
    { float a, b;
      #pragma unroll
      for (uint k = 0; k < 8u; k += 2u) { a = v[k]; b = v[k+1]; v[k] = a+b; v[k+1] = a-b; }
      #pragma unroll
      for (uint k = 0; k < 8u; k += 4u) {
        a=v[k]; b=v[k+2]; v[k]=a+b; v[k+2]=a-b;
        a=v[k+1]; b=v[k+3]; v[k+1]=a+b; v[k+3]=a-b;
      }
      #pragma unroll
      for (uint k = 0; k < 4u; k++) { a = v[k]; b = v[k+4]; v[k] = a+b; v[k+4] = a-b; }
    }
    constexpr float INV_S = 1.0f / 45.254833995939045f;
    device half* yp = y + (ulong)blk * 2048u;
    #pragma unroll
    for (uint s = 0; s < 8u; s++) yp[s * 256u + tid] = (half)(v[s] * INV_S);
"""

_SWIGLU_RHT512_SRC = """
    const uint slot = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint eid = eids[slot];
    const device float* gp = gu + (ulong)slot * 1024u;
    const device float* up = gp + 512u;
    const device float* sp = s_dn + (ulong)eid * 512u;
    threadgroup float buf[512];
    #pragma unroll
    for (uint k = 0; k < 2u; k++) {
        const uint idx = tid + k * 256u;
        const float g = (float)(bfloat16_t)gp[idx];
        const float u = (float)(bfloat16_t)up[idx];
        const float act = (float)(bfloat16_t)((g / (1.0f + metal::precise::exp(-g))) * u);
        buf[idx] = act * sp[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0; s < 9u; s++) {
        const uint half_len = 1u << s;
        const uint block = tid >> s;
        const uint pos = tid & (half_len - 1u);
        const uint i0 = (block << (s + 1u)) + pos;
        const uint i1 = i0 + half_len;
        const float a = buf[i0], b = buf[i1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[i0] = a + b;
        buf[i1] = a - b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr float INV_S = 1.0f / 22.627416997969522f;
    device half* yp = y + (ulong)slot * 512u;
    yp[tid] = (half)(buf[tid] * INV_S);
    yp[tid + 256u] = (half)(buf[tid + 256u] * INV_S);
"""

rht2048_kernel = mx.fast.metal_kernel(
    name="lamq_rht2048_f16",
    input_names=["x", "signs"],
    output_names=["y"],
    source=_RHT2048_SRC,
)
rht2048_multi_kernel = mx.fast.metal_kernel(
    name="lamq_rht2048_multi_f16",
    input_names=["x", "signs", "meta"],
    output_names=["y"],
    source=_RHT2048_MULTI_SRC,
)
swiglu_rht512_kernel = mx.fast.metal_kernel(
    name="lamq_swiglu_rht512_f16",
    input_names=["gu", "s_dn", "eids"],
    output_names=["y"],
    source=_SWIGLU_RHT512_SRC,
)


# ---------------------------------------------------------------------------
# Fused Metal Gated DeltaNet kernels (T=1 decode, multi-step verify, dynamic-T prefill)
# ---------------------------------------------------------------------------

_GDN_PRE_SRC = """
    // Fused conv1d(k=4) + SiLU + Q/K L2-norm + conv-state shift for 1 token.
    // Threadgroup = one head (DK channels). Layout: [Q (HK*DK) | K (HK*DK) | V (HV*DV)].
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    float s0 = cs[c], s1 = cs[CD + c], s2 = cs[2 * CD + c], s3 = qkv[c];
    float v = s0 * w[c] + s1 * w[CD + c] + s2 * w[2 * CD + c] + s3 * w[3 * CD + c];
    v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
    cs_out[c] = s1;
    cs_out[CD + c] = s2;
    cs_out[2 * CD + c] = s3;
    threadgroup float red[DK / 32];
    float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < DK / 32; i++) ss += red[i];
    if (head < 2 * HK) {
        v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
    }
    out[c] = v;
"""

_GDN_STEP_SRC = """
    // Fused GDN recurrence for 1 token in registers (zero intermediate state writes).
    // Grid: (32, DV, HV), Threadgroup: (32, 1, 1). state layout: [HV, DV, DK].
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const device float* q_ = x + hk * DK;
    const device float* k_ = x + HK * DK + hk * DK;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const device float* i_state = state_in + (hv * DV + dv_idx) * DK;
    device float* o_state = state_out + (hv * DV + dv_idx) * DK;
    const float sp = a_p[hv] + dt_bias[hv];
    const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
    const float g = metal::precise::exp(A_exp_neg[hv] * softp);
    const float beta = 1.0f / (1.0f + metal::precise::exp(-b_p[hv]));
    float st[n_per_t];
    float kv_mem = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        const uint s_idx = n_per_t * dk_idx + i;
        st[i] = i_state[s_idx] * g;
        kv_mem += st[i] * k_[s_idx];
    }
    kv_mem = simd_sum(kv_mem);
    const float delta = (x[2 * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
    float o = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        const uint s_idx = n_per_t * dk_idx + i;
        st[i] = st[i] + k_[s_idx] * delta;
        o += st[i] * q_[s_idx];
        o_state[s_idx] = st[i];
    }
    o = simd_sum(o);
    if (thread_index_in_simdgroup == 0) y[hv * DV + dv_idx] = o;
"""

_GDN_POST_SRC = """
    // Fused per-head RMSNorm + sigmoid/silu(z) gate for 1 token. Threadgroup = one head (DV).
    const uint i = thread_position_in_grid.x;
    const float v = float(ACT(y[i]));
    threadgroup float red[DV / 32];
    float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint j = 0; j < DV / 32; j++) ss += red[j];
    const float zz = z[i];
    const float g = GATE_SIGMOID ? (1.0f / (1.0f + metal::precise::exp(-zz))) : (zz / (1.0f + metal::precise::exp(-zz)));
    const ACT norm = ACT(v * metal::precise::rsqrt(ss / (float)DV + EPS));
    out[i] = float(ACT(float(norm) * w[i % DV])) * g;
"""

_GDN_PRE_MULTI_SRC = """
    // Fused multi-step conv1d(k=4) + SiLU + Q/K L2-norm for T_STEPS tokens in 1 launch.
    // Grid: (CD, 1, 1), Threadgroup: (DK, 1, 1).
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    float s0 = cs[c], s1 = cs[CD + c], s2 = cs[2 * CD + c];
    const float w0 = w[c], w1 = w[CD + c], w2 = w[2 * CD + c], w3 = w[3 * CD + c];
    threadgroup float red[DK / 32];
    for (uint t = 0; t < T_STEPS; ++t) {
        const float s3 = qkv[t * CD + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
        s0 = s1; s1 = s2; s2 = s3;
        cs_hist[(t * 3 + 0) * CD + c] = s0;
        cs_hist[(t * 3 + 1) * CD + c] = s1;
        cs_hist[(t * 3 + 2) * CD + c] = s2;
        float ss = simd_sum(v * v);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0.0f;
        for (uint i = 0; i < DK / 32; i++) ss += red[i];
        if (head < 2 * HK) {
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
        }
        out[t * CD + c] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cs_out[c] = s0;
    cs_out[CD + c] = s1;
    cs_out[2 * CD + c] = s2;
"""

_GDN_STEP_MULTI_SRC = """
    // Fused multi-step GDN recurrence for T_STEPS tokens keeping state S in registers.
    // Grid: (32, DV, HV), Threadgroup: (32, 1, 1). state layout: [HV, DV, DK].
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const device float* i_state = state_in + (hv * DV + dv_idx) * DK;
    device float* o_state = state_out + (hv * DV + dv_idx) * DK;
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];
    const uint x_stride = 2 * HK * DK + HV * DV;
    float st[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        st[i] = i_state[n_per_t * dk_idx + i];
    }
    for (uint t = 0; t < T_STEPS; ++t) {
        const device float* xt = x + t * x_stride;
        const device float* q_ = xt + hk * DK;
        const device float* k_ = xt + HK * DK + hk * DK;
        const float sp = a_p[t * HV + hv] + dtb;
        const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
        const float g = metal::precise::exp(a_en * softp);
        const float beta = 1.0f / (1.0f + metal::precise::exp(-b_p[t * HV + hv]));
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] = st[i] * g;
            kv_mem += st[i] * k_[s_idx];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (xt[2 * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
        float o = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] = st[i] + k_[s_idx] * delta;
            o += st[i] * q_[s_idx];
        }
        o = simd_sum(o);
        if (thread_index_in_simdgroup == 0) y[t * HV * DV + hv * DV + dv_idx] = o;
    }
    for (int i = 0; i < n_per_t; ++i) {
        o_state[n_per_t * dk_idx + i] = st[i];
    }
"""

_GDN_PRE_DYN_SRC = """
    // Fused dynamic-T conv1d(k=4) + SiLU + Q/K L2-norm for prefill chunks (no hist buffer, 1 launch).
    // Grid: (CD, 1, 1), Threadgroup: (DK, 1, 1).
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    const uint T_steps = t_meta[0];
    float s0 = cs[c], s1 = cs[CD + c], s2 = cs[2 * CD + c];
    const float w0 = w[c], w1 = w[CD + c], w2 = w[2 * CD + c], w3 = w[3 * CD + c];
    threadgroup float red[DK / 32];
    for (uint t = 0; t < T_steps; ++t) {
        const float s3 = (float)qkv[(ulong)t * CD + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
        s0 = s1; s1 = s2; s2 = s3;
        float ss = simd_sum(v * v);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0.0f;
        for (uint i = 0; i < DK / 32; i++) ss += red[i];
        if (head < 2 * HK) {
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
        }
        out[(ulong)t * CD + c] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cs_out[c] = s0;
    cs_out[CD + c] = s1;
    cs_out[2 * CD + c] = s2;
"""

_GDN_STEP_DYN_SRC = """
    // Fused dynamic-T GDN recurrence for prefill chunks keeping state S in registers.
    // Grid: (32, DV, HV), Threadgroup: (32, 1, 1). state layout: [HV, DV, DK].
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const uint T_steps = t_meta[0];
    const device float* i_state = state_in + ((ulong)hv * DV + dv_idx) * DK;
    device float* o_state = state_out + ((ulong)hv * DV + dv_idx) * DK;
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];
    const ulong x_stride = 2u * HK * DK + HV * DV;
    const ulong y_stride = (ulong)HV * DV;
    float st[n_per_t];
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
        st[i] = i_state[n_per_t * dk_idx + i];
    }
    for (uint t = 0; t < T_steps; ++t) {
        const device float* xt = x + (ulong)t * x_stride;
        const device float* q_ = xt + hk * DK;
        const device float* k_ = xt + HK * DK + hk * DK;
        const float sp = a_p[(ulong)t * HV + hv] + dtb;
        const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
        const float g = metal::precise::exp(a_en * softp);
        const float beta = 1.0f / (1.0f + metal::precise::exp(-b_p[(ulong)t * HV + hv]));
        float kv_mem = 0.0f;
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] = st[i] * g;
            kv_mem += st[i] * k_[s_idx];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (xt[2u * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
        float o = 0.0f;
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] = st[i] + k_[s_idx] * delta;
            o += st[i] * q_[s_idx];
        }
        o = simd_sum(o);
        if (thread_index_in_simdgroup == 0) y[(ulong)t * y_stride + hv * DV + dv_idx] = o;
    }
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
        o_state[n_per_t * dk_idx + i] = st[i];
    }
"""

gdn_pre_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre",
    input_names=["qkv", "cs", "w"],
    output_names=["out", "cs_out"],
    source=_GDN_PRE_SRC,
)
gdn_step_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_SRC,
)
gdn_pre_multi_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre_multi",
    input_names=["qkv", "cs", "w"],
    output_names=["out", "cs_out", "cs_hist"],
    source=_GDN_PRE_MULTI_SRC,
)
gdn_step_multi_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_multi",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_MULTI_SRC,
)
gdn_pre_dyn_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre_dyn",
    input_names=["qkv", "cs", "w", "t_meta"],
    output_names=["out", "cs_out"],
    source=_GDN_PRE_DYN_SRC,
)
gdn_step_dyn_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_dyn",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_DYN_SRC,
)

_gdn_post_ks: dict[tuple[float, bool], Any] = {}


def get_gdn_post_kernel(eps: float, gate_sigmoid: bool):
    """Return cached fused Metal GDN post-norm + gate kernel for `(eps, gate_sigmoid)`."""
    key = (eps, gate_sigmoid)
    k = _gdn_post_ks.get(key)
    if k is None:
        src = _GDN_POST_SRC.replace("EPS", f"{eps!r}f").replace("GATE_SIGMOID", "1" if gate_sigmoid else "0")
        k = mx.fast.metal_kernel(
            name=f"lamq_gdn_post_{int(gate_sigmoid)}_{len(_gdn_post_ks)}",
            input_names=["y", "z", "w"],
            output_names=["out"],
            source=src,
        )
        _gdn_post_ks[key] = k
    return k


# ---------------------------------------------------------------------------
# Fused sparse-gather online-softmax Metal SDPA (bf16 / q8_0 / q4_0, GQA 8:1, D=256)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def make_sparse_gather_sdpa_kernel(
    bits: int,
    split_k: bool,
    *,
    n_heads: int = 16,
    kv_heads: int = 2,
    head_dim: int = 256,
):
    """Fused sparse-gather online-softmax Metal SDPA (supports bf16, q8_0, q4_0 KV; GQA 8:1, D=256)."""
    if head_dim != 256 or n_heads != kv_heads * 8:
        raise ValueError(f"Unsupported sparse-gather SDPA shape: n_heads={n_heads}, kv_heads={kv_heads}, head_dim={head_dim}")
    if bits == 0:
        in_names = ["q", "k_cache", "v_cache", "indices", "valid", "meta"]
        load_kv = """
            const ulong row_off = ((ulong)h_kv * cap + (ulong)pos) * 256u + (ulong)d0;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) {
                tg_k[sg * 256u + d0 + k] = k_cache[row_off + k];
                tg_v[sg * 256u + d0 + k] = v_cache[row_off + k];
            }
        """
    elif bits == 8:
        in_names = ["q", "k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "indices", "valid", "meta"]
        load_kv = """
            const ulong w_off = ((ulong)h_kv * cap + (ulong)pos) * 64u + (ulong)(lane * 2u);
            const ulong s_off = ((ulong)h_kv * cap + (ulong)pos) * 8u + (ulong)(lane >> 2u);
            const uint kw0 = k_cache[w_off], kw1 = k_cache[w_off + 1u];
            const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
            const uint vw0 = v_cache[w_off], vw1 = v_cache[w_off + 1u];
            const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
            tg_k[sg * 256u + d0 + 0u] = (bfloat16_t)((float)(kw0 & 255u) * ks + kb);
            tg_k[sg * 256u + d0 + 1u] = (bfloat16_t)((float)((kw0 >> 8u) & 255u) * ks + kb);
            tg_k[sg * 256u + d0 + 2u] = (bfloat16_t)((float)((kw0 >> 16u) & 255u) * ks + kb);
            tg_k[sg * 256u + d0 + 3u] = (bfloat16_t)((float)(kw0 >> 24u) * ks + kb);
            tg_k[sg * 256u + d0 + 4u] = (bfloat16_t)((float)(kw1 & 255u) * ks + kb);
            tg_k[sg * 256u + d0 + 5u] = (bfloat16_t)((float)((kw1 >> 8u) & 255u) * ks + kb);
            tg_k[sg * 256u + d0 + 6u] = (bfloat16_t)((float)((kw1 >> 16u) & 255u) * ks + kb);
            tg_k[sg * 256u + d0 + 7u] = (bfloat16_t)((float)(kw1 >> 24u) * ks + kb);
            tg_v[sg * 256u + d0 + 0u] = (bfloat16_t)((float)(vw0 & 255u) * vs + vb);
            tg_v[sg * 256u + d0 + 1u] = (bfloat16_t)((float)((vw0 >> 8u) & 255u) * vs + vb);
            tg_v[sg * 256u + d0 + 2u] = (bfloat16_t)((float)((vw0 >> 16u) & 255u) * vs + vb);
            tg_v[sg * 256u + d0 + 3u] = (bfloat16_t)((float)(vw0 >> 24u) * vs + vb);
            tg_v[sg * 256u + d0 + 4u] = (bfloat16_t)((float)(vw1 & 255u) * vs + vb);
            tg_v[sg * 256u + d0 + 5u] = (bfloat16_t)((float)((vw1 >> 8u) & 255u) * vs + vb);
            tg_v[sg * 256u + d0 + 6u] = (bfloat16_t)((float)((vw1 >> 16u) & 255u) * vs + vb);
            tg_v[sg * 256u + d0 + 7u] = (bfloat16_t)((float)(vw1 >> 24u) * vs + vb);
        """
    elif bits == 4:
        in_names = ["q", "k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "indices", "valid", "meta"]
        load_kv = """
            const ulong w_off = ((ulong)h_kv * cap + (ulong)pos) * 32u + (ulong)lane;
            const ulong s_off = ((ulong)h_kv * cap + (ulong)pos) * 8u + (ulong)(lane >> 2u);
            const uint kw = k_cache[w_off], vw = v_cache[w_off];
            const float ks = (float)k_scale[s_off], kb = (float)k_bias[s_off];
            const float vs = (float)v_scale[s_off], vb = (float)v_bias[s_off];
            #pragma unroll
            for (uint k = 0; k < 8u; k++) {
                tg_k[sg * 256u + d0 + k] = (bfloat16_t)((float)((kw >> (k * 4u)) & 15u) * ks + kb);
                tg_v[sg * 256u + d0 + k] = (bfloat16_t)((float)((vw >> (k * 4u)) & 15u) * vs + vb);
            }
        """
    else:
        raise ValueError(f"Unsupported sparse-gather SDPA bits={bits}")

    if split_k:
        range_code = """
            const uint sp = threadgroup_position_in_grid.z;
            const uint n_splits = meta[3];
            const uint h_kv = threadgroup_position_in_grid.y % kv_heads;
            const uint t = threadgroup_position_in_grid.y / kv_heads;
            const uint chunk = (count + n_splits - 1u) / n_splits;
            const uint j_start = sp * chunk;
            const uint j_end = min(count, j_start + chunk);
        """
        out_names = ["o_part", "lse_part"]
        out_code = """
            const ulong o_off = ((((ulong)sp * n_heads + h_q) * length + t) * 256u) + d0;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) o_part[o_off + k] = o_reg[k] * inv_l;
            if (lane == 0u) {
                lse_part[((ulong)sp * n_heads + h_q) * length + t] = (l_i > 0.0f) ? (m_i + metal::log(l_i)) : -1e38f;
            }
        """
    else:
        range_code = """
            const uint t = threadgroup_position_in_grid.y;
            const uint h_kv = threadgroup_position_in_grid.z;
            const uint j_start = 0u;
            const uint j_end = count;
        """
        out_names = ["out"]
        out_code = """
            const ulong o_off = (((ulong)h_q * length + t) * 256u) + d0;
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) out[o_off + k] = (bfloat16_t)(o_reg[k] * inv_l);
        """

    src = f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint length = meta[0];
        const uint count = meta[1];
        const uint cap = meta[2];
        const uint kv_heads = {kv_heads}u;
        const uint n_heads = {n_heads}u;
        {range_code}
        const uint h_q = h_kv * 8u + sg;
        const uint d0 = lane * 8u;

        constexpr float SCALE = 0.0625f; // 1 / sqrt(256)
        const ulong q_off = (((ulong)h_q * length + t) * 256u) + d0;
        float q_reg[8];
        #pragma unroll
        for (uint k = 0; k < 8u; k++) q_reg[k] = (float)q[q_off + k] * SCALE;

        float o_reg[8];
        #pragma unroll
        for (uint k = 0; k < 8u; k++) o_reg[k] = 0.0f;
        float m_i = -1e38f;
        float l_i = 0.0f;

        threadgroup bfloat16_t tg_k[8u * 256u];
        threadgroup bfloat16_t tg_v[8u * 256u];
        threadgroup uint tg_val[8];

        const ulong idx_base = (ulong)t * count;
        for (uint j0 = j_start; j0 < j_end; j0 += 8u) {{
            const uint j = j0 + sg;
            const bool ok = (j < j_end) && (valid[idx_base + j] != 0);
            if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
            if (ok) {{
                const int pos = indices[idx_base + j];
                {load_kv}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0; r < 8u; r++) {{
                if (tg_val[r] == 0u) continue;
                const uint ro = r * 256u + d0;
                float acc = 0.0f;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) acc = fma(q_reg[k], (float)tg_k[ro + k], acc);
                const float s = simd_sum(acc);
                const float m_new = max(m_i, s);
                const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
                const float p = metal::exp(s - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                #pragma unroll
                for (uint k = 0; k < 8u; k++) o_reg[k] = fma(p, (float)tg_v[ro + k], o_reg[k] * alpha);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        {out_code}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_sparse_sdpa_b{bits}_h{n_heads}x{kv_heads}_sk{int(split_k)}",
        input_names=in_names,
        output_names=out_names,
        source=src,
    )


@mx.compile
def split_k_sdpa_merge(o_part: mx.array, lse_part: mx.array) -> mx.array:
    """Merge split-K SDPA partial outputs and log-sum-exp terms into BF16."""
    m_max = mx.max(lse_part, axis=0, keepdims=True)
    w = mx.exp(lse_part - m_max)
    w = w / mx.maximum(mx.sum(w, axis=0, keepdims=True), 1e-30)
    return mx.sum(o_part * mx.expand_dims(w, axis=-1), axis=0, keepdims=True).astype(mx.bfloat16)
