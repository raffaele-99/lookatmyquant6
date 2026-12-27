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

_LAMQ_STORE_HEADER = """
template <typename T>
inline void lamq_store(device T* dst, ulong idx, float v) {
    dst[idx] = (T)v;
}
"""

# WHT-2048 core: 1 threadgroup (256 threads = 8 simdgroups x 32 lanes) per output row.
# Each thread loads 8 elements -> register H_8 -> 5 simd_shuffle_xor stages (H_32) ->
# 1 threadgroup barrier (8 KB float tg[2048]) -> register H_8 across simdgroups -> fp16 write.
_RHT2048_BODY = """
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
    #pragma unroll
    for (uint s = 0; s < 8u; s++) yp[s * 256u + tid] = (half)(v[s] * INV_S);
"""

# Single-sign RHT-2048: grid=(N_rows * 256, 1, 1), threadgroup=(256, 1, 1).
# Inputs: x[N_rows, 2048] (bf16), signs[2048] (f32) -> y[N_rows, 2048] (f16).
_RHT2048_SRC = (
    """
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = thread_index_in_simdgroup; // 0..31
    const device bfloat16_t* xp = x + (ulong)row * 2048u;
    const device float* sp = signs;
    device half* yp = y + (ulong)row * 2048u;
"""
    + _RHT2048_BODY
)

# Multi-sign RHT-2048: grid=(M * T * 256, 1, 1), threadgroup=(256, 1, 1).
# Inputs: x[T, 2048] (bf16), signs[M, 2048] (f32), meta=[T] (u32) -> y[M, T, 2048] (f16).
_RHT2048_MULTI_SRC = (
    """
    const uint blk = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = thread_index_in_simdgroup; // 0..31
    const uint T = meta[0];
    const uint mi = blk / T;
    const uint t = blk - mi * T;
    const device bfloat16_t* xp = x + (ulong)t * 2048u;
    const device float* sp = signs + (ulong)mi * 2048u;
    device half* yp = y + (ulong)blk * 2048u;
"""
    + _RHT2048_BODY
)

# Fused SwiGLU + 512-point RHT: grid=(N_slots * 256, 1, 1), threadgroup=(256, 1, 1).
# Inputs: gu[N_slots, 1024] (f32), s_dn[E, 512] (f32), eids[N_slots] (u32) -> y[N_slots, 512] (f16).
_RHT512_HEADER = """
    // 1-barrier SwiGLU + 512-point WHT (H_8 (x) H_64 via register pair + simd_shuffle_xor + 1 TG barrier).
    const uint slot = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = thread_index_in_simdgroup; // 0..31
    const uint eid = eids[slot];
    const device float* sp = s_dn + (ulong)eid * 512u;
    const uint base = tid * 2u;
"""
_SWIGLU_RHT512_INPUT = """
    const device float* gp = gu + (ulong)slot * 1024u;
    const device float* up = gp + 512u;
    const float g0 = (float)(bfloat16_t)gp[base];
    const float u0 = (float)(bfloat16_t)up[base];
    float v0 = (float)(bfloat16_t)((g0 / (1.0f + metal::precise::exp(-g0))) * u0) * sp[base];
    const float g1 = (float)(bfloat16_t)gp[base + 1u];
    const float u1 = (float)(bfloat16_t)up[base + 1u];
    float v1 = (float)(bfloat16_t)((g1 / (1.0f + metal::precise::exp(-g1))) * u1) * sp[base + 1u];
"""
_RHT512_INPUT = """
    const device bfloat16_t* mp = mid + (ulong)slot * 512u;
    float v0 = (float)mp[base] * sp[base];
    float v1 = (float)mp[base + 1u] * sp[base + 1u];
"""
_RHT512_BODY = """
    { float a = v0; v0 = a + v1; v1 = a - v1; }
    #pragma unroll
    for (uint s = 0; s < 5u; s++) {
        const uint d = 1u << s;
        const bool hi = (lane & d) != 0u;
        float o0 = simd_shuffle_xor(v0, (ushort)d);
        float o1 = simd_shuffle_xor(v1, (ushort)d);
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
        for (uint b = 0; b < 8u; b++) w[b] = tg[b * 64u + tid];
        float a, b;
        #pragma unroll
        for (uint k = 0; k < 8u; k += 2u) { a = w[k]; b = w[k + 1u]; w[k] = a + b; w[k + 1u] = a - b; }
        #pragma unroll
        for (uint k = 0; k < 8u; k += 4u) {
            a = w[k]; b = w[k + 2u]; w[k] = a + b; w[k + 2u] = a - b;
            a = w[k + 1u]; b = w[k + 3u]; w[k + 1u] = a + b; w[k + 3u] = a - b;
        }
        #pragma unroll
        for (uint k = 0; k < 4u; k++) { a = w[k]; b = w[k + 4u]; w[k] = a + b; w[k + 4u] = a - b; }
        constexpr float INV_S = 1.0f / 22.627416997969522f;
        device half* yp = y + (ulong)slot * 512u;
        #pragma unroll
        for (uint s = 0; s < 8u; s++) yp[s * 64u + tid] = (half)(w[s] * INV_S);
    }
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
    source=_RHT512_HEADER + _SWIGLU_RHT512_INPUT + _RHT512_BODY,
)
_RHT512_BITS_HEADER = """
    const uint slot = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint base = tid * 2u;
    const uint eid = eids[slot];
    const uint sw = s_bits[sign_offs[eid] + (base >> 5u)];
    const float s0 = ((sw >> (base & 31u)) & 1u) ? 1.0f : -1.0f;
    const float s1 = ((sw >> ((base + 1u) & 31u)) & 1u) ? 1.0f : -1.0f;
"""
_RHT512_BITS_INPUT = """
    const device bfloat16_t* mp = mid + (ulong)slot * 512u;
    float v0 = (float)mp[base] * s0;
    float v1 = (float)mp[base + 1u] * s1;
"""
_SWIGLU_RHT512_BITS_INPUT = """
    const device float* gp = gu + (ulong)slot * 1024u;
    const device float* up = gp + 512u;
    const float g0 = (float)(bfloat16_t)gp[base];
    const float u0 = (float)(bfloat16_t)up[base];
    float v0 = (float)(bfloat16_t)((g0 / (1.0f + metal::precise::exp(-g0))) * u0) * s0;
    const float g1 = (float)(bfloat16_t)gp[base + 1u];
    const float u1 = (float)(bfloat16_t)up[base + 1u];
    float v1 = (float)(bfloat16_t)((g1 / (1.0f + metal::precise::exp(-g1))) * u1) * s1;
"""
rht512_kernel = mx.fast.metal_kernel(
    name="lamq_rht512_f16",
    input_names=["mid", "s_dn", "eids"],
    output_names=["y"],
    source=_RHT512_HEADER + _RHT512_INPUT + _RHT512_BODY,
)
rht512_bits_kernel = mx.fast.metal_kernel(
    name="lamq_rht512_bits_f16",
    input_names=["mid", "s_bits", "sign_offs", "eids"],
    output_names=["y"],
    source=_RHT512_BITS_HEADER + _RHT512_BITS_INPUT + _RHT512_BODY,
)
swiglu_rht512_bits_kernel = mx.fast.metal_kernel(
    name="lamq_swiglu_rht512_bits_f16",
    input_names=["gu", "s_bits", "sign_offs", "eids"],
    output_names=["y"],
    source=_RHT512_BITS_HEADER + _SWIGLU_RHT512_BITS_INPUT + _RHT512_BODY,
)


# ---------------------------------------------------------------------------
# Fused Metal Gated DeltaNet kernels (T=1 decode, multi-step verify, dynamic-T prefill)
# ---------------------------------------------------------------------------

# Single-step GDN pre-conv + Q/K L2 norm: grid=(CD, 1, 1), threadgroup=(DK, 1, 1).
# Inputs: qkv[CD] (bf16/f32), cs[3, CD] (bf16/f32), w[4, CD] (f32) -> out[CD] (f32), cs_out[3, CD].
_GDN_PRE_SRC = """
    // Fused conv1d(k=4) + SiLU + Q/K L2-norm + conv-state shift for 1 token (BF16/FP32 native).
    // Threadgroup = one head (DK channels). Layout: [Q (HK*DK) | K (HK*DK) | V (HV*DV)].
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    float s0 = (float)cs[c], s1 = (float)cs[CD + c], s2 = (float)cs[2 * CD + c], s3 = (float)qkv[c];
    float v = s0 * w[c] + s1 * w[CD + c] + s2 * w[2 * CD + c] + s3 * w[3 * CD + c];
    v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
    lamq_store(cs_out, c, s1);
    lamq_store(cs_out, (ulong)CD + c, s2);
    lamq_store(cs_out, (ulong)(2 * CD) + c, s3);
    if (head < 2u * HK) {
        threadgroup float red[DK / 32];
        float ss = simd_sum(v * v);
        if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = 0.0f;
        for (uint i = 0; i < DK / 32; i++) ss += red[i];
        v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
    }
    out[c] = v;
"""

def _build_gdn_step_src(*, mode: str, fused_ab: bool, rows: int = 1, state_only: bool = False) -> str:
    """Build fused Metal GDN recurrence source (`mode` in {'single', 'multi', 'dyn'})."""
    if mode == "single":
        a_expr = "(float)ab_p[hv]" if fused_ab else "(float)a_p[hv]"
        b_expr = "(float)ab_p[HV + hv]" if fused_ab else "(float)b_p[hv]"
        return f"""
    // Fused GDN recurrence for 1 token in registers (zero intermediate state writes).
    // Grid: (32, DV, HV), Threadgroup: (32, 1, 1). state layout: [HV, DV, DK].
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const device float* q_ = x + hk * DK;
    const device float* k_ = x + HK * DK + hk * DK;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const device float* i_state = state_in + ((ulong)hv * DV + dv_idx) * DK;
    device float* o_state = state_out + ((ulong)hv * DV + dv_idx) * DK;
    const float sp = {a_expr} + dt_bias[hv];
    const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
    const float g = metal::precise::exp(A_exp_neg[hv] * softp);
    const float beta = 1.0f / (1.0f + metal::precise::exp(-{b_expr}));
    float st[n_per_t];
    float kv_mem = 0.0f;
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {{
        const uint s_idx = n_per_t * dk_idx + i;
        st[i] = i_state[s_idx] * g;
        kv_mem += st[i] * k_[s_idx];
    }}
    kv_mem = simd_sum(kv_mem);
    const float delta = (x[2u * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
    float o = 0.0f;
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {{
        const uint s_idx = n_per_t * dk_idx + i;
        st[i] = st[i] + k_[s_idx] * delta;
        o += st[i] * q_[s_idx];
        o_state[s_idx] = st[i];
    }}
    o = simd_sum(o);
    if (thread_index_in_simdgroup == 0) y[hv * DV + dv_idx] = o;
"""
    t_decl = "    const uint T_steps = t_meta[0];\n" if mode == "dyn" else ""
    t_bound = "T_steps" if mode == "dyn" else "T_STEPS"
    a_expr = "(float)ab_p[(ulong)gate_t * (2u * HV) + hv]" if fused_ab else "(float)a_p[(ulong)gate_t * HV + hv]"
    b_expr = "(float)ab_p[(ulong)gate_t * (2u * HV) + HV + hv]" if fused_ab else "(float)b_p[(ulong)gate_t * HV + hv]"
    # Each SIMD group owns independent value rows for the same key head.
    # In longer chunks, each lane computes the gates for one of 32 time steps.
    share_gates = mode == "dyn" and rows > 1 and not state_only
    gate_index = f"min(base + dk_idx, {t_bound} - 1u)" if share_gates else "base"
    gate_batch = 32 if share_gates else 1
    gate_count = "min(32u, T_steps - base)" if share_gates else "1u"
    decay = "simd_shuffle(decay, ushort(j))" if share_gates else "decay"
    rate = "simd_shuffle(rate, ushort(j))" if share_gates else "rate"
    unroll = "#pragma unroll 4" if share_gates else "#pragma unroll"
    write_y = "" if state_only else """
                o = simd_sum(o);
                if (dk_idx == 0) y[(ulong)t * y_stride + hv * DV + dv_idx + r] = o;
    """
    return f"""
    // Grid: (32, DV / R, HV). One SIMD group per R rows of state [HV, DV, DK].
    constexpr uint R = {rows}u;
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y * R;
{t_decl}    const device float* i_state = state_in + ((ulong)hv * DV + dv_idx) * DK;
    device float* o_state = state_out + ((ulong)hv * DV + dv_idx) * DK;
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];
    const ulong x_stride = 2u * HK * DK + HV * DV;
    const ulong y_stride = (ulong)HV * DV;
    float st[R][n_per_t];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {{
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {{
            st[r][i] = i_state[r * DK + n_per_t * dk_idx + i];
        }}
    }}
    for (uint base = 0; base < {t_bound}; base += {gate_batch}u) {{
        const uint gate_t = {gate_index};
        const float sp = {a_expr} + dtb;
        const float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
        const float decay = metal::precise::exp(a_en * softp);
        const float rate = 1.0f / (1.0f + metal::precise::exp(-{b_expr}));
        {unroll}
        for (uint j = 0; j < {gate_count}; ++j) {{
            const uint t = base + j;
            const float g = {decay};
            const float beta = {rate};
            const device float* xt = x + (ulong)t * x_stride;
            const device float* q_ = xt + hk * DK;
            const device float* k_ = xt + HK * DK + hk * DK;
            #pragma unroll
            for (uint r = 0; r < R; ++r) {{
                float kv_mem = 0.0f;
                #pragma unroll
                for (int i = 0; i < n_per_t; ++i) {{
                    const uint s_idx = n_per_t * dk_idx + i;
                    st[r][i] *= g;
                    kv_mem += st[r][i] * k_[s_idx];
                }}
                kv_mem = simd_sum(kv_mem);
                const float delta = (xt[2u * HK * DK + hv * DV + dv_idx + r] - kv_mem) * beta;
                float o = 0.0f;
                #pragma unroll
                for (int i = 0; i < n_per_t; ++i) {{
                    const uint s_idx = n_per_t * dk_idx + i;
                    st[r][i] += k_[s_idx] * delta;
                    o += st[r][i] * q_[s_idx];
                }}
                {write_y}
            }}
        }}
    }}
    #pragma unroll
    for (uint r = 0; r < R; ++r) {{
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {{
            o_state[r * DK + n_per_t * dk_idx + i] = st[r][i];
        }}
    }}
"""


_GDN_STEP_SRC = _build_gdn_step_src(mode="single", fused_ab=False)
_GDN_STEP_AB_SRC = _build_gdn_step_src(mode="single", fused_ab=True)
_GDN_STEP_MULTI_SRC = _build_gdn_step_src(mode="multi", fused_ab=False)
_GDN_STEP_MULTI_AB_SRC = _build_gdn_step_src(mode="multi", fused_ab=True)
_GDN_STEP_DYN_SRC = _build_gdn_step_src(mode="dyn", fused_ab=False)
_GDN_STEP_DYN_AB_SRC = _build_gdn_step_src(mode="dyn", fused_ab=True)

# Fused per-head GDN RMSNorm + gate: grid=(T * HV * DV, 1, 1), threadgroup=(DV, 1, 1).
# Inputs: y[T*HV*DV] (f32), z[T*HV*DV] (bf16/f32), w[DV] (f32) -> out[T*HV*DV] (bf16/f32).
_GDN_POST_SRC = """
    // Fused per-head RMSNorm + sigmoid/silu(z) gate (BF16/FP32 z, w, and output). Threadgroup = one head (DV).
    const uint i = thread_position_in_grid.x;
    const float v = float(ACT(y[i]));
    threadgroup float red[DV / 32];
    float ss = simd_sum(v * v);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint j = 0; j < DV / 32; j++) ss += red[j];
    const float zz = (float)z[i];
    const float g = GATE_SIGMOID ? (1.0f / (1.0f + metal::precise::exp(-zz))) : (zz / (1.0f + metal::precise::exp(-zz)));
    const ACT norm = ACT(v * metal::precise::rsqrt(ss / (float)DV + EPS));
    lamq_store(out, i, float(ACT(float(norm) * (float)w[i % DV])) * g);
"""

# Multi-step GDN pre-conv + rollback history (T_STEPS in 2..6): grid=(CD, 1, 1), threadgroup=(DK, 1, 1).
# Inputs: qkv[T, CD], cs[3, CD], w[4, CD] -> out[T, CD] (f32), cs_out[3, CD], cs_hist[T, 3, CD].
_GDN_PRE_MULTI_SRC = """
    // Fused multi-step conv1d(k=4) + SiLU + Q/K L2-norm for T_STEPS tokens in 1 launch (BF16/FP32 native).
    // Grid: (CD, 1, 1), Threadgroup: (DK, 1, 1).
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    const bool norm_qk = head < 2u * HK;
    float s0 = (float)cs[c], s1 = (float)cs[CD + c], s2 = (float)cs[2 * CD + c];
    const float w0 = w[c], w1 = w[CD + c], w2 = w[2 * CD + c], w3 = w[3 * CD + c];
    threadgroup float red[DK / 32];
    for (uint t = 0; t < T_STEPS; ++t) {
        const float s3 = (float)qkv[(ulong)t * CD + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
        s0 = s1; s1 = s2; s2 = s3;
        lamq_store(cs_hist, ((ulong)t * 3u + 0u) * CD + c, s0);
        lamq_store(cs_hist, ((ulong)t * 3u + 1u) * CD + c, s1);
        lamq_store(cs_hist, ((ulong)t * 3u + 2u) * CD + c, s2);
        if (norm_qk) {
            float ss = simd_sum(v * v);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            for (uint i = 0; i < DK / 32; i++) ss += red[i];
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[(ulong)t * CD + c] = v;
    }
    lamq_store(cs_out, c, s0);
    lamq_store(cs_out, (ulong)CD + c, s1);
    lamq_store(cs_out, (ulong)(2 * CD) + c, s2);
"""

# Dynamic-T GDN pre-conv (prefill, no history): grid=(CD, 1, 1), threadgroup=(DK, 1, 1).
# Inputs: qkv[T, CD], cs[3, CD], w[4, CD], t_meta=[T] (u32) -> out[T, CD] (f32), cs_out[3, CD].
_GDN_PRE_DYN_SRC = """
    // Fused dynamic-T conv1d(k=4) + SiLU + Q/K L2-norm for prefill chunks (no hist buffer, BF16/FP32 native).
    // Grid: (CD, 1, 1), Threadgroup: (DK, 1, 1).
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    const bool norm_qk = head < 2u * HK;
    const uint T_steps = t_meta[0];
    float s0 = (float)cs[c], s1 = (float)cs[CD + c], s2 = (float)cs[2 * CD + c];
    const float w0 = w[c], w1 = w[CD + c], w2 = w[2 * CD + c], w3 = w[3 * CD + c];
    threadgroup float red[DK / 32];
    for (uint t = 0; t < T_steps; ++t) {
        const float s3 = (float)qkv[(ulong)t * CD + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
        s0 = s1; s1 = s2; s2 = s3;
        if (norm_qk) {
            float ss = simd_sum(v * v);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            for (uint i = 0; i < DK / 32; i++) ss += red[i];
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[(ulong)t * CD + c] = v;
    }
    lamq_store(cs_out, c, s0);
    lamq_store(cs_out, (ulong)CD + c, s1);
    lamq_store(cs_out, (ulong)(2 * CD) + c, s2);
"""

# Time-tiled dynamic-T GDN pre-conv (prefill, no history): grid=(CD, ceil(T/TILE_T), 1), threadgroup=(DK, 1, 1).
# Each tile reads its 3-token input halo from `cs` / preceding `qkv`; only the final tile writes `cs_out`.
_GDN_PRE_DYN_TILED_SRC = """
    // Fused time-tiled dynamic-T conv1d(k=4) + SiLU + Q/K L2-norm (bit-exact with sequential pre-conv).
    // Grid: (CD, ceil(T / TILE_T), 1), Threadgroup: (DK, 1, 1).
    const uint c = thread_position_in_grid.x;
    const uint tile = threadgroup_position_in_grid.y;
    const uint head = c / DK;
    const bool norm_qk = head < 2u * HK;
    const uint T_steps = t_meta[0];
    const uint t0 = tile * TILE_T;
    if (t0 >= T_steps) return;
    const uint t_end = min(t0 + TILE_T, T_steps);
    float s0 = (t0 >= 3u) ? (float)qkv[(ulong)(t0 - 3u) * CD + c] : (float)cs[(ulong)t0 * CD + c];
    float s1 = (t0 >= 2u) ? (float)qkv[(ulong)(t0 - 2u) * CD + c] : (float)cs[(ulong)(t0 + 1u) * CD + c];
    float s2 = (t0 >= 1u) ? (float)qkv[(ulong)(t0 - 1u) * CD + c] : (float)cs[(ulong)(t0 + 2u) * CD + c];
    const float w0 = w[c], w1 = w[CD + c], w2 = w[2 * CD + c], w3 = w[3 * CD + c];
    threadgroup float red[DK / 32];
    for (uint t = t0; t < t_end; ++t) {
        const float s3 = (float)qkv[(ulong)t * CD + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
        s0 = s1; s1 = s2; s2 = s3;
        if (norm_qk) {
            float ss = simd_sum(v * v);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            for (uint i = 0; i < DK / 32; i++) ss += red[i];
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[(ulong)t * CD + c] = v;
    }
    if (t_end == T_steps) {
        lamq_store(cs_out, c, s0);
        lamq_store(cs_out, (ulong)CD + c, s1);
        lamq_store(cs_out, (ulong)(2 * CD) + c, s2);
    }
"""

gdn_pre_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre",
    input_names=["qkv", "cs", "w"],
    output_names=["out", "cs_out"],
    header=_LAMQ_STORE_HEADER,
    source=_GDN_PRE_SRC,
)
gdn_step_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_SRC,
)
gdn_step_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_AB_SRC,
)
gdn_pre_multi_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre_multi",
    input_names=["qkv", "cs", "w"],
    output_names=["out", "cs_out", "cs_hist"],
    header=_LAMQ_STORE_HEADER,
    source=_GDN_PRE_MULTI_SRC,
)
gdn_step_multi_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_multi",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_MULTI_SRC,
)
gdn_step_multi_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_multi_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_MULTI_AB_SRC,
)
gdn_pre_dyn_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre_dyn",
    input_names=["qkv", "cs", "w", "t_meta"],
    output_names=["out", "cs_out"],
    header=_LAMQ_STORE_HEADER,
    source=_GDN_PRE_DYN_SRC,
)
gdn_pre_dyn_tiled_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre_dyn_tiled",
    input_names=["qkv", "cs", "w", "t_meta"],
    output_names=["out", "cs_out"],
    header=_LAMQ_STORE_HEADER,
    source=_GDN_PRE_DYN_TILED_SRC,
)
gdn_step_dyn_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_dyn",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_DYN_SRC,
)
gdn_step_dyn_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_dyn_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
    output_names=["y", "state_out"],
    source=_GDN_STEP_DYN_AB_SRC,
)

gdn_step_tiled_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_tiled_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
    output_names=["y", "state_out"],
    source=_build_gdn_step_src(mode="dyn", fused_ab=True, rows=8),
)
gdn_rollback_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_rollback_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
    output_names=["state_out"],
    source=_build_gdn_step_src(mode="dyn", fused_ab=True, state_only=True),
)

_GDN_PRE_TREE_SRC = """
    // Tree-structured causal conv1d(k=4) + SiLU + Q/K L2-norm for DFS-preorder SpecTree (T <= 16).
    // Grid: (CD, 1, 1), Threadgroup: (DK, 1, 1).
    const uint c = thread_position_in_grid.x;
    const uint head = c / DK;
    const bool norm_qk = head < 2u * HK;
    const uint T_steps = t_meta[0];
    const float w0 = w[c], w1 = w[CD + c], w2 = w[2 * CD + c], w3 = w[3 * CD + c];
    threadgroup float red[DK / 32];
    for (uint t = 0; t < T_steps; ++t) {
        const int a0 = anc_idx[t * 3u + 0u];
        const int a1 = anc_idx[t * 3u + 1u];
        const int a2 = anc_idx[t * 3u + 2u];
        const float s0 = (a0 < 0) ? (float)cs[(ulong)(a0 + 3) * CD + c] : (float)qkv[(ulong)a0 * CD + c];
        const float s1 = (a1 < 0) ? (float)cs[(ulong)(a1 + 3) * CD + c] : (float)qkv[(ulong)a1 * CD + c];
        const float s2 = (a2 < 0) ? (float)cs[(ulong)(a2 + 3) * CD + c] : (float)qkv[(ulong)a2 * CD + c];
        const float s3 = (float)qkv[(ulong)t * CD + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        v = float(ACT(v / (1.0f + metal::precise::exp(-v))));
        if (norm_qk) {
            float ss = simd_sum(v * v);
            if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            for (uint i = 0; i < DK / 32; i++) ss += red[i];
            v *= metal::precise::rsqrt(ss + 1e-6f) * (head < HK ? metal::precise::rsqrt((float)DK) : 1.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[(ulong)t * CD + c] = v;
    }
"""

_GDN_STEP_TREE_AB_SRC = """
    // DFS-preorder tree GDN recurrence in registers (0 B extra DRAM, bit-exact per branch).
    // Grid: (32, DV, HV), Threadgroup: (32, 8, 1).
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const uint T_steps = t_meta[0];
    const device float* i_state = state_in + ((ulong)hv * DV + dv_idx) * DK;
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];
    const ulong x_stride = 2u * HK * DK + HV * DV;
    const ulong y_stride = (ulong)HV * DV;
    float st[n_per_t];
    float st_stk[MAX_STACK][n_per_t];
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
        st[i] = i_state[n_per_t * dk_idx + i];
    }
    uint rem[16];
    for (uint u = 0; u < T_steps; ++u) rem[u] = child_counts[u];
    uint sp = 0u;
    int prev = -1;
    for (uint t = 0; t < T_steps; ++t) {
        if (t > 0u) {
            const int par = parents[t];
            if (par != prev) {
                const uint top = sp - 1u;
                #pragma unroll
                for (int i = 0; i < n_per_t; ++i) st[i] = st_stk[top][i];
                rem[par] -= 1u;
                if (rem[par] == 0u) sp -= 1u;
            } else {
                rem[par] -= 1u;
                if (rem[par] > 0u) {
                    #pragma unroll
                    for (int i = 0; i < n_per_t; ++i) st_stk[sp][i] = st[i];
                    sp += 1u;
                }
            }
        }
        const float sp_val = (float)ab_p[(ulong)t * (2u * HV) + hv] + dtb;
        const float softp = sp_val > 20.0f ? sp_val : metal::precise::log(1.0f + metal::precise::exp(sp_val));
        const float g = metal::precise::exp(a_en * softp);
        const float beta = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)t * (2u * HV) + HV + hv]));
        const device float* xt = x + (ulong)t * x_stride;
        const device float* q_ = xt + hk * DK;
        const device float* k_ = xt + HK * DK + hk * DK;
        float kv_mem = 0.0f;
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] *= g;
            kv_mem += st[i] * k_[s_idx];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (xt[2u * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
        float o = 0.0f;
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] += k_[s_idx] * delta;
            o += st[i] * q_[s_idx];
        }
        o = simd_sum(o);
        if (dk_idx == 0u) y[(ulong)t * y_stride + hv * DV + dv_idx] = o;
        prev = (int)t;
    }
"""

_GDN_ROLLBACK_PATH_AB_SRC = """
    // Bit-exact GDN state commit replaying only accepted `path_nodes[0..P-1]`.
    // Grid: (32, DV, HV), Threadgroup: (32, 8, 1).
    const uint hv = thread_position_in_grid.z;
    const uint hk = hv / (HV / HK);
    constexpr int n_per_t = DK / 32;
    const uint dk_idx = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const uint path_len = t_meta[0];
    const device float* i_state = state_in + ((ulong)hv * DV + dv_idx) * DK;
    device float* o_state = state_out + ((ulong)hv * DV + dv_idx) * DK;
    const float a_en = A_exp_neg[hv];
    const float dtb = dt_bias[hv];
    const ulong x_stride = 2u * HK * DK + HV * DV;
    float st[n_per_t];
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
        st[i] = i_state[n_per_t * dk_idx + i];
    }
    for (uint step = 0; step < path_len; ++step) {
        const uint t = path_nodes[step];
        const float sp_val = (float)ab_p[(ulong)t * (2u * HV) + hv] + dtb;
        const float softp = sp_val > 20.0f ? sp_val : metal::precise::log(1.0f + metal::precise::exp(sp_val));
        const float g = metal::precise::exp(a_en * softp);
        const float beta = 1.0f / (1.0f + metal::precise::exp(-(float)ab_p[(ulong)t * (2u * HV) + HV + hv]));
        const device float* xt = x + (ulong)t * x_stride;
        const device float* k_ = xt + HK * DK + hk * DK;
        float kv_mem = 0.0f;
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] *= g;
            kv_mem += st[i] * k_[s_idx];
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (xt[2u * HK * DK + hv * DV + dv_idx] - kv_mem) * beta;
        #pragma unroll
        for (int i = 0; i < n_per_t; ++i) {
            const uint s_idx = n_per_t * dk_idx + i;
            st[i] += k_[s_idx] * delta;
        }
    }
    #pragma unroll
    for (int i = 0; i < n_per_t; ++i) {
        o_state[n_per_t * dk_idx + i] = st[i];
    }
"""

gdn_pre_tree_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_pre_tree",
    input_names=["qkv", "cs", "w", "anc_idx", "t_meta"],
    output_names=["out"],
    header=_LAMQ_STORE_HEADER,
    source=_GDN_PRE_TREE_SRC,
)
gdn_step_tree_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_step_tree_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in", "parents", "child_counts", "t_meta"],
    output_names=["y"],
    source=_GDN_STEP_TREE_AB_SRC,
)
gdn_rollback_path_ab_kernel = mx.fast.metal_kernel(
    name="lamq_gdn_rollback_path_ab",
    input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "state_in", "path_nodes", "t_meta"],
    output_names=["state_out"],
    source=_GDN_ROLLBACK_PATH_AB_SRC,
)

_gdn_post_ks: dict[tuple[float, bool], Any] = {}


def get_gdn_post_kernel(eps: float, gate_sigmoid: bool):
    """Return cached fused Metal GDN post-norm + gate kernel for `(eps, gate_sigmoid)`."""
    eps = float(eps)
    gate_sigmoid = bool(gate_sigmoid)
    key = (eps, gate_sigmoid)
    k = _gdn_post_ks.get(key)
    if k is None:
        src = _GDN_POST_SRC.replace("EPS", f"{eps!r}f").replace("GATE_SIGMOID", "1" if gate_sigmoid else "0")
        k = mx.fast.metal_kernel(
            name=f"lamq_gdn_post_{int(gate_sigmoid)}_{len(_gdn_post_ks)}",
            input_names=["y", "z", "w"],
            output_names=["out"],
            header=_LAMQ_STORE_HEADER,
            source=src,
        )
        _gdn_post_ks[key] = k
    return k


# ---------------------------------------------------------------------------
# Fused Metal QSA Indexer Scorer (reads BF16/FP32 compressed keys directly -> FP32 scores)
# ---------------------------------------------------------------------------

# Fused QSA indexer scorer: grid=(ceil(n_groups / 32) * 256, n, 1), threadgroup=(256, 1, 1).
# Inputs: iq[n, H, D] (bf16/f32), groups[key_count, D] (bf16/f32), complete[n] (i32/u32), meta=[n_groups] (u32).
# n_groups is the padded width of the output. complete never exceeds key_count.
# Output: scores[n, n_groups] (f32) with exact FP32 accumulation and causal -INFINITY masking.
_QSA_SCORE_SRC = """
    // Fused ReLU(iq @ groups.T).sum(head) + causal mask in FP32 without casting/transposing groups.
    // Grid: (ceil(n_groups / 32) * 256, n, 1), Threadgroup: (256, 1, 1).
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.y;
    const uint n_groups = meta[0];
    const int comp_i = (int)complete[r];
    const uint comp = (comp_i > 0) ? (uint)comp_i : 0u;
    const ulong iq_base = (ulong)r * (H * D);
    threadgroup float tg_iq[H * D];
    for (uint i = tid; i < (uint)(H * D); i += 256u) {
        tg_iq[i] = (float)iq[iq_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g_base = threadgroup_position_in_grid.x * 32u;
    constexpr uint n_per_t = D / 32u;
    for (uint iter = 0; iter < 4u; iter++) {
        const uint g = g_base + iter * 8u + sg;
        if (g >= n_groups) break;
        if (g >= comp) {
            if (lane == 0u) scores[(ulong)r * n_groups + g] = -INFINITY;
            continue;
        }
        const ulong g_off = (ulong)g * D;
        float kv[n_per_t];
        #pragma unroll
        for (uint i = 0; i < n_per_t; i++) {
            kv[i] = (float)groups[g_off + i * 32u + lane];
        }
        float total = 0.0f;
        #pragma unroll
        for (uint h = 0; h < H; h++) {
            float acc = 0.0f;
            #pragma unroll
            for (uint i = 0; i < n_per_t; i++) {
                acc = fma(tg_iq[h * D + i * 32u + lane], kv[i], acc);
            }
            float dot = simd_sum(acc);
            if (lane == 0u && dot > 0.0f) total += dot;
        }
        if (lane == 0u) scores[(ulong)r * n_groups + g] = total;
    }
"""

qsa_score_kernel = mx.fast.metal_kernel(
    name="lamq_qsa_score_f32",
    input_names=["iq", "groups", "complete", "meta"],
    output_names=["scores"],
    source=_QSA_SCORE_SRC,
)

# Each vector component scores a different query from the same key.
# Keep the scalar kernel's FP32 accumulation order for each query.
qsa_score_multi_kernel = mx.fast.metal_kernel(
    name="lamq_qsa_score_multi_f32",
    input_names=["iq", "groups", "complete", "meta"],
    output_names=["scores"],
    source="""
        using Rows = metal::vec<float, R>;
        const uint lane = thread_index_in_simdgroup;
        const uint base = threadgroup_position_in_grid.x * 64u + simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y * R;
        const uint width = meta[0];
        const uint count = PARTIAL ? min(uint(R), meta[1] - row) : uint(R);
        int limit = int(complete[row]);
        float query[R * 16u];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint t = row + min(r, count - 1u);
            limit = max(limit, int(complete[t]));
            #pragma unroll
            for (uint i = 0; i < 16u; ++i)
                query[r * 16u + i] = (float)iq[t * 512u + i * 32u + lane];
        }

        #pragma unroll 2
        for (uint it = 0; it < 16u; ++it) {
            const uint g = base + it * 4u;
            if (g >= width) break;
            if (int(g) >= limit) {
                if (lane == 0u) {
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) if (r < count) scores[(row + r) * width + g] = -INFINITY;
                }
                continue;
            }
            float key[4];
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                key[i] = (float)groups[g * 128u + i * 32u + lane];

            Rows total(0.0f);
            #pragma unroll
            for (uint h = 0; h < 4u; ++h) {
                Rows acc(0.0f);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    Rows q;
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) q[r] = query[r * 16u + h * 4u + i];
                    acc = fma(q, Rows(key[i]), acc);
                }
                const Rows dot = simd_sum(acc);
                #pragma unroll
                for (uint r = 0; r < R; ++r)
                    if (lane == 0u && dot[r] > 0.0f) total[r] += dot[r];
            }
            if (lane == 0u) {
                #pragma unroll
                for (uint r = 0; r < R; ++r)
                    if (r < count) scores[(row + r) * width + g] = int(g) < int(complete[row + r]) ? total[r] : -INFINITY;
            }
        }
    """,
)

# Fused multi-query QSA scorer + exact block-maxima emission for block_topk_indices (BW in {4, 8, 16}).
qsa_score_multi_bmax_kernel = mx.fast.metal_kernel(
    name="lamq_qsa_score_multi_bmax_f32",
    input_names=["iq", "groups", "complete", "meta"],
    output_names=["scores", "bmax"],
    source="""
        using Rows = metal::vec<float, R>;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint base = tg_x * 64u + sg;
        const uint row = threadgroup_position_in_grid.y * R;
        const uint width = meta[0];
        const uint count = PARTIAL ? min(uint(R), meta[1] - row) : uint(R);
        const uint n_blocks = width / BW;
        constexpr uint ITERS_PER_BLK = BW / 4u;
        constexpr uint BLKS_PER_TG = 64u / BW;
        int limit = int(complete[row]);
        float query[R * 16u];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint t = row + min(r, count - 1u);
            limit = max(limit, int(complete[t]));
            #pragma unroll
            for (uint i = 0; i < 16u; ++i)
                query[r * 16u + i] = (float)iq[t * 512u + i * 32u + lane];
        }

        threadgroup float tg_max[R * 4u];
        for (uint bi = 0; bi < BLKS_PER_TG; ++bi) {
            float lmax[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) lmax[r] = -INFINITY;
            for (uint sub = 0; sub < ITERS_PER_BLK; ++sub) {
                const uint it = bi * ITERS_PER_BLK + sub;
                const uint g = base + it * 4u;
                if (g >= width) break;
                if (int(g) >= limit) {
                    if (lane == 0u) {
                        #pragma unroll
                        for (uint r = 0; r < R; ++r)
                            if (r < count) scores[(row + r) * width + g] = -INFINITY;
                    }
                    continue;
                }
                float key[4];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i)
                    key[i] = (float)groups[g * 128u + i * 32u + lane];

                Rows total(0.0f);
                #pragma unroll
                for (uint h = 0; h < 4u; ++h) {
                    Rows acc(0.0f);
                    #pragma unroll
                    for (uint i = 0; i < 4u; ++i) {
                        Rows q;
                        #pragma unroll
                        for (uint r = 0; r < R; ++r) q[r] = query[r * 16u + h * 4u + i];
                        acc = fma(q, Rows(key[i]), acc);
                    }
                    const Rows dot = simd_sum(acc);
                    #pragma unroll
                    for (uint r = 0; r < R; ++r)
                        if (lane == 0u && dot[r] > 0.0f) total[r] += dot[r];
                }
                if (lane == 0u) {
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                        if (r < count) {
                            const float sc = int(g) < int(complete[row + r]) ? total[r] : -INFINITY;
                            scores[(row + r) * width + g] = sc;
                            lmax[r] = sc > lmax[r] ? sc : lmax[r];
                        }
                    }
                }
            }
            const uint b_id = tg_x * BLKS_PER_TG + bi;
            if (b_id < n_blocks) {
                if (lane == 0u) {
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) tg_max[r * 4u + sg] = lmax[r];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u && lane == 0u) {
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                        if (r < count) {
                            float m0 = tg_max[r * 4u + 0u];
                            float m1 = tg_max[r * 4u + 1u];
                            float m2 = tg_max[r * 4u + 2u];
                            float m3 = tg_max[r * 4u + 3u];
                            float m01 = m1 > m0 ? m1 : m0;
                            float m23 = m3 > m2 ? m3 : m2;
                            bmax[(row + r) * n_blocks + b_id] = m23 > m01 ? m23 : m01;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    """,
)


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
    group_size: int | None = None,
):
    """Sparse Metal SDPA with explicit positions or compact group IDs and causal lengths."""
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

    if group_size is None:
        index_base = "const ulong idx_base = (ulong)t * count;"
        index_code = """
            const bool ok = (j < j_end) && (valid[idx_base + j] != 0);
            const int pos = ok ? indices[idx_base + j] : 0;
        """
    else:
        if type(group_size) is not int or group_size < 1:
            raise ValueError("Sparse attention group size must be positive")
        # Each query has a fixed number of complete groups and one partial tail.
        # A query early in the tile can see fewer complete groups than later rows.
        in_names[-3:-1] = ["group_ids", "counts"]
        index_base = f"""
        constexpr uint gs = {group_size}u;
        const uint keep = count / gs - 1u;
        const uint seen = (uint)counts[t];
        const uint tail = seen / gs * gs;
        const ulong idx_base = (ulong)t * keep;
        """
        index_code = """
            const bool grouped = j < keep * gs;
            const uint base = grouped ? (uint)group_ids[idx_base + j / gs] * gs : tail;
            const uint pos = base + j % gs;
            const bool ok = j < j_end && pos < (grouped ? tail : seen);
        """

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

        {index_base}
        for (uint j0 = j_start; j0 < j_end; j0 += 8u) {{
            const uint j = j0 + sg;
            {index_code}
            if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
            if (ok) {{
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
        name=f"lamq_sparse_sdpa_b{bits}_h{n_heads}x{kv_heads}_sk{int(split_k)}_g{group_size or 0}",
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


# ---------------------------------------------------------------------------
# Fused FP32 256-expert MoE router (zero-SRAM multi-token GEMV + top-8 softmax)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def make_router_fp32_256_kernel(t_static: int, sg: int, w_bf16: bool = False):
    """Build exact-FP32 256x2048 router GEMV reading `w` (FP32 or BF16) once across `t_static` BF16 tokens."""
    if not (1 <= t_static <= 8) or sg not in (4, 8, 16):
        raise ValueError(f"Unsupported router kernel params: t_static={t_static}, sg={sg}")
    if w_bf16:
        w_decl = "const device bfloat16_t* wp = w + (ulong)e * 2048u;"
        w_load = "const device bfloat16_t* wr = wp + col;\n        const float4 wv = float4((float)wr[0], (float)wr[1], (float)wr[2], (float)wr[3]);"
        sfx = "_bf16"
    else:
        w_decl = "const device float4* wp = (const device float4*)(w + (ulong)e * 2048u);"
        w_load = "const float4 wv = wp[c4];"
        sfx = ""
    src = f"""
    constexpr uint SG = {sg}u;
    constexpr uint TT = {t_static}u;
    const uint e = threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    {w_decl}
    float acc[TT];
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) acc[t] = 0.0f;
    #pragma unroll 4
    for (uint it = 0u; it < 16u; ++it) {{
        const uint c4 = it * 32u + lane;
        const uint col = c4 * 4u;
        {w_load}
        #pragma unroll
        for (uint t = 0u; t < TT; ++t) {{
            const device bfloat16_t* xp = x + (ulong)t * 2048u + col;
            const float4 xv = float4((float)xp[0], (float)xp[1], (float)xp[2], (float)xp[3]);
            acc[t] += dot(wv, xv);
        }}
    }}
    #pragma unroll
    for (uint t = 0u; t < TT; ++t) {{
        float s = simd_sum(acc[t]);
        if (lane == 0u) logits[(ulong)t * 256u + e] = s;
    }}
"""
    return mx.fast.metal_kernel(
        name=f"lamq_router_fp32_256_sg{sg}_t{t_static}{sfx}",
        input_names=["x", "w"],
        output_names=["logits"],
        source=src,
    )


router_top8_256_kernel = mx.fast.metal_kernel(
    name="lamq_router_top8_256",
    input_names=["logits"],
    output_names=["part", "top_w"],
    source="""
    const uint t = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint sg = simdgroup_index_in_threadgroup;    // 0..7
    const uint lane = thread_index_in_simdgroup;       // 0..31
    const float lg = logits[(ulong)t * 256u + tid];
    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_v[2][8];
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
        if (lane == 0u) {
            tg_v[buf][sg] = vm;
            tg_i[buf][sg] = best_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = tg_v[buf][0];
        uint best_e = tg_i[buf][0];
        #pragma unroll
        for (uint i = 1u; i < 8u; ++i) {
            const float vi = tg_v[buf][i];
            const uint ei = tg_i[buf][i];
            if (vi > gm || (vi == gm && ei < best_e)) {
                gm = vi;
                best_e = ei;
            }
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
            part[(ulong)t * 8u + r] = (int)win_e[r];
            top_w[(ulong)t * 8u + r] = win_p[r] * inv;
        }
    }
""",
)


_MPP_HEADER_COMMON = (
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace mpp::tensor_ops;\n"
)

_GDN_CHUNK_S1_C32_SRC = """
    constexpr uint C = 32u, D = 128u;
    constexpr uint CD = 2u * uint(HK) * D + uint(HV) * D;
    uint tid = thread_position_in_threadgroup.x;
    uint c = threadgroup_position_in_grid.x;
    uint hv = threadgroup_position_in_grid.y;
    uint rep = uint(HV) / uint(HK);
    uint hk = hv / rep;
    bool write_qk = (hv == hk * rep);
    uint T_len = t_meta[0];
    uint n_chunks = (T_len + 31u) >> 5u;
    uint t_base = c * 32u;
    uint t_cnt = (t_base < T_len) ? min(32u, T_len - t_base) : 0u;

    threadgroup half  tg_K[32u * 128u];
    threadgroup half  tg_Q[32u * 128u];
    threadgroup float tg_L[32u * 32u];
    threadgroup float tg_A[256u];
    threadgroup float tg_g[32u];
    threadgroup float tg_cs[32u];
    threadgroup float tg_beta[32u];

    if (tid < 32u) {
        uint tok = t_base + tid;
        if (tok < T_len) {
            float sp = float(ab_p[ulong(tok) * (2u * uint(HV)) + hv]) + dt_bias[hv];
            float softp = sp > 20.0f ? sp : metal::precise::log(1.0f + metal::precise::exp(sp));
            tg_g[tid] = A_exp_neg[hv] * softp;
            tg_beta[tid] = 1.0f / (1.0f + metal::precise::exp(-float(ab_p[ulong(tok) * (2u * uint(HV)) + uint(HV) + hv])));
        } else {
            tg_g[tid] = 0.0f;
            tg_beta[tid] = 0.0f;
        }
    }
    uint q_off = hk * D;
    uint k_off = uint(HK) * D + hk * D;
    ulong pack_base = (ulong(hk) * (n_chunks * 32u) + t_base) * D;
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint idx4 = tid + p * 128u;
        uint r = idx4 >> 5u;
        uint c4 = (idx4 & 31u) * 4u;
        uint tok = t_base + r;
        half4 kh = half4(0.0h), qh = half4(0.0h);
        if (tok < T_len) {
            kh = half4(clamp(*(const device float4*)(x + ulong(tok) * CD + k_off + c4), -65504.0f, 65504.0f));
            qh = half4(clamp(*(const device float4*)(x + ulong(tok) * CD + q_off + c4), -65504.0f, 65504.0f));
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

    ulong blk_off = (ulong(hv) * n_chunks + c) * 1024ul;
    #pragma unroll
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
        auto idx = cKK.get_multidimensional_index(i);
        uint j = uint(idx[0]), r = uint(idx[1]);
        float l_val = (r == j) ? 1.0f : 0.0f;
        float aqk_val = 0.0f;
        if (r < t_cnt && j <= r) {
            float decay_rj = metal::precise::exp(tg_cs[r] - tg_cs[j]);
            aqk_val = decay_rj * cQK[i];
            if (r > j) l_val = tg_beta[r] * decay_rj * cKK[i];
        }
        tg_L[r * 32u + j] = l_val;
        AQK_h[blk_off + r * 32u + j] = half(clamp(aqk_val, -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint blk = tid >> 3u, c_loc = tid & 7u, b0 = blk * 8u;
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
        uint blk = tid >> 6u, rem = tid & 63u, r = rem >> 3u, col = rem & 7u, off = blk * 16u;
        float acc = 0.0f;
        for (uint k_i = col; k_i < 8u; ++k_i) acc += tg_L[(off + 8u + r) * 32u + (off + k_i)] * tg_L[(off + k_i) * 32u + (off + col)];
        tg_A[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint blk = tid >> 6u, rem = tid & 63u, r = rem >> 3u, col = rem & 7u, off = blk * 16u;
        float acc = 0.0f;
        for (uint k_i = 0u; k_i <= r; ++k_i) acc -= tg_L[(off + 8u + r) * 32u + (off + 8u + k_i)] * tg_A[blk * 64u + k_i * 8u + col];
        tg_L[(off + 8u + r) * 32u + (off + col)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        uint idx = tid + p * 128u, r = idx >> 4u, col = idx & 15u;
        float acc = 0.0f;
        for (uint k_i = col; k_i < 16u; ++k_i) acc += tg_L[(16u + r) * 32u + k_i] * tg_L[k_i * 32u + col];
        tg_A[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        uint idx = tid + p * 128u, r = idx >> 4u, col = idx & 15u;
        float acc = 0.0f;
        for (uint k_i = 0u; k_i <= r; ++k_i) acc -= tg_L[(16u + r) * 32u + (16u + k_i)] * tg_A[k_i * 16u + col];
        tg_L[(16u + r) * 32u + col] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint idx = tid + p * 128u;
        T_h[blk_off + idx] = half(clamp(tg_L[idx], -65504.0f, 65504.0f));
    }
    if (tid < 32u) {
        float cs_end = (t_cnt > 0u) ? tg_cs[t_cnt - 1u] : 0.0f;
        device float* f_dst = factors + ((ulong(hv) * n_chunks + c) * 32ul + tid) * 4ul;
        f_dst[0] = tg_beta[tid];
        f_dst[1] = (tid < t_cnt) ? metal::precise::exp(tg_cs[tid]) : 0.0f;
        f_dst[2] = (tid < t_cnt) ? metal::precise::exp(cs_end - tg_cs[tid]) : 0.0f;
        f_dst[3] = metal::precise::exp(cs_end);
    }
"""

_GDN_CHUNK_S2_C32_SRC = """
    constexpr uint C = 32u, D = 128u;
    constexpr uint CD = 2u * uint(HK) * D + uint(HV) * D;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u, sg_id = tid >> 5u;
    uint gid = threadgroup_position_in_grid.x;
    uint hv = gid >> 2u;
    uint v0 = (gid & 3u) * 32u;
    uint hk = hv / (uint(HV) / uint(HK));
    uint T_len = t_meta[0];
    uint n_chunks = (T_len + 31u) >> 5u;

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
        (device half*)(K_h + ulong(hk) * (n_chunks * 32u) * 128ul), metal::extents<int, 128, metal::dynamic_extent>(int(n_chunks * 32u))
    );
    auto tQ_all = metal::tensor<device half, metal::extents<int, 128, metal::dynamic_extent>, metal::tensor_inline>(
        (device half*)(Q_h + ulong(hk) * (n_chunks * 32u) * 128ul), metal::extents<int, 128, metal::dynamic_extent>(int(n_chunks * 32u))
    );

    auto ks_i = tK_all.slice<32, 32>(int(sg_id * 32u), 0);
    auto cT_S = op_su.get_destination_cooperative_tensor<decltype(ks_i), decltype(tB), float>();
    const device float* st_in = state_in + (ulong(hv) * D + v0) * D;
    for (uint s = 0u; s < 4u; ++s) {
        #pragma unroll
        for (uint dv_l = sg_id; dv_l < 32u; dv_l += 4u) {
            float v = st_in[ulong(dv_l) * D + s * 32u + lane];
            tg_F[lane * 32u + dv_l] = v;
            tg_S[(s * 32u + lane) * 32u + dv_l] = half(clamp(v, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == s) cT_S.load(tF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint v_off = 2u * uint(HK) * D + hv * D + v0;

    for (uint c = 0u; c < n_chunks; ++c) {
        uint t_base = c * 32u;
        tg_f[tid] = factors[(ulong(hv) * n_chunks + c) * 128ul + tid];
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
            uint tok = t_base + r;
            float val = 0.0f;
            if (tok < T_len) {
                val = tg_f[r * 4u + 0u] * (x[ulong(tok) * CD + v_off + lane] - tg_f[r * 4u + 1u] * tg_F[r * 32u + lane]);
            }
            tg_B[r * 32u + lane] = half(clamp(val, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tT_dev = metal::tensor<device half, metal::extents<int, 32, 32>, metal::tensor_inline>(
            (device half*)(T_h + (ulong(hv) * n_chunks + c) * 1024ul), metal::extents<int, 32, 32>()
        );
        auto cU = op_mm.get_destination_cooperative_tensor<decltype(tT_dev), decltype(tB), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) cU[i] = 0.0f;
        op_mm.run(tT_dev, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            uint col = uint(idx[0]), row = uint(idx[1]);
            float u = cU[i];
            tg_U[row * 32u + col] = half(clamp(u, -65504.0f, 65504.0f));
            tg_B[row * 32u + col] = half(clamp(u * tg_f[row * 4u + 2u], -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto q0 = tQ_all.slice<32, 32>(0, int(t_base));
        auto cQS = op_mm.get_destination_cooperative_tensor<decltype(q0), decltype(s0), float>();
        auto tAQK_dev = metal::tensor<device half, metal::extents<int, 32, 32>, metal::tensor_inline>(
            (device half*)(AQK_h + (ulong(hv) * n_chunks + c) * 1024ul), metal::extents<int, 32, 32>()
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
            uint col = uint(idx[0]), row = uint(idx[1]);
            uint tok = t_base + row;
            if (tok < T_len) y_out[ulong(tok) * (uint(HV) * D) + hv * D + v0 + col] = tg_f[row * 4u + 1u] * cQS[i] + cAU[i];
        }

        float gam_end = tg_f[3u];
        #pragma unroll
        for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) cT_S[i] *= gam_end;
        auto ks = tK_all.slice<32, 32>(int(sg_id * 32u), int(t_base));
        op_su.run(ks, tB, cT_S);
        if (c + 1u < n_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) {
                auto idx = cT_S.get_multidimensional_index(i);
                uint col = uint(idx[0]), r = sg_id * 32u + uint(idx[1]);
                tg_S[r * 32u + col] = half(clamp(cT_S[i], -65504.0f, 65504.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device float* st_out = state_out + (ulong(hv) * D + v0) * D;
    for (uint s = 0u; s < 4u; ++s) {
        if (sg_id == s) cT_S.store(tF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint dv_l = sg_id; dv_l < 32u; dv_l += 4u) {
            st_out[ulong(dv_l) * D + s * 32u + lane] = tg_F[lane * 32u + dv_l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@lru_cache(maxsize=1)
def get_gdn_chunk_stage1_c32_kernel():
    """Lazy-compiled Metal 4 NAX Stage-1 chunkwise WY factorizer (`C=32, DK=DV=128`)."""
    return mx.fast.metal_kernel(
        name="lamq_gdn_chunk_s1_c32",
        input_names=["x", "ab_p", "A_exp_neg", "dt_bias", "t_meta"],
        output_names=["T_h", "AQK_h", "factors", "K_h", "Q_h"],
        header=_MPP_HEADER_COMMON,
        source=_GDN_CHUNK_S1_C32_SRC,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(maxsize=1)
def get_gdn_chunk_stage2_c32_kernel():
    """Lazy-compiled Metal 4 NAX Stage-2 chunkwise state evolution (`C=32, DK=DV=128`)."""
    return mx.fast.metal_kernel(
        name="lamq_gdn_chunk_s2_c32",
        input_names=["x", "T_h", "AQK_h", "factors", "K_h", "Q_h", "state_in", "t_meta"],
        output_names=["y_out", "state_out"],
        header=_MPP_HEADER_COMMON,
        source=_GDN_CHUNK_S2_C32_SRC,
        compile_options={"math_mode": "fast"},
    )


# ---------------------------------------------------------------------------
# Metal 4 NAX QSA Indexer Scorer (BM=64 groups x BN=32 query-heads x BK=64)
# ---------------------------------------------------------------------------

_QSA_SCORE_NAX_BMAX_SRC = """
    constexpr uint BG = 64u, NT = 128u;
    constexpr uint BW_SAFE = BW > 0 ? uint(BW) : 1u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint g_base = tg_x * BG;
    const uint r_base = tg_y * 64u;
    const uint width = meta[0];
    const uint n_rows = meta[1];
    if (g_base >= width || r_base >= n_rows) return;
    const uint r_cnt = min(64u, n_rows - r_base);
    const uint n_blocks = (BW > 0) ? (width / BW_SAFE) : 0u;

    threadgroup int tg_comp[64];
    if (tid < r_cnt) tg_comp[tid] = int(complete[r_base + tid]);
    else if (tid < 64u) tg_comp[tid] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_comp = 0;
    if (tid < 64u) max_comp = tg_comp[tid];
    max_comp = simd_max(max_comp);
    threadgroup int tg_maxc[2];
    if (lane == 0u && sg < 2u) tg_maxc[sg] = max_comp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_comp = max(tg_maxc[0], tg_maxc[1]);

    // Causal early exit: entire 64-group tile lies past every query's complete prefix.
    if (int(g_base) >= max_comp) {
        const uint g_end = min(BG, width - g_base);
        for (uint idx = tid; idx < r_cnt * g_end; idx += NT) {
            const uint rl = idx / g_end;
            const uint gl = idx - rl * g_end;
            scores[ulong(r_base + rl) * width + g_base + gl] = -INFINITY;
        }
        if (BW > 0) {
            const uint b_base = g_base / BW_SAFE;
            const uint b_end = min(BG / BW_SAFE, n_blocks - b_base);
            for (uint idx = tid; idx < r_cnt * b_end; idx += NT) {
                const uint rl = idx / b_end;
                const uint bl = idx - rl * b_end;
                bmax[ulong(r_base + rl) * n_blocks + b_base + bl] = -INFINITY;
            }
        }
        return;
    }

    // Load 64 compressed group keys x 128 bfloat into 16 KiB SRAM once for all <=64 queries.
    threadgroup bfloat tg_k[BG * 128u];
    threadgroup float tg_s[BG * 32u]; // 8 KiB -> 24 KiB total TG SRAM
    for (uint idx4 = tid; idx4 < (BG * 128u) / 4u; idx4 += NT) {
        const uint gl = idx4 >> 5u;
        const uint d4 = (idx4 & 31u) * 4u;
        const uint g = g_base + gl;
        if (int(g) < max_comp) {
            *(threadgroup bfloat4*)(tg_k + gl * 128u + d4) = *(const device bfloat4*)(groups + ulong(g) * 128ul + d4);
        } else {
            *(threadgroup bfloat4*)(tg_k + gl * 128u + d4) = bfloat4(0);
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
        (device bfloat*)iq, metal::extents<int, 128, metal::dynamic_extent>(int(n_rows * 4u))
    );
    auto tS_f32 = metal::tensor<threadgroup float, metal::extents<int, 32, 64>, metal::tensor_inline>(
        tg_s, metal::extents<int, 32, 64>()
    );
    auto tK0 = tK_full.template slice<64, 64>(0, 0);
    auto tK1 = tK_full.template slice<64, 64>(64, 0);

    for (uint sub = 0u; sub < r_cnt; sub += 8u) {
        const uint sub_cnt = min(8u, r_cnt - sub);
        const uint q_row0 = (r_base + sub) * 4u;
        auto tQ0 = tQ_all.template slice<64, 32>(0, int(q_row0));
        auto tQ1 = tQ_all.template slice<64, 32>(64, int(q_row0));
        auto cT = op.template get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tK0, tQ0, cT);
        op.run(tK1, tQ1, cT);
        cT.store(tS_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each simdgroup handles 2 of the 8 queries; each lane handles groups (lane, lane+32).
        #pragma unroll
        for (uint rp = 0u; rp < 2u; ++rp) {
            const uint tp = sg * 2u + rp;
            if (tp >= sub_cnt) continue;
            const uint r = r_base + sub + tp;
            const int comp = tg_comp[sub + tp];
            const uint g0 = g_base + lane;
            const uint g1 = g_base + lane + 32u;
            float sc0 = -INFINITY;
            if (int(g0) < comp && g0 < width) {
                const float4 h4 = *(const threadgroup float4*)(tg_s + lane * 32u + tp * 4u);
                sc0 = max(h4.x, 0.0f) + max(h4.y, 0.0f) + max(h4.z, 0.0f) + max(h4.w, 0.0f);
            }
            if (g0 < width) scores[ulong(r) * width + g0] = sc0;

            float sc1 = -INFINITY;
            if (int(g1) < comp && g1 < width) {
                const float4 h4 = *(const threadgroup float4*)(tg_s + (lane + 32u) * 32u + tp * 4u);
                sc1 = max(h4.x, 0.0f) + max(h4.y, 0.0f) + max(h4.z, 0.0f) + max(h4.w, 0.0f);
            }
            if (g1 < width) scores[ulong(r) * width + g1] = sc1;

            if (BW > 0) {
                if (BW_SAFE == 64u) {
                    float m = max(sc0, sc1);
                    m = max(m, simd_shuffle_xor(m, 1u));
                    m = max(m, simd_shuffle_xor(m, 2u));
                    m = max(m, simd_shuffle_xor(m, 4u));
                    m = max(m, simd_shuffle_xor(m, 8u));
                    m = max(m, simd_shuffle_xor(m, 16u));
                    if (lane == 0u) {
                        const uint b_idx = g_base / 64u;
                        if (b_idx < n_blocks) bmax[ulong(r) * n_blocks + b_idx] = m;
                    }
                } else {
                    float m0 = sc0, m1 = sc1;
                    if (BW_SAFE >= 2u)  { m0 = max(m0, simd_shuffle_xor(m0, 1u));  m1 = max(m1, simd_shuffle_xor(m1, 1u)); }
                    if (BW_SAFE >= 4u)  { m0 = max(m0, simd_shuffle_xor(m0, 2u));  m1 = max(m1, simd_shuffle_xor(m1, 2u)); }
                    if (BW_SAFE >= 8u)  { m0 = max(m0, simd_shuffle_xor(m0, 4u));  m1 = max(m1, simd_shuffle_xor(m1, 4u)); }
                    if (BW_SAFE >= 16u) { m0 = max(m0, simd_shuffle_xor(m0, 8u));  m1 = max(m1, simd_shuffle_xor(m1, 8u)); }
                    if (BW_SAFE >= 32u) { m0 = max(m0, simd_shuffle_xor(m0, 16u)); m1 = max(m1, simd_shuffle_xor(m1, 16u)); }
                    if ((lane & (BW_SAFE - 1u)) == 0u) {
                        const uint b0 = (g_base + lane) / BW_SAFE;
                        const uint b1 = (g_base + lane + 32u) / BW_SAFE;
                        if (b0 < n_blocks) bmax[ulong(r) * n_blocks + b0] = m0;
                        if (b1 < n_blocks) bmax[ulong(r) * n_blocks + b1] = m1;
                    }
                }
            }
        }
        if (sub + 8u < r_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@lru_cache(maxsize=1)
def get_qsa_score_nax_bmax_kernel():
    """Lazy-compiled Metal 4 NAX QSA indexer scorer (`BM=64 groups x BN=32 q-heads x BK=64`) with optional `bmax`."""
    return mx.fast.metal_kernel(
        name="lamq_qsa_score_nax_bmax_f32",
        input_names=["iq", "groups", "complete", "meta"],
        output_names=["scores", "bmax"],
        header=_MPP_HEADER_COMMON,
        source=_QSA_SCORE_NAX_BMAX_SRC,
        compile_options={"math_mode": "fast"},
    )


# ---------------------------------------------------------------------------
# Metal 4 NAX Sparse-Gather Online-Softmax SDPA (MQ=8, BK=64, D=256, bfloat)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def make_sparse_gather_sdpa_nax_kernel(
    bits: int,
    *,
    n_heads: int = 16,
    kv_heads: int = 2,
    head_dim: int = 256,
    group_size: int = 4,
):
    """Metal 4 NAX `bfloat` 8:1 GQA sparse-gather SDPA (`MQ=8, BK=64, D=256`, 21.6 KiB TG SRAM)."""
    if head_dim != 256 or n_heads != kv_heads * 8:
        raise ValueError(f"Unsupported NAX sparse SDPA shape: n_heads={n_heads}, kv_heads={kv_heads}, head_dim={head_dim}")
    if bits == 0:
        in_names = ["q", "k_cache", "v_cache", "group_ids", "counts", "meta"]
        load_k_half = """
            const ulong row_off = ((ulong)h_kv * cap + (ulong)pos) * 256ul + ulong(d_base + lan8 * 16u);
            dst_ptr[0] = *(const device bfloat4*)(k_cache + row_off);
            dst_ptr[1] = *(const device bfloat4*)(k_cache + row_off + 4u);
            dst_ptr[2] = *(const device bfloat4*)(k_cache + row_off + 8u);
            dst_ptr[3] = *(const device bfloat4*)(k_cache + row_off + 12u);
        """
        load_v_half = """
            const ulong row_off = ((ulong)h_kv * cap + (ulong)pos) * 256ul + ulong(d_base + lan8 * 16u);
            dst_ptr[0] = *(const device bfloat4*)(v_cache + row_off);
            dst_ptr[1] = *(const device bfloat4*)(v_cache + row_off + 4u);
            dst_ptr[2] = *(const device bfloat4*)(v_cache + row_off + 8u);
            dst_ptr[3] = *(const device bfloat4*)(v_cache + row_off + 12u);
        """
    elif bits == 8:
        in_names = ["q", "k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "group_ids", "counts", "meta"]
        load_k_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 64ul + ulong(dh * 32u + lan8 * 4u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint4 kw = *(const device uint4*)(k_cache + w_off);
            const float ks = float(k_scale[s_off]), kb = float(k_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(as_type<uchar4>(kw.x)), float4(ks), float4(kb)));
            dst_ptr[1] = bfloat4(fma(float4(as_type<uchar4>(kw.y)), float4(ks), float4(kb)));
            dst_ptr[2] = bfloat4(fma(float4(as_type<uchar4>(kw.z)), float4(ks), float4(kb)));
            dst_ptr[3] = bfloat4(fma(float4(as_type<uchar4>(kw.w)), float4(ks), float4(kb)));
        """
        load_v_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 64ul + ulong(dh * 32u + lan8 * 4u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint4 vw = *(const device uint4*)(v_cache + w_off);
            const float vs = float(v_scale[s_off]), vb = float(v_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(as_type<uchar4>(vw.x)), float4(vs), float4(vb)));
            dst_ptr[1] = bfloat4(fma(float4(as_type<uchar4>(vw.y)), float4(vs), float4(vb)));
            dst_ptr[2] = bfloat4(fma(float4(as_type<uchar4>(vw.z)), float4(vs), float4(vb)));
            dst_ptr[3] = bfloat4(fma(float4(as_type<uchar4>(vw.w)), float4(vs), float4(vb)));
        """
    elif bits == 4:
        in_names = ["q", "k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "group_ids", "counts", "meta"]
        load_k_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 32ul + ulong(dh * 16u + lan8 * 2u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint2 kw = *(const device uint2*)(k_cache + w_off);
            const float ks = float(k_scale[s_off]), kb = float(k_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(float(kw.x & 15u), float((kw.x >> 4u) & 15u), float((kw.x >> 8u) & 15u), float((kw.x >> 12u) & 15u)), float4(ks), float4(kb)));
            dst_ptr[1] = bfloat4(fma(float4(float((kw.x >> 16u) & 15u), float((kw.x >> 20u) & 15u), float((kw.x >> 24u) & 15u), float((kw.x >> 28u) & 15u)), float4(ks), float4(kb)));
            dst_ptr[2] = bfloat4(fma(float4(float(kw.y & 15u), float((kw.y >> 4u) & 15u), float((kw.y >> 8u) & 15u), float((kw.y >> 12u) & 15u)), float4(ks), float4(kb)));
            dst_ptr[3] = bfloat4(fma(float4(float((kw.y >> 16u) & 15u), float((kw.y >> 20u) & 15u), float((kw.y >> 24u) & 15u), float((kw.y >> 28u) & 15u)), float4(ks), float4(kb)));
        """
        load_v_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 32ul + ulong(dh * 16u + lan8 * 2u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint2 vw = *(const device uint2*)(v_cache + w_off);
            const float vs = float(v_scale[s_off]), vb = float(v_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(float(vw.x & 15u), float((vw.x >> 4u) & 15u), float((vw.x >> 8u) & 15u), float((vw.x >> 12u) & 15u)), float4(vs), float4(vb)));
            dst_ptr[1] = bfloat4(fma(float4(float((vw.x >> 16u) & 15u), float((vw.x >> 20u) & 15u), float((vw.x >> 24u) & 15u), float((vw.x >> 28u) & 15u)), float4(vs), float4(vb)));
            dst_ptr[2] = bfloat4(fma(float4(float(vw.y & 15u), float((vw.y >> 4u) & 15u), float((vw.y >> 8u) & 15u), float((vw.y >> 12u) & 15u)), float4(vs), float4(vb)));
            dst_ptr[3] = bfloat4(fma(float4(float((vw.y >> 16u) & 15u), float((vw.y >> 20u) & 15u), float((vw.y >> 24u) & 15u), float((vw.y >> 28u) & 15u)), float4(vs), float4(vb)));
        """
    else:
        raise ValueError(f"Unsupported NAX sparse-gather SDPA bits={bits}")

    src = f"""
        constexpr uint BK = 64u, MQ = 8u, D = 256u, NT = 128u;
        constexpr uint GS = {group_size}u;
        constexpr float SCALE = 0.0625f;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint t = threadgroup_position_in_grid.y;
        const uint h_kv = threadgroup_position_in_grid.z;
        const uint length = meta[0];
        const uint count = meta[1];
        const uint cap = meta[2];
        const uint keep = count / GS - 1u;
        const uint seen = uint(counts[t]);
        const uint tail = (seen / GS) * GS;
        const ulong idx_base = ulong(t) * keep;
        const uint h_q0 = h_kv * MQ;

        // Stage scaled Q[8, 256] once into 4 KiB SRAM.
        threadgroup bfloat tg_q[MQ * D];
        threadgroup bfloat tg_kv[BK * 128u];   // 16 KiB (reused for FP32 scores [64x8]=2 KiB!)
        threadgroup bfloat tg_p[MQ * BK];      // 1 KiB
        threadgroup uint tg_pos[BK];
        threadgroup uint tg_ok[BK];
        threadgroup float tg_alpha[MQ];
        threadgroup float tg_inv_l[MQ];

        for (uint idx4 = tid; idx4 < (MQ * D) / 4u; idx4 += NT) {{
            const uint qr = idx4 >> 6u;
            const uint d0 = (idx4 & 63u) * 4u;
            const ulong q_off = ((ulong(h_q0 + qr) * length + t) * D) + d0;
            const bfloat4 qv = *(const device bfloat4*)(q + q_off);
            *(threadgroup bfloat4*)(tg_q + qr * D + d0) = bfloat4(float4(qv) * SCALE);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_peak[2] = {{-1.e30f, -1.e30f}};
        float row_mass[2] = {{0.0f, 0.0f}};

        constexpr auto desc_qk = matmul2d_descriptor(
            64, 8, 128, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        constexpr auto desc_pv = matmul2d_descriptor(
            8, 128, 64, false, false, false,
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

        auto oT0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        auto oT1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i)
            if (oT0.is_valid_element(i)) {{ oT0[i] = 0.0f; oT1[i] = 0.0f; }}

        const uint grp8 = tid >> 3u;  // 0..15 (16 rows/pass, 4 passes = 64 rows)
        const uint lan8 = tid & 7u;   // 0..7  (16 elems/thread = 128 elems, 128B burst per row)

        for (uint j0 = 0u; j0 < count; j0 += BK) {{
            if (tid < BK) {{
                const uint j = j0 + tid;
                if (j < count) {{
                    const bool grouped = j < keep * GS;
                    const uint base = grouped ? uint(group_ids[idx_base + j / GS]) * GS : tail;
                    const uint pos = base + (j % GS);
                    const bool ok = pos < (grouped ? tail : seen);
                    tg_pos[tid] = ok ? pos : 0u;
                    tg_ok[tid] = ok ? 1u : 0u;
                }} else {{
                    tg_pos[tid] = 0u;
                    tg_ok[tid] = 0u;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tQ0 = tQ_full.template slice<128, MQ>(0, 0);
            auto cT = op_qk.template get_destination_cooperative_tensor<decltype(tK_half), decltype(tQ0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            #pragma unroll
            for (uint dh = 0u; dh < 2u; ++dh) {{
                const uint d_base = dh * 128u;
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {{
                    const uint k_loc = p * 16u + grp8;
                    threadgroup bfloat4* dst_ptr = reinterpret_cast<threadgroup bfloat4*>(
                        tg_kv + k_loc * 128u + lan8 * 16u
                    );
                    if (tg_ok[k_loc]) {{
                        const uint pos = tg_pos[k_loc];
                        {load_k_half}
                    }} else {{
                        dst_ptr[0] = bfloat4(0); dst_ptr[1] = bfloat4(0);
                        dst_ptr[2] = bfloat4(0); dst_ptr[3] = bfloat4(0);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tQ_dh = tQ_full.template slice<128, MQ>(int(d_base), 0);
                op_qk.run(tK_half, tQ_dh, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            cT.store(tS_f32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup float* s_buf = reinterpret_cast<const threadgroup float*>(tg_kv);
            const bool v0 = (tg_ok[lane] != 0u);
            const bool v1 = (tg_ok[lane + 32u] != 0u);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {{
                const uint qr = sg * 2u + r;
                const float s0 = v0 ? s_buf[lane * MQ + qr] : -1.e30f;
                const float s1 = v1 ? s_buf[(lane + 32u) * MQ + qr] : -1.e30f;
                const float blk_max = simd_max(max(s0, s1));
                const float next_peak = max(row_peak[r], blk_max);
                const float a = (row_mass[r] > 0.0f) ? metal::exp(row_peak[r] - next_peak) : 0.0f;
                const float p0 = v0 ? metal::exp(s0 - next_peak) : 0.0f;
                const float p1 = v1 ? metal::exp(s1 - next_peak) : 0.0f;
                row_mass[r] = row_mass[r] * a + simd_sum(p0 + p1);
                row_peak[r] = next_peak;
                tg_p[qr * BK + lane] = bfloat(p0);
                tg_p[qr * BK + lane + 32u] = bfloat(p1);
                if (lane == 0u) tg_alpha[qr] = a;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (j0 > 0u) {{
                #pragma unroll
                for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {{
                    if (oT0.is_valid_element(i)) {{
                        auto idx = oT0.get_multidimensional_index(i);
                        const float a = tg_alpha[uint(idx[1])];
                        oT0[i] *= a;
                        oT1[i] *= a;
                    }}
                }}
            }}

            #pragma unroll
            for (uint dh = 0u; dh < 2u; ++dh) {{
                const uint d_base = dh * 128u;
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {{
                    const uint k_loc = p * 16u + grp8;
                    threadgroup bfloat4* dst_ptr = reinterpret_cast<threadgroup bfloat4*>(
                        tg_kv + k_loc * 128u + lan8 * 16u
                    );
                    if (tg_ok[k_loc]) {{
                        const uint pos = tg_pos[k_loc];
                        {load_v_half}
                    }} else {{
                        dst_ptr[0] = bfloat4(0); dst_ptr[1] = bfloat4(0);
                        dst_ptr[2] = bfloat4(0); dst_ptr[3] = bfloat4(0);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (dh == 0u) op_pv.run(tP, tV, oT0);
                else          op_pv.run(tP, tV, oT1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        #pragma unroll
        for (uint r = 0u; r < 2u; ++r)
            if (lane == 0u) tg_inv_l[sg * 2u + r] = (row_mass[r] > 0.0f) ? (1.0f / row_mass[r]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {{
            if (oT0.is_valid_element(i)) {{
                auto idx = oT0.get_multidimensional_index(i);
                const uint d_loc = uint(idx[0]), qr = uint(idx[1]);
                const float inv = tg_inv_l[qr];
                const ulong o_off = ((ulong(h_q0 + qr) * length + t) * D) + d_loc;
                out[o_off + 0u] = bfloat(oT0[i] * inv);
                out[o_off + 128u] = bfloat(oT1[i] * inv);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_sparse_sdpa_nax_b{bits}_h{n_heads}x{kv_heads}_g{group_size}",
        input_names=in_names,
        output_names=["out"],
        header=_MPP_HEADER_COMMON,
        source=src,
        compile_options={"math_mode": "fast"},
    )


_QSA_UNION_BQ2_SRC = """
    constexpr uint N_PAD = 1024u;
    const uint pair = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint sg = simdgroup_index_in_threadgroup;    // 0..7
    const uint lane = thread_index_in_simdgroup;       // 0..31
    const uint length = meta[0];
    const uint keep = meta[1];
    const uint gs = meta[2];
    const uint max_u = meta[3];
    const uint t0 = pair * 2u;
    const uint t1 = t0 + 1u;
    const bool has_q1 = t1 < length;
    const uint tail_g0 = uint(counts[t0]) / gs;
    const uint tail_g1 = has_q1 ? (uint(counts[t1]) / gs) : 0u;

    threadgroup uint tg_k[N_PAD];
    const ulong base0 = ulong(t0) * keep;
    const ulong base1 = ulong(t1) * keep;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint i = pass * 256u + tid;
        uint v0 = 0xFFFFFFFFu;
        if (i < keep) {
            const uint g = uint(group_ids[base0 + i]);
            if (g < tail_g0) v0 = (g << 2u) | 1u;
        }
        tg_k[i] = v0;
        uint v1 = 0xFFFFFFFFu;
        if (has_q1 && i < keep) {
            const uint g = uint(group_ids[base1 + i]);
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
    const ulong pair_off = ulong(pair) * max_u;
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
"""


@lru_cache(maxsize=1)
def get_qsa_union_bq2_kernel():
    """Bitonic-sort exact 2-query group union + 2-bit query mask (`keep <= 512`)."""
    return mx.fast.metal_kernel(
        name="lamq_qsa_union_bq2_u32",
        input_names=["group_ids", "counts", "meta"],
        output_names=["u_packed", "u_counts"],
        source=_QSA_UNION_BQ2_SRC,
    )


@lru_cache(maxsize=16)
def make_sparse_gather_sdpa_nax_bq2_kernel(
    bits: int,
    *,
    n_heads: int = 16,
    kv_heads: int = 2,
    head_dim: int = 256,
    group_size: int = 4,
):
    """Metal 4 NAX `BQ=2` (`MQ=16 = 2 queries x 8 GQA heads`, `BK=64`, `D=256`) exact block-union sparse SDPA."""
    if head_dim != 256 or n_heads != kv_heads * 8:
        raise ValueError(f"Unsupported NAX BQ=2 sparse SDPA shape: n_heads={n_heads}, kv_heads={kv_heads}, head_dim={head_dim}")
    if bits == 0:
        in_names = ["q", "k_cache", "v_cache", "u_packed", "u_counts", "counts", "meta"]
        load_k_half = """
            const ulong row_off = ((ulong)h_kv * cap + (ulong)pos) * 256ul + ulong(d_base + lan8 * 16u);
            dst_ptr[0] = *(const device bfloat4*)(k_cache + row_off);
            dst_ptr[1] = *(const device bfloat4*)(k_cache + row_off + 4u);
            dst_ptr[2] = *(const device bfloat4*)(k_cache + row_off + 8u);
            dst_ptr[3] = *(const device bfloat4*)(k_cache + row_off + 12u);
        """
        load_v_half = """
            const ulong row_off = ((ulong)h_kv * cap + (ulong)pos) * 256ul + ulong(d_base + lan8 * 16u);
            dst_ptr[0] = *(const device bfloat4*)(v_cache + row_off);
            dst_ptr[1] = *(const device bfloat4*)(v_cache + row_off + 4u);
            dst_ptr[2] = *(const device bfloat4*)(v_cache + row_off + 8u);
            dst_ptr[3] = *(const device bfloat4*)(v_cache + row_off + 12u);
        """
    elif bits == 8:
        in_names = ["q", "k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "u_packed", "u_counts", "counts", "meta"]
        load_k_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 64ul + ulong(dh * 32u + lan8 * 4u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint4 kw = *(const device uint4*)(k_cache + w_off);
            const float ks = float(k_scale[s_off]), kb = float(k_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(as_type<uchar4>(kw.x)), float4(ks), float4(kb)));
            dst_ptr[1] = bfloat4(fma(float4(as_type<uchar4>(kw.y)), float4(ks), float4(kb)));
            dst_ptr[2] = bfloat4(fma(float4(as_type<uchar4>(kw.z)), float4(ks), float4(kb)));
            dst_ptr[3] = bfloat4(fma(float4(as_type<uchar4>(kw.w)), float4(ks), float4(kb)));
        """
        load_v_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 64ul + ulong(dh * 32u + lan8 * 4u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint4 vw = *(const device uint4*)(v_cache + w_off);
            const float vs = float(v_scale[s_off]), vb = float(v_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(as_type<uchar4>(vw.x)), float4(vs), float4(vb)));
            dst_ptr[1] = bfloat4(fma(float4(as_type<uchar4>(vw.y)), float4(vs), float4(vb)));
            dst_ptr[2] = bfloat4(fma(float4(as_type<uchar4>(vw.z)), float4(vs), float4(vb)));
            dst_ptr[3] = bfloat4(fma(float4(as_type<uchar4>(vw.w)), float4(vs), float4(vb)));
        """
    elif bits == 4:
        in_names = ["q", "k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "u_packed", "u_counts", "counts", "meta"]
        load_k_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 32ul + ulong(dh * 16u + lan8 * 2u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint2 kw = *(const device uint2*)(k_cache + w_off);
            const float ks = float(k_scale[s_off]), kb = float(k_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(float(kw.x & 15u), float((kw.x >> 4u) & 15u), float((kw.x >> 8u) & 15u), float((kw.x >> 12u) & 15u)), float4(ks), float4(kb)));
            dst_ptr[1] = bfloat4(fma(float4(float((kw.x >> 16u) & 15u), float((kw.x >> 20u) & 15u), float((kw.x >> 24u) & 15u), float((kw.x >> 28u) & 15u)), float4(ks), float4(kb)));
            dst_ptr[2] = bfloat4(fma(float4(float(kw.y & 15u), float((kw.y >> 4u) & 15u), float((kw.y >> 8u) & 15u), float((kw.y >> 12u) & 15u)), float4(ks), float4(kb)));
            dst_ptr[3] = bfloat4(fma(float4(float((kw.y >> 16u) & 15u), float((kw.y >> 20u) & 15u), float((kw.y >> 24u) & 15u), float((kw.y >> 28u) & 15u)), float4(ks), float4(kb)));
        """
        load_v_half = """
            const ulong row_id = (ulong)h_kv * cap + (ulong)pos;
            const ulong w_off = row_id * 32ul + ulong(dh * 16u + lan8 * 2u);
            const ulong s_off = row_id * 8ul + ulong(dh * 4u + (lan8 >> 1u));
            const uint2 vw = *(const device uint2*)(v_cache + w_off);
            const float vs = float(v_scale[s_off]), vb = float(v_bias[s_off]);
            dst_ptr[0] = bfloat4(fma(float4(float(vw.x & 15u), float((vw.x >> 4u) & 15u), float((vw.x >> 8u) & 15u), float((vw.x >> 12u) & 15u)), float4(vs), float4(vb)));
            dst_ptr[1] = bfloat4(fma(float4(float((vw.x >> 16u) & 15u), float((vw.x >> 20u) & 15u), float((vw.x >> 24u) & 15u), float((vw.x >> 28u) & 15u)), float4(vs), float4(vb)));
            dst_ptr[2] = bfloat4(fma(float4(float(vw.y & 15u), float((vw.y >> 4u) & 15u), float((vw.y >> 8u) & 15u), float((vw.y >> 12u) & 15u)), float4(vs), float4(vb)));
            dst_ptr[3] = bfloat4(fma(float4(float((vw.y >> 16u) & 15u), float((vw.y >> 20u) & 15u), float((vw.y >> 24u) & 15u), float((vw.y >> 28u) & 15u)), float4(vs), float4(vb)));
        """
    else:
        raise ValueError(f"Unsupported NAX BQ=2 sparse-gather SDPA bits={bits}")

    src = f"""
        constexpr uint BK = 64u, MQ = 16u, D = 256u, NT = 128u;
        constexpr uint GS = {group_size}u;
        constexpr float SCALE = 0.0625f;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint pair = threadgroup_position_in_grid.y;
        const uint h_kv = threadgroup_position_in_grid.z;
        const uint length = meta[0];
        const uint max_u = meta[1];
        const uint cap = meta[2];
        const uint t0 = pair * 2u;
        const uint t1 = t0 + 1u;
        const bool has_q1 = t1 < length;
        const uint seen0 = uint(counts[t0]);
        const uint seen1 = has_q1 ? uint(counts[t1]) : 0u;
        const uint tail0 = (seen0 / GS) * GS;
        const uint tail1 = (seen1 / GS) * GS;
        const bool same_tail = has_q1 && (tail0 == tail1);
        const uint u_cnt = u_counts[pair];
        const uint u_toks = u_cnt * GS;
        const uint total_toks = u_toks + ((has_q1 && !same_tail) ? (2u * GS) : GS);
        const ulong u_base = ulong(pair) * max_u;
        const uint h_q0 = h_kv * 8u;

        // 8 KiB Q + 16 KiB KV (reused for 4 KiB FP32 S) + 2 KiB P + 0.6 KiB meta = 26.6 KiB SRAM.
        threadgroup bfloat tg_q[MQ * D];
        threadgroup bfloat tg_kv[BK * 128u];
        threadgroup bfloat tg_p[MQ * BK];
        threadgroup uint tg_pos[BK];
        threadgroup uint tg_ok[BK];
        threadgroup float tg_alpha[MQ];
        threadgroup float tg_inv_l[MQ];

        for (uint idx4 = tid; idx4 < (MQ * D) / 4u; idx4 += NT) {{
            const uint qr = idx4 >> 6u;
            const uint d0 = (idx4 & 63u) * 4u;
            bfloat4 qv = bfloat4(0);
            if (qr < 8u) {{
                const ulong q_off = ((ulong(h_q0 + qr) * length + t0) * D) + d0;
                qv = bfloat4(float4(*(const device bfloat4*)(q + q_off)) * SCALE);
            }} else if (has_q1) {{
                const ulong q_off = ((ulong(h_q0 + (qr - 8u)) * length + t1) * D) + d0;
                qv = bfloat4(float4(*(const device bfloat4*)(q + q_off)) * SCALE);
            }}
            *(threadgroup bfloat4*)(tg_q + qr * D + d0) = qv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_peak[4] = {{-1.e30f, -1.e30f, -1.e30f, -1.e30f}};
        float row_mass[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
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

        auto oT0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        auto oT1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i)
            if (oT0.is_valid_element(i)) {{ oT0[i] = 0.0f; oT1[i] = 0.0f; }}

        const uint grp8 = tid >> 3u;
        const uint lan8 = tid & 7u;

        for (uint j0 = 0u; j0 < total_toks; j0 += BK) {{
            if (tid < BK) {{
                const uint j = j0 + tid;
                if (j < u_toks) {{
                    const uint pk = u_packed[u_base + (j / GS)];
                    tg_pos[tid] = (pk >> 2u) * GS + (j % GS);
                    tg_ok[tid] = pk & 3u;
                }} else if (j < u_toks + GS) {{
                    const uint pos = tail0 + (j - u_toks);
                    uint mask = (pos < seen0) ? 1u : 0u;
                    if (same_tail && pos < seen1) mask |= 2u;
                    tg_pos[tid] = (mask != 0u) ? pos : 0u;
                    tg_ok[tid] = mask;
                }} else if (j < total_toks) {{
                    const uint pos = tail1 + (j - u_toks - GS);
                    const bool ok1 = has_q1 && (pos < seen1);
                    tg_pos[tid] = ok1 ? pos : 0u;
                    tg_ok[tid] = ok1 ? 2u : 0u;
                }} else {{
                    tg_pos[tid] = 0u;
                    tg_ok[tid] = 0u;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tQ0 = tQ_full.template slice<128, MQ>(0, 0);
            auto cT = op_qk.template get_destination_cooperative_tensor<decltype(tK_half), decltype(tQ0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            #pragma unroll
            for (uint dh = 0u; dh < 2u; ++dh) {{
                const uint d_base = dh * 128u;
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {{
                    const uint k_loc = p * 16u + grp8;
                    threadgroup bfloat4* dst_ptr = reinterpret_cast<threadgroup bfloat4*>(
                        tg_kv + k_loc * 128u + lan8 * 16u
                    );
                    if (tg_ok[k_loc] != 0u) {{
                        const uint pos = tg_pos[k_loc];
                        {load_k_half}
                    }} else {{
                        dst_ptr[0] = bfloat4(0); dst_ptr[1] = bfloat4(0);
                        dst_ptr[2] = bfloat4(0); dst_ptr[3] = bfloat4(0);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tQ_dh = tQ_full.template slice<128, MQ>(int(d_base), 0);
                op_qk.run(tK_half, tQ_dh, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            cT.store(tS_f32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup float* s_buf = reinterpret_cast<const threadgroup float*>(tg_kv);
            const bool v0 = (tg_ok[lane] & q_bit) != 0u;
            const bool v1 = (tg_ok[lane + 32u] & q_bit) != 0u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {{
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
                tg_p[qr * BK + lane] = bfloat(p0);
                tg_p[qr * BK + lane + 32u] = bfloat(p1);
                if (lane == 0u) tg_alpha[qr] = a;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (j0 > 0u) {{
                #pragma unroll
                for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {{
                    if (oT0.is_valid_element(i)) {{
                        auto idx = oT0.get_multidimensional_index(i);
                        const float a = tg_alpha[uint(idx[1])];
                        oT0[i] *= a;
                        oT1[i] *= a;
                    }}
                }}
            }}

            #pragma unroll
            for (uint dh = 0u; dh < 2u; ++dh) {{
                const uint d_base = dh * 128u;
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {{
                    const uint k_loc = p * 16u + grp8;
                    threadgroup bfloat4* dst_ptr = reinterpret_cast<threadgroup bfloat4*>(
                        tg_kv + k_loc * 128u + lan8 * 16u
                    );
                    if (tg_ok[k_loc] != 0u) {{
                        const uint pos = tg_pos[k_loc];
                        {load_v_half}
                    }} else {{
                        dst_ptr[0] = bfloat4(0); dst_ptr[1] = bfloat4(0);
                        dst_ptr[2] = bfloat4(0); dst_ptr[3] = bfloat4(0);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (dh == 0u) op_pv.run(tP, tV, oT0);
                else          op_pv.run(tP, tV, oT1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r)
            if (lane == 0u) tg_inv_l[sg * 4u + r] = (row_mass[r] > 0.0f) ? (1.0f / row_mass[r]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {{
            if (oT0.is_valid_element(i)) {{
                auto idx = oT0.get_multidimensional_index(i);
                const uint d_loc = uint(idx[0]), qr = uint(idx[1]);
                const float inv = tg_inv_l[qr];
                if (qr < 8u) {{
                    const ulong o_off = ((ulong(h_q0 + qr) * length + t0) * D) + d_loc;
                    out[o_off + 0u] = bfloat(oT0[i] * inv);
                    out[o_off + 128u] = bfloat(oT1[i] * inv);
                }} else if (has_q1) {{
                    const ulong o_off = ((ulong(h_q0 + (qr - 8u)) * length + t1) * D) + d_loc;
                    out[o_off + 0u] = bfloat(oT0[i] * inv);
                    out[o_off + 128u] = bfloat(oT1[i] * inv);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_sparse_sdpa_nax_bq2_b{bits}_h{n_heads}x{kv_heads}_g{group_size}",
        input_names=in_names,
        output_names=["out"],
        header=_MPP_HEADER_COMMON,
        source=src,
        compile_options={"math_mode": "fast"},
    )


def run_gdn_chunk_nax(
    x_gdn: mx.array,
    ab_p: mx.array,
    A_exp_neg: mx.array,
    dt_bias: mx.array,
    state_in: mx.array,
    t_meta: mx.array,
    *,
    T: int,
    HK: int,
    HV: int,
) -> tuple[mx.array, mx.array]:
    """Execute exact chunkwise WY-representation Metal 4 NAX GDN recurrence (`C=32, DK=DV=128`)."""
    nc = (T + 31) // 32
    T_h, AQK_h, fac, K_h, Q_h = get_gdn_chunk_stage1_c32_kernel()(
        inputs=[x_gdn, ab_p, A_exp_neg, dt_bias, t_meta],
        template=[("HK", HK), ("HV", HV)],
        grid=(nc * 128, HV, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(HV, nc, 32, 32), (HV, nc, 32, 32), (HV, nc, 32, 4), (HK, nc * 32, 128), (HK, nc * 32, 128)],
        output_dtypes=[mx.float16, mx.float16, mx.float32, mx.float16, mx.float16],
    )
    return get_gdn_chunk_stage2_c32_kernel()(
        inputs=[x_gdn, T_h, AQK_h, fac, K_h, Q_h, state_in, t_meta],
        template=[("HK", HK), ("HV", HV)],
        grid=(HV * 4 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, HV * 128), (HV, 128, 128)],
        output_dtypes=[mx.float32, mx.float32],
    )
