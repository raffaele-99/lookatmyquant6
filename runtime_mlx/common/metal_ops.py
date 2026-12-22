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
