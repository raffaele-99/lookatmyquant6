"""High-bandwidth Apple Silicon Metal kernels for packed Inkling-2-Mini (decode, DSpark block verify, and prefill).

Zero extra weight formats and zero accuracy compromise:
  - L1-cached bit-exact multi-weight tables for `rtr1` (g=2 32 KB / g=3 128 KB), `rtr2` (g=2, 64 KB), `rtr3` (g=2, 128 KB), `rtr4` (8 KB)
  - 4 KB threadgroup-SRAM hashed vector tables for `ht1`/`ht2` (g=4, half4) and `ht3` (g=2, half2)
  - Single-launch threadgroup Metal RHTs (`2304` incl. transposed `sg8` layout, `1152` + fused `softcapped_swiglu`, `3072` + fused `o_gate`)
  - Fused multi-matrix `DenseStage` (all 5 attention projections & 200K LM head in 1 launch: half-warp decode, `simdgroup_half8x8` `T=2..8`, FP16 GEMM prefill)
  - Unified 1-launch multi-format `UnifiedMoESide` (T=1 direct, T=2..8 pre-planned lean half-warp grouped, T>8 balanced 16-token `simdgroup_half8x8` prefill)
  - Fused glue kernels: `block_attn_res_fused`, `block_attn_res_norm_rht_fast`, `msg_blend_norm_fused`, `msg_blend_norm_rht_fast`,
    `sigmoid_top8_norm_and_plan_fast`, `qkv_rel_prep_sliding_fused`, `kv_dyn_sconv4_norm_fused`,
    `gqa_relpos_sinks_sdpa_fast`, `short_conv4_res_fused`, `moe_wsum_sconv4_res_fused`, `embed_lookup_gpu`
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Iterable, Sequence

import mlx.core as mx
import numpy as np

from ...common.format_metadata import (
    CUSTOM_RTR_FORMATS,
    PERIODIC_RTR_KSEQ,
    _CANONICAL_PERIODIC_SLABS,
    rtr_wpr,
)

from .kernels import HASH_MULT_HEX, _TrellisWindow, hadamard_factors_mx, nvfp4_luts_mx
from .specevolve_kernels import (
    dense_stage_matmul_evolved,
    plan_unified_moe_evolved,
    rht_out_2304_1d_fast,
    rht_out_3072_fast,
    rht_out_384_fast,
    swiglu_rht_1152_evolved,
    unified_moe_can_use_evolved,
    unified_moe_forward_evolved,
)

from ...common.dense_stage import (
    FMT_ID,
    _CANONICAL_PERIODIC_FIDS,
    _NEW_RTR,
    _RTR_ARGS,
    _RTR_FORMAT,
    DenseStage,
    _can_stage_rtr,
    _emit_decode_ch16,
    _emit_rtr_bindings,
    _emit_rtr_tables,
    _emit_scalar_mma,
    _has_mpp,
    _is_m4,
    _lut_inputs,
    _make_dense_dequant_kernel,
    _make_dense_stage_kernel,
    _make_sg8_dense_stage_kernel,
    _rtr_params,
    _rtr_value,
    _trellis_wpr,
    _u32,
    build_fast_luts,
    build_rtr_multitable,
)
from ...common.moe_stage import (
    UnifiedMoESide as _UnifiedMoESide,
    _emit_decode_ch16_tg,
    _make_moe_offsets_kernel,
    _make_moe_plan_only_kernel,
    _make_moe_prefill_unit_planner,
    _make_unified_moe_kernel,
    _make_unified_moe_prefill_mpp_kernel,
    _make_unified_moe_prefill_v2_kernel,
    _moe_kernel_fids,
    _moe_scalar_fids,
    _moe_scalar_lut,
    compute_moe_sorted_offsets,
    plan_moe_prefill_units,
)


class UnifiedMoESide(_UnifiedMoESide):
    """Dispatch the specialised Inkling kernels before the shared Metal implementation."""

    def __call__(
        self,
        x_rot_f16: mx.array,
        eids_flat: mx.array,
        x_div: int,
        sorted_cache: tuple[mx.array, mx.array] | None = None,
        plan: mx.array | None = None,
        dynamic_routing: bool = False,
        sorted_in: bool = False,
        sorted_out: bool = False,
        x_raw_f16: mx.array | None = None,
        evolved_plan: tuple[mx.array, mx.array, int, int] | None = None,
    ) -> mx.array:
        n_slots = int(eids_flat.shape[0])
        if (
            not self._periodic
            and self.n_experts == 128
            and not sorted_in
            and not sorted_out
            and (n_slots <= 8 or n_slots > 256)
            and _has_mpp()
            and unified_moe_can_use_evolved(self.m_rows, self.n_cols, self.n_rg, x_div, n_slots)
        ):
            return unified_moe_forward_evolved(
                x_rot_f16, x_raw_f16, eids_flat, self.codes, self.scales, self._kern_fid,
                self.exp_code_off, self.exp_scale_off, self._nv_tuple, self.m_rows, self.n_cols,
                x_div, self.n_rg, self.fids, self.fast_luts, evolved_plan=evolved_plan,
            )
        return super().__call__(
            x_rot_f16, eids_flat, x_div, sorted_cache, plan, dynamic_routing, sorted_in, sorted_out, x_raw_f16,
        )


@lru_cache(maxsize=64)
def _f32_arr(*vals: float) -> mx.array:
    return mx.array(list(vals), dtype=mx.float32)


# ----------------------------------------------------------------------------- Single-Launch Threadgroup Metal RHTs

@lru_cache(maxsize=8)
def _paley_b_flat(n: int) -> mx.array:
    _, _, B, _, _ = hadamard_factors_mx(n)
    out = B.reshape(-1).astype(mx.float32)
    mx.eval(out)
    return out


@lru_cache(maxsize=8)
def _paley_bt_flat(n: int) -> mx.array:
    _, _, _, Bt, _ = hadamard_factors_mx(n)
    out = Bt.reshape(-1).astype(mx.float32)
    mx.eval(out)
    return out


@lru_cache(maxsize=16)
def _make_rht2304_in_kernel(out_half: bool, transpose_t: int = 0, pad_zero: bool = False):
    ot = "half" if out_half else "float"
    if transpose_t > 0:
        # Output layout: [n_signs, 2304, 8] (stride 8 even when 2 <= T < 8, zeroing unused columns t >= T)
        zero_tail = (
            f"if (t_out == 0u) {{ for (uint zt = {transpose_t}u; zt < 8u; zt++) y[base_col + zt] = ({ot})0.0f; }}"
            if transpose_t < 8
            else ""
        )
        store = f"""
        const uint s_out = out_idx / {transpose_t}u;
        const uint t_out = out_idx - s_out * {transpose_t}u;
        const ulong base_col = ((ulong)s_out * 2304u + (lane * 72u + c)) * 8u;
        y[base_col + t_out] = ({ot})(acc * INV_S);
        {zero_tail}
        """
    else:
        store = f"op[lane * 72u + c] = ({ot})(acc * INV_S);"
    pad_code = (
        f"""
    if (out_idx == 0u) {{
        device {ot}* zp = y + (ulong)threadgroups_per_grid.y * 2304u;
        #pragma unroll
        for (uint j = 0; j < 9u; j++) zp[lane * 72u + c0 + j] = ({ot})0.0f;
    }}
    """
        if pad_zero and transpose_t == 0
        else ""
    )
    src = f"""
    const uint out_idx = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup; // a in [0..31]
    const uint x_row = x_map[out_idx];
    const uint s_row = s_map[out_idx];
    const device float* xp = x + (ulong)x_row * 2304u;
    const device float* sp = signs + (ulong)s_row * 2304u;
    device {ot}* op = y + (ulong)out_idx * 2304u;

    threadgroup float tg_z[32 * 72];
    const uint c0 = simd * 9u;
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {{
        const uint c = c0 + j;
        const uint idx = lane * 72u + c;
        float v = xp[idx] * sp[idx];
        float o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_z[idx] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* zr = tg_z + lane * 72u;
    constexpr float INV_S = 1.0f / 48.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {{
        const uint c = c0 + j;
        const device float4* br = (const device float4*)(B + c * 72u);
        float acc = 0.0f;
        #pragma unroll
        for (uint k4 = 0; k4 < 18u; k4++) {{
            const float4 b4 = br[k4];
            const uint k = k4 * 4u;
            acc += zr[k] * b4.x + zr[k + 1u] * b4.y + zr[k + 2u] * b4.z + zr[k + 3u] * b4.w;
        }}
        {store}
    }}
    {pad_code}
    """
    return mx.fast.metal_kernel(
        name=f"ink_rht2304_in_{'h' if out_half else 'f'}_tr{transpose_t}_pz{int(pad_zero)}",
        input_names=["x", "signs", "B", "x_map", "s_map"],
        output_names=["y"],
        source=src,
    )


@lru_cache(maxsize=64)
def _rht_maps_shared(n_signs: int, T: int) -> tuple[mx.array, mx.array]:
    # Output layout: [n_signs, T, 2304] -> out_idx = s * T + t
    xm = mx.array(np.tile(np.arange(T, dtype=np.uint32), n_signs))
    sm = mx.array(np.repeat(np.arange(n_signs, dtype=np.uint32), T))
    mx.eval(xm, sm)
    return xm, sm


@lru_cache(maxsize=64)
def _rht_maps_qkv_split(T: int) -> tuple[mx.array, mx.array]:
    # x is stacked [q_in(T), k_in(T), v_in(T)] -> mats (0:q, 1:k, 2:v, 3:rel, 4:o_gate) read inputs (0, 1, 2, 0, 0)!
    t_arr = np.arange(T, dtype=np.uint32)
    xm = mx.array(np.concatenate([t_arr, t_arr + T, t_arr + 2 * T, t_arr, t_arr]))
    sm = mx.array(np.repeat(np.arange(5, dtype=np.uint32), T))
    mx.eval(xm, sm)
    return xm, sm


@lru_cache(maxsize=8)
def _make_rht2304_in_sg8_kernel(out_half: bool, pad_zero: bool = False):
    """Coalesced float4 + 0-bank-conflict stride-73 + simdgroup_float8x8 Paley-72 RHT-2304 for prefill (n_out >= 64)."""
    ot4 = "half4" if out_half else "float4"
    conv = "half4(tz4[i4] * INV_S)" if out_half else "(tz4[i4] * INV_S)"
    pad_code = (
        f"""
    if (out_idx == 0u) {{
        device {ot4}* zp4 = (device {ot4}*)(y + (ulong)threadgroups_per_grid.y * 2304u);
        #pragma unroll
        for (uint e = 0; e < 2u; e++) zp4[tid + e * 288u] = {ot4}(0.0f);
    }}
    """
        if pad_zero
        else ""
    )
    src = f"""
    const uint out_idx = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup; // 0..8 (9 simdgroups = 288 threads)
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = simd * 32u + lane;               // 0..287
    const uint x_row = x_map[out_idx];
    const uint s_row = s_map[out_idx];
    const device float4* xp4 = (const device float4*)(x + (ulong)x_row * 2304u);
    const device float4* sp4 = (const device float4*)(signs + (ulong)s_row * 2304u);
    device {ot4}* op4 = (device {ot4}*)(y + (ulong)out_idx * 2304u);

    threadgroup float tg_z[32 * 73];
    // 1. Coalesced float4 load into 0-bank-conflict stride-73 TG SRAM (288 threads x 2 float4 = 2304)
    #pragma unroll
    for (uint e = 0; e < 2u; e++) {{
        const uint i4 = tid + e * 288u;
        const float4 v4 = xp4[i4] * sp4[i4];
        const uint a = i4 / 18u;
        const uint c = (i4 - a * 18u) * 4u;
        threadgroup float* dst = tg_z + a * 73u + c;
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Sylvester-32 warp shuffle (9 simdgroups x 8 cols = 72 cols)
    const uint c0 = simd * 8u;
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0; j < 8u; j++) {{
        const uint c = c0 + j;
        float v = tg_z[lane * 73u + c];
        float o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_z[lane * 73u + c] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Paley-72 matmul Z[32, 72] @ B^T[72, 72] via simdgroup_float8x8
    simdgroup_float8x8 Acc[4];
    #pragma unroll
    for (uint rb = 0; rb < 4u; rb++) Acc[rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint kb = 0; kb < 9u; kb++) {{
        simdgroup_float8x8 Bm;
        simdgroup_load(Bm, B + (simd * 8u) * 72u + kb * 8u, 72u, ulong2(0, 0), true);
        #pragma unroll
        for (uint rb = 0; rb < 4u; rb++) {{
            simdgroup_float8x8 Zm;
            simdgroup_load(Zm, tg_z + (rb * 8u) * 73u + kb * 8u, 73u, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Acc[rb], Zm, Bm, Acc[rb]);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint rb = 0; rb < 4u; rb++) simdgroup_store(Acc[rb], tg_z + (rb * 8u) * 72u + simd * 8u, 72u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float INV_S = 1.0f / 48.0f;
    const threadgroup float4* tz4 = (const threadgroup float4*)tg_z;
    #pragma unroll
    for (uint e = 0; e < 2u; e++) {{
        const uint i4 = tid + e * 288u;
        op4[i4] = {conv};
    }}
    {pad_code}
    """
    return mx.fast.metal_kernel(
        name=f"ink_rht2304_in_sg8_{'h' if out_half else 'f'}_pz{int(pad_zero)}",
        input_names=["x", "signs", "B", "x_map", "s_map"],
        output_names=["y"],
        header="#include <metal_simdgroup_matrix>\n",
        source=src,
    )


def rht_in_2304_fast(
    x: mx.array,
    signs: mx.array,
    n_signs: int = 1,
    T: int | None = None,
    split_qkv: bool = False,
    out_dtype=mx.float16,
    transpose_for_sg8: bool = False,
    pad_zero_row: bool = False,
) -> mx.array:
    """Single-launch threadgroup Metal RHT-2304 (1 sign or N stacked signs, shared or split Q/K/V)."""
    if T is None:
        T = int(x.size) // (2304 * (3 if split_qkv else 1))
    if split_qkv:
        xm, sm = _rht_maps_qkv_split(T)
        n_out = 5 * T
    else:
        xm, sm = _rht_maps_shared(n_signs, T)
        n_out = n_signs * T
    tr_t = T if transpose_for_sg8 else 0
    pz = pad_zero_row and tr_t == 0
    out_shape = (n_out // T, 2304, 8) if transpose_for_sg8 else (n_out + (1 if pz else 0), 2304)
    if tr_t == 0 and n_out >= 64:
        kern = _make_rht2304_in_sg8_kernel(out_dtype == mx.float16, pz)
        return kern(
            inputs=[x.reshape(-1), signs.reshape(-1), _paley_b_flat(2304), xm, sm],
            grid=(288, n_out, 1),
            threadgroup=(288, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[out_dtype],
        )[0]
    kern = _make_rht2304_in_kernel(out_dtype == mx.float16, tr_t, pz)
    out = kern(
        inputs=[x.reshape(-1), signs.reshape(-1), _paley_b_flat(2304), xm, sm],
        grid=(256, n_out, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
    )[0]
    return out


@lru_cache(maxsize=2)
def _make_rht2304_out_kernel():
    # Inverse RHT for PackedEmbed: out = ((At @ y @ B) * signs_out / 48). Note A = At (Sylvester 32x32 symmetric!).
    # Row c of Bt (72x72) = B[:, c]!
    src = """
    const uint t = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s_row = s_map[t];
    const device float* yp = y + (ulong)t * 2304u;
    const device float* sp = signs + (ulong)s_row * 2304u;
    device float* op = out + (ulong)t * 2304u;

    threadgroup float tg_z[32 * 72];
    const uint c0 = simd * 9u;
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint c = c0 + j;
        const uint idx = lane * 72u + c;
        float v = yp[idx];
        float o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_z[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* zr = tg_z + lane * 72u;
    constexpr float INV_S = 1.0f / 48.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint c = c0 + j;
        const device float4* br = (const device float4*)(Bt + c * 72u);
        float acc = 0.0f;
        #pragma unroll
        for (uint k4 = 0; k4 < 18u; k4++) {
            const float4 b4 = br[k4];
            const uint k = k4 * 4u;
            acc += zr[k] * b4.x + zr[k + 1u] * b4.y + zr[k + 2u] * b4.z + zr[k + 3u] * b4.w;
        }
        const uint idx = lane * 72u + c;
        op[idx] = acc * (sp[idx] * INV_S);
    }
    """
    return mx.fast.metal_kernel(
        name="ink_rht2304_out_f",
        input_names=["y", "signs", "Bt", "s_map"],
        output_names=["out"],
        source=src,
    )


def rht_out_2304_fast(y: mx.array, signs_all: mx.array, s_map: mx.array) -> mx.array:
    T = int(s_map.shape[0])
    return _make_rht2304_out_kernel()(
        inputs=[y.reshape(-1), signs_all.reshape(-1), _paley_bt_flat(2304), s_map.astype(mx.uint32)],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 2304)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=2)
def _make_rht1024_out_kernel():
    """Single-launch 32x32 Sylvester inverse RHT-1024 for `v_proj.out_rot=True` (100% coalesced, 0 bank conflicts)."""
    src = """
    const uint t = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup; // 0..7
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = simd * 32u + lane;               // 0..255
    const device float4* yp4 = (const device float4*)(y + (ulong)t * 1024u);
    device float* op = out + (ulong)t * 1024u;

    threadgroup float tg[32 * 33];
    const float4 v4 = yp4[tid];
    const uint ch0 = tid * 4u;
    const uint a0 = ch0 >> 5, c0 = ch0 & 31u;
    tg[a0 * 33u + c0]      = v4.x;
    tg[a0 * 33u + c0 + 1u] = v4.y;
    tg[a0 * 33u + c0 + 2u] = v4.z;
    tg[a0 * 33u + c0 + 3u] = v4.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        const uint c = simd * 4u + j;
        float v = tg[lane * 33u + c];
        float o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg[lane * 33u + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float INV_S = 1.0f / 32.0f;
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        const uint a = simd * 4u + j;
        float v = tg[a * 33u + lane];
        float o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        const uint ch = a * 32u + lane;
        op[ch] = v * (signs[ch] * INV_S);
    }
    """
    return mx.fast.metal_kernel(
        name="ink_rht1024_out_f",
        input_names=["y", "signs"],
        output_names=["out"],
        source=src,
    )


def rht_out_1024_fast(y: mx.array, signs_out: mx.array) -> mx.array:
    """Fast 1-launch inverse RHT-1024 (`y @ R_out`, matching `rht_apply_out(y, signs_out)` for `m=1024`)."""
    orig = y.shape
    T = int(y.size) // 1024
    yf = y if y.dtype == mx.float32 else y.astype(mx.float32)
    sf = signs_out if signs_out.dtype == mx.float32 else signs_out.astype(mx.float32)
    out = _make_rht1024_out_kernel()(
        inputs=[yf.reshape(-1), sf.reshape(-1)],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 1024)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(orig)


@lru_cache(maxsize=32)
def _make_swiglu_rht1152_kernel(out_half: bool, pad_zero: bool = False, skip_mode: int = 0, also_raw: bool = False):
    # skip_mode: 0=none, 1=eids[slot]==0xFFFFFFFFu, 2=slot>=offsets[128]
    ot = "half" if out_half else "float"
    raw_pad = (
        f"\n        device {ot}* rzp = raw_out + (ulong)threadgroups_per_grid.y * 1152u;\n"
        f"        #pragma unroll\n"
        f"        for (uint j = 0; j < 9u; j++) rzp[hl * 72u + c0 + j] = ({ot})0.0f;"
        if also_raw
        else ""
    )
    pad_code = (
        f"""
    if (slot == 0u) {{
        device {ot}* zp = out + (ulong)threadgroups_per_grid.y * 1152u;
        #pragma unroll
        for (uint j = 0; j < 9u; j++) zp[hl * 72u + c0 + j] = ({ot})0.0f;{raw_pad}
    }}
    """
        if pad_zero
        else ""
    )
    if skip_mode == 1:
        skip_cond = "eids[slot] == 0xFFFFFFFFu"
        extra_in = ["eids"]
    elif skip_mode == 2:
        skip_cond = "slot >= offsets[128]"
        extra_in = ["offsets"]
    else:
        skip_cond = ""
        extra_in = []
    skip_zero_raw = (
        f" device {ot}* rop_s = raw_out + (ulong)slot * 1152u; for (uint j = 0; j < 9u; j++) rop_s[hl * 72u + c0 + j] = ({ot})0.0f;"
        if also_raw
        else ""
    )
    skip_code = f"    if ({skip_cond}) {{{skip_zero_raw}{pad_code} return; }}\n" if skip_mode != 0 else ""
    raw_decl = f"    device {ot}* rop = raw_out + (ulong)slot * 1152u;\n" if also_raw else ""
    raw_store = f"\n        rop[idx] = ({ot})act;" if also_raw else ""
    src = f"""
    const uint slot = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint hw = (simd << 1) | (lane >> 4); // 0..7
    const uint hl = lane & 15u;                 // a in 0..15
    const uint c0 = hw * 9u;
{skip_code}    const device float* gp = y_gu + (ulong)slot * 2304u;
    const device float* up = gp + 1152u;
    device {ot}* op = out + (ulong)slot * 1152u;
{raw_decl}    const float g_cap = caps[0], g_inv = caps[1], u_cap = caps[2], u_inv = caps[3];

    threadgroup float tg_z[16 * 72];
    const bool h1 = hl & 1u, h2 = hl & 2u, h4 = hl & 4u, h8 = hl & 8u;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {{
        const uint c = c0 + j;
        const uint idx = hl * 72u + c;
        const float g = gp[idx], u = up[idx];
        const float act = (metal::precise::tanh(g * g_inv) * g_cap)
                        * (1.0f / (1.0f + metal::precise::exp(-g)))
                        * (metal::precise::tanh(u * u_inv) * u_cap);{raw_store}
        float v = act * signs[idx];
        float o;
        o = simd_shuffle_xor(v, 1u); v = h1 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u); v = h2 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u); v = h4 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u); v = h8 ? (o - v) : (v + o);
        tg_z[idx] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* zr = tg_z + hl * 72u;
    constexpr float INV_S = 0.02946278254943948f; // 1/sqrt(1152)
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {{
        const uint c = c0 + j;
        const device float4* br = (const device float4*)(B + c * 72u);
        float acc = 0.0f;
        #pragma unroll
        for (uint k4 = 0; k4 < 18u; k4++) {{
            const float4 b4 = br[k4];
            const uint k = k4 * 4u;
            acc += zr[k] * b4.x + zr[k + 1u] * b4.y + zr[k + 2u] * b4.z + zr[k + 3u] * b4.w;
        }}
        op[hl * 72u + c] = ({ot})(acc * INV_S);
    }}
    {pad_code}
    """
    out_names = ["out", "raw_out"] if also_raw else ["out"]
    sfx = "_ar1" if also_raw else ""
    return mx.fast.metal_kernel(
        name=f"ink_swiglu_rht1152_{'h' if out_half else 'f'}_pz{int(pad_zero)}_sk{skip_mode}{sfx}",
        input_names=["y_gu", "signs", "B", "caps"] + extra_in,
        output_names=out_names,
        source=src,
    )


@lru_cache(maxsize=32)
def _make_swiglu_rht1152_sg8_kernel(out_half: bool, pad_zero: bool = False, skip_mode: int = 0, also_raw: bool = False):
    """Coalesced float4 + stride-73 + simdgroup_float8x8 Paley-72 SwiGLU+RHT-1152 for prefill (n_slots >= 64)."""
    ot4 = "half4" if out_half else "float4"
    conv = "half4(tz4[tid] * INV_S)" if out_half else "(tz4[tid] * INV_S)"
    raw_pad = f"\n        device {ot4}* rzp4 = (device {ot4}*)(raw_out + (ulong)threadgroups_per_grid.y * 1152u);\n        rzp4[tid] = {ot4}(0.0f);" if also_raw else ""
    pad_code = (
        f"""
    if (slot == 0u) {{
        device {ot4}* zp4 = (device {ot4}*)(out + (ulong)threadgroups_per_grid.y * 1152u);
        zp4[tid] = {ot4}(0.0f);{raw_pad}
    }}
    """
        if pad_zero
        else ""
    )
    if skip_mode == 1:
        skip_cond = "eids[slot] == 0xFFFFFFFFu"
        extra_in = ["eids"]
    elif skip_mode == 2:
        skip_cond = "slot >= offsets[128]"
        extra_in = ["offsets"]
    else:
        skip_cond = ""
        extra_in = []
    skip_zero_raw = f" ((device {ot4}*)(raw_out + (ulong)slot * 1152u))[tid] = {ot4}(0.0f);" if also_raw else ""
    skip_code = f"    if ({skip_cond}) {{{skip_zero_raw}{pad_code} return; }}\n" if skip_mode != 0 else ""
    raw_decl = f"    device {ot4}* rop4 = (device {ot4}*)(raw_out + (ulong)slot * 1152u);\n" if also_raw else ""
    raw_conv = "half4(raw_act)" if out_half else "raw_act"
    raw_store = f"\n    rop4[tid] = {raw_conv};" if also_raw else ""
    src = f"""
    const uint slot = threadgroup_position_in_grid.y;
    const uint simd = simdgroup_index_in_threadgroup; // 0..8 (9 simdgroups = 288 threads)
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = simd * 32u + lane;               // 0..287
{skip_code}    const uint hw = lane >> 4, hl = lane & 15u;
    const device float4* gp4 = (const device float4*)(y_gu + (ulong)slot * 2304u);
    const device float4* up4 = gp4 + 288u;
    const device float4* sp4 = (const device float4*)signs;
    device {ot4}* op4 = (device {ot4}*)(out + (ulong)slot * 1152u);
{raw_decl}    const float g_cap = caps[0], g_inv = caps[1], u_cap = caps[2], u_inv = caps[3];

    threadgroup float tg_z[16 * 73];
    const float4 g = gp4[tid], u = up4[tid], s4 = sp4[tid];
    const float4 raw_act = (metal::precise::tanh(g * g_inv) * g_cap)
                         * (1.0f / (1.0f + metal::precise::exp(-g)))
                         * (metal::precise::tanh(u * u_inv) * u_cap);{raw_store}
    const float4 act = raw_act * s4;
    const uint a = tid / 18u, c = (tid - a * 18u) * 4u;
    threadgroup float* dst = tg_z + a * 73u + c;
    dst[0] = act.x; dst[1] = act.y; dst[2] = act.z; dst[3] = act.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c0 = simd * 8u + hw * 4u;
    const bool h1 = hl & 1u, h2 = hl & 2u, h4 = hl & 4u, h8 = hl & 8u;
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {{
        const uint cc = c0 + j;
        float v = tg_z[hl * 73u + cc];
        float o;
        o = simd_shuffle_xor(v, 1u); v = h1 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u); v = h2 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u); v = h4 ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u); v = h8 ? (o - v) : (v + o);
        tg_z[hl * 73u + cc] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 Acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint kb = 0; kb < 9u; kb++) {{
        simdgroup_float8x8 Bm, Zm0, Zm1;
        simdgroup_load(Bm, B + (simd * 8u) * 72u + kb * 8u, 72u, ulong2(0, 0), true);
        simdgroup_load(Zm0, tg_z + kb * 8u, 73u, ulong2(0, 0), false);
        simdgroup_load(Zm1, tg_z + 8u * 73u + kb * 8u, 73u, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(Acc0, Zm0, Bm, Acc0);
        simdgroup_multiply_accumulate(Acc1, Zm1, Bm, Acc1);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(Acc0, tg_z + simd * 8u, 72u);
    simdgroup_store(Acc1, tg_z + 8u * 72u + simd * 8u, 72u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float INV_S = 0.02946278254943948f;
    const threadgroup float4* tz4 = (const threadgroup float4*)tg_z;
    op4[tid] = {conv};
    {pad_code}
    """
    out_names = ["out", "raw_out"] if also_raw else ["out"]
    sfx = "_ar1" if also_raw else ""
    return mx.fast.metal_kernel(
        name=f"ink_swiglu_rht1152_sg8_{'h' if out_half else 'f'}_pz{int(pad_zero)}_sk{skip_mode}{sfx}",
        input_names=["y_gu", "signs", "B", "caps"] + extra_in,
        output_names=out_names,
        header="#include <metal_simdgroup_matrix>\n",
        source=src,
    )


def swiglu_rht_1152_fast(
    y_gu: mx.array,
    signs: mx.array,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    out_dtype=mx.float16,
    pad_zero_row: bool = False,
    eids_flat: mx.array | None = None,
    offsets: mx.array | None = None,
    also_raw: bool = False,
):
    if _has_mpp() and out_dtype == mx.float16 and offsets is None:
        return swiglu_rht_1152_evolved(
            y_gu,
            signs,
            _paley_b_flat(1152),
            gate_cap=gate_cap,
            up_cap=up_cap,
            also_raw=also_raw,
            eids_flat=eids_flat,
            pad_zero_row=pad_zero_row,
        )
    n_slots = int(y_gu.shape[0])
    caps = _f32_arr(gate_cap, 1.0 / gate_cap, up_cap, 1.0 / up_cap)
    ins = [y_gu.reshape(-1), signs.reshape(-1), _paley_b_flat(1152), caps]
    if eids_flat is not None:
        skip_mode = 1
        ins.append(eids_flat.astype(mx.uint32).reshape(-1))
    elif offsets is not None:
        skip_mode = 2
        ins.append(offsets.astype(mx.uint32).reshape(-1))
    else:
        skip_mode = 0
    out_shape = (n_slots + (1 if pad_zero_row else 0), 1152)
    oshapes = [out_shape, out_shape] if also_raw else [out_shape]
    odtypes = [out_dtype, out_dtype] if also_raw else [out_dtype]
    if n_slots >= 64:
        kern = _make_swiglu_rht1152_sg8_kernel(out_dtype == mx.float16, pad_zero_row, skip_mode, also_raw)
        outs = kern(
            inputs=ins,
            grid=(288, n_slots, 1),
            threadgroup=(288, 1, 1),
            output_shapes=oshapes,
            output_dtypes=odtypes,
        )
        return (outs[0], outs[1]) if also_raw else outs[0]
    kern = _make_swiglu_rht1152_kernel(out_dtype == mx.float16, pad_zero_row, skip_mode, also_raw)
    outs = kern(
        inputs=ins,
        grid=(128, n_slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=oshapes,
        output_dtypes=odtypes,
    )
    return (outs[0], outs[1]) if also_raw else outs[0]


@lru_cache(maxsize=4)
def _make_rht3072_gated_kernel(out_half: bool):
    ot = "half" if out_half else "float"
    src = f"""
    const uint t = threadgroup_position_in_grid.y;
    const uint c = simdgroup_index_in_threadgroup; // 0..11
    const uint lane = thread_index_in_simdgroup;   // 0..31
    const device float* ap = attn + (ulong)t * 3072u;
    const device float* gp = gate + (ulong)t * 3072u;
    device {ot}* op = out + (ulong)t * 3072u;

    threadgroup float tg_z[256 * 12];
    float y[8];
    #pragma unroll
    for (uint q = 0; q < 8u; q++) {{
        const uint idx = (lane + 32u * q) * 12u + c;
        const float gv = gp[idx];
        y[q] = ap[idx] * (1.0f / (1.0f + metal::precise::exp(-gv))) * signs[idx];
    }}
    for (uint h = 1u; h < 8u; h <<= 1) {{
        #pragma unroll
        for (uint q = 0; q < 8u; q++) {{
            if (!(q & h)) {{ const float u = y[q], w = y[q | h]; y[q] = u + w; y[q | h] = u - w; }}
        }}
    }}
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint q = 0; q < 8u; q++) {{
        float v = y[q], o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_z[(lane + 32u * q) * 12u + c] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* br = B + c * 12u;
    constexpr float INV_S = 0.018042195912175808f; // 1/sqrt(3072)
    #pragma unroll
    for (uint q = 0; q < 8u; q++) {{
        const uint a = lane + 32u * q;
        const threadgroup float* zr = tg_z + a * 12u;
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 12u; k++) acc += zr[k] * br[k];
        op[a * 12u + c] = ({ot})(acc * INV_S);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_rht3072_gated_{'h' if out_half else 'f'}",
        input_names=["attn", "gate", "signs", "B"],
        output_names=["out"],
        source=src,
    )


def rht_in_3072_gated_fast(attn_out: mx.array, gate_raw: mx.array, signs: mx.array, out_dtype=mx.float16) -> mx.array:
    T = int(attn_out.size) // 3072
    kern = _make_rht3072_gated_kernel(out_dtype == mx.float16)
    return kern(
        inputs=[attn_out.reshape(-1), gate_raw.reshape(-1), signs.reshape(-1), _paley_b_flat(3072)],
        grid=(384, T, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[out_dtype],
    )[0]



# ----------------------------------------------------------------------------- Fused Router Top-8 + MoE Plan Kernel

_DYN_TOP8_FILTER_BLOCK = """
        // Sort the 8 selected experts in descending top_s order (stable insertion sort in registers)
        for (uint i = 1u; i < 8u; i++) {
            const float ks = top_s[i];
            const uint ke = top_e[i];
            uint j = i;
            while (j > 0u && top_s[j - 1u] < ks) {
                top_s[j] = top_s[j - 1u];
                top_e[j] = top_e[j - 1u];
                j--;
            }
            top_s[j] = ks;
            top_e[j] = ke;
        }
        const float w_max = top_s[0];
        const float thr = ratio_thr * w_max;
        const bool keep = (lane < k_max) && ((lane < k_min) || (top_s[lane] >= thr));
        float denom = sum_s;
        if (do_renorm != 0u) {
            float sum_kept = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; i++) {
                if ((i < k_max) && ((i < k_min) || (top_s[i] >= thr))) sum_kept += top_s[i];
            }
            denom = sum_kept;
        }
        const float inv = route_scale / (denom + 1e-20f);
        const uint out_e = keep ? top_e[lane] : 0xFFFFFFFFu;
        const float out_w = keep ? (top_s[lane] * inv) : 0.0f;
"""


@lru_cache(maxsize=4)
def _make_sigmoid_top8_norm_kernel(dynamic_routing: bool = False):
    # One warp (32 lanes) per token over 128 experts (4 experts/lane) -> exact sigmoid + bias + top-8 + norm in 1 launch!
    if not dynamic_routing:
        src = """
    const uint lane = thread_index_in_simdgroup;
    const uint t = threadgroup_position_in_grid.y;
    const float route_scale = cfg[0];
    const device half* lp = logits + (ulong)t * 128u;

    float s[4], b[4];
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        const uint e = lane + j * 32u;
        const float sc = 1.0f / (1.0f + metal::precise::exp(-(float)lp[e]));
        s[j] = sc;
        b[j] = sc + bias[e];
    }

    uint top_e[8];
    float top_s[8];
    float sum_s = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        float loc_b = b[0];
        uint loc_j = 0u;
        if (b[1] > loc_b) { loc_b = b[1]; loc_j = 1u; }
        if (b[2] > loc_b) { loc_b = b[2]; loc_j = 2u; }
        if (b[3] > loc_b) { loc_b = b[3]; loc_j = 3u; }
        const float g_max = simd_max(loc_b);
        const uint cand_e = (loc_b == g_max) ? (lane + loc_j * 32u) : 999u;
        const uint win_e = simd_min(cand_e);
        const uint win_lane = win_e & 31u;
        const uint win_j = win_e >> 5;
        const float win_s = simd_broadcast(s[win_j], win_lane);
        if (lane == win_lane) b[win_j] = -1e30f;
        top_e[k] = win_e;
        top_s[k] = win_s;
        sum_s += win_s;
    }
    if (lane < 8u) {
        const float inv = route_scale / (sum_s + 1e-20f);
        eids_out[(ulong)t * 8u + lane] = top_e[lane];
        w_out[(ulong)t * 8u + lane] = top_s[lane] * inv;
    }
    """
        return mx.fast.metal_kernel(
            name="ink_sigmoid_top8_norm",
            input_names=["logits", "bias", "cfg"],
            output_names=["eids_out", "w_out"],
            source=src,
        )

    src = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint t = threadgroup_position_in_grid.y;
    const float route_scale = cfg[0], ratio_thr = cfg[1];
    const uint k_max = meta[0], k_min = meta[1], do_renorm = meta[2];
    const device half* lp = logits + (ulong)t * 128u;

    float s[4], b[4];
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {{
        const uint e = lane + j * 32u;
        const float sc = 1.0f / (1.0f + metal::precise::exp(-(float)lp[e]));
        s[j] = sc;
        b[j] = sc + bias[e];
    }}

    uint top_e[8];
    float top_s[8];
    float sum_s = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {{
        float loc_b = b[0];
        uint loc_j = 0u;
        if (b[1] > loc_b) {{ loc_b = b[1]; loc_j = 1u; }}
        if (b[2] > loc_b) {{ loc_b = b[2]; loc_j = 2u; }}
        if (b[3] > loc_b) {{ loc_b = b[3]; loc_j = 3u; }}
        const float g_max = simd_max(loc_b);
        const uint cand_e = (loc_b == g_max) ? (lane + loc_j * 32u) : 999u;
        const uint win_e = simd_min(cand_e);
        const uint win_lane = win_e & 31u;
        const uint win_j = win_e >> 5;
        const float win_s = simd_broadcast(s[win_j], win_lane);
        if (lane == win_lane) b[win_j] = -1e30f;
        top_e[k] = win_e;
        top_s[k] = win_s;
        sum_s += win_s;
    }}
    if (lane < 8u) {{
        {_DYN_TOP8_FILTER_BLOCK}
        eids_out[(ulong)t * 8u + lane] = out_e;
        w_out[(ulong)t * 8u + lane] = out_w;
    }}
    """
    return mx.fast.metal_kernel(
        name="ink_sigmoid_top8_norm_dyn",
        input_names=["logits", "bias", "cfg", "meta"],
        output_names=["eids_out", "w_out"],
        source=src,
    )


def sigmoid_top8_norm_fast(
    logits_f16: mx.array,
    router_bias: mx.array,
    route_scale: float,
    k_max: int = 8,
    k_min: int = 8,
    ratio_thr: float = 0.0,
    renorm: bool = False,
) -> tuple[mx.array, mx.array]:
    """Fused sigmoid + correction bias + exact Top-8 (or Dynamic Top-K with `0xFFFFFFFFu` sentinel) + scale norm."""
    T = int(logits_f16.shape[0])
    dynamic_routing = (k_max < 8) or (ratio_thr > 0.0)
    if not dynamic_routing:
        return _make_sigmoid_top8_norm_kernel(False)(
            inputs=[logits_f16.reshape(-1), router_bias.reshape(-1), _f32_arr(route_scale)],
            grid=(32, T, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(T * 8,), (T * 8,)],
            output_dtypes=[mx.uint32, mx.float32],
        )
    k_max_c = max(1, min(8, int(k_max)))
    k_min_c = max(0, min(k_max_c, int(k_min)))
    return _make_sigmoid_top8_norm_kernel(True)(
        inputs=[
            logits_f16.reshape(-1),
            router_bias.reshape(-1),
            _f32_arr(route_scale, float(ratio_thr)),
            _u32(k_max_c, k_min_c, int(renorm)),
        ],
        grid=(32, T, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(T * 8,), (T * 8,)],
        output_dtypes=[mx.uint32, mx.float32],
    )


@lru_cache(maxsize=64)
def _make_sigmoid_top8_plan_kernel(
    gu_fids: tuple[int, ...],
    dn_fids: tuple[int, ...],
    dynamic_routing: bool = False,
    plan_cap: int = 64,
):
    """Single-TG (256 threads) fused Router Top-8 (+ optional Dynamic Top-K) + BOTH `gu_plan` and `dn_plan` for `2 <= T <= 32`!"""
    max_per_exp = 8 if plan_cap == 64 else 32
    n_pk = max_per_exp // 4
    n_formats = max(len(gu_fids), len(dn_fids))
    L = [
        "const uint tid = thread_position_in_threadgroup.x;",
        "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;",
        "const uint T = meta[0], n_slots = T * 8u;",
        "const float route_scale = cfg[0];",
    ]
    if dynamic_routing:
        L.append("const float ratio_thr = cfg[1];")
        L.append("const uint k_max = meta[1], k_min = meta[2], do_renorm = meta[3];")
    L += [
        f"threadgroup uint tg_eids[{plan_cap}], tg_wsum[{n_formats}][4], tg_fbase[{n_formats}];",
        "for (uint tok = simd; tok < T; tok += 8u) {",
        "    const device half* lp = logits + (ulong)tok * 128u;",
        "    float s[4], b[4];",
        "    #pragma unroll",
        "    for (uint j = 0; j < 4u; j++) { const uint e = lane + j * 32u; const float sc = 1.0f / (1.0f + metal::precise::exp(-(float)lp[e])); s[j] = sc; b[j] = sc + bias[e]; }",
        "    uint top_e[8]; float top_s[8]; float sum_s = 0.0f;",
        "    #pragma unroll",
        "    for (uint k = 0; k < 8u; k++) {",
        "        float loc_b = b[0]; uint loc_j = 0u;",
        "        if (b[1] > loc_b) { loc_b = b[1]; loc_j = 1u; }",
        "        if (b[2] > loc_b) { loc_b = b[2]; loc_j = 2u; }",
        "        if (b[3] > loc_b) { loc_b = b[3]; loc_j = 3u; }",
        "        const float g_max = simd_max(loc_b);",
        "        const uint win_e = simd_min((loc_b == g_max) ? (lane + loc_j * 32u) : 999u);",
        "        const uint win_lane = win_e & 31u, win_j = win_e >> 5;",
        "        const float win_s = simd_broadcast(s[win_j], win_lane);",
        "        if (lane == win_lane) b[win_j] = -1e30f;",
        "        top_e[k] = win_e; top_s[k] = win_s; sum_s += win_s;",
        "    }",
        "    if (lane < 8u) {",
    ]
    if dynamic_routing:
        L += [
            _DYN_TOP8_FILTER_BLOCK,
            "        tg_eids[tok * 8u + lane] = out_e;",
            "        eids_out[tok * 8u + lane] = out_e;",
            "        w_out[tok * 8u + lane] = out_w;",
        ]
    else:
        L += [
            "        const float inv = route_scale / (sum_s + 1e-20f);",
            "        tg_eids[tok * 8u + lane] = top_e[lane];",
            "        eids_out[tok * 8u + lane] = top_e[lane];",
            "        w_out[tok * 8u + lane] = top_s[lane] * inv;",
        ]
    L += [
        "    }",
        "}",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        f"uint pk[{n_pk}]; for (uint i = 0; i < {n_pk}u; i++) pk[i] = 0u;",
        "uint my_cnt = 0u, my_nu = 0u;",
        "if (tid < 128u) {",
        f"    for (uint s = 0; s < n_slots; s++) {{ if (tg_eids[s] == tid && my_cnt < {max_per_exp}u) {{ pk[my_cnt >> 2] |= (s << ((my_cnt & 3u) * 8u)); my_cnt++; }} }}",
        "    my_nu = (my_cnt + 3u) >> 2;",
        "}",
    ]
    a = L.append

    def emit_plan(side: str, fids_t: tuple[int, ...]):
        a(f"{{ uint my_fid = (tid < 128u && my_cnt > 0u) ? {side}_exp_fid[tid] : 99u;")
        for fi, fid in enumerate(fids_t):
            a(f"    uint pfx_{fi} = 0u;")
            a(f"    if (tid < 128u) {{ uint u_f = (my_fid == {fid}u) ? my_nu : 0u; pfx_{fi} = simd_prefix_exclusive_sum(u_f); uint ws = simd_sum(u_f); if (lane == 0u) tg_wsum[{fi}][simd] = ws; }}")
        a("    threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("    if (tid == 0u) { uint acc = 0u;")
        for fi in range(len(fids_t)):
            a(f"        tg_fbase[{fi}] = acc; acc += tg_wsum[{fi}][0] + tg_wsum[{fi}][1] + tg_wsum[{fi}][2] + tg_wsum[{fi}][3];")
        a(f"        {side}_plan[0] = acc; }}")
        a("    threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("    if (tid < 128u && my_cnt > 0u) { uint dst = 0u;")
        for fi, fid in enumerate(fids_t):
            a(f"        if (my_fid == {fid}u) {{ uint wb = tg_fbase[{fi}]; for (uint w = 0; w < simd; w++) wb += tg_wsum[{fi}][w]; dst = wb + pfx_{fi}; }}")
        a("        for (uint ui = 0; ui < my_nu; ui++) {")
        a("            const uint c_u = min(4u, my_cnt - ui * 4u);")
        a(f"            {side}_plan[1u + dst + ui] = tid | (c_u << 8u); {side}_plan[{1 + plan_cap}u + dst + ui] = pk[ui];")
        a("        }")
        a("    }")
        a("    threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("}")

    emit_plan("gu", gu_fids)
    emit_plan("dn", dn_fids)
    tag = "_".join(str(f) for f in gu_fids) + "__" + "_".join(str(f) for f in dn_fids)
    pc_sfx = "" if plan_cap == 64 else f"_pc{plan_cap}"
    return mx.fast.metal_kernel(
        name=f"ink_sig_top8_plan_{tag}{pc_sfx}{'_dyn' if dynamic_routing else ''}",
        input_names=["logits", "bias", "gu_exp_fid", "dn_exp_fid", "meta", "cfg"],
        output_names=["eids_out", "w_out", "gu_plan", "dn_plan"],
        source="\n".join(L),
    )


def sigmoid_top8_norm_and_plan_fast(
    logits_f16: mx.array,
    router_bias: mx.array,
    route_scale: float,
    gu_exp_fid: mx.array,
    gu_fids: tuple[int, ...],
    dn_exp_fid: mx.array,
    dn_fids: tuple[int, ...],
    k_max: int = 8,
    k_min: int = 8,
    ratio_thr: float = 0.0,
    renorm: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused Router Top-8 (+ optional Dynamic Top-K) + BOTH pre-compacted `gu_plan` & `dn_plan` in ONE launch for `2 <= T <= 32`."""
    T = int(logits_f16.shape[0])
    plan_cap = 64 if T <= 8 else 256
    plan_len = 1 + 2 * plan_cap
    dynamic_routing = (k_max < 8) or (ratio_thr > 0.0)
    if not dynamic_routing:
        return _make_sigmoid_top8_plan_kernel(gu_fids, dn_fids, False, plan_cap=plan_cap)(
            inputs=[logits_f16.reshape(-1), router_bias.reshape(-1), gu_exp_fid, dn_exp_fid, _u32(T), _f32_arr(route_scale)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(T * 8,), (T * 8,), (plan_len,), (plan_len,)],
            output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.uint32],
        )
    k_max_c = max(1, min(8, int(k_max)))
    k_min_c = max(0, min(k_max_c, int(k_min)))
    return _make_sigmoid_top8_plan_kernel(gu_fids, dn_fids, True, plan_cap=plan_cap)(
        inputs=[
            logits_f16.reshape(-1),
            router_bias.reshape(-1),
            gu_exp_fid,
            dn_exp_fid,
            _u32(T, k_max_c, k_min_c, int(renorm)),
            _f32_arr(route_scale, float(ratio_thr)),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T * 8,), (T * 8,), (plan_len,), (plan_len,)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.uint32],
    )


# ----------------------------------------------------------------------------- Fused Glue Metal Kernels

@lru_cache(maxsize=4)
def _make_block_attn_res_kernel(with_norm: bool):
    norm_inputs = ["q", "blocks", "partial", "norm_w", "meta"] if with_norm else ["q", "blocks", "partial", "meta"]
    store_code = (
        """
        float ss = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 9u; e++) ss += acc[qi][e] * acc[qi][e];
        ss = simd_sum(ss);
        if (lane == 0u) red[qi][simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < 8u; i++) tot += red[qi][i];
        const float ir_out = metal::precise::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
        device float* op = out + ((ulong)qi * T + t) * 2304u;
        #pragma unroll
        for (uint e = 0; e < 9u; e++) {
            const uint ch = tid + e * 256u;
            op[ch] = acc[qi][e] * ir_out * norm_w[ch];
        }
        """
        if with_norm
        else """
        device float* op = out + ((ulong)qi * T + t) * 2304u;
        #pragma unroll
        for (uint e = 0; e < 9u; e++) op[tid + e * 256u] = acc[qi][e];
        """
    )
    src = f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint n_blocks = meta[0], num_q = meta[1], T = meta[2];
    const uint S = n_blocks + 1u;

    threadgroup float red[4][8];
    threadgroup float tg_ss[8][8];
    threadgroup float tg_dp[8][4][8];
    threadgroup float tg_w[4][8];

    float qv[4][9];
    for (uint qi = 0; qi < num_q; qi++) {{
        const device float* qp = q + (ulong)qi * 2304u;
        #pragma unroll
        for (uint e = 0; e < 9u; e++) qv[qi][e] = qp[tid + e * 256u];
    }}

    // Pass 1: accumulate all S states' norms and dot products with ZERO inner barriers!
    for (uint s = 0; s < S; s++) {{
        const device float* sp = (s < n_blocks)
            ? (blocks + ((ulong)s * T + t) * 2304u)
            : (partial + (ulong)t * 2304u);
        float sv[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 9u; e++) {{
            sv[e] = sp[tid + e * 256u];
            ss += sv[e] * sv[e];
        }}
        ss = simd_sum(ss);
        if (lane == 0u) tg_ss[s][simd] = ss;
        for (uint qi = 0; qi < num_q; qi++) {{
            float dp = 0.0f;
            #pragma unroll
            for (uint e = 0; e < 9u; e++) dp += qv[qi][e] * sv[e];
            dp = simd_sum(dp);
            if (lane == 0u) tg_dp[s][qi][simd] = dp;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
        float inv_rms[8];
        for (uint s = 0; s < S; s++) {{
            float tot = 0.0f;
            for (uint i = 0; i < 8u; i++) tot += tg_ss[s][i];
            inv_rms[s] = metal::precise::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
        }}
        for (uint qi = 0; qi < num_q; qi++) {{
            float sc[8];
            float mxv = -1e30f;
            for (uint s = 0; s < S; s++) {{
                float dp = 0.0f;
                for (uint i = 0; i < 8u; i++) dp += tg_dp[s][qi][i];
                sc[s] = dp * inv_rms[s] * (1.0f / 48.0f);
                mxv = max(mxv, sc[s]);
            }}
            float sum = 0.0f;
            for (uint s = 0; s < S; s++) {{ float w = metal::precise::exp(sc[s] - mxv); tg_w[qi][s] = w; sum += w; }}
            const float inv = 1.0f / sum;
            for (uint s = 0; s < S; s++) tg_w[qi][s] *= inv * inv_rms[s];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4][9];
    for (uint qi = 0; qi < num_q; qi++) for (uint e = 0; e < 9u; e++) acc[qi][e] = 0.0f;
    for (uint s = 0; s < S; s++) {{
        const device float* sp = (s < n_blocks)
            ? (blocks + ((ulong)s * T + t) * 2304u)
            : (partial + (ulong)t * 2304u);
        float sv[9];
        #pragma unroll
        for (uint e = 0; e < 9u; e++) sv[e] = sp[tid + e * 256u];
        for (uint qi = 0; qi < num_q; qi++) {{
            const float w = tg_w[qi][s];
            #pragma unroll
            for (uint e = 0; e < 9u; e++) acc[qi][e] += w * sv[e];
        }}
    }}
    for (uint qi = 0; qi < num_q; qi++) {{
        {store_code}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_bar_v2_n{int(with_norm)}",
        input_names=norm_inputs,
        output_names=["out"],
        source=src,
    )


_EMPTY_F32 = mx.zeros((2304,), dtype=mx.float32)


def block_attn_res_fused(
    query: mx.array,
    blocks_cat: mx.array | None,
    n_blocks: int,
    partial: mx.array,
    norm_w: mx.array | None = None,
) -> mx.array:
    """Fused BlockAttnRes (+ optional RMSNorm) for H=2304. Returns `[num_q, T, 2304]` float32."""
    T = int(partial.size) // 2304
    num_q = 1 if query.ndim == 1 else int(query.shape[0])
    b_in = blocks_cat.reshape(-1) if (blocks_cat is not None and n_blocks > 0) else _EMPTY_F32
    mt = _u32(n_blocks, num_q, T)
    if norm_w is not None:
        return _make_block_attn_res_kernel(True)(
            inputs=[query.reshape(-1), b_in, partial.reshape(-1), norm_w.reshape(-1), mt],
            grid=(256, T, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(num_q, T, 2304)],
            output_dtypes=[mx.float32],
        )[0]
    return _make_block_attn_res_kernel(False)(
        inputs=[query.reshape(-1), b_in, partial.reshape(-1), mt],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_q, T, 2304)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=256)
def make_tree_spec(parents: tuple[int, ...]) -> dict:
    """Precompute GPU arrays & traversal tables for an arbitrary causal speculation tree (T <= 16, parents[0] == -1)."""
    T = len(parents)
    assert 1 <= T <= 16 and parents[0] == -1
    depth = [0] * T
    mask = [0] * T
    lags = [0] * (T * 4)
    paths: list[list[int]] = []
    children: list[list[int]] = [[] for _ in range(T)]
    for t in range(T):
        p = parents[t]
        if t > 0:
            assert 0 <= p < t
            depth[t] = depth[p] + 1
            mask[t] = mask[p] | (1 << t)
            children[p].append(t)
            paths.append(paths[p] + [t])
        else:
            mask[0] = 1
            paths.append([0])
        # 4-tap conv lags [oldest..newest] = [p^3, p^2, p^1, t] (stepping -1 -> -2 -> -3 past root into conv prev[2,1,0])
        cur = t
        seq4 = [0, 0, 0, 0]
        for k in (3, 2, 1, 0):
            seq4[k] = cur
            if cur > 0:
                cur = parents[cur]
            elif cur == 0:
                cur = -1
            else:
                cur -= 1
        lags[t * 4 : t * 4 + 4] = seq4
    lag_mx = mx.array(np.array(lags, dtype=np.int32))
    depth_mx = mx.array(np.array(depth, dtype=np.uint32))
    mask_mx = mx.array(np.array(mask, dtype=np.uint32))
    mx.eval(lag_mx, depth_mx, mask_mx)
    return {
        "parents": parents,
        "T": T,
        "lag_mx": lag_mx,
        "depth_mx": depth_mx,
        "mask_mx": mask_mx,
        "depth": depth,
        "paths": paths,
        "children": children,
    }


@lru_cache(maxsize=2)
def _make_bar_norm_rht_kernel():
    # Fuses BlockAttnRes(num_q=1) + RMSNorm + float16 cast + RHT-2304(gu_signs) in ONE launch (eliminates 24 RHT launches + 24 casts)!
    # Uses bijective channel layout ch = lane * 72 + (simd * 9 + j) so acc[j] feeds Sylvester-32 warp shuffle directly with ZERO transpose!
    src = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;     // 0..31 (Sylvester-32 row a)
    const uint simd = simdgroup_index_in_threadgroup; // 0..7
    const uint t = threadgroup_position_in_grid.y;
    const uint n_blocks = meta[0], T = meta[1];
    const uint S = n_blocks + 1u;
    const uint c0 = simd * 9u;

    threadgroup float red[8];
    threadgroup float tg_ss[8][8];
    threadgroup float tg_dp[8][8];
    threadgroup float tg_w[8];
    threadgroup float tg_z[32 * 72];

    float qv[9];
    #pragma unroll
    for (uint j = 0; j < 9u; j++) qv[j] = q[lane * 72u + c0 + j];

    for (uint s = 0; s < S; s++) {
        const device float* sp = (s < n_blocks)
            ? (blocks + ((ulong)s * T + t) * 2304u)
            : (partial + (ulong)t * 2304u);
        float ss = 0.0f, dp = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; j++) {
            const float v = sp[lane * 72u + c0 + j];
            ss += v * v;
            dp += qv[j] * v;
        }
        ss = simd_sum(ss);
        dp = simd_sum(dp);
        if (lane == 0u) { tg_ss[s][simd] = ss; tg_dp[s][simd] = dp; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float inv_rms[8], sc[8];
        float mxv = -1e30f;
        for (uint s = 0; s < S; s++) {
            float tot_s = 0.0f, tot_d = 0.0f;
            for (uint i = 0; i < 8u; i++) { tot_s += tg_ss[s][i]; tot_d += tg_dp[s][i]; }
            inv_rms[s] = metal::precise::rsqrt(tot_s * (1.0f / 2304.0f) + 1e-6f);
            sc[s] = tot_d * inv_rms[s] * (1.0f / 48.0f);
            mxv = max(mxv, sc[s]);
        }
        float sum = 0.0f;
        for (uint s = 0; s < S; s++) { float w = metal::precise::exp(sc[s] - mxv); tg_w[s] = w; sum += w; }
        const float inv = 1.0f / sum;
        for (uint s = 0; s < S; s++) tg_w[s] *= inv * inv_rms[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[9];
    #pragma unroll
    for (uint j = 0; j < 9u; j++) acc[j] = 0.0f;
    for (uint s = 0; s < S; s++) {
        const device float* sp = (s < n_blocks)
            ? (blocks + ((ulong)s * T + t) * 2304u)
            : (partial + (ulong)t * 2304u);
        const float w = tg_w[s];
        #pragma unroll
        for (uint j = 0; j < 9u; j++) acc[j] += w * sp[lane * 72u + c0 + j];
    }
    float ss_out = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) ss_out += acc[j] * acc[j];
    ss_out = simd_sum(ss_out);
    if (lane == 0u) red[simd] = ss_out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_out = 0.0f;
    for (uint i = 0; i < 8u; i++) tot_out += red[i];
    const float ir_out = metal::precise::rsqrt(tot_out * (1.0f / 2304.0f) + 1e-6f);

    device half* hp = h_f16_out + (ulong)t * 2304u;
    device half* rp = x_rot_out + (ulong)t * 2304u;
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint c = c0 + j;
        const uint idx = lane * 72u + c;
        const float hm = acc[j] * ir_out * norm_w[idx];
        hp[idx] = (half)hm;
        float v = hm * gu_signs[idx];
        float o;
        o = simd_shuffle_xor(v, 1u);  v = h1  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 2u);  v = h2  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 4u);  v = h4  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 8u);  v = h8  ? (o - v) : (v + o);
        o = simd_shuffle_xor(v, 16u); v = h16 ? (o - v) : (v + o);
        tg_z[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* zr = tg_z + lane * 72u;
    constexpr float INV_S = 1.0f / 48.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint c = c0 + j;
        const device float4* br = (const device float4*)(B + c * 72u);
        float racc = 0.0f;
        #pragma unroll
        for (uint k4 = 0; k4 < 18u; k4++) {
            const float4 b4 = br[k4];
            const uint k = k4 * 4u;
            racc += zr[k] * b4.x + zr[k + 1u] * b4.y + zr[k + 2u] * b4.z + zr[k + 3u] * b4.w;
        }
        rp[lane * 72u + c] = (half)(racc * INV_S);
    }
    """
    return mx.fast.metal_kernel(
        name="ink_bar_norm_rht_f16",
        input_names=["q", "blocks", "partial", "norm_w", "gu_signs", "B", "meta"],
        output_names=["h_f16_out", "x_rot_out"],
        source=src,
    )


def block_attn_res_norm_rht_fast(
    query: mx.array,
    blocks_cat: mx.array | None,
    n_blocks: int,
    partial: mx.array,
    norm_w: mx.array,
    gu_signs: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fused BlockAttnRes(1) + RMSNorm + RHT-2304 -> `(h_mlp_f16[T, 2304], x_rot_gu_f16[T, 2304])` in ONE launch."""
    T = int(partial.size) // 2304
    b_in = blocks_cat.reshape(-1) if (blocks_cat is not None and n_blocks > 0) else _EMPTY_F32
    return _make_bar_norm_rht_kernel()(
        inputs=[query.reshape(-1), b_in, partial.reshape(-1), norm_w.reshape(-1), gu_signs.reshape(-1), _paley_b_flat(2304), _u32(n_blocks, T)],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 2304), (T, 2304)],
        output_dtypes=[mx.float16, mx.float16],
    )


@lru_cache(maxsize=2)
def _make_msg_blend_norm_rht_kernel():
    # Fuses MLP message blend + RMSNorm + float16 cast + RHT-2304(gu_signs) in ONE launch (eliminates 24 RHT launches + 24 casts)!
    src = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const uint c0 = simd * 9u;
    const device float* hp = h + (ulong)t * 2304u;
    const device float* mp = msg + (ulong)t * 2304u;
    const device bfloat16_t* fgp = fg_mg + (ulong)t * 4608u;
    const device bfloat16_t* mgp = fgp + 2304u;

    float v[9];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint idx = lane * 72u + c0 + j;
        const float fg = metal::precise::tanh((float)fgp[idx]);
        const float mg = metal::precise::tanh((float)mgp[idx]);
        v[j] = (1.0f - fg) * hp[idx] + mg * mp[idx];
        ss += v[j] * v[j];
    }
    threadgroup float red[8];
    threadgroup float tg_z[32 * 72];
    ss = simd_sum(ss);
    if (lane == 0u) red[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8u; i++) tot += red[i];
    const float ir = metal::precise::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);

    device half* hop = h_f16_out + (ulong)t * 2304u;
    device half* rop = x_rot_out + (ulong)t * 2304u;
    const bool h1 = lane & 1u, h2 = lane & 2u, h4 = lane & 4u, h8 = lane & 8u, h16 = lane & 16u;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint c = c0 + j;
        const uint idx = lane * 72u + c;
        const float hm = v[j] * ir * norm_w[idx];
        hop[idx] = (half)hm;
        float rv = hm * gu_signs[idx];
        float o;
        o = simd_shuffle_xor(rv, 1u);  rv = h1  ? (o - rv) : (rv + o);
        o = simd_shuffle_xor(rv, 2u);  rv = h2  ? (o - rv) : (rv + o);
        o = simd_shuffle_xor(rv, 4u);  rv = h4  ? (o - rv) : (rv + o);
        o = simd_shuffle_xor(rv, 8u);  rv = h8  ? (o - rv) : (rv + o);
        o = simd_shuffle_xor(rv, 16u); rv = h16 ? (o - rv) : (rv + o);
        tg_z[idx] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* zr = tg_z + lane * 72u;
    constexpr float INV_S = 1.0f / 48.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; j++) {
        const uint c = c0 + j;
        const device float4* br = (const device float4*)(B + c * 72u);
        float racc = 0.0f;
        #pragma unroll
        for (uint k4 = 0; k4 < 18u; k4++) {
            const float4 b4 = br[k4];
            const uint k = k4 * 4u;
            racc += zr[k] * b4.x + zr[k + 1u] * b4.y + zr[k + 2u] * b4.z + zr[k + 3u] * b4.w;
        }
        rop[lane * 72u + c] = (half)(racc * INV_S);
    }
    """
    return mx.fast.metal_kernel(
        name="ink_msg_blend_norm_rht_f16",
        input_names=["h", "msg", "fg_mg", "norm_w", "gu_signs", "B"],
        output_names=["h_f16_out", "x_rot_out"],
        source=src,
    )


def msg_blend_norm_rht_fast(
    h: mx.array,
    msg: mx.array,
    fg_mg_bf16: mx.array,
    norm_w: mx.array,
    gu_signs: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fused MLP MsgBlend + RMSNorm + RHT-2304 -> `(h_mlp_f16[T, 2304], x_rot_gu_f16[T, 2304])` in ONE launch."""
    T = int(h.size) // 2304
    return _make_msg_blend_norm_rht_kernel()(
        inputs=[h.reshape(-1), msg.reshape(-1), fg_mg_bf16.reshape(-1), norm_w.reshape(-1), gu_signs.reshape(-1), _paley_b_flat(2304)],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 2304), (T, 2304)],
        output_dtypes=[mx.float16, mx.float16],
    )


@lru_cache(maxsize=2)
def _make_msg_blend_norm_kernel():
    # Fuses: y = (1 - tanh(fg)) * h + tanh(mg) * msg, then RMSNorm(y, norm_w) in ONE launch!
    src = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.y;
    const device float* hp = h + (ulong)t * 2304u;
    const device float* mp = msg + (ulong)t * 2304u;
    const device bfloat16_t* fgp = fg_mg + (ulong)t * 4608u;
    const device bfloat16_t* mgp = fgp + 2304u;
    device float* op = out + (ulong)t * 2304u;

    float v[9];
    float ss = 0.0f;
    #pragma unroll
    for (uint e = 0; e < 9u; e++) {
        const uint ch = tid + e * 256u;
        const float fg = metal::precise::tanh((float)fgp[ch]);
        const float mg = metal::precise::tanh((float)mgp[ch]);
        v[e] = (1.0f - fg) * hp[ch] + mg * mp[ch];
        ss += v[e] * v[e];
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8u; i++) tot += red[i];
    const float ir = metal::precise::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
    #pragma unroll
    for (uint e = 0; e < 9u; e++) {
        const uint ch = tid + e * 256u;
        op[ch] = v[e] * ir * norm_w[ch];
    }
    """
    return mx.fast.metal_kernel(
        name="ink_msg_blend_norm",
        input_names=["h", "msg", "fg_mg", "norm_w"],
        output_names=["out"],
        source=src,
    )


def msg_blend_norm_fused(h: mx.array, msg: mx.array, fg_mg_bf16: mx.array, norm_w: mx.array) -> mx.array:
    T = int(h.size) // 2304
    return _make_msg_blend_norm_kernel()(
        inputs=[h.reshape(-1), msg.reshape(-1), fg_mg_bf16.reshape(-1), norm_w.reshape(-1)],
        grid=(256, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 2304)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=2)
def _make_msg_blend_norm_3x_kernel():
    # Fuses 3x Q/K/V message blend + RMSNorm into ONE launch outputting `[3, T, 2304]` ready for split_qkv RHT!
    # meta = [T, h_shared (1 for sliding, 0 for global), norm_shared (1 for sliding, 0 for global)]
    src = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint gt = threadgroup_position_in_grid.y; // 0 .. 3*T - 1
    const uint T = meta[0], h_shared = meta[1], nw_shared = meta[2];
    const uint g = gt / T;
    const uint t = gt - g * T;
    const device float* hp = h + ((ulong)(h_shared ? 0u : g) * T + t) * 2304u;
    const device float* mp = msgs + ((ulong)g * T + t) * 2304u;
    const device bfloat16_t* fgp = fg_mg3 + ((ulong)g * T + t) * 4608u;
    const device bfloat16_t* mgp = fgp + 2304u;
    const device float* nwp = norm_w + (ulong)(nw_shared ? 0u : g) * 2304u;
    device float* op = out + ((ulong)g * T + t) * 2304u;

    float v[9];
    float ss = 0.0f;
    #pragma unroll
    for (uint e = 0; e < 9u; e++) {
        const uint ch = tid + e * 256u;
        const float fg = metal::precise::tanh((float)fgp[ch]);
        const float mg = metal::precise::tanh((float)mgp[ch]);
        v[e] = (1.0f - fg) * hp[ch] + mg * mp[ch];
        ss += v[e] * v[e];
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8u; i++) tot += red[i];
    const float ir = metal::precise::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
    #pragma unroll
    for (uint e = 0; e < 9u; e++) {
        const uint ch = tid + e * 256u;
        op[ch] = v[e] * ir * nwp[ch];
    }
    """
    return mx.fast.metal_kernel(
        name="ink_msg_blend_norm_3x",
        input_names=["h", "msgs", "fg_mg3", "norm_w", "meta"],
        output_names=["out"],
        source=src,
    )


def msg_blend_norm_3x_fused(
    h: mx.array,
    msgs_qkv: mx.array,
    fg_mg3_bf16: mx.array,
    norm_w: mx.array,
    T: int,
    h_shared: bool,
    norm_shared: bool,
) -> mx.array:
    """Returns `[3, T, 2304]` float32 for `(q_in, k_in, v_in)` in one launch (zero concat!)."""
    return _make_msg_blend_norm_3x_kernel()(
        inputs=[h.reshape(-1), msgs_qkv.reshape(-1), fg_mg3_bf16.reshape(-1), norm_w.reshape(-1), _u32(T, int(h_shared), int(norm_shared))],
        grid=(256, 3 * T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(3, T, 2304)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=4)
def _make_q_rel_clip_kernel(tree_mode: bool = False):
    # Fuses q * q_scale + l2_clip(+log_scale) AND rel * rel_scale + l2_clip(+log_scale) in ONE launch!
    pos_expr = "(q_pos0 + tree_depth[t])" if tree_mode else "(q_pos0 + t)"
    in_names = ["q_raw", "q_scale", "rel_raw", "rel_scale", "meta", "cfg"] + (["tree_depth"] if tree_mode else [])
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint t = ht / 24u;
    const uint h = ht - t * 24u;
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint is_sliding = meta[0];
    const uint q_pos0 = meta[1];
    const float q_thresh = cfg[0], r_thresh = cfg[1], alpha = cfg[2], inv_nfloor = cfg[3];

    float tau = 1.0f;
    if (!is_sliding) {{
        const float ratio = ((float){pos_expr} + 1.0f) * inv_nfloor;
        if (ratio > 1.0f) tau = 1.0f + alpha * metal::precise::log(ratio);
    }}

    // 1. Q [T, 24, 128] (1 thread per dim)
    const ulong q_off = ((ulong)t * 24u + h) * 128u + tid;
    const float qv = q_raw[q_off] * q_scale[h * 128u + tid];
    float ss = simd_sum(qv * qv);
    threadgroup float red[4];
    if (lane == 0u) red[simd] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
    float q_mul = min(q_thresh / (q_norm + 1e-6f), 1.0f) * tau;
    q_out[q_off] = qv * q_mul;

    // 2. Rel [T, 24, 16] (first 16 lanes of simd 0!)
    if (tid < 16u) {{
        const ulong r_off = ((ulong)t * 24u + h) * 16u + tid;
        const float rv = rel_raw[r_off] * rel_scale[h * 16u + tid];
        float rs = rv * rv;
        rs += simd_shuffle_xor(rs, 8u); rs += simd_shuffle_xor(rs, 4u); rs += simd_shuffle_xor(rs, 2u); rs += simd_shuffle_xor(rs, 1u);
        const float r_mul = min(r_thresh / (metal::precise::sqrt(rs) + 1e-6f), 1.0f) * tau;
        rel_out[r_off] = rv * r_mul;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_q_rel_clip_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["q_out", "rel_out"],
        source=src,
    )


def q_rel_clip_fused(
    q_raw: mx.array,
    q_scale: mx.array,
    rel_raw: mx.array,
    rel_scale: mx.array,
    q_pos0: int,
    T: int,
    is_sliding: bool,
    qk_thresh: float,
    rel_thresh: float,
    alpha: float,
    n_floor: int,
    tree_depth: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    ins = [
        q_raw.reshape(-1), q_scale.reshape(-1), rel_raw.reshape(-1), rel_scale.reshape(-1),
        _u32(int(is_sliding), q_pos0),
        _f32_arr(qk_thresh, rel_thresh, alpha, 1.0 / float(n_floor)),
    ]
    if tree_depth is not None:
        ins.append(tree_depth)
    return _make_q_rel_clip_kernel(tree_depth is not None)(
        inputs=ins,
        grid=(128, 24 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 24, 128), (T, 24, 16)],
        output_dtypes=[mx.float32, mx.float32],
    )


@lru_cache(maxsize=4)
def _make_kv_sconv4_norm_kernel(tree_mode: bool = False):
    # Fuses BOTH k and v static 4-tap short_conv + k l2_clip + v unweighted_rms_norm -> unified float16[2, 8, T, 128] + new conv states!
    lag_expr = "tree_lag[t * 4u + k]" if tree_mode else "((int)t + (int)k - 3)"
    in_names = ["k_prev", "k_raw", "k_w", "v_prev", "v_raw", "v_w", "meta", "cfg"] + (["tree_lag"] if tree_mode else [])
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint t = ht / 8u;
    const uint h = ht - t * 8u;
    const uint d = thread_position_in_threadgroup.x; // 0..127
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint T = meta[0];
    const uint ch = h * 128u + d;
    const float k_thresh = cfg[0];
    constexpr float INV_SQRT5 = 0.4472135954999579f;
    const ulong v_off = (ulong)8u * T * 128u;

    // 1. K static 4-tap conv + L2Clip
    float kv = k_raw[(ulong)t * 1024u + ch];
    float k_acc = kv;
    for (uint k = 0; k < 4u; k++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? k_raw[(ulong)idx * 1024u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
        k_acc += v * k_w[(ulong)k * 1024u + ch];
    }}
    k_acc *= INV_SQRT5;
    threadgroup float red_k[4], red_v[4];
    float kss = simd_sum(k_acc * k_acc);
    if (lane == 0u) red_k[simd] = kss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_norm = metal::precise::sqrt(red_k[0] + red_k[1] + red_k[2] + red_k[3]);
    kv_out[((ulong)h * T + t) * 128u + d] = (half)(k_acc * min(k_thresh / (k_norm + 1e-6f), 1.0f));

    // 2. V static 4-tap conv + UnweightedRMSNorm
    float vv = v_raw[(ulong)t * 1024u + ch];
    float v_acc = vv;
    for (uint k = 0; k < 4u; k++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? v_raw[(ulong)idx * 1024u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
        v_acc += v * v_w[(ulong)k * 1024u + ch];
    }}
    v_acc *= INV_SQRT5;
    float vss = simd_sum(v_acc * v_acc);
    if (lane == 0u) red_v[simd] = vss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v_ir = metal::precise::rsqrt((red_v[0] + red_v[1] + red_v[2] + red_v[3]) * (1.0f / 128.0f) + 1e-6f);
    kv_out[v_off + ((ulong)h * T + t) * 128u + d] = (half)(v_acc * v_ir);

    // 3. Save new 3-step conv states
    if (t == 0u) {{
        for (uint j = 0; j < 3u; j++) {{
            const int idx = (int)T - 3 + (int)j;
            k_new_prev[(ulong)j * 1024u + ch] = (idx >= 0) ? k_raw[(ulong)idx * 1024u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
            v_new_prev[(ulong)j * 1024u + ch] = (idx >= 0) ? v_raw[(ulong)idx * 1024u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_kv_sconv4_norm_u2_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["kv_out", "k_new_prev", "v_new_prev"],
        source=src,
    )


def kv_sconv4_norm_fused(
    k_prev: mx.array,
    k_raw: mx.array,
    k_w: mx.array,
    v_prev: mx.array,
    v_raw: mx.array,
    v_w: mx.array,
    T: int,
    qk_thresh: float,
    tree_lag: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    ins = [k_prev.reshape(-1), k_raw.reshape(-1), k_w.reshape(-1), v_prev.reshape(-1), v_raw.reshape(-1), v_w.reshape(-1), _u32(T), _f32_arr(qk_thresh)]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_kv_sconv4_norm_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(128, 8 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(2, 8, T, 128), (1, 3, 1024), (1, 3, 1024)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
    )


@lru_cache(maxsize=4)
def _make_qkv_rel_prep_sliding_kernel(tree_mode: bool = False):
    # Single launch for ALL 40 sliding visits: Q+Rel clip AND K+V static 4-tap conv + norm -> unified kv_out[2, 8, T, 128]!
    lag_expr = "tree_lag[t * 4u + k]" if tree_mode else "((int)t + (int)k - 3)"
    in_names = ["y_qkv", "q_scale", "rel_scale", "k_prev", "k_w", "v_prev", "v_w", "meta", "cfg"] + (["tree_lag"] if tree_mode else [])
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint T = meta[0];
    const float qk_thresh = cfg[0], r_thresh = cfg[1];
    threadgroup float red[4], red_v[4];

    if (ht < 24u * T) {{
        const uint t = ht / 24u;
        const uint h = ht - t * 24u;
        const device float* row = y_qkv + (ulong)t * 8576u;
        const float qv = row[h * 128u + tid] * q_scale[h * 128u + tid];
        float ss = simd_sum(qv * qv);
        if (lane == 0u) red[simd] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        q_out[((ulong)t * 24u + h) * 128u + tid] = qv * min(qk_thresh / (q_norm + 1e-6f), 1.0f);

        if (tid < 16u) {{
            const float rv = row[5120u + h * 16u + tid] * rel_scale[h * 16u + tid];
            float rs = rv * rv;
            rs += simd_shuffle_xor(rs, 8u); rs += simd_shuffle_xor(rs, 4u); rs += simd_shuffle_xor(rs, 2u); rs += simd_shuffle_xor(rs, 1u);
            rel_out[((ulong)t * 24u + h) * 16u + tid] = rv * min(r_thresh / (metal::precise::sqrt(rs) + 1e-6f), 1.0f);
        }}
    }} else {{
        const uint ht2 = ht - 24u * T;
        const uint t = ht2 / 8u;
        const uint h = ht2 - t * 8u;
        const uint ch = h * 128u + tid;
        constexpr float INV_SQRT5 = 0.4472135954999579f;
        const ulong v_off = (ulong)8u * T * 128u;

        // K static 4-tap conv + L2Clip (k_raw sits at +3072 in y_qkv[t, 8576])
        float k_acc = y_qkv[(ulong)t * 8576u + 3072u + ch];
        for (uint k = 0; k < 4u; k++) {{
            const int idx = {lag_expr};
            const float v = (idx >= 0) ? y_qkv[(ulong)idx * 8576u + 3072u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
            k_acc += v * k_w[(ulong)k * 1024u + ch];
        }}
        k_acc *= INV_SQRT5;
        float kss = simd_sum(k_acc * k_acc);
        if (lane == 0u) red[simd] = kss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float k_norm = metal::precise::sqrt(red[0] + red[1] + red[2] + red[3]);
        kv_out[((ulong)h * T + t) * 128u + tid] = (half)(k_acc * min(qk_thresh / (k_norm + 1e-6f), 1.0f));

        // V static 4-tap conv + UnweightedRMSNorm (v_raw sits at +4096 in y_qkv[t, 8576])
        float v_acc = y_qkv[(ulong)t * 8576u + 4096u + ch];
        for (uint k = 0; k < 4u; k++) {{
            const int idx = {lag_expr};
            const float v = (idx >= 0) ? y_qkv[(ulong)idx * 8576u + 4096u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
            v_acc += v * v_w[(ulong)k * 1024u + ch];
        }}
        v_acc *= INV_SQRT5;
        float vss = simd_sum(v_acc * v_acc);
        if (lane == 0u) red_v[simd] = vss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v_ir = metal::precise::rsqrt((red_v[0] + red_v[1] + red_v[2] + red_v[3]) * (1.0f / 128.0f) + 1e-6f);
        kv_out[v_off + ((ulong)h * T + t) * 128u + tid] = (half)(v_acc * v_ir);

        if (t == 0u) {{
            for (uint j = 0; j < 3u; j++) {{
                const int idx = (int)T - 3 + (int)j;
                k_new_prev[(ulong)j * 1024u + ch] = (idx >= 0) ? y_qkv[(ulong)idx * 8576u + 3072u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
                v_new_prev[(ulong)j * 1024u + ch] = (idx >= 0) ? y_qkv[(ulong)idx * 8576u + 4096u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_qkv_rel_prep_sl_u2_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["q_out", "rel_out", "kv_out", "k_new_prev", "v_new_prev"],
        source=src,
    )


def qkv_rel_prep_sliding_fused(
    y_qkv: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    k_prev: mx.array,
    k_w: mx.array,
    v_prev: mx.array,
    v_w: mx.array,
    T: int,
    qk_thresh: float,
    rel_thresh: float,
    tree_lag: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    ins = [
        y_qkv.reshape(-1), q_scale.reshape(-1), rel_scale.reshape(-1),
        k_prev.reshape(-1), k_w.reshape(-1), v_prev.reshape(-1), v_w.reshape(-1),
        _u32(T), _f32_arr(qk_thresh, rel_thresh),
    ]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_qkv_rel_prep_sliding_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(128, 32 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 24, 128), (T, 24, 16), (2, 8, T, 128), (1, 3, 1024), (1, 3, 1024)],
        output_dtypes=[mx.float32, mx.float32, mx.float16, mx.float32, mx.float32],
    )


@lru_cache(maxsize=4)
def _make_kv_dyn_sconv4_norm_kernel(tree_mode: bool = False):
    # Single launch for ALL 8 global visits: dynamic weight proj + 4-tap conv + K L2Clip + V RMSNorm -> unified kv_out[2, 8, T, 128]!
    lag_expr = "tree_lag[t * 4u + (3u - lag)]" if tree_mode else "((int)t - (int)lag)"
    in_names = ["k_prev", "k_raw", "k_in", "k_st", "k_pr", "v_prev", "v_raw", "v_in", "v_st", "v_pr", "meta", "cfg"] + (["tree_lag"] if tree_mode else [])
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint t = ht / 8u;
    const uint h = ht - t * 8u;
    const uint d = thread_position_in_threadgroup.x; // 0..127
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint T = meta[0];
    const uint ch = h * 128u + d;
    const float k_thresh = cfg[0];
    constexpr float INV_3 = 0.3333333333333333f;
    const ulong v_off = (ulong)8u * T * 128u;

    // 1. Compute 4 dynamic tap weights for K and 4 for V via dot(in[t], proj[h*4 + lag])
    const device float2* kin2 = (const device float2*)(k_in + (ulong)t * 2304u);
    const device float2* vin2 = (const device float2*)(v_in + (ulong)t * 2304u);
    float2 ki_reg[9], vi_reg[9];
    #pragma unroll
    for (uint i = 0; i < 9u; i++) {{
        const uint idx = d + i * 128u;
        ki_reg[i] = kin2[idx];
        vi_reg[i] = vin2[idx];
    }}
    threadgroup float tg_dk[4][4], tg_dv[4][4];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        const device half2* kpw = (const device half2*)(k_pr + (ulong)(h * 4u + lag) * 2304u);
        const device half2* vpw = (const device half2*)(v_pr + (ulong)(h * 4u + lag) * 2304u);
        float kd = 0.0f, vd = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 9u; i++) {{
            const uint idx = d + i * 128u;
            kd += dot(ki_reg[i], float2(kpw[idx]));
            vd += dot(vi_reg[i], float2(vpw[idx]));
        }}
        kd = simd_sum(kd);
        vd = simd_sum(vd);
        if (lane == 0u) {{ tg_dk[lag][simd] = kd; tg_dv[lag][simd] = vd; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dk[4], dv[4];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        dk[lag] = tg_dk[lag][0] + tg_dk[lag][1] + tg_dk[lag][2] + tg_dk[lag][3];
        dv[lag] = tg_dv[lag][0] + tg_dv[lag][1] + tg_dv[lag][2] + tg_dv[lag][3];
    }}

    // 2. K dynamic 4-tap conv (lag 0 = newest t, lag 3 = oldest t-3) + L2Clip
    float k_acc = k_raw[(ulong)t * 1024u + ch];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? k_raw[(ulong)idx * 1024u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
        k_acc += v * (k_st[(ulong)lag * 1024u + ch] + dk[lag]);
    }}
    k_acc *= INV_3;
    threadgroup float red_k[4], red_v[4];
    float kss = simd_sum(k_acc * k_acc);
    if (lane == 0u) red_k[simd] = kss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_norm = metal::precise::sqrt(red_k[0] + red_k[1] + red_k[2] + red_k[3]);
    kv_out[((ulong)h * T + t) * 128u + d] = (half)(k_acc * min(k_thresh / (k_norm + 1e-6f), 1.0f));

    // 3. V dynamic 4-tap conv + UnweightedRMSNorm
    float v_acc = v_raw[(ulong)t * 1024u + ch];
    #pragma unroll
    for (uint lag = 0; lag < 4u; lag++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? v_raw[(ulong)idx * 1024u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
        v_acc += v * (v_st[(ulong)lag * 1024u + ch] + dv[lag]);
    }}
    v_acc *= INV_3;
    float vss = simd_sum(v_acc * v_acc);
    if (lane == 0u) red_v[simd] = vss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v_ir = metal::precise::rsqrt((red_v[0] + red_v[1] + red_v[2] + red_v[3]) * (1.0f / 128.0f) + 1e-6f);
    kv_out[v_off + ((ulong)h * T + t) * 128u + d] = (half)(v_acc * v_ir);

    // 4. Save new 3-step conv states
    if (t == 0u) {{
        for (uint j = 0; j < 3u; j++) {{
            const int idx = (int)T - 3 + (int)j;
            k_new_prev[(ulong)j * 1024u + ch] = (idx >= 0) ? k_raw[(ulong)idx * 1024u + ch] : k_prev[(ulong)(idx + 3) * 1024u + ch];
            v_new_prev[(ulong)j * 1024u + ch] = (idx >= 0) ? v_raw[(ulong)idx * 1024u + ch] : v_prev[(ulong)(idx + 3) * 1024u + ch];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_kv_dyn_sconv4_u2_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["kv_out", "k_new_prev", "v_new_prev"],
        source=src,
    )


def kv_dyn_sconv4_norm_fused(
    k_prev: mx.array,
    k_raw: mx.array,
    k_in: mx.array,
    k_st: mx.array,
    k_pr_f16: mx.array,
    v_prev: mx.array,
    v_raw: mx.array,
    v_in: mx.array,
    v_st: mx.array,
    v_pr_f16: mx.array,
    T: int,
    qk_thresh: float,
    tree_lag: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    ins = [
        k_prev.reshape(-1), k_raw.reshape(-1), k_in.reshape(-1), k_st.reshape(-1), k_pr_f16.reshape(-1),
        v_prev.reshape(-1), v_raw.reshape(-1), v_in.reshape(-1), v_st.reshape(-1), v_pr_f16.reshape(-1),
        _u32(T), _f32_arr(qk_thresh),
    ]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_kv_dyn_sconv4_norm_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(128, 8 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(2, 8, T, 128), (1, 3, 1024), (1, 3, 1024)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
    )


def _build_fp8_e4m3_lut_header() -> str:
    vals = []
    for c in range(256):
        if (c & 0x7F) == 0x7F:
            v = 0.0
        else:
            s = -1.0 if (c & 0x80) else 1.0
            e = (c >> 3) & 0xF
            m = c & 0x7
            v = s * ((m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7)))
        vals.append(f"half({v:.8e}f)")
    return (
        "constant half FP8_E4M3_LUT[256] = {"
        + ",".join(vals)
        + "};\n"
        + """
inline uchar float_to_fp8_e4m3(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24) & 0x80u;
    float ax = metal::fabs(x);
    if (!(ax < 448.0f)) {
        return (ax >= 448.0f) ? uchar(sign | 0x7Eu) : uchar(0u);
    }
    if (ax < 0.015625f) {
        uint q = uint(metal::rint(ax * 512.0f));
        return uchar(sign | q);
    }
    uint ua = as_type<uint>(ax);
    uint lsb = (ua >> 20) & 1u;
    uint rounded = ua + 0x7FFFFu + lsb;
    uint e = (rounded >> 23) - 120u;
    uint m = (rounded >> 20) & 0x7u;
    uint code = (e << 3) | m;
    if (code > 0x7Eu) code = 0x7Eu;
    return uchar(sign | code);
}
"""
    )


_FP8_E4M3_HEADER = _build_fp8_e4m3_lut_header()


@lru_cache(maxsize=1)
def _make_fp8_quantize_f16_kernel():
    src = """
    const uint idx = thread_position_in_grid.x;
    const uint n4 = meta[0];
    if (idx >= n4) return;
    const half4 v = *((const device half4*)(x) + idx);
    uchar4 o;
    o.x = float_to_fp8_e4m3(float(v.x));
    o.y = float_to_fp8_e4m3(float(v.y));
    o.z = float_to_fp8_e4m3(float(v.z));
    o.w = float_to_fp8_e4m3(float(v.w));
    *((device uchar4*)(out) + idx) = o;
    """
    return mx.fast.metal_kernel(
        name="ink_fp8_e4m3_quantize_f16",
        input_names=["x", "meta"],
        output_names=["out"],
        header=_FP8_E4M3_HEADER,
        source=src,
    )


_RHT128_MASKS_U32 = (0x3C620098, 0xDAF192B1, 0xF8CAA079, 0x447A5DC5)

_LM_KV_CONSTANTS: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    2: (
        (-1.5104176, -0.4527800, 0.4527800, 1.5104176),
        (-0.9815988, 0.0, 0.9815988),
    ),
    3: (
        (-2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457),
        (-1.7479275, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479275),
    ),
    4: (
        (
            -2.7325896, -2.0690172, -1.6180464, -1.2562312,
            -0.9423405, -0.6567591, -0.3880483, -0.1283950,
            0.1283950, 0.3880483, 0.6567591, 0.9423405,
            1.2562312, 1.6180464, 2.0690172, 2.7325896,
        ),
        (
            -2.4008034, -1.8435318, -1.4371388, -1.0992858,
            -0.7995498, -0.5224037, -0.2582217, 0.0,
            0.2582217, 0.5224037, 0.7995498, 1.0992858,
            1.4371388, 1.8435318, 2.4008034,
        ),
    ),
}

_H128_HEADER = f"""
inline float4 h128_vec(float4 v, uint lane) {{
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    float4 o;
    o = float4(simd_shuffle_xor(v.x, 1u), simd_shuffle_xor(v.y, 1u), simd_shuffle_xor(v.z, 1u), simd_shuffle_xor(v.w, 1u));
    v = (lane & 1u) ? (o - v) : (v + o);
    o = float4(simd_shuffle_xor(v.x, 2u), simd_shuffle_xor(v.y, 2u), simd_shuffle_xor(v.z, 2u), simd_shuffle_xor(v.w, 2u));
    v = (lane & 2u) ? (o - v) : (v + o);
    o = float4(simd_shuffle_xor(v.x, 4u), simd_shuffle_xor(v.y, 4u), simd_shuffle_xor(v.z, 4u), simd_shuffle_xor(v.w, 4u));
    v = (lane & 4u) ? (o - v) : (v + o);
    o = float4(simd_shuffle_xor(v.x, 8u), simd_shuffle_xor(v.y, 8u), simd_shuffle_xor(v.z, 8u), simd_shuffle_xor(v.w, 8u));
    v = (lane & 8u) ? (o - v) : (v + o);
    o = float4(simd_shuffle_xor(v.x, 16u), simd_shuffle_xor(v.y, 16u), simd_shuffle_xor(v.z, 16u), simd_shuffle_xor(v.w, 16u));
    v = (lane & 16u) ? (o - v) : (v + o);
    return v * 0.08838834764831845f;
}}

constant uint RHT128_MASK_X = 0x{_RHT128_MASKS_U32[0]:08x}u;
constant uint RHT128_MASK_Y = 0x{_RHT128_MASKS_U32[1]:08x}u;
constant uint RHT128_MASK_Z = 0x{_RHT128_MASKS_U32[2]:08x}u;
constant uint RHT128_MASK_W = 0x{_RHT128_MASKS_U32[3]:08x}u;

inline float4 rht128_sign_vec(uint lane) {{
    return float4(
        ((RHT128_MASK_X >> lane) & 1u) ? -1.0f : 1.0f,
        ((RHT128_MASK_Y >> lane) & 1u) ? -1.0f : 1.0f,
        ((RHT128_MASK_Z >> lane) & 1u) ? -1.0f : 1.0f,
        ((RHT128_MASK_W >> lane) & 1u) ? -1.0f : 1.0f
    );
}}

inline float4 rht128_vec(float4 v, uint lane) {{
    return h128_vec(v * rht128_sign_vec(lane), lane);
}}

inline float4 irht128_vec(float4 v, uint lane) {{
    return h128_vec(v, lane) * rht128_sign_vec(lane);
}}
"""


def _build_lm_kv_header() -> str:
    parts = [_H128_HEADER]
    for bits, (levels, mids) in _LM_KV_CONSTANTS.items():
        lv_s = ", ".join(f"{v:.7f}f" for v in levels)
        md_s = ", ".join(f"{v:.7f}f" for v in mids)
        parts.append(f"constant float LM{bits}_LUT[{1 << bits}] = {{{lv_s}}};")
        parts.append(f"constant float LM{bits}_MID[{(1 << bits) - 1}] = {{{md_s}}};")
    parts.append(
        """
inline uint lm_quant_b1(float val) {
    return uint(val >= 0.0f);
}

inline uint lm_quant_b2(float val) {
    return uint(val >= LM2_MID[0]) + uint(val >= LM2_MID[1]) + uint(val >= LM2_MID[2]);
}

inline uint lm_quant_b3(float val) {
    uint c = 0u;
    #pragma unroll
    for (uint i = 0u; i < 7u; i++) c += uint(val >= LM3_MID[i]);
    return c;
}

inline uint lm_quant_b4(float val) {
    uint c = 0u;
    #pragma unroll
    for (uint i = 0u; i < 15u; i++) c += uint(val >= LM4_MID[i]);
    return c;
}

inline float4 lm_deq4_f32_b1(const device uchar* row, uint lane, half sc) {
    const uchar p = row[lane >> 1];
    const uint b4 = (p >> ((lane & 1u) * 4u)) & 0xFu;
    const float sf = float(sc);
    return float4((b4 & 1u) ? sf : -sf, (b4 & 2u) ? sf : -sf, (b4 & 4u) ? sf : -sf, (b4 & 8u) ? sf : -sf);
}

inline float4 lm_deq4_f32_b2(const device uchar* row, uint lane, half sc) {
    const uchar p = row[lane];
    const float sf = float(sc);
    return float4(LM2_LUT[p & 3u], LM2_LUT[(p >> 2) & 3u], LM2_LUT[(p >> 4) & 3u], LM2_LUT[p >> 6]) * sf;
}

inline float4 lm_deq4_f32_b3(const device uchar* row, uint lane, half sc) {
    const uint off = (lane * 3u) >> 1;
    const uint w12 = (uint(row[off]) | (uint(row[off + 1u]) << 8)) >> ((lane & 1u) * 4u);
    const float sf = float(sc);
    return float4(LM3_LUT[w12 & 7u], LM3_LUT[(w12 >> 3) & 7u], LM3_LUT[(w12 >> 6) & 7u], LM3_LUT[(w12 >> 9) & 7u]) * sf;
}

inline float4 lm_deq4_f32_b4(const device uchar* row, uint lane, half sc) {
    const uchar2 p = *((const device uchar2*)(row) + lane);
    const float sf = float(sc);
    return float4(LM4_LUT[p.x & 0xFu], LM4_LUT[p.x >> 4], LM4_LUT[p.y & 0xFu], LM4_LUT[p.y >> 4]) * sf;
}

inline half4 lm_deq4_b1(const device uchar* row, uint lane, half sc) { return half4(lm_deq4_f32_b1(row, lane, sc)); }
inline half4 lm_deq4_b2(const device uchar* row, uint lane, half sc) { return half4(lm_deq4_f32_b2(row, lane, sc)); }
inline half4 lm_deq4_b3(const device uchar* row, uint lane, half sc) { return half4(lm_deq4_f32_b3(row, lane, sc)); }
inline half4 lm_deq4_b4(const device uchar* row, uint lane, half sc) { return half4(lm_deq4_f32_b4(row, lane, sc)); }
"""
    )
    return "\n".join(parts)


_LM_KV_HEADER = _build_lm_kv_header()


@lru_cache(maxsize=2)
def _make_rht128_rows_f32_kernel(inv: bool = False):
    fn = "irht128_vec" if inv else "rht128_vec"
    src = f"""
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const float4 v = *((const device float4*)(x + (ulong)row * 128u) + lane);
    *((device float4*)(out + (ulong)row * 128u) + lane) = {fn}(v, lane);
    """
    return mx.fast.metal_kernel(
        name=f"ink_{'irht128' if inv else 'rht128'}_rows_f32",
        input_names=["x"],
        output_names=["out"],
        header=_H128_HEADER,
        source=src,
    )


def rht128_rows_f32(x: mx.array) -> mx.array:
    xc = mx.contiguous(x.astype(mx.float32))
    assert xc.shape[-1] == 128
    n_rows = xc.size // 128
    if n_rows == 0:
        return xc
    return _make_rht128_rows_f32_kernel(inv=False)(
        inputs=[xc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[xc.shape],
        output_dtypes=[mx.float32],
    )[0]


def irht128_rows_f32(x: mx.array) -> mx.array:
    xc = mx.contiguous(x.astype(mx.float32))
    assert xc.shape[-1] == 128
    n_rows = xc.size // 128
    if n_rows == 0:
        return xc
    return _make_rht128_rows_f32_kernel(inv=True)(
        inputs=[xc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[xc.shape],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=4)
def _make_kv_rht128_lm_quantize_kernel(bits: int):
    assert bits in (1, 2, 3, 4)
    if bits == 4:
        sc_src = "const half sc = half(max(metal::precise::sqrt(simd_sum(dot(hv, hv)) * (1.0f / 128.0f)), 1e-6f));"
        pack_src = "*((device uchar2*)(q_out + (ulong)row * 64u) + lane) = uchar2(uchar(c0 | (c1 << 4)), uchar(c2 | (c3 << 4)));"
    elif bits == 3:
        sc_src = "const half sc = half(max(metal::precise::sqrt(simd_sum(dot(hv, hv)) * (1.0f / 128.0f)), 1e-6f));"
        pack_src = """
    const uint p12 = c0 | (c1 << 3) | (c2 << 6) | (c3 << 9);
    const uint p_next = simd_shuffle_down(p12, 1u);
    const uint r = lane & 3u;
    if (r < 3u) {
        const uint g = lane >> 2;
        device ushort* u16 = (device ushort*)(q_out + (ulong)row * 48u) + g * 3u;
        if (r == 0u) u16[0] = ushort(p12 | ((p_next & 0xFu) << 12));
        else if (r == 1u) u16[1] = ushort((p12 >> 4) | ((p_next & 0xFFu) << 8));
        else u16[2] = ushort((p12 >> 8) | ((p_next & 0xFFFu) << 4));
    }
"""
    elif bits == 2:
        sc_src = "const half sc = half(max(metal::precise::sqrt(simd_sum(dot(hv, hv)) * (1.0f / 128.0f)), 1e-6f));"
        pack_src = "q_out[(ulong)row * 32u + lane] = uchar(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));"
    else:
        sc_src = "const half sc = half(max(simd_sum(fabs(hv.x) + fabs(hv.y) + fabs(hv.z) + fabs(hv.w)) * (1.0f / 128.0f), 1e-6f));"
        pack_src = """
    const uint b4 = c0 | (c1 << 1) | (c2 << 2) | (c3 << 3);
    const uint b_next = simd_shuffle_down(b4, 1u);
    if ((lane & 1u) == 0u) {
        q_out[(ulong)row * 16u + (lane >> 1)] = uchar(b4 | (b_next << 4));
    }
"""
    src = f"""
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const float4 v = float4(*((const device half4*)(x + (ulong)row * 128u) + lane));
    const float4 hv = rht128_vec(v, lane);
    {sc_src}
    if (lane == 0u) sc_out[row] = sc;
    const float4 z = hv / float(sc);
    const uint c0 = lm_quant_b{bits}(z.x);
    const uint c1 = lm_quant_b{bits}(z.y);
    const uint c2 = lm_quant_b{bits}(z.z);
    const uint c3 = lm_quant_b{bits}(z.w);
    {pack_src}
    """
    return mx.fast.metal_kernel(
        name=f"ink_kv_rht128_lm{bits}_quantize",
        input_names=["x"],
        output_names=["q_out", "sc_out"],
        header=_LM_KV_HEADER,
        source=src,
    )


@lru_cache(maxsize=4)
def _make_kv_rht128_lm_dequantize_kernel(bits: int):
    assert bits in (1, 2, 3, 4)
    row_bytes = 16 * bits
    src = f"""
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const float4 hv = lm_deq4_f32_b{bits}(codes + (ulong)row * {row_bytes}u, lane, scales[row]);
    const float4 xv = irht128_vec(hv, lane);
    *((device half4*)(out + (ulong)row * 128u) + lane) = half4(xv);
    """
    return mx.fast.metal_kernel(
        name=f"ink_kv_rht128_lm{bits}_dequantize",
        input_names=["codes", "scales"],
        output_names=["out"],
        header=_LM_KV_HEADER,
        source=src,
    )


def kv_rht128_lm_quantize(x_f16: mx.array, bits: int) -> tuple[mx.array, mx.array]:
    if bits not in (1, 2, 3, 4):
        raise ValueError(f"LM KV bits must be 1, 2, 3, or 4, got {bits!r}")
    xc = mx.contiguous(x_f16.astype(mx.float16))
    assert xc.shape[-1] == 128
    prefix = xc.shape[:-1]
    row_bytes = 16 * bits
    n_rows = xc.size // 128
    if n_rows == 0:
        return mx.zeros((*prefix, row_bytes), dtype=mx.uint8), mx.zeros((*prefix, 1), dtype=mx.float16)
    return _make_kv_rht128_lm_quantize_kernel(bits)(
        inputs=[xc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*prefix, row_bytes), (*prefix, 1)],
        output_dtypes=[mx.uint8, mx.float16],
    )


def kv_rht128_lm_dequantize(codes: mx.array, scales: mx.array, bits: int) -> mx.array:
    if bits not in (1, 2, 3, 4):
        raise ValueError(f"LM KV bits must be 1, 2, 3, or 4, got {bits!r}")
    row_bytes = 16 * bits
    cc = mx.contiguous(codes.astype(mx.uint8))
    sc = mx.contiguous(scales.astype(mx.float16))
    assert cc.shape[-1] == row_bytes
    assert sc.shape == (*cc.shape[:-1], 1)
    prefix = cc.shape[:-1]
    n_rows = cc.size // row_bytes
    if n_rows == 0:
        return mx.zeros((*prefix, 128), dtype=mx.float16)
    return _make_kv_rht128_lm_dequantize_kernel(bits)(
        inputs=[cc.reshape(-1), sc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*prefix, 128)],
        output_dtypes=[mx.float16],
    )[0]


@lru_cache(maxsize=1)
def _make_h128_rows_f32_kernel():
    src = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const float4 v = *((const device float4*)(x + (ulong)row * 128u) + lane);
    *((device float4*)(out + (ulong)row * 128u) + lane) = h128_vec(v, lane);
    """
    return mx.fast.metal_kernel(
        name="ink_h128_rows_f32",
        input_names=["x"],
        output_names=["out"],
        header=_H128_HEADER,
        source=src,
    )


def h128_rows_f32(x: mx.array) -> mx.array:
    xc = mx.contiguous(x.astype(mx.float32))
    assert xc.shape[-1] == 128
    n_rows = xc.size // 128
    return _make_h128_rows_f32_kernel()(
        inputs=[xc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[xc.shape],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=1)
def _make_kv_h128_q4_quantize_kernel():
    src = """
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const float4 v = float4(*((const device half4*)(x + (ulong)row * 128u) + lane));
    const float4 hv = h128_vec(v, lane);
    float am = max(max(fabs(hv.x), fabs(hv.y)), max(fabs(hv.z), fabs(hv.w)));
    am = max(am, simd_shuffle_xor(am, 1u));
    am = max(am, simd_shuffle_xor(am, 2u));
    am = max(am, simd_shuffle_xor(am, 4u));
    const half sc_h = half(max(am * (1.0f / 7.0f), 1e-6f));
    const float inv_sc = 1.0f / float(sc_h);
    const int q0 = clamp(int(metal::rint(hv.x * inv_sc)), -7, 7) + 8;
    const int q1 = clamp(int(metal::rint(hv.y * inv_sc)), -7, 7) + 8;
    const int q2 = clamp(int(metal::rint(hv.z * inv_sc)), -7, 7) + 8;
    const int q3 = clamp(int(metal::rint(hv.w * inv_sc)), -7, 7) + 8;
    *((device uchar2*)(q_out + (ulong)row * 64u) + lane) = uchar2(uchar(q0 | (q1 << 4)), uchar(q2 | (q3 << 4)));
    if ((lane & 7u) == 0u) {
        sc_out[(ulong)row * 4u + (lane >> 3)] = sc_h;
    }
    """
    return mx.fast.metal_kernel(
        name="ink_kv_h128_q4_quantize",
        input_names=["x"],
        output_names=["q_out", "sc_out"],
        header=_H128_HEADER,
        source=src,
    )


def kv_h128_q4_quantize(kv_f16: mx.array) -> tuple[mx.array, mx.array]:
    xc = mx.contiguous(kv_f16.astype(mx.float16))
    assert xc.shape[-1] == 128
    n_rows = xc.size // 128
    prefix = xc.shape[:-1]
    return _make_kv_h128_q4_quantize_kernel()(
        inputs=[xc.reshape(-1)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*prefix, 64), (*prefix, 4)],
        output_dtypes=[mx.uint8, mx.float16],
    )


def fp8_e4m3_quantize_f16_to_u8(x: mx.array) -> mx.array:
    xc = mx.contiguous(x.astype(mx.float16))
    n = xc.size
    assert n % 4 == 0, f"expected size divisible by 4, got {n}"
    n4 = n // 4
    return _make_fp8_quantize_f16_kernel()(
        inputs=[xc.reshape(-1), _u32(n4)],
        grid=(((n4 + 127) // 128) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[xc.shape],
        output_dtypes=[mx.uint8],
    )[0]


@lru_cache(maxsize=8)
def _make_gqa_relpos_sdpa_kernel(tree_mode: bool = False, kv_fp8: bool = False):
    # Fuses sink_proj directly inside SDPA threadgroup; reads unified KV[2, 8, kv_cap, 128] + optional tree mask/depth!
    in_names = ["q", "KV", "rel_st", "rel_proj_t", "q_in", "sink_w", "meta"] + (["tree_depth", "tree_mask"] if tree_mode else [])
    if tree_mode:
        qpos_decl = "const uint q_pos = meta[3] + tree_depth[t]; const uint kv_base = kv_len - T; const uint my_mask = tree_mask[t];"
        jhi_decl = "const uint j_hi = kv_len;"
        dist_block = """
        uint dist;
        if (j >= kv_base) {
            const uint u = j - kv_base;
            if (((my_mask >> u) & 1u) == 0u) continue;
            dist = tree_depth[t] - tree_depth[u];
        } else {
            dist = q_pos - (kv_start + j);
        }
        """
    else:
        qpos_decl = "const uint q_pos = meta[3] + t;"
        jhi_decl = "const uint j_hi = min(kv_len, (q_pos >= kv_start) ? (q_pos - kv_start + 1u) : 0u);"
        dist_block = "const uint dist = q_pos - (kv_start + j);"

    kv_t = "uchar" if kv_fp8 else "half"
    k_read = (
        "const uchar4 ku = *((const device uchar4*)(Kp + (ulong)j * 128u) + lane); "
        "const float4 kf = float4(half4(FP8_E4M3_LUT[ku.x], FP8_E4M3_LUT[ku.y], FP8_E4M3_LUT[ku.z], FP8_E4M3_LUT[ku.w]));"
        if kv_fp8
        else "const device half4* kp = (const device half4*)(Kp + (ulong)j * 128u); const float4 kf = float4(kp[lane]);"
    )
    v_read = (
        "const uchar4 vu = *((const device uchar4*)(Vp + (ulong)j * 128u) + lane); "
        "const float4 vf = float4(half4(FP8_E4M3_LUT[vu.x], FP8_E4M3_LUT[vu.y], FP8_E4M3_LUT[vu.z], FP8_E4M3_LUT[vu.w]));"
        if kv_fp8
        else "const device half4* vp = (const device half4*)(Vp + (ulong)j * 128u); const float4 vf = float4(vp[lane]);"
    )
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint t = ht / 24u;
    const uint h = ht - t * 24u;
    const uint kvh = h / 3u;
    const uint simd = simdgroup_index_in_threadgroup; // 0..3
    const uint lane = thread_index_in_simdgroup;      // 0..31 -> 4 dims each
    const uint tid = simd * 32u + lane;               // 0..127

    const uint T = meta[0];
    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    {qpos_decl}
    const uint kv_cap = meta[4];
    const uint is_sliding = meta[5];

    // Inline sink logit dot(q_in[t, 2304], sink_w_f16[h, 2304]): 128 threads x 9 float2 = 2304!
    const device float2* qin2 = (const device float2*)(q_in + (ulong)t * 2304u);
    const device half2* sw2 = (const device half2*)(sink_w + (ulong)h * 2304u);
    float sk_part = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 9u; i++) {{
        const uint idx = tid + i * 128u;
        sk_part += dot(qin2[idx], float2(sw2[idx]));
    }}
    sk_part = simd_sum(sk_part);

    const device float4* qp = (const device float4*)(q + ((ulong)t * 24u + h) * 128u);
    const float4 qv = qp[lane] * (1.0f / 11.313708498984761f);

    const device float4* rsp = (const device float4*)(rel_st + ((ulong)t * 24u + h) * 16u);
    const float4 rs0 = rsp[0], rs1 = rsp[1], rs2 = rsp[2], rs3 = rsp[3];

    const device {kv_t}* Kp = KV + (ulong)kvh * kv_cap * 128u;
    const device {kv_t}* Vp = KV + (ulong)(8u + kvh) * kv_cap * 128u;

    const int min_pos = is_sliding ? ((int)q_pos - 1023) : 0;
    const uint j_lo = (min_pos > (int)kv_start) ? (uint)(min_pos - (int)kv_start) : 0u;
    {jhi_decl}

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 acc = float4(0.0f);

    for (uint j = j_lo + simd; j < j_hi; j += 4u) {{
        {dist_block}
        {k_read}
        float score = simd_sum(dot(qv, kf));
        if (dist < 1024u) {{
            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
            score += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
        }}
        const float m_new = max(m_loc, score);
        const float alpha = metal::precise::exp(m_loc - m_new);
        const float p = metal::precise::exp(score - m_new);
        l_loc = l_loc * alpha + p;
        {v_read}
        acc = acc * alpha + p * vf;
        m_loc = m_new;
    }}

    threadgroup float tg_m[4], tg_l[4], tg_sk[4];
    threadgroup float4 tg_a[4][32];
    if (lane == 0u) {{ tg_m[simd] = m_loc; tg_l[simd] = l_loc; tg_sk[simd] = sk_part; }}
    tg_a[simd][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {{
        const float sk = tg_sk[0] + tg_sk[1] + tg_sk[2] + tg_sk[3];
        float m_all = sk;
        for (uint s = 0; s < 4u; s++) m_all = max(m_all, tg_m[s]);
        float l_all = metal::precise::exp(sk - m_all);
        float4 a_all = float4(0.0f);
        for (uint s = 0; s < 4u; s++) {{
            const float scale = metal::precise::exp(tg_m[s] - m_all);
            l_all += tg_l[s] * scale;
            a_all += tg_a[s][lane] * scale;
        }}
        device float4* op = (device float4*)(out + ((ulong)t * 24u + h) * 128u);
        op[lane] = a_all * (1.0f / l_all);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_relpos_sdpa_u2_tr{int(tree_mode)}_fp8{int(kv_fp8)}",
        input_names=in_names,
        output_names=["out"],
        header=_FP8_E4M3_HEADER if kv_fp8 else "",
        source=src,
    )


def _build_gqa_relpos_flash_sdpa_kernel(
    *,
    name: str,
    in_names: list[str],
    extra_header: str,
    kv_decls: str,
    load_k4: str,
    load_v4: str,
):
    """Tiled `simdgroup_half8x8` FlashAttention-2 (`BQ=32, BK=64, SG=4`, `exp2`, O(1) memory) for prefill."""
    header = (
        """
    #include <metal_simdgroup_matrix>
    #define ELEMS_H2 reinterpret_cast<thread half2&>
    #define ELEMS_F2 reinterpret_cast<thread float2&>
    """
        + extra_header
    )
    src = """
    const uint bh = threadgroup_position_in_grid.y;
    const uint n_qblocks = meta[6];
    const uint h = bh / n_qblocks;
    const uint qb = bh - h * n_qblocks;
    const uint q0 = qb * 32u;
    const uint kvh = h / 3u;

    const uint simd = simdgroup_index_in_threadgroup; // 0..3
    const uint lane = thread_index_in_simdgroup;      // 0..31
    const uint tid = simd * 32u + lane;               // 0..127

    const uint T = meta[0];
    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    const uint q_pos0 = meta[3];
    const uint kv_cap = meta[4];
    const uint is_sliding = meta[5];

    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane / 2u) % 4u);
    const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint q_t = q0 + simd * 8u + fm;
    const uint q_pos = q_pos0 + q_t;

    threadgroup half tg_kv[64 * 136];
    threadgroup half tg_rp[96 * 16];

    // Pre-scale Q by LOG2E / sqrt(128) for 1-cycle hardware SFU exp2()
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float Q_SCALE = LOG2E / 11.313708498984761f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        const uint idx = tid + i * 128u;
        const uint qt_l = idx >> 5, d4 = idx & 31u;
        half4 qh = half4(0.0h);
        if (q0 + qt_l < T) {
            const float4 qf = *(const device float4*)(q + ((ulong)(q0 + qt_l) * 24u + h) * 128u + d4 * 4u);
            qh = half4(qf * Q_SCALE);
        }
        *(threadgroup half4*)(tg_kv + qt_l * 136u + d4 * 4u) = qh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 Qm[16];
    #pragma unroll
    for (uint d8 = 0; d8 < 16u; d8++) {
        simdgroup_load(Qm[d8], tg_kv + (simd * 8u) * 136u + d8 * 8u, 136u, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 rs0 = float4(0.0f), rs1 = float4(0.0f), rs2 = float4(0.0f), rs3 = float4(0.0f);
    float m_row = -1e20f;
    float l_row = 0.0f;
    if (q_t < T) {
        const device float4* rsp = (const device float4*)(rel_st + ((ulong)q_t * 24u + h) * 16u);
        rs0 = rsp[0] * LOG2E; rs1 = rsp[1] * LOG2E; rs2 = rsp[2] * LOG2E; rs3 = rsp[3] * LOG2E;
        const float sk = sinks[(ulong)q_t * 24u + h] * LOG2E;
        m_row = sk;
        l_row = 1.0f;
    }

    simdgroup_float8x8 O[16];
    #pragma unroll
    for (uint d8 = 0; d8 < 16u; d8++) O[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    __KV_DECLS__

    const uint q_pos_min = q_pos0 + q0;
    const uint q_pos_max = q_pos0 + min(q0 + 31u, T - 1u);
    const int min_pos = is_sliding ? ((int)q_pos_min - 1023) : 0;
    const uint k_lo = (min_pos > (int)kv_start) ? (uint)(min_pos - (int)kv_start) : 0u;
    const uint k_hi = min(kv_len, (q_pos_max >= kv_start) ? (q_pos_max - kv_start + 1u) : 0u);

    for (uint k0 = k_lo; k0 < k_hi; k0 += 64u) {
        #pragma unroll
        for (uint i = 0; i < 16u; i++) {
            const uint idx = tid + i * 128u;
            const uint kt_l = idx >> 5, d4 = idx & 31u;
            const uint kj = k0 + kt_l;
            __LOAD_K4__
        }

        const int d_min = (int)q_pos_min - (int)(kv_start + k0 + 63u);
        const bool need_rel = (d_min < 1024) && ((d_min + 95) >= 0);
        if (need_rel) {
            #pragma unroll
            for (uint i = 0; i < 3u; i++) {
                const uint idx = tid + i * 128u;
                const uint row = idx >> 2, c4 = idx & 3u;
                const int d = d_min + (int)row;
                *(threadgroup half4*)(tg_rp + row * 16u + c4 * 4u) = (d >= 0 && d < 1024) ? *(const device half4*)(rel_proj_t + (ulong)d * 16u + c4 * 4u) : half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[8];
        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) S[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d8 = 0; d8 < 16u; d8++) {
            #pragma unroll
            for (uint kb = 0; kb < 8u; kb++) {
                simdgroup_half8x8 Km;
                simdgroup_load(Km, tg_kv + (kb * 8u) * 136u + d8 * 8u, 136u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[kb], Qm[d8], Km, S[kb]);
            }
        }

        const bool full_valid = (q0 + 32u <= T) && (k0 + 64u <= k_hi) && (d_min >= 0) && (!is_sliding || ((int)q_pos_max - (int)(kv_start + k0) < 1024));
        const bool all_rel = full_valid && ((int)q_pos_max - (int)(kv_start + k0) < 1024);

        float m_tile = -1e30f;
        float2 sv[8];
        if (all_rel) {
            #pragma unroll
            for (uint kb = 0; kb < 8u; kb++) {
                float2 s2 = ELEMS_F2(S[kb].thread_elements());
                const uint da = (uint)((int)q_pos - (int)(kv_start + k0 + kb * 8u + fn) - d_min);
                const threadgroup half4* rpa = (const threadgroup half4*)(tg_rp + da * 16u);
                const threadgroup half4* rpb = (const threadgroup half4*)(tg_rp + (da - 1u) * 16u);
                s2.x += dot(rs0, float4(rpa[0])) + dot(rs1, float4(rpa[1])) + dot(rs2, float4(rpa[2])) + dot(rs3, float4(rpa[3]));
                s2.y += dot(rs0, float4(rpb[0])) + dot(rs1, float4(rpb[1])) + dot(rs2, float4(rpb[2])) + dot(rs3, float4(rpb[3]));
                sv[kb] = s2;
                m_tile = max(m_tile, max(s2.x, s2.y));
            }
        } else {
            #pragma unroll
            for (uint kb = 0; kb < 8u; kb++) {
                float2 s2 = ELEMS_F2(S[kb].thread_elements());
                const uint k_a = k0 + kb * 8u + fn, k_b = k_a + 1u;
                const int da = (int)q_pos - (int)(kv_start + k_a), db = da - 1;
                if ((q_t < T) && (k_a < k_hi) && (da >= 0) && (!is_sliding || da < 1024)) {
                    if (need_rel && da < 1024) {
                        const threadgroup half4* rp = (const threadgroup half4*)(tg_rp + (uint)(da - d_min) * 16u);
                        s2.x += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
                    }
                } else s2.x = -1e30f;
                if ((q_t < T) && (k_b < k_hi) && (db >= 0) && (!is_sliding || db < 1024)) {
                    if (need_rel && db < 1024) {
                        const threadgroup half4* rp = (const threadgroup half4*)(tg_rp + (uint)(db - d_min) * 16u);
                        s2.y += dot(rs0, float4(rp[0])) + dot(rs1, float4(rp[1])) + dot(rs2, float4(rp[2])) + dot(rs3, float4(rp[3]));
                    }
                } else s2.y = -1e30f;
                sv[kb] = s2;
                m_tile = max(m_tile, max(s2.x, s2.y));
            }
        }
        m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
        m_tile = max(m_tile, simd_shuffle_xor(m_tile, 8u));

        const float m_new = max(m_row, m_tile);
        const float alpha = exp2(m_row - m_new);
        l_row *= alpha;
        #pragma unroll
        for (uint d8 = 0; d8 < 16u; d8++) ELEMS_F2(O[d8].thread_elements()) *= alpha;

        float l_tile = 0.0f;
        simdgroup_half8x8 Pm[8];
        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) {
            const float px = (sv[kb].x > -1e20f) ? exp2(sv[kb].x - m_new) : 0.0f;
            const float py = (sv[kb].y > -1e20f) ? exp2(sv[kb].y - m_new) : 0.0f;
            l_tile += px + py;
            ELEMS_H2(Pm[kb].thread_elements()) = half2((half)px, (half)py);
        }
        l_tile += simd_shuffle_xor(l_tile, 1u);
        l_tile += simd_shuffle_xor(l_tile, 8u);
        l_row += l_tile;
        m_row = m_new;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16u; i++) {
            const uint idx = tid + i * 128u;
            const uint kt_l = idx >> 5, d4 = idx & 31u;
            const uint kj = k0 + kt_l;
            __LOAD_V4__
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kb = 0; kb < 8u; kb++) {
            #pragma unroll
            for (uint d8 = 0; d8 < 16u; d8++) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, tg_kv + (kb * 8u) * 136u + d8 * 8u, 136u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(O[d8], Pm[kb], Vm, O[d8]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_t < T) {
        const float inv_l = 1.0f / l_row;
        device float* op = out + ((ulong)q_t * 24u + h) * 128u;
        #pragma unroll
        for (uint d8 = 0; d8 < 16u; d8++) {
            const float2 ov = ELEMS_F2(O[d8].thread_elements()) * inv_l;
            op[d8 * 8u + fn] = ov.x;
            op[d8 * 8u + fn + 1u] = ov.y;
        }
    }
    """
    src = src.replace("__KV_DECLS__", kv_decls).replace("__LOAD_K4__", load_k4).replace("__LOAD_V4__", load_v4)
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["out"],
        header=header,
        source=src,
    )


@lru_cache(maxsize=6)
def _make_gqa_relpos_flash_sdpa_kernel(kv_fp8: bool = False, kv_q4: bool = False):
    """Tiled `simdgroup_half8x8` FlashAttention-2 (`BQ=32, BK=64, SG=4`, `exp2`, O(1) memory) for prefill."""
    assert not (kv_fp8 and kv_q4)
    in_names = ["q", "KV"] + (["KV_sc"] if kv_q4 else []) + ["rel_st", "rel_proj_t", "sinks", "meta"]
    kv_t = "uchar" if (kv_fp8 or kv_q4) else "half"
    kv_stride = 64 if kv_q4 else 128
    kv_decls = (
        f"const device {kv_t}* Kp = KV + (ulong)kvh * kv_cap * {kv_stride}u;\n"
        f"    const device {kv_t}* Vp = KV + (ulong)(8u + kvh) * kv_cap * {kv_stride}u;"
    )
    if kv_q4:
        kv_decls += (
            "\n    const device half* Ksp = KV_sc + (ulong)kvh * kv_cap * 4u;"
            "\n    const device half* Vsp = KV_sc + (ulong)(8u + kvh) * kv_cap * 4u;"
        )
        load_k4 = "{ half4 hk = half4(0.0h); if (kj < k_hi) { const uchar2 p = *(const device uchar2*)(Kp + (ulong)kj * 64u + d4 * 2u); const half sc = Ksp[(ulong)kj * 4u + (d4 >> 3)]; hk = half4(half(int(p.x & 0xFu) - 8) * sc, half(int(p.x >> 4) - 8) * sc, half(int(p.y & 0xFu) - 8) * sc, half(int(p.y >> 4) - 8) * sc); } *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hk; }"
        load_v4 = "{ half4 hv = half4(0.0h); if (kj < k_hi) { const uchar2 p = *(const device uchar2*)(Vp + (ulong)kj * 64u + d4 * 2u); const half sc = Vsp[(ulong)kj * 4u + (d4 >> 3)]; hv = half4(half(int(p.x & 0xFu) - 8) * sc, half(int(p.x >> 4) - 8) * sc, half(int(p.y & 0xFu) - 8) * sc, half(int(p.y >> 4) - 8) * sc); } *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hv; }"
    elif kv_fp8:
        load_k4 = "{ half4 hk = half4(0.0h); if (kj < k_hi) { const uchar4 u = *(const device uchar4*)(Kp + (ulong)kj * 128u + d4 * 4u); hk = half4(FP8_E4M3_LUT[u.x], FP8_E4M3_LUT[u.y], FP8_E4M3_LUT[u.z], FP8_E4M3_LUT[u.w]); } *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hk; }"
        load_v4 = "{ half4 hv = half4(0.0h); if (kj < k_hi) { const uchar4 u = *(const device uchar4*)(Vp + (ulong)kj * 128u + d4 * 4u); hv = half4(FP8_E4M3_LUT[u.x], FP8_E4M3_LUT[u.y], FP8_E4M3_LUT[u.z], FP8_E4M3_LUT[u.w]); } *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = hv; }"
    else:
        load_k4 = "*(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = (kj < k_hi) ? *(const device half4*)(Kp + (ulong)kj * 128u + d4 * 4u) : half4(0.0h);"
        load_v4 = "*(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = (kj < k_hi) ? *(const device half4*)(Vp + (ulong)kj * 128u + d4 * 4u) : half4(0.0h);"
    return _build_gqa_relpos_flash_sdpa_kernel(
        name=f"ink_gqa_relpos_flash_sdpa_bk64_fp8{int(kv_fp8)}_q4{int(kv_q4)}",
        in_names=in_names,
        extra_header=_FP8_E4M3_HEADER if kv_fp8 else "",
        kv_decls=kv_decls,
        load_k4=load_k4,
        load_v4=load_v4,
    )


@lru_cache(maxsize=24)
def _make_gqa_relpos_flash_sdpa_lm_kernel(k_bits: int, v_bits: int):
    """FlashAttention-2 prefill kernel for asymmetric RHT-128 Lloyd-Max K/V buffers."""
    assert k_bits in (1, 2, 3, 4) and v_bits in (1, 2, 3, 4)
    k_bytes = 16 * k_bits
    v_bytes = 16 * v_bits
    kv_decls = (
        f"const device uchar* Kp = K_buf + (ulong)kvh * kv_cap * {k_bytes}u;\n"
        f"    const device half* Ksp = K_sc + (ulong)kvh * kv_cap;\n"
        f"    const device uchar* Vp = V_buf + (ulong)kvh * kv_cap * {v_bytes}u;\n"
        f"    const device half* Vsp = V_sc + (ulong)kvh * kv_cap;"
    )
    load_k4 = f"{{ *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = (kj < k_hi) ? lm_deq4_b{k_bits}(Kp + (ulong)kj * {k_bytes}u, d4, Ksp[kj]) : half4(0.0h); }}"
    load_v4 = f"{{ *(threadgroup half4*)(tg_kv + kt_l * 136u + d4 * 4u) = (kj < k_hi) ? lm_deq4_b{v_bits}(Vp + (ulong)kj * {v_bytes}u, d4, Vsp[kj]) : half4(0.0h); }}"
    return _build_gqa_relpos_flash_sdpa_kernel(
        name=f"ink_gqa_relpos_flash_sdpa_bk64_lm_k{k_bits}_v{v_bits}",
        in_names=["q", "K_buf", "K_sc", "V_buf", "V_sc", "rel_st", "rel_proj_t", "sinks", "meta"],
        extra_header=_LM_KV_HEADER,
        kv_decls=kv_decls,
        load_k4=load_k4,
        load_v4=load_v4,
    )


def _build_gqa_fused_sdpa_kernel(
    *,
    name: str,
    in_names: list[str],
    header: str,
    kv_decls: str,
    load_kv_expr,
    q_rot: str,
    q_rot_k: str,
    unrot_expr: str,
    tree_mode: bool = False,
    t_cap: int = 4,
    split_k: bool = False,
):
    assert t_cap in (1, 4, 8)
    out_names = ["part_m", "part_l", "part_o"] if split_k else ["out"]

    if t_cap == 1:
        if split_k:
            sink_merge = """
    if (simd == 0u) {
        for (uint g = 0u; g < 3u; g++) {
            float m_all = -1e30f;
            for (uint s = 0u; s < 4u; s++) m_all = max(m_all, tg_m[s][g]);
            float l_all = 0.0f;
            float4 a_all = float4(0.0f);
            if (m_all > -1e20f) {
                for (uint s = 0u; s < 4u; s++) {
                    if (tg_l[s][g] > 0.0f) {
                        const float sc = exp2(tg_m[s][g] - m_all);
                        l_all += tg_l[s][g] * sc;
                        a_all += tg_a[s][g][lane] * sc;
                    }
                }
            }
            const uint h = kvh * 3u + g;
            if (lane == 0u) {
                part_m[(ulong)split_id * 24u + h] = m_all;
                part_l[(ulong)split_id * 24u + h] = l_all;
            }
            *((device float4*)(part_o + ((ulong)split_id * 24u + h) * 128u) + lane) = a_all;
        }
    }
"""
        else:
            sink_merge = f"""
    float sk_arr[3];
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        const device float2* qin2 = (const device float2*)q_in;
        const device half2* sw2 = (const device half2*)(sink_w + (ulong)h * 2304u);
        float skp = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; i++) {{
            const uint idx = tid + i * 128u;
            skp += dot(qin2[idx], float2(sw2[idx]));
        }}
        sk_arr[g] = simd_sum(skp) * LOG2E;
    }}
    threadgroup float tg_sk[4][3];
    if (lane == 0u) {{
        for (uint g = 0u; g < 3u; g++) tg_sk[simd][g] = sk_arr[g];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {{
        for (uint g = 0u; g < 3u; g++) {{
            const uint h = kvh * 3u + g;
            const float sk = tg_sk[0][g] + tg_sk[1][g] + tg_sk[2][g] + tg_sk[3][g];
            float m_all = sk;
            for (uint s = 0u; s < 4u; s++) m_all = max(m_all, tg_m[s][g]);
            float l_all = exp2(sk - m_all);
            float4 a_all = float4(0.0f);
            for (uint s = 0u; s < 4u; s++) {{
                if (tg_l[s][g] > 0.0f) {{
                    const float sc = exp2(tg_m[s][g] - m_all);
                    l_all += tg_l[s][g] * sc;
                    a_all += tg_a[s][g][lane] * sc;
                }}
            }}
            const float4 a_out = a_all * (1.0f / l_all);
            *((device float4*)(out + (ulong)h * 128u) + lane) = {unrot_expr};
        }}
    }}
"""
        src = f"""
    const uint kvh_sp = threadgroup_position_in_grid.y;
    const uint n_splits = {"meta[6]" if split_k else "1u"};
    const uint kvh = kvh_sp / n_splits;
    const uint split_id = kvh_sp - kvh * n_splits;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;

    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    const uint q_pos = meta[3];
    const uint kv_cap = meta[4];
    const uint is_sliding = meta[5];

    {kv_decls}

    float4 qv[3], rs0[3], rs1[3], rs2[3], rs3[3];
    for (uint g = 0u; g < 3u; g++) {{
        const uint h = kvh * 3u + g;
        qv[g] = *((const device float4*)(q + (ulong)h * 128u) + lane) * (LOG2E / 11.313708498984761f);
        {q_rot}
        const device float4* rsp = (const device float4*)(rel_st + (ulong)h * 16u);
        rs0[g] = rsp[0] * LOG2E; rs1[g] = rsp[1] * LOG2E;
        rs2[g] = rsp[2] * LOG2E; rs3[g] = rsp[3] * LOG2E;
    }}

    const int min_pos = is_sliding ? ((int)q_pos - 1023) : 0;
    const uint j_lo = (min_pos > (int)kv_start) ? (uint)(min_pos - (int)kv_start) : 0u;
    const uint j_hi = min(kv_len, (q_pos >= kv_start) ? (q_pos - kv_start + 1u) : 0u);
    const uint span = (j_hi > j_lo) ? (j_hi - j_lo) : 0u;
    const uint chunk = (span + n_splits - 1u) / n_splits;
    const uint sbeg = min(j_hi, j_lo + split_id * chunk);
    const uint send = min(j_hi, sbeg + chunk);

    float m_loc[3] = {{-1e30f, -1e30f, -1e30f}};
    float l_loc[3] = {{0.0f, 0.0f, 0.0f}};
    float4 acc[3] = {{float4(0.0f), float4(0.0f), float4(0.0f)}};

    threadgroup half4 tg_k[16u * 32u];
    threadgroup half4 tg_v[16u * 32u];

    for (uint tile0 = sbeg; tile0 < send; tile0 += 16u) {{
        const uint r_hi = min(16u, send - tile0);
        #pragma unroll
        for (uint p = 0u; p < 4u; p++) {{
            const uint r = simd + p * 4u;
            if (r < r_hi) {{
                {load_kv_expr("tile0 + r")}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = simd; r < r_hi; r += 4u) {{
            const uint j = tile0 + r;
            const uint dist = q_pos - (kv_start + j);
            const float4 kv = float4(tg_k[r * 32u + lane]);
            const float4 vv = float4(tg_v[r * 32u + lane]);
            half4 rp0 = half4(0.0h), rp1 = half4(0.0h), rp2 = half4(0.0h), rp3 = half4(0.0h);
            const bool has_rel = dist < 1024u;
            if (has_rel) {{
                const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
                rp0 = rp[0]; rp1 = rp[1]; rp2 = rp[2]; rp3 = rp[3];
            }}
            #pragma unroll
            for (uint g = 0u; g < 3u; g++) {{
                float score = simd_sum(dot(qv[g], kv));
                if (has_rel) {{
                    score += dot(rs0[g], float4(rp0)) + dot(rs1[g], float4(rp1)) + dot(rs2[g], float4(rp2)) + dot(rs3[g], float4(rp3));
                }}
                const float m_new = max(m_loc[g], score);
                const float alpha = exp2(m_loc[g] - m_new);
                const float p_w = exp2(score - m_new);
                l_loc[g] = l_loc[g] * alpha + p_w;
                acc[g] = acc[g] * alpha + p_w * vv;
                m_loc[g] = m_new;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    threadgroup float tg_m[4][3], tg_l[4][3];
    threadgroup float4 tg_a[4][3][32];
    if (lane == 0u) {{
        for (uint g = 0u; g < 3u; g++) {{ tg_m[simd][g] = m_loc[g]; tg_l[simd][g] = l_loc[g]; }}
    }}
    for (uint g = 0u; g < 3u; g++) tg_a[simd][g][lane] = acc[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {sink_merge}
"""
    else:
        nt_s = 1 if t_cap == 4 else 2
        if tree_mode:
            tok_setup = """
        const uint q_pos_k = meta[3] + tree_depth[t];
        const uint my_mask_k = tree_mask[t];
        const int min_pos_k = is_sliding ? ((int)q_pos_k - 1023) : 0;
        const uint j_lo_k = (min_pos_k > (int)kv_start) ? (uint)(min_pos_k - (int)kv_start) : 0u;
        const uint j_hi_k = kv_len;
"""
            valid_dist = """
                bool valid = (j >= j_lo_k) && (j < j_hi_k);
                uint dist = 0u;
                if (valid) {
                    if (j >= kv_base) {
                        const uint u = j - kv_base;
                        if (((my_mask_k >> u) & 1u) == 0u) valid = false;
                        else dist = tree_depth[t] - tree_depth[u];
                    } else {
                        dist = q_pos_k - (kv_start + j);
                    }
                }
"""
        else:
            tok_setup = """
        const uint q_pos_k = meta[3] + t;
        const int min_pos_k = is_sliding ? ((int)q_pos_k - 1023) : 0;
        const uint j_lo_k = (min_pos_k > (int)kv_start) ? (uint)(min_pos_k - (int)kv_start) : 0u;
        const uint j_hi_k = min(kv_len, (q_pos_k >= kv_start) ? (q_pos_k - kv_start + 1u) : 0u);
"""
            valid_dist = """
                const bool valid = (j >= j_lo_k) && (j < j_hi_k);
                const uint dist = valid ? (q_pos_k - (kv_start + j)) : 0u;
"""

        if split_k:
            write_out = f"""
    for (uint k_t = 0u; k_t < {nt_s}u; k_t++) {{
        const uint t = simd + k_t * 4u;
        if (t < T) {{
            for (uint g = 0u; g < 3u; g++) {{
                const uint h = kvh * 3u + g;
                const uint idx_h = ((ulong)split_id * T + t) * 24u + h;
                if (lane == 0u) {{
                    part_m[idx_h] = m_loc[k_t][g];
                    part_l[idx_h] = l_loc[k_t][g];
                }}
                *((device float4*)(part_o + idx_h * 128u) + lane) = acc[k_t][g];
            }}
        }}
    }}
"""
        else:
            write_out = f"""
    for (uint k_t = 0u; k_t < {nt_s}u; k_t++) {{
        const uint t = simd + k_t * 4u;
        if (t < T) {{
            const device float4* qin4 = (const device float4*)(q_in + (ulong)t * 2304u);
            const device half4* sw0 = (const device half4*)(sink_w + (ulong)(kvh * 3u + 0u) * 2304u);
            const device half4* sw1 = (const device half4*)(sink_w + (ulong)(kvh * 3u + 1u) * 2304u);
            const device half4* sw2 = (const device half4*)(sink_w + (ulong)(kvh * 3u + 2u) * 2304u);
            float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 18u; i++) {{
                const uint idx = lane + i * 32u;
                const float4 qv4 = qin4[idx];
                sk0 += dot(qv4, float4(sw0[idx]));
                sk1 += dot(qv4, float4(sw1[idx]));
                sk2 += dot(qv4, float4(sw2[idx]));
            }}
            float skv[3] = {{simd_sum(sk0) * LOG2E, simd_sum(sk1) * LOG2E, simd_sum(sk2) * LOG2E}};
            for (uint g = 0u; g < 3u; g++) {{
                const uint h = kvh * 3u + g;
                const float m_all = max(skv[g], m_loc[k_t][g]);
                const float sc_o = (l_loc[k_t][g] > 0.0f) ? exp2(m_loc[k_t][g] - m_all) : 0.0f;
                const float l_all = exp2(skv[g] - m_all) + l_loc[k_t][g] * sc_o;
                const float4 a_out = acc[k_t][g] * (sc_o / l_all);
                *((device float4*)(out + ((ulong)t * 24u + h) * 128u) + lane) = {unrot_expr};
            }}
        }}
    }}
"""

        src = f"""
    const uint kvh_sp = threadgroup_position_in_grid.y;
    const uint n_splits = {"meta[6]" if split_k else "1u"};
    const uint kvh = kvh_sp / n_splits;
    const uint split_id = kvh_sp - kvh * n_splits;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint T = meta[0];
    const uint kv_len = meta[1];
    const uint kv_start = meta[2];
    const uint kv_cap = meta[4];
    const uint is_sliding = meta[5];
    const uint kv_base = kv_len - T;

    const uint q_pos_min = meta[3];
    const int min_pos_all = is_sliding ? ((int)q_pos_min - 1023) : 0;
    const uint tg_lo = (min_pos_all > (int)kv_start) ? (uint)(min_pos_all - (int)kv_start) : 0u;
    const uint tg_hi = {"kv_len" if tree_mode else "min(kv_len, (meta[3] + T - 1u >= kv_start) ? (meta[3] + T - kv_start) : 0u)"};
    const uint tg_span = (tg_hi > tg_lo) ? (tg_hi - tg_lo) : 0u;
    const uint chunk = (tg_span + n_splits - 1u) / n_splits;
    const uint sbeg = min(tg_hi, tg_lo + split_id * chunk);
    const uint send = min(tg_hi, sbeg + chunk);

    {kv_decls}

    float4 qv[{nt_s}][3], rs0[{nt_s}][3], rs1[{nt_s}][3], rs2[{nt_s}][3], rs3[{nt_s}][3];
    float m_loc[{nt_s}][3], l_loc[{nt_s}][3];
    float4 acc[{nt_s}][3];
    uint q_pos_arr[{nt_s}], j_lo_arr[{nt_s}], j_hi_arr[{nt_s}], mask_arr[{nt_s}];
    for (uint k_t = 0u; k_t < {nt_s}u; k_t++) {{
        const uint t = simd + k_t * 4u;
        j_lo_arr[k_t] = 0u; j_hi_arr[k_t] = 0u; q_pos_arr[k_t] = 0u; mask_arr[k_t] = 0u;
        for (uint g = 0u; g < 3u; g++) {{
            m_loc[k_t][g] = -1e30f; l_loc[k_t][g] = 0.0f; acc[k_t][g] = float4(0.0f);
            qv[k_t][g] = float4(0.0f); rs0[k_t][g] = float4(0.0f); rs1[k_t][g] = float4(0.0f); rs2[k_t][g] = float4(0.0f); rs3[k_t][g] = float4(0.0f);
        }}
        if (t < T) {{
            for (uint g = 0u; g < 3u; g++) {{
                const uint h = kvh * 3u + g;
                qv[k_t][g] = *((const device float4*)(q + ((ulong)t * 24u + h) * 128u) + lane) * (LOG2E / 11.313708498984761f);
                {q_rot_k}
                const device float4* rsp = (const device float4*)(rel_st + ((ulong)t * 24u + h) * 16u);
                rs0[k_t][g] = rsp[0] * LOG2E; rs1[k_t][g] = rsp[1] * LOG2E;
                rs2[k_t][g] = rsp[2] * LOG2E; rs3[k_t][g] = rsp[3] * LOG2E;
            }}
            {tok_setup}
            q_pos_arr[k_t] = q_pos_k; j_lo_arr[k_t] = j_lo_k; j_hi_arr[k_t] = j_hi_k;
            {"mask_arr[k_t] = my_mask_k;" if tree_mode else ""}
        }}
    }}

    threadgroup half4 tg_k[16u * 32u];
    threadgroup half4 tg_v[16u * 32u];

    for (uint tile0 = sbeg; tile0 < send; tile0 += 16u) {{
        const uint r_hi = min(16u, send - tile0);
        #pragma unroll
        for (uint p = 0u; p < 4u; p++) {{
            const uint r = simd + p * 4u;
            if (r < r_hi) {{
                {load_kv_expr("tile0 + r")}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < r_hi; r++) {{
            const uint j = tile0 + r;
            const float4 kv = float4(tg_k[r * 32u + lane]);
            const float4 vv = float4(tg_v[r * 32u + lane]);
            #pragma unroll
            for (uint k_t = 0u; k_t < {nt_s}u; k_t++) {{
                const uint t = simd + k_t * 4u;
                if (t < T) {{
                    const uint q_pos_k = q_pos_arr[k_t], j_lo_k = j_lo_arr[k_t], j_hi_k = j_hi_arr[k_t];
                    {"const uint my_mask_k = mask_arr[k_t];" if tree_mode else ""}
                    {valid_dist}
                    if (valid) {{
                        half4 rp0 = half4(0.0h), rp1 = half4(0.0h), rp2 = half4(0.0h), rp3 = half4(0.0h);
                        const bool has_rel = dist < 1024u;
                        if (has_rel) {{
                            const device half4* rp = (const device half4*)(rel_proj_t + (ulong)dist * 16u);
                            rp0 = rp[0]; rp1 = rp[1]; rp2 = rp[2]; rp3 = rp[3];
                        }}
                        #pragma unroll
                        for (uint g = 0u; g < 3u; g++) {{
                            float score = simd_sum(dot(qv[k_t][g], kv));
                            if (has_rel) {{
                                score += dot(rs0[k_t][g], float4(rp0)) + dot(rs1[k_t][g], float4(rp1)) + dot(rs2[k_t][g], float4(rp2)) + dot(rs3[k_t][g], float4(rp3));
                            }}
                            const float m_new = max(m_loc[k_t][g], score);
                            const float alpha = exp2(m_loc[k_t][g] - m_new);
                            const float p_w = exp2(score - m_new);
                            l_loc[k_t][g] = l_loc[k_t][g] * alpha + p_w;
                            acc[k_t][g] = acc[k_t][g] * alpha + p_w * vv;
                            m_loc[k_t][g] = m_new;
                        }}
                    }}
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    {write_out}
"""

    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=out_names,
        header=header,
        source=src,
    )


@lru_cache(maxsize=48)
def _make_gqa_fused_sdpa_kernel(tree_mode: bool = False, kv_mode: str = "fp16", t_cap: int = 4, split_k: bool = False):
    """GQA+T fused Flash-Decoding kernel supporting fp16, fp8, and Hadamard-rotated 4-bit (q4)."""
    assert kv_mode in ("fp16", "fp8", "q4")
    in_names = ["q", "KV"] + (["KV_sc"] if kv_mode == "q4" else []) + ["rel_st", "rel_proj_t"]
    if not split_k:
        in_names.extend(["q_in", "sink_w"])
    in_names.append("meta")
    if tree_mode:
        in_names.extend(["tree_depth", "tree_mask"])

    kv_t = "uchar" if kv_mode in ("fp8", "q4") else "half"
    kv_stride = 64 if kv_mode == "q4" else 128
    kv_decls = (
        f"const device {kv_t}* Kp = KV + (ulong)kvh * kv_cap * {kv_stride}u;\n"
        f"    const device {kv_t}* Vp = KV + (ulong)(8u + kvh) * kv_cap * {kv_stride}u;"
    )
    if kv_mode == "q4":
        kv_decls += (
            "\n    const device half* Ksp = KV_sc + (ulong)kvh * kv_cap * 4u;"
            "\n    const device half* Vsp = KV_sc + (ulong)(8u + kvh) * kv_cap * 4u;"
        )
        def load_kv_expr(j_expr: str) -> str:
            return (
                f"const uchar2 kp2 = *((const device uchar2*)(Kp + (ulong)({j_expr}) * 64u) + lane); "
                f"const half ksc = Ksp[(ulong)({j_expr}) * 4u + (lane >> 3)]; "
                f"const uchar2 vp2 = *((const device uchar2*)(Vp + (ulong)({j_expr}) * 64u) + lane); "
                f"const half vsc = Vsp[(ulong)({j_expr}) * 4u + (lane >> 3)]; "
                "tg_k[r * 32u + lane] = half4(half(int(kp2.x & 0xFu) - 8) * ksc, half(int(kp2.x >> 4) - 8) * ksc, half(int(kp2.y & 0xFu) - 8) * ksc, half(int(kp2.y >> 4) - 8) * ksc); "
                "tg_v[r * 32u + lane] = half4(half(int(vp2.x & 0xFu) - 8) * vsc, half(int(vp2.x >> 4) - 8) * vsc, half(int(vp2.y & 0xFu) - 8) * vsc, half(int(vp2.y >> 4) - 8) * vsc);"
            )
    elif kv_mode == "fp8":
        def load_kv_expr(j_expr: str) -> str:
            return (
                f"const uchar4 ku = *((const device uchar4*)(Kp + (ulong)({j_expr}) * 128u) + lane); "
                f"const uchar4 vu = *((const device uchar4*)(Vp + (ulong)({j_expr}) * 128u) + lane); "
                "tg_k[r * 32u + lane] = half4(FP8_E4M3_LUT[ku.x], FP8_E4M3_LUT[ku.y], FP8_E4M3_LUT[ku.z], FP8_E4M3_LUT[ku.w]); "
                "tg_v[r * 32u + lane] = half4(FP8_E4M3_LUT[vu.x], FP8_E4M3_LUT[vu.y], FP8_E4M3_LUT[vu.z], FP8_E4M3_LUT[vu.w]);"
            )
    else:
        def load_kv_expr(j_expr: str) -> str:
            return (
                f"tg_k[r * 32u + lane] = *((const device half4*)(Kp + (ulong)({j_expr}) * 128u) + lane); "
                f"tg_v[r * 32u + lane] = *((const device half4*)(Vp + (ulong)({j_expr}) * 128u) + lane);"
            )

    header = "#define LOG2E 1.4426950408889634f\n"
    if kv_mode == "fp8":
        header += _FP8_E4M3_HEADER
    elif kv_mode == "q4":
        header += _H128_HEADER
    return _build_gqa_fused_sdpa_kernel(
        name=f"ink_gqa_fused_sdpa_{kv_mode}_tc{t_cap}_tr{int(tree_mode)}_sp{int(split_k)}",
        in_names=in_names,
        header=header,
        kv_decls=kv_decls,
        load_kv_expr=load_kv_expr,
        q_rot="qv[g] = h128_vec(qv[g], lane);" if kv_mode == "q4" else "",
        q_rot_k="qv[k_t][g] = h128_vec(qv[k_t][g], lane);" if kv_mode == "q4" else "",
        unrot_expr="h128_vec(a_out, lane)" if kv_mode == "q4" else "a_out",
        tree_mode=tree_mode,
        t_cap=t_cap,
        split_k=split_k,
    )


@lru_cache(maxsize=160)
def _make_gqa_fused_sdpa_lm_kernel(
    k_bits: int,
    v_bits: int,
    tree_mode: bool = False,
    t_cap: int = 4,
    split_k: bool = False,
):
    """GQA+T fused Flash-Decoding kernel for asymmetric RHT-128 Lloyd-Max K/V buffers."""
    assert k_bits in (1, 2, 3, 4) and v_bits in (1, 2, 3, 4)
    in_names = ["q", "K_buf", "K_sc", "V_buf", "V_sc", "rel_st", "rel_proj_t"]
    if not split_k:
        in_names.extend(["q_in", "sink_w"])
    in_names.append("meta")
    if tree_mode:
        in_names.extend(["tree_depth", "tree_mask"])

    k_bytes = 16 * k_bits
    v_bytes = 16 * v_bits
    kv_decls = (
        f"const device uchar* Kp = K_buf + (ulong)kvh * kv_cap * {k_bytes}u;\n"
        f"    const device half* Ksp = K_sc + (ulong)kvh * kv_cap;\n"
        f"    const device uchar* Vp = V_buf + (ulong)kvh * kv_cap * {v_bytes}u;\n"
        f"    const device half* Vsp = V_sc + (ulong)kvh * kv_cap;"
    )

    def load_kv_expr(j_expr: str) -> str:
        return (
            f"const uint j_lm = ({j_expr}); "
            f"tg_k[r * 32u + lane] = lm_deq4_b{k_bits}(Kp + (ulong)j_lm * {k_bytes}u, lane, Ksp[j_lm]); "
            f"tg_v[r * 32u + lane] = lm_deq4_b{v_bits}(Vp + (ulong)j_lm * {v_bytes}u, lane, Vsp[j_lm]);"
        )

    return _build_gqa_fused_sdpa_kernel(
        name=f"ink_gqa_fused_sdpa_lm_k{k_bits}_v{v_bits}_tc{t_cap}_tr{int(tree_mode)}_sp{int(split_k)}",
        in_names=in_names,
        header="#define LOG2E 1.4426950408889634f\n" + _LM_KV_HEADER,
        kv_decls=kv_decls,
        load_kv_expr=load_kv_expr,
        q_rot="qv[g] = rht128_vec(qv[g], lane);",
        q_rot_k="qv[k_t][g] = rht128_vec(qv[k_t][g], lane);",
        unrot_expr="irht128_vec(a_out, lane)",
        tree_mode=tree_mode,
        t_cap=t_cap,
        split_k=split_k,
    )


@lru_cache(maxsize=4)
def _make_gqa_splitk_reduce_kernel(apply_h128: bool = False, apply_rht_inv: bool = False):
    """Pass-2 Split-K merge + inline sink logit (+ optional H128 / RHT128 inverse) for fused GQA Flash-Decoding."""
    assert not (apply_h128 and apply_rht_inv)
    header = "#define LOG2E 1.4426950408889634f\n" + (_H128_HEADER if (apply_h128 or apply_rht_inv) else "")
    unrot = "irht128_vec(a_out, lane)" if apply_rht_inv else ("h128_vec(a_out, lane)" if apply_h128 else "a_out")
    src = f"""
    const uint ht = threadgroup_position_in_grid.y;
    const uint T = meta[0];
    const uint n_splits = meta[1];
    const uint t = ht / 24u;
    const uint h = ht - t * 24u;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = simd * 32u + lane;

    const device float2* qin2 = (const device float2*)(q_in + (ulong)t * 2304u);
    const device half2* sw2 = (const device half2*)(sink_w + (ulong)h * 2304u);
    float sk_part = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 9u; i++) {{
        const uint idx = tid + i * 128u;
        sk_part += dot(qin2[idx], float2(sw2[idx]));
    }}
    sk_part = simd_sum(sk_part) * LOG2E;

    float m_s = -1e30f;
    float l_s = 0.0f;
    float4 a_s = float4(0.0f);
    for (uint s = simd; s < n_splits; s += 4u) {{
        const uint idx_h = ((ulong)s * T + t) * 24u + h;
        const float ms = part_m[idx_h];
        const float ls = part_l[idx_h];
        if (ls > 0.0f) {{
            const float4 as = *((const device float4*)(part_o + idx_h * 128u) + lane);
            const float m_new = max(m_s, ms);
            const float al = (l_s > 0.0f) ? exp2(m_s - m_new) : 0.0f;
            const float be = exp2(ms - m_new);
            l_s = l_s * al + ls * be;
            a_s = a_s * al + as * be;
            m_s = m_new;
        }}
    }}

    threadgroup float tg_m[4], tg_l[4], tg_sk[4];
    threadgroup float4 tg_a[4][32];
    if (lane == 0u) {{ tg_m[simd] = m_s; tg_l[simd] = l_s; tg_sk[simd] = sk_part; }}
    tg_a[simd][lane] = a_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {{
        const float sk = tg_sk[0] + tg_sk[1] + tg_sk[2] + tg_sk[3];
        float m_all = sk;
        for (uint s = 0u; s < 4u; s++) m_all = max(m_all, tg_m[s]);
        float l_all = exp2(sk - m_all);
        float4 a_all = float4(0.0f);
        for (uint s = 0u; s < 4u; s++) {{
            if (tg_l[s] > 0.0f) {{
                const float sc = exp2(tg_m[s] - m_all);
                l_all += tg_l[s] * sc;
                a_all += tg_a[s][lane] * sc;
            }}
        }}
        const float4 a_out = a_all * (1.0f / l_all);
        *((device float4*)(out + ((ulong)t * 24u + h) * 128u) + lane) = {unrot};
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_gqa_splitk_reduce_h{int(apply_h128)}_r{int(apply_rht_inv)}",
        input_names=["part_m", "part_l", "part_o", "q_in", "sink_w", "meta"],
        output_names=["out"],
        header=header,
        source=src,
    )


def gqa_relpos_sinks_sdpa_fast(
    q: mx.array,
    KV_buf: mx.array | None,
    rel_st: mx.array,
    rel_proj_t_f16: mx.array,
    q_in: mx.array,
    sink_w_f16: mx.array,
    T: int,
    kv_len: int,
    kv_start: int,
    q_pos0: int,
    kv_cap: int,
    is_sliding: bool,
    tree_depth: mx.array | None = None,
    tree_mask: mx.array | None = None,
    kv_fp8: bool = False,
    kv_q4_scales: mx.array | None = None,
    kv_lm_spec: tuple[mx.array, mx.array, mx.array, mx.array, int, int] | None = None,
) -> mx.array:
    tree_mode = tree_depth is not None and tree_mask is not None
    kv_lm = kv_lm_spec is not None
    kv_q4 = (not kv_lm) and (kv_q4_scales is not None)
    if (kv_q4 or kv_lm) and tree_mode and T > 8:
        raise ValueError("Quantized attention trees support at most eight tokens")
    if not tree_mode and (T >= 32 or ((kv_q4 or kv_lm) and T > 8)):
        sinks = (q_in.reshape(T, 2304).astype(mx.float16) @ sink_w_f16.reshape(24, 2304).T).astype(mx.float32)
        nqb = (T + 31) // 32
        meta = _u32(T, kv_len, kv_start, q_pos0, kv_cap, int(is_sliding), nqb)
        if kv_lm:
            K_buf, K_sc, V_buf, V_sc, k_bits, v_bits = kv_lm_spec
            q_in_kern = rht128_rows_f32(q)
            ins = [
                q_in_kern.reshape(-1),
                K_buf.reshape(-1), K_sc.reshape(-1),
                V_buf.reshape(-1), V_sc.reshape(-1),
                rel_st.reshape(-1), rel_proj_t_f16.reshape(-1), sinks.reshape(-1), meta,
            ]
            out = _make_gqa_relpos_flash_sdpa_lm_kernel(k_bits, v_bits)(
                inputs=ins,
                grid=(128, 24 * nqb, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(T, 3072)],
                output_dtypes=[mx.float32],
            )[0]
            return irht128_rows_f32(out.reshape(T, 24, 128)).reshape(T, 3072)
        q_in_kern = h128_rows_f32(q) if kv_q4 else q
        ins = [q_in_kern.reshape(-1), KV_buf.reshape(-1)]
        if kv_q4:
            ins.append(kv_q4_scales.reshape(-1))
        ins.extend([rel_st.reshape(-1), rel_proj_t_f16.reshape(-1), sinks.reshape(-1), meta])
        out = _make_gqa_relpos_flash_sdpa_kernel(kv_fp8=(kv_fp8 and not kv_q4), kv_q4=kv_q4)(
            inputs=ins,
            grid=(128, 24 * nqb, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, 3072)],
            output_dtypes=[mx.float32],
        )[0]
        return h128_rows_f32(out.reshape(T, 24, 128)).reshape(T, 3072) if kv_q4 else out
    span = min(kv_len, 1024 + T) if is_sliding else kv_len
    m4 = _is_m4()
    env_fused_raw = os.environ.get("LAMQ_FUSED_SDPA", "1").strip().lower()
    force_fused = env_fused_raw in ("force", "2")
    env_fused = env_fused_raw != "0"
    t8_span_min = 2048 if m4 else 8192
    use_fused = (
        kv_lm
        or kv_q4
        or (force_fused and 1 <= T <= 8)
        or (
            env_fused
            and (
                (T == 1 and span >= 256)
                or (2 <= T <= 4 and span >= 1024)
                or (5 <= T <= 8 and not is_sliding and span >= t8_span_min)
            )
        )
    )
    if use_fused:
        t_cap = 1 if T == 1 else (4 if T <= 4 else 8)
        if span < 256:
            n_splits = 1
        elif span < 2048:
            n_splits = 4
        elif span < 8192:
            n_splits = 8
        elif span < 32768:
            n_splits = 16
        elif span < 131072:
            n_splits = 32
        else:
            n_splits = 64
        split_k = n_splits > 1
        if kv_lm:
            K_buf, K_sc, V_buf, V_sc, k_bits, v_bits = kv_lm_spec
            kern = _make_gqa_fused_sdpa_lm_kernel(k_bits, v_bits, tree_mode=tree_mode, t_cap=t_cap, split_k=split_k)
            ins = [
                q.reshape(-1),
                K_buf.reshape(-1), K_sc.reshape(-1),
                V_buf.reshape(-1), V_sc.reshape(-1),
                rel_st.reshape(-1), rel_proj_t_f16.reshape(-1),
            ]
        else:
            kv_mode = "q4" if kv_q4 else ("fp8" if kv_fp8 else "fp16")
            kern = _make_gqa_fused_sdpa_kernel(tree_mode=tree_mode, kv_mode=kv_mode, t_cap=t_cap, split_k=split_k)
            ins = [q.reshape(-1), KV_buf.reshape(-1)]
            if kv_q4:
                ins.append(kv_q4_scales.reshape(-1))
            ins.extend([rel_st.reshape(-1), rel_proj_t_f16.reshape(-1)])
        if not split_k:
            ins.extend([q_in.reshape(-1), sink_w_f16.reshape(-1), _u32(T, kv_len, kv_start, q_pos0, kv_cap, int(is_sliding))])
            if tree_mode:
                ins.extend([tree_depth, tree_mask])
            return kern(
                inputs=ins,
                grid=(128, 8, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(T, 3072)],
                output_dtypes=[mx.float32],
            )[0]
        ins.append(_u32(T, kv_len, kv_start, q_pos0, kv_cap, int(is_sliding), n_splits))
        if tree_mode:
            ins.extend([tree_depth, tree_mask])
        pm, pl, po = kern(
            inputs=ins,
            grid=(128, 8 * n_splits, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_splits, T, 24), (n_splits, T, 24), (n_splits, T, 24, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return _make_gqa_splitk_reduce_kernel(apply_h128=kv_q4, apply_rht_inv=kv_lm)(
            inputs=[pm.reshape(-1), pl.reshape(-1), po.reshape(-1), q_in.reshape(-1), sink_w_f16.reshape(-1), _u32(T, n_splits)],
            grid=(128, 24 * T, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, 3072)],
            output_dtypes=[mx.float32],
        )[0]
    ins = [
        q.reshape(-1), KV_buf.reshape(-1),
        rel_st.reshape(-1), rel_proj_t_f16.reshape(-1),
        q_in.reshape(-1), sink_w_f16.reshape(-1),
        _u32(T, kv_len, kv_start, q_pos0, kv_cap, int(is_sliding)),
    ]
    if tree_mode:
        ins.extend([tree_depth, tree_mask])
    return _make_gqa_relpos_sdpa_kernel(tree_mode, kv_fp8=kv_fp8)(
        inputs=ins,
        grid=(128, 24 * T, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, 3072)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=8)
def _make_short_conv4_res_kernel(with_res: bool, tree_mode: bool = False):
    in_names = (["prev", "x", "w", "res", "meta"] if with_res else ["prev", "x", "w", "meta"]) + (["tree_lag"] if tree_mode else [])
    add_res = " + res[(ulong)t * C + c]" if with_res else ""
    lag_expr = "tree_lag[t * 4u + k]" if tree_mode else "((int)t + (int)k - 3)"
    src = f"""
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint C = meta[0], T = meta[1];
    if (c >= C) return;
    float acc = x[(ulong)t * C + c];
    for (uint k = 0; k < 4u; k++) {{
        const int idx = {lag_expr};
        const float v = (idx >= 0) ? x[(ulong)idx * C + c] : prev[(ulong)(idx + 3) * C + c];
        acc += v * w[(ulong)k * C + c];
    }}
    out[(ulong)t * C + c] = acc * 0.4472135954999579f{add_res};
    if (t == 0u) {{
        for (uint j = 0; j < 3u; j++) {{
            const int idx = (int)T - 3 + (int)j;
            new_prev[(ulong)j * C + c] = (idx >= 0) ? x[(ulong)idx * C + c] : prev[(ulong)(idx + 3) * C + c];
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_sconv4_r{int(with_res)}_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["out", "new_prev"],
        source=src,
    )


def short_conv4_res_fused(
    prev: mx.array,
    x: mx.array,
    w: mx.array,
    T: int,
    C: int,
    residual: mx.array | None = None,
    tree_lag: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    gx = ((C + 255) // 256) * 256
    mt = _u32(C, T)
    tree_mode = tree_lag is not None
    if residual is not None:
        ins = [prev.reshape(-1), x.reshape(-1), w.reshape(-1), residual.reshape(-1), mt]
        if tree_mode:
            ins.append(tree_lag)
        return _make_short_conv4_res_kernel(True, tree_mode)(
            inputs=ins,
            grid=(gx, T, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(T, C), (1, 3, C)],
            output_dtypes=[mx.float32, mx.float32],
        )
    ins = [prev.reshape(-1), x.reshape(-1), w.reshape(-1), mt]
    if tree_mode:
        ins.append(tree_lag)
    return _make_short_conv4_res_kernel(False, tree_mode)(
        inputs=ins,
        grid=(gx, T, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, C), (1, 3, C)],
        output_dtypes=[mx.float32, mx.float32],
    )


@lru_cache(maxsize=4)
def _make_moe_wsum_sconv4_res_kernel(tree_mode: bool = False):
    # Fuses: mlp[t, c] = sum_{k=0..7, wk!=0} y_dn[(t*8+k)*2304 + c] * w_norm[t*8+k] -> short_conv4 -> + residual!
    # Uniform `if (wk != 0.0f)` guard avoids IEEE-754 `NaN * 0.0f = NaN` on skipped dynamic-TopK slots with 0 overhead!
    if tree_mode:
        src = """
        const uint c = thread_position_in_grid.x;
        const uint T = meta[0];
        if (c >= 2304u) return;
        float hist[19];
        hist[0] = prev[c]; hist[1] = prev[2304u + c]; hist[2] = prev[4608u + c];
        const float w0 = conv_w[c], w1 = conv_w[2304u + c], w2 = conv_w[4608u + c], w3 = conv_w[6912u + c];
        constexpr float INV_SQRT5 = 0.4472135954999579f;
        for (uint t = 0; t < T; t++) {
            const ulong base_slot = (ulong)t * 8u;
            float s = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) {
                const float wk = w_norm[base_slot + k];
                if (wk != 0.0f) s += y_dn[(base_slot + k) * 2304u + c] * wk;
            }
            hist[3u + t] = s;
            const float v0 = hist[tree_lag[t * 4u + 0u] + 3];
            const float v1 = hist[tree_lag[t * 4u + 1u] + 3];
            const float v2 = hist[tree_lag[t * 4u + 2u] + 3];
            const float conv_out = (v0 * w0 + v1 * w1 + v2 * w2 + s * w3 + s) * INV_SQRT5;
            raw_out[(ulong)t * 2304u + c] = s;
            out[(ulong)t * 2304u + c] = residual[(ulong)t * 2304u + c] + conv_out;
        }
        new_prev[c] = hist[T];
        new_prev[2304u + c] = hist[T + 1u];
        new_prev[4608u + c] = hist[T + 2u];
        """
        in_names = ["y_dn", "w_norm", "prev", "conv_w", "residual", "meta", "tree_lag"]
    else:
        src = """
        const uint c = thread_position_in_grid.x;
        const uint T = meta[0];
        if (c >= 2304u) return;
        float p0 = prev[c], p1 = prev[2304u + c], p2 = prev[4608u + c];
        const float w0 = conv_w[c], w1 = conv_w[2304u + c], w2 = conv_w[4608u + c], w3 = conv_w[6912u + c];
        constexpr float INV_SQRT5 = 0.4472135954999579f;
        for (uint t = 0; t < T; t++) {
            const ulong base_slot = (ulong)t * 8u;
            float s = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; k++) {
                const float wk = w_norm[base_slot + k];
                if (wk != 0.0f) s += y_dn[(base_slot + k) * 2304u + c] * wk;
            }
            const float conv_out = (p0 * w0 + p1 * w1 + p2 * w2 + s * w3 + s) * INV_SQRT5;
            raw_out[(ulong)t * 2304u + c] = s;
            out[(ulong)t * 2304u + c] = residual[(ulong)t * 2304u + c] + conv_out;
            p0 = p1; p1 = p2; p2 = s;
        }
        new_prev[c] = p0;
        new_prev[2304u + c] = p1;
        new_prev[4608u + c] = p2;
        """
        in_names = ["y_dn", "w_norm", "prev", "conv_w", "residual", "meta"]
    return mx.fast.metal_kernel(
        name=f"ink_moe_wsum_sconv4_res_tr{int(tree_mode)}",
        input_names=in_names,
        output_names=["out", "new_prev", "raw_out"],
        source=src,
    )


@lru_cache(maxsize=2)
def _make_moe_wsum_sconv4_res_tiled_kernel(chunk_t: int = 16):
    """Vectorized float4 tiled MoE weighted-sum + short_conv4 + residual for arbitrary prefill `T > 16` (1.99x faster, NaN-safe)."""
    src = f"""
    const uint c4 = thread_position_in_grid.x; // 0..575 (576 float4 = 2304 channels)
    const uint blk = threadgroup_position_in_grid.y;
    const uint T = meta[0];
    if (c4 >= 576u) return;
    const uint t0 = blk * {chunk_t}u;
    if (t0 >= T) return;
    const uint t1 = min(T, t0 + {chunk_t}u);

    const device float4* y4 = (const device float4*)y_dn;
    const device float4* pv4 = (const device float4*)prev;
    const device float4* cw4 = (const device float4*)conv_w;
    const device float4* res4 = (const device float4*)residual;
    device float4* out4 = (device float4*)out;
    device float4* np4 = (device float4*)new_prev;
    device float4* raw4 = (device float4*)raw_out;

    float4 p0, p1, p2;
    if (t0 == 0u) {{
        p0 = pv4[c4]; p1 = pv4[576u + c4]; p2 = pv4[1152u + c4];
    }} else {{
        float4 pre[3];
        #pragma unroll
        for (uint j = 0; j < 3u; j++) {{
            const int pt = (int)t0 - 3 + (int)j;
            if (pt < 0) {{
                pre[j] = pv4[(ulong)(pt + 3) * 576u + c4];
            }} else {{
                const ulong bs = (ulong)pt * 8u;
                float4 s = float4(0.0f);
                #pragma unroll
                for (uint k = 0; k < 8u; k++) {{
                    const float wk = w_norm[bs + k];
                    if (wk != 0.0f) s += y4[(bs + k) * 576u + c4] * wk;
                }}
                pre[j] = s;
            }}
        }}
        p0 = pre[0]; p1 = pre[1]; p2 = pre[2];
    }}
    const float4 w0 = cw4[c4], w1 = cw4[576u + c4], w2 = cw4[1152u + c4], w3 = cw4[1728u + c4];
    constexpr float INV_SQRT5 = 0.4472135954999579f;
    for (uint t = t0; t < t1; t++) {{
        const ulong bs = (ulong)t * 8u;
        float4 s = float4(0.0f);
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {{
            const float wk = w_norm[bs + k];
            if (wk != 0.0f) s += y4[(bs + k) * 576u + c4] * wk;
        }}
        const float4 conv_out = (p0 * w0 + p1 * w1 + p2 * w2 + s * w3 + s) * INV_SQRT5;
        raw4[(ulong)t * 576u + c4] = s;
        out4[(ulong)t * 576u + c4] = res4[(ulong)t * 576u + c4] + conv_out;
        p0 = p1; p1 = p2; p2 = s;
    }}
    if (t1 == T) {{
        np4[c4] = p0;
        np4[576u + c4] = p1;
        np4[1152u + c4] = p2;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"ink_moe_wsum_sconv4_res_tiled_c{chunk_t}",
        input_names=["y_dn", "w_norm", "prev", "conv_w", "residual", "meta"],
        output_names=["out", "new_prev", "raw_out"],
        source=src,
    )


def moe_wsum_sconv4_res_fused(
    y_dn: mx.array,
    w_norm: mx.array,
    prev: mx.array,
    conv_w: mx.array,
    residual: mx.array,
    T: int,
    tree_lag: mx.array | None = None,
    skip_zero_w: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    # Works for ANY T (T <= 16 single-chunk decode/tree; T > 16 float4-tiled prefill along grid.y) and skips wk == 0.0f safely!
    if T > 16 and tree_lag is None:
        chunk_t = 16
        n_blks = (T + chunk_t - 1) // chunk_t
        return _make_moe_wsum_sconv4_res_tiled_kernel(chunk_t)(
            inputs=[y_dn.reshape(-1), w_norm.reshape(-1), prev.reshape(-1), conv_w.reshape(-1), residual.reshape(-1), _u32(T)],
            grid=(576, n_blks, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(T, 2304), (1, 3, 2304), (1, T, 2304)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    ins = [y_dn.reshape(-1), w_norm.reshape(-1), prev.reshape(-1), conv_w.reshape(-1), residual.reshape(-1), _u32(T)]
    if tree_lag is not None:
        ins.append(tree_lag)
    return _make_moe_wsum_sconv4_res_kernel(tree_lag is not None)(
        inputs=ins,
        grid=(2304, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(T, 2304), (1, 3, 2304), (1, T, 2304)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )


# ----------------------------------------------------------------------------- GPU Packed Embedding Lookup

@lru_cache(maxsize=2)
def _make_embed_lookup_kernel():
    # Decodes T token rows directly on GPU from packed uint32 codes + scales + levels/luts!
    # grid = (2304, T, 1), threadgroup = (64, 1, 1): 1 thread per (col, t)!
    src = """
    const uint j = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (j >= 2304u) return;
    const uint tok = (uint)ids[t];
    const uint pos = inv_order[tok];
    // Find bucket (<= 8 buckets)
    const uint nb = meta[0];
    uint bi = 0u;
    while (bi + 1u < nb && pos >= b_hi[bi]) bi++;
    const device uint* d = b_dims + bi * 6u; // [fid, k, wpr, c_off, s_off, l_off]
    const uint fid = d[0], k = d[1], wpr = d[2], c_off = d[3], s_off = d[4], l_off = d[5];
    const uint r = pos - ((bi == 0u) ? 0u : b_hi[bi - 1u]);
    const float sc = (float)scales[s_off + r];
    const device uint* p = codes + c_off + (ulong)r * wpr;
    float v = 0.0f;
    if (fid == 10u) { // lm6: 4 cols = 3 bytes -> bit offset = j * 6
        const uint bit = j * 6u, wi = bit >> 5, off = bit & 31u;
        uint s = p[wi] >> off;
        if (off + 6u > 32u) s |= p[wi + 1u] << (32u - off);
        v = (float)levels[l_off + (s & 63u)];
    } else if (fid == 11u) { // lm8
        const uint wi = j >> 2, off = (j & 3u) * 8u;
        v = (float)levels[l_off + ((p[wi] >> off) & 255u)];
    } else { // RowTrellisCode (rtr1..rtr4: g=1, L=12)
        const uint bit = (2303u - j) * k, wi = bit >> 5, off = bit & 31u;
        uint s = p[wi] >> off;
        if (off + 12u > 32u && wi + 1u < wpr) s |= p[wi + 1u] << (32u - off);
        s &= 4095u;
        // Lookup in lut_rtr_flat[fid_idx * 4096 + s] where fid_idx = fid - 3 (rtr1=0, rtr2=1, rtr3=2, rtr4=3)
        v = (float)rtr_luts[(fid - 3u) * 4096u + s];
    }
    q_out[(ulong)t * 2304u + j] = v * sc;
    if (j == 0u) b_idx_out[t] = bi;
    """
    return mx.fast.metal_kernel(
        name="ink_embed_lookup_gpu",
        input_names=["ids", "inv_order", "b_hi", "b_dims", "codes", "scales", "levels", "rtr_luts", "meta"],
        output_names=["q_out", "b_idx_out"],
        source=src,
    )


def embed_lookup_gpu(
    ids: mx.array,
    inv_order: mx.array,
    b_hi: mx.array,
    b_dims: mx.array,
    codes: mx.array,
    scales: mx.array,
    levels: mx.array,
    rtr_luts: mx.array,
    nb: int,
) -> tuple[mx.array, mx.array]:
    T = int(ids.size)
    return _make_embed_lookup_kernel()(
        inputs=[ids.reshape(-1).astype(mx.int32), inv_order, b_hi, b_dims, codes, scales, levels, rtr_luts, _u32(nb)],
        grid=(2304, T, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(T, 2304), (T,)],
        output_dtypes=[mx.float32, mx.uint32],
    )


# ----------------------------------------------------------------------------- Self-test

def _selftest():
    from .kernels import rht_apply_in, rht_apply_out, trellis_dense_matmul, lm_dense_matmul

    rng = np.random.default_rng(13)
    print(f"Testing fast_kernels on {mx.device_info().get('architecture')}...", flush=True)

    # 1. RHT-2304, SwiGLU+RHT-1152, Gate+RHT-3072, RHT-out-2304
    x = mx.array(rng.standard_normal((8, 2304)).astype(np.float32))
    s5 = mx.array(rng.choice([-1.0, 1.0], (5, 2304)).astype(np.float32))
    y_fast = rht_in_2304_fast(x, s5, n_signs=5, T=8, out_dtype=mx.float32)
    y_ref = mx.concatenate([rht_apply_in(x, s5[i]) for i in range(5)], axis=0)
    mx.eval(y_fast, y_ref)
    err = float(mx.linalg.norm(y_fast - y_ref) / mx.linalg.norm(y_ref))
    assert err < 2e-3, f"rht2304 fail: {err}"
    print(f"  PASS rht_in_2304_fast (5x8): rel_err={err:.2e}")

    y_out = rht_out_2304_fast(y_fast[:8], s5, mx.zeros((8,), dtype=mx.uint32))
    mx.eval(y_out)
    err = float(mx.linalg.norm(y_out - x) / mx.linalg.norm(x))
    assert err < 1e-4, f"rht2304_out fail: {err}"
    print(f"  PASS rht_out_2304_fast invertibility: rel_err={err:.2e}")

    # 2. DenseStage across ALL formats (ht2, ht3, rtr1, rtr2, rtr3, rtr4, lm6, lm8) for T=1, T=8, and T=16 (dequant GEMM)!
    luts = {
        "ht1": mx.array(rng.standard_normal((512, 4)).astype(np.float16)),
        "ht2": mx.array(rng.standard_normal((512, 4)).astype(np.float16)),
        "ht3": mx.array(rng.standard_normal((1024, 2)).astype(np.float16)),
        "rtr1": mx.array(rng.standard_normal((4096,)).astype(np.float16)),
        "rtr2": mx.array(rng.standard_normal((4096,)).astype(np.float16)),
        "rtr3": mx.array(rng.standard_normal((4096,)).astype(np.float16)),
        "rtr4": mx.array(rng.standard_normal((4096,)).astype(np.float16)),
    }
    fluts = build_fast_luts(luts)
    items = []
    ref_specs = []
    for fmt, k, g, K, hm in [
        ("ht2", 2, 4, 512, 0x9E3779B1),
        ("ht3", 3, 2, 1024, 0x9E3779B1),
        ("rtr1", 1, 1, 4096, 0),
        ("rtr2", 2, 1, 4096, 0),
        ("rtr3", 3, 1, 4096, 0),
        ("rtr4", 4, 1, 4096, 0),
    ]:
        m_r, n_c = 64, 2304
        codes = rng.integers(0, 2**32, (m_r, (n_c * k) // 32), dtype=np.uint32)
        scales = rng.uniform(0.01, 0.05, (m_r,)).astype(np.float16)
        items.append({"fmt": fmt, "m": m_r, "codes": codes, "scales": scales})
        ref_specs.append(("tr", fmt, m_r, n_c, k, g, K, hm, mx.array(codes), mx.array(scales), luts[fmt]))
    for fmt, k in [("lm6", 6), ("lm8", 8)]:
        m_r, n_c = 64, 2304
        levels = np.sort(rng.standard_normal(1 << k)).astype(np.float32)
        idx = rng.integers(0, 1 << k, (m_r, n_c), dtype=np.uint8)
        if k == 8:
            packed = idx.reshape(-1)
        else:
            a = idx.reshape(-1, 4).astype(np.uint32)
            v = a[:, 0] | (a[:, 1] << 6) | (a[:, 2] << 12) | (a[:, 3] << 18)
            packed = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=-1).astype(np.uint8).reshape(-1)
        scales = rng.uniform(0.01, 0.05, (m_r,)).astype(np.float16)
        items.append({"fmt": fmt, "m": m_r, "codes": packed, "scales": scales, "levels": levels})
        ref_specs.append(("lm", fmt, m_r, n_c, k, 0, 0, 0, mx.array(packed), mx.array(scales), mx.array(levels)))

    st = DenseStage(items, 2304, fluts)
    for T in (1, 4, 6, 8, 16):
        xt = mx.array(rng.standard_normal((len(items), T, 2304)).astype(np.float32))
        y_st = st.matmul_rotated_f16(xt.astype(mx.float16), T)
        refs = []
        for idx_i, sp in enumerate(ref_specs):
            if sp[0] == "tr":
                refs.append(trellis_dense_matmul(xt[idx_i], sp[8], sp[9], sp[10], sp[2], sp[3], sp[4], sp[5], sp[6], sp[7]))
            else:
                refs.append(lm_dense_matmul(xt[idx_i], sp[8], sp[9], sp[10], sp[2], sp[3], sp[4]))
        y_rf = mx.concatenate(refs, axis=-1)
        mx.eval(y_st, y_rf)
        err = float(mx.linalg.norm(y_st - y_rf) / mx.linalg.norm(y_rf))
        assert err < 2e-3, f"DenseStage T={T} fail: {err}"
        print(f"  PASS DenseStage ALL 8 formats (T={T:2d}): rel_err={err:.2e}")
        if T in (4, 6, 8):
            if T < 8:
                pad = mx.zeros((len(items), 8 - T, 2304), dtype=mx.float32)
                xt_tr = mx.concatenate([xt, pad], axis=1).transpose(0, 2, 1).astype(mx.float16)
            else:
                xt_tr = xt.transpose(0, 2, 1).astype(mx.float16)
            y_sg8 = st.matmul_rotated_sg8_f16(xt_tr, T=T)
            mx.eval(y_sg8)
            err_sg8 = float(mx.linalg.norm(y_sg8 - y_rf) / mx.linalg.norm(y_rf))
            assert err_sg8 < 2e-3, f"DenseStage sg8 T={T} fail: {err_sg8}"
            print(f"  PASS DenseStage sg8 ALL 8 formats (T={T:2d}): rel_err={err_sg8:.2e}")

    if not _has_mpp():
        # All three RTR formats fit with one HT table, but not with both HT tables above.
        narrow = DenseStage(items[1:], 2304, fluts)
        assert narrow._stage_rtr and not st._stage_rtr and st._stage_rtr_sg8
        for T in (1, 6, 16):
            subset = st.matmul_rotated_f16(xt[:, :T].astype(mx.float16), T)[:, 64:]
            staged = narrow.matmul_rotated_f16(xt[1:, :T].astype(mx.float16), T)
            err = float(mx.linalg.norm(staged - subset) / mx.linalg.norm(subset))
            assert err < 1e-5, f"Threadgroup RTR dense T={T} fail: {err}"

    # Test transpose_for_sg8 on rht_in_2304_fast for T=8 and T=5 (zero-padded to 8)
    y_tr = rht_in_2304_fast(x, s5, n_signs=5, T=8, out_dtype=mx.float16, transpose_for_sg8=True)
    y_exp = y_fast.reshape(5, 8, 2304).transpose(0, 2, 1).astype(mx.float16)
    mx.eval(y_tr, y_exp)
    err_tr = float(mx.linalg.norm(y_tr.astype(mx.float32) - y_exp.astype(mx.float32)) / mx.linalg.norm(y_exp.astype(mx.float32)))
    assert err_tr < 2e-3, f"rht2304 transpose_for_sg8 T=8 fail: {err_tr}"
    y_tr5 = rht_in_2304_fast(x[:5], s5, n_signs=5, T=5, out_dtype=mx.float16, transpose_for_sg8=True)
    mx.eval(y_tr5)
    assert y_tr5.shape == (5, 2304, 8)
    assert float(mx.max(mx.abs(y_tr5[:, :, 5:].astype(mx.float32)))) == 0.0
    err_tr5 = float(mx.linalg.norm(y_tr5[:, :, :5].astype(mx.float32) - y_exp[:, :, :5].astype(mx.float32)) / mx.linalg.norm(y_exp[:, :, :5].astype(mx.float32)))
    assert err_tr5 < 2e-3, f"rht2304 transpose_for_sg8 T=5 fail: {err_tr5}"
    print(f"  PASS rht_in_2304_fast transpose_for_sg8 (T=8, T=5): rel_err={err_tr:.2e}, {err_tr5:.2e}")

    # 3. UnifiedMoESide across T=1, T=8 (including cnt=6, 7, 8 split!), and T=16 (prefill sg8!)
    slabs = []
    mf = np.zeros(128, dtype=np.int32)
    ml = np.zeros(128, dtype=np.uint32)
    for block_i, (fid, fmt, k, g, K, hm) in enumerate([(1, "ht2", 2, 4, 512, 0x9E3779B1), (2, "ht3", 3, 2, 1024, 0x9E3779B1), (3, "rtr1", 1, 1, 4096, 0), (6, "rtr4", 4, 1, 4096, 0)]):
        c = mx.array(rng.integers(0, 2**32, (32, 64, (2304 * k) // 32), dtype=np.uint32))
        s = mx.array(rng.uniform(0.01, 0.05, (32, 64)).astype(np.float16))
        slabs.append((fid, c, s, luts[fmt], (k, g, K, hm)))
        mf[block_i * 32 : (block_i + 1) * 32] = fid
        ml[block_i * 32 : (block_i + 1) * 32] = np.arange(32, dtype=np.uint32)
    umoe = UnifiedMoESide(slabs, mx.array(mf), mx.array(ml), 64, 2304, fluts)
    from .kernels import trellis_matvec
    for T, eids_np in [
        (1, np.array([0, 33, 66, 99, 5, 40, 70, 105], dtype=np.uint32)),
        (8, np.array([0, 32, 64, 96, 1, 33, 65, 97] * 6 + [0, 32, 64, 96, 2, 34, 66, 98] + [0, 32, 64, 96, 3, 35, 67, 99], dtype=np.uint32)),
        (16, rng.integers(0, 128, 128, dtype=np.uint32)),
    ]:
        xt = mx.array(rng.standard_normal((T, 2304)).astype(np.float32))
        ev = mx.array(eids_np)
        y_u = umoe(xt.astype(mx.float16), ev, x_div=8)
        y_r = mx.zeros((T * 8, 64), dtype=mx.float32)
        sent = mx.array(0xFFFFFFFF, dtype=mx.uint32)
        for fid, c, s, l, (k, g, K, hm) in slabs:
            lf = mx.where(mx.array(mf)[ev] == fid, mx.array(ml)[ev], sent)
            y_r = y_r + trellis_matvec(xt, c, s, l, lf, 64, 2304, k, g, K, hm, x_div=8)
        mx.eval(y_u, y_r)
        err = float(mx.linalg.norm(y_u - y_r) / mx.linalg.norm(y_r))
        assert err < 2e-3, f"UnifiedMoESide T={T} fail: {err}"
        print(f"  PASS UnifiedMoESide (ht2+ht3+rtr1+rtr4, T={T:2d}): rel_err={err:.2e}")

    # 3b. UnifiedMoESide with within-expert row-group bit splitting (`n_rg=4`, `rg_rows=128`, `m_rows=512`)
    rg_slabs = []
    rg_map = np.zeros((128, 4, 2), dtype=np.int32)
    rg_fmts = [(1, "ht2", 2, 4, 512, 0x9E3779B1), (3, "rtr1", 1, 1, 4096, 0), (4, "rtr2", 2, 1, 4096, 0), (5, "rtr3", 3, 1, 4096, 0)]
    fmt_locs = {fid: [] for fid, *_ in rg_fmts}
    for e in range(128):
        for rg in range(4):
            fid, *_ = rg_fmts[(e + rg) % 4]
            loc = len(fmt_locs[fid])
            fmt_locs[fid].append((e, rg))
            rg_map[e, rg] = [fid, loc]
    for fid, fmt, k, g, K, hm in rg_fmts:
        cnt_f = len(fmt_locs[fid])
        c = mx.array(rng.integers(0, 2**32, (cnt_f, 128, (2304 * k) // 32), dtype=np.uint32))
        s = mx.array(rng.uniform(0.01, 0.05, (cnt_f, 128)).astype(np.float16))
        rg_slabs.append((fid, c, s, luts[fmt], (k, g, K, hm)))
    umoe_rg = UnifiedMoESide(rg_slabs, mx.array(rg_map[:, 0, 0]), mx.zeros((128,), dtype=mx.uint32), 512, 2304, fluts, rg_map=rg_map)
    for T, eids_np in [
        (1, np.array([0, 33, 66, 99, 5, 40, 70, 105], dtype=np.uint32)),
        (8, np.array([0, 32, 64, 96, 1, 33, 65, 97] * 6 + [0, 32, 64, 96, 2, 34, 66, 98] + [0, 32, 64, 96, 3, 35, 67, 99], dtype=np.uint32)),
        (16, rng.integers(0, 128, 128, dtype=np.uint32)),
    ]:
        xt = mx.array(rng.standard_normal((T, 2304)).astype(np.float32))
        ev = mx.array(eids_np)
        y_u = umoe_rg(xt.astype(mx.float16), ev, x_div=8)
        rg_parts = []
        sent = mx.array(0xFFFFFFFF, dtype=mx.uint32)
        for rg in range(4):
            y_rg = mx.zeros((T * 8, 128), dtype=mx.float32)
            rf_mx = mx.array(rg_map[:, rg, 0])
            rl_mx = mx.array(rg_map[:, rg, 1].astype(np.uint32))
            for fid, c, s, lv, (k, g, K, hm) in rg_slabs:
                lf = mx.where(rf_mx[ev] == fid, rl_mx[ev], sent)
                y_rg = y_rg + trellis_matvec(xt, c, s, lv, lf, 128, 2304, k, g, K, hm, x_div=8)
            rg_parts.append(y_rg)
        y_r = mx.concatenate(rg_parts, axis=-1)
        mx.eval(y_u, y_r)
        err_rg = float(mx.linalg.norm(y_u - y_r) / mx.linalg.norm(y_r))
        assert err_rg < 2e-3, f"UnifiedMoESide rg_map T={T} fail: {err_rg}"
        if T == 16:
            # Also verify non-MPP fallback prefill_v2 kernel explicitly!
            offsets, order = compute_moe_sorted_offsets(ev)
            units, ucnt, max_u = plan_moe_prefill_units(offsets, umoe_rg.exp_fid, umoe_rg.fids, int(ev.shape[0]), tile_t=32)
            kv2 = _make_unified_moe_prefill_v2_kernel(2304, umoe_rg.fids, sg=8, rb=2, n_rg=4)
            y_v2 = kv2(
                inputs=[xt.astype(mx.float16).reshape(-1), umoe_rg.codes, umoe_rg.scales, umoe_rg._kern_fid, umoe_rg.exp_code_off, umoe_rg.exp_scale_off, *umoe_rg._lut_args_prefill_v2, units, ucnt, _u32(512, 8), order],
                grid=(max_u * 256, 4, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(T * 8, 512)],
                output_dtypes=[mx.float32],
            )[0]
            mx.eval(y_v2)
            err_v2 = float(mx.linalg.norm(y_v2 - y_r) / mx.linalg.norm(y_r))
            assert err_v2 < 2e-3, f"UnifiedMoESide prefill_v2 rg_map fail: {err_v2}"
        print(f"  PASS UnifiedMoESide rg_map n_rg=4 (T={T:2d}): rel_err={err_rg:.2e}")

    # 4. Sigmoid Top-8 Norm + Pre-Compacted Plan
    logits_f16 = mx.array(rng.standard_normal((8, 128)).astype(np.float16))
    rbias = mx.array(rng.standard_normal((128,)).astype(np.float32) * 0.1)
    e_fast, w_fast = sigmoid_top8_norm_fast(logits_f16, rbias, 8.0)
    sc_ref = mx.sigmoid(logits_f16.astype(mx.float32))
    bi_ref = sc_ref + rbias[None, :]
    top_ref = mx.argsort(-bi_ref, axis=-1)[:, :8]
    wr_ref = mx.take_along_axis(sc_ref, top_ref, axis=-1)
    wn_ref = (wr_ref / (mx.sum(wr_ref, axis=-1, keepdims=True) + 1e-20)) * 8.0
    mx.eval(e_fast, w_fast, top_ref, wn_ref)
    assert np.array_equal(np.array(e_fast).reshape(8, 8), np.array(top_ref)), "sigmoid_top8_norm eids mismatch!"
    err_r = float(mx.max(mx.abs(w_fast.reshape(8, 8) - wn_ref)))
    assert err_r < 1e-5, f"sigmoid_top8_norm w fail: {err_r}"
    e_p, w_p, gp, dp = sigmoid_top8_norm_and_plan_fast(logits_f16, rbias, 8.0, umoe.exp_fid, umoe.fids, umoe.exp_fid, umoe.fids)
    y_up = umoe(xt[:8].astype(mx.float16), e_p, x_div=8, plan=gp)
    y_un = umoe(xt[:8].astype(mx.float16), e_p, x_div=8)
    mx.eval(e_p, w_p, y_up, y_un)
    assert np.array_equal(np.array(e_p), np.array(e_fast)), "sigmoid_top8_plan eids mismatch!"
    assert float(mx.max(mx.abs(y_up - y_un))) < 1e-5, "pre-planned MoE mismatch!"
    print(f"  PASS sigmoid_top8_norm_and_plan_fast: exact top-8 + bit-exact MoE plan, max_err={err_r:.2e}")

    # 4b. Fused BAR+Norm+RHT and MsgBlend+Norm+RHT
    q1 = mx.array(rng.standard_normal((2304,)).astype(np.float32))
    blks = mx.array(rng.standard_normal((2, 8, 2304)).astype(np.float32))
    part = mx.array(rng.standard_normal((8, 2304)).astype(np.float32))
    nw = mx.array(rng.uniform(0.5, 1.5, (2304,)).astype(np.float32))
    gs = mx.array(rng.choice([-1.0, 1.0], (2304,)).astype(np.float32))
    hf, xrf = block_attn_res_norm_rht_fast(q1, blks, 2, part, nw, gs)
    href = block_attn_res_fused(q1, blks, 2, part, norm_w=nw)[0]
    xrref = rht_in_2304_fast(href, gs, 1, 8, out_dtype=mx.float16)
    mx.eval(hf, xrf, href, xrref)
    eb1 = float(mx.linalg.norm(hf.astype(mx.float32) - href) / mx.linalg.norm(href))
    eb2 = float(mx.linalg.norm(xrf.astype(mx.float32) - xrref.astype(mx.float32)) / mx.linalg.norm(xrref.astype(mx.float32)))
    assert eb1 < 1e-3 and eb2 < 1e-3, f"bar_norm_rht fail: {eb1}, {eb2}"
    print(f"  PASS block_attn_res_norm_rht_fast: rel_err_h={eb1:.2e}, rel_err_rot={eb2:.2e}")

    msg1 = mx.array(rng.standard_normal((8, 2304)).astype(np.float32))
    fgmg = mx.array(rng.standard_normal((8, 4608)).astype(np.float32)).astype(mx.bfloat16)
    mf_h, mf_r = msg_blend_norm_rht_fast(part, msg1, fgmg, nw, gs)
    mref = msg_blend_norm_fused(part, msg1, fgmg, nw)
    mrref = rht_in_2304_fast(mref, gs, 1, 8, out_dtype=mx.float16)
    mx.eval(mf_h, mf_r, mref, mrref)
    em1 = float(mx.linalg.norm(mf_h.astype(mx.float32) - mref) / mx.linalg.norm(mref))
    em2 = float(mx.linalg.norm(mf_r.astype(mx.float32) - mrref.astype(mx.float32)) / mx.linalg.norm(mrref.astype(mx.float32)))
    assert em1 < 1e-3 and em2 < 1e-3, f"msg_blend_norm_rht fail: {em1}, {em2}"
    print(f"  PASS msg_blend_norm_rht_fast: rel_err_h={em1:.2e}, rel_err_rot={em2:.2e}")

    # 5. Dynamic KV sconv4 + norm fused
    T = 8
    k_prev = mx.array(rng.standard_normal((1, 3, 1024)).astype(np.float32))
    v_prev = mx.array(rng.standard_normal((1, 3, 1024)).astype(np.float32))
    k_raw = mx.array(rng.standard_normal((T, 1024)).astype(np.float32))
    v_raw = mx.array(rng.standard_normal((T, 1024)).astype(np.float32))
    k_in = mx.array(rng.standard_normal((T, 2304)).astype(np.float32))
    v_in = mx.array(rng.standard_normal((T, 2304)).astype(np.float32))
    k_st = mx.array(rng.standard_normal((4, 1024)).astype(np.float32))
    v_st = mx.array(rng.standard_normal((4, 1024)).astype(np.float32))
    k_pr = mx.array(rng.standard_normal((32, 2304)).astype(np.float32))
    v_pr = mx.array(rng.standard_normal((32, 2304)).astype(np.float32))
    kvf, knp, vnp = kv_dyn_sconv4_norm_fused(k_prev, k_raw, k_in, k_st, k_pr.astype(mx.float16), v_prev, v_raw, v_in, v_st, v_pr.astype(mx.float16), T, 22.6274)
    kf, vf = kvf[0], kvf[1]
    # Reference
    k_ctx = mx.concatenate([k_prev, k_raw[None, :, :]], axis=1)
    v_ctx = mx.concatenate([v_prev, v_raw[None, :, :]], axis=1)
    k_dw = k_st.T.reshape(1, 1, 8, 128, 4) + (k_in[None, :, :] @ k_pr.T).reshape(1, T, 8, 1, 4)
    v_dw = v_st.T.reshape(1, 1, 8, 128, 4) + (v_in[None, :, :] @ v_pr.T).reshape(1, T, 8, 1, 4)
    k_acc = (sum(k_ctx[:, (3 - lg) : (3 - lg + T)].reshape(1, T, 8, 128) * k_dw[..., lg] for lg in range(4)) + k_raw.reshape(1, T, 8, 128)) / 3.0
    v_acc = (sum(v_ctx[:, (3 - lg) : (3 - lg + T)].reshape(1, T, 8, 128) * v_dw[..., lg] for lg in range(4)) + v_raw.reshape(1, T, 8, 128)) / 3.0
    kn = mx.sqrt(mx.sum(k_acc * k_acc, axis=-1, keepdims=True))
    k_ref = (k_acc * mx.minimum(22.6274 / (kn + 1e-6), 1.0))[0].transpose(1, 0, 2)
    v_ref = mx.fast.rms_norm(v_acc, None, 1e-6)[0].transpose(1, 0, 2)
    mx.eval(kf, vf, k_ref, v_ref, knp, vnp)
    ek = float(mx.linalg.norm(kf.astype(mx.float32) - k_ref) / mx.linalg.norm(k_ref))
    ev_err = float(mx.linalg.norm(vf.astype(mx.float32) - v_ref) / mx.linalg.norm(v_ref))
    assert ek < 2e-3 and ev_err < 2e-3, f"kv_dyn_sconv4_norm fail: ek={ek}, ev={ev_err}"
    print(f"  PASS kv_dyn_sconv4_norm_fused (unified KV): rel_err_k={ek:.2e}, rel_err_v={ev_err:.2e}")

    print("ALL fast_kernels selftests PASSED!", flush=True)


if __name__ == "__main__":
    _selftest()
