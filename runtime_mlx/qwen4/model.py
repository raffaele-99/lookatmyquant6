"""High-efficiency Apple Silicon MLX / Metal 4 inference engine for LookAtMyQuant
`qwen4-packed-1` and `qwen4-packed-1-split` models.

Performance architecture (zero accuracy compromise, exact parity with `runtime_cuda.qwen4`):
  - Tiled sparse attention and chunked prompt evaluation with bounded intermediate storage
  - Fused Metal 4 `DenseStage` across `QKV+Z`, `Q+K+V`, `shared gate+up`, `PLE key+value`, `hc_dn/up`,
    and the entire 248K-row bucketed `lm_head` (1 Metal 4 launch instead of 11!)
  - Single-launch multi-format `UnifiedMoESide` + batched Metal RHT across all 8 active experts (E=256)
    on whole-RAM builds, plus 4096B-aligned `os.pread` + 256 MB LRU cold-expert cache for Stage 5/6 splits
  - Pre-allocated static KV + QSA compressed-group + GDN + PLE caches
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import time
import weakref
from functools import lru_cache
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from runtime_cuda.format_metadata import CUSTOM_RTR_FORMATS, e4m3_table_np
from runtime_cuda.qwen4.codec import (
    ColdExpertBlobStore,
    E2M1_NP,
    ID_TO_FMT,
    PERIODIC_RTR_KSEQ,
    PLETableReader,
    Qwen4Config,
    SplitRouters,
    compute_qwen4_ngram_ids_np,
    expert_lut_overrides,
    expert_slab_formats,
    decode_trellis_np,
    fwht_pow2_np,
    h16_matrix_np,
    is_rtr_fmt,
    normalize_qwen4_kv,
    resolve_ple_table_dir,
    unpack_lm_codes_np,
    unpack_signs_np,
)
from runtime_cuda.qwen4.embedding import StreamingEmbedding

from .. import lamq as L
from ..vision_common import IMAGE_TOKEN_ID
from ..prompt_cache_disk import (
    CACHE_FORMAT_VERSION,
    MAX_DELTA_CHAIN,
    CudaPromptCache,
    _atomic_save_mlx,
    _atomic_write_json,
)
from ..inkling.fast_kernels import (
    DenseStage,
    FMT_ID as FK_FMT_ID,
    UnifiedMoESide,
    _is_m4,
    _lut_inputs,
    _make_moe_plan_only_kernel,
    _make_unified_moe_kernel,
    _moe_kernel_fids,
    _moe_scalar_fids,
    _u32,
    build_fast_luts,
    compute_moe_sorted_offsets,
)
from ..inkling.kernels import trellis_dense_matmul
from ..inkling.model import logits_to_probs

if TYPE_CHECKING:
    from .mtp import Qwen4NativeMTPCacheMLX, Qwen4NativeMTPMLX

_FAST_DENSE_FMTS = {*PERIODIC_RTR_KSEQ, "lm6", "lm8"}
_FAST_MOE_FMTS = {*PERIODIC_RTR_KSEQ, "nvfp4r"}

_E2M1_MX: mx.array | None = None
_E4M3_MX: mx.array | None = None
_H16_MX: mx.array | None = None


def _nvfp4_luts_mx() -> tuple[mx.array, mx.array, mx.array]:
    global _E2M1_MX, _E4M3_MX, _H16_MX
    if _E2M1_MX is None:
        _E2M1_MX = mx.array(E2M1_NP, dtype=mx.float32)
        _E4M3_MX = mx.array(e4m3_table_np(), dtype=mx.float32)
        _H16_MX = mx.array(h16_matrix_np(), dtype=mx.float32)
    return _E2M1_MX, _E4M3_MX, _H16_MX


def _u32_view(arr: mx.array, m: int) -> mx.array:
    return arr.view(mx.uint32).reshape(m, -1)


_ROT_P_CACHE: dict[tuple[int, bool], tuple[int, int, mx.array]] = {}


def _rot_apply_vec(x: mx.array, signs: mx.array, transpose: bool = False, mask: mx.array | None = None) -> mx.array:
    """Single-launch Metal normalized randomized Hadamard (`x`: `[..., n]`, `signs`: `[n]` or `[S, n]`)."""
    n = x.shape[-1]
    key = (n, transpose)
    ent = _ROT_P_CACHE.get(key)
    if ent is None:
        A, p = L._factor(n)
        P = np.ones((1, 1), dtype=np.float32) if p == 1 else (
            np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32) if p == 2 else L._paley(p - 1).astype(np.float32)
        )
        Pm = mx.array((P.T if transpose else P).reshape(-1))
        ent = _ROT_P_CACHE[key] = (A, p, Pm)
    A, p, Pm = ent
    return L.rot_apply(x.astype(mx.float32), signs.astype(mx.float32), Pm, A, p, transpose, mask)


def _rotate_expert_output(y, eids, signs, mask):
    if signs is None:
        return y
    return _rot_apply_vec(y, signs[eids], transpose=True, mask=mask[eids] if mask is not None else None)


def _block16_rht_in_mx(x: mx.array, s_blk: mx.array) -> mx.array:
    _, _, H16 = _nvfp4_luts_mx()
    orig = x.shape
    n = orig[-1]
    if s_blk.ndim == 2:
        xb = x.astype(mx.float32).reshape(orig[0], n // 16, 16) * s_blk.astype(mx.float32)[:, None, :]
    else:
        xb = x.astype(mx.float32).reshape(-1, n // 16, 16) * s_blk.astype(mx.float32)[None, None, :]
    return (xb @ H16.T).reshape(orig)


@mx.compile
def _rms_norm_plain_c(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (out * (1.0 + weight.astype(mx.float32))).astype(dt)


@mx.compile
def _rms_norm_group_c(x: mx.array, weight: mx.array, eps: float, group_size: int) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    orig = xf.shape
    xg = xf.reshape(*orig[:-1], -1, group_size)
    out = (xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + eps)).reshape(orig)
    return (out * (1.0 + weight.astype(mx.float32))).astype(dt)


def qwen4_rms_norm_mx(x: mx.array, weight: mx.array, eps: float = 1e-6, group_size: int | None = None) -> mx.array:
    if group_size is not None:
        return _rms_norm_group_c(x, weight, eps, group_size)
    return _rms_norm_plain_c(x, weight, eps)


@mx.compile
def _rms_norm_gated_sig_c(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(dt) * weight
    return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(dt)


@mx.compile
def _rms_norm_gated_silu_c(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    dt = x.dtype
    xf = x.astype(mx.float32)
    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(dt) * weight
    return (out.astype(mx.float32) * nn.silu(gate.astype(mx.float32))).astype(dt)


def qwen4_rms_norm_gated_mx(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float = 1e-6, activation: str = "sigmoid"
) -> mx.array:
    if activation == "sigmoid":
        return _rms_norm_gated_sig_c(x, gate, weight, eps)
    return _rms_norm_gated_silu_c(x, gate, weight, eps)


@mx.compile
def _hc_silu_div_c(x: mx.array, inv_c: float) -> mx.array:
    return nn.silu(x * inv_c)


@mx.compile
def _hc_mix_c(up_out: mx.array, h_norm: mx.array, hc_count: int, hidden_size: int) -> mx.array:
    w = mx.sigmoid(up_out).reshape(*h_norm.shape[:-1], hc_count, hidden_size)
    return mx.mean(w * h_norm.reshape(*h_norm.shape[:-1], hc_count, hidden_size), axis=-2)


@mx.compile
def _hc_inj_c(raw: mx.array, inv_c: float) -> mx.array:
    return 2.0 * mx.sigmoid(raw * inv_c)


@mx.compile
def _hc_q_body_c(h_norm: mx.array, wq_d: mx.array, sc_d: mx.array, bi_d: mx.array,
                 wq_u: mx.array, sc_u: mx.array, bi_u: mx.array,
                 down_m: int, inv_hc: float, hc_count: int, hidden_size: int, bits: int):
    dn_all = mx.quantized_matmul(h_norm, wq_d, sc_d, bi_d, transpose=True, group_size=64, bits=bits)
    mix_w = nn.silu(dn_all[..., :down_m] * inv_hc)
    up_out = mx.quantized_matmul(mix_w, wq_u, sc_u, bi_u, transpose=True, group_size=64, bits=bits)
    w = mx.sigmoid(up_out).reshape(*h_norm.shape[:-1], hc_count, hidden_size)
    mixed = mx.mean(w * h_norm.reshape(*h_norm.shape[:-1], hc_count, hidden_size), axis=-2)
    inj = 2.0 * mx.sigmoid(dn_all[..., down_m:] * inv_hc)
    return mixed, inj


# Fused HC residual combine + next group-2048 RMSNorm in 1 Metal launch (exact bfloat16 parity!)
_QWEN4_HC_COMBINE_NORM_SRC = """
    const uint blk = threadgroup_position_in_grid.x; // token * 4 + c
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint t = blk >> 2u;
    const uint c = blk & 3u;
    const float inj_v = (float)inj[t * 4u + c];
    const ulong h_off = (ulong)blk * 2048u;
    const ulong d_off = (ulong)t * 2048u;
    const ulong w_off = (ulong)c * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint idx = tid + k * 256u;
        bfloat16_t vb = (bfloat16_t)((float)hyper_in[h_off + idx] + (float)delta[d_off + idx] * inj_v);
        h_out[h_off + idx] = vb;
        float vf = (float)vb;
        vals[k] = vf;
        ss += vf * vf;
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 8u; i++) ss += red[i];
    const float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint idx = tid + k * 256u;
        h_norm_out[h_off + idx] = (bfloat16_t)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
    }
"""
_q4_hc_combine_norm_k = mx.fast.metal_kernel(
    name="qwen4_hc_combine_norm_2048",
    input_names=["hyper_in", "delta", "inj", "norm_w"],
    output_names=["h_out", "h_norm_out"],
    source=_QWEN4_HC_COMBINE_NORM_SRC,
)

# Fast WHT-2048 Metal kernel for MoE RHT_gu [T, 2048] -> float16 (exact parity!)
_QWEN4_RHT2048_SRC = """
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
_q4_rht2048_k = mx.fast.metal_kernel(
    name="qwen4_rht2048_f16",
    input_names=["x", "signs"],
    output_names=["y"],
    source=_QWEN4_RHT2048_SRC,
)

# Multi-sign WHT-2048 directly into [nm, T, 2048] float16 for bucketed lm_head (zero broadcast/transpose copy!)
_QWEN4_RHT2048_MULTI_SRC = """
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
_q4_rht2048_multi_k = mx.fast.metal_kernel(
    name="qwen4_rht2048_multi_f16",
    input_names=["x", "signs", "meta"],
    output_names=["y"],
    source=_QWEN4_RHT2048_MULTI_SRC,
)

# Fused SwiGLU(1024->512) + gather(s_dn[eid]) + WHT-512 -> float16 directly from float32 gu_y!
_QWEN4_SWIGLU_RHT512_SRC = """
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
_q4_swiglu_rht512_k = mx.fast.metal_kernel(
    name="qwen4_swiglu_rht512_f16",
    input_names=["gu", "s_dn", "eids"],
    output_names=["y"],
    source=_QWEN4_SWIGLU_RHT512_SRC,
)


@mx.compile
def _hc_combine_c(hyper_in: mx.array, delta: mx.array, inj: mx.array) -> mx.array:
    return hyper_in + (mx.expand_dims(delta, axis=-2) * mx.expand_dims(inj, axis=-1)).reshape(hyper_in.shape)


@mx.compile
def _pc_swiglu_c(gu: mx.array, inter: int) -> mx.array:
    return nn.silu(gu[..., :inter]) * gu[..., inter:]


@mx.compile
def _fa_gate_c(attn_out: mx.array, gate: mx.array) -> mx.array:
    return attn_out * mx.sigmoid(gate)


@mx.compile
def _moe_route_c(x: mx.array, router_w: mx.array, k: int, kth: int, norm_topk: bool):
    logits = x.astype(mx.float32) @ router_w.T
    probs = mx.softmax(logits, axis=-1)
    part = mx.argpartition(-probs, kth, axis=-1)[:, :k]
    top_w = mx.take_along_axis(probs, part, axis=-1)
    if norm_topk:
        top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)
    return part, top_w


@mx.compile
def _moe_reduce_c(dn_out: mx.array, top_w: mx.array, sh: mx.array, N: int, k: int, H: int) -> mx.array:
    routed = mx.sum(dn_out.reshape(N, k, H) * mx.expand_dims(top_w, axis=-1), axis=1).astype(sh.dtype)
    return routed + sh


@mx.compile
def _rope_single_c(q: mx.array, cos: mx.array, sin: mx.array, axis: int) -> mx.array:
    c = mx.expand_dims(cos, axis=axis)
    s = mx.expand_dims(sin, axis=axis)
    rd = c.shape[-1]
    h = rd // 2
    qr, qn = q[..., :rd], q[..., rd:]
    qr_rot = mx.concatenate([-qr[..., h:], qr[..., :h]], axis=-1)
    return mx.concatenate([(qr * c) + (qr_rot * s), qn], axis=-1)


@mx.compile
def _rope_pair_c(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, axis: int):
    c = mx.expand_dims(cos, axis=axis)
    s = mx.expand_dims(sin, axis=axis)
    rd = c.shape[-1]
    h = rd // 2
    qr, qn = q[..., :rd], q[..., rd:]
    qr_rot = mx.concatenate([-qr[..., h:], qr[..., :h]], axis=-1)
    kr, kn = k[..., :rd], k[..., rd:]
    kr_rot = mx.concatenate([-kr[..., h:], kr[..., :h]], axis=-1)
    return (
        mx.concatenate([(qr * c) + (qr_rot * s), qn], axis=-1),
        mx.concatenate([(kr * c) + (kr_rot * s), kn], axis=-1),
    )


def _apply_partial_rope_mx(q: mx.array, k: mx.array | None, cos: mx.array, sin: mx.array, axis: int = 1):
    if k is None:
        return _rope_single_c(q, cos, sin, axis)
    return _rope_pair_c(q, k, cos, sin, axis)


# ---------------------------------------------------------------------------
# 3-kernel fused Metal GatedDeltaNet for T=1 decode (supports sigmoid & silu)
# ---------------------------------------------------------------------------
_QWEN4_GDN_PRE_SRC = """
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

_QWEN4_GDN_STEP_SRC = """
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

_QWEN4_GDN_POST_SRC = """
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

_q4_gdn_pre_k = mx.fast.metal_kernel(
    name="qwen4_gdn_pre", input_names=["qkv", "cs", "w"], output_names=["out", "cs_out"], source=_QWEN4_GDN_PRE_SRC
)
_q4_gdn_step_k = mx.fast.metal_kernel(
    name="qwen4_gdn_step",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_QWEN4_GDN_STEP_SRC,
)

_QWEN4_GDN_PRE_MULTI_SRC = """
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

_QWEN4_GDN_STEP_MULTI_SRC = """
    // Fused multi-step GDN recurrence for T_STEPS tokens keeping state S in registers (1 DRAM read + 1 DRAM write!).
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

_QWEN4_GDN_PRE_DYN_SRC = """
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

_QWEN4_GDN_STEP_DYN_SRC = """
    // Fused dynamic-T GDN recurrence for prefill chunks keeping state S in registers (1 DRAM read + 1 write!).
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

_q4_gdn_pre_multi_k = mx.fast.metal_kernel(
    name="qwen4_gdn_pre_multi",
    input_names=["qkv", "cs", "w"],
    output_names=["out", "cs_out", "cs_hist"],
    source=_QWEN4_GDN_PRE_MULTI_SRC,
)
_q4_gdn_step_multi_k = mx.fast.metal_kernel(
    name="qwen4_gdn_step_multi",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in"],
    output_names=["y", "state_out"],
    source=_QWEN4_GDN_STEP_MULTI_SRC,
)
_q4_gdn_pre_dyn_k = mx.fast.metal_kernel(
    name="qwen4_gdn_pre_dyn",
    input_names=["qkv", "cs", "w", "t_meta"],
    output_names=["out", "cs_out"],
    source=_QWEN4_GDN_PRE_DYN_SRC,
)
_q4_gdn_step_dyn_k = mx.fast.metal_kernel(
    name="qwen4_gdn_step_dyn",
    input_names=["x", "a_p", "b_p", "A_exp_neg", "dt_bias", "state_in", "t_meta"],
    output_names=["y", "state_out"],
    source=_QWEN4_GDN_STEP_DYN_SRC,
)
_q4_gdn_post_ks: dict[tuple[float, bool], Any] = {}


def _get_q4_gdn_post_k(eps: float, gate_sigmoid: bool):
    key = (eps, gate_sigmoid)
    k = _q4_gdn_post_ks.get(key)
    if k is None:
        src = _QWEN4_GDN_POST_SRC.replace("EPS", f"{eps!r}f").replace("GATE_SIGMOID", "1" if gate_sigmoid else "0")
        k = mx.fast.metal_kernel(
            name=f"qwen4_gdn_post_{int(gate_sigmoid)}_{len(_q4_gdn_post_ks)}",
            input_names=["y", "z", "w"],
            output_names=["out"],
            source=src,
        )
        _q4_gdn_post_ks[key] = k
    return k


def _can_use_dense_stage_mx(fmt: str, n: int) -> bool:
    return (fmt in _FAST_DENSE_FMTS) and (n >= 256) and ((n % 256) == 0)


def _dense_stage_item(fmt, m, tensors, luts):
    item = {"fmt": fmt, "m": m, "codes": tensors["codes"], "scales": tensors["scales"]}
    if fmt in ("lm6", "lm8"):
        item["levels"] = tensors.get("lut", luts.get(fmt))
    elif "lut" in tensors:
        item["lut"] = tensors["lut"]
    return item


class _Qwen4DenseStage(DenseStage):
    def matmul_rotated_f16(self, x_rot_f16, T, W_cached=None):
        # The 2..8-row and prefill kernels decode weights at different precision.
        # On Apple Silicon, padding T=2..8 to 16 wastes up to 4x work during MTP verification.
        if 1 < T <= 8 and os.environ.get("LAMQ_QWEN4_FAST_T4", "1") == "0":
            pad = [(0, 0)] * x_rot_f16.ndim
            pad[-2] = (0, 16 - T)
            return super().matmul_rotated_f16(mx.pad(x_rot_f16, pad), 16, W_cached)[:T]
        return super().matmul_rotated_f16(x_rot_f16, T, W_cached)


def _dense_linear(x: mx.array, w: mx.array) -> mx.array:
    # Use the same matrix-tile accumulation for short tails and full prefill
    # chunks. Metal's single-vector kernel can round a BF16 result differently.
    rows = x.reshape(-1, x.shape[-1])
    n = rows.shape[0]
    if n < 16 and os.environ.get("LAMQ_QWEN4_FAST_T4", "1") == "0":
        rows = mx.pad(rows, [(0, 16 - n), (0, 0)])
    return (rows @ w.T)[:n].reshape(*x.shape[:-1], w.shape[0])


def _steering_linear(x: mx.array, weight: mx.array) -> mx.array:
    if weight.dtype == x.dtype:
        return x @ weight.T
    return (x.astype(weight.dtype) @ weight.T).astype(x.dtype)


def _packed_matvec_mx(
    x: mx.array,
    fmt: str,
    codes: mx.array,
    scales: mx.array | None,
    lut: mx.array | None,
    m: int,
    n: int,
    s_in: mx.array | None = None,
    s_out: mx.array | None = None,
    block_scales: mx.array | None = None,
    outer: mx.array | None = None,
    s_blk: mx.array | None = None,
    pre_rotated: bool = False,
    dense_stage: DenseStage | None = None,
) -> mx.array:
    """Compute `x @ W.T` on Apple Silicon Metal using `DenseStage` or `lamq` kernels."""
    orig = x.shape[:-1]
    x2 = x.reshape(-1, n)
    T = x2.shape[0]
    dt = x.dtype

    if fmt == "fp16":
        return _dense_linear(x2, codes.astype(dt)).reshape(*orig, m)

    if fmt == "nvfp4r":
        e2m1, e4m3, _ = _nvfp4_luts_mx()
        xr = _block16_rht_in_mx(x2, s_blk)
        c = codes.astype(mx.uint32)
        lo = e2m1[c & 0xF]
        hi = e2m1[c >> 4]
        vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
        bs = e4m3[block_scales.astype(mx.uint32)]
        W = (vals * bs[..., None]).reshape(m, n) * outer.astype(mx.float32).reshape(1, 1)
        return _dense_linear(xr, W).astype(dt).reshape(*orig, m)

    xr = x2 if pre_rotated else _rot_apply_vec(x2, s_in, transpose=False)
    if dense_stage is not None:
        y = dense_stage.matmul_rotated_f16(xr.astype(mx.float16), T)
    elif fmt in CUSTOM_RTR_FORMATS:
        y = trellis_dense_matmul(
            xr.astype(mx.float32), _u32_view(codes, m), scales.astype(mx.float16), lut.astype(mx.float16),
            m, n, k=fmt, g=1, lut_entries=4096, hash_mult=0,
        )
    else:
        cw = _u32_view(codes, m)
        sc = scales.astype(mx.float16)
        # Keep the decoded weights and dot-product precision identical when
        # routing sends different numbers of tokens to an expert in each chunk.
        trellis = is_rtr_fmt(fmt)
        bits = PERIODIC_RTR_KSEQ[fmt][0] if trellis else int(fmt[2:])
        gemm = L.tr_gemm_few if trellis else L.lm_gemm_few
        xr = xr.astype(mx.float16)
        tiles = [gemm(xr[i:i + L.GEMM_MAX_T], cw, lut, sc, m, n, bits)
                 for i in range(0, T, L.GEMM_MAX_T)]
        y = tiles[0] if len(tiles) == 1 else mx.concatenate(tiles)

    if s_out is not None:
        y = _rot_apply_vec(y, s_out, transpose=True)
    return y.astype(dt).reshape(*orig, m)


class PackedQwen4LinearMLX:
    def __init__(
        self,
        fmt: str,
        shape: tuple[int, int],
        tensors: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array] | None = None,
        lora_A: mx.array | None = None,
        lora_B: mx.array | None = None,
        row_scale: mx.array | None = None,
    ):
        self.fmt = fmt
        self.m, self.n = int(shape[0]), int(shape[1])
        self.lut = tensors.get("lut", luts.get(fmt))
        self.codes = tensors["dense" if fmt == "fp16" else "codes"]
        self.scales = tensors.get("scales")
        self.s_in = tensors.get("s_in")
        self.s_out = tensors.get("s_out")
        self.block_scales = tensors.get("block_scales")
        self.outer = tensors.get("outer")
        self.s_blk = tensors.get("s_blk")
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.row_scale = row_scale

        self._stage: DenseStage | None = None
        self._stage_item = _dense_stage_item(fmt, self.m, tensors, luts) if _can_use_dense_stage_mx(fmt, self.n) else None
        if fast_luts is not None and self._stage_item is not None:
            self._stage = _Qwen4DenseStage([self._stage_item], self.n, fast_luts)
            self._use_stage_storage(self._stage.codes, self._stage.scales)

    def _use_stage_storage(self, padded_codes, scales):
        # Keep individual projection and Q8 repack entry points usable as views
        # of the owning stage. DenseStage appends four read-ahead words.
        words = padded_codes[:-4].reshape(self.m, -1)
        self.codes = words.view(mx.uint8) if self.fmt in ("lm6", "lm8") else words
        self.scales = scales
        self._stage_item.update(codes=self.codes, scales=scales)
        if self._stage is not None:
            self._stage.codes = padded_codes
            self._stage.scales = scales

    def _post(self, y: mx.array, x: mx.array) -> mx.array:
        if self.row_scale is not None:
            y = (y.astype(mx.float32) * self.row_scale.astype(mx.float32)).astype(x.dtype)
        if self.lora_A is not None and self.lora_B is not None:
            dx = _dense_linear(x.astype(mx.float32), self.lora_A.astype(mx.float32))
            y = y + _dense_linear(dx, self.lora_B.astype(mx.float32)).astype(x.dtype)
        return y

    def __call__(self, x: mx.array) -> mx.array:
        y = _packed_matvec_mx(
            x, self.fmt, self.codes, self.scales, self.lut, self.m, self.n,
            s_in=self.s_in, s_out=self.s_out,
            block_scales=self.block_scales, outer=self.outer, s_blk=self.s_blk,
            dense_stage=self._stage,
        )
        return self._post(y, x)


class FusedDenseStageMLX:
    """Fuses 2+ `PackedQwen4LinearMLX` modules sharing identical input width `n` into ONE Metal 4 `DenseStage` launch."""

    def __init__(self, linears: list[PackedQwen4LinearMLX], fast_luts: dict[str, mx.array]):
        self.linears = linears
        self.n = linears[0].n
        self.can_fuse = (
            len(linears) >= 2
            and all(lin._stage_item is not None and lin.n == self.n for lin in linears)
        )
        if self.can_fuse:
            items = [lin._stage_item for lin in linears]
            self.stage = _Qwen4DenseStage(items, self.n, fast_luts)
            word = 0
            for lin, (lo, hi) in zip(linears, self.stage.slices):
                n_words = lin.codes.size // 4 if lin.fmt in ("lm6", "lm8") else lin.codes.size
                lin._use_stage_storage(self.stage.codes[word:word + n_words + 4], self.stage.scales[lo:hi])
                word += n_words
            self.s_in_stack = mx.stack([lin.s_in.astype(mx.float32) for lin in linears], axis=0)  # [n_mats, n]
            self.all_same_m_rot = (len({lin.m for lin in linears}) == 1) and all(lin.s_out is not None for lin in linears)
            self.s_out_stack = mx.stack([lin.s_out.astype(mx.float32) for lin in linears], axis=0) if self.all_same_m_rot else None
            mx.eval(self.s_in_stack)
            if self.s_out_stack is not None:
                mx.eval(self.s_out_stack)
        else:
            self.stage = None
            self.s_in_stack = None
            self.all_same_m_rot = False
            self.s_out_stack = None

    def __call__(self, x: mx.array) -> list[mx.array]:
        if not self.can_fuse:
            return [lin(x) for lin in self.linears]
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.n)
        T = x2.shape[0]
        nm = len(self.linears)
        # Note: L.rot_apply indexes signs by (v % srows), so tile [T, nm, n] -> rot -> transpose [nm, T, n]
        x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.n))
        xr = _rot_apply_vec(x_tnm, self.s_in_stack, transpose=False).transpose(1, 0, 2).astype(mx.float16)
        if self.all_same_m_rot:
            m0 = self.linears[0].m
            y_all = self.stage.matmul_rotated_f16(xr, T)  # [T, nm * m0]
            yr = _rot_apply_vec(y_all.reshape(T, nm, m0), self.s_out_stack, transpose=True)
            return [lin._post(yr[:, idx, :].astype(x.dtype).reshape(*orig, m0), x) for idx, lin in enumerate(self.linears)]
        parts = self.stage.matmul_rotated_f16_parts(xr, T, out_dtype=mx.float32)
        outs = []
        for p, lin in zip(parts, self.linears):
            if lin.s_out is not None:
                p = _rot_apply_vec(p, lin.s_out, transpose=True)
            outs.append(lin._post(p.astype(x.dtype).reshape(*orig, lin.m), x))
        return outs


_QWEN4_HIGH_RAM_BYTES = 28 * 1024**3  # >=32 GB Macs default to GPU-resident embeds + 512-tok prefill chunks


def default_qwen4_prefill_chunk() -> int:
    """Hardware-aware Qwen4 MLX prefill chunk: 256 on <=24 GB Macs, 512 on >=32 GB Macs."""
    try:
        if mx.default_device() == mx.gpu and mx.device_info().get("memory_size", 0) < _QWEN4_HIGH_RAM_BYTES:
            return 256
    except Exception:
        pass
    return 512


def _default_qwen4_gpu_embed(gpu_resident: bool | None = None) -> bool:
    """Resolve whether Qwen4 BF16 embeddings stay GPU-resident (auto: >=28 GB unified memory)."""
    if gpu_resident is not None:
        return bool(gpu_resident)
    env = os.environ.get("LAMQ_QWEN4_GPU_EMBED")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "no", "off")
    try:
        return mx.default_device() == mx.gpu and mx.device_info().get("memory_size", 0) >= _QWEN4_HIGH_RAM_BYTES
    except Exception:
        return False


class PackedQwen4EmbedMLX:
    """Input token embedding; defaults to GPU-resident BF16 on >=32 GB Macs and SSD-streamed on <=24 GB Macs."""

    def __init__(self, packed_dir: Path, luts_np: dict[str, np.ndarray], *, gpu_resident: bool | None = None):
        self.meta = json.loads((packed_dir / "embed_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        path = packed_dir / "embed_packed.safetensors"
        self._gpu_dense: mx.array | None = None
        self._stream = StreamingEmbedding.open_if_dense(path, self.meta)
        if self._stream is not None:
            if _default_qwen4_gpu_embed(gpu_resident):
                st = mx.load(str(path))
                self._gpu_dense = st["b0.dense"].astype(mx.bfloat16)
                mx.eval(self._gpu_dense)
                self._stream.close()
                self._stream = None
            return
        st = mx.load(str(path))
        self.row_to_bucket = np.array(st["row_to_bucket"], dtype=np.uint8)
        self.row_to_local = np.array(st["row_to_local"], dtype=np.int32)
        self.buckets: list[dict[str, Any]] = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            d: dict[str, Any] = {"fmt": fmt}
            if fmt == "fp16":
                d["dense"] = np.array(st[f"b{kb}.dense"].astype(mx.float32), dtype=np.float32)
            else:
                d["codes"] = np.array(st[f"b{kb}.codes"])
                d["scales"] = np.array(st[f"b{kb}.scales"].astype(mx.float16), dtype=np.float16)
                d["s_in"] = np.array(st[f"b{kb}.s_in"], dtype=np.float32)
                key = f"b{kb}.lut"
                d["lut"] = np.array(st[key], dtype=np.float32) if key in st else luts_np[fmt]
            self.buckets.append(d)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()

    def lookup_gpu(self, ids_mx: mx.array) -> mx.array:
        """Pure-GPU gather when dense 16-bit embeddings are resident in unified memory."""
        assert self._gpu_dense is not None
        return self._gpu_dense[ids_mx]

    def lookup(self, ids_np: np.ndarray | mx.array) -> mx.array:
        """Decode rows, preserving the stored precision of dense 16-bit embeddings."""
        if self._gpu_dense is not None:
            ids_mx = ids_np if isinstance(ids_np, mx.array) else mx.array(np.asarray(ids_np, dtype=np.int32), dtype=mx.int32)
            return self._gpu_dense[ids_mx]
        ids_np = np.asarray(ids_np)
        if self._stream is not None:
            return mx.array(self._stream.lookup(ids_np))
        flat = ids_np.reshape(-1)
        out_np = np.empty((len(flat), self.D), dtype=np.float32)
        b_ids = self.row_to_bucket[flat]
        locs = self.row_to_local[flat]
        for kb in np.unique(b_ids):
            mask = b_ids == kb
            pos = np.flatnonzero(mask)
            loc = locs[mask]
            bk = self.buckets[int(kb)]
            fmt = bk["fmt"]
            if fmt == "fp16":
                rows = bk["dense"][loc]
            else:
                c = bk["codes"][loc]
                s = bk["scales"][loc]
                if is_rtr_fmt(fmt):
                    Q = decode_trellis_np(c, s, bk["lut"], self.D, fmt)
                else:
                    idx = unpack_lm_codes_np(c, self.D, int(fmt[2:]))
                    Q = bk["lut"][idx] * s.astype(np.float32)[:, None]
                rows = fwht_pow2_np(Q) * bk["s_in"][None, :]
            out_np[pos] = rows
        return mx.array(out_np, dtype=mx.bfloat16).reshape(*ids_np.shape, self.D)

    def lookup_np(self, ids_np: np.ndarray) -> mx.array:
        """Return BF16 model activations."""
        return self.lookup(ids_np).astype(mx.bfloat16)

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.lookup_np(np.array(input_ids, dtype=np.int64))


class PackedQwen4LMHeadMLX:
    """Bucketed 248K `lm_head` fused into ONE Metal 4 `DenseStage` launch (+ tiny FP16 special-token slice)."""

    def __init__(self, packed_dir: Path, luts: dict[str, mx.array], fast_luts: dict[str, mx.array]):
        self.meta = json.loads((packed_dir / "head_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        st = mx.load(str(packed_dir / "head_packed.safetensors"))
        self.buckets: list[dict[str, Any]] = []
        order_parts = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            order_parts.append(np.array(st[f"b{kb}.rows"], dtype=np.int64))
            d: dict[str, Any] = {"fmt": fmt, "m": int(bm["rows"])}
            if fmt == "fp16":
                d["dense"] = st[f"b{kb}.dense"]
            else:
                d["codes"] = st[f"b{kb}.codes"]
                d["scales"] = st[f"b{kb}.scales"]
                d["s_in"] = st[f"b{kb}.s_in"]
                if f"b{kb}.lut" in st:
                    d["lut"] = st[f"b{kb}.lut"]
            self.buckets.append(d)

        full_order = np.concatenate(order_parts, axis=0)
        inv = np.empty(self.V, dtype=np.int32)
        inv[full_order] = np.arange(self.V, dtype=np.int32)
        self.inv_perm = mx.array(inv, dtype=mx.int32)

        # Optional native MLX quantized repack for lm_head (eliminates 11x RHT + inv_perm)
        head_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_HEAD", "0"))
        self._repacked_q: tuple[mx.array, mx.array, mx.array, int] | None = None
        if head_bits in (6, 8) and (self.D % 64) == 0:
            w_parts = []
            for b in self.buckets:
                fmt = b["fmt"]
                if fmt == "fp16":
                    wb = b["dense"].astype(mx.float32)
                elif _can_use_dense_stage_mx(fmt, self.D):
                    st_tmp = DenseStage([_dense_stage_item(fmt, b["m"], b, luts)], self.D, fast_luts)
                    wb = st_tmp.dequant_f16().astype(mx.float32)
                    del st_tmp
                elif fmt.startswith("lm"):
                    cw = _u32_view(b["codes"], b["m"])
                    lut_b = b.get("lut", luts.get(fmt))
                    wb = L.lm_dequant(cw, lut_b, b["scales"].astype(mx.float16), b["m"], self.D, int(fmt[2:]), dtype=mx.float16).astype(mx.float32)
                else:
                    raise ValueError(f"Unsupported lm_head repack fmt={fmt}")
                if "s_in" in b:
                    wb = _rot_apply_vec(wb, b["s_in"].astype(mx.float32), transpose=True)
                w_parts.append(wb.astype(mx.bfloat16))
                mx.eval(w_parts[-1])
            w_all = mx.concatenate(w_parts, axis=0)[self.inv_perm]
            del w_parts
            wq, sc, bi = mx.quantize(w_all, group_size=64, bits=head_bits)
            del w_all
            mx.eval(wq, sc, bi)
            self._repacked_q = (wq, sc, bi, head_bits)
            self.buckets.clear()
            self._fast_groups = []
            return

        # Fuse ALL contiguous eligible quantized buckets into ONE Metal 4 DenseStage launch!
        self._fast_groups: list[dict[str, Any]] = []
        cur_q: list[dict[str, Any]] = []

        def _flush() -> None:
            if not cur_q:
                return
            items = [_dense_stage_item(b["fmt"], b["m"], b, luts) for b in cur_q]
            st_g = _Qwen4DenseStage(items, self.D, fast_luts)
            s_in_g = mx.stack([b["s_in"].astype(mx.float32) for b in cur_q], axis=0)
            mx.eval(s_in_g)
            self._fast_groups.append({
                "kind": "stage",
                "stage": st_g,
                "s_in": s_in_g,
                "n_mats": len(cur_q),
                "bucket_rows": [int(b["m"]) for b in cur_q],
            })
            for bucket in cur_q:
                # The stage owns these buckets for decode and prefill alike.
                for key in ("codes", "scales", "s_in", "lut"):
                    bucket.pop(key, None)
            cur_q.clear()

        for b in self.buckets:
            if _can_use_dense_stage_mx(b["fmt"], self.D):
                cur_q.append(b)
            else:
                _flush()
                self._fast_groups.append({"kind": "single", "bucket": b})
        _flush()
        mx.eval(self.inv_perm)

        # Lossless draft-only frequency-bucket pruning (0 extra weight RAM!):
        # Buckets 0..9 hold the 65,812 hottest tokens (~98-100% coverage) in ~90 MB vs 385 MB full head!
        n_draft_bk = int(os.environ.get("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "10"))
        self._draft_cfg: tuple[int, int, mx.array] | None = None
        if (
            n_draft_bk >= 2
            and len(self._fast_groups) == 2
            and self._fast_groups[0]["kind"] == "single"
            and self._fast_groups[1]["kind"] == "stage"
            and n_draft_bk < len(self.buckets)
        ):
            stage_mats = n_draft_bk - 1
            stage_rows = sum(self._fast_groups[1]["bucket_rows"][:stage_mats])
            total_draft = int(self._fast_groups[0]["bucket"]["m"]) + stage_rows
            d_ids = mx.array(full_order[:total_draft], dtype=mx.int32)
            mx.eval(d_ids)
            self._draft_cfg = (stage_mats, stage_rows, d_ids)

    @property
    def can_draft_vocab(self) -> bool:
        return self._draft_cfg is not None and self._repacked_q is None

    def draft_logits(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Fast T=1 draft-only logits over the top frequency buckets (zero inv_perm, zero extra weight RAM)."""
        assert self._draft_cfg is not None
        stage_mats, stage_rows, d_ids = self._draft_cfg
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        assert x2.shape[0] == 1
        bk0 = self._fast_groups[0]["bucket"]
        y0 = _packed_matvec_mx(
            x2, bk0["fmt"], bk0["dense"] if bk0["fmt"] == "fp16" else bk0["codes"],
            bk0.get("scales"), bk0.get("lut", self.luts.get(bk0["fmt"])),
            bk0["m"], self.D, s_in=bk0.get("s_in"),
        )
        g1 = self._fast_groups[1]
        s_sub = g1["s_in"][:stage_mats]
        if self.D == 2048 and x2.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
            xr = _q4_rht2048_multi_k(
                inputs=[x2, s_sub, _u32(1)],
                grid=(stage_mats * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(stage_mats, 1, 2048)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (1, stage_mats, self.D))
            xr = _rot_apply_vec(x_tnm, s_sub, transpose=False).transpose(1, 0, 2).astype(mx.float16)
        y1 = g1["stage"].matmul_rotated_f16_prefix(xr, stage_mats, stage_rows)
        y = mx.concatenate([y0.astype(mx.float32), y1], axis=-1)
        return y.reshape(*orig, y.shape[-1]), d_ids

    def __call__(self, x: mx.array) -> mx.array:
        if self._repacked_q is not None:
            wq, sc, bi, bits = self._repacked_q
            orig = x.shape[:-1]
            x2 = x.reshape(-1, self.D)
            y = mx.quantized_matmul(x2, wq, sc, bi, transpose=True, group_size=64, bits=bits)
            return y.astype(mx.float32).reshape(*orig, self.V)
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        T = x2.shape[0]
        parts = []
        for g in self._fast_groups:
            if g["kind"] == "stage":
                nm = g["n_mats"]
                if self.D == 2048 and x2.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
                    xr = _q4_rht2048_multi_k(
                        inputs=[x2, g["s_in"], _u32(T)],
                        grid=(nm * T * 256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(nm, T, 2048)],
                        output_dtypes=[mx.float16],
                    )[0]
                else:
                    x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.D))
                    xr = _rot_apply_vec(x_tnm, g["s_in"], transpose=False).transpose(1, 0, 2).astype(mx.float16)
                parts.append(g["stage"].matmul_rotated_f16(xr, T))
            else:
                bk = g["bucket"]
                fmt = bk["fmt"]
                y_b = _packed_matvec_mx(
                    x2, fmt,
                    bk["dense"] if fmt == "fp16" else bk["codes"],
                    bk.get("scales"),
                    bk.get("lut", self.luts.get(fmt)),
                    bk["m"], self.D,
                    s_in=bk.get("s_in"),
                ).astype(mx.float32)
                parts.append(y_b)
        packed_logits = mx.concatenate(parts, axis=-1)
        return packed_logits[:, self.inv_perm].reshape(*orig, self.V)


_MAX_ROUTED_SLOTS = 256  # The grouped Metal kernel encodes each slot index in one byte.


@lru_cache(maxsize=_MAX_ROUTED_SLOTS)
def _single_expert_plan(count: int) -> mx.array:
    """The grouped prefill kernel's routing plan when every row uses slot zero."""
    plan = _make_moe_plan_only_kernel((0,), plan_cap=_MAX_ROUTED_SLOTS, n_experts=1)(
        inputs=[mx.zeros(count, mx.uint32), _u32(0), _u32(count)],
        grid=(128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1 + 2 * _MAX_ROUTED_SLOTS,)], output_dtypes=[mx.uint32],
    )[0]
    mx.eval(plan)
    return plan


class _StreamedMoESide:
    """Bind the whole-pack Metal kernel directly to one hot or streamed expert's buffers."""

    def __init__(self, formats, luts, fast_luts, m, n):
        self.m, self.n = m, n
        by_id = {FK_FMT_ID[f]: f for f in formats if is_rtr_fmt(f)}
        self.fids = _moe_kernel_fids(by_id, n)
        self.tables = _lut_inputs(fast_luts)
        self.nv_tables = [fast_luts["nvfp4_e2m1"], fast_luts["nvfp4_e4m3"]]
        scalar_fids = _moe_scalar_fids(self.fids)
        if scalar_fids:
            empty = mx.zeros(4096, mx.float16)
            self.tables[-1] = mx.concatenate([
                luts[by_id[fid]].astype(mx.float16).reshape(4096) if fid in by_id else empty
                for fid in scalar_fids
            ])
            mx.eval(self.tables[-1])

    def __call__(self, xr, fmt, weights, routed_slots):
        # Select the same accumulation order as the whole pack for the original token batch.
        count = xr.shape[0]
        x = xr.astype(mx.float16).reshape(-1)
        if fmt == "nvfp4r":
            fid = FK_FMT_ID["nvfp4"]
            fids, scales = (fid,), self.tables[0]
            extra = [x, weights["block_scales"], _u32(0), weights["outer"].reshape(1), *self.nv_tables]
        else:
            fid = FK_FMT_ID[fmt]
            fids, scales, extra = self.fids, weights["scales"].astype(mx.float16), []
        if routed_slots <= 8:
            sg, ntg = (4, 60) if _is_m4() else (8, 160)
            kernel = _make_unified_moe_kernel(self.n, fids, "t1", rps=4, sg=sg)
            route = [mx.zeros(count, mx.uint32), _u32(self.m, count, 1, ntg)]
        else:
            sg, ntg = 8, 160
            lpr = 16 if _is_m4() and self.n == 2304 and routed_slots > 32 else 8
            kernel = _make_unified_moe_kernel(self.n, fids, "grouped", rps=2 if _is_m4() else 4, sg=sg, lpr=lpr)
            plan = _single_expert_plan(count)
            route = [plan, _u32(self.m, 1, ntg, 1 + plan.size // 2)]
        return kernel(
            inputs=[x, weights["codes"].view(mx.uint32), scales, _u32(fid), _u32(0), _u32(0),
                    *self.tables, *route, *extra],
            grid=(ntg * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
            output_shapes=[(count, self.m)], output_dtypes=[mx.float32],
        )[0]


class PackedQwen4MoEMLX:
    """256-expert MoE + gated shared expert with zero-eval-stall single-launch `UnifiedMoESide` on Metal 4."""

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.luts = luts
        self.cold_store = cold_store
        self.is_split = bool(layer_meta.get("is_split", False))
        pref = prefix or f"model.language_model.layers.{layer_idx}"

        self.router_w = steering[f"{pref}.mlp.gate.weight"].astype(mx.float32)
        shared_gate_w = steering[f"{pref}.mlp.shared_expert_gate.weight"]
        self.shared_gate_w = shared_gate_w if pref.startswith("mtp.") else shared_gate_w.astype(mx.bfloat16)

        def _mk(sub: str) -> PackedQwen4LinearMLX:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4LinearMLX(
                info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.shared_gate = _mk("mlp.shared_expert.gate_proj")
        self.shared_up = _mk("mlp.shared_expert.up_proj")
        self.shared_down = _mk("mlp.shared_expert.down_proj")
        dense_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_DENSE", "8"))
        if dense_bits in (6, 8):
            # Shared expert is tiny (~3M params/layer -> +32MB total across 40 layers at Q8), keep Q8 for near-zero error.
            self.shared_gu_fused = _maybe_repack_fused_mlx([self.shared_gate, self.shared_up], bits=8) or FusedDenseStageMLX([self.shared_gate, self.shared_up], fast_luts)
            self.shared_down = _maybe_repack_linear_mlx(self.shared_down, bits=8) or self.shared_down
            if isinstance(self.shared_gu_fused, _RepackedQFusedMLX):
                self.shared_gate = None
                self.shared_up = None
        else:
            self.shared_gu_fused = FusedDenseStageMLX([self.shared_gate, self.shared_up], fast_luts)

        self.gu_s_in = layer_tensors["exp.gu.s_in"].astype(mx.float32)
        self.gu_fmt = np.array(layer_tensors["exp.gu.fmt"], dtype=np.uint8)
        self.dn_fmt = np.array(layer_tensors["exp.dn.fmt"], dtype=np.uint8)
        self.gu_slot = np.array(layer_tensors["exp.gu.hot_slot" if self.is_split else "exp.gu.slot"], dtype=np.int32)
        self.dn_slot = np.array(layer_tensors["exp.dn.hot_slot" if self.is_split else "exp.dn.slot"], dtype=np.int32)

        em = layer_meta["experts"]

        def _side_luts(side, format_ids):
            overrides = expert_lut_overrides(side, em[f"{side}_formats"], format_ids, layer_tensors, luts)
            return luts | overrides if overrides else luts

        self.gu_luts = _side_luts("gu", self.gu_fmt)
        self.dn_luts = _side_luts("dn", self.dn_fmt)

        self.H = int(em["hidden_size"])
        self.I = int(em["intermediate_size"])
        self.E = int(len(self.gu_fmt))
        self.gu_slabs: dict[str, dict[str, mx.array]] = {}
        self.dn_slabs: dict[str, dict[str, mx.array]] = {}

        used = {side: {ID_TO_FMT[int(i)] for i in np.unique(ids)}
                for side, ids in (("gu", self.gu_fmt), ("dn", self.dn_fmt))}
        all_formats = used["gu"] | used["dn"]
        fast_layout = self.H % 256 == 0 and self.I % 256 == 0 and all_formats <= _FAST_MOE_FMTS
        self._disabled_out_rot: dict[str, set[str]] = {}
        self._streamed_sides = {}
        for side, slabs, fmt_ids, slots, width in (
            ("gu", self.gu_slabs, self.gu_fmt, self.gu_slot, 2 * self.I),
            ("dn", self.dn_slabs, self.dn_fmt, self.dn_slot, self.H),
        ):
            formats, self._disabled_out_rot[side] = expert_slab_formats(
                em[f"{side}_formats"], fmt_ids, slots, split=self.is_split,
            )
            if self.is_split and fast_layout:
                n = self.H if side == "gu" else self.I
                tables = self.gu_luts if side == "gu" else self.dn_luts
                side_fast_luts = fast_luts
                overrides = {f: tables[f] for f in used[side] if is_rtr_fmt(f) and tables[f] is not luts.get(f)}
                if overrides:
                    side_fast_luts = build_fast_luts(overrides, base=fast_luts)
                self._streamed_sides[side] = _StreamedMoESide(used[side], tables, side_fast_luts, width, n)
            for fmt in formats:
                prefix = f"exp.{side}.{fmt}."
                d = {"codes": layer_tensors[prefix + "codes"]}
                if fmt == "nvfp4r":
                    d["block_scales"] = layer_tensors[prefix + "block_scales"]
                    d["outer"] = layer_tensors[prefix + "outer"]
                    d["s_blk"] = layer_tensors[prefix + "s_blk"].astype(mx.float32)
                else:
                    d["scales"] = layer_tensors[prefix + "scales"]
                    if side == "dn":
                        d["s_in"] = mx.array(unpack_signs_np(layer_tensors[prefix + "s_in_bits"], self.I), dtype=mx.float32)
                    signs = self._unpack_output_signs(side, fmt, layer_tensors.get(prefix + "s_out_bits"), width)
                    if signs is not None:
                        d["s_out"] = signs
                slabs[fmt] = d

        # Build zero-sync single-launch Metal 4 UnifiedMoESide for whole-RAM models (H%256==0, I%256==0)
        self._fast_moe = False
        if not self.is_split and fast_layout:
            self._init_fast_mlx_moe(em, fast_luts)
        elif self.is_split:
            mx.eval(self.gu_slabs, self.dn_slabs, self.gu_s_in, self.router_w)

    def _unpack_output_signs(self, side, fmt, bits, width):
        if bits is None or fmt in self._disabled_out_rot[side]:
            return None
        return mx.array(unpack_signs_np(bits, width), dtype=mx.float32)

    def _init_fast_mlx_moe(self, em: dict[str, Any], fast_luts: dict[str, mx.array]) -> None:
        def _build_side(slabs_dict, luts, fmts, fmt_arr, slot_arr, m_dim, n_dim, has_s_in: bool):
            slabs_list = []
            nv_tup = None
            has_nv = "nvfp4r" in slabs_dict
            for f in fmts:
                sd = slabs_dict[f]
                if f == "nvfp4r":
                    nv_tup = (sd["codes"].view(mx.uint32), sd["block_scales"], sd["outer"])
                else:
                    fid = FK_FMT_ID[f]
                    slabs_list.append((fid, sd["codes"].view(mx.uint32), sd["scales"].astype(mx.float16), None, None))

            map_fid = np.zeros(self.E, dtype=np.int32)
            map_loc = np.zeros(self.E, dtype=np.uint32)
            s_in_np = np.ones((self.E, n_dim), dtype=np.float32) if has_s_in else None
            s_blk_np = np.ones((self.E, 16), dtype=np.float32) if has_nv else None

            # Pre-extract numpy sign tables once during load
            s_out_cache = {f: np.array(sd["s_out"], dtype=np.float32) for f, sd in slabs_dict.items() if "s_out" in sd}
            expert_fmts = [ID_TO_FMT[int(fid)] for fid in fmt_arr]
            rotate_out = np.array([f in s_out_cache for f in expert_fmts], dtype=bool)
            s_out_np = np.ones((self.E, m_dim), dtype=np.float32) if rotate_out.any() else None
            s_in_cache = {f: np.array(sd["s_in"], dtype=np.float32) for f, sd in slabs_dict.items() if f != "nvfp4r"} if has_s_in else {}
            s_blk_cache = np.array(slabs_dict["nvfp4r"]["s_blk"], dtype=np.float32) if has_nv else None

            for e, f in enumerate(expert_fmts):
                loc = int(slot_arr[e])
                map_loc[e] = loc
                if f == "nvfp4r":
                    map_fid[e] = 7
                    s_blk_np[e] = s_blk_cache[loc]
                else:
                    map_fid[e] = FK_FMT_ID[f]
                    if rotate_out[e]:
                        s_out_np[e] = s_out_cache[f][loc]
                    if has_s_in:
                        s_in_np[e] = s_in_cache[f][loc]

            overrides = {f: table for f, table in luts.items() if table is not self.luts.get(f)}
            side = UnifiedMoESide(
                slabs_list,
                mx.array(map_fid),
                mx.array(map_loc),
                m_dim, n_dim,
                build_fast_luts(overrides, base=fast_luts) if overrides else fast_luts,
                nvfp4_slab=nv_tup,
            )
            s_out_mx = mx.array(s_out_np) if s_out_np is not None else None
            out_mask = mx.array(rotate_out) if s_out_np is not None and not rotate_out.all() else None
            s_in_mx = mx.array(s_in_np) if has_s_in else None
            s_blk_mx = mx.array(s_blk_np) if has_nv else None
            mx.eval([v for v in (s_out_mx, out_mask, s_in_mx, s_blk_mx) if v is not None])
            return side, s_out_mx, out_mask, s_in_mx, s_blk_mx

        (
            self._gu_side, self._gu_s_out_all, self._gu_out_mask, _, self._gu_s_blk_all,
        ) = _build_side(self.gu_slabs, self.gu_luts, em["gu_formats"], self.gu_fmt, self.gu_slot, 2 * self.I, self.H, has_s_in=False)
        (
            self._dn_side, self._dn_s_out_all, self._dn_out_mask, self._dn_s_in_all, self._dn_s_blk_all,
        ) = _build_side(self.dn_slabs, self.dn_luts, em["dn_formats"], self.dn_fmt, self.dn_slot, self.H, self.I, has_s_in=True)
        # Both unified buffers and their sign tables are materialized at this point.
        self.gu_slabs.clear()
        self.dn_slabs.clear()
        self._fast_moe = True

    def _run_one_expert(self, e: int, x: mx.array, xr_gu: mx.array, routed_slots: int) -> mx.array:
        gf, df = ID_TO_FMT[int(self.gu_fmt[e])], ID_TO_FMT[int(self.dn_fmt[e])]
        if self.gu_slot[e] >= 0:
            gu = {k: v[self.gu_slot[e]] for k, v in self.gu_slabs[gf].items()}
            dn = {k: v[self.dn_slot[e]] for k, v in self.dn_slabs[df].items()}
        else:
            raw = self.cold_store.get_expert_raw(self.layer_idx, e)

            def unpack(side, fmt, width):
                parts = raw[side]
                weights = {k: mx.array(v) for k, v in parts.items() if k not in ("s_in_bits", "s_out_bits")}
                if "s_in_bits" in parts:
                    weights["s_in"] = mx.array(unpack_signs_np(parts["s_in_bits"], self.I), dtype=mx.float32)
                signs = self._unpack_output_signs(side, fmt, parts.get("s_out_bits"), width)
                if signs is not None:
                    weights["s_out"] = signs
                return weights

            gu = unpack("gu", gf, 2 * self.I)
            dn = unpack("dn", df, self.H)

        def project(side, fmt, weights, x, xr, m, n, tables):
            signs = weights.get("s_out")
            if side in self._streamed_sides:
                if fmt == "nvfp4r":
                    xr = _block16_rht_in_mx(x, weights["s_blk"])
                elif xr is None:
                    xr = _rot_apply_vec(x, weights["s_in"])
                y = self._streamed_sides[side](xr, fmt, weights, routed_slots)
                return _rot_apply_vec(y, signs, transpose=True) if signs is not None else y
            if fmt == "nvfp4r":
                return _packed_matvec_mx(x, fmt, weights["codes"], None, None, m, n,
                                         block_scales=weights["block_scales"], outer=weights["outer"], s_blk=weights["s_blk"])
            return _packed_matvec_mx(x if xr is None else xr, fmt, weights["codes"], weights["scales"], tables[fmt],
                                     m, n, s_in=weights.get("s_in"), s_out=signs, pre_rotated=xr is not None)

        gu_out = project("gu", gf, gu, x, xr_gu, 2 * self.I, self.H, self.gu_luts).astype(x.dtype)
        mid = _pc_swiglu_c(gu_out, self.I)
        return project("dn", df, dn, mid, None, self.H, self.I, self.dn_luts)

    def _fast_experts(self, x, part, top_w, sh):
        """Apply the routed experts (decode grouped <=256 slots, or MPP Neural Accelerator prefill >256)."""
        k = part.shape[1]
        eids = part.reshape(-1).astype(mx.uint32)
        n_slots = eids.shape[0]
        sorted_cache = compute_moe_sorted_offsets(eids, self.E) if n_slots > _MAX_ROUTED_SLOTS else None
        if self.H == 2048 and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
            xr_gu = _q4_rht2048_k(
                inputs=[x, self.gu_s_in],
                grid=(x.shape[0] * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(x.shape[0], 2048)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            xr_gu = _rot_apply_vec(x, self.gu_s_in, transpose=False).astype(mx.float16)

        if self._gu_s_blk_all is not None:
            x_rep = mx.repeat(x, k, axis=0)
            xr_rep = mx.repeat(xr_gu, k, axis=0)
            x_nv = _block16_rht_in_mx(x_rep, self._gu_s_blk_all[eids]).astype(mx.float16)
            gu_y = self._gu_side(xr_rep, eids, x_div=1, sorted_cache=sorted_cache, x_raw_f16=x_nv)
        else:
            gu_y = self._gu_side(xr_gu, eids, x_div=k, sorted_cache=sorted_cache)

        if (
            self.I == 512
            and self._gu_s_out_all is None
            and self._dn_s_blk_all is None
            and x.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            xr_dn = _q4_swiglu_rht512_k(
                inputs=[gu_y, self._dn_s_in_all, eids],
                grid=(n_slots * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(n_slots, 512)],
                output_dtypes=[mx.float16],
            )[0]
            dn_y = self._dn_side(xr_dn, eids, x_div=1, sorted_cache=sorted_cache)
        else:
            gu_out = _rotate_expert_output(gu_y, eids, self._gu_s_out_all, self._gu_out_mask).astype(x.dtype)
            mid = _pc_swiglu_c(gu_out, self.I)
            xr_dn = _rot_apply_vec(mid, self._dn_s_in_all[eids], transpose=False).astype(mx.float16)
            if self._dn_s_blk_all is not None:
                mid_nv = _block16_rht_in_mx(mid, self._dn_s_blk_all[eids]).astype(mx.float16)
                dn_y = self._dn_side(xr_dn, eids, x_div=1, sorted_cache=sorted_cache, x_raw_f16=mid_nv)
            else:
                dn_y = self._dn_side(xr_dn, eids, x_div=1, sorted_cache=sorted_cache)
        dn_out = _rotate_expert_output(dn_y, eids, self._dn_s_out_all, self._dn_out_mask)

        return _moe_reduce_c(dn_out, top_w, sh, x.shape[0], k, self.H)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        N = x.shape[0]
        k = self.cfg.num_experts_per_tok
        kth = min(k, self.E - 1)  # argpartition needs an in-range index even when routing to every expert.

        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(nn.silu(sh_g) * sh_u)
        sh = mx.sigmoid(_steering_linear(x, self.shared_gate_w)) * sh

        part, top_w = _moe_route_c(x, self.router_w, k, kth, self.cfg.norm_topk_prob)

        run = self._fast_experts if self._fast_moe else self._stream_experts
        if self._fast_moe:
            # Whole-RAM UnifiedMoESide supports >256 slots via M5/M6 Neural Accelerator MPP prefill (up to 4096 slots).
            chunk_n = max(1, 4096 // k) if mx.default_device() == mx.gpu else max(1, _MAX_ROUTED_SLOTS // k)
        elif self._streamed_sides:
            chunk_n = max(1, _MAX_ROUTED_SLOTS // k)
        else:
            chunk_n = N
        if N <= chunk_n:
            return run(x, part, top_w, sh).reshape(B, T, H)
        chunks = []
        for start in range(0, N, chunk_n):
            rows = slice(start, start + chunk_n)
            chunks.append(run(x[rows], part[rows], top_w[rows], sh[rows]))
        return mx.concatenate(chunks).reshape(B, T, H)

    def _stream_experts(self, x, part, top_w, sh):
        N, H = x.shape
        k = part.shape[1]
        # Stream one expert at a time, then restore router order for the same reduction as whole packs.
        ids = np.asarray(part).reshape(-1)
        xr_all = _rot_apply_vec(x, self.gu_s_in, transpose=False)
        positions, outputs = [], []
        for e in np.unique(ids):
            pos = np.flatnonzero(ids == e)
            tok = mx.array(pos // k, dtype=mx.int32)
            y = self._run_one_expert(e, x[tok], xr_all[tok], N * k).astype(mx.float32)
            if self.gu_slot[e] < 0:
                # Break the lazy graph's references to cold weights before staging another expert.
                mx.eval(y)
            positions.append(pos)
            outputs.append(y)
        order = mx.array(np.argsort(np.concatenate(positions)), dtype=mx.int32)
        routed = mx.concatenate(outputs)[order]
        return _moe_reduce_c(routed, top_w, sh, N, k, H)


def _can_repack_linear_mlx(lin: PackedQwen4LinearMLX) -> bool:
    if lin.lora_A is not None or lin.lora_B is not None:
        return False
    if lin.m < 256 or lin.n < 256 or (lin.n % 64) != 0:
        return False
    return lin.fmt in ("lm5", "lm6", "lm8") or is_rtr_fmt(lin.fmt)


def _decode_packed_linear_bf16(lin: PackedQwen4LinearMLX) -> mx.array:
    """Decode any packed linear (`lm5`/`lm6`/`lm8`/`rtr*`) to unrotated bfloat16 `[m, n]` once at load time."""
    if lin.fmt == "fp16":
        W = lin.codes.astype(mx.float32)
    elif lin._stage is not None:
        W = lin._stage.dequant_f16().astype(mx.float32)
    elif lin.fmt.startswith("lm"):
        cw = _u32_view(lin.codes, lin.m)
        W = L.lm_dequant(cw, lin.lut, lin.scales.astype(mx.float16), lin.m, lin.n, int(lin.fmt[2:]), dtype=mx.float16).astype(mx.float32)
    elif is_rtr_fmt(lin.fmt):
        # Fallback if DenseStage wasn't built (e.g., n % 256 != 0)
        W = trellis_dense_matmul(
            mx.eye(lin.n, dtype=mx.float32), _u32_view(lin.codes, lin.m), lin.scales.astype(mx.float16),
            lin.lut.astype(mx.float16), lin.m, lin.n, k=lin.fmt, g=1, lut_entries=4096, hash_mult=0,
        ).T
    else:
        raise ValueError(f"Cannot decode linear fmt={lin.fmt}")
    if lin.s_in is not None:
        W = _rot_apply_vec(W, lin.s_in, transpose=True)
    if lin.s_out is not None:
        W = _rot_apply_vec(W.T, lin.s_out, transpose=True).T
    if lin.row_scale is not None:
        W = W * lin.row_scale.astype(mx.float32)[:, None]
    return W.astype(mx.bfloat16)


def _repack_packed_linear_to_mlx_q8(
    lin: PackedQwen4LinearMLX,
    extra_rows_bf16: mx.array | None = None,
    *,
    bits: int = 8,
) -> tuple[mx.array, mx.array, mx.array]:
    """Decode a rotated linear once at load time and repack to native Metal 4 quantized_matmul (`group_size=64`)."""
    W_bf = _decode_packed_linear_bf16(lin)
    if extra_rows_bf16 is not None:
        W_bf = mx.concatenate([W_bf, extra_rows_bf16.astype(mx.bfloat16)], axis=0)
    wq, sc, bi = mx.quantize(W_bf, group_size=64, bits=bits)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


class _RepackedQLinearMLX:
    """Single dense linear repacked to native MLX `quantized_matmul` (zero RHT overhead)."""

    def __init__(self, wq: mx.array, sc: mx.array, bi: mx.array, bits: int, m: int, n: int):
        self.wq, self.sc, self.bi = wq, sc, bi
        self.bits = bits
        self.m, self.n = m, n

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(x, self.wq, self.sc, self.bi, transpose=True, group_size=64, bits=self.bits)


class _RepackedQFusedMLX:
    """Multiple same-input dense linears concatenated into ONE native MLX `quantized_matmul`."""

    def __init__(self, wq: mx.array, sc: mx.array, bi: mx.array, bits: int, splits: list[int], n: int):
        self.wq, self.sc, self.bi = wq, sc, bi
        self.bits = bits
        self.splits = splits
        self.n = n
        self.can_fuse = True

    def __call__(self, x: mx.array) -> list[mx.array]:
        y = mx.quantized_matmul(x, self.wq, self.sc, self.bi, transpose=True, group_size=64, bits=self.bits)
        outs = []
        off = 0
        for m in self.splits:
            outs.append(y[..., off : off + m])
            off += m
        return outs


def _maybe_repack_linear_mlx(lin: PackedQwen4LinearMLX, *, bits: int = 8) -> _RepackedQLinearMLX | None:
    if not _can_repack_linear_mlx(lin):
        return None
    use_bits = 8 if lin.fmt == "lm8" else bits
    wq, sc, bi = _repack_packed_linear_to_mlx_q8(lin, bits=use_bits)
    return _RepackedQLinearMLX(wq, sc, bi, use_bits, lin.m, lin.n)


def _maybe_repack_fused_mlx(linears: list[PackedQwen4LinearMLX], *, bits: int = 8) -> _RepackedQFusedMLX | None:
    if not linears or not all(_can_repack_linear_mlx(lin) and lin.n == linears[0].n for lin in linears):
        return None
    use_bits = 8 if any(lin.fmt == "lm8" for lin in linears) else bits
    ws = [_decode_packed_linear_bf16(lin) for lin in linears]
    W_all = mx.concatenate(ws, axis=0)
    del ws
    wq, sc, bi = mx.quantize(W_all, group_size=64, bits=use_bits)
    del W_all
    mx.eval(wq, sc, bi)
    return _RepackedQFusedMLX(wq, sc, bi, use_bits, [lin.m for lin in linears], linears[0].n)


class Qwen4GatedResidualMLX:
    def __init__(self, prefix: str, layer_idx: int | None, layer_tensors, layer_meta, steering, luts, fast_luts, cfg: Qwen4Config, use_combine: bool = True):
        self.hc_count = cfg.hc_count
        self.inv_hc = 1.0 / float(cfg.hc_count)
        self.hidden_size = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        native = prefix.startswith("mtp.")
        def weight(role):
            w = steering[f"{prefix}.{role}.weight"]
            return w if native else w.astype(mx.bfloat16)
        self.hc_norm = weight("hc_norm")
        self.use_combine = use_combine
        self.block_inject = weight("block_inject_weight") if use_combine else None
        self._fast_q8 = False
        self._down_m = 0
        self._dn_q8: tuple[mx.array, mx.array, mx.array] | None = None
        self._up_q8: tuple[mx.array, mx.array, mx.array] | None = None

        if layer_idx is None:
            self._down_w = weight("input_mix_weight_down")
            self._up_w = weight("input_mix_weight_up")
            self.down = lambda x: _steering_linear(x, self._down_w)
            self.up = lambda x: _steering_linear(x, self._up_w)
        else:
            sub_base = prefix.split(f"layers.{layer_idx}.")[-1]
            def _mk(s: str):
                sub = f"{sub_base}.{s}"
                info = layer_meta["linears"][sub]
                td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
                return PackedQwen4LinearMLX(
                    info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                    lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                    lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                    row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
                )
            dn = _mk("input_mix_weight_down")
            up = _mk("input_mix_weight_up")
            hc_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_HC", "8"))
            self._hc_bits = hc_bits if hc_bits in (6, 8) else 8
            # Repack real-size (>=256) HC down+inject & up (including rtr5 and native MTP!) into native Metal 4 quantized_matmul
            if (
                hc_bits in (6, 8)
                and _can_repack_linear_mlx(dn) and _can_repack_linear_mlx(up)
            ):
                self._down_m = dn.m
                self._dn_q8 = _repack_packed_linear_to_mlx_q8(dn, extra_rows_bf16=self.block_inject, bits=self._hc_bits)
                self._up_q8 = _repack_packed_linear_to_mlx_q8(up, bits=self._hc_bits)
                self._fast_q8 = True
                self.down = None
                self.up = None
            else:
                self.down = dn
                self.up = up

    def __call__(self, hyper_input: mx.array, *, h_norm: mx.array | None = None):
        if h_norm is None:
            h_norm = qwen4_rms_norm_mx(hyper_input, self.hc_norm, self.eps, group_size=self.hidden_size)
        if self._fast_q8:
            wq_d, sc_d, bi_d = self._dn_q8
            wq_u, sc_u, bi_u = self._up_q8
            b = self._hc_bits
            if self.use_combine:
                mixed, inj = _hc_q_body_c(h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u,
                                          self._down_m, self.inv_hc, self.hc_count, self.hidden_size, b)
                return mixed, hyper_input, inj
            dn_all = mx.quantized_matmul(h_norm, wq_d, sc_d, bi_d, transpose=True, group_size=64, bits=b)
            mix_w = _hc_silu_div_c(dn_all[..., : self._down_m], self.inv_hc)
            up_out = mx.quantized_matmul(mix_w, wq_u, sc_u, bi_u, transpose=True, group_size=64, bits=b)
            return _hc_mix_c(up_out, h_norm, self.hc_count, self.hidden_size)
        mix_w = _hc_silu_div_c(self.down(h_norm), self.inv_hc)
        mixed = _hc_mix_c(self.up(mix_w), h_norm, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        inj = _hc_inj_c(_steering_linear(h_norm, self.block_inject), self.inv_hc)
        return mixed, hyper_input, inj


def _grown_capacity(cap: int, needed: int, alignment: int = 1) -> int:
    n = max(needed, cap + min(cap, 4096))
    return ((n + alignment - 1) // alignment) * alignment


def _pad_capacity(a: mx.array, axis: int, capacity: int) -> mx.array:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (0, capacity - a.shape[axis])
    grown = mx.pad(a, pad)
    # Release the previous allocation before growing the next buffer.
    mx.eval(grown)
    return grown


def _write_ring(ring: mx.array, raw: mx.array, start: int) -> mx.array:
    size = ring.shape[1]
    count = min(size, raw.shape[1])
    offset = (start + raw.shape[1] - count) % size
    first = min(count, size - offset)
    ring = mx.array(ring)
    tail = raw[:, -count:]
    ring[:, offset:offset + first] = tail[:, :first]
    if first < count:
        ring[:, :count - first] = tail[:, first:]
    return ring


class Qwen4CacheMLX:
    """Mutable pre-allocated inference cache for Qwen4-35B-A3B on MLX."""

    _kv_names = ("k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias")

    def __init__(
        self,
        cfg: Qwen4Config,
        max_seq: int = 2048,
        kv_mode: str | None = None,
    ):
        self.cfg = cfg
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.bits = {"bf16": 0, "q8_0": 8, "q4_0": 4}[self.kv_mode]
        self.raw_ring = max(8, 2 * cfg.indexer_compress_ratio)
        gs = cfg.indexer_compress_ratio
        self.cap = ((max(64, int(max_seq)) + gs - 1) // gs) * gs
        self.clear()

    def clear(self) -> None:
        self.seen_tokens = 0
        self.rope_delta = 0
        self.gdn_conv: dict[int, mx.array | None] = {}
        self.gdn_rec: dict[int, mx.array | None] = {}
        self.k_cache: dict[int, mx.array] = {}
        self.v_cache: dict[int, mx.array] = {}
        self.k_scale: dict[int, mx.array] = {}
        self.v_scale: dict[int, mx.array] = {}
        self.k_bias: dict[int, mx.array] = {}
        self.v_bias: dict[int, mx.array] = {}
        self.qsa_k_raw: dict[int, mx.array | None] = {}
        self.qsa_k_cmp: dict[int, mx.array | None] = {}
        self.ple_ctx: dict[int, np.ndarray | None] = {}
        self.ple_conv: dict[int, mx.array | None] = {}

        # Per-step state for speculative verification.
        self.gdn_conv_hist: dict[int, list[mx.array] | mx.array] = {}
        self.gdn_rec_hist: dict[int, list[mx.array]] = {}
        self.gdn_rec_rollback: dict[int, tuple] = {}
        self.ple_conv_hist: dict[int, list[mx.array]] = {}
        self.qsa_raw_hist: dict[int, tuple[mx.array, mx.array]] = {}
        self.ple_ctx_hist: dict[int, np.ndarray] = {}

    def clear_verify_history(self) -> None:
        self.gdn_conv_hist.clear()
        self.gdn_rec_hist.clear()
        self.gdn_rec_rollback.clear()
        self.ple_conv_hist.clear()
        self.qsa_raw_hist.clear()
        self.ple_ctx_hist.clear()

    def rollback_verify(
        self,
        n_keep: int,
        start_pos: int,
        prev_ple_ctx: dict[int, np.ndarray] | None = None,
        kept_ids: list[int] | None = None,
    ) -> None:
        """Restore recurrent states and the raw indexer ring at the accepted boundary."""
        idx = n_keep - 1
        for li, hl in self.gdn_conv_hist.items():
            if isinstance(hl, mx.array):
                self.gdn_conv[li] = hl[idx : idx + 1]
            else:
                self.gdn_conv[li] = hl[idx]
        for li, hl in self.gdn_rec_hist.items():
            self.gdn_rec[li] = hl[idx]
        for li, rb in self.gdn_rec_rollback.items():
            S_prev, x_gdn, a_f, b_f, A_exp_neg, dt_bias, HK, HV, DK, DV = rb
            _, S_kept = _q4_gdn_step_multi_k(
                inputs=[x_gdn[:n_keep], a_f[:n_keep], b_f[:n_keep], A_exp_neg, dt_bias, S_prev],
                template=[("T_STEPS", n_keep), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV),
                threadgroup=(32, 1, 1),
                output_shapes=[(n_keep, HV * DV), (HV, DV, DK)],
                output_dtypes=[mx.float32, mx.float32],
            )
            self.gdn_rec[li] = mx.expand_dims(S_kept, axis=0)
        for li, hl in self.ple_conv_hist.items():
            self.ple_conv[li] = hl[idx]
        for li, (old_ring, incoming) in self.qsa_raw_hist.items():
            self.qsa_k_raw[li] = _write_ring(old_ring, incoming[:, :n_keep], start_pos)
        if self.ple_ctx_hist:
            for li, hist in self.ple_ctx_hist.items():
                self.ple_ctx[li] = hist[:, n_keep:n_keep + self.cfg.ngram_size - 1].copy()
        elif prev_ple_ctx is not None and kept_ids is not None:
            ctx_len = self.cfg.ngram_size - 1
            for li, prev in prev_ple_ctx.items():
                seq = np.concatenate([prev[0], np.asarray(kept_ids, dtype=np.int64)])
                self.ple_ctx[li] = seq[-ctx_len:].reshape(1, ctx_len).copy()
        self.seen_tokens = start_pos + n_keep
        self.clear_verify_history()

    def ensure_capacity(self, needed: int, batch_size: int = 1) -> None:
        if needed <= self.cap:
            return
        gs = self.cfg.indexer_compress_ratio
        new_cap = _grown_capacity(self.cap, needed, gs)
        for name in self._kv_names:
            buffers = getattr(self, name)
            for li in buffers:
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        for li in self.qsa_k_cmp:
            self.qsa_k_cmp[li] = _pad_capacity(self.qsa_k_cmp[li], 1, new_cap // gs)
        self.cap = new_cap

    def append_kv(self, li: int, start: int, k: mx.array, v: mx.array):
        """Append a chunk and return packed K/V components, still at cache capacity."""
        stored = []
        for x, names in ((k, self._kv_names[:3]), (v, self._kv_names[3:])):
            parts = mx.quantize(x, group_size=32, bits=self.bits) if self.bits else (x,)
            group = []
            for part, name in zip(parts, names):
                buffers = getattr(self, name)
                if li not in buffers:
                    b, h, _, d = part.shape
                    buffers[li] = mx.zeros((b, h, self.cap, d), dtype=part.dtype)
                buffers[li][:, :, start:start + x.shape[2]] = part
                group.append(buffers[li])
            stored.append(group)
        return stored

    def write_raw_ring(self, li, ring, raw, start):
        self.qsa_k_raw[li] = _write_ring(ring, raw, start)

    def materialize(self, *outputs) -> None:
        mx.eval(*outputs, self.gdn_rec, self.gdn_conv, self.ple_conv, self.qsa_k_raw,
                self.qsa_k_cmp, *(getattr(self, name) for name in self._kv_names))

    def clone_state(self) -> dict[str, Any]:
        return {
            "seen": self.seen_tokens,
            "rope_delta": self.rope_delta,
            "qsa_k_raw": {li: mx.array(r) for li, r in self.qsa_k_raw.items()},
            "gdn_conv": dict(self.gdn_conv),
            "gdn_rec": dict(self.gdn_rec),
            "ple_ctx": {k: None if v is None else v.copy() for k, v in self.ple_ctx.items()},
            "ple_conv": dict(self.ple_conv),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.seen_tokens = snap["seen"]
        self.rope_delta = snap.get("rope_delta", 0)
        self.qsa_k_raw = {li: mx.array(r) for li, r in snap["qsa_k_raw"].items()}
        self.gdn_conv = dict(snap["gdn_conv"])
        self.gdn_rec = dict(snap["gdn_rec"])
        self.ple_ctx = {k: None if v is None else v.copy() for k, v in snap["ple_ctx"].items()}
        self.ple_conv = dict(snap["ple_conv"])
        self.clear_verify_history()

    def snapshot_cpu(self, n_tokens: int | None = None) -> dict[str, Any]:
        """Compact snapshot in unified memory. Recurrent state is exact at the current boundary."""
        seen = self.seen_tokens
        if n_tokens is not None and n_tokens != seen:
            raise ValueError("Qwen4 snapshots must be taken at the current token boundary")
        snap = self.clone_state()
        snap.update(seen_tokens=seen, kv_mode=self.kv_mode)
        for name in self._kv_names:
            snap[name] = {li: mx.array(a[:, :, :seen]) for li, a in getattr(self, name).items()}
        groups = seen // self.cfg.indexer_compress_ratio
        snap["qsa_k_cmp"] = {li: mx.array(a[:, :groups]) for li, a in self.qsa_k_cmp.items()}
        # Convolution tails may be small views of whole prefill chunks.
        for name in ("gdn_conv", "ple_conv"):
            snap[name] = {li: mx.array(a) for li, a in snap[name].items()}
        mx.eval(snap)
        return snap

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        if snap["kv_mode"] != self.kv_mode:
            raise ValueError("Qwen4 snapshot KV mode differs from the active cache")
        gs = self.cfg.indexer_compress_ratio
        self.cap = max(self.cap, ((snap["seen_tokens"] + gs - 1) // gs) * gs)
        for name in self._kv_names:
            setattr(self, name, {li: _pad_capacity(a, 2, self.cap) for li, a in snap[name].items()})
        self.qsa_k_cmp = {li: _pad_capacity(a, 1, self.cap // gs) for li, a in snap["qsa_k_cmp"].items()}
        self.restore_state(snap)
        self.clear_verify_history()


def _unpack_kv(parts: list[mx.array] | tuple, bits: int) -> mx.array:
    return mx.dequantize(*parts, group_size=32, bits=bits) if bits else parts[0]


def _gather_kv(parts, indices: mx.array, bits: int) -> mx.array:
    # [B, queries, selected] -> [B * queries, KV heads, selected, D]
    b, n, count = indices.shape
    heads = parts[0].shape[1]
    batches = mx.arange(b)[:, None, None, None]
    kv_heads = mx.arange(heads)[None, None, :, None]
    rows = [a[batches, kv_heads, indices[:, :, None, :]].reshape(b * n, heads, count, -1)
            for a in parts]
    return _unpack_kv(rows, bits)


@lru_cache(maxsize=8)
def _make_qsa_sdpa_kernel(bits: int, split_k: bool):
    """Fused sparse-gather online-softmax Metal QSA SDPA for GQA 16:2 dim=256 (zero gathered KV copy!)."""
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
    else:  # bits == 4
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
        const uint kv_heads = 2u;
        const uint n_heads = 16u;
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
        name=f"qwen4_qsa_sdpa_b{bits}_sk{int(split_k)}",
        input_names=in_names,
        output_names=out_names,
        source=src,
    )


@mx.compile
def _qsa_split_merge_c(o_part: mx.array, lse_part: mx.array) -> mx.array:
    m_max = mx.max(lse_part, axis=0, keepdims=True)
    w = mx.exp(lse_part - m_max)
    w = w / mx.maximum(mx.sum(w, axis=0, keepdims=True), 1e-30)
    return mx.sum(o_part * mx.expand_dims(w, axis=-1), axis=0, keepdims=True).astype(mx.bfloat16)


def _qsa_attention(q, iq, groups, k_parts, v_parts, *, start: int, gs: int, budget: int, bits: int):
    b, heads, length, dim = q.shape
    end = start + length
    scale = dim ** -0.5
    if end <= budget:
        k, v = (_unpack_kv([a[:, :, :end] for a in parts], bits) for parts in (k_parts, v_parts))
        # Metal's vector SDPA (up to eight queries) accumulates at the same
        # precision as the gathered decode path. "causal" aligns to the right.
        tiles = []
        for t in range(0, length, 8):
            hi = min(t + 8, length)
            tiles.append(mx.fast.scaled_dot_product_attention(q[:, :, t:hi], k[:, :, :start + hi],
                                                              v[:, :, :start + hi], scale=scale,
                                                              mask="causal" if hi - t > 1 else None))
        return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=2)

    use_fast_qsa = (
        b == 1
        and heads == 16
        and k_parts[0].shape[1] == 2
        and dim == 256
        and bits in (0, 4, 8)
        and q.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )
    offsets = mx.arange(gs)
    outputs = []
    keys = (groups[:, :end // gs].astype(mx.float32).transpose(0, 2, 1)
            if end // gs > budget // gs else None)
    if use_fast_qsa:
        cap = int(k_parts[0].shape[2])
        n_groups_max = max(1, end // gs)
        score_tile = max(4, min(64, (16 << 20) // max(1, iq.shape[2] * n_groups_max * 4)))
        kv_in = [*k_parts, *v_parts]
        for t in range(0, length, score_tile):
            n = min(score_tile, length - t)
            counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
            complete = counts // gs
            n_groups = (start + t + n) // gs
            keep = min(budget // gs, n_groups)
            candidates = mx.arange(n_groups)
            if keep == n_groups:
                selected = mx.broadcast_to(candidates, (1, n, keep)).astype(mx.int32)
            else:
                iq_tile = iq[:, t:t + n].reshape(1, n * iq.shape[2], -1).astype(mx.float32)
                scores = mx.maximum(iq_tile @ keys[:, :, :n_groups], 0).reshape(1, n, iq.shape[2], n_groups).sum(axis=2)
                scores = mx.where(candidates < complete, scores, -mx.inf)
                if n_groups > 2048:
                    selected = mx.argpartition(-scores, keep, axis=-1)[..., :keep].astype(mx.int32)
                else:
                    selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
            tokens = (selected[..., None] * gs + offsets).reshape(1, n, keep * gs)
            tails = mx.broadcast_to(complete * gs + offsets, (1, n, gs))
            indices = mx.contiguous(mx.minimum(mx.concatenate([tokens, tails], axis=-1), end - 1).astype(mx.int32))
            valid_u8 = mx.contiguous(mx.concatenate([tokens < complete * gs, tails < counts], axis=-1).astype(mx.uint8))
            count = int(indices.shape[-1])
            qt = mx.contiguous(q[:, :, t:t + n])
            if n <= 8:
                n_sp = 8
                kern = _make_qsa_sdpa_kernel(bits, split_k=True)
                o_p, lse_p = kern(
                    inputs=[qt, *kv_in, indices, valid_u8, _u32(n, count, cap, n_sp)],
                    grid=(256, n * 2, n_sp),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(n_sp, 16, n, 256), (n_sp, 16, n)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                outputs.append(_qsa_split_merge_c(o_p, lse_p))
            else:
                kern = _make_qsa_sdpa_kernel(bits, split_k=False)
                out = kern(
                    inputs=[qt, *kv_in, indices, valid_u8, _u32(n, count, cap)],
                    grid=(256, n, 2),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1, 16, n, 256)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                outputs.append(out)
        return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)

    # Fallback path (non-256 dim, B>1, or CPU)
    row_bytes = sum(a.shape[-1] * a.itemsize for parts in (k_parts, v_parts) for a in parts)
    if bits:
        row_bytes += 2 * dim * q.itemsize
    gather_bytes = b * k_parts[0].shape[1] * (budget + gs) * row_bytes
    tile_cap = (48 << 20) if length <= 8 else (16 << 20)
    gather_tile = max(1, min(16, tile_cap // gather_bytes))
    for t in range(0, length, 16):
        n = min(16, length - t)
        counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
        complete = counts // gs
        n_groups = (start + t + n) // gs
        keep = min(budget // gs, n_groups)
        candidates = mx.arange(n_groups)
        if keep == n_groups:
            selected = mx.broadcast_to(candidates, (b, n, keep))
        else:
            iq_tile = iq[:, t:t + n].reshape(b, n * iq.shape[2], -1).astype(mx.float32)
            scores = mx.maximum(iq_tile @ keys[:, :, :n_groups], 0).reshape(b, n, iq.shape[2], n_groups).sum(axis=2)
            scores = mx.where(candidates < complete, scores, -mx.inf)
            selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
        tokens = (selected[..., None] * gs + offsets).reshape(b, n, keep * gs)
        tails = mx.broadcast_to(complete * gs + offsets, (b, n, gs))
        indices = mx.concatenate([tokens, tails], axis=-1)
        valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
        indices = mx.minimum(indices, end - 1)
        for lo in range(0, n, gather_tile):
            hi = min(lo + gather_tile, n)
            batch = b * (hi - lo)
            qt = q[:, :, t + lo:t + hi].transpose(0, 2, 1, 3).reshape(batch, heads, 1, dim)
            kt, vt = (_gather_kv(parts, indices[:, lo:hi], bits) for parts in (k_parts, v_parts))
            out = mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=scale,
                                                       mask=valid[:, lo:hi].reshape(batch, 1, 1, -1))
            if length > gather_tile:
                mx.eval(out)
            outputs.append(out.reshape(b, hi - lo, heads, dim).transpose(0, 2, 1, 3))
            del kt, vt
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


class Qwen4DecoderLayerMLX:
    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        ple_reader: PLETableReader | None = None,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.layer_type = cfg.layer_types[layer_idx]
        pref = prefix or f"model.language_model.layers.{layer_idx}"

        def _mk(sub: str) -> PackedQwen4LinearMLX:
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return PackedQwen4LinearMLX(
                info["fmt"], tuple(info["shape"]), td, luts, fast_luts=fast_luts,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.attn_hc = Qwen4GatedResidualMLX(f"{pref}.attn_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True)
        self.mlp_hc = Qwen4GatedResidualMLX(f"{pref}.mlp_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True)
        self.mlp = PackedQwen4MoEMLX(layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg,
                                    cold_store=cold_store, prefix=pref)

        self.has_ple = (layer_idx + 1) in cfg.ple_layer_ids
        if self.has_ple:
            assert ple_reader is not None
            self.ple_reader = ple_reader
            self.ple_key_proj = _mk("ple.key_proj")
            self.ple_value_proj = _mk("ple.value_proj")
            self.ple_kv_fused = FusedDenseStageMLX([self.ple_key_proj, self.ple_value_proj], fast_luts)
            self.ple_norm_key = steering[f"{pref}.ple.norm_key.weight"].astype(mx.bfloat16)
            self.ple_norm_query = steering[f"{pref}.ple.norm_query.weight"].astype(mx.bfloat16)
            self.ple_norm_conv = steering[f"{pref}.ple.norm_conv.weight"].astype(mx.bfloat16)
            self.ple_conv_w = steering[f"{pref}.ple.conv1d.weight"].squeeze(1).T.astype(mx.float32)  # [4, 8192]
            self.ple_mult = np.array(steering[f"{pref}.ple.ple_embedding.layer_multipliers"], dtype=np.int64)
            self.ple_vsizes = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"], dtype=np.int64)
            self.ple_offsets = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"], dtype=np.int64)
            self.ple_dilation = cfg.ngram_size
            self.ple_state_len = (cfg.ple_conv_kernel_size - 1) * self.ple_dilation

        dense_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_DENSE", "8"))
        if self.layer_type == "linear_attention":
            self.in_proj_qkv = _mk("linear_attn.in_proj_qkv")
            self.in_proj_z = _mk("linear_attn.in_proj_z")
            self.out_proj = _mk("linear_attn.out_proj")
            if dense_bits in (6, 8):
                rep_qkvz = _maybe_repack_fused_mlx([self.in_proj_qkv, self.in_proj_z], bits=dense_bits)
                if rep_qkvz is not None:
                    self.qkvz_fused = rep_qkvz
                    self.in_proj_qkv = None
                    self.in_proj_z = None
                else:
                    self.qkvz_fused = FusedDenseStageMLX([self.in_proj_qkv, self.in_proj_z], fast_luts)
                self.out_proj = _maybe_repack_linear_mlx(self.out_proj, bits=dense_bits) or self.out_proj
            else:
                self.qkvz_fused = FusedDenseStageMLX([self.in_proj_qkv, self.in_proj_z], fast_luts)
            self.in_proj_a = steering[f"{pref}.linear_attn.in_proj_a.weight"].astype(mx.bfloat16)
            self.in_proj_b = steering[f"{pref}.linear_attn.in_proj_b.weight"].astype(mx.bfloat16)
            self.conv_w = steering[f"{pref}.linear_attn.conv1d.weight"].squeeze(1).T.astype(mx.float32)
            self.A_log = steering[f"{pref}.linear_attn.A_log"].astype(mx.float32)
            self.A_exp_neg = -mx.exp(self.A_log)
            self.dt_bias = steering[f"{pref}.linear_attn.dt_bias"].astype(mx.float32)
            self.gdn_norm_w = steering[f"{pref}.linear_attn.norm.weight"].astype(mx.bfloat16)
            self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            self.val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        else:
            self.q_proj = _mk("self_attn.q_proj")
            self.o_proj = _mk("self_attn.o_proj")
            if dense_bits in (6, 8):
                self.q_proj = _maybe_repack_linear_mlx(self.q_proj, bits=dense_bits) or self.q_proj
                self.o_proj = _maybe_repack_linear_mlx(self.o_proj, bits=dense_bits) or self.o_proj
            native = pref.startswith("mtp.")
            def attn_weight(role):
                w = steering[f"{pref}.self_attn.{role}.weight"]
                return w if native else w.astype(mx.bfloat16)
            if native:
                # The native packer leaves both matrices in steering at source precision.
                k_weight, v_weight = attn_weight("k_proj"), attn_weight("v_proj")
                q_proj = self.q_proj
                self.qkv_fused = lambda x: (q_proj(x), _steering_linear(x, k_weight), _steering_linear(x, v_weight))
            else:
                self.k_proj = _mk("self_attn.k_proj")
                self.v_proj = _mk("self_attn.v_proj")
                if isinstance(self.q_proj, _RepackedQLinearMLX):
                    q_proj, k_proj, v_proj = self.q_proj, self.k_proj, self.v_proj
                    self.qkv_fused = lambda x: (q_proj(x), k_proj(x), v_proj(x))
                else:
                    self.qkv_fused = FusedDenseStageMLX([self.q_proj, self.k_proj, self.v_proj], fast_luts)
            self.q_norm = attn_weight("q_norm")
            self.k_norm = attn_weight("k_norm")
            self.idx_qk_w = attn_weight("indexer.index_qk_proj")
            self.idx_q_norm = attn_weight("indexer.q_layernorm")
            self.idx_k_norm = attn_weight("indexer.k_layernorm")

    @staticmethod
    def _depthwise_causal_conv1d(x_btc: mx.array, w_kc: mx.array, state: mx.array | None, dilation: int) -> tuple[mx.array, mx.array]:
        B, T, C = x_btc.shape
        K = w_kc.shape[0]
        st_len = (K - 1) * dilation
        if state is None:
            state = mx.zeros((B, st_len, C), dtype=x_btc.dtype)
        cat = mx.concatenate([state, x_btc], axis=1)
        new_state = mx.array(cat[:, -st_len:, :])
        cat_f = cat.astype(mx.float32)
        out = mx.zeros((B, T, C), dtype=mx.float32)
        for ki in range(K):
            off = ki * dilation
            out = out + cat_f[:, off : off + T, :] * w_kc[ki][None, None, :]
        return nn.silu(out).astype(x_btc.dtype), new_state

    def _run_ple(self, hidden_states: mx.array, input_ids_np: np.ndarray, cache: Qwen4CacheMLX | None, *, record_hist: bool = False) -> mx.array:
        B, T, _ = hidden_states.shape
        ctx_len = self.cfg.ngram_size - 1
        prev_ctx = cache.ple_ctx.get(self.layer_idx) if cache is not None else None
        if prev_ctx is None:
            prev_ctx = np.full((B, ctx_len), self.cfg.eos_token_id, dtype=np.int64)
        ng_ids, new_ctx = compute_qwen4_ngram_ids_np(
            input_ids_np, prev_ctx, self.ple_mult, self.ple_vsizes, self.ple_offsets,
            eos_token_id=self.cfg.eos_token_id, ngram_size=self.cfg.ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
        )
        if cache is not None:
            cache.ple_ctx[self.layer_idx] = new_ctx
            if record_hist:
                cache.ple_ctx_hist[self.layer_idx] = np.concatenate([prev_ctx, input_ids_np], axis=1)

        emb_np = self.ple_reader.lookup_rows(ng_ids).reshape(B, T, self.cfg.ple_embed_dim)
        emb = mx.array(emb_np, dtype=hidden_states.dtype)

        k_raw, val = self.ple_kv_fused(emb)
        key_n = qwen4_rms_norm_mx(k_raw, self.ple_norm_key, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        key_n = key_n.reshape(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        q_n = qwen4_rms_norm_mx(hidden_states, self.ple_norm_query, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)
        q_n = q_n.reshape(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        gate = mx.sum(key_n.astype(mx.float32) * q_n.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(self.cfg.hidden_size)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gv = (mx.sigmoid(gate) * mx.expand_dims(val.astype(mx.float32), axis=-2)).astype(hidden_states.dtype).reshape(B, T, -1)
        gv_norm = qwen4_rms_norm_mx(gv, self.ple_norm_conv, self.cfg.rms_norm_eps, group_size=self.cfg.hidden_size)

        st = cache.ple_conv.get(self.layer_idx) if cache is not None else None
        if record_hist and cache is not None and B == 1:
            st_len = self.ple_state_len
            st_init = st if st is not None else mx.zeros((B, st_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            cat_full = mx.concatenate([st_init, gv_norm], axis=1)
            cache.ple_conv_hist[self.layer_idx] = [cat_full[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_out, new_st = self._depthwise_causal_conv1d(gv_norm, self.ple_conv_w, st, dilation=self.ple_dilation)
        if cache is not None:
            cache.ple_conv[self.layer_idx] = new_st
        return gv + conv_out

    def _run_gdn(self, x: mx.array, cache: Qwen4CacheMLX | None, *, record_hist: bool = False) -> mx.array:
        B, T, _ = x.shape
        mixed_qkv, z_raw = self.qkvz_fused(x)
        b_p = x @ self.in_proj_b.T
        a_p = x @ self.in_proj_a.T

        HK = self.cfg.linear_num_key_heads
        HV = self.cfg.linear_num_value_heads
        DK = self.cfg.linear_key_head_dim
        DV = self.cfg.linear_value_head_dim

        # Keep decode, verify (T<=6), and prefill (not record_hist) on the fused register-resident Metal GDN kernels!
        if (
            B == 1
            and (1 <= T <= 6 or not record_hist)
            and mx.default_device() == mx.gpu
            and cache is not None
            and self.cfg.linear_conv_kernel_dim == 4
            and DK == DV
            and (DK % 32) == 0
            and (HV % HK) == 0
        ):
            CD = mixed_qkv.shape[-1]
            c_st = cache.gdn_conv.get(self.layer_idx)
            c_st_f = mx.zeros((3, CD), dtype=mx.float32) if c_st is None else c_st[0].astype(mx.float32)
            S = cache.gdn_rec.get(self.layer_idx)
            S_in = mx.zeros((HV, DV, DK), dtype=mx.float32) if S is None else S[0]
            post_k = _get_q4_gdn_post_k(self.cfg.rms_norm_eps, self.cfg.output_gate_type == "sigmoid")
            nw_f = self.gdn_norm_w.astype(mx.float32)

            if T > 6:
                a_f = a_p[0].astype(mx.float32)
                b_f = b_p[0].astype(mx.float32)
                t_m = _u32(T)
                x_gdn, c_st_out = _q4_gdn_pre_dyn_k(
                    inputs=[mixed_qkv[0], c_st_f, self.conv_w, t_m],
                    template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                    grid=(CD, 1, 1),
                    threadgroup=(DK, 1, 1),
                    output_shapes=[(T, CD), (3, CD)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                y_gdn, S_out = _q4_gdn_step_dyn_k(
                    inputs=[x_gdn, a_f, b_f, self.A_exp_neg, self.dt_bias, S_in, t_m],
                    template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                    grid=(32, DV, HV),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(T, HV * DV), (HV, DV, DK)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                (core_f,) = post_k(
                    inputs=[y_gdn.reshape(-1), z_raw[0].astype(mx.float32).reshape(-1), nw_f],
                    template=[("DV", DV), ("ACT", x.dtype)],
                    grid=(T * HV * DV, 1, 1),
                    threadgroup=(DV, 1, 1),
                    output_shapes=[(T * HV * DV,)],
                    output_dtypes=[mx.float32],
                )
                cache.gdn_conv[self.layer_idx] = mx.expand_dims(c_st_out, axis=0).astype(mixed_qkv.dtype)
                cache.gdn_rec[self.layer_idx] = mx.expand_dims(S_out, axis=0)
                core_all = core_f.astype(x.dtype).reshape(1, T, HV * DV)
                return self.out_proj(core_all)

            if T > 1:
                # Fused multi-step GDN (3 launches instead of 3*T, and 1x state DRAM read/write instead of T*x!)
                a_f = a_p[0].astype(mx.float32)
                b_f = b_p[0].astype(mx.float32)
                x_gdn, c_st_out, c_hist_arr = _q4_gdn_pre_multi_k(
                    inputs=[mixed_qkv[0].astype(mx.float32), c_st_f, self.conv_w],
                    template=[("T_STEPS", T), ("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                    grid=(CD, 1, 1),
                    threadgroup=(DK, 1, 1),
                    output_shapes=[(T, CD), (3, CD), (T, 3, CD)],
                    output_dtypes=[mx.float32, mx.float32, mx.float32],
                )
                y_gdn, S_out = _q4_gdn_step_multi_k(
                    inputs=[x_gdn, a_f, b_f, self.A_exp_neg, self.dt_bias, S_in],
                    template=[("T_STEPS", T), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                    grid=(32, DV, HV),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(T, HV * DV), (HV, DV, DK)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                (core_f,) = post_k(
                    inputs=[y_gdn.reshape(-1), z_raw[0].astype(mx.float32).reshape(-1), nw_f],
                    template=[("DV", DV), ("ACT", x.dtype)],
                    grid=(T * HV * DV, 1, 1),
                    threadgroup=(DV, 1, 1),
                    output_shapes=[(T * HV * DV,)],
                    output_dtypes=[mx.float32],
                )
                cache.gdn_conv[self.layer_idx] = mx.expand_dims(c_st_out, axis=0).astype(mixed_qkv.dtype)
                cache.gdn_rec[self.layer_idx] = mx.expand_dims(S_out, axis=0)
                if record_hist:
                    cache.gdn_conv_hist[self.layer_idx] = c_hist_arr.astype(mixed_qkv.dtype)
                    cache.gdn_rec_rollback[self.layer_idx] = (S_in, x_gdn, a_f, b_f, self.A_exp_neg, self.dt_bias, HK, HV, DK, DV)
                core_all = core_f.astype(x.dtype).reshape(1, T, HV * DV)
                return self.out_proj(core_all)

            x_gdn, c_st_f = _q4_gdn_pre_k(
                inputs=[mixed_qkv[0, 0].astype(mx.float32), c_st_f, self.conv_w],
                template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                grid=(CD, 1, 1),
                threadgroup=(DK, 1, 1),
                output_shapes=[(CD,), (3, CD)],
                output_dtypes=[mx.float32, mx.float32],
            )
            y_gdn, S_in = _q4_gdn_step_k(
                inputs=[x_gdn, a_p[0, 0].astype(mx.float32), b_p[0, 0].astype(mx.float32), self.A_exp_neg, self.dt_bias, S_in],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV),
                threadgroup=(32, 1, 1),
                output_shapes=[(HV * DV,), (HV, DV, DK)],
                output_dtypes=[mx.float32, mx.float32],
            )
            (core_f,) = post_k(
                inputs=[y_gdn, z_raw[0, 0].astype(mx.float32), nw_f],
                template=[("DV", DV), ("ACT", x.dtype)],
                grid=(HV * DV, 1, 1),
                threadgroup=(DV, 1, 1),
                output_shapes=[(HV * DV,)],
                output_dtypes=[mx.float32],
            )
            cache.gdn_conv[self.layer_idx] = mx.expand_dims(c_st_f, axis=0).astype(mixed_qkv.dtype)
            cache.gdn_rec[self.layer_idx] = mx.expand_dims(S_in, axis=0)
            if record_hist:
                cache.gdn_conv_hist[self.layer_idx] = [cache.gdn_conv[self.layer_idx]]
                cache.gdn_rec_hist[self.layer_idx] = [cache.gdn_rec[self.layer_idx]]
            core_all = core_f.astype(x.dtype).reshape(1, 1, HV * DV)
            return self.out_proj(core_all)

        z = z_raw.reshape(B, T, HV, DV)
        c_st = cache.gdn_conv.get(self.layer_idx) if cache is not None else None
        if record_hist and cache is not None and B == 1:
            st_len = self.cfg.linear_conv_kernel_dim - 1
            st_init = c_st if c_st is not None else mx.zeros((B, st_len, mixed_qkv.shape[-1]), dtype=mixed_qkv.dtype)
            cat_c = mx.concatenate([st_init, mixed_qkv], axis=1)
            cache.gdn_conv_hist[self.layer_idx] = [cat_c[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_y, new_c_st = self._depthwise_causal_conv1d(mixed_qkv, self.conv_w, c_st, dilation=1)
        if cache is not None:
            cache.gdn_conv[self.layer_idx] = new_c_st

        q = conv_y[..., : self.key_dim].reshape(B, T, HK, DK)
        k = conv_y[..., self.key_dim : 2 * self.key_dim].reshape(B, T, HK, DK)
        v = conv_y[..., 2 * self.key_dim :].reshape(B, T, HV, DV)

        rep = HV // HK
        if rep > 1:
            q = mx.repeat(q, rep, axis=2)
            k = mx.repeat(k, rep, axis=2)

        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        vf = v.astype(mx.float32)
        qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * (DK ** -0.5)
        kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)

        beta = mx.sigmoid(b_p.astype(mx.float32))
        g = self.A_exp_neg * nn.softplus(a_p.astype(mx.float32) + self.dt_bias)

        # Shared [B, HV, DV, DK] layout matches Metal _q4_gdn_step_k with zero transpose!
        S = cache.gdn_rec.get(self.layer_idx) if cache is not None else None
        if S is None:
            S = mx.zeros((B, HV, DV, DK), dtype=mx.float32)

        if T == 1:
            qt, kt, vt = qf[:, 0], kf[:, 0], vf[:, 0]
            bt, gt = beta[:, 0], mx.exp(g[:, 0])
            S = S * gt[:, :, None, None]
            v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)  # [B, HV, DV]
            delta = (vt - v_pred) * bt[:, :, None]
            S = S + delta[:, :, :, None] * kt[:, :, None, :]
            ot = mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1)
            core = mx.expand_dims(ot, axis=1).astype(x.dtype)
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = [S]
        else:
            outs = []
            s_hist_fb = []
            for t in range(T):
                qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
                bt, gt = beta[:, t], mx.exp(g[:, t])
                S = S * gt[:, :, None, None]
                v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)
                delta = (vt - v_pred) * bt[:, :, None]
                S = S + delta[:, :, :, None] * kt[:, :, None, :]
                if record_hist and cache is not None and B == 1:
                    s_hist_fb.append(S)
                outs.append(mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1))
            core = mx.stack(outs, axis=1).astype(x.dtype)
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = s_hist_fb

        if cache is not None:
            cache.gdn_rec[self.layer_idx] = S

        core = qwen4_rms_norm_gated_mx(
            core.reshape(-1, DV),
            z.reshape(-1, DV),
            self.gdn_norm_w,
            eps=self.cfg.rms_norm_eps,
            activation=self.cfg.output_gate_type,
        ).reshape(B, T, -1)
        return self.out_proj(core)

    def _run_full_attn_common(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        *,
        cache: Qwen4CacheMLX | None,
        start_pos: int,
        record_hist: bool = False,
        custom_rope: bool = False,
    ) -> mx.array:
        B, T, _ = x.shape
        q_raw, k_raw, v_raw = self.qkv_fused(x)

        q_raw = q_raw.reshape(B, T, self.cfg.num_attention_heads, self.cfg.head_dim * 2)
        q, gate = q_raw[..., : self.cfg.head_dim], q_raw[..., self.cfg.head_dim :].reshape(B, T, -1)
        q = qwen4_rms_norm_mx(q, self.q_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        k_new = qwen4_rms_norm_mx(k_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim), self.k_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        v_new = v_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        q, k_new = _apply_partial_rope_mx(q, k_new, cos, sin, axis=1)

        gs = self.cfg.indexer_compress_ratio
        end_pos = start_pos + T
        iqk = _steering_linear(x, self.idx_qk_w)
        iq_dim = self.cfg.indexer_n_heads * self.cfg.indexer_head_dim
        iq = qwen4_rms_norm_mx(iqk[..., :iq_dim].reshape(B, T, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim), self.idx_q_norm, self.cfg.rms_norm_eps)
        iq = _apply_partial_rope_mx(iq, None, cos, sin, axis=2)
        ik = iqk[..., iq_dim:].reshape(B, T, self.cfg.indexer_head_dim)

        li = self.layer_idx
        g_lo, g_hi = start_pos // gs, end_pos // gs
        key_dim = ik.shape[-1]
        rope_dim = cos.shape[-1]
        ring = cache.qsa_k_raw.get(li) if cache is not None else None
        # A partial group may start in an image and finish in a later text chunk.
        # Keep its original rotation with the raw keys, including through verify rollback.
        with_rope = custom_rope or (ring is not None and ring.shape[-1] != key_dim)
        raw = ik
        if with_rope:
            shape = (B, T, rope_dim)
            raw = mx.concatenate([ik, mx.broadcast_to(cos, shape), mx.broadcast_to(sin, shape)], axis=-1)
        ik_ext = raw
        if cache is not None:
            k_parts, v_parts = cache.append_kv(li, start_pos, k_new, v_new)
            if ring is None:
                ring = mx.zeros((B, cache.raw_ring, raw.shape[-1]), dtype=raw.dtype)
                cache.qsa_k_cmp[li] = mx.zeros((B, cache.cap // gs, key_dim), dtype=ik.dtype)
            elif with_rope and ring.shape[-1] == key_dim:
                # The caller appended an image to a previously text-only cache.
                extra = mx.zeros((B, cache.raw_ring, 2 * rope_dim), dtype=raw.dtype)
                prior = start_pos % gs
                if prior:
                    first = start_pos - prior
                    p = first + cache.rope_delta
                    rotations = mx.concatenate([cos_table[p:p + prior], sin_table[p:p + prior]], axis=-1)
                    extra = _write_ring(extra, rotations[None], first)
                ring = mx.concatenate([ring, extra], axis=-1)
            if start_pos % gs:
                prev = mx.arange(g_lo * gs, start_pos) % cache.raw_ring
                ik_ext = mx.concatenate([mx.take(ring, prev, axis=1), raw], axis=1)
            if record_hist:
                cache.qsa_raw_hist[li] = (ring, raw)
            cache.write_raw_ring(li, ring, raw, start_pos)
        else:
            k_parts, v_parts = (k_new,), (v_new,)

        groups = None
        if g_hi > g_lo:
            n = g_hi - g_lo
            grouped = ik_ext[:, :n * gs].reshape(B, n, gs, raw.shape[-1])
            if with_rope:
                gk = grouped[..., :key_dim]
                group_cos = grouped[:, :, 0, key_dim:key_dim + rope_dim]
                group_sin = grouped[:, :, 0, key_dim + rope_dim:]
            else:
                gk = grouped
                starts = mx.arange(g_lo * gs, g_hi * gs, gs)
                group_cos, group_sin = cos_table[starts][None], sin_table[starts][None]
            pooled = mx.mean(gk.astype(mx.float32), axis=2).astype(ik.dtype)
            pooled = qwen4_rms_norm_mx(pooled, self.idx_k_norm, self.cfg.rms_norm_eps)
            groups = _apply_partial_rope_mx(pooled[:, :, None], None,
                                             group_cos, group_sin, axis=2).squeeze(2)
            if cache is not None:
                cache.qsa_k_cmp[li][:, g_lo:g_hi] = groups
        if cache is not None:
            groups = cache.qsa_k_cmp[li]

        attn_out = _qsa_attention(q, iq, groups, k_parts, v_parts, start=start_pos, gs=gs,
                                  budget=self.cfg.indexer_budget, bits=cache.bits if cache is not None else 0)
        attn_out = _fa_gate_c(attn_out.transpose(0, 2, 1, 3).reshape(B, T, -1), gate)
        return self.o_proj(attn_out)

    def forward_pass1(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        start_pos: int,
        record_hist: bool = False,
        custom_rope: bool = False,
        h_norm_in: mx.array | None = None,
        next_norm_w: mx.array | None = None,
    ):
        if self.has_ple:
            hidden_states = hidden_states + self._run_ple(hidden_states, input_ids_np, cache, record_hist=record_hist)
            h_norm_in = None

        can_fuse_cn = (
            hidden_states.dtype == mx.bfloat16
            and self.cfg.hidden_size == 2048
            and self.cfg.hc_count == 4
            and abs(self.cfg.rms_norm_eps - 1e-6) < 1e-12
            and mx.default_device() == mx.gpu
        )
        h_in, hyper_in, inj = self.attn_hc(hidden_states, h_norm=h_norm_in)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=record_hist)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table, cache=cache, start_pos=start_pos, record_hist=record_hist,
                custom_rope=custom_rope,
            )
        if can_fuse_cn and self.mlp_hc.hc_norm.dtype == mx.bfloat16:
            bt = hyper_in.shape[0] * hyper_in.shape[1]
            hidden_states, mlp_h_norm = _q4_hc_combine_norm_k(
                inputs=[hyper_in, a_out, inj, self.mlp_hc.hc_norm],
                grid=(bt * 4 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[hyper_in.shape, hyper_in.shape],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        else:
            hidden_states = _hc_combine_c(hyper_in, a_out, inj)
            mlp_h_norm = None

        h_in, hyper_in, inj = self.mlp_hc(hidden_states, h_norm=mlp_h_norm)
        m_out = self.mlp(h_in)
        if next_norm_w is not None:
            if can_fuse_cn and next_norm_w.dtype == mx.bfloat16:
                bt = hyper_in.shape[0] * hyper_in.shape[1]
                return _q4_hc_combine_norm_k(
                    inputs=[hyper_in, m_out, inj, next_norm_w],
                    grid=(bt * 4 * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[hyper_in.shape, hyper_in.shape],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
            return _hc_combine_c(hyper_in, m_out, inj), None
        return _hc_combine_c(hyper_in, m_out, inj)


class _Qwen4RotaryMLX:
    def __init__(self, cfg, theta):
        self.config = cfg
        rot_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        axes = np.zeros(rot_dim // 2, dtype=np.intp)
        for axis in (1, 2):
            axes[axis:3 * self.config.mrope_section[axis]:3] = axis
        self._mrope_axes = np.tile(axes, 2)
        self.inv_freq = 1.0 / (theta ** (mx.arange(0, rot_dim, 2, dtype=mx.float32) / rot_dim))
        self._rope_len = 0
        self.cos_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)
        self.sin_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)

    def _ensure_rope(self, needed: int) -> None:
        if needed <= self._rope_len:
            return
        new_len = max(needed, self._rope_len * 2, 8192)
        pos = mx.arange(0, new_len, dtype=mx.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        self.cos_table = mx.cos(emb).astype(mx.bfloat16)
        self.sin_table = mx.sin(emb).astype(mx.bfloat16)
        mx.eval(self.cos_table, self.sin_table)
        self._rope_len = new_len

    @staticmethod
    def _positions_3d(position_ids_3d, length):
        positions = np.asarray(position_ids_3d)
        if (positions.shape != (3, length) or not np.issubdtype(positions.dtype, np.integer)
                or positions.min() < 0):
            raise ValueError(f"position_ids_3d must contain nonnegative integers of shape (3, {length})")
        return positions

    def angles(self, start_pos, T, delta, position_ids_3d):
        end_pos = start_pos + T
        if position_ids_3d is None:
            if start_pos + delta < 0:
                raise ValueError("rope_delta produces a negative rotary position")
            self._ensure_rope(end_pos + delta + self.config.indexer_compress_ratio + 16)
            cos = mx.expand_dims(self.cos_table[start_pos + delta:end_pos + delta], axis=0)
            sin = mx.expand_dims(self.sin_table[start_pos + delta:end_pos + delta], axis=0)
        else:
            positions = self._positions_3d(position_ids_3d, T)
            self._ensure_rope(int(positions.max()) + 1)
            # Select T/H/W independently for each rotary frequency, in both halves.
            rows = mx.array(positions[self._mrope_axes].T, dtype=mx.int32)
            columns = mx.arange(len(self._mrope_axes))
            cos, sin = self.cos_table[rows, columns][None], self.sin_table[rows, columns][None]
        return cos, sin


class Qwen4MLXModel(_Qwen4RotaryMLX):
    """Complete Apple Silicon MLX `qwen4-packed-1` and `qwen4-packed-1-split` engine."""

    def __init__(
        self,
        packed_dir: str | Path,
        router_mode: str | None = None,
        cold_cache_mb: int = 256,
        ple_ram_mb: float = 0.0,
        kv_mode: str | None = None,
        ple_table: str | Path | None = None,
    ):
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.packed_dir = Path(packed_dir)
        self._prefix_identity = uuid4().hex
        self.manifest = json.loads((self.packed_dir / "manifest.json").read_text())
        cfg = json.loads((self.packed_dir / "config.json").read_text())
        self.config = Qwen4Config.from_dict(cfg)
        self.is_split = str(self.manifest.get("format", "")).endswith("-split")
        if not self.is_split and router_mode is not None:
            self.set_router_mode(router_mode)

        self.luts = mx.load(str(self.packed_dir / "luts.safetensors"))
        luts_np = {k: np.array(v, dtype=np.float32) for k, v in self.luts.items()}
        rtr_luts = {k: v.astype(mx.float16) for k, v in self.luts.items() if is_rtr_fmt(k)}
        self.fast_luts = build_fast_luts(rtr_luts)

        steering = mx.load(str(self.packed_dir / "steering.safetensors"))
        self._split_routers = SplitRouters(steering, self.manifest, self.config.num_hidden_layers)
        self.router_modes = self.available_router_modes = self._split_routers.modes
        self.active_router_mode = self.manifest.get("default_router_mode")
        if self.is_split and router_mode is not None:
            self.active_router_mode = router_mode
        if self.is_split and self.active_router_mode is not None:
            for i, weight in enumerate(self._split_routers.for_mode(self.active_router_mode)):
                steering[f"model.language_model.layers.{i}.mlp.gate.weight"] = weight
        ple_dir = resolve_ple_table_dir(self.packed_dir, self.manifest, ple_table)
        self.ple_dir = ple_dir
        if ple_dir is None and any(1 <= i <= self.config.num_hidden_layers for i in self.config.ple_layer_ids):
            raise FileNotFoundError(f"Missing Qwen4 n-gram table for {self.packed_dir}. Set ple_table or --ple-table.")

        with ExitStack() as opened:
            self.embed = PackedQwen4EmbedMLX(self.packed_dir, luts_np, gpu_resident=False if self.is_split else None)
            opened.callback(self.embed.close)
            self.lm_head = PackedQwen4LMHeadMLX(self.packed_dir, self.luts, self.fast_luts)
            self.ple_reader = PLETableReader(ple_dir, luts_np, ple_ram_mb) if ple_dir is not None else None
            if self.ple_reader is not None:
                opened.callback(self.ple_reader.close)

            layer_metas = [json.loads((self.packed_dir / f"layer_{i:02d}_meta.json").read_text()) for i in range(self.config.num_hidden_layers)]
            self.cold_store = ColdExpertBlobStore(self.packed_dir, layer_metas, max_cache_bytes=cold_cache_mb * 1024 * 1024) if self.is_split else None
            if self.cold_store is not None:
                opened.callback(self.cold_store.close)

            self.layers: list[Qwen4DecoderLayerMLX] = []
            for i in range(self.config.num_hidden_layers):
                lt = mx.load(str(self.packed_dir / f"layer_{i:02d}_packed.safetensors"))
                self.layers.append(Qwen4DecoderLayerMLX(
                    i, lt, layer_metas[i], steering, self.luts, self.fast_luts, self.config,
                    ple_reader=self.ple_reader, cold_store=self.cold_store,
                ))
                del lt
                # Return the temporary slab and packing buffers before reading the next layer.
                mx.clear_cache()

            self.final_mixer = Qwen4GatedResidualMLX(
                "model.language_model.hyper_connection_mixer", None, None, None, steering, self.luts, self.fast_luts, self.config, use_combine=False
            )

            super().__init__(self.config, self.config.rope_theta)
            self._ensure_rope(max(8192, min(self.config.max_position_embeddings, 32768)))

            self._close_files = weakref.finalize(self, opened.pop_all().close)

    def set_router_mode(self, mode: str) -> None:
        if not self.is_split:
            if mode != "stock":
                raise ValueError(f"Unknown router mode {mode!r} for a whole Qwen4 pack. Available mode: stock")
            return
        for layer, weight in zip(self.layers, self._split_routers.for_mode(mode)):
            layer.mlp.router_w = weight.astype(mx.float32)
        self.active_router_mode = mode

    def close(self) -> None:
        self._close_files()

    def make_cache(self, max_seq: int = 2048) -> Qwen4CacheMLX:
        return Qwen4CacheMLX(self.config, max_seq=max_seq, kv_mode=self.kv_mode)

    def _image_rows(self, ids, image_embeds, image_token_id):
        mask = ids == image_token_id
        count = int(mask.sum())
        images = mx.array(image_embeds)
        if images.shape != (count, self.config.hidden_size):
            raise ValueError(f"Expected image_embeds shape {(count, self.config.hidden_size)}, got {images.shape}")
        rows = np.full(ids.shape, -1, dtype=np.int32)
        rows[mask] = np.arange(count, dtype=np.int32)
        return images, rows

    def _embed_image_rows(self, ids, images, rows):
        x = self.embed.lookup_np(ids)
        batch, token = np.nonzero(rows >= 0)
        if len(token):
            x[mx.array(batch), mx.array(token)] = images[mx.array(rows[batch, token])].astype(x.dtype)
        return x

    def _checked_inputs_embeds(self, ids, inputs_embeds, image_embeds):
        if image_embeds is not None:
            raise ValueError("Pass either inputs_embeds or image_embeds")
        x = mx.array(inputs_embeds, dtype=mx.bfloat16)
        expected = (*ids.shape, self.config.hidden_size)
        if x.shape != expected:
            raise ValueError(f"Expected inputs_embeds shape {expected}, got {x.shape}")
        return x

    def __call__(
        self,
        input_ids: mx.array,
        cache: Qwen4CacheMLX | None = None,
        return_hidden: bool = False,
        *,
        ids_np: np.ndarray | None = None,
        record_hist: bool = False,
        return_wide_hidden: bool = False,
        logits_mode: str = "all",
        inputs_embeds: mx.array | None = None,
        image_embeds: mx.array | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        position_ids_3d: np.ndarray | None = None,
        rope_delta: int = 0,
    ):
        if logits_mode not in ("all", "last", "none"):
            raise ValueError("logits_mode must be 'all', 'last', or 'none'")
        B, T = input_ids.shape
        if ids_np is None:
            ids_np = np.array(input_ids, dtype=np.int64)
        start_pos = cache.seen_tokens if cache is not None else 0
        end_pos = start_pos + T
        delta = int(rope_delta)
        if cache is not None and position_ids_3d is None and not delta:
            delta = cache.rope_delta
        cos, sin = self.angles(start_pos, T, delta, position_ids_3d)
        if inputs_embeds is not None:
            x = self._checked_inputs_embeds(ids_np, inputs_embeds, image_embeds)
        elif image_embeds is not None:
            images, rows = self._image_rows(ids_np, image_embeds, image_token_id)
            x = self._embed_image_rows(ids_np, images, rows)
        elif self.embed._gpu_dense is not None:
            x = self.embed.lookup_gpu(input_ids)
        else:
            x = self.embed.lookup_np(ids_np)
        if cache is not None:
            cache.ensure_capacity(end_pos, batch_size=B)
        h = mx.tile(x, (1, 1, self.config.hc_count))

        custom_rope = position_ids_3d is not None or delta != 0
        h_norm_carry: mx.array | None = None
        n_layers = len(self.layers)
        for li, layer in enumerate(self.layers):
            nxt = self.layers[li + 1] if li + 1 < n_layers else None
            nxt_w = nxt.attn_hc.hc_norm if (nxt is not None and not nxt.has_ple) else None
            if nxt_w is not None:
                h, h_norm_carry = layer.forward_pass1(
                    h, ids_np, cos, sin, self.cos_table, self.sin_table, cache,
                    start_pos=start_pos, record_hist=record_hist, custom_rope=custom_rope,
                    h_norm_in=h_norm_carry, next_norm_w=nxt_w,
                )
            else:
                h = layer.forward_pass1(
                    h, ids_np, cos, sin, self.cos_table, self.sin_table, cache,
                    start_pos=start_pos, record_hist=record_hist, custom_rope=custom_rope,
                    h_norm_in=h_norm_carry,
                )
                h_norm_carry = None
        if cache is not None:
            cache.seen_tokens += T
            cache.rope_delta = delta
        # Native MTP consumes the residual before the final mixer. For its prompt
        # chunks only the last token requiring logits needs the target mixer.
        if return_wide_hidden:
            logits = None
            if logits_mode != "none":
                logits = self.lm_head(self.final_mixer(h[:, -1:] if logits_mode == "last" else h))
            return logits, h
        if logits_mode == "none" and not return_hidden:
            return None
        h_final = self.final_mixer(h)
        logits = None if logits_mode == "none" else self.lm_head(h_final[:, -1:] if logits_mode == "last" else h_final)
        return (logits, h_final) if return_hidden else logits

    def prefill(
        self, prompt_ids, cache: Qwen4CacheMLX, *, chunk: int | None = None,
        drafter: Qwen4DrafterMLX | Qwen4NativeMTPMLX | None = None,
        d_kv: Qwen4DrafterCacheMLX | Qwen4NativeMTPCacheMLX | None = None,
        output_head: bool = True,
        inputs_embeds: mx.array | None = None, image_embeds: mx.array | None = None,
        image_token_id: int = IMAGE_TOKEN_ID, position_ids_3d: np.ndarray | None = None, rope_delta: int = 0,
    ):
        """Append a prompt or suffix, returning its last-token logits and hidden state."""
        ids = np.asarray(prompt_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Qwen4 prefill requires a nonempty prompt")
        if (drafter is None) != (d_kv is None):
            raise ValueError("Pass both drafter and d_kv for incremental drafter prefill")
        if d_kv is not None and (d_kv.seen != max(0, cache.seen_tokens - 1)
                                 or (cache.seen_tokens and d_kv.last_hidden is None)):
            raise ValueError("Target and drafter prefill must resume at the same prefix")
        if inputs_embeds is not None:
            inputs_embeds = self._checked_inputs_embeds(ids, inputs_embeds, image_embeds)
        if image_embeds is not None:
            images, rows = self._image_rows(ids, image_embeds, image_token_id)
        if position_ids_3d is not None:
            position_ids_3d = self._positions_3d(position_ids_3d, ids.shape[1])
        step = chunk if chunk and chunk > 0 else default_qwen4_prefill_chunk()
        wide = drafter is not None and drafter.needs_wide_hidden
        logits = h_cur = None
        for i in range(0, ids.shape[1], step):
            part = ids[:, i:i + step]
            embeddings = None
            if image_embeds is not None:
                embeddings = self._embed_image_rows(part, images, rows[:, i:i + step])
            elif inputs_embeds is not None:
                embeddings = inputs_embeds[:, i:i + step]
            elif drafter is not None:
                embeddings = self.embed.lookup_np(part)
            positions = None if position_ids_3d is None else position_ids_3d[:, i:i + step]
            last = i + part.shape[1] == ids.shape[1]
            need_hidden = drafter is not None or (last and output_head)
            result = self(mx.array(part, dtype=mx.int32), cache, return_hidden=need_hidden, ids_np=part,
                          logits_mode="last" if last and output_head else "none", inputs_embeds=embeddings,
                          position_ids_3d=positions, rope_delta=rope_delta, return_wide_hidden=wide)
            if need_hidden:
                logits, h = result
                h_cur = mx.array(h[:, -1:])
                if d_kv is not None:
                    offset = int(d_kv.last_hidden is None)
                    if wide:
                        d_kv.rope_delta = cache.rope_delta
                    if offset < part.shape[1]:
                        previous = h[:, :-1] if offset else mx.concatenate([d_kv.last_hidden, h[:, :-1]], axis=1)
                        tok_emb = embeddings[:, offset:]
                        if wide:
                            drafter.step(tok_emb, previous, kv_cache=d_kv, logits=False,
                                         position_ids_3d=None if positions is None else positions[:, offset:])
                        else:
                            drafter.step(tok_emb, previous, kv_cache=d_kv)
                    d_kv.last_hidden = h_cur
            pending = d_kv.pending_arrays() if d_kv is not None else ()
            cache.materialize(logits, h_cur, *pending)
        return logits, h_cur


class Qwen4DrafterCacheMLX:
    """Tiny pre-allocated 2-layer causal KV cache for `Qwen4DrafterMLX` (~4 KB/token)."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, max_seq: int = 2048):
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.cap = max(1, int(max_seq))
        self.seen = 0
        self.last_hidden: mx.array | None = None
        self.k = [mx.zeros((1, n_kv_heads, self.cap, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]
        self.v = [mx.zeros((1, n_kv_heads, self.cap, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]

    def ensure_capacity(self, needed: int, batch_size: int | None = None) -> None:
        if batch_size is not None and self.k[0].shape[0] != batch_size:
            if self.seen:
                raise ValueError("Qwen4 drafter cache batch size changed during inference")
            self.cap = max(self.cap, needed)
            shape = (batch_size, self.n_kv_heads, self.cap, self.head_dim)
            self.k = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
            self.v = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
        if needed <= self.cap:
            return
        new_cap = _grown_capacity(self.cap, needed)
        for buffers in (self.k, self.v):
            for li in range(self.n_layers):
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        self.cap = new_cap

    def snapshot_cpu(self) -> dict[str, Any]:
        snap = {"seen": self.seen, "last_hidden": self.last_hidden,
                "k": [mx.array(a[:, :, :self.seen]) for a in self.k],
                "v": [mx.array(a[:, :, :self.seen]) for a in self.v]}
        mx.eval(snap)
        return snap

    def pending_arrays(self):
        return self.k, self.v

    def truncate(self, pos: int) -> None:
        if not 0 <= pos <= self.seen:
            raise ValueError(f"Cannot truncate drafter cache from {self.seen} to {pos}")
        self.seen = pos

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        self.seen = snap["seen"]
        self.cap = max(self.cap, self.seen)
        self.k = [_pad_capacity(a, 2, self.cap) for a in snap["k"]]
        self.v = [_pad_capacity(a, 2, self.cap) for a in snap["v"]]
        self.last_hidden = snap["last_hidden"]


def _repack_nvfp4r_to_mlx_q4(lin: PackedQwen4LinearMLX) -> tuple[mx.array, mx.array, mx.array]:
    """Decode `nvfp4r` drafter weight once at load time into native Metal 4 `bfloat16` 4-bit (`group_size=64`)."""
    e2m1, e4m3, H16 = _nvfp4_luts_mx()
    m, n = lin.m, lin.n
    c = lin.codes.astype(mx.uint32)
    lo = e2m1[c & 0xF]
    hi = e2m1[c >> 4]
    vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
    bs = e4m3[lin.block_scales.astype(mx.uint32)]
    W_rot = (vals * bs[..., None]) * lin.outer.astype(mx.float32).reshape(1, 1, 1)
    # Undo block-16 Hadamard input rotation: x @ (H16 diag(s_blk))^T @ W_rot^T = x @ (W_rot @ H16 * s_blk)^T
    W_eff = ((W_rot @ H16) * lin.s_blk.astype(mx.float32)[None, None, :]).reshape(m, n).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(W_eff, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def _drafter_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Lower-right causal attention for a chunk appended after any length of prefix."""
    b, heads, length, dim = q.shape
    end = k.shape[2]
    if length == 1 or end <= 2048:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if length > 1 else None)
    if mx.default_device() == mx.gpu:
        try:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal", force_fused=True)
        except ValueError as exc:
            if "no fused kernel" not in str(exc):
                raise

    # CPU and head sizes without a Metal flash-attention kernel. Merge key tiles
    # with online softmax so even the fallback has bounded score storage.
    kv_heads = k.shape[1]
    reps = heads // kv_heads
    outputs = []
    for i in range(0, length, 64):
        n = min(64, length - i)
        qt = q[:, :, i:i + n].astype(mx.float32).reshape(b, kv_heads, reps * n, dim)
        positions = mx.arange(end - length + i, end - length + i + n)[:, None]
        stop = end - length + i + n
        maximum = mx.full((b, kv_heads, reps * n, 1), -mx.inf)
        denom = mx.zeros_like(maximum)
        total = mx.zeros_like(qt)
        for j in range(0, stop, 2048):
            hi = min(j + 2048, stop)
            kt, vt = k[:, :, j:hi].astype(mx.float32), v[:, :, j:hi].astype(mx.float32)
            scores = (qt @ kt.swapaxes(-1, -2) * scale).reshape(b, kv_heads, reps, n, hi - j)
            scores = mx.where(mx.arange(j, hi) <= positions, scores, -mx.inf).reshape(b, kv_heads, reps * n, hi - j)
            m = mx.maximum(maximum, mx.max(scores, axis=-1, keepdims=True))
            rescale = mx.exp(maximum - m)
            weights = mx.exp(scores - m)
            total = total * rescale + weights @ vt
            denom = denom * rescale + mx.sum(weights, axis=-1, keepdims=True)
            maximum = m
            mx.eval(total, denom, maximum)
        outputs.append((total / denom).reshape(b, heads, n, dim).astype(q.dtype))
    return mx.concatenate(outputs, axis=2)


class Qwen4DrafterMLX:
    """51.9 MB 4-bit `nvfp4r` 2-layer Eagle-3 speculative drafter on Apple Silicon MLX."""

    needs_wide_hidden = False
    default_draft_steps = 2

    def __init__(self, drafter_dir: str | Path):
        p = Path(drafter_dir)
        self.packed_dir = p
        self._prefix_identity = uuid4().hex
        self.cfg = json.loads((p / "config.json").read_text())
        self.d_model = int(self.cfg["d_model"])
        self.n_heads = int(self.cfg["n_heads"])
        self.n_kv_heads = int(self.cfg["n_kv_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(self.cfg["n_layers"])
        st = mx.load(str(p / "drafter_4bit.safetensors"))
        use_fast_q4 = self.d_model >= 512 and (self.d_model % 64) == 0

        def _mk(nm: str):
            info = self.cfg["linears"][nm]
            td = {k[len(nm) + 1 :]: v for k, v in st.items() if k.startswith(nm + ".")}
            lin = PackedQwen4LinearMLX("nvfp4r", tuple(info["shape"]), td, {})
            if use_fast_q4 and (lin.n % 64) == 0:
                wq, sc, bi = _repack_nvfp4r_to_mlx_q4(lin)
                return lambda x, _wq=wq, _sc=sc, _bi=bi: mx.quantized_matmul(x, _wq, _sc, _bi, transpose=True, group_size=64, bits=4)
            return lin

        self.fc_fuse = _mk("fc_fuse")
        self.norm_out = st["norm_out.weight"].astype(mx.bfloat16)
        self.blocks = []
        for i in range(self.n_layers):
            bp = f"blocks.{i}"
            self.blocks.append({
                "norm1": st[f"{bp}.norm1.weight"].astype(mx.bfloat16),
                "q_proj": _mk(f"{bp}.q_proj"),
                "k_proj": _mk(f"{bp}.k_proj"),
                "v_proj": _mk(f"{bp}.v_proj"),
                "o_proj": _mk(f"{bp}.o_proj"),
                "norm2": st[f"{bp}.norm2.weight"].astype(mx.bfloat16),
                "gate_proj": _mk(f"{bp}.gate_proj"),
                "up_proj": _mk(f"{bp}.up_proj"),
                "down_proj": _mk(f"{bp}.down_proj"),
            })

    def make_cache(self, max_seq: int = 2048) -> Qwen4DrafterCacheMLX:
        return Qwen4DrafterCacheMLX(self.n_layers, self.n_kv_heads, self.head_dim, max_seq=max_seq)

    @staticmethod
    @mx.compile
    def _rms(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype) * w

    def step(
        self,
        tok_emb: mx.array,
        h_prev: mx.array,
        kv_cache: Qwen4DrafterCacheMLX | None = None,
    ) -> mx.array:
        x = self.fc_fuse(mx.concatenate([tok_emb, h_prev], axis=-1))
        B, T, D = x.shape
        scale = self.head_dim ** -0.5
        if kv_cache is not None:
            pos = kv_cache.seen
            end = pos + T
            kv_cache.ensure_capacity(end, batch_size=B)
        for bi, blk in enumerate(self.blocks):
            u = self._rms(x, blk["norm1"])
            q = blk["q_proj"](u).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = blk["k_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = blk["v_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if kv_cache is not None:
                kv_cache.k[bi][:, :, pos:end, :] = k
                kv_cache.v[bi][:, :, pos:end, :] = v
                k_all = kv_cache.k[bi][:, :, :end, :]
                v_all = kv_cache.v[bi][:, :, :end, :]
            else:
                k_all, v_all = k, v
            att = _drafter_attention(q, k_all, v_all, scale)
            att = att.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + blk["o_proj"](att)
            m = self._rms(x, blk["norm2"])
            x = x + blk["down_proj"](nn.silu(blk["gate_proj"](m)) * blk["up_proj"](m))
        if kv_cache is not None:
            kv_cache.seen = end
        return self._rms(x, self.norm_out)


def _sampling_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    """Return Qwen4's normalized sampling distribution for each vocabulary row."""
    logits = logits.astype(mx.float32)
    if temp <= 0.0:
        return (mx.arange(logits.shape[-1]) == mx.argmax(logits, axis=-1, keepdims=True)).astype(mx.float32)
    # Qwen4 keeps ties at the kth logit and includes the token immediately
    # after an exact nucleus boundary. Inkling's filters differ in both cases.
    # Metal flushes subnormal scalars. Use CPU double precision only when
    # temperature scaling is outside Metal's normal single-precision range.
    wide_temp = not 2.0**-126 <= temp <= 2.0**126
    if 0 < top_k < logits.shape[-1] and not wide_temp:
        # Fast O(V) top-k selection before sorting (avoids full 248K argsort + scatter!)
        top_idx = mx.argpartition(-logits, top_k, axis=-1)[..., :top_k]
        top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
        if 0.0 < top_p < 1.0:
            sub_ord = mx.argsort(-top_vals, axis=-1)
            top_idx = mx.take_along_axis(top_idx, sub_ord, axis=-1)
            top_vals = mx.take_along_axis(top_vals, sub_ord, axis=-1)
        top_vals = top_vals - mx.max(top_vals, axis=-1, keepdims=True)
        top_probs = logits_to_probs(top_vals, temp=temp)
        if 0.0 < top_p < 1.0:
            kept = mx.where(mx.cumsum(top_probs, axis=-1, inclusive=False) <= top_p, top_probs, 0.0)
            top_probs = kept / mx.sum(kept, axis=-1, keepdims=True)
        return mx.put_along_axis(mx.zeros_like(logits), top_idx, top_probs, axis=-1)
    with mx.stream(mx.cpu) if wide_temp else nullcontext():
        if wide_temp:
            logits = logits.astype(mx.float64)
        order = None
        if 0.0 < top_p < 1.0:
            order = mx.argsort(-logits, axis=-1)
            logits = mx.take_along_axis(logits, order, axis=-1)
        if 0 < top_k < logits.shape[-1]:
            if order is not None:
                threshold = logits[..., top_k - 1:top_k]
            else:
                idx = logits.shape[-1] - top_k
                threshold = mx.partition(logits, idx, axis=-1)[..., idx:idx + 1]
            logits = mx.where(logits >= threshold, logits, -math.inf)
        logits = logits - mx.max(logits, axis=-1, keepdims=True)
        if wide_temp:
            logits = mx.where(logits == -math.inf, -math.inf, logits / mx.array(temp, mx.float64)).astype(mx.float32)
            temp = 1.0
    probs = logits_to_probs(logits, temp=temp)
    if order is not None:
        kept = mx.where(mx.cumsum(probs, axis=-1, inclusive=False) <= top_p, probs, 0.0)
        kept = kept / mx.sum(kept, axis=-1, keepdims=True)
        probs = mx.put_along_axis(mx.zeros_like(probs), order, kept, axis=-1)
    return probs


def _draw_token(weights: mx.array, key: mx.array | None) -> mx.array:
    # Categorical accepts unnormalized weights in log space. log(0) is -inf.
    return mx.random.categorical(mx.log(weights), key=key)


@mx.compile
def _verification_weights(probs: mx.array) -> mx.array:
    # Multiply all probabilities by the same power of two before subtracting.
    # Metal flushes FP32 subnormals in arithmetic. Decode their mantissas in
    # integer space so even the smallest positive residual stays representable.
    probs = probs.astype(mx.float32)
    bits = probs.view(mx.uint32)
    return mx.where(bits < (1 << 23), bits.astype(mx.float32) * 2.0**-117, probs * 2.0**32)


def _verify_sampled(
    proposals: mx.array, draft_probs: mx.array, target_probs: mx.array, *, key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Verify a draft block and draw its correction or bonus in vocabulary order."""
    k = proposals.shape[0]
    if k == 0:
        return [int(_draw_token(_verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p = _verification_weights(target_probs[rows, proposals])
    q = _verification_weights(draft_probs[rows, proposals])
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (q > 0) & ((p >= q) | (uniforms * q < p))
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = _verification_weights(target_probs[matches])
    q_row = _verification_weights(draft_probs[mx.minimum(matches, k - 1)])
    residual = mx.maximum(p_row - q_row, 0.0)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = _draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


def _sparse_topk_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> tuple[mx.array, mx.array]:
    """Return sparse `(top_idx[..., K], top_probs[..., K])` without allocating a full-vocab array."""
    logits = logits.astype(mx.float32)
    top_idx = mx.argpartition(-logits, top_k, axis=-1)[..., :top_k]
    top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
    if 0.0 < top_p < 1.0:
        sub_ord = mx.argsort(-top_vals, axis=-1)
        top_idx = mx.take_along_axis(top_idx, sub_ord, axis=-1)
        top_vals = mx.take_along_axis(top_vals, sub_ord, axis=-1)
    top_vals = top_vals - mx.max(top_vals, axis=-1, keepdims=True)
    top_probs = logits_to_probs(top_vals, temp=temp)
    if 0.0 < top_p < 1.0:
        kept = mx.where(mx.cumsum(top_probs, axis=-1, inclusive=False) <= top_p, top_probs, 0.0)
        top_probs = kept / mx.sum(kept, axis=-1, keepdims=True)
    return top_idx, top_probs


def _verify_sampled_sparse(
    proposals: mx.array,
    q_idxs: mx.array,
    q_probs: mx.array,
    p_idxs: mx.array,
    p_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification on sparse top-K distributions (zero 248K allocations)."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    u_final_mx = mx.random.uniform(shape=(), key=final_key)
    mx.eval(proposals, q_idxs, q_probs, p_idxs, p_probs, u_arr, u_final_mx)
    props = [int(x) for x in proposals.tolist()]
    qi_np = np.asarray(q_idxs, dtype=np.int64)
    qp_np = np.asarray(q_probs, dtype=np.float64)
    pi_np = np.asarray(p_idxs, dtype=np.int64)
    pp_np = np.asarray(p_probs, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)
    u_final = float(u_final_mx.item())

    n = 0
    for j in range(k):
        tok = props[j]
        pm = pp_np[j, pi_np[j] == tok]
        qm = qp_np[j, qi_np[j] == tok]
        pv = float(pm.sum()) if pm.size else 0.0
        qv = float(qm.sum()) if qm.size else 0.0
        if qv > 0.0 and (pv >= qv or us[j] * qv < pv):
            n += 1
        else:
            break

    # Draw correction/bonus token in vocabulary order from p_row (if n == k) or norm(max(p_row - q_row, 0))
    p_map: dict[int, float] = {}
    for idx_v, pr_v in zip(pi_np[n], pp_np[n]):
        if pr_v > 0.0:
            p_map[int(idx_v)] = p_map.get(int(idx_v), 0.0) + float(pr_v)
    if n < k:
        q_map: dict[int, float] = {}
        for idx_v, qr_v in zip(qi_np[n], qp_np[n]):
            if qr_v > 0.0:
                q_map[int(idx_v)] = q_map.get(int(idx_v), 0.0) + float(qr_v)
        res = {tid: pv - q_map.get(tid, 0.0) for tid, pv in p_map.items() if pv > q_map.get(tid, 0.0)}
        cand = res if res else p_map
    else:
        cand = p_map
    if not cand:
        cand = {int(pi_np[n, 0]): 1.0}
    ids_c = sorted(cand.keys())
    w_c = np.array([cand[tid] for tid in ids_c], dtype=np.float64)
    w_c /= w_c.sum()
    pick = int(np.searchsorted(np.cumsum(w_c), u_final, side="right"))
    pick = min(pick, len(ids_c) - 1)
    return props[:n] + [ids_c[pick]], n


def _sample_next_mx(
    logits: mx.array, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0, *, key: mx.array | None = None,
) -> int:
    lg = logits.astype(mx.float32).reshape(-1)
    if temp <= 0.0:
        tok = mx.argmax(lg)
        mx.eval(tok)
        return int(tok.item())
    if 0 < top_k < lg.shape[-1] and (2.0**-126 <= temp <= 2.0**126):
        ti, tp = _sparse_topk_probs(lg, temp, top_p, top_k)
        local = _draw_token(tp, key)
        tok = ti[local]
        mx.eval(tok)
        return int(tok.item())
    return int(_draw_token(_sampling_probs(lg, temp, top_p, top_k), key).item())


Qwen4PackedModelMLX = Qwen4MLXModel


def load_qwen4(
    path_or_dir: str | Path,
    router_mode: str | None = None,
    ple_ram_mb: float = 0.0,
    kv_mode: str | None = None,
    ple_table: str | Path | None = None,
):
    from transformers import AutoTokenizer

    p = Path(path_or_dir)
    model = Qwen4MLXModel(
        p,
        router_mode=router_mode,
        ple_ram_mb=ple_ram_mb,
        kv_mode=kv_mode,
        ple_table=ple_table,
    )
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    return model, tok


def _qwen4_disk_fingerprint(model: Qwen4MLXModel, drafter: Any = None) -> str:
    """Stable disk cache key across server restarts for a Qwen4 model + KV mode + optional drafter."""
    h = hashlib.sha256()
    p = Path(model.packed_dir).resolve()
    h.update(str(p).encode())
    for fname in ("manifest.json", "config.json"):
        fp = p / fname
        if fp.exists():
            h.update(fp.read_bytes())
    ple_dir = getattr(model, "ple_dir", None)
    ple_tag = str(Path(ple_dir).resolve()) if ple_dir is not None else ""
    h.update(f"|router={model.active_router_mode}|kv={model.kv_mode}|ple={ple_tag}".encode())
    if drafter is not None:
        h.update(f"|drafter={type(drafter).__name__}".encode())
        dp = getattr(drafter, "packed_dir", None)
        if dp is not None:
            dp = Path(dp).resolve()
            h.update(str(dp).encode())
            for fname in ("manifest.json", "config.json", "meta.json"):
                dfp = dp / fname
                if dfp.exists():
                    h.update(dfp.read_bytes())
    else:
        h.update(b"|drafter=none")
    return h.hexdigest()[:24]


def _mx_dtype_from_str(name: str):
    key = name.split(".")[-1]
    return getattr(mx, key)


def _serialize_qwen4_cache_part(
    prefix: str,
    snap: dict[str, Any],
    parent_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Serialize a `Qwen4CacheMLX` (or `Qwen4NativeMTPCacheMLX`) snapshot with optional KV delta slicing."""
    tensors: dict[str, mx.array] = {}
    seen = int(snap["seen_tokens"])
    p_seen = int(parent_meta["seen_tokens"]) if parent_meta is not None else 0
    delta_kv = p_seen if (0 < p_seen <= seen) else 0

    kv_layers: dict[str, list[int]] = {}
    empty_kv: dict[str, list[Any]] = {}
    for name in Qwen4CacheMLX._kv_names:
        d = snap.get(name) or {}
        layers = sorted(int(k) for k in d.keys())
        kv_layers[name] = layers
        for li in layers:
            arr = d[li]
            if seen > delta_kv:
                tensors[f"{prefix}.{name}.{li}"] = mx.contiguous(arr[:, :, delta_kv:seen])
            elif seen == 0:
                empty_kv[f"{name}.{li}"] = [list(arr.shape), str(arr.dtype)]

    cmp_d = snap.get("qsa_k_cmp") or {}
    cmp_layers = sorted(int(k) for k in cmp_d.keys())
    cur_groups = int(next(iter(cmp_d.values())).shape[1]) if cmp_layers else 0
    p_groups = int(parent_meta.get("cmp_groups", 0)) if parent_meta is not None else 0
    delta_cmp = p_groups if (0 < p_groups <= cur_groups) else 0
    empty_cmp: dict[str, list[Any]] = {}
    for li in cmp_layers:
        arr = cmp_d[li]
        if cur_groups > delta_cmp:
            tensors[f"{prefix}.qsa_k_cmp.{li}"] = mx.contiguous(arr[:, delta_cmp:cur_groups])
        elif cur_groups == 0:
            empty_cmp[str(li)] = [list(arr.shape), str(arr.dtype)]

    fixed_layers: dict[str, list[int]] = {}
    fixed_nones: dict[str, list[int]] = {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d = snap.get(name) or {}
        present, nones = [], []
        for li in sorted(int(k) for k in d.keys()):
            arr = d[li]
            if arr is None:
                nones.append(li)
            else:
                present.append(li)
                tensors[f"{prefix}.{name}.{li}"] = mx.contiguous(arr)
        fixed_layers[name] = present
        if nones:
            fixed_nones[name] = nones

    ple_ctx_meta = {
        str(int(li)): (None if v is None else np.asarray(v, dtype=np.int64).tolist())
        for li, v in (snap.get("ple_ctx") or {}).items()
    }

    meta: dict[str, Any] = {
        "seen": int(snap["seen"]),
        "seen_tokens": seen,
        "rope_delta": int(snap.get("rope_delta", 0)),
        "kv_mode": str(snap["kv_mode"]),
        "delta_kv": delta_kv,
        "cmp_groups": cur_groups,
        "delta_cmp": delta_cmp,
        "kv_layers": kv_layers,
        "cmp_layers": cmp_layers,
        "fixed_layers": fixed_layers,
        "ple_ctx": ple_ctx_meta,
    }
    if empty_kv:
        meta["empty_kv"] = empty_kv
    if empty_cmp:
        meta["empty_cmp"] = empty_cmp
    if fixed_nones:
        meta["fixed_nones"] = fixed_nones

    if "raw_history" in snap:
        rh = snap["raw_history"]
        meta["has_raw_history"] = rh is not None
        if rh is not None:
            rh_len = int(rh.shape[1])
            p_rh = int(parent_meta.get("raw_history_len", 0)) if (parent_meta and parent_meta.get("has_raw_history")) else 0
            delta_rh = p_rh if (0 < p_rh <= rh_len) else 0
            meta["raw_history_len"] = rh_len
            meta["delta_rh"] = delta_rh
            if rh_len > delta_rh:
                tensors[f"{prefix}.raw_history"] = mx.contiguous(rh[:, delta_rh:rh_len])
            elif rh_len == 0:
                meta["empty_rh"] = [list(rh.shape), str(rh.dtype)]
    if "last_hidden" in snap:
        lh = snap["last_hidden"]
        meta["has_last_hidden"] = lh is not None
        if lh is not None:
            tensors[f"{prefix}.last_hidden"] = mx.contiguous(lh)

    return tensors, meta


def _restore_qwen4_cache_part(
    prefix: str,
    chain_part_metas: list[dict[str, Any]],
    chain_tensors: list[dict[str, mx.array]],
) -> dict[str, Any]:
    """Reconstruct a `Qwen4CacheMLX` (or `Qwen4NativeMTPCacheMLX`) snapshot from a `[base, delta1, ...]` chain."""
    leaf_meta = chain_part_metas[-1]
    leaf_tensors = chain_tensors[-1]
    snap: dict[str, Any] = {
        "seen": int(leaf_meta["seen"]),
        "seen_tokens": int(leaf_meta["seen_tokens"]),
        "rope_delta": int(leaf_meta.get("rope_delta", 0)),
        "kv_mode": str(leaf_meta["kv_mode"]),
    }

    def _concat_chain(tk: str, delta_field: str, axis: int) -> mx.array | None:
        parts: list[mx.array] = []
        for pm, ts in zip(chain_part_metas, chain_tensors):
            if int(pm.get(delta_field, 0)) == 0:
                parts.clear()
            arr = ts.get(tk)
            if arr is not None:
                parts.append(arr)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=axis)

    empty_kv = leaf_meta.get("empty_kv") or {}
    for name in Qwen4CacheMLX._kv_names:
        d: dict[int, mx.array] = {}
        for li in leaf_meta["kv_layers"].get(name, ()):
            arr = _concat_chain(f"{prefix}.{name}.{li}", "delta_kv", axis=2)
            if arr is None and f"{name}.{li}" in empty_kv:
                shp, dt = empty_kv[f"{name}.{li}"]
                arr = mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt))
            if arr is None:
                raise KeyError(f"Missing tensor {prefix}.{name}.{li} in disk prompt cache chain")
            d[int(li)] = arr
        snap[name] = d

    empty_cmp = leaf_meta.get("empty_cmp") or {}
    cmp_d: dict[int, mx.array] = {}
    for li in leaf_meta.get("cmp_layers", ()):
        arr = _concat_chain(f"{prefix}.qsa_k_cmp.{li}", "delta_cmp", axis=1)
        if arr is None and str(li) in empty_cmp:
            shp, dt = empty_cmp[str(li)]
            arr = mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt))
        if arr is None:
            raise KeyError(f"Missing tensor {prefix}.qsa_k_cmp.{li} in disk prompt cache chain")
        cmp_d[int(li)] = arr
    snap["qsa_k_cmp"] = cmp_d

    fixed_nones = leaf_meta.get("fixed_nones") or {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d_f: dict[int, mx.array | None] = {}
        for li in leaf_meta["fixed_layers"].get(name, ()):
            d_f[int(li)] = leaf_tensors[f"{prefix}.{name}.{li}"]
        for li in fixed_nones.get(name, ()):
            d_f[int(li)] = None
        snap[name] = d_f

    snap["ple_ctx"] = {
        int(k): (None if v is None else np.asarray(v, dtype=np.int64))
        for k, v in (leaf_meta.get("ple_ctx") or {}).items()
    }

    if "has_raw_history" in leaf_meta:
        if leaf_meta["has_raw_history"]:
            rh = _concat_chain(f"{prefix}.raw_history", "delta_rh", axis=1)
            if rh is None and "empty_rh" in leaf_meta:
                shp, dt = leaf_meta["empty_rh"]
                rh = mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt))
            snap["raw_history"] = rh
        else:
            snap["raw_history"] = None
    if "has_last_hidden" in leaf_meta:
        snap["last_hidden"] = leaf_tensors[f"{prefix}.last_hidden"] if leaf_meta["has_last_hidden"] else None

    return snap


def _serialize_qwen4_snapshot(
    snap: dict[str, Any],
    parent_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Serialize `{"target": ..., "drafter": ...}` into `(tensors, meta_fields)` with delta support."""
    p_target = parent_meta.get("target") if parent_meta is not None else None
    tensors, t_meta = _serialize_qwen4_cache_part("t", snap["target"], parent_meta=p_target)

    d_snap = snap.get("drafter")
    d_meta: dict[str, Any] | None = None
    if d_snap is not None:
        if "kv_mode" in d_snap:
            p_drafter = (
                parent_meta.get("drafter")
                if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "native_mtp")
                else None
            )
            d_tensors, dm = _serialize_qwen4_cache_part("d", d_snap, parent_meta=p_drafter)
            tensors.update(d_tensors)
            dm["kind"] = "native_mtp"
            d_meta = dm
        else:
            # Legacy Eagle-3 Qwen4DrafterCacheMLX snapshot
            d_seen = int(d_snap["seen"])
            p_drafter = (
                parent_meta.get("drafter")
                if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "eagle3")
                else None
            )
            p_d_seen = int(p_drafter["seen"]) if p_drafter is not None else 0
            delta_d = p_d_seen if (0 < p_d_seen <= d_seen) else 0
            n_layers = len(d_snap["k"])
            for i in range(n_layers):
                if d_seen > delta_d:
                    tensors[f"d.k.{i}"] = mx.contiguous(d_snap["k"][i][:, :, delta_d:d_seen])
                    tensors[f"d.v.{i}"] = mx.contiguous(d_snap["v"][i][:, :, delta_d:d_seen])
            lh = d_snap.get("last_hidden")
            if lh is not None:
                tensors["d.last_hidden"] = mx.contiguous(lh)
            d_meta = {
                "kind": "eagle3",
                "seen": d_seen,
                "n_layers": n_layers,
                "delta_kv": delta_d,
                "has_last_hidden": lh is not None,
            }

    return tensors, {"target": t_meta, "drafter": d_meta}


def _restore_qwen4_chain(chain: list[tuple[dict[str, Any], Path]]) -> dict[str, Any]:
    """Reconstruct `{"target": ..., "drafter": ...}` from a `[base, delta1, ...]` disk chain."""
    loaded = [mx.load(str(tp)) for _, tp in chain]
    t_snap = _restore_qwen4_cache_part("t", [m["target"] for m, _ in chain], loaded)

    leaf_d = chain[-1][0].get("drafter")
    d_snap: dict[str, Any] | None = None
    if leaf_d is not None:
        if leaf_d.get("kind") == "native_mtp":
            d_snap = _restore_qwen4_cache_part("d", [m["drafter"] for m, _ in chain], loaded)
        elif leaf_d.get("kind") == "eagle3":
            n_layers = int(leaf_d["n_layers"])
            ks, vs = [], []
            for i in range(n_layers):
                k_parts, v_parts = [], []
                for (m, _), ts in zip(chain, loaded):
                    dm = m.get("drafter") or {}
                    if int(dm.get("delta_kv", 0)) == 0:
                        k_parts.clear()
                        v_parts.clear()
                    if f"d.k.{i}" in ts:
                        k_parts.append(ts[f"d.k.{i}"])
                        v_parts.append(ts[f"d.v.{i}"])
                ks.append(k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2))
                vs.append(v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2))
            lh = loaded[-1]["d.last_hidden"] if leaf_d.get("has_last_hidden") else None
            d_snap = {"seen": int(leaf_d["seen"]), "last_hidden": lh, "k": ks, "v": vs}

    snap = {"target": t_snap, "drafter": d_snap}
    mx.eval(snap)
    return snap


_ST_DTYPE_MAP = {
    mx.bfloat16: ("BF16", 2),
    mx.float16: ("F16", 2),
    mx.float32: ("F32", 4),
    mx.uint32: ("U32", 4),
    mx.int32: ("I32", 4),
    mx.uint8: ("U8", 1),
    mx.int64: ("I64", 8),
}
_ST_STR_TO_MX = {v[0]: k for k, v in _ST_DTYPE_MAP.items()}
MAX_QWEN4_DELTA_CHAIN = 8


def _atomic_save_mlx_streaming(path: Path, specs: list[tuple[str, tuple[int, ...], Any, Any]]) -> int:
    """Write standard `.safetensors` streaming 1 tensor at a time (bounded peak RAM even at 256K context)."""
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp.safetensors")
    hdr: dict[str, Any] = {}
    off = 0
    for name, shape, dtype, _ in specs:
        st_dt, itemsize = _ST_DTYPE_MAP[dtype]
        nel = 1
        for d in shape:
            nel *= int(d)
        nb = nel * itemsize
        hdr[name] = {"dtype": st_dt, "shape": [int(d) for d in shape], "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for _name, _shape, _dtype, producer in specs:
                arr = mx.contiguous(producer())
                mx.eval(arr)
                raw = memoryview(np.asarray(arr.view(mx.uint8)))
                f.write(raw)
                del raw, arr
        size = tmp.stat().st_size
        os.replace(tmp, path)
        return size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _open_safetensors_header(path: Path) -> tuple[Any, dict[str, Any], int]:
    f = open(path, "rb")
    try:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        return f, hdr, 8 + hlen
    except Exception:
        f.close()
        raise


def _read_safetensors_tensor(f: Any, hdr: dict[str, Any], data_base: int, name: str) -> mx.array:
    info = hdr[name]
    lo, hi = info["data_offsets"]
    f.seek(data_base + lo)
    raw = f.read(hi - lo)
    dt = _ST_STR_TO_MX[info["dtype"]]
    return mx.array(np.frombuffer(raw, dtype=np.uint8)).view(dt).reshape(info["shape"])


def _plan_qwen4_cache_stream(
    prefix: str,
    cache_obj: Any,
    parent_meta: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Any]], dict[str, Any]]:
    """Build lazy 1-tensor-at-a-time streaming specs directly from live `Qwen4CacheMLX` / `Qwen4NativeMTPCacheMLX`."""
    specs: list[tuple[str, tuple[int, ...], Any, Any]] = []
    seen = int(cache_obj.seen_tokens)
    p_seen = int(parent_meta["seen_tokens"]) if parent_meta is not None else 0
    delta_kv = p_seen if (0 < p_seen <= seen) else 0

    kv_layers: dict[str, list[int]] = {}
    empty_kv: dict[str, list[Any]] = {}
    for name in Qwen4CacheMLX._kv_names:
        d = getattr(cache_obj, name) or {}
        layers = sorted(int(k) for k in d.keys())
        kv_layers[name] = layers
        for li in layers:
            arr = d[li]
            if seen > delta_kv:
                shp = (int(arr.shape[0]), int(arr.shape[1]), seen - delta_kv, int(arr.shape[3]))
                specs.append((f"{prefix}.{name}.{li}", shp, arr.dtype, lambda a=arr, s=delta_kv, e=seen: a[:, :, s:e]))
            elif seen == 0:
                empty_kv[f"{name}.{li}"] = [[int(arr.shape[0]), int(arr.shape[1]), 0, int(arr.shape[3])], str(arr.dtype)]

    cmp_d = cache_obj.qsa_k_cmp or {}
    cmp_layers = sorted(int(k) for k in cmp_d.keys())
    gs = int(cache_obj.cfg.indexer_compress_ratio)
    cur_groups = seen // gs if cmp_layers else 0
    p_groups = int(parent_meta.get("cmp_groups", 0)) if parent_meta is not None else 0
    delta_cmp = p_groups if (0 < p_groups <= cur_groups) else 0
    empty_cmp: dict[str, list[Any]] = {}
    for li in cmp_layers:
        arr = cmp_d[li]
        if cur_groups > delta_cmp:
            shp = (int(arr.shape[0]), cur_groups - delta_cmp, int(arr.shape[2]))
            specs.append((f"{prefix}.qsa_k_cmp.{li}", shp, arr.dtype, lambda a=arr, s=delta_cmp, e=cur_groups: a[:, s:e]))
        elif cur_groups == 0:
            empty_cmp[str(li)] = [[int(arr.shape[0]), 0, int(arr.shape[2])], str(arr.dtype)]

    fixed_layers: dict[str, list[int]] = {}
    fixed_nones: dict[str, list[int]] = {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d = getattr(cache_obj, name) or {}
        present, nones = [], []
        for li in sorted(int(k) for k in d.keys()):
            arr = d[li]
            if arr is None:
                nones.append(li)
            else:
                present.append(li)
                specs.append((f"{prefix}.{name}.{li}", tuple(int(x) for x in arr.shape), arr.dtype, lambda a=arr: a))
        fixed_layers[name] = present
        if nones:
            fixed_nones[name] = nones

    ple_ctx_meta = {
        str(int(li)): (None if v is None else np.asarray(v, dtype=np.int64).tolist())
        for li, v in (cache_obj.ple_ctx or {}).items()
    }

    meta: dict[str, Any] = {
        "seen": seen,
        "seen_tokens": seen,
        "rope_delta": int(cache_obj.rope_delta),
        "kv_mode": str(cache_obj.kv_mode),
        "delta_kv": delta_kv,
        "cmp_groups": cur_groups,
        "delta_cmp": delta_cmp,
        "kv_layers": kv_layers,
        "cmp_layers": cmp_layers,
        "fixed_layers": fixed_layers,
        "ple_ctx": ple_ctx_meta,
    }
    if empty_kv:
        meta["empty_kv"] = empty_kv
    if empty_cmp:
        meta["empty_cmp"] = empty_cmp
    if fixed_nones:
        meta["fixed_nones"] = fixed_nones

    if hasattr(cache_obj, "raw_history"):
        rh = cache_obj.raw_history
        meta["has_raw_history"] = rh is not None
        if rh is not None:
            rh_len = seen
            p_rh = int(parent_meta.get("raw_history_len", 0)) if (parent_meta and parent_meta.get("has_raw_history")) else 0
            delta_rh = p_rh if (0 < p_rh <= rh_len) else 0
            meta["raw_history_len"] = rh_len
            meta["delta_rh"] = delta_rh
            if rh_len > delta_rh:
                shp = (int(rh.shape[0]), rh_len - delta_rh, int(rh.shape[2]))
                specs.append((f"{prefix}.raw_history", shp, rh.dtype, lambda a=rh, s=delta_rh, e=rh_len: a[:, s:e]))
            elif rh_len == 0:
                meta["empty_rh"] = [[int(rh.shape[0]), 0, int(rh.shape[2])], str(rh.dtype)]
    if hasattr(cache_obj, "last_hidden"):
        lh = cache_obj.last_hidden
        meta["has_last_hidden"] = lh is not None
        if lh is not None:
            specs.append((f"{prefix}.last_hidden", tuple(int(x) for x in lh.shape), lh.dtype, lambda a=lh: a))

    return specs, meta


def _stream_restore_qwen4_cache_into(
    prefix: str,
    target_cache: Any,
    chain_part_metas: list[dict[str, Any]],
    opened_files: list[tuple[Any, dict[str, Any], int]],
) -> None:
    """Restore a `[base, delta1, ...]` chain directly into `target_cache` 1 tensor at a time (1.0x peak KV RAM!)."""
    leaf_meta = chain_part_metas[-1]
    if str(leaf_meta["kv_mode"]) != str(target_cache.kv_mode):
        raise ValueError("Qwen4 snapshot KV mode differs from the active cache")
    seen = int(leaf_meta["seen_tokens"])
    gs = int(target_cache.cfg.indexer_compress_ratio)
    target_cache.cap = max(target_cache.cap, ((seen + gs - 1) // gs) * gs)
    cap = target_cache.cap

    def _restore_grow_tensor(tk: str, delta_field: str, axis: int, total_cap: int, empty_spec: list[Any] | None) -> mx.array:
        base_idx = 0
        for idx, pm in enumerate(chain_part_metas):
            if int(pm.get(delta_field, 0)) == 0:
                base_idx = idx
        buf = None
        for pm, (fh, hdr, dbase) in zip(chain_part_metas[base_idx:], opened_files[base_idx:]):
            if tk not in hdr:
                continue
            part = _read_safetensors_tensor(fh, hdr, dbase, tk)
            if buf is None:
                shp = list(part.shape)
                shp[axis] = total_cap
                buf = mx.zeros(tuple(shp), dtype=part.dtype)
            st = int(pm.get(delta_field, 0))
            slen = int(part.shape[axis])
            if axis == 2:
                buf[:, :, st : st + slen] = part
            else:
                buf[:, st : st + slen] = part
            mx.eval(buf)
            del part
        if buf is None and empty_spec is not None:
            shp, dt = list(empty_spec[0]), _mx_dtype_from_str(empty_spec[1])
            shp[axis] = total_cap
            buf = mx.zeros(tuple(shp), dtype=dt)
            mx.eval(buf)
        if buf is None:
            raise KeyError(f"Missing tensor {tk} in disk prompt cache chain")
        return buf

    empty_kv = leaf_meta.get("empty_kv") or {}
    for name in Qwen4CacheMLX._kv_names:
        d: dict[int, mx.array] = {}
        for li in leaf_meta["kv_layers"].get(name, ()):
            d[int(li)] = _restore_grow_tensor(f"{prefix}.{name}.{li}", "delta_kv", 2, cap, empty_kv.get(f"{name}.{li}"))
        setattr(target_cache, name, d)

    empty_cmp = leaf_meta.get("empty_cmp") or {}
    cmp_d: dict[int, mx.array] = {}
    for li in leaf_meta.get("cmp_layers", ()):
        cmp_d[int(li)] = _restore_grow_tensor(f"{prefix}.qsa_k_cmp.{li}", "delta_cmp", 1, cap // gs, empty_cmp.get(str(li)))
    target_cache.qsa_k_cmp = cmp_d

    leaf_fh, leaf_hdr, leaf_dbase = opened_files[-1]
    fixed_nones = leaf_meta.get("fixed_nones") or {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d_f: dict[int, mx.array | None] = {}
        for li in leaf_meta["fixed_layers"].get(name, ()):
            arr = _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, f"{prefix}.{name}.{li}")
            mx.eval(arr)
            d_f[int(li)] = arr
        for li in fixed_nones.get(name, ()):
            d_f[int(li)] = None
        setattr(target_cache, name, d_f)

    target_cache.ple_ctx = {
        int(k): (None if v is None else np.asarray(v, dtype=np.int64))
        for k, v in (leaf_meta.get("ple_ctx") or {}).items()
    }
    target_cache.seen_tokens = seen
    target_cache.rope_delta = int(leaf_meta.get("rope_delta", 0))
    target_cache.clear_verify_history()

    if "has_raw_history" in leaf_meta:
        if leaf_meta["has_raw_history"]:
            target_cache.raw_history = _restore_grow_tensor(f"{prefix}.raw_history", "delta_rh", 1, cap, leaf_meta.get("empty_rh"))
        else:
            target_cache.raw_history = None
    if "has_last_hidden" in leaf_meta:
        if leaf_meta["has_last_hidden"]:
            lh = _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, f"{prefix}.last_hidden")
            mx.eval(lh)
            target_cache.last_hidden = lh
        else:
            target_cache.last_hidden = None


class Qwen4PromptCache(CudaPromptCache):
    """In-memory (+ optional atomic delta-saved NVMe/disk) exact-prefix snapshots for Qwen4 MLX."""

    def __init__(
        self,
        max_entries: int = 2,
        min_tokens: int = 256,
        cache_dir: str | Path | None = None,
        max_disk_gb: float = 20.0,
        min_disk_grow: int = 1,
    ):
        super().__init__(
            max_entries=max_entries,
            min_tokens=min_tokens,
            cache_dir=cache_dir,
            max_disk_gb=max_disk_gb,
        )
        self.min_disk_grow = int(max(1, min_disk_grow))
        self._disk_index: dict[str, dict[str, Any]] = {}
        if self.cache_dir is not None:
            self._load_disk_index()

    def _meta_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{eid}.meta.json"

    def _tensor_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{eid}.safetensors"

    def _load_disk_index(self) -> None:
        self._disk_index.clear()
        assert self.cache_dir is not None
        # Sweep stale temp files left by an abrupt SIGKILL / power loss.
        for tmp in self.cache_dir.glob(".qwen4_*.tmp*"):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        for mp in sorted(self.cache_dir.glob("qwen4_*.meta.json")):
            try:
                meta = json.loads(mp.read_text())
                eid = meta["id"]
                if meta.get("version") != CACHE_FORMAT_VERSION:
                    continue
                if not self._tensor_path(eid).exists():
                    mp.unlink(missing_ok=True)
                    continue
                self._disk_index[eid] = meta
            except Exception:
                continue
        # Remove orphaned .safetensors files that have no matching indexed meta.
        for tp in self.cache_dir.glob("qwen4_*.safetensors"):
            eid = tp.name[: -len(".safetensors")]
            if eid not in self._disk_index:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _resolve_chain(self, eid: str) -> list[tuple[dict[str, Any], Path]] | None:
        chain: list[tuple[dict[str, Any], Path]] = []
        seen: set[str] = set()
        cur: str | None = eid
        while cur is not None:
            if cur in seen or cur not in self._disk_index:
                return None
            seen.add(cur)
            meta = self._disk_index[cur]
            tp = self._tensor_path(cur)
            if not tp.exists():
                return None
            chain.append((meta, tp))
            cur = meta.get("parent_id")
        chain.reverse()
        return chain

    def _best_disk_prefix(
        self, ids: list[int], disk_key: str, *, strict: bool = True
    ) -> dict[str, Any] | None:
        best = None
        for meta in self._disk_index.values():
            if meta.get("disk_key") != disk_key:
                continue
            toks = meta["tokens"]
            n = len(toks)
            if (n < len(ids) if strict else n <= len(ids)) and (best is None or n > len(best["tokens"])):
                if ids[:n] == toks and self._resolve_chain(meta["id"]) is not None:
                    best = meta
        return best

    def _prune_superseded(self, new_eid: str) -> None:
        """When a fresh base snapshot is written, prune older unreferenced strict-prefix chains of the same conversation."""
        if self.cache_dir is None or new_eid not in self._disk_index:
            return
        new_meta = self._disk_index[new_eid]
        if new_meta.get("parent_id") is not None:
            return
        dkey = new_meta.get("disk_key")
        toks = new_meta["tokens"]
        n_new = len(toks)
        while True:
            referenced = {m.get("parent_id") for m in self._disk_index.values() if m.get("parent_id")}
            doomed = [
                eid for eid, m in self._disk_index.items()
                if eid != new_eid
                and eid not in referenced
                and m.get("disk_key") == dkey
                and len(m["tokens"]) < n_new
                and toks[: len(m["tokens"])] == m["tokens"]
            ]
            if not doomed:
                break
            for eid in doomed:
                self._disk_index.pop(eid, None)
                for p in (self._meta_path(eid), self._tensor_path(eid)):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _evict_disk(self) -> None:
        if self.max_disk_bytes <= 0 or self.cache_dir is None:
            return
        total = sum(int(m.get("bytes", 0)) for m in self._disk_index.values())
        if total <= self.max_disk_bytes:
            return
        while total > self.max_disk_bytes and self._disk_index:
            referenced = {m.get("parent_id") for m in self._disk_index.values() if m.get("parent_id")}
            leaves = [m for eid, m in self._disk_index.items() if eid not in referenced]
            if not leaves:
                break
            victim = min(leaves, key=lambda m: float(m.get("used_at", 0.0)))
            eid = victim["id"]
            total -= int(victim.get("bytes", 0))
            self._disk_index.pop(eid, None)
            for p in (self._meta_path(eid), self._tensor_path(eid)):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def match(
        self,
        ids: Sequence[int],
        model_key: str = "",
        *,
        disk_key: str | None = None,
    ) -> tuple[list[int], dict] | None:
        ids_l = list(ids)
        mem_best = None
        for e in self._entries:
            n = len(e["tokens"])
            if e["model_key"] == model_key and n < len(ids_l) and (mem_best is None or n > len(mem_best["tokens"])):
                if ids_l[:n] == e["tokens"]:
                    mem_best = e

        if self.cache_dir is not None:
            dkey = disk_key if disk_key is not None else model_key
            disk_meta = self._best_disk_prefix(ids_l, dkey, strict=True)
            if disk_meta is not None and (mem_best is None or len(disk_meta["tokens"]) > len(mem_best["tokens"])):
                chain = self._resolve_chain(disk_meta["id"])
                if chain is not None:
                    try:
                        snap = _restore_qwen4_chain(chain)
                    except Exception as e:
                        print(f"[Qwen4PromptCache] failed to restore {disk_meta['id']}: {e}", file=sys.stderr, flush=True)
                    else:
                        disk_meta["used_at"] = time.time()
                        try:
                            _atomic_write_json(self._meta_path(disk_meta["id"]), disk_meta)
                        except OSError:
                            pass
                        toks = list(disk_meta["tokens"])
                        if self.max_entries > 0:
                            self._clock += 1
                            self._entries.append({"tokens": toks, "state": snap, "model_key": model_key, "used": self._clock})
                            self._entries.sort(key=lambda e: e["used"], reverse=True)
                            del self._entries[self.max_entries :]
                        return toks, snap

        if mem_best is not None:
            self._clock += 1
            mem_best["used"] = self._clock
            return mem_best["tokens"], mem_best["state"]
        return None

    def store(
        self,
        tokens: Sequence[int],
        state: dict,
        model_key: str = "",
        *,
        disk_key: str | None = None,
    ) -> None:
        toks = [int(t) for t in tokens]
        if len(toks) < self.min_tokens:
            return
        if self.max_entries > 0:
            n = len(toks)
            self._entries = [
                e for e in self._entries
                if not (e["model_key"] == model_key and len(e["tokens"]) <= n and toks[: len(e["tokens"])] == e["tokens"])
            ]
            self._clock += 1
            self._entries.append({"tokens": toks, "state": state, "model_key": model_key, "used": self._clock})
            self._entries.sort(key=lambda e: e["used"], reverse=True)
            del self._entries[self.max_entries :]

        if self.cache_dir is None:
            return
        dkey = disk_key if disk_key is not None else model_key
        existing = self._best_disk_prefix(toks, dkey, strict=False)
        if existing is not None and len(existing["tokens"]) == len(toks):
            return
        if existing is not None and (len(toks) - len(existing["tokens"])) < self.min_disk_grow:
            return
        parent_meta = None
        chain_depth = 0
        if existing is not None:
            chain = self._resolve_chain(existing["id"])
            if chain is not None and len(chain) < MAX_QWEN4_DELTA_CHAIN:
                parent_meta = existing
                chain_depth = len(chain)
        try:
            tensors, extra = _serialize_qwen4_snapshot(state, parent_meta=parent_meta)
            eid = f"qwen4_{int(time.time())}_{uuid4().hex[:8]}"
            n_bytes = _atomic_save_mlx(self._tensor_path(eid), tensors)
            meta = {
                "version": CACHE_FORMAT_VERSION,
                "id": eid,
                "disk_key": dkey,
                "parent_id": parent_meta["id"] if parent_meta is not None else None,
                "chain_depth": chain_depth,
                "tokens": toks,
                "bytes": int(n_bytes),
                "used_at": time.time(),
                **extra,
            }
            _atomic_write_json(self._meta_path(eid), meta)
            self._disk_index[eid] = meta
            if parent_meta is None:
                self._prune_superseded(eid)
            self._evict_disk()
        except Exception as e:
            print(f"[Qwen4PromptCache] save skipped: {e}", file=sys.stderr, flush=True)

    def match_into_caches(
        self,
        ids: Sequence[int],
        cache: Qwen4CacheMLX,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
    ) -> int:
        """Stream-restore best matching disk prefix directly into `cache` & `d_kv` (zero intermediate KV copy!)."""
        if self.cache_dir is None:
            hit = self.match(ids, model_key=model_key, disk_key=disk_key)
            if hit is None:
                return 0
            tokens, snap = hit
            cache.restore_from_snapshot(snap["target"])
            if d_kv is not None:
                d_kv.restore_from_snapshot(snap["drafter"])
            return len(tokens)
        ids_l = list(ids)
        dkey = disk_key if disk_key is not None else model_key
        disk_meta = self._best_disk_prefix(ids_l, dkey, strict=True)
        if disk_meta is None:
            return 0
        chain = self._resolve_chain(disk_meta["id"])
        if chain is None:
            return 0
        opened: list[tuple[Any, dict[str, Any], int]] = []
        try:
            for _, tp in chain:
                opened.append(_open_safetensors_header(tp))
            _stream_restore_qwen4_cache_into("t", cache, [m["target"] for m, _ in chain], opened)
            leaf_d = chain[-1][0].get("drafter")
            if d_kv is not None and leaf_d is not None:
                if leaf_d.get("kind") == "native_mtp":
                    _stream_restore_qwen4_cache_into("d", d_kv, [m["drafter"] for m, _ in chain], opened)
                elif leaf_d.get("kind") == "eagle3":
                    d_seen = int(leaf_d["seen"])
                    d_kv.cap = max(d_kv.cap, d_seen)
                    n_layers = int(leaf_d["n_layers"])
                    base_idx = 0
                    for idx, (m, _) in enumerate(chain):
                        if int((m.get("drafter") or {}).get("delta_kv", 0)) == 0:
                            base_idx = idx
                    ks, vs = [], []
                    for i in range(n_layers):
                        kb = vb = None
                        for (m, _), (fh, hdr, dbase) in zip(chain[base_idx:], opened[base_idx:]):
                            if f"d.k.{i}" not in hdr:
                                continue
                            kp = _read_safetensors_tensor(fh, hdr, dbase, f"d.k.{i}")
                            vp = _read_safetensors_tensor(fh, hdr, dbase, f"d.v.{i}")
                            if kb is None:
                                kb = mx.zeros((kp.shape[0], kp.shape[1], d_kv.cap, kp.shape[3]), dtype=kp.dtype)
                                vb = mx.zeros((vp.shape[0], vp.shape[1], d_kv.cap, vp.shape[3]), dtype=vp.dtype)
                            st = int((m.get("drafter") or {}).get("delta_kv", 0))
                            kb[:, :, st : st + kp.shape[2]] = kp
                            vb[:, :, st : st + vp.shape[2]] = vp
                            mx.eval(kb, vb)
                            del kp, vp
                        ks.append(kb)
                        vs.append(vb)
                    d_kv.k = ks
                    d_kv.v = vs
                    d_kv.seen = d_seen
                    lfh, lhdr, ldbase = opened[-1]
                    if leaf_d.get("has_last_hidden"):
                        lh = _read_safetensors_tensor(lfh, lhdr, ldbase, "d.last_hidden")
                        mx.eval(lh)
                        d_kv.last_hidden = lh
                    else:
                        d_kv.last_hidden = None
        except Exception as e:
            print(f"[Qwen4PromptCache] streaming restore failed for {disk_meta['id']}: {e}", file=sys.stderr, flush=True)
            cache.clear()
            if d_kv is not None:
                d_kv.clear()
            return 0
        finally:
            for fh, _, _ in opened:
                fh.close()
        disk_meta["used_at"] = time.time()
        try:
            _atomic_write_json(self._meta_path(disk_meta["id"]), disk_meta)
        except OSError:
            pass
        return len(disk_meta["tokens"])

    def store_from_caches(
        self,
        tokens: Sequence[int],
        cache: Qwen4CacheMLX,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
    ) -> None:
        """Stream-save directly from live `cache` & `d_kv` 1 tensor at a time (zero full-KV RAM copy!)."""
        toks = [int(t) for t in tokens]
        if self.cache_dir is None or len(toks) < self.min_tokens:
            return
        dkey = disk_key if disk_key is not None else model_key
        existing = self._best_disk_prefix(toks, dkey, strict=False)
        if existing is not None and len(existing["tokens"]) == len(toks):
            return
        if existing is not None and (len(toks) - len(existing["tokens"])) < self.min_disk_grow:
            return
        parent_meta = None
        chain_depth = 0
        if existing is not None:
            chain = self._resolve_chain(existing["id"])
            if chain is not None and len(chain) < MAX_QWEN4_DELTA_CHAIN:
                parent_meta = existing
                chain_depth = len(chain)
        try:
            p_target = parent_meta.get("target") if parent_meta is not None else None
            specs, t_meta = _plan_qwen4_cache_stream("t", cache, parent_meta=p_target)
            d_meta: dict[str, Any] | None = None
            if d_kv is not None:
                if hasattr(d_kv, "kv_mode"):
                    p_drafter = (
                        parent_meta.get("drafter")
                        if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "native_mtp")
                        else None
                    )
                    d_specs, dm = _plan_qwen4_cache_stream("d", d_kv, parent_meta=p_drafter)
                    specs.extend(d_specs)
                    dm["kind"] = "native_mtp"
                    d_meta = dm
                else:
                    d_seen = int(d_kv.seen)
                    p_drafter = (
                        parent_meta.get("drafter")
                        if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "eagle3")
                        else None
                    )
                    p_d_seen = int(p_drafter["seen"]) if p_drafter is not None else 0
                    delta_d = p_d_seen if (0 < p_d_seen <= d_seen) else 0
                    n_layers = len(d_kv.k)
                    for i in range(n_layers):
                        if d_seen > delta_d:
                            ka, va = d_kv.k[i], d_kv.v[i]
                            specs.append((f"d.k.{i}", (int(ka.shape[0]), int(ka.shape[1]), d_seen - delta_d, int(ka.shape[3])), ka.dtype, lambda a=ka, s=delta_d, e=d_seen: a[:, :, s:e]))
                            specs.append((f"d.v.{i}", (int(va.shape[0]), int(va.shape[1]), d_seen - delta_d, int(va.shape[3])), va.dtype, lambda a=va, s=delta_d, e=d_seen: a[:, :, s:e]))
                    lh = d_kv.last_hidden
                    if lh is not None:
                        specs.append(("d.last_hidden", tuple(int(x) for x in lh.shape), lh.dtype, lambda a=lh: a))
                    d_meta = {
                        "kind": "eagle3",
                        "seen": d_seen,
                        "n_layers": n_layers,
                        "delta_kv": delta_d,
                        "has_last_hidden": lh is not None,
                    }
            eid = f"qwen4_{int(time.time())}_{uuid4().hex[:8]}"
            n_bytes = _atomic_save_mlx_streaming(self._tensor_path(eid), specs)
            meta = {
                "version": CACHE_FORMAT_VERSION,
                "id": eid,
                "disk_key": dkey,
                "parent_id": parent_meta["id"] if parent_meta is not None else None,
                "chain_depth": chain_depth,
                "tokens": toks,
                "bytes": int(n_bytes),
                "used_at": time.time(),
                "target": t_meta,
                "drafter": d_meta,
            }
            _atomic_write_json(self._meta_path(eid), meta)
            self._disk_index[eid] = meta
            if parent_meta is None:
                self._prune_superseded(eid)
            self._evict_disk()
        except Exception as e:
            print(f"[Qwen4PromptCache] streaming save skipped: {e}", file=sys.stderr, flush=True)


def stream_qwen4(
    model: Qwen4MLXModel,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    eos_ids: set[int] | None = None,
    drafter: Qwen4DrafterMLX | Qwen4NativeMTPMLX | None = None,
    draft_steps: int | None = None,
    prefill_chunk: int | None = None,
    prompt_cache: Qwen4PromptCache | None = None,
    stats_out: dict[str, Any] | None = None,
    image_embeds: mx.array | None = None,
    image_token_id: int = IMAGE_TOKEN_ID,
    position_ids_3d: np.ndarray | None = None,
    rope_delta: int = 0,
) -> Iterator[list[int]]:
    sampling = temp > 0.0
    if sampling and max_tokens <= 0:
        return
    rng_key = mx.random.key(int(seed) & ((1 << 64) - 1)) if sampling and seed is not None else None

    def next_key() -> mx.array | None:
        nonlocal rng_key
        if rng_key is None:
            return None
        rng_key, draw_key = mx.random.split(rng_key)
        return draw_key

    eos = eos_ids or {model.config.eos_token_id}
    t0 = time.perf_counter()
    n = len(prompt_ids)
    max_seq = min(n + max_tokens + 64, max(2048, n + 1024))
    cache = model.make_cache(max_seq=max_seq)
    if draft_steps is None:
        draft_steps = drafter.default_draft_steps if drafter is not None else 0
    drafter = drafter if draft_steps > 0 else None
    wide = drafter is not None and drafter.needs_wide_hidden
    d_kv = drafter.make_cache(max_seq=max_seq) if drafter is not None else None
    reused = 0
    if image_embeds is not None or position_ids_3d is not None or rope_delta:
        prompt_cache = None  # Text prefix keys identify token IDs only.
    if prompt_cache is not None and (prompt_cache.max_entries > 0 or prompt_cache.cache_dir is not None) and n - 1 >= max(1, prompt_cache.min_tokens):
        key = json.dumps((str(model.packed_dir), model._prefix_identity, model.active_router_mode,
                          model.kv_mode, drafter._prefix_identity if drafter is not None else None))
        dkey = _qwen4_disk_fingerprint(model, drafter) if prompt_cache.cache_dir is not None else None
        if prompt_cache.max_entries == 0 and prompt_cache.cache_dir is not None:
            # Pure-disk streaming path: 1.0x peak KV RAM (enables 256K context on 24 GB unified memory!).
            reused = prompt_cache.match_into_caches(prompt_ids, cache, d_kv, model_key=key, disk_key=dkey)
            if reused < n - 1:
                model.prefill(prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv,
                              output_head=False)
                cache.materialize()
                if d_kv is not None:
                    mx.eval(*d_kv.pending_arrays())
                prompt_cache.store_from_caches(prompt_ids[:-1], cache, d_kv, model_key=key, disk_key=dkey)
        else:
            hit = prompt_cache.match(prompt_ids, model_key=key, disk_key=dkey)
            if hit is not None:
                tokens, snap = hit
                cache.restore_from_snapshot(snap["target"])
                if d_kv is not None:
                    d_kv.restore_from_snapshot(snap["drafter"])
                del snap
                reused = len(tokens)
            if reused < n - 1:
                model.prefill(prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv,
                              output_head=False)
                snap = {"target": cache.snapshot_cpu(), "drafter": d_kv.snapshot_cpu() if d_kv is not None else None}
                prompt_cache.store(prompt_ids[:-1], snap, model_key=key, disk_key=dkey)
                del snap
    logits, h_cur = model.prefill(prompt_ids[cache.seen_tokens:], cache, chunk=prefill_chunk,
                                  drafter=drafter, d_kv=d_kv, image_embeds=image_embeds,
                                  image_token_id=image_token_id, position_ids_3d=position_ids_3d, rope_delta=rope_delta)
    del image_embeds, position_ids_3d
    prompt_s = time.perf_counter() - t0
    if stats_out is not None:
        # A streaming caller can close the generator as soon as it sees EOS.
        stats_out.update(prompt_s=prompt_s, prompt_cached_tokens=reused)
    next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())

    generated = 1
    yield [next_id]
    if next_id in eos or generated >= max_tokens:
        if stats_out is not None:
            stats_out.update({"rounds_s": 0.0, "decode_tokens": 0})
        return

    t_dec = time.perf_counter()
    decode_tokens = 0
    verify_calls = 0

    while generated < max_tokens:
        k_d = min(draft_steps, max_tokens - generated) if drafter is not None else 0
        if k_d <= 0:
            step_np = np.array([[next_id]], dtype=np.int64)
            step_in = mx.array(step_np, dtype=mx.int32)
            logits = model(step_in, cache=cache, ids_np=step_np)
            next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())
            generated += 1
            decode_tokens += 1
            yield [next_id]
            if next_id in eos:
                break
        else:
            assert drafter is not None and d_kv is not None
            d_base = d_kv.seen
            draft_ids: list[int] = []
            draft_probs: list[mx.array] = []
            draft_q_idxs: list[mx.array] = []
            use_sparse_samp = sampling and 0 < top_k < model.config.vocab_size and (2.0**-126 <= temp <= 2.0**126)
            use_draft_vocab = model.lm_head.can_draft_vocab and (not sampling or use_sparse_samp)
            h_d = h_cur
            if model.embed._gpu_dense is not None:
                # Pipelined GPU draft loop: zero CPU-GPU syncs across all k_d draft steps!
                t_d_mx = mx.array([[next_id]], dtype=mx.int32)
                draft_tok_mxs: list[mx.array] = []
                for _ in range(k_d):
                    emb_d = model.embed.lookup_gpu(t_d_mx)
                    if use_draft_vocab:
                        if wide:
                            mixed_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv, logits=None)
                        else:
                            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                            mixed_d = h_d
                        lg_d, d_vids = model.lm_head.draft_logits(mixed_d)
                        if use_sparse_samp:
                            lqi, qp = _sparse_topk_probs(lg_d[0, 0], temp, top_p, top_k)
                            qi = d_vids[lqi]
                            draft_q_idxs.append(qi)
                            draft_probs.append(qp)
                            tok_d = qi[_draw_token(qp, next_key())]
                        else:
                            tok_d = d_vids[mx.argmax(lg_d[0, 0])]
                    else:
                        if wide:
                            lg_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                        else:
                            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                            lg_d = model.lm_head(h_d)
                        if use_sparse_samp:
                            qi, qp = _sparse_topk_probs(lg_d[0, 0], temp, top_p, top_k)
                            draft_q_idxs.append(qi)
                            draft_probs.append(qp)
                            tok_d = qi[_draw_token(qp, next_key())]
                        elif sampling:
                            q = _sampling_probs(lg_d[0, 0], temp, top_p, top_k)
                            draft_probs.append(q)
                            tok_d = _draw_token(q, next_key())
                        else:
                            tok_d = mx.argmax(lg_d[0, 0])
                    draft_tok_mxs.append(tok_d)
                    t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
                draft_stack = mx.stack(draft_tok_mxs)
                mx.eval(draft_stack, h_d)
                draft_ids = [int(x) for x in draft_stack.tolist()]
            else:
                t_d = next_id
                for _ in range(k_d):
                    emb_d = model.embed.lookup_np(np.array([[t_d]], dtype=np.int64))
                    if use_draft_vocab:
                        if wide:
                            mixed_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv, logits=None)
                        else:
                            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                            mixed_d = h_d
                        lg_d, d_vids = model.lm_head.draft_logits(mixed_d)
                        if use_sparse_samp:
                            lqi, qp = _sparse_topk_probs(lg_d[0, 0], temp, top_p, top_k)
                            qi = d_vids[lqi]
                            draft_q_idxs.append(qi)
                            draft_probs.append(qp)
                            tok_d = qi[_draw_token(qp, next_key())]
                        else:
                            tok_d = d_vids[mx.argmax(lg_d[0, 0])]
                    else:
                        if wide:
                            lg_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                        else:
                            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
                            lg_d = model.lm_head(h_d)
                        if use_sparse_samp:
                            qi, qp = _sparse_topk_probs(lg_d[0, 0], temp, top_p, top_k)
                            draft_q_idxs.append(qi)
                            draft_probs.append(qp)
                            tok_d = qi[_draw_token(qp, next_key())]
                        elif sampling:
                            q = _sampling_probs(lg_d[0, 0], temp, top_p, top_k)
                            draft_probs.append(q)
                            tok_d = _draw_token(q, next_key())
                        else:
                            tok_d = mx.argmax(lg_d[0, 0])
                    # The packed embeddings live on the host and need this token ID.
                    mx.eval(tok_d, h_d)
                    t_d = int(tok_d.item())
                    draft_ids.append(t_d)

            start_pos = cache.seen_tokens
            verify_ids = [next_id] + draft_ids
            v_np = np.array([verify_ids], dtype=np.int64)
            v_in = mx.array(v_np, dtype=mx.int32)
            v_logits, v_h = model(v_in, cache=cache, return_hidden=True, ids_np=v_np, record_hist=True,
                                  return_wide_hidden=wide)
            verify_calls += 1
            if use_sparse_samp:
                pi, pp = _sparse_topk_probs(v_logits[0], temp, top_p, top_k)
                accepted, n_match = _verify_sampled_sparse(
                    v_in[0, 1:], mx.stack(draft_q_idxs), mx.stack(draft_probs), pi, pp, key=next_key()
                )
            elif sampling:
                p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                accepted, n_match = _verify_sampled(v_in[0, 1:], mx.stack(draft_probs), p, key=next_key())
            else:
                v_toks = mx.argmax(v_logits[0], axis=-1)
                mx.eval(v_toks, v_h)
                v_tok_list = [int(x) for x in v_toks.tolist()]
                accepted = []
                n_match = 0
                for j in range(k_d):
                    tgt = v_tok_list[j]
                    if tgt == draft_ids[j]:
                        accepted.append(tgt)
                        n_match += 1
                    else:
                        accepted.append(tgt)
                        break
                else:
                    if generated + len(accepted) < max_tokens:
                        accepted.append(v_tok_list[k_d])

            emit = []
            hit_eos = False
            for tid in accepted:
                emit.append(tid)
                generated += 1
                decode_tokens += 1
                next_id = tid
                if tid in eos or generated >= max_tokens:
                    hit_eos = True
                    break
            n_keep = n_match + 1
            if sampling:
                # The anchor and all emitted tokens before the next anchor
                # belong in both caches, even if EOS fell inside the block.
                n_keep = min(n_keep, len(emit))
            if n_keep < len(verify_ids):
                cache.rollback_verify(n_keep, start_pos)
            else:
                cache.clear_verify_history()
            h_cur = v_h[:, n_keep - 1 : n_keep, :]

            d_kv.truncate(d_base + 1)
            if n_keep > 1:
                acc_emb = model.embed.lookup_np(np.array([verify_ids[1:n_keep]], dtype=np.int64))
                if wide:
                    drafter.step(acc_emb, v_h[:, :n_keep - 1], kv_cache=d_kv, logits=False)
                else:
                    drafter.step(acc_emb, v_h[:, :n_keep - 1], kv_cache=d_kv)
            d_kv.last_hidden = h_cur
            if wide:
                # The raw indexer history is only read on a rewind. Submit
                # accepted writes now so a long decode has bounded lazy state.
                mx.async_eval(*d_kv.pending_arrays())

            yield emit
            if hit_eos:
                break

    rounds_s = time.perf_counter() - t_dec
    if stats_out is not None:
        stats_out.update({
            "rounds_s": rounds_s,
            "decode_tokens": decode_tokens,
            "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
        })
