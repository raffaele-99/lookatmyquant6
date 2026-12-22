"""Compiled MLX elementwise, norm, rotary, and residual ops for Qwen4-35B-A3B."""
from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn

from ..common.metal_ops import (
    HIGH_RAM_BYTES,
    apple_silicon_memory_bytes,
    make_router_fp32_256_kernel,
    router_top8_256_kernel,
)
from ..common.repack import nvfp4_luts_mx as _nvfp4_luts_mx
from ..common.repack import repacked_matmul

_PAD_SHORT_T_DEFAULT = os.environ.get("LAMQ_QWEN4_FAST_T4", "1") == "0"


def _block16_rht_in_mx(x: mx.array, s_blk: mx.array) -> mx.array:
    """Apply block-16 signed Hadamard input rotation to `x[..., N]` with `s_blk[16]` or `[N_slots, 16]`."""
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
    """Qwen4 zero-centered `(1 + weight)` RMSNorm over last axis or `group_size`-wide groups."""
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
    """RMSNorm followed by `sigmoid(gate)` or `silu(gate)` modulation."""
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


def _projection_rows(memory: int) -> int:
    """Keep the original matrix tile sizes for rounding-sensitive prefill projections."""
    return 256 if 0 < memory < HIGH_RAM_BYTES else 512


def _project_blocks(x, project):
    # MLX changes accumulation order for tall inputs to the HC down and FP32 router
    # projections. Only tile these two products. The routed expert batch stays wide.
    length = x.shape[-2]
    if length <= 256:
        return project(x)
    rows = _projection_rows(apple_silicon_memory_bytes())
    if length <= rows:
        return project(x)
    return mx.concatenate([project(x[..., i : i + rows, :]) for i in range(0, length, rows)], axis=-2)


@mx.compile
def _hc_q_body_c(
    h_norm: mx.array,
    wq_d: mx.array,
    sc_d: mx.array,
    bi_d: mx.array,
    wq_u: mx.array,
    sc_u: mx.array,
    bi_u: mx.array,
    down_m: int,
    inv_hc: float,
    hc_count: int,
    hidden_size: int,
    bits: int,
    tile_rows: int = 0,
) -> tuple[mx.array, mx.array]:
    """Fused Q8/Q6 hyper-connection down+inject and up projections -> `(mixed[B,T,H], inj[B,T,HC])`."""
    # Pass tile_rows explicitly so the compiled graph key includes the reduction width.
    dn_all = repacked_matmul(h_norm, wq_d, sc_d, bi_d, bits, tile_rows)
    mix_w = nn.silu(dn_all[..., :down_m] * inv_hc)
    up_out = repacked_matmul(mix_w, wq_u, sc_u, bi_u, bits, tile_rows)
    w = mx.sigmoid(up_out).reshape(*h_norm.shape[:-1], hc_count, hidden_size)
    mixed = mx.mean(w * h_norm.reshape(*h_norm.shape[:-1], hc_count, hidden_size), axis=-2)
    inj = 2.0 * mx.sigmoid(dn_all[..., down_m:] * inv_hc)
    return mixed, inj


@mx.compile
def _hc_combine_c(hyper_in: mx.array, delta: mx.array, inj: mx.array) -> mx.array:
    """Inject `delta[B, T, H]` across `hc_count` streams via `inj[B, T, HC]` into `hyper_in[B, T, HC*H]`."""
    return hyper_in + (mx.expand_dims(delta, axis=-2) * mx.expand_dims(inj, axis=-1)).reshape(hyper_in.shape)


@mx.compile
def _pc_swiglu_c(gu: mx.array, inter: int) -> mx.array:
    """Split `[..., 2*inter]` gate+up tensor and apply `silu(gate) * up`."""
    return nn.silu(gu[..., :inter]) * gu[..., inter:]


@mx.compile
def _shared_swiglu_c(sh_g: mx.array, sh_u: mx.array) -> mx.array:
    return nn.silu(sh_g) * sh_u


@mx.compile
def _fa_gate_c(attn_out: mx.array, gate: mx.array) -> mx.array:
    return attn_out * mx.sigmoid(gate)


@mx.compile
def _ple_gate_val_c(
    k_raw: mx.array,
    hidden_states: mx.array,
    val: mx.array,
    norm_key: mx.array,
    norm_query: mx.array,
    norm_conv: mx.array,
    eps: float,
    hc_count: int,
    hidden_size: int,
    inv_sqrt_h: float,
) -> tuple[mx.array, mx.array]:
    """Compute PLE gated value residual `gv[B, T, HC*H]` and its pre-conv normalized input `gv_norm`."""
    dt = hidden_states.dtype
    B, T = hidden_states.shape[0], hidden_states.shape[1]
    kf = k_raw.astype(mx.float32).reshape(B, T, hc_count, hidden_size)
    key_n = (kf * mx.rsqrt(mx.mean(kf * kf, axis=-1, keepdims=True) + eps) * (1.0 + norm_key.astype(mx.float32).reshape(hc_count, hidden_size))).astype(dt)
    qf = hidden_states.astype(mx.float32).reshape(B, T, hc_count, hidden_size)
    q_n = (qf * mx.rsqrt(mx.mean(qf * qf, axis=-1, keepdims=True) + eps) * (1.0 + norm_query.astype(mx.float32).reshape(hc_count, hidden_size))).astype(dt)
    gate = mx.sum(key_n.astype(mx.float32) * q_n.astype(mx.float32), axis=-1, keepdims=True) * inv_sqrt_h
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gv = (mx.sigmoid(gate) * mx.expand_dims(val.astype(mx.float32), axis=-2)).astype(dt).reshape(B, T, -1)
    gvf = gv.astype(mx.float32).reshape(B, T, hc_count, hidden_size)
    gv_norm = (gvf * mx.rsqrt(mx.mean(gvf * gvf, axis=-1, keepdims=True) + eps)).reshape(B, T, -1)
    gv_norm = (gv_norm * (1.0 + norm_conv.astype(mx.float32))).astype(dt)
    return gv, gv_norm


@mx.compile
def _moe_route_c(x: mx.array, router_w: mx.array, k: int, kth: int, norm_topk: bool) -> tuple[mx.array, mx.array]:
    """Top-k softmax router returning `(expert_indices[N, k], top_weights[N, k])`."""
    rw_f32 = router_w if router_w.dtype == mx.float32 else router_w.astype(mx.float32)
    logits = _project_blocks(x, lambda block: block.astype(mx.float32) @ rw_f32.T)
    probs = mx.softmax(logits, axis=-1)
    part = mx.argpartition(-probs, kth, axis=-1)[:, :k]
    top_w = mx.take_along_axis(probs, part, axis=-1)
    if norm_topk:
        top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)
    return part, top_w


def moe_route(
    x: mx.array,
    router_w: mx.array,
    k: int,
    kth: int,
    norm_topk: bool,
    *,
    is_gpu: bool | None = None,
) -> tuple[mx.array, mx.array]:
    """Top-k softmax router with fused exact-FP32 Metal dispatch for `T=1..8`, `E=256`, `H=2048`."""
    n = x.shape[0]
    if is_gpu is None:
        is_gpu = mx.default_device() == mx.gpu
    if (
        is_gpu
        and 1 <= n <= 8
        and k == 8
        and norm_topk
        and x.shape[1] == 2048
        and router_w.shape == (256, 2048)
        and x.dtype == mx.bfloat16
        and router_w.dtype in (mx.float32, mx.bfloat16)
    ):
        sg = 8 if n == 1 else 4
        ntg = 256 // sg
        gemv_k = make_router_fp32_256_kernel(n, sg, w_bf16=(router_w.dtype == mx.bfloat16))
        logits = gemv_k(
            inputs=[mx.contiguous(x), router_w],
            grid=(ntg * sg * 32, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(n, 256)],
            output_dtypes=[mx.float32],
        )[0]
        return router_top8_256_kernel(
            inputs=[logits],
            grid=(n * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, 8), (n, 8)],
            output_dtypes=[mx.int32, mx.float32],
        )
    return _moe_route_c(x, router_w, k, kth, norm_topk)


@mx.compile
def _moe_reduce_c(dn_out: mx.array, top_w: mx.array, sh: mx.array, N: int, k: int, H: int) -> mx.array:
    """Weighted sum of `dn_out[N*k, H]` by `top_w[N, k]` plus shared expert `sh[N, H]`."""
    routed = mx.sum(dn_out.reshape(N, k, H) * mx.expand_dims(top_w, axis=-1), axis=1).astype(sh.dtype)
    return routed + sh


@mx.compile
def _moe_gather_reduce_c(
    dn_out: mx.array, order: mx.array, top_w: mx.array, sh: mx.array, N: int, k: int, H: int
) -> mx.array:
    """Fused inverse-permutation gather + router-order weighted sum + shared residual."""
    routed = mx.sum(dn_out[order].reshape(N, k, H) * mx.expand_dims(top_w, axis=-1), axis=1).astype(sh.dtype)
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
def _rope_pair_c(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, axis: int) -> tuple[mx.array, mx.array]:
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
    """Apply partial RoPE to the leading `cos.shape[-1]` dims of `q` (and optional `k`)."""
    if k is None:
        return _rope_single_c(q, cos, sin, axis)
    return _rope_pair_c(q, k, cos, sin, axis)


def _dense_linear(x: mx.array, w: mx.array) -> mx.array:
    """Dense matmul `x @ w.T` with optional short-T padding to match matrix-tile rounding."""
    rows = x.reshape(-1, x.shape[-1])
    n = rows.shape[0]
    if n < 16 and _PAD_SHORT_T_DEFAULT:
        rows = mx.pad(rows, [(0, 16 - n), (0, 0)])
    return (rows @ w.T)[:n].reshape(*x.shape[:-1], w.shape[0])


def _steering_linear(x: mx.array, weight: mx.array) -> mx.array:
    """Apply dense steering weight `weight[out, in]` preserving `x.dtype`."""
    if weight.dtype == x.dtype:
        return x @ weight.T
    return (x.astype(weight.dtype) @ weight.T).astype(x.dtype)


__all__ = [
    "_apply_partial_rope_mx",
    "_block16_rht_in_mx",
    "_dense_linear",
    "_fa_gate_c",
    "_hc_combine_c",
    "_hc_inj_c",
    "_hc_mix_c",
    "_hc_q_body_c",
    "_hc_silu_div_c",
    "_moe_gather_reduce_c",
    "_moe_reduce_c",
    "_moe_route_c",
    "moe_route",
    "_pc_swiglu_c",
    "_ple_gate_val_c",
    "_shared_swiglu_c",
    "_steering_linear",
    "qwen4_rms_norm_gated_mx",
    "qwen4_rms_norm_mx",
]
