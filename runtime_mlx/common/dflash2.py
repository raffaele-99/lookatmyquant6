"""Parameterized DFlash-2 parallel block-diffusion speculative drafter for Apple Silicon MLX.

Model-agnostic primitives supporting arbitrary draft architectures (including Qwen4-35B-A3B
and Muse Glimmer 1.5), Q4/Q8/BF16/mmap bilinear Markov path selectors, 65K frequency-bucketed
shortlists, adaptive verification length selection, and a native Metal 4 acceleration hook.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import inspect
import itertools
import json
import math
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .metal_ops import apple_silicon_memory_bytes
from .native_metal import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    compile_objc_dylib,
    get_common_metal_ctx,
    mx_ptr_view,
    native_metal_enabled,
)
from .native_metal.loader import map_readonly_weights
from .safetensors_stream import ST_STR_TO_MX
from .speculative import DinkelbachStoppingPolicy, SpecTree, VerifyCostProfile, build_dfs_tree
from .topk import block_topk_indices
from .weight_codecs import ZP16Scales, q4_zp16_matmul

_DF2_CACHE_UID_GEN = itertools.count(1)
_DEFAULT_ROLLBACK_SLACK = 32

# Default M6 cycle cost curves (draft + target verify) for verify lengths k=1..7.
_DEFAULT_CYCLE_COST_MS = np.array([33.0, 35.5, 38.5, 42.0, 46.0, 49.5, 50.5], dtype=np.float64)
_DEFAULT_SPLIT_CYCLE_COST_MS = np.array([72.0, 92.0, 112.0, 134.0, 158.0, 182.0, 206.0], dtype=np.float64)


# Resident dense 30B target prior, indexed by target width T=1..16 (anchor included).
# Price the single parallel draft pass once. Live target and draft timings replace this prior.
_GLIMMER_VERIFY_MS = (72.0, 75.0, 76.5, 77.5, 78.0, 78.5, 79.0, 79.5,
                       80.0, 80.5, 81.0, 81.5, 82.0, 82.5, 83.0, 83.5)
GLIMMER_VERIFY_COST_PROFILE = VerifyCostProfile(
    draft_ms=12.5, marginal_ms=0.5, increments_ms=tuple(np.diff(_GLIMMER_VERIFY_MS)),
)
GLIMMER_CYCLE_COST_MS = np.asarray(_GLIMMER_VERIFY_MS) + GLIMMER_VERIFY_COST_PROFILE.draft_ms


def glimmer_context_marginal_ms(
    ctx_len: int, kv_mode: str = "q4_0", *, global_sparse_k: int = 0,
) -> float:
    """Prior for one additional target row. Only global attention scales with context."""
    eff_ctx = max(0, int(ctx_len))
    if global_sparse_k > 0 and eff_ctx > 16384:
        eff_ctx = min(eff_ctx, int(global_sparse_k) + 2176)
    # Q4 adds about 5 ms per row at 256K. Wider caches stream more bytes.
    scale = {"q8_0": 1.5, "bf16": 2.5}.get(kv_mode, 1.0)
    return min(25.0, 0.5 + 5.0 * scale * eff_ctx / 262144)


def _glimmer_slope(
    policy: DinkelbachStoppingPolicy, kv_mode: str = "q4_0", *, global_sparse_k: int = 0,
) -> float:
    """Regress the bucket EMAs against width with one row of prior information."""
    prior = glimmer_context_marginal_ms(policy.ctx_len, kv_mode, global_sparse_k=global_sparse_k)
    ms = policy._verify_ms_by_t
    if len(ms) < 2:
        return prior
    weights = {t: min(4, policy._verify_n_by_t.get(t, 1)) for t in ms}
    centre = sum(w * t for t, w in weights.items()) / sum(weights.values())
    variance, covariance = 1.0, prior
    for t, w in weights.items():
        dx = t - centre
        variance += w * dx * dx
        covariance += w * dx * ms[t]
    return min(25.0, max(0.25, covariance / variance))


class GlimmerDFlash2Policy(DinkelbachStoppingPolicy):
    """Price a parallel proposal once, independently of its verification width."""

    def __init__(
        self,
        *,
        kv_mode: str = "q4_0",
        global_sparse_k: int = 0,
        cost_profile: VerifyCostProfile = GLIMMER_VERIFY_COST_PROFILE,
        **kwargs: Any,
    ) -> None:
        super().__init__(cost_profile=cost_profile, **kwargs)
        self.kv_mode = kv_mode
        self.global_sparse_k = max(0, int(global_sparse_k or 0))
        self._ema_parallel_draft_ms = self._ema_draft_ms
        self._fit_verify_cost()

    @property
    def parallel_draft_ms(self) -> float:
        return self._ema_parallel_draft_ms

    def record_cycle(self, verify_t: int, emitted: int, cycle_ms: float, verify_ms: float,
                     draft_steps: int, draft_ms: float, *, ctx_len: int | None = None, **kwargs) -> None:
        self.ctx_len = self.ctx_len + emitted if ctx_len is None else ctx_len
        # Preserve the number of trials for acceptance statistics. Disable the serial draft EMA.
        super().record_cycle(verify_t, emitted, cycle_ms, verify_ms, draft_steps, 0.0, **kwargs)
        if draft_steps and draft_ms > 0:
            old = self._ema_parallel_draft_ms
            self._ema_parallel_draft_ms = 0.8 * old + 0.2 * min(draft_ms, 3 * old)
            self._ema_draft_ms = self._ema_parallel_draft_ms
        if self._samples == 1 or not kwargs.get("update_verify_bucket", True) or not verify_ms:
            self._fit_verify_cost()

    def _fit_verify_cost(self) -> None:
        self._verify_slope = _glimmer_slope(self, self.kv_mode, global_sparse_k=self.global_sparse_k)

    def marginal_verify_ms(self, next_t: int) -> float:
        # Preserve narrow-batch launch increments without multiplying them by the KV cost.
        slope = self._verify_slope
        if self.cost_profile is not None and len(self._verify_ms_by_t) < 2:
            slope += self.cost_profile.row_cost(next_t) - self.cost_profile.marginal_ms
        return min(25.0, max(0.25, slope))


def _grown_capacity(current: int, needed: int, *, step: int = 256) -> int:
    if needed <= current:
        return current
    cap = max(step, current)
    while cap < needed:
        cap = cap * 2 if cap < 4096 else cap + 2048
    return cap


def _pad_capacity(buf: mx.array, axis: int, new_cap: int) -> mx.array:
    cur = int(buf.shape[axis])
    if new_cap <= cur:
        return buf
    pad_shape = list(buf.shape)
    pad_shape[axis] = new_cap - cur
    return mx.concatenate([buf, mx.zeros(tuple(pad_shape), dtype=buf.dtype)], axis=axis)


def _serial_policy_block_ms(policy: DinkelbachStoppingPolicy) -> float:
    """Undo the serial EMA's mixing of a block prior and per-step observations."""
    counts = policy._verify_n_by_t
    steps = (sum((t - 1) * n for t, n in counts.items()) / sum(counts.values())
             if counts else policy.max_steps)
    steps = max(1.0, steps)
    prior = policy.cost_profile.draft_ms if policy.cost_profile else 2.5
    w0 = 0.8 ** policy._samples
    return max(0.0, prior * w0 * (1.0 - steps) + policy._ema_draft_ms * steps)


def _verify_cost_profile(
    gamma: int,
    *,
    is_split: bool = False,
    cost_profile_ms: np.ndarray | Sequence[float] | None = None,
    policy: DinkelbachStoppingPolicy | None = None,
) -> np.ndarray:
    """Return a length-`gamma` array of estimated cycle latencies (ms) for verify lengths `k=1..gamma`."""
    if cost_profile_ms is None and policy is not None and policy.cost_profile == GLIMMER_VERIFY_COST_PROFILE:
        cost_profile_ms = GLIMMER_CYCLE_COST_MS[1:]
    if cost_profile_ms is not None:
        base = np.asarray(cost_profile_ms, dtype=np.float64).reshape(-1)
        if base.size == 0:
            raise ValueError("cost_profile_ms must be non-empty")
    else:
        base = _DEFAULT_SPLIT_CYCLE_COST_MS if is_split else _DEFAULT_CYCLE_COST_MS
    if gamma > base.size:
        step = float(base[-1] - base[-2]) if base.size >= 2 else (24.0 if is_split else 3.5)
        extra = np.arange(1, gamma - base.size + 1, dtype=np.float64) * max(step, 0.5)
        base = np.concatenate([base, base[-1] + extra])
    if policy is None:
        return base[:gamma]

    # T includes the anchor. Use live prices at measured widths and integrate the
    # marginal cost from the nearest measured width for each unobserved width.
    measured = policy._verify_ms_by_t
    contextual = False
    if isinstance(policy, GlimmerDFlash2Policy):
        draft = policy.parallel_draft_ms
        slope = policy._verify_slope
    else:
        draft = _serial_policy_block_ms(policy)
        slope = _glimmer_slope(policy)
        contextual = (policy.cost_profile == GLIMMER_VERIFY_COST_PROFILE
                      or policy.ctx_len > 8192 or slope > 0.9)

    if not measured:
        if policy.cost_profile is None:
            return base[:gamma]
        cost = base[:gamma] + draft - policy.cost_profile.draft_ms
        if policy.cost_profile == GLIMMER_VERIFY_COST_PROFILE:
            premium = slope - policy.cost_profile.marginal_ms
            cost = cost + premium * np.arange(1, gamma + 1)
        return cost

    def marginal(t: int) -> float:
        if t in measured and t - 1 in measured:
            return measured[t] - measured[t - 1]
        if contextual:
            return slope
        return policy.marginal_verify_ms(t) or 0.0

    widths = np.arange(2, gamma + 2)
    delta = [marginal(t) for t in range(2, max(gamma + 1, max(measured)) + 1)]
    curve = np.cumsum([0.0, 0.0, *delta])
    nearest = np.array([min(measured, key=lambda w: abs(t - w)) for t in widths])
    verify = np.array([measured[w] for w in nearest]) + curve[widths] - curve[nearest]
    return np.maximum(verify, 0.5) + draft


def _select_optimal_verify_len(
    step_probs: np.ndarray,
    *,
    min_k: int = 2,
    alpha: float = 1.4,
    is_split: bool = False,
    cost_profile_ms: np.ndarray | Sequence[float] | None = None,
    policy: DinkelbachStoppingPolicy | None = None,
) -> int:
    """Pick verify length `k* in [min_k..gamma]` maximising expected tokens/ms under verify costs."""
    probs = np.asarray(step_probs, dtype=np.float64).reshape(-1)
    gamma = int(probs.shape[0])
    min_k = max(1, int(min_k))
    if gamma <= min_k:
        return gamma
    surv = np.cumprod(np.power(np.clip(probs, 1e-6, 1.0), float(alpha)))
    costs = _verify_cost_profile(gamma, is_split=is_split, cost_profile_ms=cost_profile_ms, policy=policy)
    return _optimal_width(surv, costs, min_k)


def _optimal_width(gains: np.ndarray, costs: np.ndarray, min_k: int) -> int:
    """Maximise renewal reward. Each accepted row adds one token to the guaranteed bonus."""
    rates = (1.0 + np.cumsum(gains)) / costs
    return int(np.argmax(rates[min_k - 1:])) + min_k


def _apply_nucleus_topk_np(probs: np.ndarray, *, top_p: float = 1.0, top_k: int = 0) -> np.ndarray:
    """Apply lossless top-k and nucleus (top-p) truncation to a 1D proposal distribution."""
    k_len = int(probs.shape[0])
    need_k = 0 < top_k < k_len
    need_p = 0.0 < top_p < 1.0
    if not need_k and not need_p:
        return probs
    order = np.argsort(-probs, kind="stable")
    sp = probs[order]
    if need_k:
        sp = np.where(np.arange(k_len) < top_k, sp, 0.0)
        s = float(sp.sum())
        if s > 0.0:
            sp = sp / s
    if need_p:
        cs = np.cumsum(sp) - sp
        sp = np.where(cs <= top_p, sp, 0.0)
        s = float(sp.sum())
        if s > 0.0:
            sp = sp / s
    out = np.zeros_like(probs)
    out[order] = sp
    return out


def apply_logit_postprocess(
    logits: mx.array,
    *,
    output_multiplier: float = 1.0,
    softcap: float | None = None,
) -> mx.array:
    """Apply optional scalar logit multiplier and tanh softcap in FP32."""
    out = logits.astype(mx.float32)
    if output_multiplier != 1.0:
        out = out * float(output_multiplier)
    if softcap is not None and float(softcap) > 0.0:
        sc = float(softcap)
        out = mx.tanh(out / sc) * sc
    return out


def _quantize_linear(weight_bf16: mx.array, bits: int) -> tuple[Any, ...]:
    """Return `(wq, sc, bi, bits)` when MLX quantized matmul applies, else `(weight_bf16,)`."""
    if bits in (4, 6, 8) and mx.default_device() == mx.gpu and int(weight_bf16.shape[-1]) % 64 == 0:
        wq, sc, bi = mx.quantize(weight_bf16, group_size=64, bits=bits)
        return (wq, sc, bi, bits)
    return (weight_bf16,)


# Sushi STQ PAIR1, (c) 2026 Theinruj Toranavikrai (MIT).
# N is the number of words per 16 x 32 tile. Never round a fractional rate.
_STQ_ROWS = {
    32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
}


def _fwht128(x: mx.array) -> mx.array:
    return mx.hadamard_transform(x.reshape(-1, 128), scale=128 ** -0.5).reshape(x.shape)


def _stq_decode_pair1(trellis: mx.array) -> mx.array:
    """Decode a bounded slab into the Sushi rotated matrix [K_pad, M_pad]."""
    op, it, _, nw = trellis.shape
    n = nw * 2
    mult, rot, m0, m1 = _STQ_ROWS[n]
    end = mx.arange(1, 129, dtype=mx.uint32) * (n // 8)
    last = (end - 1) >> 5
    shift = ((last + 1) << 5) - end
    low = mx.take(trellis, last, axis=-1) >> shift
    prev = mx.take(trellis, (last + nw - 1) % nw, axis=-1)
    high = mx.where(shift == 0, 0, prev << ((32 - shift) & 31))
    prod = ((low | high) & 0xFFFF) * mx.array(mult, dtype=mx.uint32)
    rotated = (prod << rot) | (prod >> (32 - rot))

    def pair_sum(word: mx.array, mask: int) -> mx.array:
        parts = (word & mx.array(mask, dtype=mx.uint32)).view(mx.float16)
        return (parts[..., ::2] + parts[..., 1::2]) * 4096.0

    pairs = mx.stack([pair_sum(prod, m0), pair_sum(rotated, m1)], axis=-1)
    # [op,it,plane,lane//4,lane%4,j//2,j%2,pair] -> input rows, output columns.
    tiles = pairs.reshape(op, it, 2, 8, 4, 2, 2, 2)
    return tiles.transpose(1, 6, 4, 7, 0, 2, 5, 3).reshape(it * 16, op * 32)


@dataclass(frozen=True)
class _STQLinear:
    trellis: mx.array
    suh: mx.array
    svh: mx.array
    din: int
    dout: int

    @property
    def n(self) -> int:
        return int(self.trellis.shape[-1]) * 2

    def __post_init__(self) -> None:
        w = self.trellis
        if (w.dtype != mx.uint32 or w.ndim != 4 or w.shape[2] != 2 or self.n not in _STQ_ROWS
                or w.shape[0] % 4 or w.shape[1] % 8
                or self.suh.size != w.shape[1] * 16 or self.svh.size != w.shape[0] * 32
                or not 0 < self.din <= self.suh.size or not 0 < self.dout <= self.svh.size
                or any(v.dtype not in (mx.float16, mx.float32) for v in (self.suh, self.svh))):
            raise ValueError(f"Invalid STQ PAIR1 layout {w.shape} for {self.din} -> {self.dout}")

    def __call__(self, x: mx.array) -> mx.array:
        x2 = x.reshape(-1, self.din).astype(mx.float32)
        if self.din != self.suh.size:
            x2 = mx.pad(x2, [(0, 0), (0, self.suh.size - self.din)])
        rot = _fwht128(x2 * self.suh)
        if x2.shape[0] > 1:
            # NAX packs the left operand as half. GEMV uses float.
            rot = rot.astype(mx.float16).astype(mx.float32)
        chunks = []
        # Bound decode intermediates even for the 33,280-column input projection.
        step = max(4, 2**20 // (128 * self.suh.size) * 4)
        for off in range(0, self.trellis.shape[0], step):
            dense = _stq_decode_pair1(self.trellis[off:off + step])
            chunk = rot @ dense.astype(mx.float32)
            chunks.append(chunk)
            if step < self.trellis.shape[0]:
                mx.eval(chunk)
        out = _fwht128(mx.concatenate(chunks, axis=-1)) * self.svh
        return out[..., :self.dout].reshape(*x.shape[:-1], self.dout).astype(mx.bfloat16)


@dataclass(frozen=True)
class _NaxQ4:
    """Store resident Q4 blocks in NAX order. Keep all packed codes and metadata lossless."""

    codes: mx.array
    scales: mx.array
    biases_or_lut: mx.array

    @staticmethod
    def pack(desc: _Linear) -> _Linear:
        if not isinstance(desc, tuple) or not (len(desc) == 2 or len(desc) == 4 and desc[3] == 4):
            return desc
        w, sc, bi = _linear_arrays(desc)
        m, groups = sc.shape
        if m < 1024 or m % 32 or groups < 8 or groups % 4:
            return desc

        def metadata(a: mx.array) -> mx.array:
            return mx.contiguous(a.reshape(m // 32, 32, groups).transpose(0, 2, 1))

        # Each SIMD lane streams two uint4 loads per 32x64 weight tile.
        w = w.reshape(m // 32, 2, 2, 8, groups, 4, 2).transpose(0, 4, 1, 3, 5, 2, 6)
        return _NaxQ4(mx.contiguous(w), metadata(sc), bi if len(desc) == 2 else metadata(bi))

    def __call__(self, x: mx.array) -> mx.array:
        # Restore row order on demand if the caller detaches the native engine.
        tiles, groups, _ = self.scales.shape
        w = self.codes.transpose(0, 2, 5, 3, 1, 4, 6).reshape(tiles * 32, groups * 8)
        sc = self.scales.transpose(0, 2, 1).reshape(tiles * 32, groups)
        if sc.dtype == mx.uint16:
            return q4_zp16_matmul(x.astype(mx.bfloat16), w, ZP16Scales(sc, self.biases_or_lut))
        bi = self.biases_or_lut.transpose(0, 2, 1).reshape(tiles * 32, groups)
        return _apply_linear(x, (w, sc, bi, 4))


_Linear = tuple[Any, ...] | _STQLinear | _NaxQ4


def _linear_arrays(desc: _Linear) -> tuple[mx.array, ...]:
    if isinstance(desc, _NaxQ4):
        return desc.codes, desc.scales, desc.biases_or_lut
    if isinstance(desc, _STQLinear):
        return desc.trellis, desc.suh, desc.svh
    if len(desc) == 2:
        w, zp = desc
        return w, zp.packed_sb, zp.zp_lut
    return desc[:3]


def _slice_linear_rows(desc: _Linear, start: int, end: int) -> _Linear:
    """Slice output rows without expanding the weights."""
    if isinstance(desc, _STQLinear):
        if start % 128 or end % 128:
            raise ValueError("STQ slices must preserve whole FWHT blocks")
        return _STQLinear(desc.trellis[start // 32:end // 32], desc.suh, desc.svh[start:end],
                          desc.din, end - start)
    if len(desc) == 4:
        wq, sc, bi, bits = desc
        return (wq[start:end], sc[start:end], bi[start:end], bits)
    if len(desc) == 2:
        w, zp = desc
        return w[start:end], ZP16Scales(zp.packed_sb[start:end], zp.zp_lut)
    return (desc[0][start:end],)


def _fuse_rows(parts: list[_Linear]) -> _Linear | None:
    """Fuse only compatible formats. Do not change signs, group boundaries or ZP16 tables."""
    first = parts[0]
    if isinstance(first, _STQLinear):
        if not all(isinstance(p, _STQLinear) and p.n == first.n and p.svh.size == p.dout
                   and p.suh.shape == first.suh.shape and mx.array_equal(first.suh, p.suh).item()
                   for p in parts):
            return None
        return _STQLinear(mx.concatenate([p.trellis for p in parts]), first.suh,
                          mx.concatenate([p.svh for p in parts]), first.din, sum(p.dout for p in parts))
    if any(isinstance(p, _STQLinear) or len(p) != len(first) for p in parts):
        return None
    if len(first) == 2:
        if not all(mx.array_equal(p[1].zp_lut, first[1].zp_lut).item() for p in parts[1:]):
            return None
        return (mx.concatenate([p[0] for p in parts]),
                ZP16Scales(mx.concatenate([p[1].packed_sb for p in parts]), first[1].zp_lut))
    if len(first) == 4:
        if any(p[3] != first[3] or p[1].dtype != first[1].dtype for p in parts):
            return None
        return (*(mx.concatenate([p[i] for p in parts]) for i in range(3)), first[3])
    return (mx.concatenate([p[0] for p in parts]),)


def _apply_linear(x: mx.array, desc: _Linear) -> mx.array:
    if isinstance(desc, (_STQLinear, _NaxQ4)):
        return desc(x)
    if len(desc) == 2:
        return q4_zp16_matmul(x.astype(mx.bfloat16), *desc)
    if len(desc) == 4:
        wq, sc, bi, bits = desc
        out = mx.quantized_matmul(x.astype(sc.dtype), wq, sc, bi, transpose=True, group_size=64, bits=bits)
        return out.astype(mx.bfloat16)
    return x.astype(desc[0].dtype) @ desc[0].T


def _project_parts(x: mx.array, layer: dict[str, Any], fused: str, parts: tuple[str, ...]) -> mx.array:
    if fused in layer:
        return _apply_linear(x, layer[fused])
    return mx.concatenate([_apply_linear(x, layer[p]) for p in parts], axis=-1)


@mx.compile
def _grouped_conv_2tap(
    x: mx.array,
    delta: mx.array,
    base_kernel: mx.array,
    num_groups: int,
    group_size: int,
    residual: mx.array | None = None,
) -> mx.array:
    """2-tap token-conditioned grouped causal convolution within one draft block."""
    b, t, h = x.shape
    blocks = x.astype(mx.float32).reshape(b, t, num_groups, group_size)
    base = base_kernel.astype(mx.float32).reshape(1, 1, 2, num_groups, group_size)
    coeff = base + delta[..., None]
    out = coeff[:, :, 0] * blocks
    if t > 1:
        shifted = mx.concatenate(
            [mx.zeros_like(blocks[:, :1]), blocks[:, :-1]],
            axis=1,
        )
        out = out + coeff[:, :, 1] * shifted
    out = out.reshape(b, t, h)
    return (out if residual is None else out + residual).astype(x.dtype)


def _grouped_conv(
    x: mx.array,
    delta: mx.array,
    base_kernel: mx.array,
    taps: int,
    num_groups: int,
    group_size: int,
    residual: mx.array | None = None,
) -> mx.array:
    if taps == 2:
        return _grouped_conv_2tap(x, delta, base_kernel, num_groups, group_size, residual)
    b, t, h = x.shape
    blocks = x.astype(mx.float32).reshape(b, t, num_groups, group_size)
    base = base_kernel.astype(mx.float32).reshape(1, 1, taps, num_groups, group_size)
    coeff = base + delta[..., None]
    out = coeff[:, :, 0] * blocks
    for tap in range(1, min(taps, t)):
        shifted = mx.concatenate(
            [mx.zeros_like(blocks[:, :tap]), blocks[:, :-tap]],
            axis=1,
        )
        out = out + coeff[:, :, tap] * shifted
    out = out.reshape(b, t, h)
    return (out if residual is None else out + residual).astype(x.dtype)


@mx.compile
def _swiglu_split(gate_up: mx.array, inter: int) -> mx.array:
    return nn.silu(gate_up[..., :inter]) * gate_up[..., inter:]


def _resolve_codebook_bits(selector_rank: int, codebook_bits: int | None = None) -> int:
    """Resolve Markov codebook precision: `0` (mmap), `4` (Q4 GPU), `8` (Q8 GPU), or `16` (BF16 GPU)."""
    if codebook_bits is None:
        bits = 16 if apple_silicon_memory_bytes() >= (20 << 30) else 4
    else:
        bits = int(codebook_bits)
        if bits not in (0, 4, 8, 16):
            raise ValueError(f"codebook_bits must be 0, 4, 8, or 16, got {codebook_bits!r}")
    if bits in (4, 8) and (mx.default_device() != mx.gpu or int(selector_rank) % 64 != 0):
        return 16
    return bits


class _MmapBF16Table:
    """Zero-Metal-RAM `mmap` row lookup directly into a BF16 safetensors tensor."""

    def __init__(self, data: np.ndarray, base: int, spec: dict[str, Any]) -> None:
        self.rows, self.cols = spec["shape"]
        start, end = spec["data_offsets"]
        if (spec["dtype"] != "BF16" or min(self.rows, self.cols) <= 0 or start < 0
                or end - start != 2 * self.rows * self.cols or base + end > data.nbytes):
            raise ValueError("Invalid BF16 Markov codebook")
        self._arr: np.ndarray | None = np.frombuffer(
            data, dtype="<u2", offset=base + start, count=self.rows * self.cols,
        ).reshape(self.rows, self.cols)

    def gather_mx(self, ids_np: np.ndarray) -> mx.array:
        assert self._arr is not None
        rows_u16 = np.ascontiguousarray(self._arr[ids_np])
        return mx.array(rows_u16).view(mx.bfloat16)

    def close(self) -> None:
        self._arr = None


@dataclass(frozen=True)
class DFlash2Config:
    """Parameterized architecture and decoding configuration for any DFlash-2 drafter."""

    hidden_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    head_dim: int
    num_layers: int
    vocab_size: int
    sliding_window: int = 2048
    block_size: int = 16
    mask_token_id: int = 0
    target_layer_ids: tuple[int, ...] = ()
    is_causal: bool = False
    draft_softcap: bool = False
    output_multiplier: float = 1.0
    final_logit_softcapping: float | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 500_000.0
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    draft_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("hidden_size, num_heads, and num_kv_heads must be positive")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})")
        if self.block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {self.block_size}")
        if self.conv_kernel_size > 0 and self.hidden_size % self.conv_group_size != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by conv_group_size ({self.conv_group_size})"
            )

    @property
    def q_size(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def gqa_ratio(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def conv_num_groups(self) -> int:
        return (self.hidden_size // self.conv_group_size) if self.conv_kernel_size > 0 else 0

    @property
    def default_draft_steps(self) -> int:
        return self.block_size - 1

    @property
    def effective_softcap(self) -> float | None:
        if self.draft_softcap and self.final_logit_softcapping is not None and self.final_logit_softcapping > 0.0:
            return float(self.final_logit_softcapping)
        return None

    @property
    def effective_output_multiplier(self) -> float:
        return float(self.output_multiplier)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "intermediate_size": self.intermediate_size,
            "head_dim": self.head_dim,
            "num_hidden_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "sliding_window": self.sliding_window,
            "block_size": self.block_size,
            "is_causal": self.is_causal,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "draft_vocab_size": self.draft_vocab_size,
            "dflash_config": {
                "block_size": self.block_size,
                "mask_token_id": self.mask_token_id,
                "target_layer_ids": list(self.target_layer_ids),
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
                "draft_softcap": self.draft_softcap,
                "output_multiplier": self.output_multiplier,
                "final_logit_softcapping": self.final_logit_softcapping,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DFlash2Config:
        """Parse Hugging Face or `lamq6` DFlash-2 JSON config into a `DFlash2Config`."""
        dc = raw.get("dflash_config") or {}
        hidden_size = int(raw["hidden_size"])
        num_heads = int(raw.get("num_attention_heads", raw.get("num_heads")))
        num_kv_heads = int(raw.get("num_key_value_heads", raw.get("num_kv_heads", num_heads)))
        head_dim = int(raw.get("head_dim", hidden_size // num_heads))
        intermediate_size = int(raw["intermediate_size"])
        num_layers = int(raw.get("num_hidden_layers", raw.get("num_layers")))
        vocab_size = int(raw["vocab_size"])

        rope_params = raw.get("rope_parameters") or {}
        rope_theta = float(
            raw.get("rope_theta")
            if raw.get("rope_theta") is not None
            else rope_params.get("rope_theta", 10_000_000.0)
        )

        block_size = int(dc.get("block_size") or raw.get("block_size") or 8)
        target_ids_raw = dc.get("target_layer_ids", raw.get("target_layer_ids", ()))
        target_layer_ids = tuple(int(i) for i in target_ids_raw)
        mask_token_id = int(dc.get("mask_token_id", raw.get("mask_token_id", 0)))

        raw_softcap = dc.get("final_logit_softcapping", raw.get("final_logit_softcapping"))
        softcap = None if raw_softcap is None else float(raw_softcap)
        if "draft_softcap" in dc:
            draft_softcap = bool(dc["draft_softcap"])
        elif "draftSoftcap" in dc:
            draft_softcap = bool(dc["draftSoftcap"])
        elif "draft_softcap" in raw:
            draft_softcap = bool(raw["draft_softcap"])
        elif "draftSoftcap" in raw:
            draft_softcap = bool(raw["draftSoftcap"])
        else:
            draft_softcap = softcap is not None

        out_mult_raw = dc.get("output_multiplier", raw.get("output_multiplier", 1.0))
        output_multiplier = 1.0 if out_mult_raw is None else float(out_mult_raw)

        conv_ks = dc.get("conv_kernel_size", raw.get("conv_kernel_size", 0))
        conv_gs = dc.get("conv_group_size", raw.get("conv_group_size", 16))
        draft_vs = raw.get("draft_vocab_size", dc.get("draft_vocab_size"))

        return cls(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            intermediate_size=intermediate_size,
            head_dim=head_dim,
            num_layers=num_layers,
            vocab_size=vocab_size,
            sliding_window=int(raw.get("sliding_window") or 2048),
            block_size=block_size,
            mask_token_id=mask_token_id,
            target_layer_ids=target_layer_ids,
            is_causal=bool(raw.get("is_causal", True)),
            draft_softcap=draft_softcap,
            output_multiplier=output_multiplier,
            final_logit_softcapping=softcap,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            conv_kernel_size=int(conv_ks or 0),
            conv_group_size=int(conv_gs or 16),
            selector_rank=int(dc.get("selector_rank", raw.get("selector_rank", 256)) or 256),
            selector_top_k=int(dc.get("selector_top_k", raw.get("selector_top_k", 16)) or 16),
            draft_vocab_size=None if draft_vs is None else int(draft_vs),
        )

    @classmethod
    def from_dir(cls, drafter_dir: str | Path) -> DFlash2Config:
        p = Path(drafter_dir) / "config.json"
        return cls.from_dict(json.loads(p.read_text()))

    @classmethod
    def muse_glimmer_1_5(cls, **overrides: Any) -> DFlash2Config:
        """Canonical config for `meta-models/Muse-Glimmer-1.5-30B-assistant`."""
        base: dict[str, Any] = {
            "hidden_size": 6656,
            "num_heads": 32,
            "num_kv_heads": 8,
            "intermediate_size": 19968,
            "head_dim": 128,
            "num_layers": 5,
            "vocab_size": 202048,
            "sliding_window": 2048,
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": (1, 13, 25, 37, 49),
            "is_causal": False,
            "draft_softcap": False,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 20.0,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500_000.0,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        }
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class DraftShortlist:
    """Frequency-bucketed vocabulary shortlist for fast draft `lm_head` scoring."""

    token_ids: mx.array
    bucket_offsets: tuple[int, ...]
    bucket_counts: tuple[int, ...]
    vocab_size: int
    shortlist_size: int
    is_contiguous_prefix: bool

    def bucket_slice(self, bucket_idx: int) -> mx.array:
        """Return token IDs belonging to frequency bucket `bucket_idx`."""
        if not 0 <= bucket_idx < len(self.bucket_counts):
            raise IndexError(f"bucket_idx {bucket_idx} out of range [0, {len(self.bucket_counts)})")
        lo = self.bucket_offsets[bucket_idx]
        hi = self.bucket_offsets[bucket_idx + 1]
        return self.token_ids[lo:hi]

    def slice_head_weights(self, weight: mx.array) -> mx.array:
        """Return `[shortlist_size, H]` rows (zero-copy when contiguous prefix)."""
        if self.is_contiguous_prefix:
            return weight[: self.shortlist_size]
        return weight[self.token_ids]

    def slice_quantized_head(
        self,
        wq: mx.array,
        scales: mx.array,
        biases: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return quantized head rows for the shortlist (zero-copy when contiguous prefix)."""
        if self.is_contiguous_prefix:
            s = self.shortlist_size
            return wq[:s], scales[:s], biases[:s]
        ids = self.token_ids
        return wq[ids], scales[ids], biases[ids]

    def map_local_to_vocab(self, local_ids: mx.array) -> mx.array:
        """Map local shortlist indices `[0..shortlist_size)` back to global vocabulary IDs."""
        if self.is_contiguous_prefix:
            return local_ids.astype(mx.int32)
        return self.token_ids[local_ids]

    def ids_ptr_view(self) -> LamqPtrView:
        """Return a zero-copy `LamqPtrView` of `token_ids` (int32) for native Metal kernels."""
        mx.eval(self.token_ids)
        return mx_ptr_view(self.token_ids)


class TieredVocabTracker:
    """Keep a session-local shortlist supplement and count down bursts in tokens, not cycles."""

    def __init__(self, shortlist: DraftShortlist, *, max_oov: int = 512, window: int = 6) -> None:
        if not 0 <= max_oov <= 512 or window < 0:
            raise ValueError("Expected 0..512 extra rows and a non-negative vocabulary window")
        self.window = window
        self._remaining = 0
        self._present = np.zeros(shortlist.vocab_size, dtype=np.bool_)
        self._present[np.asarray(shortlist.token_ids, dtype=np.int32)] = True
        self._extra = np.empty(max_oov, dtype=np.int32)
        self._count = self._next = 0

    @property
    def extra_oov_ids(self) -> np.ndarray:
        return self._extra[:self._count]

    def observe_prompt(self, prompt_ids: Sequence[int]) -> None:
        ids = np.asarray(prompt_ids, dtype=np.int32)
        # Bulk-promote the most recent distinct prompt identifiers outside the rolling window.
        split = max(0, len(ids) - self.window)
        prefix = ids[:split]
        missing = prefix[~self._present[prefix]]
        if missing.size and self._extra.size:
            _, recent = np.unique(missing[::-1], return_index=True)
            for token in missing[::-1][np.sort(recent)[:self._extra.size][::-1]]:
                self._promote(token)
        self.observe_tokens(ids[split:])

    def _promote(self, token: int) -> None:
        if not self._extra.size:
            return
        if self._count == self._extra.size:
            self._present[self._extra[self._next]] = False
        else:
            self._count += 1
        self._extra[self._next] = token
        self._present[token] = True
        self._next = (self._next + 1) % self._extra.size

    def observe_tokens(self, tokens: Sequence[int]) -> None:
        for token in tokens:
            if not self._present[token]:
                self._remaining = self.window
                self._promote(token)
            elif self._remaining:
                self._remaining -= 1

    def select_tier(self, anchor_id: int) -> int:
        return int(self._remaining > 0 or not self._present[anchor_id])


def _partition_bucket_counts(total: int, num_buckets: int) -> tuple[int, ...]:
    """Split `total` tokens into `num_buckets` geometric frequency bands summing exactly to `total`."""
    n = max(1, min(int(num_buckets), int(total)))
    if n == 1:
        return (int(total),)
    # Geometric doubling tiers (1, 2, 4, ...) normalised to sum to `total`.
    raw = np.power(2.0, np.arange(n, dtype=np.float64))
    raw = raw / raw.sum() * float(total)
    counts = np.maximum(1, np.floor(raw).astype(np.int64))
    rem = int(total) - int(counts.sum())
    if rem > 0:
        counts[-1] += rem
    elif rem < 0:
        idx = n - 1
        while rem < 0 and idx >= 0:
            take = min(-rem, int(counts[idx]) - 1)
            counts[idx] -= take
            rem += take
            idx -= 1
    return tuple(int(c) for c in counts)


def build_shortlist(
    vocab_size: int,
    *,
    shortlist_size: int = 65536,
    token_frequencies: np.ndarray | mx.array | None = None,
    special_token_ids: Sequence[int] = (),
    num_buckets: int = 8,
) -> DraftShortlist:
    """Build a frequency-bucketed vocabulary shortlist (default 65,536 tokens).

    When `token_frequencies` is provided (`[vocab_size]`), ranks tokens by descending frequency
    (preserving `special_token_ids` first) and groups them into `num_buckets` geometric tiers.
    When `token_frequencies` is omitted, uses BPE merge-rank order `[0, 1, ...]` with optional
    `special_token_ids` pinned in tier 0.
    """
    v = int(vocab_size)
    if v <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    s = v if shortlist_size <= 0 else min(int(shortlist_size), v)

    # Deduplicate valid special tokens while preserving caller order.
    specials: list[int] = []
    seen_sp: set[int] = set()
    for tid in special_token_ids:
        t = int(tid)
        if 0 <= t < v and t not in seen_sp:
            seen_sp.add(t)
            specials.append(t)
    if len(specials) > s:
        specials = specials[:s]

    if token_frequencies is not None:
        freq = np.asarray(token_frequencies, dtype=np.float64).reshape(-1)
        if freq.shape[0] != v:
            raise ValueError(f"token_frequencies length {freq.shape[0]} != vocab_size {v}")
        order = np.argsort(-freq, kind="stable")
        if specials:
            mask = np.ones(v, dtype=bool)
            mask[np.asarray(specials, dtype=np.int64)] = False
            rest = order[mask[order]][: s - len(specials)]
            ids_np = np.concatenate([np.asarray(specials, dtype=np.int32), rest.astype(np.int32)])
        else:
            ids_np = order[:s].astype(np.int32)
    else:
        if specials:
            # Fill remaining slots from lowest BPE merge-rank IDs not already in specials.
            need = s - len(specials)
            if need > 0:
                base = np.arange(min(v, s + len(specials)), dtype=np.int32)
                if seen_sp:
                    keep = np.isin(base, np.asarray(specials, dtype=np.int32), invert=True)
                    base = base[keep]
                rest = base[:need]
                ids_np = np.concatenate([np.asarray(specials, dtype=np.int32), rest])
            else:
                ids_np = np.asarray(specials, dtype=np.int32)
        else:
            ids_np = np.arange(s, dtype=np.int32)

    is_contig = bool(ids_np.shape[0] == s and np.array_equal(ids_np, np.arange(s, dtype=np.int32)))
    counts = _partition_bucket_counts(s, num_buckets)
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)

    ids_mx = mx.array(ids_np, dtype=mx.int32)
    mx.eval(ids_mx)
    return DraftShortlist(
        token_ids=ids_mx,
        bucket_offsets=tuple(offsets),
        bucket_counts=counts,
        vocab_size=v,
        shortlist_size=s,
        is_contiguous_prefix=is_contig,
    )


class DFlash2Cache:
    """Bounded sliding-window ring KV cache for parameterized `DFlash2Runner`."""

    is_dflash2_cache = True

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        window: int = 2048,
        max_seq: int = 2048,
        rollback_slack: int = _DEFAULT_ROLLBACK_SLACK,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.window = int(window)
        self.rollback_slack = max(16, int(rollback_slack))
        self.ring_cap = self.window + self.rollback_slack
        self.cap = min(self.ring_cap, max(64, int(max_seq)))
        self._cache_uid = next(_DF2_CACHE_UID_GEN)
        self._alloc_gen = 0
        self.clear()

    def clear(self) -> None:
        self._alloc_gen = getattr(self, "_alloc_gen", 0) + 1
        self.seen = 0
        self.rope_delta = 0
        self._native_owned = False
        self.last_hidden: mx.array | None = None
        shape = (1, self.n_kv_heads, self.cap, self.head_dim)
        self.k = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(self.n_layers)]
        self.v = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(self.n_layers)]

    def memory_bytes(self) -> int:
        return sum(int(arr.nbytes) for arr in (*self.k, *self.v))

    def pending_kv_bytes(self, needed: int, batch_size: int = 1) -> int:
        target_cap = min(self.ring_cap, max(self.cap, int(needed)))
        if target_cap > self.cap:
            target_cap = min(self.ring_cap, _grown_capacity(self.cap, target_cap))
        rows = max(0, batch_size * target_cap - int(self.k[0].shape[0]) * self.cap)
        return rows * self.n_layers * self.n_kv_heads * self.head_dim * 4

    def ensure_capacity(self, needed: int, batch_size: int | None = None) -> None:
        if batch_size is not None and int(self.k[0].shape[0]) != batch_size:
            if self.seen:
                raise ValueError("DFlash2 cache batch size changed during inference")
            self.cap = min(self.ring_cap, max(self.cap, int(needed)))
            shape = (batch_size, self.n_kv_heads, self.cap, self.head_dim)
            self.k = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(self.n_layers)]
            self.v = [mx.zeros(shape, dtype=mx.bfloat16) for _ in range(self.n_layers)]
            self._native_owned = False
            self._alloc_gen += 1
        target = min(self.ring_cap, int(needed))
        if target <= self.cap:
            return
        new_cap = min(self.ring_cap, _grown_capacity(self.cap, target))
        if new_cap < target:
            new_cap = target
        self._native_owned = False
        for buffers in (self.k, self.v):
            for li in range(self.n_layers):
                buffers[li] = _pad_capacity(buffers[li], 2, new_cap)
        self.cap = new_cap
        self._alloc_gen += 1

    def append_kv(self, k_list: list[mx.array], v_list: list[mx.array], start_pos: int) -> None:
        """Write committed target-projected K/V into the sliding-window ring."""
        t = int(k_list[0].shape[2])
        if t <= 0:
            return
        if start_pos < self.seen:
            raise ValueError(f"DFlash2 cache append start_pos={start_pos} < seen={self.seen}")
        self._native_owned = False
        end_pos = start_pos + t
        if t > self.ring_cap:
            drop = t - self.ring_cap
            k_list = [k[:, :, drop:, :] for k in k_list]
            v_list = [v[:, :, drop:, :] for v in v_list]
            start_pos += drop
            t = self.ring_cap
        self.ensure_capacity(end_pos, batch_size=int(k_list[0].shape[0]))
        if end_pos <= self.cap:
            for li in range(self.n_layers):
                self.k[li][:, :, start_pos:end_pos, :] = k_list[li]
                self.v[li][:, :, start_pos:end_pos, :] = v_list[li]
        else:
            if self.cap < self.ring_cap:
                self.ensure_capacity(self.ring_cap, batch_size=int(k_list[0].shape[0]))
            slot0 = start_pos % self.ring_cap
            first = min(t, self.ring_cap - slot0)
            rem = t - first
            for li in range(self.n_layers):
                self.k[li][:, :, slot0 : slot0 + first, :] = k_list[li][:, :, :first, :]
                self.v[li][:, :, slot0 : slot0 + first, :] = v_list[li][:, :, :first, :]
                if rem > 0:
                    self.k[li][:, :, :rem, :] = k_list[li][:, :, first:, :]
                    self.v[li][:, :, :rem, :] = v_list[li][:, :, first:, :]
        self.seen = end_pos

    def get_ctx_kv_and_mask(
        self,
        block_size: int,
        *,
        is_causal: bool = True,
    ) -> tuple[list[mx.array], list[mx.array], mx.array | str | None]:
        """Return `(k_ctx_list, v_ctx_list, attn_mask)` for a draft block at `[seen .. seen + block_size - 1]`."""
        seen = self.seen
        if seen == 0:
            empty_k = [self.k[li][:, :, :0, :] for li in range(self.n_layers)]
            empty_v = [self.v[li][:, :, :0, :] for li in range(self.n_layers)]
            return empty_k, empty_v, ("causal" if is_causal else None)

        if seen <= self.cap and (seen + block_size) <= self.window:
            k_ctx = [self.k[li][:, :, :seen, :] for li in range(self.n_layers)]
            v_ctx = [self.v[li][:, :, :seen, :] for li in range(self.n_layers)]
            return k_ctx, v_ctx, ("causal" if is_causal else None)

        l_ring = min(seen, self.ring_cap)
        if seen <= self.ring_cap:
            k_ctx = [self.k[li][:, :, :l_ring, :] for li in range(self.n_layers)]
            v_ctx = [self.v[li][:, :, :l_ring, :] for li in range(self.n_layers)]
            k_pos = np.arange(l_ring, dtype=np.int64)
        else:
            k_ctx = self.k
            v_ctx = self.v
            head = seen % self.ring_cap
            slots = np.arange(self.ring_cap, dtype=np.int64)
            k_pos = (seen - self.ring_cap) + ((slots - head) % self.ring_cap)

        q_pos = np.arange(seen, seen + block_size, dtype=np.int64)[:, None]
        ctx_valid = (k_pos[None, :] > (q_pos - self.window)) & (k_pos[None, :] < seen)
        blk_idx = np.arange(block_size, dtype=np.int64)
        if is_causal:
            blk_valid = blk_idx[None, :] <= blk_idx[:, None]
        else:
            blk_valid = np.ones((block_size, block_size), dtype=bool)
        mask_np = np.concatenate([ctx_valid, blk_valid], axis=1)[None, None, :, :]
        return k_ctx, v_ctx, mx.array(mask_np)

    def _chronological_slices(self) -> tuple[list[mx.array], list[mx.array]]:
        seen = self.seen
        if seen == 0:
            return (
                [self.k[li][:, :, :0, :] for li in range(self.n_layers)],
                [self.v[li][:, :, :0, :] for li in range(self.n_layers)],
            )
        count = min(seen, self.window)
        if seen <= self.ring_cap:
            start = seen - count
            return (
                [mx.array(self.k[li][:, :, start:seen, :]) for li in range(self.n_layers)],
                [mx.array(self.v[li][:, :, start:seen, :]) for li in range(self.n_layers)],
            )
        head = seen % self.ring_cap
        start_slot = (head - count) % self.ring_cap
        ks: list[mx.array] = []
        vs: list[mx.array] = []
        for li in range(self.n_layers):
            if start_slot < head:
                ks.append(mx.array(self.k[li][:, :, start_slot:head, :]))
                vs.append(mx.array(self.v[li][:, :, start_slot:head, :]))
            else:
                ks.append(mx.concatenate([self.k[li][:, :, start_slot:, :], self.k[li][:, :, :head, :]], axis=2))
                vs.append(mx.concatenate([self.v[li][:, :, start_slot:, :], self.v[li][:, :, :head, :]], axis=2))
        return ks, vs

    def pending_arrays(self) -> list[mx.array]:
        return [*self.k, *self.v]

    def truncate(self, pos: int) -> None:
        if not 0 <= pos <= self.seen:
            raise ValueError(f"Cannot truncate DFlash2 cache from {self.seen} to {pos}")
        if self.seen > self.ring_cap and (self.seen - pos) > self.rollback_slack:
            raise ValueError(
                f"Cannot truncate wrapped DFlash2 ring by {self.seen - pos} > {self.rollback_slack} tokens"
            )
        self.seen = int(pos)

    def snapshot_cpu(self) -> dict[str, Any]:
        ks, vs = self._chronological_slices()
        snap = {
            "kind": "dflash2",
            "seen": int(self.seen),
            "rope_delta": int(self.rope_delta),
            "window": int(self.window),
            "k": ks,
            "v": vs,
        }
        mx.eval(ks, vs)
        return snap

    def restore_from_snapshot(self, snap: dict[str, Any]) -> None:
        seen = int(snap["seen"])
        rope_delta = int(snap.get("rope_delta", 0))
        ks = snap["k"]
        vs = snap["v"]
        self.clear()
        if seen == 0 or not ks or int(ks[0].shape[2]) == 0:
            self.seen = seen
            self.rope_delta = rope_delta
            return
        count = int(ks[0].shape[2])
        start_pos = seen - count
        self.append_kv(ks, vs, start_pos)
        self.rope_delta = rope_delta


_LookupCandidate = tuple[int, int, list[int]] | tuple[int, int, list[int], float]


def _lookup_gate(
    ids: np.ndarray, probs: np.ndarray, short_cand: Sequence[int] | None,
    short_gate_prob: float, lookup_cands: Sequence[_LookupCandidate] | None,
    meta: dict[str, Any],
) -> list[int]:
    """Gate exact suffixes on the untruncated first Markov row, before any random draw."""
    candidates = lookup_cands or ([(0, 0, short_cand, short_gate_prob)] if short_cand else [])
    best = -1.0
    chosen: list[int] = []
    meta.update(short_accepted=False, short_rejected=bool(candidates), chosen_mlen=0, chosen_ep=0, hedge=False)
    for mlen, end, span, *threshold in candidates:
        if not span:
            continue
        hits = np.flatnonzero(ids == span[0])
        if not hits.size:
            continue
        col = int(hits[0])
        p = float(probs[col])
        if p <= best or p < (threshold[0] if threshold else short_gate_prob):
            continue
        best, chosen = p, list(span)
        meta.update(short_accepted=True, short_rejected=False, chosen_mlen=int(mlen), chosen_ep=int(end))
    return chosen


def _probabilities(logits: np.ndarray, temp: float) -> np.ndarray:
    row = np.asarray(logits, dtype=np.float64)
    p = np.exp((row - row.max(axis=-1, keepdims=True)) / max(temp, 1e-5))
    return p / p.sum(axis=-1, keepdims=True)


def _draw_column(probs: np.ndarray, u: float) -> tuple[int, float]:
    """Return a sample and a fresh conditional uniform within its CDF interval."""
    cdf = np.cumsum(probs)
    r = max(0.0, min(u * cdf[-1], np.nextafter(cdf[-1], 0.0)))
    col = int(np.searchsorted(cdf, r, side="right"))
    left = float(cdf[col - 1]) if col else 0.0
    return col, (r - left) / probs[col]


def _logit(q: float) -> float:
    q = max(1e-6, min(1 - 1e-6, q))
    return math.log(q / (1 - q))


def _estimate(theta: np.ndarray, q: float, pos: int) -> float:
    z = theta[0] * _logit(q) + theta[1 + pos]
    return 1 / (1 + math.exp(-max(-80., z)))


class OnlineTreeCalibrator:
    """Fit one logit slope and 15 position offsets for each verification mode."""

    # A small prior sample prevents a single match from monopolising the tree.
    _chain_prior = np.array([[.72, .32, .09, .24], [.83, .46, .22, .42],
                             [.91, .65, .43, .62], [.97, .84, .69, .83]])
    _prior = np.r_[1., np.full(15, -.25)]
    _precision = np.r_[4., np.full(15, 2.)]

    def __init__(self) -> None:
        self.theta = np.tile(self._prior, (2, 1))
        self._labels = np.empty((2, 512, 4))
        self._count = [0, 0]
        self._cycles = [0, 0]
        self._hits = np.tile(4 * self._chain_prior, (2, 1, 1))
        self._trials = np.full((2, 4, 4), 4.)

    @staticmethod
    def _bucket(length: int) -> int:
        return int(length >= 5) + int(length >= 8) + int(length >= 12)

    def chain_rates(self, match_len: int, *, sampling: bool = False) -> np.ndarray:
        """Price the next 15 chain tokens by match length and draft agreement."""
        mode = int(sampling)
        rates = self._hits[mode] / self._trials[mode]
        return rates[[self._bucket(match_len + i) for i in range(15)]]

    def predict(self, q: float, pos: int, *, cap: float = 1., sampling: bool = False) -> float:
        return min(cap, _estimate(self.theta[int(sampling)], q, min(pos, 14)))

    def observe(self, labels: Sequence[tuple[int, float, bool, float]], *, sampling: bool = False) -> None:
        """Record (position, proposal probability, accepted, sibling cap) for one cycle."""
        mode = int(sampling)
        count = self._count[mode]
        for pos, q, accepted, cap in labels:
            if not (0 <= pos < 15 and 0 <= q <= 1 and 0 <= cap <= 1):
                raise ValueError("Invalid tree edge label")
            self._labels[mode, count % 512] = (pos + 1, _logit(q), accepted, cap)
            count += 1
        self._count[mode] = count
        self._cycles[mode] += 1
        if count and not self._cycles[mode] % 8:
            self.fit(sampling=sampling)

    def observe_tree(self, tree: SpecTree, path: Sequence[int], produced: Sequence[int],
                     meta: dict[str, Any], *, sampling: bool = False) -> None:
        """Only visited parents have an observed target selection."""
        edges = meta.get("tree_edges")
        if not edges:
            return
        labels = []
        for depth, (parent, chosen) in enumerate(zip(path, produced)):
            for node in tree.children[parent]:
                q, cap, agreement = edges[node]
                hit = tree.tokens[node] == chosen
                if q >= 0:
                    labels.append((depth, q, hit, cap))
                if agreement >= 0:
                    key = int(sampling), self._bucket(meta["chosen_mlen"] + depth), agreement
                    self._trials[key] += 1
                    self._hits[key] += hit
        self.observe(labels, sampling=sampling)

    def fit(self, *, sampling: bool = False) -> None:
        """Damped Newton updates on the most recent 512 edges."""
        mode = int(sampling)
        labels = self._labels[mode, :self._count[mode]]
        theta = self.theta[mode]
        # Reuse the native library only if already loaded by the drafter.
        lib = _df2_native_lib() if _df2_native_lib.cache_info().currsize else None
        if lib is not None:
            lib.glimmer_df2_fit_tree(labels.ctypes.data, len(labels), theta.ctypes.data,
                                     self._prior.ctypes.data, self._precision.ctypes.data)
            return
        offsets, features, targets, caps = labels.T
        idx = offsets.astype(np.intp)
        cap_z = np.clip(caps, 1e-6, 1 - 1e-6)
        cap_z = np.where(caps == 1, np.inf, np.log(cap_z / (1 - cap_z)))

        def objective(x: np.ndarray) -> float:
            z = np.minimum(x[0] * features + x[idx], cap_z)
            penalty = self._precision @ (x - self._prior)**2
            return np.logaddexp(0., z * (1 - 2 * targets)).sum() + .5 * penalty

        value = objective(theta)
        for _ in range(16):
            z = theta[0] * features + theta[idx]
            p = 1. / (1. + np.exp(-z))
            active = z < cap_z
            residual = (p - targets) * active
            weight = p * (1 - p) * active
            grad = np.bincount(idx, residual, minlength=16) + self._precision * (theta - self._prior)
            grad[0] += features @ residual
            h = np.diag(np.bincount(idx, weight, minlength=16) + self._precision)
            cross = np.bincount(idx, weight * features, minlength=16)
            h[1:, 0] = h[0, 1:] = cross[1:]
            h[0, 0] += (features * features) @ weight
            step = np.linalg.solve(h, grad)
            while np.max(np.abs(step)) > 1e-8:
                trial = theta - step
                loss = objective(trial)
                if loss <= value:
                    theta[:] = trial
                    value = loss
                    break
                step *= .5
            else:
                break


@dataclass
class _TreePlan:
    """Distribution-independent inputs shared by the CPU and Metal priority queues."""

    limit: int
    minimum: int
    costs: np.ndarray
    theta: np.ndarray
    rates: np.ndarray
    chain: list[int]
    stops: tuple[int, ...]
    short_gate_prob: float | None

    def metal_io(self, positions: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        # LamqDf2TreeCfg, exactly 128 words. One output row per node including the root.
        cfg = np.zeros(128, np.uint32)
        cfg[:6] = positions, k, self.limit, self.minimum, len(self.chain), len(self.stops)
        values = cfg.view(np.float32)
        values[6:22] = self.theta
        values[22:82] = self.rates.ravel()
        values[82:82 + self.limit] = self.costs
        cfg[97:97 + len(self.chain)] = self.chain
        cfg[112:112 + len(self.stops)] = self.stops
        return cfg, np.zeros((16, 8), np.float32)


def _tree_plan(
    calibrator: OnlineTreeCalibrator, meta: dict[str, Any], *, max_nodes: int, adaptive: bool,
    sampling: bool, min_k: int, is_split: bool, cost_profile_ms: Sequence[float] | np.ndarray | None,
    policy: DinkelbachStoppingPolicy | None, stop_ids: Sequence[int],
    lookup_cands: Sequence[_LookupCandidate] | None, short_cand: Sequence[int] | None, short_gate_prob: float,
) -> _TreePlan:
    limit = min(15, max(0, max_nodes - 1))
    minimum = min(limit, max(1, min_k)) if adaptive else limit
    costs = (_verify_cost_profile(limit, is_split=is_split, cost_profile_ms=cost_profile_ms, policy=policy)
             if minimum < limit else np.ones(limit))
    # propose_multi returns distinct roots, longest and most recent first.
    mlen, ep, span = lookup_cands[0][:3] if lookup_cands else (0, 0, short_cand or ())
    chain = list(span[:limit])
    meta.update(chosen_ep=int(ep), chosen_mlen=int(mlen), chain_ids=chain, graft=False, graft_checked=False)
    gate = short_gate_prob if chain and not lookup_cands else None
    return _TreePlan(limit, minimum, costs, calibrator.theta[int(sampling)],
                     calibrator.chain_rates(mlen, sampling=sampling), chain, tuple(stop_ids), gate)


def _finish_tree(
    anchor: int, rows: list[list[float]], meta: dict[str, Any],
    q_rows: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> SpecTree:
    """Convert priority order to DFS without changing the verification order of siblings."""
    children = [[] for _ in rows]
    for i, row in enumerate(rows[1:], 1):
        children[int(row[0])].append(i)
    order, masks, parents, tokens = [], [], [], []
    max_stack = 1

    def visit(i: int, parent: int, mask: int, stack: int) -> None:
        nonlocal max_stack
        max_stack = max(max_stack, stack)
        mask |= 1 << len(order)
        parents.append(parent)
        masks.append(mask)
        tokens.append(anchor if i == 0 else int(rows[i][1]))
        parent = len(order)
        order.append(i)
        for child in children[i]:
            visit(child, parent, mask, stack + (child != children[i][-1]))

    visit(0, -1, 0, 0)
    remap = {old: new for new, old in enumerate(order)}
    ch = tuple(tuple(remap[j] for j in children[i]) for i in order)
    tree = SpecTree(tuple(tokens), tuple(parents), tuple(map(len, ch)), ch, tuple(masks), max_stack)
    # A deterministic hedge must follow the stochastic draws, not precede them.
    edges = [(rows[i][3], rows[i][4], int(rows[i][5])) for i in order]
    det = {i for i in range(1, len(edges)) if edges[i][0] < 0}
    tests = {p: list(cs) for p, cs in enumerate(ch) if cs}
    if meta["chain_ids"]:
        for cs in tests.values():
            if len(cs) > 1:
                cs.sort(key=(det.__contains__ if q_rows is not None else lambda j: -edges[j][0]))
    primary = []
    i = 0
    while i in tests:
        i = tests[i][0]
        primary.append(tokens[i])
    chain = meta["chain_ids"]
    meta.update(tree_edges=edges, tree_det_nodes=det, tree_child_order=tests,
                tree_q_by_node={remap[p]: pair for p, pair in (q_rows or {}).items()},
                draft_ids=primary, step0_conf=rows[0][2],
                hedge=bool(chain and primary and primary[0] != chain[0]))
    return tree


def _calibrated_markov_tree(
    cand: np.ndarray, scores: np.ndarray, anchor: int, plan: _TreePlan, meta: dict[str, Any], *,
    sampling: bool = False, temp: float = 0., top_p: float = 1., top_k: int = 0,
    u_draws: np.ndarray | None = None, lookup: Any = None, calibrator: OnlineTreeCalibrator,
    metal_rows: np.ndarray | None = None,
) -> SpecTree:
    """Grow the joint-probability frontier. A matched chain and draft share one edge."""
    if not len(cand) or not plan.limit:
        meta.update(draft_ids=[], tree_edges=[], step0_conf=0.)
        return build_dfs_tree(anchor, [])
    if metal_rows is not None:
        first, conf = int(metal_rows[0, 1]), float(metal_rows[0, 2])
    else:
        root = _probabilities(scores[0, 0], 1.)
        first, conf = int(cand[0, root.argmax()]), float(root.max())
        # Only legacy explicit short candidates use a hard gate.
        if plan.short_gate_prob is not None:
            if not _lookup_gate(cand[0], root, plan.chain, plan.short_gate_prob, None, meta):
                plan.chain.clear()
    # The graft query needs a token from this cycle. Only a hit needs a CPU rebuild.
    if not plan.chain and lookup is not None and plan.limit > 1 and first not in plan.stops:
        meta["graft_checked"] = True
        mlen, end, span = lookup.propose_graft(first, plan.limit - 1, min_len=3)
        if span:
            plan.chain.extend([first, *span[:plan.limit - 1]])
            plan.rates = calibrator.chain_rates(mlen - 1, sampling=sampling)
            meta.update(chosen_ep=end - 1, chosen_mlen=mlen - 1, graft=True)
            metal_rows = None
    if metal_rows is not None:
        return _finish_tree(anchor, metal_rows[:int(metal_rows[0, 0])].tolist(), meta)

    # Fix the budget before the first draw. Pruning in retrospect would bias Q.
    if sampling and plan.minimum < plan.limit:
        shape = _grow_tree(cand, scores, plan, conf, None)
        plan.limit = plan.minimum = len(shape) - 1
    draws = None
    if sampling:
        draws = iter(np.random.default_rng().random(plan.limit) if u_draws is None else u_draws)
    q_rows = {} if sampling else None
    rows = _grow_tree(cand, scores, plan, conf, draws, q_rows, temp, top_p, top_k)
    return _finish_tree(anchor, rows, meta, q_rows)


def _grow_tree(
    cand: np.ndarray, scores: np.ndarray, plan: _TreePlan, confidence: float, draws: Any,
    q_rows: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    temp: float = 0., top_p: float = 1., top_k: int = 0,
) -> list[list[float]]:
    gamma, k = cand.shape
    # parent, token, joint estimate, raw q, cap, chain agreement, depth, candidate column
    rows = [[0, 0, confidence, -1, 1., -1, 0, 0]]
    frontier = []
    pending = {}
    sampling = draws is not None

    def push(parent: int, depth: int, col: int, gain: float, q: float, cap: float,
             agreement: int = -1, rank: int = 0) -> None:
        tok = plan.chain[depth] if agreement >= 0 else int(cand[depth, col])
        row = [parent, tok, gain, q, cap, agreement, depth + 1, col]
        frontier.append((gain, row, rank))

    def expand(parent: int, depth: int, prev: int, joint: float, on_chain: bool) -> None:
        chained = on_chain and depth < len(plan.chain)
        token, agreement, rate = -1, -1, 0.
        if chained:
            token = plan.chain[depth]
            if depth >= gamma:
                agreement = 3
            elif token == cand[depth, 0]:
                agreement = 0
            else:
                agreement = 1 if token in cand[depth] else 2
            rate = plan.rates[depth, agreement]
        if depth >= gamma or prev < 0:
            if chained:
                push(parent, depth, -1, joint * rate, -1., 1., agreement)
            return

        probs = _probabilities(scores[depth, prev], temp if sampling else 1.)
        if sampling:
            probs = _apply_nucleus_topk_np(probs, top_p=top_p, top_k=top_k)
            pending[parent] = (probs, probs.copy(), joint)
        left = 1 - rate
        # Sample one stochastic child before a hedge. Otherwise queue sibling
        # draws without replacement. No ticket's priority depends on its draw.
        children = 1 if sampling and chained else min(k, 4)
        for rank, idx in enumerate(np.argsort(-probs, kind="stable")[:children]):
            q = float(probs[idx])
            if q <= 0:
                break
            joins = chained and (sampling or cand[depth, idx] == token)
            cap = left + rate if joins else left
            estimate = min(_estimate(plan.theta, q, depth), cap)
            if joins:
                estimate = max(estimate, rate)
            push(parent, depth, int(idx), joint * estimate, q, cap, agreement if joins else -1, rank)
            left = cap - estimate
            if joins:
                chained = False
        if chained:
            push(parent, depth, -1, joint * rate, -1., 1., agreement)

    expand(0, 0, 0, 1., True)
    residual = None
    while frontier and len(rows) <= plan.limit:
        at = max(range(len(frontier)), key=lambda i: frontier[i][0])
        _, row, rank = frontier.pop(at)
        parent, token, gain, q, cap, agreement, depth, col = row
        if sampling and q >= 0:
            probs, remaining, joint = pending[parent]
            u = next(draws, residual)
            if u is None:
                raise ValueError("A sampled proposal requires a uniform draw")
            col, residual = _draw_column(remaining / remaining.sum(), u)
            remaining[col] = 0
            token = int(cand[depth - 1, col])
            q_rows[parent] = cand[depth - 1], probs
            if agreement >= 0 and token != plan.chain[depth - 1]:
                rate = plan.rates[depth - 1, agreement]
                push(parent, depth - 1, -1, joint * rate, -1., 1., agreement)
                cap, agreement = 1. - rate, -1
                gain = min(gain, joint * cap)
            row = [parent, token, gain, float(probs[col]), cap, agreement, depth, col]
        rows.append(row)
        # Siblings are alternate draws, not additional samples from the main path.
        if depth < plan.limit and token not in plan.stops and not (sampling and rank):
            expand(len(rows) - 1, depth, col, gain, agreement >= 0)

    if len(rows) - 1 > plan.minimum:
        gains = np.asarray([r[2] for r in rows[1:]], np.float32)
        width = _optimal_width(gains, plan.costs[:len(gains)], plan.minimum)
        del rows[width + 1:]
    return rows


def _markov_path(
    cand: np.ndarray, scores: np.ndarray, *, sampling: bool, temp: float, top_p: float, top_k: int,
    u_draws: np.ndarray | None, adaptive: bool, min_k: int, alpha: float, is_split: bool,
    cost_profile_ms: Sequence[float] | np.ndarray | None, policy: DinkelbachStoppingPolicy | None,
    short_cand: Sequence[int] | None, short_gate_prob: float, lookup_cands: Sequence[_LookupCandidate] | None,
    meta: dict[str, Any],
) -> tuple[list[int], np.ndarray | None]:
    gamma, k = cand.shape
    if not gamma:
        meta.update(draft_ids=[], short_accepted=False, short_rejected=False, hedge=False, step0_conf=0.0)
        return [], None
    depth = gamma
    parents = np.zeros(depth, dtype=np.intp)
    for e in range(1, depth):
        parents[e] = np.argmax(scores[e - 1, parents[e - 1]])
    conf = _probabilities(scores[np.arange(depth), parents], max(temp, 1.0) if sampling else 1.0)
    span = _lookup_gate(cand[0], conf[0], short_cand, short_gate_prob, lookup_cands, meta)
    if span:
        ids = span[:depth]
        meta.update(draft_ids=ids, step0_conf=float(conf[0, np.argmax(cand[0] == ids[0])]))
        return ids, None
    if adaptive:
        depth = _select_optimal_verify_len(
            conf.max(axis=1), min_k=min_k, alpha=alpha, policy=policy,
            is_split=is_split, cost_profile_ms=cost_profile_ms,
        )
    q_rows = None
    if sampling:
        q_rows = np.empty((depth, k), dtype=np.float64)
        draws = (np.random.default_rng().random(depth) if u_draws is None
                 else np.asarray(u_draws, dtype=np.float64).reshape(-1))
        if draws.size < depth:
            raise ValueError("Each sampled draft step needs one uniform draw")

    ids = []
    col = 0
    for e in range(depth):
        if sampling:
            probs = _probabilities(scores[e, col], temp)
            q_rows[e] = _apply_nucleus_topk_np(probs, top_p=top_p, top_k=top_k)
            col, _ = _draw_column(q_rows[e], draws[e])
        else:
            col = int(np.argmax(conf[e]))
        if e == 0:
            meta["step0_conf"] = float(conf[0, col])
        ids.append(int(cand[e, col]))
    meta["draft_ids"] = ids
    return ids, q_rows


class DFlash2MarkovSelector:
    """Rank-R bilinear Markov path selector supporting Q4/Q8/BF16 GPU and clean-mmap codebooks."""

    def __init__(
        self,
        hidden_proj: mx.array | _Linear,
        *,
        pred_codebook: mx.array | None = None,
        succ_codebook: mx.array | None = None,
        pred_mmap: _MmapBF16Table | None = None,
        succ_mmap: _MmapBF16Table | None = None,
        codebook_bits: int | None = None,
        top_k: int = 16,
    ) -> None:
        self._projection = (hidden_proj.astype(mx.bfloat16),) if isinstance(hidden_proj, mx.array) else hidden_proj
        proj = self._projection
        if isinstance(proj, _STQLinear):
            self.selector_rank, self.hidden_size = proj.dout, proj.din
        else:
            self.selector_rank = int(proj[0].shape[0])
            self.hidden_size = int(proj[0].shape[1]) * 32 // (proj[3] if len(proj) == 4 else 4 if len(proj) == 2 else 32)
        self.hidden_proj = _linear_arrays(proj)[0]
        mx.eval(*_linear_arrays(proj))
        self.top_k = int(top_k)

        self._pred_mmap: _MmapBF16Table | None = pred_mmap
        self._succ_mmap: _MmapBF16Table | None = succ_mmap
        self._pred_gpu: mx.array | None = None
        self._succ_gpu: mx.array | None = None
        self._pred_q: tuple[mx.array, mx.array, mx.array, int] | None = None
        self._succ_q: tuple[mx.array, mx.array, mx.array, int] | None = None

        if pred_mmap is not None and succ_mmap is not None:
            if (pred_mmap.rows != succ_mmap.rows or pred_mmap.cols != self.selector_rank
                    or succ_mmap.cols != self.selector_rank):
                raise ValueError("Mapped codebooks must share the selector rank and vocabulary")
            self.codebook_bits = 0
            self.vocab_size = pred_mmap.rows
            mx.eval(self.hidden_proj)
        else:
            if pred_codebook is None or succ_codebook is None:
                raise ValueError("Provide either (pred_codebook, succ_codebook) or (pred_mmap, succ_mmap)")
            bits = _resolve_codebook_bits(self.selector_rank, codebook_bits)
            if bits == 0:
                bits = 16
            self.codebook_bits = bits
            self.vocab_size = int(pred_codebook.shape[0])
            p_bf = pred_codebook.astype(mx.bfloat16)
            s_bf = succ_codebook.astype(mx.bfloat16)
            if bits in (4, 8):
                pq = mx.quantize(p_bf, group_size=64, bits=bits)
                sq = mx.quantize(s_bf, group_size=64, bits=bits)
                self._pred_q = (*pq, bits)
                self._succ_q = (*sq, bits)
                mx.eval(self.hidden_proj, *pq, *sq)
            else:
                self._pred_gpu = p_bf
                self._succ_gpu = s_bf
                mx.eval(self.hidden_proj, self._pred_gpu, self._succ_gpu)

    @classmethod
    def from_safetensors(
        cls,
        st_path: str | Path,
        *,
        hidden_proj: mx.array | _Linear,
        pred_key: str,
        succ_key: str,
        codebook_bits: int | None = None,
        top_k: int = 16,
        weights_dict: dict[str, mx.array] | None = None,
        _mapping: np.ndarray | None = None,
    ) -> DFlash2MarkovSelector:
        """Build a selector from a `.safetensors` file, using zero-GPU-RAM mmap when `codebook_bits == 0`."""
        if isinstance(hidden_proj, _STQLinear):
            rank = hidden_proj.dout
        elif isinstance(hidden_proj, tuple):
            rank = int(hidden_proj[0].shape[0])
        else:
            rank = int(hidden_proj.shape[0])
        bits = _resolve_codebook_bits(rank, codebook_bits)
        path = Path(st_path)
        if bits == 0:
            # The codebooks share the shard's clean pages with the draft linears.
            data = _mapping
            if data is None:
                with path.open("rb") as f:
                    data = map_readonly_weights(f.fileno(), os.fstat(f.fileno()).st_size)
            data_base = 8 + struct.unpack_from("<Q", data)[0]
            if data_base > min(100_000_008, data.nbytes):
                raise ValueError("Invalid DFlash-2 safetensors header")
            hdr = json.loads(data[8:data_base].tobytes())
            return cls(
                hidden_proj,
                pred_mmap=_MmapBF16Table(data, data_base, hdr[pred_key]),
                succ_mmap=_MmapBF16Table(data, data_base, hdr[succ_key]),
                codebook_bits=0,
                top_k=top_k,
            )

        all_w = weights_dict if weights_dict is not None else mx.load(str(path))
        return cls(
            hidden_proj,
            pred_codebook=all_w[pred_key],
            succ_codebook=all_w[succ_key],
            codebook_bits=bits,
            top_k=top_k,
        )

    @property
    def is_gpu(self) -> bool:
        return self.codebook_bits > 0

    def project_hidden(self, pred_hidden: mx.array) -> mx.array:
        """Project `[1, gamma, H]` or `[gamma, H]` -> `[gamma, R]` BF16."""
        h2 = pred_hidden[0] if pred_hidden.ndim == 3 else pred_hidden
        return _apply_linear(h2, self._projection).astype(mx.bfloat16)

    @staticmethod
    def _gather_gpu(
        ids: mx.array,
        dense: mx.array | None,
        quant: tuple[mx.array, mx.array, mx.array, int] | None,
    ) -> mx.array:
        if quant is not None:
            wq, sc, bi, bits = quant
            return mx.dequantize(wq[ids], sc[ids], bi[ids], group_size=64, bits=bits)
        assert dense is not None
        return dense[ids]

    def score_lattice(
        self,
        pred_hidden: mx.array,
        cand_ids: mx.array,
        unary_vals: mx.array,
        anchor_id: int,
        *,
        extra_eval: tuple[mx.array, ...] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute `[gamma, K, K]` bilinear transition scores and return `(cand_ids_np, scores_np)`."""
        gamma, k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
        h_sel = self.project_hidden(pred_hidden)

        if self.is_gpu:
            keys = self._gather_gpu(cand_ids, self._succ_gpu, self._succ_q)
            anchor_row = mx.full((1, k), int(anchor_id), dtype=mx.int32)
            pred_ids = mx.concatenate([anchor_row, cand_ids[:-1]], axis=0) if gamma > 1 else anchor_row
            preds = self._gather_gpu(pred_ids, self._pred_gpu, self._pred_q)
            inter = preds.astype(mx.float32) * h_sel[:, None, :]
            trans = inter @ keys.astype(mx.float32).swapaxes(-1, -2)
            scores = unary_vals[:, None, :] + trans
            mx.eval(cand_ids, scores, *extra_eval)
            return np.asarray(cand_ids, dtype=np.int64), np.asarray(scores, dtype=np.float32)

        assert self._pred_mmap is not None and self._succ_mmap is not None
        mx.eval(cand_ids, unary_vals, h_sel, *extra_eval)
        cand_np = np.asarray(cand_ids, dtype=np.int64)
        unary_np = np.asarray(unary_vals, dtype=np.float32)
        h_sel_np = np.asarray(h_sel.astype(mx.float32), dtype=np.float32)

        keys_np = np.asarray(self._succ_mmap.gather_mx(cand_np).astype(mx.float32), dtype=np.float32)
        pred_anchor = np.asarray(
            self._pred_mmap.gather_mx(np.array([int(anchor_id)], dtype=np.int64)).astype(mx.float32),
            dtype=np.float32,
        )
        scores_np = np.empty((gamma, k, k), dtype=np.float32)
        ctx0 = pred_anchor[0] * h_sel_np[0]
        scores_np[0, :] = unary_np[0][None, :] + (ctx0 @ keys_np[0].T)[None, :]
        if gamma > 1:
            preds_rest = np.asarray(
                self._pred_mmap.gather_mx(cand_np[:-1]).astype(mx.float32),
                dtype=np.float32,
            )
            inter = preds_rest * h_sel_np[1:, None, :]
            trans = np.einsum("lpr,lcr->lpc", inter, keys_np[1:], optimize=True)
            scores_np[1:] = unary_np[1:, None, :] + trans
        return cand_np, scores_np

    def select_path(
        self,
        cand_np: np.ndarray,
        scores_np: np.ndarray,
        *,
        sampling: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        u_draws: np.ndarray | None = None,
        adaptive: bool = False,
        min_k: int = 2,
        alpha: float = 1.4,
        is_split: bool = False,
        cost_profile_ms: np.ndarray | Sequence[float] | None = None,
        policy: DinkelbachStoppingPolicy | None = None,
        short_cand: Sequence[int] | None = None,
        short_gate_prob: float = 0.25,
        lookup_cands: Sequence[_LookupCandidate] | None = None,
        meta_out: dict[str, Any] | None = None,
    ) -> tuple[list[int], mx.array | None, mx.array | None]:
        """Walk the Markov lattice. Return sparse Q rows only for stochastic proposals."""
        ids, q_rows = _markov_path(
            cand_np, scores_np, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k, u_draws=u_draws,
            adaptive=adaptive, min_k=min_k, alpha=alpha, is_split=is_split, cost_profile_ms=cost_profile_ms,
            policy=policy, short_cand=short_cand, short_gate_prob=short_gate_prob, lookup_cands=lookup_cands,
            meta=meta_out if meta_out is not None else {},
        )
        if q_rows is None:
            return ids, None, None
        return ids, mx.array(cand_np[:len(ids)], dtype=mx.int32), mx.array(q_rows, dtype=mx.float32)

    def select_tree(
        self,
        cand_np: np.ndarray,
        scores_np: np.ndarray,
        anchor_id: int,
        *,
        max_nodes: int = 16,
        sampling: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        u_draws: np.ndarray | None = None,
        adaptive: bool = False,
        min_k: int = 2,
        alpha: float = 1.,
        is_split: bool = False,
        cost_profile_ms: np.ndarray | Sequence[float] | None = None,
        policy: DinkelbachStoppingPolicy | None = None,
        short_cand: Sequence[int] | None = None,
        short_gate_prob: float = 0.25,
        lookup_cands: Sequence[_LookupCandidate] | None = None,
        meta_out: dict[str, Any] | None = None,
        calibrator: OnlineTreeCalibrator | None = None,
        stop_ids: Sequence[int] = (),
        lookup: Any = None,
    ) -> SpecTree:
        """Build a calibrated tree and preserve the exact stochastic verification order."""
        meta = meta_out if meta_out is not None else {}
        if calibrator is None:
            calibrator = OnlineTreeCalibrator()
            calibrator.theta[int(sampling), 0] = alpha
        plan = _tree_plan(calibrator, meta, max_nodes=max_nodes, sampling=sampling, adaptive=adaptive,
                          min_k=min_k, is_split=is_split, policy=policy, cost_profile_ms=cost_profile_ms,
                          stop_ids=stop_ids, lookup_cands=lookup_cands, short_cand=short_cand,
                          short_gate_prob=short_gate_prob)
        return _calibrated_markov_tree(
            cand_np, scores_np, anchor_id, plan, meta, sampling=sampling, temp=temp, top_p=top_p,
            top_k=top_k, u_draws=u_draws, lookup=lookup, calibrator=calibrator,
        )

    def metal_buffers(self) -> dict[str, Any]:
        """Return zero-copy `LamqPtrView` descriptors for binding into `lamq_df2_lattice_scores_f32`."""
        out: dict[str, Any] = {
            "codebook_bits": self.codebook_bits,
            "selector_rank": self.selector_rank,
            "selector_top_k": self.top_k,
            "hidden_proj": mx_ptr_view(self.hidden_proj),
        }
        if self._pred_q is not None and self._succ_q is not None:
            pw, psc, pbi, _ = self._pred_q
            sw, ssc, sbi, _ = self._succ_q
            out.update(
                {
                    "pred_w": mx_ptr_view(pw),
                    "pred_sc": mx_ptr_view(psc),
                    "pred_bi": mx_ptr_view(pbi),
                    "succ_w": mx_ptr_view(sw),
                    "succ_sc": mx_ptr_view(ssc),
                    "succ_bi": mx_ptr_view(sbi),
                }
            )
        elif self._pred_gpu is not None and self._succ_gpu is not None:
            empty = LamqPtrView(0, 0)
            out.update(
                {
                    "pred_w": mx_ptr_view(self._pred_gpu),
                    "pred_sc": empty,
                    "pred_bi": empty,
                    "succ_w": mx_ptr_view(self._succ_gpu),
                    "succ_sc": empty,
                    "succ_bi": empty,
                }
            )
        return out

    def close(self) -> None:
        if self._pred_mmap is not None:
            self._pred_mmap.close()
            self._pred_mmap = None
        if self._succ_mmap is not None:
            self._succ_mmap.close()
            self._succ_mmap = None


@runtime_checkable
class DFlash2NativeHook(Protocol):
    """Protocol for native Metal 4 DFlash-2 acceleration backends."""

    def bind_dflash2(self, runner: DFlash2Runner) -> bool: ...

    def unbind_dflash2(self) -> None: ...

    def df2_append_kv(self, aux_hidden: mx.array, kv_cache: DFlash2Cache, start_pos: int) -> None: ...

    def df2_propose(
        self,
        anchor_id: int,
        anchor_emb: mx.array | None,
        kv_cache: DFlash2Cache,
        block_size: int,
    ) -> tuple[np.ndarray, np.ndarray]: ...


def _load_draft_shard(path: Path, mappings: list[np.ndarray] | None) -> dict[str, mx.array]:
    if mappings is None or not hasattr(mx, "from_dlpack"):
        return mx.load(str(path))
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        length = int.from_bytes(f.read(8), "little")
        if length > 100_000_000 or length + 8 > size:
            raise ValueError("Invalid DFlash-2 safetensors header")
        specs = json.loads(f.read(length))
        specs.pop("__metadata__", None)
        data = map_readonly_weights(f.fileno(), size)
    try:
        mx.from_dlpack(data[:8], copy=False)
    except (BufferError, TypeError, ValueError):
        return mx.load(str(path))
    out: dict[str, mx.array] = {}
    for name, spec in specs.items():
        start, end = spec["data_offsets"]
        shape = tuple(spec["shape"])
        dtype = ST_STR_TO_MX.get(spec["dtype"])
        lo, hi = length + 8 + start, length + 8 + end
        if (dtype is None or start < 0 or hi > size or any(d < 0 for d in shape)
                or end - start != math.prod(shape) * dtype.size):
            raise ValueError(f"Invalid tensor {name!r} in draft checkpoint")
        # Metal vector reads require aligned starts. Copy only an unaligned tensor.
        view = data[lo:hi]
        arr = mx.from_dlpack(view, copy=False) if lo % 16 == 0 and end > start else mx.array(view)
        out[name] = arr.view(dtype).reshape(shape)
    mappings.append(data)
    return out


def _load_safetensors_weights(
    drafter_dir: Path, mappings: list[np.ndarray] | None = None,
) -> tuple[dict[str, mx.array], Path | None]:
    single = drafter_dir / "model.safetensors"
    if single.is_file():
        return _load_draft_shard(single, mappings), single
    index_path = drafter_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors or model.safetensors.index.json in {drafter_dir}")
    weight_map = json.loads(index_path.read_text())["weight_map"]
    loaded: dict[str, mx.array] = {}
    for shard in sorted(set(weight_map.values())):
        loaded.update(_load_draft_shard(drafter_dir / shard, mappings))
    return loaded, None


def _fractional_q4(packed: mx.array, scale: mx.array, offset: mx.array) -> _Linear:
    """Reinterpret low-nibble-first Meta codes. Expand only the two affine parameter arrays."""
    rows, width = packed.shape
    k = width * 2
    if (packed.dtype != mx.uint8 or k % 64 or scale.ndim != 2 or scale.shape != offset.shape
            or scale.shape[0] != rows or not scale.shape[1] or k % (64 * scale.shape[1])):
        raise ValueError("Invalid fractional_q4 codes or group parameters")
    repeat = k // (scale.shape[1] * 64)
    wq = mx.contiguous(packed).view(mx.uint32).reshape(rows, k // 8)
    bias = (offset.astype(mx.float32) * scale.astype(mx.float32)).astype(mx.float16)
    return (wq, mx.repeat(scale.astype(mx.float16), repeat, axis=-1),
            mx.repeat(bias, repeat, axis=-1), 4)


class _DraftWeights:
    """Read mixed checkpoints without building a dense copy of quantised linears."""

    def __init__(self, weights: dict[str, mx.array], bits: int, *, mapped: bool) -> None:
        self.weights = weights
        self.bits = bits
        self.mapped = mapped
        self.packed = any(k.endswith((".trellis", ".weight_packed", ".packed_sb", ".scales")) for k in weights)

    def key(self, name: str) -> str:
        for key in (name, "model." + name):
            if key in self.weights:
                return key
        raise KeyError(f"Missing DFlash2 weight tensor {name!r}")

    def has(self, name: str) -> bool:
        return name in self.weights or "model." + name in self.weights

    def dense(self, name: str) -> mx.array:
        return self.weights[self.key(name)].astype(mx.bfloat16)

    def linear(self, name: str, k: int, m: int, *, quantise: bool = True) -> _Linear:
        w = self.weights
        if self.has(name + ".trellis"):
            key = self.key(name + ".trellis")
            base = key.removesuffix(".trellis")
            return _STQLinear(w[key], w[base + ".suh"].reshape(-1), w[base + ".svh"].reshape(-1), k, m)
        if self.has(name + ".weight_packed"):
            key = self.key(name + ".weight_packed")
            base = key.removesuffix(".weight_packed")
            if w[key].shape != (m, k // 2):
                raise ValueError(f"Invalid fractional_q4 shape for {name}")
            return _fractional_q4(w[key], w[base + ".weight_scale"], w[base + ".weight_offset"])
        key = self.key(name + ".weight")
        base = key.removesuffix(".weight")
        codes = w[key]
        if codes.dtype != mx.uint32:
            if codes.shape != (m, k):
                raise ValueError(f"Invalid {name} shape {codes.shape}, expected {(m, k)}")
            dense = codes.astype(mx.bfloat16)
            # Uncompressed conv projections in a mixed checkpoint are intentional.
            return _quantize_linear(dense, self.bits) if quantise and not self.packed and not self.mapped else (dense,)
        if codes.ndim != 2 or codes.shape[0] != m or codes.shape[1] * 32 % k:
            raise ValueError(f"Invalid packed shape for {name}")
        bits = codes.shape[1] * 32 // k
        if base + ".packed_sb" in w:
            zp = ZP16Scales(w[base + ".packed_sb"], w[base + ".zp_lut"])
            if (bits != 4 or k % 64 or zp.packed_sb.shape != (m, k // 64) or zp.zp_lut.size != 256
                    or zp.packed_sb.dtype != mx.uint16 or zp.zp_lut.dtype != mx.uint32):
                raise ValueError(f"Invalid ZP16 parameters for {name}")
            return codes, zp
        sc, bi = w[base + ".scales"], w[base + ".biases"]
        if sc.ndim != 2 or sc.shape[0] != m or sc.shape != bi.shape or not sc.shape[1] or k % sc.shape[1]:
            raise ValueError(f"Invalid affine shape for {name}")
        group = k // sc.shape[1]
        if bits in (4, 6, 8) and group % 64 == 0:
            if group != 64:
                sc, bi = (mx.repeat(a, group // 64, axis=-1) for a in (sc, bi))
            dtype = mx.float16 if sc.dtype == mx.float16 else mx.bfloat16
            return codes, sc.astype(dtype), bi.astype(dtype), bits
        if group not in (32, 64, 128) or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"Unsupported affine format for {name}: Q{bits}_G{group}")
        # Retain support for older, non-G64 checkpoints.
        return _quantize_linear(mx.dequantize(codes, sc, bi, group_size=group, bits=bits).astype(mx.bfloat16),
                                self.bits)

    def group(self, layer: dict[str, Any], prefix: str, fused: str,
              sizes: dict[str, int], k: int) -> None:
        if any(self.has(prefix + fused + suffix) for suffix in (".weight", ".trellis", ".weight_packed")):
            layer[fused] = self.linear(prefix + fused, k, sum(sizes.values()))
            return
        parts = [self.linear(prefix + name, k, m) for name, m in sizes.items()]
        # Preserve file-backed spans and avoid duplicating already-packed weights.
        combined = None if self.mapped or self.packed else _fuse_rows(parts)
        if combined is None:
            layer.update(zip(sizes, parts))
        else:
            layer[fused] = combined


def _lookup_token_embedding(target: Any, token_id: int) -> mx.array:
    """Resolve `[1, 1, H]` BF16 embedding for `token_id` across HotEmbedTable, Qwen4 embed, or nn.Embedding."""
    if target is None:
        raise ValueError("DFlash2Runner requires mask token embedding or target model")
    emb = getattr(target, "embed", None) or getattr(target, "embed_tokens", None)
    if emb is None and hasattr(target, "model"):
        emb = getattr(target.model, "embed_tokens", None)
    if emb is None:
        raise ValueError("Target model exposes no embed / embed_tokens table")
    if hasattr(emb, "lookup_mlx"):
        out = emb.lookup_mlx(np.array([[int(token_id)]], dtype=np.int64))
        return out.astype(mx.bfloat16)
    if hasattr(emb, "_gpu_dense") and getattr(emb, "_gpu_dense") is not None and hasattr(emb, "lookup_gpu"):
        return emb.lookup_gpu(mx.array([[int(token_id)]], dtype=mx.int32)).astype(mx.bfloat16)
    if hasattr(emb, "lookup_np"):
        return emb.lookup_np(np.array([[int(token_id)]], dtype=np.int64)).astype(mx.bfloat16)
    return emb(mx.array([[int(token_id)]], dtype=mx.int32)).astype(mx.bfloat16)


_U32 = ct.c_uint32
_VP = ct.c_void_p


class _DFTensor(ct.Structure):
    _fields_ = [("data", LamqPtrView), ("is_file_backed", ct.c_uint64)]


class _DFLinear(ct.Structure):
    _fields_ = [(k, _U32) for k in ("kind", "M", "K", "flags")] + [("w", _DFTensor * 6)]


class _DFLayer(ct.Structure):
    _fields_ = [(k, _DFTensor) for k in ("input_ln", "post_ln", "q_norm", "k_norm", "att_base", "mlp_base")] + [
        (k, _DFLinear) for k in ("qkv", "kv", "q", "k", "v", "o", "gate_up", "gate", "up",
                                "down", "att_conv", "mlp_conv")
    ]


class _DFModel(ct.Structure):
    _fields_ = [
        *((k, _U32) for k in ("H", "Q", "KV", "D", "I", "layers", "window", "causal", "conv_group",
                               "rank", "top_k", "vocab", "shortlist", "max_block")),
        *((k, ct.c_float) for k in ("eps", "theta", "out_mult", "softcap")),
        *((k, _DFTensor) for k in ("hidden_norm", "norm", "mask", "ids")),
        *((k, _DFLinear) for k in ("fc", "selector", "pred", "succ", "head", "shortlist_head")),
        ("layer", ct.POINTER(_DFLayer)),
    ]


class _DFArgs(ct.Structure):
    _fields_ = [
        *((k, _U32) for k in ("seen", "cap", "ring_cap", "rope_delta", "block", "anchor_id",
                               "n_keep", "target_start_pos")),
        ("k", ct.POINTER(LamqPtrView)), ("v", ct.POINTER(LamqPtrView)),
        ("aux_hidden", LamqPtrView), ("anchor_emb", LamqPtrView), ("hidden_out", LamqPtrView),
        ("tap_mtl_buf", _VP), ("tap_offset", ct.c_uint64), ("embed_mtl_buf", _VP), ("embed_offset", ct.c_uint64),
        ("encode_rollback_fn", _VP), ("target_eng", _VP), ("target_cache_desc", _VP),
        ("cand_ids_out", _VP), ("scores_out", _VP),
        ("compact_target_kv", _U32), ("target_num_layers", _U32),
        ("target_n_kv_heads", _U32), ("target_head_dim", _U32), ("target_swa_mask", ct.c_uint64),
        ("tap_rows", _U32 * 16),
        ("vocab_tier", _U32), ("extra_count", _U32), ("extra_ids", _VP),
        ("tree_cfg", _VP), ("tree_out", _VP),
    ]


@lru_cache(maxsize=1)
def _df2_native_lib() -> ct.CDLL | None:
    # Compile by path. Importing this common primitive must not import any model package.
    native = NATIVE_METAL_DIR.parent.parent / "glimmer" / "native"
    path = compile_objc_dylib(
        "glimmer_df2",
        [NATIVE_METAL_DIR / "lamq_metal_core.mm", native / "glimmer_dflash2_metal.mm"],
        headers=[NATIVE_METAL_DIR / "lamq_metal_core.h", native / "glimmer_dflash2_metal.h",
                 native / "glimmer_metal.h"],
        include_dirs=[NATIVE_METAL_DIR],
    )
    if path is None:
        return None
    lib = ct.CDLL(str(path))
    bindings = {
        "glimmer_df2_create": ([_VP, ct.POINTER(_DFModel), ct.c_char_p, ct.c_size_t], _VP),
        "glimmer_df2_destroy": ([_VP, ct.c_int], None),
        "glimmer_df2_fit_tree": ([_VP, _U32, _VP, _VP, _VP], None),
        "glimmer_df2_last_gpu_ms": ([_VP], ct.c_double),
        "lamq_metal_compile_source": ([_VP, ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_size_t], ct.c_int),
        "lamq_metal_supports_metal4": ([_VP], ct.c_int),
        "lamq_metal_save_archive": ([_VP], ct.c_int),
    }
    for entry in ("append_kv", "forward_block", "propose", "sync_propose"):
        bindings["glimmer_df2_" + entry] = ([_VP, ct.POINTER(_DFArgs)], ct.c_int)
    for name, (args, result) in bindings.items():
        if not hasattr(lib, name):
            return None
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def _engine_ptr(engine: Any, name: str) -> int:
    val = getattr(engine, name, None)
    if callable(val):
        val = val()
    return int(getattr(val, "value", val) or 0)


def _engine_buffer(engine: Any, name: str, n_taps: int = 0) -> tuple[int, int, int]:
    fn = getattr(engine, name, None)
    if not callable(fn):
        return 0, 0, 0
    params = inspect.signature(fn).parameters if n_taps else {}
    if "n_taps" in params and params["n_taps"].kind == inspect.Parameter.KEYWORD_ONLY:
        info = fn(n_taps=n_taps)
    else:
        info = fn(n_taps) if params else fn()
    if not info:
        return 0, 0, 0
    ptr, offset, size = info
    return int(getattr(ptr, "value", ptr) or 0), int(offset), int(size)


def _head_parts(head: Any) -> tuple[int, int, tuple[Any, ...]] | None:
    """Describe an untied or tied target head without importing its model package."""
    mode = getattr(head, "mode", None)
    if mode in ("cert4p1", "cert5p1"):
        cert = getattr(head, "cert5p1", None)
        hi = cert.hi5_u32 if cert is not None else head.hi_codes
        lo = cert.lo1_u32 if cert is not None else head.lo1_u32
        sc = cert.scales if cert is not None else head.scales
        bi = getattr(head, "biases", None)
        book = getattr(head, "book", None)
        signs = getattr(head, "signs", None)
        if signs is None:
            signs = getattr(head, "s_in", None)
        if bi is not None:
            if getattr(head, "group_size", 64) != 64:
                return None
            flags = 1 | (2 if sc.dtype == mx.float16 else 0)
            dtype = mx.float16 if flags & 2 else mx.bfloat16
            sc, bi = sc.astype(dtype), bi.astype(dtype)
            book = signs = None
        elif book is not None:
            flags = (8 if signs is not None else 0) | (16 if getattr(head, "use_fwht128", False) else 0)
            sc, book = sc.astype(mx.float16), book.astype(mx.float16)
            if signs is not None:
                signs = signs.astype(mx.float32)
        else:
            return None
        return 104 if mode == "cert4p1" else 105, flags, (hi.view(mx.uint32), lo.view(mx.uint32),
                                                          sc, bi, book, signs)
    w = getattr(head, "weight", getattr(head, "wq", None))
    if w is None or w.ndim != 2:
        return None
    if mode == "zp16":
        return 17, 0, (w, head.zp.packed_sb, head.zp.zp_lut)
    if w.dtype == mx.uint32:
        sc = getattr(head, "scales", getattr(head, "sc", None))
        bi = getattr(head, "biases", getattr(head, "bi", None))
        bits = int(getattr(head, "bits", 0))
        if (sc is None or bi is None or bits not in (4, 6, 8)
                or getattr(head, "group_size", 64) != 64 or sc.dtype not in (mx.float16, mx.bfloat16)):
            return None
        return bits, int(sc.dtype == mx.float16), (w, sc, bi.astype(sc.dtype))
    if mode in (None, "bf16") and w.dtype == mx.bfloat16:
        return 16, 0, (w,)
    return None


def _vocab_tail(vocab_tier: int, extra_oov_ids: Sequence[int] | None, vocab: int) -> np.ndarray | None:
    if vocab_tier not in (0, 1):
        raise ValueError("Expected vocabulary tier 0 or 1")
    if vocab_tier or extra_oov_ids is None or not len(extra_oov_ids):
        return None
    ids = np.ascontiguousarray(extra_oov_ids, dtype=np.int32)
    if ids.ndim != 1 or ids.size > 512 or ids.min() < 0 or ids.max() >= vocab:
        raise ValueError("Expected at most 512 extra vocabulary IDs")
    return ids


class GlimmerDFlash2NativeBridge:
    """Borrow a target Metal context or bind the standalone common context."""

    def __init__(self, target: Any = None, *, target_engine: Any = None,
                 pack_nax_tiles: bool | None = None, pack_shortlist_head: bool | None = None) -> None:
        self.target = target
        self.engine = target_engine
        self.pack_nax_tiles = pack_nax_tiles
        self.pack_shortlist_head = pack_shortlist_head
        self._ctx = 0
        self._native = None
        self._lib = None
        self._pins: list[Any] = []
        self._file_ranges: list[tuple[int, int]] = []
        self._views_key = None
        self._views = None
        self.file_backed_bytes = 0
        self._shared = False
        self._rollback = None

    def _tensor(self, arr: mx.array | np.ndarray | None) -> _DFTensor:
        if arr is None:
            return _DFTensor()
        if isinstance(arr, np.ndarray):
            view = LamqPtrView(arr.ctypes.data, arr.nbytes)
            mapped = True
        else:
            arr = mx.contiguous(arr)
            mx.eval(arr)
            view = mx_ptr_view(arr)
            mapped = any(lo <= view.ptr and view.ptr + view.nbytes <= hi for lo, hi in self._file_ranges)
        self._pins.append(arr)
        if mapped:
            self.file_backed_bytes += view.nbytes
        return _DFTensor(view, mapped)

    def _linear(self, desc: _Linear) -> _DFLinear:
        arrays = _linear_arrays(desc)
        w = arrays[0]
        if isinstance(desc, _NaxQ4):
            tiles, groups, _ = desc.scales.shape
            m, k = tiles * 32, groups * 64
            kind = 17 if desc.scales.dtype == mx.uint16 else 4
            flags = 4 | int(desc.scales.dtype == mx.float16)
        elif isinstance(desc, _STQLinear):
            flags = int(desc.suh.dtype == mx.float32) | (2 * int(desc.svh.dtype == mx.float32))
            kind, m, k = desc.n, desc.dout, desc.din
        else:
            m = w.shape[0]
            if len(desc) == 1:
                kind, k, flags = 16, w.shape[1], 0
            elif len(desc) == 2:
                kind, k, flags = 17, w.shape[1] * 8, 0
            else:
                kind, k, flags = desc[3], desc[1].shape[1] * 64, int(desc[1].dtype == mx.float16)
        return _DFLinear(kind, m, k, flags, (_DFTensor * 6)(*(self._tensor(a) for a in arrays)))

    def _table(self, sel: DFlash2MarkovSelector, side: str) -> _DFLinear:
        if not sel.is_gpu:
            arr = getattr(sel, f"_{side}_mmap")._arr
            return _DFLinear(16, sel.vocab_size, sel.selector_rank, 0, (_DFTensor * 6)(self._tensor(arr)))
        return self._linear(getattr(sel, f"_{side}_q") or (getattr(sel, f"_{side}_gpu"),))

    def _shortlist_head(self, sl: DraftShortlist, h: int, kind: int, flags: int,
                        arrays: tuple[Any, ...], tile: bool) -> _DFLinear:
        n = sl.shortlist_size
        if kind == 105 and flags & 1 and n % 64 == 0 and tile:
            # The Metal bind pass gathers both bitplanes directly into register order.
            packed = mx.zeros((n // 32, h // 64, 13, 32), dtype=mx.uint32)
            return _DFLinear(kind, n, h, flags | 64, (_DFTensor * 6)(self._tensor(packed)))

        # Gather row metadata, but never index shared LUTs or signs.
        rows = {17: 2, 104: 4, 105: 4}.get(kind, len(arrays))
        selected = tuple(sl.slice_head_weights(a) if i < rows and a is not None else a
                         for i, a in enumerate(arrays))
        if kind in (104, 105) and flags & 1 and n % 64 == 0:
            # Stream one contiguous 64-row tile per group, without changing bitplanes.
            planes = (self._tensor(a.reshape(n // 64, 64, h // 64, -1).transpose(0, 2, 1, 3))
                      for a in selected[:4])
            return _DFLinear(kind, n, h, flags | 32, (_DFTensor * 6)(*planes))
        if tile and kind in (4, 17):
            w, sc, bi = selected
            desc = (w, ZP16Scales(sc, bi)) if kind == 17 else (w, sc, bi, 4)
            return self._linear(_NaxQ4.pack(desc))
        return _DFLinear(kind, n, h, flags, (_DFTensor * 6)(*(self._tensor(a) for a in selected)))

    def _describe(self, runner: DFlash2Runner, head_parts: tuple[int, int, tuple[Any, ...]]) -> _DFModel:
        c, sel, sl = runner.config, runner.selector, runner.shortlist
        n = sl.shortlist_size if sl is not None else c.vocab_size
        ids = None if sl is None or sl.is_contiguous_prefix else sl.token_ids
        if ids is not None:
            if (ids.size != n or int(mx.min(ids).item()) < 0 or int(mx.max(ids).item()) >= c.vocab_size):
                raise ValueError("Invalid shortlist IDs")
            ids = ids.astype(mx.int32)
        self.top_k = min(c.selector_top_k, n)
        tile = self.pack_nax_tiles if self.pack_nax_tiles is not None else runner.pack_nax_tiles
        if tile is None:
            tile = sel.codebook_bits != 0
        if tile:
            runner.fc = _NaxQ4.pack(runner.fc)
        model = _DFModel(
            c.hidden_size, c.num_heads, c.num_kv_heads, c.head_dim, c.intermediate_size, c.num_layers,
            c.sliding_window, c.is_causal, c.conv_group_size if c.conv_kernel_size else 0, c.selector_rank,
            self.top_k, c.vocab_size, n, c.block_size, c.rms_norm_eps, c.rope_theta,
            c.effective_output_multiplier, c.effective_softcap or 0.0,
            self._tensor(runner.hidden_norm), self._tensor(runner.norm), self._tensor(runner._mask_emb),
            self._tensor(ids), self._linear(runner.fc), self._linear(sel._projection),
            self._table(sel, "pred"), self._table(sel, "succ"),
        )
        kind, flags, arrays = head_parts
        # Keep the full head for bursts and the dynamic tail.
        model.head = _DFLinear(kind, c.vocab_size, c.hidden_size, flags,
                               (_DFTensor * 6)(*(self._tensor(a) for a in arrays)))
        compact = self.pack_shortlist_head
        if compact is None:
            compact = runner.pack_shortlist_head
        if compact is None:
            compact = sel.is_gpu and n <= 65536 and apple_silicon_memory_bytes() >= (20 << 30)
        if compact and sl is not None and n < c.vocab_size:
            model.shortlist_head = self._shortlist_head(sl, c.hidden_size, kind, flags, arrays, tile)
        layers = (_DFLayer * c.num_layers)()
        for layer, blk in zip(layers, runner.layers):
            layer.input_ln = self._tensor(blk["input_layernorm"])
            layer.post_ln = self._tensor(blk["post_attention_layernorm"])
            layer.q_norm = self._tensor(blk["q_norm"])
            layer.k_norm = self._tensor(blk["k_norm"])
            layer.att_base = self._tensor(blk.get("att_conv_base"))
            layer.mlp_base = self._tensor(blk.get("mlp_conv_base"))
            for key, desc in blk.items():
                if key.endswith("_proj"):
                    if tile:
                        desc = blk[key] = _NaxQ4.pack(desc)
                    setattr(layer, key.removesuffix("_proj"), self._linear(desc))
        model.layer = layers
        return model

    def bind_dflash2(self, runner: DFlash2Runner) -> bool:
        if not native_metal_enabled():
            return False
        c = runner.config
        if (c.head_dim % 32 or c.head_dim > 256 or c.block_size > 16 or c.conv_kernel_size not in (0, 2)
                or not 0 < c.selector_top_k <= 32 or runner._mask_emb is None):
            return False
        if self.target is None:
            self.target = runner._target
        if self.engine is None:
            self.engine = getattr(self.target, "native_engine", None)
        head = getattr(self.target, "lm_head", None)
        if head is None:
            head = getattr(self.target, "embed_tokens", None)
        parts = _head_parts(head)
        if parts is None or (parts[0] != 16 and c.hidden_size % 64):
            return False
        self._lib = lib = _df2_native_lib()
        if lib is None:
            return False
        ctx = _engine_ptr(self.engine, "metal_ctx_ptr")
        self._shared = bool(ctx)
        if not ctx:
            common = get_common_metal_ctx()
            if common is None:
                return False
            _, ctx = common
        if not lib.lamq_metal_supports_metal4(ctx):
            return False
        self._ctx = ctx
        self.config = c
        self._file_ranges = runner._file_ranges
        if self._shared:
            engine_lib = getattr(self.engine, "_lib", None)
            if hasattr(engine_lib, "glimmer_engine_encode_rollback"):
                self._rollback = ct.cast(engine_lib.glimmer_engine_encode_rollback, _VP)
        error = ct.create_string_buffer(4096)
        shaders = ["dflash2"]
        if (isinstance(runner.fc, _STQLinear) or isinstance(runner.selector._projection, _STQLinear)
                or any(isinstance(x, _STQLinear) for layer in runner.layers for x in layer.values())):
            shaders.append("stq")
        for tag in shaders:
            src = (NATIVE_METAL_DIR / f"lamq_{tag}_kernels.metal").read_bytes()
            rc = lib.lamq_metal_compile_source(ctx, tag.encode(), src, error, len(error))
            if rc:
                raise RuntimeError(f"Metal {tag} compilation failed: {error.value.decode('utf8', 'replace')}")
        model = self._describe(runner, parts)
        self._native = lib.glimmer_df2_create(ctx, ct.byref(model), error, len(error))
        if not self._native:
            self._pins.clear()
            raise RuntimeError(f"Cannot bind DFlash-2: {error.value.decode('utf8', 'replace')}")
        lib.lamq_metal_save_archive(ctx)
        return True

    def _alive(self) -> bool:
        if not self._shared:
            return True
        try:
            return self._ctx == _engine_ptr(self.engine, "metal_ctx_ptr")
        except (RuntimeError, ValueError):
            return False

    @property
    def last_gpu_ms(self) -> float:
        return float(self._lib.glimmer_df2_last_gpu_ms(self._native)) if self._native else 0.0

    @property
    def can_rollback(self) -> bool:
        return bool(self._rollback and _engine_ptr(self.engine, "cache_desc_ptr"))

    @property
    def can_compact_target_kv(self) -> bool:
        layers = getattr(self.engine, "layer_is_sliding", ())
        return (self.can_rollback and 0 < len(layers) <= 64
                and 4 * 16 * sum(layers) * self.engine.num_kv_heads * self.engine.head_dim <= 1 << 20)

    @property
    def can_read_taps(self) -> bool:
        return self._shared and callable(getattr(self.engine, "tap_buffer_info", None))

    def unbind_dflash2(self) -> None:
        if self._native:
            self._lib.glimmer_df2_destroy(self._native, self._alive())
            self._native = None
        self._pins.clear()
        self._views = self._views_key = None
        self.file_backed_bytes = 0

    def __del__(self) -> None:
        self.unbind_dflash2()

    def _args(self, cache: DFlash2Cache, seen: int, n_keep: int = 0) -> _DFArgs:
        if not self._native or not self._alive():
            raise RuntimeError("DFlash-2 target context has been released")
        if seen < cache.seen or not 0 <= n_keep <= 16:
            raise ValueError("Invalid draft append interval")
        cache.ensure_capacity(seen + n_keep, batch_size=1)
        if (cache.n_layers, cache.n_kv_heads, cache.head_dim, cache.window) != (
            self.config.num_layers, self.config.num_kv_heads, self.config.head_dim, self.config.sliding_window
        ):
            raise ValueError("DFlash-2 cache does not match the bound model")
        key = cache._cache_uid, cache._alloc_gen
        if not cache._native_owned or key != self._views_key:
            mx.eval(*cache.pending_arrays())
            view_array = LamqPtrView * cache.n_layers
            self._views = tuple(view_array(*(mx_ptr_view(a) for a in bufs)) for bufs in (cache.k, cache.v))
            self._views_key = key
            cache._native_owned = True
        a = _DFArgs(seen, cache.cap, cache.ring_cap, cache.rope_delta, 0, 0, n_keep, seen)
        a.k, a.v = self._views
        return a

    @staticmethod
    def _input(a: _DFArgs, name: str, arr: mx.array, count: int) -> None:
        if arr.size != count:
            raise ValueError(f"Unexpected {name} shape: {arr.shape}")
        pinned = mx.contiguous(arr.astype(mx.bfloat16))
        mx.eval(pinned)
        setattr(a, name, mx_ptr_view(pinned))
        setattr(a, "_" + name, pinned)

    def _aux(self, a: _DFArgs, aux: mx.array | None, tap_indices: Sequence[int] | None) -> None:
        rows = a.n_keep
        if tap_indices is not None:
            if (aux is not None or not rows or len(tap_indices) != rows or tap_indices[0] != 0
                    or tap_indices[-1] >= 16 or any(i >= j for i, j in zip(tap_indices, tap_indices[1:]))):
                raise ValueError("Expected an increasing path from GPU tap row zero")
            a.tap_rows[:rows] = tap_indices
            rows = tap_indices[-1] + 1
        count = rows * len(self.config.target_layer_ids) * self.config.hidden_size
        if aux is not None:
            self._input(a, "aux_hidden", aux, count)
            return
        ptr, offset, size = _engine_buffer(self.engine, "tap_buffer_info", len(self.config.target_layer_ids))
        if not self.can_read_taps or not ptr or size < 2 * count:
            raise RuntimeError("Missing or truncated target tap buffer")
        a.tap_mtl_buf, a.tap_offset = ptr, offset

    def _anchor(self, a: _DFArgs, token: int, emb: mx.array | None, block: int) -> None:
        if not 0 <= token < self.config.vocab_size or not 1 <= block <= self.config.block_size:
            raise ValueError("Invalid DFlash-2 anchor or block size")
        a.anchor_id, a.block = token, block
        if emb is None and self._shared:
            ptr, offset, size = _engine_buffer(self.engine, "embed_buffer_info")
            if ptr and size >= 2 * self.config.hidden_size * self.config.vocab_size:
                a.embed_mtl_buf, a.embed_offset = ptr, offset
                return
        if emb is None:
            emb = _lookup_token_embedding(self.target, token)
        self._input(a, "anchor_emb", emb, self.config.hidden_size)

    def _run(self, name: str, a: _DFArgs) -> None:
        rc = getattr(self._lib, "glimmer_df2_" + name)(self._native, ct.byref(a))
        if rc:
            raise RuntimeError(f"glimmer_df2_{name} failed (rc={rc})")

    def _target_rollback(self, a: _DFArgs, target_cache: Any) -> None:
        if not self.can_rollback:
            raise RuntimeError("Target engine cannot encode rollback")
        a.target_eng = _engine_ptr(self.engine, "handle") or _engine_ptr(self.engine, "_eng")
        a.target_cache_desc = _engine_ptr(self.engine, "cache_desc_ptr")
        a.encode_rollback_fn = self._rollback
        if a.tap_rows[a.n_keep - 1] >= a.n_keep:
            if not self.can_compact_target_kv:
                raise RuntimeError("Target engine cannot compact the winning path")
            key = (id(target_cache), target_cache.alloc_gen)
            if (getattr(self.engine, "_bound_cache_key", key) != key
                    or target_cache.offset <= a.target_start_pos + a.tap_rows[a.n_keep - 1]):
                raise ValueError("Winning path does not match the bound target cache")
            a.compact_target_kv = 1
            a.target_num_layers = self.engine.num_layers
            a.target_n_kv_heads = self.engine.num_kv_heads
            a.target_head_dim = self.engine.head_dim
            a.target_swa_mask = sum(1 << i for i, swa in enumerate(self.engine.layer_is_sliding) if swa)

    def df2_append_kv(
        self, aux_hidden: mx.array | None, kv_cache: DFlash2Cache, start_pos: int, *,
        n_keep: int | None = None, tap_indices: Sequence[int] | None = None,
        target_cache: Any = None,
    ) -> None:
        if aux_hidden is None and n_keep is None:
            raise ValueError("GPU tap append requires n_keep")
        n = int(aux_hidden.shape[1]) if n_keep is None else int(n_keep)
        a = self._args(kv_cache, start_pos, n)
        self._aux(a, aux_hidden, tap_indices)
        if target_cache is not None:
            self._target_rollback(a, target_cache)
        self._run("append_kv", a)
        kv_cache.seen = start_pos + n
        if target_cache is not None:
            target_cache.offset = start_pos + n

    def df2_forward_block(self, anchor_emb: mx.array, kv_cache: DFlash2Cache, block_size: int) -> mx.array:
        a = self._args(kv_cache, kv_cache.seen)
        self._anchor(a, 0, anchor_emb, block_size)
        out = mx.zeros((1, block_size, self.config.hidden_size), dtype=mx.bfloat16)
        mx.eval(out)
        a.hidden_out = mx_ptr_view(out)
        self._run("forward_block", a)
        return out

    def _score(self, name: str, a: _DFArgs, vocab_tier: int, extra_oov_ids: Sequence[int] | None,
               tree_io: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
        tail = _vocab_tail(vocab_tier, extra_oov_ids, self.config.vocab_size)
        a.vocab_tier = vocab_tier
        if tail is not None:
            a.extra_ids, a.extra_count = tail.ctypes.data, tail.size
        if tree_io is not None:
            cfg, out = tree_io
            if (cfg.dtype != np.uint32 or out.dtype != np.float32 or cfg.size != 128 or out.size != 128
                    or not cfg.flags.c_contiguous or not out.flags.c_contiguous or not out.flags.writeable):
                raise ValueError("Invalid DFlash-2 tree buffers")
            a.tree_cfg, a.tree_out = cfg.ctypes.data, out.ctypes.data
        ids = np.empty((a.block - 1, self.top_k), dtype=np.int32)
        scores = np.empty((*ids.shape, self.top_k), dtype=np.float32)
        a.cand_ids_out = ids.ctypes.data
        a.scores_out = scores.ctypes.data
        self._run(name, a)
        return ids, scores

    def df2_propose(self, anchor_id: int, anchor_emb: mx.array | None, kv_cache: DFlash2Cache,
                    block_size: int, *, vocab_tier: int = 0, extra_oov_ids: Sequence[int] | None = None,
                    tree_io: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
        a = self._args(kv_cache, kv_cache.seen)
        self._anchor(a, anchor_id, anchor_emb, block_size)
        return self._score("propose", a, vocab_tier, extra_oov_ids, tree_io)

    def df2_sync_propose(
        self, target_cache: Any, kv_cache: DFlash2Cache, anchor_id: int, block_size: int, *,
        vocab_tier: int = 0, extra_oov_ids: Sequence[int] | None = None,
        tree_io: tuple[np.ndarray, np.ndarray] | None = None,
        do_rollback: bool = False, n_keep: int, start_pos: int, aux_hidden: mx.array | None = None,
        anchor_emb: mx.array | None = None, tap_indices: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        a = self._args(kv_cache, start_pos, n_keep)
        self._aux(a, aux_hidden, tap_indices)
        self._anchor(a, anchor_id, anchor_emb, block_size)
        if do_rollback:
            self._target_rollback(a, target_cache)
        result = self._score("sync_propose", a, vocab_tier, extra_oov_ids, tree_io)
        kv_cache.seen = start_pos + n_keep
        if do_rollback:
            target_cache.offset = start_pos + n_keep
        return result


class DFlash2Runner:
    """Parameterized MLX DFlash-2 parallel block-diffusion drafter with native Metal 4 hook."""

    is_dflash2 = True

    def __init__(
        self,
        config: DFlash2Config,
        weights: dict[str, mx.array],
        *,
        linear_bits: int = 6,
        codebook_bits: int | None = None,
        safetensors_path: Path | None = None,
        target: Any = None,
        mask_emb: mx.array | None = None,
        shortlist: DraftShortlist | None = None,
        native_hook: DFlash2NativeHook | None = None,
        adaptive_verify: bool = True,
        cost_profile_ms: np.ndarray | Sequence[float] | None = None,
        use_native_metal: bool = True,
        pack_nax_tiles: bool | None = None,
        pack_shortlist_head: bool | None = None,
        _mappings: Sequence[np.ndarray] = (),
    ) -> None:
        if linear_bits not in (3, 4, 6, 8, 16):
            raise ValueError(f"linear_bits must be 3, 4, 6, 8, or 16, got {linear_bits}")
        self.config = config
        self.bits = int(linear_bits)
        self._prefix_identity = uuid4().hex
        self.adaptive_verify = bool(adaptive_verify)
        if cost_profile_ms is None and (config.hidden_size == 6656 or not config.is_causal):
            cost_profile_ms = GLIMMER_CYCLE_COST_MS[1:]
        self.cost_profile_ms = None if cost_profile_ms is None else np.asarray(cost_profile_ms, dtype=np.float64)
        self.shortlist = shortlist
        self.scale = config.head_dim**-0.5
        self.use_native_metal = bool(use_native_metal)
        self.pack_nax_tiles = pack_nax_tiles
        self.pack_shortlist_head = pack_shortlist_head
        self._mappings = tuple(_mappings)
        self._file_ranges = [(a.ctypes.data, a.ctypes.data + a.nbytes) for a in self._mappings]
        loader = _DraftWeights(weights, self.bits, mapped=bool(self._mappings))
        h, q, kv, inter = config.hidden_size, config.q_size, config.kv_size, config.intermediate_size
        self.fc = loader.linear("fc", h * len(config.target_layer_ids), h)
        self.hidden_norm = loader.dense("hidden_norm.weight")
        self.norm = loader.dense("norm.weight")
        to_eval = [self.hidden_norm, self.norm, *_linear_arrays(self.fc)]
        self.layers: list[dict[str, Any]] = []
        for i in range(config.num_layers):
            lp = f"layers.{i}"
            attn, mlp = lp + ".self_attn.", lp + ".mlp."
            blk: dict[str, Any] = {
                "input_layernorm": loader.dense(f"{lp}.input_layernorm.weight"),
                "post_attention_layernorm": loader.dense(f"{lp}.post_attention_layernorm.weight"),
                "q_norm": loader.dense(attn + "q_norm.weight"),
                "k_norm": loader.dense(attn + "k_norm.weight"),
                "o_proj": loader.linear(attn + "o_proj", q, h),
                "down_proj": loader.linear(mlp + "down_proj", inter, h),
            }
            loader.group(blk, attn, "qkv_proj", {"q_proj": q, "k_proj": kv, "v_proj": kv}, h)
            if "qkv_proj" in blk:
                blk["kv_proj"] = _slice_linear_rows(blk["qkv_proj"], q, q + 2 * kv)
            loader.group(blk, mlp, "gate_up_proj", {"gate_proj": inter, "up_proj": inter}, h)
            if config.conv_kernel_size:
                size = 2 * config.conv_kernel_size * config.conv_num_groups
                for label, name in (("att", "attention"), ("mlp", "mlp")):
                    prefix = f"{lp}.{name}_conv."
                    blk[label + "_conv_base"] = loader.dense(prefix + "base_kernel")
                    blk[label + "_conv_proj"] = loader.linear(prefix + "kernel_projection", h, size)
            for value in blk.values():
                to_eval.extend((value,) if isinstance(value, mx.array) else _linear_arrays(value))
            self.layers.append(blk)

        sel_hidden_proj = loader.linear("candidate_selector.hidden_projection", h, config.selector_rank,
                                        quantise=False)

        def codebook_key(side: str) -> str:
            name = f"candidate_selector.{side}_codebook"
            return loader.key(name if loader.has(name) else name + ".weight")

        pred_key, succ_key = codebook_key("predecessor"), codebook_key("successor")
        if any(weights[k].shape != (config.vocab_size, config.selector_rank) for k in (pred_key, succ_key)):
            raise ValueError("Codebook shape does not match the draft vocabulary and selector rank")
        if safetensors_path is not None and codebook_bits == 0:
            self.selector = DFlash2MarkovSelector.from_safetensors(
                safetensors_path, hidden_proj=sel_hidden_proj, pred_key=pred_key, succ_key=succ_key,
                codebook_bits=0, top_k=config.selector_top_k,
                _mapping=self._mappings[0] if self._mappings else None,
            )
        else:
            self.selector = DFlash2MarkovSelector(
                sel_hidden_proj, pred_codebook=weights[pred_key], succ_codebook=weights[succ_key],
                codebook_bits=codebook_bits, top_k=config.selector_top_k,
            )
        mx.eval(*to_eval)
        self._target = target
        self._mask_emb: mx.array | None = None
        if mask_emb is not None:
            m = mask_emb.astype(mx.bfloat16)
            if m.ndim == 1:
                m = m.reshape(1, 1, config.hidden_size)
            elif m.ndim == 2:
                m = m.reshape(1, m.shape[0], config.hidden_size)
            self._mask_emb = m
            mx.eval(self._mask_emb)
        elif target is not None:
            self._mask_emb = _lookup_token_embedding(target, config.mask_token_id)
            mx.eval(self._mask_emb)

        self._native_hook: DFlash2NativeHook | None = None
        self._native_bound = False
        if native_hook is not None:
            self.attach_native_hook(native_hook)
        elif self.use_native_metal and target is not None:
            self.attach_native_metal(target)

    @classmethod
    def from_pretrained(
        cls,
        drafter_dir: str | Path,
        *,
        target: Any = None,
        linear_bits: int = 6,
        codebook_bits: int | None = None,
        shortlist: DraftShortlist | None = None,
        native_hook: DFlash2NativeHook | None = None,
        config_overrides: dict[str, Any] | None = None,
        mmap_weights: bool = False,
        use_native_metal: bool = True,
        **kwargs: Any,
    ) -> DFlash2Runner:
        """Load a DFlash-2 drafter directory (`config.json` + `.safetensors`)."""
        p = Path(drafter_dir)
        raw_cfg = json.loads((p / "config.json").read_text())
        if config_overrides:
            raw_cfg = dict(raw_cfg)
            raw_cfg.update(config_overrides)
        cfg = DFlash2Config.from_dict(raw_cfg)
        mappings: list[np.ndarray] = []
        weights, st_path = _load_safetensors_weights(p, mappings if mmap_weights else None)
        if shortlist is None:
            sl_path = p / "shortlist.safetensors"
            if sl_path.is_file():
                sl_tensors = mx.load(str(sl_path))
                sl_ids = sl_tensors.get("shortlist_ids")
                if sl_ids is not None:
                    sl_np = np.asarray(sl_ids, dtype=np.int32).reshape(-1)
                    if sl_np.size > 0:
                        is_prefix = bool(
                            sl_np.size <= cfg.vocab_size
                            and np.array_equal(sl_np, np.arange(sl_np.size, dtype=np.int32))
                        )
                        shortlist = DraftShortlist(
                            token_ids=mx.array(sl_np, dtype=mx.int32),
                            bucket_offsets=(0, int(sl_np.size)),
                            bucket_counts=(int(sl_np.size),),
                            vocab_size=cfg.vocab_size,
                            shortlist_size=int(sl_np.size),
                            is_contiguous_prefix=is_prefix,
                        )
        runner = cls(
            cfg,
            weights,
            linear_bits=linear_bits,
            codebook_bits=codebook_bits,
            safetensors_path=st_path,
            target=target,
            shortlist=shortlist,
            native_hook=native_hook,
            use_native_metal=use_native_metal,
            _mappings=mappings,
            **kwargs,
        )
        # Stable across loads of the same checkpoint, invalidated by replacement or repacking.
        paths = [st_path] if st_path else sorted(p.glob("*.safetensors"))
        identity = (cfg, linear_bits, bool(mappings),
                    [(str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns) for f in paths])
        runner._prefix_identity = hashlib.sha256(repr(identity).encode()).hexdigest()
        return runner

    def attach_native_metal(self, target: Any) -> bool:
        if not self.use_native_metal or not native_metal_enabled():
            return False
        if self._target is None:
            self._target = target
        if self._mask_emb is None:
            self._mask_emb = _lookup_token_embedding(target, self.config.mask_token_id)
        return self.attach_native_hook(GlimmerDFlash2NativeBridge(target))

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.config.target_layer_ids

    @property
    def block_size(self) -> int:
        return self.config.block_size

    @property
    def default_draft_steps(self) -> int:
        return self.config.default_draft_steps

    def attach_native_hook(self, hook: DFlash2NativeHook | None) -> bool:
        """Bind an optional native Metal 4 DFlash-2 backend; returns True if active."""
        if self._native_hook is not None and self._native_bound:
            try:
                self._native_hook.unbind_dflash2()
            except Exception:
                pass
        self._native_hook = None
        self._native_bound = False
        if hook is None:
            return False
        if hook.bind_dflash2(self):
            self._native_hook = hook
            self._native_bound = True
            return True
        return False

    def close(self) -> None:
        if self._native_hook is not None and self._native_bound:
            try:
                self._native_hook.unbind_dflash2()
            except Exception:
                pass
        self._native_hook = None
        self._native_bound = False
        self.selector.close()

    def make_cache(self, max_seq: int = 2048) -> DFlash2Cache:
        return DFlash2Cache(
            self.config.num_layers,
            self.config.num_kv_heads,
            self.config.head_dim,
            window=self.config.sliding_window,
            max_seq=max_seq,
            rollback_slack=max(_DEFAULT_ROLLBACK_SLACK, self.config.block_size * 2),
        )

    def project_target_hidden(self, aux_hidden: mx.array) -> mx.array:
        """Project concatenated target-layer features `[B, T, len(taps)*H]` -> `[B, T, H]`."""
        proj = _apply_linear(aux_hidden, self.fc)
        return mx.fast.rms_norm(proj, self.hidden_norm, self.config.rms_norm_eps)

    def append_target_hidden(
        self,
        aux_hidden: mx.array,
        kv_cache: DFlash2Cache,
        *,
        start_pos: int | None = None,
    ) -> None:
        """Project committed target aux hidden states and write K/V into the sliding-window ring."""
        b, t, _ = aux_hidden.shape
        if t <= 0:
            return
        pos0 = kv_cache.seen if start_pos is None else int(start_pos)
        if pos0 < kv_cache.seen:
            raise ValueError("Draft append overlaps committed target taps")
        end_pos = pos0 + t
        if t > kv_cache.ring_cap:
            drop = t - kv_cache.ring_cap
            aux_hidden = aux_hidden[:, drop:, :]
            pos0 += drop
            t = kv_cache.ring_cap

        if self._native_bound and self._native_hook is not None and b == 1:
            step = max(1, min(16, int(self.config.block_size)))
            if t <= step:
                self._native_hook.df2_append_kv(aux_hidden, kv_cache, pos0)
            else:
                kv_cache.ensure_capacity(pos0 + t, batch_size=1)
                for s0 in range(0, t, step):
                    s1 = min(t, s0 + step)
                    chunk = mx.contiguous(aux_hidden[:, s0:s1, :])
                    self._native_hook.df2_append_kv(chunk, kv_cache, pos0 + s0)
            if kv_cache.seen != end_pos:
                kv_cache.seen = end_pos
            return

        cfg = self.config
        ctx = self.project_target_hidden(aux_hidden)
        k_list: list[mx.array] = []
        v_list: list[mx.array] = []
        for blk in self.layers:
            kv = _project_parts(ctx, blk, "kv_proj", ("k_proj", "v_proj"))
            k = kv[..., : cfg.kv_size].reshape(b, t, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            v = kv[..., cfg.kv_size :].reshape(b, t, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, blk["k_norm"], cfg.rms_norm_eps)
            k = mx.fast.rope(
                k,
                dims=cfg.head_dim,
                traditional=False,
                base=cfg.rope_theta,
                scale=1.0,
                offset=pos0 + kv_cache.rope_delta,
            )
            k_list.append(k)
            v_list.append(v)
        kv_cache.append_kv(k_list, v_list, pos0)

    def forward_block(
        self,
        anchor_emb: mx.array,
        kv_cache: DFlash2Cache,
        *,
        target: Any = None,
        block_size: int | None = None,
    ) -> mx.array:
        """Run all DFlash-2 layers in parallel over `[anchor_emb, mask_emb, ...]` -> `[B, blk_len, H]`."""
        cfg = self.config
        blk_len = cfg.block_size if block_size is None else int(block_size)
        b = int(anchor_emb.shape[0])
        if self._native_bound and b == 1 and hasattr(self._native_hook, "df2_forward_block"):
            return self._native_hook.df2_forward_block(anchor_emb, kv_cache, blk_len)
        if self._mask_emb is not None:
            mask_emb = self._mask_emb
        else:
            tgt = target if target is not None else self._target
            mask_emb = _lookup_token_embedding(tgt, cfg.mask_token_id)
            self._mask_emb = mask_emb
        if blk_len > 1:
            masks = mx.broadcast_to(mask_emb, (b, blk_len - 1, cfg.hidden_size))
            x = mx.concatenate([anchor_emb.astype(mx.bfloat16), masks], axis=1)
        else:
            x = anchor_emb.astype(mx.bfloat16)

        pos0 = kv_cache.seen
        rope_off = pos0 + kv_cache.rope_delta
        k_ctx_list, v_ctx_list, attn_mask = kv_cache.get_ctx_kv_and_mask(blk_len, is_causal=cfg.is_causal)

        for li, blk in enumerate(self.layers):
            u = mx.fast.rms_norm(x, blk["input_layernorm"], cfg.rms_norm_eps)
            att_out_coeff: mx.array | None = None
            if cfg.conv_kernel_size > 0:
                att_coeffs = _apply_linear(u, blk["att_conv_proj"]).reshape(
                    b, blk_len, 2, cfg.conv_kernel_size, cfg.conv_num_groups
                )
                u = _grouped_conv(
                    u,
                    att_coeffs[:, :, 0],
                    blk["att_conv_base"][0],
                    cfg.conv_kernel_size,
                    cfg.conv_num_groups,
                    cfg.conv_group_size,
                )
                att_out_coeff = att_coeffs[:, :, 1]

            qkv = _project_parts(u, blk, "qkv_proj", ("q_proj", "k_proj", "v_proj"))
            q = qkv[..., : cfg.q_size].reshape(b, blk_len, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            k_blk = qkv[..., cfg.q_size : cfg.q_size + cfg.kv_size].reshape(
                b, blk_len, cfg.num_kv_heads, cfg.head_dim
            ).transpose(0, 2, 1, 3)
            v_blk = qkv[..., cfg.q_size + cfg.kv_size :].reshape(
                b, blk_len, cfg.num_kv_heads, cfg.head_dim
            ).transpose(0, 2, 1, 3)

            q = mx.fast.rms_norm(q, blk["q_norm"], cfg.rms_norm_eps)
            k_blk = mx.fast.rms_norm(k_blk, blk["k_norm"], cfg.rms_norm_eps)
            q = mx.fast.rope(q, dims=cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=rope_off)
            k_blk = mx.fast.rope(
                k_blk, dims=cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=rope_off
            )

            k_ctx = k_ctx_list[li]
            if int(k_ctx.shape[2]) > 0:
                k_all = mx.concatenate([k_ctx, k_blk], axis=2)
                v_all = mx.concatenate([v_ctx_list[li], v_blk], axis=2)
            else:
                k_all, v_all = k_blk, v_blk

            att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=attn_mask)
            att = att.transpose(0, 2, 1, 3).reshape(b, blk_len, cfg.q_size)
            att = _apply_linear(att, blk["o_proj"])
            if att_out_coeff is not None:
                x = _grouped_conv(
                    att,
                    att_out_coeff,
                    blk["att_conv_base"][1],
                    cfg.conv_kernel_size,
                    cfg.conv_num_groups,
                    cfg.conv_group_size,
                    residual=x,
                )
            else:
                x = x + att

            m = mx.fast.rms_norm(x, blk["post_attention_layernorm"], cfg.rms_norm_eps)
            mlp_out_coeff: mx.array | None = None
            if cfg.conv_kernel_size > 0:
                mlp_coeffs = _apply_linear(m, blk["mlp_conv_proj"]).reshape(
                    b, blk_len, 2, cfg.conv_kernel_size, cfg.conv_num_groups
                )
                m = _grouped_conv(
                    m,
                    mlp_coeffs[:, :, 0],
                    blk["mlp_conv_base"][0],
                    cfg.conv_kernel_size,
                    cfg.conv_num_groups,
                    cfg.conv_group_size,
                )
                mlp_out_coeff = mlp_coeffs[:, :, 1]

            gu = _project_parts(m, blk, "gate_up_proj", ("gate_proj", "up_proj"))
            m_out = _apply_linear(_swiglu_split(gu, cfg.intermediate_size), blk["down_proj"])
            if mlp_out_coeff is not None:
                x = _grouped_conv(
                    m_out,
                    mlp_out_coeff,
                    blk["mlp_conv_base"][1],
                    cfg.conv_kernel_size,
                    cfg.conv_num_groups,
                    cfg.conv_group_size,
                    residual=x,
                )
            else:
                x = x + m_out

        return mx.fast.rms_norm(x, self.norm, cfg.rms_norm_eps)

    def _topk_candidates(
        self,
        pred_hidden: mx.array,
        target: Any,
        *,
        shortlist: DraftShortlist | None = None,
        vocab_tier: int = 0,
        extra_oov_ids: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Score `[1, gamma, H]` through target `lm_head` -> `(cand_ids [gamma, K], unary_vals [gamma, K])`."""
        cfg = self.config
        k = cfg.selector_top_k
        head = getattr(target, "lm_head", None)
        sl = self.shortlist if shortlist is None else shortlist
        tail = _vocab_tail(vocab_tier, extra_oov_ids, cfg.vocab_size)
        if vocab_tier:
            sl = None
        elif sl is not None and tail is not None:
            token_ids = mx.concatenate([sl.token_ids, mx.array(tail)])
            n = sl.shortlist_size + tail.size
            sl = DraftShortlist(token_ids, (0, n), (n,), sl.vocab_size, n, False)

        d_ids: mx.array | None = None
        if head is None:
            emb = getattr(target, "embed_tokens", None) or getattr(target, "embed", None)
            if emb is None and hasattr(target, "model"):
                emb = getattr(target.model, "embed_tokens", None)
            if emb is None:
                raise ValueError("Target model exposes neither lm_head nor tied embed_tokens")
            if hasattr(emb, "as_linear"):
                raw_logits = emb.as_linear(pred_hidden)
            else:
                raw_logits = mx.matmul(pred_hidden, emb.weight.T)
            logits = raw_logits[0] if raw_logits.ndim == 3 else raw_logits
            if sl is not None:
                logits = logits[:, : sl.shortlist_size] if sl.is_contiguous_prefix else logits[:, sl.token_ids]
                d_ids = None if sl.is_contiguous_prefix else sl.token_ids
        elif sl is not None and hasattr(head, "shortlist_logits"):
            logits_3d = head.shortlist_logits(pred_hidden, sl)
            logits = logits_3d[0] if logits_3d.ndim == 3 else logits_3d
            d_ids = None if sl.is_contiguous_prefix else sl.token_ids
        elif not vocab_tier and sl is None and (
                getattr(head, "can_wide_draft_vocab", False) or getattr(head, "can_draft_vocab", False)):
            logits_3d, d_ids = head.draft_logits(pred_hidden, wide=getattr(head, "can_wide_draft_vocab", False))
            logits = logits_3d[0]
        else:
            raw_logits = head(pred_hidden)
            logits = raw_logits[0] if raw_logits.ndim == 3 else raw_logits
            if sl is not None:
                logits = logits[:, : sl.shortlist_size] if sl.is_contiguous_prefix else logits[:, sl.token_ids]
                d_ids = None if sl.is_contiguous_prefix else sl.token_ids

        v_eff = int(logits.shape[-1])
        k_eff = min(k, v_eff)
        local_ids = block_topk_indices(logits, k_eff) if v_eff > k_eff else None
        if local_ids is None:
            local_ids = mx.argsort(-logits, axis=-1)[:, :k_eff]
        vals = mx.take_along_axis(logits, local_ids, axis=-1)
        cand_ids = d_ids[local_ids] if d_ids is not None else local_ids

        vals_f32 = apply_logit_postprocess(
            vals,
            output_multiplier=cfg.effective_output_multiplier,
            softcap=cfg.effective_softcap,
        )
        return cand_ids.astype(mx.int32), vals_f32

    def _proposal_lattice(
        self, anchor_id: int, anchor_emb: mx.array | None, kv_cache: DFlash2Cache, target: Any, *,
        sampling: bool, key: mx.array | None, max_draft: int | None, shortlist: DraftShortlist | None,
        fused_sync: tuple[Any, ...] | None, max_nodes: int = 0,
        vocab_tier: int = 0, extra_oov_ids: Sequence[int] | None = None,
        tree_io: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Score one parallel pass. A fused handoff consumes pending taps before drafting."""
        gamma = self.default_draft_steps
        if max_draft is not None:
            gamma = min(gamma, int(max_draft))
        if gamma <= 0:
            if fused_sync is not None:
                raise ValueError("Flush pending taps before requesting an empty proposal")
            return np.empty((0, 0), np.int32), np.empty((0, 0, 0), np.float32), None

        target = self._target if target is None else target
        native = self._native_hook if self._native_bound else None
        if ((anchor_emb is not None and anchor_emb.shape[0] != 1)
                or (shortlist is not None and shortlist is not self.shortlist)):
            native = None
        n_draws = gamma + max(0, min(16, max_nodes) - 2)
        draws = mx.random.uniform(shape=(n_draws,), key=key, stream=mx.cpu) if sampling else None
        score_opts = {}
        if vocab_tier or (extra_oov_ids is not None and len(extra_oov_ids)):
            score_opts.update(vocab_tier=vocab_tier, extra_oov_ids=extra_oov_ids)
        if tree_io is not None and native is not None:
            score_opts["tree_io"] = tree_io
        if fused_sync is not None:
            if not hasattr(native, "df2_sync_propose"):
                raise RuntimeError("A fused handoff requires a compatible native DFlash-2 hook")
            if not 4 <= len(fused_sync) <= 6:
                raise ValueError("Expected cache, rollback, n_keep, position and optional hidden states or tap rows")
            cache, rollback, keep, start, *extra = fused_sync
            opts = dict(do_rollback=rollback, n_keep=keep, start_pos=start,
                        aux_hidden=extra[0] if extra else None)
            if len(extra) == 2:
                opts["tap_indices"] = extra[1]
            if anchor_emb is not None:
                opts["anchor_emb"] = anchor_emb
            ids, scores = native.df2_sync_propose(cache, kv_cache, anchor_id, gamma + 1, **opts, **score_opts)
        elif native is not None:
            ids, scores = native.df2_propose(anchor_id, anchor_emb, kv_cache, gamma + 1, **score_opts)
        else:
            if anchor_emb is None:
                anchor_emb = _lookup_token_embedding(target, anchor_id)
            hidden = self.forward_block(anchor_emb, kv_cache, target=target, block_size=gamma + 1)[:, 1:, :]
            cand, vals = self._topk_candidates(hidden, target, shortlist=shortlist, **score_opts)
            ids, scores = self.selector.score_lattice(
                hidden, cand, vals, anchor_id, extra_eval=(draws,) if draws is not None else (),
            )
        return ids, scores, np.asarray(draws, dtype=np.float64) if draws is not None else None

    def propose_block(
        self,
        anchor_id: int,
        anchor_emb: mx.array | None,
        kv_cache: DFlash2Cache,
        target: Any,
        *,
        sampling: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        key: mx.array | None = None,
        max_draft: int | None = None,
        adaptive: bool = False,
        policy: DinkelbachStoppingPolicy | None = None,
        shortlist: DraftShortlist | None = None,
        vocab_tier: int = 0,
        extra_oov_ids: Sequence[int] | None = None,
        short_cand: Sequence[int] | None = None,
        short_gate_prob: float = 0.25,
        lookup_cands: Sequence[_LookupCandidate] | None = None,
        meta_out: dict[str, Any] | None = None,
        fused_sync: tuple[Any, ...] | None = None,
    ) -> tuple[list[int], mx.array | None, mx.array | None]:
        """Return the selected path with its sparse proposal distributions for sampled verification."""
        ids, scores, draws = self._proposal_lattice(
            anchor_id, anchor_emb, kv_cache, target, sampling=sampling, key=key, max_draft=max_draft,
            shortlist=shortlist, fused_sync=fused_sync, vocab_tier=vocab_tier, extra_oov_ids=extra_oov_ids,
        )
        return self.selector.select_path(
            ids, scores,
            sampling=sampling, temp=temp, top_p=top_p, top_k=top_k, u_draws=draws,
            adaptive=adaptive and self.adaptive_verify, policy=policy,
            is_split=bool(getattr(target, "is_split", False)), cost_profile_ms=self.cost_profile_ms,
            short_cand=short_cand, short_gate_prob=short_gate_prob, lookup_cands=lookup_cands, meta_out=meta_out,
        )

    def propose_tree(
        self,
        anchor_id: int,
        anchor_emb: mx.array | None,
        kv_cache: DFlash2Cache,
        target: Any,
        *,
        sampling: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        key: mx.array | None = None,
        max_draft: int | None = None,
        adaptive: bool = False,
        policy: DinkelbachStoppingPolicy | None = None,
        shortlist: DraftShortlist | None = None,
        short_cand: Sequence[int] | None = None,
        short_gate_prob: float = 0.25,
        lookup_cands: Sequence[_LookupCandidate] | None = None,
        meta_out: dict[str, Any] | None = None,
        fused_sync: tuple[Any, ...] | None = None,
        max_nodes: int = 16,
        calibrator: OnlineTreeCalibrator | None = None,
        stop_ids: Sequence[int] = (),
        lookup: Any = None,
        vocab_tier: int = 0,
        extra_oov_ids: Sequence[int] | None = None,
    ) -> SpecTree:
        """Build a width-limited tree in the proposal command buffer when possible."""
        meta = meta_out if meta_out is not None else {}
        calibrator = calibrator or OnlineTreeCalibrator()
        plan = _tree_plan(
            calibrator, meta, max_nodes=max_nodes, sampling=sampling, adaptive=adaptive and self.adaptive_verify,
            min_k=2, is_split=bool(getattr(target, "is_split", False)), policy=policy,
            cost_profile_ms=self.cost_profile_ms, stop_ids=stop_ids,
            lookup_cands=lookup_cands, short_cand=short_cand, short_gate_prob=short_gate_prob,
        )
        tree_io = None
        native = self._native_hook if self._native_bound else None
        gamma = self.default_draft_steps
        if max_draft is not None:
            gamma = min(gamma, max_draft)
        if (not sampling and plan.limit and 0 < gamma <= 15 and len(plan.stops) <= 16
                and plan.short_gate_prob is None
                and isinstance(native, GlimmerDFlash2NativeBridge) and native.top_k <= 16
                and (anchor_emb is None or anchor_emb.shape[0] == 1)
                and (shortlist is None or shortlist is self.shortlist)):
            tree_io = plan.metal_io(gamma, native.top_k)
        ids, scores, draws = self._proposal_lattice(
            anchor_id, anchor_emb, kv_cache, target, sampling=sampling, key=key, max_draft=max_draft,
            shortlist=shortlist, fused_sync=fused_sync, max_nodes=max_nodes,
            vocab_tier=vocab_tier, extra_oov_ids=extra_oov_ids, tree_io=tree_io,
        )
        return _calibrated_markov_tree(
            ids, scores, anchor_id, plan, meta, sampling=sampling, temp=temp, top_p=top_p,
            top_k=top_k, u_draws=draws, lookup=lookup, calibrator=calibrator,
            metal_rows=tree_io[1] if tree_io else None,
        )


__all__ = [
    "DFlash2Cache",
    "DFlash2Config",
    "DFlash2MarkovSelector",
    "DFlash2NativeHook",
    "DFlash2Runner",
    "DraftShortlist",
    "GLIMMER_CYCLE_COST_MS",
    "GLIMMER_VERIFY_COST_PROFILE",
    "GlimmerDFlash2NativeBridge",
    "OnlineTreeCalibrator",
    "GlimmerDFlash2Policy",
    "TieredVocabTracker",
    "glimmer_context_marginal_ms",
    "_apply_nucleus_topk_np",
    "_grouped_conv",
    "_select_optimal_verify_len",
    "_verify_cost_profile",
    "apply_logit_postprocess",
    "build_shortlist",
]
