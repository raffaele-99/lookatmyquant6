#!/usr/bin/env python3
"""Standalone Muse Glimmer checkpoint builder. Only the production path needs a GPU.

Matrices on disk use [out, in]. The PAIR1 inner product uses [in, out].
The NumPy codec doubles as the independent startup oracle for the device encoder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

GIB = 1 << 30
ALIGNMENT = 1 << 14
DEFAULT_STQ_BUDGET = 8 * GIB + GIB // 8
DELTA_CLAMP = 0.5
PIN_PASS = 32
FORMAT = "pair1-w16-v1"
TARGET = "meta-models/Muse-Glimmer-1.5-30B"
DRAFT = TARGET + "-assistant"
TARGET_REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
DRAFT_REV = "f8417c127ef82fd30337acd210ea2a89c9f9f65c"
DOMAINS = ("wiki", "code", "math", "chat")
NORM_NAMES = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
ATTN = ("q_proj", "gate_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
CONVS = ("attention_conv", "mlp_conv")


class Pair1(NamedTuple):
    mult: int
    rot: int
    m0: int
    m1: int
    best_g: float
    mse: float


PAIR1_W16_V1 = {
    32: Pair1(0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03, 1.05, 0.068446),
    40: Pair1(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE, 0.90, 0.034962),
    48: Pair1(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 0.90, 0.017960),
    56: Pair1(0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE, 0.90, 0.009269),
    64: Pair1(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9, 0.90, 0.004695),
}
TENSOR_CORE_PERM = np.array(
    [16 * (2 * (lane % 4) + row) + lane // 4 + col
     for lane in range(32) for col in (0, 8) for row in (0, 1, 8, 9)],
    dtype=np.intp,
)


def _pad(n):
    return (n + 127) // 128 * 128


def _width(n):
    if n not in PAIR1_W16_V1:
        raise ValueError(f"Unsupported PAIR1 rate: {n}")
    return int(n) // 8


def _butterfly_np(x, axis):
    x = np.moveaxis(np.asarray(x, dtype=np.float32), axis, -1)
    if x.shape[-1] % 128:
        raise ValueError("FWHT axis must contain complete 128-value blocks")
    y = np.ascontiguousarray(x)
    for h in (1, 2, 4, 8, 16, 32, 64):
        a, b = y.reshape(-1, 2, h).transpose(1, 0, 2)
        y = np.stack((a + b, a - b), axis=1)
    return np.moveaxis(y.reshape(x.shape), -1, axis)


def fwht128_np(x, axis=-1):
    """Apply independent orthonormal 128-point Walsh-Hadamard butterflies."""
    return _butterfly_np(x, axis) * np.float32(0.08838834764831845)


def _rotate_np(x):
    return _butterfly_np(_butterfly_np(x, -1), 0) * (1 / 128)


@lru_cache(maxsize=5)
def _pair_lut(n):
    row = PAIR1_W16_V1[n]
    p = np.arange(65536, dtype=np.uint32) * np.uint32(row.mult)
    r = (p << row.rot) | (p >> (32 - row.rot))

    def half_sum(bits):
        xy = bits.view(np.float16).reshape(-1, 2).astype(np.float32)
        return (xy[:, 0] + xy[:, 1]).astype(np.float16).astype(np.float32) * 4096

    return np.column_stack((half_sum(p & row.m0), half_sum(r & row.m1)))


def decode_pair1_np(cw, n):
    return _pair_lut(n)[np.asarray(cw, dtype=np.uint32) & 0xFFFF]


@lru_cache(maxsize=5)
def _viterbi_lut(n):
    # Layout [next state group, suffix, discarded prefix] makes argmin contiguous.
    branches = 1 << _width(n)
    states = 65536 // branches
    return tuple(np.ascontiguousarray(v.reshape(branches, states).T).reshape(-1, branches, branches)
                 for v in _pair_lut(n).T)


def pair1_viterbi_tile_np(tile, n, pin_pass=PIN_PASS):
    """Return 128 complete W16 windows. Accept [16,16] or flat tensor-core order.

    An open pass straddles the seam. Its traceback selects the shared boundary state.
    The second pass constrains both ends to that state. Only state costs round to FP16.
    """
    if not 1 <= pin_pass <= 64:
        raise ValueError("pin_pass must be in [1,64]")
    k = _width(n)
    states = 1 << (16 - k)
    x = np.asarray(tile, dtype=np.float32)
    if x.shape == (16, 16):
        x = x.ravel()[TENSOR_CORE_PERM]
    x = x.reshape(128, 2)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite PAIR1 input")
    first, second = _viterbi_lut(n)
    d, e = np.empty_like(first), np.empty_like(first)
    trace = np.empty((128, states), dtype=np.uint8)
    words = np.empty(128, dtype=np.uint32)
    rows = np.arange(states)
    prev = np.zeros(states, np.float32)
    for start, stop in ((-pin_pass, pin_pass), (0, 128)):
        for j in range(start, stop):
            np.subtract(first, x[j, 0], out=d)
            np.subtract(second, x[j, 1], out=e)
            np.square(d, out=d)
            d += prev.reshape(1 << k, -1).T[:, None, :]
            np.square(e, out=e)
            d += e
            np.minimum(d, 65504, out=d)
            cost = d.reshape(states, -1)
            choose = cost.argmin(axis=1)
            if j >= 0:
                trace[j] = choose
            prev = cost[rows, choose].astype(np.float16).astype(np.float32)
        if start < 0:
            state = int(prev.argmin())
        else:
            state = pin
        for j in reversed(range(stop)):
            word = int(trace[j, state]) * states + state
            words[j] = word
            state = word >> k
        if start < 0:
            pin = state
            prev.fill(65504)
            prev[pin] = 0
        elif state != pin:
            raise FloatingPointError("PAIR1 cost saturated before the path closed")
    return words


def pack_pair1_tiles_u32_np(codewords, n):
    """Pack low bits MSB-first. Convert [IT,OT,128] grids to [OP,IT,2,N/2]."""
    k = _width(n)
    c = np.asarray(codewords, dtype=np.uint32)
    if c.shape[-1] != 128:
        raise ValueError("Expected 128 windows per tile")
    if c.ndim == 3:
        it, ot, _ = c.shape
        c = c.reshape(it, ot // 2, 2, 128).transpose(1, 0, 2, 3)
    bits = (c[..., None] >> np.arange(k - 1, -1, -1, dtype=np.uint32)) & 1
    raw = np.packbits(bits.reshape(*c.shape[:-1], -1), axis=-1, bitorder="big")
    return np.ascontiguousarray(raw).view(">u4").astype(np.uint32)


def _windows_np(words, n):
    k = _width(n)
    if words.shape[-1] != n // 2:
        raise ValueError("Trellis width disagrees with rate")
    end = np.arange(1, 129) * k
    last = (end - 1) // 32
    pair = (words[..., last - 1].astype(np.uint64) << 32) | words[..., last]
    return ((pair >> (32 * (last + 1) - end).astype(np.uint64)) & 65535).astype(np.uint32)


def _tiles_from_windows(cw, n):
    values = decode_pair1_np(cw, n).reshape(*cw.shape[:-1], 256)
    result = np.empty_like(values)
    result[..., TENSOR_CORE_PERM] = values
    return result.reshape(*cw.shape[:-1], 16, 16)


def decode_stq_trellis_np(trellis, n=None):
    """Decode one tile, a batch, or the Metal layout to the unscaled inner matrix C."""
    w = np.asarray(trellis, dtype=np.uint32)
    if n is None:
        n = w.shape[-1] * 2
    tiles = _tiles_from_windows(_windows_np(w, n), n)
    if w.ndim != 4:
        return tiles
    op, it, pair, _ = w.shape
    if pair != 2:
        raise ValueError("The third trellis dimension must be two")
    return tiles.transpose(1, 3, 0, 2, 4).reshape(it * 16, op * 32)


def reconstruct_stq_weight_np(trellis, suh, svh, n=None, *, din=None, dout=None):
    inner = decode_stq_trellis_np(trellis, n)
    return (_rotate_np(inner) * np.asarray(suh)[:, None] * np.asarray(svh)).T[:dout, :din]


def _scale_type(name):
    return {"f16": np.float16, "f32": np.float32}[name]


def _gain_grid(n):
    g = PAIR1_W16_V1[n].best_g
    return (g, g - 0.075, g + 0.075, g - 0.15, g + 0.15)


def _signs(seed, k, m):
    rng = np.random.default_rng(seed)
    s = (2 * rng.integers(2, size=k + m, dtype=np.int32) - 1).astype(np.float32)
    return s[:k], s[k:]


def _weighted_error(target, estimate, gram):
    diff = target - estimate
    return float(np.sum(diff * (gram @ diff), dtype=np.float64))


def refit_scales(weight_io, basis, gram, suh, svh, *, rounds=2, scale_dtype="f16"):
    """Alternate the exact output and input normal equations with frozen trellis bits."""
    dtype = _scale_type(scale_dtype)

    def rounded(z):
        return z.astype(dtype).astype(np.float32)

    u, v = rounded(suh), rounded(svh)
    target_h = gram @ weight_io
    error = _weighted_error(weight_io, basis * u[:, None] * v, gram)
    before = error
    for _ in range(rounds):
        x = basis * u[:, None]
        out = rounded((x * target_h).sum(0) / np.maximum((x * (gram @ x)).sum(0), 1e-20))
        # The Schur product is the Hessian of the input scales, not its diagonal.
        y = basis * out
        system = gram * (y @ y.T)
        diag = np.diag_indices(len(u))
        ridge = max(float(system.diagonal().mean()) * 1e-7, 1e-20)
        system[diag] += ridge
        inp = rounded(np.linalg.solve(system, (target_h * y).sum(1) + ridge * u))
        for candidate in (inp, u):
            score = _weighted_error(weight_io, y * candidate[:, None], gram)
            if score < error:
                u, v, error = candidate, out, score
    return u.astype(dtype), v.astype(dtype), before, error


def _np_exact_batch(tiles, n):
    return np.stack([pair1_viterbi_tile_np(tile, n) for tile in tiles])


def quantize_matrix_stq_ldlq_np(weight, hessian, n=48, *, seed=0, damp=0.01, scale_dtype="f16",
                                 refit_rounds=2, encoder=_np_exact_batch):
    """Quantise [out,in] using reverse block-16 LDLQ and a damped input Gram matrix."""
    _width(n)
    w = np.asarray(weight, dtype=np.float32)
    m, k = w.shape
    gram = np.array(hessian, dtype=np.float32, copy=True)
    if gram.shape != (k, k) or not np.isfinite(gram).all() or not np.isfinite(w).all():
        raise ValueError("Expected finite weights and an input Gram matrix")
    kp, mp = _pad(k), _pad(m)
    target = np.zeros((kp, mp), np.float32)
    target[:k, :m] = w.T
    gram = np.pad((gram + gram.T) * 0.5, ((0, kp - k), (0, kp - k)))
    su, sv = _signs(seed, kp, mp)
    rotated = _rotate_np(target * su[:, None] * sv)
    rms = max(float(np.sqrt(np.mean(rotated ** 2, dtype=np.float64))), 1e-7)
    pilot = rotated[:16, :16][None] / rms
    gains = _gain_grid(n)
    samples = np.concatenate([pilot / g for g in gains])
    codes = encoder(samples, n)
    restored = _tiles_from_windows(codes, n) * np.array(gains, np.float32)[:, None, None]
    gain = gains[int(np.square(restored - pilot).sum((1, 2)).argmin())]
    sv *= rms * gain
    rotated /= rms * gain
    h = _rotate_np(gram * su[:, None] * su)
    h.flat[::kp + 1] += max(float(h.diagonal().mean()), 1e-8) * damp
    chol = np.linalg.cholesky(h)
    inner = np.empty_like(rotated)
    windows = np.empty((kp // 16, mp // 16, 128), np.uint32)
    for i in range(kp - 16, -1, -16):
        s = slice(i, i + 16)
        # G = L L^T. Minimise ||L^T (Z-C)||² with higher blocks already fixed.
        feedback = chol[i + 16:, s].T @ (rotated[i + 16:] - inner[i + 16:])
        corrected = rotated[s] + np.linalg.solve(chol[s, s].T, feedback)
        tiles = corrected.reshape(16, -1, 16).transpose(1, 0, 2)
        cw = encoder(tiles, n)
        windows[i // 16] = cw
        inner[s] = _tiles_from_windows(cw, n).transpose(1, 0, 2).reshape(16, mp)
    packed = pack_pair1_tiles_u32_np(windows, n)
    su, sv, before, after = refit_scales(target, _rotate_np(inner), gram, su, sv,
                                         rounds=refit_rounds, scale_dtype=scale_dtype)
    return dict(trellis=packed, suh=su, svh=sv, gain=gain, error_before=before, error_after=after)


# Shape and storage contracts. Keep unpadded dimensions separate from the tile grid.
class ModelSpec(NamedTuple):
    layers: int = 52
    h: int = 6656
    intermediate: int = 19968
    q: int = 4096
    kv: int = 256
    vocab: int = 202048
    draft_layers: int = 5
    draft_kv: int = 1024
    taps: tuple = (1, 13, 25, 37, 49)
    rank: int = 256
    mask: int = 201818


GLIMMER = ModelSpec()
TINY = ModelSpec(2, 256, 512, 256, 128, 512, 5, 128, (0, 1), 64, 511)


def _configs(spec):
    common = dict(hidden_size=spec.h, intermediate_size=spec.intermediate, head_dim=128,
                  num_attention_heads=spec.q // 128, vocab_size=spec.vocab, sliding_window=2048,
                  tie_word_embeddings=False, rms_norm_eps=1e-5, dtype="bfloat16", rope_theta=500000.0,
                  rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
                  max_position_embeddings=1048576, target_layer_ids=list(spec.taps), trellis_format=FORMAT)
    if spec == GLIMMER:
        common.update(bos_token_id=200000, pad_token_id=200018, eos_token_id=[200001, 200008])
    else:
        common.update(bos_token_id=0, pad_token_id=1, eos_token_id=[2, 3])
    full = [i % 4 == 3 for i in range(spec.layers)]
    target = dict(common, model_type="muse_glimmer_text", num_hidden_layers=spec.layers,
                  num_key_value_heads=spec.kv // 128, hidden_activation="silu", post_norm_eps=1e-8,
                  output_multiplier=0.19611613513818404, final_logit_softcapping=20.0, qk_scale_factor=3.87,
                  layer_types=["full_attention" if f else "sliding_attention" for f in full],
                  layer_rope_theta=[0.0 if f else 500000.0 for f in full])
    dc = dict(block_size=16, mask_token_id=spec.mask, target_layer_ids=list(spec.taps),
              conv_kernel_size=2, conv_group_size=16, selector_rank=spec.rank, selector_top_k=16)
    draft = dict(common, architectures=["DFlash2DraftModel"], model_type="qwen3", hidden_act="silu",
                 num_hidden_layers=spec.draft_layers, num_key_value_heads=spec.draft_kv // 128,
                 num_target_layers=spec.layers, is_causal=False, block_size=16, dflash_config=dc,
                 use_sliding_window=True, layer_types=["sliding_attention"] * spec.draft_layers)
    return target, draft


def _matrix_shapes(spec, draft=False):
    h, mid, q = spec.h, spec.intermediate, spec.q
    shapes = {"fc": (h, h * len(spec.taps))} if draft else {}
    for i in range(spec.draft_layers if draft else spec.layers):
        p = f"layers.{i}." if draft else f"model.layers.{i}."
        if draft:
            for proj in ("k_proj", "v_proj"):
                shapes[p + "self_attn." + proj] = (spec.draft_kv, h)
            for conv in CONVS:
                shapes[p + conv + ".kernel_projection"] = (4 * (h // 16), h)
        else:
            shapes[p + "self_attn.gate_proj"] = (q, h)
        shapes[p + "self_attn.q_proj"] = (q, h)
        shapes[p + "self_attn.o_proj"] = (h, q)
        shapes[p + "mlp.gate_proj"] = shapes[p + "mlp.up_proj"] = (mid, h)
        shapes[p + "mlp.down_proj"] = (h, mid)
    return shapes


def _retained_shapes(spec, draft=False):
    h = spec.h
    if not draft:
        shapes = {"model.norm.weight": (h,), "model.embed_tokens.weight": (spec.vocab, h),
                  "lm_head.weight": (spec.vocab, h)}
        for i in range(spec.layers):
            p = f"model.layers.{i}."
            for norm in NORM_NAMES:
                shapes[p + norm + ".weight"] = (h,)
            for kv in ("k", "v"):
                shapes[p + "self_attn." + kv + "_proj.weight"] = (spec.kv, h)
        return shapes
    shapes = {"hidden_norm.weight": (h,), "norm.weight": (h,),
              "candidate_selector.hidden_projection.weight": (spec.rank, h),
              "candidate_selector.predecessor_codebook": (spec.vocab, spec.rank),
              "candidate_selector.successor_codebook": (spec.vocab, spec.rank)}
    for i in range(spec.draft_layers):
        p = f"layers.{i}."
        for conv in CONVS:
            shapes[p + conv + ".base_kernel"] = (2, 2, h)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[p + norm + ".weight"] = (h,)
        for norm in ("q_norm", "k_norm"):
            shapes[p + "self_attn." + norm + ".weight"] = (128,)
    return shapes


def _choices(name, layers, *, allow_2bit=False):
    if allow_2bit:
        return (32, 40, 48, 56, 64)
    layer = int(name.split(".")[2])
    boundary = layer < 2 or layer >= layers - 2
    if ".self_attn." in name:
        return (64,) if boundary or layer % 4 == 3 else (56, 64)
    return (48, 56) if boundary else (40, 48, 56)


def _stq_bytes(shape, n, scale_dtype):
    m, k = map(_pad, shape)
    return m * k * n // 128 + (m + k) * np.dtype(_scale_type(scale_dtype)).itemsize


def allocate_mixed_rates_dp(importance=None, budget_bytes=DEFAULT_STQ_BUDGET, *, spec=GLIMMER, scale_dtype="f16",
                            allow_2bit=False):
    """Solve the multiple-choice knapsack exactly, including both scale vectors.

    Subtract mandatory floors before taking the GCD of all legal byte increments.
    This avoids approximate budget bins and keeps traceback small.
    """
    shapes = _matrix_shapes(spec)
    importance = {} if importance is None else importance
    costs = []
    floor = 0
    for name, shape in shapes.items():
        rates = _choices(name, spec.layers, allow_2bit=allow_2bit)
        base = _stq_bytes(shape, rates[0], scale_dtype)
        floor += base
        value = float(importance.get(name, math.prod(shape)))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid importance for {name}")
        costs.append([(n, _stq_bytes(shape, n, scale_dtype) - base, value * PAIR1_W16_V1[n].mse)
                      for n in rates])
    if budget_bytes < floor:
        raise ValueError(f"STQ budget below mandatory floor of {floor} bytes")
    unit = math.gcd(*(b for group in costs for _, b, _ in group)) or 1
    capacity = min(int(budget_bytes) - floor, sum(g[-1][1] for g in costs)) // unit
    score = np.full(capacity + 1, np.inf)
    score[0] = 0
    decisions = np.zeros((len(costs), capacity + 1), np.uint8)
    for i, group in enumerate(costs):
        best = np.full_like(score, np.inf)
        for n, extra, loss in group:
            j = extra // unit
            if j <= capacity:
                candidate = score[:capacity + 1 - j] + loss
                improve = candidate < best[j:]
                best[j:][improve] = candidate[improve]
                decisions[i, j:][improve] = n
        score = best
    remaining = int(score.argmin())
    rates = {}
    for i, name in reversed(list(enumerate(shapes))):
        n = int(decisions[i, remaining])
        rates[name] = n
        remaining -= next(c for r, c, _ in costs[i] if r == n) // unit
    return {name: rates[name] for name in shapes}


def summarize_allocation_budget(rates, *, spec=GLIMMER, scale_dtype="f16", lm_head_mode="cert5p1",
                                embed_mode="omit", budget_bytes=DEFAULT_STQ_BUDGET, allow_2bit=False):
    """Report static weights, not live KV cache, activations or allocator overhead."""
    shapes = _matrix_shapes(spec)
    if set(shapes) != set(rates) or any(
        n not in _choices(name, spec.layers, allow_2bit=allow_2bit) for name, n in rates.items()
    ):
        raise ValueError("Allocation does not match the model or violates a precision floor")
    stq = sum(_stq_bytes(shape, rates[name], scale_dtype) for name, shape in shapes.items())
    if stq > budget_bytes:
        raise ValueError("STQ allocation exceeds budget")
    h, v = spec.h, spec.vocab
    trellis = sum(_pad(k) * _pad(m) * rates[name] // 128 for name, (m, k) in shapes.items())
    kv = 2 * spec.layers * spec.kv * h
    bf12 = 12 * kv // 8
    norms = (4 * spec.layers + 1) * h * 2
    if lm_head_mode in ("bf16", "omit"):
        head = v * h * 2 if lm_head_mode == "bf16" else 0
    else:
        bits = {"cert4p1": 5, "cert5p1": 6}[lm_head_mode]
        head = v * (h * bits // 8 + 4 * h // 64 + 2)
    draft_stq = sum(_stq_bytes(s, 48, scale_dtype) for s in _matrix_shapes(spec, True).values())
    retained = sum(math.prod(s) * 2 for s in _retained_shapes(spec, True).values())
    shortlist = 8 * min(v, 65536)
    codebooks = v * spec.rank * 4
    draft = draft_stq + retained + shortlist
    text = stq + norms + head + bf12
    artifact = text + (kv * 2 - bf12) + draft + (2 * h * v if embed_mode == "bf16" else 0)
    return dict(budget_bytes=budget_bytes, stq_bytes=stq, trellis_bytes=trellis, scale_bytes=stq - trellis,
                rate_counts=dict(Counter(rates.values())), slack_bytes=budget_bytes - stq,
                kv_bf16_bytes=kv * 2, kv_bf12_payload_bytes=bf12, norm_bytes=norms, lm_head_bytes=head,
                hot_embed_gpu_bytes=0, text_gpu_gib=text / GIB, text_with_bf16_kv_gib=(text + kv * 2 - bf12) / GIB,
                draft_stq_bytes=draft_stq, draft_codebook_bytes=codebooks, draft_gpu_gib=draft / GIB,
                total_gpu_gib=(text + draft) / GIB, total_mmap_codebooks_gib=(text + draft - codebooks) / GIB,
                artifact_payload_bytes=artifact)


def build_empirical_shortlist(frequencies, size=65536, *, special_ids=()):
    """Pin the entire special range. Resolve frequency ties by ascending BPE rank."""
    f = np.asarray(frequencies, dtype=np.float64)
    if f.ndim != 1 or not np.isfinite(f).all() or (f < 0).any():
        raise ValueError("Expected one nonnegative, finite count per token")
    size = min(size, len(f))
    pinned = np.zeros(len(f), dtype=bool)
    pinned[200000:] = True
    for token in special_ids:
        if not 0 <= token < len(f):
            raise ValueError("Special token outside vocabulary")
        pinned[token] = True
    specials = np.flatnonzero(pinned)
    if len(specials) > size:
        raise ValueError("Shortlist cannot hold all special tokens")
    rest = np.flatnonzero(~pinned)
    order = np.argsort(-f[rest], kind="stable")
    ids = np.concatenate((specials, rest[order[:size - len(specials)]]))
    return ids.astype(np.int32), f[ids].astype(np.float32)


# NumPy has no portable BF16 type. Distinguish raw BF16 payloads from integer tensors.
class BF16Bits(np.ndarray):
    pass


def _bf16(x):
    raw = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = (raw + 0x7FFF + ((raw >> 16) & 1)) >> 16
    return rounded.astype(np.uint16).view(BF16Bits)


def _bf32(x):
    return (np.asarray(_bf16(x), dtype=np.uint32) << 16).view(np.float32)


def _pack_le(q, bits):
    # Group 32 fields into exactly 'bits' words, including split 5-bit fields.
    rows, cols = q.shape
    fields = q.reshape(rows, -1, 32).astype(np.uint32)
    out = np.zeros((rows, cols // 32, bits), dtype=np.uint32)
    for i in range(32):
        w, shift = divmod(i * bits, 32)
        out[:, :, w] |= fields[:, :, i] << shift
        if shift + bits > 32:
            out[:, :, w + 1] |= fields[:, :, i] >> (32 - shift)
    return out.reshape(rows, -1)


def _cert_affine(x, bits, affine):
    levels = (1 << bits) - 1
    if affine == "mlx":
        x = _bf32(x)
    lo, hi = x.min(-1), x.max(-1)
    scale = (hi - lo) / levels
    if affine == "minmax":
        bias = lo
        q = np.rint((x - bias[..., None]) / np.where(scale == 0, 1, scale)[..., None])
    elif affine == "mlx":
        # MLX Metal anchors the larger endpoint and adjusts the step to include zero.
        left = np.abs(lo) > np.abs(hi)
        edge = np.where(left, lo, hi)
        scale = np.maximum(scale, 1e-7)
        scale = np.where(left, scale, -scale)
        zero = np.copysign(np.floor(np.abs(edge / scale) + 0.5), edge / scale)
        np.divide(edge, zero, out=scale, where=zero != 0)
        bias = np.where(zero == 0, 0, edge)
        q = np.floor((x - bias[..., None]) / scale[..., None] + 0.5)
        scale, bias = _bf32(scale), _bf32(bias)
    else:
        raise ValueError("Unknown affine convention")
    return np.clip(q, 0, levels).astype(np.uint8), scale, bias


def encode_cert_head_np(weight, bits=6, group_size=64, *, affine="minmax", chunk_rows=1024, on_decoded=None):
    """Split group-64 affine codes into progressive high and residual planes.

    Use 'minmax' for the literal range formula. Use 'mlx' for the native BF16 Metal quantiser.
    The optional callback consumes the deployed head in bounded row chunks.
    """
    rows, cols = weight.shape
    if bits not in (5, 6) or group_size != 64 or cols % group_size:
        raise ValueError("Cert requires 5 or 6 bits and complete groups of 64")
    out = dict(hi_codes=np.empty((rows, cols * (bits - 1) // 32), np.uint32),
               lo1_u32=np.empty((rows, cols // 32), np.uint32),
               scales=np.empty((rows, cols // 64), np.float32),
               biases=np.empty((rows, cols // 64), np.float32), row_r2=np.empty(rows, np.float16))
    for start in range(0, rows, chunk_rows):
        s = slice(start, min(rows, start + chunk_rows))
        x = np.asarray(weight[s], dtype=np.float32).reshape(s.stop - start, -1, 64)
        q, scale, bias = _cert_affine(x, bits, affine)
        out["scales"][s] = scale
        out["biases"][s] = bias
        out["row_r2"][s] = 0.5 * np.sqrt(np.sum(scale * scale, axis=-1) * 64) * 1.002
        if on_decoded is not None:
            on_decoded(s, (q * scale[..., None] + bias[..., None]).reshape(-1, cols))
        flat = q.reshape(-1, cols)
        out["hi_codes"][s] = _pack_le(flat >> 1, bits - 1)
        out["lo1_u32"][s] = _pack_le(flat & 1, 1)
    return out


def _cert_tensors(weight, mode, consume):
    bits = {"cert4p1": 5, "cert5p1": 6}[mode]
    encoded = encode_cert_head_np(weight, bits, affine="mlx", on_decoded=consume)
    return {"lm_head." + key: _bf16(a) if key in ("scales", "biases") else a for key, a in encoded.items()}


class _TensorSource(NamedTuple):
    dtype: str
    shape: tuple
    read: Callable


_DTYPES = {"uint32": "U32", "float16": "F16", "float32": "F32", "int32": "I32"}
_ITEMSIZE = dict(U32=4, F16=2, F32=4, I32=4, BF16=2)


def _source(x):
    if isinstance(x, _TensorSource):
        return x
    dtype = "BF16" if isinstance(x, BF16Bits) else _DTYPES[x.dtype.name]
    return _TensorSource(dtype, tuple(x.shape), lambda: x)


def write_aligned_safetensors(path, tensors):
    """Stream a gap-free safetensors file. Align the absolute data base to 16 KiB."""
    if sys.byteorder != "little":
        raise RuntimeError("Little-endian host required")
    sources = {key: _source(x) for key, x in tensors.items()}
    sizes = {key: math.prod(s.shape) * _ITEMSIZE[s.dtype] for key, s in sources.items()}
    header = {}
    offset = 0
    for key in sorted(sources, key=lambda k: (sizes[k] % 64 != 0, -sizes[k], k)):
        src = sources[key]
        end = offset + sizes[key]
        header[key] = dict(dtype=src.dtype, shape=src.shape, data_offsets=[offset, end])
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-(8 + len(encoded)) % ALIGNMENT)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for key in header:
            a = np.ascontiguousarray(sources[key].read())
            if a.nbytes != sizes[key]:
                raise ValueError(f"Payload size mismatch: {key}")
            f.write(memoryview(a).cast("B"))
            del a
    temp.replace(path)


def _json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(4 << 20):
            digest.update(b)
    return digest.hexdigest()


def _publish(out, spec, target, draft, shortlist, plan, report):
    """Publish the manifest last. Never include calibration data or resumable state."""
    out.mkdir(parents=True, exist_ok=True)
    tdir, ddir = out / "target", out / "dflash2"
    tc, dc = _configs(spec)
    tc.update(trellis=plan["trellis"], embed_mode=plan["embed_mode"], lm_head_mode=plan["lm_head_mode"])
    dc.update(trellis={key: 48 for key in _matrix_shapes(spec, True)})
    for directory, cfg, data in ((tdir, tc, target), (ddir, dc, draft)):
        cfg["scale_dtype"] = plan["scale_dtype"]
        write_aligned_safetensors(directory / "model.safetensors", data)
        _json(directory / "config.json", cfg)
    write_aligned_safetensors(ddir / "shortlist.safetensors",
                              {"shortlist_ids": shortlist[0], "shortlist_frequencies": shortlist[1]})
    _json(out / "allocation_plan.json", plan)
    _json(out / "eval_report.json", report)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    manifest = "".join(f"{_hash(p)}  {p.relative_to(out).as_posix()}\n" for p in files)
    (out / "SHA256SUMS").write_text(manifest, encoding="utf-8")


# The tiny and production models share the forward equations and parameter paths.
# Only array operations, attention kernels and checkpointing differ.
class MuseGlimmerTextModel:
    def __init__(self, ops, spec=GLIMMER):
        self.ops = ops
        self.spec = spec
        self.config = _configs(spec)[0]

    def embed(self, ids):
        return self.ops.norm(self.ops.data["model.embed_tokens.weight"][ids])

    def layer(self, x, i):
        op = self.ops
        p = f"model.layers.{i}."
        a = p + "self_attn."
        h = op.norm(x, p + "input_layernorm.weight", centered=True)
        b, t, _ = h.shape
        q = op.linear(a + "q_proj", h).reshape(b, t, -1, 128)
        k = op.linear(a + "k_proj", h).reshape(b, t, -1, 128)
        v = op.linear(a + "v_proj", h).reshape(b, t, -1, 128)
        theta = self.config["layer_rope_theta"][i]
        window = 2048 if self.config["layer_types"][i] == "sliding_attention" else None
        y = op.attend(op.norm(q) * 3.87, op.norm(k), v, theta, window, True)
        y = op.linear(a + "o_proj", y * op.sigmoid(op.linear(a + "gate_proj", h)))
        x = x + op.norm(y, p + "post_attention_layernorm.weight", eps=1e-8, centered=True)
        h = op.norm(x, p + "pre_feedforward_layernorm.weight", centered=True)
        m = _mlp(op, p, h)
        return x + op.norm(m, p + "post_feedforward_layernorm.weight", eps=1e-8, centered=True)

    def __call__(self, ids, *, taps=False, checkpoint=False):
        op = self.ops
        x = self.embed(ids)
        if checkpoint:
            x = x.requires_grad_(True)
        captured = []
        for i in range(self.spec.layers):
            if checkpoint:
                x = op.checkpoint(lambda h, idx=i: self.layer(h, idx), x)
            else:
                x = self.layer(x, i)
            # Meta's DFlash-2 target_layer_ids record post-layer outputs (LayerOutputs).
            if taps and i in self.spec.taps:
                captured.append(x)
        logits = op.linear("lm_head", op.norm(x, "model.norm.weight"))
        return op.softcap(logits), op.cat(captured, -1) if taps else None


def _mlp(op, prefix, x):
    p = prefix + "mlp."
    return op.linear(p + "down_proj", op.silu(op.linear(p + "gate_proj", x)) * op.linear(p + "up_proj", x))


class DFlash2DraftModel:
    def __init__(self, ops, spec=GLIMMER):
        self.ops = ops
        self.spec = spec
        self.config = _configs(spec)[1]

    def context(self, taps):
        return self.ops.norm(self.ops.linear("fc", taps), "hidden_norm.weight")

    def _convolve(self, x, prefix):
        b, t, h = x.shape
        kernel = self.ops.data[prefix + ".base_kernel"].reshape(2, 2, h // 16, 16)
        delta = self.ops.linear(prefix + ".kernel_projection", x).reshape(b, t, 2, 2, h // 16, 1)

        def apply(z, idx):
            coeff = kernel[idx] + delta[:, :, idx]
            blocks = z.reshape(b, t, h // 16, 16)
            current = blocks * coeff[:, :, 0]
            delayed = blocks[:, :-1] * coeff[:, 1:, 1]
            return self.ops.cat([current[:, :1], current[:, 1:] + delayed], 1).reshape(b, t, h)

        return apply(x, 0), lambda y: apply(y, 1)

    def layer(self, x, ctx, i):
        op = self.ops
        p = f"layers.{i}."
        a = p + "self_attn."
        h, post = self._convolve(op.norm(x, p + "input_layernorm.weight"), p + "attention_conv")
        b, t, _ = h.shape
        kv = op.cat([ctx, h], 1)
        q = op.linear(a + "q_proj", h).reshape(b, t, -1, 128)
        k = op.linear(a + "k_proj", kv).reshape(b, kv.shape[1], -1, 128)
        v = op.linear(a + "v_proj", kv).reshape(b, kv.shape[1], -1, 128)
        y = op.attend(op.norm(q, a + "q_norm.weight"), op.norm(k, a + "k_norm.weight"),
                      v, 500000.0, 2048, False)
        x = x + post(op.linear(a + "o_proj", y))
        h, post = self._convolve(op.norm(x, p + "post_attention_layernorm.weight"), p + "mlp_conv")
        return x + post(_mlp(op, p, h))

    def __call__(self, taps, noise, *, checkpoint=False):
        ctx = self.context(taps)
        x = noise
        for i in range(self.spec.draft_layers):
            if checkpoint:
                x = self.ops.checkpoint(lambda z, c, idx=i: self.layer(z, c, idx), x, ctx)
            else:
                x = self.layer(x, ctx, i)
        return self.ops.norm(x, "norm.weight")[:, 1:]


def _position_mask(qpos, kpos, window, causal):
    valid = kpos[None, :] > qpos[:, None] - window
    if causal:
        valid = valid & (kpos[None, :] <= qpos[:, None])
    return valid


class _NumpyOps:
    cat = staticmethod(np.concatenate)
    array = staticmethod(np.asarray)
    numpy = staticmethod(np.asarray)

    def __init__(self, data):
        self.data = data

    def linear(self, name, x):
        return x @ self.data[name + ".weight"].T

    def norm(self, x, name=None, eps=1e-5, centered=False):
        y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return y if name is None else y * (self.data[name] + float(centered))

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -80, 80)))

    def silu(self, x):
        return x * self.sigmoid(x)

    @staticmethod
    def softcap(x):
        return np.tanh(x * 0.19611613513818404 / 20.0) * 20.0

    def attend(self, q, k, v, theta, window, causal):
        b, t, heads, _ = q.shape
        keys = np.arange(k.shape[1])
        queries = keys[-t:]
        if theta:
            angles = keys[:, None] * theta ** (-np.arange(64) / 64)
            c, s = np.cos(angles).astype(np.float32)[:, None], np.sin(angles).astype(np.float32)[:, None]

            def rotate(x):
                a, b = x[..., :64], x[..., 64:]
                cx, sx = c[-x.shape[1]:], s[-x.shape[1]:]
                return np.concatenate((a * cx - b * sx, b * cx + a * sx), -1)

            q, k = rotate(q), rotate(k)
        repeat = heads // k.shape[2]
        k, v = [np.repeat(a.swapaxes(1, 2), repeat, axis=1) for a in (k, v)]
        scores = (q.swapaxes(1, 2) @ k.swapaxes(-1, -2)) / np.sqrt(np.float32(128))
        valid = _position_mask(queries, keys, window or len(keys), causal)
        scores = np.where(valid, scores, -np.inf)
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        return ((prob / prob.sum(-1, keepdims=True)) @ v).swapaxes(1, 2).reshape(b, t, -1)

    @staticmethod
    def topk(x, n):
        return np.argsort(-x, axis=-1, kind="stable")[..., :n]


def _draft_noise(target, anchor):
    op = target.ops
    mask = op.array([[target.spec.mask] * 15])
    return op.data["model.embed_tokens.weight"][op.cat((anchor, mask), 1)]


def _simulate_tau(target, draft, prefix, shortlist):
    """Propose 15 tokens, then verify the actual path in one causal target pass."""
    op = target.ops
    logits, taps = target(prefix, taps=True)
    anchor = logits[:, -1].argmax(-1).reshape(1, 1)
    hidden = draft(taps, _draft_noise(target, anchor))[0]
    sl = op.array(shortlist)
    unary = op.linear("lm_head", hidden)[:, sl]
    local = op.topk(unary, 16)
    candidates = sl[local]
    values = op.numpy(unary)[np.arange(15)[:, None], op.numpy(local)]
    selector = draft.ops
    projected = selector.linear("candidate_selector.hidden_projection", hidden)
    pred = selector.data["candidate_selector.predecessor_codebook"]
    succ = selector.data["candidate_selector.successor_codebook"]
    context = op.numpy(pred[anchor])[0, 0]
    predecessors = op.numpy(pred[candidates])
    successors = op.numpy(succ[candidates])
    vectors = op.numpy(projected)
    ids = op.numpy(candidates)
    proposal = []
    for step in range(15):
        score = values[step] + successors[step] @ (context * vectors[step])
        idx = int(score.argmax())
        proposal.append(int(ids[step, idx]))
        context = predecessors[step, idx]
    full = op.cat([prefix, anchor, op.array([proposal])], 1)
    verified, _ = target(full)
    actual = op.numpy(verified[:, -16:-1].argmax(-1))[0]
    return 1 + int(np.cumprod(actual == proposal).sum())


def _logp_np(logits):
    z = logits - logits.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def _metric_row(kl, top1, top5, teacher_nll, student_nll, tau):
    baseline, ppl = math.exp(teacher_nll), math.exp(student_nll)
    return dict(kl=float(kl), top1_pct=float(100 * top1), top5_pct=float(100 * top5),
                teacher_ppl=baseline, ppl=ppl, ppl_delta=ppl - baseline, tau=float(tau))


def _eval_gate(rows, *, synthetic=False):
    macro = {key: float(np.mean([r[key] for r in rows.values()])) for key in next(iter(rows.values()))}
    # Agreement is with the teacher's argmax. PPL uses the held-out next token.
    checks = {
        "finite": all(math.isfinite(x) for r in rows.values() for x in r.values()),
        "domains": set(rows) == set(DOMAINS),
        "kl": macro["kl"] <= 0.5 and all(-1e-5 <= r["kl"] <= 1.0 for r in rows.values()),
        "agreement": macro["top1_pct"] >= 40 and macro["top5_pct"] >= 65,
        "ppl": macro["ppl"] <= 1.75 * macro["teacher_ppl"],
        "tau": (1.0 if synthetic else 1.25) <= macro["tau"] <= 16,
    }
    return dict(synthetic=synthetic, macro=macro, per_domain=rows, checks=checks, passed=all(checks.values()))


def _synthetic_matrices(spec, rng, seed, scale_dtype):
    """Exercise exact LDLQ with repeated tiles, not a reduced-state or greedy encoder.

    Dyadic entries give bit-identical subproblems across different matrices.
    Adjacent input blocks have nonzero correlation, so feedback affects every other block.
    """
    base = rng.integers(-3, 4, size=(16, 16)).astype(np.float32) / 64
    prototypes = np.stack([base, base.T, base[::-1]])
    cache = {}

    def encode(tiles, n):
        words = []
        for tile in tiles:
            key = (n, tile.tobytes())
            if key not in cache:
                cache[key] = pair1_viterbi_tile_np(tile, n)
            words.append(cache[key])
        return np.stack(words)

    def make(name, shape, n):
        m, k = shape
        salt = seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        u, v = _signs(salt, k, _pad(m))
        layout = rng.integers(3, size=(k // 16, m // 16))
        layout[0, 0] = 0
        z = prototypes[layout].transpose(0, 2, 1, 3).reshape(k, m)
        # A repeated half maps to zero in the padded half of a convolution projection.
        if m < 128:
            z = np.tile(z, (1, 128 // m))
        w = (_rotate_np(z) * u[:, None] * v).T[:m]
        gram = np.eye(k, dtype=np.float32)
        gram[np.arange(k), np.arange(k) ^ 16] = 0.125
        gram = _rotate_np(gram) * u[:, None] * u
        result = quantize_matrix_stq_ldlq_np(w, gram, n, seed=salt, scale_dtype=scale_dtype, encoder=encode)
        return w, result

    return make


def _synthetic_retained(spec, draft, rng):
    data = {}
    for name, shape in _retained_shapes(spec, draft).items():
        if "norm.weight" in name:
            x = np.ones(shape, np.float32) if draft or name == "model.norm.weight" else np.zeros(shape, np.float32)
        else:
            x = rng.standard_normal(shape, dtype=np.float32) * 0.04
            if name.endswith(".base_kernel"):
                x[:, 0] += 1
        data[name] = _bf32(x)
    return data


def run_synthetic_dryrun(out_dir, *, seed=123, scale_dtype="f16", embed_mode="bf16", lm_head_mode="cert5p1"):
    """Build and evaluate a deterministic two-layer target and five-layer assistant."""
    out = Path(out_dir)
    spec = TINY
    rng = np.random.default_rng(seed)
    shapes = _matrix_shapes(spec)
    budget = sum(_stq_bytes(s, 64 if "self_attn" in k else 48, scale_dtype) for k, s in shapes.items())
    rates = allocate_mixed_rates_dp(budget_bytes=budget, spec=spec, scale_dtype=scale_dtype)
    plan = _plan(rates, spec, scale_dtype, embed_mode, lm_head_mode, budget)
    make = _synthetic_matrices(spec, rng, seed, scale_dtype)
    teacher = _synthetic_retained(spec, False, rng)
    student = teacher.copy()
    assistant = _synthetic_retained(spec, True, rng)
    target_tensors = {k: _bf16(v) for k, v in teacher.items()}
    draft_tensors = {k: _bf16(v) for k, v in assistant.items()}
    for is_draft, model, tensors in ((False, student, target_tensors), (True, assistant, draft_tensors)):
        for name, (m, k) in _matrix_shapes(spec, is_draft).items():
            n = 48 if is_draft else rates[name]
            original, result = make(name, (m, k), n)
            if not is_draft:
                teacher[name + ".weight"] = original
            arrays = [result[key] for key in ("trellis", "suh", "svh")]
            for suffix in ("trellis", "suh", "svh"):
                tensors[name + "." + suffix] = result[suffix]
            model[name + ".weight"] = reconstruct_stq_weight_np(*arrays, din=k, dout=m)
    if embed_mode == "omit":
        del target_tensors["model.embed_tokens.weight"]
    if lm_head_mode != "bf16":
        del target_tensors["lm_head.weight"]
    if lm_head_mode.startswith("cert"):
        head = teacher["lm_head.weight"]
        decoded = np.empty_like(head)
        target_tensors.update(_cert_tensors(head, lm_head_mode, decoded.__setitem__))
        student["lm_head.weight"] = _bf32(decoded)
    counts = np.bincount(rng.integers(spec.vocab, size=8192), minlength=spec.vocab)
    shortlist = build_empirical_shortlist(counts, special_ids=[0, 1, 2, 3, spec.mask])
    reference = MuseGlimmerTextModel(_NumpyOps(teacher), spec)
    target = MuseGlimmerTextModel(_NumpyOps(student), spec)
    draft = DFlash2DraftModel(_NumpyOps(assistant), spec)
    rows = {}
    for domain in DOMAINS:
        ids = rng.integers(spec.vocab, size=(1, 33))
        t = _logp_np(reference(ids[:, :-1])[0][0])
        s = _logp_np(target(ids[:, :-1])[0][0])
        best = t.argmax(-1)
        top5 = _NumpyOps.topk(s, 5)
        actual = (np.arange(32), ids[0, 1:])
        tau = _simulate_tau(target, draft, ids[:, :16], shortlist[0])
        rows[domain] = _metric_row((np.exp(t) * (t - s)).sum(-1).mean(),
                                   (best == top5[:, 0]).mean(), (best[:, None] == top5).any(-1).mean(),
                                   -t[actual].mean(), -s[actual].mean(), tau)
    report = _eval_gate(rows, synthetic=True)
    _publish(out, spec, target_tensors, draft_tensors, shortlist, plan, report)
    return report


def _plan(rates, spec, scale_dtype, embed_mode, lm_head_mode, budget, *, allow_2bit=False):
    summary = summarize_allocation_budget(rates, spec=spec, budget_bytes=budget, scale_dtype=scale_dtype,
                                          embed_mode=embed_mode, lm_head_mode=lm_head_mode, allow_2bit=allow_2bit)
    return dict(format=FORMAT, trellis=rates, scale_dtype=scale_dtype, embed_mode=embed_mode,
                lm_head_mode=lm_head_mode, allow_2bit=allow_2bit, budget=summary)


# Production-only extension. One CTA owns a complete cyclic trellis. The state
# suffix selects the column and the discarded prefix selects the winning row.
_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> pair1_viterbi_batch_cuda(
    torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);
torch::Tensor pair1_dequant_inner_cuda(torch::Tensor, torch::Tensor, bool);
void pair1_pin_lut_cuda(torch::Tensor);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using Tensor = torch::Tensor;

static void check_lut(const Tensor& lut) {
    TORCH_CHECK(lut.is_cuda() && lut.is_contiguous() && lut.scalar_type() == at::kHalf &&
                lut.numel() == 131072, "expected contiguous CUDA half2[65536]");
}

void pair1_pin_lut_cuda(Tensor lut) {
    check_lut(lut);
    c10::cuda::CUDAGuard guard(lut.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, lut.get_device()));
    constexpr size_t bytes = 65536 * sizeof(half2);
    if (prop.persistingL2CacheMaxSize >= bytes && prop.accessPolicyMaxWindowSize >= bytes) {
        C10_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
        cudaStreamAttrValue policy{};
        policy.accessPolicyWindow.base_ptr = lut.data_ptr();
        policy.accessPolicyWindow.num_bytes = bytes;
        policy.accessPolicyWindow.hitRatio = 1.0f;
        policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        policy.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        C10_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &policy));
    }
}

__device__ __forceinline__ int slot(int j) {
    int lane = j >> 2;
    int row = 2 * (lane & 3) + 8 * (j & 1);
    int col = (lane >> 2) + 4 * (j & 2);
    return row * 16 + col;
}

template<int K>
__global__ void encode_tiles(const float* __restrict__ input, const half2* __restrict__ lut,
                             uint8_t* __restrict__ trace, int half_pass,
                             float* __restrict__ output, uint32_t* __restrict__ packed) {
    constexpr int S = 1 << (16-K);
    constexpr int B = 1 << K;
    constexpr int T = 256;
    __shared__ uint16_t cost[2][S]; // FP16 state bits: at most 16 KiB, including both buffers.
    const int t = threadIdx.x;
    input += blockIdx.x * 256;
    output += blockIdx.x * 256;
    packed += blockIdx.x * (4*K);
    trace += size_t(blockIdx.x) * 128 * S;
    uint16_t *prev = cost[0], *curr = cost[1];
    int pin = 0;
    #pragma unroll 1
    for (int pass=0; pass<2; ++pass) {
        for (int s=t; s<S; s+=T) prev[s] = pass && s!=pin ? 0x7bff : 0;
        __syncthreads();
        const int count = pass ? 128 : 2*half_pass;
        for (int step=0; step<count; ++step) {
            const int j = (step + (pass ? 0 : 128-half_pass)) & 127;
            const float x0 = input[slot(j)], x1 = input[slot(j)+16];
            #pragma unroll 1
            for (int s=t; s<S; s+=T) {
                float low = 65504.f;
                int winner = 0;
                #pragma unroll 8
                for (int b=0; b<B; ++b) {
                    const int cw = b*S+s;
                    float2 w = __half22float2(lut[cw]);
                    float d0 = w.x-x0, d1 = w.y-x1;
                    float old = __half2float(__ushort_as_half(prev[cw>>K]));
                    // Match NumPy's two multiplications and two additions. No FMA.
                    float val = __fadd_rn(__fadd_rn(__fmul_rn(d0,d0),old),__fmul_rn(d1,d1));
                    if (val < low) { low = val; winner = b; }
                }
                curr[s] = __half_as_ushort(__float2half_rn(low));
                if (pass || j < half_pass) trace[j*S+s] = uint8_t(winner);
            }
            __syncthreads();
            uint16_t *swap = prev; prev = curr; curr = swap;
        }
        if (!pass) {
            // Nonnegative FP16 bits are ordered. Use the suffix to break ties.
            uint32_t best = 0xffffffffu;
            for (int s=t; s<S; s+=T) best = min(best,(uint32_t(prev[s])<<16) | uint32_t(s));
            for (int d=16; d>0; d>>=1) best = min(best,__shfl_down_sync(0xffffffffu,best,d));
            if ((t&31)==0) curr[t>>5] = uint16_t(best);
            __syncthreads();
            if (!t) {
                int s=curr[0];
                for (int warp=1; warp<T/32; ++warp) {
                    const int u=curr[warp];
                    if (prev[u]<prev[s] || (prev[u]==prev[s] && u<s)) s=u;
                }
                for (int j=half_pass-1; j>=0; --j) s = (int(trace[j*S+s])*S+s)>>K;
                curr[0] = uint16_t(s);
            }
            __syncthreads();
            pin = curr[0];
            __syncthreads();
        }
    }
    if (!t) {
        int s=pin;
        for (int j=127; j>=0; --j) {
            const int cw=int(trace[j*S+s])*S+s;
            prev[j] = uint16_t(cw);
            s=cw>>K;
        }
    }
    __syncthreads();
    if (t<128) {
        const float2 w=__half22float2(lut[prev[t]]);
        output[slot(t)]=w.x; output[slot(t)+16]=w.y;
    }
    if (t<4*K) {
        // Start inside the first field. The 32-bit slice spans at most 9 fields.
        const int start=32*t/K, offset=32*t%K;
        uint64_t bits=0;
        constexpr int F=(32+2*K-2)/K;
        #pragma unroll
        for (int j=0; j<F; ++j) bits=(bits<<K) | (prev[(start+j)&127] & (B-1));
        packed[t]=uint32_t(bits>>(F*K-offset-32));
    }
}

std::vector<Tensor> pair1_viterbi_batch_cuda(Tensor x, Tensor lut, Tensor scratch, int64_t n, int64_t pin) {
    check_lut(lut);
    TORCH_CHECK(n>=32 && n<=64 && n%8==0 && pin>0 && pin<=64, "invalid PAIR1 rate or pin pass");
    TORCH_CHECK(x.device()==lut.device() && x.scalar_type()==at::kFloat && x.is_contiguous() &&
                x.dim()==3 && x.size(1)==16 && x.size(2)==16 && x.size(0)>0, "invalid input tiles");
    TORCH_CHECK(scratch.device()==x.device() && scratch.scalar_type()==at::kByte && scratch.is_contiguous()
                && scratch.numel()>=x.size(0)*128*(1<<(16-n/8)), "short traceback buffer");
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    Tensor y=torch::empty_like(x), words=torch::empty({x.size(0),n/2},x.options().dtype(at::kUInt32));
    #define RUN(K) case K: encode_tiles<K><<<x.size(0),256,0,stream>>>(x.data_ptr<float>(), \
        reinterpret_cast<const half2*>(lut.data_ptr()),scratch.data_ptr<uint8_t>(),int(pin), \
        y.data_ptr<float>(),words.data_ptr<uint32_t>()); break
    switch (n/8) { RUN(4); RUN(5); RUN(6); RUN(7); RUN(8); }
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y,words};
}

template<bool BF>
__global__ void dequant_inner(const uint32_t* __restrict__ w, const half2* __restrict__ lut,
                              uint16_t* __restrict__ out, int it, int m, int nw, int count) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=count) return;
    const int tile=idx>>7, c=idx&15, r=((idx>>4)&7)*2;
    const int j=4*((c&7)*4+((r>>1)&3)) + 2*(c>>3) + (r>>3);
    const int end=(j+1)*(nw>>2), last=(end-1)>>5;
    w+=tile*nw;
    const uint64_t window=(uint64_t(w[last ? last-1 : nw-1])<<32) | w[last];
    const half2 val=lut[(window>>(32*(last+1)-end)) & 65535];
    const int row=((tile>>1)%it)*16+r;
    const int col=(tile/(2*it))*32+(tile&1)*16+c;
    const int base=row*m+col;
    if constexpr (BF) {
        float2 pair=__half22float2(val);
        out[base]=__bfloat16_as_ushort(__float2bfloat16_rn(pair.x));
        out[base+m]=__bfloat16_as_ushort(__float2bfloat16_rn(pair.y));
    } else {
        out[base]=__half_as_ushort(__low2half(val));
        out[base+m]=__half_as_ushort(__high2half(val));
    }
}

Tensor pair1_dequant_inner_cuda(Tensor w, Tensor lut, bool bf) {
    check_lut(lut);
    TORCH_CHECK(w.device()==lut.device() && w.is_contiguous() && w.scalar_type()==at::kUInt32
                && w.dim()==4 && w.size(2)==2 && w.size(3)>=16 && w.size(3)<=32 && w.size(3)%4==0,
                "expected [OP,IT,2,N/2] CUDA U32");
    c10::cuda::CUDAGuard guard(w.device());
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    int it=w.size(1), m=32*w.size(0), nw=w.size(3), count=it*16*m/2;
    Tensor out=torch::empty({it*16,m},w.options().dtype(bf ? at::kBFloat16 : at::kHalf));
    #define DEQUANT(B) dequant_inner<B><<<(count+255)/256,256,0,stream>>>(w.data_ptr<uint32_t>(), \
        reinterpret_cast<const half2*>(lut.data_ptr()),reinterpret_cast<uint16_t*>(out.data_ptr()),it,m,nw,count)
    if (bf) { DEQUANT(true); } else { DEQUANT(false); }
    #undef DEQUANT
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


def _load_cuda_codec():
    import torch
    from torch.utils.cpp_extension import load_inline

    ext = load_inline(name="glimmer_pair1_w16", cpp_sources=_CPP, cuda_sources=_CUDA,
                      functions=["pair1_viterbi_batch_cuda", "pair1_dequant_inner_cuda", "pair1_pin_lut_cuda"],
                      extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++17"], with_cuda=True)

    class CudaCodec:
        def __init__(self):
            self.luts = {n: torch.from_numpy(_pair_lut(n)).to("cuda", torch.float16) for n in PAIR1_W16_V1}
            self.scratch = torch.empty(0, device="cuda", dtype=torch.uint8)
            self.pinned = None

        def encode(self, tiles, n, pin_pass=PIN_PASS):
            if self.pinned != n:
                ext.pair1_pin_lut_cuda(self.luts[n])
                self.pinned = n
            size = len(tiles) * 128 * (1 << (16 - _width(n)))
            if size > self.scratch.numel():
                self.scratch = torch.empty(size, device="cuda", dtype=torch.uint8)
            return ext.pair1_viterbi_batch_cuda(tiles.contiguous(), self.luts[n], self.scratch, n, pin_pass)

        def dequant(self, packed, bf16=True):
            return ext.pair1_dequant_inner_cuda(packed, self.luts[packed.shape[-1] * 2], bf16)

    codec = CudaCodec()
    rng = np.random.default_rng(771)
    tiles = rng.standard_normal((12, 16, 16), dtype=np.float32)
    tiles[0] = 0
    for n in PAIR1_W16_V1:
        cw = _np_exact_batch(tiles, n)
        expect = pack_pair1_tiles_u32_np(cw, n).reshape(2, 3, 2, n // 2)
        restored, packed = codec.encode(torch.from_numpy(tiles).cuda(), n)
        packed = packed.reshape(expect.shape)
        np.testing.assert_array_equal(packed.cpu().numpy(), expect)
        np.testing.assert_array_equal(restored.cpu().numpy().view("u4"), _tiles_from_windows(cw, n).view("u4"))
        reference = decode_stq_trellis_np(expect)
        for bf in (False, True):
            actual = codec.dequant(packed, bf).float().cpu().numpy()
            wanted = _bf32(reference) if bf else reference
            np.testing.assert_array_equal(actual.view("u4"), wanted.view("u4"))
    print("CUDA PAIR1 startup parity: all five rates passed", flush=True)
    return codec


def _cuda_backend(codec, scale_dtype):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    scale_type = torch.float16 if scale_dtype == "f16" else torch.float32
    basis = torch.from_numpy(fwht128_np(np.eye(128, dtype=np.float32))).cuda()

    class InnerProduct(torch.autograd.Function):
        """Do not retain a dense copy of each projection for the backward pass."""

        @staticmethod
        def forward(ctx, x, trellis):
            ctx.save_for_backward(trellis)
            return x @ codec.dequant(trellis)

        @staticmethod
        def backward(ctx, grad):
            (trellis,) = ctx.saved_tensors
            return grad @ codec.dequant(trellis).T, None

    class CudaOps:
        cat = staticmethod(torch.cat)
        silu = staticmethod(F.silu)
        sigmoid = staticmethod(torch.sigmoid)

        def __init__(self, weights):
            self.data = weights
            self.stq = {}
            self.deltas = {}
            self.fisher = None
            self.weight_energy = {}
            self.collect = set()
            self.grams = {}
            self.scale_type = scale_type
            self.positions = {}

        @staticmethod
        def array(x):
            return torch.as_tensor(x, device="cuda", dtype=torch.long)

        @staticmethod
        def numpy(x):
            if x.dtype == torch.bfloat16:
                x = x.float()
            return x.detach().cpu().numpy()

        @staticmethod
        def topk(x, n):
            return x.topk(n, dim=-1).indices

        @staticmethod
        def softcap(x):
            return torch.tanh(x.float() * 0.19611613513818404 / 20.0) * 20.0

        def checkpoint(self, fn, *xs):
            return checkpoint(fn, *xs, use_reentrant=self.fisher is not None, preserve_rng_state=False)

        @staticmethod
        def hadamard(x):
            return (x.reshape(-1, 128).float() @ basis).reshape(x.shape)

        def rotate(self, x):
            return self.hadamard(self.hadamard(x).T).T.contiguous()

        def tune(self):
            trainable = {name: w for name, w in self.data.items() if name.endswith("norm.weight")}
            for name, (_, u, v) in self.stq.items():
                trainable[name + ".suh"] = u
                trainable[name + ".svh"] = v
            self.deltas = {name: torch.nn.Parameter(torch.zeros_like(w, dtype=torch.float32))
                           for name, w in trainable.items()}

        def adjusted(self, name, base):
            if name not in self.deltas:
                return base.float()
            delta = self.deltas[name].clamp(-DELTA_CLAMP, DELTA_CLAMP)
            z = base.float() + delta if name.endswith("norm.weight") else base.float() * (1 + delta)
            # Straight-through rounding matches the exact exported scale or norm dtype.
            return z + (z.to(base.dtype).float() - z).detach()

        def commit(self):
            for key in self.deltas:
                if key in self.data:
                    base = self.data[key]
                else:
                    name, part = key.rsplit(".", 1)
                    base = self.stq[name][1 if part == "suh" else 2]
                base.copy_(self.adjusted(key, base))
            self.deltas.clear()

        def norm(self, x, name=None, eps=1e-5, centered=False):
            h = x.float()
            y = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
            if name is not None:
                y = y * (self.adjusted(name, self.data[name]) + float(centered))
            return y.to(x.dtype)

        def _observe(self, name, x):
            flat = x.detach().reshape(-1, x.shape[-1]).float()
            if name not in self.grams:
                self.grams[name] = flat.T @ flat
            else:
                self.grams[name].addmm_(flat.T, flat)

        def _fisher_hook(self, name, x, y):
            x2 = x.detach().float().square().sum(-1).mean()
            if name not in self.weight_energy:
                self.weight_energy[name] = self.data[name + ".weight"].float().square().mean(1)

            def measure(grad):
                # Diagonal H_out times input energy and per-output weight variance.
                diag = grad.detach().reshape(-1, grad.shape[-1]).float().square().sum(0)
                contribution = (diag * self.weight_energy[name]).sum() * x2
                self.fisher[name] = self.fisher.get(name, 0) + contribution

            y.register_hook(measure)

        def linear(self, name, x):
            if name in self.collect:
                self._observe(name, x)
            if name in self.stq:
                packed, u, v = self.stq[name]
                h = self.hadamard(x.float() * self.adjusted(name + ".suh", u))
                h = InnerProduct.apply(h.bfloat16(), packed)
                return (self.hadamard(h) * self.adjusted(name + ".svh", v)).to(x.dtype)
            y = F.linear(x, self.data[name + ".weight"])
            if self.fisher is not None and y.requires_grad and name in target_names:
                self._fisher_hook(name, x, y)
            return y

        def attend(self, q, k, v, theta, window, causal):
            length, t = k.shape[1], q.shape[1]
            key = (length, t, theta, window, causal)
            if key not in self.positions:
                pos = torch.arange(length, device="cuda")
                mask = None
                if window and length > window:
                    mask = _position_mask(pos[-t:], pos, window, causal)
                c = s = None
                if theta:
                    freqs = theta ** (-torch.arange(64, device="cuda", dtype=torch.float32) / 64)
                    angles = pos[:, None] * freqs[None, :]
                    c, s = angles.cos()[:, None, :], angles.sin()[:, None, :]
                self.positions[key] = c, s, mask
            c, s, mask = self.positions[key]
            if theta:
                def rotate(z):
                    a, b = z.float().chunk(2, -1)
                    cx, sx = c[-z.shape[1]:], s[-z.shape[1]:]
                    return torch.cat([a * cx - b * sx, b * cx + a * sx], -1).to(z.dtype)

                q, k = rotate(q), rotate(k)
            result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                     attn_mask=mask, is_causal=causal and mask is None,
                                                     scale=128 ** -0.5, enable_gqa=True)
            return result.transpose(1, 2).reshape(q.shape[0], t, -1)

    target_names = set(_matrix_shapes(GLIMMER))
    return CudaOps


def _cuda_refit(target, gram, basis, u, v, dtype):
    """Use all off-diagonal Hessian entries. Test each update after storage rounding."""
    import torch

    def rounded(x):
        return x.to(dtype).float()

    def loss(a, b):
        d = target - basis * a[:, None] * b
        return (d * (gram @ d)).sum()

    u, v = rounded(u), rounded(v)
    best = loss(u, v)
    gt = gram @ target
    for _ in range(2):
        x = basis * u[:, None]
        out = rounded((x * gt).sum(0) / (x * (gram @ x)).sum(0).clamp_min(1e-20))
        y = basis * out
        system = (y @ y.T).mul_(gram)
        ridge = system.diagonal().mean().clamp_min(1e-12) * 1e-6
        system.diagonal().add_(ridge)
        rhs = (gt * y).sum(1) + ridge * u
        factor, info = torch.linalg.cholesky_ex(system)
        inp = rounded(torch.cholesky_solve(rhs[:, None], factor).flatten())
        inp = torch.where(info == 0, inp, u)
        for candidate in (inp, u):
            score = loss(candidate, out)
            better = torch.isfinite(score) & (score < best)
            u, v = torch.where(better, candidate, u), torch.where(better, out, v)
            best = torch.where(better, score, best)
        del system, factor
    return u.to(dtype), v.to(dtype)


def _cuda_quantize(op, codec, weight, gram, n, seed):
    import torch

    m, k = weight.shape
    if k % 128 or m % 128:
        raise ValueError("Production projections must be multiples of 128")
    u, v = [torch.from_numpy(s).cuda() for s in _signs(seed, k, m)]
    z = op.rotate(weight.T.float() * u[:, None] * v)
    rms = z.square().mean().sqrt().clamp_min(1e-7)
    z.div_(rms)
    # Use a reproducible stratified pilot, not five encodes of a 30B model.
    g = torch.tensor(_gain_grid(n), dtype=torch.float32, device="cuda")
    idx = torch.arange(32, device="cuda")
    tiles = z.reshape(k // 16, 16, m // 16, 16)
    sample = tiles[idx * (k // 16) // 32, :, (idx * 97) % (m // 16), :]
    trial = (sample[None] / g[:, None, None, None]).reshape(-1, 16, 16)
    recon, _ = codec.encode(trial, n)
    predictions = recon.reshape(len(g), -1, 16, 16) * g[:, None, None, None]
    gain = g.gather(0, (predictions - sample).square().mean((1, 2, 3)).argmin().view(1))
    z.div_(gain)
    v.mul_(rms * gain)

    h = op.rotate(gram * u[:, None] * u)
    h = (h + h.T) * 0.5
    h.diagonal().add_(h.diagonal().mean().clamp_min(1e-8) * 0.01)
    chol = torch.linalg.cholesky(h)
    del h
    # Right-normalise each block column by the corresponding Cholesky pivot.
    nt = k // 16
    block = torch.arange(nt, device="cuda")
    pivots = chol.view(nt, 16, nt, 16)[block, :, block, :]
    eye = torch.eye(16, device="cuda").expand(nt, 16, 16)
    inverse = torch.linalg.solve_triangular(pivots, eye, upper=False)
    factor = torch.bmm(chol.reshape(k, nt, 16).transpose(0, 1), inverse)
    del chol
    factor = factor.transpose(0, 1).contiguous().view(k, k)
    residual = z.clone()
    words = torch.empty((nt, m // 16, n // 2), device="cuda", dtype=torch.uint32)
    # Aggregate long-range feedback in panels. Within each panel keep all 16-row dependencies.
    for hi in range(k, 0, -256):
        lo = max(0, hi - 256)
        if hi < k:
            z[lo:hi].addmm_(factor[hi:, lo:hi].T, residual[hi:])
        for i in range(hi - 16, lo - 1, -16):
            current = z[i:i + 16]
            if i + 16 < hi:
                current.addmm_(factor[i + 16:hi, i:i + 16].T, residual[i + 16:hi])
            decoded, packed = codec.encode(current.view(16, -1, 16).transpose(0, 1), n)
            words[i // 16].copy_(packed)
            current.copy_(decoded.transpose(0, 1).reshape(16, m))
            residual[i:i + 16].sub_(current)
    del residual, factor
    packed = words.view(nt, m // 32, 2, n // 2).permute(1, 0, 2, 3).contiguous()
    u, v = _cuda_refit(weight.T.float(), gram, op.rotate(z), u, v, op.scale_type)
    return packed, u, v


# Stage 1. Pin both weights and corpora. Download only indexed text shards and
# the first small parquet files needed from each split, never the vision stack.
_CORPORA = {
    "wiki": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-2-raw-v1", ("text",)),
    "code": ("google/code_x_glue_ct_code_to_text", "2678080e78a4b20ad79d1f0a514f04d815912564", "python", ("code",)),
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", ("question", "answer")),
    "chat": ("HuggingFaceH4/no_robots", "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b", "data", ("messages",)),
}


def _fetch(repo, rev, name, *, dataset=False):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename=name, revision=rev, token=False,
                                repo_type="dataset" if dataset else "model"))


def _normalised_key(name, draft):
    if draft:
        return name.removeprefix("model.")
    return name.replace("model.language_model.", "model.").replace("language_model.model.", "model.")


def _cuda_weights(draft):
    import torch
    from safetensors import safe_open

    repo, rev = (DRAFT, DRAFT_REV) if draft else (TARGET, TARGET_REV)
    config = json.loads(_fetch(repo, rev, "config.json").read_text())
    actual = config.get("text_config", config)
    expected = _configs(GLIMMER)[int(draft)]
    keys = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size",
            "head_dim", "sliding_window", "vocab_size", "rms_norm_eps", "layer_types"]
    keys += ["dflash_config", "is_causal"] if draft else ["qk_scale_factor", "layer_rope_theta", "output_multiplier"]
    for key in keys:
        if actual.get(key) != expected[key]:
            raise ValueError(f"Unexpected {repo} configuration: {key}")
    shapes = _retained_shapes(GLIMMER, draft)
    shapes.update({k + ".weight": s for k, s in _matrix_shapes(GLIMMER, draft).items()})
    if draft:
        files = ["model.safetensors"]
    else:
        index = json.loads(_fetch(repo, rev, "model.safetensors.index.json").read_text())["weight_map"]
        files = sorted({file for k, file in index.items() if _normalised_key(k, False) in shapes})
    tensors = {}
    for filename in files:
        path = _fetch(repo, rev, filename)
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            for key in shard.keys():
                name = _normalised_key(key, draft)
                if name not in shapes:
                    continue
                tensor = shard.get_tensor(key)
                if tuple(tensor.shape) != shapes[name] or tensor.dtype != torch.bfloat16 or name in tensors:
                    raise ValueError(f"Unexpected tensor: {key} {tensor.shape} {tensor.dtype}")
                tensors[name] = tensor.cuda()
    if shapes.keys() != tensors.keys():
        raise ValueError(f"Missing {repo} tensors: {shapes.keys() - tensors.keys()}")
    return tensors


def _corpus_text(domain, split, template):
    import pyarrow.parquet as pq

    repo, rev, subdir, columns = _CORPORA[domain]
    parts = 2 if domain == "code" and split == "train" else 1
    file = f"{subdir}/{split}-00000-of-{parts:05d}.parquet"
    parquet = pq.ParquetFile(_fetch(repo, rev, file, dataset=True))
    for batch in parquet.iter_batches(batch_size=128, columns=list(columns)):
        for row in batch.to_pylist():
            if domain == "chat":
                yield template.render(messages=row["messages"], bos_token=template.globals["bos_token"])
            else:
                yield "\n".join(row[c] for c in columns)


def _calibration_cuda(args):
    import torch
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(_fetch(TARGET, TARGET_REV, "tokenizer.json")))
    source = _fetch(TARGET, TARGET_REV, "chat_template.jinja").read_text()
    # Generation spans annotate token masks in transformers, not the rendered dialogue.
    source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", source)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["bos_token"] = tokenizer.id_to_token(200000)
    template = env.from_string(source)
    seen_docs, seen_blocks = set(), set()
    counts = np.zeros(GLIMMER.vocab, dtype=np.int64)
    result = {k: [] for k in ("train", "guard", "eval")}
    length = args.seq_len + 1
    rng = np.random.default_rng(args.seed)
    for domain in DOMAINS:
        def take(stream, minimum):
            ids = []
            for text in stream:
                text = text.strip()
                digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
                if not text or digest in seen_docs:
                    continue
                seen_docs.add(digest)
                tokens = tokenizer.encode(text, add_special_tokens=False).ids
                ids.extend(tokens)
                if tokens and tokens[-1] not in (200001, 200008):
                    ids.append(200001)
                if len(ids) >= minimum:
                    return np.asarray(ids[:minimum], dtype=np.int64)
            raise RuntimeError(f"Insufficient distinct {domain} tokens")

        train = take(_corpus_text(domain, "train", template), 500_000)
        counts += np.bincount(train, minlength=GLIMMER.vocab)
        test = _corpus_text(domain, "test", template)
        for group, blocks in (("train", args.train_blocks), ("guard", 2), ("eval", args.eval_blocks)):
            pool = train if group == "train" else take(test, length * blocks)
            indices = rng.choice(len(pool) // length, blocks, replace=False)
            for idx in indices:
                seq = pool[idx * length:(idx + 1) * length].copy()
                digest = hashlib.sha256(seq.tobytes()).digest()
                if digest in seen_blocks:
                    raise ValueError("Calibration and held-out blocks must be disjoint")
                seen_blocks.add(digest)
                result[group].append((domain, torch.from_numpy(seq[None, :])))
    # Interleave domains for representative prefixes even with few Fisher or Gram samples.
    for group, samples in result.items():
        stride = len(samples) // len(DOMAINS)
        result[group] = [s for j in range(stride) for s in samples[j::stride]]
    result["counts"] = torch.from_numpy(counts)
    return result


class _CudaCheckpoints:
    """Only publish completed units. Reject policy or implementation changes on resume."""

    def __init__(self, args):
        self.root = args.work_dir / "checkpoints"
        self.root.mkdir(parents=True, exist_ok=True)
        policy = {k: v for k, v in vars(args).items() if k not in ("resume", "work_dir", "out_dir")}
        policy["implementation"] = _hash(Path(__file__))
        path = self.root / "policy.json"
        if args.resume:
            if not path.is_file() or json.loads(path.read_text()) != policy:
                raise ValueError("Resume requires a matching checkpoint policy and program")
        elif any(self.root.iterdir()):
            raise ValueError("Existing checkpoints require --resume or a fresh --work-dir")
        else:
            _json(path, policy)

    def has(self, key):
        return (self.root / (key + ".pt")).is_file()

    def read(self, key, device="cpu"):
        import torch

        return torch.load(self.root / (key + ".pt"), map_location=device, weights_only=True)

    def save(self, key, state):
        import torch

        temp = self.root / (key + ".partial")
        torch.save(state, temp)
        temp.replace(self.root / (key + ".pt"))


# Stage 2. Use a separate tail bin, not a renormalised top-k distribution.
def _top_tail_cuda(logits, indices=None):
    import torch

    x = logits.float()
    if indices is None:
        indices = x.topk(128, dim=-1).indices
    top = x.gather(-1, indices)
    tail = x.scatter(-1, indices, -torch.inf).logsumexp(-1, keepdim=True)
    bins = torch.cat([top, tail], dim=-1)
    return indices, bins.log_softmax(-1)


def _cache_logits_cuda(logits):
    idx, logp = _top_tail_cuda(logits.detach())
    return idx.int().cpu(), logp.cpu()


def _forward_kl_cuda(logits, cache):
    indices, teacher = cache
    teacher = teacher.cuda()
    _, student = _top_tail_cuda(logits, indices.cuda().long())
    return (teacher.exp() * (teacher - student)).sum(-1).mean()


def _teacher_cuda(target, data, args):
    import torch
    import torch.nn.functional as F

    op = target.ops
    caches = {}
    op.fisher = {}
    for group in ("train", "guard"):
        caches[group] = []
        for i, (_, ids) in enumerate(data[group]):
            ids = ids.cuda()
            measure = group == "train" and i < args.fisher_blocks
            with torch.set_grad_enabled(measure):
                logits, _ = target(ids[:, :-1], checkpoint=measure)
                caches[group].append(_cache_logits_cuda(logits))
                if measure:
                    F.cross_entropy(logits[0], ids[0, 1:], reduction="sum").backward()
            del logits
    if set(op.fisher) != set(_matrix_shapes(GLIMMER)):
        raise RuntimeError("Incomplete Fisher sweep")
    caches["importance"] = {name: float(value) for name, value in op.fisher.items()}
    op.fisher = None
    op.weight_energy.clear()
    return caches


# Stage 3 and the draft calibration pass in stage 5.
def _quant_group_cuda(op, codec, names, rates, observe, store, tag, seed):
    import torch

    if store.has(tag):
        saved = store.read(tag, "cuda")
        if set(saved) != set(names):
            raise ValueError(f"Checkpoint keys disagree for {tag}")
        for name, (bits, su, sv) in saved.items():
            if bits.shape[-1] * 2 != rates[name]:
                raise ValueError(f"Rate mismatch for {name}")
            op.stq[name] = (bits.view(torch.uint32), su, sv)
            del op.data[name + ".weight"]
        return
    print(f"Calibrating {tag}", flush=True)
    op.collect = set(names)
    observe()
    op.collect.clear()
    saved = {}
    for name in names:
        salt = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        gram = op.grams.pop(name)
        weight = op.data.pop(name + ".weight")
        bits, su, sv = _cuda_quantize(op, codec, weight, gram, rates[name], seed + salt)
        if not (torch.isfinite(su).all() and torch.isfinite(sv).all()):
            raise FloatingPointError(f"Non-finite scales: {name}")
        op.stq[name] = bits, su, sv
        # Use a signed view solely for portable torch checkpoint serialisation.
        saved[name] = bits.view(torch.int32).cpu(), su.cpu(), sv.cpu()
        del gram, weight
    store.save(tag, saved)


def _target_ldlq_cuda(target, codec, samples, rates, store, args):
    # Replay the new quantised layer before collecting the next layer's inputs.
    need_inputs = any(not store.has(f"target-{i:02d}") for i in range(target.spec.layers))
    hidden = [target.embed(ids[:, :-1].cuda()) for _, ids in samples[:args.gram_blocks]] if need_inputs else []
    for i in range(target.spec.layers):
        names = [name for name in rates if name.startswith(f"model.layers.{i}.")]

        def observe(idx=i):
            for h in hidden:
                target.layer(h, idx)

        _quant_group_cuda(target.ops, codec, names, rates, observe, store, f"target-{i:02d}", args.seed)
        hidden = [target.layer(h, i) for h in hidden]


def _deploy_head_cuda(target, mode):
    if not mode.startswith("cert"):
        return {}
    import torch

    head = target.ops.data["lm_head.weight"]

    class Rows:
        shape = head.shape

        def __getitem__(self, s):
            return head[s].float().cpu().numpy()

    def consume(s, decoded):
        # Train and evaluate with the same rounding that the emitted head uses.
        head[s].copy_(torch.from_numpy(decoded))

    return _cert_tensors(Rows(), mode, consume)


# Stage 4. Train deltas in memory only. Fold the selected update back into the
# original scales and RMSNorm tensors, then discard the optimiser and all deltas.
def _healing_values(op):
    values = {name: x for name, x in op.data.items() if name.endswith("norm.weight")}
    for name, (_, u, v) in op.stq.items():
        values[name + ".suh"] = u
        values[name + ".svh"] = v
    return values


def _guard_accepts(baseline, trial):
    return (all(math.isfinite(x) and x <= baseline[k] * 1.02 + 1e-6 for k, x in trial.items())
            and sum(trial.values()) < sum(baseline.values()))


def _cosine_lr(step, total_steps, lr_max, lr_min=None):
    """Linear warmup (10%) followed by cosine annealing down to lr_min."""
    if total_steps <= 1:
        return float(lr_max)
    lo = float(lr_max * 0.1 if lr_min is None else lr_min)
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return float(lr_max) * float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
    return lo + 0.5 * (float(lr_max) - lo) * (1.0 + math.cos(math.pi * progress))


def _heal_cuda(op, train_loss, guard, steps, store, tag, *, lr=6e-4, grad_accum=4):
    import torch

    if store.has(tag):
        saved = store.read(tag)
        for name, value in _healing_values(op).items():
            value.copy_(saved["values"][name])
        return saved["report"]
    before = guard()
    if not all(math.isfinite(x) for x in before.values()):
        raise FloatingPointError("Non-finite validation baseline")
    op.tune()
    params = list(op.deltas.values())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=True)
    accum = max(1, int(grad_accum))
    eval_every = max(25, steps // 4)
    best_snapshot = None
    best_guard_sum = sum(before.values())
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        bad = False
        for micro in range(accum):
            with torch.enable_grad():
                loss = train_loss(step * accum + micro)
                if not bool(torch.isfinite(loss)):
                    bad = True
                    break
                (loss / accum).backward()
                step_loss += float(loss.detach()) / accum
        if bad:
            break
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not bool(torch.isfinite(norm)):
            break
        optimizer.step()
        for param in params:
            param.clamp_(-DELTA_CLAMP, DELTA_CLAMP)
        if step % 10 == 0 or step == steps - 1:
            print(f"{tag} step={step}/{steps} lr={cur_lr:.2e} KL={step_loss:.6f}", flush=True)
        if (step + 1) % eval_every == 0 and step + 1 < steps:
            mid = guard()
            if _guard_accepts(before, mid) and sum(mid.values()) < best_guard_sum:
                best_guard_sum = sum(mid.values())
                best_snapshot = [p.detach().clone() for p in params]
    final_updates = [p.detach().clone() for p in params]
    updates = best_snapshot if best_snapshot is not None else final_updates
    # Compare final vs best periodic snapshot at alpha=1.0 before sweeping interpolation factors.
    if best_snapshot is not None:
        for param, change in zip(params, final_updates, strict=True):
            param.copy_(change)
        end_scores = guard()
        if _guard_accepts(before, end_scores) and sum(end_scores.values()) < best_guard_sum:
            updates = final_updates

    def set_alpha(a):
        for param, change in zip(params, updates, strict=True):
            param.copy_(change * a)

    alpha, best = 0.0, before
    trials = {}
    for candidate in (1.0, 0.75, 0.5):
        set_alpha(candidate)
        scores = guard()
        trials[str(candidate)] = scores if all(math.isfinite(x) for x in scores.values()) else None
        if _guard_accepts(before, scores) and sum(scores.values()) < sum(best.values()):
            best, alpha = scores, candidate
    if alpha:
        set_alpha(alpha)
        op.commit()
    else:
        op.deltas.clear()
    report = dict(alpha=alpha, guard_before=before, guard_after=best, trials=trials, rollback=not alpha)
    store.save(tag, {"values": {k: x.cpu() for k, x in _healing_values(op).items()}, "report": report})
    return report


def _heal_target_cuda(target, data, teacher, store, args):
    def loss(group, i):
        ids = data[group][i][1][:, :-1].cuda()
        logits, _ = target(ids, checkpoint=group == "train")
        return _forward_kl_cuda(logits, teacher[group][i])

    def guard():
        by_dom = {d: [] for d in DOMAINS}
        for i, (domain, _) in enumerate(data["guard"]):
            by_dom[domain].append(float(loss("guard", i)))
        return {d: float(np.mean(v)) for d, v in by_dom.items() if v}

    return _heal_cuda(target.ops, lambda i: loss("train", i % len(data["train"])), guard,
                      args.heal_steps, store, "target-healing", lr=args.heal_lr, grad_accum=args.grad_accum)


# Stage 5. The context, the token embeddings and the distillation distribution all
# come from the healed target, never from the original BF16 teacher cache.
def _draft_examples_cuda(target, rows):
    examples = []
    for i, (domain, ids) in enumerate(rows):
        ids = ids.cuda()
        logits, taps = target(ids[:, :-1], taps=True)
        offset = 16 + (i * 113 + ids.shape[1] // 2) % (ids.shape[1] - 32)
        noise = _draft_noise(target, ids[:, offset:offset + 1])
        # Hidden slot 1 predicts the token immediately after the unmasked anchor.
        cache = _cache_logits_cuda(logits[:, offset:offset + 15])
        examples.append((domain, taps[:, :offset].clone(), noise, ids[:, offset:offset + 15], cache))
    return examples


def _draft_ldlq_cuda(draft, codec, examples, store, args):
    op = draft.ops
    rates = dict.fromkeys(_matrix_shapes(draft.spec, True), 48)
    batches = examples[:args.gram_blocks]

    def fc_observe():
        for _, taps, *_ in batches:
            draft.context(taps)

    _quant_group_cuda(op, codec, ["fc"], rates, fc_observe, store, "draft-fc", args.seed)
    inputs = [(noise, draft.context(taps)) for _, taps, noise, _, _ in batches]
    for i in range(draft.spec.draft_layers):
        names = [name for name in rates if name.startswith(f"layers.{i}.")]

        def observe(idx=i):
            for x, ctx in inputs:
                draft.layer(x, ctx, idx)

        _quant_group_cuda(op, codec, names, rates, observe, store, f"draft-{i:02d}", args.seed)
        inputs = [(draft.layer(x, ctx, i), ctx) for x, ctx in inputs]


def _draft_qad_cuda(target, draft, data, codec, store, args):
    op = draft.ops
    train = _draft_examples_cuda(target, data["train"])
    heldout = _draft_examples_cuda(target, data["guard"])
    _draft_ldlq_cuda(draft, codec, train, store, args)

    def loss(example, trainable):
        _, taps, noise, predecessors, cache = example
        hidden = draft(taps, noise, checkpoint=trainable)
        logits = target.ops.linear("lm_head", hidden)
        # Teacher-force the predecessor at each slot of the bilinear selector.
        selected = op.linear("candidate_selector.hidden_projection", hidden)
        context = selected * op.data["candidate_selector.predecessor_codebook"][predecessors]
        transition = context @ op.data["candidate_selector.successor_codebook"].T
        return _forward_kl_cuda(logits.float() + transition.float(), cache)

    def guard():
        by_dom = {d: [] for d in DOMAINS}
        for row in heldout:
            by_dom[row[0]].append(float(loss(row, False)))
        return {d: float(np.mean(v)) for d, v in by_dom.items() if v}

    return _heal_cuda(op, lambda i: loss(train[i % len(train)], True), guard,
                      args.qad_steps, store, "draft-qad", lr=args.heal_lr, grad_accum=args.grad_accum)


# Stage 6. Reopen the frozen original shards for full-vocabulary held-out KL.
# The guard and the final test split share no examples.
def _evaluate_cuda(target, draft, teacher, rows, shortlist):
    import torch
    import torch.nn.functional as F

    sums = {d: [] for d in DOMAINS}
    for domain, ids in rows:
        ids = ids.cuda()
        t = teacher(ids[:, :-1])[0][0].float().log_softmax(-1)
        s = target(ids[:, :-1])[0][0].float().log_softmax(-1)
        best = t.argmax(-1)
        top5 = s.topk(5, dim=-1).indices
        metrics = [(t.exp() * (t - s)).sum(-1).mean(), (best == top5[:, 0]).float().mean(),
                   (best[:, None] == top5).any(-1).float().mean(),
                   F.nll_loss(t, ids[0, 1:]), F.nll_loss(s, ids[0, 1:])]
        values = torch.stack(metrics).tolist()
        del t, s
        taus = [_simulate_tau(target, draft, ids[:, :pos], shortlist)
                for pos in range(16, ids.shape[1] - 16, max(16, (ids.shape[1] - 32) // 4))]
        sums[domain].append([*values, float(np.mean(taus))])
    averages = {k: _metric_row(*np.mean(v, axis=0)) for k, v in sums.items()}
    return _eval_gate(averages)


def _export_cuda(op, *, embed_mode="bf16", lm_head_mode="bf16"):
    import torch

    def source(tensor):
        dtype = {torch.bfloat16: "BF16", torch.uint32: "U32", torch.float16: "F16", torch.float32: "F32"}[tensor.dtype]

        def read():
            t = tensor.detach().contiguous()
            if t.dtype == torch.bfloat16:
                return t.view(torch.int16).cpu().numpy().view(np.uint16)
            return t.cpu().numpy()

        return _TensorSource(dtype, tuple(tensor.shape), read)

    result = {}
    for name, tensor in op.data.items():
        if name == "model.embed_tokens.weight" and embed_mode == "omit":
            continue
        if name == "lm_head.weight" and lm_head_mode != "bf16":
            continue
        result[name] = source(tensor)
    for name, group in op.stq.items():
        for suffix, tensor in zip(("trellis", "suh", "svh"), group, strict=True):
            result[name + "." + suffix] = source(tensor)
    return result


def _run_stages_cuda(args, codec, store):
    import torch

    backend = _cuda_backend(codec, args.scale_dtype)
    print("1/6 Text shards and disjoint calibration blocks", flush=True)
    if not store.has("calibration"):
        store.save("calibration", _calibration_cuda(args))
    data = store.read("calibration")
    target = MuseGlimmerTextModel(backend(_cuda_weights(False)))
    print("2/6 Teacher top-128 plus tail and diagonal Fisher", flush=True)
    if not store.has("teacher"):
        store.save("teacher", _teacher_cuda(target, data, args))
    teacher = store.read("teacher")
    rates = allocate_mixed_rates_dp(teacher["importance"], args.budget_bytes, scale_dtype=args.scale_dtype,
                                    allow_2bit=args.allow_2bit)
    plan = _plan(rates, GLIMMER, args.scale_dtype, args.embed_mode, args.lm_head_mode, args.budget_bytes,
                 allow_2bit=args.allow_2bit)
    plan.update(importance=teacher["importance"], target_revision=TARGET_REV, draft_revision=DRAFT_REV)
    print(json.dumps(plan["budget"]), flush=True)
    print("3/6 Prefix-propagated PAIR1 LDLQ", flush=True)
    _target_ldlq_cuda(target, codec, data["train"], rates, store, args)
    cert = _deploy_head_cuda(target, args.lm_head_mode)
    print("4/6 Forward KL scale and RMSNorm healing", flush=True)
    healing = _heal_target_cuda(target, data, teacher, store, args)
    del teacher
    torch.cuda.empty_cache()
    print("5/6 Three-bit assistant and target-aligned block-16 QAD", flush=True)
    draft = DFlash2DraftModel(backend(_cuda_weights(True)))
    qad = _draft_qad_cuda(target, draft, data, codec, store, args)
    shortlist = build_empirical_shortlist(data["counts"].numpy())
    torch.cuda.empty_cache()
    print("6/6 Full-vocabulary evaluation and compact checkpoint", flush=True)
    reference = MuseGlimmerTextModel(backend(_cuda_weights(False)))
    report = _evaluate_cuda(target, draft, reference, data["eval"], shortlist[0])
    del reference
    torch.cuda.synchronize()
    report.update(healing=healing, draft_qad=qad, shortlist_observations=int(data["counts"].sum()),
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB)
    if not report["passed"]:
        _json(args.out_dir / "eval_report.json", report)
        _json(args.out_dir / "allocation_plan.json", plan)
        return report
    tensors = _export_cuda(target.ops, embed_mode=args.embed_mode, lm_head_mode=args.lm_head_mode)
    tensors.update(cert)
    _publish(args.out_dir, GLIMMER, tensors, _export_cuda(draft.ops), shortlist, plan, report)
    return report


def _run_cuda(args):
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    for var, name in (("TORCH_EXTENSIONS_DIR", "extensions"), ("HF_HOME", "hf"), ("TMPDIR", "tmp"),
                      ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cuda")):
        (work / name).mkdir(exist_ok=True)
        os.environ[var] = str(work / name)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "180"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Production requires a CUDA GPU. Use --dry-run-synthetic on the CPU.")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    with torch.no_grad():
        codec = _load_cuda_codec()
        if args.cuda_self_test:
            return {"passed": True, "rates": sorted(PAIR1_W16_V1)}
        if torch.cuda.get_device_properties(0).total_memory < 120 * GIB:
            raise RuntimeError("Not enough GPU memory for the production model")
        store = _CudaCheckpoints(args)
        return _run_stages_cuda(args, codec, store)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run-synthetic", action="store_true", help="Run the complete tiny NumPy fixture")
    mode.add_argument("--cuda-self-test", action="store_true", help="Check the GPU encoder without fetching weights")
    parser.add_argument("--out-dir", type=Path, help="Explicit compact artifact directory")
    parser.add_argument("--work-dir", type=Path, help="Separate GPU workspace for downloads, builds and checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--scale-dtype", choices=("f16", "f32"), default="f16")
    parser.add_argument("--embed-mode", choices=("omit", "bf16"))
    parser.add_argument("--lm-head-mode", choices=("cert5p1", "cert4p1", "omit", "bf16"), default="cert5p1")
    parser.add_argument("--budget-bytes", type=int, default=DEFAULT_STQ_BUDGET)
    parser.add_argument("--allow-2bit", action="store_true",
                        help="Unlock 2.00 bpw (N=32) PAIR1 across all trunk projections for ~7 GB builds")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--train-blocks", type=int, default=48, help="Training sequences per domain")
    parser.add_argument("--eval-blocks", type=int, default=8, help="Held-out sequences per domain")
    parser.add_argument("--gram-blocks", type=int, default=64, help="Sequences for full-rank LDLQ Hessians")
    parser.add_argument("--fisher-blocks", type=int, default=16, help="Sequences for diagonal Fisher sensitivity")
    parser.add_argument("--heal-steps", type=int, default=200)
    parser.add_argument("--qad-steps", type=int, default=160)
    parser.add_argument("--heal-lr", type=float, default=6e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args(argv)
    args.embed_mode = args.embed_mode or ("bf16" if args.dry_run_synthetic else "omit")
    if not args.dry_run_synthetic and not args.work_dir:
        parser.error("Set an explicit --work-dir for GPU jobs")
    if not args.cuda_self_test:
        if not args.out_dir:
            parser.error("Set an explicit --out-dir")
        if args.work_dir and args.out_dir.resolve() in [args.work_dir.resolve(), *args.work_dir.resolve().parents]:
            parser.error("The workspace must not be inside the artifact directory")
        if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.resume:
            parser.error("Use an empty --out-dir")
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if not 32 <= args.seq_len <= 4096 or min(args.train_blocks, args.eval_blocks, args.gram_blocks,
                                              args.fisher_blocks, args.heal_steps, args.qad_steps) < 1:
        parser.error("Invalid sample, sequence or optimisation length")
    start = time.monotonic()
    if args.dry_run_synthetic:
        report = run_synthetic_dryrun(args.out_dir, seed=args.seed, scale_dtype=args.scale_dtype,
                                      embed_mode=args.embed_mode, lm_head_mode=args.lm_head_mode)
    else:
        report = _run_cuda(args)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Elapsed: {time.monotonic() - start:.2f}s")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
