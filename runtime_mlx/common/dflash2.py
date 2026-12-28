"""Parameterized DFlash-2 parallel block-diffusion speculative drafter for Apple Silicon MLX.

Model-agnostic primitives supporting arbitrary draft architectures (including Qwen4-35B-A3B
and Muse Glimmer 1.5), Q4/Q8/BF16/mmap bilinear Markov path selectors, 65K frequency-bucketed
shortlists, adaptive verification length selection, and a native Metal 4 acceleration hook.
"""
from __future__ import annotations

import itertools
import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from .native_metal import LamqPtrView, mx_ptr_view
from .topk import block_topk_indices
from .weight_codecs import ZP16Scales, decode_zp16

_DF2_CACHE_UID_GEN = itertools.count(1)
_DEFAULT_ROLLBACK_SLACK = 32

# Default M6 cycle cost curves (draft + target verify) for verify lengths k=1..7.
_DEFAULT_CYCLE_COST_MS = np.array([33.0, 35.5, 38.5, 42.0, 46.0, 49.5, 50.5], dtype=np.float64)
_DEFAULT_SPLIT_CYCLE_COST_MS = np.array([72.0, 92.0, 112.0, 134.0, 158.0, 182.0, 206.0], dtype=np.float64)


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


def _verify_cost_profile(
    gamma: int,
    *,
    is_split: bool = False,
    cost_profile_ms: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Return a length-`gamma` array of estimated cycle latencies (ms) for verify lengths `k=1..gamma`."""
    if cost_profile_ms is not None:
        base = np.asarray(cost_profile_ms, dtype=np.float64).reshape(-1)
        if base.size == 0:
            raise ValueError("cost_profile_ms must be non-empty")
    else:
        base = _DEFAULT_SPLIT_CYCLE_COST_MS if is_split else _DEFAULT_CYCLE_COST_MS
    if gamma <= base.shape[0]:
        return base[:gamma]
    step = float(base[-1] - base[-2]) if base.shape[0] >= 2 else (24.0 if is_split else 3.5)
    step = max(step, 0.5)
    extra = np.arange(1, gamma - base.shape[0] + 1, dtype=np.float64) * step
    return np.concatenate([base, base[-1] + extra])


def _select_optimal_verify_len(
    step_probs: np.ndarray,
    *,
    min_k: int = 2,
    alpha: float = 1.4,
    is_split: bool = False,
    cost_profile_ms: np.ndarray | Sequence[float] | None = None,
) -> int:
    """Pick verify length `k* in [min_k..gamma]` maximising expected tokens/ms under verify costs."""
    probs = np.asarray(step_probs, dtype=np.float64).reshape(-1)
    gamma = int(probs.shape[0])
    min_k = max(1, int(min_k))
    if gamma <= min_k:
        return gamma
    surv = np.cumprod(np.power(np.clip(probs, 1e-6, 1.0), float(alpha)))
    exp_toks = 1.0 + np.cumsum(surv)
    rates = exp_toks / _verify_cost_profile(gamma, is_split=is_split, cost_profile_ms=cost_profile_ms)
    return int(np.argmax(rates[min_k - 1 :])) + min_k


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


def _slice_linear_rows(desc: tuple[Any, ...], start: int, end: int) -> tuple[Any, ...]:
    """Zero-copy row slice of a plain or MLX-quantized linear descriptor."""
    if len(desc) == 4:
        wq, sc, bi, bits = desc
        return (wq[start:end], sc[start:end], bi[start:end], bits)
    return (desc[0][start:end],)


def _apply_linear(x: mx.array, desc: tuple[Any, ...]) -> mx.array:
    if len(desc) == 4:
        wq, sc, bi, bits = desc
        return mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=bits)
    return x @ desc[0].T


@mx.compile
def _grouped_conv_2tap(
    x: mx.array,
    delta: mx.array,
    base_kernel: mx.array,
    num_groups: int,
    group_size: int,
) -> mx.array:
    """2-tap token-conditioned grouped causal convolution within one draft block."""
    b, t, h = x.shape
    blocks = x.reshape(b, t, num_groups, group_size)
    base = base_kernel.reshape(1, 1, 2, num_groups, group_size)
    coeff = base + delta[..., None]
    out = coeff[:, :, 0] * blocks
    if t > 1:
        shifted = mx.concatenate(
            [mx.zeros((b, 1, num_groups, group_size), dtype=x.dtype), blocks[:, :-1]],
            axis=1,
        )
        out = out + coeff[:, :, 1] * shifted
    return out.reshape(b, t, h)


def _grouped_conv(
    x: mx.array,
    delta: mx.array,
    base_kernel: mx.array,
    taps: int,
    num_groups: int,
    group_size: int,
) -> mx.array:
    if taps == 2:
        return _grouped_conv_2tap(x, delta, base_kernel, num_groups, group_size)
    b, t, h = x.shape
    blocks = x.reshape(b, t, num_groups, group_size)
    base = base_kernel.reshape(1, 1, taps, num_groups, group_size)
    coeff = base + delta[..., None]
    out = coeff[:, :, 0] * blocks
    for tap in range(1, min(taps, t)):
        shifted = mx.concatenate(
            [mx.zeros((b, tap, num_groups, group_size), dtype=x.dtype), blocks[:, :-tap]],
            axis=1,
        )
        out = out + coeff[:, :, tap] * shifted
    return out.reshape(b, t, h)


@mx.compile
def _swiglu_split(gate_up: mx.array, inter: int) -> mx.array:
    return nn.silu(gate_up[..., :inter]) * gate_up[..., inter:]


def _resolve_codebook_bits(selector_rank: int, codebook_bits: int | None = None) -> int:
    """Resolve Markov codebook precision: `0` (mmap), `4` (Q4 GPU), `8` (Q8 GPU), or `16` (BF16 GPU)."""
    if codebook_bits is None:
        mem = apple_silicon_memory_bytes()
        bits = 8 if mem >= HIGH_RAM_BYTES else 4
    else:
        bits = int(codebook_bits)
        if bits not in (0, 4, 8, 16):
            raise ValueError(f"codebook_bits must be 0, 4, 8, or 16, got {codebook_bits!r}")
    if bits in (4, 8) and (mx.default_device() != mx.gpu or int(selector_rank) % 64 != 0):
        return 16
    return bits


class _MmapBF16Table:
    """Zero-Metal-RAM `mmap` row lookup directly into a BF16 safetensors tensor."""

    def __init__(self, path: Path, byte_offset: int, rows: int, cols: int) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self._fd: int | None = os.open(str(path), os.O_RDONLY)
        self._mm: mmap.mmap | None = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        self._arr: np.ndarray | None = np.frombuffer(
            self._mm,
            dtype="<u2",
            offset=int(byte_offset),
            count=self.rows * self.cols,
        ).reshape(self.rows, self.cols)

    def gather_mx(self, ids_np: np.ndarray) -> mx.array:
        assert self._arr is not None
        rows_u16 = np.ascontiguousarray(self._arr[ids_np])
        return mx.array(rows_u16).view(mx.bfloat16)

    def close(self) -> None:
        self._arr = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None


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


class DFlash2MarkovSelector:
    """Rank-R bilinear Markov path selector supporting Q4/Q8/BF16 GPU and clean-mmap codebooks."""

    def __init__(
        self,
        hidden_proj: mx.array,
        *,
        pred_codebook: mx.array | None = None,
        succ_codebook: mx.array | None = None,
        pred_mmap: _MmapBF16Table | None = None,
        succ_mmap: _MmapBF16Table | None = None,
        codebook_bits: int | None = None,
        top_k: int = 16,
    ) -> None:
        self.hidden_proj = hidden_proj.astype(mx.bfloat16)
        self.selector_rank = int(self.hidden_proj.shape[0])
        self.hidden_size = int(self.hidden_proj.shape[1])
        self.top_k = int(top_k)

        self._pred_mmap: _MmapBF16Table | None = pred_mmap
        self._succ_mmap: _MmapBF16Table | None = succ_mmap
        self._pred_gpu: mx.array | None = None
        self._succ_gpu: mx.array | None = None
        self._pred_q: tuple[mx.array, mx.array, mx.array, int] | None = None
        self._succ_q: tuple[mx.array, mx.array, mx.array, int] | None = None

        if pred_mmap is not None and succ_mmap is not None:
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
        hidden_proj: mx.array,
        pred_key: str,
        succ_key: str,
        codebook_bits: int | None = None,
        top_k: int = 16,
        weights_dict: dict[str, mx.array] | None = None,
    ) -> DFlash2MarkovSelector:
        """Build a selector from a `.safetensors` file, using zero-GPU-RAM mmap when `codebook_bits == 0`."""
        rank = int(hidden_proj.shape[0])
        bits = _resolve_codebook_bits(rank, codebook_bits)
        path = Path(st_path)
        if bits == 0:
            with open(path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
            data_base = 8 + hdr_len
            tables: list[_MmapBF16Table] = []
            try:
                for key_name in (pred_key, succ_key):
                    meta = hdr[key_name]
                    if meta["dtype"] != "BF16":
                        raise ValueError(f"Expected BF16 codebook for {key_name}, got {meta['dtype']}")
                    rows, cols = int(meta["shape"][0]), int(meta["shape"][1])
                    off = data_base + int(meta["data_offsets"][0])
                    tables.append(_MmapBF16Table(path, off, rows, cols))
            except BaseException:
                for tbl in tables:
                    tbl.close()
                raise
            return cls(
                hidden_proj,
                pred_mmap=tables[0],
                succ_mmap=tables[1],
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
        return (h2 @ self.hidden_proj.T).astype(mx.bfloat16)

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
            inter = preds * h_sel[:, None, :]
            trans = (inter @ keys.swapaxes(-1, -2)).astype(mx.float32)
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
    ) -> tuple[list[int], mx.array | None, mx.array | None]:
        """Walk greedy or sampled Markov path on `[gamma, K, K]` scores -> `(draft_ids, cand_mx, q_rows_mx)`."""
        gamma, k = int(cand_np.shape[0]), int(cand_np.shape[1])
        do_adapt = bool(adaptive and gamma > min_k)

        if not sampling:
            path = np.empty(gamma, dtype=np.int64)
            step_p = np.empty(gamma, dtype=np.float64) if do_adapt else None
            idx = 0
            for e in range(gamma):
                row = scores_np[e, 0 if e == 0 else idx]
                idx = int(np.argmax(row))
                path[e] = idx
                if step_p is not None:
                    r64 = row.astype(np.float64)
                    ex = np.exp(r64 - r64[idx])
                    step_p[e] = 1.0 / float(ex.sum())
            k_out = (
                _select_optimal_verify_len(
                    step_p,
                    min_k=min_k,
                    alpha=alpha,
                    is_split=is_split,
                    cost_profile_ms=cost_profile_ms,
                )
                if step_p is not None
                else gamma
            )
            return [int(cand_np[e, path[e]]) for e in range(k_out)], None, None

        t_safe = max(float(temp), 1e-5)
        if u_draws is None:
            u_np = np.random.default_rng().uniform(0.0, 1.0, size=(gamma,))
        else:
            u_np = np.asarray(u_draws, dtype=np.float64).reshape(gamma)

        q_rows = np.empty((gamma, k), dtype=np.float32)
        path = np.empty(gamma, dtype=np.int64)
        step_p = np.empty(gamma, dtype=np.float64) if do_adapt else None
        conf_temp = max(t_safe, 1.0)
        for e in range(gamma):
            raw = scores_np[e, 0 if e == 0 else int(path[e - 1])].astype(np.float64)
            row = raw / t_safe
            row = row - np.max(row)
            probs = np.exp(row)
            probs /= probs.sum()
            probs = _apply_nucleus_topk_np(probs, top_p=top_p, top_k=top_k)
            q_rows[e] = probs.astype(np.float32)
            pick = int(np.searchsorted(np.cumsum(probs), u_np[e], side="right"))
            path[e] = min(pick, k - 1)
            if step_p is not None:
                c_row = raw / conf_temp
                c_row = c_row - np.max(c_row)
                cp = np.exp(c_row)
                step_p[e] = 1.0 / float(cp.sum())
        k_out = (
            _select_optimal_verify_len(
                step_p,
                min_k=min_k,
                alpha=alpha,
                is_split=is_split,
                cost_profile_ms=cost_profile_ms,
            )
            if step_p is not None
            else gamma
        )
        draft_ids = [int(cand_np[e, path[e]]) for e in range(k_out)]
        return (
            draft_ids,
            mx.array(cand_np[:k_out], dtype=mx.int32),
            mx.array(q_rows[:k_out], dtype=mx.float32),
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


def _load_safetensors_weights(drafter_dir: Path) -> tuple[dict[str, mx.array], Path | None]:
    """Load single-shard or sharded `.safetensors` weights from `drafter_dir`."""
    single = drafter_dir / "model.safetensors"
    if single.is_file():
        return mx.load(str(single)), single
    index_path = drafter_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors or model.safetensors.index.json in {drafter_dir}")
    idx = json.loads(index_path.read_text())
    weight_map: dict[str, str] = idx["weight_map"]
    loaded: dict[str, mx.array] = {}
    for shard_name in sorted(set(weight_map.values())):
        loaded.update(mx.load(str(drafter_dir / shard_name)))
    return loaded, None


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
    ) -> None:
        if linear_bits not in (4, 6, 8, 16):
            raise ValueError(f"linear_bits must be 4, 6, 8, or 16, got {linear_bits}")
        self.config = config
        self.bits = int(linear_bits)
        self._prefix_identity = uuid4().hex
        self.adaptive_verify = bool(adaptive_verify)
        self.cost_profile_ms = None if cost_profile_ms is None else np.asarray(cost_profile_ms, dtype=np.float64)
        self.shortlist = shortlist
        self.scale = config.head_dim**-0.5

        def _resolve_key(name: str) -> str:
            if name in weights:
                return name
            pref = f"model.{name}"
            if pref in weights:
                return pref
            raise KeyError(f"Missing DFlash2 weight tensor {name!r}")

        def _w(name: str) -> mx.array:
            key = _resolve_key(name)
            arr = weights[key]
            if key.endswith(".weight") and arr.dtype == mx.uint32:
                base = key[: -len(".weight")]
                if f"{base}.packed_sb" in weights and f"{base}.zp_lut" in weights:
                    zp = ZP16Scales(
                        packed_sb=weights[f"{base}.packed_sb"],
                        zp_lut=weights[f"{base}.zp_lut"],
                    )
                    sc, bi = decode_zp16(zp)
                    return mx.dequantize(arr, sc, bi, group_size=64, bits=4).astype(mx.bfloat16)
                if f"{base}.scales" in weights and f"{base}.biases" in weights:
                    sc = weights[f"{base}.scales"]
                    bi = weights[f"{base}.biases"]
                    # Infer `(bits, group_size)` from packed uint32 width vs scale group count.
                    n_groups = max(1, int(sc.shape[1]))
                    in_f_64 = n_groups * 64
                    bits_64 = (int(arr.shape[1]) * 32) // in_f_64 if in_f_64 > 0 else 4
                    if bits_64 in (2, 3, 4, 5, 6, 8) and (in_f_64 * bits_64) == int(arr.shape[1]) * 32:
                        return mx.dequantize(arr, sc, bi, group_size=64, bits=bits_64).astype(mx.bfloat16)
                    for gs in (32, 128):
                        in_f = n_groups * gs
                        if in_f > 0 and (int(arr.shape[1]) * 32) % in_f == 0:
                            b_inf = (int(arr.shape[1]) * 32) // in_f
                            if b_inf in (2, 3, 4, 5, 6, 8):
                                return mx.dequantize(arr, sc, bi, group_size=gs, bits=b_inf).astype(mx.bfloat16)
            return arr.astype(mx.bfloat16)

        self.fc = _quantize_linear(_w("fc.weight"), self.bits)
        self.hidden_norm = _w("hidden_norm.weight")
        self.norm = _w("norm.weight")

        q_size = config.q_size
        kv_size = config.kv_size
        to_eval: list[mx.array] = [self.hidden_norm, self.norm]
        to_eval.extend(self.fc[:3] if len(self.fc) == 4 else self.fc)

        self.layers: list[dict[str, Any]] = []
        for i in range(config.num_layers):
            lp = f"layers.{i}"
            q_w = _w(f"{lp}.self_attn.q_proj.weight")
            k_w = _w(f"{lp}.self_attn.k_proj.weight")
            v_w = _w(f"{lp}.self_attn.v_proj.weight")
            qkv_desc = _quantize_linear(mx.concatenate([q_w, k_w, v_w], axis=0), self.bits)
            kv_desc = _slice_linear_rows(qkv_desc, q_size, q_size + 2 * kv_size)

            gate_w = _w(f"{lp}.mlp.gate_proj.weight")
            up_w = _w(f"{lp}.mlp.up_proj.weight")
            gate_up_desc = _quantize_linear(mx.concatenate([gate_w, up_w], axis=0), self.bits)
            down_desc = _quantize_linear(_w(f"{lp}.mlp.down_proj.weight"), self.bits)
            o_desc = _quantize_linear(_w(f"{lp}.self_attn.o_proj.weight"), self.bits)

            blk: dict[str, Any] = {
                "input_layernorm": _w(f"{lp}.input_layernorm.weight"),
                "post_attention_layernorm": _w(f"{lp}.post_attention_layernorm.weight"),
                "q_norm": _w(f"{lp}.self_attn.q_norm.weight"),
                "k_norm": _w(f"{lp}.self_attn.k_norm.weight"),
                "qkv_proj": qkv_desc,
                "kv_proj": kv_desc,
                "o_proj": o_desc,
                "gate_up_proj": gate_up_desc,
                "down_proj": down_desc,
            }
            for arr in (blk["input_layernorm"], blk["post_attention_layernorm"], blk["q_norm"], blk["k_norm"]):
                to_eval.append(arr)
            for desc in (qkv_desc, o_desc, gate_up_desc, down_desc):
                to_eval.extend(desc[:3] if len(desc) == 4 else desc)

            if config.conv_kernel_size > 0:
                att_base = _w(f"{lp}.attention_conv.base_kernel")
                att_proj = _quantize_linear(_w(f"{lp}.attention_conv.kernel_projection.weight"), self.bits)
                mlp_base = _w(f"{lp}.mlp_conv.base_kernel")
                mlp_proj = _quantize_linear(_w(f"{lp}.mlp_conv.kernel_projection.weight"), self.bits)
                blk["att_conv_base"] = att_base
                blk["att_conv_proj"] = att_proj
                blk["mlp_conv_base"] = mlp_base
                blk["mlp_conv_proj"] = mlp_proj
                to_eval.extend([att_base, mlp_base])
                for desc in (att_proj, mlp_proj):
                    to_eval.extend(desc[:3] if len(desc) == 4 else desc)

            self.layers.append(blk)

        sel_hidden_proj = _w("candidate_selector.hidden_projection.weight")
        pred_key = _resolve_key("candidate_selector.predecessor_codebook")
        succ_key = _resolve_key("candidate_selector.successor_codebook")
        if safetensors_path is not None and codebook_bits == 0:
            self.selector = DFlash2MarkovSelector.from_safetensors(
                safetensors_path,
                hidden_proj=sel_hidden_proj,
                pred_key=pred_key,
                succ_key=succ_key,
                codebook_bits=0,
                top_k=config.selector_top_k,
            )
        else:
            self.selector = DFlash2MarkovSelector(
                sel_hidden_proj,
                pred_codebook=weights[pred_key],
                succ_codebook=weights[succ_key],
                codebook_bits=codebook_bits,
                top_k=config.selector_top_k,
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
        **kwargs: Any,
    ) -> DFlash2Runner:
        """Load a DFlash-2 drafter directory (`config.json` + `.safetensors`)."""
        p = Path(drafter_dir)
        raw_cfg = json.loads((p / "config.json").read_text())
        if config_overrides:
            raw_cfg = dict(raw_cfg)
            raw_cfg.update(config_overrides)
        cfg = DFlash2Config.from_dict(raw_cfg)
        weights, st_path = _load_safetensors_weights(p)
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
        return cls(
            cfg,
            weights,
            linear_bits=linear_bits,
            codebook_bits=codebook_bits,
            safetensors_path=st_path,
            target=target,
            shortlist=shortlist,
            native_hook=native_hook,
            **kwargs,
        )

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
        end_pos = pos0 + t
        if t > kv_cache.ring_cap:
            drop = t - kv_cache.ring_cap
            aux_hidden = aux_hidden[:, drop:, :]
            pos0 += drop
            t = kv_cache.ring_cap

        if self._native_bound and self._native_hook is not None and b == 1 and t <= self.config.block_size:
            self._native_hook.df2_append_kv(aux_hidden, kv_cache, pos0)
            if kv_cache.seen != end_pos:
                kv_cache.seen = end_pos
            return

        kv_cache._native_owned = False
        cfg = self.config
        ctx = self.project_target_hidden(aux_hidden)
        k_list: list[mx.array] = []
        v_list: list[mx.array] = []
        for blk in self.layers:
            kv = _apply_linear(ctx, blk["kv_proj"])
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

            qkv = _apply_linear(u, blk["qkv_proj"])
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
                att = _grouped_conv(
                    att,
                    att_out_coeff,
                    blk["att_conv_base"][1],
                    cfg.conv_kernel_size,
                    cfg.conv_num_groups,
                    cfg.conv_group_size,
                )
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

            m_out = _apply_linear(_swiglu_split(_apply_linear(m, blk["gate_up_proj"]), cfg.intermediate_size), blk["down_proj"])
            if mlp_out_coeff is not None:
                m_out = _grouped_conv(
                    m_out,
                    mlp_out_coeff,
                    blk["mlp_conv_base"][1],
                    cfg.conv_kernel_size,
                    cfg.conv_num_groups,
                    cfg.conv_group_size,
                )
            x = x + m_out

        return mx.fast.rms_norm(x, self.norm, cfg.rms_norm_eps)

    def _topk_candidates(
        self,
        pred_hidden: mx.array,
        target: Any,
        *,
        shortlist: DraftShortlist | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Score `[1, gamma, H]` through target `lm_head` -> `(cand_ids [gamma, K], unary_vals [gamma, K])`."""
        cfg = self.config
        k = cfg.selector_top_k
        head = getattr(target, "lm_head", None)
        sl = self.shortlist if shortlist is None else shortlist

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
            if sl is not None and sl.shortlist_size < int(logits.shape[-1]):
                logits = logits[:, : sl.shortlist_size] if sl.is_contiguous_prefix else logits[:, sl.token_ids]
                d_ids = None if sl.is_contiguous_prefix else sl.token_ids
        elif sl is not None and hasattr(head, "shortlist_logits"):
            logits_3d = head.shortlist_logits(pred_hidden, sl)
            logits = logits_3d[0] if logits_3d.ndim == 3 else logits_3d
            d_ids = None if sl.is_contiguous_prefix else sl.token_ids
        elif getattr(head, "can_wide_draft_vocab", False) or getattr(head, "can_draft_vocab", False):
            logits_3d, d_ids = head.draft_logits(pred_hidden, wide=getattr(head, "can_wide_draft_vocab", False))
            logits = logits_3d[0]
        else:
            raw_logits = head(pred_hidden)
            logits = raw_logits[0] if raw_logits.ndim == 3 else raw_logits
            if sl is not None and sl.shortlist_size < int(logits.shape[-1]):
                logits = logits[:, : sl.shortlist_size] if sl.is_contiguous_prefix else logits[:, sl.token_ids]
                d_ids = None if sl.is_contiguous_prefix else sl.token_ids

        v_eff = int(logits.shape[-1])
        k_eff = min(k, v_eff)
        local_ids = block_topk_indices(logits, k_eff) if v_eff > k_eff else None
        if local_ids is None:
            if k_eff < v_eff:
                local_ids = mx.argpartition(-logits, k_eff, axis=-1)[:, :k_eff]
            else:
                local_ids = mx.broadcast_to(mx.arange(v_eff, dtype=mx.int32)[None, :], (int(logits.shape[0]), v_eff))
        vals = mx.take_along_axis(logits, local_ids, axis=-1)
        cand_ids = d_ids[local_ids] if d_ids is not None else local_ids

        vals_f32 = apply_logit_postprocess(
            vals,
            output_multiplier=cfg.effective_output_multiplier,
            softcap=cfg.effective_softcap,
        )
        return cand_ids.astype(mx.int32), vals_f32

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
        shortlist: DraftShortlist | None = None,
        fused_sync: tuple[Any, ...] | None = None,
    ) -> tuple[list[int], mx.array | None, mx.array | None]:
        """Run one parallel DFlash-2 block pass and walk the Markov selector lattice.

        Returns `(draft_ids, cand_ids_mx, q_rows_mx)` where `cand_ids_mx` and `q_rows_mx`
        are `None` when `sampling=False`.
        """
        blk_len = self.config.block_size
        if max_draft is not None and int(max_draft) < blk_len - 1:
            blk_len = max(1, int(max_draft)) + 1
        gamma = blk_len - 1
        if gamma <= 0:
            return [], None, None

        is_b1 = (anchor_emb is None) or (int(anchor_emb.shape[0]) == 1)
        if self._native_bound and self._native_hook is not None and is_b1:
            u_mx = mx.random.uniform(shape=(gamma,), key=key, stream=mx.cpu) if sampling else None
            if fused_sync is not None and hasattr(self._native_hook, "df2_sync_propose"):
                cand_np, scores_np = self._native_hook.df2_sync_propose(*fused_sync, kv_cache, anchor_id, blk_len)
            else:
                cand_np, scores_np = self._native_hook.df2_propose(anchor_id, anchor_emb, kv_cache, blk_len)
            if u_mx is not None:
                mx.eval(u_mx)
        else:
            if anchor_emb is None:
                tgt = target if target is not None else self._target
                anchor_emb = _lookup_token_embedding(tgt, anchor_id)
            h_draft = self.forward_block(anchor_emb, kv_cache, target=target, block_size=blk_len)
            pred_hidden = h_draft[:, 1:, :]
            cand_ids, unary_vals = self._topk_candidates(pred_hidden, target, shortlist=shortlist)
            u_mx = mx.random.uniform(shape=(gamma,), key=key) if sampling else None
            extra_eval = (u_mx,) if u_mx is not None else ()
            cand_np, scores_np = self.selector.score_lattice(
                pred_hidden, cand_ids, unary_vals, anchor_id, extra_eval=extra_eval
            )

        is_split = bool(getattr(target, "is_split", False))
        return self.selector.select_path(
            cand_np,
            scores_np,
            sampling=sampling,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            u_draws=None if u_mx is None else np.asarray(u_mx, dtype=np.float64),
            adaptive=bool(adaptive and self.adaptive_verify),
            is_split=is_split,
            cost_profile_ms=self.cost_profile_ms,
        )


__all__ = [
    "DFlash2Cache",
    "DFlash2Config",
    "DFlash2MarkovSelector",
    "DFlash2NativeHook",
    "DFlash2Runner",
    "DraftShortlist",
    "_apply_nucleus_topk_np",
    "_grouped_conv",
    "_select_optimal_verify_len",
    "_verify_cost_profile",
    "apply_logit_postprocess",
    "build_shortlist",
]
