"""DFlash2 parallel block-diffusion speculative drafter for Qwen4 on Apple Silicon MLX."""
from __future__ import annotations

import itertools
import json
import mmap
import os
import struct
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from ..common.topk import block_topk_indices
from .cache import _grown_capacity, _pad_capacity

_DF2_CACHE_UID_GEN = itertools.count(1)

QWEN4_DFLASH2_REPO = "incoai/Qwen4-35B-A3B-DFlash2"
_RING_ROLLBACK_SLACK = 16
# Measured M6 cycle cost profiles (draft + target verify) for verify lengths k=1..7 (T=2..8).
_DFLASH2_CYCLE_COST_MS = np.array([33.0, 35.5, 38.5, 42.0, 46.0, 49.5, 50.5], dtype=np.float64)
_DFLASH2_SPLIT_CYCLE_COST_MS = np.array([72.0, 92.0, 112.0, 134.0, 158.0, 182.0, 206.0], dtype=np.float64)


def _use_adaptive_verify() -> bool:
    return os.environ.get("LAMQ_QWEN4_DFLASH2_ADAPTIVE_VERIFY", "1").strip().lower() not in ("0", "false", "no", "off")


def _verify_cost_profile(gamma: int, *, is_split: bool = False) -> np.ndarray:
    base = _DFLASH2_SPLIT_CYCLE_COST_MS if is_split else _DFLASH2_CYCLE_COST_MS
    if gamma <= base.shape[0]:
        return base[:gamma]
    step = 24.0 if is_split else 3.5
    extra = np.arange(1, gamma - base.shape[0] + 1, dtype=np.float64) * step
    return np.concatenate([base, base[-1] + extra])


def _select_optimal_verify_len(
    step_probs: np.ndarray,
    *,
    min_k: int = 2,
    alpha: float = 1.4,
    is_split: bool = False,
) -> int:
    """Pick verify length `k* in [min_k..gamma]` maximising expected tokens/ms under measured verify costs."""
    gamma = int(step_probs.shape[0])
    if gamma <= min_k:
        return gamma
    surv = np.cumprod(np.power(np.clip(step_probs, 1e-6, 1.0), alpha))
    exp_toks = 1.0 + np.cumsum(surv)
    rates = exp_toks / _verify_cost_profile(gamma, is_split=is_split)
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


def _parse_dflash2_bits() -> int:
    raw = os.environ.get("LAMQ_QWEN4_DFLASH2_BITS", "6").strip()
    bits = int(raw)
    if bits not in (4, 6, 8, 16):
        raise ValueError(f"LAMQ_QWEN4_DFLASH2_BITS must be 4, 6, 8, or 16, got {raw!r}")
    return bits


def _parse_codebook_bits(selector_rank: int) -> int:
    """Resolve selector codebook storage: `0` (mmap), `4` (Q4 GPU), `8` (Q8 GPU), or `16` (BF16 GPU)."""
    raw_bits = os.environ.get("LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS", "").strip()
    if raw_bits:
        bits = int(raw_bits)
        if bits not in (0, 4, 8, 16):
            raise ValueError(f"LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS must be 0, 4, 8, or 16, got {raw_bits!r}")
    else:
        raw_gpu = os.environ.get("LAMQ_QWEN4_DFLASH2_GPU_CODEBOOKS", "").strip().lower()
        if raw_gpu in ("0", "false", "no", "off"):
            return 0
        if raw_gpu in ("1", "true", "yes", "on"):
            bits = 16
        else:
            mem = apple_silicon_memory_bytes()
            bits = 8 if mem >= HIGH_RAM_BYTES else 4
    if bits in (4, 8) and (mx.default_device() != mx.gpu or selector_rank % 64 != 0):
        return 16
    return bits


def _use_draft_vocab_candidates() -> str:
    """Return `'wide'` (default, 11-bucket 131K), `'std'` (explicit `1`), or `'full'` (`0`)."""
    raw = os.environ.get("LAMQ_QWEN4_DFLASH2_DRAFT_VOCAB", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "full"
    if raw in ("1", "true", "yes", "on"):
        return "std"
    return "wide"


def _quantize_linear(weight_bf16: mx.array, bits: int) -> tuple[Any, ...]:
    """Return a compact linear descriptor: either `(wq, sc, bi, bits)` or `(w_bf16,)`."""
    if bits in (4, 6, 8) and mx.default_device() == mx.gpu and weight_bf16.shape[-1] % 64 == 0:
        wq, sc, bi = mx.quantize(weight_bf16, group_size=64, bits=bits)
        return (wq, sc, bi, bits)
    return (weight_bf16,)


def _slice_linear_rows(desc: tuple[Any, ...], start: int, end: int) -> tuple[Any, ...]:
    """Zero-copy row slice of a plain or row-wise MLX-quantized linear weight."""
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


class _MmapBF16Table:
    """Zero-Metal-RAM `mmap` row lookup directly into a BF16 `.safetensors` tensor."""

    def __init__(self, path: Path, byte_offset: int, rows: int, cols: int):
        self._fd = os.open(str(path), os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        self._arr = np.frombuffer(self._mm, dtype=np.uint16, offset=byte_offset, count=rows * cols).reshape(rows, cols)

    def gather_mx(self, ids_np: np.ndarray) -> mx.array:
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


class Qwen4DFlash2CacheMLX:
    """Bounded sliding-window ring KV cache for `Qwen4DFlash2MLX` (<= 10.6 MB even at 256K)."""

    is_dflash2_cache = True

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        window: int = 2048,
        max_seq: int = 2048,
    ):
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.window = int(window)
        self.ring_cap = self.window + _RING_ROLLBACK_SLACK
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

    def pending_kv_bytes(self, needed: int, batch_size: int = 1) -> int:
        target_cap = min(self.ring_cap, max(self.cap, int(needed)))
        if target_cap > self.cap:
            target_cap = min(self.ring_cap, _grown_capacity(self.cap, target_cap))
        rows = max(0, batch_size * target_cap - self.k[0].shape[0] * self.cap)
        return rows * self.n_layers * self.n_kv_heads * self.head_dim * 4

    def ensure_capacity(self, needed: int, batch_size: int | None = None) -> None:
        if batch_size is not None and self.k[0].shape[0] != batch_size:
            if self.seen:
                raise ValueError("DFlash2 cache batch size changed during inference")
            self.cap = min(self.ring_cap, max(self.cap, int(needed)))
            shape = (batch_size, self.n_kv_heads, self.cap, self.head_dim)
            self.k = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
            self.v = [mx.zeros(shape, mx.bfloat16) for _ in range(self.n_layers)]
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
        if start_pos != self.seen:
            # Prefill can skip early prompt chunks beyond the sliding window.
            if start_pos < self.seen:
                raise ValueError(f"DFlash2 cache append start_pos={start_pos} < seen={self.seen}")
        end_pos = start_pos + t
        # Only retain the last `ring_cap` positions if an oversized chunk is passed.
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
            # Ensure full ring allocation before wrapping.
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

        # Fast contiguous causal path whenever all seen tokens fit inside the sliding window.
        if seen <= self.cap and (seen + block_size) <= self.window:
            k_ctx = [self.k[li][:, :, :seen, :] for li in range(self.n_layers)]
            v_ctx = [self.v[li][:, :, :seen, :] for li in range(self.n_layers)]
            return k_ctx, v_ctx, ("causal" if is_causal else None)

        # Sliding-window path: read directly from the ring (zero 10 MB reorder copy)
        # and mask each slot by its exact absolute position `k_pos > q_pos - window`.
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

    def pending_arrays(self):
        return [*self.k, *self.v]

    def truncate(self, pos: int) -> None:
        if not 0 <= pos <= self.seen:
            raise ValueError(f"Cannot truncate DFlash2 cache from {self.seen} to {pos}")
        if self.seen > self.ring_cap and (self.seen - pos) > _RING_ROLLBACK_SLACK:
            raise ValueError(
                f"Cannot truncate wrapped DFlash2 ring by {self.seen - pos} > {_RING_ROLLBACK_SLACK} tokens"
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
        self.rope_delta = int(snap.get("rope_delta", 0))
        self.last_hidden = None
        ks = snap["k"]
        vs = snap["v"]
        self.seen = 0
        if seen == 0 or not ks or int(ks[0].shape[2]) == 0:
            self.clear()
            self.seen = seen
            self.rope_delta = int(snap.get("rope_delta", 0))
            return
        count = int(ks[0].shape[2])
        start_pos = seen - count
        self.clear()
        self.append_kv(ks, vs, start_pos)
        self.rope_delta = int(snap.get("rope_delta", 0))


class Qwen4DFlash2MLX:
    """5-layer DFlash2 block-diffusion parallel drafter with dynamic conv & bilinear path selector."""

    is_dflash2 = True
    needs_wide_hidden = False

    def __init__(self, drafter_dir: str | Path, target: Any = None):
        p = Path(drafter_dir)
        self.packed_dir = p
        self._prefix_identity = uuid4().hex
        self.cfg = json.loads((p / "config.json").read_text())
        dc = self.cfg.get("dflash_config") or {}

        self.hidden_size = int(self.cfg["hidden_size"])
        self.vocab_size = int(self.cfg["vocab_size"])
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv_heads = int(self.cfg.get("num_key_value_heads", self.n_heads))
        self.head_dim = int(self.cfg.get("head_dim", self.hidden_size // self.n_heads))
        self.inter_size = int(self.cfg["intermediate_size"])
        self.rms_norm_eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.cfg.get("rope_theta", 10_000_000.0))
        self.is_causal = bool(self.cfg.get("is_causal", True))
        self.sliding_window = int(self.cfg.get("sliding_window") or 2048)

        cfg_block = int(dc.get("block_size") or self.cfg.get("block_size") or 8)
        env_block = os.environ.get("LAMQ_QWEN4_DFLASH2_BLOCK_SIZE", "").strip()
        self.block_size = int(env_block) if env_block else cfg_block
        if self.block_size < 2:
            raise ValueError(f"DFlash2 block_size must be >= 2, got {self.block_size}")
        self.default_draft_steps = self.block_size - 1

        self.target_layer_ids = tuple(int(i) for i in dc["target_layer_ids"])
        self.mask_token_id = int(dc["mask_token_id"])
        self.conv_taps = int(dc.get("conv_kernel_size") or 0)
        self.conv_group_size = int(dc.get("conv_group_size") or 16)
        self.conv_num_groups = self.hidden_size // self.conv_group_size if self.conv_taps else 0
        self.selector_rank = int(dc.get("selector_rank") or 256)
        self.selector_top_k = int(dc.get("selector_top_k") or 16)
        self.output_multiplier = float(dc.get("output_multiplier") or 1.0)
        softcap = dc.get("final_logit_softcapping")
        self.final_logit_softcapping = None if softcap is None else float(softcap)

        self.bits = _parse_dflash2_bits()
        self.use_draft_vocab_candidates = _use_draft_vocab_candidates()
        self.adaptive_verify = _use_adaptive_verify()
        self.codebook_bits = _parse_codebook_bits(self.selector_rank)
        self._gpu_codebooks = self.codebook_bits > 0
        self._mmap_tables: list[_MmapBF16Table] = []
        self._pred_table_mmap: _MmapBF16Table | None = None
        self._succ_table_mmap: _MmapBF16Table | None = None
        self._pred_table_gpu: mx.array | None = None
        self._succ_table_gpu: mx.array | None = None
        self._pred_table_q: tuple[mx.array, mx.array, mx.array, int] | None = None
        self._succ_table_q: tuple[mx.array, mx.array, mx.array, int] | None = None

        st_path = p / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing DFlash2 weights file: {st_path}")

        with open(st_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        hdr.pop("__metadata__", None)

        def _resolve_key(name: str) -> str:
            if name in hdr:
                return name
            pref = f"model.{name}"
            if pref in hdr:
                return pref
            raise KeyError(f"Missing DFlash2 tensor {name!r} in {st_path}")

        # Load only non-codebook weights into MLX when codebooks are mmap-streamed.
        all_weights = mx.load(str(st_path))

        def _w(name: str) -> mx.array:
            return all_weights[_resolve_key(name)].astype(mx.bfloat16)

        self.fc = _quantize_linear(_w("fc.weight"), self.bits)
        self.hidden_norm = _w("hidden_norm.weight")
        self.norm = _w("norm.weight")

        q_size = self.n_heads * self.head_dim
        self.q_size = q_size
        self.kv_size = self.n_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5

        self.layers: list[dict[str, Any]] = []
        to_eval: list[mx.array] = [self.hidden_norm, self.norm]
        if len(self.fc) == 4:
            to_eval.extend(self.fc[:3])
        else:
            to_eval.append(self.fc[0])

        for i in range(self.n_layers):
            lp = f"layers.{i}"
            q_w = _w(f"{lp}.self_attn.q_proj.weight")
            k_w = _w(f"{lp}.self_attn.k_proj.weight")
            v_w = _w(f"{lp}.self_attn.v_proj.weight")
            qkv_desc = _quantize_linear(mx.concatenate([q_w, k_w, v_w], axis=0), self.bits)
            kv_desc = _slice_linear_rows(qkv_desc, q_size, q_size + 2 * self.kv_size)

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

            if self.conv_taps > 0:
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

        self.sel_hidden_proj = _w("candidate_selector.hidden_projection.weight")
        to_eval.append(self.sel_hidden_proj)

        pred_key = _resolve_key("candidate_selector.predecessor_codebook")
        succ_key = _resolve_key("candidate_selector.successor_codebook")
        if self.codebook_bits in (4, 8):
            pq = mx.quantize(all_weights[pred_key].astype(mx.bfloat16), group_size=64, bits=self.codebook_bits)
            sq = mx.quantize(all_weights[succ_key].astype(mx.bfloat16), group_size=64, bits=self.codebook_bits)
            self._pred_table_q = (*pq, self.codebook_bits)
            self._succ_table_q = (*sq, self.codebook_bits)
            to_eval.extend([*pq, *sq])
        elif self.codebook_bits == 16:
            self._pred_table_gpu = all_weights[pred_key].astype(mx.bfloat16)
            self._succ_table_gpu = all_weights[succ_key].astype(mx.bfloat16)
            to_eval.extend([self._pred_table_gpu, self._succ_table_gpu])
        else:
            for attr, key_name in (("_pred_table_mmap", pred_key), ("_succ_table_mmap", succ_key)):
                meta = hdr[key_name]
                if meta["dtype"] != "BF16":
                    raise ValueError(f"Expected BF16 codebook for {key_name}, got {meta['dtype']}")
                rows, cols = int(meta["shape"][0]), int(meta["shape"][1])
                off = data_base + int(meta["data_offsets"][0])
                tbl = _MmapBF16Table(st_path, off, rows, cols)
                setattr(self, attr, tbl)
                self._mmap_tables.append(tbl)

        del all_weights
        mx.eval(*to_eval)
        mx.clear_cache()
        self._target = target
        self._native_checked = False
        self._native_engine = None
        if target is not None and hasattr(target, "embed"):
            # Pre-cache the mask token embedding once (~4 KB) to skip mmap lookups on mask slots.
            mask_np = np.array([[self.mask_token_id]], dtype=np.int64)
            if target.embed._gpu_dense is not None:
                self._mask_emb = target.embed.lookup_gpu(mx.array(mask_np, dtype=mx.int32))
            else:
                self._mask_emb = target.embed.lookup_np(mask_np)
            mx.eval(self._mask_emb)
        else:
            self._mask_emb = None

    def close(self) -> None:
        if self._native_engine is not None and hasattr(self._native_engine, "unbind_dflash2"):
            try:
                self._native_engine.unbind_dflash2()
            except Exception:
                pass
        self._native_engine = None
        self._native_checked = False
        for tbl in self._mmap_tables:
            tbl.close()
        self._mmap_tables.clear()
        self._pred_table_mmap = None
        self._succ_table_mmap = None

    def make_cache(self, max_seq: int = 2048) -> Qwen4DFlash2CacheMLX:
        return Qwen4DFlash2CacheMLX(
            self.n_layers,
            self.n_kv_heads,
            self.head_dim,
            window=self.sliding_window,
            max_seq=max_seq,
        )

    def _get_native_engine(self, target: Any = None):
        if not self._native_checked:
            self._native_checked = True
            tgt = target if target is not None else self._target
            t_eng = (
                tgt._get_native_drafter_engine()
                if (tgt is not None and hasattr(tgt, "_get_native_drafter_engine"))
                else (tgt._get_native_engine() if (tgt is not None and hasattr(tgt, "_get_native_engine")) else None)
            )
            if t_eng is not None and t_eng.bind_dflash2(self):
                self._native_engine = t_eng
        return self._native_engine

    def project_target_hidden(self, aux_hidden: mx.array) -> mx.array:
        """Project concatenated target-layer features `[B, T, 5*H]` -> `[B, T, H]`."""
        proj = _apply_linear(aux_hidden, self.fc)
        return mx.fast.rms_norm(proj, self.hidden_norm, self.rms_norm_eps)

    def append_target_hidden(
        self,
        aux_hidden: mx.array,
        kv_cache: Qwen4DFlash2CacheMLX,
        *,
        start_pos: int | None = None,
    ) -> None:
        """Project committed target aux hidden states and write K/V into the sliding-window ring."""
        b, t, _ = aux_hidden.shape
        if t <= 0:
            return
        pos0 = kv_cache.seen if start_pos is None else int(start_pos)
        end_pos = pos0 + t
        # Skip computing projections for tokens already outside the sliding window.
        if t > kv_cache.ring_cap:
            drop = t - kv_cache.ring_cap
            aux_hidden = aux_hidden[:, drop:, :]
            pos0 += drop
            t = kv_cache.ring_cap
        if b == 1 and 1 <= t <= 8:
            native_eng = self._get_native_engine()
            if native_eng is not None:
                native_eng.df2_append_kv(aux_hidden, kv_cache, pos0)
                assert kv_cache.seen == end_pos
                return
        kv_cache._native_owned = False
        ctx = self.project_target_hidden(aux_hidden)
        k_list: list[mx.array] = []
        v_list: list[mx.array] = []
        for blk in self.layers:
            kv = _apply_linear(ctx, blk["kv_proj"])
            k = kv[..., : self.kv_size].reshape(b, t, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = kv[..., self.kv_size :].reshape(b, t, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, blk["k_norm"], self.rms_norm_eps)
            k = mx.fast.rope(
                k,
                dims=self.head_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=pos0 + kv_cache.rope_delta,
            )
            k_list.append(k)
            v_list.append(v)
        kv_cache.append_kv(k_list, v_list, pos0)
        assert kv_cache.seen == end_pos

    def forward_block(
        self,
        anchor_emb: mx.array,
        kv_cache: Qwen4DFlash2CacheMLX,
        *,
        target: Any = None,
        block_size: int | None = None,
    ) -> mx.array:
        """Run all 5 DFlash2 layers in parallel over `[anchor_emb, mask_emb, ...]` -> `[B, block_size, H]`."""
        blk_len = self.block_size if block_size is None else int(block_size)
        b = int(anchor_emb.shape[0])
        if self._mask_emb is not None:
            mask_emb = self._mask_emb
        elif target is not None and hasattr(target, "embed"):
            mask_np = np.array([[self.mask_token_id]], dtype=np.int64)
            mask_emb = (
                target.embed.lookup_gpu(mx.array(mask_np, dtype=mx.int32))
                if target.embed._gpu_dense is not None
                else target.embed.lookup_np(mask_np)
            )
            self._mask_emb = mask_emb
        else:
            raise ValueError("DFlash2 requires mask token embedding from target model")
        if blk_len > 1:
            masks = mx.broadcast_to(mask_emb, (b, blk_len - 1, self.hidden_size))
            x = mx.concatenate([anchor_emb, masks], axis=1)
        else:
            x = anchor_emb

        pos0 = kv_cache.seen
        rope_off = pos0 + kv_cache.rope_delta
        k_ctx_list, v_ctx_list, attn_mask = kv_cache.get_ctx_kv_and_mask(blk_len, is_causal=self.is_causal)

        for li, blk in enumerate(self.layers):
            u = mx.fast.rms_norm(x, blk["input_layernorm"], self.rms_norm_eps)
            att_out_coeff: mx.array | None = None
            if self.conv_taps > 0:
                att_coeffs = _apply_linear(u, blk["att_conv_proj"]).reshape(
                    b, blk_len, 2, self.conv_taps, self.conv_num_groups
                )
                u = _grouped_conv(
                    u,
                    att_coeffs[:, :, 0],
                    blk["att_conv_base"][0],
                    self.conv_taps,
                    self.conv_num_groups,
                    self.conv_group_size,
                )
                att_out_coeff = att_coeffs[:, :, 1]

            qkv = _apply_linear(u, blk["qkv_proj"])
            q = qkv[..., : self.q_size].reshape(b, blk_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k_blk = qkv[..., self.q_size : self.q_size + self.kv_size].reshape(
                b, blk_len, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)
            v_blk = qkv[..., self.q_size + self.kv_size :].reshape(
                b, blk_len, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)

            q = mx.fast.rms_norm(q, blk["q_norm"], self.rms_norm_eps)
            k_blk = mx.fast.rms_norm(k_blk, blk["k_norm"], self.rms_norm_eps)
            q = mx.fast.rope(q, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=rope_off)
            k_blk = mx.fast.rope(
                k_blk, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=rope_off
            )

            k_ctx = k_ctx_list[li]
            if k_ctx.shape[2] > 0:
                k_all = mx.concatenate([k_ctx, k_blk], axis=2)
                v_all = mx.concatenate([v_ctx_list[li], v_blk], axis=2)
            else:
                k_all, v_all = k_blk, v_blk

            att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=attn_mask)
            att = att.transpose(0, 2, 1, 3).reshape(b, blk_len, self.q_size)
            att = _apply_linear(att, blk["o_proj"])
            if att_out_coeff is not None:
                att = _grouped_conv(
                    att,
                    att_out_coeff,
                    blk["att_conv_base"][1],
                    self.conv_taps,
                    self.conv_num_groups,
                    self.conv_group_size,
                )
            x = x + att

            m = mx.fast.rms_norm(x, blk["post_attention_layernorm"], self.rms_norm_eps)
            mlp_out_coeff: mx.array | None = None
            if self.conv_taps > 0:
                mlp_coeffs = _apply_linear(m, blk["mlp_conv_proj"]).reshape(
                    b, blk_len, 2, self.conv_taps, self.conv_num_groups
                )
                m = _grouped_conv(
                    m,
                    mlp_coeffs[:, :, 0],
                    blk["mlp_conv_base"][0],
                    self.conv_taps,
                    self.conv_num_groups,
                    self.conv_group_size,
                )
                mlp_out_coeff = mlp_coeffs[:, :, 1]

            m_out = _apply_linear(_swiglu_split(_apply_linear(m, blk["gate_up_proj"]), self.inter_size), blk["down_proj"])
            if mlp_out_coeff is not None:
                m_out = _grouped_conv(
                    m_out,
                    mlp_out_coeff,
                    blk["mlp_conv_base"][1],
                    self.conv_taps,
                    self.conv_num_groups,
                    self.conv_group_size,
                )
            x = x + m_out

        return mx.fast.rms_norm(x, self.norm, self.rms_norm_eps)

    def _topk_candidates(self, pred_hidden: mx.array, target: Any) -> tuple[mx.array, mx.array]:
        """Project `[1, gamma, H]` through target `lm_head` -> `(cand_ids [gamma, K], unary_vals [gamma, K])`."""
        k = self.selector_top_k
        head = target.lm_head
        use_wide = self.use_draft_vocab_candidates == "wide" and getattr(head, "can_wide_draft_vocab", False)
        use_std = self.use_draft_vocab_candidates == "std" and (
            getattr(head, "can_wide_draft_vocab", False) or getattr(head, "can_draft_vocab", False)
        )
        if use_wide or use_std:
            logits_3d, d_ids = head.draft_logits(pred_hidden, wide=True)
            logits = logits_3d[0]
            local_ids = block_topk_indices(logits, k)
            if local_ids is None:
                local_ids = mx.argpartition(-logits, k, axis=-1)[:, :k]
            vals = mx.take_along_axis(logits, local_ids, axis=-1)
            cand_ids = d_ids[local_ids]
        else:
            logits = head(pred_hidden)[0]
            cand_ids = block_topk_indices(logits, k)
            if cand_ids is None:
                cand_ids = mx.argpartition(-logits, k, axis=-1)[:, :k]
            vals = mx.take_along_axis(logits, cand_ids, axis=-1)

        vals_f32 = vals.astype(mx.float32)
        if self.output_multiplier != 1.0:
            vals_f32 = vals_f32 * self.output_multiplier
        if self.final_logit_softcapping is not None:
            sc = self.final_logit_softcapping
            vals_f32 = mx.tanh(vals_f32 / sc) * sc
        return cand_ids.astype(mx.int32), vals_f32

    def _gather_codebook_gpu(
        self,
        ids: mx.array,
        dense: mx.array | None,
        quant: tuple[mx.array, mx.array, mx.array, int] | None,
    ) -> mx.array:
        if quant is not None:
            wq, sc, bi, bits = quant
            return mx.dequantize(wq[ids], sc[ids], bi[ids], group_size=64, bits=bits)
        assert dense is not None
        return dense[ids]

    def _score_lattice(
        self,
        pred_hidden: mx.array,
        cand_ids: mx.array,
        unary_vals: mx.array,
        anchor_id: int,
        *,
        extra_eval: tuple[mx.array, ...] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build `[gamma, K, K]` bilinear transition scores and return `(cand_ids_np, scores_np)`."""
        gamma, k = int(cand_ids.shape[0]), int(cand_ids.shape[1])
        h_sel = (pred_hidden[0] @ self.sel_hidden_proj.T).astype(mx.bfloat16)  # [gamma, R]

        if self._gpu_codebooks:
            keys = self._gather_codebook_gpu(cand_ids, self._succ_table_gpu, self._succ_table_q)  # [gamma, K, R]
            anchor_row = mx.full((1, k), int(anchor_id), dtype=mx.int32)
            pred_ids = mx.concatenate([anchor_row, cand_ids[:-1]], axis=0) if gamma > 1 else anchor_row
            preds = self._gather_codebook_gpu(pred_ids, self._pred_table_gpu, self._pred_table_q)  # [gamma, K, R]
            inter = preds * h_sel[:, None, :]
            trans = (inter @ keys.swapaxes(-1, -2)).astype(mx.float32)
            scores = unary_vals[:, None, :] + trans
            mx.eval(cand_ids, scores, *extra_eval)
            return np.asarray(cand_ids, dtype=np.int64), np.asarray(scores, dtype=np.float32)

        assert self._pred_table_mmap is not None and self._succ_table_mmap is not None
        mx.eval(cand_ids, unary_vals, h_sel, *extra_eval)
        cand_np = np.asarray(cand_ids, dtype=np.int64)
        unary_np = np.asarray(unary_vals, dtype=np.float32)
        h_sel_np = np.asarray(h_sel.astype(mx.float32), dtype=np.float32)  # [gamma, R]

        keys_mx = self._succ_table_mmap.gather_mx(cand_np)  # [gamma, K, R] BF16
        # For slot 0, predecessor is the single anchor token; for slots 1..gamma-1, cand_np[:-1].
        keys_np = np.asarray(keys_mx.astype(mx.float32), dtype=np.float32)
        pred_anchor = np.asarray(
            self._pred_table_mmap.gather_mx(np.array([int(anchor_id)], dtype=np.int64)).astype(mx.float32),
            dtype=np.float32,
        )  # [1, R]
        scores_np = np.empty((gamma, k, k), dtype=np.float32)
        # Slot 0: row 0 uses anchor_id (all rows identical; sample_path reads scores[0, 0]).
        ctx0 = pred_anchor[0] * h_sel_np[0]  # [R]
        scores_np[0, :] = unary_np[0][None, :] + (ctx0 @ keys_np[0].T)[None, :]
        if gamma > 1:
            preds_rest = np.asarray(
                self._pred_table_mmap.gather_mx(cand_np[:-1]).astype(mx.float32), dtype=np.float32
            )  # [gamma-1, K, R]
            inter = preds_rest * h_sel_np[1:, None, :]  # [gamma-1, K, R]
            trans = np.einsum("lpr,lcr->lpc", inter, keys_np[1:], optimize=True)
            scores_np[1:] = unary_np[1:, None, :] + trans
        return cand_np, scores_np

    def propose_block(
        self,
        anchor_id: int,
        anchor_emb: mx.array | None,
        kv_cache: Qwen4DFlash2CacheMLX,
        target: Any,
        *,
        sampling: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        key: mx.array | None = None,
        max_draft: int | None = None,
        adaptive: bool = False,
        short_cand: list[int] | None = None,
        short_gate_prob: float = 0.25,
        lookup_cands: list[tuple[int, int, list[int], float]] | None = None,
        meta_out: dict[str, Any] | None = None,
        fused_sync: tuple[Any, bool, int, int] | tuple[Any, bool, int, int, mx.array | None] | None = None,
    ) -> tuple[list[int], mx.array | None, mx.array | None]:
        """Run one parallel DFlash2 block pass and walk the candidate path selector.

        Returns `(draft_ids, cand_ids_mx, q_rows_mx)`. When `sampling=False`, `cand_ids_mx`
        and `q_rows_mx` are `None`. When `adaptive=True`, truncates the verify slice to
        the throughput-optimal prefix length `k* in [2..gamma]` using selector confidence.
        """
        blk_len = self.block_size
        if max_draft is not None and max_draft < blk_len - 1:
            blk_len = max(1, int(max_draft)) + 1
        gamma = blk_len - 1
        if gamma <= 0:
            return [], None, None

        is_b1 = (anchor_emb is None) or (int(anchor_emb.shape[0]) == 1)
        native_eng = self._get_native_engine(target) if (is_b1 and blk_len <= 8) else None
        if native_eng is not None:
            u_mx = mx.random.uniform(shape=(gamma,), key=key, stream=mx.cpu) if sampling else None
            if fused_sync is not None:
                if len(fused_sync) == 5:
                    tgt_cache, do_rb, n_keep, start_pos, aux_hidden = fused_sync
                else:
                    tgt_cache, do_rb, n_keep, start_pos = fused_sync
                    aux_hidden = None
                cand_np, scores_np = native_eng.df2_sync_propose(
                    tgt_cache, kv_cache, anchor_id, blk_len,
                    do_rollback=do_rb, n_keep=n_keep, start_pos=start_pos,
                    aux_hidden=aux_hidden,
                )
            else:
                cand_np, scores_np = native_eng.df2_propose(anchor_id, anchor_emb, kv_cache, blk_len)
            if u_mx is not None:
                mx.eval(u_mx)
        else:
            assert anchor_emb is not None
            h_draft = self.forward_block(anchor_emb, kv_cache, target=target, block_size=blk_len)
            pred_hidden = h_draft[:, 1:, :]  # [1, gamma, H]
            cand_ids, unary_vals = self._topk_candidates(pred_hidden, target)
            u_mx = mx.random.uniform(shape=(gamma,), key=key) if sampling else None
            extra_eval = (u_mx,) if u_mx is not None else ()
            cand_np, scores_np = self._score_lattice(
                pred_hidden, cand_ids, unary_vals, anchor_id, extra_eval=extra_eval
            )
        do_adapt = bool(adaptive and self.adaptive_verify and gamma > 2)
        is_split = bool(getattr(target, "is_split", False))

        # Optional multi-branch or legacy short-suffix prompt-lookup gate using DFlash2 slot-0 probs.
        if lookup_cands or short_cand:
            r0 = scores_np[0, 0].astype(np.float64)
            t_gate = max(float(temp), 1.0) if sampling else 1.0
            r0 = (r0 - np.max(r0)) / t_gate
            p0_vec = np.exp(r0)
            p0_vec /= p0_vec.sum()
            chosen_span: list[int] | None = None
            chosen_mlen = 0
            chosen_ep = 0
            if lookup_cands:
                best_pr = -1.0
                for mlen, ep, sp, p_th in lookup_cands:
                    if not sp:
                        continue
                    hits = np.nonzero(cand_np[0] == int(sp[0]))[0]
                    if hits.size == 0:
                        continue
                    h_idx = int(hits[0])
                    pr = float(p0_vec[h_idx])
                    rk = int(np.sum(p0_vec > pr))
                    passes = (pr >= p_th) if sampling else (rk == 0 or (rk < 3 and pr >= p_th))
                    if passes and pr > best_pr:
                        best_pr = pr
                        chosen_span = list(sp)
                        chosen_mlen = int(mlen)
                        chosen_ep = int(ep)
            elif short_cand:
                hits = np.nonzero(cand_np[0] == int(short_cand[0]))[0]
                if hits.size > 0 and float(p0_vec[int(hits[0])]) >= short_gate_prob:
                    chosen_span = list(short_cand)
            accepted_short = chosen_span is not None
            if meta_out is not None:
                meta_out["short_accepted"] = accepted_short
                meta_out["short_rejected"] = not accepted_short
                meta_out["chosen_mlen"] = chosen_mlen
                meta_out["chosen_ep"] = chosen_ep
            if accepted_short and chosen_span is not None:
                return chosen_span, None, None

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
            k_out = _select_optimal_verify_len(step_p, is_split=is_split) if step_p is not None else gamma
            draft_ids = [int(cand_np[e, path[e]]) for e in range(k_out)]
            return draft_ids, None, None

        t_safe = max(float(temp), 1e-5)
        assert u_mx is not None
        u_np = np.asarray(u_mx, dtype=np.float64)

        q_rows = np.empty((gamma, self.selector_top_k), dtype=np.float32)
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
            path[e] = min(pick, self.selector_top_k - 1)
            if step_p is not None:
                c_row = raw / conf_temp
                c_row = c_row - np.max(c_row)
                cp = np.exp(c_row)
                step_p[e] = 1.0 / float(cp.sum())
        k_out = _select_optimal_verify_len(step_p, is_split=is_split) if step_p is not None else gamma
        draft_ids = [int(cand_np[e, path[e]]) for e in range(k_out)]
        return (
            draft_ids,
            mx.array(cand_np[:k_out], dtype=mx.int32),
            mx.array(q_rows[:k_out], dtype=mx.float32),
        )


__all__ = [
    "QWEN4_DFLASH2_REPO",
    "Qwen4DFlash2CacheMLX",
    "Qwen4DFlash2MLX",
]
