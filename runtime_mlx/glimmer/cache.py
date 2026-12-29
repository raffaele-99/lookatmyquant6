"""Hybrid KV cache with fixed SWA rings and dense or compressed global storage."""
from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import numpy as np

from ..common.kv_tans import (
    E8_LANE_MAX_W,
    build_tans_tables,
    calib_indices,
    compact_staged_u16,
    ec_e8_encode_kernel,
    ec_e8_gather_decode_kernel,
    fit_ridge_oof_2fold,
    fp8_e8m0_to_f32_mx,
    nearest_e8_np,
    pack_fp8_e4m3_e8m0,
    quantize_freqs_kl,
)
from .config import GlimmerConfig

GLIMMER_KV_MODES = ("bf16", "q8_0", "q4_0", "sympq_e8")
_GLOBAL_KV_GROUP_SIZE = 32
_KV_CAP_ALIGN = 64
_SWA_ROLLBACK_MAX_STEP = 64
_SWA_ROLLBACK_HISTORY_LIMIT = 4
_CACHE_UID_GEN = itertools.count(1)
_SINK = 32
_FLUSH_TRIGGER = 4096
_FLUSH_BLOCK = 2048
_TensorSpec = tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]


def normalize_glimmer_kv_mode(kv_mode: str | None) -> str:
    """Return the canonical global KV mode."""
    if kv_mode is None or not str(kv_mode).strip():
        return "q8_0"
    raw = str(kv_mode).strip().lower()
    aliases = {
        "bf16": "bf16",
        "fp16": "bf16",
        "f16": "bf16",
        "none": "bf16",
        "q8": "q8_0",
        "q8_0": "q8_0",
        "8": "q8_0",
        "int8": "q8_0",
        "q4": "q4_0",
        "q4_0": "q4_0",
        "4": "q4_0",
        "int4": "q4_0",
        "sympq_e8": "sympq_e8",
        "sympq": "sympq_e8",
        "sympq-e8": "sympq_e8",
        "e8": "sympq_e8",
    }
    if raw not in aliases:
        raise ValueError(f"Unsupported Glimmer KV mode {kv_mode!r}; expected one of {GLIMMER_KV_MODES}")
    return aliases[raw]


def _grown_capacity(cap: int, needed: int, alignment: int = _KV_CAP_ALIGN) -> int:
    n = max(int(needed), int(cap) + min(max(int(cap), alignment), 4096))
    return ((n + alignment - 1) // alignment) * alignment


def _pad_axis2(arr: mx.array, new_cap: int) -> mx.array:
    cur = int(arr.shape[2])
    if new_cap <= cur:
        return arr
    pad = [(0, 0)] * arr.ndim
    pad[2] = (0, new_cap - cur)
    grown = mx.pad(arr, pad)
    mx.eval(grown)
    return grown


def create_causal_mask(
    n_queries: int,
    offset: int = 0,
    window_size: int | None = None,
) -> mx.array:
    """Build a boolean causal (and optional sliding-window) attention mask `(n_queries, offset + n_queries)`."""
    rinds = mx.arange(offset + n_queries)
    linds = mx.arange(offset, offset + n_queries) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None, :]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    return mask


class _E8Block(NamedTuple):
    """One independent flush. Offsets point into this block, not the complete sequence."""

    base: mx.array
    relative: mx.array
    states: mx.array
    lengths: mx.array
    packed: mx.array
    cosets: mx.array

    def prefix(self, n: int) -> _E8Block:
        # Keep the encoded prefix verbatim. Requantising a partial block would change retained tokens.
        words = int(mx.sum(self.lengths[:n].astype(mx.uint32)).item())
        return _E8Block(
            self.base[: (n + 31) // 32], self.relative[:n], self.states[:n],
            self.lengths[:n], self.packed[:words], self.cosets[:n],
        )


class _E8Codec(NamedTuple):
    """One calibrated pair of orthogonal transforms and eight tANS tables per global layer."""

    mu_k: mx.array
    mu_v: mx.array
    t_k: mx.array
    t_v: mx.array
    deltas: mx.array
    dec_lut: mx.array
    enc_next: mx.array
    enc_meta: mx.array
    w_v: mx.array | None

    @classmethod
    def calibrate(cls, rows: mx.array) -> _E8Codec:
        # Each token has two 256-channel halves. Each half uses four 64-channel entropy models.
        sample = rows[mx.array(calib_indices(rows.shape[0]))]
        k, v = np.split(np.asarray(fp8_e8m0_to_f32_mx(sample[:, :512], sample[:, 512:])), 2, axis=1)
        tables = []

        def fit(residual: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
            r = residual.astype(np.float64)
            _, axes = np.linalg.eigh(r.T @ r)
            axes = axes[:, ::-1].astype(np.float32)
            codes, _, points = nearest_e8_np(((residual @ axes) / step).reshape(-1, 32, 8))
            # Short calibration runs leave entire PCA buckets empty. Estimate their entropy before rotation instead.
            if len(r) < r.shape[1]:
                codes, _, _ = nearest_e8_np((residual / step).reshape(-1, 32, 8))
            for bucket in np.split(codes, 4, axis=1):
                syms = np.where(np.abs(bucket) <= 15, bucket + 15, 31)
                counts = np.bincount(syms.ravel(), minlength=32) + 1
                # Bound an escape to five tANS bits plus twelve literal bits, even after a distribution shift.
                counts[31] = max(counts[31], counts.sum() // 29 + 1)
                tables.append(build_tans_tables(quantize_freqs_kl(counts)))
            return axes, points.reshape(-1, 256)

        mu_k, mu_v = k.mean(axis=0), v.mean(axis=0)
        dk = max(1e-5, 0.14 * float(np.std(k - mu_k)))
        dv = max(1e-5, 0.24 * float(np.std(v - mu_v)))
        t_k, points = fit(k - mu_k, dk)
        weights, oof = fit_ridge_oof_2fold((points * dk) @ t_k.T + mu_k, v)
        w_v = None
        if np.mean((v - oof) ** 2) < 0.78 * np.mean((v - mu_v) ** 2):
            w_v = mx.array(weights[:-1], mx.bfloat16)
            mu_v = weights[-1]
            v = v - k @ weights[:-1]
        t_v, _ = fit(v - mu_v, dv)
        return cls(
            mx.array(mu_k), mx.array(mu_v), mx.array(t_k, mx.bfloat16), mx.array(t_v, mx.bfloat16),
            mx.array([dk, dv], mx.float32),
            *(mx.array(np.concatenate([t[key] for t in tables])) for key in ("dec_packed", "enc_next", "enc_meta")),
            w_v,
        )

    def encode(self, rows: mx.array) -> _E8Block:
        n = rows.shape[0]
        k, v = mx.split(fp8_e8m0_to_f32_mx(rows[:, :512], rows[:, 512:]), 2, axis=1)
        if self.w_v is not None:
            v = v - k.astype(mx.bfloat16) @ self.w_v
        y_k = (k - self.mu_k).astype(mx.bfloat16) @ self.t_k
        y_v = (v - self.mu_v).astype(mx.bfloat16) @ self.t_v
        y = mx.concatenate((y_k, y_v), axis=1).astype(mx.float32)
        states, lengths, staged, cosets = ec_e8_encode_kernel()(
            inputs=[y, 1.0 / self.deltas, self.enc_next, self.enc_meta],
            grid=(n * 4, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n, 4), (n, 4), (n, 4, E8_LANE_MAX_W), (n, 4)],
            output_dtypes=[mx.uint16, mx.uint8, mx.uint16, mx.uint16],
        )
        packed, offsets = compact_staged_u16(staged, lengths)
        starts = offsets.reshape(-1, 32, 4)[:, :, 0]
        base = mx.contiguous(starts[:, 0])
        relative = (starts - starts[:, :1]).reshape(-1).astype(mx.uint16)
        block = _E8Block(base, relative, states, lengths, packed, cosets)
        mx.eval(*block)
        return block

    def decode(self, block: _E8Block, start: int, end: int) -> tuple[mx.array, mx.array]:
        n = end - start
        ids = mx.arange(start, end, dtype=mx.uint32)
        y = ec_e8_gather_decode_kernel()(
            inputs=[ids, self.dec_lut, *block, self.deltas],
            grid=(((n + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n, 512)],
            output_dtypes=[mx.bfloat16],
        )[0]
        k = (y[:, :256] @ self.t_k.T + self.mu_k).astype(mx.bfloat16)
        v = y[:, 256:] @ self.t_v.T + self.mu_v
        if self.w_v is not None:
            v = v + k @ self.w_v
        return k, v.astype(mx.bfloat16)


def _check_flush(trigger: int, block: int) -> None:
    if not 0 < block <= trigger or block % 32:
        raise ValueError("SympQ flush block must be a positive multiple of 32 no larger than the trigger")


class GlimmerSympQE8Layer:
    """One global layer with a 32-token FP8 sink, immutable E8 blocks and a bounded FP8 tail."""

    def __init__(
        self,
        cfg: GlimmerConfig,
        *,
        flush_trigger: int = _FLUSH_TRIGGER,
        flush_block: int = _FLUSH_BLOCK,
    ) -> None:
        _check_flush(flush_trigger, flush_block)
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.d_kv = self.n_kv * self.hd
        if self.d_kv > 256:
            raise ValueError("Glimmer SympQ-E8 requires at most 256 flattened KV channels")
        self.flush_trigger = flush_trigger
        self.flush_block = flush_block
        self._codec: _E8Codec | None = None
        self._blocks: list[_E8Block] = []
        self.n_e8 = 0
        # Four E8M0 scales follow 512 E4M3 codes in each row.
        self._fp8 = mx.zeros((_SINK + flush_trigger, 516), dtype=mx.uint8)
        self._used = 0

    def __len__(self) -> int:
        return self.n_e8 + self._used

    @property
    def tail_len(self) -> int:
        return max(0, self._used - _SINK)

    def append(self, k: mx.array, v: mx.array) -> None:
        """Append one sequence in head-major order without staging a full-length FP8 copy."""
        if k.ndim != 4 or k.shape != v.shape or k.shape != (1, self.n_kv, k.shape[2], self.hd):
            raise ValueError("Glimmer SympQ-E8 expects matching [1, n_kv, tokens, head_dim] arrays")
        pos = 0
        while pos < k.shape[2]:
            count = min(self._fp8.shape[0] - self._used, k.shape[2] - pos)
            halves = []
            for x in (k, v):
                flat = x[0, :, pos : pos + count].transpose(1, 0, 2).reshape(count, self.d_kv)
                if self.d_kv < 256:
                    flat = mx.pad(flat, [(0, 0), (0, 256 - self.d_kv)])
                halves.append(flat)
            codes, scales = pack_fp8_e4m3_e8m0(mx.concatenate(halves, axis=1))
            self._fp8[self._used : self._used + count] = mx.concatenate((codes, scales), axis=1)
            self._used += count
            pos += count
            if self.tail_len == self.flush_trigger:
                if self._codec is None:
                    self._codec = _E8Codec.calibrate(self._fp8[_SINK:])
                stop = _SINK + self.flush_block
                self._blocks.append(self._codec.encode(self._fp8[_SINK:stop]))
                self.n_e8 += self.flush_block
                self._used -= self.flush_block
                if self.tail_len:
                    self._fp8[_SINK : self._used] = self._fp8[stop:]

    def iter_kv_tiles(self, tile_size: int = 512) -> Iterator[tuple[mx.array, mx.array, int, int]]:
        """Yield chronological BF16 tiles and their absolute half-open token spans."""
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")

        def heads(x: mx.array) -> mx.array:
            return x[:, : self.d_kv].reshape(1, -1, self.n_kv, self.hd).transpose(0, 2, 1, 3)

        def fp8_tiles(start: int, end: int, offset: int):
            for a in range(start, end, tile_size):
                b = min(a + tile_size, end)
                rows = self._fp8[a:b]
                kv = fp8_e8m0_to_f32_mx(rows[:, :512], rows[:, 512:]).astype(mx.bfloat16)
                yield heads(kv[:, :256]), heads(kv[:, 256:]), offset + a, offset + b

        yield from fp8_tiles(0, min(self._used, _SINK), 0)
        offset = _SINK
        for block in self._blocks:
            assert self._codec is not None
            n = block.lengths.shape[0]
            for a in range(0, n, tile_size):
                b = min(a + tile_size, n)
                k, v = self._codec.decode(block, a, b)
                yield heads(k), heads(v), offset + a, offset + b
            offset += n
        yield from fp8_tiles(_SINK, self._used, self.n_e8)

    def truncate(self, size: int) -> None:
        """Drop the suffix without decompressing or requantising the retained prefix."""
        if not 0 <= size <= len(self):
            raise ValueError("Invalid SympQ-E8 truncation length")
        keep = max(0, size - _SINK)
        while self.n_e8 > keep:
            block = self._blocks.pop()
            self.n_e8 -= block.lengths.shape[0]
            if self.n_e8 < keep:
                self._blocks.append(block.prefix(keep - self.n_e8))
                self.n_e8 = keep
        if not self.n_e8:
            self._codec = None
        self._used = size - self.n_e8

    def trim(self, n: int) -> int:
        count = min(len(self), max(0, int(n)))
        self.truncate(len(self) - count)
        return count

    def body_memory_bytes(self) -> int:
        return sum(a.nbytes for block in self._blocks for a in block)

    def memory_bytes(self) -> int:
        tables = sum(a.nbytes for a in self._codec or () if a is not None)
        return self._fp8.nbytes + tables + self.body_memory_bytes()

    def plan_streaming_specs(self, prefix: str = "") -> tuple[list[_TensorSpec], dict[str, Any]]:
        specs = []

        def add(name: str, x: mx.array) -> None:
            specs.append((prefix + name, x.shape, x.dtype, lambda a=x: a))

        add("fp8", self._fp8[: self._used])
        if self._codec is not None:
            for name, arr in self._codec._asdict().items():
                if arr is not None:
                    add(name, arr)
        for i, block in enumerate(self._blocks):
            for name, arr in block._asdict().items():
                add(f"block.{i}.{name}", arr)
        return specs, {
            "blocks": len(self._blocks),
            "flush_trigger": self.flush_trigger,
            "flush_block": self.flush_block,
        }

    def export_tensors(self) -> tuple[dict[str, mx.array], dict[str, Any]]:
        return _snapshot(*self.plan_streaming_specs())

    @classmethod
    def from_tensors(
        cls, cfg: GlimmerConfig, tensors: dict[str, mx.array], meta: dict[str, Any], prefix: str = ""
    ) -> GlimmerSympQE8Layer:
        layer = cls(cfg, flush_trigger=meta["flush_trigger"], flush_block=meta["flush_block"])
        fp8 = tensors[prefix + "fp8"]
        layer._used = fp8.shape[0]
        layer._fp8[: layer._used] = fp8
        if meta["blocks"]:
            layer._codec = _E8Codec(
                *(tensors[prefix + name] for name in _E8Codec._fields[:-1]), tensors.get(prefix + "w_v")
            )
            for i in range(meta["blocks"]):
                block = _E8Block(*(tensors[f"{prefix}block.{i}.{name}"] for name in _E8Block._fields))
                layer._blocks.append(block)
                layer.n_e8 += block.lengths.shape[0]
        return layer


def _snapshot(specs: list[_TensorSpec], meta: dict[str, Any]) -> tuple[dict[str, mx.array], dict[str, Any]]:
    tensors = {name: mx.array(prod()) for name, _, _, prod in specs}
    if tensors:
        mx.eval(tensors)
    return tensors, meta


class GlimmerKVCache:
    """Hybrid KV cache for Muse Glimmer 1.5.

    - 39 SWA layers (`sliding_attention`): fixed-size ring buffers of `cfg.sliding_window`
      tokens in BF16 (78.0 MiB total at Muse Glimmer 1.5 full dimensions:
      `39 * 2 * 2 * 2048 * 128 * 2 = 81,788,928 B`).
    - 13 global NoPE layers: BF16, group-32 affine Q8 or Q4, or SympQ-E8.
    """

    def __init__(
        self,
        cfg: GlimmerConfig,
        *,
        kv_mode: str | None = "q8_0",
        max_seq: int = 2048,
        swa_dtype: mx.Dtype | None = None,
        sympq_flush_trigger: int = _FLUSH_TRIGGER,
        sympq_flush_block: int = _FLUSH_BLOCK,
    ) -> None:
        self.cfg = cfg
        self.kv_mode = normalize_glimmer_kv_mode(kv_mode)
        self.global_bits = {"q8_0": 8, "q4_0": 4}.get(self.kv_mode, 0)
        self.sympq_flush_trigger = int(sympq_flush_trigger)
        self.sympq_flush_block = int(sympq_flush_block)
        self._native_invalidator: Callable[[], None] | None = None
        if self.kv_mode == "sympq_e8":
            _check_flush(self.sympq_flush_trigger, self.sympq_flush_block)
            swa_dtype = mx.bfloat16
        self.global_group_size = _GLOBAL_KV_GROUP_SIZE
        if self.global_bits > 0 and (cfg.head_dim % self.global_group_size) != 0:
            raise ValueError(
                f"Quantized global KV ({self.kv_mode}) requires head_dim % {self.global_group_size} == 0, "
                f"got {cfg.head_dim}"
            )
        self.swa_window = int(cfg.sliding_window)
        self.swa_dtype = swa_dtype
        self._init_global_cap = ((max(64, int(max_seq)) + _KV_CAP_ALIGN - 1) // _KV_CAP_ALIGN) * _KV_CAP_ALIGN
        self._cache_uid = next(_CACHE_UID_GEN)
        self.alloc_gen = 0
        self.reset()

    def reset(self) -> None:
        """Reset all layer KV states to empty while releasing old allocations."""
        if self._native_invalidator is not None:
            self._native_invalidator()
        self.alloc_gen += 1
        self.offset = 0
        self.batch_size = 1
        self.global_cap = self._init_global_cap
        self._native_owned = False
        self._swa_written = False
        self.sympq_layers: dict[int, GlimmerSympQE8Layer] = {}
        self.swa_k: dict[int, mx.array] = {}
        self.swa_v: dict[int, mx.array] = {}
        self.global_k: dict[int, mx.array] = {}
        self.global_v: dict[int, mx.array] = {}
        self.global_k_scale: dict[int, mx.array] = {}
        self.global_k_bias: dict[int, mx.array] = {}
        self.global_v_scale: dict[int, mx.array] = {}
        self.global_v_bias: dict[int, mx.array] = {}
        # Bounded ring backup records for exact `trim(n)` rollback after wraparound.
        self._swa_backups: list[tuple[int, int, dict[int, tuple[int, mx.array, mx.array]]]] = []
        self._pending_backup: dict[int, tuple[int, mx.array, mx.array]] | None = None
        self._pending_backup_span: tuple[int, int] | None = None

    clear = reset

    @property
    def seen_tokens(self) -> int:
        return self.offset

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0 and not self.swa_k and not self.global_k and not self.sympq_layers

    def attach_native_invalidator(self, cb: Callable[[], None] | None) -> None:
        """Drop native references before replacing bound KV buffers."""
        self._native_invalidator = cb

    def ensure_swa_allocated(
        self,
        batch_size: int = 1,
        dtype: mx.Dtype | None = None,
    ) -> None:
        """Pre-allocate all SWA ring buffers (exact `78.0 MiB` at Muse Glimmer 1.5 BF16 dims)."""
        if self.kv_mode == "sympq_e8":
            dt = mx.bfloat16
        elif self.swa_k:
            first = next(iter(self.swa_k.values()))
            dt = dtype if dtype is not None else first.dtype
        else:
            dt = dtype or self.swa_dtype or mx.bfloat16
        self.batch_size = int(batch_size)
        shape = (self.batch_size, self.cfg.num_key_value_heads, self.swa_window, self.cfg.head_dim)
        changed = False
        for li in self.cfg.sliding_layer_indices:
            existing = self.swa_k.get(li)
            if existing is None:
                self.swa_k[li] = mx.zeros(shape, dtype=dt)
                self.swa_v[li] = mx.zeros(shape, dtype=dt)
                changed = True
            elif existing.shape != shape or existing.dtype != dt:
                if self.offset > 0:
                    if existing.shape != shape:
                        raise ValueError(
                            f"Cannot reshape non-empty SWA cache from {existing.shape} to {shape}"
                        )
                    self.swa_k[li] = self.swa_k[li].astype(dt)
                    self.swa_v[li] = self.swa_v[li].astype(dt)
                else:
                    self.swa_k[li] = mx.zeros(shape, dtype=dt)
                    self.swa_v[li] = mx.zeros(shape, dtype=dt)
                changed = True
        if changed:
            self.alloc_gen += 1
            self._native_owned = False

    def ensure_global_capacity(
        self,
        needed: int,
        batch_size: int = 1,
        dtype: mx.Dtype | None = None,
    ) -> None:
        """Ensure all allocated global NoPE KV buffers hold at least `needed` tokens."""
        self.batch_size = int(batch_size)
        if needed <= self.global_cap and (self.global_k or self.kv_mode == "sympq_e8"):
            return
        new_cap = self.global_cap if needed <= self.global_cap else _grown_capacity(self.global_cap, needed)
        if new_cap > self.global_cap and self._native_invalidator is not None:
            self._native_invalidator()
        if self.kv_mode == "sympq_e8":
            # Compressed layers allocate only their bounded FP8 workspace and completed blocks.
            self.global_cap = new_cap
            return
        changed = False
        if self.global_k:
            if new_cap > self.global_cap:
                flush_each = new_cap >= 65536
                for store in (
                    self.global_k,
                    self.global_v,
                    self.global_k_scale,
                    self.global_k_bias,
                    self.global_v_scale,
                    self.global_v_bias,
                ):
                    for li in list(store):
                        old = store.pop(li)
                        grown = _pad_axis2(old, new_cap)
                        del old
                        store[li] = grown
                        if flush_each and (store is self.global_k or store is self.global_v):
                            mx.clear_cache()
                if flush_each:
                    mx.clear_cache()
                changed = True
        elif dtype is not None:
            dt = dtype
            b = self.batch_size
            nkv = self.cfg.num_key_value_heads
            hd = self.cfg.head_dim
            for li in self.cfg.global_layer_indices:
                if self.global_bits > 0:
                    el_per_u32 = 32 // self.global_bits
                    ng = hd // self.global_group_size
                    self.global_k[li] = mx.zeros((b, nkv, new_cap, hd // el_per_u32), dtype=mx.uint32)
                    self.global_v[li] = mx.zeros((b, nkv, new_cap, hd // el_per_u32), dtype=mx.uint32)
                    self.global_k_scale[li] = mx.zeros((b, nkv, new_cap, ng), dtype=dt)
                    self.global_k_bias[li] = mx.zeros((b, nkv, new_cap, ng), dtype=dt)
                    self.global_v_scale[li] = mx.zeros((b, nkv, new_cap, ng), dtype=dt)
                    self.global_v_bias[li] = mx.zeros((b, nkv, new_cap, ng), dtype=dt)
                else:
                    self.global_k[li] = mx.zeros((b, nkv, new_cap, hd), dtype=dt)
                    self.global_v[li] = mx.zeros((b, nkv, new_cap, hd), dtype=dt)
            changed = True
        self.global_cap = new_cap
        if changed:
            self.alloc_gen += 1
            self._native_owned = False

    def ensure_allocated(
        self,
        needed: int,
        batch_size: int = 1,
        dtype: mx.Dtype | None = None,
    ) -> None:
        """Pre-allocate both SWA ring buffers and global NoPE caches (for Metal 4 zero-copy binding)."""
        inferred = dtype
        if inferred is None:
            if self.swa_k:
                inferred = next(iter(self.swa_k.values())).dtype
            elif self.global_k and self.global_bits == 0:
                inferred = next(iter(self.global_k.values())).dtype
            elif self.global_k_scale:
                inferred = next(iter(self.global_k_scale.values())).dtype
            else:
                inferred = self.swa_dtype or mx.bfloat16
        self.ensure_swa_allocated(batch_size=batch_size, dtype=inferred)
        self.ensure_global_capacity(needed=needed, batch_size=batch_size, dtype=inferred)

    def begin_step(self, num_tokens: int) -> None:
        """Prepare SWA backup tracking before a forward step of `num_tokens` tokens."""
        self._pending_backup = None
        self._pending_backup_span = None
        if 0 < num_tokens <= _SWA_ROLLBACK_MAX_STEP and (self.offset + num_tokens) > self.swa_window:
            self._pending_backup = {}
            self._pending_backup_span = (self.offset, int(num_tokens))

    def prefill_buffers(self, layer_idx: int) -> tuple[tuple[int, mx.array], ...]:
        """Return live storage in native KV slot order. Never retain these views across cache growth."""
        if self.cfg.is_sliding_layer(layer_idx):
            return ((0, self.swa_k[layer_idx]), (3, self.swa_v[layer_idx]))
        if not self.global_bits:
            return ((0, self.global_k[layer_idx]), (3, self.global_v[layer_idx]))
        stores = (self.global_k, self.global_k_scale, self.global_k_bias,
                  self.global_v, self.global_v_scale, self.global_v_bias)
        return tuple((i, store[layer_idx]) for i, store in enumerate(stores))

    def finish_step(self, num_tokens: int) -> None:
        """Advance `offset` by `num_tokens` and record SWA wraparound backup if captured."""
        if self._pending_backup and self._pending_backup_span is not None:
            start_pos, count = self._pending_backup_span
            self._swa_backups.append((start_pos, count, self._pending_backup))
            if len(self._swa_backups) > _SWA_ROLLBACK_HISTORY_LIMIT:
                self._swa_backups.pop(0)
        self._pending_backup = None
        self._pending_backup_span = None
        self.offset += int(num_tokens)

    def _read_ring_slice(self, ring: mx.array, start_slot: int, length: int) -> mx.array:
        w = self.swa_window
        first = min(length, w - start_slot)
        if first == length:
            return mx.array(ring[:, :, start_slot : start_slot + length, :])
        rem = length - first
        return mx.concatenate(
            [ring[:, :, start_slot:, :], ring[:, :, :rem, :]],
            axis=2,
        )

    def _write_ring_slice(self, ring: mx.array, start_slot: int, values: mx.array) -> mx.array:
        w = self.swa_window
        length = int(values.shape[2])
        first = min(length, w - start_slot)
        ring[:, :, start_slot : start_slot + first, :] = values[:, :, :first, :]
        if first < length:
            rem = length - first
            ring[:, :, :rem, :] = values[:, :, first:, :]
        return ring

    def _update_swa(
        self,
        layer_idx: int,
        k: mx.array,
        v: mx.array,
        start: int,
    ) -> tuple[mx.array, mx.array, mx.array | str | None]:
        b, nkv, seq_len, hd = (int(d) for d in k.shape)
        w = self.swa_window
        self._swa_written = True
        dt = self.swa_dtype if self.swa_dtype is not None else k.dtype
        if k.dtype != dt:
            k_store = k.astype(dt)
            v_store = v.astype(dt)
        else:
            k_store, v_store = k, v

        if layer_idx not in self.swa_k:
            self.batch_size = b
            self.swa_k[layer_idx] = mx.zeros((b, nkv, w, hd), dtype=dt)
            self.swa_v[layer_idx] = mx.zeros((b, nkv, w, hd), dtype=dt)
            self.alloc_gen += 1

        ring_k = self.swa_k[layer_idx]
        ring_v = self.swa_v[layer_idx]

        # Capture overwritten slots before mutation when wraparound rollback is active.
        if self._pending_backup is not None and seq_len <= w:
            slot0 = start % w
            old_k = self._read_ring_slice(ring_k, slot0, seq_len)
            old_v = self._read_ring_slice(ring_v, slot0, seq_len)
            self._pending_backup[layer_idx] = (slot0, old_k, old_v)

        if seq_len == 1:
            slot = start % w
            ring_k[:, :, slot : slot + 1, :] = k_store
            ring_v[:, :, slot : slot + 1, :] = v_store
            end = start + 1
            if end < w:
                return ring_k[:, :, :end, :], ring_v[:, :, :end, :], None
            return ring_k, ring_v, None

        # Multi-token update (prefill chunk or speculative verify block):
        # 1. Extract the previous `min(start, w - 1)` tokens in temporal order BEFORE writing.
        if start == 0:
            k_attn, v_attn = k_store, v_store
            prev_kept = 0
        elif start < w:
            prev_kept = start
            k_attn = mx.concatenate([ring_k[:, :, :start, :], k_store], axis=2)
            v_attn = mx.concatenate([ring_v[:, :, :start, :], v_store], axis=2)
        else:
            prev_kept = w - 1
            oldest = start % w
            if oldest == 0:
                prev_k = ring_k[:, :, 1:, :]
                prev_v = ring_v[:, :, 1:, :]
            else:
                temp_k = mx.concatenate([ring_k[:, :, oldest:, :], ring_k[:, :, :oldest, :]], axis=2)
                temp_v = mx.concatenate([ring_v[:, :, oldest:, :], ring_v[:, :, :oldest, :]], axis=2)
                prev_k = temp_k[:, :, 1:, :]
                prev_v = temp_v[:, :, 1:, :]
            k_attn = mx.concatenate([prev_k, k_store], axis=2)
            v_attn = mx.concatenate([prev_v, v_store], axis=2)

        # 2. Write new tokens into the circular ring (if seq_len >= w, only last w tokens survive).
        if seq_len <= w:
            self._write_ring_slice(ring_k, start % w, k_store)
            self._write_ring_slice(ring_v, start % w, v_store)
        else:
            tail_start = start + seq_len - w
            self._write_ring_slice(ring_k, tail_start % w, mx.contiguous(k_store[:, :, -w:, :]))
            self._write_ring_slice(ring_v, tail_start % w, mx.contiguous(v_store[:, :, -w:, :]))

        if prev_kept + seq_len <= w:
            mask: mx.array | str | None = "causal"
        else:
            mask = create_causal_mask(seq_len, offset=prev_kept, window_size=w)
        return k_attn, v_attn, mask

    def _update_global(
        self,
        layer_idx: int,
        k: mx.array,
        v: mx.array,
        start: int,
    ) -> tuple[Any, Any, mx.array | str | None]:
        b, nkv, seq_len, hd = (int(d) for d in k.shape)
        end = start + seq_len
        if end > self.global_cap:
            self.ensure_global_capacity(end, batch_size=b)

        if self.kv_mode == "sympq_e8":
            if layer_idx not in self.sympq_layers:
                self.sympq_layers[layer_idx] = GlimmerSympQE8Layer(
                    self.cfg, flush_trigger=self.sympq_flush_trigger, flush_block=self.sympq_flush_block,
                )
            layer = self.sympq_layers[layer_idx]
            if start != len(layer):
                layer.truncate(start)
            layer.append(k, v)
            return layer, None, None if seq_len == 1 else "causal"

        if self.global_bits == 0:
            if layer_idx not in self.global_k:
                self.batch_size = b
                self.global_k[layer_idx] = mx.zeros((b, nkv, self.global_cap, hd), dtype=k.dtype)
                self.global_v[layer_idx] = mx.zeros((b, nkv, self.global_cap, hd), dtype=v.dtype)
                self.alloc_gen += 1
            self.global_k[layer_idx][:, :, start:end, :] = k
            self.global_v[layer_idx][:, :, start:end, :] = v
            k_out: Any = self.global_k[layer_idx][:, :, :end, :]
            v_out: Any = self.global_v[layer_idx][:, :, :end, :]
        else:
            q_k = mx.quantize(k, group_size=self.global_group_size, bits=self.global_bits)
            q_v = mx.quantize(v, group_size=self.global_group_size, bits=self.global_bits)
            if layer_idx not in self.global_k:
                self.batch_size = b
                self.global_k[layer_idx] = mx.zeros((b, nkv, self.global_cap, int(q_k[0].shape[-1])), dtype=q_k[0].dtype)
                self.global_k_scale[layer_idx] = mx.zeros((b, nkv, self.global_cap, int(q_k[1].shape[-1])), dtype=q_k[1].dtype)
                self.global_k_bias[layer_idx] = mx.zeros((b, nkv, self.global_cap, int(q_k[2].shape[-1])), dtype=q_k[2].dtype)
                self.global_v[layer_idx] = mx.zeros((b, nkv, self.global_cap, int(q_v[0].shape[-1])), dtype=q_v[0].dtype)
                self.global_v_scale[layer_idx] = mx.zeros((b, nkv, self.global_cap, int(q_v[1].shape[-1])), dtype=q_v[1].dtype)
                self.global_v_bias[layer_idx] = mx.zeros((b, nkv, self.global_cap, int(q_v[2].shape[-1])), dtype=q_v[2].dtype)
                self.alloc_gen += 1
            self.global_k[layer_idx][:, :, start:end, :] = q_k[0]
            self.global_k_scale[layer_idx][:, :, start:end, :] = q_k[1]
            self.global_k_bias[layer_idx][:, :, start:end, :] = q_k[2]
            self.global_v[layer_idx][:, :, start:end, :] = q_v[0]
            self.global_v_scale[layer_idx][:, :, start:end, :] = q_v[1]
            self.global_v_bias[layer_idx][:, :, start:end, :] = q_v[2]
            k_out = (
                self.global_k[layer_idx][:, :, :end, :],
                self.global_k_scale[layer_idx][:, :, :end, :],
                self.global_k_bias[layer_idx][:, :, :end, :],
            )
            v_out = (
                self.global_v[layer_idx][:, :, :end, :],
                self.global_v_scale[layer_idx][:, :, :end, :],
                self.global_v_bias[layer_idx][:, :, :end, :],
            )

        mask: mx.array | str | None = None if seq_len == 1 else "causal"
        return k_out, v_out, mask

    def update_and_fetch(
        self,
        layer_idx: int,
        k: mx.array,
        v: mx.array,
        *,
        start_pos: int | None = None,
    ) -> tuple[Any, Any, mx.array | str | None]:
        """Insert `k, v` (`[B, n_kv_heads, L, head_dim]`) at `start_pos` and return `(k_attn, v_attn, mask)`."""
        start = self.offset if start_pos is None else int(start_pos)
        if self.cfg.is_sliding_layer(layer_idx):
            return self._update_swa(layer_idx, k, v, start)
        return self._update_global(layer_idx, k, v, start)

    def trim(self, n: int) -> int:
        """Roll back the cache by `n` tokens, restoring wrapped SWA ring slots when backed up."""
        n_trim = min(max(0, int(n)), self.offset)
        if n_trim == 0:
            return 0
        target_offset = self.offset - n_trim
        if self.offset > self.swa_window and (self.kv_mode != "sympq_e8" or self._swa_written):
            # Replay SWA backup snapshots in reverse order to restore overwritten ring slots.
            cur = self.offset
            while self._swa_backups and cur > target_offset:
                b_start, b_count, b_layers = self._swa_backups[-1]
                b_end = b_start + b_count
                if b_end < cur:
                    break
                restore_from = max(b_start, target_offset)
                rel = restore_from - b_start
                restore_len = cur - restore_from
                if restore_len > 0:
                    for li, (slot0, old_k, old_v) in b_layers.items():
                        dst_slot = (slot0 + rel) % self.swa_window
                        self._write_ring_slice(self.swa_k[li], dst_slot, old_k[:, :, rel : rel + restore_len, :])
                        self._write_ring_slice(self.swa_v[li], dst_slot, old_v[:, :, rel : rel + restore_len, :])
                cur = restore_from
                if restore_from <= b_start:
                    self._swa_backups.pop()
                else:
                    # Shrink trailing backup record to reflect remaining committed prefix.
                    trimmed_layers = {
                        li: (slot0, old_k[:, :, :rel, :], old_v[:, :, :rel, :])
                        for li, (slot0, old_k, old_v) in b_layers.items()
                    }
                    self._swa_backups[-1] = (b_start, rel, trimmed_layers)
            if cur > target_offset:
                raise ValueError(
                    f"Cannot trim wrapped SWA ring cache back to offset {target_offset} "
                    f"(oldest recoverable offset is {cur})"
                )
        else:
            self._swa_backups.clear()
        for layer in self.sympq_layers.values():
            layer.truncate(target_offset)
        self.offset = target_offset
        return n_trim

    def swa_memory_bytes(self) -> int:
        """Total allocated bytes across all SWA ring KV buffers."""
        total = 0
        for d in (self.swa_k, self.swa_v):
            for arr in d.values():
                total += int(arr.nbytes)
        return total

    def global_memory_bytes(self) -> int:
        """Total allocated bytes across all global NoPE KV buffers."""
        total = sum(layer.memory_bytes() for layer in self.sympq_layers.values())
        for d in (
            self.global_k,
            self.global_v,
            self.global_k_scale,
            self.global_k_bias,
            self.global_v_scale,
            self.global_v_bias,
        ):
            for arr in d.values():
                total += int(arr.nbytes)
        return total

    def memory_bytes(self) -> int:
        """Total allocated bytes across all SWA and global KV buffers."""
        return self.swa_memory_bytes() + self.global_memory_bytes()

    def materialize(self) -> None:
        """Evaluate all live KV arrays so GPU memory and pointers are current."""
        arrs: list[mx.array] = []
        for layer in self.sympq_layers.values():
            arrs.append(layer._fp8)
        for d in (
            self.swa_k,
            self.swa_v,
            self.global_k,
            self.global_v,
            self.global_k_scale,
            self.global_k_bias,
            self.global_v_scale,
            self.global_v_bias,
        ):
            arrs.extend(d.values())
        if arrs:
            mx.eval(*arrs)

    def plan_streaming_specs(
        self,
    ) -> tuple[list[_TensorSpec], dict[str, Any]]:
        """Build lazy streaming `.safetensors` specs + JSON metadata for disk prompt cache."""
        specs: list[_TensorSpec] = []
        seen = int(self.offset)
        swa_len = min(seen, self.swa_window)
        swa_layers = sorted(self.swa_k.keys())
        global_layers = sorted(self.global_k.keys())

        for li in swa_layers:
            rk = self.swa_k[li]
            rv = self.swa_v[li]
            if swa_len > 0:
                if seen < self.swa_window:
                    shp = (int(rk.shape[0]), int(rk.shape[1]), swa_len, int(rk.shape[3]))
                    specs.append((f"swa.{li}.k", shp, rk.dtype, lambda a=rk, n=swa_len: a[:, :, :n, :]))
                    specs.append((f"swa.{li}.v", shp, rv.dtype, lambda a=rv, n=swa_len: a[:, :, :n, :]))
                else:
                    shp = tuple(int(d) for d in rk.shape)
                    specs.append((f"swa.{li}.k", shp, rk.dtype, lambda a=rk: a))
                    specs.append((f"swa.{li}.v", shp, rv.dtype, lambda a=rv: a))

        for li in global_layers:
            if seen <= 0:
                continue
            gk = self.global_k[li]
            gv = self.global_v[li]
            shp_k = (int(gk.shape[0]), int(gk.shape[1]), seen, int(gk.shape[3]))
            shp_v = (int(gv.shape[0]), int(gv.shape[1]), seen, int(gv.shape[3]))
            specs.append((f"global.{li}.k", shp_k, gk.dtype, lambda a=gk, n=seen: a[:, :, :n, :]))
            specs.append((f"global.{li}.v", shp_v, gv.dtype, lambda a=gv, n=seen: a[:, :, :n, :]))
            if self.global_bits > 0:
                gks = self.global_k_scale[li]
                gkb = self.global_k_bias[li]
                gvs = self.global_v_scale[li]
                gvb = self.global_v_bias[li]
                shp_s = (int(gks.shape[0]), int(gks.shape[1]), seen, int(gks.shape[3]))
                specs.append((f"global.{li}.k_scale", shp_s, gks.dtype, lambda a=gks, n=seen: a[:, :, :n, :]))
                specs.append((f"global.{li}.k_bias", shp_s, gkb.dtype, lambda a=gkb, n=seen: a[:, :, :n, :]))
                specs.append((f"global.{li}.v_scale", shp_s, gvs.dtype, lambda a=gvs, n=seen: a[:, :, :n, :]))
                specs.append((f"global.{li}.v_bias", shp_s, gvb.dtype, lambda a=gvb, n=seen: a[:, :, :n, :]))

        meta: dict[str, Any] = {
            "offset": seen,
            "batch_size": int(self.batch_size),
            "kv_mode": self.kv_mode,
            "global_bits": int(self.global_bits),
            "global_group_size": int(self.global_group_size),
            "swa_window": int(self.swa_window),
            "swa_len": int(swa_len),
            "swa_layers": swa_layers,
            "global_layers": global_layers,
        }
        if self.kv_mode == "sympq_e8":
            meta["sympq_flush_trigger"] = self.sympq_flush_trigger
            meta["sympq_flush_block"] = self.sympq_flush_block
            meta["swa_written"] = self._swa_written
            meta["global_layers"] = sorted(self.sympq_layers)
            meta["sympq"] = {}
            for li in meta["global_layers"]:
                layer_specs, layer_meta = self.sympq_layers[li].plan_streaming_specs(f"global.{li}.")
                specs.extend(layer_specs)
                meta["sympq"][str(li)] = layer_meta
        return specs, meta

    def export_tensors(self) -> tuple[dict[str, mx.array], dict[str, Any]]:
        """Materialise a compact tensor dict + metadata snapshot for serialization."""
        return _snapshot(*self.plan_streaming_specs())

    @classmethod
    def from_tensors(
        cls,
        cfg: GlimmerConfig,
        tensors: dict[str, mx.array],
        meta: dict[str, Any],
        *,
        extra_global_slack: int = 64,
    ) -> GlimmerKVCache:
        """Reconstruct a live `GlimmerKVCache` from serialized tensors and metadata."""
        seen = int(meta["offset"])
        kv_mode = str(meta["kv_mode"])
        swa_len = int(meta.get("swa_len", min(seen, cfg.sliding_window)))
        cap = max(64, seen + max(0, int(extra_global_slack)))
        cache = cls(
            cfg, kv_mode=kv_mode, max_seq=cap,
            sympq_flush_trigger=meta.get("sympq_flush_trigger", _FLUSH_TRIGGER),
            sympq_flush_block=meta.get("sympq_flush_block", _FLUSH_BLOCK),
        )
        cache._swa_written = meta.get("swa_written", bool(meta.get("swa_layers")))
        cache.batch_size = int(meta.get("batch_size", 1))
        cache.offset = seen
        w = cache.swa_window

        for li in meta.get("swa_layers", ()):
            li_i = int(li)
            k_key = f"swa.{li_i}.k"
            v_key = f"swa.{li_i}.v"
            if k_key not in tensors:
                continue
            tk = tensors[k_key]
            tv = tensors[v_key]
            if swa_len < w:
                ring_k = mx.zeros((int(tk.shape[0]), int(tk.shape[1]), w, int(tk.shape[3])), dtype=tk.dtype)
                ring_v = mx.zeros((int(tv.shape[0]), int(tv.shape[1]), w, int(tv.shape[3])), dtype=tv.dtype)
                ring_k[:, :, :swa_len, :] = tk
                ring_v[:, :, :swa_len, :] = tv
                cache.swa_k[li_i] = ring_k
                cache.swa_v[li_i] = ring_v
            else:
                cache.swa_k[li_i] = mx.array(tk)
                cache.swa_v[li_i] = mx.array(tv)

        for li in meta.get("global_layers", ()):
            li_i = int(li)
            if cache.kv_mode == "sympq_e8":
                cache.sympq_layers[li_i] = GlimmerSympQE8Layer.from_tensors(
                    cfg, tensors, meta["sympq"][str(li_i)], f"global.{li_i}."
                )
                continue
            k_key = f"global.{li_i}.k"
            if k_key not in tensors:
                continue
            cache.global_k[li_i] = _pad_axis2(tensors[k_key], cache.global_cap)
            cache.global_v[li_i] = _pad_axis2(tensors[f"global.{li_i}.v"], cache.global_cap)
            if cache.global_bits > 0:
                cache.global_k_scale[li_i] = _pad_axis2(tensors[f"global.{li_i}.k_scale"], cache.global_cap)
                cache.global_k_bias[li_i] = _pad_axis2(tensors[f"global.{li_i}.k_bias"], cache.global_cap)
                cache.global_v_scale[li_i] = _pad_axis2(tensors[f"global.{li_i}.v_scale"], cache.global_cap)
                cache.global_v_bias[li_i] = _pad_axis2(tensors[f"global.{li_i}.v_bias"], cache.global_cap)

        cache.alloc_gen += 1
        cache.materialize()
        return cache


__all__ = [
    "GLIMMER_KV_MODES",
    "GlimmerKVCache",
    "GlimmerSympQE8Layer",
    "create_causal_mask",
    "normalize_glimmer_kv_mode",
]
