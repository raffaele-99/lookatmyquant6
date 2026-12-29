"""Pre-allocated inference caches and rotary tables for Qwen4 MLX."""
from __future__ import annotations

import itertools
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.dense_stage import _u32
from .codec import Qwen4Config, normalize_qwen4_kv
from .kernels import _q4_gdn_rollback_ab_k, _q4_gdn_rollback_path_ab_k, _q4_gdn_step_multi_k
from .live_kv import Qwen4SympQE8Layer

_CACHE_UID_GEN = itertools.count(1)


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
    ring[:, offset : offset + first] = tail[:, :first]
    if first < count:
        ring[:, : count - first] = tail[:, first:]
    return ring


class _Qwen4RotaryMLX:
    """Precomputed partial-RoPE / interleaved MRoPE cos/sin lookup table."""

    def __init__(self, cfg: Qwen4Config, theta: float):
        self.config = cfg
        rot_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
        axes = np.zeros(rot_dim // 2, dtype=np.intp)
        for axis in (1, 2):
            axes[axis : 3 * self.config.mrope_section[axis] : 3] = axis
        self._mrope_axes = np.tile(axes, 2)
        self.inv_freq = 1.0 / (theta ** (mx.arange(0, rot_dim, 2, dtype=mx.float32) / rot_dim))
        self._rope_len = 0
        self._rope_gen = 0
        self.cos_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)
        self.sin_table = mx.zeros((0, rot_dim), dtype=mx.bfloat16)

    def _ensure_rope(self, needed: int) -> None:
        if needed <= self._rope_len:
            return
        new_len = max(needed, self._rope_len * 2, 8192)
        pos = mx.arange(self._rope_len, new_len, dtype=mx.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]

        def extend(table, fn):
            # Both halves of a rotation use the same frequencies.
            half = fn(freqs).astype(mx.bfloat16)
            tail = mx.concatenate([half, half], axis=-1)
            return mx.concatenate([table, tail], axis=0) if self._rope_len else tail

        self.cos_table = extend(self.cos_table, mx.cos)
        self.sin_table = extend(self.sin_table, mx.sin)
        mx.eval(self.cos_table, self.sin_table)
        self._rope_len = new_len
        self._rope_gen += 1

    @staticmethod
    def _positions_3d(position_ids_3d: Any, length: int) -> np.ndarray:
        positions = np.asarray(position_ids_3d)
        if (
            positions.shape != (3, length)
            or not np.issubdtype(positions.dtype, np.integer)
            or positions.min() < 0
        ):
            raise ValueError(f"position_ids_3d must contain nonnegative integers of shape (3, {length})")
        return positions

    def angles(
        self, start_pos: int, T: int, delta: int, position_ids_3d: Any
    ) -> tuple[mx.array, mx.array]:
        end_pos = start_pos + T
        if position_ids_3d is None:
            if start_pos + delta < 0:
                raise ValueError("rope_delta produces a negative rotary position")
            # A QSA group uses the first row in that group. No future position
            # is read, including when a verification block ends at capacity.
            self._ensure_rope(end_pos + delta)
            cos = mx.expand_dims(self.cos_table[start_pos + delta : end_pos + delta], axis=0)
            sin = mx.expand_dims(self.sin_table[start_pos + delta : end_pos + delta], axis=0)
        else:
            positions = self._positions_3d(position_ids_3d, T)
            self._ensure_rope(int(positions.max()) + 1)
            # Select T/H/W independently for each rotary frequency, in both halves.
            rows = mx.array(positions[self._mrope_axes].T, dtype=mx.int32)
            columns = mx.arange(len(self._mrope_axes))
            cos, sin = self.cos_table[rows, columns][None], self.sin_table[rows, columns][None]
        return cos, sin


class Qwen4CacheMLX:
    """Mutable pre-allocated inference cache for Qwen4-35B-A3B on MLX."""

    _kv_names = ("k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias")

    def __init__(
        self,
        cfg: Qwen4Config,
        max_seq: int = 2048,
        kv_mode: str | None = None,
        live_kv_mode: str = "off",
    ):
        self.cfg = cfg
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.bits = {"bf16": 0, "q8_0": 8, "q4_0": 4}[self.kv_mode]
        self.live_kv_mode = "e8" if live_kv_mode == "e8" else "off"
        self.raw_ring = max(16, 2 * cfg.indexer_compress_ratio)
        gs = cfg.indexer_compress_ratio
        self.cap = ((max(64, int(max_seq)) + gs - 1) // gs) * gs
        self._cache_uid = next(_CACHE_UID_GEN)
        self._alloc_gen = 0
        self.clear()

    def clear(self) -> None:
        self._alloc_gen = getattr(self, "_alloc_gen", 0) + 1
        self.seen_tokens = 0
        self.prefill_chunk: int | None = None
        self.rope_delta = 0
        self._native_owned: bool = False
        self._native_aliased: bool = False
        self._native_rollback: Any = None
        self._native_tree_commit: Any = None
        self.gdn_conv: dict[int, mx.array | None] = {}
        self.gdn_rec: dict[int, mx.array | None] = {}
        self.k_cache: dict[int, mx.array] = {}
        self.v_cache: dict[int, mx.array] = {}
        self.k_scale: dict[int, mx.array] = {}
        self.v_scale: dict[int, mx.array] = {}
        self.k_bias: dict[int, mx.array] = {}
        self.v_bias: dict[int, mx.array] = {}
        self.live_kv: dict[int, Qwen4SympQE8Layer] = {}
        self.qsa_k_raw: dict[int, mx.array | None] = {}
        self.qsa_k_cmp: dict[int, mx.array | None] = {}
        self.ple_ctx: dict[int, np.ndarray | None] = {}
        self.ple_conv: dict[int, mx.array | None] = {}

        # Per-step state for speculative verification.
        self._reset_gdn_history()
        self.gdn_conv_hist: dict[int, list[mx.array] | mx.array | tuple[mx.array, mx.array]] = {}
        self.gdn_rec_hist: dict[int, list[mx.array]] = {}
        self.gdn_rec_rollback: dict[int, tuple] = {}
        self.ple_conv_hist: dict[int, list[mx.array] | tuple[mx.array, mx.array]] = {}
        self.qsa_raw_hist: dict[int, tuple[mx.array, mx.array]] = {}
        self.qsa_tree_hist: dict[int, tuple] = {}
        self.ple_ctx_hist: dict[int, np.ndarray | tuple[np.ndarray, np.ndarray]] = {}

    def _reset_gdn_history(self) -> None:
        self._gdn_pending: int = 0
        self._gdn_pending_slots: list[int] = []
        self._gdn_write_half: int = 0
        self._gdn_last_write_off: int = 0
        self._gdn_last_deferred_write: bool = False
        self._gdn_flush_fn: Any = None

    def flush_deferred_gdn(self) -> None:
        """Materialise any deferred native GDN rollback steps into `self.gdn_rec`."""
        if (self._gdn_pending > 0 or self._gdn_pending_slots) and self._gdn_flush_fn is not None:
            self._gdn_flush_fn()

    def clear_verify_history(self) -> None:
        self._native_rollback = None
        self._native_tree_commit = None
        self.gdn_conv_hist.clear()
        self.gdn_rec_hist.clear()
        self.gdn_rec_rollback.clear()
        self.ple_conv_hist.clear()
        self.qsa_raw_hist.clear()
        self.qsa_tree_hist.clear()
        self.ple_ctx_hist.clear()

    def commit_tree_verify(
        self,
        path_nodes: list[int],
        start_pos: int,
        *,
        layers: list[Any],
        cos_table: mx.array,
        sin_table: mx.array,
    ) -> None:
        """Bit-exact commit of ANY accepted tree path across GDN, PLE, QSA KV, and QSA indexer."""
        n_keep = len(path_nodes)
        if self._native_tree_commit is not None:
            engine, _, _ = self._native_tree_commit
            engine.commit_tree(self, path_nodes, start_pos)
            for li, pch in self.ple_ctx_hist.items():
                assert isinstance(pch, tuple)
                prev_ctx, ids_np = pch
                ctx_len = self.cfg.ngram_size - 1
                kept_ids = ids_np[:, path_nodes]
                full = np.concatenate([prev_ctx, kept_ids], axis=1)
                self.ple_ctx[li] = full[:, -ctx_len:].copy()
            self.seen_tokens = start_pos + n_keep
            self.clear_verify_history()
            return
        path_mx = mx.array(path_nodes, dtype=mx.uint32)
        path_i32 = mx.array(path_nodes, dtype=mx.int32)
        is_linear_prefix = path_nodes == list(range(n_keep))

        for li, hl in self.gdn_conv_hist.items():
            assert isinstance(hl, tuple)
            prev, inputs = hl
            seq = inputs[path_i32]
            if n_keep >= 3:
                self.gdn_conv[li] = seq[-3:][None]
            else:
                self.gdn_conv[li] = mx.concatenate([prev[n_keep:], seq], axis=0)[None]
        for li, hl in self.gdn_rec_hist.items():
            self.gdn_rec[li] = hl[path_nodes[-1]]
        for li, rb in self.gdn_rec_rollback.items():
            S_prev, x_gdn, ab_f, A_exp_neg, dt_bias, HK, HV, DK, DV = rb
            (S_kept,) = _q4_gdn_rollback_path_ab_k(
                inputs=[x_gdn, ab_f, A_exp_neg, dt_bias, S_prev, path_mx, _u32(n_keep)],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV),
                threadgroup=(32, 8, 1),
                output_shapes=[(HV, DV, DK)],
                output_dtypes=[mx.float32],
            )
            self.gdn_rec[li] = mx.expand_dims(S_kept, axis=0)
        for li, ph in self.ple_conv_hist.items():
            assert isinstance(ph, tuple)
            st_init, gv_norm = ph
            st_len = int(st_init.shape[1])
            seq = gv_norm[:, path_i32, :]
            if n_keep >= st_len:
                self.ple_conv[li] = mx.array(seq[:, -st_len:, :])
            else:
                self.ple_conv[li] = mx.concatenate([st_init[:, n_keep:, :], seq], axis=1)
        for li, pch in self.ple_ctx_hist.items():
            assert isinstance(pch, tuple)
            prev_ctx, ids_np = pch
            ctx_len = self.cfg.ngram_size - 1
            kept_ids = ids_np[:, path_nodes]
            full = np.concatenate([prev_ctx, kept_ids], axis=1)
            self.ple_ctx[li] = full[:, -ctx_len:].copy()

        # Compact QSA KV (only if an alternate branch won) and update indexer ring/groups along path.
        for li, (ring_old, ik_tree, k_new, v_new, cos_t, sin_t, custom_rope) in self.qsa_tree_hist.items():
            if not is_linear_prefix:
                self.append_kv(li, start_pos, k_new[:, :, path_i32, :], v_new[:, :, path_i32, :], allow_flush=False)
            self.qsa_k_raw[li] = ring_old
            layers[li]._update_qsa_indexer(
                ik_tree[:, path_i32, :],
                cos_t[:, path_i32, :],
                sin_t[:, path_i32, :],
                cos_table,
                sin_table,
                self,
                start_pos=start_pos,
                record_hist=False,
                custom_rope=custom_rope,
            )

        self.seen_tokens = start_pos + n_keep
        self._alloc_gen += 1
        if self.live_kv_mode == "e8":
            for lv in self.live_kv.values():
                lv.truncate(self.seen_tokens)
        self.clear_verify_history()

    def rollback_verify(
        self,
        n_keep: int,
        start_pos: int,
        prev_ple_ctx: dict[int, np.ndarray] | None = None,
        kept_ids: list[int] | None = None,
    ) -> None:
        """Restore recurrent states and the raw indexer ring at the accepted boundary."""
        if self._native_rollback is not None:
            engine, _, _ = self._native_rollback
            engine.rollback(self, n_keep, start_pos)
            if self.ple_ctx_hist:
                for li, hist in self.ple_ctx_hist.items():
                    self.ple_ctx[li] = hist[:, n_keep : n_keep + self.cfg.ngram_size - 1].copy()
            elif prev_ple_ctx is not None and kept_ids is not None:
                ctx_len = self.cfg.ngram_size - 1
                for li, prev in prev_ple_ctx.items():
                    seq = np.concatenate([prev[0], np.asarray(kept_ids, dtype=np.int64)])
                    self.ple_ctx[li] = seq[-ctx_len:].reshape(1, ctx_len).copy()
            self.seen_tokens = start_pos + n_keep
            self.clear_verify_history()
            return
        idx = n_keep - 1
        for li, hl in self.gdn_conv_hist.items():
            if isinstance(hl, tuple):
                prev, inputs = hl
                kept = inputs[max(0, n_keep - 3) : n_keep]
                if n_keep < 3:
                    kept = mx.concatenate([prev[n_keep:], kept], axis=0)
                self.gdn_conv[li] = kept[None]
            elif isinstance(hl, mx.array):
                self.gdn_conv[li] = hl[idx : idx + 1]
            else:
                self.gdn_conv[li] = hl[idx]
        for li, hl in self.gdn_rec_hist.items():
            self.gdn_rec[li] = hl[idx]
        for li, rb in self.gdn_rec_rollback.items():
            if len(rb) == 9:
                S_prev, x_gdn, ab_f, A_exp_neg, dt_bias, HK, HV, DK, DV = rb
                (S_kept,) = _q4_gdn_rollback_ab_k(
                    inputs=[x_gdn, ab_f, A_exp_neg, dt_bias, S_prev, _u32(n_keep)],
                    template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                    grid=(32, DV, HV),
                    threadgroup=(32, 8, 1),
                    output_shapes=[(HV, DV, DK)],
                    output_dtypes=[mx.float32],
                )
            else:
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
                self.ple_ctx[li] = hist[:, n_keep : n_keep + self.cfg.ngram_size - 1].copy()
        elif prev_ple_ctx is not None and kept_ids is not None:
            ctx_len = self.cfg.ngram_size - 1
            for li, prev in prev_ple_ctx.items():
                seq = np.concatenate([prev[0], np.asarray(kept_ids, dtype=np.int64)])
                self.ple_ctx[li] = seq[-ctx_len:].reshape(1, ctx_len).copy()
        self.seen_tokens = start_pos + n_keep
        self._alloc_gen += 1
        if self.live_kv_mode == "e8":
            for lv in self.live_kv.values():
                lv.truncate(self.seen_tokens)
        self.clear_verify_history()

    def enable_live_kv(self, mode: str = "e8") -> None:
        """Enable `SympQ-E8` live KV compression, migrating any existing uncompressed KV layers."""
        if mode != "e8" or self.live_kv_mode == "e8":
            return
        self.live_kv_mode = "e8"
        if not self.k_cache:
            return
        seen = self.seen_tokens
        layers = sorted(self.k_cache.keys())
        for li in layers:
            lv = Qwen4SympQE8Layer()
            if seen > 0:
                step = 8192
                for p in range(0, seen, step):
                    q = min(seen, p + step)
                    if self.bits:
                        k_bf = mx.dequantize(
                            self.k_cache[li][:, :, p:q],
                            self.k_scale[li][:, :, p:q],
                            self.k_bias[li][:, :, p:q],
                            group_size=32,
                            bits=self.bits,
                        )
                        v_bf = mx.dequantize(
                            self.v_cache[li][:, :, p:q],
                            self.v_scale[li][:, :, p:q],
                            self.v_bias[li][:, :, p:q],
                            group_size=32,
                            bits=self.bits,
                        )
                    else:
                        k_bf = self.k_cache[li][:, :, p:q]
                        v_bf = self.v_cache[li][:, :, p:q]
                    lv.append(p, k_bf, v_bf, allow_flush=True)
                    del k_bf, v_bf
            self.live_kv[li] = lv
            for name in self._kv_names:
                getattr(self, name).pop(li, None)
            if seen >= 32768:
                mx.clear_cache()
        mx.clear_cache()

    def _capacity_for(self, needed: int) -> int:
        if needed <= self.cap:
            return self.cap
        return _grown_capacity(self.cap, needed, self.cfg.indexer_compress_ratio)

    def ensure_capacity(self, needed: int, batch_size: int = 1) -> None:
        if needed <= self.cap:
            return
        self._native_owned = False
        gs = self.cfg.indexer_compress_ratio
        new_cap = self._capacity_for(needed)
        flush_each = new_cap >= 65536
        if self.live_kv_mode != "e8":
            for name in self._kv_names:
                buffers = getattr(self, name)
                for li in list(buffers):
                    old = buffers.pop(li)
                    grown = _pad_capacity(old, 2, new_cap)
                    del old
                    buffers[li] = grown
                    if flush_each and name in ("k_cache", "v_cache"):
                        mx.clear_cache()
        for li in list(self.qsa_k_cmp):
            old = self.qsa_k_cmp.pop(li)
            grown = _pad_capacity(old, 1, new_cap // gs)
            del old
            self.qsa_k_cmp[li] = grown
        if flush_each:
            mx.clear_cache()
        self.cap = new_cap
        self._alloc_gen += 1

    def pending_kv_bytes(self, needed: int, batch_size: int = 1) -> int:
        """Estimate additional KV and pooled indexer storage before the first chunk."""
        cfg = self.cfg
        gs = cfg.indexer_compress_ratio
        capacity = self._capacity_for(needed)
        layers = cfg.layer_types.count("full_attention")
        groups = (capacity * layers - self.cap * len(self.qsa_k_cmp)) // gs
        if self.live_kv_mode == "e8":
            # Compressed SympQ-E8 payload (~625 B/tok/layer across 2 heads) + bounded 5.3 MB tail/layer.
            cur_live = sum(lv.nbytes() for lv in self.live_kv.values())
            est_live = layers * (int(needed) * 630 + (6 << 20))
            return max(0, est_live - cur_live) + batch_size * groups * cfg.indexer_head_dim * 2
        width = cfg.num_key_value_heads * cfg.head_dim
        # Quantised rows store a 16-bit scale and bias per group of 32.
        row = width * self.bits // 8 + width // 32 * 4 if self.bits else width * 2
        kv_rows = capacity * layers - self.cap * len(self.k_cache)
        return batch_size * (kv_rows * 2 * row + groups * cfg.indexer_head_dim * 2)

    def append_kv(self, li: int, start: int, k: mx.array, v: mx.array, *, allow_flush: bool = True):
        """Append a chunk and return packed K/V components, still at cache capacity."""
        if self.live_kv_mode == "e8":
            lv = self.live_kv.get(li)
            if lv is None:
                lv = Qwen4SympQE8Layer()
                self.live_kv[li] = lv
            lv.append(start, k, v, allow_flush=allow_flush)
            return None, None
        stored = []
        for x, names in ((k, self._kv_names[:3]), (v, self._kv_names[3:])):
            parts = mx.quantize(x, group_size=32, bits=self.bits) if self.bits else (x,)
            group = []
            for part, name in zip(parts, names):
                buffers = getattr(self, name)
                if li not in buffers:
                    b, h, _, d = part.shape
                    buffers[li] = mx.zeros((b, h, self.cap, d), dtype=part.dtype)
                    self._alloc_gen += 1
                buffers[li][:, :, start : start + x.shape[2]] = part
                group.append(buffers[li])
            stored.append(group)
        return stored

    def write_raw_ring(self, li: int, ring: mx.array, raw: mx.array, start: int) -> None:
        self.qsa_k_raw[li] = _write_ring(ring, raw, start)
        self._alloc_gen += 1

    def materialize(self, *outputs) -> None:
        live_arrays = [a for lv in self.live_kv.values() for a in lv.pending_arrays()]
        mx.eval(
            *outputs,
            *live_arrays,
            self.gdn_rec,
            self.gdn_conv,
            self.ple_conv,
            self.qsa_k_raw,
            self.qsa_k_cmp,
            *(getattr(self, name) for name in self._kv_names),
        )

    def clone_state(self) -> dict[str, Any]:
        self.flush_deferred_gdn()
        self._native_owned = False
        self._native_aliased = True
        return {
            "seen": self.seen_tokens,
            "rope_delta": self.rope_delta,
            "qsa_k_raw": {li: None if r is None else mx.array(r) for li, r in self.qsa_k_raw.items()},
            "gdn_conv": {li: None if a is None else mx.array(a) for li, a in self.gdn_conv.items()},
            "gdn_rec": dict(self.gdn_rec),
            "ple_ctx": {k: None if v is None else v.copy() for k, v in self.ple_ctx.items()},
            "ple_conv": {li: None if a is None else mx.array(a) for li, a in self.ple_conv.items()},
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        # A restored snapshot has no connection to the previous verification slots.
        self._reset_gdn_history()
        self._native_owned = False
        self._native_aliased = True
        self._alloc_gen += 1
        self.seen_tokens = snap["seen"]
        self.rope_delta = snap.get("rope_delta", 0)
        self.qsa_k_raw = {li: None if r is None else mx.array(r) for li, r in snap["qsa_k_raw"].items()}
        self.gdn_conv = {li: None if a is None else mx.array(a) for li, a in snap["gdn_conv"].items()}
        self.gdn_rec = dict(snap["gdn_rec"])
        self.ple_ctx = {k: None if v is None else v.copy() for k, v in snap["ple_ctx"].items()}
        self.ple_conv = {li: None if a is None else mx.array(a) for li, a in snap["ple_conv"].items()}
        if self.live_kv_mode == "e8":
            for lv in self.live_kv.values():
                lv.truncate(self.seen_tokens)
        self.clear_verify_history()

    def snapshot_cpu(self, n_tokens: int | None = None) -> dict[str, Any]:
        """Compact snapshot in unified memory. Recurrent state is exact at the current boundary."""
        seen = self.seen_tokens
        if n_tokens is not None and n_tokens != seen:
            raise ValueError("Qwen4 snapshots must be taken at the current token boundary")
        snap = self.clone_state()
        snap.update(seen_tokens=seen, kv_mode=self.kv_mode, live_kv_mode=self.live_kv_mode)
        if self.live_kv_mode == "e8":
            for name in self._kv_names:
                snap[name] = {}
            snap["live_kv"] = {li: lv.snapshot_cpu() for li, lv in self.live_kv.items()}
        else:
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
        if snap.get("live_kv_mode") == "e8":
            self.live_kv_mode = "e8"
            for name in self._kv_names:
                setattr(self, name, {})
            self.live_kv = {li: Qwen4SympQE8Layer.from_snapshot(s) for li, s in snap.get("live_kv", {}).items()}
        else:
            self.live_kv_mode = "off"
            self.live_kv = {}
            for name in self._kv_names:
                setattr(self, name, {li: _pad_capacity(a, 2, self.cap) for li, a in snap[name].items()})
        self.qsa_k_cmp = {li: _pad_capacity(a, 1, self.cap // gs) for li, a in snap["qsa_k_cmp"].items()}
        self.restore_state(snap)
        self.clear_verify_history()


class Qwen4DrafterCacheMLX:
    """Tiny pre-allocated 2-layer causal KV cache for `Qwen4DrafterMLX` (~4 KB/token)."""

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, max_seq: int = 2048):
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.cap = max(1, int(max_seq))
        self.clear()

    def clear(self) -> None:
        self.seen = 0
        self.last_hidden: mx.array | None = None
        self.k = [mx.zeros((1, self.n_kv_heads, self.cap, self.head_dim), dtype=mx.bfloat16) for _ in range(self.n_layers)]
        self.v = [mx.zeros((1, self.n_kv_heads, self.cap, self.head_dim), dtype=mx.bfloat16) for _ in range(self.n_layers)]

    def pending_kv_bytes(self, needed: int, batch_size: int = 1) -> int:
        capacity = self.cap if needed <= self.cap else _grown_capacity(self.cap, needed)
        rows = max(0, batch_size * capacity - self.k[0].shape[0] * self.cap)
        return rows * self.n_layers * self.n_kv_heads * self.head_dim * 4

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
        snap = {
            "seen": self.seen,
            "last_hidden": self.last_hidden,
            "k": [mx.array(a[:, :, : self.seen]) for a in self.k],
            "v": [mx.array(a[:, :, : self.seen]) for a in self.v],
        }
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


__all__ = [
    "Qwen4CacheMLX",
    "Qwen4DrafterCacheMLX",
    "_Qwen4RotaryMLX",
    "_grown_capacity",
    "_pad_capacity",
    "_write_ring",
]
