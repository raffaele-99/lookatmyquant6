"""High-efficiency Apple Silicon MLX / Metal 4 inference engine for LookAtMyQuant
`qwen4-packed-1` and `qwen4-packed-1-split` models.

Orchestrates layer loading, prefill, rotary embeddings, and vision row injection
on top of the cohesive submodules in `runtime_mlx/qwen4/{cache,layers,kernels,drafter,mtp,generate,prompt_cache}.py`.
"""
from __future__ import annotations

import json
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import mlx.core as mx
import numpy as np

from .codec import (
    ColdExpertBlobStore,
    PLETableReader,
    Qwen4Config,
    SplitRouters,
    is_rtr_fmt,
    normalize_qwen4_kv,
    resolve_ple_table_dir,
)

# Backwards-compatible re-exports imported by tests and callers from `runtime_mlx.qwen4.model`.
from ..common.repack import rot_apply_vec as _rot_apply_vec
from ..common.speculative import (
    sampling_probs as _sampling_probs,
    verify_sampled as _verify_sampled,
)
from ..common.capacity import InferenceCancelled, current_cancel_check, current_capacity_controller
from ..common.dense_stage import build_fast_luts
from ..common.kkt_quota import select_ubc_l2_experts, solve_kkt_quotas
from ..common.lookahead import BilinearLookaheadPredictor
from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from ..vision_common import IMAGE_TOKEN_ID
from .cache import (
    Qwen4CacheMLX,
    Qwen4DrafterCacheMLX,
    _Qwen4RotaryMLX,
    _grown_capacity,
    _pad_capacity,
    _write_ring,
)
from .drafter import Qwen4DrafterMLX, _drafter_attention
from .generate import stream_qwen4
from .kernels import _qsa_attention, build_qwen4_tree_plan
from .layers import Qwen4DecoderLayerMLX, Qwen4GatedResidualMLX
from .live_kv import resolve_qwen4_live_kv_mode
from .linear import (
    FusedDenseStageMLX,
    PackedQwen4EmbedMLX,
    PackedQwen4LMHeadMLX,
    PackedQwen4LinearMLX,
    _default_qwen4_gpu_embed,
    default_qwen4_prefill_chunk,
)
from .mapped_moe import load_layer_tensors
from .moe import PackedQwen4MoEMLX
from .split_moe import _LookaheadPrefetchRing
from .ops import (
    _apply_partial_rope_mx,
    _projection_rows,
    _steering_linear,
    qwen4_rms_norm_gated_mx,
    qwen4_rms_norm_mx,
)
from .prompt_cache import Qwen4PromptCache

if TYPE_CHECKING:
    from .mtp import Qwen4NativeMTPCacheMLX, Qwen4NativeMTPMLX


@contextmanager
def _prefill_buffers(length: int, *, total_seq: int = 0, native_engines=(), mapped_bytes: int = 0):
    """Bound free MLX buffers on smaller Macs and restore the caller's allocator policy."""
    if length < 256 or not 0 < apple_silicon_memory_bytes() < HIGH_RAM_BYTES:
        yield
        return
    from ..common.native_metal import mlx_prefill_wired_scope

    # The free pool also counts towards the process footprint alongside a long KV cache.
    limit = (128 if mapped_bytes and total_seq >= 131072 else 512) << 20
    previous = mx.set_cache_limit(limit)
    if previous < limit:
        mx.set_cache_limit(previous)
    try:
        with mlx_prefill_wired_scope(
            length, total_seq=total_seq, native_engines=native_engines, wired_headroom_bytes=mapped_bytes,
        ):
            yield
    finally:
        if previous > limit:
            mx.set_cache_limit(previous)


def _prefill_ranges(length: int, step: int, block: int, dense_left: int, *, pair_sparse: bool = False):
    """Group complete blocks without crossing the dense-to-sparse attention transition."""
    full = length - length % block
    dense = min(full, max(0, dense_left // block * block))
    # Large resident batches can process the last short projection block
    # with its sparse neighbours. Keep the dense boundary and first PLE cap.
    if step > 1024 and full > dense and dense >= dense_left:
        full = length
    first = True
    for start, stop in ((0, dense), (dense, full)):
        i = start
        while i < stop:
            # Keep chunk 0 at <= 1024 so cold PLE reads do not double the initial stall.
            take = min(1024, step) if (first and step > 1024 and (stop - i) > 1024) else step
            # Batch two complete sparse chunks for MoE. Preserve the original partial tail.
            if pair_sparse and not first and i >= dense_left and stop - i >= 2 * step:
                take = 2 * step
            hi = min(i + take, stop)
            yield i, hi
            first = False
            i = hi
    if full < length:
        yield full, length


def _prefill_batches(ids, ranges, layers, cache, pool):
    """Pipeline PLE table reads one chunk ahead using deterministic token-ID contexts."""
    chunks = list(ranges)
    if not chunks:
        return
    if pool is None or not layers:
        for i, stop in chunks:
            yield i, stop, None
        return

    ctx_len = max(0, int(layers[0].cfg.ngram_size) - 1)
    eos_id = int(layers[0].cfg.eos_token_id)
    B = ids.shape[0]
    ctxs: dict[int, np.ndarray] = {}
    for layer in layers:
        prev = cache.ple_ctx.get(layer.layer_idx)
        ctxs[layer.layer_idx] = (
            np.asarray(prev, dtype=np.int64)
            if prev is not None
            else np.full((B, ctx_len), eos_id, dtype=np.int64)
        )

    def _submit(i: int, stop: int) -> dict:
        part = ids[:, i:stop]
        pending = {
            layer.layer_idx: pool.submit(layer.read_ple, part, ctxs[layer.layer_idx])
            for layer in layers
        }
        if ctx_len > 0:
            for layer in layers:
                li = layer.layer_idx
                hist = np.concatenate([ctxs[li], part], axis=1)
                ctxs[li] = hist[:, -ctx_len:].copy()
        return pending

    cur_pending = _submit(*chunks[0])
    for idx, (i, stop) in enumerate(chunks):
        next_pending = _submit(*chunks[idx + 1]) if idx + 1 < len(chunks) else None
        yield i, stop, cur_pending
        cur_pending = next_pending


def _prefill_drafter(drafter, d_kv, embeddings, h, block, positions):
    """Keep the shifted first projection at the original block length minus one."""
    for lo in range(0, h.shape[1], block):
        hi = min(lo + block, h.shape[1])
        offset = lo + int(lo == 0 and d_kv.last_hidden is None)
        if offset == hi:
            continue
        if offset:
            previous = h[:, offset - 1 : hi - 1]
        else:
            previous = mx.concatenate([d_kv.last_hidden, h[:, : hi - 1]], axis=1)
        tok_emb = embeddings[:, offset:hi]
        if drafter.needs_wide_hidden:
            drafter.update_cache(
                tok_emb, previous, kv_cache=d_kv,
                position_ids_3d=None if positions is None else positions[:, offset:hi],
            )
        else:
            drafter.step(tok_emb, previous, kv_cache=d_kv)


def _stage_prefill_kv(cache: Qwen4CacheMLX, stop: int, end: int, reserved: int) -> None:
    """Grow a fresh target cache in 32K steps. Retain the caller's final decode capacity."""
    if cache.seen_tokens and stop <= cache.cap:
        return
    block = 32768
    cap = ((stop + block - 1) // block) * block
    if cap >= end:
        cap = reserved
    if cache.seen_tokens:
        cache.ensure_capacity(cap)
    else:
        # No buffers exist until the first full-attention layer appends its keys.
        cache.cap = cap


class Qwen4MLXModel(_Qwen4RotaryMLX):
    """Complete Apple Silicon MLX `qwen4-packed-1` and `qwen4-packed-1-split` engine."""

    _mapped_expert_bytes = 0

    def __init__(
        self,
        packed_dir: str | Path,
        router_mode: str | None = None,
        cold_cache_mb: int | None = None,
        ple_ram_mb: float = 0.0,
        kv_mode: str | None = None,
        ple_table: str | Path | None = None,
        gpu_expert_cache_mb: int | None = None,
    ):
        self.kv_mode = normalize_qwen4_kv(kv_mode, cuda=False)
        self.packed_dir = Path(packed_dir)
        self._prefix_identity = uuid4().hex
        self._disk_fp_cache: dict[tuple, str] = {}
        self._draft_embed_cache: tuple[mx.array, dict[int, int]] | None = None
        self._draft_embed_checked: bool = False
        self._native_engine: Any = None
        self._native_checked: bool = False
        self._repack_config: tuple[int, int, int] = (
            int(os.environ.get("LAMQ_QWEN4_REPACK_HC", "6")),
            int(os.environ.get("LAMQ_QWEN4_REPACK_DENSE", "5")),
            int(os.environ.get("LAMQ_QWEN4_REPACK_HEAD", "0")),
        )
        self.manifest = json.loads((self.packed_dir / "manifest.json").read_text())
        cfg = json.loads((self.packed_dir / "config.json").read_text())
        self.config = Qwen4Config.from_dict(cfg)
        self.is_split = str(self.manifest.get("format", "")).endswith("-split")
        if gpu_expert_cache_mb is None:
            raw_gpu_cache = os.environ.get("LAMQ_QWEN4_GPU_EXPERT_CACHE_MB", "0").strip() or "0"
            resolved_gpu_cache_mb = int(raw_gpu_cache)
        else:
            resolved_gpu_cache_mb = int(gpu_expert_cache_mb)
        self.gpu_expert_cache_mb = max(0, resolved_gpu_cache_mb) if self.is_split else 0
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

        layer_metas = [
            json.loads((self.packed_dir / f"layer_{i:02d}_meta.json").read_text())
            for i in range(self.config.num_hidden_layers)
        ]
        overlay_paths = None
        if self.manifest.get("weight_overlay") is not None:
            from .swift_overlay import validate_weight_overlay

            overlay_paths = validate_weight_overlay(
                self.packed_dir, self.manifest, layer_metas, steering.keys(),
            )

        with ExitStack() as opened:
            self.embed = PackedQwen4EmbedMLX(self.packed_dir, luts_np, gpu_resident=False if self.is_split else None)
            opened.callback(self.embed.close)
            self.lm_head = PackedQwen4LMHeadMLX(self.packed_dir, self.luts, self.fast_luts)
            self.ple_reader = PLETableReader(ple_dir, luts_np, ple_ram_mb) if ple_dir is not None else None
            if self.ple_reader is not None:
                opened.callback(self.ple_reader.close)

            # Stream cold experts from read-only mmap + macOS unified page cache by default
            # (zero extra Python heap cache; explicit cold_cache_mb still enables host caching).
            init_cold_bytes = (0 if cold_cache_mb is None else int(cold_cache_mb)) * 1024 * 1024
            self.cold_store = (
                ColdExpertBlobStore(
                    self.packed_dir,
                    layer_metas,
                    max_cache_bytes=init_cold_bytes,
                    cache_by_layer=True,
                    adaptive=False,
                )
                if self.is_split
                else None
            )
            if self.cold_store is not None:
                opened.callback(self.cold_store.close)
                if self.gpu_expert_cache_mb > 0:
                    n_split_layers = max(1, len(self.cold_store._index))
                    self.cold_store.gpu_expert_cache_per_layer_bytes = (
                        self.gpu_expert_cache_mb * 1024 * 1024
                    ) // n_split_layers

            self.layers: list[Qwen4DecoderLayerMLX] = []
            for i in range(self.config.num_hidden_layers):
                lt, mapped = load_layer_tensors(self.packed_dir / f"layer_{i:02d}_packed.safetensors", layer_metas[i])
                if mapped is not None:
                    opened.callback(mapped.close)
                    self._mapped_expert_bytes += mapped.nbytes
                if overlay_paths is not None:
                    ov = mx.load(str(overlay_paths[i]))
                    for key, tensor in ov.items():
                        if tensor.dtype != mx.bfloat16:
                            raise ValueError(f"Overlay tensor {key!r} must be bfloat16, got {tensor.dtype}")
                        if not (key.startswith("lin.") and key.endswith(".dense")):
                            raise ValueError(f"Unexpected overlay tensor key {key!r}")
                        prefix = f"lin.{key.removeprefix('lin.').removesuffix('.dense')}."
                        for stale in [k for k in lt if k.startswith(prefix)]:
                            del lt[stale]
                        lt[key] = tensor
                    del ov
                self.layers.append(Qwen4DecoderLayerMLX(
                    i, lt, layer_metas[i], steering, self.luts, self.fast_luts, self.config,
                    ple_reader=self.ple_reader, cold_store=self.cold_store, mapped=mapped,
                ))
                del lt
                # Reuse pooled staging buffers across layers, flushing periodically to keep peak bounded.
                if (i + 1) % 8 == 0:
                    mx.clear_cache()

            self.final_mixer = Qwen4GatedResidualMLX(
                "model.language_model.hyper_connection_mixer", None, None, None, steering, self.luts, self.fast_luts, self.config, use_combine=False,
            )
            self._ple_layers = [layer for layer in self.layers if layer.has_ple]
            self._ple_pool = (
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-decode")
                if self._ple_layers
                else None
            )
            if self._ple_pool is not None:
                opened.callback(self._ple_pool.shutdown, wait=True)

            super().__init__(self.config, self.config.rope_theta)
            self._ensure_rope(max(8192, min(self.config.max_position_embeddings, 32768)))
            self._la_ring: _LookaheadPrefetchRing | None = None
            self._la_predictor: BilinearLookaheadPredictor | None = None
            self._init_split_lookahead()
            if self._la_ring is not None:
                opened.callback(self._la_ring.drain)
            mx.clear_cache()

            self._close_files = weakref.finalize(self, opened.pop_all().close)

    def _init_split_lookahead(self) -> None:
        """Build Rank-32 bilinear `k=+1` lookahead tables and staging ring on GPU-cached Split models."""
        if (
            not self.is_split
            or self.cold_store is None
            or self.gpu_expert_cache_mb <= 0
            or os.environ.get("LAMQ_QWEN4_LOOKAHEAD", "1") == "0"
        ):
            for lyr in self.layers:
                se = getattr(lyr.mlp, "_split_experts", None)
                if se is not None:
                    se._la_ring = None
                    se._la_predictor = None
                    se._next_split = None
                    se._next_router_w = None
            return
        split_pairs = [
            (lyr.layer_idx, lyr.mlp, lyr.mlp._split_experts)
            for lyr in self.layers
            if getattr(lyr.mlp, "_split_experts", None) is not None
            and lyr.mlp._split_experts.has_gpu_cache
        ]
        if len(split_pairs) < 2:
            return
        if self._la_ring is None:
            max_rec = max(
                (
                    max(sp._dyn_pool._expert_nbytes)
                    for _, _, sp in split_pairs
                    if sp._dyn_pool is not None and sp._dyn_pool._expert_nbytes
                ),
                default=(512 << 10),
            )
            slot_bytes = ((max(max_rec, 512 << 10) + 65535) // 65536) * 65536
            self._la_ring = _LookaheadPrefetchRing(self.cold_store, n_slots=24, slot_bytes=slot_bytes)
        layer_ids = [li for li, _, _ in split_pairs]
        rw_list = [np.asarray(mlp.router_w.astype(mx.float32), dtype=np.float32) for _, mlp, _ in split_pairs]
        self._la_predictor = BilinearLookaheadPredictor(
            layer_ids,
            rw_list,
            top_k=self.config.num_experts_per_tok,
            scan_k=24,
            rank=32,
        )
        for idx, (_, _, sp) in enumerate(split_pairs):
            sp._la_ring = self._la_ring
            sp._la_predictor = self._la_predictor
            if idx + 1 < len(split_pairs):
                _, nxt_mlp, nxt_sp = split_pairs[idx + 1]
                sp._next_split = nxt_sp
                sp._next_router_w = nxt_mlp.router_w
            else:
                sp._next_split = None
                sp._next_router_w = None

    def _rebalance_split_kkt_and_ubc(self, splits: list[Any]) -> None:
        """Apply Lagrange KKT per-layer GPU cache quotas and Exclusive Dual-FD Rank-2 UBC L2 selection."""
        if not splits or self.cold_store is None:
            return
        if (
            len(splits) > 1
            and self.gpu_expert_cache_mb > 0
            and os.environ.get("LAMQ_QWEN4_KKT_QUOTA", "1") != "0"
        ):
            miss_mass = [float(getattr(sp, "_last_prefill_miss_bytes", 0.0)) for sp in splits]
            if sum(miss_mass) > 0.0:
                total_budget = int(self.gpu_expert_cache_mb) * 1024 * 1024
                cur_quotas = [float(sp._dyn_pool.allocated_bytes) for sp in splits]
                layer_caps = [
                    sum(sp._dyn_pool._expert_nbytes[e] for e in sp._dyn_pool._cold_eids)
                    for sp in splits
                ]
                targets = solve_kkt_quotas(
                    total_budget,
                    miss_mass,
                    cur_quotas,
                    layer_caps=layer_caps,
                    min_ratio=0.45,
                    max_ratio=2.10,
                )
                resized_any = False
                need_resize = [
                    (sp, tgt)
                    for sp, tgt in zip(splits, targets)
                    if sp._dyn_pool.allocated_bytes > 0
                    and abs(tgt - sp._dyn_pool.allocated_bytes) / float(sp._dyn_pool.allocated_bytes) >= 0.12
                ]
                eng = getattr(self, "_native_engine", None)
                if need_resize and eng is not None and hasattr(eng, "release_split_pools"):
                    eng.release_split_pools()
                try:
                    for sp, tgt in need_resize:
                        sp._sync_pool_fences()
                        if sp._dyn_pool.resize_budget(tgt, sp.index, self.cold_store, sp._last_prefill_counts):
                            resized_any = True
                    if resized_any:
                        mx.clear_cache()
                finally:
                    if need_resize and eng is not None:
                        eng.sync_split_pools_from_python()

        ubc_per_layer = self.cold_store.ubc_budget_bytes_per_layer()
        if ubc_per_layer > 0:
            for sp in splits:
                pool = sp._dyn_pool
                counts = sp._last_prefill_counts
                if pool is None or counts is None:
                    continue
                sizes_arr = np.asarray(pool._expert_nbytes, dtype=np.int64)
                ubc_set = select_ubc_l2_experts(
                    counts, sizes_arr, pool.resident_mask, sp.cold, ubc_per_layer,
                )
                self.cold_store.set_ubc_experts(sp.index, ubc_set)
        if getattr(self, "_native_engine", None) is not None:
            self._native_engine.sync_split_pools_from_python()

    def set_router_mode(self, mode: str) -> None:
        if not self.is_split:
            if mode != "stock":
                raise ValueError(f"Unknown router mode {mode!r} for a whole Qwen4 pack. Available mode: stock")
            return
        for layer, weight in zip(self.layers, self._split_routers.for_mode(mode)):
            layer.mlp.router_w = weight if weight.dtype in (mx.bfloat16, mx.float32) else weight.astype(mx.float32)
        self.active_router_mode = mode
        self._init_split_lookahead()
        if getattr(self, "_native_engine", None) is not None:
            self._native_engine.update_routers(self)

    def close(self) -> None:
        if getattr(self, "_native_drafter_engine", None) is not None and self._native_drafter_engine is not self._native_engine:
            self._native_drafter_engine.close()
        self._native_drafter_engine = None
        self._native_drafter_checked = False
        if self._native_engine is not None:
            self._native_engine.close()
            self._native_engine = None
        self._native_checked = False
        self._draft_embed_cache = None
        self._draft_embed_checked = False
        self._close_files()

    def _get_native_engine(self):
        from ..common.native_metal import native_metal_enabled

        if not native_metal_enabled():
            return None
        if not self._native_checked:
            self._native_checked = True
            from .native import Qwen4NativeEngine, can_use_native_qwen4

            if can_use_native_qwen4(self):
                self._native_engine = Qwen4NativeEngine(self)
        return self._native_engine

    def _get_native_drafter_engine(self):
        """Return full native engine for whole-RAM packs, or drafter-only Metal 4 engine for split packs."""
        from ..common.native_metal import native_metal_enabled

        if not native_metal_enabled():
            return None
        eng = self._get_native_engine()
        if eng is not None:
            return eng
        if not getattr(self, "_native_drafter_checked", False):
            self._native_drafter_checked = True
            from .native import Qwen4NativeEngine, can_use_native_qwen4_drafters

            if can_use_native_qwen4_drafters(self):
                self._native_drafter_engine = Qwen4NativeEngine(self, drafter_only=True)
        return getattr(self, "_native_drafter_engine", None)

    def gpu_expert_cache_stats(self) -> dict[str, int | float]:
        """Return aggregated dynamic GPU expert cache stats across all split MoE layers."""
        nat_eng = getattr(self, "_native_engine", None)
        nat_counters = (
            nat_eng.read_split_pool_counters()
            if (nat_eng is not None and hasattr(nat_eng, "read_split_pool_counters"))
            else {}
        )
        allocated = slots = resident = hits = misses = evictions = 0
        for li, layer in enumerate(self.layers):
            split = getattr(layer.mlp, "_split_experts", None)
            if split is not None:
                st = split.gpu_cache_stats()
                allocated += int(st["allocated_bytes"])
                slots += int(st["slots"])
                if li in nat_counters:
                    nh, nm, ne, nr = nat_counters[li]
                    resident += nr
                    hits += int(st["hits"]) + nh
                    misses += int(st["misses"]) + nm
                    evictions += int(st["evictions"]) + ne
                else:
                    resident += int(st["resident"])
                    hits += int(st["hits"])
                    misses += int(st["misses"])
                    evictions += int(st["evictions"])
        total = hits + misses
        return {
            "budget_mb": self.gpu_expert_cache_mb,
            "allocated_bytes": allocated,
            "slots": slots,
            "resident": resident,
            "hits": hits,
            "misses": misses,
            "evictions": evictions,
            "hit_rate": (hits / total) if total > 0 else 0.0,
        }

    @contextmanager
    def _gpu_cache_prefill_scope(self, *, prefill_tokens: int = 0):
        splits = [
            layer.mlp._split_experts
            for layer in self.layers
            if getattr(layer.mlp, "_split_experts", None) is not None
            and layer.mlp._split_experts.has_gpu_cache
        ]
        if self._la_ring is not None:
            self._la_ring.drain()
        if not splits:
            yield
            return
        if getattr(self, "_native_engine", None) is not None:
            self._native_engine.sync_split_pool_to_python()
        for sp in splits:
            sp.begin_prefill()
        completed = False
        try:
            yield
            completed = True
        finally:
            for sp in splits:
                sp.end_prefill(commit=completed)
            if completed:
                if prefill_tokens >= 256:
                    self._rebalance_split_kkt_and_ubc(splits)
                elif getattr(self, "_native_engine", None) is not None:
                    self._native_engine.sync_split_pools_from_python()

    def get_draft_embed_cache(self) -> tuple[mx.array, dict[int, int]] | None:
        """Lazily cache draft-vocab BF16 embeddings on GPU for whole-RAM packs (zero per-step host syncs)."""
        if self._draft_embed_checked:
            return self._draft_embed_cache
        self._draft_embed_checked = True
        if self.is_split or self.embed._gpu_dense is not None:
            return None
        if os.environ.get("LAMQ_QWEN4_DRAFT_GPU_EMBED", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        ids_np = self.lm_head.draft_vocab_ids_np
        if ids_np is None or ids_np.size == 0:
            return None
        table = self.embed.lookup_np(ids_np.reshape(1, -1))[0]
        mx.eval(table)
        stream = self.embed._stream
        if stream is not None and stream._mm is not None and hasattr(stream._mm, "madvise"):
            import mmap

            if hasattr(mmap, "MADV_DONTNEED"):
                try:
                    stream._mm.madvise(mmap.MADV_DONTNEED)
                except OSError:
                    pass
        id_map = {int(tid): idx for idx, tid in enumerate(ids_np.tolist())}
        self._draft_embed_cache = (table, id_map)
        return self._draft_embed_cache

    def make_cache(self, max_seq: int = 2048) -> Qwen4CacheMLX:
        n_qsa = self.config.layer_types.count("full_attention")
        lmode = resolve_qwen4_live_kv_mode(
            self.kv_mode,
            max_seq,
            n_qsa_layers=n_qsa,
            head_dim=self.config.head_dim,
            n_kv_heads=self.config.num_key_value_heads,
            active_bytes=mx.get_active_memory() + self._mapped_expert_bytes,
        )
        return Qwen4CacheMLX(self.config, max_seq=max_seq, kv_mode=self.kv_mode, live_kv_mode=lmode)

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
        final_norm_rows: int = 0,
        pending_ple=None,
        inputs_embeds: mx.array | None = None,
        image_embeds: mx.array | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        position_ids_3d: np.ndarray | None = None,
        rope_delta: int = 0,
        aux_layer_ids: tuple[int, ...] | None = None,
        spec_tree: Any = None,
    ):
        if logits_mode not in ("all", "last", "none"):
            raise ValueError("logits_mode must be 'all', 'last', or 'none'")
        if cache is not None:
            cache.flush_deferred_gdn()
        B, T = input_ids.shape
        if ids_np is None:
            ids_np = np.array(input_ids, dtype=np.int64)
        start_pos = cache.seen_tokens if cache is not None else 0
        end_pos = start_pos + T
        delta = int(rope_delta)
        if cache is not None and position_ids_3d is None and not delta:
            delta = cache.rope_delta
        tree_plan = (
            build_qwen4_tree_plan(spec_tree, start_pos=start_pos, delta=delta)
            if spec_tree is not None
            else None
        )
        # A resident MTP prefill can return wide states for all 16 rows.
        # Only the last row needs logits. Keep the split and full-logit limits.
        wide_prefill = (
            return_wide_hidden and not record_hist and aux_layer_ids is None
            and logits_mode != "all" and not self.is_split
        )
        native_rows = 16 if wide_prefill else 8
        if (
            cache is not None
            and B == 1
            and 1 <= T <= native_rows
            and tree_plan is None
            and position_ids_3d is None
            and delta == 0
            and image_embeds is None
            and cache.live_kv_mode == "off"
            and final_norm_rows == 0
            and all(r is None or int(r.shape[-1]) == self.config.indexer_head_dim for r in cache.qsa_k_raw.values())
        ):
            native_eng = self._get_native_engine()
            if native_eng is not None:
                return native_eng.forward(
                    ids_np,
                    cache,
                    record_hist=record_hist,
                    return_hidden=return_hidden,
                    return_wide_hidden=return_wide_hidden,
                    logits_mode=logits_mode,
                    inputs_embeds=inputs_embeds,
                    aux_layer_ids=aux_layer_ids,
                    pending_ple=pending_ple,
                )
        if cache is not None:
            cache._native_owned = False
        # Overlap Layer-1 PLE n-gram lookup with token embedding + Layer-0 GPU work during decode.
        if pending_ple is None and self._ple_pool is not None and cache is not None and T <= 32:
            if tree_plan is not None:
                pending_ple = {
                    layer.layer_idx: self._ple_pool.submit(
                        layer.read_ple_tree, ids_np, cache.ple_ctx.get(layer.layer_idx), tree_plan,
                    )
                    for layer in self._ple_layers
                }
            else:
                pending_ple = {
                    layer.layer_idx: self._ple_pool.submit(layer.read_ple, ids_np, cache.ple_ctx.get(layer.layer_idx))
                    for layer in self._ple_layers
                }
        if tree_plan is not None:
            pos_list = tree_plan["rope_pos"]
            self._ensure_rope(max(pos_list) + 1)
            pos_mx = mx.array(pos_list, dtype=mx.int32)
            cos = mx.expand_dims(self.cos_table[pos_mx], axis=0)
            sin = mx.expand_dims(self.sin_table[pos_mx], axis=0)
        else:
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

        is_gpu = mx.default_device() == mx.gpu
        custom_rope = position_ids_3d is not None or delta != 0
        h_norm_carry: mx.array | None = None
        n_layers = len(self.layers)
        aux_capture_layers = frozenset(lid + 1 for lid in aux_layer_ids) if aux_layer_ids else frozenset()
        capture_final_aux = n_layers in aux_capture_layers
        aux_captured: list[mx.array] = []
        need_final_norm = (logits_mode != "none") or (return_hidden and not return_wide_hidden) or capture_final_aux
        pipeline = is_gpu and not self.is_split and n_layers > 4
        mapped_pipeline = pipeline and self._mapped_expert_bytes > 0
        previous_layer = None
        tight_mem = False
        if pipeline and T >= 256 and 0 < apple_silicon_memory_bytes() < HIGH_RAM_BYTES:
            ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
            if ws > 0 and (ws - mx.get_active_memory()) < (4 << 30):
                tight_mem = True
        for li, layer in enumerate(self.layers):
            cap = aux_captured if li in aux_capture_layers else None
            if li + 1 < n_layers:
                nxt = self.layers[li + 1]
                nxt_w = nxt.attn_hc.hc_norm if not nxt.has_ple else None
            else:
                nxt_w = self.final_mixer.hc_norm if need_final_norm else None
            if nxt_w is not None:
                h, h_norm_carry = layer.forward_pass1(
                    h, ids_np, cos, sin, self.cos_table, self.sin_table, cache,
                    start_pos=start_pos, record_hist=record_hist, custom_rope=custom_rope,
                    h_norm_in=h_norm_carry, next_norm_w=nxt_w, is_gpu=is_gpu, pending_ple=pending_ple,
                    norm_tail=final_norm_rows if li + 1 == n_layers and return_wide_hidden and logits_mode == "last" else 0,
                    capture_aux=cap, tree_plan=tree_plan,
                )
            else:
                h = layer.forward_pass1(
                    h, ids_np, cos, sin, self.cos_table, self.sin_table, cache,
                    start_pos=start_pos, record_hist=record_hist, custom_rope=custom_rope,
                    h_norm_in=h_norm_carry, is_gpu=is_gpu, pending_ple=pending_ple,
                    capture_aux=cap, tree_plan=tree_plan,
                )
                h_norm_carry = None
            if not pipeline or li + 1 == n_layers:
                continue
            # Retire the embedding and first layer's temporaries before the next layer
            # allocates its buffers. Only tight working sets need this on every layer.
            if tight_mem or (mapped_pipeline and li == 0 and T >= 256):
                mx.eval(h, h_norm_carry)
            elif mapped_pipeline:
                # Submit the next layer before retiring the previous one. This bounds
                # in-flight DLPack views without draining the GPU between layers.
                mx.async_eval(h, h_norm_carry)
                if previous_layer is not None:
                    mx.eval(previous_layer)
                previous_layer = h
            # Start the GPU before the n-gram reads, then submit each group of
            # four layers while the host builds the next part of the graph.
            elif li == 0 or (li + 1) % 4 == 0:
                mx.async_eval(h, h_norm_carry)
        if cache is not None:
            cache.seen_tokens += T
            cache.rope_delta = delta
        if aux_layer_ids is not None:
            if capture_final_aux:
                h_final = self.final_mixer(h, h_norm=h_norm_carry)
                aux_captured.append(h_final)
                logits = None if logits_mode == "none" else self.lm_head(h_final[:, -1:] if logits_mode == "last" else h_final)
            elif logits_mode != "none":
                h_final = self.final_mixer(h, h_norm=h_norm_carry)
                logits = self.lm_head(h_final[:, -1:] if logits_mode == "last" else h_final)
            else:
                logits = None
            aux_hidden = mx.concatenate(aux_captured, axis=-1)
            return logits, aux_hidden
        # Native MTP consumes the residual before the final mixer. For its prompt
        # chunks only the last token requiring logits needs the target mixer.
        if return_wide_hidden:
            logits = None
            if logits_mode != "none":
                if logits_mode == "last":
                    h_sel = h[:, -1:]
                    hn_sel = h_norm_carry[:, -1:] if h_norm_carry is not None else None
                else:
                    h_sel, hn_sel = h, h_norm_carry
                logits = self.lm_head(self.final_mixer(h_sel, h_norm=hn_sel))
            return logits, h
        if logits_mode == "none" and not return_hidden:
            return None
        h_final = self.final_mixer(h, h_norm=h_norm_carry)
        logits = None if logits_mode == "none" else self.lm_head(h_final[:, -1:] if logits_mode == "last" else h_final)
        return (logits, h_final) if return_hidden else logits

    def _can_pebble_split_prefill(
        self,
        ids: np.ndarray,
        step: int,
        *,
        inputs_embeds: mx.array | None,
        image_embeds: mx.array | None,
        position_ids_3d: np.ndarray | None,
    ) -> bool:
        return (
            self.is_split
            and ids.shape[0] == 1
            and ids.shape[1] >= max(2048, step * 2)
            and inputs_embeds is None
            and image_embeds is None
            and position_ids_3d is None
            and mx.default_device() == mx.gpu
            and os.environ.get("LAMQ_QWEN4_PEBBLE_PREFILL", "1") != "0"
            and all(getattr(lyr.mlp, "_split_experts", None) is not None for lyr in self.layers)
        )

    def _prefill_split_pebbled(
        self,
        ids: np.ndarray,
        ranges: list[tuple[int, int]],
        cache: Qwen4CacheMLX,
        *,
        block: int,
        drafter: Any,
        d_kv: Any,
        is_dflash2: bool,
        wide: bool,
        output_head: bool,
        rope_delta: int,
        dflash_window_start: int,
        active_cancel: Callable[[], bool] | None,
    ):
        """Multi-slab pebbled split prefill: amortise cold NVMe expert reads across up to 2048 tokens per window."""
        max_pebble_tokens = int(os.environ.get("LAMQ_QWEN4_PEBBLE_TOKENS", "2048"))
        delta = int(rope_delta) or cache.rope_delta
        custom_rope = delta != 0
        budget = self.config.indexer_budget
        n_layers = len(self.layers)
        total_len = ids.shape[1]
        logits = h_cur = None

        windows: list[list[tuple[int, int]]] = []
        cur_w: list[tuple[int, int]] = []
        cur_toks = 0
        for r0, r1 in ranges:
            rl = r1 - r0
            if cur_w and (cur_toks + rl > max_pebble_tokens):
                windows.append(cur_w)
                cur_w = []
                cur_toks = 0
            cur_w.append((r0, r1))
            cur_toks += rl
        if cur_w:
            windows.append(cur_w)

        ple_layers = [layer for layer in self.layers if layer.has_ple]
        last_ple_li = max((layer.layer_idx for layer in ple_layers), default=-1)
        ple_ctxs: dict[int, np.ndarray] = {}
        ctx_len = max(0, int(ple_layers[0].cfg.ngram_size) - 1) if ple_layers else 0
        eos_id = int(ple_layers[0].cfg.eos_token_id) if ple_layers else 0
        for layer in ple_layers:
            prev = cache.ple_ctx.get(layer.layer_idx)
            ple_ctxs[layer.layer_idx] = (
                np.asarray(prev, dtype=np.int64)
                if prev is not None
                else np.full((ids.shape[0], ctx_len), eos_id, dtype=np.int64)
            )

        with ExitStack() as ple_stack:
            ple_pool = (
                ple_stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-split"))
                if ple_layers
                else None
            )

            def _submit_win_ple(win_ranges: list[tuple[int, int]]) -> list[dict] | None:
                if ple_pool is None:
                    return None
                out_list: list[dict] = []
                for r0, r1 in win_ranges:
                    part = ids[:, r0:r1]
                    pend = {
                        layer.layer_idx: ple_pool.submit(layer.read_ple, part, ple_ctxs[layer.layer_idx].copy())
                        for layer in ple_layers
                    }
                    if ctx_len > 0:
                        for layer in ple_layers:
                            li_p = layer.layer_idx
                            hist = np.concatenate([ple_ctxs[li_p], part], axis=1)
                            ple_ctxs[li_p] = hist[:, -ctx_len:].copy()
                    out_list.append(pend)
                return out_list

            cur_win_ple = _submit_win_ple(windows[0]) if windows else None

            for wi, win in enumerate(windows):
                if active_cancel is not None and active_cancel():
                    raise InferenceCancelled()
                win_t0 = time.perf_counter()
                win_start_pos = cache.seen_tokens
                win_len = sum(r1 - r0 for r0, r1 in win)
                win_end_pos = win_start_pos + win_len
                is_last_win = win[-1][1] == total_len
                capture_dflash_win = is_dflash2 and (win_end_pos > dflash_window_start)
                aux_layer_ids = drafter.target_layer_ids if capture_dflash_win else None
                aux_capture_layers = frozenset(lid + 1 for lid in aux_layer_ids) if aux_layer_ids else frozenset()
                capture_final_aux = n_layers in aux_capture_layers
                need_hidden = (not is_dflash2 and drafter is not None) or (not is_dflash2 and is_last_win and output_head)
                need_final_norm = (is_last_win and output_head) or (need_hidden and not wide) or capture_final_aux

                slab_ids: list[np.ndarray] = []
                slab_embs: list[mx.array] = []
                slab_h: list[mx.array] = []
                slab_hn: list[mx.array | None] = []
                slab_starts: list[int] = []
                slab_cos: list[mx.array] = []
                slab_sin: list[mx.array] = []
                cur_pos = win_start_pos
                for r0, r1 in win:
                    part_np = ids[:, r0:r1]
                    t_s = part_np.shape[1]
                    cos_s, sin_s = self.angles(cur_pos, t_s, delta, None)
                    emb_s = self.embed.lookup_np(part_np)
                    h_s = mx.tile(emb_s, (1, 1, self.config.hc_count))
                    slab_ids.append(part_np)
                    if drafter is not None and not is_dflash2:
                        slab_embs.append(emb_s)
                    slab_h.append(h_s)
                    slab_hn.append(None)
                    slab_starts.append(cur_pos)
                    slab_cos.append(cos_s)
                    slab_sin.append(sin_s)
                    cur_pos += t_s

                aux_per_slab: list[list[mx.array]] = [[] for _ in win]
                n_slabs = len(win)
                next_win_ple: list[dict] | None = None

                for li, layer in enumerate(self.layers):
                    if active_cancel is not None and active_cancel():
                        raise InferenceCancelled()
                    if li + 1 < n_layers:
                        nxt = self.layers[li + 1]
                        nxt_w = nxt.attn_hc.hc_norm if not nxt.has_ple else None
                    else:
                        nxt_w = self.final_mixer.hc_norm if need_final_norm else None

                    xs: list[mx.array] = []
                    hypers: list[mx.array] = []
                    injs: list[mx.array] = []
                    parts: list[mx.array] = []
                    topws: list[mx.array] = []
                    shs: list[mx.array] = []
                    lens: list[int] = []

                    for sj in range(n_slabs):
                        cap = aux_per_slab[sj] if li in aux_capture_layers else None
                        x_j, hyp_j, inj_j, p_j, tw_j, sh_j = layer.forward_attn_and_route(
                            slab_h[sj],
                            slab_ids[sj],
                            slab_cos[sj],
                            slab_sin[sj],
                            self.cos_table,
                            self.sin_table,
                            cache,
                            start_pos=slab_starts[sj],
                            custom_rope=custom_rope,
                            h_norm_in=slab_hn[sj],
                            is_gpu=True,
                            pending_ple=(cur_win_ple[sj] if cur_win_ple is not None else None),
                            capture_aux=cap,
                        )
                        mx.async_eval(x_j, hyp_j, inj_j, p_j, tw_j, sh_j)
                        slab_h[sj] = None  # type: ignore[assignment]
                        slab_hn[sj] = None
                        xs.append(x_j)
                        hypers.append(hyp_j)
                        injs.append(inj_j)
                        parts.append(p_j)
                        topws.append(tw_j)
                        shs.append(sh_j)
                        lens.append(int(x_j.shape[0]))

                    if li == last_ple_li and wi + 1 < len(windows):
                        next_win_ple = _submit_win_ple(windows[wi + 1])

                    x_all = xs[0] if n_slabs == 1 else mx.concatenate(xs, axis=0)
                    part_all = parts[0] if n_slabs == 1 else mx.concatenate(parts, axis=0)
                    topw_all = topws[0] if n_slabs == 1 else mx.concatenate(topws, axis=0)
                    sh_all = shs[0] if n_slabs == 1 else mx.concatenate(shs, axis=0)
                    del xs, parts, topws, shs

                    need_partial_tail = (
                        li + 1 == n_layers
                        and is_last_win
                        and wide
                        and output_head
                        and nxt_w is not None
                        and 0 < block < lens[-1]
                    )
                    fused_res = None
                    if (
                        not need_partial_tail
                        and layer.cfg.hidden_size == 2048
                        and layer.cfg.hc_count == 4
                        and abs(layer.cfg.rms_norm_eps - 1e-6) < 1e-12
                    ):
                        hyp_all = hypers[0] if n_slabs == 1 else mx.concatenate(hypers, axis=1)
                        inj_all = injs[0] if n_slabs == 1 else mx.concatenate(injs, axis=1)
                        fused_res = layer.mlp._split_experts.forward_mpp_fused_hc(
                            x_all, part_all, topw_all, sh_all, hyp_all, inj_all, nxt_w,
                        )
                        del hyp_all, inj_all

                    if fused_res is not None:
                        del x_all, part_all, topw_all, sh_all, hypers, injs
                        h_all, hn_all = fused_res
                        if hn_all is not None:
                            mx.async_eval(h_all, hn_all)
                        else:
                            mx.async_eval(h_all)
                        off = 0
                        for sj in range(n_slabs):
                            lj = lens[sj]
                            slab_h[sj] = h_all if n_slabs == 1 else h_all[:, off : off + lj, :]
                            slab_hn[sj] = (
                                None
                                if hn_all is None
                                else (hn_all if n_slabs == 1 else hn_all[:, off : off + lj, :])
                            )
                            off += lj
                        del h_all, hn_all
                    else:
                        m_all = layer.mlp._split_experts(x_all, part_all, topw_all, sh_all)
                        del x_all, part_all, topw_all, sh_all
                        off = 0
                        fin_eval: list[mx.array] = []
                        for sj in range(n_slabs):
                            lj = lens[sj]
                            m_j = m_all[off : off + lj].reshape(1, lj, -1)
                            off += lj
                            is_last_slab = is_last_win and (sj == n_slabs - 1)
                            nt = block if (li + 1 == n_layers and wide and is_last_slab and output_head) else 0
                            h_next, hn_next = layer.finish_mlp_stage(
                                hypers[sj], m_j, injs[sj], next_norm_w=nxt_w, norm_tail=nt, is_gpu=True,
                            )
                            fin_eval.append(h_next)
                            if hn_next is not None:
                                fin_eval.append(hn_next)
                            slab_h[sj] = h_next
                            slab_hn[sj] = hn_next
                        if fin_eval:
                            mx.async_eval(*fin_eval)
                        del m_all, hypers, injs, fin_eval

                cur_win_ple = next_win_ple
                cache.seen_tokens = win_end_pos
                cache.rope_delta = delta

                for sj in range(n_slabs):
                    is_last_slab = is_last_win and (sj == n_slabs - 1)
                    h_j = slab_h[sj]
                    hn_j = slab_hn[sj]
                    s_start = slab_starts[sj]
                    s_end = s_start + slab_ids[sj].shape[1]
                    if is_dflash2:
                        assert d_kv is not None
                        d_kv.rope_delta = cache.rope_delta
                        if s_end > dflash_window_start:
                            if capture_final_aux:
                                h_fin = self.final_mixer(h_j, h_norm=hn_j)
                                aux_per_slab[sj].append(h_fin)
                                if is_last_slab and output_head:
                                    logits = self.lm_head(h_fin[:, -1:])
                            elif is_last_slab and output_head:
                                logits = self.lm_head(self.final_mixer(h_j[:, -1:], h_norm=hn_j[:, -1:] if hn_j is not None else None))
                            aux_h = mx.concatenate(aux_per_slab[sj], axis=-1)
                            if s_start < dflash_window_start:
                                drop = dflash_window_start - s_start
                                aux_h = aux_h[:, drop:, :]
                                d_kv.seen = dflash_window_start
                                drafter.append_target_hidden(aux_h, d_kv, start_pos=dflash_window_start)
                            else:
                                drafter.append_target_hidden(aux_h, d_kv, start_pos=s_start)
                        else:
                            if is_last_slab and output_head:
                                logits = self.lm_head(self.final_mixer(h_j[:, -1:], h_norm=hn_j[:, -1:] if hn_j is not None else None))
                            d_kv.seen = s_end
                    elif need_hidden:
                        if is_last_slab and output_head:
                            h_sel = h_j[:, -1:]
                            hn_sel = hn_j[:, -1:] if hn_j is not None else None
                            logits = self.lm_head(self.final_mixer(h_sel, h_norm=hn_sel))
                        if wide:
                            h_cur = mx.array(h_j[:, -1:])
                            if d_kv is not None:
                                d_kv.rope_delta = cache.rope_delta
                                _prefill_drafter(drafter, d_kv, slab_embs[sj], h_j, block, None)
                                d_kv.last_hidden = h_cur
                        else:
                            h_fin = self.final_mixer(h_j, h_norm=hn_j)
                            h_cur = mx.array(h_fin[:, -1:])
                            if is_last_slab and output_head:
                                logits = self.lm_head(h_cur)
                            if d_kv is not None:
                                _prefill_drafter(drafter, d_kv, slab_embs[sj], h_fin, block, None)
                                d_kv.last_hidden = h_cur
                    elif is_last_slab and output_head:
                        h_fin = self.final_mixer(h_j[:, -1:], h_norm=hn_j[:, -1:] if hn_j is not None else None)
                        logits = self.lm_head(h_fin)

                pending = d_kv.pending_arrays() if d_kv is not None else ()
                cache.materialize(logits, h_cur, *pending)
                cap_ctrl = current_capacity_controller()
                if cap_ctrl is not None:
                    cap_ctrl.pace(time.perf_counter() - win_t0, cancel_check=active_cancel)
        return logits, h_cur

    def prefill_chunk_size(
        self,
        cache: Qwen4CacheMLX,
        d_kv: Qwen4DrafterCacheMLX | Qwen4NativeMTPCacheMLX | None,
        length: int,
        batch_size: int = 1,
    ) -> int:
        end = cache.seen_tokens + length
        reserve = self._mapped_expert_bytes + cache.pending_kv_bytes(end, batch_size)
        if d_kv is not None:
            reserve += d_kv.pending_kv_bytes(end - 1, batch_size) + getattr(d_kv, "mapped_expert_bytes", 0)
        return default_qwen4_prefill_chunk(pending_bytes=reserve, split=self.is_split)

    def prefill(
        self,
        prompt_ids,
        cache: Qwen4CacheMLX,
        *,
        chunk: int | None = None,
        drafter: Qwen4DrafterMLX | Qwen4NativeMTPMLX | None = None,
        d_kv: Qwen4DrafterCacheMLX | Qwen4NativeMTPCacheMLX | None = None,
        output_head: bool = True,
        inputs_embeds: mx.array | None = None,
        image_embeds: mx.array | None = None,
        image_token_id: int = IMAGE_TOKEN_ID,
        position_ids_3d: np.ndarray | None = None,
        rope_delta: int = 0,
        cancel_check: Callable[[], bool] | None = None,
        _suffix_length: int = 0,
    ):
        """Append a prompt or suffix, returning its last-token logits and hidden state."""
        ids = np.asarray(prompt_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Qwen4 prefill requires a nonempty prompt")
        if (drafter is None) != (d_kv is None):
            raise ValueError("Pass both drafter and d_kv for incremental drafter prefill")
        is_dflash2 = bool(getattr(drafter, "is_dflash2", False))
        if d_kv is not None:
            if is_dflash2:
                if d_kv.seen != cache.seen_tokens:
                    raise ValueError("Target and DFlash2 prefill must resume at the same prefix")
            elif (
                d_kv.seen != max(0, cache.seen_tokens - 1)
                or (cache.seen_tokens and d_kv.last_hidden is None)
            ):
                raise ValueError("Target and drafter prefill must resume at the same prefix")
        if inputs_embeds is not None:
            inputs_embeds = self._checked_inputs_embeds(ids, inputs_embeds, image_embeds)
        if image_embeds is not None:
            images, rows = self._image_rows(ids, image_embeds, image_token_id)
        if position_ids_3d is not None:
            position_ids_3d = self._positions_3d(position_ids_3d, ids.shape[1])
        end = cache.seen_tokens + ids.shape[1]
        mapped_bytes = self._mapped_expert_bytes + getattr(d_kv, "mapped_expert_bytes", 0)
        if ids.shape[0] == 1 and cache.live_kv_mode != "e8":
            is_native_mtp = d_kv is not None and not is_dflash2 and hasattr(d_kv, "enable_live_kv")
            n_qsa = self.config.layer_types.count("full_attention") + (1 if is_native_mtp else 0)
            pending_kv = cache.pending_kv_bytes(end, ids.shape[0])
            # Clean expert pages still compete with KV for Metal working-set capacity.
            if is_native_mtp:
                pending_kv += d_kv.pending_kv_bytes(end - 1, ids.shape[0])
            lmode = resolve_qwen4_live_kv_mode(
                cache.kv_mode,
                end,
                n_qsa_layers=n_qsa,
                head_dim=self.config.head_dim,
                n_kv_heads=self.config.num_key_value_heads,
                active_bytes=mx.get_active_memory() + mapped_bytes,
                pending_kv_bytes=pending_kv,
            )
            if lmode == "e8":
                cache.enable_live_kv("e8")
                if is_native_mtp:
                    d_kv.enable_live_kv("e8")
        if chunk and chunk > 0:
            step = block = chunk
        else:
            step = self.prefill_chunk_size(cache, d_kv, ids.shape[1], ids.shape[0])
            block = min(step, _projection_rows(apple_silicon_memory_bytes()))
        cache.prefill_chunk = step
        eng = getattr(self, "_native_engine", None)
        mapped_prefill = (
            self._mapped_expert_bytes > 0 and ids.shape[1] >= 256 and end >= 49152
            and mx.default_device() == mx.gpu
        )
        if mapped_prefill and eng is None:
            eng = self._get_native_engine()
        d_need = (end if is_dflash2 else end - 1) if d_kv is not None else 0
        growing_kv = end > cache.cap or (d_kv is not None and d_need > d_kv.cap)
        if eng is not None and growing_kv and hasattr(eng, "clear_dynamic_maps"):
            eng.clear_dynamic_maps()
        with (
            _prefill_buffers(ids.shape[1], total_seq=end, native_engines=(eng,), mapped_bytes=mapped_bytes),
            self._gpu_cache_prefill_scope(prefill_tokens=int(ids.shape[1])),
            ExitStack() as stack,
        ):
            if self.cold_store is not None and ids.shape[1] >= 128:
                stack.enter_context(self.cold_store.prefill_staging(max_bytes=160 << 20, wait_fn=mx.eval))
            # Grow a resumed cache before pinning clean-mmap experts onto MLX's prefill queue.
            cache.ensure_capacity(end, batch_size=ids.shape[0])
            if d_kv is not None:
                d_kv.ensure_capacity(d_need, batch_size=ids.shape[0])
            if mapped_prefill and eng is not None and eng.set_prefill_queue(True):
                stack.callback(eng.set_prefill_queue, False)
            wide = drafter is not None and drafter.needs_wide_hidden
            dflash_window_start = max(0, end - d_kv.ring_cap) if (is_dflash2 and d_kv is not None) else 0
            logits = h_cur = None
            # Below the 64-row GDN prefill threshold, a cached MTP request can
            # reuse the active decode queue. Keep the prefix chunk size for later turns.
            native_mtp = (
                eng is not None and wide and not is_dflash2 and ids.shape[0] == 1
                and position_ids_3d is None and getattr(d_kv, "_streaming", False)
                and getattr(d_kv, "live_kv_mode", "off") == "off"
            )
            native_suffix = (
                native_mtp and not self.is_split and cache.live_kv_mode == "off"
                and cache.seen_tokens > 0 and ids.shape[1] <= _suffix_length < 64
                and image_embeds is None and inputs_embeds is None and not rope_delta and not cache.rope_delta
            )
            if native_suffix:
                step = block = min(16, step)
            dense_left = self.config.indexer_budget - cache.seen_tokens
            pair_sparse = (
                self._mapped_expert_bytes > 0 and step == 1024 and not chunk and ids.shape[0] == 1
                and cache.live_kv_mode == "off" and mx.default_device() == mx.gpu
            )
            ranges_list = list(_prefill_ranges(ids.shape[1], step, block, dense_left, pair_sparse=pair_sparse))
            active_cancel = cancel_check if cancel_check is not None else current_cancel_check()
            if active_cancel is not None and active_cancel():
                raise InferenceCancelled()
            # Allocating all 3.2 GB of target KV on the first chunk can trigger
            # swap while macOS reclaims clean pages. Never shrink a populated cache.
            stage_kv = (
                mapped_prefill and end >= 131072 and ids.shape[0] == 1 and cache.bits == 8
                and cache.live_kv_mode == "off" and not cache.seen_tokens
                and not cache.k_cache and not cache.qsa_k_cmp
                and 0 < apple_silicon_memory_bytes() < HIGH_RAM_BYTES
            )
            reserved_cap = cache.cap
            if self._can_pebble_split_prefill(
                ids,
                step,
                inputs_embeds=inputs_embeds,
                image_embeds=image_embeds,
                position_ids_3d=position_ids_3d,
            ):
                return self._prefill_split_pebbled(
                    ids,
                    ranges_list,
                    cache,
                    block=block,
                    drafter=drafter,
                    d_kv=d_kv,
                    is_dflash2=is_dflash2,
                    wide=wide,
                    output_head=output_head,
                    rope_delta=rope_delta,
                    dflash_window_start=dflash_window_start,
                    active_cancel=active_cancel,
                )
            ple_layers = [layer for layer in self.layers if layer.has_ple] if min(step, ids.shape[1]) >= 128 else []
            pool = None
            if ple_layers:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-prefill"))
            batches = _prefill_batches(ids, ranges_list, ple_layers, cache, pool)
            batch = next(batches)
            while batch is not None:
                if active_cancel is not None and active_cancel():
                    raise InferenceCancelled()
                chunk_t0 = time.perf_counter()
                i, stop, pending_ple = batch
                part = ids[:, i:stop]
                chunk_start_pos = cache.seen_tokens
                chunk_end_pos = chunk_start_pos + part.shape[1]
                if stage_kv:
                    _stage_prefill_kv(cache, chunk_end_pos, end, reserved_cap)
                embeddings = None
                if image_embeds is not None:
                    embeddings = self._embed_image_rows(part, images, rows[:, i:stop])
                elif inputs_embeds is not None:
                    embeddings = inputs_embeds[:, i:stop]
                elif drafter is not None and not is_dflash2:
                    embeddings = self.embed.lookup_np(part)
                positions = None if position_ids_3d is None else position_ids_3d[:, i:stop]
                last = stop == ids.shape[1]
                capture_dflash_chunk = is_dflash2 and (chunk_end_pos > dflash_window_start)
                need_hidden = (not is_dflash2 and drafter is not None) or (not is_dflash2 and last and output_head)
                result = self(
                    mx.array(part, dtype=mx.int32),
                    cache,
                    return_hidden=need_hidden,
                    ids_np=part,
                    logits_mode="last" if last and output_head else "none",
                    final_norm_rows=0 if native_suffix else block,
                    pending_ple=pending_ple,
                    inputs_embeds=embeddings,
                    position_ids_3d=positions,
                    rope_delta=rope_delta,
                    return_wide_hidden=wide,
                    aux_layer_ids=drafter.target_layer_ids if capture_dflash_chunk else None,
                )
                if active_cancel is not None and active_cancel():
                    raise InferenceCancelled()
                # The CPU context is ready. Read ahead while Metal finishes this chunk.
                batch = next(batches, None)
                if is_dflash2:
                    assert d_kv is not None
                    d_kv.rope_delta = cache.rope_delta
                    if capture_dflash_chunk:
                        logits, aux_h = result
                        # Trim tokens before the sliding window so we only project retained context.
                        if chunk_start_pos < dflash_window_start:
                            drop = dflash_window_start - chunk_start_pos
                            aux_h = aux_h[:, drop:, :]
                            d_kv.seen = dflash_window_start
                            drafter.append_target_hidden(aux_h, d_kv, start_pos=dflash_window_start)
                        else:
                            drafter.append_target_hidden(aux_h, d_kv, start_pos=chunk_start_pos)
                    else:
                        logits = result
                        d_kv.seen = chunk_end_pos
                elif need_hidden:
                    logits, h = result
                    h_cur = mx.array(h[:, -1:])
                    if d_kv is not None:
                        if wide:
                            d_kv.rope_delta = cache.rope_delta
                            # Finish the MLX head and KV writes before the single-row
                            # MTP update switches to the native command queue.
                            if native_mtp and not native_suffix and last and output_head and part.shape[1] == 1:
                                cache.materialize(logits, h)
                        _prefill_drafter(drafter, d_kv, embeddings, h, block, positions)
                        d_kv.last_hidden = h_cur
                    # Only the last row survives into the next chunk. Release the
                    # full wide state before the next 2048-token forward starts.
                    del result, h
                pending = d_kv.pending_arrays() if d_kv is not None else ()
                cache.materialize(logits, h_cur, *pending)
                if active_cancel is not None and active_cancel():
                    raise InferenceCancelled()
                cap_ctrl = current_capacity_controller()
                if cap_ctrl is not None:
                    cap_ctrl.pace(time.perf_counter() - chunk_t0, cancel_check=active_cancel)
        return logits, h_cur


Qwen4PackedModelMLX = Qwen4MLXModel


def load_qwen4(
    path_or_dir: str | Path,
    router_mode: str | None = None,
    ple_ram_mb: float = 0.0,
    kv_mode: str | None = None,
    ple_table: str | Path | None = None,
    gpu_expert_cache_mb: int | None = None,
):
    from transformers import AutoTokenizer

    p = Path(path_or_dir)
    model = Qwen4MLXModel(
        p,
        router_mode=router_mode,
        ple_ram_mb=ple_ram_mb,
        kv_mode=kv_mode,
        ple_table=ple_table,
        gpu_expert_cache_mb=gpu_expert_cache_mb,
    )
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    return model, tok


__all__ = [
    "FusedDenseStageMLX",
    "PackedQwen4EmbedMLX",
    "PackedQwen4LMHeadMLX",
    "PackedQwen4LinearMLX",
    "PackedQwen4MoEMLX",
    "Qwen4CacheMLX",
    "Qwen4DecoderLayerMLX",
    "Qwen4DrafterCacheMLX",
    "Qwen4DrafterMLX",
    "Qwen4GatedResidualMLX",
    "Qwen4MLXModel",
    "Qwen4PackedModelMLX",
    "Qwen4PromptCache",
    "_Qwen4RotaryMLX",
    "_apply_partial_rope_mx",
    "_default_qwen4_gpu_embed",
    "_drafter_attention",
    "_grown_capacity",
    "_pad_capacity",
    "_qsa_attention",
    "_rot_apply_vec",
    "_sampling_probs",
    "_steering_linear",
    "_verify_sampled",
    "_write_ring",
    "default_qwen4_prefill_chunk",
    "load_qwen4",
    "qwen4_rms_norm_gated_mx",
    "qwen4_rms_norm_mx",
    "stream_qwen4",
]
