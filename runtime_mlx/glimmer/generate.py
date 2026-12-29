"""Streaming generation, chunked prefill, native Metal 4 dispatch, and DFlash-2/PromptLookup speculative decode."""
from __future__ import annotations

import ctypes as ct
import hashlib
import inspect
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import mlx.core as mx
import numpy as np

from ..common.capacity import (
    InferenceCancelled,
    current_cancel_check,
    current_capacity_controller,
)
from ..common.dflash2 import (
    DFlash2Cache,
    DFlash2Runner,
    GlimmerDFlash2NativeBridge,
    GlimmerDFlash2Policy,
    OnlineTreeCalibrator,
    TieredVocabTracker,
)
from ..common.native_metal import LamqSampleCfg, mlx_prefill_wired_scope
from ..common.prompt_lookup import PromptLookup
from ..common.safetensors_stream import atomic_save_mlx_streaming
from ..common.speculative import (
    SpecTree,
    build_dfs_tree,
    draw_token,
    sampling_probs,
    sparse_topk_probs,
    verify_tree_greedy,
    verify_tree_sampled_sparse,
)
from .cache import GlimmerKVCache
from .model import GlimmerModel
from .native.native_prefill import get_glimmer_int8_prefill_engine
from .prompt_cache import GlimmerPromptCache, glimmer_disk_fingerprint

_LONG_PREFILL = 65536
_PREFILL_CACHE_LIMIT = 128 << 20
_CACHE_FLUSH_TOKENS = 8192


def default_glimmer_prefill_chunk(prompt_len: int) -> int:
    """Pick hardware-aware prefill chunk size (2048 aligns with peak Metal 4 + ANE TOPS)."""
    if prompt_len >= 2048:
        return 2048
    if prompt_len >= 1024:
        return 1024
    return 512


@contextmanager
def _prefill_scope(model: GlimmerModel, remaining: int, total: int, chunk_size: int) -> Iterator[None]:
    """Keep native weights resident across chunks and bound the free MLX buffer pool."""
    engine = get_glimmer_int8_prefill_engine() if min(remaining, chunk_size) >= 64 else None
    with engine.session() if engine is not None else nullcontext():
        previous = None
        try:
            headroom = 0
            if total >= 4096:
                previous = mx.set_cache_limit(_PREFILL_CACHE_LIMIT)
                if previous < _PREFILL_CACHE_LIMIT:
                    mx.set_cache_limit(previous)
                if total >= _LONG_PREFILL and engine is not None:
                    # The native queue holds these pages for the full session.
                    headroom = sum(f.data.nbytes for f in model._mapped_files if f.data is not None)
            with mlx_prefill_wired_scope(
                remaining, total_seq=total, native_engines=(model.native_engine,), wired_headroom_bytes=headroom,
            ):
                yield
        finally:
            if previous is not None:
                mx.set_cache_limit(previous)
                mx.clear_cache()


def _release_long_cache(cache: GlimmerKVCache) -> None:
    """Drop native views and KV owners before emptying the restored allocator pool."""
    if cache.global_cap >= _LONG_PREFILL:
        cache.reset()
        mx.clear_cache()


@dataclass
class GlimmerGenerationStats:
    """Timing and speculative decoding telemetry for one Muse Glimmer generation call."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    generation_tokens: int = 0
    prompt_s: float = 0.0
    decode_s: float = 0.0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    accepted: int = 0
    proposed: int = 0
    verify_rounds: int = 0
    lookup_hits: int = 0
    tokens_per_check: float | None = None
    used_native_metal: bool = False
    used_dflash2: bool = False
    verify_t_histogram: dict[int, int] = field(default_factory=dict)
    mean_verify_t: float = 0.0
    tree_checks: int = 0
    tree_accepted: int = 0
    tree_alt_wins: int = 0
    graft_checks: int = 0
    graft_matches: int = 0
    copy_streak_hits: int = 0
    short_lookup_checks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "prompt_cached_tokens": self.cached_tokens,
            "generation_tokens": self.generation_tokens,
            "decode_tokens": max(0, self.generation_tokens - 1),
            "prompt_s": self.prompt_s,
            "rounds_s": self.decode_s,
            "decode_s": self.decode_s,
            "prompt_tps": self.prompt_tps,
            "generation_tps": self.generation_tps,
            "accepted": self.accepted,
            "proposed": self.proposed,
            "verify_rounds": self.verify_rounds,
            "lookup_hits": self.lookup_hits,
            "tokens_per_check": self.tokens_per_check,
            "used_native_metal": self.used_native_metal,
            "used_dflash2": self.used_dflash2,
            "verify_t_histogram": dict(self.verify_t_histogram),
            "mean_verify_t": self.mean_verify_t,
            "tree_checks": self.tree_checks,
            "tree_accepted": self.tree_accepted,
            "tree_alt_wins": self.tree_alt_wins,
            "graft_checks": self.graft_checks,
            "graft_matches": self.graft_matches,
            "copy_streak_hits": self.copy_streak_hits,
            "short_lookup_checks": self.short_lookup_checks,
        }


@dataclass
class GlimmerGenerationChunk:
    """One incremental chunk emitted by `GlimmerGenerator.stream` / `generate_glimmer`."""

    text: str
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    tokens_per_check: float | None = None
    stats: dict[str, Any] | None = None


def _apply_min_p_logits(logits: mx.array, temp: float, min_p: float) -> mx.array:
    """Mask tokens with probability `< min_p * max_prob` before temperature sampling."""
    if temp <= 0.0 or min_p <= 0.0:
        return logits
    lg = logits.astype(mx.float32)
    max_lg = mx.max(lg, axis=-1, keepdims=True)
    # p(x) >= min_p * p_max  <=>  (lg - max_lg)/temp >= log(min_p)
    cutoff = max_lg + float(math.log(max(min_p, 1e-12))) * float(temp)
    return mx.where(lg >= cutoff, lg, -math.inf)


def _sample_from_logits(
    logits_1d: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    key: mx.array | None = None,
) -> int:
    """Sample or greedily pick one token ID from a 1D `[V]` logit vector."""
    if temp <= 0.0:
        tok = mx.argmax(logits_1d.astype(mx.float32), axis=-1)
        mx.eval(tok)
        return int(tok.item())
    filtered = _apply_min_p_logits(logits_1d, temp, min_p)
    probs = sampling_probs(filtered, temp=temp, top_p=top_p, top_k=top_k)
    tok = draw_token(probs, key)
    mx.eval(tok)
    return int(tok.item())


# Keep draft snapshots independent of target KV storage and its lifetime.
_DRAFT_SNAPSHOTS: WeakKeyDictionary[GlimmerPromptCache, OrderedDict[str, mx.array]] = WeakKeyDictionary()
_SNAPSHOT_LOCK = threading.Lock()


def _snapshot_key(disk_key: str, ids: Sequence[int], drafter: Any, draft: DFlash2Cache) -> str:
    identity = getattr(drafter, "_prefix_identity", id(drafter))
    dims = draft.n_layers, draft.n_kv_heads, draft.window, draft.head_dim
    h = hashlib.sha256(f"df2-v1:{disk_key}:{identity}:{dims}".encode())
    h.update(np.asarray(ids, dtype="<i8"))
    return h.hexdigest()


def _store_draft(pc: GlimmerPromptCache, key: str, draft: DFlash2Cache) -> None:
    # Stack into independent storage. Native decode can mutate the original rings in place.
    snap = draft.snapshot_cpu()
    data = mx.stack([*snap["k"], *snap["v"]])
    mx.eval(data)
    with _SNAPSHOT_LOCK:
        if pc.max_entries:
            entries = _DRAFT_SNAPSHOTS.setdefault(pc, OrderedDict())
            entries[key] = data
            entries.move_to_end(key)
            while len(entries) > min(4, pc.max_entries):
                entries.popitem(last=False)
        if not pc.disk_enabled or pc.cache_dir is None:
            return
        path = pc.cache_dir / f"df2_{key}.safetensors"
        try:
            # Charge sidecars against the same explicit disk budget as the target.
            with pc._lock:
                free = pc.max_disk_bytes - sum(e["bytes"] for e in pc._disk_index.values())
            sidecars = (p for p in pc.cache_dir.glob("df2_*.safetensors")
                        if re.fullmatch(r"df2_[0-9a-f]{64}", p.stem) and not p.is_symlink())
            files = sorted(sidecars, key=lambda p: p.stat().st_mtime_ns)
            free -= sum(p.stat().st_size for p in files if p != path)
            for p in files:
                if free >= data.nbytes + 4096:
                    break
                if p != path:
                    free += p.stat().st_size
                    p.unlink()
            if free >= data.nbytes + 4096:
                atomic_save_mlx_streaming(path, [("kv", data.shape, data.dtype, lambda: data)])
            else:
                path.unlink(missing_ok=True)
        except OSError:
            # Sidecars are optional. The target entry can still hydrate the suffix.
            return


def _restore_draft(pc: GlimmerPromptCache, key: str, draft: DFlash2Cache, matched: int) -> bool:
    with _SNAPSHOT_LOCK:
        entries = _DRAFT_SNAPSHOTS.get(pc)
        data = entries.get(key) if entries else None
        if data is not None:
            entries.move_to_end(key)
    if data is None and pc.disk_enabled and pc.cache_dir is not None:
        path = pc.cache_dir / f"df2_{key}.safetensors"
        if path.is_file():
            try:
                data = mx.load(str(path))["kv"]
                mx.eval(data)
            except (KeyError, OSError, RuntimeError, ValueError):
                return False
    layers = draft.n_layers
    shape = (2 * layers, 1, draft.n_kv_heads, min(matched, draft.window), draft.head_dim)
    if data is None or data.shape != shape or data.dtype != mx.bfloat16:
        return False
    draft.restore_from_snapshot({"seen": matched, "k": list(data[:layers]), "v": list(data[layers:])})
    return True


class _SuffixCache(GlimmerKVCache):
    """Read target KV at each suffix position without advancing or editing the target."""

    def __init__(self, source: GlimmerKVCache, start: int):
        super().__init__(source.cfg, kv_mode="bf16" if source.kv_mode == "sympq_e8" else source.kv_mode)
        self.source = source
        self.offset = self.start = start

    def update_and_fetch(self, layer_idx, k, v, *, start_pos=None):
        src = self.source
        end = self.offset + k.shape[2]
        if src.cfg.is_sliding_layer(layer_idx):
            oldest = src.offset - src.swa_window
            if self.start < oldest:
                # A draft window can exceed the target window. Use a private ring then.
                return super().update_and_fetch(layer_idx, k, v, start_pos=self.offset - self.start)
            count = end - oldest
            slot = oldest % src.swa_window
            return (src._read_ring_slice(src.swa_k[layer_idx], slot, count),
                    src._read_ring_slice(src.swa_v[layer_idx], slot, count), "causal")

        sympq = getattr(src, "sympq_layers", None)
        if src.kv_mode == "sympq_e8" and sympq and layer_idx in sympq:
            ks, vs = [], []
            for kt, vt, t0, t1 in sympq[layer_idx].iter_kv_tiles():
                if t0 >= end:
                    break
                take = min(t1, end) - t0
                ks.append(kt[:, :, :take, :])
                vs.append(vt[:, :, :take, :])
            return mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2), "causal"

        def rows(name):
            return getattr(src, name)[layer_idx][:, :, :end, :]

        def global_rows(name):
            if not src.global_bits:
                return rows(name)
            return rows(name), rows(name + "_scale"), rows(name + "_bias")

        return global_rows("global_k"), global_rows("global_v"), "causal"


class _TreeCache:
    """Override causal visibility only. The real cache retains normal SWA backups."""

    def __init__(self, cache: GlimmerKVCache, tree: SpecTree):
        self.cache = cache
        self.offset = cache.offset
        self.kv_mode = cache.kv_mode
        self.global_bits = cache.global_bits
        self.global_group_size = cache.global_group_size
        self.sympq_kv: dict[int, tuple[mx.array, mx.array]] = {}
        depth = mx.array([m.bit_count() - 1 for m in tree.tree_mask])
        self.positions = depth + cache.offset
        visible = mx.array([[(mask >> i) & 1 for i in range(tree.size)]
                            for mask in tree.tree_mask], dtype=mx.bool_)
        prefix = mx.ones((tree.size, cache.offset), dtype=mx.bool_)
        self.global_mask = mx.concatenate([prefix, visible], axis=-1)
        w = cache.swa_window
        before = mx.arange(-min(cache.offset, w - 1), 0)
        self.local_mask = mx.concatenate([
            before[None, :] > depth[:, None] - w,
            visible & (depth[None, :] > depth[:, None] - w),
        ], axis=-1)

    @property
    def global_cap(self):
        return self.cache.global_cap

    def ensure_global_capacity(self, needed, *, batch_size=1):
        return self.cache.ensure_global_capacity(needed, batch_size=batch_size)

    def begin_step(self, n):
        self.cache.begin_step(n)

    def finish_step(self, n):
        self.cache.finish_step(n)

    def update_and_fetch(self, layer_idx, k, v, *, start_pos=None):
        if self.kv_mode == "sympq_e8" and not self.cache.cfg.is_sliding_layer(layer_idx):
            self.sympq_kv[layer_idx] = (k, v)
        keys, values, _ = self.cache.update_and_fetch(layer_idx, k, v, start_pos=start_pos)
        mask = self.local_mask if self.cache.cfg.is_sliding_layer(layer_idx) else self.global_mask
        return keys, values, mask


def _forward_verify_tree_mlx(
    model: GlimmerModel, tree: SpecTree, cache: GlimmerKVCache, *, capture_layers=None,
) -> tuple[mx.array, dict[int, mx.array] | None]:
    """Batch independent RoPE offsets and use ancestor masks on both attention types."""
    if not 1 < tree.size <= min(16, cache.swa_window):
        raise ValueError("Tree size exceeds the rollback window")
    view = _TreeCache(cache, tree)
    # Shallow copies keep the projections shared and do not patch a live model.
    target = copy(model)
    target.layers = [copy(layer) for layer in model.layers]
    for layer in target.layers:
        if layer.self_attn.use_rope:
            attn = copy(layer.self_attn)
            def tree_rope(x, *, offset, rope=attn.rope):
                rows = x.transpose(2, 1, 0, 3)
                return rope(rows, offset=view.positions).transpose(2, 1, 0, 3)
            attn.rope = tree_rope
            layer.self_attn = attn
    inp = mx.array([tree.tokens], dtype=mx.int32)
    logits, tapped, _ = target.forward_with_taps(inp, cache=view, capture_layers=capture_layers)
    if view.sympq_kv:
        cache._tree_sympq_kv = (view.offset, view.sympq_kv)
    # MLX writes may replace storage previously bound to the native engine.
    cache.alloc_gen += 1
    return logits, tapped or None


def _commit_tree_cache(
    model: GlimmerModel, cache: GlimmerKVCache, start_pos: int, path_nodes: Sequence[int],
    *, used_native: bool = False,
) -> None:
    """Gather winning slots before rollback restores overwritten SWA history."""
    n = len(path_nodes)
    if not n or path_nodes[0] != 0 or not start_pos + path_nodes[-1] < cache.offset:
        raise ValueError("Invalid speculative path")
    sympq_rec = getattr(cache, "_tree_sympq_kv", None)
    if sympq_rec is not None:
        cache._tree_sympq_kv = None
    compact = path_nodes[-1] != n - 1
    if compact:
        src = mx.array(path_nodes, dtype=mx.int32) + start_pos
        swa = [(ring, mx.take(ring, src % cache.swa_window, axis=2))
               for table in (cache.swa_k, cache.swa_v) for ring in table.values()]
        mx.eval(*[saved for _, saved in swa])
    excess = cache.offset - start_pos - n
    if excess > 0:
        if used_native:
            _rollback_cache(model, cache, n, start_pos)
        else:
            cache.trim(excess)
    if not compact:
        return
    for ring, saved in swa:
        cache._write_ring_slice(ring, start_pos % cache.swa_window, saved)
    for table in (cache.global_k, cache.global_v, cache.global_k_scale, cache.global_v_scale,
                  cache.global_k_bias, cache.global_v_bias):
        for buf in table.values():
            buf[:, :, start_pos:start_pos+n, :] = mx.take(buf, src, axis=2)
    sympq_layers = getattr(cache, "sympq_layers", None)
    if sympq_layers and sympq_rec is not None and sympq_rec[0] == start_pos:
        rel_idx = mx.array(path_nodes, dtype=mx.int32)
        for li, layer in sympq_layers.items():
            if li in sympq_rec[1]:
                k_tree, v_tree = sympq_rec[1][li]
                layer.truncate(start_pos)
                layer.append(mx.take(k_tree, rel_idx, axis=2), mx.take(v_tree, rel_idx, axis=2))
    cache.alloc_gen += 1
    cache.materialize()


def _rollback_cache(model: GlimmerModel, cache: GlimmerKVCache, n_keep: int, start_pos: int) -> None:
    """Roll back KV cache to `start_pos + n_keep` via native engine or MLX cache trim."""
    target_pos = int(start_pos) + int(n_keep)
    eng = model.native_engine
    if eng is not None and hasattr(eng, "rollback"):
        eng.rollback(cache, int(n_keep), int(start_pos))
        cache.offset = target_pos
        return
    excess = cache.offset - target_pos
    if excess > 0:
        cache.trim(excess)


def _drafter_tap_layers(model: GlimmerModel, drafter: Any | None) -> tuple[int, ...] | None:
    if drafter is None:
        return None
    raw = getattr(drafter, "target_layer_ids", None)
    if raw is None and hasattr(drafter, "config"):
        raw = getattr(drafter.config, "target_layer_ids", None)
    if raw is not None:
        return tuple(int(i) for i in raw if 0 <= int(i) < model.config.num_hidden_layers)
    return model.config.effective_target_layer_ids


def _concat_tapped_hidden(
    tapped: dict[int, mx.array] | None,
    tap_layers: Sequence[int] | None,
) -> mx.array | None:
    """Concatenate ordered `LayerOutputs` `[B, L, H]` along the last axis into `[B, L, num_taps * H]`."""
    if not tapped:
        return None
    order = tuple(tap_layers) if tap_layers else tuple(sorted(tapped.keys()))
    parts = [tapped[li] for li in order if li in tapped]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)


def _drafter_feed_context(
    drafter: Any | None,
    tapped: dict[int, mx.array] | None,
    token_ids: Sequence[int],
    *,
    is_prefill: bool = False,
    draft_cache: Any | None = None,
    tap_layers: Sequence[int] | None = None,
    start_pos: int = 0,
) -> None:
    """Push newly committed target `LayerInputs` into a `DFlash2Runner` or duck-typed drafter."""
    if drafter is None or not tapped:
        return
    if hasattr(drafter, "append_target_hidden") and draft_cache is not None:
        cat_h = _concat_tapped_hidden(tapped, tap_layers)
        if cat_h is not None:
            if _supports(drafter.append_target_hidden, "start_pos"):
                drafter.append_target_hidden(cat_h, draft_cache, start_pos=start_pos)
            else:
                drafter.append_target_hidden(draft_cache, cat_h)
            return
    for method_name in ("observe_target", "update_context", "ingest_hidden"):
        fn = getattr(drafter, method_name, None)
        if callable(fn):
            try:
                fn(tapped, list(token_ids), is_prefill=is_prefill)
            except TypeError:
                fn(tapped, list(token_ids))
            return


def _supports(fn: Any, *names: str) -> bool:
    if not callable(fn):
        return False
    params = inspect.signature(fn).parameters
    return all(name in params for name in names) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _kwargs(fn: Any, **kwargs: Any) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {name: value for name, value in kwargs.items() if name in params}


@dataclass
class _Proposal:
    tree: SpecTree
    q: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    order: dict[int, list[int]] = field(default_factory=dict)
    det: set[int] = field(default_factory=set)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def branched(self) -> bool:
        return max(self.tree.child_counts) > 1

    @classmethod
    def chain(cls, root, tokens, ids=None, probs=None):
        proposal = cls(build_dfs_tree(root, [tokens]))
        if probs is not None:
            probs = np.asarray(probs, dtype=np.float32)
            ids = np.asarray(ids) if ids is not None else np.broadcast_to(np.arange(probs.shape[1]), probs.shape)
            proposal.q = {j: (ids[j], probs[j]) for j in range(len(tokens))}
        return proposal

    def native_q(self) -> dict[str, Any]:
        """Pack singleton and stochastic rows for the native linear verifier."""
        if not self.q:
            return {}
        props = self.tree.tokens[1:]
        width = max(len(ids) for ids, _ in self.q.values())
        ids = np.zeros((len(props), width), np.uint32)
        probs = np.zeros_like(ids, np.float32)
        selected, counts = [], []
        for j, token in enumerate(props):
            if j in self.q and j + 1 not in self.det:
                indices, mass = self.q[j]
                count = len(indices)
                ids[j, :count], probs[j, :count] = indices, mass
            else:
                count = 1
                ids[j, 0], probs[j, 0] = token, 1.0
            counts.append(count)
            selected.append(float(probs[j, ids[j] == token].sum()))
        return dict(draft_mode=1, draft_q_sel=selected, draft_q_cnt=counts,
                    draft_q_stride=width, draft_q_ids=ids, draft_q_probs=probs)

    def sample(self, ids, probs, counts, samples, rng):
        order = self.order or {i: list(cs) for i, cs in enumerate(self.tree.children) if cs}
        return verify_tree_sampled_sparse(
            self.tree, ids, probs, counts, self.q, order, samples, rng.random, self.det,
        )

    def tested_steps(self, path: list[int]) -> int:
        """Count the rejected siblings before each match and at the final node."""
        trials = self.tree.child_counts[path[-1]]
        for parent, node in zip(path, path[1:]):
            children = self.order.get(parent, self.tree.children[parent])
            trials += children.index(node) + 1
        return trials


def _native_tree_sample(eng, proposal, cache, params, opts, rng):
    """The linear sampler cannot follow siblings. Export only kept target probabilities."""
    tree = proposal.tree
    n = tree.size
    if hasattr(eng, "_sample_cfg"):
        cfg, margin = eng._sample_cfg(n, params["temp"], params["top_p"], params["top_k"], params["min_p"])
        cfg.flags |= 4
    else:
        cfg = LamqSampleCfg(n, eng.vocab_size, params["temp"], params["min_p"],
                            params["top_p"], params["top_k"], 1 | 4, 64)
        margin = 0.0
    run_opts = dict(opts)
    if _supports(eng._run_chunk, "cert_log_margin"):
        run_opts["cert_log_margin"] = margin
    _, taps, _ = eng._run_chunk(tree.tokens, cache, logits_mode=2, keep_logits_on_gpu=True,
                                save_rollback=True, **run_opts)
    ids = np.empty((n, 1024), dtype=np.uint32)
    probs = np.empty_like(ids, dtype=np.float32)
    counts = np.empty(n, dtype=np.uint32)
    samples = np.empty(n, dtype=np.uint32)
    u32, f32 = ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_float)
    rc = eng._lib.glimmer_engine_sample_io_logits(
        eng.handle, ct.byref(cfg), (ct.c_float * n)(*rng.random(n)),
        samples.ctypes.data_as(u32), (ct.c_float * n)(), None, None,
        counts.ctypes.data_as(u32), ids.ctypes.data_as(u32), probs.ctypes.data_as(f32),
    )
    if rc:
        raise RuntimeError(f"Native tree sampling failed (rc={rc})")
    # Overflow means the exact support did not fit. Follow the independent target
    # sample for that row instead of truncating or renormalising its distribution.
    for i in np.flatnonzero((counts > 1024) | (counts == 0)):
        ids[i, 0], probs[i, 0], counts[i] = samples[i], 1.0, 1
        proposal.q.pop(int(i), None)
    return (*proposal.sample(ids, probs, counts, samples, rng), taps)


def _verify(
    model, cache, proposal: _Proposal, tap_layers, gpu_taps, params, rng, key,
) -> tuple[list[int], list[int], dict[int, mx.array] | None, bool, bool]:
    """Return emitted tokens, committed nodes, host taps, native use and GPU tap ownership."""
    eng = model.native_engine
    tree = proposal.tree
    step = tree.size == 1
    sample = params["temp"] > 0
    name = ("step_" if step else "verify_block_") + ("sample" if sample else "argmax")
    fast = getattr(eng, name, None)
    tree_opts = {}
    if proposal.branched:
        tree_opts = dict(tree_mask=tree.tree_mask, tree_pos_offsets=[m.bit_count()-1 for m in tree.tree_mask])
    opts = dict(capture_layers=tap_layers, **tree_opts)
    inputs = tree.tokens[0] if step else list(tree.tokens)
    if eng is not None:
        cache.ensure_allocated(cache.offset + tree.size, batch_size=1)
        eng.bind_cache(cache)

    if sample and tree_opts:
        # Native verify_block_sample returns a prefix length, not per-node rows.
        run = getattr(eng, "_run_chunk", None)
        if (_supports(run, "keep_logits_on_gpu", "keep_taps_on_gpu", "tap_layout", *tree_opts)
                and hasattr(getattr(eng, "_lib", None), "glimmer_engine_sample_io_logits")):
            opts.update(tap_layout=1, keep_taps_on_gpu=gpu_taps)
            return (*_native_tree_sample(eng, proposal, cache, params, opts, rng), True, gpu_taps)
    elif _supports(fast, *tree_opts) and (not tap_layers or _supports(fast, "capture_layers")):
        keep = gpu_taps and _supports(fast, "tap_layout", "keep_taps_on_gpu")
        opts.update(tap_layout=1, keep_taps_on_gpu=keep)
        if sample:
            opts.update(params)
            if step:
                opts["u_sample" if _supports(fast, "u_sample") else "u_val"] = rng.random()
            else:
                opts.update(proposals=tree.tokens[1:], u_accept=rng.random(tree.size-1),
                            u_final=rng.random(), **proposal.native_q())
        result = fast(inputs, cache, **_kwargs(fast, **opts))
        if step:
            tok, taps = (result[0], result[-1]) if isinstance(result, tuple) else (result, None)
            return [int(tok)], [0], taps, True, keep
        if sample:
            accepted, bonus, taps = result
            return [*tree.tokens[1:accepted+1], int(bonus)], list(range(accepted+1)), taps, True, keep
        winners, taps = result if isinstance(result, tuple) else (result, None)
        return (*verify_tree_greedy(tree, winners), taps, True, keep)

    fallback = getattr(eng, "step" if step else "verify_block", None)
    native = _supports(fallback, *tree_opts)
    if native:
        logits, taps = fallback(inputs, cache, **opts)
    elif tree_opts:
        logits, taps = _forward_verify_tree_mlx(model, tree, cache, capture_layers=tap_layers)
    else:
        logits, taps, _ = model.forward_with_taps(mx.array([tree.tokens]), cache=cache, capture_layers=tap_layers)
    rows = logits.reshape(tree.size, -1)
    if step:
        return [_sample_from_logits(rows[0], **params, key=key)], [0], taps, native, False
    if not sample:
        winners = mx.argmax(rows.astype(mx.float32), axis=-1).tolist()
        return (*verify_tree_greedy(tree, winners), taps, native, False)
    filtered = _apply_min_p_logits(rows, params["temp"], params["min_p"])
    idx, mass = sparse_topk_probs(filtered, params["temp"], params["top_p"], params["top_k"])
    mx.eval(idx, mass)
    idx, mass = np.asarray(idx), np.asarray(mass)
    produced, path = proposal.sample(idx, mass, [idx.shape[1]] * tree.size, idx[:, 0], rng)
    return produced, path, taps, native, False


def _drafter_propose(
    drafter, cur_token, tapped, draft_cache, model, *, limit, width, params,
    key, policy, lookup, stats, fused_sync, vocab, calibrator, stop_ids,
) -> _Proposal:
    opts = {name: params[name] for name in ("temp", "top_p", "top_k")}
    if not (isinstance(drafter, DFlash2Runner) or getattr(drafter, "is_dflash2", False)):
        # Retain the lightweight test and third-party drafter protocols.
        opts.update(max_steps=limit, policy=policy)
        if draft_cache is not None and hasattr(drafter, "propose_block"):
            fn = drafter.propose_block
            res = fn(draft_cache, cur_token, **_kwargs(fn, **opts))
        else:
            fn = next((getattr(drafter, n) for n in ("propose", "draft_block", "draft")
                       if callable(getattr(drafter, n, None))), None)
            if not fn:
                return _Proposal.chain(cur_token, [])
            if _supports(fn, "max_steps"):
                res = fn(cur_token, tapped, **_kwargs(fn, **opts))
            else:
                res = fn(cur_token, tapped, limit)
        if isinstance(res, tuple):
            ids = res[1] if len(res) >= 3 else None
            probs = res[-1] if isinstance(res[-1], mx.array) else None
            return _Proposal.chain(cur_token, list(res[0])[:limit], ids, probs)
        return _Proposal.chain(cur_token, list(res or [])[:limit])

    candidates = []
    if lookup is not None:
        candidates = lookup.propose_multi(limit=min(width - 1, 15), min_len=3, max_branches=2)
        if candidates:
            stats.short_lookup_checks += 1

    meta = {}
    if vocab is not None:
        opts.update(vocab_tier=vocab.select_tier(cur_token), extra_oov_ids=vocab.extra_oov_ids)
    opts.update(sampling=params["temp"] > 0, key=key, max_draft=limit, adaptive=True,
                policy=policy, meta_out=meta, fused_sync=fused_sync)
    args = (cur_token, None, draft_cache, model)
    eng = model.native_engine
    # A causal-only native engine and MLX can round close head scores differently.
    # Keep linear proposals on that engine unless a lookup hedge needs a tree.
    native_tree = any(_supports(getattr(eng, name, None), "tree_mask", "tree_pos_offsets")
                      for name in ("verify_block_argmax", "verify_block_sample", "verify_block"))
    use_tree = eng is None or native_tree or candidates or not hasattr(drafter, "propose_block")
    if hasattr(drafter, "propose_tree") and width > 2 and use_tree:
        fn = drafter.propose_tree
        tree = fn(*args, **_kwargs(fn, max_nodes=width, calibrator=calibrator, stop_ids=stop_ids,
                                  lookup=lookup, lookup_cands=candidates, **opts))
        proposal = _Proposal(tree, meta.get("tree_q_by_node", {}), meta.get("tree_child_order", {}),
                             meta.get("tree_det_nodes", set()), meta)
        stats.graft_checks += int(meta.get("graft_checked", False))
        stats.graft_matches += int(meta.get("graft", False))
    else:
        fn = drafter.propose_block
        tokens, ids, probs = fn(*args, **_kwargs(fn, **opts))
        proposal = _Proposal.chain(cur_token, tokens[:limit], ids, probs)
    if proposal.tree.size > width:
        raise ValueError("Drafter exceeded the verification width")
    return proposal


class _DraftHandoff:
    """Keep GPU taps alive until the next draft command or an explicit flush."""

    def __init__(self, model, runner, cache, draft_cache, tap_layers):
        self.model, self.cache, self.draft_cache = model, cache, draft_cache
        hook = getattr(runner, "_native_hook", None)
        eng = model.native_engine
        if isinstance(runner, DFlash2Runner) and eng is not None and runner.use_native_metal:
            if hook is None or (isinstance(hook, GlimmerDFlash2NativeBridge) and hook.engine is not eng):
                runner.attach_native_metal(model)
                hook = runner._native_hook
        self.hook = hook
        self.enabled = bool(
            tap_layers and tuple(sorted(set(tap_layers))) == tuple(tap_layers)
            and getattr(hook, "can_read_taps", False) and hasattr(hook, "df2_sync_propose")
            and _supports(getattr(hook, "df2_append_kv", None), "n_keep")
            and _supports(getattr(runner, "propose_block", None), "fused_sync")
            and (not hasattr(runner, "propose_tree") or _supports(runner.propose_tree, "fused_sync"))
        )
        self.pending: tuple[Any, ...] | None = None

    def defer(self, start, path, width):
        keep = len(path)
        rollback = keep < width
        if path[-1] != keep - 1:
            if not getattr(self.hook, "can_compact_target_kv", False):
                _commit_tree_cache(self.model, self.cache, start, path, used_native=True)
                rollback = False
            self.pending = (self.cache, rollback, keep, start, None, tuple(path))
            return
        if rollback and not getattr(self.hook, "can_rollback", False):
            _rollback_cache(self.model, self.cache, keep, start)
            rollback = False
        self.pending = (self.cache, rollback, keep, start)

    def flush(self):
        if self.pending is None:
            return
        cache, rollback, keep, start, *extra = self.pending
        opts = {"tap_indices": extra[1]} if extra else {}
        if rollback:
            if getattr(self.hook, "can_compact_target_kv", False):
                opts["target_cache"] = cache
            else:
                _rollback_cache(self.model, cache, keep, start)
        self.hook.df2_append_kv(None, self.draft_cache, start, n_keep=keep, **opts)
        self.pending = None


def _drafter_rewind(
    drafter: Any | None,
    n_keep: int,
    start_pos: int,
    *,
    draft_cache: Any | None = None,
) -> None:
    if draft_cache is not None:
        rel_target = int(start_pos) + int(n_keep)
        if isinstance(draft_cache, DFlash2Cache):
            if draft_cache.seen > rel_target:
                draft_cache.truncate(rel_target)
            return
        for method_name in ("rollback", "truncate", "trim"):
            fn = getattr(draft_cache, method_name, None)
            if callable(fn):
                seen = getattr(draft_cache, "seen", None)
                if seen is not None and int(seen) <= rel_target:
                    return
                try:
                    fn(rel_target)
                except TypeError:
                    fn(int(n_keep), int(start_pos))
                return
    if drafter is None:
        return
    for method_name in ("rollback", "rewind", "truncate"):
        fn = getattr(drafter, method_name, None)
        if callable(fn):
            try:
                fn(int(n_keep), int(start_pos))
            except TypeError:
                fn(int(start_pos) + int(n_keep))
            return


def _eos_id_set(model: GlimmerModel, tokenizer: Any = None, extra_eos: Sequence[int] | set[int] | None = None) -> set[int]:
    eos: set[int] = set(model.config.eos_token_ids)
    if tokenizer is not None:
        for attr in ("eos_token_ids", "eos_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int):
                eos.add(int(val))
            elif val:
                eos.update(int(x) for x in val)
    if extra_eos:
        eos.update(int(x) for x in extra_eos)
    return eos


class GlimmerGenerator:
    """Stateful Muse Glimmer 1.5 generator with chunked prefill, Metal 4 decode, DFlash-2, and PromptLookup."""

    def __init__(
        self,
        model: GlimmerModel,
        tokenizer: Any = None,
        *,
        drafter: Any = None,
        prompt_cache: GlimmerPromptCache | None = None,
        kv_mode: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.drafter = drafter
        self.prompt_cache = prompt_cache
        self.kv_mode = kv_mode or model.kv_mode
        self.last_stats = GlimmerGenerationStats()

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        eos_ids: Sequence[int] | set[int] | None = None,
        drafter: Any = None,
        prompt_cache: GlimmerPromptCache | None = None,
        prefill_chunk: int | None = None,
        draft_steps: int | None = None,
        use_prompt_lookup: bool = True,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[list[int]]:
        """Yield generated token ID lists one decode step or verified speculative block at a time."""
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError("prompt_ids must contain at least one token")
        if max_tokens <= 0:
            return

        eff_drafter = self.drafter if drafter is None else drafter
        eff_pc = self.prompt_cache if prompt_cache is None else prompt_cache
        eos = _eos_id_set(self.model, self.tokenizer, eos_ids)
        tap_layers = _drafter_tap_layers(self.model, eff_drafter)
        chunk_sz = (
            max(1, int(prefill_chunk))
            if (prefill_chunk is not None and prefill_chunk > 0)
            else default_glimmer_prefill_chunk(len(ids))
        )

        stats = GlimmerGenerationStats(prompt_tokens=len(ids))
        rng_key = mx.random.key(int(seed)) if seed is not None else None

        def _next_key() -> mx.array | None:
            nonlocal rng_key
            if rng_key is None:
                return None
            rng_key, sub = mx.random.split(rng_key)
            return sub

        # 1. Optional prompt prefix cache lookup (keeps >=1 token so prefill computes exact next-token logits).
        disk_key = glimmer_disk_fingerprint(self.model, kv_mode=self.kv_mode)
        capacity = len(ids) + max_tokens + 16
        matched = 0
        cache: GlimmerKVCache | None = None
        if eff_pc is not None and len(ids) > 1:
            matched, cache = eff_pc.match(
                ids,
                cfg=self.model.config,
                disk_key=disk_key,
                strict_prefix=True,
                extra_global_slack=max(64, max_tokens + 16),
            )
        if cache is None:
            cache = self.model.make_cache(kv_mode=self.kv_mode, max_seq=capacity)
            matched = 0
        stats.cached_tokens = matched

        handoff = None
        t_decode_start = None
        prefill_only = False
        emitted = 0
        try:
            # 2. A strict prefix hit still needs draft context, even for a one-token tail.
            t_prefill_start = time.perf_counter()
            draft_cache = None
            if eff_drafter is not None:
                if hasattr(eff_drafter, "make_cache"):
                    draft_cache = eff_drafter.make_cache()
                elif hasattr(eff_drafter, "reset"):
                    eff_drafter.reset()
            handoff = _DraftHandoff(self.model, eff_drafter, cache, draft_cache, tap_layers)
            has_draft_cache = isinstance(draft_cache, DFlash2Cache) and bool(tap_layers)
            window = draft_cache.window if has_draft_cache else cache.swa_window
            pos = matched
            suffix = None
            if matched and has_draft_cache:
                key = _snapshot_key(disk_key, ids[:matched], eff_drafter, draft_cache)
                if not _restore_draft(eff_pc, key, draft_cache, matched):
                    hydrate_n = min(matched, window)
                    pos -= hydrate_n
                    if matched <= cache.swa_window:
                        cache.trim(hydrate_n)
                    else:
                        suffix = _SuffixCache(cache, pos)

            last_tapped = None
            cap_ctrl = current_capacity_controller()
            cancel_fn = current_cancel_check()
            with _prefill_scope(self.model, len(ids) - pos, len(ids), chunk_sz):
                # Fresh caches already reserve this capacity. Grow a restored prefix only once.
                if cache.global_cap < capacity:
                    cache.ensure_global_capacity(capacity)
                while pos < len(ids):
                    if cancel_fn is not None and cancel_fn():
                        raise InferenceCancelled()
                    t_c0 = time.perf_counter()
                    read_only = suffix is not None and pos < matched
                    end = min(pos + chunk_sz, matched if pos < matched else len(ids))
                    chunk_tokens = ids[pos:end]
                    want_taps = tap_layers if pos < matched or end > len(ids) - window else None
                    want_logits = "last" if end == len(ids) else "none"
                    # Keep the final prompt chunk(s) containing the user's question exact dense
                    # so sparse block-selection on earlier document tokens never drops buried facts.
                    chunk_sparse_k = 0 if (want_logits == "last" or len(ids) - end < 512) else None
                    lg, tapped, hidden = self.model.forward_with_taps(
                        mx.array([chunk_tokens], dtype=mx.int32),
                        cache=suffix if read_only else cache, capture_layers=want_taps,
                        compute_logits=want_logits, global_sparse_k=chunk_sparse_k,
                    )
                    del hidden
                    if end == len(ids):
                        assert lg is not None
                        last_logits = lg[0, -1]
                        last_tapped = {li: x[:, -1:, :] for li, x in tapped.items()} if tapped else None
                        mx.eval(last_logits)
                    if want_taps and tapped:
                        feed_pos = pos
                        feed_tapped = tapped
                        feed_tokens = chunk_tokens
                        if not read_only and has_draft_cache and end > len(ids) - window and pos < len(ids) - window:
                            drop = (len(ids) - window) - pos
                            if drop > 0:
                                feed_pos = pos + drop
                                feed_tapped = {li: x[:, drop:, :] for li, x in tapped.items()}
                                feed_tokens = chunk_tokens[drop:]
                        feed_len = len(feed_tokens)
                        if has_draft_cache and feed_len > 256:
                            for s0 in range(0, feed_len, 256):
                                s1 = min(feed_len, s0 + 256)
                                sub_tapped = {li: x[:, s0:s1, :] for li, x in feed_tapped.items()}
                                _drafter_feed_context(
                                    eff_drafter, sub_tapped, feed_tokens[s0:s1], is_prefill=True,
                                    draft_cache=draft_cache, tap_layers=tap_layers, start_pos=feed_pos + s0,
                                )
                                mx.eval(*draft_cache.pending_arrays())
                        else:
                            _drafter_feed_context(
                                eff_drafter, feed_tapped, feed_tokens, is_prefill=True, draft_cache=draft_cache,
                                tap_layers=tap_layers, start_pos=feed_pos,
                            )
                            if has_draft_cache:
                                mx.eval(*draft_cache.pending_arrays())
                    del lg, tapped
                    if not read_only:
                        cache.materialize()
                    if len(ids) >= _LONG_PREFILL and pos // _CACHE_FLUSH_TOKENS != end // _CACHE_FLUSH_TOKENS:
                        mx.clear_cache()
                    if cap_ctrl is not None:
                        cap_ctrl.pace(time.perf_counter() - t_c0, cancel_check=cancel_fn)
                    pos = end

            stats.prompt_s = max(time.perf_counter() - t_prefill_start, 1e-9)
            stats.prompt_tps = (len(ids) - matched) / stats.prompt_s
            if eff_pc is not None and eff_pc.store(ids, cache, disk_key=disk_key) and has_draft_cache:
                _store_draft(eff_pc, _snapshot_key(disk_key, ids, eff_drafter, draft_cache), draft_cache)

            params = dict(temp=temp, top_p=top_p, top_k=top_k, min_p=min_p)
            first_tok = _sample_from_logits(last_logits, **params, key=_next_key())
            emitted = stats.generation_tokens = 1
            prefill_only = first_tok in eos or emitted >= max_tokens
            if prefill_only:
                _release_long_cache(cache)
            yield [first_tok]
            if prefill_only:
                return

            # 3. Commit only the visited path, including the anchor but not the bonus token.
            lookup = PromptLookup(ids, budget=max_tokens) if use_prompt_lookup else None
            if lookup is not None:
                lookup.push([first_tok])
            max_draft_k = max(1, min(15, int(draft_steps) if draft_steps is not None else 15))
            base_lookup_steps = min(7, max_draft_k)
            copy_streak, lookup_steps = 0, base_lookup_steps
            shortlist = getattr(eff_drafter, "shortlist", None)
            vocab = None
            if shortlist is not None and shortlist.shortlist_size < shortlist.vocab_size:
                vocab = TieredVocabTracker(shortlist)
                vocab.observe_prompt(ids)
                vocab.observe_tokens([first_tok])
            calibrator = OnlineTreeCalibrator() if eff_drafter is not None else None
            policy = GlimmerDFlash2Policy(
                base_steps=min(3, max_draft_k), max_steps=max_draft_k, ctx_len=len(ids),
                sampling_mode=temp > 0.0, kv_mode=self.kv_mode,
                global_sparse_k=int(getattr(self.model, "global_sparse_k", 0) or 0),
            )
            rng = np.random.default_rng(None if seed is None else int(seed) % (1 << 64))
            cur_tok = first_tok
            eng = self.model.native_engine
            t_decode_start = time.perf_counter()
            # Bind only when decoding. A single-token request needs no retained KV views.
            if hasattr(eng, "sync_from_mlx_cache"):
                eng.sync_from_mlx_cache(cache)
            while emitted < max_tokens:
                if cancel_fn is not None and cancel_fn():
                    raise InferenceCancelled()
                t_step = time.perf_counter()
                width = min(16, max_tokens - emitted, cache.swa_window)
                limit = min(max_draft_k, width - 1)
                copy_span = []
                if lookup is not None and limit and (copy_streak or eff_drafter is None):
                    copy_span = lookup.propose(min(lookup_steps, width - 1))
                    for i, token in enumerate(copy_span):
                        if token in eos:
                            copy_span = copy_span[:i+1]
                            break

                draft_ms = 0.0
                if limit and eff_drafter is not None and not copy_span:
                    t_draft = time.perf_counter()
                    proposal = _drafter_propose(
                        eff_drafter, cur_tok, last_tapped, draft_cache, self.model,
                        limit=limit, width=width, params=params, key=_next_key(), policy=policy,
                        lookup=lookup, stats=stats, fused_sync=handoff.pending,
                        vocab=vocab, calibrator=calibrator, stop_ids=eos,
                    )
                    handoff.pending = None
                    draft_ms = (time.perf_counter() - t_draft) * 1000
                    stats.used_dflash2 |= proposal.tree.size > 1
                else:
                    # A copy streak or a serial step must not overwrite pending target taps.
                    handoff.flush()
                    proposal = _Proposal.chain(cur_tok, copy_span)

                tree = proposal.tree
                start = cache.offset
                t_ver = time.perf_counter()
                produced, path, taps, native, gpu_taps = _verify(
                    self.model, cache, proposal, tap_layers, handoff.enabled, params, rng,
                    _next_key() if temp > 0 else None,
                )
                verify_ms = (time.perf_counter() - t_ver) * 1000
                stats.used_native_metal |= native
                hit_eos = False
                for i, token in enumerate(produced):
                    if token in eos:
                        produced = produced[:i+1]
                        path = path[:i+1]
                        hit_eos = True
                        break
                emitted += len(produced)
                keep = len(path)
                accepted = keep - 1
                if gpu_taps:
                    handoff.defer(start, path, tree.size)
                    if hit_eos or emitted == max_tokens:
                        handoff.flush()
                else:
                    _commit_tree_cache(self.model, cache, start, path, used_native=native)
                    if keep < tree.size:
                        _drafter_rewind(eff_drafter, keep, start, draft_cache=draft_cache)
                    if taps and tap_layers:
                        kept = {li: arr[:, path, :] for li, arr in taps.items()}
                        last_tapped = {li: arr[:, -1:, :] for li, arr in kept.items()}
                        _drafter_feed_context(
                            eff_drafter, kept, [tree.tokens[i] for i in path], draft_cache=draft_cache,
                            tap_layers=tap_layers, start_pos=start,
                        )
                if tree.size > 1:
                    stats.proposed += tree.size - 1
                    stats.accepted += accepted
                    stats.verify_rounds += 1
                if proposal.branched:
                    stats.tree_checks += 1
                    stats.tree_accepted += accepted
                    stats.tree_alt_wins += int(any(
                        node != proposal.order.get(parent, tree.children[parent])[0]
                        for parent, node in zip(path, path[1:])
                    ))
                if vocab is not None:
                    vocab.observe_tokens(produced)
                meta = proposal.meta
                if calibrator is not None and "tree_edges" in meta:
                    calibrator.observe_tree(tree, path, produced, meta, sampling=temp > 0)
                if lookup is not None:
                    chain = copy_span or meta.get("chain_ids", ())
                    matched = 0
                    while matched < min(accepted, len(chain)) and produced[matched] == chain[matched]:
                        matched += 1
                    stats.lookup_hits += max(0, matched - int(meta.get("graft", False)))
                    if matched and meta.get("chosen_ep"):
                        lookup.set_cursor(meta["chosen_ep"])
                    if copy_span and matched and copy_streak:
                        stats.copy_streak_hits += 1
                    if copy_span and not matched and eff_drafter is None:
                        lookup.reject()
                    mlen = lookup.last_match_len if copy_span else meta.get("chosen_mlen", 0)
                    if matched and matched == len(chain) and mlen >= 12:
                        copy_streak += 1
                        lookup_steps = (7, 11, 15)[min(copy_streak - 1, 2)]
                    else:
                        copy_streak, lookup_steps = 0, base_lookup_steps
                    lookup.push(produced)

                stats.verify_t_histogram[tree.size] = stats.verify_t_histogram.get(tree.size, 0) + 1
                cycle_ms = (time.perf_counter() - t_step) * 1000
                policy.record_cycle(
                    verify_t=tree.size, emitted=len(produced), cycle_ms=cycle_ms, verify_ms=verify_ms,
                    draft_steps=tree.size-1 if draft_ms else 0, draft_ms=draft_ms,
                    accepted=accepted, tested_steps=proposal.tested_steps(path),
                )
                cur_tok = produced[-1]
                yield produced
                if cap_ctrl is not None:
                    cap_ctrl.pace(cycle_ms / 1000, cancel_check=cancel_fn)
                if hit_eos:
                    break
        finally:
            try:
                if handoff is not None:
                    handoff.flush()
            finally:
                if not prefill_only:
                    _release_long_cache(cache)
            if t_decode_start is not None:
                hist = stats.verify_t_histogram
                stats.mean_verify_t = sum(t * count for t, count in hist.items()) / max(1, sum(hist.values()))
                stats.decode_s = max(time.perf_counter() - t_decode_start, 1e-9)
                stats.generation_tokens = emitted
                dec_toks = max(0, emitted - 1)
                stats.generation_tps = (dec_toks / stats.decode_s) if dec_toks > 0 else 0.0
                if stats.verify_rounds > 0:
                    stats.tokens_per_check = 1.0 + (stats.accepted / float(stats.verify_rounds))
            self.last_stats = stats
            if stats_out is not None:
                stats_out.update(stats.to_dict())

    def stream(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        eos_ids: Sequence[int] | set[int] | None = None,
        drafter: Any = None,
        prompt_cache: GlimmerPromptCache | None = None,
        prefill_chunk: int | None = None,
        draft_steps: int | None = None,
        use_prompt_lookup: bool = True,
    ) -> Iterator[GlimmerGenerationChunk]:
        """Encode `prompt` if string and stream `GlimmerGenerationChunk` objects with final timing stats."""
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Tokenizer is required to encode a string prompt")
            ids = [int(t) for t in self.tokenizer.encode(prompt)]
        else:
            ids = [int(t) for t in prompt]

        eos = _eos_id_set(self.model, self.tokenizer, eos_ids)
        stats_dict: dict[str, Any] = {}
        emitted_ids: list[int] = []
        printed = ""
        stopped = False

        for raw_chunk in self.stream_tokens(
            ids,
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            eos_ids=eos,
            drafter=drafter,
            prompt_cache=prompt_cache,
            prefill_chunk=prefill_chunk,
            draft_steps=draft_steps,
            use_prompt_lookup=use_prompt_lookup,
            stats_out=stats_dict,
        ):
            kept: list[int] = []
            for tid in raw_chunk:
                if int(tid) in eos:
                    stopped = True
                    break
                kept.append(int(tid))
            emitted_ids.extend(kept)
            delta_text = ""
            if self.tokenizer is not None and kept:
                full_text = self.tokenizer.decode(emitted_ids, skip_special_tokens=True)
                delta_text = full_text[len(printed) :]
                printed = full_text
            if kept or delta_text:
                yield GlimmerGenerationChunk(
                    text=delta_text,
                    token_ids=kept,
                    prompt_tokens=len(ids),
                    generation_tokens=len(emitted_ids),
                )
            # Let stream_tokens finalise telemetry after yielding EOS.
        yield GlimmerGenerationChunk(
            text="",
            token_ids=[],
            finish_reason="stop" if stopped else "length",
            prompt_tokens=len(ids),
            generation_tokens=len(emitted_ids),
            prompt_tps=float(stats_dict.get("prompt_tps", 0.0)),
            generation_tps=float(stats_dict.get("generation_tps", 0.0)),
            tokens_per_check=stats_dict.get("tokens_per_check"),
            stats=stats_dict,
        )

    def generate(
        self,
        prompt: str | Sequence[int],
        **kwargs: Any,
    ) -> GlimmerGenerationChunk:
        """Collect all streamed chunks into one final `GlimmerGenerationChunk` summary."""
        parts: list[str] = []
        all_ids: list[int] = []
        last: GlimmerGenerationChunk | None = None
        for ch in self.stream(prompt, **kwargs):
            if ch.text:
                parts.append(ch.text)
            if ch.token_ids:
                all_ids.extend(ch.token_ids)
            last = ch
        return GlimmerGenerationChunk(
            text="".join(parts),
            token_ids=all_ids,
            finish_reason=last.finish_reason if last is not None else "length",
            prompt_tokens=last.prompt_tokens if last is not None else 0,
            generation_tokens=len(all_ids),
            prompt_tps=last.prompt_tps if last is not None else 0.0,
            generation_tps=last.generation_tps if last is not None else 0.0,
            tokens_per_check=last.tokens_per_check if last is not None else None,
            stats=last.stats if last is not None else None,
        )


def stream_glimmer(
    model: GlimmerModel,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int | None = None,
    eos_ids: Sequence[int] | set[int] | None = None,
    drafter: Any = None,
    prompt_cache: GlimmerPromptCache | None = None,
    prefill_chunk: int | None = None,
    draft_steps: int | None = None,
    use_prompt_lookup: bool = True,
    stats_out: dict[str, Any] | None = None,
) -> Iterator[list[int]]:
    """Stream generated token ID chunks from a loaded `GlimmerModel`."""
    gen = GlimmerGenerator(model, drafter=drafter, prompt_cache=prompt_cache)
    yield from gen.stream_tokens(
        prompt_ids,
        max_tokens=max_tokens,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        eos_ids=eos_ids,
        drafter=drafter,
        prompt_cache=prompt_cache,
        prefill_chunk=prefill_chunk,
        draft_steps=draft_steps,
        use_prompt_lookup=use_prompt_lookup,
        stats_out=stats_out,
    )


def generate_glimmer(
    model: GlimmerModel,
    tokenizer: Any,
    prompt: str | Sequence[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int | None = None,
    eos_ids: Sequence[int] | set[int] | None = None,
    drafter: Any = None,
    prompt_cache: GlimmerPromptCache | None = None,
    prompt_cache_dir: str | Path | None = None,
    prefill_chunk: int | None = None,
    draft_steps: int | None = None,
    use_prompt_lookup: bool = True,
    stream: bool = False,
) -> Iterator[GlimmerGenerationChunk] | GlimmerGenerationChunk:
    """High-level generation entry point for `GlimmerModel` (streaming or collected)."""
    pc = prompt_cache
    if pc is None and prompt_cache_dir is not None:
        pc = GlimmerPromptCache(cache_dir=prompt_cache_dir)
    gen = GlimmerGenerator(model, tokenizer, drafter=drafter, prompt_cache=pc)
    kwargs: dict[str, Any] = dict(
        max_tokens=max_tokens,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        eos_ids=eos_ids,
        drafter=drafter,
        prompt_cache=pc,
        prefill_chunk=prefill_chunk,
        draft_steps=draft_steps,
        use_prompt_lookup=use_prompt_lookup,
    )
    if stream:
        return gen.stream(prompt, **kwargs)
    return gen.generate(prompt, **kwargs)


__all__ = [
    "GlimmerGenerationChunk",
    "GlimmerGenerationStats",
    "GlimmerGenerator",
    "default_glimmer_prefill_chunk",
    "generate_glimmer",
    "stream_glimmer",
]
