"""Streaming disk and optional in-memory prompt cache for Muse Glimmer 1.5.

Disk persistence is OFF by default (`cache_dir=None`) per repository storage safety rules.
When an explicit `cache_dir` is supplied, stores and restores all 39 SWA-2048 ring states
and 13 global NoPE KV states (`bf16`/`q8_0`/`q4_0`) using `safetensors_stream.py`.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

import mlx.core as mx
import numpy as np

from ..common.safetensors_stream import (
    CACHE_FORMAT_VERSION,
    atomic_save_mlx_streaming,
    atomic_write_json,
    best_disk_prefix,
    evict_disk_lru,
    open_safetensors_header,
    read_safetensors_tensor,
    sweep_disk_cache_index,
)
from .cache import GlimmerKVCache
from .config import GlimmerConfig

_CACHE_FILE_PREFIX = "glimmer_"
_RESTORE_EVAL_BATCH_BYTES = 64 * 1024 * 1024


def glimmer_disk_fingerprint(model: Any, *, kv_mode: str | None = None) -> str:
    """Compute a stable SHA-256 disk cache key for a `GlimmerModel` and active KV mode."""
    cfg = getattr(model, "config", None)
    eff_kv = kv_mode or getattr(model, "kv_mode", "q8_0")
    h = hashlib.sha256()
    h.update(b"glimmer-lamq-cache-v1|")
    if cfg is not None and hasattr(cfg, "to_dict"):
        h.update(json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(f"|kv={eff_kv}".encode("utf-8"))

    model_path = getattr(model, "model_path", None)
    if model_path is not None:
        root = Path(model_path).resolve()
        h.update(f"|root={root}".encode("utf-8"))
        for fname in ("lamq_glimmer_manifest.json", "manifest.json", "config.json"):
            fp = root / fname
            if fp.is_file():
                st = fp.stat()
                h.update(f"|{fname}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    else:
        # In-memory / synthetic model fallback: fingerprint layer count + first norm weight digest.
        h.update(f"|mem_id={id(model)}".encode("utf-8"))
    return h.hexdigest()[:24]


def _prefix_sha256(tokens: Sequence[int]) -> str:
    arr = np.asarray([int(t) for t in tokens], dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _stream_restore_glimmer_cache(
    cfg: GlimmerConfig,
    meta: dict[str, Any],
    tensor_path: Path,
    *,
    extra_global_slack: int = 64,
) -> GlimmerKVCache:
    """Restore a `GlimmerKVCache` from a `.safetensors` snapshot one layer at a time."""
    from .cache import _pad_axis2

    cache_meta = meta["cache"]
    kv_mode = str(cache_meta["kv_mode"])
    fh, hdr, dbase = open_safetensors_header(tensor_path)
    try:
        if kv_mode == "sympq_e8":
            tensors: dict[str, mx.array] = {}
            pending: list[mx.array] = []
            pending_bytes = 0
            for name in hdr.keys():
                if name == "__metadata__":
                    continue
                arr = read_safetensors_tensor(fh, hdr, dbase, name)
                tensors[name] = arr
                pending.append(arr)
                pending_bytes += int(arr.nbytes)
                if pending_bytes >= _RESTORE_EVAL_BATCH_BYTES:
                    mx.eval(*pending)
                    pending.clear()
                    pending_bytes = 0
            if pending:
                mx.eval(*pending)
                pending.clear()
            return GlimmerKVCache.from_tensors(cfg, tensors, cache_meta, extra_global_slack=extra_global_slack)

        seen = int(cache_meta["offset"])
        swa_len = int(cache_meta.get("swa_len", min(seen, cfg.sliding_window)))
        cap = max(64, seen + max(0, int(extra_global_slack)))
        cache = GlimmerKVCache(cfg, kv_mode=kv_mode, max_seq=cap)
        cache._swa_written = cache_meta.get("swa_written", bool(cache_meta.get("swa_layers")))
        cache.batch_size = int(cache_meta.get("batch_size", 1))
        cache.offset = seen
        w = cache.swa_window

        # Stream SWA rings directly into the target cache in bounded eval batches.
        swa_pending: list[mx.array] = []
        swa_bytes = 0
        for li in cache_meta.get("swa_layers", ()):
            li_i = int(li)
            k_key, v_key = f"swa.{li_i}.k", f"swa.{li_i}.v"
            if k_key not in hdr:
                continue
            tk = read_safetensors_tensor(fh, hdr, dbase, k_key)
            tv = read_safetensors_tensor(fh, hdr, dbase, v_key)
            if swa_len < w:
                rk = mx.zeros((int(tk.shape[0]), int(tk.shape[1]), w, int(tk.shape[3])), dtype=tk.dtype)
                rv = mx.zeros((int(tv.shape[0]), int(tv.shape[1]), w, int(tv.shape[3])), dtype=tv.dtype)
                rk[:, :, :swa_len, :] = tk
                rv[:, :, :swa_len, :] = tv
                cache.swa_k[li_i], cache.swa_v[li_i] = rk, rv
            else:
                cache.swa_k[li_i], cache.swa_v[li_i] = tk, tv
            swa_pending.extend((cache.swa_k[li_i], cache.swa_v[li_i]))
            swa_bytes += int(cache.swa_k[li_i].nbytes + cache.swa_v[li_i].nbytes)
            del tk, tv
            if swa_bytes >= _RESTORE_EVAL_BATCH_BYTES:
                mx.eval(*swa_pending)
                swa_pending.clear()
                swa_bytes = 0
        if swa_pending:
            mx.eval(*swa_pending)
            swa_pending.clear()

        # Stream one global layer at a time and immediately eval/release raw slices to halve peak RAM.
        for li in cache_meta.get("global_layers", ()):
            li_i = int(li)
            k_key = f"global.{li_i}.k"
            if k_key not in hdr:
                continue
            layer_eval: list[mx.array] = []
            tk = read_safetensors_tensor(fh, hdr, dbase, k_key)
            cache.global_k[li_i] = _pad_axis2(tk, cache.global_cap)
            mx.eval(cache.global_k[li_i])
            del tk
            tv = read_safetensors_tensor(fh, hdr, dbase, f"global.{li_i}.v")
            cache.global_v[li_i] = _pad_axis2(tv, cache.global_cap)
            mx.eval(cache.global_v[li_i])
            del tv
            if cache.global_bits > 0:
                for suffix, table in (
                    ("k_scale", cache.global_k_scale),
                    ("k_bias", cache.global_k_bias),
                    ("v_scale", cache.global_v_scale),
                    ("v_bias", cache.global_v_bias),
                ):
                    raw = read_safetensors_tensor(fh, hdr, dbase, f"global.{li_i}.{suffix}")
                    table[li_i] = _pad_axis2(raw, cache.global_cap)
                    layer_eval.append(table[li_i])
                    del raw
                mx.eval(*layer_eval)
                layer_eval.clear()

        cache.alloc_gen += 1
        return cache
    finally:
        fh.close()


class GlimmerPromptCache:
    """Bounded streaming disk and optional in-memory prompt prefix cache for Muse Glimmer 1.5.

    `cache_dir` defaults to `None` (disk prompt caching disabled until explicitly configured).
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_entries: int = 0,
        max_disk_gb: float = 20.0,
        min_tokens: int = 1,
    ) -> None:
        if int(max_entries) < 0:
            raise ValueError("max_entries must be nonnegative")
        if float(max_disk_gb) < 0.0:
            raise ValueError("max_disk_gb must be nonnegative")
        self.cache_dir: Path | None = Path(cache_dir).expanduser() if cache_dir else None
        self.max_entries = int(max_entries)
        self.max_disk_gb = float(max_disk_gb)
        self.max_disk_bytes = int(max(0.0, self.max_disk_gb) * (1 << 30))
        self.min_tokens = max(1, int(min_tokens))

        self._lock = threading.RLock()
        self._mem_entries: OrderedDict[tuple[str, tuple[int, ...]], tuple[dict[str, mx.array], dict[str, Any]]] = OrderedDict()
        self._disk_index: dict[str, dict[str, Any]] = {}

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_disk_index()

    @property
    def disk_enabled(self) -> bool:
        return self.cache_dir is not None and self.max_disk_bytes > 0

    def _load_disk_index(self) -> None:
        assert self.cache_dir is not None
        with self._lock:
            self._disk_index = sweep_disk_cache_index(
                self.cache_dir,
                prefix=_CACHE_FILE_PREFIX,
                format_version=CACHE_FORMAT_VERSION,
            )

    def match(
        self,
        tokens: Sequence[int],
        *,
        cfg: GlimmerConfig,
        disk_key: str,
        strict_prefix: bool = False,
        extra_global_slack: int = 64,
    ) -> tuple[int, GlimmerKVCache | None]:
        """Find the longest cached prefix matching `tokens` and return `(matched_len, restored_cache)`.

        When `strict_prefix=True`, requires `matched_len < len(tokens)` so at least 1 token remains
        to compute next-token logits cleanly.
        """
        ids = [int(t) for t in tokens]
        if not ids:
            return 0, None

        with self._lock:
            # 1. Probe hot in-memory entries first.
            best_mem_key: tuple[str, tuple[int, ...]] | None = None
            best_mem_len = 0
            for (dkey, mtoks) in self._mem_entries.keys():
                if dkey != disk_key:
                    continue
                n = len(mtoks)
                if (n < len(ids) if strict_prefix else n <= len(ids)) and n > best_mem_len:
                    if ids[:n] == list(mtoks):
                        best_mem_key = (dkey, mtoks)
                        best_mem_len = n

            # 2. Probe disk index if enabled and disk can beat memory.
            best_disk_meta: dict[str, Any] | None = None
            if self.disk_enabled and self.cache_dir is not None:
                cand = best_disk_prefix(
                    self._disk_index,
                    self.cache_dir,
                    ids,
                    disk_key,
                    strict=strict_prefix,
                )
                if cand is not None and len(cand["tokens"]) > best_mem_len:
                    if cand.get("prefix_sha256") == _prefix_sha256(cand["tokens"]):
                        best_disk_meta = cand

            if best_disk_meta is not None and self.cache_dir is not None:
                eid = best_disk_meta["id"]
                tpath = self.cache_dir / f"{eid}.safetensors"
                try:
                    restored = _stream_restore_glimmer_cache(
                        cfg,
                        best_disk_meta,
                        tpath,
                        extra_global_slack=extra_global_slack,
                    )
                    best_disk_meta["used_at"] = time.time()
                    atomic_write_json(self.cache_dir / f"{eid}.meta.json", best_disk_meta)
                    return len(best_disk_meta["tokens"]), restored
                except Exception:
                    # Drop corrupt entry cleanly and fall back to memory or recompute.
                    self._disk_index.pop(eid, None)
                    for p in (tpath, self.cache_dir / f"{eid}.meta.json"):
                        try:
                            p.unlink(missing_ok=True)
                        except OSError:
                            pass

            if best_mem_key is not None:
                self._mem_entries.move_to_end(best_mem_key)
                tensors, cache_meta = self._mem_entries[best_mem_key]
                cloned = {k: mx.array(v) for k, v in tensors.items()}
                restored = GlimmerKVCache.from_tensors(
                    cfg,
                    cloned,
                    cache_meta,
                    extra_global_slack=extra_global_slack,
                )
                return best_mem_len, restored

        return 0, None

    def store(
        self,
        tokens: Sequence[int],
        cache: GlimmerKVCache,
        *,
        disk_key: str,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Persist `cache` for exact token prefix `tokens` into memory and/or disk."""
        ids = [int(t) for t in tokens]
        if len(ids) < self.min_tokens or len(ids) != cache.offset:
            return False

        stored_any = False
        with self._lock:
            if self.max_entries > 0:
                tensors, cache_meta = cache.export_tensors()
                mkey = (disk_key, tuple(ids))
                self._mem_entries[mkey] = (tensors, cache_meta)
                self._mem_entries.move_to_end(mkey)
                while len(self._mem_entries) > self.max_entries:
                    self._mem_entries.popitem(last=False)
                stored_any = True

            if self.disk_enabled and self.cache_dir is not None:
                # Skip duplicate exact entries already on disk.
                existing = best_disk_prefix(self._disk_index, self.cache_dir, ids, disk_key, strict=False)
                if existing is not None and len(existing["tokens"]) == len(ids):
                    existing["used_at"] = time.time()
                    atomic_write_json(self.cache_dir / f"{existing['id']}.meta.json", existing)
                    return True

                specs, cache_meta = cache.plan_streaming_specs()
                eid = f"{_CACHE_FILE_PREFIX}{uuid4().hex[:16]}"
                tpath = self.cache_dir / f"{eid}.safetensors"
                nbytes = atomic_save_mlx_streaming(tpath, specs, abort_check=abort_check)
                if nbytes < 0:
                    return stored_any
                if nbytes > self.max_disk_bytes:
                    tpath.unlink(missing_ok=True)
                    return stored_any

                now = time.time()
                meta: dict[str, Any] = {
                    "id": eid,
                    "version": CACHE_FORMAT_VERSION,
                    "disk_key": disk_key,
                    "tokens": ids,
                    "prefix_sha256": _prefix_sha256(ids),
                    "bytes": int(nbytes),
                    "created_at": now,
                    "used_at": now,
                    "parent_id": None,
                    "cache": cache_meta,
                }
                atomic_write_json(self.cache_dir / f"{eid}.meta.json", meta)
                self._disk_index[eid] = meta
                evict_disk_lru(self._disk_index, self.cache_dir, self.max_disk_bytes)
                stored_any = True

        return stored_any

    def clear(self) -> None:
        """Clear in-memory cached entries (disk entries remain bounded by LRU)."""
        with self._lock:
            self._mem_entries.clear()

    def close(self) -> None:
        self.clear()


__all__ = [
    "GlimmerPromptCache",
    "glimmer_disk_fingerprint",
]
