"""Disk-backed delta and streaming `.safetensors` prompt cache for Qwen4 MLX."""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import mlx.core as mx
import numpy as np

from ..common.safetensors_stream import (
    atomic_save_mlx_streaming as _atomic_save_mlx_streaming,
    best_disk_prefix,
    evict_disk_lru,
    mx_dtype_from_str as _mx_dtype_from_str,
    open_safetensors_header as _open_safetensors_header,
    prune_superseded_chains,
    read_safetensors_tensor as _read_safetensors_tensor,
    resolve_delta_chain,
    sweep_disk_cache_index,
)
from ..prompt_cache_disk import (
    CACHE_FORMAT_VERSION,
    CudaPromptCache,
    _atomic_save_mlx,
    _atomic_write_json,
)

MAX_QWEN4_DELTA_CHAIN = 8
QWEN4_KV_NAMES = ("k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias")


def _qwen4_disk_fingerprint(model: Any, drafter: Any = None) -> str:
    """Stable disk cache key across server restarts for a Qwen4 model + KV mode + optional drafter."""
    h = hashlib.sha256()
    p = Path(model.packed_dir).resolve()
    h.update(str(p).encode())
    for fname in ("manifest.json", "config.json"):
        fp = p / fname
        if fp.exists():
            h.update(fp.read_bytes())
    ple_dir = getattr(model, "ple_dir", None)
    ple_tag = str(Path(ple_dir).resolve()) if ple_dir is not None else ""
    h.update(f"|router={model.active_router_mode}|kv={model.kv_mode}|ple={ple_tag}".encode())
    if drafter is not None:
        h.update(f"|drafter={type(drafter).__name__}".encode())
        dp = getattr(drafter, "packed_dir", None)
        if dp is not None:
            dp = Path(dp).resolve()
            h.update(str(dp).encode())
            for fname in ("manifest.json", "config.json", "meta.json"):
                dfp = dp / fname
                if dfp.exists():
                    h.update(dfp.read_bytes())
    else:
        h.update(b"|drafter=none")
    return h.hexdigest()[:24]


def _serialize_qwen4_cache_part(
    prefix: str,
    snap: dict[str, Any],
    parent_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Serialise a `Qwen4CacheMLX` (or `Qwen4NativeMTPCacheMLX`) snapshot with optional KV delta slicing."""
    tensors: dict[str, mx.array] = {}
    seen = int(snap["seen_tokens"])
    p_seen = int(parent_meta["seen_tokens"]) if parent_meta is not None else 0
    delta_kv = p_seen if (0 < p_seen <= seen) else 0

    kv_layers: dict[str, list[int]] = {}
    empty_kv: dict[str, list[Any]] = {}
    for name in QWEN4_KV_NAMES:
        d = snap.get(name) or {}
        layers = sorted(int(k) for k in d.keys())
        kv_layers[name] = layers
        for li in layers:
            arr = d[li]
            if seen > delta_kv:
                tensors[f"{prefix}.{name}.{li}"] = mx.contiguous(arr[:, :, delta_kv:seen])
            elif seen == 0:
                empty_kv[f"{name}.{li}"] = [list(arr.shape), str(arr.dtype)]

    cmp_d = snap.get("qsa_k_cmp") or {}
    cmp_layers = sorted(int(k) for k in cmp_d.keys())
    cur_groups = int(next(iter(cmp_d.values())).shape[1]) if cmp_layers else 0
    p_groups = int(parent_meta.get("cmp_groups", 0)) if parent_meta is not None else 0
    delta_cmp = p_groups if (0 < p_groups <= cur_groups) else 0
    empty_cmp: dict[str, list[Any]] = {}
    for li in cmp_layers:
        arr = cmp_d[li]
        if cur_groups > delta_cmp:
            tensors[f"{prefix}.qsa_k_cmp.{li}"] = mx.contiguous(arr[:, delta_cmp:cur_groups])
        elif cur_groups == 0:
            empty_cmp[str(li)] = [list(arr.shape), str(arr.dtype)]

    fixed_layers: dict[str, list[int]] = {}
    fixed_nones: dict[str, list[int]] = {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d = snap.get(name) or {}
        present, nones = [], []
        for li in sorted(int(k) for k in d.keys()):
            arr = d[li]
            if arr is None:
                nones.append(li)
            else:
                present.append(li)
                tensors[f"{prefix}.{name}.{li}"] = mx.contiguous(arr)
        fixed_layers[name] = present
        if nones:
            fixed_nones[name] = nones

    ple_ctx_meta = {
        str(int(li)): (None if v is None else np.asarray(v, dtype=np.int64).tolist())
        for li, v in (snap.get("ple_ctx") or {}).items()
    }

    meta: dict[str, Any] = {
        "seen": int(snap["seen"]),
        "seen_tokens": seen,
        "rope_delta": int(snap.get("rope_delta", 0)),
        "kv_mode": str(snap["kv_mode"]),
        "delta_kv": delta_kv,
        "cmp_groups": cur_groups,
        "delta_cmp": delta_cmp,
        "kv_layers": kv_layers,
        "cmp_layers": cmp_layers,
        "fixed_layers": fixed_layers,
        "ple_ctx": ple_ctx_meta,
    }
    if empty_kv:
        meta["empty_kv"] = empty_kv
    if empty_cmp:
        meta["empty_cmp"] = empty_cmp
    if fixed_nones:
        meta["fixed_nones"] = fixed_nones

    if "raw_history" in snap:
        rh = snap["raw_history"]
        meta["has_raw_history"] = rh is not None
        if rh is not None:
            rh_len = int(rh.shape[1])
            p_rh = int(parent_meta.get("raw_history_len", 0)) if (parent_meta and parent_meta.get("has_raw_history")) else 0
            delta_rh = p_rh if (0 < p_rh <= rh_len) else 0
            meta["raw_history_len"] = rh_len
            meta["delta_rh"] = delta_rh
            if rh_len > delta_rh:
                tensors[f"{prefix}.raw_history"] = mx.contiguous(rh[:, delta_rh:rh_len])
            elif rh_len == 0:
                meta["empty_rh"] = [list(rh.shape), str(rh.dtype)]
    if "last_hidden" in snap:
        lh = snap["last_hidden"]
        meta["has_last_hidden"] = lh is not None
        if lh is not None:
            tensors[f"{prefix}.last_hidden"] = mx.contiguous(lh)

    return tensors, meta


def _restore_qwen4_cache_part(
    prefix: str,
    chain_part_metas: list[dict[str, Any]],
    chain_tensors: list[dict[str, mx.array]],
) -> dict[str, Any]:
    """Reconstruct a `Qwen4CacheMLX` (or `Qwen4NativeMTPCacheMLX`) snapshot from a `[base, delta1, ...]` chain."""
    leaf_meta = chain_part_metas[-1]
    leaf_tensors = chain_tensors[-1]
    snap: dict[str, Any] = {
        "seen": int(leaf_meta["seen"]),
        "seen_tokens": int(leaf_meta["seen_tokens"]),
        "rope_delta": int(leaf_meta.get("rope_delta", 0)),
        "kv_mode": str(leaf_meta["kv_mode"]),
    }

    def _concat_chain(tk: str, delta_field: str, axis: int) -> mx.array | None:
        parts: list[mx.array] = []
        for pm, ts in zip(chain_part_metas, chain_tensors):
            if int(pm.get(delta_field, 0)) == 0:
                parts.clear()
            arr = ts.get(tk)
            if arr is not None:
                parts.append(arr)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=axis)

    empty_kv = leaf_meta.get("empty_kv") or {}
    for name in QWEN4_KV_NAMES:
        d: dict[int, mx.array] = {}
        for li in leaf_meta["kv_layers"].get(name, ()):
            arr = _concat_chain(f"{prefix}.{name}.{li}", "delta_kv", axis=2)
            if arr is None and f"{name}.{li}" in empty_kv:
                shp, dt = empty_kv[f"{name}.{li}"]
                arr = mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt))
            if arr is None:
                raise KeyError(f"Missing tensor {prefix}.{name}.{li} in disk prompt cache chain")
            d[int(li)] = arr
        snap[name] = d

    empty_cmp = leaf_meta.get("empty_cmp") or {}
    cmp_d: dict[int, mx.array] = {}
    for li in leaf_meta.get("cmp_layers", ()):
        arr = _concat_chain(f"{prefix}.qsa_k_cmp.{li}", "delta_cmp", axis=1)
        if arr is None and str(li) in empty_cmp:
            shp, dt = empty_cmp[str(li)]
            arr = mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt))
        if arr is None:
            raise KeyError(f"Missing tensor {prefix}.qsa_k_cmp.{li} in disk prompt cache chain")
        cmp_d[int(li)] = arr
    snap["qsa_k_cmp"] = cmp_d

    fixed_nones = leaf_meta.get("fixed_nones") or {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d_f: dict[int, mx.array | None] = {}
        for li in leaf_meta["fixed_layers"].get(name, ()):
            d_f[int(li)] = leaf_tensors[f"{prefix}.{name}.{li}"]
        for li in fixed_nones.get(name, ()):
            d_f[int(li)] = None
        snap[name] = d_f

    snap["ple_ctx"] = {
        int(k): (None if v is None else np.asarray(v, dtype=np.int64))
        for k, v in (leaf_meta.get("ple_ctx") or {}).items()
    }

    if "has_raw_history" in leaf_meta:
        if leaf_meta["has_raw_history"]:
            rh = _concat_chain(f"{prefix}.raw_history", "delta_rh", axis=1)
            if rh is None and "empty_rh" in leaf_meta:
                shp, dt = leaf_meta["empty_rh"]
                rh = mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt))
            snap["raw_history"] = rh
        else:
            snap["raw_history"] = None
    if "has_last_hidden" in leaf_meta:
        snap["last_hidden"] = leaf_tensors[f"{prefix}.last_hidden"] if leaf_meta["has_last_hidden"] else None

    return snap


def _serialize_qwen4_snapshot(
    snap: dict[str, Any],
    parent_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Serialise `{"target": ..., "drafter": ...}` into `(tensors, meta_fields)` with delta support."""
    p_target = parent_meta.get("target") if parent_meta is not None else None
    tensors, t_meta = _serialize_qwen4_cache_part("t", snap["target"], parent_meta=p_target)

    d_snap = snap.get("drafter")
    d_meta: dict[str, Any] | None = None
    if d_snap is not None:
        if "kv_mode" in d_snap:
            p_drafter = (
                parent_meta.get("drafter")
                if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "native_mtp")
                else None
            )
            d_tensors, dm = _serialize_qwen4_cache_part("d", d_snap, parent_meta=p_drafter)
            tensors.update(d_tensors)
            dm["kind"] = "native_mtp"
            d_meta = dm
        else:
            d_seen = int(d_snap["seen"])
            p_drafter = (
                parent_meta.get("drafter")
                if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "eagle3")
                else None
            )
            p_d_seen = int(p_drafter["seen"]) if p_drafter is not None else 0
            delta_d = p_d_seen if (0 < p_d_seen <= d_seen) else 0
            n_layers = len(d_snap["k"])
            for i in range(n_layers):
                if d_seen > delta_d:
                    tensors[f"d.k.{i}"] = mx.contiguous(d_snap["k"][i][:, :, delta_d:d_seen])
                    tensors[f"d.v.{i}"] = mx.contiguous(d_snap["v"][i][:, :, delta_d:d_seen])
            lh = d_snap.get("last_hidden")
            if lh is not None:
                tensors["d.last_hidden"] = mx.contiguous(lh)
            d_meta = {
                "kind": "eagle3",
                "seen": d_seen,
                "n_layers": n_layers,
                "delta_kv": delta_d,
                "has_last_hidden": lh is not None,
            }

    return tensors, {"target": t_meta, "drafter": d_meta}


def _restore_qwen4_chain(chain: list[tuple[dict[str, Any], Path]]) -> dict[str, Any]:
    """Reconstruct `{"target": ..., "drafter": ...}` from a `[base, delta1, ...]` disk chain."""
    loaded = [mx.load(str(tp)) for _, tp in chain]
    t_snap = _restore_qwen4_cache_part("t", [m["target"] for m, _ in chain], loaded)

    leaf_d = chain[-1][0].get("drafter")
    d_snap: dict[str, Any] | None = None
    if leaf_d is not None:
        if leaf_d.get("kind") == "native_mtp":
            d_snap = _restore_qwen4_cache_part("d", [m["drafter"] for m, _ in chain], loaded)
        elif leaf_d.get("kind") == "eagle3":
            n_layers = int(leaf_d["n_layers"])
            ks, vs = [], []
            for i in range(n_layers):
                k_parts, v_parts = [], []
                for (m, _), ts in zip(chain, loaded):
                    dm = m.get("drafter") or {}
                    if int(dm.get("delta_kv", 0)) == 0:
                        k_parts.clear()
                        v_parts.clear()
                    if f"d.k.{i}" in ts:
                        k_parts.append(ts[f"d.k.{i}"])
                        v_parts.append(ts[f"d.v.{i}"])
                ks.append(k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2))
                vs.append(v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2))
            lh = loaded[-1]["d.last_hidden"] if leaf_d.get("has_last_hidden") else None
            d_snap = {"seen": int(leaf_d["seen"]), "last_hidden": lh, "k": ks, "v": vs}

    snap = {"target": t_snap, "drafter": d_snap}
    mx.eval(snap)
    return snap


def _plan_qwen4_cache_stream(
    prefix: str,
    cache_obj: Any,
    parent_meta: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Any]], dict[str, Any]]:
    """Build lazy 1-tensor-at-a-time streaming specs directly from live `Qwen4CacheMLX` / `Qwen4NativeMTPCacheMLX`."""
    specs: list[tuple[str, tuple[int, ...], Any, Any]] = []
    seen = int(cache_obj.seen_tokens)
    p_seen = int(parent_meta["seen_tokens"]) if parent_meta is not None else 0
    delta_kv = p_seen if (0 < p_seen <= seen) else 0

    kv_layers: dict[str, list[int]] = {}
    empty_kv: dict[str, list[Any]] = {}
    for name in QWEN4_KV_NAMES:
        d = getattr(cache_obj, name) or {}
        layers = sorted(int(k) for k in d.keys())
        kv_layers[name] = layers
        for li in layers:
            arr = d[li]
            if seen > delta_kv:
                shp = (int(arr.shape[0]), int(arr.shape[1]), seen - delta_kv, int(arr.shape[3]))
                specs.append((f"{prefix}.{name}.{li}", shp, arr.dtype, lambda a=arr, s=delta_kv, e=seen: a[:, :, s:e]))
            elif seen == 0:
                empty_kv[f"{name}.{li}"] = [[int(arr.shape[0]), int(arr.shape[1]), 0, int(arr.shape[3])], str(arr.dtype)]

    cmp_d = cache_obj.qsa_k_cmp or {}
    cmp_layers = sorted(int(k) for k in cmp_d.keys())
    gs = int(cache_obj.cfg.indexer_compress_ratio)
    cur_groups = seen // gs if cmp_layers else 0
    p_groups = int(parent_meta.get("cmp_groups", 0)) if parent_meta is not None else 0
    delta_cmp = p_groups if (0 < p_groups <= cur_groups) else 0
    empty_cmp: dict[str, list[Any]] = {}
    for li in cmp_layers:
        arr = cmp_d[li]
        if cur_groups > delta_cmp:
            shp = (int(arr.shape[0]), cur_groups - delta_cmp, int(arr.shape[2]))
            specs.append((f"{prefix}.qsa_k_cmp.{li}", shp, arr.dtype, lambda a=arr, s=delta_cmp, e=cur_groups: a[:, s:e]))
        elif cur_groups == 0:
            empty_cmp[str(li)] = [[int(arr.shape[0]), 0, int(arr.shape[2])], str(arr.dtype)]

    fixed_layers: dict[str, list[int]] = {}
    fixed_nones: dict[str, list[int]] = {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d = getattr(cache_obj, name) or {}
        present, nones = [], []
        for li in sorted(int(k) for k in d.keys()):
            arr = d[li]
            if arr is None:
                nones.append(li)
            else:
                present.append(li)
                specs.append((f"{prefix}.{name}.{li}", tuple(int(x) for x in arr.shape), arr.dtype, lambda a=arr: a))
        fixed_layers[name] = present
        if nones:
            fixed_nones[name] = nones

    ple_ctx_meta = {
        str(int(li)): (None if v is None else np.asarray(v, dtype=np.int64).tolist())
        for li, v in (cache_obj.ple_ctx or {}).items()
    }

    meta: dict[str, Any] = {
        "seen": seen,
        "seen_tokens": seen,
        "rope_delta": int(cache_obj.rope_delta),
        "kv_mode": str(cache_obj.kv_mode),
        "delta_kv": delta_kv,
        "cmp_groups": cur_groups,
        "delta_cmp": delta_cmp,
        "kv_layers": kv_layers,
        "cmp_layers": cmp_layers,
        "fixed_layers": fixed_layers,
        "ple_ctx": ple_ctx_meta,
    }
    if empty_kv:
        meta["empty_kv"] = empty_kv
    if empty_cmp:
        meta["empty_cmp"] = empty_cmp
    if fixed_nones:
        meta["fixed_nones"] = fixed_nones

    if hasattr(cache_obj, "raw_history"):
        rh = cache_obj.raw_history
        meta["has_raw_history"] = rh is not None
        if rh is not None:
            rh_len = seen
            p_rh = int(parent_meta.get("raw_history_len", 0)) if (parent_meta and parent_meta.get("has_raw_history")) else 0
            delta_rh = p_rh if (0 < p_rh <= rh_len) else 0
            meta["raw_history_len"] = rh_len
            meta["delta_rh"] = delta_rh
            if rh_len > delta_rh:
                shp = (int(rh.shape[0]), rh_len - delta_rh, int(rh.shape[2]))
                specs.append((f"{prefix}.raw_history", shp, rh.dtype, lambda a=rh, s=delta_rh, e=rh_len: a[:, s:e]))
            elif rh_len == 0:
                meta["empty_rh"] = [[int(rh.shape[0]), 0, int(rh.shape[2])], str(rh.dtype)]
    if hasattr(cache_obj, "last_hidden"):
        lh = cache_obj.last_hidden
        meta["has_last_hidden"] = lh is not None
        if lh is not None:
            specs.append((f"{prefix}.last_hidden", tuple(int(x) for x in lh.shape), lh.dtype, lambda a=lh: a))

    return specs, meta


def _stream_restore_qwen4_cache_into(
    prefix: str,
    target_cache: Any,
    chain_part_metas: list[dict[str, Any]],
    opened_files: list[tuple[Any, dict[str, Any], int]],
) -> None:
    """Restore a `[base, delta1, ...]` chain directly into `target_cache` one tensor at a time."""
    leaf_meta = chain_part_metas[-1]
    if str(leaf_meta["kv_mode"]) != str(target_cache.kv_mode):
        raise ValueError("Qwen4 snapshot KV mode differs from the active cache")
    seen = int(leaf_meta["seen_tokens"])
    gs = int(target_cache.cfg.indexer_compress_ratio)
    target_cache.cap = max(target_cache.cap, ((seen + gs - 1) // gs) * gs)
    cap = target_cache.cap

    def _restore_grow_tensor(tk: str, delta_field: str, axis: int, total_cap: int, empty_spec: list[Any] | None) -> mx.array:
        base_idx = 0
        for idx, pm in enumerate(chain_part_metas):
            if int(pm.get(delta_field, 0)) == 0:
                base_idx = idx
        buf = None
        for pm, (fh, hdr, dbase) in zip(chain_part_metas[base_idx:], opened_files[base_idx:]):
            if tk not in hdr:
                continue
            part = _read_safetensors_tensor(fh, hdr, dbase, tk)
            if buf is None:
                shp = list(part.shape)
                shp[axis] = total_cap
                buf = mx.zeros(tuple(shp), dtype=part.dtype)
            st = int(pm.get(delta_field, 0))
            slen = int(part.shape[axis])
            if axis == 2:
                buf[:, :, st : st + slen] = part
            else:
                buf[:, st : st + slen] = part
            mx.eval(buf)
            del part
        if buf is None and empty_spec is not None:
            shp, dt = list(empty_spec[0]), _mx_dtype_from_str(empty_spec[1])
            shp[axis] = total_cap
            buf = mx.zeros(tuple(shp), dtype=dt)
            mx.eval(buf)
        if buf is None:
            raise KeyError(f"Missing tensor {tk} in disk prompt cache chain")
        return buf

    empty_kv = leaf_meta.get("empty_kv") or {}
    for name in QWEN4_KV_NAMES:
        d: dict[int, mx.array] = {}
        for li in leaf_meta["kv_layers"].get(name, ()):
            d[int(li)] = _restore_grow_tensor(f"{prefix}.{name}.{li}", "delta_kv", 2, cap, empty_kv.get(f"{name}.{li}"))
        setattr(target_cache, name, d)

    empty_cmp = leaf_meta.get("empty_cmp") or {}
    cmp_d: dict[int, mx.array] = {}
    for li in leaf_meta.get("cmp_layers", ()):
        cmp_d[int(li)] = _restore_grow_tensor(f"{prefix}.qsa_k_cmp.{li}", "delta_cmp", 1, cap // gs, empty_cmp.get(str(li)))
    target_cache.qsa_k_cmp = cmp_d

    leaf_fh, leaf_hdr, leaf_dbase = opened_files[-1]
    fixed_nones = leaf_meta.get("fixed_nones") or {}
    for name in ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv"):
        d_f: dict[int, mx.array | None] = {}
        for li in leaf_meta["fixed_layers"].get(name, ()):
            arr = _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, f"{prefix}.{name}.{li}")
            mx.eval(arr)
            d_f[int(li)] = arr
        for li in fixed_nones.get(name, ()):
            d_f[int(li)] = None
        setattr(target_cache, name, d_f)

    target_cache.ple_ctx = {
        int(k): (None if v is None else np.asarray(v, dtype=np.int64))
        for k, v in (leaf_meta.get("ple_ctx") or {}).items()
    }
    target_cache.seen_tokens = seen
    target_cache.rope_delta = int(leaf_meta.get("rope_delta", 0))
    target_cache.clear_verify_history()

    if "has_raw_history" in leaf_meta:
        if leaf_meta["has_raw_history"]:
            target_cache.raw_history = _restore_grow_tensor(f"{prefix}.raw_history", "delta_rh", 1, cap, leaf_meta.get("empty_rh"))
        else:
            target_cache.raw_history = None
    if "has_last_hidden" in leaf_meta:
        if leaf_meta["has_last_hidden"]:
            lh = _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, f"{prefix}.last_hidden")
            mx.eval(lh)
            target_cache.last_hidden = lh
        else:
            target_cache.last_hidden = None


class Qwen4PromptCache(CudaPromptCache):
    """In-memory and atomic delta-saved streaming disk prefix cache for Qwen4 MLX."""

    def __init__(
        self,
        max_entries: int = 2,
        min_tokens: int = 256,
        cache_dir: str | Path | None = None,
        max_disk_gb: float = 20.0,
        min_disk_grow: int = 1,
    ):
        super().__init__(
            max_entries=max_entries,
            min_tokens=min_tokens,
            cache_dir=cache_dir,
            max_disk_gb=max_disk_gb,
        )
        self.min_disk_grow = int(max(1, min_disk_grow))
        self._disk_index: dict[str, dict[str, Any]] = {}
        if self.cache_dir is not None:
            self._load_disk_index()

    def _meta_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{eid}.meta.json"

    def _tensor_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{eid}.safetensors"

    def _load_disk_index(self) -> None:
        assert self.cache_dir is not None
        self._disk_index = sweep_disk_cache_index(
            self.cache_dir, prefix="qwen4_", format_version=CACHE_FORMAT_VERSION,
        )

    def _resolve_chain(self, eid: str) -> list[tuple[dict[str, Any], Path]] | None:
        assert self.cache_dir is not None
        return resolve_delta_chain(self._disk_index, self.cache_dir, eid)

    def _best_disk_prefix(
        self, ids: list[int], disk_key: str, *, strict: bool = True,
    ) -> dict[str, Any] | None:
        assert self.cache_dir is not None
        return best_disk_prefix(self._disk_index, self.cache_dir, ids, disk_key, strict=strict)

    def _prune_superseded(self, new_eid: str) -> None:
        if self.cache_dir is None:
            return
        prune_superseded_chains(self._disk_index, self.cache_dir, new_eid)

    def _evict_disk(self) -> None:
        if self.cache_dir is None:
            return
        evict_disk_lru(self._disk_index, self.cache_dir, self.max_disk_bytes)

    def match(
        self,
        ids: Sequence[int],
        model_key: str = "",
        *,
        disk_key: str | None = None,
    ) -> tuple[list[int], dict] | None:
        ids_l = list(ids)
        mem_best = None
        for e in self._entries:
            n = len(e["tokens"])
            if e["model_key"] == model_key and n < len(ids_l) and (mem_best is None or n > len(mem_best["tokens"])):
                if ids_l[:n] == e["tokens"]:
                    mem_best = e

        if self.cache_dir is not None:
            dkey = disk_key if disk_key is not None else model_key
            disk_meta = self._best_disk_prefix(ids_l, dkey, strict=True)
            if disk_meta is not None and (mem_best is None or len(disk_meta["tokens"]) > len(mem_best["tokens"])):
                chain = self._resolve_chain(disk_meta["id"])
                if chain is not None:
                    try:
                        snap = _restore_qwen4_chain(chain)
                    except Exception as e:
                        print(f"[Qwen4PromptCache] failed to restore {disk_meta['id']}: {e}", file=sys.stderr, flush=True)
                    else:
                        disk_meta["used_at"] = time.time()
                        try:
                            _atomic_write_json(self._meta_path(disk_meta["id"]), disk_meta)
                        except OSError:
                            pass
                        toks = list(disk_meta["tokens"])
                        if self.max_entries > 0:
                            self._clock += 1
                            self._entries.append({"tokens": toks, "state": snap, "model_key": model_key, "used": self._clock})
                            self._entries.sort(key=lambda e: e["used"], reverse=True)
                            del self._entries[self.max_entries :]
                        return toks, snap

        if mem_best is not None:
            self._clock += 1
            mem_best["used"] = self._clock
            return mem_best["tokens"], mem_best["state"]
        return None

    def store(
        self,
        tokens: Sequence[int],
        state: dict,
        model_key: str = "",
        *,
        disk_key: str | None = None,
    ) -> None:
        toks = [int(t) for t in tokens]
        if len(toks) < self.min_tokens:
            return
        if self.max_entries > 0:
            n = len(toks)
            self._entries = [
                e for e in self._entries
                if not (e["model_key"] == model_key and len(e["tokens"]) <= n and toks[: len(e["tokens"])] == e["tokens"])
            ]
            self._clock += 1
            self._entries.append({"tokens": toks, "state": state, "model_key": model_key, "used": self._clock})
            self._entries.sort(key=lambda e: e["used"], reverse=True)
            del self._entries[self.max_entries :]

        if self.cache_dir is None:
            return
        dkey = disk_key if disk_key is not None else model_key
        existing = self._best_disk_prefix(toks, dkey, strict=False)
        if existing is not None and len(existing["tokens"]) == len(toks):
            return
        if existing is not None and (len(toks) - len(existing["tokens"])) < self.min_disk_grow:
            return
        parent_meta = None
        chain_depth = 0
        if existing is not None:
            chain = self._resolve_chain(existing["id"])
            if chain is not None and len(chain) < MAX_QWEN4_DELTA_CHAIN:
                parent_meta = existing
                chain_depth = len(chain)
        try:
            tensors, extra = _serialize_qwen4_snapshot(state, parent_meta=parent_meta)
            eid = f"qwen4_{int(time.time())}_{uuid4().hex[:8]}"
            n_bytes = _atomic_save_mlx(self._tensor_path(eid), tensors)
            meta = {
                "version": CACHE_FORMAT_VERSION,
                "id": eid,
                "disk_key": dkey,
                "parent_id": parent_meta["id"] if parent_meta is not None else None,
                "chain_depth": chain_depth,
                "tokens": toks,
                "bytes": int(n_bytes),
                "used_at": time.time(),
                **extra,
            }
            _atomic_write_json(self._meta_path(eid), meta)
            self._disk_index[eid] = meta
            if parent_meta is None:
                self._prune_superseded(eid)
            self._evict_disk()
        except Exception as e:
            print(f"[Qwen4PromptCache] save skipped: {e}", file=sys.stderr, flush=True)

    def match_into_caches(
        self,
        ids: Sequence[int],
        cache: Any,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
    ) -> int:
        """Stream-restore best matching disk prefix directly into `cache` and `d_kv`."""
        if self.cache_dir is None:
            hit = self.match(ids, model_key=model_key, disk_key=disk_key)
            if hit is None:
                return 0
            tokens, snap = hit
            cache.restore_from_snapshot(snap["target"])
            if d_kv is not None:
                d_kv.restore_from_snapshot(snap["drafter"])
            return len(tokens)
        ids_l = list(ids)
        dkey = disk_key if disk_key is not None else model_key
        disk_meta = self._best_disk_prefix(ids_l, dkey, strict=True)
        if disk_meta is None:
            return 0
        chain = self._resolve_chain(disk_meta["id"])
        if chain is None:
            return 0
        opened: list[tuple[Any, dict[str, Any], int]] = []
        try:
            for _, tp in chain:
                opened.append(_open_safetensors_header(tp))
            _stream_restore_qwen4_cache_into("t", cache, [m["target"] for m, _ in chain], opened)
            leaf_d = chain[-1][0].get("drafter")
            if d_kv is not None and leaf_d is not None:
                if leaf_d.get("kind") == "native_mtp":
                    _stream_restore_qwen4_cache_into("d", d_kv, [m["drafter"] for m, _ in chain], opened)
                elif leaf_d.get("kind") == "eagle3":
                    d_seen = int(leaf_d["seen"])
                    d_kv.cap = max(d_kv.cap, d_seen)
                    n_layers = int(leaf_d["n_layers"])
                    base_idx = 0
                    for idx, (m, _) in enumerate(chain):
                        if int((m.get("drafter") or {}).get("delta_kv", 0)) == 0:
                            base_idx = idx
                    ks, vs = [], []
                    for i in range(n_layers):
                        kb = vb = None
                        for (m, _), (fh, hdr, dbase) in zip(chain[base_idx:], opened[base_idx:]):
                            if f"d.k.{i}" not in hdr:
                                continue
                            kp = _read_safetensors_tensor(fh, hdr, dbase, f"d.k.{i}")
                            vp = _read_safetensors_tensor(fh, hdr, dbase, f"d.v.{i}")
                            if kb is None:
                                kb = mx.zeros((kp.shape[0], kp.shape[1], d_kv.cap, kp.shape[3]), dtype=kp.dtype)
                                vb = mx.zeros((vp.shape[0], vp.shape[1], d_kv.cap, vp.shape[3]), dtype=vp.dtype)
                            st = int((m.get("drafter") or {}).get("delta_kv", 0))
                            kb[:, :, st : st + kp.shape[2]] = kp
                            vb[:, :, st : st + vp.shape[2]] = vp
                            mx.eval(kb, vb)
                            del kp, vp
                        ks.append(kb)
                        vs.append(vb)
                    d_kv.k = ks
                    d_kv.v = vs
                    d_kv.seen = d_seen
                    lfh, lhdr, ldbase = opened[-1]
                    if leaf_d.get("has_last_hidden"):
                        lh = _read_safetensors_tensor(lfh, lhdr, ldbase, "d.last_hidden")
                        mx.eval(lh)
                        d_kv.last_hidden = lh
                    else:
                        d_kv.last_hidden = None
        except Exception as e:
            print(f"[Qwen4PromptCache] streaming restore failed for {disk_meta['id']}: {e}", file=sys.stderr, flush=True)
            cache.clear()
            if d_kv is not None:
                d_kv.clear()
            return 0
        finally:
            for fh, _, _ in opened:
                fh.close()
        disk_meta["used_at"] = time.time()
        try:
            _atomic_write_json(self._meta_path(disk_meta["id"]), disk_meta)
        except OSError:
            pass
        return len(disk_meta["tokens"])

    def store_from_caches(
        self,
        tokens: Sequence[int],
        cache: Any,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
    ) -> None:
        """Stream-save directly from live `cache` and `d_kv` one tensor at a time."""
        toks = [int(t) for t in tokens]
        if self.cache_dir is None or len(toks) < self.min_tokens:
            return
        dkey = disk_key if disk_key is not None else model_key
        existing = self._best_disk_prefix(toks, dkey, strict=False)
        if existing is not None and len(existing["tokens"]) == len(toks):
            return
        if existing is not None and (len(toks) - len(existing["tokens"])) < self.min_disk_grow:
            return
        parent_meta = None
        chain_depth = 0
        if existing is not None:
            chain = self._resolve_chain(existing["id"])
            if chain is not None and len(chain) < MAX_QWEN4_DELTA_CHAIN:
                parent_meta = existing
                chain_depth = len(chain)
        try:
            p_target = parent_meta.get("target") if parent_meta is not None else None
            specs, t_meta = _plan_qwen4_cache_stream("t", cache, parent_meta=p_target)
            d_meta: dict[str, Any] | None = None
            if d_kv is not None:
                if hasattr(d_kv, "kv_mode"):
                    p_drafter = (
                        parent_meta.get("drafter")
                        if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "native_mtp")
                        else None
                    )
                    d_specs, dm = _plan_qwen4_cache_stream("d", d_kv, parent_meta=p_drafter)
                    specs.extend(d_specs)
                    dm["kind"] = "native_mtp"
                    d_meta = dm
                else:
                    d_seen = int(d_kv.seen)
                    p_drafter = (
                        parent_meta.get("drafter")
                        if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "eagle3")
                        else None
                    )
                    p_d_seen = int(p_drafter["seen"]) if p_drafter is not None else 0
                    delta_d = p_d_seen if (0 < p_d_seen <= d_seen) else 0
                    n_layers = len(d_kv.k)
                    for i in range(n_layers):
                        if d_seen > delta_d:
                            ka, va = d_kv.k[i], d_kv.v[i]
                            specs.append((f"d.k.{i}", (int(ka.shape[0]), int(ka.shape[1]), d_seen - delta_d, int(ka.shape[3])), ka.dtype, lambda a=ka, s=delta_d, e=d_seen: a[:, :, s:e]))
                            specs.append((f"d.v.{i}", (int(va.shape[0]), int(va.shape[1]), d_seen - delta_d, int(va.shape[3])), va.dtype, lambda a=va, s=delta_d, e=d_seen: a[:, :, s:e]))
                    lh = d_kv.last_hidden
                    if lh is not None:
                        specs.append(("d.last_hidden", tuple(int(x) for x in lh.shape), lh.dtype, lambda a=lh: a))
                    d_meta = {
                        "kind": "eagle3",
                        "seen": d_seen,
                        "n_layers": n_layers,
                        "delta_kv": delta_d,
                        "has_last_hidden": lh is not None,
                    }
            eid = f"qwen4_{int(time.time())}_{uuid4().hex[:8]}"
            n_bytes = _atomic_save_mlx_streaming(self._tensor_path(eid), specs)
            meta = {
                "version": CACHE_FORMAT_VERSION,
                "id": eid,
                "disk_key": dkey,
                "parent_id": parent_meta["id"] if parent_meta is not None else None,
                "chain_depth": chain_depth,
                "tokens": toks,
                "bytes": int(n_bytes),
                "used_at": time.time(),
                "target": t_meta,
                "drafter": d_meta,
            }
            _atomic_write_json(self._meta_path(eid), meta)
            self._disk_index[eid] = meta
            if parent_meta is None:
                self._prune_superseded(eid)
            self._evict_disk()
        except Exception as e:
            print(f"[Qwen4PromptCache] streaming save skipped: {e}", file=sys.stderr, flush=True)


__all__ = [
    "MAX_QWEN4_DELTA_CHAIN",
    "QWEN4_KV_NAMES",
    "Qwen4PromptCache",
    "_atomic_save_mlx_streaming",
    "_mx_dtype_from_str",
    "_open_safetensors_header",
    "_plan_qwen4_cache_stream",
    "_qwen4_disk_fingerprint",
    "_read_safetensors_tensor",
    "_restore_qwen4_cache_part",
    "_restore_qwen4_chain",
    "_serialize_qwen4_cache_part",
    "_serialize_qwen4_snapshot",
    "_stream_restore_qwen4_cache_into",
]
