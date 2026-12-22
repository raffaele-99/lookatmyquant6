"""Disk-backed delta and streaming `.safetensors` prompt cache for Qwen4 MLX."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

import mlx.core as mx
import numpy as np

from ..common.safetensors_stream import (
    CACHE_FORMAT_VERSION,
    atomic_save_mlx as _atomic_save_mlx,
    atomic_save_mlx_streaming as _atomic_save_mlx_streaming,
    atomic_write_json as _atomic_write_json,
    atomic_write_staged_safetensors as _atomic_write_staged_safetensors,
    best_disk_prefix,
    evict_disk_lru,
    mx_dtype_from_str as _mx_dtype_from_str,
    open_safetensors_header as _open_safetensors_header,
    prune_superseded_chains,
    read_safetensors_tensor as _read_safetensors_tensor,
    resolve_delta_chain,
    stage_mlx_streaming as _stage_mlx_streaming,
    sweep_disk_cache_index,
)
from .live_kv import Qwen4SympQE8Layer

MAX_QWEN4_DELTA_CHAIN = 8
QWEN4_KV_NAMES = ("k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias")
QWEN4_FIXED_NAMES = ("qsa_k_raw", "gdn_conv", "gdn_rec", "ple_conv")
_RESTORE_EVAL_BATCH_BYTES = 64 * 1024 * 1024
DEFAULT_CHECKPOINT_INTERVAL = 512
DEFAULT_MAX_CHECKPOINTS = 4
DEFAULT_ASYNC_STAGE_BYTES = 192 * 1024 * 1024


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    """Return the exact longest common token prefix length using O(log N) slice comparisons."""
    hi = min(len(a), len(b))
    if hi == 0 or a[0] != b[0]:
        return 0
    if a[:hi] == b[:hi]:
        return hi
    lo = 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo + 1 if a[lo] == b[lo] else lo


def _capture_drafter_state(d_kv: Any | None) -> dict[str, Any] | None:
    """Capture tiny recurrent/anchor metadata for zero-copy live drafter rewind."""
    if d_kv is None:
        return None
    if getattr(d_kv, "is_dflash2_cache", False):
        return {
            "kind": "dflash2",
            "snap": d_kv.snapshot_cpu(),
        }
    lh = getattr(d_kv, "last_hidden", None)
    lh_copy = None if lh is None else mx.array(lh)
    if hasattr(d_kv, "clone_state"):
        return {
            "kind": "native_mtp",
            "state": d_kv.clone_state(),
            "last_hidden": lh_copy,
        }
    return {
        "kind": "eagle3",
        "seen": int(d_kv.seen),
        "last_hidden": lh_copy,
    }


def _restore_drafter_state(d_kv: Any | None, saved: dict[str, Any] | None) -> None:
    """Restore recurrent/anchor metadata on a live drafter cache during in-place rewind."""
    if d_kv is None or saved is None:
        return
    if saved["kind"] == "dflash2":
        d_kv.restore_from_snapshot(saved["snap"])
    elif saved["kind"] == "native_mtp":
        d_kv.restore_state(saved["state"])
        d_kv.last_hidden = saved["last_hidden"]
        d_kv._streaming = True
        d_kv.raw_history = None
        d_kv._anchor = None
    else:
        d_kv.seen = int(saved["seen"])
        d_kv.last_hidden = saved["last_hidden"]


def _qwen4_disk_fingerprint(model: Any, drafter: Any = None) -> str:
    """Stable disk cache key across server restarts for a Qwen4 model + KV mode + optional drafter."""
    p = Path(model.packed_dir).resolve()
    manifest = getattr(model, "manifest", None)
    ov_parts: tuple[tuple[str, int, int], ...] = ()
    if isinstance(manifest, dict) and manifest.get("weight_overlay") is not None:
        from .swift_overlay import overlay_fingerprint_parts

        ov_parts = tuple(overlay_fingerprint_parts(p, manifest))

    ple_dir = getattr(model, "ple_dir", None)
    ple_tag = str(Path(ple_dir).resolve()) if ple_dir is not None else ""
    ple_reader = getattr(model, "ple_reader", None)
    ple_identity = getattr(ple_reader, "cache_identity", None)
    ple_id_str = json.dumps(ple_identity, separators=(",", ":")) if ple_identity is not None else ""
    repack_cfg = getattr(model, "_repack_config", None)
    drafter_key = (
        (
            type(drafter).__name__,
            getattr(drafter, "_prefix_identity", None),
            str(Path(dp).resolve()) if (dp := getattr(drafter, "packed_dir", None)) is not None else None,
        )
        if drafter is not None
        else None
    )
    cache_key = (
        str(p),
        model.active_router_mode,
        model.kv_mode,
        ple_tag,
        ple_id_str,
        repack_cfg,
        ov_parts,
        drafter_key,
    )
    fp_cache = getattr(model, "_disk_fp_cache", None)
    if isinstance(fp_cache, dict) and cache_key in fp_cache:
        return fp_cache[cache_key]

    h = hashlib.sha256()
    h.update(str(p).encode())
    static_files = getattr(model, "_disk_fp_files", None)
    if not isinstance(static_files, dict) or static_files.get("dir") != str(p):
        blob = bytearray()
        for fname in ("manifest.json", "config.json"):
            fp = p / fname
            if fp.exists():
                blob.extend(fp.read_bytes())
        static_files = {"dir": str(p), "blob": bytes(blob)}
        try:
            model._disk_fp_files = static_files
        except Exception:
            pass
    h.update(static_files["blob"])
    for name, size, mtime_ns in ov_parts:
        h.update(f"|ov={name}:{size}:{mtime_ns}".encode())
    h.update(f"|router={model.active_router_mode}|kv={model.kv_mode}|ple={ple_tag}".encode())
    if ple_id_str:
        h.update(f"|ple_id={ple_id_str}".encode())
    if repack_cfg is not None:
        h.update(f"|repack={repack_cfg[0]},{repack_cfg[1]},{repack_cfg[2]}".encode())
    if drafter is not None:
        h.update(f"|drafter={type(drafter).__name__}".encode())
        if getattr(drafter, "is_dflash2", False):
            h.update(f"|dflash2_bits={getattr(drafter, 'bits', 8)}".encode())
        mtp_kv = getattr(drafter, "kv_mode", None)
        if mtp_kv:
            h.update(f"|mtp_kv={mtp_kv}".encode())
        dp = getattr(drafter, "packed_dir", None)
        if dp is not None:
            dp_res = Path(dp).resolve()
            h.update(str(dp_res).encode())
            for fname in ("manifest.json", "config.json", "meta.json"):
                dfp = dp_res / fname
                if dfp.exists():
                    h.update(dfp.read_bytes())
    else:
        h.update(b"|drafter=none")
    digest = h.hexdigest()[:24]
    if isinstance(fp_cache, dict):
        fp_cache[cache_key] = digest
    else:
        try:
            model._disk_fp_cache = {cache_key: digest}
        except Exception:
            pass
    return digest


def _append_delta_slice_spec(
    specs: list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]],
    empty_map: dict[str, list[Any]],
    *,
    tensor_key: str,
    empty_key: str,
    arr: mx.array,
    axis: int,
    start: int,
    end: int,
) -> None:
    """Append a lazy `[start:end]` slice along `axis` (1 or 2), or record empty metadata when `end == 0`."""
    if end > start:
        shp = list(int(x) for x in arr.shape)
        shp[axis] = end - start
        if axis == 2:
            producer = lambda a=arr, s=start, e=end: a[:, :, s:e]
        else:
            producer = lambda a=arr, s=start, e=end: a[:, s:e]
        specs.append((tensor_key, tuple(shp), arr.dtype, producer))
    elif end == 0:
        shp = [int(x) for x in arr.shape]
        shp[axis] = 0
        empty_map[empty_key] = [shp, str(arr.dtype)]


def _plan_qwen4_cache_part(
    prefix: str,
    source: Any,
    parent_meta: dict[str, Any] | None = None,
    *,
    from_live: bool,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    """Build lazy tensor specs + metadata from either a live `Qwen4CacheMLX` or a snapshot dict."""
    def _get(name: str, default: Any = None) -> Any:
        return getattr(source, name, default) if from_live else source.get(name, default)

    def _has(name: str) -> bool:
        return hasattr(source, name) if from_live else (name in source)

    specs: list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]] = []
    seen = int(_get("seen_tokens"))
    seen_field = seen if from_live else int(_get("seen"))
    live_kv_mode = str(_get("live_kv_mode", "off"))
    live_kv_dict = _get("live_kv") or {}
    p_seen = int(parent_meta["seen_tokens"]) if parent_meta is not None else 0
    delta_kv = 0 if live_kv_mode == "e8" else (p_seen if (0 < p_seen <= seen) else 0)

    kv_layers: dict[str, list[int]] = {}
    empty_kv: dict[str, list[Any]] = {}
    live_kv_meta: dict[str, Any] = {}
    if live_kv_mode == "e8":
        for name in QWEN4_KV_NAMES:
            kv_layers[name] = []
        for li in sorted(int(k) for k in live_kv_dict.keys()):
            lv = live_kv_dict[li]
            lv_obj = lv if isinstance(lv, Qwen4SympQE8Layer) else Qwen4SympQE8Layer.from_snapshot(lv)
            lv_tensors, lv_meta = lv_obj.export_state(f"{prefix}.lkv.{li}")
            live_kv_meta[str(li)] = lv_meta
            for tk, arr in lv_tensors.items():
                specs.append((tk, tuple(int(x) for x in arr.shape), arr.dtype, lambda a=arr: a))
    else:
        for name in QWEN4_KV_NAMES:
            d = _get(name) or {}
            layers = sorted(int(k) for k in d.keys())
            kv_layers[name] = layers
            for li in layers:
                _append_delta_slice_spec(
                    specs, empty_kv,
                    tensor_key=f"{prefix}.{name}.{li}", empty_key=f"{name}.{li}",
                    arr=d[li], axis=2, start=delta_kv, end=seen,
                )

    cmp_d = _get("qsa_k_cmp") or {}
    cmp_layers = sorted(int(k) for k in cmp_d.keys())
    if from_live:
        cur_groups = seen // int(source.cfg.indexer_compress_ratio) if cmp_layers else 0
    else:
        cur_groups = int(next(iter(cmp_d.values())).shape[1]) if cmp_layers else 0
    p_groups = int(parent_meta.get("cmp_groups", 0)) if parent_meta is not None else 0
    delta_cmp = p_groups if (0 < p_groups <= cur_groups) else 0
    empty_cmp: dict[str, list[Any]] = {}
    for li in cmp_layers:
        _append_delta_slice_spec(
            specs, empty_cmp,
            tensor_key=f"{prefix}.qsa_k_cmp.{li}", empty_key=str(li),
            arr=cmp_d[li], axis=1, start=delta_cmp, end=cur_groups,
        )

    fixed_layers: dict[str, list[int]] = {}
    fixed_nones: dict[str, list[int]] = {}
    for name in QWEN4_FIXED_NAMES:
        d = _get(name) or {}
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
        for li, v in (_get("ple_ctx") or {}).items()
    }

    meta: dict[str, Any] = {
        "seen": seen_field,
        "seen_tokens": seen,
        "rope_delta": int(_get("rope_delta", 0)),
        "kv_mode": str(_get("kv_mode")),
        "live_kv_mode": live_kv_mode,
        "delta_kv": delta_kv,
        "cmp_groups": cur_groups,
        "delta_cmp": delta_cmp,
        "kv_layers": kv_layers,
        "cmp_layers": cmp_layers,
        "fixed_layers": fixed_layers,
        "ple_ctx": ple_ctx_meta,
    }
    if live_kv_meta:
        meta["live_kv_meta"] = live_kv_meta
    if empty_kv:
        meta["empty_kv"] = empty_kv
    if empty_cmp:
        meta["empty_cmp"] = empty_cmp
    if fixed_nones:
        meta["fixed_nones"] = fixed_nones

    if _has("raw_history"):
        rh = _get("raw_history")
        meta["has_raw_history"] = rh is not None
        if rh is not None:
            rh_len = seen if from_live else int(rh.shape[1])
            p_rh = int(parent_meta.get("raw_history_len", 0)) if (parent_meta and parent_meta.get("has_raw_history")) else 0
            delta_rh = p_rh if (0 < p_rh <= rh_len) else 0
            meta["raw_history_len"] = rh_len
            meta["delta_rh"] = delta_rh
            empty_rh: dict[str, list[Any]] = {}
            _append_delta_slice_spec(
                specs, empty_rh,
                tensor_key=f"{prefix}.raw_history", empty_key="rh",
                arr=rh, axis=1, start=delta_rh, end=rh_len,
            )
            if "rh" in empty_rh:
                meta["empty_rh"] = empty_rh["rh"]
    if _has("last_hidden"):
        lh = _get("last_hidden")
        meta["has_last_hidden"] = lh is not None
        if lh is not None:
            specs.append((f"{prefix}.last_hidden", tuple(int(x) for x in lh.shape), lh.dtype, lambda a=lh: a))

    return specs, meta


def _plan_eagle3_part(
    d_src: Any,
    parent_meta: dict[str, Any] | None,
    *,
    from_live: bool,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    """Build lazy tensor specs + metadata for an Eagle-3 drafter cache or snapshot."""
    d_seen = int(d_src.seen if from_live else d_src["seen"])
    ks = d_src.k if from_live else d_src["k"]
    vs = d_src.v if from_live else d_src["v"]
    lh = d_src.last_hidden if from_live else d_src.get("last_hidden")
    p_drafter = (
        parent_meta.get("drafter")
        if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "eagle3")
        else None
    )
    p_d_seen = int(p_drafter["seen"]) if p_drafter is not None else 0
    delta_d = p_d_seen if (0 < p_d_seen <= d_seen) else 0
    n_layers = len(ks)
    specs: list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]] = []
    empty_kv: dict[str, list[Any]] = {}
    for i in range(n_layers):
        _append_delta_slice_spec(
            specs, empty_kv,
            tensor_key=f"d.k.{i}", empty_key=f"k.{i}",
            arr=ks[i], axis=2, start=delta_d, end=d_seen,
        )
        _append_delta_slice_spec(
            specs, empty_kv,
            tensor_key=f"d.v.{i}", empty_key=f"v.{i}",
            arr=vs[i], axis=2, start=delta_d, end=d_seen,
        )
    if lh is not None:
        specs.append(("d.last_hidden", tuple(int(x) for x in lh.shape), lh.dtype, lambda a=lh: a))
    d_meta: dict[str, Any] = {
        "kind": "eagle3",
        "seen": d_seen,
        "n_layers": n_layers,
        "delta_kv": delta_d,
        "has_last_hidden": lh is not None,
    }
    if empty_kv:
        d_meta["empty_kv"] = empty_kv
    return specs, d_meta


def _plan_dflash2_part(
    d_src: Any,
    *,
    from_live: bool,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    """Build lazy tensor specs + metadata for a bounded sliding-window DFlash2 drafter cache."""
    if from_live:
        d_seen = int(d_src.seen)
        rope_delta = int(getattr(d_src, "rope_delta", 0))
        window = int(getattr(d_src, "window", 2048))
        ks, vs = d_src._chronological_slices()
    else:
        d_seen = int(d_src["seen"])
        rope_delta = int(d_src.get("rope_delta", 0))
        window = int(d_src.get("window", 2048))
        ks = d_src["k"]
        vs = d_src["v"]
    n_layers = len(ks)
    specs: list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]] = []
    empty_kv: dict[str, list[Any]] = {}
    for i in range(n_layers):
        for tag, arr in (("k", ks[i]), ("v", vs[i])):
            if int(arr.shape[2]) > 0:
                specs.append((f"d.{tag}.{i}", tuple(int(x) for x in arr.shape), arr.dtype, lambda a=arr: a))
            else:
                empty_kv[f"{tag}.{i}"] = [[int(x) for x in arr.shape], str(arr.dtype)]
    d_meta: dict[str, Any] = {
        "kind": "dflash2",
        "seen": d_seen,
        "rope_delta": rope_delta,
        "window": window,
        "n_layers": n_layers,
    }
    if empty_kv:
        d_meta["empty_kv"] = empty_kv
    return specs, d_meta


def _plan_qwen4_pair(
    target_src: Any,
    drafter_src: Any | None,
    parent_meta: dict[str, Any] | None,
    *,
    from_live: bool,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    p_target = parent_meta.get("target") if parent_meta is not None else None
    specs, t_meta = _plan_qwen4_cache_part("t", target_src, parent_meta=p_target, from_live=from_live)
    d_meta: dict[str, Any] | None = None
    if drafter_src is not None:
        is_dflash2 = (
            bool(getattr(drafter_src, "is_dflash2_cache", False))
            if from_live
            else (drafter_src.get("kind") == "dflash2")
        )
        is_native = hasattr(drafter_src, "kv_mode") if from_live else ("kv_mode" in drafter_src)
        if is_dflash2:
            d_specs, d_meta = _plan_dflash2_part(drafter_src, from_live=from_live)
            specs.extend(d_specs)
        elif is_native:
            p_drafter = (
                parent_meta.get("drafter")
                if (parent_meta is not None and (parent_meta.get("drafter") or {}).get("kind") == "native_mtp")
                else None
            )
            d_specs, dm = _plan_qwen4_cache_part("d", drafter_src, parent_meta=p_drafter, from_live=from_live)
            specs.extend(d_specs)
            dm["kind"] = "native_mtp"
            d_meta = dm
        else:
            d_specs, d_meta = _plan_eagle3_part(drafter_src, parent_meta, from_live=from_live)
            specs.extend(d_specs)
    return specs, {"target": t_meta, "drafter": d_meta}


def _serialize_qwen4_cache_part(
    prefix: str,
    snap: dict[str, Any],
    parent_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Serialise a `Qwen4CacheMLX` (or `Qwen4NativeMTPCacheMLX`) snapshot with optional KV delta slicing."""
    specs, meta = _plan_qwen4_cache_part(prefix, snap, parent_meta=parent_meta, from_live=False)
    tensors = {name: mx.contiguous(producer()) for name, _shp, _dt, producer in specs}
    return tensors, meta


def _plan_qwen4_cache_stream(
    prefix: str,
    cache_obj: Any,
    parent_meta: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    """Build lazy 1-tensor-at-a-time streaming specs directly from live `Qwen4CacheMLX` / `Qwen4NativeMTPCacheMLX`."""
    return _plan_qwen4_cache_part(prefix, cache_obj, parent_meta=parent_meta, from_live=True)


def _serialize_qwen4_snapshot(
    snap: dict[str, Any],
    parent_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Serialise `{"target": ..., "drafter": ...}` into `(tensors, meta_fields)` with delta support."""
    specs, extra = _plan_qwen4_pair(snap["target"], snap.get("drafter"), parent_meta, from_live=False)
    tensors = {name: mx.contiguous(producer()) for name, _shp, _dt, producer in specs}
    return tensors, extra


def _restore_qwen4_cache_part(
    prefix: str,
    chain_part_metas: list[dict[str, Any]],
    chain_tensors: list[dict[str, mx.array]],
) -> dict[str, Any]:
    """Reconstruct a `Qwen4CacheMLX` (or `Qwen4NativeMTPCacheMLX`) snapshot from a `[base, delta1, ...]` chain."""
    leaf_meta = chain_part_metas[-1]
    leaf_tensors = chain_tensors[-1]
    live_kv_mode = str(leaf_meta.get("live_kv_mode", "off"))
    snap: dict[str, Any] = {
        "seen": int(leaf_meta["seen"]),
        "seen_tokens": int(leaf_meta["seen_tokens"]),
        "rope_delta": int(leaf_meta.get("rope_delta", 0)),
        "kv_mode": str(leaf_meta["kv_mode"]),
        "live_kv_mode": live_kv_mode,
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

    if live_kv_mode == "e8":
        for name in QWEN4_KV_NAMES:
            snap[name] = {}
        lkv_meta = leaf_meta.get("live_kv_meta") or {}
        snap["live_kv"] = {
            int(li): Qwen4SympQE8Layer.from_state(f"{prefix}.lkv.{li}", leaf_tensors, lmeta).snapshot_cpu()
            for li, lmeta in lkv_meta.items()
        }
    else:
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
    for name in QWEN4_FIXED_NAMES:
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


def _restore_qwen4_chain(chain: list[tuple[dict[str, Any], Path]]) -> dict[str, Any]:
    """Reconstruct `{"target": ..., "drafter": ...}` from a `[base, delta1, ...]` disk chain."""
    loaded = [mx.load(str(tp)) for _, tp in chain]
    t_snap = _restore_qwen4_cache_part("t", [m["target"] for m, _ in chain], loaded)

    leaf_d = chain[-1][0].get("drafter")
    d_snap: dict[str, Any] | None = None
    if leaf_d is not None:
        if leaf_d.get("kind") == "dflash2":
            n_layers = int(leaf_d["n_layers"])
            empty_kv = leaf_d.get("empty_kv") or {}
            leaf_ts = loaded[-1]
            ks, vs = [], []
            for i in range(n_layers):
                for tag, out_list in (("k", ks), ("v", vs)):
                    tk = f"d.{tag}.{i}"
                    if tk in leaf_ts:
                        out_list.append(leaf_ts[tk])
                    elif f"{tag}.{i}" in empty_kv:
                        shp, dt = empty_kv[f"{tag}.{i}"]
                        out_list.append(mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt)))
                    else:
                        raise KeyError(f"Missing DFlash2 KV tensor {tk} in disk prompt cache")
            d_snap = {
                "kind": "dflash2",
                "seen": int(leaf_d["seen"]),
                "rope_delta": int(leaf_d.get("rope_delta", 0)),
                "window": int(leaf_d.get("window", 2048)),
                "k": ks,
                "v": vs,
            }
        elif leaf_d.get("kind") == "native_mtp":
            d_snap = _restore_qwen4_cache_part("d", [m["drafter"] for m, _ in chain], loaded)
        elif leaf_d.get("kind") == "eagle3":
            n_layers = int(leaf_d["n_layers"])
            empty_kv = leaf_d.get("empty_kv") or {}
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
                if not k_parts:
                    if f"k.{i}" in empty_kv and f"v.{i}" in empty_kv:
                        kshp, kdt = empty_kv[f"k.{i}"]
                        vshp, vdt = empty_kv[f"v.{i}"]
                        ks.append(mx.zeros(tuple(kshp), dtype=_mx_dtype_from_str(kdt)))
                        vs.append(mx.zeros(tuple(vshp), dtype=_mx_dtype_from_str(vdt)))
                    else:
                        raise KeyError(f"Missing Eagle-3 KV tensor d.k.{i} in disk prompt cache chain")
                else:
                    ks.append(k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2))
                    vs.append(v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2))
            lh = loaded[-1]["d.last_hidden"] if leaf_d.get("has_last_hidden") else None
            d_snap = {"seen": int(leaf_d["seen"]), "last_hidden": lh, "k": ks, "v": vs}

    snap = {"target": t_snap, "drafter": d_snap}
    mx.eval(snap)
    return snap


def _stream_restore_grow_tensor(
    chain_part_metas: list[dict[str, Any]],
    opened_files: list[tuple[Any, dict[str, Any], int]],
    tk: str,
    delta_field: str,
    axis: int,
    total_cap: int,
    empty_spec: list[Any] | None,
) -> mx.array:
    """Build one lazy growable tensor along `axis` (1 or 2) from a delta chain into `total_cap`."""
    base_idx = 0
    for idx, pm in enumerate(chain_part_metas):
        if int(pm.get(delta_field, 0)) == 0:
            base_idx = idx

    parts: list[mx.array] = []
    offsets: list[int] = []
    filled = 0
    contiguous = True
    for pm, (fh, hdr, dbase) in zip(chain_part_metas[base_idx:], opened_files[base_idx:]):
        if tk not in hdr:
            continue
        part = _read_safetensors_tensor(fh, hdr, dbase, tk)
        st = int(pm.get(delta_field, 0))
        if st != filled:
            contiguous = False
        parts.append(part)
        offsets.append(st)
        filled += int(part.shape[axis])

    if not parts:
        if empty_spec is not None:
            shp, dt = list(empty_spec[0]), _mx_dtype_from_str(empty_spec[1])
            shp[axis] = total_cap
            return mx.zeros(tuple(shp), dtype=dt)
        raise KeyError(f"Missing tensor {tk} in disk prompt cache chain")

    if contiguous:
        if len(parts) == 1 and filled == total_cap:
            return parts[0]
        if filled < total_cap:
            pad_shp = list(parts[0].shape)
            pad_shp[axis] = total_cap - filled
            parts.append(mx.zeros(tuple(pad_shp), dtype=parts[0].dtype))
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=axis)

    # Defensive fallback for non-contiguous/overlapping delta offsets.
    shp = list(parts[0].shape)
    shp[axis] = total_cap
    buf = mx.zeros(tuple(shp), dtype=parts[0].dtype)
    for st, part in zip(offsets, parts):
        slen = int(part.shape[axis])
        if axis == 2:
            buf[:, :, st : st + slen] = part
        else:
            buf[:, st : st + slen] = part
    return buf


def _stream_restore_qwen4_cache_into(
    prefix: str,
    target_cache: Any,
    chain_part_metas: list[dict[str, Any]],
    opened_files: list[tuple[Any, dict[str, Any], int]],
) -> None:
    """Restore a `[base, delta1, ...]` chain into `target_cache` with single-concat and bounded batched eval."""
    leaf_meta = chain_part_metas[-1]
    if str(leaf_meta["kv_mode"]) != str(target_cache.kv_mode):
        raise ValueError("Qwen4 snapshot KV mode differs from the active cache")
    seen = int(leaf_meta["seen_tokens"])
    gs = int(target_cache.cfg.indexer_compress_ratio)
    target_cache.cap = max(target_cache.cap, ((seen + gs - 1) // gs) * gs)
    cap = target_cache.cap

    pending_eval: list[mx.array] = []
    pending_bytes = 0

    def _queue_eval(arr: mx.array) -> None:
        nonlocal pending_bytes
        pending_eval.append(arr)
        pending_bytes += int(arr.nbytes)
        if pending_bytes >= _RESTORE_EVAL_BATCH_BYTES:
            mx.eval(*pending_eval)
            pending_eval.clear()
            pending_bytes = 0

    leaf_fh, leaf_hdr, leaf_dbase = opened_files[-1]
    live_kv_mode = str(leaf_meta.get("live_kv_mode", "off"))
    if live_kv_mode == "e8":
        target_cache.live_kv_mode = "e8"
        for name in QWEN4_KV_NAMES:
            setattr(target_cache, name, {})
        lkv_meta = leaf_meta.get("live_kv_meta") or {}
        lkv_restored: dict[int, Qwen4SympQE8Layer] = {}
        for li_str, lmeta in lkv_meta.items():
            pref_li = f"{prefix}.lkv.{li_str}."
            t_dict = {
                tk: _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, tk)
                for tk in leaf_hdr
                if tk.startswith(pref_li)
            }
            for arr in t_dict.values():
                _queue_eval(arr)
            lkv_restored[int(li_str)] = Qwen4SympQE8Layer.from_state(f"{prefix}.lkv.{li_str}", t_dict, lmeta)
        target_cache.live_kv = lkv_restored
    else:
        target_cache.live_kv_mode = "off"
        target_cache.live_kv = {}
        empty_kv = leaf_meta.get("empty_kv") or {}
        for name in QWEN4_KV_NAMES:
            d: dict[int, mx.array] = {}
            for li in leaf_meta["kv_layers"].get(name, ()):
                arr = _stream_restore_grow_tensor(
                    chain_part_metas, opened_files, f"{prefix}.{name}.{li}", "delta_kv", 2, cap, empty_kv.get(f"{name}.{li}"),
                )
                d[int(li)] = arr
                _queue_eval(arr)
            setattr(target_cache, name, d)

    empty_cmp = leaf_meta.get("empty_cmp") or {}
    cmp_d: dict[int, mx.array] = {}
    for li in leaf_meta.get("cmp_layers", ()):
        arr = _stream_restore_grow_tensor(
            chain_part_metas, opened_files, f"{prefix}.qsa_k_cmp.{li}", "delta_cmp", 1, cap // gs, empty_cmp.get(str(li)),
        )
        cmp_d[int(li)] = arr
        _queue_eval(arr)
    target_cache.qsa_k_cmp = cmp_d

    fixed_nones = leaf_meta.get("fixed_nones") or {}
    for name in QWEN4_FIXED_NAMES:
        d_f: dict[int, mx.array | None] = {}
        for li in leaf_meta["fixed_layers"].get(name, ()):
            arr = _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, f"{prefix}.{name}.{li}")
            d_f[int(li)] = arr
            _queue_eval(arr)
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
        if leaf_meta["has_raw_history"] and not getattr(target_cache, "_streaming", False):
            rh = _stream_restore_grow_tensor(
                chain_part_metas, opened_files, f"{prefix}.raw_history", "delta_rh", 1, cap, leaf_meta.get("empty_rh"),
            )
            target_cache.raw_history = rh
            _queue_eval(rh)
        else:
            target_cache.raw_history = None
    if "has_last_hidden" in leaf_meta:
        if leaf_meta["has_last_hidden"]:
            lh = _read_safetensors_tensor(leaf_fh, leaf_hdr, leaf_dbase, f"{prefix}.last_hidden")
            target_cache.last_hidden = lh
            _queue_eval(lh)
        else:
            target_cache.last_hidden = None
    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()


def _stream_restore_dflash2_into(
    d_kv: Any,
    opened: list[tuple[Any, dict[str, Any], int]],
    leaf_d: dict[str, Any],
) -> None:
    """Stream-restore a bounded sliding-window DFlash2 drafter KV snapshot directly into `d_kv`."""
    lfh, lhdr, ldbase = opened[-1]
    n_layers = int(leaf_d["n_layers"])
    empty_kv = leaf_d.get("empty_kv") or {}
    ks: list[mx.array] = []
    vs: list[mx.array] = []
    for i in range(n_layers):
        for tag, out_list in (("k", ks), ("v", vs)):
            tk = f"d.{tag}.{i}"
            if tk in lhdr:
                out_list.append(_read_safetensors_tensor(lfh, lhdr, ldbase, tk))
            elif f"{tag}.{i}" in empty_kv:
                shp, dt = empty_kv[f"{tag}.{i}"]
                out_list.append(mx.zeros(tuple(shp), dtype=_mx_dtype_from_str(dt)))
            else:
                raise KeyError(f"Missing DFlash2 KV tensor {tk} in disk prompt cache")
    d_kv.restore_from_snapshot({
        "kind": "dflash2",
        "seen": int(leaf_d["seen"]),
        "rope_delta": int(leaf_d.get("rope_delta", 0)),
        "window": int(leaf_d.get("window", 2048)),
        "k": ks,
        "v": vs,
    })
    mx.eval(*d_kv.pending_arrays())


def _stream_restore_eagle3_into(
    d_kv: Any,
    chain: list[tuple[dict[str, Any], Path]],
    opened: list[tuple[Any, dict[str, Any], int]],
    leaf_d: dict[str, Any],
) -> None:
    """Stream-restore an Eagle-3 drafter KV delta chain directly into `d_kv`."""
    d_seen = int(leaf_d["seen"])
    d_kv.cap = max(d_kv.cap, d_seen)
    n_layers = int(leaf_d["n_layers"])
    empty_kv = leaf_d.get("empty_kv") or {}
    d_metas = [m.get("drafter") or {} for m, _ in chain]

    d_kv.k = [
        _stream_restore_grow_tensor(d_metas, opened, f"d.k.{i}", "delta_kv", 2, d_kv.cap, empty_kv.get(f"k.{i}"))
        for i in range(n_layers)
    ]
    d_kv.v = [
        _stream_restore_grow_tensor(d_metas, opened, f"d.v.{i}", "delta_kv", 2, d_kv.cap, empty_kv.get(f"v.{i}"))
        for i in range(n_layers)
    ]
    d_kv.seen = d_seen
    to_eval: list[mx.array] = [*d_kv.k, *d_kv.v]
    lfh, lhdr, ldbase = opened[-1]
    if leaf_d.get("has_last_hidden"):
        lh = _read_safetensors_tensor(lfh, lhdr, ldbase, "d.last_hidden")
        d_kv.last_hidden = lh
        to_eval.append(lh)
    else:
        d_kv.last_hidden = None
    if to_eval:
        mx.eval(*to_eval)


class Qwen4PromptCache:
    """In-memory and atomic delta-saved streaming disk prefix cache for Qwen4 MLX."""

    def __init__(
        self,
        max_entries: int = 2,
        min_tokens: int = 256,
        cache_dir: str | Path | None = None,
        max_disk_gb: float = 20.0,
        min_disk_grow: int = 1,
        defer_disk_save: bool = False,
        checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL,
        max_checkpoints: int = DEFAULT_MAX_CHECKPOINTS,
        async_stage_bytes: int = DEFAULT_ASYNC_STAGE_BYTES,
    ):
        self.max_entries = int(max_entries)
        self.min_tokens = int(min_tokens)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_disk_bytes = int(max(0.0, float(max_disk_gb)) * (1 << 30))
        self.min_disk_grow = int(max(1, min_disk_grow))
        self.defer_disk_save = bool(defer_disk_save)
        self.checkpoint_interval = int(max(1, checkpoint_interval))
        self.max_checkpoints = int(max(1, max_checkpoints))
        self.async_stage_bytes = int(max(0, async_stage_bytes))
        self._entries: list[dict[str, Any]] = []
        self._clock = 0
        self._disk_index: dict[str, dict[str, Any]] = {}
        self._hot: dict[str, Any] | None = None
        self._pending_disk: dict[str, Any] | None = None
        self._disk_lock = threading.Lock()
        self._index_lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._io_executor: ThreadPoolExecutor | None = None
        self._io_futures: list[Future[Any]] = []
        self._last_taken_checkpoints: list[tuple[list[int], dict[str, Any], dict[str, Any] | None]] = []
        self._last_taken_lookup: Any = None
        if self.cache_dir is not None:
            self._load_disk_index()

    def __len__(self) -> int:
        return len(self._entries)

    def _get_io_executor(self) -> ThreadPoolExecutor:
        with self._io_lock:
            if self._io_executor is None:
                self._io_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lamq6-cache-io")
            return self._io_executor

    def _submit_io(self, fn: Callable[[], None]) -> Future[Any]:
        ex = self._get_io_executor()
        with self._io_lock:
            self._io_futures = [f for f in self._io_futures if not f.done()]
            fut = ex.submit(fn)
            self._io_futures.append(fut)
            return fut

    def wait_disk_io(
        self,
        timeout: float | None = None,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Wait for all queued background CPU disk writes to finish. Returns False if aborted early."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        while True:
            with self._io_lock:
                pending = [f for f in self._io_futures if not f.done()]
                if not pending:
                    self._io_futures.clear()
                    return True
            if abort_check is not None and abort_check():
                return False
            for fut in pending:
                if abort_check is not None:
                    while not fut.done():
                        if abort_check():
                            return False
                        rem = 0.005
                        if deadline is not None:
                            left = deadline - time.monotonic()
                            if left <= 0:
                                return False
                            rem = min(rem, left)
                        try:
                            fut.result(timeout=rem)
                        except TimeoutError:
                            continue
                        except Exception:
                            break
                else:
                    rem = None if deadline is None else max(0.0, deadline - time.monotonic())
                    try:
                        fut.result(timeout=rem)
                    except TimeoutError:
                        return False
                    except Exception:
                        pass

    def close(self) -> None:
        """Wait for background disk writes and shut down the dedicated I/O writer thread."""
        self.wait_disk_io()
        with self._io_lock:
            ex = self._io_executor
            self._io_executor = None
            self._io_futures.clear()
        if ex is not None:
            ex.shutdown(wait=True)

    def cancel_pending_disk(self) -> None:
        """Cancel any deferred disk persistence job not yet started."""
        with self._disk_lock:
            self._pending_disk = None

    def release_hot(self) -> None:
        """Release the live in-place hot cache and cancel any pending flush for it."""
        self.cancel_pending_disk()
        self._hot = None
        self._last_taken_checkpoints = []
        self._last_taken_lookup = None

    def clear(self) -> None:
        """Clear all in-memory prefix cache entries and release any live hot cache."""
        self._entries.clear()
        self.release_hot()
        self.wait_disk_io()

    def reset(self) -> None:
        """Alias for `clear()`."""
        self.clear()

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

    def _select_disk_parent(self, toks: list[int], dkey: str) -> tuple[bool, dict[str, Any] | None, int]:
        """Return `(should_save, parent_meta, chain_depth)` for saving `toks` on disk."""
        existing = self._best_disk_prefix(toks, dkey, strict=False)
        if existing is not None and len(existing["tokens"]) == len(toks):
            return False, None, 0
        if existing is not None and (len(toks) - len(existing["tokens"])) < self.min_disk_grow:
            return False, None, 0
        if existing is not None:
            chain = self._resolve_chain(existing["id"])
            if chain is not None and len(chain) < MAX_QWEN4_DELTA_CHAIN:
                return True, existing, len(chain)
        return True, None, 0

    def _commit_disk_entry(
        self,
        eid: str,
        dkey: str,
        toks: list[int],
        n_bytes: int,
        parent_meta: dict[str, Any] | None,
        chain_depth: int,
        extra: dict[str, Any],
    ) -> None:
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
            self.wait_disk_io()
            dkey = disk_key if disk_key is not None else model_key
            with self._index_lock:
                disk_meta = self._best_disk_prefix(ids_l, dkey, strict=True)
                chain = self._resolve_chain(disk_meta["id"]) if disk_meta is not None else None
            if disk_meta is not None and (mem_best is None or len(disk_meta["tokens"]) > len(mem_best["tokens"])):
                if chain is not None:
                    try:
                        snap = _restore_qwen4_chain(chain)
                    except Exception as e:
                        print(f"[Qwen4PromptCache] failed to restore {disk_meta['id']}: {e}", file=sys.stderr, flush=True)
                    else:
                        with self._index_lock:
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
        self.wait_disk_io()
        dkey = disk_key if disk_key is not None else model_key
        with self._index_lock:
            ok, parent_meta, chain_depth = self._select_disk_parent(toks, dkey)
        if not ok:
            return
        try:
            tensors, extra = _serialize_qwen4_snapshot(state, parent_meta=parent_meta)
            eid = f"qwen4_{int(time.time())}_{uuid4().hex[:8]}"
            n_bytes = _atomic_save_mlx(self._tensor_path(eid), tensors)
            with self._index_lock:
                self._commit_disk_entry(eid, dkey, toks, n_bytes, parent_meta, chain_depth, extra)
        except Exception as e:
            print(f"[Qwen4PromptCache] save skipped: {e}", file=sys.stderr, flush=True)

    def _restore_from_memory(
        self,
        ids: Sequence[int],
        cache: Any,
        d_kv: Any | None,
        *,
        model_key: str,
        disk_key: str | None,
    ) -> int:
        """Restore best matching in-memory prefix snapshot into `cache` and optional `d_kv`."""
        hit = self.match(ids, model_key=model_key, disk_key=disk_key)
        if hit is None:
            return 0
        tokens, snap = hit
        cache.restore_from_snapshot(snap["target"])
        if d_kv is not None:
            d_kv.restore_from_snapshot(snap["drafter"])
        return len(tokens)

    def match_into_caches(
        self,
        ids: Sequence[int],
        cache: Any,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
    ) -> int:
        """Stream-restore best matching disk (or RAM) prefix directly into `cache` and `d_kv`."""
        if self.cache_dir is None:
            return self._restore_from_memory(ids, cache, d_kv, model_key=model_key, disk_key=disk_key)

        self.wait_disk_io()
        dkey = disk_key if disk_key is not None else model_key
        with self._index_lock:
            disk_meta = self._best_disk_prefix(list(ids), dkey, strict=True)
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
                kind = leaf_d.get("kind")
                if kind == "dflash2":
                    _stream_restore_dflash2_into(d_kv, opened, leaf_d)
                elif kind == "native_mtp":
                    _stream_restore_qwen4_cache_into("d", d_kv, [m["drafter"] for m, _ in chain], opened)
                elif kind == "eagle3":
                    _stream_restore_eagle3_into(d_kv, chain, opened, leaf_d)
        except Exception as e:
            print(f"[Qwen4PromptCache] streaming restore failed for {disk_meta['id']}: {e}", file=sys.stderr, flush=True)
            cache.clear()
            if d_kv is not None:
                d_kv.clear()
            return 0
        finally:
            for fh, _, _ in opened:
                fh.close()

        with self._index_lock:
            disk_meta["used_at"] = time.time()
            try:
                _atomic_write_json(self._meta_path(disk_meta["id"]), disk_meta)
            except OSError:
                pass
        return len(disk_meta["tokens"])

    def _persist_hot(
        self,
        hot: dict[str, Any],
        job: dict[str, Any],
        *,
        async_io: bool = False,
        on_evict: bool = False,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Persist a live hot cache to disk (or RAM `_entries` on eviction) without duplicating active KV."""
        toks = job["tokens"]
        model_key = job["model_key"]
        disk_key = job["disk_key"]
        cache = hot["cache"]
        d_kv = hot["d_kv"]
        if self.cache_dir is not None:
            saved = self.store_from_caches(
                toks,
                cache,
                d_kv,
                model_key=model_key,
                disk_key=disk_key,
                async_io=async_io,
                abort_check=abort_check,
            )
            if not saved:
                return False
            # Avoid duplicating full unified-memory KV snapshots while `hot` is live in RAM.
            # Only copy into `_entries` when evicting a hot slot and `max_entries > 0`.
            if on_evict and self.max_entries > 0:
                snap = {
                    "target": cache.snapshot_cpu(),
                    "drafter": d_kv.snapshot_cpu() if d_kv is not None else None,
                }
                self._store_memory_only(toks, snap, model_key=model_key)
                del snap
            return True
        if self.max_entries > 0 and (on_evict or self.max_entries > 1):
            snap = {
                "target": cache.snapshot_cpu(),
                "drafter": d_kv.snapshot_cpu() if d_kv is not None else None,
            }
            self._store_memory_only(toks, snap, model_key=model_key)
            del snap
        return True

    def _store_memory_only(self, toks: list[int], state: dict[str, Any], *, model_key: str) -> None:
        if self.max_entries <= 0 or len(toks) < self.min_tokens:
            return
        n = len(toks)
        self._entries = [
            e for e in self._entries
            if not (e["model_key"] == model_key and len(e["tokens"]) <= n and toks[: len(e["tokens"])] == e["tokens"])
        ]
        self._clock += 1
        self._entries.append({"tokens": toks, "state": state, "model_key": model_key, "used": self._clock})
        self._entries.sort(key=lambda e: e["used"], reverse=True)
        del self._entries[self.max_entries :]

    def flush_pending_disk(
        self,
        *,
        wait: bool = True,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Persist any deferred post-generation hot cache snapshot on the MLX worker thread."""
        if abort_check is not None and abort_check():
            return False
        with self._disk_lock:
            job = self._pending_disk
            self._pending_disk = None
        if job is None or job["hot"] is not self._hot:
            if wait:
                self.wait_disk_io()
            return False
        saved = self._persist_hot(
            job["hot"],
            job,
            async_io=not wait,
            on_evict=False,
            abort_check=abort_check,
        )
        if not saved:
            with self._disk_lock:
                if self._pending_disk is None and self._hot is job["hot"]:
                    self._pending_disk = job
            return False
        if wait:
            self.wait_disk_io()
        return True

    def take_hot(
        self,
        ids: Sequence[int],
        model_key: str = "",
    ) -> tuple[int, Any, Any | None] | None:
        """Transfer ownership of the live 1-slot hot cache if it or an exact checkpoint prefixes `ids`.

        Finds the exact longest common token prefix and restores the latest valid checkpoint at or
        before the divergence point without ever relabeling token IDs. On a miss, persists any
        unpersisted pending snapshot and drops the old hot cache immediately before allocation.
        """
        self._last_taken_checkpoints = []
        self._last_taken_lookup = None
        hot = self._hot
        self._hot = None
        if hot is None:
            return None

        with self._disk_lock:
            pending = self._pending_disk
            self._pending_disk = None

        ids_l = [int(x) for x in ids]
        max_usable = len(ids_l) - 1
        if hot["model_key"] == model_key and max_usable > 0:
            ht = hot["tokens"]
            cache = hot["cache"]
            d_kv = hot["d_kv"]
            lcp = _common_prefix_len(ht, ids_l)
            candidates: list[tuple[list[int], dict[str, Any], dict[str, Any] | None]] = []
            for ckpt in hot.get("checkpoints") or ():
                candidates.append(ckpt)
            rb = hot.get("rollback")
            if rb is not None:
                candidates.append(rb)

            if len(ht) <= max_usable and lcp == len(ht):
                cache.prefill_chunk = None
                cache.clear_verify_history()
                self._last_taken_checkpoints = [
                    c for c in candidates if len(c[0]) <= len(ht) and ids_l[: len(c[0])] == c[0]
                ]
                self._last_taken_lookup = hot.get("lookup")
                return len(ht), cache, d_kv

            best_ckpt: tuple[list[int], dict[str, Any], dict[str, Any] | None] | None = None
            best_len = 0
            limit = min(lcp, max_usable)
            for ckpt in candidates:
                c_toks = ckpt[0]
                clen = len(c_toks)
                if clen <= best_len or clen > max_usable:
                    continue
                if (clen <= limit and ht[:clen] == c_toks) or ids_l[:clen] == c_toks:
                    best_ckpt = ckpt
                    best_len = clen

            if best_ckpt is not None:
                rb_toks, rb_target, rb_drafter = best_ckpt
                cache.restore_state(rb_target)
                cache.prefill_chunk = None
                _restore_drafter_state(d_kv, rb_drafter)
                self._last_taken_checkpoints = [
                    c for c in candidates if len(c[0]) <= best_len and ids_l[: len(c[0])] == c[0]
                ]
                self._last_taken_lookup = hot.get("lookup")
                return len(rb_toks), cache, d_kv

        if pending is not None and pending["hot"] is hot:
            self._persist_hot(hot, pending, async_io=self.defer_disk_save, on_evict=True)
        elif self.max_entries > 0 and self.cache_dir is None and len(hot["tokens"]) >= self.min_tokens:
            self._persist_hot(
                hot,
                {"tokens": hot["tokens"], "model_key": hot["model_key"], "disk_key": hot["disk_key"]},
                async_io=False,
                on_evict=True,
            )
        del hot
        return None

    def put_hot(
        self,
        tokens: Sequence[int],
        cache: Any,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
        rollback: tuple[list[int], dict[str, Any], dict[str, Any] | None] | None = None,
        checkpoints: Sequence[tuple[list[int], dict[str, Any], dict[str, Any] | None]] | None = None,
        lookup: Any = None,
    ) -> None:
        """Park the live `(cache, d_kv)` in the single hot slot and persist now or after stream completion."""
        toks = [int(t) for t in tokens]
        ckpts = list(checkpoints) if checkpoints is not None else []
        hot = {
            "tokens": toks,
            "cache": cache,
            "d_kv": d_kv,
            "model_key": model_key,
            "disk_key": disk_key,
            "rollback": rollback,
            "checkpoints": ckpts,
            "lookup": lookup,
        }
        self._hot = hot
        should_persist = len(toks) >= self.min_tokens and (self.cache_dir is not None or self.max_entries > 0)
        if should_persist:
            with self._disk_lock:
                self._pending_disk = {
                    "hot": hot,
                    "tokens": toks,
                    "model_key": model_key,
                    "disk_key": disk_key,
                }
            if not self.defer_disk_save:
                self.flush_pending_disk(wait=True)
        else:
            self.cancel_pending_disk()

    def store_from_caches(
        self,
        tokens: Sequence[int],
        cache: Any,
        d_kv: Any | None,
        *,
        model_key: str = "",
        disk_key: str | None = None,
        async_io: bool = False,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Stream-save directly from live `cache` and `d_kv` one tensor at a time.

        When `async_io=True` and the delta payload fits within `async_stage_bytes`, captures immutable
        host bytes on the MLX owner thread and offloads disk writes + metadata commit onto a dedicated
        single-threaded CPU I/O writer so subsequent MLX requests never block on storage I/O.
        """
        toks = [int(t) for t in tokens]
        if self.cache_dir is None or len(toks) < self.min_tokens:
            return True
        if abort_check is not None and abort_check():
            return False
        if not self.wait_disk_io(abort_check=abort_check):
            return False
        dkey = disk_key if disk_key is not None else model_key
        with self._index_lock:
            ok, parent_meta, chain_depth = self._select_disk_parent(toks, dkey)
        if not ok:
            return True
        try:
            specs, extra = _plan_qwen4_pair(cache, d_kv, parent_meta, from_live=True)
            eid = f"qwen4_{int(time.time())}_{uuid4().hex[:8]}"
            tensor_path = self._tensor_path(eid)
            if async_io and self.async_stage_bytes > 0:
                staged = _stage_mlx_streaming(
                    specs,
                    max_stage_bytes=self.async_stage_bytes,
                    abort_check=abort_check,
                )
                if abort_check is not None and abort_check():
                    return False
                if staged is not None:
                    header_bytes, chunks = staged

                    def _write_and_commit() -> None:
                        try:
                            n_bytes = _atomic_write_staged_safetensors(tensor_path, header_bytes, chunks)
                            with self._index_lock:
                                self._commit_disk_entry(eid, dkey, toks, n_bytes, parent_meta, chain_depth, extra)
                        except Exception as exc:
                            print(f"[Qwen4PromptCache] background save skipped: {exc}", file=sys.stderr, flush=True)

                    self._submit_io(_write_and_commit)
                    return True
            n_bytes = _atomic_save_mlx_streaming(tensor_path, specs, abort_check=abort_check)
            if n_bytes < 0:
                return False
            with self._index_lock:
                self._commit_disk_entry(eid, dkey, toks, n_bytes, parent_meta, chain_depth, extra)
            return True
        except Exception as e:
            print(f"[Qwen4PromptCache] streaming save skipped: {e}", file=sys.stderr, flush=True)
            return True


__all__ = [
    "MAX_QWEN4_DELTA_CHAIN",
    "QWEN4_KV_NAMES",
    "Qwen4PromptCache",
    "_atomic_save_mlx_streaming",
    "_capture_drafter_state",
    "_mx_dtype_from_str",
    "_open_safetensors_header",
    "_plan_qwen4_cache_stream",
    "_qwen4_disk_fingerprint",
    "_read_safetensors_tensor",
    "_restore_drafter_state",
    "_restore_qwen4_cache_part",
    "_restore_qwen4_chain",
    "_serialize_qwen4_cache_part",
    "_serialize_qwen4_snapshot",
    "_stream_restore_qwen4_cache_into",
]
