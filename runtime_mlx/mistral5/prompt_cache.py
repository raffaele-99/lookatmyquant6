"""Disk-backed delta and streaming `.safetensors` prompt cache for Mistral 5 Nano MLX."""
from __future__ import annotations

import base64
import hashlib
import os
import sys
import threading
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

import mlx.core as mx
import numpy as np

from ..common.safetensors_stream import (
    CACHE_FORMAT_VERSION,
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
from .cache import Prefix, next_cache_capacity, raw_prefill_bytes

MAX_MISTRAL5_DELTA_CHAIN = 8
_RESTORE_EVAL_BATCH_BYTES = 64 * 1024 * 1024
DEFAULT_ASYNC_STAGE_BYTES = 192 * 1024 * 1024
_CACHE_FILE_PREFIX = "mistral5_"

_GROWABLE_SUFFIXES = (
    ".attention.k",
    ".attention.v",
    ".attention.k.scale",
    ".attention.v.scale",
    ".attention.indexer.",
    ".attention.indexer..scale",
    ".attention.indexer",
    ".attention.indexer.scale",
)


def _is_growable_key(key: str) -> bool:
    """Return True if `key` is an append-only DSA KV or indexer cache tensor grown along axis 1."""
    return key.endswith(_GROWABLE_SUFFIXES)


def _alloc_capacity(pos: int) -> int:
    """Use the same capacity buckets for restored and freshly allocated tensors."""
    return next_cache_capacity(pos) if pos > 0 else 0


def _stat_model_roots(roots: Sequence[Path]) -> bytes:
    """Build a fast fingerprint blob from resolved root paths, JSON configs, and weight file stats."""
    buf = bytearray()
    for raw_root in roots:
        root = Path(raw_root).resolve()
        buf.extend(f"|root={root}".encode())
        for fname in ("manifest.json", "params.json"):
            fp = root / fname
            if fp.is_file():
                buf.extend(f"|{fname}=".encode())
                buf.extend(fp.read_bytes())
        candidates = sorted(root.glob("*")) + [root / "embed_bf16" / "embed.bin"]
        for fp in candidates:
            name = fp.name
            if name.startswith(("nano-", _CACHE_FILE_PREFIX)) or not fp.is_file():
                continue
            if fp.suffix in (".bin", ".safetensors", ".pt"):
                try:
                    st = fp.stat()
                except OSError:
                    continue
                rel = str(fp.relative_to(root))
                buf.extend(f"|f={rel}:{st.st_size}:{st.st_mtime_ns}".encode())
    return bytes(buf)


def _mistral5_disk_fingerprint(runtime: Any, use_mtp: bool, chunk_size: int) -> str:
    """Stable disk cache key across restarts for a Mistral 5 Nano runtime + MTP + chunk size."""
    raw_paths = list(getattr(runtime, "cache_paths", None) or ())
    if not raw_paths:
        packed_dir = getattr(runtime, "packed_dir", None)
        if packed_dir is not None:
            raw_paths = [Path(packed_dir)]
    resolved_roots = tuple(str(Path(p).resolve()) for p in raw_paths)

    preset_attr = getattr(runtime, "preset", None)
    if preset_attr is not None:
        preset_tag = str(preset_attr)
    else:
        arena = getattr(runtime, "cache", None)
        preset_tag = "resident" if arena is None else f"stream:{int(getattr(arena, 'capacity', 0))}"

    repack_cfg = getattr(runtime, "_repack_config", None)
    if repack_cfg is None:
        repack_cfg = getattr(runtime, "repack", None)
    repack_tag = repr(repack_cfg) if repack_cfg is not None else ""
    kv_env = os.environ.get("LAMQ_M5_LIVE_KV_COMPRESS", "auto").strip().lower()
    idx_env = os.environ.get("LAMQ_M5_LIVE_INDEXER", "auto").strip().lower()

    cache_key = (
        type(runtime).__name__,
        resolved_roots,
        preset_tag,
        repack_tag,
        kv_env,
        idx_env,
        bool(use_mtp),
        int(chunk_size),
    )
    fp_cache = getattr(runtime, "_m5_disk_fp_cache", None)
    if isinstance(fp_cache, dict) and cache_key in fp_cache:
        return fp_cache[cache_key]

    static_files = getattr(runtime, "_m5_disk_fp_files", None)
    if not isinstance(static_files, dict) or static_files.get("roots") != resolved_roots:
        blob = _stat_model_roots(raw_paths) if raw_paths else b""
        static_files = {"roots": resolved_roots, "blob": blob}
        try:
            runtime._m5_disk_fp_files = static_files
        except Exception:
            pass

    h = hashlib.sha256()
    h.update(b"mistral5-v1|")
    h.update(type(runtime).__name__.encode())
    h.update(static_files["blob"])
    if not raw_paths:
        meta = getattr(runtime, "meta", None)
        if isinstance(meta, dict):
            h.update(repr(sorted(meta.items())).encode())
    h.update(
        f"|preset={preset_tag}|repack={repack_tag}|kv={kv_env}|idx={idx_env}|mtp={int(bool(use_mtp))}|chunk={int(chunk_size)}".encode()
    )
    digest = h.hexdigest()[:24]

    if isinstance(fp_cache, dict):
        fp_cache[cache_key] = digest
    else:
        try:
            runtime._m5_disk_fp_cache = {cache_key: digest}
        except Exception:
            pass
    return digest


def _plan_state_part(
    prefix: str,
    state: Any | None,
    parent_part: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    """Build lazy streaming tensor specs + compact metadata for one `ModelState`."""
    specs: list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]] = []
    if state is None:
        return specs, {"position": 0, "delta_pos": 0, "grow_keys": [], "fixed_keys": []}

    pos = int(getattr(state, "position", 0))
    cache_dict = getattr(state, "cache", None) or {}
    live_kv = getattr(state, "live_kv", None) or {}
    has_live_kv = bool(live_kv)
    live_offsets: dict[str, int] = {}
    grow_keys: list[str] = []
    fixed_keys: list[str] = []
    for key in sorted(cache_dict.keys()):
        if ".gpu_lru_" in key:
            # Ephemeral GPU LRU cache is re-initialized cleanly on restore.
            continue
        arr = cache_dict[key]
        n_comp = (
            state._live_offset_for_key(key)
            if hasattr(state, "_live_offset_for_key")
            else None
        )
        eff_len = pos - n_comp if n_comp is not None else pos
        if _is_growable_key(key) and arr.ndim == 3 and int(arr.shape[1]) >= eff_len:
            grow_keys.append(key)
            if n_comp is not None and n_comp > 0:
                live_offsets[key] = int(n_comp)
        else:
            fixed_keys.append(key)

    p_pos = int(parent_part.get("position", 0)) if parent_part is not None else 0
    p_grow = set(parent_part.get("grow_keys", ())) if parent_part is not None else set()
    p_has_lkv = bool(parent_part.get("live_kv")) if parent_part is not None else False
    can_delta = (
        (not has_live_kv)
        and (not p_has_lkv)
        and 0 < p_pos <= pos
        and bool(grow_keys)
        and set(grow_keys) <= p_grow
    )
    delta_pos = p_pos if can_delta else 0

    empty_grow: dict[str, list[Any]] = {}
    codec_meta: dict[str, Any] | None = None
    compressed_keys: set[str] = set()
    if (
        not has_live_kv
        and pos - delta_pos >= 2048
        and grow_keys
        and mx.default_device() == mx.gpu
        and os.environ.get("LAMQ_M5_COMPRESS_PROMPT_CACHE", "1") != "0"
    ):
        from .kv_codec import encode_dsa_state_archive

        packed_kv, cmeta = encode_dsa_state_archive(cache_dict, pos, delta_pos)
        if cmeta.get("layers"):
            codec_meta = cmeta
            for lmeta in cmeta["layers"]:
                lp = lmeta["prefix"]
                compressed_keys.add(lp + "k")
                compressed_keys.add(lp + "v")
                if lmeta.get("has_idx"):
                    compressed_keys.add(lp + "indexer.")
            for ck, cv in packed_kv.items():
                shp = tuple(int(d) for d in cv.shape)
                specs.append((f"{prefix}.{ck}", shp, cv.dtype, lambda a=cv: a))

    for key in grow_keys:
        if key in compressed_keys:
            continue
        arr = cache_dict[key]
        n_comp = live_offsets.get(key, 0)
        eff_pos = pos - n_comp
        if eff_pos > delta_pos:
            shp = (int(arr.shape[0]), eff_pos - delta_pos, int(arr.shape[2]))
            specs.append((f"{prefix}.{key}", shp, arr.dtype, lambda a=arr, s=delta_pos, e=eff_pos: a[:, s:e]))
        elif eff_pos == 0:
            empty_grow[key] = [[int(arr.shape[0]), 0, int(arr.shape[2])], str(arr.dtype)]

    for key in fixed_keys:
        arr = cache_dict[key]
        shp = tuple(int(d) for d in arr.shape)
        specs.append((f"{prefix}.{key}", shp, arr.dtype, lambda a=arr: a))

    live_kv_meta: dict[str, Any] = {}
    if has_live_kv:
        for pref, store in sorted(live_kv.items()):
            if not hasattr(store, "export_state"):
                raise ValueError(f"Unsupported live_kv store for disk cache: {type(store).__name__}")
            st_tensors, st_meta = store.export_state()
            st_keys: list[str] = []
            for tk, tv in sorted(st_tensors.items()):
                st_keys.append(tk)
                shp = tuple(int(d) for d in tv.shape)
                specs.append((f"{prefix}.__lkv__.{pref}{tk}", shp, tv.dtype, lambda a=tv: a))
            live_kv_meta[pref] = {"meta": st_meta, "keys": st_keys}

    part_meta: dict[str, Any] = {
        "position": pos,
        "delta_pos": delta_pos,
        "grow_keys": grow_keys,
        "fixed_keys": fixed_keys,
    }
    if live_offsets:
        part_meta["live_offsets"] = live_offsets
    if live_kv_meta:
        part_meta["live_kv"] = live_kv_meta
        part_meta["live_kv_enabled"] = bool(getattr(state, "live_kv_enabled", True))
        part_meta["live_kv_mode"] = str(getattr(state, "live_kv_mode", "exact"))
        part_meta["live_idx_enabled"] = bool(getattr(state, "live_idx_enabled", False))
    if codec_meta is not None:
        part_meta["kv_codec"] = codec_meta
    if empty_grow:
        part_meta["empty_grow"] = empty_grow
    return specs, part_meta


def _plan_prefix_specs(
    snapshot: Prefix,
    parent_meta: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]], dict[str, Any]]:
    """Build lazy streaming tensor specs + metadata for a full `Prefix` snapshot."""
    p_target = parent_meta.get("target") if parent_meta is not None else None
    p_draft = parent_meta.get("draft") if parent_meta is not None else None
    t_specs, t_meta = _plan_state_part("target", snapshot.target, p_target)
    d_specs, d_meta = _plan_state_part("draft", snapshot.draft, p_draft)

    hidden = snapshot.hidden
    specs: list[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]] = [
        ("hidden", tuple(int(d) for d in hidden.shape), hidden.dtype, lambda a=hidden: a),
        *t_specs,
        *d_specs,
    ]
    extra: dict[str, Any] = {
        "target": t_meta,
        "draft": d_meta,
        "has_draft": snapshot.draft is not None,
    }
    return specs, extra


def _stream_restore_grow_tensor(
    chain_part_metas: list[dict[str, Any]],
    opened_files: list[tuple[Any, dict[str, Any], int]],
    prefix: str,
    logical_key: str,
    total_cap: int,
    empty_spec: list[Any] | None,
    decoded_segments: list[dict[str, mx.array]] | None = None,
) -> mx.array:
    """Reconstruct one axis-1 growable DSA tensor from a `[base, delta1, ...]` chain into `total_cap`."""
    tensor_key = f"{prefix}.{logical_key}"
    base_idx = 0
    for idx, pm in enumerate(chain_part_metas):
        if int(pm.get("delta_pos", 0)) == 0:
            base_idx = idx

    parts: list[mx.array] = []
    offsets: list[int] = []
    filled = 0
    contiguous = True
    segs = decoded_segments if decoded_segments is not None else [{}] * len(chain_part_metas)
    for pm, (fh, hdr, dbase), seg_dec in zip(
        chain_part_metas[base_idx:], opened_files[base_idx:], segs[base_idx:]
    ):
        if logical_key in seg_dec:
            part = seg_dec[logical_key]
        elif tensor_key in hdr:
            part = _read_safetensors_tensor(fh, hdr, dbase, tensor_key)
        else:
            continue
        start = int(pm.get("delta_pos", 0))
        if start != filled:
            contiguous = False
        parts.append(part)
        offsets.append(start)
        filled += int(part.shape[1])

    if not parts:
        if empty_spec is not None:
            shp = list(empty_spec[0])
            dt = _mx_dtype_from_str(empty_spec[1])
            shp[1] = total_cap
            return mx.zeros(tuple(shp), dtype=dt)
        raise KeyError(f"Missing tensor {tensor_key} in Mistral 5 disk prompt cache chain")

    if contiguous:
        if len(parts) == 1 and filled == total_cap:
            return parts[0]
        if filled < total_cap:
            pad_shp = list(parts[0].shape)
            pad_shp[1] = total_cap - filled
            parts.append(mx.zeros(tuple(pad_shp), dtype=parts[0].dtype))
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    shp = list(parts[0].shape)
    shp[1] = total_cap
    buf = mx.zeros(tuple(shp), dtype=parts[0].dtype)
    for start, part in zip(offsets, parts):
        slen = int(part.shape[1])
        buf[:, start : start + slen] = part
    return buf


def _encode_routing_hist(scope: tuple[Any, ...] | None) -> dict[str, Any] | None:
    """Pack compact zlib-compressed `uint32` routing frequency histogram (~12-18 KB) from `runtime.cache`."""
    if not scope or len(scope) < 1:
        return None
    runtime = scope[0]
    arena = getattr(runtime, "cache", None)
    target = getattr(runtime, "target", None)
    bank = getattr(target, "bank", None) if target is not None else None
    if arena is None or bank is None or not getattr(arena, "freq", None):
        return None
    fds = getattr(bank, "fds", None)
    if not fds:
        return None
    layer_ids = sorted(int(k) for k in fds.keys())
    n_exp = int(getattr(bank, "experts", 512))
    layer_base = int(getattr(bank, "layer_base", 0))
    mat = np.zeros((len(layer_ids), n_exp), dtype=np.uint32)
    any_nz = False
    for li, lyr in enumerate(layer_ids):
        akey = layer_base + lyr
        for e in range(n_exp):
            fv = arena.freq.get((akey, e))
            if fv and fv > 0.0:
                mat[li, e] = min(0xFFFFFFFF, int(round(fv)))
                any_nz = True
    if not any_nz:
        return None
    blob = zlib.compress(mat.tobytes(), level=6)
    return {
        "layers": layer_ids,
        "experts": n_exp,
        "zlib_b64": base64.b64encode(blob).decode("ascii"),
    }


def _apply_routing_hist(scope: tuple[Any, ...] | None, hist: dict[str, Any] | None) -> None:
    """Seed `arena.freq`, `arena.layer_routes`, and live predictor from disk-cached routing histogram."""
    if not hist or not scope or len(scope) < 1:
        return
    runtime = scope[0]
    arena = getattr(runtime, "cache", None)
    target = getattr(runtime, "target", None)
    bank = getattr(target, "bank", None) if target is not None else None
    if arena is None or bank is None:
        return
    try:
        layer_ids = [int(x) for x in hist["layers"]]
        n_exp = int(hist["experts"])
        raw = zlib.decompress(base64.b64decode(hist["zlib_b64"]))
        mat = np.frombuffer(raw, dtype=np.uint32).reshape(len(layer_ids), n_exp)
    except Exception:
        return
    layer_base = int(getattr(bank, "layer_base", 0))
    for li, lyr in enumerate(layer_ids):
        akey = layer_base + lyr
        row = mat[li]
        nz = np.flatnonzero(row)
        if nz.size == 0:
            continue
        row_sum = float(row[nz].sum())
        if arena.layer_routes.get(akey, 0.0) < row_sum:
            arena.layer_routes[akey] = row_sum
        for e_i in nz.tolist():
            fv = float(row[e_i])
            if arena.freq.get((akey, e_i), 0.0) < fv:
                arena.freq[(akey, e_i)] = fv
    # Also seed live C11 ring + predictor if already initialized (0 MB extra RAM!)
    ring = getattr(arena, "_lookahead_ring", None)
    if ring is not None and getattr(ring, "_ptr", None) is not None and hasattr(ring, "_layer_to_idx"):
        import ctypes

        for li, lyr in enumerate(layer_ids):
            c_idx = ring._layer_to_idx.get(lyr)
            if c_idx is None:
                continue
            frq_f32 = np.ascontiguousarray(mat[li], dtype=np.float32)
            ring._lib.arena_import_layer_freq(
                ring._ptr,
                int(c_idx),
                frq_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(frq_f32.size),
            )
    pred = getattr(target, "_la_predictor", None)
    if pred is not None and hasattr(pred, "layer_to_li") and hasattr(pred, "online_freq"):
        for li, lyr in enumerate(layer_ids):
            pli = pred.layer_to_li.get(lyr)
            if pli is not None and mat.shape[1] == pred.online_freq.shape[1]:
                np.maximum(pred.online_freq[pli], mat[li].astype(np.float32), out=pred.online_freq[pli])


def _stream_restore_state_part(
    prefix: str,
    chain_part_metas: list[dict[str, Any]],
    opened_files: list[tuple[Any, dict[str, Any], int]],
    pending_eval: list[mx.array],
    pending_bytes: list[int],
) -> Any:
    """Restore one `ModelState` from an open delta chain with bounded batched evaluation."""
    from .model import ModelState

    leaf_meta = chain_part_metas[-1]
    pos = int(leaf_meta.get("position", 0))
    # Pre-allocate tiny +64 decode slack on restore so Cycle 0 avoids reallocating 24 growable KV/indexer buffers.
    cap = _alloc_capacity(pos + 64) if pos > 0 else 0
    cache_dict: dict[str, mx.array] = {}

    def _queue_eval(arr: mx.array) -> None:
        pending_eval.append(arr)
        pending_bytes[0] += int(arr.nbytes)
        if pending_bytes[0] >= _RESTORE_EVAL_BATCH_BYTES:
            mx.eval(*pending_eval)
            pending_eval.clear()
            pending_bytes[0] = 0

    # Decode any compressed S2 DSA segments on GPU before assembling growable tensors.
    base_idx = 0
    for idx, pm in enumerate(chain_part_metas):
        if int(pm.get("delta_pos", 0)) == 0:
            base_idx = idx
    decoded_segments: list[dict[str, mx.array]] = [{} for _ in chain_part_metas]
    for seg_idx in range(base_idx, len(chain_part_metas)):
        cmeta = chain_part_metas[seg_idx].get("kv_codec")
        if not cmeta or not cmeta.get("layers"):
            continue
        from .kv_codec import decode_dsa_state_archive

        fh, hdr, dbase = opened_files[seg_idx]
        seg_packed: dict[str, mx.array] = {}
        seg_scales: dict[str, mx.array] = {}
        for lmeta in cmeta["layers"]:
            lp = lmeta["prefix"]
            seg_scales[lp + "k.scale"] = _read_safetensors_tensor(fh, hdr, dbase, f"{prefix}.{lp}k.scale")
            seg_scales[lp + "v.scale"] = _read_safetensors_tensor(fh, hdr, dbase, f"{prefix}.{lp}v.scale")
            for bk in lmeta["k_keys"]:
                seg_packed[f"{lp}k.__c__.{bk}"] = _read_safetensors_tensor(fh, hdr, dbase, f"{prefix}.{lp}k.__c__.{bk}")
            for bk in lmeta["v_keys"]:
                seg_packed[f"{lp}v.__c__.{bk}"] = _read_safetensors_tensor(fh, hdr, dbase, f"{prefix}.{lp}v.__c__.{bk}")
            if lmeta.get("has_idx"):
                ik = lp + "indexer."
                seg_scales[ik + ".scale"] = _read_safetensors_tensor(fh, hdr, dbase, f"{prefix}.{ik}.scale")
                for bk in lmeta["ik_keys"]:
                    seg_packed[f"{ik}.__c__.{bk}"] = _read_safetensors_tensor(fh, hdr, dbase, f"{prefix}.{ik}.__c__.{bk}")
        decoded_segments[seg_idx] = decode_dsa_state_archive(seg_packed, seg_scales, cmeta)

    empty_grow = leaf_meta.get("empty_grow") or {}
    live_offsets = leaf_meta.get("live_offsets") or {}
    for key in leaf_meta.get("grow_keys", ()):
        n_comp = int(live_offsets.get(key, 0))
        key_cap = _alloc_capacity(max(1, pos - n_comp) + 64) if n_comp > 0 else cap
        arr = _stream_restore_grow_tensor(
            chain_part_metas,
            opened_files,
            prefix,
            key,
            key_cap,
            empty_grow.get(key),
            decoded_segments=decoded_segments,
        )
        cache_dict[key] = arr
        _queue_eval(arr)

    lfh, lhdr, ldbase = opened_files[-1]
    for key in leaf_meta.get("fixed_keys", ()):
        arr = _read_safetensors_tensor(lfh, lhdr, ldbase, f"{prefix}.{key}")
        cache_dict[key] = arr
        _queue_eval(arr)

    live_kv_restored: dict[str, Any] = {}
    lkv_meta_map = leaf_meta.get("live_kv") or {}
    if lkv_meta_map:
        from .live_kv import LiveSchurChol4KV, LiveSympQE8KV

        cls_map = {
            "LiveSympQE8KV": LiveSympQE8KV,
            "LiveSchurChol4KV": LiveSchurChol4KV,
        }
        for pref, entry in lkv_meta_map.items():
            st_meta = entry["meta"]
            st_cls = cls_map[st_meta["cls"]]
            st_tensors: dict[str, mx.array] = {}
            for tk in entry["keys"]:
                arr = _read_safetensors_tensor(lfh, lhdr, ldbase, f"{prefix}.__lkv__.{pref}{tk}")
                st_tensors[tk] = arr
                _queue_eval(arr)
            store = st_cls.from_state(st_tensors, st_meta)
            live_kv_restored[pref] = store
            if os.environ.get("LAMQ_M5_ZEROSYNC_KV", "1") != "0":
                store.init_gpu_lru_cache(cache_dict, pref)

    return ModelState(
        pos,
        cache_dict,
        live_kv=live_kv_restored,
        live_kv_enabled=bool(leaf_meta.get("live_kv_enabled", bool(live_kv_restored))),
        live_kv_mode=str(leaf_meta.get("live_kv_mode", "exact")),
        live_idx_enabled=bool(leaf_meta.get("live_idx_enabled", False)),
    )


def _stream_restore_prefix(chain: list[tuple[dict[str, Any], Path]]) -> Prefix:
    """Stream-restore a `Prefix(target, hidden, draft)` from a `[base, delta1, ...]` disk chain."""
    from .model import ModelState

    opened: list[tuple[Any, dict[str, Any], int]] = []
    try:
        for _, tp in chain:
            opened.append(_open_safetensors_header(tp))
        pending_eval: list[mx.array] = []
        pending_bytes = [0]

        lfh, lhdr, ldbase = opened[-1]
        hidden = _read_safetensors_tensor(lfh, lhdr, ldbase, "hidden")
        pending_eval.append(hidden)
        pending_bytes[0] += int(hidden.nbytes)

        target_state = _stream_restore_state_part(
            "target",
            [m["target"] for m, _ in chain],
            opened,
            pending_eval,
            pending_bytes,
        )
        leaf_meta = chain[-1][0]
        if leaf_meta.get("has_draft", True) and "draft" in leaf_meta:
            draft_state = _stream_restore_state_part(
                "draft",
                [m.get("draft") or {"position": 0, "delta_pos": 0, "grow_keys": [], "fixed_keys": []} for m, _ in chain],
                opened,
                pending_eval,
                pending_bytes,
            )
        else:
            draft_state = ModelState()

        if pending_eval:
            mx.eval(*pending_eval)
            pending_eval.clear()
        return Prefix(target_state, hidden, draft_state)
    finally:
        for fh, _, _ in opened:
            fh.close()


class Mistral5PromptCache:
    """Zero-RAM streaming disk and optional hot in-memory delta prefix cache for Mistral 5 Nano MLX."""

    supports_live_kv = True

    def __init__(
        self,
        max_entries: int = 0,
        min_tokens: int = 1,
        cache_dir: str | Path | None = None,
        max_disk_gb: float = 20.0,
        min_disk_grow: int = 1,
        defer_disk_save: bool = False,
        async_stage_bytes: int = DEFAULT_ASYNC_STAGE_BYTES,
        max_ram_bytes: int | None = None,
    ) -> None:
        if int(max_entries) < 0:
            raise ValueError("max_entries must be nonnegative")
        if float(max_disk_gb) < 0:
            raise ValueError("max_disk_gb must be nonnegative")
        self.max_entries = int(max_entries)
        self.min_tokens = int(max(1, min_tokens))
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_disk_gb = float(max_disk_gb)
        self.max_disk_bytes = int(max(0.0, self.max_disk_gb) * (1 << 30))
        self.min_disk_grow = int(max(1, min_disk_grow))
        self.defer_disk_save = bool(defer_disk_save)
        self.async_stage_bytes = int(max(0, async_stage_bytes))
        if max_ram_bytes is None:
            from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

            self.max_ram_bytes = (
                256 << 20
                if apple_silicon_memory_bytes() <= HIGH_RAM_BYTES
                else 1 << 30
            )
        else:
            self.max_ram_bytes = int(max(0, max_ram_bytes))

        self._entries: list[dict[str, Any]] = []
        self._clock = 0
        self._disk_index: dict[str, dict[str, Any]] = {}
        self._active_scope: tuple[Any, ...] | None = None
        self._active_disk_key: str = "default"
        self._pending_disk: list[dict[str, Any]] = []

        self._disk_lock = threading.Lock()
        self._index_lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._io_executor: ThreadPoolExecutor | None = None
        self._io_futures: list[Future[Any]] = []

        if self.cache_dir is not None:
            self._load_disk_index()

    def __len__(self) -> int:
        return len(self._entries)

    def _get_io_executor(self) -> ThreadPoolExecutor:
        with self._io_lock:
            if self._io_executor is None:
                self._io_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lamq6-m5-cache-io")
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

    def cancel_pending_disk(self) -> None:
        """Cancel any deferred disk persistence jobs not yet started."""
        with self._disk_lock:
            self._pending_disk.clear()

    def release_hot(self) -> None:
        """Drop any deferred unpersisted snapshots held in RAM."""
        self.cancel_pending_disk()

    def clear(self) -> None:
        """Clear all in-memory prefix entries and pending deferred writes."""
        self._entries.clear()
        self.release_hot()
        self.wait_disk_io()

    def reset(self) -> None:
        """Alias for `clear()`."""
        self.clear()

    def close(self) -> None:
        """Wait for background disk writes and shut down the dedicated I/O writer thread."""
        self.wait_disk_io()
        with self._io_lock:
            ex = self._io_executor
            self._io_executor = None
            self._io_futures.clear()
        if ex is not None:
            ex.shutdown(wait=True)

    def _meta_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{eid}.meta.json"

    def _tensor_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{eid}.safetensors"

    def _load_disk_index(self) -> None:
        assert self.cache_dir is not None
        with self._index_lock:
            self._disk_index = sweep_disk_cache_index(
                self.cache_dir,
                prefix=_CACHE_FILE_PREFIX,
                format_version=CACHE_FORMAT_VERSION,
            )

    def _resolve_chain(self, eid: str) -> list[tuple[dict[str, Any], Path]] | None:
        assert self.cache_dir is not None
        return resolve_delta_chain(self._disk_index, self.cache_dir, eid)

    def _disk_key_for_scope(self, scope: tuple[Any, ...] | None) -> str:
        if scope is None:
            return self._active_disk_key
        if scope == self._active_scope:
            return self._active_disk_key
        if len(scope) == 3:
            runtime, use_mtp, chunk_size = scope
            dkey = _mistral5_disk_fingerprint(runtime, bool(use_mtp), int(chunk_size))
        else:
            dkey = hashlib.sha256(repr(scope).encode()).hexdigest()[:24]
        self._active_scope = scope
        self._active_disk_key = dkey
        return dkey

    def _select_disk_parent(self, toks: list[int], dkey: str) -> tuple[bool, dict[str, Any] | None, int]:
        """Return `(should_save, parent_meta, chain_depth)` for saving `toks` on disk."""
        assert self.cache_dir is not None
        existing = best_disk_prefix(self._disk_index, self.cache_dir, toks, dkey, strict=False)
        if existing is not None and len(existing["tokens"]) == len(toks):
            return False, None, 0
        if existing is not None and (len(toks) - len(existing["tokens"])) < self.min_disk_grow:
            return False, None, 0
        if existing is not None:
            chain = self._resolve_chain(existing["id"])
            if chain is not None and len(chain) < MAX_MISTRAL5_DELTA_CHAIN:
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
        assert self.cache_dir is not None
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
            prune_superseded_chains(self._disk_index, self.cache_dir, eid)
        evict_disk_lru(self._disk_index, self.cache_dir, self.max_disk_bytes)

    @staticmethod
    def _snapshot_nbytes(snapshot: Prefix) -> int:
        total = int(snapshot.hidden.nbytes)
        for st in (snapshot.target, snapshot.draft):
            if st is None:
                continue
            for arr in st.cache.values():
                total += int(arr.nbytes)
            for store in getattr(st, "live_kv", {}).values():
                total += int(store.compressed_nbytes())
        return total

    def can_store(self, length: int, snapshot: Prefix) -> bool:
        """Keep disk saves independent of the in-memory snapshot budget."""
        if length < self.min_tokens:
            return False
        return self.cache_dir is not None or (
            self.max_entries > 0
            and (not self.max_ram_bytes or self._snapshot_nbytes(snapshot) <= self.max_ram_bytes)
        )

    def reserve_for_prefill(self, length: int, *, use_mtp: bool) -> None:
        """Release LRU references before KV growth. Preserve pending disk writes."""
        if self._entries:
            self._trim_memory(self.max_entries - 1, raw_prefill_bytes(length, use_mtp=use_mtp))

    def _trim_memory(self, max_entries: int, reserved: int = 0) -> None:
        self._entries.sort(key=lambda e: e["used"], reverse=True)
        del self._entries[max_entries:]
        if self.max_ram_bytes > 0:
            used = reserved + sum(e["bytes"] for e in self._entries)
            while self._entries and used > self.max_ram_bytes:
                used -= self._entries.pop()["bytes"]

    def _remember_memory(self, toks: list[int], snapshot: Prefix, dkey: str) -> None:
        if self.max_entries <= 0 or len(toks) < self.min_tokens:
            return
        snap_bytes = self._snapshot_nbytes(snapshot)
        # Never pin multi-hundred-MB long-context KV buffers in RAM: retaining a
        # second reference breaks in-place `slice_update` buffer donation on decode
        # and risks pushing 24 GB Macs past the 19.07 GB Metal working set.
        if self.max_ram_bytes > 0 and snap_bytes > self.max_ram_bytes:
            return
        self._entries = [
            e for e in self._entries if not (e["disk_key"] == dkey and e["tokens"] == toks)
        ]
        self._clock += 1
        self._entries.append(
            {
                "tokens": toks,
                "snapshot": snapshot,
                "disk_key": dkey,
                "used": self._clock,
                "bytes": snap_bytes,
            }
        )
        self._trim_memory(self.max_entries)

    def _persist_snapshot_to_disk(
        self,
        toks: list[int],
        snapshot: Prefix,
        dkey: str,
        *,
        async_io: bool = False,
        abort_check: Callable[[], bool] | None = None,
        routing_hist: dict[str, Any] | None = None,
    ) -> bool:
        """Stream-save one `Prefix` snapshot to disk with delta slicing and optional background I/O."""
        if self.cache_dir is None or len(toks) < self.min_tokens:
            return True
        if abort_check is not None and abort_check():
            return False
        if not self.wait_disk_io(abort_check=abort_check):
            return False
        with self._index_lock:
            ok, parent_meta, chain_depth = self._select_disk_parent(toks, dkey)
        if not ok:
            return True
        try:
            specs, extra = _plan_prefix_specs(snapshot, parent_meta=parent_meta)
            if routing_hist is not None:
                extra["routing_hist"] = routing_hist
            eid = f"{_CACHE_FILE_PREFIX}{int(time.time())}_{uuid4().hex[:8]}"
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
                            print(f"[Mistral5PromptCache] background save skipped: {exc}", file=sys.stderr, flush=True)

                    self._submit_io(_write_and_commit)
                    return True
            n_bytes = _atomic_save_mlx_streaming(tensor_path, specs, abort_check=abort_check)
            if n_bytes < 0:
                return False
            with self._index_lock:
                self._commit_disk_entry(eid, dkey, toks, n_bytes, parent_meta, chain_depth, extra)
            return True
        except Exception as exc:
            print(f"[Mistral5PromptCache] streaming save skipped: {exc}", file=sys.stderr, flush=True)
            return True

    def flush_pending_disk(
        self,
        *,
        wait: bool = True,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Persist queued post-generation snapshots on the MLX worker thread."""
        if abort_check is not None and abort_check():
            return False
        with self._disk_lock:
            if not self._pending_disk:
                jobs: list[dict[str, Any]] = []
            else:
                jobs = list(self._pending_disk)
                self._pending_disk.clear()
        if not jobs:
            if wait:
                self.wait_disk_io()
            return False

        for idx, job in enumerate(jobs):
            saved = self._persist_snapshot_to_disk(
                job["tokens"],
                job["snapshot"],
                job["disk_key"],
                async_io=not wait,
                abort_check=abort_check,
                routing_hist=job.get("routing_hist"),
            )
            if not saved:
                with self._disk_lock:
                    self._pending_disk = jobs[idx:] + self._pending_disk
                return False
        if wait:
            self.wait_disk_io()
        return True

    def match(
        self,
        ids: Sequence[int],
        scope: tuple[Any, ...] | None = None,
    ) -> tuple[int, Prefix | None]:
        """Find the longest cached prefix matching `ids` (in pending, RAM, or disk)."""
        dkey = self._disk_key_for_scope(scope)
        ids_l = [int(x) for x in ids]
        if not ids_l:
            return 0, None

        pending_best: dict[str, Any] | None = None
        with self._disk_lock:
            for job in self._pending_disk:
                if job["disk_key"] != dkey:
                    continue
                toks = job["tokens"]
                n = len(toks)
                if n <= len(ids_l) and (pending_best is None or n > len(pending_best["tokens"])):
                    if ids_l[:n] == toks:
                        pending_best = job

        mem_best: dict[str, Any] | None = None
        for entry in self._entries:
            if entry["disk_key"] != dkey:
                continue
            toks = entry["tokens"]
            n = len(toks)
            if n <= len(ids_l) and (mem_best is None or n > len(mem_best["tokens"])):
                if ids_l[:n] == toks:
                    mem_best = entry

        disk_meta: dict[str, Any] | None = None
        chain: list[tuple[dict[str, Any], Path]] | None = None
        if self.cache_dir is not None:
            self.wait_disk_io()
            with self._index_lock:
                disk_meta = best_disk_prefix(self._disk_index, self.cache_dir, ids_l, dkey, strict=False)
                if disk_meta is not None:
                    chain = self._resolve_chain(disk_meta["id"])

        best_pending_len = len(pending_best["tokens"]) if pending_best is not None else 0
        best_mem_len = len(mem_best["tokens"]) if mem_best is not None else 0
        best_disk_len = len(disk_meta["tokens"]) if (disk_meta is not None and chain is not None) else 0

        best_ram_len = max(best_pending_len, best_mem_len)
        if best_ram_len > 0 and best_ram_len >= best_disk_len:
            if best_pending_len >= best_mem_len and pending_best is not None:
                return best_pending_len, pending_best["snapshot"]
            assert mem_best is not None
            self._clock += 1
            mem_best["used"] = self._clock
            return best_mem_len, mem_best["snapshot"]

        # Flush any unrelated deferred snapshots before loading from disk or returning a miss
        # so unreferenced MLX buffers are freed prior to new allocations.
        with self._disk_lock:
            has_pending = bool(self._pending_disk)
        if has_pending:
            self.flush_pending_disk(wait=not self.defer_disk_save)

        if disk_meta is not None and chain is not None:
            try:
                restored = _stream_restore_prefix(chain)
            except Exception as exc:
                print(
                    f"[Mistral5PromptCache] failed to restore {disk_meta['id']}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                with self._index_lock:
                    disk_meta["used_at"] = time.time()
                    try:
                        _atomic_write_json(self._meta_path(disk_meta["id"]), disk_meta)
                    except OSError:
                        pass
                toks = list(disk_meta["tokens"])
                _apply_routing_hist(scope, disk_meta.get("routing_hist"))
                if self.max_entries > 0:
                    self._remember_memory(toks, restored, dkey)
                return len(toks), restored

        return 0, None

    def store(
        self,
        ids: Sequence[int],
        snapshot: Prefix,
        *,
        scope: tuple[Any, ...] | None = None,
    ) -> None:
        """Store a `Prefix` snapshot in RAM (if `max_entries > 0`) and on disk (if `cache_dir` is set)."""
        dkey = self._disk_key_for_scope(scope)
        toks = [int(x) for x in ids]
        if len(toks) < self.min_tokens:
            return
        if self.max_entries > 0:
            self._remember_memory(toks, snapshot, dkey)
        if self.cache_dir is None:
            return
        rhist = _encode_routing_hist(scope)
        if self.defer_disk_save:
            to_flush: list[dict[str, Any]] = []
            with self._disk_lock:
                self._pending_disk = [
                    j for j in self._pending_disk if not (j["disk_key"] == dkey and j["tokens"] == toks)
                ]
                self._pending_disk.append(
                    {"tokens": toks, "snapshot": snapshot, "disk_key": dkey, "routing_hist": rhist}
                )
                # Keep at most 2 pending snapshots (checkpoint + full prompt) so RAM stays strictly bounded.
                if len(self._pending_disk) > 2:
                    to_flush = self._pending_disk[:-2]
                    self._pending_disk = self._pending_disk[-2:]
            for old_job in to_flush:
                self._persist_snapshot_to_disk(
                    old_job["tokens"],
                    old_job["snapshot"],
                    old_job["disk_key"],
                    async_io=True,
                    routing_hist=old_job.get("routing_hist"),
                )
            return
        self._persist_snapshot_to_disk(toks, snapshot, dkey, async_io=False, routing_hist=rhist)


__all__ = [
    "DEFAULT_ASYNC_STAGE_BYTES",
    "MAX_MISTRAL5_DELTA_CHAIN",
    "Mistral5PromptCache",
    "_is_growable_key",
    "_mistral5_disk_fingerprint",
    "_plan_prefix_specs",
    "_stream_restore_prefix",
]
