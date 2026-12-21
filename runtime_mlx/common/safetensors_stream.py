"""Zero-copy 1-tensor-at-a-time streaming `.safetensors` I/O and disk prompt-cache hygiene."""
from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

import mlx.core as mx
import numpy as np

CACHE_FORMAT_VERSION = 1

ST_DTYPE_MAP: dict[Any, tuple[str, int]] = {
    mx.bfloat16: ("BF16", 2),
    mx.float16: ("F16", 2),
    mx.float32: ("F32", 4),
    mx.uint32: ("U32", 4),
    mx.int32: ("I32", 4),
    mx.uint16: ("U16", 2),
    mx.int16: ("I16", 2),
    mx.uint8: ("U8", 1),
    mx.int8: ("I8", 1),
    mx.uint64: ("U64", 8),
    mx.int64: ("I64", 8),
}
ST_STR_TO_MX: dict[str, Any] = {v[0]: k for k, v in ST_DTYPE_MAP.items()}


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically write compact JSON metadata via a temporary file and `os.replace`."""
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(obj, separators=(",", ":")))
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save_mlx(path: Path, tensors: dict[str, mx.array]) -> int:
    """Atomically save a dictionary of MLX arrays as `.safetensors` and return byte size."""
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp.safetensors")
    try:
        mx.save_safetensors(str(tmp), tensors)
        size = tmp.stat().st_size
        os.replace(tmp, path)
        return size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def mx_dtype_from_str(name: str):
    """Parse an MLX dtype from `str(dtype)` (for example `'mlx.core.bfloat16'` or `'bfloat16'`)."""
    return getattr(mx, name.split(".")[-1])


class _MappedSafetensorsHandle:
    """File-like wrapper holding an optional read-only `mmap` for zero-copy tensor slicing."""

    def __init__(self, fh: Any, mm: mmap.mmap | None):
        self._fh = fh
        self.mm = mm

    def read(self, n: int = -1) -> bytes:
        return self._fh.read(n)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def fileno(self) -> int:
        return self._fh.fileno()

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            finally:
                self.mm = None
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None

    def __enter__(self) -> "_MappedSafetensorsHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


_SAVE_EVAL_BATCH_BYTES = 32 * 1024 * 1024
_SAVE_WRITE_BUFFER_BYTES = 4 * 1024 * 1024


def _build_safetensors_header(
    specs: Sequence[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]],
) -> tuple[bytes, list[int], int]:
    """Compute safetensors JSON header bytes, per-tensor byte counts, and total data bytes."""
    hdr: dict[str, Any] = {}
    spec_bytes: list[int] = []
    off = 0
    for name, shape, dtype, _ in specs:
        st_dt, itemsize = ST_DTYPE_MAP[dtype]
        nel = 1
        for d in shape:
            nel *= int(d)
        nb = nel * itemsize
        hdr[name] = {"dtype": st_dt, "shape": [int(d) for d in shape], "data_offsets": [off, off + nb]}
        spec_bytes.append(nb)
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    return hb, spec_bytes, off


def stage_mlx_streaming(
    specs: Sequence[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]],
    *,
    max_stage_bytes: int,
    abort_check: Callable[[], bool] | None = None,
) -> tuple[bytes, list[bytes]] | None:
    """Materialise bounded streaming tensor specs on the MLX thread into immutable host byte chunks.

    Returns `None` if the total payload exceeds `max_stage_bytes` or if `abort_check()` triggers.
    """
    hb, spec_bytes, total_bytes = _build_safetensors_header(specs)
    if total_bytes > max_stage_bytes:
        return None
    chunks: list[bytes] = []
    pending: list[mx.array] = []
    pending_bytes = 0

    def _flush_pending() -> bool:
        nonlocal pending_bytes
        if not pending:
            return True
        if abort_check is not None and abort_check():
            pending.clear()
            pending_bytes = 0
            return False
        mx.eval(*pending)
        for arr in pending:
            chunks.append(np.asarray(arr.view(mx.uint8)).tobytes())
        pending.clear()
        pending_bytes = 0
        return True

    for (name, shape, dtype, producer), nb in zip(specs, spec_bytes):
        if abort_check is not None and abort_check():
            return None
        expected_shape = tuple(int(d) for d in shape)
        arr = mx.contiguous(producer())
        if tuple(int(d) for d in arr.shape) != expected_shape or arr.dtype != dtype:
            raise ValueError(
                f"Streaming producer mismatch for {name!r}: expected shape={expected_shape}, dtype={dtype}; "
                f"got shape={tuple(arr.shape)}, dtype={arr.dtype}"
            )
        if arr.size == 0:
            del arr
            continue
        pending.append(arr)
        pending_bytes += nb
        if pending_bytes >= _SAVE_EVAL_BATCH_BYTES:
            if not _flush_pending():
                return None
    if not _flush_pending():
        return None
    return hb, chunks


def atomic_write_staged_safetensors(path: Path, header_bytes: bytes, chunks: Sequence[bytes]) -> int:
    """Atomically write pre-staged safetensors header and byte chunks without touching MLX."""
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp.safetensors")
    try:
        with open(tmp, "wb", buffering=_SAVE_WRITE_BUFFER_BYTES) as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for chunk in chunks:
                if chunk:
                    f.write(chunk)
        size = tmp.stat().st_size
        os.replace(tmp, path)
        return size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save_mlx_streaming(
    path: Path,
    specs: Sequence[tuple[str, tuple[int, ...], Any, Callable[[], mx.array]]],
    *,
    abort_check: Callable[[], bool] | None = None,
) -> int:
    """Write a standard `.safetensors` file streaming bounded batches with minimal GPU syncs.

    Returns `-1` without committing if `abort_check()` returns True before completion.
    """
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp.safetensors")
    hb, spec_bytes, _ = _build_safetensors_header(specs)
    try:
        aborted = False
        with open(tmp, "wb", buffering=_SAVE_WRITE_BUFFER_BYTES) as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            pending: list[mx.array] = []
            pending_bytes = 0

            def _flush_pending() -> bool:
                nonlocal pending_bytes
                if not pending:
                    return True
                if abort_check is not None and abort_check():
                    pending.clear()
                    pending_bytes = 0
                    return False
                mx.eval(*pending)
                for arr in pending:
                    raw = memoryview(np.asarray(arr.view(mx.uint8)))
                    f.write(raw)
                    del raw
                pending.clear()
                pending_bytes = 0
                return True

            for (name, shape, dtype, producer), nb in zip(specs, spec_bytes):
                if abort_check is not None and abort_check():
                    aborted = True
                    break
                expected_shape = tuple(int(d) for d in shape)
                arr = mx.contiguous(producer())
                if tuple(int(d) for d in arr.shape) != expected_shape or arr.dtype != dtype:
                    raise ValueError(
                        f"Streaming producer mismatch for {name!r}: expected shape={expected_shape}, dtype={dtype}; "
                        f"got shape={tuple(arr.shape)}, dtype={arr.dtype}"
                    )
                if arr.size == 0:
                    del arr
                    continue
                pending.append(arr)
                pending_bytes += nb
                if pending_bytes >= _SAVE_EVAL_BATCH_BYTES:
                    if not _flush_pending():
                        aborted = True
                        break
            if not aborted and not _flush_pending():
                aborted = True
        if aborted:
            tmp.unlink(missing_ok=True)
            return -1
        size = tmp.stat().st_size
        os.replace(tmp, path)
        return size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def open_safetensors_header(path: Path) -> tuple[Any, dict[str, Any], int]:
    """Open a `.safetensors` file and return `(handle, header_dict, data_base_offset)`."""
    f = open(path, "rb")
    try:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        return _MappedSafetensorsHandle(f, None), hdr, 8 + hlen
    except Exception:
        f.close()
        raise


def read_safetensors_tensor(fh: Any, hdr: dict[str, Any], data_base: int, name: str) -> mx.array:
    """Read a single tensor by name from an open `.safetensors` handle."""
    info = hdr[name]
    lo, hi = info["data_offsets"]
    dt = ST_STR_TO_MX[info["dtype"]]
    shape = info["shape"]
    if hi == lo:
        return mx.zeros(tuple(shape), dtype=dt)
    nbytes = hi - lo
    offset = data_base + lo
    fileno_fn = getattr(fh, "fileno", None)
    if callable(fileno_fn):
        try:
            fd = fileno_fn()
            raw = os.pread(fd, nbytes, offset)
            if len(raw) == nbytes:
                return mx.array(np.frombuffer(raw, dtype=np.uint8)).view(dt).reshape(shape)
        except OSError:
            pass
    mm = getattr(fh, "mm", None)
    if mm is not None:
        mv = memoryview(mm)
        sl = mv[offset : offset + nbytes]
        try:
            arr = mx.array(np.frombuffer(sl, dtype=np.uint8)).view(dt).reshape(shape)
        finally:
            sl.release()
            mv.release()
        return arr
    fh.seek(offset)
    raw = fh.read(nbytes)
    return mx.array(np.frombuffer(raw, dtype=np.uint8)).view(dt).reshape(shape)


def sweep_disk_cache_index(
    cache_dir: Path,
    *,
    prefix: str,
    format_version: int,
) -> dict[str, dict[str, Any]]:
    """Sweep stale temp, corrupt, version-mismatched, and orphan files in `cache_dir`."""
    index: dict[str, dict[str, Any]] = {}
    for tmp in cache_dir.glob(f".{prefix}*.tmp*"):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    for mp in sorted(cache_dir.glob(f"{prefix}*.meta.json")):
        try:
            meta = json.loads(mp.read_text())
            if not isinstance(meta, dict):
                raise ValueError("meta must be a dict")
            eid = meta["id"]
            if not isinstance(eid, str) or not eid:
                raise ValueError("missing id")
            if meta.get("version") != format_version:
                mp.unlink(missing_ok=True)
                continue
            if not (cache_dir / f"{eid}.safetensors").exists():
                mp.unlink(missing_ok=True)
                continue
            index[eid] = meta
        except Exception:
            try:
                mp.unlink(missing_ok=True)
            except OSError:
                pass
            continue
    for tp in cache_dir.glob(f"{prefix}*.safetensors"):
        eid = tp.name[: -len(".safetensors")]
        if eid not in index:
            try:
                tp.unlink(missing_ok=True)
            except OSError:
                pass
    return index


def resolve_delta_chain(
    disk_index: dict[str, dict[str, Any]],
    cache_dir: Path,
    eid: str,
) -> list[tuple[dict[str, Any], Path]] | None:
    """Resolve `eid` back to its base snapshot as `[(base_meta, path), ..., (leaf_meta, path)]`."""
    chain: list[tuple[dict[str, Any], Path]] = []
    seen: set[str] = set()
    cur: str | None = eid
    while cur is not None:
        if cur in seen or cur not in disk_index:
            return None
        seen.add(cur)
        meta = disk_index[cur]
        tp = cache_dir / f"{cur}.safetensors"
        if not tp.exists():
            return None
        chain.append((meta, tp))
        cur = meta.get("parent_id")
    chain.reverse()
    return chain


def best_disk_prefix(
    disk_index: dict[str, dict[str, Any]],
    cache_dir: Path,
    ids: list[int],
    disk_key: str,
    *,
    strict: bool = True,
) -> dict[str, Any] | None:
    """Find the longest indexed entry matching a prefix of `ids` with an intact delta chain."""
    best = None
    for meta in disk_index.values():
        if meta.get("disk_key") != disk_key:
            continue
        toks = meta["tokens"]
        n = len(toks)
        if (n < len(ids) if strict else n <= len(ids)) and (best is None or n > len(best["tokens"])):
            if ids[:n] == toks and resolve_delta_chain(disk_index, cache_dir, meta["id"]) is not None:
                best = meta
    return best


def _unlink_entry(cache_dir: Path, eid: str) -> None:
    for p in (cache_dir / f"{eid}.meta.json", cache_dir / f"{eid}.safetensors"):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def prune_superseded_chains(
    disk_index: dict[str, dict[str, Any]],
    cache_dir: Path,
    new_eid: str,
) -> int:
    """Prune unreferenced strict-prefix chains superseded by a fresh base snapshot `new_eid`."""
    if new_eid not in disk_index:
        return 0
    new_meta = disk_index[new_eid]
    if new_meta.get("parent_id") is not None:
        return 0
    dkey = new_meta.get("disk_key")
    toks = new_meta["tokens"]
    n_new = len(toks)
    removed = 0
    while True:
        referenced = {m.get("parent_id") for m in disk_index.values() if m.get("parent_id")}
        doomed = [
            eid for eid, m in disk_index.items()
            if eid != new_eid
            and eid not in referenced
            and m.get("disk_key") == dkey
            and len(m["tokens"]) < n_new
            and toks[: len(m["tokens"])] == m["tokens"]
        ]
        if not doomed:
            break
        for eid in doomed:
            disk_index.pop(eid, None)
            _unlink_entry(cache_dir, eid)
            removed += 1
    return removed


def evict_disk_lru(
    disk_index: dict[str, dict[str, Any]],
    cache_dir: Path,
    max_disk_bytes: int,
) -> int:
    """Enforce `max_disk_bytes` using parent-safe leaf-first LRU eviction."""
    if max_disk_bytes <= 0:
        return 0
    total = sum(int(m.get("bytes", 0)) for m in disk_index.values())
    if total <= max_disk_bytes:
        return 0
    evicted = 0
    while total > max_disk_bytes and disk_index:
        referenced = {m.get("parent_id") for m in disk_index.values() if m.get("parent_id")}
        leaves = [m for eid, m in disk_index.items() if eid not in referenced]
        if not leaves:
            break
        victim = min(leaves, key=lambda m: float(m.get("used_at", 0.0)))
        eid = victim["id"]
        total -= int(victim.get("bytes", 0))
        disk_index.pop(eid, None)
        _unlink_entry(cache_dir, eid)
        evicted += 1
    return evicted
