"""Clean-mmap BF16 hot-embedding table writer and zero-GPU-RAM reader for Apple Silicon MLX."""
from __future__ import annotations

import ctypes
import errno
import gc
import mmap
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
import numpy as np

from .metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from .native_metal import LamqPtrView, mx_ptr_view

_LOW_RAM_EMBED_ROWS = 16384
_MMAP_EMBED_ROWS = 32768
_HIGH_RAM_EMBED_ROWS = 65536
_PAGE_SIZE = max(16384, mmap.PAGESIZE)

_LIBC = ctypes.CDLL(None, use_errno=True)
_PREAD = _LIBC.pread
_PREAD.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_PREAD.restype = ctypes.c_ssize_t
_MINCORE = getattr(_LIBC, "mincore", None)
if _MINCORE is not None:
    _MINCORE.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    _MINCORE.restype = ctypes.c_int


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def mmap_embed_enabled(env_var: str = "LAMQ_MMAP_EMBED") -> bool:
    """Return True if clean-mmap BF16 embedding tables are enabled on macOS."""
    if sys.platform != "darwin":
        return False
    return _parse_bool_env(env_var, True)


def default_hot_embed_rows(
    vocab_size: int | None = None,
    *,
    ram_bytes: int | None = None,
    env_var: str = "LAMQ_GPU_EMBED_ROWS",
) -> int:
    """Resolve hardware-aware hot-embedding row count (`auto`: 32768 mmap / 16384 <=28 GiB, 65536 >28 GiB)."""
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        total = apple_silicon_memory_bytes() if ram_bytes is None else int(ram_bytes)
        if total > HIGH_RAM_BYTES:
            rows = _HIGH_RAM_EMBED_ROWS
        elif mmap_embed_enabled():
            rows = _MMAP_EMBED_ROWS
        else:
            rows = _LOW_RAM_EMBED_ROWS
    else:
        val = raw.strip().lower()
        if val in ("0", "false", "no", "off"):
            rows = 0
        else:
            rows = max(0, int(val))
    if vocab_size is not None:
        rows = min(rows, int(vocab_size))
    return rows


def _read_into(fd: int, offset: int, buf: mx.array) -> None:
    """Read `buf.nbytes` from `fd` at `offset` directly into an evaluated MLX unified-memory buffer."""
    address = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(buf)))
    pos = 0
    total = int(buf.nbytes)
    while pos < total:
        n = _PREAD(fd, address + pos, min(64 << 20, total - pos), offset + pos)
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            raise EOFError(f"short read at offset {offset + pos}")
        pos += n


def _mmap_is_warm(mm: mmap.mmap | None, *, threshold: float = 0.90, limit_bytes: int | None = None) -> bool:
    """Return True when >= `threshold` of `mm`'s pages are resident in XNU UBC."""
    if sys.platform != "darwin" or mm is None or _MINCORE is None:
        return False
    n = len(mm) if limit_bytes is None else min(len(mm), int(limit_bytes))
    if n < 65536:
        return False
    npages = (n + _PAGE_SIZE - 1) // _PAGE_SIZE
    vec = (ctypes.c_ubyte * npages)()
    arr = np.frombuffer(mm, dtype=np.uint8, count=n)
    try:
        rc = _MINCORE(
            ctypes.c_void_p(int(arr.ctypes.data)),
            ctypes.c_size_t(n),
            ctypes.cast(vec, ctypes.c_char_p),
        )
    finally:
        del arr
    if rc != 0:
        return False
    resident = int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))
    return (resident / npages) >= threshold


def _promote_mmap_active(mm: mmap.mmap | None, *, limit_bytes: int | None = None) -> None:
    """Touch 1 byte per Apple Silicon page to promote clean-mmap pages to the XNU ACTIVE queue."""
    if sys.platform != "darwin" or mm is None:
        return
    n = len(mm) if limit_bytes is None else min(len(mm), int(limit_bytes))
    if n < _PAGE_SIZE:
        return
    arr = np.frombuffer(mm, dtype=np.uint8, count=n)
    try:
        int(arr[::_PAGE_SIZE].sum())
    finally:
        del arr


def warm_mmap_active(fd: int, mm: mmap.mmap | None, *, offset: int = 0, limit_bytes: int | None = None) -> None:
    """Warm a clean-mmap region into XNU UBC sequentially (0 MiB phys_footprint) and promote ACTIVE."""
    if sys.platform != "darwin" or mm is None:
        return
    avail = max(0, len(mm) - int(offset))
    n = avail if limit_bytes is None else min(avail, int(limit_bytes))
    if n < _PAGE_SIZE:
        return
    if offset == 0 and _mmap_is_warm(mm, threshold=0.95, limit_bytes=n):
        _promote_mmap_active(mm, limit_bytes=n)
        return
    chunk = 4 << 20
    pos = 0
    while pos < n:
        data = os.pread(fd, min(chunk, n - pos), int(offset) + pos)
        if not data:
            break
        pos += len(data)
    if offset == 0:
        _promote_mmap_active(mm, limit_bytes=n)


def _float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 uint16 bit pattern."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    # Preserve NaN payloads as quiet NaN rather than overflowing to Inf.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        out = np.where(is_nan, np.uint16(0x7FC0), out)
    return out


def _chunk_to_bf16_u16(chunk: mx.array | np.ndarray) -> np.ndarray:
    """Convert a 2D `mx.array` or `np.ndarray` row chunk into C-contiguous little-endian BF16 `uint16`."""
    if isinstance(chunk, mx.array):
        if chunk.ndim != 2:
            raise ValueError(f"Expected 2D embedding chunk, got shape {tuple(chunk.shape)}")
        bf = chunk if chunk.dtype == mx.bfloat16 else chunk.astype(mx.bfloat16)
        u16_mx = bf.view(mx.uint16)
        mx.eval(u16_mx)
        return np.ascontiguousarray(np.asarray(u16_mx, dtype="<u2"))
    arr = np.asarray(chunk)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding chunk, got shape {arr.shape}")
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype="<u2")
    if arr.dtype == np.float32:
        return _float32_to_bf16_u16(arr)
    return _float32_to_bf16_u16(arr.astype(np.float32, copy=False))


@dataclass(frozen=True)
class HotEmbedSpec:
    """Metadata describing a clean-mmap BF16 embedding binary file."""

    path: Path
    vocab_size: int
    dim: int
    nbytes: int
    dtype: str = "bfloat16"
    byte_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.path.name,
            "vocab_size": int(self.vocab_size),
            "dim": int(self.dim),
            "nbytes": int(self.nbytes),
            "dtype": self.dtype,
            "byte_offset": int(self.byte_offset),
        }

    @classmethod
    def from_dict(cls, meta: dict[str, Any], *, base_dir: str | Path | None = None) -> HotEmbedSpec:
        raw_path = meta.get("path") or meta.get("file")
        if not raw_path:
            raise ValueError("HotEmbedSpec metadata missing 'file' or 'path'")
        p = Path(raw_path)
        if base_dir is not None and not p.is_absolute():
            p = Path(base_dir) / p
        vocab_size = int(meta["vocab_size"])
        dim = int(meta["dim"])
        nbytes = int(meta.get("nbytes", vocab_size * dim * 2))
        return cls(
            path=p,
            vocab_size=vocab_size,
            dim=dim,
            nbytes=nbytes,
            dtype=str(meta.get("dtype", "bfloat16")),
            byte_offset=int(meta.get("byte_offset", 0)),
        )


def write_hot_embed(
    path: str | Path,
    weights: mx.array | np.ndarray | Iterable[mx.array | np.ndarray],
    *,
    vocab_size: int | None = None,
    dim: int | None = None,
    chunk_rows: int = 4096,
) -> HotEmbedSpec:
    """Atomically write a raw row-major BF16 embedding table suitable for zero-GPU-RAM clean-mmap.

    Accepts either a full 2D `(vocab_size, dim)` array (`mx.array` or `np.ndarray`) or an
    iterable of 2D row chunks for streaming conversion with low peak RAM.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    total_rows = 0
    inferred_dim = None if dim is None else int(dim)
    try:
        with os.fdopen(fd, "wb") as f:
            if isinstance(weights, (mx.array, np.ndarray)):
                if weights.ndim != 2:
                    raise ValueError(f"Expected 2D embedding weight matrix, got shape {tuple(weights.shape)}")
                rows_all, cols_all = int(weights.shape[0]), int(weights.shape[1])
                if inferred_dim is not None and cols_all != inferred_dim:
                    raise ValueError(f"Expected dim={inferred_dim}, got {cols_all}")
                inferred_dim = cols_all
                for start in range(0, rows_all, chunk_rows):
                    end = min(start + chunk_rows, rows_all)
                    u16 = _chunk_to_bf16_u16(weights[start:end])
                    f.write(memoryview(u16).cast("B"))
                    total_rows += end - start
            else:
                for chunk in weights:
                    u16 = _chunk_to_bf16_u16(chunk)
                    c_rows, c_dim = int(u16.shape[0]), int(u16.shape[1])
                    if c_rows == 0:
                        continue
                    if inferred_dim is None:
                        inferred_dim = c_dim
                    elif c_dim != inferred_dim:
                        raise ValueError(f"Inconsistent chunk dim: expected {inferred_dim}, got {c_dim}")
                    f.write(memoryview(u16).cast("B"))
                    total_rows += c_rows
            f.flush()
            os.fsync(f.fileno())

        if inferred_dim is None or total_rows <= 0:
            raise ValueError("write_hot_embed received empty weights")
        if vocab_size is not None and total_rows != int(vocab_size):
            raise ValueError(f"Expected vocab_size={vocab_size}, wrote {total_rows} rows")
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return HotEmbedSpec(
        path=dst,
        vocab_size=total_rows,
        dim=inferred_dim,
        nbytes=total_rows * inferred_dim * 2,
        dtype="bfloat16",
        byte_offset=0,
    )


class HotEmbedTable:
    """Zero-GPU-RAM clean-mmap BF16 embedding table with MLX lookup and Metal 4 pointer bridge.

    On macOS, maps the raw BF16 file read-only (`MAP_PRIVATE`/clean-mmap) so pages reside in
    XNU's Unified Buffer Cache with 0 B MLX Metal allocation and 0 B dirty `phys_footprint`,
    while exposing a zero-copy `LamqPtrView` for `newBufferWithBytesNoCopy:` Metal 4 kernels.
    Falls back cleanly to a GPU-resident `mx.bfloat16` prefix table when `use_mmap=False`.
    """

    def __init__(
        self,
        source: str | Path | int | Any,
        vocab_size: int,
        dim: int,
        *,
        hot_rows: int | None = None,
        byte_offset: int = 0,
        use_mmap: bool | None = None,
        warm_hot_rows: bool = False,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.byte_offset = int(byte_offset)
        if self.vocab_size <= 0 or self.dim <= 0:
            raise ValueError(f"vocab_size and dim must be positive, got ({vocab_size}, {dim})")
        if self.byte_offset < 0:
            raise ValueError(f"byte_offset must be non-negative, got {byte_offset}")

        self.total_bytes = self.vocab_size * self.dim * 2
        self._owned_fd: int | None = None
        self._fd: int
        self._path: Path | None = None

        if isinstance(source, (str, Path)):
            self._path = Path(source)
            self._fd = os.open(str(self._path), os.O_RDONLY)
            self._owned_fd = self._fd
        elif isinstance(source, int):
            self._fd = int(source)
        elif hasattr(source, "fileno"):
            self._fd = int(source.fileno())
        else:
            raise TypeError(f"Unsupported HotEmbedTable source: {type(source).__name__}")

        self._mm: mmap.mmap | None = None
        self._mm_u16: np.ndarray | None = None
        self._mm_len: int = 0
        self.table: mx.array | None = None

        want_mmap = mmap_embed_enabled() if use_mmap is None else bool(use_mmap)
        if hot_rows is None:
            self.hot_rows = self.vocab_size if want_mmap else default_hot_embed_rows(self.vocab_size)
        else:
            self.hot_rows = max(0, min(int(hot_rows), self.vocab_size))

        try:
            fsize = os.fstat(self._fd).st_size
            req_end = self.byte_offset + self.total_bytes
            if fsize < req_end:
                raise ValueError(
                    f"Embedding file too small: size={fsize}, need at least {req_end} "
                    f"(offset={self.byte_offset}, vocab={self.vocab_size}, dim={self.dim})"
                )

            if want_mmap:
                map_len = req_end
                mm = mmap.mmap(self._fd, map_len, access=mmap.ACCESS_READ)
                self._mm = mm
                self._mm_len = map_len
                self._mm_u16 = np.frombuffer(
                    mm,
                    dtype="<u2",
                    count=self.vocab_size * self.dim,
                    offset=self.byte_offset,
                ).reshape(self.vocab_size, self.dim)
                if warm_hot_rows and self.hot_rows > 0:
                    warm_mmap_active(
                        self._fd,
                        mm,
                        offset=self.byte_offset,
                        limit_bytes=self.hot_rows * self.dim * 2,
                    )
            else:
                load_rows = self.hot_rows if self.hot_rows > 0 else self.vocab_size
                nbytes = load_rows * self.dim * 2
                buf = mx.empty((nbytes,), dtype=mx.uint8)
                mx.eval(buf)
                _read_into(self._fd, self.byte_offset, buf)
                self.table = buf.view(mx.bfloat16).reshape(load_rows, self.dim)
                mx.eval(self.table)
                self.hot_rows = load_rows
        except BaseException:
            self.close()
            raise

    @classmethod
    def open(
        cls,
        path: str | Path,
        vocab_size: int,
        dim: int,
        **kwargs: Any,
    ) -> HotEmbedTable:
        """Open a BF16 embedding file by path."""
        return cls(Path(path), vocab_size, dim, **kwargs)

    @classmethod
    def from_spec(cls, spec: HotEmbedSpec, **kwargs: Any) -> HotEmbedTable:
        """Open a `HotEmbedTable` from a `HotEmbedSpec` metadata record."""
        return cls(
            spec.path,
            spec.vocab_size,
            spec.dim,
            byte_offset=spec.byte_offset,
            **kwargs,
        )

    @property
    def dtype(self) -> mx.Dtype:
        return mx.bfloat16

    @property
    def hidden_size(self) -> int:
        return self.dim

    @property
    def shape(self) -> tuple[int, int]:
        return (self.vocab_size, self.dim)

    @property
    def is_mmap(self) -> bool:
        return self._mm_u16 is not None

    @property
    def is_active(self) -> bool:
        return self._mm_u16 is not None or self.table is not None

    @property
    def gpu_nbytes(self) -> int:
        """MLX/Metal heap bytes owned by this table (`0` when clean-mmap backed)."""
        return int(self.table.nbytes) if self.table is not None else 0

    @property
    def nbytes(self) -> int:
        """Alias for `gpu_nbytes` matching `HotEmbedCache` convention (`0` for clean-mmap)."""
        return self.gpu_nbytes

    @property
    def raw_buffer(self) -> np.ndarray | None:
        """Zero-copy `[vocab_size, dim]` uint16 BF16 view when clean-mmap backed, else None."""
        return self._mm_u16

    def raw_ptr(self, *, hot_only: bool = False) -> tuple[int, int]:
        """Return `(address_u64, nbytes_u64)` pointing directly to the raw BF16 rows."""
        if self._mm_u16 is not None:
            rows = self.hot_rows if hot_only else self.vocab_size
            if rows <= 0:
                return (0, 0)
            raw_bytes = rows * self.dim * 2
            avail = self._mm_len - self.byte_offset
            map_bytes = min(avail, (raw_bytes + _PAGE_SIZE - 1) & ~(_PAGE_SIZE - 1))
            return (int(self._mm_u16.ctypes.data), int(map_bytes))
        if self.table is not None:
            view = mx_ptr_view(self.table)
            return (int(view.ptr), int(view.nbytes))
        return (0, 0)

    def gpu_ptr_view(self, *, hot_only: bool = False) -> LamqPtrView:
        """Return a zero-copy `LamqPtrView` for native Metal 4 `newBufferWithBytesNoCopy:` binding."""
        ptr, nbytes = self.raw_ptr(hot_only=hot_only)
        return LamqPtrView(ptr, nbytes)

    def in_hot_prefix(self, token_id: int) -> bool:
        return self.is_active and 0 <= int(token_id) < self.hot_rows

    def all_in_hot_prefix(self, token_ids: Any) -> bool:
        if not self.is_active or self.hot_rows <= 0:
            return False
        arr = np.asarray(token_ids, dtype=np.int64)
        return bool(arr.size > 0 and int(arr.min()) >= 0 and int(arr.max()) < self.hot_rows)

    def warm(self, num_rows: int | None = None) -> None:
        """Sequentially fault clean-mmap pages into XNU UBC and promote to ACTIVE."""
        if self._mm is None:
            return
        rows = self.hot_rows if num_rows is None else max(0, min(int(num_rows), self.vocab_size))
        if rows > 0:
            warm_mmap_active(
                self._fd,
                self._mm,
                offset=self.byte_offset,
                limit_bytes=rows * self.dim * 2,
            )

    def lookup_np(self, token_ids: Any) -> np.ndarray:
        """Return C-contiguous `uint16` BF16 bits of shape `(*ids.shape, dim)`."""
        if not self.is_active:
            raise RuntimeError("HotEmbedTable is closed")
        ids = np.asarray(token_ids)
        if ids.dtype.kind not in "iu":
            raise IndexError(f"Embedding token IDs must be integer typed, got {ids.dtype}")
        if ids.size == 0:
            return np.empty((*ids.shape, self.dim), dtype="<u2")
        ids_i64 = ids.astype(np.int64, copy=False)
        lo = int(ids_i64.min())
        hi = int(ids_i64.max())
        if self._mm_u16 is not None:
            if lo < 0 or hi >= self.vocab_size:
                raise IndexError(f"Token ID outside [0, {self.vocab_size}): range [{lo}, {hi}]")
            return np.ascontiguousarray(self._mm_u16[ids_i64])
        assert self.table is not None
        loaded = int(self.table.shape[0])
        if lo < 0 or hi >= loaded:
            raise IndexError(f"Token ID outside loaded GPU rows [0, {loaded}): range [{lo}, {hi}]")
        gathered = self.table[mx.array(ids_i64, dtype=mx.int32)].view(mx.uint16)
        mx.eval(gathered)
        return np.ascontiguousarray(np.asarray(gathered, dtype="<u2"))

    def lookup_mlx(self, token_ids: Any, *, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        """Gather embeddings as an `mx.array` of shape `(*ids.shape, dim)` in `dtype`."""
        if not self.is_active:
            raise RuntimeError("HotEmbedTable is closed")
        if self.table is not None:
            loaded = int(self.table.shape[0])
            if isinstance(token_ids, mx.array):
                if token_ids.size == 0:
                    return mx.empty((*token_ids.shape, self.dim), dtype=dtype)
                ids_np = np.asarray(token_ids, dtype=np.int64)
                if int(ids_np.min()) < 0 or int(ids_np.max()) >= loaded:
                    raise IndexError(f"Token ID outside loaded GPU rows [0, {loaded})")
                out = self.table[token_ids.astype(mx.int32)]
            else:
                ids_np = np.asarray(token_ids)
                if ids_np.dtype.kind not in "iu":
                    raise IndexError(f"Embedding token IDs must be integer typed, got {ids_np.dtype}")
                if ids_np.size == 0:
                    return mx.empty((*ids_np.shape, self.dim), dtype=dtype)
                ids_i64 = ids_np.astype(np.int64, copy=False)
                if int(ids_i64.min()) < 0 or int(ids_i64.max()) >= loaded:
                    raise IndexError(f"Token ID outside loaded GPU rows [0, {loaded})")
                out = self.table[mx.array(ids_i64, dtype=mx.int32)]
            return out if out.dtype == dtype else out.astype(dtype)

        # Clean-mmap path: zero GPU weight RAM!
        if isinstance(token_ids, mx.array):
            ids_np = np.asarray(token_ids)
        else:
            ids_np = np.asarray(token_ids)
        bits = self.lookup_np(ids_np)
        out = mx.array(bits).view(mx.bfloat16)
        return out if dtype == mx.bfloat16 else out.astype(dtype)

    def lookup_single_mlx(self, token_id: int, *, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        """Fast lookup for a single token ID -> `[1, dim]` array."""
        return self.lookup_mlx(np.array([int(token_id)], dtype=np.int64), dtype=dtype)

    def __call__(self, token_ids: Any) -> mx.array:
        return self.lookup_mlx(token_ids)

    def as_linear(self, x: mx.array, *, chunk_rows: int = 16384) -> mx.array:
        """Project `x` against this embedding table as a tied `lm_head` without materialising full GPU weights."""
        if not self.is_active:
            raise RuntimeError("HotEmbedTable is closed")
        if self.table is not None and int(self.table.shape[0]) == self.vocab_size:
            w = self.table if self.table.dtype == x.dtype else self.table.astype(x.dtype)
            return mx.matmul(x, w.T)
        if self._mm_u16 is None:
            raise RuntimeError("HotEmbedTable cannot run tied as_linear on a partial non-mmap GPU prefix")
        parts: list[mx.array] = []
        for start in range(0, self.vocab_size, int(chunk_rows)):
            end = min(start + int(chunk_rows), self.vocab_size)
            w = mx.array(np.ascontiguousarray(self._mm_u16[start:end])).view(mx.bfloat16)
            if w.dtype != x.dtype:
                w = w.astype(x.dtype)
            parts.append(mx.matmul(x, w.T))
        return mx.concatenate(parts, axis=-1)

    def close(self) -> None:
        self._mm_u16 = None
        if self._mm is not None:
            mm = self._mm
            self._mm = None
            try:
                mm.close()
            except BufferError:
                gc.collect()
                try:
                    mm.close()
                except BufferError:
                    pass
        if self._owned_fd is not None:
            fd = self._owned_fd
            self._owned_fd = None
            try:
                os.close(fd)
            except OSError:
                pass
        self.table = None

    def __enter__(self) -> HotEmbedTable:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "HotEmbedSpec",
    "HotEmbedTable",
    "default_hot_embed_rows",
    "mmap_embed_enabled",
    "warm_mmap_active",
    "write_hot_embed",
]
