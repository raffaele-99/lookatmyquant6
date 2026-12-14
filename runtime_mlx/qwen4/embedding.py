"""Read untouched Qwen4 embedding rows directly from a packed safetensors file."""
from __future__ import annotations

import gc
import json
import mmap
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO

import numpy as np

from .codec import _pread_exact

_DEFAULT_EMBED_CACHE_BYTES = 4 * 1024 * 1024


_INDEX_DTYPES = {
    "I8": "i1", "U8": "u1", "I16": "<i2", "U16": "<u2",
    "I32": "<i4", "U32": "<u4", "I64": "<i8", "U64": "<u8",
}


@dataclass
class StreamingEmbedding:
    file: BinaryIO
    vocab_size: int
    dim: int
    base_offset: int
    dtype: str
    local_rows: np.ndarray | None
    max_cache_bytes: int = _DEFAULT_EMBED_CACHE_BYTES
    _cache: OrderedDict[int, bytes] = field(default_factory=OrderedDict, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _max_cache_rows: int = field(default=0, init=False, repr=False)
    _mm: mmap.mmap | None = field(default=None, init=False, repr=False)
    _mm_u2: np.ndarray | None = field(default=None, init=False, repr=False)
    cache_hits: int = field(default=0, init=False, repr=False)
    disk_reads: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        row_bytes = max(1, self.dim * 2)
        self._max_cache_rows = max(0, int(self.max_cache_bytes) // row_bytes)
        fd = self.file.fileno()
        fsize = os.fstat(fd).st_size
        end = self.base_offset + self.vocab_size * row_bytes
        if fsize >= end > self.base_offset:
            self._mm = mmap.mmap(fd, fsize, access=mmap.ACCESS_READ)
            self._mm_u2 = np.frombuffer(
                self._mm, dtype="<u2", count=self.vocab_size * self.dim, offset=self.base_offset,
            ).reshape(self.vocab_size, self.dim)

    @classmethod
    def open_if_dense(cls, path: Path, meta: dict[str, Any]) -> StreamingEmbedding | None:
        buckets = meta["buckets"]
        if len(buckets) != 1 or buckets[0]["fmt"] != "fp16":
            return None

        file = os.fdopen(os.open(path, os.O_RDONLY), "rb", buffering=0)
        try:
            fd = file.fileno()
            file_size = os.fstat(fd).st_size
            header_len = int.from_bytes(_pread_exact(fd, 8, 0), "little")
            data_start = 8 + header_len
            if header_len > 100_000_000 or data_start > file_size:
                raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
            header = json.loads(_pread_exact(fd, header_len, 8))
            vocab_size, dim = map(int, meta["shape"])

            def offset(name: str, shape: list[int], nbytes: int) -> int:
                entry = header[name]
                start, end = entry["data_offsets"]
                if (entry["shape"] != shape or end - start != nbytes
                        or start < 0 or data_start + end > file_size):
                    raise ValueError(f"Invalid shape or data offsets for {name} in {path}")
                return data_start + start

            bucket = int(buckets[0].get("bucket", 0))
            dense = f"b{bucket}.dense"
            dtype = header[dense]["dtype"]
            if dtype not in ("BF16", "F16"):
                file.close()
                return None
            base_offset = offset(dense, [vocab_size, dim], vocab_size * dim * 2)

            def index_blocks(name: str):
                if name not in header:
                    return
                index_dtype = np.dtype(_INDEX_DTYPES[header[name]["dtype"]])
                size = index_dtype.itemsize
                start = offset(name, [vocab_size], vocab_size * size)
                for lo in range(0, vocab_size, 16_384):
                    hi = min(lo + 16_384, vocab_size)
                    raw = _pread_exact(fd, (hi - lo) * size, start + lo * size)
                    yield lo, np.frombuffer(raw, dtype=index_dtype)

            if any(np.any(block != bucket) for _, block in index_blocks("row_to_bucket")):
                raise ValueError(f"Unknown embedding bucket in {path}")
            # Retain a row map only on the first mismatch. All earlier blocks
            # were identity and can be reconstructed without reading them again.
            local_rows = None
            # A rows-only bucket stores the inverse mapping (local row -> token).
            local_map = "row_to_local" if "row_to_local" in header else f"b{bucket}.rows"
            for lo, block in index_blocks(local_map):
                if block.min() < 0 or block.max() >= vocab_size:
                    raise ValueError(f"Invalid local embedding row in {path}")
                hi = lo + len(block)
                if local_rows is None and not np.array_equal(block, np.arange(lo, hi)):
                    local_rows = np.arange(vocab_size, dtype=block.dtype)
                if local_rows is not None and local_map == "row_to_local":
                    local_rows[lo:hi] = block
                elif local_rows is not None:
                    local_rows[block] = np.arange(lo, hi, dtype=block.dtype)
            return cls(file, vocab_size, dim, base_offset, dtype, local_rows)
        except BaseException:
            file.close()
            raise

    def lookup_bits(self, ids: np.ndarray) -> np.ndarray:
        """Read the original 16-bit values, retaining token order and repeated rows."""
        fd = self.file.fileno()
        if ids.dtype.kind not in "iu":
            raise IndexError("Embedding token ID outside vocabulary")
        row_bytes = self.dim * 2
        cap = self._max_cache_rows
        if ids.size == 1:
            token = int(ids.item())
            if not 0 <= token < self.vocab_size:
                raise IndexError("Embedding token ID outside vocabulary")
            row = token if self.local_rows is None else int(self.local_rows[token])
            if cap > 0:
                with self._lock:
                    cached = self._cache.get(row)
                    if cached is not None:
                        self._cache.move_to_end(row)
                        self.cache_hits += 1
                        return np.frombuffer(cached, dtype="<u2").reshape(*ids.shape, self.dim)
            raw = (
                self._mm_u2[row].tobytes()
                if self._mm_u2 is not None
                else _pread_exact(fd, row_bytes, self.base_offset + row * row_bytes)
            )
            if cap > 0:
                with self._lock:
                    self.disk_reads += 1
                    self._cache[row] = raw
                    self._cache.move_to_end(row)
                    if len(self._cache) > cap:
                        self._cache.popitem(last=False)
            else:
                self.disk_reads += 1
            return np.frombuffer(raw, dtype="<u2").reshape(*ids.shape, self.dim)

        tokens, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        if tokens.size and (tokens[0] < 0 or tokens[-1] >= self.vocab_size):
            raise IndexError("Embedding token ID outside vocabulary")
        rows = (tokens if self.local_rows is None else self.local_rows[tokens]).tolist()
        if not rows:
            return np.empty((*ids.shape, self.dim), dtype="<u2")
        if cap <= 0 or (self._mm_u2 is not None and len(rows) > cap):
            self.disk_reads += len(rows)
            if self._mm_u2 is not None:
                bits = np.ascontiguousarray(self._mm_u2[rows])
            else:
                raw = b"".join(_pread_exact(fd, row_bytes, self.base_offset + row * row_bytes) for row in rows)
                bits = np.frombuffer(raw, dtype="<u2").reshape(len(rows), self.dim)
            return bits[inverse].reshape(*ids.shape, self.dim)

        chunks: list[bytes | None] = [None] * len(rows)
        missing: list[tuple[int, int]] = []
        with self._lock:
            for idx, row in enumerate(rows):
                cached = self._cache.get(row)
                if cached is not None:
                    self._cache.move_to_end(row)
                    chunks[idx] = cached
                else:
                    missing.append((idx, row))
            self.cache_hits += len(rows) - len(missing)

        fetched: list[tuple[int, int, bytes]] = []
        mm_u2 = self._mm_u2
        for idx, row in missing:
            raw = mm_u2[row].tobytes() if mm_u2 is not None else _pread_exact(fd, row_bytes, self.base_offset + row * row_bytes)
            chunks[idx] = raw
            fetched.append((idx, row, raw))

        if fetched:
            with self._lock:
                self.disk_reads += len(fetched)
                for _, row, raw in fetched:
                    self._cache[row] = raw
                    self._cache.move_to_end(row)
                    if len(self._cache) > cap:
                        self._cache.popitem(last=False)

        raw_all = b"".join(c for c in chunks if c is not None)
        bits = np.frombuffer(raw_all, dtype="<u2").reshape(len(rows), self.dim)
        return bits[inverse].reshape(*ids.shape, self.dim)

    def lookup(self, ids: np.ndarray) -> np.ndarray:
        """Return the requested rows in float32, exactly representing either 16-bit format."""
        bits = self.lookup_bits(ids)
        if self.dtype == "BF16":
            return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return bits.view("<f2").astype(np.float32)

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
        self._mm_u2 = None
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
        self.file.close()
        self.local_rows = None
