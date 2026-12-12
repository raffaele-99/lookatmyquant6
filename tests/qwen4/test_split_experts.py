"""Split checkpoint I/O, memory bounds and expert numerics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from runtime_mlx.qwen4 import codec
from runtime_mlx.qwen4.codec import ColdExpertBlobStore


def _store(tmp_path, capacity):
    data = np.arange(128, dtype=np.int32).reshape(8, 16)
    size = data[0].nbytes
    (tmp_path / "experts.bin").write_bytes(data.tobytes())
    index = {
        str(i): {
            "offset": i * size, "nbytes": size, "gu_fmt": "rtr2", "dn_fmt": "rtr3",
            "parts": [
                {"side": "gu", "name": "codes", "dtype": "int32", "shape": [2, 4], "nbytes": 32},
                {"side": "dn", "name": "scales", "dtype": "float16", "shape": [8], "nbytes": 16},
            ],
        }
        for i in range(len(data))
    }
    layer = {"experts": {"cold_file": "experts.bin", "cold_index": index}}
    return ColdExpertBlobStore(tmp_path, [layer, layer], max_cache_bytes=capacity * size)


def test_cold_batch_order_parallel_reads_and_lru(tmp_path, monkeypatch):
    store = _store(tmp_path, 2)
    barrier = Barrier(2, timeout=5)
    pread = codec._pread_exact

    def read(*args):
        barrier.wait()
        return pread(*args)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(codec, "_pread_exact", read)
            a, b, again = store.get_experts_raw(0, [5, 1, 5])
        assert a is again
        assert (store.misses, store.hits, store.bytes_read, store.cur_bytes) == (2, 1, 128, 128)
        assert not a["gu"]["codes"].flags.writeable
        assert b["gu"]["codes"][0, 0] == 16
        assert store.get_expert_raw(1, 5) is not a
        assert store.get_expert_raw(0, 5) is a
        assert store.get_expert_raw(0, 1) is not b
        assert (store.misses, store.hits, store.cur_bytes) == (4, 2, 128)
        # A caller can still use an evicted view.
        np.testing.assert_array_equal(a["gu"]["codes"].reshape(-1), np.arange(80, 88))
    finally:
        store.close()
    assert not store._fds and not store._cache and store.cur_bytes == 0


def test_cold_reads_with_disabled_cache_and_short_file(tmp_path):
    store = _store(tmp_path, 0)
    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            results = list(callers.map(lambda i: store.get_experts_raw(i, [7, 3, 6]), [0, 1]))
        assert all(row[0]["gu"]["codes"][0, 0] == 112 for row in results)
        assert store.misses == 6 and store.cur_bytes == 0
        (tmp_path / "experts.bin").write_bytes(b"")
        with pytest.raises(EOFError, match="short pread"):
            store.get_experts_raw(0, [1, 5])
    finally:
        store.close()
    store.close()
