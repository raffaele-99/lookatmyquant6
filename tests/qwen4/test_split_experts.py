"""Split checkpoint I/O, memory bounds and expert numerics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from runtime_mlx.qwen4 import codec
from runtime_mlx.qwen4.codec import ColdExpertBlobStore


def _store(tmp_path, capacity, **options):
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
    return ColdExpertBlobStore(tmp_path, [layer, layer], max_cache_bytes=capacity * size, **options)


def test_layer_admission_resists_scans_and_changes_with_the_workload(tmp_path):
    store = _store(tmp_path, 4, cache_by_layer=True)
    try:
        first = store.get_experts_raw(0, [7, 6])
        for i in range(6):
            store.get_experts_raw(1, list(range(8)))
            batch = store.get_experts_raw(0, [i, 7, 6, 7])
            assert batch[1] is batch[3] is first[0]
            assert batch[2] is first[1]
            assert store.cur_bytes == store.max_cache_bytes
        recent = store.get_experts_raw(0, [0, 1])
        for _ in range(4):
            recent = store.get_experts_raw(0, [0, 1])
        assert store.get_expert_raw(0, 1) is recent[1]
        assert store.get_expert_raw(0, 7) is not first[0]
        assert store.cur_bytes <= store.max_cache_bytes
    finally:
        store.close()
    assert not store._cache and not store._admission and store.cur_bytes == 0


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


@pytest.mark.parametrize(("capacity", "per_layer"), [(0, False), (6, False), (6, True)])
def test_packed_reads_share_records_without_pinning_batches(tmp_path, monkeypatch, capacity, per_layer):
    import weakref

    store = _store(tmp_path, capacity, cache_by_layer=per_layer)
    preadv = getattr(codec.os, "preadv", None)
    if preadv:
        monkeypatch.setattr(codec.os, "preadv", lambda fd, parts, pos: preadv(fd, [parts[0][:7]], pos))
    try:
        store.get_expert_raw(0, 3)
        raw, offsets = store.get_experts_packed(0, [1, 3, 7])
        assert store.hits == int(capacity > 0)
        np.testing.assert_array_equal(offsets, [0, 64, 128])
        expected = np.arange(128, dtype=np.int32).reshape(8, 16)[[1, 3, 7]]
        np.testing.assert_array_equal(raw.view(np.int32).reshape(3, 16), expected)
        raw[:] = 0
        ref = weakref.ref(raw)
        del raw
        assert ref() is None
        np.testing.assert_array_equal(store.get_expert_raw(0, 7)["gu"]["codes"].ravel(), expected[2, :8])
        with pytest.raises(ValueError, match="unique"):
            store.get_experts_packed(0, [1, 1])
        with monkeypatch.context() as patch:
            patch.delattr(codec.os, "preadv", raising=False)
            raw, _ = store.get_experts_packed(1, [7])
            np.testing.assert_array_equal(raw.view(np.int32), expected[2])
        assert store.cur_bytes <= store.max_cache_bytes
        (tmp_path / "experts.bin").write_bytes(b"")
        with pytest.raises(EOFError, match="short pread"):
            store.get_experts_packed(1, [2, 3])
    finally:
        store.close()


def test_cold_batches_cover_every_slot_once():
    from runtime_mlx.qwen4.split_moe import _cold_batches

    rng = np.random.default_rng(612)
    ids = rng.integers(0, 256, 8192)
    ids[::2] = 237
    cold = np.flatnonzero(ids > 10)
    covered = []
    for pos, experts, local in _cold_batches(ids, cold):
        assert 0 < len(experts) <= 32
        assert 0 < len(pos) <= 256
        np.testing.assert_array_equal(experts[local], ids[pos])
        covered.extend(pos)
    np.testing.assert_array_equal(np.sort(covered), cold)


def test_split_batches_match_individual_expert_reductions(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")

    from runtime_mlx.common.dense_stage import build_fast_luts
    from runtime_mlx.qwen4.moe import PackedQwen4MoEMLX, _StreamedMoESide
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    rng = np.random.default_rng(909)
    layer = PackedQwen4MoEMLX.__new__(PackedQwen4MoEMLX)
    layer.layer_idx, layer.H, layer.I, layer.E = 0, 2048, 512, 256
    layer.gu_s_in = mx.array(rng.choice([-1, 1], layer.H), mx.float32)
    layer._disabled_out_rot = {"gu": set(), "dn": set()}
    layer.gu_slabs, layer.dn_slabs = {}, {}
    layer._streamed_sides = {}
    tables = {f: mx.array(rng.normal(size=4096), mx.float16) for f in ("rtr2", "rtr3")}
    layer.gu_luts = layer.dn_luts = tables
    fast = build_fast_luts(tables)
    data = bytearray()
    parts = []
    for side, m, n, slabs in (("gu", 1024, 2048, layer.gu_slabs), ("dn", 2048, 512, layer.dn_slabs)):
        # Alternate resident and cold IDs. Reverse the down projection's resident slot order.
        slots = np.full(256, -1, np.int32)
        slots[:16:2] = np.arange(8) if side == "gu" else np.arange(7, -1, -1)
        setattr(layer, side + "_slot", slots)
        fmt = "rtr2" if side == "gu" else "rtr3"
        setattr(layer, side + "_fmt", np.full(256, codec.FMT_TO_ID[fmt], np.uint8))
        layer._streamed_sides[side] = _StreamedMoESide([fmt], tables, fast, m, n)
        items = {
            "codes": rng.integers(2**32, size=(9, m, n * int(fmt[-1]) // 32), dtype=np.uint32),
            "scales": rng.uniform(0.005, 0.02, (9, m)).astype(np.float16),
        }
        if side == "dn":
            items["s_in_bits"] = rng.integers(256, size=(9, n // 8), dtype=np.uint8)
        slabs[fmt] = {}
        for name, values in items.items():
            if name == "s_in_bits":
                slabs[fmt]["s_in"] = mx.array(codec.unpack_signs_np(values[:-1]), mx.float32)
            else:
                slabs[fmt][name] = mx.array(values[:-1])
            one = values[-1]
            parts.append({"side": side, "name": name, "nbytes": one.nbytes, "shape": one.shape, "dtype": str(one.dtype)})
            data.extend(one.tobytes())
    # Multiple IDs share a disk record so this test only needs one temporary expert.
    (tmp_path / "cold.bin").write_bytes(data)
    record = {"gu_fmt": "rtr2", "dn_fmt": "rtr3", "offset": 0, "nbytes": len(data), "parts": parts}
    meta = {"cold_file": "cold.bin", "cold_index": {int(i): record for i in np.flatnonzero(layer.gu_slot < 0)}}
    layer.cold_store = ColdExpertBlobStore(tmp_path, [{"experts": meta}])
    try:
        assert SplitExpertsMLX.supports(layer, meta)
        batch = SplitExpertsMLX(layer, meta)
        assert batch.layout is not None
        for t, count in [(1, 0), (1, 3), (4, 1), (5, 8), (32, 0), (36, 2), (64, 0), (64, 2)]:
            ids = np.tile(np.arange(0, 16, 2, dtype=np.uint32), (t, 1))
            ids[:, :count] = rng.integers(16, 64, (t, count))
            rng.permuted(ids, axis=1, out=ids)
            args = (
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
                mx.array(ids),
                mx.array(rng.uniform(size=(t, 8)), mx.float32),
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
            )
            reference = mx.concatenate([
                layer._stream_experts(*(a[i:i + 32] for a in args)) for i in range(0, t, 32)
            ])
            assert mx.array_equal(batch(*args), reference).item()
        batch.layout = None
        assert mx.array_equal(batch(*args), reference).item()
        layer.dn_slabs["rtr3"]["s_out"] = mx.ones((8, 2048))
        assert not SplitExpertsMLX.supports(layer, meta)
    finally:
        layer.cold_store.close()


def test_adaptive_cold_budget_prefill_decode_separation_and_lock_free_reads(tmp_path, monkeypatch):
    from threading import Event
    from runtime_mlx.qwen4.codec import adaptive_cold_cache_bytes

    # 1. Adaptive budget responds to working set, active memory, pending KV, and total cold size.
    short_b = adaptive_cold_cache_bytes(
        working_set_bytes=19 << 30,
        active_bytes=4 << 30,
        pending_kv_bytes=128 << 20,
        total_cold_bytes=10 << 30,
    )
    long_b = adaptive_cold_cache_bytes(
        working_set_bytes=19 << 30,
        active_bytes=4 << 30,
        pending_kv_bytes=11 << 30,
        total_cold_bytes=10 << 30,
    )
    assert short_b == (2 << 30)
    assert long_b < short_b and long_b >= (256 << 20)
    assert adaptive_cold_cache_bytes(working_set_bytes=19 << 30, active_bytes=4 << 30, total_cold_bytes=4096) == 4096

    # 2. Separate prefill vs decode histories + zero sorted-ID bias + dynamic shrinking.
    store = _store(tmp_path, 4, cache_by_layer=True)  # 2 records/layer
    try:
        # Establish hot decode experts [7, 6] on layer 0.
        store.begin_layer(0, np.array([7, 6]), np.array([4, 3]), is_prefill=False)
        first = store.get_experts_raw(0, [7, 6], update_admission=False)
        # Run a large multi-batch prefill on layer 0: must NOT evict hot decode experts [7, 6].
        store.begin_layer(0, np.array([0, 1, 2, 3, 4, 5]), np.array([100, 90, 80, 70, 60, 50]), is_prefill=True)
        store.get_experts_packed(0, [0, 1, 2], update_admission=False)
        store.get_experts_packed(0, [3, 4, 5], update_admission=False)
        assert store.get_expert_raw(0, 7) is first[0]
        assert store.get_expert_raw(0, 6) is first[1]

        # On pure prefill layer 1 (no decode history), low-ID popular experts [0, 1] beat high-ID tail [6, 7]
        # even when high IDs are read in a later sorted batch.
        store.begin_layer(1, np.array([0, 1, 2, 3, 4, 5, 6, 7]), np.array([50, 40, 2, 2, 2, 2, 1, 1]), is_prefill=True)
        store.get_experts_packed(1, [0, 1, 2, 3], update_admission=False)
        store.get_experts_packed(1, [4, 5, 6, 7], update_admission=False)
        assert set(store._admission[1].resident.keys()) == {(1, 0), (1, 1)}

        # Dynamic shrinking trims resident bytes immediately.
        store.set_max_cache_bytes(128)  # 64 bytes/layer = 1 record/layer
        assert store.cur_bytes <= 128
        assert len(store._admission[0].resident) <= 1 and len(store._admission[1].resident) <= 1

        # 3. Lock-free pread: while thread A is inside _pread_exact, thread B can acquire store._lock immediately.
        in_pread = Event()
        release_pread = Event()
        orig_pread = codec._pread_exact

        def slow_pread(fd, nbytes, offset):
            in_pread.set()
            assert release_pread.wait(5.0)
            return orig_pread(fd, nbytes, offset)

        with monkeypatch.context() as patch:
            patch.setattr(codec, "_pread_exact", slow_pread)
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(store.get_experts_raw, 1, [5])
                assert in_pread.wait(5.0)
                acquired = store._lock.acquire(timeout=2.0)
                assert acquired, "ColdExpertBlobStore._lock must NOT be held during pread"
                store._lock.release()
                release_pread.set()
                fut.result(timeout=5.0)
    finally:
        store.close()


def test_split_wide_prefill_exceeding_256_slots_bit_exact_and_single_stage(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")

    from runtime_mlx.common.dense_stage import build_fast_luts
    from runtime_mlx.qwen4.moe import PackedQwen4MoEMLX, _StreamedMoESide
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    rng = np.random.default_rng(1337)
    layer = PackedQwen4MoEMLX.__new__(PackedQwen4MoEMLX)
    layer.layer_idx, layer.H, layer.I, layer.E = 0, 2048, 512, 256
    layer.gu_s_in = mx.array(rng.choice([-1, 1], layer.H), mx.float32)
    layer._disabled_out_rot = {"gu": set(), "dn": set()}
    layer.gu_slabs, layer.dn_slabs = {}, {}
    layer._streamed_sides = {}
    tables = {f: mx.array(rng.normal(size=4096), mx.float16) for f in ("rtr2", "rtr3")}
    layer.gu_luts = layer.dn_luts = tables
    fast = build_fast_luts(tables)
    data = bytearray()
    parts = []
    for side, m, n, slabs in (("gu", 1024, 2048, layer.gu_slabs), ("dn", 2048, 512, layer.dn_slabs)):
        slots = np.full(256, -1, np.int32)
        slots[:16:2] = np.arange(8)
        setattr(layer, side + "_slot", slots)
        fmt = "rtr2" if side == "gu" else "rtr3"
        setattr(layer, side + "_fmt", np.full(256, codec.FMT_TO_ID[fmt], np.uint8))
        layer._streamed_sides[side] = _StreamedMoESide([fmt], tables, fast, m, n)
        items = {
            "codes": rng.integers(2**32, size=(9, m, n * int(fmt[-1]) // 32), dtype=np.uint32),
            "scales": rng.uniform(0.005, 0.02, (9, m)).astype(np.float16),
        }
        if side == "dn":
            items["s_in_bits"] = rng.integers(256, size=(9, n // 8), dtype=np.uint8)
        slabs[fmt] = {}
        for name, values in items.items():
            if name == "s_in_bits":
                slabs[fmt]["s_in"] = mx.array(codec.unpack_signs_np(values[:-1]), mx.float32)
            else:
                slabs[fmt][name] = mx.array(values[:-1])
            one = values[-1]
            parts.append({"side": side, "name": name, "nbytes": one.nbytes, "shape": one.shape, "dtype": str(one.dtype)})
            data.extend(one.tobytes())
    (tmp_path / "cold.bin").write_bytes(data)
    record = {"gu_fmt": "rtr2", "dn_fmt": "rtr3", "offset": 0, "nbytes": len(data), "parts": parts}
    meta = {"cold_file": "cold.bin", "cold_index": {int(i): record for i in np.flatnonzero(layer.gu_slot < 0)}}
    layer.cold_store = ColdExpertBlobStore(tmp_path, [{"experts": meta}], max_cache_bytes=0)
    try:
        split = SplitExpertsMLX(layer, meta)
        # 128 tokens * 8 experts = 1,024 slots (> 4x legacy _MAX_SLOTS=256), using 20 distinct cold experts.
        t = 128
        ids = np.tile(np.arange(0, 16, 2, dtype=np.uint32), (t, 1))
        ids[:, :4] = rng.integers(16, 36, (t, 4))
        rng.permuted(ids, axis=1, out=ids)
        args = (
            mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
            mx.array(ids),
            mx.array(rng.uniform(size=(t, 8)), mx.float32),
            mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
        )
        reference = mx.concatenate([layer._stream_experts(*(a[i : i + 32] for a in args)) for i in range(0, t, 32)])
        layer.cold_store.misses = 0
        actual = split(*args)
        from runtime_mlx.common.dense_stage import _has_mpp
        if _has_mpp():
            a_np = np.array(actual.astype(mx.float32))
            r_np = np.array(reference.astype(mx.float32))
            cos = float(np.dot(a_np.ravel(), r_np.ravel()) / (np.linalg.norm(a_np) * np.linalg.norm(r_np)))
            assert cos > 0.99999
            np.testing.assert_allclose(a_np, r_np, atol=5e-2, rtol=2e-2)
        else:
            assert mx.array_equal(actual, reference).item()
        # Each of the <=20 distinct cold experts must be fetched ONCE (not split across 256-slot batches!).
        n_distinct_cold = len(np.unique(ids[layer.gu_slot[ids] < 0]))
        assert layer.cold_store.misses == n_distinct_cold
    finally:
        layer.cold_store.close()
