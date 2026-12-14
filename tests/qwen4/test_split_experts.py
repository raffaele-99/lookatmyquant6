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


def _make_mixed_split_layer(
    tmp_path,
    *,
    seed: int = 2026,
    n_hot: int = 8,
    n_distinct_cold: int = 24,
    pair_cycle: tuple[tuple[str, str], ...] = (("rtr2", "rtr2"), ("rtr2", "rtr3"), ("rtr3", "rtr3"), ("rtr4", "rtr4")),
):
    """Build a synthetic 256-expert split layer with distinct cold weights across mixed formats."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")

    from runtime_mlx.common.dense_stage import build_fast_luts
    from runtime_mlx.common.format_metadata import rtr_wpr
    from runtime_mlx.qwen4.moe import PackedQwen4MoEMLX, _StreamedMoESide

    rng = np.random.default_rng(seed)
    layer = PackedQwen4MoEMLX.__new__(PackedQwen4MoEMLX)
    layer.layer_idx, layer.H, layer.I, layer.E = 0, 2048, 512, 256
    layer.gu_s_in = mx.array(rng.choice([-1, 1], layer.H), mx.float32)
    layer._disabled_out_rot = {"gu": set(), "dn": set()}
    layer.gu_slabs, layer.dn_slabs = {}, {}
    layer._streamed_sides = {}

    fmts_used = tuple(sorted({f for pair in pair_cycle for f in pair}))
    tables = {f: mx.array(rng.normal(size=4096), mx.float16) for f in fmts_used}
    layer.gu_luts = layer.dn_luts = tables
    fast = build_fast_luts(tables)

    # Assign formats across hot and cold IDs.
    gu_fmt = np.empty(256, dtype=np.uint8)
    dn_fmt = np.empty(256, dtype=np.uint8)
    for e in range(256):
        gf, df = pair_cycle[e % len(pair_cycle)]
        gu_fmt[e] = codec.FMT_TO_ID[gf]
        dn_fmt[e] = codec.FMT_TO_ID[df]
    layer.gu_fmt = gu_fmt
    layer.dn_fmt = dn_fmt

    gu_slot = np.full(256, -1, dtype=np.int32)
    dn_slot = np.full(256, -1, dtype=np.int32)
    hot_eids = list(range(0, 2 * n_hot, 2))
    # Build per-format resident hot slabs (with reversed dn slot order to test mismatched local slots).
    hot_by_gu: dict[str, list[int]] = {}
    hot_by_dn: dict[str, list[int]] = {}
    for e in hot_eids:
        hot_by_gu.setdefault(codec.ID_TO_FMT[int(gu_fmt[e])], []).append(e)
        hot_by_dn.setdefault(codec.ID_TO_FMT[int(dn_fmt[e])], []).append(e)

    for fmt, eids in hot_by_gu.items():
        wpr = rtr_wpr(layer.H, fmt)
        for loc, e in enumerate(eids):
            gu_slot[e] = loc
        layer.gu_slabs[fmt] = {
            "codes": mx.array(rng.integers(2**32, size=(len(eids), 2 * layer.I, wpr), dtype=np.uint32)),
            "scales": mx.array(rng.uniform(0.005, 0.02, (len(eids), 2 * layer.I)).astype(np.float16)),
        }
    for fmt, eids in hot_by_dn.items():
        wpr = rtr_wpr(layer.I, fmt)
        for loc, e in enumerate(reversed(eids)):
            dn_slot[e] = loc
        bits = rng.integers(256, size=(len(eids), layer.I // 8), dtype=np.uint8)
        layer.dn_slabs[fmt] = {
            "codes": mx.array(rng.integers(2**32, size=(len(eids), layer.H, wpr), dtype=np.uint32)),
            "scales": mx.array(rng.uniform(0.005, 0.02, (len(eids), layer.H)).astype(np.float16)),
            "s_in": mx.array(codec.unpack_signs_np(bits, layer.I), mx.float32),
        }
    layer.gu_slot = gu_slot
    layer.dn_slot = dn_slot
    layer._streamed_sides["gu"] = _StreamedMoESide(list(fmts_used), tables, fast, 2 * layer.I, layer.H)
    layer._streamed_sides["dn"] = _StreamedMoESide(list(fmts_used), tables, fast, layer.H, layer.I)

    # Generate distinct cold records for the first `n_distinct_cold` cold experts (cycled for the rest
    # of 256 so the disk file stays compact while every actively tested cold expert has unique weights).
    cold_eids = np.flatnonzero(gu_slot < 0).tolist()
    data = bytearray()
    distinct_records: dict[tuple[str, str], list[dict]] = {}
    for idx in range(min(n_distinct_cold, len(cold_eids))):
        e = cold_eids[idx]
        gf = codec.ID_TO_FMT[int(gu_fmt[e])]
        df = codec.ID_TO_FMT[int(dn_fmt[e])]
        gu_wpr = rtr_wpr(layer.H, gf)
        dn_wpr = rtr_wpr(layer.I, df)
        off = len(data)
        gu_codes = rng.integers(2**32, size=(2 * layer.I, gu_wpr), dtype=np.uint32)
        gu_scales = rng.uniform(0.005, 0.02, (2 * layer.I,)).astype(np.float16)
        dn_codes = rng.integers(2**32, size=(layer.H, dn_wpr), dtype=np.uint32)
        dn_scales = rng.uniform(0.005, 0.02, (layer.H,)).astype(np.float16)
        dn_sbits = rng.integers(256, size=(layer.I // 8,), dtype=np.uint8)
        parts = []
        for side, name, arr in (
            ("gu", "codes", gu_codes),
            ("gu", "scales", gu_scales),
            ("dn", "codes", dn_codes),
            ("dn", "scales", dn_scales),
            ("dn", "s_in_bits", dn_sbits),
        ):
            parts.append({"side": side, "name": name, "nbytes": arr.nbytes, "shape": list(arr.shape), "dtype": str(arr.dtype)})
            data.extend(arr.tobytes())
        rec = {"gu_fmt": gf, "dn_fmt": df, "offset": off, "nbytes": len(data) - off, "parts": parts}
        distinct_records.setdefault((gf, df), []).append(rec)

    cold_index = {}
    for pos, e in enumerate(cold_eids):
        gf = codec.ID_TO_FMT[int(gu_fmt[e])]
        df = codec.ID_TO_FMT[int(dn_fmt[e])]
        recs = distinct_records[(gf, df)]
        cold_index[str(e)] = recs[(pos // len(pair_cycle)) % len(recs)]

    (tmp_path / "cold_mixed.bin").write_bytes(data)
    meta = {"cold_file": "cold_mixed.bin", "cold_index": cold_index}
    layer.cold_store = ColdExpertBlobStore(tmp_path, [{"experts": meta}], max_cache_bytes=0)
    return layer, meta, cold_eids, rng


def test_allocate_dynamic_buckets_budget_and_caps():
    from runtime_mlx.qwen4.split_moe import _allocate_dynamic_buckets

    # Zero / tiny budget produces no slots.
    assert _allocate_dynamic_buckets({800_000: 100}, 0) == {}
    assert _allocate_dynamic_buckets({800_000: 100}, -10) == {}
    assert _allocate_dynamic_buckets({800_000: 100}, 500_000) == {}

    # Never over-allocates beyond n_cold when budget exceeds total cold bytes.
    counts = {792_640: 120, 923_712: 60, 1_579_072: 50}
    assert _allocate_dynamic_buckets(counts, 500 << 20) == counts

    # Proportional allocation stays within budget and covers every format when budget allows.
    budget = 100 << 20
    alloc = _allocate_dynamic_buckets(counts, budget)
    assert set(alloc) == set(counts)
    assert all(1 <= alloc[sz] <= counts[sz] for sz in counts)
    assert sum(sz * n for sz, n in alloc.items()) <= budget

    # Tight budget prioritizes largest format first so all formats fit via upward spillover.
    tight = _allocate_dynamic_buckets(counts, 1_700_000)
    assert tight == {1_579_072: 1}


def test_dynamic_gpu_cache_bit_exact_parity_across_decode_mtp_overflow_and_prefill(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.common.dense_stage import _has_mpp
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    layer, meta, cold_eids, rng = _make_mixed_split_layer(tmp_path, seed=4242, n_hot=8, n_distinct_cold=24)
    hot_eids = np.flatnonzero(layer.gu_slot >= 0)
    active_cold = np.array(cold_eids[:24], dtype=np.uint32)
    try:
        uncached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=0)
        assert not uncached.has_gpu_cache
        assert uncached._dyn_pool is None
        assert uncached.gpu_cache_stats()["allocated_bytes"] == 0

        # Negative budget also clamps cleanly to 0.
        clamped = SplitExpertsMLX(layer, meta, gpu_cache_bytes=-4096)
        assert not clamped.has_gpu_cache

        # 1) Normal budget (~16 MiB -> ~14 slots across all 4 mixed formats, exercising hits, misses & evictions).
        cached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=16 << 20)
        assert cached.has_gpu_cache
        assert cached.gpu_cache_stats()["allocated_bytes"] <= (16 << 20)
        assert cached.gpu_cache_stats()["slots"] >= 10

        # 2) Tiny overflow budget (~3 MiB -> 2 slots, forcing overflow cold batching alongside pool hits).
        tiny = SplitExpertsMLX(layer, meta, gpu_cache_bytes=3 << 20)
        assert tiny.has_gpu_cache
        assert 1 <= tiny.gpu_cache_stats()["slots"] <= 3

        # Test T=1, T=4 (MTP-3), T=5 (MTP-4), T=6 (MTP-5), and T=36 (wide prefill > 256 slots).
        for step, (t, n_cold_per_tok) in enumerate([
            (1, 0), (1, 4), (1, 8), (1, 8),
            (4, 3), (4, 6), (4, 6),
            (5, 5), (6, 4),
            (36, 4),
        ]):
            ids = np.tile(hot_eids[:8].astype(np.uint32), (t, 1))
            if n_cold_per_tok > 0:
                pool_slice = active_cold[:12] if step % 2 == 0 else active_cold[8:24]
                ids[:, :n_cold_per_tok] = rng.choice(pool_slice, size=(t, n_cold_per_tok))
            rng.permuted(ids, axis=1, out=ids)
            args = (
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
                mx.array(ids),
                mx.array(rng.uniform(size=(t, 8)), mx.float32),
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
            )
            ref = uncached(*args)
            got = cached(*args)
            got_tiny = tiny(*args)
            mx.eval(ref, got, got_tiny)
            assert mx.array_equal(got, ref).item(), f"Bit-exact mismatch on cached at step={step} T={t}"
            assert mx.array_equal(got_tiny, ref).item(), f"Bit-exact mismatch on tiny overflow at step={step} T={t}"

        # Verify non-bfloat16 fallback (float16 input) is also bit-exact.
        ids_f16 = np.concatenate([hot_eids[:4], active_cold[:4]]).astype(np.uint32).reshape(1, 8)
        args_f16 = (
            mx.array(rng.normal(size=(1, 2048)), mx.float16),
            mx.array(ids_f16),
            mx.array(rng.uniform(size=(1, 8)), mx.float32),
            mx.array(rng.normal(size=(1, 2048)), mx.float16),
        )
        assert mx.array_equal(cached(*args_f16), uncached(*args_f16)).item()

        # Verify back-to-back lazy calls (no intervening mx.eval) remain bit-exact even under eviction!
        lazy_calls = []
        for idx in range(4):
            sub_ids = active_cold[idx * 6 : idx * 6 + 8]
            if len(sub_ids) < 8:
                sub_ids = np.resize(active_cold, 8)
            args_lazy = (
                mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
                mx.array(sub_ids.reshape(1, 8)),
                mx.array(rng.uniform(size=(1, 8)), mx.float32),
                mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
            )
            lazy_calls.append((uncached(*args_lazy), tiny(*args_lazy)))
        mx.eval(*[arr for pair in lazy_calls for arr in pair])
        for i, (r, g) in enumerate(lazy_calls):
            assert mx.array_equal(g, r).item(), f"Lazy fence mismatch at call {i}"

        # Test MPP prefill (T=128 -> 1,024 slots) parity + pre-seeding!
        prefill_cached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=20 << 20)
        t_pre = 128
        ids_pre = np.tile(hot_eids[:8].astype(np.uint32), (t_pre, 1))
        # Concentrate traffic on active_cold[:10] so pre-seeding keeps them hot.
        ids_pre[:, :4] = rng.choice(active_cold[:10], size=(t_pre, 4))
        ids_pre[::8, 4:6] = rng.choice(active_cold[10:20], size=(t_pre // 8, 2))
        rng.permuted(ids_pre, axis=1, out=ids_pre)
        args_pre = (
            mx.array(rng.normal(size=(t_pre, 2048)), mx.bfloat16),
            mx.array(ids_pre),
            mx.array(rng.uniform(size=(t_pre, 8)), mx.float32),
            mx.array(rng.normal(size=(t_pre, 2048)), mx.bfloat16),
        )
        ref_pre = uncached(*args_pre)
        layer.cold_store.misses = 0
        got_pre = prefill_cached(*args_pre)
        mx.eval(ref_pre, got_pre)
        if _has_mpp():
            a_np = np.array(got_pre.astype(mx.float32))
            r_np = np.array(ref_pre.astype(mx.float32))
            cos = float(np.dot(a_np.ravel(), r_np.ravel()) / (np.linalg.norm(a_np) * np.linalg.norm(r_np)))
            assert cos > 0.999999
            np.testing.assert_allclose(a_np, r_np, atol=2e-2, rtol=1e-2)
        else:
            assert mx.array_equal(got_pre, ref_pre).item()
        # Every distinct cold expert in chunk 1 was fetched at most once (zero double read!).
        n_distinct = len(np.unique(ids_pre[layer.gu_slot[ids_pre] < 0]))
        assert layer.cold_store.misses == n_distinct
        # Decode token #1 using top-K cold experts from prefill must achieve 100% cache hit (0 misses)!
        decode_after_pre = (
            mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
            mx.array(active_cold[:8].reshape(1, 8)),
            mx.array(rng.uniform(size=(1, 8)), mx.float32),
            mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
        )
        layer.cold_store.misses = 0
        out_dec = prefill_cached(*decode_after_pre)
        mx.eval(out_dec)
        st_pre = prefill_cached.gpu_cache_stats()
        assert st_pre["misses"] == 0 and st_pre["hits"] == 8 and layer.cold_store.misses == 0
        assert mx.array_equal(out_dec, uncached(*decode_after_pre)).item()

        # Verify multi-chunk begin_prefill / end_prefill does not thrash mid-chunk and reconciles tail counts.
        prefill_cached.begin_prefill()
        ids_chunk2 = np.tile(hot_eids[:8].astype(np.uint32), (t_pre, 1))
        ids_chunk2[:, :4] = rng.choice(active_cold[12:20], size=(t_pre, 4))
        rng.permuted(ids_chunk2, axis=1, out=ids_chunk2)
        args_c2 = (
            mx.array(rng.normal(size=(t_pre, 2048)), mx.bfloat16),
            mx.array(ids_chunk2),
            mx.array(rng.uniform(size=(t_pre, 8)), mx.float32),
            mx.array(rng.normal(size=(t_pre, 2048)), mx.bfloat16),
        )
        ev_before = prefill_cached.gpu_cache_stats()["evictions"]
        out_c2 = prefill_cached(*args_c2)
        mx.eval(out_c2)
        assert prefill_cached.gpu_cache_stats()["evictions"] == ev_before
        prefill_cached.end_prefill(commit=True)
        # Tail experts active_cold[12:20] are now seeded in the pool for decode token #1.
        decode_tail = (
            mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
            mx.array(active_cold[12:20].reshape(1, 8)),
            mx.array(rng.uniform(size=(1, 8)), mx.float32),
            mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
        )
        layer.cold_store.misses = 0
        out_tail = prefill_cached(*decode_tail)
        mx.eval(out_tail)
        assert layer.cold_store.misses == 0
        assert mx.array_equal(out_tail, uncached(*decode_tail)).item()
    finally:
        layer.cold_store.close()


def test_dynamic_gpu_cache_lru_eviction_upward_spillover_and_hit_rate(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    # Two-format layer: 2/3 small (rtr2/rtr2) and 1/3 large (rtr4/rtr4) so exact budget gives 2 small + 1 large slots.
    layer, meta, cold_eids, rng = _make_mixed_split_layer(
        tmp_path,
        seed=777,
        n_hot=8,
        n_distinct_cold=24,
        pair_cycle=(("rtr2", "rtr2"), ("rtr2", "rtr2"), ("rtr4", "rtr4")),
    )
    small_cold = [e for e in cold_eids if e % 3 != 2]
    large_cold = [e for e in cold_eids if e % 3 == 2]
    hot = np.flatnonzero(layer.gu_slot >= 0).astype(np.uint32)
    try:
        nb_small = int(meta["cold_index"][str(small_cold[0])]["nbytes"])
        nb_large = int(meta["cold_index"][str(large_cold[0])]["nbytes"])
        budget = nb_large + 2 * nb_small
        split = SplitExpertsMLX(layer, meta, gpu_cache_bytes=budget)
        assert split.has_gpu_cache
        pool = split._dyn_pool
        assert pool is not None
        assert pool.n_slots == 3

        def _step(cold_list):
            eids = np.concatenate([np.array(cold_list, dtype=np.uint32), hot[: 8 - len(cold_list)]]).reshape(1, 8)
            out = split(
                mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
                mx.array(eids),
                mx.array(rng.uniform(size=(1, 8)), mx.float32),
                mx.array(rng.normal(size=(1, 2048)), mx.bfloat16),
            )
            mx.eval(out)
            return out

        # Warm up 2 small + 1 large expert (fills all slots with 0 evictions).
        _step([small_cold[0], small_cold[1], large_cold[0]])
        st = split.gpu_cache_stats()
        assert (st["hits"], st["misses"], st["evictions"], st["resident"]) == (0, 3, 0, 3)

        # Touch small_cold[0] and small_cold[1] repeatedly -> large_cold[0] becomes globally LRU!
        for _ in range(3):
            _step([small_cold[0], small_cold[1]])
        st = split.gpu_cache_stats()
        assert st["hits"] == 6 and st["misses"] == 3 and st["evictions"] == 0

        # Miss on small_cold[2]: upward spillover evicts the colder large_cold[0] instead of hot small_cold[0..1]!
        _step([small_cold[2]])
        assert pool.resident_mask[small_cold[0]] and pool.resident_mask[small_cold[1]] and pool.resident_mask[small_cold[2]]
        assert not pool.resident_mask[large_cold[0]]
        assert split.gpu_cache_stats()["evictions"] == 1

        # Miss on large_cold[1]: can ONLY use the large slot, so it reclaims small_cold[2]'s large slot!
        _step([large_cold[1]])
        assert pool.resident_mask[large_cold[1]]
        assert pool.resident_mask[small_cold[0]] and pool.resident_mask[small_cold[1]]
        assert not pool.resident_mask[small_cold[2]]
        assert split.gpu_cache_stats()["evictions"] == 2

        # Touch small_cold[0] so small_cold[1] is strictly LRU among small slots, then miss on small_cold[3].
        _step([small_cold[0], large_cold[1]])
        _step([small_cold[3]])
        assert pool.resident_mask[small_cold[0]] and pool.resident_mask[small_cold[3]] and pool.resident_mask[large_cold[1]]
        assert not pool.resident_mask[small_cold[1]]
        final_st = split.gpu_cache_stats()
        assert final_st["hit_rate"] == pytest.approx(final_st["hits"] / (final_st["hits"] + final_st["misses"]))
    finally:
        layer.cold_store.close()


def test_dynamic_gpu_cache_inplace_update_zero_copy_memory_spike(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    layer, meta, cold_eids, rng = _make_mixed_split_layer(tmp_path, seed=9999, n_hot=8, n_distinct_cold=24)
    try:
        # Allocate a 64 MiB dynamic GPU pool (~58 slots) for this layer.
        pool_budget = 64 << 20
        split = SplitExpertsMLX(layer, meta, gpu_cache_bytes=pool_budget)
        assert split.has_gpu_cache
        alloc_bytes = split.gpu_cache_stats()["allocated_bytes"]
        assert alloc_bytes >= (56 << 20)

        # Warm up Metal shader compilation once, then reset peak memory.
        x = mx.array(rng.normal(size=(4, 2048)), mx.bfloat16)
        w = mx.array(rng.uniform(size=(4, 8)), mx.float32)
        sh = mx.array(rng.normal(size=(4, 2048)), mx.bfloat16)
        warm_ids = mx.array(np.array(cold_eids[:32], dtype=np.uint32).reshape(4, 8))
        mx.eval(split(x, warm_ids, w, sh))
        mx.clear_cache()
        mx.reset_peak_memory()
        base_active = mx.get_active_memory()

        # Run 25 T=4 steps forcing continuous misses and LRU evictions across all 248 cold experts.
        for step in range(25):
            start = (step * 8) % (len(cold_eids) - 32)
            ids = mx.array(np.array(cold_eids[start : start + 32], dtype=np.uint32).reshape(4, 8))
            out = split(x, ids, w, sh)
            mx.eval(out)

        after_active = mx.get_active_memory()
        peak = mx.get_peak_memory()
        assert split.gpu_cache_stats()["evictions"] > 0
        # Active memory must stay completely flat and peak must NEVER copy the ~64 MiB pool buffer!
        assert (after_active - base_active) < (4 << 20), f"Active grew by {(after_active - base_active) / 1048576:.2f} MiB"
        assert (peak - base_active) < (16 << 20), f"Peak spiked by {(peak - base_active) / 1048576:.2f} MiB (expected in-place, not 64 MiB copy)"
    finally:
        layer.cold_store.close()


def test_split_project_m5_m6_occupancy_and_model_contract(monkeypatch):
    import inspect
    from runtime_mlx.qwen4 import model as qwen4_model
    from runtime_mlx.qwen4 import split_moe

    # Verify M5/M6 occupancy parameters in _project match whole-RAM moe_stage.py.
    recorded: list[tuple] = []

    def fake_kernel(n, fids, t_mode, *, rps, sg, sentinel_safe=True):
        recorded.append((t_mode, rps, sg))
        return lambda **kw: [np.zeros((1,), dtype=np.float32)]

    class FakeStage:
        def __init__(self, m, n, periodic):
            self.m, self.n, self.fids = m, n, (4, 5)
            self.tables = []
            self.periodic = periodic
            self.scalar_luts = object() if periodic else None

    class FakeArray:
        def __init__(self, size):
            self.size = size
        def reshape(self, *a):
            return self

    monkeypatch.setattr(split_moe, "_has_mpp", lambda: True)
    monkeypatch.setattr(split_moe, "_make_unified_moe_kernel", fake_kernel)
    monkeypatch.setattr(split_moe, "_u32", lambda *a: a)

    # Non-periodic integer trellis t1 -> sg=32, rps=4.
    split_moe._project(FakeStage(1024, 2048, False), (), FakeArray(1), FakeArray(8), 8, None)
    # Periodic trellis t1 (n=2048) -> sg=8, rps=2; (n=512) -> sg=8, rps=4.
    split_moe._project(FakeStage(1024, 2048, True), (), FakeArray(1), FakeArray(8), 8, None)
    split_moe._project(FakeStage(2048, 512, True), (), FakeArray(1), FakeArray(8), 1, None)
    # Grouped <=24 slots (16 slots) -> sg=32, rps=2; >24 slots (32 slots) -> sg=32, rps=4.
    split_moe._project(FakeStage(1024, 2048, False), (), FakeArray(2), FakeArray(16), 8, object())
    split_moe._project(FakeStage(1024, 2048, False), (), FakeArray(4), FakeArray(32), 8, object())
    assert recorded == [
        ("t1", 4, 32),
        ("t1", 2, 8),
        ("t1", 4, 8),
        ("grouped", 2, 32),
        ("grouped", 4, 32),
    ]

    # Verify Qwen4MLXModel.__init__ and load_qwen4 expose gpu_expert_cache_mb: int | None = None.
    sig_init = inspect.signature(qwen4_model.Qwen4MLXModel.__init__)
    sig_load = inspect.signature(qwen4_model.load_qwen4)
    assert "gpu_expert_cache_mb" in sig_init.parameters and sig_init.parameters["gpu_expert_cache_mb"].default is None
    assert "gpu_expert_cache_mb" in sig_load.parameters and sig_load.parameters["gpu_expert_cache_mb"].default is None

    # Verify gpu_expert_cache_stats() schema on a stub model with zero cache.
    stub = qwen4_model.Qwen4MLXModel.__new__(qwen4_model.Qwen4MLXModel)
    stub.gpu_expert_cache_mb = 0
    stub.layers = []
    assert stub.gpu_expert_cache_stats() == {
        "budget_mb": 0,
        "allocated_bytes": 0,
        "slots": 0,
        "resident": 0,
        "hits": 0,
        "misses": 0,
        "evictions": 0,
        "hit_rate": 0.0,
    }


def test_dynamic_gpu_cache_periodic_formats_and_fallback_read_into(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    periodic_pairs = (
        ("rtr1p5", "rtr2p25"),
        ("rtr2", "rtr2p5"),
        ("rtr2p75", "rtr3p5"),
        ("rtr4", "rtr3p5"),
    )
    layer, meta, cold_eids, rng = _make_mixed_split_layer(
        tmp_path, seed=5317, n_hot=8, n_distinct_cold=16, pair_cycle=periodic_pairs,
    )
    hot_eids = np.flatnonzero(layer.gu_slot >= 0).astype(np.uint32)
    active_cold = np.array(cold_eids[:16], dtype=np.uint32)
    try:
        assert layer._streamed_sides["gu"].periodic is True
        assert layer._streamed_sides["dn"].periodic is True
        uncached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=0)
        cached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=12 << 20)
        assert cached.has_gpu_cache

        for t in (1, 4):
            ids = np.tile(hot_eids[:8], (t, 1))
            ids[:, :5] = rng.choice(active_cold, size=(t, 5))
            rng.permuted(ids, axis=1, out=ids)
            args = (
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
                mx.array(ids),
                mx.array(rng.uniform(size=(t, 8)), mx.float32),
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
            )
            assert mx.array_equal(cached(*args), uncached(*args)).item()

        # Verify read_experts_into fallback when mmap view is absent.
        layer.cold_store._mm_views.clear()
        fresh_cached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=12 << 20)
        assert mx.array_equal(fresh_cached(*args), uncached(*args)).item()
    finally:
        layer.cold_store.close()


def test_cold_store_adaptive_io_pressure_guard_tiers_nocache_and_prefill_madvise(tmp_path, monkeypatch):
    store = _store(tmp_path, 0)
    ws = 19_070_000_000  # 24 GB Mac working set (~19.07 GB)
    store._total_cold_bytes = 9_000_000_000  # ~9.0 GB cold files
    mem_state = {"active": 7_500_000_000}
    monkeypatch.setattr(store, "_memory_pressure_bytes", lambda: (mem_state["active"], ws))

    nocache_calls: list[tuple[int, int, int]] = []
    if codec.fcntl is not None:
        orig_fcntl = codec.fcntl.fcntl

        def spy_fcntl(fd, cmd, arg=0):
            nocache_calls.append((fd, cmd, arg))
            return orig_fcntl(fd, cmd, arg)

        monkeypatch.setattr(codec.fcntl, "fcntl", spy_fcntl)

    madvise_count = {"n": 0}
    orig_release = store._release_mmap_pages

    def spy_release():
        madvise_count["n"] += 1
        orig_release()

    monkeypatch.setattr(store, "_release_mmap_pages", spy_release)

    preadv_calls = {"n": 0}
    orig_read_cold_into = codec._read_cold_into

    def spy_read_cold_into(fd, target, offset):
        preadv_calls["n"] += 1
        return orig_read_cold_into(fd, target, offset)

    monkeypatch.setattr(codec, "_read_cold_into", spy_read_cold_into)

    expected = np.arange(128, dtype=np.int32).reshape(8, 16)
    try:
        # With gpu_expert_cache disabled (0), pressure guard stays off even at high active memory.
        mem_state["active"] = 14_000_000_000
        dst = np.empty(64, dtype=np.uint8)
        store.read_experts_into(0, [(3, dst)])
        assert store._io_pressure_tier == 0 and not store._nocache_active
        assert preadv_calls["n"] == 0 and madvise_count["n"] == 0
        np.testing.assert_array_equal(dst.view(np.int32), expected[3])

        # Enable dynamic GPU expert cache.
        store.gpu_expert_cache_per_layer_bytes = 100 << 20

        # Tier 0 (3.5-17.1GB short: 7.5 + 9.0 = 16.5 GB; 5.3 short: 9.5 + 9.5 = 19.0 GB <= 1.02*ws): warm mmap, nocache OFF.
        mem_state["active"] = 9_500_000_000
        store._cold_io_hint = False
        dst0 = np.empty(64, dtype=np.uint8)
        store.read_experts_into(0, [(2, dst0)])
        assert store._io_pressure_tier == 0 and not store._nocache_active
        assert not store.is_cold_io_likely()
        assert preadv_calls["n"] == 0
        np.testing.assert_array_equal(dst0.view(np.int32), expected[2])

        # Tier 0 cold burst (n_exp >= 2 with _cold_io_hint=True): uses parallel preadv without F_NOCACHE.
        store._cold_io_hint = True
        b0, b1 = np.empty(64, dtype=np.uint8), np.empty(64, dtype=np.uint8)
        store.read_experts_into(0, [(1, b0), (4, b1)])
        assert store._io_pressure_tier == 0 and not store._nocache_active
        assert preadv_calls["n"] == 2
        np.testing.assert_array_equal(b0.view(np.int32), expected[1])
        np.testing.assert_array_equal(b1.view(np.int32), expected[4])

        # Tier 1 (3.5 256K: 11.54 GB active + 9.19 GB cold = 20.73 GB, active <= 0.65 * ws):
        # MUST NOT trigger F_NOCACHE; keeps warm OS page cache with parallel preadv!
        mem_state["active"] = 11_540_000_000
        store._total_cold_bytes = 9_190_000_000
        preadv_calls["n"] = 0
        dst1 = np.empty(64, dtype=np.uint8)
        store.read_experts_into(0, [(5, dst1)])
        assert store._io_pressure_tier == 1 and not store._nocache_active
        assert not store.is_cold_io_likely()
        assert preadv_calls["n"] == 1
        np.testing.assert_array_equal(dst1.view(np.int32), expected[5])

        # prefill_staging exit under Tier 1 triggers MADV_DONTNEED release of stale prefill mmap pages.
        madvise_before = madvise_count["n"]
        with store.prefill_staging(max_bytes=4096):
            pass
        assert madvise_count["n"] == madvise_before + 1

        # Tier 2 (5.3 256K: active 12.52 GB > 0.65 * ws = 12.40 GB): F_NOCACHE + MADV_DONTNEED + preadv!
        mem_state["active"] = 12_520_000_000
        preadv_calls["n"] = 0
        madvise_before = madvise_count["n"]
        d2a, d2b = np.empty(64, dtype=np.uint8), np.empty(64, dtype=np.uint8)
        store.read_experts_into(0, [(6, d2a), (7, d2b)])
        assert store._io_pressure_tier == 2 and store._nocache_active
        assert not store.is_cold_io_likely()  # Warm RAM read (<0.5 ms EMA) skips overlap split.
        store._io_ema_ms = 1.2
        assert store.is_cold_io_likely()  # Slow storage EMA (>0.5 ms) activates GPU/NVMe overlap.
        store._io_ema_ms = 0.0
        assert preadv_calls["n"] == 2
        assert madvise_count["n"] == madvise_before + 1
        if codec.fcntl is not None:
            assert any(cmd == 48 and arg == 1 for _, cmd, arg in nocache_calls)
            assert any(cmd == 45 and arg == 0 for _, cmd, arg in nocache_calls)
        np.testing.assert_array_equal(d2a.view(np.int32), expected[6])
        np.testing.assert_array_equal(d2b.view(np.int32), expected[7])

        # Tier 2 read_experts_staged also routes via preadv (zero mmap faulting!).
        preadv_calls["n"] = 0
        raw_st, offs_st, _ = store.read_experts_staged(0, [0, 3])
        assert preadv_calls["n"] == 2
        np.testing.assert_array_equal(raw_st[offs_st[0] : offs_st[0] + 64].view(np.int32), expected[0])
        np.testing.assert_array_equal(raw_st[offs_st[1] : offs_st[1] + 64].view(np.int32), expected[3])

        # Hysteresis holds Tier 2 above 0.60 * ws (11.44 GB), then releases cleanly at 11.4 GB.
        mem_state["active"] = 11_600_000_000
        assert store._update_io_pressure() == 2 and store._nocache_active

        mem_state["active"] = 7_500_000_000
        store._cold_io_hint = False
        dst_back = np.empty(64, dtype=np.uint8)
        store.read_experts_into(0, [(0, dst_back)])
        assert store._io_pressure_tier == 0 and not store._nocache_active
        if codec.fcntl is not None:
            assert nocache_calls[-1][2] == 0
        np.testing.assert_array_equal(dst_back.view(np.int32), expected[0])
    finally:
        store.close()


def test_dynamic_gpu_cache_same_layer_overlap_bit_exact_and_race_free(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.qwen4.split_moe import SplitExpertsMLX

    layer, meta, cold_eids, rng = _make_mixed_split_layer(tmp_path, seed=8888, n_hot=8, n_distinct_cold=24)
    hot_eids = np.flatnonzero(layer.gu_slot >= 0).astype(np.uint32)
    active_cold = np.array(cold_eids[:24], dtype=np.uint32)
    try:
        uncached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=0)
        cached = SplitExpertsMLX(layer, meta, gpu_cache_bytes=16 << 20)
        assert cached.has_gpu_cache

        # Force Tier 2 cold-I/O overlap mode on the cold store and verify stage_slots is used on T=4.
        monkeypatch.setattr(layer.cold_store, "is_cold_io_likely", lambda: True)
        stage_calls = {"n": 0}
        orig_stage = cached._dyn_pool.stage_slots

        def spy_stage(li, store, to_load):
            stage_calls["n"] += 1
            return orig_stage(li, store, to_load)

        monkeypatch.setattr(cached._dyn_pool, "stage_slots", spy_stage)

        # Exercise T=1 (lightweight shared+xr overlap) and T=4/T=5 (full hit-pass + disjoint staging overlap)
        # across hits, misses, and evictions — including back-to-back lazy calls!
        lazy_pairs = []
        for step, (t, n_cold) in enumerate([(1, 4), (4, 3), (4, 5), (5, 4), (4, 6), (1, 6)]):
            ids = np.tile(hot_eids[:8], (t, 1))
            pool_slice = active_cold[:12] if step % 2 == 0 else active_cold[10:24]
            ids[:, :n_cold] = rng.choice(pool_slice, size=(t, n_cold))
            rng.permuted(ids, axis=1, out=ids)
            args = (
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
                mx.array(ids),
                mx.array(rng.uniform(size=(t, 8)), mx.float32),
                mx.array(rng.normal(size=(t, 2048)), mx.bfloat16),
            )
            lazy_pairs.append((uncached(*args), cached(*args), step, t))
        mx.eval(*[arr for r, g, _, _ in lazy_pairs for arr in (r, g)])
        for ref, got, step, t in lazy_pairs:
            assert mx.array_equal(got, ref).item(), f"Overlap bit-exact mismatch at step={step} T={t}"
        assert stage_calls["n"] >= 3, "Expected T>=4 cold misses to exercise disjoint hit-pass staging overlap"
    finally:
        layer.cold_store.close()


def test_qwen4_drafter_source_auto_enables_mtp_with_gpu_expert_cache(tmp_path):
    from types import SimpleNamespace

    mtp_repo = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp"
    base = dict(is_split=True, packed_dir=tmp_path, manifest={"mtp_repo": mtp_repo})

    uncached = SimpleNamespace(gpu_expert_cache_mb=0, **base)
    assert codec.qwen4_drafter_source(None, uncached) is None
    assert codec.qwen4_drafter_source("mtp", uncached) == mtp_repo

    cached = SimpleNamespace(gpu_expert_cache_mb=4096, **base)
    assert codec.qwen4_drafter_source(None, cached) == mtp_repo
    assert codec.qwen4_drafter_source("none", cached) is None
    assert codec.qwen4_drafter_source(False, cached) is None

    no_manifest_mtp = SimpleNamespace(is_split=True, packed_dir=tmp_path, manifest={}, gpu_expert_cache_mb=4096)
    assert codec.qwen4_drafter_source(None, no_manifest_mtp) is None
