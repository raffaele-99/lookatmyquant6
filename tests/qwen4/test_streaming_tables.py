"""Token order, precision and read counts for Qwen4 streaming tables."""
from __future__ import annotations

import json

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.qwen4.codec import PLETableReader, fwht_pow2_np
from runtime_mlx.qwen4.linear import PackedQwen4EmbedMLX


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("inverse", [True, False])
def test_streamed_embeddings_match_resident_gathers(tmp_path, dtype, inverse):
    rng = np.random.default_rng(29)
    size, dim = 33, 128
    dense = mx.array(rng.normal(size=(size, dim)).astype(np.float32), dtype=dtype)
    rows = rng.permutation(size).astype(np.int32)
    local = np.argsort(rows).astype(np.int32)
    meta = {"shape": [size, dim], "buckets": [{"bucket": 0, "fmt": "fp16", "rows": size}]}
    (tmp_path / "embed_meta.json").write_text(json.dumps(meta))
    mapping = {"row_to_local": mx.array(local)} if inverse else {"b0.rows": mx.array(rows)}
    mx.save_safetensors(str(tmp_path / "embed_packed.safetensors"), {"b0.dense": dense, **mapping})

    streamed = PackedQwen4EmbedMLX(tmp_path, {}, gpu_resident=False)
    resident = PackedQwen4EmbedMLX(tmp_path, {}, gpu_resident=True)
    try:
        for ids in (np.array([[7]]), np.array([[12, 7, 12], [32, 0, 7]]), np.empty((1, 0), dtype=np.int32)):
            expected = dense[mx.array(local[ids])]
            actual = streamed.lookup_np(ids)
            assert actual.dtype == mx.bfloat16
            assert mx.array_equal(streamed.lookup(ids), expected.astype(mx.float32)).item()
            assert mx.array_equal(actual, expected.astype(mx.bfloat16)).item()
            assert mx.array_equal(actual, resident.lookup_np(ids)).item()
        for invalid in (-1, size, 0.5):
            with pytest.raises(IndexError):
                streamed.lookup_np(np.array([[invalid]]))
    finally:
        streamed.close()
        resident.close()


def test_compact_table_mixed_buckets_and_ordered_reads(tmp_path):
    rng = np.random.default_rng(42)
    block, dim = 64, 32
    bucket_ids = rng.integers(0, 4, size=512, dtype=np.uint8)
    offsets = np.array([np.bincount(bucket_ids[:i], minlength=4) for i in range(0, 512, block)], dtype="<u4")
    (tmp_path / "ple_ngram_index.bin").write_bytes(bucket_ids.tobytes() + offsets.tobytes())
    rows = np.zeros((len(bucket_ids), dim), dtype=np.float32)
    buckets, tensors = [], {}
    data = bytearray()
    lut = np.linspace(-1, 1, 16, dtype=np.float32)
    for index, fmt in enumerate(["lm4", "lm4", "mean", "zero"]):
        mask = bucket_ids == index
        count = int(mask.sum())
        entry = {"fmt": fmt, "rows": count, "byte_offset": len(data)}
        if fmt == "lm4":
            entry["row_bytes"] = dim // 2 + 2
            codes = rng.integers(0, 16, size=(count, dim), dtype=np.uint8)
            scales = rng.uniform(0.1, 0.4, size=(count, 1)).astype("<f2")
            signs = rng.choice([-1, 1], size=dim).astype(np.float32)
            tensors[f"b{index}.s_in"] = mx.array(signs)
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
            data.extend(np.concatenate([packed, scales.view(np.uint8)], axis=1).tobytes())
            rows[mask] = fwht_pow2_np(lut[codes] * scales) * signs
        elif fmt == "mean":
            mean = rng.normal(size=dim).astype(np.float32)
            tensors[f"b{index}.mean"] = mx.array(mean)
            rows[mask] = mean
        buckets.append(entry)
    meta = {"num_rows": len(rows), "dim": dim, "block_rows": block, "n_buckets": len(buckets), "buckets": buckets}
    (tmp_path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    (tmp_path / "ple_ngram.bin").write_bytes(data)
    mx.save_safetensors(str(tmp_path / "ple_ngram_meta.safetensors"), tensors)
    for workers, pin in [(1, 0.0), (4, 0.0), (4, 1.0)]:
        reader = PLETableReader(tmp_path, {"lm4": lut}, pin, io_workers=workers)
        try:
            total = 0
            for size in (16, 64, 2048):
                ids = rng.integers(0, len(rows), size=(2, size // 2))
                np.testing.assert_array_equal(reader.lookup_rows(ids), rows[ids])
                total += int(np.count_nonzero(bucket_ids[np.unique(ids)] < 2))
            assert reader.disk_reads == (0 if pin else total)
            assert reader.ram_hits == (total if pin else 0)
            with pytest.raises(IndexError):
                reader.lookup_rows(np.array([-1]))
        finally:
            reader.close()


@pytest.mark.parametrize("order", [2, 3, 5])
def test_ngram_hashes_respect_eos_and_signed_wraparound(order):
    from runtime_mlx.qwen4.codec import compute_qwen4_ngram_ids_np

    rng = np.random.default_rng(83)
    ids = np.array([[11, 4, 2, 180, 6, 3], [2, 2, 171, 182, 2, 4]], dtype=np.int64)
    ctx = rng.integers(1, 5, size=(2, order - 1))
    mult = rng.integers(2**60, 2**62, size=order)
    sizes = rng.integers(7, 127, size=(order - 1) * 4)
    offsets = np.arange(len(sizes)) * 127
    args = mult, sizes, offsets, 2, order, 4
    values, new = compute_qwen4_ngram_ids_np(ids, ctx, *args)
    expected = np.empty_like(values)
    for b, sequence in enumerate(np.concatenate([ctx, ids], axis=1).tolist()):
        for t in range(ids.shape[1]):
            end = t + order - 1
            mixed = sequence[end] * int(mult[0])
            stopped = False
            for distance in range(1, order):
                earlier = sequence[end - distance]
                stopped |= earlier == 2
                mixed ^= (2 if stopped else earlier) * int(mult[distance])
                signed = (mixed + 2**63) % (2**64) - 2**63
                heads = slice((distance - 1) * 4, distance * 4)
                expected[b, t, heads] = signed % sizes[heads] + offsets[heads]
    np.testing.assert_array_equal(values, expected)
    first, prefix = compute_qwen4_ngram_ids_np(ids[:, :3], ctx, *args)
    tail, resumed = compute_qwen4_ngram_ids_np(ids[:, 3:], prefix, *args)
    np.testing.assert_array_equal(np.concatenate([first, tail], axis=1), expected)
    np.testing.assert_array_equal(resumed, new)


def test_streamed_embedding_cpu_row_cache_hits_and_evicts_exact(tmp_path):
    rng = np.random.default_rng(77)
    size, dim = 24, 64
    dense = mx.array(rng.normal(size=(size, dim)).astype(np.float32), dtype=mx.bfloat16)
    meta = {"shape": [size, dim], "buckets": [{"bucket": 0, "fmt": "fp16", "rows": size}]}
    (tmp_path / "embed_meta.json").write_text(json.dumps(meta))
    mx.save_safetensors(str(tmp_path / "embed_packed.safetensors"), {"b0.dense": dense})

    streamed = PackedQwen4EmbedMLX(tmp_path, {}, gpu_resident=False)
    try:
        st = streamed._stream
        assert st is not None
        # Limit cache to 4 rows to verify both hits and LRU eviction.
        st._max_cache_rows = 4
        r1 = streamed.lookup_np(np.array([[3, 5, 3]], dtype=np.int64))
        assert st.disk_reads == 2 and st.cache_hits == 0
        r2 = streamed.lookup_np(np.array([[3]], dtype=np.int64))
        r3 = streamed.lookup_np(np.array([[5, 3]], dtype=np.int64))
        assert st.disk_reads == 2 and st.cache_hits == 3
        assert mx.array_equal(r2, dense[mx.array([[3]])]).item()
        assert mx.array_equal(r1[:, :1], r2).item()
        assert mx.array_equal(r3[:, 1:], r2).item()
        # Inserting 4 new rows evicts earlier entries cleanly.
        streamed.lookup_np(np.array([[10, 11, 12, 13]], dtype=np.int64))
        assert len(st._cache) == 4
        assert st.disk_reads == 6
    finally:
        streamed.close()


def test_ple_skips_const_bucket_ranks_and_uses_bounded_row_cache(tmp_path, monkeypatch):
    rng = np.random.default_rng(101)
    block, dim = 64, 32
    bucket_ids = np.array([2, 3] * 128 + [0] * 128 + [1] * 128, dtype=np.uint8)
    offsets = np.array([np.bincount(bucket_ids[:i], minlength=4) for i in range(0, 512, block)], dtype="<u4")
    (tmp_path / "ple_ngram_index.bin").write_bytes(bucket_ids.tobytes() + offsets.tobytes())
    rows = np.zeros((len(bucket_ids), dim), dtype=np.float32)
    buckets, tensors = [], {}
    data = bytearray()
    lut = np.linspace(-1, 1, 16, dtype=np.float32)
    for index, fmt in enumerate(["lm4", "lm4", "mean", "zero"]):
        mask = bucket_ids == index
        count = int(mask.sum())
        entry = {"fmt": fmt, "rows": count, "byte_offset": len(data)}
        if fmt == "lm4":
            entry["row_bytes"] = dim // 2 + 2
            codes = rng.integers(0, 16, size=(count, dim), dtype=np.uint8)
            scales = rng.uniform(0.1, 0.4, size=(count, 1)).astype("<f2")
            signs = rng.choice([-1, 1], size=dim).astype(np.float32)
            tensors[f"b{index}.s_in"] = mx.array(signs)
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
            data.extend(np.concatenate([packed, scales.view(np.uint8)], axis=1).tobytes())
            rows[mask] = fwht_pow2_np(lut[codes] * scales) * signs
        elif fmt == "mean":
            mean = rng.normal(size=dim).astype(np.float32)
            tensors[f"b{index}.mean"] = mx.array(mean)
            rows[mask] = mean
        buckets.append(entry)
    meta = {"num_rows": len(rows), "dim": dim, "block_rows": block, "n_buckets": len(buckets), "buckets": buckets}
    (tmp_path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    (tmp_path / "ple_ngram.bin").write_bytes(data)
    mx.save_safetensors(str(tmp_path / "ple_ngram_meta.safetensors"), tensors)

    reader = PLETableReader(tmp_path, {"lm4": lut}, 0.0, io_workers=2, row_cache_mb=0.01)
    try:
        # Query ONLY mean/zero rows -> np.count_nonzero must never be called!
        orig_cnz = np.count_nonzero
        calls = [0]

        def tracked_cnz(*a, **kw):
            calls[0] += 1
            return orig_cnz(*a, **kw)

        monkeypatch.setattr(np, "count_nonzero", tracked_cnz)
        const_ids = np.arange(0, 256, dtype=np.int64).reshape(2, 128)
        np.testing.assert_array_equal(reader.lookup_rows(const_ids), rows[const_ids])
        assert calls[0] == 0
        monkeypatch.setattr(np, "count_nonzero", orig_cnz)

        # Query non-const rows twice -> second lookup served from bounded decoded-row cache (0 extra disk reads).
        hot_ids = np.arange(256, 280, dtype=np.int64).reshape(1, 24)
        np.testing.assert_array_equal(reader.lookup_rows(hot_ids), rows[hot_ids])
        reads_after_first = reader.disk_reads
        assert reads_after_first == 24
        np.testing.assert_array_equal(reader.lookup_rows(hot_ids), rows[hot_ids])
        assert reader.disk_reads == reads_after_first
        assert reader.ram_hits == 24
    finally:
        reader.close()
