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
