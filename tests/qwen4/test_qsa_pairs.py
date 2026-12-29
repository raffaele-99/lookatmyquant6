"""Exact QSA group selection at decode and full-context lengths."""
import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.dense_stage import _u32
from runtime_mlx.common.metal_ops import (
    make_sparse_gather_sdpa_kernel,
    qsa_score_kernel,
    qsa_score_multi_bmax_kernel,
    qsa_score_multi_kernel,
)
from runtime_mlx.common.topk import block_topk_indices, block_topk_width
from runtime_mlx.qwen4.kernels import (
    _qsa_dense_causal,
    _qsa_score_tiles,
    _qsa_sparse_sdpa_fast,
    _select_qsa_indices,
    _unpack_kv,
)
from runtime_mlx.qwen4.qsa_prefill import select_group_ids


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("width", [8192, 9216, 16384, 32768, 64512, 65536])
def test_prefill_top512_matches_stable_sort(width):
    rng = np.random.default_rng(width)
    scores = rng.uniform(0, 10, size=(1, 6, width)).astype(np.float32)
    scores[0, 0] = 0
    scores[0, 0, 1::2] = -0.0
    scores[0, 1] = np.floor(scores[0, 1])
    scores[0, 2, ::2] = 12
    scores[0, 3, :512] = 10
    scores[0, 3, -1] = 11
    scores[0, 4, 513:] = -np.inf
    scores[0, 5, -973:] = -np.inf
    reference = np.argsort(-scores, axis=-1, kind="stable")[..., :512]
    data = mx.array(scores)
    bw = block_topk_width(width, 512)
    peaks = mx.max(data.reshape(1, 6, -1, bw), axis=-1)
    selected = select_group_ids(data, peaks, bw)
    np.testing.assert_array_equal(np.asarray(selected), np.sort(reference, axis=-1))


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_qsa_prefill_union_matches_full_ranking(monkeypatch):
    from runtime_mlx.qwen4 import kernels

    if not kernels._has_mpp():
        pytest.skip("requires NAX")
    monkeypatch.setenv("LAMQ_QWEN4_NAX_QSA", "1")
    end, n = 33003, 37
    query = mx.random.normal((1, 16, n, 256), dtype=mx.bfloat16)
    iq = mx.random.normal((1, n, 4, 128), dtype=mx.bfloat16)
    groups = mx.random.normal((1, end // 4, 128), dtype=mx.bfloat16)
    kv = [mx.quantize(mx.random.normal((1, 2, end, 256), dtype=mx.bfloat16), group_size=32, bits=8)
          for _ in range(2)]

    def attend():
        return _qsa_sparse_sdpa_fast(
            query, iq, groups, None, *kv, start=end - n, end=end, gs=4, budget=2048, bits=8,
            use_fused_score=True,
        )

    def full_ranking(*args, **kwargs):
        return _select_qsa_indices(*args, **dict(kwargs, for_union=False))

    actual = attend()
    monkeypatch.setattr(kernels, "_select_qsa_indices", full_ranking)
    assert mx.array_equal(actual, attend()).item()


def test_vector_score_tiles_preserve_split_k_boundaries():
    for tile in range(4, 65):
        for length in (1, 8, 9, 32, 256, 512, 1024, 2 * tile + 3, 3 * tile + 8, 4 * tile + 9):
            regular = [(i, min(tile, length - i)) for i in range(0, length, tile)]
            assert list(_qsa_score_tiles(length, tile, False)) == regular
            plan = list(_qsa_score_tiles(length, tile, True))
            assert [(i, n) for i, n in regular if n <= 8] == [(i, n) for i, n in plan if n <= 8]
            end = 0
            for i, n in plan:
                assert i == end and 0 < n <= 64
                end = i + n
            assert end == length
            if tile < 16 or tile % 2 == 0 or tile % 3 == 0:
                assert plan == regular
    assert list(_qsa_score_tiles(55, 17, True)) == [(0, 16), (16, 16), (32, 19), (51, 4)]


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_aligned_prefill_matches_original_qsa_tiles(monkeypatch):
    from runtime_mlx.qwen4 import kernels

    # Exercise the full-window tile shape with a small cache.
    end, n = 8192, 55

    def tensor(*shape):
        return mx.random.normal(shape, dtype=mx.bfloat16)

    q, iq = tensor(1, 16, n, 256), tensor(1, n, 4, 128)
    groups = tensor(1, end // 4, 128)
    kv = [mx.quantize(tensor(1, 2, end, 256), group_size=32, bits=4) for _ in range(2)]
    mx.eval(*kv)

    def attend(align):
        def tiles(length, tile, vector):
            assert vector
            return _qsa_score_tiles(length, 17, align)

        monkeypatch.setattr(kernels, "_qsa_score_tiles", tiles)
        return _qsa_sparse_sdpa_fast(
            q, iq, groups, None, *kv, start=end - n, end=end, gs=4, budget=2048, bits=4, use_fused_score=True,
        )

    assert mx.array_equal(attend(True), attend(False)).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("groups", [1, 63, 64, 65, 513, 8191, 8192, 8193, 65535, 65536])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_vector_qsa_scores_match_individual_queries(groups, dtype):
    rng = np.random.default_rng(43)
    n = 4
    query = mx.array(rng.standard_normal((1, n, 4, 128), dtype=np.float32), dtype)
    keys = mx.array(rng.standard_normal((1, groups, 128), dtype=np.float32), dtype)
    complete = mx.array([0, groups // 2, groups - 1, groups], mx.int32)
    common = dict(inputs=[query, keys, complete, _u32(groups, n)], output_shapes=[(1, n, groups)], output_dtypes=[mx.float32])
    original = qsa_score_kernel(
        **common, template=[("H", 4), ("D", 128)],
        grid=(((groups + 31) // 32) * 256, n, 1), threadgroup=(256, 1, 1),
    )[0]
    for rows in (2, 3, 4):
        batched = qsa_score_multi_kernel(
            **common, template=[("R", rows), ("PARTIAL", bool(n % rows))],
            grid=(((groups + 63) // 64) * 128, (n + rows - 1) // rows, 1), threadgroup=(128, 1, 1),
        )[0]
        assert mx.array_equal(original, batched).item()

    if groups > 512:
        start = groups * 4 - n
        args = dict(b=1, length=n, start=start, end=start + n, gs=4, budget=2048,
                    use_fused_score=True, allow_argpartition=True)
        indices, valid = _select_qsa_indices(query, keys, None, mx.arange(4), t=0, n=n, **args)
        # Use the same causal tile. At 513 groups, a single row can take the dense shortcut.
        counts = mx.arange(start + 1, start + n + 1, dtype=mx.int32)
        reference = qsa_score_kernel(
            inputs=[query, keys, counts // 4, _u32(groups)], template=[("H", 4), ("D", 128)],
            grid=(((groups + 31) // 32) * 256, n, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, n, groups)], output_dtypes=[mx.float32],
        )[0]
        selected = mx.argsort(-reference, axis=-1)[..., :512]
        assert mx.array_equal(indices[..., :2048:4] // 4, selected).item()
        assert mx.all(valid[..., :2048]).item()
        assert mx.array_equal(mx.sum(valid[0, :, 2048:], axis=-1), counts % 4).item()
        if groups > 8192:
            single, mask = _select_qsa_indices(query, keys, None, mx.arange(4), t=n - 1, n=1, **args)
            assert mx.array_equal(single, indices[:, -1:]).item()
            assert mx.array_equal(mask, valid[:, -1:]).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("n", [2, 3, 5, 6, 7, 19, 21, 64])
def test_vector_selection_preserves_uneven_causal_tiles(n, monkeypatch):
    # Scalar multi-row scorer matches single-query scalar reduction order bit-for-bit.
    monkeypatch.setenv("LAMQ_QWEN4_NAX_QSA", "0")
    # Start inside a tile. The padded final score group has no backing key.
    groups, offset = 8193, 3
    start = groups * 4 - n - offset
    query = mx.random.normal((1, n + offset, 4, 128), dtype=mx.bfloat16)
    keys = mx.random.normal((1, groups, 128), dtype=mx.bfloat16)
    actual, counts = _select_qsa_indices(
        query, keys, None, None, b=1, length=n + offset, start=start, end=groups * 4, gs=4,
        t=offset, n=n, budget=2048, use_fused_score=True, allow_argpartition=True,
    )
    complete = mx.arange(groups * 4 - n + 1, groups * 4 + 1) // 4
    scores = qsa_score_kernel(
        inputs=[mx.contiguous(query[:, offset:]), keys, complete, _u32(groups)], template=[("H", 4), ("D", 128)],
        grid=(((groups + 31) // 32) * 256, n, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, n, groups)], output_dtypes=[mx.float32],
    )[0]
    assert mx.array_equal(counts.reshape(-1) // 4, complete).item()
    assert mx.array_equal(actual, mx.argsort(-scores, axis=-1)[..., :512]).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("gs,n", [(4, 4), (4, 17), (3, 8), (16, 9)])
def test_compact_qsa_gather_matches_expanded_indices(bits, gs, n):
    """Include a partial last group, early queries and split boundaries inside groups."""
    rng = np.random.default_rng(104)

    def tensor(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32), mx.bfloat16)

    end = 9 * gs + 1
    query = tensor(1, 16, n, 256)
    iq, keys = tensor(1, n, 4, 128), tensor(1, end // gs, 128)
    kv = []
    for _ in range(2):
        data = tensor(1, 2, end, 256)
        kv.extend(mx.quantize(data, group_size=32, bits=bits) if bits else [data])
    args = dict(b=1, t=0, n=n, length=n, start=end - n, end=end, gs=gs, budget=8 * gs,
                use_fused_score=True, allow_argpartition=True)
    ids, mask = _select_qsa_indices(iq, keys, None, mx.arange(gs), **args)
    groups, counts = _select_qsa_indices(iq, keys, None, None, **args)
    assert ids.shape[-1] == (groups.shape[-1] + 1) * gs
    split = n <= 8
    meta = _u32(n, ids.shape[-1], end, 8)
    launch = dict(
        grid=(256, n * 2, 8) if split else (256, n, 2),
        threadgroup=(256, 1, 1),
        output_shapes=[(8, 16, n, 256), (8, 16, n)] if split else [query.shape],
        output_dtypes=[mx.float32, mx.float32] if split else [mx.bfloat16],
    )
    expanded = make_sparse_gather_sdpa_kernel(bits, split)(inputs=[query, *kv, ids, mask.astype(mx.uint8), meta], **launch)
    compact = make_sparse_gather_sdpa_kernel(bits, split, group_size=gs)(inputs=[query, *kv, groups, counts, meta], **launch)
    for before, after in zip(expanded, compact, strict=True):
        assert mx.array_equal(before, after).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_fused_qsa_score_tile_is_64_at_256k(monkeypatch):
    from runtime_mlx.qwen4 import kernels

    class _Stop(Exception):
        pass

    seen_tiles: list[tuple[int, bool]] = []

    def spy_tiles(length, tile, vector):
        seen_tiles.append((tile, vector))
        raise _Stop()

    monkeypatch.setattr(kernels, "_qsa_score_tiles", spy_tiles)
    q = mx.zeros((1, 16, 64, 256), dtype=mx.bfloat16)
    iq = mx.zeros((1, 64, 4, 128), dtype=mx.bfloat16)
    groups = mx.zeros((1, 65536, 128), dtype=mx.bfloat16)
    kv = [mx.zeros((1, 2, 16, 256), dtype=mx.bfloat16)]
    for use_fused in (True, False):
        with pytest.raises(_Stop):
            _qsa_sparse_sdpa_fast(
                q, iq, groups, None, kv, kv,
                start=262144 - 64, end=262144, gs=4, budget=2048, bits=0, use_fused_score=use_fused,
            )
    assert seen_tiles == [(64, True), (16, False)]


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize(("groups", "expected_bw"), [(8192, 4), (16384, 8), (65536, 16)])
@pytest.mark.parametrize("n", [2, 3, 5, 17])
def test_fused_qsa_bmax_matches_reference_scores_and_topk(groups, expected_bw, n):
    rng = np.random.default_rng(700 + groups + n)
    # Mix continuous values with exact ties to verify deterministic lower-ID tie breaking.
    q_np = rng.standard_normal((1, n, 4, 128), dtype=np.float32)
    k_np = rng.standard_normal((1, groups, 128), dtype=np.float32)
    k_np[:, :64, :] = k_np[:, 0:1, :]
    query = mx.array(q_np, mx.bfloat16)
    keys = mx.array(k_np, mx.bfloat16)
    complete = mx.array(np.linspace(groups - n, groups, n, dtype=np.int32), mx.int32)
    keep = 512
    bw = block_topk_width(groups, keep)
    assert bw == expected_bw

    rows = next((r for r in (4, 3, 2) if n % r == 0), 4)
    scores_bmax, bmax = qsa_score_multi_bmax_kernel(
        inputs=[query, keys, complete, _u32(groups, n)],
        template=[("R", rows), ("PARTIAL", bool(n % rows)), ("BW", bw)],
        grid=(((groups + 63) // 64) * 128, (n + rows - 1) // rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n, groups), (1, n, groups // bw)],
        output_dtypes=[mx.float32, mx.float32],
    )
    scores_ref = qsa_score_kernel(
        inputs=[query, keys, complete, _u32(groups, n)],
        template=[("H", 4), ("D", 128)],
        grid=(((groups + 31) // 32) * 256, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, n, groups)],
        output_dtypes=[mx.float32],
    )[0]
    bmax_ref = mx.max(scores_ref.reshape(1, n, groups // bw, bw), axis=-1)
    idx_fused = block_topk_indices(scores_bmax, keep, block_maxima=bmax, block_width=bw)
    idx_ref = mx.argsort(-scores_ref, axis=-1)[..., :keep]
    mx.eval(scores_bmax, bmax, scores_ref, bmax_ref, idx_fused, idx_ref)
    assert mx.array_equal(scores_bmax, scores_ref).item()
    assert mx.array_equal(bmax, bmax_ref).item()
    assert mx.array_equal(idx_fused, idx_ref).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize(("start", "length"), [(0, 1), (0, 64), (0, 129), (17, 9), (17, 65)])
def test_qsa_dense_causal_tile_64_matches_reference(bits, start, length):
    rng = np.random.default_rng(900 + bits * 100 + start + length)
    end = start + length
    scale = 256**-0.5
    q = mx.array(rng.standard_normal((1, 16, length, 256)).astype(np.float32) * 0.2, mx.bfloat16)
    k_raw = mx.array(rng.standard_normal((1, 2, end, 256)).astype(np.float32) * 0.2, mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((1, 2, end, 256)).astype(np.float32) * 0.2, mx.bfloat16)
    k_parts = mx.quantize(k_raw, group_size=32, bits=bits) if bits else [k_raw]
    v_parts = mx.quantize(v_raw, group_size=32, bits=bits) if bits else [v_raw]
    actual = _qsa_dense_causal(q, k_parts, v_parts, start=start, end=end, bits=bits, scale=scale)
    k_ref = _unpack_kv(k_parts, bits)
    v_ref = _unpack_kv(v_parts, bits)
    expected = mx.fast.scaled_dot_product_attention(
        q, k_ref, v_ref, scale=scale, mask="causal" if length > 1 else None,
    )
    mx.eval(actual, expected)
    max_diff = float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item())
    assert max_diff <= 1e-2, f"dense causal mismatch bits={bits} start={start} length={length}: {max_diff}"
