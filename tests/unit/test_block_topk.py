"""Exact block selection on vocabulary and compressed attention scores."""
import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.speculative import sparse_topk_probs
from runtime_mlx.common.topk import block_topk_indices


@pytest.mark.parametrize(("size", "k"), [(8192, 512), (8193, 1), (32777, 512), (65812, 20), (248320, 20)])
def test_block_ranking_preserves_global_ties_and_padding(size, k):
    rng = np.random.default_rng(4)
    scores = rng.integers(-3, 4, (2, 3, size)).astype(np.float32)
    scores[0, 0, :] = -np.inf
    scores[0, 1, :] = 1
    scores[0, 1, -1] = 2
    scores[0, 2, :] = -np.inf
    scores[0, 2, -1] = 42
    scores[1, 0, :] = rng.standard_normal(size)
    scores[1, 1, -2:] = np.inf
    scores[1, 2, -16:] = 4
    idx = block_topk_indices(mx.array(scores), k)
    expected = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    np.testing.assert_array_equal(np.asarray(idx), expected)


@pytest.mark.parametrize("top_p", [0.95, 1.0])
def test_topk_probabilities_match_direct_selection(top_p):
    x = mx.random.normal((4, 65812), dtype=mx.bfloat16).astype(mx.float32)
    actual_ids, actual_probs = sparse_topk_probs(x, 0.7, top_p, 20)
    expected = mx.argpartition(-x, 20, axis=-1)[..., :20]
    selected = mx.take_along_axis(x, expected, axis=-1)
    _, expected_probs = sparse_topk_probs(selected, 0.7, top_p, 20)
    assert mx.array_equal(actual_ids, expected).item()
    assert mx.array_equal(actual_probs, expected_probs).item()


def test_small_rows_and_cpu_use_direct_selection():
    assert block_topk_indices(mx.zeros((4096,)), 20) is None
    assert block_topk_indices(mx.zeros((8192,)), 1024) is None
    with mx.stream(mx.cpu):
        assert block_topk_indices(mx.zeros((65536,)), 20) is None
