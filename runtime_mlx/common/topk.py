"""Exact top-K selection for wide rows on Apple Silicon."""
from __future__ import annotations

import mlx.core as mx


@mx.compile
def _rank_from_maxima(scores: mx.array, maxima: mx.array, k: int, width: int) -> mx.array:
    best = mx.argsort(-maxima, axis=-1)[..., :k]
    # Restore input order before the stable sort so ties favour the lower ID,
    # even when two blocks have different maxima.
    best = mx.sort(best, axis=-1)
    ids = best[..., None] * width + mx.arange(width, dtype=mx.uint32)
    ids = ids.reshape(*scores.shape[:-1], k * width)
    values = mx.take_along_axis(scores, ids, axis=-1)
    order = mx.argsort(-values, axis=-1)[..., :k]
    return mx.take_along_axis(ids, order, axis=-1)


@mx.compile
def _rank_blocks(scores: mx.array, k: int, width: int) -> mx.array:
    blocks = scores.reshape(*scores.shape[:-1], -1, width)
    # Each better block contributes at least one better candidate. No element
    # outside these K blocks can enter the result.
    maxima = mx.max(blocks, axis=-1)
    return _rank_from_maxima(scores, maxima, k, width)


def block_topk_width(size: int, k: int) -> int | None:
    """Return the block width used by `block_topk_indices(scores, k)`, or None if disabled."""
    if size < 8192 or k <= 1 or k * 16 > size:
        return None
    return min(256, 1 << ((size // k).bit_length() // 2))


def block_topk_indices(
    scores: mx.array,
    k: int,
    *,
    block_maxima: mx.array | None = None,
    block_width: int | None = None,
) -> mx.array | None:
    """Return descending indices, or None when the caller's direct sort is cheaper."""
    size = scores.shape[-1]
    if size < 8192 or k <= 0 or k * 16 > size or mx.default_device() != mx.gpu:
        return None
    if k == 1:
        return mx.argmax(scores, axis=-1, keepdims=True)
    # Balance the number of block maxima against the number of final candidates.
    width = min(256, 1 << ((size // k).bit_length() // 2))
    if block_maxima is not None and block_width == width and (size % width) == 0:
        return _rank_from_maxima(scores, block_maxima, k, width)
    extra = -size % width
    if extra:
        scores = mx.pad(scores, [(0, 0)] * (scores.ndim - 1) + [(0, extra)], constant_values=-mx.inf)
    return _rank_blocks(scores, k, width)
