"""Exact group selection for the paired-query QSA prefill path."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from ..common.dense_stage import _u32


_SELECT_HEADER = """
// Each lane owns consecutive IDs. The prefix scans preserve that order, including ties.
template<uint V>
inline void q4_select512(
    thread const uint (&keys)[V], thread const uint (&ids)[V],
    threadgroup uint *selected, threadgroup uint *scratch, uint lane, uint sg
) {
    // Non-negative FP32 scores have the same order as their unsigned bit patterns.
    // The final rejected prefix counts exactly the scores above the cutoff.
    uint cutoff = 0, above = 0;
    for (int bit = 30; bit >= 0; --bit) {
        const uint probe = cutoff | (1u << bit);
        uint count = 0;
        #pragma unroll
        for (uint i = 0; i < V; ++i) count += uint(keys[i] >= probe);
        count = simd_sum(count);
        if (lane == 0) scratch[sg] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total = simd_sum(lane < 8 ? scratch[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (total >= 512) cutoff = probe;
        else above = total;
    }

    uint equal = 0;
    #pragma unroll
    for (uint i = 0; i < V; ++i) equal += uint(keys[i] == cutoff);
    const uint base = simd_prefix_exclusive_sum(equal);
    if (lane == 31) scratch[sg] = base + equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prior = simd_sum(lane < sg ? scratch[lane] : 0u) + base;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask = 0;
    #pragma unroll
    for (uint i = 0; i < V; ++i) {
        const bool tie = keys[i] == cutoff;
        mask |= uint(keys[i] > cutoff || (tie && prior + above < 512)) << i;
        prior += uint(tie);
    }
    const uint n = popcount(mask);
    const uint first = simd_prefix_exclusive_sum(n);
    if (lane == 31) scratch[sg] = first + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = simd_sum(lane < sg ? scratch[lane] : 0u) + first;
    #pragma unroll
    for (uint i = 0; i < V; ++i) {
        if (mask & (1u << i)) selected[pos++] = ids[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_SELECT_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x, width = meta[0], nb = width / BW;
    threadgroup uint selected[512], scratch[8];

    // A skipped block has at least 512 better maxima. Padded blocks and the causal
    // suffix sort after all valid IDs, even when every valid score is zero.
    uint peaks[V], blocks[V];
    #pragma unroll
    for (uint j = 0; j < V; ++j) {
        const uint b = tid * V + j;
        blocks[j] = b;
        peaks[j] = b < nb ? uint(max(0, as_type<int>(maxima[row * nb + b]))) : 0u;
    }
    q4_select512<V>(peaks, blocks, selected, scratch, lane, sg);

    constexpr uint S = 512 * BW / 256;
    uint keys[S], gids[S];
    #pragma unroll
    for (uint j = 0; j < S; ++j) {
        const uint idx = tid * S + j;
        const uint g = selected[idx / BW] * BW + (idx % BW);
        gids[j] = g;
        keys[j] = uint(max(0, as_type<int>(scores[row * width + g])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q4_select512<S>(keys, gids, selected, scratch, lane, sg);
    for (uint j = tid; j < 512; j += 256) result[row * 512 + j] = int(selected[j]);
"""


@lru_cache(maxsize=1)
def _selector():
    return mx.fast.metal_kernel(
        name="q4_qsa_prefill_select512",
        input_names=["scores", "maxima", "meta"],
        output_names=["result"],
        header=_SELECT_HEADER,
        source=_SELECT_SOURCE,
    )


def select_group_ids(scores: mx.array, maxima: mx.array, block_width: int) -> mx.array:
    """Return the best 512 groups in ID order for the subsequent pairwise union."""
    batch, n, width = scores.shape
    if batch != 1 or block_width not in (4, 8, 16) or width % block_width:
        raise ValueError("Expected one row batch and complete QSA score blocks")
    blocks = width // block_width
    if not 512 <= blocks <= 8192 or maxima.shape != (1, n, blocks):
        raise ValueError("Expected between 512 and 8192 QSA block maxima per row")
    # Up to 32 blocks and 32 candidates per lane. Specialise only on powers of two.
    items = 1 << (((blocks + 255) // 256) - 1).bit_length()
    return _selector()(
        inputs=[scores, maxima, _u32(width)],
        template=[("V", items), ("BW", block_width)],
        grid=(256 * n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, n, 512)],
        output_dtypes=[mx.int32],
    )[0]
