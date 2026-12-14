"""Qwen4-specific Apple Silicon Metal kernels and QSA sparse attention wrapper."""
from __future__ import annotations

import mlx.core as mx

from ..common.metal_ops import (
    gdn_pre_dyn_kernel as _q4_gdn_pre_dyn_k,
    gdn_pre_dyn_tiled_kernel as _q4_gdn_pre_dyn_tiled_k,
    gdn_pre_kernel as _q4_gdn_pre_k,
    gdn_pre_multi_kernel as _q4_gdn_pre_multi_k,
    gdn_rollback_ab_kernel as _q4_gdn_rollback_ab_k,
    gdn_step_ab_kernel as _q4_gdn_step_ab_k,
    gdn_step_dyn_ab_kernel as _q4_gdn_step_dyn_ab_k,
    gdn_step_dyn_kernel as _q4_gdn_step_dyn_k,
    gdn_step_kernel as _q4_gdn_step_k,
    gdn_step_multi_ab_kernel as _q4_gdn_step_multi_ab_k,
    gdn_step_multi_kernel as _q4_gdn_step_multi_k,
    gdn_step_tiled_ab_kernel as _q4_gdn_step_tiled_ab_k,
    get_gdn_post_kernel as _get_q4_gdn_post_k,
    make_sparse_gather_sdpa_kernel as _make_qsa_sdpa_kernel,
    qsa_score_kernel as _q4_qsa_score_k,
    qsa_score_multi_bmax_kernel,
    qsa_score_multi_kernel,
    rht2048_kernel as _q4_rht2048_k,
    rht2048_multi_kernel as _q4_rht2048_multi_k,
    split_k_sdpa_merge as _qsa_split_merge_c,
    swiglu_rht512_kernel as _q4_swiglu_rht512_k,
)
from ..common.dense_stage import _u32
from ..common.topk import block_topk_indices, block_topk_width

# Fused Qwen4 HC residual combine + next group-2048 RMSNorm in 1 Metal launch (exact bfloat16 parity)
_QWEN4_HC_COMBINE_NORM_SRC = """
    const uint blk = threadgroup_position_in_grid.x; // token * 4 + c
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint t = blk >> 2u;
    const uint c = blk & 3u;
    const float inj_v = (float)inj[t * 4u + c];
    const ulong h_off = (ulong)blk * 2048u;
    const ulong d_off = (ulong)t * 2048u;
    const ulong w_off = (ulong)c * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint idx = tid + k * 256u;
        bfloat16_t vb = (bfloat16_t)((float)hyper_in[h_off + idx] + (float)delta[d_off + idx] * inj_v);
        h_out[h_off + idx] = vb;
        float vf = (float)vb;
        vals[k] = vf;
        ss += vf * vf;
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 8u; i++) ss += red[i];
    const float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint idx = tid + k * 256u;
        h_norm_out[h_off + idx] = (bfloat16_t)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
    }
"""

_q4_hc_combine_norm_k = mx.fast.metal_kernel(
    name="qwen4_hc_combine_norm_2048",
    input_names=["hyper_in", "delta", "inj", "norm_w"],
    output_names=["h_out", "h_norm_out"],
    source=_QWEN4_HC_COMBINE_NORM_SRC,
)


def _unpack_kv(parts: list[mx.array] | tuple, bits: int) -> mx.array:
    return mx.dequantize(*parts, group_size=32, bits=bits) if bits else parts[0]


def _gather_kv(parts, indices: mx.array, bits: int) -> mx.array:
    # [B, queries, selected] -> [B * queries, KV heads, selected, D]
    b, n, count = indices.shape
    heads = parts[0].shape[1]
    batches = mx.arange(b)[:, None, None, None]
    kv_heads = mx.arange(heads)[None, None, :, None]
    rows = [a[batches, kv_heads, indices[:, :, None, :]].reshape(b * n, heads, count, -1) for a in parts]
    return _unpack_kv(rows, bits)


def _select_qsa_indices(
    iq: mx.array,
    groups_c: mx.array,
    keys_f32_t: mx.array | None,
    offsets: mx.array | None,
    *,
    b: int,
    t: int,
    n: int,
    length: int,
    start: int,
    end: int,
    gs: int,
    budget: int,
    use_fused_score: bool,
    allow_argpartition: bool,
) -> tuple[mx.array, mx.array]:
    """Return group IDs and causal counts, or expand them to token IDs and a mask with offsets."""
    counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
    complete = counts // gs
    n_groups = (start + t + n) // gs
    keep = min(budget // gs, n_groups)
    if keep == n_groups:
        selected = mx.broadcast_to(mx.arange(n_groups), (b, n, keep)).astype(mx.int32)
    else:
        iq_sub = iq if (t == 0 and n == length) else iq[:, t : t + n]
        bmax = None
        bmax_bw = None
        if use_fused_score:
            h_idx = int(iq.shape[2])
            d_idx = int(iq.shape[3])
            comp_i32 = mx.contiguous(complete.reshape(n).astype(mx.int32))
            # Share compiled ranks over 4096 consecutive token positions. Both
            # scorers mask groups beyond the causal boundary before reading keys.
            width = (n_groups + 1023) // 1024 * 1024 if allow_argpartition and n_groups >= 8192 else n_groups
            if h_idx == 4 and d_idx == 128 and n > 1:
                # Prefer full vectors. Only odd tiles without a divisor need a tail.
                rows = next((r for r in (4, 3, 2) if n % r == 0), 4)
                threads = 128
                grid = (((width + 63) // 64) * threads, (n + rows - 1) // rows, 1)
                bw = block_topk_width(width, keep) if allow_argpartition else None
                if bw in (4, 8, 16, 32, 64) and (width % bw) == 0:
                    scores, bmax = qsa_score_multi_bmax_kernel(
                        inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                        template=[("R", rows), ("PARTIAL", bool(n % rows)), ("BW", bw)],
                        grid=grid, threadgroup=(threads, 1, 1),
                        output_shapes=[(1, n, width), (1, n, width // bw)],
                        output_dtypes=[mx.float32, mx.float32],
                    )
                    bmax_bw = bw
                else:
                    scores = qsa_score_multi_kernel(
                        inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                        template=[("R", rows), ("PARTIAL", bool(n % rows))],
                        grid=grid, threadgroup=(threads, 1, 1),
                        output_shapes=[(1, n, width)],
                        output_dtypes=[mx.float32],
                    )[0]
            else:
                scores = _q4_qsa_score_k(
                    inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                    template=[("H", h_idx), ("D", d_idx)],
                    grid=(((width + 31) // 32) * 256, n, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1, n, width)],
                    output_dtypes=[mx.float32],
                )[0]
        else:
            assert keys_f32_t is not None
            candidates = mx.arange(n_groups)
            iq_tile = iq_sub.reshape(b, n * iq.shape[2], -1).astype(mx.float32)
            scores = mx.maximum(iq_tile @ keys_f32_t[:, :, :n_groups], 0).reshape(b, n, iq.shape[2], n_groups).sum(axis=2)
            scores = mx.where(candidates < complete, scores, -mx.inf)
        ranked = (
            block_topk_indices(scores, keep, block_maxima=bmax, block_width=bmax_bw)
            if allow_argpartition
            else None
        )
        if ranked is not None:
            selected = ranked.astype(mx.int32)
        elif allow_argpartition and n_groups > 2048:
            selected = mx.argpartition(-scores, keep, axis=-1)[..., :keep].astype(mx.int32)
        else:
            selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
    if offsets is None:
        return selected, counts
    tokens = (selected[..., None] * gs + offsets).reshape(b, n, keep * gs)
    tails = mx.broadcast_to(complete * gs + offsets, (b, n, gs))
    indices = mx.minimum(mx.concatenate([tokens, tails], axis=-1), end - 1).astype(mx.int32)
    valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
    return indices, valid


def _qsa_dense_causal(
    q: mx.array,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    end: int,
    bits: int,
    scale: float,
) -> mx.array:
    """Dense tiled causal SDPA for `q[B, H_q, T, D]` when total length `end <= budget`."""
    length = int(q.shape[2])
    k, v = (_unpack_kv([a[:, :, :end] for a in parts], bits) for parts in (k_parts, v_parts))
    tiles = []
    for t in range(0, length, 64):
        hi = min(t + 64, length)
        tiles.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, t:hi],
                k[:, :, : start + hi],
                v[:, :, : start + hi],
                scale=scale,
                mask="causal" if hi - t > 1 else None,
            )
        )
    return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=2)


def _qsa_score_tiles(length: int, tile: int, vector: bool):
    """Align uneven prefill tiles without changing which queries use split-K."""
    if length <= tile:
        yield 0, length
        return
    if not vector or tile < 16 or tile % 2 == 0 or tile % 3 == 0:
        for start in range(0, length, tile):
            yield start, min(tile, length - start)
        return

    # Only the last tile can contain eight or fewer queries here. It uses split-K.
    # Preserve that tail and fold any new short remainder into the previous tile.
    tail = length % tile
    stop = length - tail if tail <= 8 else length
    step = tile // 8 * 8
    start = 0
    while stop - start > step + 8:
        yield start, step
        start += step
    yield start, stop - start
    if stop < length:
        yield stop, tail


def _qsa_sparse_sdpa_fast(
    q: mx.array,
    iq: mx.array,
    groups_c: mx.array,
    keys_f32_t: mx.array | None,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    end: int,
    gs: int,
    budget: int,
    bits: int,
    use_fused_score: bool,
) -> mx.array:
    """Fused sparse-gather Metal SDPA for `q[1, 16, T, 256]` (bf16, GQA 8:1, `bits in {0, 4, 8}`)."""
    length = int(q.shape[2])
    h_idx = int(iq.shape[2])
    cap = int(k_parts[0].shape[2])
    n_groups_max = max(1, end // gs)
    # Fused scorer sums indexer heads in registers and writes (1, n, width) FP32 scores.
    score_row_bytes = n_groups_max * 4 if use_fused_score else (h_idx * n_groups_max * 4)
    score_tile = max(4, min(64, (16 << 20) // max(1, score_row_bytes)))
    kv_in = [*k_parts, *v_parts]
    outputs = []
    vector = use_fused_score and h_idx == 4 and iq.shape[-1] == 128
    for t, n in _qsa_score_tiles(length, score_tile, vector):
        group_ids, counts = _select_qsa_indices(
            iq, groups_c, keys_f32_t, None,
            b=1, t=t, n=n, length=length, start=start, end=end, gs=gs, budget=budget,
            use_fused_score=use_fused_score, allow_argpartition=True,
        )
        count = (group_ids.shape[-1] + 1) * gs
        plan = [mx.contiguous(group_ids), mx.contiguous(counts)]
        qt = mx.contiguous(q if (t == 0 and n == length) else q[:, :, t : t + n])
        if n <= 8:
            n_sp = 8
            kern = _make_qsa_sdpa_kernel(bits, split_k=True, group_size=gs)
            o_p, lse_p = kern(
                inputs=[qt, *kv_in, *plan, _u32(n, count, cap, n_sp)],
                grid=(256, n * 2, n_sp),
                threadgroup=(256, 1, 1),
                output_shapes=[(n_sp, 16, n, 256), (n_sp, 16, n)],
                output_dtypes=[mx.float32, mx.float32],
            )
            outputs.append(_qsa_split_merge_c(o_p, lse_p))
        else:
            kern = _make_qsa_sdpa_kernel(bits, split_k=False, group_size=gs)
            out = kern(
                inputs=[qt, *kv_in, *plan, _u32(n, count, cap)],
                grid=(256, n, 2),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 16, n, 256)],
                output_dtypes=[mx.bfloat16],
            )[0]
            outputs.append(out)
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def _qsa_sparse_sdpa_fallback(
    q: mx.array,
    iq: mx.array,
    groups_c: mx.array,
    keys_f32_t: mx.array | None,
    offsets: mx.array,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    end: int,
    gs: int,
    budget: int,
    bits: int,
    scale: float,
    use_fused_score: bool,
) -> mx.array:
    """Generic gather + MLX SDPA fallback for `q[B, H_q, T, D]` on CPU, `B > 1`, or non-256 dims."""
    b, heads, length, dim = q.shape
    row_bytes = sum(a.shape[-1] * a.itemsize for parts in (k_parts, v_parts) for a in parts)
    if bits:
        row_bytes += 2 * dim * q.itemsize
    gather_bytes = b * k_parts[0].shape[1] * (budget + gs) * row_bytes
    tile_cap = (48 << 20) if length <= 8 else (16 << 20)
    gather_tile = max(1, min(16, tile_cap // gather_bytes))
    outputs = []
    for t in range(0, length, 16):
        n = min(16, length - t)
        indices, valid = _select_qsa_indices(
            iq, groups_c, keys_f32_t, offsets,
            b=b, t=t, n=n, length=length, start=start, end=end, gs=gs, budget=budget,
            use_fused_score=use_fused_score, allow_argpartition=False,
        )
        for lo in range(0, n, gather_tile):
            hi = min(lo + gather_tile, n)
            batch = b * (hi - lo)
            qt = q[:, :, t + lo : t + hi].transpose(0, 2, 1, 3).reshape(batch, heads, 1, dim)
            kt, vt = (_gather_kv(parts, indices[:, lo:hi], bits) for parts in (k_parts, v_parts))
            out = mx.fast.scaled_dot_product_attention(
                qt, kt, vt, scale=scale, mask=valid[:, lo:hi].reshape(batch, 1, 1, -1),
            )
            if length > gather_tile:
                mx.eval(out)
            outputs.append(out.reshape(b, hi - lo, heads, dim).transpose(0, 2, 1, 3))
            del kt, vt
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def _qsa_attention(
    q: mx.array,
    iq: mx.array,
    groups: mx.array,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    gs: int,
    budget: int,
    bits: int,
) -> mx.array:
    """Qwen Sparse Attention on `q[B, H_q, T, D]`, indexer queries `iq[B, T, H_idx, D_idx]`,
    pooled indexer keys `groups[B, G, D_idx]`, and KV buffers `k_parts`/`v_parts` (`[B, H_kv, cap, D]`).
    """
    b, heads, length, dim = q.shape
    end = start + length
    scale = dim**-0.5
    if end <= budget:
        return _qsa_dense_causal(q, k_parts, v_parts, start=start, end=end, bits=bits, scale=scale)

    is_gpu = mx.default_device() == mx.gpu
    use_fast_qsa = (
        b == 1
        and heads == 16
        and k_parts[0].shape[1] == 2
        and dim == 256
        and bits in (0, 4, 8)
        and q.dtype == mx.bfloat16
        and is_gpu
    )
    h_idx, d_idx = int(iq.shape[2]), int(iq.shape[3])
    use_fused_score = (
        b == 1
        and is_gpu
        and (d_idx % 32) == 0
        and d_idx > 0
        and h_idx * d_idx <= 4096
        and (end // gs) > (budget // gs)
    )
    groups_c = mx.contiguous(groups) if use_fused_score else groups
    keys_f32_t = (
        None
        if (use_fused_score or end // gs <= budget // gs)
        else groups[:, : end // gs].astype(mx.float32).transpose(0, 2, 1)
    )
    if use_fast_qsa:
        return _qsa_sparse_sdpa_fast(
            q, iq, groups_c, keys_f32_t, k_parts, v_parts,
            start=start, end=end, gs=gs, budget=budget, bits=bits, use_fused_score=use_fused_score,
        )
    return _qsa_sparse_sdpa_fallback(
        q, iq, groups_c, keys_f32_t, mx.arange(gs), k_parts, v_parts,
        start=start, end=end, gs=gs, budget=budget, bits=bits, scale=scale, use_fused_score=use_fused_score,
    )


__all__ = [
    "_gather_kv",
    "_get_q4_gdn_post_k",
    "_make_qsa_sdpa_kernel",
    "_q4_gdn_pre_dyn_k",
    "_q4_gdn_pre_dyn_tiled_k",
    "_q4_gdn_pre_k",
    "_q4_gdn_pre_multi_k",
    "_q4_gdn_rollback_ab_k",
    "_q4_gdn_step_ab_k",
    "_q4_gdn_step_dyn_ab_k",
    "_q4_gdn_step_dyn_k",
    "_q4_gdn_step_k",
    "_q4_gdn_step_multi_ab_k",
    "_q4_gdn_step_multi_k",
    "_q4_gdn_step_tiled_ab_k",
    "_q4_hc_combine_norm_k",
    "_q4_qsa_score_k",
    "_q4_rht2048_k",
    "_q4_rht2048_multi_k",
    "_q4_swiglu_rht512_k",
    "_qsa_attention",
    "_qsa_split_merge_c",
    "_unpack_kv",
]
