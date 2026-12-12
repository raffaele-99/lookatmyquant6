"""Qwen4-specific Apple Silicon Metal kernels and QSA sparse attention wrapper."""
from __future__ import annotations

import mlx.core as mx

from ..common.metal_ops import (
    gdn_pre_dyn_kernel as _q4_gdn_pre_dyn_k,
    gdn_pre_kernel as _q4_gdn_pre_k,
    gdn_pre_multi_kernel as _q4_gdn_pre_multi_k,
    gdn_step_dyn_kernel as _q4_gdn_step_dyn_k,
    gdn_step_kernel as _q4_gdn_step_k,
    gdn_step_multi_kernel as _q4_gdn_step_multi_k,
    get_gdn_post_kernel as _get_q4_gdn_post_k,
    make_sparse_gather_sdpa_kernel as _make_qsa_sdpa_kernel,
    rht2048_kernel as _q4_rht2048_k,
    rht2048_multi_kernel as _q4_rht2048_multi_k,
    split_k_sdpa_merge as _qsa_split_merge_c,
    swiglu_rht512_kernel as _q4_swiglu_rht512_k,
)
from ..inkling.fast_kernels import _u32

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


def _qsa_attention(q, iq, groups, k_parts, v_parts, *, start: int, gs: int, budget: int, bits: int):
    """Qwen Sparse Attention with fused sparse-gather Metal SDPA fast path and CPU/generic fallback."""
    b, heads, length, dim = q.shape
    end = start + length
    scale = dim**-0.5
    if end <= budget:
        k, v = (_unpack_kv([a[:, :, :end] for a in parts], bits) for parts in (k_parts, v_parts))
        tiles = []
        for t in range(0, length, 8):
            hi = min(t + 8, length)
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

    use_fast_qsa = (
        b == 1
        and heads == 16
        and k_parts[0].shape[1] == 2
        and dim == 256
        and bits in (0, 4, 8)
        and q.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )
    offsets = mx.arange(gs)
    outputs = []
    keys = groups[:, : end // gs].astype(mx.float32).transpose(0, 2, 1) if end // gs > budget // gs else None
    if use_fast_qsa:
        cap = int(k_parts[0].shape[2])
        n_groups_max = max(1, end // gs)
        score_tile = max(4, min(64, (16 << 20) // max(1, iq.shape[2] * n_groups_max * 4)))
        kv_in = [*k_parts, *v_parts]
        for t in range(0, length, score_tile):
            n = min(score_tile, length - t)
            counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
            complete = counts // gs
            n_groups = (start + t + n) // gs
            keep = min(budget // gs, n_groups)
            candidates = mx.arange(n_groups)
            if keep == n_groups:
                selected = mx.broadcast_to(candidates, (1, n, keep)).astype(mx.int32)
            else:
                iq_tile = iq[:, t : t + n].reshape(1, n * iq.shape[2], -1).astype(mx.float32)
                scores = mx.maximum(iq_tile @ keys[:, :, :n_groups], 0).reshape(1, n, iq.shape[2], n_groups).sum(axis=2)
                scores = mx.where(candidates < complete, scores, -mx.inf)
                if n_groups > 2048:
                    selected = mx.argpartition(-scores, keep, axis=-1)[..., :keep].astype(mx.int32)
                else:
                    selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
            tokens = (selected[..., None] * gs + offsets).reshape(1, n, keep * gs)
            tails = mx.broadcast_to(complete * gs + offsets, (1, n, gs))
            indices = mx.contiguous(mx.minimum(mx.concatenate([tokens, tails], axis=-1), end - 1).astype(mx.int32))
            valid_u8 = mx.contiguous(mx.concatenate([tokens < complete * gs, tails < counts], axis=-1).astype(mx.uint8))
            count = int(indices.shape[-1])
            qt = mx.contiguous(q[:, :, t : t + n])
            if n <= 8:
                n_sp = 8
                kern = _make_qsa_sdpa_kernel(bits, split_k=True)
                o_p, lse_p = kern(
                    inputs=[qt, *kv_in, indices, valid_u8, _u32(n, count, cap, n_sp)],
                    grid=(256, n * 2, n_sp),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(n_sp, 16, n, 256), (n_sp, 16, n)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                outputs.append(_qsa_split_merge_c(o_p, lse_p))
            else:
                kern = _make_qsa_sdpa_kernel(bits, split_k=False)
                out = kern(
                    inputs=[qt, *kv_in, indices, valid_u8, _u32(n, count, cap)],
                    grid=(256, n, 2),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1, 16, n, 256)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                outputs.append(out)
        return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)

    # Fallback path (non-256 dim, B>1, or CPU)
    row_bytes = sum(a.shape[-1] * a.itemsize for parts in (k_parts, v_parts) for a in parts)
    if bits:
        row_bytes += 2 * dim * q.itemsize
    gather_bytes = b * k_parts[0].shape[1] * (budget + gs) * row_bytes
    tile_cap = (48 << 20) if length <= 8 else (16 << 20)
    gather_tile = max(1, min(16, tile_cap // gather_bytes))
    for t in range(0, length, 16):
        n = min(16, length - t)
        counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
        complete = counts // gs
        n_groups = (start + t + n) // gs
        keep = min(budget // gs, n_groups)
        candidates = mx.arange(n_groups)
        if keep == n_groups:
            selected = mx.broadcast_to(candidates, (b, n, keep))
        else:
            iq_tile = iq[:, t : t + n].reshape(b, n * iq.shape[2], -1).astype(mx.float32)
            scores = mx.maximum(iq_tile @ keys[:, :, :n_groups], 0).reshape(b, n, iq.shape[2], n_groups).sum(axis=2)
            scores = mx.where(candidates < complete, scores, -mx.inf)
            selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
        tokens = (selected[..., None] * gs + offsets).reshape(b, n, keep * gs)
        tails = mx.broadcast_to(complete * gs + offsets, (b, n, gs))
        indices = mx.concatenate([tokens, tails], axis=-1)
        valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
        indices = mx.minimum(indices, end - 1)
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


__all__ = [
    "_gather_kv",
    "_get_q4_gdn_post_k",
    "_make_qsa_sdpa_kernel",
    "_q4_gdn_pre_dyn_k",
    "_q4_gdn_pre_k",
    "_q4_gdn_pre_multi_k",
    "_q4_gdn_step_dyn_k",
    "_q4_gdn_step_k",
    "_q4_gdn_step_multi_k",
    "_q4_hc_combine_norm_k",
    "_q4_rht2048_k",
    "_q4_rht2048_multi_k",
    "_q4_swiglu_rht512_k",
    "_qsa_attention",
    "_qsa_split_merge_c",
    "_unpack_kv",
]
