"""Model-agnostic sampling and lossless speculative rejection verification for MLX."""
from __future__ import annotations

import math
from contextlib import nullcontext

import mlx.core as mx
import numpy as np

from ..inkling.model import logits_to_probs


def sampling_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    """Return a normalised sampling distribution for each vocabulary row."""
    logits = logits.astype(mx.float32)
    if temp <= 0.0:
        return (mx.arange(logits.shape[-1]) == mx.argmax(logits, axis=-1, keepdims=True)).astype(mx.float32)
    wide_temp = not 2.0**-126 <= temp <= 2.0**126
    if 0 < top_k < logits.shape[-1] and not wide_temp:
        top_idx = mx.argpartition(-logits, top_k, axis=-1)[..., :top_k]
        top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
        if 0.0 < top_p < 1.0:
            sub_ord = mx.argsort(-top_vals, axis=-1)
            top_idx = mx.take_along_axis(top_idx, sub_ord, axis=-1)
            top_vals = mx.take_along_axis(top_vals, sub_ord, axis=-1)
        top_vals = top_vals - mx.max(top_vals, axis=-1, keepdims=True)
        top_probs = logits_to_probs(top_vals, temp=temp)
        if 0.0 < top_p < 1.0:
            kept = mx.where(mx.cumsum(top_probs, axis=-1, inclusive=False) <= top_p, top_probs, 0.0)
            top_probs = kept / mx.sum(kept, axis=-1, keepdims=True)
        return mx.put_along_axis(mx.zeros_like(logits), top_idx, top_probs, axis=-1)
    with mx.stream(mx.cpu) if wide_temp else nullcontext():
        if wide_temp:
            logits = logits.astype(mx.float64)
        order = None
        if 0.0 < top_p < 1.0:
            order = mx.argsort(-logits, axis=-1)
            logits = mx.take_along_axis(logits, order, axis=-1)
        if 0 < top_k < logits.shape[-1]:
            if order is not None:
                threshold = logits[..., top_k - 1 : top_k]
            else:
                idx = logits.shape[-1] - top_k
                threshold = mx.partition(logits, idx, axis=-1)[..., idx : idx + 1]
            logits = mx.where(logits >= threshold, logits, -math.inf)
        logits = logits - mx.max(logits, axis=-1, keepdims=True)
        if wide_temp:
            logits = mx.where(logits == -math.inf, -math.inf, logits / mx.array(temp, mx.float64)).astype(mx.float32)
            temp = 1.0
    probs = logits_to_probs(logits, temp=temp)
    if order is not None:
        kept = mx.where(mx.cumsum(probs, axis=-1, inclusive=False) <= top_p, probs, 0.0)
        kept = kept / mx.sum(kept, axis=-1, keepdims=True)
        probs = mx.put_along_axis(mx.zeros_like(probs), order, kept, axis=-1)
    return probs


def draw_token(weights: mx.array, key: mx.array | None) -> mx.array:
    """Draw a token index from unnormalised non-negative weights."""
    return mx.random.categorical(mx.log(weights), key=key)


@mx.compile
def verification_weights(probs: mx.array) -> mx.array:
    """Scale probabilities by a power of two while preserving FP32 subnormal mantissas on Metal."""
    probs = probs.astype(mx.float32)
    bits = probs.view(mx.uint32)
    return mx.where(bits < (1 << 23), bits.astype(mx.float32) * 2.0**-117, probs * 2.0**32)


def verify_sampled(
    proposals: mx.array,
    draft_probs: mx.array,
    target_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Verify a draft block with dense target/draft distributions and draw correction or bonus token."""
    k = proposals.shape[0]
    if k == 0:
        return [int(draw_token(verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p = verification_weights(target_probs[rows, proposals])
    q = verification_weights(draft_probs[rows, proposals])
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (q > 0) & ((p >= q) | (uniforms * q < p))
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = verification_weights(target_probs[matches])
    q_row = verification_weights(draft_probs[mx.minimum(matches, k - 1)])
    residual = mx.maximum(p_row - q_row, 0.0)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


def sparse_topk_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> tuple[mx.array, mx.array]:
    """Return sparse `(top_idx[..., K], top_probs[..., K])` without allocating a full-vocab array."""
    logits = logits.astype(mx.float32)
    top_idx = mx.argpartition(-logits, top_k, axis=-1)[..., :top_k]
    top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
    if 0.0 < top_p < 1.0:
        sub_ord = mx.argsort(-top_vals, axis=-1)
        top_idx = mx.take_along_axis(top_idx, sub_ord, axis=-1)
        top_vals = mx.take_along_axis(top_vals, sub_ord, axis=-1)
    top_vals = top_vals - mx.max(top_vals, axis=-1, keepdims=True)
    top_probs = logits_to_probs(top_vals, temp=temp)
    if 0.0 < top_p < 1.0:
        kept = mx.where(mx.cumsum(top_probs, axis=-1, inclusive=False) <= top_p, top_probs, 0.0)
        top_probs = kept / mx.sum(kept, axis=-1, keepdims=True)
    return top_idx, top_probs


def verify_sampled_sparse(
    proposals: mx.array,
    q_idxs: mx.array,
    q_probs: mx.array,
    p_idxs: mx.array,
    p_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification on sparse top-K distributions (zero full-vocab allocation)."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    u_final_mx = mx.random.uniform(shape=(), key=final_key)
    mx.eval(proposals, q_idxs, q_probs, p_idxs, p_probs, u_arr, u_final_mx)
    props = [int(x) for x in proposals.tolist()]
    qi_np = np.asarray(q_idxs, dtype=np.int64)
    qp_np = np.asarray(q_probs, dtype=np.float64)
    pi_np = np.asarray(p_idxs, dtype=np.int64)
    pp_np = np.asarray(p_probs, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)
    u_final = float(u_final_mx.item())

    n = 0
    for j in range(k):
        tok = props[j]
        pm = pp_np[j, pi_np[j] == tok]
        qm = qp_np[j, qi_np[j] == tok]
        pv = float(pm.sum()) if pm.size else 0.0
        qv = float(qm.sum()) if qm.size else 0.0
        if qv > 0.0 and (pv >= qv or us[j] * qv < pv):
            n += 1
        else:
            break

    p_map: dict[int, float] = {}
    for idx_v, pr_v in zip(pi_np[n], pp_np[n]):
        if pr_v > 0.0:
            p_map[int(idx_v)] = p_map.get(int(idx_v), 0.0) + float(pr_v)
    if n < k:
        q_map: dict[int, float] = {}
        for idx_v, qr_v in zip(qi_np[n], qp_np[n]):
            if qr_v > 0.0:
                q_map[int(idx_v)] = q_map.get(int(idx_v), 0.0) + float(qr_v)
        res = {tid: pv - q_map.get(tid, 0.0) for tid, pv in p_map.items() if pv > q_map.get(tid, 0.0)}
        cand = res if res else p_map
    else:
        cand = p_map
    if not cand:
        cand = {int(pi_np[n, 0]): 1.0}
    ids_c = sorted(cand.keys())
    w_c = np.array([cand[tid] for tid in ids_c], dtype=np.float64)
    w_c /= w_c.sum()
    pick = int(np.searchsorted(np.cumsum(w_c), u_final, side="right"))
    pick = min(pick, len(ids_c) - 1)
    return props[:n] + [ids_c[pick]], n


def sample_next_mx(
    logits: mx.array,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    *,
    key: mx.array | None = None,
) -> int:
    """Sample the next token ID from a single logit vector."""
    lg = logits.astype(mx.float32).reshape(-1)
    if temp <= 0.0:
        tok = mx.argmax(lg)
        mx.eval(tok)
        return int(tok.item())
    if 0 < top_k < lg.shape[-1] and (2.0**-126 <= temp <= 2.0**126):
        ti, tp = sparse_topk_probs(lg, temp, top_p, top_k)
        local = draw_token(tp, key)
        tok = ti[local]
        mx.eval(tok)
        return int(tok.item())
    return int(draw_token(sampling_probs(lg, temp, top_p, top_k), key).item())
