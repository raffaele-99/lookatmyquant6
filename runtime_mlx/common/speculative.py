"""Model-agnostic sampling and lossless speculative rejection verification for MLX."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .topk import block_topk_indices


def _temp_softmax(logits: mx.array, temp: float) -> mx.array:
    """Convert shifted logits to float32 probabilities at temperature `temp`."""
    return mx.softmax(logits.astype(mx.float32) * (1.0 / float(temp)), axis=-1)


def sampling_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    """Return a normalised sampling distribution for each vocabulary row."""
    logits = logits.astype(mx.float32)
    if temp <= 0.0:
        return (mx.arange(logits.shape[-1]) == mx.argmax(logits, axis=-1, keepdims=True)).astype(mx.float32)
    wide_temp = not 2.0**-126 <= temp <= 2.0**126
    if 0 < top_k < logits.shape[-1] and not wide_temp:
        top_idx, top_probs = sparse_topk_probs(logits, temp, top_p, top_k)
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
    probs = _temp_softmax(logits, temp)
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


def verify_sampled_subset(
    proposals: mx.array,
    draft_prop_probs: mx.array,
    draft_sub_probs: mx.array,
    draft_vocab_ids: mx.array,
    target_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Lossless rejection-sampling verification when draft proposals are supported on `draft_vocab_ids`.

    The proposal distribution `q` equals `draft_sub_probs` on `draft_vocab_ids` and `0` everywhere else,
    so every out-of-subset token retains its full target probability `p(x)` in the rejection residual.
    """
    k = int(proposals.shape[0])
    if k == 0:
        return [int(draw_token(verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p = verification_weights(target_probs[rows, proposals])
    q = verification_weights(draft_prop_probs)
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (q > 0) & ((p >= q) | (uniforms * q < p))
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = verification_weights(target_probs[matches])
    q_sub_row = verification_weights(draft_sub_probs[mx.minimum(matches, k - 1)])
    q_row = mx.put_along_axis(mx.zeros_like(p_row), draft_vocab_ids, q_sub_row, axis=-1)
    residual = mx.maximum(p_row - q_row, 0.0)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


def verify_deterministic(
    proposals: mx.array,
    target_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact Leviathan et al. rejection sampling for deterministic proposals (`q(d_j) = 1`)."""
    k = int(proposals.shape[0])
    if k == 0:
        return [int(draw_token(verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p_w = verification_weights(target_probs[rows, proposals])
    one_w = mx.array(2.0**32, dtype=mx.float32)
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (p_w >= one_w) | (uniforms * one_w < p_w)
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = verification_weights(target_probs[matches])
    rej_tok = proposals[mx.minimum(matches, k - 1)]
    mask = mx.arange(p_row.shape[-1], dtype=rej_tok.dtype) == rej_tok
    residual = mx.where(mask, mx.array(0.0, dtype=mx.float32), p_row)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


@dataclass(frozen=True)
class DraftConfidencePolicy:
    """Two-stage confidence gating for adaptive linear MTP draft depth (`K=1..6`)."""

    base_steps: int = 3
    max_steps: int = 6
    extend_cum_threshold: float = 0.72
    extend_high_threshold: float = 0.85
    extend_step_threshold: float = 0.75
    extend_extra_low: int = 2
    extend_extra_high: int = 3
    early_exit_step_threshold: float = 0.25
    early_exit_cum_threshold: float = 0.20

    def extra_steps_for_chained(self, cum_conf: float, base_done: int, remaining: int) -> int:
        """Return extra zero-sync Stage-2 steps from Stage-1 cumulative confidence."""
        if base_done < self.base_steps or remaining <= base_done:
            return 0
        cap = min(self.max_steps, remaining) - base_done
        if cap <= 0 or cum_conf <= self.extend_cum_threshold:
            return 0
        extra = self.extend_extra_high if cum_conf >= self.extend_high_threshold else self.extend_extra_low
        return max(0, min(cap, extra))

    def should_continue_step(self, step_done: int, step_conf: float, cum_conf: float, remaining: int) -> bool:
        """Decide whether to draft another step when per-step host sync is already active."""
        if step_done >= min(self.max_steps, remaining):
            return False
        if step_done < self.base_steps:
            return step_conf >= self.early_exit_step_threshold and cum_conf >= self.early_exit_cum_threshold
        return cum_conf > self.extend_cum_threshold and step_conf >= self.extend_step_threshold


@mx.compile
def greedy_top1_and_prob(logits_1d: mx.array) -> tuple[mx.array, mx.array]:
    """Return `(argmax_idx, top1_softmax_prob)` for a 1D logit vector without materialising softmax."""
    lg = logits_1d.astype(mx.float32)
    idx = mx.argmax(lg)
    m = lg[idx]
    lse = mx.logsumexp(lg)
    return idx, mx.exp(m - lse)


def short_match_gate(
    logits_1d: mx.array,
    cand_idx: int,
    *,
    temp: float = 0.0,
    top_r: int = 3,
    prob_threshold: float = 0.25,
) -> mx.array:
    """Deterministic MTP-1 gate: accept `cand_idx` if it is top-1 or top-`top_r` with prob >= `prob_threshold`."""
    lg = logits_1d.astype(mx.float32)
    top1 = mx.argmax(lg)
    c_idx = mx.array(cand_idx, dtype=top1.dtype)
    is_top1 = top1 == c_idx
    if top_r <= 1:
        return is_top1
    inv_t = (1.0 / float(temp)) if (temp > 0.0 and 2.0**-126 <= temp <= 2.0**126) else 1.0
    scaled = lg * inv_t if inv_t != 1.0 else lg
    cand_val = scaled[cand_idx]
    rank_gt = mx.sum((scaled > cand_val).astype(mx.int32))
    cand_prob = mx.exp(cand_val - mx.logsumexp(scaled))
    return is_top1 | ((rank_gt < top_r) & (cand_prob >= prob_threshold))


class AdaptiveDraftDepth:
    """Adapt learned MTP draft depth (1..4) from rolling cycle throughput with hysteresis."""

    def __init__(
        self,
        initial: int = 3,
        *,
        min_depth: int = 1,
        max_depth: int = 4,
        prefer_depth: int = 3,
        hold_steps: int = 4,
        reprobe_interval: int = 24,
        hysteresis: float = 0.06,
        alpha: float = 0.25,
    ) -> None:
        self.min_depth = max(1, int(min_depth))
        self.max_depth = max(self.min_depth, int(max_depth))
        self.prefer_depth = max(self.min_depth, min(self.max_depth, int(prefer_depth)))
        self.hold_steps = max(1, int(hold_steps))
        self.reprobe_interval = max(self.hold_steps, int(reprobe_interval))
        self.hysteresis = float(hysteresis)
        self.alpha = float(alpha)

        self.depth = max(self.min_depth, min(self.max_depth, int(initial)))
        self._ema_emit: dict[int, float] = {}
        self._ema_time: dict[int, float] = {}
        self._ema_acc: dict[int, float] = {}
        self._samples: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self._failed_acc: dict[int, float] = {}
        self._total_steps = 0
        self._steps_at_depth = 0
        self._probe_from: int | None = None

    def throughput(self, depth: int) -> float | None:
        if self._samples.get(depth, 0) <= 0:
            return None
        return self._ema_emit[depth] / max(self._ema_time[depth], 1e-9)

    def _switch_margin(self, src: int, dst: int) -> float:
        if src == self.prefer_depth and dst != self.prefer_depth:
            return self.hysteresis + 0.02
        if dst == self.prefer_depth and src != self.prefer_depth:
            return max(0.02, self.hysteresis - 0.02)
        return self.hysteresis

    def _start_probe(self, cand: int) -> None:
        self._probe_from = self.depth
        # Reset stale measurement on re-probe so a regime shift is evaluated cleanly.
        self._samples[cand] = 0
        self.depth = cand
        self._steps_at_depth = 0

    def record(self, depth: int, n_match: int, emitted: int, cycle_s: float) -> int:
        """Record one completed learned-drafter cycle and return the next depth."""
        d = int(depth)
        if d != self.depth or d < self.min_depth or d > self.max_depth:
            return self.depth
        dt = max(float(cycle_s), 1e-6)
        acc = max(0.0, min(1.0, float(n_match) / float(d)))
        em = float(max(1, emitted))

        self._total_steps += 1
        self._steps_at_depth += 1
        self._last_seen[d] = self._total_steps
        prev_n = self._samples.get(d, 0)
        if prev_n == 0:
            self._ema_emit[d] = em
            self._ema_time[d] = dt
            self._ema_acc[d] = acc
        else:
            a = self.alpha
            self._ema_emit[d] = (1.0 - a) * self._ema_emit[d] + a * em
            self._ema_time[d] = (1.0 - a) * self._ema_time[d] + a * dt
            self._ema_acc[d] = (1.0 - a) * self._ema_acc[d] + a * acc
        self._samples[d] = prev_n + 1

        if self._steps_at_depth < self.hold_steps:
            return self.depth

        cur_tps = self.throughput(d)
        assert cur_tps is not None
        cur_acc = self._ema_acc[d]

        # Finish an active probe: keep candidate only if it beats the prior depth by margin.
        if self._probe_from is not None:
            origin = self._probe_from
            self._probe_from = None
            origin_tps = self.throughput(origin)
            if origin_tps is not None and cur_tps < origin_tps * (1.0 + self._switch_margin(origin, d)):
                self._failed_acc[d] = self._ema_acc.get(origin, cur_acc)
                self.depth = origin
                self._steps_at_depth = 0
                return self.depth
            self._failed_acc.pop(d, None)

        # Downward pressure on low acceptance (avoids wasted draft + verification rows).
        if d > self.min_depth and cur_acc < 0.35:
            cand = d - 1
            cand_tps = self.throughput(cand)
            failed_at = self._failed_acc.get(cand)
            regime_shifted = failed_at is None or (failed_at - cur_acc) >= 0.25
            cooldown = self.hold_steps * 2 if (cur_acc < 0.20 and regime_shifted) else self.reprobe_interval
            stale = (self._total_steps - self._last_seen.get(cand, -self.reprobe_interval)) >= cooldown
            if cand_tps is None or stale:
                self._start_probe(cand)
                return self.depth
            if cand_tps > cur_tps * (1.0 + self._switch_margin(d, cand)):
                self.depth = cand
                self._steps_at_depth = 0
                return self.depth

        # Upward pressure on high acceptance (captures longer repetitive runs).
        if d < self.max_depth and cur_acc >= 0.78:
            cand = d + 1
            cand_tps = self.throughput(cand)
            failed_at = self._failed_acc.get(cand)
            regime_shifted = failed_at is None or (cur_acc - failed_at) >= 0.25
            cooldown = self.hold_steps * 2 if (cur_acc >= 0.85 and regime_shifted) else self.reprobe_interval
            stale = (self._total_steps - self._last_seen.get(cand, -self.reprobe_interval)) >= cooldown
            if cand_tps is None or stale:
                self._start_probe(cand)
                return self.depth
            if cand_tps > cur_tps * (1.0 + self._switch_margin(d, cand)):
                self.depth = cand
                self._steps_at_depth = 0
                return self.depth

        # Opportunistic switch to a fresh neighbor with clearly higher measured throughput.
        for cand in (d - 1, d + 1):
            if cand < self.min_depth or cand > self.max_depth:
                continue
            cand_tps = self.throughput(cand)
            if cand_tps is not None and (self._total_steps - self._last_seen.get(cand, 0)) < self.reprobe_interval:
                if cand_tps > cur_tps * (1.0 + self._switch_margin(d, cand)):
                    self.depth = cand
                    self._steps_at_depth = 0
                    return self.depth

        return self.depth


def sparse_topk_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> tuple[mx.array, mx.array]:
    """Return sparse `(top_idx[..., K], top_probs[..., K])` without allocating a full-vocab array."""
    logits = logits.astype(mx.float32)
    vocab = int(logits.shape[-1])
    ordered = False
    if 0 < top_k < vocab:
        top_idx = block_topk_indices(logits, top_k)
        if top_idx is None:
            top_idx = mx.argpartition(-logits, top_k, axis=-1)[..., :top_k]
        else:
            ordered = True
        top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
    else:
        top_idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.uint32), logits.shape)
        top_vals = logits
    if not ordered and 0.0 < top_p < 1.0:
        sub_ord = mx.argsort(-top_vals, axis=-1)
        top_idx = mx.take_along_axis(top_idx, sub_ord, axis=-1)
        top_vals = mx.take_along_axis(top_vals, sub_ord, axis=-1)
    top_vals = top_vals - mx.max(top_vals, axis=-1, keepdims=True)
    top_probs = _temp_softmax(top_vals, temp)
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


def verify_sampled_sparse_q(
    proposals: mx.array,
    q_idxs: mx.array,
    q_probs: mx.array,
    p_dense: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification with sparse proposal `q` (`[K, top_k]`) and dense target `p` (`[K+1, V]`)."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    p_at = mx.take_along_axis(p_dense[:k], proposals[:, None], axis=-1).squeeze(-1) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    mx.eval(proposals, q_idxs, q_probs, p_at, u_arr)
    props = [int(x) for x in proposals.tolist()]
    qi_np = np.asarray(q_idxs, dtype=np.int64)
    qp_np = np.asarray(q_probs, dtype=np.float64)
    pa_np = np.asarray(p_at, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)

    n = 0
    for j in range(k):
        tok = props[j]
        qm = qp_np[j, qi_np[j] == tok]
        qv = float(qm.sum()) if qm.size else 0.0
        pv = float(pa_np[j])
        if qv > 0.0 and (pv >= qv or us[j] * qv < pv):
            n += 1
        else:
            break

    p_row = p_dense[n].astype(mx.float32)
    if n < k:
        q_row = mx.zeros_like(p_row)
        q_row = mx.put_along_axis(q_row, q_idxs[n].astype(mx.int32), q_probs[n].astype(mx.float32), axis=-1)
        res = mx.maximum(p_row - q_row, 0.0)
        z = mx.sum(res)
        bonus_probs = mx.where(z > 0.0, res / mx.maximum(z, 1e-30), p_row)
    else:
        bonus_probs = p_row
    bonus = int(draw_token(bonus_probs, final_key).item())
    return props[:n] + [bonus], n


def verify_deterministic_sparse(
    proposals: mx.array,
    p_idxs: mx.array,
    p_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification for deterministic proposals on sparse top-K distributions."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    u_final_mx = mx.random.uniform(shape=(), key=final_key)
    mx.eval(proposals, p_idxs, p_probs, u_arr, u_final_mx)
    props = [int(x) for x in proposals.tolist()]
    pi_np = np.asarray(p_idxs, dtype=np.int64)
    pp_np = np.asarray(p_probs, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)
    u_final = float(u_final_mx.item())

    n = 0
    for j in range(k):
        tok = props[j]
        row_sum = float(pp_np[j].sum())
        pm = pp_np[j, pi_np[j] == tok]
        pv = (float(pm.sum()) / row_sum) if (pm.size and row_sum > 0.0) else 0.0
        if pv > 0.0 and (pv >= 1.0 or us[j] < pv):
            n += 1
        else:
            break

    p_map: dict[int, float] = {}
    for idx_v, pr_v in zip(pi_np[n], pp_np[n]):
        if pr_v > 0.0:
            p_map[int(idx_v)] = p_map.get(int(idx_v), 0.0) + float(pr_v)
    if n < k:
        res = {tid: pv for tid, pv in p_map.items() if tid != props[n]}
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
