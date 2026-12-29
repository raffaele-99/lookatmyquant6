"""Streaming generation and speculative MTP/Eagle-3 decode loop for Qwen4 MLX."""
from __future__ import annotations

import json
import os
import time
import weakref
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, Iterator

import mlx.core as mx
import numpy as np

from ..common.capacity import current_capacity_controller
from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from ..common.prompt_lookup import PromptLookup
from ..common.repack import tile_quantized_projections
from ..common.speculative import (
    AdaptiveDraftDepth,
    DinkelbachStoppingPolicy,
    DraftConfidencePolicy,
    DraftConfidencePolicy as _DEFAULT_DRAFT_CONFIDENCE_POLICY,
    SpecTree,
    VerifyCostProfile,
    build_dfs_tree,
    calibrated_sampling_accept,
    calibrated_sampling_step_accept,
    draw_token as _draw_token,
    greedy_top1_and_prob as _greedy_top1_and_prob,
    greedy_top2_and_probs as _greedy_top2_and_probs,
    sample_next_mx as _sample_next_mx,
    sampling_probs as _sampling_probs,
    short_match_gate as _short_match_gate,
    sparse_topk_probs as _sparse_topk_probs,
    verify_deterministic as _verify_deterministic,
    verify_deterministic_sparse as _verify_deterministic_sparse,
    verify_sampled as _verify_sampled,
    verify_sampled_sparse as _verify_sampled_sparse,
    verify_sampled_sparse_q as _verify_sampled_sparse_q,
    verify_sampled_subset as _verify_sampled_subset,
    verify_tree_greedy as _verify_tree_greedy,
    verify_tree_sampled_sparse as _verify_tree_sampled_sparse,
)
from ..vision_common import IMAGE_TOKEN_ID
from .prompt_cache import (
    Qwen4PromptCache,
    _capture_drafter_state,
    _qwen4_disk_fingerprint,
    _restore_drafter_state,
)

if TYPE_CHECKING:
    from .dflash2 import Qwen4DFlash2MLX
    from .drafter import Qwen4DrafterMLX
    from .model import Qwen4MLXModel
    from .mtp import Qwen4NativeMTPMLX

_DRAFT_ID_MAPS: "weakref.WeakKeyDictionary[Any, dict[int, int]]" = weakref.WeakKeyDictionary()


def _ple_shift_ctx(ctx: np.ndarray, tok_id: int) -> np.ndarray:
    """Shift a `[1, ctx_len]` int64 PLE token context left by 1 and append `tok_id`."""
    ctx_len = int(ctx.shape[1])
    out = np.empty((1, ctx_len), dtype=np.int64)
    if ctx_len > 1:
        out[0, :-1] = ctx[0, 1:]
    out[0, -1] = int(tok_id)
    return out


class _PLEPrefetcher:
    """Per-round incremental PLE prefetch session on `model._ple_pool` (zero extra RAM, bit-exact)."""

    __slots__ = ("layer", "pool", "futures")

    def __init__(self, layer: Any, pool: Any):
        self.layer = layer
        self.pool = pool
        self.futures: dict[tuple[bytes, int], Any] = {}

    def submit(self, ctx: np.ndarray, tok_id: int) -> np.ndarray:
        ctx_c = np.ascontiguousarray(ctx, dtype=np.int64)
        tid = int(tok_id)
        key = (ctx_c.tobytes(), tid)
        if key not in self.futures:
            self.futures[key] = self.pool.submit(self.layer.read_ple_single, tid, ctx_c)
        return _ple_shift_ctx(ctx_c, tid)

    def submit_span(self, ctx: np.ndarray, toks: list[int]) -> np.ndarray:
        cur = ctx
        for tid in toks:
            cur = self.submit(cur, tid)
        return cur

    def cancel_pending(self) -> None:
        for fut in self.futures.values():
            fut.cancel()
        self.futures.clear()


def _post_rollback_ple_ctx(cache: Any, ple_layer: Any, n_keep: int, do_rollback: bool) -> np.ndarray:
    """Compute the exact `[1, ctx_len]` int64 PLE context active after committing `n_keep` tokens."""
    li = ple_layer.layer_idx
    ctx_len = ple_layer.cfg.ngram_size - 1
    if do_rollback and li in cache.ple_ctx_hist:
        hist = cache.ple_ctx_hist[li]
        if isinstance(hist, tuple):
            # Tree verify history handled separately via commit_path.
            prev = cache.ple_ctx.get(li)
            return prev.copy() if prev is not None else np.full((1, ctx_len), ple_layer.cfg.eos_token_id, dtype=np.int64)
        return np.ascontiguousarray(hist[:, n_keep : n_keep + ctx_len], dtype=np.int64)
    prev = cache.ple_ctx.get(li)
    if prev is None:
        return np.full((1, ctx_len), ple_layer.cfg.eos_token_id, dtype=np.int64)
    return np.ascontiguousarray(prev, dtype=np.int64)


def _draw_uniforms_np(n: int, key: mx.array | None) -> np.ndarray:
    """Draw `n` uniform float32 values in [0, 1) without GPU dispatch overhead."""
    if n <= 0:
        return np.empty((0,), dtype=np.float32)
    if key is None:
        return np.random.random(n).astype(np.float32)
    u = mx.random.uniform(shape=(n,), key=key, stream=mx.cpu)
    mx.eval(u)
    return np.asarray(u, dtype=np.float32)


class _UniformBuffer:
    """Batched uniform float32 stream (64 draws per CPU sync -> eliminates per-step mx.eval!)."""

    __slots__ = ("_next_key", "_buf", "_pos", "_pending")

    def __init__(self, next_key: Callable[[], mx.array | None] | None):
        self._next_key = next_key
        self._buf = np.empty((0,), dtype=np.float32)
        self._pos = 0
        self._pending: np.ndarray | None = None

    def _block(self, n: int) -> np.ndarray:
        key = self._next_key() if self._next_key is not None else None
        return _draw_uniforms_np(n, key)

    def _refill(self, min_n: int = 64) -> None:
        if self._pending is None:
            self._buf = self._block(max(64, min_n))
        elif min_n <= self._pending.size:
            self._buf = self._pending
        else:
            self._buf = np.concatenate((self._pending, self._block(min_n - self._pending.size)))
        self._pending = None
        self._pos = 0

    def peek_n(self, n: int) -> np.ndarray:
        """Read the next n individual draws. Only consume proposals that reach the policy."""
        if not 0 <= n <= 64:
            raise ValueError("A speculative batch must fit in one uniform block")
        if self._pos == self._buf.size:
            self._refill()
        end = self._pos + n
        if end <= self._buf.size:
            return self._buf[self._pos:end]
        if self._pending is None:
            self._pending = self._block(64)
        return np.concatenate((self._buf[self._pos:], self._pending[:end - self._buf.size]))

    def draw_one(self) -> float:
        if self._pos >= int(self._buf.size):
            self._refill(64)
        v = float(self._buf[self._pos])
        self._pos += 1
        return v

    def draw_n(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.empty((0,), dtype=np.float32)
        if self._pos + n > int(self._buf.size):
            self._refill(max(64, n))
        out = self._buf[self._pos : self._pos + n].copy()
        self._pos += n
        return out


def _draw_without_repl_sparse(
    q_ids: np.ndarray,
    q_prs: np.ndarray,
    exclude: set[int],
    draw_u: Callable[[], float],
) -> tuple[int, float] | None:
    """Draw one token unconditionally from `norm(q \\ exclude)` and return `(tok_id, orig_q_prob)`."""
    rem_items: list[tuple[int, float]] = []
    tot = 0.0
    for iq in range(int(q_ids.size)):
        tid = int(q_ids[iq])
        if tid in exclude:
            continue
        pr = float(q_prs[iq])
        if pr > 0.0:
            rem_items.append((tid, pr))
            tot += pr
    if tot <= 1e-12 or not rem_items:
        return None
    u_tgt = min(max(float(draw_u()), 0.0), 0.99999994) * tot
    acc = 0.0
    chosen = rem_items[-1]
    for item in rem_items:
        acc += item[1]
        if acc > u_tgt:
            chosen = item
            break
    return chosen


def _build_sampled_graft_native_q(
    p0_sel: float,
    q0_row: tuple[int, np.ndarray, np.ndarray],
    grafted: list[int],
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Build exact Leviathan `native_q` for sampled graft: step 0 uses MTP's sparse `q_0`, steps 1..m use singleton `1.0`."""
    k_g = len(grafted)
    qc0, qid0, qpr0 = q0_row
    qc0_i = int(qc0)
    q_stride = max(1, qc0_i)
    q_sel = np.ones(k_g, dtype=np.float32)
    q_sel[0] = float(p0_sel)
    q_cnt = np.ones(k_g, dtype=np.uint32)
    q_cnt[0] = qc0_i
    q_ids_2d = np.zeros((k_g, q_stride), dtype=np.uint32)
    q_prs_2d = np.zeros((k_g, q_stride), dtype=np.float32)
    if qc0_i > 0:
        q_ids_2d[0, :qc0_i] = qid0[:qc0_i]
        q_prs_2d[0, :qc0_i] = qpr0[:qc0_i]
    for idx_g in range(1, k_g):
        q_ids_2d[idx_g, 0] = int(grafted[idx_g])
        q_prs_2d[idx_g, 0] = 1.0
    return q_sel, q_cnt, q_stride, q_ids_2d, q_prs_2d


class _PromptTailCandTracker:
    """Per-request O(1) tracker of unique prompt + output tokens in `Cert4p1` tail buckets (`<= 2048` rows, 16 KB)."""

    _NEXT_ID = 0
    __slots__ = ("_tail", "min_mat", "max_cands", "_buf", "_count", "_seen", "version", "tracker_id")

    def __init__(self, cert4p1_tail: Any, prompt_ids: list[int], *, min_mat: int = 1, max_cands: int = 2048):
        _PromptTailCandTracker._NEXT_ID += 1
        self.tracker_id = _PromptTailCandTracker._NEXT_ID
        self._tail = cert4p1_tail
        self.min_mat = int(min_mat)
        self.max_cands = int(max_cands)
        self._buf = np.empty((self.max_cands, 2), dtype=np.uint32)
        cands, seen = cert4p1_tail.build_prompt_tail_cands(prompt_ids, min_mat=self.min_mat, max_cands=self.max_cands)
        n = int(cands.shape[0])
        if n > 0:
            self._buf[:n] = cands
        self._count = n
        self._seen = seen
        self.version = 1

    def push(self, token_ids: list[int]) -> None:
        if self._count >= self.max_cands:
            return
        added = False
        for tid in token_ids:
            t_int = int(tid)
            if t_int in self._seen:
                continue
            hit = self._tail.lookup_tail_entry(t_int, min_mat=self.min_mat)
            if hit is None:
                continue
            row, mi = hit
            self._buf[self._count, 0] = np.uint32(row)
            self._buf[self._count, 1] = np.uint32(1 | (mi << 16))
            self._count += 1
            self._seen.add(t_int)
            added = True
            if self._count >= self.max_cands:
                break
        if added:
            self.version += 1

    def active_view(self) -> np.ndarray:
        return self._buf[: self._count]


def _extra_tail_start(head: Any, context_tokens: int) -> int:
    """Extend the configured draft vocabulary with rare tokens from long prompts."""
    tail = getattr(head, "_cert4p1", None)
    if context_tokens < 65536 or tail is None or not head.can_draft_vocab:
        return -1
    # The first bucket has its own projection. The remaining prefix uses the stage matrices.
    covered = int(head._draft_cfg[0]) - int(head._fast_groups[1]["n_mats"])
    return covered if 0 <= covered < len(tail.mat_rows) else -1


# Marginal M6 verification costs for widths 2 through 10 at 4K context.
# Kernel tile changes make the fourth row cheaper than the fifth.
_MTP_COST = VerifyCostProfile(
    draft_ms=1.0,
    marginal_ms=3.2,
    increments_ms=(3.1, 2.6, 2.5, 3.7, 3.6, 3.2, 3.4, 2.9, 2.7),
)


class _SampledMTPPolicy(DinkelbachStoppingPolicy):
    """Estimate survival of a resident MTP prefix separately from its exact proposal probabilities."""

    @staticmethod
    def step_accept(p_selected: float, depth: int) -> float:
        # Near-point masses survive deeper drafts more often than ambiguous choices.
        # Keep this estimate and expected_next_accept in sync with q4_mtp_chain_gate_f32.
        if p_selected >= 0.999:
            return 0.96 - 0.015 * min(depth, 5)
        return 0.40 + 0.40 * p_selected - 0.06 * min(depth, 4)

    def expected_next_accept(self, step_done: int, q_cur: float) -> float:
        return (0.80 if q_cur > 0.85 else 0.66) - 0.02 * min(step_done - 1, 4)

    def verify_width(self, probabilities: np.ndarray, uniforms: np.ndarray) -> int:
        """Stop before a costly successor row while still verifying the current proposal."""
        reach = 1.0
        for j, (q, u) in enumerate(zip(probabilities, uniforms)):
            p = float(q)
            # Smaller acceptance draws favour a match. This estimate only controls
            # *later* rows. Never omit the proposal whose draw we just inspected.
            adjustment = (0.10 if p >= 0.999 else 0.30) * (0.5 - float(u))
            reach *= min(1.0, max(0.05, self.step_accept(p, j) + adjustment))
            if reach < self.tau_bonus(j + 1):
                return j + 1
        return len(probabilities) + 1


class _LongPromptMTPPolicy(_SampledMTPPolicy):
    """Price successor rows when MTP can propose rare tokens from the context."""

    @staticmethod
    def step_accept(p_selected: float, depth: int) -> float:
        # With the expanded vocabulary, near-certain proposals retain their match rate at depth.
        if p_selected >= 0.999:
            return 0.96
        return _SampledMTPPolicy.step_accept(p_selected, depth)


def _build_mtp_chain_gate_cfg(
    confidence_policy: DraftConfidencePolicy | DinkelbachStoppingPolicy | None,
    eos_ids: set[int] | None,
    k_max: int,
) -> dict[str, Any] | None:
    """Precompute exact GPU-side Dinkelbach + EOS early-exit parameters for single-CB `mtp_chain_sample`."""
    if not isinstance(confidence_policy, DinkelbachStoppingPolicy):
        return None
    n_steps = min(16, max(1, int(k_max)))
    tau_step = [0.0] * 16
    rho_next = [1.0] * 16
    ood = confidence_policy._ood_rho
    for s in range(n_steps):
        step_done = s + 1
        tau_s = float(confidence_policy.tau_chain(step_done))
        if step_done < confidence_policy.base_steps and confidence_policy.early_exit_scale != 1.0:
            tau_s *= float(confidence_policy.early_exit_scale)
        tau_step[s] = tau_s
        rho_next[s] = float(ood[min(step_done, len(ood) - 1)])
    eos_list = [int(t) for t in sorted(eos_ids) if int(t) >= 0] if eos_ids else []
    if len(eos_list) > 8:
        return None
    return {
        "enabled": True,
        "use_cal_samp": bool(confidence_policy.sampling_mode),
        "resident_sampling": isinstance(confidence_policy, _SampledMTPPolicy),
        "long_prompt": isinstance(confidence_policy, _LongPromptMTPPolicy),
        "eos_ids": eos_list,
        "ema_step_acc": float(confidence_policy._ema_step_acc),
        "cal": float(confidence_policy.acceptance_cal if confidence_policy._in_cold_low_al_storm else 1.0),
        "tau_step": tau_step,
        "rho_next": rho_next,
    }


def _draft_vocab_id_map(model: "Qwen4MLXModel", draft_cache: tuple[mx.array, dict[int, int]] | None) -> dict[int, int] | None:
    """Return a cached `token_id -> local_draft_idx` mapping when draft vocabulary pruning is active."""
    if draft_cache is not None:
        return draft_cache[1]
    lm_head = model.lm_head
    if not lm_head.can_draft_vocab:
        return None
    cached = _DRAFT_ID_MAPS.get(lm_head)
    if cached is not None:
        return cached
    ids_np = lm_head.draft_vocab_ids_np
    if ids_np is None:
        return None
    mapping = {int(tid): idx for idx, tid in enumerate(ids_np.tolist())}
    _DRAFT_ID_MAPS[lm_head] = mapping
    return mapping


def _lookup_gate_scores(
    lg_row: mx.array,
    cand_idxs: list[int],
    *,
    sampling: bool,
    temp: float,
) -> mx.array:
    """Compute `(n_cands, 2)` `[prob, rank]` scores for multi-branch lookup gating in one pass."""
    lg_f = lg_row.astype(mx.float32)
    inv_t = (1.0 / float(temp)) if (sampling and 2.0**-126 <= temp <= 2.0**126) else 1.0
    scaled = lg_f * inv_t if inv_t != 1.0 else lg_f
    lse = mx.logsumexp(scaled)
    c_arr = mx.array(cand_idxs, dtype=mx.int32)
    c_vals = scaled[c_arr]
    c_probs = mx.exp(c_vals - lse)
    c_ranks = mx.sum((scaled[None, :] > c_vals[:, None]).astype(mx.int32), axis=-1).astype(mx.float32)
    return mx.stack([c_probs, c_ranks], axis=-1)


def _draft_one_step(
    model: "Qwen4MLXModel",
    drafter: Any,
    d_kv: Any,
    emb_d: mx.array,
    h_d: mx.array,
    *,
    wide: bool,
    use_draft_vocab: bool,
    use_sparse_samp: bool,
    use_subset_samp: bool,
    sampling: bool,
    temp: float,
    top_p: float,
    top_k: int,
    next_key: Callable[[], mx.array | None],
    draft_q_idxs: list[mx.array],
    draft_probs: list[mx.array],
    need_conf: bool = False,
    short_cand_local_idx: int | None = None,
    short_gate_prob: float = 0.25,
    lookup_cand_local_idxs: list[int] | None = None,
    top2_out: list[tuple[mx.array, mx.array]] | None = None,
) -> tuple[mx.array, mx.array | None, mx.array, mx.array | None, mx.array | None, mx.array | None]:
    """Execute one speculative draft step and return `(tok, local_idx, h_next, d_vids, conf, gate_info)`."""
    d_vids: mx.array | None = None
    local_d: mx.array | None = None
    conf_d: mx.array | None = None
    gate_info: mx.array | None = None
    # Single-CB Native Metal 4 MTP fast path: fuses MTP layer + 65K draft head + top2_prob in ONE CB!
    if (
        wide
        and use_draft_vocab
        and not sampling
        and getattr(d_kv, "live_kv_mode", "off") == "off"
        and getattr(d_kv, "_streaming", False)
        and hasattr(drafter, "_get_native_engine")
    ):
        nat_eng = drafter._get_native_engine()
        if nat_eng is not None and model.lm_head._draft_cfg is not None:
            d_vids = model.lm_head._draft_cfg[2]
            lg_np, h_d, top2 = nat_eng.mtp_forward(
                emb_d, h_d, d_kv,
                rope_delta=int(getattr(d_kv, "rope_delta", 0)),
                cache_only=False,
                logits_mode=2,
                compute_top2=True,
            )
            assert top2 is not None
            l1, p1, l2, p2 = top2
            if lookup_cand_local_idxs:
                row = lg_np[0]
                m_val = float(row[l1])
                c_vals = np.array([float(row[ci]) for ci in lookup_cand_local_idxs], dtype=np.float64)
                lse = m_val + float(np.log(np.sum(np.exp(row.astype(np.float64) - m_val))))
                c_probs = np.exp(c_vals - lse)
                c_ranks = np.array([float(np.sum(row > cv)) for cv in c_vals], dtype=np.float32)
                gate_info = mx.array(np.stack([c_probs.astype(np.float32), c_ranks], axis=-1))
            elif short_cand_local_idx is not None:
                row = lg_np[0]
                cv = float(row[short_cand_local_idx])
                rk = int(np.sum(row > cv))
                if rk == 0:
                    ok = True
                elif rk < 3:
                    m_val = float(row[l1])
                    lse = m_val + float(np.log(np.sum(np.exp(row.astype(np.float64) - m_val))))
                    ok = float(np.exp(cv - lse)) >= short_gate_prob
                else:
                    ok = False
                gate_info = mx.array(ok)
            local_d = mx.array(l1, dtype=mx.int32)
            tok_d = d_vids[l1]
            if need_conf:
                conf_d = mx.array(p1, dtype=mx.float32)
            if top2_out is not None:
                top2_out.append((d_vids[l2], mx.array(p2, dtype=mx.float32)))
            return tok_d, local_d, h_d, d_vids, conf_d, gate_info
    if use_draft_vocab:
        if wide:
            mixed_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv, logits=None)
        else:
            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
            mixed_d = h_d
        lg_d, d_vids = model.lm_head.draft_logits(mixed_d)
        lg_row = lg_d[0, 0]
        if lookup_cand_local_idxs:
            gate_info = _lookup_gate_scores(lg_row, lookup_cand_local_idxs, sampling=sampling, temp=temp)
        elif short_cand_local_idx is not None:
            gate_info = _short_match_gate(
                lg_row, short_cand_local_idx, temp=temp if sampling else 0.0, top_r=3, prob_threshold=short_gate_prob,
            )
        if use_sparse_samp:
            lqi, qp = _sparse_topk_probs(lg_row, temp, top_p, top_k)
            qi = d_vids[lqi]
            draft_q_idxs.append(qi)
            draft_probs.append(qp)
            draw_pos = _draw_token(qp, next_key())
            local_d = lqi[draw_pos]
            tok_d = qi[draw_pos]
            if need_conf:
                conf_d = qp[draw_pos]
        elif use_subset_samp:
            q_sub = _sampling_probs(lg_row, temp, top_p, top_k)
            local_d = _draw_token(q_sub, next_key())
            p_sel = q_sub[local_d]
            draft_probs.append(q_sub)
            draft_q_idxs.append(p_sel)
            tok_d = d_vids[local_d]
            if need_conf:
                conf_d = p_sel
        elif top2_out is not None:
            local_d, conf_d, local2_d, p2_d = _greedy_top2_and_probs(lg_row)
            tok_d = d_vids[local_d]
            top2_out.append((d_vids[local2_d], p2_d))
        elif need_conf:
            local_d, conf_d = _greedy_top1_and_prob(lg_row)
            tok_d = d_vids[local_d]
        else:
            local_d = mx.argmax(lg_row)
            tok_d = d_vids[local_d]
    else:
        if wide:
            lg_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
        else:
            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
            lg_d = model.lm_head(h_d)
        lg_row = lg_d[0, 0]
        if lookup_cand_local_idxs:
            gate_info = _lookup_gate_scores(lg_row, lookup_cand_local_idxs, sampling=sampling, temp=temp)
        elif short_cand_local_idx is not None:
            gate_info = _short_match_gate(
                lg_row, short_cand_local_idx, temp=temp if sampling else 0.0, top_r=3, prob_threshold=short_gate_prob,
            )
        if use_sparse_samp:
            qi, qp = _sparse_topk_probs(lg_row, temp, top_p, top_k)
            draft_q_idxs.append(qi)
            draft_probs.append(qp)
            draw_pos = _draw_token(qp, next_key())
            tok_d = qi[draw_pos]
            if need_conf:
                conf_d = qp[draw_pos]
        elif sampling:
            q = _sampling_probs(lg_row, temp, top_p, top_k)
            draft_probs.append(q)
            tok_d = _draw_token(q, next_key())
            if need_conf:
                conf_d = q[tok_d]
        elif top2_out is not None:
            tok_d, conf_d, tok2_d, p2_d = _greedy_top2_and_probs(lg_row)
            top2_out.append((tok2_d, p2_d))
        elif need_conf:
            tok_d, conf_d = _greedy_top1_and_prob(lg_row)
        else:
            tok_d = mx.argmax(lg_row)
    return tok_d, local_d, h_d, d_vids, conf_d, gate_info


def _draft_block_native_mtp(
    model,
    drafter,
    nat_eng,
    d_kv,
    next_id: int,
    h_cur: mx.array | None,
    h_cur_io_row: int | None,
    k_d: int,
    *,
    remaining: int,
    sampling: bool = False,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    next_key: Callable[[], mx.array | None] | None = None,
    u_buf: _UniformBuffer | None = None,
    confidence_policy: DraftConfidencePolicy | DinkelbachStoppingPolicy | None,
    short_cand: list[int] | None,
    short_gate_prob: float,
    lookup_cands: list[tuple[int, int, list[int], float]] | None,
    lookup_obj: PromptLookup | None,
    graft_limit: int,
    eos_ids: set[int] | None,
    allow_tree: bool,
    ple_pref: _PLEPrefetcher | None = None,
    ple_ctx_after_anchor: np.ndarray | None = None,
    fused_sync: tuple[Any, int, int, int, list[int] | None, list[int], list[int], np.ndarray | None, mx.array | None] | None = None,
    prompt_tail_tracker: _PromptTailCandTracker | None = None,
):
    """ZERO-MLX single-CB Native Metal 4 MTP drafting (greedy AND temp > 0 GPU sampling + SpecTree)."""
    _set_pt = getattr(nat_eng, "set_mtp_prompt_tail_cands", None)
    if _set_pt is not None:
        if prompt_tail_tracker is not None:
            _set_pt(
                prompt_tail_tracker.active_view(),
                version=prompt_tail_tracker.version,
                owner_id=prompt_tail_tracker.tracker_id,
            )
        else:
            _set_pt(None, version=0, owner_id=0)
    d_vids_np = model.lm_head.draft_vocab_ids_np
    assert d_vids_np is not None
    d_vids_u32 = getattr(model.lm_head, "_draft_vocab_ids_u32", None)
    if d_vids_u32 is None or len(d_vids_u32) != len(d_vids_np):
        d_vids_u32 = np.ascontiguousarray(d_vids_np, dtype=np.uint32)
        model.lm_head._draft_vocab_ids_u32 = d_vids_u32
    # Native MTP reads embeddings from the target. Lookups only need the ID map.
    id_map = _draft_vocab_id_map(model, None) if lookup_cands or short_cand is not None else None
    rope_delta = int(getattr(d_kv, "rope_delta", 0))
    can_1cb_mtp_samp = bool(sampling and getattr(nat_eng, "_has_cert4p1", False) and 1 <= int(top_k) <= 64 and float(temp) > 0.0)
    want_greedy_tree = bool(allow_tree and (not sampling) and remaining >= 2)
    want_sampled_tree = bool(
        allow_tree
        and sampling
        and can_1cb_mtp_samp
        and remaining >= 2
        and os.environ.get("LAMQ_QWEN4_SAMPLED_TREE", "0") != "0"
    )
    want_tree = want_greedy_tree
    draw_u = u_buf.draw_one if u_buf is not None else (lambda: float(_draw_uniforms_np(1, next_key() if next_key is not None else None)[0]))
    k_base = min(k_d, remaining)
    k_max = min(confidence_policy.max_steps, remaining) if confidence_policy is not None else k_base
    meta: dict[str, Any] = {
        "short_accepted": False,
        "short_rejected": False,
        "graft_accepted": False,
        "chosen_ep": 0,
        "chosen_mlen": 0,
        "extended": False,
        "early_exit": False,
        "steps_run": 0,
        "spec_tree": None,
        "tree_kind": None,
        "hedge_lookup_branch": None,
        "native_q": None,
        "tree_q_by_node": None,
        "tree_child_order": None,
        "tree_det_nodes": None,
    }

    valid_lookup: list[tuple[int, int, list[int], float, int]] = []
    if lookup_cands:
        for mlen, ep, span, p_th in lookup_cands:
            if not span:
                continue
            lidx = id_map.get(span[0]) if id_map is not None else None
            if lidx is not None:
                valid_lookup.append((mlen, ep, span, p_th, lidx))
        if not valid_lookup:
            meta["short_rejected"] = True

    short_local_idx: int | None = None
    if not valid_lookup and short_cand:
        short_local_idx = id_map.get(short_cand[0]) if id_map is not None else None
        if short_local_idx is None:
            meta["short_rejected"] = True
            short_cand = None

    draft_ids: list[int] = []
    step0_top2: tuple[int, float] | None = None
    hedge_cand: tuple[int, int, list[int]] | None = None
    samp_graft_p0 = float(os.environ.get("LAMQ_QWEN4_SAMP_GRAFT_P0", "0.80"))
    samp_graft_min_len = int(os.environ.get("LAMQ_QWEN4_SAMP_GRAFT_MIN_LEN", "7"))

    def _try_graft_nat(tok0_int: int, p0: float) -> list[int] | None:
        if (
            lookup_obj is None
            or graft_limit <= 0
            or remaining < 2
            or (eos_ids is not None and tok0_int in eos_ids)
        ):
            return None
        min_p0 = samp_graft_p0 if sampling else 0.55
        if p0 < min_p0:
            return None
        g_min_len = samp_graft_min_len if sampling else 5
        g_lim = min(6 if sampling else graft_limit, remaining - 1)
        if g_lim < 1:
            return None
        g_len, g_ep, g_span = lookup_obj.propose_graft(tok0_int, g_lim, min_len=g_min_len)
        if g_len < g_min_len or not g_span:
            return None
        if sampling:
            g_cap = 6 if g_len >= 10 else 5
            g_span = g_span[: min(len(g_span), g_cap, remaining - 1)]
        if eos_ids is not None:
            for idx_e, gt in enumerate(g_span):
                if gt in eos_ids:
                    g_span = g_span[: idx_e + 1]
                    break
        if not g_span:
            return None
        meta["graft_accepted"] = True
        meta["chosen_ep"] = g_ep
        meta["chosen_mlen"] = g_len
        return [tok0_int, *g_span]

    def _try_build_tree_nat(cur_draft_ids: list[int]) -> list[int] | None:
        if not cur_draft_ids:
            return None
        if hedge_cand is not None:
            h_mlen, h_ep, h_span = hedge_cand
            if sampling:
                if len(nat_q_rows) != len(cur_draft_ids):
                    return None
                tree_cap = (
                    8
                    if model.is_split
                    else min(16, max(4, int(os.environ.get("LAMQ_QWEN4_STREE_MAX_N", "12"))))
                )
                lu_cap = min(len(h_span), max(1, tree_cap - 1 - len(cur_draft_ids)), remaining)
                lu_br = h_span[:lu_cap]
                if lu_br and lu_br[0] != cur_draft_ids[0]:
                    tree = build_dfs_tree(next_id, [cur_draft_ids, lu_br])
                    if tree.size <= tree_cap and tree.max_stack <= 4:
                        node_pfx: list[tuple[int, ...]] = [()] * tree.size
                        for u in range(1, tree.size):
                            node_pfx[u] = node_pfx[tree.parents[u]] + (int(tree.tokens[u]),)
                        mtp_pfx_q: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
                        for step_u in range(len(cur_draft_ids)):
                            _, qid_u, qpr_u = nat_q_rows[step_u]
                            mtp_pfx_q[tuple(cur_draft_ids[:step_u])] = (qid_u, qpr_u)
                        mtp_root_tok = int(cur_draft_ids[0])
                        lu_root_tok = int(lu_br[0])
                        det_nodes = {u for u in range(1, tree.size) if node_pfx[u][0] == lu_root_tok}
                        q_by_node: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                        ch_order_by_node: dict[int, list[int]] = {}
                        for u in range(tree.size):
                            if not tree.children[u]:
                                continue
                            pfx_u = node_pfx[u]
                            if u == 0:
                                tok_to_c = {int(tree.tokens[c]): int(c) for c in tree.children[0]}
                                ch_order_by_node[0] = [tok_to_c[mtp_root_tok], tok_to_c[lu_root_tok]]
                                q_by_node[0] = mtp_pfx_q[()]
                            else:
                                ch_order_by_node[u] = [int(c) for c in tree.children[u]]
                                if pfx_u in mtp_pfx_q:
                                    q_by_node[u] = mtp_pfx_q[pfx_u]
                        meta["spec_tree"] = tree
                        meta["tree_kind"] = "hedge"
                        meta["chosen_mlen"] = h_mlen
                        meta["chosen_ep"] = h_ep
                        meta["hedge_lookup_branch"] = lu_br
                        meta["tree_q_by_node"] = q_by_node
                        meta["tree_child_order"] = ch_order_by_node
                        meta["tree_det_nodes"] = det_nodes
                        return list(tree.tokens[1:])
                return None
            lu_cap = min(len(h_span), max(1, 7 - 1 - len(cur_draft_ids)), remaining)
            lu_br = h_span[:lu_cap]
            if lu_br and lu_br[0] != cur_draft_ids[0]:
                tree = build_dfs_tree(next_id, [cur_draft_ids, lu_br])
                meta["spec_tree"] = tree
                meta["tree_kind"] = "hedge"
                meta["chosen_mlen"] = h_mlen
                meta["chosen_ep"] = h_ep
                meta["hedge_lookup_branch"] = lu_br
                return list(tree.tokens[1:])
        if want_tree and step0_top2 is not None and len(cur_draft_ids) + 2 <= 8:
            tok2, p2 = step0_top2
            tau_sib = (
                float(os.environ.get("LAMQ_QWEN4_TAU_SIB", "0.24"))
                if not model.is_split
                else (
                    confidence_policy.tau_sibling()
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                    else 0.28
                )
            )
            if tok2 != cur_draft_ids[0] and p2 >= tau_sib:
                tree = build_dfs_tree(next_id, [cur_draft_ids, [tok2]])
                meta["spec_tree"] = tree
                meta["tree_kind"] = "fork"
                return list(tree.tokens[1:])
        return None

    t_d = next_id
    ple_cur_ctx = ple_ctx_after_anchor
    ple_chain_ctxs: list[np.ndarray] = []
    cum_conf_val = 1.0
    nat_q_sel: list[float] = []
    nat_q_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    h_0_u16: np.ndarray | None = None
    d_anchor_pos: int | None = None
    has_j0_lookup = bool(valid_lookup or (short_cand is not None and short_local_idx is not None))
    # A chain supplies rows to the same policy as individual steps. A chunk
    # boundary cannot decide K. Never condition a graft on a later random draw.
    chain = (
        can_1cb_mtp_samp
        and not has_j0_lookup
        and not want_sampled_tree
        and nat_eng.has_gpu_embed
        and 2 <= k_max <= 15
        and os.environ.get("LAMQ_QWEN4_MTP_CHAIN", "0") != "0"
    )
    if chain:
        if u_buf is None:
            u_buf = _UniformBuffer(next_key)
        gate = (
            _build_mtp_chain_gate_cfg(confidence_policy, eos_ids, k_max)
            if getattr(nat_eng, "has_mtp_chain_gate", False)
            else None
        )
        chunk = k_max if gate is not None else max(2, int(os.environ.get("LAMQ_QWEN4_MTP_CHAIN_BASE", k_base)))
        chain_end = 0
        chain_stopped = False
    for j in range(k_max):
        if chain:
            assert u_buf is not None
            if j == chain_end:
                if chain_stopped:
                    break
                n = min(chunk, k_max - j)
                chain_toks, chain_prs, chain_qcs, chain_ids, chain_q = nat_eng.mtp_chain_sample(
                    d_kv, tok_id=t_d, chain_len=n, u_vals=u_buf.peek_n(n),
                    row_off=(h_cur_io_row or 0) if j == 0 else 0,
                    h_wide_mx=h_cur if j == 0 and h_cur_io_row is None else None,
                    rope_delta=rope_delta, logits_mode=2,
                    temp=temp, top_p=top_p, top_k=top_k,
                    save_anchor_after_0=(j == 0),
                    fused_sync=fused_sync if j == 0 else None,
                    gate_cfg=gate,
                )
                # A certificate overflow yields a strict prefix, possibly empty.
                # Its unsampled successor is supplied by the target bonus row.
                chain_begin = j
                chain_end = j + len(chain_toks)
                chain_stopped = len(chain_toks) < n
                meta["steps_run"] += len(chain_toks)
                if chain_stopped and chain_end < k_base:
                    meta["early_exit"] = True
                if chain_end == j:
                    break
            ci = j - chain_begin
            u_buf.draw_one()
            tok_int, p1, qc = chain_toks[ci], chain_prs[ci], chain_qcs[ci]
            q_full_ids, q_row_prs = chain_ids[ci], chain_q[ci]
        elif can_1cb_mtp_samp:
            u_j = draw_u()
            if j == 0 and fused_sync is not None:
                fs_cache, fs_mode, fs_nkeep, fs_spos, fs_path, fs_utoks, fs_urows, fs_phu16, fs_phmx = fused_sync
                tok_int, p1, qc, q_full_ids, q_row_prs = nat_eng.mtp_sync_and_step_sample(
                    fs_cache, d_kv,
                    sync_mode=fs_mode, n_keep=fs_nkeep, target_start_pos=fs_spos,
                    path_nodes=fs_path, upd_tok_ids=fs_utoks, upd_h_rows=fs_urows,
                    prev_h_u16=fs_phu16, prev_h_mx=fs_phmx,
                    tok_id=t_d, row_off=(h_cur_io_row or 0), rope_delta=rope_delta,
                    logits_mode=2, temp=temp, top_p=top_p, top_k=top_k, u_val=u_j,
                )
            else:
                tok_int, p1, qc, q_full_ids, q_row_prs = nat_eng.mtp_step_sample(
                    t_d,
                    (None if h_cur_io_row is not None else h_cur) if j == 0 else None,
                    d_kv,
                    row_off=(h_cur_io_row or 0) if j == 0 else 0,
                    rope_delta=rope_delta,
                    logits_mode=2,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    u_val=u_j,
                )
            meta["steps_run"] += 1
            l1, l2, p2 = 0, 0, 0.0
            lg_np = None
        else:
            if j == 0 and fused_sync is not None:
                fs_cache, fs_mode, fs_nkeep, fs_spos, fs_path, fs_utoks, fs_urows, fs_phu16, fs_phmx = fused_sync
                lg_np, top2 = nat_eng.mtp_sync_and_step_fast(
                    fs_cache, d_kv,
                    sync_mode=fs_mode, n_keep=fs_nkeep, target_start_pos=fs_spos,
                    path_nodes=fs_path, upd_tok_ids=fs_utoks, upd_h_rows=fs_urows,
                    prev_h_u16=fs_phu16, prev_h_mx=fs_phmx,
                    tok_id=t_d, row_off=(h_cur_io_row or 0), rope_delta=rope_delta,
                    logits_mode=2, compute_top2=(not sampling),
                )
            elif j == 0:
                lg_np, top2 = nat_eng.mtp_step_fast(
                    t_d,
                    None if h_cur_io_row is not None else h_cur,
                    d_kv,
                    row_off=(h_cur_io_row or 0),
                    rope_delta=rope_delta,
                    logits_mode=2,
                    compute_top2=(not sampling),
                )
            else:
                lg_np, top2 = nat_eng.mtp_step_fast(
                    t_d, None, d_kv, row_off=0, rope_delta=rope_delta, logits_mode=2,
                    compute_top2=(not sampling),
                )
            meta["steps_run"] += 1
            out_v = int(lg_np.shape[1])
            if sampling:
                u_j = np.array([draw_u()], dtype=np.float32)
                tok_loc, prob_sel, q_cnt, q_ids_loc, q_prs = nat_eng.sample_io_logits(
                    1, out_v, temp=temp, top_p=top_p, top_k=top_k, u_arr=u_j,
                    inclusive_top_p=True, write_sparse_q=True,
                )
                l1 = int(tok_loc[0])
                p1 = float(prob_sel[0])
                l2, p2 = l1, 0.0
                tok_int = int(d_vids_np[l1])
                assert q_cnt is not None and q_ids_loc is not None and q_prs is not None
                qc = int(q_cnt[0])
                if qc <= 1024:
                    q_full_ids = d_vids_u32[q_ids_loc[0, :qc]]
                    q_row_prs = q_prs[0, :qc].copy()
                else:
                    # Rare >1024 flat distribution in draft vocab: build exact subset row on CPU
                    row_f = lg_np[0].astype(np.float64)
                    mx_r = float(row_f.max())
                    z_r = (row_f - mx_r) / float(temp)
                    if 0 < top_k < out_v:
                        ord_r = np.argsort(-z_r, kind="stable")[:top_k]
                        e_r = np.exp(z_r[ord_r])
                        pr_r = e_r / e_r.sum()
                        if 0.0 < top_p < 1.0:
                            prior = np.concatenate([[0.0], np.cumsum(pr_r[:-1])])
                            keep = prior <= top_p
                            keep[0] = True
                            pr_r = np.where(keep, pr_r, 0.0)
                            pr_r /= pr_r.sum()
                        q_full_ids = d_vids_u32[ord_r]
                        q_row_prs = pr_r.astype(np.float32)
                        qc = int(ord_r.size)
                    else:
                        e_r = np.exp(z_r)
                        pr_r = e_r / e_r.sum()
                        if 0.0 < top_p < 1.0:
                            ord_r = np.argsort(-z_r, kind="stable")
                            pr_ord = pr_r[ord_r]
                            prior = np.concatenate([[0.0], np.cumsum(pr_ord[:-1])])
                            keep = prior <= top_p
                            keep[0] = True
                            n_k = int(keep.sum())
                            pr_k = pr_ord[:n_k]
                            pr_k = pr_k / pr_k.sum()
                            q_full_ids = d_vids_u32[ord_r[:n_k]]
                            q_row_prs = pr_k.astype(np.float32)
                            qc = n_k
                        else:
                            q_full_ids = d_vids_u32
                            q_row_prs = pr_r.astype(np.float32)
                            qc = out_v
            else:
                l1, p1, l2, p2 = top2
                tok_int = int(d_vids_np[l1])
        if j == 0 and want_tree:
            step0_top2 = (int(d_vids_np[l2]), float(p2))

        if j == 0 and (valid_lookup or (short_cand is not None and short_local_idx is not None)):
            chosen_span: list[int] | None = None
            if lg_np is None:
                # Zero-fallback 1-CB sampled lookup check over sparse top-K (`qc <= 64`, < 1 us!).
                q0_prob_rank: dict[int, tuple[float, int]] = {}
                for iq in range(qc):
                    tid_q = int(q_full_ids[iq])
                    if tid_q not in q0_prob_rank:
                        q0_prob_rank[tid_q] = (float(q_row_prs[iq]), iq)
                if valid_lookup:
                    best_score = -1.0
                    best_item: tuple[int, int, list[int]] | None = None
                    best_hedge_score = -1.0
                    best_hedge_item: tuple[int, int, list[int]] | None = None
                    for mlen, ep, span, p_th, _ in valid_lookup:
                        hit = q0_prob_rank.get(int(span[0]))
                        if hit is None:
                            continue
                        pr, _rk = hit
                        passes_direct = (
                            (pr >= max(p_th, 0.65)) if (want_sampled_tree and mlen >= 6) else (pr >= p_th)
                        )
                        if passes_direct and pr > best_score:
                            best_score = pr
                            best_item = (mlen, ep, span)
                        elif (
                            want_sampled_tree
                            and mlen >= 6
                            and int(span[0]) != tok_int
                            and pr >= 0.15
                            and pr > best_hedge_score
                        ):
                            best_hedge_score = pr
                            best_hedge_item = (mlen, ep, span)
                    if best_item is not None:
                        meta["chosen_mlen"], meta["chosen_ep"], chosen_span = best_item
                    elif best_hedge_item is not None:
                        hedge_cand = best_hedge_item
                elif short_cand is not None and short_local_idx is not None:
                    hit = q0_prob_rank.get(int(short_cand[0]))
                    if hit is not None and hit[1] < 3 and hit[0] >= short_gate_prob:
                        chosen_span = list(short_cand)
            else:
                row = lg_np[0]
                inv_t_g = (1.0 / float(temp)) if sampling else 1.0
                if valid_lookup:
                    scaled_row = row.astype(np.float64) * inv_t_g if inv_t_g != 1.0 else row.astype(np.float64)
                    m_val = float(scaled_row.max()) if sampling else float(scaled_row[l1])
                    c_vals = [float(scaled_row[item[4]]) for item in valid_lookup]
                    lse = m_val + float(np.log(np.sum(np.exp(scaled_row - m_val))))
                    best_score = -1.0
                    best_item = None
                    best_hedge_score = -1.0
                    best_hedge_item = None
                    for b_idx, (mlen, ep, span, p_th, _) in enumerate(valid_lookup):
                        cv = c_vals[b_idx]
                        pr = float(np.exp(cv - lse))
                        rk = int(np.sum(scaled_row > cv))
                        if sampling:
                            passes_direct = pr >= p_th
                        else:
                            passes_direct = (rk == 0) or (
                                rk < 3 and pr >= p_th and (not want_tree or pr >= 0.65)
                            )
                        if passes_direct and pr > best_score:
                            best_score = pr
                            best_item = (mlen, ep, span)
                        elif (
                            want_tree
                            and int(span[0]) != tok_int
                            and ((rk < 3 and pr >= p_th) or (pr >= 0.16 and p1 < 0.82))
                            and pr > best_hedge_score
                        ):
                            best_hedge_score = pr
                            best_hedge_item = (mlen, ep, span)
                    if best_item is not None:
                        meta["chosen_mlen"], meta["chosen_ep"], chosen_span = best_item
                    elif best_hedge_item is not None:
                        hedge_cand = best_hedge_item
                elif short_cand is not None and short_local_idx is not None:
                    scaled_row = row.astype(np.float64) * inv_t_g if inv_t_g != 1.0 else row.astype(np.float64)
                    cv = float(scaled_row[short_local_idx])
                    rk = int(np.sum(scaled_row > cv))
                    if rk == 0 and not sampling:
                        ok = True
                    elif rk < 3:
                        m_val = float(scaled_row.max()) if sampling else float(scaled_row[l1])
                        lse = m_val + float(np.log(np.sum(np.exp(scaled_row - m_val))))
                        ok = float(np.exp(cv - lse)) >= short_gate_prob
                    else:
                        ok = False
                    if ok:
                        chosen_span = list(short_cand)
            if chosen_span is not None:
                meta["short_accepted"] = True
                if ple_pref is not None and ple_cur_ctx is not None:
                    ple_pref.submit_span(ple_cur_ctx, list(chosen_span))
                return list(chosen_span), None, [], [], None, meta
            if hedge_cand is None:
                meta["short_rejected"] = True
            else:
                if sampling:
                    h_tree_cap = (
                        8
                        if model.is_split
                        else min(16, max(4, int(os.environ.get("LAMQ_QWEN4_STREE_MAX_N", "12"))))
                    )
                    k_max = min(k_max, max(2, h_tree_cap - 1 - min(len(hedge_cand[2]), 7)))
                else:
                    k_max = min(k_max, 3)
                if ple_pref is not None and ple_cur_ctx is not None:
                    h_cap = min(len(hedge_cand[2]), 7 if sampling else 5, remaining)
                    ple_pref.submit_span(ple_cur_ctx, list(hedge_cand[2][:h_cap]))

        if j == 0 and want_tree and step0_top2 is not None and ple_pref is not None and ple_cur_ctx is not None:
            tok2_p, p2_p = step0_top2
            tau_sib_p = (
                float(os.environ.get("LAMQ_QWEN4_TAU_SIB", "0.24"))
                if not model.is_split
                else (
                    confidence_policy.tau_sibling()
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                    else 0.28
                )
            )
            if tok2_p != tok_int and p2_p >= tau_sib_p:
                ple_pref.submit(ple_cur_ctx, tok2_p)

        if j == 0 and not chain and (k_max > 1 or want_sampled_tree):
            d_kv.mark_anchor()
            d_anchor_pos = int(d_kv.seen_tokens)
        t_d = tok_int
        draft_ids.append(t_d)
        if ple_pref is not None and ple_cur_ctx is not None:
            ple_chain_ctxs.append(ple_cur_ctx)
            ple_cur_ctx = ple_pref.submit(ple_cur_ctx, t_d)
        if sampling:
            nat_q_sel.append(p1)
            nat_q_rows.append((qc, q_full_ids, q_row_prs))
        if eos_ids is not None and t_d in eos_ids:
            break
        step_done = j + 1
        if sampling:
            q_top1 = float(q_row_prs[0]) if qc > 0 else float(p1)
            use_cal_samp = isinstance(confidence_policy, DinkelbachStoppingPolicy) and confidence_policy.sampling_mode
            if isinstance(confidence_policy, _SampledMTPPolicy):
                step_acc_val = confidence_policy.step_accept(p1, j)
            else:
                step_acc_val = calibrated_sampling_step_accept(p1) if use_cal_samp else q_top1
            step_conf_val = step_acc_val
            cum_conf_val *= step_acc_val
        else:
            q_top1 = float(p1)
            step_conf_val = float(p1)
            cum_conf_val *= float(p1)
        if step_done == 1 and hedge_cand is None and ((not sampling) or q_top1 >= samp_graft_p0):
            grafted = _try_graft_nat(t_d, q_top1)
            if grafted is not None:
                if sampling:
                    meta["native_q"] = _build_sampled_graft_native_q(p1, (qc, q_full_ids, q_row_prs), grafted)
                if ple_pref is not None and ple_cur_ctx is not None and len(grafted) > 1:
                    ple_pref.submit_span(ple_cur_ctx, grafted[1:])
                return grafted, None, [], [], None, meta

        # Hybrid Linear-DINK + Generalized Mid-Chain / Multi-Level Surgical WOR Tree:
        # Confident linear steps run with zero tree overhead. When step j (0 <= j <= max_fork_j)
        # is uncertain (depending ONLY on reach_parent, q_j, and d_j BEFORE drawing d_{j,2} ->
        # 100% SpecInfer Theorem 1 exact!), fork into batched WOR branches (`B=2..4`, 1.19-1.38 ms/CB!).
        if want_sampled_tree and hedge_cand is None and d_anchor_pos is not None and qc >= 2:
            tree_n_hard_cap = 8 if model.is_split else 16
            max_fork_j = int(os.environ.get("LAMQ_QWEN4_STREE_MAX_FORK_J", "3"))
            max_nodes = min(tree_n_hard_cap, int(os.environ.get("LAMQ_QWEN4_STREE_MAX_N", "12")), 1 + remaining)
            n_cur_nodes = j + 2
            if j <= max_fork_j and n_cur_nodes < max_nodes:
                rem_j = 1.0 - float(p1)
                max_other_q = float(q_row_prs[1]) if int(q_full_ids[0]) == t_d else float(q_row_prs[0])
                reach_parent = (cum_conf_val / max(step_acc_val, 1e-6)) if j > 0 else 1.0
                if j == 0:
                    tau_rem = float(os.environ.get("LAMQ_QWEN4_STREE_REM0", "0.30"))
                    tau_sib = float(os.environ.get("LAMQ_QWEN4_STREE_SIB2", "0.13"))
                    should_fork = rem_j >= tau_rem and max_other_q >= tau_sib
                else:
                    tau_rem = float(os.environ.get("LAMQ_QWEN4_STREE_MID_REM", "0.34"))
                    tau_sib = float(os.environ.get("LAMQ_QWEN4_STREE_MID_SIB", "0.15"))
                    tau_ev = float(os.environ.get("LAMQ_QWEN4_STREE_MID_EV", "0.22"))
                    should_fork = rem_j >= tau_rem and max_other_q >= tau_sib and (reach_parent * rem_j) >= tau_ev

                if should_fork:
                    tau_rem3 = float(os.environ.get("LAMQ_QWEN4_STREE_REM3", "0.40"))
                    tau_rem3_ev = float(os.environ.get("LAMQ_QWEN4_STREE_REM3_EV", "0.28"))
                    max_cbs = int(os.environ.get("LAMQ_QWEN4_STREE_MAX_CBS", "9"))
                    max_b = min(4, max(1, int(os.environ.get("LAMQ_QWEN4_STREE_MAX_B", "3"))))
                    allow_inner = os.environ.get("LAMQ_QWEN4_STREE_INNER", "1") != "0"
                    tau_inner_rem = float(os.environ.get("LAMQ_QWEN4_STREE_INNER_REM", "0.36"))
                    tau_inner_sib = float(os.environ.get("LAMQ_QWEN4_STREE_INNER_SIB", "0.16"))
                    tau_inner_ev = float(os.environ.get("LAMQ_QWEN4_STREE_INNER_EV", "0.22"))
                    dink_p = confidence_policy if isinstance(confidence_policy, DinkelbachStoppingPolicy) else None
                    exp_step_p = dink_p._ema_step_acc if dink_p is not None else 0.76
                    tau_exp_scale = float(os.environ.get("LAMQ_QWEN4_STREE_TAU_SCALE", "0.75"))

                    prefix_q: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
                    prefix_child_order: dict[tuple[int, ...], list[int]] = {}
                    all_prefixes: list[tuple[int, ...]] = []
                    for u_i in range(j):
                        pfx_u = tuple(draft_ids[:u_i])
                        _, qid_u, qpr_u = nat_q_rows[u_i]
                        prefix_q[pfx_u] = (qid_u, qpr_u)
                        prefix_child_order[pfx_u] = [draft_ids[u_i]]
                        all_prefixes.append(pfx_u + (draft_ids[u_i],))
                    stem = tuple(draft_ids[:j])
                    prefix_q[stem] = (q_full_ids, q_row_prs)
                    prefix_child_order[stem] = [t_d]
                    all_prefixes.append(stem + (t_d,))

                    h_fork_u16 = nat_eng._io_wide_u16[0].copy()
                    tree_base_pos = int(d_kv.seen_tokens)
                    pctx_parent = (
                        ple_chain_ctxs[j]
                        if (ple_pref is not None and j < len(ple_chain_ctxs))
                        else ple_ctx_after_anchor
                    )
                    r1 = reach_parent * step_acc_val
                    frontier: list[tuple[tuple[int, ...], int, int, int, float, np.ndarray, np.ndarray | None]] = [
                        (stem + (t_d,), t_d, 0, 0, r1, h_fork_u16, ple_cur_ctx),
                    ]
                    n_nodes = n_cur_nodes

                    res2 = _draw_without_repl_sparse(q_full_ids, q_row_prs, {t_d}, draw_u)
                    if res2 is not None and n_nodes < max_nodes:
                        d2, p2_o = res2
                        prefix_child_order[stem].append(d2)
                        all_prefixes.append(stem + (d2,))
                        n_nodes += 1
                        pctx2 = (
                            ple_pref.submit(pctx_parent, d2)
                            if (ple_pref is not None and pctx_parent is not None)
                            else None
                        )
                        r2 = reach_parent * max(0.0, 1.0 - step_acc_val) * min(0.95, float(p2_o) / max(rem_j, 1e-6)) * 0.88
                        frontier.append((stem + (d2,), d2, 0, 0, r2, h_fork_u16, pctx2))
                        rem_j_2 = rem_j - float(p2_o)
                        if (
                            tau_rem3 > 0.0
                            and rem_j_2 >= tau_rem3
                            and (reach_parent * rem_j_2) >= tau_rem3_ev
                            and qc >= 3
                            and n_nodes < max_nodes
                        ):
                            res3 = _draw_without_repl_sparse(q_full_ids, q_row_prs, {t_d, d2}, draw_u)
                            if res3 is not None:
                                d3, p3_o = res3
                                prefix_child_order[stem].append(d3)
                                all_prefixes.append(stem + (d3,))
                                n_nodes += 1
                                pctx3 = (
                                    ple_pref.submit(pctx_parent, d3)
                                    if (ple_pref is not None and pctx_parent is not None)
                                    else None
                                )
                                r3 = max(0.0, reach_parent - r1 - r2) * min(0.92, float(p3_o) / max(rem_j_2, 1e-6)) * 0.82
                                frontier.append((stem + (d3,), d3, 0, 0, r3, h_fork_u16, pctx3))

                    kv_written = 0
                    while frontier and n_nodes < max_nodes and meta["steps_run"] < max_cbs:
                        tau_cur = (dink_p.tau_chain(min(6, n_nodes - 1)) if dink_p is not None else 0.36) * tau_exp_scale
                        elig = [
                            f for f in frontier
                            if len(f[0]) < remaining
                            and (eos_ids is None or f[1] not in eos_ids)
                            and (f[4] * exp_step_p) >= tau_cur
                        ]
                        if not elig:
                            break
                        elig.sort(key=lambda item: item[4], reverse=True)
                        b_cap = min(len(elig), max_b, max_nodes - n_nodes, tree_n_hard_cap - kv_written)
                        if b_cap <= 0:
                            break
                        batch = elig[:b_cap]
                        leftover = elig[b_cap:]
                        b_toks = [item[1] for item in batch]
                        b_depths = [item[3] for item in batch]
                        b_ancs = [item[2] | (1 << (kv_written + bi)) for bi, item in enumerate(batch)]
                        b_h = np.stack([item[5] for item in batch], axis=0)
                        b_u = [draw_u() for _ in range(b_cap)]
                        out_toks, out_prs, out_qcs, out_qids, out_qprs, out_h = nat_eng.mtp_step_tree_batch_sample(
                            b_toks, b_h, d_kv,
                            tree_base_pos=tree_base_pos,
                            tree_n_prev=kv_written,
                            depths=b_depths,
                            anc_masks=b_ancs,
                            rope_delta=rope_delta,
                            logits_mode=2,
                            temp=temp, top_p=top_p, top_k=top_k,
                            u_vals=b_u,
                        )
                        kv_written += b_cap
                        meta["steps_run"] += 1

                        next_frontier: list[tuple[tuple[int, ...], int, int, int, float, np.ndarray, np.ndarray | None]] = list(leftover)
                        for bi, item in enumerate(batch):
                            pfx_p, _, _, dep_p, reach_p, _, pctx_p = item
                            c1_t = out_toks[bi]
                            c1_p = out_prs[bi]
                            qc_b = out_qcs[bi]
                            qids_b = out_qids[bi, :qc_b].copy()
                            qprs_b = out_qprs[bi, :qc_b].copy()
                            prefix_q[pfx_p] = (qids_b, qprs_b)
                            prefix_child_order[pfx_p] = [c1_t]
                            c1_pfx = pfx_p + (c1_t,)
                            all_prefixes.append(c1_pfx)
                            n_nodes += 1
                            c1_pctx = (
                                ple_pref.submit(pctx_p, c1_t)
                                if (ple_pref is not None and pctx_p is not None)
                                else None
                            )
                            c1_acc = calibrated_sampling_step_accept(c1_p)
                            c1_reach = reach_p * c1_acc
                            next_frontier.append((c1_pfx, c1_t, b_ancs[bi], dep_p + 1, c1_reach, out_h[bi], c1_pctx))

                            if allow_inner and qc_b >= 2 and (n_nodes + (len(batch) - 1 - bi)) < max_nodes:
                                rem_b = 1.0 - float(c1_p)
                                max_other_b = float(qprs_b[1]) if int(qids_b[0]) == c1_t else float(qprs_b[0])
                                if rem_b >= tau_inner_rem and max_other_b >= tau_inner_sib and (reach_p * rem_b) >= tau_inner_ev:
                                    res_i2 = _draw_without_repl_sparse(qids_b, qprs_b, {c1_t}, draw_u)
                                    if res_i2 is not None:
                                        c2_t, c2_po = res_i2
                                        prefix_child_order[pfx_p].append(c2_t)
                                        c2_pfx = pfx_p + (c2_t,)
                                        all_prefixes.append(c2_pfx)
                                        n_nodes += 1
                                        c2_pctx = (
                                            ple_pref.submit(pctx_p, c2_t)
                                            if (ple_pref is not None and pctx_p is not None)
                                            else None
                                        )
                                        c2_reach = reach_p * max(0.0, 1.0 - c1_acc) * min(0.95, float(c2_po) / max(rem_b, 1e-6)) * 0.85
                                        next_frontier.append((c2_pfx, c2_t, b_ancs[bi], dep_p + 1, c2_reach, out_h[bi], c2_pctx))
                        frontier = next_frontier

                    branches_s = [list(pfx) for pfx in all_prefixes if pfx not in prefix_child_order]
                    if len(branches_s) > 1:
                        tree = build_dfs_tree(next_id, branches_s)
                        if tree.size <= tree_n_hard_cap and tree.max_stack <= 4:
                            node_pfx: list[tuple[int, ...]] = [()] * tree.size
                            for u in range(1, tree.size):
                                node_pfx[u] = node_pfx[tree.parents[u]] + (int(tree.tokens[u]),)
                            q_by_node: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                            ch_order_by_node: dict[int, list[int]] = {}
                            for u in range(tree.size):
                                if tree.children[u]:
                                    pfx_u = node_pfx[u]
                                    tok_to_c = {int(tree.tokens[c]): int(c) for c in tree.children[u]}
                                    ch_order_by_node[u] = [tok_to_c[t_c] for t_c in prefix_child_order[pfx_u] if t_c in tok_to_c]
                                    if pfx_u in prefix_q:
                                        q_by_node[u] = prefix_q[pfx_u]
                            meta["spec_tree"] = tree
                            meta["tree_kind"] = "sampled_fork"
                            meta["tree_q_by_node"] = q_by_node
                            meta["tree_child_order"] = ch_order_by_node
                            return list(tree.tokens[1:]), None, [], [], None, meta
                    if kv_written > 0:
                        d_kv.restore_to_anchor()
                        break

        if confidence_policy is not None:
            if not confidence_policy.should_continue_step(step_done, step_conf_val, cum_conf_val, remaining):
                if step_done < k_base:
                    meta["early_exit"] = True
                elif step_done > k_base:
                    meta["extended"] = True
                break
        elif step_done >= k_base:
            break
    else:
        if len(draft_ids) > k_base:
            meta["extended"] = True

    if sampling and nat_q_rows:
        k_act = len(nat_q_rows)
        q_stride = max(1, max(r[0] for r in nat_q_rows))
        q_cnt_arr = np.empty(k_act, dtype=np.uint32)
        q_ids_2d = np.zeros((k_act, q_stride), dtype=np.uint32)
        q_prs_2d = np.zeros((k_act, q_stride), dtype=np.float32)
        for idx_q, (qc_i, qid_i, qpr_i) in enumerate(nat_q_rows):
            q_cnt_arr[idx_q] = qc_i
            q_ids_2d[idx_q, :qc_i] = qid_i
            q_prs_2d[idx_q, :qc_i] = qpr_i
        meta["native_q"] = (
            np.array(nat_q_sel, dtype=np.float32),
            q_cnt_arr,
            q_stride,
            q_ids_2d,
            q_prs_2d,
        )

    if (want_tree and (hedge_cand is not None or step0_top2 is not None)) or (want_sampled_tree and hedge_cand is not None):
        built = _try_build_tree_nat(draft_ids)
        if built is not None:
            return built, None, [], [], None, meta
    return draft_ids, None, [], [], None, meta


def _draft_block(
    model,
    drafter,
    d_kv,
    next_id,
    h_cur,
    k_d,
    *,
    remaining: int,
    wide: bool,
    sampling: bool,
    use_sparse_samp: bool,
    use_subset_samp: bool,
    temp: float,
    top_p: float,
    top_k: int,
    next_key: Callable[[], mx.array | None],
    confidence_policy: DraftConfidencePolicy | DinkelbachStoppingPolicy | None = None,
    short_cand: list[int] | None = None,
    short_gate_prob: float = 0.25,
    lookup_cands: list[tuple[int, int, list[int], float]] | None = None,
    lookup_obj: PromptLookup | None = None,
    graft_limit: int = 0,
    eos_ids: set[int] | None = None,
    allow_tree: bool = False,
    h_cur_io_row: int | None = None,
    ple_pref: _PLEPrefetcher | None = None,
    ple_ctx_after_anchor: np.ndarray | None = None,
    u_buf: _UniformBuffer | None = None,
    fused_sync: tuple[Any, int, int, int, list[int] | None, list[int], list[int], np.ndarray | None, mx.array | None] | None = None,
    prompt_tail_tracker: _PromptTailCandTracker | None = None,
):
    """Run learned MTP drafting with multi-branch lookup gating, Mid-Tree SA-IS grafting, Dinkelbach stopping, and compact trees."""
    if (
        wide
        and ((not sampling) or (2.0**-126 <= temp <= 2.0**126))
        and model.lm_head.can_draft_vocab
        and model.lm_head._draft_cfg is not None
        and getattr(d_kv, "live_kv_mode", "off") == "off"
        and getattr(d_kv, "_streaming", False)
        and hasattr(drafter, "_get_native_engine")
    ):
        nat_eng = drafter._get_native_engine()
        if nat_eng is not None:
            return _draft_block_native_mtp(
                model, drafter, nat_eng, d_kv, int(next_id), h_cur, h_cur_io_row, k_d,
                remaining=remaining, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
                next_key=next_key, u_buf=u_buf, confidence_policy=confidence_policy,
                short_cand=short_cand, short_gate_prob=short_gate_prob,
                lookup_cands=lookup_cands, lookup_obj=lookup_obj,
                graft_limit=graft_limit, eos_ids=eos_ids, allow_tree=allow_tree,
                ple_pref=ple_pref, ple_ctx_after_anchor=ple_ctx_after_anchor,
                fused_sync=fused_sync, prompt_tail_tracker=prompt_tail_tracker,
            )
    draft_ids: list[int] = []
    draft_probs: list[mx.array] = []
    draft_q_idxs: list[mx.array] = []
    draft_embs: list[mx.array] = []
    draft_vids: mx.array | None = None
    use_draft_vocab = model.lm_head.can_draft_vocab and (not sampling or use_sparse_samp or use_subset_samp)
    h_d = h_cur
    gpu_embed = model.embed._gpu_dense is not None
    draft_cache = model.get_draft_embed_cache() if (not gpu_embed and use_draft_vocab) else None
    is_dinkelbach = isinstance(confidence_policy, DinkelbachStoppingPolicy)
    want_tree = bool(allow_tree and wide and (not sampling) and remaining >= 2)
    # Materialize large (>=32K) or E8 drafter KV caches between draft steps so MLX donates
    # in-place instead of copy-on-writing across chained steps.
    sync_dkv = wide and (getattr(d_kv, "cap", 0) >= 32768 or getattr(d_kv, "live_kv_mode", "off") == "e8")
    # Per-step sync unlocks Dinkelbach early exit (K=1..2), Mid-Tree SA-IS grafting, compact
    # tree forks, and step-by-step extension.
    force_chained = os.environ.get("LAMQ_QWEN4_DINKELBACH_CHAINED", "0") == "1"
    per_step_sync = (
        sync_dkv
        or want_tree
        or (is_dinkelbach and not force_chained)
        or (not gpu_embed and draft_cache is None)
    )
    if sync_dkv:
        pending_d = [a for a in d_kv.pending_arrays() if a is not None]
        if pending_d:
            mx.eval(*pending_d)

    k_base = min(k_d, remaining)
    k_max = min(confidence_policy.max_steps, remaining) if confidence_policy is not None else k_base
    need_conf = (confidence_policy is not None) or (graft_limit > 0 and not sampling) or want_tree
    step0_top2: tuple[int, float] | None = None
    hedge_cand: tuple[int, int, list[int]] | None = None
    meta: dict[str, Any] = {
        "short_accepted": False,
        "short_rejected": False,
        "graft_accepted": False,
        "chosen_ep": 0,
        "chosen_mlen": 0,
        "extended": False,
        "early_exit": False,
        "steps_run": 0,
        "spec_tree": None,
        "tree_kind": None,
        "hedge_lookup_branch": None,
    }

    # Resolve multi-branch or legacy short-suffix candidates against active draft vocabulary before step 0.
    id_map = _draft_vocab_id_map(model, draft_cache) if use_draft_vocab else None
    valid_lookup: list[tuple[int, int, list[int], float, int]] = []
    if lookup_cands:
        for mlen, ep, span, p_th in lookup_cands:
            if not span:
                continue
            if use_draft_vocab:
                lidx = id_map.get(span[0]) if id_map is not None else None
                if lidx is not None:
                    valid_lookup.append((mlen, ep, span, p_th, lidx))
            else:
                valid_lookup.append((mlen, ep, span, p_th, int(span[0])))
        if not valid_lookup:
            meta["short_rejected"] = True

    short_local_idx: int | None = None
    if not valid_lookup and short_cand:
        if use_draft_vocab:
            short_local_idx = id_map.get(short_cand[0]) if id_map is not None else None
            if short_local_idx is None:
                meta["short_rejected"] = True
                short_cand = None
        else:
            short_local_idx = int(short_cand[0])

    t_d = next_id
    draft_tok_mxs: list[mx.array] = []
    draft_conf_mxs: list[mx.array] = []
    t_d_mx: mx.array | None = None
    draft_emb_table: mx.array | None = None
    emb_next: mx.array | None = None
    if gpu_embed:
        t_d_mx = mx.array([[next_id]], dtype=mx.int32)
    elif draft_cache is not None:
        draft_emb_table, draft_id_map = draft_cache
        idx0 = draft_id_map.get(next_id)
        emb_next = (
            draft_emb_table[idx0].reshape(1, 1, -1)
            if idx0 is not None
            else model.embed.lookup_np(np.array([[next_id]], dtype=np.int64))
        )

    def _next_emb() -> mx.array:
        if gpu_embed:
            assert t_d_mx is not None
            return model.embed.lookup_gpu(t_d_mx)
        if draft_cache is not None:
            assert emb_next is not None
            return emb_next
        return model.embed.lookup_np(np.array([[t_d]], dtype=np.int64))

    def _embed_span(toks: list[int]) -> mx.array:
        if gpu_embed:
            return model.embed.lookup_gpu(mx.array([toks], dtype=mx.int32))
        return model.embed.lookup_np(np.array([toks], dtype=np.int64))

    def _try_graft(tok0_int: int, p0: float, emb_tok0: mx.array) -> tuple[list[int], mx.array] | None:
        if (
            sampling
            or lookup_obj is None
            or graft_limit <= 0
            or remaining < 2
            or p0 < 0.55
            or (eos_ids is not None and tok0_int in eos_ids)
        ):
            return None
        g_lim = min(graft_limit, remaining - 1)
        g_len, g_ep, g_span = lookup_obj.propose_graft(tok0_int, g_lim, min_len=5)
        if g_len < 5 or not g_span:
            return None
        if eos_ids is not None:
            for idx_e, gt in enumerate(g_span):
                if gt in eos_ids:
                    g_span = g_span[: idx_e + 1]
                    break
        meta["graft_accepted"] = True
        meta["chosen_ep"] = g_ep
        meta["chosen_mlen"] = g_len
        verify_embs = mx.concatenate([*draft_embs, emb_tok0, _embed_span(g_span)], axis=1)
        return [tok0_int, *g_span], verify_embs

    def _try_build_tree(
        cur_draft_ids: list[int],
        cur_embs: list[mx.array],
        last_emb: mx.array,
    ) -> tuple[list[int], mx.array] | None:
        """Build Pattern 1 (2-branch Lookup-MTP Hedge Tree) or Pattern 2 (Depth-1 Sibling Fork)."""
        if not cur_draft_ids:
            return None
        if hedge_cand is not None:
            h_mlen, h_ep, h_span = hedge_cand
            lu_cap = min(len(h_span), max(1, 7 - 1 - len(cur_draft_ids)), remaining)
            lu_br = h_span[:lu_cap]
            if lu_br and lu_br[0] != cur_draft_ids[0]:
                tree = build_dfs_tree(next_id, [cur_draft_ids, lu_br])
                meta["spec_tree"] = tree
                meta["tree_kind"] = "hedge"
                meta["chosen_mlen"] = h_mlen
                meta["chosen_ep"] = h_ep
                meta["hedge_lookup_branch"] = lu_br
                return list(tree.tokens[1:]), _embed_span(list(tree.tokens))
        if want_tree and step0_top2 is not None and len(cur_draft_ids) + 2 <= 8:
            tok2, p2 = step0_top2
            tau_sib = (
                float(os.environ.get("LAMQ_QWEN4_TAU_SIB", "0.24"))
                if not model.is_split
                else (
                    confidence_policy.tau_sibling()
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                    else 0.28
                )
            )
            if tok2 != cur_draft_ids[0] and p2 >= tau_sib:
                tree = build_dfs_tree(next_id, [cur_draft_ids, [tok2]])
                emb_tok2 = _embed_span([tok2])
                verify_embs = mx.concatenate([*cur_embs, last_emb, emb_tok2], axis=1)
                meta["spec_tree"] = tree
                meta["tree_kind"] = "fork"
                return list(tree.tokens[1:]), verify_embs
        return None

    start_j = 0
    cum_conf_val = 1.0

    # Optional Universal MTP-1 Gate (multi-branch SA-IS or single short_cand): evaluates step 0 once.
    if valid_lookup or (short_cand is not None and short_local_idx is not None):
        emb0 = _next_emb()
        cand_lidxs = [item[4] for item in valid_lookup] if valid_lookup else None
        t2_box: list[tuple[mx.array, mx.array]] = []
        tok_d, local_d, h_d, d_vids, conf_d, gate_info = _draft_one_step(
            model, drafter, d_kv, emb0, h_d,
            wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
            use_subset_samp=use_subset_samp, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
            next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
            need_conf=need_conf, short_cand_local_idx=short_local_idx, short_gate_prob=short_gate_prob,
            lookup_cand_local_idxs=cand_lidxs,
            top2_out=(t2_box if want_tree else None),
        )
        meta["steps_run"] += 1
        assert gate_info is not None
        to_eval: list[mx.array] = [gate_info, tok_d, h_d]
        if conf_d is not None:
            to_eval.append(conf_d)
        if t2_box:
            to_eval.extend([t2_box[0][0], t2_box[0][1]])
        if draft_cache is not None:
            assert local_d is not None and draft_emb_table is not None
            emb_next = draft_emb_table[local_d].reshape(1, 1, -1)
            to_eval.append(emb_next)
        if sync_dkv:
            to_eval.extend(a for a in d_kv.pending_arrays() if a is not None)
        mx.eval(*to_eval)
        tok0_int_val = int(tok_d.item())
        p0_raw = float(conf_d.item()) if conf_d is not None else 1.0
        if t2_box:
            step0_top2 = (int(t2_box[0][0].item()), float(t2_box[0][1].item()))

        chosen_span: list[int] | None = None
        if valid_lookup:
            gi_np = np.asarray(gate_info, dtype=np.float32)
            best_score = -1.0
            best_item: tuple[int, int, list[int]] | None = None
            best_hedge_score = -1.0
            best_hedge_item: tuple[int, int, list[int]] | None = None
            for b_idx, (mlen, ep, span, p_th, _) in enumerate(valid_lookup):
                pr = float(gi_np[b_idx, 0])
                rk = int(gi_np[b_idx, 1])
                if sampling:
                    passes_direct = pr >= p_th
                else:
                    passes_direct = (rk == 0) or (
                        rk < 3 and pr >= p_th and (not want_tree or pr >= 0.65)
                    )
                if passes_direct and pr > best_score:
                    best_score = pr
                    best_item = (mlen, ep, span)
                elif (
                    want_tree
                    and int(span[0]) != tok0_int_val
                    and ((rk < 3 and pr >= p_th) or (pr >= 0.16 and p0_raw < 0.82))
                    and pr > best_hedge_score
                ):
                    best_hedge_score = pr
                    best_hedge_item = (mlen, ep, span)
            if best_item is not None:
                meta["chosen_mlen"], meta["chosen_ep"], chosen_span = best_item
            elif best_hedge_item is not None:
                hedge_cand = best_hedge_item
        elif bool(gate_info.item()):
            chosen_span = list(short_cand) if short_cand is not None else None

        if chosen_span is not None:
            meta["short_accepted"] = True
            verify_embs = mx.concatenate([emb0, _embed_span(chosen_span)], axis=1)
            return list(chosen_span), verify_embs, [], [], None, meta

        # Gate rejected (or deferred into hedge tree): reuse step 0's output with zero wasted MTP compute.
        if hedge_cand is None:
            meta["short_rejected"] = True
        draft_embs.append(emb0)
        if d_vids is not None:
            draft_vids = d_vids
        if wide and k_max > 1:
            d_kv.mark_anchor()
        if per_step_sync:
            t_d = tok0_int_val
            draft_ids.append(t_d)
            if gpu_embed:
                t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
            if eos_ids is not None and t_d in eos_ids:
                emb_last = _next_emb()
                verify_embs = mx.concatenate([*draft_embs, emb_last], axis=1)
                return draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, meta
            p0 = p0_raw
            cum_conf_val = p0
            emb_tok0 = _next_emb()
            if hedge_cand is None:
                grafted = _try_graft(t_d, p0, emb_tok0)
                if grafted is not None:
                    return grafted[0], grafted[1], draft_q_idxs, draft_probs, draft_vids, meta
            else:
                k_max = min(k_max, 3)
            if confidence_policy is not None and conf_d is not None:
                if not confidence_policy.should_continue_step(1, p0, cum_conf_val, remaining):
                    meta["early_exit"] = 1 < k_base
                    built_t = _try_build_tree(draft_ids, draft_embs, emb_tok0)
                    if built_t is not None:
                        return built_t[0], built_t[1], [], [], None, meta
                    verify_embs = mx.concatenate([*draft_embs, emb_tok0], axis=1)
                    return draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, meta
            if k_base == 1 and confidence_policy is None and hedge_cand is None:
                built_t = _try_build_tree(draft_ids, draft_embs, emb_tok0)
                if built_t is not None:
                    return built_t[0], built_t[1], [], [], None, meta
                verify_embs = mx.concatenate([*draft_embs, emb_tok0], axis=1)
                return draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, meta
        else:
            draft_tok_mxs.append(tok_d)
            if conf_d is not None:
                draft_conf_mxs.append(conf_d)
            if gpu_embed:
                t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
        start_j = 1

    if not per_step_sync:
        # Stage 1 (chained static policy): chain base k_base steps with ZERO per-step host syncs.
        for j in range(start_j, k_base):
            emb_d = _next_emb()
            draft_embs.append(emb_d)
            tok_d, local_d, h_d, d_vids, conf_d, _ = _draft_one_step(
                model, drafter, d_kv, emb_d, h_d,
                wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
                use_subset_samp=use_subset_samp, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
                next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
                need_conf=need_conf,
            )
            meta["steps_run"] += 1
            if d_vids is not None:
                draft_vids = d_vids
            if wide and j == 0 and k_max > 1:
                d_kv.mark_anchor()
            draft_tok_mxs.append(tok_d)
            if conf_d is not None:
                draft_conf_mxs.append(conf_d)
            if gpu_embed:
                t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
            else:
                assert local_d is not None and draft_emb_table is not None
                emb_next = draft_emb_table[local_d].reshape(1, 1, -1)

        emb_last = _next_emb()
        verify_embs = mx.concatenate([*draft_embs, emb_last], axis=1)
        draft_stack = mx.stack(draft_tok_mxs)

        extra = 0
        if confidence_policy is not None and k_max > k_base and draft_conf_mxs:
            cum_conf_mx = draft_conf_mxs[0]
            for c_mx in draft_conf_mxs[1:]:
                cum_conf_mx = cum_conf_mx * c_mx
            mx.eval(draft_stack, verify_embs, cum_conf_mx, h_d)
            draft_ids = draft_stack.tolist()
            extra = confidence_policy.extra_steps_for_chained(float(cum_conf_mx.item()), len(draft_ids), remaining)
        else:
            mx.eval(draft_stack, verify_embs)
            draft_ids = draft_stack.tolist()

        # Stage 2 (high-confidence extension only): chain +2..3 extra zero-sync steps (1 extra sync).
        if extra > 0:
            meta["extended"] = True
            extra_tok_mxs: list[mx.array] = []
            extra_embs: list[mx.array] = []
            for ej in range(extra):
                emb_d = emb_last if ej == 0 else _next_emb()
                if ej > 0:
                    extra_embs.append(emb_d)
                tok_d, local_d, h_d, d_vids, _, _ = _draft_one_step(
                    model, drafter, d_kv, emb_d, h_d,
                    wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
                    use_subset_samp=use_subset_samp, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
                    next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
                    need_conf=False,
                )
                meta["steps_run"] += 1
                if d_vids is not None:
                    draft_vids = d_vids
                extra_tok_mxs.append(tok_d)
                if gpu_embed:
                    t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
                else:
                    assert local_d is not None and draft_emb_table is not None
                    emb_next = draft_emb_table[local_d].reshape(1, 1, -1)
            emb_final = _next_emb()
            verify_embs = mx.concatenate([verify_embs, *extra_embs, emb_final], axis=1)
            extra_stack = mx.stack(extra_tok_mxs)
            mx.eval(extra_stack, verify_embs)
            draft_ids.extend(extra_stack.tolist())
        return draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, meta

    # Per-step sync path (Dinkelbach optimal stopping, Mid-Tree SA-IS grafting, compact trees, long ctx >=32K, or Split-MoE).
    for j in range(start_j, k_max):
        emb_d = _next_emb()
        draft_embs.append(emb_d)
        t2_box = []
        tok_d, local_d, h_d, d_vids, conf_d, _ = _draft_one_step(
            model, drafter, d_kv, emb_d, h_d,
            wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
            use_subset_samp=use_subset_samp, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
            next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
            need_conf=need_conf,
            top2_out=(t2_box if (j == 0 and want_tree) else None),
        )
        meta["steps_run"] += 1
        if d_vids is not None:
            draft_vids = d_vids
        if wide and j == 0 and k_max > 1:
            d_kv.mark_anchor()
        step_eval: list[mx.array] = [tok_d, h_d]
        if conf_d is not None:
            step_eval.append(conf_d)
        if t2_box:
            step_eval.extend([t2_box[0][0], t2_box[0][1]])
        if gpu_embed:
            t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
        elif draft_cache is not None:
            assert local_d is not None and draft_emb_table is not None
            emb_next = draft_emb_table[local_d].reshape(1, 1, -1)
            step_eval.append(emb_next)
        if sync_dkv:
            step_eval.extend(a for a in d_kv.pending_arrays() if a is not None)
        mx.eval(*step_eval)
        t_d = int(tok_d.item())
        if j == 0 and t2_box:
            step0_top2 = (int(t2_box[0][0].item()), float(t2_box[0][1].item()))
        draft_ids.append(t_d)
        if eos_ids is not None and t_d in eos_ids:
            break
        step_done = j + 1
        p_j = float(conf_d.item()) if conf_d is not None else 1.0
        cum_conf_val *= p_j
        if step_done == 1 and hedge_cand is None:
            emb_tok0 = _next_emb()
            grafted = _try_graft(t_d, p_j, emb_tok0)
            if grafted is not None:
                return grafted[0], grafted[1], draft_q_idxs, draft_probs, draft_vids, meta
        if confidence_policy is not None and conf_d is not None:
            if not confidence_policy.should_continue_step(step_done, p_j, cum_conf_val, remaining):
                if step_done < k_base:
                    meta["early_exit"] = True
                elif step_done > k_base:
                    meta["extended"] = True
                break
        elif step_done >= k_base:
            break
    else:
        if len(draft_ids) > k_base:
            meta["extended"] = True

    emb_last = _next_emb()
    if want_tree and (hedge_cand is not None or step0_top2 is not None):
        built_t = _try_build_tree(draft_ids, draft_embs, emb_last)
        if built_t is not None:
            return built_t[0], built_t[1], [], [], None, meta
    verify_embs = mx.concatenate([*draft_embs, emb_last], axis=1)
    return draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, meta


def stream_qwen4(
    model: "Qwen4MLXModel",
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    eos_ids: set[int] | None = None,
    drafter: "Qwen4DrafterMLX | Qwen4NativeMTPMLX | Qwen4DFlash2MLX | None" = None,
    draft_steps: int | None = None,
    prefill_chunk: int | None = None,
    prompt_cache: Qwen4PromptCache | None = None,
    stats_out: dict[str, Any] | None = None,
    image_embeds: mx.array | None = None,
    image_token_id: int = IMAGE_TOKEN_ID,
    position_ids_3d: np.ndarray | None = None,
    rope_delta: int = 0,
) -> Iterator[list[int]]:
    sampling = temp > 0.0
    if max_tokens <= 0:
        return
    rng_key = mx.random.key(int(seed) & ((1 << 64) - 1)) if sampling and seed is not None else None

    def next_key() -> mx.array | None:
        nonlocal rng_key
        if rng_key is None:
            return None
        rng_key, draw_key = mx.random.split(rng_key)
        return draw_key

    u_buf = _UniformBuffer(next_key)

    eos = eos_ids or {model.config.eos_token_id}
    t0 = time.perf_counter()
    n = len(prompt_ids)
    max_seq = min(n + max_tokens + 64, max(2048, n + 1024))
    auto_depth = draft_steps is None
    default_steps = drafter.default_draft_steps if drafter is not None else 0
    if draft_steps is None:
        draft_steps = default_steps
    drafter = drafter if draft_steps > 0 else None
    is_dflash2 = bool(getattr(drafter, "is_dflash2", False))
    wide = drafter is not None and drafter.needs_wide_hidden
    has_vision_or_3d = image_embeds is not None or position_ids_3d is not None
    # Retain automatic prompt lookup when auto mode or explicit default learned depth is active.
    use_prompt_lookup = (
        (auto_depth or (drafter is not None and draft_steps == default_steps))
        and not has_vision_or_3d
        and (wide or is_dflash2)
    )
    use_dinkelbach = (
        os.environ.get("LAMQ_QWEN4_DINKELBACH", "1") != "0"
        and DraftConfidencePolicy is _DEFAULT_DRAFT_CONFIDENCE_POLICY
    )
    adaptive_depth = None
    reused = 0
    hot_lookup: PromptLookup | None = None
    if image_embeds is not None or position_ids_3d is not None or rope_delta:
        if prompt_cache is not None:
            prompt_cache.release_hot()
        prompt_cache = None  # Text prefix keys identify token IDs only.

    cache_active = prompt_cache is not None and (prompt_cache.max_entries > 0 or prompt_cache.cache_dir is not None)
    cache_enabled = cache_active and n - 1 >= max(1, prompt_cache.min_tokens)
    key = ""
    dkey = None
    cache = None
    d_kv = None
    rollback = None
    suffix_length = 0
    retained_checkpoints: list[tuple[list[int], dict[str, Any], dict[str, Any] | None]] = []
    if cache_active:
        assert prompt_cache is not None
        key = json.dumps((
            str(model.packed_dir),
            model._prefix_identity,
            model.active_router_mode,
            model.kv_mode,
            drafter._prefix_identity if drafter is not None else None,
        ))
        dkey = _qwen4_disk_fingerprint(model, drafter) if prompt_cache.cache_dir is not None else None
    if cache_enabled:
        assert prompt_cache is not None
        hot_hit = prompt_cache.take_hot(prompt_ids, model_key=key)
        if hot_hit is not None:
            reused, cache, d_kv = hot_hit
            retained_checkpoints = list(getattr(prompt_cache, "_last_taken_checkpoints", ()))
            taken_lookup = getattr(prompt_cache, "_last_taken_lookup", None)
            if isinstance(taken_lookup, PromptLookup):
                hot_lookup = taken_lookup
            if wide and d_kv is not None:
                d_kv.start_streaming()
        else:
            cache = model.make_cache(max_seq=max_seq)
            d_kv = drafter.make_cache(max_seq=max_seq) if drafter is not None else None
            if wide and d_kv is not None:
                d_kv.start_streaming()
            if prompt_cache.max_entries == 0 and prompt_cache.cache_dir is not None:
                reused = prompt_cache.match_into_caches(prompt_ids, cache, d_kv, model_key=key, disk_key=dkey)
            else:
                hit = prompt_cache.match(prompt_ids, model_key=key, disk_key=dkey)
                if hit is not None:
                    tokens, snap = hit
                    cache.restore_from_snapshot(snap["target"])
                    if d_kv is not None:
                        d_kv.restore_from_snapshot(snap["drafter"])
                    del snap
                    reused = len(tokens)
            if wide and d_kv is not None:
                d_kv.start_streaming()
        # Schedule the suffix and its single-token checkpoint tail together.
        suffix_length = n - reused if reused else 0
        if reused < n - 1:
            model.prefill(
                prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv, output_head=False,
                _suffix_length=suffix_length,
            )
        rollback = (list(prompt_ids[:-1]), cache.clone_state(), _capture_drafter_state(d_kv))
    else:
        if prompt_cache is not None:
            prompt_cache.release_hot()
        cache = model.make_cache(max_seq=max_seq)
        d_kv = drafter.make_cache(max_seq=max_seq) if drafter is not None else None
        if wide and d_kv is not None:
            d_kv.start_streaming()

    logits, h_cur = model.prefill(
        prompt_ids[cache.seen_tokens :],
        cache,
        # Keep the prefix chunk size when processing the last token after a cache checkpoint.
        chunk=cache.prefill_chunk or prefill_chunk,
        _suffix_length=suffix_length,
        drafter=drafter,
        d_kv=d_kv,
        image_embeds=image_embeds,
        image_token_id=image_token_id,
        position_ids_3d=position_ids_3d,
        rope_delta=rope_delta,
    )
    del image_embeds, position_ids_3d
    prompt_s = time.perf_counter() - t0
    if stats_out is not None:
        # A streaming caller can close the generator as soon as it sees EOS.
        stats_out.update(prompt_s=prompt_s, prompt_cached_tokens=reused, prefill_chunk=cache.prefill_chunk)
    next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())

    cached_tokens = list(prompt_ids) if cache_active else []
    cache_sync_ok = cache_active
    generated = 1
    ckpt_interval = max(1, int(getattr(prompt_cache, "checkpoint_interval", 512))) if cache_active else 0
    max_ckpts = max(1, int(getattr(prompt_cache, "max_checkpoints", 4))) if cache_active else 0
    gen_checkpoints: list[tuple[list[int], dict[str, Any], dict[str, Any] | None]] = []
    last_ckpt_len = len(rollback[0]) if rollback is not None else len(cached_tokens)

    h_cur_io_row: int | None = None

    def _materialize_h_cur() -> mx.array | None:
        nonlocal h_cur, h_cur_io_row
        if h_cur is None and h_cur_io_row is not None and wide:
            nat_e = model._get_native_engine()
            if nat_e is not None:
                h_cur = mx.array(nat_e._io_wide_u16[h_cur_io_row : h_cur_io_row + 1]).view(mx.bfloat16)[None]
                h_cur_io_row = None
                if d_kv is not None:
                    d_kv.last_hidden = h_cur
        return h_cur

    def _maybe_capture_checkpoint() -> None:
        nonlocal last_ckpt_len
        if not cache_active or prompt_cache is None or ckpt_interval <= 0:
            return
        cur_len = len(cached_tokens)
        if cur_len - last_ckpt_len < ckpt_interval or cur_len < max(1, prompt_cache.min_tokens):
            return
        d_expected = cur_len if is_dflash2 else cur_len - 1
        if cache.seen_tokens != cur_len or (d_kv is not None and d_kv.seen != d_expected):
            return
        if wide and d_kv is not None and d_kv.last_hidden is None and h_cur_io_row is not None:
            _materialize_h_cur()
        t_state = cache.clone_state()
        d_state = _capture_drafter_state(d_kv)
        to_async: list[mx.array] = []
        for field in ("qsa_k_raw", "gdn_conv", "ple_conv"):
            for arr in t_state[field].values():
                if arr is not None:
                    to_async.append(arr)
        if d_state is not None:
            if d_state.get("last_hidden") is not None:
                to_async.append(d_state["last_hidden"])
            if d_state.get("kind") == "native_mtp":
                for arr in d_state["state"]["qsa_k_raw"].values():
                    if arr is not None:
                        to_async.append(arr)
        if to_async:
            mx.async_eval(*to_async)
        gen_checkpoints.append((list(cached_tokens), t_state, d_state))
        keep_gen = max(0, max_ckpts - (1 if rollback is not None else 0))
        if keep_gen == 0:
            gen_checkpoints.clear()
        elif len(gen_checkpoints) > keep_gen:
            del gen_checkpoints[:-keep_gen]
        last_ckpt_len = cur_len

    pending_df2_sync: tuple[bool, int, int, list[int], mx.array | None] | None = None
    pending_mtp_sync: tuple[Any, int, int, int, list[int] | None, list[int], list[int], np.ndarray | None, mx.array | None, list[int]] | None = None

    def _flush_pending_mtp_sync() -> None:
        nonlocal pending_mtp_sync, cache_sync_ok
        if pending_mtp_sync is None:
            return
        nat_m, smode, nk, spos, pnodes, utoks, urows, phu16, phmx, ctoks = pending_mtp_sync
        pending_mtp_sync = None
        nat_m.mtp_sync_fast(
            cache,
            d_kv,
            sync_mode=smode,
            n_keep=nk,
            target_start_pos=spos,
            path_nodes=pnodes,
            upd_tok_ids=utoks,
            upd_h_rows=urows,
            prev_h_u16=phu16,
            prev_h_mx=phmx,
        )
        if cache_active:
            cached_tokens.extend(ctoks)
            cache_sync_ok = True

    def _flush_pending_df2_sync() -> None:
        nonlocal pending_df2_sync, cache_sync_ok
        if pending_df2_sync is None:
            return
        do_rb, n_k, s_pos, v_ids, aux_mx = pending_df2_sync
        pending_df2_sync = None
        assert drafter is not None and d_kv is not None
        if do_rb:
            cache.rollback_verify(n_k, s_pos)
        elif aux_mx is None:
            cache.clear_verify_history()
        nat_e = drafter._get_native_engine(model)
        assert nat_e is not None
        nat_e.df2_append_kv(aux_mx, d_kv, s_pos, n_keep=n_k)
        d_kv.last_hidden = None
        if cache_active:
            cached_tokens.extend(v_ids[:n_k])
            cache_sync_ok = True

    def _sync_verified_state(
        n_keep: int,
        start_pos: int,
        verify_ids: list[int],
        verify_embs: mx.array,
        v_h: mx.array,
        *,
        from_history: bool,
        d_base: int,
        prev_h_cur: mx.array | None,
    ) -> mx.array | None:
        if n_keep < len(verify_ids):
            cache.rollback_verify(n_keep, start_pos)
        else:
            cache.clear_verify_history()
        if is_dflash2:
            assert drafter is not None and d_kv is not None
            drafter.append_target_hidden(v_h[:, :n_keep, :], d_kv, start_pos=start_pos)
            d_kv.last_hidden = None
            mx.async_eval(*d_kv.pending_arrays())
            return None
        if from_history:
            previous = prev_h_cur if n_keep == 1 else mx.concatenate([prev_h_cur, v_h[:, : n_keep - 1]], axis=1)
            drafter.update_cache(verify_embs[:, :n_keep], previous, kv_cache=d_kv)
        else:
            d_kv.truncate(d_base + 1)
            if n_keep > 1:
                acc_emb = verify_embs[:, 1:n_keep]
                if wide:
                    drafter.update_cache(acc_emb, v_h[:, : n_keep - 1], kv_cache=d_kv)
                else:
                    drafter.step(acc_emb, v_h[:, : n_keep - 1], kv_cache=d_kv)
        new_h_cur = v_h[:, n_keep - 1 : n_keep, :]
        d_kv.last_hidden = new_h_cur
        if wide:
            pending_d = [a for a in d_kv.pending_arrays() if a is not None]
            if getattr(d_kv, "cap", 0) >= 32768 or getattr(d_kv, "live_kv_mode", "off") == "e8":
                # Finish large (>=32K) or E8 drafter KV writes so the next cycle donates in-place.
                mx.eval(*pending_d)
            else:
                # Submit accepted writes before the host consumes the next block.
                mx.async_eval(*pending_d)
        return new_h_cur

    t_dec: float | None = None
    decode_tokens = 0
    verify_calls = 0
    verify_t_histogram: dict[int, int] = {}
    verify_total_ms: dict[int, float] = {}

    def _record_verification(width: int, seconds: float) -> None:
        # Lookup, grafts and chain stops decouple target width from the number of MTP calls.
        nonlocal verify_calls
        verify_calls += 1
        if stats_out is not None:
            verify_t_histogram[width] = verify_t_histogram.get(width, 0) + 1
            verify_total_ms[width] = verify_total_ms.get(width, 0.0) + seconds * 1e3

    lookup_checks = 0
    lookup_matches = 0
    short_lookup_checks = 0
    short_lookup_matches = 0
    graft_checks = 0
    graft_matches = 0
    tree_checks = 0
    tree_alt_wins = 0
    tree_accepted = 0
    mtp_extended_blocks = 0
    mtp_early_exits = 0
    graft_cap = 3 if n <= 8192 else 2
    _nat_eng_init = (
        model._get_native_engine()
        if (not has_vision_or_3d and getattr(cache, "live_kv_mode", "off") == "off" and hasattr(model, "_get_native_engine"))
        else None
    )
    # The first draft can precede the first native target forward.
    if hasattr(_nat_eng_init, "prepare_embeddings"):
        _nat_eng_init.prepare_embeddings(cache.cap)
    allow_sampled_tree = bool(
        sampling
        and _nat_eng_init is not None
        and getattr(_nat_eng_init, "_has_cert4p1", False)
        and 1 <= int(top_k) <= 64
        and (2.0**-126 <= temp <= 2.0**126)
        and os.environ.get("LAMQ_QWEN4_SAMPLED_TREE", "0") != "0"
    )
    allow_tree_verify = (
        os.environ.get("LAMQ_QWEN4_TREE_VERIFY", "1") != "0"
        and wide
        and ((not sampling) or allow_sampled_tree)
        and (not model.is_split)
        and not has_vision_or_3d
        and DraftConfidencePolicy is _DEFAULT_DRAFT_CONFIDENCE_POLICY
    )
    tail_override = os.environ.get("LAMQ_QWEN4_MTP_TAIL_BUCKETS")
    mtp_tail_min_mat = int(tail_override) if tail_override is not None else -1
    confidence_policy: DraftConfidencePolicy | DinkelbachStoppingPolicy | None
    if auto_depth and wide and draft_steps >= 2:
        if use_dinkelbach:
            if model.is_split:
                # Split Qwen4 pays high fixed cold-I/O latency per verify round vs ~3 ms per resident
                # MTP draft step, so keep a generous renewal threshold to avoid cutting AL short.
                confidence_policy = DinkelbachStoppingPolicy(
                    base_steps=draft_steps,
                    max_steps=min(6, max(draft_steps, 6)),
                    ctx_len=n,
                    tau_floor=float(os.environ.get("LAMQ_QWEN4_SPLIT_TAU_FLOOR", "0.18")),
                    tau_ceil=float(os.environ.get("LAMQ_QWEN4_SPLIT_TAU_CEIL", "0.38")),
                    prior_tau=float(os.environ.get("LAMQ_QWEN4_SPLIT_PRIOR_TAU", "0.22")),
                    early_exit_scale=float(os.environ.get("LAMQ_QWEN4_SPLIT_EE_SCALE", "0.50")),
                )
            elif sampling:
                # Estimate acceptance from the sampled token probability and observed MTP trials.
                use_cost_profile = (
                    not allow_tree_verify and not is_dflash2 and 1 <= top_k <= 64
                    and 2.0**-126 <= temp <= 2.0**126
                    and getattr(_nat_eng_init, "_has_cert4p1", False)
                    and getattr(d_kv, "_streaming", False)
                    and getattr(d_kv, "live_kv_mode", "off") == "off"
                )
                policy_cls = _SampledMTPPolicy if use_cost_profile else DinkelbachStoppingPolicy
                if use_cost_profile and tail_override is None and os.environ.get("LAMQ_Q4_MTP_PRE_ONLY", "0") == "0":
                    mtp_tail_min_mat = _extra_tail_start(model.lm_head, n)
                    if mtp_tail_min_mat >= 0:
                        policy_cls = _LongPromptMTPPolicy
                default_steps = "15" if policy_cls is _LongPromptMTPPolicy else "11"
                samp_max_k = min(15, max(draft_steps, int(os.environ.get("LAMQ_QWEN4_MAX_DRAFT_STEPS", default_steps))))
                confidence_policy = policy_cls(
                    base_steps=draft_steps,
                    max_steps=samp_max_k,
                    ctx_len=n,
                    tau_floor=float(os.environ.get("LAMQ_QWEN4_SAMP_TAU_FLOOR", "0.34")),
                    tau_ceil=float(os.environ.get("LAMQ_QWEN4_SAMP_TAU_CEIL", "0.52")),
                    prior_tau=float(os.environ.get("LAMQ_QWEN4_SAMP_PRIOR_TAU", "0.40")),
                    early_exit_scale=float(os.environ.get(
                        "LAMQ_QWEN4_SAMP_EE_SCALE", "1.0" if use_cost_profile else "0.85",
                    )),
                    ood_rho=tuple(1.0 - 0.01 * j for j in range(16)),
                    sampling_mode=True,
                    cost_profile=_MTP_COST if use_cost_profile else None,
                )
            else:
                # Resident Qwen4 has ~6:1 fixed-to-marginal verify cost (24.3 ms vs 2.7 ms/tok),
                # so the optimal renewal threshold tau* = lam * (dC_verify + c_draft) is ~0.24-0.30,
                # and early exits at K=1..2 should only trigger on very uncertain tokens.
                greedy_max_k = min(15, max(draft_steps, int(os.environ.get("LAMQ_QWEN4_MAX_DRAFT_STEPS", "11"))))
                confidence_policy = DinkelbachStoppingPolicy(
                    base_steps=draft_steps,
                    max_steps=greedy_max_k,
                    ctx_len=n,
                    tau_floor=float(os.environ.get("LAMQ_QWEN4_TAU_FLOOR", "0.20")),
                    tau_ceil=float(os.environ.get("LAMQ_QWEN4_TAU_CEIL", "0.42")),
                    prior_tau=float(os.environ.get("LAMQ_QWEN4_PRIOR_TAU", "0.24")),
                    early_exit_scale=float(os.environ.get("LAMQ_QWEN4_EE_SCALE", "0.55")),
                )
        else:
            confidence_policy = DraftConfidencePolicy(
                base_steps=draft_steps,
                max_steps=6,
                extend_cum_threshold=0.78 if model.is_split else 0.72,
                extend_high_threshold=0.88 if model.is_split else 0.85,
                extend_step_threshold=0.80 if model.is_split else 0.75,
                early_exit_step_threshold=0.30 if model.is_split else 0.25,
                early_exit_cum_threshold=0.25 if model.is_split else 0.20,
            )
    else:
        confidence_policy = None
    lookup: PromptLookup | None = None
    prev_cache_limit: int | None = None
    low_ram = 0 < apple_silicon_memory_bytes() < HIGH_RAM_BYTES
    active_ple_pref: _PLEPrefetcher | None = None
    active_ple_after_anchor: np.ndarray | None = None

    def _cap_long_ctx_buffer_cache() -> None:
        nonlocal prev_cache_limit
        if not low_ram or prev_cache_limit is not None or cache.cap < 65536:
            return
        limit = (64 if cache.cap >= 131072 else 256) << 20
        old = mx.set_cache_limit(limit)
        if old < limit:
            mx.set_cache_limit(old)
        else:
            prev_cache_limit = old
            if mx.get_cache_memory() > limit:
                mx.clear_cache()

    try:
        _cap_long_ctx_buffer_cache()
        yield [next_id]
        if next_id in eos or generated >= max_tokens:
            return

        t_dec = time.perf_counter()
        use_sparse_samp = sampling and 0 < top_k < model.config.vocab_size and (2.0**-126 <= temp <= 2.0**126)
        use_subset_samp = sampling and not use_sparse_samp and model.lm_head.can_draft_vocab
        if use_prompt_lookup:
            if hot_lookup is not None and reused > 0 and len(hot_lookup) >= reused:
                hot_lookup.sync_prefix(prompt_ids, reused, max_tokens)
                lookup = hot_lookup
            else:
                lookup = PromptLookup(prompt_ids, max_tokens)
        lookup_steps = draft_steps
        lookup_k7_streak = 0
        graft_cooldown = 0
        max_lookup_steps = 15
        if lookup:
            lookup.push([next_id])
        prompt_tail_tracker: _PromptTailCandTracker | None = None
        _cert4p1_tail = getattr(getattr(model, "lm_head", None), "_cert4p1", None)
        if sampling and wide and drafter is not None and _cert4p1_tail is not None and mtp_tail_min_mat >= 0:
            prompt_tail_tracker = _PromptTailCandTracker(
                _cert4p1_tail, prompt_ids, min_mat=mtp_tail_min_mat, max_cands=2048,
            )
            prompt_tail_tracker.push([next_id])
        ple_layers_m = getattr(model, "_ple_layers", ())
        ple_pool_m = getattr(model, "_ple_pool", None)
        ple_prefetch_ok = (
            len(ple_layers_m) == 1
            and ple_pool_m is not None
            and not has_vision_or_3d
            and os.environ.get("LAMQ_QWEN4_PREFETCH_PLE", "1") != "0"
        )
        ple_layer_0 = ple_layers_m[0] if ple_prefetch_ok else None

        def _ensure_anchor_ple_prefetch() -> None:
            nonlocal active_ple_pref, active_ple_after_anchor
            if not ple_prefetch_ok or ple_layer_0 is None or active_ple_pref is not None:
                return
            if pending_df2_sync is not None:
                do_rb_p, n_k_p, _, _, _ = pending_df2_sync
                base_ctx = _post_rollback_ple_ctx(cache, ple_layer_0, n_k_p, do_rb_p)
            else:
                base_ctx = _post_rollback_ple_ctx(cache, ple_layer_0, 0, False)
            active_ple_pref = _PLEPrefetcher(ple_layer_0, ple_pool_m)
            active_ple_after_anchor = active_ple_pref.submit(base_ctx, next_id)

        # A linear verification of K proposals already returns up to K+1 tokens.
        # Share this budget across lookup, grafting and the adaptive MTP policy.
        reserve_bonus = (
            wide and not is_dflash2 and not allow_tree_verify and use_sparse_samp
            and top_k <= 64 and getattr(_nat_eng_init, "_has_cert4p1", False)
        )
        while generated < max_tokens:
            _cap_long_ctx_buffer_cache()
            step_t0 = time.perf_counter()
            remaining = max_tokens - generated
            if reserve_bonus:
                if remaining > 1:
                    remaining -= 1
                elif not cache_active:
                    # A persistent prompt cache also needs the final MTP KV update.
                    _flush_pending_mtp_sync()
                    remaining = 0
                    verify_t0 = time.perf_counter()
            cur_draft_steps = adaptive_depth.depth if adaptive_depth is not None else draft_steps
            k_d = min(cur_draft_steps, remaining) if drafter is not None else 0
            if k_d <= 0:
                prev_tok = next_id
                can_nat_temp = (not sampling) or (2.0**-126 <= temp <= 2.0**126)
                native_eng = (
                    model._get_native_engine()
                    if (
                        can_nat_temp
                        and not has_vision_or_3d
                        and getattr(cache, "live_kv_mode", "off") == "off"
                        and hasattr(model, "_get_native_engine")
                    )
                    else None
                )
                if native_eng is not None:
                    if sampling:
                        u_tok = u_buf.draw_one()
                        next_id = native_eng.forward_sample_token(
                            prev_tok, cache, temp=temp, top_p=top_p, top_k=top_k, u_val=u_tok,
                        )
                    else:
                        next_id = native_eng.forward_greedy_token(prev_tok, cache)
                    if cache_active:
                        cached_tokens.append(prev_tok)
                        _maybe_capture_checkpoint()
                else:
                    step_np = np.array([[prev_tok]], dtype=np.int64)
                    step_in = mx.array(step_np, dtype=mx.int32)
                    logits = model(step_in, cache=cache, ids_np=step_np)
                    if cache_active:
                        cached_tokens.append(prev_tok)
                        _maybe_capture_checkpoint()
                    next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())
                if remaining == 0:
                    _record_verification(1, time.perf_counter() - verify_t0)
                generated += 1
                decode_tokens += 1
                yield [next_id]
                if next_id in eos:
                    break
                cap_ctrl = current_capacity_controller()
                if cap_ctrl is not None and generated < max_tokens:
                    cap_ctrl.pace(time.perf_counter() - step_t0)
            else:
                assert drafter is not None and d_kv is not None
                d_base = d_kv.seen
                # Widen only for complete four-row verification tiles (K=3, 7, 11, 15).
                if remaining >= lookup_steps:
                    limit = lookup_steps
                elif lookup_steps > 11 and remaining >= 11:
                    limit = 11
                elif lookup_steps > 7 and remaining >= 7:
                    limit = 7
                else:
                    limit = k_d
                was_cooling = bool(lookup is not None and lookup.in_cooldown)
                draft_ids = lookup.propose(limit) if lookup else []
                from_history = bool(draft_ids)
                from_short_history = False
                from_graft = False
                graft_chosen_ep = 0
                spec_tree: SpecTree | None = None
                tree_kind: str | None = None
                hedge_lookup_branch: list[int] | None = None
                tree_q_by_node: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
                tree_child_order: dict[int, list[int]] | None = None
                tree_det_nodes: set[int] | None = None
                verify_embs: mx.array | None = None
                draft_vids: mx.array | None = None
                dflash_q_idxs: mx.array | None = None
                dflash_q_probs: mx.array | None = None
                dflash_anc_emb: mx.array | None = None
                draft_t0 = time.perf_counter()
                draft_steps_run = 0

                def _build_multi_lookup_cands(*, min_len_floor: int = 3) -> list[tuple[int, int, list[int], float]] | None:
                    if lookup is None or was_cooling or remaining < 3:
                        return None
                    s_lim = min(7, remaining)
                    min_m = max(min_len_floor, 3 if n <= 8192 else 5)
                    raw_multi = lookup.propose_multi(s_lim, min_len=min_m, max_branches=2)
                    if not raw_multi:
                        return None
                    built: list[tuple[int, int, list[int], float]] = []
                    for mlen, ep, sp in raw_multi:
                        if mlen >= 12:
                            p_th, sp_cap = 0.20, 7
                        elif mlen >= 8:
                            p_th, sp_cap = 0.15, 6
                        elif mlen >= 5:
                            p_th, sp_cap = 0.25, 5
                        else:
                            p_th, sp_cap = 0.45, 4
                        sp = sp[: min(len(sp), sp_cap, remaining)]
                        for idx_e, gt in enumerate(sp):
                            if gt in eos:
                                sp = sp[: idx_e + 1]
                                break
                        if sp:
                            built.append((mlen, ep, sp, p_th))
                    return built or None

                if from_history:
                    _flush_pending_df2_sync()
                    _flush_pending_mtp_sync()
                    d_base = d_kv.seen
                    k_d = len(draft_ids)
                    lookup_checks += 1
                elif is_dflash2:
                    _ensure_anchor_ple_prefetch()
                    lookup_steps = draft_steps
                    lookup_k7_streak = 0
                    lookup_cands = _build_multi_lookup_cands(min_len_floor=5)
                    short_cand: list[int] | None = None
                    short_gate_prob = 0.25
                    if lookup_cands is None and lookup is not None and not was_cooling and remaining >= 4:
                        short_cand = lookup.propose_short(min(7, remaining))
                        if short_cand:
                            if lookup.last_short_match_len >= 8:
                                short_gate_prob = 0.15
                            else:
                                short_cand = short_cand[:5]
                    df_nat_eng = (
                        drafter._get_native_engine(model)
                        if (
                            not has_vision_or_3d
                            and getattr(cache, "live_kv_mode", "off") == "off"
                            and hasattr(drafter, "_get_native_engine")
                        )
                        else None
                    )
                    fused_arg: tuple[Any, bool, int, int, mx.array | None] | None = None
                    fused_vids: list[int] | None = None
                    fused_nkeep = 0
                    if df_nat_eng is not None:
                        dflash_anc_emb = None
                        if pending_df2_sync is not None:
                            do_rb, n_k, s_pos, v_ids_p, aux_mx = pending_df2_sync
                            pending_df2_sync = None
                            fused_arg = (cache if aux_mx is None else None, do_rb, n_k, s_pos, aux_mx)
                            fused_vids = v_ids_p
                            fused_nkeep = n_k
                    else:
                        _flush_pending_df2_sync()
                        anc_np = np.array([[next_id]], dtype=np.int64)
                        dflash_anc_emb = (
                            model.embed.lookup_gpu(mx.array(anc_np, dtype=mx.int32))
                            if model.embed._gpu_dense is not None
                            else model.embed.lookup_np(anc_np)
                        )
                    df_meta: dict[str, Any] = {}
                    draft_ids, dflash_q_idxs, dflash_q_probs = drafter.propose_block(
                        next_id,
                        dflash_anc_emb,
                        d_kv,
                        model,
                        sampling=sampling,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        key=next_key(),
                        max_draft=min(k_d, remaining),
                        adaptive=auto_depth,
                        short_cand=short_cand,
                        short_gate_prob=short_gate_prob,
                        lookup_cands=lookup_cands,
                        meta_out=df_meta,
                        fused_sync=fused_arg,
                    )
                    if fused_vids is not None and cache_active:
                        cached_tokens.extend(fused_vids[:fused_nkeep])
                        cache_sync_ok = True
                        _maybe_capture_checkpoint()
                    if df_meta.get("short_accepted"):
                        assert lookup is not None
                        if df_meta.get("chosen_ep"):
                            lookup.set_cursor(int(df_meta["chosen_ep"]))
                        else:
                            lookup.confirm_short()
                        from_short_history = True
                        if int(df_meta.get("chosen_mlen", 0)) < 12:
                            short_lookup_checks += 1
                        lookup_checks += 1
                    elif df_meta.get("short_rejected") and lookup is not None:
                        lookup.reject_short()
                    k_d = len(draft_ids)
                else:
                    _ensure_anchor_ple_prefetch()
                    lookup_steps = draft_steps
                    lookup_k7_streak = 0
                    lookup_cands = _build_multi_lookup_cands(min_len_floor=(4 if sampling else 3))
                    short_cand = None
                    short_gate_prob = 0.25
                    if lookup_cands is None and lookup is not None and not was_cooling and remaining >= 4:
                        short_cand = lookup.propose_short(min(7, remaining))
                        if short_cand:
                            if lookup.last_short_match_len >= 8:
                                short_gate_prob = 0.15
                            else:
                                short_cand = short_cand[:5]
                    mtp_fused_arg = None
                    mtp_fused_ctoks: list[int] | None = None
                    if pending_mtp_sync is not None:
                        _, fs_mode, fs_nk, fs_spos, fs_path, fs_utoks, fs_urows, fs_phu16, fs_phmx, fs_ctoks = pending_mtp_sync
                        pending_mtp_sync = None
                        mtp_fused_arg = (cache, fs_mode, fs_nk, fs_spos, fs_path, fs_utoks, fs_urows, fs_phu16, fs_phmx)
                        mtp_fused_ctoks = fs_ctoks
                        d_base = d_kv.seen + len(fs_utoks)
                    allow_samp_graft = os.environ.get("LAMQ_QWEN4_SAMP_GRAFT", "1") != "0"
                    graft_cooling = graft_cooldown > 0
                    if graft_cooldown > 0:
                        graft_cooldown -= 1
                    can_graft_now = (
                        (not was_cooling)
                        and (not graft_cooling)
                        and (lookup is not None)
                        and ((not sampling) or allow_samp_graft)
                    )
                    draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, draft_meta = _draft_block(
                        model, drafter, d_kv, next_id, h_cur, k_d,
                        remaining=remaining, wide=wide, sampling=sampling, use_sparse_samp=use_sparse_samp,
                        use_subset_samp=use_subset_samp, temp=temp, top_p=top_p, top_k=top_k,
                        next_key=next_key, u_buf=u_buf, confidence_policy=confidence_policy,
                        short_cand=short_cand, short_gate_prob=short_gate_prob,
                        lookup_cands=lookup_cands,
                        lookup_obj=(lookup if can_graft_now else None),
                        graft_limit=(graft_cap if can_graft_now else 0),
                        eos_ids=eos,
                        allow_tree=allow_tree_verify,
                        h_cur_io_row=h_cur_io_row,
                        ple_pref=active_ple_pref,
                        ple_ctx_after_anchor=active_ple_after_anchor,
                        fused_sync=mtp_fused_arg,
                        prompt_tail_tracker=prompt_tail_tracker,
                    )
                    if mtp_fused_ctoks is not None and cache_active:
                        cached_tokens.extend(mtp_fused_ctoks)
                        cache_sync_ok = True
                        _maybe_capture_checkpoint()
                    draft_steps_run = int(draft_meta.get("steps_run", 0))
                    spec_tree = draft_meta.get("spec_tree")
                    tree_kind = draft_meta.get("tree_kind")
                    hedge_lookup_branch = draft_meta.get("hedge_lookup_branch")
                    tree_q_by_node = draft_meta.get("tree_q_by_node")
                    tree_child_order = draft_meta.get("tree_child_order")
                    tree_det_nodes = draft_meta.get("tree_det_nodes")
                    k_d = len(draft_ids)
                    if spec_tree is not None:
                        tree_checks += 1
                    elif draft_meta["short_accepted"]:
                        assert lookup is not None
                        if draft_meta.get("chosen_ep"):
                            lookup.set_cursor(int(draft_meta["chosen_ep"]))
                        else:
                            lookup.confirm_short()
                        from_short_history = True
                        if int(draft_meta.get("chosen_mlen", 0)) < 12:
                            short_lookup_checks += 1
                        lookup_checks += 1
                    elif draft_meta.get("graft_accepted"):
                        assert lookup is not None
                        graft_chosen_ep = int(draft_meta.get("chosen_ep", 0))
                        from_graft = True
                        graft_checks += 1
                        lookup_checks += 1
                    else:
                        if draft_meta["short_rejected"] and lookup is not None:
                            lookup.reject_short()
                        if draft_meta["extended"]:
                            mtp_extended_blocks += 1
                        elif draft_meta["early_exit"]:
                            mtp_early_exits += 1
                draft_s = time.perf_counter() - draft_t0
                is_lookup_proposal = from_history or from_short_history or from_graft
                start_pos = cache.seen_tokens
                verify_ids = list(spec_tree.tokens) if spec_tree is not None else ([next_id] + draft_ids)
                v_np = np.array([verify_ids], dtype=np.int64)
                native_q_pack = draft_meta.get("native_q") if (not from_history and not is_dflash2) else None
                can_native_verify_samp = (
                    (not sampling)
                    or (
                        (2.0**-126 <= temp <= 2.0**126)
                        and (len(verify_ids) == 1 or is_lookup_proposal or is_dflash2 or native_q_pack is not None or spec_tree is not None)
                    )
                )
                native_v_eng = (
                    model._get_native_engine()
                    if (
                        can_native_verify_samp
                        and not has_vision_or_3d
                        and getattr(cache, "live_kv_mode", "off") == "off"
                        and hasattr(model, "_get_native_engine")
                        and 1 <= len(verify_ids) <= (8 if model.is_split else 16)
                    )
                    else None
                )
                native_mtp_eng = (
                    drafter._get_native_engine()
                    if (
                        native_v_eng is not None
                        and wide
                        and not is_dflash2
                        and model.lm_head.can_draft_vocab
                        and model.lm_head._draft_cfg is not None
                        and getattr(d_kv, "live_kv_mode", "off") == "off"
                        and getattr(d_kv, "_streaming", False)
                        and hasattr(drafter, "_get_native_engine")
                    )
                    else None
                )
                skip_verify_embs = native_v_eng is not None and (is_dflash2 or native_mtp_eng is not None)
                prev_h_u16: np.ndarray | None = None
                if from_history and wide:
                    if native_mtp_eng is not None and h_cur_io_row is not None:
                        prev_h_u16 = native_mtp_eng._io_wide_u16[h_cur_io_row].copy()
                    elif h_cur is None and h_cur_io_row is not None:
                        _materialize_h_cur()
                if not skip_verify_embs:
                    v_in = mx.array(v_np, dtype=mx.int32)
                    if from_history or (verify_embs is None and not is_dflash2):
                        verify_embs = (
                            model.embed.lookup_gpu(v_in)
                            if model.embed._gpu_dense is not None
                            else model.embed.lookup_np(v_np)
                        )
                    elif is_dflash2:
                        if dflash_anc_emb is None:
                            verify_embs = (
                                model.embed.lookup_gpu(v_in)
                                if model.embed._gpu_dense is not None
                                else model.embed.lookup_np(v_np)
                            )
                        elif draft_ids:
                            d_embs = (
                                model.embed.lookup_gpu(v_in[:, 1:])
                                if model.embed._gpu_dense is not None
                                else model.embed.lookup_np(v_np[:, 1:])
                            )
                            verify_embs = mx.concatenate([dflash_anc_emb, d_embs], axis=1)
                        else:
                            verify_embs = dflash_anc_emb
                else:
                    v_in = None
                    verify_embs = None
                round_ple_futs = active_ple_pref.futures if active_ple_pref is not None else None
                active_ple_pref = None
                active_ple_after_anchor = None
                cache_sync_ok = False
                verify_t0 = time.perf_counter()
                if spec_tree is not None:
                    if sampling:
                        assert native_v_eng is not None and tree_q_by_node is not None and tree_child_order is not None
                        p_ids_t, p_prs_t, p_cnts_t, sample_toks_t, v_h = native_v_eng.forward_verify_tree_sampled(
                            v_np, cache, spec_tree,
                            temp=temp, top_p=top_p, top_k=top_k,
                            return_wide_hidden=wide,
                            skip_wide_copy=(native_mtp_eng is not None),
                            prefetched_ple=round_ple_futs,
                        )
                        accepted, path_nodes = _verify_tree_sampled_sparse(
                            spec_tree, p_ids_t, p_prs_t, p_cnts_t,
                            tree_q_by_node, tree_child_order, sample_toks_t, u_buf.draw_one,
                            det_nodes=tree_det_nodes,
                        )
                    else:
                        if native_v_eng is not None:
                            v_tok_list, v_h = native_v_eng.forward_verify_tree_greedy(
                                v_np, cache, spec_tree,
                                return_wide_hidden=wide,
                                skip_wide_copy=(native_mtp_eng is not None),
                                prefetched_ple=round_ple_futs,
                            )
                        else:
                            v_logits, v_h = model(
                                v_in,
                                cache=cache,
                                return_hidden=True,
                                ids_np=v_np,
                                record_hist=True,
                                return_wide_hidden=wide,
                                inputs_embeds=verify_embs,
                                spec_tree=spec_tree,
                            )
                            v_toks = mx.argmax(v_logits[0], axis=-1)
                            mx.eval(v_toks, v_h)
                            v_tok_list = [int(x) for x in v_toks.tolist()]
                        accepted, path_nodes = _verify_tree_greedy(spec_tree, v_tok_list)
                    verify_s = time.perf_counter() - verify_t0
                    _record_verification(len(verify_ids), verify_s)
                    n_match = len(path_nodes) - 1
                    tree_accepted += n_match
                    if len(path_nodes) >= 2 and path_nodes != list(range(len(path_nodes))):
                        tree_alt_wins += 1
                    if (
                        tree_kind == "hedge"
                        and hedge_lookup_branch
                        and lookup is not None
                        and n_match >= 1
                        and accepted[0] == hedge_lookup_branch[0]
                    ):
                        lookup_checks += 1
                        lookup_matches += n_match
                        if draft_meta.get("chosen_ep"):
                            lookup.set_cursor(int(draft_meta["chosen_ep"]))
                        if n_match >= len(hedge_lookup_branch) and n_match >= 2:
                            lookup_k7_streak = 1
                            lookup_steps = 7
                    emit = []
                    hit_eos = False
                    for tid in accepted:
                        emit.append(tid)
                        generated += 1
                        decode_tokens += 1
                        next_id = tid
                        if tid in eos or generated >= max_tokens:
                            hit_eos = True
                            break
                    commit_path = path_nodes[: len(emit)] if hit_eos else path_nodes
                    n_keep_tree = len(commit_path)
                    if not hit_eos or cache_active:
                        if native_mtp_eng is not None:
                            if not hit_eos and ple_prefetch_ok and ple_layer_0 is not None and ple_layer_0.layer_idx in cache.ple_ctx_hist:
                                pch_t = cache.ple_ctx_hist[ple_layer_0.layer_idx]
                                if isinstance(pch_t, tuple):
                                    prev_c_t, ids_t = pch_t
                                    ctx_len_t = ple_layer_0.cfg.ngram_size - 1
                                    full_t = np.concatenate([prev_c_t, ids_t[:, commit_path]], axis=1)
                                    next_ctx_t = np.ascontiguousarray(full_t[:, -ctx_len_t:], dtype=np.int64)
                                    active_ple_pref = _PLEPrefetcher(ple_layer_0, ple_pool_m)
                                    active_ple_after_anchor = active_ple_pref.submit(next_ctx_t, next_id)
                            d_kv.truncate(d_base + 1)
                            upd_toks_t = [verify_ids[u] for u in commit_path[1:]]
                            upd_rows_t = commit_path[:-1]
                            if not hit_eos and (max_tokens - generated) > 0 and len(upd_toks_t) <= 15:
                                pending_mtp_sync = (
                                    native_mtp_eng, 2, n_keep_tree, start_pos, commit_path,
                                    upd_toks_t, upd_rows_t, None, None,
                                    [verify_ids[u] for u in commit_path],
                                )
                            else:
                                native_mtp_eng.mtp_sync_fast(
                                    cache,
                                    d_kv,
                                    sync_mode=2,
                                    n_keep=n_keep_tree,
                                    target_start_pos=start_pos,
                                    path_nodes=commit_path,
                                    upd_tok_ids=upd_toks_t,
                                    upd_h_rows=upd_rows_t,
                                )
                                if cache_active:
                                    cached_tokens.extend(verify_ids[u] for u in commit_path)
                                    cache_sync_ok = True
                                    if not hit_eos:
                                        _maybe_capture_checkpoint()
                            h_cur = None
                            h_cur_io_row = commit_path[-1]
                        else:
                            cache.commit_tree_verify(
                                commit_path,
                                start_pos,
                                layers=model.layers,
                                cos_table=model.cos_table,
                                sin_table=model.sin_table,
                            )
                            path_i32 = mx.array(commit_path, dtype=mx.int32)
                            v_h_path = v_h[:, path_i32, :]
                            d_kv.truncate(d_base + 1)
                            if n_keep_tree > 1:
                                acc_embs = verify_embs[:, mx.array(commit_path[1:], dtype=mx.int32), :]
                                drafter.update_cache(acc_embs, v_h_path[:, : n_keep_tree - 1], kv_cache=d_kv)
                            h_cur = v_h_path[:, n_keep_tree - 1 : n_keep_tree, :]
                            h_cur_io_row = None
                            d_kv.last_hidden = h_cur
                            pending_d = [a for a in d_kv.pending_arrays() if a is not None]
                            if getattr(d_kv, "cap", 0) >= 32768 or getattr(d_kv, "live_kv_mode", "off") == "e8":
                                mx.eval(*pending_d)
                            else:
                                mx.async_eval(*pending_d)
                            if cache_active:
                                cached_tokens.extend(verify_ids[u] for u in commit_path)
                                cache_sync_ok = True
                                if not hit_eos:
                                    _maybe_capture_checkpoint()
                    if hit_eos:
                        yield emit
                        break
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy):
                        confidence_policy.record_cycle(
                            verify_t=spec_tree.size,
                            emitted=len(emit),
                            cycle_ms=(time.perf_counter() - step_t0) * 1e3,
                            verify_ms=verify_s * 1e3,
                            draft_steps=draft_steps_run,
                            draft_ms=draft_s * 1e3,
                        )
                    if lookup:
                        lookup.push(emit)
                    if prompt_tail_tracker is not None:
                        prompt_tail_tracker.push(emit)
                    yield emit
                    cap_ctrl = current_capacity_controller()
                    if cap_ctrl is not None and generated < max_tokens:
                        cap_ctrl.pace(
                            time.perf_counter() - step_t0,
                            sync_fn=(None if native_mtp_eng is not None else (lambda: mx.eval(*d_kv.pending_arrays()))),
                        )
                    continue
                # Preserve 4-row greedy rounding on wide lookup tiles; sampled & DFlash2 runs skip redundant tiling.
                native_verify_toks: list[int] | None = None
                native_sampled_res: tuple[list[int], int] | None = None
                native_df2_io_aux = False
                if native_v_eng is not None:
                    # Pass ids directly (zero mx.eval on concatenated verify_embs!)
                    if sampling:
                        u_acc = u_buf.draw_n(k_d)
                        u_fin = u_buf.draw_one()
                        if k_d == 0 or (is_lookup_proposal and native_q_pack is None):
                            d_mode, q_sel, q_cnt, q_stride, q_ids_2d, q_prs_2d = 0, None, None, 0, None, None
                        elif is_dflash2:
                            assert dflash_q_idxs is not None and dflash_q_probs is not None
                            d_mode = 1
                            q_ids_2d = np.ascontiguousarray(np.asarray(dflash_q_idxs, dtype=np.uint32))
                            q_prs_2d = np.ascontiguousarray(np.asarray(dflash_q_probs, dtype=np.float32))
                            q_stride = int(q_ids_2d.shape[1])
                            q_cnt = np.full(k_d, q_stride, dtype=np.uint32)
                            q_sel = np.zeros(k_d, dtype=np.float32)
                            for j_s in range(k_d):
                                hits = np.nonzero(q_ids_2d[j_s] == draft_ids[j_s])[0]
                                q_sel[j_s] = float(q_prs_2d[j_s, int(hits[0])]) if hits.size > 0 else 0.0
                        else:
                            assert native_q_pack is not None
                            d_mode = 1
                            q_sel, q_cnt, q_stride, q_ids_2d, q_prs_2d = native_q_pack
                            if (
                                isinstance(confidence_policy, _SampledMTPPolicy)
                                and native_mtp_eng is not None
                                and not is_lookup_proposal
                            ):
                                width = confidence_policy.verify_width(q_sel, u_acc)
                                # Neither a matched EOS nor a rejection needs a following row.
                                if draft_ids[-1] in eos or k_d == max_tokens - generated:
                                    width = min(width, k_d)
                                if width <= k_d:
                                    # The final row tests proposal K using the input at K-1.
                                    # A full match emits K tokens and leaves proposal K as the next anchor.
                                    k_d = width
                                    verify_ids = verify_ids[:width]
                                    v_np = v_np[:, :width]
                                    draft_ids = draft_ids[:width]
                                    q_sel, q_cnt, u_acc = q_sel[:width], q_cnt[:width], u_acc[:width]
                                    q_ids_2d, q_prs_2d = q_ids_2d[:width], q_prs_2d[:width]
                        if is_dflash2:
                            native_df2_io_aux = drafter._get_native_engine(model) is not None
                            acc_s, n_m_s, v_h = native_v_eng.forward_verify_sampled(
                                v_np, cache,
                                temp=temp, top_p=top_p, top_k=top_k,
                                proposals=draft_ids, draft_q_sel=q_sel, draft_mode=d_mode,
                                draft_q_cnt=q_cnt, draft_q_stride=q_stride,
                                draft_q_ids_np=q_ids_2d, draft_q_probs_np=q_prs_2d,
                                u_accept=u_acc, u_final=u_fin,
                                record_hist=True, aux_layer_ids=drafter.target_layer_ids,
                                skip_aux_copy=native_df2_io_aux,
                                prefetched_ple=round_ple_futs,
                            )
                        else:
                            acc_s, n_m_s, v_h = native_v_eng.forward_verify_sampled(
                                v_np, cache,
                                temp=temp, top_p=top_p, top_k=top_k,
                                proposals=draft_ids, draft_q_sel=q_sel, draft_mode=d_mode,
                                draft_q_cnt=q_cnt, draft_q_stride=q_stride,
                                draft_q_ids_np=q_ids_2d, draft_q_probs_np=q_prs_2d,
                                u_accept=u_acc, u_final=u_fin,
                                record_hist=True, return_hidden=True,
                                return_wide_hidden=wide,
                                skip_wide_copy=(native_mtp_eng is not None),
                                prefetched_ple=round_ple_futs,
                                defer_gdn_write=(native_mtp_eng is not None and not model.is_split and os.environ.get("LAMQ_Q4_DEFER_GDN", "1") != "0"),
                            )
                        native_sampled_res = (acc_s, n_m_s)
                    elif is_dflash2:
                        native_df2_io_aux = drafter._get_native_engine(model) is not None
                        native_verify_toks, v_h = native_v_eng.forward_verify_greedy(
                            v_np, cache, record_hist=True,
                            aux_layer_ids=drafter.target_layer_ids,
                            skip_aux_copy=native_df2_io_aux,
                            prefetched_ple=round_ple_futs,
                        )
                    else:
                        native_verify_toks, v_h = native_v_eng.forward_verify_greedy(
                            v_np, cache, record_hist=True, return_hidden=True,
                            return_wide_hidden=wide,
                            skip_wide_copy=(native_mtp_eng is not None),
                            prefetched_ple=round_ple_futs,
                            defer_gdn_write=(native_mtp_eng is not None and not model.is_split and os.environ.get("LAMQ_Q4_DEFER_GDN", "1") != "0"),
                        )
                    v_logits = None
                else:
                    with tile_quantized_projections(draft_steps + 1) if (not sampling and not is_dflash2 and k_d > draft_steps) else nullcontext():
                        if is_dflash2:
                            v_logits, v_h = model(
                                v_in,
                                cache=cache,
                                ids_np=v_np,
                                record_hist=True,
                                aux_layer_ids=drafter.target_layer_ids,
                                inputs_embeds=verify_embs,
                            )
                        else:
                            v_logits, v_h = model(
                                v_in,
                                cache=cache,
                                return_hidden=True,
                                ids_np=v_np,
                                record_hist=True,
                                return_wide_hidden=wide,
                                inputs_embeds=verify_embs,
                            )
                if native_sampled_res is not None:
                    accepted, n_match = native_sampled_res
                    if generated + len(accepted) > max_tokens:
                        accepted = accepted[: max(1, max_tokens - generated)]
                elif is_lookup_proposal and native_q_pack is None and sampling:
                    if use_sparse_samp:
                        pi, pp = _sparse_topk_probs(v_logits[0], temp, top_p, top_k)
                        accepted, n_match = _verify_deterministic_sparse(v_in[0, 1:], pi, pp, key=next_key())
                    else:
                        p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                        accepted, n_match = _verify_deterministic(v_in[0, 1:], p, key=next_key())
                elif is_dflash2 and sampling:
                    assert dflash_q_idxs is not None and dflash_q_probs is not None
                    if use_sparse_samp:
                        pi, pp = _sparse_topk_probs(v_logits[0], temp, top_p, top_k)
                        accepted, n_match = _verify_sampled_sparse(
                            v_in[0, 1:], dflash_q_idxs, dflash_q_probs, pi, pp, key=next_key(),
                        )
                    else:
                        p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                        accepted, n_match = _verify_sampled_sparse_q(
                            v_in[0, 1:], dflash_q_idxs, dflash_q_probs, p, key=next_key(),
                        )
                elif native_q_pack is not None and sampling:
                    _, q_cnt_np, _, q_ids_2d, q_prs_2d = native_q_pack
                    max_c = max(1, int(np.max(q_cnt_np[:k_d])) if k_d > 0 else 1)
                    q_ids_pad = np.zeros((k_d, max_c), dtype=np.int32)
                    q_prs_pad = np.zeros((k_d, max_c), dtype=np.float32)
                    for j_s in range(k_d):
                        c_s = min(int(q_cnt_np[j_s]), max_c)
                        if c_s > 0:
                            q_ids_pad[j_s, :c_s] = q_ids_2d[j_s, :c_s].astype(np.int32)
                            q_prs_pad[j_s, :c_s] = q_prs_2d[j_s, :c_s]
                    nq_ids_mx = mx.array(q_ids_pad)
                    nq_prs_mx = mx.array(q_prs_pad)
                    if use_sparse_samp:
                        pi, pp = _sparse_topk_probs(v_logits[0], temp, top_p, top_k)
                        accepted, n_match = _verify_sampled_sparse(
                            v_in[0, 1:], nq_ids_mx, nq_prs_mx, pi, pp, key=next_key(),
                        )
                    else:
                        p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                        accepted, n_match = _verify_sampled_sparse_q(
                            v_in[0, 1:], nq_ids_mx, nq_prs_mx, p, key=next_key(),
                        )
                elif use_sparse_samp:
                    pi, pp = _sparse_topk_probs(v_logits[0], temp, top_p, top_k)
                    accepted, n_match = _verify_sampled_sparse(
                        v_in[0, 1:], mx.stack(draft_q_idxs), mx.stack(draft_probs), pi, pp, key=next_key(),
                    )
                elif use_subset_samp and draft_vids is not None:
                    p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                    accepted, n_match = _verify_sampled_subset(
                        v_in[0, 1:], mx.stack(draft_q_idxs), mx.stack(draft_probs), draft_vids, p, key=next_key(),
                    )
                elif sampling:
                    p = _sampling_probs(v_logits[0], temp, top_p, top_k)
                    accepted, n_match = _verify_sampled(v_in[0, 1:], mx.stack(draft_probs), p, key=next_key())
                else:
                    if native_verify_toks is not None:
                        v_tok_list = native_verify_toks
                    else:
                        v_toks = mx.argmax(v_logits[0], axis=-1)
                        mx.eval(v_toks, v_h)
                        v_tok_list = [int(x) for x in v_toks.tolist()]
                    accepted = []
                    n_match = 0
                    for j in range(k_d):
                        tgt = v_tok_list[j]
                        if tgt == draft_ids[j]:
                            accepted.append(tgt)
                            n_match += 1
                        else:
                            accepted.append(tgt)
                            break
                    else:
                        if generated + len(accepted) < max_tokens:
                            accepted.append(v_tok_list[k_d])

                verify_s = time.perf_counter() - verify_t0
                _record_verification(len(verify_ids), verify_s)

                if from_history:
                    assert lookup is not None
                    lookup_matches += n_match
                    if n_match == k_d:
                        if k_d >= 11:
                            lookup_k7_streak += 1
                            lookup_steps = min(max_lookup_steps, 15)
                        elif k_d >= 7:
                            lookup_k7_streak += 1
                            lookup_steps = min(max_lookup_steps, 11) if lookup_k7_streak >= 2 else 7
                        else:
                            lookup_k7_streak = 0
                            lookup_steps = 7
                    else:
                        lookup_k7_streak = 0
                        lookup_steps = draft_steps
                        if n_match < min(draft_steps, (k_d + 1) // 2):
                            lookup.reject()
                elif from_short_history:
                    assert lookup is not None
                    short_lookup_matches += n_match
                    lookup_matches += n_match
                    if n_match == k_d:
                        lookup_k7_streak = 1 if k_d >= 7 else 0
                        lookup_steps = 7
                    else:
                        lookup_k7_streak = 0
                        lookup_steps = draft_steps
                        if n_match < 2:
                            lookup.reject()
                elif from_graft:
                    assert lookup is not None
                    graft_matches += max(0, n_match - 1)
                    lookup_matches += max(0, n_match - 1)
                    if n_match >= 2 and graft_chosen_ep:
                        lookup.set_cursor(graft_chosen_ep)
                    elif n_match <= 1:
                        lookup.reject_short()
                        graft_cooldown = 2
                    if n_match == k_d and k_d >= 3:
                        lookup_k7_streak = 1
                        lookup_steps = 7
                    else:
                        lookup_k7_streak = 0
                        lookup_steps = draft_steps
                emit = []
                hit_eos = False
                for tid in accepted:
                    emit.append(tid)
                    generated += 1
                    decode_tokens += 1
                    next_id = tid
                    if tid in eos or generated >= max_tokens:
                        hit_eos = True
                        break
                if hit_eos:
                    if cache_active:
                        n_keep = len(emit)
                        if native_df2_io_aux:
                            pending_df2_sync = (n_keep < len(verify_ids), n_keep, start_pos, verify_ids, None)
                            _flush_pending_df2_sync()
                        elif native_mtp_eng is not None:
                            if not from_history:
                                d_kv.truncate(d_base + 1)
                                upd_toks = verify_ids[1:n_keep]
                                upd_rows = list(range(n_keep - 1))
                            else:
                                upd_toks = verify_ids[:n_keep]
                                upd_rows = [0] + list(range(n_keep - 1))
                            native_mtp_eng.mtp_sync_fast(
                                cache, d_kv,
                                sync_mode=(1 if n_keep < len(verify_ids) else 0),
                                n_keep=n_keep, target_start_pos=start_pos,
                                upd_tok_ids=upd_toks, upd_h_rows=upd_rows,
                                prev_h_u16=prev_h_u16,
                                prev_h_mx=(h_cur if from_history and prev_h_u16 is None else None),
                            )
                            h_cur = None
                            h_cur_io_row = n_keep - 1
                            cached_tokens.extend(verify_ids[:n_keep])
                            cache_sync_ok = True
                        else:
                            h_cur = _sync_verified_state(
                                n_keep, start_pos, verify_ids, verify_embs, v_h,
                                from_history=from_history, d_base=d_base, prev_h_cur=h_cur,
                            )
                            h_cur_io_row = None
                            cached_tokens.extend(verify_ids[:n_keep])
                            cache_sync_ok = True
                    yield emit
                    break
                # A verified final proposal can end the block without a bonus.
                n_keep = len(emit)
                df2_drafter_only_fuse = (
                    is_dflash2
                    and n_keep <= (8 if model.is_split else 15)
                    and not native_df2_io_aux
                    and not has_vision_or_3d
                    and getattr(cache, "live_kv_mode", "off") == "off"
                    and hasattr(drafter, "_get_native_engine")
                    and drafter._get_native_engine(model) is not None
                    and (max_tokens - generated) > 0
                )
                if native_df2_io_aux and (max_tokens - generated) > 0:
                    # Defer rollback + df2_append_kv into the next cycle's fused 1-CB df2_sync_propose!
                    pending_df2_sync = (n_keep < len(verify_ids), n_keep, start_pos, verify_ids, None)
                    h_cur = None
                elif df2_drafter_only_fuse:
                    # Launch MLX target rollback asynchronously while deferring df2_append_kv into next cycle's 1-CB df2_sync_propose!
                    if n_keep < len(verify_ids):
                        cache.rollback_verify(n_keep, start_pos)
                        rb_arrs = [
                            a
                            for d in (cache.gdn_rec, cache.gdn_conv, cache.ple_conv, cache.qsa_k_raw)
                            for a in d.values()
                            if a is not None
                        ]
                        if rb_arrs:
                            mx.async_eval(*rb_arrs)
                    else:
                        cache.clear_verify_history()
                    pending_df2_sync = (False, n_keep, start_pos, verify_ids, v_h)
                    h_cur = None
                elif native_mtp_eng is not None:
                    # Prefetch next anchor token's PLE row concurrently with fused next-cycle mtp_sync_and_step!
                    if ple_prefetch_ok and ple_layer_0 is not None and (max_tokens - generated) > 0:
                        next_ctx_m = _post_rollback_ple_ctx(cache, ple_layer_0, n_keep, n_keep < len(verify_ids))
                        active_ple_pref = _PLEPrefetcher(ple_layer_0, ple_pool_m)
                        active_ple_after_anchor = active_ple_pref.submit(next_ctx_m, next_id)
                    if not from_history:
                        d_kv.truncate(d_base + 1)
                        upd_toks = verify_ids[1:n_keep]
                        upd_rows = list(range(n_keep - 1))
                    else:
                        upd_toks = verify_ids[:n_keep]
                        upd_rows = [0] + list(range(n_keep - 1))
                    smode_lin = 1 if n_keep < len(verify_ids) else 0
                    phmx_lin = h_cur if (from_history and prev_h_u16 is None) else None
                    if (max_tokens - generated) > 0 and len(upd_toks) <= 15:
                        pending_mtp_sync = (
                            native_mtp_eng, smode_lin, n_keep, start_pos, None,
                            upd_toks, upd_rows, prev_h_u16, phmx_lin, verify_ids[:n_keep],
                        )
                    else:
                        native_mtp_eng.mtp_sync_fast(
                            cache, d_kv,
                            sync_mode=smode_lin,
                            n_keep=n_keep, target_start_pos=start_pos,
                            upd_tok_ids=upd_toks, upd_h_rows=upd_rows,
                            prev_h_u16=prev_h_u16,
                            prev_h_mx=phmx_lin,
                        )
                    h_cur = None
                    h_cur_io_row = n_keep - 1
                else:
                    h_cur = _sync_verified_state(
                        n_keep, start_pos, verify_ids, verify_embs, v_h,
                        from_history=from_history, d_base=d_base, prev_h_cur=h_cur,
                    )
                    h_cur_io_row = None
                if isinstance(confidence_policy, DinkelbachStoppingPolicy) and not from_history:
                    confidence_policy.record_cycle(
                        verify_t=len(verify_ids),
                        emitted=len(emit),
                        cycle_ms=(time.perf_counter() - step_t0) * 1e3,
                        verify_ms=verify_s * 1e3,
                        draft_steps=draft_steps_run,
                        draft_ms=draft_s * 1e3,
                        # A lookup or graft can emit more matches than MTP proposed.
                        accepted=None if is_lookup_proposal else n_match,
                        tested_steps=min(k_d, n_match + 1) if confidence_policy.sampling_mode else None,
                    )
                if adaptive_depth is not None and not is_lookup_proposal and k_d == cur_draft_steps:
                    adaptive_depth.record(cur_draft_steps, n_match, len(emit), time.perf_counter() - step_t0)
                if cache_active and pending_df2_sync is None and pending_mtp_sync is None:
                    cached_tokens.extend(verify_ids[:n_keep])
                    cache_sync_ok = True
                    _maybe_capture_checkpoint()
                if lookup:
                    lookup.push(emit)
                if prompt_tail_tracker is not None:
                    prompt_tail_tracker.push(emit)

                yield emit
                cap_ctrl = current_capacity_controller()
                if cap_ctrl is not None and generated < max_tokens:
                    cap_ctrl.pace(
                        time.perf_counter() - step_t0,
                        sync_fn=(lambda: mx.eval(*d_kv.pending_arrays())) if ((wide and native_mtp_eng is None) or (is_dflash2 and pending_df2_sync is None)) else None,
                    )
    finally:
        if active_ple_pref is not None:
            active_ple_pref.cancel_pending()
        if pending_df2_sync is not None and cache_active:
            _flush_pending_df2_sync()
        if pending_mtp_sync is not None and cache_active:
            _flush_pending_mtp_sync()
        if wide and d_kv is not None and d_kv.last_hidden is None and h_cur_io_row is not None and cache_active:
            _materialize_h_cur()
        if prev_cache_limit is not None:
            mx.set_cache_limit(prev_cache_limit)
        if stats_out is not None:
            rounds_s = (time.perf_counter() - t_dec) if t_dec is not None else 0.0
            stats_out.update({
                "rounds_s": rounds_s,
                "lookup_checks": lookup_checks,
                "lookup_matches": lookup_matches,
                "short_lookup_checks": short_lookup_checks,
                "short_lookup_matches": short_lookup_matches,
                "graft_checks": graft_checks,
                "graft_matches": graft_matches,
                "tree_checks": tree_checks,
                "tree_alt_wins": tree_alt_wins,
                "tree_accepted": tree_accepted,
                "mtp_extended_blocks": mtp_extended_blocks,
                "mtp_early_exits": mtp_early_exits,
                "decode_tokens": decode_tokens,
                "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
                "verify_t_histogram": verify_t_histogram,
                "mean_verify_t": sum(t * n for t, n in verify_t_histogram.items()) / max(verify_calls, 1),
                "mean_verify_ms_by_t": {t: verify_total_ms[t] / n for t, n in verify_t_histogram.items()},
                "draft_steps": adaptive_depth.depth if adaptive_depth is not None else draft_steps,
            })
        if cache_active and cache_sync_ok and prompt_cache is not None:
            if len(cached_tokens) == n and rollback is not None:
                # Zero assistant tokens entered the cache (e.g. max_tokens=1 or immediate EOS):
                # rewind to n-1 so exact-prompt retries still hit even after a server restart.
                rb_toks, rb_target, rb_drafter = rollback
                cache.restore_state(rb_target)
                _restore_drafter_state(d_kv, rb_drafter)
                save_tokens = rb_toks
                save_rollback = None
                save_checkpoints = [c for c in retained_checkpoints if len(c[0]) < len(rb_toks)][-max(0, max_ckpts - 1) :]
            else:
                save_tokens = cached_tokens
                save_rollback = rollback
                by_len: dict[int, tuple[list[int], dict[str, Any], dict[str, Any] | None]] = {}
                for c in retained_checkpoints:
                    if len(c[0]) < len(save_tokens):
                        by_len[len(c[0])] = c
                if rollback is not None and len(rollback[0]) < len(save_tokens):
                    by_len[len(rollback[0])] = rollback
                for c in gen_checkpoints:
                    if len(c[0]) < len(save_tokens):
                        by_len[len(c[0])] = c
                # Keep pre-gen rollback pinned plus the most recent checkpoints up to max_checkpoints.
                ordered = [by_len[k] for k in sorted(by_len)]
                if len(ordered) > max_ckpts:
                    pinned = [rollback] if (rollback is not None and len(rollback[0]) in by_len) else []
                    others = [c for c in ordered if not pinned or len(c[0]) != len(pinned[0][0])]
                    keep_n = max(0, max_ckpts - len(pinned))
                    save_checkpoints = sorted(pinned + (others[-keep_n:] if keep_n else []), key=lambda c: len(c[0]))
                else:
                    save_checkpoints = ordered
            d_save_expected = len(save_tokens) if is_dflash2 else len(save_tokens) - 1
            if (
                len(save_tokens) >= max(1, prompt_cache.min_tokens)
                and cache.seen_tokens == len(save_tokens)
                and (d_kv is None or d_kv.seen == d_save_expected)
            ):
                save_lookup: PromptLookup | None = None
                if lookup is not None:
                    if len(lookup) > len(save_tokens):
                        lookup.truncate(len(save_tokens))
                    elif len(lookup) < len(save_tokens):
                        lookup.push(save_tokens[len(lookup) :])
                    lookup.reset_cursor()
                    save_lookup = lookup
                elif hot_lookup is not None and reused > 0 and len(hot_lookup) >= reused:
                    hot_lookup.sync_prefix(save_tokens, min(reused, len(save_tokens)), 0)
                    save_lookup = hot_lookup
                cache.materialize()
                if d_kv is not None:
                    mx.eval(*d_kv.pending_arrays())
                prompt_cache.put_hot(
                    save_tokens,
                    cache,
                    d_kv,
                    model_key=key,
                    disk_key=dkey,
                    rollback=save_rollback,
                    checkpoints=save_checkpoints,
                    lookup=save_lookup,
                )


__all__ = ["stream_qwen4"]
