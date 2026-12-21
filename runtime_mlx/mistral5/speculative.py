"""High-throughput lossless speculative decoding engine for Mistral 5 Nano on Apple Silicon MLX."""
from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterator
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.capacity import (
    InferenceCancelled,
    current_cancel_check,
    current_capacity_controller,
)
from ..common.prompt_lookup import PromptLookup
from ..common.speculative import (
    DraftConfidencePolicy,
    draw_token,
    greedy_top1_and_prob,
    short_match_gate,
    verify_deterministic,
    verify_deterministic_sparse,
    verify_sampled,
    verify_sampled_sparse,
    verify_sampled_subset,
)
from ..common.topk import block_topk_indices
from . import metal_kernels as metal
from .cache import MIXER_CHUNK, GenerationStats, Prefix, expert_window, prompt_spans
from .model import ModelState
from .repack import DraftHead, HotEmbedCache

_MIN_P_FAST_CAP = 1024


def _validate_sampling(temp: float, min_p: float, top_p: float, top_k: int) -> None:
    if temp <= 0 or not math.isfinite(temp) or not 0 <= min_p <= 1 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("invalid sampling parameters")


def _check_cancelled() -> None:
    """Raise `InferenceCancelled` immediately if the active request was cancelled."""
    cancel_check = current_cancel_check()
    if cancel_check is not None and cancel_check():
        raise InferenceCancelled()


def _check_capacity_step(active_s: float, *, sync_fn: Callable[[], None] | None = None) -> None:
    """Enforce cancellation and active `CapacityController` duty-cycle pacing."""
    cancel_check = current_cancel_check()
    if cancel_check is not None and cancel_check():
        raise InferenceCancelled()
    ctrl = current_capacity_controller()
    if ctrl is not None:
        on_step = getattr(ctrl, "on_step", None)
        if callable(on_step):
            on_step()
        else:
            ctrl.pace(active_s, sync_fn=sync_fn, cancel_check=cancel_check)
        if cancel_check is not None and cancel_check():
            raise InferenceCancelled()


def _topk_descending(scores: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Return descending `(indices[..., k], values[..., k])` using `block_topk_indices` when beneficial."""
    idx = block_topk_indices(scores, k)
    if idx is not None:
        return idx, mx.take_along_axis(scores, idx, axis=-1)
    idx = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
    vals = mx.take_along_axis(scores, idx, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    return mx.take_along_axis(idx, order, axis=-1), mx.take_along_axis(vals, order, axis=-1)


def _fast_min_p_top_p_sparse(
    z: mx.array,
    min_p: float,
    top_p: float,
) -> tuple[mx.array, mx.array] | None:
    """Exact sparse `(indices, probs)` for `min_p > 0` and `top_p < 1` without a full-vocab `argsort`.

    Because every token passing `z >= log(min_p)` precedes every token below `log(min_p)` in
    descending order, the full-vocab `top_p` cumulative prior on surviving tokens depends only
    on full-vocab `logsumexp(z)` and the sorted surviving subset.
    """
    vocab = int(z.shape[-1])
    log_min_p = math.log(min_p)
    lse = mx.logsumexp(z, axis=-1, keepdims=True)
    max_keep = int(mx.max(mx.sum((z >= log_min_p).astype(mx.int32), axis=-1)).item())
    if max_keep <= 0 or max_keep > _MIN_P_FAST_CAP or max_keep >= vocab:
        return None
    idx, zk = _topk_descending(z, max_keep)
    prior = mx.cumsum(mx.exp(zk - lse), axis=-1, inclusive=False)
    zk = mx.where((prior < top_p) & (zk >= log_min_p), zk, -mx.inf)
    pk = mx.softmax(zk, axis=-1, precise=True)
    return idx.astype(mx.int32), pk


def nano_probabilities_sparse(
    logits: mx.array,
    temp: float,
    min_p: float,
    top_p: float = 1.0,
    top_k: int = 0,
) -> tuple[mx.array, mx.array]:
    """Return exact sparse `(indices, probs)` matching Nano `top_k` / `top_p` / `min_p` semantics."""
    _validate_sampling(temp, min_p, top_p, top_k)
    lg = logits.astype(mx.float32)
    vocab = int(lg.shape[-1])
    inv_temp = 1.0 / float(temp)

    if 0 < top_k < vocab:
        ordered = False
        top_idx = block_topk_indices(lg, top_k)
        if top_idx is not None:
            ordered = True
            top_vals = mx.take_along_axis(lg, top_idx, axis=-1)
        else:
            top_idx = mx.argpartition(-lg, top_k - 1, axis=-1)[..., :top_k]
            top_vals = mx.take_along_axis(lg, top_idx, axis=-1)
        if top_p < 1.0 and not ordered:
            ord_k = mx.argsort(-top_vals, axis=-1)
            top_idx = mx.take_along_axis(top_idx, ord_k, axis=-1)
            top_vals = mx.take_along_axis(top_vals, ord_k, axis=-1)
        z = (top_vals - mx.max(top_vals, axis=-1, keepdims=True)) * inv_temp
        if top_p < 1.0:
            prior = mx.cumsum(mx.softmax(z, axis=-1, precise=True), axis=-1, inclusive=False)
            z = mx.where(prior < top_p, z, -mx.inf)
        if min_p > 0.0:
            z = mx.where(z >= math.log(min_p), z, -mx.inf)
        probs = mx.softmax(z, axis=-1, precise=True)
        return top_idx.astype(mx.int32), probs

    z = (lg - mx.max(lg, axis=-1, keepdims=True)) * inv_temp
    if min_p > 0.0 and top_p < 1.0:
        fast = _fast_min_p_top_p_sparse(z, min_p, top_p)
        if fast is not None:
            return fast
    dense = nano_probabilities(lg, temp, min_p, top_p, 0)
    idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.int32), lg.shape)
    return idx, dense


def nano_probabilities(
    logits: mx.array,
    temp: float,
    min_p: float,
    top_p: float = 1.0,
    top_k: int = 0,
) -> mx.array:
    """Return dense FP32 probabilities with exact parity to `M5RuntimeMLX` `probabilities(...)`."""
    _validate_sampling(temp, min_p, top_p, top_k)
    lg = logits.astype(mx.float32)
    vocab = int(lg.shape[-1])
    if 0 < top_k < vocab:
        idx, probs = nano_probabilities_sparse(lg, temp, min_p, top_p, top_k)
        return mx.put_along_axis(mx.zeros(lg.shape, dtype=probs.dtype), idx, probs, axis=-1)

    z = (lg - mx.max(lg, axis=-1, keepdims=True)) / float(temp)
    if top_p < 1.0:
        if min_p > 0.0:
            fast = _fast_min_p_top_p_sparse(z, min_p, top_p)
            if fast is not None:
                idx, pk = fast
                return mx.put_along_axis(mx.zeros(lg.shape, dtype=pk.dtype), idx, pk, axis=-1)
        order = mx.argsort(-z, axis=-1)
        z_ord = mx.take_along_axis(z, order, axis=-1)
        prior = mx.cumsum(mx.softmax(z_ord, axis=-1, precise=True), axis=-1, inclusive=False)
        z_ord = mx.where(prior < top_p, z_ord, -mx.inf)
        if min_p > 0.0:
            z_ord = mx.where(z_ord >= math.log(min_p), z_ord, -mx.inf)
        probs_ord = mx.softmax(z_ord, axis=-1, precise=True)
        return mx.put_along_axis(mx.zeros(lg.shape, dtype=probs_ord.dtype), order, probs_ord, axis=-1)

    if min_p > 0.0:
        z = mx.where(z >= math.log(min_p), z, -mx.inf)
    return mx.softmax(z, axis=-1, precise=True)


def sample_nano_token(
    logits: mx.array,
    temp: float = 0.0,
    min_p: float = 0.005,
    top_p: float = 1.0,
    top_k: int = 0,
    *,
    key: mx.array | None = None,
) -> mx.array:
    """Sample a single token ID from a 1D logit vector (avoiding dense 262K allocations when sparse)."""
    lg = logits.astype(mx.float32).reshape(-1)
    if temp <= 0.0:
        return mx.argmax(lg, axis=-1)
    vocab = int(lg.shape[-1])
    if 0 < top_k < vocab:
        idx, probs = nano_probabilities_sparse(lg, temp, min_p, top_p, top_k)
        return idx[draw_token(probs, key)]
    if min_p > 0.0 and top_p < 1.0:
        z = (lg - mx.max(lg, axis=-1, keepdims=True)) / float(temp)
        fast = _fast_min_p_top_p_sparse(z, min_p, top_p)
        if fast is not None:
            idx, probs = fast
            return idx[draw_token(probs, key)]
    probs = nano_probabilities(lg, temp, min_p, top_p, top_k)
    return draw_token(probs, key)


def _embed_ids(runtime: Any, hot_embed: HotEmbedCache | None, ids: Any) -> mx.array:
    if hot_embed is not None:
        return hot_embed.lookup_or_fallback(ids, runtime.embed)
    return runtime.embed(ids)


def _prefill_prompt_optimized(
    runtime: Any,
    prompt: np.ndarray,
    *,
    prompt_cache: Any = None,
    image: Any = None,
    use_mtp: bool = False,
    chunk_size: int = 512,
    checkpoint_prefix: int | None = None,
    hot_embed: HotEmbedCache | None = None,
) -> tuple[mx.array, ModelState, ModelState, int]:
    """Chunked prompt prefill with exact `PromptCache` parity, GPU hot-embed hits, and per-chunk capacity checks."""
    if not len(prompt) or len(prompt) > runtime.config.max_position_embeddings:
        raise ValueError("invalid prompt length")
    if use_mtp and runtime.mtp is None:
        raise ValueError("no MTP companion loaded")
    if image is not None:
        prompt_cache = None

    _check_cancelled()

    cached, snapshot = 0, None
    if prompt_cache is not None:
        cached, snapshot = prompt_cache.match(prompt, (runtime, use_mtp, chunk_size))
    if snapshot is None:
        state, draft, last = ModelState(), ModelState(), None
    else:
        state, draft = snapshot.target.snapshot(), snapshot.draft.snapshot()
        last = snapshot.hidden

    from .model import _next_cache_capacity, _resolve_live_kv_policy

    use_live_kv, live_kv_mode = _resolve_live_kv_policy(len(prompt), prompt_cache)
    arena = getattr(runtime, "cache", None)
    if arena is not None and len(prompt) > 65536 and hasattr(arena, "resize_for_context"):
        arena.resize_for_context(
            len(prompt), kv_compressed=(live_kv_mode if use_live_kv else False)
        )

    features = runtime.image_prompt(prompt, image) if image is not None else None
    state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
    state.live_kv_enabled = use_live_kv
    state.live_kv_mode = live_kv_mode
    window = expert_window(
        chunk_size, getattr(runtime, "cache", None), prompt_len=len(prompt)
    )
    raw_cap_len = min(len(prompt), window + 4096) if use_live_kv else len(prompt)
    target_cap = _next_cache_capacity(raw_cap_len + 256)
    state.min_capacity = max(state.min_capacity, target_cap)
    if use_mtp:
        draft.live_kv_enabled = use_live_kv
        draft.live_kv_mode = live_kv_mode
        draft.min_capacity = max(draft.min_capacity, target_cap)
    checkpoint = checkpoint_prefix if prompt_cache is not None else None

    use_pebble = (
        hasattr(runtime.target, "run_pebble")
        and os.environ.get("LAMQ_M5_PEBBLE_PREFILL", "1") != "0"
    )
    for start, end in prompt_spans(prompt, cached, window, checkpoint=checkpoint):
        chunk_t0 = time.perf_counter()
        span_len = end - start
        if span_len > 8 and use_pebble:
            last_box = [last]
            kv_step = (
                getattr(runtime.mtp, "kv_only_step", runtime.mtp.draft_step)
                if use_mtp
                else None
            )

            def _emb_slab(s0, s1, st=start):
                if features is not None:
                    return features[:, st + s0 : st + s1]
                return _embed_ids(runtime, hot_embed, [prompt[st + s0 : st + s1]])

            def _on_readout(s0, s1, hj):
                if use_mtp:
                    prev_h = last_box[0]
                    if prev_h is not None:
                        ej = _emb_slab(s0, s1)
                        h_in = mx.concatenate([prev_h, hj[:, :-1]], axis=1)
                        kv_step(ej, h_in, draft)
                        del ej, h_in
                    elif (s1 - s0) > 1:
                        ej = _emb_slab(s0 + 1, s1)
                        kv_step(ej, hj[:, :-1], draft)
                        del ej
                last_box[0] = mx.array(hj[:, -1:])
                mx.eval(last_box[0], draft.cache)

            runtime.target.run_pebble(
                span_len,
                state,
                embed_slab=_emb_slab,
                on_readout_slab=_on_readout,
                last_only=True,
            )
            last = last_box[0]
            mx.eval(last, state.cache, draft.cache)
        else:
            x = (
                _embed_ids(runtime, hot_embed, [prompt[start:end]])
                if features is None
                else features[:, start:end]
            )
            h = runtime.target.run(x, state)
            if use_mtp:
                kv_step = getattr(runtime.mtp, "kv_only_step", runtime.mtp.draft_step)
                if last is not None:
                    kv_step(x, mx.concatenate([last, h[:, :-1]], axis=1), draft)
                elif end > 1:
                    kv_step(x[:, 1:], h[:, :-1], draft)
            last = mx.array(h[:, -1:])
            mx.eval(last, state.cache, draft.cache)
        if use_live_kv:
            state.compress_cold_kv()
            if use_mtp:
                draft.compress_cold_kv()
        if prompt_cache is not None and end in (checkpoint, len(prompt)):
            prompt_cache.store(
                prompt[:end], Prefix(state.snapshot(), last, draft.snapshot())
            )
        _check_capacity_step(time.perf_counter() - chunk_t0)

    assert last is not None
    return last, state, draft, cached


def _score_draft_logits(
    runtime: Any,
    draft_head: DraftHead | None,
    hidden: mx.array,
    *,
    pruned: bool = False,
    log_margin: float = 0.0,
) -> mx.array:
    if draft_head is not None:
        if pruned and getattr(draft_head, "_shortlist_cert5p1", None) is not None:
            return draft_head.draft_logits(hidden, pruned=True, log_margin=log_margin)
        return draft_head.draft_logits(hidden)
    return runtime.logits(hidden)


def _score_full_logits(
    runtime: Any,
    draft_head: DraftHead | None,
    hidden: mx.array,
    *,
    pruned: bool = False,
    extra_seeds: list[int] | None = None,
    log_margin: float = 0.0,
) -> mx.array:
    if draft_head is not None:
        if pruned and getattr(draft_head, "_cert5p1", None) is not None:
            return draft_head.full_logits(
                hidden, pruned=True, extra_seeds=extra_seeds, log_margin=log_margin
            )
        return draft_head.full_logits(hidden)
    return runtime.logits(hidden)


def _draft_one_step(
    runtime: Any,
    draft_head: DraftHead | None,
    emb_d: mx.array,
    z_in: mx.array,
    draft_state: ModelState,
    *,
    sampling: bool,
    use_sparse: bool,
    use_subset: bool,
    temp: float,
    min_p: float,
    top_p: float,
    top_k: int,
    next_key: Callable[[], mx.array | None],
    draft_q_idxs: list[mx.array],
    draft_probs: list[mx.array],
    need_conf: bool,
    short_cand_idx: int | None = None,
    short_gate_prob: float = 0.25,
) -> tuple[mx.array, mx.array, mx.array | None, mx.array | None]:
    """Run one MTP step and return `(tok_mx, z_next, conf_mx, short_ok_mx)`."""
    z_next = runtime.mtp.draft_step(emb_d, z_in, draft_state)
    can_prune_d = (short_cand_idx is None) and ((not sampling) or min_p > 0.0)
    d_margin = 0.0 if not sampling else (temp * math.log(min_p) if min_p > 0.0 else 0.0)
    lg_row = _score_draft_logits(
        runtime, draft_head, z_next, pruned=can_prune_d, log_margin=d_margin
    )[0, 0]
    short_ok: mx.array | None = None
    if short_cand_idx is not None:
        short_ok = short_match_gate(
            lg_row,
            short_cand_idx,
            temp=temp if sampling else 0.0,
            top_r=3,
            prob_threshold=short_gate_prob,
        )

    conf_d: mx.array | None = None
    if use_sparse:
        s_vocab = int(lg_row.shape[-1])
        eff_k = min(top_k, s_vocab)
        qi, qp = nano_probabilities_sparse(lg_row, temp, min_p, top_p, eff_k)
        draft_q_idxs.append(qi)
        draft_probs.append(qp)
        draw_pos = draw_token(qp, next_key())
        tok_d = qi[draw_pos]
        if need_conf:
            conf_d = qp[draw_pos]
    elif use_subset:
        q_sub = nano_probabilities(lg_row, temp, min_p, top_p, top_k)
        tok_d = draw_token(q_sub, next_key())
        p_sel = q_sub[tok_d]
        draft_q_idxs.append(p_sel)
        draft_probs.append(q_sub)
        if need_conf:
            conf_d = p_sel
    elif sampling:
        q = nano_probabilities(lg_row, temp, min_p, top_p, top_k)
        draft_probs.append(q)
        tok_d = draw_token(q, next_key())
        if need_conf:
            conf_d = q[tok_d]
    elif need_conf:
        tok_d, conf_d = greedy_top1_and_prob(lg_row)
    else:
        tok_d = mx.argmax(lg_row, axis=-1)
    return tok_d, z_next, conf_d, short_ok


def _draft_mtp_block(
    runtime: Any,
    draft_head: DraftHead | None,
    hot_embed: HotEmbedCache | None,
    token: int,
    h_cur: mx.array,
    draft_state: ModelState,
    *,
    k_base: int,
    max_draft: int,
    eos_id: int | None,
    sampling: bool,
    use_sparse: bool,
    use_subset: bool,
    temp: float,
    min_p: float,
    top_p: float,
    top_k: int,
    next_key: Callable[[], mx.array | None],
    confidence_policy: DraftConfidencePolicy | None,
    short_cand: list[int] | None,
    short_gate_prob: float,
) -> tuple[list[int], mx.array, list[mx.array], list[mx.array], dict[str, bool]]:
    """Run MTP drafting with optional MTP-1 short-match gating, GPU hot-embed chaining, and confidence depth."""
    meta = {
        "short_accepted": False,
        "short_rejected": False,
        "extended": False,
        "early_exit": False,
    }
    draft_ids: list[int] = []
    draft_embs: list[mx.array] = []
    draft_q_idxs: list[mx.array] = []
    draft_probs: list[mx.array] = []

    k_base = max(1, min(k_base, max_draft))
    k_max = min(confidence_policy.max_steps, max_draft) if confidence_policy is not None else k_base
    k_max = max(k_base, k_max)
    need_conf = confidence_policy is not None

    # Validate short-match candidate against draft shortlist before launching step 0.
    short_cand_idx: int | None = None
    if short_cand:
        s_vocab = draft_head.shortlist_size if draft_head is not None else runtime.config.vocab_size
        if 0 <= short_cand[0] < s_vocab:
            short_cand_idx = int(short_cand[0])
        else:
            meta["short_rejected"] = True
            short_cand = None

    # Chained GPU drafting is used for fixed-depth runs with HotEmbedCache; adaptive auto-depth
    # uses per-step confidence checks so early exit avoids wasted verify tokens and SSD reads.
    can_chain = hot_embed is not None and hot_embed.num_rows > 0 and confidence_policy is None
    hot_limit = hot_embed.num_rows if hot_embed is not None else 0

    emb0 = _embed_ids(runtime, hot_embed, [[token]])
    z = h_cur
    start_j = 0
    cum_conf = 1.0
    next_emb: mx.array | None = None
    draft_tok_mxs: list[mx.array] = []
    draft_conf_mxs: list[mx.array] = []

    # Optional MTP-1 gate for short suffix matches (n=5..11): evaluates step 0 once.
    if short_cand is not None and short_cand_idx is not None:
        tok0, z, conf0, short_ok = _draft_one_step(
            runtime,
            draft_head,
            emb0,
            z,
            draft_state,
            sampling=sampling,
            use_sparse=use_sparse,
            use_subset=use_subset,
            temp=temp,
            min_p=min_p,
            top_p=top_p,
            top_k=top_k,
            next_key=next_key,
            draft_q_idxs=draft_q_idxs,
            draft_probs=draft_probs,
            need_conf=need_conf,
            short_cand_idx=short_cand_idx,
            short_gate_prob=short_gate_prob,
        )
        assert short_ok is not None
        to_eval: list[mx.array] = [short_ok, tok0, z]
        if conf0 is not None:
            to_eval.append(conf0)
        mx.eval(*to_eval)
        if bool(short_ok.item()):
            meta["short_accepted"] = True
            rest_embs = _embed_ids(runtime, hot_embed, [short_cand])
            verify_embs = mx.concatenate([emb0, rest_embs], axis=1)
            return list(short_cand), verify_embs, [], [], meta

        # Gate rejected: reuse step 0's exact MTP output with zero wasted work.
        meta["short_rejected"] = True
        draft_embs.append(emb0)
        tok0_int = int(tok0.item())
        next_emb = _embed_ids(runtime, hot_embed, [[tok0_int]])
        if tok0_int == eos_id:
            verify_embs = mx.concatenate([emb0, next_emb], axis=1)
            return [tok0_int], verify_embs, draft_q_idxs, draft_probs, meta

        if not can_chain:
            draft_ids.append(tok0_int)
            if confidence_policy is not None and conf0 is not None:
                p0 = float(conf0.item())
                cum_conf = p0
                if not confidence_policy.should_continue_step(1, p0, cum_conf, max_draft):
                    meta["early_exit"] = 1 < k_base
                    verify_embs = mx.concatenate([emb0, next_emb], axis=1)
                    return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta
            if k_base == 1 and confidence_policy is None:
                verify_embs = mx.concatenate([emb0, next_emb], axis=1)
                return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta
        else:
            draft_tok_mxs.append(tok0)
            if conf0 is not None:
                draft_conf_mxs.append(conf0)
        start_j = 1

    if can_chain:
        assert hot_embed is not None
        clamp_hi = mx.array(hot_limit - 1, dtype=mx.int32)

        def _safe_hot_emb(tok_mx: mx.array) -> mx.array:
            safe = mx.minimum(tok_mx.astype(mx.int32), clamp_hi)
            return hot_embed.lookup_gpu(safe.reshape(1, 1))

        # Stage 1: chain remaining steps up to k_base with zero host syncs between steps.
        cur_emb = emb0 if start_j == 0 else next_emb
        assert cur_emb is not None
        for _ in range(start_j, k_base):
            draft_embs.append(cur_emb)
            tok_d, z, conf_d, _ = _draft_one_step(
                runtime,
                draft_head,
                cur_emb,
                z,
                draft_state,
                sampling=sampling,
                use_sparse=use_sparse,
                use_subset=use_subset,
                temp=temp,
                min_p=min_p,
                top_p=top_p,
                top_k=top_k,
                next_key=next_key,
                draft_q_idxs=draft_q_idxs,
                draft_probs=draft_probs,
                need_conf=need_conf and k_max > k_base,
            )
            draft_tok_mxs.append(tok_d)
            if conf_d is not None:
                draft_conf_mxs.append(conf_d)
            cur_emb = _safe_hot_emb(tok_d)

        emb_last = cur_emb
        verify_embs = mx.concatenate([*draft_embs, emb_last], axis=1)
        draft_stack = mx.stack(draft_tok_mxs)

        extra = 0
        if confidence_policy is not None and k_max > k_base and draft_conf_mxs:
            cum_mx = draft_conf_mxs[0]
            for c_mx in draft_conf_mxs[1:]:
                cum_mx = cum_mx * c_mx
            mx.eval(draft_stack, verify_embs, cum_mx, z, draft_state.cache)
            draft_ids = [int(t) for t in draft_stack.tolist()]
            extra = confidence_policy.extra_steps_for_chained(
                float(cum_mx.item()), len(draft_ids), max_draft
            )
        else:
            mx.eval(draft_stack, verify_embs, draft_state.cache)
            draft_ids = [int(t) for t in draft_stack.tolist()]

        # Validate every drafted token against EOS and HotEmbedCache bounds.
        # Note: if start_j == 1, step 0's embedding was already resolved safely above.
        first_cut: int | None = None
        need_fix_last = False
        for idx, tid in enumerate(draft_ids):
            if eos_id is not None and tid == eos_id:
                first_cut = idx + 1
                if tid >= hot_limit:
                    need_fix_last = True
                break
            if idx >= start_j and tid >= hot_limit:
                # Tokens 0..idx used 100% exact embeddings; only emb(tid) was clamped.
                first_cut = idx + 1
                need_fix_last = True
                break

        if first_cut is not None:
            draft_ids = draft_ids[:first_cut]
            if draft_q_idxs:
                draft_q_idxs = draft_q_idxs[:first_cut]
            if draft_probs:
                draft_probs = draft_probs[:first_cut]
            if need_fix_last:
                last_exact = runtime.embed([[draft_ids[-1]]])
                verify_embs = mx.concatenate([verify_embs[:, :first_cut], last_exact], axis=1)
            else:
                verify_embs = verify_embs[:, : first_cut + 1]
            return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta

        # Stage 2 (high-confidence extension only): chain extra zero-sync steps.
        if extra > 0:
            meta["extended"] = True
            extra_tok_mxs: list[mx.array] = []
            extra_embs: list[mx.array] = []
            cur_emb = emb_last
            for ej in range(extra):
                if ej > 0:
                    extra_embs.append(cur_emb)
                tok_d, z, _, _ = _draft_one_step(
                    runtime,
                    draft_head,
                    cur_emb,
                    z,
                    draft_state,
                    sampling=sampling,
                    use_sparse=use_sparse,
                    use_subset=use_subset,
                    temp=temp,
                    min_p=min_p,
                    top_p=top_p,
                    top_k=top_k,
                    next_key=next_key,
                    draft_q_idxs=draft_q_idxs,
                    draft_probs=draft_probs,
                    need_conf=False,
                )
                extra_tok_mxs.append(tok_d)
                cur_emb = _safe_hot_emb(tok_d)
            emb_final = cur_emb
            verify_embs = mx.concatenate([verify_embs, *extra_embs, emb_final], axis=1)
            extra_stack = mx.stack(extra_tok_mxs)
            mx.eval(extra_stack, verify_embs, draft_state.cache)
            extra_ids = [int(t) for t in extra_stack.tolist()]
            base_n = len(draft_ids)
            draft_ids.extend(extra_ids)

            first_cut = None
            need_fix_last = False
            for idx in range(base_n, len(draft_ids)):
                tid = draft_ids[idx]
                if eos_id is not None and tid == eos_id:
                    first_cut = idx + 1
                    if tid >= hot_limit:
                        need_fix_last = True
                    break
                if tid >= hot_limit:
                    first_cut = idx + 1
                    need_fix_last = True
                    break
            if first_cut is not None:
                draft_ids = draft_ids[:first_cut]
                if draft_q_idxs:
                    draft_q_idxs = draft_q_idxs[:first_cut]
                if draft_probs:
                    draft_probs = draft_probs[:first_cut]
                if need_fix_last:
                    last_exact = runtime.embed([[draft_ids[-1]]])
                    verify_embs = mx.concatenate([verify_embs[:, :first_cut], last_exact], axis=1)
                else:
                    verify_embs = verify_embs[:, : first_cut + 1]
        return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta

    # Per-step sync path (when HotEmbedCache is disabled): supports zero-extra-sync early exit and extension.
    cur_emb = emb0 if start_j == 0 else next_emb
    assert cur_emb is not None
    for j in range(start_j, k_max):
        draft_embs.append(cur_emb)
        tok_d, z, conf_d, _ = _draft_one_step(
            runtime,
            draft_head,
            cur_emb,
            z,
            draft_state,
            sampling=sampling,
            use_sparse=use_sparse,
            use_subset=use_subset,
            temp=temp,
            min_p=min_p,
            top_p=top_p,
            top_k=top_k,
            next_key=next_key,
            draft_q_idxs=draft_q_idxs,
            draft_probs=draft_probs,
            need_conf=need_conf,
        )
        step_eval: list[mx.array] = [tok_d, z]
        if conf_d is not None:
            step_eval.append(conf_d)
        mx.eval(*step_eval, draft_state.cache)
        tid = int(tok_d.item())
        draft_ids.append(tid)
        cur_emb = _embed_ids(runtime, hot_embed, [[tid]])
        if eos_id is not None and tid == eos_id:
            break
        step_done = j + 1
        if confidence_policy is not None and conf_d is not None:
            p_j = float(conf_d.item())
            cum_conf *= p_j
            if not confidence_policy.should_continue_step(step_done, p_j, cum_conf, max_draft):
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

    verify_embs = mx.concatenate([*draft_embs, cur_emb], axis=1)
    return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta


def _verify_and_commit(
    runtime: Any,
    state: ModelState,
    candidates: list[int],
    candidate_embs: mx.array,
) -> tuple[mx.array, ModelState, bool, dict[str, mx.array]]:
    """Run target forward on `candidate_embs` with O(1) GDP journaling and in-place DSA KV donation."""
    c = runtime.config
    has_gdp = any(kind == "M" for _, kind, _ in c.blocks)
    can_journal = (
        len(candidates) <= 16
        and (c.key_dim, c.value_dim, c.kernel, c.norm_eps, c.decay_floor)
        == (128, 64, 4, 1e-5, None)
    )
    # Keep a lightweight backup of fixed-size GDP states (~24 MiB) while transferring
    # ownership of append-only DSA KV buffers so MLX donates 128K-256K caches in-place.
    gdp_backup: dict[str, mx.array] = {}
    if has_gdp:
        for k, v in state.cache.items():
            if not k.endswith(
                (
                    ".attention.k",
                    ".attention.k.scale",
                    ".attention.v",
                    ".attention.v.scale",
                    ".indexer.",
                    ".indexer..scale",
                )
            ):
                gdp_backup[k] = v
    work = ModelState(
        state.position,
        state.cache,
        journal={} if (has_gdp and can_journal) else None,
        mixer_chunk=state.mixer_chunk,
        live_kv=state.live_kv,
        live_idx=state.live_idx,
        live_q_cov=state.live_q_cov,
        live_kv_enabled=state.live_kv_enabled,
        live_kv_mode=state.live_kv_mode,
    )
    state.cache = {}
    check = runtime.target.run(candidate_embs, work)
    return check, work, has_gdp, gdp_backup


def _commit_verified_state(
    runtime: Any,
    state: ModelState,
    work: ModelState,
    candidates: list[int],
    candidate_embs: mx.array,
    count: int,
    check: mx.array,
    *,
    has_gdp: bool,
    gdp_backup: dict[str, mx.array],
) -> tuple[mx.array, ModelState]:
    """Commit `count` verified tokens cleanly, rolling back GDP state via O(1) journal or exact replay."""
    if count != len(candidates):
        if not has_gdp:
            work.position = state.position + count
        elif work.journal:
            work.position = state.position + count
            for name, history in work.journal.items():
                if isinstance(history, tuple) and history[0] == "delta":
                    _, old_st, flog, klog, elog = history
                    work.cache[name] = metal.gdp_replay_deltas(
                        old_st, flog, klog, elog, count
                    )
                elif isinstance(history, tuple) and history[0] == "win_delta":
                    _, old_win, wlog = history
                    work.cache[name] = mx.contiguous(
                        mx.concatenate(
                            [old_win, wlog[:count].swapaxes(0, 1)], axis=1
                        )[:, count:]
                    )
                else:
                    work.cache[name] = history[count - 1]
        else:
            # Append-only DSA caches only need the logical cursor rewound; restore GDP states and replay.
            work.journal = None
            work.position = state.position
            work.cache.update(gdp_backup)
            replay = runtime.target.run(candidate_embs[:, :count], work)
            return replay, work
    work.journal = None
    return check[:, :count], work


def generate_optimized(
    runtime: Any,
    prompt: Any,
    max_tokens: int,
    *,
    eos_id: int | None = None,
    image: Any = None,
    temp: float = 0.0,
    min_p: float = 0.005,
    top_p: float = 1.0,
    top_k: int = 0,
    speculative: bool | None = None,
    seed: int | None = None,
    prompt_cache: Any = None,
    checkpoint_prefix: int | None = None,
    chunk_size: int = 512,
    draft_steps: int | None = None,
    use_prompt_lookup: bool = True,
    max_lookup: int = 15,
    draft_head: DraftHead | None = None,
    hot_embed: HotEmbedCache | None = None,
    stats_out: dict[str, Any] | None = None,
) -> Iterator[int]:
    """Yield generated token IDs with PromptLookup, shortlist DraftHead, chained MTP, and lossless verification."""
    if temp < 0 or not math.isfinite(temp) or not 0 <= min_p <= 1:
        raise ValueError("expected finite temperature >= 0 and 0 <= min_p <= 1")
    if not 0 < top_p <= 1 or type(top_k) is not int or top_k < 0:
        raise ValueError("expected 0 < top_p <= 1 and nonnegative integer top_k")
    if draft_steps is not None and (type(draft_steps) is not int or draft_steps < 0):
        raise ValueError("expected nonnegative integer draft_steps")

    use_mtp = runtime.mtp is not None if speculative is None else bool(speculative)
    if draft_steps == 0:
        use_mtp = False
    if use_mtp and runtime.mtp is None:
        raise ValueError("no MTP companion loaded")

    prompt_arr = np.asarray(prompt, dtype=np.int64).reshape(-1)
    if len(prompt_arr) > runtime.config.max_position_embeddings:
        raise ValueError("prompt exceeds context capacity")

    stats = GenerationStats(prompt_tokens=len(prompt_arr))
    runtime.stats = stats
    remaining = min(int(max_tokens), runtime.config.max_position_embeddings - len(prompt_arr))
    if remaining <= 0:
        return

    sampling = temp > 0.0
    rng_key = (
        mx.random.key(int(seed) & ((1 << 64) - 1))
        if sampling and seed is not None
        else None
    )

    def next_key() -> mx.array | None:
        nonlocal rng_key
        if rng_key is None:
            return None
        rng_key, draw_key = mx.random.split(rng_key)
        return draw_key

    active_draft_head = draft_head if draft_head is not None else getattr(runtime, "draft_head", None)
    if active_draft_head is None and use_mtp:
        active_draft_head = DraftHead.from_runtime(runtime)
    active_hot_embed = hot_embed if hot_embed is not None else getattr(runtime, "hot_embed", None)

    vocab_size = int(runtime.config.vocab_size)
    use_sparse = sampling and 0 < top_k < vocab_size and (2.0**-126 <= temp <= 2.0**126)
    use_subset = (
        sampling
        and not use_sparse
        and active_draft_head is not None
        and active_draft_head.is_shortlisted
    )

    auto_depth = draft_steps is None
    base_steps = (
        min(3, max(1, int(runtime.config.mtp_depth)))
        if auto_depth
        else max(1, int(draft_steps))
    )
    confidence_policy = (
        DraftConfidencePolicy(
            base_steps=base_steps,
            max_steps=min(5, max(base_steps, 5)),
            extend_cum_threshold=0.75,
            extend_step_threshold=0.80,
            early_exit_step_threshold=0.25,
            early_exit_cum_threshold=0.20,
        )
        if (auto_depth and use_mtp and base_steps >= 2)
        else None
    )

    use_lookup = bool(use_prompt_lookup) and image is None and max_lookup > 0
    lookup: PromptLookup | None = None
    lookup_checks = 0
    lookup_matches = 0
    lookup_steps = min(max_lookup, 7)
    lookup_streak = 0
    short_lookup_checks = 0
    short_lookup_matches = 0
    mtp_blocks = 0
    mtp_early_exits = 0
    mtp_extended_blocks = 0

    prefill_t0 = time.perf_counter()
    h, state, draft_state, stats.cached_tokens = _prefill_prompt_optimized(
        runtime,
        prompt_arr,
        prompt_cache=prompt_cache,
        image=image,
        use_mtp=use_mtp,
        chunk_size=chunk_size,
        checkpoint_prefix=checkpoint_prefix,
        hot_embed=active_hot_embed,
    )
    can_prune_full = (not sampling) or (min_p > 0.0)
    full_margin = 0.0 if not sampling else (temp * math.log(min_p) if min_p > 0.0 else 0.0)
    root_logits = _score_full_logits(
        runtime, active_draft_head, h, pruned=can_prune_full, log_margin=full_margin
    )[0, 0]
    root = sample_nano_token(root_logits, temp, min_p, top_p, top_k, key=next_key())
    mx.eval(root, draft_state.cache)
    token = int(root.item())
    stats.prefill_seconds = time.perf_counter() - prefill_t0
    stats.generated = 1
    remaining -= 1

    if use_lookup:
        lookup = PromptLookup(prompt_arr.tolist(), remaining + 1)
        lookup.push([token])

    try:
        yield token
        while remaining > 0 and token != eos_id:
            cycle_t0 = time.perf_counter()
            _check_cancelled()

            # Single-token fallback when only 1 token remains or neither MTP nor lookup can propose.
            if remaining == 1 or (not use_mtp and lookup is None):
                emb = _embed_ids(runtime, active_hot_embed, [[token]])
                h = runtime.target.run(emb, state)
                lg = _score_full_logits(
                    runtime, active_draft_head, h, pruned=can_prune_full, log_margin=full_margin
                )[0, 0]
                choice = sample_nano_token(lg, temp, min_p, top_p, top_k, key=next_key())
                mx.eval(choice, state.cache)
                produced = [int(choice.item())]
            else:
                mark = draft_state.position
                max_prop = remaining - 1
                was_cooling = bool(lookup is not None and lookup.in_cooldown)
                long_limit = min(max_prop, max_lookup)
                guesses = lookup.propose(long_limit) if (lookup is not None and long_limit >= 1) else []
                if guesses and lookup is not None and lookup.last_match_len < 20 and len(guesses) > lookup_steps:
                    guesses = guesses[:lookup_steps]
                from_history = bool(guesses)
                from_short_history = False
                draft_q_idxs: list[mx.array] = []
                draft_probs: list[mx.array] = []

                if from_history:
                    if eos_id is not None and eos_id in guesses:
                        guesses = guesses[: guesses.index(eos_id) + 1]
                    lookup_checks += 1
                    candidates = [token, *guesses]
                    candidate_embs = _embed_ids(runtime, active_hot_embed, [candidates])
                elif not use_mtp:
                    # No long lookup hit and no MTP companion: single target decode step.
                    emb = _embed_ids(runtime, active_hot_embed, [[token]])
                    h = runtime.target.run(emb, state)
                    lg = _score_full_logits(
                        runtime, active_draft_head, h, pruned=can_prune_full, log_margin=full_margin
                    )[0, 0]
                    choice = sample_nano_token(lg, temp, min_p, top_p, top_k, key=next_key())
                    mx.eval(choice, state.cache)
                    produced = [int(choice.item())]
                    stats.decode_seconds += time.perf_counter() - cycle_t0
                    tok_out = produced[0]
                    stats.generated += 1
                    remaining -= 1
                    if lookup is not None:
                        lookup.push([tok_out])
                    token = tok_out
                    yield token
                    if token == eos_id or remaining <= 0:
                        return
                    _check_capacity_step(time.perf_counter() - cycle_t0)
                    continue
                else:
                    short_cand: list[int] | None = None
                    short_gate_prob = 0.25
                    if lookup is not None and not was_cooling and max_prop >= 4:
                        s_lim = min(max_prop, min(max_lookup, 7))
                        short_cand = lookup.propose_short(s_lim)
                        if short_cand:
                            matched = lookup.last_short_match_len
                            if matched >= 8:
                                short_gate_prob = 0.15
                            else:
                                short_cand = short_cand[: min(5, len(short_cand))]
                            if eos_id is not None and eos_id in short_cand:
                                short_cand = short_cand[: short_cand.index(eos_id) + 1]

                    guesses, candidate_embs, draft_q_idxs, draft_probs, dmeta = _draft_mtp_block(
                        runtime,
                        active_draft_head,
                        active_hot_embed,
                        token,
                        h,
                        draft_state,
                        k_base=base_steps,
                        max_draft=max_prop,
                        eos_id=eos_id,
                        sampling=sampling,
                        use_sparse=use_sparse,
                        use_subset=use_subset,
                        temp=temp,
                        min_p=min_p,
                        top_p=top_p,
                        top_k=top_k,
                        next_key=next_key,
                        confidence_policy=confidence_policy,
                        short_cand=short_cand,
                        short_gate_prob=short_gate_prob,
                    )
                    if dmeta["short_accepted"]:
                        assert lookup is not None
                        lookup.confirm_short()
                        from_short_history = True
                        short_lookup_checks += 1
                        lookup_checks += 1
                    else:
                        if dmeta["short_rejected"] and lookup is not None:
                            lookup.reject_short()
                        mtp_blocks += 1
                        if dmeta["early_exit"]:
                            mtp_early_exits += 1
                        if dmeta["extended"]:
                            mtp_extended_blocks += 1
                    candidates = [token, *guesses]

                depth = len(guesses)
                is_lookup_proposal = from_history or from_short_history
                check, work, has_gdp, gdp_backup = _verify_and_commit(
                    runtime, state, candidates, candidate_embs
                )
                v_logits = _score_full_logits(
                    runtime,
                    active_draft_head,
                    check,
                    pruned=can_prune_full,
                    extra_seeds=guesses,
                    log_margin=full_margin,
                )[0]

                if not sampling:
                    winners = mx.argmax(v_logits, axis=-1)
                    mx.eval(winners, work.cache)
                    predictions = winners.tolist()
                    accepted = next(
                        (i for i, g in enumerate(guesses) if g != predictions[i]), depth
                    )
                    produced = guesses[:accepted] + [int(predictions[accepted])]
                else:
                    props_mx = mx.array(guesses, dtype=mx.int32)
                    if is_lookup_proposal:
                        if use_sparse:
                            pi, pp = nano_probabilities_sparse(v_logits, temp, min_p, top_p, top_k)
                            produced, accepted = verify_deterministic_sparse(
                                props_mx, pi, pp, key=next_key()
                            )
                        else:
                            p = nano_probabilities(v_logits, temp, min_p, top_p, top_k)
                            produced, accepted = verify_deterministic(
                                props_mx, p, key=next_key()
                            )
                    elif use_sparse:
                        pi, pp = nano_probabilities_sparse(v_logits, temp, min_p, top_p, top_k)
                        produced, accepted = verify_sampled_sparse(
                            props_mx,
                            mx.stack(draft_q_idxs),
                            mx.stack(draft_probs),
                            pi,
                            pp,
                            key=next_key(),
                        )
                    elif use_subset:
                        assert active_draft_head is not None
                        p = nano_probabilities(v_logits, temp, min_p, top_p, top_k)
                        produced, accepted = verify_sampled_subset(
                            props_mx,
                            mx.stack(draft_q_idxs),
                            mx.stack(draft_probs),
                            active_draft_head.draft_vocab_ids,
                            p,
                            key=next_key(),
                        )
                    else:
                        p = nano_probabilities(v_logits, temp, min_p, top_p, top_k)
                        produced, accepted = verify_sampled(
                            props_mx, mx.stack(draft_probs), p, key=next_key()
                        )
                    mx.eval(work.cache)

                stats.blocks += 1
                stats.proposed += depth
                stats.accepted += accepted

                if from_history:
                    assert lookup is not None
                    lookup_matches += accepted
                    if accepted == depth:
                        if depth >= 11:
                            lookup_streak += 1
                            lookup_steps = min(max_lookup, 15)
                        elif depth >= 7:
                            lookup_streak += 1
                            lookup_steps = min(max_lookup, 11) if lookup_streak >= 2 else min(max_lookup, 7)
                        else:
                            lookup_streak = 0
                            lookup_steps = min(max_lookup, 7)
                    else:
                        lookup_streak = 0
                        lookup_steps = min(max_lookup, 7)
                        if accepted < min(base_steps, (depth + 1) // 2):
                            lookup.reject()
                elif from_short_history:
                    assert lookup is not None
                    short_lookup_matches += accepted
                    lookup_matches += accepted
                    if accepted == depth:
                        lookup_streak = 1 if depth >= 7 else 0
                        lookup_steps = min(max_lookup, 7)
                    else:
                        lookup_streak = 0
                        lookup_steps = min(max_lookup, 7)
                        if accepted < 2:
                            lookup.reject()

                prev_h = h
                count = accepted + 1
                check, state = _commit_verified_state(
                    runtime,
                    state,
                    work,
                    candidates,
                    candidate_embs,
                    count,
                    check,
                    has_gdp=has_gdp,
                    gdp_backup=gdp_backup,
                )

                if use_mtp:
                    kv_step = getattr(runtime.mtp, "kv_only_step", runtime.mtp.draft_step)
                    if from_history:
                        # Long lookup skipped MTP during proposal: feed all `count` committed pairs now.
                        mtp_h = (
                            prev_h
                            if count == 1
                            else mx.concatenate([prev_h, check[:, :accepted]], axis=1)
                        )
                        kv_step(candidate_embs[:, :count], mtp_h, draft_state)
                    else:
                        # Step 0 already used `(emb(token), prev_h)`; overwrite only accepted tail with true target hidden states.
                        draft_state.position = mark + 1
                        if accepted > 0:
                            kv_step(
                                candidate_embs[:, 1:count],
                                check[:, :accepted],
                                draft_state,
                            )
                h = check[:, -1:]

            cycle_s = time.perf_counter() - cycle_t0
            stats.decode_seconds += cycle_s
            emitted_this_cycle: list[int] = []
            for tok_out in produced:
                token = int(tok_out)
                stats.generated += 1
                remaining -= 1
                emitted_this_cycle.append(token)
                yield token
                if token == eos_id or remaining <= 0:
                    return
            if lookup is not None and emitted_this_cycle:
                lookup.push(emitted_this_cycle)
            _check_capacity_step(cycle_s)
    finally:
        if stats_out is not None:
            stats_out.update(
                {
                    "prompt_tokens": stats.prompt_tokens,
                    "cached_tokens": stats.cached_tokens,
                    "generated": stats.generated,
                    "prefill_seconds": stats.prefill_seconds,
                    "decode_seconds": stats.decode_seconds,
                    "blocks": stats.blocks,
                    "proposed": stats.proposed,
                    "accepted": stats.accepted,
                    "tokens_per_check": (
                        (1.0 + stats.accepted / stats.blocks) if stats.blocks > 0 else 1.0
                    ),
                    "lookup_checks": lookup_checks,
                    "lookup_matches": lookup_matches,
                    "short_lookup_checks": short_lookup_checks,
                    "short_lookup_matches": short_lookup_matches,
                    "mtp_blocks": mtp_blocks,
                    "mtp_early_exits": mtp_early_exits,
                    "mtp_extended_blocks": mtp_extended_blocks,
                }
            )


__all__ = [
    "generate_optimized",
    "nano_probabilities",
    "nano_probabilities_sparse",
    "sample_nano_token",
]
