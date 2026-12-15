"""Streaming generation and speculative MTP/Eagle-3 decode loop for Qwen4 MLX."""
from __future__ import annotations

import json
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
    DraftConfidencePolicy,
    draw_token as _draw_token,
    greedy_top1_and_prob as _greedy_top1_and_prob,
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
) -> tuple[mx.array, mx.array | None, mx.array, mx.array | None, mx.array | None, mx.array | None]:
    """Execute one speculative draft step and return `(tok, local_idx, h_next, d_vids, conf, short_ok)`."""
    d_vids: mx.array | None = None
    local_d: mx.array | None = None
    conf_d: mx.array | None = None
    short_ok: mx.array | None = None
    if use_draft_vocab:
        if wide:
            mixed_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv, logits=None)
        else:
            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
            mixed_d = h_d
        lg_d, d_vids = model.lm_head.draft_logits(mixed_d)
        lg_row = lg_d[0, 0]
        if short_cand_local_idx is not None:
            short_ok = _short_match_gate(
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
        if short_cand_local_idx is not None:
            short_ok = _short_match_gate(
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
        elif need_conf:
            tok_d, conf_d = _greedy_top1_and_prob(lg_row)
        else:
            tok_d = mx.argmax(lg_row)
    return tok_d, local_d, h_d, d_vids, conf_d, short_ok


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
    confidence_policy: DraftConfidencePolicy | None = None,
    short_cand: list[int] | None = None,
    short_gate_prob: float = 0.25,
):
    """Run learned MTP drafting with optional MTP-1 short-suffix gating and 2-stage confidence adaptation."""
    draft_ids: list[int] = []
    draft_probs: list[mx.array] = []
    draft_q_idxs: list[mx.array] = []
    draft_embs: list[mx.array] = []
    draft_vids: mx.array | None = None
    use_draft_vocab = model.lm_head.can_draft_vocab and (not sampling or use_sparse_samp or use_subset_samp)
    h_d = h_cur
    gpu_embed = model.embed._gpu_dense is not None
    draft_cache = model.get_draft_embed_cache() if (not gpu_embed and use_draft_vocab) else None
    # Materialize large (>=32K) BF16 drafter KV caches between draft steps so MLX donates
    # the 64-512 MB buffer in-place instead of copy-on-writing across chained steps.
    sync_dkv = wide and getattr(d_kv, "cap", 0) >= 32768
    per_step_sync = sync_dkv or (not gpu_embed and draft_cache is None)
    if sync_dkv:
        pending_d = [a for a in d_kv.pending_arrays() if a is not None]
        if pending_d:
            mx.eval(*pending_d)

    k_base = min(k_d, remaining)
    k_max = min(confidence_policy.max_steps, remaining) if confidence_policy is not None else k_base
    need_conf = confidence_policy is not None
    meta = {"short_accepted": False, "short_rejected": False, "extended": False, "early_exit": False}

    # Resolve short-suffix candidate against the active draft vocabulary before running step 0.
    short_local_idx: int | None = None
    if short_cand:
        if use_draft_vocab:
            id_map = _draft_vocab_id_map(model, draft_cache)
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

    start_j = 0
    cum_conf_val = 1.0

    # Optional MTP-1 gate for shorter suffix matches (n=5..11): evaluate step 0 once.
    if short_cand is not None and short_local_idx is not None:
        emb0 = _next_emb()
        tok_d, local_d, h_d, d_vids, conf_d, short_ok = _draft_one_step(
            model, drafter, d_kv, emb0, h_d,
            wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
            use_subset_samp=use_subset_samp, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
            next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
            need_conf=need_conf, short_cand_local_idx=short_local_idx, short_gate_prob=short_gate_prob,
        )
        assert short_ok is not None
        to_eval: list[mx.array] = [short_ok, tok_d, h_d]
        if conf_d is not None:
            to_eval.append(conf_d)
        if draft_cache is not None:
            assert local_d is not None and draft_emb_table is not None
            emb_next = draft_emb_table[local_d].reshape(1, 1, -1)
            to_eval.append(emb_next)
        if sync_dkv:
            to_eval.extend(a for a in d_kv.pending_arrays() if a is not None)
        mx.eval(*to_eval)
        if bool(short_ok.item()):
            meta["short_accepted"] = True
            if gpu_embed:
                rest_embs = model.embed.lookup_gpu(mx.array([short_cand], dtype=mx.int32))
            else:
                rest_embs = model.embed.lookup_np(np.array([short_cand], dtype=np.int64))
            verify_embs = mx.concatenate([emb0, rest_embs], axis=1)
            return list(short_cand), verify_embs, [], [], None, meta
        # Gate rejected: reuse step 0's output with zero wasted MTP compute.
        meta["short_rejected"] = True
        draft_embs.append(emb0)
        if d_vids is not None:
            draft_vids = d_vids
        if per_step_sync:
            t_d = int(tok_d.item())
            draft_ids.append(t_d)
            if gpu_embed:
                t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
            if confidence_policy is not None and conf_d is not None:
                p0 = float(conf_d.item())
                cum_conf_val = p0
                if not confidence_policy.should_continue_step(1, p0, cum_conf_val, remaining):
                    meta["early_exit"] = 1 < k_base
                    emb_last = _next_emb()
                    verify_embs = mx.concatenate([*draft_embs, emb_last], axis=1)
                    return draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, meta
        else:
            draft_tok_mxs.append(tok_d)
            if conf_d is not None:
                draft_conf_mxs.append(conf_d)
            if gpu_embed:
                t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
        if wide and k_max > 1:
            d_kv.mark_anchor()
        start_j = 1

    if not per_step_sync:
        # Stage 1 (whole-RAM short ctx <32K): chain base k_base steps with ZERO per-step host syncs.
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

    # Per-step sync path (long ctx >=32K with sync_dkv=True, or Split-MoE / host-backed embeddings):
    # per-step mx.eval already runs, so support zero-extra-sync early exit (K=1..2) AND extension (K=4..6).
    for j in range(start_j, k_max):
        emb_d = _next_emb()
        draft_embs.append(emb_d)
        tok_d, local_d, h_d, d_vids, conf_d, _ = _draft_one_step(
            model, drafter, d_kv, emb_d, h_d,
            wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
            use_subset_samp=use_subset_samp, sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
            next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
            need_conf=need_conf,
        )
        if d_vids is not None:
            draft_vids = d_vids
        if wide and j == 0 and k_max > 1:
            d_kv.mark_anchor()
        step_eval: list[mx.array] = [tok_d, h_d]
        if conf_d is not None:
            step_eval.append(conf_d)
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
        draft_ids.append(t_d)
        if confidence_policy is not None and conf_d is not None:
            p_j = float(conf_d.item())
            cum_conf_val *= p_j
            step_done = j + 1
            if not confidence_policy.should_continue_step(step_done, p_j, cum_conf_val, remaining):
                if step_done < k_base:
                    meta["early_exit"] = True
                elif step_done > k_base:
                    meta["extended"] = True
                break
        elif j + 1 >= k_base:
            break
    else:
        if len(draft_ids) > k_base:
            meta["extended"] = True

    emb_last = _next_emb()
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
    # Retain automatic prompt lookup when auto mode or explicit default learned depth is active.
    use_prompt_lookup = (
        (auto_depth or (drafter is not None and draft_steps == default_steps))
        and image_embeds is None
        and position_ids_3d is None
        and (wide or is_dflash2)
    )
    confidence_policy = (
        DraftConfidencePolicy(
            base_steps=draft_steps,
            max_steps=6,
            extend_cum_threshold=0.78 if model.is_split else 0.72,
            extend_high_threshold=0.88 if model.is_split else 0.85,
            extend_step_threshold=0.80 if model.is_split else 0.75,
            early_exit_step_threshold=0.30 if model.is_split else 0.25,
            early_exit_cum_threshold=0.25 if model.is_split else 0.20,
        )
        if (auto_depth and wide and draft_steps >= 2)
        else None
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
        if reused < n - 1:
            model.prefill(
                prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv, output_head=False,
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
            if getattr(d_kv, "cap", 0) >= 32768:
                # Finish large (>=32K) drafter KV writes so the next cycle donates in-place.
                mx.eval(*pending_d)
            else:
                # Submit accepted writes before the host consumes the next block.
                mx.async_eval(*pending_d)
        return new_h_cur

    t_dec: float | None = None
    decode_tokens = 0
    verify_calls = 0
    lookup_checks = 0
    lookup_matches = 0
    short_lookup_checks = 0
    short_lookup_matches = 0
    mtp_extended_blocks = 0
    mtp_early_exits = 0
    lookup: PromptLookup | None = None
    prev_cache_limit: int | None = None
    low_ram = 0 < apple_silicon_memory_bytes() < HIGH_RAM_BYTES

    def _cap_long_ctx_buffer_cache() -> None:
        nonlocal prev_cache_limit
        if not low_ram or prev_cache_limit is not None or cache.cap < 65536:
            return
        limit = 256 << 20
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
        max_lookup_steps = 15
        if lookup:
            lookup.push([next_id])

        while generated < max_tokens:
            _cap_long_ctx_buffer_cache()
            step_t0 = time.perf_counter()
            remaining = max_tokens - generated
            cur_draft_steps = adaptive_depth.depth if adaptive_depth is not None else draft_steps
            k_d = min(cur_draft_steps, remaining) if drafter is not None else 0
            if k_d <= 0:
                prev_tok = next_id
                step_np = np.array([[prev_tok]], dtype=np.int64)
                step_in = mx.array(step_np, dtype=mx.int32)
                logits = model(step_in, cache=cache, ids_np=step_np)
                if cache_active:
                    cached_tokens.append(prev_tok)
                    _maybe_capture_checkpoint()
                next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())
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
                draft_vids: mx.array | None = None
                dflash_q_idxs: mx.array | None = None
                dflash_q_probs: mx.array | None = None
                dflash_anc_emb: mx.array | None = None
                if from_history:
                    k_d = len(draft_ids)
                    lookup_checks += 1
                elif is_dflash2:
                    lookup_steps = draft_steps
                    lookup_k7_streak = 0
                    short_cand: list[int] | None = None
                    short_gate_prob = 0.25
                    if lookup is not None and not was_cooling and remaining >= 4:
                        short_cand = lookup.propose_short(min(7, remaining))
                        if short_cand:
                            if lookup.last_short_match_len >= 8:
                                short_gate_prob = 0.15
                            else:
                                short_cand = short_cand[:5]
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
                        meta_out=df_meta,
                    )
                    if df_meta.get("short_accepted"):
                        assert lookup is not None
                        lookup.confirm_short()
                        from_short_history = True
                        short_lookup_checks += 1
                        lookup_checks += 1
                    elif df_meta.get("short_rejected") and lookup is not None:
                        lookup.reject_short()
                    k_d = len(draft_ids)
                else:
                    lookup_steps = draft_steps
                    lookup_k7_streak = 0
                    short_cand: list[int] | None = None
                    short_gate_prob = 0.25
                    if lookup is not None and not was_cooling and remaining >= 4:
                        short_cand = lookup.propose_short(min(7, remaining))
                        if short_cand:
                            if lookup.last_short_match_len >= 8:
                                short_gate_prob = 0.15
                            else:
                                short_cand = short_cand[:5]
                    draft_ids, verify_embs, draft_q_idxs, draft_probs, draft_vids, draft_meta = _draft_block(
                        model, drafter, d_kv, next_id, h_cur, k_d,
                        remaining=remaining, wide=wide, sampling=sampling, use_sparse_samp=use_sparse_samp,
                        use_subset_samp=use_subset_samp, temp=temp, top_p=top_p, top_k=top_k,
                        next_key=next_key, confidence_policy=confidence_policy,
                        short_cand=short_cand, short_gate_prob=short_gate_prob,
                    )
                    k_d = len(draft_ids)
                    if draft_meta["short_accepted"]:
                        assert lookup is not None
                        lookup.confirm_short()
                        from_short_history = True
                        short_lookup_checks += 1
                        lookup_checks += 1
                    else:
                        if draft_meta["short_rejected"] and lookup is not None:
                            lookup.reject_short()
                        if draft_meta["extended"]:
                            mtp_extended_blocks += 1
                        elif draft_meta["early_exit"]:
                            mtp_early_exits += 1
                is_lookup_proposal = from_history or from_short_history
                start_pos = cache.seen_tokens
                verify_ids = [next_id] + draft_ids
                v_np = np.array([verify_ids], dtype=np.int64)
                v_in = mx.array(v_np, dtype=mx.int32)
                if from_history:
                    verify_embs = (
                        model.embed.lookup_gpu(v_in)
                        if model.embed._gpu_dense is not None
                        else model.embed.lookup_np(v_np)
                    )
                elif is_dflash2:
                    assert dflash_anc_emb is not None
                    if draft_ids:
                        d_embs = (
                            model.embed.lookup_gpu(v_in[:, 1:])
                            if model.embed._gpu_dense is not None
                            else model.embed.lookup_np(v_np[:, 1:])
                        )
                        verify_embs = mx.concatenate([dflash_anc_emb, d_embs], axis=1)
                    else:
                        verify_embs = dflash_anc_emb
                cache_sync_ok = False
                # Preserve 4-row greedy rounding on wide lookup tiles; sampled & DFlash2 runs skip redundant tiling.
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
                verify_calls += 1
                if is_lookup_proposal and sampling:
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
                        h_cur = _sync_verified_state(
                            n_keep, start_pos, verify_ids, verify_embs, v_h,
                            from_history=from_history, d_base=d_base, prev_h_cur=h_cur,
                        )
                        cached_tokens.extend(verify_ids[:n_keep])
                        cache_sync_ok = True
                    yield emit
                    break
                n_keep = n_match + 1
                h_cur = _sync_verified_state(
                    n_keep, start_pos, verify_ids, verify_embs, v_h,
                    from_history=from_history, d_base=d_base, prev_h_cur=h_cur,
                )
                if adaptive_depth is not None and not is_lookup_proposal and k_d == cur_draft_steps:
                    adaptive_depth.record(cur_draft_steps, n_match, len(emit), time.perf_counter() - step_t0)
                if cache_active:
                    cached_tokens.extend(verify_ids[:n_keep])
                    cache_sync_ok = True
                    _maybe_capture_checkpoint()
                if lookup:
                    lookup.push(emit)

                yield emit
                cap_ctrl = current_capacity_controller()
                if cap_ctrl is not None and generated < max_tokens:
                    cap_ctrl.pace(
                        time.perf_counter() - step_t0,
                        sync_fn=(lambda: mx.eval(*d_kv.pending_arrays())) if (wide or is_dflash2) else None,
                    )
    finally:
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
                "mtp_extended_blocks": mtp_extended_blocks,
                "mtp_early_exits": mtp_early_exits,
                "decode_tokens": decode_tokens,
                "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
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
