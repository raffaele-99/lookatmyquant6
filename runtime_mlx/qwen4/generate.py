"""Streaming generation and speculative MTP/Eagle-3 decode loop for Qwen4 MLX."""
from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator

import mlx.core as mx
import numpy as np

from ..common.speculative import (
    draw_token as _draw_token,
    sample_next_mx as _sample_next_mx,
    sampling_probs as _sampling_probs,
    sparse_topk_probs as _sparse_topk_probs,
    verify_sampled as _verify_sampled,
    verify_sampled_sparse as _verify_sampled_sparse,
)
from ..vision_common import IMAGE_TOKEN_ID
from .prompt_cache import Qwen4PromptCache, _qwen4_disk_fingerprint

if TYPE_CHECKING:
    from .drafter import Qwen4DrafterMLX
    from .model import Qwen4MLXModel
    from .mtp import Qwen4NativeMTPMLX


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
    sampling: bool,
    temp: float,
    top_p: float,
    top_k: int,
    next_key: Callable[[], mx.array | None],
    draft_q_idxs: list[mx.array],
    draft_probs: list[mx.array],
) -> tuple[mx.array, mx.array]:
    """Execute one speculative draft step and return `(proposed_token_mx, next_hidden)`."""
    if use_draft_vocab:
        if wide:
            mixed_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv, logits=None)
        else:
            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
            mixed_d = h_d
        lg_d, d_vids = model.lm_head.draft_logits(mixed_d)
        if use_sparse_samp:
            lqi, qp = _sparse_topk_probs(lg_d[0, 0], temp, top_p, top_k)
            qi = d_vids[lqi]
            draft_q_idxs.append(qi)
            draft_probs.append(qp)
            tok_d = qi[_draw_token(qp, next_key())]
        else:
            tok_d = d_vids[mx.argmax(lg_d[0, 0])]
    else:
        if wide:
            lg_d, h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
        else:
            h_d = drafter.step(emb_d, h_d, kv_cache=d_kv)
            lg_d = model.lm_head(h_d)
        if use_sparse_samp:
            qi, qp = _sparse_topk_probs(lg_d[0, 0], temp, top_p, top_k)
            draft_q_idxs.append(qi)
            draft_probs.append(qp)
            tok_d = qi[_draw_token(qp, next_key())]
        elif sampling:
            q = _sampling_probs(lg_d[0, 0], temp, top_p, top_k)
            draft_probs.append(q)
            tok_d = _draw_token(q, next_key())
        else:
            tok_d = mx.argmax(lg_d[0, 0])
    return tok_d, h_d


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
    drafter: "Qwen4DrafterMLX | Qwen4NativeMTPMLX | None" = None,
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
    if sampling and max_tokens <= 0:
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
    cache = model.make_cache(max_seq=max_seq)
    if draft_steps is None:
        draft_steps = drafter.default_draft_steps if drafter is not None else 0
    drafter = drafter if draft_steps > 0 else None
    wide = drafter is not None and drafter.needs_wide_hidden
    d_kv = drafter.make_cache(max_seq=max_seq) if drafter is not None else None
    reused = 0
    if image_embeds is not None or position_ids_3d is not None or rope_delta:
        prompt_cache = None  # Text prefix keys identify token IDs only.
    if (
        prompt_cache is not None
        and (prompt_cache.max_entries > 0 or prompt_cache.cache_dir is not None)
        and n - 1 >= max(1, prompt_cache.min_tokens)
    ):
        key = json.dumps((
            str(model.packed_dir),
            model._prefix_identity,
            model.active_router_mode,
            model.kv_mode,
            drafter._prefix_identity if drafter is not None else None,
        ))
        dkey = _qwen4_disk_fingerprint(model, drafter) if prompt_cache.cache_dir is not None else None
        if prompt_cache.max_entries == 0 and prompt_cache.cache_dir is not None:
            # Pure-disk streaming path: 1.0x peak KV RAM (enables 256K context on 24 GB unified memory!).
            reused = prompt_cache.match_into_caches(prompt_ids, cache, d_kv, model_key=key, disk_key=dkey)
            if reused < n - 1:
                model.prefill(
                    prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv, output_head=False,
                )
                cache.materialize()
                if d_kv is not None:
                    mx.eval(*d_kv.pending_arrays())
                prompt_cache.store_from_caches(prompt_ids[:-1], cache, d_kv, model_key=key, disk_key=dkey)
        else:
            hit = prompt_cache.match(prompt_ids, model_key=key, disk_key=dkey)
            if hit is not None:
                tokens, snap = hit
                cache.restore_from_snapshot(snap["target"])
                if d_kv is not None:
                    d_kv.restore_from_snapshot(snap["drafter"])
                del snap
                reused = len(tokens)
            if reused < n - 1:
                model.prefill(
                    prompt_ids[reused:-1], cache, chunk=prefill_chunk, drafter=drafter, d_kv=d_kv, output_head=False,
                )
                snap = {"target": cache.snapshot_cpu(), "drafter": d_kv.snapshot_cpu() if d_kv is not None else None}
                prompt_cache.store(prompt_ids[:-1], snap, model_key=key, disk_key=dkey)
                del snap
    logits, h_cur = model.prefill(
        prompt_ids[cache.seen_tokens :],
        cache,
        chunk=prefill_chunk,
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

    generated = 1
    yield [next_id]
    if next_id in eos or generated >= max_tokens:
        if stats_out is not None:
            stats_out.update({"rounds_s": 0.0, "decode_tokens": 0})
        return

    t_dec = time.perf_counter()
    decode_tokens = 0
    verify_calls = 0

    while generated < max_tokens:
        k_d = min(draft_steps, max_tokens - generated) if drafter is not None else 0
        if k_d <= 0:
            step_np = np.array([[next_id]], dtype=np.int64)
            step_in = mx.array(step_np, dtype=mx.int32)
            logits = model(step_in, cache=cache, ids_np=step_np)
            next_id = _sample_next_mx(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, key=next_key())
            generated += 1
            decode_tokens += 1
            yield [next_id]
            if next_id in eos:
                break
        else:
            assert drafter is not None and d_kv is not None
            d_base = d_kv.seen
            draft_ids: list[int] = []
            draft_probs: list[mx.array] = []
            draft_q_idxs: list[mx.array] = []
            draft_embs: list[mx.array] = []
            use_sparse_samp = sampling and 0 < top_k < model.config.vocab_size and (2.0**-126 <= temp <= 2.0**126)
            use_draft_vocab = model.lm_head.can_draft_vocab and (not sampling or use_sparse_samp)
            h_d = h_cur
            gpu_embed = model.embed._gpu_dense is not None
            if gpu_embed:
                # Pipelined GPU draft loop: zero CPU-GPU syncs across all k_d draft steps!
                t_d_mx = mx.array([[next_id]], dtype=mx.int32)
                draft_tok_mxs: list[mx.array] = []
                for _ in range(k_d):
                    emb_d = model.embed.lookup_gpu(t_d_mx)
                    draft_embs.append(emb_d)
                    tok_d, h_d = _draft_one_step(
                        model, drafter, d_kv, emb_d, h_d,
                        wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
                        sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
                        next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
                    )
                    draft_tok_mxs.append(tok_d)
                    t_d_mx = tok_d.reshape(1, 1).astype(mx.int32)
                draft_stack = mx.stack(draft_tok_mxs)
                mx.eval(draft_stack, h_d)
                draft_ids = [int(x) for x in draft_stack.tolist()]
                emb_last = model.embed.lookup_gpu(draft_tok_mxs[-1].reshape(1, 1).astype(mx.int32))
            else:
                t_d = next_id
                for _ in range(k_d):
                    emb_d = model.embed.lookup_np(np.array([[t_d]], dtype=np.int64))
                    draft_embs.append(emb_d)
                    tok_d, h_d = _draft_one_step(
                        model, drafter, d_kv, emb_d, h_d,
                        wide=wide, use_draft_vocab=use_draft_vocab, use_sparse_samp=use_sparse_samp,
                        sampling=sampling, temp=temp, top_p=top_p, top_k=top_k,
                        next_key=next_key, draft_q_idxs=draft_q_idxs, draft_probs=draft_probs,
                    )
                    # The packed embeddings live on the host and need this token ID.
                    mx.eval(tok_d, h_d)
                    t_d = int(tok_d.item())
                    draft_ids.append(t_d)
                # Only the final proposed token needs one new SSD lookup; reuse draft_embs for the first k_d tokens!
                emb_last = model.embed.lookup_np(np.array([[draft_ids[-1]]], dtype=np.int64))

            verify_embs = mx.concatenate([*draft_embs, emb_last], axis=1)
            start_pos = cache.seen_tokens
            verify_ids = [next_id] + draft_ids
            v_np = np.array([verify_ids], dtype=np.int64)
            v_in = mx.array(v_np, dtype=mx.int32)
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
            if use_sparse_samp:
                pi, pp = _sparse_topk_probs(v_logits[0], temp, top_p, top_k)
                accepted, n_match = _verify_sampled_sparse(
                    v_in[0, 1:], mx.stack(draft_q_idxs), mx.stack(draft_probs), pi, pp, key=next_key(),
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
            n_keep = n_match + 1
            if sampling:
                # The anchor and all emitted tokens before the next anchor
                # belong in both caches, even if EOS fell inside the block.
                n_keep = min(n_keep, len(emit))
            if n_keep < len(verify_ids):
                cache.rollback_verify(n_keep, start_pos)
            else:
                cache.clear_verify_history()
            h_cur = v_h[:, n_keep - 1 : n_keep, :]

            d_kv.truncate(d_base + 1)
            if n_keep > 1:
                acc_emb = verify_embs[:, 1:n_keep]
                if wide:
                    drafter.step(acc_emb, v_h[:, : n_keep - 1], kv_cache=d_kv, logits=False)
                else:
                    drafter.step(acc_emb, v_h[:, : n_keep - 1], kv_cache=d_kv)
            d_kv.last_hidden = h_cur
            if wide:
                # The raw indexer history is only read on a rewind. Submit
                # accepted writes now so a long decode has bounded lazy state.
                mx.async_eval(*d_kv.pending_arrays())

            yield emit
            if hit_eos:
                break

    rounds_s = time.perf_counter() - t_dec
    if stats_out is not None:
        stats_out.update({
            "rounds_s": rounds_s,
            "decode_tokens": decode_tokens,
            "tokens_per_check": (decode_tokens / verify_calls) if verify_calls > 0 else 1.0,
        })


__all__ = ["stream_qwen4"]
