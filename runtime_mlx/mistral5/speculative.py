"""High-throughput lossless speculative decoding engine for Mistral 5 Nano on Apple Silicon MLX."""
from __future__ import annotations

import base64
import json
import math
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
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
    DinkelbachStoppingPolicy,
    DraftConfidencePolicy,
    SpecTree,
    build_dfs_tree,
    draw_token,
    greedy_top1_and_prob,
    greedy_top2_and_probs,
    short_match_gate,
    verify_deterministic,
    verify_deterministic_sparse,
    verify_sampled,
    verify_sampled_sparse,
    verify_sampled_subset,
    verify_tree_greedy,
    verify_tree_sampled,
)
from ..common.topk import block_topk_indices
from . import metal_kernels as metal
from .cache import (
    MIXER_CHUNK,
    GenerationStats,
    Prefix,
    expert_window,
    prefill_wired_headroom_bytes,
    prefill_wired_min_seq,
    prompt_spans,
)
from .model import ModelState, _advise_mmap_warm, compact_dsa_tree_path
from .repack import DraftHead, HotEmbedCache

_MIN_P_FAST_CAP = 1024
_TEKKEN_SCRIPT_CACHE: dict[str, tuple[int, np.ndarray]] = {}


def _classify_tekken_piece(piece: bytes) -> int:
    """Return a compact 12-bit script mask for a Tekken BPE byte piece."""
    if piece.isascii():
        return 0x001
    text = piece.decode("utf-8", "ignore")
    if not text:
        return 0x800
    mask = 0
    for ch in text:
        cp = ord(ch)
        if cp < 0x80:
            continue
        if (0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF) and ch.isalpha():
            mask |= 0x002  # Latin extended letters
        elif 0x0400 <= cp <= 0x052F:
            mask |= 0x004  # Cyrillic
        elif 0x0370 <= cp <= 0x03FF:
            mask |= 0x008  # Greek
        elif 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
            mask |= 0x010  # Arabic / Persian
        elif 0x0590 <= cp <= 0x05FF:
            mask |= 0x020  # Hebrew
        elif 0x0900 <= cp <= 0x0DFF:
            mask |= 0x040  # Indic
        elif (
            0x3400 <= cp <= 0x9FFF
            or 0xF900 <= cp <= 0xFAFF
            or 0x3000 <= cp <= 0x303F
            or 0xFF00 <= cp <= 0xFFEF
            or 0x20000 <= cp <= 0x2FA1F
        ):
            mask |= 0x080  # CJK
        elif 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
            mask |= 0x100  # Japanese Kana
        elif 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F or 0xAC00 <= cp <= 0xD7AF:
            mask |= 0x200  # Korean Hangul
        elif 0x0E00 <= cp <= 0x0FFF or 0x1780 <= cp <= 0x17FF:
            mask |= 0x400  # Thai / Lao / Khmer
        else:
            mask |= 0x800  # Punctuation / Math / Symbols / Emoji
    return mask or 0x800


def _get_tekken_script_masks(runtime: Any) -> tuple[int, np.ndarray] | None:
    """Lazily load and cache per-token Unicode script masks from `tekken.json`."""
    cache_paths = getattr(runtime, "cache_paths", None)
    if not cache_paths:
        return None
    tek_path = Path(cache_paths[0]) / "tekken.json"
    if not tek_path.is_file():
        return None
    key = str(tek_path.resolve())
    cached = _TEKKEN_SCRIPT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        data = json.loads(tek_path.read_bytes())
        cfg = data["config"]
        offset = int(cfg["default_num_special_tokens"])
        vocab_size = int(cfg["default_vocab_size"])
        masks = np.zeros(vocab_size, dtype=np.uint16)
        masks[:offset] = 0x001
        for entry in data["vocab"][: vocab_size - offset]:
            idx = offset + int(entry["rank"])
            if idx < vocab_size:
                masks[idx] = _classify_tekken_piece(base64.b64decode(entry["token_bytes"]))
        res = (offset, masks)
        _TEKKEN_SCRIPT_CACHE[key] = res
        return res
    except Exception:
        return None


def _build_adaptive_active_rows(runtime: Any, prompt_arr: np.ndarray, full_vocab: int) -> np.ndarray | None:
    """Build sorted uint32 active rows over `full_lm_head` for 1-pass hi5 adaptive-vocab drafting."""
    if os.environ.get("LAMQ_M5_ADAPTIVE_VOCAB", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    info = _get_tekken_script_masks(runtime)
    if info is None:
        return None
    offset, masks = info
    v_lim = min(int(full_vocab), int(masks.shape[0]))
    if v_lim <= 0:
        return None
    raw_cap = os.environ.get("LAMQ_M5_ADAPTIVE_CAP", "131072").strip()
    row_cap = v_lim if (not raw_cap or int(raw_cap) <= 0) else min(v_lim, int(raw_cap))
    univ_prefix = min(row_cap, max(offset, 8192))

    p_ids = prompt_arr[(prompt_arr >= 0) & (prompt_arr < v_lim)]
    p_script = int(np.bitwise_or.reduce(masks[p_ids])) if p_ids.size > 0 else 0x001
    # Always enable ASCII (0x001) + any non-ASCII scripts present in the prompt (excluding rare 0x800 symbol noise
    # unless multiple symbol tokens appear, while universal top-8K already includes common punctuation/quotes/dashes).
    sym_hits = int(np.count_nonzero((masks[p_ids] & 0x800) != 0)) if p_ids.size > 0 else 0
    active_mask = (p_script & ~0x800) | 0x001
    if sym_hits >= 4:
        active_mask |= 0x800

    sel = np.zeros(v_lim, dtype=bool)
    sel[:univ_prefix] = True
    sel[:row_cap] |= (masks[:row_cap] & active_mask) != 0
    if p_ids.size > 0:
        sel[p_ids] = True
    return np.flatnonzero(sel).astype(np.uint32)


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

    from .model import _next_cache_capacity, _resolve_live_idx_policy, _resolve_live_kv_policy

    use_live_kv, live_kv_mode = _resolve_live_kv_policy(len(prompt), prompt_cache)
    use_live_idx = _resolve_live_idx_policy(len(prompt), use_live_kv, live_kv_mode)
    arena = getattr(runtime, "cache", None)
    if arena is not None:
        arena._last_prompt_len = len(prompt)
        if len(prompt) > 65536 and hasattr(arena, "resize_for_context"):
            nat_tgt = getattr(runtime.target, "_native_target", None)
            if nat_tgt is not None and hasattr(nat_tgt, "suspend_residency"):
                nat_tgt.suspend_residency()
            arena.resize_for_context(
                len(prompt), kv_compressed=(live_kv_mode if use_live_kv else False)
            )

    cached, snapshot = 0, None
    if prompt_cache is not None:
        cached, snapshot = prompt_cache.match(prompt, (runtime, use_mtp, chunk_size))
    if snapshot is None:
        state, draft, last = ModelState(), ModelState(), None
    else:
        state, draft = snapshot.target.snapshot(), snapshot.draft.snapshot()
        last = snapshot.hidden

    features = runtime.image_prompt(prompt, image) if image is not None else None
    state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
    state.live_kv_enabled = use_live_kv
    state.live_kv_mode = live_kv_mode
    state.live_idx_enabled = use_live_idx
    window = expert_window(
        chunk_size, getattr(runtime, "cache", None), prompt_len=len(prompt)
    )
    raw_cap_len = min(len(prompt), window + 4096) if use_live_kv else len(prompt)
    target_cap = _next_cache_capacity(raw_cap_len + 256)
    state.min_capacity = max(state.min_capacity, target_cap)
    if use_mtp:
        draft.live_kv_enabled = use_live_kv
        draft.live_kv_mode = live_kv_mode
        draft.live_idx_enabled = use_live_idx
        draft.min_capacity = max(draft.min_capacity, target_cap)
    checkpoint = checkpoint_prefix if prompt_cache is not None else None

    use_pebble = (
        hasattr(runtime.target, "run_pebble")
        and os.environ.get("LAMQ_M5_PEBBLE_PREFILL", "1") != "0"
    )
    from ..common.native_metal import mlx_prefill_wired_scope

    if arena is not None and cached == 0 and len(prompt) >= 4096:
        if hasattr(arena, "decay_prefill_freq"):
            arena.decay_prefill_freq(0.25)
        if hasattr(arena, "demote_all_tiers"):
            arena.demote_all_tiers()
    with mlx_prefill_wired_scope(
        len(prompt) - cached,
        total_seq=len(prompt),
        native_engines=(
            getattr(runtime.target, "_native_target", None),
            getattr(runtime.mtp, "_native_mtp", None) if runtime.mtp is not None else None,
        ),
        min_wired_seq=prefill_wired_min_seq(arena),
        wired_headroom_bytes=prefill_wired_headroom_bytes(),
    ):
        for start, end in prompt_spans(prompt, cached, window, checkpoint=checkpoint):
            if start > cached and arena is not None and hasattr(arena, "decay_prefill_freq"):
                arena.decay_prefill_freq()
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
                    return (last_box[0], draft.cache)

                runtime.target.run_pebble(
                    span_len,
                    state,
                    embed_slab=_emb_slab,
                    on_readout_slab=_on_readout,
                    last_only=True,
                    is_final_window=(end >= len(prompt)),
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
    if arena is not None and len(prompt) >= 64 and hasattr(arena, "rebalance_hot"):
        arena.rebalance_hot()
        bank = getattr(runtime.target, "bank", None)
        if bank is not None and hasattr(bank, "advise_ubc_l2"):
            bank.advise_ubc_l2()
    _advise_mmap_warm(runtime.mtp if use_mtp else None, hot_embed)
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
        # At T >= 2 (MTP verify), the unseeded bonus position + rejected tokens can trigger high
        # Pass-2 survivor rates; single-pass Zero-`tg_x` `cert5p1_lm6_full` (B=1..8) avoids the cliff!
        t_rows = int(hidden.size // hidden.shape[-1])
        if pruned and t_rows == 1 and getattr(draft_head, "_cert5p1", None) is not None:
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
    lookup_cand_idxs: list[int] | None = None,
    top2_out: list[tuple[mx.array, mx.array]] | None = None,
) -> tuple[mx.array, mx.array, mx.array | None, mx.array | None]:
    """Run one MTP step and return `(tok_mx, z_next, conf_mx, gate_info_mx)`."""
    # Pure Metal 4 1-CB fast path: fuses mtp_layers.0 + 65K DraftHead + top2_prob + lookup_gate!
    mtp_dec = getattr(runtime, "mtp", None)
    nat_mtp = mtp_dec._get_native_mtp() if (mtp_dec is not None and hasattr(mtp_dec, "_get_native_mtp")) else None
    if (
        nat_mtp is not None
        and nat_mtp.has_draft_head
        and nat_mtp.can_run(draft_state, int(emb_d.shape[1]))
        and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
    ):
        lu_cands = (
            list(lookup_cand_idxs)
            if lookup_cand_idxs
            else ([int(short_cand_idx)] if short_cand_idx is not None else None)
        )
        inv_t = (1.0 / float(temp)) if (sampling and 2.0**-126 <= temp <= 2.0**126) else 1.0
        if not sampling:
            z_next, (ids_np, pr_np, lu_np) = nat_mtp.draft_step(
                emb_d,
                z_in,
                draft_state,
                score_mode=1,
                lookup_cand_ids=lu_cands,
                lookup_inv_temp=1.0,
            )
            gate_info = None
            if lookup_cand_idxs and lu_np is not None:
                gate_info = mx.array(lu_np, dtype=mx.float32)
            elif short_cand_idx is not None and lu_np is not None:
                pr0, rk0 = float(lu_np[0, 0]), int(lu_np[0, 1])
                gate_info = mx.array((rk0 == 0) or (rk0 < 3 and pr0 >= short_gate_prob), dtype=mx.bool_)
            tok_d = mx.array(int(ids_np[0, 0]), dtype=mx.int32)
            conf_d = mx.array(float(pr_np[0, 0]), dtype=mx.float32) if (need_conf or top2_out is not None) else None
            if top2_out is not None:
                top2_out.append((mx.array(int(ids_np[0, 1]), dtype=mx.int32), mx.array(float(pr_np[0, 1]), dtype=mx.float32)))
            return tok_d, z_next, conf_d, gate_info
        else:
            z_next, (lg_all, lu_np) = nat_mtp.draft_step(
                emb_d,
                z_in,
                draft_state,
                score_mode=2,
                lookup_cand_ids=lu_cands,
                lookup_inv_temp=inv_t,
            )
            lg_row = lg_all[0, 0]
            gate_info = None
            if lookup_cand_idxs and lu_np is not None:
                gate_info = mx.array(lu_np, dtype=mx.float32)
            elif short_cand_idx is not None and lu_np is not None:
                pr0, rk0 = float(lu_np[0, 0]), int(lu_np[0, 1])
                gate_info = mx.array((rk0 == 0) or (rk0 < 3 and pr0 >= short_gate_prob), dtype=mx.bool_)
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
            else:
                q = nano_probabilities(lg_row, temp, min_p, top_p, top_k)
                draft_probs.append(q)
                tok_d = draw_token(q, next_key())
                if need_conf:
                    conf_d = q[tok_d]
            return tok_d, z_next, conf_d, gate_info

    z_next = runtime.mtp.draft_step(emb_d, z_in, draft_state)
    has_gate = (short_cand_idx is not None) or bool(lookup_cand_idxs)
    # Never prune draft logits when exact softmax confidence (`need_conf`) is needed
    # (pruning non-top1 to -inf inflates greedy_top1_and_prob to 1.0 and blinds Dinkelbach/MRSP),
    # or when sampling combines min_p with top_p < 1 (dropping sub-min_p rows alters logsumexp).
    can_prune_d = (
        (not has_gate)
        and (top2_out is None)
        and (not need_conf)
        and ((not sampling) or (min_p > 0.0 and top_p >= 1.0))
    )
    d_margin = 0.0 if not sampling else (temp * math.log(min_p) if min_p > 0.0 else 0.0)
    lg_row = _score_draft_logits(
        runtime, draft_head, z_next, pruned=can_prune_d, log_margin=d_margin
    )[0, 0]
    gate_info: mx.array | None = None
    if lookup_cand_idxs:
        lg_f = lg_row.astype(mx.float32)
        inv_t = (1.0 / float(temp)) if (sampling and 2.0**-126 <= temp <= 2.0**126) else 1.0
        scaled = lg_f * inv_t if inv_t != 1.0 else lg_f
        lse = mx.logsumexp(scaled)
        c_arr = mx.array(lookup_cand_idxs, dtype=mx.int32)
        c_vals = scaled[c_arr]
        c_probs = mx.exp(c_vals - lse)
        c_ranks = mx.sum((scaled[None, :] > c_vals[:, None]).astype(mx.int32), axis=-1).astype(mx.float32)
        # Pack (n_cands, 2) -> [prob, rank] in a single tiny GPU array
        gate_info = mx.stack([c_probs, c_ranks], axis=-1)
    elif short_cand_idx is not None:
        gate_info = short_match_gate(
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
    elif top2_out is not None:
        tok_d, conf_d, tok2_d, p2_d = greedy_top2_and_probs(lg_row)
        top2_out.append((tok2_d, p2_d))
    elif need_conf:
        tok_d, conf_d = greedy_top1_and_prob(lg_row)
    else:
        tok_d = mx.argmax(lg_row, axis=-1)
    return tok_d, z_next, conf_d, gate_info


def _m5_draw_uniforms_np(n: int, key: mx.array | None) -> np.ndarray:
    """Draw `n` uniform float32 values in [0, 1) without GPU dispatch overhead."""
    if n <= 0:
        return np.empty((0,), dtype=np.float32)
    if key is None:
        return np.random.random(n).astype(np.float32)
    u = mx.random.uniform(shape=(n,), key=key, stream=mx.cpu)
    mx.eval(u)
    return np.asarray(u, dtype=np.float32)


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
    confidence_policy: DraftConfidencePolicy | DinkelbachStoppingPolicy | None,
    short_cand: list[int] | None,
    short_gate_prob: float,
    lookup_cands: list[tuple[int, int, list[int], float]] | None = None,
    lookup_obj: PromptLookup | None = None,
    graft_limit: int = 0,
    allow_tree: bool = False,
    kv_prefix: tuple[list[int], Any, Any] | None = None,
) -> tuple[list[int], mx.array, list[mx.array], list[mx.array], dict[str, Any]]:
    """Run MTP drafting with multi-branch lookup gating, Mid-Tree SA-IS grafting, Dinkelbach stopping, and compact trees."""
    meta: dict[str, Any] = {
        "short_accepted": False,
        "short_rejected": False,
        "graft_accepted": False,
        "chosen_ep": 0,
        "chosen_mlen": 0,
        "extended": False,
        "early_exit": False,
        "steps_run": 0,
        "mrsp_probs": None,
        "spec_tree": None,
        "tree_kind": None,
        "hedge_lookup_branch": None,
        "native_q": None,
    }
    draft_ids: list[int] = []
    draft_embs: list[mx.array] = []
    draft_q_idxs: list[mx.array] = []
    draft_probs: list[mx.array] = []

    k_base = max(1, min(k_base, max_draft))
    k_max = min(confidence_policy.max_steps, max_draft) if confidence_policy is not None else k_base
    k_max = max(k_base, k_max)
    need_conf = (confidence_policy is not None) or (not sampling and (graft_limit > 0 or allow_tree))
    want_tree = bool(allow_tree and (not sampling) and max_draft >= 2)
    step0_top2: tuple[int, float] | None = None
    hedge_cand: tuple[int, int, list[int]] | None = None

    # Pure Metal 4 MTP drafting fast paths (ZERO per-step mx.eval, ZERO h_out host copy, GPU HotEmbed gather!)
    mtp_dec_n = getattr(runtime, "mtp", None)
    nat_mtp_n = mtp_dec_n._get_native_mtp() if (mtp_dec_n is not None and hasattr(mtp_dec_n, "_get_native_mtp")) else None
    nat_full_hi5 = bool(
        (not sampling)
        and nat_mtp_n is not None
        and nat_mtp_n.has_full_hi5
        and nat_mtp_n.active_rows_len > 0
    )

    # Filter multi-branch lookup candidates against draft shortlist (or full 262K vocab when hi5 adaptive DraftHead is active!)
    s_vocab = (
        int(nat_mtp_n.full_vocab_size)
        if nat_full_hi5
        else (draft_head.shortlist_size if draft_head is not None else runtime.config.vocab_size)
    )
    valid_lookup: list[tuple[int, int, list[int], float]] = []
    if lookup_cands:
        for mlen, ep, span, p_th in lookup_cands:
            if span and 0 <= span[0] < s_vocab:
                valid_lookup.append((mlen, ep, span, p_th))
        if not valid_lookup:
            meta["short_rejected"] = True

    short_cand_idx: int | None = None
    if not valid_lookup and short_cand:
        if 0 <= short_cand[0] < s_vocab:
            short_cand_idx = int(short_cand[0])
        else:
            meta["short_rejected"] = True
            short_cand = None

    if (
        (not sampling)
        and nat_mtp_n is not None
        and nat_mtp_n.has_draft_head
        and nat_mtp_n.can_run(draft_state, (len(kv_prefix[0]) + 1) if kv_prefix is not None else 1)
        and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
    ):
        cur_tok = int(token)
        cum_conf_n = 1.0
        mrsp_n: list[float] = [1.0]
        k_lim_n = k_max
        mark_n = int(draft_state.position) + (len(kv_prefix[0]) if kv_prefix is not None else 0)
        h_d0_ref: Any = None
        step_top2_n: list[tuple[int, float, float]] = []  # (tok2, p2, reach_before_j)
        hedge_n: tuple[int, int, list[int]] | None = None
        for j_n in range(k_lim_n):
            lu_cands_j = (
                [int(sp[0]) for _, _, sp, _ in valid_lookup]
                if (j_n == 0 and valid_lookup)
                else ([int(short_cand_idx)] if (j_n == 0 and short_cand_idx is not None) else None)
            )
            want_h0 = (j_n == 0 and want_tree)
            if j_n == 0 and kv_prefix is not None:
                p_toks, _, p_full_h = kv_prefix
                fused_toks = [*p_toks, cur_tok]
                use_hot_f = all(0 <= tk < nat_mtp_n.hot_embed_rows for tk in fused_toks)
                emb_f = None if use_hot_f else _embed_ids(runtime, hot_embed, [fused_toks])
                h_d0_ref, (ids_np_j, pr_np_j, lu_np_j) = nat_mtp_n.draft_step_fused_kv(
                    emb_f,
                    p_full_h,
                    draft_state,
                    token_ids=fused_toks,
                    score_mode=1,
                    lookup_cand_ids=lu_cands_j,
                    lookup_inv_temp=1.0,
                    return_hidden=False,
                    return_hidden_ref=want_h0,
                )
            else:
                use_hot_j = 0 <= cur_tok < nat_mtp_n.hot_embed_rows
                emb_j = None if use_hot_j else _embed_ids(runtime, hot_embed, [[cur_tok]])
                h_out_j, (ids_np_j, pr_np_j, lu_np_j) = nat_mtp_n.draft_step(
                    emb_j,
                    h_cur if j_n == 0 else None,
                    draft_state,
                    token_id=cur_tok,
                    score_mode=1,
                    lookup_cand_ids=lu_cands_j,
                    lookup_inv_temp=1.0,
                    return_hidden=False,
                    return_hidden_ref=want_h0,
                )
                if want_h0:
                    h_d0_ref = h_out_j
            meta["steps_run"] += 1
            tok_j = int(ids_np_j[0, 0])
            p_j = float(pr_np_j[0, 0])
            if want_tree and j_n <= 2:
                step_top2_n.append((int(ids_np_j[0, 1]), float(pr_np_j[0, 1]), float(cum_conf_n)))

            if j_n == 0 and lu_np_j is not None:
                chosen_span_n: list[int] | None = None
                if valid_lookup:
                    best_sc = -1.0
                    best_it: tuple[int, int, list[int]] | None = None
                    best_hsc = -1.0
                    best_hit: tuple[int, int, list[int]] | None = None
                    for b_idx, (mlen, ep, span, p_th) in enumerate(valid_lookup):
                        pr = float(lu_np_j[b_idx, 0])
                        rk = int(lu_np_j[b_idx, 1])
                        passes_direct = (rk == 0) or (
                            rk < 3 and pr >= p_th and (not want_tree or pr >= 0.65)
                        )
                        if passes_direct and pr > best_sc:
                            best_sc = pr
                            best_it = (mlen, ep, span)
                        elif (
                            want_tree
                            and int(span[0]) != tok_j
                            and ((rk < 3 and pr >= p_th) or (pr >= 0.16 and p_j < 0.82))
                            and pr > best_hsc
                        ):
                            best_hsc = pr
                            best_hit = (mlen, ep, span)
                    if best_it is not None:
                        meta["chosen_mlen"], meta["chosen_ep"], chosen_span_n = best_it
                    elif best_hit is not None:
                        hedge_n = best_hit
                elif short_cand is not None:
                    pr0, rk0 = float(lu_np_j[0, 0]), int(lu_np_j[0, 1])
                    if (rk0 == 0) or (rk0 < 3 and pr0 >= short_gate_prob):
                        chosen_span_n = list(short_cand)
                if chosen_span_n is not None:
                    meta["short_accepted"] = True
                    return list(chosen_span_n), None, [], [], meta
                if hedge_n is None:
                    meta["short_rejected"] = True

            if (
                j_n == 0
                and not want_tree
                and hedge_n is None
                and isinstance(confidence_policy, DinkelbachStoppingPolicy)
                and confidence_policy.should_drop_step0(p_j)
            ):
                meta["early_exit"] = True
                return [], None, [], [], meta

            draft_ids.append(tok_j)
            cur_tok = tok_j
            if eos_id is not None and tok_j == eos_id:
                break
            step_done_n = j_n + 1
            cum_conf_n *= p_j
            cal_n = (
                confidence_policy.acceptance_cal
                if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                else 1.0
            )
            mrsp_n.append(min(0.995, cum_conf_n * cal_n))

            if (
                step_done_n == 1
                and hedge_n is None
                and lookup_obj is not None
                and graft_limit > 0
                and max_draft >= 2
                and p_j >= 0.55
            ):
                g_lim = min(graft_limit, max_draft - 1)
                g_len, g_ep, g_span = lookup_obj.propose_graft(tok_j, g_lim, min_len=5)
                if g_len >= 5 and g_span:
                    if eos_id is not None and eos_id in g_span:
                        g_span = g_span[: g_span.index(eos_id) + 1]
                    draft_ids.extend(g_span)
                    for _ in g_span:
                        cum_conf_n *= 0.90
                        mrsp_n.append(cum_conf_n)
                    meta["graft_accepted"] = True
                    meta["chosen_ep"] = g_ep
                    meta["chosen_mlen"] = g_len
                    meta["mrsp_probs"] = mrsp_n
                    return draft_ids, None, [], [], meta

            if j_n == 0 and hedge_n is not None:
                k_lim_n = min(k_lim_n, 3)

            if confidence_policy is not None:
                if not confidence_policy.should_continue_step(step_done_n, p_j, cum_conf_n, max_draft):
                    if step_done_n < k_base:
                        meta["early_exit"] = True
                    elif step_done_n > k_base:
                        meta["extended"] = True
                    break
                if step_done_n >= k_lim_n:
                    break
            elif step_done_n >= min(k_base, k_lim_n):
                break
        else:
            if len(draft_ids) > k_base:
                meta["extended"] = True

        if hedge_n is not None and draft_ids:
            h_mlen, h_ep, h_span = hedge_n
            lu_cap = min(len(h_span), max(1, 7 - 1 - len(draft_ids)), max_draft)
            lu_br = h_span[:lu_cap]
            if lu_br and lu_br[0] != draft_ids[0]:
                tree = build_dfs_tree(token, [draft_ids, lu_br])
                meta["spec_tree"] = tree
                meta["tree_kind"] = "hedge"
                meta["chosen_mlen"] = h_mlen
                meta["chosen_ep"] = h_ep
                meta["hedge_lookup_branch"] = lu_br
                return list(tree.tokens[1:]), None, [], [], meta

        if want_tree and step_top2_n and draft_ids and len(draft_ids) + 2 <= 8:
            branches_n: list[list[int]] = [list(draft_ids)]
            cur_nodes = 1 + len(draft_ids)
            tok2_0, p2_0, _ = step_top2_n[0]
            env_sib0 = os.environ.get("LAMQ_M5_TREE_SIB0")
            tau_sib0 = (
                float(env_sib0)
                if env_sib0
                else (
                    confidence_policy.tau_sibling()
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                    else (0.24 if len(draft_ids) == 1 else 0.30)
                )
            )
            tau_ext0 = float(os.environ.get("LAMQ_M5_TREE_EXT0", "0.22"))
            tau_deep = float(os.environ.get("LAMQ_M5_TREE_DEEP", "0.20"))
            if tok2_0 != draft_ids[0] and p2_0 >= tau_sib0 and cur_nodes + 1 <= 8:
                alt_br = [tok2_0]
                cur_nodes += 1
                if (
                    tau_ext0 > 0.0
                    and p2_0 >= tau_ext0
                    and cur_nodes + 1 <= 8
                    and h_d0_ref is not None
                    and (eos_id is None or tok2_0 != eos_id)
                ):
                    draft_state.position = mark_n + 1
                    if nat_mtp_n.can_run(draft_state, 1):
                        use_hot_a1 = 0 <= tok2_0 < nat_mtp_n.hot_embed_rows
                        emb_a1 = None if use_hot_a1 else _embed_ids(runtime, hot_embed, [[tok2_0]])
                        _, (ids_a1, pr_a1, _) = nat_mtp_n.draft_step(
                            emb_a1,
                            h_d0_ref,
                            draft_state,
                            token_id=tok2_0,
                            score_mode=1,
                            return_hidden=False,
                        )
                        meta["steps_run"] += 1
                        tok_a1 = int(ids_a1[0, 0])
                        p_a1 = float(pr_a1[0, 0])
                        alt_br.append(tok_a1)
                        cur_nodes += 1
                        if (
                            p2_0 * p_a1 >= tau_ext0 * 0.85
                            and cur_nodes + 1 <= 8
                            and (eos_id is None or tok_a1 != eos_id)
                            and nat_mtp_n.can_run(draft_state, 1)
                        ):
                            use_hot_a2 = 0 <= tok_a1 < nat_mtp_n.hot_embed_rows
                            emb_a2 = None if use_hot_a2 else _embed_ids(runtime, hot_embed, [[tok_a1]])
                            _, (ids_a2, _, _) = nat_mtp_n.draft_step(
                                emb_a2,
                                None,
                                draft_state,
                                token_id=tok_a1,
                                score_mode=1,
                                return_hidden=False,
                            )
                            meta["steps_run"] += 1
                            alt_br.append(int(ids_a2[0, 0]))
                            cur_nodes += 1
                branches_n.append(alt_br)

            if tau_deep > 0.0 and cur_nodes + 1 <= 8 and len(step_top2_n) > 1:
                deep_cands: list[tuple[float, int, int]] = []
                for dj in range(1, len(step_top2_n)):
                    if dj < len(draft_ids):
                        dtok2, dp2, dreach = step_top2_n[dj]
                        dscore = dreach * dp2
                        if dtok2 != draft_ids[dj] and dscore >= tau_deep:
                            deep_cands.append((dscore, dj, dtok2))
                deep_cands.sort(reverse=True)
                for _, dj, dtok2 in deep_cands:
                    if cur_nodes + 1 > 8 or len(branches_n) >= 4:
                        break
                    branches_n.append([*draft_ids[:dj], dtok2])
                    cur_nodes += 1

            if len(branches_n) > 1:
                tree = build_dfs_tree(token, branches_n)
                if tree.size <= 8 and tree.max_stack <= 4:
                    meta["spec_tree"] = tree
                    meta["tree_kind"] = "fork"
                    return list(tree.tokens[1:]), None, [], [], meta

        if len(mrsp_n) == len(draft_ids) + 1:
            meta["mrsp_probs"] = mrsp_n
        return draft_ids, None, [], [], meta

    if (
        sampling
        and (2.0**-126 <= temp <= 2.0**126)
        and nat_mtp_n is not None
        and nat_mtp_n.has_draft_head
        and nat_mtp_n.can_run(draft_state, 1)
        and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
    ):
        saved_pos = int(draft_state.position)
        cur_tok = int(token)
        inv_t_lu = 1.0 / float(temp)
        nat_q_sel: list[float] = []
        nat_q_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
        nat_ok = True
        cum_c = 1.0
        for j_n in range(k_max):
            use_hot_j = 0 <= cur_tok < nat_mtp_n.hot_embed_rows
            emb_j = None if use_hot_j else _embed_ids(runtime, hot_embed, [[cur_tok]])
            lu_cands_j = (
                [int(sp[0]) for _, _, sp, _ in valid_lookup]
                if (j_n == 0 and valid_lookup)
                else ([int(short_cand_idx)] if (j_n == 0 and short_cand_idx is not None) else None)
            )
            u_j = float(_m5_draw_uniforms_np(1, next_key())[0])
            _, tok_j, p_j, qc_j, qids_j, qprs_j, lu_np_j = nat_mtp_n.draft_step_sample(
                emb_j,
                h_cur if j_n == 0 else None,
                draft_state,
                token_id=cur_tok,
                temp=temp,
                min_p=min_p,
                top_p=top_p,
                top_k=top_k,
                u_val=u_j,
                lookup_cand_ids=lu_cands_j,
                lookup_inv_temp=inv_t_lu,
                return_hidden=False,
            )
            meta["steps_run"] += 1
            if j_n == 0 and lu_np_j is not None:
                chosen_span_n: list[int] | None = None
                if valid_lookup:
                    best_sc = -1.0
                    best_it: tuple[int, int, list[int]] | None = None
                    for b_idx, (mlen, ep, span, p_th) in enumerate(valid_lookup):
                        pr = float(lu_np_j[b_idx, 0])
                        rk = int(lu_np_j[b_idx, 1])
                        if ((rk == 0) or (rk < 3 and pr >= p_th)) and pr > best_sc:
                            best_sc = pr
                            best_it = (mlen, ep, span)
                    if best_it is not None:
                        meta["chosen_mlen"], meta["chosen_ep"], chosen_span_n = best_it
                elif short_cand is not None:
                    pr0, rk0 = float(lu_np_j[0, 0]), int(lu_np_j[0, 1])
                    if (rk0 == 0) or (rk0 < 3 and pr0 >= short_gate_prob):
                        chosen_span_n = list(short_cand)
                if chosen_span_n is not None:
                    meta["short_accepted"] = True
                    return list(chosen_span_n), None, [], [], meta
                meta["short_rejected"] = True

            if qc_j > 1024:
                # Rare >1024 flat distribution in draft vocab: rewind draft_state & fall back cleanly to MLX path.
                draft_state.position = saved_pos
                meta["steps_run"] = 0
                meta["short_rejected"] = False
                nat_ok = False
                break
            draft_ids.append(tok_j)
            nat_q_sel.append(p_j)
            nat_q_rows.append((qc_j, qids_j[:qc_j].copy(), qprs_j[:qc_j].copy()))
            cur_tok = tok_j
            if tok_j == eos_id:
                break
            step_done_n = j_n + 1
            cum_c *= p_j
            if confidence_policy is not None:
                if not confidence_policy.should_continue_step(step_done_n, p_j, cum_c, max_draft):
                    if step_done_n < k_base:
                        meta["early_exit"] = True
                    elif step_done_n > k_base:
                        meta["extended"] = True
                    break
            elif step_done_n >= k_base:
                break
        else:
            if len(draft_ids) > k_base:
                meta["extended"] = True

        if nat_ok and draft_ids:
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
            return draft_ids, None, [], [], meta
        draft_ids.clear()

    if hasattr(h_cur, "to_mx"):
        h_cur = h_cur.to_mx()

    can_chain = (
        hot_embed is not None
        and hot_embed.num_rows > 0
        and confidence_policy is None
        and graft_limit <= 0
        and not want_tree
    )
    hot_limit = hot_embed.num_rows if hot_embed is not None else 0

    emb0 = _embed_ids(runtime, hot_embed, [[token]])
    z = h_cur
    start_j = 0
    cum_conf = 1.0
    mrsp_probs: list[float] = [1.0]
    next_emb: mx.array | None = None
    draft_tok_mxs: list[mx.array] = []
    draft_conf_mxs: list[mx.array] = []

    # Optional Universal MTP-1 Gate (multi-branch SA-IS or single short_cand): evaluates step 0 once.
    if valid_lookup or (short_cand is not None and short_cand_idx is not None):
        cand_idxs = [int(sp[0]) for _, _, sp, _ in valid_lookup] if valid_lookup else None
        t2_box: list[tuple[mx.array, mx.array]] = []
        tok0, z, conf0, gate_info = _draft_one_step(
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
            lookup_cand_idxs=cand_idxs,
            top2_out=(t2_box if want_tree else None),
        )
        meta["steps_run"] += 1
        assert gate_info is not None
        to_eval: list[mx.array] = [gate_info, tok0, z]
        if conf0 is not None:
            to_eval.append(conf0)
        if t2_box:
            to_eval.extend([t2_box[0][0], t2_box[0][1]])
        mx.eval(*to_eval)
        tok0_int = int(tok0.item())
        p0_val = float(conf0.item()) if conf0 is not None else 1.0
        if t2_box:
            step0_top2 = (int(t2_box[0][0].item()), float(t2_box[0][1].item()))

        chosen_span: list[int] | None = None
        if valid_lookup:
            gi_np = np.asarray(gate_info, dtype=np.float32)
            best_score = -1.0
            best_item: tuple[int, int, list[int]] | None = None
            best_hedge_score = -1.0
            best_hedge_item: tuple[int, int, list[int]] | None = None
            for b_idx, (mlen, ep, span, p_th) in enumerate(valid_lookup):
                pr = float(gi_np[b_idx, 0])
                rk = int(gi_np[b_idx, 1])
                passes_direct = (rk == 0) or (
                    rk < 3 and pr >= p_th and (not want_tree or pr >= 0.65)
                )
                if passes_direct and pr > best_score:
                    best_score = pr
                    best_item = (mlen, ep, span)
                elif (
                    want_tree
                    and int(span[0]) != tok0_int
                    and ((rk < 3 and pr >= p_th) or (pr >= 0.16 and p0_val < 0.82))
                    and pr > best_hedge_score
                ):
                    best_hedge_score = pr
                    best_hedge_item = (mlen, ep, span)
            if best_item is not None:
                meta["chosen_mlen"], meta["chosen_ep"], chosen_span = best_item
            elif best_hedge_item is not None:
                # Uncertain non-top1 lookup match: hedge with a compact 2-branch Lookup-MTP tree!
                hedge_cand = best_hedge_item
        elif bool(gate_info.item()):
            chosen_span = list(short_cand) if short_cand is not None else None

        if chosen_span is not None:
            meta["short_accepted"] = True
            rest_embs = _embed_ids(runtime, hot_embed, [chosen_span])
            verify_embs = mx.concatenate([emb0, rest_embs], axis=1)
            return list(chosen_span), verify_embs, [], [], meta

        # Gate rejected (or deferred into 2-branch hedge tree): reuse step 0's exact MTP output.
        if hedge_cand is None:
            meta["short_rejected"] = True
        draft_embs.append(emb0)
        next_emb = _embed_ids(runtime, hot_embed, [[tok0_int]])
        if tok0_int == eos_id:
            verify_embs = mx.concatenate([emb0, next_emb], axis=1)
            return [tok0_int], verify_embs, draft_q_idxs, draft_probs, meta

        if not can_chain:
            draft_ids.append(tok0_int)
            p0 = p0_val
            cum_conf = p0
            mrsp_probs.append(cum_conf)
            if (
                hedge_cand is None
                and not sampling
                and lookup_obj is not None
                and graft_limit > 0
                and max_draft >= 2
                and p0 >= 0.55
            ):
                g_lim = min(graft_limit, max_draft - 1)
                g_len, g_ep, g_span = lookup_obj.propose_graft(tok0_int, g_lim, min_len=5)
                if g_len >= 5 and g_span:
                    if eos_id is not None and eos_id in g_span:
                        g_span = g_span[: g_span.index(eos_id) + 1]
                    graft_embs = _embed_ids(runtime, hot_embed, [g_span])
                    draft_ids.extend(g_span)
                    for _ in g_span:
                        cum_conf *= 0.90
                        mrsp_probs.append(cum_conf)
                    meta["graft_accepted"] = True
                    meta["chosen_ep"] = g_ep
                    meta["chosen_mlen"] = g_len
                    meta["mrsp_probs"] = mrsp_probs
                    verify_embs = mx.concatenate([emb0, next_emb, graft_embs], axis=1)
                    return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta
            if hedge_cand is not None:
                # Cap MTP primary branch so total hedge tree stays <= 7 nodes (max_stack = 1).
                k_max = min(k_max, 3)
            if confidence_policy is not None and conf0 is not None:
                if not confidence_policy.should_continue_step(1, p0, cum_conf, max_draft):
                    meta["early_exit"] = 1 < k_base
                    if hedge_cand is not None:
                        h_mlen, h_ep, h_span = hedge_cand
                        lu_br = h_span[: min(len(h_span), 3, max_draft)]
                        tree = build_dfs_tree(token, [draft_ids, lu_br])
                        meta["spec_tree"] = tree
                        meta["tree_kind"] = "hedge"
                        meta["chosen_mlen"] = h_mlen
                        meta["chosen_ep"] = h_ep
                        meta["hedge_lookup_branch"] = lu_br
                        verify_embs = _embed_ids(runtime, hot_embed, [list(tree.tokens)])
                        return list(tree.tokens[1:]), verify_embs, [], [], meta
                    if want_tree and step0_top2 is not None:
                        tok2, p2 = step0_top2
                        tau_sib = (
                            confidence_policy.tau_sibling()
                            if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                            else 0.24
                        )
                        if tok2 != draft_ids[0] and p2 >= tau_sib:
                            tree = build_dfs_tree(token, [draft_ids, [tok2]])
                            emb_tok2 = _embed_ids(runtime, hot_embed, [[tok2]])
                            verify_embs = mx.concatenate([emb0, next_emb, emb_tok2], axis=1)
                            meta["spec_tree"] = tree
                            meta["tree_kind"] = "fork"
                            return list(tree.tokens[1:]), verify_embs, [], [], meta
                    verify_embs = mx.concatenate([emb0, next_emb], axis=1)
                    if not sampling:
                        meta["mrsp_probs"] = mrsp_probs
                    return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta
            if k_base == 1 and confidence_policy is None and hedge_cand is None:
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
            meta["steps_run"] += 1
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

    # Per-step sync path (supports Dinkelbach optimal stopping, Mid-Tree SA-IS grafting, and compact trees).
    cur_emb = emb0 if start_j == 0 else next_emb
    assert cur_emb is not None
    for j in range(start_j, k_max):
        draft_embs.append(cur_emb)
        t2_box = []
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
            top2_out=(t2_box if (j == 0 and want_tree) else None),
        )
        meta["steps_run"] += 1
        step_eval: list[mx.array] = [tok_d, z]
        if conf_d is not None:
            step_eval.append(conf_d)
        if t2_box:
            step_eval.extend([t2_box[0][0], t2_box[0][1]])
        mx.eval(*step_eval, draft_state.cache)
        tid = int(tok_d.item())
        if j == 0 and t2_box:
            step0_top2 = (int(t2_box[0][0].item()), float(t2_box[0][1].item()))
        draft_ids.append(tid)
        cur_emb = _embed_ids(runtime, hot_embed, [[tid]])
        if eos_id is not None and tid == eos_id:
            break
        step_done = j + 1
        p_j = float(conf_d.item()) if conf_d is not None else 1.0
        cum_conf *= p_j
        mrsp_probs.append(cum_conf)

        # Mid-Tree SA-IS Grafting (Track 4 Section 5.2): when no root match hit and MTP drafts
        # a confident d_1 (p_1 >= 0.55), graft a >=5-token verbatim suffix at 0 extra MTP steps!
        if (
            step_done == 1
            and hedge_cand is None
            and not sampling
            and lookup_obj is not None
            and graft_limit > 0
            and max_draft >= 2
            and p_j >= 0.55
        ):
            g_lim = min(graft_limit, max_draft - 1)
            g_len, g_ep, g_span = lookup_obj.propose_graft(tid, g_lim, min_len=5)
            if g_len >= 5 and g_span:
                if eos_id is not None and eos_id in g_span:
                    g_span = g_span[: g_span.index(eos_id) + 1]
                graft_embs = _embed_ids(runtime, hot_embed, [g_span])
                draft_ids.extend(g_span)
                for _ in g_span:
                    cum_conf *= 0.90
                    mrsp_probs.append(cum_conf)
                meta["graft_accepted"] = True
                meta["chosen_ep"] = g_ep
                meta["chosen_mlen"] = g_len
                meta["mrsp_probs"] = mrsp_probs
                verify_embs = mx.concatenate([*draft_embs, cur_emb, graft_embs], axis=1)
                return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta

        if confidence_policy is not None and conf_d is not None:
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

    # Pattern 1: Compact 2-Branch Unified Lookup-MTP Hedge Tree (T <= 7, max_stack = 1, 0 cooldown)
    if hedge_cand is not None and draft_ids:
        h_mlen, h_ep, h_span = hedge_cand
        lu_cap = min(len(h_span), max(1, 7 - 1 - len(draft_ids)), max_draft)
        lu_br = h_span[:lu_cap]
        if lu_br and lu_br[0] != draft_ids[0]:
            tree = build_dfs_tree(token, [draft_ids, lu_br])
            meta["spec_tree"] = tree
            meta["tree_kind"] = "hedge"
            meta["chosen_mlen"] = h_mlen
            meta["chosen_ep"] = h_ep
            meta["hedge_lookup_branch"] = lu_br
            verify_embs = _embed_ids(runtime, hot_embed, [list(tree.tokens)])
            return list(tree.tokens[1:]), verify_embs, [], [], meta

    # Pattern 2: Selective Depth-1 Sibling Fork on greedy pure MTP (0 extra MTP steps, max_stack = 1)
    if want_tree and step0_top2 is not None and draft_ids and len(draft_ids) + 2 <= 8:
        tok2, p2 = step0_top2
        tau_sib = (
            confidence_policy.tau_sibling()
            if isinstance(confidence_policy, DinkelbachStoppingPolicy)
            else 0.30
        )
        if tok2 != draft_ids[0] and p2 >= tau_sib:
            tree = build_dfs_tree(token, [draft_ids, [tok2]])
            emb_tok2 = _embed_ids(runtime, hot_embed, [[tok2]])
            verify_embs = mx.concatenate([*draft_embs, cur_emb, emb_tok2], axis=1)
            meta["spec_tree"] = tree
            meta["tree_kind"] = "fork"
            return list(tree.tokens[1:]), verify_embs, [], [], meta

    if not sampling and len(mrsp_probs) == len(draft_ids) + 1:
        meta["mrsp_probs"] = mrsp_probs
    verify_embs = mx.concatenate([*draft_embs, cur_emb], axis=1)
    return draft_ids, verify_embs, draft_q_idxs, draft_probs, meta


def _verify_and_commit(
    runtime: Any,
    state: ModelState,
    candidates: list[int],
    candidate_embs: mx.array,
    *,
    mrsp_probs: list[float] | None = None,
    mrsp_tau: float = 0.45,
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
                    ".gpu_lru_tags",
                    ".gpu_lru_stamps",
                    ".gpu_lru_step",
                    ".gpu_lru_y",
                    ".gpu_lru_i",
                    ".gpu_lru_k",
                    ".gpu_lru_ks",
                    ".gpu_lru_v",
                    ".gpu_lru_vs",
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
        live_idx_enabled=state.live_idx_enabled,
        _cache_uid=state._cache_uid,
        _alloc_gen=state._alloc_gen,
        _needs_cow_gdp=state._needs_cow_gdp,
    )
    state.cache = {}
    if mrsp_probs is not None and getattr(runtime.target, "bank", None) is not None:
        check = runtime.target.run(
            candidate_embs, work, mrsp_probs=mrsp_probs, mrsp_tau=mrsp_tau
        )
    else:
        check = runtime.target.run(candidate_embs, work)
    return check, work, has_gdp, gdp_backup


def _verify_tree(
    runtime: Any,
    state: ModelState,
    tree: SpecTree,
    tree_embs: mx.array,
) -> tuple[mx.array, ModelState, bool, dict[str, mx.array]]:
    """Run exact single-pass tree verification with DFS-stack GDP journaling and in-place DSA KV."""
    c = runtime.config
    has_gdp = any(kind == "M" for _, kind, _ in c.blocks)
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
                    ".gpu_lru_tags",
                    ".gpu_lru_stamps",
                    ".gpu_lru_step",
                    ".gpu_lru_y",
                    ".gpu_lru_i",
                    ".gpu_lru_k",
                    ".gpu_lru_ks",
                    ".gpu_lru_v",
                    ".gpu_lru_vs",
                )
            ):
                gdp_backup[k] = v
    tree_meta = {
        "parents": mx.array(tree.parents, dtype=mx.int8),
        "child_counts": mx.array(tree.child_counts, dtype=mx.uint8),
        "tree_mask": mx.array(tree.tree_mask, dtype=mx.uint16),
        "max_stack": int(tree.max_stack),
    }
    work = ModelState(
        state.position,
        state.cache,
        journal={} if has_gdp else None,
        mixer_chunk=state.mixer_chunk,
        live_kv=state.live_kv,
        live_idx=state.live_idx,
        live_q_cov=state.live_q_cov,
        live_kv_enabled=state.live_kv_enabled,
        live_kv_mode=state.live_kv_mode,
        live_idx_enabled=state.live_idx_enabled,
        tree_meta=tree_meta,
    )
    state.cache = {}
    check = runtime.target.run(tree_embs, work)
    work.tree_meta = None
    return check, work, has_gdp, gdp_backup


def _commit_verified_tree_state(
    runtime: Any,
    state: ModelState,
    work: ModelState,
    tree_embs: mx.array,
    path_nodes: list[int],
    check: mx.array,
    *,
    has_gdp: bool,
    gdp_backup: dict[str, mx.array],
) -> tuple[mx.array, ModelState]:
    """Bit-exact commit of ANY accepted tree path across GDP deltas and DSA KV/indexer tails."""
    c = len(path_nodes)
    path_mx = mx.array(path_nodes, dtype=mx.int32)
    if has_gdp:
        if work.journal:
            for name, history in work.journal.items():
                if isinstance(history, tuple) and history[0] == "tree_delta":
                    _, old_st, flog, klog, elog = history
                    work.cache[name] = metal.gdp_replay_deltas_path(
                        old_st, flog, klog, elog, path_mx
                    )
                elif isinstance(history, tuple) and history[0] == "tree_win_delta":
                    _, old_win, wlog = history
                    path_w = wlog[path_mx].swapaxes(0, 1)
                    work.cache[name] = mx.contiguous(
                        mx.concatenate([old_win, path_w], axis=1)[:, c:]
                    )
        else:
            work.journal = None
            work.position = state.position
            work.cache.update(gdp_backup)
            replay = runtime.target.run(tree_embs[:, path_mx, :], work)
            return replay, work
    compact_dsa_tree_path(work, state.position, path_nodes)
    work.journal = None
    check_path = (
        check[:, :c, :]
        if path_nodes == list(range(c))
        else check[:, path_mx, :]
    )
    return check_path, work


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
    orig_len: int | None = None,
    async_commit: bool = False,
) -> tuple[mx.array, ModelState]:
    """Commit `count` verified tokens cleanly, rolling back GDP state via O(1) journal or exact replay."""
    expected_len = len(candidates) if orig_len is None else int(orig_len)
    if count != expected_len:
        if not has_gdp:
            work.position = state.position + count
        elif work.journal and "__native_target__" in work.journal:
            t_eng, start_pos = work.journal["__native_target__"]
            t_eng.commit_deltas(work, start_pos, count, wait=not async_commit)
        elif work.journal:
            work.position = state.position + count
            for name, history in work.journal.items():
                if isinstance(history, tuple) and history[0] == "delta":
                    _, old_st, flog, klog, elog = history
                    if count < int(flog.shape[0]) + 1:
                        work.cache[name] = metal.gdp_replay_deltas(
                            old_st, flog, klog, elog, count
                        )
                elif isinstance(history, tuple) and history[0] == "win_delta":
                    _, old_win, wlog = history
                    if count < int(wlog.shape[0]) + 1:
                        work.cache[name] = mx.contiguous(
                            mx.concatenate(
                                [old_win, wlog[:count].swapaxes(0, 1)], axis=1
                            )[:, count:]
                        )
                elif count < len(history):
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
    ctx_len = int(len(prompt_arr))
    use_dinkelbach = os.environ.get("LAMQ_M5_DINKELBACH", "1") != "0"
    confidence_policy: DraftConfidencePolicy | DinkelbachStoppingPolicy | None
    if auto_depth and use_mtp and base_steps >= 2:
        if use_dinkelbach:
            _tf = float(os.environ.get("LAMQ_M5_DINK_FLOOR", "0.32"))
            _tc = float(os.environ.get("LAMQ_M5_DINK_CEIL", "0.54"))
            _tp = float(os.environ.get("LAMQ_M5_DINK_PRIOR", "0.42"))
            confidence_policy = DinkelbachStoppingPolicy(
                base_steps=base_steps,
                max_steps=min(7, max(base_steps, 7)),
                ctx_len=ctx_len,
                tau_floor=_tf,
                tau_ceil=_tc,
                prior_tau=_tp,
            )
        else:
            confidence_policy = DraftConfidencePolicy(
                base_steps=base_steps,
                max_steps=min(5, max(base_steps, 5)),
                extend_cum_threshold=0.75,
                extend_step_threshold=0.80,
                early_exit_step_threshold=0.25,
                early_exit_cum_threshold=0.20,
            )
    else:
        confidence_policy = None

    use_lookup = bool(use_prompt_lookup) and image is None and max_lookup > 0
    lookup: PromptLookup | None = None
    lookup_checks = 0
    lookup_matches = 0
    # Context-aware Dinkelbach lookup caps (MTP hi5 131K gate keeps n>=3 fast and lossless at all depths!)
    base_lookup_cap = min(max_lookup, 7)
    streak_lookup_cap = min(max_lookup, 14 if ctx_len <= 8192 else 7)
    graft_cap = 3
    lookup_steps = base_lookup_cap
    lookup_streak = 0
    short_lookup_checks = 0
    short_lookup_matches = 0
    graft_checks = 0
    graft_matches = 0
    mrsp_pruned = 0
    tree_checks = 0
    tree_alt_wins = 0
    tree_accepted = 0
    mtp_blocks = 0
    mtp_early_exits = 0
    mtp_extended_blocks = 0
    allow_tree_verify = (
        os.environ.get("LAMQ_M5_TREE_VERIFY", "1") == "1"
        and bool(getattr(runtime.target, "supports_tree_verify", False))
        and not sampling
    )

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
    # Under sampling with top_p < 1, pruning below min_p alters full-vocab logsumexp prior;
    # keep Cert5p1 pruning strictly to greedy or pure-min_p (top_p == 1.0) regimes.
    can_prune_full = (not sampling) or (min_p > 0.0 and top_p >= 1.0)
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

    nat_mtp_active = None
    if (
        use_mtp
        and (not sampling)
        and runtime.mtp is not None
        and hasattr(runtime.mtp, "_get_native_mtp")
        and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
    ):
        _nm = runtime.mtp._get_native_mtp()
        if _nm is not None and _nm.has_full_hi5:
            _arows = _build_adaptive_active_rows(runtime, prompt_arr, _nm.full_vocab_size)
            if _arows is not None and _arows.size > 0 and _nm.set_active_rows(_arows) > 0:
                nat_mtp_active = _nm

    fused_kv_draft_ok = (
        use_mtp
        and (not sampling)
        and os.environ.get("LAMQ_M5_FUSED_KV_DRAFT", "1") != "0"
    )
    pending_mtp_kv: tuple[list[int], Any, Any] | None = None

    def _flush_pending_mtp_kv() -> None:
        nonlocal pending_mtp_kv
        if pending_mtp_kv is None:
            return
        p_toks, p_kv_hids, _ = pending_mtp_kv
        pending_mtp_kv = None
        kv_step_fn = getattr(runtime.mtp, "kv_only_step", runtime.mtp.draft_step)
        nat_m_f = runtime.mtp._get_native_mtp() if hasattr(runtime.mtp, "_get_native_mtp") else None
        if (
            nat_m_f is not None
            and nat_m_f.can_run(draft_state, len(p_toks))
            and all(0 <= tk < nat_m_f.hot_embed_rows for tk in p_toks)
        ):
            runtime.mtp.kv_only_step(None, p_kv_hids, draft_state, token_ids=p_toks)
        else:
            p_embs = _embed_ids(runtime, active_hot_embed, [p_toks])
            p_h = p_kv_hids.to_mx() if hasattr(p_kv_hids, "to_mx") else p_kv_hids
            kv_step_fn(p_embs, p_h, draft_state)

    try:
        yield token
        while remaining > 0 and token != eos_id:
            cycle_t0 = time.perf_counter()
            _check_cancelled()

            # Single-token fallback when only 1 token remains or neither MTP nor lookup can propose.
            can_nat_temp = (not sampling) or (2.0**-126 <= temp <= 2.0**126)
            if remaining == 1 or (not use_mtp and lookup is None):
                t_eng = (
                    runtime.target._get_native_target()
                    if (can_nat_temp and hasattr(runtime.target, "_get_native_target"))
                    else None
                )
                if (
                    t_eng is not None
                    and t_eng.has_lm_head
                    and t_eng.can_run(None, state, t=1)
                    and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
                ):
                    use_hot_1 = t_eng.can_hot_embed([token])
                    emb_1 = None if use_hot_1 else _embed_ids(runtime, active_hot_embed, [[token]])
                    if sampling:
                        u0 = float(_m5_draw_uniforms_np(1, next_key())[0])
                        h, tok_s = t_eng.step_sample(
                            emb_1, state,
                            token_ids=[token] if use_hot_1 else None,
                            return_hidden_ref=True,
                            temp=temp, min_p=min_p, top_p=top_p, top_k=top_k, u_val=u0,
                            cert_allow_prune=can_prune_full, cert_log_margin=full_margin,
                        )
                        produced = [tok_s]
                    else:
                        h, winners_nat = t_eng.step(
                            emb_1, state,
                            token_ids=[token] if use_hot_1 else None,
                            return_hidden_ref=True,
                            save_delta=False, score_mode=1,
                        )
                        produced = [int(winners_nat[0])]
                else:
                    emb = _embed_ids(runtime, active_hot_embed, [[token]])
                    h = runtime.target.run(emb, state)
                    lg = _score_full_logits(
                        runtime, active_draft_head, h, pruned=can_prune_full, log_margin=full_margin
                    )[0, 0]
                    choice = sample_nano_token(lg, temp, min_p, top_p, top_k, key=next_key())
                    mx.eval(choice, state.cache)
                    produced = [int(choice.item())]
            else:
                mark = draft_state.position + (len(pending_mtp_kv[0]) if pending_mtp_kv is not None else 0)
                max_prop = remaining - 1
                was_cooling = bool(lookup is not None and lookup.in_cooldown)
                # Allow direct long verbatim lookup (>=12 tokens) for both Plain and MTP.
                # Keep T = 1 + len(guesses) <= 8 whenever native Metal 4 target is active so
                # lookup bursts never fall out of Metal 4 or tear down FastArenaRing!
                allow_direct_long = lookup is not None
                _nat_tgt_cap = (
                    7
                    if (
                        hasattr(runtime.target, "_get_native_target")
                        and runtime.target._get_native_target() is not None
                    )
                    else max_lookup
                )
                long_limit = min(
                    max_prop,
                    _nat_tgt_cap,
                    max_lookup if ctx_len <= 8192 else streak_lookup_cap,
                )
                guesses = (
                    lookup.propose(long_limit)
                    if (allow_direct_long and long_limit >= 1)
                    else []
                )
                if guesses and lookup is not None and lookup.last_match_len < 20 and len(guesses) > lookup_steps:
                    guesses = guesses[:lookup_steps]
                from_history = bool(guesses)
                from_short_history = False
                from_graft = False
                spec_tree: SpecTree | None = None
                tree_kind: str | None = None
                hedge_lookup_branch: list[int] | None = None
                draft_q_idxs: list[mx.array] = []
                draft_probs: list[mx.array] = []
                mrsp_probs_cur: list[float] | None = None
                draft_t0 = time.perf_counter()
                draft_steps_run = 0

                if from_history:
                    _flush_pending_mtp_kv()
                    if eos_id is not None and eos_id in guesses:
                        guesses = guesses[: guesses.index(eos_id) + 1]
                    lookup_checks += 1
                    candidates = [token, *guesses]
                    candidate_embs = None
                    # Never MRSP-prune active verbatim lookup streaks (acceptance ~90-100%).
                elif not use_mtp:
                    # No long lookup hit and no MTP companion: single target decode step.
                    t_eng = (
                        runtime.target._get_native_target()
                        if (can_nat_temp and hasattr(runtime.target, "_get_native_target"))
                        else None
                    )
                    if (
                        t_eng is not None
                        and t_eng.has_lm_head
                        and t_eng.can_run(None, state, t=1)
                        and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
                    ):
                        use_hot_1 = t_eng.can_hot_embed([token])
                        emb_1 = None if use_hot_1 else _embed_ids(runtime, active_hot_embed, [[token]])
                        if sampling:
                            u0 = float(_m5_draw_uniforms_np(1, next_key())[0])
                            h, tok_s = t_eng.step_sample(
                                emb_1, state,
                                token_ids=[token] if use_hot_1 else None,
                                return_hidden_ref=True,
                                temp=temp, min_p=min_p, top_p=top_p, top_k=top_k, u_val=u0,
                                cert_allow_prune=can_prune_full, cert_log_margin=full_margin,
                            )
                            produced = [tok_s]
                        else:
                            h, winners_nat = t_eng.step(
                                emb_1, state,
                                token_ids=[token] if use_hot_1 else None,
                                return_hidden_ref=True,
                                save_delta=False, score_mode=1,
                            )
                            produced = [int(winners_nat[0])]
                    else:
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
                    lookup_cands: list[tuple[int, int, list[int], float]] | None = None
                    short_cand: list[int] | None = None
                    short_gate_prob = 0.25
                    if lookup is not None and not was_cooling and max_prop >= 3:
                        s_lim = min(max_prop, base_lookup_cap)
                        # Multi-match SA-IS (up to 2 distinct continuations, down to n>=3, MTP-gated!)
                        min_m = int(os.environ.get("LAMQ_M5_LU_MIN_M", "3"))
                        raw_multi = lookup.propose_multi(s_lim, min_len=min_m, max_branches=2)
                        if raw_multi:
                            built_cands: list[tuple[int, int, list[int], float]] = []
                            for mlen, ep, sp in raw_multi:
                                if mlen >= 12:
                                    p_th, sp_cap = 0.20, base_lookup_cap
                                elif mlen >= 8:
                                    p_th, sp_cap = 0.15, min(base_lookup_cap, 6)
                                elif mlen >= 5:
                                    p_th, sp_cap = 0.25, min(base_lookup_cap, 5)
                                else:
                                    p_th, sp_cap = 0.45, min(base_lookup_cap, 4)
                                sp = sp[: min(len(sp), sp_cap)]
                                if eos_id is not None and eos_id in sp:
                                    sp = sp[: sp.index(eos_id) + 1]
                                if sp:
                                    built_cands.append((mlen, ep, sp, p_th))
                            if built_cands:
                                lookup_cands = built_cands
                    kv_pref_cur: tuple[list[int], Any, Any] | None = None
                    if pending_mtp_kv is not None:
                        _nm_p = (
                            runtime.mtp._get_native_mtp()
                            if (fused_kv_draft_ok and hasattr(runtime.mtp, "_get_native_mtp"))
                            else None
                        )
                        if (
                            _nm_p is not None
                            and _nm_p.has_draft_head
                            and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
                            and _nm_p.can_run(draft_state, len(pending_mtp_kv[0]) + 1)
                        ):
                            kv_pref_cur = pending_mtp_kv
                            pending_mtp_kv = None
                        else:
                            _flush_pending_mtp_kv()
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
                        lookup_cands=lookup_cands,
                        lookup_obj=lookup if not was_cooling else None,
                        graft_limit=graft_cap if (not sampling and lookup is not None and not was_cooling) else 0,
                        allow_tree=allow_tree_verify,
                        kv_prefix=kv_pref_cur,
                    )
                    draft_steps_run = int(dmeta.get("steps_run", 0))
                    mrsp_probs_cur = dmeta.get("mrsp_probs")
                    spec_tree = dmeta.get("spec_tree")
                    tree_kind = dmeta.get("tree_kind")
                    hedge_lookup_branch = dmeta.get("hedge_lookup_branch")
                    if spec_tree is not None:
                        tree_checks += 1
                        mtp_blocks += 1
                    elif dmeta["short_accepted"]:
                        assert lookup is not None
                        if dmeta["chosen_ep"]:
                            lookup.set_cursor(int(dmeta["chosen_ep"]))
                        else:
                            lookup.confirm_short()
                        from_short_history = True
                        if int(dmeta.get("chosen_mlen", 0)) < 12:
                            short_lookup_checks += 1
                        lookup_checks += 1
                        if not sampling:
                            mrsp_probs_cur = [1.0] + [0.90 ** (idx + 1) for idx in range(len(guesses))]
                    elif dmeta["graft_accepted"]:
                        assert lookup is not None
                        if dmeta["chosen_ep"]:
                            lookup.set_cursor(int(dmeta["chosen_ep"]))
                        from_graft = True
                        graft_checks += 1
                        lookup_checks += 1
                        mtp_blocks += 1
                    else:
                        if dmeta["short_rejected"] and lookup is not None:
                            lookup.reject_short()
                        mtp_blocks += 1
                        if dmeta["early_exit"]:
                            mtp_early_exits += 1
                        if dmeta["extended"]:
                            mtp_extended_blocks += 1
                    candidates = [token, *guesses]
                draft_s = time.perf_counter() - draft_t0

                if spec_tree is not None:
                    verify_t0 = time.perf_counter()
                    t_eng_tree = (
                        runtime.target._get_native_target()
                        if hasattr(runtime.target, "_get_native_target")
                        else None
                    )
                    use_native_tree = (
                        t_eng_tree is not None
                        and t_eng_tree.has_lm_head
                        and spec_tree.size <= 8
                        and spec_tree.max_stack <= 4
                        and t_eng_tree.can_run(None, state, t=spec_tree.size)
                    )
                    if use_native_tree:
                        start_pos_t = int(state.position)
                        tree_toks = list(spec_tree.tokens)
                        use_hot_t = (candidate_embs is None) and t_eng_tree.can_hot_embed(tree_toks)
                        if not use_hot_t and candidate_embs is None:
                            candidate_embs = _embed_ids(runtime, active_hot_embed, [tree_toks])
                        check, winners_list = t_eng_tree.step_tree_greedy(
                            None if use_hot_t else candidate_embs,
                            state,
                            spec_tree,
                            token_ids=tree_toks if use_hot_t else None,
                            return_hidden_ref=True,
                        )
                        produced, path_nodes = verify_tree_greedy(spec_tree, winners_list)
                        verify_s = time.perf_counter() - verify_t0
                    else:
                        if candidate_embs is None:
                            candidate_embs = _embed_ids(runtime, active_hot_embed, [list(spec_tree.tokens)])
                        check, work, has_gdp, gdp_backup = _verify_tree(
                            runtime, state, spec_tree, candidate_embs
                        )
                        v_logits = _score_full_logits(
                            runtime,
                            active_draft_head,
                            check,
                            pruned=can_prune_full,
                            extra_seeds=list(spec_tree.tokens[1:]),
                            log_margin=full_margin,
                        )[0]
                        winners = mx.argmax(v_logits, axis=-1)
                        mx.eval(winners, work.cache)
                        produced, path_nodes = verify_tree_greedy(spec_tree, winners.tolist())
                        verify_s = time.perf_counter() - verify_t0

                    accepted = len(path_nodes) - 1
                    stats.blocks += 1
                    stats.proposed += spec_tree.size - 1
                    stats.accepted += accepted
                    tree_accepted += accepted
                    if len(path_nodes) >= 2 and path_nodes != list(range(len(path_nodes))):
                        tree_alt_wins += 1
                    if (
                        tree_kind == "hedge"
                        and hedge_lookup_branch
                        and lookup is not None
                        and accepted >= 1
                        and produced[0] == hedge_lookup_branch[0]
                    ):
                        lookup_checks += 1
                        lookup_matches += accepted
                        if dmeta.get("chosen_ep"):
                            lookup.set_cursor(int(dmeta["chosen_ep"]))
                        if accepted >= len(hedge_lookup_branch) and accepted >= 2:
                            lookup_streak = 1
                            lookup_steps = base_lookup_cap

                    prev_h = h
                    count = len(path_nodes)
                    will_continue_t = (remaining > len(produced)) and (eos_id is None or eos_id not in produced)
                    if use_native_tree:
                        t_eng_tree.commit_tree_path(state, start_pos_t, path_nodes, wait=not (use_mtp and will_continue_t))
                        if path_nodes == list(range(count)):
                            check_path = check[:, :count]
                        elif hasattr(check, "gather_rows"):
                            check_path = check.gather_rows(path_nodes)
                        else:
                            check_path = check[:, mx.array(path_nodes, dtype=mx.int32), :]
                    else:
                        check_path, state = _commit_verified_tree_state(
                            runtime,
                            state,
                            work,
                            candidate_embs,
                            path_nodes,
                            check,
                            has_gdp=has_gdp,
                            gdp_backup=gdp_backup,
                        )
                    if use_mtp:
                        kv_step = getattr(runtime.mtp, "kv_only_step", runtime.mtp.draft_step)
                        draft_state.position = mark + 1
                        if accepted > 0:
                            tail_toks = [int(spec_tree.tokens[idx]) for idx in path_nodes[1:]]
                            will_continue = will_continue_t
                            nat_m_t = runtime.mtp._get_native_mtp() if hasattr(runtime.mtp, "_get_native_mtp") else None
                            if (
                                fused_kv_draft_ok
                                and will_continue
                                and accepted <= 7
                                and nat_m_t is not None
                                and nat_m_t.has_draft_head
                                and nat_m_t.can_run(draft_state, accepted + 1)
                            ):
                                pending_mtp_kv = (tail_toks, check_path[:, :accepted], check_path)
                            elif (
                                nat_m_t is not None
                                and nat_m_t.can_run(draft_state, accepted)
                                and all(0 <= tk < nat_m_t.hot_embed_rows for tk in tail_toks)
                            ):
                                runtime.mtp.kv_only_step(None, check_path[:, :accepted], draft_state, token_ids=tail_toks)
                            else:
                                if candidate_embs is None:
                                    candidate_embs = _embed_ids(runtime, active_hot_embed, [list(spec_tree.tokens)])
                                path_tail_mx = mx.array(path_nodes[1:], dtype=mx.int32)
                                kv_step(
                                    candidate_embs[:, path_tail_mx, :],
                                    check_path[:, :accepted].to_mx() if hasattr(check_path, "to_mx") else check_path[:, :accepted],
                                    draft_state,
                                )
                    h = check_path[:, -1:]
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy):
                        confidence_policy.record_cycle(
                            verify_t=spec_tree.size,
                            emitted=len(produced),
                            cycle_ms=(time.perf_counter() - cycle_t0) * 1e3,
                            verify_ms=verify_s * 1e3,
                            draft_steps=draft_steps_run,
                            draft_ms=draft_s * 1e3,
                            update_verify_bucket=False,
                        )
                else:
                    orig_cand_len = len(candidates)
                    is_lookup_proposal = from_history or from_short_history or from_graft
                    tau_cur = (
                        confidence_policy.tau_chain(max(1, len(guesses) - 1))
                        if isinstance(confidence_policy, DinkelbachStoppingPolicy)
                        else 0.45
                    )
                    _bank_cache = getattr(getattr(runtime.target, "bank", None), "cache", None)
                    _la_ring = getattr(_bank_cache, "_lookahead_ring", None) if _bank_cache is not None else None
                    _misses_before = int(getattr(_la_ring, "misses", 0)) if _la_ring is not None else -1
                    verify_t0 = time.perf_counter()
                    native_q_m5 = dmeta.get("native_q") if (not from_history and use_mtp) else None
                    can_nat_v_samp = (not sampling) or (
                        can_nat_temp and (is_lookup_proposal or native_q_m5 is not None)
                    )
                    t_eng_v = (
                        runtime.target._get_native_target()
                        if (
                            can_nat_v_samp
                            and hasattr(runtime.target, "_get_native_target")
                            and (draft_head is None or draft_head is getattr(runtime, "draft_head", None))
                        )
                        else None
                    )
                    if (
                        t_eng_v is not None
                        and t_eng_v.has_lm_head
                        and t_eng_v.can_run(None, state, t=orig_cand_len)
                    ):
                        has_gdp = any(kind == "M" for _, kind, _ in runtime.config.blocks)
                        gdp_backup = {}
                        start_pos_v = int(state.position)
                        work = ModelState(
                            state.position,
                            state.cache,
                            journal={} if has_gdp else None,
                            mixer_chunk=state.mixer_chunk,
                            live_kv=state.live_kv,
                            live_idx=state.live_idx,
                            live_q_cov=state.live_q_cov,
                            live_kv_enabled=state.live_kv_enabled,
                            live_kv_mode=state.live_kv_mode,
                            live_idx_enabled=state.live_idx_enabled,
                            _cache_uid=state._cache_uid,
                            _alloc_gen=state._alloc_gen,
                            _needs_cow_gdp=state._needs_cow_gdp,
                        )
                        state.cache = {}
                        use_hot_v = (candidate_embs is None) and t_eng_v.can_hot_embed(candidates)
                        if not use_hot_v and candidate_embs is None:
                            candidate_embs = _embed_ids(runtime, active_hot_embed, [candidates])
                        if sampling:
                            u_acc_m5 = _m5_draw_uniforms_np(len(guesses), next_key())
                            u_fin_m5 = float(_m5_draw_uniforms_np(1, next_key())[0])
                            if is_lookup_proposal:
                                d_mode_m5, q_sel_m5, q_cnt_m5, q_str_m5, q_ids_m5, q_prs_m5 = 0, None, None, 0, None, None
                            else:
                                assert native_q_m5 is not None
                                d_mode_m5 = 1
                                q_sel_m5, q_cnt_m5, q_str_m5, q_ids_m5, q_prs_m5 = native_q_m5
                            check, produced, accepted = t_eng_v.step_verify_sampled(
                                None if use_hot_v else candidate_embs,
                                work,
                                token_ids=candidates if use_hot_v else None,
                                return_hidden_ref=True,
                                temp=temp,
                                min_p=min_p,
                                top_p=top_p,
                                top_k=top_k,
                                proposals=guesses,
                                draft_q_sel=q_sel_m5,
                                draft_mode=d_mode_m5,
                                draft_q_cnt=q_cnt_m5,
                                draft_q_stride=q_str_m5,
                                draft_q_ids_np=q_ids_m5,
                                draft_q_probs_np=q_prs_m5,
                                u_accept=u_acc_m5,
                                u_final=u_fin_m5,
                                save_delta=has_gdp,
                                cert_allow_prune=can_prune_full,
                                cert_log_margin=full_margin,
                            )
                            if has_gdp and work.journal is not None:
                                work.journal["__native_target__"] = (t_eng_v, start_pos_v)
                            t_actual = int(check.shape[1])
                            if t_actual < orig_cand_len:
                                mrsp_pruned += orig_cand_len - t_actual
                                candidates = candidates[:t_actual]
                                guesses = guesses[: t_actual - 1]
                                if candidate_embs is not None:
                                    candidate_embs = candidate_embs[:, :t_actual]
                            depth = len(guesses)
                        else:
                            save_d = has_gdp and orig_cand_len >= 2
                            check, predictions = t_eng_v.step(
                                None if use_hot_v else candidate_embs,
                                work,
                                token_ids=candidates if use_hot_v else None,
                                return_hidden_ref=True,
                                save_delta=save_d,
                                mrsp_probs=mrsp_probs_cur if orig_cand_len >= 2 else None,
                                mrsp_tau=tau_cur,
                                score_mode=1,
                                extra_seeds=guesses if guesses else None,
                            )
                            if save_d and work.journal is not None:
                                work.journal["__native_target__"] = (t_eng_v, start_pos_v)
                            t_actual = int(check.shape[1])
                            if t_actual < orig_cand_len:
                                mrsp_pruned += orig_cand_len - t_actual
                                candidates = candidates[:t_actual]
                                guesses = guesses[: t_actual - 1]
                                if candidate_embs is not None:
                                    candidate_embs = candidate_embs[:, :t_actual]
                            depth = len(guesses)
                            accepted = next(
                                (i for i, g in enumerate(guesses) if g != predictions[i]), depth
                            )
                            produced = guesses[:accepted] + [int(predictions[accepted])]
                        verify_s = time.perf_counter() - verify_t0
                    else:
                        if candidate_embs is None:
                            candidate_embs = _embed_ids(runtime, active_hot_embed, [candidates])
                        check, work, has_gdp, gdp_backup = _verify_and_commit(
                            runtime,
                            state,
                            candidates,
                            candidate_embs,
                            mrsp_probs=mrsp_probs_cur if (not sampling) else None,
                            mrsp_tau=tau_cur,
                        )
                        # If MRSP pruned cold-bomb tail token(s) at L5/L9, trim candidate arrays cleanly!
                        t_actual = int(check.shape[1])
                        if t_actual < orig_cand_len:
                            mrsp_pruned += orig_cand_len - t_actual
                            candidates = candidates[:t_actual]
                            guesses = guesses[: t_actual - 1]
                            candidate_embs = candidate_embs[:, :t_actual]
                        depth = len(guesses)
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
                        verify_s = time.perf_counter() - verify_t0

                    stats.blocks += 1
                    stats.proposed += depth
                    stats.accepted += accepted

                    if from_history:
                        assert lookup is not None
                        lookup_matches += accepted
                        if accepted == depth:
                            if depth >= 11:
                                lookup_streak += 1
                                lookup_steps = streak_lookup_cap
                            elif depth >= base_lookup_cap:
                                lookup_streak += 1
                                lookup_steps = streak_lookup_cap if lookup_streak >= 2 else base_lookup_cap
                            else:
                                lookup_streak = 0
                                lookup_steps = base_lookup_cap
                        else:
                            lookup_streak = 0
                            lookup_steps = base_lookup_cap
                            if accepted < min(base_steps, (depth + 1) // 2):
                                lookup.reject()
                    elif from_short_history:
                        assert lookup is not None
                        if int(dmeta.get("chosen_mlen", 0)) < 12:
                            short_lookup_matches += accepted
                        lookup_matches += accepted
                        if accepted == depth:
                            lookup_streak = 1 if depth >= base_lookup_cap else 0
                            lookup_steps = base_lookup_cap
                        else:
                            lookup_streak = 0
                            lookup_steps = base_lookup_cap
                            if accepted < 2:
                                lookup.reject()
                    elif from_graft:
                        assert lookup is not None
                        graft_matches += max(0, accepted - 1)
                        lookup_matches += max(0, accepted - 1)
                        if accepted == depth and depth >= 3:
                            lookup_streak = 1
                            lookup_steps = base_lookup_cap
                        else:
                            lookup_streak = 0

                    prev_h = h
                    count = accepted + 1
                    will_continue_l = (remaining > len(produced)) and (eos_id is None or eos_id not in produced)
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
                        orig_len=orig_cand_len,
                        async_commit=(use_mtp and will_continue_l),
                    )

                    if use_mtp:
                        kv_step = getattr(runtime.mtp, "kv_only_step", runtime.mtp.draft_step)
                        nat_m_c = runtime.mtp._get_native_mtp() if hasattr(runtime.mtp, "_get_native_mtp") else None
                        if from_history:
                            # Long lookup skipped MTP during proposal: defer into fused KV+draft when count <= 7!
                            hist_toks = candidates[:count]
                            can_hot_h = (
                                nat_m_c is not None
                                and nat_m_c.can_run(draft_state, count)
                                and all(0 <= tk < nat_m_c.hot_embed_rows for tk in hist_toks)
                            )
                            if (
                                fused_kv_draft_ok
                                and will_continue_l
                                and count <= 7
                                and nat_m_c is not None
                                and nat_m_c.has_draft_head
                                and nat_m_c.can_run(draft_state, count + 1)
                                and hasattr(prev_h, "concat")
                            ):
                                mtp_h = prev_h if count == 1 else prev_h.concat(check[:, :accepted])
                                full_h = prev_h.concat(check[:, :count])
                                pending_mtp_kv = (hist_toks, mtp_h, full_h)
                            elif can_hot_h:
                                if count == 1:
                                    mtp_h = prev_h
                                elif hasattr(prev_h, "concat"):
                                    mtp_h = prev_h.concat(check[:, :accepted])
                                else:
                                    c_mx = check[:, :accepted].to_mx() if hasattr(check, "to_mx") else check[:, :accepted]
                                    mtp_h = mx.concatenate([prev_h, c_mx], axis=1)
                                runtime.mtp.kv_only_step(None, mtp_h, draft_state, token_ids=hist_toks)
                            else:
                                if candidate_embs is None:
                                    candidate_embs = _embed_ids(runtime, active_hot_embed, [candidates])
                                p_mx = prev_h.to_mx() if hasattr(prev_h, "to_mx") else prev_h
                                c_mx = check[:, :accepted].to_mx() if hasattr(check, "to_mx") else check[:, :accepted]
                                mtp_h = p_mx if count == 1 else mx.concatenate([p_mx, c_mx], axis=1)
                                kv_step(candidate_embs[:, :count], mtp_h, draft_state)
                        else:
                            # Step 0 already used `(emb(token), prev_h)`; overwrite only accepted tail with true target hidden states.
                            draft_state.position = mark + 1
                            if accepted > 0:
                                tail_toks = candidates[1:count]
                                will_continue = will_continue_l
                                if (
                                    fused_kv_draft_ok
                                    and will_continue
                                    and accepted <= 7
                                    and nat_m_c is not None
                                    and nat_m_c.has_draft_head
                                    and nat_m_c.can_run(draft_state, accepted + 1)
                                ):
                                    pending_mtp_kv = (tail_toks, check[:, :accepted], check)
                                else:
                                    can_hot_t = (
                                        nat_m_c is not None
                                        and nat_m_c.can_run(draft_state, accepted)
                                        and all(0 <= tk < nat_m_c.hot_embed_rows for tk in tail_toks)
                                    )
                                    if can_hot_t:
                                        runtime.mtp.kv_only_step(None, check[:, :accepted], draft_state, token_ids=tail_toks)
                                    else:
                                        if candidate_embs is None:
                                            candidate_embs = _embed_ids(runtime, active_hot_embed, [candidates])
                                        c_mx = check[:, :accepted].to_mx() if hasattr(check, "to_mx") else check[:, :accepted]
                                        kv_step(candidate_embs[:, 1:count], c_mx, draft_state)
                    h = check[:, -1:]
                    if isinstance(confidence_policy, DinkelbachStoppingPolicy) and not from_history:
                        _delta_misses = (
                            max(0, int(getattr(_la_ring, "misses", 0)) - _misses_before)
                            if (_la_ring is not None and _misses_before >= 0)
                            else None
                        )
                        _svc_ms = (
                            float(getattr(_la_ring, "service_ms_ewma", 0.0))
                            if _la_ring is not None
                            else None
                        )
                        _pred_acc = (
                            float(sum(mrsp_probs_cur[1 : 1 + depth]))
                            if (not is_lookup_proposal and mrsp_probs_cur and depth > 0)
                            else None
                        )
                        confidence_policy.record_cycle(
                            verify_t=len(candidates),
                            emitted=len(produced),
                            cycle_ms=(time.perf_counter() - cycle_t0) * 1e3,
                            verify_ms=verify_s * 1e3,
                            draft_steps=draft_steps_run,
                            draft_ms=draft_s * 1e3,
                            accepted=accepted if (not is_lookup_proposal and depth > 0) else None,
                            pred_acc=_pred_acc,
                            cold_misses=_delta_misses,
                            service_ms=_svc_ms,
                            update_verify_bucket=(
                                not is_lookup_proposal
                                and t_actual == orig_cand_len
                                and (_delta_misses is None or _delta_misses <= 4)
                            ),
                        )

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
        if hasattr(runtime.target, "_get_native_target"):
            _nt_end = runtime.target._get_native_target()
            if _nt_end is not None:
                _nt_end.sync()
        if nat_mtp_active is not None:
            nat_mtp_active.set_active_rows(None)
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
                    "graft_checks": graft_checks,
                    "graft_matches": graft_matches,
                    "mrsp_pruned": mrsp_pruned,
                    "tree_checks": tree_checks,
                    "tree_alt_wins": tree_alt_wins,
                    "tree_accepted": tree_accepted,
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
