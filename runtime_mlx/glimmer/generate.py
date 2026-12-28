"""Streaming generation, chunked prefill, native Metal 4 dispatch, and DFlash-2/PromptLookup speculative decode."""
from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.capacity import (
    InferenceCancelled,
    current_cancel_check,
    current_capacity_controller,
)
from ..common.dflash2 import DFlash2Cache, DFlash2Runner
from ..common.native_metal import mlx_prefill_wired_scope
from ..common.prompt_lookup import PromptLookup
from ..common.speculative import (
    DinkelbachStoppingPolicy,
    draw_token,
    sampling_probs,
    verify_deterministic,
    verify_sampled,
    verify_sampled_sparse_q,
)
from .cache import GlimmerKVCache
from .model import GlimmerModel
from .prompt_cache import GlimmerPromptCache, glimmer_disk_fingerprint


@dataclass
class GlimmerGenerationStats:
    """Timing and speculative decoding telemetry for one Muse Glimmer generation call."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    generation_tokens: int = 0
    prompt_s: float = 0.0
    decode_s: float = 0.0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    accepted: int = 0
    proposed: int = 0
    verify_rounds: int = 0
    lookup_hits: int = 0
    tokens_per_check: float | None = None
    used_native_metal: bool = False
    used_dflash2: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "prompt_cached_tokens": self.cached_tokens,
            "generation_tokens": self.generation_tokens,
            "decode_tokens": max(0, self.generation_tokens - 1),
            "prompt_s": self.prompt_s,
            "rounds_s": self.decode_s,
            "decode_s": self.decode_s,
            "prompt_tps": self.prompt_tps,
            "generation_tps": self.generation_tps,
            "accepted": self.accepted,
            "proposed": self.proposed,
            "verify_rounds": self.verify_rounds,
            "lookup_hits": self.lookup_hits,
            "tokens_per_check": self.tokens_per_check,
            "used_native_metal": self.used_native_metal,
            "used_dflash2": self.used_dflash2,
        }


@dataclass
class GlimmerGenerationChunk:
    """One incremental chunk emitted by `GlimmerGenerator.stream` / `generate_glimmer`."""

    text: str
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    tokens_per_check: float | None = None
    stats: dict[str, Any] | None = None


def _apply_min_p_logits(logits: mx.array, temp: float, min_p: float) -> mx.array:
    """Mask tokens with probability `< min_p * max_prob` before temperature sampling."""
    if temp <= 0.0 or min_p <= 0.0:
        return logits
    lg = logits.astype(mx.float32)
    inv_t = 1.0 / float(temp)
    max_lg = mx.max(lg, axis=-1, keepdims=True)
    # p(x) >= min_p * p_max  <=>  (lg - max_lg)/temp >= log(min_p)
    cutoff = max_lg + float(math.log(max(min_p, 1e-12))) * float(temp)
    return mx.where(lg >= cutoff, lg, -math.inf)


def _sample_from_logits(
    logits_1d: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    key: mx.array | None = None,
) -> int:
    """Sample or greedily pick one token ID from a 1D `[V]` logit vector."""
    if temp <= 0.0:
        tok = mx.argmax(logits_1d.astype(mx.float32), axis=-1)
        mx.eval(tok)
        return int(tok.item())
    filtered = _apply_min_p_logits(logits_1d, temp, min_p)
    probs = sampling_probs(filtered, temp=temp, top_p=top_p, top_k=top_k)
    tok = draw_token(probs, key)
    mx.eval(tok)
    return int(tok.item())


def _normalize_logits_3d(logits: mx.array) -> mx.array:
    if logits.ndim == 1:
        return logits[None, None, :]
    if logits.ndim == 2:
        return logits[None, :, :]
    return logits


def _forward_step(
    model: GlimmerModel,
    token_id: int,
    cache: GlimmerKVCache,
    *,
    capture_layers: Sequence[int] | None = None,
) -> tuple[mx.array, dict[int, mx.array] | None, bool]:
    """Dispatch single-token decode to `native_engine` if attached, else seamless MLX fallback."""
    eng = model.native_engine
    if eng is not None:
        cache.ensure_allocated(cache.offset + 1, batch_size=1)
        eng.bind_cache(cache)
        lg, tapped = eng.step(int(token_id), cache, capture_layers=capture_layers)
        return _normalize_logits_3d(lg), tapped, True
    inp = mx.array([[int(token_id)]], dtype=mx.int32)
    lg, tapped, _ = model.forward_with_taps(inp, cache=cache, capture_layers=capture_layers)
    return _normalize_logits_3d(lg), (tapped if capture_layers else None), False


def _forward_verify_block(
    model: GlimmerModel,
    token_ids: Sequence[int],
    cache: GlimmerKVCache,
    *,
    capture_layers: Sequence[int] | None = None,
) -> tuple[mx.array, dict[int, mx.array] | None, bool]:
    """Dispatch multi-token speculative verification (`T=2..16`) to `native_engine` or MLX."""
    eng = model.native_engine
    t_len = len(token_ids)
    if eng is not None:
        cache.ensure_allocated(cache.offset + t_len, batch_size=1)
        eng.bind_cache(cache)
        lg, tapped = eng.verify_block(list(token_ids), cache, capture_layers=capture_layers)
        return _normalize_logits_3d(lg), tapped, True
    inp = mx.array([[int(t) for t in token_ids]], dtype=mx.int32)
    lg, tapped, _ = model.forward_with_taps(inp, cache=cache, capture_layers=capture_layers)
    return _normalize_logits_3d(lg), (tapped if capture_layers else None), False


def _rollback_cache(model: GlimmerModel, cache: GlimmerKVCache, n_keep: int, start_pos: int) -> None:
    """Roll back KV cache to `start_pos + n_keep` via native engine or MLX cache trim."""
    target_pos = int(start_pos) + int(n_keep)
    eng = model.native_engine
    if eng is not None and hasattr(eng, "rollback"):
        eng.rollback(cache, int(n_keep), int(start_pos))
        cache.offset = target_pos
        return
    excess = cache.offset - target_pos
    if excess > 0:
        cache.trim(excess)


def _drafter_tap_layers(model: GlimmerModel, drafter: Any | None) -> tuple[int, ...] | None:
    if drafter is None:
        return None
    raw = getattr(drafter, "target_layer_ids", None)
    if raw is None and hasattr(drafter, "config"):
        raw = getattr(drafter.config, "target_layer_ids", None)
    if raw is not None:
        return tuple(int(i) for i in raw if 0 <= int(i) < model.config.num_hidden_layers)
    return model.config.effective_target_layer_ids


def _concat_tapped_hidden(
    tapped: dict[int, mx.array] | None,
    tap_layers: Sequence[int] | None,
) -> mx.array | None:
    """Concatenate ordered `LayerInputs` `[B, L, H]` along the last axis into `[B, L, num_taps * H]`."""
    if not tapped:
        return None
    order = tuple(tap_layers) if tap_layers else tuple(sorted(tapped.keys()))
    parts = [tapped[li] for li in order if li in tapped]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)


def _drafter_feed_context(
    drafter: Any | None,
    tapped: dict[int, mx.array] | None,
    token_ids: Sequence[int],
    *,
    is_prefill: bool = False,
    draft_cache: Any | None = None,
    tap_layers: Sequence[int] | None = None,
    start_pos: int = 0,
    draft_pos_offset: int = 0,
) -> None:
    """Push newly committed target `LayerInputs` into a `DFlash2Runner` or duck-typed drafter."""
    if drafter is None or not tapped:
        return
    if hasattr(drafter, "append_target_hidden") and draft_cache is not None:
        cat_h = _concat_tapped_hidden(tapped, tap_layers)
        if cat_h is not None:
            rel_start = max(0, int(start_pos) - int(draft_pos_offset))
            if isinstance(drafter, DFlash2Runner) or getattr(drafter, "is_dflash2", False):
                drafter.append_target_hidden(cat_h, draft_cache, start_pos=rel_start)
            else:
                try:
                    drafter.append_target_hidden(cat_h, draft_cache, start_pos=rel_start)
                except TypeError:
                    drafter.append_target_hidden(draft_cache, cat_h)
            return
    for method_name in ("observe_target", "update_context", "ingest_hidden"):
        fn = getattr(drafter, method_name, None)
        if callable(fn):
            try:
                fn(tapped, list(token_ids), is_prefill=is_prefill)
            except TypeError:
                fn(tapped, list(token_ids))
            return


def _drafter_propose(
    drafter: Any | None,
    cur_token: int,
    tapped: dict[int, mx.array] | None,
    *,
    target: GlimmerModel,
    max_steps: int,
    temp: float,
    top_p: float,
    top_k: int,
    policy: DinkelbachStoppingPolicy | None,
    draft_cache: Any | None = None,
    key: mx.array | None = None,
) -> tuple[list[int], mx.array | None, mx.array | None, float]:
    """Query `DFlash2Runner` or a duck-typed drafter.

    Returns `(proposals, sparse_cand_ids_or_None, draft_probs_or_sparse_q_or_None, draft_ms)`.
    When `sparse_cand_ids` is non-None, `draft_probs` is sparse `[K, top_k]` paired with `sparse_cand_ids`;
    otherwise `draft_probs` (if present) is dense `[K, V]`.
    """
    if drafter is None or max_steps < 1:
        return [], None, None, 0.0
    t0 = time.perf_counter()
    if (isinstance(drafter, DFlash2Runner) or getattr(drafter, "is_dflash2", False)) and draft_cache is not None:
        draft_ids, cand_ids_mx, q_rows_mx = drafter.propose_block(
            int(cur_token),
            None,
            draft_cache,
            target,
            sampling=(temp > 0.0),
            temp=float(temp),
            top_p=float(top_p),
            top_k=int(top_k),
            key=key,
            max_draft=int(max_steps),
        )
        draft_ms = (time.perf_counter() - t0) * 1000.0
        props = [int(t) for t in draft_ids][:max_steps]
        if cand_ids_mx is not None and q_rows_mx is not None:
            cand_ids_mx = cand_ids_mx[: len(props)]
            q_rows_mx = q_rows_mx[: len(props)]
        return props, cand_ids_mx, q_rows_mx, draft_ms
    if hasattr(drafter, "propose_block") and draft_cache is not None:
        try:
            res = drafter.propose_block(
                draft_cache,
                int(cur_token),
                max_steps=int(max_steps),
                temp=float(temp),
                top_p=float(top_p),
                top_k=int(top_k),
            )
        except TypeError:
            res = drafter.propose_block(draft_cache, int(cur_token))
        draft_ms = (time.perf_counter() - t0) * 1000.0
        if res is None:
            return [], None, None, draft_ms
        if isinstance(res, tuple):
            props = [int(t) for t in res[0]][:max_steps]
            if len(res) >= 3 and isinstance(res[1], mx.array) and isinstance(res[2], mx.array):
                return props, res[1][: len(props)], res[2][: len(props)], draft_ms
            d_probs = res[1] if len(res) > 1 and isinstance(res[1], mx.array) else None
            return props, None, d_probs, draft_ms
        return [int(t) for t in res][:max_steps], None, None, draft_ms
    for method_name in ("propose", "draft_block", "draft"):
        fn = getattr(drafter, method_name, None)
        if not callable(fn):
            continue
        try:
            res = fn(
                int(cur_token),
                tapped,
                max_steps=int(max_steps),
                temp=float(temp),
                top_p=float(top_p),
                top_k=int(top_k),
                policy=policy,
            )
        except TypeError:
            res = fn(int(cur_token), tapped, int(max_steps))
        draft_ms = (time.perf_counter() - t0) * 1000.0
        if res is None:
            return [], None, None, draft_ms
        if isinstance(res, tuple):
            props = [int(t) for t in res[0]][:max_steps]
            d_probs = res[1] if len(res) > 1 and isinstance(res[1], mx.array) else None
            return props, None, d_probs, draft_ms
        return [int(t) for t in res][:max_steps], None, None, draft_ms
    return [], None, None, 0.0


def _drafter_rewind(
    drafter: Any | None,
    n_keep: int,
    start_pos: int,
    *,
    draft_cache: Any | None = None,
    draft_pos_offset: int = 0,
) -> None:
    if draft_cache is not None:
        rel_target = max(0, int(start_pos) + int(n_keep) - int(draft_pos_offset))
        if isinstance(draft_cache, DFlash2Cache):
            if draft_cache.seen > rel_target:
                draft_cache.truncate(rel_target)
            return
        for method_name in ("rollback", "truncate", "trim"):
            fn = getattr(draft_cache, method_name, None)
            if callable(fn):
                seen = getattr(draft_cache, "seen", None)
                if seen is not None and int(seen) <= rel_target:
                    return
                try:
                    fn(rel_target)
                except TypeError:
                    fn(int(n_keep), int(start_pos))
                return
    if drafter is None:
        return
    for method_name in ("rollback", "rewind", "truncate"):
        fn = getattr(drafter, method_name, None)
        if callable(fn):
            try:
                fn(int(n_keep), int(start_pos))
            except TypeError:
                fn(int(start_pos) + int(n_keep))
            return


def _eos_id_set(model: GlimmerModel, tokenizer: Any = None, extra_eos: Sequence[int] | set[int] | None = None) -> set[int]:
    eos: set[int] = set(model.config.eos_token_ids)
    if tokenizer is not None:
        for attr in ("eos_token_ids", "eos_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int):
                eos.add(int(val))
            elif val:
                eos.update(int(x) for x in val)
    if extra_eos:
        eos.update(int(x) for x in extra_eos)
    return eos


class GlimmerGenerator:
    """Stateful Muse Glimmer 1.5 generator with chunked prefill, Metal 4 decode, DFlash-2, and PromptLookup."""

    def __init__(
        self,
        model: GlimmerModel,
        tokenizer: Any = None,
        *,
        drafter: Any = None,
        prompt_cache: GlimmerPromptCache | None = None,
        kv_mode: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.drafter = drafter
        self.prompt_cache = prompt_cache
        self.kv_mode = kv_mode or model.kv_mode
        self.last_stats = GlimmerGenerationStats()

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        eos_ids: Sequence[int] | set[int] | None = None,
        drafter: Any = None,
        prompt_cache: GlimmerPromptCache | None = None,
        prefill_chunk: int = 512,
        draft_steps: int | None = None,
        use_prompt_lookup: bool = True,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[list[int]]:
        """Yield generated token ID lists one decode step or verified speculative block at a time."""
        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError("prompt_ids must contain at least one token")
        if max_tokens <= 0:
            return

        eff_drafter = self.drafter if drafter is None else drafter
        eff_pc = self.prompt_cache if prompt_cache is None else prompt_cache
        eos = _eos_id_set(self.model, self.tokenizer, eos_ids)
        tap_layers = _drafter_tap_layers(self.model, eff_drafter)
        chunk_sz = max(1, int(prefill_chunk)) if prefill_chunk and prefill_chunk > 0 else 512

        stats = GlimmerGenerationStats(prompt_tokens=len(ids))
        rng_key = mx.random.key(int(seed)) if seed is not None else None

        def _next_key() -> mx.array | None:
            nonlocal rng_key
            if rng_key is None:
                return None
            rng_key, sub = mx.random.split(rng_key)
            return sub

        # 1. Optional prompt prefix cache lookup (keeps >=1 token so prefill computes exact next-token logits).
        disk_key = glimmer_disk_fingerprint(self.model, kv_mode=self.kv_mode)
        matched = 0
        cache: GlimmerKVCache | None = None
        if eff_pc is not None and len(ids) > 1:
            matched, cache = eff_pc.match(
                ids,
                cfg=self.model.config,
                disk_key=disk_key,
                strict_prefix=True,
                extra_global_slack=max(64, max_tokens + 16),
            )
        if cache is None:
            cache = self.model.make_cache(kv_mode=self.kv_mode, max_seq=len(ids) + max_tokens + 16)
            matched = 0
        stats.cached_tokens = matched

        # 2. Chunked GPU prefill inside `mlx_prefill_wired_scope`.
        t_prefill_start = time.perf_counter()
        remaining_ids = ids[matched:]
        last_logits: mx.array | None = None
        last_tapped: dict[int, mx.array] | None = None

        draft_cache: Any | None = None
        draft_pos_offset: int | None = None
        if eff_drafter is not None:
            if hasattr(eff_drafter, "make_cache"):
                draft_cache = eff_drafter.make_cache()
            elif hasattr(eff_drafter, "reset"):
                eff_drafter.reset()

        with mlx_prefill_wired_scope(
            len(remaining_ids),
            total_seq=len(ids),
            native_engines=(self.model.native_engine,),
        ):
            cap_ctrl = current_capacity_controller()
            cancel_fn = current_cancel_check()
            pos = 0
            while pos < len(remaining_ids):
                if cancel_fn is not None and cancel_fn():
                    raise InferenceCancelled()
                end = min(pos + chunk_sz, len(remaining_ids))
                chunk_tokens = remaining_ids[pos:end]
                chunk_start_abs = matched + pos
                inp = mx.array([chunk_tokens], dtype=mx.int32)
                is_last_chunk = end == len(remaining_ids)
                t_c0 = time.perf_counter()
                # Capture taps on chunks inside the drafter's window (or always on last chunk).
                want_taps = tap_layers if (tap_layers and (is_last_chunk or (len(remaining_ids) - end) <= self.model.config.sliding_window)) else None
                lg, tapped, _ = self.model.forward_with_taps(inp, cache=cache, capture_layers=want_taps)
                if is_last_chunk:
                    last_logits = lg[:, -1, :]
                    last_tapped = {li: arr[:, -1:, :] for li, arr in tapped.items()} if tapped else None
                if want_taps and tapped:
                    if draft_pos_offset is None:
                        draft_pos_offset = chunk_start_abs
                        if draft_cache is not None and hasattr(draft_cache, "rope_delta"):
                            draft_cache.rope_delta = chunk_start_abs
                    _drafter_feed_context(
                        eff_drafter,
                        tapped,
                        chunk_tokens,
                        is_prefill=True,
                        draft_cache=draft_cache,
                        tap_layers=tap_layers,
                        start_pos=chunk_start_abs,
                        draft_pos_offset=draft_pos_offset,
                    )
                mx.eval(lg)
                cache.materialize()
                if cap_ctrl is not None:
                    cap_ctrl.pace(time.perf_counter() - t_c0, cancel_check=cancel_fn)
                pos = end

        stats.prompt_s = max(time.perf_counter() - t_prefill_start, 1e-9)
        stats.prompt_tps = len(remaining_ids) / stats.prompt_s

        # Persist completed prompt prefix into explicit prompt cache if configured.
        if eff_pc is not None and len(remaining_ids) > 0:
            eff_pc.store(ids, cache, disk_key=disk_key)

        # Synchronize MLX prefill KV tensors before native Metal 4 decode begins.
        if self.model.native_engine is not None and hasattr(self.model.native_engine, "sync_from_mlx_cache"):
            self.model.native_engine.sync_from_mlx_cache(cache)

        assert last_logits is not None
        first_tok = _sample_from_logits(
            last_logits[0],
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            key=_next_key(),
        )
        emitted = 1
        stats.generation_tokens = 1
        yield [first_tok]
        if first_tok in eos or emitted >= max_tokens:
            self.last_stats = stats
            if stats_out is not None:
                stats_out.update(stats.to_dict())
            return

        # 3. Decode loop with native Metal 4 / MLX dispatch + PromptLookup + DFlash-2 + Dinkelbach.
        lookup = PromptLookup(ids, budget=max_tokens) if use_prompt_lookup else None
        if lookup is not None:
            lookup.push([first_tok])

        max_draft_k = int(draft_steps) if draft_steps is not None else (15 if eff_drafter is not None else 7)
        max_draft_k = max(1, min(15, max_draft_k))
        policy = (
            DinkelbachStoppingPolicy(
                base_steps=3,
                max_steps=max_draft_k,
                ctx_len=len(ids),
                sampling_mode=(temp > 0.0),
            )
            if (eff_drafter is not None or lookup is not None)
            else None
        )

        cur_tok = first_tok
        t_decode_start = time.perf_counter()
        cap_ctrl = current_capacity_controller()
        cancel_fn = current_cancel_check()

        while emitted < max_tokens:
            if cancel_fn is not None and cancel_fn():
                raise InferenceCancelled()
            t_step_start = time.perf_counter()
            remaining_gen = max_tokens - emitted
            proposals: list[int] = []
            draft_cand_ids: mx.array | None = None
            draft_probs: mx.array | None = None
            from_lookup = False
            draft_ms = 0.0

            # Priority 1: Zero-compute exact PromptLookup SA-IS / SAM / Duval streak.
            if lookup is not None and remaining_gen > 1:
                prop_lim = min(max_draft_k, remaining_gen - 1)
                if prop_lim >= 1:
                    proposals = lookup.propose(prop_lim)
                    if proposals:
                        from_lookup = True

            # Priority 2: DFlash-2 learned block drafter.
            if not proposals and eff_drafter is not None and remaining_gen > 1:
                prop_lim = min(max_draft_k, remaining_gen - 1)
                if prop_lim >= 1:
                    proposals, draft_cand_ids, draft_probs, draft_ms = _drafter_propose(
                        eff_drafter,
                        cur_tok,
                        last_tapped,
                        target=self.model,
                        max_steps=prop_lim,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        policy=policy,
                        draft_cache=draft_cache,
                        key=_next_key(),
                    )
                    if proposals:
                        stats.used_dflash2 = True

            if proposals:
                t_cyc = time.perf_counter()
                start_pos = cache.offset
                verify_tokens = [cur_tok, *proposals]
                t_ver = time.perf_counter()
                lg_blk, tapped_blk, used_native = _forward_verify_block(
                    self.model,
                    verify_tokens,
                    cache,
                    capture_layers=tap_layers,
                )
                mx.eval(lg_blk)
                verify_ms = (time.perf_counter() - t_ver) * 1000.0
                if used_native:
                    stats.used_native_metal = True

                k_prop = len(proposals)
                rows_lg = lg_blk[0]  # (k_prop + 1, V)

                if temp <= 0.0:
                    winners = mx.argmax(rows_lg.astype(mx.float32), axis=-1)
                    mx.eval(winners)
                    win_list = [int(x) for x in winners.tolist()]
                    n_acc = 0
                    while n_acc < k_prop and win_list[n_acc] == proposals[n_acc]:
                        n_acc += 1
                    produced = proposals[:n_acc] + [win_list[n_acc]]
                else:
                    filtered_blk = _apply_min_p_logits(rows_lg, temp, min_p)
                    target_probs = sampling_probs(filtered_blk, temp=temp, top_p=top_p, top_k=top_k)
                    prop_mx = mx.array(proposals, dtype=mx.int32)
                    if draft_cand_ids is not None and draft_probs is not None and not from_lookup:
                        produced, n_acc = verify_sampled_sparse_q(
                            prop_mx, draft_cand_ids, draft_probs, target_probs, key=_next_key()
                        )
                    elif draft_probs is not None and not from_lookup:
                        produced, n_acc = verify_sampled(
                            prop_mx, draft_probs, target_probs, key=_next_key()
                        )
                    else:
                        produced, n_acc = verify_deterministic(
                            prop_mx, target_probs, key=_next_key()
                        )

                # Roll back rejected KV slots (and SWA ring wraparound slots cleanly).
                n_keep = 1 + n_acc
                if n_keep < len(verify_tokens):
                    _rollback_cache(self.model, cache, n_keep=n_keep, start_pos=start_pos)
                    _drafter_rewind(
                        eff_drafter,
                        n_keep=n_keep,
                        start_pos=start_pos,
                        draft_cache=draft_cache,
                        draft_pos_offset=draft_pos_offset or 0,
                    )

                if tap_layers and tapped_blk:
                    kept_tapped = {li: arr[:, :n_keep, :] for li, arr in tapped_blk.items()}
                    last_tapped = {li: arr[:, n_keep - 1 : n_keep, :] for li, arr in tapped_blk.items()}
                    if draft_pos_offset is None:
                        draft_pos_offset = start_pos
                        if draft_cache is not None and hasattr(draft_cache, "rope_delta"):
                            draft_cache.rope_delta = start_pos
                    _drafter_feed_context(
                        eff_drafter,
                        kept_tapped,
                        verify_tokens[:n_keep],
                        is_prefill=False,
                        draft_cache=draft_cache,
                        tap_layers=tap_layers,
                        start_pos=start_pos,
                        draft_pos_offset=draft_pos_offset,
                    )

                stats.proposed += k_prop
                stats.accepted += n_acc
                stats.verify_rounds += 1
                if from_lookup:
                    if n_acc > 0:
                        stats.lookup_hits += n_acc
                    elif lookup is not None:
                        lookup.reject()

                cycle_ms = (time.perf_counter() - t_cyc) * 1000.0 + draft_ms
                if policy is not None:
                    policy.record_cycle(
                        verify_t=len(verify_tokens),
                        emitted=len(produced),
                        cycle_ms=cycle_ms,
                        verify_ms=verify_ms,
                        draft_steps=0 if from_lookup else k_prop,
                        draft_ms=draft_ms,
                        accepted=n_acc,
                        update_verify_bucket=not from_lookup,
                    )

                # Clip at EOS or max_tokens.
                out_chunk: list[int] = []
                hit_eos = False
                for tid in produced:
                    out_chunk.append(int(tid))
                    emitted += 1
                    if int(tid) in eos:
                        hit_eos = True
                        break
                    if emitted >= max_tokens:
                        break

                if lookup is not None and out_chunk:
                    lookup.push(out_chunk)
                cur_tok = out_chunk[-1]
                yield out_chunk
                if cap_ctrl is not None:
                    cap_ctrl.pace(time.perf_counter() - t_step_start, cancel_check=cancel_fn)
                if hit_eos or emitted >= max_tokens:
                    break
            else:
                step_start_pos = cache.offset
                lg_step, tapped_step, used_native = _forward_step(
                    self.model,
                    cur_tok,
                    cache,
                    capture_layers=tap_layers,
                )
                if used_native:
                    stats.used_native_metal = True
                if tap_layers and tapped_step:
                    last_tapped = tapped_step
                    if draft_pos_offset is None:
                        draft_pos_offset = step_start_pos
                        if draft_cache is not None and hasattr(draft_cache, "rope_delta"):
                            draft_cache.rope_delta = step_start_pos
                    _drafter_feed_context(
                        eff_drafter,
                        tapped_step,
                        [cur_tok],
                        is_prefill=False,
                        draft_cache=draft_cache,
                        tap_layers=tap_layers,
                        start_pos=step_start_pos,
                        draft_pos_offset=draft_pos_offset,
                    )
                nxt = _sample_from_logits(
                    lg_step[0, 0],
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    key=_next_key(),
                )
                emitted += 1
                if lookup is not None:
                    lookup.push([nxt])
                cur_tok = nxt
                yield [nxt]
                if cap_ctrl is not None:
                    cap_ctrl.pace(time.perf_counter() - t_step_start, cancel_check=cancel_fn)
                if nxt in eos:
                    break

        stats.decode_s = max(time.perf_counter() - t_decode_start, 1e-9)
        stats.generation_tokens = emitted
        dec_toks = max(0, emitted - 1)
        stats.generation_tps = (dec_toks / stats.decode_s) if dec_toks > 0 else 0.0
        if stats.verify_rounds > 0:
            stats.tokens_per_check = 1.0 + (stats.accepted / float(stats.verify_rounds))
        self.last_stats = stats
        if stats_out is not None:
            stats_out.update(stats.to_dict())

    def stream(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        eos_ids: Sequence[int] | set[int] | None = None,
        drafter: Any = None,
        prompt_cache: GlimmerPromptCache | None = None,
        prefill_chunk: int = 512,
        draft_steps: int | None = None,
        use_prompt_lookup: bool = True,
    ) -> Iterator[GlimmerGenerationChunk]:
        """Encode `prompt` if string and stream `GlimmerGenerationChunk` objects with final timing stats."""
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Tokenizer is required to encode a string prompt")
            ids = [int(t) for t in self.tokenizer.encode(prompt)]
        else:
            ids = [int(t) for t in prompt]

        eos = _eos_id_set(self.model, self.tokenizer, eos_ids)
        stats_dict: dict[str, Any] = {}
        emitted_ids: list[int] = []
        printed = ""
        stopped = False

        for raw_chunk in self.stream_tokens(
            ids,
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            eos_ids=eos,
            drafter=drafter,
            prompt_cache=prompt_cache,
            prefill_chunk=prefill_chunk,
            draft_steps=draft_steps,
            use_prompt_lookup=use_prompt_lookup,
            stats_out=stats_dict,
        ):
            kept: list[int] = []
            for tid in raw_chunk:
                if int(tid) in eos:
                    stopped = True
                    break
                kept.append(int(tid))
            emitted_ids.extend(kept)
            delta_text = ""
            if self.tokenizer is not None and kept:
                full_text = self.tokenizer.decode(emitted_ids, skip_special_tokens=True)
                delta_text = full_text[len(printed) :]
                printed = full_text
            if kept or delta_text:
                yield GlimmerGenerationChunk(
                    text=delta_text,
                    token_ids=kept,
                    prompt_tokens=len(ids),
                    generation_tokens=len(emitted_ids),
                )
            if stopped:
                break

        yield GlimmerGenerationChunk(
            text="",
            token_ids=[],
            finish_reason="stop" if stopped else "length",
            prompt_tokens=len(ids),
            generation_tokens=len(emitted_ids),
            prompt_tps=float(stats_dict.get("prompt_tps", 0.0)),
            generation_tps=float(stats_dict.get("generation_tps", 0.0)),
            tokens_per_check=stats_dict.get("tokens_per_check"),
            stats=stats_dict,
        )

    def generate(
        self,
        prompt: str | Sequence[int],
        **kwargs: Any,
    ) -> GlimmerGenerationChunk:
        """Collect all streamed chunks into one final `GlimmerGenerationChunk` summary."""
        parts: list[str] = []
        all_ids: list[int] = []
        last: GlimmerGenerationChunk | None = None
        for ch in self.stream(prompt, **kwargs):
            if ch.text:
                parts.append(ch.text)
            if ch.token_ids:
                all_ids.extend(ch.token_ids)
            last = ch
        return GlimmerGenerationChunk(
            text="".join(parts),
            token_ids=all_ids,
            finish_reason=last.finish_reason if last is not None else "length",
            prompt_tokens=last.prompt_tokens if last is not None else 0,
            generation_tokens=len(all_ids),
            prompt_tps=last.prompt_tps if last is not None else 0.0,
            generation_tps=last.generation_tps if last is not None else 0.0,
            tokens_per_check=last.tokens_per_check if last is not None else None,
            stats=last.stats if last is not None else None,
        )


def stream_glimmer(
    model: GlimmerModel,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int | None = None,
    eos_ids: Sequence[int] | set[int] | None = None,
    drafter: Any = None,
    prompt_cache: GlimmerPromptCache | None = None,
    prefill_chunk: int = 512,
    draft_steps: int | None = None,
    use_prompt_lookup: bool = True,
    stats_out: dict[str, Any] | None = None,
) -> Iterator[list[int]]:
    """Stream generated token ID chunks from a loaded `GlimmerModel` (matches `stream_qwen4` convention)."""
    gen = GlimmerGenerator(model, drafter=drafter, prompt_cache=prompt_cache)
    yield from gen.stream_tokens(
        prompt_ids,
        max_tokens=max_tokens,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        eos_ids=eos_ids,
        drafter=drafter,
        prompt_cache=prompt_cache,
        prefill_chunk=prefill_chunk,
        draft_steps=draft_steps,
        use_prompt_lookup=use_prompt_lookup,
        stats_out=stats_out,
    )


def generate_glimmer(
    model: GlimmerModel,
    tokenizer: Any,
    prompt: str | Sequence[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int | None = None,
    eos_ids: Sequence[int] | set[int] | None = None,
    drafter: Any = None,
    prompt_cache: GlimmerPromptCache | None = None,
    prompt_cache_dir: str | Path | None = None,
    prefill_chunk: int = 512,
    draft_steps: int | None = None,
    use_prompt_lookup: bool = True,
    stream: bool = False,
) -> Iterator[GlimmerGenerationChunk] | GlimmerGenerationChunk:
    """High-level generation entry point for `GlimmerModel` (streaming or collected)."""
    pc = prompt_cache
    if pc is None and prompt_cache_dir is not None:
        pc = GlimmerPromptCache(cache_dir=prompt_cache_dir)
    gen = GlimmerGenerator(model, tokenizer, drafter=drafter, prompt_cache=pc)
    kwargs: dict[str, Any] = dict(
        max_tokens=max_tokens,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        eos_ids=eos_ids,
        drafter=drafter,
        prompt_cache=pc,
        prefill_chunk=prefill_chunk,
        draft_steps=draft_steps,
        use_prompt_lookup=use_prompt_lookup,
    )
    if stream:
        return gen.stream(prompt, **kwargs)
    return gen.generate(prompt, **kwargs)


__all__ = [
    "GlimmerGenerationChunk",
    "GlimmerGenerationStats",
    "GlimmerGenerator",
    "generate_glimmer",
    "stream_glimmer",
]
