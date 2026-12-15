#!/usr/bin/env python3
"""Reproducible lightweight real-world benchmark for `lamq6` (`Qwen4-35B-A3B`).

Implements the three-part protocol in `benchmarks/proposal.md`:
  1. `speed`: Real-codebase progressive context ladder (4K -> 256K) measuring prefill,
     Plain / Native MTP / DFlash2 decode (3-seed mean on identical prefixes), and per-drafter peak RAM.
  2. `accuracy`: Cached Alibaba Cloud `/chat/completions` reference (`top_logprobs=5`, ~400 tokens
     per depth) scored locally through `lamq6`'s step-wise `T=1` decode path (`Top-1` and `Top-5`).
  3. `goal`: One real multi-objective `/goal` coding-agent run against `lamq6 serve --no-repeat-guard`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx
import numpy as np

from benchmarks.corpus import (
    build_byte_vocab,
    build_nested_code_prompts,
    load_repo_corpus_text,
    parse_depths,
    render_user_prompt_ids,
)
from benchmarks.goal_task import run_goal_sanity_check
from runtime_mlx.qwen4 import Qwen4PromptCache, load_qwen4, load_qwen4_drafter_mlx, stream_qwen4
from runtime_mlx.qwen4.codec import QWEN4_DFLASH2_REPO, QWEN4_MTP_REPO
from runtime_mlx.qwen4.prompt_cache import _capture_drafter_state, _restore_drafter_state
from runtime_mlx.runtime import resolve_path

SPEED_TASK_SUFFIX = (
    "\n\n---\n"
    "Based on the LookAtMyQuant-6 codebase excerpts above, write a clean Python module "
    "implementing a thread-safe bounded cache helper with atomic disk snapshots, type "
    "annotations, and concise docstrings."
)

ACCURACY_TASK_SUFFIX = (
    "\n\n---\n"
    "Based strictly on the LookAtMyQuant-6 repository files above, write a detailed technical "
    "summary of how the Qwen4 KV cache, speculative decoding loop, and disk prompt cache work "
    "together, referencing exact file names, class names, and invariants."
)


def _rss_gb() -> float:
    """Return peak process RSS in GB (macOS `ru_maxrss` is bytes, Linux is KiB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (raw / 1e9) if sys.platform == "darwin" else (raw * 1024 / 1e9)


def _configure_metal_limits() -> None:
    try:
        mx.set_cache_limit(512 << 20)
    except Exception:
        pass
    try:
        ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
        if ws > 0 and hasattr(mx, "set_wired_limit"):
            mx.set_wired_limit(ws)
    except Exception:
        pass


def _hot_model_key(model: Any, drafter: Any) -> str:
    return json.dumps(
        (
            str(model.packed_dir),
            model._prefix_identity,
            model.active_router_mode,
            model.kv_mode,
            drafter._prefix_identity if drafter is not None else None,
        )
    )


def _split_chat_wrapper(tok: Any, task_suffix: str) -> tuple[list[int], list[int]]:
    """Return `(user_open_ids, suffix_and_close_ids)` for exact 4-aligned nested prompt construction."""
    sentinel = "QWEN4_BENCH_SENTINEL_99173"
    full = render_user_prompt_ids(tok, sentinel + task_suffix, reasoning_effort="off")
    sent_ids = tok.encode(sentinel, add_special_tokens=False)
    for i in range(len(full) - len(sent_ids) + 1):
        if full[i : i + len(sent_ids)] == sent_ids:
            return full[:i], full[i + len(sent_ids) :]
    raise RuntimeError("Could not locate chat-template sentinel token sequence")


def _build_4aligned_nested_ladder(
    tok: Any,
    depths: list[tuple[str, int]],
    task_suffix: str,
) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    """Return `(shared_prefix_ids, suffix_close_ids, entries)` where each entry's body prefix is 4-aligned."""
    user_open, suffix_close = _split_chat_wrapper(tok, task_suffix)
    corpus_ids = tok.encode(load_repo_corpus_text(), add_special_tokens=False)
    max_need = max(t for _, t in depths)
    if len(corpus_ids) + len(user_open) + len(suffix_close) < max_need:
        raise RuntimeError("Repository corpus is too small for requested max depth")

    # Shared stream starts with `<|im_start|>user\n` followed by repo source tokens.
    shared = user_open + corpus_ids[:max_need]
    entries: list[dict[str, Any]] = []
    for label, target in depths:
        prefix_len = max(64, target - len(suffix_close))
        prefix_len = (prefix_len // 4) * 4  # Exact 4-token QSA compressed-key alignment.
        entries.append(
            {
                "label": label,
                "target_tokens": target,
                "prefix_len": prefix_len,
                "total_prompt_tokens": prefix_len + len(suffix_close),
            }
        )
    return shared, suffix_close, entries


def _run_prefill_and_decode_pass(
    model: Any,
    tok: Any,
    shared_prefix: list[int],
    suffix_close: list[int],
    entries: list[dict[str, Any]],
    *,
    drafter: Any,
    drafter_name: str,
    run_plain_too: bool,
    seeds: list[int],
    decode_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
) -> dict[str, dict[str, Any]]:
    """Progressively prefill 0 -> max_depth once and measure decode + peak RAM at every depth."""
    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    init_seq = entries[0]["total_prompt_tokens"] + decode_tokens + 64
    is_dflash2 = bool(getattr(drafter, "is_dflash2", False))
    wide = bool(drafter is not None and getattr(drafter, "needs_wide_hidden", False))

    pc = Qwen4PromptCache(max_entries=1, min_tokens=4)
    cache = model.make_cache(max_seq=init_seq)
    d_kv = drafter.make_cache(max_seq=init_seq) if drafter is not None else None
    if wide and d_kv is not None:
        d_kv.start_streaming()

    # Warm kernels briefly on a tiny 32-token throwaway run before timing.
    _ = [t for ch in stream_qwen4(model, shared_prefix[:32] + suffix_close, max_tokens=8, temp=0.0, eos_ids=eos, drafter=drafter) for t in ch]
    mx.clear_cache()

    results: dict[str, dict[str, Any]] = {}
    cur_pos = 0

    for entry in entries:
        label = entry["label"]
        plen = entry["prefix_len"]
        new_toks = shared_prefix[cur_pos:plen]
        mx.reset_peak_memory()
        t_pre0 = time.perf_counter()
        if new_toks:
            _, h_cur = model.prefill(new_toks, cache, drafter=drafter, d_kv=d_kv, output_head=False)
            if d_kv is not None:
                if is_dflash2:
                    d_kv.last_hidden = None
                elif h_cur is not None:
                    d_kv.last_hidden = h_cur
            cache.materialize()
            if d_kv is not None:
                mx.eval(*[a for a in d_kv.pending_arrays() if a is not None])
        pre_s = time.perf_counter() - t_pre0
        prefill_tps = len(new_toks) / max(pre_s, 1e-6)
        cur_pos = plen

        # Snapshot exact 4-aligned prefix state (zero KV duplication).
        snap_target = cache.clone_state()
        snap_d = _capture_drafter_state(d_kv) if d_kv is not None else None
        prompt_at_depth = shared_prefix[:plen] + suffix_close

        def _reset_to_prefix() -> None:
            pc._hot = None
            pc._entries.clear()
            cache.restore_state(snap_target)
            if d_kv is not None and snap_d is not None:
                _restore_drafter_state(d_kv, snap_d)

        row: dict[str, Any] = {
            "context_tokens": len(prompt_at_depth),
            "prefill_new_tokens": len(new_toks),
            "prefill_s": round(pre_s, 2),
            "prefill_tps": round(prefill_tps, 1),
        }

        if run_plain_too:
            plain_speeds: list[float] = []
            for sd in seeds[:1]:  # Plain decode has low variance; 1 seed keeps runtime fast.
                _reset_to_prefix()
                pc.put_hot(shared_prefix[:plen], cache, None, model_key=_hot_model_key(model, None))
                st: dict[str, Any] = {}
                _ = [
                    t
                    for ch in stream_qwen4(
                        model,
                        prompt_at_depth,
                        max_tokens=decode_tokens,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        seed=sd,
                        eos_ids=eos,
                        drafter=None,
                        prompt_cache=pc,
                        stats_out=st,
                    )
                    for t in ch
                ]
                assert st.get("prompt_cached_tokens", 0) == plen, (st.get("prompt_cached_tokens"), plen)
                plain_speeds.append(st["decode_tokens"] / max(st["rounds_s"], 1e-6))
            row["plain_decode_tps"] = round(float(np.mean(plain_speeds)), 2)

        if drafter is not None:
            mx.reset_peak_memory()
            d_speeds: list[float] = []
            d_als: list[float] = []
            for sd in seeds:
                _reset_to_prefix()
                pc.put_hot(shared_prefix[:plen], cache, d_kv, model_key=_hot_model_key(model, drafter))
                st = {}
                _ = [
                    t
                    for ch in stream_qwen4(
                        model,
                        prompt_at_depth,
                        max_tokens=decode_tokens,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        seed=sd,
                        eos_ids=eos,
                        drafter=drafter,
                        prompt_cache=pc,
                        stats_out=st,
                    )
                    for t in ch
                ]
                assert st.get("prompt_cached_tokens", 0) == plen, (st.get("prompt_cached_tokens"), plen)
                d_speeds.append(st["decode_tokens"] / max(st["rounds_s"], 1e-6))
                d_als.append(float(st.get("tokens_per_check", 1.0)))
            row[f"{drafter_name}_decode_tps"] = round(float(np.mean(d_speeds)), 2)
            row[f"{drafter_name}_al"] = round(float(np.mean(d_als)), 2)
            row[f"{drafter_name}_peak_metal_gb"] = round(mx.get_peak_memory() / 1e9, 2)
            row[f"{drafter_name}_active_metal_gb"] = round(mx.get_active_memory() / 1e9, 2)
            row[f"{drafter_name}_peak_rss_gb"] = round(_rss_gb(), 2)
        else:
            row["plain_peak_metal_gb"] = round(mx.get_peak_memory() / 1e9, 2)
            row["plain_peak_rss_gb"] = round(_rss_gb(), 2)

        _reset_to_prefix()
        del snap_target, snap_d
        results[label] = row
        print(
            f"  [speed:{drafter_name:7s}] {label:4s} ({len(prompt_at_depth):6d} tok) | "
            f"prefill={row['prefill_tps']:6.1f} tok/s | "
            + (f"plain={row['plain_decode_tps']:5.1f} | " if "plain_decode_tps" in row else "")
            + (
                f"{drafter_name}={row[f'{drafter_name}_decode_tps']:5.1f} (AL={row[f'{drafter_name}_al']:.2f}, "
                f"peak={row[f'{drafter_name}_peak_metal_gb']:.2f}GB)"
                if drafter is not None
                else f"peak={row['plain_peak_metal_gb']:.2f}GB"
            ),
            flush=True,
        )

    pc._hot = None
    pc._entries.clear()
    del cache, d_kv, pc
    gc.collect()
    mx.clear_cache()
    return results


def run_speed_part(
    model_spec: str,
    depths: list[tuple[str, int]],
    *,
    drafters: list[str],
    router_mode: str | None,
    kv_mode: str,
    gpu_expert_cache_mb: int,
    seeds: list[int],
    decode_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
) -> dict[str, Any]:
    """Run Part 1: deterministic real-codebase `4K -> 256K` speed and peak RAM ladder."""
    model_dir = resolve_path(model_spec)
    extra = {"gpu_expert_cache_mb": gpu_expert_cache_mb} if gpu_expert_cache_mb > 0 else {}
    t_load = time.perf_counter()
    model, tok = load_qwen4(model_dir, router_mode=router_mode, kv_mode=kv_mode, **extra)
    load_s = time.perf_counter() - t_load
    base_active_gb = mx.get_active_memory() / 1e9
    print(f"[speed] Loaded {model_spec} in {load_s:.1f}s (base active={base_active_gb:.2f} GB)", flush=True)

    shared_prefix, suffix_close, entries = _build_4aligned_nested_ladder(tok, depths, SPEED_TASK_SUFFIX)
    merged: dict[str, dict[str, Any]] = {e["label"]: {"context_tokens": e["total_prompt_tokens"]} for e in entries}

    want_plain = "plain" in drafters
    want_df = "dflash2" in drafters
    want_mtp = "mtp" in drafters

    try:
        if want_df:
            df_dir = resolve_path(QWEN4_DFLASH2_REPO)
            df = load_qwen4_drafter_mlx(df_dir, model)
            try:
                res_df = _run_prefill_and_decode_pass(
                    model,
                    tok,
                    shared_prefix,
                    suffix_close,
                    entries,
                    drafter=df,
                    drafter_name="dflash2",
                    run_plain_too=want_plain,
                    seeds=seeds,
                    decode_tokens=decode_tokens,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                )
                for lbl, r in res_df.items():
                    merged[lbl].update(r)
                want_plain = False
            finally:
                df.close()
                del df
                gc.collect()
                mx.clear_cache()

        if want_mtp:
            mtp_dir = resolve_path(QWEN4_MTP_REPO)
            mtp = load_qwen4_drafter_mlx(mtp_dir, model)
            try:
                res_mtp = _run_prefill_and_decode_pass(
                    model,
                    tok,
                    shared_prefix,
                    suffix_close,
                    entries,
                    drafter=mtp,
                    drafter_name="mtp",
                    run_plain_too=want_plain,
                    seeds=seeds,
                    decode_tokens=decode_tokens,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                )
                for lbl, r in res_mtp.items():
                    # Keep the cleaner DFlash2/first prefill number if already present, plus store mtp_prefill_tps.
                    if "prefill_tps" in merged[lbl]:
                        r["mtp_prefill_tps"] = r.pop("prefill_tps")
                        r.pop("prefill_s", None)
                        r.pop("prefill_new_tokens", None)
                    merged[lbl].update(r)
                want_plain = False
            finally:
                del mtp
                gc.collect()
                mx.clear_cache()

        if want_plain:
            res_p = _run_prefill_and_decode_pass(
                model,
                tok,
                shared_prefix,
                suffix_close,
                entries,
                drafter=None,
                drafter_name="plain",
                run_plain_too=True,
                seeds=seeds,
                decode_tokens=decode_tokens,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
            )
            for lbl, r in res_p.items():
                merged[lbl].update(r)
    finally:
        model.close()
        del model
        gc.collect()
        mx.clear_cache()

    return {
        "model": model_spec,
        "load_s": round(load_s, 2),
        "base_active_gb": round(base_active_gb, 2),
        "kv_mode": kv_mode,
        "router_mode": router_mode,
        "gpu_expert_cache_mb": gpu_expert_cache_mb,
        "seeds": seeds,
        "decode_tokens": decode_tokens,
        "depths": merged,
    }


def _call_alibaba_chat(messages: list[dict[str, str]], *, max_tokens: int, temperature: float = 1.0) -> dict[str, Any]:
    """Call Alibaba Cloud's Qwen4 endpoint via OpenRouter (`OPENROUTER_API_KEY`) or DashScope (`DASHSCOPE_API_KEY`)."""
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    ds_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if or_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = or_key
        body: dict[str, Any] = {
            "model": os.environ.get("LAMQ_BENCH_ALIBABA_MODEL", "qwen/qwen4-35b-a3b"),
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            "logprobs": True,
            "top_logprobs": 5,
            "reasoning": {"effort": "none"},
            "provider": {"order": ["Alibaba"], "allow_fallbacks": False},
        }
    elif ds_key:
        url = os.environ.get(
            "DASHSCOPE_BASE_URL",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        )
        api_key = ds_key
        body = {
            "model": os.environ.get("LAMQ_BENCH_ALIBABA_MODEL", "qwen4-35b-a3b"),
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            "logprobs": True,
            "top_logprobs": 5,
            "enable_thinking": False,
        }
    else:
        raise RuntimeError(
            "Set OPENROUTER_API_KEY or DASHSCOPE_API_KEY to fetch Alibaba Cloud reference logprobs "
            "(or provide an existing --alibaba-cache file)."
        )

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_or_load_alibaba_cache(
    tok: Any,
    depths: list[tuple[str, int]],
    cache_path: Path,
    *,
    api_tokens: int,
) -> dict[str, dict[str, Any]]:
    """Fetch missing depth slices from Alibaba Cloud once and persist them in `cache_path`."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    missing = [(lbl, n) for lbl, n in depths if lbl not in cached]
    if not missing:
        return cached

    prompts = build_nested_code_prompts(tok, missing, task_suffix=ACCURACY_TASK_SUFFIX, reasoning_effort="off")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for item in prompts:
        lbl = item["label"]
        pids = item["prompt_ids"]
        print(f"  [alibaba] Fetching {lbl} (prompt_tokens={len(pids):,}, max_tokens={api_tokens})...", flush=True)
        t0 = time.perf_counter()
        try:
            resp = _call_alibaba_chat([{"role": "user", "content": item["content"]}], max_tokens=api_tokens)
        except Exception as exc:
            print(f"  [alibaba] SKIP {lbl}: API call failed ({exc})", flush=True)
            continue
        dt = time.perf_counter() - t0
        usage = resp.get("usage") or {}
        choice = (resp.get("choices") or [{}])[0]
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        api_pt = usage.get("prompt_tokens")
        delta = (int(api_pt) - len(pids)) if isinstance(api_pt, int) else None
        print(
            f"  [alibaba] {lbl} OK in {dt:.1f}s | api_prompt={api_pt} local={len(pids)} "
            f"delta={delta} gen_tokens={len(lp_content)}",
            flush=True,
        )
        cached[lbl] = {
            "label": lbl,
            "target_tokens": item["target_tokens"],
            "prompt_ids": pids,
            "api_prompt_tokens": api_pt,
            "prompt_token_delta": delta,
            "provider": resp.get("provider", "Alibaba"),
            "lp_content": lp_content,
        }
        cache_path.write_text(json.dumps(cached), encoding="utf-8")
    return cached


def _lcp_4aligned(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return (i // 4) * 4


def run_accuracy_part(
    model_spec: str,
    depths: list[tuple[str, int]],
    *,
    cache_path: Path,
    api_tokens: int,
    router_mode: str | None,
    kv_mode: str,
    gpu_expert_cache_mb: int,
) -> dict[str, Any]:
    """Run Part 2: step-wise `T=1` decode Top-1 / Top-5 agreement vs. cached Alibaba Cloud API."""
    model_dir = resolve_path(model_spec)
    from transformers import AutoTokenizer

    tok_only = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ref_map = fetch_or_load_alibaba_cache(tok_only, depths, cache_path, api_tokens=api_tokens)
    del tok_only

    avail = [(lbl, n) for lbl, n in depths if lbl in ref_map and ref_map[lbl].get("lp_content")]
    if not avail:
        return {"model": model_spec, "depths": {}, "note": "No Alibaba reference slices available"}

    extra = {"gpu_expert_cache_mb": gpu_expert_cache_mb} if gpu_expert_cache_mb > 0 else {}
    model, tok = load_qwen4(model_dir, router_mode=router_mode, kv_mode=kv_mode, **extra)
    byte_vocab = build_byte_vocab(tok)
    rows: dict[str, dict[str, Any]] = {}

    try:
        init_len = len(ref_map[avail[0][0]]["prompt_ids"]) + len(ref_map[avail[0][0]]["lp_content"]) + 64
        cache = model.make_cache(max_seq=init_len)
        prev_pids: list[int] = []
        prefix_snaps: dict[int, dict[str, Any]] = {}

        for lbl, _ in avail:
            sl = ref_map[lbl]
            pids = [int(x) for x in sl["prompt_ids"]]
            lp_entries = sl["lp_content"]

            # Parse exact byte-aligned Alibaba reference token IDs & Alibaba's own argmax token.
            gen_ids: list[int] = []
            api_top1_ids: list[int] = []
            unresolved = 0
            for entry in lp_entries:
                rb = bytes(entry.get("bytes") or entry.get("token", "").encode("utf-8"))
                tid = byte_vocab.get(rb)
                if tid is None:
                    unresolved += 1
                    break
                tops = entry.get("top_logprobs") or []
                best_tid = tid
                if tops:
                    best_entry = max(tops, key=lambda x: float(x.get("logprob", -1e9)))
                    b_rb = bytes(best_entry.get("bytes") or best_entry.get("token", "").encode("utf-8"))
                    b_tid = byte_vocab.get(b_rb)
                    if b_tid is not None:
                        best_tid = b_tid
                gen_ids.append(tid)
                api_top1_ids.append(best_tid)

            if not gen_ids:
                continue

            # Reuse longest 4-aligned prefix of the previous depth's KV cache cleanly.
            reuse = _lcp_4aligned(prev_pids, pids) if prev_pids else 0
            if reuse > 0 and reuse in prefix_snaps:
                cache.restore_state(prefix_snaps[reuse])
            else:
                cache.clear()
                reuse = 0
            prefix_snaps.clear()

            # Capture 4-aligned boundary right before the non-shared suffix for the next depth!
            suffix_tail = pids[reuse:]
            # Find how much of `pids` is shared with the next depth so we can snapshot it cheaply.
            next_idx = [l for l, _ in avail].index(lbl) + 1
            snap_cut = 0
            if next_idx < len(avail):
                next_pids = [int(x) for x in ref_map[avail[next_idx][0]]["prompt_ids"]]
                snap_cut = _lcp_4aligned(pids, next_pids)

            mx.reset_peak_memory()
            t0 = time.perf_counter()
            if snap_cut > reuse:
                model.prefill(pids[reuse:snap_cut], cache, output_head=False)
                cache.materialize()
                prefix_snaps[snap_cut] = cache.clone_state()
                logits, _ = model.prefill(pids[snap_cut:], cache, output_head=True)
            else:
                logits, _ = model.prefill(suffix_tail, cache, output_head=True)
            cache.materialize(logits)

            # Audit actual T=1 step-wise decode logits across every generated reference token!
            top1_hits = 0
            top5_hits = 0
            n_eval = len(gen_ids)
            cur_logits = logits[0, -1].astype(mx.float32)

            for step_i in range(n_eval):
                top5 = mx.argpartition(-cur_logits, 5)[:5]
                mx.eval(top5)
                top5_vals = cur_logits[top5]
                mx.eval(top5_vals)
                order = np.argsort(-np.asarray(top5_vals, dtype=np.float32))
                top5_ids = [int(top5[int(k)].item()) for k in order]
                ref_top1 = api_top1_ids[step_i]
                if top5_ids[0] == ref_top1:
                    top1_hits += 1
                if ref_top1 in top5_ids:
                    top5_hits += 1

                if step_i + 1 < n_eval:
                    tok_np = np.array([[gen_ids[step_i]]], dtype=np.int64)
                    step_lg = model(mx.array(tok_np, dtype=mx.int32), cache=cache, ids_np=tok_np)
                    cur_logits = step_lg[0, -1].astype(mx.float32)

            dt = time.perf_counter() - t0
            prev_pids = pids
            t1_pct = 100.0 * top1_hits / n_eval
            t5_pct = 100.0 * top5_hits / n_eval
            peak_gb = mx.get_peak_memory() / 1e9
            rows[lbl] = {
                "prompt_tokens": len(pids),
                "prompt_token_delta": sl.get("prompt_token_delta"),
                "evaluated_tokens": n_eval,
                "unresolved_bytes": unresolved,
                "top1_pct": round(t1_pct, 1),
                "top5_pct": round(t5_pct, 1),
                "plain_peak_metal_gb": round(peak_gb, 2),
                "eval_s": round(dt, 1),
            }
            print(
                f"  [accuracy] {lbl:4s} ({len(pids):6d} tok, n={n_eval}, delta={sl.get('prompt_token_delta')}) | "
                f"Top-1={t1_pct:5.1f}% | Top-5={t5_pct:5.1f}% | peak={peak_gb:.2f}GB ({dt:.1f}s)",
                flush=True,
            )
    finally:
        model.close()
        del model
        gc.collect()
        mx.clear_cache()

    return {
        "model": model_spec,
        "reference": "Alibaba Cloud API (assumed BF16)",
        "depths": rows,
    }


def _launch_temp_server(
    model_spec: str,
    *,
    drafter: str,
    port: int,
    kv_mode: str,
    router_mode: str | None,
    gpu_expert_cache_mb: int,
) -> subprocess.Popen[str]:
    cmd = [
        sys.executable,
        "-m",
        "runtime_mlx.cli",
        "serve",
        model_spec,
        "--port",
        str(port),
        "--global-kv",
        kv_mode,
        "--no-repeat-guard",
        "--reasoning-effort",
        "high",
    ]
    if drafter == "dflash2":
        cmd.append("--dflash2")
    elif drafter == "none":
        cmd.append("--no-mtp")
    elif drafter == "mtp":
        cmd.append("--mtp")
    if router_mode:
        cmd.extend(["--router-mode", router_mode])
    if gpu_expert_cache_mb > 0:
        cmd.extend(["--gpu-expert-cache-mb", str(gpu_expert_cache_mb)])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 180.0
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Temporary benchmark server exited early:\n{out[-1200:]}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("Timed out waiting for temporary benchmark server to become ready")


def format_markdown_table(depths: list[tuple[str, int]], speed: dict[str, Any] | None, acc: dict[str, Any] | None) -> str:
    """Format a clean user-facing Markdown table matching `docs/benchmarks.md`."""
    lines = [
        "| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    s_map = (speed or {}).get("depths") or {}
    a_map = (acc or {}).get("depths") or {}
    for lbl, _ in depths:
        sr = s_map.get(lbl, {})
        ar = a_map.get(lbl, {})
        pre = f"{sr['prefill_tps']:.0f} tok/s" if "prefill_tps" in sr else "TBD"
        pln = f"{sr['plain_decode_tps']:.1f} tok/s" if "plain_decode_tps" in sr else "TBD"
        mtp = f"{sr['mtp_decode_tps']:.1f} tok/s" if "mtp_decode_tps" in sr else "TBD"
        df2 = f"{sr['dflash2_decode_tps']:.1f} tok/s" if "dflash2_decode_tps" in sr else "TBD"
        t1 = f"{ar['top1_pct']:.1f}%" if "top1_pct" in ar else "TBD"
        t5 = f"{ar['top5_pct']:.1f}%" if "top5_pct" in ar else "TBD"
        # Prefer DFlash2 / MTP peak breakdown when both exist.
        if "dflash2_peak_metal_gb" in sr and "mtp_peak_metal_gb" in sr:
            ram = f"{sr['dflash2_peak_metal_gb']:.2f} / {sr['mtp_peak_metal_gb']:.2f} GB"
        elif "dflash2_peak_metal_gb" in sr:
            ram = f"{sr['dflash2_peak_metal_gb']:.2f} GB"
        elif "mtp_peak_metal_gb" in sr:
            ram = f"{sr['mtp_peak_metal_gb']:.2f} GB"
        elif "plain_peak_metal_gb" in sr:
            ram = f"{sr['plain_peak_metal_gb']:.2f} GB"
        else:
            ram = "TBD"
        lines.append(f"| {lbl} | {pre} | {pln} | {mtp} | {df2} | {t1} | {t5} | {ram} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight reproducible real-world benchmark for lamq6.")
    parser.add_argument("--model", required=True, help="Hugging Face repo ID or local packed Qwen4 directory")
    parser.add_argument("--parts", default="speed,accuracy,goal", help="Comma-separated parts: speed,accuracy,goal")
    parser.add_argument("--depths", default="4k,16k,32k,64k,128k,256k", help="Context ladder depths")
    parser.add_argument("--drafters", default="plain,dflash2,mtp", help="Drafters for speed part: plain,mtp,dflash2")
    parser.add_argument("--seeds", default="42,101,2026", help="Comma-separated sampling seeds for decode averaging")
    parser.add_argument("--decode-tokens", type=int, default=160, help="Generated tokens per decode trial")
    parser.add_argument("--api-tokens", type=int, default=400, help="Alibaba reference tokens per depth band")
    parser.add_argument("--global-kv", default="q8_0", choices=("q8_0", "bf16", "q4_0"))
    parser.add_argument("--router-mode", default=None, choices=("stock", "balanced", "fast"))
    parser.add_argument("--gpu-expert-cache-mb", type=int, default=0)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--goal-drafter", default="dflash2", choices=("dflash2", "mtp", "none"))
    parser.add_argument("--goal-port", type=int, default=5297)
    parser.add_argument("--server-url", default=None, help="Existing lamq6 serve URL for --parts goal (skips auto-launch)")
    parser.add_argument("--alibaba-cache", type=Path, default=REPO_ROOT / "benchmarks" / "cache" / "alibaba_ref.json")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON results path")
    args = parser.parse_args()

    _configure_metal_limits()
    parts = [p.strip().lower() for p in args.parts.split(",") if p.strip()]
    depths = parse_depths(args.depths)
    drafters = [d.strip().lower() for d in args.drafters.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    git_rev = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    report: dict[str, Any] = {
        "git_rev": git_rev,
        "model": args.model,
        "depths": [lbl for lbl, _ in depths],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if "speed" in parts:
        print("\n=== Part 1: Real-Codebase Speed & Peak RAM Ladder ===", flush=True)
        report["speed"] = run_speed_part(
            args.model,
            depths,
            drafters=drafters,
            router_mode=args.router_mode,
            kv_mode=args.global_kv,
            gpu_expert_cache_mb=args.gpu_expert_cache_mb,
            seeds=seeds,
            decode_tokens=args.decode_tokens,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
        )

    if "accuracy" in parts:
        print("\n=== Part 2: Step-Wise Decode Accuracy vs. Alibaba Cloud API ===", flush=True)
        report["accuracy"] = run_accuracy_part(
            args.model,
            depths,
            cache_path=args.alibaba_cache,
            api_tokens=args.api_tokens,
            router_mode=args.router_mode,
            kv_mode=args.global_kv,
            gpu_expert_cache_mb=args.gpu_expert_cache_mb,
        )

    if "goal" in parts:
        print("\n=== Part 3: Real-World `/goal` Multi-Objective Sanity Check ===", flush=True)
        srv_proc: subprocess.Popen[str] | None = None
        url = args.server_url
        try:
            if url is None:
                srv_proc = _launch_temp_server(
                    args.model,
                    drafter=args.goal_drafter,
                    port=args.goal_port,
                    kv_mode=args.global_kv,
                    router_mode=args.router_mode,
                    gpu_expert_cache_mb=args.gpu_expert_cache_mb,
                )
                url = f"http://127.0.0.1:{args.goal_port}/v1"
            report["goal"] = run_goal_sanity_check(url, temp=args.temp, top_p=args.top_p, top_k=args.top_k)
            g = report["goal"]
            print(
                f"  [goal] objectives={g['objectives_passed']}/{g['objectives_total']} "
                f"turns={g['turns']} invalid_tools={g['invalid_tool_calls']} dup_tools={g['duplicate_tool_calls']} "
                f"wall={g['wall_s']}s avg_decode={g['avg_decode_tps']} tok/s peak={g['peak_metal_gb']}GB",
                flush=True,
            )
        finally:
            if srv_proc is not None:
                srv_proc.terminate()
                try:
                    srv_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    srv_proc.kill()

    out_path = args.out
    if out_path is None:
        slug = Path(args.model).name.replace("/", "_").replace(" ", "_")
        out_path = REPO_ROOT / "benchmarks" / "results" / f"{slug}_{git_rev}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Markdown Summary ===", flush=True)
    print(format_markdown_table(depths, report.get("speed"), report.get("accuracy")), flush=True)
    print(f"\nSaved full JSON results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
