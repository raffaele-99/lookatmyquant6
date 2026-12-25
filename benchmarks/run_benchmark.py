"""Lightweight, reproducible real-world benchmark for LookAtMyQuant-6 (`lamq6`).

Unified design (see `benchmarks/proposal.md`):
  1. Speed, Peak RAM & Accuracy (`4K -> 256K`): Single shared progressive prefix pass
     using cached Alibaba Cloud reference slices (`benchmarks/cache/alibaba_ref.json`).
     At each depth, step-wise `T=1` scoring captures Top-1, Top-5, plain decode speed,
     and base peak RAM in one pass, then rewinds in-place (0 ms) for speculative decode.
  2. Real-World `/goal` Sanity Check: Runs a self-contained 5-objective coding agent
     against `lamq6 serve --no-repeat-guard` and grades hidden `pytest` checks.

Usage:
  .venv/bin/python benchmarks/run_benchmark.py \
      --model shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB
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

REPO_ROOT = Path(__file__).resolve().parent.parent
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


def _read_vm_stat() -> dict[str, float]:
    """Read macOS `vm_stat` counters to guard every benchmark depth against swap taint."""
    if sys.platform != "darwin":
        return {"swapins": 0.0, "swapouts": 0.0, "free_mb": 0.0, "compressor_mb": 0.0}
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
    except Exception:
        return {"swapins": 0.0, "swapouts": 0.0, "free_mb": 0.0, "compressor_mb": 0.0}
    page_size = 16384
    vals: dict[str, int] = {}
    for line in out.splitlines():
        if "page size of" in line:
            parts = line.split("page size of")[-1].strip().split()
            if parts and parts[0].isdigit():
                page_size = int(parts[0])
        elif ":" in line:
            k, v = line.split(":", 1)
            v = v.strip().rstrip(".")
            if v.isdigit():
                vals[k.strip()] = int(v)
    mb = page_size / (1024.0 * 1024.0)
    return {
        "swapins": float(vals.get("Swapins", 0)),
        "swapouts": float(vals.get("Swapouts", 0)),
        "free_mb": round(vals.get("Pages free", 0) * mb, 1),
        "compressor_mb": round(vals.get("Pages occupied by compressor", 0) * mb, 1),
    }


def _configure_metal_limits() -> None:
    try:
        mx.set_cache_limit(512 << 20)
    except Exception:
        pass
    try:
        from runtime_mlx.common.native_metal import native_metal_enabled

        ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
        if ws > 0 and hasattr(mx, "set_wired_limit") and not native_metal_enabled():
            mx.set_wired_limit(ws)
    except Exception:
        pass


def _is_metal_oom(exc: BaseException) -> bool:
    msg = str(exc)
    return "OutOfMemory" in msg or "Insufficient Memory" in msg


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


def _lcp_4aligned(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return (i // 4) * 4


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
) -> tuple[list[int], list[dict[str, Any]]]:
    """Return `(shared_prefix_ids, entries)` where each entry's body prefix is 4-aligned."""
    user_open, suffix_close = _split_chat_wrapper(tok, task_suffix)
    corpus_ids = tok.encode(load_repo_corpus_text(), add_special_tokens=False)
    max_need = max(t for _, t in depths)
    if len(corpus_ids) + len(user_open) + len(suffix_close) < max_need:
        raise RuntimeError("Repository corpus is too small for requested max depth")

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
                "prompt_ids": shared[:prefix_len] + suffix_close,
                "total_prompt_tokens": prefix_len + len(suffix_close),
            }
        )
    return shared, entries


def _build_ladder_from_ref_map(
    ref_map: dict[str, Any],
    depths: list[tuple[str, int]],
) -> tuple[list[int], list[dict[str, Any]]]:
    """Build a 4-aligned nested ladder directly from frozen Alibaba reference prompts."""
    avail = [(lbl, n) for lbl, n in depths if lbl in ref_map and ref_map[lbl].get("prompt_ids")]
    if not avail:
        raise RuntimeError("No Alibaba reference prompt slices available for unified ladder")
    longest = [int(x) for x in ref_map[avail[-1][0]]["prompt_ids"]]
    entries: list[dict[str, Any]] = []
    for idx, (lbl, target) in enumerate(avail):
        pids = [int(x) for x in ref_map[lbl]["prompt_ids"]]
        if idx + 1 < len(avail):
            nxt = [int(x) for x in ref_map[avail[idx + 1][0]]["prompt_ids"]]
            plen = _lcp_4aligned(pids, nxt)
        else:
            # Reuse the same suffix tail length as earlier depths (exact 4-aligned boundary).
            tail_len = len(entries[-1]["prompt_ids"]) - entries[-1]["prefix_len"] if entries else 64
            plen = max(64, ((len(pids) - tail_len) // 4) * 4)
        if pids[:plen] != longest[:plen]:
            raise RuntimeError(f"Non-nested prompt slice at {lbl}; cannot share progressive prefix")
        entries.append(
            {
                "label": lbl,
                "target_tokens": target,
                "prefix_len": plen,
                "prompt_ids": pids,
                "total_prompt_tokens": len(pids),
            }
        )
    return longest, entries


def _score_accuracy_on_live_cache(
    model: Any,
    cache: Any,
    ref_slice: dict[str, Any],
    byte_vocab: dict[bytes, int],
    *,
    prefix_len: int,
) -> tuple[dict[str, Any], float, float]:
    """Score Alibaba's reference tokens via step-wise `T=1` decode on an already-prefilled cache.

    Returns `(acc_row, plain_decode_tps, plain_peak_metal_gb)`.
    """
    pids = [int(x) for x in ref_slice["prompt_ids"]]
    lp_entries = ref_slice["lp_content"]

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
        return {}, 0.0, 0.0

    t0 = time.perf_counter()
    logits, _ = model.prefill(pids[prefix_len:], cache, output_head=True)
    cache.materialize(logits)

    top1_hits = 0
    top5_hits = 0
    n_eval = len(gen_ids)
    cur_logits = logits[0, -1].astype(mx.float32)

    t_dec0 = time.perf_counter()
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
    dec_s = time.perf_counter() - t_dec0
    dt = time.perf_counter() - t0

    plain_tps = (n_eval - 1) / max(dec_s, 1e-6)
    peak_gb = mx.get_peak_memory() / 1e9
    acc_row = {
        "prompt_tokens": len(pids),
        "prompt_token_delta": ref_slice.get("prompt_token_delta"),
        "evaluated_tokens": n_eval,
        "unresolved_bytes": unresolved,
        "top1_pct": round(100.0 * top1_hits / n_eval, 1),
        "top5_pct": round(100.0 * top5_hits / n_eval, 1),
        "plain_peak_metal_gb": round(peak_gb, 2),
        "eval_s": round(dt, 1),
    }
    return acc_row, round(plain_tps, 2), round(peak_gb, 2)


def _run_prefill_and_decode_pass(
    model: Any,
    tok: Any,
    shared_prefix: list[int],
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
    ref_map: dict[str, Any] | None = None,
    byte_vocab: dict[bytes, int] | None = None,
    acc_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Progressively prefill 0 -> max_depth once, measuring speed, RAM, and optional accuracy."""
    eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    extra_pad = 464 if ref_map is not None else (decode_tokens + 64)
    init_seq = entries[0]["total_prompt_tokens"] + extra_pad
    is_dflash2 = bool(getattr(drafter, "is_dflash2", False))
    wide = bool(drafter is not None and getattr(drafter, "needs_wide_hidden", False))

    pc = Qwen4PromptCache(max_entries=1, min_tokens=4)
    cache = model.make_cache(max_seq=init_seq)
    d_kv = drafter.make_cache(max_seq=init_seq) if drafter is not None else None
    if wide and d_kv is not None:
        d_kv.start_streaming()

    # Warm kernels briefly on a tiny 32-token throwaway run before timing.
    warm_prompt = entries[0]["prompt_ids"][:32] + entries[0]["prompt_ids"][entries[0]["prefix_len"] :]
    _ = [t for ch in stream_qwen4(model, warm_prompt, max_tokens=8, temp=0.0, eos_ids=eos, drafter=drafter) for t in ch]
    mx.clear_cache()

    results: dict[str, dict[str, Any]] = {}
    cur_pos = 0

    for entry in entries:
        label = entry["label"]
        plen = entry["prefix_len"]
        prompt_at_depth = entry["prompt_ids"]
        new_toks = shared_prefix[cur_pos:plen]
        vm_start = _read_vm_stat()
        mx.reset_peak_memory()
        t_pre0 = time.perf_counter()
        try:
            if new_toks:
                last_report = [cur_pos, t_pre0]

                def _pre_progress() -> bool:
                    done = cache.seen_tokens
                    if done - last_report[0] >= 32768:
                        now = time.perf_counter()
                        dt = max(now - last_report[1], 1e-6)
                        print(
                            f"    [prefill:{drafter_name:7s}] {done:6d}/{plen:6d} "
                            f"({(done - last_report[0]) / dt:5.1f} tok/s, active={mx.get_active_memory()/1e9:.2f}GB)",
                            flush=True,
                        )
                        last_report[0] = done
                        last_report[1] = now
                    return False

                _, h_cur = model.prefill(
                    new_toks, cache, drafter=drafter, d_kv=d_kv, output_head=False, cancel_check=_pre_progress
                )
                if d_kv is not None:
                    if is_dflash2:
                        d_kv.last_hidden = None
                    elif h_cur is not None:
                        d_kv.last_hidden = h_cur
                cache.materialize()
                if d_kv is not None:
                    mx.eval(*[a for a in d_kv.pending_arrays() if a is not None])
        except RuntimeError as exc:
            if _is_metal_oom(exc):
                results[label] = {
                    "context_tokens": len(prompt_at_depth),
                    f"{drafter_name}_status": "OOM",
                }
                print(f"  [bench:{drafter_name:7s}] {label:4s} ({len(prompt_at_depth):6d} tok) | OOM", flush=True)
                break
            raise

        pre_s = time.perf_counter() - t_pre0
        prefill_tps = len(new_toks) / max(pre_s, 1e-6)
        cur_pos = plen

        # Snapshot exact 4-aligned prefix state (zero KV duplication).
        snap_target = cache.clone_state()
        snap_d = _capture_drafter_state(d_kv) if d_kv is not None else None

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

        acc_str = ""
        scored_plain_via_acc = False
        if ref_map is not None and byte_vocab is not None and label in ref_map and ref_map[label].get("lp_content"):
            _reset_to_prefix()
            acc_row, plain_tps, plain_peak = _score_accuracy_on_live_cache(
                model, cache, ref_map[label], byte_vocab, prefix_len=plen
            )
            if acc_row:
                if acc_out is not None:
                    acc_out[label] = acc_row
                if run_plain_too:
                    row["plain_decode_tps"] = plain_tps
                    row["plain_peak_metal_gb"] = plain_peak
                    scored_plain_via_acc = True
                acc_str = f" | Top-1={acc_row['top1_pct']:5.1f}% Top-5={acc_row['top5_pct']:5.1f}%"

        if run_plain_too and not scored_plain_via_acc:
            plain_speeds: list[float] = []
            for sd in seeds[:1]:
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
            try:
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
            except RuntimeError as exc:
                if _is_metal_oom(exc):
                    row[f"{drafter_name}_status"] = "OOM"
                    results[label] = row
                    print(f"  [bench:{drafter_name:7s}] {label:4s} ({len(prompt_at_depth):6d} tok) | OOM", flush=True)
                    break
                raise
        elif "plain_peak_metal_gb" not in row:
            row["plain_peak_metal_gb"] = round(mx.get_peak_memory() / 1e9, 2)
            row["plain_peak_rss_gb"] = round(_rss_gb(), 2)

        _reset_to_prefix()
        del snap_target, snap_d
        vm_end = _read_vm_stat()
        sw_out = int(vm_end["swapouts"] - vm_start["swapouts"])
        sw_in = int(vm_end["swapins"] - vm_start["swapins"])
        row[f"{drafter_name}_swap_out"] = sw_out
        row[f"{drafter_name}_swap_in"] = sw_in
        row[f"{drafter_name}_vm_free_mb"] = vm_end["free_mb"]
        row[f"{drafter_name}_vm_compressor_mb"] = vm_end["compressor_mb"]
        vm_tag = f"CLEAN(sw_out=+0,free={vm_end['free_mb']:.0f}MB)" if sw_out == 0 else f"SWAP_TAINTED(sw_out=+{sw_out},sw_in=+{sw_in})"
        results[label] = row
        print(
            f"  [bench:{drafter_name:7s}] {label:4s} ({len(prompt_at_depth):6d} tok) | "
            f"prefill={row['prefill_tps']:6.1f} tok/s | "
            + (f"plain={row['plain_decode_tps']:5.1f} | " if "plain_decode_tps" in row else "")
            + (
                f"{drafter_name}={row[f'{drafter_name}_decode_tps']:5.1f} (AL={row[f'{drafter_name}_al']:.2f}, "
                f"peak={row[f'{drafter_name}_peak_metal_gb']:.2f}GB)"
                if (drafter is not None and f"{drafter_name}_decode_tps" in row)
                else f"peak={row.get('plain_peak_metal_gb', 0.0):.2f}GB"
            )
            + acc_str
            + f" | {vm_tag}",
            flush=True,
        )

    pc._hot = None
    pc._entries.clear()
    del cache, d_kv, pc
    eng = getattr(model, "_native_engine", None)
    if eng is not None and hasattr(eng, "clear_dynamic_maps"):
        eng.clear_dynamic_maps()
    gc.collect()
    mx.clear_cache()
    return results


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
            "No cached Alibaba reference found and neither OPENROUTER_API_KEY nor DASHSCOPE_API_KEY is set."
        )

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_or_load_alibaba_cache(
    tok: Any,
    depths: list[tuple[str, int]],
    cache_path: Path,
    *,
    api_tokens: int = 400,
) -> dict[str, Any]:
    """Load cached Alibaba Cloud reference slices or fetch any missing depths once."""
    cached: dict[str, Any] = {}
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
        try:
            resp = _call_alibaba_chat(
                [{"role": "user", "content": item["user_text"]}],
                max_tokens=api_tokens,
                temperature=1.0,
            )
        except Exception as exc:
            print(f"  [alibaba] Skipping {lbl}: {exc}", flush=True)
            continue
        choice = (resp.get("choices") or [{}])[0]
        lp_content = ((choice.get("logprobs") or {}).get("content")) or []
        usage = resp.get("usage") or {}
        api_pt = int(usage.get("prompt_tokens") or 0)
        delta = api_pt - len(pids) if api_pt else None
        cached[lbl] = {
            "label": lbl,
            "target_tokens": item["target_tokens"],
            "prompt_ids": pids,
            "api_prompt_tokens": api_pt,
            "prompt_token_delta": delta,
            "model": resp.get("model"),
            "provider": resp.get("provider"),
            "lp_content": lp_content,
        }
        print(
            f"  [alibaba] Cached {lbl}: local_pt={len(pids):,}, api_pt={api_pt:,}, delta={delta}, lp_tokens={len(lp_content)}",
            flush=True,
        )
        cache_path.write_text(json.dumps(cached), encoding="utf-8")
    return cached


def run_unified_speed_and_accuracy(
    model_spec: str,
    depths: list[tuple[str, int]],
    *,
    want_speed: bool,
    want_accuracy: bool,
    drafters: list[str],
    cache_path: Path,
    use_frozen_prompts: bool = False,
    api_tokens: int,
    router_mode: str | None,
    kv_mode: str,
    gpu_expert_cache_mb: int,
    seeds: list[int],
    decode_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Run speed, peak RAM, and accuracy sharing a single progressive `0 -> max_depth` prefill."""
    model_dir = resolve_path(model_spec)
    ref_map: dict[str, Any] | None = None
    if want_accuracy:
        from transformers import AutoTokenizer

        tok_only = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        ref_map = fetch_or_load_alibaba_cache(tok_only, depths, cache_path, api_tokens=api_tokens)
        del tok_only
    elif use_frozen_prompts and cache_path.is_file():
        ref_map = json.loads(cache_path.read_text(encoding="utf-8"))

    extra = {"gpu_expert_cache_mb": gpu_expert_cache_mb} if gpu_expert_cache_mb > 0 else {}
    t_load = time.perf_counter()
    model, tok = load_qwen4(model_dir, router_mode=router_mode, kv_mode=kv_mode, **extra)
    load_s = time.perf_counter() - t_load
    base_active_gb = mx.get_active_memory() / 1e9
    print(f"[bench] Loaded {model_spec} in {load_s:.1f}s (base active={base_active_gb:.2f} GB)", flush=True)

    byte_vocab = build_byte_vocab(tok) if want_accuracy else None
    if ref_map is not None:
        shared_prefix, entries = _build_ladder_from_ref_map(ref_map, depths)
    else:
        shared_prefix, entries = _build_4aligned_nested_ladder(tok, depths, SPEED_TASK_SUFFIX)

    merged_speed: dict[str, dict[str, Any]] = {e["label"]: {"context_tokens": e["total_prompt_tokens"]} for e in entries}
    acc_rows: dict[str, dict[str, Any]] = {}

    want_plain = want_speed and ("plain" in drafters)
    want_df = want_speed and ("dflash2" in drafters)
    want_mtp = want_speed and ("mtp" in drafters)
    acc_pending = want_accuracy

    try:
        # Pass 1 (if DFlash2 requested): prefill + accuracy + plain + DFlash2 in one pass.
        if want_df:
            df_dir = resolve_path(QWEN4_DFLASH2_REPO)
            df = load_qwen4_drafter_mlx(df_dir, model)
            try:
                res_df = _run_prefill_and_decode_pass(
                    model,
                    tok,
                    shared_prefix,
                    entries,
                    drafter=df,
                    drafter_name="dflash2",
                    run_plain_too=want_plain,
                    seeds=seeds,
                    decode_tokens=decode_tokens,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    ref_map=ref_map if acc_pending else None,
                    byte_vocab=byte_vocab if acc_pending else None,
                    acc_out=acc_rows if acc_pending else None,
                )
                for lbl, r in res_df.items():
                    merged_speed[lbl].update(r)
                want_plain = False
                acc_pending = False
            finally:
                df.close()
                del df
                gc.collect()
                mx.clear_cache()

        # Pass 2 (if MTP requested): standalone MTP pass (also scores accuracy + plain if DFlash2 didn't run).
        if want_mtp:
            mtp_dir = resolve_path(QWEN4_MTP_REPO)
            mtp = load_qwen4_drafter_mlx(mtp_dir, model)
            try:
                res_mtp = _run_prefill_and_decode_pass(
                    model,
                    tok,
                    shared_prefix,
                    entries,
                    drafter=mtp,
                    drafter_name="mtp",
                    run_plain_too=want_plain,
                    seeds=seeds,
                    decode_tokens=decode_tokens,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    ref_map=ref_map if acc_pending else None,
                    byte_vocab=byte_vocab if acc_pending else None,
                    acc_out=acc_rows if acc_pending else None,
                )
                for lbl, r in res_mtp.items():
                    if "prefill_tps" in merged_speed[lbl] and "prefill_tps" in r:
                        r["mtp_prefill_tps"] = r.pop("prefill_tps")
                        r.pop("prefill_s", None)
                        r.pop("prefill_new_tokens", None)
                    merged_speed[lbl].update(r)
                want_plain = False
                acc_pending = False
            finally:
                del mtp
                gc.collect()
                mx.clear_cache()

        # Plain-only or accuracy-only fallback pass (no drafter loaded).
        if want_plain or acc_pending:
            res_p = _run_prefill_and_decode_pass(
                model,
                tok,
                shared_prefix,
                entries,
                drafter=None,
                drafter_name="plain",
                run_plain_too=want_plain,
                seeds=seeds,
                decode_tokens=decode_tokens,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                ref_map=ref_map if acc_pending else None,
                byte_vocab=byte_vocab if acc_pending else None,
                acc_out=acc_rows if acc_pending else None,
            )
            for lbl, r in res_p.items():
                merged_speed[lbl].update(r)
    finally:
        model.close()
        del model
        gc.collect()
        mx.clear_cache()

    speed_out = (
        {
            "model": model_spec,
            "load_s": round(load_s, 2),
            "base_active_gb": round(base_active_gb, 2),
            "kv_mode": kv_mode,
            "router_mode": router_mode,
            "gpu_expert_cache_mb": gpu_expert_cache_mb,
            "seeds": seeds,
            "decode_tokens": decode_tokens,
            "depths": merged_speed,
        }
        if want_speed
        else None
    )
    acc_out_dict = (
        {
            "model": model_spec,
            "reference": "Alibaba Cloud API (assumed BF16)",
            "depths": acc_rows,
        }
        if want_accuracy
        else None
    )
    return speed_out, acc_out_dict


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
        if sr.get("mtp_status") == "OOM":
            mtp = "OOM"
        else:
            mtp = f"{sr['mtp_decode_tps']:.1f} tok/s" if "mtp_decode_tps" in sr else "TBD"
        if sr.get("dflash2_status") == "OOM":
            df2 = "OOM"
        else:
            df2 = f"{sr['dflash2_decode_tps']:.1f} tok/s" if "dflash2_decode_tps" in sr else "TBD"
        t1 = f"{ar['top1_pct']:.1f}%" if "top1_pct" in ar else "TBD"
        t5 = f"{ar['top5_pct']:.1f}%" if "top5_pct" in ar else "TBD"
        if "plain_peak_metal_gb" in ar:
            ram = f"{ar['plain_peak_metal_gb']:.2f} GB"
        elif "plain_peak_metal_gb" in sr:
            ram = f"{sr['plain_peak_metal_gb']:.2f} GB"
        elif "dflash2_peak_metal_gb" in sr and "mtp_peak_metal_gb" in sr:
            ram = f"{sr['dflash2_peak_metal_gb']:.2f} / {sr['mtp_peak_metal_gb']:.2f} GB"
        elif "dflash2_peak_metal_gb" in sr:
            ram = f"{sr['dflash2_peak_metal_gb']:.2f} GB"
        elif "mtp_peak_metal_gb" in sr:
            ram = f"{sr['mtp_peak_metal_gb']:.2f} GB"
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
    parser.add_argument("--goal-drafter", default="mtp", choices=("dflash2", "mtp", "none"))
    parser.add_argument("--goal-port", type=int, default=5297)
    parser.add_argument("--server-url", default=None, help="Existing lamq6 serve URL for --parts goal (skips auto-launch)")
    parser.add_argument("--alibaba-cache", type=Path, default=REPO_ROOT / "benchmarks" / "cache" / "alibaba_ref.json")
    parser.add_argument(
        "--frozen-prompts",
        action="store_true",
        help="Use frozen prompt slices from --alibaba-cache for speed runs without running accuracy scoring",
    )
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

    want_speed = "speed" in parts
    want_acc = "accuracy" in parts
    if want_speed or want_acc:
        heading = (
            "Unified Speed, Peak RAM & Accuracy Ladder"
            if (want_speed and want_acc)
            else ("Real-Codebase Speed & Peak RAM Ladder" if want_speed else "Step-Wise Decode Accuracy vs. Alibaba Cloud API")
        )
        print(f"\n=== {heading} ===", flush=True)
        speed_res, acc_res = run_unified_speed_and_accuracy(
            args.model,
            depths,
            want_speed=want_speed,
            want_accuracy=want_acc,
            drafters=drafters,
            cache_path=args.alibaba_cache,
            use_frozen_prompts=args.frozen_prompts,
            api_tokens=args.api_tokens,
            router_mode=args.router_mode,
            kv_mode=args.global_kv,
            gpu_expert_cache_mb=args.gpu_expert_cache_mb,
            seeds=seeds,
            decode_tokens=args.decode_tokens,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        if speed_res is not None:
            report["speed"] = speed_res
        if acc_res is not None:
            report["accuracy"] = acc_res

    if "goal" in parts:
        print("\n=== Real-World `/goal` Multi-Objective Sanity Check ===", flush=True)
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
