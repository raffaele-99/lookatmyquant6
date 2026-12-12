"""Compare local Qwen4 revisions with identical prompts, token budgets and output hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from runtime_mlx import Runtime
from runtime_mlx.qwen4 import Qwen4PromptCache
from runtime_mlx.qwen4.generate import stream_qwen4

CODE = "Write a Python implementation of an LRU cache using a dictionary and a doubly linked list. Include examples and tests."
MATH = "What is 17 times 23? Show the calculation step by step and then explain how to check your answer."


def _prompt(runtime, length, *, code_suffix=False):
    text = "The library contains a collection of rare books and printed documents. Keep a running total of the pages in the following volumes.\n"
    books = " ".join(f"Book {i} contains {i * 7 + 31} pages." for i in range(length // 6 + 50))
    if code_suffix:
        # Keep both the start of the conversation and the complete final task.
        ids = runtime.encode_prompt("Partial library catalogue:\n" + books + "\nEnd of excerpt.\n\n" + CODE)
        if len(ids) < length:
            raise ValueError("Tokenised catalogue is too short")
        ids = ids[:length - 128] + ids[-128:]
    else:
        ids = runtime.encode_prompt((text + books)[:length * 8])[:length]
    if len(ids) != length:
        raise ValueError("Tokenised book list is too short")
    return ids


def _measure(runtime, ids, steps, temp, count, cache=None):
    stats = {}
    tokens = []
    cold = runtime.model.cold_store
    before = (cold.hits, cold.misses, cold.bytes_read) if cold else None
    mx.synchronize()
    mx.reset_peak_memory()
    start = time.perf_counter()
    # A fixed length avoids giving shorter answers an advantage. Keep the first token out of decode timing.
    for block in stream_qwen4(
        runtime.model, ids, max_tokens=count, temp=temp, top_p=0.95, top_k=20, seed=17,
        eos_ids={-1}, drafter=runtime.drafter if steps else None, draft_steps=steps, stats_out=stats, prompt_cache=cache,
    ):
        tokens.extend(block)
    mx.synchronize()
    elapsed = time.perf_counter() - start
    if len(tokens) != count or stats["decode_tokens"] != count - 1:
        raise RuntimeError("Unexpected token count")
    reused = stats["prompt_cached_tokens"]
    result = {
        "prompt_tokens": len(ids), "generated_tokens": count, "steps": steps, "temperature": temp,
        "cached_tokens": reused, "prompt_s": stats["prompt_s"],
        "prefill_tps": None if reused else len(ids) / stats["prompt_s"],
        "decode_tps": (count - 1) / stats["rounds_s"],
        "wall_s": elapsed, "tokens_per_check": stats["tokens_per_check"], "peak_bytes": mx.get_peak_memory(),
        "prompt_sha256": hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
        "output_sha256": hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
    }
    if before:
        result.update(cold_hits=cold.hits - before[0], cold_misses=cold.misses - before[1],
                      cold_bytes=cold.bytes_read - before[2])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("mtp", type=Path)
    parser.add_argument("--router-mode", choices=("stock", "balanced", "fast"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--long-cache-dir", type=Path, help="Benchmark code decode with a shared Q4 prefix on disk")
    args = parser.parse_args()
    if not args.checkpoint.is_dir() or not args.mtp.is_dir() or min(args.length, args.runs) < 1:
        parser.error("Supply two local checkpoint directories and positive run and prompt lengths")
    cache = None
    if args.long_cache_dir is not None:
        if not 257 <= args.length <= 262144 - 65:
            parser.error("--long-cache-dir requires --length between 257 and 262079")
        cache = Qwen4PromptCache(max_entries=0, cache_dir=args.long_cache_dir / "qwen4-benchmark")

    # Match the server's free-buffer budget across repeated cache restores.
    mx.set_cache_limit(512 << 20)
    start = time.perf_counter()
    kv_mode = "q4_0" if cache is not None else "q8_0"
    runtime = Runtime.load(args.checkpoint, drafter=str(args.mtp), router_mode=args.router_mode, global_kv=kv_mode)
    try:
        mx.synchronize()
        print(json.dumps({"load_s": time.perf_counter() - start, "active_bytes": mx.get_active_memory(),
                          "router_mode": runtime.model.active_router_mode, "kv_mode": kv_mode}), flush=True)
        prompt = _prompt(runtime, args.length, code_suffix=cache is not None)
        if cache is not None:
            cases = (("long-code", prompt, 3, 0.0), ("long-sample", prompt, 3, 1.0))
        else:
            code, math = runtime.encode_prompt(CODE), runtime.encode_prompt(MATH)
            cases = (
                ("plain", code, 0, 0.0), ("code", code, 3, 0.0), ("sample", code, 3, 1.0),
                ("math", math, 3, 0.0), ("books", prompt, 3, 0.0),
            )
        for run in range(args.runs + 1):
            for name, ids, steps, temp in cases:
                result = _measure(runtime, ids, steps, temp, 65 if run else 9, cache)
                if run and cache is not None and result["cached_tokens"] != len(ids) - 1:
                    raise RuntimeError("The measured run did not restore the complete prefix")
                print(json.dumps({"case": name, "run": run, **result}), flush=True)
    finally:
        runtime.model.close()


if __name__ == "__main__":
    main()
