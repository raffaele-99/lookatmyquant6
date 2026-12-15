# Lightweight Real-World Benchmark Proposal

## Goal

Give users honest, repeatable speed, memory, and accuracy numbers for `lamq6` (`Qwen4-35B-A3B`) on a single 24 GB Apple Silicon Mac — without rented cloud GPUs, synthetic toy prompts, or multi-day evaluation harnesses.

The benchmark splits into three small, practical parts that together take ~15–20 minutes per checkpoint and cost ~$0.20 once in API usage.

---

## 1. Speed and Peak RAM (`4K` → `256K`, Local, ~5–10 min)

### Setup
- Capture **one real long coding-agent session** (multi-file reads, reasoning, tool calls, and edits) pre-tokenised once to exact integer token IDs up to `256K` tokens.
- Slice the exact same token sequence at `4K`, `16K`, `32K`, `64K`, `128K`, and `256K` (up to each configuration's usable limit).

### What Is Measured at Each Context Length
- **Avg Prefill (tok/s):** Measured both cold (uncached prefix) or on a fixed `+2,048`-token incremental turn, labelled clearly so cached hits and full prefills are never mixed.
- **Avg Decode (tok/s):** Measured separately for **Plain (`--no-mtp`)**, **Native MTP**, and **DFlash2** starting from the exact same prefix tokens (`temp=1.0, top_p=0.95, top_k=20`, 3-seed mean over ~256 generated tokens per depth).
- **Peak RAM:** Reported per drafter (since Native MTP and DFlash2 differ by ~1 GB at `256K`), recording both Peak Metal (`mx.get_peak_memory()`) and process RSS. For disk-streaming splits, record whether the OS page cache is cold or warm.

### Why This Works
- Every checkpoint reliably reaches `256K` using real coding text instead of synthetic filler.
- Plain, Native MTP, and DFlash2 are compared apples-to-apples on identical starting contexts instead of diverged agent trajectories.

---

## 2. Token Accuracy vs. Alibaba Cloud API (`Top-1` / `Top-5`, ~$0.20 Once)

### Setup
- Run Alibaba Cloud's official `/chat/completions` endpoint **once** with `logprobs=True` and `top_logprobs=5` (respecting DashScope's actual API limits — no `echo=True` or `top_logprobs=20` assumptions) on real coding prompts at each context band (`4K`, `16K`, `32K`, `64K`, `128K`, `256K`), collecting **~500 generated assistant tokens per band**.
- Save the exact rendered prompts, generated responses, and top-5 logprobs locally so every `lamq6` checkpoint replays against the same cached reference at `$0` repeat API cost.
- Verify byte-for-byte token-string alignment before scoring so chat-template or BPE mismatches never silently corrupt results.

### What Is Measured
- **`Top-1`:** Exact agreement with Alibaba's top predicted token.
- **`Top-5`:** How often Alibaba's top predicted token stays inside `lamq6`'s top five choices.
- Score through `lamq6`'s actual decode step path (not only chunked prefill) so decode kernels are verified too.
- Label results plainly as **agreement with Alibaba Cloud's official API** (assumed BF16, serving precision unverified).

### Why This Works
- Uses ~500 tokens per band to smooth out small-window prose vs. syntax noise.
- Costs pennies once, requires zero rented GPU clusters, and stays 100% honest about what the reference endpoint is.

---

## 3. Real-World `/goal` Sanity Check (1 Real Run per Checkpoint)

### Setup
- Maintain **one real `/goal` task** where an agent reads a real file and works through every objective in it end-to-end against `lamq6 serve`.
- Run with `--no-repeat-guard` (so server-side nudges don't mask looping) and default remaining-context `--max-tokens` (so long thinking turns aren't truncated).

### What Is Recorded
- **Objectives completed** (automated test pass count).
- **Turns taken** and any observed failure modes (loops, malformed tool calls, forgotten early constraints).
- **Observed live speed and peak RAM** across the real session.

### Why This Works
- Token-level `Top-1` / `Top-5` cannot detect compounding errors when a model reads its own prior turns.
- One genuine end-to-end `/goal` run catches obvious snowballing, tool-call drift, and long-thinking failures without building a complex multi-repo harness.

---

## Resulting User-Facing Summary (`docs/benchmarks.md`)

Keep each checkpoint table minimal and scannable:

`| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |`

Pair each table with one short line noting the real-world `/goal` run result (objectives passed and any loops/issues observed).
