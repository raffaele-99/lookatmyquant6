# Benchmarks

## Overview

This document records speed, accuracy, and peak memory for `Qwen4-35B-A3B` on a 24 GB Apple M6 Mac mini. Runs use commit `2d79ffe` with default settings. Checkpoint details and memory budgets live in [qwen4-35b-a3b.md](qwen4-35b-a3b.md).

## Methodology

### Speed and Memory

Speed and memory is measured by creating a markdown file with a set of increasingly difficult tasks and setting a `/goal`-style objective for the model to complete every task in that file. We do this because short prompts hide how speed and unified memory behave as context grows.

### Accuracy

We measure accuracy by comparing `lamq6` against Alibaba Cloud's official `/completions` endpoint on identical prompts and contexts. We assume Alibaba serves BF16 weights. Comparing directly against the official paid provider shows how closely local quantised serving matches the presumed "official" service.

### Metrics

- **Avg Prefill:** Average speed for reading the prompt and context, in tokens per second.
- **Avg Decode:** Average generation speed without speculative drafting.
- **Avg Decode (MTP):** Average generation speed with native MTP speculative drafting enabled.
- **Avg Decode (DFlash2):** Average generation speed with DFlash2 speculative drafting enabled.
- **Top-1:** How often `lamq6` picks the exact same top next token as Alibaba's API.
- **Top-5:** How often Alibaba's top next token stays inside `lamq6`'s top five choices.
- **Peak RAM:** Highest unified memory used during the run.

## Results

### `14.0 GB`

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 658 tok/s | 33.3 tok/s | 55.0 tok/s | 51.1 tok/s | 94.5% | 100.0% | 15.55 GB |
| 16K | 738 tok/s | 32.5 tok/s | 42.1 tok/s | 51.3 tok/s | 94.8% | 100.0% | 15.72 GB |
| 32K | 733 tok/s | 32.0 tok/s | 49.7 tok/s | 41.8 tok/s | 93.0% | 99.8% | 15.92 GB |
| 64K | 724 tok/s | 31.7 tok/s | 54.8 tok/s | 45.6 tok/s | 93.0% | 100.0% | 16.33 GB |
| 128K | 682 tok/s | 29.6 tok/s | 56.9 tok/s | 38.8 tok/s | 96.8% | 100.0% | 17.14 GB |
| 256K | 437 tok/s | 29.3 tok/s | OOM | 39.5 tok/s | 92.2% | 100.0% | 18.48 GB |

### `11.8 GB`

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 685 tok/s | 36.2 tok/s | 64.6 tok/s | 71.7 tok/s | 93.8% | 100.0% | 13.25 GB |
| 16K | 746 tok/s | 36.6 tok/s | 62.6 tok/s | 58.2 tok/s | 95.2% | 99.5% | 13.38 GB |
| 32K | 740 tok/s | 35.5 tok/s | 60.0 tok/s | 59.5 tok/s | 92.0% | 100.0% | 13.58 GB |
| 64K | 733 tok/s | 35.5 tok/s | 58.7 tok/s | 50.6 tok/s | 92.8% | 100.0% | 13.98 GB |
| 128K | 685 tok/s | 34.2 tok/s | 56.0 tok/s | 47.6 tok/s | 95.0% | 100.0% | 14.80 GB |
| 256K | 611 tok/s | 33.5 tok/s | 49.0 tok/s | 44.6 tok/s | 91.2% | 100.0% | 16.43 GB |

### `3.5+17.1 GB` Split

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 302 tok/s | 17.0 tok/s | 36.7 tok/s | 38.5 tok/s | 93.8% | 100.0% | 7.93 GB |
| 16K | 452 tok/s | 12.5 tok/s | 22.9 tok/s | 28.7 tok/s | 95.2% | 99.5% | 8.08 GB |
| 32K | 475 tok/s | 12.7 tok/s | 26.6 tok/s | 28.7 tok/s | 92.0% | 99.8% | 8.28 GB |
| 64K | 506 tok/s | 11.4 tok/s | 25.4 tok/s | 30.4 tok/s | 92.8% | 100.0% | 8.70 GB |
| 128K | 485 tok/s | 11.3 tok/s | 19.6 tok/s | 23.7 tok/s | 94.0% | 100.0% | 9.54 GB |
| 256K | 347 tok/s | 8.8 tok/s | 13.7 tok/s | 13.6 tok/s | 91.0% | 100.0% | 11.23 GB |

### Upstream Baseline

Stock upstream (`aa7247b`) runs the `11.8 GB` checkpoint with default settings on the same machine. Upstream does not support DFlash2. At 256K, upstream stalls in SSD swap during decode.

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 515 tok/s | 30.2 tok/s | 45.0 tok/s | 93.5% | 100.0% | 13.49 GB |
| 16K | 486 tok/s | 29.9 tok/s | 48.4 tok/s | 95.2% | 99.5% | 13.79 GB |
| 32K | 478 tok/s | 29.4 tok/s | 47.1 tok/s | 92.5% | 99.8% | 14.18 GB |
| 64K | 451 tok/s | 28.5 tok/s | 44.1 tok/s | 93.8% | 100.0% | 14.96 GB |
| 128K | 401 tok/s | 27.1 tok/s | 43.3 tok/s | 95.2% | 100.0% | 16.58 GB |
| 256K | 50.5 tok/s | Swap | Swap | — | — | 18.67+ GB |

## Mistral 5 Nano (`24 GB` Checkpoint)

These runs measure `Mistral-5-Nano-LookAtMyQuant-24GB` with `mtp_rtr2` on the same 24 GB Apple M6 Mac mini. Runs use the `24gb_mac` preset (`7.0 GB` expert slab cap) on top of commit `f4bdc96` with prompt lookup disabled. Checkpoint details and memory budgets live in [mistral5-nano.md](mistral5-nano.md).

### Long-Context Speed and Peak Memory

Every row uses a fresh subprocess and sequential execution on an idle GPU. `MTP Steady` excludes the one-time graph compilation on the first verification block.

| Context | Live KV Mode | Avg Prefill | Avg Decode | MTP Steady | KV + Idx RAM | Peak RAM |
|---|---|---:|---:|---:|---:|---:|
| 4K | `off` | 161.2 tok/s | 9.87 tok/s | 6.34 tok/s | 76.0 MB | 10.81 GB |
| 16K | `off` | 352.9 tok/s | 6.33 tok/s | 11.19 tok/s | 147.3 MB | 11.25 GB |
| 32K | `off` | 373.3 tok/s | 6.76 tok/s | 5.45 tok/s | 242.4 MB | 11.28 GB |
| 64K | `off` | 356.2 tok/s | 7.34 tok/s | 5.73 tok/s | 432.6 MB | 11.54 GB |
| 128K | `off` | 342.9 tok/s | — | 8.97 tok/s | 813.1 MB | 11.98 GB |
| 128K | `exact` (`auto`) | 282.6 tok/s | — | 7.41 tok/s | 649.5 MB | 12.10 GB |
| 128K | `e8` | 274.4 tok/s | — | 8.21 tok/s | 472.6 MB | 12.19 GB |
| 256K | `e8` | 253.3 tok/s | — | 6.77 tok/s | 894.5 MB | 12.85 GB |

At 128K, `exact` and `e8` both match the uncompressed `off` greedy output identically. At 16K, `exact`, `e8_tight`, and `e8` all match `24/24` greedy tokens on both `T=1` and `MTP` verification.

### Long-Context Decode Throughput (`128K` and `256K`, `e8` Live KV)

These runs compare the final decode stack against the pre-sprint baseline (`b13b60a`) on the same 24 GB M6 Mac mini. All runs use `Mistral-5-Nano-LookAtMyQuant-24GB`, `mtp_rtr2`, `24gb_mac`, and a persistent external-NVMe compressed disk prefix cache.

| Context | Workload | Baseline (`b13b60a`) | Final Decode Stack | Speedup | Prefix Reload | Peak RAM | Greedy Parity |
|---|---|---:|---:|---:|---:|---:|---:|
| 128K | Analytical reasoning (lookup off, warm) | 6.51 tok/s | 14.63 tok/s | 2.25x | 0.50 s | 12.69 GB | 64/64 (100%) |
| 128K | Analytical reasoning (lookup on) | 7.79 tok/s | 15.09 tok/s | 1.94x | 0.50 s | 12.62 GB | 64/64 (100%) |
| 128K | Archive continuation (lookup on, warm) | 15.47 tok/s | 23.32 tok/s | 1.51x | 0.49 s | 12.72 GB | 64/64 (100%) |
| 256K | Analytical reasoning (lookup off, cold) | 2.47 tok/s | 9.27 tok/s | 3.75x | 4.78 s | 14.29 GB | Tie at tok 4 |
| 256K | Analytical reasoning (lookup off, warm) | 9.03 tok/s | 17.92 tok/s | 1.98x | 0.96 s | 14.29 GB | Tie at tok 4 |
| 256K | Archive continuation (lookup off, cold) | 3.37 tok/s | 6.60 tok/s | 1.96x | 1.02 s | 12.88 GB | 64/64 (100%) |
| 256K | Archive continuation (lookup on, warm) | 22.32 tok/s | 31.27 tok/s | 1.40x | 0.95 s | 13.56 GB | 64/64 (100%) |

The `14.29 GB` peak on the analytical 256K row includes the one-time `131K` to `262K` prefill pass. Reloading the cached `262,144`-token prefix from external NVMe peaks at `12.88 GB` to `13.56 GB`.

### Upstream Baseline (`2de6663`)

Untouched upstream (`2de6663`) runs the same `24 GB` checkpoint and `mtp_rtr2` with `24gb_mac` on the same machine. At 16K, `lamq6` matches `24/24` upstream greedy tokens while cutting peak unified memory by `7.79 GB`.

| Context | Runtime | Avg Prefill | Avg Decode | Peak RAM | Greedy Parity |
|---|---|---:|---:|---:|---:|
| 4K | Upstream `2de6663` | 118.1 tok/s | 1.26 tok/s | 18.61 GB | Baseline |
| 4K | `lamq6` (`f4bdc96`+) | 162.0 tok/s | 8.74 tok/s | 10.83 GB | Tie on list item |
| 16K | Upstream `2de6663` | 177.5 tok/s | 0.98 tok/s | 18.94 GB | Baseline |
| 16K | `lamq6` (`f4bdc96`+) | 366.3 tok/s | 6.32 tok/s | 11.15 GB | 24/24 (100%) |
