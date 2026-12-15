# Benchmarks

## Overview

This document records speed, accuracy, and peak memory for `Qwen4-35B-A3B` on a 24 GB Apple M6 Mac mini. All runs use default settings. Checkpoint details and memory budgets live in [qwen4-35b-a3b.md](qwen4-35b-a3b.md).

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

### `14.0 GB` (Whole Checkpoint, `2d79ffe`)

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 658 tok/s | 33.3 tok/s | 55.0 tok/s | 51.1 tok/s | 94.5% | 100.0% | 15.55 GB |
| 16K | 738 tok/s | 32.5 tok/s | 42.1 tok/s | 51.3 tok/s | 94.8% | 100.0% | 15.72 GB |
| 32K | 733 tok/s | 32.0 tok/s | 49.7 tok/s | 41.8 tok/s | 93.0% | 99.8% | 15.92 GB |
| 64K | 724 tok/s | 31.7 tok/s | 54.8 tok/s | 45.6 tok/s | 93.0% | 100.0% | 16.33 GB |
| 128K | 682 tok/s | 29.6 tok/s | 56.9 tok/s | 38.8 tok/s | 96.8% | 100.0% | 17.14 GB |
| 256K | 437 tok/s | 29.3 tok/s | OOM | 39.5 tok/s | 92.2% | 100.0% | 18.48 GB |

Peak RAM shows base unified memory across prefill and decode. Native MTP fits up to 128K on 24 GB RAM and hits Metal OOM at 256K. DFlash2 reaches 256K at 18.42 GB peak RAM.

The `/goal` check with native MTP passed 5/5 objectives across 6 turns and 4,863 generated tokens. It averaged 64.1 tok/s decode with zero invalid tool calls and 16.28 GB peak RAM.

### `11.8 GB` (Whole Checkpoint, `ab4e537`)

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 685 tok/s | 36.2 tok/s | 64.6 tok/s | 71.7 tok/s | 93.8% | 100.0% | 13.25 GB |
| 16K | 746 tok/s | 36.6 tok/s | 62.6 tok/s | 58.2 tok/s | 95.2% | 99.5% | 13.38 GB |
| 32K | 740 tok/s | 35.5 tok/s | 60.0 tok/s | 59.5 tok/s | 92.0% | 100.0% | 13.58 GB |
| 64K | 733 tok/s | 35.5 tok/s | 58.7 tok/s | 50.6 tok/s | 92.8% | 100.0% | 13.98 GB |
| 128K | 685 tok/s | 34.2 tok/s | 56.0 tok/s | 47.6 tok/s | 95.0% | 100.0% | 14.80 GB |
| 256K | 611 tok/s | 33.5 tok/s | 49.0 tok/s | 44.6 tok/s | 91.2% | 100.0% | 16.43 GB |

Peak RAM shows base unified memory across prefill and decode. Native MTP adds up to 0.9 GB at 256K.

The `/goal` check with DFlash2 passed 5/5 objectives across 17 turns and 20,516 generated tokens. It averaged 94.5 tok/s decode with zero invalid tool calls and 13.75 GB peak RAM.

### `3.5+17.1 GB` Split (`stock` Routing, `4 GB` GPU Expert Cache, `2d79ffe`)

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 302 tok/s | 17.0 tok/s | 36.7 tok/s | 38.5 tok/s | 93.8% | 100.0% | 7.93 GB |
| 16K | 452 tok/s | 12.5 tok/s | 22.9 tok/s | 28.7 tok/s | 95.2% | 99.5% | 8.08 GB |
| 32K | 475 tok/s | 12.7 tok/s | 26.6 tok/s | 28.7 tok/s | 92.0% | 99.8% | 8.28 GB |
| 64K | 506 tok/s | 11.4 tok/s | 25.4 tok/s | 30.4 tok/s | 92.8% | 100.0% | 8.70 GB |
| 128K | 485 tok/s | 11.3 tok/s | 19.6 tok/s | 23.7 tok/s | 94.0% | 100.0% | 9.54 GB |
| 256K | 347 tok/s | 8.8 tok/s | 13.7 tok/s | 13.6 tok/s | 91.0% | 100.0% | 11.23 GB |

Peak RAM shows base unified memory across prefill and decode. Native MTP reaches 11.53 GB at 256K and slows 256K prefill to 116 tok/s.
