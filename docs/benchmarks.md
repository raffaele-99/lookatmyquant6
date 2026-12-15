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

### `14.0 GB` (Whole Checkpoint)

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 16K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 32K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 64K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 128K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 256K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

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

### `3.5+17.1 GB` Split (`stock` Routing, `4 GB` GPU Expert Cache)

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | TBD | TBD | TBD | TBD | 92.5% | 99.5% | TBD |
| 16K | TBD | TBD | TBD | TBD | 87.5% | 99.5% | TBD |
| 32K | TBD | TBD | TBD | TBD | 96.0% | 100.0% | TBD |
| 64K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 128K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 256K | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
