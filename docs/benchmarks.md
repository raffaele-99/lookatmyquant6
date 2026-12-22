# Benchmarks

## Overview

This document records speed, accuracy, and peak memory for `Qwen4-35B-A3B` and `Mistral 5 Nano` on a 24 GB Apple M6 Mac mini. Runs use commit `860b11b` with default settings. Checkpoint details and memory budgets live in [qwen4-35b-a3b.md](qwen4-35b-a3b.md) and [mistral5-nano.md](mistral5-nano.md).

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

### `11.8 GB`

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 846 tok/s | 39.1 tok/s | 65.6 tok/s | 78.3 tok/s | 94.0% | 100.0% | 13.17 GB |
| 16K | 772 tok/s | 39.2 tok/s | 66.0 tok/s | 67.6 tok/s | 94.5% | 99.8% | 13.38 GB |
| 32K | 756 tok/s | 38.0 tok/s | 71.6 tok/s | 62.9 tok/s | 91.5% | 100.0% | 13.60 GB |
| 64K | 732 tok/s | 37.2 tok/s | 61.5 tok/s | 57.9 tok/s | 93.2% | 100.0% | 14.04 GB |
| 128K | 693 tok/s | 36.8 tok/s | 63.5 tok/s | 53.3 tok/s | 94.5% | 100.0% | 14.91 GB |
| 256K | 614 tok/s | 34.7 tok/s | 50.8 tok/s | 48.3 tok/s | 91.8% | 100.0% | 16.66 GB |

Every depth through 128K and 256K `DFlash2` (`16.03 GB` peak) ran with zero swap. Setting `LAMQ_QWEN4_LIVE_KV=e8` lowers 256K MTP peak RAM to `15.21 GB` at `46.0 tok/s` with zero swap.

### `3.5+17.1 GB` Split

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---:|---:|---:|---:|
| 4K | 332 tok/s | 20.1 tok/s | 44.2 tok/s | 8.11 GB |
| 16K | 433 tok/s | 9.8 tok/s | 26.4 tok/s | 8.41 GB |
| 32K | 448 tok/s | 19.5 tok/s | 29.1 tok/s | 8.75 GB |
| 64K | 420 tok/s | 13.0 tok/s | 23.1 tok/s | 9.05 GB |
| 128K | 457 tok/s | 9.7 tok/s | 28.1 tok/s | 9.98 GB |
| 256K | 374 tok/s | 7.0 tok/s | 17.6 tok/s | 11.85 GB |

Runs use `--router-mode stock` and `--gpu-expert-cache-mb 4096` with native MTP. Stock routing preserves Alibaba API parity. At 4K, Top-1 reaches `94.0%` and Top-5 reaches `100.0%`. At 16K, Top-1 reaches `95.2%` and Top-5 reaches `99.5%`.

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

These runs measure `Mistral-5-Nano-LookAtMyQuant-24GB` with `mtp_rtr2` on the same 24 GB Apple M6 Mac mini. Runs use commit `860b11b` with default settings (`24gb_mac` preset and `auto` live KV). Checkpoint details and memory budgets live in [mistral5-nano.md](mistral5-nano.md).

### `24 GB`

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---:|---:|---:|---:|
| 4K | 182 tok/s | 14.1 tok/s | 20.2 tok/s | 11.56 GB |
| 16K | 339 tok/s | 23.4 tok/s | 26.2 tok/s | 11.75 GB |
| 32K | 359 tok/s | 24.0 tok/s | 25.7 tok/s | 11.95 GB |
| 128K | 283 tok/s | — | 21.8 tok/s | 11.92 GB |
| 256K | 253 tok/s | — | 11.9 tok/s | 12.80 GB |

At 128K and 256K, decode reuses an external NVMe disk prompt cache (`0.50 s` and `0.95 s` reload) with zero swap. Greedy output matches the uncompressed baseline identically (`64/64` tokens at 128K and 256K).

### Upstream Baseline (`2de6663`)

Untouched upstream (`2de6663`) runs the same `24 GB` checkpoint and `mtp_rtr2` with `24gb_mac` on the same machine. At 16K, `lamq6` matches `24/24` upstream greedy tokens while cutting peak unified memory by `7.19 GB`.

| Context | Runtime | Avg Prefill | Avg Decode | Peak RAM | Greedy Parity |
|---|---|---:|---:|---:|---|
| 4K | Upstream `2de6663` | 118.1 tok/s | 1.26 tok/s | 18.61 GB | Baseline |
| 4K | `lamq6` (`860b11b`) | 181.8 tok/s | 14.07 tok/s | 11.56 GB | Tie on list item |
| 16K | Upstream `2de6663` | 177.5 tok/s | 0.98 tok/s | 18.94 GB | Baseline |
| 16K | `lamq6` (`860b11b`) | 338.5 tok/s | 23.41 tok/s | 11.75 GB | 24/24 (100%) |
