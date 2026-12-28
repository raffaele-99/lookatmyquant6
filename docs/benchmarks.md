# Benchmarks

## Overview

These tests measure speed, accuracy, and peak unified memory on a 24 GB Apple M6 Mac mini.
Both models use the default `lamq6` settings for the specified commit.

- [Qwen4-35B-A3B](qwen4-35b-a3b.md) `11.8 GB` uses `11612f5b9fb98b572c7c571c5b20e032e1a46b7e`.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) `3.5+17.1 GB` split uses `11612f5b9fb98b572c7c571c5b20e032e1a46b7e`.
- [Mistral 5 Nano](mistral5-nano.md) uses `c80aaf88ab078f972d009bd4905a5e30524ca5b0`.

## Methodology

### Speed and Memory

The test gives the model a Markdown file of increasingly difficult tasks.
A `/goal` instruction asks the model to complete every task.
This measures throughput and unified memory use as the context grows.

### Accuracy

We measure accuracy by comparing `lamq6` against Alibaba Cloud's official `/completions` endpoint on identical prompts and contexts.
We assume Alibaba serves BF16 weights.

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
| 4K | 867 tok/s | 39.7 tok/s | 78.1 tok/s | 61.2 tok/s | 94.0% | 100.0% | 13.69 GB |
| 16K | 1127 tok/s | 39.9 tok/s | 74.7 tok/s | 71.4 tok/s | 94.5% | 99.8% | 13.94 GB |
| 32K | 1105 tok/s | 40.0 tok/s | 76.9 tok/s | 65.4 tok/s | 92.5% | 100.0% | 14.14 GB |
| 64K | 1110 tok/s | 38.8 tok/s | 71.4 tok/s | 62.2 tok/s | 92.2% | 100.0% | 14.54 GB |
| 128K | 1034 tok/s | 38.5 tok/s | 71.4 tok/s | 64.8 tok/s | 95.5% | 100.0% | 15.36 GB |
| 256K | 937 tok/s | 36.6 tok/s | 68.7 tok/s | 59.4 tok/s | 91.5% | 100.0% | 16.69 GB |

### `3.5+17.1 GB` Split

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---:|---:|---:|---:|
| 4K | 352 tok/s | 20.7 tok/s | 49.7 tok/s | 7.79 GB |
| 16K | 925 tok/s | 32.2 tok/s | 61.7 tok/s | 7.95 GB |
| 32K | 868 tok/s | 32.1 tok/s | 67.4 tok/s | 8.19 GB |
| 64K | 971 tok/s | 29.6 tok/s | 60.9 tok/s | 8.63 GB |
| 128K | 896 tok/s | 22.8 tok/s | 62.0 tok/s | 9.54 GB |
| 256K | 834 tok/s | 15.5 tok/s | 32.7 tok/s | 11.42 GB |

### Upstream Baseline

Upstream commit `aa7247bad105d4e4c97624fc9c8fba9004060bc7` runs the `11.8 GB` checkpoint with default settings on the same machine. Upstream does not support DFlash2. At 256K, upstream stalls in SSD swap during decode.

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 515 tok/s | 30.2 tok/s | 45.0 tok/s | 93.5% | 100.0% | 13.49 GB |
| 16K | 486 tok/s | 29.9 tok/s | 48.4 tok/s | 95.2% | 99.5% | 13.79 GB |
| 32K | 478 tok/s | 29.4 tok/s | 47.1 tok/s | 92.5% | 99.8% | 14.18 GB |
| 64K | 451 tok/s | 28.5 tok/s | 44.1 tok/s | 93.8% | 100.0% | 14.96 GB |
| 128K | 401 tok/s | 27.1 tok/s | 43.3 tok/s | 95.2% | 100.0% | 16.58 GB |
| 256K | 50.5 tok/s | Swap | Swap | — | — | 18.67+ GB |

## Mistral 5 Nano (`24 GB` Checkpoint)

These runs measure `Mistral-5-Nano-LookAtMyQuant-24GB` with `mtp_rtr2`.

### `24 GB`

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---:|---:|---:|---:|
| 4K | 451 tok/s | 20.3 tok/s | 56.2 tok/s | 15.96 GB |
| 16K | 1013 tok/s | 29.6 tok/s | 60.0 tok/s | 16.48 GB |
| 32K | 1007 tok/s | 28.4 tok/s | 52.0 tok/s | 17.22 GB |
| 64K | 957 tok/s | 29.0 tok/s | 56.9 tok/s | 17.44 GB |
| 128K | 817 tok/s | 17.0 tok/s | 48.3 tok/s | 14.27 GB |
| 256K | 711 tok/s | 15.0 tok/s | 45.4 tok/s | 13.37 GB |

### Upstream Baseline (`2de6663`)

Upstream commit `2de6663dd2d704337b6eecae820d210734825814` runs the same `24 GB` checkpoint and `mtp_rtr2` with `24gb_mac`. At 16K, `lamq6` cuts peak unified memory by `2.46 GB`. It decodes `61.20×` faster with MTP and prefills `5.71×` faster.

| Context | Runtime | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---|---:|---:|---:|---:|
| 4K | Upstream `2de6663` | 118.1 tok/s | 1.26 tok/s | — | 18.61 GB |
| 4K | `lamq6` (`c80aaf8`) | 451.4 tok/s | 20.29 tok/s | 56.21 tok/s | 15.96 GB |
| 16K | Upstream `2de6663` | 177.5 tok/s | 0.98 tok/s | — | 18.94 GB |
| 16K | `lamq6` (`c80aaf8`) | 1013.0 tok/s | 29.63 tok/s | 59.98 tok/s | 16.48 GB |
