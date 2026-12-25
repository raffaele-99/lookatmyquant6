# Benchmarks

## Overview

These tests measure speed, accuracy, and peak unified memory on a 24 GB Apple M6 Mac mini.
Both models use the default `lamq6` settings for the specified commit.

- [Qwen4-35B-A3B](qwen4-35b-a3b.md) `11.8 GB` uses `9d54a1e7c0b433b848dbf7bf5bbd1c42ab704139`.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) `3.5+17.1 GB` split uses `10b2586731fddb2056b1a81975b1b818a76fbb48`.
- [Mistral 5 Nano](mistral5-nano.md) uses `765acc4d6d5d4ec56730b5b9b7517fe1a3c4ed9d`.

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
| 4K | 790 tok/s | 40.5 tok/s | 74.3 tok/s | 70.2 tok/s | 94.0% | 100.0% | 13.04 GB |
| 16K | 819 tok/s | 41.9 tok/s | 80.2 tok/s | 75.2 tok/s | 94.5% | 99.8% | 13.26 GB |
| 32K | 788 tok/s | 40.7 tok/s | 83.2 tok/s | 65.2 tok/s | 91.5% | 100.0% | 13.58 GB |
| 64K | 778 tok/s | 39.5 tok/s | 67.3 tok/s | 59.2 tok/s | 93.2% | 100.0% | 13.93 GB |
| 128K | 724 tok/s | 38.7 tok/s | 66.4 tok/s | 65.6 tok/s | 94.5% | 100.0% | 14.83 GB |
| 256K | 633 tok/s | 33.4 tok/s | 52.7 tok/s | 52.7 tok/s | 91.8% | 100.0% | 16.66 GB |

### `3.5+17.1 GB` Split

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---:|---:|---:|---:|
| 4K | 467 tok/s | 27.9 tok/s | 53.1 tok/s | 7.76 GB |
| 16K | 436 tok/s | 20.1 tok/s | 49.2 tok/s | 7.98 GB |
| 32K | 427 tok/s | 15.9 tok/s | 41.0 tok/s | 8.23 GB |
| 64K | 517 tok/s | 15.9 tok/s | 44.5 tok/s | 8.66 GB |
| 128K | 504 tok/s | 13.8 tok/s | 33.5 tok/s | 9.61 GB |
| 256K | 244 tok/s | 8.8 tok/s | 16.5 tok/s | 11.45 GB |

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
| 4K | 215 tok/s | 14.3 tok/s | 24.8 tok/s | 11.48 GB |
| 16K | 602 tok/s | 25.0 tok/s | 31.1 tok/s | 11.78 GB |
| 32K | 487 tok/s | 27.3 tok/s | 34.0 tok/s | 11.99 GB |
| 64K | 452 tok/s | 25.3 tok/s | 31.0 tok/s | 12.46 GB |
| 128K | 409 tok/s | 16.6 tok/s | 17.4 tok/s | 12.58 GB |
| 256K | 375 tok/s | 13.2 tok/s | 21.3 tok/s | 13.85 GB |

### Upstream Baseline (`2de6663`)

Upstream commit `2de6663dd2d704337b6eecae820d210734825814` runs the same `24 GB` checkpoint and `mtp_rtr2` with `24gb_mac`. At 16K, `lamq6` cuts peak unified memory by `7.16 GB` and decodes `25.54×` faster.

| Context | Runtime | Avg Prefill | Avg Decode | Peak RAM | Greedy Parity |
|---|---|---:|---:|---:|---|
| 4K | Upstream `2de6663` | 118.1 tok/s | 1.26 tok/s | 18.61 GB | Baseline |
| 4K | `lamq6` (`765acc4`) | 214.8 tok/s | 14.25 tok/s | 11.48 GB | Tie on list item |
| 16K | Upstream `2de6663` | 177.5 tok/s | 0.98 tok/s | 18.94 GB | Baseline |
| 16K | `lamq6` (`765acc4`) | 602.0 tok/s | 25.03 tok/s | 11.78 GB | Tie on token 2 |
