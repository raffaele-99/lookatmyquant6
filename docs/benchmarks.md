# Benchmarks

## Overview

These tests measure speed, accuracy, and peak unified memory on a 24 GB Apple M6 Mac mini.
Both models use the default `lamq6` settings for the specified commit.

- [Qwen4-35B-A3B](qwen4-35b-a3b.md) `11.8 GB` uses `de345c7aec74369cbbcc9b52bdfdd167f15b8196` (`DFlash2` column uses `11612f5b9fb98b572c7c571c5b20e032e1a46b7e`).
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) `3.5+17.1 GB` split uses `11612f5b9fb98b572c7c571c5b20e032e1a46b7e`.
- [Mistral 5 Nano](mistral5-nano.md) uses `7c0c07f5e2616a40fd39088db368072766526c2e`.
- [Muse Glimmer 1.5](muse-glimmer-1.5.md) uses `a5e770e` (`64K` and `128K` context rows use `7c78b5f`).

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

Every depth completes with zero swap-outs and physical process footprint at or below `7.72 GB`.

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Avg Decode (DFlash2) | Top-1 | Top-5 | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 1116 tok/s | 48.1 tok/s | 101.6 tok/s | 61.2 tok/s | 94.0% | 99.5% | 3.67 GB |
| 16K | 1114 tok/s | 47.0 tok/s | 104.7 tok/s | 71.4 tok/s | 95.0% | 99.8% | 3.87 GB |
| 32K | 1072 tok/s | 47.6 tok/s | 104.7 tok/s | 65.4 tok/s | 92.0% | 99.8% | 4.16 GB |
| 64K | 1103 tok/s | 46.5 tok/s | 97.3 tok/s | 62.2 tok/s | 91.8% | 99.8% | 4.54 GB |
| 128K | 1032 tok/s | 46.5 tok/s | 109.8 tok/s | 64.8 tok/s | 95.2% | 100.0% | 5.49 GB |
| 256K | 1025 tok/s | 45.6 tok/s | 102.1 tok/s | 59.4 tok/s | 92.5% | 100.0% | 7.25 GB |

At 256K, `11.8 GB` loads in `1.7 s` with `1.79 GB` base MLX memory.
Its MTP decode peak is `6.47 GB` unified memory and `7.72 GB` lifetime physical footprint.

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

Every depth completes with zero swap-outs and physical process footprint at or below `10.96 GB`.

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM | Peak Physical |
|---|---:|---:|---:|---:|---:|
| 4K | 211 tok/s | 18.3 tok/s | 53.4 tok/s | 8.46 GB | 9.28 GB |
| 16K | 948 tok/s | 28.1 tok/s | 60.3 tok/s | 9.10 GB | 10.11 GB |
| 32K | 1010 tok/s | 27.3 tok/s | 49.8 tok/s | 9.75 GB | 10.78 GB |
| 64K | 936 tok/s | 27.6 tok/s | 55.8 tok/s | 9.92 GB | 10.96 GB |
| 128K | 734 tok/s | 27.2 tok/s | 56.0 tok/s | 9.80 GB | 10.96 GB |
| 256K | 547 tok/s | 16.7 tok/s | 30.5 tok/s | 9.53 GB | 10.96 GB |

### Upstream Baseline (`2de6663`)

Upstream commit `2de6663dd2d704337b6eecae820d210734825814` runs the same `24 GB` checkpoint and `mtp_rtr2` with `24gb_mac`.
At 16K, `lamq6` cuts peak unified memory by `9.84 GB`.
It decodes `61.54×` faster with MTP and prefills `5.34×` faster.

| Context | Runtime | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---|---:|---:|---:|---:|
| 4K | Upstream `2de6663` | 118.1 tok/s | 1.26 tok/s | — | 18.61 GB |
| 4K | `lamq6` (`7c0c07f`) | 210.6 tok/s | 18.29 tok/s | 53.35 tok/s | 8.46 GB |
| 16K | Upstream `2de6663` | 177.5 tok/s | 0.98 tok/s | — | 18.94 GB |
| 16K | `lamq6` (`7c0c07f`) | 948.4 tok/s | 28.14 tok/s | 60.31 tok/s | 9.10 GB |

## Muse Glimmer 1.5 (`14 GiB` Custom STQ+BF12 Pack)

These runs measure a custom 14 GiB `STQ+BF12` pack with a 3-bit `STQ` DFlash-2 drafter.
Default settings enable Stage-2 GPU+ANE prefill, `q4_0` global KV, and hybrid QSA (`--global-sparse-k 8192`) above 16K.

### Context Ladder (`4K` to `256K`)

Every depth completes with 100% buried constraint recall and `0.0 MB` swap growth.
At 256K, disk prompt cache reload reaches `0.47 s` TTFT and `45.2 tok/s` at `12.16 GiB` peak MLX RAM.

| Context | Commit | Prefill (GPU+ANE) | Decode (DFlash-2) | Cycle | Peak MLX RAM | Peak Physical | Swap Delta |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | `a5e770e` | 721.1 tok/s | 64.5 tok/s | 90.1 ms | 11.29 GiB | 3.05 GiB | 0.0 MB |
| 16K | `a5e770e` | 714.9 tok/s | 57.2 tok/s | 92.2 ms | 11.34 GiB | 3.11 GiB | 0.0 MB |
| 64K | `7c78b5f` | 656.3 tok/s | 44.3 tok/s | 106.9 ms | 11.52 GiB | 3.09 GiB | 0.0 MB |
| 128K | `7c78b5f` | 612.4 tok/s | 43.7 tok/s | 105.4 ms | 11.78 GiB | 3.39 GiB | 0.0 MB |
| 256K | `a5e770e` | 654.1 tok/s | 48.5 tok/s | 98.6 ms | 12.28 GiB | 4.06 GiB | 0.0 MB |

At 16K, GPU-only prefill (`--ane-prefill off`) measures `523.5 tok/s` versus `714.9 tok/s` with GPU+ANE (`1.37×`).

### Systems Coding (`1,536` Tokens, `a5e770e`)

Casual single-sentence coding prompts run for 1,536 tokens across C11, Rust, and Swift 6 with `0.0 MB` swap growth.

| Prompt | Serial (`temp=0`) | DFlash-2 (`temp=0`) | Speedup | DFlash-2 (`temp=0.6`) | Peak MLX RAM |
|---|---:|---:|---:|---:|---:|
| C11 | 14.4 tok/s | 70.7 tok/s | 4.93× | 57.2 tok/s | 11.00 GiB |
| Rust | 14.2 tok/s | 62.3 tok/s | 4.38× | 55.8 tok/s | 11.08 GiB |
| Swift 6 | 14.2 tok/s | 48.6 tok/s | 3.43× | 52.0 tok/s | 11.08 GiB |
