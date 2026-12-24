# Benchmarks

## Overview

These tests measure speed, accuracy, and peak unified memory on a 24 GB Apple M6 Mac mini.
Both models use the default `lamq6` settings for the specified commit.

- [Qwen4-35B-A3B](qwen4-35b-a3b.md) uses `860b11b8826ad1c71ecebc32a9ec50a1f326dbf3`.
- [Mistral 5 Nano](mistral5-nano.md) uses `fc615565f42e42e4ffbfeb12b8a6905889c3c329`.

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
| 4K | 846 tok/s | 39.1 tok/s | 65.6 tok/s | 78.3 tok/s | 94.0% | 100.0% | 13.17 GB |
| 16K | 772 tok/s | 39.2 tok/s | 66.0 tok/s | 67.6 tok/s | 94.5% | 99.8% | 13.38 GB |
| 32K | 756 tok/s | 38.0 tok/s | 71.6 tok/s | 62.9 tok/s | 91.5% | 100.0% | 13.60 GB |
| 64K | 732 tok/s | 37.2 tok/s | 61.5 tok/s | 57.9 tok/s | 93.2% | 100.0% | 14.04 GB |
| 128K | 693 tok/s | 36.8 tok/s | 63.5 tok/s | 53.3 tok/s | 94.5% | 100.0% | 14.91 GB |
| 256K | 614 tok/s | 34.7 tok/s | 50.8 tok/s | 48.3 tok/s | 91.8% | 100.0% | 16.66 GB |

### `3.5+17.1 GB` Split

| Context | Avg Prefill | Avg Decode | Avg Decode (MTP) | Peak RAM |
|---|---:|---:|---:|---:|
| 4K | 332 tok/s | 20.1 tok/s | 44.2 tok/s | 8.11 GB |
| 16K | 433 tok/s | 9.8 tok/s | 26.4 tok/s | 8.41 GB |
| 32K | 448 tok/s | 19.5 tok/s | 29.1 tok/s | 8.75 GB |
| 64K | 420 tok/s | 13.0 tok/s | 23.1 tok/s | 9.05 GB |
| 128K | 457 tok/s | 9.7 tok/s | 28.1 tok/s | 9.98 GB |
| 256K | 374 tok/s | 7.0 tok/s | 17.6 tok/s | 11.85 GB |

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
| 4K | 197 tok/s | 14.3 tok/s | 23.1 tok/s | 11.33 GB |
| 16K | 339 tok/s | 23.9 tok/s | 26.3 tok/s | 11.58 GB |
| 32K | 359 tok/s | 24.6 tok/s | 28.1 tok/s | 11.84 GB |
| 64K | 332 tok/s | 25.7 tok/s | 27.4 tok/s | 12.31 GB |
| 128K | 283 tok/s | 13.3 tok/s | 17.2 tok/s | 12.16 GB |
| 256K | 253 tok/s | 14.4 tok/s | 19.3 tok/s | 13.22 GB |

### Upstream Baseline (`2de6663`)

Upstream commit `2de6663dd2d704337b6eecae820d210734825814` runs the same `24 GB` checkpoint and `mtp_rtr2` with `24gb_mac`. At 16K, `lamq6` matches `24/24` upstream greedy tokens while cutting peak unified memory by `7.36 GB`.

| Context | Runtime | Avg Prefill | Avg Decode | Peak RAM | Greedy Parity |
|---|---|---:|---:|---:|---|
| 4K | Upstream `2de6663` | 118.1 tok/s | 1.26 tok/s | 18.61 GB | Baseline |
| 4K | `lamq6` (`fc61556`) | 196.8 tok/s | 14.32 tok/s | 11.33 GB | Tie on list item |
| 16K | Upstream `2de6663` | 177.5 tok/s | 0.98 tok/s | 18.94 GB | Baseline |
| 16K | `lamq6` (`fc61556`) | 338.5 tok/s | 23.90 tok/s | 11.58 GB | 24/24 (100%) |

## Native Metal 4 Decode

These A/B runs compare native Metal 4 decode against MLX on a 24 GB Apple M6 Mac mini.
Sampled Qwen4 runs use `temp=0.7`, `top_p=0.95`, and `top_k=20` across 64 generated tokens with zero swap delta.

### Qwen4 `11.8 GB`

Commit `2cd190c209ca52227179f5974670ab751aaae158` adds `Cert4p1` `lm_head` pruning and fused single-command-buffer GPU sampling.

| Mode | MLX | Native Metal 4 | Speedup | Parity |
|---|---:|---:|---:|---|
| Plain greedy | 35.09 tok/s | 44.59 tok/s | 1.27x | 64/64 |
| Plain sampled | 35.10 tok/s | 43.73 tok/s | 1.25x | Exact |
| MTP greedy | 48.17 tok/s | 57.33 tok/s | 1.19x | Exact |
| MTP sampled | 39.04 tok/s | 53.47 tok/s | 1.37x | Exact |
| `DFlash2` greedy | 61.21 tok/s | 71.58 tok/s | 1.17x | 64/64 |
| `DFlash2` sampled | 51.59 tok/s | 62.40 tok/s | 1.21x | 64/64 |

### Qwen4 `3.5-17.1 GB` Split

Commit `c9ba5a4e5f6f063f50899e4f06e379bb829f4a22` adds the native Metal 4 split decode engine.

| Mode | MLX | Native Metal 4 | Speedup | Peak MLX RAM |
|---|---:|---:|---:|---:|
| Plain greedy | 20.87 tok/s | 30.00 tok/s | 1.44x | 2.76 GB |
| Plain sampled | 21.12 tok/s | 30.39 tok/s | 1.44x | 2.76 GB |
| Plain greedy (`4096 MiB` GPU LRU) | — | 34.52 tok/s | — | 7.01 GB |
| MTP greedy | 33.34 tok/s | 35.82 tok/s | 1.07x | 3.16 GB |
| MTP sampled | 25.33 tok/s | 37.82 tok/s | 1.49x | 3.16 GB |
| `DFlash2` greedy | 30.38 tok/s | 47.66 tok/s | 1.57x | 3.09 GB |
| `DFlash2` sampled | 31.97 tok/s | 45.64 tok/s | 1.43x | 3.09 GB |

### Mistral 5 Nano `24 GB` (`12gb` Preset)

Commit `d3a1589743372ce345fdc4172ad5fe8d3b6f21f6` enables concurrent Metal 4 encoding, GPU sampling, and offset-sorted expert reads.
Warm arena runs measure `mtp_rtr2` at `33.37 tok/s` greedy and `30.21 tok/s` sampled.

| Target Batch | MLX | Native Metal 4 | Speedup |
|---|---:|---:|---:|
| `T=1` | 33.84 ms | 32.39 ms | 1.05x |
| `T=4` | 53.88 ms | 49.43 ms | 1.09x |
| `T=5` | 64.10 ms | 59.33 ms | 1.08x |
| `T=6` | 76.37 ms | 66.49 ms | 1.15x |

### Sparse Long-Context Decode

Commit `3a69d2c94fff3dcdab7247e02259186d5dbd5756` measures native Metal 4 sparse attention decode above 2K tokens.

| Model | Mode | MLX | Native Metal 4 | Speedup | Parity |
|---|---|---:|---:|---:|---|
| Qwen4 `11.8 GB` | 32K Sparse `T=1` | 31.8 tok/s | 40.4 tok/s | 1.27x | Exact |
| Qwen4 `11.8 GB` | 32K Sparse `T=8` | 69.34 ms | 59.88 ms | 1.16x | Exact |
| Mistral 5 Nano `24 GB` | Sparse `>2K` (`T=6`, hit) | 82.77 ms | 69.81 ms | 1.19x | Exact |
| Mistral 5 Nano `24 GB` | Sparse `>2K` (`T=8`, hit) | 100.77 ms | 86.82 ms | 1.16x | Exact |

## Native Metal 4 Prefill

Commit `836c2f012fbd769e814c1baa65038e133a535e46` adds Metal 4 Neural Accelerator prefill kernels for Qwen4 and Mistral 5 Nano.
These A/B runs compare the updated prefill path against commit `c9ba5a4e5f6f063f50899e4f06e379bb829f4a22` with zero swap delta.

| Model | Prompt | Mode | Baseline | NAX Prefill | Speedup | Parity |
|---|---:|---|---:|---:|---:|---|
| Qwen4 `11.8 GB` | 512 | Resident | 859.1 tok/s | 951.9 tok/s | 1.11x | 16/16 |
| Qwen4 `11.8 GB` | 2048 | Resident | 1021.3 tok/s | 1087.6 tok/s | 1.06x | Exact |
| Qwen4 `3.5-17.1 GB` | 512 | Warm split | 511.6 tok/s | 637.2 tok/s | 1.25x | Exact |
| Qwen4 `3.5-17.1 GB` | 2048 | Warm split | 735.4 tok/s | 808.8 tok/s | 1.10x | Exact |
| Mistral 5 Nano `24 GB` | 512 | `12gb` warm | 330.0 tok/s | 562.2 tok/s | 1.70x | Exact |
| Mistral 5 Nano `24 GB` | 512 | `12gb` stream | 197.6 tok/s | 246.3 tok/s | 1.25x | Exact |
| Mistral 5 Nano `24 GB` | 2048 | `12gb` stream | 358.3 tok/s | 441.0 tok/s | 1.23x | Exact |
