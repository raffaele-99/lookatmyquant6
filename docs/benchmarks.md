# Benchmarks

## Overview

This document records throughput, accuracy, and numerical parity measurements for `Qwen4-35B-A3B`. Checkpoint links and memory budgets live in [qwen4-35b-a3b.md](qwen4-35b-a3b.md).

## Test Environment (`lamq6` vs. Upstream [`42cd339`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/42cd33945fe88e9908b16f2dfe5f41d025f16cb0))

| Item | Value |
|---|---|
| Machine | Apple M6 Mac mini, 24 GB unified memory |
| GPU / Bandwidth | 19.07 GB Metal working set, 170 GB/s |
| OS | macOS 27.2.1 |
| Upstream | [`42cd33945fe88e9908b16f2dfe5f41d025f16cb0`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/42cd33945fe88e9908b16f2dfe5f41d025f16cb0) (`v0.7.0`) |
| Checkpoint | `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB` |
| Settings | Native MTP (`--draft-steps 3`), `--global-kv q8_0` |
| Model load | `18.5 s` (`14.71 GB` active, `15.24 GB` peak) |

## Apple M6 24 GB Throughput

| Test Case | Upstream | `lamq6` | Ratio |
|---|---:|---:|---:|
| Short math, MTP-3 (`temp=1.0`) | 36.86 tok/s | 64.36 tok/s | 1.75x |
| Short math, MTP-3 (greedy) | 37.65 tok/s | 66.75 tok/s | 1.77x |
| Short math, MTP-4 (`temp=1.0`) | 36.86 tok/s | 69.80 tok/s | 1.89x |
| Short math, plain (`--no-mtp`) | 25.04 tok/s | 31.12 tok/s | 1.24x |
| Short code, MTP-3 (`temp=1.0`) | 28.80 tok/s | 48.64 tok/s | 1.69x |
| Short code, MTP-3 (greedy) | 29.98 tok/s | 50.82 tok/s | 1.70x |
| Short code, plain (`--no-mtp`) | 24.99 tok/s | 31.02 tok/s | 1.24x |
| 2.5K uncached prefill | 126.2 tok/s | 549.2 tok/s | 4.35x |
| 2.5K decode (MTP-3) | 33.60 tok/s | 46.42 tok/s | 1.38x |
| 10.9K uncached prefill | 91.7 tok/s (114.3 s) | 546.8 tok/s (19.9 s) | 5.96x |
| 10.9K decode (MTP-3) | 13.21 tok/s | 50.57 tok/s | 3.83x |
| 71K–94K multi-turn session (`256K` cap) | — | 45.9–59.8 tok/s | Peak: 16.87 GB |

## Numerical Parity vs. Upstream

| Check | Result |
|---|---|
| 16-step greedy KL divergence | `0.000541 nats` |
| 16-step max logit difference | `2.248` (`0.148` mean) |
| 16-step top-1 agreement | `100.0%` (`16/16` exact greedy tokens) |
| Draft vocab pruning (`248K` vs. `131K` vs. `65K`) | `100%` exact greedy token match |

## Apple M6 Runtime Comparison

The [tests](architecture.md#qwen4-benchmarks) used a shared 24 GB Mac mini with an external NVMe drive.
The Mac ran macOS 27.2.1, Python 3.12.12 and MLX 0.32.5.

| Component | Revision |
|---|---|
| Baseline | `873d39cefd66bf34741d16d71d20eb9bf4e2a9c7` |
| Optimised runtime | `5862cf99bca48f1c4f01f34ba76acf7e922c836f` |
| Decode test | `ade85fb2c54b0ca58fde2d7374a02610fd6d0b2d` |
| Long prompt prefill | `b7e5a139bd989a1096478254ddc59424fa5f5964` |
| Layer test | `4e9da69a41cc7aaddd07ca8b48213776b0cfcf22` |
| 3.5+17.1 GB split | `74eb1fbbc840858eb35ba496d12994561431c2fc` |
| Native MTP | `7cf7f0d15112f5cad4490372b5d62bc2093420af` |
| 14 GB checkpoint | `e9b9b13b8bf83208ffbc55984cbcee34e92a5602` |

### 3.5+17.1 GB Split Checkpoint

Decode timing covers the last 64 tokens of each 65-token response after a nine-token warm-up.
MTP used three draft steps except for plain decode.
Sampling used temperature 1, top-p 0.95, top-k 20 and seed 17.
Output hashes matched across revisions for each case and router.
The `fast` router scored lower than `stock` in [upstream accuracy tests](#upstream-accuracy-and-baseline-speeds-v062-c705297).

Short prompts used `q8_0` KV with two trials per revision for `stock` and four for `fast`.

| Median rate (tok/s) | Prompt tokens | Stock baseline | Stock optimised | Fast baseline | Fast optimised |
|---|---:|---:|---:|---:|---:|
| Code, plain greedy decode | 46 | 5.61 | 11.42 | 7.67 | 11.20 |
| Code, greedy decode | 46 | 7.48 | 22.61 | 9.46 | 23.83 |
| Code, sampled decode | 46 | 7.30 | 20.56 | 10.96 | 24.05 |
| Maths, greedy decode | 48 | 8.32 | 24.86 | 13.64 | 29.42 |
| Catalogue, greedy decode | 256 | 10.45 | 26.49 | 12.95 | 33.23 |
| Catalogue, prefill | 256 | 34.08 | 226.25 | 57.89 | 321.50 |

#### Decode at 262,144 Tokens

Both revisions used `fast`, `q4_0` KV and the same 262,078-token prefix.
Each trial processed one final prompt token before generation.
The initial prefill took 996.59 seconds including the disk prompt cache write.
Peak MLX memory for trials with a restored prefix fell from 6.97 GB to 6.71 GB.

| Decode (tok/s) | Baseline median | Baseline range | Optimised median | Optimised range | Ratio |
|---|---:|---:|---:|---:|---:|
| Greedy | 6.44 | 5.42–6.92 | 12.30 | 10.82–20.17 | 1.91× |
| Sampled | 8.17 | 7.51–9.16 | 15.25 | 13.16–25.44 | 1.87× |

Each median covers six completed trials.
The comparison excludes two baseline runs interrupted by memory pressure.

### 14 GB Checkpoint, Layer 3

These median timings cover one layer with a synthetic `q8_0` KV cache.
All 15 input shapes produced identical outputs across revisions.
At 262,144 tokens, the optimised layer ran faster in 11 of 20 single-row pairs and every multi-row pair.

| End position | Rows | Baseline attention (µs) | Optimised attention (µs) | Baseline layer (µs) | Optimised layer (µs) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 4 | 705 | 693 | 1,671 | 1,661 |
| 16,384 | 4 | 832 | 820 | 1,835 | 1,717 |
| 32,768 | 4 | 960 | 924 | 2,576 | 2,514 |
| 131,072 | 4 | 1,022 | 881 | 1,988 | 1,828 |
| 262,144 | 1 | 842 | 835 | 1,258 | 1,251 |
| 262,144 | 4 | 1,298 | 1,032 | 2,251 | 1,951 |
| 262,144 | 8 | 1,966 | 1,362 | 3,510 | 2,773 |

## Upstream Accuracy and Baseline Speeds (`v0.6.2`, [`c705297`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/c7052976b2e339d11df8c60a36a0f61f44385819))

Suite: 1,419 completions at `xhigh` (`max_tokens=128,000`, `temp=1.0`, `top_p=0.95`, `top_k=20`).

| Tier | AIME 2025 | GPQA Diamond | LiveCodeBench v6 | 3-Task Mean | Upstream M5 Max (tok/s) |
|---|---:|---:|---:|---:|---:|
| Untouched BF16 | 96.67% | 87.37% | 71.81% | 85.28% | — |
| 18.6 GB | 95.33% | 86.70% | 72.95% | 85.00% | 44.1 |
| 14.0 GB | 95.33% | 87.88% | 72.00% | 85.07% | 31.7 |
| 11.8 GB | 95.33% | 86.03% | 69.14% | 83.50% | 43.5 |
| 5.3+17.5 GB split (`stock`) | 95.33% | 87.88% | 72.00% | 85.07% | 10.3 |
| 5.3+17.5 GB split (`fast`) | 92.67% | 86.53% | 68.76% | 82.65% | 12.8 |
| 3.5+17.1 GB split (`stock`) | 95.33% | 86.03% | 69.14% | 83.50% | 9.8 |
| 3.5+17.1 GB split (`fast`) | 85.00% | 70.20% | 60.76% | 71.99% | 13.2 |

Native 3-bit MTP drafter acceptance averages `3.054` tokens per verification step:
- Step 1: `84.6%`
- Step 2: `68.4%`
- Step 3: `52.4%`
