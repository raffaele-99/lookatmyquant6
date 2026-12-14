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

## Low-RAM Split Throughput (`3.5+17.1 GB`, `main` `8a0880e` vs. `codex` `c864b31`)

Measured on Apple M6 24 GB with `Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB`, `--router-mode stock`, and `--global-kv q8_0`. Base active Metal memory stays at `3.29 GB`.

| Test Case | `main` (`8a0880e`) | `codex` (`c864b31`) | Ratio | Peak Metal |
|---|---:|---:|---:|---:|
| 4K prefill (4,053 tok) | 286.5 tok/s (14.15 s) | 464.2 tok/s (8.73 s) | 1.62x | 4.22 GB |
| 16K prefill (16,047 tok) | 274.1 tok/s (58.54 s) | 543.1 tok/s (29.55 s) | 1.98x | 4.27 GB |
| 32K prefill (+16K segment) | 210.9 tok/s (76.05 s) | 473.4 tok/s (33.88 s) | 2.24x | 5.04 GB |
| 4K plain decode (`--no-mtp`) | 15.41 tok/s | 20.63 tok/s | 1.34x | 4.10 GB |
| 4K MTP-3 greedy (1,100 tok) | 29.77 tok/s | 31.74 tok/s | 1.07x | 4.11 GB |
| 4K MTP-3 greedy TTFT | 14.26 s | 6.73 s | 2.12x | 4.11 GB |
| Default host cold cache | 256 MiB | 0 MiB | -256 MiB | 3.29 GB active |

## Low-RAM Split BF16 Parity (`3.5+17.1 GB`, `router=stock`)

Paired evaluation compares `main` (`8a0880e`) and `codex` (`c864b31`) against Alibaba Cloud BF16 over 200 tokens per depth. FP32 MPP prefill accumulation lowers KL divergence by 9.7% to 29.2% relative to `main`.

| Context | `main` MC KL | `codex` MC KL | `main` Top-1 | `codex` Top-1 | Top-5 | `main`/`codex` Agree |
|---|---:|---:|---:|---:|---:|---:|
| 4K (4,055 tok) | 0.1401 nats | 0.1250 nats | 91.0% | 92.5% | 99.5% | 98.5% |
| 16K (16,054 tok) | 0.1385 nats | 0.1250 nats | 86.0% | 87.5% | 99.5% | 93.5% |
| 32K (32,054 tok) | 0.0667 nats | 0.0473 nats | 96.5% | 96.0% | 100.0% | 99.5% |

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
