# Benchmarks

## Overview

This document records numerical parity and upstream accuracy measurements for `Qwen4-35B-A3B`. Checkpoint links and memory budgets live in [qwen4-35b-a3b.md](qwen4-35b-a3b.md).

Synthetic short-prompt throughput tables are excluded from this repository. Measure real-world speed with an extended one-shot agent run that reads a real file and completes all objectives in it.

## Numerical Parity vs. Upstream

Measured against upstream [`42cd339`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/42cd33945fe88e9908b16f2dfe5f41d025f16cb0) (`v0.7.0`) on `Qwen4-35B-A3B-LookAtMyQuant-14.0GB`.

| Check | Result |
|---|---|
| 16-step greedy KL divergence | `0.000541 nats` |
| 16-step max logit difference | `2.248` (`0.148` mean) |
| 16-step top-1 agreement | `100.0%` (`16/16` exact greedy tokens) |
| Draft vocab pruning (`248K` vs. `131K` vs. `65K`) | `100%` exact greedy token match |

## BF16 Numerical Parity

### Whole-RAM `11.8 GB` (`main` `d77f4b2` vs. `a8e0d7c`)

Paired evaluation compares local logits against Alibaba Cloud BF16 over 200 tokens per depth. Bit-matched `Q6` dense repacking lowers KL divergence at every depth.

| Context | `main` MC KL | `a8e0d7c` MC KL | KL Delta | `main` Top-1 | `a8e0d7c` Top-1 | Top-5 | Peak Metal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K (4,055 tok) | 0.1279 nats | 0.1222 nats | -4.5% | 92.0% | 91.5% | 99.5% | 13.41 GB |
| 16K (16,054 tok) | 0.1426 nats | 0.1291 nats | -9.5% | 87.5% | 85.5% | 99.5% | 13.38 GB |
| 32K (32,054 tok) | 0.0473 nats | 0.0326 nats | -31.0% | 96.0% | 97.0% | 100.0% | 13.52 GB |

### Low-RAM Split `3.5+17.1 GB` (`8a0880e` vs. `c864b31`, `router=stock`)

Paired evaluation compares local logits against Alibaba Cloud BF16 over 200 tokens per depth. FP32 MPP prefill accumulation lowers KL divergence by 9.7% to 29.2% relative to `8a0880e`.

| Context | `8a0880e` MC KL | `c864b31` MC KL | `8a0880e` Top-1 | `c864b31` Top-1 | Top-5 | Agree |
|---|---:|---:|---:|---:|---:|---:|
| 4K (4,055 tok) | 0.1401 nats | 0.1250 nats | 91.0% | 92.5% | 99.5% | 98.5% |
| 16K (16,054 tok) | 0.1385 nats | 0.1250 nats | 86.0% | 87.5% | 99.5% | 93.5% |
| 32K (32,054 tok) | 0.0667 nats | 0.0473 nats | 96.5% | 96.0% | 100.0% | 99.5% |

## Upstream Accuracy (`v0.6.2`, [`c705297`](https://github.com/ShinMegamiBoson/lookatmyquant/commit/c7052976b2e339d11df8c60a36a0f61f44385819))

Suite: 1,419 completions at `xhigh` (`max_tokens=128,000`, `temp=1.0`, `top_p=0.95`, `top_k=20`).

| Tier | AIME 2025 | GPQA Diamond | LiveCodeBench v6 | 3-Task Mean |
|---|---:|---:|---:|---:|
| Untouched BF16 | 96.67% | 87.37% | 71.81% | 85.28% |
| 18.6 GB | 95.33% | 86.70% | 72.95% | 85.00% |
| 14.0 GB | 95.33% | 87.88% | 72.00% | 85.07% |
| 11.8 GB | 95.33% | 86.03% | 69.14% | 83.50% |
| 5.3+17.5 GB split (`stock`) | 95.33% | 87.88% | 72.00% | 85.07% |
| 5.3+17.5 GB split (`fast`) | 92.67% | 86.53% | 68.76% | 82.65% |
| 3.5+17.1 GB split (`stock`) | 95.33% | 86.03% | 69.14% | 83.50% |
| 3.5+17.1 GB split (`fast`) | 85.00% | 70.20% | 60.76% | 71.99% |
