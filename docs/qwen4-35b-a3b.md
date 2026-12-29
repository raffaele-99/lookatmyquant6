# Qwen4-35B-A3B

## Overview

Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

| Specification | Value |
|---|---|
| Parameters | 35B total, 3B active |
| BF16 transformer weights | 69.06 GB |
| BF16 input embedding | 1.02 GB |
| BF16 Layer-1 n-gram table | 40.96 GB (160M rows) |
| Total BF16 size | 111.04 GB |
| Recurrent layers | 30 Gated DeltaNet (GDN) layers |
| Full-attention layers | 10 Qwen Sparse Attention (QSA) layers (2 KV heads, head dim 256) |
| MTP layer | 1 attention layer (`q8_0` KV default) |

For throughput and accuracy measurements, see [Benchmarks](benchmarks.md).

## Checkpoints

Each tier ships in two storage editions with the same runtime memory usage.

- **Compact (default):** Bundles a 6.88 GB compressed n-gram table streamed via `mmap`.
- **FullTable:** Uses the shared 40.96 GB BF16 n-gram table ([`Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16)). Enable with a `-FullTable` repo or `--full-table`. Lowers held-out PopQA and SimpleQA factual KL by 5.6% to 27.1%.

| Checkpoint | Peak Memory (GB) | Compact Disk (GB) | FullTable Disk (GB) | Format |
|---|---:|---:|---:|---|
| [18.6 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB) / [FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB-FullTable) | 18.57 | 26.49 | 60.57 | `qwen4-packed-1` |
| [14.0 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB) / [FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB-FullTable) | 14.02 | 21.94 | 56.03 | `qwen4-packed-1` |
| [11.8 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB) / [FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB-FullTable) | 11.85 | 19.77 | 53.86 | `qwen4-packed-1` |
| [5.3+17.5 GB split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB) / [FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-51.6GB-FullTable) | 5.30 | 22.09 | 56.18 | `qwen4-packed-1-split` |
| [3.5+17.1 GB split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB) / [FullTable](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-51.2GB-FullTable) | 3.50 | 19.93 | 54.01 | `qwen4-packed-1-split` |

## Companion Packages and Split Mode

### Disk-Streaming Splits (`qwen4-packed-1-split`)

Split checkpoints keep dense layers, the output head, and hot routed experts in memory.

- `5.3 GB` split: 1,956 hot experts in 4.59 GB memory.
- `3.5 GB` split: 644 hot experts in 2.79 GB memory.

Use the [model and memory options](cli.md#model-and-memory) to configure routing and GPU cache size.
See [Split-MoE and N-Gram Table Streaming](architecture.md#split-moe-and-n-gram-table-streaming) for cold expert reads.

### Native MTP Drafter

Repository: [`Qwen4-35B-A3B-LookAtMyQuant-mtp`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp) (373.6 MB, 3-bit `rtr3`).

The runtime loads MTP automatically on whole checkpoints and GPU-cached splits.
See [Speculative Decoding](cli.md#speculative-decoding) for drafter options.
See [Architecture](architecture.md#speculative-prompt-lookup-dinkelbach-mtp-and-resident-tree-verification) for adaptive draft depth.

### DFlash2 Drafter

Repository: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (5-layer parallel block-diffusion drafter).

Use `--dflash2` or `--drafter dflash2` to select the [parallel drafter](architecture.md#dflash2-parallel-block-diffusion-drafting).
Its 2,048-token sliding-window KV cache uses at most 10.6 MB at 256K.

### Vision Encoder

Repository: [`Qwen4-35B-A3B-LookAtMyQuant-vision`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision).

The first [image request](cli.md#vision) downloads the selected encoder.

| Tier | Size (MB) |
|---|---:|
| `2.5bpw` | 139.6 |
| `4.0bpw` | 223.3 |
| `5.5bpw` | 307.0 |
| `bf16` | 893.1 |

### Swift-Qwen4 BF16 Attention Overlay

Pass `--swift` on any whole checkpoint (`18.6GB`, `14.0GB`, or `11.8GB`) to apply BF16 attention projections from [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B). Split checkpoints do not support Swift.

- Downloads 2.56 GB of BF16 tensors once into `<HF_HOME>/lamq6-overlays/` and symlinks base files.
- Packs dense BF16 projections with lossless `BF12-Exact` encoding to save 640 MB of unified memory.
- Switching whole tiers reuses cached BF16 overlay weights offline.

| Whole Checkpoint | Stock RAM (GB) | Swift RAM (GB) | Swift Compact Disk (GB) |
|---|---:|---:|---:|
| `18.6 GB` | 18.57 | 19.85 | 29.05 |
| `14.0 GB` | 14.02 | 15.50 | 24.50 |
| `11.8 GB` | 11.85 | 13.38 | 22.33 |

```sh
lamq6 serve shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB --swift
```

## Memory Requirements

The `14.0GB` checkpoint with native MTP uses the following base memory.

- Streamed embeddings (`LAMQ_QWEN4_GPU_EMBED=0`): ~14.70 GB.
- GPU-resident embeddings (`LAMQ_QWEN4_GPU_EMBED=1`): ~15.72 GB.

See [Hardware-Aware Defaults](cli.md#hardware-aware-defaults) for automatic selection by Mac RAM.

The table gives approximate KV cache sizes by context length.

| Context Length | `--global-kv q8_0` (Default) | `SympQ-E8` Live KV (`auto`) | `--global-kv q4_0` |
|---|---:|---:|---:|
| 32,768 (32K) | 0.45 GB | 0.25 GB | 0.29 GB |
| 65,536 (64K) | 0.91 GB | 0.50 GB | 0.59 GB |
| 131,072 (128K) | 1.82 GB | 0.99 GB | 1.19 GB |
| 262,144 (256K) | 3.78 GB | 2.05 GB | 2.45 GB |

`SympQ-E8` live KV (`~1.84x` vs `q8_0`) activates automatically when pending KV exceeds 88% of the Metal working set. Override with `LAMQ_QWEN4_LIVE_KV=e8|off`.

A 24 GB Mac has a 19.07 GB default Metal working set.
On whole checkpoints, clean `mmap` maps immutable MoE expert slabs directly from the packed safetensors files.
At 256K, the `11.8 GB` checkpoint peaks at 7.25 GB unified memory and 7.72 GB physical footprint with native MTP.
The same checkpoint peaks at 1.79 GB base active memory at load time.
The `14.0 GB` checkpoint activates `SympQ-E8` automatically when needed to fit 256K with native MTP.
The `3.5+17.1 GB` split reaches 256K with native MTP and a 4 GB GPU expert cache.
Its peak is 11.85 GB.

For CLI flags and server setup, see [CLI Reference](cli.md) and [HTTP Server](server.md).
