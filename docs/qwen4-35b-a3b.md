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
| MTP layer | 1 `bf16` attention layer |

For throughput and accuracy measurements, see [Benchmarks](benchmarks.md).

## Checkpoints

Each tier ships in two storage editions with the same runtime memory usage:

- **Compact (default):** Bundles a 6.88 GB compressed n-gram table streamed via `os.pread`.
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
The [cold expert cache](architecture.md#split-checkpoints) uses up to 256 MiB by default.
The KV cache and temporary buffers need additional unified memory.

- `5.3 GB` split: 1,956 hot experts in 4.59 GB memory.
- `3.5 GB` split: 644 hot experts in 2.79 GB memory.

Select routing behaviour with `--router-mode stock|balanced|fast`.

### Native MTP Drafter

Repository: [`Qwen4-35B-A3B-LookAtMyQuant-mtp`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp) (373.6 MB, 3-bit `rtr3`).

- Loads automatically on whole checkpoints.
- Pass `--no-mtp` to disable.
- Pass `--mtp` to enable on disk-streaming splits.
- See [speculative decoding](cli.md#speculative-decoding) for automatic and fixed draft lengths.

### Vision Encoder

Repository: [`Qwen4-35B-A3B-LookAtMyQuant-vision`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision).

The vision encoder downloads on demand when `--image` is passed. Select a tier with `--vision` and residency with `--vision-mode auto|offload|stream|resident|cpu`.

| Tier | Size (MB) |
|---|---:|
| `2.5bpw` | 139.6 |
| `4.0bpw` | 223.3 |
| `5.5bpw` | 307.0 |
| `bf16` | 893.1 |

### Swift-Qwen4 BF16 Attention Overlay

This local hybrid combines the `14.0GB` checkpoint with BF16 attention projections from [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B).
Routed experts, hyper-connections, and output weights remain quantised, so outputs differ from full BF16 Swift.

- Symlinks immutable files from the original cached `14.0GB` model and writes 2.56 GB of BF16 tensors.
- Keep the original cached `14.0GB` checkpoint in place while using the overlay.
- Downloads only 130 attention projections via pinned commits and verified HTTP byte ranges.
- Preserves exact BF16 attention weights, automatic native MTP, streamed tables, and a separate disk prompt cache key.
- Pass `--base` for a non-cache base path, `--swift` for offline shards, or `--verify-only` for SHA-256 verification.

```sh
python -m runtime_mlx.qwen4.swift_overlay -o /path/to/swift-qwen4-overlay
lamq6 generate /path/to/swift-qwen4-overlay -p "Solve 3x + 4y = 31 and 5x - 2y = 17." --stats
```

## Memory Requirements

Base active memory for `14.0GB` with native MTP loaded:

- Streamed embeddings (`LAMQ_QWEN4_GPU_EMBED=0`): ~14.70 GB.
- GPU-resident embeddings (`LAMQ_QWEN4_GPU_EMBED=1`): ~15.72 GB.

See [Hardware-Aware Defaults](cli.md#hardware-aware-defaults) for automatic selection by Mac RAM.

Approximate KV cache size by context length:

| Context Length | `--global-kv q8_0` (Default) | `--global-kv q4_0` |
|---|---:|---:|
| 32,768 (32K) | 0.45 GB | 0.29 GB |
| 65,536 (64K) | 0.91 GB | 0.59 GB |
| 131,072 (128K) | 1.82 GB | 1.19 GB |
| 262,144 (256K) | 3.78 GB | 2.45 GB |

A 24 GB Mac has a 19.07 GB default Metal working set. Base memory (`14.70 GB`) plus 256K `q8_0` KV (`3.78 GB`) fits inside unified memory without swap.

For CLI flags and server setup, see [CLI Reference](cli.md) and [HTTP Server](server.md).
