# Mistral 5 Nano (NemoChonk-Nano-95B-A7B)

## Overview

Base model: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

| Specification | Value |
|---|---|
| Parameters | 95.2B total, 6.7B active |
| Native weights on disk | 58.1 GB |
| BF16 input embedding | 1.61 GB (streamed from disk) |
| Hidden dimension | 3,072 (3 wide-residual streams) |
| Vocabulary size | 262,144 (Tekken v15) |
| Recurrent layers | 32 Gated Delta Product (GDP) layers |
| Sparse-attention layers | 8 DeepSeek Sparse Attention (DSA) layers (1 KV head, head dim 256, FP8 KV) |
| MoE layers | 28 Shortcut MoE layers (512 experts, top-10, latent dim 768, hidden 4,096) |
| Dense FFN layers | 4 clamped squared-ReLU layers |
| Native MTP layer | 1 DSA + Shortcut MoE layer (`depth = 3`) |

## Checkpoints

Three published builds run on Apple Silicon MLX via resident memory or SSD expert streaming:

- **24 GB (mixed per-expert rate):** Allocates per-expert trellis rates down to 1.75 bits across all 14,336 experts. Pairs them with a 3.23 GB spine. Active reads drop from 4.69 GB to 3.66 GB per token.
- **32 GB (layer-wise rate):** Allocates one trellis rate per MoE layer. Improves closed-book factual recall over the 24 GB build.
- **38 GB (layer-wise rate):** Matches untouched MXFP4 factual recall on 48 GB and larger Macs.

| Checkpoint | Resident RAM (GB) | Disk Size (GB) | `24gb_mac` Peak RAM (GB) | Format |
|---|---:|---:|---:|---|
| [38 GB](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB) | 38.4 | 40.0 | 10.8 | `mistral5-nano-lamq-v1` |
| [32 GB](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB) | 32.5 | 34.1 | 10.8 | `mistral5-nano-lamq-v1` |
| [24 GB](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB) | 24.0 | 25.7 | 10.8 | `mistral5-nano-lamq-mixed-v1` |

## Streaming Presets and Companion Packages

### Shortcut-MoE SSD Streaming

Shortcut MoE runs expert routing before each GDP or DSA mixer. Cold experts stream from SSD into one Metal slab while attention runs on GPU. A C11 arena ring (`FastArenaRing`) manages an 8-worker priority `pread` pool and Lagrange KKT per-layer quotas.

Streamed decode reads reuse a bounded macOS page cache layer without raising process memory footprint. An online bilinear router predictor prefetches cold experts one MoE layer ahead across all 28 layers. Output tokens remain bit-identical across every memory preset.

Select a residency preset with `--preset` or override the expert cache budget in decimal GB with `--cache-gb`:

| Preset | Expert Cache Budget | Target Mac Memory |
|---|---|---|
| `auto` (default) | Selected from Mac RAM | All Macs |
| `all` | Full model resident | 36 GB or more |
| `24gb_mac` | 7.0 GB cap | 24 GB |
| `16gb` | 9.5 GB | 16 GB |
| `12gb` | 6.5 GB | 12 GB or less |

### Native MTP Drafter

Repository: [`Mistral-5-Nano-LookAtMyQuant-mtp`](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-mtp).

- `mtp_rtr2` (default): 0.88 GB compressed 2-bit trellis drafter.
- `mtp_stock`: 1.80 GB native MXFP4 drafter.
- Auto-loads when available. Pass `--no-mtp` to disable or `--mtp-variant mtp_stock` to switch variants.
- `lamq6` pins `mtp_rtr2` on GPU when the expert slab budget reaches 6 GB or more.
- `lamq6` scores a 65,536-row Tekken shortlist and caches 16,384 hot BF16 embeddings (`96 MiB`) on 24 GB Macs.
- Online Dinkelbach stopping adapts draft depth from 1 to 7 steps per cycle.

### Pixtral Vision Encoder

Repository: [`Mistral-5-Nano-LookAtMyQuant-vision`](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-vision).

Pass `--image PATH` to encode images on demand. Select precision with `--vision` and residency with `--vision-mode offload|stream|resident`.

| Tier | Size (GB) |
|---|---:|
| `2.5bpw` | 0.52 |
| `4.0bpw` | 0.83 |
| `5.5bpw` | 1.15 |
| `bf16` | 3.34 |

## Memory Requirements

Each DSA layer uses one FP8 KV head (`head_dim = 256`). Approximate KV and FP8 indexer memory across all 8 target layers plus 1 MTP layer:

| Context Length | Uncompressed FP8 | Bit-Exact Live (`exact`) | Lattice Live (`e8`) |
|---|---:|---:|---:|
| 32,768 (32K) | 0.24 GB | — | — |
| 65,536 (64K) | 0.43 GB | — | — |
| 131,072 (128K) | 0.81 GB | 0.65 GB | 0.47 GB |
| 262,144 (256K) | 1.58 GB | ~1.12 GB | 0.89 GB |
| 524,288 (512K) | 3.04 GB | ~2.16 GB | ~1.68 GB |

On a 24 GB Mac, `24gb_mac` caps the expert slab at `7.0 GB`. Chunked-slab pebbled prefill runs `16,384`-token windows with `0.67 GB` transient memory. Peak unified memory stays near `12.7 GB` at 128K and `13.6 GB` during 256K decode (`14.3 GB` during 256K prefill).

Live KV compression (`LAMQ_M5_LIVE_KV_COMPRESS=auto`) stays off below 128K tokens. On 24 GB Macs, `auto` enables bit-exact `exact` compression at 128K tokens and `e8_tight` at 384K tokens. Raw FP8 indexer keys stay active through 256K so compressed `live_kv` runs a zero-sync GPU LRU attention path. Set `LAMQ_M5_LIVE_KV_COMPRESS=e8` to minimise unified memory at 128K to 256K context.

The disk prompt cache serialises compressed `live_kv` stores alongside raw tail caches. Reloading a cached `e8` prompt from an external NVMe SSD takes `0.5 s` at 128K and `1.0 s` at 256K.

```sh
lamq6 serve shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB \
    --prompt-cache-dir /path/to/prompt-cache
```

For CLI flags, benchmarks, and server setup, see [CLI Reference](cli.md), [Benchmarks](benchmarks.md), and [HTTP Server](server.md).
