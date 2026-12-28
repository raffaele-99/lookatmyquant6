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

Three published builds run on Apple Silicon MLX with resident weights or SSD expert streaming.

- **24 GB (mixed per-expert rate):** Allocates per-expert trellis rates down to 1.75 bits across all 14,336 experts. Pairs them with a 3.23 GB spine. Active reads drop from 4.69 GB to 3.66 GB per token.
- **32 GB (layer-wise rate):** Allocates one trellis rate per MoE layer. Improves closed-book factual recall over the 24 GB build.
- **38 GB (layer-wise rate):** Matches untouched MXFP4 factual recall on 48 GB and larger Macs.

| Checkpoint | Resident RAM (GB) | Disk Size (GB) | `24gb_mac` Peak RAM (GB) | Format |
|---|---:|---:|---:|---|
| [38 GB](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB) | 38.4 | 40.0 | 9.9 | `mistral5-nano-lamq-v1` |
| [32 GB](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB) | 32.5 | 34.1 | 9.9 | `mistral5-nano-lamq-v1` |
| [24 GB](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB) | 24.0 | 25.7 | 9.9 | `mistral5-nano-lamq-mixed-v1` |

## Streaming Presets and Companion Packages

### Shortcut-MoE SSD Streaming

Shortcut MoE runs expert routing before each GDP or DSA mixer. Cold experts stream from SSD into one Metal slab while attention runs on GPU.

Streamed decode reads reuse a bounded macOS page cache layer without raising process memory footprint. See [Compiled Decode and Prefill](architecture.md#compiled-decode-and-prefill) for read scheduling and prefetching. Output tokens remain bit-identical across every memory preset.

Choose a [residency preset](cli.md#model-and-memory) for the available unified memory.

| Preset | Expert Cache Budget | Target Mac Memory |
|---|---|---|
| `auto` (default) | Selected from Mac RAM | All Macs |
| `all` | Full model resident | 36 GB or more |
| `24gb_mac` | 4.45 GB arena + 7 clean-mmap layers (trimmed at 256K) | 24 GB |
| `16gb` | 9.5 GB | 16 GB |
| `12gb` | 6.5 GB | 12 GB or less |

### Native MTP Drafter

Repository: [`Mistral-5-Nano-LookAtMyQuant-mtp`](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-mtp).

- `mtp_rtr2` (default): 0.88 GB compressed 2-bit trellis drafter.
- `mtp_stock`: 1.80 GB native MXFP4 drafter.
- Auto-loads when available. Pass `--no-mtp` to disable or `--mtp-variant mtp_stock` to switch variants.
- `lamq6` maps `mtp_rtr2` zero-copy via clean `mmap` on `24gb_mac` without consuming dirty unified memory.
- See [Hardware-Aware Defaults](cli.md#hardware-aware-defaults) for shortlist and embedding cache sizes.
- Adaptive stopping sets draft depth from 1 to 7 steps per cycle.

### Pixtral Vision Encoder

Repository: [`Mistral-5-Nano-LookAtMyQuant-vision`](https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-vision).

Use the [vision options](cli.md#vision) to select a Pixtral precision tier and residency mode.

| Tier | Size (GB) |
|---|---:|
| `2.5bpw` | 0.52 |
| `4.0bpw` | 0.83 |
| `5.5bpw` | 1.15 |
| `bf16` | 3.34 |

## Memory Requirements

These KV and FP8 indexer estimates cover all eight target layers and one MTP layer.

| Context Length | Uncompressed FP8 | Bit-Exact Live (`exact`) | Lattice Live (`e8`) |
|---|---:|---:|---:|
| 32,768 (32K) | 0.24 GB | — | — |
| 65,536 (64K) | 0.43 GB | — | — |
| 131,072 (128K) | 0.81 GB | 0.65 GB | 0.47 GB |
| 262,144 (256K) | 1.58 GB | ~1.12 GB | 0.89 GB |
| 524,288 (512K) | 3.04 GB | ~2.16 GB | ~1.68 GB |

With `24gb_mac`, peak unified memory stays between 8.5 GB and 9.9 GB across 4K to 256K.
Process physical footprint stays at or below 11.0 GB across all depths with zero swap-outs.

See [Hardware-Aware Defaults](cli.md#hardware-aware-defaults) for automatic KV compression thresholds.
Set `LAMQ_M5_LIVE_KV_COMPRESS=e8` to minimise unified memory at 128K to 256K context.

With the [disk prompt cache](server.md#disk-prompt-cache), a cached `e8` prompt reloads from external NVMe in 0.5 seconds at 128K.
Reloading takes 1.0 second at 256K.

```sh
lamq6 serve shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB \
    --prompt-cache-dir /path/to/prompt-cache
```

See [Benchmarks](benchmarks.md) for measured throughput on the 24 GB checkpoint.
