# Muse Glimmer 1.5 (30B)

## Overview

Base model: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

Muse Glimmer 1.5 uses a dense 27.85B text backbone with a separate vision encoder.
`lamq6` runs the text backbone on Apple Silicon with MLX and Metal 4.

| Specification | Value |
|---|---|
| Total parameters | 29.78B (27.85B text, 1.92B vision) |
| Native BF16 size | 59.55 GB total (3.84 GB vision) |
| Hidden dimension | 6,656 |
| Feed-forward dimension | 19,968 (SwiGLU) |
| Vocabulary size | 202,048 (untied embeddings and head) |
| Decoder layers | 52 dense layers |
| Sliding-window layers | 39 layers (window 2,048, RoPE 500,000) |
| Global layers | 13 NoPE layers (indices 3, 7, ..., 51) |
| Attention heads | 32 query, 2 KV, head dim 128 |
| Native context window | 1,048,576 tokens |
| Default server context | 131,072 tokens |
| Speculative drafter | DFlash-2 (2.77B, 5 layers, block 16) |

## Architecture

Each decoder layer applies centered RMSNorm before and after attention and feed-forward blocks.
Token embeddings apply scaleless RMSNorm without hidden-dimension scaling.
Attention layers apply scaleless QK normalisation, multiply queries by 3.87, and apply a sigmoid output gate.
The output head multiplies logits by 0.196116 and applies tanh softcapping at 20.0.

`runtime_mlx/glimmer/` implements the text model, hybrid KV cache, repacker, and disk prompt cache.
`runtime_mlx/glimmer/native/` provides M6 Metal 4 decode, direct small-M and INT8 NAX prefill, ANE prefill, and DFlash-2 drafting.
The loader maps 16 KiB-aligned weight shards read-only and skips vision weights by default.

## Checkpoints

`lamq6` loads repacked `glimmer-lamq-1` bundles and Hugging Face `muse_glimmer` checkpoints.
The catalogue lists four ungated builds for Apple Silicon Macs.

| Checkpoint | Text RAM (GB) | Disk (GB) | Recipe | Default KV (24 GB) |
|---|---:|---:|---|---|
| [LayerFit TCQ 4-bit](https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit) | 13.5 | 16.15 | `stq-4bit` | `q4_0` |
| [LayerFit TCQ 3-bit](https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit) | 10.2 | 12.68 | `stq-3bit` | `q8_0` |
| [Mixed 4.67 bpw](https://huggingface.co/precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw) | 15.3 | 17.39 | `affine-mixed-4.67bpw` | `q4_0` |
| [Text QAD INT4](https://huggingface.co/smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit) | 15.7 | 15.67 | `affine-qad-4bit` | `q4_0` |

- `LayerFit TCQ 4-bit` uses MIT-licensed `STQ PAIR1` trellis weights and fits 24 GB Macs after text-only repacking.
- `LayerFit TCQ 3-bit` leaves extra unified memory headroom on 24 GB Macs for long contexts.
- `Mixed 4.67 bpw` uses pure MLX affine quantisation without custom trellis tables.
- `Text QAD INT4` preserves Meta QAD codes with FP16 norms in a text-only repository.

## Repacking (`lamq6 repack-glimmer`)

Repack any supported Muse Glimmer 1.5 checkpoint into a `glimmer-lamq-1` bundle with `lamq6 repack-glimmer`.
The repacker streams one layer at a time to keep peak RAM below 4 GiB.
Specify an explicit destination path on external storage when repacking large checkpoints.

- Fuses `q_proj`, `k_proj`, `v_proj`, and `gate_proj` when input scales match.
- Fuses MLP `gate_proj` and `up_proj` when input scales match.
- Strips vision weights by default. Pass `--keep-vision` to retain them.
- Writes 16 KiB-aligned clean-`mmap` shards and `hot_embed.bf16` for zero-GPU-RAM embedding lookups.
- Applies `ZP16` scale packing on Q4 projections and `Cert4p1` or `Cert5p1` on `lm_head`.
- Splices separate BF16 embeddings and heads with `--bf16-embed-src` and `--bf16-head-src`.
- Preserves MIT `STQ PAIR1` trellis layers and pre-encoded `Cert4p1` or `Cert5p1` heads automatically.
- Repacks 4-bit MLX, Meta `INT4-assistant`, and 3-bit `STQ` DFlash-2 drafters with `--drafter-src`.
- Builds a 65,536-token shortlist pinning special tokens and optional `--shortlist-frequencies` counts.

```sh
lamq6 repack-glimmer \
    netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit \
    /path/to/glimmer-tcq-4bit \
    --drafter-src netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit
```

## DFlash-2 Speculative Drafting

Muse Glimmer 1.5 does not include native MTP heads.
Instead, it pairs with a 5-layer DFlash-2 parallel block-diffusion drafter.
The drafter has 2.77B parameters and block size 16.
The drafter reads hidden states after target layers 1, 13, 25, 37, and 49.
It shares the target model's token embeddings and output head.

| Drafter Checkpoint | Size (GB) | Format |
|---|---:|---|
| [`netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit`](https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit) | 1.71 | 4-bit MLX |
| [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | 1.75 | 4-bit fractional |
| [`precisit/Muse-Glimmer-1.5-30B-assistant-MLX-4bit`](https://huggingface.co/precisit/Muse-Glimmer-1.5-30B-assistant-MLX-4bit) | 1.71 | 4-bit MLX |
| [`seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit`](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit) | 1.87 | 4-bit QAT MLX |

Pass `--dflash2` or `--drafter PATH_OR_REPO` to enable speculative decoding.
Pass `--no-mtp` or `--drafter none` to run serial decoding without a drafter.
The loop combines Metal 4 DFlash-2 drafting, width-16 tree verification, prompt lookup, and adaptive stopping.

## Hybrid KV Cache Budgets (24 GB Mac)

The 39 sliding-window layers keep a fixed 78.00 MiB (`0.08 GiB`) BF16 ring buffer.
Only the 13 global NoPE layers grow with sequence length.
Global layers support `q4_0`, `q8_0`, `bf16`, and `sympq_e8` compressed KV storage.

| Context Length | `--global-kv sympq_e8` | `--global-kv q4_0` (24 GB Default) | `--global-kv q8_0` (32 GB+ Default) | `--global-kv bf16` |
|---|---:|---:|---:|---:|
| 8,192 (8K) | 0.11 GiB | 0.11 GiB | 0.13 GiB | 0.18 GiB |
| 32,768 (32K) | 0.21 GiB | 0.20 GiB | 0.30 GiB | 0.48 GiB |
| 65,536 (64K) | 0.34 GiB | 0.33 GiB | 0.53 GiB | 0.89 GiB |
| 131,072 (128K) | 0.61 GiB | 0.58 GiB | 0.99 GiB | 1.70 GiB |
| 262,144 (256K) | 1.15 GiB | 1.09 GiB | 1.90 GiB | 3.33 GiB |
| 1,048,576 (1M) | 4.35 GiB | 4.14 GiB | 7.39 GiB | 13.08 GiB |

A 24 GB Mac provides a 17.76 GiB (`19.07 GB`) default Metal working set.
A repacked `LayerFit TCQ 4-bit` text bundle with a 4-bit DFlash-2 drafter fits inside that default cap.
On Macs with 28 GiB or less RAM, `lamq6` selects `q4_0` global KV by default.
On Macs with more than 28 GiB RAM, `lamq6` selects `q8_0` global KV by default.
Override the automatic KV format with `--global-kv` or `LAMQ_GLOBAL_KV`.
Above 16K context, global attention defaults to hybrid block-sparse selection (`--global-sparse-k 8192`).
Pass `--global-sparse-k 0` or set `LAMQ_GLIMMER_GLOBAL_SPARSE_K=0` to force exact dense global attention.
On supported Apple Silicon Macs, prefill splits FFN and attention projections across GPU and ANE (`--ane-prefill auto`).
Pass `--ane-prefill off` or set `LAMQ_GLIMMER_ANE_PREFILL=off` to keep prefill on the GPU only.

## Usage

Run local generation, checkpoint inspection, or the HTTP server on a repacked bundle or Hugging Face repo.

```sh
MODEL="/path/to/glimmer-tcq-4bit"

# Local generation with DFlash-2 drafting
lamq6 generate "$MODEL" --dflash2 -p "Explain hybrid sliding-window attention." --stats

# Inspect bundle metadata without loading weights
lamq6 info "$MODEL"

# HTTP server with explicit external disk prompt cache
lamq6 serve "$MODEL" --dflash2 --prompt-cache-dir /path/to/prompt-cache
```

The disk prompt cache remains off until you pass `--prompt-cache-dir`.
See [CLI Reference](cli.md) and [HTTP Server](server.md) for shared options and endpoints.
