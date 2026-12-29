# CLI and Python API Reference

## Overview

Use `lamq6` for local generation, HTTP inference, and native macOS server management.

## Subcommands

- Run `lamq6 generate <model>` to generate a single completion from `-p` or standard input.
- Run `lamq6 chat <model>` for an interactive multi-turn terminal session.
- Run `lamq6 serve <model>` to start the [HTTP inference server](server.md).
- Run `lamq6 status` to check the server and its manager.
- Use `lamq6 service <action>` to control the [background service](macos-app.md#subcommands).
- Use `lamq6 app` to build, install, or launch the [macOS menu bar app](macos-app.md#installation).
- Run `lamq6 benchmark <model>` to measure prefill and decode throughput.
- Run `lamq6 repack-glimmer <source> <output>` to build a [`glimmer-lamq-1` bundle](muse-glimmer-1.5.md#repacking-lamq6-repack-glimmer).
- Run `lamq6 info <model>` to inspect checkpoint metadata without loading weights.

## Hardware-Aware Defaults

At model load, the runtime reads unified memory via `mlx.core.device_info()["memory_size"]`.

### Qwen4-35B-A3B

| Parameter | < 28 GiB RAM (24 GB Mac) | >= 28 GiB RAM (32 GB+ Mac) | Override |
|---|---|---|---|
| BF16 embeddings (1.02 GB) | Streamed (`mmap`) | GPU-resident | `LAMQ_QWEN4_GPU_EMBED` |
| Prefill chunk size | Auto (`256`–`2048`) | Auto (`256`–`2048`) | `--prefill-chunk N` |
| KV cache format | `q8_0` | `q8_0` | `--global-kv` |
| Native MTP KV format | `q8_0` | `q8_0` | `LAMQ_QWEN4_MTP_KV` |
| `DFlash2` codebooks | `Q4` (`72 MB`) | `Q8` (`135 MB`) | `LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS` |
| Native MTP (whole / split) | Enabled / Disabled | Enabled / Disabled | `--no-mtp`, `--mtp`, `--draft-steps` |
| Sampling defaults | `temp=1.0`, `top_p=0.95`, `top_k=20` | `temp=1.0`, `top_p=0.95`, `top_k=20` | `--temp`, `--top-p`, `--top-k` |
| Server context limit | `262144` tokens | `262144` tokens | `--context N` |

### Mistral 5 Nano

| Parameter | <= 28 GiB RAM (24 GB Mac) | > 28 GiB RAM (32 GB+ Mac) | Override |
|---|---|---|---|
| Expert residency preset | `24gb_mac` (4.45 GB arena + clean-mmap) / `16gb` | `all` (36 GB+) / `24gb_mac` | `--preset`, `--cache-gb` |
| GPU hot-embed cache | `32,768` rows (clean-mmap) | `65,536` rows (`384 MiB`) | `LAMQ_M5_GPU_EMBED_ROWS` |
| Prefill expert window | `16,384` tokens (`32,768` at 32K–64K on MPP) | `16,384` tokens (`32,768` at 32K–64K on MPP) | `--prefill-chunk N`, `LAMQ_M5_EXPERT_WINDOW` |
| KV cache format | Native `fp8` (`exact` >= 320K, `e8_tight` >= 384K) | Native `fp8` (`exact` >= 320K <= 40 GiB) | `LAMQ_M5_LIVE_KV_COMPRESS` |
| Native MTP (`mtp_rtr2`) | Auto-loaded via clean-mmap (`0.88 GB`) | Auto-loaded and GPU-pinned (`0.88 GB`) | `--no-mtp`, `--mtp-variant`, `LAMQ_M5_STREAM_MTP` |
| Draft vocabulary shortlist | `65,536` Tekken rows | `65,536` Tekken rows | `LAMQ_M5_DRAFT_VOCAB` |
| Sampling defaults | `temp=1.0`, `top_p=1.0`, `min_p=0.005` | `temp=1.0`, `top_p=1.0`, `min_p=0.005` | `--temp`, `--top-p`, `--min-p` |
| Server context limit | `131072` tokens | `131072` tokens | `--context N` |

### Muse Glimmer 1.5

See [Muse Glimmer 1.5](muse-glimmer-1.5.md) for architecture details, checkpoints, and KV budgets.

| Parameter | <= 28 GiB RAM (24 GB Mac) | > 28 GiB RAM (32 GB+ Mac) | Override |
|---|---|---|---|
| Modality | Text-only (vision skipped) | Text-only (vision skipped) | `--keep-vision` on repack |
| Global KV format | `q4_0` (group 32) | `q8_0` (group 32) | `--global-kv`, `LAMQ_GLOBAL_KV` |
| Global sparse budget | `8192` (above 16K) | `8192` (above 16K) | `--global-sparse-k`, `LAMQ_GLIMMER_GLOBAL_SPARSE_K` |
| ANE prefill offload | `auto` (GPU + ANE) | `auto` (GPU + ANE) | `--ane-prefill`, `LAMQ_GLIMMER_ANE_PREFILL` |
| Sliding-window KV | Fixed `78 MiB` BF16 ring | Fixed `78 MiB` BF16 ring | — |
| Speculative drafter | Optional `DFlash-2` | Optional `DFlash-2` | `--dflash2`, `--drafter` |
| Sampling defaults | `temp=0.7`, `top_p=0.95` | `temp=0.7`, `top_p=0.95` | `--temp`, `--top-p`, `--top-k` |
| Server context limit | `131072` tokens | `131072` tokens | `--context N` |

## CLI Examples

```sh
MODEL="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"

# Standard generation (native MTP and q8_0 KV enabled by default)
lamq6 generate "$MODEL" -p "What is 17 times 23? Show the steps." --stats

# Multimodal image input
lamq6 generate "$MODEL" --image chart.png --vision-mode auto \
    -p "What is the peak value in this chart?" --stats

# Full 40.96 GB BF16 n-gram table (0 MB extra RAM)
lamq6 generate "$MODEL" --full-table -p "What is 17 times 23? Show the steps." --stats

# Disk-streaming split with the 3.5 GB checkpoint
lamq6 generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB \
    --router-mode fast -p "What is 17 times 23? Show the steps." --stats

# Disk-streaming split with a 4096 MiB dynamic GPU LRU expert cache
lamq6 generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB \
    --router-mode stock --gpu-expert-cache-mb 4096 -p "What is 17 times 23? Show the steps." --stats

# Interactive chat and checkpoint inspection
lamq6 chat "$MODEL"
lamq6 info "$MODEL"

# Mistral 5 Nano 24 GB build (auto-selects 24gb_mac preset and mtp_rtr2)
lamq6 generate shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB \
    -p "What is 17 times 23? Show the steps." --stats
```

If `-p` is omitted, `lamq6 generate` reads the prompt from stdin.

## Common CLI Options

### Model and Memory

- `--global-kv MODE` (default: `q8_0`): Set the KV cache format (`q8_0`, `bf16`, `q4_0`, or `sympq_e8` on Glimmer).
- `--global-sparse-k N` (default: `8192`): Set the Muse Glimmer 1.5 global sparse token budget above 16K context (`0` forces dense).
- `--ane-prefill MODE` (default: `auto`): Set Muse Glimmer 1.5 Apple Neural Engine prefill offload (`auto`, `on`, or `off`).
- `--prefill-chunk N` (default: auto): Set prompt tokens processed per chunk (`256` to `2048` automatically).
- `--router-mode MODE`: Select `stock`, `balanced`, or `fast` routing for disk-streaming splits.
- `--gpu-expert-cache-mb MB` (default: `0`): Set the dynamic GPU LRU expert cache budget in MiB for split checkpoints. Values above `0` also enable native MTP automatically.
- `--full-table`: Use the 40.96 GB BF16 n-gram table instead of the 6.88 GB compact table.
- `--ple-table PATH_OR_REPO`: Override the n-gram table directory or Hugging Face repository.
- `--swift`: Apply the [Swift-Qwen4 BF16 attention overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay) to a whole checkpoint.
- Use `--preset MODE` to select a Mistral 5 Nano [residency preset](mistral5-nano.md#shortcut-moe-ssd-streaming).
  The CLI also accepts the manifest presets `24gb` and `32gb_5090`.
- `--cache-gb GB`: Override the Mistral 5 Nano expert LRU slab budget in decimal GB.
- `--mtp-variant NAME` (default: `mtp_rtr2`): Select the Mistral 5 Nano MTP companion (`mtp_rtr2` or `mtp_stock`).
- `--min-p FLOAT` (default: `0.005` on Mistral 5 Nano): Set the relative probability cutoff for sampling.

### Speculative Decoding

- `--dflash2`: Enable the `DFlash2` parallel block-diffusion drafter on Qwen4 or [Muse Glimmer 1.5](muse-glimmer-1.5.md#dflash-2-speculative-drafting).
- `--drafter PATH_OR_REPO`: Select a drafter (`auto`, `mtp`, `dflash2`, `none`, local directory, or Hugging Face repo).
- `--draft-steps N` (default: auto): Lock a fixed draft length instead of adaptive confidence-gated MTP (`1` to `6`).
- `--no-mtp`: Disable the native MTP drafter.
- `--mtp`: Enable the native MTP drafter on uncached disk-streaming splits.

### Vision

- `--image PATH`: Pass an image to the vision encoder.
- `--vision TIER`: Select vision precision (`2.5bpw`, `4.0bpw`, `5.5bpw`, or `bf16`).
- `--vision-mode MODE` (default: `auto`): Set vision weight residency (`auto`, `offload`, `stream`, `resident`, or `cpu`).
  Only Qwen4 supports `--vision-mode cpu`.

### Sampling and Output

- `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`: Override per-model sampling defaults (`--temp 0` forces greedy decoding).
- `--thinking`, `--raw`, `--system TEXT`: Control chat template rendering and system prompts.
- `--stats`, `--json`: Print throughput statistics or emit JSON output.

## Environment Variables

### Memory and KV

- `LAMQ_QWEN4_GPU_EMBED` (default: auto): Set `1` for GPU-resident embeddings (+1.02 GB). Set `0` to stream via `mmap`.
- `LAMQ_QWEN4_GPU_EXPERT_CACHE_MB` (default: `0`): Set the default dynamic GPU LRU expert cache budget in MiB for split checkpoints. Whole checkpoints ignore this variable.
- `LAMQ_GLOBAL_KV` (default: `q8_0`): Set the default KV format when `--global-kv` is omitted (`q8_0`, `bf16`, `q4_0`, or `sympq_e8`).
- `LAMQ_GLIMMER_GLOBAL_SPARSE_K` (default: `8192`): Set the Muse Glimmer 1.5 global sparse token budget above 16K context (`0` forces dense).
- `LAMQ_GLIMMER_ANE_PREFILL` (default: `auto`): Set Muse Glimmer 1.5 Apple Neural Engine prefill offload (`auto`, `on`, or `off`).
- `LAMQ_QWEN4_MTP_KV` (default: `q8_0`): Set native MTP drafter KV quantisation (`q8_0`, `q4_0`, or `bf16`).
- `LAMQ_QWEN4_LIVE_KV` (default: `auto`): Set Qwen4 `SympQ-E8` live KV compression (`auto`, `e8`, or `off`).
- `LAMQ_QWEN4_PEBBLE_PREFILL` (default: `1`): Set `0` to disable pebbled split prefill on Qwen4.
- `LAMQ_QWEN4_LOOKAHEAD` (default: `1`): Set `0` to disable cold-gated `k=+1` split expert lookahead.
- `LAMQ_M5_LIVE_KV_COMPRESS` (default: `auto`): Set live KV compression. Accepts `auto`, `exact`, `e8_tight`, `e8`, `e8_max`, `tans`, or `off`.
- `LAMQ_M5_LIVE_INDEXER` (default: `auto`): Enable split-plane indexer compression at 384K or longer context. Set `1` to force or `0` to keep raw FP8 keys.
- `LAMQ_M5_AUTO_ARENA` (default: `1`): Set `0` to disable automatic expert slab trimming on contexts above 64K.
- `LAMQ_M5_PEBBLE_PREFILL` (default: `1`): Set `0` to disable chunked-slab pebbled prefill on Mistral 5 Nano.
- `LAMQ_M5_PEBBLE_DEPTH` (default: `2`): Set `1` to disable depth-2 activation slab pipelining during pebbled prefill.
- `LAMQ_M5_PREFILL_BUFS` (default: auto): Override the number of 32 MiB prefill staging buffers (`2` to `12`).
- `LAMQ_M5_EXPERT_WINDOW` (default: auto): Override the pebbled prefill expert window size (`16384` or `32768`).
- `LAMQ_M5_EAGER_PREFILL` (default: `1`): Set `0` to disable eager next-layer SSD prefetching during prefill.
- `LAMQ_M5_PREFILL_UBC` (default: `final` on macOS): Set `0` to disable final-window page-cache seeding during prefill.
- `LAMQ_M5_LOOKAHEAD` (default: `1`): Set `0` to disable the zero-extra-RAM `k=+1` MoE lookahead ring.
- `LAMQ_M5_STREAM_MTP` (default: auto): Set `1` to stream `mtp_rtr2` experts instead of pinning them on GPU.

### Kernels and Repacking

- Set `LAMQ_QWEN4_REPACK_DENSE=0` to disable the default [dense layer repacking](architecture.md#native-mlx-q8-dense-repacking-and-exact-bf16-fusions).
  The default value is `5`.
- Set `LAMQ_QWEN4_REPACK_HC=0` to disable Q6 repacking for hyper-connection projections, including MTP.
  The default value is `6`.
- `LAMQ_QWEN4_MMAP_GPU_EMBED` (default: `1`): Set `0` to disable zero-copy clean-mmap GPU embeddings on whole Qwen4 checkpoints.
- `LAMQ_QWEN4_REPACK_HEAD` (default: `0`): Keep `0` to leave `lm_head` in unpadded `DenseStage`.
- Set `LAMQ_QWEN4_FAST_T4=0` to restore padding for [small batches](architecture.md#unpadded-small-batch-matmuls).
- `LAMQ_QWEN4_BF12` (default: `1`): Set `0` to disable lossless `BF12-Exact` packing on `--swift` BF16 projections.
- `LAMQ_QWEN4_CERT4P1` (default: `1`): Set `0` to disable `Cert4p1` `lm_head` pruning on Qwen4.
- `LAMQ_DISABLE_NATIVE_METAL` (default: `0`): Set `1` to disable the [native Metal 4 Qwen4 decode engine](architecture.md#native-metal-4-decode-engine).
- `LAMQ_QWEN4_NATIVE_SPLIT` (default: `1`): Set `0` to disable the native Metal 4 split decode engine on Qwen4.
- `LAMQ_QWEN4_SPLIT_OVERLAP` (default: auto): Set `0` for 41-command-buffer split decode or `1` for 81-command-buffer overlap.
- `LAMQ_QWEN4_SPLIT_IO_MODE` (default: auto): Set `mmap` or `pread` to override Qwen4 native split cold expert reads.
- `LAMQ_QWEN4_NAX_GDN` (default: `1`): Set `0` to disable chunkwise NAX GDN prefill on Qwen4.
- `LAMQ_QWEN4_NAX_HC` (default: `1`): Set `0` to disable fused NAX Q8 hyper-connection prefill on Qwen4.
- `LAMQ_QWEN4_NAX_QSA` (default: `1`): Set `0` to disable NAX QSA indexer and sparse SDPA prefill on Qwen4.
- `LAMQ_QWEN4_ASYNC_PLE` (default: `1`): Set `0` to disable Layer 0 and n-gram table overlap during native Metal 4 decode.
- `LAMQ_QWEN4_PREFETCH_PLE` (default: `1`): Set `0` to disable incremental n-gram table prefetching during MTP and `DFlash2` drafting.
- `LAMQ_M5_NATIVE_METAL` (default: `1`): Set `0` to disable the [native Metal 4 Mistral 5 Nano decode engine](architecture.md#compiled-decode-and-prefill).
- `LAMQ_M5_TARGET_MTL4` (default: `1`): Set `0` to fall back to the Metal 3 target command path.
- `LAMQ_M5_NAX_INDEX` (default: `1`): Set `0` to disable Metal 4 NAX DSA indexer scoring.
- `LAMQ_M5_INDEX_CHUNK` (default: `512`): Set query chunk size for tiled MPP FlashIndexer prefill.
- `LAMQ_M5_NAX8_MIN_T` (default: `8`): Minimum batch size for native Metal 4 NAX8 dense `Q4`, `Q6`, and `Q8` projections.
- `LAMQ_M5_NAX8_LM6_MIN_T` (default: `5`): Minimum batch size for native Metal 4 NAX8 `LM6` spine projections.
- `LAMQ_M5_NAX8_CERT5P1` (default: `1`): Set `0` to disable Metal 4 NAX `Cert5p1` LM head filtering.
- `LAMQ_FORCE_MPP` (default: enabled): Set `0` to disable Metal 4 Neural Accelerator (MPP) MoE prefill.
- `LAMQ_M4_TUNE` (default: enabled): Set `0` to disable M4+ Metal kernel tuning.
- Set `LAMQ_M5_REPACK=0` to disable default Q6 and Q8 repacking for spine and BF16 MoE projections.
- `LAMQ_M5_FUSED_LM6` (default: `0` on MPP, `1` otherwise): Set `1` to keep fused `LM6` instead of MLX Q6 repacking.
- `LAMQ_M5_PERM_HYB` (default: `1` on MPP above 18 GiB): Set `0` to disable SLC-pinned permutation MoE prefill.
- `LAMQ_M5_MOE_HOT_UNPACK` (default: auto): Set `1` or `0` to toggle SRAM lookup-table hot-expert unpacking.
- `LAMQ_M5_MOE_HOT_THRESH` (default: `768`): Minimum routed tokens per expert for SRAM hot-expert unpacking at 32K windows.
- `LAMQ_M5_NAX_LM6` (default: `1`): Set `0` to disable direct NAX `LM6` prefill on Mistral 5 Nano.
- `LAMQ_M5_CERT5P1` (default: `1`): Set `0` to disable certified `5+1` `lm_head` pruning on Mistral 5 Nano.
- `LAMQ_M5_BF12` (default: `1`): Set `0` to disable exact `BF12` packing on BF16 routers and small spine matrices.
- `LAMQ_M5_ZP16` (default: `0`): Set `1` to enable `ZP16` palette compression on `Q4` scales and biases.
- `LAMQ_M5_SPARSE_W2` (default: `0`): Set `1` to enable column-major sparse zero-skipping on dense `w2` layers.
- `LAMQ_M5_REPACK_LM_HEAD` (default: `0`): Set `6` or `8` to repack the Mistral 5 Nano output head.
- `LAMQ_M5_FAST_LM_HEAD` (default: `1`): Set `0` to disable bit-exact threadgroup-staged FP32 `lm6` output head GEMV.
- `LAMQ_M5_MPP` (default: `1`): Set `0` to disable M5/M6 MPP MoE prefill and indexer kernels on Mistral 5 Nano.
- `LAMQ_M5_MOE_WIDE_TILES` (default: `1`): Set `0` to disable asymmetric `32×256` NAX MoE prefill tiles on Mistral 5 Nano.
- `LAMQ_M5_MTP_C5_GREEDY` (default: `0`): Set `1` to enable `Cert5p1` pruning on the 65K greedy draft head.
- `LAMQ_M5_FAST_MIXED` (default: `1`): Set `0` to disable optimised mixed and uniform trellis MoE decode kernels.

### Speculative Drafting

- `LAMQ_M5_FAST_SPEC` (default: `1`): Set `0` to fall back to the stock Mistral 5 Nano decode loop.
- `LAMQ_M5_TREE_VERIFY` (default: `0`): Set `1` to enable opt-in exact tree verification.
- `LAMQ_M5_DRAFT_VOCAB` (default: `65536`): Contiguous Tekken vocabulary rows scored during Mistral 5 Nano MTP drafting. Set `0` for all 262,144 rows.
- `LAMQ_M5_DRAFT_HEAD_Q6` (default: `0`): Set `1` to repack the Mistral 5 Nano draft shortlist to MLX Q6.
- Set `LAMQ_M5_GPU_EMBED_ROWS` to override the [automatic embedding cache size](#hardware-aware-defaults).
  Use `0` to disable the cache.
- `LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS` (default: `10`): Frequency buckets scored during MTP drafting (`10` equals `65,812` rows). Set `0` for the full head.
- Set `LAMQ_QWEN4_DRAFT_GPU_EMBED=0` to stream draft embeddings instead of using the GPU cache on whole checkpoints.
- `LAMQ_QWEN4_TREE_VERIFY` (default: `1`): Set `0` to disable compact greedy tree verification on whole Qwen4 checkpoints.
- `LAMQ_QWEN4_DFLASH2_BITS` (default: `6`): Set `DFlash2` linear weight quantisation (`4`, `6`, `8`, or `16`).
- `LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS` (default: `4` or `8`): Set `DFlash2` selector codebook precision (`0` for `mmap`, `4`, `8`, or `16`). Uses `4` under 28 GiB and `8` at 28 GiB or more.
- `LAMQ_QWEN4_DFLASH2_GPU_CODEBOOKS` (default: auto): Legacy toggle (`0` for `mmap`, `1` for BF16 GPU codebooks).
- `LAMQ_QWEN4_DFLASH2_BLOCK_SIZE` (default: checkpoint `8`): Override the `DFlash2` parallel block length (`2` to `8`).
- Set `LAMQ_QWEN4_DFLASH2_ADAPTIVE_VERIFY=0` to disable [adaptive DFlash2 verification](architecture.md#dflash2-parallel-block-diffusion-drafting).
- Set `LAMQ_QWEN4_DFLASH2_DRAFT_VOCAB=0` to score the full head during DFlash2 drafting.
- `LAMQ_QWEN4_DFLASH2_VOCAB_BUCKETS` (default: `11`): Frequency buckets scored by `DFlash2` (`11` equals `131,348` rows).

### HTTP Server and macOS Service

- Set `LAMQ_API_KEY` to require [HTTP authentication](server.md#authentication-and-proxies).
- Set `LAMQ_REPEAT_GUARD=0` for the same effect as [`--no-repeat-guard`](server.md#generation).
- Set `LAMQ_REQUIRE_EXTERNAL_VOLUME=1` to require external storage during server model switches.
- Set `HF_HOME` to choose the [Hugging Face download directory](server.md#external-ssd-procedure).
- Set `LAMQ_CONFIG_DIR`, `LAMQ_LOG_DIR`, or `LAMQ_LAUNCH_AGENTS_DIR` to override the [shared macOS directories](macos-app.md#shared-paths).

## Python API

`Runtime` handles model loading, native MTP drafting, chat templates, and streaming generation.

```python
from runtime_mlx import Runtime

rt = Runtime.load("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB")
for chunk in rt.stream("Solve 3x + 4y = 31 and 5x - 2y = 17.", max_tokens=1536):
    print(chunk.text, end="", flush=True)
```

Pass `global_kv="bf16"` or `global_kv="q4_0"` to `Runtime.load` to override the `q8_0` default.
Pass `gpu_expert_cache_mb=4096` to `Runtime.load` to cache cold split experts on GPU.
Pass `swift=True` to enable the Swift BF16 attention overlay on whole checkpoints.
