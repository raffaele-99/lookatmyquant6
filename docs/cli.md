# CLI and Python API Reference

## Overview

`lamq6` is the command-line interface for local generation, interactive chat, and HTTP serving.

## Subcommands

- `lamq6 generate <model>`: Generate a single completion from `-p` or stdin.
- `lamq6 chat <model>`: Run an interactive multi-turn terminal session.
- `lamq6 serve <model>`: Start the HTTP server (see [HTTP Server](server.md)).
- `lamq6 status`: Show live status of the menu bar app or background server.
- `lamq6 service <action>`: Control the menu bar app or background server (see [macOS App and Service](macos-app.md)).
- `lamq6 app`: Build, install, or launch the native macOS menu bar app (see [macOS App and Service](macos-app.md)).
- `lamq6 benchmark <model>`: Measure prefill and decode throughput for a prompt.
- `lamq6 info <model>`: Print checkpoint metadata without loading weights.

## Hardware-Aware Defaults

At model load, the runtime reads unified memory via `mlx.core.device_info()["memory_size"]`. It selects these defaults for `Qwen4-35B-A3B`:

| Parameter | < 28 GiB RAM (24 GB Mac) | >= 28 GiB RAM (32 GB+ Mac) | Override |
|---|---|---|---|
| BF16 embeddings (1.02 GB) | Streamed (`mmap`) | GPU-resident | `LAMQ_QWEN4_GPU_EMBED` |
| Prefill chunk size | Auto (`256`–`1024`) | Auto (`256`–`1024`) | `--prefill-chunk N` |
| KV cache format | `q8_0` | `q8_0` | `--global-kv` |
| Native MTP KV format | `q8_0` | `q8_0` | `LAMQ_QWEN4_MTP_KV` |
| `DFlash2` codebooks | `Q4` (`72 MB`) | `Q8` (`135 MB`) | `LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS` |
| Native MTP (whole / split) | Enabled / Disabled | Enabled / Disabled | `--no-mtp`, `--mtp`, `--draft-steps` |
| Sampling defaults | `temp=1.0`, `top_p=0.95`, `top_k=20` | `temp=1.0`, `top_p=0.95`, `top_k=20` | `--temp`, `--top-p`, `--top-k` |
| Server context limit | `262144` tokens | `262144` tokens | `--context N` |

For `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B`), the runtime selects these defaults:

| Parameter | <= 28 GiB RAM (24 GB Mac) | > 28 GiB RAM (32 GB+ Mac) | Override |
|---|---|---|---|
| Expert residency preset | `24gb_mac` (7.0 GB cap) / `16gb` (16 GB Mac) | `all` (36 GB+) / `24gb_mac` | `--preset`, `--cache-gb` |
| GPU hot-embed cache | `16,384` rows (`96 MiB`) | `65,536` rows (`384 MiB`) | `LAMQ_M5_GPU_EMBED_ROWS` |
| Prefill expert window | `16,384` tokens (pebbled) | `16,384` tokens (pebbled) | `--prefill-chunk N` |
| KV cache format | Native `fp8` (`exact` >= 128K, `e8_tight` >= 384K) | Native `fp8` (`exact` >= 256K <= 40 GiB) | `LAMQ_M5_LIVE_KV_COMPRESS` |
| Native MTP (`mtp_rtr2`) | Auto-loaded and GPU-pinned (`0.88 GB`) | Auto-loaded and GPU-pinned (`0.88 GB`) | `--no-mtp`, `--mtp-variant`, `LAMQ_M5_STREAM_MTP` |
| Draft vocabulary shortlist | `65,536` Tekken rows | `65,536` Tekken rows | `LAMQ_M5_DRAFT_VOCAB` |
| Sampling defaults | `temp=1.0`, `top_p=1.0`, `min_p=0.005` | `temp=1.0`, `top_p=1.0`, `min_p=0.005` | `--temp`, `--top-p`, `--min-p` |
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

- `--global-kv MODE` (default: `q8_0`): Set the KV cache format to `q8_0`, `bf16`, or `q4_0`.
- `--prefill-chunk N` (default: auto): Set prompt tokens processed per chunk (`256`, `512`, or `1024` automatically).
- `--router-mode MODE`: Select `stock`, `balanced`, or `fast` routing for disk-streaming splits.
- `--gpu-expert-cache-mb MB` (default: `0`): Set the dynamic GPU LRU expert cache budget in MiB for split checkpoints. Values above `0` also enable native MTP automatically.
- `--full-table`: Use the 40.96 GB BF16 n-gram table instead of the 6.88 GB compact table.
- `--ple-table PATH_OR_REPO`: Override the n-gram table directory or Hugging Face repository.
- `--swift`: Apply the [Swift-Qwen4 BF16 attention overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay) to a whole checkpoint.
- `--preset MODE` (default: `auto`): Select Mistral 5 Nano residency (`auto`, `all`, `24gb_mac`, `24gb`, `16gb`, `12gb`, or `32gb_5090`).
- `--cache-gb GB`: Override the Mistral 5 Nano expert LRU slab budget in decimal GB.
- `--mtp-variant NAME` (default: `mtp_rtr2`): Select the Mistral 5 Nano MTP companion (`mtp_rtr2` or `mtp_stock`).
- `--min-p FLOAT` (default: `0.005` on Mistral 5 Nano): Set the relative probability cutoff for sampling.

### Speculative Decoding

- `--dflash2`: Enable the `DFlash2` parallel block-diffusion drafter (`incoai/Qwen4-35B-A3B-DFlash2`).
- `--drafter PATH_OR_REPO`: Select a drafter (`auto`, `mtp`, `dflash2`, `none`, local directory, or Hugging Face repo).
- `--draft-steps N` (default: auto): Lock a fixed draft length instead of adaptive confidence-gated MTP (`1` to `6`).
- `--no-mtp`: Disable the native MTP drafter.
- `--mtp`: Enable the native MTP drafter on uncached disk-streaming splits.

### Vision

- `--image PATH`: Pass an image to the vision encoder.
- `--vision TIER`: Select vision precision (`2.5bpw`, `4.0bpw`, `5.5bpw`, or `bf16`).
- `--vision-mode MODE` (default: `auto`): Set vision weight residency (`auto`, `offload`, `stream`, `resident`, or `cpu`).

### Sampling and Output

- `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`: Override per-model sampling defaults (`--temp 0` forces greedy decoding).
- `--thinking`, `--raw`, `--system TEXT`: Control chat template rendering and system prompts.
- `--stats`, `--json`: Print throughput statistics or emit JSON output.

## Environment Variables

### Memory and KV

- `LAMQ_QWEN4_GPU_EMBED` (default: auto): Set `1` for GPU-resident embeddings (+1.02 GB). Set `0` to stream via `mmap`.
- `LAMQ_QWEN4_GPU_EXPERT_CACHE_MB` (default: `0`): Set the default dynamic GPU LRU expert cache budget in MiB for split checkpoints. Whole checkpoints ignore this variable.
- `LAMQ_GLOBAL_KV` (default: `q8_0`): Set the default KV format when `--global-kv` is omitted (`q8_0`, `bf16`, or `q4_0`).
- `LAMQ_QWEN4_MTP_KV` (default: `q8_0`): Set native MTP drafter KV quantisation (`q8_0`, `q4_0`, or `bf16`).
- `LAMQ_QWEN4_LIVE_KV` (default: `auto`): Set Qwen4 `SympQ-E8` live KV compression (`auto`, `e8`, or `off`).
- `LAMQ_QWEN4_PEBBLE_PREFILL` (default: `1`): Set `0` to disable pebbled split prefill on Qwen4.
- `LAMQ_QWEN4_LOOKAHEAD` (default: `1`): Set `0` to disable cold-gated `k=+1` split expert lookahead.
- `LAMQ_M5_LIVE_KV_COMPRESS` (default: `auto`): Set live KV compression. Accepts `auto`, `exact`, `e8_tight`, `e8`, `e8_max`, `tans`, or `off`.
- `LAMQ_M5_LIVE_INDEXER` (default: `auto`): Enable split-plane indexer compression at 384K or longer context. Set `1` to force or `0` to keep raw FP8 keys.
- `LAMQ_M5_AUTO_ARENA` (default: `1`): Set `0` to disable automatic expert slab trimming on contexts above 64K.
- `LAMQ_M5_PEBBLE_PREFILL` (default: `1`): Set `0` to disable chunked-slab pebbled prefill on Mistral 5 Nano.
- `LAMQ_M5_LOOKAHEAD` (default: `1`): Set `0` to disable the zero-extra-RAM `k=+1` MoE lookahead ring.
- `LAMQ_M5_STREAM_MTP` (default: auto): Set `1` to stream `mtp_rtr2` experts instead of pinning them on GPU.

### Kernels and Repacking

- `LAMQ_QWEN4_REPACK_DENSE` (default: `6`): Repack `rtr5`, `lm5`, and `lm6` linears to MLX Q6. Keep `lm8` at Q8. Set `0` to disable.
- `LAMQ_QWEN4_REPACK_HC` (default: `8`): Repack hyper-connection linears (including MTP) to MLX Q8. Set `0` to disable.
- `LAMQ_QWEN4_REPACK_HEAD` (default: `0`): Keep `0` to leave `lm_head` in unpadded `DenseStage`.
- `LAMQ_QWEN4_FAST_T4` (default: `1`): Skip `T=2..8` to `16` dense padding. Set `0` for the padded path.
- `LAMQ_QWEN4_BF12` (default: `1`): Set `0` to disable lossless `BF12-Exact` packing on `--swift` BF16 projections.
- `LAMQ_FORCE_MPP` (default: enabled): Set `0` to disable Metal 4 Neural Accelerator (MPP) MoE prefill.
- `LAMQ_M4_TUNE` (default: enabled): Set `0` to disable M4+ Metal kernel tuning.
- `LAMQ_FUSED_SDPA` (default: `1`): Set `0` to disable fused SDPA paths in the legacy Inkling backend.
- `LAMQ_M5_REPACK` (default: `1`): Repack `lm8` and BF16 MoE projections to MLX Q8 while keeping `lm6` in fused native format. Set `0` to disable.
- `LAMQ_M5_FUSED_LM6` (default: `1`): Set `0` to revert `lm6` spine and MTP matrices to MLX Q6 repacking.
- `LAMQ_M5_CERT5P1` (default: `1`): Set `0` to disable certified `5+1` `lm_head` pruning on Mistral 5 Nano.
- `LAMQ_M5_BF12` (default: `1`): Set `0` to disable exact `BF12` packing on BF16 routers and small spine matrices.
- `LAMQ_M5_ZP16` (default: `0`): Set `1` to enable `ZP16` palette compression on `Q4` scales and biases.
- `LAMQ_M5_SPARSE_W2` (default: `0`): Set `1` to enable column-major sparse zero-skipping on dense `w2` layers.
- `LAMQ_M5_REPACK_LM_HEAD` (default: `0`): Set `6` or `8` to repack the Mistral 5 Nano output head.
- `LAMQ_M5_FAST_LM_HEAD` (default: `1`): Set `0` to disable bit-exact threadgroup-staged FP32 `lm6` output head GEMV.
- `LAMQ_M5_MPP` (default: `1`): Set `0` to disable M5/M6 MPP MoE prefill and indexer kernels on Mistral 5 Nano.
- `LAMQ_M5_FAST_MIXED` (default: `1`): Set `0` to disable optimised mixed and uniform trellis MoE decode kernels.

### Speculative Drafting

- `LAMQ_M5_FAST_SPEC` (default: `1`): Set `0` to fall back to the stock Mistral 5 Nano decode loop.
- `LAMQ_M5_TREE_VERIFY` (default: `0`): Set `1` to enable opt-in exact tree verification.
- `LAMQ_M5_DRAFT_VOCAB` (default: `65536`): Contiguous Tekken vocabulary rows scored during Mistral 5 Nano MTP drafting. Set `0` for all 262,144 rows.
- `LAMQ_M5_DRAFT_HEAD_Q6` (default: `0`): Set `1` to repack the Mistral 5 Nano draft shortlist to MLX Q6.
- `LAMQ_M5_GPU_EMBED_ROWS` (default: `auto`): Hot Mistral 5 Nano BF16 embedding rows kept on GPU (`16384` under 28 GiB, `65536` above). Set `0` to disable.
- `LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS` (default: `10`): Frequency buckets scored during MTP drafting (`10` equals `65,812` rows). Set `0` for the full head.
- `LAMQ_QWEN4_DRAFT_GPU_EMBED` (default: `1`): Cache draft-vocabulary embeddings on GPU for whole packs (`257 MiB`). Set `0` to stream via `mmap`.
- `LAMQ_QWEN4_TREE_VERIFY` (default: `1`): Set `0` to disable compact greedy tree verification on whole Qwen4 checkpoints.
- `LAMQ_QWEN4_DFLASH2_BITS` (default: `6`): Set `DFlash2` linear weight quantisation (`4`, `6`, `8`, or `16`).
- `LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS` (default: `4` or `8`): Set `DFlash2` selector codebook precision (`0` for `mmap`, `4`, `8`, or `16`). Uses `4` under 28 GiB and `8` at 28 GiB or more.
- `LAMQ_QWEN4_DFLASH2_GPU_CODEBOOKS` (default: auto): Legacy toggle (`0` for `mmap`, `1` for BF16 GPU codebooks).
- `LAMQ_QWEN4_DFLASH2_BLOCK_SIZE` (default: checkpoint `8`): Override the `DFlash2` parallel block length (`2` to `8`).
- `LAMQ_QWEN4_DFLASH2_ADAPTIVE_VERIFY` (default: `1`): Truncate `DFlash2` verification length from selector confidence (`2` to `7`). Set `0` to disable.
- `LAMQ_QWEN4_DFLASH2_DRAFT_VOCAB` (default: `1`): Score `DFlash2` candidates with the `131,348`-row shortlist (`11` buckets). Set `0` for the full head.
- `LAMQ_QWEN4_DFLASH2_VOCAB_BUCKETS` (default: `11`): Frequency buckets scored by `DFlash2` (`11` equals `131,348` rows).

### Server and Web Tools

- `LAMQ_CHATS_DB` (default: platform app data directory): Override the SQLite WAL database path used by `/v1/conversations`.
- `LAMQ_SEARCH_BACKEND` (default: `auto`): Select the `web_search` backend (`auto`, `brave_api`, `bxs_http`, `bxs_cli`, or `bx_cli`).
- `BRAVE_SEARCH_API_KEY` (also `BRAVE_API_KEY`): Set the Brave Search API subscription key for the `brave_api` backend.
- `BRAVE_SEARCH_BASE_URL` (default: `https://api.search.brave.com`): Override the Brave Search API base URL.
- `BXS_SERVE_URL`: Set the HTTP endpoint URL for a `bxs serve` backend (`bxs_http`).
- `BXS_SERVE_TOKEN`: Set the optional bearer token for `BXS_SERVE_URL`.
- `LAMQ_SEARCH_NO_BX_CONFIG` (default: `0`): Set `1` to skip reading the local `brave-search/config.json` file.

In `auto` mode, `web_search` checks `BRAVE_SEARCH_API_KEY`, `BXS_SERVE_URL`, `bxs`, `bx`, and `brave-search/config.json` in order.

## Python API

`Runtime` handles model loading, native MTP drafting, chat templates, and streaming generation:

```python
from runtime_mlx import Runtime

rt = Runtime.load("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB")
for chunk in rt.stream("Solve 3x + 4y = 31 and 5x - 2y = 17.", max_tokens=1536):
    print(chunk.text, end="", flush=True)
```

Pass `global_kv="bf16"` or `global_kv="q4_0"` to `Runtime.load` to override the `q8_0` default.
Pass `gpu_expert_cache_mb=4096` to `Runtime.load` to cache cold split experts on GPU.
Pass `swift=True` to enable the Swift BF16 attention overlay on whole checkpoints.
