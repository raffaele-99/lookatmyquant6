# CLI and Python API Reference

## Overview

`lamq6` is the command-line interface for local generation, interactive chat, and HTTP serving.

## Subcommands

- `lamq6 generate <model>`: Generate a single completion from `-p` or stdin.
- `lamq6 chat <model>`: Run an interactive multi-turn terminal session.
- `lamq6 serve <model>`: Start the HTTP server (see [HTTP Server](server.md)).
- `lamq6 service <action>`: Manage the macOS LaunchAgent background server (see [macOS App and Service](macos-app.md)).
- `lamq6 app`: Build, install, or launch the native macOS menu bar app (see [macOS App and Service](macos-app.md)).
- `lamq6 benchmark <model>`: Measure prefill and decode throughput for a prompt.
- `lamq6 info <model>`: Print checkpoint metadata without loading weights.

## Hardware-Aware Defaults

At model load, the runtime reads unified memory via `mlx.core.device_info()["memory_size"]`. It selects these defaults for `Qwen4-35B-A3B`:

| Parameter | < 28 GiB RAM (24 GB Mac) | >= 28 GiB RAM (32 GB+ Mac) | Override |
|---|---|---|---|
| BF16 embeddings (1.02 GB) | Streamed (`os.pread`) | GPU-resident | `LAMQ_QWEN4_GPU_EMBED` |
| Prefill chunk size | `256` to `1024` tokens | `256` to `1024` tokens | `--prefill-chunk N` |
| KV cache format | `q8_0` | `q8_0` | `--global-kv` |
| Native MTP on whole checkpoints | Enabled | Enabled | `--no-mtp`, `--draft-steps` |
| Native MTP on split checkpoints | Disabled | Disabled | `--mtp` |
| Server context limit | `262144` tokens | `262144` tokens | `--context N` |

### Prefill Chunk Size

The runtime uses adaptive chunks on Macs with MPP and at least 24 GiB of unified memory.
The runtime subtracts active MLX memory and pending KV allocations from the recommended Metal working set.
For split checkpoints, it reserves another 512 MiB for the cold expert cache and disk reads.

| Remaining space | Tokens per chunk |
|---|---:|
| At least 2 GiB | 1024 |
| At least 1280 MiB and below 2 GiB | 512 |
| Below 1280 MiB | 256 |

Other configurations use 256 tokens below 28 GiB and 512 tokens otherwise.
The automatic scheduler processes the final partial block separately.
Different chunk sizes can change floating-point rounding.
Set a fixed size for repeatable comparisons.

Below 28 GiB, prefill limits unused MLX buffers to 512 MiB for inputs of at least 256 tokens.
The runtime respects lower allocator limits and restores the previous limit after prefill.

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

# Interactive chat and checkpoint inspection
lamq6 chat "$MODEL"
lamq6 info "$MODEL"
```

If `-p` is omitted, `lamq6 generate` reads the prompt from stdin.

## Common CLI Options

### Model and Memory

- `--global-kv MODE` (default: `q8_0`): Set the KV cache format to `q8_0`, `bf16`, or `q4_0`.
- `--prefill-chunk N` overrides the [automatic prefill chunk size](#prefill-chunk-size).
- `--router-mode MODE`: Select `stock`, `balanced`, or `fast` routing for disk-streaming splits.
- `--full-table`: Use the 40.96 GB BF16 n-gram table instead of the 6.88 GB compact table.
- `--ple-table PATH_OR_REPO`: Override the n-gram table directory or Hugging Face repository.

### Speculative Decoding

- `--draft-steps N` sets a fixed draft length and disables [prompt lookup](architecture.md#prompt-lookup).
  Native MTP normally proposes three tokens per verification.
- `--no-mtp`: Disable the native MTP drafter on whole checkpoints.
- `--mtp`: Enable the native MTP drafter on disk-streaming splits.

### Vision

- `--image PATH`: Pass an image to the vision encoder.
- `--vision TIER`: Select vision precision (`2.5bpw`, `4.0bpw`, `5.5bpw`, or `bf16`).
- `--vision-mode MODE` (default: `auto`): Set vision weight residency (`auto`, `offload`, `stream`, `resident`, or `cpu`).

### Sampling and Output

- `--temp`, `--top-p`, `--top-k`, `--seed`: Control sampling (`--temp 0` is greedy).
- `--thinking`, `--raw`, `--system TEXT`: Control chat template rendering and system prompts.
- `--stats`, `--json`: Print throughput statistics or emit JSON output.

## Environment Variables

### Memory and KV

- `LAMQ_QWEN4_GPU_EMBED` (default: auto): Set `1` for GPU-resident embeddings (+1.02 GB). Set `0` to stream via `os.pread`.
- `LAMQ_GLOBAL_KV` (default: `q8_0`): Set the default KV format when `--global-kv` is omitted (`q8_0`, `bf16`, or `q4_0`).

### Kernels and Repacking

- `LAMQ_QWEN4_REPACK_DENSE` (default: `8`): Repack dense `rtr5`, `lm5`, `lm6`, and `lm8` linears to MLX Q8. Set `0` to disable.
- `LAMQ_QWEN4_REPACK_HC` (default: `8`): Repack hyper-connection linears (including MTP) to MLX Q8. Set `0` to disable.
- `LAMQ_QWEN4_REPACK_HEAD` (default: `0`): Keep `0` to leave `lm_head` in unpadded `DenseStage`.
- `LAMQ_QWEN4_FAST_T4` (default: `1`): Skip `T=2..8` to `16` dense padding. Set `0` for the padded path.
- `LAMQ_FORCE_MPP` (default: enabled): Set `0` to disable Metal 4 Neural Accelerator (MPP) MoE prefill.
- `LAMQ_M4_TUNE` (default: enabled): Set `0` to disable M4+ Metal kernel tuning.
- `LAMQ_FUSED_SDPA` (default: `1`): Set `0` to disable fused SDPA paths in the legacy Inkling backend.

### Speculative Drafting

- `LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS` (default: `10`): Frequency buckets scored during MTP drafting (`10` equals `65,812` rows). Set `0` for the full head.

## Python API

`Runtime` handles model loading, native MTP drafting, chat templates, and streaming generation:

```python
from runtime_mlx import Runtime

rt = Runtime.load("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB")
for chunk in rt.stream("Solve 3x + 4y = 31 and 5x - 2y = 17.", max_tokens=1536):
    print(chunk.text, end="", flush=True)
```

Pass `global_kv="bf16"` or `global_kv="q4_0"` to `Runtime.load` to override the `q8_0` default.
