# HTTP Server (`lamq6 serve`)

## Overview

`lamq6 serve` runs an OpenAI- and Anthropic-compatible HTTP server.

> [!NOTE]
> `lamq6`'s optimisations target `Qwen4-35B-A3B` and `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B`) on Apple Silicon MLX.
>
> Other upstream model families run without these model-specific optimisations.

## Starting the Server

### Default Startup

Start the server with automatic hardware defaults:

```sh
lamq6 serve shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB
```

See [Hardware-Aware Defaults](cli.md#hardware-aware-defaults) for automatic memory, chunking, and context settings. See [macOS App and Service](macos-app.md) for `lamq6 service` and the menu bar app.

### External SSD Procedure (Recommended on 24 GB Macs)

Store model downloads and prompt caches on an external NVMe SSD to avoid internal drive wear:

1. Point Hugging Face storage to the external drive:
   ```sh
   export HF_HOME="/Volumes/ExternalNVMe/ai/huggingface"
   ```
2. Start the server with `--prompt-cache-dir` on the external drive:
   ```sh
   lamq6 serve shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB \
       --prompt-cache-dir "/Volumes/ExternalNVMe/ai/prompt-cache"
   ```
3. Optional: add `--model-id`, `--prompt-cache-gb`, `--ui`, or fallback sampling flags (`--reasoning-effort`, `--temp`, `--top-p`, `--top-k`).

### Example Request

```sh
curl http://127.0.0.1:5267/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
      "messages": [{"role": "user", "content": "What is 17 times 23?"}],
      "reasoning_effort": "low"
    }'
```

## Endpoints

### Inference APIs

- `POST /v1/chat/completions`: OpenAI Chat Completions API. Supports SSE streaming, `reasoning_content`, `tools`, `max_completion_tokens`, and the `developer` role.
- `POST /v1/responses`: OpenAI Responses API (Codex CLI).
- `POST /v1/messages`: Anthropic Messages API (Claude Code). Maps `developer` messages to `system`.

Tool calling supports `"tool_choice": "auto"` and `"none"`. Forced tool selection returns HTTP 400.

### Utility and UI Endpoints

- `GET /v1/models`: Return the active model ID and family alias (`Qwen4` or `Mistral5-Nano`) with `context_length` and reasoning metadata.
- `GET /health`: Return HTTP 503 while loading and HTTP 200 with `{"status": "ok"}` when ready.
- `GET /v1/status`: Return JSON with startup phase, download progress, active MLX memory, speed, capacity, and prompt cache usage. Split Qwen4 and streaming Mistral 5 Nano checkpoints also report expert LRU cache statistics.
- `GET /v1/capacity`: Return the active inference duty-cycle capacity percentage (`20` to `100` in `10%` steps).
- `POST /v1/capacity`: Update inference capacity live on loopback using `{"capacity": N}`. Lower values pace load without changing output.
- `POST /v1/cache/clear`: Clear saved disk prompt cache snapshots on loopback. Returns HTTP 409 when busy.
- `POST /apply-template`: Render chat messages with the model chat template.
- `POST /tokenize`: Convert input text to token IDs.
- `GET /`: Serve the built-in browser chat page when `--ui` is set.

When `--ui` is enabled, the browser page stores conversation history in session storage. Cross-origin API requests are rejected by default. Behind an HTTPS reverse proxy, preserve the `Host` header and disable response buffering.

## Prompt Caching

### In-Memory Cache

Set `--prompt-cache N` to keep up to `N` exact-prefix snapshots in unified memory. The default is `0`.

### Disk Prompt Cache

Set `--prompt-cache-dir PATH` to save incremental delta `.safetensors` snapshots across restarts.

Each snapshot stores target KV state, GDN and PLE recurrent state, and active drafter cache state. On Mistral 5 Nano, disk snapshots also persist compressed `LiveSympQE8KV` and `LiveSchurChol4KV` stores directly for sub-second long-context reloads. Cache keys track model weights, router mode, KV format, n-gram table, and drafter metadata. Changing `--context` or `LAMQ_QWEN4_GPU_EMBED` does not invalidate saved entries.

With the default `--prompt-cache 0`, the server reuses the active conversation's live KV state in place between turns. The hot slot retains up to four recurrent checkpoints for mid-turn prefix reuse. On a session switch, it frees that cache first to keep peak KV RAM near `1.0x`. Disk snapshots stage after generation completes and write on a background CPU thread.

### Compaction and Cleanup

- Delta chains compact to a new base snapshot after 8 hops.
- Compaction deletes superseded prefix chains from the same conversation. Other sessions and forks remain intact.
- Startup removes stale `.qwen4_*.tmp*` files and orphaned `.safetensors` or `.meta.json` files.
- Leaf-first LRU eviction enforces `--prompt-cache-gb`.

Prompt caching disables automatically when `LAMQ_API_KEY` is set or when `--host` is non-loopback.

## Server Options

### Networking and Identity

- `--host ADDR` (default: `127.0.0.1`): Set the bind address. Non-loopback binding requires `LAMQ_API_KEY`.
- `--port PORT` (default: `5267`): Set the TCP listen port.
- `--model-id ID` (default: model directory name): Set the primary model ID returned by `/v1/models`.

### Context and Prompt Cache

- `--context N` (default: `262144` for Qwen4, `131072` for Mistral 5 Nano): Set maximum prompt plus completion tokens. Overflow returns HTTP 400.
- `--max-tokens N` (default: remaining context): Set the completion limit when a request omits `max_tokens`.
- `--prompt-cache N` (default: `0`): Set in-memory prompt snapshots to retain (`0` to `8`).
- `--prompt-cache-dir PATH` (default: disabled): Set the disk prompt cache directory (loopback only).
- `--prompt-cache-gb N` (default: `20.0`): Set the maximum disk budget in GiB for `--prompt-cache-dir`.

### Generation and UI

- `--reasoning-effort LEVEL` (default: `medium`): Accepts `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`. `medium` maps to `high`. `xhigh` and `max` map to `xhigh`.
- `--no-repeat-guard`: Disable the tool-loop repetition guard (also controlled by `LAMQ_REPEAT_GUARD=0`).
- `--capacity N` (default: `100`): Set inference duty-cycle capacity (`20` to `100` in `10%` steps). Values below `100` pace GPU steps and lower thread QoS.
- `--no-warmup`: Skip startup kernel warmup.
- `--ui`: Enable the browser chat page at `/`.

See [CLI Reference](cli.md#common-cli-options) for shared model, KV, speculative decoding, and sampling options.
Use [`--gpu-expert-cache-mb`](cli.md#model-and-memory) on split checkpoints to cache cold routed experts in unified memory.

## Resource Limits and Security

- Maximum JSON request body size is 1 MiB.
- When the server is busy, new requests receive HTTP 503.
- At model load, the server sets `mx.set_cache_limit(512 MiB)` and wires Metal weights within the OS working-set limit.
- Under memory pressure or after large cold prefills, the server runs `gc.collect()` and `mx.clear_cache()`.
- Set `LAMQ_API_KEY` to require `Authorization: Bearer <key>` or `x-api-key: <key>` auth.
- Terminate TLS with a reverse proxy when exposing the server on a network.
- Loopback servers accept `*.ts.net` requests proxied by `tailscale serve` while keeping prompt caching enabled.
