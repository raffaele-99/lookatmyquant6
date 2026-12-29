# HTTP Server (`lamq6 serve`)

## Overview

`lamq6 serve` provides OpenAI and Anthropic inference APIs, model management, and telemetry.
For browser access, connect the separate [raffaele-99/chat](https://github.com/raffaele-99/chat) client to `http://127.0.0.1:5267`.

> [!NOTE]
> `lamq6`'s optimisations target `Qwen4-35B-A3B` and `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B`) on Apple Silicon MLX.
>
> Other upstream model families run without these model-specific optimisations.

## Starting the Server

### Default Startup

Start the server with [hardware-aware defaults](cli.md#hardware-aware-defaults).

```sh
lamq6 serve shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB
```

Clients can check [server status](#status-and-models) while the model loads.
For background operation, see [macOS App and Service](macos-app.md).

### External SSD Procedure

Store model downloads and the disk prompt cache on an external SSD to reduce internal drive wear.

1. Mount the SSD and open a terminal in its root directory.
2. Set the storage paths in that terminal.

   ```sh
   SSD="$PWD"
   export HF_HOME="$SSD/lamq6/huggingface"
   ```

3. Start the server with the disk prompt cache on the same SSD.

   ```sh
   lamq6 serve shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB \
       --prompt-cache-dir "$SSD/lamq6/prompt-cache"
   ```

### Example Request

Send the request from a second terminal when the server reports `ready`.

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

- Use `POST /v1/chat/completions` or `POST /chat/completions` for OpenAI Chat Completions.
  The API supports `reasoning_content`, `tools`, `max_completion_tokens`, and the `developer` role.
- Use `POST /v1/responses` or `POST /responses` for OpenAI Responses clients such as Codex CLI.
- Use `POST /v1/messages` or `POST /messages` for Anthropic Messages clients such as Claude Code.
- Use `POST /apply-template` to render messages with the model's chat template.
- Use `POST /tokenize` to convert `content` to token IDs.

Set `stream` to `true` for server-sent events (SSE) on the three generation APIs.
Set `stream_options.include_usage` to `true` for usage statistics in a Chat Completions stream.
Set `tool_choice` to `auto` or `none`.
The server rejects forced tool selection with HTTP 400.
The client executes any requested tools and supplies the results in the next request.

### Status and Models

- `GET /health` returns HTTP 200 with `{"status": "ok"}` when ready.
  Otherwise, it returns HTTP 503 with the current phase.
- `GET /v1/models` lists the active model ID, aliases, `context_length`, `vision_supported`, and reasoning options.
  The list stays empty when no model is loaded.
- `GET /v1/status` reports the current `phase`, download progress, active requests, and generation speed.
  It also reports `vision_supported`, `reasoning_effort`, `available_reasoning_efforts`, `active_profile`, and `management_enabled`.

The `phase` field can contain `starting`, `downloading`, `loading`, `warming_up`, `ready`, `unloading`, `unloaded`, or `error`.
The `memory` field reports MLX allocations.
The `system_memory` field reports host RAM, swap usage, available bytes, and macOS memory pressure.
Use `prompt_cache` and `gpu_expert_cache` to monitor cache usage.

### Management Endpoints

Any authorised client can read the management endpoints.
Servers bound to loopback report `management_enabled: true`.
Other servers reject management changes with HTTP 403.

- `GET /v1/catalog` lists available checkpoints, hardware information, and memory available for switching models.
  Add `?downloaded_only=true` to list local checkpoints.
- `POST /v1/model/load` validates the model, options, and storage before unloading the current model.
  The server returns HTTP 202 and loads the new model in the background.
- `POST /v1/model/unload` releases the model and reports the freed bytes.
  The HTTP server stays available.
- `GET /v1/settings` reports live settings, model defaults, sampling overrides, and cache status.
- `PATCH /v1/settings` and `POST /v1/settings` apply live changes without reloading weights.
- `GET /v1/profiles` lists [saved profiles](#saved-profiles) and reports `active_profile`.
- `POST /v1/profiles` saves or updates a named profile in shared configuration.
- `POST /v1/profiles/<id>/apply` applies a saved profile and reloads the model in the background.
- `DELETE /v1/profiles/<id>` removes a saved profile.
- `GET /v1/capacity` returns the current inference duty cycle as a percentage.
- `POST /v1/capacity` accepts `{"capacity": N}` with the same values as [`--capacity`](#generation).
- `POST /v1/cache/clear` deletes saved disk prompt cache snapshots, even with no model loaded.
  The server returns HTTP 409 during active generation.

#### Model Changes

Specify `model` in each load request.
Optional fields include `model_id`, `swift`, `preset`, `router_mode`, `context`, `global_kv`, `global_sparse_k`, `ane_prefill`, `drafter`, and `allow_download`.
Set `allow_download` to `true` for uncached repositories.
Otherwise, the server rejects uncached repositories with HTTP 400.

Load and unload requests return HTTP 409 during generation or a model transition.
While unloaded, inference requests return HTTP 503 with error type `model_unloaded`.

#### Live Settings

Send only the fields you want to change.

- Adjust `capacity`, `reasoning_effort`, or `repeat_guard`.
- Set `temp`, `top_p`, `top_k`, or `min_p` to override sampling defaults.
- Set `reset_sampling` to `true` to clear all four sampling overrides.
- Set `max_tokens`, `seed`, or `context_length` to override generation defaults.

Set an optional numeric override to `null` to restore its default.

#### Saved Profiles

Profiles store model, drafter, reasoning, and sampling settings in shared configuration.
Built-in defaults provide `Chat` (`mtp` with sampled settings) and `Coding` (`dflash2` with greedy settings).

- Set `from_current` to `true` in `POST /v1/profiles` to snapshot active server settings.
- Applying a profile returns HTTP 202 and reloads weights when required.
- Set `allow_download` to `true` when applying a profile whose checkpoint is not cached locally.
- Profile apply and delete requests return HTTP 409 during active generation or model transitions.

## Prompt Caching

The server disables prompt caching when you set `LAMQ_API_KEY` or bind to a non-loopback address.

### In-Memory Cache

Use `--prompt-cache N` to retain up to `N` exact-prefix snapshots in unified memory.
The range is `0` to `8`.
The default is `0`.

### Disk Prompt Cache

Specify `--prompt-cache-dir PATH` to save incremental `.safetensors` snapshots across restarts.
The disk prompt cache stays off until you select a directory.
Set `--prompt-cache-gb N` to change the default 20 GiB budget.

Snapshots store target KV state, recurrent state, and active drafter state.
Mistral 5 Nano snapshots also retain compressed live KV data.
Cache keys track weights, router mode, KV format, n-gram table, and drafter metadata.
Changes to `--context` or `LAMQ_QWEN4_GPU_EMBED` preserve saved entries.

With `--prompt-cache 0` and a disk prompt cache, Qwen4 reuses live KV state between matching requests.
It retains up to four recurrent checkpoints for prefix reuse.
When the prefix changes, Qwen4 releases the old cache before loading a different snapshot.
A CPU thread writes staged snapshots after generation.

### Compaction and Cleanup

- The server compacts delta chains into a new base snapshot after eight hops.
- Compaction deletes superseded prefix chains and keeps other branches intact.
- Startup removes stale `.qwen4_*.tmp*` files and orphaned `.safetensors` or `.meta.json` files.
- Leaf-first LRU eviction enforces the disk budget.

## Server Options

### Networking and Identity

- Set `--host ADDR` to change the bind address from `127.0.0.1`.
- Set `--port PORT` to change the TCP port from `5267`.
- Set `--model-id ID` to replace the default model name in `/v1/models`.

### Context and Prompt Cache

- Set `--context N` to limit the total prompt and completion tokens.
  See [Hardware-Aware Defaults](cli.md#hardware-aware-defaults) for each model's limit.
  The server rejects oversized prompts with HTTP 400.
- Set `--max-tokens N` to limit completion length if the request omits a limit.
  The default uses the remaining context.
- See [Prompt Caching](#prompt-caching) for `--prompt-cache`, `--prompt-cache-dir`, and `--prompt-cache-gb`.

### Generation

- Set `--reasoning-effort LEVEL` to select a default reasoning level.
  The default is `medium`.
- Use `--no-repeat-guard` to disable the tool-loop repetition guard.
- Set `--capacity N` to limit inference duty cycle from 20% to 100% in 10% steps.
  Values below the 100% default slow GPU steps and lower thread priority.
- Use `--no-warmup` to skip kernel warmup.

The server maps reasoning levels to the active model's chat template.

| Requested level | Qwen4 | Mistral 5 Nano | Muse Glimmer 1.5 |
|---|---|---|---|
| `none`, `off` | `off` | `low` | `off` |
| `minimal`, `low` | `low` | `low` | `low` |
| `medium`, `high` | `high` | `high` | `medium`, `high` |
| `xhigh`, `max` | `xhigh` | `max` | `high` |

See [Common CLI Options](cli.md#common-cli-options) for model, KV, speculative decoding, and sampling controls.

## Resource Limits and Security

### Request Limits

- The base JSON body limit is 1 MiB.
  Qwen4 and Mistral 5 Nano generation requests allow additional space for a base64-encoded 32 MiB image.
- Settings updates and model load requests accept up to 16 KiB.
- Capacity updates and model unload requests accept up to 4 KiB.
- New inference requests return HTTP 503 when the server has no free generation slots.
- The Qwen4 loader limits the MLX allocation cache to 512 MiB.
- Memory pressure or large cold prefills trigger `gc.collect()` and `mx.clear_cache()`.

### Authentication and Proxies

- Set `LAMQ_API_KEY` before binding to a non-loopback address.
- With authentication enabled, send `Authorization: Bearer <key>` or `x-api-key: <key>` on every request.
- Use a reverse proxy for TLS and disable response buffering for SSE.
- Requests containing an `Origin` header receive HTTP 403.
- If present, `Sec-Fetch-Site` must be `same-origin` or `none`.

### Tailscale Serve

Loopback servers accept a forwarded `*.ts.net` host from a loopback proxy.
Preserve the `Host` header and supply either `Tailscale-User-Login` or `X-Forwarded-Proto: https`.
Malformed or unforwarded tailnet hosts return HTTP 403.
A loopback proxy retains management access.
Limit tailnet access to clients you trust to change models and settings.
