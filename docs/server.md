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

- `GET /v1/models`: Return the active model ID, `context_length`, `vision_supported`, and reasoning metadata. Includes alias `Qwen4` or `Mistral5-Nano`. Returns an empty list when unloaded.
- `GET /health`: Return HTTP 200 with `{"status": "ok"}` when ready. Returns HTTP 503 with the active phase otherwise.
- `GET /v1/status`: Return lifecycle `phase`, `management_enabled`, `vision_supported`, download progress, MLX `memory`, `system_memory`, speed, capacity, and cache statistics.
- `POST /apply-template`: Render chat messages with the model chat template.
- `POST /tokenize`: Convert input text to token IDs.
- `GET /` and `GET /ui`: Serve `index.html` for the browser Web UI when `--ui` is set.
- `GET /ui/*`: Serve allowlisted static Web UI assets when `--ui` is set.

`GET /v1/status` reports `phase` values `starting`, `downloading`, `loading`, `warming_up`, `ready`, `unloading`, `unloaded`, or `error`.
It also reports model-normalised `reasoning_effort` and `available_reasoning_efforts`.
The `system_memory` field reports host physical RAM, swap usage, available bytes, and macOS VM pressure.
The `management_enabled` flag is `true` on loopback servers and `false` on non-loopback servers.
Split Qwen4 and streaming Mistral 5 Nano checkpoints also report `gpu_expert_cache` statistics.

### Management Endpoints

Read endpoints work on any authorised connection. Mutating management endpoints require loopback and return HTTP 403 otherwise.

- `GET /v1/catalog`: Return hardware info, `system_memory`, switch headroom, and curated or local models. Filter downloaded checkpoints with `?downloaded_only=true`.
- `POST /v1/model/load`: Validate options, storage mounts, and format before unloading, then load in the background. Returns HTTP 202.
- `POST /v1/model/unload`: Unload the active model and release MLX memory while keeping the server alive. Returns freed bytes and memory telemetry.
- `GET /v1/settings`: Return live settings, model-normalised `reasoning_effort`, `available_reasoning_efforts`, sampling overrides, model defaults, and cache status.
- `PATCH /v1/settings`: Apply live setting updates without reloading weights. Also accepts `POST /v1/settings`.
- `GET /v1/capacity`: Return the active inference duty-cycle capacity percentage (`20` to `100` in `10%` steps).
- `POST /v1/capacity`: Update inference capacity live on loopback using `{"capacity": N}`. Lower values pace load without changing output.
- `POST /v1/cache/clear`: Clear saved disk prompt cache snapshots on loopback, including when unloaded. Returns HTTP 409 when busy.

`POST /v1/model/load` requires `model`.
Optional load fields include `model_id`, `swift`, `preset`, `router_mode`, `context`, `global_kv`, `drafter`, and `allow_download`.
Uncached repositories return HTTP 400 unless `allow_download` is `true`.
Active generation, an active run, or a model transition causes `/v1/model/load` and `/v1/model/unload` to return HTTP 409.
While unloaded, inference routes return HTTP 503 with error type `model_unloaded`.

`PATCH /v1/settings` accepts `capacity`, `reasoning_effort`, `repeat_guard`, `temp`, `top_p`, `top_k`, `min_p`, `reset_sampling`, `max_tokens`, `seed`, and `context_length`.
Set an optional override field to `null` to restore the model default.
Set `reset_sampling` to `true` to clear all sampling overrides at once.

### Conversations API

These UI-agnostic REST endpoints persist chat threads in a local SQLite WAL database.
They work on any authorised connection, including while no model is loaded.

- `GET /v1/conversations`: List conversation summaries with pinned chats first, ordered by newest update, omitting `messages`. Supports `limit`, `offset`, and `q`.
- `POST /v1/conversations`: Create a persisted conversation and return HTTP 201 with the full record.
- `GET /v1/conversations/{id}`: Return one full conversation record, including `system_prompt` and `messages`.
- `PATCH /v1/conversations/{id}`: Partially update `title`, `pinned`, `messages`, `model_id`, `reasoning_effort`, `system_prompt`, or `tools_enabled`.
- `DELETE /v1/conversations/{id}`: Delete a stored conversation and return `{"deleted": true, "id": "..."}`.

`GET /v1/conversations` accepts `limit` from `1` to `200` with a default of `50`.
Pass `q` to filter conversations by `title` or `preview` substring.
The server derives `title` from the first user message when you omit an explicit title.
Each conversation holds up to 500 messages and 16 MiB of JSON.
The store uses short-lived SQLite connections with zero background threads.
By default, macOS stores conversations at `~/Library/Application Support/LookAtMyQuant-6/conversations.sqlite3`.
Override the database path with [`LAMQ_CHATS_DB`](cli.md#server-and-web-tools).

### Tools API

These UI-agnostic REST endpoints expose token-minimising web and local connector tools for chat clients and agents.
They run on an independent concurrency pool of 4 workers and work while unloaded.

- `GET /v1/tools`: Return tool availability, `connector` labels, `connectors` summary, `web_search_ready`, and `openai_tools`.
- `POST /v1/tools/execute`: Execute an enabled web, Mail, or Local Folders tool with `name`, `arguments`, and optional `call_id`.

`POST /v1/tools/execute` returns `call_id`, `name`, `ok`, `content`, `error`, and `details`.
Exceeding concurrent tool capacity returns HTTP 429.
Client disconnects trigger cooperative cancellation of active sockets and subprocesses.

`web_search` strips HTML and extra metadata into a compact JSON array of `{title, url, description}` entries.
`web_search` accepts `query`, `count`, `include_sites`, `exclude_sites`, and `operators`.
Set `count` from `1` to `20`, defaulting to `20`.
Configure search with [`LAMQ_SEARCH_BACKEND`](cli.md#server-and-web-tools), `BRAVE_SEARCH_API_KEY`, `BXS_SERVE_URL`, or `bxs` and `bx` binaries on `PATH`.
Subprocess search backends strip `LAMQ_API_KEY` and `BXS_SERVE_TOKEN` from child environments.

`web_fetch` uses a built-in HTTP client and stays available without search credentials.
It converts HTML to compact Markdown, rewrites GitHub `blob` links to raw URLs, and rejects binary payloads.
Both tools truncate output to `2,000` lines or `50 KiB`, whichever hits first.
SSRF checks block non-HTTP(S) schemes, URL credentials, local host suffixes, and non-public IPv4 or IPv6 ranges.
Blocked ranges include loopback, private, link-local, CGNAT, Tailscale, multicast, and IPv6 `::/96` addresses.
`web_fetch` pins connections to the validated IP with TLS SNI checks and re-validates up to 5 redirects.
Fetches cap wire reads at 5 MiB, decompressed output at 10 MiB, and total runtime at 30 seconds.

### Integrations API

These endpoints configure optional, read-only on-device connectors for Mail (IMAP) and Local Folders.
Configuration persists in `integrations.json` with `0o600` permissions beside `config.json`.
Override the file path with `LAMQ_INTEGRATIONS_PATH`.

- `GET /v1/integrations`: Return current Web search quota, Mail, and Local Folders settings. Stored passwords are never returned.
- `PATCH /v1/integrations`: Update Web monthly quota, Mail, or Local Folders settings on loopback. Also accepts `POST /v1/integrations`.
- `POST /v1/integrations/test`: Test Mail IMAP login or Local Folders readability on loopback.

Web search tracks monthly query usage in `web_usage.json` with `0o600` permissions beside `integrations.json`.
Override the usage file path with `LAMQ_WEB_USAGE_PATH`.
When the Brave Search API returns positive monthly rate-limit headers, the tracker reflects live Brave counts automatically.

Mail defaults to Proton Mail Bridge on `127.0.0.1:1143` using `STARTTLS`.
Mail opens mailboxes read-only with `EXAMINE` and reads messages with `BODY.PEEK[]`.
Remote IMAP hosts always require TLS with certificate verification.
Local Folders is disabled by default and restricts reads to allowlisted directories.
Enabled connectors expose `mail_list_folders`, `mail_search`, `mail_read`, `files_search`, and `files_read` through `/v1/tools`.

### Resumable Runs API

These UI-agnostic REST endpoints run multi-round agent turns in the background, detached from client sockets.
Each run persists progress to SQLite at startup, after each tool round, and on completion.

- `POST /v1/conversations/{id}/runs`: Start a background multi-round run and return HTTP 202 with its initial snapshot.
- `GET /v1/conversations/{id}/runs/active`: Return `{"active_run": ...}` with the active run snapshot, or `null` when idle.
- `GET /v1/runs/{run_id}`: Return a live or recently finished run snapshot with `status`, `seq`, `answer`, `reasoning`, `steps`, and `usage`.
- `GET /v1/runs/{run_id}/events`: Stream chunked SSE events from `?after=N` or `Last-Event-ID`. Client disconnect never cancels the run.
- `POST /v1/runs/{run_id}/cancel`: Request cooperative cancellation of an active run. Calls on finished runs are idempotent.

`POST /v1/conversations/{id}/runs` accepts a `prompt` of up to 524,288 characters and optional `attachments`.
You may omit `prompt` or leave it empty when `attachments` is non-empty.
Each turn accepts up to 8 attachments with `kind` set to `image` or `text`.
Image attachments require base64 `png`, `jpeg`, `webp`, or `gif` data URLs on a vision-capable model.
Text attachments accept up to 256 KiB of UTF-8 text and inject as `<file>` blocks.
Optional fields include `model`, `reasoning_effort`, `max_tokens`, `system_prompt`, `tools_enabled`, `use_tools`, `tools`, `enabled_connectors`, `rewind_to_turn`, `attachments`, and sampling overrides.
Pass `enabled_connectors` with any subset of `web`, `mail`, and `folders` to scope tools per run.
Set `rewind_to_turn` to a turn index to truncate later turns atomically before starting the run.
Out-of-range `rewind_to_turn` values return HTTP 400.
Rewinding to turn `0` refreshes an unlocked auto-title from the new prompt.
Sampling overrides accept `temperature`, `top_p`, `top_k`, `min_p`, and `seed`.
When tools are enabled, the server executes up to 8 tool rounds before producing the final reply.
`GET /v1/conversations` adds `active_run_id` and `has_active_run` to each summary item.
`GET /v1/conversations/{id}` includes `active_run` with the active snapshot or `null`.

`GET /v1/runs/{run_id}/events` emits ordered `run_started`, `snapshot`, `delta`, `tool_start`, `tool_result`, `usage`, and terminal events.
Terminal event types are `done`, `cancelled`, and `error`.
Pass `?after=N` or `Last-Event-ID` to resume after sequence `N` without missing events.
Each run keeps a bounded 2,048-event ring.
When a subscriber joins late or falls behind the ring, the stream sends a `snapshot` event first.
Idle streams send `: keepalive` comments every 10 seconds.
The server keeps the latest 8 finished runs in memory.
Each finished run compacts its event ring once all subscribers detach.

Only one background run executes at a time.
Starting a run while unloaded returns HTTP 503.
Starting a run while another run, direct generation, or a model transition is active returns HTTP 409.
While a run is active, `/v1/model/load`, `/v1/model/unload`, and `/v1/cache/clear` return HTTP 409.
Deleting a conversation or patching its `messages` field during an active run also returns HTTP 409.

### Web UI

Pass `--ui` to mount the built-in Web UI at `/`, `/ui`, and `/ui/*`.
Static responses allowlist extensions inside `runtime_mlx/server/ui/` and block traversal, hidden files, and external symlinks.
Asset responses set strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, and `Cache-Control: no-cache` headers.
Static UI routes skip API key checks so the browser can prompt for `LAMQ_API_KEY`.

Besides streaming chat, the Web UI includes four drawers:

- **Chats:** Browse, search, rename, delete, and resume persistent cross-device conversations backed by `/v1/conversations`.
- **Models:** Browse curated and local checkpoints, check unified memory fit, load or switch models, and unload weights.
- **System Memory:** Monitor host physical RAM, swap usage, macOS VM pressure, MLX memory, and switch headroom.
- **Settings:** Adjust live capacity, reasoning effort, repeat guard, sampling overrides, context limit, chat preferences, and disk prompt cache.

The composer includes inline controls for the active model, per-chat reasoning effort, and web search or fetch.
Chat turns execute as server-managed background runs via `/v1/conversations/{id}/runs`.
The browser reattaches automatically across reloads, tab switches, and devices.
If runs are unavailable, the browser falls back to `/v1/chat/completions` and `/v1/tools/execute` for up to 6 rounds.
Each turn shows collapsible tool-call disclosures with queries, fetched URLs, and result previews.
On touch devices, edge swipes open the Chats drawer and drawer swipes dismiss open panels.
Row swipes inside the Chats drawer reveal rename and delete actions.

Chats persist in SQLite across devices and reloads.
The browser falls back to `sessionStorage` if `/v1/conversations` is unavailable.
Drafts, chat preferences, and optional API keys stay in `sessionStorage`.
Theme and active chat ID persist in `localStorage`.
When `management_enabled` is `false`, mutating management controls stay disabled while chat and read-only telemetry remain active.
With `tailscale serve`, a loopback server with `--ui` provides remote browser chat and management across a tailnet.

## Prompt Caching

### In-Memory Cache

Set `--prompt-cache N` to keep up to `N` exact-prefix snapshots in unified memory. The default is `0`.

### Disk Prompt Cache

Set `--prompt-cache-dir PATH` to save incremental delta `.safetensors` snapshots across restarts.

Each snapshot stores target KV state, GDN and PLE recurrent state, and active drafter cache state. On Mistral 5 Nano, disk snapshots also save compressed live KV caches. Cache keys track model weights, router mode, KV format, n-gram table, and drafter metadata. Changing `--context` or `LAMQ_QWEN4_GPU_EMBED` does not invalidate saved entries.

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
- `--ui`: Enable the browser chat and management Web UI at `/` and `/ui/*`.

See [CLI Reference](cli.md#common-cli-options) for shared model, KV, speculative decoding, and sampling options.
Use [`--gpu-expert-cache-mb`](cli.md#model-and-memory) on split checkpoints to cache cold routed experts in unified memory.

## Resource Limits and Security

- Maximum JSON request body size is 1 MiB. `/v1/conversations` and run creation allow 16 MiB, while `/v1/tools/execute` allows 64 KiB.
- When the server is busy, new requests receive HTTP 503.
- At model load, the server sets `mx.set_cache_limit(512 MiB)` and wires Metal weights within the OS working-set limit.
- Under memory pressure or after large cold prefills, the server runs `gc.collect()` and `mx.clear_cache()`.
- Set `LAMQ_API_KEY` to require `Authorization: Bearer <key>` or `x-api-key: <key>` auth.
- Terminate TLS with a reverse proxy when exposing the server on a network.
- Behind an HTTPS reverse proxy, preserve the `Host` header and disable response buffering.
- Loopback servers accept `*.ts.net` requests from loopback `tailscale serve` proxies when `Tailscale-User-Login` or `X-Forwarded-Proto: https` is present.
- Malformed or unforwarded `.ts.net` `Host` headers receive HTTP 403.
- Loopback servers behind `tailscale serve` keep loopback management enabled. Prompt caching stays enabled unless `LAMQ_API_KEY` is set.
- Requests with an `Origin` header receive HTTP 403 unless `--ui` is set.
- With `--ui`, `Origin` must match the `Host` header, port, and scheme. Loopback uses `http`, while `*.ts.net` and proxies use `https`.
- When `Origin` is present, any `Sec-Fetch-Site` header must equal `same-origin`. Safari `Origin: null` requests pass only with `Sec-Fetch-Site: same-origin`.
- On API routes without `Origin`, `Sec-Fetch-Site` values other than `same-origin` or `none` receive HTTP 403.
- Non-loopback servers require `LAMQ_API_KEY` and reject mutating management routes with HTTP 403.
