# macOS Menu Bar App and Background Service

## Overview

LookAtMyQuant-6 provides two macOS management layers on top of `lamq6 serve`.

- **Menu Bar App (`LookAtMyQuant-6.app`):** A native SwiftUI and AppKit application for starting, stopping, and monitoring local `Qwen4-35B-A3B` and `Mistral 5 Nano` serving.
- **Background Service (`lamq6 service`):** A user `launchd` LaunchAgent manager for headless background serving and start-on-login.

Both layers share one JSON configuration file and one log file. Changes made in either the app or the CLI sync automatically.

See [HTTP Server](server.md) for API routes, [Qwen4-35B-A3B](qwen4-35b-a3b.md), and [Mistral 5 Nano](mistral5-nano.md) for checkpoint details.

## Requirements

- Apple Silicon Mac with macOS 14 or newer.
- Working `lamq6` Python environment installed in `.venv` or on `PATH`.
- Xcode Command Line Tools or Xcode for building `LookAtMyQuant-6.app` from source.

## Installation

### Build and Launch With `lamq6 app`

Run one command to build, install, and open the menu bar app:

```sh
lamq6 app --build --install
```

The command compiles a native `arm64` release binary and generates the application icon. It signs the bundle and copies it to `~/Applications/LookAtMyQuant-6.app`. It also writes the active `lamq6` executable path to the shared configuration file.

Use these flags to adjust installation behaviour:

- `--build`: Rebuild `macos/dist/LookAtMyQuant-6.app` from `macos/`.
- `--install`: Install the bundle into `~/Applications/LookAtMyQuant-6.app`.
- `--system`: Install into `/Applications/LookAtMyQuant-6.app` instead of `~/Applications/`.
- `--no-open`: Build or install without launching the app.

### Build Directly With the Shell Script

You can also invoke the packager script directly from the repository:

```sh
bash macos/build_app.sh --install
```

Set `CODESIGN_IDENTITY` before running `build_app.sh` to sign with a Developer ID certificate. When unset, the script applies an ad-hoc signature.

## Onboarding

On first launch, the app opens a three-step onboarding wizard.

### Step 1: Hardware-Aware Model Recommendation

The app detects the Apple Silicon chip and total unified memory. It highlights the recommended `Qwen4-35B-A3B` checkpoint for your Mac:

| Mac Unified Memory | Recommended Checkpoint | Peak RAM (GB) | Compact Disk (GB) | Router Mode |
|---|---|---:|---:|---|
| 32 GB or more | `Qwen4-35B-A3B-LookAtMyQuant-18.6GB` | 18.57 | 26.49 | None |
| 24 GB | `Qwen4-35B-A3B-LookAtMyQuant-14.0GB` | 14.02 | 21.94 | None |
| 16 GB to 18 GB | `Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB` | 3.50 | 19.93 | `balanced` |
| Under 16 GB | `Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB` | 3.50 | 19.93 | `fast` |

The `11.8GB` whole checkpoint and the `5.3-17.5GB` split checkpoint remain selectable in the onboarding list and in Settings. Select **Stock** or **Swift** to use standard quantised weights or the [Swift BF16 attention overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay) on whole checkpoints.

### Step 2: Storage Location and SSD Safety

The app scans mounted external drives under `/Volumes/` and displays free space for each drive.

- Select an external NVMe drive for Hugging Face weights whenever possible.
- Selecting the internal SSD requires explicit confirmation in the wizard.
- Disk prompt caching starts disabled by default so internal storage does not grow silently.

### Step 3: Download and Load

Click **Download & Load** or **Load Model** to begin. The progress view tracks download bytes, weight loading, and Metal kernel warmup. Once ready, click **Open Chat** or **Copy API URL**. Click **Finish Later** to keep the app in the menu bar without loading a model.

## Menu Bar App

### Menu Bar Icon and Popover

The menu bar app starts with no model loaded by default so idle unified memory stays free. Left-click the menu bar icon to open the popover. Right-click the icon for a quick action menu.

The popover displays live model controls and telemetry:

- **Status badge:** Shows `Unloaded`, `Starting`, `Downloading`, `Loading`, `Warming Up`, `Ready`, `Busy`, `Drive Unplugged`, or `Error`.
- **Model lifecycle buttons:** Click **Load Model** to start serving. Click **Unload Model** to free RAM or **Reload** to restart.
- **Active model card:** Displays model name, context limit, KV precision, MTP badge, and recent generation speed.
- **Unified memory bar:** Shows `Unloaded` at zero model RAM, or active MLX memory against total unified memory.
- **Disk prompt cache row:** Shows used space, snapshot count, and a quick clear button when enabled.
- **Capacity slider:** Adjust inference duty cycle live from `20%` to `100%` in `10%` steps without reloading the model.
- **Tailscale toggle:** Expose the local server over private HTTPS with `tailscale serve` and copy the tailnet `/v1` URL.
- **Quick actions:** Open the browser chat page, copy the `/v1` API URL, or switch between Stock, Swift, and checkpoint sizes.

### Settings Window

Open Settings from the popover footer to customise behaviour across five tabs:

- **General:** Control Start at Login via `SMAppService`, opt-in auto-load on launch, and background LaunchAgent mode. Set host, port, browser UI, and the `lamq6` binary path.
- **Models:** Switch between Qwen4 (`Stock` or `Swift`) and Mistral 5 Nano editions. Check hardware-fit badges, presets, and local folders. Toggle FullTable, reasoning effort, and KV precision.
- **Storage & Cache:** Pick drives for Hugging Face downloads and the optional disk prompt cache. Set the cache budget, clear snapshots, and enable disconnect protection.
- **Connect Clients:** Copy setup commands for Claude Code, Codex CLI, OpenAI Python, `curl`, and the browser chat URL.
- **Logs:** Stream the tail of `server.log`, filter lines, copy log text, or reveal the log file in Finder.

### External-Drive Disconnect Protection

Any path configured under `/Volumes/` must point to a mounted volume before startup proceeds. Both the app and `lamq6 service` verify actual mount points using OS mount checks. If a configured external drive is unplugged, startup stops with a warning instead of writing to internal storage.

With external-drive protection enabled, startup also blocks internal SSD storage paths. Select an external drive or disable the guard to proceed.

## Background Service (`lamq6 service`)

Power users and headless setups can manage the server directly with `launchd`.

### Quick Setup

Install the LaunchAgent and start the server:

```sh
lamq6 service install --start-on-login --start
```

To store model weights and disk prompt cache snapshots on an external drive:

```sh
lamq6 service install \
    --hf-home "/Volumes/ExternalSSD/lamq6/huggingface" \
    --prompt-cache-dir "/Volumes/ExternalSSD/lamq6/prompt-cache" \
    --prompt-cache-gb 20 \
    --start-on-login --start
```

### Subcommands

- `lamq6 status`: Shortcut for `lamq6 service status`. Pass `-w` to live-watch or `--json` for machine output.
- `lamq6 service status`: Show server state, manager, memory, speed, Tailscale status, and prompt cache usage.
- `lamq6 service start` (`load`): Start the server via LaunchAgent if installed, or detached in the background.
- `lamq6 service stop` (`unload`): Stop the running server cleanly, whether managed by the menu bar app, LaunchAgent, or CLI.
- `lamq6 service restart` (`reload`): Stop and restart the active server cleanly.
- `lamq6 service config` (`set`): View or update shared settings without installing a LaunchAgent. Pass `--reload` to restart.
- `lamq6 service capacity [N]`: View or live-update inference capacity (`20` to `100`) without reloading the model.
- `lamq6 service tailscale [status|on|off]`: View or toggle private Tailscale Serve HTTPS proxying without restarting the server.
- `lamq6 service install`: Save shared configuration and install the user LaunchAgent plist.
- `lamq6 service uninstall`: Stop the service and delete the LaunchAgent plist. Downloaded models and configuration remain intact.
- `lamq6 service logs`: Print recent log lines. Pass `-f` to follow new lines or `-n N` to set line count.
- `lamq6 service cache-clean`: Delete saved disk prompt cache snapshots via HTTP when running or directly when stopped.
- `lamq6 service hardware`: Emit JSON with detected chip, unified memory, recommended checkpoint, mounted volumes, and local downloads.

### Config and Install Options

- `--model MODEL`: Set a tier shorthand (`18.6gb`, `14gb`, `11.8gb`, `5.3gb`, `3.5gb`, `nano-24gb`, `nano-32gb`, `nano-38gb`), repo, or local path.
- `--model-id ID`: Set the API model identifier returned by `/v1/models`.
- `--host ADDR`: Set the bind address. The default is `127.0.0.1`.
- `--port PORT`: Set the listen port. The default is `5267`.
- `--context N`: Set the context token limit. The default is `262144`.
- `--global-kv MODE`: Select `q8_0`, `q4_0`, or `bf16`.
- `--reasoning-effort LEVEL`: Select `off`, `low`, `medium`, `high`, or `xhigh`.
- `--router-mode MODE`: Select `stock`, `balanced`, or `fast` for split checkpoints.
- `--gpu-expert-cache-mb MB`: Set the dynamic GPU LRU expert cache budget in MiB for split checkpoints. The default is `0`.
- `--drafter MODE`: Select the speculative drafter (`auto`, `mtp`, `dflash2`, `none`, path, or repo).
- `--full-table` / `--no-full-table`: Enable or disable the 40.96 GB BF16 n-gram table.
- `--swift` / `--no-swift`: Enable or disable the Swift BF16 attention overlay on whole checkpoints.
- `--preset MODE`: Set Mistral 5 Nano residency preset (`auto`, `all`, `24gb_mac`, `24gb`, `16gb`, or `12gb`).
- `--cache-gb GB`: Override the Mistral 5 Nano expert LRU cache budget in decimal GB.
- `--capacity N`: Set inference duty-cycle capacity (`20` to `100` in `10%` steps). The default is `100`.
- `--hf-home PATH`: Set the Hugging Face download directory.
- `--prompt-cache-dir PATH`: Opt in to a disk prompt cache directory. Disabled by default.
- `--prompt-cache-gb N`: Set the disk prompt cache budget in GiB. The default is `20.0`.
- `--require-external-volume` / `--no-require-external-volume`: Enforce external-drive mount checks before starting.
- `--ui` / `--no-ui`: Enable or disable the browser chat page at `/`.
- `--start-on-login` / `--no-start-on-login`: Set LaunchAgent `RunAtLoad`.
- `--start`: Start the service immediately after installation.

## Shared Paths

Both `LookAtMyQuant-6.app` and `lamq6 service` use standard macOS user directories:

- **Shared config:** `~/Library/Application Support/LookAtMyQuant-6/config.json`
- **Server log:** `~/Library/Logs/LookAtMyQuant-6/server.log`
- **LaunchAgent plist:** `~/Library/LaunchAgents/com.lookatmyquant.lamq6.plist`

Startup rotates `server.log` to `server.log.1` when the log exceeds 20 MiB.

The LaunchAgent runs with `KeepAlive` set to `SuccessfulExit: false`. Crashes restart automatically, while manual stops and disconnected-drive exits stay stopped.

## Telemetry Endpoints

`lamq6 serve` binds its HTTP listener before model download and weight loading begin. This design lets clients and the menu bar app monitor startup progress live.

- `GET /health`: Returns HTTP 503 with the current startup phase while loading. Returns HTTP 200 with `{"status": "ok"}` once ready.
- `GET /v1/status`: Returns JSON with lifecycle phase, download byte progress, and model settings. Also reports active MLX memory, generation speed, capacity, and prompt cache usage.
- `GET` / `POST /v1/capacity`: Reads or updates live inference capacity (`20` to `100` in `10%` steps). Loopback only.
- `POST /v1/cache/clear`: Deletes saved disk prompt cache snapshots and resets the cache index. Loopback only. Returns HTTP 409 when a generation request is active.

See [HTTP Server](server.md#resource-limits-and-security) for authentication and loopback security rules.
