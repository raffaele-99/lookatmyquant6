# macOS Menu Bar App and Background Service

## Overview

Use the native `LookAtMyQuant-6.app` to start, stop, and monitor local inference.
Use `lamq6 service` to manage the server through a per-user `launchd` LaunchAgent.
Both use the same [configuration and log files](#shared-paths).

See [HTTP Server](server.md) for API routes.
See [Qwen4-35B-A3B](qwen4-35b-a3b.md) and [Mistral 5 Nano](mistral5-nano.md) for checkpoint details.

## Requirements

- Apple Silicon Mac with macOS 14 or newer.
- Working `lamq6` Python environment installed in `.venv` or on `PATH`.
- Xcode Command Line Tools or Xcode for building `LookAtMyQuant-6.app` from source.

## Installation

### Build and Launch With `lamq6 app`

Build, install, and open the menu bar app with the CLI.

```sh
lamq6 app --build --install
```

The command compiles a native `arm64` release binary and generates the application icon. It signs the bundle and copies it to `~/Applications/LookAtMyQuant-6.app`. It also writes the active `lamq6` executable path to the shared configuration file.

Choose the installation options you need.

- `--build`: Rebuild `macos/dist/LookAtMyQuant-6.app` from `macos/`.
- `--install`: Install the bundle into `~/Applications/LookAtMyQuant-6.app`.
- `--system`: Install into `/Applications/LookAtMyQuant-6.app` instead of `~/Applications/`.
- `--no-open`: Build or install without launching the app.

### Build Directly With the Shell Script

To use the packaging script directly, run this command from the repository root.

```sh
bash macos/build_app.sh --install
```

Set `CODESIGN_IDENTITY` before running `build_app.sh` to sign with a Developer ID certificate. When unset, the script applies an ad-hoc signature.

## Onboarding

On first launch, the app opens a three-step onboarding wizard.

### Step 1. Choose a Model

The app detects your Apple Silicon chip and total unified memory.
It recommends a stock Qwen4 checkpoint for your Mac.

| Unified memory | Qwen4 checkpoint | Router mode |
|---|---|---|
| 20 GB or more | `11.8GB` | None |
| 15 GB to under 20 GB | `3.5-17.1GB` | `balanced` |
| Under 15 GB | `3.5-17.1GB` | `fast` |

The default configuration and its Chat and Coding profiles use the `11.8GB` [Qwen4 checkpoint](qwen4-35b-a3b.md#checkpoints).
The app marks cached catalogue models as **Downloaded** under **Hugging Face**.
Use **On This Mac** for custom folders and other local checkpoints.
Choose **Stock** for standard weights or **Swift** for the [BF16 overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay) on whole checkpoints.
For Mistral 5 Nano, choose a [residency preset](mistral5-nano.md#shortcut-moe-ssd-streaming).

### Step 2. Choose Storage

The app displays available space on each mounted external drive.

- Select an external NVMe drive for Hugging Face weights whenever possible.
- Selecting the internal SSD requires explicit confirmation in the wizard.
- The disk prompt cache stays off by default.

### Step 3. Download and Load

1. Click **Download & Load** or **Load Model**.
2. Wait for the download, weight loading, and Metal kernel warmup to finish.
3. Click **Copy API URL** to copy the server's `/v1` address.
4. Click **Done**.

To complete setup without loading a model, click **Finish Later**.

## Menu Bar App

### Menu Bar Icon and Popover

The app starts without loading a model by default.
Click the menu bar icon to open the popover.
Right-click the icon for a quick action menu.

- Select a checkpoint and choose **Load Model**, **Unload Model**, or **Reload**.
- Switch between [saved profiles](server.md#saved-profiles) directly from the popover.
- Check the status badge, model settings, and recent generation speed.
- Compare active MLX memory with total unified memory.
- Check disk prompt cache usage or click **Clear** to remove snapshots.
- Adjust **Capacity** to change the [inference duty cycle](server.md#generation) without reloading the model.
- Use **Copy API URL** to connect a local client.
- Use **Tailscale** to manage [private HTTPS access](server.md#tailscale-serve) and copy the tailnet API URL.

### Settings Window

Open **Settings** from the popover footer.

- Use **General** to configure login, automatic model loading, and background operation.
  Set the server host, port, and `lamq6` executable path here.
- Use **Models** to select a model, manage [saved profiles](server.md#saved-profiles), check memory requirements, and adjust generation settings.
- Use **Storage** to select download and disk prompt cache directories.
  Adjust the cache budget or enable disconnect protection.
- Use **Clients** to copy setup commands for Claude Code, Codex CLI, the OpenAI Python SDK, and `curl`.
- Use **Logs** to filter or copy recent `server.log` entries and locate the file in Finder.

### External-Drive Disconnect Protection

The app and `lamq6 service` check mount points for storage paths under `/Volumes/`.
A disconnected drive blocks startup and triggers a warning.
With protection enabled, the app also blocks internal SSD paths for downloads and the disk prompt cache.

## Background Service (`lamq6 service`)

### Quick Setup

Install the LaunchAgent and start the server.

```sh
lamq6 service install --start-on-login --start
```

For external storage, use the [SSD setup](server.md#external-ssd-procedure) through step 2.
Then install the service with the selected directories.

```sh
lamq6 service install \
    --hf-home "$HF_HOME" \
    --prompt-cache-dir "$SSD/lamq6/prompt-cache" \
    --require-external-volume --start-on-login --start
```

### Subcommands

- Run `lamq6 service status` or `lamq6 status` for server state, manager, memory, speed, Tailscale, and cache usage.
  Add `-w` for live updates or `--json` for machine output.
- Use `lamq6 service start` or `load` to start the server through an installed LaunchAgent.
  Without a LaunchAgent, the command starts a detached server.
- Use `lamq6 service stop` or `unload` to stop the server.
- Use `lamq6 service restart` or `reload` to restart the server.
- Use `lamq6 service config` or `set` to inspect or update shared settings.
  Add `--reload` to restart the server.
- Use `lamq6 service profile [list|save|apply|delete]` to manage [saved profiles](server.md#saved-profiles).
- Use `lamq6 service capacity [N]` to inspect or adjust capacity during operation.
- Use `lamq6 service tailscale [status|on|off]` to inspect or control Tailscale Serve.
- Use `lamq6 service install` to save the configuration and install the LaunchAgent.
- Use `lamq6 service uninstall` to stop the service and remove the LaunchAgent.
  This command preserves downloaded models and configuration.
- Use `lamq6 service logs` to print recent log entries.
  Add `-f` to follow new lines or `-n N` to limit the line count.
- Use `lamq6 service cache-clean` to delete saved disk prompt cache snapshots.
  The command also works with the server stopped.
- Run `lamq6 service hardware` for JSON with chip, unified memory, recommended checkpoint, mounted volumes, and downloads.

### Config and Install Options

Both `lamq6 service config` and `lamq6 service install` accept the following options.

#### Model and Server

- Set `--model MODEL` to a repository ID, a local path, or a tier name.
  Qwen4 tiers include `18.6gb`, `14gb`, `11.8gb`, `5.3gb`, and `3.5gb`.
  Mistral tiers include `nano-24gb`, `nano-32gb`, and `nano-38gb`.
- Use [server options](server.md#server-options) for `--host`, `--port`, `--model-id`, `--context`, and `--capacity`.
  The shared configuration defaults to 262144 context tokens.
- Set `--reasoning-effort` to `off`, `low`, `medium`, `high`, or `xhigh`.
- Use [model and memory options](cli.md#model-and-memory) for `--global-kv`, `--router-mode`, `--gpu-expert-cache-mb`, `--preset`, and `--cache-gb`.
- Use `--full-table` or `--swift` to enable the corresponding Qwen4 options.
  Use `--no-full-table` or `--no-swift` to disable them.
- Choose a [drafter](cli.md#speculative-decoding) with `--drafter`, `--dflash2`, `--mtp`, or `--no-mtp`.

#### Storage and Startup

- Use `--config PATH` to override the configuration file location.
- Use `--hf-home PATH` to save [`HF_HOME`](cli.md#http-server-and-macos-service) in the shared configuration.
- Use `--prompt-cache-dir` and `--prompt-cache-gb` to configure the [disk prompt cache](server.md#disk-prompt-cache).
- Set `--require-external-volume` to enable [disconnect protection](#external-drive-disconnect-protection).
- Set `--start-on-login` to enable LaunchAgent `RunAtLoad`.
- Set `--auto-start` to load the model when the menu bar app opens.
- Set `--keep-running` to keep the server running when the app closes.

Disable the last four switches with `--no-require-external-volume`, `--no-start-on-login`, `--no-auto-start`, or `--no-keep-running`.

Only `install` accepts `--start` to launch the service immediately after installation.

## Shared Paths

The app and service use standard macOS user directories.

- **Shared config:** `~/Library/Application Support/LookAtMyQuant-6/config.json`
- **Server log:** `~/Library/Logs/LookAtMyQuant-6/server.log`
- **LaunchAgent plist:** `~/Library/LaunchAgents/com.lookatmyquant.lamq6.plist`

Startup rotates `server.log` to `server.log.1` when the log exceeds 20 MiB.

The LaunchAgent runs with `KeepAlive` set to `SuccessfulExit: false`. Crashes restart automatically, while manual stops and disconnected-drive exits stay stopped.

## Telemetry Endpoints

The app polls [`GET /v1/status`](server.md#status-and-models) to track model startup and resource usage.
The capacity slider uses `/v1/capacity`.
The cache control sends `POST /v1/cache/clear` while the server runs.

See [Management Endpoints](server.md#management-endpoints) for request formats and access restrictions.
See [Authentication and Proxies](server.md#authentication-and-proxies) for client credentials.
