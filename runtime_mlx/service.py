"""macOS LaunchAgent service management (`lamq6 service`) and native app launcher (`lamq6 app`)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .catalog import detect_hardware, list_external_volumes, lookup_variant, recommend_qwen4, scan_local_models
from .common.capacity import DEFAULT_CAPACITY, VALID_CAPACITIES, normalize_capacity, snap_capacity

APP_NAME = "LookAtMyQuant-6"
LAUNCH_AGENT_LABEL = "com.lookatmyquant.lamq6"
SCHEMA_VERSION = 1
DEFAULT_PORT = 5267
MAX_LOG_BYTES = 20 * 1024 * 1024
APP_BUNDLE_NAME = "LookAtMyQuant-6.app"


def default_config_path() -> Path:
    override = os.environ.get("LAMQ_CONFIG_DIR")
    if override:
        return Path(override).expanduser() / "config.json"
    return Path.home() / "Library" / "Application Support" / APP_NAME / "config.json"


def default_log_path() -> Path:
    override = os.environ.get("LAMQ_LOG_DIR")
    if override:
        return Path(override).expanduser() / "server.log"
    return Path.home() / "Library" / "Logs" / APP_NAME / "server.log"


def default_plist_path() -> Path:
    override = os.environ.get("LAMQ_LAUNCH_AGENTS_DIR")
    if override:
        return Path(override).expanduser() / f"{LAUNCH_AGENT_LABEL}.plist"
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"


@dataclass
class ServiceConfig:
    """Shared JSON configuration read by both `lamq6 service` and the macOS Menu Bar App."""

    schema_version: int = SCHEMA_VERSION
    onboarding_completed: bool = False
    model: str = ""
    model_id: str | None = None
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    ui: bool = True
    context: int | None = 262144
    global_kv: str = "q8_0"
    reasoning_effort: str = "medium"
    router_mode: str | None = None
    gpu_expert_cache_mb: int = 0
    drafter: str | None = None
    full_table: bool = False
    swift_overlay: bool = False
    abliterate: str | None = None
    capacity: int = DEFAULT_CAPACITY
    temp: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    hf_home: str | None = None
    prompt_cache_dir: str | None = None
    prompt_cache_gb: float = 20.0
    require_external_volume: bool = False
    start_on_login: bool = False
    auto_start_server: bool = False
    keep_running_in_background: bool = False
    lamq6_bin: str | None = None

    @classmethod
    def default_for_hardware(cls, ram_gb: float | None = None) -> ServiceConfig:
        variant, router_mode = recommend_qwen4(ram_gb)
        return cls(model=variant.repo_id, router_mode=router_mode)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, ram_gb: float | None = None) -> ServiceConfig:
        base = cls.default_for_hardware(ram_gb=ram_gb)
        fields = asdict(base)
        for key in fields:
            if key in data:
                fields[key] = data[key]
        if not fields.get("model"):
            fields["model"] = base.model
        fields["schema_version"] = SCHEMA_VERSION
        fields["port"] = int(fields["port"])
        raw_expert_cache = fields.get("gpu_expert_cache_mb")
        fields["gpu_expert_cache_mb"] = max(0, int(raw_expert_cache)) if raw_expert_cache is not None else 0
        raw_drafter = fields.get("drafter")
        fields["drafter"] = (str(raw_drafter).strip() or None) if raw_drafter is not None else None
        fields["full_table"] = bool(fields["full_table"])
        fields["swift_overlay"] = bool(fields["swift_overlay"])
        raw_ablit = fields.get("abliterate")
        fields["abliterate"] = (str(raw_ablit).strip() or None) if raw_ablit is not None else None
        fields["capacity"] = snap_capacity(fields["capacity"])
        fields["prompt_cache_gb"] = float(fields["prompt_cache_gb"])
        if fields["context"] is not None:
            fields["context"] = int(fields["context"])
        return cls(**fields)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path | None = None, *, ram_gb: float | None = None) -> ServiceConfig:
    cfg_path = path or default_config_path()
    if not cfg_path.exists():
        return ServiceConfig.default_for_hardware(ram_gb=ram_gb)
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return ServiceConfig.default_for_hardware(ram_gb=ram_gb)
        return ServiceConfig.from_dict(raw, ram_gb=ram_gb)
    except (OSError, ValueError, TypeError):
        return ServiceConfig.default_for_hardware(ram_gb=ram_gb)


def save_config(cfg: ServiceConfig, path: Path | None = None) -> Path:
    cfg_path = path or default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, cfg_path)
    return cfg_path


def _volume_root_for_path(path_str: str | None) -> tuple[str, Path] | None:
    """Return `(volume_name, /Volumes/<volume_name>)` if `path_str` resides on an external volume."""
    if not path_str:
        return None
    p = Path(path_str).expanduser()
    parts = p.parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
        vol_name = parts[2]
        return vol_name, Path("/Volumes") / vol_name
    return None


def check_external_volumes(
    cfg: ServiceConfig,
    *,
    volumes_root: Path = Path("/Volumes"),
    is_mounted: Any = os.path.ismount,
) -> str | None:
    """Validate storage paths so unplugged external drives never cause silent writes to internal SSD.

    Matches Swift `VolumeInspector.validateStorage`:
    1. Any configured `/Volumes/<Name>` path (in `hf_home`, `prompt_cache_dir`, or local `model`)
       must be an actual mount point, even if `require_external_volume` is False.
    2. When `require_external_volume` is True, internal-SSD paths are blocked.
    """
    configured_paths: list[tuple[str, str]] = []
    if cfg.hf_home:
        configured_paths.append(("Hugging Face storage", cfg.hf_home))
    if cfg.prompt_cache_dir:
        configured_paths.append(("disk prompt cache", cfg.prompt_cache_dir))
    if cfg.model and cfg.model.startswith(("/", "~")):
        configured_paths.append(("local model", str(Path(cfg.model).expanduser())))

    has_external_path = False
    for label, path_str in configured_paths:
        vol_info = _volume_root_for_path(path_str)
        if vol_info is None:
            continue
        has_external_path = True
        vol_name, _ = vol_info
        vol_path = volumes_root / vol_name
        if not (vol_path.is_dir() and bool(is_mounted(vol_path))):
            return (
                f"External drive {vol_name!r} is not connected (required for {label}: {path_str}). "
                "Reconnect the drive before starting so files are not written to internal storage."
            )

    if cfg.require_external_volume:
        model_is_external = _volume_root_for_path(cfg.model) is not None
        if not cfg.hf_home and not model_is_external:
            return (
                "External-drive protection is enabled, but Hugging Face storage points to the internal SSD. "
                "Select an external drive or disable external-drive protection."
            )
        if cfg.hf_home and _volume_root_for_path(cfg.hf_home) is None:
            return (
                f"External-drive protection is enabled, but Hugging Face storage ({cfg.hf_home}) "
                "points to the internal SSD."
            )
        if cfg.prompt_cache_dir and _volume_root_for_path(cfg.prompt_cache_dir) is None:
            return (
                f"External-drive protection is enabled, but disk prompt cache ({cfg.prompt_cache_dir}) "
                "points to the internal SSD."
            )
        if not has_external_path:
            return "External-drive protection is enabled, but no external volume storage path is configured."

    return None


def resolve_lamq6_command(cfg: ServiceConfig | None = None) -> list[str]:
    """Resolve the active `lamq6` executable dynamically without hardcoding user paths."""
    if cfg and cfg.lamq6_bin:
        cand = Path(cfg.lamq6_bin).expanduser()
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand)]
    sibling = Path(sys.executable).with_name("lamq6")
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return [str(sibling)]
    found = shutil.which("lamq6")
    if found:
        return [found]
    return [sys.executable, "-m", "runtime_mlx.cli"]


def build_serve_argv(cfg: ServiceConfig) -> list[str]:
    """Translate `ServiceConfig` into `lamq6 serve` CLI arguments."""
    argv = [
        cfg.model,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--reasoning-effort",
        cfg.reasoning_effort,
        "--global-kv",
        cfg.global_kv,
    ]
    if cfg.model_id:
        argv.extend(["--model-id", cfg.model_id])
    if cfg.context is not None:
        argv.extend(["--context", str(cfg.context)])
    if cfg.router_mode:
        argv.extend(["--router-mode", cfg.router_mode])
    if cfg.gpu_expert_cache_mb > 0:
        argv.extend(["--gpu-expert-cache-mb", str(int(cfg.gpu_expert_cache_mb))])
    if cfg.drafter:
        if cfg.drafter == "none":
            argv.append("--no-mtp")
        else:
            argv.extend(["--drafter", cfg.drafter])
    if cfg.full_table:
        argv.append("--full-table")
    if cfg.swift_overlay:
        argv.append("--swift")
    if cfg.abliterate:
        argv.extend(["--abliterate", str(Path(cfg.abliterate).expanduser())])
    if cfg.capacity != DEFAULT_CAPACITY:
        argv.extend(["--capacity", str(snap_capacity(cfg.capacity))])
    if cfg.temp is not None:
        argv.extend(["--temp", str(cfg.temp)])
    if cfg.top_p is not None:
        argv.extend(["--top-p", str(cfg.top_p)])
    if cfg.top_k is not None:
        argv.extend(["--top-k", str(cfg.top_k)])
    if cfg.prompt_cache_dir:
        argv.extend(["--prompt-cache", "0", "--prompt-cache-dir", str(Path(cfg.prompt_cache_dir).expanduser())])
        argv.extend(["--prompt-cache-gb", str(cfg.prompt_cache_gb)])
    if cfg.ui:
        argv.append("--ui")
    return argv


def build_launch_agent_plist(
    cfg: ServiceConfig,
    *,
    config_path: Path | None = None,
    log_path: Path | None = None,
    program_arguments: list[str] | None = None,
) -> dict[str, Any]:
    """Build the macOS `launchd` user agent dictionary."""
    cfg_path = config_path or default_config_path()
    l_path = log_path or default_log_path()
    cmd = list(program_arguments) if program_arguments is not None else resolve_lamq6_command(cfg)
    env: dict[str, str] = {
        "PYTHONUNBUFFERED": "1",
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    }
    if cfg.hf_home:
        env["HF_HOME"] = str(Path(cfg.hf_home).expanduser())
    return {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": [*cmd, "service", "run", "--config", str(cfg_path)],
        "RunAtLoad": bool(cfg.start_on_login),
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "ProcessType": "Interactive",
        "StandardOutPath": str(l_path),
        "StandardErrorPath": str(l_path),
        "EnvironmentVariables": env,
    }


def write_launch_agent_plist(
    cfg: ServiceConfig,
    *,
    plist_path: Path | None = None,
    config_path: Path | None = None,
    log_path: Path | None = None,
    program_arguments: list[str] | None = None,
) -> Path:
    """Atomically write the macOS LaunchAgent XML plist to disk."""
    dest = plist_path or default_plist_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    l_path = log_path or default_log_path()
    l_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_launch_agent_plist(
        cfg,
        config_path=config_path,
        log_path=l_path,
        program_arguments=program_arguments,
    )
    tmp = dest.with_suffix(".plist.tmp")
    tmp.write_bytes(plistlib.dumps(payload, fmt=plistlib.FMT_XML))
    os.replace(tmp, dest)
    return dest


def rotate_log_if_needed(log_path: Path, max_bytes: int = MAX_LOG_BYTES) -> bool:
    """Rotate `server.log` to `server.log.1` when larger than `max_bytes`."""
    try:
        if log_path.is_file() and log_path.stat().st_size > max_bytes:
            backup = log_path.with_name(log_path.name + ".1")
            os.replace(log_path, backup)
            return True
    except OSError:
        pass
    return False


def _launchctl_domain() -> str:
    return f"gui/{os.getuid()}"


def _run_launchctl(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["launchctl", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _is_service_loaded() -> bool:
    res = _run_launchctl(["print", f"{_launchctl_domain()}/{LAUNCH_AGENT_LABEL}"])
    return res.returncode == 0


def _http_base_url(cfg: ServiceConfig) -> str:
    raw = (cfg.host or "").strip()
    if raw in ("", "0.0.0.0"):
        host = "127.0.0.1"
    elif raw == "::":
        host = "[::1]"
    elif ":" in raw and not raw.startswith("["):
        host = f"[{raw}]"
    else:
        host = raw
    return f"http://{host}:{cfg.port}"


def fetch_server_status(cfg: ServiceConfig, *, timeout: float = 2.0) -> dict[str, Any] | None:
    """Query `GET /v1/status` on the configured server and return decoded JSON or None."""
    url = f"{_http_base_url(cfg)}/v1/status"
    req = urllib.request.Request(url, method="GET")
    api_key = os.environ.get("LAMQ_API_KEY")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def clear_disk_cache_offline(cache_dir: Path) -> dict[str, int]:
    """Safely remove saved prompt-cache files when the server is stopped."""
    cleared_bytes = 0
    removed_files = 0
    if not cache_dir.is_dir():
        return {"cleared_bytes": 0, "removed_files": 0}
    for fp in list(cache_dir.iterdir()):
        name = fp.name
        is_cache_file = (
            name.endswith(".safetensors")
            or name.endswith(".meta.json")
            or (name.startswith(".") and ".tmp" in name)
        )
        if not is_cache_file or not fp.is_file():
            continue
        try:
            sz = fp.stat().st_size
            fp.unlink()
            cleared_bytes += sz
            removed_files += 1
        except OSError:
            pass
    return {"cleared_bytes": cleared_bytes, "removed_files": removed_files}


def _disk_cache_usage(cache_dir: Path | None) -> dict[str, Any]:
    if cache_dir is None:
        return {"enabled": False, "dir": None, "used_bytes": 0, "snapshot_count": 0, "mounted": True}
    if not cache_dir.is_dir():
        return {"enabled": True, "dir": str(cache_dir), "used_bytes": 0, "snapshot_count": 0, "mounted": False}
    used = 0
    count = 0
    for fp in cache_dir.iterdir():
        if fp.is_file() and fp.suffix == ".safetensors":
            try:
                used += fp.stat().st_size
                count += 1
            except OSError:
                pass
    return {"enabled": True, "dir": str(cache_dir), "used_bytes": used, "snapshot_count": count, "mounted": True}


def _ensure_macos() -> None:
    if platform.system() != "Darwin":
        raise ValueError("`lamq6 service` requires macOS (launchd)")


def _cmd_service_install(args: argparse.Namespace) -> int:
    """Update shared `config.json` and install the user LaunchAgent plist."""
    _ensure_macos()
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    log_path = default_log_path()

    cfg = load_config(cfg_path)
    if args.model is not None:
        cfg.model = args.model
    if args.model_id is not None:
        cfg.model_id = args.model_id
    if args.host is not None:
        cfg.host = args.host
    if args.port is not None:
        cfg.port = int(args.port)
    if args.context is not None:
        cfg.context = int(args.context)
    if args.global_kv is not None:
        cfg.global_kv = args.global_kv
    if args.reasoning_effort is not None:
        cfg.reasoning_effort = args.reasoning_effort
    if args.router_mode is not None:
        cfg.router_mode = args.router_mode
    if args.gpu_expert_cache_mb is not None:
        if int(args.gpu_expert_cache_mb) < 0:
            raise ValueError("--gpu-expert-cache-mb must be nonnegative")
        cfg.gpu_expert_cache_mb = int(args.gpu_expert_cache_mb)
    if args.drafter is not None:
        raw_d = str(args.drafter).strip()
        cfg.drafter = None if raw_d in ("", "auto") else raw_d
    if args.full_table is not None:
        cfg.full_table = bool(args.full_table)
    if args.swift is not None:
        cfg.swift_overlay = bool(args.swift)
    if args.capacity is not None:
        cfg.capacity = normalize_capacity(int(args.capacity))
    selected_variant = lookup_variant(cfg.model)
    if selected_variant is not None and selected_variant.is_split and cfg.swift_overlay:
        if args.swift is True:
            raise ValueError(
                "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
                "(18.6GB, 14.0GB, or 11.8GB); split checkpoints are not supported."
            )
        cfg.swift_overlay = False
    if args.hf_home is not None:
        cfg.hf_home = args.hf_home or None
    if args.prompt_cache_dir is not None:
        cfg.prompt_cache_dir = args.prompt_cache_dir or None
    if args.prompt_cache_gb is not None:
        cfg.prompt_cache_gb = float(args.prompt_cache_gb)
    if args.require_external_volume is not None:
        cfg.require_external_volume = bool(args.require_external_volume)
    elif (args.hf_home is not None and _volume_root_for_path(cfg.hf_home)) or (
        args.prompt_cache_dir is not None and _volume_root_for_path(cfg.prompt_cache_dir)
    ):
        cfg.require_external_volume = True
    if args.ui is not None:
        cfg.ui = bool(args.ui)
    if args.start_on_login is not None:
        cfg.start_on_login = bool(args.start_on_login)

    cmd = resolve_lamq6_command(cfg)
    if len(cmd) == 1:
        cfg.lamq6_bin = cmd[0]
    cfg.onboarding_completed = True

    save_config(cfg, cfg_path)
    write_launch_agent_plist(cfg, plist_path=plist_path, config_path=cfg_path, log_path=log_path, program_arguments=cmd)
    print(f"Installed LaunchAgent: {plist_path}")
    print(f"Config:                {cfg_path}")
    print(f"Logs:                  {log_path}")
    print(f"Model:                 {cfg.model}")
    print(f"Variant:               {'Swift (BF16 attention)' if cfg.swift_overlay else 'Stock'}")
    if cfg.gpu_expert_cache_mb > 0:
        print(f"GPU expert cache:      {cfg.gpu_expert_cache_mb} MiB")
    if cfg.drafter:
        print(f"Drafter:               {cfg.drafter}")
    print(f"Start on login:        {'yes' if cfg.start_on_login else 'no'}")
    if args.start:
        return _service_start(cfg_path, plist_path, wait_seconds=args.wait)
    print("Run `lamq6 service start` to start the server.")
    return 0


def _service_start(cfg_path: Path, plist_path: Path, *, wait_seconds: float = 5.0) -> int:
    """Validate storage, bootstrap/kickstart the LaunchAgent, and poll startup status."""
    cfg = load_config(cfg_path)
    vol_err = check_external_volumes(cfg)
    if vol_err:
        print(f"error: {vol_err}", file=sys.stderr)
        return 1
    if not plist_path.exists():
        save_config(cfg, cfg_path)
        write_launch_agent_plist(cfg, plist_path=plist_path, config_path=cfg_path)

    domain = _launchctl_domain()
    target = f"{domain}/{LAUNCH_AGENT_LABEL}"
    if _is_service_loaded():
        res = _run_launchctl(["kickstart", "-k", target])
    else:
        res = _run_launchctl(["bootstrap", domain, str(plist_path)])
        if res.returncode == 0 and not cfg.start_on_login:
            # When RunAtLoad is false, bootstrap registers the agent without starting it immediately.
            res = _run_launchctl(["kickstart", "-k", target])
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip() or f"launchctl failed with code {res.returncode}"
        print(f"error: {msg}", file=sys.stderr)
        return 1

    deadline = time.monotonic() + max(0.0, wait_seconds)
    last_phase = "starting"
    while time.monotonic() < deadline:
        snap = fetch_server_status(cfg, timeout=1.0)
        if snap is not None:
            last_phase = str(snap.get("phase") or snap.get("status") or "starting")
            if last_phase == "ready":
                print(f"Ready on {_http_base_url(cfg)}/v1 (model: {snap.get('model_id')})")
                return 0
            if last_phase == "error":
                print(f"error: {snap.get('error') or 'startup failed'}", file=sys.stderr)
                return 1
        time.sleep(0.4)
    print(f"Starting in background (phase: {last_phase}, endpoint: {_http_base_url(cfg)}/v1).")
    print("Watch progress with `lamq6 service status` or `lamq6 service logs -f`.")
    return 0


def _service_stop(cfg_path: Path, plist_path: Path) -> int:
    """Boot out the LaunchAgent and wait for the server to stop."""
    cfg = load_config(cfg_path)
    domain = _launchctl_domain()
    target = f"{domain}/{LAUNCH_AGENT_LABEL}"
    if _is_service_loaded():
        _run_launchctl(["bootout", target])
        for _ in range(50):
            if not _is_service_loaded() and fetch_server_status(cfg, timeout=0.5) is None:
                break
            time.sleep(0.1)
        print("Service stopped.")
    else:
        print("Service is not running.")
    return 0


def _cmd_service_uninstall(args: argparse.Namespace) -> int:
    """Stop the service and delete its LaunchAgent plist while keeping config and models."""
    _ensure_macos()
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    _service_stop(cfg_path, plist_path)
    if plist_path.exists():
        plist_path.unlink()
        print(f"Removed LaunchAgent: {plist_path}")
    else:
        print(f"No LaunchAgent found at {plist_path}")
    print(f"Config and downloaded models were kept intact ({cfg_path}).")
    return 0


def _cmd_service_start(args: argparse.Namespace) -> int:
    """Handle `lamq6 service start`."""
    _ensure_macos()
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    return _service_start(cfg_path, default_plist_path(), wait_seconds=args.wait)


def _cmd_service_stop(args: argparse.Namespace) -> int:
    """Handle `lamq6 service stop`."""
    _ensure_macos()
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    return _service_stop(cfg_path, default_plist_path())


def _cmd_service_restart(args: argparse.Namespace) -> int:
    """Handle `lamq6 service restart`."""
    _ensure_macos()
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    _service_stop(cfg_path, plist_path)
    return _service_start(cfg_path, plist_path, wait_seconds=args.wait)


def _cmd_service_status(args: argparse.Namespace) -> int:
    """Handle `lamq6 service status`, combining launchd state and live `/v1/status`."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    log_path = default_log_path()
    cfg = load_config(cfg_path)
    installed = plist_path.exists()
    loaded = _is_service_loaded() if platform.system() == "Darwin" else False
    live = fetch_server_status(cfg, timeout=1.5)
    vol_err = check_external_volumes(cfg)
    cache_info = (
        live.get("prompt_cache")
        if isinstance(live, dict) and live.get("prompt_cache") is not None
        else _disk_cache_usage(Path(cfg.prompt_cache_dir).expanduser() if cfg.prompt_cache_dir else None)
    )
    payload = {
        "installed": installed,
        "loaded": loaded,
        "running": live is not None,
        "config_path": str(cfg_path),
        "plist_path": str(plist_path),
        "log_path": str(log_path),
        "endpoint": f"{_http_base_url(cfg)}/v1",
        "external_volume_warning": vol_err,
        "config": cfg.to_dict(),
        "server": live,
        "prompt_cache": cache_info,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    state_str = live.get("phase", "ready").upper() if isinstance(live, dict) else ("STOPPED" if not loaded else "STARTING")
    print(f"Status:       {state_str}")
    print(f"Endpoint:     {_http_base_url(cfg)}/v1")
    print(f"LaunchAgent:  {'installed' if installed else 'not installed'} ({'loaded' if loaded else 'unloaded'})")
    print(f"Model:        {(live or {}).get('model_id') or cfg.model}")
    swift_active = bool((live or {}).get("swift_overlay")) if isinstance(live, dict) else bool(cfg.swift_overlay)
    print(f"Variant:      {'Swift (BF16 attention)' if swift_active else 'Stock'}")
    cap_active = (live or {}).get("capacity") if isinstance(live, dict) else None
    if cap_active is None:
        cap_active = cfg.capacity
    print(f"Capacity:     {int(cap_active)}%")
    if isinstance(live, dict):
        mem = live.get("memory") or {}
        active_gb = (mem.get("active_bytes") or 0) / 1e9
        ws_gb = (mem.get("recommended_working_set_bytes") or 0) / 1e9
        if active_gb > 0:
            ws_note = f" / {ws_gb:.1f} GB Metal budget" if ws_gb > 0 else ""
            print(f"Memory:       {active_gb:.2f} GB active{ws_note}")
        if live.get("last_generation_tps"):
            print(f"Speed:        {live['last_generation_tps']:.1f} tok/s")
    expert_cache = live.get("gpu_expert_cache") if isinstance(live, dict) else None
    if isinstance(expert_cache, dict) and int(expert_cache.get("budget_mb") or 0) > 0:
        hit_pct = float(expert_cache.get("hit_rate") or 0.0) * 100.0
        print(f"Expert cache: {int(expert_cache['budget_mb'])} MiB ({hit_pct:.1f}% hit)")
    elif cfg.gpu_expert_cache_mb > 0:
        print(f"Expert cache: {cfg.gpu_expert_cache_mb} MiB")
    if cache_info and cache_info.get("enabled"):
        used_gb = (cache_info.get("used_bytes") or 0) / 1e9
        cnt = cache_info.get("snapshot_count") or 0
        print(f"Prompt cache: {used_gb:.2f} GB ({cnt} snapshots) in {cache_info.get('dir')}")
    else:
        print("Prompt cache: disabled")
    if vol_err:
        print(f"Warning:      {vol_err}")
    return 0


def _cmd_service_logs(args: argparse.Namespace) -> int:
    """Display or tail `~/Library/Logs/LookAtMyQuant-6/server.log`."""
    log_path = default_log_path()
    if not log_path.exists():
        print(f"No log file yet at {log_path}.", file=sys.stderr)
        return 1
    tail_cmd = ["tail", "-n", str(args.lines)]
    if args.follow:
        tail_cmd.append("-f")
    tail_cmd.append(str(log_path))
    try:
        return subprocess.call(tail_cmd)
    except KeyboardInterrupt:
        return 0


def _cmd_service_cache_clean(args: argparse.Namespace) -> int:
    """Clear disk prompt-cache snapshots via HTTP when online or directly when offline."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    cfg = load_config(cfg_path)
    live = fetch_server_status(cfg, timeout=1.5)
    if live is not None:
        url = f"{_http_base_url(cfg)}/v1/cache/clear"
        req = urllib.request.Request(url, method="POST")
        api_key = os.environ.get("LAMQ_API_KEY")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            print(f"error: server returned HTTP {exc.code}: {body}", file=sys.stderr)
            return 1
        freed_mb = result.get("cleared_bytes", 0) / 1e6
        print(f"Cleared {result.get('removed_files', 0)} files ({freed_mb:.1f} MB freed).")
        return 0

    if not cfg.prompt_cache_dir:
        print("Disk prompt cache is disabled in config.")
        return 0
    vol_err = check_external_volumes(cfg)
    if vol_err:
        print(f"error: {vol_err}", file=sys.stderr)
        return 1
    cache_dir = Path(cfg.prompt_cache_dir).expanduser()
    result = clear_disk_cache_offline(cache_dir)
    freed_mb = result["cleared_bytes"] / 1e6
    print(f"Cleared {result['removed_files']} files in {cache_dir} ({freed_mb:.1f} MB freed).")
    return 0


def _cmd_service_run(args: argparse.Namespace) -> int:
    """Foreground service entry point invoked by launchd and the Menu Bar App."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    log_path = default_log_path()
    rotate_log_if_needed(log_path)
    cfg = load_config(cfg_path)
    vol_err = check_external_volumes(cfg)
    if vol_err:
        print(f"[lamq6 service] {vol_err}", file=sys.stderr, flush=True)
        # Exit 0 so launchd KeepAlive(SuccessfulExit=false) does not spin-loop while drive is unplugged.
        return 0
    if cfg.hf_home:
        os.environ["HF_HOME"] = str(Path(cfg.hf_home).expanduser())
    if cfg.prompt_cache_dir:
        Path(cfg.prompt_cache_dir).expanduser().mkdir(parents=True, exist_ok=True)
    from .server import main as serve_main

    return int(serve_main(build_serve_argv(cfg)))


def _cmd_service_hardware(args: argparse.Namespace) -> int:
    """Emit detected Mac hardware, recommended Qwen4 tier, volumes, and local cache JSON."""
    hw = detect_hardware(use_mlx=False)
    rec, router_mode = recommend_qwen4(hw.total_ram_gb)
    cfg = load_config()
    out = {
        "hardware": hw.to_dict(),
        "recommended_model": rec.repo_id,
        "recommended_router_mode": router_mode,
        "external_volumes": list_external_volumes(),
        "local_models": scan_local_models(cfg.hf_home),
    }
    print(json.dumps(out, indent=2))
    return 0


def _repo_macos_dir() -> Path | None:
    cand = Path(__file__).resolve().parents[1] / "macos"
    return cand if (cand / "Package.swift").is_file() else None


def find_app_bundle() -> Path | None:
    """Locate an installed or locally built `LookAtMyQuant-6.app` bundle."""
    candidates = [
        Path.home() / "Applications" / APP_BUNDLE_NAME,
        Path("/Applications") / APP_BUNDLE_NAME,
    ]
    macos_dir = _repo_macos_dir()
    if macos_dir is not None:
        candidates.append(macos_dir / "dist" / APP_BUNDLE_NAME)
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _cmd_app(args: argparse.Namespace) -> int:
    """Build, install, and/or launch the native macOS Menu Bar App."""
    _ensure_macos()
    macos_dir = _repo_macos_dir()
    app_bundle = find_app_bundle()

    if args.build or args.install or app_bundle is None:
        if macos_dir is None or not (macos_dir / "build_app.sh").is_file():
            print(
                "error: LookAtMyQuant-6.app is not installed and macos/build_app.sh was not found in this environment.",
                file=sys.stderr,
            )
            return 1
        cmd = ["bash", str(macos_dir / "build_app.sh")]
        if args.install:
            cmd.append("--install")
        if args.system:
            cmd.append("--system")
        rc = subprocess.call(cmd, cwd=str(macos_dir))
        if rc != 0:
            return rc
        if args.install or args.system:
            app_bundle = (Path("/Applications") if args.system else Path.home() / "Applications") / APP_BUNDLE_NAME
        else:
            app_bundle = macos_dir / "dist" / APP_BUNDLE_NAME

    # Record the active lamq6 executable in shared config so the GUI discovers `.venv/bin/lamq6` automatically.
    cfg_path = default_config_path()
    cfg = load_config(cfg_path)
    resolved = resolve_lamq6_command(cfg)
    if len(resolved) == 1 and cfg.lamq6_bin != resolved[0]:
        cfg.lamq6_bin = resolved[0]
        save_config(cfg, cfg_path)

    if args.no_open:
        print(f"App bundle ready: {app_bundle}")
        return 0
    rc = subprocess.call(["open", str(app_bundle)])
    if rc == 0:
        print(f"Launched {app_bundle}")
    return rc


def add_service_command(sub: argparse._SubParsersAction) -> None:
    """Register the `lamq6 service` subcommand tree."""
    p_svc = sub.add_parser("service", help="manage the macOS background server (launchd)")
    svc_sub = p_svc.add_subparsers(dest="service_command", required=True)

    p_inst = svc_sub.add_parser("install", help="write shared config and install ~/Library/LaunchAgents plist")
    p_inst.add_argument("--config", default=None, help="override path to config.json")
    p_inst.add_argument("--model", default=None, help="model repo ID or local path (default: auto-recommended)")
    p_inst.add_argument("--model-id", default=None, help="API model ID reported by /v1/models")
    p_inst.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    p_inst.add_argument("--port", type=int, default=None, help=f"TCP listen port (default {DEFAULT_PORT})")
    p_inst.add_argument("--context", type=int, default=None, help="context token limit (default 262144)")
    p_inst.add_argument("--global-kv", default=None, choices=("q8_0", "q4_0", "bf16"), help="KV cache format")
    p_inst.add_argument("--reasoning-effort", default=None, choices=("off", "low", "medium", "high", "xhigh"))
    p_inst.add_argument("--router-mode", default=None, choices=("stock", "balanced", "fast"))
    p_inst.add_argument(
        "--gpu-expert-cache-mb",
        type=int,
        default=None,
        metavar="MB",
        help="dynamic GPU LRU expert cache budget in MiB for split checkpoints (default 0, disabled)",
    )
    p_inst_draft = p_inst.add_mutually_exclusive_group()
    p_inst_draft.add_argument(
        "--drafter",
        default=None,
        metavar="PATH_OR_REPO",
        help="speculative drafter preset, path, or repo (auto, mtp, dflash2, none)",
    )
    p_inst_draft.add_argument("--dflash2", dest="drafter", action="store_const", const="dflash2")
    p_inst_draft.add_argument("--mtp", dest="drafter", action="store_const", const="mtp")
    p_inst_draft.add_argument("--no-mtp", dest="drafter", action="store_const", const="none")
    p_inst.add_argument("--full-table", action=argparse.BooleanOptionalAction, default=None)
    p_inst.add_argument(
        "--swift",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable the Swift-Qwen4-35B-A3B BF16 attention overlay (whole checkpoints only)",
    )
    p_inst.add_argument(
        "--capacity",
        type=int,
        default=None,
        choices=VALID_CAPACITIES,
        help="inference duty-cycle capacity percentage (20-100 in 10%% steps, default 100)",
    )
    p_inst.add_argument("--hf-home", default=None, help="directory for Hugging Face model downloads (e.g. external SSD)")
    p_inst.add_argument("--prompt-cache-dir", default=None, help="opt-in directory for disk prompt cache (off by default)")
    p_inst.add_argument("--prompt-cache-gb", type=float, default=None, help="disk prompt cache budget in GiB (default 20)")
    p_inst.add_argument("--require-external-volume", action=argparse.BooleanOptionalAction, default=None)
    p_inst.add_argument("--ui", action=argparse.BooleanOptionalAction, default=None, help="enable browser chat page at /")
    p_inst.add_argument("--start-on-login", action=argparse.BooleanOptionalAction, default=None)
    p_inst.add_argument("--start", action="store_true", help="start the service immediately after installing")
    p_inst.add_argument("--wait", type=float, default=5.0, help="seconds to wait for readiness when --start is set")
    p_inst.set_defaults(func=_cmd_service_install)

    p_uninst = svc_sub.add_parser("uninstall", help="stop and remove the LaunchAgent plist")
    p_uninst.add_argument("--config", default=None)
    p_uninst.set_defaults(func=_cmd_service_uninstall)

    p_start = svc_sub.add_parser("start", help="start the background server via launchd")
    p_start.add_argument("--config", default=None)
    p_start.add_argument("--wait", type=float, default=5.0, help="seconds to poll startup status")
    p_start.set_defaults(func=_cmd_service_start)

    p_stop = svc_sub.add_parser("stop", help="stop the background server cleanly")
    p_stop.add_argument("--config", default=None)
    p_stop.set_defaults(func=_cmd_service_stop)

    p_restart = svc_sub.add_parser("restart", help="restart the background server")
    p_restart.add_argument("--config", default=None)
    p_restart.add_argument("--wait", type=float, default=5.0)
    p_restart.set_defaults(func=_cmd_service_restart)

    p_status = svc_sub.add_parser("status", help="show service state, memory usage, and prompt cache info")
    p_status.add_argument("--config", default=None)
    p_status.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_status.set_defaults(func=_cmd_service_status)

    p_logs = svc_sub.add_parser("logs", help="display or follow server logs")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="number of recent log lines")
    p_logs.add_argument("-f", "--follow", action="store_true", help="stream new log lines")
    p_logs.set_defaults(func=_cmd_service_logs)

    p_clean = svc_sub.add_parser("cache-clean", help="delete saved disk prompt cache snapshots")
    p_clean.add_argument("--config", default=None)
    p_clean.set_defaults(func=_cmd_service_cache_clean)

    p_run = svc_sub.add_parser("run", help="run foreground service loop (invoked by launchd)")
    p_run.add_argument("--config", default=None)
    p_run.set_defaults(func=_cmd_service_run)

    p_hw = svc_sub.add_parser("hardware", help="print detected Mac RAM, recommended model, and mounted volumes")
    p_hw.set_defaults(func=_cmd_service_hardware)


def add_app_command(sub: argparse._SubParsersAction) -> None:
    """Register the `lamq6 app` subcommand."""
    p_app = sub.add_parser("app", help="build, install, or launch the native macOS menu bar app")
    p_app.add_argument("--build", action="store_true", help="rebuild LookAtMyQuant-6.app from macos/")
    p_app.add_argument("--install", action="store_true", help="install LookAtMyQuant-6.app into ~/Applications")
    p_app.add_argument("--system", action="store_true", help="with --install, install into /Applications instead")
    p_app.add_argument("--no-open", action="store_true", help="do not launch the app after building/installing")
    p_app.set_defaults(func=_cmd_app)
