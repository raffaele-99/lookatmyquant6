"""macOS LaunchAgent service management (`lamq6 service`) and native app launcher (`lamq6 app`)."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .catalog import (
    MISTRAL5_AUTO_PRESETS,
    MISTRAL5_MANIFEST_FORMATS,
    Mistral5Variant,
    MlxLmVariant,
    detect_hardware,
    is_mistral5_model,
    list_external_volumes,
    lookup_mistral5_variant,
    lookup_mlx_lm_variant,
    lookup_variant,
    recommend_mistral5,
    recommend_qwen4,
    resolve_variant_shorthand,
    scan_local_models,
)
from .common.capacity import DEFAULT_CAPACITY, VALID_CAPACITIES, normalize_capacity, snap_capacity
from .tailscale import query_tailscale_state, set_tailscale_serve

APP_NAME = "LookAtMyQuant-6"
LAUNCH_AGENT_LABEL = "com.lookatmyquant.lamq6"
SCHEMA_VERSION = 1
DEFAULT_PORT = 5267
MAX_LOG_BYTES = 20 * 1024 * 1024
APP_BUNDLE_NAME = "LookAtMyQuant-6.app"


def default_config_path() -> Path:
    explicit = os.environ.get("LAMQ_CONFIG_PATH")
    if explicit:
        return Path(explicit).expanduser()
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


_PROFILE_ID_RE = re.compile(r"[^a-z0-9-]+")
_VALID_EFFORTS = frozenset({"off", "none", "minimal", "low", "medium", "high", "xhigh", "max"})


def normalize_profile_id(raw: str) -> str:
    """Normalize a profile name or identifier into a clean lowercase URL-safe slug."""
    slug = _PROFILE_ID_RE.sub("-", str(raw or "").strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:64]


@dataclass
class ServerProfile:
    """Named preset bundling model, drafter, KV, residency, reasoning effort, and default sampling."""

    id: str
    name: str
    model: str
    model_id: str | None = None
    context: int | None = 262144
    global_kv: str = "q8_0"
    reasoning_effort: str = "medium"
    router_mode: str | None = None
    gpu_expert_cache_mb: int = 0
    drafter: str | None = None
    full_table: bool = False
    swift_overlay: bool = False
    preset: str | None = None
    cache_gb: float | None = None
    temp: float | None = None
    top_p: float | None = None
    top_k: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, fallback_model: str = "") -> ServerProfile:
        raw_name = str(data.get("name") or data.get("id") or "").strip()
        raw_id = str(data.get("id") or raw_name).strip()
        pid = normalize_profile_id(raw_id) or normalize_profile_id(raw_name) or "profile"
        name = raw_name or pid.replace("-", " ").title()
        model = str(data.get("model") or fallback_model or "").strip()
        model_id = (str(data["model_id"]).strip() or None) if data.get("model_id") is not None else None
        raw_ctx = data.get("context", 262144)
        context = int(raw_ctx) if raw_ctx is not None else None
        global_kv = str(data.get("global_kv") or "q8_0").strip() or "q8_0"
        raw_eff = str(data.get("reasoning_effort") or "medium").strip().lower()
        reasoning_effort = raw_eff if raw_eff in _VALID_EFFORTS else "medium"
        raw_rm = data.get("router_mode")
        router_mode = (str(raw_rm).strip() or None) if raw_rm is not None else None
        raw_gec = data.get("gpu_expert_cache_mb", 0)
        gpu_expert_cache_mb = max(0, int(raw_gec)) if raw_gec is not None else 0
        raw_dr = data.get("drafter")
        drafter = (str(raw_dr).strip() or None) if raw_dr is not None else None
        if drafter == "auto":
            drafter = None
        full_table = bool(data.get("full_table", False))
        swift_overlay = bool(data.get("swift_overlay", False))
        raw_preset = data.get("preset")
        if raw_preset is None:
            preset = None
        else:
            cp = str(raw_preset).strip()
            preset = None if cp in ("", "auto") else cp
        raw_cgb = data.get("cache_gb")
        cache_gb: float | None = None
        if raw_cgb is not None:
            try:
                v = float(raw_cgb)
                if math.isfinite(v) and v >= 0.0:
                    cache_gb = v
            except (TypeError, ValueError):
                pass
        temp = float(data["temp"]) if data.get("temp") is not None else None
        top_p = float(data["top_p"]) if data.get("top_p") is not None else None
        top_k = int(data["top_k"]) if data.get("top_k") is not None else None
        return cls(
            id=pid,
            name=name,
            model=model,
            model_id=model_id,
            context=context,
            global_kv=global_kv,
            reasoning_effort=reasoning_effort,
            router_mode=router_mode,
            gpu_expert_cache_mb=gpu_expert_cache_mb,
            drafter=drafter,
            full_table=full_table,
            swift_overlay=swift_overlay,
            preset=preset,
            cache_gb=cache_gb,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_profiles_for_hardware(ram_gb: float | None = None) -> list[ServerProfile]:
    """Return hardware-aware built-in Chat and Coding profiles."""
    variant, router_mode = recommend_qwen4(ram_gb)
    coding_drafter = "mtp" if variant.is_split else "dflash2"
    return [
        ServerProfile(
            id="chat",
            name="Chat",
            model=variant.repo_id,
            router_mode=router_mode,
            drafter="mtp",
            reasoning_effort="high",
            temp=0.7,
            top_p=0.95,
            top_k=20,
        ),
        ServerProfile(
            id="coding",
            name="Coding",
            model=variant.repo_id,
            router_mode=router_mode,
            drafter=coding_drafter,
            reasoning_effort="off",
            temp=0.0,
            top_p=None,
            top_k=None,
        ),
    ]


@dataclass
class ServiceConfig:
    """Shared JSON configuration read by both `lamq6 service` and the macOS Menu Bar App."""

    schema_version: int = SCHEMA_VERSION
    onboarding_completed: bool = False
    model: str = ""
    model_id: str | None = None
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    context: int | None = 262144
    global_kv: str = "q8_0"
    reasoning_effort: str = "medium"
    router_mode: str | None = None
    gpu_expert_cache_mb: int = 0
    drafter: str | None = None
    full_table: bool = False
    swift_overlay: bool = False
    preset: str | None = None
    cache_gb: float | None = None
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
    active_profile: str | None = None
    profiles: list[ServerProfile] = field(default_factory=list)

    @classmethod
    def default_for_hardware(cls, ram_gb: float | None = None) -> ServiceConfig:
        variant, router_mode = recommend_qwen4(ram_gb)
        return cls(
            model=variant.repo_id,
            router_mode=router_mode,
            profiles=default_profiles_for_hardware(ram_gb),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, ram_gb: float | None = None) -> ServiceConfig:
        base = cls.default_for_hardware(ram_gb=ram_gb)
        fields = asdict(base)
        for key in fields:
            if key in data and key != "profiles":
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
        raw_preset = fields.get("preset")
        if raw_preset is None:
            fields["preset"] = None
        else:
            cleaned_preset = str(raw_preset).strip()
            fields["preset"] = None if cleaned_preset in ("", "auto") else cleaned_preset
        raw_cache_gb = fields.get("cache_gb")
        if raw_cache_gb is None:
            fields["cache_gb"] = None
        else:
            try:
                val = float(raw_cache_gb)
                fields["cache_gb"] = val if (math.isfinite(val) and val >= 0.0) else None
            except (TypeError, ValueError):
                fields["cache_gb"] = None
        fields["capacity"] = snap_capacity(fields["capacity"])
        fields["prompt_cache_gb"] = float(fields["prompt_cache_gb"])
        if fields["context"] is not None:
            fields["context"] = int(fields["context"])
        if "profiles" in data and isinstance(data["profiles"], list):
            parsed: list[ServerProfile] = []
            seen_ids: set[str] = set()
            for item in data["profiles"]:
                if not isinstance(item, dict):
                    continue
                prof = ServerProfile.from_dict(item, fallback_model=fields["model"])
                if prof.id not in seen_ids:
                    seen_ids.add(prof.id)
                    parsed.append(prof)
            fields["profiles"] = parsed
        else:
            fields["profiles"] = default_profiles_for_hardware(ram_gb)
        raw_active = fields.get("active_profile")
        if raw_active is not None:
            norm_active = normalize_profile_id(str(raw_active))
            known = {p.id for p in fields["profiles"]}
            fields["active_profile"] = norm_active if norm_active in known else None
        else:
            fields["active_profile"] = None
        return cls(**fields)

    def find_profile(self, id_or_name: str) -> ServerProfile | None:
        key = normalize_profile_id(id_or_name)
        raw_low = str(id_or_name or "").strip().lower()
        for prof in self.profiles:
            if prof.id == key or prof.name.strip().lower() == raw_low:
                return prof
        return None

    def upsert_profile(self, profile: ServerProfile) -> ServerProfile:
        for i, existing in enumerate(self.profiles):
            if existing.id == profile.id:
                self.profiles[i] = profile
                return profile
        self.profiles.append(profile)
        return profile

    def delete_profile(self, id_or_name: str) -> ServerProfile | None:
        target = self.find_profile(id_or_name)
        if target is None:
            return None
        self.profiles = [p for p in self.profiles if p.id != target.id]
        if self.active_profile == target.id:
            self.active_profile = None
        return target

    def apply_profile(self, id_or_name: str) -> ServerProfile:
        prof = self.find_profile(id_or_name)
        if prof is None:
            raise KeyError(f"Profile {id_or_name!r} not found")
        self.model = prof.model
        self.model_id = prof.model_id
        self.context = prof.context
        self.global_kv = prof.global_kv
        self.reasoning_effort = prof.reasoning_effort
        self.router_mode = prof.router_mode
        self.gpu_expert_cache_mb = max(0, int(prof.gpu_expert_cache_mb))
        self.drafter = prof.drafter
        self.full_table = bool(prof.full_table)
        self.swift_overlay = bool(prof.swift_overlay)
        self.preset = prof.preset
        self.cache_gb = prof.cache_gb
        self.temp = prof.temp
        self.top_p = prof.top_p
        self.top_k = prof.top_k
        self.active_profile = prof.id
        return prof

    def capture_profile(self, name: str, *, profile_id: str | None = None) -> ServerProfile:
        cleaned_name = str(name).strip()
        pid = normalize_profile_id(profile_id or cleaned_name)
        if not pid:
            raise ValueError("profile name must contain at least one letter or digit")
        return ServerProfile(
            id=pid,
            name=cleaned_name or pid.replace("-", " ").title(),
            model=self.model,
            model_id=self.model_id,
            context=self.context,
            global_kv=self.global_kv,
            reasoning_effort=self.reasoning_effort,
            router_mode=self.router_mode,
            gpu_expert_cache_mb=self.gpu_expert_cache_mb,
            drafter=self.drafter,
            full_table=self.full_table,
            swift_overlay=self.swift_overlay,
            preset=self.preset,
            cache_gb=self.cache_gb,
            temp=self.temp,
            top_p=self.top_p,
            top_k=self.top_k,
        )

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
    is_nano = is_mistral5_model(cfg.model)
    is_compact_mlx = (not is_nano) and (
        lookup_mlx_lm_variant(cfg.model) is not None
        or "lfm3" in cfg.model.lower()
        or "neutrino-2" in cfg.model.lower()
        or "neutrino2" in cfg.model.lower()
    )
    argv = [
        cfg.model,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--reasoning-effort",
        cfg.reasoning_effort,
    ]
    if not is_nano and not is_compact_mlx:
        argv.extend(["--global-kv", cfg.global_kv])
    if cfg.model_id:
        argv.extend(["--model-id", cfg.model_id])
    if cfg.context is not None:
        argv.extend(["--context", str(cfg.context)])
    if is_nano:
        if cfg.preset and cfg.preset.strip() and cfg.preset.strip() != "auto":
            argv.extend(["--preset", cfg.preset.strip()])
        if cfg.cache_gb is not None and math.isfinite(cfg.cache_gb) and cfg.cache_gb >= 0.0:
            argv.extend(["--cache-gb", str(cfg.cache_gb)])
    elif not is_compact_mlx:
        if cfg.router_mode:
            argv.extend(["--router-mode", cfg.router_mode])
        if cfg.gpu_expert_cache_mb > 0:
            argv.extend(["--gpu-expert-cache-mb", str(int(cfg.gpu_expert_cache_mb))])
    if cfg.drafter and not is_compact_mlx:
        if cfg.drafter == "none":
            argv.append("--no-mtp")
        else:
            argv.extend(["--drafter", cfg.drafter])
    if not is_nano and not is_compact_mlx:
        if cfg.full_table:
            argv.append("--full-table")
        if cfg.swift_overlay:
            argv.append("--swift")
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


def _is_menu_bar_app_running() -> bool:
    if platform.system() != "Darwin":
        return False
    try:
        res = subprocess.run(["pgrep", "-x", "LookAtMyQuantApp"], capture_output=True, check=False, timeout=2.0)
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _process_command(pid: int) -> str:
    try:
        res = subprocess.run(
            ["ps", "-o", "command=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        return (res.stdout or "").strip() if res.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _parent_process_name(pid: int) -> str:
    try:
        ppid_res = subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        if ppid_res.returncode != 0:
            return ""
        ppid = int((ppid_res.stdout or "").strip())
        if ppid <= 1:
            return "launchd" if ppid == 1 else ""
        comm_res = subprocess.run(
            ["ps", "-o", "comm=", "-p", str(ppid)],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        return Path((comm_res.stdout or "").strip()).name if comm_res.returncode == 0 else ""
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return ""


def _detect_server_manager(live: dict[str, Any] | None, *, loaded: bool) -> str:
    if live is None:
        return "launchagent" if loaded else "stopped"
    if loaded:
        return "launchagent"
    raw_pid = live.get("pid")
    if isinstance(raw_pid, int) and raw_pid > 1:
        parent = _parent_process_name(raw_pid)
        if parent == "LookAtMyQuantApp":
            return "menu_bar_app"
    return "background"


def _format_manager_label(manager: str) -> str:
    return {
        "menu_bar_app": "Menu Bar App",
        "launchagent": "LaunchAgent",
        "background": "Background",
        "stopped": "Stopped",
    }.get(manager, manager)


def _format_uptime(seconds: float | int | None) -> str:
    if seconds is None or seconds < 0:
        return ""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s}s" if s else f"{m}m"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m}m"
    d, h = divmod(h, 24)
    return f"{d}d {h}h"


def _format_context(ctx: int | None) -> str:
    if not ctx or ctx <= 0:
        return "unknown"
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def _post_capacity_live(cfg: ServiceConfig, capacity: int, *, timeout: float = 3.0) -> tuple[bool, int, str]:
    """Send `POST /v1/capacity` to a running server, returning `(ok, status_code, detail)`."""
    url = f"{_http_base_url(cfg)}/v1/capacity"
    body = json.dumps({"capacity": int(capacity)}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    api_key = os.environ.get("LAMQ_API_KEY")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return False, int(exc.code), exc.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return False, 0, str(exc)


def _terminate_live_server(cfg: ServiceConfig, live: dict[str, Any], *, timeout: float = 5.0) -> int | None:
    """Gracefully stop a running non-LaunchAgent server (Menu Bar App or background) via SIGTERM."""
    raw_pid = live.get("pid")
    if not isinstance(raw_pid, int) or raw_pid <= 1 or raw_pid == os.getpid():
        return None
    cmd = _process_command(raw_pid).lower()
    if cmd and not any(tok in cmd for tok in ("lamq6", "runtime_mlx", "python")):
        return None
    try:
        os.kill(raw_pid, signal.SIGTERM)
    except ProcessLookupError:
        return raw_pid
    except PermissionError:
        return None

    deadline = time.monotonic() + max(0.5, timeout)
    while time.monotonic() < deadline:
        alive = True
        try:
            os.kill(raw_pid, 0)
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
        if not alive and fetch_server_status(cfg, timeout=0.4) is None:
            return raw_pid
        time.sleep(0.1)
    return raw_pid


def _launch_detached_server(cfg: ServiceConfig, cfg_path: Path, log_path: Path) -> int:
    """Launch `lamq6 service run` detached in the background, logging to `server.log`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rotate_log_if_needed(log_path)
    cmd = [*resolve_lamq6_command(cfg), "service", "run", "--config", str(cfg_path)]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if cfg.hf_home:
        env["HF_HOME"] = str(Path(cfg.hf_home).expanduser())
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with log_path.open("ab") as log_file:
        banner = f"\n=== [{stamp}] lamq6 CLI starting: {' '.join(cmd)} ===\n"
        log_file.write(banner.encode("utf-8"))
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            env=env,
            start_new_session=True,
        )
    return int(proc.pid)


def _apply_config_flags(cfg: ServiceConfig, args: argparse.Namespace) -> list[str]:
    """Apply shared configuration CLI flags to `cfg` and return the list of modified fields."""
    changed: list[str] = []

    if getattr(args, "full_table", None) is not None:
        cfg.full_table = bool(args.full_table)
        changed.append("full_table")

    if getattr(args, "model", None) is not None:
        raw_model = str(args.model).strip()
        resolved_var = resolve_variant_shorthand(raw_model)
        if isinstance(resolved_var, Mistral5Variant):
            cfg.model = resolved_var.repo_id
            cfg.full_table = False
            cfg.router_mode = None
            if getattr(args, "drafter", None) is None and cfg.drafter == "dflash2":
                cfg.drafter = None
        elif isinstance(resolved_var, MlxLmVariant):
            cfg.model = resolved_var.repo_id
            cfg.full_table = False
            cfg.swift_overlay = False
            cfg.router_mode = None
            if getattr(args, "drafter", None) is None:
                cfg.drafter = None
        elif resolved_var is not None:
            cfg.model = resolved_var.full_table_repo_id if cfg.full_table else resolved_var.repo_id
            if getattr(args, "router_mode", None) is None:
                cfg.router_mode = resolved_var.default_router_mode
        else:
            cfg.model = raw_model
            if is_mistral5_model(cfg.model):
                cfg.full_table = False
                cfg.router_mode = None
                if getattr(args, "drafter", None) is None and cfg.drafter == "dflash2":
                    cfg.drafter = None
        changed.append("model")

    if getattr(args, "model_id", None) is not None:
        cfg.model_id = args.model_id or None
        changed.append("model_id")
    if getattr(args, "host", None) is not None:
        cfg.host = args.host
        changed.append("host")
    if getattr(args, "port", None) is not None:
        cfg.port = int(args.port)
        changed.append("port")
    if getattr(args, "context", None) is not None:
        cfg.context = int(args.context)
        changed.append("context")
    if getattr(args, "global_kv", None) is not None:
        cfg.global_kv = args.global_kv
        changed.append("global_kv")
    if getattr(args, "reasoning_effort", None) is not None:
        cfg.reasoning_effort = args.reasoning_effort
        changed.append("reasoning_effort")
    if getattr(args, "router_mode", None) is not None:
        cfg.router_mode = args.router_mode
        changed.append("router_mode")
    if getattr(args, "gpu_expert_cache_mb", None) is not None:
        if int(args.gpu_expert_cache_mb) < 0:
            raise ValueError("--gpu-expert-cache-mb must be nonnegative")
        cfg.gpu_expert_cache_mb = int(args.gpu_expert_cache_mb)
        changed.append("gpu_expert_cache_mb")
    if getattr(args, "drafter", None) is not None:
        raw_d = str(args.drafter).strip()
        cfg.drafter = None if raw_d in ("", "auto") else raw_d
        changed.append("drafter")
    if getattr(args, "swift", None) is not None:
        cfg.swift_overlay = bool(args.swift)
        changed.append("swift_overlay")
    if getattr(args, "preset", None) is not None:
        raw_preset = str(args.preset).strip()
        cfg.preset = None if raw_preset in ("", "auto") else raw_preset
        changed.append("preset")
    if getattr(args, "cache_gb", None) is not None:
        val = float(args.cache_gb)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError("--cache-gb must be finite and nonnegative")
        cfg.cache_gb = val
        changed.append("cache_gb")
    if getattr(args, "capacity", None) is not None:
        cfg.capacity = normalize_capacity(int(args.capacity))
        changed.append("capacity")
    if getattr(args, "reset_sampling", False):
        cfg.temp = None
        cfg.top_p = None
        cfg.top_k = None
        changed.extend(["temp", "top_p", "top_k"])
    if getattr(args, "temp", None) is not None:
        val = float(args.temp)
        if not math.isfinite(val) or not (0.0 <= val <= 2.0):
            raise ValueError("--temp must be in [0.0, 2.0]")
        cfg.temp = val
        changed.append("temp")
    if getattr(args, "top_p", None) is not None:
        val = float(args.top_p)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError("--top-p must be in [0.0, 1.0]")
        cfg.top_p = val
        changed.append("top_p")
    if getattr(args, "top_k", None) is not None:
        val = int(args.top_k)
        if val < 0:
            raise ValueError("--top-k must be nonnegative")
        cfg.top_k = val
        changed.append("top_k")

    if is_mistral5_model(cfg.model) and cfg.swift_overlay:
        if getattr(args, "swift", None) is True:
            raise ValueError(
                "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
                "(18.6GB, 14.0GB, or 11.8GB); Mistral 5 Nano is not supported."
            )
        cfg.swift_overlay = False

    selected_variant = lookup_variant(cfg.model)
    if selected_variant is not None and selected_variant.is_split and cfg.swift_overlay:
        if getattr(args, "swift", None) is True:
            raise ValueError(
                "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
                "(18.6GB, 14.0GB, or 11.8GB); split checkpoints are not supported."
            )
        cfg.swift_overlay = False

    if getattr(args, "hf_home", None) is not None:
        cfg.hf_home = args.hf_home or None
        changed.append("hf_home")
    if getattr(args, "prompt_cache_dir", None) is not None:
        cfg.prompt_cache_dir = args.prompt_cache_dir or None
        changed.append("prompt_cache_dir")
    if getattr(args, "prompt_cache_gb", None) is not None:
        cfg.prompt_cache_gb = float(args.prompt_cache_gb)
        changed.append("prompt_cache_gb")
    if getattr(args, "require_external_volume", None) is not None:
        cfg.require_external_volume = bool(args.require_external_volume)
        changed.append("require_external_volume")
    elif (getattr(args, "hf_home", None) is not None and _volume_root_for_path(cfg.hf_home)) or (
        getattr(args, "prompt_cache_dir", None) is not None and _volume_root_for_path(cfg.prompt_cache_dir)
    ):
        cfg.require_external_volume = True
    if getattr(args, "start_on_login", None) is not None:
        cfg.start_on_login = bool(args.start_on_login)
        changed.append("start_on_login")
    if getattr(args, "auto_start", None) is not None:
        cfg.auto_start_server = bool(args.auto_start)
        changed.append("auto_start_server")
    if getattr(args, "keep_running", None) is not None:
        cfg.keep_running_in_background = bool(args.keep_running)
        changed.append("keep_running_in_background")

    return changed


def _cmd_service_install(args: argparse.Namespace) -> int:
    """Update shared `config.json` and install the user LaunchAgent plist."""
    _ensure_macos()
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    log_path = default_log_path()

    cfg = load_config(cfg_path)
    _apply_config_flags(cfg, args)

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
    if is_mistral5_model(cfg.model):
        print(f"Residency preset:      {cfg.preset or 'auto'}")
        if cfg.cache_gb is not None:
            print(f"Expert LRU cache:      {cfg.cache_gb} GB")
    else:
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
    """Start the server via LaunchAgent (when installed/configured) or detached background process."""
    cfg = load_config(cfg_path)
    vol_err = check_external_volumes(cfg)
    if vol_err:
        print(f"error: {vol_err}", file=sys.stderr)
        return 1

    existing = fetch_server_status(cfg, timeout=1.0)
    if existing is not None and str(existing.get("phase") or "") != "error":
        loaded = _is_service_loaded() if platform.system() == "Darwin" else False
        mgr = _format_manager_label(_detect_server_manager(existing, loaded=loaded))
        phase = str(existing.get("phase") or existing.get("status") or "ready").upper()
        pid = existing.get("pid")
        pid_str = f", pid {pid}" if pid else ""
        print(f"Already running ({phase}{pid_str}, {mgr}) on {_http_base_url(cfg)}/v1")
        return 0

    use_launchd = plist_path.exists() or cfg.keep_running_in_background
    if use_launchd:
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
    else:
        if not cfg_path.exists():
            save_config(cfg, cfg_path)
        _launch_detached_server(cfg, cfg_path, default_log_path())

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
    print("Watch progress with `lamq6 status --watch` or `lamq6 service logs -f`.")
    return 0


def _service_stop(cfg_path: Path, plist_path: Path) -> int:
    """Stop the running server cleanly, whether managed by LaunchAgent, Menu Bar App, or background CLI."""
    cfg = load_config(cfg_path)
    stopped_any = False

    if _is_service_loaded():
        domain = _launchctl_domain()
        target = f"{domain}/{LAUNCH_AGENT_LABEL}"
        _run_launchctl(["bootout", target])
        for _ in range(50):
            if not _is_service_loaded() and fetch_server_status(cfg, timeout=0.5) is None:
                break
            time.sleep(0.1)
        stopped_any = True

    live = fetch_server_status(cfg, timeout=1.0)
    if live is not None:
        mgr = _format_manager_label(_detect_server_manager(live, loaded=False))
        pid = _terminate_live_server(cfg, live)
        if pid is not None:
            print(f"Server stopped (pid {pid}, {mgr}).")
            return 0
        print("error: server is running but could not be signalled cleanly.", file=sys.stderr)
        return 1

    if stopped_any:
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


def _collect_status_snapshot(cfg_path: Path, plist_path: Path, log_path: Path) -> tuple[ServiceConfig, dict[str, Any]]:
    cfg = load_config(cfg_path)
    installed = plist_path.exists()
    loaded = _is_service_loaded() if platform.system() == "Darwin" else False
    live = fetch_server_status(cfg, timeout=1.5)
    vol_err = check_external_volumes(cfg)
    manager = _detect_server_manager(live, loaded=loaded)
    menu_bar_running = _is_menu_bar_app_running()
    ts_state = query_tailscale_state(target_port=cfg.port)
    cache_info = (
        live.get("prompt_cache")
        if isinstance(live, dict) and live.get("prompt_cache") is not None
        else _disk_cache_usage(Path(cfg.prompt_cache_dir).expanduser() if cfg.prompt_cache_dir else None)
    )
    pid = live.get("pid") if isinstance(live, dict) else None
    payload = {
        "installed": installed,
        "loaded": loaded,
        "running": live is not None,
        "manager": manager,
        "pid": pid,
        "menu_bar_app_running": menu_bar_running,
        "config_path": str(cfg_path),
        "plist_path": str(plist_path),
        "log_path": str(log_path),
        "endpoint": f"{_http_base_url(cfg)}/v1",
        "external_volume_warning": vol_err,
        "tailscale": ts_state.to_dict(),
        "config": cfg.to_dict(),
        "server": live,
        "prompt_cache": cache_info,
    }
    return cfg, payload


def _render_status_text(cfg: ServiceConfig, payload: dict[str, Any]) -> str:
    live = payload.get("server")
    installed = bool(payload["installed"])
    loaded = bool(payload["loaded"])
    manager = str(payload["manager"])
    pid = payload.get("pid")
    menu_bar_running = bool(payload.get("menu_bar_app_running"))
    ts = payload.get("tailscale") or {}
    cache_info = payload.get("prompt_cache")
    vol_err = payload.get("external_volume_warning")

    if isinstance(live, dict):
        phase = str(live.get("phase") or live.get("status") or "ready").lower()
        active_reqs = int(live.get("active_requests") or 0)
        if phase == "ready" and (live.get("busy") or active_reqs > 0):
            n = max(1, active_reqs)
            state_str = f"BUSY ({n} active request{'s' if n != 1 else ''})"
        elif phase == "downloading":
            dl = live.get("download") or {}
            prog = dl.get("progress")
            pct = f" {int(round(float(prog) * 100))}%" if prog is not None else ""
            state_str = f"DOWNLOADING{pct}"
        elif phase == "error":
            err_msg = live.get("error") or "unknown error"
            state_str = f"ERROR ({err_msg})"
        else:
            state_str = phase.replace("_", " ").upper()
    else:
        state_str = "STARTING" if loaded else "STOPPED"

    mgr_label = _format_manager_label(manager)
    mgr_parts: list[str] = []
    if isinstance(pid, int) and pid > 0:
        mgr_parts.append(f"pid {pid}")
    if isinstance(live, dict):
        up = _format_uptime(live.get("uptime_s"))
        if up:
            mgr_parts.append(f"up {up}")
    if manager == "stopped" and menu_bar_running:
        mgr_parts.append("Menu Bar App open")
    elif manager != "menu_bar_app" and menu_bar_running:
        mgr_parts.append("Menu Bar App synced")
    if installed:
        mgr_parts.append(f"LaunchAgent {'loaded' if loaded else 'unloaded'}")
    mgr_line = f"{mgr_label} ({', '.join(mgr_parts)})" if mgr_parts else mgr_label

    model_str = str((live or {}).get("model") or cfg.model)
    variant = lookup_variant(model_str) or lookup_mistral5_variant(model_str)
    is_nano = is_mistral5_model(model_str) or str((live or {}).get("format") or "") in MISTRAL5_MANIFEST_FORMATS
    model_id = (live or {}).get("model_id") or cfg.model_id
    model_display = variant.display_name if variant is not None else model_str
    if model_id and model_id != model_display:
        model_display = f"{model_display} ({model_id})"

    swift_active = False if is_nano else (bool((live or {}).get("swift_overlay")) if isinstance(live, dict) else bool(cfg.swift_overlay))
    variant_str = "Swift (BF16 attention)" if swift_active else "Stock"
    preset_val = ((live or {}).get("preset") if isinstance(live, dict) else None) or cfg.preset or "auto"

    cap_active = (live or {}).get("capacity") if isinstance(live, dict) else None
    if cap_active is None:
        cap_active = cfg.capacity
    ctx_val = (live or {}).get("context_length") if isinstance(live, dict) else None
    if ctx_val is None:
        ctx_val = cfg.context
    if is_nano:
        kv_raw = str(((live or {}).get("kv_mode") if isinstance(live, dict) else None) or "fp8").upper()
    else:
        kv_raw = str(((live or {}).get("kv_mode") if isinstance(live, dict) else None) or cfg.global_kv).upper()
    kv_str = "Q8" if kv_raw == "Q8_0" else ("Q4" if kv_raw == "Q4_0" else kv_raw)
    drafter_val = (live or {}).get("drafter") if isinstance(live, dict) else None
    if drafter_val is None:
        drafter_val = cfg.drafter or "auto"
    runtime_bits = [f"{_format_context(ctx_val)} ctx", f"{kv_str} KV", f"drafter {drafter_val}", f"capacity {int(cap_active)}%"]

    lines = [
        f"Status:       {state_str}",
        f"Manager:      {mgr_line}",
        f"Endpoint:     {payload['endpoint']}",
    ]
    if ts.get("installed"):
        if ts.get("is_serving") and ts.get("api_base_url"):
            lines.append(f"Tailscale:    {ts['api_base_url']} (on)")
        elif ts.get("running"):
            lines.append("Tailscale:    off")
        else:
            lines.append("Tailscale:    stopped")
    lines.append(f"Model:        {model_display}")
    if is_nano:
        residency_note = f"{preset_val} ({cfg.cache_gb} GB cache)" if cfg.cache_gb is not None else str(preset_val)
        lines.append(f"Residency:    {residency_note}")
    else:
        lines.append(f"Variant:      {variant_str}")
    lines.append(f"Runtime:      {' · '.join(runtime_bits)}")

    if isinstance(live, dict):
        mem = live.get("memory") or {}
        active_gb = (mem.get("active_bytes") or 0) / 1e9
        ws_gb = (mem.get("recommended_working_set_bytes") or 0) / 1e9
        if active_gb > 0:
            ws_note = f" / {ws_gb:.1f} GB Metal budget" if ws_gb > 0 else ""
            lines.append(f"Memory:       {active_gb:.2f} GB active{ws_note}")
        if live.get("last_generation_tps"):
            lines.append(f"Speed:        {float(live['last_generation_tps']):.1f} tok/s")

    expert_cache = live.get("gpu_expert_cache") if isinstance(live, dict) else None
    if isinstance(expert_cache, dict) and int(expert_cache.get("budget_mb") or 0) > 0:
        hit_pct = float(expert_cache.get("hit_rate") or 0.0) * 100.0
        lines.append(f"Expert cache: {int(expert_cache['budget_mb'])} MiB ({hit_pct:.1f}% hit)")
    elif not is_nano and cfg.gpu_expert_cache_mb > 0:
        lines.append(f"Expert cache: {cfg.gpu_expert_cache_mb} MiB")

    if cache_info and cache_info.get("enabled"):
        used_gb = (cache_info.get("used_bytes") or 0) / 1e9
        cnt = cache_info.get("snapshot_count") or 0
        lines.append(f"Prompt cache: {used_gb:.2f} GB ({cnt} snapshots) in {cache_info.get('dir')}")
    else:
        lines.append("Prompt cache: disabled")
    if vol_err:
        lines.append(f"Warning:      {vol_err}")
    return "\n".join(lines)


def _cmd_service_status(args: argparse.Namespace) -> int:
    """Handle `lamq6 service status` and `lamq6 status` across Menu Bar App, launchd, and background servers."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    log_path = default_log_path()
    watch = bool(getattr(args, "watch", False))

    if not watch:
        cfg, payload = _collect_status_snapshot(cfg_path, plist_path, log_path)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_render_status_text(cfg, payload))
        return 0

    is_tty = sys.stdout.isatty()
    try:
        while True:
            cfg, payload = _collect_status_snapshot(cfg_path, plist_path, log_path)
            if args.json:
                print(json.dumps(payload), flush=True)
            else:
                if is_tty:
                    sys.stdout.write("\x1b[2J\x1b[H")
                stamp = time.strftime("%H:%M:%S")
                print(f"{_render_status_text(cfg, payload)}\n\nUpdated {stamp} — Ctrl-C to exit", flush=True)
            time.sleep(1.5)
    except KeyboardInterrupt:
        return 0


def _cmd_service_capacity(args: argparse.Namespace) -> int:
    """View or live-update inference capacity (20%–100% in 10% steps) without reloading the model."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    cfg = load_config(cfg_path)
    live = fetch_server_status(cfg, timeout=1.5)

    if args.value is None:
        live_cap = live.get("capacity") if isinstance(live, dict) else None
        out = {
            "configured_capacity": cfg.capacity,
            "live_capacity": live_cap,
            "running": live is not None,
        }
        if args.json:
            print(json.dumps(out, indent=2))
        elif live_cap is not None:
            print(f"Capacity: {int(live_cap)}% (live)")
        else:
            print(f"Capacity: {cfg.capacity}% (configured, server stopped)")
        return 0

    normalized = normalize_capacity(int(args.value))
    cfg.capacity = normalized
    save_config(cfg, cfg_path)

    applied_live = False
    if live is not None:
        ok, code, detail = _post_capacity_live(cfg, normalized)
        if ok:
            applied_live = True
        else:
            print(f"warning: saved {normalized}% to config, but live update failed (HTTP {code}): {detail}", file=sys.stderr)

    if args.json:
        print(json.dumps({"capacity": normalized, "applied_live": applied_live}, indent=2))
    elif applied_live:
        print(f"Capacity set to {normalized}% (applied live).")
    else:
        print(f"Capacity set to {normalized}% (saved; applies on next start).")
    return 0


def _cmd_service_tailscale(args: argparse.Namespace) -> int:
    """Inspect or toggle `tailscale serve` for the local server port without restarting the model."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    cfg = load_config(cfg_path)
    action = str(getattr(args, "action", None) or "status").lower()

    if action == "status":
        state = query_tailscale_state(target_port=cfg.port)
        err = None
    elif action == "on":
        state, err = set_tailscale_serve(enable=True, local_port=cfg.port)
    elif action == "off":
        state, err = set_tailscale_serve(enable=False, local_port=cfg.port)
    else:
        raise ValueError(f"Unknown tailscale action {action!r}; expected status, on, or off")

    if args.json:
        payload = state.to_dict()
        if err:
            payload["error"] = err
        print(json.dumps(payload, indent=2))
        return 1 if err else 0

    if err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    if not state.installed:
        print("Tailscale: not installed")
    elif not state.running:
        print("Tailscale: installed, not running")
    elif state.is_serving and state.api_base_url:
        print(f"Tailscale: ON ({state.api_base_url})")
    else:
        dns = f" ({state.node_dns_name})" if state.node_dns_name else ""
        print(f"Tailscale: OFF{dns}")
    return 0


def _cmd_service_config(args: argparse.Namespace) -> int:
    """View or update shared `config.json` (used by both Menu Bar App and CLI) without installing launchd."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    cfg = load_config(cfg_path)

    changed = _apply_config_flags(cfg, args)
    if not changed:
        if args.json:
            print(json.dumps(cfg.to_dict(), indent=2))
        else:
            print(f"Config:        {cfg_path}")
            print(f"Model:         {cfg.model}")
            if is_mistral5_model(cfg.model):
                print(f"Residency:     {cfg.preset or 'auto'}")
                if cfg.cache_gb is not None:
                    print(f"Cache GB:      {cfg.cache_gb}")
                print(f"Endpoint:      {_http_base_url(cfg)}/v1")
                print(f"Context / KV:  {_format_context(cfg.context)} / fp8")
            else:
                print(f"Variant:       {'Swift (BF16 attention)' if cfg.swift_overlay else 'Stock'}")
                print(f"Endpoint:      {_http_base_url(cfg)}/v1")
                print(f"Context / KV:  {_format_context(cfg.context)} / {cfg.global_kv}")
            print(f"Drafter:       {cfg.drafter or 'auto'}")
            print(f"Effort:        {cfg.reasoning_effort}")
            print(f"Capacity:      {cfg.capacity}%")
            print(f"HF Home:       {cfg.hf_home or '(default)'}")
            print(f"Prompt cache:  {cfg.prompt_cache_dir or 'disabled'}")
        return 0

    save_config(cfg, cfg_path)
    if plist_path.exists():
        write_launch_agent_plist(cfg, plist_path=plist_path, config_path=cfg_path, log_path=default_log_path())

    live = fetch_server_status(cfg, timeout=1.0)
    reloaded = False
    applied_live = False
    if changed == ["capacity"] and live is not None:
        ok, _, _ = _post_capacity_live(cfg, cfg.capacity)
        applied_live = ok
    elif getattr(args, "reload", False) and live is not None:
        _ensure_macos()
        _service_stop(cfg_path, plist_path)
        rc = _service_start(cfg_path, plist_path, wait_seconds=float(getattr(args, "wait", 5.0)))
        if rc != 0:
            return rc
        reloaded = True

    if args.json:
        print(json.dumps({"updated": changed, "reloaded": reloaded, "applied_live": applied_live, "config": cfg.to_dict()}, indent=2))
        return 0

    print(f"Updated {', '.join(changed)} in {cfg_path}")
    if applied_live:
        print(f"Applied capacity ({cfg.capacity}%) live.")
    elif not reloaded and live is not None:
        print("Server is running — run `lamq6 service restart` (or pass `--reload`) to apply changes.")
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
    os.environ["LAMQ_CONFIG_PATH"] = str(cfg_path)
    if cfg.prompt_cache_dir:
        Path(cfg.prompt_cache_dir).expanduser().mkdir(parents=True, exist_ok=True)
    from .server import main as serve_main

    return int(serve_main(build_serve_argv(cfg)))


def _post_profile_apply_live(
    cfg: ServiceConfig,
    profile_id: str,
    *,
    allow_download: bool = False,
) -> tuple[bool, int, str]:
    """Send `POST /v1/profiles/<id>/apply` to a running loopback server."""
    url = f"{_http_base_url(cfg)}/v1/profiles/{profile_id}/apply"
    body = json.dumps({"allow_download": bool(allow_download)}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    api_key = os.environ.get("LAMQ_API_KEY")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return True, int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return False, int(exc.code), detail
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, 0, str(exc)


def _format_profile_summary(prof: ServerProfile) -> str:
    parts = [prof.model.split("/")[-1] or prof.model]
    parts.append(f"drafter={prof.drafter or 'auto'}")
    if is_mistral5_model(prof.model) and prof.preset:
        parts.append(f"preset={prof.preset}")
    elif not is_mistral5_model(prof.model) and prof.router_mode:
        parts.append(f"router={prof.router_mode}")
    parts.append(f"effort={prof.reasoning_effort}")
    if prof.temp is not None:
        parts.append(f"temp={prof.temp:g}")
    return ", ".join(parts)


def _cmd_service_profile(args: argparse.Namespace) -> int:
    """List, save, apply, or delete saved server profiles in shared `config.json`."""
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    plist_path = default_plist_path()
    cfg = load_config(cfg_path)
    action = str(args.profile_command)

    if action == "list":
        if args.json:
            print(
                json.dumps(
                    {
                        "active_profile": cfg.active_profile,
                        "profiles": [p.to_dict() for p in cfg.profiles],
                    },
                    indent=2,
                )
            )
            return 0
        if not cfg.profiles:
            print("No saved profiles.")
            return 0
        for prof in cfg.profiles:
            mark = "*" if cfg.active_profile == prof.id else " "
            print(f"{mark} {prof.id:<14s} {prof.name:<16s} {_format_profile_summary(prof)}")
        return 0

    if action == "save":
        raw_name = str(args.name).strip()
        pid = normalize_profile_id(getattr(args, "id", None) or raw_name)
        if not pid:
            print("error: profile name must contain at least one letter or digit", file=sys.stderr)
            return 2
        existing = cfg.find_profile(pid)
        draft_cfg = ServiceConfig.from_dict(cfg.to_dict())
        if existing is not None and not getattr(args, "from_current", False):
            draft_cfg.apply_profile(existing.id)
        try:
            _apply_config_flags(draft_cfg, args)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        prof = draft_cfg.capture_profile(raw_name, profile_id=pid)
        cfg.upsert_profile(prof)
        save_config(cfg, cfg_path)
        if args.json:
            print(json.dumps({"saved": prof.to_dict(), "profiles": [p.to_dict() for p in cfg.profiles]}, indent=2))
        else:
            print(f"Saved profile '{prof.name}' ({prof.id}): {_format_profile_summary(prof)}")
        return 0

    if action == "delete":
        removed = cfg.delete_profile(str(args.id))
        if removed is None:
            print(f"error: profile {args.id!r} not found", file=sys.stderr)
            return 1
        save_config(cfg, cfg_path)
        if args.json:
            print(json.dumps({"deleted": removed.id, "active_profile": cfg.active_profile}, indent=2))
        else:
            print(f"Deleted profile '{removed.name}' ({removed.id}).")
        return 0

    if action == "apply":
        prof = cfg.find_profile(str(args.id))
        if prof is None:
            print(f"error: profile {args.id!r} not found", file=sys.stderr)
            return 1
        live = fetch_server_status(cfg, timeout=1.5)
        if live is not None:
            ok, code, detail = _post_profile_apply_live(
                cfg,
                prof.id,
                allow_download=bool(getattr(args, "allow_download", False)),
            )
            if not ok:
                print(f"error: server rejected profile switch (HTTP {code}): {detail}", file=sys.stderr)
                return 1
            cfg.apply_profile(prof.id)
            save_config(cfg, cfg_path)
            if plist_path.exists():
                write_launch_agent_plist(cfg, plist_path=plist_path, config_path=cfg_path, log_path=default_log_path())
            wait_s = float(getattr(args, "wait", 5.0))
            deadline = time.monotonic() + max(0.0, wait_s)
            final_status = None
            while time.monotonic() < deadline:
                final_status = fetch_server_status(cfg, timeout=1.5)
                if isinstance(final_status, dict) and final_status.get("phase") in ("ready", "error"):
                    break
                time.sleep(0.5)
            if args.json:
                print(
                    json.dumps(
                        {
                            "applied": prof.to_dict(),
                            "live_reload": True,
                            "status": final_status,
                        },
                        indent=2,
                    )
                )
            else:
                phase = final_status.get("phase") if isinstance(final_status, dict) else "loading"
                print(f"Applied profile '{prof.name}' ({prof.id}) live (phase: {phase}).")
            return 0

        cfg.apply_profile(prof.id)
        save_config(cfg, cfg_path)
        if plist_path.exists():
            write_launch_agent_plist(cfg, plist_path=plist_path, config_path=cfg_path, log_path=default_log_path())
        if args.json:
            print(json.dumps({"applied": prof.to_dict(), "live_reload": False}, indent=2))
        else:
            print(f"Applied profile '{prof.name}' ({prof.id}) to {cfg_path} (server stopped; applies on next start).")
        return 0

    return 2


def _cmd_service_hardware(args: argparse.Namespace) -> int:
    """Emit detected Mac hardware, recommended Qwen4 and Mistral 5 Nano tiers, volumes, and local cache JSON."""
    hw = detect_hardware(use_mlx=False)
    rec, router_mode = recommend_qwen4(hw.total_ram_gb)
    m5_rec, m5_preset = recommend_mistral5(hw.total_ram_gb)
    cfg = load_config()
    out = {
        "hardware": hw.to_dict(),
        "recommended_model": rec.repo_id,
        "recommended_router_mode": router_mode,
        "recommended_mistral5_model": m5_rec.repo_id,
        "recommended_mistral5_preset": m5_preset,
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


def _add_shared_config_args(parser: argparse.ArgumentParser) -> None:
    """Register shared config flags used by both `lamq6 service install` and `lamq6 service config`."""
    parser.add_argument("--config", default=None, help="override path to config.json")
    parser.add_argument(
        "--model",
        default=None,
        help="model shorthand (18.6gb, 14gb, 11.8gb, 5.3gb, 3.5gb, nano-38gb, nano-32gb, nano-24gb), HF repo ID, or local path",
    )
    parser.add_argument("--model-id", default=None, help="API model ID reported by /v1/models")
    parser.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help=f"TCP listen port (default {DEFAULT_PORT})")
    parser.add_argument("--context", type=int, default=None, help="context token limit (default 262144)")
    parser.add_argument("--global-kv", default=None, choices=("q8_0", "q4_0", "bf16"), help="KV cache format")
    parser.add_argument("--reasoning-effort", default=None, choices=("off", "low", "medium", "high", "xhigh"))
    parser.add_argument("--router-mode", default=None, choices=("stock", "balanced", "fast"))
    parser.add_argument(
        "--gpu-expert-cache-mb",
        type=int,
        default=None,
        metavar="MB",
        help="dynamic GPU LRU expert cache budget in MiB for split checkpoints (default 0, disabled)",
    )
    draft_grp = parser.add_mutually_exclusive_group()
    draft_grp.add_argument(
        "--drafter",
        default=None,
        metavar="PATH_OR_REPO",
        help="speculative drafter preset, path, or repo (auto, mtp, dflash2, none)",
    )
    draft_grp.add_argument("--dflash2", dest="drafter", action="store_const", const="dflash2")
    draft_grp.add_argument("--mtp", dest="drafter", action="store_const", const="mtp")
    draft_grp.add_argument("--no-mtp", dest="drafter", action="store_const", const="none")
    parser.add_argument("--full-table", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--swift",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable the Swift-Qwen4-35B-A3B BF16 attention overlay (whole checkpoints only)",
    )
    parser.add_argument(
        "--preset",
        default=None,
        choices=MISTRAL5_AUTO_PRESETS,
        help="Mistral 5 Nano residency preset (auto, all, 24gb_mac, 16gb, 12gb)",
    )
    parser.add_argument(
        "--cache-gb",
        type=float,
        default=None,
        metavar="GB",
        help="Mistral 5 Nano MLX expert LRU cache in decimal GB, overriding --preset",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        choices=VALID_CAPACITIES,
        help="inference duty-cycle capacity percentage (20-100 in 10%% steps, default 100)",
    )
    parser.add_argument("--temp", type=float, default=None, help="default sampling temperature (0.0-2.0)")
    parser.add_argument("--top-p", type=float, default=None, help="default nucleus sampling top-p (0.0-1.0)")
    parser.add_argument("--top-k", type=int, default=None, help="default top-k sampling cutoff (0 disables)")
    parser.add_argument("--reset-sampling", action="store_true", help="clear saved sampling overrides")
    parser.add_argument("--hf-home", default=None, help="directory for Hugging Face model downloads (e.g. external SSD)")
    parser.add_argument("--prompt-cache-dir", default=None, help="opt-in directory for disk prompt cache (off by default)")
    parser.add_argument("--prompt-cache-gb", type=float, default=None, help="disk prompt cache budget in GiB (default 20)")
    parser.add_argument("--require-external-volume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--start-on-login", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--auto-start", action=argparse.BooleanOptionalAction, default=None, help="auto-load model when menu bar app launches")
    parser.add_argument("--keep-running", action=argparse.BooleanOptionalAction, default=None, help="keep server running via LaunchAgent when menu bar app quits")


def add_status_command(sub: argparse._SubParsersAction) -> None:
    """Register the top-level `lamq6 status` shortcut."""
    p_st = sub.add_parser("status", help="show live status of the Menu Bar App or background server")
    p_st.add_argument("--config", default=None, help="override path to config.json")
    p_st.add_argument("-w", "--watch", action="store_true", help="refresh live status every 1.5 seconds")
    p_st.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_st.set_defaults(func=_cmd_service_status)


def add_service_command(sub: argparse._SubParsersAction) -> None:
    """Register the `lamq6 service` subcommand tree."""
    p_svc = sub.add_parser("service", help="view and control the Menu Bar App or background server")
    svc_sub = p_svc.add_subparsers(dest="service_command", required=True)

    p_inst = svc_sub.add_parser("install", help="write shared config and install ~/Library/LaunchAgents plist")
    _add_shared_config_args(p_inst)
    p_inst.add_argument("--start", action="store_true", help="start the service immediately after installing")
    p_inst.add_argument("--wait", type=float, default=5.0, help="seconds to wait for readiness when --start is set")
    p_inst.set_defaults(func=_cmd_service_install)

    p_uninst = svc_sub.add_parser("uninstall", help="stop and remove the LaunchAgent plist")
    p_uninst.add_argument("--config", default=None)
    p_uninst.set_defaults(func=_cmd_service_uninstall)

    p_start = svc_sub.add_parser("start", aliases=["load"], help="start the server (via LaunchAgent or detached background)")
    p_start.add_argument("--config", default=None)
    p_start.add_argument("--wait", type=float, default=5.0, help="seconds to poll startup status")
    p_start.set_defaults(func=_cmd_service_start)

    p_stop = svc_sub.add_parser("stop", aliases=["unload"], help="stop the running server (Menu Bar App, LaunchAgent, or background)")
    p_stop.add_argument("--config", default=None)
    p_stop.set_defaults(func=_cmd_service_stop)

    p_restart = svc_sub.add_parser("restart", aliases=["reload"], help="restart the running server cleanly")
    p_restart.add_argument("--config", default=None)
    p_restart.add_argument("--wait", type=float, default=5.0)
    p_restart.set_defaults(func=_cmd_service_restart)

    p_status = svc_sub.add_parser("status", help="show live server state, memory, speed, Tailscale, and prompt cache")
    p_status.add_argument("--config", default=None)
    p_status.add_argument("-w", "--watch", action="store_true", help="refresh live status every 1.5 seconds")
    p_status.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_status.set_defaults(func=_cmd_service_status)

    p_cfg = svc_sub.add_parser("config", aliases=["set"], help="view or update shared server settings (model, variant, drafter, KV)")
    _add_shared_config_args(p_cfg)
    p_cfg.add_argument("--reload", "--restart", dest="reload", action="store_true", help="restart the running server after updating config")
    p_cfg.add_argument("--wait", type=float, default=5.0, help="seconds to wait for readiness when --reload is set")
    p_cfg.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_cfg.set_defaults(func=_cmd_service_config)

    p_cap = svc_sub.add_parser("capacity", help="view or live-update inference capacity (20-100%%) without reloading")
    p_cap.add_argument("value", nargs="?", type=int, choices=VALID_CAPACITIES, default=None, help="capacity percentage (20-100 in 10%% steps)")
    p_cap.add_argument("--config", default=None)
    p_cap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_cap.set_defaults(func=_cmd_service_capacity)

    p_ts = svc_sub.add_parser("tailscale", help="view or toggle private Tailscale Serve HTTPS proxy")
    p_ts.add_argument("action", nargs="?", choices=("status", "on", "off"), default="status", help="status, on, or off (default: status)")
    p_ts.add_argument("--config", default=None)
    p_ts.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p_ts.set_defaults(func=_cmd_service_tailscale)

    p_logs = svc_sub.add_parser("logs", help="display or follow server logs")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="number of recent log lines")
    p_logs.add_argument("-f", "--follow", action="store_true", help="stream new log lines")
    p_logs.set_defaults(func=_cmd_service_logs)

    p_clean = svc_sub.add_parser("cache-clean", help="delete saved disk prompt cache snapshots")
    p_clean.add_argument("--config", default=None)
    p_clean.set_defaults(func=_cmd_service_cache_clean)

    p_run = svc_sub.add_parser("run", help="run foreground service loop (invoked by launchd or Menu Bar App)")
    p_run.add_argument("--config", default=None)
    p_run.set_defaults(func=_cmd_service_run)

    p_hw = svc_sub.add_parser("hardware", help="print detected Mac RAM, recommended model, and mounted volumes")
    p_hw.set_defaults(func=_cmd_service_hardware)

    p_prof = svc_sub.add_parser("profile", aliases=["profiles"], help="list, save, apply, or delete saved server profiles")
    prof_sub = p_prof.add_subparsers(dest="profile_command", required=True)

    p_pl = prof_sub.add_parser("list", help="list saved server profiles")
    p_pl.add_argument("--config", default=None)
    p_pl.add_argument("--json", action="store_true")
    p_pl.set_defaults(func=_cmd_service_profile)

    p_ps = prof_sub.add_parser("save", help="save or update a named server profile")
    p_ps.add_argument("name", help="profile display name (e.g. Chat, Coding)")
    p_ps.add_argument("--id", default=None, help="explicit profile slug ID")
    p_ps.add_argument("--from-current", action="store_true", help="snapshot current config before applying flags")
    _add_shared_config_args(p_ps)
    p_ps.add_argument("--json", action="store_true")
    p_ps.set_defaults(func=_cmd_service_profile)

    p_pa = prof_sub.add_parser("apply", help="apply a saved profile and reload the running server")
    p_pa.add_argument("id", help="profile ID or name to apply")
    p_pa.add_argument("--config", default=None)
    p_pa.add_argument("--allow-download", action="store_true", help="allow downloading uncached profile weights")
    p_pa.add_argument("--wait", type=float, default=5.0, help="seconds to wait for readiness")
    p_pa.add_argument("--json", action="store_true")
    p_pa.set_defaults(func=_cmd_service_profile)

    p_pd = prof_sub.add_parser("delete", aliases=["rm"], help="delete a saved server profile")
    p_pd.add_argument("id", help="profile ID or name to delete")
    p_pd.add_argument("--config", default=None)
    p_pd.add_argument("--json", action="store_true")
    p_pd.set_defaults(func=_cmd_service_profile)


def add_app_command(sub: argparse._SubParsersAction) -> None:
    """Register the `lamq6 app` subcommand."""
    p_app = sub.add_parser("app", help="build, install, or launch the native macOS menu bar app")
    p_app.add_argument("--build", action="store_true", help="rebuild LookAtMyQuant-6.app from macos/")
    p_app.add_argument("--install", action="store_true", help="install LookAtMyQuant-6.app into ~/Applications")
    p_app.add_argument("--system", action="store_true", help="with --install, install into /Applications instead")
    p_app.add_argument("--no-open", action="store_true", help="do not launch the app after building/installing")
    p_app.set_defaults(func=_cmd_app)
