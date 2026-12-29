"""Runtime settings, model catalog projection, and safe model load/unload lifecycle management."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable

from ..catalog import (
    GLIMMER_CATALOG,
    GLIMMER_MANIFEST_FILE,
    GLIMMER_MANIFEST_FORMATS,
    MISTRAL5_AUTO_PRESETS,
    MISTRAL5_CATALOG,
    QWEN4_CATALOG,
    SMALL_MLX_CATALOG,
    GlimmerVariant,
    Mistral5Variant,
    MlxLmVariant,
    Qwen4Variant,
    detect_hardware,
    fit_rating,
    glimmer_fit_rating,
    hf_home_dir,
    is_glimmer_model,
    is_mistral5_model,
    lookup_glimmer_variant,
    lookup_mistral5_variant,
    lookup_mlx_lm_variant,
    lookup_variant,
    mistral5_fit_rating,
    mlx_lm_fit_rating,
    recommend_glimmer,
    recommend_glimmer_kv_mode,
    recommend_mistral5,
    recommend_mistral5_preset,
    recommend_qwen4,
    resolve_variant_shorthand,
    scan_local_models,
    swift_overlays_dir,
)
from ..common.capacity import VALID_CAPACITIES, normalize_capacity
from ..common.mlx_lm_adapter import MLX_LM_FORMAT, detect_mlx_lm_model_type
from ..common.sysmem import read_system_memory
from ..mistral5 import FORMATS as NANO_FORMATS
from ..model_config import ModelDefaults, model_defaults_for_family, model_defaults_for_format
from ..service import ServiceConfig, check_external_volumes
from .protocols import EFFORTS, RequestError, _qwen4_effort, server_log

SUPPORTED_SERVE_FORMATS: frozenset[str] = frozenset(
    {
        "inkling2-packed",
        "qwen4-packed-1",
        MLX_LM_FORMAT,
        "fermion-neutrino2",
        *NANO_FORMATS,
        *GLIMMER_MANIFEST_FORMATS,
    }
)
TRANSITION_PHASES: frozenset[str] = frozenset({"starting", "downloading", "loading", "warming_up", "unloading"})

_MUTABLE_SETTING_KEYS: frozenset[str] = frozenset({
    "capacity",
    "reasoning_effort",
    "repeat_guard",
    "temp",
    "top_p",
    "top_k",
    "min_p",
    "reset_sampling",
    "max_tokens",
    "seed",
    "context_length",
})
_LOAD_REQUEST_KEYS: frozenset[str] = frozenset({
    "model",
    "model_id",
    "swift",
    "preset",
    "router_mode",
    "context",
    "global_kv",
    "global_sparse_k",
    "ane_prefill",
    "drafter",
    "gpu_expert_cache_mb",
    "cache_gb",
    "allow_download",
})
_MISTRAL5_CATALOG_PRESETS: tuple[str, ...] = ("auto", "all", "24gb_mac", "16gb", "12gb")
_MAX_KNOWN_LOCAL_PATHS = 64
_HW_PROFILE_LOCK = threading.Lock()
_HW_PROFILE_CACHE: tuple[Any, Any] | None = None


def _cached_hardware_profile() -> Any:
    """Cache the immutable host hardware profile per `detect_hardware` function to avoid `sysctl` subprocesses."""
    global _HW_PROFILE_CACHE
    fn = detect_hardware
    cached = _HW_PROFILE_CACHE
    if cached is not None and cached[0] is fn:
        return cached[1]
    hw = fn(use_mlx=False)
    with _HW_PROFILE_LOCK:
        if _HW_PROFILE_CACHE is None or _HW_PROFILE_CACHE[0] is not fn:
            _HW_PROFILE_CACHE = (fn, hw)
        return _HW_PROFILE_CACHE[1]


def engine_vision_supported(engine: Any) -> bool:
    """Return True when the loaded engine can process multimodal image inputs."""
    if engine is None:
        return False
    explicit = getattr(engine, "vision_supported", None)
    if isinstance(explicit, bool):
        return explicit
    fmt = getattr(engine, "fmt", None)
    if fmt == "qwen4-packed-1" or getattr(engine, "is_qwen4", False):
        rt = getattr(engine, "rt", None)
        if rt is not None:
            return getattr(rt, "vision", None) is not None
        return True
    if fmt in NANO_FORMATS:
        model_obj = getattr(engine, "m", None)
        return (
            getattr(model_obj, "vision", None) is not None
            and getattr(engine, "_nano_vision_config", None) is not None
        )
    return False


def _engine_drafter_name(engine: Any, args: Any, is_nano: bool) -> str | None:
    """Resolve the human-readable active drafter identifier for telemetry payloads."""
    if engine is None:
        return None
    eng_drafter = getattr(engine, "drafter", None)
    if eng_drafter is None:
        return "none"
    if getattr(eng_drafter, "is_dflash2", False):
        return "dflash2"
    explicit_name = getattr(eng_drafter, "name", None)
    if isinstance(explicit_name, str) and explicit_name:
        return explicit_name
    if getattr(engine, "fmt", None) in GLIMMER_MANIFEST_FORMATS:
        return "dflash2"
    if is_nano:
        raw_d = getattr(args, "drafter", None) if args is not None else None
        if raw_d in ("mtp_rtr2", "mtp_stock"):
            return str(raw_d)
        return str(getattr(args, "mtp_variant", "mtp_rtr2") or "mtp_rtr2")
    return "mtp"


def _default_repeat_guard(no_repeat_guard: bool = False) -> bool:
    if no_repeat_guard:
        return False
    return os.environ.get("LAMQ_REPEAT_GUARD", "1").strip().lower() not in ("0", "false", "no", "off")


def _engine_max_context(engine: Any) -> int | None:
    if engine is None:
        return None
    model_obj = getattr(engine, "m", None)
    cfg = getattr(model_obj, "config", None) or getattr(model_obj, "cfg", None)
    for attr in ("max_position_embeddings", "max_seq_len"):
        raw = getattr(cfg, attr, None)
        if isinstance(raw, int) and raw >= 2:
            return raw
    return None


def _available_efforts_for_engine(engine: Any) -> list[str]:
    fmt = getattr(engine, "fmt", None) if engine is not None else None
    if fmt == "qwen4-packed-1":
        return list(dict.fromkeys(map(_qwen4_effort, EFFORTS)))
    if fmt in NANO_FORMATS:
        return ["low", "high", "max"]
    if fmt in GLIMMER_MANIFEST_FORMATS:
        return ["off", "low", "medium", "high"]
    if fmt == MLX_LM_FORMAT:
        if getattr(engine, "model_type", None) == "lfm3":
            return ["off", "high"]
        return ["off"]
    if fmt == "fermion-neutrino2":
        return ["off", "low", "medium", "high", "xhigh"]
    return list(EFFORTS)


def _normalize_effort_for_engine(effort: str, engine: Any) -> str:
    """Map canonical `EFFORTS` values into the active engine's supported `available_reasoning_efforts`."""
    fmt = getattr(engine, "fmt", None) if engine is not None else None
    if fmt == "qwen4-packed-1":
        return _qwen4_effort(effort)
    if fmt in NANO_FORMATS:
        from ..mistral5.tokenizer import normalize_effort

        try:
            return normalize_effort(effort)
        except ValueError:
            return "high"
    if fmt in GLIMMER_MANIFEST_FORMATS:
        norm = effort.strip().lower()
        if norm in ("none", "off"):
            return "off"
        if norm in ("minimal", "low"):
            return "low"
        if norm == "medium":
            return "medium"
        return "high"
    if fmt == MLX_LM_FORMAT:
        if getattr(engine, "model_type", None) == "lfm3":
            return "off" if effort in ("off", "none") else "high"
        return "off"
    if fmt == "fermion-neutrino2":
        from .fermion_engine import normalize_neutrino2_effort

        try:
            return normalize_neutrino2_effort(effort)
        except RequestError:
            return "medium"
    return effort


def _check_optional_float(payload: dict[str, Any], key: str, *, low: float, high: float) -> float | None:
    val = payload[key]
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise RequestError(400, f"{key} must be a finite number or null")
    fval = float(val)
    if not low <= fval <= high:
        raise RequestError(400, f"{key} must be in [{low}, {high}]")
    return fval


def _check_optional_int(payload: dict[str, Any], key: str, *, low: int, high: int | None = None) -> int | None:
    val = payload[key]
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise RequestError(400, f"{key} must be an integer or null")
    if val < low or (high is not None and val > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise RequestError(400, f"{key} must be {bound}")
    return val


class RuntimeSettings:
    """Thread-safe live runtime settings keeping user overrides separate from per-model defaults."""

    def __init__(
        self,
        *,
        reasoning_effort: str = "medium",
        repeat_guard: bool = True,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        context_override: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.reasoning_effort = reasoning_effort
        self.repeat_guard = bool(repeat_guard)
        self.temp_override = temp
        self.top_p_override = top_p
        self.top_k_override = top_k
        self.min_p_override = min_p
        self.max_tokens = max_tokens
        self.seed = seed
        self.context_override = context_override

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> RuntimeSettings:
        """Capture explicit CLI overrides before `Engine._load()` resolves family defaults."""
        return cls(
            reasoning_effort=str(getattr(args, "reasoning_effort", "medium") or "medium"),
            repeat_guard=_default_repeat_guard(bool(getattr(args, "no_repeat_guard", False))),
            temp=getattr(args, "temp", None),
            top_p=getattr(args, "top_p", None),
            top_k=getattr(args, "top_k", None),
            min_p=getattr(args, "min_p", None),
            max_tokens=getattr(args, "max_tokens", None),
            seed=getattr(args, "seed", None),
            context_override=getattr(args, "context", None),
        )

    def apply_profile_overrides(self, updates: dict[str, Any]) -> None:
        """Atomically replace profile-managed reasoning, sampling, and context overrides before reload."""
        with self._lock:
            if "reasoning_effort" in updates and updates["reasoning_effort"] is not None:
                self.reasoning_effort = str(updates["reasoning_effort"])
            if "temp" in updates:
                self.temp_override = updates["temp"]
            if "top_p" in updates:
                self.top_p_override = updates["top_p"]
            if "top_k" in updates:
                self.top_k_override = updates["top_k"]
            if "min_p" in updates:
                self.min_p_override = updates["min_p"]
            if "context_override" in updates:
                self.context_override = updates["context_override"]

    def apply_to_load_args(self, args: argparse.Namespace, *, context_override: int | None = None) -> None:
        """Write raw user overrides onto fresh load `args` so `Engine._load()` resolves model defaults."""
        with self._lock:
            args.reasoning_effort = self.reasoning_effort
            args.no_repeat_guard = not self.repeat_guard
            args.repeat_guard = self.repeat_guard
            args.temp = self.temp_override
            args.top_p = self.top_p_override
            args.top_k = self.top_k_override
            args.min_p = self.min_p_override
            args.max_tokens = self.max_tokens
            args.seed = self.seed
            args.context = context_override if context_override is not None else self.context_override

    def sync_engine(self, engine: Any) -> None:
        """Apply live settings onto an already-loaded `Engine` without reloading weights."""
        if engine is None:
            return
        args = getattr(engine, "args", None)
        if args is None:
            return
        fmt = getattr(engine, "fmt", None)
        defaults = model_defaults_for_format(fmt, model_type=getattr(engine, "model_type", None))
        max_ctx = _engine_max_context(engine)
        with self._lock:
            eff = defaults.sampling.resolve(
                temp=self.temp_override,
                top_p=self.top_p_override,
                top_k=self.top_k_override,
                min_p=self.min_p_override,
            )
            args.reasoning_effort = self.reasoning_effort
            args.no_repeat_guard = not self.repeat_guard
            args.repeat_guard = self.repeat_guard
            args.temp = eff.temp
            args.top_p = eff.top_p
            args.top_k = eff.top_k
            args.min_p = eff.min_p
            args.max_tokens = self.max_tokens
            args.seed = self.seed
            if self.context_override is not None:
                args.context = min(self.context_override, max_ctx) if max_ctx is not None else self.context_override
            elif getattr(args, "context", None) is None:
                args.context = min(defaults.default_context, max_ctx) if max_ctx is not None else defaults.default_context

    def _model_defaults(self, engine: Any, model_spec: str | None) -> ModelDefaults:
        if engine is not None:
            return model_defaults_for_format(
                getattr(engine, "fmt", None),
                model_type=getattr(engine, "model_type", None),
            )
        if model_spec:
            mlx_var = lookup_mlx_lm_variant(model_spec)
            if mlx_var is not None:
                return mlx_var.defaults
            if is_mistral5_model(model_spec):
                return model_defaults_for_family("mistral5")
            if is_glimmer_model(model_spec):
                return model_defaults_for_family("glimmer")
            if lookup_variant(model_spec) is not None or "qwen4" in model_spec.lower():
                return model_defaults_for_family("qwen4")
            if "lfm3" in model_spec.lower():
                return model_defaults_for_family("lfm3")
            if "neutrino-2" in model_spec.lower() or "neutrino2" in model_spec.lower():
                return model_defaults_for_family("neutrino2")
        return model_defaults_for_family("legacy")

    def snapshot(self, state: Any) -> dict[str, Any]:
        """Build the `GET /v1/settings` response payload."""
        from .app import _prompt_cache_telemetry

        engine = getattr(state, "engine", None)
        args = getattr(engine, "args", None) if engine is not None else None
        model_obj = getattr(engine, "m", None) if engine is not None else None
        defaults = self._model_defaults(engine, getattr(state, "model", None))
        max_ctx = _engine_max_context(engine)

        with self._lock:
            eff = defaults.sampling.resolve(
                temp=self.temp_override,
                top_p=self.top_p_override,
                top_k=self.top_k_override,
                min_p=self.min_p_override,
            )
            overrides = {
                "temp": self.temp_override,
                "top_p": self.top_p_override,
                "top_k": self.top_k_override,
                "min_p": self.min_p_override,
            }
            reasoning_effort = self.reasoning_effort
            repeat_guard = self.repeat_guard
            max_tokens = self.max_tokens
            seed = self.seed
            ctx_val = getattr(args, "context", None) if args is not None else self.context_override

        fmt = getattr(engine, "fmt", None) if engine is not None else None
        is_nano = fmt in NANO_FORMATS
        is_glimmer = fmt in GLIMMER_MANIFEST_FORMATS
        kv_mode = getattr(model_obj, "kv_mode", None)
        if kv_mode is None and model_obj is not None:
            if is_nano:
                kv_mode = "fp8"
            elif is_glimmer:
                kv_mode = getattr(args, "global_kv", None) or recommend_glimmer_kv_mode()
            else:
                kv_mode = getattr(getattr(model_obj, "cfg", None), "global_kv_mode", None)
        preset = getattr(engine, "effective_preset", None) if is_nano else None
        if preset is None and is_nano and args is not None:
            preset = getattr(args, "preset", None)
        router_mode = getattr(model_obj, "active_router_mode", None)
        if router_mode is None and args is not None and not is_nano:
            router_mode = getattr(args, "router_mode", None)

        swift_overlay = bool(getattr(state, "swift_overlay", False))
        manifest = getattr(model_obj, "manifest", None) if model_obj is not None else None
        if isinstance(manifest, dict) and manifest.get("weight_overlay") is not None:
            swift_overlay = True
        drafter_name = _engine_drafter_name(engine, args, is_nano)

        pc_info = _prompt_cache_telemetry(engine)
        if not pc_info["enabled"]:
            cfg_dir = getattr(state, "prompt_cache_dir", None)
            if cfg_dir:
                pc_info = _offline_prompt_cache_telemetry(Path(cfg_dir), getattr(state, "prompt_cache_gb", 20.0))

        avail_efforts = _available_efforts_for_engine(engine)
        norm_effort = _normalize_effort_for_engine(reasoning_effort, engine)
        return {
            "management_enabled": bool(getattr(state, "management_enabled", True)),
            "capacity": state.capacity,
            "valid_capacities": list(VALID_CAPACITIES),
            "reasoning_effort": norm_effort,
            "available_reasoning_efforts": avail_efforts,
            "repeat_guard": repeat_guard,
            "max_tokens": max_tokens,
            "seed": seed,
            "context_length": ctx_val,
            "max_context_length": max_ctx,
            "sampling": {
                "effective": eff.to_dict(),
                "overrides": overrides,
                "model_defaults": defaults.sampling.to_dict(),
            },
            "model_defaults": defaults.to_dict(),
            "load_options": {
                "preset": preset,
                "router_mode": router_mode,
                "kv_mode": kv_mode,
                "swift_overlay": swift_overlay,
                "drafter": drafter_name,
            },
            "prompt_cache": pc_info,
        }

    def patch(self, state: Any, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and atomically apply a partial live settings update."""
        unknown = [k for k in payload if k not in _MUTABLE_SETTING_KEYS]
        if unknown:
            raise RequestError(400, f"unknown setting(s): {', '.join(sorted(unknown))}")

        engine = getattr(state, "engine", None)
        max_ctx = _engine_max_context(engine)
        defaults = self._model_defaults(engine, getattr(state, "model", None))

        new_capacity: int | None = None
        if "capacity" in payload:
            try:
                new_capacity = normalize_capacity(payload["capacity"])
            except ValueError as exc:
                raise RequestError(400, str(exc)) from exc

        new_effort: str | None = None
        if "reasoning_effort" in payload:
            raw_eff = payload["reasoning_effort"]
            if not isinstance(raw_eff, str) or raw_eff.strip().lower() not in EFFORTS:
                raise RequestError(400, f"reasoning_effort must be one of: {', '.join(EFFORTS)}")
            new_effort = raw_eff.strip().lower()

        new_repeat_guard: bool | None = None
        if "repeat_guard" in payload:
            raw_rg = payload["repeat_guard"]
            if type(raw_rg) is not bool:
                raise RequestError(400, "repeat_guard must be a boolean")
            new_repeat_guard = raw_rg

        reset_sampling = False
        if "reset_sampling" in payload:
            raw_rs = payload["reset_sampling"]
            if type(raw_rs) is not bool:
                raise RequestError(400, "reset_sampling must be a boolean")
            reset_sampling = raw_rs

        updates: dict[str, Any] = {}
        if "temp" in payload:
            updates["temp_override"] = _check_optional_float(payload, "temp", low=0.0, high=2.0)
        if "top_p" in payload:
            updates["top_p_override"] = _check_optional_float(payload, "top_p", low=0.0, high=1.0)
        if "top_k" in payload:
            updates["top_k_override"] = _check_optional_int(payload, "top_k", low=0)
        if "min_p" in payload:
            updates["min_p_override"] = _check_optional_float(payload, "min_p", low=0.0, high=1.0)
        if "max_tokens" in payload:
            updates["max_tokens"] = _check_optional_int(payload, "max_tokens", low=1)
        if "seed" in payload:
            updates["seed"] = _check_optional_int(payload, "seed", low=-(1 << 63), high=(1 << 64) - 1)

        has_context_update = "context_length" in payload
        new_context: int | None = None
        if has_context_update:
            new_context = _check_optional_int(payload, "context_length", low=2, high=max_ctx)

        if new_capacity is not None:
            state.set_capacity(new_capacity)
            server_log(f"capacity set to {new_capacity}%")

        with self._lock:
            if new_effort is not None:
                self.reasoning_effort = new_effort
            if new_repeat_guard is not None:
                self.repeat_guard = new_repeat_guard
            if reset_sampling:
                self.temp_override = None
                self.top_p_override = None
                self.top_k_override = None
                self.min_p_override = None
            for attr, val in updates.items():
                setattr(self, attr, val)
            if has_context_update:
                self.context_override = new_context

        if engine is not None:
            self.sync_engine(engine)
            if has_context_update and new_context is None and getattr(engine, "args", None) is not None:
                engine.args.context = (
                    min(defaults.default_context, max_ctx) if max_ctx is not None else defaults.default_context
                )

        return self.snapshot(state)


def _offline_prompt_cache_telemetry(cache_dir: Path, budget_gb: float) -> dict[str, Any]:
    used_bytes, snap_count = 0, 0
    if cache_dir.is_dir():
        for fp in cache_dir.iterdir():
            if fp.is_file() and fp.suffix == ".safetensors":
                try:
                    used_bytes += fp.stat().st_size
                    snap_count += 1
                except OSError:
                    pass
    return {
        "enabled": True,
        "dir": str(cache_dir),
        "budget_gb": float(budget_gb),
        "used_bytes": int(used_bytes),
        "snapshot_count": int(snap_count),
        "memory_entries": 0,
    }


def _directory_size_bytes(path: Path) -> int:
    total = 0
    if not path.is_dir():
        return 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file() and not entry.is_symlink():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _matches_active_variant(
    active_ref: str | None,
    active_path: str | None,
    repo_ids: tuple[str, ...],
    snapshot_paths: tuple[str | None, ...],
) -> bool:
    if not active_ref and not active_path:
        return False
    refs = {r.strip().rstrip("/") for r in repo_ids if r}
    leaves = {r.rsplit("/", 1)[-1] for r in refs}
    if active_ref:
        cleaned = active_ref.strip().rstrip("/")
        if cleaned in refs or cleaned.rsplit("/", 1)[-1] in leaves:
            return True
    if active_path:
        norm_active = str(Path(active_path).expanduser())
        for sp in snapshot_paths:
            if sp and norm_active == str(Path(sp).expanduser()):
                return True
    return False


def _read_local_manifest(path: Path) -> dict[str, Any] | None:
    for fname in (GLIMMER_MANIFEST_FILE, "manifest.json"):
        manifest = path / fname
        if not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError, TypeError):
            continue
    return None


def _is_servable_local_dir(path: Path) -> bool:
    """Return True if `path` looks like a complete standalone servable checkpoint directory."""
    if not path.is_dir():
        return False
    manifest = _read_local_manifest(path)
    if manifest is not None:
        mfmt = str(manifest.get("format") or "")
        return mfmt in SUPPORTED_SERVE_FORMATS or mfmt == "qwen4-packed-1-split"
    if (path / "neutrino-2-mac.weights").is_file():
        return True
    if is_glimmer_model(str(path)) and (path / "config.json").is_file() and (
        (path / "model.safetensors").exists()
        or (path / "model.safetensors.index.json").exists()
        or any(path.glob("*.safetensors"))
    ):
        return True
    if detect_mlx_lm_model_type(path) is not None and (
        (path / "model.safetensors").exists()
        or (path / "model.safetensors.index.json").exists()
        or any(path.glob("*.safetensors"))
    ):
        return True
    return False


def _discover_local_model_dirs(
    resolved_hf_home: Path,
    local_scan: dict[str, dict[str, Any]],
) -> list[str]:
    """Scan local `models/` sibling/child folders and `LAMQ_LOCAL_MODELS_DIRS` for custom checkpoints."""
    overlays_root = swift_overlays_dir(resolved_hf_home)
    try:
        overlays_resolved = overlays_root.resolve()
    except OSError:
        overlays_resolved = overlays_root

    catalog_resolved: set[str] = set()
    for info in local_scan.values():
        for k in ("snapshot_path", "swift_overlay_path"):
            sp = info.get(k)
            if sp:
                try:
                    catalog_resolved.add(str(Path(sp).resolve()))
                except OSError:
                    catalog_resolved.add(str(Path(sp)))

    roots: list[Path] = []
    for cand in (resolved_hf_home / "models", resolved_hf_home.parent / "models"):
        if cand not in roots:
            roots.append(cand)
    raw_env = os.environ.get("LAMQ_LOCAL_MODELS_DIRS", "").strip()
    if raw_env:
        for item in raw_env.split(os.pathsep):
            item = item.strip()
            if item:
                p = Path(item).expanduser()
                if p not in roots:
                    roots.append(p)

    discovered: list[str] = []
    seen_resolved: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if child.name.startswith("."):
                continue
            try:
                resolved = child.resolve()
            except OSError:
                continue
            if resolved == overlays_resolved or overlays_resolved in resolved.parents:
                continue
            rkey = str(resolved)
            if rkey in catalog_resolved or rkey in seen_resolved:
                continue
            if not _is_servable_local_dir(child):
                continue
            seen_resolved.add(rkey)
            discovered.append(str(child))
    return discovered


def _local_fit_rating(ram_gb: float, total_ram_gb: float) -> str:
    margin = total_ram_gb - ram_gb
    if margin >= 6.0:
        return "ideal"
    if margin >= 2.5:
        return "fits"
    if margin >= 0.8:
        return "tight"
    return "too_large"


def _detect_local_family(path: Path) -> str:
    manifest = _read_local_manifest(path)
    if manifest is not None:
        fmt = str(manifest.get("format") or "")
        if fmt in NANO_FORMATS:
            return "mistral5"
        if fmt.startswith("glimmer-lamq"):
            return "glimmer"
        if fmt.startswith("qwen4"):
            return "qwen4"
    if (path / "neutrino-2-mac.weights").is_file():
        return "neutrino2"
    if is_glimmer_model(str(path)):
        return "glimmer"
    mtype = detect_mlx_lm_model_type(path)
    if mtype == "lfm3":
        return "lfm3"
    if mtype is not None:
        return "mlx_lm"
    if is_mistral5_model(str(path)):
        return "mistral5"
    return "qwen4" if "qwen4" in path.name.lower() else "legacy"


def build_catalog_payload(
    state: Any,
    *,
    hf_home: str | Path | None = None,
    downloaded_only: bool = False,
    extra_local_paths: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Project `runtime_mlx/catalog.py`, local downloads, and system RAM headroom for `GET /v1/catalog`."""
    from .app import _mlx_telemetry

    hw = _cached_hardware_profile()
    dev_name, mlx_mem = _mlx_telemetry()
    sys_mem = read_system_memory()
    mlx_active = int(mlx_mem.get("active_bytes", 0) or 0)
    mlx_cache = int(mlx_mem.get("cache_bytes", 0) or 0)
    ws_bytes = int(mlx_mem.get("recommended_working_set_bytes", 0) or 0) or hw.recommended_working_set_bytes
    switch_avail = (
        min(sys_mem.total_bytes, sys_mem.available_bytes + mlx_active + mlx_cache)
        if sys_mem.total_bytes > 0
        else sys_mem.available_bytes
    )

    resolved_hf_home = hf_home_dir(hf_home)
    local_scan = scan_local_models(resolved_hf_home)
    rec_q4, _ = recommend_qwen4(hw.total_ram_gb)
    rec_m5, _ = recommend_mistral5(hw.total_ram_gb)
    rec_gl, rec_gl_kv = recommend_glimmer(hw.total_ram_gb)

    meta_fn = getattr(state, "catalog_meta", None)
    if callable(meta_fn):
        snap = meta_fn()
    else:
        snap = state.snapshot()
    active_ref = snap.get("model") or snap.get("target_model")
    active_path = snap.get("model_path")

    models: list[dict[str, Any]] = []
    matched_active = False

    for variant in QWEN4_CATALOG:
        compact_info = local_scan.get(variant.repo_id, {})
        full_info = local_scan.get(variant.full_table_repo_id, {})
        compact_dl = bool(compact_info.get("downloaded"))
        full_dl = bool(full_info.get("downloaded"))
        downloaded = compact_dl or full_dl
        swift_ready = bool(compact_info.get("swift_overlay_ready") or full_info.get("swift_overlay_ready"))
        disk_bytes = int(compact_info.get("size_bytes", 0) or 0) + int(full_info.get("size_bytes", 0) or 0)
        load_ref = variant.repo_id if (compact_dl or not full_dl) else variant.full_table_repo_id
        is_active = _matches_active_variant(
            active_ref,
            active_path,
            (variant.repo_id, variant.full_table_repo_id),
            (
                compact_info.get("snapshot_path"),
                full_info.get("snapshot_path"),
                compact_info.get("swift_overlay_path"),
                full_info.get("swift_overlay_path"),
            ),
        )
        matched_active = matched_active or is_active
        models.append({
            "id": variant.repo_id,
            "load_ref": load_ref,
            "family": variant.family,
            "source": "catalog",
            "short_name": variant.short_name,
            "display_name": variant.display_name,
            "summary": variant.summary,
            "is_split": variant.is_split,
            "downloaded": downloaded,
            "compact_downloaded": compact_dl,
            "full_table_repo_id": variant.full_table_repo_id,
            "full_table_downloaded": full_dl,
            "disk_bytes": disk_bytes,
            "estimated_disk_gb": variant.compact_disk_gb,
            "estimated_ram_gb": variant.peak_memory_gb,
            "resident_ram_gb": variant.peak_memory_gb,
            "swift_ram_gb": variant.swift_peak_memory_gb,
            "supports_swift": variant.supports_swift,
            "swift_overlay_ready": swift_ready,
            "recommended_preset": None,
            "available_presets": [],
            "preset_memory_gb": {},
            "recommended_router_mode": variant.default_router_mode,
            "hardware_fit": fit_rating(variant, hw.total_ram_gb),
            "recommended": variant.repo_id == rec_q4.repo_id,
            "active": is_active,
            "defaults": variant.defaults.to_dict(),
        })

    for variant in MISTRAL5_CATALOG:
        info = local_scan.get(variant.repo_id, {})
        downloaded = bool(info.get("downloaded"))
        rec_preset = recommend_mistral5_preset(variant, hw.total_ram_gb)
        preset_mem = {
            preset: round(variant.effective_memory_gb(preset=preset, ram_gb=hw.total_ram_gb), 2)
            for preset in _MISTRAL5_CATALOG_PRESETS
            if preset != "auto"
        }
        is_active = _matches_active_variant(
            active_ref,
            active_path,
            (variant.repo_id,),
            (info.get("snapshot_path"),),
        )
        matched_active = matched_active or is_active
        models.append({
            "id": variant.repo_id,
            "load_ref": variant.repo_id,
            "family": variant.family,
            "source": "catalog",
            "short_name": variant.short_name,
            "display_name": variant.display_name,
            "summary": variant.summary,
            "is_split": False,
            "downloaded": downloaded,
            "compact_downloaded": downloaded,
            "full_table_repo_id": None,
            "full_table_downloaded": False,
            "disk_bytes": int(info.get("size_bytes", 0) or 0),
            "estimated_disk_gb": variant.disk_gb,
            "estimated_ram_gb": round(variant.effective_memory_gb(ram_gb=hw.total_ram_gb), 2),
            "resident_ram_gb": variant.resident_memory_gb,
            "swift_ram_gb": None,
            "supports_swift": False,
            "swift_overlay_ready": False,
            "recommended_preset": rec_preset,
            "available_presets": list(_MISTRAL5_CATALOG_PRESETS),
            "preset_memory_gb": preset_mem,
            "recommended_router_mode": None,
            "hardware_fit": mistral5_fit_rating(variant, hw.total_ram_gb),
            "recommended": variant.repo_id == rec_m5.repo_id,
            "active": is_active,
            "defaults": variant.defaults.to_dict(),
        })

    for variant in GLIMMER_CATALOG:
        info = local_scan.get(variant.repo_id, {})
        downloaded = bool(info.get("downloaded"))
        is_active = _matches_active_variant(
            active_ref,
            active_path,
            (variant.repo_id,),
            (info.get("snapshot_path"),),
        )
        matched_active = matched_active or is_active
        models.append({
            "id": variant.repo_id,
            "load_ref": variant.repo_id,
            "family": variant.family,
            "source": "catalog",
            "short_name": variant.short_name,
            "display_name": variant.display_name,
            "summary": variant.summary,
            "is_split": False,
            "downloaded": downloaded,
            "compact_downloaded": downloaded,
            "full_table_repo_id": None,
            "full_table_downloaded": False,
            "disk_bytes": int(info.get("size_bytes", 0) or 0),
            "estimated_disk_gb": variant.disk_gb,
            "estimated_ram_gb": variant.peak_memory_gb,
            "resident_ram_gb": variant.peak_memory_gb,
            "swift_ram_gb": None,
            "supports_swift": False,
            "swift_overlay_ready": False,
            "recommended_preset": None,
            "available_presets": [],
            "preset_memory_gb": {},
            "recommended_router_mode": None,
            "default_global_kv": rec_gl_kv,
            "default_drafter": variant.default_drafter,
            "text_only_default": variant.text_only_default,
            "hardware_fit": glimmer_fit_rating(variant, hw.total_ram_gb),
            "recommended": variant.repo_id == rec_gl.repo_id,
            "active": is_active,
            "defaults": variant.defaults.to_dict(),
        })

    for variant in SMALL_MLX_CATALOG:
        info = local_scan.get(variant.repo_id, {})
        downloaded = bool(info.get("downloaded"))
        if variant.family == "neutrino2" and not downloaded:
            from .fermion_engine import find_fermion_binary

            if find_fermion_binary(resolved_hf_home) is None:
                continue
        is_active = _matches_active_variant(
            active_ref,
            active_path,
            (variant.repo_id,),
            (info.get("snapshot_path"),),
        )
        matched_active = matched_active or is_active
        models.append({
            "id": variant.repo_id,
            "load_ref": variant.repo_id,
            "family": variant.family,
            "source": "catalog",
            "short_name": variant.short_name,
            "display_name": variant.display_name,
            "summary": variant.summary,
            "is_split": False,
            "downloaded": downloaded,
            "compact_downloaded": downloaded,
            "full_table_repo_id": None,
            "full_table_downloaded": False,
            "disk_bytes": int(info.get("size_bytes", 0) or 0),
            "estimated_disk_gb": variant.disk_gb,
            "estimated_ram_gb": variant.peak_memory_gb,
            "resident_ram_gb": variant.peak_memory_gb,
            "swift_ram_gb": None,
            "supports_swift": False,
            "swift_overlay_ready": False,
            "recommended_preset": None,
            "available_presets": [],
            "preset_memory_gb": {},
            "recommended_router_mode": None,
            "hardware_fit": mlx_lm_fit_rating(variant, hw.total_ram_gb),
            "recommended": False,
            "active": is_active,
            "defaults": variant.defaults.to_dict(),
        })

    # Include custom local directories (e.g. CLI startup path or sibling/child `models/` folders).
    seen_local: set[str] = set()
    candidates = list(extra_local_paths)
    candidates.extend(_discover_local_model_dirs(resolved_hf_home, local_scan))
    if active_ref and not matched_active:
        candidates.append(str(active_ref))
    active_ref_norm = str(Path(active_ref).expanduser()) if active_ref else None
    active_path_norm = str(Path(active_path).expanduser()) if active_path else None
    for raw_local in candidates:
        p = Path(raw_local).expanduser()
        if not p.is_dir():
            continue
        key = str(p)
        try:
            rkey = str(p.resolve())
        except OSError:
            rkey = key
        if key in seen_local or rkey in seen_local:
            continue
        seen_local.add(key)
        seen_local.add(rkey)
        family = _detect_local_family(p)
        defaults = model_defaults_for_family(family)
        manifest = _read_local_manifest(p)
        raw_disk_bytes = manifest.get("total_disk_bytes") if manifest else None
        if isinstance(raw_disk_bytes, (int, float)) and raw_disk_bytes > 0:
            disk_bytes = int(raw_disk_bytes)
        else:
            disk_bytes = _directory_size_bytes(p)
        raw_disk_gb = manifest.get("total_disk_gb") if manifest else None
        if isinstance(raw_disk_gb, (int, float)) and raw_disk_gb > 0:
            disk_gb = round(float(raw_disk_gb), 2)
        else:
            disk_gb = round(disk_bytes / float(1 << 30), 2)
        is_split_local = bool(
            manifest
            and (
                str(manifest.get("format") or "").endswith("-split")
                or manifest.get("is_split")
                or manifest.get("split_mode")
                or "split" in str(manifest.get("tier") or "").lower()
            )
        )
        raw_peak_ram = manifest.get("peak_ram_est_gb") if (manifest and is_split_local) else None
        raw_ram_gb = manifest.get("ram_weights_gb") if manifest else None
        raw_gpu_bytes = manifest.get("gpu_weight_bytes") if manifest else None
        if isinstance(raw_peak_ram, (int, float)) and raw_peak_ram > 0:
            est_ram_gb = round(float(raw_peak_ram), 2)
        elif isinstance(raw_ram_gb, (int, float)) and raw_ram_gb > 0:
            est_ram_gb = round(float(raw_ram_gb), 2)
        elif isinstance(raw_gpu_bytes, (int, float)) and raw_gpu_bytes > 0:
            est_ram_gb = round(float(raw_gpu_bytes) / 1e9, 2)
        else:
            est_ram_gb = disk_gb
        router_modes = manifest.get("router_modes") if manifest else None
        rec_router_mode: str | None = None
        if is_split_local and isinstance(router_modes, list):
            if "balanced" in router_modes:
                rec_router_mode = "balanced"
            elif manifest and isinstance(manifest.get("default_router_mode"), str):
                rec_router_mode = str(manifest["default_router_mode"])
        src_repo = manifest.get("source_repo") if manifest else None
        summary = f"Local {family} checkpoint ({src_repo})." if isinstance(src_repo, str) and src_repo else "Local checkpoint directory."
        is_active = bool(active_ref_norm and active_ref_norm in (key, rkey)) or bool(
            active_path_norm and active_path_norm in (key, rkey)
        )
        models.append({
            "id": key,
            "load_ref": key,
            "family": family,
            "source": "local",
            "short_name": p.name,
            "display_name": p.name,
            "summary": summary,
            "is_split": is_split_local,
            "downloaded": True,
            "compact_downloaded": True,
            "full_table_repo_id": None,
            "full_table_downloaded": False,
            "disk_bytes": disk_bytes,
            "estimated_disk_gb": disk_gb,
            "estimated_ram_gb": est_ram_gb,
            "resident_ram_gb": est_ram_gb,
            "swift_ram_gb": None,
            "supports_swift": False,
            "swift_overlay_ready": False,
            "recommended_preset": None,
            "available_presets": list(_MISTRAL5_CATALOG_PRESETS) if family == "mistral5" else [],
            "preset_memory_gb": {},
            "recommended_router_mode": rec_router_mode,
            "hardware_fit": _local_fit_rating(est_ram_gb, hw.total_ram_gb),
            "recommended": False,
            "active": is_active,
            "defaults": defaults.to_dict(),
        })

    if downloaded_only:
        models = [m for m in models if m["downloaded"]]

    return {
        "hardware": {
            "chip": dev_name or hw.chip,
            "total_ram_bytes": hw.total_ram_bytes,
            "total_ram_gb": hw.total_ram_gb,
            "recommended_working_set_bytes": ws_bytes,
        },
        "system_memory": sys_mem.to_dict(),
        "mlx_active_bytes": mlx_active,
        "mlx_cache_bytes": mlx_cache,
        "switch_available_bytes": switch_avail,
        "hf_home": str(resolved_hf_home),
        "active_model": snap.get("model"),
        "active_model_id": snap.get("model_id"),
        "phase": snap.get("phase"),
        "models": models,
    }


def _has_local_swift_overlay(repo_id: str, hf_home: str | Path | None) -> bool:
    overlays_root = swift_overlays_dir(hf_home)
    if not overlays_root.is_dir():
        return False
    prefix = f"swift-{repo_id.replace('/', '--')}-"
    return any(p.is_dir() and p.name.startswith(prefix) and (p / "manifest.json").is_file() for p in overlays_root.iterdir())


def _local_dir_has_overlay(path: Path) -> bool:
    manifest = path / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data.get("weight_overlay"))
    except (OSError, ValueError, TypeError):
        return False


def _find_cached_hf_snapshot(repo_id: str, hf_home: str | Path | None) -> Path | None:
    local_scan = scan_local_models(hf_home)
    entry = local_scan.get(repo_id)
    if entry and entry.get("downloaded") and entry.get("snapshot_path"):
        p = Path(entry["snapshot_path"])
        if p.is_dir():
            return p
    try:
        from huggingface_hub import snapshot_download

        kwargs: dict[str, Any] = {"repo_id": repo_id, "local_files_only": True}
        if hf_home is not None:
            hub = hf_home_dir(hf_home) / "hub"
            kwargs["cache_dir"] = str(hub)
        resolved = Path(snapshot_download(**kwargs))
        return resolved if resolved.is_dir() else None
    except Exception:
        return None


def _release_engine_memory(engine: Any) -> int:
    """Close an attached engine, break references, collect garbage, and flush MLX Metal cache."""
    from .app import _mlx_telemetry

    _, before_mem = _mlx_telemetry()
    before_bytes = int(before_mem.get("active_bytes", 0) or 0) + int(before_mem.get("cache_bytes", 0) or 0)

    if engine is not None:
        try:
            close_fn = getattr(engine, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception as exc:
            server_log(f"engine close warning: {exc}")
        engine = None

    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
    except Exception:
        pass

    _, after_mem = _mlx_telemetry()
    after_bytes = int(after_mem.get("active_bytes", 0) or 0) + int(after_mem.get("cache_bytes", 0) or 0)
    return max(0, before_bytes - after_bytes)


class ModelLifecycleManager:
    """Thread-safe controller for unloading and background switching/loading models."""

    def __init__(
        self,
        *,
        state: Any,
        base_args: argparse.Namespace,
        engine_factory: Callable[[argparse.Namespace], Any],
        stop_event: threading.Event | None = None,
        hf_home: str | None = None,
        require_external_volume: bool = False,
        volumes_root: Path = Path("/Volumes"),
        is_mounted: Callable[[Path], bool] = os.path.ismount,
    ) -> None:
        self.state = state
        self.base_args = argparse.Namespace(**vars(base_args))
        self.engine_factory = engine_factory
        self.stop_event = stop_event or threading.Event()
        self.hf_home = hf_home
        self.require_external_volume = bool(require_external_volume)
        self.volumes_root = volumes_root
        self.is_mounted = is_mounted

        self._lock = threading.Lock()
        self._active_engine: Any = getattr(state, "engine", None)
        self._worker: threading.Thread | None = None
        self.known_local_paths: list[str] = []

        init_model = str(getattr(base_args, "model", "") or "").strip()
        if init_model and Path(init_model).expanduser().is_dir():
            if (
                lookup_variant(init_model) is None
                and lookup_mistral5_variant(init_model) is None
                and lookup_glimmer_variant(init_model) is None
                and lookup_mlx_lm_variant(init_model) is None
            ):
                self.known_local_paths.append(str(Path(init_model).expanduser()))

    def register_engine(self, engine: Any) -> None:
        with self._lock:
            self._active_engine = engine

    def close_all(self) -> None:
        """Stop any in-flight loader and release the currently attached engine on server shutdown."""
        self.stop_event.set()
        with self._lock:
            worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=5.0)
        with self._lock:
            eng = self._active_engine or self.state.detach_engine()
            self._active_engine = None
        if eng is not None:
            try:
                self.state.detach_engine()
            except Exception:
                pass
            _release_engine_memory(eng)

    def _effective_hf_home(self) -> str | None:
        return self.hf_home or os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")

    def _validate_storage(self, model_spec: str) -> None:
        cfg = ServiceConfig(
            model=model_spec,
            hf_home=self._effective_hf_home(),
            prompt_cache_dir=getattr(self.base_args, "prompt_cache_dir", None),
            require_external_volume=self.require_external_volume,
        )
        err = check_external_volumes(cfg, volumes_root=self.volumes_root, is_mounted=self.is_mounted)
        if err:
            raise RequestError(400, err, "storage_unavailable")

    def _preflight_load(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate every parameter, storage mount, local availability, and format BEFORE unloading."""
        from ..runtime import detect_format

        unknown = [k for k in payload if k not in _LOAD_REQUEST_KEYS]
        if unknown:
            raise RequestError(400, f"unknown load field(s): {', '.join(sorted(unknown))}")

        raw_model = payload.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            raise RequestError(400, "model must be a non-empty string")
        cleaned = raw_model.strip()

        model_id_override = payload.get("model_id")
        if model_id_override is not None and (not isinstance(model_id_override, str) or not model_id_override.strip()):
            raise RequestError(400, "model_id must be a non-empty string or null")
        model_id_override = model_id_override.strip() if isinstance(model_id_override, str) else None

        swift = payload.get("swift", False)
        if type(swift) is not bool:
            raise RequestError(400, "swift must be a boolean")

        allow_download = payload.get("allow_download", False)
        if type(allow_download) is not bool:
            raise RequestError(400, "allow_download must be a boolean")

        preset = payload.get("preset")
        if preset is not None:
            if not isinstance(preset, str) or preset.strip() not in MISTRAL5_AUTO_PRESETS:
                raise RequestError(400, f"preset must be one of: {', '.join(MISTRAL5_AUTO_PRESETS)}")
            preset = preset.strip()

        router_mode = payload.get("router_mode")
        if router_mode is not None:
            if not isinstance(router_mode, str) or not router_mode.strip():
                raise RequestError(400, "router_mode must be a non-empty string or null")
            router_mode = router_mode.strip()

        context = payload.get("context")
        if context is not None:
            if isinstance(context, bool) or not isinstance(context, int) or context < 2:
                raise RequestError(400, "context must be an integer >= 2 or null")

        global_kv = payload.get("global_kv")
        if global_kv is not None:
            if not isinstance(global_kv, str) or not global_kv.strip():
                raise RequestError(400, "global_kv must be a non-empty string or null")
            global_kv = global_kv.strip()

        global_sparse_k = payload.get("global_sparse_k")
        if global_sparse_k is not None:
            if isinstance(global_sparse_k, bool) or not isinstance(global_sparse_k, int) or not 0 <= global_sparse_k < (1 << 31):
                raise RequestError(400, "global_sparse_k must be an integer in [0, 2^31 - 1] or null")

        ane_prefill = payload.get("ane_prefill")
        if ane_prefill is not None:
            if not isinstance(ane_prefill, str) or ane_prefill.strip().lower() not in ("auto", "on", "off"):
                raise RequestError(400, "ane_prefill must be auto, on, off, or null")
            ane_prefill = ane_prefill.strip().lower()

        drafter = payload.get("drafter")
        if drafter is not None:
            if not isinstance(drafter, str) or not drafter.strip():
                raise RequestError(400, "drafter must be a non-empty string or null")
            drafter = drafter.strip()

        gpu_expert_cache_mb = payload.get("gpu_expert_cache_mb")
        if gpu_expert_cache_mb is not None:
            if isinstance(gpu_expert_cache_mb, bool) or not isinstance(gpu_expert_cache_mb, int) or gpu_expert_cache_mb < 0:
                raise RequestError(400, "gpu_expert_cache_mb must be an integer >= 0 or null")

        cache_gb = payload.get("cache_gb")
        if cache_gb is not None:
            if isinstance(cache_gb, bool) or not isinstance(cache_gb, (int, float)) or not math.isfinite(cache_gb) or float(cache_gb) < 0.0:
                raise RequestError(400, "cache_gb must be a finite number >= 0 or null")
            cache_gb = float(cache_gb)

        variant: Qwen4Variant | Mistral5Variant | GlimmerVariant | MlxLmVariant | None = resolve_variant_shorthand(cleaned)
        if variant is not None:
            if isinstance(variant, Qwen4Variant) and cleaned == variant.full_table_repo_id:
                target_spec = variant.full_table_repo_id
            else:
                target_spec = variant.repo_id
        else:
            target_spec = cleaned

        looks_like_path = target_spec.startswith(("/", "~", ".")) or Path(target_spec).expanduser().exists()
        looks_like_repo = (not looks_like_path) and target_spec.count("/") == 1

        if not looks_like_path and not looks_like_repo:
            raise RequestError(400, f"model path does not exist or is not a valid repo ID: {cleaned}", "model_not_found")

        # External-volume mount safety check BEFORE touching disk.
        self._validate_storage(target_spec)

        detected_fmt: str | None = None
        if looks_like_path:
            local_path = Path(target_spec).expanduser()
            if not local_path.is_dir():
                raise RequestError(400, f"local model directory does not exist: {target_spec}", "model_not_found")
            detected_fmt = detect_format(local_path)
            if detected_fmt not in SUPPORTED_SERVE_FORMATS:
                raise RequestError(400, f"unsupported model format: {detected_fmt}", "unsupported_model_format")
            if swift and detected_fmt != "qwen4-packed-1":
                raise RequestError(400, "Swift BF16 attention overlay requires a whole packed Qwen4 model")
            if swift and not allow_download and not _local_dir_has_overlay(local_path):
                raise RequestError(
                    400,
                    "Swift overlay is not built locally for this checkpoint; pass allow_download=true to build it",
                    "model_not_downloaded",
                )
            key = str(local_path)
            if (
                lookup_variant(key) is None
                and lookup_mistral5_variant(key) is None
                and lookup_glimmer_variant(key) is None
                and lookup_mlx_lm_variant(key) is None
                and key not in self.known_local_paths
            ):
                if len(self.known_local_paths) >= _MAX_KNOWN_LOCAL_PATHS:
                    del self.known_local_paths[0]
                self.known_local_paths.append(key)
        else:
            local_snap = _find_cached_hf_snapshot(target_spec, self._effective_hf_home())
            if local_snap is not None:
                detected_fmt = detect_format(local_snap)
                if detected_fmt not in SUPPORTED_SERVE_FORMATS:
                    raise RequestError(400, f"unsupported model format: {detected_fmt}", "unsupported_model_format")
            elif not allow_download:
                raise RequestError(
                    400,
                    f"model {target_spec!r} is not downloaded locally; pass allow_download=true to download",
                    "model_not_downloaded",
                )
            if swift:
                if isinstance(variant, Qwen4Variant) and variant.is_split:
                    raise RequestError(
                        400,
                        "Swift BF16 attention overlay requires a whole Qwen4 checkpoint; split checkpoints are not supported",
                    )
                if isinstance(variant, Mistral5Variant) or is_mistral5_model(target_spec):
                    raise RequestError(400, "Swift BF16 attention overlay is not supported on Mistral 5 Nano")
                if detected_fmt is not None and detected_fmt != "qwen4-packed-1":
                    raise RequestError(400, "Swift BF16 attention overlay requires a whole packed Qwen4 model")
                if not allow_download and not _has_local_swift_overlay(target_spec, self._effective_hf_home()):
                    raise RequestError(
                        400,
                        "Swift overlay is not downloaded locally; pass allow_download=true to download and build it",
                        "model_not_downloaded",
                    )

        is_nano = (detected_fmt in NANO_FORMATS) if detected_fmt is not None else is_mistral5_model(target_spec)
        is_glimmer = (
            (detected_fmt in GLIMMER_MANIFEST_FORMATS)
            if detected_fmt is not None
            else (isinstance(variant, GlimmerVariant) or is_glimmer_model(target_spec))
        )
        is_mlx_lm = (detected_fmt in (MLX_LM_FORMAT, "fermion-neutrino2")) or isinstance(variant, MlxLmVariant)
        if is_nano and swift:
            raise RequestError(400, "Swift BF16 attention overlay is not supported on Mistral 5 Nano")
        if is_nano and global_kv is not None:
            raise RequestError(400, "Mistral 5 Nano uses native FP8 KV cache and does not support global_kv")
        if is_glimmer and swift:
            raise RequestError(400, "Swift BF16 attention overlay is not supported on Muse Glimmer 1.5")
        if is_glimmer and global_kv is not None and global_kv not in ("bf16", "q8_0", "q4_0", "sympq_e8"):
            raise RequestError(400, "Muse Glimmer 1.5 global_kv must be one of: bf16, q8_0, q4_0, sympq_e8")
        if is_mlx_lm and swift:
            raise RequestError(400, "Swift BF16 attention overlay is only supported on whole Qwen4 models")
        if is_mlx_lm and global_kv is not None:
            raise RequestError(400, "Compact MLX-LM models do not support global_kv")
        if not is_glimmer and global_sparse_k:
            raise RequestError(400, "global_sparse_k is only supported on Muse Glimmer 1.5 models")
        if not is_glimmer and ane_prefill == "on":
            raise RequestError(400, "ane_prefill=on is only supported on Muse Glimmer 1.5 models")

        return {
            "target_spec": target_spec,
            "model_id_override": model_id_override,
            "variant": variant,
            "is_nano": is_nano,
            "is_glimmer": is_glimmer,
            "is_mlx_lm": is_mlx_lm,
            "swift": swift,
            "preset": preset,
            "router_mode": router_mode,
            "context": context,
            "global_kv": global_kv,
            "global_sparse_k": global_sparse_k,
            "ane_prefill": ane_prefill,
            "drafter": drafter,
            "gpu_expert_cache_mb": gpu_expert_cache_mb,
            "cache_gb": cache_gb,
            "allow_download": allow_download,
        }

    def _build_load_args(self, plan: dict[str, Any], target_model_id: str) -> argparse.Namespace:
        args = argparse.Namespace(**vars(self.base_args))
        args.model = plan["target_spec"]
        args.model_id = target_model_id
        args.swift = bool(plan["swift"])
        args.capacity = self.state.capacity

        # Reset family-specific load parameters so Qwen4 <-> Mistral 5 <-> Glimmer <-> MLX-LM switches never leak incompatible flags.
        if plan["is_nano"]:
            args.global_kv = None
            args.global_sparse_k = None
            args.ane_prefill = None
            args.swift = False
            args.router_mode = None
            args.gpu_expert_cache_mb = None
            args.ple_table = None
            args.ple_ram_mb = 0.0
            args.preset = plan["preset"] or "auto"
            args.cache_gb = plan.get("cache_gb")
            raw_drafter = plan["drafter"]
            if raw_drafter == "none":
                args.drafter = False
            elif raw_drafter in (None, "auto"):
                args.drafter = None
            else:
                args.drafter = raw_drafter
        elif plan.get("is_glimmer"):
            args.global_kv = plan["global_kv"]
            args.global_sparse_k = plan.get("global_sparse_k")
            args.ane_prefill = plan.get("ane_prefill")
            args.swift = False
            args.router_mode = None
            args.gpu_expert_cache_mb = None
            args.ple_table = None
            args.ple_ram_mb = 0.0
            args.preset = "auto"
            args.cache_gb = None
            raw_drafter = plan["drafter"]
            if raw_drafter == "none":
                args.drafter = False
            elif raw_drafter in (None, "auto"):
                args.drafter = None
            else:
                args.drafter = raw_drafter
        elif plan.get("is_mlx_lm"):
            args.global_kv = None
            args.global_sparse_k = None
            args.ane_prefill = None
            args.swift = False
            args.router_mode = None
            args.gpu_expert_cache_mb = None
            args.ple_table = None
            args.ple_ram_mb = 0.0
            args.preset = "auto"
            args.cache_gb = None
            args.drafter = False
        else:
            args.preset = "auto"
            args.cache_gb = None
            args.global_kv = plan["global_kv"]
            args.global_sparse_k = None
            args.ane_prefill = None
            variant = plan["variant"]
            default_router = variant.default_router_mode if isinstance(variant, Qwen4Variant) else None
            if default_router is None and plan["router_mode"] is None:
                local_meta = _read_local_manifest(Path(plan["target_spec"]).expanduser())
                if local_meta and local_meta.get("format") == "qwen4-packed-1-split":
                    raw_modes = local_meta.get("router_modes")
                    if isinstance(raw_modes, list) and "balanced" in raw_modes:
                        default_router = "balanced"
                    elif isinstance(local_meta.get("default_router_mode"), str):
                        default_router = local_meta["default_router_mode"]
            args.router_mode = plan["router_mode"] or default_router
            if plan.get("gpu_expert_cache_mb") is not None:
                gec = int(plan["gpu_expert_cache_mb"])
                args.gpu_expert_cache_mb = gec if gec > 0 else None
            raw_drafter = plan["drafter"]
            if raw_drafter == "none":
                args.drafter = False
            elif raw_drafter in (None, "auto"):
                args.drafter = None
            else:
                args.drafter = raw_drafter

        # Apply raw live overrides (leaving un-overridden fields None so Engine._load resolves family defaults).
        # Avoid carrying a larger Qwen4 context default into smaller-context models unless explicitly requested.
        ctx_override = plan["context"]
        if ctx_override is None and self.state.settings.context_override is not None:
            if plan["is_nano"]:
                nano_default = model_defaults_for_family("mistral5").default_context
                ctx_override = min(self.state.settings.context_override, nano_default)
            elif plan.get("is_glimmer"):
                glimmer_default = model_defaults_for_family("glimmer").default_context
                ctx_override = min(self.state.settings.context_override, glimmer_default)
            elif plan.get("is_mlx_lm"):
                var = plan.get("variant")
                fam = var.family if isinstance(var, MlxLmVariant) else "mlx_lm"
                mlx_default = model_defaults_for_family(fam).default_context
                ctx_override = min(self.state.settings.context_override, mlx_default)
            else:
                ctx_override = self.state.settings.context_override
        self.state.settings.apply_to_load_args(args, context_override=ctx_override)
        return args

    def unload(
        self,
        *,
        acquire_sem: Callable[[], bool],
        release_sem: Callable[[], None],
    ) -> dict[str, Any]:
        """Synchronously unload the active model, releasing unified memory while keeping the server alive."""
        from .app import _mlx_telemetry

        with self._lock:
            phase = self.state.phase
            if phase in TRANSITION_PHASES:
                raise RequestError(409, "model transition already in progress", "model_busy")
            if self.state.active_requests > 0:
                raise RequestError(409, "cannot unload model while generation is active", "server_busy")
            if not acquire_sem():
                raise RequestError(409, "cannot unload model while generation is active", "server_busy")
            if self.state.active_requests > 0:
                release_sem()
                raise RequestError(409, "cannot unload model while generation is active", "server_busy")

            if phase == "unloaded" and self.state.engine is None and self._active_engine is None:
                release_sem()
                _, mem = _mlx_telemetry()
                return {
                    "status": "unloaded",
                    "phase": "unloaded",
                    "already_unloaded": True,
                    "freed_mlx_bytes": 0,
                    "memory": mem,
                    "system_memory": read_system_memory().to_dict(),
                }

            eng = self.state.detach_engine()
            if eng is None:
                eng = self._active_engine
            self._active_engine = None
            self.state.set_phase("unloading")

        try:
            freed_bytes = _release_engine_memory(eng)
            eng = None
            self.state.set_unloaded()
            server_log(f"model unloaded (freed ~{freed_bytes / 1e9:.2f} GB MLX memory)")
        finally:
            release_sem()

        _, mem = _mlx_telemetry()
        return {
            "status": "unloaded",
            "phase": "unloaded",
            "already_unloaded": False,
            "freed_mlx_bytes": int(freed_bytes),
            "memory": mem,
            "system_memory": read_system_memory().to_dict(),
        }

    def start_load(
        self,
        payload: dict[str, Any],
        *,
        acquire_sem: Callable[[], bool],
        release_sem: Callable[[], None],
        active_profile: str | None = None,
        settings_updates: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate target model, reserve transition state, and launch background unload+load worker."""
        from .app import _default_model_id, resolve_model_with_progress

        plan = self._preflight_load(payload)
        target_spec = plan["target_spec"]
        swift = bool(plan["swift"])
        target_model_id = plan["model_id_override"] or _default_model_id(target_spec, swift=swift)

        with self._lock:
            if self.state.phase in TRANSITION_PHASES:
                raise RequestError(409, "model transition already in progress", "model_busy")
            if self.state.active_requests > 0:
                raise RequestError(409, "cannot switch model while generation is active", "server_busy")
            if not acquire_sem():
                raise RequestError(409, "cannot switch model while generation is active", "server_busy")
            try:
                if self.state.active_requests > 0:
                    raise RequestError(409, "cannot switch model while generation is active", "server_busy")
                old_eng = self.state.detach_engine()
                if old_eng is None:
                    old_eng = self._active_engine
                self._active_engine = None
                if settings_updates:
                    self.state.settings.apply_profile_overrides(settings_updates)
                initial_phase = "unloading" if old_eng is not None else "loading"
                self.state.begin_transition(
                    initial_phase,
                    target_model=target_spec,
                    target_model_id=target_model_id,
                    swift_overlay=swift,
                    active_profile=active_profile,
                )
            finally:
                release_sem()

            def _worker_fn() -> None:
                nonlocal old_eng
                new_eng: Any = None
                try:
                    if old_eng is not None:
                        freed = _release_engine_memory(old_eng)
                        old_eng = None
                        server_log(f"unloaded previous model before switch (freed ~{freed / 1e9:.2f} GB)")
                    if self.stop_event.is_set():
                        self.state.set_unloaded()
                        return

                    new_args = self._build_load_args(plan, target_model_id)
                    if getattr(new_args, "device", "mlx") == "mlx":
                        new_args.model = resolve_model_with_progress(
                            target_spec,
                            self.state,
                            swift=swift,
                            cancel_check=self.stop_event.is_set,
                            hf_home=self._effective_hf_home(),
                            allow_download=bool(plan["allow_download"]),
                        )
                    if self.stop_event.is_set():
                        self.state.set_unloaded()
                        return

                    self.state.set_phase("loading")
                    new_eng = self.engine_factory(new_args)
                    with self._lock:
                        if self.stop_event.is_set():
                            _release_engine_memory(new_eng)
                            new_eng = None
                            self.state.set_unloaded()
                            return
                        self._active_engine = new_eng

                    self.state.attach_engine(
                        new_eng,
                        model=target_spec,
                        model_id=target_model_id,
                        swift_overlay=swift,
                    )
                    if not getattr(new_args, "no_warmup", False):
                        self.state.set_phase("warming_up")
                        warmup_fn = getattr(new_eng, "warmup", None)
                        if callable(warmup_fn):
                            warmup_fn()
                    if self.stop_event.is_set():
                        return
                    self.state.set_phase("ready")
                    server_log(f"model switched to {target_model_id!r} (context {getattr(new_args, 'context', None)})")
                except BaseException as exc:
                    if new_eng is not None:
                        with self._lock:
                            if self._active_engine is new_eng:
                                self._active_engine = None
                        self.state.detach_engine()
                        _release_engine_memory(new_eng)
                        new_eng = None
                    else:
                        gc.collect()
                    self.state.set_phase("error", error=str(exc))
                    server_log(f"model load failed ({target_spec}): {exc}")
                finally:
                    with self._lock:
                        if self._worker is threading.current_thread():
                            self._worker = None

            worker = threading.Thread(target=_worker_fn, name="lamq6-model-loader", daemon=True)
            self._worker = worker
            worker.start()

        return {
            "status": "loading",
            "phase": initial_phase,
            "model": target_spec,
            "model_id": target_model_id,
        }
