"""Server-side profile persistence and live profile switching for `/v1/profiles`."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Callable

from ..catalog import MISTRAL5_AUTO_PRESETS, is_mistral5_model
from ..service import (
    ServerProfile,
    ServiceConfig,
    default_config_path,
    load_config,
    normalize_profile_id,
    save_config,
)
from .protocols import EFFORTS, RequestError, server_log

_PROFILE_IO_LOCK = threading.Lock()
_VALID_EFFORTS = frozenset({*EFFORTS, "off"})
_ALLOWED_PROFILE_FIELDS = frozenset(
    {
        "id",
        "name",
        "from_current",
        "model",
        "model_id",
        "context",
        "global_kv",
        "reasoning_effort",
        "router_mode",
        "gpu_expert_cache_mb",
        "drafter",
        "full_table",
        "swift_overlay",
        "swift",
        "preset",
        "cache_gb",
        "temp",
        "top_p",
        "top_k",
    }
)


def resolve_profiles_config_path(explicit: Path | None = None) -> Path:
    return explicit if explicit is not None else default_config_path()


def _profile_from_live_state(state: Any, cfg: ServiceConfig, name: str, profile_id: str | None) -> ServerProfile:
    snap = state.snapshot() if state is not None else {}
    settings_obj = getattr(state, "settings", None)
    model = snap.get("model") or cfg.model
    is_nano = is_mistral5_model(str(model))
    temp_val = getattr(settings_obj, "temp_override", None) if settings_obj is not None else cfg.temp
    top_p_val = getattr(settings_obj, "top_p_override", None) if settings_obj is not None else cfg.top_p
    top_k_val = getattr(settings_obj, "top_k_override", None) if settings_obj is not None else cfg.top_k
    effort = str(getattr(settings_obj, "reasoning_effort", None) or snap.get("reasoning_effort") or cfg.reasoning_effort)
    drafter = snap.get("drafter")
    if drafter == "auto":
        drafter = None
    elif drafter is None:
        drafter = cfg.drafter
    preset = snap.get("preset") if is_nano else None
    if preset == "auto":
        preset = None
    router_mode = None if is_nano else snap.get("router_mode")
    kv_mode = "q8_0" if is_nano else str(snap.get("kv_mode") or cfg.global_kv or "q8_0")
    ctx_val = snap.get("context_length") or cfg.context or 262144
    pid = normalize_profile_id(profile_id or name)
    if not pid:
        raise RequestError(400, "profile name must contain at least one letter or digit")
    return ServerProfile(
        id=pid,
        name=name.strip() or pid.replace("-", " ").title(),
        model=str(model),
        model_id=None,
        context=int(ctx_val),
        global_kv=kv_mode,
        reasoning_effort=effort,
        router_mode=router_mode,
        gpu_expert_cache_mb=cfg.gpu_expert_cache_mb,
        drafter=str(drafter) if drafter is not None else None,
        full_table=False if is_nano else bool(cfg.full_table),
        swift_overlay=False if is_nano else bool(snap.get("swift_overlay", cfg.swift_overlay)),
        preset=str(preset) if preset is not None else None,
        cache_gb=cfg.cache_gb if is_nano else None,
        temp=temp_val,
        top_p=top_p_val,
        top_k=top_k_val,
    )


def _validate_and_build_profile(payload: dict[str, Any], state: Any, cfg: ServiceConfig) -> ServerProfile:
    unknown = [k for k in payload if k not in _ALLOWED_PROFILE_FIELDS]
    if unknown:
        raise RequestError(400, f"unknown profile field(s): {', '.join(sorted(unknown))}")

    from_current = payload.get("from_current", False)
    if type(from_current) is not bool:
        raise RequestError(400, "from_current must be a boolean")

    raw_name = payload.get("name")
    raw_id = payload.get("id")
    if raw_name is not None and (not isinstance(raw_name, str) or not raw_name.strip()):
        raise RequestError(400, "name must be a non-empty string")
    if raw_id is not None and (not isinstance(raw_id, str) or not raw_id.strip()):
        raise RequestError(400, "id must be a non-empty string")
    if raw_name is None and raw_id is None:
        raise RequestError(400, "name or id is required")

    pid = normalize_profile_id(str(raw_id or raw_name))
    if not pid:
        raise RequestError(400, "profile id must contain at least one letter or digit")
    name = (raw_name.strip() if isinstance(raw_name, str) else None) or pid.replace("-", " ").title()

    if from_current:
        base = _profile_from_live_state(state, cfg, name, pid)
    else:
        existing = cfg.find_profile(pid)
        if existing is not None:
            base = ServerProfile.from_dict(existing.to_dict(), fallback_model=cfg.model)
            base.id = pid
            base.name = name
        else:
            raw_model = payload.get("model")
            if not isinstance(raw_model, str) or not raw_model.strip():
                raise RequestError(400, "model must be a non-empty string when creating a profile")
            base = ServerProfile(id=pid, name=name, model=raw_model.strip())

    if "model" in payload:
        m = payload["model"]
        if not isinstance(m, str) or not m.strip():
            raise RequestError(400, "model must be a non-empty string")
        base.model = m.strip()
    if "model_id" in payload:
        v = payload["model_id"]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            raise RequestError(400, "model_id must be a non-empty string or null")
        base.model_id = v.strip() if isinstance(v, str) else None
    if "context" in payload:
        v = payload["context"]
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 2):
            raise RequestError(400, "context must be an integer >= 2 or null")
        base.context = v
    if "global_kv" in payload:
        v = payload["global_kv"]
        if not isinstance(v, str) or v.strip() not in ("q8_0", "q4_0", "bf16", "sympq_e8"):
            raise RequestError(400, "global_kv must be one of: q8_0, q4_0, bf16, sympq_e8")
        base.global_kv = v.strip()
    if "reasoning_effort" in payload:
        v = payload["reasoning_effort"]
        if not isinstance(v, str) or v.strip().lower() not in _VALID_EFFORTS:
            raise RequestError(400, f"reasoning_effort must be one of: {', '.join(sorted(_VALID_EFFORTS))}")
        base.reasoning_effort = v.strip().lower()
    if "router_mode" in payload:
        v = payload["router_mode"]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            raise RequestError(400, "router_mode must be a non-empty string or null")
        base.router_mode = v.strip() if isinstance(v, str) else None
    if "gpu_expert_cache_mb" in payload:
        v = payload["gpu_expert_cache_mb"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise RequestError(400, "gpu_expert_cache_mb must be an integer >= 0")
        base.gpu_expert_cache_mb = v
    if "drafter" in payload:
        v = payload["drafter"]
        if v is not None and not isinstance(v, str):
            raise RequestError(400, "drafter must be a string or null")
        cleaned_d = v.strip() if isinstance(v, str) else ""
        base.drafter = None if cleaned_d in ("", "auto") else cleaned_d
    if "full_table" in payload:
        if type(payload["full_table"]) is not bool:
            raise RequestError(400, "full_table must be a boolean")
        base.full_table = payload["full_table"]
    if "swift_overlay" in payload or "swift" in payload:
        sv = payload["swift_overlay"] if "swift_overlay" in payload else payload["swift"]
        if type(sv) is not bool:
            raise RequestError(400, "swift_overlay must be a boolean")
        base.swift_overlay = sv
    if "preset" in payload:
        v = payload["preset"]
        if v is not None and (not isinstance(v, str) or v.strip() not in MISTRAL5_AUTO_PRESETS):
            raise RequestError(400, f"preset must be one of: {', '.join(MISTRAL5_AUTO_PRESETS)}")
        cleaned_p = v.strip() if isinstance(v, str) else ""
        base.preset = None if cleaned_p in ("", "auto") else cleaned_p
    if "cache_gb" in payload:
        v = payload["cache_gb"]
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or float(v) < 0.0:
                raise RequestError(400, "cache_gb must be a finite number >= 0 or null")
            base.cache_gb = float(v)
        else:
            base.cache_gb = None
    if "temp" in payload:
        v = payload["temp"]
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0.0 <= float(v) <= 2.0):
                raise RequestError(400, "temp must be in [0.0, 2.0] or null")
            base.temp = float(v)
        else:
            base.temp = None
    if "top_p" in payload:
        v = payload["top_p"]
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0.0 <= float(v) <= 1.0):
                raise RequestError(400, "top_p must be in [0.0, 1.0] or null")
            base.top_p = float(v)
        else:
            base.top_p = None
    if "top_k" in payload:
        v = payload["top_k"]
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise RequestError(400, "top_k must be an integer >= 0 or null")
            base.top_k = v
        else:
            base.top_k = None

    if is_mistral5_model(base.model):
        base.swift_overlay = False
        base.full_table = False
        base.router_mode = None
        if base.drafter == "dflash2":
            base.drafter = None
    return base


def list_profiles_payload(state: Any, *, config_path: Path | None = None) -> dict[str, Any]:
    path = resolve_profiles_config_path(config_path)
    with _PROFILE_IO_LOCK:
        cfg = load_config(path)
    live_active = getattr(state, "active_profile", None)
    active = live_active if live_active is not None else cfg.active_profile
    return {
        "active_profile": active,
        "management_enabled": bool(getattr(state, "management_enabled", False)),
        "profiles": [p.to_dict() for p in cfg.profiles],
    }


def upsert_profile_payload(state: Any, req: dict[str, Any], *, config_path: Path | None = None) -> dict[str, Any]:
    path = resolve_profiles_config_path(config_path)
    with _PROFILE_IO_LOCK:
        cfg = load_config(path)
        prof = _validate_and_build_profile(req, state, cfg)
        cfg.upsert_profile(prof)
        save_config(cfg, path)
    return {
        "profile": prof.to_dict(),
        "active_profile": getattr(state, "active_profile", None) or cfg.active_profile,
        "profiles": [p.to_dict() for p in cfg.profiles],
    }


def delete_profile_payload(state: Any, profile_id: str, *, config_path: Path | None = None) -> dict[str, Any]:
    path = resolve_profiles_config_path(config_path)
    with _PROFILE_IO_LOCK:
        cfg = load_config(path)
        removed = cfg.delete_profile(profile_id)
        if removed is None:
            raise RequestError(404, f"profile not found: {profile_id}", "profile_not_found")
        save_config(cfg, path)
    if getattr(state, "active_profile", None) == removed.id and hasattr(state, "set_active_profile"):
        state.set_active_profile(None)
    return {
        "deleted": removed.id,
        "active_profile": getattr(state, "active_profile", None),
        "profiles": [p.to_dict() for p in cfg.profiles],
    }


def apply_profile_payload(
    state: Any,
    lifecycle: Any,
    profile_id: str,
    *,
    acquire_sem: Callable[[], bool],
    release_sem: Callable[[], None],
    allow_download: bool = False,
    config_path: Path | None = None,
) -> dict[str, Any]:
    if lifecycle is None:
        raise RequestError(501, "model loading lifecycle is not configured on this server", "not_implemented")
    path = resolve_profiles_config_path(config_path)
    with _PROFILE_IO_LOCK:
        cfg = load_config(path)
        prof = cfg.find_profile(profile_id)
    if prof is None:
        raise RequestError(404, f"profile not found: {profile_id}", "profile_not_found")

    is_nano = is_mistral5_model(prof.model)
    load_req: dict[str, Any] = {
        "model": prof.model,
        "model_id": prof.model_id,
        "swift": False if is_nano else bool(prof.swift_overlay),
        "preset": prof.preset if is_nano else None,
        "router_mode": None if is_nano else prof.router_mode,
        "context": prof.context,
        "global_kv": None if is_nano else prof.global_kv,
        "drafter": prof.drafter,
        "gpu_expert_cache_mb": 0 if is_nano else int(prof.gpu_expert_cache_mb),
        "cache_gb": prof.cache_gb if is_nano else None,
        "allow_download": bool(allow_download),
    }
    settings_updates = {
        "reasoning_effort": prof.reasoning_effort,
        "temp": prof.temp,
        "top_p": prof.top_p,
        "top_k": prof.top_k,
        "min_p": None,
        "context_override": prof.context,
    }
    res = lifecycle.start_load(
        load_req,
        acquire_sem=acquire_sem,
        release_sem=release_sem,
        active_profile=prof.id,
        settings_updates=settings_updates,
    )
    with _PROFILE_IO_LOCK:
        cfg2 = load_config(path)
        if cfg2.find_profile(prof.id) is not None:
            cfg2.apply_profile(prof.id)
            save_config(cfg2, path)
    server_log(f"applying profile {prof.id!r} ({prof.name}): model={prof.model}, drafter={prof.drafter or 'auto'}")
    return {
        **res,
        "active_profile": prof.id,
        "profile": prof.to_dict(),
    }
