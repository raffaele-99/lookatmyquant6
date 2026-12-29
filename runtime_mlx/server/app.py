"""Server lifecycle, telemetry state, early-bind HTTP server, and CLI entrypoint for `lamq6 serve`."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..cli_args import (
    PREFILL_CHUNK_HELP,
    add_drafter_args,
    add_mistral5_args,
    add_qwen4_args,
    add_vision_args,
    validate_draft_args,
    validate_mistral5_args,
    validate_mlx_device,
    validate_qwen4_args,
)
from ..common.capacity import DEFAULT_CAPACITY, VALID_CAPACITIES, CapacityController, normalize_capacity
from ..common.sysmem import read_system_memory
from ..mistral5 import FORMATS as NANO_FORMATS
from ..qwen4.codec import PLETableResolutionError

from .engine import Engine
from .handlers import MAX_CONNECTIONS, make_handler
from .management import (
    ModelLifecycleManager,
    RuntimeSettings,
    _available_efforts_for_engine,
    _engine_drafter_name,
    _normalize_effort_for_engine,
    _offline_prompt_cache_telemetry,
    engine_vision_supported,
)
from .protocols import EFFORTS, _is_loopback, server_log

DEFAULT_PORT = 5267


def _mlx_telemetry() -> tuple[str | None, dict[str, int]]:
    """Read Apple Silicon MLX memory and device info safely (returns zeros off-MLX)."""
    try:
        import mlx.core as mx

        info = mx.device_info() or {}
        dev_name = info.get("device_name")
        mem = {
            "active_bytes": int(mx.get_active_memory()),
            "peak_bytes": int(mx.get_peak_memory()),
            "cache_bytes": int(mx.get_cache_memory()),
            "system_total_bytes": int(info.get("memory_size", 0) or 0),
            "recommended_working_set_bytes": int(info.get("max_recommended_working_set_size", 0) or 0),
        }
        return (str(dev_name) if dev_name else None), mem
    except Exception:
        return None, {
            "active_bytes": 0,
            "peak_bytes": 0,
            "cache_bytes": 0,
            "system_total_bytes": 0,
            "recommended_working_set_bytes": 0,
        }


def _gpu_expert_cache_telemetry(model_obj: Any) -> dict[str, Any] | None:
    """Return dynamic GPU LRU expert cache telemetry for split Qwen4 or streaming Mistral 5 Nano."""
    if model_obj is None:
        return None
    stats_fn = getattr(model_obj, "gpu_expert_cache_stats", None)
    if callable(stats_fn):
        try:
            stats = stats_fn()
        except Exception:
            return None
        if not isinstance(stats, dict):
            return None
        budget_mb = int(stats.get("budget_mb", getattr(model_obj, "gpu_expert_cache_mb", 0)) or 0)
        if budget_mb <= 0:
            return None
        return stats
    arena = getattr(model_obj, "cache", None)
    arena_stats_fn = getattr(arena, "stats", None) if arena is not None else None
    if not callable(arena_stats_fn):
        return None
    try:
        st = arena_stats_fn()
    except Exception:
        return None
    if not isinstance(st, dict):
        return None
    hits = int(st.get("hits", 0) or 0)
    misses = int(st.get("misses", 0) or 0)
    total = hits + misses
    cap_bytes = int(st.get("capacity_bytes", 0) or 0)
    return {
        **st,
        "budget_mb": cap_bytes // (1 << 20),
        "allocated_bytes": int(st.get("slab_bytes", 0) or 0),
        "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
    }


def _prompt_cache_telemetry(engine: Any) -> dict[str, Any]:
    """Summarize disk and memory prompt-cache state for `/v1/status`."""
    pc = getattr(engine, "prompt_cache", None) if engine is not None else None
    if pc is None:
        return {"enabled": False, "dir": None, "budget_gb": 0.0, "used_bytes": 0, "snapshot_count": 0, "memory_entries": 0}
    cache_dir = getattr(pc, "cache_dir", None)
    entries = getattr(pc, "_entries", None)
    mem_entries = len(entries) if isinstance(entries, list) else int(getattr(pc, "memory_entries", 0) or 0)
    max_disk_gb = getattr(pc, "max_disk_gb", None)
    if max_disk_gb is not None:
        budget_gb = float(max_disk_gb or 0.0)
    else:
        budget_gb = round(float(getattr(pc, "max_disk_bytes", 0) or 0) / float(1 << 30), 2)
    used_bytes, snap_count = 0, 0
    if cache_dir is not None:
        disk_index = getattr(pc, "_disk_index", None)
        if isinstance(disk_index, dict):
            entries_snap = list(disk_index.values())
            snap_count = len(entries_snap)
            used_bytes = sum(int(m.get("bytes", 0) or 0) for m in entries_snap if isinstance(m, dict))
        else:
            p = Path(cache_dir)
            if p.is_dir():
                for fp in p.iterdir():
                    if fp.is_file() and fp.suffix == ".safetensors":
                        try:
                            used_bytes += fp.stat().st_size
                            snap_count += 1
                        except OSError:
                            pass
    return {
        "enabled": cache_dir is not None or mem_entries > 0 or int(getattr(pc, "max_entries", 0) or 0) > 0,
        "dir": str(cache_dir) if cache_dir is not None else None,
        "budget_gb": budget_gb,
        "used_bytes": int(used_bytes),
        "snapshot_count": int(snap_count),
        "memory_entries": int(mem_entries),
    }


def clear_engine_prompt_cache(engine: Any) -> dict[str, int]:
    """Delete disk prompt-cache files and clear in-memory and live hot snapshots on an idle engine."""
    pc = getattr(engine, "prompt_cache", None) if engine is not None else None
    if pc is None:
        clear_fn = getattr(engine, "clear_cache", None) if engine is not None else None
        if callable(clear_fn):
            res = clear_fn()
            if isinstance(res, dict):
                return res
        return {"cleared_bytes": 0, "removed_files": 0}

    if hasattr(pc, "cancel_pending_disk"):
        pc.cancel_pending_disk()

    def _do_clear() -> dict[str, int]:
        cleared_bytes = 0
        removed_files = 0
        if hasattr(pc, "wait_disk_io"):
            pc.wait_disk_io()
        entries = getattr(pc, "_entries", None)
        if isinstance(entries, list):
            entries.clear()
        if hasattr(pc, "release_hot"):
            pc.release_hot()
        cache_dir = getattr(pc, "cache_dir", None)
        if cache_dir is not None:
            p = Path(cache_dir)
            if p.is_dir():
                for fp in list(p.iterdir()):
                    name = fp.name
                    is_cache = name.endswith((".safetensors", ".meta.json")) or (name.startswith(".") and ".tmp" in name)
                    if not is_cache or not fp.is_file():
                        continue
                    try:
                        sz = fp.stat().st_size
                        fp.unlink()
                        cleared_bytes += sz
                        removed_files += 1
                    except OSError:
                        pass
        disk_index = getattr(pc, "_disk_index", None)
        if isinstance(disk_index, dict):
            disk_index.clear()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
        return {"cleared_bytes": int(cleared_bytes), "removed_files": int(removed_files)}

    ex = getattr(engine, "_executor", None)
    if ex is not None:
        return ex.submit(_do_clear).result()
    return _do_clear()


class ServerState:
    """Thread-safe lifecycle, download progress, and telemetry state for `lamq6 serve`."""

    def __init__(
        self,
        *,
        model: str | None = "",
        model_id: str | None = "",
        host: str = "127.0.0.1",
        port: int = 0,
        swift_overlay: bool = False,
        capacity: int = DEFAULT_CAPACITY,
        phase: str = "ready",
        engine: Any = None,
        management_enabled: bool | None = None,
        settings: RuntimeSettings | None = None,
        prompt_cache_dir: str | None = None,
        prompt_cache_gb: float = 20.0,
        active_profile: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.model: str | None = model
        self.model_id: str | None = model_id
        self.last_model: str | None = model or None
        self.target_model: str | None = None
        self.active_profile: str | None = active_profile
        self.host = host
        self.port = port
        self.management_enabled = _is_loopback(host) if management_enabled is None else bool(management_enabled)
        self.swift_overlay = bool(swift_overlay)
        self.phase = phase
        self.error: str | None = None
        self.engine = engine
        self.prompt_cache_dir = prompt_cache_dir
        self.prompt_cache_gb = float(prompt_cache_gb)
        if settings is not None:
            self.settings = settings
        else:
            eng_args = getattr(engine, "args", None) if engine is not None else None
            self.settings = RuntimeSettings(
                reasoning_effort=str(getattr(eng_args, "reasoning_effort", "medium") or "medium"),
                repeat_guard=not bool(getattr(eng_args, "no_repeat_guard", False)),
                max_tokens=getattr(eng_args, "max_tokens", None),
                seed=getattr(eng_args, "seed", None),
            )
        eng_ctrl = getattr(engine, "capacity_controller", None) if engine is not None else None
        if isinstance(eng_ctrl, CapacityController):
            self.capacity_controller = eng_ctrl
            if capacity != DEFAULT_CAPACITY:
                self.capacity_controller.set_capacity(capacity)
        else:
            self.capacity_controller = CapacityController(capacity)
            if engine is not None:
                try:
                    engine.capacity_controller = self.capacity_controller
                except Exception:
                    pass
        self.active_requests = 0
        self.requests_served = 0
        self.last_generation_tps: float | None = None
        self.download_active = False
        self.download_completed_bytes = 0
        self.download_total_bytes = 0
        self.download_current_file: str | None = None

    @property
    def status_label(self) -> str:
        with self._lock:
            if self.phase == "ready":
                return "ready"
            if self.phase == "unloaded":
                return "unloaded"
            return "error" if self.phase == "error" else "loading"

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self.phase == "ready" and self.engine is not None

    def set_phase(self, phase: str, *, error: str | None = None) -> None:
        with self._lock:
            self.phase = phase
            self.error = error
            if phase != "downloading":
                self.download_active = False
            if phase in ("ready", "unloaded"):
                self.target_model = None

    def set_active_profile(self, profile_id: str | None) -> None:
        with self._lock:
            self.active_profile = profile_id

    def begin_transition(
        self,
        phase: str,
        *,
        target_model: str | None = None,
        target_model_id: str | None = None,
        swift_overlay: bool = False,
        active_profile: str | None = None,
    ) -> None:
        with self._lock:
            self.phase = phase
            self.error = None
            self.target_model = target_model
            self.active_profile = active_profile
            if target_model is not None:
                self.model = target_model
                self.last_model = target_model
            if target_model_id is not None:
                self.model_id = target_model_id
            self.swift_overlay = bool(swift_overlay)
            self.download_active = False
            self.download_completed_bytes = 0
            self.download_total_bytes = 0
            self.download_current_file = None

    def detach_engine(self) -> Any:
        with self._lock:
            eng = self.engine
            self.engine = None
            return eng

    def set_unloaded(self) -> None:
        with self._lock:
            self.engine = None
            self.phase = "unloaded"
            self.error = None
            self.target_model = None
            self.active_profile = None
            self.model = None
            self.model_id = None
            self.swift_overlay = False
            self.last_generation_tps = None
            self.download_active = False
            self.download_completed_bytes = 0
            self.download_total_bytes = 0
            self.download_current_file = None

    def set_download(
        self,
        *,
        active: bool,
        completed_bytes: int | None = None,
        total_bytes: int | None = None,
        current_file: str | None = None,
    ) -> None:
        with self._lock:
            self.download_active = active
            if completed_bytes is not None:
                self.download_completed_bytes = max(0, int(completed_bytes))
            if total_bytes is not None:
                self.download_total_bytes = max(0, int(total_bytes))
            if current_file is not None:
                self.download_current_file = current_file

    def add_download_bytes(self, delta: int, *, current_file: str | None = None) -> None:
        with self._lock:
            self.download_active = True
            self.download_completed_bytes = max(0, self.download_completed_bytes + int(delta))
            if current_file:
                self.download_current_file = current_file

    def attach_engine(
        self,
        engine: Any,
        *,
        model: str | None = None,
        model_id: str | None = None,
        swift_overlay: bool | None = None,
    ) -> None:
        with self._lock:
            self.engine = engine
            if model is not None:
                self.model = model
                self.last_model = model
            if model_id is not None:
                self.model_id = model_id
            if swift_overlay is not None:
                self.swift_overlay = bool(swift_overlay)
            try:
                engine.capacity_controller = self.capacity_controller
            except Exception:
                pass

    @property
    def capacity(self) -> int:
        return self.capacity_controller.capacity

    def set_capacity(self, value: int) -> int:
        cap = self.capacity_controller.set_capacity(value)
        with self._lock:
            eng = self.engine
        if eng is not None:
            eng_ctrl = getattr(eng, "capacity_controller", None)
            if isinstance(eng_ctrl, CapacityController) and eng_ctrl is not self.capacity_controller:
                eng_ctrl.set_capacity(cap)
        return cap

    def begin_request(self) -> None:
        with self._lock:
            self.active_requests += 1

    def end_request(self, *, served: bool = True, tps: float | None = None) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            if served:
                self.requests_served += 1
            if tps is not None and tps > 0:
                self.last_generation_tps = round(float(tps), 2)

    def catalog_meta(self) -> dict[str, Any]:
        """Return lightweight model identity fields without invoking MLX or Mach memory telemetry."""
        with self._lock:
            phase = self.phase
            model_spec = self.model
            model_id = self.model_id
            target_model = self.target_model
            engine = self.engine
        model_obj = getattr(engine, "m", None) if engine is not None else None
        fmt = getattr(engine, "fmt", None) if engine is not None else None
        packed_dir = getattr(model_obj, "packed_dir", None) if model_obj is not None else None
        if packed_dir is None and fmt in NANO_FORMATS and model_obj is not None:
            cpaths = getattr(model_obj, "cache_paths", None)
            if cpaths:
                packed_dir = cpaths[0]
        return {
            "model": model_spec,
            "model_id": model_id,
            "target_model": target_model,
            "model_path": str(packed_dir) if packed_dir is not None else None,
            "phase": phase,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable `/v1/status` payload."""
        with self._lock:
            phase, error, engine = self.phase, self.error, self.engine
            active_reqs, served, last_tps = self.active_requests, self.requests_served, self.last_generation_tps
            dl = {
                "active": self.download_active,
                "completed_bytes": self.download_completed_bytes,
                "total_bytes": self.download_total_bytes,
                "current_file": self.download_current_file,
            }
            model_spec, model_id, target_model = self.model, self.model_id, self.target_model
            active_profile = self.active_profile
            host, port = self.host, self.port
            management_enabled = self.management_enabled
            swift_overlay = self.swift_overlay
            cfg_pc_dir, cfg_pc_gb = self.prompt_cache_dir, self.prompt_cache_gb
            uptime = max(0.0, time.monotonic() - self.started_at)

        if last_tps is None and engine is not None:
            eng_tps = getattr(engine, "last_generation_tps", None)
            if isinstance(eng_tps, (int, float)) and eng_tps > 0:
                last_tps = round(float(eng_tps), 2)

        dev_name, mem = _mlx_telemetry()
        sys_mem = read_system_memory().to_dict()
        args = getattr(engine, "args", None) if engine is not None else None
        model_obj = getattr(engine, "m", None) if engine is not None else None
        manifest = getattr(model_obj, "manifest", None) if model_obj is not None else None
        if isinstance(manifest, dict) and manifest.get("weight_overlay") is not None:
            swift_overlay = True
        fmt = getattr(engine, "fmt", None) if engine is not None else None
        is_nano = fmt in NANO_FORMATS
        packed_dir = getattr(model_obj, "packed_dir", None) if model_obj is not None else None
        if packed_dir is None and is_nano and model_obj is not None:
            cpaths = getattr(model_obj, "cache_paths", None)
            if cpaths:
                packed_dir = cpaths[0]
        embed_obj = getattr(model_obj, "embed", None) if model_obj is not None else None
        embed_mode = None
        if is_nano:
            embed_mode = "stream"
        elif embed_obj is not None:
            embed_mode = "gpu" if getattr(embed_obj, "_gpu_dense", None) is not None else "stream"

        kv_mode = getattr(model_obj, "kv_mode", None)
        if kv_mode is None and model_obj is not None:
            if is_nano:
                kv_mode = "fp8"
            else:
                kv_mode = getattr(getattr(model_obj, "cfg", None), "global_kv_mode", None)

        prefill_chunk = getattr(engine, "effective_prefill_chunk", None)
        if prefill_chunk is None and args is not None:
            raw_chunk = getattr(args, "prefill_chunk", None)
            if isinstance(raw_chunk, int) and raw_chunk > 0:
                prefill_chunk = raw_chunk

        preset_name = getattr(engine, "effective_preset", None) if is_nano else None
        if preset_name is None and is_nano and args is not None:
            preset_name = getattr(args, "preset", None)

        router_mode = getattr(model_obj, "active_router_mode", None) if model_obj is not None else None
        if router_mode is None and args is not None and not is_nano:
            router_mode = getattr(args, "router_mode", None)

        drafter_name = _engine_drafter_name(engine, args, is_nano)
        with self.settings._lock:
            raw_effort = self.settings.reasoning_effort
        avail_efforts = _available_efforts_for_engine(engine)
        norm_effort = _normalize_effort_for_engine(raw_effort, engine)

        pc_info = _prompt_cache_telemetry(engine)
        if not pc_info["enabled"] and cfg_pc_dir:
            pc_info = _offline_prompt_cache_telemetry(Path(cfg_pc_dir), cfg_pc_gb)

        status_str = (
            "ready"
            if phase == "ready"
            else ("unloaded" if phase == "unloaded" else ("error" if phase == "error" else "loading"))
        )

        return {
            "status": status_str,
            "phase": phase,
            "error": error,
            "pid": os.getpid(),
            "uptime_seconds": round(uptime, 1),
            "model": model_spec,
            "model_id": model_id,
            "model_path": str(packed_dir) if packed_dir is not None else None,
            "target_model": target_model,
            "active_profile": active_profile,
            "format": fmt,
            "swift_overlay": swift_overlay,
            "preset": preset_name,
            "router_mode": router_mode,
            "drafter": drafter_name,
            "reasoning_effort": norm_effort,
            "available_reasoning_efforts": avail_efforts,
            "device_name": dev_name,
            "host": host,
            "port": port,
            "management_enabled": management_enabled,
            "context_length": getattr(args, "context", None) if args is not None else None,
            "vision_supported": engine_vision_supported(engine),
            "kv_mode": kv_mode,
            "embed_mode": embed_mode,
            "prefill_chunk": prefill_chunk,
            "mtp_enabled": getattr(engine, "drafter", None) is not None if engine is not None else False,
            "capacity": self.capacity_controller.capacity,
            "busy": active_reqs > 0,
            "active_requests": active_reqs,
            "requests_served": served,
            "last_generation_tps": last_tps,
            "memory": mem,
            "system_memory": sys_mem,
            "prompt_cache": pc_info,
            "gpu_expert_cache": _gpu_expert_cache_telemetry(model_obj),
            "download": dl,
        }


def _make_hf_progress_tqdm(state: ServerState, model_spec: str, total_bytes: int):
    """Build a `huggingface_hub.utils.tqdm` subclass reporting download bytes to `ServerState`."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    class _ServerProgressTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            bar_name = str(kwargs.get("name") or "")
            desc = str(kwargs.get("desc") or "")
            unit = str(kwargs.get("unit") or "")
            is_byte_bar = unit in ("B", "iB") or bool(kwargs.get("unit_scale"))
            # Ignore the secondary `.transfer` bar so bytes are never double-counted.
            self._track_bytes = is_byte_bar and not bar_name.endswith(".transfer") and desc != "Downloading bytes"
            self._desc = desc
            super().__init__(*args, **kwargs)
            if self._track_bytes:
                if total_bytes == 0 and isinstance(self.total, (int, float)) and self.total > 0:
                    state.set_download(active=True, total_bytes=int(self.total), current_file=desc or model_spec)
                elif desc:
                    state.set_download(active=True, current_file=desc)

        def update(self, n=1):
            res = super().update(n)
            if self._track_bytes and n and n > 0:
                if total_bytes == 0 and isinstance(self.total, (int, float)) and self.total > state.download_total_bytes:
                    state.set_download(active=True, total_bytes=int(self.total))
                cur = getattr(self, "desc", None) or self._desc or None
                state.add_download_bytes(int(n), current_file=str(cur) if cur else None)
            return res

        def refresh(self, *args, **kwargs):
            if self._track_bytes and total_bytes == 0 and isinstance(self.total, (int, float)) and self.total > state.download_total_bytes:
                state.set_download(active=True, total_bytes=int(self.total))
            return super().refresh(*args, **kwargs)

        def set_description(self, desc=None, refresh=True):
            if desc:
                self._desc = str(desc)
                if self._track_bytes:
                    state.set_download(active=True, current_file=self._desc)
            return super().set_description(desc, refresh=refresh)

        def set_description_str(self, desc=None, refresh=True):
            if desc:
                self._desc = str(desc)
                if self._track_bytes:
                    state.set_download(active=True, current_file=self._desc)
            return super().set_description_str(desc, refresh=refresh)

    return _ServerProgressTqdm


def _default_model_id(model_spec: str, *, swift: bool = False) -> str:
    leaf = model_spec.rstrip("/").split("/")[-1]
    if not swift or leaf.lower().startswith("swift-"):
        return leaf
    if leaf.startswith("Qwen4-"):
        return f"Swift-{leaf}"
    return f"{leaf}-swift"


def resolve_model_with_progress(
    model_spec: str,
    state: ServerState,
    *,
    swift: bool = False,
    cancel_check: Any = None,
    hf_home: str | Path | None = None,
    allow_download: bool = True,
) -> str:
    """Resolve a local path or download a Hugging Face repo while updating `ServerState` progress."""
    if swift:
        from ..catalog import lookup_variant

        variant = lookup_variant(model_spec)
        if variant is not None and variant.is_split:
            raise ValueError(
                "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
                "(18.6GB, 14.0GB, or 11.8GB); split checkpoints are not supported."
            )

    p = Path(model_spec).expanduser()
    if p.exists():
        resolved = str(p)
    elif not (model_spec.count("/") == 1 and not model_spec.startswith((".", "/", "~"))):
        raise FileNotFoundError(f"model path does not exist: {model_spec}")
    else:
        from huggingface_hub import HfApi, snapshot_download

        from ..catalog import hf_hub_dir, scan_local_models

        cache_kw: dict[str, Any] = {}
        if hf_home is not None:
            cache_kw["cache_dir"] = str(hf_hub_dir(hf_home))
        if model_spec in ("FermionResearch/Neutrino-2", "FermionResearch/Neutrino-2-Draft"):
            cache_kw["ignore_patterns"] = ["*-server.weights"]

        resolved = None
        try:
            resolved = str(snapshot_download(repo_id=model_spec, local_files_only=True, **cache_kw))
        except Exception:
            pass

        if resolved is None:
            scanned = scan_local_models(hf_home).get(model_spec)
            if scanned and scanned.get("downloaded") and scanned.get("snapshot_path"):
                snap_p = Path(scanned["snapshot_path"])
                if snap_p.is_dir():
                    resolved = str(snap_p)

        if resolved is None:
            if not allow_download:
                raise FileNotFoundError(
                    f"model {model_spec!r} is not downloaded locally and allow_download is false"
                )
            state.set_phase("downloading")
            total_bytes = 0
            try:
                info = HfApi().model_info(model_spec, files_metadata=True)
                for sib in getattr(info, "siblings", None) or ():
                    rf = str(getattr(sib, "rfilename", "") or "")
                    if cache_kw.get("ignore_patterns") and rf.endswith("-server.weights"):
                        continue
                    sz = getattr(sib, "size", None)
                    if isinstance(sz, int) and sz > 0:
                        total_bytes += sz
            except Exception:
                total_bytes = 0
            state.set_download(active=True, completed_bytes=0, total_bytes=total_bytes, current_file=model_spec)
            server_log(f"downloading {model_spec}" + (f" ({total_bytes / 1e9:.2f} GB)" if total_bytes else ""))

            progress_cls = _make_hf_progress_tqdm(state, model_spec, total_bytes)
            try:
                resolved = str(snapshot_download(repo_id=model_spec, tqdm_class=progress_cls, **cache_kw))
            finally:
                state.set_download(active=False)

    if not swift:
        return resolved

    from ..runtime import detect_format

    if detect_format(resolved) != "qwen4-packed-1":
        raise ValueError("Swift BF16 attention overlay requires a whole packed Qwen4 model")

    from ..qwen4.swift_overlay import ensure_swift_overlay

    downloading_started = [False]

    def _on_swift_progress(completed: int, total: int, label: str) -> None:
        if not downloading_started[0]:
            downloading_started[0] = True
            state.set_phase("downloading")
            server_log(f"building Swift BF16 attention overlay ({total / 1e9:.2f} GB)")
        state.set_download(active=True, completed_bytes=completed, total_bytes=total, current_file=label)

    try:
        overlay_path = ensure_swift_overlay(
            resolved,
            progress_cb=_on_swift_progress,
            cancel_check=cancel_check,
            quiet=True,
        )
    finally:
        if downloading_started[0]:
            state.set_download(active=False)
    return str(overlay_path)


class BoundedHTTPServer(ThreadingHTTPServer):
    """Bound the number of HTTP worker threads, including connections still sending headers."""

    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, address, handler, *, max_connections: int = MAX_CONNECTIONS):
        self._connections = threading.BoundedSemaphore(max(1, int(max_connections)))
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self._connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()


def add_serve_args(p: argparse.ArgumentParser) -> None:
    """Register CLI flags for `lamq6 serve`."""
    p.add_argument("model", help="packed Inkling-2-Mini, Qwen4, or Mistral 5 Nano directory or Hugging Face repo ID")
    p.add_argument("--device", default="mlx", help="Apple Silicon MLX device (mlx)")
    add_drafter_args(p)
    p.add_argument(
        "--codec",
        choices=("full", "latin"),
        default="full",
        help="Inkling output-head vocabulary codec: full (200K) or latin (~118.5K ASCII/Latin/code/math)",
    )
    add_qwen4_args(p)
    add_mistral5_args(p)
    add_vision_args(p)
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1, network listening requires LAMQ_API_KEY)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TCP listen port (default {DEFAULT_PORT})")
    p.add_argument("--model-id", default=None, help="model id reported by /v1/models (default: the model's name)")
    p.add_argument(
        "--context",
        type=int,
        default=None,
        help="prompt + completion token limit (default 262144 for Qwen4 MLX, 131072 for Mistral 5 Nano, 32768 otherwise)",
    )
    p.add_argument("--max-tokens", type=int, default=None, help="completion tokens when a request sets none (default: remaining context)")
    p.add_argument("--reasoning-effort", default="medium", choices=EFFORTS, help="default chat template reasoning effort")
    p.add_argument("--temp", type=float, default=None, help="temperature when a request sets none (0 = greedy; default: model-specific)")
    p.add_argument("--top-p", type=float, default=None, help="top-p when a request sets none (default: model-specific)")
    p.add_argument("--top-k", type=int, default=None, help="top-k when a request sets none (0 uses all tokens; default: model-specific)")
    p.add_argument("--seed", type=int, help="sampling seed for Qwen4 when a request sets none")
    p.add_argument("--prompt-cache", type=int, default=0, help="local single-user prompt-prefix snapshots kept (default 0)")
    p.add_argument("--prompt-cache-dir", default=None, help="persist prompt-prefix snapshots on disk across restarts (loopback only)")
    p.add_argument("--prompt-cache-gb", type=float, default=20.0, help="disk budget in GiB for --prompt-cache-dir (default 20)")
    p.add_argument("--no-repeat-guard", action="store_true", help="disable the stateless agent tool-loop repetition guard")
    p.add_argument("--prefill-chunk", type=int, default=-1, help=PREFILL_CHUNK_HELP)
    p.add_argument(
        "--global-kv",
        default=None,
        help="Qwen4 MLX defaults to q8_0 (bf16, q8_0, q4_0). Muse Glimmer 1.5 supports bf16, q8_0, q4_0, sympq_e8. Inkling MLX defaults to fp16",
    )
    p.add_argument(
        "--global-sparse-k",
        type=int,
        default=None,
        metavar="N",
        help="Muse Glimmer 1.5 global sparse token budget above 16K context (default: 8192; set 0 for exact dense)",
    )
    p.add_argument(
        "--ane-prefill",
        choices=("auto", "on", "off"),
        default=None,
        help="Muse Glimmer 1.5 Apple Neural Engine FFN split prefill mode (auto, on, or off)",
    )
    p.add_argument("--max-batch", type=int, default=32, help="max concurrent batched Inkling MLX requests (default 32; 1 = single-stream)")
    p.add_argument("--prefill-step", type=int, default=512, help="tokens per interleaved prefill quantum in batched mode (default 512)")
    p.add_argument("--dspark-max-batch", type=int, default=4, help="load-adaptive DSpark cutoff in batched mode (default 4)")
    p.add_argument("--no-prefix-cache", action="store_true", help="disable automatic zero-copy shared-prefix KV reuse in batched mode")
    p.add_argument("--no-verify", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument(
        "--capacity",
        type=int,
        default=DEFAULT_CAPACITY,
        choices=VALID_CAPACITIES,
        help="inference duty-cycle capacity percentage (20-100 in 10%% steps, default 100)",
    )


def _install_shutdown_signals(srv: BoundedHTTPServer, stop_event: threading.Event) -> list[tuple[int, Any]]:
    """Install SIGTERM and SIGINT handlers on the main thread for clean `launchd` shutdown."""
    if threading.current_thread() is not threading.main_thread():
        return []

    def _request_shutdown(signum, _frame):
        if stop_event.is_set():
            return
        stop_event.set()
        sig_name = signal.Signals(signum).name if signum in signal.Signals._value2member_map_ else str(signum)
        server_log(f"received {sig_name}; shutting down")
        threading.Thread(target=srv.shutdown, name="lamq6-shutdown", daemon=True).start()

    previous: list[tuple[int, Any]] = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old = signal.getsignal(sig)
            signal.signal(sig, _request_shutdown)
            previous.append((sig, old))
        except (OSError, ValueError):
            pass
    return previous


def _restore_signals(previous: list[tuple[int, Any]]) -> None:
    for sig, old in previous:
        try:
            signal.signal(sig, old)
        except (OSError, ValueError):
            pass


def _resolve_engine_class(args: argparse.Namespace) -> type:
    """Validate `--device mlx` and resolve the MLX server `Engine` class."""
    try:
        validate_mlx_device(args.device)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    # Resolve via the `runtime_mlx.server` facade so tests patching `runtime_mlx.server.Engine` work.
    pkg = sys.modules.get("runtime_mlx.server")
    return getattr(pkg, "Engine", Engine)


def serve(args: argparse.Namespace) -> int:
    """Validate arguments, bind the HTTP server early, load the model, and serve until shutdown."""
    validate_draft_args(args)
    validate_qwen4_args(args)
    validate_mistral5_args(args)
    api_key = os.environ.get("LAMQ_API_KEY")
    loopback = _is_loopback(args.host)
    if not loopback and not api_key:
        raise SystemExit("network listening requires LAMQ_API_KEY")
    max_batch = getattr(args, "max_batch", 32)
    prefill_step = getattr(args, "prefill_step", 512)
    dspark_max_batch = getattr(args, "dspark_max_batch", 4)
    try:
        capacity = normalize_capacity(getattr(args, "capacity", DEFAULT_CAPACITY))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not (
        0 <= args.prompt_cache <= 8
        and (args.context is None or args.context >= 2)
        and (args.max_tokens is None or args.max_tokens > 0)
        and (args.temp is None or 0 <= args.temp <= 2)
        and (args.top_p is None or 0 <= args.top_p <= 1)
        and (getattr(args, "top_k", None) is None or args.top_k >= 0)
        and (getattr(args, "seed", None) is None or -(1 << 63) <= args.seed < (1 << 64))
        and (getattr(args, "global_sparse_k", None) is None or 0 <= args.global_sparse_k < (1 << 31))
        and getattr(args, "prompt_cache_gb", 20.0) >= 0
        and 1 <= max_batch <= 128
        and prefill_step >= 64
        and dspark_max_batch >= 0
    ):
        raise SystemExit("invalid server limits or sampling defaults")

    engine_class = _resolve_engine_class(args)
    if not loopback or api_key:
        args.prompt_cache = 0
        args.prompt_cache_dir = None

    original_model = str(args.model)
    swift_enabled = bool(getattr(args, "swift", False))
    if swift_enabled:
        from ..catalog import lookup_variant

        variant = lookup_variant(original_model)
        if variant is not None and variant.is_split:
            raise ValueError(
                "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
                "(18.6GB, 14.0GB, or 11.8GB); split checkpoints are not supported."
            )
    model_id = args.model_id or _default_model_id(original_model, swift=swift_enabled)
    # Capture explicit CLI overrides and baseline flags before Engine._load() mutates `args`.
    base_args = argparse.Namespace(**vars(args))
    runtime_settings = RuntimeSettings.from_args(base_args)
    req_ext_vol = os.environ.get("LAMQ_REQUIRE_EXTERNAL_VOLUME", "").strip().lower() in ("1", "true", "yes")
    initial_profile: str | None = None
    try:
        from ..service import load_config as _load_svc_cfg

        svc_cfg = _load_svc_cfg()
        if svc_cfg.active_profile:
            ap = svc_cfg.find_profile(svc_cfg.active_profile)
            if ap is not None and ap.model == original_model:
                initial_profile = ap.id
    except Exception:
        initial_profile = None
    stop_event = threading.Event()
    state = ServerState(
        model=original_model,
        model_id=model_id,
        host=args.host,
        port=args.port,
        swift_overlay=swift_enabled,
        capacity=capacity,
        phase="starting",
        management_enabled=loopback,
        settings=runtime_settings,
        prompt_cache_dir=getattr(args, "prompt_cache_dir", None),
        prompt_cache_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
        active_profile=initial_profile,
    )
    lifecycle = ModelLifecycleManager(
        state=state,
        base_args=base_args,
        engine_factory=engine_class,
        stop_event=stop_event,
        require_external_volume=req_ext_vol,
    )
    handler = make_handler(
        None,
        model_id,
        api_key=api_key,
        loopback=loopback,
        state=state,
        lifecycle=lifecycle,
    )
    max_conns = max(MAX_CONNECTIONS, int(max_batch) * 2 + 64)
    load_error: list[BaseException] = []

    with BoundedHTTPServer((args.host, args.port), handler, max_connections=max_conns) as srv:
        state.port = int(srv.server_port)
        prev_signals = _install_shutdown_signals(srv, stop_event)
        address = f"[{args.host}]" if ":" in args.host else args.host

        def _bootstrap() -> None:
            try:
                if args.device == "mlx":
                    args.model = resolve_model_with_progress(
                        original_model, state, swift=swift_enabled, cancel_check=stop_event.is_set,
                    )
                if stop_event.is_set():
                    return
                state.set_phase("loading")
                eng = engine_class(args)
                if stop_event.is_set():
                    try:
                        eng.close()
                    except Exception:
                        pass
                    return
                lifecycle.register_engine(eng)
                state.attach_engine(eng)
                if not args.no_warmup:
                    state.set_phase("warming_up")
                    eng.warmup()
                if stop_event.is_set():
                    return
                state.set_phase("ready")
                batch_note = f", max_batch {args.max_batch}" if getattr(eng, "scheduler", None) is not None else ""
                cap_note = f", capacity {state.capacity}%" if state.capacity < DEFAULT_CAPACITY else ""
                samp_parts = [f"temp {args.temp}", f"top_p {args.top_p}"]
                if getattr(args, "top_k", 0):
                    samp_parts.append(f"top_k {args.top_k}")
                if getattr(args, "min_p", 0.0):
                    samp_parts.append(f"min_p {args.min_p}")
                server_log(
                    f"serving {model_id!r} on http://{address}:{srv.server_port}/v1 (context {args.context}, "
                    f"reasoning_effort {args.reasoning_effort}, {', '.join(samp_parts)}{batch_note}{cap_note})"
                )
            except BaseException as exc:
                state.set_phase("error", error=str(exc))
                load_error.append(exc)
                server_log(f"startup failed: {exc}")
                srv.shutdown()

        loader = threading.Thread(target=_bootstrap, name="lamq6-loader", daemon=True)
        loader.start()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            stop_event.set()
        finally:
            stop_event.set()
            _restore_signals(prev_signals)
            loader.join(timeout=5.0)
            lifecycle.close_all()

    if load_error:
        raise load_error[0]
    return 0


def main(argv: list[str] | None = None, *, default_device: str = "mlx") -> int:
    """CLI entry point for `lamq6 serve`."""
    p = argparse.ArgumentParser(prog="lamq6 serve", description="OpenAI- and Anthropic-compatible HTTP server for LookAtMyQuant-6.")
    add_serve_args(p)
    p.set_defaults(device=default_device)
    try:
        return serve(p.parse_args(argv))
    except (ValueError, PLETableResolutionError) as exc:
        p.error(str(exc))
