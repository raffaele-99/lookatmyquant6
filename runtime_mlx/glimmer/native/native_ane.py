"""Synchronous Glimmer STQ feed-forward dispatch across Metal and the Apple Neural Engine."""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlx.core as mx

from ...common.native_metal.loader import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    cache_dir as _cache_root,
    compile_objc_dylib,
    mx_ptr_view,
    native_metal_enabled,
)
from .native_decode import _capsule_tensor

_DIR = Path(__file__).resolve().parent
_U32, _U64 = ctypes.c_uint32, ctypes.c_uint64
_LOAD_ERRORS = (AttributeError, OSError, RuntimeError, subprocess.SubprocessError)
GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY = 1


class _HardwareInfo(ctypes.Structure):
    _fields_ = [
        ("available", _U32), ("has_ane", _U32), ("num_anes", _U32), ("num_ane_cores", _U32),
        ("arch_type", ctypes.c_char * 32), ("unavailable_reason", ctypes.c_char * 256),
    ]


class _Config(ctypes.Structure):
    _fields_ = [(name, _U32) for name in (
        "hidden_size", "inter_size", "ane_channels", "max_rows", "watchdog_ms", "fault_mode",
    )] + [("cache_dir", ctypes.c_char_p)]


class _Projection(ctypes.Structure):
    _fields_ = [(name, _U32) for name in (
        "rate", "k", "n", "din", "dout", "suh_is_f32", "svh_is_f32", "file_mask",
    )] + [("trellis", LamqPtrView), ("suh", LamqPtrView), ("svh", LamqPtrView)]


class _Activation(ctypes.Structure):
    _fields_ = [("view", LamqPtrView), ("metal", ctypes.c_void_p)]


class _Stats(ctypes.Structure):
    _fields_ = [
        *((name, _U64) for name in (
            "dispatches_served", "fallback_count", "watchdog_trips", "nonfinite_trips", "surface_bytes",
        )),
        *((name, ctypes.c_double) for name in (
            "last_total_ms", "last_unpack_ms", "last_gpu_ms", "last_ane_ms", "last_join_ms", "compile_ms", "load_ms",
        )),
        ("retired", _U32), ("ane_channels", _U32), ("gpu_channels", _U32), ("retire_reason", ctypes.c_char * 256),
    ]


class _PrefillArgs(ctypes.Structure):
    _fields_ = [
        *((name, _U32) for name in (
            "layer_idx", "count", "m", "hidden_size", "inter_size", "x_is_f16", "flags", "reserved",
        )),
        ("x_mtl_buf", ctypes.c_void_p), ("x_offset", _U64), ("y_mtl_buf", ctypes.c_void_p), ("y_offset", _U64),
        ("sync_event", ctypes.c_void_p), ("wait_value", _U64), ("signal_value", ctypes.POINTER(_U64)),
    ]


def _fields(record: ctypes.Structure) -> dict[str, Any]:
    result = {}
    for name, _ in record._fields_:
        value = getattr(record, name)
        if isinstance(value, bytes):
            value = value.decode(errors="replace")
        elif name in ("available", "has_ane", "retired"):
            value = bool(value)
        result[name] = value
    return result


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    path = compile_objc_dylib(
        "glimmer_ane", [_DIR / "glimmer_ane.mm", NATIVE_METAL_DIR / "lamq_metal_core.mm"],
        headers=[_DIR / "glimmer_ane.h", _DIR / "glimmer_prefill.h", NATIVE_METAL_DIR / "lamq_metal_core.h"],
        include_dirs=[_DIR, NATIVE_METAL_DIR], extra_flags=["-framework", "IOSurface"],
    )
    if path is None:
        raise RuntimeError("Glimmer native Metal support is unavailable")
    lib = ctypes.CDLL(str(path))
    vp, cp, ci = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
    mlp = [vp, ctypes.POINTER(_Projection), _Activation, _Activation, _U32, _U32, _U32]
    for name, result, args in (
        ("lamq_metal_create", vp, [cp]),
        ("lamq_metal_destroy", None, [vp]),
        ("lamq_metal_supports_metal4", ci, [vp]),
        ("lamq_metal_save_archive", ci, [vp]),
        ("glimmer_ane_probe_hardware", ci, [ctypes.POINTER(_HardwareInfo)]),
        ("glimmer_ane_create", vp, [vp, ctypes.POINTER(_Config), cp, ctypes.c_size_t]),
        ("glimmer_ane_destroy", None, [vp]),
        ("glimmer_ane_mlp_stq", ci, mlp),
        ("glimmer_ane_mlp_stq_gpu_only", ci, mlp),
        ("glimmer_ane_get_stats", ci, [vp, ctypes.POINTER(_Stats)]),
        ("glimmer_ane_scratch_bytes", _U64, [vp]),
        ("glimmer_ane_set_fault_mode", None, [vp, _U32, _U32]),
        ("glimmer_ane_reset_breaker", None, [vp]),
        ("glimmer_ane_suspend_residency", None, [vp]),
        ("glimmer_ane_prefill_hook", ci, [vp, vp, ctypes.POINTER(_PrefillArgs), vp]),
        ("glimmer_ane_prefill_hook_ptr", vp, []),
        ("glimmer_ane_prefill_qg_hook_ptr", vp, []),
        ("glimmer_ane_prefill_linear_hook_ptr", vp, []),
        ("glimmer_ane_set_prefill_proj_stride", None, [vp, _U32]),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def ane_prefill_mode(override: str | None = None) -> str:
    """An explicit mode takes precedence over LAMQ_GLIMMER_ANE_PREFILL."""
    mode = os.environ.get("LAMQ_GLIMMER_ANE_PREFILL", "auto") if override is None else override
    mode = mode.strip().lower() if isinstance(mode, str) else ""
    if mode not in ("auto", "on", "off"):
        raise ValueError("LAMQ_GLIMMER_ANE_PREFILL must be auto, on or off")
    return mode


def ane_hardware_info() -> dict[str, Any]:
    """Probe the framework without compiling a model or allocating IOSurfaces."""
    info = _HardwareInfo()
    try:
        if not native_metal_enabled():
            raise RuntimeError("Native Metal support is disabled or unavailable")
        if _library().glimmer_ane_probe_hardware(ctypes.byref(info)):
            raise RuntimeError("Apple Neural Engine probe failed")
        if info.available and not (mx.metal.is_available() and getattr(mx.metal, "is_nax_available", lambda: False)()):
            raise RuntimeError("Glimmer ANE prefill needs a Metal NAX GPU")
    except _LOAD_ERRORS as exc:
        return {**_fields(info), "available": False, "unavailable_reason": str(exc)}
    return _fields(info)


def _activation(arr: mx.array, capsules: list[Any]) -> _Activation:
    view = mx_ptr_view(arr)
    try:
        capsule = arr.__dlpack__(dl_device=(8, 0), copy=False)
        header = _capsule_tensor(capsule, b"dltensor").contents
        if header.device_type == 8:
            capsules.append(capsule)
            return _Activation(view, header.data)
    except (AttributeError, BufferError, RuntimeError, TypeError, ValueError):
        pass  # Older MLX versions need a fresh no-copy buffer around the pointer.
    return _Activation(view, None)


def _supported(lin: Any, k: int, n: int) -> bool:
    if getattr(lin, "mode", None) != "stq":
        return False
    try:
        return (
            lin.n in (32, 40, 48, 56, 64) and lin.in_features == k and lin.out_features == n
            and lin.trellis.dtype == mx.uint32 and lin.trellis.shape == (n // 32, k // 16, 2, lin.n // 2)
            and lin.suh.shape == (k,) and lin.svh.shape == (n,)
            and lin.suh.dtype in (mx.float16, mx.float32) and lin.svh.dtype in (mx.float16, mx.float32)
        )
    except (AttributeError, TypeError):
        return False


def _check_fault_mode(fault_mode: int, watchdog_ms: int) -> None:
    if not isinstance(fault_mode, int) or fault_mode not in (0, 1, 2, 3):
        raise ValueError("fault_mode must be 0, 1, 2 or 3")
    if not isinstance(watchdog_ms, int) or not 1 <= watchdog_ms <= 2000:
        raise ValueError("watchdog_ms must be between 1 and 2000")


class GlimmerAneFfnEngine:
    """Own one split model and one reusable set of IOSurfaces for all layers."""

    def __init__(
        self, *, hidden_size: int = 6656, inter_size: int = 19968, ane_channels: int = 11008,
        max_rows: int = 2048, watchdog_ms: int = 2000, fault_mode: int = 0,
        cache_dir: str | os.PathLike[str] | None = None, ane_prefill: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._ctx = self._ane = None
        self._owners: dict[int, mx.array] | None = None
        self.ane_prefill = ane_prefill_mode(ane_prefill)
        self.hidden_size, self.inter_size = hidden_size, inter_size
        self.ane_channels, self.max_rows = ane_channels, max_rows
        self.watchdog_ms = watchdog_ms
        self.unavailable_reason = ""
        for name, value, limit in (
            ("hidden_size", hidden_size, 7680), ("inter_size", inter_size, 32768), ("ane_channels", ane_channels, 16384),
        ):
            if not isinstance(value, int) or not 0 < value <= limit or value % 128:
                raise ValueError(f"{name} must be a positive multiple of 128 up to {limit}")
        if ane_channels >= inter_size:
            raise ValueError("ane_channels must leave at least 128 GPU channels")
        if not isinstance(max_rows, int) or max_rows not in (512, 1024, 2048):
            raise ValueError("max_rows must be 512, 1024 or 2048")
        _check_fault_mode(fault_mode, watchdog_ms)
        if self.ane_prefill == "off":
            self.unavailable_reason = "ANE prefill is off"
            return
        try:
            info = ane_hardware_info()
            if not info["available"]:
                raise RuntimeError(info["unavailable_reason"] or "Apple Neural Engine is unavailable")
            if mx.default_device() != mx.gpu:
                raise RuntimeError("Glimmer ANE prefill needs the MLX GPU device")
            directory = _cache_root() / "ane_cache" if cache_dir is None else Path(cache_dir).expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=True)
            self._lib = lib = _library()
            # The library name includes the digest of the embedded shader and all ABI headers.
            archive = directory / f"{Path(lib._name).stem}.metallib"
            self._ctx = lib.lamq_metal_create(os.fsencode(archive))
            if not self._ctx or not lib.lamq_metal_supports_metal4(self._ctx):
                raise RuntimeError("No Metal 4 command queue")
            self._config = _Config(
                hidden_size, inter_size, ane_channels, max_rows, watchdog_ms, fault_mode, os.fsencode(directory),
            )
            error = ctypes.create_string_buffer(16384)
            self._ane = lib.glimmer_ane_create(self._ctx, ctypes.byref(self._config), error, len(error))
            if not self._ane:
                raise RuntimeError(f"Glimmer ANE initialisation failed: {error.value.decode(errors='replace')}")
            lib.lamq_metal_save_archive(self._ctx)
        except _LOAD_ERRORS as exc:
            self.close()
            self.unavailable_reason = str(exc)
            if self.ane_prefill == "on":
                raise RuntimeError(self.unavailable_reason) from exc

    @property
    def available(self) -> bool:
        """A retired but open engine can still serve GPU-only submissions."""
        return bool(self._ane)

    @contextmanager
    def session(self) -> Iterator[None]:
        """Retain immutable weight owners until the native mappings have gone."""
        with self._lock:
            if not self._ane:
                raise RuntimeError(self.unavailable_reason or "Glimmer ANE engine is closed")
            if self._owners is not None:
                yield
                return
            self._owners = {}
            try:
                yield
            finally:
                self.suspend_residency()
                self._owners = None

    def suspend_residency(self) -> None:
        with self._lock:
            if self._ane:
                self._lib.glimmer_ane_suspend_residency(self._ane)
            if self._owners is not None:
                self._owners.clear()

    def close(self) -> None:
        """Detach external hooks before closing their context."""
        with self._lock:
            if self._ane:
                self.suspend_residency()
                self._lib.glimmer_ane_destroy(self._ane)
                self._ane = None
            if self._ctx:
                self._lib.lamq_metal_destroy(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        if getattr(self, "_ctx", None):
            self.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            stats = _Stats()
            if self._ane and self._lib.glimmer_ane_get_stats(self._ane, ctypes.byref(stats)):
                raise RuntimeError("Cannot read Glimmer ANE statistics")
            scratch = self._lib.glimmer_ane_scratch_bytes(self._ane) if self._ane else 0
            return {**_fields(stats), "scratch_bytes": scratch, "extra_bytes": stats.surface_bytes + scratch}

    def prefill_hook_ptr(self) -> int:
        with self._lock:
            return self._lib.glimmer_ane_prefill_hook_ptr() if self._ane else 0

    def prefill_qg_hook_ptr(self) -> int:
        with self._lock:
            return self._lib.glimmer_ane_prefill_qg_hook_ptr() if self._ane else 0

    def prefill_linear_hook_ptr(self) -> int:
        with self._lock:
            return self._lib.glimmer_ane_prefill_linear_hook_ptr() if self._ane else 0

    def ane_ctx_ptr(self) -> int:
        with self._lock:
            return self._ane or 0

    def set_prefill_proj_stride(self, stride: int) -> None:
        if not isinstance(stride, int) or stride not in (96, 112):
            raise ValueError("Projection stride must be 96 or 112 bytes")
        with self._lock:
            if self._ane:
                self._lib.glimmer_ane_set_prefill_proj_stride(self._ane, stride)

    def set_fault_mode(self, fault_mode: int, watchdog_ms: int | None = None) -> None:
        timeout = self.watchdog_ms if watchdog_ms is None else watchdog_ms
        _check_fault_mode(fault_mode, timeout)
        with self._lock:
            if self._ane:
                self._lib.glimmer_ane_set_fault_mode(self._ane, fault_mode, timeout)

    def reset_breaker(self) -> None:
        with self._lock:
            if self._ane:
                self._lib.glimmer_ane_reset_breaker(self._ane)

    def _eligible(self, linears: Sequence[Any], m: int) -> bool:
        h, i = self.hidden_size, self.inter_size
        return (
            self.available and 0 < m < 1 << 32 and native_metal_enabled() and mx.default_device() == mx.gpu
            and len(linears) == 3 and _supported(linears[0], h, i) and _supported(linears[1], h, i)
            and _supported(linears[2], i, h)
        )

    def can_dispatch(self, linears: Sequence[Any], m: int) -> bool:
        """Check the gate, up and down projections before routing work to the ANE."""
        with self._lock:
            return self._eligible(linears, m) and not self.stats()["retired"]

    def dispatch_mlp(self, linears: Sequence[Any], x: mx.array) -> mx.array | None:
        """Use native GPU recovery on ANE faults, including subsequent calls after retirement."""
        return self._dispatch(linears, x, gpu_only=False)

    def dispatch_mlp_gpu_only(self, linears: Sequence[Any], x: mx.array) -> mx.array | None:
        return self._dispatch(linears, x, gpu_only=True)

    def _dispatch(self, linears: Sequence[Any], x: mx.array, *, gpu_only: bool) -> mx.array | None:
        if not x.ndim or x.shape[-1] != self.hidden_size or x.dtype not in (mx.bfloat16, mx.float16):
            return None
        m = x.size // self.hidden_size
        with self._lock:
            if not self._eligible(linears, m):
                return None
            owners = self._owners
            tensors = [(lin.trellis, lin.suh, lin.svh) for lin in linears]
            pending = [t for group in tensors for t in group if owners is None or id(t) not in owners]
            x = mx.contiguous(x)
            y = mx.empty(x.shape, dtype=x.dtype)
            mx.eval(x, y, *pending)
            try:
                if not all(memoryview(t).c_contiguous for t in pending):
                    return None
            except BufferError:
                return None  # Leave strided weights on MLX. Never copy full projections.
            if owners is not None:
                owners.update((id(t), t) for t in pending)
            proj = (_Projection * 3)()
            for idx, (lin, group) in enumerate(zip(linears, tensors, strict=True)):
                _, suh, svh = group
                file_ptrs = getattr(lin, "_file_backed_ptrs", ())
                views = tuple(mx_ptr_view(t) for t in group)
                mask = sum(1 << j for j, view in enumerate(views) if view.ptr in file_ptrs)
                proj[idx] = _Projection(
                    lin.n, suh.size, svh.size, lin.in_features, lin.out_features,
                    suh.dtype == mx.float32, svh.dtype == mx.float32, mask, *views,
                )

            # Retain both kDLMetal exports until the synchronous join or recovery finishes.
            capsules = []
            bx, by = _activation(x, capsules), _activation(y, capsules)
            fn = self._lib.glimmer_ane_mlp_stq_gpu_only if gpu_only else self._lib.glimmer_ane_mlp_stq
            rc = fn(self._ane, proj, bx, by, m, x.dtype == mx.float16, owners is not None)
            if rc:
                raise RuntimeError(f"Glimmer STQ FFN dispatch failed (rc={rc})")
            return y


_ENGINE_LOCK = threading.RLock()
_ENGINE: GlimmerAneFfnEngine | None = None
_ENGINE_OPTIONS: dict[str, Any] = {}


_DEFAULT_ENGINE_OPTIONS: dict[str, Any] = {
    "hidden_size": 6656,
    "inter_size": 19968,
    "ane_channels": 11008,
    "max_rows": 2048,
    "watchdog_ms": 2000,
    "fault_mode": 0,
    "cache_dir": None,
}


def get_glimmer_ane_ffn_engine(
    *, ane_prefill: str | None = None, **options: Any,
) -> GlimmerAneFfnEngine | None:
    """Share the active configuration. Off mode does not compile or probe the framework."""
    global _ENGINE, _ENGINE_OPTIONS
    mode = ane_prefill_mode(ane_prefill)
    if mode == "off" or (mode == "auto" and (not native_metal_enabled() or mx.default_device() != mx.gpu)):
        return None
    canonical = {**_DEFAULT_ENGINE_OPTIONS, **options}
    with _ENGINE_LOCK:
        if _ENGINE is not None and canonical == _ENGINE_OPTIONS:
            if _ENGINE.available:
                return _ENGINE
            # Avoid retrying a failed framework load or model compilation on every layer.
            if mode == "auto" and _ENGINE.unavailable_reason:
                return None
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None
        _ENGINE = GlimmerAneFfnEngine(ane_prefill=mode, **options)
        _ENGINE_OPTIONS = canonical
        return _ENGINE if _ENGINE.available else None


def release_glimmer_ane_ffn_engine() -> None:
    """Close the shared ANE FFN engine and release its IOSurfaces cleanly."""
    global _ENGINE, _ENGINE_OPTIONS
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            try:
                _ENGINE.close()
            finally:
                _ENGINE = None
                _ENGINE_OPTIONS = {}
