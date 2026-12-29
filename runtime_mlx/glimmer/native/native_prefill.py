"""Synchronous, slabbed INT8 NAX projections for Glimmer prefill."""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import threading
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlx.core as mx

from ...common.native_metal.loader import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    cache_dir,
    compile_objc_dylib,
    mx_ptr_view,
    native_metal_enabled,
)
from ...common.weight_codecs import ZP16Scales

_DIR = Path(__file__).resolve().parent
_RATES = (32, 40, 48, 56, 64)
_FLOAT16 = (mx.bfloat16, mx.float16)
_DIAGONALS = (mx.float16, mx.float32)
_ENGINE_LOCK = threading.RLock()
_ENGINE: GlimmerInt8PrefillEngine | None = None
_UNAVAILABLE = False


class _Config(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "kind", "m", "k", "n", "din", "dout", "x_is_f16", "scales_is_f16",
        "suh_is_f32", "svh_is_f32", "file_mask",
    )]


def int8_prefill_enabled() -> bool:
    """Allow auto or explicit opt-in only on a machine with Metal neural accelerators."""
    setting = os.environ.get("LAMQ_GLIMMER_INT8_PREFILL", "auto").strip().lower()
    if setting not in ("auto", "1") or not native_metal_enabled() or _UNAVAILABLE:
        return False
    return bool(
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and getattr(mx.metal, "is_nax_available", lambda: False)()
    )


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    root = Path(mx.__file__).resolve().parent
    inc = root / "include"
    device = inc / "mlx/backend/metal/device.h"
    sources = [_DIR / "glimmer_prefill.mm", NATIVE_METAL_DIR / "lamq_metal_core.mm"]
    headers = [_DIR / "glimmer_prefill.h", NATIVE_METAL_DIR / "lamq_metal_core.h"]
    includes = [_DIR, NATIVE_METAL_DIR]
    lib = None
    if device.is_file() and (inc / "metal_cpp").is_dir():
        # The extension API exposes MLX's MTLCommandQueue, not an MTL4CommandQueue.
        # The default stream must still finish before the native queue reads X.
        try:
            path = compile_objc_dylib(
                "glimmer_prefill", sources,
                headers=[*headers, device, inc / "mlx/version.h", inc / "mlx/stream.h"],
                include_dirs=[*includes, inc, inc / "metal_cpp"],
                extra_flags=["-DGLIMMER_MLX_QUEUE", "-DNDEBUG", f"-L{root / 'lib'}", "-lmlx"],
            )
            if path:
                lib = ctypes.CDLL(str(path))
        except (OSError, RuntimeError):
            pass  # Optional queue introspection is not part of the synchronisation contract.
    if lib is None:
        path = compile_objc_dylib("glimmer_prefill", sources, headers=headers, include_dirs=includes)
        if not path:
            raise RuntimeError("Glimmer Metal prefill is unavailable")
        lib = ctypes.CDLL(str(path))

    vp, cp, ci = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
    for name, result, args in (
        ("lamq_metal_create", vp, [cp]),
        ("lamq_metal_destroy", None, [vp]),
        ("lamq_metal_compile_source", ci, [vp, cp, cp, cp, ctypes.c_size_t]),
        ("lamq_metal_supports_metal4", ci, [vp]),
        ("lamq_metal_save_archive", ci, [vp]),
        ("lamq_metal_last_gpu_ms", ctypes.c_double, [vp]),
        ("lamq_metal_scratch_bytes", ctypes.c_uint64, [vp]),
        ("glimmer_prefill_linear", ci, [vp, ctypes.POINTER(_Config), *([LamqPtrView] * 5)]),
        ("glimmer_prefill_suspend_residency", None, [vp]),
        ("glimmer_prefill_flush_file_residency", None, [vp]),
        ("glimmer_prefill_mlx_command_queue", vp, []),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def glimmer_prefill_mlx_command_queue() -> int | None:
    """Return the active MLX queue address when the installed wheel exposes it."""
    return _library().glimmer_prefill_mlx_command_queue() if int8_prefill_enabled() else None


def _supported(kind: int, w: mx.array, a: mx.array, b: mx.array, din: int, dout: int) -> bool:
    if w.dtype != mx.uint32 or not (0 < din <= 131072 and 0 < dout <= 1 << 24):
        return False
    if kind in _RATES:
        return (
            w.ndim == 4 and w.shape[2:] == (2, kind // 2)
            and a.shape == (w.shape[1] * 16,) and b.shape == (w.shape[0] * 32,)
            and a.dtype in _DIAGONALS and b.dtype in _DIAGONALS
            and not (a.size % 128 or b.size % 128)
            and din <= a.size <= 131072 and dout <= b.size <= 1 << 24
        )
    bits = 4 if kind == 16 else kind
    if bits not in (4, 5, 6) or din % 64 or w.shape != (dout, din * bits // 32):
        return False
    if a.shape != (dout, din // 64):
        return False
    if kind == 16:
        return a.dtype == mx.uint16 and b.dtype == mx.uint32 and b.shape == (256,)
    return a.dtype in _FLOAT16 and b.dtype == a.dtype and b.shape == a.shape


def _operands(lin: Any) -> tuple[int, mx.array, mx.array, mx.array] | None:
    mode = getattr(lin, "mode", None)
    if mode == "stq":
        return lin.n, lin.trellis, lin.suh, lin.svh
    if getattr(lin, "group_size", None) == 64:
        if mode == "affine" and lin.bits in (4, 5, 6):
            return lin.bits, lin.weight, lin.scales, lin.biases
        if mode == "zp16":
            return 16, lin.weight, lin.zp.packed_sb, lin.zp.zp_lut
    return None


class GlimmerInt8PrefillEngine:
    """Serialise native submissions and release all MLX pointer bindings after completion."""

    def __init__(self, *, min_m: int = 64) -> None:
        self.min_m = max(1, int(min_m))
        self._lock = threading.RLock()
        self._ctx = None
        if not int8_prefill_enabled():
            raise RuntimeError("Glimmer INT8 prefill needs an enabled Metal 4 NAX GPU")
        self._lib = lib = _library()
        src = (_DIR / "glimmer_prefill_int8.metal").read_bytes()
        key = hashlib.sha256(src).hexdigest()[:16]
        archive = cache_dir() / f"glimmer_prefill_int8_{key}.metallib"
        self._ctx = lib.lamq_metal_create(os.fsencode(archive))
        if not self._ctx or not lib.lamq_metal_supports_metal4(self._ctx):
            self.close()
            raise RuntimeError("No Metal 4 command queue")
        err = ctypes.create_string_buffer(16384)
        rc = lib.lamq_metal_compile_source(self._ctx, b"glimmer_prefill", src, err, len(err))
        if rc:
            self.close()
            raise RuntimeError(f"INT8 prefill shader compilation failed ({rc}): {err.value.decode(errors='replace')}")
        lib.lamq_metal_save_archive(self._ctx)

    @property
    def last_gpu_ms(self) -> float:
        """Elapsed time from native queue commit to the completion event."""
        with self._lock:
            return self._lib.lamq_metal_last_gpu_ms(self._ctx) if self._ctx else 0.0

    @property
    def scratch_bytes(self) -> int:
        with self._lock:
            return self._lib.lamq_metal_scratch_bytes(self._ctx) if self._ctx else 0

    def suspend_residency(self) -> None:
        with self._lock:
            if self._ctx:
                self._lib.glimmer_prefill_suspend_residency(self._ctx)

    def flush_file_residency(self) -> None:
        with self._lock:
            if self._ctx:
                self._lib.glimmer_prefill_flush_file_residency(self._ctx)

    def close(self) -> None:
        with self._lock:
            if self._ctx:
                self._lib.lamq_metal_destroy(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        self.close()

    def can_dispatch(self, lin: Any, M: int) -> bool:
        if not self._ctx or M < self.min_m or not int8_prefill_enabled():
            return False
        try:
            args = _operands(lin)
            return args is not None and _supported(*args, lin.in_features, lin.out_features)
        except (AttributeError, TypeError):
            return False

    def dispatch_linear(self, lin: Any, x: mx.array) -> mx.array | None:
        """Return None for the caller's MLX path if any operand is unsuitable."""
        if not x.ndim or x.dtype not in _FLOAT16 or not self.can_dispatch(lin, math.prod(x.shape[:-1])):
            return None
        args = _operands(lin)
        if args is None or x.shape[-1] != lin.in_features:
            return None
        try:
            return self._run(x, *args, lin.out_features, getattr(lin, "_file_backed_ptrs", ()))
        except BufferError:
            return None  # Non-contiguous weights stay on MLX. Never make dense weight copies.

    def _run(
        self, x: mx.array, kind: int, w: mx.array, a: mx.array, b: mx.array,
        dout: int, file_ptrs: Any = (),
    ) -> mx.array:
        din, m = x.shape[-1], math.prod(x.shape[:-1])
        if not (0 < m < 1 << 32 and x.dtype in _FLOAT16 and _supported(kind, w, a, b, din, dout)):
            raise ValueError("Unsupported Glimmer INT8 prefill shape, rate or dtype")
        k, n = (a.size, b.size) if kind in _RATES else (din, dout)
        with self._lock:
            if not self._ctx:
                raise RuntimeError("Glimmer INT8 prefill engine is closed")
            x = mx.contiguous(x)
            y = mx.empty((*x.shape[:-1], dout), dtype=x.dtype)
            # Keep all five arrays alive across the GIL-releasing native call.
            mx.eval(x, w, a, b, y)
            if not all(memoryview(t).c_contiguous for t in (w, a, b)):
                raise BufferError("Prefill weights must be row contiguous")
            operands = tuple(mx_ptr_view(t) for t in (w, a, b))
            mask = sum(1 << i for i, v in enumerate(operands) if v.ptr in file_ptrs)
            cfg = _Config(kind, m, k, n, din, dout, x.dtype == mx.float16, a.dtype == mx.float16,
                          a.dtype == mx.float32, b.dtype == mx.float32, mask)
            rc = self._lib.glimmer_prefill_linear(
                self._ctx, ctypes.byref(cfg), mx_ptr_view(x), *operands, mx_ptr_view(y),
            )
            if rc:
                raise RuntimeError(f"glimmer_prefill_linear failed (rc={rc})")
            return y

    def linear_stq(
        self, x: mx.array, trellis: mx.array, suh: mx.array, svh: mx.array,
        n: int | None = None, *, din: int | None = None, dout: int | None = None,
    ) -> mx.array:
        if din is not None and din != x.shape[-1]:
            raise ValueError("STQ din does not match X")
        rate = trellis.shape[-1] * 2 if n is None else n
        if rate not in _RATES:
            raise ValueError(f"Invalid STQ PAIR1 rate {rate}")
        return self._run(x, rate, trellis, suh, svh, svh.size if dout is None else dout)

    def linear_q4_g64(self, x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return self._run(x, 4, weight, scales, biases, weight.shape[0])

    def linear_q5_g64(self, x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return self._run(x, 5, weight, scales, biases, weight.shape[0])

    def linear_q6_g64(self, x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return self._run(x, 6, weight, scales, biases, weight.shape[0])

    def linear_zp16(
        self, x: mx.array, weight: mx.array, zp: ZP16Scales | mx.array, zp_lut: mx.array | None = None,
    ) -> mx.array:
        if isinstance(zp, ZP16Scales):
            zp, zp_lut = zp.packed_sb, zp.zp_lut
        if zp_lut is None:
            raise ValueError("Missing ZP16 lookup table")
        return self._run(x, 16, weight, zp, zp_lut, weight.shape[0])


def get_glimmer_int8_prefill_engine() -> GlimmerInt8PrefillEngine | None:
    """Build at first eligible projection. Recreate a closed engine on demand."""
    global _ENGINE, _UNAVAILABLE
    if not int8_prefill_enabled():
        return None
    with _ENGINE_LOCK:
        if _ENGINE is None or not _ENGINE._ctx:
            try:
                _ENGINE = GlimmerInt8PrefillEngine()
            except (OSError, RuntimeError, AttributeError) as exc:
                _UNAVAILABLE = True
                warnings.warn(f"Falling back to MLX prefill: {exc}", RuntimeWarning, stacklevel=2)
                return None
        return _ENGINE
