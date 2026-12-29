"""Metal 4 Glimmer prefill with session-resident weights and one wait per decoder chunk."""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import threading
import warnings
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx

from ...common.native_metal.loader import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    cache_dir,
    compile_objc_dylib,
    mx_ptr_view,
    native_metal_enabled,
)
from ...common.weight_codecs import BF12Matrix, ZP16Scales
from .native_decode import GlimmerNativeDecodeEngine, _capsule_tensor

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
        "suh_is_f32", "svh_is_f32", "file_mask", "e_base",
    )]


class _Projection(ctypes.Structure):
    _fields_ = [("cfg", _Config), ("weights", LamqPtrView), ("first", LamqPtrView),
                ("second", LamqPtrView), ("third", LamqPtrView)]


class _Activation(ctypes.Structure):
    _fields_ = [("view", LamqPtrView), ("metal", ctypes.c_void_p)]


class _LayerDesc(ctypes.Structure):
    _fields_ = [
        ("proj", _Projection * 8), ("norm", LamqPtrView * 4), ("inv_freq", LamqPtrView),
        ("mlp_count", ctypes.c_uint32), ("sliding", ctypes.c_uint32), ("norm_f32_mask", ctypes.c_uint32),
    ]


class _CacheDesc(ctypes.Structure):
    _fields_ = [("kv", _Activation * 6), ("tap", _Activation)]


class _ForwardArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "num_layers", "m", "hidden", "n_kv", "start_pos", "capacity", "window", "bits", "is_f16",
        "last_layer_kv_only", "last_token_only", "global_sparse_k",
    )] + [
        ("eps", ctypes.c_float), ("post_eps", ctypes.c_float), ("qk_scale", ctypes.c_float),
        ("input", _Activation), ("output", _Activation),
        ("layers", ctypes.POINTER(_LayerDesc)), ("caches", ctypes.POINTER(_CacheDesc)),
    ]


class _FlashConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "q_len", "kv_len", "n_heads", "n_kv", "start_pos", "causal", "window_size", "ring_size",
        "gated", "sparse_block_size", "sparse_num_blocks", "kv_stride",
    )] + [("scale", ctypes.c_float), ("q_token_major", ctypes.c_uint32), ("staged_len", ctypes.c_uint32)]


def _activation(arr: mx.array, capsules: list[Any], *, stride: int = 0) -> _Activation:
    if stride and stride != arr.shape[2]:
        # A prefix slice of a preallocated cache retains the original distance between heads.
        view = mx_ptr_view(arr[:, :1])
        view.nbytes += (arr.shape[1] - 1) * stride * arr.shape[-1] * arr.itemsize
    else:
        view = mx_ptr_view(arr)
    try:
        capsule = arr.__dlpack__(dl_device=(8, 0), copy=False)
        header = _capsule_tensor(capsule, b"dltensor").contents
        if header.device_type == 8:
            capsules.append(capsule)
            return _Activation(view, header.data)
    except (AttributeError, BufferError, RuntimeError, TypeError, ValueError):
        pass
    return _Activation(view, None)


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
    projection = [vp, ctypes.POINTER(_Projection), _Activation, ctypes.POINTER(_Activation), ctypes.c_uint32]
    for name, result, args in (
        ("lamq_metal_create", vp, [cp]),
        ("lamq_metal_destroy", None, [vp]),
        ("glimmer_prefill_compile_source", ci, [vp, cp, cp, cp, ctypes.c_size_t]),
        ("glimmer_prefill_set_ane_ffn_fn", None, [vp, vp, vp]),
        ("glimmer_prefill_set_ane_qg_fn", None, [vp, vp, vp]),
        ("glimmer_prefill_set_ane_linear_fn", None, [vp, vp, vp]),
        ("lamq_metal_supports_metal4", ci, [vp]),
        ("lamq_metal_save_archive", ci, [vp]),
        ("lamq_metal_last_gpu_ms", ctypes.c_double, [vp]),
        ("lamq_metal_scratch_bytes", ctypes.c_uint64, [vp]),
        ("glimmer_prefill_linear", ci, projection),
        ("glimmer_prefill_multi_linear", ci, [*projection, ctypes.c_uint32]),
        ("glimmer_prefill_mlp", ci, [*projection, ctypes.c_uint32]),
        ("glimmer_prefill_forward", ci, [vp, ctypes.POINTER(_ForwardArgs)]),
        ("glimmer_prefill_flash_attention", ci, [
            vp, ctypes.POINTER(_FlashConfig), ctypes.POINTER(_Activation),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]),
        ("glimmer_prefill_suspend_residency", None, [vp]),
        ("glimmer_prefill_flush_file_residency", None, [vp]),
        ("glimmer_prefill_share_weights", None, [vp, vp, ctypes.POINTER(_LayerDesc), ctypes.c_uint32]),
        ("glimmer_prefill_mlx_command_queue", vp, []),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def glimmer_prefill_mlx_command_queue() -> int | None:
    """Return the active MLX queue address when the installed wheel exposes it."""
    return _library().glimmer_prefill_mlx_command_queue() if int8_prefill_enabled() else None


class _Operands(NamedTuple):
    kind: int
    weight: mx.array
    first: mx.array
    second: mx.array
    third: mx.array | None = None
    e_base: int = 0

    @classmethod
    def bf12(cls, mat: BF12Matrix) -> _Operands:
        return cls(12, mat.sm, mat.c4, mat.esc, mat.row_ptr, mat.e_base)

    @property
    def arrays(self) -> tuple[mx.array, ...]:
        arrays = (self.weight, self.first, self.second)
        return arrays if self.third is None else (*arrays, self.third)


def _supported(args: _Operands, din: int, dout: int) -> bool:
    kind, w, a, b, d, e_base = args
    if w.dtype != mx.uint32 or not (0 < din <= 131072 and 0 < dout <= 1 << 20):
        return False
    if kind == 12:
        return (
            din < 65536 and din % 8 == 0 and 0 <= e_base <= 241
            and w.shape == (dout, din // 4) and a.shape == (dout, din // 8)
            and d is not None and d.shape == (dout + 1,)
            and b.ndim == 1 and 0 < b.size < 1 << 32
            and a.dtype == b.dtype == d.dtype == mx.uint32
        )
    if kind in _RATES:
        return (
            w.ndim == 4 and w.shape[2:] == (2, kind // 2)
            and a.shape == (w.shape[1] * 16,) and b.shape == (w.shape[0] * 32,)
            and a.dtype in _DIAGONALS and b.dtype in _DIAGONALS
            and not (a.size % 128 or b.size % 128)
            and din <= a.size <= 131072 and dout <= b.size <= 1 << 20
        )
    bits = 4 if kind == 16 else kind
    if bits not in (4, 5, 6) or din % 64 or w.shape != (dout, din * bits // 32):
        return False
    if a.shape != (dout, din // 64):
        return False
    if kind == 16:
        return a.dtype == mx.uint16 and b.dtype == mx.uint32 and b.shape == (256,)
    return a.dtype in _FLOAT16 and b.dtype == a.dtype and b.shape == a.shape


def _operands(lin: Any) -> _Operands | None:
    mode = getattr(lin, "mode", None)
    if mode == "stq":
        return _Operands(lin.n, lin.trellis, lin.suh, lin.svh)
    if mode == "bf12":
        return _Operands.bf12(lin.bf12)
    if getattr(lin, "group_size", None) == 64:
        if mode == "affine" and lin.bits in (4, 5, 6):
            return _Operands(lin.bits, lin.weight, lin.scales, lin.biases)
        if mode == "zp16":
            return _Operands(16, lin.weight, lin.zp.packed_sb, lin.zp.zp_lut)
    return None


def _kv_stride(a: mx.array) -> int:
    """Accept dense rows and prefix views of head-major caches without copying KV."""
    view = memoryview(a)
    if view.c_contiguous:
        return a.shape[2]
    row = a.shape[-1] * a.itemsize
    if view.strides[2:] != (row, a.itemsize) or view.strides[1] % row:
        return 0
    stride = view.strides[1] // row
    return stride if stride >= a.shape[2] else 0


def _projection(
    operands: _Operands, din: int, dout: int, file_ptrs: Collection[int], m: int, dtype: mx.Dtype,
) -> _Projection:
    kind, a, b = operands.kind, operands.first, operands.second
    k, n = (a.size, b.size) if kind in _RATES else (din, dout)
    views = tuple(mx_ptr_view(t) for t in operands.arrays)
    mask = sum(1 << j for j, v in enumerate(views) if v.ptr in file_ptrs)
    cfg = _Config(kind, m, k, n, din, dout, dtype == mx.float16, a.dtype == mx.float16,
                  a.dtype == mx.float32, b.dtype == mx.float32, mask, operands.e_base)
    return _Projection(cfg, *views)


def _layer_descriptors(model: Any, dtype: mx.Dtype, owners: dict[int, mx.array]):
    """Pin immutable weights and RoPE tables once. The encoder supplies each projection's row count."""
    cfg = model.config
    desc = (_LayerDesc * len(model.layers))()
    frequencies: dict[float, mx.array] = {}
    pending = []
    for layer, d in zip(model.layers, desc):
        attn, mlp = layer.self_attn, layer.mlp
        if attn.qkvg_proj is not None:
            return None
        linears = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj)
        ffn = ((mlp.gate_up_proj, mlp.down_proj) if mlp.gate_up_proj is not None
               else (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        d.mlp_count, d.sliding = len(ffn), attn.is_sliding
        specs = []
        for i, lin in enumerate((*linears, *ffn)):
            args = _operands(lin)
            if (args is None or not _supported(args, lin.in_features, lin.out_features)
                    or (i >= 5 and args.kind == 12)):
                return None
            owners.update((id(t), t) for t in args.arrays)
            specs.append((args, lin.in_features, lin.out_features, getattr(lin, "_file_backed_ptrs", ())))
        norms = (layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
                 layer.pre_feedforward_layernorm.weight, layer.post_feedforward_layernorm.weight)
        for i, w in enumerate(norms):
            if w.dtype not in (dtype, mx.float32) or w.shape != (cfg.hidden_size,):
                return None
            d.norm_f32_mask |= int(w.dtype == mx.float32) << i
            owners[id(w)] = w
        if attn.use_rope and attn.rope_theta not in frequencies:
            freq = mx.array([attn.rope_theta ** (-i / 64) for i in range(64)], dtype=mx.float32)
            frequencies[attn.rope_theta] = freq
            owners[id(freq)] = freq
        pending.append((specs, norms, frequencies.get(attn.rope_theta)))
    mx.eval(*owners.values())
    if not all(memoryview(t).c_contiguous for t in owners.values()):
        return None
    for d, (specs, norms, freq) in zip(desc, pending):
        for i, spec in enumerate(specs):
            d.proj[i] = _projection(*spec, 1, dtype)
        for i, w in enumerate(norms):
            d.norm[i] = mx_ptr_view(w)
        d.inv_freq = mx_ptr_view(freq)
    return desc


class GlimmerInt8PrefillEngine:
    """Serialise native submissions and retain weight owners only during prefill."""

    def __init__(self, *, min_m: int = 64) -> None:
        self.min_m = max(1, int(min_m))
        self._lock = threading.RLock()
        self._ctx = None
        self._owners: dict[int, mx.array] | None = None
        self._layers: dict[tuple[int, str], tuple[Any, mx.Dtype, Any]] = {}
        self._ane_engine: Any = None
        self._ane_attached_ptr: int = 0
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
        rc = lib.glimmer_prefill_compile_source(self._ctx, b"glimmer_prefill", src, err, len(err))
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

    @contextmanager
    def session(self) -> Iterator[None]:
        """Keep immutable weight mappings alive across synchronous submissions."""
        with self._lock:
            if not self._ctx:
                raise RuntimeError("Glimmer INT8 prefill engine is closed")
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
            if self._ctx:
                self._lib.glimmer_prefill_suspend_residency(self._ctx)
            if self._ane_engine is not None:
                try:
                    self._ane_engine.suspend_residency()
                except Exception:
                    pass
            if self._owners is not None:
                self._owners.clear()
            self._layers.clear()

    def detach_ane_hook(self) -> None:
        """Unregister any attached ANE FFN and attention callbacks before tearing down the ANE context."""
        with self._lock:
            if self._ctx and self._ane_attached_ptr:
                self._lib.glimmer_prefill_set_ane_ffn_fn(self._ctx, None, None)
                self._lib.glimmer_prefill_set_ane_qg_fn(self._ctx, None, None)
                self._lib.glimmer_prefill_set_ane_linear_fn(self._ctx, None, None)
            self._ane_attached_ptr = 0
            self._ane_engine = None

    def _sync_ane_hook(
        self,
        ane_prefill: str | None,
        hidden_size: int,
        inter_size: int,
        m: int,
        has_stq_ffn: bool,
    ) -> None:
        """Lazily attach or detach the private ANE FFN and attention hooks according to policy and shape."""
        from .native_ane import ane_prefill_mode, get_glimmer_ane_ffn_engine

        mode = ane_prefill_mode(ane_prefill)
        if mode == "off" or not has_stq_ffn or hidden_size != 6656 or inter_size != 19968:
            if self._ane_attached_ptr:
                self.detach_ane_hook()
            return
        if mode == "auto" and m < 385:
            if self._ane_attached_ptr:
                self.detach_ane_hook()
            return
        ane = get_glimmer_ane_ffn_engine(
            ane_prefill=mode,
            hidden_size=hidden_size,
            inter_size=inter_size,
        )
        if ane is not None and ane.available:
            ctx_ptr = ane.ane_ctx_ptr()
            if ctx_ptr != self._ane_attached_ptr:
                self._lib.glimmer_prefill_set_ane_ffn_fn(
                    self._ctx,
                    ctypes.c_void_p(ane.prefill_hook_ptr()),
                    ctypes.c_void_p(ctx_ptr),
                )
                self._lib.glimmer_prefill_set_ane_qg_fn(
                    self._ctx,
                    ctypes.c_void_p(ane.prefill_qg_hook_ptr()),
                    ctypes.c_void_p(ctx_ptr),
                )
                self._lib.glimmer_prefill_set_ane_linear_fn(
                    self._ctx,
                    ctypes.c_void_p(ane.prefill_linear_hook_ptr()),
                    ctypes.c_void_p(ctx_ptr),
                )
                self._ane_attached_ptr = ctx_ptr
                self._ane_engine = ane
        elif self._ane_attached_ptr:
            self.detach_ane_hook()

    def flush_file_residency(self) -> None:
        with self._lock:
            if self._ctx:
                self._lib.glimmer_prefill_flush_file_residency(self._ctx)

    def close(self) -> None:
        with self._lock:
            if self._ctx:
                self.suspend_residency()
                self.detach_ane_hook()
                self._lib.glimmer_prefill_set_ane_ffn_fn(self._ctx, None, None)
                self._lib.glimmer_prefill_set_ane_qg_fn(self._ctx, None, None)
                self._lib.glimmer_prefill_set_ane_linear_fn(self._ctx, None, None)
                self._lib.lamq_metal_destroy(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        self.close()

    def can_dispatch(self, lin: Any, M: int) -> bool:
        if not self._ctx or not self.min_m <= M < 1 << 32 or not int8_prefill_enabled():
            return False
        try:
            args = _operands(lin)
            return args is not None and _supported(args, lin.in_features, lin.out_features)
        except (AttributeError, TypeError):
            return False

    def dispatch_linear(self, lin: Any, x: mx.array) -> mx.array | None:
        outputs = self._dispatch((lin,), x, mlp=False)
        return outputs[0] if outputs else None

    def dispatch_multi_linear(self, linears: tuple[Any, ...], x: mx.array) -> tuple[mx.array, ...] | None:
        """Project a shared input into up to four independent outputs."""
        if not 1 <= len(linears) <= 4:
            return None
        return self._dispatch(linears, x, mlp=False)

    def dispatch_mlp(self, linears: tuple[Any, ...], x: mx.array) -> mx.array | None:
        """Accept gate/up/down or packed gate-up/down in projection order."""
        if len(linears) not in (2, 3):
            return None
        outputs = self._dispatch(linears, x, mlp=True)
        return outputs[0] if outputs else None

    def _dispatch(self, linears: tuple[Any, ...], x: mx.array, *, mlp: bool) -> tuple[mx.array, ...] | None:
        if not x.ndim or x.dtype not in _FLOAT16:
            return None
        m = math.prod(x.shape[:-1])
        if not all(self.can_dispatch(lin, m) for lin in linears):
            return None
        if mlp:
            down = linears[-1]
            if down.out_features != x.shape[-1] or any(
                lin.out_features != (2 if len(linears) == 2 else 1) * down.in_features for lin in linears[:-1]
            ):
                return None
        if any(lin.in_features != x.shape[-1] for lin in (linears[:-1] if mlp else linears)):
            return None
        specs = []
        for lin in linears:
            args = _operands(lin)
            if args is None or (mlp and args.kind == 12):
                return None
            specs.append((args, lin.in_features, lin.out_features, getattr(lin, "_file_backed_ptrs", ())))
        try:
            return self._submit(x, specs, mlp=mlp)
        except BufferError:
            return None  # Non-contiguous weights stay on MLX. Never make dense weight copies.

    def _submit(self, x: mx.array, specs: list[tuple], *, mlp: bool) -> tuple[mx.array, ...]:
        m = math.prod(x.shape[:-1])
        with self._lock:
            if not self._ctx:
                raise RuntimeError("Glimmer INT8 prefill engine is closed")
            x = mx.contiguous(x)
            outputs = tuple(mx.empty((*x.shape[:-1], s[2]), dtype=x.dtype) for s in (specs[-1:] if mlp else specs))
            owners = self._owners
            pending = [t for spec in specs for t in spec[0].arrays if owners is None or id(t) not in owners]
            mx.eval(x, *outputs, *pending)
            if not all(memoryview(t).c_contiguous for t in pending):
                raise BufferError("Prefill weights must be row contiguous")
            if owners is not None:
                owners.update((id(t), t) for t in pending)
            projections = (_Projection * len(specs))()
            for i, spec in enumerate(specs):
                projections[i] = _projection(*spec, m, x.dtype)

            # Keep both the MLX arrays and their kDLMetal exports through the native wait.
            capsules = []
            bx = _activation(x, capsules)
            by = (_Activation * len(outputs))(*(_activation(y, capsules) for y in outputs))
            args = (self._ctx, projections, bx, by, owners is not None)
            if mlp:
                rc = self._lib.glimmer_prefill_mlp(*args, len(specs))
            elif len(specs) > 1:
                rc = self._lib.glimmer_prefill_multi_linear(*args, len(specs))
            else:
                rc = self._lib.glimmer_prefill_linear(*args)
            if rc:
                raise RuntimeError(f"Glimmer prefill projection failed (rc={rc})")
            return outputs

    def dispatch_prefill_layers(
        self, model: Any, h: mx.array, cache: Any, *, start_pos: int = 0,
        capture_layers: Collection[int] | None = None, compute_logits: str = "all",
        global_sparse_k: int = 0, ane_prefill: str | None = None,
    ) -> tuple[mx.array, dict[int, mx.array]] | None:
        """Run a whole decoder chunk with one queue wait. Decline unsupported inputs before writing KV."""
        cfg = model.config
        if (not self._ctx or not int8_prefill_enabled() or h.ndim != 3 or h.dtype not in _FLOAT16
                or h.shape[0] != 1 or h.shape[2] != cfg.hidden_size or not self.min_m <= h.shape[1] <= 2048
                or cfg.head_dim != 128 or cfg.num_attention_heads != 16 * cfg.num_key_value_heads
                or cfg.num_key_value_heads not in (1, 2) or cache.batch_size != 1
                or not model.layers or cfg.hidden_size % 128 or cfg.hidden_size > 8192
                or cache.kv_mode not in ("bf16", "q4_0", "q8_0") or cache._pending_backup is not None
                or not 0 <= start_pos <= cache.global_cap - h.shape[1] or cache.global_cap >= 1 << 31
                or cache.global_group_size != 32 or compute_logits not in ("all", "last", "none")
                or not 0 <= global_sparse_k < 1 << 31):
            return None

        with self.session():
            assert self._owners is not None
            key = (id(model), cache.kv_mode)
            entry = self._layers.get(key)
            if entry is None or entry[1] != h.dtype:
                owners = {}
                layers = _layer_descriptors(model, h.dtype, owners)
                if layers is None:
                    return None
                self._owners.update(owners)
                # Only borrow the native context built against this package's Metal core.
                # The session owns the arrays until release_bindings drops the shared buffers.
                decoder = getattr(model, "native_engine", None)
                if isinstance(decoder, GlimmerNativeDecodeEngine) and decoder._model_ref is model:
                    self._lib.glimmer_prefill_share_weights(self._ctx, decoder.metal_ctx_ptr, layers, len(layers))
                self._layers[key] = (model, h.dtype, layers)
            else:
                layers = entry[2]

            has_stq_ffn = any(
                d.mlp_count == 3 and all(d.proj[j].cfg.kind in _RATES for j in (5, 6, 7))
                for d in layers
            )
            self._sync_ane_hook(ane_prefill, cfg.hidden_size, cfg.intermediate_size, h.shape[1], has_stq_ffn)

            h = mx.contiguous(h)
            n = len(layers)
            output = mx.empty(h.shape, h.dtype)
            tapped = {i: mx.empty(h.shape, h.dtype) for i in capture_layers or () if 0 <= i < n}
            caches = (_CacheDesc * n)()
            capsules = []
            try:
                arrays = [cache.prefill_buffers(i) for i in range(n)]
            except KeyError:
                return None  # The caller has not allocated all layers.
            mx.eval(h, output, *tapped.values(), *(a for row in arrays for _, a in row))
            for i, row in enumerate(arrays):
                for slot, arr in row:
                    packed = cache.global_bits and not layers[i].sliding and slot in (0, 3)
                    if arr.dtype != (mx.uint32 if packed else h.dtype) or not memoryview(arr).c_contiguous:
                        return None
                    caches[i].kv[slot] = _activation(arr, capsules)
                if i in tapped:
                    caches[i].tap = _activation(tapped[i], capsules)
            skip = n - 1 not in tapped
            args = _ForwardArgs(
                n, h.shape[1], h.shape[2], cfg.num_key_value_heads, start_pos, cache.global_cap,
                cache.swa_window, cache.global_bits, h.dtype == mx.float16,
                skip and compute_logits == "none", skip and compute_logits == "last", global_sparse_k,
                cfg.rms_norm_eps, cfg.post_norm_eps, cfg.qk_scale_factor,
                _activation(h, capsules), _activation(output, capsules), layers, caches,
            )
            rc = self._lib.glimmer_prefill_forward(self._ctx, ctypes.byref(args))
            if rc > 0:
                return None
            if rc:
                raise RuntimeError(f"Glimmer prefill forward failed (rc={rc})")
            cache._swa_written = bool(cache.swa_k)
            if args.last_token_only:
                return output[:, -1:, :], tapped
            return (h if n == 1 and args.last_layer_kv_only else output), tapped

    def flash_attention(
        self,
        q: mx.array,
        keys: mx.array | tuple[mx.array, mx.array, mx.array],
        values: mx.array | tuple[mx.array, mx.array, mx.array],
        *,
        scale: float = 128**-0.5,
        bits: int = 0,
        causal: bool = True,
        start_pos: int | None = None,
        window_size: int = 0,
        staged_kv: tuple[mx.array, mx.array] | None = None,
        gate: mx.array | None = None,
        sparse_blocks: mx.array | None = None,
        sparse_block_size: int = 0,
    ) -> mx.array:
        """Attend to dense or G32 affine KV. Staged KV extends a dense circular history."""
        batch, heads, length, dim = q.shape
        if (batch != 1 or not heads or heads % 16 or dim != 128 or not length
                or q.dtype not in _FLOAT16 or bits not in (0, 4, 8)):
            raise ValueError("Expected 16:1 GQA with 128 channels and dense, Q4 or Q8 KV")
        kv_heads = heads // 16
        slots: list[mx.array | None] = [q] + [None] * 11
        if bits:
            if not all(isinstance(a, (tuple, list)) and len(a) == 3 for a in (keys, values)):
                raise ValueError("Expected two sets of affine codes, scales and biases")
            width = keys[0].shape[2]
        else:
            if not isinstance(keys, mx.array) or not isinstance(values, mx.array):
                raise ValueError("Expected dense K and V arrays")
            width = keys.shape[2]
        shape = (1, kv_heads, width)
        for index, parts in ((1, keys), (4, values)):
            if bits:
                codes, scales, biases = parts
                if (codes.shape != (*shape, 4 * bits) or codes.dtype != mx.uint32
                        or any(a.shape != (*shape, 4) or a.dtype != q.dtype for a in (scales, biases))):
                    raise ValueError("Invalid G32 affine KV")
                slots[index : index + 3] = parts
            else:
                if parts.shape != (*shape, dim) or parts.dtype != q.dtype:
                    raise ValueError("Invalid dense KV")
                slots[index] = parts

        ring = 0
        kv_len = width
        if staged_kv is not None:
            if (bits or start_pos is None or not 0 < window_size <= width
                    or any(a.shape != (1, kv_heads, length, dim) or a.dtype != q.dtype for a in staged_kv)):
                raise ValueError("A dense SWA ring requires an absolute start position and a matching chunk")
            ring = width
            kv_len = start_pos + length
            slots[7], slots[8] = map(mx.contiguous, staged_kv)
        if start_pos is None:
            start_pos = kv_len - length
        if not (0 <= start_pos <= kv_len - length and kv_len < 1 << 31 and 0 <= window_size < 1 << 31):
            raise ValueError("Invalid attention horizon")
        if gate is not None:
            if gate.shape not in ((length, heads * dim), (1, length, heads * dim)) or gate.dtype != q.dtype:
                raise ValueError("Expected a token-major attention gate")
            slots[9] = mx.contiguous(gate)
        blocks = 0
        if sparse_blocks is not None:
            if (sparse_blocks.ndim != 1 or not sparse_blocks.size or sparse_blocks.dtype != mx.uint32
                    or not 0 < sparse_block_size < 1 << 31):
                raise ValueError("Expected a non-empty uint32 block list and a positive block size")
            slots[10] = mx.contiguous(sparse_blocks)
            blocks = sparse_blocks.size
        out = slots[11] = mx.empty(gate.shape if gate is not None else q.shape, dtype=q.dtype)
        with self._lock:
            if not self._ctx:
                raise RuntimeError("Glimmer prefill engine is closed")
            mx.eval(*(a for a in slots if a is not None))
            # Global NoPE queries retain the token-major layout of the Q projection.
            view = memoryview(q)
            token_major = view.strides[1:] == (dim * q.itemsize, heads * dim * q.itemsize, q.itemsize)
            if token_major:
                slots[0] = q.transpose(0, 2, 1, 3)
            elif not view.c_contiguous:
                slots[0] = mx.contiguous(q)
            stride = _kv_stride(slots[1])
            if not stride or any(_kv_stride(a) != stride for a in slots[2:7] if a is not None):
                stride = width
                slots[1:7] = [mx.contiguous(a) if a is not None else None for a in slots[1:7]]
                mx.eval(*(a for a in slots[1:7] if a is not None))
            cfg = _FlashConfig(
                length, kv_len, heads, kv_heads, start_pos, causal, window_size, ring,
                gate is not None, sparse_block_size if blocks else 0, blocks, stride, scale, token_major,
            )
            capsules = []
            buffers = (_Activation * 12)()
            for i, a in enumerate(slots):
                if a is not None:
                    buffers[i] = _activation(a, capsules, stride=stride if 1 <= i <= 6 else 0)
            rc = self._lib.glimmer_prefill_flash_attention(
                self._ctx, ctypes.byref(cfg), buffers, bits, q.dtype == mx.float16, self._owners is not None,
            )
            if rc:
                raise RuntimeError(f"Glimmer flash attention failed (rc={rc})")
            return out

    def _run(self, x: mx.array, args: _Operands, dout: int) -> mx.array:
        din, m = x.shape[-1], math.prod(x.shape[:-1])
        if not (0 < m < 1 << 32 and x.dtype in _FLOAT16 and _supported(args, din, dout)):
            raise ValueError("Unsupported Glimmer prefill shape, rate or dtype")
        return self._submit(x, [(args, din, dout, ())], mlp=False)[0]

    def linear_bf12(self, x: mx.array, mat: BF12Matrix) -> mx.array:
        if mat.cols != x.shape[-1]:
            raise ValueError("BF12 input width does not match X")
        return self._run(x, _Operands.bf12(mat), mat.rows)

    def linear_stq(
        self, x: mx.array, trellis: mx.array, suh: mx.array, svh: mx.array,
        n: int | None = None, *, din: int | None = None, dout: int | None = None,
    ) -> mx.array:
        if din is not None and din != x.shape[-1]:
            raise ValueError("STQ din does not match X")
        rate = trellis.shape[-1] * 2 if n is None else n
        if rate not in _RATES:
            raise ValueError(f"Invalid STQ PAIR1 rate {rate}")
        return self._run(x, _Operands(rate, trellis, suh, svh), svh.size if dout is None else dout)

    def linear_q4_g64(self, x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return self._run(x, _Operands(4, weight, scales, biases), weight.shape[0])

    def linear_q5_g64(self, x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return self._run(x, _Operands(5, weight, scales, biases), weight.shape[0])

    def linear_q6_g64(self, x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
        return self._run(x, _Operands(6, weight, scales, biases), weight.shape[0])

    def linear_zp16(
        self, x: mx.array, weight: mx.array, zp: ZP16Scales | mx.array, zp_lut: mx.array | None = None,
    ) -> mx.array:
        if isinstance(zp, ZP16Scales):
            zp, zp_lut = zp.packed_sb, zp.zp_lut
        if zp_lut is None:
            raise ValueError("Missing ZP16 lookup table")
        return self._run(x, _Operands(16, weight, zp, zp_lut), weight.shape[0])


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
