"""Pure Objective-C++ / Metal 4 single-CB decode engine for Muse Glimmer 1.5.

Zero-copy wraps MLX unified-memory weight and KV cache buffers via
`newBufferWithBytesNoCopy:` and runs all decoder layers, final RMSNorm, LM head,
and logit softcapping in a single Metal 4 command buffer (`T=1` decode and
`T=2..16` DFlash-2 block verification).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import operator
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from ...common.native_metal import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    LamqSampleCfg,
    cache_dir,
    compile_objc_dylib,
    mx_ptr_view,
    native_metal_enabled,
)
from ...common.weight_codecs import BF12Matrix, Cert5p1LM6, ZP16Scales

GLIMMER_NATIVE_DIR = Path(__file__).resolve().parent

GLIMMER_LIN_NONE = 0
GLIMMER_LIN_BF16 = 1
GLIMMER_LIN_FP16 = 2
GLIMMER_LIN_Q8 = 3
GLIMMER_LIN_Q6 = 4
GLIMMER_LIN_Q5 = 5
GLIMMER_LIN_Q4 = 6
GLIMMER_LIN_ZP16 = 7
GLIMMER_LIN_BF12 = 8
GLIMMER_LIN_CERT4P1 = 9
GLIMMER_LIN_CERT5P1 = 10
GLIMMER_LIN_STQ = 11
GLIMMER_LIN_Q3 = 12

_BITS_TO_LIN_KIND = {
    8: GLIMMER_LIN_Q8,
    6: GLIMMER_LIN_Q6,
    5: GLIMMER_LIN_Q5,
    4: GLIMMER_LIN_Q4,
    3: GLIMMER_LIN_Q3,
}


class GlimmerLinearDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("M", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("aux", ctypes.c_uint32),
        ("aux2", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("w0", LamqPtrView),
        ("w1", LamqPtrView),
        ("w2", LamqPtrView),
        ("w3", LamqPtrView),
        ("w4", LamqPtrView),
        ("w5", LamqPtrView),
        ("w6", LamqPtrView),
    ]


class GlimmerLayerDesc(ctypes.Structure):
    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("is_sliding", ctypes.c_int32),
        ("use_rope", ctypes.c_int32),
        ("rope_theta", ctypes.c_float),
        ("input_ln_w", LamqPtrView),
        ("post_attn_ln_w", LamqPtrView),
        ("pre_ffn_ln_w", LamqPtrView),
        ("post_ffn_ln_w", LamqPtrView),
        ("norm_w_is_f32", ctypes.c_int32),
        ("norm_flags", ctypes.c_uint32),
        ("qkvg_proj", GlimmerLinearDesc),
        ("q_proj", GlimmerLinearDesc),
        ("k_proj", GlimmerLinearDesc),
        ("v_proj", GlimmerLinearDesc),
        ("gate_proj", GlimmerLinearDesc),
        ("o_proj", GlimmerLinearDesc),
        ("gate_up_proj", GlimmerLinearDesc),
        ("mlp_gate_proj", GlimmerLinearDesc),
        ("mlp_up_proj", GlimmerLinearDesc),
        ("down_proj", GlimmerLinearDesc),
    ]


class GlimmerModelDesc(ctypes.Structure):
    _fields_ = [
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("num_hidden_layers", ctypes.c_uint32),
        ("num_attention_heads", ctypes.c_uint32),
        ("num_key_value_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("sliding_window", ctypes.c_uint32),
        ("rms_norm_eps", ctypes.c_float),
        ("post_norm_eps", ctypes.c_float),
        ("qk_scale_factor", ctypes.c_float),
        ("output_multiplier", ctypes.c_float),
        ("final_logit_softcapping", ctypes.c_float),
        ("has_gpu_embed", ctypes.c_int32),
        ("embed_table", LamqPtrView),
        ("final_norm_w", LamqPtrView),
        ("final_norm_w_is_f32", ctypes.c_int32),
        ("file_mask", ctypes.c_uint32),
        ("lm_head", GlimmerLinearDesc),
        ("layers", ctypes.POINTER(GlimmerLayerDesc)),
    ]


class GlimmerCacheDesc(ctypes.Structure):
    _fields_ = [
        ("global_bits", ctypes.c_uint32),
        ("swa_window", ctypes.c_uint32),
        ("global_cap", ctypes.c_uint32),
        ("k_cache", ctypes.POINTER(LamqPtrView)),
        ("k_scale", ctypes.POINTER(LamqPtrView)),
        ("k_bias", ctypes.POINTER(LamqPtrView)),
        ("v_cache", ctypes.POINTER(LamqPtrView)),
        ("v_scale", ctypes.POINTER(LamqPtrView)),
        ("v_bias", ctypes.POINTER(LamqPtrView)),
    ]


class GlimmerForwardArgs(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_uint32),
        ("start_pos", ctypes.c_uint32),
        ("use_x_emb", ctypes.c_uint32),
        ("skip_embed_norm", ctypes.c_uint32),
        ("logits_mode", ctypes.c_uint32),
        ("compute_argmax", ctypes.c_uint32),
        ("save_rollback", ctypes.c_uint32),
        ("tap_layout", ctypes.c_uint32),
        ("tap_layer_mask", ctypes.c_uint64),
        ("token_ids", ctypes.c_uint32 * 16),
        ("x_emb_cpu", ctypes.c_void_p),
        ("x_emb", LamqPtrView),
        ("logits_out", LamqPtrView),
        ("tapped_out", LamqPtrView),
        ("argmax_out", ctypes.c_uint32 * 16),
        ("has_tree_mask", ctypes.c_uint32),
        ("tree_mask", ctypes.c_uint16 * 16),
        ("tree_pos_offsets", ctypes.c_uint16 * 16),
        ("cert_log_margin", ctypes.c_float),
        ("global_sparse_k", ctypes.c_uint32),
        ("global_sparse_thresh", ctypes.c_uint32),
        ("global_sparse_sink", ctypes.c_uint32),
        ("global_sparse_recent", ctypes.c_uint32),
    ]


_GLIMMER_LIB: ctypes.CDLL | None = None


class _DLTensorHeader(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


_capsule_tensor = ctypes.PYFUNCTYPE(ctypes.POINTER(_DLTensorHeader), ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)


def _stq_fields(lin: Any) -> tuple[Any, Any, Any, int]:
    """Validate the tiled PAIR1 layout. The rate comes from N, not rounded bits."""
    codes = getattr(lin, "trellis", None)
    if codes is None:
        codes = getattr(lin, "stq_codes", None)
    su = getattr(lin, "suh", None)
    sv = getattr(lin, "svh", None)
    if su is None:
        su = getattr(lin, "su", None)
    if sv is None:
        sv = getattr(lin, "sv", None)
    if getattr(codes, "ndim", 0) != 4 or codes.dtype not in (mx.uint32, np.dtype("uint32")):
        raise ValueError("Expected a uint32 PAIR1 trellis with shape [OP, IT, 2, N/2]")
    op, it, pairs, nw = map(int, codes.shape)
    n = int(getattr(lin, "n", None) or 2 * nw)
    m, k = int(lin.out_features), int(lin.in_features)
    if n not in (32, 40, 48, 56, 64) or pairs != 2 or n != 2 * nw:
        raise ValueError(f"Invalid PAIR1 trellis rate N={n} for shape {codes.shape}")
    if not (0 < m <= op * 32 and 0 < k <= it * 16 and op < 65536 and it < 65536) or op % 4 or it % 8:
        raise ValueError(f"Invalid PAIR1 tile dimensions for {m}x{k}: OP={op}, IT={it}")
    for scale, size in ((su, it * 16), (sv, op * 32)):
        if (scale is None or scale.size != size or
                scale.dtype not in (mx.float16, mx.float32, np.dtype("float16"), np.dtype("float32"))):
            raise ValueError(f"Expected a float16 or float32 PAIR1 scale vector with {size} values")
    return codes, su, sv, n


def _linear_is_native_supported(lin: Any | None) -> bool:
    mode = getattr(lin, "mode", None)
    if mode is None and hasattr(lin, "bits") and (hasattr(lin, "scales") or hasattr(lin, "sc")):
        mode = "affine"
    if mode in (None, "bf16", "zp16", "bf12", "cert4p1", "cert5p1"):
        return True
    if mode == "affine":
        return int(getattr(lin, "bits", 0)) in _BITS_TO_LIN_KIND and int(getattr(lin, "group_size", 64)) in (32, 64, 128)
    if mode != "stq":
        return False
    try:
        _stq_fields(lin)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


def can_use_native_glimmer(model: Any | None = None) -> bool:
    """Return True if Apple Silicon Metal 4 native Glimmer decode is available for `model`."""
    if not native_metal_enabled() or mx.default_device() != mx.gpu:
        return False
    if model is not None:
        cfg = getattr(model, "config", None)
        if cfg is None:
            cfg = getattr(model, "cfg", None)
        if cfg is None:
            cfg = getattr(model, "args", None)
        if cfg is None:
            return False
        hd = int(getattr(cfg, "head_dim", 128))
        if hd not in (64, 128, 256) or any(
            int(getattr(cfg, dim, 0)) % 4 for dim in ("hidden_size", "intermediate_size")
        ):
            return False
        inner = getattr(model, "model", model)
        layers = getattr(model, "layers", None)
        if layers is None:
            layers = getattr(inner, "layers", None)
        if not layers:
            return False
        for layer in layers:
            attn = layer.self_attn
            mlp = layer.mlp
            qkvg = getattr(attn, "qkvg_proj", None)
            attn_lins = (qkvg, attn.o_proj) if qkvg is not None else (
                attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj
            )
            gu = getattr(mlp, "gate_up_proj", None)
            mlp_lins = (gu, mlp.down_proj) if gu is not None else (
                mlp.gate_proj, mlp.up_proj, mlp.down_proj
            )
            for lin in (*attn_lins, *mlp_lins):
                if not _linear_is_native_supported(lin):
                    return False
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        lm_mod = getattr(model, "lm_head", None)
        if lm_mod is None and tie_emb:
            embed_mod = getattr(model, "embed_tokens", None) or getattr(inner, "embed_tokens", None)
            if embed_mod is None or not (hasattr(embed_mod, "weight") or hasattr(embed_mod, "gpu_ptr_view")):
                return False
        elif not _linear_is_native_supported(lm_mod):
            return False
    return True


def create_glimmer_native_engine(
    model: Any,
    *,
    auto_load_common_extras: bool = True,
) -> GlimmerNativeDecodeEngine | None:
    """Create and bind a `GlimmerNativeDecodeEngine` for `model`, or return `None` when unsupported."""
    if not can_use_native_glimmer(model):
        return None
    if load_glimmer_metal_lib() is None:
        return None
    return GlimmerNativeDecodeEngine(model, auto_load_common_extras=auto_load_common_extras)


def load_glimmer_metal_lib() -> ctypes.CDLL | None:
    """Lazily compile and load `liblamq6_glimmer_metal_*.dylib`."""
    global _GLIMMER_LIB
    if _GLIMMER_LIB is not None:
        return _GLIMMER_LIB
    path = compile_objc_dylib(
        "glimmer_metal",
        [NATIVE_METAL_DIR / "lamq_metal_core.mm", GLIMMER_NATIVE_DIR / "glimmer_metal.mm"],
        headers=[NATIVE_METAL_DIR / "lamq_metal_core.h", GLIMMER_NATIVE_DIR / "glimmer_metal.h"],
        include_dirs=[NATIVE_METAL_DIR, GLIMMER_NATIVE_DIR],
    )
    if path is None:
        return None
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    u32 = ctypes.c_uint32
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    pv = LamqPtrView

    lib.glimmer_engine_create.argtypes = [cp, cp, cp, cp, ctypes.c_size_t]
    lib.glimmer_engine_create.restype = vp
    lib.glimmer_engine_destroy.argtypes = [vp]
    lib.glimmer_engine_destroy.restype = None
    lib.glimmer_engine_compile_extra.argtypes = [vp, cp, cp, cp, ctypes.c_size_t]
    lib.glimmer_engine_compile_extra.restype = i32
    lib.glimmer_engine_save_archive.argtypes = [vp]
    lib.glimmer_engine_save_archive.restype = i32
    lib.glimmer_engine_supports_metal4.argtypes = [vp]
    lib.glimmer_engine_supports_metal4.restype = i32
    lib.glimmer_engine_metal_language_version.argtypes = [vp]
    lib.glimmer_engine_metal_language_version.restype = i32
    lib.glimmer_engine_has_kernel.argtypes = [vp, cp]
    lib.glimmer_engine_has_kernel.restype = i32
    lib.glimmer_engine_last_gpu_ms.argtypes = [vp]
    lib.glimmer_engine_last_gpu_ms.restype = ctypes.c_double
    lib.glimmer_engine_envelope_bytes.argtypes = [vp]
    lib.glimmer_engine_envelope_bytes.restype = ctypes.c_uint64
    lib.glimmer_engine_invalidate_cache.argtypes = [vp]
    lib.glimmer_engine_invalidate_cache.restype = None
    lib.glimmer_engine_suspend_residency.argtypes = [vp]
    lib.glimmer_engine_suspend_residency.restype = None
    lib.glimmer_engine_bind_model.argtypes = [vp, ctypes.POINTER(GlimmerModelDesc)]
    lib.glimmer_engine_bind_model.restype = i32
    lib.glimmer_engine_project_lm_head.argtypes = [vp, u32, pv, pv]
    lib.glimmer_engine_project_lm_head.restype = i32
    lib.glimmer_engine_forward.argtypes = [vp, ctypes.POINTER(GlimmerCacheDesc), ctypes.POINTER(GlimmerForwardArgs)]
    lib.glimmer_engine_forward.restype = i32
    lib.glimmer_engine_rollback.argtypes = [vp, ctypes.POINTER(GlimmerCacheDesc), u32, u32]
    lib.glimmer_engine_rollback.restype = i32
    lib.glimmer_engine_io_logits_ptr.argtypes = [vp]
    lib.glimmer_engine_io_logits_ptr.restype = vp
    lib.glimmer_engine_io_tapped_ptr.argtypes = [vp, u32]
    lib.glimmer_engine_io_tapped_ptr.restype = vp

    lib.glimmer_engine_metal_ctx.argtypes = [vp]
    lib.glimmer_engine_metal_ctx.restype = vp
    p64 = ctypes.POINTER(ctypes.c_uint64)
    lib.glimmer_engine_tap_buffer.argtypes = [vp, u32, p64, p64]
    lib.glimmer_engine_tap_buffer.restype = vp
    lib.glimmer_engine_logits_buffer.argtypes = [vp, p64, p64]
    lib.glimmer_engine_logits_buffer.restype = vp
    lib.glimmer_engine_embed_buffer.argtypes = [vp, p64, p64]
    lib.glimmer_engine_embed_buffer.restype = vp
    lib.glimmer_engine_register_cache_buffer.argtypes = [vp, pv, vp]
    lib.glimmer_engine_register_cache_buffer.restype = i32
    lib.glimmer_engine_encode_rollback.argtypes = [vp, vp, ctypes.POINTER(GlimmerCacheDesc), u32, u32]
    lib.glimmer_engine_encode_rollback.restype = i32
    lib.glimmer_engine_commit_cb.argtypes = [vp, vp]
    lib.glimmer_engine_commit_cb.restype = i32
    pu, pf = ctypes.POINTER(u32), ctypes.POINTER(f32)
    lib.glimmer_engine_sample_io_logits.argtypes = [
        vp, ctypes.POINTER(LamqSampleCfg), pf, pu, pf, pu, pf, pu, pu, pf,
    ]
    lib.glimmer_engine_sample_io_logits.restype = i32
    lib.glimmer_engine_verify_io_logits.argtypes = [
        vp, ctypes.POINTER(LamqSampleCfg), u32, pu, pf, u32, pu, u32, pv, pv, pf, f32, pu, pu,
    ]
    lib.glimmer_engine_verify_io_logits.restype = i32

    # Unit-test kernel C-ABI entry points
    lib.glimmer_test_scaleless_rmsnorm.argtypes = [vp, u32, u32, f32, f32, pv, pv]
    lib.glimmer_test_scaleless_rmsnorm.restype = i32
    lib.glimmer_test_centered_rmsnorm.argtypes = [vp, u32, u32, f32, i32, pv, pv, pv]
    lib.glimmer_test_centered_rmsnorm.restype = i32
    lib.glimmer_test_centered_rmsnorm_res_add.argtypes = [vp, u32, u32, f32, i32, pv, pv, pv, pv]
    lib.glimmer_test_centered_rmsnorm_res_add.restype = i32
    lib.glimmer_test_prep_qkvg.argtypes = [
        vp, u32, u32, u32, u32, u32, u32, u32, i32, i32, f32, f32, f32, u32,
        pv, pv, pv, pv, pv, pv, pv, pv, pv,
    ]
    lib.glimmer_test_prep_qkvg.restype = i32
    lib.glimmer_test_sdpa_splitk_gate.argtypes = [
        vp, u32, u32, u32, u32, u32, u32, u32, i32, u32, u32,
        pv, pv, pv, pv, pv, pv, pv, pv, pv,
    ]
    lib.glimmer_test_sdpa_splitk_gate.restype = i32
    lib.glimmer_test_sdpa_sparse_gate.argtypes = [
        vp, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
        pv, pv, pv, pv, pv, pv, pv, pv, pv, pv, ctypes.POINTER(u32), u32,
    ]
    lib.glimmer_test_sdpa_sparse_gate.restype = i32
    lib.glimmer_test_swiglu.argtypes = [vp, u32, u32, pv, pv]
    lib.glimmer_test_swiglu.restype = i32
    lib.glimmer_test_logit_softcap.argtypes = [
        vp, u32, u32, f32, f32, u32, pv, pv,
        ctypes.POINTER(u32), ctypes.POINTER(u32), ctypes.POINTER(f32),
    ]
    lib.glimmer_test_logit_softcap.restype = i32
    lib.glimmer_test_linear.argtypes = [vp, ctypes.POINTER(GlimmerLinearDesc), u32, i32, pv, pv]
    lib.glimmer_test_linear.restype = i32

    _GLIMMER_LIB = lib
    return lib


_NP_TYPES = {
    np.dtype("uint32"): mx.uint32, np.dtype("uint16"): mx.uint16,
    np.dtype("float16"): mx.float16, np.dtype("float32"): mx.float32,
}


def _pin_contig(
    arr: mx.array | np.ndarray | None, pinned: list[Any], *, dtype: mx.Dtype | None = None,
) -> LamqPtrView:
    """Evaluate, ensure contiguity (and optional dtype), retain reference, and return zero-copy ptr view."""
    if arr is None or arr.size == 0:
        return LamqPtrView(0, 0)
    if isinstance(arr, np.ndarray):
        if dtype is None or _NP_TYPES.get(arr.dtype) == dtype:
            arr = np.ascontiguousarray(arr)
            pinned.append(arr)
            return LamqPtrView(arr.ctypes.data, arr.nbytes)
        arr = mx.array(arr, dtype=dtype)
    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype)
    arr = mx.contiguous(arr)
    mx.eval(arr)
    pinned.append(arr)
    return mx_ptr_view(arr)


def _file_backed(view: LamqPtrView, *owners: Any) -> bool:
    """Recognise explicit file mappings and views inside a mapped bundle."""
    if not view.ptr:
        return False
    for owner in owners:
        if getattr(owner, "is_file_backed", False):
            return True
        for region in getattr(owner, "_mmap_ranges", ()) or ():
            if isinstance(region, LamqPtrView):
                start, end = region.ptr, region.ptr + region.nbytes
            else:
                start, end = map(int, region[:2])
                # Accept both (address, end) and (address, length).
                if end < start:
                    end += start
            if start <= view.ptr and view.ptr + view.nbytes <= end:
                return True
    return False


def _norm_type(w: mx.array | np.ndarray) -> int:
    dtype = _NP_TYPES.get(w.dtype, w.dtype)
    if dtype not in (mx.bfloat16, mx.float32, mx.float16):
        raise ValueError(f"Unsupported norm weight type: {dtype}")
    return {mx.bfloat16: 0, mx.float32: 1, mx.float16: 2}[dtype]


def _affine_params(sc: mx.array, bi: mx.array, pinned: list[Any]) -> tuple[int, LamqPtrView, LamqPtrView]:
    flags = int(_norm_type(sc) == 2) | (int(_norm_type(bi) == 2) << 1)
    return (
        flags,
        _pin_contig(sc, pinned, dtype=mx.float16 if flags & 1 else mx.bfloat16),
        _pin_contig(bi, pinned, dtype=mx.float16 if flags & 2 else mx.bfloat16),
    )


def build_linear_desc(lin: Any | None, pinned: list[Any], *, model: Any = None) -> GlimmerLinearDesc:
    """Bind each view to the correct residency set without changing its storage."""
    desc = _linear_desc(lin, pinned)
    if lin is not None:
        for i in range(7):
            if _file_backed(getattr(desc, f"w{i}"), lin, model):
                desc.flags |= 1 << (8 + i)
    return desc


def _linear_desc(lin: Any | None, pinned: list[Any]) -> GlimmerLinearDesc:
    desc = GlimmerLinearDesc()
    if lin is None:
        desc.kind = GLIMMER_LIN_NONE
        return desc

    if hasattr(lin, "gpu_ptr_view"):
        desc.kind = GLIMMER_LIN_BF16
        desc.M, desc.K = map(int, lin.shape)
        desc.w0 = lin.gpu_ptr_view()
        desc.flags = int(bool(getattr(lin, "is_mmap", False))) << 8
        pinned.append(lin)
        return desc

    # 1. `GlimmerLinear` (from runtime_mlx.glimmer.model) via `.mode`
    mode = getattr(lin, "mode", None)
    if mode is not None:
        m = int(getattr(lin, "out_features", 0))
        k = int(getattr(lin, "in_features", 0))
        desc.M = m
        desc.K = k
        if mode == "bf16":
            w = lin.weight
            if w.dtype in (mx.float16, np.dtype("float16")):
                desc.kind = GLIMMER_LIN_FP16
                desc.w0 = _pin_contig(w, pinned, dtype=mx.float16)
            else:
                desc.kind = GLIMMER_LIN_BF16
                desc.w0 = _pin_contig(w, pinned, dtype=mx.bfloat16)
            return desc
        if mode == "affine":
            bits = int(getattr(lin, "bits", 4))
            gs = int(getattr(lin, "group_size", 64))
            kind = _BITS_TO_LIN_KIND.get(bits)
            if kind is None:
                raise ValueError(f"Unsupported affine bits={bits} in GlimmerLinear")
            desc.kind = kind
            desc.aux = gs
            desc.w0 = _pin_contig(lin.weight, pinned, dtype=mx.uint32)
            desc.M = int(lin.weight.shape[0])
            desc.K = int(lin.scales.shape[-1]) * gs
            desc.flags, desc.w1, desc.w2 = _affine_params(lin.scales, lin.biases, pinned)
            return desc
        if mode == "zp16":
            zp: ZP16Scales = lin.zp
            desc.kind = GLIMMER_LIN_ZP16
            desc.aux = 64
            desc.w0 = _pin_contig(lin.weight, pinned, dtype=mx.uint32)
            desc.w1 = _pin_contig(zp.packed_sb, pinned, dtype=mx.uint16)
            desc.w2 = _pin_contig(zp.zp_lut, pinned, dtype=mx.uint32)
            return desc
        if mode == "bf12":
            bf: BF12Matrix = lin.bf12
            desc.kind = GLIMMER_LIN_BF12
            desc.M = int(bf.rows)
            desc.K = int(bf.cols)
            desc.aux = int(bf.e_base)
            desc.w0 = _pin_contig(bf.sm, pinned, dtype=mx.uint32)
            desc.w1 = _pin_contig(bf.c4, pinned, dtype=mx.uint32)
            desc.w2 = _pin_contig(bf.esc, pinned, dtype=mx.uint32)
            desc.w3 = _pin_contig(bf.row_ptr, pinned, dtype=mx.uint32)
            return desc
        if mode in ("cert4p1", "cert5p1"):
            is_5p1 = mode == "cert5p1"
            desc.kind = GLIMMER_LIN_CERT5P1 if is_5p1 else GLIMMER_LIN_CERT4P1
            desc.aux = int(getattr(lin, "group_size", 64))
            cert5 = getattr(lin, "cert5p1", None)
            hi = cert5.hi5_u32 if cert5 is not None else lin.hi_codes
            lo = cert5.lo1_u32 if cert5 is not None else lin.lo1_u32
            sc = cert5.scales if cert5 is not None else lin.scales
            r2 = cert5.row_r2 if cert5 is not None else getattr(lin, "row_r2", None)
            bi = getattr(lin, "biases", None)
            book = getattr(lin, "book", None)
            signs = getattr(lin, "signs", None)
            if signs is None:
                signs = getattr(lin, "s_in", None)
            affine_mode = bi is not None
            use_fwht = bool(getattr(lin, "use_fwht128", False))
            desc.aux2 = (1 if affine_mode else 0) | (2 if use_fwht else 0)
            desc.w0 = _pin_contig(hi, pinned, dtype=mx.uint32)
            desc.w1 = _pin_contig(lo, pinned, dtype=mx.uint32)
            if affine_mode:
                desc.flags, desc.w2, desc.w3 = _affine_params(sc, bi, pinned)
            else:
                desc.w2 = _pin_contig(sc, pinned, dtype=mx.float16)
            if book is not None:
                desc.w4 = _pin_contig(book, pinned, dtype=mx.float16)
            if r2 is not None:
                desc.w5 = _pin_contig(r2, pinned, dtype=mx.float16)
            if signs is not None:
                desc.w6 = _pin_contig(signs, pinned, dtype=mx.float32)
            return desc
        if mode == "stq":
            codes, su, sv, n = _stq_fields(lin)
            desc.kind = GLIMMER_LIN_STQ
            desc.aux = n
            desc.aux2 = (int(codes.shape[0]) << 16) | int(codes.shape[1])
            desc.flags = int(su.itemsize == 4) | (int(sv.itemsize == 4) << 1)
            desc.w0 = _pin_contig(codes, pinned)
            desc.w2 = _pin_contig(su, pinned)
            desc.w3 = _pin_contig(sv, pinned)
            return desc
        raise ValueError(f"Unsupported GlimmerLinear mode={mode!r}")

    # 2. Direct `BF12Matrix`
    if isinstance(lin, BF12Matrix):
        desc.kind = GLIMMER_LIN_BF12
        desc.M = int(lin.rows)
        desc.K = int(lin.cols)
        desc.aux = int(lin.e_base)
        desc.w0 = _pin_contig(lin.sm, pinned, dtype=mx.uint32)
        desc.w1 = _pin_contig(lin.c4, pinned, dtype=mx.uint32)
        desc.w2 = _pin_contig(lin.esc, pinned, dtype=mx.uint32)
        desc.w3 = _pin_contig(lin.row_ptr, pinned, dtype=mx.uint32)
        return desc

    # 3. Direct `Cert5p1LM6` (optional book attached as attr or passed externally)
    if isinstance(lin, Cert5p1LM6):
        desc.kind = GLIMMER_LIN_CERT5P1
        desc.M = int(lin.rows)
        desc.K = int(lin.cols)
        desc.aux = 64
        desc.aux2 = 0
        desc.w0 = _pin_contig(lin.hi5_u32, pinned, dtype=mx.uint32)
        desc.w1 = _pin_contig(lin.lo1_u32, pinned, dtype=mx.uint32)
        desc.w2 = _pin_contig(lin.scales, pinned, dtype=mx.float16)
        if lin.row_r2 is not None:
            desc.w5 = _pin_contig(lin.row_r2, pinned, dtype=mx.float16)
        return desc

    # 4. `RepackedQLinearMLX` / `RepackedQFusedMLX`
    if hasattr(lin, "wq") and hasattr(lin, "sc") and hasattr(lin, "bi") and hasattr(lin, "bits"):
        bits = int(lin.bits)
        desc.kind = _BITS_TO_LIN_KIND[bits]
        desc.M = int(lin.wq.shape[0])
        desc.aux = int(getattr(lin, "group_size", 64))
        desc.K = int(getattr(lin, "n", int(lin.sc.shape[1]) * desc.aux))
        desc.w0 = _pin_contig(lin.wq, pinned, dtype=mx.uint32)
        desc.flags, desc.w1, desc.w2 = _affine_params(lin.sc, lin.bi, pinned)
        return desc

    # 5. Standard `mlx.nn.QuantizedLinear` / `mlx.nn.QuantizedEmbedding`
    if hasattr(lin, "scales") and hasattr(lin, "biases") and hasattr(lin, "weight") and hasattr(lin, "bits"):
        bits = int(lin.bits)
        gs = int(getattr(lin, "group_size", 64))
        kind = _BITS_TO_LIN_KIND.get(bits)
        if kind is None:
            raise ValueError(f"Unsupported QuantizedLinear bits={bits}")
        w = lin.weight
        desc.kind = kind
        desc.M = int(w.shape[0])
        desc.K = int(lin.scales.shape[1]) * gs
        desc.aux = gs
        desc.w0 = _pin_contig(w, pinned, dtype=mx.uint32)
        desc.flags, desc.w1, desc.w2 = _affine_params(lin.scales, lin.biases, pinned)
        return desc

    # 6. Standard `mlx.nn.Linear` / `mlx.nn.Embedding` (dense weight `[M, K]`)
    if hasattr(lin, "weight"):
        w = lin.weight
        desc.M = int(w.shape[0])
        desc.K = int(w.shape[1])
        if w.dtype in (mx.float16, np.dtype("float16")):
            desc.kind = GLIMMER_LIN_FP16
            desc.w0 = _pin_contig(w, pinned, dtype=mx.float16)
        else:
            desc.kind = GLIMMER_LIN_BF16
            desc.w0 = _pin_contig(w, pinned, dtype=mx.bfloat16)
        return desc

    raise TypeError(f"Unsupported linear module type for Glimmer native Metal: {type(lin)!r}")


class GlimmerNativeDecodeEngine:
    """Zero-copy single-CB native Metal 4 decode & block-verify engine for Muse Glimmer 1.5.

    Conforms to `GlimmerNativeDecodeEngineProtocol`:
      - `bind_cache(cache)`
      - `step(token_id, cache, *, capture_layers=None)`
      - `verify_block(token_ids, cache, *, capture_layers=None)`
      - `rollback(cache, n_keep, start_pos)`
      - `suspend_residency()` / `close()`
    """

    def __init__(
        self,
        model: Any | None = None,
        *,
        extra_metal_sources: dict[str, str] | None = None,
        auto_load_common_extras: bool = True,
        global_sparse_k: int = 0,
        global_sparse_threshold: int = 16384,
        global_sparse_sink: int = 128,
        global_sparse_recent: int = 2048,
    ) -> None:
        self.configure_global_sparse(global_sparse_k, global_sparse_threshold, global_sparse_sink, global_sparse_recent)
        lib = load_glimmer_metal_lib()
        if lib is None:
            raise RuntimeError("Native Metal 4 Glimmer library unavailable on this platform")
        self._lib = lib
        self._eng: int | None = None
        self._pinned_arrays: list[Any] = []
        self._model_ref: Any = None
        self._embed_module: Any = None
        self._has_gpu_embed: bool = False

        # Cached model geometry
        self.hidden_size: int = 0
        self.intermediate_size: int = 0
        self.num_layers: int = 0
        self.num_heads: int = 0
        self.num_kv_heads: int = 0
        self.head_dim: int = 0
        self.vocab_size: int = 0
        self.sliding_window: int = 2048
        self.layer_is_sliding: list[bool] = []

        # Cached cache binding state
        self._bound_cache_key: tuple[int, int] | None = None
        self._cache_desc: GlimmerCacheDesc | None = None
        self._cache_view_arrays: tuple[Any, ...] = ()
        self._registered_cache_buffers = 0

        common_src = (NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_bytes()
        glimmer_src = (GLIMMER_NATIVE_DIR / "glimmer_kernels.metal").read_bytes()
        h = hashlib.sha256(b"v41")
        h.update(common_src)
        h.update(glimmer_src)
        # The M6 decode and DFlash-2 libraries are embedded in the Objective-C++ translation units.
        h.update((GLIMMER_NATIVE_DIR / "glimmer_metal.mm").read_bytes())
        df2_mm = GLIMMER_NATIVE_DIR / "glimmer_dflash2_metal.mm"
        if df2_mm.is_file():
            h.update(df2_mm.read_bytes())
        arch_path = cache_dir() / f"metal_glimmer_{h.hexdigest()[:12]}.metallib"

        err = ctypes.create_string_buffer(4096)
        eng = lib.glimmer_engine_create(
            str(arch_path).encode("utf-8"),
            common_src,
            glimmer_src,
            err,
            len(err),
        )
        if not eng:
            raise RuntimeError(f"glimmer_engine_create failed: {err.value.decode('utf-8', 'replace')}")
        self._eng = int(eng)

        if auto_load_common_extras:
            for tag, fname in (
                ("cert_head", "lamq_cert_head_kernels.metal"),
                ("stq", "lamq_stq_kernels.metal"),
                ("dflash2", "lamq_dflash2_kernels.metal"),
            ):
                p = NATIVE_METAL_DIR / fname
                if p.is_file():
                    self.compile_extra(tag, p.read_text(encoding="utf-8"))

        if extra_metal_sources:
            for tag, src in extra_metal_sources.items():
                self.compile_extra(tag, src)

        if model is not None:
            self.bind_model(model)

    @property
    def handle(self) -> int:
        if self._eng is None:
            raise RuntimeError("GlimmerNativeDecodeEngine has been closed")
        return self._eng

    @property
    def metal_ctx_ptr(self) -> int:
        return int(self._lib.glimmer_engine_metal_ctx(self.handle))

    @property
    def cache_desc_ptr(self) -> int:
        return ctypes.addressof(self._cache_desc) if self._cache_desc is not None else 0

    def _buffer_info(self, getter: Any, *args: int) -> tuple[int, int, int]:
        offset, nbytes = ctypes.c_uint64(), ctypes.c_uint64()
        buf = getter(self.handle, *args, ctypes.byref(offset), ctypes.byref(nbytes))
        return int(buf or 0), offset.value, nbytes.value

    def tap_buffer_info(self, n_taps: int = 5) -> tuple[int, int, int]:
        """Reserve the tap slots before borrowing other I/O handles."""
        if not 1 <= n_taps <= 64:
            raise ValueError("n_taps must be in 1..64")
        return self._buffer_info(self._lib.glimmer_engine_tap_buffer, n_taps)

    def logits_buffer_info(self) -> tuple[int, int, int]:
        return self._buffer_info(self._lib.glimmer_engine_logits_buffer)

    def embed_buffer_info(self) -> tuple[int, int, int]:
        return self._buffer_info(self._lib.glimmer_engine_embed_buffer)

    @property
    def supports_metal4(self) -> bool:
        return bool(self._lib.glimmer_engine_supports_metal4(self.handle))

    @property
    def metal_language_version(self) -> int:
        """Lowest Metal language version across loaded libraries, e.g. 410 for Metal 4.1."""
        return int(self._lib.glimmer_engine_metal_language_version(self.handle))

    @property
    def last_gpu_ms(self) -> float:
        return float(self._lib.glimmer_engine_last_gpu_ms(self.handle))

    @property
    def global_envelope_bytes(self) -> int:
        """Return the persistent global key index size across all layers."""
        return int(self._lib.glimmer_engine_envelope_bytes(self.handle))

    def configure_global_sparse(
        self, k: int = 0, threshold: int = 16384, sink: int = 128, recent: int = 2048,
    ) -> None:
        """Set the global attention budget in tokens. Zero K restores exact dense attention.

        Nonzero K selects middle blocks by score. Omitted blocks can change the output.
        Zero threshold, sink or recent counts select their respective defaults.
        """
        options = tuple(map(operator.index, (k, threshold, sink, recent)))
        if not all(0 <= value <= 0xFFFFFFFF for value in options):
            raise ValueError("Global sparse token counts must fit in uint32")
        self.global_sparse_k, self.global_sparse_threshold, self.global_sparse_sink, self.global_sparse_recent = options

    def has_kernel(self, fn_name: str) -> bool:
        return bool(self._lib.glimmer_engine_has_kernel(self.handle, fn_name.encode("utf-8")))

    def compile_extra(self, tag: str, metal_src: str) -> None:
        err = ctypes.create_string_buffer(4096)
        rc = self._lib.glimmer_engine_compile_extra(
            self.handle,
            tag.encode("utf-8"),
            metal_src.encode("utf-8"),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"glimmer_engine_compile_extra({tag!r}) failed (rc={rc}): "
                f"{err.value.decode('utf-8', 'replace')}"
            )
        self._lib.glimmer_engine_save_archive(self.handle)

    def bind_model(self, model: Any) -> None:
        """Bind a `GlimmerModel` or `mlx_lm.models.muse_glimmer.Model` zero-copy to Metal 4."""
        cfg = getattr(model, "config", None)
        if cfg is None:
            cfg = getattr(model, "cfg", None)
        if cfg is None:
            cfg = getattr(model, "args", None)
        if cfg is None:
            raise ValueError("Model must expose `.config`, `.cfg`, or `.args`")

        inner = getattr(model, "model", model)
        layers = getattr(model, "layers", None)
        if layers is None:
            layers = inner.layers
        n_layers = len(layers)

        H = int(cfg.hidden_size)
        I = int(cfg.intermediate_size)
        n_heads = int(cfg.num_attention_heads)
        n_kv = int(cfg.num_key_value_heads)
        hd = int(cfg.head_dim)
        V = int(cfg.vocab_size)
        swa = int(cfg.sliding_window)
        rms_eps = float(cfg.rms_norm_eps)
        post_eps = float(getattr(cfg, "post_norm_eps", 1e-8))
        qk_scale = float(getattr(cfg, "qk_scale_factor", 3.87))
        out_mult = float(getattr(cfg, "output_multiplier", 0.19611613513818404))
        softcap = float(getattr(cfg, "final_logit_softcapping", 20.0) or 0.0)
        layer_types = list(getattr(cfg, "layer_types", None) or [])
        layer_rope_theta = list(getattr(cfg, "layer_rope_theta", None) or [])
        default_rope_theta = float(getattr(cfg, "rope_theta", 500000.0))

        pinned: list[Any] = []
        layer_descs = (GlimmerLayerDesc * n_layers)()
        is_sliding_list: list[bool] = []

        def linear(mod: Any) -> GlimmerLinearDesc:
            return build_linear_desc(mod, pinned, model=model)

        for li, layer in enumerate(layers):
            attn = layer.self_attn
            mlp = layer.mlp

            if hasattr(attn, "is_sliding"):
                is_sl = bool(attn.is_sliding)
            elif li < len(layer_types):
                is_sl = layer_types[li] == "sliding_attention"
            else:
                is_sl = (li % 4) != 3
            is_sliding_list.append(is_sl)

            if hasattr(attn, "use_rope"):
                use_rope = bool(attn.use_rope)
            elif li < len(layer_rope_theta):
                use_rope = float(layer_rope_theta[li]) > 0.0
            else:
                use_rope = is_sl

            if li < len(layer_rope_theta) and float(layer_rope_theta[li]) > 0.0:
                r_theta = float(layer_rope_theta[li])
            else:
                r_theta = default_rope_theta if use_rope else 0.0

            in_w = layer.input_layernorm.weight
            pa_w = layer.post_attention_layernorm.weight
            pf_w = layer.pre_feedforward_layernorm.weight
            pof_w = layer.post_feedforward_layernorm.weight
            norms = (in_w, pa_w, pf_w, pof_w)

            ld = layer_descs[li]
            ld.layer_idx = li
            ld.is_sliding = 1 if is_sl else 0
            ld.use_rope = 1 if use_rope else 0
            ld.rope_theta = r_theta
            ld.norm_w_is_f32 = _norm_type(in_w)
            for j, (name, w) in enumerate(zip(("input_ln_w", "post_attn_ln_w", "pre_ffn_ln_w", "post_ffn_ln_w"), norms)):
                view = _pin_contig(w, pinned)
                setattr(ld, name, view)
                ld.norm_flags |= int(_file_backed(view, w, layer, model)) << j
                ld.norm_flags |= _norm_type(w) << (8 + 2 * j)

            qkvg = getattr(attn, "qkvg_proj", None)
            if qkvg is not None:
                ld.qkvg_proj = linear(qkvg)
            else:
                ld.qkvg_proj.kind = GLIMMER_LIN_NONE
                ld.q_proj = linear(attn.q_proj)
                ld.k_proj = linear(attn.k_proj)
                ld.v_proj = linear(attn.v_proj)
                ld.gate_proj = linear(attn.gate_proj)
            ld.o_proj = linear(attn.o_proj)

            gu = getattr(mlp, "gate_up_proj", None)
            if gu is not None:
                ld.gate_up_proj = linear(gu)
            else:
                ld.gate_up_proj.kind = GLIMMER_LIN_NONE
                ld.mlp_gate_proj = linear(mlp.gate_proj)
                ld.mlp_up_proj = linear(mlp.up_proj)
            ld.down_proj = linear(mlp.down_proj)

        embed_mod = getattr(model, "embed_tokens", None) or getattr(inner, "embed_tokens", None)
        embed_view = LamqPtrView()
        embed_file = False
        if hasattr(embed_mod, "gpu_ptr_view"):
            embed_view = embed_mod.gpu_ptr_view()
            embed_file = bool(getattr(embed_mod, "is_mmap", False))
            pinned.append(embed_mod)
            if not embed_view.ptr or embed_view.nbytes < V * H * 2:
                raise ValueError("GPU embedding table does not cover the vocabulary")
        elif hasattr(embed_mod, "weight") and not hasattr(embed_mod, "scales") and not hasattr(embed_mod, "lookup_mlx"):
            embed_view = _pin_contig(embed_mod.weight, pinned, dtype=mx.bfloat16)
            embed_file = _file_backed(embed_view, embed_mod, model)
        has_gpu_embed = bool(embed_view.ptr)

        final_norm_mod = getattr(model, "norm", None) or getattr(inner, "norm", None)
        fn_w = final_norm_mod.weight
        fn_view = _pin_contig(fn_w, pinned)

        # LM head (supports tie_word_embeddings)
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        lm_mod = getattr(model, "lm_head", None)
        if lm_mod is None and tie_emb:
            lm_mod = embed_mod
        lm_desc = linear(lm_mod) if lm_mod is not None else GlimmerLinearDesc()

        mdesc = GlimmerModelDesc()
        mdesc.hidden_size = H
        mdesc.intermediate_size = I
        mdesc.num_hidden_layers = n_layers
        mdesc.num_attention_heads = n_heads
        mdesc.num_key_value_heads = n_kv
        mdesc.head_dim = hd
        mdesc.vocab_size = V
        mdesc.sliding_window = swa
        mdesc.rms_norm_eps = rms_eps
        mdesc.post_norm_eps = post_eps
        mdesc.qk_scale_factor = qk_scale
        mdesc.output_multiplier = out_mult
        mdesc.final_logit_softcapping = softcap
        mdesc.has_gpu_embed = 1 if has_gpu_embed else 0
        mdesc.embed_table = embed_view
        mdesc.final_norm_w = fn_view
        mdesc.final_norm_w_is_f32 = _norm_type(fn_w)
        mdesc.file_mask = int(embed_file) | (int(_file_backed(fn_view, fn_w, final_norm_mod, model)) << 1)
        mdesc.lm_head = lm_desc
        mdesc.layers = layer_descs

        rc = self._lib.glimmer_engine_bind_model(self.handle, ctypes.byref(mdesc))
        if rc != 0:
            raise RuntimeError(f"glimmer_engine_bind_model failed (rc={rc})")

        self._pinned_arrays = pinned
        self._lm_head_desc = lm_desc
        self._model_ref = model
        self._embed_module = embed_mod
        self._has_gpu_embed = has_gpu_embed
        self.hidden_size = H
        self.intermediate_size = I
        self.num_layers = n_layers
        self.num_heads = n_heads
        self.num_kv_heads = n_kv
        self.head_dim = hd
        self.vocab_size = V
        self.sliding_window = swa
        self.layer_is_sliding = is_sliding_list
        self.invalidate_cache()

    def project_lm_head(self, h: mx.array) -> mx.array:
        """Project final hidden states `[..., H]` through the bound native Metal 4 LM head (`T <= 16`)."""
        lm_desc = getattr(self, "_lm_head_desc", None)
        if lm_desc is None or lm_desc.kind == GLIMMER_LIN_NONE:
            raise RuntimeError("Native LM head is not bound")
        if not h.ndim or h.shape[-1] != lm_desc.K:
            raise ValueError(f"Expected hidden width {lm_desc.K}, got shape {h.shape}")
        orig_shape = h.shape[:-1]
        rows = 1
        for d in orig_shape:
            rows *= int(d)
        if rows <= 0 or rows > 16:
            raise ValueError(f"project_lm_head supports 1 <= T <= 16, got T={rows}")
        x = mx.contiguous(h.reshape(rows, int(h.shape[-1])).astype(mx.bfloat16))
        y = mx.zeros((rows, int(lm_desc.M)), dtype=mx.float32)
        mx.eval(x, y)
        rc = self._lib.glimmer_engine_project_lm_head(self.handle, rows, mx_ptr_view(x), mx_ptr_view(y))
        if rc != 0:
            raise RuntimeError(f"glimmer_engine_project_lm_head failed (rc={rc})")
        return y.reshape(*orig_shape, int(lm_desc.M))

    def sync_from_mlx_cache(self, cache: Any) -> None:
        """Evaluate and re-register the new MLX storage after prefill."""
        self.invalidate_cache()
        self.bind_cache(cache)

    def _register_cache_buffers(self, arrays: Sequence[mx.array]) -> int:
        registered = 0
        for arr in arrays:
            if arr.nbytes < (1 << 20):
                continue
            try:
                # kDLMetal exports the actual MTLBuffer. Retain the capsule through registration.
                capsule = arr.__dlpack__(dl_device=(8, 0), copy=False)
                header = _capsule_tensor(capsule, b"dltensor").contents
            except (AttributeError, BufferError, TypeError, ValueError, RuntimeError):
                continue
            if header.device_type == 8:
                registered += self._lib.glimmer_engine_register_cache_buffer(self.handle, mx_ptr_view(arr), header.data)
        return registered

    def bind_cache(self, cache: Any, *, min_needed: int | None = None) -> None:
        """Zero-copy bind a `GlimmerKVCache` into the native Metal 4 engine."""
        needed = int(min_needed) if min_needed is not None else max(int(getattr(cache, "offset", 0)) + 16, 1)
        key = (id(cache), int(getattr(cache, "alloc_gen", 0)))
        if self._bound_cache_key == key and self._cache_desc is not None:
            if not self._cache_desc.global_cap or needed <= self._cache_desc.global_cap:
                return
        if hasattr(cache, "ensure_allocated"):
            cache.ensure_allocated(needed, batch_size=1, dtype=mx.bfloat16)
        elif hasattr(cache, "ensure_global_capacity"):
            cache.ensure_global_capacity(needed)

        alloc_gen = int(getattr(cache, "alloc_gen", 0))
        key = (id(cache), alloc_gen)

        # Re-binding a new or grown cache releases stale dynamic residency entries
        if self._bound_cache_key is not None:
            self.invalidate_cache()

        n = self.num_layers
        kc_arr = (LamqPtrView * n)()
        ks_arr = (LamqPtrView * n)()
        kb_arr = (LamqPtrView * n)()
        vc_arr = (LamqPtrView * n)()
        vs_arr = (LamqPtrView * n)()
        vb_arr = (LamqPtrView * n)()

        g_bits = int(getattr(cache, "global_bits", 0))
        swa_win = int(getattr(cache, "swa_window", self.sliding_window))
        g_cap = 0

        if g_bits not in (0, 4, 8) or (g_bits and int(getattr(cache, "global_group_size", 32)) != 32):
            raise ValueError("Expected BF16, Q4 or Q8 KV with a quantisation group size of 32")
        refs: list[mx.array] = []

        for li in range(n):
            if self.layer_is_sliding[li]:
                k = cache.swa_k[li]
                v = cache.swa_v[li]
                if k.dtype != mx.bfloat16:
                    k = k.astype(mx.bfloat16)
                    cache.swa_k[li] = k
                if v.dtype != mx.bfloat16:
                    v = v.astype(mx.bfloat16)
                    cache.swa_v[li] = v
                refs.extend((k, v))
            else:
                k = cache.global_k[li]
                v = cache.global_v[li]
                if g_bits == 0 and k.dtype != mx.bfloat16:
                    k = k.astype(mx.bfloat16)
                    cache.global_k[li] = k
                if g_bits == 0 and v.dtype != mx.bfloat16:
                    v = v.astype(mx.bfloat16)
                    cache.global_v[li] = v
                if k.shape[2] < needed or (g_cap and g_cap != k.shape[2]):
                    raise ValueError("Inconsistent or insufficient global KV capacity")
                g_cap = int(k.shape[2])
                refs.extend((k, v))
                if g_bits != 0:
                    ks = cache.global_k_scale[li]
                    kb = cache.global_k_bias[li]
                    vs = cache.global_v_scale[li]
                    vb = cache.global_v_bias[li]
                    refs.extend((ks, kb, vs, vb))

        mx.eval(*refs)
        fixed: list[mx.array] = []
        for li in range(n):
            if self.layer_is_sliding[li]:
                for table in (cache.swa_k, cache.swa_v):
                    arr = table[li]
                    if not memoryview(arr).c_contiguous:
                        arr = mx.contiguous(arr)
                        table[li] = arr
                        fixed.append(arr)
            else:
                tables = (
                    (cache.global_k, cache.global_v)
                    if g_bits == 0
                    else (
                        cache.global_k,
                        cache.global_v,
                        cache.global_k_scale,
                        cache.global_k_bias,
                        cache.global_v_scale,
                        cache.global_v_bias,
                    )
                )
                for table in tables:
                    arr = table[li]
                    if not memoryview(arr).c_contiguous:
                        arr = mx.contiguous(arr)
                        table[li] = arr
                        fixed.append(arr)
        if fixed:
            mx.eval(*fixed)
            refs = []
            for li in range(n):
                if self.layer_is_sliding[li]:
                    refs.extend((cache.swa_k[li], cache.swa_v[li]))
                else:
                    refs.extend((cache.global_k[li], cache.global_v[li]))
                    if g_bits != 0:
                        refs.extend((
                            cache.global_k_scale[li],
                            cache.global_k_bias[li],
                            cache.global_v_scale[li],
                            cache.global_v_bias[li],
                        ))
        self._registered_cache_buffers = self._register_cache_buffers(refs)

        for li in range(n):
            if self.layer_is_sliding[li]:
                kc_arr[li] = mx_ptr_view(cache.swa_k[li])
                vc_arr[li] = mx_ptr_view(cache.swa_v[li])
            else:
                kc_arr[li] = mx_ptr_view(cache.global_k[li])
                vc_arr[li] = mx_ptr_view(cache.global_v[li])
                if g_bits != 0:
                    ks_arr[li] = mx_ptr_view(cache.global_k_scale[li])
                    kb_arr[li] = mx_ptr_view(cache.global_k_bias[li])
                    vs_arr[li] = mx_ptr_view(cache.global_v_scale[li])
                    vb_arr[li] = mx_ptr_view(cache.global_v_bias[li])

        cd = GlimmerCacheDesc()
        cd.global_bits = g_bits
        cd.swa_window = swa_win
        cd.global_cap = g_cap
        cd.k_cache = kc_arr
        cd.k_scale = ks_arr
        cd.k_bias = kb_arr
        cd.v_cache = vc_arr
        cd.v_scale = vs_arr
        cd.v_bias = vb_arr

        self._cache_desc = cd
        self._cache_view_arrays = (kc_arr, ks_arr, kb_arr, vc_arr, vs_arr, vb_arr, refs, cache)
        self._bound_cache_key = key

    def _prepare_embeddings(self, token_ids: Sequence[int]) -> tuple[bool, Any, mx.array | None]:
        """Resolve embeddings for `token_ids`.

        Returns `(use_x_emb, cpu_bytes_buf_or_None, dev_mx_arr_or_None)`:
          - GPU `nn.Embedding`: `(False, None, None)` -> zero-MLX-eval GPU gather inside CB
          - GPU `HotEmbedTable`: reuse the mapped BF16 rows
          - Fallback `nn.QuantizedEmbedding` / custom: `(True, None, mx_bf16)`
        """
        if self._has_gpu_embed:
            return False, None, None
        emb = self._embed_module
        if emb is None:
            raise RuntimeError("No embedding module bound on GlimmerNativeDecodeEngine")

        # Compatibility for host-only tables without a GPU view.
        if hasattr(emb, "lookup_np"):
            arr_u16 = np.ascontiguousarray(emb.lookup_np(list(token_ids)), dtype=np.uint16)
            c_buf = (ctypes.c_char * arr_u16.nbytes).from_buffer(arr_u16)
            return True, (arr_u16, c_buf), None

        raw_mm = getattr(emb, "_mm", None)
        if raw_mm is None:
            raw_mm = getattr(emb, "mmap", None)
        if raw_mm is None:
            raw_mm = getattr(emb, "buffer", None)
        if raw_mm is not None and isinstance(raw_mm, (bytes, bytearray, memoryview)):
            row_bytes = self.hidden_size * 2
            buf = bytearray(len(token_ids) * row_bytes)
            for idx, tid in enumerate(token_ids):
                off = int(tid) * row_bytes
                buf[idx * row_bytes : (idx + 1) * row_bytes] = raw_mm[off : off + row_bytes]
            c_buf = (ctypes.c_char * len(buf)).from_buffer(buf)
            return True, (buf, c_buf), None

        if hasattr(emb, "lookup_mlx"):
            x = emb.lookup_mlx(mx.array(list(token_ids), dtype=mx.int32))
        else:
            x = emb(mx.array(list(token_ids), dtype=mx.int32))
        x = mx.contiguous(x.astype(mx.bfloat16).reshape(len(token_ids), self.hidden_size))
        mx.eval(x)
        return True, None, x

    def _run_chunk(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        logits_mode: int,
        capture_layers: Sequence[int] | None = None,
        save_rollback: bool = False,
        compute_argmax: bool = False,
        x_emb_override: mx.array | None = None,
        skip_embed_norm: bool = False,
        logits_out: mx.array | None = None,
        tapped_out: mx.array | None = None,
        tap_layout: int = 0,
        keep_taps_on_gpu: bool = False,
        keep_logits_on_gpu: bool = False,
        tree_mask: Sequence[int] | None = None,
        tree_pos_offsets: Sequence[int] | None = None,
        cert_log_margin: float = 0.0,
    ) -> tuple[mx.array | None, dict[int, mx.array] | None, list[int]]:
        T = len(token_ids) if x_emb_override is None else int(x_emb_override.shape[0])
        if T <= 0 or T > 16:
            raise ValueError(f"Chunk T must be in 1..16, got {T}")

        start_pos = int(getattr(cache, "offset", 0))
        self.bind_cache(cache, min_needed=start_pos + T)
        assert self._cache_desc is not None

        sorted_taps: list[int] = []
        tap_mask = 0
        if capture_layers:
            sorted_taps = sorted({int(li) for li in capture_layers if 0 <= int(li) < self.num_layers})
            for li in sorted_taps:
                tap_mask |= 1 << li

        args = GlimmerForwardArgs()
        args.T = T
        args.cert_log_margin = cert_log_margin
        args.global_sparse_k = self.global_sparse_k
        args.global_sparse_thresh = self.global_sparse_threshold
        args.global_sparse_sink = self.global_sparse_sink
        args.global_sparse_recent = self.global_sparse_recent
        if tree_mask is not None:
            if len(tree_mask) != T or (tree_pos_offsets is not None and len(tree_pos_offsets) != T):
                raise ValueError("Expected one tree mask and position offset per input token")
            args.has_tree_mask = 1
            for t, mask in enumerate(tree_mask):
                bits = int(mask)
                offset = int(tree_pos_offsets[t]) if tree_pos_offsets is not None else bits.bit_count() - 1
                if not 0 < bits < (1 << T) or not 0 <= offset <= 65535:
                    raise ValueError("Invalid intra-block visibility or RoPE offset")
                args.tree_mask[t] = bits
                args.tree_pos_offsets[t] = offset
        elif tree_pos_offsets is not None:
            raise ValueError("tree_pos_offsets requires tree_mask")
        args.start_pos = start_pos
        args.logits_mode = logits_mode
        args.compute_argmax = 1 if compute_argmax else 0
        args.save_rollback = 1 if (save_rollback and T > 1) else 0
        args.tap_layout = int(tap_layout)
        args.tap_layer_mask = tap_mask
        args.skip_embed_norm = 1 if skip_embed_norm else 0

        keepalive: list[Any] = []
        if x_emb_override is not None:
            x_arr = mx.contiguous(x_emb_override.astype(mx.bfloat16).reshape(T, self.hidden_size))
            mx.eval(x_arr)
            keepalive.append(x_arr)
            args.use_x_emb = 1
            args.x_emb = mx_ptr_view(x_arr)
        else:
            use_x_emb, cpu_pair, dev_arr = self._prepare_embeddings(token_ids)
            if not use_x_emb:
                args.use_x_emb = 0
                for idx, tid in enumerate(token_ids):
                    args.token_ids[idx] = int(tid)
            elif cpu_pair is not None:
                args.use_x_emb = 1
                keepalive.append(cpu_pair)
                args.x_emb_cpu = ctypes.addressof(cpu_pair[1])
            else:
                assert dev_arr is not None
                args.use_x_emb = 1
                keepalive.append(dev_arr)
                args.x_emb = mx_ptr_view(dev_arr)

        if logits_out is not None:
            if logits_out.dtype != mx.float32 or logits_out.size < (T if logits_mode == 2 else 1) * self.vocab_size:
                raise ValueError("Expected an FP32 output buffer covering the requested logits")
            mx.eval(logits_out)
            keepalive.append(logits_out)
            args.logits_out = mx_ptr_view(logits_out)

        if tapped_out is not None and sorted_taps:
            if tapped_out.dtype != mx.bfloat16 or tapped_out.size < len(sorted_taps) * T * self.hidden_size:
                raise ValueError("Expected a BF16 output buffer covering all tapped layers")
            mx.eval(tapped_out)
            keepalive.append(tapped_out)
            args.tapped_out = mx_ptr_view(tapped_out)

        rc = self._lib.glimmer_engine_forward(
            self.handle,
            ctypes.byref(self._cache_desc),
            ctypes.byref(args),
        )
        if rc != 0:
            raise RuntimeError(f"glimmer_engine_forward failed (rc={rc})")

        cache.offset = start_pos + T

        # Only the dense API reads the full vocabulary back into MLX.
        out_logits: mx.array | None = None
        n_lg_rows = 0 if logits_mode == 0 else (1 if logits_mode == 1 else T)
        if n_lg_rows and not (compute_argmax or keep_logits_on_gpu):
            if logits_out is not None:
                out_logits = logits_out
            else:
                lg_ptr = self._lib.glimmer_engine_io_logits_ptr(self.handle)
                if not lg_ptr:
                    raise RuntimeError("glimmer_engine_io_logits_ptr returned NULL")
                f_buf = (ctypes.c_float * (n_lg_rows * self.vocab_size)).from_address(lg_ptr)
                np_lg = np.ctypeslib.as_array(f_buf).reshape(1, n_lg_rows, self.vocab_size)
                out_logits = mx.array(np_lg)

        # Materialize tapped LayerInputs
        tapped: dict[int, mx.array] | None = None
        if sorted_taps and not keep_taps_on_gpu:
            n_taps = len(sorted_taps)
            if tapped_out is not None:
                if tap_layout == 0:
                    tapped = {li: tapped_out[idx : idx + 1].reshape(1, T, self.hidden_size) for idx, li in enumerate(sorted_taps)}
                else:
                    tapped = {li: tapped_out[:, idx, :].reshape(1, T, self.hidden_size) for idx, li in enumerate(sorted_taps)}
            else:
                tap_ptr = self._lib.glimmer_engine_io_tapped_ptr(self.handle, n_taps)
                if not tap_ptr:
                    raise RuntimeError("glimmer_engine_io_tapped_ptr returned NULL")
                u_buf = (ctypes.c_uint16 * (n_taps * T * self.hidden_size)).from_address(tap_ptr)
                np_u16 = np.ctypeslib.as_array(u_buf)
                if tap_layout == 0:
                    np_u16 = np_u16.reshape(n_taps, 1, T, self.hidden_size)
                    tapped = {li: mx.array(np_u16[idx]).view(mx.bfloat16) for idx, li in enumerate(sorted_taps)}
                else:
                    np_u16 = np_u16.reshape(1, T, n_taps, self.hidden_size)
                    tapped = {li: mx.array(np_u16[:, :, idx, :]).view(mx.bfloat16) for idx, li in enumerate(sorted_taps)}

        argmax_ids = [int(args.argmax_out[i]) for i in range(n_lg_rows)] if compute_argmax else []
        return out_logits, tapped, argmax_ids

    def step(
        self,
        token_id: int,
        cache: Any,
        *,
        capture_layers: Sequence[int] | None = None,
        logits_out: mx.array | None = None,
        tapped_out: mx.array | None = None,
    ) -> tuple[mx.array, dict[int, mx.array] | None]:
        """Execute 1-token native Metal 4 decode step, advancing `cache.offset += 1`.

        Returns `(logits [1, 1, V] float32, tapped_dict_or_None)`.
        """
        logits, tapped, _ = self._run_chunk(
            [int(token_id)],
            cache,
            logits_mode=2,
            capture_layers=capture_layers,
            save_rollback=False,
            logits_out=logits_out,
            tapped_out=tapped_out,
        )
        assert logits is not None
        return logits, tapped

    def step_argmax(
        self, token_id: int, cache: Any, *, capture_layers: Sequence[int] | None = None,
        tap_layout: int = 1, keep_taps_on_gpu: bool = False,
    ) -> int | tuple[int, dict[int, mx.array] | None]:
        """Return the greedy token and any requested host taps."""
        _, tapped, ids = self._run_chunk(
            [int(token_id)], cache, logits_mode=1, compute_argmax=True,
            capture_layers=capture_layers, tap_layout=tap_layout, keep_taps_on_gpu=keep_taps_on_gpu,
        )
        return ids[0] if capture_layers is None or keep_taps_on_gpu else (ids[0], tapped)

    def _sample_cfg(
        self, rows: int, temp: float, top_p: float, top_k: int, min_p: float,
    ) -> tuple[LamqSampleCfg, float]:
        if not 0 <= min_p <= 1 or not 0 <= top_p <= 1 or top_k < 0 or not math.isfinite(temp):
            raise ValueError("Invalid sampling parameters")
        cfg = LamqSampleCfg(rows, self.vocab_size, temp, min_p, top_p, top_k, 1, 64)
        # Nucleus sampling needs the unpruned probability mass.
        margin = temp * math.log(min_p) if temp > 0 and min_p > 0 and top_p == 1 else 0.0
        return cfg, margin

    def step_sample(
        self, token_id: int, cache: Any, *, temp: float = 0.0, top_p: float = 1.0,
        top_k: int = 0, min_p: float = 0.0, u_val: float = 0.5, u_sample: float | None = None,
        capture_layers: Sequence[int] | None = None, tap_layout: int = 1, keep_taps_on_gpu: bool = False,
    ) -> tuple[int, float, dict[int, mx.array] | None]:
        """Sample the resident head output without copying logits to MLX."""
        cfg, margin = self._sample_cfg(1, temp, top_p, top_k, min_p)
        draw = ctypes.c_float(float(u_val if u_sample is None else u_sample))
        _, tapped, ids = self._run_chunk(
            [int(token_id)], cache, logits_mode=1, compute_argmax=temp <= 0,
            capture_layers=capture_layers, tap_layout=tap_layout, keep_taps_on_gpu=keep_taps_on_gpu,
            keep_logits_on_gpu=True, cert_log_margin=margin,
        )
        if ids:
            return ids[0], 1.0, tapped
        tok, prob = ctypes.c_uint32(), ctypes.c_float()
        rc = self._lib.glimmer_engine_sample_io_logits(
            self.handle, ctypes.byref(cfg), ctypes.byref(draw), ctypes.byref(tok), ctypes.byref(prob),
            None, None, None, None, None,
        )
        if rc:
            raise RuntimeError(f"glimmer_engine_sample_io_logits failed (rc={rc})")
        return tok.value, prob.value, tapped

    def verify_block_argmax(
        self, token_ids: Sequence[int], cache: Any, *, capture_layers: Sequence[int] | None = None,
        save_rollback: bool = True, tap_layout: int = 1, keep_taps_on_gpu: bool = False,
        tree_mask: Sequence[int] | None = None, tree_pos_offsets: Sequence[int] | None = None,
    ) -> tuple[list[int], dict[int, mx.array] | None]:
        """Compute all greedy token IDs in the verification command buffer."""
        _, tapped, ids = self._run_chunk(
            token_ids, cache, logits_mode=2, compute_argmax=True, save_rollback=save_rollback,
            capture_layers=capture_layers, tap_layout=tap_layout, keep_taps_on_gpu=keep_taps_on_gpu,
            tree_mask=tree_mask, tree_pos_offsets=tree_pos_offsets,
        )
        return ids, tapped

    def verify_block_sample(
        self, token_ids: Sequence[int], cache: Any, *, proposals: Sequence[int],
        temp: float = 0.0, top_p: float = 1.0, top_k: int = 0, min_p: float = 0.0,
        draft_mode: int = 0, draft_q_sel: Sequence[float] | None = None,
        draft_q_cnt: Sequence[int] | None = None, draft_q_stride: int = 0,
        draft_q_ids: Any = None, draft_q_probs: Any = None, u_accept: Sequence[float] | None = None,
        u_final: float = 0.5, capture_layers: Sequence[int] | None = None, save_rollback: bool = True,
        tap_layout: int = 1, keep_taps_on_gpu: bool = False, tree_mask: Sequence[int] | None = None,
        tree_pos_offsets: Sequence[int] | None = None,
    ) -> tuple[int, int, dict[int, mx.array] | None]:
        """Verify up to 15 proposals and return the correction or bonus token."""
        k = len(proposals)
        if not 1 <= k <= 15 or len(token_ids) != k + 1:
            raise ValueError("Expected 1..15 proposals and K + 1 target rows")
        if draft_mode not in (0, 1) or any(not 0 <= int(t) < self.vocab_size for t in proposals):
            raise ValueError("Invalid draft mode or proposal")
        cfg, margin = self._sample_cfg(k + 1, temp, top_p, top_k, min_p)
        u32, f32 = ctypes.c_uint32, ctypes.c_float
        props = (u32 * k)(*map(int, proposals))
        if u_accept is not None and len(u_accept) != k:
            raise ValueError("Expected K acceptance draws")
        draws = (f32 * k)(*map(float, u_accept)) if u_accept is not None else None
        sel = cnt = None
        qids, qprobs = LamqPtrView(), LamqPtrView()
        pinned: list[Any] = []
        if draft_mode:
            if draft_q_sel is None or draft_q_cnt is None or len(draft_q_sel) != k or len(draft_q_cnt) != k:
                raise ValueError("Expected K sparse proposal probabilities and counts")
            sel = (f32 * k)(*map(float, draft_q_sel))
            cnt = (u32 * k)(*map(int, draft_q_cnt))
            if draft_q_ids is None or draft_q_probs is None:
                raise ValueError("Sparse drafts require token IDs and probabilities")
            if not 0 < draft_q_stride <= 0xFFFFFFFF or max(cnt) > draft_q_stride:
                raise ValueError("Invalid sparse draft stride or count")

            def sparse_view(values: Any, dtype: Any) -> LamqPtrView:
                if isinstance(values, LamqPtrView):
                    view = values
                elif isinstance(values, mx.array):
                    view = _pin_contig(values, pinned, dtype=mx.uint32 if dtype == np.uint32 else mx.float32)
                else:
                    view = _pin_contig(np.ascontiguousarray(values, dtype=dtype), pinned)
                if not view.ptr or view.nbytes < ((k - 1) * draft_q_stride + cnt[-1]) * 4:
                    raise ValueError("Sparse draft buffer is too small")
                return view

            qids = sparse_view(draft_q_ids, np.uint32)
            qprobs = sparse_view(draft_q_probs, np.float32)

        _, tapped, ids = self._run_chunk(
            token_ids, cache, logits_mode=2, compute_argmax=temp <= 0, save_rollback=save_rollback,
            capture_layers=capture_layers, tap_layout=tap_layout, keep_taps_on_gpu=keep_taps_on_gpu,
            tree_mask=tree_mask, tree_pos_offsets=tree_pos_offsets,
            keep_logits_on_gpu=True, cert_log_margin=margin,
        )
        if ids:
            matches = next((i for i in range(k) if ids[i] != props[i]), k)
            return matches, ids[matches], tapped
        matches, token = u32(), u32()
        rc = self._lib.glimmer_engine_verify_io_logits(
            self.handle, ctypes.byref(cfg), k, props, sel, draft_mode, cnt, draft_q_stride,
            qids, qprobs, draws, u_final, ctypes.byref(matches), ctypes.byref(token),
        )
        if rc:
            raise RuntimeError(f"glimmer_engine_verify_io_logits failed (rc={rc})")
        return matches.value, token.value, tapped

    def verify_block(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        capture_layers: Sequence[int] | None = None,
        save_rollback: bool = True,
        logits_out: mx.array | None = None,
        tapped_out: mx.array | None = None,
        tree_mask: Sequence[int] | None = None,
        tree_pos_offsets: Sequence[int] | None = None,
        keep_taps_on_gpu: bool = False,
        tap_layout: int = 0,
    ) -> tuple[mx.array, dict[int, mx.array] | None]:
        """Execute multi-token (`T=1..16`, auto-chunked if `>16`) causal verification in a single CB.

        Advances `cache.offset += len(token_ids)` and returns `(logits [1, T, V], tapped_dict_or_None)`.
        """
        toks = [int(t) for t in token_ids]
        if not toks:
            raise ValueError("verify_block requires at least 1 token_id")
        if len(toks) <= 16:
            logits, tapped, _ = self._run_chunk(
                toks,
                cache,
                logits_mode=2,
                capture_layers=capture_layers,
                save_rollback=save_rollback,
                logits_out=logits_out,
                tapped_out=tapped_out,
                tree_mask=tree_mask, tree_pos_offsets=tree_pos_offsets,
                keep_taps_on_gpu=keep_taps_on_gpu, tap_layout=tap_layout,
            )
            assert logits is not None
            return logits, tapped

        if tree_mask is not None or tree_pos_offsets is not None or keep_taps_on_gpu:
            raise ValueError("Tree verification and resident taps require a single block of at most 16 tokens")
        # Chunk >16 blocks transparently
        lg_parts: list[mx.array] = []
        tap_parts: dict[int, list[mx.array]] = {}
        for off in range(0, len(toks), 16):
            sub = toks[off : off + 16]
            lg, tp, _ = self._run_chunk(
                sub,
                cache,
                logits_mode=2,
                capture_layers=capture_layers,
                save_rollback=False,
            )
            assert lg is not None
            lg_parts.append(lg)
            if tp is not None:
                for li, arr in tp.items():
                    tap_parts.setdefault(li, []).append(arr)
        out_lg = mx.concatenate(lg_parts, axis=1)
        out_tp = {li: mx.concatenate(vs, axis=1) for li, vs in tap_parts.items()} if tap_parts else None
        return out_lg, out_tp

    def rollback(self, cache: Any, n_keep: int, start_pos: int) -> None:
        """Restore SWA ring slots overwritten during the previous `verify_block` and reset `cache.offset`."""
        self.bind_cache(cache, min_needed=max(start_pos + max(n_keep, 1), 1))
        assert self._cache_desc is not None
        rc = self._lib.glimmer_engine_rollback(
            self.handle,
            ctypes.byref(self._cache_desc),
            int(n_keep),
            int(start_pos),
        )
        if rc != 0:
            raise RuntimeError(f"glimmer_engine_rollback failed (rc={rc})")
        cache.offset = int(start_pos) + int(n_keep)

    def invalidate_cache(self) -> None:
        if self._eng is not None:
            self._lib.glimmer_engine_invalidate_cache(self._eng)
        self._bound_cache_key = None
        self._cache_desc = None
        self._cache_view_arrays = ()
        self._registered_cache_buffers = 0

    def suspend_residency(self) -> None:
        """Detach Metal 4 residency sets before MLX prefill wired scope."""
        if self._eng is not None:
            self._lib.glimmer_engine_suspend_residency(self._eng)
        self._bound_cache_key = None
        self._cache_desc = None
        self._cache_view_arrays = ()
        self._registered_cache_buffers = 0

    def close(self) -> None:
        if self._eng is not None:
            self._lib.glimmer_engine_destroy(self._eng)
            self._eng = None
        self._pinned_arrays.clear()
        self._cache_view_arrays = ()
        self._registered_cache_buffers = 0
        self._cache_desc = None
        self._bound_cache_key = None
        self._model_ref = None
        self._embed_module = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
