"""Pure Objective-C++ / Metal 4 single-CB decode engine for Muse Glimmer 1.5.

Zero-copy wraps MLX unified-memory weight and KV cache buffers via
`newBufferWithBytesNoCopy:` and runs all decoder layers, final RMSNorm, LM head,
and logit softcapping in a single Metal 4 command buffer (`T=1` decode and
`T=2..16` DFlash-2 block verification).
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from ...common.native_metal import (
    NATIVE_METAL_DIR,
    LamqPtrView,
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

_BITS_TO_LIN_KIND = {
    8: GLIMMER_LIN_Q8,
    6: GLIMMER_LIN_Q6,
    5: GLIMMER_LIN_Q5,
    4: GLIMMER_LIN_Q4,
}


class GlimmerLinearDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("M", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("aux", ctypes.c_uint32),
        ("aux2", ctypes.c_uint32),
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
    ]


_GLIMMER_LIB: ctypes.CDLL | None = None


def _linear_is_native_supported(lin: Any | None) -> bool:
    if lin is None:
        return True
    mode = getattr(lin, "mode", None)
    if mode is None:
        return True
    if mode in ("bf16", "zp16", "bf12", "cert4p1", "cert5p1"):
        return True
    if mode == "affine":
        return int(getattr(lin, "bits", 0)) in _BITS_TO_LIN_KIND
    if mode == "stq":
        # Native Metal 4 `lamq_stq_gemv_*` expects 4D tiled Sushi `[OP, IT, 2, N/2]` trellis layout.
        trellis = getattr(lin, "trellis", None)
        if trellis is None:
            trellis = getattr(lin, "stq_codes", None)
        return trellis is not None and int(getattr(trellis, "ndim", 0)) == 4
    return False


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
        if hd not in (64, 128, 256):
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
            if embed_mod is None or not hasattr(embed_mod, "weight"):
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
    lib.glimmer_engine_has_kernel.argtypes = [vp, cp]
    lib.glimmer_engine_has_kernel.restype = i32
    lib.glimmer_engine_last_gpu_ms.argtypes = [vp]
    lib.glimmer_engine_last_gpu_ms.restype = ctypes.c_double
    lib.glimmer_engine_invalidate_cache.argtypes = [vp]
    lib.glimmer_engine_invalidate_cache.restype = None
    lib.glimmer_engine_suspend_residency.argtypes = [vp]
    lib.glimmer_engine_suspend_residency.restype = None
    lib.glimmer_engine_bind_model.argtypes = [vp, ctypes.POINTER(GlimmerModelDesc)]
    lib.glimmer_engine_bind_model.restype = i32
    lib.glimmer_engine_forward.argtypes = [vp, ctypes.POINTER(GlimmerCacheDesc), ctypes.POINTER(GlimmerForwardArgs)]
    lib.glimmer_engine_forward.restype = i32
    lib.glimmer_engine_rollback.argtypes = [vp, ctypes.POINTER(GlimmerCacheDesc), u32, u32]
    lib.glimmer_engine_rollback.restype = i32
    lib.glimmer_engine_io_logits_ptr.argtypes = [vp]
    lib.glimmer_engine_io_logits_ptr.restype = vp
    lib.glimmer_engine_io_tapped_ptr.argtypes = [vp, u32]
    lib.glimmer_engine_io_tapped_ptr.restype = vp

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


def _pin_contig(arr: mx.array | None, pinned: list[Any], *, dtype: mx.Dtype | None = None) -> LamqPtrView:
    """Evaluate, ensure contiguity (and optional dtype), retain reference, and return zero-copy ptr view."""
    if arr is None or arr.size == 0:
        return LamqPtrView(0, 0)
    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype)
    arr = mx.contiguous(arr)
    mx.eval(arr)
    pinned.append(arr)
    return mx_ptr_view(arr)


def build_linear_desc(lin: Any | None, pinned: list[Any]) -> GlimmerLinearDesc:
    """Convert any supported Glimmer/MLX linear module into a zero-copy `GlimmerLinearDesc`."""
    desc = GlimmerLinearDesc()
    if lin is None:
        desc.kind = GLIMMER_LIN_NONE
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
            if w.dtype == mx.float16:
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
            desc.w1 = _pin_contig(lin.scales, pinned, dtype=mx.bfloat16)
            desc.w2 = _pin_contig(lin.biases, pinned, dtype=mx.bfloat16)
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
            is_5p1 = (mode == "cert5p1") or (int(getattr(lin, "bits", 6)) == 6)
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
            desc.w2 = _pin_contig(sc, pinned, dtype=mx.bfloat16 if affine_mode else mx.float16)
            if affine_mode:
                desc.w3 = _pin_contig(bi, pinned, dtype=mx.bfloat16)
            if book is not None:
                desc.w4 = _pin_contig(book, pinned, dtype=mx.float16)
            if r2 is not None:
                desc.w5 = _pin_contig(r2, pinned, dtype=mx.float16)
            if signs is not None:
                desc.w6 = _pin_contig(signs, pinned, dtype=mx.float32)
            return desc
        if mode == "stq":
            desc.kind = GLIMMER_LIN_STQ
            desc.aux = int(getattr(lin, "bits", 4))
            codes = getattr(lin, "trellis", None)
            if codes is None:
                codes = lin.stq_codes
            op_dim = int(codes.shape[0]) if codes.ndim >= 2 else (((m + 127) // 128) * 4)
            it_dim = int(codes.shape[1]) if codes.ndim >= 2 else (((k + 127) // 128) * 8)
            desc.aux2 = ((op_dim & 0xFFFF) << 16) | (it_dim & 0xFFFF)
            desc.w0 = _pin_contig(codes, pinned)
            scales = getattr(lin, "scales", None)
            if scales is not None:
                desc.w1 = _pin_contig(scales, pinned)
            su = getattr(lin, "suh", None)
            if su is None:
                su = getattr(lin, "su", None)
            sv = getattr(lin, "svh", None)
            if sv is None:
                sv = getattr(lin, "sv", None)
            if su is not None:
                desc.w2 = _pin_contig(su, pinned, dtype=mx.float16)
            if sv is not None:
                desc.w3 = _pin_contig(sv, pinned, dtype=mx.float16)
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
        desc.K = int(getattr(lin, "n", int(lin.sc.shape[1]) * 64))
        desc.aux = 64
        desc.w0 = _pin_contig(lin.wq, pinned, dtype=mx.uint32)
        desc.w1 = _pin_contig(lin.sc, pinned, dtype=mx.bfloat16)
        desc.w2 = _pin_contig(lin.bi, pinned, dtype=mx.bfloat16)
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
        desc.w1 = _pin_contig(lin.scales, pinned, dtype=mx.bfloat16)
        desc.w2 = _pin_contig(lin.biases, pinned, dtype=mx.bfloat16)
        return desc

    # 6. Standard `mlx.nn.Linear` / `mlx.nn.Embedding` (dense weight `[M, K]`)
    if hasattr(lin, "weight"):
        w = lin.weight
        desc.M = int(w.shape[0])
        desc.K = int(w.shape[1])
        if w.dtype == mx.float16:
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
    ) -> None:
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

        common_src = (NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_bytes()
        glimmer_src = (GLIMMER_NATIVE_DIR / "glimmer_kernels.metal").read_bytes()
        h = hashlib.sha256()
        h.update(common_src)
        h.update(glimmer_src)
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
    def supports_metal4(self) -> bool:
        return bool(self._lib.glimmer_engine_supports_metal4(self.handle))

    @property
    def last_gpu_ms(self) -> float:
        return float(self._lib.glimmer_engine_last_gpu_ms(self.handle))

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
        softcap = float(getattr(cfg, "final_logit_softcapping", 20.0))
        layer_types = list(getattr(cfg, "layer_types", None) or [])
        layer_rope_theta = list(getattr(cfg, "layer_rope_theta", None) or [])
        default_rope_theta = float(getattr(cfg, "rope_theta", 500000.0))

        pinned: list[Any] = []
        layer_descs = (GlimmerLayerDesc * n_layers)()
        is_sliding_list: list[bool] = []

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
            norm_f32 = any(w.dtype == mx.float32 for w in (in_w, pa_w, pf_w, pof_w))
            norm_dt = mx.float32 if norm_f32 else mx.bfloat16

            ld = layer_descs[li]
            ld.layer_idx = li
            ld.is_sliding = 1 if is_sl else 0
            ld.use_rope = 1 if use_rope else 0
            ld.rope_theta = r_theta
            ld.norm_w_is_f32 = 1 if norm_f32 else 0
            ld.input_ln_w = _pin_contig(in_w, pinned, dtype=norm_dt)
            ld.post_attn_ln_w = _pin_contig(pa_w, pinned, dtype=norm_dt)
            ld.pre_ffn_ln_w = _pin_contig(pf_w, pinned, dtype=norm_dt)
            ld.post_ffn_ln_w = _pin_contig(pof_w, pinned, dtype=norm_dt)

            qkvg = getattr(attn, "qkvg_proj", None)
            if qkvg is not None:
                ld.qkvg_proj = build_linear_desc(qkvg, pinned)
            else:
                ld.qkvg_proj.kind = GLIMMER_LIN_NONE
                ld.q_proj = build_linear_desc(attn.q_proj, pinned)
                ld.k_proj = build_linear_desc(attn.k_proj, pinned)
                ld.v_proj = build_linear_desc(attn.v_proj, pinned)
                ld.gate_proj = build_linear_desc(attn.gate_proj, pinned)
            ld.o_proj = build_linear_desc(attn.o_proj, pinned)

            gu = getattr(mlp, "gate_up_proj", None)
            if gu is not None:
                ld.gate_up_proj = build_linear_desc(gu, pinned)
            else:
                ld.gate_up_proj.kind = GLIMMER_LIN_NONE
                ld.mlp_gate_proj = build_linear_desc(mlp.gate_proj, pinned)
                ld.mlp_up_proj = build_linear_desc(mlp.up_proj, pinned)
            ld.down_proj = build_linear_desc(mlp.down_proj, pinned)

        # Embedding table (zero-copy GPU table if dense BF16/FP32 Embedding; mmap HotEmbed stays on host!)
        embed_mod = getattr(model, "embed_tokens", None) or getattr(inner, "embed_tokens", None)
        has_gpu_embed = False
        embed_view = LamqPtrView(0, 0)
        if embed_mod is not None and not hasattr(embed_mod, "lookup_mlx") and hasattr(embed_mod, "weight") and not hasattr(embed_mod, "scales"):
            embed_view = _pin_contig(embed_mod.weight, pinned, dtype=mx.bfloat16)
            has_gpu_embed = True

        # Final standard RMSNorm
        final_norm_mod = getattr(model, "norm", None) or getattr(inner, "norm", None)
        fn_w = final_norm_mod.weight
        fn_is_f32 = fn_w.dtype == mx.float32
        fn_view = _pin_contig(fn_w, pinned, dtype=mx.float32 if fn_is_f32 else mx.bfloat16)

        # LM head (supports tie_word_embeddings)
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        lm_mod = getattr(model, "lm_head", None)
        if lm_mod is None and tie_emb:
            lm_mod = embed_mod
        lm_desc = build_linear_desc(lm_mod, pinned) if lm_mod is not None else GlimmerLinearDesc()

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
        mdesc.final_norm_w_is_f32 = 1 if fn_is_f32 else 0
        mdesc.lm_head = lm_desc
        mdesc.layers = layer_descs

        rc = self._lib.glimmer_engine_bind_model(self.handle, ctypes.byref(mdesc))
        if rc != 0:
            raise RuntimeError(f"glimmer_engine_bind_model failed (rc={rc})")

        self._pinned_arrays = pinned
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
        self._bound_cache_key = None
        self._cache_desc = None

    def sync_from_mlx_cache(self, cache: Any) -> None:
        """Synchronize after MLX prefill before running native Metal 4 decode."""
        to_eval: list[mx.array] = []
        for li in range(self.num_layers):
            if self.layer_is_sliding[li]:
                k = cache.swa_k.get(li) if isinstance(cache.swa_k, dict) else cache.swa_k[li]
                v = cache.swa_v.get(li) if isinstance(cache.swa_v, dict) else cache.swa_v[li]
                if k is not None:
                    to_eval.append(k)
                if v is not None:
                    to_eval.append(v)
            else:
                k = cache.global_k.get(li) if isinstance(cache.global_k, dict) else cache.global_k[li]
                v = cache.global_v.get(li) if isinstance(cache.global_v, dict) else cache.global_v[li]
                if k is not None:
                    to_eval.append(k)
                if v is not None:
                    to_eval.append(v)
                if int(getattr(cache, "global_bits", 0)) != 0:
                    for attr in ("global_k_scale", "global_k_bias", "global_v_scale", "global_v_bias"):
                        d = getattr(cache, attr)
                        arr = d.get(li) if isinstance(d, dict) else d[li]
                        if arr is not None:
                            to_eval.append(arr)
        if to_eval:
            mx.eval(*to_eval)
        self._bound_cache_key = None
        self.bind_cache(cache)

    def bind_cache(self, cache: Any, *, min_needed: int | None = None) -> None:
        """Zero-copy bind a `GlimmerKVCache` into the native Metal 4 engine."""
        needed = int(min_needed) if min_needed is not None else max(int(getattr(cache, "offset", 0)) + 16, 1)
        if hasattr(cache, "ensure_allocated"):
            cache.ensure_allocated(needed, batch_size=1, dtype=mx.bfloat16)
        elif hasattr(cache, "ensure_global_capacity"):
            cache.ensure_global_capacity(needed)

        alloc_gen = int(getattr(cache, "alloc_gen", 0))
        key = (id(cache), alloc_gen)
        if self._bound_cache_key == key and self._cache_desc is not None:
            return

        # Re-binding a new or grown cache releases stale dynamic residency entries
        if self._bound_cache_key is not None:
            self._lib.glimmer_engine_invalidate_cache(self.handle)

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

        to_eval: list[mx.array] = []
        refs: list[mx.array] = []

        def _get_layer(container: Any, li: int) -> mx.array:
            return container[li]

        for li in range(n):
            if self.layer_is_sliding[li]:
                k = _get_layer(cache.swa_k, li)
                v = _get_layer(cache.swa_v, li)
                if k.dtype != mx.bfloat16:
                    k = k.astype(mx.bfloat16)
                    cache.swa_k[li] = k
                if v.dtype != mx.bfloat16:
                    v = v.astype(mx.bfloat16)
                    cache.swa_v[li] = v
                to_eval.extend((k, v))
                refs.extend((k, v))
            else:
                k = _get_layer(cache.global_k, li)
                v = _get_layer(cache.global_v, li)
                if g_bits == 0 and k.dtype != mx.bfloat16:
                    k = k.astype(mx.bfloat16)
                    cache.global_k[li] = k
                if g_bits == 0 and v.dtype != mx.bfloat16:
                    v = v.astype(mx.bfloat16)
                    cache.global_v[li] = v
                g_cap = max(g_cap, int(k.shape[2]))
                to_eval.extend((k, v))
                refs.extend((k, v))
                if g_bits != 0:
                    ks = _get_layer(cache.global_k_scale, li)
                    kb = _get_layer(cache.global_k_bias, li)
                    vs = _get_layer(cache.global_v_scale, li)
                    vb = _get_layer(cache.global_v_bias, li)
                    to_eval.extend((ks, kb, vs, vb))
                    refs.extend((ks, kb, vs, vb))

        if to_eval:
            mx.eval(*to_eval)

        for li in range(n):
            if self.layer_is_sliding[li]:
                kc_arr[li] = mx_ptr_view(_get_layer(cache.swa_k, li))
                vc_arr[li] = mx_ptr_view(_get_layer(cache.swa_v, li))
            else:
                kc_arr[li] = mx_ptr_view(_get_layer(cache.global_k, li))
                vc_arr[li] = mx_ptr_view(_get_layer(cache.global_v, li))
                if g_bits != 0:
                    ks_arr[li] = mx_ptr_view(_get_layer(cache.global_k_scale, li))
                    kb_arr[li] = mx_ptr_view(_get_layer(cache.global_k_bias, li))
                    vs_arr[li] = mx_ptr_view(_get_layer(cache.global_v_scale, li))
                    vb_arr[li] = mx_ptr_view(_get_layer(cache.global_v_bias, li))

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
        self._cache_view_arrays = (kc_arr, ks_arr, kb_arr, vc_arr, vs_arr, vb_arr, refs)
        self._bound_cache_key = key

    def _prepare_embeddings(self, token_ids: Sequence[int]) -> tuple[bool, Any, mx.array | None]:
        """Resolve embeddings for `token_ids`.

        Returns `(use_x_emb, cpu_bytes_buf_or_None, dev_mx_arr_or_None)`:
          - GPU `nn.Embedding`: `(False, None, None)` -> zero-MLX-eval GPU gather inside CB
          - Host mmap `HotEmbedTable`: `(True, bytes_or_np_u16, None)` -> zero-GPU-RAM copy
          - Fallback `nn.QuantizedEmbedding` / custom: `(True, None, mx_bf16)`
        """
        if self._has_gpu_embed:
            return False, None, None
        emb = self._embed_module
        if emb is None:
            raise RuntimeError("No embedding module bound on GlimmerNativeDecodeEngine")

        # Fast host-mmap path (`HotEmbedTable.lookup_np` or raw mmap bytes) without mx.eval!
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
            mx.eval(logits_out)
            keepalive.append(logits_out)
            args.logits_out = mx_ptr_view(logits_out)

        if tapped_out is not None and sorted_taps:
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

        # Materialize logits output
        out_logits: mx.array | None = None
        n_lg_rows = 0 if logits_mode == 0 else (1 if logits_mode == 1 else T)
        if n_lg_rows > 0:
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
        if sorted_taps:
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

    def step_argmax(self, token_id: int, cache: Any) -> int:
        """Execute 1-token greedy decode step with in-CB GPU argmax (no full logits copy)."""
        _, _, argmax_ids = self._run_chunk(
            [int(token_id)],
            cache,
            logits_mode=1,
            compute_argmax=True,
        )
        return argmax_ids[0]

    def verify_block(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        capture_layers: Sequence[int] | None = None,
        save_rollback: bool = True,
        logits_out: mx.array | None = None,
        tapped_out: mx.array | None = None,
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
            )
            assert logits is not None
            return logits, tapped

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

    def suspend_residency(self) -> None:
        """Detach Metal 4 residency sets before MLX prefill wired scope."""
        if self._eng is not None:
            self._lib.glimmer_engine_suspend_residency(self._eng)
        self._bound_cache_key = None
        self._cache_desc = None
        self._cache_view_arrays = ()

    def close(self) -> None:
        if self._eng is not None:
            self._lib.glimmer_engine_destroy(self._eng)
            self._eng = None
        self._pinned_arrays.clear()
        self._cache_view_arrays = ()
        self._cache_desc = None
        self._bound_cache_key = None
        self._model_ref = None
        self._embed_module = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
