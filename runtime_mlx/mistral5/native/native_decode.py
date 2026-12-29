"""Pure Objective-C++ / Metal 4 native decode bridges for Mistral 5 Nano.

Provides two zero-copy Apple Silicon native Metal 4 engines sharing ONLY
`runtime_mlx/common/native_metal/` (zero dependency on `qwen4/` or `legacy/`):
  - `Mistral5NativeMtpEngine`: 1-CB pinned 1-layer `mtp_rtr2` drafter + `HotEmbedCache`
    + `DraftHead` (65K `Cert5p1LM6` / `lm6` / `Q6`/`Q8` / `BF16`) + `kv_only_step`.
  - `Mistral5NativeTargetEngine`: 40-block pipelined target decoder driving C11
    `FastArenaRing` directly in Objective-C++ with 0-bubble Split-MoE NVMe overlap,
    O(1) GDP rank-3 delta journal/rollback, and optional fused 262K `lm_head` + argmax.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any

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
from .. import metal_kernels as metal
from ..cache import next_cache_capacity

M5_NATIVE_DIR = Path(__file__).resolve().parent

M5_LIN_NONE = 0
M5_LIN_BF16 = 1
M5_LIN_Q8 = 2
M5_LIN_Q6 = 3
M5_LIN_Q4 = 4
M5_LIN_BF12 = 5
M5_LIN_LM6 = 6
M5_LIN_CERT5P1 = 7
M5_LIN_LM6_RAW = 8


class M5LinearDesc(ctypes.Structure):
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


class M5MtpDesc(ctypes.Structure):
    _fields_ = [
        ("dim", ctypes.c_uint32),
        ("heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("index_heads", ctypes.c_uint32),
        ("index_dim", ctypes.c_uint32),
        ("index_topk", ctypes.c_uint32),
        ("experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("latent", ctypes.c_uint32),
        ("expert_hidden", ctypes.c_uint32),
        ("fp8_kv", ctypes.c_int32),
        ("fp8_index", ctypes.c_int32),
        ("norm_eps", ctypes.c_float),
        ("index_eps", ctypes.c_float),
        ("mtp_norm_e", LamqPtrView),
        ("mtp_norm_h", LamqPtrView),
        ("mtp_linear", M5LinearDesc),
        ("mtp_norm", LamqPtrView),
        ("attn_norm", LamqPtrView),
        ("wq", M5LinearDesc),
        ("kv", M5LinearDesc),
        ("wk", M5LinearDesc),
        ("wv", M5LinearDesc),
        ("wo", M5LinearDesc),
        ("idx_k_norm_w", LamqPtrView),
        ("idx_k_norm_b", LamqPtrView),
        ("idx_q_norm_w", LamqPtrView),
        ("idx_q_norm_b", LamqPtrView),
        ("idx_wk", M5LinearDesc),
        ("idx_wq_b", M5LinearDesc),
        ("idx_weights_proj", LamqPtrView),
        ("shortcut_pre_norm", LamqPtrView),
        ("gate", M5LinearDesc),
        ("router_biases", LamqPtrView),
        ("down_proj", M5LinearDesc),
        ("routed_norm", LamqPtrView),
        ("up_proj", M5LinearDesc),
        ("ffn_norm", LamqPtrView),
        ("sh_w1", M5LinearDesc),
        ("sh_w2", M5LinearDesc),
        ("expert_is_mxfp4", ctypes.c_int32),
        ("expert_bank_file_backed", ctypes.c_uint32),
        ("expert_bank", LamqPtrView),
        ("fiber128_rtr2", LamqPtrView),
        ("signs_768", LamqPtrView),
        ("signs_4096", LamqPtrView),
        ("hot_embed_rows", ctypes.c_uint32),
        ("hot_embed_file_backed", ctypes.c_uint32),
        ("hot_embed_table", LamqPtrView),
        ("draft_vocab_size", ctypes.c_uint32),
        ("draft_head", M5LinearDesc),
        ("full_lm_head", M5LinearDesc),
    ]


class M5DsaCacheViews(ctypes.Structure):
    _fields_ = [
        ("k", LamqPtrView),
        ("k_scale", LamqPtrView),
        ("v", LamqPtrView),
        ("v_scale", LamqPtrView),
        ("ik", LamqPtrView),
        ("ik_scale", LamqPtrView),
        ("cap", ctypes.c_uint32),
    ]


class M5TargetBlockDesc(ctypes.Structure):
    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("is_dsa", ctypes.c_int32),
        ("ffn_kind", ctypes.c_int32),
        ("arena_layer_idx", ctypes.c_int32),
        ("next_moe_block", ctypes.c_int32),
        ("la_only_block", ctypes.c_int32),
        ("attn_reader", LamqPtrView),
        ("attn_norm", LamqPtrView),
        ("attn_write_w", LamqPtrView),
        ("attn_keep_w", LamqPtrView),
        ("gdp_qkv_gate", M5LinearDesc),
        ("gdp_wq", M5LinearDesc),
        ("gdp_wk", M5LinearDesc),
        ("gdp_wv", M5LinearDesc),
        ("gdp_wo_gate", M5LinearDesc),
        ("gdp_decay_beta", M5LinearDesc),
        ("gdp_w_decay", M5LinearDesc),
        ("gdp_w_beta", M5LinearDesc),
        ("gdp_wo", M5LinearDesc),
        ("gdp_conv", LamqPtrView),
        ("gdp_a_log", LamqPtrView),
        ("gdp_dt_bias", LamqPtrView),
        ("gdp_o_norm", LamqPtrView),
        ("dsa_wq", M5LinearDesc),
        ("dsa_kv", M5LinearDesc),
        ("dsa_wk", M5LinearDesc),
        ("dsa_wv", M5LinearDesc),
        ("dsa_wo", M5LinearDesc),
        ("idx_k_norm_w", LamqPtrView),
        ("idx_k_norm_b", LamqPtrView),
        ("idx_q_norm_w", LamqPtrView),
        ("idx_q_norm_b", LamqPtrView),
        ("idx_wk", M5LinearDesc),
        ("idx_wq_b", M5LinearDesc),
        ("idx_weights_proj", LamqPtrView),
        ("dense_reader", LamqPtrView),
        ("dense_norm", LamqPtrView),
        ("dense_write_w", LamqPtrView),
        ("dense_keep_w", LamqPtrView),
        ("dense_w1", M5LinearDesc),
        ("dense_w2", M5LinearDesc),
        ("sc_reader", LamqPtrView),
        ("sc_pre_norm", LamqPtrView),
        ("gate", M5LinearDesc),
        ("router_biases", LamqPtrView),
        ("down_proj", M5LinearDesc),
        ("routed_norm", LamqPtrView),
        ("up_proj", M5LinearDesc),
        ("ffn_reader", LamqPtrView),
        ("ffn_norm", LamqPtrView),
        ("ffn_write_w", LamqPtrView),
        ("ffn_keep_w", LamqPtrView),
        ("sh_w1", M5LinearDesc),
        ("sh_w2", M5LinearDesc),
        ("res_slab_file_backed", ctypes.c_uint32),
        ("res_slab", LamqPtrView),
        ("res_blocks", LamqPtrView),
        ("res_rates", LamqPtrView),
    ]


class M5TargetDesc(ctypes.Structure):
    _fields_ = [
        ("dim", ctypes.c_uint32),
        ("streams", ctypes.c_uint32),
        ("heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("linear_heads", ctypes.c_uint32),
        ("index_heads", ctypes.c_uint32),
        ("index_dim", ctypes.c_uint32),
        ("index_topk", ctypes.c_uint32),
        ("experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("latent", ctypes.c_uint32),
        ("expert_hidden", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("fp8_kv", ctypes.c_int32),
        ("fp8_index", ctypes.c_int32),
        ("norm_eps", ctypes.c_float),
        ("index_eps", ctypes.c_float),
        ("n_blocks", ctypes.c_uint32),
        ("blocks", ctypes.POINTER(M5TargetBlockDesc)),
        ("readout_reader", LamqPtrView),
        ("final_norm", LamqPtrView),
        ("mixed_books", LamqPtrView),
        ("mixed_shifts", LamqPtrView),
        ("fiber128_shared", LamqPtrView),
        ("fiber128_r1", LamqPtrView),
        ("signs_768", LamqPtrView),
        ("signs_4096", LamqPtrView),
        ("lm_head", M5LinearDesc),
        ("hot_embed_rows", ctypes.c_uint32),
        ("hot_embed_file_backed", ctypes.c_uint32),
        ("hot_embed_table", LamqPtrView),
    ]


class M5GdpCacheViews(ctypes.Structure):
    _fields_ = [
        ("window", LamqPtrView),
        ("state", LamqPtrView),
    ]


class M5TargetRunState(ctypes.Structure):
    _fields_ = [
        ("gdp_caches", ctypes.POINTER(M5GdpCacheViews)),
        ("dsa_caches", ctypes.POINTER(M5DsaCacheViews)),
        ("n_blocks", ctypes.c_uint32),
        ("pos", ctypes.c_uint32),
        ("save_delta", ctypes.c_int32),
        ("arena_slab", LamqPtrView),
        ("arena_ring_ptr", ctypes.c_void_p),
        ("arena_lib_handle", ctypes.c_void_p),
        ("use_lookahead", ctypes.c_int32),
        ("use_c_pred", ctypes.c_int32),
        ("has_mrsp", ctypes.c_int32),
        ("mrsp_tau", ctypes.c_float),
        ("mrsp_probs", ctypes.c_float * 16),
        ("cert_allow_prune", ctypes.c_int32),
        ("cert_log_margin", ctypes.c_float),
        ("extra_seeds", ctypes.c_int32 * 8),
        ("is_tree", ctypes.c_int32),
        ("tree_parents", ctypes.c_int8 * 8),
        ("tree_child_counts", ctypes.c_uint8 * 8),
        ("tree_mask", ctypes.c_uint16 * 8),
        ("use_hot_embed", ctypes.c_int32),
        ("token_ids", ctypes.c_uint32 * 8),
    ]


class M5NativeHiddenRef:
    """Zero-MLX-eval view into `M5TargetEngine`'s StorageModeShared ping-pong BF16 `h_out` slot."""

    __slots__ = ("ptr", "n_rows", "dim", "_owner")

    def __init__(self, ptr: int, n_rows: int, dim: int, owner: Any = None) -> None:
        self.ptr = int(ptr)
        self.n_rows = int(n_rows)
        self.dim = int(dim)
        self._owner = owner

    @property
    def shape(self) -> tuple[int, int, int]:
        return (1, self.n_rows, self.dim)

    def ptr_view(self) -> LamqPtrView:
        return LamqPtrView(self.ptr, self.n_rows * self.dim * 2)

    def __getitem__(self, key: Any) -> "M5NativeHiddenRef":
        if isinstance(key, tuple) and len(key) >= 2 and isinstance(key[1], slice):
            start, stop, step = key[1].indices(self.n_rows)
            if step == 1:
                return M5NativeHiddenRef(
                    self.ptr + start * self.dim * 2, max(0, stop - start), self.dim, self._owner
                )
        return self.to_mx()[key]

    def gather_rows(self, indices: list[int]) -> "M5NativeHiddenRef":
        arr = np.empty((len(indices), self.dim), dtype=np.uint16)
        row_b = self.dim * 2
        src = np.ctypeslib.as_array((ctypes.c_uint16 * (self.n_rows * self.dim)).from_address(self.ptr)).reshape(
            self.n_rows, self.dim
        )
        for out_i, r_i in enumerate(indices):
            arr[out_i] = src[int(r_i)]
        return M5NativeHiddenRef(int(arr.ctypes.data), len(indices), self.dim, arr)

    def concat(self, other: Any) -> "M5NativeHiddenRef":
        a_np = np.ctypeslib.as_array((ctypes.c_uint16 * (self.n_rows * self.dim)).from_address(self.ptr)).reshape(
            self.n_rows, self.dim
        )
        if isinstance(other, M5NativeHiddenRef):
            b_np = np.ctypeslib.as_array((ctypes.c_uint16 * (other.n_rows * other.dim)).from_address(other.ptr)).reshape(
                other.n_rows, other.dim
            )
        else:
            b_mx = mx.contiguous(other.astype(mx.bfloat16))
            mx.eval(b_mx)
            b_np = np.asarray(b_mx.view(mx.uint16)).reshape(-1, self.dim)
        cat = np.ascontiguousarray(np.concatenate([a_np, b_np], axis=0))
        return M5NativeHiddenRef(int(cat.ctypes.data), int(cat.shape[0]), self.dim, cat)

    def to_mx(self) -> mx.array:
        u16 = np.ctypeslib.as_array((ctypes.c_uint16 * (self.n_rows * self.dim)).from_address(self.ptr)).copy()
        return mx.array(u16.reshape(1, self.n_rows, self.dim)).view(mx.bfloat16)


_M5_LIB: ctypes.CDLL | None = None
_M5_TRIED = False


def mistral5_native_enabled() -> bool:
    """Return True if the pure Objective-C++ / Metal 4 Mistral 5 Nano runtime is enabled."""
    if not native_metal_enabled():
        return False
    raw = os.environ.get("LAMQ_M5_NATIVE_METAL", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def load_m5_metal_lib() -> ctypes.CDLL | None:
    """Lazily compile and load `liblamq6_mistral5_metal_<hash>.dylib`."""
    global _M5_LIB, _M5_TRIED
    if not mistral5_native_enabled():
        return None
    if _M5_TRIED:
        return _M5_LIB
    _M5_TRIED = True

    sources = [
        NATIVE_METAL_DIR / "lamq_metal_core.mm",
        M5_NATIVE_DIR / "mistral5_metal.mm",
    ]
    headers = [
        NATIVE_METAL_DIR / "lamq_metal_core.h",
        M5_NATIVE_DIR / "mistral5_metal.h",
    ]
    lib_path = compile_objc_dylib("mistral5_metal", sources, headers=headers)
    if lib_path is None:
        return None
    lib = ctypes.CDLL(str(lib_path))

    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    u32 = ctypes.c_uint32
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    u32p = ctypes.POINTER(u32)
    f32p = ctypes.POINTER(f32)

    lib.m5_mtp_create.argtypes = [cp, cp, cp, ctypes.POINTER(M5MtpDesc), cp, ctypes.c_size_t]
    lib.m5_mtp_create.restype = vp
    lib.m5_mtp_create_shared.argtypes = [cp, cp, cp, ctypes.POINTER(M5MtpDesc), vp, cp, ctypes.c_size_t]
    lib.m5_mtp_create_shared.restype = vp
    lib.m5_mtp_destroy.argtypes = [vp]
    lib.m5_mtp_destroy.restype = None
    lib.m5_mtp_invalidate_cache.argtypes = [vp]
    lib.m5_mtp_invalidate_cache.restype = None
    lib.m5_mtp_suspend_residency.argtypes = [vp]
    lib.m5_mtp_suspend_residency.restype = None
    lib.m5_mtp_release_file_residency.argtypes = [vp]
    lib.m5_mtp_release_file_residency.restype = None
    lib.m5_mtp_last_gpu_ms.argtypes = [vp]
    lib.m5_mtp_last_gpu_ms.restype = ctypes.c_double
    lib.m5_mtp_sample_scratch.argtypes = [
        vp, ctypes.POINTER(LamqSampleCfg), f32p, u32p, f32p, u32p, u32p, f32p,
    ]
    lib.m5_mtp_sample_scratch.restype = i32
    lib.m5_mtp_kv_only_step.argtypes = [
        vp, u32, u32, i32, u32p, LamqPtrView, LamqPtrView, ctypes.POINTER(M5DsaCacheViews)
    ]
    lib.m5_mtp_kv_only_step.restype = i32
    lib.m5_mtp_set_active_rows.argtypes = [vp, u32p, u32]
    lib.m5_mtp_set_active_rows.restype = i32
    lib.m5_mtp_step_fused_kv.argtypes = [
        vp, u32, u32, i32, u32p, LamqPtrView, LamqPtrView,
        ctypes.POINTER(M5DsaCacheViews), LamqPtrView,
        i32, LamqPtrView, u32p, f32p, u32, u32p, f32, f32p, f32,
    ]
    lib.m5_mtp_step_fused_kv.restype = i32
    lib.m5_mtp_step.argtypes = [
        vp, u32, u32, i32, u32, LamqPtrView, LamqPtrView,
        ctypes.POINTER(M5DsaCacheViews), LamqPtrView,
        i32, LamqPtrView, u32p, f32p, u32, u32p, f32, f32p, f32,
    ]
    lib.m5_mtp_step.restype = i32

    lib.m5_target_create.argtypes = [cp, cp, cp, ctypes.POINTER(M5TargetDesc), cp, ctypes.c_size_t]
    lib.m5_target_create.restype = vp
    lib.m5_target_destroy.argtypes = [vp]
    lib.m5_target_destroy.restype = None
    lib.m5_target_invalidate_cache.argtypes = [vp]
    lib.m5_target_invalidate_cache.restype = None
    lib.m5_target_suspend_residency.argtypes = [vp]
    lib.m5_target_suspend_residency.restype = None
    lib.m5_target_release_file_residency.argtypes = [vp]
    lib.m5_target_release_file_residency.restype = None
    lib.m5_target_sync.argtypes = [vp]
    lib.m5_target_sync.restype = None
    lib.m5_target_last_gpu_ms.argtypes = [vp]
    lib.m5_target_last_gpu_ms.restype = ctypes.c_double
    lib.m5_target_last_io_waits.argtypes = [vp]
    lib.m5_target_last_io_waits.restype = u32
    lib.m5_target_hout_ptr.argtypes = [vp]
    lib.m5_target_hout_ptr.restype = ctypes.c_uint64
    lib.m5_target_step.argtypes = [
        vp, u32, LamqPtrView, ctypes.POINTER(M5TargetRunState),
        LamqPtrView, u32p, i32, LamqPtrView, u32p,
    ]
    lib.m5_target_step.restype = i32
    lib.m5_target_commit_deltas.argtypes = [vp, u32, ctypes.POINTER(M5GdpCacheViews), u32, i32]
    lib.m5_target_commit_deltas.restype = i32
    lib.m5_target_commit_tree_path.argtypes = [
        vp, u32, u32, u32p,
        ctypes.POINTER(M5GdpCacheViews), ctypes.POINTER(M5DsaCacheViews), u32, i32,
    ]
    lib.m5_target_commit_tree_path.restype = i32
    lib.m5_target_sample_scratch.argtypes = [vp, ctypes.POINTER(LamqSampleCfg), f32p, u32p, f32p]
    lib.m5_target_sample_scratch.restype = i32
    lib.m5_target_verify_scratch.argtypes = [
        vp, ctypes.POINTER(LamqSampleCfg), u32, u32p, f32p, u32, u32p, u32,
        LamqPtrView, LamqPtrView, f32p, f32, u32p, u32p,
    ]
    lib.m5_target_verify_scratch.restype = i32

    _M5_LIB = lib
    return lib


def _metal_sources_and_archive(tag: str) -> tuple[bytes, bytes, bytes]:
    common_src = (NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_bytes()
    m5_src = (M5_NATIVE_DIR / "mistral5_kernels.metal").read_bytes()
    h = hashlib.sha256(common_src + m5_src).hexdigest()[:12]
    arch = str(cache_dir() / f"lamq6_m5_{tag}_{h}.metallib").encode("utf-8")
    return common_src, m5_src, arch


def _view(arr: mx.array, owned: list[Any], *, dtype: Any | None = None) -> LamqPtrView:
    a = arr if (dtype is None or arr.dtype == dtype) else arr.astype(dtype)
    a = mx.contiguous(a)
    mx.eval(a)
    owned.append(a)
    return mx_ptr_view(a)


def _hot_embed_view(hot_embed: Any, owned: list[Any]) -> tuple[int, LamqPtrView, bool]:
    """Keep the embedding storage alive and identify its backing for both engines."""
    if hot_embed is not None and hot_embed.num_rows > 0:
        if getattr(hot_embed, "_mm_u16", None) is not None and hasattr(hot_embed, "gpu_ptr_view"):
            owned.extend((hot_embed, hot_embed._mm_u16))
            return int(hot_embed.num_rows), hot_embed.gpu_ptr_view(), True
        if hot_embed.table is not None:
            return int(hot_embed.num_rows), _view(hot_embed.table, owned, dtype=mx.bfloat16), False
    return 0, LamqPtrView(0, 0), False


def _pack_linear_from_decoder(decoder: Any, name: str, owned: list[Any]) -> M5LinearDesc | None:
    """Zero-copy pack a named linear (`name + '.weight'`) from `_Decoder` into `M5LinearDesc`."""
    key = name + ".weight"
    rep = getattr(decoder, "repacked", {}).get(key)
    if rep is not None:
        wq, sc, bi, bits = rep
        kind = M5_LIN_Q8 if bits == 8 else (M5_LIN_Q6 if bits == 6 else M5_LIN_Q4)
        return M5LinearDesc(
            kind=kind,
            M=int(wq.shape[0]),
            K=int(sc.shape[1]) * 64,
            aux=0,
            w0=_view(wq, owned),
            w1=_view(sc, owned, dtype=mx.bfloat16),
            w2=_view(bi, owned, dtype=mx.bfloat16),
        )
    flm6 = getattr(decoder, "lm6_native", {}).get(key)
    if flm6 is not None:
        return _pack_fused_lm6(flm6, owned)
    bf12 = getattr(decoder, "bf12", {}).get(key)
    if bf12 is not None:
        return _pack_bf12(bf12, owned)
    c5 = getattr(decoder, "cert5p1", {}).get(key)
    if c5 is not None:
        return _pack_cert5p1(c5, decoder.tables["lm6"], owned)
    packed = getattr(decoder, "packed", {}).get(key)
    if packed is not None:
        rate = packed.get("rate")
        if rate == "q4_g64":
            return M5LinearDesc(
                kind=M5_LIN_Q4,
                M=int(packed["shape"][0]),
                K=int(packed["shape"][1]),
                aux=0,
                w0=_view(packed["codes"], owned),
                w1=_view(packed["scales"], owned, dtype=mx.bfloat16),
                w2=_view(packed["biases"], owned, dtype=mx.bfloat16),
            )
        if rate == "lm6" and packed.get("block", 0) == 0:
            rows, cols = int(packed["shape"][0]), int(packed["shape"][1])
            signs = metal._signs(cols, int(packed["seed"]))
            book16 = decoder.tables["lm6"].astype(mx.float16)
            return M5LinearDesc(
                kind=M5_LIN_LM6_RAW,
                M=rows,
                K=cols,
                aux=1,
                w0=_view(packed["codes"], owned),
                w1=_view(packed["scales"], owned, dtype=mx.float16),
                w2=_view(book16, owned),
                w4=_view(signs, owned, dtype=mx.float32),
            )
        return None
    w = getattr(decoder, "weights", {}).get(key)
    if w is not None and w.ndim == 2:
        return M5LinearDesc(
            kind=M5_LIN_BF16,
            M=int(w.shape[0]),
            K=int(w.shape[1]),
            aux=0,
            w0=_view(w, owned, dtype=mx.bfloat16),
        )
    return None


def _pack_fused_entry(decoder: Any, fname: str, owned: list[Any]) -> M5LinearDesc | None:
    """Zero-copy pack a fused group (`decoder.fused[fname]`) into `M5LinearDesc`."""
    entry = getattr(decoder, "fused", {}).get(fname)
    if entry is None:
        return None
    if len(entry) == 2 and entry[0] == "lm6_fused":
        return _pack_fused_lm6(entry[1], owned)
    if len(entry) == 5:
        wq, sc, bi, bits, _ = entry
        kind = M5_LIN_Q8 if bits == 8 else (M5_LIN_Q6 if bits == 6 else M5_LIN_Q4)
        return M5LinearDesc(
            kind=kind,
            M=int(wq.shape[0]),
            K=int(sc.shape[1]) * 64,
            aux=0,
            w0=_view(wq, owned),
            w1=_view(sc, owned, dtype=mx.bfloat16),
            w2=_view(bi, owned, dtype=mx.bfloat16),
        )
    if len(entry) == 3 and entry[0] == "bf12":
        return _pack_bf12(entry[1], owned)
    if len(entry) == 2 and isinstance(entry[0], mx.array):
        w_cat = entry[0]
        return M5LinearDesc(
            kind=M5_LIN_BF16,
            M=int(w_cat.shape[0]),
            K=int(w_cat.shape[1]),
            aux=0,
            w0=_view(w_cat, owned, dtype=mx.bfloat16),
        )
    return None


def _pack_fused_lm6(flm6: Any, owned: list[Any]) -> M5LinearDesc | None:
    if flm6 is None or flm6.cols % 512 != 0:
        return None
    if flm6.signs_all is not None:
        signs = flm6.signs_all
    elif len(flm6.seeds) == 1:
        signs = metal._signs(int(flm6.cols), int(flm6.seeds[0]))
    else:
        signs = mx.concatenate(
            [metal._signs(int(flm6.cols), int(s)) for s in flm6.seeds], axis=0
        )
    splits = tuple(int(s) for s in getattr(flm6, "splits", (flm6.rows,)))
    aligned64 = (
        int(flm6.rows) % 64 == 0
        and int(flm6.cols) % 64 == 0
        and all((s % 64) == 0 for s in splits)
    )
    return M5LinearDesc(
        kind=M5_LIN_LM6,
        M=int(flm6.rows),
        K=int(flm6.cols),
        aux=len(flm6.seeds),
        aux2=1 if aligned64 else 0,
        w0=_view(flm6.codes, owned),
        w1=_view(flm6.scales, owned, dtype=mx.float16),
        w2=_view(flm6.book16, owned, dtype=mx.float16),
        w3=_view(signs, owned, dtype=mx.float32),
        w4=_view(flm6.tg_part_8, owned, dtype=mx.uint8),
    )


def _pack_bf12(mat: Any, owned: list[Any]) -> M5LinearDesc:
    return M5LinearDesc(
        kind=M5_LIN_BF12,
        M=int(mat.rows),
        K=int(mat.cols),
        aux=int(mat.e_base),
        w0=_view(mat.sm, owned),
        w1=_view(mat.c4, owned),
        w2=_view(mat.esc, owned),
        w3=_view(mat.row_ptr, owned),
    )


def _pack_cert5p1(
    head: Any,
    book: mx.array,
    owned: list[Any],
    *,
    seed_ids: mx.array | None = None,
) -> M5LinearDesc | None:
    if head is None or head.block != 0:
        return None
    signs = metal._signs(int(head.cols), int(head.seed))
    book16 = book.astype(mx.float16)
    has_r2 = getattr(head, "row_r2", None) is not None
    if seed_ids is None and has_r2:
        rows = int(head.rows)
        if rows >= 2048:
            s_np = np.concatenate([np.arange(0, 64, dtype=np.int32), np.arange(1000, 1960, dtype=np.int32)])
        else:
            s_np = np.arange(0, min(1024, rows), dtype=np.int32)
        seed_ids = mx.array(s_np, dtype=mx.int32)
        mx.eval(seed_ids)
    r2_view = _view(head.row_r2, owned, dtype=mx.float16) if has_r2 else LamqPtrView(0, 0)
    seed_view = _view(seed_ids, owned, dtype=mx.int32) if seed_ids is not None else LamqPtrView(0, 0)
    k_seed = int(seed_ids.size) if seed_ids is not None else 0
    return M5LinearDesc(
        kind=M5_LIN_CERT5P1,
        M=int(head.rows),
        K=int(head.cols),
        aux=0,
        aux2=k_seed,
        w0=_view(head.hi5_u32, owned),
        w1=_view(head.lo1_u32, owned),
        w2=_view(head.scales, owned, dtype=mx.float16),
        w3=_view(book16, owned),
        w4=_view(signs, owned, dtype=mx.float32),
        w5=r2_view,
        w6=seed_view,
    )


def _pack_draft_head_linear(
    draft_head: Any, owned: list[Any], *, shortlist: bool
) -> tuple[M5LinearDesc | None, int]:
    if draft_head is None:
        return None, 0
    if shortlist:
        if draft_head._shortlist_cert5p1 is not None:
            return _pack_cert5p1(draft_head._shortlist_cert5p1, draft_head._table, owned), int(draft_head.shortlist_size)
        if draft_head._shortlist_repacked is not None:
            wq, sc, bi, bits = draft_head._shortlist_repacked
            if bits in (6, 8):
                return (
                    M5LinearDesc(
                        kind=M5_LIN_Q8 if bits == 8 else M5_LIN_Q6,
                        M=int(wq.shape[0]),
                        K=int(sc.shape[1]) * 64,
                        w0=_view(wq, owned),
                        w1=_view(sc, owned, dtype=mx.bfloat16),
                        w2=_view(bi, owned, dtype=mx.bfloat16),
                    ),
                    int(wq.shape[0]),
                )
        if draft_head._shortlist_packed is not None:
            p = draft_head._shortlist_packed
            if p.get("rate") == "lm6" and p.get("block", 0) == 0:
                rows, cols = int(p["shape"][0]), int(p["shape"][1])
                signs = metal._signs(cols, int(p["seed"]))
                return (
                    M5LinearDesc(
                        kind=M5_LIN_LM6_RAW,
                        M=rows,
                        K=cols,
                        aux=1,
                        w0=_view(p["codes"], owned),
                        w1=_view(p["scales"], owned, dtype=mx.float16),
                        w2=_view(draft_head._table, owned, dtype=mx.float16),
                        w4=_view(signs, owned, dtype=mx.float32),
                    ),
                    rows,
                )
        if draft_head._shortlist_weight is not None:
            w = draft_head._shortlist_weight
            return (
                M5LinearDesc(
                    kind=M5_LIN_BF16,
                    M=int(w.shape[0]),
                    K=int(w.shape[1]),
                    w0=_view(w, owned, dtype=mx.bfloat16),
                ),
                int(w.shape[0]),
            )
    else:
        if draft_head._cert5p1 is not None:
            return (
                _pack_cert5p1(
                    draft_head._cert5p1,
                    draft_head._table,
                    owned,
                    seed_ids=getattr(draft_head, "_default_seed_ids", None),
                ),
                int(draft_head.vocab_size),
            )
        if draft_head._repacked is not None:
            wq, sc, bi, bits = draft_head._repacked
            if bits in (6, 8):
                return (
                    M5LinearDesc(
                        kind=M5_LIN_Q8 if bits == 8 else M5_LIN_Q6,
                        M=int(wq.shape[0]),
                        K=int(sc.shape[1]) * 64,
                        w0=_view(wq, owned),
                        w1=_view(sc, owned, dtype=mx.bfloat16),
                        w2=_view(bi, owned, dtype=mx.bfloat16),
                    ),
                    int(wq.shape[0]),
                )
        if draft_head._packed is not None:
            p = draft_head._packed
            if p.get("rate") == "lm6" and p.get("block", 0) == 0:
                rows, cols = int(p["shape"][0]), int(p["shape"][1])
                signs = metal._signs(cols, int(p["seed"]))
                return (
                    M5LinearDesc(
                        kind=M5_LIN_LM6_RAW,
                        M=rows,
                        K=cols,
                        aux=1,
                        w0=_view(p["codes"], owned),
                        w1=_view(p["scales"], owned, dtype=mx.float16),
                        w2=_view(draft_head._table, owned, dtype=mx.float16),
                        w4=_view(signs, owned, dtype=mx.float32),
                    ),
                    rows,
                )
        if draft_head._weight is not None:
            w = draft_head._weight
            return (
                M5LinearDesc(
                    kind=M5_LIN_BF16,
                    M=int(w.shape[0]),
                    K=int(w.shape[1]),
                    w0=_view(w, owned, dtype=mx.bfloat16),
                ),
                int(w.shape[0]),
            )
    return None, 0


def _ensure_dsa_cache_buffers(
    state: Any,
    prefix: str,
    end: int,
    head_dim: int,
    index_dim: int,
    fp8_kv: bool,
) -> tuple[M5DsaCacheViews, bool]:
    """Ensure contiguous evaluated DSA K/V/indexer cache buffers in `state.cache` for `end`."""
    grew = False
    cap_req = max(next_cache_capacity(end), int(getattr(state, "min_capacity", 0)))

    def ensure_buf(key: str, d: int, dtype: Any) -> mx.array:
        nonlocal grew
        arr = state.cache.get(key)
        if arr is None:
            arr = mx.zeros((1, cap_req, d), dtype)
            mx.eval(arr)
            state.cache[key] = arr
            grew = True
            return arr
        if arr.shape[1] < end:
            arr = mx.pad(arr, [(0, 0), (0, cap_req - arr.shape[1]), (0, 0)])
            mx.eval(arr)
            state.cache[key] = arr
            grew = True
            return arr
        return arr

    if fp8_kv:
        k = ensure_buf(prefix + "k", head_dim, mx.uint8)
        ks = ensure_buf(prefix + "k.scale", head_dim // 128, mx.uint8)
        v = ensure_buf(prefix + "v", head_dim, mx.uint8)
        vs = ensure_buf(prefix + "v.scale", head_dim // 128, mx.uint8)
    else:
        k = ensure_buf(prefix + "k", head_dim, mx.bfloat16)
        ks = None
        v = ensure_buf(prefix + "v", head_dim, mx.bfloat16)
        vs = None
    ik = ensure_buf(prefix + "indexer.", index_dim, mx.uint8)
    iks = ensure_buf(prefix + "indexer..scale", index_dim // 128, mx.uint8)

    # Evaluate any pending MLX lazy writes before handing pointers to Metal!
    to_eval = [a for a in (k, ks, v, vs, ik, iks) if a is not None]
    mx.eval(*to_eval)
    view = M5DsaCacheViews(
        k=mx_ptr_view(k),
        k_scale=mx_ptr_view(ks) if ks is not None else LamqPtrView(0, 0),
        v=mx_ptr_view(v),
        v_scale=mx_ptr_view(vs) if vs is not None else LamqPtrView(0, 0),
        ik=mx_ptr_view(ik),
        ik_scale=mx_ptr_view(iks),
        cap=int(k.shape[1]),
    )
    return view, grew


class Mistral5NativeMtpEngine:
    """1-CB Pure Objective-C++ / Metal 4 pinned 1-layer `mtp_rtr2` / `mtp_stock` (MXFP4) drafter."""

    def __init__(
        self,
        mtp_decoder: Any,
        *,
        draft_head: Any = None,
        hot_embed: Any = None,
        shared_target: Any = None,
    ) -> None:
        self._lib = load_m5_metal_lib()
        self._ptr: Any = None
        self._shared_target: Any = None
        self._owned: list[Any] = []
        self._cache_sig: tuple[int, int] | None = None
        self.draft_vocab_size: int = 0
        self.full_vocab_size: int = 0
        self.has_draft_head: bool = False
        self.has_full_hi5: bool = False
        self.active_rows_len: int = 0
        self.hot_embed_rows: int = 0

        if self._lib is None or mtp_decoder is None:
            return
        c = mtp_decoder.c
        expert_rate = mtp_decoder.bank.rates.get(0) if getattr(mtp_decoder, "bank", None) is not None else None
        is_mxfp4 = expert_rate == "mxfp4"
        mmap_slabs = getattr(mtp_decoder.bank, "mmap_slabs", None) if getattr(mtp_decoder, "bank", None) is not None else None
        has_expert_bank = (
            getattr(mtp_decoder, "bank", None) is not None
            and (0 in mtp_decoder.bank.slabs or (mmap_slabs is not None and 0 in mmap_slabs))
        )
        if (
            int(c.mtp_layers) != 1
            or int(c.heads) != 16
            or int(c.head_dim) != 256
            or int(c.index_heads) != 4
            or int(c.index_dim) != 128
            or int(c.experts) != 512
            or int(c.top_k) != 10
            or int(c.latent) != 768
            or int(c.expert_hidden) != 4096
            or not c.fp8_index
            or mtp_decoder.bank.cache is not None
            or mtp_decoder.bank.mixed
            or expert_rate not in ("rtr2", "mxfp4")
            or (not is_mxfp4 and mtp_decoder.fiber128_rtr2 is None)
            or not has_expert_bank
        ):
            return

        owned = self._owned
        p = "mtp_layers.0."
        pa = p + "attention."
        pi = pa + "indexer."

        mtp_lin = _pack_linear_from_decoder(mtp_decoder, "mtp_linear", owned)
        wq = _pack_linear_from_decoder(mtp_decoder, pa + "wq", owned)
        kv = _pack_fused_entry(mtp_decoder, pa + "kv", owned)
        wk = _pack_linear_from_decoder(mtp_decoder, pa + "wk", owned) if kv is None else M5LinearDesc()
        wv = _pack_linear_from_decoder(mtp_decoder, pa + "wv", owned) if kv is None else M5LinearDesc()
        wo = _pack_linear_from_decoder(mtp_decoder, pa + "wo", owned)
        idx_wk = _pack_linear_from_decoder(mtp_decoder, pi + "wk", owned)
        idx_wq_b = _pack_linear_from_decoder(mtp_decoder, pi + "wq_b", owned)
        gate = _pack_linear_from_decoder(mtp_decoder, p + "gate", owned)
        down_proj = _pack_linear_from_decoder(mtp_decoder, p + "routed_expert_down_proj", owned)
        up_proj = _pack_linear_from_decoder(mtp_decoder, p + "routed_expert_up_proj", owned)
        sh_w1 = _pack_linear_from_decoder(mtp_decoder, p + "shared_experts.w1", owned)
        sh_w2 = _pack_linear_from_decoder(mtp_decoder, p + "shared_experts.w2", owned)

        if any(
            x is None
            for x in (mtp_lin, wq, wo, idx_wk, idx_wq_b, gate, down_proj, up_proj, sh_w1, sh_w2)
        ):
            return
        if kv is None and (wk is None or wv is None):
            return

        dh_desc, dh_vocab = _pack_draft_head_linear(draft_head, owned, shortlist=True)
        full_dh_desc, full_dh_vocab = _pack_draft_head_linear(draft_head, owned, shortlist=False)
        hot_rows, hot_view, hot_file_backed = _hot_embed_view(hot_embed, owned)
        expert_file_backed = mmap_slabs is not None and 0 in mmap_slabs
        if expert_file_backed:
            mm_obj, arr_u32 = mmap_slabs[0]
            owned.append(mm_obj)
            owned.append(arr_u32)
            expert_bank_view = LamqPtrView(int(arr_u32.ctypes.data), int(arr_u32.nbytes))
        else:
            expert_bank_view = _view(mtp_decoder.bank.slabs[0], owned)

        w = mtp_decoder.weights
        desc = M5MtpDesc(
            dim=int(c.dim),
            heads=int(c.heads),
            head_dim=int(c.head_dim),
            index_heads=int(c.index_heads),
            index_dim=int(c.index_dim),
            index_topk=int(c.index_topk),
            experts=int(c.experts),
            top_k=int(c.top_k),
            latent=int(c.latent),
            expert_hidden=int(c.expert_hidden),
            fp8_kv=1 if c.mtp_fp8_kv else 0,
            fp8_index=1 if c.fp8_index else 0,
            norm_eps=float(c.norm_eps),
            index_eps=float(c.index_eps),
            mtp_norm_e=_view(w["mtp_norm_e.weight"], owned, dtype=mx.bfloat16),
            mtp_norm_h=_view(w["mtp_norm_h.weight"], owned, dtype=mx.bfloat16),
            mtp_linear=mtp_lin,
            mtp_norm=_view(w["mtp_norm.weight"], owned, dtype=mx.bfloat16),
            attn_norm=_view(w[p + "attention_norm.weight"], owned, dtype=mx.bfloat16),
            wq=wq,
            kv=kv if kv is not None else M5LinearDesc(),
            wk=wk if wk is not None else M5LinearDesc(),
            wv=wv if wv is not None else M5LinearDesc(),
            wo=wo,
            idx_k_norm_w=_view(w[pi + "k_norm.weight"], owned, dtype=mx.bfloat16),
            idx_k_norm_b=_view(w[pi + "k_norm.bias"], owned, dtype=mx.bfloat16),
            idx_q_norm_w=_view(w[pi + "q_input_norm.weight"], owned, dtype=mx.bfloat16),
            idx_q_norm_b=_view(w[pi + "q_input_norm.bias"], owned, dtype=mx.bfloat16),
            idx_wk=idx_wk,
            idx_wq_b=idx_wq_b,
            idx_weights_proj=_view(w[pi + "weights_proj.weight"], owned, dtype=mx.bfloat16),
            shortcut_pre_norm=_view(w[p + "shortcut_moe_pre_norm.weight"], owned, dtype=mx.bfloat16),
            gate=gate,
            router_biases=_view(w[p + "router_biases"], owned, dtype=mx.float32),
            down_proj=down_proj,
            routed_norm=_view(w[p + "routed_expert_norm.weight"], owned, dtype=mx.bfloat16),
            up_proj=up_proj,
            ffn_norm=_view(w[p + "ffn_norm.weight"], owned, dtype=mx.bfloat16),
            sh_w1=sh_w1,
            sh_w2=sh_w2,
            expert_is_mxfp4=1 if is_mxfp4 else 0,
            expert_bank_file_backed=expert_file_backed,
            expert_bank=expert_bank_view,
            fiber128_rtr2=(
                LamqPtrView(0, 0)
                if is_mxfp4
                else _view(mtp_decoder.fiber128_rtr2, owned, dtype=mx.float16)
            ),
            signs_768=(
                LamqPtrView(0, 0)
                if is_mxfp4
                else _view(metal._signs(768, 0), owned, dtype=mx.float32)
            ),
            signs_4096=(
                LamqPtrView(0, 0)
                if is_mxfp4
                else _view(metal._signs(4096, 0), owned, dtype=mx.float32)
            ),
            hot_embed_rows=hot_rows,
            hot_embed_file_backed=hot_file_backed,
            hot_embed_table=hot_view,
            draft_vocab_size=dh_vocab,
            draft_head=dh_desc if dh_desc is not None else M5LinearDesc(),
            full_lm_head=full_dh_desc if full_dh_desc is not None else M5LinearDesc(),
        )

        common_src, m5_src, arch = _metal_sources_and_archive("mtp")
        err = ctypes.create_string_buffer(2048)
        tgt_ptr = shared_target._ptr if (shared_target is not None and getattr(shared_target, "_ptr", None)) else None
        if tgt_ptr:
            ptr = self._lib.m5_mtp_create_shared(
                arch, common_src, m5_src, ctypes.byref(desc), tgt_ptr, err, len(err)
            )
            self._shared_target = shared_target
        else:
            ptr = self._lib.m5_mtp_create(arch, common_src, m5_src, ctypes.byref(desc), err, len(err))
        if not ptr:
            self._shared_target = None
            return
        # The shared context retains no-copy buffers until the target closes.
        if self._shared_target is not None:
            if expert_file_backed:
                shared_target._owned.append(arr_u32)
            if hot_file_backed:
                shared_target._owned.append(hot_embed._mm_u16)
        self._ptr = ptr
        self._c = c
        self.draft_vocab_size = dh_vocab
        self.full_vocab_size = full_dh_vocab
        self.has_draft_head = dh_desc is not None
        self.has_full_hi5 = bool(
            full_dh_desc is not None
            and full_dh_desc.kind == M5_LIN_CERT5P1
            and os.environ.get("LAMQ_M5_MTP_HI5_DRAFT", "1") != "0"
        )
        self.hot_embed_rows = hot_rows
        self._dsa_view: M5DsaCacheViews | None = None
        self._dsa_cap: int = 0
        self._last_dsa_k_id: int = 0

    @property
    def active(self) -> bool:
        return self._ptr is not None

    @property
    def last_gpu_ms(self) -> float:
        return float(self._lib.m5_mtp_last_gpu_ms(self._ptr)) if self._ptr else 0.0

    def _sync_cache_generation(self, state: Any, grew: bool) -> None:
        sig = (int(getattr(state, "_cache_uid", id(state))), int(getattr(state, "_alloc_gen", 0)))
        if grew or self._cache_sig != sig:
            self._lib.m5_mtp_invalidate_cache(self._ptr)
            if grew and hasattr(state, "_bump_alloc_gen"):
                state._bump_alloc_gen()
                sig = (int(getattr(state, "_cache_uid", id(state))), int(getattr(state, "_alloc_gen", 0)))
            self._cache_sig = sig

    def _prepare_dsa_cache(self, state: Any, end: int) -> M5DsaCacheViews:
        sig = (int(getattr(state, "_cache_uid", id(state))), int(getattr(state, "_alloc_gen", 0)))
        k_arr = state.cache.get("mtp_layers.0.attention.k")
        if (
            self._dsa_view is not None
            and self._cache_sig == sig
            and end <= self._dsa_cap
            and k_arr is not None
            and id(k_arr) == self._last_dsa_k_id
        ):
            return self._dsa_view
        c = self._c
        cview, grew = _ensure_dsa_cache_buffers(
            state, "mtp_layers.0.attention.", end, int(c.head_dim), int(c.index_dim), bool(c.mtp_fp8_kv)
        )
        self._sync_cache_generation(state, grew)
        self._dsa_view = cview
        self._dsa_cap = int(cview.cap)
        self._last_dsa_k_id = id(state.cache.get("mtp_layers.0.attention.k"))
        return cview

    def suspend_residency(self) -> None:
        """Detach MLX allocations and keep file mappings resident during prefill."""
        if self._ptr is not None:
            self._lib.m5_mtp_suspend_residency(self._ptr)
        self._cache_sig = None
        self._dsa_view = None
        self._dsa_cap = 0
        self._last_dsa_k_id = 0

    def release_file_residency(self) -> None:
        """Let macOS reclaim clean file pages until the next native decode."""
        if self._ptr is not None:
            self._lib.m5_mtp_release_file_residency(self._ptr)

    def can_run(self, state: Any, t: int) -> bool:
        return (
            self._ptr is not None
            and 1 <= t <= 8
            and not state.live_kv
            and not state.live_idx
        )

    def draft_step_sample(
        self,
        embeddings: mx.array | None,
        hidden: mx.array | None,
        state: Any,
        *,
        token_id: int | None = None,
        temp: float,
        min_p: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        u_val: float = 0.5,
        lookup_cand_ids: list[int] | None = None,
        lookup_inv_temp: float = 1.0,
        return_hidden: bool = True,
    ) -> tuple[mx.array | None, int, float, int, np.ndarray, np.ndarray, np.ndarray | None]:
        """Pure Metal 4 1-CB MTP draft step + GPU sampling on private `logits_scratch` (ZERO 65K copy!)."""
        t = 1 if (embeddings is None) else int(embeddings.shape[1])
        assert t == 1
        use_hot = (
            embeddings is None
            and token_id is not None
            and 0 <= int(token_id) < self.hot_embed_rows
        )
        if use_hot:
            emb_view = LamqPtrView(0, 0)
            emb_ref = None
        else:
            assert embeddings is not None
            emb_ref = mx.contiguous(embeddings.astype(mx.bfloat16))
            mx.eval(emb_ref)
            emb_view = mx_ptr_view(emb_ref)

        hid = None
        hid_view = LamqPtrView(0, 0)
        h_out = None
        hout_view = LamqPtrView(0, 0)
        to_ev: list[mx.array] = []
        if isinstance(hidden, M5NativeHiddenRef):
            hid_view = hidden.ptr_view()
        elif hidden is not None:
            hid = mx.contiguous(hidden.astype(mx.bfloat16))
            to_ev.append(hid)
        if return_hidden:
            h_out = mx.empty((1, 1, int(self._c.dim)), mx.bfloat16)
            to_ev.append(h_out)
        if to_ev:
            mx.eval(*to_ev)
        if hid is not None:
            hid_view = mx_ptr_view(hid)
        if h_out is not None:
            hout_view = mx_ptr_view(h_out)

        pos = int(state.position)
        cview = self._prepare_dsa_cache(state, pos + 1)

        n_lu = len(lookup_cand_ids) if lookup_cand_ids else 0
        lu_cands_arr = (ctypes.c_uint32 * max(1, n_lu))()
        for idx_l in range(n_lu):
            lu_cands_arr[idx_l] = int(lookup_cand_ids[idx_l])
        lu_stats_np = np.empty((n_lu, 2), dtype=np.float32) if n_lu > 0 else None

        import math as _math

        c_margin = (
            float(temp) * _math.log(float(min_p))
            if (float(min_p) > 0.0 and float(top_p) >= 1.0 and float(temp) > 0.0)
            else 0.0
        )
        rc = int(
            self._lib.m5_mtp_step(
                self._ptr,
                1,
                pos,
                1 if use_hot else 0,
                int(token_id or 0),
                emb_view,
                hid_view,
                ctypes.byref(cview),
                hout_view,
                3,
                LamqPtrView(0, 0),
                None,
                None,
                n_lu,
                lu_cands_arr if n_lu > 0 else None,
                ctypes.c_float(float(lookup_inv_temp)),
                lu_stats_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lu_stats_np is not None else None,
                ctypes.c_float(c_margin),
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_mtp_step(sample) failed (rc={rc})")
        state.position = pos + 1

        v_draft = int(self.draft_vocab_size)
        eff_k = min(int(top_k), v_draft) if top_k > 0 else 0
        u_arr = np.array([u_val], dtype=np.float32)
        out_tok = np.zeros(1, dtype=np.uint32)
        out_prob = np.zeros(1, dtype=np.float32)
        out_q_cnt = np.zeros(1, dtype=np.uint32)
        out_q_ids = np.zeros(1024, dtype=np.uint32)
        out_q_prs = np.zeros(1024, dtype=np.float32)
        cfg = LamqSampleCfg(
            T=1,
            V=v_draft,
            temp=float(temp),
            min_p=float(min_p),
            top_p=float(top_p),
            top_k=eff_k,
            flags=4,  # inclusive_top_p=0 (Mistral <), write_sparse_q=1
            n_parts=64,
        )
        rc_s = int(
            self._lib.m5_mtp_sample_scratch(
                self._ptr,
                ctypes.byref(cfg),
                u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_q_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_q_prs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc_s != 0:
            raise RuntimeError(f"m5_mtp_sample_scratch failed (rc={rc_s})")
        qc = int(out_q_cnt[0])
        return h_out, int(out_tok[0]), float(out_prob[0]), qc, out_q_ids, out_q_prs, lu_stats_np

    def kv_only_step(
        self,
        embeddings: mx.array | None,
        hidden: Any,
        state: Any,
        *,
        token_ids: list[int] | None = None,
    ) -> bool:
        use_hot = (
            embeddings is None
            and token_ids is not None
            and 1 <= len(token_ids) <= 8
            and all(0 <= int(tid) < self.hot_embed_rows for tid in token_ids)
        )
        t = len(token_ids) if use_hot else (int(embeddings.shape[1]) if embeddings is not None else 0)
        if not self.can_run(state, t):
            return False
        if not use_hot and (embeddings is None or int(embeddings.shape[0]) != 1):
            return False
        to_ev: list[mx.array] = []
        emb_ref = None
        if not use_hot:
            emb_ref = mx.contiguous(embeddings.astype(mx.bfloat16))
            to_ev.append(emb_ref)
        hid_ref = None
        if isinstance(hidden, M5NativeHiddenRef):
            hid_view = hidden.ptr_view()
        else:
            hid_ref = mx.contiguous(hidden.astype(mx.bfloat16))
            to_ev.append(hid_ref)
            hid_view = LamqPtrView(0, 0)
        if to_ev:
            mx.eval(*to_ev)
        emb_view = mx_ptr_view(emb_ref) if emb_ref is not None else LamqPtrView(0, 0)
        if hid_ref is not None:
            hid_view = mx_ptr_view(hid_ref)
        tok_arr = (ctypes.c_uint32 * t)(*[int(v) for v in token_ids]) if use_hot else None
        pos = int(state.position)
        cview = self._prepare_dsa_cache(state, pos + t)
        rc = int(
            self._lib.m5_mtp_kv_only_step(
                self._ptr, t, pos, 1 if use_hot else 0, tok_arr, emb_view, hid_view, ctypes.byref(cview)
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_mtp_kv_only_step failed (rc={rc})")
        state.position = pos + t
        return True

    def set_active_rows(self, rows: np.ndarray | None) -> int:
        """Set prompt-adaptive sorted uint32 row indices for 1-pass hi5 DraftHead (None clears)."""
        if self._ptr is None:
            return 0
        if rows is None or len(rows) == 0:
            self._lib.m5_mtp_set_active_rows(self._ptr, None, 0)
            self.active_rows_len = 0
            return 0
        arr = np.ascontiguousarray(rows, dtype=np.uint32).reshape(-1)
        rc = int(
            self._lib.m5_mtp_set_active_rows(
                self._ptr,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(arr.size),
            )
        )
        if rc != 0:
            self.active_rows_len = 0
            return 0
        self.active_rows_len = int(arr.size)
        return self.active_rows_len

    def draft_step_fused_kv(
        self,
        embeddings: mx.array | None,
        hidden: Any,
        state: Any,
        *,
        token_ids: list[int] | None = None,
        score_mode: int = 1,
        lookup_cand_ids: list[int] | None = None,
        lookup_inv_temp: float = 1.0,
        return_hidden: bool = True,
        return_hidden_ref: bool = False,
    ) -> tuple[Any, Any]:
        """Run 1-CB fused KV-only prefix (0..T-2) + full draft step (T-1) for T in [1..8]."""
        use_hot = (
            embeddings is None
            and token_ids is not None
            and 1 <= len(token_ids) <= 8
            and all(0 <= int(tid) < self.hot_embed_rows for tid in token_ids)
        )
        t = len(token_ids) if use_hot else (int(embeddings.shape[1]) if embeddings is not None else 0)
        assert 1 <= t <= 8
        to_ev: list[mx.array] = []
        emb_ref = None
        if not use_hot:
            assert embeddings is not None
            emb_ref = mx.contiguous(embeddings.astype(mx.bfloat16))
            to_ev.append(emb_ref)
        hid_ref = None
        hid_view = LamqPtrView(0, 0)
        if isinstance(hidden, M5NativeHiddenRef):
            hid_view = hidden.ptr_view()
        else:
            assert hidden is not None
            hid_ref = mx.contiguous(hidden.astype(mx.bfloat16))
            to_ev.append(hid_ref)
        h_out: Any = None
        hout_view = LamqPtrView(0, 0)
        if return_hidden_ref:
            h_np = np.empty((1, int(self._c.dim)), dtype=np.uint16)
            h_out = M5NativeHiddenRef(int(h_np.ctypes.data), 1, int(self._c.dim), h_np)
            hout_view = h_out.ptr_view()
        elif return_hidden:
            h_out = mx.empty((1, 1, int(self._c.dim)), mx.bfloat16)
            to_ev.append(h_out)
        if to_ev:
            mx.eval(*to_ev)
        emb_view = mx_ptr_view(emb_ref) if emb_ref is not None else LamqPtrView(0, 0)
        if hid_ref is not None:
            hid_view = mx_ptr_view(hid_ref)
        if return_hidden and not return_hidden_ref and h_out is not None:
            hout_view = mx_ptr_view(h_out)
        tok_arr = (ctypes.c_uint32 * t)(*[int(v) for v in token_ids]) if use_hot else None

        pos = int(state.position)
        cview = self._prepare_dsa_cache(state, pos + t)

        logits_mx = None
        logits_view = LamqPtrView(0, 0)
        if score_mode == 2:
            logits_mx = mx.empty((1, 1, self.draft_vocab_size), mx.float32)
            mx.eval(logits_mx)
            logits_view = mx_ptr_view(logits_mx)

        top2_ids = (ctypes.c_uint32 * 2)() if score_mode == 1 else None
        top2_probs = (ctypes.c_float * 2)() if score_mode == 1 else None
        n_lu = len(lookup_cand_ids) if lookup_cand_ids else 0
        if n_lu > 8:
            n_lu = 8
        lu_cands = (ctypes.c_uint32 * n_lu)(*[int(x) for x in lookup_cand_ids[:n_lu]]) if n_lu > 0 else None
        lu_stats = (ctypes.c_float * (2 * n_lu))() if n_lu > 0 else None

        rc = int(
            self._lib.m5_mtp_step_fused_kv(
                self._ptr,
                t,
                pos,
                1 if use_hot else 0,
                tok_arr,
                emb_view,
                hid_view,
                ctypes.byref(cview),
                hout_view,
                int(score_mode),
                logits_view,
                top2_ids,
                top2_probs,
                n_lu,
                lu_cands,
                float(lookup_inv_temp),
                lu_stats,
                ctypes.c_float(0.0),
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_mtp_step_fused_kv failed (rc={rc})")
        state.position = pos + t

        lu_np = (
            np.ctypeslib.as_array(lu_stats).reshape(n_lu, 2).copy()
            if (n_lu > 0 and lu_stats is not None)
            else None
        )
        if score_mode == 1:
            ids_np = np.ctypeslib.as_array(top2_ids).reshape(1, 2).copy()
            pr_np = np.ctypeslib.as_array(top2_probs).reshape(1, 2).copy()
            return h_out, (ids_np, pr_np, lu_np)
        if score_mode == 2:
            return h_out, (logits_mx, lu_np)
        return h_out, None

    def draft_step(
        self,
        embeddings: mx.array | None,
        hidden: mx.array | None,
        state: Any,
        *,
        token_id: int | None = None,
        score_mode: int = 0,
        lookup_cand_ids: list[int] | None = None,
        lookup_inv_temp: float = 1.0,
        return_hidden: bool = True,
        return_hidden_ref: bool = False,
    ) -> tuple[Any, Any]:
        """Run 1-CB MTP draft step.

        `score_mode`:
          - `0`: return `(h_out [1, T, D], None)`
          - `1`: return `(h_out, (top2_ids_np, top2_probs_np, lookup_stats_np_or_None))`
          - `2`: return `(h_out, (logits_mx [1, T, V_draft], lookup_stats_np_or_None))`
        """
        t = 1 if (embeddings is None) else int(embeddings.shape[1])
        use_hot = (
            embeddings is None
            and token_id is not None
            and 0 <= int(token_id) < self.hot_embed_rows
        )
        if use_hot:
            emb_view = LamqPtrView(0, 0)
            emb_ref = None
        else:
            assert embeddings is not None
            emb_ref = mx.contiguous(embeddings.astype(mx.bfloat16))
            mx.eval(emb_ref)
            emb_view = mx_ptr_view(emb_ref)

        hid = None
        hid_view = LamqPtrView(0, 0)
        h_out: Any = None
        hout_view = LamqPtrView(0, 0)
        to_ev: list[mx.array] = []
        if isinstance(hidden, M5NativeHiddenRef):
            hid_view = hidden.ptr_view()
        elif hidden is not None:
            hid = mx.contiguous(hidden.astype(mx.bfloat16))
            to_ev.append(hid)
        if return_hidden_ref:
            h_np = np.empty((t, int(self._c.dim)), dtype=np.uint16)
            h_out = M5NativeHiddenRef(int(h_np.ctypes.data), t, int(self._c.dim), h_np)
            hout_view = h_out.ptr_view()
        elif return_hidden:
            h_out = mx.empty((1, t, int(self._c.dim)), mx.bfloat16)
            to_ev.append(h_out)
        if to_ev:
            mx.eval(*to_ev)
        if hid is not None:
            hid_view = mx_ptr_view(hid)
        if return_hidden and not return_hidden_ref and h_out is not None:
            hout_view = mx_ptr_view(h_out)

        pos = int(state.position)
        cview = self._prepare_dsa_cache(state, pos + t)

        logits_mx = None
        logits_view = LamqPtrView(0, 0)
        if score_mode == 2:
            logits_mx = mx.empty((1, t, self.draft_vocab_size), mx.float32)
            mx.eval(logits_mx)
            logits_view = mx_ptr_view(logits_mx)

        top2_ids = (ctypes.c_uint32 * (2 * t))() if score_mode == 1 else None
        top2_probs = (ctypes.c_float * (2 * t))() if score_mode == 1 else None
        n_lu = len(lookup_cand_ids) if lookup_cand_ids else 0
        if n_lu > 8:
            n_lu = 8
        lu_cands = (ctypes.c_uint32 * n_lu)(*[int(x) for x in lookup_cand_ids[:n_lu]]) if n_lu > 0 else None
        lu_stats = (ctypes.c_float * (2 * n_lu))() if n_lu > 0 else None

        rc = int(
            self._lib.m5_mtp_step(
                self._ptr,
                t,
                pos,
                1 if use_hot else 0,
                int(token_id or 0),
                emb_view,
                hid_view,
                ctypes.byref(cview),
                hout_view,
                int(score_mode),
                logits_view,
                top2_ids,
                top2_probs,
                n_lu,
                lu_cands,
                float(lookup_inv_temp),
                lu_stats,
                ctypes.c_float(0.0),
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_mtp_step failed (rc={rc})")
        state.position = pos + t

        lu_np = (
            np.ctypeslib.as_array(lu_stats).reshape(n_lu, 2).copy()
            if (n_lu > 0 and lu_stats is not None)
            else None
        )
        if score_mode == 1:
            ids_np = np.ctypeslib.as_array(top2_ids).reshape(t, 2).copy()
            pr_np = np.ctypeslib.as_array(top2_probs).reshape(t, 2).copy()
            return h_out, (ids_np, pr_np, lu_np)
        if score_mode == 2:
            return h_out, (logits_mx, lu_np)
        return h_out, None

    def close(self) -> None:
        if self._ptr is not None and self._lib is not None:
            if self._shared_target is None or self._shared_target._ptr is not None:
                self._lib.m5_mtp_destroy(self._ptr)
            self._ptr = None
        self._shared_target = None
        self._owned.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Mistral5NativeTargetEngine:
    """40-block pure Objective-C++ / Metal 4 streaming target decoder for Mistral 5 Nano."""

    def __init__(self, target_decoder: Any, *, draft_head: Any = None, hot_embed: Any = None) -> None:
        self._lib = load_m5_metal_lib()
        self._ptr: Any = None
        self._owned: list[Any] = []
        self._cache_sig: tuple[int, int] | None = None
        self._decoder = target_decoder
        self.has_lm_head: bool = False
        self.hot_embed_rows: int = 0

        if self._lib is None or target_decoder is None:
            return
        c = target_decoder.c
        if (
            int(c.streams) != 3
            or int(c.heads) != 16
            or int(c.head_dim) != 256
            or int(c.key_dim) != 128
            or int(c.value_dim) != 64
            or int(c.kernel) != 4
            or c.decay_floor is not None
            or int(c.index_heads) != 4
            or int(c.index_dim) != 128
            or int(c.experts) != 512
            or int(c.top_k) != 10
            or int(c.latent) != 768
            or int(c.expert_hidden) != 4096
            or not c.fp8_index
            or not target_decoder.bank.mixed
            or target_decoder.mixed_fiber128 is None
        ):
            return

        owned = self._owned
        blocks = list(c.blocks)
        n_blocks = len(blocks)
        bank = target_decoder.bank
        mmap_slabs = getattr(bank, "mmap_slabs", None) or {}
        mmap_meta = getattr(bank, "mmap_meta", None) or {}
        # Map ONLY arena-registered MoE layers (excluding clean-mmap layers) -> dense 0..L_arena-1
        moe_layer_ids = sorted(i for i, _, f in blocks if f == "E" and i not in mmap_slabs)
        moe_to_arena = {lyr: idx for idx, lyr in enumerate(moe_layer_ids)}

        next_moe_blk = [
            (bi + 1) if (bi + 1 < n_blocks and blocks[bi + 1][2] == "E") else -1
            for bi in range(n_blocks)
        ]
        la_only_blk = [
            (bi + 2)
            if (
                bi + 2 < n_blocks
                and blocks[bi + 1][2] == "*"
                and blocks[bi + 2][2] == "E"
                and blocks[bi + 2][0] in moe_to_arena
            )
            else -1
            for bi in range(n_blocks)
        ]

        c_blocks = (M5TargetBlockDesc * n_blocks)()
        w = target_decoder.weights
        readers = target_decoder.readers
        writers = target_decoder.writers
        convs = target_decoder.conv

        for bi, (i, kind, ffn) in enumerate(blocks):
            p = f"layers.{i}."
            pa = p + "attention"
            is_dsa = 1 if kind == "*" else 0
            ffn_kind = 2 if ffn == "E" else (1 if ffn == "-" else 0)

            b = c_blocks[bi]
            b.layer_idx = int(i)
            b.is_dsa = is_dsa
            b.ffn_kind = ffn_kind
            b.arena_layer_idx = int(moe_to_arena.get(i, -1))
            b.next_moe_block = int(next_moe_blk[bi])
            b.la_only_block = int(la_only_blk[bi])

            aw_w, aw_k = writers[pa + "_connection.writer."]
            b.attn_reader = _view(readers[pa + "_connection.reader"], owned, dtype=mx.bfloat16)
            b.attn_norm = _view(w[pa + "_norm.weight"], owned, dtype=mx.bfloat16)
            b.attn_write_w = _view(aw_w, owned, dtype=mx.float32)
            b.attn_keep_w = _view(aw_k, owned, dtype=mx.float32)

            if not is_dsa:
                pap = pa + "."
                qkvg = _pack_fused_entry(target_decoder, pap + "qkv_gate", owned)
                if qkvg is not None:
                    b.gdp_qkv_gate = qkvg
                else:
                    wq = _pack_linear_from_decoder(target_decoder, pap + "wq", owned)
                    wk = _pack_linear_from_decoder(target_decoder, pap + "wk", owned)
                    wv = _pack_linear_from_decoder(target_decoder, pap + "wv", owned)
                    wg = _pack_linear_from_decoder(target_decoder, pap + "wo_gate", owned)
                    if any(x is None for x in (wq, wk, wv, wg)):
                        return
                    b.gdp_wq, b.gdp_wk, b.gdp_wv, b.gdp_wo_gate = wq, wk, wv, wg

                db = _pack_fused_entry(target_decoder, pap + "decay_beta", owned)
                if db is not None:
                    b.gdp_decay_beta = db
                else:
                    wd = _pack_linear_from_decoder(target_decoder, pap + "w_decay", owned)
                    wb = _pack_linear_from_decoder(target_decoder, pap + "w_beta", owned)
                    if wd is None or wb is None:
                        return
                    b.gdp_w_decay, b.gdp_w_beta = wd, wb

                wo = _pack_linear_from_decoder(target_decoder, pap + "wo", owned)
                if wo is None:
                    return
                b.gdp_wo = wo
                b.gdp_conv = _view(convs[pap], owned, dtype=mx.bfloat16)
                b.gdp_a_log = _view(w[pap + "decay.A_log"], owned, dtype=mx.bfloat16)
                b.gdp_dt_bias = _view(w[pap + "decay.dt_bias"], owned, dtype=mx.bfloat16)
                b.gdp_o_norm = _view(w[pap + "o_norm.weight"], owned, dtype=mx.bfloat16)
            else:
                pap = pa + "."
                pip = pap + "indexer."
                wq = _pack_linear_from_decoder(target_decoder, pap + "wq", owned)
                kv = _pack_fused_entry(target_decoder, pap + "kv", owned)
                wk = _pack_linear_from_decoder(target_decoder, pap + "wk", owned) if kv is None else M5LinearDesc()
                wv = _pack_linear_from_decoder(target_decoder, pap + "wv", owned) if kv is None else M5LinearDesc()
                wo = _pack_linear_from_decoder(target_decoder, pap + "wo", owned)
                iwk = _pack_linear_from_decoder(target_decoder, pip + "wk", owned)
                iwqb = _pack_linear_from_decoder(target_decoder, pip + "wq_b", owned)
                if any(x is None for x in (wq, wo, iwk, iwqb)) or (kv is None and (wk is None or wv is None)):
                    return
                b.dsa_wq = wq
                b.dsa_kv = kv if kv is not None else M5LinearDesc()
                b.dsa_wk = wk if wk is not None else M5LinearDesc()
                b.dsa_wv = wv if wv is not None else M5LinearDesc()
                b.dsa_wo = wo
                b.idx_k_norm_w = _view(w[pip + "k_norm.weight"], owned, dtype=mx.bfloat16)
                b.idx_k_norm_b = _view(w[pip + "k_norm.bias"], owned, dtype=mx.bfloat16)
                b.idx_q_norm_w = _view(w[pip + "q_input_norm.weight"], owned, dtype=mx.bfloat16)
                b.idx_q_norm_b = _view(w[pip + "q_input_norm.bias"], owned, dtype=mx.bfloat16)
                b.idx_wk = iwk
                b.idx_wq_b = iwqb
                b.idx_weights_proj = _view(w[pip + "weights_proj.weight"], owned, dtype=mx.bfloat16)

            if ffn_kind == 1:
                fp = f"layers.{i + 1}.ffn"
                dw_w, dw_k = writers[fp + "_connection.writer."]
                b.dense_reader = _view(readers[fp + "_connection.reader"], owned, dtype=mx.bfloat16)
                b.dense_norm = _view(w[fp + "_norm.weight"], owned, dtype=mx.bfloat16)
                b.dense_write_w = _view(dw_w, owned, dtype=mx.float32)
                b.dense_keep_w = _view(dw_k, owned, dtype=mx.float32)
                dw1 = _pack_linear_from_decoder(target_decoder, fp + ".ffn.w1", owned)
                dw2 = _pack_linear_from_decoder(target_decoder, fp + ".ffn.w2", owned)
                if dw1 is None or dw2 is None:
                    return
                b.dense_w1, b.dense_w2 = dw1, dw2
            elif ffn_kind == 2:
                fw_w, fw_k = writers[p + "ffn_connection.writer."]
                b.sc_reader = _view(readers[p + "shortcut_moe_reader"], owned, dtype=mx.bfloat16)
                b.sc_pre_norm = _view(w[p + "shortcut_moe_pre_norm.weight"], owned, dtype=mx.bfloat16)
                gt = _pack_linear_from_decoder(target_decoder, p + "gate", owned)
                dp = _pack_linear_from_decoder(target_decoder, p + "routed_expert_down_proj", owned)
                up = _pack_linear_from_decoder(target_decoder, p + "routed_expert_up_proj", owned)
                sw1 = _pack_linear_from_decoder(target_decoder, p + "shared_experts.w1", owned)
                sw2 = _pack_linear_from_decoder(target_decoder, p + "shared_experts.w2", owned)
                if any(x is None for x in (gt, dp, up, sw1, sw2)):
                    return
                b.gate = gt
                b.router_biases = _view(w[p + "router_biases"], owned, dtype=mx.float32)
                b.down_proj = dp
                b.routed_norm = _view(w[p + "routed_expert_norm.weight"], owned, dtype=mx.bfloat16)
                b.up_proj = up
                b.ffn_reader = _view(readers[p + "ffn_connection.reader"], owned, dtype=mx.bfloat16)
                b.ffn_norm = _view(w[p + "ffn_norm.weight"], owned, dtype=mx.bfloat16)
                b.ffn_write_w = _view(fw_w, owned, dtype=mx.float32)
                b.ffn_keep_w = _view(fw_k, owned, dtype=mx.float32)
                b.sh_w1 = sw1
                b.sh_w2 = sw2

                if i in mmap_slabs:
                    mm_obj, arr_u32 = mmap_slabs[i]
                    blks_mx, rts_mx = mmap_meta[i]
                    owned.append(mm_obj)
                    owned.append(arr_u32)
                    b.res_slab_file_backed = 1
                    b.res_slab = LamqPtrView(int(arr_u32.ctypes.data), int(arr_u32.nbytes))
                    b.res_blocks = _view(blks_mx, owned, dtype=mx.uint32)
                    b.res_rates = _view(rts_mx, owned, dtype=mx.uint8)
                elif i in bank.slabs:
                    slab_mx, blks_mx, rts_mx = bank.slabs[i]
                    b.res_slab = _view(slab_mx, owned)
                    b.res_blocks = _view(blks_mx, owned, dtype=mx.uint32)
                    b.res_rates = _view(rts_mx, owned, dtype=mx.uint8)

        lm_desc, _ = _pack_draft_head_linear(draft_head, owned, shortlist=False)
        if lm_desc is None:
            lm_desc = _pack_linear_from_decoder(target_decoder, "output", owned)

        hot_rows, hot_view, hot_file_backed = _hot_embed_view(hot_embed, owned)
        f128_sh, f128_r1 = target_decoder.mixed_fiber128
        desc = M5TargetDesc(
            dim=int(c.dim),
            streams=int(c.streams),
            heads=int(c.heads),
            head_dim=int(c.head_dim),
            linear_heads=int(c.linear_heads),
            index_heads=int(c.index_heads),
            index_dim=int(c.index_dim),
            index_topk=int(c.index_topk),
            experts=int(c.experts),
            top_k=int(c.top_k),
            latent=int(c.latent),
            expert_hidden=int(c.expert_hidden),
            vocab_size=int(c.vocab_size),
            fp8_kv=1 if c.fp8_kv else 0,
            fp8_index=1 if c.fp8_index else 0,
            norm_eps=float(c.norm_eps),
            index_eps=float(c.index_eps),
            n_blocks=n_blocks,
            blocks=c_blocks,
            readout_reader=_view(readers["wide_residual_readout"], owned, dtype=mx.bfloat16),
            final_norm=_view(w["norm.weight"], owned, dtype=mx.bfloat16),
            mixed_books=_view(target_decoder.books, owned, dtype=mx.float16),
            mixed_shifts=_view(metal.mixed_shifts(), owned, dtype=mx.uint8),
            fiber128_shared=_view(f128_sh, owned, dtype=mx.float16),
            fiber128_r1=_view(f128_r1, owned, dtype=mx.float16),
            signs_768=_view(metal._signs(768, 0), owned, dtype=mx.float32),
            signs_4096=_view(metal._signs(4096, 0), owned, dtype=mx.float32),
            lm_head=lm_desc if lm_desc is not None else M5LinearDesc(),
            hot_embed_rows=hot_rows,
            hot_embed_file_backed=hot_file_backed,
            hot_embed_table=hot_view,
        )

        common_src, m5_src, arch = _metal_sources_and_archive("target")
        err = ctypes.create_string_buffer(2048)
        ptr = self._lib.m5_target_create(arch, common_src, m5_src, ctypes.byref(desc), err, len(err))
        if not ptr:
            return
        self._ptr = ptr
        self._c = c
        self._blocks = blocks
        self._block_prefixes = [f"layers.{i}.attention." for i, _, _ in blocks]
        self._first_gdp_key = next((f"layers.{i}.attention." for i, k, _ in blocks if k == "M"), None)
        self._first_dsa_key = next((f"layers.{i}.attention.k" for i, k, _ in blocks if k != "M"), None)
        self.has_lm_head = lm_desc is not None
        self.hot_embed_rows = hot_rows
        self._gdp_views = (M5GdpCacheViews * n_blocks)()
        self._dsa_views = (M5DsaCacheViews * n_blocks)()
        self._min_dsa_cap: int = 0
        self._last_gdp0_id: int = 0
        self._last_dsa0_id: int = 0

    @property
    def active(self) -> bool:
        return self._ptr is not None

    @property
    def last_gpu_ms(self) -> float:
        return float(self._lib.m5_target_last_gpu_ms(self._ptr)) if self._ptr else 0.0

    @property
    def last_io_waits(self) -> int:
        return int(self._lib.m5_target_last_io_waits(self._ptr)) if self._ptr else 0

    def can_hot_embed(self, token_ids: list[int] | None) -> bool:
        return (
            token_ids is not None
            and 1 <= len(token_ids) <= 8
            and self.hot_embed_rows > 0
            and all(0 <= int(tid) < self.hot_embed_rows for tid in token_ids)
        )

    def can_run(self, x: mx.array | None, state: Any, *, t: int | None = None) -> bool:
        if self._ptr is None:
            return False
        if x is not None:
            if int(x.shape[0]) != 1 or not (1 <= int(x.shape[1]) <= 8):
                return False
        else:
            if t is None or not (1 <= int(t) <= 8):
                return False
        if state.live_kv or state.live_idx or state.tree_meta is not None:
            return False
        # Require either FastArenaRing (streaming, with optional clean-mmap layers) or all MoE slabs resident
        bank = self._decoder.bank
        if bank.cache is not None:
            return bank.mixed and bank.cache.slots is None
        mmap_slabs = getattr(bank, "mmap_slabs", None) or {}
        return all((i in bank.slabs or i in mmap_slabs) for i, _, f in self._blocks if f == "E")

    def _prepare_caches(self, state: Any, end: int) -> bool:
        cow_gdp = bool(getattr(state, "_needs_cow_gdp", False))
        sig = (int(getattr(state, "_cache_uid", id(state))), int(getattr(state, "_alloc_gen", 0)))
        # O(1) steady-state fast path: skips 10x mx.eval + 112x mx_ptr_view every decode step!
        if not cow_gdp and self._cache_sig == sig and end <= self._min_dsa_cap:
            g0 = state.cache.get(self._first_gdp_key) if self._first_gdp_key else None
            d0 = state.cache.get(self._first_dsa_key) if self._first_dsa_key else None
            if (
                (self._first_gdp_key is None or (g0 is not None and id(g0) == self._last_gdp0_id))
                and (self._first_dsa_key is None or (d0 is not None and id(d0) == self._last_dsa0_id))
            ):
                return False

        c = self._c
        h_lin = int(c.linear_heads)
        w_dim = h_lin * 704
        grew = False
        min_dsa_cap = 1 << 30
        to_eval: list[mx.array] = []

        for bi, (i, kind, _) in enumerate(self._blocks):
            p = self._block_prefixes[bi]
            if kind == "M":
                w_key = p + "window"
                s_key = p
                win = state.cache.get(w_key)
                if win is None:
                    win = mx.zeros((1, 3, w_dim), mx.bfloat16)
                    state.cache[w_key] = win
                    grew = True
                elif win.dtype != mx.bfloat16:
                    win = win.astype(mx.bfloat16)
                    state.cache[w_key] = win
                    grew = True
                elif cow_gdp:
                    win = mx.contiguous(win + mx.zeros(win.shape, mx.bfloat16))
                    state.cache[w_key] = win
                    grew = True
                st = state.cache.get(s_key)
                if st is None:
                    st = mx.zeros((1, h_lin, 128, 64), mx.float32)
                    state.cache[s_key] = st
                    grew = True
                elif st.dtype != mx.float32:
                    st = st.astype(mx.float32)
                    state.cache[s_key] = st
                    grew = True
                elif cow_gdp:
                    st = mx.contiguous(st + mx.zeros(st.shape, mx.float32))
                    state.cache[s_key] = st
                    grew = True
                to_eval.extend((win, st))
            else:
                dv, dg = _ensure_dsa_cache_buffers(
                    state, p, end, int(c.head_dim), int(c.index_dim), bool(c.fp8_kv)
                )
                self._dsa_views[bi] = dv
                if int(dv.cap) < min_dsa_cap:
                    min_dsa_cap = int(dv.cap)
                if dg:
                    grew = True
        if cow_gdp:
            state._needs_cow_gdp = False

        if to_eval:
            mx.eval(*to_eval)
        for bi, (i, kind, _) in enumerate(self._blocks):
            if kind == "M":
                p = self._block_prefixes[bi]
                self._gdp_views[bi] = M5GdpCacheViews(
                    window=mx_ptr_view(state.cache[p + "window"]),
                    state=mx_ptr_view(state.cache[p]),
                )
        if grew or self._cache_sig != sig:
            self._lib.m5_target_invalidate_cache(self._ptr)
            if grew and hasattr(state, "_bump_alloc_gen"):
                state._bump_alloc_gen()
                sig = (int(getattr(state, "_cache_uid", id(state))), int(getattr(state, "_alloc_gen", 0)))
            self._cache_sig = sig
        self._min_dsa_cap = min_dsa_cap
        self._last_gdp0_id = id(state.cache.get(self._first_gdp_key)) if self._first_gdp_key else 0
        self._last_dsa0_id = id(state.cache.get(self._first_dsa_key)) if self._first_dsa_key else 0
        return grew

    def suspend_residency(self) -> None:
        """Detach MLX allocations and keep file mappings resident during prefill."""
        if self._ptr is not None:
            self._lib.m5_target_suspend_residency(self._ptr)
        self._cache_sig = None
        self._min_dsa_cap = 0
        self._last_gdp0_id = 0
        self._last_dsa0_id = 0

    def release_file_residency(self) -> None:
        """Let macOS reclaim clean file pages until the next native decode."""
        if self._ptr is not None:
            self._lib.m5_target_release_file_residency(self._ptr)

    def step(
        self,
        x: mx.array | None,
        state: Any,
        *,
        token_ids: list[int] | None = None,
        return_hidden_ref: bool = False,
        save_delta: bool = False,
        mrsp_probs: list[float] | None = None,
        mrsp_tau: float = 0.45,
        score_mode: int = 0,
        extra_seeds: list[int] | None = None,
        cert_allow_prune: bool = True,
        cert_log_margin: float = 0.0,
        spec_tree: Any | None = None,
    ) -> tuple[Any, Any]:
        """Run all 40 target blocks in pure ObjC++/Metal 4.

        When `x is None` and `token_ids` are inside `hot_embed_rows`, gathers embeddings
        directly on GPU with zero MLX graph/eval. When `return_hidden_ref=True`, leaves
        `h_out` in ping-pong shared `meta_buf` and returns `M5NativeHiddenRef` (zero mx.eval!).
        """
        use_hot = (x is None and self.can_hot_embed(token_ids))
        t_init = len(token_ids) if use_hot else int(x.shape[1])
        pos = int(state.position)
        to_ev: list[mx.array] = []
        x_bf = None
        if not use_hot:
            assert x is not None
            x_bf = mx.contiguous(x.astype(mx.bfloat16))
            to_ev.append(x_bf)
        h_out = None
        if not return_hidden_ref:
            h_out = mx.empty((1, t_init, int(self._c.dim)), mx.bfloat16)
            to_ev.append(h_out)
        if to_ev:
            mx.eval(*to_ev)

        self._prepare_caches(state, pos + t_init)

        # Attach C11 FastArenaRing directly if streaming
        bank = self._decoder.bank
        ring = None
        arena_slab_view = LamqPtrView(0, 0)
        ring_ptr = None
        ring_lib_handle = None
        use_la = 0
        use_c_pred = 0
        if bank.cache is not None:
            want_la = (
                bank.mixed
                and bank.cache.slots is None
                and os.environ.get("LAMQ_M5_LOOKAHEAD", "1") != "0"
            )
            ring = bank.cache.get_lookahead_ring(n_slots=56, bank=bank)
            if ring is None or not hasattr(ring, "_ptr") or ring._ptr is None:
                raise RuntimeError("FastArenaRing required for native streaming target")
            if want_la and hasattr(ring, "predictor") and ring.predictor is None:
                if not getattr(self._decoder, "_la_predictor_built", False):
                    self._decoder._la_predictor_built = True
                    from ..lookahead import OnlineLookaheadPredictor

                    self._decoder._la_predictor = OnlineLookaheadPredictor.from_decoder(self._decoder)
                ring.predictor = self._decoder._la_predictor
            arena_slab_view = mx_ptr_view(bank.cache.slab)
            ring_ptr = ring._ptr
            ring_lib_handle = ring._lib._handle
            use_la = 1 if want_la else 0
            use_c_pred = 1 if (want_la and getattr(ring, "_c_pred_active", False)) else 0

        run = M5TargetRunState(
            gdp_caches=self._gdp_views,
            dsa_caches=self._dsa_views,
            n_blocks=len(self._blocks),
            pos=pos,
            save_delta=1 if save_delta else 0,
            arena_slab=arena_slab_view,
            arena_ring_ptr=ring_ptr,
            arena_lib_handle=ring_lib_handle,
            use_lookahead=use_la,
            use_c_pred=use_c_pred,
            has_mrsp=0,
            mrsp_tau=float(mrsp_tau),
            cert_allow_prune=1 if cert_allow_prune else 0,
            cert_log_margin=float(cert_log_margin),
            use_hot_embed=1 if use_hot else 0,
        )
        if use_hot and token_ids is not None:
            for k, tid in enumerate(token_ids[:8]):
                run.token_ids[k] = int(tid)
        for k in range(8):
            run.extra_seeds[k] = -1
        if extra_seeds:
            for k, sid in enumerate(extra_seeds[:8]):
                run.extra_seeds[k] = int(sid)
        if spec_tree is not None:
            run.is_tree = 1
            run.save_delta = 1
            for k in range(min(t_init, 8)):
                run.tree_parents[k] = int(spec_tree.parents[k])
                run.tree_child_counts[k] = int(spec_tree.child_counts[k])
                run.tree_mask[k] = int(spec_tree.tree_mask[k])
        if (
            spec_tree is None
            and mrsp_probs is not None
            and save_delta
            and t_init >= 2
            and len(mrsp_probs) == t_init
            and os.environ.get("LAMQ_M5_MRSP", "1") != "0"
        ):
            run.has_mrsp = 1
            for k in range(t_init):
                run.mrsp_probs[k] = float(mrsp_probs[k])

        logits_mx = None
        logits_view = LamqPtrView(0, 0)
        if score_mode == 2:
            logits_mx = mx.empty((1, t_init, int(self._c.vocab_size)), mx.float32)
            mx.eval(logits_mx)
            logits_view = mx_ptr_view(logits_mx)

        am_buf = (ctypes.c_uint32 * t_init)() if score_mode == 1 else None
        t_actual = ctypes.c_uint32(t_init)
        x_view = mx_ptr_view(x_bf) if x_bf is not None else LamqPtrView(0, 0)
        hout_view = mx_ptr_view(h_out) if h_out is not None else LamqPtrView(0, 0)

        rc = int(
            self._lib.m5_target_step(
                self._ptr,
                t_init,
                x_view,
                ctypes.byref(run),
                hout_view,
                ctypes.byref(t_actual),
                int(score_mode),
                logits_view,
                am_buf,
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_target_step failed (rc={rc})")

        ta = int(t_actual.value)
        state.position = pos + ta
        if return_hidden_ref:
            hout_ret: Any = M5NativeHiddenRef(
                int(self._lib.m5_target_hout_ptr(self._ptr)), ta, int(self._c.dim), self
            )
        else:
            hout_ret = h_out[:, :ta] if ta < t_init else h_out
        if ta < t_init and logits_mx is not None:
            logits_mx = logits_mx[:, :ta]
        if score_mode == 1:
            return hout_ret, [int(am_buf[k]) for k in range(ta)]
        if score_mode == 2:
            return hout_ret, logits_mx
        return hout_ret, None

    def step_sample(
        self,
        x: mx.array | None,
        state: Any,
        *,
        token_ids: list[int] | None = None,
        return_hidden_ref: bool = False,
        temp: float,
        min_p: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        u_val: float = 0.5,
        cert_allow_prune: bool = False,
        cert_log_margin: float = 0.0,
    ) -> tuple[Any, int]:
        """Pure Metal 4 T=1 target step + Cert5p1 pruning + compact survivor sampling (ZERO 2nd CB!)."""
        h_out, _ = self.step(
            x,
            state,
            token_ids=token_ids,
            return_hidden_ref=return_hidden_ref,
            save_delta=False,
            score_mode=3,
            cert_allow_prune=cert_allow_prune,
            cert_log_margin=cert_log_margin,
        )
        u_arr = np.array([u_val], dtype=np.float32)
        out_tok = np.zeros(1, dtype=np.uint32)
        out_prob = np.zeros(1, dtype=np.float32)
        cfg = LamqSampleCfg(
            T=1,
            V=int(self._c.vocab_size),
            temp=float(temp),
            min_p=float(min_p),
            top_p=float(top_p),
            top_k=int(top_k),
            flags=0,
            n_parts=64,
        )
        rc = int(
            self._lib.m5_target_sample_scratch(
                self._ptr,
                ctypes.byref(cfg),
                u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_target_sample_scratch failed (rc={rc})")
        return h_out, int(out_tok[0])

    def step_verify_sampled(
        self,
        x: mx.array | None,
        state: Any,
        *,
        token_ids: list[int] | None = None,
        return_hidden_ref: bool = False,
        temp: float,
        min_p: float,
        top_p: float,
        top_k: int,
        proposals: list[int],
        draft_q_sel: np.ndarray | None,
        draft_mode: int,
        draft_q_cnt: np.ndarray | None,
        draft_q_stride: int,
        draft_q_ids_np: np.ndarray | None,
        draft_q_probs_np: np.ndarray | None,
        u_accept: np.ndarray,
        u_final: float,
        save_delta: bool = True,
        cert_allow_prune: bool = False,
        cert_log_margin: float = 0.0,
    ) -> tuple[Any, list[int], int]:
        """Pure Metal 4 target verify + Cert5p1 (with draft seeds!) + compact survivor Leviathan verify!"""
        h_out, _ = self.step(
            x,
            state,
            token_ids=token_ids,
            return_hidden_ref=return_hidden_ref,
            save_delta=save_delta,
            score_mode=3,
            extra_seeds=proposals,
            cert_allow_prune=cert_allow_prune,
            cert_log_margin=cert_log_margin,
        )
        T = int(h_out.shape[1])
        K = T - 1
        props = proposals[:K]
        prop_u32 = np.ascontiguousarray(props, dtype=np.uint32)
        qsel_f32 = np.ascontiguousarray(draft_q_sel[:K], dtype=np.float32) if draft_q_sel is not None else None
        qcnt_u32 = np.ascontiguousarray(draft_q_cnt[:K], dtype=np.uint32) if draft_q_cnt is not None else None
        qids_c = np.ascontiguousarray(draft_q_ids_np[:K], dtype=np.uint32) if (draft_mode == 1 and draft_q_ids_np is not None) else None
        qprs_c = np.ascontiguousarray(draft_q_probs_np[:K], dtype=np.float32) if (draft_mode == 1 and draft_q_probs_np is not None) else None
        qids_view = LamqPtrView(int(qids_c.ctypes.data), int(qids_c.nbytes)) if qids_c is not None else LamqPtrView(0, 0)
        qprs_view = LamqPtrView(int(qprs_c.ctypes.data), int(qprs_c.nbytes)) if qprs_c is not None else LamqPtrView(0, 0)
        uacc_f32 = np.ascontiguousarray(u_accept[:K], dtype=np.float32)

        cfg = LamqSampleCfg(
            T=T,
            V=int(self._c.vocab_size),
            temp=float(temp),
            min_p=float(min_p),
            top_p=float(top_p),
            top_k=int(top_k),
            flags=0,
            n_parts=64,
        )
        out_m = ctypes.c_uint32(0)
        out_f = ctypes.c_uint32(0)
        rc = int(
            self._lib.m5_target_verify_scratch(
                self._ptr,
                ctypes.byref(cfg),
                int(K),
                prop_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if K > 0 else None,
                qsel_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if qsel_f32 is not None else None,
                int(draft_mode),
                qcnt_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if qcnt_u32 is not None else None,
                int(draft_q_stride),
                qids_view,
                qprs_view,
                uacc_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if K > 0 else None,
                ctypes.c_float(float(u_final)),
                ctypes.byref(out_m),
                ctypes.byref(out_f),
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_target_verify_scratch failed (rc={rc})")
        acc = int(out_m.value)
        return h_out, props[:acc] + [int(out_f.value)], acc

    def sync(self) -> None:
        """Wait for any pending asynchronous GDP/DSA commit to complete."""
        if self._ptr is not None and self._lib is not None:
            self._lib.m5_target_sync(self._ptr)

    def commit_deltas(
        self, state: Any, start_pos: int, count: int, *, wait: bool = True
    ) -> None:
        """1-CB O(1) rollback of all 32 GDP layers to `count` accepted tokens."""
        state.position = int(start_pos) + int(count)
        rc = int(
            self._lib.m5_target_commit_deltas(
                self._ptr, int(count), self._gdp_views, len(self._blocks), 1 if wait else 0
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_target_commit_deltas failed (rc={rc})")

    def step_tree_greedy(
        self,
        x: mx.array | None,
        state: Any,
        spec_tree: Any,
        *,
        token_ids: list[int] | None = None,
        return_hidden_ref: bool = False,
    ) -> tuple[Any, list[int]]:
        """Pure Metal 4 speculative tree verification + indirect Cert5p1 greedy argmax."""
        return self.step(
            x,
            state,
            token_ids=token_ids,
            return_hidden_ref=return_hidden_ref,
            save_delta=True,
            score_mode=1,
            extra_seeds=[
                int(spec_tree.tokens[ch[0]]) if ch else -1
                for ch in spec_tree.children
            ],
            cert_allow_prune=True,
            cert_log_margin=0.0,
            spec_tree=spec_tree,
        )

    def commit_tree_path(
        self, state: Any, start_pos: int, path_nodes: list[int], *, wait: bool = True
    ) -> None:
        """1-CB O(1) commit of accepted tree path across all 32 GDP layers + in-place DSA tails."""
        cnt = len(path_nodes)
        path_u32 = (ctypes.c_uint32 * cnt)(*(int(v) for v in path_nodes))
        state.position = int(start_pos) + cnt
        rc = int(
            self._lib.m5_target_commit_tree_path(
                self._ptr,
                int(start_pos),
                cnt,
                path_u32,
                self._gdp_views,
                self._dsa_views,
                len(self._blocks),
                1 if wait else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"m5_target_commit_tree_path failed (rc={rc})")

    def close(self) -> None:
        if self._ptr is not None and self._lib is not None:
            self._lib.m5_target_destroy(self._ptr)
            self._ptr = None
        self._owned.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
