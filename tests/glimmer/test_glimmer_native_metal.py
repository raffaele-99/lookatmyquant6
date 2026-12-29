"""Live Apple Silicon Metal 4 compilation, kernel unit tests, and end-to-end parity
tests for `runtime_mlx.glimmer.native` against `mlx_lm.models.muse_glimmer.Model`.
"""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map
from mlx_lm.models.muse_glimmer import Model as MlxLmGlimmerModel
from mlx_lm.models.muse_glimmer import ModelArgs as MlxLmGlimmerArgs

from runtime_mlx.common.hot_embed import HotEmbedTable
from runtime_mlx.glimmer.native.native_decode import GLIMMER_LIN_Q3
from runtime_mlx.common.native_metal import LamqPtrView, mx_ptr_view, native_metal_enabled
from runtime_mlx.common.weight_codecs import (
    BF12Matrix,
    Cert5p1LM6,
    ZP16Scales,
    encode_bf12_exact,
    encode_cert5p1_lm6,
    try_encode_zp16,
)
from runtime_mlx.glimmer.native import (
    GLIMMER_LIN_BF12,
    GLIMMER_LIN_BF16,
    GLIMMER_LIN_CERT4P1,
    GLIMMER_LIN_CERT5P1,
    GLIMMER_LIN_Q4,
    GLIMMER_LIN_Q5,
    GLIMMER_LIN_Q6,
    GLIMMER_LIN_Q8,
    GLIMMER_LIN_ZP16,
    GlimmerLinearDesc,
    GlimmerNativeDecodeEngine,
    build_linear_desc,
    can_use_native_glimmer,
)

pytestmark = pytest.mark.skipif(
    not native_metal_enabled() or mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon Metal GPU with native Metal 4 enabled",
)


# ---------------------------------------------------------------------------
# Lightweight standalone hybrid cache matching GlimmerKVCache contract (#30/#32)
# ---------------------------------------------------------------------------


class _SyntheticHybridCache:
    """Matches `GlimmerKVCache` attribute layout for standalone `feat/glimmer-metal` tests."""

    def __init__(
        self,
        *,
        num_layers: int,
        layer_types: list[str],
        n_kv_heads: int,
        head_dim: int,
        swa_window: int,
        kv_mode: str = "bf16",
        max_seq: int = 128,
    ) -> None:
        self.num_layers = num_layers
        self.layer_types = list(layer_types)
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.swa_window = swa_window
        self.kv_mode = kv_mode
        self.global_bits = {"bf16": 0, "q8_0": 8, "q4_0": 4}[kv_mode]
        self.global_group_size = 32
        self.offset = 0
        self.alloc_gen = 0
        self.global_cap = 0

        self.swa_k: dict[int, mx.array] = {}
        self.swa_v: dict[int, mx.array] = {}
        self.global_k: dict[int, mx.array] = {}
        self.global_v: dict[int, mx.array] = {}
        self.global_k_scale: dict[int, mx.array] = {}
        self.global_k_bias: dict[int, mx.array] = {}
        self.global_v_scale: dict[int, mx.array] = {}
        self.global_v_bias: dict[int, mx.array] = {}
        self.ensure_allocated(max_seq, batch_size=1, dtype=mx.bfloat16)

    def ensure_allocated(self, needed: int, *, batch_size: int = 1, dtype: mx.Dtype = mx.bfloat16) -> None:
        if self.swa_k and needed <= self.global_cap:
            return
        new_cap = max(needed, self.global_cap * 2, 64)
        for li, lt in enumerate(self.layer_types):
            if lt == "sliding_attention":
                if li not in self.swa_k:
                    self.swa_k[li] = mx.zeros((batch_size, self.n_kv_heads, self.swa_window, self.head_dim), dtype=dtype)
                    self.swa_v[li] = mx.zeros((batch_size, self.n_kv_heads, self.swa_window, self.head_dim), dtype=dtype)
            else:
                if self.global_bits == 0:
                    nk = mx.zeros((batch_size, self.n_kv_heads, new_cap, self.head_dim), dtype=dtype)
                    nv = mx.zeros((batch_size, self.n_kv_heads, new_cap, self.head_dim), dtype=dtype)
                    if li in self.global_k and self.offset > 0:
                        nk[:, :, : self.offset, :] = self.global_k[li][:, :, : self.offset, :]
                        nv[:, :, : self.offset, :] = self.global_v[li][:, :, : self.offset, :]
                    self.global_k[li] = nk
                    self.global_v[li] = nv
                else:
                    w_dim = self.head_dim // (32 // self.global_bits)
                    g_dim = self.head_dim // self.global_group_size
                    nk = mx.zeros((batch_size, self.n_kv_heads, new_cap, w_dim), dtype=mx.uint32)
                    nv = mx.zeros((batch_size, self.n_kv_heads, new_cap, w_dim), dtype=mx.uint32)
                    nks = mx.zeros((batch_size, self.n_kv_heads, new_cap, g_dim), dtype=mx.bfloat16)
                    nkb = mx.zeros((batch_size, self.n_kv_heads, new_cap, g_dim), dtype=mx.bfloat16)
                    nvs = mx.zeros((batch_size, self.n_kv_heads, new_cap, g_dim), dtype=mx.bfloat16)
                    nvb = mx.zeros((batch_size, self.n_kv_heads, new_cap, g_dim), dtype=mx.bfloat16)
                    if li in self.global_k and self.offset > 0:
                        nk[:, :, : self.offset, :] = self.global_k[li][:, :, : self.offset, :]
                        nv[:, :, : self.offset, :] = self.global_v[li][:, :, : self.offset, :]
                        nks[:, :, : self.offset, :] = self.global_k_scale[li][:, :, : self.offset, :]
                        nkb[:, :, : self.offset, :] = self.global_k_bias[li][:, :, : self.offset, :]
                        nvs[:, :, : self.offset, :] = self.global_v_scale[li][:, :, : self.offset, :]
                        nvb[:, :, : self.offset, :] = self.global_v_bias[li][:, :, : self.offset, :]
                    self.global_k[li] = nk
                    self.global_v[li] = nv
                    self.global_k_scale[li] = nks
                    self.global_k_bias[li] = nkb
                    self.global_v_scale[li] = nvs
                    self.global_v_bias[li] = nvb
        self.global_cap = new_cap
        self.alloc_gen += 1
        mx.eval(
            *self.swa_k.values(),
            *self.swa_v.values(),
            *self.global_k.values(),
            *self.global_v.values(),
            *self.global_k_scale.values(),
            *self.global_k_bias.values(),
            *self.global_v_scale.values(),
            *self.global_v_bias.values(),
        )


def _cold_m6_ms(eng: GlimmerNativeDecodeEngine, run, repeats: int = 15) -> float:
    """Measure GPU ticks and host wait separately after a 64 MiB GPU cache sweep."""
    enable = eng._lib.glimmer_test_enable_timestamps
    enable.argtypes = [ctypes.c_void_p, ctypes.c_int]
    enable.restype = ctypes.c_int
    command_ms = eng._lib.glimmer_test_command_ms
    command_ms.argtypes = [ctypes.c_void_p]
    command_ms.restype = ctypes.c_double
    sweep = mx.arange(1 << 24, dtype=mx.uint32)
    mx.eval(sweep)
    run()  # Exclude first-use allocation and pipeline warm-up.
    # Bring the GPU out of its idle power state without warming the model.
    for _ in range(64):
        sweep = sweep + 1
        mx.eval(sweep)
    gpu, host = [], []
    assert enable(eng.handle, 1) == 0
    try:
        for _ in range(repeats):
            mx.eval(mx.sum(sweep))
            run()
            gpu.append(command_ms(eng.handle))
            host.append(eng.last_gpu_ms)
    finally:
        assert enable(eng.handle, 0) == 0
    assert all(0 < g <= h + 0.01 for g, h in zip(gpu, host))
    print(f"GPU {np.median(gpu):.4f} ms, submit-to-wait {np.median(host):.4f} ms")
    return float(np.median(gpu))


@pytest.fixture(scope="module")
def shared_engine() -> GlimmerNativeDecodeEngine:
    eng = GlimmerNativeDecodeEngine()
    yield eng
    eng.close()


# ---------------------------------------------------------------------------
# 1. Compilation, Metal 4 availability & strict DAG isolation
# ---------------------------------------------------------------------------


def test_metal4_compile_and_required_kernels(shared_engine: GlimmerNativeDecodeEngine) -> None:
    assert can_use_native_glimmer()
    assert shared_engine.supports_metal4
    macos_major = int(platform.mac_ver()[0].split(".")[0])
    assert shared_engine.metal_language_version == (410 if macos_major >= 27 else 400)
    required = [
        "glimmer_embed_gather_scaleless_rmsnorm_bf16",
        "glimmer_scaleless_rmsnorm_bf16",
        "glimmer_centered_rmsnorm_bf16",
        "glimmer_centered_rmsnorm_res_add_bf16",
        "glimmer_add_rms_res_rms_bf16",
        "glimmer_rmsnorm_bf16",
        "glimmer_prep_qkvg_bf16",
        "glimmer_prep_qkvg_q8",
        "glimmer_prep_qkvg_q4",
        "glimmer_swa_commit_ring_bf16",
        "glimmer_swa_restore_ring_bf16",
        *(f"glimmer_sdpa_nax_splitk_gate{tile}{mode}_{kind}"
          for tile in ("_hd64", "", "_hd256", "_m64")
          for mode in ("", "_sparse") for kind in ("bf16", "q4", "q8")),
        *(f"glimmer_global_env_build_{kind}" for kind in ("bf16", "q4", "q8")),
        "glimmer_global_env_score_nax",
        "glimmer_global_block_topk_select",
        "glimmer_sdpa_merge_gate_bf16",
        "glimmer_swiglu_bf16",
        "glimmer_logit_softcap_f32",
        "glimmer_copy_tap_bf16",
        "glimmer_zp16_q4_g64_t1_bf16",
        *(f"glimmer_nax{bm}_{kind}" for bm in (8, 16) for kind in ("q3", "q4", "zp16", "bf12")),
        "lamq_cert_prep_bf16_x",
        *(f"lamq_nax{bm}_cert{bits}p1_{op}_f32"
          for bm in (8, 16) for bits in (4, 5)
          for op in ("full", "filter", "gather", "affine", "affine_filter", "affine_gather")),
        "glimmer_cert4p1_full_t1_f32",
        "glimmer_cert5p1_full_t1_f32",
    ]
    for kname in required:
        assert shared_engine.has_kernel(kname), f"Missing Metal kernel: {kname}"


def test_metal4_compile_extra_fallback() -> None:
    eng = GlimmerNativeDecodeEngine(auto_load_common_extras=False)
    try:
        eng.compile_extra("fallback", """
            #include <metal_stdlib>
            #if __METAL_VERSION__ != 400
            #error This test kernel requires Metal 4.0
            #endif
            kernel void glimmer_test_msl400(device uint* out [[buffer(0)]]) { out[0] = 400; }
        """)
        assert eng.has_kernel("glimmer_test_msl400")
        assert eng.metal_language_version == 400
    finally:
        eng.close()


def test_strict_dag_isolation() -> None:
    """Importing `runtime_mlx.glimmer.native` must load ZERO qwen4/mistral5/legacy/torch modules."""
    code = (
        "import sys; import runtime_mlx.glimmer.native; "
        "bad = [m for m in sys.modules if any(m.startswith(p) for p in "
        "('runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch'))]; "
        "assert not bad, f'DAG violation: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# 2. Individual Fused Kernel Numerical Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("N_rows,D,eps,scale", [(4, 6656, 1e-5, 1.0), (16, 128, 1e-5, 3.87)])
def test_kernel_scaleless_rmsnorm(
    shared_engine: GlimmerNativeDecodeEngine,
    N_rows: int,
    D: int,
    eps: float,
    scale: float,
) -> None:
    rng = np.random.default_rng(101)
    x = mx.array(rng.standard_normal((N_rows, D)).astype(np.float32), dtype=mx.bfloat16)
    y = mx.zeros_like(x)
    mx.eval(x, y)

    rc = shared_engine._lib.glimmer_test_scaleless_rmsnorm(
        shared_engine.handle, N_rows, D, eps, scale, mx_ptr_view(x), mx_ptr_view(y)
    )
    assert rc == 0

    ref = (mx.fast.rms_norm(x.astype(mx.float32), None, eps) * scale).astype(mx.bfloat16)
    mx.eval(ref)
    max_diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff <= 2e-2, f"scaleless_rmsnorm max_diff={max_diff}"


@pytest.mark.parametrize("eps,w_dtype", [(1e-5, mx.bfloat16), (1e-8, mx.bfloat16), (1e-5, mx.float32), (1e-8, mx.float32), (1e-5, mx.float16), (1e-8, mx.float16)])
def test_kernel_centered_rmsnorm_and_res_add(
    shared_engine: GlimmerNativeDecodeEngine,
    eps: float,
    w_dtype: mx.Dtype,
) -> None:
    rng = np.random.default_rng(102)
    T, D = 4, 6656
    x = mx.array((rng.standard_normal((T, D)) * 0.7).astype(np.float32), dtype=mx.bfloat16)
    res = mx.array((rng.standard_normal((T, D)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    w = mx.array((rng.standard_normal((D,)) * 0.1).astype(np.float32), dtype=w_dtype)
    y = mx.zeros_like(x)
    out_res = mx.array(res)  # also verify in-place out == residual!
    mx.eval(x, res, w, y, out_res)

    w_is_f32 = {mx.bfloat16: 0, mx.float32: 1, mx.float16: 2}[w_dtype]
    rc = shared_engine._lib.glimmer_test_centered_rmsnorm(
        shared_engine.handle, T, D, eps, w_is_f32, mx_ptr_view(x), mx_ptr_view(w), mx_ptr_view(y)
    )
    assert rc == 0

    xf = x.astype(mx.float32)
    wf = 1.0 + w.astype(mx.float32)
    ref_norm = (mx.fast.rms_norm(xf, wf, eps)).astype(mx.bfloat16)
    mx.eval(ref_norm)
    diff_norm = float(mx.max(mx.abs(y.astype(mx.float32) - ref_norm.astype(mx.float32))).item())
    assert diff_norm <= 2e-2, f"centered_rmsnorm diff={diff_norm}"

    rc = shared_engine._lib.glimmer_test_centered_rmsnorm_res_add(
        shared_engine.handle,
        T,
        D,
        eps,
        w_is_f32,
        mx_ptr_view(x),
        mx_ptr_view(out_res),
        mx_ptr_view(w),
        mx_ptr_view(out_res),
    )
    assert rc == 0

    ref_res = (res.astype(mx.float32) + mx.fast.rms_norm(xf, wf, eps)).astype(mx.bfloat16)
    mx.eval(ref_res)
    diff_res = float(mx.max(mx.abs(out_res.astype(mx.float32) - ref_res.astype(mx.float32))).item())
    assert diff_res <= 2e-2, f"centered_rmsnorm_res_add diff={diff_res}"


@pytest.mark.parametrize("D", [6656, 8448])
@pytest.mark.parametrize("centered2", [False, True])
@pytest.mark.parametrize("w1_type", [0, 1, 2])
@pytest.mark.parametrize("w2_type", [0, 1, 2])
def test_kernel_add_rms_res_rms(shared_engine, D, centered2, w1_type, w2_type):
    lib = shared_engine._lib
    fn = lib.glimmer_test_add_rms_res_rms
    u32, f32 = ctypes.c_uint32, ctypes.c_float
    fn.argtypes = [ctypes.c_void_p, u32, u32, f32, f32] + [u32] * 6 + [LamqPtrView] * 7
    fn.restype = ctypes.c_int
    T, eps1, eps2 = 4, 1e-8, 1e-5
    dtypes = [mx.bfloat16, mx.float32, mx.float16]
    rng = np.random.default_rng(103)
    x = rng.standard_normal((T, D)).astype(np.float32)
    x[0] *= 1e-4
    x = mx.array(x, dtype=mx.bfloat16)
    residual = mx.array(rng.standard_normal((T, D)), dtype=mx.bfloat16)
    w1 = mx.array(rng.uniform(-0.5, 0.5, D), dtype=dtypes[w1_type])
    w2 = mx.array(rng.uniform(-0.5, 0.5, D) + (0 if centered2 else 1), dtype=dtypes[w2_type])
    # Subtracting one from [0.5, 1.5] is exact in FP32. Use the standalone centred kernel for both references.
    ref_w2 = w2 if centered2 else w2.astype(mx.float32) - 1.0
    ref_res, ref_norm = mx.zeros_like(x), mx.zeros_like(x)
    mx.eval(x, residual, w1, w2, ref_w2, ref_res, ref_norm)
    assert lib.glimmer_test_centered_rmsnorm_res_add(
        shared_engine.handle, T, D, eps1, w1_type,
        mx_ptr_view(x), mx_ptr_view(residual), mx_ptr_view(w1), mx_ptr_view(ref_res),
    ) == 0
    assert lib.glimmer_test_centered_rmsnorm(
        shared_engine.handle, T, D, eps2, w2_type if centered2 else 1,
        mx_ptr_view(ref_res), mx_ptr_view(ref_w2), mx_ptr_view(ref_norm),
    ) == 0

    for n_taps, slot, layout in [(0, 0, 0), (3, 1, 0), (3, 1, 1)]:
        # Exercise in-place residual updates last.
        res_out = residual if layout else mx.zeros_like(x)
        y_norm = mx.zeros_like(x)
        taps = mx.zeros((T, n_taps, D) if layout else (n_taps, T, D), dtype=mx.bfloat16)
        mx.eval(res_out, y_norm, taps)
        assert fn(
            shared_engine.handle, T, D, eps1, eps2, w1_type, w2_type, centered2, n_taps, slot, layout,
            mx_ptr_view(x), mx_ptr_view(residual), mx_ptr_view(w1), mx_ptr_view(w2),
            mx_ptr_view(res_out), mx_ptr_view(y_norm), mx_ptr_view(taps) if n_taps else LamqPtrView(),
        ) == 0
        assert mx.array_equal(res_out.view(mx.uint16), ref_res.view(mx.uint16)).item()
        assert mx.array_equal(y_norm.view(mx.uint16), ref_norm.view(mx.uint16)).item()
        if n_taps:
            planes = taps.transpose(1, 0, 2) if layout else taps
            assert mx.array_equal(planes[slot].view(mx.uint16), ref_res.view(mx.uint16)).item()
            assert not mx.any(planes[0]).item() and not mx.any(planes[2]).item()


@pytest.mark.parametrize("is_sliding,use_rope,kv_bits,start_pos,T", [
    (1, 1, 0, 0, 1),
    (1, 1, 0, 17, 4),
    (1, 1, 0, 14, 4),   # wraps across swa_window=16!
    (0, 0, 0, 5, 4),    # global NoPE BF16
    (0, 0, 8, 5, 4),    # global NoPE q8_0
    (0, 0, 4, 5, 4),    # global NoPE q4_0
])
def test_kernel_prep_qkvg(
    shared_engine: GlimmerNativeDecodeEngine,
    is_sliding: int,
    use_rope: int,
    kv_bits: int,
    start_pos: int,
    T: int,
) -> None:
    rng = np.random.default_rng(103 + start_pos + kv_bits)
    n_heads, n_kv, hd = 32, 2, 128
    Q_dim, KV_dim = n_heads * hd, n_kv * hd
    swa_window, kv_cap = 16, 64
    eps, qk_scale, rope_theta = 1e-5, 3.87, 500000.0

    qkvg = mx.array((rng.standard_normal((T, 2 * Q_dim + 2 * KV_dim)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    q_out = mx.zeros((n_heads, T, hd), dtype=mx.bfloat16)
    gate_out = mx.zeros((T, Q_dim), dtype=mx.bfloat16)

    if is_sliding:
        k_cache = mx.zeros((1, n_kv, swa_window, hd), dtype=mx.bfloat16)
        v_cache = mx.zeros((1, n_kv, swa_window, hd), dtype=mx.bfloat16)
        ks = kb = vs = vb = None
    elif kv_bits == 0:
        k_cache = mx.zeros((1, n_kv, kv_cap, hd), dtype=mx.bfloat16)
        v_cache = mx.zeros((1, n_kv, kv_cap, hd), dtype=mx.bfloat16)
        ks = kb = vs = vb = None
    else:
        w_dim = hd // (32 // kv_bits)
        g_dim = hd // 32
        k_cache = mx.zeros((1, n_kv, kv_cap, w_dim), dtype=mx.uint32)
        v_cache = mx.zeros((1, n_kv, kv_cap, w_dim), dtype=mx.uint32)
        ks = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        kb = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        vs = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        vb = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)

    to_eval = [qkvg, q_out, gate_out, k_cache, v_cache] + [a for a in (ks, kb, vs, vb) if a is not None]
    mx.eval(*to_eval)

    rc = shared_engine._lib.glimmer_test_prep_qkvg(
        shared_engine.handle,
        T, n_heads, n_kv, hd,
        start_pos, swa_window, kv_cap,
        is_sliding, use_rope, rope_theta, eps, qk_scale, kv_bits,
        mx_ptr_view(qkvg),
        mx_ptr_view(q_out),
        mx_ptr_view(gate_out),
        mx_ptr_view(k_cache), mx_ptr_view(ks), mx_ptr_view(kb),
        mx_ptr_view(v_cache), mx_ptr_view(vs), mx_ptr_view(vb),
    )
    assert rc == 0

    # MLX reference matching `mlx_lm.models.muse_glimmer.Attention`
    q_raw = qkvg[:, :Q_dim].reshape(1, T, n_heads, hd)
    k_raw = qkvg[:, Q_dim : Q_dim + KV_dim].reshape(1, T, n_kv, hd)
    v_raw = qkvg[:, Q_dim + KV_dim : Q_dim + 2 * KV_dim].reshape(1, T, n_kv, hd)
    g_ref = qkvg[:, Q_dim + 2 * KV_dim :]

    q_ref = (mx.fast.rms_norm(q_raw.astype(mx.float32), None, eps) * qk_scale).transpose(0, 2, 1, 3)
    k_ref = mx.fast.rms_norm(k_raw.astype(mx.float32), None, eps).transpose(0, 2, 1, 3)
    v_ref = v_raw.transpose(0, 2, 1, 3)
    if use_rope:
        rope = nn.RoPE(hd, traditional=False, base=rope_theta)
        q_ref = rope(q_ref, offset=start_pos)
        k_ref = rope(k_ref, offset=start_pos)
    q_ref = q_ref[0].astype(mx.bfloat16)
    k_ref = k_ref[0].astype(mx.bfloat16)
    v_ref = v_ref[0].astype(mx.bfloat16)
    mx.eval(q_ref, k_ref, v_ref, g_ref)

    assert float(mx.max(mx.abs(gate_out.astype(mx.float32) - g_ref.astype(mx.float32))).item()) == 0.0
    q_diff = float(mx.max(mx.abs(q_out.astype(mx.float32) - q_ref.astype(mx.float32))).item())
    assert q_diff <= 5e-2, f"prep_qkvg Q diff={q_diff}"

    if is_sliding:
        for t in range(T):
            slot = (start_pos + t) % swa_window
            kd = float(mx.max(mx.abs(k_cache[0, :, slot, :].astype(mx.float32) - k_ref[:, t, :].astype(mx.float32))).item())
            vd = float(mx.max(mx.abs(v_cache[0, :, slot, :].astype(mx.float32) - v_ref[:, t, :].astype(mx.float32))).item())
            assert kd <= 2e-2 and vd == 0.0
    elif kv_bits == 0:
        kd = float(mx.max(mx.abs(k_cache[0, :, start_pos : start_pos + T, :].astype(mx.float32) - k_ref.astype(mx.float32))).item())
        vd = float(mx.max(mx.abs(v_cache[0, :, start_pos : start_pos + T, :].astype(mx.float32) - v_ref.astype(mx.float32))).item())
        assert kd <= 2e-2 and vd == 0.0
    else:
        assert ks is not None and kb is not None and vs is not None and vb is not None
        k_deq = mx.dequantize(
            k_cache[0, :, start_pos : start_pos + T, :],
            ks[0, :, start_pos : start_pos + T, :],
            kb[0, :, start_pos : start_pos + T, :],
            group_size=32,
            bits=kv_bits,
        )
        v_deq = mx.dequantize(
            v_cache[0, :, start_pos : start_pos + T, :],
            vs[0, :, start_pos : start_pos + T, :],
            vb[0, :, start_pos : start_pos + T, :],
            group_size=32,
            bits=kv_bits,
        )
        mx.eval(k_deq, v_deq)
        tol = 0.05 if kv_bits == 8 else 0.45
        assert float(mx.max(mx.abs(k_deq.astype(mx.float32) - k_ref.astype(mx.float32))).item()) <= tol
        assert float(mx.max(mx.abs(v_deq.astype(mx.float32) - v_ref.astype(mx.float32))).item()) <= tol


@pytest.mark.parametrize("T,is_sliding,kv_bits,n_splits", [
    (1, 1, 0, 1),
    (1, 1, 0, 4),
    (4, 1, 0, 1),
    (4, 1, 0, 4),
    (1, 0, 0, 1),
    (4, 0, 0, 4),
    (1, 0, 8, 4),
    (4, 0, 8, 4),
    (1, 0, 4, 4),
    (4, 0, 4, 4),
])
def test_kernel_sdpa_splitk_gate_16to1_gqa(
    shared_engine: GlimmerNativeDecodeEngine,
    T: int,
    is_sliding: int,
    kv_bits: int,
    n_splits: int,
) -> None:
    """Verify exact 16:1 GQA (32Q/2KV hd=128) split-K SDPA + `* sigmoid(gate)` across BF16/Q8/Q4."""
    rng = np.random.default_rng(200 + T * 10 + kv_bits + n_splits)
    n_heads, n_kv, hd = 32, 2, 128
    swa_window = 32
    kv_cap = 96
    start_pos = 40 if is_sliding else 36  # tests SWA ring wraparound (> swa_window)!
    total_len = start_pos + T

    q = mx.array((rng.standard_normal((n_heads, T, hd)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    k_full = mx.array((rng.standard_normal((1, n_kv, total_len, hd)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v_full = mx.array((rng.standard_normal((1, n_kv, total_len, hd)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    gate = mx.array((rng.standard_normal((T, n_heads * hd)) * 0.8).astype(np.float32), dtype=mx.bfloat16)
    out = mx.zeros((T, n_heads * hd), dtype=mx.bfloat16)

    if is_sliding:
        k_cache = mx.zeros((1, n_kv, swa_window, hd), dtype=mx.bfloat16)
        v_cache = mx.zeros((1, n_kv, swa_window, hd), dtype=mx.bfloat16)
        # Fill ring with the latest swa_window entries up to total_len - 1
        # (for standalone test without stage_swa, keep total_len - start_pos <= swa_window)
        lo_valid = max(0, total_len - swa_window)
        for p in range(lo_valid, total_len):
            slot = p % swa_window
            k_cache[:, :, slot, :] = k_full[:, :, p, :]
            v_cache[:, :, slot, :] = v_full[:, :, p, :]
        ks = kb = vs = vb = None
        k_ref_full = k_full
        v_ref_full = v_full
    elif kv_bits == 0:
        k_cache = mx.zeros((1, n_kv, kv_cap, hd), dtype=mx.bfloat16)
        v_cache = mx.zeros((1, n_kv, kv_cap, hd), dtype=mx.bfloat16)
        k_cache[:, :, :total_len, :] = k_full
        v_cache[:, :, :total_len, :] = v_full
        ks = kb = vs = vb = None
        k_ref_full = k_full
        v_ref_full = v_full
    else:
        kq, ksc, kbi = mx.quantize(k_full, group_size=32, bits=kv_bits)
        vq, vsc, vbi = mx.quantize(v_full, group_size=32, bits=kv_bits)
        k_ref_full = mx.dequantize(kq, ksc, kbi, group_size=32, bits=kv_bits)
        v_ref_full = mx.dequantize(vq, vsc, vbi, group_size=32, bits=kv_bits)
        w_dim = kq.shape[-1]
        g_dim = ksc.shape[-1]
        k_cache = mx.zeros((1, n_kv, kv_cap, w_dim), dtype=mx.uint32)
        v_cache = mx.zeros((1, n_kv, kv_cap, w_dim), dtype=mx.uint32)
        ks = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        kb = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        vs = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        vb = mx.zeros((1, n_kv, kv_cap, g_dim), dtype=mx.bfloat16)
        k_cache[:, :, :total_len, :] = kq
        v_cache[:, :, :total_len, :] = vq
        ks[:, :, :total_len, :] = ksc
        kb[:, :, :total_len, :] = kbi
        vs[:, :, :total_len, :] = vsc
        vb[:, :, :total_len, :] = vbi

    to_eval = [q, k_cache, v_cache, gate, out] + [a for a in (ks, kb, vs, vb) if a is not None]
    mx.eval(*to_eval)

    # Note: for SWA with T=4 and direct ring (stage_swa=0), t=0..2 only read positions
    # >= max(0, total_len - swa_window) = start_pos + T - swa_window; let's verify exact causal reference!
    rc = shared_engine._lib.glimmer_test_sdpa_splitk_gate(
        shared_engine.handle,
        T, n_heads, n_kv, hd,
        start_pos, swa_window, kv_cap,
        is_sliding, kv_bits, n_splits,
        mx_ptr_view(q),
        mx_ptr_view(k_cache), mx_ptr_view(ks), mx_ptr_view(kb),
        mx_ptr_view(v_cache), mx_ptr_view(vs), mx_ptr_view(vb),
        mx_ptr_view(gate),
        mx_ptr_view(out),
    )
    assert rc == 0

    # Exact FP32 reference matching what is in cache
    scale = hd ** -0.5
    qf = q.astype(mx.float32)
    kf = k_ref_full[0].astype(mx.float32)
    vf = v_ref_full[0].astype(mx.float32)
    ref_rows = []
    for t in range(T):
        hi_k = start_pos + t + 1
        lo_k = max(0, hi_k - swa_window) if is_sliding else 0
        # For SWA direct-ring test (without staging), slot p%W holds latest value written at lo_valid..total_len-1
        k_slice = mx.stack([k_cache[0, :, p % swa_window, :].astype(mx.float32) for p in range(lo_k, hi_k)], axis=1) if is_sliding else kf[:, lo_k:hi_k, :]
        v_slice = mx.stack([v_cache[0, :, p % swa_window, :].astype(mx.float32) for p in range(lo_k, hi_k)], axis=1) if is_sliding else vf[:, lo_k:hi_k, :]
        k_rep = mx.repeat(k_slice, n_heads // n_kv, axis=0)
        v_rep = mx.repeat(v_slice, n_heads // n_kv, axis=0)
        scores = mx.sum(qf[:, t : t + 1, :] * k_rep, axis=-1) * scale  # [n_heads, count]
        probs = mx.softmax(scores, axis=-1)
        o_t = mx.sum(probs[:, :, None] * v_rep, axis=1).reshape(-1)
        g_t = mx.sigmoid(gate[t].astype(mx.float32))
        ref_rows.append((o_t * g_t).astype(mx.bfloat16))
    ref = mx.stack(ref_rows, axis=0)
    mx.eval(ref)

    max_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff <= 2e-2, f"sdpa_splitk_gate(T={T}, sliding={is_sliding}, bits={kv_bits}, sp={n_splits}) max_diff={max_diff}"
    a, b = out.astype(mx.float32), ref.astype(mx.float32)
    assert (mx.sum(a * b) / mx.sqrt(mx.sum(a * a) * mx.sum(b * b))).item() > 0.9999


@pytest.mark.parametrize("T,I", [(1, 19968), (4, 19968), (8, 512)])
def test_kernel_swiglu(shared_engine: GlimmerNativeDecodeEngine, T: int, I: int) -> None:
    rng = np.random.default_rng(301)
    gu = mx.array((rng.standard_normal((T, 2 * I)) * 0.8).astype(np.float32), dtype=mx.bfloat16)
    out = mx.zeros((T, I), dtype=mx.bfloat16)
    mx.eval(gu, out)

    rc = shared_engine._lib.glimmer_test_swiglu(
        shared_engine.handle, T, I, mx_ptr_view(gu), mx_ptr_view(out)
    )
    assert rc == 0

    g = gu[:, :I].astype(mx.float32)
    u = gu[:, I:].astype(mx.float32)
    ref = (nn.silu(g) * u).astype(mx.bfloat16)
    mx.eval(ref)
    max_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff <= 2e-2, f"swiglu max_diff={max_diff}"


@pytest.mark.parametrize("T,V,top_k", [(1, 2048, 8), (4, 8192, 16)])
def test_kernel_logit_softcap_argmax_topk(
    shared_engine: GlimmerNativeDecodeEngine, T: int, V: int, top_k: int
) -> None:
    rng = np.random.default_rng(401)
    mult = 0.19611613513818404
    cap = 20.0
    x = mx.array((rng.standard_normal((T, V)) * 25.0).astype(np.float32))
    y = mx.zeros_like(x)
    mx.eval(x, y)

    out_argmax = (ctypes.c_uint32 * T)()
    out_tk_ids = (ctypes.c_uint32 * (T * top_k))()
    out_tk_vals = (ctypes.c_float * (T * top_k))()

    rc = shared_engine._lib.glimmer_test_logit_softcap(
        shared_engine.handle,
        T, V, mult, cap, top_k,
        mx_ptr_view(x), mx_ptr_view(y),
        out_argmax, out_tk_ids, out_tk_vals,
    )
    assert rc == 0

    ref = mx.tanh((x * mult) / cap) * cap
    mx.eval(ref)
    max_diff = float(mx.max(mx.abs(y - ref)).item())
    assert max_diff <= 1e-5, f"logit_softcap max_diff={max_diff}"

    ref_np = np.asarray(ref, dtype=np.float32)
    for t in range(T):
        order = np.argsort(-ref_np[t], kind="stable")
        assert int(out_argmax[t]) == int(order[0])
        got_ids = [int(out_tk_ids[t * top_k + k]) for k in range(top_k)]
        got_vals = [float(out_tk_vals[t * top_k + k]) for k in range(top_k)]
        assert got_ids == [int(order[k]) for k in range(top_k)]
        np.testing.assert_allclose(got_vals, ref_np[t, order[:top_k]], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("T", [1, 4, 8, 10, 16])
def test_linear_dispatch_all_formats(shared_engine: GlimmerNativeDecodeEngine, T: int) -> None:
    """Verify Q4/Q5/Q6/Q8_G64, ZP16, BF12-Exact, BF16, Cert4p1, Cert5p1, and GS=32 affine."""
    rng = np.random.default_rng(500 + T)
    M, K = 1024, 512
    x = mx.array((rng.standard_normal((T, K)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    w_bf = mx.array((rng.standard_normal((M, K)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x, w_bf)

    # 1. BF16 (BF16 out & F32 out)
    for out_f32 in (0, 1):
        pinned: list[Any] = []
        lin_mod = nn.Linear(K, M, bias=False)
        lin_mod.weight = w_bf
        desc = build_linear_desc(lin_mod, pinned)
        assert desc.kind == GLIMMER_LIN_BF16
        y = mx.zeros((T, M), dtype=mx.float32 if out_f32 else mx.bfloat16)
        mx.eval(y)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc), T, out_f32, mx_ptr_view(x), mx_ptr_view(y)
        )
        assert rc == 0
        ref = x.astype(mx.float32) @ w_bf.astype(mx.float32).T
        mx.eval(ref)
        tol = 2e-2 if not out_f32 else 2e-3
        assert float(mx.max(mx.abs(y.astype(mx.float32) - ref)).item()) <= tol

    # 2. Affine Q4, Q5, Q6, Q8 (group_size=64, plus group_size=32 fallback!)
    for bits, gs, exp_kind in [
        (4, 64, GLIMMER_LIN_Q4),
        (5, 64, GLIMMER_LIN_Q5),
        (6, 64, GLIMMER_LIN_Q6),
        (8, 64, GLIMMER_LIN_Q8),
        (4, 32, GLIMMER_LIN_Q4),
    ]:
        wq, sc, bi = mx.quantize(w_bf, group_size=gs, bits=bits)
        mx.eval(wq, sc, bi)

        from types import SimpleNamespace

        for out_f32 in (0, 1):
            pinned = []
            desc = build_linear_desc(
                SimpleNamespace(
                    mode="affine",
                    out_features=M,
                    in_features=K,
                    weight=wq,
                    scales=sc,
                    biases=bi,
                    bits=bits,
                    group_size=gs,
                ),
                pinned,
            )
            assert desc.kind == exp_kind
            y = mx.zeros((T, M), dtype=mx.float32 if out_f32 else mx.bfloat16)
            mx.eval(y)
            rc = shared_engine._lib.glimmer_test_linear(
                shared_engine.handle, ctypes.byref(desc), T, out_f32, mx_ptr_view(x), mx_ptr_view(y)
            )
            assert rc == 0
            ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=gs, bits=bits)
            mx.eval(ref)
            diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())
            assert diff <= 3e-2, f"Q{bits}_G{gs} f32={out_f32} T={T} diff={diff}"

    # 3. ZP16 (Q4_G64 + ZP16Scales)
    wq4, sc4, bi4 = mx.quantize(w_bf, group_size=64, bits=4)
    mx.eval(wq4, sc4, bi4)
    zp = try_encode_zp16(sc4, bi4, bits=4)
    assert zp is not None

    for out_f32 in (0, 1):
        pinned = []
        desc = build_linear_desc(
            SimpleNamespace(mode="zp16", out_features=M, in_features=K, weight=wq4, zp=zp),
            pinned,
        )
        assert desc.kind == GLIMMER_LIN_ZP16
        y = mx.zeros((T, M), dtype=mx.float32 if out_f32 else mx.bfloat16)
        mx.eval(y)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc), T, out_f32, mx_ptr_view(x), mx_ptr_view(y)
        )
        assert rc == 0
        ref = mx.quantized_matmul(x, wq4, sc4, bi4, transpose=True, group_size=64, bits=4)
        mx.eval(ref)
        diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 3e-2, f"ZP16 f32={out_f32} T={T} diff={diff}"

    # 4. BF12-Exact
    bf12 = encode_bf12_exact(w_bf)
    assert bf12 is not None
    for out_f32 in (0, 1):
        pinned = []
        desc = build_linear_desc(bf12, pinned)
        assert desc.kind == GLIMMER_LIN_BF12
        y = mx.zeros((T, M), dtype=mx.float32 if out_f32 else mx.bfloat16)
        mx.eval(y)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc), T, out_f32, mx_ptr_view(x), mx_ptr_view(y)
        )
        assert rc == 0
        ref = x.astype(mx.float32) @ w_bf.astype(mx.float32).T
        mx.eval(ref)
        diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref)).item())
        assert diff <= 3e-2, f"BF12 f32={out_f32} T={T} diff={diff}"

    # 5. Cert5p1 (LUT mode using real `encode_cert5p1_lm6` + affine mode + FWHT-128) & Cert4p1
    if T <= 4:
        Mc, Kc = 512, 1024
        xc = mx.array((rng.standard_normal((T, Kc)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
        book64 = mx.array(np.linspace(-2.0, 2.0, 64, dtype=np.float32), dtype=mx.float16)
        codes_6 = rng.integers(0, 64, size=(Mc, Kc), dtype=np.uint32)
        c4 = codes_6.reshape(Mc, Kc // 4, 4)
        packed24 = c4[..., 0] | (c4[..., 1] << 6) | (c4[..., 2] << 12) | (c4[..., 3] << 18)
        b0 = (packed24 & 0xFF).astype(np.uint8)
        b1 = ((packed24 >> 8) & 0xFF).astype(np.uint8)
        b2 = ((packed24 >> 16) & 0xFF).astype(np.uint8)
        codes_u8 = mx.array(np.stack([b0, b1, b2], axis=-1).reshape(Mc, (Kc * 6) // 8))
        sc_f16 = mx.array(rng.uniform(0.02, 0.05, size=(Mc,)).astype(np.float32), dtype=mx.float16)
        mx.eval(xc, book64, codes_u8, sc_f16)
        cert5 = encode_cert5p1_lm6(codes_u8, sc_f16, Mc, Kc, book=book64)
        assert cert5 is not None

        pinned = []
        desc = build_linear_desc(
            SimpleNamespace(
                mode="cert5p1",
                out_features=Mc,
                in_features=Kc,
                cert5p1=cert5,
                book=book64,
                biases=None,
                bits=6,
                group_size=64,
            ),
            pinned,
        )
        assert desc.kind == GLIMMER_LIN_CERT5P1
        y = mx.zeros((T, Mc), dtype=mx.float32)
        mx.eval(y)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc), T, 1, mx_ptr_view(xc), mx_ptr_view(y)
        )
        assert rc == 0
        w_ref = book64[mx.array(codes_6)].astype(mx.float32) * sc_f16.astype(mx.float32)[:, None]
        ref = xc.astype(mx.float32) @ w_ref.T
        mx.eval(ref)
        diff = float(mx.max(mx.abs(y - ref)).item())
        assert diff <= 2e-2, f"Cert5p1 LUT T={T} diff={diff}"

        # 5b. Cert5p1 with FWHT-128 + signs input rotation
        signs_f32 = mx.array(rng.choice([-1.0, 1.0], size=(Kc,)).astype(np.float32))
        mx.eval(signs_f32)
        pinned = []
        desc_rot = build_linear_desc(
            SimpleNamespace(
                mode="cert5p1",
                out_features=Mc,
                in_features=Kc,
                cert5p1=cert5,
                book=book64,
                biases=None,
                signs=signs_f32,
                use_fwht128=True,
                bits=6,
                group_size=64,
            ),
            pinned,
        )
        y_rot = mx.zeros((T, Mc), dtype=mx.float32)
        mx.eval(y_rot)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc_rot), T, 1, mx_ptr_view(xc), mx_ptr_view(y_rot)
        )
        assert rc == 0
        # Reference block-128 FWHT
        x_np = np.asarray(xc.astype(mx.float32)) * np.asarray(signs_f32)[None, :]
        x_blk = x_np.reshape(T, Kc // 128, 128).copy()
        h_step = 1
        while h_step < 128:
            x_v = x_blk.reshape(T, Kc // 128, 128 // (2 * h_step), 2, h_step)
            u = x_v[..., 0, :].copy()
            v = x_v[..., 1, :].copy()
            x_v[..., 0, :] = u + v
            x_v[..., 1, :] = u - v
            h_step *= 2
        x_rot_ref = mx.array((x_blk.reshape(T, Kc) / np.sqrt(128.0)).astype(np.float32), dtype=mx.float16).astype(mx.float32)
        ref_rot = x_rot_ref @ w_ref.T
        mx.eval(ref_rot)
        diff_rot = float(mx.max(mx.abs(y_rot - ref_rot)).item())
        assert diff_rot <= 3e-2, f"Cert5p1 FWHT-128 T={T} diff={diff_rot}"

        # 6. Cert4p1 (5-bit LUT mode + affine group-64 mode: hi4 + lo1)
        book32 = mx.array(np.linspace(-2.0, 2.0, 32, dtype=np.float32), dtype=mx.float16)
        codes_5 = rng.integers(0, 32, size=(Mc, Kc), dtype=np.uint32)
        hi4_vals = (codes_5 >> 1).reshape(Mc, Kc // 8, 8)
        hi4_u32 = np.zeros((Mc, Kc // 8), dtype=np.uint32)
        for j in range(8):
            hi4_u32 |= hi4_vals[:, :, j] << (j * 4)
        lo1_vals = (codes_5 & 1).reshape(Mc, Kc // 32, 32)
        lo1_u32 = np.zeros((Mc, Kc // 32), dtype=np.uint32)
        for j in range(32):
            lo1_u32 |= lo1_vals[:, :, j] << j

        pinned = []
        desc = build_linear_desc(
            SimpleNamespace(
                mode="cert4p1",
                out_features=Mc,
                in_features=Kc,
                hi_codes=mx.array(hi4_u32),
                lo1_u32=mx.array(lo1_u32),
                scales=sc_f16,
                biases=None,
                book=book32,
                bits=5,
                group_size=64,
            ),
            pinned,
        )
        assert desc.kind == GLIMMER_LIN_CERT4P1
        y = mx.zeros((T, Mc), dtype=mx.float32)
        mx.eval(y)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc), T, 1, mx_ptr_view(xc), mx_ptr_view(y)
        )
        assert rc == 0
        w_ref4 = book32[mx.array(codes_5)].astype(mx.float32) * sc_f16.astype(mx.float32)[:, None]
        ref4 = xc.astype(mx.float32) @ w_ref4.T
        mx.eval(ref4)
        diff4 = float(mx.max(mx.abs(y - ref4)).item())
        assert diff4 <= 2e-2, f"Cert4p1 LUT T={T} diff={diff4}"

        # 6b. Cert4p1 affine group-64 bitplane mode
        sc_g64 = mx.array(rng.uniform(0.005, 0.02, size=(Mc, Kc // 64)).astype(np.float32), dtype=mx.bfloat16)
        bi_g64 = mx.array(rng.uniform(-0.2, 0.2, size=(Mc, Kc // 64)).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(sc_g64, bi_g64)
        pinned = []
        desc_aff = build_linear_desc(
            SimpleNamespace(
                mode="cert4p1",
                out_features=Mc,
                in_features=Kc,
                hi_codes=mx.array(hi4_u32),
                lo1_u32=mx.array(lo1_u32),
                scales=sc_g64,
                biases=bi_g64,
                book=None,
                bits=5,
                group_size=64,
            ),
            pinned,
        )
        y_aff = mx.zeros((T, Mc), dtype=mx.float32)
        mx.eval(y_aff)
        rc = shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc_aff), T, 1, mx_ptr_view(xc), mx_ptr_view(y_aff)
        )
        assert rc == 0
        w_aff4 = (
            mx.array(codes_5.astype(np.float32)).reshape(Mc, Kc // 64, 64)
            * sc_g64.astype(mx.float32)[:, :, None]
            + bi_g64.astype(mx.float32)[:, :, None]
        ).reshape(Mc, Kc)
        ref_aff4 = xc.astype(mx.float32) @ w_aff4.T
        mx.eval(ref_aff4)
        diff_aff4 = float(mx.max(mx.abs(y_aff - ref_aff4)).item())
        assert diff_aff4 <= 2e-2, f"Cert4p1 affine T={T} diff={diff_aff4}"


# ---------------------------------------------------------------------------
# 3. End-to-End Multi-Layer Parity vs `mlx_lm.models.muse_glimmer.Model`
# ---------------------------------------------------------------------------


def _make_tiny_glimmer(
    *,
    seed: int = 777,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_layers: int = 4,
    num_heads: int = 32,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    vocab_size: int = 512,
    sliding_window: int = 12,
) -> MlxLmGlimmerModel:
    mx.random.seed(seed)
    args = MlxLmGlimmerArgs(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        sliding_window=sliding_window,
    )
    model = MlxLmGlimmerModel(args)
    # Initialize centered norm weights with small non-zero values so (1+w) is thoroughly exercised
    rng = np.random.default_rng(seed)
    for layer in model.layers:
        layer.input_layernorm.weight = mx.array((rng.standard_normal(hidden_size) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        layer.post_attention_layernorm.weight = mx.array((rng.standard_normal(hidden_size) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        layer.pre_feedforward_layernorm.weight = mx.array((rng.standard_normal(hidden_size) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        layer.post_feedforward_layernorm.weight = mx.array((rng.standard_normal(hidden_size) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    model.model.norm.weight = mx.array((1.0 + rng.standard_normal(hidden_size) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    # Cast linear weights to BF16 (matching real checkpoint dtypes)
    model.update(tree_map(lambda a: a.astype(mx.bfloat16), model.parameters()))
    mx.eval(model.parameters())
    return model


def _capture_mlx_reference(
    model: MlxLmGlimmerModel,
    tokens: list[int],
    tap_layers: list[int],
) -> tuple[mx.array, dict[int, mx.array]]:
    """Run ground-truth `mlx_lm.models.muse_glimmer.Model` while capturing exact `LayerOutputs`."""
    inp = mx.array([tokens], dtype=mx.int32)
    h = model.model.embed_tokens(inp)
    h = mx.fast.rms_norm(h, None, model.model.embed_eps)
    cache = model.make_cache()
    masks = model.model._masks(h, cache)
    tapped: dict[int, mx.array] = {}
    for li, (layer, c, mask) in enumerate(zip(model.model.layers, cache, masks)):
        h = layer(h, mask, c)
        if li in tap_layers:
            tapped[li] = h
    h = model.model.norm(h)
    out = model.lm_head(h) * model.args.output_multiplier
    cap = model.args.final_logit_softcapping
    logits = mx.tanh(out / cap) * cap
    mx.eval(logits, *tapped.values())
    return logits, tapped


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
def test_e2e_synthetic_glimmer_t1_and_t4_and_taps(kv_mode: str) -> None:
    """End-to-end 4-layer 16:1 GQA (32Q/2KV hd=128) parity vs `mlx_lm.models.muse_glimmer.Model`:
    - T=1 decode across SWA wraparound (`sliding_window=12`, 18 tokens total)
    - T=4 causal block verify BEFORE & AFTER SWA wraparound
    - DFlash-2 `LayerOutputs` tapped hidden state check
    - Speculative rollback after SWA wraparound
    """
    model = _make_tiny_glimmer(
        seed=777,
        hidden_size=256,
        intermediate_size=512,
        num_layers=4,
        num_heads=32,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=512,
        sliding_window=12,
    )
    args = model.args
    tokens = [5, 19, 42, 7, 101, 203, 14, 88, 300, 12, 77, 99, 150, 211, 3, 64, 180, 255]
    tap_layers = [1, 3]

    # Build an exact FP32-compute reference from the same BF16 weights so tie-breaking
    # and accumulated hidden-state parity reflect true precision without mlx_lm BF16 tie clipping.
    ref_model_f32 = _make_tiny_glimmer(
        seed=777,
        hidden_size=256,
        intermediate_size=512,
        num_layers=4,
        num_heads=32,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=512,
        sliding_window=12,
    )
    ref_model_f32.update(tree_map(lambda a: a.astype(mx.float32), ref_model_f32.parameters()))
    mx.eval(ref_model_f32.parameters())
    ref_logits, ref_taps = _capture_mlx_reference(ref_model_f32, tokens, tap_layers)

    eng = GlimmerNativeDecodeEngine(model)
    try:
        # 1. Mixed T=1 decode + T=4 block verify crossing SWA-12 wraparound!
        cache = _SyntheticHybridCache(
            num_layers=args.num_hidden_layers,
            layer_types=args.layer_types,
            n_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            swa_window=args.sliding_window,
            kv_mode=kv_mode,
            max_seq=64,
        )

        got_logits_parts: list[mx.array] = []
        got_taps: dict[int, list[mx.array]] = {li: [] for li in tap_layers}

        # Tokens 0..3 via T=4 verify_block
        lg, tp = eng.verify_block(tokens[0:4], cache, capture_layers=tap_layers)
        got_logits_parts.append(lg)
        assert tp is not None
        for li in tap_layers:
            got_taps[li].append(tp[li])

        # Tokens 4..10 via T=1 step
        for tok in tokens[4:11]:
            lg, tp = eng.step(tok, cache, capture_layers=tap_layers)
            got_logits_parts.append(lg)
            assert tp is not None
            for li in tap_layers:
                got_taps[li].append(tp[li])

        # Tokens 11..14 via T=4 verify_block (crosses sliding_window=12 boundary!)
        # Also test speculative rollback: propose wrong tokens [400, 401] at slots 2..3,
        # roll back to n_keep=2 (pos 13), then verify real [tokens[13], tokens[14]]!
        pos_before_spec = cache.offset  # 11
        lg_spec, tp_spec = eng.verify_block([tokens[11], tokens[12], 400, 401], cache, capture_layers=tap_layers)
        assert cache.offset == 15
        got_logits_parts.append(lg_spec[:, :2, :])
        assert tp_spec is not None
        for li in tap_layers:
            got_taps[li].append(tp_spec[li][:, :2, :])

        # Roll back the 2 rejected tokens (restores overwritten SWA ring slots!)
        eng.rollback(cache, n_keep=2, start_pos=pos_before_spec)
        assert cache.offset == 13

        # Verify remaining tokens 13..16 via T=4 verify_block (past SWA wraparound!)
        lg, tp = eng.verify_block(tokens[13:17], cache, capture_layers=tap_layers)
        got_logits_parts.append(lg)
        assert tp is not None
        for li in tap_layers:
            got_taps[li].append(tp[li])

        # Final token 17 via T=1 step + check in-CB argmax agreement!
        lg_last, tp_last = eng.step(tokens[17], cache, capture_layers=tap_layers)
        got_logits_parts.append(lg_last)
        assert tp_last is not None
        for li in tap_layers:
            got_taps[li].append(tp_last[li])

        got_logits = mx.concatenate(got_logits_parts, axis=1)
        mx.eval(got_logits)

        lg_tol = {"bf16": 0.02, "q8_0": 0.04, "q4_0": 0.25}[kv_mode]
        max_lg_diff = float(mx.max(mx.abs(got_logits - ref_logits)).item())
        assert max_lg_diff <= lg_tol, f"kv_mode={kv_mode} E2E logits max_diff={max_lg_diff} (tol={lg_tol})"

        # Verify 18/18 exact top-1 token matches FP32 ground truth for BF16 and Q8_0
        if kv_mode in ("bf16", "q8_0"):
            got_top1 = np.argmax(np.asarray(got_logits[0].astype(mx.float32)), axis=-1)
            ref_top1 = np.argmax(np.asarray(ref_logits[0].astype(mx.float32)), axis=-1)
            assert np.array_equal(got_top1, ref_top1), f"Top-1 mismatch ({kv_mode}): {got_top1} vs {ref_top1}"

        # Verify DFlash-2 LayerOutputs tapped hidden states match exact FP32 reference!
        # Layer 3 is the global NoPE layer (q4_0 quantised in q4_0 mode).
        tap_max_tol = {"bf16": 0.40, "q8_0": 0.40, "q4_0": 0.85}[kv_mode]
        tap_mean_tol = {"bf16": 0.06, "q8_0": 0.06, "q4_0": 0.15}[kv_mode]
        for li in tap_layers:
            got_tap = mx.concatenate(got_taps[li], axis=1)
            mx.eval(got_tap)
            diff_arr = mx.abs(got_tap.astype(mx.float32) - ref_taps[li].astype(mx.float32))
            tdiff = float(mx.max(diff_arr).item())
            tmean = float(mx.mean(diff_arr).item())
            assert tdiff <= tap_max_tol and tmean <= tap_mean_tol, (
                f"kv_mode={kv_mode} tapped layer {li} max_diff={tdiff}, mean_diff={tmean}"
            )

        # Verify clean T=1 decode vs mixed verify_block + speculative rollback is 0.0 bit-exact!
        if kv_mode == "bf16":
            cache_clean = _SyntheticHybridCache(
                num_layers=args.num_hidden_layers,
                layer_types=args.layer_types,
                n_kv_heads=args.num_key_value_heads,
                head_dim=args.head_dim,
                swa_window=args.sliding_window,
                kv_mode="bf16",
                max_seq=64,
            )
            clean_parts: list[mx.array] = []
            for tok in tokens:
                clg, _ = eng.step(tok, cache_clean)
                clean_parts.append(clg)
            clean_logits = mx.concatenate(clean_parts, axis=1)
            mx.eval(clean_logits)
            assert float(mx.max(mx.abs(clean_logits - got_logits)).item()) == 0.0

        # Verify in-CB `step_argmax` matches `argmax(step)` identically!
        cache_a = _SyntheticHybridCache(
            num_layers=args.num_hidden_layers, layer_types=args.layer_types,
            n_kv_heads=args.num_key_value_heads, head_dim=args.head_dim,
            swa_window=args.sliding_window, kv_mode=kv_mode, max_seq=32,
        )
        arg_id = eng.step_argmax(tokens[0], cache_a)
        assert arg_id == int(mx.argmax(got_logits[0, 0]).item())

        # The final layer skips the full-block norm in both modes. Check external token-major taps too.
        for mode in (0, 1):
            cache_a.offset = 0
            out = mx.zeros((4, len(tap_layers), args.hidden_size), dtype=mx.bfloat16)
            logits, taps, _ = eng._run_chunk(
                tokens[:4], cache_a, logits_mode=mode, capture_layers=tap_layers,
                tapped_out=out, tap_layout=1,
            )
            for li in tap_layers:
                assert mx.array_equal(taps[li], got_taps[li][0]).item()
            if mode == 1:
                assert mx.array_equal(logits, got_logits[:, 3:4, :]).item()
            else:
                assert logits is None
    finally:
        eng.close()


def test_e2e_quantized_fused_zp16_bf12_hot_embed() -> None:
    """End-to-end parity with fused QKVG (Q8_G64), BF12 o_proj, fused Gate+Up (ZP16 Q4_G64),
    Q5_G64 down_proj, Q6_G64 lm_head, and host-mmap HotEmbed simulation!
    """
    ref_model = _make_tiny_glimmer(
        seed=909,
        hidden_size=256,
        intermediate_size=512,
        num_layers=4,
        num_heads=16,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=256,
        sliding_window=16,
    )
    args = ref_model.args

    # Build a quantized/fused Glimmer-protocol model directly from `ref_model` weights
    class _Lin:
        def __init__(self, mode: str, m: int, k: int, **kw: Any) -> None:
            self.mode = mode
            self.out_features = m
            self.in_features = k
            for name, val in kw.items():
                setattr(self, name, val)

    class _HostMmapEmbed:
        """Simulates `HotEmbedTable` clean-mmap host BF16 buffer (0 GPU weight RAM)."""

        def __init__(self, w_bf16: mx.array) -> None:
            w_u16 = mx.contiguous(w_bf16).view(mx.uint16)
            mx.eval(w_u16)
            self._mm = bytes(memoryview(w_u16))
            self._w = w_bf16

        def lookup_mlx(self, ids: mx.array) -> mx.array:
            return self._w[ids]

    class _FakeAttn:
        pass

    class _FakeMLP:
        pass

    class _FakeLayer:
        pass

    class _FakeModel:
        pass

    fm = _FakeModel()
    fm.cfg = args
    fm.embed_tokens = _HostMmapEmbed(ref_model.model.embed_tokens.weight)
    fm.norm = ref_model.model.norm
    wq_lm, sc_lm, bi_lm = mx.quantize(ref_model.lm_head.weight, group_size=64, bits=6)
    mx.eval(wq_lm, sc_lm, bi_lm)
    fm.lm_head = _Lin("affine", args.vocab_size, args.hidden_size, weight=wq_lm, scales=sc_lm, biases=bi_lm, bits=6, group_size=64)
    fm.layers = []

    for li, rl in enumerate(ref_model.layers):
        fl = _FakeLayer()
        fl.input_layernorm = rl.input_layernorm
        fl.post_attention_layernorm = rl.post_attention_layernorm
        fl.pre_feedforward_layernorm = rl.pre_feedforward_layernorm
        fl.post_feedforward_layernorm = rl.post_feedforward_layernorm

        fa = _FakeAttn()
        fa.is_sliding = rl.self_attn.is_sliding
        fa.use_rope = rl.self_attn.use_rope
        w_qkvg = mx.concatenate(
            [rl.self_attn.q_proj.weight, rl.self_attn.k_proj.weight, rl.self_attn.v_proj.weight, rl.self_attn.gate_proj.weight],
            axis=0,
        )
        wq_qkvg, sc_qkvg, bi_qkvg = mx.quantize(w_qkvg, group_size=64, bits=8)
        bf_o = encode_bf12_exact(rl.self_attn.o_proj.weight)
        assert bf_o is not None
        fa.qkvg_proj = _Lin("affine", int(w_qkvg.shape[0]), args.hidden_size, weight=wq_qkvg, scales=sc_qkvg, biases=bi_qkvg, bits=8, group_size=64)
        fa.o_proj = _Lin("bf12", args.hidden_size, int(rl.self_attn.o_proj.weight.shape[1]), bf12=bf_o)
        fl.self_attn = fa

        fmlp = _FakeMLP()
        w_gu = mx.concatenate([rl.mlp.gate_proj.weight, rl.mlp.up_proj.weight], axis=0)
        wq_gu, sc_gu, bi_gu = mx.quantize(w_gu, group_size=64, bits=4)
        zp_gu = try_encode_zp16(sc_gu, bi_gu, bits=4)
        assert zp_gu is not None
        wq_dn, sc_dn, bi_dn = mx.quantize(rl.mlp.down_proj.weight, group_size=64, bits=5)
        fmlp.gate_up_proj = _Lin("zp16", int(w_gu.shape[0]), args.hidden_size, weight=wq_gu, zp=zp_gu)
        fmlp.down_proj = _Lin("affine", args.hidden_size, args.intermediate_size, weight=wq_dn, scales=sc_dn, biases=bi_dn, bits=5, group_size=64)
        fl.mlp = fmlp
        fm.layers.append(fl)

    tokens = [1, 17, 63, 128, 200, 42, 9, 155]
    ref_logits, _ = _capture_mlx_reference(ref_model, tokens, [])

    eng = GlimmerNativeDecodeEngine(fm)
    try:
        cache = _SyntheticHybridCache(
            num_layers=args.num_hidden_layers,
            layer_types=args.layer_types,
            n_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            swa_window=args.sliding_window,
            kv_mode="bf16",
            max_seq=32,
        )
        lg1, _ = eng.verify_block(tokens[:4], cache)
        lg2, _ = eng.verify_block(tokens[4:], cache)
        got = mx.concatenate([lg1, lg2], axis=1)
        mx.eval(got)

        # Quantized (Q4 ZP16 MLP + Q5 down + Q6 head + Q8 QKVG) vs BF16 reference
        mae = float(mx.mean(mx.abs(got - ref_logits)).item())
        max_d = float(mx.max(mx.abs(got - ref_logits)).item())
        assert mae < 0.05 and max_d < 0.30, f"Quantized fused Glimmer MAE={mae}, max_diff={max_d}"
    finally:
        eng.close()


def test_e2e_cache_growth_suspend_residency_and_hot_embed_lookup_np() -> None:
    """Verify dynamic cache growth (`alloc_gen` bump -> automatic rebind), `suspend_residency`,
    `sync_from_mlx_cache`, and `HotEmbedTable.lookup_np` host-mmap integration (#34).
    """
    model = _make_tiny_glimmer(
        seed=1234,
        hidden_size=256,
        intermediate_size=512,
        num_layers=4,
        num_heads=16,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=256,
        sliding_window=12,
    )
    args = model.args
    ref_f32 = _make_tiny_glimmer(
        seed=1234,
        hidden_size=256,
        intermediate_size=512,
        num_layers=4,
        num_heads=16,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=256,
        sliding_window=12,
    )
    ref_f32.update(tree_map(lambda a: a.astype(mx.float32), ref_f32.parameters()))
    mx.eval(ref_f32.parameters())

    # Wrap embedding to expose `HotEmbedTable.lookup_np` contract (#34)
    w_u16 = np.asarray(mx.contiguous(model.model.embed_tokens.weight).view(mx.uint16), dtype=np.uint16)

    class _HotEmbedMock:
        def lookup_np(self, ids: list[int]) -> np.ndarray:
            return w_u16[np.asarray(ids, dtype=np.int64)]

        def lookup_mlx(self, ids: mx.array) -> mx.array:
            return model.model.embed_tokens.weight[ids]

    model.model.embed_tokens = _HotEmbedMock()  # type: ignore[assignment]

    tokens = [(i * 13 + 7) % args.vocab_size for i in range(72)]
    ref_logits, _ = _capture_mlx_reference(ref_f32, tokens, [])

    eng = GlimmerNativeDecodeEngine(model)
    try:
        # Start with small initial global_cap=64 so 72 tokens triggers cache growth & rebind!
        cache = _SyntheticHybridCache(
            num_layers=args.num_hidden_layers,
            layer_types=args.layer_types,
            n_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            swa_window=args.sliding_window,
            kv_mode="q8_0",
            max_seq=64,
        )
        init_gen = cache.alloc_gen
        parts: list[mx.array] = []
        # Process 60 tokens in 15-token verify blocks
        for off in range(0, 60, 15):
            lg, _ = eng.verify_block(tokens[off : off + 15], cache)
            parts.append(lg)
        # Simulate MLX prefill wired-scope handoff: suspend residency & resync
        eng.suspend_residency()
        eng.sync_from_mlx_cache(cache)
        # Process remaining 12 tokens -> crosses global_cap=64, bumping alloc_gen!
        for tok in tokens[60:]:
            lg, _ = eng.step(tok, cache)
            parts.append(lg)

        assert cache.alloc_gen > init_gen
        assert cache.offset == len(tokens)
        got = mx.concatenate(parts, axis=1)
        mx.eval(got)
        max_diff = float(mx.max(mx.abs(got - ref_logits)).item())
        assert max_diff <= 0.05, f"cache growth + suspend_residency max_diff={max_diff}"
    finally:
        eng.close()



@pytest.mark.parametrize("T", [2, 5, 8, 9, 15, 16])
@pytest.mark.parametrize("is_sliding,kv_bits", [(1, 0), (0, 0), (0, 4), (0, 8)])
def test_glimmer_nax_sdpa(
    shared_engine: GlimmerNativeDecodeEngine, T: int, is_sliding: int, kv_bits: int,
) -> None:
    suffix = f"q{kv_bits}" if kv_bits else "bf16"
    assert shared_engine.has_kernel(f"glimmer_sdpa_nax_splitk_gate_{suffix}")
    # Use the same FP32 reference as single-token decode. Include ragged and empty splits.
    test_kernel_sdpa_splitk_gate_16to1_gqa(
        shared_engine, T, is_sliding, kv_bits, {2: 32, 5: 1, 8: 1, 9: 47, 15: 64, 16: 4}[T],
    )


@pytest.mark.parametrize("mode", ["bf16", "q8_0", "q4_0"])
@pytest.mark.parametrize("heads", [4, 10])
def test_glimmer_tree_sdpa_and_wrapped_rollback(mode: str, heads: int) -> None:
    """Compare a width-16 tree with independent causal paths through SWA and global layers."""
    # Cover both the 16-row path and the 64-row path with a partial final tile.
    model = _make_tiny_glimmer(seed=184, num_heads=heads, sliding_window=12)
    eng = GlimmerNativeDecodeEngine(model)
    prefix = list(range(1, 17))
    tokens = list(range(91, 107))
    # Interleave branches. Several children must see parents in later physical slots.
    order = [0, 9, 1, 14, 6, 13, 7, 15, 12, 4, 2, 10, 8, 5, 11, 3]
    paths = []
    for node in order:
        path = [node]
        while node:
            node = (node - 1) // 2
            path.append(node)
        paths.append([order.index(n) for n in reversed(path)])
    masks = [sum(1 << slot for slot in path) for path in paths]

    def fresh_cache():
        cache = _SyntheticHybridCache(
            num_layers=4, layer_types=model.args.layer_types, n_kv_heads=2,
            head_dim=128, swa_window=12, kv_mode=mode,
        )
        eng.verify_block(prefix, cache)
        return cache

    try:
        cache = fresh_cache()
        got, _ = eng.verify_block(
            tokens, cache, tree_mask=masks, tree_pos_offsets=[len(p) - 1 for p in paths],
        )
        # T exceeds the ring. Restore all but the root before the next decode.
        eng.rollback(cache, n_keep=1, start_pos=len(prefix))
        after, _ = eng.step(111, cache)
        clean, _ = eng.verify_block([tokens[0], 111], fresh_cache())
        assert mx.max(mx.abs(after - clean[:, -1:])).item() < 0.015
        for slot, path in enumerate(paths):
            ref, _ = eng.verify_block([tokens[i] for i in path], fresh_cache())
            diff = mx.max(mx.abs(got[:, slot] - ref[:, -1])).item()
            assert diff < 0.015, (mode, slot, path, diff)
    finally:
        eng.close()


@pytest.mark.skipif(os.environ.get("LAMQ6_M6_BENCH") != "1", reason="Opt-in M6 timings")
@pytest.mark.parametrize("bits", [4, 8])
def test_glimmer_m6_global_sdpa_32k(shared_engine: GlimmerNativeDecodeEngine, bits: int) -> None:
    """Measure 32K global attention, including split reduction and gate application."""
    mx.random.seed(32000 + bits)
    T, ctx, heads, kv_heads, hd = 16, 32768, 32, 2, 128
    q = mx.random.normal((heads, T, hd)).astype(mx.bfloat16)
    gate = mx.random.normal((T, heads * hd)).astype(mx.bfloat16)
    out = mx.zeros_like(gate)

    def kv():
        x = mx.random.normal((kv_heads, ctx, hd)).astype(mx.bfloat16)
        return mx.quantize(x, group_size=32, bits=bits)

    cache = (*kv(), *kv())
    mx.eval(q, *cache, gate, out)
    views = [mx_ptr_view(a) for a in (q, *cache, gate, out)]

    def run():
        # Zero requests the same split heuristic as glimmer_engine_forward.
        rc = shared_engine._lib.glimmer_test_sdpa_splitk_gate(
            shared_engine.handle, T, heads, kv_heads, hd, ctx - T, 2048, ctx, 0, bits, 0, *views,
        )
        assert rc == 0

    # Warm the GPU for one pass through 13 global layers before cold-cache measurements.
    for _ in range(13):
        run()
    ms = _cold_m6_ms(shared_engine, run)
    assert 0 < mx.max(mx.abs(out)).item() < 1.0
    gbps = sum(a.nbytes for a in cache) / (ms * 1e6)
    print(f"Global SDPA q{bits}_0 32K T=16: {ms:.4f} ms/L, {ms*13:.3f} ms/13L, {gbps:.2f} GB/s KV")
    assert ms <= 2.0


def _cert_fixture(bits: int, m: int, k: int, rng) -> tuple[SimpleNamespace, np.ndarray]:
    """Build independent little-endian bitplanes and a conservative per-row radius."""
    codes = rng.integers(0, 2 << bits, size=(m, k), dtype=np.uint8)

    def packed(values, width):
        plane = (values[..., None] >> np.arange(width)) & 1
        return mx.array(np.packbits(plane.reshape(m, -1), axis=1, bitorder="little").view(np.uint32))

    book = np.linspace(-1, 1, 2 << bits, dtype=np.float16)
    scales = rng.uniform(0.04, 0.3, size=m).astype(np.float16)
    radius = np.max(np.diff(book.astype(np.float32))[::2]) * np.sqrt(k) * 0.501
    head = SimpleNamespace(
        mode=f"cert{bits}p1", in_features=k, out_features=m,
        hi_codes=packed(codes >> 1, bits), lo1_u32=packed(codes & 1, 1),
        book=mx.array(book), scales=mx.array(scales), biases=None,
        row_r2=mx.array(scales * radius, dtype=mx.float16),
    )
    return head, codes


@pytest.mark.parametrize("bits", [4, 5])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 8, 16])
def test_cert_dense_lut_and_affine(shared_engine, bits: int, T: int) -> None:
    """Exercise partial vocabulary tiles, both bitplanes and native half parameters."""
    rng = np.random.default_rng(601 + bits)
    m, k = 513, 384
    head, codes = _cert_fixture(bits, m, k, rng)
    x = mx.array(rng.normal(size=(T, k)), dtype=mx.bfloat16)
    for dtype in (None, mx.float16, mx.bfloat16):
        if dtype is None:
            weights = head.book[mx.array(codes)].astype(mx.float32) * head.scales[:, None]
        else:
            head.book = head.row_r2 = None
            head.group_size = 128
            head.scales = mx.array(rng.uniform(0.003, 0.012, size=(m, k // 128)), dtype=dtype)
            head.biases = mx.array(rng.uniform(-0.2, 0.1, size=head.scales.shape), dtype=dtype)
            weights = (
                mx.array(codes, dtype=mx.float32).reshape(m, -1, 128) * head.scales[:, :, None]
                + head.biases[:, :, None]
            ).reshape(m, k)
        # Use FP32 CPU accumulation. MLX may select a reduced-precision
        # matrix product for the 16-row reference on this device.
        ref = np.asarray(x.astype(mx.float32)) @ np.asarray(weights.astype(mx.float32)).T
        pinned = []
        desc = build_linear_desc(head, pinned)
        y = mx.zeros((T, m), dtype=mx.float32)
        mx.eval(x, y)
        assert shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, ctypes.byref(desc), T, 1, mx_ptr_view(x), mx_ptr_view(y)
        ) == 0
        np.testing.assert_allclose(np.asarray(y), np.asarray(ref), atol=0.008 if dtype else 0.0003, rtol=0)


def test_bound_lm_head_preserves_rollback() -> None:
    """Projection must leave the SWA backup and cached KV views intact."""
    model = _make_tiny_glimmer(num_layers=1, num_heads=4, num_kv_heads=1, head_dim=64, sliding_window=8)
    args = model.args
    rng = np.random.default_rng(431)
    head, _ = _cert_fixture(5, args.vocab_size, args.hidden_size, rng)
    head.book = head.row_r2 = None
    head.group_size = 64
    shape = (args.vocab_size, args.hidden_size // 64)
    head.scales = mx.array(rng.normal(0, 0.01, shape), dtype=mx.bfloat16)
    head.biases = mx.array(rng.normal(0, 0.1, shape), dtype=mx.bfloat16)
    model.lm_head = head
    cache = _SyntheticHybridCache(
        num_layers=1, layer_types=args.layer_types, n_kv_heads=1, head_dim=64, swa_window=8,
    )
    eng = GlimmerNativeDecodeEngine(model)
    try:
        x = mx.array(rng.normal(size=(2, 8, args.hidden_size)), dtype=mx.bfloat16)
        ref = mx.zeros((2, 8, args.vocab_size), dtype=mx.float32)
        mx.eval(x, ref)
        assert eng._lib.glimmer_test_linear(
            eng.handle, ctypes.byref(eng._lm_head_desc), 16, 1, mx_ptr_view(x), mx_ptr_view(ref),
        ) == 0
        eng.verify_block(list(range(8)), cache)
        saved = np.array(cache.swa_k[0].view(mx.uint16), copy=True)
        eng.verify_block([10, 11, 12], cache)
        actual = eng.project_lm_head(x)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref))
        eng.rollback(cache, n_keep=0, start_pos=8)
        np.testing.assert_array_equal(np.asarray(cache.swa_k[0].view(mx.uint16)), saved)
        with pytest.raises(ValueError, match="hidden width"):
            eng.project_lm_head(x[..., :-1])
    finally:
        eng.close()


@pytest.mark.parametrize("bits", [4, 5])
def test_affine_cert_low_bit_winner(bits: int) -> None:
    """Exercise the full residual bound, tied scores and a partial final vocabulary tile."""
    m, k = 513, 256
    model = _make_tiny_glimmer(
        hidden_size=k, num_layers=1, num_heads=4, num_kv_heads=1, head_dim=64, vocab_size=m,
    )
    # The last row wins for positive inputs despite a lower midpoint than all other rows.
    # For negative inputs all other rows tie. Zero inputs tie every row.
    scale = 2.0**-7
    lo = np.zeros((m, k // 32), dtype=np.uint32)
    lo[-1] = 0xffffffff
    bias = np.zeros((m, k // 64), dtype=np.float32)
    bias[-1] = -0.75 * scale
    model.lm_head = SimpleNamespace(
        mode=f"cert{bits}p1", in_features=k, out_features=m, group_size=64,
        hi_codes=mx.zeros((m, k * bits // 32), dtype=mx.uint32), lo1_u32=mx.array(lo),
        scales=mx.full(bias.shape, scale, dtype=mx.bfloat16), biases=mx.array(bias, dtype=mx.bfloat16),
        row_r2=mx.full((m,), 0.501 * scale * k**0.5, dtype=mx.float16),
    )
    eng = GlimmerNativeDecodeEngine(model)
    try:
        head = eng._lib.glimmer_test_cert_head
        head.argtypes = [ctypes.c_void_p, ctypes.c_uint32, LamqPtrView, ctypes.POINTER(ctypes.c_uint32)]
        for t in (1, 2, 3, 4, 5, 8, 9, 16):
            values = np.resize([1.0, -1.0, 0.0], t)
            x = mx.array(np.repeat(values[:, None], k, axis=1), dtype=mx.bfloat16)
            dense = eng.project_lm_head(x)
            ids = (ctypes.c_uint32 * t)()
            assert head(eng.handle, t, mx_ptr_view(x), ids) == 0
            np.testing.assert_array_equal(ids, np.where(values > 0, m - 1, 0))
            np.testing.assert_array_equal(ids, np.asarray(dense).argmax(axis=1))
    finally:
        eng.close()


@pytest.mark.parametrize("bits", [4, 5])
@pytest.mark.parametrize("dtype", [None, mx.float16, mx.bfloat16])
def test_cert_compact_argmax_sample_verify(bits: int, dtype) -> None:
    """Compare the compact greedy, sampling and sparse rejection paths with dense logits."""
    rng = np.random.default_rng(122 + bits)
    model = _make_tiny_glimmer(
        seed=91, num_layers=1, num_heads=4, num_kv_heads=1, head_dim=64, sliding_window=32, vocab_size=513
    )
    args = model.args
    head, codes = _cert_fixture(bits, args.vocab_size, args.hidden_size, rng)
    model.lm_head = head
    args.output_multiplier = 0.37
    args.final_logit_softcapping = 2.75
    # Leave the residual unchanged so the expected logits are independent of SDPA.
    model.layers[0].self_attn.o_proj.weight = mx.zeros_like(model.layers[0].self_attn.o_proj.weight)
    model.layers[0].mlp.down_proj.weight = mx.zeros_like(model.layers[0].mlp.down_proj.weight)
    if dtype is None:
        weights = head.book[mx.array(codes)].astype(mx.float32) * head.scales[:, None]
    else:
        head.book = None
        head.group_size = 64
        shape = (args.vocab_size, args.hidden_size // head.group_size)
        head.scales = mx.array(rng.uniform(-0.01, 0.01, size=shape), dtype=dtype)
        head.biases = mx.array(rng.uniform(-0.1, 0.1, size=shape), dtype=dtype)
        scales = head.scales.astype(mx.float32)
        head.row_r2 = (0.501 * mx.sqrt(mx.sum(mx.square(scales), axis=1) * head.group_size)).astype(mx.float16)
        weights = (mx.array(codes, dtype=mx.float32).reshape(*shape, -1) * scales[..., None]
                   + head.biases[..., None]).reshape(codes.shape)
    cache = _SyntheticHybridCache(
        num_layers=1, layer_types=args.layer_types, n_kv_heads=1, head_dim=64, swa_window=32,
    )
    eng = GlimmerNativeDecodeEngine(model)
    temp, min_p, u = 0.8, 0.23, 0.31

    def distribution(row):
        p = np.exp((row.astype(np.float64) - row.max()) / temp)
        p[p < min_p] = 0
        return p / p.sum()

    def draw(p):
        return int(np.searchsorted(p.cumsum(), u * p.sum(), side="right"))

    try:
        for T in (1, 2, 3, 4, 8, 16):
            tokens = list(range(31, 31 + T))
            cache.offset = 0
            logits, _ = eng.verify_block(tokens, cache)
            dense = np.array(logits[0])
            x = model.model.embed_tokens(mx.array(tokens))
            h = mx.fast.rms_norm(x, None, model.model.embed_eps)
            h = model.model.norm(h)
            raw = (h.astype(mx.float32) @ weights.T) * args.output_multiplier
            ref = args.final_logit_softcapping * mx.tanh(raw / args.final_logit_softcapping)
            np.testing.assert_allclose(dense, np.asarray(ref), atol=0.018, rtol=0)

            cache.offset = 0
            ids, _ = eng.verify_block_argmax(tokens, cache)
            assert ids == list(np.argmax(dense, axis=-1))
            cache.offset = 0
            if T == 1:
                p = distribution(dense[0])
                token, prob, _ = eng.step_sample(tokens[0], cache, temp=temp, min_p=min_p, u_sample=u)
                assert token == draw(p)
                assert prob == pytest.approx(p[token], abs=2e-5)
                continue

            k = T - 1
            opts = dict(proposals=ids[:k], temp=temp, min_p=min_p, u_final=u)
            matches, bonus, _ = eng.verify_block_sample(tokens, cache, **opts, u_accept=[0.] * k)
            assert (matches, bonus) == (k, draw(distribution(dense[-1])))
            cache.offset = 0
            qids = np.array([[tok, (tok + 1) % args.vocab_size] for tok in ids[:k]], dtype=np.uint32)
            q = np.tile(np.array([0.75, 0.25], np.float32), (k, 1))
            matches, correction, _ = eng.verify_block_sample(
                tokens, cache, **opts, draft_mode=1, draft_q_sel=q[:, 0],
                draft_q_cnt=[2] * k, draft_q_stride=2, draft_q_ids=qids, draft_q_probs=q,
                u_accept=[0.] * (k - 1) + [0.99],
            )
            p = distribution(dense[k - 1])
            p[qids[-1]] = np.maximum(0, p[qids[-1]] - q[-1])
            assert (matches, correction) == (k - 1, draw(p))
    finally:
        eng.close()


@pytest.mark.skipif(os.environ.get("LAMQ6_M6_BENCH") != "1", reason="Opt-in M6 timings")
@pytest.mark.parametrize("bits", [4, 5])
def test_cert_m6_cold_head(bits: int) -> None:
    """Time the entire progressive path, including exact refinement and final argmax."""
    rng = np.random.default_rng(6401 + bits)
    m, k = 202048, 6656
    book = np.linspace(-1, 1, 2 << bits, dtype=np.float16)
    scales = rng.lognormal(np.log(0.02), 0.5, size=m).astype(np.float16)
    radius = np.max(np.diff(book.astype(np.float32))[::2]) * np.sqrt(k) * 0.501
    head = SimpleNamespace(
        mode=f"cert{bits}p1", in_features=k, out_features=m,
        hi_codes=rng.integers(0, 1 << 32, (m, k * bits // 32), dtype=np.uint32),
        lo1_u32=rng.integers(0, 1 << 32, (m, k // 32), dtype=np.uint32),
        book=book, scales=scales, biases=None, row_r2=(scales * radius).astype(np.float16),
        use_fwht128=True, signs=rng.choice([-1., 1.], size=k).astype(np.float32),
    )
    # Keep the bound weights resident across cold sweeps, as during decode.
    # The timed command runs only the head, not these placeholder layers.
    model = _make_tiny_glimmer(hidden_size=k, intermediate_size=64, num_layers=1, num_heads=1,
                               num_kv_heads=1, head_dim=64, vocab_size=16, sliding_window=32)
    model.args.vocab_size = m
    model.lm_head = head
    model.model.embed_tokens = None  # Supply BF16 embeddings directly.
    eng = GlimmerNativeDecodeEngine(model)
    head_only = eng._lib.glimmer_test_cert_head
    head_only.restype = ctypes.c_int
    head_only.argtypes = [ctypes.c_void_p, ctypes.c_uint32, LamqPtrView, ctypes.POINTER(ctypes.c_uint32)]
    try:
        for T in (1, 16):
            x = mx.array(rng.normal(size=(T, k)), dtype=mx.bfloat16)
            mx.eval(x)
            ids = (ctypes.c_uint32 * T)()

            def run(greedy):
                assert head_only(eng.handle, T, mx_ptr_view(x), ids if greedy else None) == 0

            full_ms = _cold_m6_ms(eng, lambda: run(False))
            greedy_ms = _cold_m6_ms(eng, lambda: run(True))
            size = m * k / 8e6
            print(
                f"Cert{bits}p1 202048x6656 T={T}: greedy {greedy_ms:.3f} ms "
                f"({size * bits / greedy_ms:.2f} GB/s high plane), "
                f"dense {full_ms:.3f} ms ({size * (bits + 1) / full_ms:.2f} GB/s both planes)"
            )
            ptr = eng._lib.glimmer_engine_io_logits_ptr(eng.handle)
            dense = np.ctypeslib.as_array((ctypes.c_float * (m * T)).from_address(ptr)).reshape(T, m)
            np.testing.assert_array_equal(ids, dense.argmax(axis=1))
            assert greedy_ms <= (6.0 if T == 1 else 16.0)
            # Dense Cert5p1 T=1 must stream 1.009 GB. The 6 ms decode budget
            # applies to the progressive path, not a 168 GB/s dense read.
            if T == 16 or bits == 4:
                assert full_ms <= (6.0 if T == 1 else 16.0)
    finally:
        eng.close()


@pytest.mark.parametrize("bits,gs", [(3, 64), (3, 128), (4, 64), (4, 128), (5, 128), (6, 64), (8, 128)])
@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
def test_affine_group_dispatch(shared_engine, bits, gs, dt):
    """Exercise both output types, partial row tiles and all native parameter storage types."""
    mx.random.seed(bits * 1000 + gs)
    m, k = 131, 640
    w = (mx.random.normal((m, k)) * 0.04).astype(dt)
    q, s, b = mx.quantize(w, group_size=gs, bits=bits)
    layer = SimpleNamespace(mode="affine", bits=bits, group_size=gs, weight=q, scales=s, biases=b)
    pins = []
    desc = build_linear_desc(layer, pins)
    assert desc.K == k and desc.M == m
    assert desc.flags == (3 if dt == mx.float16 else 0)
    assert desc.w1.ptr == mx_ptr_view(s).ptr and desc.w2.ptr == mx_ptr_view(b).ptr
    if bits == 3:
        assert desc.kind == GLIMMER_LIN_Q3 == 12
    x = (mx.random.normal((16, k)) * 0.25).astype(mx.bfloat16)
    w_ref = mx.dequantize(q, s.astype(mx.float32), b.astype(mx.float32), group_size=gs, bits=bits)
    ref = x.astype(mx.float32) @ w_ref.T
    mx.eval(x, ref)
    for T in (1, 2, 3, 4, 8, 9, 16):
        for f32 in (False, True):
            y = mx.zeros((T, m), dtype=mx.float32 if f32 else mx.bfloat16)
            mx.eval(y)
            rc = shared_engine._lib.glimmer_test_linear(
                shared_engine.handle, ctypes.byref(desc), T, int(f32), mx_ptr_view(x), mx_ptr_view(y),
            )
            assert rc == 0
            err = mx.max(mx.abs(y.astype(mx.float32) - ref[:T])).item()
            tol = 0.002 if f32 else 0.008
            assert err < tol, (T, bits, gs, dt, f32, err)


@pytest.mark.skipif(os.environ.get("LAMQ6_M6_BENCH") != "1", reason="Opt-in M6 timings")
@pytest.mark.parametrize("mode", ["zp16", "bf12", "q3_g64", "q3_g128", "q4_g128"])
def test_m6_cold_vector_linears(shared_engine, mode):
    """Measure cold decode and both verification panel widths at Glimmer MLP dimensions."""
    mx.random.seed(671)
    m, k = 39936, 6656
    x = mx.random.normal((16, k)).astype(mx.bfloat16)
    if mode == "bf12":
        lin = encode_bf12_exact((mx.random.normal((m, k)) * 0.02).astype(mx.bfloat16))
        assert lin is not None
    else:
        bits, gs = (4, 64) if mode == "zp16" else (int(mode[1]), int(mode[4:]))
        dt = mx.bfloat16 if mode == "zp16" else mx.float16
        q, s, b = mx.quantize((mx.random.normal((m, k)) * 0.02).astype(dt), group_size=gs, bits=bits)
        if mode == "zp16":
            zp = try_encode_zp16(s, b, bits=4)
            assert zp is not None
            lin = SimpleNamespace(mode=mode, weight=q, out_features=m, in_features=k, zp=zp)
        else:
            lin = SimpleNamespace(mode="affine", weight=q, scales=s, biases=b, group_size=gs, bits=bits)
    pinned = []
    desc = build_linear_desc(lin, pinned)
    nbytes = sum(getattr(desc, f"w{i}").nbytes for i in range(4))
    y = mx.zeros((16, m), dtype=mx.bfloat16)
    mx.eval(x, y)
    xv, yv = mx_ptr_view(x), mx_ptr_view(y)
    times = {}
    for T in (1, 8, 16):
        def run():
            assert shared_engine._lib.glimmer_test_linear(
                shared_engine.handle, ctypes.byref(desc), T, 0, xv, yv,
            ) == 0

        ms = _cold_m6_ms(shared_engine, run)
        print(f"{mode} {m}x{k} T={T}: {ms:.4f} ms, {nbytes / (ms * 1e6):.2f} GB/s")
        times[T] = ms
    assert times[16] / times[8] <= 1.35


def test_glimmer_gpu_embedding_cache_and_io(tmp_path, monkeypatch):
    """Borrow the clean mapping, register MLX KV and exercise the four-argument tap ABI."""
    model = _make_tiny_glimmer(num_heads=4, head_dim=64, sliding_window=32)
    cfg = model.args
    cache = _SyntheticHybridCache(
        num_layers=4, layer_types=cfg.layer_types, n_kv_heads=2, head_dim=64, swa_window=32, max_seq=4096,
    )
    w = model.model.embed_tokens.weight
    path = tmp_path / "embed.bf16"
    np.asarray(w.view(mx.uint16)).tofile(path)
    table = HotEmbedTable.open(path, cfg.vocab_size, cfg.hidden_size, use_mmap=True)
    assert table.is_mmap and not table.gpu_nbytes
    # The same layer can use all three norm types.
    for layer in model.layers:
        layer.input_layernorm.weight = layer.input_layernorm.weight.astype(mx.float16)
        layer.pre_feedforward_layernorm.weight = layer.pre_feedforward_layernorm.weight.astype(mx.float32)
        layer.post_feedforward_layernorm.weight = layer.post_feedforward_layernorm.weight.astype(mx.float16)
    model.model.norm.weight = model.model.norm.weight.astype(mx.float16)
    ref_logits, ref_taps = _capture_mlx_reference(model, [9, 11, 13], [0, 3])
    model.model.embed_tokens = table
    monkeypatch.setattr(table, "lookup_np", lambda *_: pytest.fail("Unexpected CPU embedding gather"))
    assert can_use_native_glimmer(model)
    eng = GlimmerNativeDecodeEngine(model)
    try:
        assert eng.metal_ctx_ptr and not eng.cache_desc_ptr
        eng.bind_cache(cache)
        assert eng._registered_cache_buffers >= 2
        desc = eng.cache_desc_ptr
        assert desc
        eng.bind_cache(cache)
        assert desc == eng.cache_desc_ptr
        assert eng.embed_buffer_info()[0] and eng.embed_buffer_info()[2] == w.nbytes
        tap, tap_off, size = eng.tap_buffer_info(17)
        assert tap and size == 17 * 16 * cfg.hidden_size * 2
        logits, logits_off, size = eng.logits_buffer_info()
        assert logits == tap and size == 16 * cfg.vocab_size * 4 and logits_off + size <= tap_off
        assert eng.tap_buffer_info()[0] == tap
        dense, taps = eng.verify_block([9, 11, 13], cache, capture_layers=[0, 3])
        assert mx.max(mx.abs(taps[0].astype(mx.float32) - ref_taps[0].astype(mx.float32))).item() <= 0.1
        assert mx.max(mx.abs(taps[3].astype(mx.float32) - ref_taps[3].astype(mx.float32))).item() <= 0.25
        assert mx.max(mx.abs(dense.astype(mx.float32) - ref_logits.astype(mx.float32))).item() <= 0.25
        ids = mx.argmax(dense[0], axis=1).tolist()
        eng.rollback(cache, 0, 0)  # The public rollback composes encode_rollback and commit_cb.
        assert eng._lib.glimmer_engine_encode_rollback(eng.handle, None, eng._cache_desc, 0, 0) < 0
        assert eng._lib.glimmer_engine_commit_cb(eng.handle, None) < 0
        monkeypatch.setattr(eng._lib, "glimmer_engine_io_logits_ptr", lambda *_: pytest.fail("Copied logits"))
        result, tp = eng.step_argmax(9, cache, capture_layers=[0])
        assert result == ids[0] and tp[0].shape == (1, 1, cfg.hidden_size)
        monkeypatch.setattr(eng._lib, "glimmer_engine_io_tapped_ptr", lambda *_: pytest.fail("Copied taps"))
        assert eng.step_argmax(11, cache, capture_layers=[0, 3], keep_taps_on_gpu=True) == ids[1]
        assert eng.step_sample(13, cache, capture_layers=[0], keep_taps_on_gpu=True) == (ids[2], 1.0, None)
        eng.suspend_residency()
        eng.sync_from_mlx_cache(cache)
        assert eng.embed_buffer_info()[2] == w.nbytes and eng._registered_cache_buffers >= 2
        assert eng.verify_block_argmax([12, 14], cache, capture_layers=[0], keep_taps_on_gpu=True)[1] is None
    finally:
        eng.close()
        table.close()


def test_glimmer_dense_sampling_all_panels(monkeypatch):
    """Verify bonus and residual draws before and after both seven-proposal boundaries."""
    model = _make_tiny_glimmer(num_heads=4, num_kv_heads=1, head_dim=64, sliding_window=32)
    cache = _SyntheticHybridCache(
        num_layers=4, layer_types=model.args.layer_types, n_kv_heads=1, head_dim=64, swa_window=32,
    )
    eng = GlimmerNativeDecodeEngine(model)
    temp, min_p, u = 0.43, 0.63, 0.321
    tokens = list(range(20, 36))

    def distribution(row):
        weights = np.exp((row.astype(np.float64) - row.max()) / temp)
        weights[weights < min_p] = 0
        return weights / weights.sum()

    def draw(row):
        return int(np.searchsorted(np.cumsum(row), u * row.sum(), side="right"))

    try:
        # Use the exact dense panel for each oracle. T can change the KV reduction order.
        rows = []
        for t in range(1, 17):
            cache.offset = 0
            lg, _ = eng.verify_block(tokens[:t], cache)
            rows.append(np.array(lg[0]))
        monkeypatch.setattr(eng._lib, "glimmer_engine_io_logits_ptr", lambda *_: pytest.fail("Copied logits"))
        cache.offset = 0
        first, prob, taps = eng.step_sample(
            tokens[0], cache, temp=temp, min_p=min_p, u_sample=u, capture_layers=[1],
        )
        p = distribution(rows[0][0])
        assert first == draw(p) and prob == pytest.approx(p[first], abs=1e-6)
        assert taps[1].shape == (1, 1, model.args.hidden_size)
        for k in range(1, 16):
            block = tokens[:k + 1]
            ids = np.argmax(rows[k], axis=1).tolist()
            cache.offset = 0
            assert eng.verify_block_argmax(block, cache) == (ids, None)
            opts = dict(proposals=ids[:k], temp=temp, min_p=min_p, u_final=u)
            cache.offset = 0
            matched, bonus, _ = eng.verify_block_sample(block, cache, **opts, u_accept=[0.] * k)
            assert (matched, bonus) == (k, draw(distribution(rows[k][k])))
            cache.offset = 0
            qids = np.array([[tok, (tok + 1) % model.args.vocab_size] for tok in ids[:k]], dtype=np.uint32)
            q = np.tile(np.array([0.8, 0.2], np.float32), (k, 1))
            matched, final, _ = eng.verify_block_sample(
                block, cache, **opts, draft_mode=1, draft_q_sel=q[:, 0], draft_q_cnt=[2] * k,
                draft_q_stride=2, draft_q_ids=qids, draft_q_probs=q, u_accept=[0.] * (k - 1) + [0.999],
            )
            residual = distribution(rows[k][k - 1])
            residual[qids[-1]] = np.maximum(0, residual[qids[-1]] - q[-1])
            assert (matched, final) == (k - 1, draw(residual))
            assert cache.offset == k + 1
        cache.offset = 0
        assert eng.verify_block_sample(tokens, cache, proposals=ids[:-1]) == (15, ids[-1], None)
        with pytest.raises(ValueError):
            eng.verify_block_sample(tokens, cache, **opts, draft_mode=1)
        with pytest.raises(ValueError):
            eng.verify_block_argmax(tokens, cache, tree_mask=[1])
    finally:
        eng.close()


@pytest.mark.parametrize("T,hd,bits,heads,splits", [
    (1, 128, 4, 6, 3), (3, 64, 0, 6, 3), (8, 128, 8, 6, 3),
    (15, 256, 0, 6, 3), (16, 128, 4, 6, 3), (16, 64, 4, 32, 6),
    (16, 256, 8, 32, 6), (1, 128, 8, 32, 36), (9, 128, 4, 32, 64),
    (5, 128, 0, 32, 1), (9, 128, 8, 18, 3), (16, 128, 4, 32, 1),
])
def test_glimmer_sdpa_online_rescaling(
    shared_engine: GlimmerNativeDecodeEngine, T: int, hd: int, bits: int, heads: int, splits: int,
) -> None:
    """Check partial GQA panels and multiple KV tiles per split against FP32 attention."""
    mx.random.seed(1104 + T)
    kv_heads, ctx = 2, 317
    q = (mx.random.normal((heads, T, hd)) * 3.87).astype(mx.bfloat16)
    gate = mx.random.normal((T, heads * hd)).astype(mx.bfloat16)
    out = mx.zeros_like(gate)

    def kv():
        x = mx.random.normal((kv_heads, ctx, hd)).astype(mx.bfloat16)
        if not bits:
            return (x, None, None), x
        data = mx.quantize(x, group_size=32, bits=bits)
        return data, mx.dequantize(*data, group_size=32, bits=bits)

    k, kr = kv()
    v, vr = kv()
    data = (q, *k, *v, gate, out)
    mx.eval(*(a for a in data if a is not None))
    rc = shared_engine._lib.glimmer_test_sdpa_splitk_gate(
        shared_engine.handle, T, heads, kv_heads, hd, ctx - T, 2048, ctx, 0, bits, splits,
        *(mx_ptr_view(a) for a in data),
    )
    assert rc == 0
    qf = q.astype(mx.float32).reshape(kv_heads, heads // kv_heads, T, hd)
    scores = (qf @ kr[:, None].astype(mx.float32).swapaxes(-2, -1)) * hd**-0.5
    visible = mx.arange(ctx)[None] <= mx.arange(ctx - T, ctx)[:, None]
    prob = mx.softmax(mx.where(visible, scores, -float("inf")), axis=-1)
    y = prob @ vr[:, None].astype(mx.float32)
    ref = y.transpose(2, 0, 1, 3).reshape(T, -1) * mx.sigmoid(gate.astype(mx.float32))
    native = out.astype(mx.float32)
    assert mx.max(mx.abs(native - ref)).item() <= 0.02
    cosine = mx.sum(native * ref) / mx.sqrt(mx.sum(native * native) * mx.sum(ref * ref))
    assert cosine.item() > 0.9999


# ---------------------------------------------------------------------------
# Global block selection and attention
# ---------------------------------------------------------------------------


def _global_kv(x: mx.array, bits: int):
    return mx.quantize(x, group_size=32, bits=bits) if bits else (x, None, None)


def _global_sdpa(
    eng: GlimmerNativeDecodeEngine, q, kv, gate, bits: int, *, ctx=None, k=0,
    sink=64, recent=64, incremental=False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return gated attention and the compact, per-head block selection."""
    heads, T, hd = q.shape
    kv_heads, cap = kv[0].shape[:2]
    ctx = cap if ctx is None else ctx
    out = mx.zeros_like(gate)
    buffers = (q, *kv, gate, out)
    mx.eval(*(a for a in buffers if a is not None))
    views = [mx_ptr_view(a) for a in buffers]
    args = (eng.handle, T, heads, kv_heads, hd, ctx - T)
    blocks = None
    if not k:
        assert eng._lib.glimmer_test_sdpa_splitk_gate(*args, 0, cap, 0, bits, 0, *views) == 0
    else:
        n = (ctx + 63) // 64
        first, last, middle = ((tokens + 63) // 64 for tokens in (sink, recent, k))
        num = min(n, first + last + middle)
        selected = mx.zeros((kv_heads, num), dtype=mx.uint32)
        count = ctypes.c_uint32()
        mx.eval(selected)
        assert eng._lib.glimmer_test_sdpa_sparse_gate(
            *args, cap, bits, k, sink, recent, incremental, *views,
            mx_ptr_view(selected), ctypes.byref(count), 0,
        ) == 0
        assert count.value == num
        blocks = np.asarray(selected)
        assert np.all(blocks[:, 1:] > blocks[:, :-1])
        assert np.all(blocks[:, :first] == np.arange(first))
        assert np.all(blocks[:, -last:] == np.arange(n - last, n))
    return np.asarray(out.astype(mx.float32)).reshape(T, heads, hd), blocks


def _check_sparse_attention(actual: np.ndarray, expected: np.ndarray) -> None:
    assert np.max(np.abs(actual - expected)) < 0.02
    assert np.sum(actual * expected) / (np.linalg.norm(actual) * np.linalg.norm(expected)) > 0.9999


@pytest.mark.parametrize("T,hd", [(1, 128), (5, 128), (16, 128), (4, 64), (9, 256)])
@pytest.mark.parametrize("bits", [0, 4, 8])
def test_glimmer_sparse_all_blocks(shared_engine, T: int, hd: int, bits: int) -> None:
    """Use a partial last block that crosses the causal boundary."""
    mx.random.seed(2301 + bits)
    ctx, heads = 10 * 64 + 7, 32
    q = (3.87 * mx.random.normal((heads, T, hd))).astype(mx.bfloat16)
    gate = mx.random.normal((T, heads * hd)).astype(mx.bfloat16)
    keys = mx.random.normal((2, ctx, hd)).astype(mx.bfloat16)
    values = mx.random.normal(keys.shape).astype(mx.bfloat16)
    kv = (*_global_kv(keys, bits), *_global_kv(values, bits))
    dense, _ = _global_sdpa(shared_engine, q, kv, gate, bits)
    sparse, blocks = _global_sdpa(shared_engine, q, kv, gate, bits, k=9 * 64 - 1)
    assert np.all(blocks == np.arange(11))
    _check_sparse_attention(sparse, dense)


@pytest.mark.parametrize("T,hd", [(1, 64), (4, 128), (5, 256)])
def test_glimmer_sparse_zscore_and_tied_cutoff(shared_engine, T: int, hd: int) -> None:
    """The rare low-amplitude spike beats two tied high-amplitude blocks after row normalisation."""
    ctx = 12 * 64 + 23
    q = mx.zeros((16, T, hd), dtype=mx.bfloat16)
    q[:-1, :, 32] = 1
    q[-1, :, 0] = 1
    keys = mx.zeros((1, ctx, hd), dtype=mx.bfloat16)
    keys[0, 2 * 64 + 9, 0] = 1
    keys[0, 8 * 64 + 11, 32] = 12
    keys[0, 9 * 64 + 40, 32] = 12
    mx.random.seed(3201)
    values = mx.random.normal(keys.shape).astype(mx.bfloat16)
    gate = mx.random.normal((T, 16 * hd)).astype(mx.bfloat16)
    kv = (*_global_kv(keys, 0), *_global_kv(values, 0))
    sparse, blocks = _global_sdpa(shared_engine, q, kv, gate, 0, k=65, sink=1, recent=10)
    expected = [0, 2, 8, 12]
    np.testing.assert_array_equal(blocks[0], expected)

    # The compact reference includes only the selected tokens in physical order.
    def compact(a):
        return mx.concatenate([a[:, b * 64:(b + 1) * 64] for b in expected], axis=1)

    trimmed = (*_global_kv(compact(keys), 0), *_global_kv(compact(values), 0))
    dense, _ = _global_sdpa(shared_engine, q, trimmed, gate, 0)
    _check_sparse_attention(sparse, dense)


def test_glimmer_sparse_negative_cutoff(shared_engine) -> None:
    """Select through ties at a negative cutoff with more than 4096 middle blocks."""
    n, hd, keep = 4101, 64, 3072
    scores = np.arange(n) * 17 % 7 - 3
    scores[[0, -1]] = 10
    keys = mx.array(scores, dtype=mx.bfloat16).reshape(1, n, 1)
    keys = mx.contiguous(mx.broadcast_to(keys, (1, n, 64 * hd))).reshape(1, -1, hd)
    kv = _global_kv(keys, 0) * 2
    q = mx.ones((1, 1, hd), dtype=mx.bfloat16)
    gate = mx.zeros((1, hd), dtype=mx.bfloat16)
    _, blocks = _global_sdpa(shared_engine, q, kv, gate, 0, k=keep * 64)
    ranked = np.argsort(-scores[1:-1], kind="stable")[:keep] + 1
    np.testing.assert_array_equal(blocks[0, 1:-1], np.sort(ranked))


@pytest.mark.parametrize("bits", [0, 4, 8])
def test_glimmer_sparse_incremental_and_trim(shared_engine, bits: int) -> None:
    """A rejected key must stop affecting the row statistics after a partial block rollback."""
    ctx, T = 12 * 64 + 24, 5
    q = mx.zeros((16, T, 128), dtype=mx.bfloat16)
    q[0, :, 0] = 1
    q[1:, :, 32] = 1
    keys = mx.zeros((1, ctx + T, 128), dtype=mx.bfloat16)
    keys[0, 2 * 64 + 3, 0] = 1
    keys[0, 8 * 64 + 1, 32] = 3
    keys[0, 9 * 64 + 2, 32] = 2
    keys[0, -1, 0] = 16
    mx.random.seed(611)
    values = mx.random.normal(keys.shape).astype(mx.bfloat16)
    kv = (*_global_kv(keys, bits), *_global_kv(values, bits))
    gate = mx.zeros((T, 16 * 128), dtype=mx.bfloat16)

    def run(length, incremental):
        return _global_sdpa(shared_engine, q, kv, gate, bits, ctx=length, k=64, incremental=incremental)

    _, initial = run(ctx, False)
    _, extended = run(ctx + T, True)
    trimmed, blocks = run(ctx + 2, True)
    rebuilt, fresh = run(ctx + 2, False)
    np.testing.assert_array_equal(initial[0], [0, 2, 12])
    np.testing.assert_array_equal(extended[0], [0, 8, 12])
    np.testing.assert_array_equal(blocks, initial)
    np.testing.assert_array_equal(blocks, fresh)
    np.testing.assert_array_equal(trimmed, rebuilt)


def _global_sparse_needle_metrics(
    eng: GlimmerNativeDecodeEngine, bits: int, k: int = 4096,
) -> dict[str, float | int | bool]:
    """Plant four keys per KV head and probe one query row per 64-row tile."""
    ctx, heads, T, hd = 262144, 32, 16, 128
    mx.random.seed(821)
    rng = np.random.default_rng(823)
    targets = np.array([[43, 987, 2049, 3995], [101, 1489, 2301, 3822]])
    positions = targets * 64 + [1, 37, 18, 55]
    h = np.repeat([0, 1], 4)
    t = np.tile([0, 15, 1, 15], 2)
    query_heads = h * 16 + np.tile([0, 4, 10, 15], 2)
    idx = (mx.array(h), mx.array(positions.ravel()))

    # Match the background key norm on alternate needles. Double it on the others.
    directions = np.zeros((8, hd), dtype=np.float32)
    for i, row in enumerate(directions):
        row[32 * (i % 4) + np.array([0, 10, 21, 31])] = [0.5, -0.5, -0.5, 0.5]
    keys = mx.random.normal((2, ctx, hd))
    keys = (keys * mx.rsqrt(mx.sum(keys * keys, axis=-1, keepdims=True))).astype(mx.bfloat16)
    keys[idx] = mx.array(directions * np.tile([1, 2], 4)[:, None], dtype=mx.bfloat16)
    # Compensate for unit-length keys to keep ordinary attention scores near standard deviation four.
    q = rng.standard_normal((heads, T, hd), dtype=np.float32) * (4 * hd**0.5)
    q[query_heads, t] = directions * (4 * hd)
    q = mx.array(q, dtype=mx.bfloat16)
    gate = mx.random.normal((T, heads * hd)).astype(mx.bfloat16)
    values = mx.random.normal(keys.shape).astype(mx.bfloat16)
    kv = (*_global_kv(keys, bits), *_global_kv(values, bits))
    mx.eval(*kv)
    del keys, values
    dense, _ = _global_sdpa(eng, q, kv, gate, bits)
    sparse, blocks = _global_sdpa(eng, q, kv, gate, bits, k=k, sink=128, recent=2048)
    hits = np.any(targets[:, :, None] == blocks[:, None, :], axis=-1)
    a, b = dense[t, query_heads], sparse[t, query_heads]
    cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    # Decode the planted values as synthetic vocabulary rows. Check the actual retrieved IDs, not just agreement.
    planted = mx.dequantize(*(c[idx] for c in kv[3:]), group_size=32, bits=bits)
    distractors = rng.standard_normal((64, hd), dtype=np.float32)
    projection = np.concatenate((np.asarray(planted.astype(mx.float32)), distractors))
    expected, actual = (np.argsort(-(x @ projection.T), axis=1)[:, :5] for x in (a, b))
    np.testing.assert_array_equal(expected[:, 0], np.arange(len(h)))
    return {
        "recall": float(hits.mean()), "cosine": float(cosine.min()),
        "top1": np.array_equal(actual[:, 0], expected[:, 0]), "top5": np.array_equal(actual, expected),
        "envelope_bytes": eng.global_envelope_bytes, "selected_count": blocks.shape[1],
    }


@pytest.mark.parametrize("bits", [4, 8])
def test_glimmer_global_sparse_needle_256k(shared_engine, bits: int) -> None:
    metrics = _global_sparse_needle_metrics(shared_engine, bits)
    assert metrics["envelope_bytes"] == 2 * 4096 * 4 * 28
    assert 13 * metrics["envelope_bytes"] < 12 * 1024**2
    assert metrics["selected_count"] == 98
    assert metrics["recall"] == 1.0 and metrics["cosine"] > 0.995, metrics
    assert metrics["top1"] and metrics["top5"], metrics


def test_glimmer_sparse_threshold_and_rebind() -> None:
    """The exact path must remain active through the threshold, even when the block budget fits earlier."""
    model = _make_tiny_glimmer(seed=285, num_heads=10)
    eng = GlimmerNativeDecodeEngine(
        model, global_sparse_k=64, global_sparse_threshold=256, global_sparse_sink=64, global_sparse_recent=64,
    )

    def fresh_cache():
        return _SyntheticHybridCache(
            num_layers=4, layer_types=model.args.layer_types, n_kv_heads=2,
            head_dim=128, swa_window=12, kv_mode="q4_0", max_seq=256,
        )

    prefix, suffix = list(range(256)), list(range(400, 416))
    try:
        cache = fresh_cache()
        assert eng.global_envelope_bytes == 0
        before, _ = eng.verify_block(prefix, cache)
        assert eng.global_envelope_bytes > 0
        gen = cache.alloc_gen
        sparse, _ = eng.verify_block(suffix, cache)
        assert cache.alloc_gen > gen
        eng.rollback(cache, n_keep=0, start_pos=len(prefix))
        eng.suspend_residency()
        eng.sync_from_mlx_cache(cache)
        replay, _ = eng.verify_block(suffix, cache)
        assert mx.array_equal(sparse, replay).item()

        eng.configure_global_sparse()
        dense, _ = eng.verify_block(prefix + suffix, fresh_cache())
        assert mx.array_equal(before, dense[:, :256]).item()
        assert mx.max(mx.abs(sparse - dense[:, 256:])).item() > 1e-5
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# PAIR1: independent bitstream reference, end-to-end coverage and M6 timings
# ---------------------------------------------------------------------------

_STQ_ROWS = {
    32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
}


def _random_stq(rng, n, m, k, dtype=np.float16):
    op, it = (m + 127) // 128 * 4, (k + 127) // 128 * 8
    return SimpleNamespace(
        mode="stq", n=n, bits=n / 16, in_features=k, out_features=m,
        trellis=mx.array(rng.integers(1 << 32, size=(op, it, 2, n // 2), dtype=np.uint32)),
        suh=mx.array(rng.uniform(-1, 1, it * 16).astype(dtype)),
        svh=mx.array((rng.uniform(-1, 1, op * 32) / np.sqrt(k)).astype(dtype)),
    )


def _stq_reference(lin):
    """Decode all 128 circular windows independently of the GPU lane and word arithmetic."""
    op, it, _, nw = lin.trellis.shape
    n = nw * 2
    mul, rot, m0, m1 = _STQ_ROWS[n]
    words = np.asarray(lin.trellis).astype(">u4")
    stream = np.unpackbits(words.view(np.uint8), axis=-1)
    ends = np.arange(1, 129) * (n // 8)
    windows = stream[..., ends[:, None] - np.arange(16, 0, -1)]
    code = windows.astype(np.uint32) @ (np.uint32(1) << np.arange(16, dtype=np.uint32)[::-1])
    prod = code * np.uint32(mul)
    shifted = (prod << rot) | (prod >> (32 - rot))

    def pair(a):
        halves = np.ascontiguousarray(a).view(np.float16)
        return halves[..., 0::2] + halves[..., 1::2]

    weights = np.stack([pair(prod & m0), pair(shifted & m1)], axis=-1)
    # [op, it, half-tile, column, row-pair, high-column, high-row, within-pair]
    c = weights.reshape(op, it, 2, 8, 4, 2, 2, 2).transpose(1, 6, 4, 7, 0, 2, 5, 3)
    mat = mx.array(c.reshape(it * 16, op * 32).astype(np.float32)) * 4096
    su, sv = lin.suh.astype(mx.float32), lin.svh.astype(mx.float32)

    def fwht(x):
        return mx.hadamard_transform(x.reshape(-1, 128), scale=128 ** -0.5).reshape(x.shape)

    def apply(x):
        x = x.reshape(-1, lin.in_features).astype(mx.float32)
        z = fwht(mx.pad(x, [(0, 0), (0, it * 16 - lin.in_features)]) * su)
        return (fwht(z @ mat) * sv)[:, :lin.out_features]

    return apply


@pytest.mark.parametrize("n", _STQ_ROWS)
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_stq_pair1_all_rates(shared_engine, n, dtype):
    """Check GEMV, fused NAX and raw TM2 through the actual native dispatch."""
    from runtime_mlx.glimmer.native.native_decode import GLIMMER_LIN_STQ

    rng = np.random.default_rng(100 + n)
    # Partial final blocks deliberately exercise both input padding and output slicing.
    k, m = 255, 249
    lin = _random_stq(rng, n, m, k, dtype)
    ref = _stq_reference(lin)
    if dtype is np.float16:
        del lin.n  # Infer N from the tile width, never int(bits).
    pinned = []
    desc = build_linear_desc(lin, pinned)
    assert (desc.kind, desc.M, desc.K, desc.aux) == (GLIMMER_LIN_STQ, m, k, n)
    assert desc.flags & 3 == (3 if dtype is np.float32 else 0)
    assert desc.w2.ptr == mx_ptr_view(lin.suh).ptr
    assert desc.w3.ptr == mx_ptr_view(lin.svh).ptr
    for t in (1, 4, 8, 16, 64):
        x = mx.array(rng.normal(0, 0.45, (t, k)).astype(np.float32), dtype=mx.bfloat16)
        expected = ref(x)
        for fp32 in (False, True):
            y = mx.zeros((t, m), dtype=mx.float32 if fp32 else mx.bfloat16)
            mx.eval(x, y, expected)
            rc = shared_engine._lib.glimmer_test_linear(
                shared_engine.handle, ctypes.byref(desc), t, fp32, mx_ptr_view(x), mx_ptr_view(y)
            )
            assert rc == 0
            error = mx.max(mx.abs(y.astype(mx.float32) - expected)).item()
            assert error < (1e-3 if fp32 else 1e-2), (n, dtype, t, fp32, error)


@pytest.mark.parametrize("t", [32, 33, 64])
def test_stq_tm2_split_matches_single(shared_engine, t):
    """Keep both packed inputs intact while two TM2 products reuse one FP32 output."""
    rng = np.random.default_rng(404 + t)
    k = 255
    first = _random_stq(rng, 40, 248, k)
    second = _random_stq(rng, 56, 377 + 128, k + 128, np.float32)
    # Give the second trellis extra padding in both dimensions.
    second.in_features, second.out_features = k, 377
    x = mx.array(rng.normal(0, 0.45, (t, k)).astype(np.float32), dtype=mx.bfloat16)
    pinned, descs, singles = [], [], []
    for lin in (first, second):
        desc = build_linear_desc(lin, pinned)
        descs.append(ctypes.byref(desc))
        y = mx.zeros((t, lin.out_features), dtype=mx.bfloat16)
        expected = _stq_reference(lin)(x)
        mx.eval(x, y, expected)
        assert shared_engine._lib.glimmer_test_linear(
            shared_engine.handle, descs[-1], t, 0, mx_ptr_view(x), mx_ptr_view(y)
        ) == 0
        assert mx.max(mx.abs(y.astype(mx.float32) - expected)).item() < 1e-2
        singles.append(y.reshape(-1))

    split = shared_engine._lib.glimmer_test_stq_split
    ptr = ctypes.POINTER(GlimmerLinearDesc)
    split.argtypes = [ctypes.c_void_p, ptr, ptr, ctypes.c_uint32, LamqPtrView, LamqPtrView]
    split.restype = ctypes.c_int
    expected = mx.concatenate(singles)
    out = mx.zeros_like(expected)
    mx.eval(expected, out)
    assert split(shared_engine.handle, *descs, t, mx_ptr_view(x), mx_ptr_view(out)) == 0
    assert mx.all(out.view(mx.uint16) == expected.view(mx.uint16)).item()


@pytest.mark.parametrize("layout", ["fused", "split", "mixed"])
def test_stq_mixed_layer(layout):
    """Check fused, independent STQ and mixed STQ/BF12 projections."""
    rng = np.random.default_rng(1729)
    ref = _make_tiny_glimmer(
        num_layers=1, hidden_size=256, intermediate_size=512, num_heads=4, num_kv_heads=2,
        head_dim=64, vocab_size=256, sliding_window=32,
    )
    layer = ref.layers[0]
    attn, mlp = layer.self_attn, layer.mlp
    native_attn = SimpleNamespace(is_sliding=True, use_rope=True)
    native_mlp = SimpleNamespace()
    def install(dst, src, name, n, parts):
        sizes = [getattr(src, part).weight.shape[0] for part in parts]
        k = getattr(src, parts[0]).weight.shape[1]
        lin = _random_stq(rng, n, sum(sizes), k, np.float32 if n in (40, 56) else np.float16)
        setattr(dst, name, lin)
        apply = _stq_reference(lin)
        off = 0
        for part, count in zip(parts, sizes):
            def project(x, begin=off, width=count):
                values = apply(x)[:, begin:begin + width]
                return values.reshape(*x.shape[:-1], width).astype(mx.bfloat16)

            setattr(src, part, project)
            off += count

    install(native_attn, attn, "o_proj", 56, ["o_proj"])
    install(native_mlp, mlp, "down_proj", 56, ["down_proj"])
    if layout == "fused":
        install(native_attn, attn, "qkvg_proj", 40, ["q_proj", "k_proj", "v_proj", "gate_proj"])
        install(native_mlp, mlp, "gate_up_proj", 48, ["gate_proj", "up_proj"])
    else:
        install(native_attn, attn, "q_proj", 40, ["q_proj"])
        install(native_attn, attn, "gate_proj", 32, ["gate_proj"])
        install(native_mlp, mlp, "gate_proj", 48, ["gate_proj"])
        install(native_mlp, mlp, "up_proj", 64, ["up_proj"])
        for name in ("k_proj", "v_proj"):
            if layout == "split":
                install(native_attn, attn, name, 48, [name])
                continue
            packed = encode_bf12_exact(getattr(attn, name).weight)
            assert packed is not None
            setattr(native_attn, name, packed)
    mixed = SimpleNamespace(
        self_attn=native_attn, mlp=native_mlp, input_layernorm=layer.input_layernorm,
        post_attention_layernorm=layer.post_attention_layernorm,
        pre_feedforward_layernorm=layer.pre_feedforward_layernorm,
        post_feedforward_layernorm=layer.post_feedforward_layernorm,
    )
    model = SimpleNamespace(
        cfg=ref.args, layers=[mixed], embed_tokens=ref.model.embed_tokens,
        norm=ref.model.norm, lm_head=ref.lm_head,
    )
    assert can_use_native_glimmer(model)
    eng = GlimmerNativeDecodeEngine(model)
    try:
        cache = _SyntheticHybridCache(
            num_layers=1, layer_types=ref.args.layer_types, n_kv_heads=2, head_dim=64, swa_window=32,
        )
        for t in (1, 7, 16):
            tokens = list(range(t))
            expected, _ = _capture_mlx_reference(ref, tokens, [])
            cache.offset = 0
            got, _ = eng.verify_block(tokens, cache)
            delta = mx.abs(got - expected.astype(mx.float32))
            assert mx.mean(delta).item() < 0.003 and mx.max(delta).item() < 0.02
    finally:
        eng.close()


@pytest.mark.skipif(os.environ.get("LAMQ6_M6_BENCH") != "1", reason="Opt-in M6 timings")
@pytest.mark.parametrize("n", [40, 48, 56, 64])
def test_stq_cold_m6(n):
    """Measure full-size projections and one complete SWA layer without a vocabulary projection."""
    cfg = MlxLmGlimmerArgs(num_hidden_layers=1)
    h, i = cfg.hidden_size, cfg.intermediate_size
    q, kv = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
    assert (h, i, q, kv) == (6656, 19968, 4096, 256)
    rng = np.random.default_rng(774 + n)
    mlp = SimpleNamespace(
        gate_up_proj=_random_stq(rng, n, 2 * i, h),
        down_proj=_random_stq(rng, n, h, i),
    )
    eng = GlimmerNativeDecodeEngine()
    try:
        projections = (mlp.gate_up_proj, mlp.down_proj)
        mlp_bytes = sum(p.trellis.nbytes for p in projections)
        # Exercise raw TM2 before decode to let the GPU leave its idle power state.
        pinned = []
        elapsed = 0.0
        for p in projections:
            desc = build_linear_desc(p, pinned)
            x = mx.random.normal((64, desc.K), dtype=mx.bfloat16)
            y = mx.zeros((64, desc.M), dtype=mx.bfloat16)
            mx.eval(x, y)

            def run_linear():
                rc = eng._lib.glimmer_test_linear(
                    eng.handle, ctypes.byref(desc), 64, 0, mx_ptr_view(x), mx_ptr_view(y)
                )
                assert rc == 0

            elapsed += _cold_m6_ms(eng, run_linear)
        print(
            f"STQ-{n / 16:g} TM2 T=64: {elapsed:.4f} ms, {mlp_bytes / elapsed / 1e6:.2f} GB/s, "
            f"{6 * 64 * h * i / elapsed / 1e9:.2f} TF/s"
        )

        assert 6 * 64 * h * i / elapsed / 1e9 >= 14.0
        attn = SimpleNamespace(
            is_sliding=True, use_rope=True,
            qkvg_proj=_random_stq(rng, n, 2 * (q + kv), h),
            o_proj=_random_stq(rng, n, h, q),
        )
        norm = SimpleNamespace(weight=mx.zeros((h,), dtype=mx.bfloat16))
        layer = SimpleNamespace(
            self_attn=attn, mlp=mlp, input_layernorm=norm, post_attention_layernorm=norm,
            pre_feedforward_layernorm=norm, post_feedforward_layernorm=norm,
        )
        eng.bind_model(SimpleNamespace(cfg=cfg, norm=norm, layers=[layer]))
        bench = eng._lib.glimmer_test_stq_mlp
        bench.argtypes = [ctypes.c_void_p, ctypes.c_uint32, LamqPtrView, LamqPtrView]
        bench.restype = ctypes.c_int
        embeddings = mx.random.normal((16, h), dtype=mx.bfloat16)
        out = mx.zeros_like(embeddings)
        mx.eval(embeddings, out)
        for t in (1, 8, 16):
            def run_mlp():
                rc = bench(eng.handle, t, mx_ptr_view(embeddings), mx_ptr_view(out))
                assert rc == 0

            elapsed = _cold_m6_ms(eng, run_mlp)
            print(
                f"STQ-{n / 16:g} MLP T={t}: {elapsed:.4f} ms, {mlp_bytes / elapsed / 1e6:.2f} GB/s, "
                f"projected {52 * elapsed:.2f} ms/52L"
            )
            if t in (8, 16) and n != 64:
                assert elapsed * 52 <= {40: 65, 48: 75, 56: 82}[n]

        cache = _SyntheticHybridCache(
            num_layers=1, layer_types=cfg.layer_types, n_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim, swa_window=cfg.sliding_window,
        )

        def run_layer():
            cache.offset = 0
            eng._run_chunk([], cache, logits_mode=0, x_emb_override=embeddings)

        elapsed = _cold_m6_ms(eng, run_layer)
        nbytes = mlp_bytes + attn.qkvg_proj.trellis.nbytes + attn.o_proj.trellis.nbytes
        print(
            f"STQ-{n / 16:g} layer T=16: {elapsed:.4f} ms, {nbytes / elapsed / 1e6:.2f} GB/s, "
            f"projected {52 * elapsed:.2f} ms/52L"
        )
        if n in (48, 56):
            assert elapsed <= {48: 1.65, 56: 1.75}[n]
    finally:
        eng.close()
