"""Live Apple Silicon Metal 4 compilation, kernel unit tests, and end-to-end parity
tests for `runtime_mlx.glimmer.native` against `mlx_lm.models.muse_glimmer.Model`.
"""
from __future__ import annotations

import ctypes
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
    required = [
        "glimmer_embed_gather_scaleless_rmsnorm_bf16",
        "glimmer_scaleless_rmsnorm_bf16",
        "glimmer_centered_rmsnorm_bf16",
        "glimmer_centered_rmsnorm_res_add_bf16",
        "glimmer_rmsnorm_bf16",
        "glimmer_pack_qkvg_bf16",
        "glimmer_prep_qkvg_bf16",
        "glimmer_prep_qkvg_q8",
        "glimmer_prep_qkvg_q4",
        "glimmer_swa_commit_ring_bf16",
        "glimmer_swa_restore_ring_bf16",
        "glimmer_sdpa_splitk_gate_bf16",
        "glimmer_sdpa_splitk_gate_q8",
        "glimmer_sdpa_splitk_gate_q4",
        "glimmer_sdpa_merge_gate_bf16",
        "glimmer_swiglu_bf16",
        "glimmer_logit_softcap_f32",
        "glimmer_copy_tap_bf16",
        "glimmer_zp16_q4_g64_t1_bf16",
        "glimmer_cert4p1_full_t1_f32",
        "glimmer_cert5p1_full_t1_f32",
    ]
    for kname in required:
        assert shared_engine.has_kernel(kname), f"Missing Metal kernel: {kname}"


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


@pytest.mark.parametrize("eps,w_dtype", [(1e-5, mx.bfloat16), (1e-8, mx.bfloat16), (1e-5, mx.float32), (1e-8, mx.float32)])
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

    w_is_f32 = 1 if w_dtype == mx.float32 else 0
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


@pytest.mark.parametrize("T", [1, 4, 10])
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
    """Run ground-truth `mlx_lm.models.muse_glimmer.Model` while capturing exact `LayerInputs`."""
    inp = mx.array([tokens], dtype=mx.int32)
    h = model.model.embed_tokens(inp)
    h = mx.fast.rms_norm(h, None, model.model.embed_eps)
    cache = model.make_cache()
    masks = model.model._masks(h, cache)
    tapped: dict[int, mx.array] = {}
    for li, (layer, c, mask) in enumerate(zip(model.model.layers, cache, masks)):
        if li in tap_layers:
            tapped[li] = h
        h = layer(h, mask, c)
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
    - DFlash-2 `LayerInputs` tapped hidden state check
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

        # Verify DFlash-2 LayerInputs tapped hidden states match exact FP32 reference!
        tap_max_tol = {"bf16": 0.25, "q8_0": 0.25, "q4_0": 0.28}[kv_mode]
        tap_mean_tol = {"bf16": 0.05, "q8_0": 0.05, "q4_0": 0.06}[kv_mode]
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

