"""Unit and numerical-parity tests for shared Apple Silicon MLX primitives and Qwen4 kernels.

All tests run without downloaded model weights or PyTorch.
"""
from __future__ import annotations

import ast
import json
import struct
from importlib.util import resolve_name
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from runtime_mlx.qwen4.codec import fwht_pow2_np
from runtime_mlx.common.metal_ops import (
    HIGH_RAM_BYTES,
    apple_silicon_memory_bytes,
    gdn_pre_dyn_kernel,
    gdn_pre_kernel,
    gdn_pre_multi_kernel,
    gdn_step_ab_kernel,
    gdn_step_dyn_ab_kernel,
    gdn_step_dyn_kernel,
    gdn_step_kernel,
    gdn_step_multi_ab_kernel,
    gdn_step_multi_kernel,
    get_gdn_post_kernel,
    is_high_ram_mac,
    make_sparse_gather_sdpa_kernel,
    qsa_score_kernel,
    rht2048_kernel,
    rht2048_multi_kernel,
    swiglu_rht512_kernel,
)
from runtime_mlx.common.repack import (
    RepackedQFusedMLX,
    RepackedQLinearMLX,
    can_repack_linear_mlx,
    decode_packed_linear_bf16,
    maybe_repack_fused_mlx,
    maybe_repack_linear_mlx,
    nvfp4_luts_mx,
    qmm_tile_rows,
    repack_nvfp4r_to_mlx_q4,
    repack_packed_linear_to_mlx_q8,
    rot_apply_vec,
    tile_quantized_projections,
)
from runtime_mlx.common.safetensors_stream import (
    ST_DTYPE_MAP,
    atomic_save_mlx_streaming,
    best_disk_prefix,
    evict_disk_lru,
    mx_dtype_from_str,
    open_safetensors_header,
    prune_superseded_chains,
    read_safetensors_tensor,
    resolve_delta_chain,
    sweep_disk_cache_index,
)
from runtime_mlx.common.speculative import (
    AdaptiveDraftDepth,
    DraftConfidencePolicy,
    greedy_top1_and_prob,
    sample_next_mx,
    sampling_probs,
    short_match_gate,
    sparse_topk_probs,
    verify_deterministic,
    verify_deterministic_sparse,
    verify_sampled,
    verify_sampled_sparse,
    verify_sampled_subset,
)
from runtime_mlx.common.dense_stage import DenseStage, _u32, build_fast_luts
from runtime_mlx.qwen4.cache import Qwen4CacheMLX, Qwen4DrafterCacheMLX
from runtime_mlx.qwen4.kernels import (
    _q4_hc_combine_norm_k,
    _qsa_attention,
)
from runtime_mlx.qwen4.layers import PackedQwen4LMHeadMLX, _dense_stage_item
from runtime_mlx.qwen4.model import qwen4_rms_norm_gated_mx, qwen4_rms_norm_mx
from runtime_mlx.qwen4.prompt_cache import Qwen4PromptCache
from runtime_mlx.qwen4.codec import Qwen4Config


def test_shared_kernels_do_not_import_model_packages_even_on_lazy_paths():
    root = Path(__file__).resolve().parents[2] / "runtime_mlx" / "common"
    forbidden = ("runtime_mlx.qwen4.", "runtime_mlx.server.", "runtime_mlx.legacy.")
    for path in root.rglob("*.py"):
        parent = ".".join(path.parent.relative_to(root.parents[1]).parts)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                package = resolve_name("." * node.level + (node.module or ""), parent)
                modules = [f"{package}.{alias.name}" for alias in node.names]
            else:
                continue
            for module in modules:
                assert not (module + ".").startswith(forbidden), (path.name, node.lineno)


def test_apple_silicon_memory_helpers() -> None:
    with (
        patch.object(mx, "default_device", return_value=mx.gpu),
        patch.object(mx, "device_info", return_value={"memory_size": 24 * 1024**3}),
    ):
        assert apple_silicon_memory_bytes() == 24 * 1024**3
        assert is_high_ram_mac() is False

    with (
        patch.object(mx, "default_device", return_value=mx.gpu),
        patch.object(mx, "device_info", return_value={"memory_size": 32 * 1024**3}),
    ):
        assert apple_silicon_memory_bytes() == 32 * 1024**3
        assert is_high_ram_mac() is True
        assert is_high_ram_mac(HIGH_RAM_BYTES) is True

    with patch.object(mx, "default_device", return_value=mx.cpu):
        assert apple_silicon_memory_bytes() == 0
        assert is_high_ram_mac() is False


def test_qwen4_hc_combine_norm() -> None:
    rng = np.random.default_rng(1)
    for bt in (1, 4, 7):
        hyper_in = mx.array(rng.standard_normal((1, bt, 8192)).astype(np.float32), dtype=mx.bfloat16)
        delta = mx.array(rng.standard_normal((1, bt, 2048)).astype(np.float32), dtype=mx.bfloat16)
        inj = mx.array(rng.standard_normal((1, bt, 4)).astype(np.float32), dtype=mx.float32)
        norm_w = mx.array(rng.standard_normal((8192,)).astype(np.float32), dtype=mx.bfloat16)

        h_out, h_norm_out = _q4_hc_combine_norm_k(
            inputs=[hyper_in, delta, inj, norm_w],
            grid=(bt * 4 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[hyper_in.shape, hyper_in.shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        ref_h = (
            hyper_in.reshape(1, bt, 4, 2048).astype(mx.float32)
            + inj[..., None] * delta[:, :, None, :].astype(mx.float32)
        ).reshape(1, bt, 8192).astype(mx.bfloat16)
        ref_norm = qwen4_rms_norm_mx(ref_h, norm_w, eps=1e-6, group_size=2048)
        mx.eval(h_out, h_norm_out, ref_h, ref_norm)
        dh = float(mx.max(mx.abs(h_out.astype(mx.float32) - ref_h.astype(mx.float32))).item())
        dn = float(mx.max(mx.abs(h_norm_out.astype(mx.float32) - ref_norm.astype(mx.float32))).item())
        assert dh <= 2e-2, f"HC combine mismatch bt={bt}: {dh}"
        assert dn <= 5e-2, f"HC norm mismatch bt={bt}: {dn}"


def test_rht2048_multi_and_swiglu_rht512() -> None:
    rng = np.random.default_rng(2)

    # 1. Single-sign RHT-2048
    x = mx.array(rng.standard_normal((5, 2048)).astype(np.float32), dtype=mx.bfloat16)
    s_in = mx.array(rng.choice([-1.0, 1.0], size=(2048,)).astype(np.float32))
    y_fast = rht2048_kernel(
        inputs=[x, s_in],
        grid=(5 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(5, 2048)],
        output_dtypes=[mx.float16],
    )[0]
    ref = mx.array(
        fwht_pow2_np(np.asarray(x.astype(mx.float32), dtype=np.float32) * np.asarray(s_in, dtype=np.float32)),
        dtype=mx.float16,
    )
    mx.eval(y_fast, ref)
    d2048 = float(mx.max(mx.abs(y_fast.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert d2048 <= 2e-3, f"RHT-2048 mismatch: {d2048}"

    # 2. Multi-sign RHT-2048 across M=3 sign vectors and T=4 tokens
    M, T = 3, 4
    x_m = mx.array(rng.standard_normal((T, 2048)).astype(np.float32), dtype=mx.bfloat16)
    s_m = mx.array(rng.choice([-1.0, 1.0], size=(M, 2048)).astype(np.float32))
    y_m = rht2048_multi_kernel(
        inputs=[x_m, s_m, _u32(T)],
        grid=(M * T * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, T, 2048)],
        output_dtypes=[mx.float16],
    )[0]
    x_np = np.asarray(x_m.astype(mx.float32), dtype=np.float32)
    s_np = np.asarray(s_m, dtype=np.float32)
    ref_m = np.stack([fwht_pow2_np(x_np * s_np[mi : mi + 1]) for mi in range(M)], axis=0).astype(np.float16)
    mx.eval(y_m)
    d_multi = float(np.max(np.abs(np.asarray(y_m.astype(mx.float32)) - ref_m.astype(np.float32))))
    assert d_multi <= 2e-3, f"RHT-2048 multi mismatch: {d_multi}"

    # 3. Fused 1-barrier SwiGLU + RHT-512 across multiple batch/slot sizes
    s_dn = mx.array(rng.choice([-1.0, 1.0], size=(256, 512)).astype(np.float32))
    for n_slots in (1, 8, 32, 64):
        gu = mx.array(rng.standard_normal((n_slots, 1024)).astype(np.float32))
        eids = mx.array(rng.integers(0, 256, size=(n_slots,), dtype=np.uint32))
        y_sw = swiglu_rht512_kernel(
            inputs=[gu, s_dn, eids],
            grid=(n_slots * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_slots, 512)],
            output_dtypes=[mx.float16],
        )[0]
        gu_bf = gu.astype(mx.bfloat16)
        gate = gu_bf[:, :512].astype(mx.float32)
        up = gu_bf[:, 512:].astype(mx.float32)
        act = (nn.silu(gate) * up).astype(mx.bfloat16).astype(mx.float32)
        ref_sw = mx.array(
            fwht_pow2_np(np.asarray(act, dtype=np.float32) * np.asarray(s_dn[eids], dtype=np.float32)),
            dtype=mx.float16,
        )
        mx.eval(y_sw, ref_sw)
        d512 = float(mx.max(mx.abs(y_sw.astype(mx.float32) - ref_sw.astype(mx.float32))).item())
        assert d512 <= 5e-3, f"SwiGLU+RHT-512 mismatch (n_slots={n_slots}): {d512}"


def test_gdn_multi_dyn_rollback_and_post() -> None:
    rng = np.random.default_rng(3)
    HK, HV, DK, DV = 16, 32, 128, 128
    CD = HK * DK * 2 + HV * DV

    def _run_ref_loop(qkv: mx.array, c_st0: mx.array, conv_w: mx.array, a_f: mx.array, b_f: mx.array, A_exp_neg: mx.array, dt_bias: mx.array, S0: mx.array):
        T = int(qkv.shape[1])
        cs_ref = c_st0
        S_ref = S0
        xs_ref, cs_hists_ref, ys_ref, S_hists_ref = [], [], [], []
        for t in range(T):
            xt, cs_ref = gdn_pre_kernel(
                inputs=[qkv[0, t].astype(mx.float32), cs_ref, conv_w],
                template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", qkv.dtype)],
                grid=(CD, 1, 1),
                threadgroup=(DK, 1, 1),
                output_shapes=[(CD,), (3, CD)],
                output_dtypes=[mx.float32, mx.float32],
            )
            yt, S_ref = gdn_step_kernel(
                inputs=[xt, a_f[t], b_f[t], A_exp_neg, dt_bias, S_ref],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV),
                threadgroup=(32, 1, 1),
                output_shapes=[(HV * DV,), (HV, DV, DK)],
                output_dtypes=[mx.float32, mx.float32],
            )
            xs_ref.append(xt)
            cs_hists_ref.append(cs_ref)
            ys_ref.append(yt)
            S_hists_ref.append(S_ref)
        return mx.stack(xs_ref, axis=0), cs_ref, mx.stack(cs_hists_ref, axis=0), mx.stack(ys_ref, axis=0), S_ref, S_hists_ref

    # 1. Multi-step verify kernels + rollback for T=2..6
    for T in (2, 3, 4, 5, 6):
        qkv = mx.array(rng.standard_normal((1, T, CD)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
        c_st0 = mx.array(rng.standard_normal((3, CD)).astype(np.float32) * 0.2)
        conv_w = mx.array(rng.standard_normal((4, CD)).astype(np.float32) * 0.2)
        a_f = mx.array(rng.standard_normal((T, HV)).astype(np.float32) * 0.3)
        b_f = mx.array(rng.standard_normal((T, HV)).astype(np.float32) * 0.3)
        A_exp_neg = mx.array(-np.exp(rng.uniform(-2.0, 0.5, size=(HV,))).astype(np.float32))
        dt_bias = mx.array(rng.standard_normal((HV,)).astype(np.float32) * 0.2)
        S0 = mx.array(rng.standard_normal((HV, DV, DK)).astype(np.float32) * 0.1)

        x_multi, cs_out_m, cs_hist_m = gdn_pre_multi_kernel(
            inputs=[qkv[0].astype(mx.float32), c_st0, conv_w],
            template=[("T_STEPS", T), ("CD", CD), ("HK", HK), ("DK", DK), ("ACT", qkv.dtype)],
            grid=(CD, 1, 1),
            threadgroup=(DK, 1, 1),
            output_shapes=[(T, CD), (3, CD), (T, 3, CD)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        y_multi, S_out_m = gdn_step_multi_kernel(
            inputs=[x_multi, a_f, b_f, A_exp_neg, dt_bias, S0],
            template=[("T_STEPS", T), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
            grid=(32, DV, HV),
            threadgroup=(32, 1, 1),
            output_shapes=[(T, HV * DV), (HV, DV, DK)],
            output_dtypes=[mx.float32, mx.float32],
        )
        x_ref, cs_ref, cs_hist_ref, y_ref, S_ref, S_hists_ref = _run_ref_loop(
            qkv, c_st0, conv_w, a_f, b_f, A_exp_neg, dt_bias, S0,
        )
        mx.eval(x_multi, cs_out_m, cs_hist_m, y_multi, S_out_m, x_ref, cs_ref, cs_hist_ref, y_ref, S_ref)
        assert float(mx.max(mx.abs(x_multi - x_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(cs_out_m - cs_ref)).item()) < 1e-6
        assert float(mx.max(mx.abs(cs_hist_m - cs_hist_ref)).item()) < 1e-6
        assert float(mx.max(mx.abs(y_multi - y_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(S_out_m - S_ref)).item()) < 1e-5

        for n_keep in range(1, T):
            _, S_kept = gdn_step_multi_kernel(
                inputs=[x_multi[:n_keep], a_f[:n_keep], b_f[:n_keep], A_exp_neg, dt_bias, S0],
                template=[("T_STEPS", n_keep), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV),
                threadgroup=(32, 1, 1),
                output_shapes=[(n_keep, HV * DV), (HV, DV, DK)],
                output_dtypes=[mx.float32, mx.float32],
            )
            mx.eval(S_kept)
            assert float(mx.max(mx.abs(S_kept - S_hists_ref[n_keep - 1])).item()) < 1e-5

    # 2. Dynamic-T prefill kernels (T=1, 4, 17, 64)
    for T in (1, 4, 17, 64):
        qkv = mx.array(rng.standard_normal((1, T, CD)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
        c_st0 = mx.array(rng.standard_normal((3, CD)).astype(np.float32) * 0.2)
        conv_w = mx.array(rng.standard_normal((4, CD)).astype(np.float32) * 0.2)
        a_f = mx.array(rng.standard_normal((T, HV)).astype(np.float32) * 0.3)
        b_f = mx.array(rng.standard_normal((T, HV)).astype(np.float32) * 0.3)
        A_exp_neg = mx.array(-np.exp(rng.uniform(-2.0, 0.5, size=(HV,))).astype(np.float32))
        dt_bias = mx.array(rng.standard_normal((HV,)).astype(np.float32) * 0.2)
        S0 = mx.array(rng.standard_normal((HV, DV, DK)).astype(np.float32) * 0.1)
        t_m = _u32(T)

        x_dyn, cs_dyn = gdn_pre_dyn_kernel(
            inputs=[qkv[0], c_st0, conv_w, t_m],
            template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", qkv.dtype)],
            grid=(CD, 1, 1),
            threadgroup=(DK, 1, 1),
            output_shapes=[(T, CD), (3, CD)],
            output_dtypes=[mx.float32, mx.float32],
        )
        y_dyn, S_dyn = gdn_step_dyn_kernel(
            inputs=[x_dyn, a_f, b_f, A_exp_neg, dt_bias, S0, t_m],
            template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
            grid=(32, DV, HV),
            threadgroup=(32, 1, 1),
            output_shapes=[(T, HV * DV), (HV, DV, DK)],
            output_dtypes=[mx.float32, mx.float32],
        )
        x_ref, cs_ref, _, y_ref, S_ref, _ = _run_ref_loop(
            qkv, c_st0, conv_w, a_f, b_f, A_exp_neg, dt_bias, S0,
        )
        mx.eval(x_dyn, cs_dyn, y_dyn, S_dyn, x_ref, cs_ref, y_ref, S_ref)
        assert float(mx.max(mx.abs(x_dyn - x_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(cs_dyn - cs_ref)).item()) < 1e-6
        assert float(mx.max(mx.abs(y_dyn - y_ref)).item()) < 1e-5
        assert float(mx.max(mx.abs(S_dyn - S_ref)).item()) < 1e-5

    # 3. BF16-native gdn_pre* + interleaved fused-AB gdn_step*_ab kernels (T=1, multi + rollback, dyn)
    qkv1 = mx.array(rng.standard_normal((1, 1, CD)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    c_st0 = mx.array(rng.standard_normal((3, CD)).astype(np.float32) * 0.2)
    conv_w = mx.array(rng.standard_normal((4, CD)).astype(np.float32) * 0.2)
    ab1 = mx.array(rng.standard_normal((1, 2 * HV)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    A_exp_neg = mx.array(-np.exp(rng.uniform(-2.0, 0.5, size=(HV,))).astype(np.float32))
    dt_bias = mx.array(rng.standard_normal((HV,)).astype(np.float32) * 0.2)
    S0 = mx.array(rng.standard_normal((HV, DV, DK)).astype(np.float32) * 0.1)
    x1_bf, cs1_bf = gdn_pre_kernel(
        inputs=[qkv1[0, 0], c_st0, conv_w],
        template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", qkv1.dtype)],
        grid=(CD, 1, 1),
        threadgroup=(DK, 1, 1),
        output_shapes=[(CD,), (3, CD)],
        output_dtypes=[mx.float32, mx.float32],
    )
    y1_ab, S1_ab = gdn_step_ab_kernel(
        inputs=[x1_bf, ab1[0], A_exp_neg, dt_bias, S0],
        template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
        grid=(32, DV, HV),
        threadgroup=(32, 1, 1),
        output_shapes=[(HV * DV,), (HV, DV, DK)],
        output_dtypes=[mx.float32, mx.float32],
    )
    x1_ref, cs1_ref, _, y1_ref, S1_ref, _ = _run_ref_loop(
        qkv1, c_st0, conv_w, ab1[:, :HV].astype(mx.float32), ab1[:, HV:].astype(mx.float32), A_exp_neg, dt_bias, S0,
    )
    mx.eval(x1_bf, cs1_bf, y1_ab, S1_ab, x1_ref, cs1_ref, y1_ref, S1_ref)
    assert float(mx.max(mx.abs(x1_bf - x1_ref[0])).item()) < 1e-5
    # Explicitly verify V-head channels (c >= 2*HK*DK) match with the uniform head guard
    v_off = 2 * HK * DK
    assert float(mx.max(mx.abs(x1_bf[v_off:] - x1_ref[0, v_off:])).item()) < 1e-5
    assert float(mx.max(mx.abs(cs1_bf - cs1_ref)).item()) < 1e-6
    assert float(mx.max(mx.abs(y1_ab - y1_ref[0])).item()) < 1e-5
    assert float(mx.max(mx.abs(S1_ab - S1_ref)).item()) < 1e-5

    T_ab = 4
    qkv_ab = mx.array(rng.standard_normal((1, T_ab, CD)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    ab_m = mx.array(rng.standard_normal((T_ab, 2 * HV)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    xm_bf, csm_bf, csm_hist = gdn_pre_multi_kernel(
        inputs=[qkv_ab[0], c_st0, conv_w],
        template=[("T_STEPS", T_ab), ("CD", CD), ("HK", HK), ("DK", DK), ("ACT", qkv_ab.dtype)],
        grid=(CD, 1, 1),
        threadgroup=(DK, 1, 1),
        output_shapes=[(T_ab, CD), (3, CD), (T_ab, 3, CD)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    ym_ab, Sm_ab = gdn_step_multi_ab_kernel(
        inputs=[xm_bf, ab_m, A_exp_neg, dt_bias, S0],
        template=[("T_STEPS", T_ab), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
        grid=(32, DV, HV),
        threadgroup=(32, 1, 1),
        output_shapes=[(T_ab, HV * DV), (HV, DV, DK)],
        output_dtypes=[mx.float32, mx.float32],
    )
    yd_ab, Sd_ab = gdn_step_dyn_ab_kernel(
        inputs=[xm_bf, ab_m, A_exp_neg, dt_bias, S0, _u32(T_ab)],
        template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
        grid=(32, DV, HV),
        threadgroup=(32, 1, 1),
        output_shapes=[(T_ab, HV * DV), (HV, DV, DK)],
        output_dtypes=[mx.float32, mx.float32],
    )
    xm_ref, csm_ref, csm_href, ym_ref, Sm_ref, Sm_hists_ref = _run_ref_loop(
        qkv_ab, c_st0, conv_w, ab_m[:, :HV].astype(mx.float32), ab_m[:, HV:].astype(mx.float32), A_exp_neg, dt_bias, S0,
    )
    mx.eval(xm_bf, csm_bf, csm_hist, ym_ab, Sm_ab, yd_ab, Sd_ab, xm_ref, csm_ref, csm_href, ym_ref, Sm_ref)
    assert float(mx.max(mx.abs(xm_bf - xm_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(csm_hist - csm_href)).item()) < 1e-6
    assert float(mx.max(mx.abs(ym_ab - ym_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(Sm_ab - Sm_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(yd_ab - ym_ref)).item()) < 1e-5
    assert float(mx.max(mx.abs(Sd_ab - Sm_ref)).item()) < 1e-5
    # Verify rollback with fused-AB multi kernel
    _, S_rb_ab = gdn_step_multi_ab_kernel(
        inputs=[xm_bf[:2], ab_m[:2], A_exp_neg, dt_bias, S0],
        template=[("T_STEPS", 2), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
        grid=(32, DV, HV),
        threadgroup=(32, 1, 1),
        output_shapes=[(2, HV * DV), (HV, DV, DK)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(S_rb_ab)
    assert float(mx.max(mx.abs(S_rb_ab - Sm_hists_ref[1])).item()) < 1e-5

    # 4. Fused GDN post-norm + gate (sigmoid & silu, BF16-native in/out + integer eps=0)
    T_post = 5
    y_in = mx.array(rng.standard_normal((T_post, HV, DV)).astype(np.float32) * 0.5)
    z_in = mx.array(rng.standard_normal((T_post, HV, DV)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    nw = mx.array(rng.standard_normal((DV,)).astype(np.float32) * 0.3 + 1.0, dtype=mx.bfloat16)
    nw_f32 = nw.astype(mx.float32)
    for gate_sigmoid, act_name in ((True, "sigmoid"), (False, "silu")):
        post_k = get_gdn_post_kernel(1e-6, gate_sigmoid)
        # BF16 z_in directly and BF16 output directly
        (out_bf,) = post_k(
            inputs=[y_in.reshape(-1), z_in.reshape(-1), nw_f32],
            template=[("DV", DV), ("ACT", mx.bfloat16)],
            grid=(T_post * HV * DV, 1, 1),
            threadgroup=(DV, 1, 1),
            output_shapes=[(T_post * HV * DV,)],
            output_dtypes=[mx.bfloat16],
        )
        out_fast = out_bf.reshape(T_post, HV, DV)
        out_ref = qwen4_rms_norm_gated_mx(
            y_in.astype(mx.bfloat16), z_in, nw, eps=1e-6, activation=act_name,
        )
        mx.eval(out_fast, out_ref)
        assert out_fast.dtype == mx.bfloat16
        diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert diff <= 0.032, f"GDN post BF16 mismatch ({act_name}): {diff}"

    # Integer eps=0 must emit valid float literal (0.0f) in MSL rather than invalid 0f
    post_zero = get_gdn_post_kernel(0, True)
    (out_zero,) = post_zero(
        inputs=[y_in.reshape(-1), z_in.reshape(-1), nw_f32],
        template=[("DV", DV), ("ACT", mx.bfloat16)],
        grid=(T_post * HV * DV, 1, 1),
        threadgroup=(DV, 1, 1),
        output_shapes=[(T_post * HV * DV,)],
        output_dtypes=[mx.bfloat16],
    )
    mx.eval(out_zero)
    assert not bool(mx.any(mx.isnan(out_zero.astype(mx.float32))).item())


def test_sparse_gather_sdpa_and_qsa_attention() -> None:
    rng = np.random.default_rng(5)

    with pytest.raises(ValueError):
        make_sparse_gather_sdpa_kernel(8, split_k=True, n_heads=8, kv_heads=2, head_dim=256)
    with pytest.raises(ValueError):
        make_sparse_gather_sdpa_kernel(2, split_k=False)

    gs = 16
    budget = 64
    start = 112
    cap = 160
    idx_heads = 4
    idx_dim = 32

    k_raw = mx.array(rng.standard_normal((1, 2, cap, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((1, 2, cap, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    groups = mx.array(rng.standard_normal((1, cap // gs, idx_dim)).astype(np.float32) * 0.5)

    for bits in (0, 8, 4):
        if bits == 0:
            k_parts = [k_raw]
            v_parts = [v_raw]
        else:
            k_parts = list(mx.quantize(k_raw, group_size=32, bits=bits))
            v_parts = list(mx.quantize(v_raw, group_size=32, bits=bits))

        # Test decode (n=1, split-K), MTP verify (n=4, split-K), and prefill (n=12, single-pass)
        for length in (1, 4, 12):
            q = mx.array(rng.standard_normal((1, 16, length, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
            iq = mx.array(rng.standard_normal((1, length, idx_heads, idx_dim)).astype(np.float32) * 0.5)

            out_fast = _qsa_attention(
                q, iq, groups, k_parts, v_parts, start=start, gs=gs, budget=budget, bits=bits,
            )
            # Trigger the generic gather + mx.fast.scaled_dot_product_attention fallback by using float32 q
            # on the exact same quantized KV buffers (so both paths read identical dequantised K/V values).
            out_ref = _qsa_attention(
                q.astype(mx.float32), iq, groups, k_parts, v_parts, start=start, gs=gs, budget=budget, bits=bits,
            )
            mx.eval(out_fast, out_ref)
            diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref)).item())
            assert out_fast.shape == (1, 16, length, 256)
            assert out_fast.dtype == mx.bfloat16
            assert diff <= 2e-2, f"QSA SDPA mismatch bits={bits} length={length}: {diff}"

    # Dense fallback branch (end <= budget)
    q_short = mx.array(rng.standard_normal((1, 16, 4, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    iq_short = mx.array(rng.standard_normal((1, 4, idx_heads, idx_dim)).astype(np.float32) * 0.5)
    out_dense_fast = _qsa_attention(
        q_short, iq_short, groups, [k_raw], [v_raw], start=16, gs=gs, budget=budget, bits=0,
    )
    out_dense_ref = _qsa_attention(
        q_short.astype(mx.float32), iq_short, groups, [k_raw], [v_raw], start=16, gs=gs, budget=budget, bits=0,
    )
    mx.eval(out_dense_fast, out_dense_ref)
    assert float(mx.max(mx.abs(out_dense_fast.astype(mx.float32) - out_dense_ref)).item()) <= 2e-2

    # n_groups > 2048 branch (argpartition selection path)
    gs_lg, cap_lg, start_lg, budget_lg = 4, 8240, 8200, 64
    k_lg = mx.array(rng.standard_normal((1, 2, cap_lg, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_lg = mx.array(rng.standard_normal((1, 2, cap_lg, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    groups_lg = mx.array(rng.standard_normal((1, cap_lg // gs_lg, idx_dim)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    k_lg_q = list(mx.quantize(k_lg, group_size=32, bits=8))
    v_lg_q = list(mx.quantize(v_lg, group_size=32, bits=8))
    q_lg = mx.array(rng.standard_normal((1, 16, 1, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    iq_lg = mx.array(rng.standard_normal((1, 1, idx_heads, idx_dim)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    out_lg_fast = _qsa_attention(
        q_lg, iq_lg, groups_lg, k_lg_q, v_lg_q, start=start_lg, gs=gs_lg, budget=budget_lg, bits=8,
    )
    out_lg_ref = _qsa_attention(
        q_lg.astype(mx.float32), iq_lg, groups_lg, k_lg_q, v_lg_q, start=start_lg, gs=gs_lg, budget=budget_lg, bits=8,
    )
    mx.eval(out_lg_fast, out_lg_ref)
    assert float(mx.max(mx.abs(out_lg_fast.astype(mx.float32) - out_lg_ref)).item()) <= 2e-2


def test_qsa_score_kernel_parity() -> None:
    rng = np.random.default_rng(15)
    H = 4
    gs = 4
    for dtype in (mx.bfloat16, mx.float32):
        for D in (32, 128):
            for n_groups in (1, 31, 32, 33, 65, 2050):
                n = 4 if n_groups <= 65 else 1
                start = max(0, (n_groups - 2) * gs)
                iq = mx.array(rng.standard_normal((n, H, D)).astype(np.float32) * 0.5, dtype=dtype)
                groups = mx.array(rng.standard_normal((n_groups, D)).astype(np.float32) * 0.5, dtype=dtype)
                n_blocks = (n_groups + 31) // 32
                complete = (mx.arange(start, start + n, dtype=mx.int32) // gs).astype(
                    mx.uint32 if dtype == mx.float32 else mx.int32
                )
                (scores,) = qsa_score_kernel(
                    inputs=[iq, groups, complete, _u32(n_groups)],
                    template=[("H", H), ("D", D)],
                    grid=(n_blocks * 256, n, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(n, n_groups)],
                    output_dtypes=[mx.float32],
                )
                # Compare against exact NumPy FP32 dot product (avoiding M6 NAX reduced-mantissa GEMM rounding)
                iq_np = np.asarray(iq.astype(mx.float32), dtype=np.float32)
                g_np = np.asarray(groups.astype(mx.float32), dtype=np.float32)
                comp_np = np.asarray(complete, dtype=np.int64)
                r_np = np.maximum(np.matmul(iq_np, g_np.T), 0.0).sum(axis=-2)
                g_idx = np.arange(n_groups)[None, :]
                r_np = np.where(g_idx < comp_np[:, None], r_np, -np.inf).astype(np.float32)
                mx.eval(scores)
                s_np = np.asarray(scores, dtype=np.float32)
                assert np.array_equal(np.isneginf(s_np), np.isneginf(r_np)), (
                    f"Causal mask mismatch dtype={dtype} D={D} n_groups={n_groups}"
                )
                finite = np.isfinite(r_np)
                if np.any(finite):
                    diff = float(np.max(np.abs(s_np[finite] - r_np[finite])))
                    assert diff < 1e-5, f"qsa_score_kernel diff={diff} dtype={dtype} D={D} n_groups={n_groups}"


def test_safetensors_streaming_io_and_cache_hygiene(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)

    # 1. Round-trip every supported dtype via atomic_save_mlx_streaming + reader + mx.load
    tensors: dict[str, mx.array] = {
        "t_bf16": mx.array(rng.standard_normal((3, 5)).astype(np.float32), dtype=mx.bfloat16),
        "t_f16": mx.array(rng.standard_normal((2, 4)).astype(np.float32), dtype=mx.float16),
        "t_f32": mx.array(rng.standard_normal((4, 3)).astype(np.float32), dtype=mx.float32),
        "t_u32": mx.array(rng.integers(0, 10_000, size=(2, 6), dtype=np.uint32)),
        "t_i32": mx.array(rng.integers(-5_000, 5_000, size=(3, 2), dtype=np.int32)),
        "t_u16": mx.array(rng.integers(0, 65_000, size=(3, 3), dtype=np.uint16)),
        "t_i16": mx.array(rng.integers(-30_000, 30_000, size=(2, 5), dtype=np.int16)),
        "t_u8": mx.array(rng.integers(0, 255, size=(7,), dtype=np.uint8)),
        "t_i8": mx.array(rng.integers(-127, 127, size=(5, 2), dtype=np.int8)),
        "t_u64": mx.array(rng.integers(0, 10**9, size=(2, 2), dtype=np.uint64)),
        "t_i64": mx.array(rng.integers(-10**9, 10**9, size=(2, 2), dtype=np.int64)),
        "t_empty_f32": mx.zeros((0, 4), dtype=mx.float32),
        "t_empty_bf16": mx.zeros((1, 0, 8), dtype=mx.bfloat16),
    }
    assert {arr.dtype for arr in tensors.values()} == set(ST_DTYPE_MAP.keys())
    for dt in ST_DTYPE_MAP:
        assert mx_dtype_from_str(str(dt)) == dt

    specs = [(name, tuple(arr.shape), arr.dtype, lambda a=arr: a) for name, arr in tensors.items()]
    st_path = tmp_path / "roundtrip.safetensors"
    n_bytes = atomic_save_mlx_streaming(st_path, specs)
    assert n_bytes == st_path.stat().st_size

    # Verify standard mx.load reads the streamed file identically
    loaded_all = mx.load(str(st_path))
    assert set(loaded_all.keys()) == set(tensors.keys())

    # Verify read tensors survive closing the mmap-backed handle BEFORE mx.eval
    fh, hdr, dbase = open_safetensors_header(st_path)
    deferred: dict[str, mx.array] = {}
    try:
        for name in tensors:
            deferred[name] = read_safetensors_tensor(fh, hdr, dbase, name)
    finally:
        fh.close()
    for name, orig in tensors.items():
        got = deferred[name]
        mx.eval(orig, got, loaded_all[name])
        assert got.dtype == orig.dtype and got.shape == orig.shape
        assert mx.array_equal(got, orig).item()
        assert mx.array_equal(loaded_all[name], orig).item()

    # Producer shape / dtype validation must fail cleanly and leave no .tmp files
    bad_dir = tmp_path / "bad_stream"
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="Streaming producer mismatch"):
        atomic_save_mlx_streaming(
            bad_dir / "bad_shape.safetensors",
            [("x", (2, 3), mx.float32, lambda: mx.zeros((3, 2), dtype=mx.float32))],
        )
    with pytest.raises(ValueError, match="Streaming producer mismatch"):
        atomic_save_mlx_streaming(
            bad_dir / "bad_dtype.safetensors",
            [("x", (2, 3), mx.float32, lambda: mx.zeros((2, 3), dtype=mx.float16))],
        )
    assert list(bad_dir.iterdir()) == []

    # 2. Disk cache hygiene: sweep, resolve_delta_chain, best_disk_prefix, prune, LRU
    cache_dir = tmp_path / "disk_cache"
    cache_dir.mkdir()

    def _write_entry(eid: str, *, tokens: list[int], parent_id: str | None, disk_key: str, used_at: float, size: int, version: int = 2) -> dict:
        tp = cache_dir / f"{eid}.safetensors"
        tp.write_bytes(struct.pack("<Q", 2) + b"{}" + b"\x00" * max(0, size - 10))
        meta = {
            "version": version,
            "id": eid,
            "disk_key": disk_key,
            "parent_id": parent_id,
            "tokens": tokens,
            "bytes": size,
            "used_at": used_at,
        }
        (cache_dir / f"{eid}.meta.json").write_text(json.dumps(meta))
        return meta

    _write_entry("qwen4_base", tokens=[1, 2, 3], parent_id=None, disk_key="k1", used_at=10.0, size=100)
    _write_entry("qwen4_d1", tokens=[1, 2, 3, 4], parent_id="qwen4_base", disk_key="k1", used_at=20.0, size=100)
    _write_entry("qwen4_d2", tokens=[1, 2, 3, 4, 5], parent_id="qwen4_d1", disk_key="k1", used_at=30.0, size=100)
    _write_entry("qwen4_other", tokens=[9, 8, 7], parent_id=None, disk_key="k1", used_at=5.0, size=100)
    _write_entry("qwen4_oldver", tokens=[1, 2], parent_id=None, disk_key="k1", used_at=1.0, size=50, version=1)

    # Plant stale temp, orphan meta, orphan safetensors, and corrupt meta + companion safetensors
    (cache_dir / ".qwen4_stale.tmp.safetensors").write_bytes(b"junk")
    (cache_dir / "qwen4_orphan_meta.meta.json").write_text(json.dumps({"version": 2, "id": "qwen4_orphan_meta"}))
    (cache_dir / "qwen4_orphan_st.safetensors").write_bytes(b"junk")
    (cache_dir / "qwen4_corrupt.meta.json").write_text("{not valid json")
    (cache_dir / "qwen4_corrupt.safetensors").write_bytes(b"junk")

    idx = sweep_disk_cache_index(cache_dir, prefix="qwen4_", format_version=2)
    assert set(idx.keys()) == {"qwen4_base", "qwen4_d1", "qwen4_d2", "qwen4_other"}
    assert not (cache_dir / ".qwen4_stale.tmp.safetensors").exists()
    assert not (cache_dir / "qwen4_orphan_meta.meta.json").exists()
    assert not (cache_dir / "qwen4_orphan_st.safetensors").exists()
    assert not (cache_dir / "qwen4_oldver.meta.json").exists()
    assert not (cache_dir / "qwen4_oldver.safetensors").exists()
    assert not (cache_dir / "qwen4_corrupt.meta.json").exists()
    assert not (cache_dir / "qwen4_corrupt.safetensors").exists()

    chain = resolve_delta_chain(idx, cache_dir, "qwen4_d2")
    assert chain is not None
    assert [m["id"] for m, _ in chain] == ["qwen4_base", "qwen4_d1", "qwen4_d2"]

    # Cycle detection
    idx_cyc = {
        "a": {"id": "a", "parent_id": "b"},
        "b": {"id": "b", "parent_id": "a"},
    }
    (cache_dir / "a.safetensors").write_bytes(b"x")
    (cache_dir / "b.safetensors").write_bytes(b"x")
    assert resolve_delta_chain(idx_cyc, cache_dir, "a") is None

    # best_disk_prefix strict vs non-strict
    assert best_disk_prefix(idx, cache_dir, [1, 2, 3, 4, 5], "k1", strict=True)["id"] == "qwen4_d1"
    assert best_disk_prefix(idx, cache_dir, [1, 2, 3, 4, 5], "k1", strict=False)["id"] == "qwen4_d2"
    assert best_disk_prefix(idx, cache_dir, [1, 2, 3, 4, 5], "other_key", strict=False) is None

    # Prune superseded chain when a fresh longer base snapshot arrives
    idx["qwen4_newbase"] = _write_entry(
        "qwen4_newbase", tokens=[1, 2, 3, 4, 5, 6], parent_id=None, disk_key="k1", used_at=40.0, size=100,
    )
    pruned = prune_superseded_chains(idx, cache_dir, "qwen4_newbase")
    assert pruned == 3
    assert set(idx.keys()) == {"qwen4_newbase", "qwen4_other"}

    # Leaf-first LRU eviction: attach a newer child to qwen4_other, ensure child is evicted before its parent
    idx["qwen4_other_child"] = _write_entry(
        "qwen4_other_child", tokens=[9, 8, 7, 6], parent_id="qwen4_other", disk_key="k1", used_at=15.0, size=100,
    )
    # Total is now 300 bytes; cap to 200 -> only leaves are qwen4_other_child (15.0) and qwen4_newbase (40.0),
    # so qwen4_other_child must be evicted first (never stranding qwen4_other_child by deleting qwen4_other).
    evicted = evict_disk_lru(idx, cache_dir, max_disk_bytes=200)
    assert evicted == 1
    assert "qwen4_other_child" not in idx
    assert "qwen4_other" in idx and "qwen4_newbase" in idx


@pytest.mark.parametrize("bits", [6, 8])
def test_batched_projection_preserves_four_row_rounding(bits):
    n, m = 2048, 1024
    x = mx.random.normal((1, 8, n), dtype=mx.bfloat16)
    w = mx.random.normal((m, n), dtype=mx.bfloat16)
    packed = mx.quantize(w, group_size=64, bits=bits)
    linear = RepackedQLinearMLX(*packed, bits, m, n)
    fused = RepackedQFusedMLX(*packed, bits, [256, m - 256], n)
    expected = mx.concatenate([linear(x[:, :4]), linear(x[:, 4:])], axis=1)
    untiled = linear(x)
    with pytest.raises(RuntimeError, match="cancel"):
        with tile_quantized_projections(4):
            assert mx.array_equal(linear(x), expected).item()
            assert mx.array_equal(mx.concatenate(fused(x[0]), axis=-1), expected[0]).item()
            raise RuntimeError("cancel")
    assert qmm_tile_rows.get() == 0
    assert mx.array_equal(linear(x), untiled).item()


def test_repack_linear_fused_and_nvfp4r() -> None:
    rng = np.random.default_rng(7)

    # 1. Orthogonality of rot_apply_vec (forward + transpose)
    x_rot = mx.array(rng.standard_normal((3, 512)).astype(np.float32))
    signs = mx.array(rng.choice([-1.0, 1.0], size=(512,)).astype(np.float32))
    rt = rot_apply_vec(rot_apply_vec(x_rot, signs, transpose=False), signs, transpose=True)
    mx.eval(x_rot, rt)
    assert float(mx.max(mx.abs(rt - x_rot)).item()) < 1e-4

    # 2. Eligibility checks for can_repack_linear_mlx
    assert can_repack_linear_mlx(SimpleNamespace(fmt="lm8", m=256, n=256, lora_A=None, lora_B=None)) is True
    assert can_repack_linear_mlx(SimpleNamespace(fmt="rtr4", m=256, n=256, lora_A=None, lora_B=None)) is True
    assert can_repack_linear_mlx(SimpleNamespace(fmt="fp16", m=256, n=256, lora_A=None, lora_B=None)) is False
    assert can_repack_linear_mlx(SimpleNamespace(fmt="lm8", m=128, n=256, lora_A=None, lora_B=None)) is False
    assert can_repack_linear_mlx(SimpleNamespace(fmt="lm8", m=256, n=288, lora_A=None, lora_B=None)) is False
    assert can_repack_linear_mlx(SimpleNamespace(fmt="lm8", m=256, n=256, lora_A=mx.zeros((4, 256)), lora_B=None)) is False

    # 3. Single & fused repacking parity via a synthetic stage-backed linear with s_in + row_scale
    def _make_fake_lin(m: int, n: int, seed: int):
        r = np.random.default_rng(seed)
        w_rot_f16 = mx.array(r.standard_normal((m, n)).astype(np.float32) * 0.2, dtype=mx.float16)
        s_in = mx.array(r.choice([-1.0, 1.0], size=(n,)).astype(np.float32))
        row_scale = mx.array(r.uniform(0.5, 1.5, size=(m,)).astype(np.float32))
        stage = SimpleNamespace(dequant_f16=lambda w=w_rot_f16: w)
        return SimpleNamespace(
            fmt="lm8",
            m=m,
            n=n,
            lora_A=None,
            lora_B=None,
            _stage=stage,
            s_in=s_in,
            s_out=None,
            row_scale=row_scale,
        )

    lin1 = _make_fake_lin(256, 256, seed=11)
    lin2 = _make_fake_lin(320, 256, seed=12)
    w1_ref = decode_packed_linear_bf16(lin1)
    w2_ref = decode_packed_linear_bf16(lin2)
    x = mx.array(rng.standard_normal((4, 256)).astype(np.float32) * 0.5, dtype=mx.bfloat16)

    def _rel_rmse(a: mx.array, b: mx.array) -> float:
        af, bf = a.astype(mx.float32), b.astype(mx.float32)
        return float(mx.sqrt(mx.mean((af - bf) ** 2)).item() / mx.sqrt(mx.mean(bf**2)).item())

    rep1 = maybe_repack_linear_mlx(lin1, bits=8)
    assert isinstance(rep1, RepackedQLinearMLX) and rep1.bits == 8
    y1 = rep1(x)
    y1_ref = (x.astype(mx.float32) @ w1_ref.astype(mx.float32).T).astype(mx.bfloat16)
    mx.eval(y1, y1_ref)
    assert _rel_rmse(y1, y1_ref) < 1e-2
    assert float(mx.max(mx.abs(y1.astype(mx.float32) - y1_ref.astype(mx.float32))).item()) < 0.08

    # Extra-row concat path in repack_packed_linear_to_mlx_q8
    extra = mx.array(rng.standard_normal((16, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    wq_e, sc_e, bi_e = repack_packed_linear_to_mlx_q8(lin1, extra_rows_bf16=extra, bits=8)
    y_e = mx.quantized_matmul(x, wq_e, sc_e, bi_e, transpose=True, group_size=64, bits=8)
    y_e_ref = x.astype(mx.float32) @ mx.concatenate([w1_ref, extra], axis=0).astype(mx.float32).T
    mx.eval(y_e, y_e_ref)
    assert y_e.shape == (4, 272)
    assert _rel_rmse(y_e, y_e_ref) < 1e-2
    assert float(mx.max(mx.abs(y_e.astype(mx.float32) - y_e_ref)).item()) < 0.08

    fused = maybe_repack_fused_mlx([lin1, lin2], bits=8)
    assert isinstance(fused, RepackedQFusedMLX) and fused.splits == [256, 320]
    fy1, fy2 = fused(x)
    y2_ref = (x.astype(mx.float32) @ w2_ref.astype(mx.float32).T).astype(mx.bfloat16)
    mx.eval(fy1, fy2, y2_ref)
    assert _rel_rmse(fy1, y1_ref) < 1e-2 and _rel_rmse(fy2, y2_ref) < 1e-2
    assert float(mx.max(mx.abs(fy1.astype(mx.float32) - y1_ref.astype(mx.float32))).item()) < 0.08
    assert float(mx.max(mx.abs(fy2.astype(mx.float32) - y2_ref.astype(mx.float32))).item()) < 0.08

    # 4. Non-_stage decode_packed_linear_bf16 paths: lm8, lm6, rtr4 (on-demand DenseStage), fp16, s_out
    m_d, n_d = 64, 256
    s_in_d = mx.array(rng.choice([-1.0, 1.0], size=(n_d,)).astype(np.float32))
    s_out_d = mx.array(rng.choice([-1.0, 1.0], size=(m_d,)).astype(np.float32))
    rscale_d = mx.array(rng.uniform(0.5, 1.5, size=(m_d,)).astype(np.float32))
    # 4a. fp16 with s_in + s_out + row_scale
    w_fp16 = mx.array(rng.standard_normal((m_d, n_d)).astype(np.float32) * 0.2, dtype=mx.float16)
    lin_fp16 = SimpleNamespace(
        fmt="fp16", m=m_d, n=n_d, _stage=None, codes=w_fp16,
        s_in=s_in_d, s_out=s_out_d, row_scale=rscale_d,
    )
    dec_fp16 = decode_packed_linear_bf16(lin_fp16)
    ref_fp16 = rot_apply_vec(
        rot_apply_vec(w_fp16.astype(mx.float32).T, s_out_d, transpose=True).T,
        s_in_d, transpose=True,
    ) * rscale_d[:, None]
    mx.eval(dec_fp16, ref_fp16)
    assert float(mx.max(mx.abs(dec_fp16.astype(mx.float32) - ref_fp16)).item()) < 0.05

    # 4b. lm8 & lm6 direct L.lm_dequant path (no _stage)
    for bits_lm, fmt_lm in ((8, "lm8"), (6, "lm6")):
        n_levels = 1 << bits_lm
        lut_lm = mx.array(np.linspace(-1.0, 1.0, n_levels, dtype=np.float32))
        idx_lm = rng.integers(0, n_levels, size=(m_d, n_d), dtype=np.uint32)
        if bits_lm == 8:
            codes_lm = mx.array(idx_lm.astype(np.uint8))
        else:
            # Pack 4 6-bit codes into 3 bytes
            flat = idx_lm.reshape(m_d, -1, 4)
            v24 = flat[..., 0] | (flat[..., 1] << 6) | (flat[..., 2] << 12) | (flat[..., 3] << 18)
            packed = np.stack([v24 & 0xFF, (v24 >> 8) & 0xFF, (v24 >> 16) & 0xFF], axis=-1).astype(np.uint8)
            codes_lm = mx.array(packed.reshape(m_d, -1))
        scales_lm = mx.array(rng.uniform(0.1, 0.5, size=(m_d,)).astype(np.float32), dtype=mx.float16)
        lin_lm = SimpleNamespace(
            fmt=fmt_lm, m=m_d, n=n_d, _stage=None, codes=codes_lm, scales=scales_lm,
            lut=lut_lm, s_in=s_in_d, s_out=s_out_d, row_scale=rscale_d,
        )
        dec_lm = decode_packed_linear_bf16(lin_lm)
        w_lm_raw = lut_lm[mx.array(idx_lm)] * scales_lm.astype(mx.float32)[:, None]
        ref_lm = rot_apply_vec(
            rot_apply_vec(w_lm_raw.T, s_out_d, transpose=True).T,
            s_in_d, transpose=True,
        ) * rscale_d[:, None]
        mx.eval(dec_lm, ref_lm)
        assert float(mx.max(mx.abs(dec_lm.astype(mx.float32) - ref_lm)).item()) < 0.03

    # 4c. rtr4 on-demand temporary DenseStage path (_stage=None, _stage_item + _fast_luts)
    rtr4_lut = mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.25, dtype=mx.float16)
    fast_luts_rtr = build_fast_luts({"rtr4": rtr4_lut})
    rtr4_codes = mx.array(rng.integers(0, 256, size=(m_d, n_d // 2), dtype=np.uint8))
    rtr4_scales = mx.array(rng.uniform(0.1, 0.4, size=(m_d,)).astype(np.float32), dtype=mx.float16)
    rtr4_item = _dense_stage_item("rtr4", m_d, {"codes": rtr4_codes, "scales": rtr4_scales}, {"rtr4": rtr4_lut})
    lin_rtr = SimpleNamespace(
        fmt="rtr4", m=m_d, n=n_d, _stage=None, _stage_item=rtr4_item, _fast_luts=fast_luts_rtr,
        codes=rtr4_codes, scales=rtr4_scales, lut=None, luts={"rtr4": rtr4_lut},
        s_in=s_in_d, s_out=None, row_scale=rscale_d,
    )
    dec_rtr = decode_packed_linear_bf16(lin_rtr)
    ref_rtr_raw = DenseStage([rtr4_item], n_d, fast_luts_rtr).dequant_f16().astype(mx.float32)
    ref_rtr = (rot_apply_vec(ref_rtr_raw, s_in_d, transpose=True) * rscale_d[:, None]).astype(mx.bfloat16)
    mx.eval(dec_rtr, ref_rtr)
    assert mx.array_equal(dec_rtr, ref_rtr).item()

    # 5. repack_nvfp4r_to_mlx_q4 parity against explicit nvfp4r decode
    m_nv, n_nv = 256, 256
    codes = mx.array(rng.integers(0, 256, size=(m_nv, n_nv // 2), dtype=np.uint8))
    # Avoid NaN E4M3 code 0x7f / 0xff by picking finite positive scale indices
    bscales = mx.array(rng.integers(24, 72, size=(m_nv, n_nv // 16), dtype=np.uint8))
    outer = mx.array(0.25, dtype=mx.float32)
    s_blk = mx.array(rng.choice([-1.0, 1.0], size=(16,)).astype(np.float32))
    nv_lin = SimpleNamespace(m=m_nv, n=n_nv, codes=codes, block_scales=bscales, outer=outer, s_blk=s_blk)

    wq4, sc4, bi4 = repack_nvfp4r_to_mlx_q4(nv_lin)
    w_q4_deq = mx.dequantize(wq4, sc4, bi4, group_size=64, bits=4).astype(mx.float32)
    e2m1, e4m3, H16 = nvfp4_luts_mx()
    c_u32 = codes.astype(mx.uint32)
    vals = mx.stack([e2m1[c_u32 & 0xF], e2m1[c_u32 >> 4]], axis=-1).reshape(m_nv, n_nv // 16, 16)
    w_ref_nv = (((vals * e4m3[bscales.astype(mx.uint32)][..., None]) * outer) @ H16 * s_blk[None, None, :]).reshape(m_nv, n_nv)
    mx.eval(w_q4_deq, w_ref_nv)
    # 4-bit requantisation over group_size=64 has bounded relative RMSE (~10%)
    rel_rmse = float(mx.sqrt(mx.mean((w_q4_deq - w_ref_nv) ** 2)).item() / mx.sqrt(mx.mean(w_ref_nv**2)).item())
    assert rel_rmse < 0.12, f"nvfp4r->Q4 repack relative RMSE too high: {rel_rmse}"


def test_speculative_sampling_and_sparse_verification() -> None:
    rng = np.random.default_rng(4)
    V = 248320
    for top_k, top_p, temp in [(20, 0.95, 1.0), (20, 1.0, 0.7), (1, 0.95, 1.0), (50, 0.8, 0.6)]:
        logits = mx.array(rng.standard_normal((4, V)).astype(np.float32) * 3.0)
        dense = sampling_probs(logits, temp, top_p, top_k)
        ti, tp = sparse_topk_probs(logits, temp, top_p, top_k)
        recon = mx.put_along_axis(mx.zeros_like(logits), ti, tp, axis=-1)
        mx.eval(dense, recon)
        diff = float(mx.max(mx.abs(dense - recon)).item())
        assert diff < 1e-6, f"Sparse prob mismatch ({top_k},{top_p},{temp}): {diff}"

    V_sm = 256
    q_logits = mx.array(rng.standard_normal((3, V_sm)).astype(np.float32) * 2.0)
    p_logits = mx.array(rng.standard_normal((4, V_sm)).astype(np.float32) * 2.0)
    qi, qp = sparse_topk_probs(q_logits, 1.0, 0.95, 20)
    pi, pp = sparse_topk_probs(p_logits, 1.0, 0.95, 20)
    q_dense = sampling_probs(q_logits, 1.0, 0.95, 20)
    p_dense = sampling_probs(p_logits, 1.0, 0.95, 20)

    # Identical p == q must accept all 3 draft tokens
    props_from_q = mx.array([int(qi[j, 0].item()) for j in range(3)], dtype=mx.int32)
    pi_same = mx.concatenate([qi, pi[3:4]], axis=0)
    pp_same = mx.concatenate([qp, pp[3:4]], axis=0)
    acc, n_match = verify_sampled_sparse(props_from_q, qi, qp, pi_same, pp_same, key=mx.random.key(42))
    assert n_match == 3 and len(acc) == 4 and acc[:3] == props_from_q.tolist()

    # Exact n_match and accepted-prefix parity vs dense verify_sampled across 25 seeds
    for seed in range(25):
        k_key = mx.random.key(seed)
        acc_d, nm_d = verify_sampled(props_from_q, q_dense, p_dense, key=k_key)
        acc_s, nm_s = verify_sampled_sparse(props_from_q, qi, qp, pi, pp, key=k_key)
        assert nm_d == nm_s, f"seed={seed}: n_match mismatch dense={nm_d} vs sparse={nm_s}"
        assert acc_d[:nm_d] == acc_s[:nm_s], f"seed={seed}: accepted prefix mismatch"
        assert len(acc_s) == nm_s + 1

    # Edge case k=0
    acc0, nm0 = verify_sampled_sparse(
        mx.zeros((0,), dtype=mx.int32), qi[:0], qp[:0], pi[:1], pp[:1], key=mx.random.key(7),
    )
    assert nm0 == 0 and len(acc0) == 1

    # Edge cases: top_k >= V and top_k == 0 must match sampling_probs without crashing
    V_edge = 32
    logits_edge = mx.array(rng.standard_normal((3, V_edge)).astype(np.float32) * 2.0)
    for top_k in (0, V_edge, V_edge + 17):
        dense_e = sampling_probs(logits_edge, 0.9, 0.85, top_k)
        ti_e, tp_e = sparse_topk_probs(logits_edge, 0.9, 0.85, top_k)
        assert ti_e.shape == (3, V_edge)
        recon_e = mx.put_along_axis(mx.zeros_like(logits_edge), ti_e, tp_e, axis=-1)
        mx.eval(dense_e, recon_e)
        assert float(mx.max(mx.abs(dense_e - recon_e)).item()) < 1e-6

    # Disjoint supports between q and p in verify_sampled_sparse:
    # must always reject at position 0 (p(draft) == 0) and resample strictly inside p's support [8..11].
    q_disj = mx.full((2, V_edge), -30.0, dtype=mx.float32)
    p_disj = mx.full((3, V_edge), -30.0, dtype=mx.float32)
    q_disj[:, :4] = mx.array([[3.0, 2.0, 1.0, 0.5], [2.5, 1.5, 0.5, 0.2]])
    p_disj[:, 8:12] = mx.array([[3.0, 2.0, 1.0, 0.5], [2.0, 1.0, 0.5, 0.1], [1.5, 1.0, 0.5, 0.2]])
    qi_d, qp_d = sparse_topk_probs(q_disj, 1.0, 1.0, 4)
    pi_d, pp_d = sparse_topk_probs(p_disj, 1.0, 1.0, 4)
    q_disj_dense = sampling_probs(q_disj, 1.0, 1.0, 4)
    p_disj_dense = sampling_probs(p_disj, 1.0, 1.0, 4)
    props_disj = mx.array([0, 1], dtype=mx.int32)
    drawn_tokens = set()
    for seed in range(25):
        k_key = mx.random.key(100 + seed)
        acc_dd, nm_dd = verify_sampled(props_disj, q_disj_dense, p_disj_dense, key=k_key)
        acc_ds, nm_ds = verify_sampled_sparse(props_disj, qi_d, qp_d, pi_d, pp_d, key=k_key)
        assert nm_ds == 0 and nm_dd == 0
        assert len(acc_ds) == 1 and 8 <= acc_ds[0] < 12
        assert len(acc_dd) == 1 and 8 <= acc_dd[0] < 12
        drawn_tokens.add(acc_ds[0])
    assert drawn_tokens.issubset({8, 9, 10, 11}) and 8 in drawn_tokens

    # sample_next_mx greedy, sparse top-k, and full-vocab paths
    row_logits = mx.array(rng.standard_normal((V_sm,)).astype(np.float32) * 2.0)
    expected_argmax = int(mx.argmax(row_logits).item())
    assert sample_next_mx(row_logits, temp=0.0) == expected_argmax
    t_sparse = sample_next_mx(row_logits, temp=0.8, top_p=0.95, top_k=20, key=mx.random.key(1))
    t_dense = sample_next_mx(row_logits, temp=0.8, top_p=0.95, top_k=0, key=mx.random.key(1))
    assert 0 <= t_sparse < V_sm and 0 <= t_dense < V_sm


def test_verify_sampled_subset_exact_parity_and_distribution() -> None:
    rng = np.random.default_rng(77)
    vocab = 64
    sub_v = 16
    draft_vids = mx.array(rng.choice(vocab, size=sub_v, replace=False).astype(np.int32))
    k = 3
    q_sub_logits = mx.array(rng.standard_normal((k, sub_v)).astype(np.float32) * 1.5)
    p_logits = mx.array(rng.standard_normal((k + 1, vocab)).astype(np.float32) * 1.5)

    q_sub = sampling_probs(q_sub_logits, temp=0.9, top_p=0.95, top_k=0)
    p_dense = sampling_probs(p_logits, temp=0.9, top_p=0.95, top_k=0)
    # Build exact full-vocab zero-padded q matching q(x) = 0 outside draft_vids.
    q_full_rows = [
        mx.put_along_axis(mx.zeros((vocab,), dtype=mx.float32), draft_vids, q_sub[j], axis=-1)
        for j in range(k)
    ]
    q_full = mx.stack(q_full_rows, axis=0)
    local_idx = mx.array([0, 3, 7], dtype=mx.int32)
    proposals = draft_vids[local_idx]
    q_at_prop = q_sub[mx.arange(k), local_idx]

    # Bit-exact parity with full verify_sampled across 40 seeds (identical key -> identical result).
    for seed in range(40):
        k_key = mx.random.key(300 + seed)
        acc_ref, nm_ref = verify_sampled(proposals, q_full, p_dense, key=k_key)
        acc_sub, nm_sub = verify_sampled_subset(proposals, q_at_prop, q_sub, draft_vids, p_dense, key=k_key)
        assert nm_sub == nm_ref and acc_sub == acc_ref

    # Exact marginal distribution identity for k=1 including tokens strictly outside draft_vids:
    # P(emitted[0] == x) == p(x) for every x in [0, vocab).
    p1 = mx.array([[0.30, 0.25, 0.10, 0.05, 0.20, 0.10], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]], dtype=mx.float32)
    d_vids_s = mx.array([0, 1, 2], dtype=mx.int32)  # tokens 3, 4, 5 are strictly outside draft subset
    q_sub_s = mx.array([[0.50, 0.20, 0.30]], dtype=mx.float32)
    # Analytical check of rejection-sampling identity:
    p_np = np.asarray(p1[0], dtype=np.float64)
    q_np = np.zeros(6, dtype=np.float64)
    q_np[np.asarray(d_vids_s)] = np.asarray(q_sub_s[0], dtype=np.float64)
    exact_marginal = np.minimum(p_np, q_np) + np.maximum(p_np - q_np, 0.0)
    np.testing.assert_allclose(exact_marginal, p_np, atol=1e-12)

    # Empirical check over 2,000 draws confirming out-of-subset tokens (4, 5) match target p(x).
    counts = np.zeros(6, dtype=np.int64)
    q_cdf = np.cumsum(np.asarray(q_sub_s[0], dtype=np.float64))
    for i in range(2000):
        loc = int(np.searchsorted(q_cdf, rng.random(), side="right"))
        loc = min(loc, 2)
        prop = d_vids_s[loc : loc + 1]
        qp = q_sub_s[0, loc : loc + 1]
        acc, _ = verify_sampled_subset(prop, qp, q_sub_s, d_vids_s, p1, key=mx.random.key(5000 + i))
        counts[acc[0]] += 1
    emp = counts / counts.sum()
    np.testing.assert_allclose(emp, p_np, atol=0.035)


def test_adaptive_draft_depth_hysteresis_and_regime_shift() -> None:
    # 1. Low acceptance steps down from 3 -> 2 -> 1 when shallower depths are faster.
    ctrl = AdaptiveDraftDepth(initial=3, min_depth=1, max_depth=4, hold_steps=4, reprobe_interval=16)
    lat = {1: 0.040, 2: 0.055, 3: 0.085, 4: 0.120}
    for _ in range(20):
        d = ctrl.depth
        # Very low acceptance: ~0 matches -> emitted=1.
        ctrl.record(d, 0, 1, lat[d])
    assert ctrl.depth == 1

    # 2. Regime shift to high acceptance (all proposals accepted) climbs smoothly 1 -> 2 -> 3 -> 4.
    lat_fast = {1: 0.040, 2: 0.045, 3: 0.050, 4: 0.055}
    for _ in range(40):
        d = ctrl.depth
        ctrl.record(d, d, d + 1, lat_fast[d])
    assert ctrl.depth == 4

    # 3. Hysteresis prevents sticking at depth 4 when a 5-row verification cliff slows depth 4 down.
    ctrl_cliff = AdaptiveDraftDepth(initial=3, min_depth=1, max_depth=4, hold_steps=4, reprobe_interval=24)
    lat_cliff = {3: 0.050, 4: 0.095}
    depths_seen = []
    for _ in range(20):
        d = ctrl_cliff.depth
        depths_seen.append(d)
        ctrl_cliff.record(d, d, d + 1, lat_cliff[d])
    assert 4 in depths_seen  # probed once
    assert ctrl_cliff.depth == 3  # reverted and held at 3 without thrashing
    assert depths_seen[-8:] == [3] * 8

    # 4. Moderate acceptance at preferred depth 3 stays locked at 3 with zero wasted probes.
    ctrl_mid = AdaptiveDraftDepth(initial=3, min_depth=1, max_depth=4, hold_steps=4)
    for _ in range(30):
        assert ctrl_mid.record(ctrl_mid.depth, 2, 3, 0.050) == 3


def test_verify_deterministic_lossless_distribution_and_edge_cases() -> None:
    """Prove sampled PromptLookup matches exact target sampling (TV distance & chi-square)."""
    rng = np.random.default_rng(2026)
    vocab = 32
    k = 3
    logits = mx.array(rng.standard_normal((k + 1, vocab)).astype(np.float32) * 1.4)
    p_dense = sampling_probs(logits, temp=1.0, top_p=0.95, top_k=12)
    pi, pp = sparse_topk_probs(logits, temp=1.0, top_p=0.95, top_k=12)
    mx.eval(p_dense, pi, pp)

    # 1. Bit-exact parity between verify_deterministic and verify_sampled with one-hot q across 40 seeds.
    props_list = [int(pi[0, 0].item()), int(pi[1, 1].item()), int(pi[2, 2].item())]
    proposals = mx.array(props_list, dtype=mx.int32)
    q_onehot = mx.stack(
        [mx.put_along_axis(mx.zeros((vocab,), dtype=mx.float32), mx.array([tok], dtype=mx.int32), mx.array([1.0]), axis=-1)
         for tok in props_list],
        axis=0,
    )
    for seed in range(40):
        k_key = mx.random.key(900 + seed)
        acc_ref, nm_ref = verify_sampled(proposals, q_onehot, p_dense, key=k_key)
        acc_det, nm_det = verify_deterministic(proposals, p_dense, key=k_key)
        assert nm_det == nm_ref and acc_det == acc_ref

    # 2. Statistical distribution proof (TV distance + chi-square) for BOTH dense & sparse deterministic verify.
    # Use a 10-token support so every cell has large expected count across N=20,000 draws.
    v_stat = 10
    p0_logits = mx.array([[2.2, 1.8, 1.3, 0.9, 0.5, 0.2, -0.1, -0.4, -0.8, -1.2],
                          [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8]], dtype=mx.float32)
    p_stat = sampling_probs(p0_logits, temp=1.0, top_p=0.95, top_k=8)
    pi_stat, pp_stat = sparse_topk_probs(p0_logits, temp=1.0, top_p=0.95, top_k=8)
    mx.eval(p_stat, pi_stat, pp_stat)
    p_true = np.asarray(p_stat[0], dtype=np.float64)
    p_true /= p_true.sum()
    active = np.flatnonzero(p_true > 0)
    # Test both an in-support proposal (token 1, ~23% prob) and a high-prob proposal (token 0).
    n_draws = 16000
    for prop_tok in (0, 1):
        prop_mx = mx.array([prop_tok], dtype=mx.int32)
        cnt_dense = np.zeros(v_stat, dtype=np.int64)
        cnt_sparse = np.zeros(v_stat, dtype=np.int64)
        for i in range(n_draws):
            k_key = mx.random.key(100000 * (prop_tok + 1) + i)
            ad, _ = verify_deterministic(prop_mx, p_stat, key=k_key)
            as_, _ = verify_deterministic_sparse(prop_mx, pi_stat, pp_stat, key=k_key)
            cnt_dense[ad[0]] += 1
            cnt_sparse[as_[0]] += 1
        for name, cnt in (("dense", cnt_dense), ("sparse", cnt_sparse)):
            # Zero-probability tokens must never be sampled.
            assert cnt[p_true == 0].sum() == 0, f"{name} sampled zero-prob token"
            emp = cnt / cnt.sum()
            tv = 0.5 * float(np.abs(emp - p_true).sum())
            expected = p_true[active] * n_draws
            chi2 = float(np.sum((cnt[active] - expected) ** 2 / expected))
            df = len(active) - 1
            # For df<=7, chi2 < 35 corresponds to p > 1e-5; TV < 0.018 is well inside sampling noise.
            assert tv < 0.018, f"{name} prop={prop_tok} TV={tv:.4f}"
            assert chi2 < max(35.0, df * 5.0), f"{name} prop={prop_tok} chi2={chi2:.2f} (df={df})"

    # 3. Edge cases: P(d)==1.0, P(d)==1.0-1e-7 (sole support), P(d)==0.0 (out of support), and k==0.
    p_one = mx.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=mx.float32)
    pi_one = mx.array([[0, 1], [1, 0]], dtype=mx.int32)
    pp_one = mx.array([[1.0, 0.0], [1.0, 0.0]], dtype=mx.float32)
    for seed in range(20):
        k_key = mx.random.key(seed)
        ad, nmd = verify_deterministic(mx.array([0], dtype=mx.int32), p_one, key=k_key)
        as_, nms = verify_deterministic_sparse(mx.array([0], dtype=mx.int32), pi_one, pp_one, key=k_key)
        assert nmd == 1 and ad == [0, 1]
        assert nms == 1 and as_ == [0, 1]

    # Near-1.0 sole-support FP32 rounding case must not crash or emit out-of-support tokens.
    p_near = mx.array([[1.0 - 1e-7, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=mx.float32)
    pp_near = mx.array([[1.0 - 1e-7, 0.0], [1.0, 0.0]], dtype=mx.float32)
    for seed in range(20):
        k_key = mx.random.key(500 + seed)
        ad, _ = verify_deterministic(mx.array([0], dtype=mx.int32), p_near, key=k_key)
        as_, nms = verify_deterministic_sparse(mx.array([0], dtype=mx.int32), pi_one, pp_near, key=k_key)
        assert ad[0] == 0 and nms == 1 and as_ == [0, 1]

    # Out-of-support proposal (P(d) == 0.0) always rejects at 0 and draws inside support.
    for seed in range(20):
        k_key = mx.random.key(800 + seed)
        ad, nmd = verify_deterministic(mx.array([3], dtype=mx.int32), p_one, key=k_key)
        as_, nms = verify_deterministic_sparse(mx.array([3], dtype=mx.int32), pi_one, pp_one, key=k_key)
        assert nmd == 0 and ad == [0]
        assert nms == 0 and as_ == [0]

    # k == 0 edge case.
    ad0, nmd0 = verify_deterministic(mx.zeros((0,), dtype=mx.int32), p_one[:1], key=mx.random.key(1))
    as0, nms0 = verify_deterministic_sparse(mx.zeros((0,), dtype=mx.int32), pi_one[:1], pp_one[:1], key=mx.random.key(1))
    assert nmd0 == 0 and ad0 == [0] and nms0 == 0 and as0 == [0]


def test_draft_confidence_policy_and_short_match_gate() -> None:
    policy = DraftConfidencePolicy(
        base_steps=3,
        max_steps=6,
        extend_cum_threshold=0.72,
        extend_high_threshold=0.85,
        extend_step_threshold=0.75,
        extend_extra_low=2,
        extend_extra_high=3,
        early_exit_step_threshold=0.25,
        early_exit_cum_threshold=0.20,
    )
    # Chained Stage-2 decisions.
    assert policy.extra_steps_for_chained(0.50, 3, 20) == 0
    assert policy.extra_steps_for_chained(0.72, 3, 20) == 0
    assert policy.extra_steps_for_chained(0.78, 3, 20) == 2
    assert policy.extra_steps_for_chained(0.90, 3, 20) == 3
    assert policy.extra_steps_for_chained(0.90, 3, 4) == 1  # respects remaining cap
    assert policy.extra_steps_for_chained(0.90, 2, 20) == 0  # base incomplete

    # Per-step sync decisions: early exit at K=1/2, continue at moderate, extend at high up to K=6.
    assert policy.should_continue_step(1, 0.20, 0.20, 20) is False
    assert policy.should_continue_step(1, 0.60, 0.60, 20) is True
    assert policy.should_continue_step(2, 0.30, 0.18, 20) is False
    assert policy.should_continue_step(2, 0.50, 0.35, 20) is True
    assert policy.should_continue_step(3, 0.60, 0.40, 20) is False
    assert policy.should_continue_step(3, 0.90, 0.80, 20) is True
    assert policy.should_continue_step(5, 0.92, 0.75, 20) is True
    assert policy.should_continue_step(6, 0.99, 0.90, 20) is False
    assert policy.should_continue_step(4, 0.95, 0.85, 4) is False

    # greedy_top1_and_prob exact parity against softmax.
    lg = mx.array([0.5, 3.0, 2.2, 1.5, -1.0, -2.0], dtype=mx.float32)
    idx, prob = greedy_top1_and_prob(lg)
    sm = mx.softmax(lg)
    mx.eval(idx, prob, sm)
    assert int(idx.item()) == 1
    assert abs(float(prob.item()) - float(sm[1].item())) < 1e-6

    # short_match_gate: top-1 always passes; rank 2/3 pass iff prob >= threshold; rank >= 4 fails.
    assert bool(short_match_gate(lg, 1, prob_threshold=0.99).item()) is True
    assert bool(short_match_gate(lg, 2, prob_threshold=0.20).item()) is True
    assert bool(short_match_gate(lg, 2, prob_threshold=0.50).item()) is False
    assert bool(short_match_gate(lg, 3, prob_threshold=0.10).item()) is True
    assert bool(short_match_gate(lg, 4, prob_threshold=0.001).item()) is False


def test_lm_head_repack_draft_cfg_and_drafter_cache_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    # 1. PackedQwen4LMHeadMLX with LAMQ_QWEN4_REPACK_HEAD=8 must initialise _draft_cfg cleanly
    V, D = 128, 256
    head_dir = tmp_path / "head_pack"
    head_dir.mkdir()
    lut_lm8 = mx.array(np.linspace(-1.0, 1.0, 256, dtype=np.float32))
    luts = {"lm8": lut_lm8}
    fast_luts = build_fast_luts({})
    perm = rng.permutation(V).astype(np.int32)
    b0_rows = perm[:16]
    b1_rows = perm[16:]
    head_meta = {
        "shape": [V, D],
        "buckets": [
            {"bucket": 0, "fmt": "fp16", "rows": 16},
            {"bucket": 1, "fmt": "lm8", "rows": V - 16},
        ],
    }
    (head_dir / "head_meta.json").write_text(json.dumps(head_meta))
    mx.save_safetensors(
        str(head_dir / "head_packed.safetensors"),
        {
            "b0.rows": mx.array(b0_rows, dtype=mx.int32),
            "b0.dense": mx.array(rng.standard_normal((16, D)).astype(np.float32) * 0.2, dtype=mx.float16),
            "b1.rows": mx.array(b1_rows, dtype=mx.int32),
            "b1.codes": mx.array(rng.integers(0, 256, size=(V - 16, D), dtype=np.uint8)),
            "b1.scales": mx.array(rng.uniform(0.1, 0.3, size=(V - 16,)).astype(np.float32), dtype=mx.float16),
            "b1.s_in": mx.array(rng.choice([-1.0, 1.0], size=(D,)).astype(np.float32)),
        },
    )
    monkeypatch.setenv("LAMQ_QWEN4_REPACK_HEAD", "0")
    head_orig = PackedQwen4LMHeadMLX(head_dir, luts, fast_luts)
    monkeypatch.setenv("LAMQ_QWEN4_REPACK_HEAD", "8")
    head_repack = PackedQwen4LMHeadMLX(head_dir, luts, fast_luts)
    assert head_repack._draft_cfg is None
    assert head_repack.can_draft_vocab is False
    x_h = mx.array(rng.standard_normal((1, 2, D)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    y_orig = head_orig(x_h)
    y_rep = head_repack(x_h)
    mx.eval(y_orig, y_rep)
    assert y_rep.shape == (1, 2, V)
    rel = float(mx.sqrt(mx.mean((y_orig - y_rep) ** 2)).item() / mx.sqrt(mx.mean(y_orig**2)).item())
    assert rel < 0.02, f"Repacked lm_head relative RMSE too high: {rel}"

    # 2. Qwen4DrafterCacheMLX.clear() + Eagle-3 d_seen==0 disk round-trip + corrupt restore fallback
    cfg = Qwen4Config(
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        hidden_size=256,
        hc_count=4,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_compress_ratio=4,
        indexer_budget=64,
        vocab_size=256,
        ple_layer_ids=(),
    )
    cache = Qwen4CacheMLX(cfg, max_seq=32, kv_mode="bf16")
    cache.seen_tokens = 4
    k_t = mx.array(rng.standard_normal((1, 2, 4, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_t = mx.array(rng.standard_normal((1, 2, 4, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    cache.append_kv(1, 0, k_t, v_t)
    cache.qsa_k_cmp[1] = mx.zeros((1, cache.cap // 4, 32), dtype=mx.bfloat16)
    cache.qsa_k_raw[1] = mx.zeros((1, cache.raw_ring, 32), dtype=mx.bfloat16)
    cache.gdn_conv[0] = mx.zeros((1, 3, 256), dtype=mx.float32)
    cache.gdn_rec[0] = mx.zeros((1, 4, 32, 32), dtype=mx.float32)
    cache.materialize()

    d_kv = Qwen4DrafterCacheMLX(n_layers=2, n_kv_heads=2, head_dim=32, max_seq=32)
    d_kv.seen = 3
    d_kv.last_hidden = mx.ones((1, 1, 256), dtype=mx.bfloat16)
    d_kv.clear()
    assert d_kv.seen == 0 and d_kv.last_hidden is None
    assert len(d_kv.k) == 2 and d_kv.k[0].shape == (1, 2, 32, 32)

    # Save with Eagle-3 d_seen == 0 and restore into fresh caches
    pc_dir = tmp_path / "pc_eagle0"
    pc = Qwen4PromptCache(max_entries=0, min_tokens=2, cache_dir=pc_dir)
    pc.store_from_caches([10, 11, 12, 13], cache, d_kv, model_key="m", disk_key="dk")
    cache2 = Qwen4CacheMLX(cfg, max_seq=32, kv_mode="bf16")
    d_kv2 = Qwen4DrafterCacheMLX(n_layers=2, n_kv_heads=2, head_dim=32, max_seq=32)
    matched = pc.match_into_caches([10, 11, 12, 13, 14], cache2, d_kv2, model_key="m", disk_key="dk")
    assert matched == 4
    assert cache2.seen_tokens == 4
    assert d_kv2.seen == 0 and len(d_kv2.k) == 2 and d_kv2.k[0].shape == (1, 2, 32, 32)

    # Corrupt safetensors on disk -> streaming restore must fall back cleanly & call d_kv.clear()
    for st_file in pc_dir.glob("*.safetensors"):
        st_file.write_bytes(b"corrupted")
    d_kv2.seen = 5
    d_kv2.last_hidden = mx.ones((1, 1, 256), dtype=mx.bfloat16)
    matched_bad = pc.match_into_caches([10, 11, 12, 13, 14], cache2, d_kv2, model_key="m", disk_key="dk")
    assert matched_bad == 0
    assert cache2.seen_tokens == 0
    assert d_kv2.seen == 0 and d_kv2.last_hidden is None


def test_lm5_dense_stage_and_lm_head_draft_vocab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from runtime_mlx import lamq as L

    rng = np.random.default_rng(23)
    m, n = 64, 512
    q = rng.integers(0, 32, size=(m, n), dtype=np.int32)
    codes_u32 = L.pack_codes(q, 5)
    scales_np = rng.uniform(0.02, 0.25, size=(m,)).astype(np.float16)
    levels_np = np.linspace(-1.5, 1.5, 32, dtype=np.float32)
    w_ref = levels_np.astype(np.float16)[q].astype(np.float32) * scales_np.astype(np.float32)[:, None]
    fast_luts = build_fast_luts({})

    for codes_mx in (mx.array(codes_u32.view(np.int32)), mx.array(codes_u32.view(np.uint8))):
        stage = DenseStage(
            [{"fmt": "lm5", "m": m, "codes": codes_mx, "scales": mx.array(scales_np), "levels": mx.array(levels_np)}],
            n,
            fast_luts,
        )
        w_deq = np.array(stage.dequant_f16(), dtype=np.float32)
        assert float(np.max(np.abs(w_deq - w_ref.astype(np.float16).astype(np.float32)))) == 0.0
        for T in (1, 4, 8, 12, 40):
            x = mx.array(rng.standard_normal((T, n)).astype(np.float16))
            y = np.array(stage.matmul_rotated_f16(x, T), dtype=np.float32)
            y_ref = np.array(x, dtype=np.float32) @ w_ref.T
            rel = float(np.max(np.abs(y - y_ref)) / (np.max(np.abs(y_ref)) + 1e-6))
            assert rel < 2e-3, f"lm5 DenseStage T={T} rel={rel}"
            if T == 12:
                y_sg8 = np.array(stage.matmul_rotated_sg8_f16(stage._pack_x_for_sg8(x, T, 2), T=T, nt=2), dtype=np.float32)
                rel_sg8 = float(np.max(np.abs(y_sg8 - y_ref)) / (np.max(np.abs(y_ref)) + 1e-6))
                assert rel_sg8 < 2e-3, f"lm5 DenseStage sg8 rel={rel_sg8}"

    # Verify a mixed fp16 + lm8 + lm6 + lm5 head fuses into one stage and enables draft_logits.
    V, D = 192, 256
    head_dir = tmp_path / "head_lm5"
    head_dir.mkdir()
    luts = {
        "lm5": mx.array(np.linspace(-1.2, 1.2, 32, dtype=np.float32)),
        "lm6": mx.array(np.linspace(-1.2, 1.2, 64, dtype=np.float32)),
        "lm8": mx.array(np.linspace(-1.2, 1.2, 256, dtype=np.float32)),
    }
    perm = rng.permutation(V).astype(np.int32)
    b_sizes = [16, 32, 48, 48, 48]
    head_meta = {
        "shape": [V, D],
        "buckets": [
            {"bucket": 0, "fmt": "fp16", "rows": b_sizes[0]},
            {"bucket": 1, "fmt": "lm8", "rows": b_sizes[1]},
            {"bucket": 2, "fmt": "lm6", "rows": b_sizes[2]},
            {"bucket": 3, "fmt": "lm5", "rows": b_sizes[3]},
            {"bucket": 4, "fmt": "lm5", "rows": b_sizes[4]},
        ],
    }
    (head_dir / "head_meta.json").write_text(json.dumps(head_meta))
    tensors: dict[str, mx.array] = {}
    off = 0
    for idx, bm in enumerate(head_meta["buckets"]):
        rows = bm["rows"]
        fmt = bm["fmt"]
        tensors[f"b{idx}.rows"] = mx.array(perm[off : off + rows], dtype=mx.int32)
        off += rows
        if fmt == "fp16":
            tensors[f"b{idx}.dense"] = mx.array(rng.standard_normal((rows, D)).astype(np.float32) * 0.2, dtype=mx.float16)
        else:
            tensors[f"b{idx}.scales"] = mx.array(rng.uniform(0.05, 0.2, size=(rows,)).astype(np.float16))
            tensors[f"b{idx}.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(D,)).astype(np.float32))
            if fmt == "lm8":
                tensors[f"b{idx}.codes"] = mx.array(rng.integers(0, 256, size=(rows, D), dtype=np.uint8))
            elif fmt == "lm6":
                q6 = rng.integers(0, 64, size=(rows, D), dtype=np.int32)
                tensors[f"b{idx}.codes"] = mx.array(L.pack_codes(q6, 6).view(np.uint8))
            else:
                q5 = rng.integers(0, 32, size=(rows, D), dtype=np.int32)
                tensors[f"b{idx}.codes"] = mx.array(L.pack_codes(q5, 5).view(np.int32))
    mx.save_safetensors(str(head_dir / "head_packed.safetensors"), tensors)

    monkeypatch.setenv("LAMQ_QWEN4_REPACK_HEAD", "0")
    monkeypatch.setenv("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "4")
    head = PackedQwen4LMHeadMLX(head_dir, luts, fast_luts)
    assert len(head._fast_groups) == 2
    assert head.can_draft_vocab is True

    x1 = mx.array(rng.standard_normal((1, 1, D)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    y_full = head(x1)
    y_draft, d_ids = head.draft_logits(x1)
    mx.eval(y_full, y_draft, d_ids)
    assert int(d_ids.size) == sum(b_sizes[:4])
    assert float(mx.max(mx.abs(y_full[0, 0, d_ids] - y_draft[0, 0])).item()) < 2e-2

    x4 = mx.array(rng.standard_normal((1, 4, D)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    y4 = head(x4)
    mx.eval(y4)
    assert y4.shape == (1, 4, V) and not bool(mx.any(mx.isnan(y4)).item())


def test_fused_router_fp32_256_exact_and_batch_invariant():
    """Fused FP32 256-expert router matches FP64 ground truth and is batch-invariant across T=1..8."""
    from runtime_mlx.qwen4.ops import moe_route

    rng = np.random.default_rng(77)
    w_np = (rng.standard_normal((256, 2048)) * 0.05).astype(np.float32)
    x_np = rng.standard_normal((8, 2048)).astype(np.float32)
    w = mx.array(w_np, dtype=mx.float32)
    x = mx.array(x_np, dtype=mx.bfloat16)
    mx.eval(w, x)

    # FP64 reference using exact BF16 input values
    xf = np.array(x.astype(mx.float32), dtype=np.float64)
    logits_64 = xf @ w_np.astype(np.float64).T
    logits_64 -= logits_64.max(axis=-1, keepdims=True)
    probs_64 = np.exp(logits_64)
    probs_64 /= probs_64.sum(axis=-1, keepdims=True)

    # T=1 reference per token
    t1_idx = []
    t1_w = []
    for i in range(8):
        pi, wi = moe_route(x[i : i + 1], w, 8, 8, True)
        mx.eval(pi, wi)
        t1_idx.append(np.array(pi)[0])
        t1_w.append(np.array(wi)[0])

    for n in (1, 2, 4, 5, 6, 8):
        part, top_w = moe_route(x[:n], w, 8, 8, True)
        mx.eval(part, top_w)
        p_np, w_np_got = np.array(part), np.array(top_w)
        assert p_np.shape == (n, 8) and w_np_got.shape == (n, 8)
        for row in range(n):
            ref_top8 = np.argsort(-probs_64[row], kind="stable")[:8]
            ref_w = probs_64[row, ref_top8]
            ref_w = ref_w / ref_w.sum()
            assert np.array_equal(p_np[row], ref_top8)
            assert np.max(np.abs(w_np_got[row] - ref_w)) < 2e-6
            # Exact batch invariance vs T=1
            assert np.array_equal(p_np[row], t1_idx[row])
            assert np.array_equal(w_np_got[row], t1_w[row])
