"""Unit and numerical-parity tests for shared Apple Silicon MLX primitives and Qwen4 kernels.

All tests run without downloaded model weights or PyTorch.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from runtime_cuda.qwen4.codec import fwht_pow2_np
from runtime_mlx.common.metal_ops import (
    HIGH_RAM_BYTES,
    apple_silicon_memory_bytes,
    gdn_pre_dyn_kernel,
    gdn_pre_kernel,
    gdn_pre_multi_kernel,
    gdn_step_dyn_kernel,
    gdn_step_kernel,
    gdn_step_multi_kernel,
    get_gdn_post_kernel,
    is_high_ram_mac,
    make_sparse_gather_sdpa_kernel,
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
    repack_nvfp4r_to_mlx_q4,
    repack_packed_linear_to_mlx_q8,
    rot_apply_vec,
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
    sample_next_mx,
    sampling_probs,
    sparse_topk_probs,
    verify_sampled,
    verify_sampled_sparse,
)
from runtime_mlx.inkling.fast_kernels import _u32
from runtime_mlx.qwen4.kernels import (
    _q4_hc_combine_norm_k,
    _qsa_attention,
)
from runtime_mlx.qwen4.model import qwen4_rms_norm_gated_mx, qwen4_rms_norm_mx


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

    # 3. Fused SwiGLU + RHT-512
    n_slots = 32
    gu = mx.array(rng.standard_normal((n_slots, 1024)).astype(np.float32))
    s_dn = mx.array(rng.choice([-1.0, 1.0], size=(256, 512)).astype(np.float32))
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
    assert d512 <= 5e-3, f"SwiGLU+RHT-512 mismatch: {d512}"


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

    # 3. Fused GDN post-norm + gate (sigmoid & silu)
    T_post = 5
    y_in = mx.array(rng.standard_normal((T_post, HV, DV)).astype(np.float32) * 0.5)
    z_in = mx.array(rng.standard_normal((T_post, HV, DV)).astype(np.float32) * 0.5, dtype=mx.bfloat16)
    nw = mx.array(rng.standard_normal((DV,)).astype(np.float32) * 0.3 + 1.0, dtype=mx.bfloat16)
    for gate_sigmoid, act_name in ((True, "sigmoid"), (False, "silu")):
        post_k = get_gdn_post_kernel(1e-6, gate_sigmoid)
        (out_f,) = post_k(
            inputs=[y_in.reshape(-1), z_in.astype(mx.float32).reshape(-1), nw.astype(mx.float32)],
            template=[("DV", DV), ("ACT", mx.bfloat16)],
            grid=(T_post * HV * DV, 1, 1),
            threadgroup=(DV, 1, 1),
            output_shapes=[(T_post * HV * DV,)],
            output_dtypes=[mx.float32],
        )
        out_fast = out_f.astype(mx.bfloat16).reshape(T_post, HV, DV)
        out_ref = qwen4_rms_norm_gated_mx(
            y_in.astype(mx.bfloat16), z_in, nw, eps=1e-6, activation=act_name,
        )
        mx.eval(out_fast, out_ref)
        diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert diff <= 0.032, f"GDN post mismatch ({act_name}): {diff}"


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


def test_safetensors_streaming_io_and_cache_hygiene(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)

    # 1. Round-trip every supported dtype via atomic_save_mlx_streaming + reader + mx.load
    tensors: dict[str, mx.array] = {
        "t_bf16": mx.array(rng.standard_normal((3, 5)).astype(np.float32), dtype=mx.bfloat16),
        "t_f16": mx.array(rng.standard_normal((2, 4)).astype(np.float32), dtype=mx.float16),
        "t_f32": mx.array(rng.standard_normal((4, 3)).astype(np.float32), dtype=mx.float32),
        "t_u32": mx.array(rng.integers(0, 10_000, size=(2, 6), dtype=np.uint32)),
        "t_i32": mx.array(rng.integers(-5_000, 5_000, size=(3, 2), dtype=np.int32)),
        "t_u8": mx.array(rng.integers(0, 255, size=(7,), dtype=np.uint8)),
        "t_i64": mx.array(rng.integers(-10**9, 10**9, size=(2, 2), dtype=np.int64)),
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

    fh, hdr, dbase = open_safetensors_header(st_path)
    try:
        for name, orig in tensors.items():
            got = read_safetensors_tensor(fh, hdr, dbase, name)
            mx.eval(orig, got, loaded_all[name])
            assert got.dtype == orig.dtype and got.shape == orig.shape
            assert mx.array_equal(got, orig).item()
            assert mx.array_equal(loaded_all[name], orig).item()
    finally:
        fh.close()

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

    # Plant stale temp, orphan meta, and orphan safetensors
    (cache_dir / ".qwen4_stale.tmp.safetensors").write_bytes(b"junk")
    (cache_dir / "qwen4_orphan_meta.meta.json").write_text(json.dumps({"version": 2, "id": "qwen4_orphan_meta"}))
    (cache_dir / "qwen4_orphan_st.safetensors").write_bytes(b"junk")

    idx = sweep_disk_cache_index(cache_dir, prefix="qwen4_", format_version=2)
    assert set(idx.keys()) == {"qwen4_base", "qwen4_d1", "qwen4_d2", "qwen4_other"}
    assert not (cache_dir / ".qwen4_stale.tmp.safetensors").exists()
    assert not (cache_dir / "qwen4_orphan_meta.meta.json").exists()
    assert not (cache_dir / "qwen4_orphan_st.safetensors").exists()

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

    # 4. repack_nvfp4r_to_mlx_q4 parity against explicit nvfp4r decode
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

    # sample_next_mx greedy, sparse top-k, and full-vocab paths
    row_logits = mx.array(rng.standard_normal((V_sm,)).astype(np.float32) * 2.0)
    expected_argmax = int(mx.argmax(row_logits).item())
    assert sample_next_mx(row_logits, temp=0.0) == expected_argmax
    t_sparse = sample_next_mx(row_logits, temp=0.8, top_p=0.95, top_k=20, key=mx.random.key(1))
    t_dense = sample_next_mx(row_logits, temp=0.8, top_p=0.95, top_k=0, key=mx.random.key(1))
    assert 0 <= t_sparse < V_sm and 0 <= t_dense < V_sm
