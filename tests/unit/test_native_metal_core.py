"""Unit tests for the pure Objective-C++ / Metal 4 common runtime core (`runtime_mlx/common/native_metal`)."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.dense_stage import DenseStage, build_fast_luts
from runtime_mlx.common.metal_ops import rht2048_kernel
from runtime_mlx.common.native_metal import (
    LamqPtrView,
    LamqSampleCfg,
    get_common_metal_ctx,
    mx_ptr_view,
    native_metal_enabled,
)
from runtime_mlx.common.speculative import sampling_probs
from runtime_mlx.common.weight_codecs import bf12_exact_matmul, encode_bf12_exact


pytestmark = pytest.mark.skipif(
    not native_metal_enabled() or mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon Metal GPU with native Metal 4 enabled",
)


@pytest.mark.parametrize("bits", [4, 6, 8, 16])
@pytest.mark.parametrize("T", [1, 4, 8])
def test_qlinear_parity(bits: int, T: int):
    lib, ctx = get_common_metal_ctx()
    rng = np.random.default_rng(100 + bits * 17 + T)
    M, K = 384, 2048
    x = mx.array(rng.standard_normal((T, K)).astype(np.float32)).astype(mx.bfloat16)
    w_f = mx.array((rng.standard_normal((M, K)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
    if bits == 16:
        y_ref = (x @ w_f.T).astype(mx.bfloat16)
        wq = w_f
        sc = bi = None
    else:
        wq, sc, bi = mx.quantize(w_f, group_size=64, bits=bits)
        y_ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=bits).astype(mx.bfloat16)
    y_out = mx.zeros((T, M), dtype=mx.bfloat16)
    mx.eval(x, wq, y_ref, y_out)
    if sc is not None:
        mx.eval(sc, bi)

    rc = lib.lamq_metal_test_qlinear(
        ctx,
        bits,
        T,
        M,
        K,
        mx_ptr_view(x),
        mx_ptr_view(wq),
        mx_ptr_view(sc),
        mx_ptr_view(bi),
        mx_ptr_view(y_out),
    )
    assert rc == 0
    diff = np.abs(np.array(y_out.astype(mx.float32)) - np.array(y_ref.astype(mx.float32)))
    assert float(diff.max()) < 0.05, f"bits={bits} T={T} max_diff={diff.max()}"
    assert float(diff.mean()) < 5e-3, f"bits={bits} T={T} mean_diff={diff.mean()}"


@pytest.mark.parametrize("T", [1, 4, 8])
def test_bf12_exact_parity(T: int):
    lib, ctx = get_common_metal_ctx()
    rng = np.random.default_rng(42 + T)
    M, K = 512, 2048
    x = mx.array(rng.standard_normal((T, K)).astype(np.float32)).astype(mx.bfloat16)
    w = mx.array((rng.standard_normal((M, K)) * 0.04).astype(np.float32)).astype(mx.bfloat16)
    mat = encode_bf12_exact(w)
    assert mat is not None
    y_ref = bf12_exact_matmul(x, mat).astype(mx.bfloat16)
    y_out = mx.zeros((T, M), dtype=mx.bfloat16)
    mx.eval(x, y_ref, y_out)

    rc = lib.lamq_metal_test_bf12(
        ctx,
        T,
        M,
        K,
        mat.e_base,
        mx_ptr_view(x),
        mx_ptr_view(mat.sm),
        mx_ptr_view(mat.c4),
        mx_ptr_view(mat.esc),
        mx_ptr_view(mat.row_ptr),
        mx_ptr_view(y_out),
    )
    assert rc == 0
    diff = np.abs(np.array(y_out.astype(mx.float32)) - np.array(y_ref.astype(mx.float32)))
    assert float(diff.max()) < 0.03


@pytest.mark.parametrize("fmt,fid,bits", [("lm5", 9, 5), ("lm6", 10, 6), ("lm8", 11, 8)])
@pytest.mark.parametrize("T", [1, 4])
def test_lm_bucket_parity(fmt: str, fid: int, bits: int, T: int):
    lib, ctx = get_common_metal_ctx()
    rng = np.random.default_rng(77 + fid * 13 + T)
    M, K = 256, 2048
    x_f16 = mx.array(rng.standard_normal((T, K)).astype(np.float16))
    lut = mx.array(np.linspace(-2.0, 2.0, 1 << bits, dtype=np.float16))
    scales = mx.array(rng.uniform(0.02, 0.2, size=(M,)).astype(np.float16))
    wpr = (K * bits) // 32
    codes = mx.array(rng.integers(0, 1 << 32, size=(M, wpr), dtype=np.uint32))
    fast_luts = build_fast_luts({})
    stage = DenseStage(
        [{"fmt": fmt, "m": M, "codes": codes, "scales": scales, "levels": lut}],
        K,
        fast_luts,
    )
    y_ref = stage.matmul_rotated_f16(x_f16, T)
    y_out = mx.zeros((T, M), dtype=mx.float32)
    mx.eval(x_f16, codes, scales, lut, y_ref, y_out)

    rc = lib.lamq_metal_test_lm_bucket(
        ctx,
        fid,
        T,
        M,
        K,
        mx_ptr_view(x_f16),
        mx_ptr_view(codes),
        mx_ptr_view(scales),
        mx_ptr_view(lut),
        mx_ptr_view(y_out),
    )
    assert rc == 0
    diff = np.abs(np.array(y_out) - np.array(y_ref))
    assert float(diff.max()) < 2e-2, f"{fmt} T={T} max_diff={diff.max()}"


def test_rht2048_and_top2_parity():
    lib, ctx = get_common_metal_ctx()
    rng = np.random.default_rng(999)
    T = 4
    x = mx.array(rng.standard_normal((T, 2048)).astype(np.float32)).astype(mx.bfloat16)
    signs = mx.array(rng.choice([-1.0, 1.0], size=(2048,)).astype(np.float32))
    y_ref = rht2048_kernel(
        inputs=[x, signs],
        grid=(T * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 2048)],
        output_dtypes=[mx.float16],
    )[0]
    y_out = mx.zeros((T, 2048), dtype=mx.float16)
    mx.eval(x, signs, y_ref, y_out)
    rc = lib.lamq_metal_test_rht2048(ctx, T, mx_ptr_view(x), mx_ptr_view(signs), mx_ptr_view(y_out))
    assert rc == 0
    assert np.array_equal(np.array(y_out), np.array(y_ref))

    V = 65812
    logits = mx.array(rng.standard_normal((T, V)).astype(np.float32))
    out_ids = mx.zeros((T, 2), dtype=mx.uint32)
    out_prob = mx.zeros((T, 2), dtype=mx.float32)
    mx.eval(logits, out_ids, out_prob)
    rc2 = lib.lamq_metal_test_top2(ctx, T, V, mx_ptr_view(logits), mx_ptr_view(out_ids), mx_ptr_view(out_prob))
    assert rc2 == 0
    lg_np = np.array(logits)
    got_ids = np.array(out_ids)
    got_p = np.array(out_prob)
    for t in range(T):
        order = np.argsort(-lg_np[t])
        assert int(got_ids[t, 0]) == int(order[0])
        assert int(got_ids[t, 1]) == int(order[1])
        ex = np.exp(lg_np[t] - lg_np[t, order[0]])
        probs = ex / ex.sum()
        assert abs(float(got_p[t, 0]) - float(probs[order[0]])) < 1e-5
        assert abs(float(got_p[t, 1]) - float(probs[order[1]])) < 1e-5


def test_metal4_active():
    lib, ctx = get_common_metal_ctx()
    assert lib.lamq_metal_supports_metal4(ctx) == 1


@pytest.mark.parametrize(
    "case_name,V,temp,min_p,top_p,top_k,spiky,inclusive_tp",
    [
        ("mistral_default_minp", 65536, 1.0, 0.005, 1.0, 0, True, False),
        ("qwen4_default_topk_topp", 65536, 0.7, 0.0, 0.95, 20, True, True),
        ("pure_topp_spiky", 65536, 0.8, 0.0, 0.9, 0, True, True),
        ("pure_topp_flat_radix", 65536, 1.0, 0.0, 0.5, 0, False, False),
        ("topk_flat_radix", 65536, 0.9, 0.0, 0.8, 2000, False, False),
        ("combined_minp_topp", 65536, 1.0, 0.05, 0.9, 0, True, False),
        ("greedy_zero_temp", 65536, 0.0, 0.0, 1.0, 0, True, True),
    ],
)
def test_gpu_sampling_exact_parity(
    case_name: str,
    V: int,
    temp: float,
    min_p: float,
    top_p: float,
    top_k: int,
    spiky: bool,
    inclusive_tp: bool,
):
    lib, ctx = get_common_metal_ctx()
    rng = np.random.default_rng(abs(hash(case_name)) % (2**31))
    T = 3
    if spiky:
        lg_np = rng.normal(0.0, 1.0, size=(T, V)).astype(np.float32)
        for t in range(T):
            hot = rng.choice(V, size=12, replace=False)
            lg_np[t, hot] += np.linspace(14.0, 9.0, 12, dtype=np.float32)
    else:
        lg_np = rng.uniform(-0.2, 0.2, size=(T, V)).astype(np.float32)

    lg_mx = mx.array(lg_np)
    mx.eval(lg_mx)

    # Compute exact reference distributions using NumPy float64 matching spec semantics
    ref_probs = np.zeros((T, V), dtype=np.float64)
    for t in range(T):
        row = lg_np[t].astype(np.float64)
        if temp <= 0.0:
            ref_probs[t, int(np.argmax(row))] = 1.0
            continue
        if 0 < top_k < V:
            order = np.argsort(-row, kind="stable")[:top_k]
            z = (row[order] - row[order[0]]) / temp
            p = np.exp(z)
            p /= p.sum()
            keep = np.ones(top_k, dtype=bool)
            if top_p < 1.0:
                prior = np.concatenate([[0.0], np.cumsum(p[:-1])])
                keep &= (prior <= top_p) if inclusive_tp else (prior < top_p)
                keep[0] = True
            if min_p > 0.0:
                keep &= z >= np.log(min_p)
            p = np.where(keep, np.exp(z), 0.0)
            p /= p.sum()
            ref_probs[t, order] = p
        else:
            order = np.argsort(-row, kind="stable")
            z = (row[order] - row[order[0]]) / temp
            e = np.exp(z)
            p_unfilt = e / e.sum()
            keep = np.ones(V, dtype=bool)
            if top_p < 1.0:
                prior = np.concatenate([[0.0], np.cumsum(p_unfilt[:-1])])
                keep &= (prior <= top_p) if inclusive_tp else (prior < top_p)
                keep[0] = True
            if min_p > 0.0:
                keep &= z >= np.log(min_p)
            w = np.where(keep, e, 0.0)
            w /= w.sum()
            ref_probs[t, order] = w

    # Also cross-check against common.speculative.sampling_probs when min_p==0 and inclusive_tp
    if min_p == 0.0 and inclusive_tp and spiky:
        sp_ref = np.array(sampling_probs(lg_mx, temp, top_p, top_k))
        assert float(np.max(np.abs(sp_ref - ref_probs))) < 1e-4

    u_arr = np.array([0.05, 0.47, 0.91], dtype=np.float32)
    eval_ids = np.array([int(np.argmax(lg_np[t])) for t in range(T)], dtype=np.uint32)
    out_tok = np.zeros(T, dtype=np.uint32)
    out_prob = np.zeros(T, dtype=np.float32)
    out_eval = np.zeros(T, dtype=np.float32)
    out_q_cnt = np.zeros(T, dtype=np.uint32)
    out_q_ids = np.zeros(T * 1024, dtype=np.uint32)
    out_q_probs = np.zeros(T * 1024, dtype=np.float32)

    cfg = LamqSampleCfg(
        T=T,
        V=V,
        temp=temp,
        min_p=min_p,
        top_p=top_p,
        top_k=top_k,
        flags=(1 if inclusive_tp else 0) | 4,
        n_parts=64,
    )
    rc = lib.lamq_metal_sample_logits_f32(
        ctx,
        ctypes.byref(cfg),
        mx_ptr_view(lg_mx),
        u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eval_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_eval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        None,
        out_q_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_q_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert rc == 0, f"{case_name} failed rc={rc}"
    for t in range(T):
        tok = int(out_tok[t])
        assert ref_probs[t, tok] > 0.0, f"{case_name} row={t} drew zero-prob token {tok}"
        assert abs(float(out_prob[t]) - float(ref_probs[t, tok])) < 2e-4, (
            f"{case_name} row={t} prob mismatch: got={out_prob[t]} ref={ref_probs[t, tok]}"
        )
        assert abs(float(out_eval[t]) - float(ref_probs[t, int(eval_ids[t])])) < 2e-4
        if spiky and out_q_cnt[t] <= 1024:
            qc = int(out_q_cnt[t])
            q_vec = np.zeros(V, dtype=np.float64)
            q_vec[out_q_ids[t * 1024 : t * 1024 + qc]] = out_q_probs[t * 1024 : t * 1024 + qc]
            assert float(np.max(np.abs(q_vec - ref_probs[t]))) < 2e-4


def test_gpu_verify_sampled_exact_leviathan():
    lib, ctx = get_common_metal_ctx()
    rng = np.random.default_rng(2026)
    K, V = 4, 32768
    T = K + 1
    lg_np = rng.normal(0.0, 1.0, size=(T, V)).astype(np.float32)
    for t in range(T):
        lg_np[t, t * 10 : t * 10 + 5] = np.array([15.0, 14.5, 14.0, 13.5, 13.0], dtype=np.float32)
    lg_mx = mx.array(lg_np)
    mx.eval(lg_mx)

    # Case 1: Deterministic drafter where pos 0,1 match top-1 (high p), pos 2 misses (p=0) -> rejects at m=2!
    proposals = np.array([0, 10, 9999, 30], dtype=np.uint32)
    u_acc = np.array([0.01, 0.01, 0.5, 0.5], dtype=np.float32)
    cfg = LamqSampleCfg(T=T, V=V, temp=0.7, min_p=0.0, top_p=0.95, top_k=20, flags=1, n_parts=64)
    out_m = ctypes.c_uint32(0)
    out_f = ctypes.c_uint32(0)
    rc = lib.lamq_metal_verify_sampled_f32(
        ctx,
        ctypes.byref(cfg),
        mx_ptr_view(lg_mx),
        K,
        proposals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        0,
        None,
        0,
        LamqPtrView(0, 0),
        LamqPtrView(0, 0),
        u_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_float(0.37),
        ctypes.byref(out_m),
        ctypes.byref(out_f),
    )
    assert rc == 0
    assert out_m.value == 2
    assert 20 <= out_f.value < 25  # Drawn from row 2's top-5 support!

    # Case 2: Sparse drafter with q[2] placing 1.0 on token 20 -> residual max(p - q, 0) MUST NOT draw 20!
    q_ids = mx.array(np.tile(np.array([0, 10, 20, 30], dtype=np.uint32)[:, None], (1, 1)))
    q_prs = mx.array(np.ones((K, 1), dtype=np.float32))
    mx.eval(q_ids, q_prs)
    q_cnt = np.ones(K, dtype=np.uint32)
    q_sel = np.array([0.05, 0.05, 1.0, 0.5], dtype=np.float32)  # p[0,1] > 0.05 accepted; p[2] < 1.0 rejected when u=0.99!
    props2 = np.array([0, 10, 20, 30], dtype=np.uint32)
    u_acc2 = np.array([0.5, 0.5, 0.99, 0.5], dtype=np.float32)
    rc2 = lib.lamq_metal_verify_sampled_f32(
        ctx,
        ctypes.byref(cfg),
        mx_ptr_view(lg_mx),
        K,
        props2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        q_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1,
        q_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        1,
        mx_ptr_view(q_ids),
        mx_ptr_view(q_prs),
        u_acc2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_float(0.42),
        ctypes.byref(out_m),
        ctypes.byref(out_f),
    )
    assert rc2 == 0
    assert out_m.value == 2
    assert out_f.value != 20 and 21 <= out_f.value < 25


@pytest.mark.parametrize("bits", [16, 8, 6, 4])
@pytest.mark.parametrize("T", [8, 16, 64])
def test_nax_gemm_parity(bits: int, T: int):
    lib, ctx = get_common_metal_ctx()
    if not lib.lamq_metal_supports_metal4(ctx):
        pytest.skip("Metal 4 NAX requires Apple Silicon Metal 4")
    mx.random.seed(120 + bits * 7 + T)
    M, K = 320, 256
    x = (mx.random.normal((T, K)) * 0.25).astype(mx.bfloat16)
    w_dense = (mx.random.normal((M, K)) * 0.25).astype(mx.bfloat16)
    if bits == 16:
        ref = x @ w_dense.T
        codes, scales, biases = w_dense, mx.zeros((1,), dtype=mx.bfloat16), mx.zeros((1,), dtype=mx.bfloat16)
    else:
        codes, scales, biases = mx.quantize(w_dense, group_size=64, bits=bits)
        ref = mx.quantized_matmul(x, codes, scales, biases, transpose=True, group_size=64, bits=bits)
    out = mx.zeros((T, M), dtype=mx.bfloat16)
    mx.eval(x, codes, scales, biases, ref, out)
    rc = lib.lamq_metal_test_nax_gemm(
        ctx, bits, T, M, K,
        mx_ptr_view(x), mx_ptr_view(codes), mx_ptr_view(scales), mx_ptr_view(biases), mx_ptr_view(out),
    )
    assert rc == 0
    diff = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))
    mx.eval(diff)
    assert float(mx.max(diff)) < 0.08
    assert float(mx.mean(diff)) < 0.01


def test_disable_env_opt_out():
    env = os.environ.copy()
    env["LAMQ_DISABLE_NATIVE_METAL"] = "1"
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from runtime_mlx.common.native_metal import native_metal_enabled, get_common_metal_ctx; "
            "assert not native_metal_enabled(); assert get_common_metal_ctx() is None; print('ok')",
        ],
        env=env,
        text=True,
    )
    assert out.strip() == "ok"
