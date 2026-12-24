"""Unit tests for the pure Objective-C++ / Metal 4 common runtime core (`runtime_mlx/common/native_metal`)."""
from __future__ import annotations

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
    get_common_metal_ctx,
    mx_ptr_view,
    native_metal_enabled,
)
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
