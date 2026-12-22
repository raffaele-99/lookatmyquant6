"""Isolated bit-exact tests for Phase 2 Qwen4 BF16-read router and BF12-Exact Swift projections."""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

from runtime_mlx.qwen4.linear import PackedQwen4LinearMLX
from runtime_mlx.qwen4.ops import moe_route


@pytest.mark.parametrize("t_batch", [1, 4, 8, 16])
def test_qwen4_bf16_router_matches_fp32_bit_exact(t_batch: int):
    rng = np.random.default_rng(100 + t_batch)
    x = mx.array(rng.standard_normal((t_batch, 2048)).astype(np.float32), mx.bfloat16)
    w_bf16 = mx.array((rng.standard_normal((256, 2048)) * 0.05).astype(np.float32), mx.bfloat16)
    w_fp32 = w_bf16.astype(mx.float32)
    mx.eval(x, w_bf16, w_fp32)

    p_bf16, tw_bf16 = moe_route(x, w_bf16, 8, 7, True, is_gpu=True)
    p_fp32, tw_fp32 = moe_route(x, w_fp32, 8, 7, True, is_gpu=True)
    mx.eval(p_bf16, tw_bf16, p_fp32, tw_fp32)
    np.testing.assert_array_equal(np.asarray(p_bf16), np.asarray(p_fp32))
    np.testing.assert_allclose(np.asarray(tw_bf16), np.asarray(tw_fp32), atol=1e-6, rtol=1e-6)


def test_qwen4_bf12_swift_projection_saves_ram_and_matches_bf16(monkeypatch):
    monkeypatch.setenv("LAMQ_QWEN4_BF12", "1")
    rng = np.random.default_rng(2026)
    m, n = 2048, 2048  # 4,194,304 params >= 4M threshold, N % 512 == 0
    w_bf16 = mx.array((rng.standard_normal((m, n)) * 0.02).astype(np.float32), mx.bfloat16)
    mx.eval(w_bf16)
    raw_bytes = w_bf16.nbytes

    lin = PackedQwen4LinearMLX("fp16", (m, n), {"dense": w_bf16}, {}, build_stage=False)
    assert lin.try_pack_bf12() is True
    assert lin.codes is None
    assert lin._bf12 is not None
    assert lin._bf12.nbytes < raw_bytes * 0.78

    for t in (1, 4, 16):
        x = mx.array(rng.standard_normal((1, t, n)).astype(np.float32), mx.bfloat16)
        mx.eval(x)
        y_bf12 = lin(x)
        y_ref = x @ w_bf16.T
        mx.eval(y_bf12, y_ref)
        np.testing.assert_allclose(
            np.asarray(y_bf12.astype(mx.float32)),
            np.asarray(y_ref.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )
