"""Isolated unit tests for general-purpose Apple Silicon MLX zero-serial weight codecs."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.weight_codecs import (
    bf12_exact_dequant,
    bf12_exact_matmul,
    cert5p1_lm6_full,
    cert5p1_lm6_pruned,
    decode_zp16,
    dequant_sparse_col_q4_zp16,
    encode_bf12_exact,
    encode_cert5p1_lm6,
    encode_sparse_col_q4_zp16,
    fused_clamped_relu2_sparse_q4_zp16,
    q4_zp16_matmul,
    try_encode_zp16,
)


def test_bf12_exact_roundtrip_and_matmul_bit_exact():
    rng = np.random.default_rng(42)
    # Realistic normal weights plus extreme outlier exponents to exercise CSR escapes!
    w_np = rng.standard_normal((512, 3072)).astype(np.float32) * 0.04
    w_np[0, 17] = 1e-12
    w_np[100, 3071] = 250.0
    w_np[511, 0] = 0.0
    w_bf16 = mx.array(w_np).astype(mx.bfloat16)
    mx.eval(w_bf16)

    mat = encode_bf12_exact(w_bf16)
    assert mat is not None
    assert mat.nbytes < w_bf16.nbytes * 0.77
    assert mat.n_esc >= 3

    # 1. Exact 0.00e+00 bit-for-bit weight reconstruction
    w_rec = bf12_exact_dequant(mat)
    mx.eval(w_rec)
    assert np.array_equal(
        np.asarray(w_rec.view(mx.uint16)), np.asarray(w_bf16.view(mx.uint16))
    )

    # 2. T=1 FP32 router output + BF16 output + T=4 batched + T=32 prefill
    for t_len, out_dt in [(1, mx.float32), (1, mx.bfloat16), (4, mx.float32), (32, mx.bfloat16)]:
        x = mx.array(rng.standard_normal((1, t_len, 3072)) * 0.3).astype(mx.bfloat16)
        got = bf12_exact_matmul(x, mat, out_dtype=out_dt)
        ref = (
            mx.matmul(x.astype(mx.float32), w_bf16.astype(mx.float32).T)
            if out_dt == mx.float32
            else mx.matmul(x, w_bf16.T).astype(out_dt)
        )
        mx.eval(got, ref)
        g_f, r_f = got.astype(mx.float32), ref.astype(mx.float32)
        rel = float((mx.sqrt(mx.sum((g_f - r_f) ** 2)) / (mx.sqrt(mx.sum(r_f**2)) + 1e-12)).item())
        assert rel < (1e-5 if out_dt == mx.float32 else 5e-3), f"t={t_len} dt={out_dt} rel={rel}"


def test_zp16_bit_exact_and_q4_matmul():
    rng = np.random.default_rng(7)
    w = mx.array(rng.standard_normal((4096, 3072)) * 0.05).astype(mx.bfloat16)
    # Include exact dead rows to exercise z=0 zero-point handling!
    w_np = np.asarray(w.astype(mx.float32))
    w_np[::128] = 0.0
    w = mx.array(w_np).astype(mx.bfloat16)
    codes, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.eval(codes, sc, bi)

    zp = try_encode_zp16(sc, bi, bits=4)
    assert zp is not None
    assert zp.packed_sb.nbytes * 2 == sc.nbytes + bi.nbytes

    sc_rec, bi_rec = decode_zp16(zp)
    mx.eval(sc_rec, bi_rec)
    assert np.array_equal(np.asarray(sc_rec.view(mx.uint16)), np.asarray(sc.view(mx.uint16)))
    assert np.array_equal(np.asarray(bi_rec.view(mx.uint16)), np.asarray(bi.view(mx.uint16)))

    for t_len in (1, 4, 32):
        x = mx.array(rng.standard_normal((1, t_len, 3072)) * 0.5).astype(mx.bfloat16)
        got = q4_zp16_matmul(x, codes, zp)
        ref = mx.quantized_matmul(x, codes, scales=sc, biases=bi, transpose=True, group_size=64, bits=4)
        mx.eval(got, ref)
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 0.04, f"t={t_len} max_diff={diff}"


@pytest.mark.parametrize("t_len", [1, 4, 32])
def test_fused_clamped_relu2_sparse_col_q4_zp16_exact(t_len):
    rng = np.random.default_rng(99 + t_len)
    m, k = 3072, 4096
    w = mx.array(rng.standard_normal((m, k)) * 0.04).astype(mx.bfloat16)
    codes, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.eval(codes, sc, bi)

    w2 = encode_sparse_col_q4_zp16(codes, sc, bi)
    assert w2 is not None
    assert w2.zp_T is not None
    assert w2.nbytes < codes.nbytes + sc.nbytes + bi.nbytes

    # Verify dequant matches MLX dequantize bit-exact!
    w_km = dequant_sparse_col_q4_zp16(w2)
    w_ref = mx.dequantize(codes, sc, bi, group_size=64, bits=4).T
    mx.eval(w_km, w_ref)
    assert float(mx.max(mx.abs(w_km.astype(mx.float32) - w_ref.astype(mx.float32))).item()) == 0.0

    # Realistic 65% negative pre-activations so simd_ballot skips ~65% of columns!
    z_np = rng.standard_normal((1, t_len, k)).astype(np.float32) * 2.5 - 1.0
    z_raw = mx.array(z_np).astype(mx.bfloat16)
    got = fused_clamped_relu2_sparse_q4_zp16(z_raw, w2)
    act = mx.square(mx.maximum(16 * mx.tanh(z_raw.astype(mx.float32) / 16), 0)).astype(mx.bfloat16)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    q_f32 = ((codes[:, :, None] >> shifts[None, None, :]) & 15).reshape(m, k // 64, 64).astype(mx.float32)
    w_f32 = (q_f32 * sc.astype(mx.float32)[:, :, None] + bi.astype(mx.float32)[:, :, None]).reshape(m, k)
    true_f32 = mx.matmul(act.astype(mx.float32), w_f32.T).astype(mx.bfloat16)
    ref_bf16 = mx.matmul(act, mx.contiguous(w_ref))
    mx.eval(got, true_f32, ref_bf16)

    if t_len in (1, 4):
        # Centered-nibble FP32 inner loop matches exact FP32 dequant 100% bit-for-bit!
        max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - true_f32.astype(mx.float32))).item())
        assert max_abs == 0.0, f"t={t_len} max_abs vs true_f32={max_abs}"
    else:
        # Prefill path dequantizes to BF16 + native MPP matmul (bit-exact vs mx.dequantize + matmul)
        max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - ref_bf16.astype(mx.float32))).item())
        assert max_abs == 0.0, f"t={t_len} max_abs vs ref_bf16={max_abs}"
    g_f, r_f = got.astype(mx.float32).reshape(-1), ref_bf16.astype(mx.float32).reshape(-1)
    cos = float((mx.sum(g_f * r_f) / (mx.sqrt(mx.sum(g_f**2)) * mx.sqrt(mx.sum(r_f**2)) + 1e-12)).item())
    assert cos > 0.99998, f"t={t_len} cos={cos}"


@pytest.mark.parametrize("t_len", [1, 4, 6])
def test_cert5p1_lm6_full_and_pruned_exact(t_len):
    rng = np.random.default_rng(17 + t_len)
    rows, cols = 4096, 3072
    book_np = np.linspace(-2.4, 2.4, 64, dtype=np.float16)
    q6 = rng.integers(0, 64, size=(rows, cols), dtype=np.uint8)
    # Pack 4 x 6-bit codes -> 3 bytes (matching lm6 packing)
    q4 = q6.reshape(rows, cols // 4, 4).astype(np.uint32)
    w24 = q4[..., 0] | (q4[..., 1] << 6) | (q4[..., 2] << 12) | (q4[..., 3] << 18)
    codes_u8 = np.empty((rows, cols // 4, 3), dtype=np.uint8)
    codes_u8[..., 0] = w24 & 0xFF
    codes_u8[..., 1] = (w24 >> 8) & 0xFF
    codes_u8[..., 2] = (w24 >> 16) & 0xFF
    codes = mx.array(codes_u8.reshape(rows, -1))
    scales_np = rng.uniform(0.01, 0.05, size=(rows,)).astype(np.float16)
    # Boost row 17 with a deterministic scale so greedy pruning is strongly exercised!
    scales_np[17] = np.float16(0.045)
    scales = mx.array(scales_np)
    book = mx.array(book_np)

    head = encode_cert5p1_lm6(codes, scales, rows, cols, book=book)
    assert head is not None
    assert head.row_r2 is not None
    assert head.nbytes == codes.nbytes + scales.nbytes + head.row_r2.nbytes

    z_np = rng.standard_normal((1, t_len, cols)).astype(np.float32) * 2.0
    w_exact = book_np[q6].astype(np.float32) * scales_np[:, None].astype(np.float32)
    z_np[0, 0] += 12.0 * w_exact[17] / (np.linalg.norm(w_exact[17]) + 1e-6)
    z = mx.array(z_np)
    ref = z_np[0] @ w_exact.T  # [t_len, rows]

    # 1. Full exact 6-bit path
    full_got = np.asarray(cert5p1_lm6_full(z, head, book)[0], dtype=np.float32)
    assert np.max(np.abs(full_got - ref)) < 5e-4

    # 2. Certified pruned greedy (log_margin = 0.0) & min_p = 0.005 (log_margin = -5.298)
    seed_ids = mx.arange(0, 64, dtype=mx.int32)
    for log_margin in (0.0, float(np.log(0.005))):
        got = np.asarray(
            cert5p1_lm6_pruned(z, head, book, seed_ids=seed_ids, log_margin=log_margin)[0],
            dtype=np.float32,
        )
        for ti in range(t_len):
            thresh_true = float(np.max(ref[ti])) + log_margin
            surv = got[ti] > -1e20
            missed = int(np.sum((ref[ti] >= thresh_true - 1e-4) & (~surv)))
            assert missed == 0, f"t={ti} margin={log_margin} missed={missed}"
            assert int(np.argmax(got[ti])) == int(np.argmax(ref[ti]))
            assert float(np.max(np.abs(got[ti, surv] - ref[ti, surv]))) < 5e-4
        if log_margin == 0.0:
            # Row 17 boosted token 0 should prune >95% of rows!
            assert float(np.mean(got[0] > -1e20)) < 0.05
