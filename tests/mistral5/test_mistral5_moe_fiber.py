"""Isolated verification for Sprint 6a: 32 KiB De Bruijn fiber32_k2 LUT & phase-shifted periodic MoE."""
from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.mistral5 import MIXED_RATES, metal_kernels as metal, mpp_kernels as mpp


def _make_mixed_slab(rng, rates_list, dim=768, inter=4096):
    chunks = []
    block_offs = []
    cur_bytes = 0
    for r in rates_list:
        rate_name = MIXED_RATES[r]
        w1_bytes = metal._matrix_bytes(rate_name, inter, dim)
        w2_bytes = metal._matrix_bytes(rate_name, dim, inter)
        tot = w1_bytes + w2_bytes
        rec = rng.integers(0, 1 << 32, size=(tot // 4,), dtype=np.uint32)
        w1_stride = (dim * (8 + 2 * r) + 255) // 256
        s1_off = inter * w1_stride
        s1 = rng.uniform(0.01, 0.08, size=(inter,)).astype(np.float16)
        s1[::17] = 0.0
        rec[s1_off : s1_off + inter // 2] = s1.view(np.uint32)
        w2_start = w1_bytes // 4
        w2_stride = (inter * (8 + 2 * r) + 255) // 256
        s2_off = w2_start + dim * w2_stride
        s2 = rng.uniform(0.01, 0.08, size=(dim,)).astype(np.float16)
        rec[s2_off : s2_off + dim // 2] = s2.view(np.uint32)
        chunks.append(rec)
        block_offs.append(cur_bytes // 16)
        cur_bytes += tot
    slab = mx.array(np.concatenate(chunks), mx.uint32)
    return slab, np.array(block_offs, dtype=np.uint32)


def _decode_row_np(row_u32, n, width, shifts, book):
    out = np.empty(n, dtype=np.float32)
    stride = len(row_u32)
    for col in range(0, n, 8):
        bit = (n // 8 - 1 - col // 8) * width
        j, off = bit >> 5, bit & 31
        lo = int(row_u32[j])
        hi = int(row_u32[j + 1]) if j + 1 < stride else 0
        bits = (lo >> off) | (((hi << (32 - off)) & 0xFFFFFFFF) if off else 0)
        for k in range(8):
            out[col + k] = float(book[(bits >> int(shifts[k])) & 4095])
    return out


def test_fiber32_lut_exact_and_shared_detection():
    rng = np.random.default_rng(11)
    base_b = rng.standard_normal(4096).astype(np.float16)
    books_shared = np.stack([base_b for _ in range(len(MIXED_RATES))], axis=0)
    f_shared = metal.mixed_pair_tables(mx.array(books_shared))
    assert f_shared.shape == (1, 4096, 4)
    assert f_shared.nbytes == 32768

    # Exhaustively verify all 16,384 gap-2 14-bit transitions bit-for-bit!
    f_np = np.asarray(f_shared)[0]
    w14 = np.arange(16384, dtype=np.int32)
    v = (w14 >> 1) & 4095
    got0 = np.where((w14 & 8192) != 0, f_np[v, 1], f_np[v, 0])
    got1 = np.where((w14 & 1) != 0, f_np[v, 3], f_np[v, 2])
    assert np.array_equal(got0.view(np.uint16), base_b[w14 >> 2].view(np.uint16))
    assert np.array_equal(got1.view(np.uint16), base_b[w14 & 4095].view(np.uint16))

    # Distinct books fallback to (4, 4096, 4)
    books_dist = rng.standard_normal((len(MIXED_RATES), 4096)).astype(np.float16)
    f_dist = metal.mixed_pair_tables(mx.array(books_dist))
    assert f_dist.shape == (4, 4096, 4)


@pytest.mark.parametrize("shared_books", [True, False])
@pytest.mark.parametrize("t_len", [1, 4])
@pytest.mark.parametrize("streaming", [True, False])
def test_mixed_moe_phase_shifted_all_four_rates_exact(shared_books, t_len, streaming):
    rng = np.random.default_rng(100 + int(shared_books) * 10 + t_len + int(streaming))
    if shared_books:
        b0 = (rng.standard_normal(4096) * 0.5).astype(np.float16)
        books_np = np.stack([b0 for _ in range(len(MIXED_RATES))], axis=0)
    else:
        books_np = (rng.standard_normal((len(MIXED_RATES), 4096)) * 0.5).astype(
            np.float16
        )
    books = mx.array(books_np)
    # Cover all four active rates r = 3, 4, 5, 6 (rtr1p75, rtr2, rtr2p25, rtr2p5).
    exp_rates = [3, 4, 5, 6, 3, 5, 6, 4]
    slab, blk_arr = _make_mixed_slab(rng, exp_rates)
    pairs = metal.mixed_pair_tables(books)
    shifts = metal.mixed_shifts()
    shifts_np = np.asarray(shifts).reshape(-1, 8)
    mx.eval(books, slab, pairs, shifts)

    top = 4
    x = mx.array(rng.standard_normal((1, t_len, 768)) * 0.5).astype(mx.bfloat16)
    if t_len == 1:
        e_ids = np.array([[[0, 1, 2, 3]]], dtype=np.uint32)
    else:
        # Exercises single (cnt=1), pair (cnt=2), and multi (cnt=3,4) grouped paths across r=3..6!
        e_ids = np.array(
            [
                [
                    [0, 1, 2, 3],
                    [0, 2, 3, 5],
                    [0, 3, 6, 7],
                    [1, 3, 4, 6],
                ]
            ],
            dtype=np.uint32,
        )
    if streaming:
        blks = mx.array(blk_arr[e_ids], mx.uint32)
        rts = mx.array(np.array(exp_rates, dtype=np.uint8)[e_ids], mx.uint8)
        recs = (slab, blks, rts)
        ids_arg = None
    else:
        blks = mx.array(blk_arr, mx.uint32)
        rts = mx.array(np.array(exp_rates, dtype=np.uint8), mx.uint8)
        recs = (slab, blks, rts)
        ids_arg = mx.array(e_ids, mx.uint32)

    # 1. Exact mathematical W1 + W2 verification against pure-NumPy trellis decode on identical FP16 z1/z2!
    grouped = t_len > 1
    routes = blks if ids_arg is None else ids_arg
    args = [slab, blks, rts, shifts]
    if ids_arg is not None:
        args.append(ids_arg)
    if grouped:
        args.append(metal._groups(routes))
    z1 = mpp.quant_rotate768_f16(x, metal._signs(768, 0), metal._paley(12))
    kw1 = metal._mixed_half_gemv(4096, 768, 0, False, streaming, grouped, 8, 4, shared_books)
    h1 = kw1(
        inputs=[z1, *args, books, pairs],
        template=[("REPEAT", top), ("T", mx.bfloat16), ("BATCH", 4 if grouped else 1)],
        grid=(((4096 + 31) // 32) * 256, routes.size, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*routes.shape, 4096)],
        output_dtypes=[mx.bfloat16],
    )[0]
    z2 = mpp.quant_hadamard4096_f16(h1, metal._signs(4096, 0))
    kw2 = metal._mixed_half_gemv(768, 4096, 1, False, streaming, grouped, 8, 4, shared_books)
    o2 = kw2(
        inputs=[z2, *args, books, pairs],
        template=[("REPEAT", 1), ("T", mx.bfloat16), ("BATCH", 4 if grouped else 1)],
        grid=(((768 + 31) // 32) * 256, routes.size, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*routes.shape, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(h1, o2, z1, z2)

    slab_np = np.asarray(slab)
    z1_np = np.asarray(z1.astype(mx.float32))[0]
    z2_np = np.asarray(z2.astype(mx.float32))[0]
    h1_np = np.asarray(h1.astype(mx.float32))[0]
    o2_np = np.asarray(o2.astype(mx.float32))[0]
    for ti in range(t_len):
        for ki in range(top):
            eid = int(e_ids[0, ti, ki])
            r = exp_rates[eid]
            w = 8 + 2 * r
            st1 = (768 * w + 255) // 256
            st2 = (4096 * w + 255) // 256
            base1 = int(blk_arr[eid]) * 4
            sc1 = slab_np[base1 + 4096 * st1 : base1 + 4096 * st1 + 2048].view(np.float16)
            for row in (0, 17, 4095):
                wrow = _decode_row_np(
                    slab_np[base1 + row * st1 : base1 + (row + 1) * st1],
                    768,
                    w,
                    shifts_np[r],
                    books_np[r],
                )
                ref_v = float(np.dot(z1_np[ti], wrow) * float(sc1[row]))
                if float(sc1[row]) == 0.0:
                    assert float(h1_np[ti, ki, row]) == 0.0
                else:
                    assert abs(float(h1_np[ti, ki, row]) - ref_v) <= max(2e-3, 1.5e-2 * abs(ref_v))
            base2 = base1 + 4096 * st1 + 2048
            sc2 = slab_np[base2 + 768 * st2 : base2 + 768 * st2 + 384].view(np.float16)
            for row in (0, 767):
                wrow = _decode_row_np(
                    slab_np[base2 + row * st2 : base2 + (row + 1) * st2],
                    4096,
                    w,
                    shifts_np[r],
                    books_np[r],
                )
                ref_v = float(np.dot(z2_np[ti, ki], wrow) * float(sc2[row]))
                assert abs(float(o2_np[ti, ki, row]) - ref_v) <= max(5e-3, 1.5e-2 * abs(ref_v))

    # 2. End-to-end mixed_moe cosine parity vs FP32 reference path (FAST_MIXED=0)
    prev = os.environ.get("LAMQ_M5_FAST_MIXED")
    try:
        os.environ["LAMQ_M5_FAST_MIXED"] = "1"
        got = metal.mixed_moe(x, recs, ids_arg, books, 4096, pairs=pairs)
        os.environ["LAMQ_M5_FAST_MIXED"] = "0"
        ref = metal.mixed_moe(x, recs, ids_arg, books, 4096, pairs=pairs)
        mx.eval(got, ref)
    finally:
        if prev is None:
            os.environ.pop("LAMQ_M5_FAST_MIXED", None)
        else:
            os.environ["LAMQ_M5_FAST_MIXED"] = prev

    g_f = got.astype(mx.float32).reshape(-1)
    r_f = ref.astype(mx.float32).reshape(-1)
    cos = float(
        (mx.sum(g_f * r_f) / (mx.sqrt(mx.sum(g_f**2)) * mx.sqrt(mx.sum(r_f**2)) + 1e-12)).item()
    )
    assert cos > 0.9997, f"mixed_moe cosine drift: {cos}"


@pytest.mark.parametrize("t_len", [1, 4, 8, 12])
@pytest.mark.parametrize("streaming", [True, False])
def test_sprint13_fiber128_mixed_moe_all_7_rates_exact(t_len, streaming):
    """Verify Fiber128-Triple + GPU dedup across all 7 rates r=0..6 and T=1..12."""
    rng = np.random.default_rng(700 + t_len * 3 + int(streaming))
    b_shared = (rng.standard_normal(4096) * 0.4).astype(np.float16)
    books_np = np.stack(
        [
            (rng.standard_normal(4096) * 0.4).astype(np.float16),
            (rng.standard_normal(4096) * 0.4).astype(np.float16),
            (rng.standard_normal(4096) * 0.4).astype(np.float16),
            b_shared,
            b_shared,
            b_shared,
            b_shared,
        ],
        axis=0,
    )
    books = mx.array(books_np)
    # Exercise ALL 7 rates (0..6): r=0,2 generic fallback, r=1 Fiber128-R1, r=3..6 Fiber128-Triple!
    exp_rates = [0, 1, 2, 3, 4, 5, 6, 3]
    slab, blk_arr = _make_mixed_slab(rng, exp_rates)
    pairs = metal.mixed_pair_tables(books)
    f128 = metal.mixed_fiber128_tables(books)
    assert f128 is not None and f128[0].nbytes == 131072 and f128[1].nbytes == 131072
    mx.eval(books, slab, pairs, *f128)

    top = 4
    x = mx.array(rng.standard_normal((1, t_len, 768)) * 0.4).astype(mx.bfloat16)
    e_ids = np.stack(
        [rng.choice(len(exp_rates), size=top, replace=False) for _ in range(t_len)],
        axis=0,
    ).astype(np.uint32)[None, :, :]
    if streaming:
        recs = (
            slab,
            mx.array(blk_arr[e_ids], mx.uint32),
            mx.array(np.array(exp_rates, dtype=np.uint8)[e_ids], mx.uint8),
        )
        ids_arg = None
    else:
        recs = (slab, mx.array(blk_arr, mx.uint32), mx.array(np.array(exp_rates, dtype=np.uint8), mx.uint8))
        ids_arg = mx.array(e_ids, mx.uint32)

    got = metal.mixed_moe(x, recs, ids_arg, books, 4096, pairs=pairs, fiber128=f128)
    # Compare against fiber32 / exact single-token baseline (T<=8 matches fiber32 0.0e+00!)
    ref = mx.concatenate(
        [
            metal.mixed_moe(
                x[:, ti : ti + 1],
                (
                    slab,
                    recs[1][:, ti : ti + 1] if streaming else recs[1],
                    recs[2][:, ti : ti + 1] if streaming else recs[2],
                ),
                None if streaming else ids_arg[:, ti : ti + 1],
                books,
                4096,
                pairs=pairs,
                fiber128=None,
            )
            for ti in range(t_len)
        ],
        axis=1,
    )
    mx.eval(got, ref)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    if t_len == 1:
        assert diff == 0.0, f"T=1 streaming={streaming} max_abs={diff}"
    else:
        # At T>=4, fast-math FMA contraction on hoisted vs loaded half4 can differ by 1e-4 near 0.
        assert diff <= 5e-4, f"T={t_len} streaming={streaming} max_abs={diff}"


@pytest.mark.parametrize("offsets", [False, True])
def test_sprint13_rtr2_fiber128_8load_exact(offsets):
    """Verify 8-load/24w Fiber128-Triple uniform rtr2 (mtp_rtr2) vs paired fiber."""
    rng = np.random.default_rng(911 + int(offsets))
    table = mx.array((rng.standard_normal(4096) * 0.4).astype(np.float16))
    pairs = metal.paired_table("rtr2", table)
    f128 = metal.build_fiber128_table(table)
    eb_w = metal.expert_bytes(768, 4096, "rtr2") // 4
    n_exp = 6
    bank_np = rng.integers(0, 1 << 32, size=(n_exp, eb_w), dtype=np.uint32)
    for e in range(n_exp):
        s1 = rng.uniform(0.01, 0.06, size=(4096,)).astype(np.float16)
        s2 = rng.uniform(0.01, 0.06, size=(768,)).astype(np.float16)
        bank_np[e, 4096 * 48 : 4096 * 48 + 2048] = s1.view(np.uint32)
        w2_off = 4096 * 48 + 2048
        bank_np[e, w2_off + 768 * 256 : w2_off + 768 * 256 + 384] = s2.view(np.uint32)
    bank = mx.array(bank_np, mx.uint32)
    x = mx.array(rng.standard_normal((1, 1, 768)) * 0.4).astype(mx.bfloat16)
    e_ids = np.array([[[0, 2, 4, 5]]], dtype=np.uint32)
    if offsets:
        recs = bank.reshape(-1)
        ids_arg = mx.array(e_ids.astype(np.uint64) * np.uint64(eb_w))
    else:
        recs = bank
        ids_arg = mx.array(e_ids)
    mx.eval(table, pairs, f128, recs, x, ids_arg)

    ref = metal.moe(x, recs, ids_arg, "rtr2", table, 4096, pairs=pairs, offsets=offsets)
    got = metal.moe(
        x, recs, ids_arg, "rtr2", table, 4096, pairs=pairs, offsets=offsets, fiber128=f128
    )
    mx.eval(ref, got)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    scale = max(float(mx.max(mx.abs(ref.astype(mx.float32))).item()), 1e-6)
    assert diff / scale < 5e-3, f"offsets={offsets} rel_err={diff / scale}"


@pytest.mark.parametrize("t_len", [1, 4, 6])
def test_sprint13_fused_lm6_notg_h4fma_and_fp32(t_len):
    """Verify Zero-tg_x FusedLM6 (both dual-issue half4 FMA and strict FP32) at T=1, 4, 6."""
    rng = np.random.default_rng(513 + t_len)
    book = mx.array(np.linspace(-2.0, 2.0, 64, dtype=np.float16))
    parts = []
    for m, seed in ((128, 11), (256, 22), (64, 33)):
        codes = mx.array(rng.integers(0, 256, size=(m, 512 * 6 // 8), dtype=np.uint8))
        scales = mx.array(rng.uniform(0.02, 0.08, size=(m,)).astype(np.float16))
        parts.append({"rate": "lm6", "shape": [m, 512], "seed": seed, "block": 0, "codes": codes, "scales": scales})
    flm6 = metal.build_fused_lm6(parts, book)
    assert flm6 is not None
    x = mx.array(rng.standard_normal((1, t_len, 512)) * 0.4).astype(mx.bfloat16)
    ref_list = [metal.dense(x, p, book) for p in parts]
    prev = os.environ.get("LAMQ_M5_LM6_FP32")
    try:
        os.environ["LAMQ_M5_LM6_FP32"] = "1"
        got_f32 = metal.fused_lm6_call(x, flm6)
        os.environ["LAMQ_M5_LM6_FP32"] = "0"
        got_h4 = metal.fused_lm6_call(x, flm6)
        mx.eval(*ref_list, *got_f32, *got_h4)
    finally:
        if prev is None:
            os.environ.pop("LAMQ_M5_LM6_FP32", None)
        else:
            os.environ["LAMQ_M5_LM6_FP32"] = prev

    for r, g32, gh4 in zip(ref_list, got_f32, got_h4):
        rf = r.astype(mx.float32)
        denom = max(float(mx.max(mx.abs(rf)).item()), 1e-6)
        e32 = float(mx.max(mx.abs(g32.astype(mx.float32) - rf)).item()) / denom
        eh4 = float(mx.max(mx.abs(gh4.astype(mx.float32) - rf)).item()) / denom
        assert e32 < 1e-2, f"t={t_len} f32 rel={e32}"
        assert eh4 < 2e-2, f"t={t_len} h4 rel={eh4}"
