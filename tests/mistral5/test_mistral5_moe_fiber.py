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
