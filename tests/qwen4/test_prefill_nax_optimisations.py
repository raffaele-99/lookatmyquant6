"""Unit tests for Apple Silicon M5/M6 prefill NAX, L1 LUT, PLE, and HC/MoE fusion optimisations."""
from __future__ import annotations

import json
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

from runtime_mlx.common.dense_stage import FMT_ID, _has_mpp, _u32, build_fast_luts
from runtime_mlx.common.format_metadata import _CANONICAL_PERIODIC_SLABS, rtr_wpr
from runtime_mlx.common.metal_ops import (
    get_qsa_score_nax_bmax_kernel,
    get_qsa_union_bq2_kernel,
    make_sparse_gather_sdpa_kernel,
    make_sparse_gather_sdpa_nax_bq2_kernel,
    make_sparse_gather_sdpa_nax_kernel,
    qsa_score_multi_bmax_kernel,
    qsa_score_multi_kernel,
)
from runtime_mlx.common.moe_stage import UnifiedMoESide, _make_unified_moe_prefill_mpp_kernel
from runtime_mlx.qwen4.codec import PLETableReader, fwht_pow2_np
from runtime_mlx.qwen4.kernels import (
    _q4_hc_combine_norm_k,
    _q4_moe_gather_reduce_hc_combine_norm_k,
    _q4_moe_reduce_hc_combine_norm_k,
    _qsa_sparse_sdpa_fast,
    run_q4_hc_nax,
    run_q4_hc_nax_q8,
)
from runtime_mlx.qwen4.model import _prefill_ranges
from runtime_mlx.qwen4.ops import _hc_q_body_c, _moe_gather_reduce_c


def _build_synthetic_side(formats: tuple[str, ...], cols: int, seed: int, *, rows: int = 32):
    rng = np.random.default_rng(seed)
    n_exp = max(16, len(formats) * 4)
    expert = np.arange(n_exp)
    fmt_idx = expert % len(formats)
    fids = np.array([FMT_ID[f] for f in formats], dtype=np.uint32)[fmt_idx]
    slabs = []
    luts: dict[str, mx.array] = {}
    for i, fmt in enumerate(formats):
        cnt = int(np.count_nonzero(fmt_idx == i))
        wpr = rtr_wpr(cols, fmt)
        codes = rng.integers(0, 2**32, size=(cnt, rows, wpr), dtype=np.uint32)
        scales = rng.uniform(0.01, 0.1, size=(cnt, rows)).astype(np.float16)
        luts[fmt] = mx.array(rng.standard_normal(4096).astype(np.float16))
        slabs.append((FMT_ID[fmt], mx.array(codes), mx.array(scales), None, None))
    fast_luts = build_fast_luts(luts)
    locs = (expert // len(formats)).astype(np.uint32)
    return UnifiedMoESide(slabs, mx.array(fids), mx.array(locs), rows, cols, fast_luts)


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
@pytest.mark.parametrize("cols", [512, 2048])
@pytest.mark.parametrize("formats", [("rtr2", "rtr3", "rtr4"), _CANONICAL_PERIODIC_SLABS])
def test_umoe_mpp_hybrid_scalar_rtr_bit_exact(cols: int, formats: tuple[str, ...]):
    """8 KiB scalar L1 LUTs in `umoe_mpp` match wide pair LUTs bit-for-bit."""
    side = _build_synthetic_side(formats, cols, seed=700 + cols + len(formats), rows=32)
    rng = np.random.default_rng(701 + cols)
    n_tok = 64
    n_slots = n_tok * 8
    x = mx.array(rng.standard_normal((n_tok, cols)).astype(np.float16))
    eids = mx.array(rng.integers(0, side.n_experts, size=(n_slots,), dtype=np.uint32))
    mx.eval(x, eids)

    # Run default hybrid scalar_rtr=True via UnifiedMoESide prefill path
    y_hybrid = side(x, eids, x_div=8, all_valid=True)

    # Run legacy scalar_rtr=False directly with wide _lut_args_mpp
    from runtime_mlx.common.moe_stage import compute_moe_sorted_offsets, plan_moe_prefill_units

    offsets, order = compute_moe_sorted_offsets(eids, side.n_experts)
    units, ucnt, max_u = plan_moe_prefill_units(offsets, side.exp_fid, side.fids, n_slots, tile_t=32)
    m_tile, sg_p = 64, 4
    rblocks = (side.m_rows + m_tile - 1) // m_tile
    k_legacy = _make_unified_moe_prefill_mpp_kernel(
        side.n_cols, side.fids, sorted_in=False, sorted_out=False,
        m_tile=m_tile, tile_t=32, k_tile=32, sg=sg_p, n_rg=side.n_rg, scalar_rtr=False,
    )
    y_legacy = k_legacy(
        inputs=[
            x.reshape(-1), side.codes, side.scales, side._kern_fid,
            side.exp_code_off, side.exp_scale_off, *side._lut_args_mpp,
            units, ucnt, _u32(side.m_rows, 8), order,
        ],
        grid=(max_u * sg_p * 32, rblocks, 1),
        threadgroup=(sg_p * 32, 1, 1),
        output_shapes=[(n_slots, side.m_rows)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(y_hybrid, y_legacy)
    assert mx.array_equal(y_hybrid, y_legacy).item()


def test_ple_parallel_bucket_split_and_nocache_matches_mmap(tmp_path, monkeypatch):
    """Parallel single-bucket splitting and F_NOCACHE cold pread match mmap bit-for-bit."""
    rng = np.random.default_rng(1234)
    block, dim, n_rows = 64, 32, 2048
    bucket_ids = np.zeros(n_rows, dtype=np.uint8)
    offsets = np.arange(0, n_rows, block, dtype="<u4").reshape(-1, 1)
    (tmp_path / "ple_ngram_index.bin").write_bytes(bucket_ids.tobytes() + offsets.tobytes())
    lut = np.linspace(-1, 1, 16, dtype=np.float32)
    codes = rng.integers(0, 16, size=(n_rows, dim), dtype=np.uint8)
    scales = rng.uniform(0.1, 0.4, size=(n_rows, 1)).astype("<f2")
    signs = rng.choice([-1, 1], size=dim).astype(np.float32)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    data = np.concatenate([packed, scales.view(np.uint8)], axis=1).tobytes()
    ref = fwht_pow2_np(lut[codes] * scales) * signs

    meta = {
        "num_rows": n_rows,
        "dim": dim,
        "block_rows": block,
        "n_buckets": 1,
        "buckets": [{"fmt": "lm4", "rows": n_rows, "byte_offset": 0, "row_bytes": dim // 2 + 2}],
    }
    (tmp_path / "ple_ngram_meta.json").write_text(json.dumps(meta))
    (tmp_path / "ple_ngram.bin").write_bytes(data)
    mx.save_safetensors(str(tmp_path / "ple_ngram_meta.safetensors"), {"b0.s_in": mx.array(signs)})

    # Check that a refused read-ahead hint leaves both mappings usable.
    import mmap

    hints = []

    class NoReadAhead(mmap.mmap):
        def madvise(self, advice, *args):
            if advice == mmap.MADV_WILLNEED:
                hints.append(len(self))
                raise OSError("read-ahead unavailable")
            return super().madvise(advice, *args)

    with monkeypatch.context() as patch:
        patch.setattr(mmap, "mmap", NoReadAhead)
        reader = PLETableReader(tmp_path, {"lm4": lut}, 0.0, io_workers=8)
    try:
        # Force bucket 0 into cold F_NOCACHE set to exercise parallel F_NOCACHE pread path (>= 512 unique ids)
        reader._cold_nocache_buckets.add(0)
        ids_large = rng.integers(0, n_rows, size=(1, 1024), dtype=np.int64)
        out_nocache = reader.lookup_rows(ids_large)
        np.testing.assert_array_equal(out_nocache, ref[ids_large])

        assert hints == [bucket_ids.nbytes + offsets.nbytes]

        # Small batch (< 512 unique ids) stays on mmap path
        ids_small = rng.integers(0, n_rows, size=(1, 64), dtype=np.int64)
        out_mmap = reader.lookup_rows(ids_small)
        np.testing.assert_array_equal(out_mmap, ref[ids_small])
    finally:
        reader.close()


@pytest.mark.parametrize("T", [1, 7, 64])
@pytest.mark.parametrize("with_norm", [True, False])
def test_fused_moe_reduce_hc_combine_norm_parity(T: int, with_norm: bool):
    """Fused MoE reduce + HC combine (+ optional norm) handles T=1 constant inputs and matches reference."""
    rng = np.random.default_rng(500 + T + int(with_norm))
    dn_out = mx.array(rng.standard_normal((T * 8, 2048)).astype(np.float32))
    top_w = mx.array(rng.uniform(0.05, 0.25, size=(T, 8)).astype(np.float32))
    sh = mx.array(rng.standard_normal((T, 2048)).astype(np.float32), dtype=mx.bfloat16)
    hyper_in = mx.array(rng.standard_normal((T, 8192)).astype(np.float32), dtype=mx.bfloat16)
    inj = mx.array(rng.uniform(0.5, 1.5, size=(T, 4)).astype(np.float32), dtype=mx.bfloat16)
    norm_w = (
        mx.array(rng.standard_normal((8192,)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        if with_norm
        else mx.zeros((1,), dtype=mx.bfloat16)
    )
    mx.eval(dn_out, top_w, sh, hyper_in, inj, norm_w)

    h_fused, hn_fused = _q4_moe_reduce_hc_combine_norm_k(
        inputs=[dn_out, top_w, sh, hyper_in, inj, norm_w],
        template=[("WITH_NORM", with_norm)],
        grid=(T * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(T, 8192), (T, 8192) if with_norm else (1,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )

    # Reference: FP32 weighted sum -> bf16 + sh -> separate HC combine(+norm)
    red = mx.sum(dn_out.reshape(T, 8, 2048) * top_w[:, :, None], axis=1).astype(mx.bfloat16)
    delta = (red + sh).astype(mx.bfloat16)
    if with_norm:
        h_ref, hn_ref = _q4_hc_combine_norm_k(
            inputs=[hyper_in, delta, inj, norm_w],
            grid=(T * 4 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(T, 8192), (T, 8192)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        mx.eval(h_fused, hn_fused, h_ref, hn_ref)
        assert float(mx.max(mx.abs(h_fused.astype(mx.float32) - h_ref.astype(mx.float32)))) <= 1e-2
        assert float(mx.max(mx.abs(hn_fused.astype(mx.float32) - hn_ref.astype(mx.float32)))) <= 2e-2
    else:
        h_ref = (hyper_in.reshape(T, 4, 2048).astype(mx.float32) + delta[:, None, :].astype(mx.float32) * inj[:, :, None].astype(mx.float32)).astype(mx.bfloat16).reshape(T, 8192)
        mx.eval(h_fused, h_ref)
        assert float(mx.max(mx.abs(h_fused.astype(mx.float32) - h_ref.astype(mx.float32)))) <= 1e-2


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
@pytest.mark.parametrize("bw", [0, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("n", [8, 17, 64])
def test_qsa_score_nax_bmax_matches_scalar(bw: int, n: int):
    """Metal 4 NAX QSA indexer scorer matches scalar scores and block maxima."""
    rng = np.random.default_rng(800 + bw + n)
    width = 1024
    iq = mx.array(rng.standard_normal((1, n, 4, 128)).astype(np.float32), dtype=mx.bfloat16)
    groups = mx.array(rng.standard_normal((1, width, 128)).astype(np.float32), dtype=mx.bfloat16)
    comp = mx.array(np.linspace(128, width - 32, n, dtype=np.int32))
    mx.eval(iq, groups, comp)

    k_nax = get_qsa_score_nax_bmax_kernel()
    bmax_shape = (1, n, width // bw) if bw > 0 else (1,)
    sc_nax, bm_nax = k_nax(
        inputs=[iq, groups, comp, _u32(width, n)],
        template=[("BW", bw)],
        grid=(((width + 63) // 64) * 128, (n + 63) // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n, width), bmax_shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    rows = next((r for r in (4, 3, 2) if n % r == 0), 4)
    grid_s = (((width + 63) // 64) * 128, (n + rows - 1) // rows, 1)
    if bw > 0:
        sc_ref, bm_ref = qsa_score_multi_bmax_kernel(
            inputs=[iq, groups, comp, _u32(width, n)],
            template=[("R", rows), ("PARTIAL", bool(n % rows)), ("BW", bw)],
            grid=grid_s,
            threadgroup=(128, 1, 1),
            output_shapes=[(1, n, width), (1, n, width // bw)],
            output_dtypes=[mx.float32, mx.float32],
        )
        mx.eval(sc_nax, bm_nax, sc_ref, bm_ref)
        finite_b = mx.isfinite(bm_ref)
        assert mx.array_equal(mx.isfinite(bm_nax), finite_b).item()
        assert float(mx.max(mx.where(finite_b, mx.abs(bm_nax - bm_ref), 0.0))) < 1e-4
    else:
        sc_ref = qsa_score_multi_kernel(
            inputs=[iq, groups, comp, _u32(width, n)],
            template=[("R", rows), ("PARTIAL", bool(n % rows))],
            grid=grid_s,
            threadgroup=(128, 1, 1),
            output_shapes=[(1, n, width)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(sc_nax, sc_ref)

    finite_s = mx.isfinite(sc_ref)
    assert mx.array_equal(mx.isfinite(sc_nax), finite_s).item()
    assert float(mx.max(mx.where(finite_s, mx.abs(sc_nax - sc_ref), 0.0))) < 1e-4


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("length", [17, 64])
def test_sparse_gather_sdpa_nax_matches_scalar(bits: int, length: int):
    """Metal 4 NAX 128B-burst sparse-gather SDPA matches scalar kernel across bf16/q4_0/q8_0."""
    rng = np.random.default_rng(900 + bits * 10 + length)
    cap, gs, keep = 4096, 4, 512
    count = (keep + 1) * gs
    q = mx.array(rng.standard_normal((1, 16, length, 256)).astype(np.float32), dtype=mx.bfloat16)
    k_raw = mx.array(rng.standard_normal((1, 2, cap, 256)).astype(np.float32), dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((1, 2, cap, 256)).astype(np.float32), dtype=mx.bfloat16)
    kv_in = [*mx.quantize(k_raw, group_size=32, bits=bits), *mx.quantize(v_raw, group_size=32, bits=bits)] if bits else [k_raw, v_raw]
    gids = mx.array(rng.integers(0, 700, size=(1, length, keep), dtype=np.int32))
    cnts = mx.array(np.arange(3000, 3000 + length, dtype=np.int32).reshape(1, length, 1))
    mx.eval(q, *kv_in, gids, cnts)

    k_ref = make_sparse_gather_sdpa_kernel(bits, split_k=False, group_size=gs)
    k_nax = make_sparse_gather_sdpa_nax_kernel(bits, group_size=gs)
    o_ref = k_ref(
        inputs=[q, *kv_in, gids, cnts, _u32(length, count, cap)],
        grid=(256, length, 2),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 16, length, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]
    o_nax = k_nax(
        inputs=[q, *kv_in, gids, cnts, _u32(length, count, cap)],
        grid=(128, length, 2),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 16, length, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(o_ref, o_nax)
    diff = mx.abs(o_ref.astype(mx.float32) - o_nax.astype(mx.float32))
    assert float(mx.max(diff)) <= 5e-3
    assert float(mx.mean(diff)) <= 5e-4


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
def test_hc_nax_q6_matches_bf16_mixing_on_large_ragged_prefill():
    """Include a one-row tail and all four Q6 injection gates."""
    rng = np.random.default_rng(9906)

    def rand(shape, scale):
        return mx.array(rng.standard_normal(shape, dtype=np.float32) * scale, dtype=mx.bfloat16)

    h = rand((1, 1025, 8192), 0.25)
    down = mx.quantize(rand((260, 8192), 0.05), group_size=64, bits=6)
    up = mx.quantize(rand((8192, 256), 0.05), group_size=64, bits=6)
    expected = _hc_q_body_c(h, *down, *up, 256, 0.25, 4, 2048, 6, 0)
    actual = run_q4_hc_nax(h, *down, *up, bits=6)
    mx.eval(*expected, *actual)
    for got, ref in zip(actual, expected):
        assert got.dtype == ref.dtype == mx.bfloat16
        assert mx.array_equal(got, ref).item()


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
@pytest.mark.parametrize("T", [1, 17, 64, 129])
def test_hc_nax_k64_2launch_matches_mlx_q8_reference(T: int):
    """2-launch K=64 NAX Q8 HC kernel matches MLX quantized_matmul reference across odd and tiled T."""
    rng = np.random.default_rng(1100 + T)
    h_norm = mx.array(rng.standard_normal((1, T, 8192)).astype(np.float32) * 0.25, dtype=mx.bfloat16)
    wd_f = mx.array(rng.standard_normal((260, 8192)).astype(np.float32) * 0.05, dtype=mx.bfloat16)
    wu_f = mx.array(rng.standard_normal((8192, 256)).astype(np.float32) * 0.05, dtype=mx.bfloat16)
    wq_d, sc_d, bi_d = mx.quantize(wd_f, group_size=64, bits=8)
    wq_u, sc_u, bi_u = mx.quantize(wu_f, group_size=64, bits=8)
    mx.eval(h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u)

    mixed, inj = run_q4_hc_nax_q8(h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u)

    # Reference via MLX quantized_matmul
    h2 = h_norm.reshape(T, 8192)
    dn = mx.quantized_matmul(h2, wq_d, sc_d, bi_d, transpose=True, group_size=64, bits=8)
    v_dn = dn.astype(mx.float32) * 0.25
    mix_w = (v_dn[:, :256] * mx.sigmoid(v_dn[:, :256])).astype(mx.bfloat16)
    inj_ref = (2.0 * mx.sigmoid(v_dn[:, 256:])).astype(mx.bfloat16).reshape(1, T, 4)
    up = mx.quantized_matmul(mix_w, wq_u, sc_u, bi_u, transpose=True, group_size=64, bits=8)
    w_mix = mx.sigmoid(up.astype(mx.float32))
    mixed_ref = (mx.sum((w_mix * h2.astype(mx.float32)).reshape(T, 4, 2048), axis=1) * 0.25).astype(mx.bfloat16).reshape(1, T, 2048)
    mx.eval(mixed, inj, mixed_ref, inj_ref)

    assert float(mx.max(mx.abs(mixed.astype(mx.float32) - mixed_ref.astype(mx.float32)))) <= 2e-2
    assert float(mx.max(mx.abs(inj.astype(mx.float32) - inj_ref.astype(mx.float32)))) <= 2e-2


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("length", [17, 64])
def test_sparse_gather_sdpa_nax_bq2_matches_scalar(bits: int, length: int):
    """BQ=2 (MQ=16) exact block-union NAX sparse SDPA matches scalar across bits and odd length."""
    rng = np.random.default_rng(1200 + bits * 10 + length)
    cap, gs, keep = 4096, 4, 512
    count = (keep + 1) * gs
    q = mx.array(rng.standard_normal((1, 16, length, 256)).astype(np.float32), dtype=mx.bfloat16)
    k_raw = mx.array(rng.standard_normal((1, 2, cap, 256)).astype(np.float32), dtype=mx.bfloat16)
    v_raw = mx.array(rng.standard_normal((1, 2, cap, 256)).astype(np.float32), dtype=mx.bfloat16)
    kv_in = [*mx.quantize(k_raw, group_size=32, bits=bits), *mx.quantize(v_raw, group_size=32, bits=bits)] if bits else [k_raw, v_raw]
    # Strictly unique groups per query (as produced by topk/argsort) with ~70% pair overlap
    gids_np = np.empty((1, length, keep), dtype=np.int32)
    base_g = rng.choice(740, size=keep, replace=False)
    for t in range(length):
        if t % 2 == 0:
            base_g = rng.choice(740, size=keep, replace=False)
            gids_np[0, t] = base_g
        else:
            shared = base_g[:358]
            pool = np.setdiff1d(np.arange(740, dtype=np.int32), base_g)
            gids_np[0, t] = np.concatenate([shared, rng.choice(pool, size=keep - 358, replace=False)])
    gids = mx.array(gids_np)
    cnts = mx.array(np.arange(3000, 3000 + length, dtype=np.int32).reshape(1, length, 1))
    mx.eval(q, *kv_in, gids, cnts)

    n_pairs = (length + 1) // 2
    u_pk, u_cnt = get_qsa_union_bq2_kernel()(
        inputs=[gids, cnts, _u32(length, keep, gs, 1024)],
        grid=(n_pairs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_pairs, 1024), (n_pairs,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    o_bq2 = make_sparse_gather_sdpa_nax_bq2_kernel(bits, group_size=gs)(
        inputs=[q, *kv_in, u_pk, u_cnt, cnts, _u32(length, 1024, cap)],
        grid=(128, n_pairs, 2),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 16, length, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]
    o_ref = make_sparse_gather_sdpa_kernel(bits, split_k=False, group_size=gs)(
        inputs=[q, *kv_in, gids, cnts, _u32(length, count, cap)],
        grid=(256, length, 2),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 16, length, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(o_bq2, o_ref)
    diff = mx.abs(o_bq2.astype(mx.float32) - o_ref.astype(mx.float32))
    assert float(mx.max(diff)) <= 5e-3
    assert float(mx.mean(diff)) <= 5e-4


@pytest.mark.skipif(not _has_mpp(), reason="requires Metal 4 MPP (M5/M6)")
def test_qsa_sparse_sdpa_cross_budget_mid_chunk(monkeypatch):
    """Crossing `indexer_budget` mid-chunk flushes slabs cleanly without shape mismatch."""
    rng = np.random.default_rng(1337)
    start, end = 1536, 3072
    length = end - start
    q = mx.array(rng.standard_normal((1, 16, length, 256)).astype(np.float32), dtype=mx.bfloat16)
    iq = mx.array(rng.standard_normal((1, length, 4, 128)).astype(np.float32), dtype=mx.bfloat16)
    groups = mx.array(rng.standard_normal((1, end // 4, 128)).astype(np.float32), dtype=mx.bfloat16)
    k = mx.quantize(mx.array(rng.standard_normal((1, 2, end, 256)).astype(np.float32), dtype=mx.bfloat16), group_size=32, bits=8)
    v = mx.quantize(mx.array(rng.standard_normal((1, 2, end, 256)).astype(np.float32), dtype=mx.bfloat16), group_size=32, bits=8)
    mx.eval(q, iq, groups, *k, *v)

    monkeypatch.setenv("LAMQ_QWEN4_NAX_QSA", "1")
    out_nax = _qsa_sparse_sdpa_fast(q, iq, groups, None, k, v, start=start, end=end, gs=4, budget=2048, bits=8, use_fused_score=True)
    monkeypatch.setenv("LAMQ_QWEN4_NAX_QSA", "0")
    out_ref = _qsa_sparse_sdpa_fast(q, iq, groups, None, k, v, start=start, end=end, gs=4, budget=2048, bits=8, use_fused_score=True)
    mx.eval(out_nax, out_ref)
    diff = mx.abs(out_nax.astype(mx.float32) - out_ref.astype(mx.float32))
    assert float(mx.max(diff)) <= 5e-3
    assert float(mx.mean(diff)) <= 5e-4


@pytest.mark.parametrize("n_waves", [1, 3, 4])
@pytest.mark.parametrize("with_norm", [True, False])
def test_multi_wave_moe_gather_reduce_hc_combine_norm_parity(n_waves: int, with_norm: bool):
    """Multi-wave fused split gather-reduce + HC combine (+ norm) matches concat+gather+hc reference."""
    rng = np.random.default_rng(1400 + n_waves * 10 + int(with_norm))
    N, K, H = 64, 8, 2048
    splits = np.array_split(rng.permutation(N * K), n_waves)
    waves = [mx.array(rng.standard_normal((len(p), H)).astype(np.float32)) for p in splits]
    top_w = mx.array(rng.uniform(0.05, 0.25, size=(N, K)).astype(np.float32))
    sh = mx.array(rng.standard_normal((N, H)).astype(np.float32), dtype=mx.bfloat16)
    hyper_in = mx.array(rng.standard_normal((1, N, 8192)).astype(np.float32), dtype=mx.bfloat16)
    inj = mx.array(rng.uniform(0.5, 1.5, size=(1, N, 4)).astype(np.float32), dtype=mx.bfloat16)
    norm_w = (
        mx.array(rng.standard_normal((8192,)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
        if with_norm
        else mx.zeros((1,), dtype=mx.bfloat16)
    )
    inv_m = np.empty(N * K, dtype=np.uint32)
    for wi, pos in enumerate(splits):
        inv_m[pos] = (np.uint32(wi) << np.uint32(28)) | np.arange(len(pos), dtype=np.uint32)
    dn_bufs = [waves[i] if i < n_waves else waves[0] for i in range(4)]

    pos_all = np.concatenate(splits)
    inv_c = np.empty(N * K, dtype=np.uint32)
    inv_c[pos_all] = np.arange(N * K, dtype=np.uint32)
    mx.eval(*waves, top_w, sh, hyper_in, inj, norm_w)

    h_f, hn_f = _q4_moe_gather_reduce_hc_combine_norm_k(
        inputs=[*dn_bufs, mx.array(inv_m), top_w, sh, hyper_in, inj, norm_w],
        template=[("WITH_NORM", with_norm)],
        grid=(N * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hyper_in.shape, hyper_in.shape if with_norm else (1,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    m_ref = _moe_gather_reduce_c(mx.concatenate(waves), mx.array(inv_c), top_w, sh, N, K, H).reshape(1, N, H)
    if with_norm:
        h_r, hn_r = _q4_hc_combine_norm_k(
            inputs=[hyper_in, m_ref, inj, norm_w],
            grid=(N * 4 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[hyper_in.shape, hyper_in.shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        mx.eval(h_f, hn_f, h_r, hn_r)
        assert float(mx.max(mx.abs(h_f.astype(mx.float32) - h_r.astype(mx.float32)))) <= 2e-2
        assert float(mx.max(mx.abs(hn_f.astype(mx.float32) - hn_r.astype(mx.float32)))) <= 2e-2
    else:
        h_r = (hyper_in.reshape(1, N, 4, 2048).astype(mx.float32) + m_ref[:, :, None, :].astype(mx.float32) * inj[:, :, :, None].astype(mx.float32)).astype(mx.bfloat16).reshape(1, N, 8192)
        mx.eval(h_f, h_r)
        assert float(mx.max(mx.abs(h_f.astype(mx.float32) - h_r.astype(mx.float32)))) <= 2e-2


def test_prefill_ranges_caps_chunk0_when_step_2048():
    """Chunk 0 stays <= 1024 to limit cold PLE stall while interior chunks expand to 2048."""
    assert list(_prefill_ranges(4096, 2048, 256, 2048)) == [(0, 1024), (1024, 2048), (2048, 4096)]
    assert list(_prefill_ranges(6144, 2048, 256, 0)) == [(0, 1024), (1024, 3072), (3072, 5120), (5120, 6144)]


def test_large_prefill_combines_short_sparse_tail():
    assert list(_prefill_ranges(4032, 2048, 256, 2048)) == [(0, 1024), (1024, 2048), (2048, 4032)]
    assert list(_prefill_ranges(4044, 2048, 256, -1)) == [(0, 1024), (1024, 3072), (3072, 4044)]
    assert list(_prefill_ranges(2176, 2048, 256, 2048)) == [(0, 1024), (1024, 2048), (2048, 2176)]
