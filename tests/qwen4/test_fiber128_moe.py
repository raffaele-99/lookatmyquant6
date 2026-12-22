"""Isolated bit-exact tests for Phase 1 `Fiber128-Triple` and periodic multi-weight Qwen4 MoE kernels."""
from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

from runtime_mlx.common.dense_stage import FMT_ID, build_fast_luts, build_fiber128_table
from runtime_mlx.common.format_metadata import _CANONICAL_PERIODIC_SLABS, rtr_wpr
from runtime_mlx.common.moe_stage import UnifiedMoESide, _make_unified_moe_kernel, build_moe_decode_luts
from runtime_mlx.qwen4.codec import decode_trellis_np


def _build_synthetic_side(formats: tuple[str, ...], cols: int, seed: int, *, rows: int = 16):
    rng = np.random.default_rng(seed)
    n_exp = 64
    expert = np.arange(n_exp)
    fmt_idx = expert % len(formats)
    fids = np.array([FMT_ID[f] for f in formats], dtype=np.uint32)[fmt_idx]
    slabs = []
    luts: dict[str, mx.array] = {}
    raw_meta: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for i, fmt in enumerate(formats):
        cnt = int(np.count_nonzero(fmt_idx == i))
        wpr = rtr_wpr(cols, fmt)
        codes = rng.integers(0, 2**32, size=(cnt, rows, wpr), dtype=np.uint32)
        scales = rng.uniform(0.01, 0.1, size=(cnt, rows)).astype(np.float16)
        lut = rng.standard_normal(4096).astype(np.float16)
        luts[fmt] = mx.array(lut)
        raw_meta[fmt] = (codes, scales, lut)
        slabs.append((FMT_ID[fmt], mx.array(codes), mx.array(scales), None, None))
    fast_luts = build_fast_luts(luts)
    locs = (expert // len(formats)).astype(np.uint32)
    return slabs, mx.array(fids), mx.array(locs), rows, cols, fast_luts, formats, raw_meta


@pytest.mark.parametrize("cols", [512, 2048])
@pytest.mark.parametrize("n_slots,x_div", [(8, 8), (32, 8), (64, 8)])
def test_fiber128_all_8_periodic_formats_match_numpy_reference(cols: int, n_slots: int, x_div: int):
    slabs, fids, locs, rows, _, fast_luts, formats, raw_meta = _build_synthetic_side(
        _CANONICAL_PERIODIC_SLABS, cols, seed=100 + cols + n_slots, rows=16
    )
    side = UnifiedMoESide(slabs, fids, locs, rows, cols, fast_luts)
    rng = np.random.default_rng(42 + cols + n_slots)
    n_toks = n_slots // x_div
    x_np = rng.standard_normal((n_toks, cols)).astype(np.float16)
    eids_np = np.resize(np.arange(len(formats) * 2, dtype=np.uint32), n_slots)
    y = np.asarray(side(mx.array(x_np), mx.array(eids_np), x_div, all_valid=True))

    for slot, eid in enumerate(eids_np.tolist()):
        fmt = formats[eid % len(formats)]
        loc = eid // len(formats)
        codes, scales, lut = raw_meta[fmt]
        w = decode_trellis_np(codes[loc], scales[loc], lut.astype(np.float32), cols, fmt)
        ref = w @ x_np[slot // x_div].astype(np.float32)
        np.testing.assert_allclose(y[slot], ref, atol=3e-5, rtol=2e-5)


@pytest.mark.parametrize("cols", [512, 2048])
def test_fiber128_rtr2_rtr3_rtr4_integer_pack_matches_reference(cols: int):
    formats = ("rtr2", "rtr3", "rtr4")
    slabs, fids, locs, rows, _, fast_luts, _, raw_meta = _build_synthetic_side(
        formats, cols, seed=300 + cols, rows=16
    )
    side = UnifiedMoESide(slabs, fids, locs, rows, cols, fast_luts)
    rng = np.random.default_rng(77 + cols)
    for n_slots in (8, 32):
        x_np = rng.standard_normal((n_slots // 8, cols)).astype(np.float16)
        eids_np = np.resize(np.arange(12, dtype=np.uint32), n_slots)
        y = np.asarray(side(mx.array(x_np), mx.array(eids_np), 8, all_valid=True))
        for slot, eid in enumerate(eids_np.tolist()):
            fmt = formats[eid % len(formats)]
            loc = eid // len(formats)
            codes, scales, lut = raw_meta[fmt]
            w = decode_trellis_np(codes[loc], scales[loc], lut.astype(np.float32), cols, fmt)
            ref = w @ x_np[slot // 8].astype(np.float32)
            # Non-periodic integer packs accumulate in FP16 per 16-col chunk, matching existing tolerance.
            np.testing.assert_allclose(y[slot], ref, atol=5e-3, rtol=3e-3)


def test_fiber128_periodic_buffer_shared_and_override_isolated():
    slabs, fids, locs, rows, cols, fast_luts, formats, raw_meta = _build_synthetic_side(
        _CANONICAL_PERIODIC_SLABS, 512, seed=901, rows=8
    )
    side1 = UnifiedMoESide(slabs, fids, locs, rows, cols, fast_luts)
    side2 = UnifiedMoESide(slabs, fids, locs, rows, cols, fast_luts)
    assert side1._lut_args[-1] is side2._lut_args[-1]

    # Overriding one periodic format (rtr2p25) invalidates the cache and updates only rtr2p25 experts.
    override_fmt = "rtr2p25"
    new_lut = -fast_luts[override_fmt]
    overridden = build_fast_luts({override_fmt: new_lut}, base=fast_luts)
    side_ov = UnifiedMoESide(slabs, fids, locs, rows, cols, overridden)
    assert side_ov._lut_args[-1] is not side1._lut_args[-1]

    rng = np.random.default_rng(902)
    x = mx.array(rng.standard_normal((1, 512)).astype(np.float16))
    eids = mx.arange(len(formats), dtype=mx.uint32)
    y1 = np.asarray(side1(x, eids, 8, all_valid=True))
    y2 = np.asarray(side_ov(x, eids, 8, all_valid=True))
    for i, fmt in enumerate(formats):
        if fmt == override_fmt:
            np.testing.assert_array_equal(y2[i], -y1[i])
        else:
            np.testing.assert_array_equal(y2[i], y1[i])
