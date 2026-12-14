"""Exercise periodic MoE cache reuse, table packing, and routing on Metal."""
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

from runtime_mlx.common.format_metadata import CUSTOM_RTR_FORMATS, _CANONICAL_PERIODIC_SLABS, rtr_wpr
from runtime_mlx.qwen4.codec import decode_trellis_np
from runtime_mlx.common import dense_stage as ds, moe_stage as ms
from runtime_mlx.legacy.inkling import fast_kernels as fk


def _side_args(formats, seed, cols=128):
    """256 experts with independent codes, scales and layer-specific tables."""
    rng = np.random.default_rng(seed)
    rows = 8
    expert = np.arange(256)
    fmt_index = expert % len(formats)
    fids = np.array([fk.FMT_ID[fmt] for fmt in formats], dtype=np.uint32)[fmt_index]
    slabs, luts, nv = [], {}, None
    for i, fmt in enumerate(formats):
        count = np.count_nonzero(fmt_index == i)
        if fmt == "nvfp4":
            codes = rng.integers(2**32, size=(count, rows, cols // 8), dtype=np.uint32)
            scales = rng.integers(40, 65, size=(count, rows, cols // 16), dtype=np.uint8)
            outer = rng.uniform(0.01, 0.1, count).astype(np.float32)
            nv = (mx.array(codes), mx.array(scales), mx.array(outer))
            continue
        wpr = cols // 16 if fmt == "ht2" else rtr_wpr(cols, fmt)
        codes = rng.integers(2**32, size=(count, rows, wpr), dtype=np.uint32)
        scales = rng.uniform(0.01, 0.1, (count, rows)).astype(np.float16)
        shape = (512, 4) if fmt == "ht2" else (4096,)
        luts[fmt] = mx.array(rng.standard_normal(shape).astype(np.float16))
        slabs.append((fk.FMT_ID[fmt], mx.array(codes), mx.array(scales), None, None))
    # Real packs can omit all unused tables. Their fast_luts entries are small dummies.
    base = fk.build_fast_luts({})
    fast_luts = fk.build_fast_luts(luts, base=base)
    return slabs, mx.array(fids), mx.array(expert // len(formats)), rows, cols, fast_luts, nv


def _inputs(n_slots, cols, x_div):
    # Include experts in the last SIMD group and revisit experts across tokens.
    eids = np.resize(np.arange(248, 256, dtype=np.uint32), n_slots)
    eids[8::3] -= 16
    rng = np.random.default_rng(n_slots)
    shape = ((n_slots + x_div - 1) // x_div, cols)
    x, raw = (mx.array(rng.standard_normal(shape).astype(np.float16)) for _ in range(2))
    return x, mx.array(eids), x_div, raw


def _run(side, inputs, **kwargs):
    x, eids, x_div, raw = inputs
    return np.array(side(x, eids, x_div, x_raw_f16=raw, **kwargs))


def _legacy_side(args):
    # The original generators received just the layer's formats in sorted ID order.
    with patch.object(ms, "_moe_kernel_fids", lambda present, cols: tuple(sorted(present))):
        side = ms.UnifiedMoESide(*args)
    assert side.fids == tuple(sorted(set(args[1].tolist())))
    return side


@pytest.mark.parametrize("slots", [16, 32, 96, 256])
def test_grouped_plan_is_independent_of_projection_formats(slots):
    gu = ms.UnifiedMoESide(*_side_args(("rtr2", "rtr2p5"), 121))
    dn = ms.UnifiedMoESide(*_side_args(("rtr3p5", "rtr3", "rtr2"), 122))
    inputs = _inputs(slots, 128, 1)
    plan = gu.plan_grouped(inputs[1])
    np.testing.assert_array_equal(_run(dn, inputs, plan=plan), _run(dn, inputs))


def test_40_periodic_layers_share_metal_kernels_and_match_legacy(monkeypatch):
    rng = np.random.default_rng(61)
    formats = _CANONICAL_PERIODIC_SLABS
    subsets = [s for n in range(1, len(formats)) for s in combinations(formats, n)
               if CUSTOM_RTR_FORMATS.intersection(s)]
    layouts = [subsets[i] for i in rng.choice(len(subsets), 39, replace=False)] + [formats]
    cases = [_side_args(tuple(rng.permutation(layout)), i) for i, layout in enumerate(layouts)]
    assert len({tuple(sorted(set(args[1].tolist()))) for args in cases}) == 40

    compute = ms._make_unified_moe_kernel
    planner = ms._make_moe_plan_only_kernel
    compute.cache_clear()
    planner.cache_clear()
    objects = {"t1": [], "grouped": [], "planner": []}

    def trace_compute(n, fids, mode, **kwargs):
        kernel = compute(n, fids, mode, **kwargs)
        objects[mode].append(kernel)
        return kernel

    def trace_planner(*args, **kwargs):
        kernel = planner(*args, **kwargs)
        objects["planner"].append(kernel)
        return kernel

    inputs = [_inputs(8, 128, 8), _inputs(32, 128, 1), _inputs(96, 128, 1)]
    canonical = []
    with monkeypatch.context() as trace:
        trace.setattr(ms, "_make_unified_moe_kernel", trace_compute)
        trace.setattr(ms, "_make_moe_plan_only_kernel", trace_planner)
        for args in cases:
            side = ms.UnifiedMoESide(*args)
            canonical.append([_run(side, batch) for batch in inputs])

    for mode, kernels in objects.items():
        assert len(kernels) == (40 if mode == "t1" else 80)
        assert all(kernel is kernels[0] for kernel in kernels)
    assert objects["t1"][0] is not objects["grouped"][0]
    assert (compute.cache_info().currsize, compute.cache_info().hits) == (2, 118)
    assert (planner.cache_info().currsize, planner.cache_info().hits) == (1, 79)

    for args, outputs in zip(cases, canonical):
        legacy = _legacy_side(args)
        for batch, actual in zip(inputs, outputs):
            expected = _run(legacy, batch)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize(("formats", "cols", "expanded"), [
    (("rtr5", "rtr3p5", "rtr2"), 256, True),
    (("rtr2p25", "nvfp4"), 256, True),
    (("rtr2p5", "rtr5", "nvfp4"), 256, True),
    (("rtr2", "rtr3", "rtr4"), 256, False),  # legacy vector-table decoder
    (("rtr1", "ht2", "rtr2p5"), 256, False),
    (("rtr2p5", "rtr2"), 64, True),  # fractional rows still need whole words
])
def test_special_layouts_and_large_grouped_plan(formats, cols, expanded):
    args = _side_args(formats, 99, cols)
    side, legacy = fk.UnifiedMoESide(*args), _legacy_side(args)
    expected = set(formats)
    if expanded:
        expected.update(_CANONICAL_PERIODIC_SLABS)
        if cols == 64:
            expected.difference_update(("rtr2p25", "rtr2p75"))
    assert side.fids == tuple(sorted(fk.FMT_ID[f] for f in expected))
    for n_slots in (8, 96):
        inputs = _inputs(n_slots, cols, 8)
        np.testing.assert_array_equal(_run(side, inputs), _run(legacy, inputs))


@pytest.mark.parametrize("mpp", [False, True], ids=["simdgroup", "metal-performance-primitives"])
def test_sorted_large_prefill_uses_matching_table_offsets(mpp, monkeypatch):
    if mpp and not ds._has_mpp():
        pytest.skip("requires Metal Performance Primitives")
    monkeypatch.setattr(ds, "_has_mpp", lambda: mpp)
    monkeypatch.setattr(ms, "_has_mpp", lambda: mpp)
    args = _side_args(("rtr3p5", "rtr5", "rtr4", "nvfp4"), 271)
    inputs = _inputs(264, 128, 8)
    side, legacy = ms.UnifiedMoESide(*args), _legacy_side(args)
    np.testing.assert_array_equal(_run(side, inputs, sorted_out=True),
                                  _run(legacy, inputs, sorted_out=True))


@pytest.mark.parametrize("x_div", [1, 8])
def test_wide_mpp_prefill_matches_smaller_tiles(x_div):
    if not ds._has_mpp():
        pytest.skip("requires Metal Performance Primitives")
    side = ms.UnifiedMoESide(*_side_args(_CANONICAL_PERIODIC_SLABS, 42))
    x, eids, _, raw = _inputs(8192, side.n_cols, x_div)
    # Exercise repeated hot experts, partial tiles and the highest slot index.
    eids[:256] = mx.arange(256, dtype=mx.uint32)
    full = _run(side, (x, eids, x_div, raw))
    parts = []
    for offset in range(0, 8192, 2048):
        rows = slice(offset // x_div, (offset + 2048) // x_div)
        parts.append(_run(side, (x[rows], eids[offset : offset + 2048], x_div, raw[rows])))
    np.testing.assert_array_equal(full, np.concatenate(parts))


@pytest.mark.parametrize("tokens", [4, 16])
def test_fused_router_plan_matches_internal_plan(tokens):
    side = fk.UnifiedMoESide(*_side_args((*_CANONICAL_PERIODIC_SLABS, "rtr5", "nvfp4"), 17))
    logits = np.random.default_rng(42).standard_normal((tokens, 128)).astype(np.float16)
    expert_formats = side.exp_fid[:128]
    eids, _, gu_plan, dn_plan = fk.sigmoid_top8_norm_and_plan_fast(
        mx.array(logits), mx.zeros(128, mx.float32), 1.0,
        expert_formats, side.fids, expert_formats, side.fids,
    )
    x, _, x_div, raw = _inputs(tokens * 8, side.n_cols, 8)
    inputs = x, eids, x_div, raw
    expected = _run(side, inputs)
    for plan in (gu_plan, dn_plan):
        np.testing.assert_array_equal(_run(side, inputs, plan=plan), expected)


def test_layer_override_changes_only_its_experts():
    formats = ("rtr2p5", "rtr4", "rtr3p5")
    args = _side_args(formats, 771)
    side = fk.UnifiedMoESide(*args)
    inputs = _inputs(8, side.n_cols, 8)
    actual = _run(side, inputs)
    override = "rtr4"
    new_table = -args[5][override]
    new_luts = fk.build_fast_luts({override: new_table}, base=args[5])
    updated = _run(fk.UnifiedMoESide(*args[:5], new_luts), inputs)
    x, eids, _, _ = inputs
    for slot, expert in enumerate(eids.tolist()):
        i = expert % len(formats)
        fmt = formats[i]
        _, codes, scales, _, _ = args[0][i]
        local = expert // len(formats)
        weights = decode_trellis_np(np.array(codes[local]), np.array(scales[local]),
                                    np.array(new_luts[fmt]), side.n_cols, fmt)
        np.testing.assert_allclose(updated[slot], weights @ np.array(x[0], dtype=np.float32),
                                   atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(updated[slot], -actual[slot] if fmt == override else actual[slot])


@pytest.mark.parametrize("mpp", [False, True], ids=["simdgroup", "metal-performance-primitives"])
def test_t1_all_valid_fast_path_matches_sentinel_safe(mpp, monkeypatch):
    if mpp and not ds._has_mpp():
        pytest.skip("requires Metal Performance Primitives")
    monkeypatch.setattr(ds, "_has_mpp", lambda: mpp)
    monkeypatch.setattr(ms, "_has_mpp", lambda: mpp)
    side = ms.UnifiedMoESide(*_side_args(("rtr2p5", "rtr3p5", "rtr4", "nvfp4"), 313))
    inputs = _inputs(8, side.n_cols, 8)
    safe = _run(side, inputs, all_valid=False)
    fast = _run(side, inputs, all_valid=True)
    np.testing.assert_array_equal(fast.view(np.uint32), safe.view(np.uint32))


@pytest.mark.parametrize("n_experts", [10, 32, 64, 128, 256, 300])
@pytest.mark.parametrize("tile_t", [16, 32])
def test_parallel_prefill_unit_planner_matches_reference(n_experts, tile_t):
    rng = np.random.default_rng(500 + n_experts + tile_t)
    fids = (4, 5, 6, 8)
    exp_fid_np = rng.choice(fids, size=n_experts).astype(np.uint32)
    counts = np.where(rng.random(n_experts) < 0.35, 0, rng.integers(1, tile_t * 3 + 5, size=n_experts))
    offsets_np = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
    n_slots = int(offsets_np[-1])

    units_mx, ucnt_mx, _ = ms.plan_moe_prefill_units(
        mx.array(offsets_np), mx.array(exp_fid_np), fids, n_slots, tile_t=tile_t,
    )
    mx.eval(units_mx, ucnt_mx)
    ucnt = int(ucnt_mx.item())
    actual = np.asarray(units_mx, dtype=np.uint32)[: ucnt * 3].reshape(ucnt, 3)

    expected_rows = []
    for fid in fids:
        for e in range(n_experts):
            if int(exp_fid_np[e]) != fid:
                continue
            off0, off1 = int(offsets_np[e]), int(offsets_np[e + 1])
            for b in range(off0, off1, tile_t):
                expected_rows.append((e, b, min(tile_t, off1 - b)))
    expected = np.array(expected_rows, dtype=np.uint32).reshape(-1, 3)
    assert ucnt == len(expected)
    np.testing.assert_array_equal(actual, expected)
