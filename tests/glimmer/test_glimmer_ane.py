"""Run the hardware tests under the M6 GPU lock."""
from __future__ import annotations

import ctypes
from contextlib import closing
from statistics import mean
from time import perf_counter, sleep

import mlx.core as mx
import mlx.nn as nn
import pytest

from runtime_mlx.common.native_metal.loader import LamqPtrView, mx_ptr_view, native_metal_enabled
from runtime_mlx.glimmer import GlimmerLinear
from runtime_mlx.glimmer.native import native_ane as ane
from runtime_mlx.glimmer.native.native_prefill import _Config, _Projection
from runtime_mlx.glimmer.stq_reference import stq_pair1_dequant

H, I, A, D = 6656, 19968, 11008, 4096
SMALL = dict(hidden_size=512, inter_size=1024, ane_channels=512)
RATES = [(n, n, n) for n in (32, 40, 48, 56, 64)] + [(40, 48, 40)]


def _normal(shape, key, dtype=mx.bfloat16):
    return mx.random.normal(shape, key=mx.random.key(key)).astype(dtype)


def _linear(k, n, rate, diag, seed):
    # Sample both halves. MLX randint uses FP32 and cannot sample every uint32 directly.
    halves = mx.random.randint(0, 65536, (n // 32, k // 16, 2, rate), mx.uint16, key=mx.random.key(seed))
    trellis = halves.view(mx.uint32)
    suh = _normal((k,), seed + 1, diag)
    svh = (_normal((n,), seed + 2, mx.float32) * k**-0.5).astype(diag)
    mx.eval(trellis, suh, svh)
    return GlimmerLinear.from_stq_trellis(trellis, suh, svh)


def _weights(h, inter, rates, diag, seed=123):
    return (
        _linear(h, inter, rates[0], diag, seed),
        _linear(h, inter, rates[1], diag, seed + 3),
        _linear(inter, h, rates[2], diag, seed + 6),
    )


def _project(lin, inputs):
    """Keep the dense reference in FP32. GPU matmul can narrow operands on NAX hardware."""
    parts = []
    x = inputs.astype(mx.float32)
    for start in range(0, lin.out_features, 1024):
        rows = lin.trellis[start // 32 : (start + 1024) // 32]
        dense = stq_pair1_dequant(rows, lin.suh, lin.svh[start : start + 1024])
        out = mx.matmul(x, dense.T, stream=mx.cpu)
        mx.eval(out)
        parts.append(out)
    return mx.concatenate(parts, axis=-1)


def _reference(linears, x):
    gate, up, down = linears
    return _project(down, nn.silu(_project(gate, x)) * _project(up, x))


def _parity(actual, ref, threshold=0.999):
    assert actual is not None and actual.shape == ref.shape
    a, b = actual.astype(mx.float32), ref.astype(mx.float32)
    scale = mx.linalg.norm(b)
    cosine = mx.sum(a * b) / (mx.linalg.norm(a) * scale)
    error = mx.linalg.norm(a - b) / scale
    mx.eval(cosine, error)
    # Cosine alone cannot detect a missing scale in the down projection.
    assert cosine.item() > threshold and error.item() < 0.1, (cosine.item(), error.item())
    return cosine.item()


def _fp32_parity(actual, ref):
    assert ref.dtype == mx.float32
    cosine = _parity(actual, ref, 0.9997)
    a = actual.astype(mx.float32)
    row_cos = mx.sum(a * ref, axis=1) / (mx.linalg.norm(a, axis=1) * mx.linalg.norm(ref, axis=1))
    worst = mx.min(row_cos).item()
    assert worst > 0.995, (cosine, worst)
    return cosine, worst


def test_modes(monkeypatch):
    name = "LAMQ_GLIMMER_ANE_PREFILL"
    monkeypatch.delenv(name, raising=False)
    assert ane.ane_prefill_mode() == "auto"
    for mode in ("off", "on", "auto"):
        monkeypatch.setenv(name, mode)
        assert ane.ane_prefill_mode() == mode
        assert ane.ane_prefill_mode("off") == "off"
    with pytest.raises(ValueError):
        ane.ane_prefill_mode("invalid")
    monkeypatch.setenv(name, "off")
    assert ane.get_glimmer_ane_ffn_engine() is None
    with closing(ane.GlimmerAneFfnEngine()) as engine:
        assert not engine.available and not engine.ane_ctx_ptr()
        assert engine.stats()["extra_bytes"] == 0
        for stride in (0, 95, 104, 113):
            with pytest.raises(ValueError, match="stride"):
                engine.set_prefill_proj_stride(stride)
        for timeout in (0, -1, 2001, 1 << 32):
            with pytest.raises(ValueError, match="watchdog_ms"):
                engine.set_fault_mode(0, timeout)
        with pytest.raises(ValueError, match="fault_mode"):
            engine.set_fault_mode(4)
    for invalid in ({"hidden_size": 129}, {"max_rows": 768}, {"ane_channels": I}):
        with pytest.raises(ValueError):
            ane.GlimmerAneFfnEngine(**invalid)


def _on_m6():
    return native_metal_enabled() and mx.metal.is_available() and mx.device_info()["device_name"].startswith("Apple M6")


def test_probe_hardware():
    info = ane.ane_hardware_info()
    print("ANE probe:", info)
    if _on_m6():
        assert info["available"], info["unavailable_reason"]
        assert info["arch_type"].lower() == "h18g"
        assert (info["num_anes"], info["num_ane_cores"]) == (2, 32)
    if info["available"]:
        assert info["has_ane"] and info["num_anes"] > 0 and info["num_ane_cores"] > 0
    else:
        assert info["unavailable_reason"]
        assert ane.get_glimmer_ane_ffn_engine(ane_prefill="auto") is None
        with pytest.raises(RuntimeError):
            ane.GlimmerAneFfnEngine(ane_prefill="on")


@pytest.fixture(scope="module")
def hardware():
    info = ane.ane_hardware_info()
    if not info["available"] and not _on_m6():
        pytest.skip(info["unavailable_reason"])
    assert info["available"], info["unavailable_reason"]


def test_reject_oversized_surface_pool(hardware):
    # The surfaces fit, but the smallest independent replay exceeds the cap.
    oversized = dict(hidden_size=7680, ane_channels=14464)
    with pytest.raises(RuntimeError, match="400 MB"):
        ane.GlimmerAneFfnEngine(ane_prefill="on", **oversized)
    with closing(ane.GlimmerAneFfnEngine(ane_prefill="auto", **oversized)) as engine:
        assert not engine.available and engine.stats()["extra_bytes"] == 0
        assert "400 MB" in engine.unavailable_reason


def test_larger_split_memory(hardware):
    with closing(ane.GlimmerAneFfnEngine(ane_channels=12288, ane_prefill="on")) as engine:
        x = _normal((2048, H), 81)
        linears = _weights(H, I, (40, 40, 48), mx.float16)
        before = engine.stats()
        with engine.session():
            gpu = engine.dispatch_mlp_gpu_only(linears, x)
            split = engine.dispatch_mlp(linears, x)
            _parity(split, gpu)
            stats = engine.stats()
            _assert_pool(before, stats)
            assert stats["dispatches_served"] == 1 and not stats["fallback_count"]
            assert stats["ane_channels"] == 12288
            engine.set_fault_mode(2)
            replay = engine.dispatch_mlp(linears, x)
            assert mx.array_equal(replay.view(mx.uint16), gpu.view(mx.uint16)).item()
            recovered = engine.stats()
            assert recovered["retired"] and recovered["fallback_count"] == 1
            _assert_pool(before, recovered)
            print(f"A=12288 extra bytes: split={stats['extra_bytes']} replay={recovered['extra_bytes']}")


@pytest.fixture(scope="module")
def small(hardware):
    engine = ane.get_glimmer_ane_ffn_engine(**SMALL, ane_prefill="on")
    assert engine is not None and engine.available
    with closing(engine):
        assert engine is ane.get_glimmer_ane_ffn_engine(**SMALL, ane_prefill="auto")
        yield engine


@pytest.mark.parametrize("rates", RATES, ids=lambda rates: "-".join(map(str, rates)))
@pytest.mark.parametrize("diag", [mx.float16, mx.float32], ids=["diag16", "diag32"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_pair1_reference(small, rates, diag, dtype):
    linears = _weights(512, 1024, rates, diag)
    x = _normal((768, 512), 4, dtype)
    ref = _reference(linears, x)
    before = small.stats()
    with small.session():
        for m in (512, 768):
            assert small.can_dispatch(linears, m)
            y = small.dispatch_mlp(linears, x[:m])
            assert y is not None and y.dtype == dtype
            split_cos, _ = _fp32_parity(y, ref[:m])
            gpu_cos, _ = _fp32_parity(small.dispatch_mlp_gpu_only(linears, x[:m]), ref[:m])
            print(f"M={m} split cos={split_cos:.8f} GPU cos={gpu_cos:.8f}")
    after = small.stats()
    assert after["dispatches_served"] == before["dispatches_served"] + 2
    assert after["fallback_count"] == before["fallback_count"] and not after["retired"]


@pytest.mark.parametrize("m", [1, 16, 63, 64, 65, 513, 2047])
def test_fused_row_boundary(small, m):
    # The ANE consumes a full bucket even when Metal pads only to 64 rows.
    linears = _weights(512, 1024, (40, 48, 40), mx.float16)
    x = _normal((m, 512), 45)
    ref = _reference(linears, x)
    before = small.stats()
    gpu = small.dispatch_mlp_gpu_only(linears, x)
    split = small.dispatch_mlp(linears, x)
    _parity(gpu, ref)
    _parity(split, ref)
    _parity(split, gpu)
    assert small.stats()["dispatches_served"] == before["dispatches_served"] + 1


def test_chunking_and_zero_rows(small):
    gate, up, down = _weights(512, 1024, (64, 32, 56), mx.float32)
    linears = (
        GlimmerLinear.from_stq_trellis(gate.trellis, gate.suh.astype(mx.float16), gate.svh),
        GlimmerLinear.from_stq_trellis(up.trellis, up.suh, up.svh.astype(mx.float16)),
        GlimmerLinear.from_stq_trellis(down.trellis, down.suh.astype(mx.float16), down.svh),
    )
    x = mx.concatenate([_normal((2048, 512), 5), mx.zeros((1, 512), mx.bfloat16), _normal((11, 512), 6)])
    before = small.stats()
    y = small.dispatch_mlp(linears, x[None])
    assert y is not None and y.shape == (1, 2060, 512)
    ref = _reference(linears, x)
    _parity(y[0, :2048], ref[:2048])
    assert mx.all(y[0, 2048] == 0).item()
    _parity(y[0, 2049:], ref[2049:])
    assert small.stats()["dispatches_served"] == before["dispatches_served"] + 1
    assert not small.can_dispatch(linears[::-1], 512)
    assert small.dispatch_mlp(linears, x.astype(mx.float32)) is None


def _prefill_hook(engine, linears, args, config, projection):
    # Use the sibling prefill ABI, not the standalone ANE projection layout.
    count = len(linears)
    projections = (projection * count)()
    for i, lin in enumerate(linears):
        k, n = lin.in_features, lin.out_features
        cfg = config(
            lin.n, args.m, k, n, k, n, args.x_is_f16, 0, lin.suh.dtype == mx.float32, lin.svh.dtype == mx.float32, 0,
        )
        projections[i] = projection(cfg, mx_ptr_view(lin.trellis), mx_ptr_view(lin.suh), mx_ptr_view(lin.svh))
        if hasattr(config, "e_base"):
            projections[i].cfg.e_base = 17 + i
            projections[i].third = mx_ptr_view(linears[(i + 1) % count].trellis)
    vp = ctypes.c_void_p
    if count == 3:
        ptr = engine.prefill_hook_ptr()
    else:
        getter = getattr(engine._lib, f"glimmer_ane_prefill_{'qg' if count == 2 else 'linear'}_hook_ptr")
        getter.argtypes, getter.restype = [], vp
        ptr = getter()
    assert ptr
    callback = ctypes.CFUNCTYPE(ctypes.c_int, vp, vp, ctypes.POINTER(type(args)), vp)(ptr)
    return callback(engine._ctx, projections, ctypes.byref(args), engine.ane_ctx_ptr())


def _probe_args():
    return ane._PrefillArgs(
        count=3, m=512, hidden_size=512, inter_size=1024, flags=ane.GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY,
    )


def _probe_hook(engine, linears):
    return _prefill_hook(engine, linears, _probe_args(), _Config, _Projection)


def test_prefill_hook_declines_unknown_layout(small):
    linears = _weights(512, 1024, (32, 64, 56), mx.float16)
    args = _probe_args()
    args.flags |= 2
    assert _prefill_hook(small, linears, args, _Config, _Projection) > 0
    # The C entry point must also reject an unsupported stride before reading the projection array.
    small._lib.glimmer_ane_set_prefill_proj_stride(small.ane_ctx_ptr(), 104)
    try:
        assert _probe_hook(small, linears) > 0
    finally:
        small.set_prefill_proj_stride(ctypes.sizeof(_Projection))
    assert _probe_hook(small, linears) == 0


def _projection_layout(stride):
    # Freeze both layouts independently of the checked-out sibling header.
    class Config(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint32) for name in (
            "kind", "m", "k", "n", "din", "dout", "x_is_f16", "scales_is_f16",
            "suh_is_f32", "svh_is_f32", "file_mask",
        )]
        if stride == 112:
            _fields_.append(("e_base", ctypes.c_uint32))

    class Projection(ctypes.Structure):
        _fields_ = [("cfg", Config), ("weights", LamqPtrView), ("first", LamqPtrView), ("second", LamqPtrView)]
        if stride == 112:
            _fields_.append(("third", LamqPtrView))

    assert ctypes.sizeof(Config) == (48 if stride == 112 else 44)
    assert Projection.weights.offset == 48 and ctypes.sizeof(Projection) == stride
    return Config, Projection


@pytest.mark.parametrize("stride", [96, 112], ids=["1946ee1-96", "121-112"])
def test_prefill_hook_abi(small, stride):
    Config, Projection = _projection_layout(stride)
    assert ctypes.sizeof(ane._PrefillArgs) == 88
    linears = _weights(512, 1024, (40, 48, 40), mx.float32)
    args = _probe_args()
    before = small.stats()
    small.set_prefill_proj_stride(stride)
    try:
        assert _prefill_hook(small, linears, args, Config, Projection) == 0
        assert small.stats()["dispatches_served"] == before["dispatches_served"]

        # Keep both kDLMetal exports alive through the synchronous callback.
        x, y = _normal((513, 512), 115), mx.zeros((514, 512), mx.bfloat16)
        mx.eval(x, y)
        capsules = []
        args.flags = 0
        args.x_mtl_buf, args.x_offset = ane._activation(x, capsules).metal, 512 * 2
        args.y_mtl_buf, args.y_offset = ane._activation(y, capsules).metal, 2 * 512 * 2
        assert args.x_mtl_buf and args.y_mtl_buf
        assert _prefill_hook(small, linears, args, Config, Projection) == 0
        after = small.stats()
        assert after["dispatches_served"] == before["dispatches_served"] + 1
        assert after["fallback_count"] == before["fallback_count"] and not after["retired"]
        assert mx.all(y[:2] == 0).item()
        _parity(y[2:], _reference(linears, x[1:]), 0.999)
        # An unaligned output must not overwrite either guard value.
        guarded = mx.full((512 * 512 + 2,), 7, dtype=mx.bfloat16)
        mx.eval(guarded)
        args.y_mtl_buf, args.y_offset = ane._activation(guarded, capsules).metal, 2
        assert _prefill_hook(small, linears, args, Config, Projection) == 0
        assert guarded[0].item() == guarded[-1].item() == 7
        assert mx.array_equal(guarded[1:-1].reshape(512, 512), y[2:]).item()
        args.wait_value = 1
        assert _prefill_hook(small, linears, args, Config, Projection) > 0
    finally:
        small.set_prefill_proj_stride(ctypes.sizeof(_Projection))


@pytest.mark.parametrize("fault", [1, 2, 3], ids=["watchdog", "eval-failure", "nonfinite"])
def test_circuit_breaker(small, fault):
    linears = _weights(512, 1024, (40, 40, 48), mx.float16)
    x = _normal((512, 512), 114)
    ref = small.dispatch_mlp_gpu_only(linears, x)
    assert _probe_hook(small, linears) == 0
    before = small.stats()
    small.set_fault_mode(fault, watchdog_ms=2000)
    try:
        start = perf_counter()
        out = small.dispatch_mlp(linears, x)
        elapsed = perf_counter() - start
        stats = small.stats()
        print(f"fault={fault} elapsed={elapsed:.4f}s reason={stats['retire_reason']}")
        if fault == 1:
            assert 1.9 <= elapsed < 2.5
        else:
            assert elapsed < 1.9
        assert stats["retired"] and stats["retire_reason"]
        assert stats["fallback_count"] == before["fallback_count"] + 1
        assert stats["watchdog_trips"] == before["watchdog_trips"] + (fault == 1)
        assert stats["nonfinite_trips"] == before["nonfinite_trips"] + (fault == 3)
        assert not small.can_dispatch(linears, 512)
        assert _probe_hook(small, linears) > 0
        assert mx.all(mx.isfinite(out)).item() and mx.array_equal(out.view(mx.uint16), ref.view(mx.uint16)).item()
        _parity(out, ref, 0.998)
        # A retired engine must bypass the injected fault on subsequent calls.
        start = perf_counter()
        assert mx.array_equal(small.dispatch_mlp(linears, x), ref).item()
        assert perf_counter() - start < 1.9
        assert small.stats()["watchdog_trips"] == stats["watchdog_trips"]
    finally:
        small.set_fault_mode(0)
        small.reset_breaker()
    assert _probe_hook(small, linears) == 0
    _parity(small.dispatch_mlp(linears, x), ref)
    assert not small.stats()["retired"]


@pytest.fixture(scope="module")
def full(hardware):
    with closing(ane.GlimmerAneFfnEngine(ane_prefill="on")) as engine:
        assert engine.available
        yield engine, _weights(H, I, (40, 40, 48), mx.float16)


def test_m6_native_bucket_routing(full, attention):
    if not _on_m6():
        pytest.skip("The native crossover depends on M6 throughput")
    engine, linears = full
    qg, o = attention
    before = engine.stats()
    for m in (16, 384, 448, 512, 576, 768, 832, 1024, 1088, 1152, 1280, 2048):
        args = _probe_args()
        args.m, args.hidden_size, args.inter_size = m, H, I
        rc = _prefill_hook(engine, linears, args, _Config, _Projection)
        if m in (16, 384, 576, 768, 1088, 1152):
            assert rc > 0
        else:
            assert rc == 0
    for attn_linears, cutoff in ((qg, 512), (o, 1024)):
        k, n = attn_linears[0].in_features, attn_linears[0].out_features
        for m in (16, 128, 256, 384, 512, 768, 1024, 2048, 2051):
            args = _PrefillAttnArgs(
                count=len(attn_linears), m=m, k=k, n=n,
                flags=ane.GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY,
            )
            rc = _prefill_hook(engine, attn_linears, args, _Config, _Projection)
            if m < cutoff:
                assert rc > 0
            else:
                assert rc == 0
    assert engine.stats() == before


def test_unaligned_prefill_output(full):
    engine, linears = full
    x = _normal((2048, H), 53)
    ref = engine.dispatch_mlp(linears, x)
    y = mx.full((x.size + 2,), 7, dtype=x.dtype)
    mx.eval(y)
    capsules = []
    args = ane._PrefillArgs(
        count=3, m=2048, hidden_size=H, inter_size=I, x_mtl_buf=ane._activation(x, capsules).metal,
        y_mtl_buf=ane._activation(y, capsules).metal, y_offset=2,
    )
    try:
        assert _prefill_hook(engine, linears, args, _Config, _Projection) == 0
        assert y[0].item() == y[-1].item() == 7
        assert mx.array_equal(y[1:-1].reshape(x.shape), ref).item()
        assert engine.stats()["extra_bytes"] <= 300_000_000
    finally:
        engine.suspend_residency()


def test_stability_100(full):
    engine, weights = full
    layers = (weights, _weights(H, I, (40, 48, 40), mx.float32, seed=71))
    x = _normal((2048, H), 64)
    before = engine.stats()
    first_outputs = []
    with engine.session():
        for i in range(100):
            y = engine.dispatch_mlp(layers[i % 2], x)
            assert y is not None and mx.all(mx.isfinite(y)).item(), i
            # Finite but incomplete joins can otherwise hide a late GPU write.
            if i < 2:
                first_outputs.append(y)
            else:
                assert mx.array_equal(y, first_outputs[i % 2]).item(), i
    stats = engine.stats()
    print("100 full FFNs:", stats)
    assert stats["dispatches_served"] - before["dispatches_served"] == 100
    assert stats["fallback_count"] == before["fallback_count"] and not stats["retired"]
    assert (stats["ane_channels"], stats["gpu_channels"]) == (A, I - A)
    assert 3 * H * A <= stats["surface_bytes"] <= 300_000_000


def test_full_shape_parity(full):
    engine, linears = full
    x = _normal((2048, H), 77)
    # Spot-check both sides of every bucket boundary with an independent FP32 reference.
    rows = mx.array([0, 511, 512, 1023, 1024, 2047])
    ref = _reference(linears, x[rows])
    before = engine.stats()
    with engine.session():
        for count, m in enumerate((512, 1024, 2048), start=1):
            gpu = engine.dispatch_mlp_gpu_only(linears, x[:m])
            y = engine.dispatch_mlp(linears, x[:m])
            gpu_cos = _parity(y, gpu, 0.999)
            ref_cos = _parity(y[rows[:2 * count]], ref[:2 * count], 0.999)
            assert mx.array_equal(y, engine.dispatch_mlp(linears, x[:m])).item()
            print(f"M={m} split vs GPU cos={gpu_cos:.8f}, vs FP32 boundary rows cos={ref_cos:.8f}")
    stats = engine.stats()
    assert stats["dispatches_served"] == before["dispatches_served"] + 6
    assert stats["fallback_count"] == before["fallback_count"] and not stats["retired"]
    assert 3 * H * A <= stats["surface_bytes"] <= 300_000_000


@pytest.mark.parametrize("rates", RATES + [(40, 40, 48)], ids=lambda rates: "-".join(map(str, rates)))
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_full_shape_rates(full, rates, dtype):
    engine, weights = full
    linears = weights if rates == (40, 40, 48) else _weights(H, I, rates, mx.float16)
    x = _normal((2048, H), 77, dtype)
    before = engine.stats()
    with engine.session():
        gpu = engine.dispatch_mlp_gpu_only(linears, x)
        y = engine.dispatch_mlp(linears, x)
        stats = engine.stats()
        assert stats["dispatches_served"] == before["dispatches_served"] + 1
        assert stats["fallback_count"] == before["fallback_count"] and not stats["retired"]
        assert stats["surface_bytes"] + stats["scratch_bytes"] == stats["extra_bytes"] <= 300_000_000
    assert engine.stats()["scratch_bytes"] < stats["scratch_bytes"]
    ref = _reference(linears, x)
    split_gpu = _parity(y, gpu)
    split_ref, worst = _fp32_parity(y, ref)
    gpu_ref, _ = _fp32_parity(gpu, ref)
    print(
        f"rates={rates} cos split/GPU={split_gpu:.8f} split/FP32={split_ref:.8f} "
        f"GPU/FP32={gpu_ref:.8f} worst row={worst:.8f}"
    )


_GpuFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_CALLBACK_COOKIE = 0xA6E


class _PrefillAttnArgs(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_uint32) for name in ("layer_idx", "count", "m", "k", "n", "x_is_f16", "flags", "reserved")),
        ("x_mtl_buf", ctypes.c_void_p), ("x_offset", ctypes.c_uint64),
        ("y_mtl_buf", ctypes.c_void_p), ("y_offset", ctypes.c_uint64),
        ("sync_event", ctypes.c_void_p), ("wait_value", ctypes.c_uint64),
        ("signal_value", ctypes.POINTER(ctypes.c_uint64)),
        ("yg_mtl_buf", ctypes.c_void_p), ("yg_offset", ctypes.c_uint64),
        ("gpu_concurrent_fn", _GpuFn), ("gpu_concurrent_ctx", ctypes.c_void_p),
    ]


def _callback(calls, result=0):
    @_GpuFn
    def record(ctx):
        calls.append(ctx)
        return result

    return record


def _attn_weights(rates=(64, 64, 64)):
    q = _linear(H, D, rates[0], mx.float16, 210)
    g = _linear(H, D, rates[1], mx.float32, 213)
    o = _linear(D, H, rates[2], mx.float16 if rates[2] % 16 == 0 else mx.float32, 216)
    return (q, g), (o,)


@pytest.fixture(scope="module")
def attention(full):
    engine, _ = full
    vp = ctypes.c_void_p
    for count, name in ((1, "linear"), (2, "attn_qg")):
        args = [vp, ctypes.POINTER(ane._Projection)] + [ane._Activation] * (1 + count) + [ctypes.c_uint32] * 3
        if count == 2:
            args.extend([_GpuFn, vp])
        for suffix in ("", "_gpu_only"):
            fn = getattr(engine._lib, f"glimmer_ane_{name}_stq{suffix}")
            fn.argtypes, fn.restype = args, ctypes.c_int
    return _attn_weights()


def _attention(engine, linears, x, *, gpu_only=False, callback=None):
    """Exercise the standalone C ABI. The caller owns the weights throughout the session."""
    m = x.shape[0]
    ys = tuple(mx.empty((m, lin.out_features), dtype=x.dtype) for lin in linears)
    mx.eval(x, *ys)
    projections = (ane._Projection * len(linears))()
    for j, lin in enumerate(linears):
        projections[j] = ane._Projection(
            lin.n, lin.in_features, lin.out_features, lin.in_features, lin.out_features,
            lin.suh.dtype == mx.float32, lin.svh.dtype == mx.float32, 0,
            mx_ptr_view(lin.trellis), mx_ptr_view(lin.suh), mx_ptr_view(lin.svh),
        )
    capsules = []
    buffers = [ane._activation(t, capsules) for t in (x, *ys)]
    name, extra = "linear", ()
    if len(linears) == 2:
        name, extra = "attn_qg", (callback or _GpuFn(), _CALLBACK_COOKIE if callback else None)
    fn = getattr(engine._lib, f"glimmer_ane_{name}_stq{'_gpu_only' if gpu_only else ''}")
    rc = fn(engine.ane_ctx_ptr(), projections, *buffers, m, x.dtype == mx.float16, engine._owners is not None, *extra)
    assert rc == 0
    return ys


def _assert_pool(before, stats):
    assert stats["surface_bytes"] == before["surface_bytes"]
    total = stats["scratch_bytes"] + stats["surface_bytes"]
    assert total == stats["extra_bytes"] <= 400_000_000
    if stats["ane_channels"] == A:
        assert total <= 350_000_000


@pytest.mark.parametrize("rates", RATES, ids=lambda rates: "-".join(map(str, rates)))
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_attention_fp32(full, attention, rates, dtype):
    engine, _ = full
    weights = attention if rates == (64, 64, 64) else _attn_weights(rates)
    before = engine.stats()
    calls = []
    callback = _callback(calls)
    with engine.session():
        for linears in weights:
            x = _normal((2048, linears[0].in_features), 179, dtype)
            refs = [_project(lin, x) for lin in linears]
            modes = [(True, None), (False, None)]
            if len(linears) == 2:
                modes.append((False, callback))
            parity = []
            for m in (512, 768, 1024, 2048):
                for gpu, cb in modes:
                    ys = _attention(engine, linears, x[:m], gpu_only=gpu, callback=cb)
                    for y, ref in zip(ys, refs, strict=True):
                        parity.append(_fp32_parity(y, ref[:m]))
                    _assert_pool(before, engine.stats())
            print(
                f"{'Q+G' if len(linears) == 2 else 'O'} min cos={min(p[0] for p in parity):.8f} "
                f"worst row={min(p[1] for p in parity):.8f}"
            )
    stats = engine.stats()
    assert calls == [_CALLBACK_COOKIE] * 4
    assert stats["dispatches_served"] == before["dispatches_served"] + 12
    assert stats["fallback_count"] == before["fallback_count"] and not stats["retired"]


@pytest.mark.parametrize("index", [0, 1], ids=["qg", "o"])
def test_attention_stability_100(full, attention, index):
    engine, _ = full
    linears = attention[index]
    x = _normal((2048, linears[0].in_features), 185)
    before = engine.stats()
    first = {}
    calls = []
    callback = _callback(calls)
    with engine.session():
        for i in range(100):
            overlap = index == 0 and i % 2 == 1
            ys = _attention(engine, linears, x, callback=callback if overlap else None)
            if overlap not in first:
                assert all(mx.all(mx.isfinite(y)).item() for y in ys)
                first[overlap] = ys
            else:
                for y, ref in zip(ys, first[overlap], strict=True):
                    assert mx.array_equal(y.view(mx.uint16), ref.view(mx.uint16)).item(), i
        stats = engine.stats()
        _assert_pool(before, stats)
    assert calls == [_CALLBACK_COOKIE] * (50 if index == 0 else 0)
    assert stats["dispatches_served"] - before["dispatches_served"] == 100
    assert stats["fallback_count"] == before["fallback_count"] and not stats["retired"]


def test_attention_chunked_callback(full, attention):
    # Exercise the short final bucket and submit independent work on the MLX queue.
    engine, _ = full
    qg, _ = attention
    x = _normal((2051, H), 192)
    rows = mx.array([0, 2047, 2048, 2050])
    observed = []

    @_GpuFn
    def concurrent(_ctx):
        sums = mx.sum(x.astype(mx.float32), axis=1, stream=mx.gpu)
        mx.eval(sums)
        observed.append(sums)
        return 0

    before = engine.stats()
    with engine.session():
        outputs = _attention(engine, qg, x, callback=concurrent)
        _assert_pool(before, engine.stats())
    assert len(observed) == 1
    assert mx.array_equal(observed[0], mx.sum(x.astype(mx.float32), axis=1)).item()
    for lin, y in zip(qg, outputs, strict=True):
        _fp32_parity(y[rows], _project(lin, x[rows]))
    assert engine.stats()["dispatches_served"] == before["dispatches_served"] + 1


def test_qg_callback_failure(full, attention):
    engine, _ = full
    qg, _ = attention
    x = _normal((2048, H), 23)
    q, g = (mx.empty((2048, D), dtype=x.dtype) for _ in qg)
    mx.eval(x, q, g)
    capsules, calls = [], []
    signal = ctypes.c_uint64(99)
    args = _PrefillAttnArgs(
        count=2, m=2048, k=H, n=D, x_mtl_buf=ane._activation(x, capsules).metal,
        y_mtl_buf=ane._activation(q, capsules).metal, yg_mtl_buf=ane._activation(g, capsules).metal,
        gpu_concurrent_fn=_callback(calls, result=1), gpu_concurrent_ctx=_CALLBACK_COOKIE,
        signal_value=ctypes.pointer(signal),
    )
    engine.set_prefill_proj_stride(96)
    try:
        out = args.yg_mtl_buf
        args.yg_mtl_buf = args.y_mtl_buf
        assert _prefill_hook(engine, qg, args, *_projection_layout(96)) < 0
        assert not calls and signal.value == 99
        args.yg_mtl_buf = out
        assert _prefill_hook(engine, qg, args, *_projection_layout(96)) < 0
        assert calls == [_CALLBACK_COOKIE]
        assert signal.value == 99
    finally:
        engine.set_prefill_proj_stride(ctypes.sizeof(_Projection))
        _reset_after_callback(engine)
        engine.suspend_residency()


def _reset_after_callback(engine):
    # A fast GPU replay can finish before a late callback releases the shared surfaces.
    engine.set_fault_mode(0)
    deadline = perf_counter() + 2
    while True:
        engine.reset_breaker()
        if not engine.stats()["retired"]:
            return
        assert perf_counter() < deadline, "ANE surfaces still in quarantine"
        sleep(0.005)


@pytest.mark.parametrize("index", [0, 1], ids=["qg", "o"])
@pytest.mark.parametrize("fault", [0, 1, 2, 3], ids=["late-callback", "watchdog", "eval-failure", "nonfinite"])
def test_attention_hook_recovery(full, attention, index, fault):
    engine, _ = full
    linears = attention[index]
    m, k, n = 2048, linears[0].in_features, linears[0].out_features
    x = _normal((m, k), 271, mx.float16)
    guarded = [mx.full((m * n + 2,), 7 + i, dtype=x.dtype) for i in range(len(linears))]
    mx.eval(x, *guarded)
    capsules, calls = [], []
    signal = ctypes.c_uint64(99)
    args = _PrefillAttnArgs(
        count=len(linears), m=m, k=k, n=n, x_is_f16=1, flags=ane.GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY,
        x_mtl_buf=ane._activation(x, capsules).metal, y_mtl_buf=ane._activation(guarded[0], capsules).metal,
        y_offset=2, signal_value=ctypes.pointer(signal),
    )
    assert ctypes.sizeof(args) == 120 and _PrefillAttnArgs.yg_mtl_buf.offset == 88
    callback = None
    if index == 0:
        args.yg_mtl_buf, args.yg_offset = ane._activation(guarded[1], capsules).metal, 2
        callback = _callback(calls)
        args.gpu_concurrent_fn, args.gpu_concurrent_ctx = callback, _CALLBACK_COOKIE
    layout = _projection_layout(112)

    def hook():
        return _prefill_hook(engine, linears, args, *layout)

    def check_outputs(ref):
        for i, (y, target) in enumerate(zip(guarded, ref, strict=True)):
            assert y[0].item() == y[-1].item() == 7 + i
            actual = y[1:-1].reshape(m, n)
            assert mx.array_equal(actual.view(mx.uint16), target.view(mx.uint16)).item()

    engine.set_prefill_proj_stride(112)
    try:
        assert hook() == 0
        args.count += 1
        assert hook() > 0
        args.count -= 1
        args.flags = 0
        assert not calls and signal.value == 99
        ref = _attention(engine, linears, x, gpu_only=True, callback=callback)
        assert calls == ([_CALLBACK_COOKIE] if callback else [])
        calls.clear()
        before = engine.stats()
        # The 1 ms deadline forces a real in-flight request into quarantine.
        engine.set_fault_mode(fault, watchdog_ms=2000 if fault else 1)
        start = perf_counter()
        rc = hook()
        elapsed = perf_counter() - start
        assert rc == 0 and signal.value == 0
        check_outputs(ref)
        stats = engine.stats()
        print(f"Attention fault={fault} elapsed={elapsed:.4f}s reason={stats['retire_reason']}")
        if fault == 1:
            assert 1.9 <= elapsed < 2.5
        else:
            assert elapsed < 1.9
        assert stats["retired"] and stats["retire_reason"]
        assert stats["watchdog_trips"] == before["watchdog_trips"] + (fault in (0, 1))
        assert stats["nonfinite_trips"] == before["nonfinite_trips"] + (fault == 3)
        assert stats["fallback_count"] == before["fallback_count"] + 1
        _assert_pool(before, stats)
        # A failed split must not run K+V twice. A declined hook must not run K+V at all.
        assert hook() > 0
        assert calls == ([_CALLBACK_COOKIE] if callback else [])
        start = perf_counter()
        replay = _attention(engine, linears, x, callback=callback)
        assert perf_counter() - start < 1.9
        check_outputs(replay)
        assert engine.stats()["fallback_count"] == before["fallback_count"] + 2
        assert engine.stats()["watchdog_trips"] == stats["watchdog_trips"]
        _reset_after_callback(engine)
        assert hook() == 0
        assert engine.stats()["dispatches_served"] == before["dispatches_served"] + 1
        check_outputs(_attention(engine, linears, x, callback=callback))
        assert calls == ([_CALLBACK_COOKIE] * 4 if callback else [])
    finally:
        engine.set_fault_mode(0)
        engine.reset_breaker()
        engine.set_prefill_proj_stride(ctypes.sizeof(_Projection))
        engine.suspend_residency()


def _measure(engine, linears, m, label, callback=None):
    warm, layers = 3, 52
    x = _normal((m, linears[0].in_features), 44)
    mx.eval(x)
    before = engine.stats()
    gpu_ms, split_ms, stages = [], [], []
    for gpu_only, times in ((True, gpu_ms), (False, split_ms)):
        for step in range(warm + layers):
            start = perf_counter()
            if len(linears) == 3:
                dispatch = engine.dispatch_mlp_gpu_only if gpu_only else engine.dispatch_mlp
                mx.eval(dispatch(linears, x))
            else:
                mx.eval(*_attention(engine, linears, x, gpu_only=gpu_only, callback=callback))
            elapsed = 1000 * (perf_counter() - start)
            if step >= warm:
                times.append(elapsed)
                if not gpu_only:
                    stages.append(engine.stats())
    stats = engine.stats()
    assert len(split_ms) == len(gpu_ms) == layers
    assert stats["dispatches_served"] == before["dispatches_served"] + warm + layers
    assert stats["fallback_count"] == before["fallback_count"] and not stats["retired"]
    _assert_pool(before, stats)
    if len(linears) == 3:
        assert stats["extra_bytes"] <= 300_000_000
    gpu, split = mean(gpu_ms), mean(split_ms)
    ops = 2 * m * sum(lin.in_features * lin.out_features for lin in linears) / 1e9
    unpack, part, ane_ms, join, total = (
        mean(s[f"last_{stage}_ms"] for s in stages) for stage in ("unpack", "gpu", "ane", "join", "total")
    )
    overlap = part + ane_ms - total
    print(
        f"{label} M={m} layers={layers} GPU={gpu:.5f} ms/L {ops / gpu:.3f} TOPS, "
        f"GPU+ANE={split:.5f} ms/L {ops / split:.3f} TOPS {gpu / split:.4f}x, "
        f"surfaces={stats['surface_bytes']} scratch={stats['scratch_bytes']} extra={stats['extra_bytes']}, "
        f"unpack/GPU/ANE/join={unpack:.4f}/{part:.4f}/{ane_ms:.4f}/{join:.4f} ms, "
        f"overlap margin={overlap:.4f} ms"
    )
    if m == 2048 and len(linears) == 3:
        assert min(unpack, part, ane_ms, join, overlap) > 0
        assert split < gpu
    return gpu, split


def test_m6_gpu_ane_overlap(full, attention):
    """Simulate 52 consecutive layers per path with the same input and weights."""
    if not _on_m6():
        pytest.skip("Throughput comparison requires Apple M6")
    engine, ffn = full
    qg, o = attention
    totals = []
    for label, weights in (("FFN", ffn), ("Q+G", qg), ("O", o)):
        with engine.session():
            samples = {m: _measure(engine, weights, m, label) for m in (128, 256, 512, 1024, 2048)}
            first = next((m for m, (gpu, split) in samples.items() if split < gpu), None)
            print(f"{label} first measured GPU+ANE win M={first}")
            totals.append(samples[2048][1])
    with engine.session():
        _measure(engine, qg, 2048, "Q+G (no-op callback, excludes K+V)", _callback([]))
    # Add the measured #143 costs. Do not assume that the callback hides any K+V work.
    ms = sum(totals) + 4.23 + 1.24 + 1.56
    print(f"Projected M=2048: {ms:.5f} ms/L with serial BF12 K+V, {2048e3 / (52 * ms):.2f} tok/s (52 layers)")


@pytest.mark.parametrize("fault", [0, 1, 2, 3], ids=["late-callback", "watchdog", "eval-failure", "nonfinite"])
def test_full_shape_recovery(full, fault):
    # A real M=2048 request cannot finish in 1 ms. Quarantine its surfaces until the callback completes.
    engine, linears = full
    x = _normal((2048, H), 117)
    with engine.session():
        ref = engine.dispatch_mlp_gpu_only(linears, x)
        before = engine.stats()
        engine.set_fault_mode(fault, watchdog_ms=2000 if fault else 1)
        try:
            for attempt in (1, 2):
                start = perf_counter()
                y = engine.dispatch_mlp(linears, x)
                elapsed = perf_counter() - start
                assert mx.array_equal(y.view(mx.uint16), ref.view(mx.uint16)).item()
                stats = engine.stats()
                assert stats["retired"] and stats["watchdog_trips"] == before["watchdog_trips"] + (fault in (0, 1))
                assert stats["nonfinite_trips"] == before["nonfinite_trips"] + (fault == 3)
                assert stats["fallback_count"] == before["fallback_count"] + attempt
                assert stats["extra_bytes"] <= 300_000_000
                print(f"Full fault={fault} replay={attempt} elapsed={elapsed:.4f}s extra={stats['extra_bytes']}")
                if fault == 1 and attempt == 1:
                    assert 1.9 <= elapsed < 2.5
                else:
                    assert elapsed < 1.9
        finally:
            engine.set_fault_mode(0)
            engine.reset_breaker()
        assert not engine.stats()["retired"]
        _parity(engine.dispatch_mlp(linears, x), ref)
        assert engine.stats()["dispatches_served"] == before["dispatches_served"] + 1
