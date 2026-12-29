"""Glimmer prefill and long-context tests. Run the live benchmark under the M6 GPU lock."""
from __future__ import annotations

import ctypes
import gc
import json
import subprocess
import sys
import weakref
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from runtime_mlx.common.native_metal.loader import mx_ptr_view
from runtime_mlx.common.safetensors_stream import atomic_write_staged_safetensors, stage_mlx_streaming
from runtime_mlx.common.weight_codecs import bf12_exact_matmul, encode_bf12_exact, try_encode_zp16
from runtime_mlx.glimmer import (
    GLIMMER_BUNDLE_FORMAT,
    GLIMMER_MANIFEST_FILE,
    GlimmerConfig,
    GlimmerKVCache,
    GlimmerLinear,
    GlimmerModel,
    load_glimmer_model,
    normalize_glimmer_kv_mode,
)
from runtime_mlx.glimmer import model as glimmer
from runtime_mlx.glimmer.generate import GlimmerGenerator, InferenceCancelled
from runtime_mlx.glimmer.native.native_prefill import get_glimmer_int8_prefill_engine, int8_prefill_enabled


def _normal(shape, seed, dtype=mx.bfloat16):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def _pair1(din, dout, n, dtype):
    k, d = ((size + 127) // 128 * 128 for size in (din, dout))
    shape = (d // 32, k // 16, 2, n // 2)
    words = np.random.default_rng(n).integers(1 << 32, size=shape, dtype=np.uint32)
    return mx.array(words), _normal((k,), 11, dtype), _normal((d,), 12, dtype)


def _errors(actual, reference):
    assert actual.shape == reference.shape
    y, ref = actual.astype(mx.float32), reference.astype(mx.float32)
    ref_norm = mx.linalg.norm(ref)
    cosine = mx.sum(y * ref) / (mx.linalg.norm(y) * ref_norm)
    rel_l2 = mx.linalg.norm(y - ref) / ref_norm
    mx.eval(cosine, rel_l2)
    return cosine.item(), rel_l2.item()


@pytest.fixture(scope="module")
def engine():
    if not int8_prefill_enabled():
        pytest.skip("Requires enabled Metal 4 NAX prefill")
    native = get_glimmer_int8_prefill_engine()
    assert native is not None
    return native


def _check_int8(engine, linear, dense, dtype):
    for m in (64, 97, 256, 512):
        x = _normal((1, m, linear.in_features), m, dtype)
        y = engine.dispatch_linear(linear, x)
        assert y is not None and y.dtype == x.dtype
        cosine, rel_l2 = _errors(y, x.astype(mx.float32) @ dense.T)
        assert cosine > 0.998 and rel_l2 < 0.02, (m, cosine, rel_l2)
        if m == 64:
            # This must reach the same engine, not the exact MLX fallback.
            assert mx.array_equal(linear(x), y).item()


def test_bf12_escape_bits(engine):
    # Identity exposes every reconstructed weight, including CSR escapes.
    w = _normal((821, 512), 60)
    w[:, 0] = 2.0**-60
    mat = encode_bf12_exact(w)
    assert mat is not None and mat.n_esc >= w.shape[0]
    y = engine.linear_bf12(mx.eye(512, dtype=mx.bfloat16), mat)
    assert mx.array_equal(y.view(mx.uint16), w.T.view(mx.uint16)).item()


@pytest.mark.parametrize("m,k,n", [(97, 6656, 256), (512, 6656, 256), (97, 520, 1027)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_bf12_projection(engine, m, k, n, dtype):
    mat = encode_bf12_exact(_normal((n, k), 61))
    assert mat is not None
    x = _normal((1, m, k), 62, dtype)
    actual = engine.dispatch_linear(GlimmerLinear.from_bf12(mat), x)
    assert actual is not None and actual.dtype == dtype
    cosine, rel_l2 = _errors(actual, bf12_exact_matmul(x, mat))
    print(f"BF12 {dtype} {m}x{k}x{n}: cosine={cosine:.8f}, rel_l2={rel_l2:.6g}")
    assert cosine > 0.99999
    assert engine.scratch_bytes <= 20_000_000


@pytest.mark.parametrize("m", [97, 177, 512])
def test_mixed_bf12_qkvg(engine, m):
    x = _normal((1, m, 6656), 63)
    q, gate = (GlimmerLinear.from_stq_trellis(*_pair1(6656, 4096, rate, mx.float16)) for rate in (48, 64))
    k, v = (encode_bf12_exact(_normal((256, 6656), seed)) for seed in (64, 65))
    assert k is not None and v is not None
    linears = (q, GlimmerLinear.from_bf12(k), GlimmerLinear.from_bf12(v), gate)
    ref = (q(x), bf12_exact_matmul(x, k), bf12_exact_matmul(x, v), gate(x))
    with engine.session():
        actual = engine.dispatch_multi_linear(linears, x)
        assert actual is not None and len(engine._owners) == 14
        for y, expected in zip(actual, ref, strict=True):
            assert _errors(y, expected)[0] > 0.9999
    assert engine.scratch_bytes <= 20_000_000


@pytest.mark.parametrize("n", [32, 40, 48, 56, 64])
@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_int8_pair1_unpadded(engine, n, dtype):
    args = _pair1(499, 317, n, dtype)
    linear = GlimmerLinear.from_stq_trellis(*args, in_features=499, out_features=317)
    assert linear.n == n and linear.bits == n / 16
    dense = glimmer.stq_pair1_dequant(*args, in_features=499, out_features=317)
    _check_int8(engine, linear, dense, mx.bfloat16)


@pytest.mark.parametrize("rate", [32, 40, 48, 56, 64])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("suh_dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("svh_dtype", [mx.float16, mx.float32])
def test_short_pair1_fp32(engine, rate, dtype, suh_dtype, svh_dtype):
    # Exercise independent diagonal formats and partial input, output and row tiles.
    din, dout = 637, 381
    words, suh, svh = _pair1(din, dout, rate, mx.float32)
    linear = GlimmerLinear.from_stq_trellis(
        words, suh.astype(suh_dtype), svh.astype(svh_dtype), in_features=din, out_features=dout,
    )
    dense = linear.stq.dequantize_weight(dtype=mx.float32)
    for m in (64, 128, 177, 256):
        x = _normal((1, m, din), m, dtype)
        out = engine.dispatch_linear(linear, x)
        assert out is not None and out.dtype == dtype
        cosine, rel_l2 = _errors(out, x.astype(mx.float32) @ dense.T)
        assert cosine >= 0.9999, (m, cosine, rel_l2)


@pytest.mark.parametrize("bits", [3, 4])
def test_pair1_encoder_and_mlx_fallback(bits):
    weights = glimmer.encode_stq_pair1(_normal((115, 123), 16), bits=bits)
    assert set(weights) == {"trellis", "suh", "svh"}
    assert weights["trellis"].shape == (4, 8, 2, bits * 8)
    linear = GlimmerLinear.from_stq_trellis(**weights, in_features=123, out_features=115)
    x = _normal((1, 3, 123), 17, mx.float32)
    dense = glimmer.stq_pair1_dequant(**weights, in_features=123, out_features=115)
    assert _errors(linear(x), x @ dense.T)[1] < 0.002


@pytest.mark.parametrize("bits", [4, 5, 6])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_int8_affine_and_zp16(engine, bits, dtype):
    weight = _normal((317, 512), 15, dtype)
    packed = mx.quantize(weight, group_size=64, bits=bits)
    dense = mx.dequantize(*packed, group_size=64, bits=bits, dtype=mx.float32)
    _check_int8(engine, GlimmerLinear.from_affine(*packed, bits=bits), dense, dtype)
    if bits == 4 and dtype == mx.bfloat16:
        zp = try_encode_zp16(*packed[1:])
        assert zp is not None
        _check_int8(engine, GlimmerLinear.from_zp16(packed[0], zp), dense, dtype)


def test_multi_linear_session_cleanup(engine):
    x = _normal((1, 97, 512), 19)
    linears = tuple(
        GlimmerLinear.from_stq_trellis(*_pair1(512, n, rate, mx.float16))
        for n, rate in ((512, 48), (128, 32), (128, 40), (512, 64))
    )
    ref = tuple(lin(x) for lin in linears)
    with pytest.raises(RuntimeError, match="cancelled"), engine.session():
        for _ in range(2):
            got = engine.dispatch_multi_linear(linears, x)
            assert got is not None
            assert all(mx.array_equal(y, r).item() for y, r in zip(got, ref, strict=True))
            assert len(engine._owners) == 12
            mx.clear_cache()
        engine.suspend_residency()
        assert not engine._owners
        assert engine.dispatch_multi_linear(linears, x) is not None
        raise RuntimeError("cancelled")
    assert engine._owners is None
    assert mx.array_equal(linears[0](x), ref[0]).item()
    assert engine.dispatch_multi_linear((*linears[:3], GlimmerLinear(512, 512)), x) is None


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("stq", [False, True])
def test_mlp_swiglu_tail(engine, packed, stq):
    h, inter = (255, 381) if stq else (256, 384)

    def linear(din, dout, seed):
        if stq:
            args = _pair1(din, dout, 48, mx.float32)
            return GlimmerLinear.from_stq_trellis(*args, in_features=din, out_features=dout)
        w = _normal((dout, din), seed, mx.float16) * 0.02
        return GlimmerLinear.from_affine(*mx.quantize(w, group_size=64, bits=4), bits=4)

    x = _normal((1, 97, h), 20, mx.bfloat16 if stq else mx.float16)
    down = linear(inter, h, 21)
    if packed:
        linears = (linear(h, inter * 2, 22), down)
        gate, up = mx.split(linears[0](x), 2, axis=-1)
    else:
        linears = (linear(h, inter, 22), linear(h, inter, 23), down)
        gate, up = linears[0](x), linears[1](x)
    ref = down(nn.silu(gate) * up)
    out = engine.dispatch_mlp(linears, x)
    assert out is not None and out.dtype == x.dtype
    assert _errors(out, ref)[0] > 0.998


class _AneArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "layer_idx", "count", "m", "hidden_size", "inter_size", "x_is_f16", "flags", "reserved",
    )] + [
        ("x_mtl_buf", ctypes.c_void_p), ("x_offset", ctypes.c_uint64),
        ("y_mtl_buf", ctypes.c_void_p), ("y_offset", ctypes.c_uint64),
        ("sync_event", ctypes.c_void_p), ("wait_value", ctypes.c_uint64),
        ("signal_value", ctypes.POINTER(ctypes.c_uint64)),
    ]


_AneCallback = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_AneArgs), ctypes.c_void_p,
)


@pytest.mark.parametrize("accept_probe", [False, True])
def test_ane_ffn_fallback(engine, accept_probe):
    calls = []

    @_AneCallback
    def callback(ctx, proj, args, data):
        a = args.contents
        calls.append((a.flags, ctx, data, a.count, a.m, a.hidden_size, a.inter_size, a.x_is_f16,
                      bool(proj and a.x_mtl_buf and a.y_mtl_buf and a.sync_event and a.signal_value)))
        return 0 if a.flags and accept_probe else 1

    x = _normal((97, 128), 29)
    layers = tuple(GlimmerLinear.from_stq_trellis(*_pair1(k, n, 48, mx.float16))
                   for k, n in ((128, 512), (256, 128)))
    expected = engine.dispatch_mlp(layers, x)
    register = engine._lib.glimmer_prefill_set_ane_ffn_fn
    register(engine._ctx, callback, 71)
    try:
        actual = engine.dispatch_mlp(layers, x)
    finally:
        register(engine._ctx, None, None)
    assert mx.array_equal(actual, expected).item()
    assert mx.array_equal(engine.dispatch_mlp(layers, x), expected).item()
    flags = [1, 0] if accept_probe else [1]
    assert calls == [(f, engine._ctx, 71, 2, 97, 128, 256, 0, True) for f in flags]


def test_full_stq_mlp_cosine(engine):
    h, inter = 6656, 19968
    gate = GlimmerLinear.from_stq_trellis(*_pair1(h, inter, 48, mx.float16))
    up = GlimmerLinear.from_stq_trellis(*_pair1(h, inter, 64, mx.float16))
    down = GlimmerLinear.from_stq_trellis(*_pair1(inter, h, 48, mx.float16))
    x = _normal((1, 512, h), 25)
    ref = down(nn.silu(gate(x)) * up(x))
    with engine.session():
        out = engine.dispatch_mlp((gate, up, down), x)
        assert out is not None and _errors(out, ref)[0] > 0.998
    assert engine.scratch_bytes <= 20_000_000


@pytest.mark.parametrize("m", [64, 97, 177, 256, 384, 512, 1024, 2048])
def test_stq_mlp_row_scheduling(engine, m):
    h, inter = 6656, 19968
    gate = GlimmerLinear.from_stq_trellis(*_pair1(h, inter, 48, mx.float16))
    up = GlimmerLinear.from_stq_trellis(*_pair1(h, inter, 64, mx.float16))
    down = GlimmerLinear.from_stq_trellis(*_pair1(inter, h, 48, mx.float16))
    # Unit-variance synthetic weights need fan-in scaling for the FP16 reference.
    x = _normal((1, m, h), 25) * h**-0.5
    ref = down.stq(nn.silu(gate.stq(x)) * up.stq(x))
    mx.eval(ref)
    samples = []
    with engine.session():
        for _ in range(7):
            out = engine.dispatch_mlp((gate, up, down), x)
            samples.append(engine.last_gpu_ms)
    assert out is not None
    cosine, _ = _errors(out, ref)
    ms = median(samples[2:])
    tops = 6 * m * h * inter / (ms * 1e9)
    print(f"M={m} MLP: {ms:.4f} ms, {tops:.3f} TOPS, cosine={cosine:.8f}, scratch={engine.scratch_bytes}")
    assert cosine > 0.998
    if m <= 512:
        assert engine.scratch_bytes <= 20_000_000
    if mx.device_info()["device_name"].startswith("Apple M6"):
        # Repeated 64-row sweeps cannot sustain the larger batches' throughput.
        assert tops > min(0.055 * m, 18.0)


def test_full_stq_packed_gate_up_padding(engine):
    h, inter = 6655, 19965
    gu = GlimmerLinear.from_stq_trellis(*_pair1(h, 2 * inter, 48, mx.float16),
                                        in_features=h, out_features=2 * inter)
    down = GlimmerLinear.from_stq_trellis(*_pair1(inter, h, 40, mx.float32),
                                          in_features=inter, out_features=h)
    x = _normal((512, h), 27) * h**-0.5
    gate, up = mx.split(gu.stq(x), 2, axis=-1)
    ref = down.stq(nn.silu(gate) * up)
    out = engine.dispatch_mlp((gu, down), x)
    assert out is not None and _errors(out, ref)[0] > 0.998
    assert engine.scratch_bytes <= 20_000_000


def _measure_prefill(engine, din, dout):
    """Use the steady-state median after ten warm-ups on each implementation's queue."""
    x = _normal((512, din), 23)
    weight = _normal((dout, din), 24)
    q4 = mx.quantize(weight, group_size=64, bits=4)
    zp = try_encode_zp16(*q4[1:])
    assert zp is not None
    stq3, stq4 = (_pair1(din, dout, rate, mx.float16) for rate in (48, 64))
    mx.eval(x, weight, q4, stq3, stq4)
    mx.synchronize()
    ops = {
        "MLX BF16": lambda: x @ weight.T,
        "MLX Q4": lambda: mx.quantized_matmul(x, *q4, group_size=64, bits=4),
        "STQ-3b": lambda: engine.linear_stq(x, *stq3),
        "STQ-4b": lambda: engine.linear_stq(x, *stq4),
        "Q4_G64": lambda: engine.linear_q4_g64(x, *q4),
        "ZP16": lambda: engine.linear_zp16(x, q4[0], zp),
    }
    times = {}
    for name, run in ops.items():
        samples = []
        for _ in range(31):
            start = perf_counter()
            mx.eval(run())
            ms = (perf_counter() - start) * 1000 if name.startswith("MLX") else engine.last_gpu_ms
            samples.append(ms)
        times[name] = median(samples[10:])
    return times


def test_m6_full_shape_prefill_throughput(engine):
    if not mx.device_info()["device_name"].startswith("Apple M6"):
        pytest.skip("Throughput budgets apply to M6")
    print("\nM=512  native queue / synchronised MLX median")
    print("  dout x din    projection      ms      TOPS    vs BF16    vs Q4")
    failures = []
    totals: dict[str, float] = {}
    for din, dout in ((6656, 19968), (19968, 6656)):
        times = _measure_prefill(engine, din, dout)
        for name, ms in times.items():
            totals[name] = totals.get(name, 0.0) + ms
            tops = 2 * 512 * din * dout / (ms * 1e9)
            bf16, q4 = times["MLX BF16"] / ms, times["MLX Q4"] / ms
            print(f"{dout:6} x {din:<6} {name:10} {ms:8.4f} {tops:8.3f} {bf16:9.3f}x {q4:7.3f}x")
            if not name.startswith("MLX") and (tops < 25.0 or bf16 < 1.45):
                failures.append((din, dout, name, tops, bf16))
    for name, ms in totals.items():
        if not name.startswith("MLX") and totals["MLX BF16"] / ms < 1.50:
            failures.append(("mlp_combined", name, totals["MLX BF16"] / ms))
    print(f"Native scratch: {engine.scratch_bytes:,} bytes")
    assert not failures, failures
    assert engine.scratch_bytes <= 20_000_000


def _packed_qkv(bits, length, q_len, dtype):
    q = _normal((1, 32, q_len, 128), 31, dtype)
    k, v = (mx.quantize(_normal((1, 2, length, 128), seed, dtype), group_size=32, bits=bits)
            for seed in (32, 33))
    mx.eval(q, k, v)
    return q, k, v


@pytest.mark.parametrize("bits", [4, 8])
def test_tiled_sdpa_dense_parity(bits):
    # One extra query crosses a key tile boundary and exercises the causal horizon.
    length, q_len = 2048, 513
    q, k, v = _packed_qkv(bits, length, q_len, mx.float32)
    scale = 128**-0.5
    got = glimmer._quantized_sdpa(q, k, v, scale=scale, mask="causal", bits=bits)
    keys, values = (mx.dequantize(*p, group_size=32, bits=bits) for p in (k, v))
    scores = (q.reshape(1, 2, -1, 128) @ keys.swapaxes(-1, -2)) * scale
    causal = mx.arange(length) <= mx.arange(length - q_len, length)[:, None]
    scores = mx.where(causal, scores.reshape(1, 32, q_len, length), -mx.inf)
    probs = mx.softmax(scores, axis=-1, precise=True).reshape(1, 2, -1, length)
    ref = (probs @ values).reshape(q.shape)
    assert got.dtype == q.dtype
    cosine, rel_l2 = _errors(got, ref)
    print(f"q{bits}_0  2048 dense parity: cosine={cosine:.8f}, rel_l2={rel_l2:.6g}")
    assert cosine > 0.999999 and rel_l2 < 0.001
    assert mx.max(mx.abs(got - ref)).item() < 5e-4


@pytest.mark.parametrize("bits", [4, 8])
def test_tiled_sdpa_partial_flash_tiles(bits):
    q, k, v = _packed_qkv(bits, 16401, 77, mx.bfloat16)
    dense = [mx.dequantize(*parts, group_size=32, bits=bits) for parts in (k, v)]
    for mask in ("causal", None):
        out = glimmer._quantized_sdpa(q, k, v, scale=128**-0.5, mask=mask, bits=bits)
        ref = mx.fast.scaled_dot_product_attention(q, *dense, scale=128**-0.5, mask=mask)
        assert _errors(out, ref)[0] > 0.9999


@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_native_flash_global_windows(engine, bits, dtype):
    # The causal frontier straddles a window boundary. Preserve the stride of both KV heads.
    length, capacity, m = 16401, 16512, 77
    q = _normal((1, m, 32, 128), 34, dtype).transpose(0, 2, 1, 3)
    gate = _normal((m, 4096), 35, dtype)
    k, v = (_normal((1, 2, capacity, 128), seed, dtype) for seed in (36, 37))
    q[:, :16] = 0
    k[:, :1] = 0
    v[:, :1, :16384] = 0
    if bits:
        kv = [tuple(x[:, :, :length] for x in mx.quantize(a, group_size=32, bits=bits)) for a in (k, v)]
        dense = [mx.dequantize(*parts, group_size=32, bits=bits) for parts in kv]
    else:
        kv = dense = [a[:, :, :length] for a in (k, v)]
    got = engine.flash_attention(q, *kv, bits=bits, gate=gate)
    ref = mx.fast.scaled_dot_product_attention(q, *dense, scale=128**-0.5, mask="causal")
    ref = ref.transpose(0, 2, 1, 3).reshape(gate.shape) * mx.sigmoid(gate)
    assert got.dtype == dtype and _errors(got, ref)[0] > 0.9999
    assert mx.all(got[:-17, :2048] == 0).item()
    assert engine.scratch_bytes <= 20_000_000


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("length", [32768, 262144])
def test_tiled_sdpa_long_context_peak(bits, length):
    if length > 32768 and not getattr(mx.metal, "is_nax_available", lambda: False)():
        pytest.skip("Full-context Flash SDPA needs Metal NAX")
    q, k, v = _packed_qkv(bits, length, 512, mx.bfloat16)
    mx.synchronize()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    out = glimmer._quantized_sdpa(q, k, v, scale=128**-0.5, mask="causal", bits=bits)
    mx.eval(out)
    delta = mx.get_peak_memory() - baseline
    print(f"q{bits}_0  {length // 1024}K x 512 peak delta: {delta:,} bytes")
    assert 0 < delta < 64_000_000
    assert out.shape == q.shape and out.dtype == q.dtype
    assert mx.all(mx.isfinite(out)).item()
    if int8_prefill_enabled():
        assert get_glimmer_int8_prefill_engine().scratch_bytes <= 20_000_000


def _decode(layer):
    # Deliberately cut across the 32-token offset groups.
    tiles = []
    cursor = 0
    for k, v, start, end in layer.iter_kv_tiles(tile_size=173):
        assert start == cursor and 0 < end - start <= 173
        assert k.shape == v.shape == (1, 2, end - start, layer.hd)
        assert k.dtype == v.dtype == mx.bfloat16
        tiles.append((k, v))
        cursor = end
    assert cursor == len(layer)
    result = tuple(mx.concatenate(items, axis=2) for items in zip(*tiles, strict=True))
    mx.eval(result)
    return result


def test_sympq_e8_global_attention_and_budget():
    for alias in ("sympq", "sympq-e8", "e8"):
        assert normalize_glimmer_kv_mode(alias) == "sympq_e8"
    cfg = GlimmerConfig()
    cache = GlimmerKVCache(cfg, kv_mode="sympq_e8")
    cache.ensure_swa_allocated()
    length = 8225
    k, v = (_normal((1, 2, length, 128), seed) for seed in (41, 42))
    layer, values, mask = cache.update_and_fetch(cfg.global_layer_indices[0], k, v)
    cache.finish_step(length)
    cache.materialize()
    assert values is None and mask == "causal"
    assert cache.swa_memory_bytes() == 78 * 1024**2
    assert cache.global_memory_bytes() == layer.memory_bytes()
    assert not cache.global_k and not cache.global_v
    assert len(layer) == length and layer.n_e8 == 6144 and layer.tail_len < 4096

    body_rate = layer.body_memory_bytes() / layer.n_e8
    overhead = layer.memory_bytes() - layer.body_memory_bytes()
    projected = (body_rate * 131072 + overhead) * cfg.num_global_layers / 1024**3
    q = _normal((1, 32, 17, 128), 43)
    scale = 128**-0.5
    got = glimmer._quantized_sdpa(q, layer, values, scale=scale, mask=mask)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    cosine, _ = _errors(got, ref)
    print(f"SympQ-E8: {body_rate:.2f} B/token/layer, {projected:.4f} GiB at 128K, cosine={cosine:.6f}")
    assert body_rate <= 450 and projected <= 0.60 and cosine > 0.99


@pytest.mark.parametrize("hd", [128, 64])
def test_sympq_e8_resume_and_rollback(hd):
    cfg = GlimmerConfig(head_dim=hd)
    cache = GlimmerKVCache(cfg, kv_mode="e8", sympq_flush_trigger=1024, sympq_flush_block=512)
    li = cfg.global_layer_indices[0]
    k, v = (_normal((1, 2, 1647, hd), seed) for seed in (44, 45))
    for a, b in ((0, 13), (13, 1080), (1080, 1647)):
        cache.update_and_fetch(li, k[:, :, a:b], v[:, :, a:b])
        cache.finish_step(b - a)
    layer = cache.sympq_layers[li]
    assert layer.n_e8 == 1024 and layer.tail_len == 591
    before = _decode(layer)
    for decoded, original in zip(before, (k, v), strict=True):
        assert _errors(decoded, original)[0] > 0.99

    tensors, meta = cache.export_tensors()
    restored = GlimmerKVCache.from_tensors(cfg, tensors, json.loads(json.dumps(meta)))
    resumed = restored.sympq_layers[li]
    assert restored.offset == len(resumed) == len(layer)
    # Check all decoded values before trimming, inside the tail, then across an E8 block.
    for count in (0, 7, 601):
        assert restored.trim(count) == count
        assert len(resumed) == restored.offset
        for got, ref in zip(_decode(resumed), before, strict=True):
            assert mx.array_equal(got, ref[:, :, : restored.offset]).item()
    assert resumed.n_e8 == 1007 and resumed.tail_len == 0
    restored.update_and_fetch(li, k[:, :, :5], v[:, :, :5])
    restored.finish_step(5)
    for got, ref in zip(_decode(resumed), before, strict=True):
        assert mx.array_equal(got[:, :, -5:], ref[:, :, :5]).item()


def test_64k_growth_invalidates_before_reallocation_and_flushes_per_layer(monkeypatch):
    cfg = GlimmerConfig(num_hidden_layers=8, head_dim=64)
    cache = GlimmerKVCache(cfg, kv_mode="q4_0", max_seq=64)
    cache.ensure_global_capacity(64, dtype=mx.bfloat16)
    events = []
    clear = mx.clear_cache

    def invalidate():
        assert cache.global_cap == 64
        for store in (cache.global_k, cache.global_v):
            assert len(store) == cfg.num_global_layers
            assert all(a.shape[2] == 64 for a in store.values())
        events.append("invalidate")

    def flush():
        events.append(sum(a.shape[2] == 65536 for d in (cache.global_k, cache.global_v) for a in d.values()))
        clear()

    cache.attach_native_invalidator(invalidate)
    monkeypatch.setattr(mx, "clear_cache", flush)
    cache.ensure_global_capacity(65536)
    assert cache.global_cap == 65536
    assert events == ["invalidate", 1, 2, 3, 4, 4]


def _tiny():
    return GlimmerConfig(
        hidden_size=128, intermediate_size=256, head_dim=64, num_attention_heads=2, num_key_value_heads=2,
        num_hidden_layers=1, layer_types=["full_attention"], vocab_size=128,
    )


@pytest.mark.parametrize("cancel", [True, False])
def test_long_prefill_releases_on_cancel_or_first_yield(engine, monkeypatch, cancel):
    model = GlimmerModel(_tiny(), kv_mode="q4_0")
    cache = model.make_cache(max_seq=256)
    monkeypatch.setattr(GlimmerModel, "make_cache", lambda *args, **kwargs: cache)
    monkeypatch.setattr("runtime_mlx.glimmer.generate._LONG_PREFILL", 64)
    monkeypatch.setattr("runtime_mlx.glimmer.generate.current_cancel_check", lambda: lambda: cancel and cache.offset > 0)
    generator = GlimmerGenerator(model)
    prior_limit = mx.set_cache_limit(192 << 20)
    try:
        tokens = generator.stream_tokens([1] * 128, prefill_chunk=64, max_tokens=2)
        if cancel:
            with pytest.raises(InferenceCancelled):
                next(tokens)
        else:
            next(tokens)
            tokens.close()
        assert cache.empty()
        assert engine._owners is None
        assert mx.set_cache_limit(192 << 20) == 192 << 20
    finally:
        mx.set_cache_limit(prior_limit)
        model.close()


def test_model_invalidates_native_on_growth():
    model = GlimmerModel(_tiny(), kv_mode="bf16")
    cache = model.make_cache(max_seq=64)
    events = []
    model.attach_native_engine(SimpleNamespace(clear_dynamic_maps=lambda: events.append(cache.global_cap)))
    mx.eval(model(mx.zeros((1, 63), mx.int32), cache=cache))
    assert not events
    mx.eval(model(mx.zeros((1, 2), mx.int32), cache=cache))
    assert events == [64] and cache.global_cap >= 65


def test_sympq_model_cache_override_uses_tiled_mlx_decode():
    model = GlimmerModel(_tiny(), kv_mode="bf16")
    engine = SimpleNamespace(invalidate_cache=lambda: None)
    model.attach_native_engine(engine)
    cache = GlimmerKVCache(_tiny(), kv_mode="e8", sympq_flush_trigger=64, sympq_flush_block=32)
    mx.eval(model(mx.arange(96), cache=cache))
    assert model.native_engine is None
    assert cache.sympq_layers[0].n_e8 == 32
    mx.eval(model(mx.array([12]), cache=cache))
    assert len(cache.sympq_layers[0]) == 97
    mx.eval(model(mx.array([12]), cache=model.make_cache()))
    assert model.native_engine is engine


def _write_aligned_shard(shard, tensors):
    specs = [(name, a.shape, a.dtype, lambda a=a: a) for name, a in tensors.items()]
    header, chunks = stage_mlx_streaming(specs, max_stage_bytes=1 << 20)
    # Include the safetensors length word when aligning payloads to an Apple page.
    atomic_write_staged_safetensors(shard, header.ljust(16384 - 8), chunks)


@pytest.mark.parametrize("bundle", [True, False], ids=["repacked", "raw-hf"])
@pytest.mark.skipif(not hasattr(mx, "from_dlpack"), reason="Requires DLPack imports")
def test_aligned_mmap_and_trellis_loading(tmp_path: Path, bundle):
    cfg = _tiny()
    shard = tmp_path / "model.safetensors"
    if bundle:
        manifest = {"format": GLIMMER_BUNDLE_FORMAT, "config": cfg.to_dict(), "shards": [shard.name]}
        (tmp_path / GLIMMER_MANIFEST_FILE).write_text(json.dumps(manifest))
    else:
        (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    prefix = "model" if bundle else "language_model.model"
    embedding = _normal((128, 128), 54)
    args = _pair1(256, 128, 48, mx.float16)
    tensors = {f"{prefix}.embed_tokens.weight": embedding}
    for key, arr in zip(("trellis", "suh", "svh"), args, strict=True):
        tensors[f"{prefix}.layers.0.mlp.down_proj.{key}"] = arr
    _write_aligned_shard(shard, tensors)
    model = load_glimmer_model(tmp_path, use_native_metal=False)
    try:
        assert model._mapped_files
        mapping = weakref.ref(model._mapped_files[0].data)
        base = mapping().ctypes.data + 16384
        assert mx_ptr_view(model.embed_tokens.weight).ptr == base
        assert mx.array_equal(model.embed_tokens.weight, embedding).item()
        linear = model.layers[0].mlp.down_proj
        assert (linear.mode, linear.n, linear.in_features, linear.out_features) == ("stq", 48, 256, 128)
        assert mx_ptr_view(linear.trellis).ptr == base + embedding.nbytes
        for loaded, expected in zip((linear.trellis, linear.suh, linear.svh), args, strict=True):
            assert mx_ptr_view(loaded).ptr in linear._file_backed_ptrs
            assert mx.array_equal(loaded, expected).item()
        x = _normal((64, 256), 55)
        reference = GlimmerLinear.from_stq_trellis(*args)
        assert mx.array_equal(linear(x), reference(x)).item()
        del loaded, linear
    finally:
        model.close()
    mx.synchronize()
    gc.collect()
    assert not model._mapped_files and mapping() is None


def test_unaligned_mmap_falls_back_per_tensor(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_tiny().to_dict()))
    embedding = _normal((128, 128), 56)
    head = _normal((128, 128), 57)
    specs = [
        ("model.embed_tokens.weight", embedding.shape, embedding.dtype, lambda: embedding),
        ("pad", (1,), mx.uint8, lambda: mx.zeros((1,), mx.uint8)),
        ("lm_head.weight", head.shape, head.dtype, lambda: head),
    ]
    header, chunks = stage_mlx_streaming(specs, max_stage_bytes=1 << 20)
    atomic_write_staged_safetensors(tmp_path / "model.safetensors", header.ljust(1016), chunks)
    model = load_glimmer_model(tmp_path, use_native_metal=False)
    try:
        assert not model.lm_head._file_backed_ptrs
        assert mx.array_equal(model.lm_head.weight, head).item()
        assert mx.array_equal(model.embed_tokens.weight, embedding).item()
    finally:
        model.close()


def test_prefill_import_dag():
    code = """
import sys
import runtime_mlx.glimmer
import runtime_mlx.glimmer.native.native_prefill
blocked = ("runtime_mlx.qwen4", "runtime_mlx.mistral5", "runtime_mlx.legacy", "torch")
bad = [m for m in sys.modules if m.startswith(blocked)]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True)


@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.parametrize("q_len", [1, 77])
def test_native_flash_prefix_and_sparse(engine, bits, q_len):
    # Keep the larger head stride of a partially filled cache, not a compact copy.
    length, capacity = 389, 512
    q = (_normal((1, q_len, 32, 128), 61) * 3.87).transpose(0, 2, 1, 3)
    dense = [_normal((1, 2, capacity, 128), seed) for seed in (62, 63)]
    if bits:
        kv = [tuple(a[:, :, :length] for a in mx.quantize(t, group_size=32, bits=bits)) for t in dense]
        dense = [mx.dequantize(*parts, group_size=32, bits=bits) for parts in kv]
    else:
        kv = dense = [t[:, :, :length] for t in dense]
    scale = 128**-0.5
    out = engine.flash_attention(q, *kv, bits=bits, scale=scale, causal=False)
    if bits:
        routed = glimmer._quantized_sdpa(q, *kv, scale=scale, mask=None, bits=bits)
        assert mx.array_equal(routed, out).item()
    ref = mx.fast.scaled_dot_product_attention(q, *dense, scale=scale)
    assert _errors(out, ref)[0] > 0.9999

    # Non-aligned blocks exercise both a partial tile and a truncated final block.
    blocks = mx.array([0, 2, 5, 6], mx.uint32)
    block_size = 61
    out = engine.flash_attention(q, *kv, bits=bits, sparse_blocks=blocks, sparse_block_size=block_size)
    indices = mx.arange(length)
    selected = mx.any(indices[:, None] // block_size == blocks, axis=1)
    causal = indices <= mx.arange(length - q_len, length)[:, None]
    ref = mx.fast.scaled_dot_product_attention(q, *dense, scale=scale, mask=causal & selected)
    assert _errors(out, ref)[0] > 0.9999


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("start,length", [(4069, 77), (4032, 128)])
def test_native_flash_swa_ring_gated(engine, dtype, start, length):
    window = 2048
    q = _normal((1, 32, length, 128), 64, dtype) * 3.87
    gate = _normal((length, 4096), 65, dtype)
    k, v = (_normal((1, 2, start + length, 128), seed, dtype) for seed in (66, 67))
    positions = mx.arange(start, start + length)[:, None]
    indices = mx.arange(start + length)
    mask = (positions >= indices) & (positions < indices + window)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5, mask=mask)
    ref = ref.transpose(0, 2, 1, 3).reshape(gate.shape) * mx.sigmoid(gate)
    dense = engine.flash_attention(q, k, v, window_size=window, gate=gate)
    assert _errors(dense, ref)[0] > 0.9999

    cache = GlimmerKVCache(GlimmerConfig(), kv_mode="bf16")
    layer = cache.cfg.sliding_layer_indices[0]
    cache.update_and_fetch(layer, k[:, :, :start], v[:, :, :start])
    out = engine.flash_attention(
        q, cache.swa_k[layer], cache.swa_v[layer], start_pos=start, window_size=window,
        staged_kv=(k[:, :, start:], v[:, :, start:]), gate=gate,
    )
    assert out.dtype == dtype and _errors(out, ref)[0] > 0.9999


def _prefill_model(dtype, layer_types):
    cfg = GlimmerConfig(
        hidden_size=256, intermediate_size=512, num_attention_heads=16, num_key_value_heads=1,
        num_hidden_layers=len(layer_types), layer_types=layer_types, sliding_window=89, vocab_size=256,
        tie_word_embeddings=True,
    )
    model = GlimmerModel(cfg)
    model.embed_tokens.weight = _normal((cfg.vocab_size, cfg.hidden_size), 70, dtype)

    def stq(din, dout, rate):
        words, su, sv = _pair1(din, dout, rate, mx.float16)
        return GlimmerLinear.from_stq_trellis(words, su * din**-0.5, sv)

    for i, layer in enumerate(model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        h, inter = cfg.hidden_size, cfg.intermediate_size
        attn.q_proj = stq(h, attn.q_dim, 56)
        attn.gate_proj = stq(h, attn.q_dim, 64)
        attn.o_proj = stq(attn.q_dim, h, 64)
        for j, name in enumerate(("k_proj", "v_proj")):
            mat = encode_bf12_exact(_normal((attn.kv_dim, h), 71 + 2 * i + j) * h**-0.5)
            assert mat is not None
            setattr(attn, name, GlimmerLinear.from_bf12(mat))
        mlp.gate_proj = stq(h, inter, 40)
        mlp.up_proj = stq(h, inter, 48)
        mlp.down_proj = stq(inter, h, 48)
        # Use distinct non-zero centred weights and limit residual growth.
        layer.input_layernorm.weight = _normal((h,), 81 + i, dtype) * 0.1
        layer.pre_feedforward_layernorm.weight = _normal((h,), 84 + i, dtype) * 0.1
        layer.post_attention_layernorm.weight = _normal((h,), 87 + i, dtype) * 0.04 - 0.8
        layer.post_feedforward_layernorm.weight = _normal((h,), 90 + i, dtype) * 0.04 - 0.8
    return model


def _global_kv(cache, li):
    for name in ("global_k", "global_v"):
        values = getattr(cache, name)[li][:, :, :cache.offset]
        if cache.global_bits:
            scales, biases = (getattr(cache, name + suffix)[li][:, :, :cache.offset] for suffix in ("_scale", "_bias"))
            values = mx.dequantize(values, scales, biases, group_size=32, bits=cache.global_bits)
        yield values


def _project_global_kv(layer, hidden, bits):
    # Compare each NoPE store against MLX with identical incoming hidden states.
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (1, hidden.shape[1], attn.n_kv_heads, attn.head_dim)
    k = mx.fast.rms_norm(attn.k_proj(x).reshape(shape), None, attn.eps)
    for projected in (k, attn.v_proj(x).reshape(shape)):
        values = projected.transpose(0, 2, 1, 3)
        if bits:
            packed = mx.quantize(values, group_size=32, bits=bits)
            values = mx.dequantize(*packed, group_size=32, bits=bits)
        yield values


def _no_layer_fallback(*args, **kwargs):
    pytest.fail("Expected a native layer submission, not a sequence of per-layer calls")


@pytest.mark.skipif(not hasattr(mx, "from_dlpack"), reason="Requires DLPack imports")
def test_shared_prefill_weights_survive_decoder_close(engine, tmp_path):
    model = _prefill_model(mx.bfloat16, ["full_attention"])
    q = model.layers[0].self_attn.q_proj
    shard = tmp_path / "query.safetensors"
    _write_aligned_shard(shard, {
        f"model.layers.0.self_attn.q_proj.{key}": getattr(q, key) for key in ("trellis", "suh", "svh")
    })
    try:
        glimmer._load_weight_shards(model, [shard], language_only=True)
        assert model.layers[0].self_attn.q_proj._file_backed_ptrs
        model.attach_native_engine(glimmer.create_glimmer_native_engine(model, auto_load_common_extras=False))
        assert model.native_engine is not None
        x = _normal((1, 64, model.config.hidden_size), 92)
        cache = model.make_cache(kv_mode="bf16", max_seq=64)
        cache.ensure_allocated(64, dtype=x.dtype)
        with engine.session():
            first = engine.dispatch_prefill_layers(model, x, cache)
            model.attach_native_engine(None)
            second = engine.dispatch_prefill_layers(model, x, cache)
            assert first is not None and second is not None
            assert mx.array_equal(first[0], second[0]).item()
        assert engine._owners is None and not engine._layers
    finally:
        model.close()


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_native_prefill_layers(engine, monkeypatch, kv_mode, dtype):
    model = _prefill_model(dtype, ["sliding_attention", "full_attention", "full_attention"])
    actual, reference = (model.make_cache(kv_mode=kv_mode, max_seq=128) for _ in range(2))
    # A chunk larger than the ring, a non-aligned wrap, then a cache reallocation.
    steps = [(97, "none", [0, 1]), (77, "last", [0, 1]), (83, "all", [0, 1, 2]), (75, "none", [0, 1, 2])]
    with engine.session():
        for length, mode, taps in steps:
            ids = mx.arange(actual.offset, actual.offset + length) % model.config.vocab_size
            with monkeypatch.context() as patch:
                patch.setenv("LAMQ_GLIMMER_INT8_PREFILL", "0")
                ref, ref_taps, ref_h = model.forward_with_taps(
                    ids, reference, compute_logits=mode, capture_layers=taps,
                )
                reference.materialize()
                mx.eval(ref_h, ref_taps)
            with monkeypatch.context() as patch:
                patch.setattr(glimmer.GlimmerDecoderLayer, "__call__", _no_layer_fallback)
                logits, captured, hidden = model.forward_with_taps(
                    ids, actual, compute_logits=mode, capture_layers=taps,
                )
            assert actual._swa_written and actual.offset == reference.offset
            assert set(captured) == set(taps)
            for li in taps:
                assert captured[li].dtype == dtype and _errors(captured[li], ref_taps[li])[0] > 0.998
            if mode == "none":
                assert logits is ref is None
            else:
                assert _errors(logits, ref)[0] > 0.998
            if mode != "none" or 2 in taps:
                assert _errors(hidden, ref_h)[0] > 0.998
            for attr in ("swa_k", "swa_v"):
                assert _errors(getattr(actual, attr)[0], getattr(reference, attr)[0])[0] > 0.998
            for li in model.config.global_layer_indices:
                # INT8 residual differences can change later affine code boundaries.
                with monkeypatch.context() as patch:
                    patch.setenv("LAMQ_GLIMMER_INT8_PREFILL", "0")
                    expected = tuple(_project_global_kv(model.layers[li], captured[li - 1], actual.global_bits))
                end_to_end = []
                for got, pure, local in zip(_global_kv(actual, li), _global_kv(reference, li), expected, strict=True):
                    assert _errors(got[:, :, -length:], local)[0] > 0.998
                    end_to_end.append(_errors(got, pure)[0])
                print(f"{kv_mode} {dtype} layer {li} at {actual.offset}: end-to-end K/V cosine={end_to_end}")
                if actual.global_bits != 4 or li == model.config.global_layer_indices[0]:
                    assert min(end_to_end) > 0.998
    assert engine._owners is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_native_prefill_affine_storage(engine, monkeypatch, dtype):
    # Quantise identical projected values to isolate packed codes and rounding at ties.
    model = _prefill_model(dtype, ["full_attention"])
    monkeypatch.setattr(glimmer.GlimmerDecoderLayer, "__call__", _no_layer_fallback)
    ids = mx.arange(97)
    dense = model.make_cache(kv_mode="bf16", max_seq=128)
    with engine.session():
        model.forward_with_taps(ids, dense, compute_logits="none")
        for mode in ("q4_0", "q8_0"):
            packed = model.make_cache(kv_mode=mode, max_seq=128)
            model.forward_with_taps(ids, packed, compute_logits="none")
            for name in ("global_k", "global_v"):
                values = getattr(dense, name)[0][:, :, :ids.size]
                reference = mx.quantize(values, group_size=32, bits=packed.global_bits)
                for suffix, expected in zip(("", "_scale", "_bias"), reference, strict=True):
                    actual = getattr(packed, name + suffix)[0][:, :, :ids.size]
                    assert mx.array_equal(actual, expected).item(), (mode, name, suffix)


def test_native_prefill_ane_hook(engine, monkeypatch):
    model = _prefill_model(mx.bfloat16, ["full_attention", "sliding_attention"])
    ids = mx.arange(97)
    with monkeypatch.context() as patch:
        patch.setenv("LAMQ_GLIMMER_INT8_PREFILL", "0")
        expected, _, _ = model.forward_with_taps(ids, model.make_cache(kv_mode="q4_0"), compute_logits="last")
        mx.eval(expected)
    calls = []

    @_AneCallback
    def callback(ctx, proj, args, data):
        a = args.contents
        calls.append((a.layer_idx, a.flags, a.m, a.count, bool(a.x_mtl_buf and a.y_mtl_buf and a.sync_event)))
        return 0 if a.flags else 1  # Accept the probe, then decline before submission.

    monkeypatch.setattr(glimmer.GlimmerDecoderLayer, "__call__", _no_layer_fallback)
    register = engine._lib.glimmer_prefill_set_ane_ffn_fn
    cache = model.make_cache(kv_mode="q4_0")
    register(engine._ctx, callback, None)
    try:
        actual, _, _ = model.forward_with_taps(ids, cache, compute_logits="last")
        assert _errors(actual, expected)[0] > 0.998
        assert calls == [(li, flag, m, 3, True) for li, m in ((0, 97), (1, 1)) for flag in (1, 0)]
        calls.clear()
        model.forward_with_taps(ids, cache, compute_logits="none")
        assert calls == [(0, flag, 97, 3, True) for flag in (1, 0)]
    finally:
        register(engine._ctx, None, None)


def test_native_prefill_ane_shared_event(engine, monkeypatch):
    # Replace one FFN with an identity operation. The reference uses the same substitution.
    model = _prefill_model(mx.bfloat16, ["full_attention"])
    ids = mx.arange(73)
    with monkeypatch.context() as patch:
        patch.setenv("LAMQ_GLIMMER_INT8_PREFILL", "0")
        patch.setattr(glimmer.GlimmerMLP, "__call__", lambda self, x: x)
        expected = model(ids, model.make_cache(kv_mode="bf16"))
        mx.eval(expected)

    objc = ctypes.CDLL("libobjc.A.dylib")
    ptr, u64 = ctypes.c_void_p, ctypes.c_uint64
    selector = objc.sel_registerName
    selector.argtypes, selector.restype = [ctypes.c_char_p], ptr
    send = ("objc_msgSend", objc)
    wait = ctypes.CFUNCTYPE(ctypes.c_bool, ptr, ptr, u64, u64)(send)
    contents = ctypes.CFUNCTYPE(ptr, ptr, ptr)(send)
    signal = ctypes.CFUNCTYPE(None, ptr, ptr, u64)(send)
    events = []

    @_AneCallback
    def identity(ctx, proj, args, data):
        a = args.contents
        if a.flags:
            return 0
        if not wait(a.sync_event, selector(b"waitUntilSignaledValue:timeoutMS:"), a.wait_value, 5000):
            return -1
        x = contents(a.x_mtl_buf, selector(b"contents"))
        y = contents(a.y_mtl_buf, selector(b"contents"))
        if not x or not y:
            return -1
        ctypes.memmove(y + a.y_offset, x + a.x_offset, a.m * a.hidden_size * 2)
        a.signal_value[0] = a.wait_value + 1
        signal(a.sync_event, selector(b"setSignaledValue:"), a.signal_value[0])
        events.append(a.wait_value)
        return 0

    monkeypatch.setattr(glimmer.GlimmerDecoderLayer, "__call__", _no_layer_fallback)
    register = engine._lib.glimmer_prefill_set_ane_ffn_fn
    register(engine._ctx, identity, None)
    try:
        actual = model(ids, model.make_cache(kv_mode="bf16"))
    finally:
        register(engine._ctx, None, None)
    assert len(events) == 1 and events[0] > 0
    assert _errors(actual, expected)[0] > 0.998


def test_native_prefill_preserves_rollback(engine, monkeypatch):
    model = _prefill_model(mx.bfloat16, ["sliding_attention", "full_attention"])
    cache = model.make_cache(kv_mode="q4_0")
    model.forward_with_taps(mx.arange(97), cache, compute_logits="none")
    cache.materialize()
    before = [mx.array(store[0]) for store in (cache.swa_k, cache.swa_v)]
    mx.eval(before)

    def forbid_submission(*args, **kwargs):
        pytest.fail("A wrapped verification step requires the per-layer ring backup")

    monkeypatch.setattr(engine, "dispatch_prefill_layers", forbid_submission)
    model.forward_with_taps(mx.arange(97, 161), cache, compute_logits="none")
    cache.materialize()
    assert cache.trim(64) == 64 and cache.offset == 97
    for store, old in zip((cache.swa_k, cache.swa_v), before, strict=True):
        assert mx.array_equal(store[0], old).item()


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_0"])
def test_native_prefill_sparse_selector(engine, monkeypatch, kv_mode):
    model = _prefill_model(mx.bfloat16, ["full_attention"])
    start, block, top = 3072, 64, 7
    shape = (1, 1, start, 128)
    k = mx.zeros(shape, mx.bfloat16)
    v = _normal(shape, 94)
    # Only the selected middle block has a non-zero key envelope.
    chosen = slice(top * block, (top + 1) * block)
    k[:, :, chosen] = _normal((1, 1, block, 128), 95)
    v[:, :, block:-2048] = _normal((1, 1, 1, 128), 96) * 100
    v[:, :, chosen] = _normal((1, 1, block, 128), 97)
    keep = mx.concatenate([mx.arange(block), mx.arange(chosen.start, chosen.stop), mx.arange(start - 2048, start)])

    def seeded(keys, values):
        cache = model.make_cache(kv_mode=kv_mode, max_seq=start + 128)
        cache.update_and_fetch(0, keys, values)
        cache.finish_step(keys.shape[2])
        cache.materialize()
        return cache

    ids = mx.arange(77)
    # NoPE permits a compact reference prefix with the rejected blocks removed.
    with monkeypatch.context() as patch:
        patch.setenv("LAMQ_GLIMMER_INT8_PREFILL", "0")
        expected = model(ids, seeded(mx.take(k, keep, axis=2), mx.take(v, keep, axis=2)))
        mx.eval(expected)
    monkeypatch.setattr(glimmer.GlimmerDecoderLayer, "__call__", _no_layer_fallback)
    with engine.session():
        dense = model(ids, seeded(k, v))
        sparse, _, _ = model.forward_with_taps(ids, seeded(k, v), global_sparse_k=block)
    assert _errors(sparse, expected)[0] > 0.998
    assert _errors(dense, expected)[0] < 0.998
