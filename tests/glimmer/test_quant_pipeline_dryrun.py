"""Local contract tests. No paid commands, model downloads or PyTorch imports."""

import hashlib
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open

from scripts import quantize_glimmer_vast as q

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/vast_glimmer_launch.sh"
BUILDER = ROOT / "scripts/quantize_glimmer_vast.py"
RATES = {
    32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
}


def _metal_oracle(words, n):
    """Read each circular window independently, including the first partial word."""
    mult, rot, m0, m1 = RATES[n]
    tile = np.empty((16, 16), dtype=np.float32)
    windows = []

    def pair(x):
        lo, hi = struct.unpack("<ee", struct.pack("<I", x))
        return np.float16(lo + hi).astype(np.float32) * 4096

    for lane in range(32):
        for j in range(4):
            end = ((8 * lane + 2 * j + 2) * n) >> 4
            last = (end - 1) // 32
            prev = last - 1 if last else n // 2 - 1
            window = ((int(words[prev]) << 32) | int(words[last])) >> (32 * (last + 1) - end)
            cw = window & 0xFFFF
            windows.append(cw)
            prod = (cw * mult) & 0xFFFFFFFF
            p = ((prod << rot) | (prod >> (32 - rot))) & 0xFFFFFFFF
            r = (lane % 4) * 2 + (j % 2) * 8
            c = lane // 4 + (j // 2) * 8
            tile[r:r + 2, c] = [pair(prod & m0), pair(p & m1)]
    return np.array(windows, np.uint32), tile


def _encoded_grid(n):
    rng = np.random.default_rng(1000 + n)
    tile = rng.standard_normal((16, 16), dtype=np.float32)
    cw = q.pair1_viterbi_tile_np(tile, n)
    grid = np.stack([np.roll(cw, i) for i in range(128)]).reshape(8, 16, 128)
    return tile, grid, q.pack_pair1_tiles_u32_np(grid, n)


@pytest.mark.parametrize("n", RATES)
def test_cyclic_pair1_and_metal_windows(n):
    tile, grid, packed = _encoded_grid(n)
    assert packed.shape == (8, 8, 2, n // 2)
    assert packed.dtype == np.uint32
    k = n // 8
    expected = "".join(f"{int(value) % (1 << k):0{k}b}" for value in grid[0, 0])
    assert "".join(f"{int(w):032b}" for w in packed[0, 0, 0]) == expected
    decoded = q.decode_stq_trellis_np(packed, n)
    assert decoded.shape == (128, 256)
    for it, ot in ((0, 0), (0, 1), (4, 9), (7, 15)):
        windows, reference = _metal_oracle(packed[ot // 2, it, ot % 2], n)
        np.testing.assert_array_equal(grid[it, ot], windows)
        got = decoded[it * 16:(it + 1) * 16, ot * 16:(ot + 1) * 16]
        np.testing.assert_array_equal(reference.view("u4"), got.view("u4"))
    assert np.mean((decoded[:16, :16] - tile) ** 2) < 2 * q.PAIR1_W16_V1[n].mse
    np.testing.assert_array_equal(q.pack_pair1_tiles_u32_np(grid.reshape(8, 8, 2, 128).swapaxes(0, 1), n), packed)


# Independent Metal implementation. It reads the artifact's raw words, not NumPy's
# decoded weights. This also catches typos in the ALU masks and the TC permutation.
_METAL = r"""
    uint id = thread_position_in_grid.x;
    uint tile = id / 128, lane = (id % 128) / 4, j = id % 4;
    uint n = cfg[0];
    uint end = ((8*lane + 2*j + 2) * n) >> 4;
    uint last = (end-1) / 32;
    uint prev = last ? last-1 : n/2-1;
    uint offset = tile*(n/2);
    ulong both = (ulong(words[offset+prev]) << 32) | ulong(words[offset+last]);
    uint cw = uint(both >> (32*(last+1)-end)) & 0xffffu;
    windows[id] = cw;
    uint p = cw * cfg[1];
    half2 a = as_type<half2>(p & cfg[3]);
    half2 b = as_type<half2>(rotate(p, cfg[2]) & cfg[4]);
    uint row = ((tile / 2) % 8)*16 + (lane % 4)*2 + (j % 2)*8;
    uint col = (tile / 16)*32 + (tile % 2)*16 + lane/4 + (j/2)*8;
    inner[row*256+col] = float(half(float(a.x)+float(a.y))) * 4096.0f;
    inner[(row+1)*256+col] = float(half(float(b.x)+float(b.y))) * 4096.0f;
"""


@pytest.mark.parametrize("n", RATES)
def test_mlx_gpu_bit_exact_decode_and_matmul(n):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Apple GPU required")
    _, grid, packed = _encoded_grid(n)
    kernel = mx.fast.metal_kernel(name="test_glimmer_w16", input_names=["words", "cfg"],
                                  output_names=["windows", "inner"], source=_METAL)
    with mx.stream(mx.gpu):
        windows, inner = kernel(inputs=[mx.array(packed), mx.array([n, *RATES[n]], dtype=mx.uint32)],
                                output_shapes=[(8, 8, 2, 128), (128, 256)],
                                output_dtypes=[mx.uint32, mx.float32], grid=(grid.size, 1, 1),
                                threadgroup=(128, 1, 1))
        np.testing.assert_array_equal(np.asarray(windows), grid.reshape(8, 8, 2, 128).swapaxes(0, 1))
        np.testing.assert_array_equal(np.asarray(inner).view("u4"), q.decode_stq_trellis_np(packed).view("u4"))
        rng = np.random.default_rng(55)
        x = rng.standard_normal((8, 128), dtype=np.float32)
        su = rng.choice([-1, 1], 128).astype(np.float16)
        sv = rng.uniform(-0.2, 0.2, 256).astype(np.float16)
        w = q.reconstruct_stq_weight_np(packed, su, sv)
        rotated = mx.hadamard_transform(mx.array(x) * mx.array(su))
        # The M6 matrix accelerator rounds FP32 operands. C is exactly FP16.
        # Split the other operand to retain its low bits during batched GEMM.
        hi = rotated.astype(mx.float16).astype(mx.float32)
        batch = hi @ inner + (rotated - hi) @ inner
        for h in (rotated[:1] @ inner, batch):
            y = mx.hadamard_transform(h.reshape(-1, 128)).reshape(-1, 256) * mx.array(sv)
            error = np.max(np.abs(np.asarray(y) - x[:h.shape[0]] @ w.T))
            assert error < 1e-4


def test_ldlq_refit_improves_measured_hessian_error():
    rng = np.random.default_rng(271828)
    x = rng.standard_normal((640, 128), dtype=np.float32)
    x[:, 40:80] += x[:, :40] * 0.85
    gram = x.T @ x / len(x)
    w = rng.standard_normal((128, 128), dtype=np.float32) * 0.02
    np.testing.assert_allclose(q.fwht128_np(q.fwht128_np(x)), x, atol=1e-6)
    result = q.quantize_matrix_stq_ldlq_np(w, gram, 48)
    assert result["suh"].dtype == result["svh"].dtype == np.float16
    assert result["gain"] in q._gain_grid(48)
    assert result["gain"] != q.PAIR1_W16_V1[48].best_g
    new = q.reconstruct_stq_weight_np(result["trellis"], result["suh"], result["svh"])
    u, v = q._signs(0, 128, 128)
    raw = q.reconstruct_stq_weight_np(result["trellis"], u, (v * np.sqrt(np.mean(w ** 2)) * result["gain"]).astype("f2"))
    before = ((x @ (raw - w).T) ** 2).sum() / len(x)
    after = ((x @ (new - w).T) ** 2).sum() / len(x)
    assert before == pytest.approx(result["error_before"], rel=2e-6)
    assert 0 < after < before
    assert after == pytest.approx(result["error_after"], rel=2e-6)


def test_mixed_fisher_budget_and_monotonicity():
    names = q._matrix_shapes(q.GLIMMER)
    importance = {k: float(i + 1) for i, k in enumerate(names)}
    importance["model.layers.3.self_attn.k_proj"] = 1e30
    rates = q.allocate_mixed_rates_dp(importance)
    assert len(rates) == 52 * 6
    for i in range(52):
        boundary = i in (0, 1, 50, 51)
        p = f"model.layers.{i}."
        for proj in ("k_proj", "v_proj"):
            assert p + "self_attn." + proj not in rates
        for proj in ("q_proj", "gate_proj", "o_proj"):
            valid = {64} if boundary or i % 4 == 3 else {56, 64}
            assert rates[p + "self_attn." + proj] in valid
        for proj in ("gate_proj", "up_proj", "down_proj"):
            assert rates[p + "mlp." + proj] in ({48, 56} if boundary else {40, 48, 56})
    for group in ("mlp", "self_attn"):
        flexible = [name for name in names if group in name and 2 <= int(name.split(".")[2]) < 50
                    and (group == "mlp" or int(name.split(".")[2]) % 4 != 3)]
        choices = [rates[k] for k in flexible]
        assert choices == sorted(choices)
    summary = q.summarize_allocation_budget(rates)
    actual = sum(math_bytes(m, k, rates[name]) for name, (m, k) in names.items())
    assert actual == summary["stq_bytes"] <= q.DEFAULT_STQ_BUDGET
    assert summary["kv_bf16_bytes"] == 52 * 2 * 6656 * 256 * 2
    assert summary["kv_bf12_payload_bytes"] == 52 * 2 * 6656 * 256 * 12 // 8
    assert 9.3 <= summary["text_gpu_gib"] <= 9.6
    assert 10.2 <= summary["total_gpu_gib"] <= 10.6
    assert 10.2 <= summary["total_mmap_codebooks_gib"] <= 10.6
    assert summary["hot_embed_gpu_bytes"] == 0
    assert summary["draft_stq_bytes"] == sum(math_bytes(m, k, 48) for m, k in q._matrix_shapes(q.GLIMMER, True).values())
    with pytest.raises(ValueError, match="floor"):
        q.allocate_mixed_rates_dp(importance, 1)


def math_bytes(m, k, rate):
    return m * k * rate // 128 + 2 * (m + k)


def test_knapsack_is_exact_with_competing_upgrades():
    shapes = q._matrix_shapes(q.GLIMMER)
    floor = {k: min(q._choices(k, 52)) for k in shapes}
    active = [k for k in shapes if k.startswith("model.layers.2.")]
    importance = dict.fromkeys(shapes, 0.0)
    importance.update(zip(active, (3.0, 1.0, 1.5, 0.75, 2.0, 1.25), strict=True))
    minimum = q.summarize_allocation_budget(floor)["stq_bytes"]
    cap = 11_750_003
    rates = q.allocate_mixed_rates_dp(importance, minimum + cap)

    def objective(combo):
        return sum(importance[k] * q.PAIR1_W16_V1[n].mse for k, n in combo.items())

    optimum = float("inf")
    for choices in itertools.product(*(q._choices(k, 52) for k in active)):
        combo = dict(zip(active, choices, strict=True))
        if sum(math_bytes(*shapes[k], n) - math_bytes(*shapes[k], floor[k]) for k, n in combo.items()) <= cap:
            optimum = min(optimum, objective(combo))
    assert objective(rates) == pytest.approx(optimum, abs=1e-12)
    assert q.summarize_allocation_budget(rates)["stq_bytes"] <= minimum + cap


def test_shortlist_empirical_frequency_and_pinned_specials():
    rng = np.random.default_rng(0)
    counts = np.bincount(rng.integers(200000, size=2_000_000), minlength=202048)
    counts[130501] = counts[101999] = 10000
    ids, freqs = q.build_empirical_shortlist(counts)
    assert ids.dtype == np.int32 and freqs.dtype == np.float32
    assert len(ids) == len(set(ids)) == len(freqs) == 65536
    assert {200001, 200008, 200000, 200007, 200018, 201818} <= set(ids[:2048])
    np.testing.assert_array_equal(ids[:2048], np.arange(200000, 202048))
    np.testing.assert_array_equal(freqs, counts[ids])
    expected = np.lexsort((np.arange(200000), -counts[:200000]))[:65536 - 2048]
    np.testing.assert_array_equal(ids[2048:], expected)
    with pytest.raises(ValueError, match="special"):
        q.build_empirical_shortlist(counts, 2047)


def _unpack_le(packed, bits):
    flags = np.unpackbits(np.asarray(packed, dtype="<u4").view("u1"), axis=-1, bitorder="little")
    return flags.reshape(len(flags), -1, bits) @ (1 << np.arange(bits))


@pytest.mark.parametrize("bits", [5, 6])
def test_cert_bitplanes_and_bound(bits):
    rng = np.random.default_rng(777)
    w = rng.standard_normal((37, 256), dtype=np.float32) * 0.125
    w[0, :64] = 0.125
    encoded = q.encode_cert_head_np(w, bits, chunk_rows=5)
    hi = _unpack_le(encoded["hi_codes"], bits - 1)
    lo = _unpack_le(encoded["lo1_u32"], 1)
    groups = w.reshape(37, 4, 64)
    bias = groups.min(-1)
    scale = (groups.max(-1) - bias) / ((1 << bits) - 1)
    expected = np.rint((groups - bias[..., None]) / np.where(scale > 0, scale, 1)[..., None])
    np.testing.assert_array_equal(2 * hi + lo, expected.reshape(w.shape))
    np.testing.assert_array_equal(encoded["scales"], scale)
    np.testing.assert_array_equal(encoded["biases"], bias)
    radius = encoded["row_r2"]
    assert radius.dtype == np.float16
    np.testing.assert_array_equal(radius, (0.5 * np.sqrt(64 * (scale ** 2).sum(-1)) * 1.002).astype("f2"))
    residual = (lo - 0.5) * np.repeat(scale, 64, axis=1)
    assert (np.linalg.norm(residual, axis=1) <= radius).all()
    x = rng.standard_normal((12, 256), dtype=np.float32)
    assert (np.abs(x @ residual.T) <= np.linalg.norm(x, axis=1)[:, None] * radius).all()


@pytest.mark.parametrize("bits", [5, 6])
def test_cert_live_mlx_quantizer(bits):
    mx = pytest.importorskip("mlx.core")
    w = np.random.default_rng(123).standard_normal((64, 6656), dtype=np.float32) * 0.02
    encoded = q.encode_cert_head_np(w, bits, affine="mlx")
    packed, scales, biases = mx.quantize(mx.array(w).astype(mx.bfloat16), bits=bits, group_size=64)
    ref = _unpack_le(np.asarray(packed), bits)
    np.testing.assert_array_equal(_unpack_le(encoded["hi_codes"], bits - 1), ref >> 1)
    np.testing.assert_array_equal(_unpack_le(encoded["lo1_u32"], 1), ref & 1)
    np.testing.assert_array_equal(encoded["biases"], np.asarray(biases.astype(mx.float32)))
    np.testing.assert_array_equal(encoded["scales"], np.asarray(scales.astype(mx.float32)))
    radius = 0.5 * mx.sqrt(mx.sum(scales.astype(mx.float32) ** 2, axis=1) * 64) * 1.002
    np.testing.assert_array_equal(encoded["row_r2"], np.asarray(radius.astype(mx.float16)))


def _schema(cfg, draft=False):
    h, mid, v = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    qdim = cfg["num_attention_heads"] * 128
    kv = cfg["num_key_value_heads"] * 128
    expected, shapes = {}, {}

    def bf(name, *shape):
        expected[name] = ("BF16", shape)

    if draft:
        dc = cfg["dflash_config"]
        shapes["fc"] = (h, h * len(dc["target_layer_ids"]))
        bf("hidden_norm.weight", h)
        bf("norm.weight", h)
        bf("candidate_selector.hidden_projection.weight", dc["selector_rank"], h)
        for codebook in ("predecessor", "successor"):
            bf("candidate_selector." + codebook + "_codebook", v, dc["selector_rank"])
    else:
        bf("model.embed_tokens.weight", v, h)
        bf("model.norm.weight", h)
        expected["lm_head.hi_codes"] = ("U32", (v, h * 5 // 32))
        expected["lm_head.lo1_u32"] = ("U32", (v, h // 32))
        expected["lm_head.row_r2"] = ("F16", (v,))
        for name in ("scales", "biases"):
            bf("lm_head." + name, v, h // 64)
    for i in range(cfg["num_hidden_layers"]):
        p = ("" if draft else "model.") + f"layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            bf(p + name + ".weight", h)
        for proj in ("k_proj", "v_proj"):
            if draft:
                shapes[p + "self_attn." + proj] = (kv, h)
            else:
                bf(p + "self_attn." + proj + ".weight", kv, h)
        if draft:
            for name in ("q_norm", "k_norm"):
                bf(p + "self_attn." + name + ".weight", 128)
            for name in ("attention_conv", "mlp_conv"):
                bf(p + name + ".base_kernel", 2, 2, h)
                shapes[p + name + ".kernel_projection"] = (4 * h // 16, h)
        else:
            for name in ("pre_feedforward_layernorm", "post_feedforward_layernorm"):
                bf(p + name + ".weight", h)
            shapes[p + "self_attn.gate_proj"] = (qdim, h)
        shapes[p + "self_attn.q_proj"] = (qdim, h)
        shapes[p + "self_attn.o_proj"] = (h, qdim)
        for proj in ("gate_proj", "up_proj"):
            shapes[p + "mlp." + proj] = (mid, h)
        shapes[p + "mlp.down_proj"] = (h, mid)
    assert cfg["trellis_format"] == "pair1-w16-v1"
    assert set(cfg["trellis"]) == set(shapes)
    for path, (m, k) in shapes.items():
        n = cfg["trellis"][path]
        assert type(n) is int and n in RATES
        if draft:
            assert n == 48
        m = (m + 127) // 128 * 128
        k = (k + 127) // 128 * 128
        expected[path + ".trellis"] = ("U32", (m // 32, k // 16, 2, n // 2))
        expected[path + ".suh"] = ("F16", (k,))
        expected[path + ".svh"] = ("F16", (m,))
    return expected


def _verify_tensor_file(path, expected):
    mx = pytest.importorskip("mlx.core")
    with path.open("rb") as inp:
        length, = struct.unpack("<Q", inp.read(8))
        assert (length + 8) % 16384 == 0
        header = json.loads(inp.read(length))
    assert set(header) == set(expected)
    dtypes = {"U32": mx.uint32, "BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32, "I32": mx.int32}
    arrays = mx.load(str(path))
    mx.eval(arrays)
    assert set(arrays) == set(expected)
    offset = 0
    with safe_open(str(path), framework="numpy") as f:
        assert set(f.keys()) == set(expected)
        for key, meta in header.items():
            dtype, shape = expected[key]
            assert (meta["dtype"], tuple(meta["shape"])) == (dtype, shape)
            assert tuple(f.get_slice(key).get_shape()) == shape
            assert (arrays[key].dtype, tuple(arrays[key].shape)) == (dtypes[dtype], shape)
            start, stop = meta["data_offsets"]
            assert offset == start
            if stop - start >= 64:
                assert (length + 8 + start) % 64 == 0
            offset = stop
            if dtype != "BF16":
                np.testing.assert_array_equal(np.asarray(arrays[key]), f.get_tensor(key))
    assert path.stat().st_size == 8 + length + offset
    return offset


def test_end_to_end_synthetic_checkpoint(tmp_path):
    start = time.monotonic()
    report = q.run_synthetic_dryrun(tmp_path)
    assert time.monotonic() - start < 5
    assert report == json.loads((tmp_path / "eval_report.json").read_text())
    assert report["synthetic"] is True and report["passed"] is True
    assert set(report["per_domain"]) == {"wiki", "code", "math", "chat"}
    assert 1 <= report["macro"]["tau"] <= 16
    assert 0 < report["macro"]["kl"] < 0.5
    plan = json.loads((tmp_path / "allocation_plan.json").read_text())
    payload = 0
    for folder in ("target", "dflash2"):
        path = tmp_path / folder
        cfg = json.loads((path / "config.json").read_text())
        if folder == "target":
            assert cfg["trellis"] == plan["trellis"]
            assert cfg["num_hidden_layers"] == 2 and cfg["embed_mode"] == "bf16"
        else:
            assert cfg["num_hidden_layers"] == 5 and cfg["is_causal"] is False
            assert cfg["dflash_config"]["block_size"] == 16
            assert cfg["dflash_config"]["target_layer_ids"] == [0, 1]
        payload += _verify_tensor_file(path / "model.safetensors", _schema(cfg, folder == "dflash2"))
    payload += _verify_tensor_file(tmp_path / "dflash2" / "shortlist.safetensors",
                                   {"shortlist_ids": ("I32", (512,)), "shortlist_frequencies": ("F32", (512,))})
    assert payload == plan["budget"]["artifact_payload_bytes"]
    manifest = (tmp_path / "SHA256SUMS").read_text().splitlines()
    names = set()
    for entry in manifest:
        digest, name = entry.split("  ", 1)
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
        names.add(name)
    assert len(names) == len(manifest) == 7
    assert names | {"SHA256SUMS"} == {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}


def test_cpu_cli_omitted_embedding_no_torch(tmp_path):
    # Import blocking also covers optional imports hidden in a dry-run-only function.
    script = """
import runpy, sys
sys.modules['torch'] = None
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    cmd = [sys.executable, "-B", "-c", script, str(BUILDER), "--dry-run-synthetic", "--out-dir", str(tmp_path),
           "--scale-dtype", "f32", "--embed-mode", "omit", "--lm-head-mode", "cert4p1"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
    assert result.returncode == 0, result.stderr
    with safe_open(str(tmp_path / "target/model.safetensors"), framework="numpy") as f:
        assert "model.embed_tokens.weight" not in f.keys()
        assert f.get_tensor("lm_head.hi_codes").shape == (512, 32)
        assert f.get_tensor("model.layers.0.self_attn.q_proj.suh").dtype == np.float32


def test_aligned_writer_sorts_nonmultiple_last(tmp_path):
    path = tmp_path / "aligned.safetensors"
    tensors = {"short": np.ones(3, np.float16), "weights": np.ones((33, 128), np.float32),
               "other": np.ones(1024, np.uint32)}
    q.write_aligned_safetensors(path, tensors)
    _verify_tensor_file(path, {"short": ("F16", (3,)), "weights": ("F32", (33, 128)), "other": ("U32", (1024,))})


def test_guard_rejects_domain_regression():
    before = {"a": 0.10, "b": 0.10}
    assert not q._guard_accepts(before, {"a": 0.01, "b": 0.11})
    assert not q._guard_accepts(before, {"a": 0.02, "b": float("nan")})
    assert not q._guard_accepts(before, before)
    assert q._guard_accepts(before, {"a": 0.07, "b": 0.08})


def test_cosine_lr_and_full_rank_hessian_defaults():
    lrs = [q._cosine_lr(s, 200, 6e-4) for s in range(200)]
    assert lrs[0] < lrs[19] == pytest.approx(6e-4)
    assert lrs[19] > lrs[100] > lrs[-1] == pytest.approx(6e-5, rel=1e-2)
    # Default calibration tokens for Gram Hessians must exceed mlp.down_proj width (19968) by >= 2x.
    assert 64 * 1024 >= 2 * q.GLIMMER.intermediate


def test_glimmer_taps_capture_layer_outputs():
    rng = np.random.default_rng(7)
    data = q._synthetic_retained(q.TINY, False, rng)
    for name, shape in q._matrix_shapes(q.TINY).items():
        data[name + ".weight"] = rng.standard_normal(shape, dtype=np.float32) * 0.05
    model = q.MuseGlimmerTextModel(q._NumpyOps(data), q.TINY)
    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    emb = model.embed(ids)
    out0 = model.layer(emb, 0)
    out1 = model.layer(out0, 1)
    _, taps = model(ids, taps=True)
    expected = np.concatenate([out0, out1], axis=-1)
    np.testing.assert_allclose(taps, expected, rtol=0, atol=1e-6)
    assert not np.allclose(taps[..., :q.TINY.h], emb)


def test_production_config_and_schema():
    target, draft = q._configs(q.GLIMMER)
    assert target["num_hidden_layers"] == 52 and draft["num_hidden_layers"] == 5
    assert target["layer_types"].count("sliding_attention") == 39
    assert target["layer_rope_theta"] == [500000.0, 500000.0, 500000.0, 0.0] * 13
    assert target["target_layer_ids"] == draft["dflash_config"]["target_layer_ids"] == [1, 13, 25, 37, 49]
    assert draft["dflash_config"]["mask_token_id"] == 201818
    assert draft["num_key_value_heads"] == 8 and target["num_key_value_heads"] == 2
    assert q._normalised_key("model.language_model.embed_tokens.weight", False) == "model.embed_tokens.weight"
    shapes = q._matrix_shapes(q.GLIMMER, True)
    assert len(shapes) == 46 and shapes["fc"] == (6656, 33280)
    assert shapes["layers.3.mlp_conv.kernel_projection"] == (1664, 6656)
    assert q._retained_shapes(q.GLIMMER, True)["layers.2.attention_conv.base_kernel"] == (2, 2, 6656)


def _offer(ident, **changes):
    row = dict(id=ident, num_gpus=1, gpu_name="H200", gpu_ram=143771, reliability=0.99,
               verification="verified", rentable=True, rented=False, inet_down=1100, disk_space=256,
               storage_cost=0.36, dph_total=4.4, inet_down_cost=0.004, inet_up_cost=0.006)
    return {**row, **changes}


@pytest.fixture
def plan(tmp_path):
    # No subcommand other than these two read-only operations is accepted.
    mock = tmp_path / "vastai"
    mock.write_text("""#!/usr/bin/env python3
import os, sys, json
with open(os.environ["CALL_LOG"], "a") as f:
    print(json.dumps(sys.argv[1:]), file=f)
if sys.argv[1:] == ["show", "user", "--raw"]:
    print(json.dumps(dict(credit=os.environ["MOCK_CREDIT"], private="sensitive-marker")))
elif sys.argv[1:3] == ["search", "offers"] and "--raw" in sys.argv:
    print(os.environ["MOCK_OFFERS"])
else:
    raise SystemExit(89)
""")
    mock.chmod(0o700)
    log = tmp_path / "calls"
    destination = tmp_path / "not created"
    if shutil.disk_usage(tmp_path).free < 30 * (1 << 30):
        for vol in sorted(Path("/Volumes").glob("*")):
            if vol.is_mount() and "time machine" not in vol.name.casefold() and not vol.name.casefold().startswith("macintosh hd"):
                try:
                    if os.access(vol, os.W_OK | os.X_OK) and shutil.disk_usage(vol).free >= 30 * (1 << 30):
                        destination = vol / f".glimmer-dryrun-probe-{os.getpid()}-not-created"
                        break
                except OSError:
                    continue

    def invoke(offers, *flags, allow=True, credit="21.50"):
        # Always pin the mock first. Do not consult the actual CLI during tests.
        log.write_text("")
        env = dict(PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}", HOME=str(tmp_path),
                   GLIMMER_OUT_DIR=str(destination), CALL_LOG=str(log), MOCK_CREDIT=credit,
                   MOCK_OFFERS=json.dumps(offers), PYTHONDONTWRITEBYTECODE="1")
        cmd = ["bash", str(LAUNCHER), *flags]
        if allow:
            cmd.append("--allow-internal-ssd")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15, check=False)
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        assert all(call[:2] in (["show", "user"], ["search", "offers"]) for call in calls)
        assert "sensitive-marker" not in result.stdout + result.stderr
        assert not destination.exists()
        return result, calls

    return invoke


def test_launch_syntax_storage_and_cleanup():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    assert os.access(LAUNCHER, os.X_OK)
    text = LAUNCHER.read_text()
    assert "set -euo pipefail" in text
    assert text.index("if [[ $MODE != execute ]]") < text.index("create instance")
    assert text.index("trap cleanup EXIT") < text.index("create instance")
    assert "trap 'exit 130' INT" in text and "trap 'exit 143' TERM" in text
    assert "nohup" in text and "DEADLINE + 180" in text and 'kill "$WATCHDOG_PID"' in text
    assert 'call("destroy", "instance", ident, "-y", "--raw")' in text and 'call("show", "instances"' in text
    assert "--ssh-key" in text and "IdentitiesOnly=yes" in text
    assert "timeout --kill-after" in text
    assert "rsync -a --partial --inplace" in text and "fetch_file" in text and "RSH_WRAPPER" in text
    assert "SHA256SUMS" in text and "lamq6 repack-glimmer" in text
    assert "--lm-head-mode keep --bf16-embed-src" in text
    for path in (LAUNCHER, BUILDER):
        source = path.read_text()
        assert not re.search(r"/(?:Users|home)/[\w.-]+|/Volumes/[\w.-]+|\.ts\.net\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", source)
        assert not re.search(r"(?i)vast_api_key|--api-key|\.vast_api_key|hf_[a-z0-9]{24,}", source)


def test_launch_plan_credit_and_costs(plan):
    offers = [_offer(1, gpu_name="B200", gpu_ram=182000, dph_total=3.1), _offer(2),
              _offer(3, dph_total=3.4, inet_down_cost=0.036), _offer(4, dph_total=2.1, inet_up_cost=0.1)]
    for flags, expected in (([], "2"), (["--dry-run"], "2"), (["--offer-id", "1"], "1")):
        result, calls = plan(offers, *flags)
        assert result.returncode == 0, result.stderr
        assert [row[:2] for row in calls] == [["show", "user"], ["search", "offers"]]
        assert "Dry run" in result.stdout
        fields = dict(re.findall(r"(\w+)=([.\w]+)", result.stdout))
        assert fields["OFFER_ID"] == expected
        assert Decimal(fields["TRANSFER_USD"]) == Decimal("0.342")
        assert Decimal(fields["STORAGE_DPH"]) == Decimal("0.10")
        hourly = Decimal(fields["HOURLY_USD"])
        assert hourly == (Decimal("4.50") if expected == "2" else Decimal("3.20"))
        total = hourly * (int(fields["MAX_RUNTIME_SEC"]) + 180) / 3600 + Decimal("0.842")
        assert total == Decimal(fields["PLANNED_MAX_USD"]) <= Decimal("18.00")
        assert total + hourly / 3600 > 18
    assert plan(offers, "--max-budget-usd", "18.01")[0].returncode != 0
    assert plan(offers, credit="17.99")[0].returncode != 0
    assert plan(offers, "--offer-id", "3")[0].returncode != 0
    assert plan(offers, "--offer-id", "4")[0].returncode != 0


@pytest.mark.parametrize("bad", [
    {"inet_down_cost": 0.036}, {"inet_up_cost": 0.1}, {"inet_down_cost": 36}, {"inet_up_cost": 100},
    {"storage_cost": 0.41}, {"verified": False}, {"rentable": False}, {"reliability": 0.979},
    {"num_gpus": 2}, {"gpu_ram": 139 * 1024}, {"inet_down": 999}, {"disk_space": 199}, {"dph_total": 4.51},
    {"gpu_name": "B200", "gpu_ram": 175 * 1024, "dph_total": 7.81}, {"gpu_name": "A100"},
    {"inet_down_cost": None}, {"dph_total": "NaN"},
])
def test_launch_denies_ineligible_offer(plan, bad):
    result, calls = plan([_offer(7, **bad)], "--dry-run", "--offer-id", "7")
    assert len(calls) == 2
    assert result.returncode != 0 and "No eligible offer" in result.stderr


def test_launch_refuses_internal_storage_before_account_queries(plan):
    result, calls = plan([_offer(1)], "--dry-run", "--out-dir", "/", allow=False)
    assert result.returncode != 0 and "internal SSD" in result.stderr
    assert calls == []

