"""Small, local reproductions of Glimmer HF layouts and PAIR1 Metal parity tests."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors import safe_open

from runtime_mlx.common.hot_embed import HotEmbedTable
from runtime_mlx.common.native_metal import loader
from runtime_mlx.common.safetensors_stream import open_safetensors_header
from runtime_mlx.common.weight_codecs import BF12Matrix, ZP16Scales, bf12_exact_dequant, decode_zp16
from runtime_mlx.glimmer import repack, stq_reference
from runtime_mlx.glimmer.bundle import detect_dflash2_format, inspect_glimmer, is_clean_mmap_safetensors
from runtime_mlx.glimmer.config import GlimmerConfig, normalize_glimmer_module_path
from runtime_mlx.glimmer.model import encode_cert_affine_bitplanes
from runtime_mlx.glimmer.native import GLIMMER_LIN_STQ, GlimmerNativeDecodeEngine, build_linear_desc
from runtime_mlx.glimmer.stq_reference import STQLinear, can_fuse_stq, derive_stq_dims, stq_decode_code_matrix_cpu

H, V = 128, 96
LAYER = "model.layers.0"
ATTN = f"{LAYER}.self_attn"
MLP = f"{LAYER}.mlp"
QKVG = tuple(f"{ATTN}.{name}_proj" for name in ("q", "k", "v", "gate"))
GATE_UP = (f"{MLP}.gate_proj", f"{MLP}.up_proj")
DIMS = {
    QKVG[0]: (256, H), QKVG[1]: (128, H), QKVG[2]: (128, H), QKVG[3]: (256, H),
    f"{ATTN}.o_proj": (H, 256),
    GATE_UP[0]: (256, H), GATE_UP[1]: (256, H), f"{MLP}.down_proj": (H, 256),
}
CODEBOOKS = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")


@pytest.fixture
def rng():
    return np.random.default_rng(573)


def _dense(rng, shape, dtype=mx.bfloat16):
    return mx.array(rng.normal(0, 0.08, size=shape).astype(np.float32), dtype=dtype)


def _affine(rng, shape, bits=4, gs=64, dtype=mx.bfloat16):
    packed = mx.quantize(_dense(rng, shape, dtype), bits=bits, group_size=gs)
    return dict(zip(("weight", "scales", "biases"), packed, strict=True))


def _stq(rng, n=48, shape=(H, H), dtype=mx.float16):
    dout, din = shape
    k, m = (din + 127) // 128 * 128, (dout + 127) // 128 * 128
    codes = rng.integers(0, 1 << 32, size=(m // 32, k // 16, 2, n // 2), dtype=np.uint32)
    return {
        "trellis": mx.array(codes),
        "suh": mx.array(rng.choice([-1, 1], k) * rng.uniform(0.7, 1.3, k), dtype=dtype),
        "svh": mx.array(rng.uniform(-0.02, 0.02, m), dtype=dtype),
    }


def _flat(modules, prefix=""):
    return {f"{prefix}{name}.{suffix}": t for name, sub in modules.items() for suffix, t in sub.items()}


def _config(**overrides):
    text = {
        "model_type": "muse_glimmer_text", "hidden_size": H, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
        "intermediate_size": 256, "vocab_size": V, "eos_token_id": 200001,
    }
    return {
        "model_type": "muse_glimmer", "text_config": text, "eos_token_id": [200001, 200008],
        **overrides,
    }


def _checkpoint(root, cfg, *shards, indexed=True):
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    index = {}
    for i, tensors in enumerate(shards, 1):
        filename = "model.safetensors" if len(shards) == 1 else f"model-{i:05}-of-{len(shards):05}.safetensors"
        mx.save_safetensors(str(root / filename), tensors)
        index.update(dict.fromkeys(tensors, filename))
    if indexed and len(shards) > 1:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return root


def _exact(got, expected):
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    np.testing.assert_array_equal(
        np.asarray(mx.contiguous(got).view(mx.uint8)),
        np.asarray(mx.contiguous(expected).view(mx.uint8)),
    )


def _exact_tensors(got, expected):
    assert got.keys() == expected.keys()
    for key in expected:
        _exact(got[key], expected[key])


def _check_shard(path):
    """Verify standard safetensors extents and MLX zero-copy access to each payload."""
    assert is_clean_mmap_safetensors(path, min_align=64)
    fh, header, base = open_safetensors_header(path)
    with fh:
        data = loader.map_readonly_weights(fh.fileno(), path.stat().st_size)
    assert base % 16384 == 0
    assert not data.flags.writeable
    tensors = mx.load(str(path))
    with safe_open(str(path), framework="numpy") as f:
        assert set(f.keys()) == set(tensors)
        for name, value in tensors.items():
            assert tuple(f.get_slice(name).get_shape()) == value.shape
    end = 0
    for name, meta in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        lo, hi = meta["data_offsets"]
        assert lo == end
        end = hi
        assert hi - lo == tensors[name].nbytes
        if hi - lo >= 64 and not name.endswith((".esc", ".row_ptr", ".row_r2")):
            assert (base + lo) % 64 == 0, name
        assert "vision" not in name and "multi_modal_projector" not in name
        raw = mx.from_dlpack(data[base + lo : base + hi], copy=False)
        assert loader.mx_ptr_view(raw).ptr == data.ctypes.data + base + lo
        mapped = raw.view(tensors[name].dtype).reshape(tensors[name].shape)
        _exact(mapped, tensors[name])
    assert base + end == data.size
    return tensors


def _repack(src, dst, **kwargs):
    assert repack.repack_glimmer(src, dst, **kwargs) == dst
    info = inspect_glimmer(dst)
    assert info is not None and info.clean_mmap
    files = {f.relative_to(dst).as_posix(): _check_shard(f) for f in dst.rglob("*.safetensors")}
    weights = {}
    for name in info.manifest["shards"]:
        assert weights.keys().isdisjoint(files[name])
        weights.update(files[name])
    return info, weights, files


def _fwht(x):
    # Independent Sylvester matrix, not the MLX rotation used by STQLinear.
    h = np.ones((1, 1), dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (x.reshape(-1, 128) @ (h * np.float32(128**-0.5))).reshape(x.shape)


def _reference(x, lin, codes):
    padded = np.pad(np.asarray(x.astype(mx.float32)), ((0, 0), (0, lin.it * 16 - lin.in_features)))
    rot = _fwht(padded * np.asarray(lin.suh))
    y = _fwht(rot @ codes.astype(np.float32)) * np.asarray(lin.svh)
    return y[:, :lin.out_features]


@pytest.mark.parametrize("n", [32, 40, 48, 56, 64])
@pytest.mark.parametrize("scale_dtype", [mx.float16, mx.float32])
def test_pair1_metal_decode_gemv_and_nax(rng, n, scale_dtype):
    assert mx.default_device() == mx.gpu
    din, dout = 197, 173
    sub = _stq(rng, n, (dout, din), scale_dtype)
    lin = STQLinear(**sub, in_features=din, out_features=dout, n=n)
    assert (lin.op, lin.it, lin.out_features, lin.bpw) == (8, 16, dout, n / 16)
    assert STQLinear(**sub).out_features == lin.op * 32
    assert lin.suh.dtype == lin.svh.dtype == scale_dtype
    assert lin.suh_f16.dtype == lin.svh_f16.dtype == mx.float16
    codes = stq_decode_code_matrix_cpu(sub["trellis"], n=n)
    metal = np.asarray(lin.decode_code_matrix(use_metal=True))
    assert metal.dtype == codes.dtype == np.float16
    np.testing.assert_array_equal(metal.view(np.uint16), codes.view(np.uint16))
    assert np.max(np.abs(metal - codes)) == 0.0

    # T=1 exercises GEMV. NAX uses one tile at T=8 and two tiles at T=20.
    for t in (1, 8, 20):
        x = _dense(rng, (t, 2 * din))[:, 1::2]
        y = lin(x)
        assert y.shape == (t, dout) and y.dtype == x.dtype
        ref = _reference(x, lin, codes)
        assert np.max(np.abs(np.asarray(y.astype(mx.float32)) - ref)) < 1e-3
        _exact(y, lin(mx.contiguous(x)))

    x = _dense(rng, (2, din), mx.float32)
    ref = _reference(x, lin, codes)
    np.testing.assert_allclose(np.asarray(lin(x)), ref, atol=1e-5, rtol=0)
    w = np.asarray(lin.dequantize_weight())
    assert w.shape == (dout, din)
    np.testing.assert_allclose(np.asarray(x) @ w.T, ref, atol=1e-5, rtol=0)


def test_pair1_chunking_and_dimensions(rng, monkeypatch):
    sub = _stq(rng)
    lin = STQLinear(**sub, in_features=107, out_features=89)
    x = _dense(rng, (3, 177, 214), mx.float16)[..., ::2]
    dispatches = []
    nax = stq_reference._stq_nax

    def checked_nax(rows, *args):
        dispatches.append(rows.shape[0])
        return nax(rows, *args)

    monkeypatch.setattr(stq_reference, "_stq_nax", checked_nax)
    y = lin(x)
    assert y.shape == (3, 177, 89)
    if getattr(mx.metal, "is_nax_available", lambda: False)():
        assert dispatches == [512, 19]
    ref = _reference(x.reshape(-1, 107), lin, stq_decode_code_matrix_cpu(lin.trellis))
    assert np.max(np.abs(np.asarray(y).reshape(-1, 89) - ref)) < 1e-3
    assert lin(mx.zeros((2, 0, 107))).shape == (2, 0, 89)
    with pytest.raises(ValueError, match="last dim"):
        lin(mx.zeros((1, 108)))
    with pytest.raises(ValueError, match="out_features"):
        derive_stq_dims(**sub, out_features=129)
    with pytest.raises(ValueError, match="rate mismatch"):
        derive_stq_dims(**sub, n=64)


@pytest.mark.parametrize(
    ("n", "suffix"),
    [(32, "2bit"), (40, "2p5bit"), (48, "3bit"), (56, "3p5bit"), (64, "4bit")],
)
def test_pair1_native_test_linear(rng, n, suffix):
    din, dout = 125, 173
    lin = STQLinear(**_stq(rng, n, (dout, din)), in_features=din, out_features=dout)
    pinned = []
    desc = build_linear_desc(lin, pinned)
    assert (desc.kind, desc.M, desc.K, desc.aux) == (GLIMMER_LIN_STQ, dout, din, n)
    assert desc.aux2 == (lin.op << 16) | lin.it
    codes = stq_decode_code_matrix_cpu(lin.trellis)
    with closing(GlimmerNativeDecodeEngine()) as engine:
        assert engine.has_kernel(f"lamq_stq_gemv_{suffix}_bf16")
        for t in (1, 8):
            x = _dense(rng, (t, din))
            y = mx.zeros((t, dout), dtype=mx.bfloat16)
            mx.eval(x, y)
            rc = engine._lib.glimmer_test_linear(
                engine.handle, ctypes.byref(desc), t, 0, loader.mx_ptr_view(x), loader.mx_ptr_view(y)
            )
            assert rc == 0
            actual = np.asarray(y.astype(mx.float32))
            assert np.max(np.abs(actual - _reference(x, lin, codes))) < 1e-3
            assert np.max(np.abs(actual - np.asarray(lin(x).astype(mx.float32)))) < 1e-3


def test_pair1_fusion_requires_identical_input_bits_and_geometry(rng):
    sub = _stq(rng, dtype=mx.float32)
    signs = np.ones(H, dtype=np.float32)
    signs[0] = 0.0
    sub["suh"] = mx.array(signs.copy())
    signs[0] = -0.0
    assert can_fuse_stq([sub, sub], out_features_list=[H, H])
    for other in (
        {**sub, "suh": mx.array(signs)},
        {**sub, "suh": sub["suh"].astype(mx.float16)},
        {**sub, "trellis": _stq(rng, 56)["trellis"]},
        _stq(rng, shape=(H, 2 * H), dtype=mx.float32),
    ):
        assert not can_fuse_stq([sub, other], out_features_list=[H, H])
    assert not can_fuse_stq([sub, sub], out_features_list=[H, H - 1])


def test_nested_config_normalizes_rates_overrides_and_eos():
    cfg_raw = _config(
        trellis={f"language_model.{name}": n for name, n in zip(QKVG, (40, 48, 56, 64), strict=True)},
        quantization_config={
            "bits": 4, "group_size": 128,
            "language_model.lm_head": {"bits": 6, "group_size": 64},
            "model.language_model.layers.0.mlp.up_proj": {"bits": 3},
            f"language_model.{GATE_UP[0]}": {"group_size": 64},
        },
    )
    cfg_raw["text_config"].update(eos_token_id=200008, quantization=None, trellis=None)
    cfg = GlimmerConfig.from_dict(cfg_raw)
    assert cfg.eos_token_id == [200001, 200008]
    assert cfg.trellis_rates() == (40, 48, 56, 64)
    for module, n in zip(QKVG, (40, 48, 56, 64), strict=True):
        for alias in (module, f"language_model.{module}", module.replace("model.", "model.language_model.")):
            assert normalize_glimmer_module_path(alias) == module
            assert cfg.trellis_n_for(alias) == n
    assert cfg.trellis_n_for("lm_head") is None
    assert cfg.affine_quant_for("lm_head") == (6, 64)
    assert cfg.affine_quant_for(f"language_model.{GATE_UP[1]}") == (3, 128)
    assert cfg.affine_quant_for(GATE_UP[0]) == (4, 64)
    assert cfg.affine_quant_for("model.embed_tokens") == (4, 128)
    assert normalize_glimmer_module_path("language_model.lm_head.weight") == "lm_head.weight"
    assert normalize_glimmer_module_path("model.language_model.embed_tokens.weight") == "model.embed_tokens.weight"
    assert GlimmerConfig.from_dict({"config": cfg.to_dict()}).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("n,dtype,head_bits", [(48, mx.float32, 4), (56, mx.float32, 5), (64, mx.float16, 5)])
@pytest.mark.parametrize("shared", [True, False])
def test_layerfit_sharded_hf_and_repack(tmp_path, rng, n, dtype, head_bits, shared):
    modules = {name: _stq(rng, n, shape, dtype) for name, shape in DIMS.items()}
    for group in (QKVG, GATE_UP):
        # Two distinct FP32 values can become identical after the requested F16 conversion.
        su = np.ones(H, dtype=np.float32)
        for i, name in enumerate(group):
            if not shared and i == len(group) - 1:
                su[0] = 1.00001 if dtype == mx.float32 else -1
            modules[name]["suh"] = mx.array(su.copy(), dtype=dtype)
    embed = _affine(rng, (V, H), bits=4)
    head = _affine(rng, (V, H), bits=head_bits)
    cfg = _config(
        trellis={f"language_model.{key}": n for key in modules},
        quantization={
            "bits": 4, "group_size": 64,
            "vision_tower.layers.0.attn.v_proj": {"bits": 8, "group_size": 32},
        },
    )
    vision = {
        "model.vision_tower.layers.0.attn.v_proj.scales": mx.ones((64, 2)),
        "vision_adapter.fc1.weight": mx.ones((64, 64)),
        "vision_projection.weight": mx.ones((64, 64)),
        "multi_modal_projector.weight": mx.ones((64, 64)),
    }
    norm = _dense(rng, (H,))
    raw = _flat(modules, "language_model.")
    src = _checkpoint(
        tmp_path / "layerfit", cfg,
        _flat({"model.embed_tokens": embed, "lm_head": head}, "language_model."),
        {k: v for k, v in raw.items() if k.endswith(".trellis")},
        {**{k: v for k, v in raw.items() if not k.endswith(".trellis")},
         "language_model.model.norm.weight": norm, **vision},
    )
    hf = inspect_glimmer(src)
    assert hf.weight_recipe == "stq" and hf.has_stq
    assert hf.stq_rates == (n,)
    assert hf.scale_dtype == ("BF16,F32" if dtype == mx.float32 else "BF16,F16")
    assert hf.norm_dtype == "BF16" and hf.config["eos_token_id"] == [200001, 200008]
    assert GlimmerConfig.from_path(src).trellis_n_for(QKVG[0]) == n

    info, weights, _ = _repack(src, tmp_path / "packed", lm_head_mode="keep",
                                stq_scale_dtype="keep" if shared else "float16")
    assert info.has_hot_embed and info.has_stq and info.stq_rates == (n,)
    assert info.weight_recipe == "stq"
    assert info.manifest["fused_qkvg_layers"] == info.manifest["fused_gate_up_layers"] == int(shared)
    assert not any("vision" in k for k in info.config["quantization"])
    assert info.config["eos_token_id"] == [200001, 200008]
    if shared:
        for group, fused in ((QKVG, f"{ATTN}.qkvg_proj"), (GATE_UP, f"{MLP}.gate_up_proj")):
            parts = [modules.pop(name) for name in group]
            modules[fused] = {
                "trellis": mx.concatenate([sub["trellis"] for sub in parts], axis=0),
                "suh": parts[0]["suh"],
                "svh": mx.concatenate([sub["svh"] for sub in parts]),
            }
    else:
        for sub in modules.values():
            for key in ("suh", "svh"):
                sub[key] = sub[key].astype(mx.float16)
    assert info.config["trellis"] == {k: n for k in modules}
    assert info.manifest["linear_counts"]["stq"] == len(modules)
    _exact_tensors(weights, {**_flat(modules), **_flat({"lm_head": head}), "model.norm.weight": norm})
    with HotEmbedTable(tmp_path / "packed/hot_embed.bf16", V, H, use_mmap=True) as table:
        ref = mx.dequantize(embed["weight"], embed["scales"], embed["biases"], bits=4, group_size=64)
        _exact(table.lookup_mlx(mx.arange(V)), ref)


@pytest.mark.parametrize("indexed", [False, True])
def test_header_probe_late_shards_and_vision_only_decoys(tmp_path, rng, indexed):
    shards = [
        {"model.embed_tokens.weight": _dense(rng, (V, H))},
        {"lm_head.weight": _dense(rng, (V, H))},
        {"model.norm.weight": _dense(rng, (H,), mx.float16)},
        {f"{LAYER}.input_layernorm.weight": _dense(rng, (H,), mx.float16)},
    ]
    decoys = {
        "model.vision_tower.fake.trellis": _stq(rng, 32)["trellis"],
        "vision_adapter.fc1.scales": mx.ones((64, 2)),
        "vision_projection.weight_packed": mx.zeros((64, 64), dtype=mx.uint8),
    }
    src = _checkpoint(tmp_path / "bf16", _config(), *shards, decoys, indexed=indexed)
    info = inspect_glimmer(src)
    assert info.weight_recipe == "bf16" and not info.has_stq
    assert info.norm_dtype == "F16" and info.scale_dtype is None
    last = _flat({QKVG[0]: _stq(rng, 56)})
    src = _checkpoint(tmp_path / "late", _config(), *shards, {**last, **decoys}, indexed=indexed)
    info = inspect_glimmer(src)
    assert info.weight_recipe == "stq" and info.stq_rates == (56,)
    assert info.scale_dtype == "F16"


def test_padded_stq_outputs_never_fuse(tmp_path, rng):
    cfg = _config()
    cfg["text_config"].update(head_dim=96, intermediate_size=192)
    modules = {}
    for name, rows in zip((*QKVG, *GATE_UP), (192, 96, 96, 192, 192, 192), strict=True):
        modules[name] = _stq(rng, shape=(rows, H))
        modules[name]["suh"] = mx.ones((H,), dtype=mx.float16)
    src = _checkpoint(tmp_path / "padded", cfg, _flat(modules))
    info, weights, _ = _repack(src, tmp_path / "packed")
    assert info.manifest["fused_qkvg_layers"] == info.manifest["fused_gate_up_layers"] == 0
    _exact_tensors(weights, _flat(modules))


def test_mixed_rate_stq_with_bf12_exact_kv(tmp_path, rng):
    rates = {
        QKVG[0]: 40, QKVG[3]: 48, f"{ATTN}.o_proj": 56,
        GATE_UP[0]: 48, GATE_UP[1]: 64, f"{MLP}.down_proj": 56,
    }
    modules = {name: _stq(rng, n, DIMS[name]) for name, n in rates.items()}
    modules[GATE_UP[1]]["suh"] = modules[GATE_UP[0]]["suh"]
    kv = {name: _dense(rng, DIMS[name]) for name in QKVG[1:3]}
    raw = {**_flat(modules), **{f"{k}.weight": v for k, v in kv.items()}}
    cfg = _config(trellis=rates, quantization={"bits": 4, "group_size": 64})
    src = _checkpoint(tmp_path / "mixed", cfg, {k.replace("model.", "model.language_model."): v for k, v in raw.items()})
    hf = inspect_glimmer(src)
    info, weights, _ = _repack(src, tmp_path / "packed", use_bf12_attn=True)
    for inspected in (hf, info):
        assert inspected.has_stq and inspected.weight_recipe == "stq"
        assert inspected.stq_rates == (40, 48, 56, 64)
    assert info.manifest["linear_counts"]["bf12"] == 2
    assert info.manifest["fused_qkvg_layers"] == info.manifest["fused_gate_up_layers"] == 0
    assert info.config["trellis"] == rates
    for name, dense in kv.items():
        planes = {s: weights.pop(f"{name}.{s}") for s in ("sm", "c4", "row_ptr", "esc")}
        mat = BF12Matrix(
            rows=dense.shape[0], cols=dense.shape[1], e_base=int(weights.pop(f"{name}.e_base").item()),
            n_esc=int(planes["row_ptr"][-1].item()), **planes,
        )
        _exact(bf12_exact_dequant(mat), dense)
    _exact_tensors(weights, _flat(modules))


@pytest.mark.parametrize("mode", ["cert4p1", "cert5p1", "q4", "q5", "q6", "q8", "bf16", "keep"])
@pytest.mark.parametrize("as_dir", [False, True], ids=["single-shards", "directories"])
def test_streaming_bf16_splices(tmp_path, rng, monkeypatch, mode, as_dir):
    original = _flat({"model.embed_tokens": _affine(rng, (V, H)), "lm_head": _affine(rng, (V, H), bits=5)})
    src = _checkpoint(tmp_path / "quantized", _config(), original)
    embed, head = _dense(rng, (V, H)), _dense(rng, (V, H))
    esrc = _checkpoint(tmp_path / "embedding", {}, {"model.language_model.embed_tokens.weight": embed})
    hsrc = _checkpoint(tmp_path / "head", {}, {"lm_head.weight": head})
    if not as_dir:
        esrc, hsrc = esrc / "model.safetensors", hsrc / "model.safetensors"

    # Force several bounded reads and an uneven final chunk. Reject a full tensor read in any mode.
    monkeypatch.setattr(repack, "_STREAM_CHUNK_ROWS", 17)

    def no_full_reads(self, key):
        pytest.fail(f"Materialised full tensor: {key}")

    monkeypatch.setattr(repack._StreamingCheckpointReader, "read_key", no_full_reads)
    dst = tmp_path / "packed"
    info, weights, _ = _repack(
        src, dst, bf16_embed_src=esrc, bf16_head_src=hsrc,
        lm_head_mode=mode, hot_embed=mode != "keep",
    )
    assert info.manifest["bf16_spliced"] == {"embed_tokens": True, "lm_head": True}
    assert info.manifest["lm_head"]["spliced_bf16"]
    assert info.has_cert_head == mode.startswith("cert")
    if mode == "keep":
        assert not info.has_hot_embed
        _exact(weights.pop("model.embed_tokens.weight"), embed)
    else:
        assert info.has_hot_embed
        assert (dst / "hot_embed.bf16").stat().st_size == V * H * 2
        ids = mx.array([[0, 16, 17], [V - 1, 34, 0]])
        with HotEmbedTable(dst / "hot_embed.bf16", V, H, use_mmap=True) as table:
            _exact(table.lookup_mlx(ids), embed[ids])
    if mode.startswith("cert"):
        bits = 5 if mode == "cert4p1" else 6
        expected = encode_cert_affine_bitplanes(head, bits=bits, group_size=64)
    elif mode.startswith("q"):
        bits = int(mode[1:])
        expected = dict(zip(("weight", "scales", "biases"), mx.quantize(head, bits=bits, group_size=64), strict=True))
    else:
        bits = 16
        expected = {"weight": head}
    assert info.manifest["lm_head"]["bits"] == bits
    _exact_tensors(weights, _flat({"lm_head": expected}))


@pytest.mark.parametrize("key,option", [
    ("model.language_model.embed_tokens.weight", "bf16_embed_src"), ("lm_head.weight", "bf16_head_src"),
])
def test_splice_rejects_wrong_vocab_and_non_bf16(tmp_path, key, option):
    src = _checkpoint(tmp_path / "base", _config(), {"model.norm.weight": mx.ones((H,))})
    for i, bad in enumerate((mx.zeros((V - 1, H), mx.bfloat16), mx.zeros((V, H), mx.uint32))):
        shard = tmp_path / f"wrong-{i}.safetensors"
        mx.save_safetensors(str(shard), {key: bad})
        with pytest.raises(ValueError, match="Expected BF16"):
            repack.repack_glimmer(src, tmp_path / f"out-{i}", **{option: shard})


def test_quantized_vocab_streams_across_shards(tmp_path, rng, monkeypatch):
    monkeypatch.setattr(repack, "_STREAM_CHUNK_ROWS", 19)
    modules = {
        "model.embed_tokens": _affine(rng, (V, H), 5),
        "lm_head": _affine(rng, (V, H), 4),
    }
    shards = [{f"{k}.{s}": part[s] for k, part in modules.items()} for s in ("scales", "biases", "weight")]
    src = _checkpoint(tmp_path / "quantized", _config(), *shards)
    dst = tmp_path / "packed"
    _, weights, _ = _repack(src, dst, lm_head_mode="cert4p1")
    for key, bits in (("model.embed_tokens", 5), ("lm_head", 4)):
        t = modules[key]
        ref = mx.dequantize(t["weight"], t["scales"], t["biases"], bits=bits, group_size=64)
        if key == "lm_head":
            _exact_tensors(weights, _flat({key: encode_cert_affine_bitplanes(ref, bits=5)}))
        else:
            with HotEmbedTable(dst / "hot_embed.bf16", V, H, use_mmap=True) as table:
                _exact(table.lookup_mlx(mx.arange(V)), ref)


def test_missing_shards_only_allowed_for_unused_vision_or_splice_inputs(tmp_path, rng):
    src = _checkpoint(
        tmp_path / "target", _config(),
        {"model.norm.weight": _dense(rng, (H,))},
        {"vision_projection.weight": _dense(rng, (H, H))},
    )
    head = _dense(rng, (V, H))
    partial = _checkpoint(
        tmp_path / "partial", _config(),
        {"language_model.lm_head.weight": head},
        {f"{LAYER}.input_layernorm.weight": _dense(rng, (H,))},
    )
    for folder in (src, partial):
        (folder / "model-00002-of-00002.safetensors").unlink()
    _, weights, _ = _repack(src, tmp_path / "packed", bf16_head_src=partial, lm_head_mode="bf16")
    _exact(weights["lm_head.weight"], head)
    with pytest.raises(FileNotFoundError, match="model-00002"):
        repack.repack_glimmer(partial, tmp_path / "incomplete")


@pytest.mark.parametrize("mixed", [True, False], ids=["precisit", "smartypantsnet"])
def test_affine_hf_preserves_exact_f16_and_group_geometry(tmp_path, rng, mixed):
    default = (4, 128) if mixed else (4, 64)
    params = dict.fromkeys(DIMS, default)
    if mixed:
        # QKVG differs only in group size. Gate/Up differs only in bit width.
        params.update({
            QKVG[0]: (3, 128), QKVG[1]: (3, 64), QKVG[2]: (3, 64), QKVG[3]: (3, 128),
            GATE_UP[0]: (3, 64), GATE_UP[1]: (6, 64),
        })
    qcfg = {
        "bits": default[0], "group_size": default[1],
        "vision_tower.layers.0.proj": {"bits": 8, "group_size": 32},
    }
    for k, (bits, gs) in params.items():
        if (bits, gs) != default:
            qcfg[f"language_model.{k}"] = {"bits": bits, "group_size": gs}
    modules = {k: _affine(rng, DIMS[k], bits, gs, mx.float16) for k, (bits, gs) in params.items()}
    for k in ("model.embed_tokens", "lm_head"):
        modules[k] = _affine(rng, (V, H), *default, mx.float16)
    norms = {f"{LAYER}.{name}_layernorm.weight": _dense(rng, (H,), mx.float16)
             for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")}
    norms["model.norm.weight"] = _dense(rng, (H,), mx.float16)
    src = _checkpoint(
        tmp_path / "mlx", _config(quantization=qcfg),
        _flat({k: modules[k] for k in ("model.embed_tokens", "lm_head")}, "language_model."),
        {**_flat({k: modules[k] for k in DIMS}, "language_model."),
         **{f"language_model.{k}": v for k, v in norms.items()},
         "model.vision_tower.norm.weight": mx.ones((H,)), "vision_adapter.fc.trellis": _stq(rng)["trellis"]},
    )
    hf = inspect_glimmer(src)
    assert hf.weight_recipe == ("affine_mixed" if mixed else "affine_q4_g64")
    cfg = GlimmerConfig.from_path(src)
    for k, expected in params.items():
        assert cfg.affine_quant_for(k) == expected
    info, weights, _ = _repack(src, tmp_path / "packed", hot_embed=False)
    for inspected in (hf, info):
        assert not inspected.has_stq
        assert inspected.quant_bits == ((3, 4, 6) if mixed else (4,))
        assert inspected.quant_group_sizes == ((64, 128) if mixed else (64,))
        assert inspected.scale_dtype == inspected.norm_dtype == "F16"
    assert info.manifest["linear_counts"]["zp16"] == 0
    assert info.manifest["fused_qkvg_layers"] == info.manifest["fused_gate_up_layers"] == int(not mixed)
    if mixed:
        assert info.weight_recipe == "affine_mixed"
        for k, (bits, gs) in params.items():
            assert weights[f"{k}.weight"].shape[1] * 32 == DIMS[k][1] * bits
            assert weights[f"{k}.scales"].shape[1] * gs == DIMS[k][1]
    else:
        for group, fused in ((QKVG, f"{ATTN}.qkvg_proj"), (GATE_UP, f"{MLP}.gate_up_proj")):
            parts = [modules.pop(k) for k in group]
            modules[fused] = {s: mx.concatenate([p[s] for p in parts], axis=0) for s in parts[0]}
    # Match bytes, not just dtypes. A transient BF16 cast also fails this comparison.
    _exact_tensors(weights, {**norms, **_flat(modules)})
    for k, v in weights.items():
        if k.endswith((".scales", ".biases", "layernorm.weight", "model.norm.weight")):
            assert v.dtype == mx.float16


def _draft_target(tmp_path, rng, vocab_size=V):
    cfg = _config()
    cfg["text_config"]["vocab_size"] = vocab_size
    return _checkpoint(tmp_path / "target", cfg, {"model.norm.weight": _dense(rng, (H,))})


def _draft_common(rng):
    return {
        **{k: _dense(rng, (V, 32)) for k in CODEBOOKS},
        "candidate_selector.hidden_projection.weight": _dense(rng, (32, H)),
        "layers.0.attention_conv.base_kernel": _dense(rng, (2, 2, H)),
        "layers.0.attention_conv.kernel_projection.weight": _dense(rng, (32, H)),
        "layers.0.mlp_conv.kernel_projection.weight": _dense(rng, (32, H)),
        "layers.0.input_layernorm.weight": _dense(rng, (H,)),
    }


def _draft_repack(tmp_path, rng, monkeypatch, draft, **kwargs):
    src = _draft_target(tmp_path, rng)

    def forbidden(*args, **options):
        pytest.fail("Drafter conversion must not dequantise or requantise the projection")

    dst = tmp_path / "packed"
    with monkeypatch.context() as m:
        m.setattr(mx, "dequantize", forbidden)
        m.setattr(mx, "quantize", forbidden)
        info, _, files = _repack(src, dst, drafter_src=draft, **kwargs)
    assert info.has_dflash2
    meta = info.manifest["dflash2"]
    assert meta["codebook_keys"] == list(CODEBOOKS)
    output = files[meta["weights_file"]]
    assert all(k in output and k + ".weight" not in output for k in CODEBOOKS)
    config = json.loads((dst / meta["config_file"]).read_text())
    return meta, output, config


def test_meta_int4_assistant_fractional_q4_lossless_packing(tmp_path, rng, monkeypatch):
    rows, k = 64, 512
    packed = rng.integers(0, 256, size=(rows, k // 2), dtype=np.uint8)
    scales = rng.uniform(0.002, 0.016, (rows, k // 256)).astype(np.float16)
    offsets = rng.uniform(-9, -6, (rows, k // 256)).astype(np.float16)
    common = _draft_common(rng)
    cfg = {
        "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256},
        "dflash_config": {"mask_token_id": 201818},
    }
    projection = {
        "fc.weight_packed": mx.array(packed),
        "fc.weight_scale": mx.array(scales),
        "fc.weight_offset": mx.array(offsets),
    }
    draft = _checkpoint(tmp_path / "meta", cfg, common, projection)
    source = detect_dflash2_format(draft)
    assert (source["format"], source["bits"], source["group_size"]) == ("fractional_q4", 4, 256)
    assert source["codebook_style"] == "bare" and source["scale_dtype"] == "F16"
    meta, output, config = _draft_repack(tmp_path, rng, monkeypatch, draft)
    assert meta["source_format"] == "fractional_q4"
    assert meta["format"] == "fractional_q4_to_q4_g64"
    assert meta["fractional_q4_linears"] == 1 and meta["linear_bits"] == 4
    assert "quantization_config" not in config
    assert config["quantization"]["group_size"] == 64 and config["quantization"]["bits"] == 4
    assert config["dflash_config"] == cfg["dflash_config"]
    w, sc, bi = (output.pop(f"fc.{s}") for s in ("weight", "scales", "biases"))
    _exact_tensors(output, common)
    assert w.dtype == mx.uint32 and w.shape == (rows, k // 8)
    assert sc.dtype == bi.dtype == mx.float16
    np.testing.assert_array_equal(np.asarray(w.view(mx.uint8)), packed)
    np.testing.assert_array_equal(np.asarray(sc), np.repeat(scales, 4, axis=1))
    np.testing.assert_array_equal(np.asarray(bi), np.repeat(scales * offsets, 4, axis=1))
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(rows, -1, 256)
    ref = (codes.astype(np.float32) + offsets.astype(np.float32)[..., None]) * scales.astype(np.float32)[..., None]
    actual = mx.dequantize(w, sc, bi, group_size=64, bits=4)
    assert np.max(np.abs(np.asarray(actual) - ref.reshape(rows, k))) < 1e-3
    result = detect_dflash2_format(tmp_path / "packed/dflash2")
    assert (result["format"], result["bits"], result["group_size"]) == ("affine", 4, 64)


def test_netprojects_affine_draft_keeps_q4_and_strips_codebook_suffix(tmp_path, rng, monkeypatch):
    common = _draft_common(rng)
    modules = {"fc": _affine(rng, (H, 5 * H)), "layers.0.self_attn.q_proj": _affine(rng, (H, H))}
    raw = {f"{k}.weight" if k in CODEBOOKS else k: v for k, v in common.items()}
    cfg = {"quantization": {"group_size": 64, "bits": 4}}
    draft = _checkpoint(tmp_path / "netprojects", cfg, {**raw, **_flat(modules)})
    detected = detect_dflash2_format(draft)
    assert detected["codebook_style"] == "weight_suffix"
    assert detected["format"] == "affine" and detected["bits"] == 4
    meta, output, config = _draft_repack(tmp_path, rng, monkeypatch, draft)
    assert config == cfg and meta["linear_bits"] == 4
    assert meta["affine_linears"] + meta["zp16_linears"] == len(modules)
    for name in modules:
        if f"{name}.packed_sb" in output:
            zp = ZP16Scales(output.pop(f"{name}.packed_sb"), output.pop(f"{name}.zp_lut"))
            output[f"{name}.scales"], output[f"{name}.biases"] = decode_zp16(zp)
    _exact_tensors(output, {**common, **_flat(modules)})
    assert detect_dflash2_format(tmp_path / "packed/dflash2")["codebook_style"] == "bare"


def test_dflash2_stq_preserves_pair1_tensors_and_config(tmp_path, rng, monkeypatch):
    modules = {"fc": _stq(rng, 48, (H, 5 * H), mx.float32), "layers.0.mlp.up_proj": _stq(rng)}
    cfg = {"trellis": dict.fromkeys(modules, 48), "dflash_config": {"block_size": 16}}
    weights = {**_draft_common(rng), **_flat(modules)}
    draft = _checkpoint(tmp_path / "stq", cfg, weights)
    detected = detect_dflash2_format(draft)
    assert detected["format"] == "stq" and detected["stq_rates"] == [48]
    assert detected["bits"] == 3
    meta, output, config = _draft_repack(tmp_path, rng, monkeypatch, draft, stq_scale_dtype="keep")
    assert meta["linear_bits"] == 3 and meta["stq_linears"] == 2
    assert meta["trellis"] == cfg["trellis"] and config == cfg
    _exact_tensors(output, weights)


@pytest.mark.parametrize("suffix", ["weight_packed", "trellis"])
def test_incomplete_packed_drafter_rejected(tmp_path, rng, suffix):
    draft = _checkpoint(tmp_path / "draft", {}, {f"fc.{suffix}": mx.zeros((32, 128), mx.uint8)})
    with pytest.raises(ValueError, match="Incomplete"):
        repack.repack_glimmer(_draft_target(tmp_path, rng), tmp_path / "packed", drafter_src=draft)


def test_dflash2_full_shortlist_pins_every_special_then_ranks_by_frequency(tmp_path, rng):
    vocab_size, size = 202048, 65536
    src = _draft_target(tmp_path, rng, vocab_size)
    draft = _checkpoint(tmp_path / "draft", {"dflash_config": {"mask_token_id": 201818}},
                        {"norm.weight": _dense(rng, (H,))})
    frequencies = rng.integers(1, 1000, size=vocab_size, dtype=np.int32)
    frequencies[200000:] = 0
    info, _, files = _repack(
        src, tmp_path / "packed", drafter_src=draft, shortlist_size=size, shortlist_frequencies=frequencies
    )
    meta = info.manifest["dflash2"]
    assert meta["shortlist_has_frequencies"] and meta["shortlist_size"] == size
    assert meta["shortlist_guaranteed_specials"] == 2048
    ids = np.asarray(files["dflash2/shortlist.safetensors"]["shortlist_ids"])
    assert ids.dtype == np.int32 and ids.shape == (size,)
    assert len(set(ids)) == size
    assert {200001, 200008, 200000, 200018, 201818, 200007}.issubset(ids[:2048])
    np.testing.assert_array_equal(np.sort(ids[:2048]), np.arange(200000, vocab_size))
    order = np.argsort(-frequencies[:200000], kind="stable")
    np.testing.assert_array_equal(ids[2048:], order[:size - 2048])


def test_clean_mmap_checks_payload_not_just_manifest(tmp_path, rng):
    src = _draft_target(tmp_path, rng)
    dst = tmp_path / "packed"
    info, _, _ = _repack(src, dst)
    assert info.manifest["mmap_layout"]["header_align_bytes"] == 16384
    assert info.manifest["mmap_layout"]["tensor_align_bytes"] == 64
    shard = dst / "embed_head.safetensors"
    with shard.open("r+b") as f:
        f.truncate(shard.stat().st_size - 1)
    assert not is_clean_mmap_safetensors(shard)
    assert not inspect_glimmer(dst).clean_mmap
    shard.write_bytes(b"bad")
    assert not is_clean_mmap_safetensors(shard)
    assert not is_clean_mmap_safetensors(tmp_path / "missing")


def test_preencoded_cert5p1_head_passthrough_auto(tmp_path, rng):
    """Pre-encoded Cert5p1 heads (`lm_head.hi_codes` without `lm_head.weight`) pass through under `auto`."""
    head_bf16 = _dense(rng, (V, H))
    planes = encode_cert_affine_bitplanes(head_bf16, bits=6, group_size=64)
    tensors = {
        "language_model.model.embed_tokens.weight": _dense(rng, (V, H)),
        "language_model.model.norm.weight": _dense(rng, (H,)),
        **{f"language_model.lm_head.{k}": v for k, v in planes.items()},
    }
    cfg = _config()
    cfg["text_config"]["num_hidden_layers"] = 0
    src = _checkpoint(tmp_path / "src", cfg, tensors)
    info, weights, _ = _repack(src, tmp_path / "packed", lm_head_mode="auto")
    assert info.manifest["lm_head"]["mode"] == "keep"
    assert "lm_head.hi_codes" in weights and "lm_head.lo1_u32" in weights
    assert "lm_head.weight" not in weights
    _exact(weights["lm_head.hi_codes"], planes["hi_codes"])
    _exact(weights["lm_head.lo1_u32"], planes["lo1_u32"])


def test_repack_preserves_drafter_shortlist_and_copies_splice_tokenizer(tmp_path, rng):
    """Repack preserves prebuilt drafter shortlist.safetensors and copies tokenizer files from splice dir."""
    vocab_size, size = 202048, 65536
    src = _draft_target(tmp_path, rng, vocab_size)
    # Remove any tokenizer files from src and put tokenizer_config.json next to a symlinked splice shard.
    blob_dir = tmp_path / "blobs"
    snap_dir = tmp_path / "snap"
    blob_dir.mkdir()
    snap_dir.mkdir()
    real_shard = blob_dir / "embed_blob.safetensors"
    mx.save_safetensors(str(real_shard), {"model.language_model.embed_tokens.weight": _dense(rng, (vocab_size, H))})
    link_shard = snap_dir / "model-00002-of-00012.safetensors"
    link_shard.symlink_to(real_shard)
    (snap_dir / "tokenizer_config.json").write_text('{"eos_token": "<|end_of_text|>"}', encoding="utf-8")

    draft = _checkpoint(tmp_path / "draft", {"dflash_config": {"mask_token_id": 201818}},
                        {"norm.weight": _dense(rng, (H,))})
    # Write a prebuilt empirical shortlist containing all critical specials and custom ordering.
    specials = np.arange(200000, vocab_size, dtype=np.int32)
    rest = np.arange(size - len(specials), 0, -1, dtype=np.int32)
    prebuilt = np.concatenate([specials, rest])
    mx.save_safetensors(str(draft / "shortlist.safetensors"), {"shortlist_ids": mx.array(prebuilt)})

    dst = tmp_path / "packed"
    info, _, files = _repack(src, dst, bf16_embed_src=link_shard, drafter_src=draft, shortlist_size=size)
    assert info.manifest["dflash2"]["shortlist_preserved_from_drafter"] is True
    assert "shortlist_ids" not in files["dflash2/model.safetensors"]
    np.testing.assert_array_equal(np.asarray(files["dflash2/shortlist.safetensors"]["shortlist_ids"]), prebuilt)
    assert (dst / "tokenizer_config.json").is_file()


def test_hf_repack_import_dag():
    code = """
import sys
import runtime_mlx.glimmer.stq_reference
import runtime_mlx.glimmer.config
import runtime_mlx.glimmer.bundle
import runtime_mlx.glimmer.repack
forbidden = ('runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch')
loaded = [m for m in sys.modules if m.startswith(forbidden)]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True)
