"""Full-geometry parity & safety tests for the pure ObjC++ / Metal 4 Qwen4 decode engine."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.native_metal import native_metal_enabled
from runtime_mlx.qwen4 import Qwen4MLXModel
from runtime_mlx.qwen4.codec import FMT_TO_ID
from runtime_mlx.qwen4.native import can_use_native_qwen4


pytestmark = pytest.mark.skipif(
    not native_metal_enabled() or mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon Metal GPU with native Metal 4 enabled",
)


@pytest.mark.parametrize("bits", [3, 4])
def test_qwen4_packed_pair_tables(bits: int):
    """Check both ends of every possible pair of adjacent trellis states."""
    from types import SimpleNamespace

    from runtime_mlx.common.dense_stage import build_rtr_multitable
    from runtime_mlx.qwen4.native.native_decode import Qwen4NativeEngine

    raw = np.arange(4096, dtype=np.uint16).view(np.float16)
    src = mx.array(raw)
    if bits == 3:
        src = build_rtr_multitable(src, 3, 2)
    engine = SimpleNamespace(_pair_tables={}, _keep_alive=[])
    table = Qwen4NativeEngine._decode_lut(engine, 7, bits + 2, src)
    assert Qwen4NativeEngine._decode_lut(engine, 7, bits + 2, src) is table
    assert Qwen4NativeEngine._decode_lut(engine, 0, bits + 2, src) is src
    words = np.arange(1 << (12 + bits))
    idx = (words >> 1) & 8191
    values = np.asarray(table).view(np.uint16)
    np.testing.assert_array_equal(values[idx, words >> 14], words >> bits)
    np.testing.assert_array_equal(values[idx, (1 << (bits - 2)) + (words & 1)], words & 4095)


def _pack_signs_bits(signs_pm1: np.ndarray) -> np.ndarray:
    return np.packbits((signs_pm1 > 0).astype(np.uint8), axis=-1, bitorder="little")


def _make_packed_lin(
    rng: np.random.Generator,
    sub: str,
    m: int,
    n: int,
    fmt: str,
    tensors: dict[str, mx.array],
    linears_meta: dict[str, Any],
) -> None:
    linears_meta[sub] = {"fmt": fmt, "shape": [m, n]}
    pref = f"lin.{sub}."
    if fmt == "fp16":
        tensors[pref + "dense"] = mx.array(
            (rng.standard_normal((m, n)) * 0.03).astype(np.float32), dtype=mx.bfloat16,
        )
        return
    if fmt == "lm8":
        codes = rng.integers(0, 256, size=(m, n), dtype=np.uint8)
    elif fmt == "lm6":
        codes = rng.integers(0, 256, size=(m, (n * 6) // 8), dtype=np.uint8)
    else:
        raise ValueError(fmt)
    tensors[pref + "codes"] = mx.array(codes)
    tensors[pref + "scales"] = mx.array(rng.uniform(0.01, 0.03, size=(m,)).astype(np.float32), dtype=mx.float16)
    tensors[pref + "s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(n,)).astype(np.float32))


def _save_mapped_layer(path, tensors):
    """Write the checkpoint's I32 layout with intervening ID arrays and offsets of 8 modulo 16."""
    from runtime_mlx.common.safetensors_stream import ST_DTYPE_MAP

    fields = {}
    for name, value in tensors.items():
        if name.startswith("exp.") and name.endswith(".codes"):
            fields[name] = value.view(mx.int32)
            fields[name.removesuffix("codes") + "eids"] = mx.arange(value.shape[0], dtype=mx.int32)
        else:
            fields[name] = value
    fields = dict(sorted(fields.items(), key=lambda item: (ST_DTYPE_MAP[item[1].dtype][0], item[0])))
    mx.eval(fields)
    header, offset = {}, 0
    for name, a in fields.items():
        header[name] = dict(dtype=ST_DTYPE_MAP[a.dtype][0], shape=a.shape, data_offsets=[offset, offset + a.nbytes])
        offset += a.nbytes
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 16)
    with path.open("wb") as f:
        f.write(len(encoded).to_bytes(8, "little"))
        f.write(encoded)
        for a in fields.values():
            f.write(memoryview(np.ascontiguousarray(a.view(mx.uint8))))


def _build_full_geom_qwen4(root: Path, seed: int = 2026, *, mapped=False) -> Path:
    """Build a 3-layer full-geometry Qwen4 (`H=2048, HC=4, E=256, I=512`, GDN+PLE+QSA, `budget=16`)."""
    rng = np.random.default_rng(seed)
    target_dir = root / "qwen4_full_geom"
    target_dir.mkdir(parents=True)

    V, H, HC, I, SI, E = 512, 2048, 4, 512, 512, 256
    HC_W = HC * H
    cfg_dict: dict[str, Any] = {
        "model_type": "qwen4",
        "vocab_size": V,
        "hidden_size": H,
        "num_hidden_layers": 3,
        "layer_types": ["linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hc_count": HC,
        "hc_lowrank": 256,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "moe_intermediate_size": I,
        "shared_expert_intermediate_size": SI,
        "num_experts": E,
        "num_experts_per_tok": 8,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 4096,
        "mrope_section": [11, 11, 10],
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 16,
        "ple_layer_ids": [2],  # layer_idx=1 has PLE (matches real Qwen4-35B-A3B!)
        "ple_embed_dim": H,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 4,
        "eos_token_id": 2,
        "output_gate_type": "sigmoid",
    }
    (target_dir / "config.json").write_text(json.dumps(cfg_dict))

    luts = {
        "lm5": mx.array(np.linspace(-2.0, 2.0, 32, dtype=np.float32)),
        "lm6": mx.array(np.linspace(-2.0, 2.0, 64, dtype=np.float32)),
        "lm8": mx.array(np.linspace(-2.0, 2.0, 256, dtype=np.float32)),
        "rtr2": mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.5),
        "rtr3": mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.5),
        "rtr4": mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.5),
    }
    mx.save_safetensors(str(target_dir / "luts.safetensors"), luts)

    # Sharded BF16 PLE n-gram table (8 heads x 32 = 256 rows; per-head dim = 2048 // 8 = 256)
    ple_rows = 8 * 32
    ple_dim = H // 8
    ple_arr = mx.array((rng.standard_normal((ple_rows, ple_dim)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(ple_arr)
    (target_dir / "ple_shard_00.bin").write_bytes(memoryview(ple_arr.view(mx.uint16)).tobytes())
    (target_dir / "ple_ngram_meta.json").write_text(json.dumps({
        "format": "bf16_sharded",
        "dtype": "bfloat16",
        "num_rows": ple_rows,
        "dim": ple_dim,
        "rows_per_shard": ple_rows,
        "total_bytes": ple_rows * ple_dim * 2,
        "shards": ["ple_shard_00.bin"],
    }))

    # Embed
    mx.save_safetensors(
        str(target_dir / "embed_packed.safetensors"),
        {
            "b0.rows": mx.array(np.arange(V, dtype=np.int32)),
            "b0.dense": mx.array((rng.standard_normal((V, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16),
        },
    )
    (target_dir / "embed_meta.json").write_text(
        json.dumps({"shape": [V, H], "buckets": [{"bucket": 0, "fmt": "fp16", "rows": V}]})
    )

    # Bucketed LM head: b0=fp16 (64 rows), b1=lm8 (128 rows), b2=lm6 (128 rows), b3=lm5 (192 rows)
    perm = rng.permutation(V).astype(np.int32)
    head_t: dict[str, mx.array] = {
        "b0.rows": mx.array(perm[:64]),
        "b0.dense": mx.array((rng.standard_normal((64, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16),
    }
    head_buckets = [{"bucket": 0, "fmt": "fp16", "rows": 64}]
    offs = [(1, "lm8", 64, 192, 8), (2, "lm6", 192, 320, 6), (3, "lm5", 320, 512, 5)]
    for bk, fmt, lo, hi, bits in offs:
        m = hi - lo
        head_t[f"b{bk}.rows"] = mx.array(perm[lo:hi])
        head_t[f"b{bk}.codes"] = mx.array(rng.integers(0, 256, size=(m, (H * bits) // 8), dtype=np.uint8))
        head_t[f"b{bk}.scales"] = mx.array(rng.uniform(0.01, 0.04, size=(m,)).astype(np.float32), dtype=mx.float16)
        head_t[f"b{bk}.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32))
        head_buckets.append({"bucket": bk, "fmt": fmt, "rows": m})
    mx.save_safetensors(str(target_dir / "head_packed.safetensors"), head_t)
    (target_dir / "head_meta.json").write_text(json.dumps({"shape": [V, H], "buckets": head_buckets}))

    steering: dict[str, mx.array] = {}
    steering["model.language_model.hyper_connection_mixer.hc_norm.weight"] = mx.array(
        (rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16,
    )
    steering["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = mx.array(
        (rng.standard_normal((256, HC_W)) * 0.02).astype(np.float32), dtype=mx.bfloat16,
    )
    steering["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = mx.array(
        (rng.standard_normal((HC_W, 256)) * 0.02).astype(np.float32), dtype=mx.bfloat16,
    )

    fid2 = FMT_TO_ID["rtr2"]
    fid3 = FMT_TO_ID["rtr3"]
    fid4 = FMT_TO_ID["rtr4"]
    for li, ltype in enumerate(cfg_dict["layer_types"]):
        pref = f"model.language_model.layers.{li}"
        lt: dict[str, mx.array] = {}
        lmeta: dict[str, Any] = {}
        for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
            steering[f"{pref}.{hcn}.hc_norm.weight"] = mx.array(
                (rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16,
            )
            steering[f"{pref}.{hcn}.block_inject_weight.weight"] = mx.array(
                (rng.standard_normal((HC, HC_W)) * 0.02).astype(np.float32), dtype=mx.bfloat16,
            )
            _make_packed_lin(rng, f"{hcn}.input_mix_weight_down", 256, HC_W, "lm8", lt, lmeta)
            _make_packed_lin(rng, f"{hcn}.input_mix_weight_up", HC_W, 256, "lm8", lt, lmeta)
        if li == 1:
            _make_packed_lin(rng, "ple.key_proj", HC_W, H, "lm6", lt, lmeta)
            _make_packed_lin(rng, "ple.value_proj", H, H, "fp16", lt, lmeta)
            steering[f"{pref}.ple.norm_key.weight"] = mx.array((rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.ple.norm_query.weight"] = mx.array((rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.ple.norm_conv.weight"] = mx.array((rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.ple.conv1d.weight"] = mx.array((rng.standard_normal((HC_W, 1, 4)) * 0.05).astype(np.float32), dtype=mx.float32)
            steering[f"{pref}.ple.ple_embedding.layer_multipliers"] = mx.array(np.array([31, 17, 13], dtype=np.int64))
            steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"] = mx.array(np.full((8,), 32, dtype=np.int64))
            steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"] = mx.array(np.arange(8, dtype=np.int64) * 32)
        if ltype == "linear_attention":
            _make_packed_lin(rng, "linear_attn.in_proj_qkv", 8192, H, "lm6", lt, lmeta)
            _make_packed_lin(rng, "linear_attn.in_proj_z", 4096, H, "lm6", lt, lmeta)
            _make_packed_lin(rng, "linear_attn.out_proj", H, 4096, "lm6", lt, lmeta)
            steering[f"{pref}.linear_attn.in_proj_a.weight"] = mx.array((rng.standard_normal((32, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.linear_attn.in_proj_b.weight"] = mx.array((rng.standard_normal((32, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.linear_attn.conv1d.weight"] = mx.array((rng.standard_normal((8192, 1, 4)) * 0.05).astype(np.float32), dtype=mx.float32)
            steering[f"{pref}.linear_attn.A_log"] = mx.array(rng.uniform(-2.0, -0.2, size=(32,)).astype(np.float32), dtype=mx.float32)
            steering[f"{pref}.linear_attn.dt_bias"] = mx.array((rng.standard_normal((32,)) * 0.1).astype(np.float32), dtype=mx.float32)
            steering[f"{pref}.linear_attn.norm.weight"] = mx.array((rng.standard_normal((128,)) * 0.05 + 1.0).astype(np.float32), dtype=mx.bfloat16)
        else:
            _make_packed_lin(rng, "self_attn.q_proj", 8192, H, "lm6", lt, lmeta)
            _make_packed_lin(rng, "self_attn.o_proj", H, 4096, "lm6", lt, lmeta)
            _make_packed_lin(rng, "self_attn.k_proj", 512, H, "fp16", lt, lmeta)
            _make_packed_lin(rng, "self_attn.v_proj", 512, H, "fp16", lt, lmeta)
            steering[f"{pref}.self_attn.q_norm.weight"] = mx.array((rng.standard_normal((256,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.self_attn.k_norm.weight"] = mx.array((rng.standard_normal((256,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.self_attn.indexer.index_qk_proj.weight"] = mx.array((rng.standard_normal((640, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.self_attn.indexer.q_layernorm.weight"] = mx.array((rng.standard_normal((128,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
            steering[f"{pref}.self_attn.indexer.k_layernorm.weight"] = mx.array((rng.standard_normal((128,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)

        steering[f"{pref}.mlp.gate.weight"] = mx.array((rng.standard_normal((E, H)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
        steering[f"{pref}.mlp.shared_expert_gate.weight"] = mx.array((rng.standard_normal((1, H)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        _make_packed_lin(rng, "mlp.shared_expert.gate_proj", SI, H, "lm8", lt, lmeta)
        _make_packed_lin(rng, "mlp.shared_expert.up_proj", SI, H, "lm8", lt, lmeta)
        _make_packed_lin(rng, "mlp.shared_expert.down_proj", H, SI, "lm8", lt, lmeta)

        # Mix rtr2 (160) + rtr3 (64) + rtr4 (32) experts -> exercises ALL 3 f456 formats (GU & DN, _t1 & _g)!
        lt["exp.gu.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32))
        gu_fmt = np.array([fid2] * 160 + [fid3] * 64 + [fid4] * 32, dtype=np.uint8)
        gu_slot = np.array(list(range(160)) + list(range(64)) + list(range(32)), dtype=np.int32)
        lt["exp.gu.fmt"] = mx.array(gu_fmt)
        lt["exp.dn.fmt"] = mx.array(gu_fmt)
        lt["exp.gu.slot"] = mx.array(gu_slot)
        lt["exp.dn.slot"] = mx.array(gu_slot)
        lt["exp.gu.rtr2.codes"] = mx.array(rng.integers(0, 256, size=(160, 2 * I, (H * 2) // 8), dtype=np.uint8))
        lt["exp.gu.rtr2.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(160, 2 * I)).astype(np.float32), dtype=mx.float16)
        lt["exp.gu.rtr3.codes"] = mx.array(rng.integers(0, 256, size=(64, 2 * I, (H * 3) // 8), dtype=np.uint8))
        lt["exp.gu.rtr3.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(64, 2 * I)).astype(np.float32), dtype=mx.float16)
        lt["exp.gu.rtr4.codes"] = mx.array(rng.integers(0, 256, size=(32, 2 * I, (H * 4) // 8), dtype=np.uint8))
        lt["exp.gu.rtr4.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(32, 2 * I)).astype(np.float32), dtype=mx.float16)
        lt["exp.dn.rtr2.codes"] = mx.array(rng.integers(0, 256, size=(160, H, (I * 2) // 8), dtype=np.uint8))
        lt["exp.dn.rtr2.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(160, H)).astype(np.float32), dtype=mx.float16)
        lt["exp.dn.rtr2.s_in_bits"] = mx.array(_pack_signs_bits(rng.choice([-1, 1], size=(160, I)).astype(np.int8)))
        lt["exp.dn.rtr3.codes"] = mx.array(rng.integers(0, 256, size=(64, H, (I * 3) // 8), dtype=np.uint8))
        lt["exp.dn.rtr3.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(64, H)).astype(np.float32), dtype=mx.float16)
        lt["exp.dn.rtr3.s_in_bits"] = mx.array(_pack_signs_bits(rng.choice([-1, 1], size=(64, I)).astype(np.int8)))
        lt["exp.dn.rtr4.codes"] = mx.array(rng.integers(0, 256, size=(32, H, (I * 4) // 8), dtype=np.uint8))
        lt["exp.dn.rtr4.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(32, H)).astype(np.float32), dtype=mx.float16)
        lt["exp.dn.rtr4.s_in_bits"] = mx.array(_pack_signs_bits(rng.choice([-1, 1], size=(32, I)).astype(np.int8)))

        path = target_dir / f"layer_{li:02d}_packed.safetensors"
        if mapped:
            _save_mapped_layer(path, lt)
        else:
            mx.save_safetensors(str(path), lt)
        (target_dir / f"layer_{li:02d}_meta.json").write_text(
            json.dumps({
                "layer_idx": li,
                "layer_type": ltype,
                "linears": lmeta,
                "experts": {
                    "hidden_size": H,
                    "intermediate_size": I,
                    "num_experts": E,
                    "gu_formats": {
                        "rtr2": {"count": 160, "out_rot": False},
                        "rtr3": {"count": 64, "out_rot": False},
                        "rtr4": {"count": 32, "out_rot": False},
                    },
                    "dn_formats": {
                        "rtr2": {"count": 160, "out_rot": False},
                        "rtr3": {"count": 64, "out_rot": False},
                        "rtr4": {"count": 32, "out_rot": False},
                    },
                },
            })
        )

    mx.save_safetensors(str(target_dir / "steering.safetensors"), steering)
    (target_dir / "manifest.json").write_text(
        json.dumps({"format": "qwen4-packed-1", "ple_table_dir": "ple_table"})
    )
    return target_dir


def _run_mlx_only(model: Qwen4MLXModel, *args, **kwargs):
    """Run the Python/MLX reference path on the exact same model weights."""
    saved_eng = model._native_engine
    saved_chk = model._native_checked
    model._native_engine = None
    model._native_checked = True
    try:
        return model(*args, **kwargs)
    finally:
        model._native_engine = saved_eng
        model._native_checked = saved_chk


@pytest.fixture(scope="module")
def synth_model(tmp_path_factory):
    import shutil

    root = tmp_path_factory.mktemp("q4_native_metal")
    p = _build_full_geom_qwen4(root, mapped=True)
    model = Qwen4MLXModel(p, kv_mode="q8_0")
    assert can_use_native_qwen4(model)
    try:
        yield model
    finally:
        model.close()
        shutil.rmtree(root, ignore_errors=True)


def test_mapped_experts_match_resident_prefill_and_native_decode(synth_model, monkeypatch):
    """Exercise all six expert projections across residency changes and both native dispatch modes."""
    from runtime_mlx.common.dense_stage import _has_mpp
    from runtime_mlx.qwen4 import mapped_moe

    if not _has_mpp() or not hasattr(mx, "from_dlpack"):
        pytest.skip("Requires MPP and DLPack")
    for layer in synth_model.layers:
        for side in (layer.mlp._gu_side, layer.mlp._dn_side):
            assert isinstance(side, mapped_moe.MappedMoESide)
            assert all(lo % 16 == 8 for lo, _ in side.weights.ranges.values())
            assert all(not v.flags.writeable for v in side.native_views())
    with monkeypatch.context() as patch:
        patch.setattr(mapped_moe, "_has_mpp", lambda: False)
        resident = Qwen4MLXModel(synth_model.packed_dir, kv_mode="q8_0")
    assert not resident._mapped_expert_bytes

    def run(model):
        cache = model.make_cache(max_seq=256)
        engine = model._get_native_engine()
        engine.suspend_residency()
        logits, h = model.prefill(list(range(137)), cache)
        result = [np.array(a.view(mx.uint8)) for a in (logits, h)]
        for length in (1, 4, 8):
            ids = np.arange(91, 91 + length, dtype=np.int64)[None, :]
            outputs = engine.forward(ids, cache, return_hidden=True, return_wide_hidden=True)
            result.extend(np.array(a.view(mx.uint8)) for a in outputs)
        engine.clear_dynamic_maps()
        return result

    try:
        for actual, expected in zip(run(synth_model), run(resident), strict=True):
            np.testing.assert_array_equal(actual, expected)
    finally:
        resident.close()


def test_mapped_model_close_drops_native_views(synth_model):
    """Native Metal must stop using every slab before the last mapping is released."""
    import weakref

    if not synth_model._mapped_expert_bytes:
        pytest.skip("Requires mapped experts")
    model = Qwen4MLXModel(synth_model.packed_dir, kv_mode="q8_0")
    try:
        engine = model._get_native_engine()
        engine.suspend_residency()
        owners = [layer.mlp._gu_side.weights for layer in model.layers]
        refs = [weakref.ref(owner.data) for owner in owners]
        assert all(ref() is not None for ref in refs)
    finally:
        model.close()
    assert all(owner.data is None for owner in owners)
    assert all(ref() is None for ref in refs)
    model.close()


def test_mapped_prefill_keeps_logical_chunk_rounding(synth_model, monkeypatch):
    """Compare automatic sparse batching with separate 1024-row reference passes."""
    model = synth_model
    if not model._mapped_expert_bytes:
        pytest.skip("requires mapped experts")
    ids = np.random.default_rng(71).integers(1, model.config.vocab_size, size=3072)
    monkeypatch.setattr(model, "prefill_chunk_size", lambda *args: 1024)
    batches = []
    layer = model.layers[0]
    original = layer.forward_pass1

    def record(h, *args, **kwargs):
        batches.append(h.shape[1])
        return original(h, *args, **kwargs)

    monkeypatch.setattr(layer, "forward_pass1", record)

    def run(chunk):
        cache = model.make_cache(max_seq=len(ids))
        result = model.prefill(ids, cache, chunk=chunk)
        return [*result, *cache.gdn_rec.values(), *cache.gdn_conv.values(), *cache.qsa_k_cmp.values(),
                *cache.k_cache.values(), *cache.v_cache.values()]

    paired = run(None)
    assert batches == [1024, 2048]
    batches.clear()
    reference = run(1024)
    assert batches == [1024, 1024, 1024]
    for actual, expected in zip(paired, reference, strict=True):
        assert mx.array_equal(actual, expected).item()


def test_mapped_prefill_releases_active_queue_on_cancel(synth_model, monkeypatch):
    """The long prefill scope must follow the caller's stream and detach on cancellation."""
    from runtime_mlx.common.capacity import InferenceCancelled
    from runtime_mlx.qwen4.native.native_decode import _mlx_queue_reader

    if not synth_model._mapped_expert_bytes:
        pytest.skip("Requires mapped experts")
    reader = _mlx_queue_reader()
    if reader is None:
        pytest.skip("Requires the MLX Metal extension headers")
    engine = synth_model._get_native_engine()
    original = engine.set_prefill_queue
    calls = []

    def record(active):
        result = original(active)
        calls.append((active, result))
        return result

    monkeypatch.setattr(engine, "set_prefill_queue", record)
    mx.synchronize()
    default = reader()
    assert default
    with mx.stream(mx.new_stream(mx.gpu)):
        assert reader() not in (None, default)
        cache = synth_model.make_cache(max_seq=49152)
        with pytest.raises(InferenceCancelled):
            synth_model.prefill(np.zeros(49152, dtype=np.int32), cache, cancel_check=lambda: True)
        assert cache.seen_tokens == 0
        mx.synchronize()
    assert calls == [(True, True), (False, False)]
    assert reader() == default


def test_mapped_embedding_residency_round_trip(synth_model: Qwen4MLXModel, monkeypatch):
    """Stream the same BF16 rows between two GPU gathers across a residency handoff."""
    model = synth_model
    eng = model._get_native_engine()
    if not eng.has_gpu_embed:
        pytest.skip("No GPU embedding table bound")
    monkeypatch.setattr(eng, "_auto_mmap_embed", True)
    ids = np.array([[3, 209, 3, 511]], dtype=np.int64)

    def logits_at(capacity: int):
        eng.prepare_embeddings(capacity)
        # Use a small cache for this synthetic projection after setting the requested mode.
        with monkeypatch.context() as ctx:
            ctx.setattr(eng, "_auto_mmap_embed", False)
            return np.array(eng.forward(ids, model.make_cache(max_seq=64)))

    try:
        expected = logits_at(4096)
        eng.suspend_residency()
        streamed = logits_at(262144)
        assert not eng.has_gpu_embed
        np.testing.assert_array_equal(streamed, expected)
        eng.suspend_residency()
        np.testing.assert_array_equal(logits_at(4096), expected)
        assert eng.has_gpu_embed
    finally:
        eng.prepare_embeddings(4096)
        eng.clear_dynamic_maps()


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
def test_qwen4_native_t1_dense_and_sparse_parity(synth_model: Qwen4MLXModel, kv_mode: str):
    """Step 24 single-token decode steps crossing indexer_budget=16 (dense -> sparse QSA)."""
    m = synth_model
    c_ref = m.make_cache(max_seq=64)
    c_nat = m.make_cache(max_seq=64)
    c_ref.kv_mode = c_nat.kv_mode = kv_mode
    c_ref.bits = c_nat.bits = {"bf16": 0, "q8_0": 8, "q4_0": 4}[kv_mode]

    # Shared prefill of 10 tokens (via MLX prefill!)
    prompt = np.array([[5, 11, 42, 7, 19, 100, 200, 33, 88, 12]], dtype=np.int64)
    m.prefill(prompt, c_ref)
    m.prefill(prompt, c_nat)

    rng = np.random.default_rng(777)
    toks = rng.integers(0, 512, size=(14,), dtype=np.int64)
    tol = 0.06 if kv_mode != "q4_0" else 0.18
    for step, tok in enumerate(toks):
        ids = mx.array([[int(tok)]], dtype=mx.int32)
        # Compare from identical pre-step state so discrete random-noise top-k flips don't mask real bugs.
        snap = c_ref.snapshot_cpu()
        c_same = m.make_cache(max_seq=64)
        c_same.kv_mode = kv_mode
        c_same.bits = c_ref.bits
        c_same.restore_from_snapshot(snap)

        lg_ref = _run_mlx_only(m, ids, c_ref)
        lg_same = m(ids, c_same)
        lg_nat = m(ids, c_nat)
        mx.eval(lg_ref, lg_same, lg_nat)
        r = np.array(lg_ref).reshape(-1)
        s = np.array(lg_same).reshape(-1)
        diff = float(np.abs(r - s).max())
        cos = float(np.dot(r, s) / (np.linalg.norm(r) * np.linalg.norm(s) + 1e-12))
        assert diff < tol, f"kv={kv_mode} step={step} same-state max_diff={diff}"
        assert cos > 0.999, f"kv={kv_mode} step={step} same-state cos={cos}"
    assert c_nat.seen_tokens == c_ref.seen_tokens == 24
    # Verify continuous multi-step cache state parity across all layers!
    for li in (0, 1):
        assert float(np.abs(np.array(c_ref.gdn_rec[li]) - np.array(c_nat.gdn_rec[li])).max()) < 5e-3
        assert float(np.abs(np.array(c_ref.gdn_conv[li].astype(mx.float32)) - np.array(c_nat.gdn_conv[li].astype(mx.float32))).max()) < 0.06
    assert float(np.abs(np.array(c_ref.ple_conv[1].astype(mx.float32)) - np.array(c_nat.ple_conv[1].astype(mx.float32))).max()) < 0.06
    assert np.array_equal(c_ref.ple_ctx[1], c_nat.ple_ctx[1])
    assert float(np.abs(np.array(c_ref.qsa_k_cmp[2][:, :6].astype(mx.float32)) - np.array(c_nat.qsa_k_cmp[2][:, :6].astype(mx.float32))).max()) < 0.08
    assert m._native_engine is not None and m._native_engine.last_gpu_ms > 0.0


def test_qwen4_native_spec_verify_rollback_and_hidden_outputs(synth_model: Qwen4MLXModel):
    """Verify T=4/T=8 record_hist, rollback_verify(n_keep=2), wide_hidden, aux_hidden, and clone_state safety."""
    m = synth_model
    c_ref = m.make_cache(max_seq=64)
    c_nat = m.make_cache(max_seq=64)
    prompt = np.array([[3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 26, 43, 38, 32, 79, 50, 28]], dtype=np.int64)
    m.prefill(prompt, c_ref)
    m.prefill(prompt, c_nat)

    # 1. Clone snapshot BEFORE native mutation -> verify snapshot stays untouched after decode!
    snap = c_nat.clone_state()
    snap_gdn0_before = np.array(snap["gdn_rec"][0]).copy()

    # 2. T=4 verify with record_hist=True + return_wide_hidden=True
    draft4 = mx.array([[10, 20, 30, 40]], dtype=mx.int32)
    lg_r, wh_r = _run_mlx_only(m, draft4, c_ref, record_hist=True, return_wide_hidden=True)
    lg_n, wh_n = m(draft4, c_nat, record_hist=True, return_wide_hidden=True)
    mx.eval(lg_r, wh_r, lg_n, wh_n)
    assert float(np.abs(np.array(lg_r) - np.array(lg_n)).max()) < 0.12
    assert float(np.abs(np.array(wh_r.astype(mx.float32)) - np.array(wh_n.astype(mx.float32))).max()) < 0.05
    # Verify clone_state snapshot was NOT corrupted!
    assert np.array_equal(np.array(snap["gdn_rec"][0]), snap_gdn0_before)

    # 3. Rollback to n_keep=2 and run next T=1 + aux_layer_ids=(0, 1, 2) (exercises 1-CB rollback!)
    start_pos = 18
    c_ref.rollback_verify(2, start_pos)
    c_nat.rollback_verify(2, start_pos)
    assert c_nat.seen_tokens == c_ref.seen_tokens == 20
    # Verify exact cache state parity after rollback!
    for li in (0, 1):
        assert float(np.abs(np.array(c_ref.gdn_rec[li]) - np.array(c_nat.gdn_rec[li])).max()) < 2e-3
        assert float(np.abs(np.array(c_ref.gdn_conv[li].astype(mx.float32)) - np.array(c_nat.gdn_conv[li].astype(mx.float32))).max()) < 0.05
    assert float(np.abs(np.array(c_ref.ple_conv[1].astype(mx.float32)) - np.array(c_nat.ple_conv[1].astype(mx.float32))).max()) < 0.05
    assert np.array_equal(c_ref.ple_ctx[1], c_nat.ple_ctx[1])
    assert float(np.abs(np.array(c_ref.qsa_k_raw[2].astype(mx.float32)) - np.array(c_nat.qsa_k_raw[2].astype(mx.float32))).max()) < 0.05

    nxt = mx.array([[77]], dtype=mx.int32)
    lg_r2, aux_r2 = _run_mlx_only(m, nxt, c_ref, aux_layer_ids=(0, 1, 2))
    lg_n2, aux_n2 = m(nxt, c_nat, aux_layer_ids=(0, 1, 2))
    mx.eval(lg_r2, aux_r2, lg_n2, aux_n2)
    assert float(np.abs(np.array(lg_r2) - np.array(lg_n2)).max()) < 0.12
    assert float(np.abs(np.array(aux_r2.astype(mx.float32)) - np.array(aux_n2.astype(mx.float32))).max()) < 0.05

    # 4. T=8 verify (tests raw_ring=8 wraparound safety & full accept without rollback!)
    draft8 = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    lg_r8 = _run_mlx_only(m, draft8, c_ref, record_hist=True, logits_mode="last")
    lg_n8 = m(draft8, c_nat, record_hist=True, logits_mode="last")
    mx.eval(lg_r8, lg_n8)
    c_ref.clear_verify_history()
    c_nat.clear_verify_history()
    assert lg_n8.shape == (1, 1, 512)
    assert float(np.abs(np.array(lg_r8) - np.array(lg_n8)).max()) < 0.15

    # 5. Verify exact cache state parity after T=8 full accept (confirms O(1) s_alt swap!)
    for li in (0, 1):
        assert float(np.abs(np.array(c_ref.gdn_rec[li]) - np.array(c_nat.gdn_rec[li])).max()) < 3e-3
    # Verify exact single-step sparse parity starting from identical pos=29 state!
    snap29 = c_ref.snapshot_cpu()
    c_nat29 = m.make_cache(max_seq=64)
    c_nat29.restore_from_snapshot(snap29)
    nxt2 = mx.array([[99]], dtype=mx.int32)
    lg_r3 = _run_mlx_only(m, nxt2, c_ref)
    lg_n3 = m(nxt2, c_nat29)
    mx.eval(lg_r3, lg_n3)
    assert float(np.abs(np.array(lg_r3) - np.array(lg_n3)).max()) < 0.06


@pytest.mark.parametrize("rollback", [False, True])
def test_native_pending_gdn_replay_matches_eager_state(synth_model: Qwen4MLXModel, rollback: bool):
    """Exercise both history halves, including a verification batch wider than eight rows."""
    from types import SimpleNamespace

    model = synth_model
    eng = model._get_native_engine()
    batches = [
        np.array([[10, 20, 30, 40, 50, 60]], dtype=np.int64),
        np.array([[31, 31, 32, 33, 34, 33, 31, 32, 31]], dtype=np.int64),
        np.array([[77, 80]], dtype=np.int64),
    ]

    def run(deferred):
        cache = model.make_cache(max_seq=64)
        model.prefill([5, 11, 42, 7, 19, 100], cache)
        toks = []
        for i, ids in enumerate(batches):
            start = cache.seen_tokens
            defer = deferred and (i == 0 or (i == 1 and not rollback))
            greedy, _ = eng.forward_verify_greedy(ids, cache, record_hist=True, defer_gdn_write=defer)
            toks.extend(greedy)
            if rollback and i == 1:
                assert cache._gdn_last_write_off == (16 if deferred else 0)
                cache.rollback_verify(3, start)
            else:
                eng._finish_mtp_sync_meta(cache, SimpleNamespace(), 0, ids.shape[1], start, None, 0)
        return toks, {li: np.array(v).copy() for li, v in cache.gdn_rec.items()}

    expected, eager_states = run(False)
    actual, replayed_states = run(True)
    assert actual == expected
    assert eager_states.keys() == replayed_states.keys()
    for li, state in eager_states.items():
        np.testing.assert_array_equal(replayed_states[li], state)


def test_native_cache_uses_existing_metal_storage(synth_model: Qwen4MLXModel, monkeypatch):
    eng = synth_model._get_native_engine()
    register = eng._register_cache_buffers
    counts = []

    def track(cache):
        counts.append(register(cache))

    def decode():
        cache = synth_model.make_cache(max_seq=32768)
        synth_model.prefill([9, 7, 33, 12, 45], cache)
        logits = synth_model(mx.array([[32, 28, 5]], dtype=mx.int32), cache)
        mx.eval(logits)
        eng.clear_dynamic_maps()
        return np.array(logits), np.array(cache.k_cache[2][:, :, :8])

    monkeypatch.setattr(eng, "_register_cache_buffers", track)
    actual = decode()
    assert counts
    if mx.array([0]).__dlpack_device__()[0] == 8:
        assert max(counts) >= 2
    monkeypatch.setattr(eng, "_register_cache_buffers", lambda cache: 0)
    expected = decode()
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def test_native_qsa_screen_rebuilds_overwritten_groups(synth_model):
    """Rollback into a group, then compare incremental screening with a full repack."""
    model = Qwen4MLXModel(synth_model.packed_dir, kv_mode="q8_0")
    model.config.indexer_budget = 2048
    start = 65536

    def run(rebuild):
        eng = model._get_native_engine()
        cache = model.make_cache(max_seq=start + 32)
        model.prefill([5, 11, 42, 7], cache)
        # Supply a synthetic prefix with enough distinct keys for a positive threshold.
        rng = np.random.default_rng(302)
        keys = rng.standard_normal(cache.qsa_k_cmp[2].shape, dtype=np.float32)
        cache.qsa_k_cmp[2] = mx.array(keys * 0.25, mx.bfloat16)
        cache.seen_tokens = start
        outputs = []
        for keep in (1, 3, 2, 4, 1, 2):
            if rebuild:
                eng.clear_dynamic_maps()
            before = cache.seen_tokens
            ids = rng.integers(1, 512, size=(1, 12), dtype=np.int64)
            logits = eng.forward(ids, cache, record_hist=True)
            outputs.append(np.array(logits).copy())
            assert cache._native_rollback is not None
            cache.rollback_verify(keep, before)
        packed_bytes = eng.scratch_bytes
        eng.clear_dynamic_maps()
        assert packed_bytes - eng.scratch_bytes >= (start // 4) * (128 + 8)
        return outputs

    try:
        np.testing.assert_array_equal(run(False), run(True))
    finally:
        model.close()


def test_native_accumulated_gdn_matches_eager_after_rollback_and_flush(synth_model: Qwen4MLXModel):
    from types import SimpleNamespace

    eng = synth_model._get_native_engine()

    def run(deferred):
        cache = synth_model.make_cache(max_seq=64)
        synth_model.prefill([9, 31, 18, 10], cache)
        emitted, writes = [], []
        for i, width in enumerate((2, 3, 1, 4, 4, 2, 2)):
            start = cache.seen_tokens
            ids = np.arange(13 + i, 13 + i + width, dtype=np.int64)[None, :]
            accepted, matches, _ = eng.forward_verify_sampled(
                ids, cache, temp=1.0, top_p=0.95, top_k=20,
                proposals=ids[0, 1:].tolist(), draft_mode=0, draft_q_sel=None,
                draft_q_cnt=None, draft_q_stride=0, draft_q_ids_np=None, draft_q_probs_np=None,
                u_accept=np.full(width - 1, 0.42, dtype=np.float32), u_final=0.4,
                record_hist=True, defer_gdn_write=deferred,
            )
            writes.append(cache._gdn_last_write_off)
            emitted.append((accepted, matches))
            if i == 4:
                cache.rollback_verify(1, start)
            else:
                eng._finish_mtp_sync_meta(cache, SimpleNamespace(), 0, width, start, None, 0)
        cache.flush_deferred_gdn()
        assert not cache._gdn_pending_slots
        return emitted, writes, {li: np.array(state) for li, state in cache.gdn_rec.items()}

    expected, _, eager = run(False)
    actual, writes, accumulated = run(True)
    assert writes == [0, 2, 5, 16, 20, 0, 2]
    assert actual == expected
    for li in eager:
        np.testing.assert_array_equal(accumulated[li], eager[li])


def test_qwen4_native_greedy_and_verify_greedy(synth_model: Qwen4MLXModel):
    """Verify 2-pass GPU argmax in forward_greedy_token and forward_verify_greedy matches MLX argmax."""
    m = synth_model
    eng = m._get_native_engine()
    assert eng is not None

    c_ref = m.make_cache(max_seq=64)
    c_nat = m.make_cache(max_seq=64)
    prompt = np.array([[5, 11, 42, 7, 19, 100]], dtype=np.int64)
    m.prefill(prompt, c_ref)
    m.prefill(prompt, c_nat)

    # Single-token greedy fast path
    tok_ref = 13
    tok_nat = 13
    for _ in range(5):
        lg_r = _run_mlx_only(m, mx.array([[tok_ref]], dtype=mx.int32), c_ref)
        tok_ref = int(mx.argmax(lg_r[0, -1]).item())
        tok_nat = eng.forward_greedy_token(tok_nat, c_nat)
        assert tok_nat == tok_ref

    # Multi-token greedy verify fast path + wide hidden
    v_np = np.array([[tok_ref, 7, 21, 99]], dtype=np.int64)
    lg_r, wh_r = _run_mlx_only(m, mx.array(v_np, dtype=mx.int32), c_ref, record_hist=True, return_wide_hidden=True)
    mx.eval(lg_r, wh_r)
    ref_toks = [int(x) for x in mx.argmax(lg_r[0], axis=-1).tolist()]
    nat_toks, wh_n = eng.forward_verify_greedy(v_np, c_nat, record_hist=True, return_wide_hidden=True)
    assert nat_toks == ref_toks
    assert wh_n is not None
    assert float(np.abs(np.array(wh_r.astype(mx.float32)) - np.array(wh_n.astype(mx.float32))).max()) < 0.05


@pytest.mark.parametrize("rows,groups,case", [
    (1, 513, "random"), (3, 1023, "random"), (4, 65536, "random"),
    (7, 65539, "random"), (16, 8225, "random"), (16, 131072, "random"),
    (5, 16385, "zero"), (8, 32767, "close"), (5, 16384, "large"),
    (1, 65536, "random"), (2, 65543, "random"), (3, 32768, "large_query"),
    (4, 32768, "tiny"), (1, 32769, "mixed"),
])
@pytest.mark.parametrize("tree", [False, True])
def test_native_qsa_score_matches_single_key(synth_model, rows, groups, case, tree):
    """Compare scalar scores and the complete indexer against the original dot order."""
    from runtime_mlx.common.native_metal import LamqPtrView, mx_ptr_view

    eng = synth_model._get_native_engine()
    start = groups * 4 - (0 if tree else rows)
    rng = np.random.default_rng(rows)
    query = mx.array(rng.standard_normal((rows, 4, 128), dtype=np.float32), mx.bfloat16)
    raw = rng.standard_normal((groups, 128), dtype=np.float32)
    if case == "zero":
        raw.fill(0)
    elif case == "close":
        # Common leading terms plus small differences near the FP32 rounding boundary.
        raw[:, :64] = raw[0, :64]
        raw[:, 64:] *= 2.0**-21
    elif case == "large":
        raw *= 2.0**35
    elif case == "large_query":
        query = query * 2.0**35
    elif case == "tiny":
        raw *= 2.0**-68
        query = query * 2.0**29
    elif case == "mixed":
        raw[::97] *= 2.0**35
    keys = mx.array(raw, mx.bfloat16)
    complete = mx.full((rows,), groups, mx.uint32) if tree else (start + mx.arange(1, rows + 1)) // 4
    reference = mx.fast.metal_kernel(
        name="q4_test_qsa_single_key", input_names=["query", "keys", "complete"], output_names=["scores"],
        source="""
            const uint lane = thread_index_in_simdgroup;
            const uint g = threadgroup_position_in_grid.x;
            const uint t = threadgroup_position_in_grid.y;
            const float4 k = float4(((const device bfloat4*)keys)[g * 32 + lane]);
            float score = 0;
            #pragma unroll
            for (uint h = 0; h < 4; ++h) {
                const float4 q = float4(((const device bfloat4*)query)[(t * 4 + h) * 32 + lane]);
                const float v = simd_sum(dot(q, k));
                if (lane == 0 && v > 0) score += v;
            }
            if (lane == 0) scores[t * keys_shape[0] + g] = g < complete[t] ? score : -INFINITY;
        """,
    )
    expected = reference(
        inputs=[query, keys, complete], output_shapes=[(rows, groups)], output_dtypes=[mx.float32],
        grid=(groups * 32, rows, 1), threadgroup=(32, 1, 1),
    )[0]
    actual = mx.zeros_like(expected)
    ids = mx.zeros((rows, 512), mx.uint32)
    mx.eval(query, keys, actual, expected, ids)
    args = eng._handle, rows, start, tree, mx_ptr_view(query), mx_ptr_view(keys), mx_ptr_view(actual)
    assert eng.lib.q4_engine_test_qsa_score(*args, LamqPtrView()) == 0
    ref = np.asarray(expected)
    np.testing.assert_array_equal(np.asarray(actual), ref)
    assert eng.lib.q4_engine_test_qsa_score(*args, mx_ptr_view(ids)) == 0
    selected = np.sort(np.argsort(-ref, axis=1, kind="stable")[:, :512], axis=1)
    np.testing.assert_array_equal(np.asarray(ids), selected)
    # Every winner must have its exact scalar score, even for near-tied NAX results.
    np.testing.assert_array_equal(
        np.take_along_axis(np.asarray(actual), selected, axis=1),
        np.take_along_axis(ref, selected, axis=1),
    )


@pytest.mark.parametrize("n_groups", [512, 1000, 8192, 8193, 16384, 65536, 65537, 131072, 131073])
def test_q4_qsa_topk_exact(synth_model: Qwen4MLXModel, n_groups: int):
    """Check the block selector and radix fallback against a stable full sort."""
    from runtime_mlx.common.native_metal import mx_ptr_view

    eng = synth_model._get_native_engine()
    assert eng is not None
    keep = 512
    rng = np.random.default_rng(1234 + n_groups)
    # Row 0: random continuous floats + -inf tail
    r0 = rng.standard_normal((n_groups,)).astype(np.float32) * 5.0
    r0[n_groups - 77 :] = -np.inf
    # Row 1: heavy exact ties across boundary + negative values + -inf mask
    r1 = rng.choice(np.array([-3.5, -1.0, 0.0, 0.5, 1.25, 2.0, 4.0], dtype=np.float32), size=(n_groups,))
    r1[n_groups - 10 :] = -np.inf
    # Tied block peaks, an incomplete final block and adjacent FP32 values.
    r2 = np.zeros(n_groups, dtype=np.float32)
    r2[::2] = -0.0
    r2[15::16] = 1.0
    r2[-1] = np.nextafter(np.float32(1), np.float32(2))
    r3 = np.full(n_groups, -np.inf, dtype=np.float32)
    r3[:511] = 2.0
    scores_np = np.stack([r0, r1, r2, r3], axis=0)
    rows = len(scores_np)
    scores_mx = mx.array(scores_np)
    out_mx = mx.zeros((rows, keep), dtype=mx.uint32)
    out_mx2 = mx.zeros((rows, keep), dtype=mx.uint32)
    mx.eval(scores_mx, out_mx, out_mx2)

    rc = eng.lib.q4_engine_test_topk(eng._handle, rows, n_groups, keep, mx_ptr_view(scores_mx), mx_ptr_view(out_mx))
    assert rc == 0
    rc2 = eng.lib.q4_engine_test_topk(eng._handle, rows, n_groups, keep, mx_ptr_view(scores_mx), mx_ptr_view(out_mx2))
    assert rc2 == 0
    out_np = np.array(out_mx)
    out_np2 = np.array(out_mx2)
    assert np.array_equal(out_np, out_np2), f"Non-deterministic top-K at n_groups={n_groups}"
    for row_i in range(rows):
        assert np.all(out_np[row_i, :-1] < out_np[row_i, 1:]), f"Not strictly ascending at n_groups={n_groups} row={row_i}"
        # Deterministic lowest-index tie-breaking: sort by (-score, idx), then ascending group order
        order = np.lexsort((np.arange(n_groups), -scores_np[row_i]))
        expected = np.sort(order[:keep]).astype(np.uint32)
        assert np.array_equal(out_np[row_i], expected), f"Mismatch at n_groups={n_groups} row={row_i}"

    # Verify suspend_residency -> re-attach on next Metal 4 pass preserves exactness
    eng.suspend_residency()
    out_mx3 = mx.zeros((rows, keep), dtype=mx.uint32)
    mx.eval(out_mx3)
    assert eng.lib.q4_engine_test_topk(eng._handle, rows, n_groups, keep, mx_ptr_view(scores_mx), mx_ptr_view(out_mx3)) == 0
    assert np.array_equal(np.array(out_mx3), out_np)


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0"])
@pytest.mark.parametrize("path_kind", ["linear", "alt_branch"])
def test_qwen4_native_spec_tree_dense_sparse_and_commit(synth_model: Qwen4MLXModel, kv_mode: str, path_kind: str):
    """Verify 1-CB SpecTree forward + commit_tree matches MLX in dense & sparse QSA for linear and alt-branch wins."""
    from runtime_mlx.common.speculative import build_dfs_tree

    m = synth_model
    eng = m._get_native_engine()
    assert eng is not None

    for prompt_len in (6, 22):  # 6 < budget(16) dense; 22 > budget(16) sparse!
        c_ref = m.make_cache(max_seq=64)
        c_nat = m.make_cache(max_seq=64)
        c_ref.kv_mode = c_nat.kv_mode = kv_mode
        c_ref.bits = c_nat.bits = {"bf16": 0, "q8_0": 8}[kv_mode]

        prompt = np.array([[(i * 17 + 3) % 512 for i in range(prompt_len)]], dtype=np.int64)
        m.prefill(prompt, c_ref)
        m.prefill(prompt, c_nat)

        tree = build_dfs_tree(42, [[10, 20, 30], [77, 88]])
        assert tree.size == 6
        v_np = np.array([list(tree.tokens)], dtype=np.int64)
        v_mx = mx.array(v_np, dtype=mx.int32)

        lg_r, wh_r = _run_mlx_only(
            m, v_mx, c_ref, return_hidden=True, ids_np=v_np,
            record_hist=True, return_wide_hidden=True, spec_tree=tree,
        )
        mx.eval(lg_r, wh_r)
        ref_toks = [int(x) for x in mx.argmax(lg_r[0], axis=-1).tolist()]

        nat_toks, wh_n = eng.forward_verify_tree_greedy(v_np, c_nat, tree, return_wide_hidden=True)
        assert wh_n is not None
        diff = np.abs(np.array(wh_r.astype(mx.float32)) - np.array(wh_n.astype(mx.float32)))[0]
        if prompt_len < m.config.indexer_budget:
            assert float(diff.max()) < 0.06
            lg_r_np = np.array(lg_r[0], dtype=np.float32)
            # Random synthetic Gaussian weights can have <0.02 logit near-ties across bf16 reduction order.
            gaps = lg_r_np.max(axis=-1) - lg_r_np[np.arange(tree.size), np.array(nat_toks, dtype=np.int64)]
            assert float(gaps.max()) < 0.03, f"native/MLX top-1 logit gap too large: {gaps}"
        else:
            # Node 0 does not complete an extra group (22 % 4 + 1 = 3 < 4), so it matches exactly;
            # deeper nodes attend to all local tree ancestors + top-keep past groups (tiny delta at budget=2048).
            assert float(diff[0].max()) < 0.06
            assert nat_toks[0] == ref_toks[0]

        # Commit either linear prefix [0, 1, 2] or alt branch [0, 4, 5]!
        commit_path = [0, 1, 2] if path_kind == "linear" else [0, 4, 5]
        c_ref.commit_tree_verify(
            commit_path, prompt_len, layers=m.layers, cos_table=m.cos_table, sin_table=m.sin_table,
        )
        c_nat.commit_tree_verify(
            commit_path, prompt_len, layers=m.layers, cos_table=m.cos_table, sin_table=m.sin_table,
        )
        assert c_nat.seen_tokens == c_ref.seen_tokens == prompt_len + len(commit_path)
        for li in (0, 1):
            assert float(np.abs(np.array(c_ref.gdn_rec[li]) - np.array(c_nat.gdn_rec[li])).max()) < 3e-3
            assert float(np.abs(np.array(c_ref.gdn_conv[li].astype(mx.float32)) - np.array(c_nat.gdn_conv[li].astype(mx.float32))).max()) < 0.06
        assert float(np.abs(np.array(c_ref.ple_conv[1].astype(mx.float32)) - np.array(c_nat.ple_conv[1].astype(mx.float32))).max()) < 0.06
        assert np.array_equal(c_ref.ple_ctx[1], c_nat.ple_ctx[1])
        assert float(np.abs(np.array(c_ref.qsa_k_raw[2].astype(mx.float32)) - np.array(c_nat.qsa_k_raw[2].astype(mx.float32))).max()) < 0.06
        # Next T=1 step after commit matches closely!
        nxt = mx.array([[123]], dtype=mx.int32)
        lg_r2 = _run_mlx_only(m, nxt, c_ref)
        lg_n2 = m(nxt, c_nat)
        mx.eval(lg_r2, lg_n2)
        r2, n2 = np.array(lg_r2).reshape(-1), np.array(lg_n2).reshape(-1)
        cos = float(np.dot(r2, n2) / (np.linalg.norm(r2) * np.linalg.norm(n2) + 1e-12))
        assert cos > 0.998, f"post-commit cos={cos} ({kv_mode}, {path_kind}, len={prompt_len})"


def _build_synth_mtp_dir(root: Path, seed: int = 3030, *, mapped=False) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "qwen4_mtp_synth"
    d.mkdir(parents=True)
    H, HC, I, SI, E = 2048, 4, 512, 512, 256
    HC_W = HC * H
    luts = {
        "lm6": mx.array(np.linspace(-2.0, 2.0, 64, dtype=np.float32)),
        "lm8": mx.array(np.linspace(-2.0, 2.0, 256, dtype=np.float32)),
        "rtr2": mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.5),
        "rtr3": mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.5),
    }
    mx.save_safetensors(str(d / "luts.safetensors"), luts)

    steering: dict[str, mx.array] = {
        "mtp.pre_fc_norm_embedding.weight": mx.array((rng.standard_normal((H,)) * 0.05).astype(np.float32), dtype=mx.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": mx.array((rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16),
        "mtp.fc_embedding.weight": mx.array((rng.standard_normal((H, H)) * 0.02).astype(np.float32), dtype=mx.bfloat16),
        "mtp.fc_hidden.weight": mx.array((rng.standard_normal((H, H)) * 0.02).astype(np.float32), dtype=mx.bfloat16),
        "mtp.hyper_connection_mixer.hc_norm.weight": mx.array((rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": mx.array((rng.standard_normal((256, HC_W)) * 0.02).astype(np.float32), dtype=mx.bfloat16),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": mx.array((rng.standard_normal((HC_W, 256)) * 0.02).astype(np.float32), dtype=mx.bfloat16),
    }
    pref = "mtp.layers.0"
    lt: dict[str, mx.array] = {}
    lmeta: dict[str, Any] = {}
    for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
        steering[f"{pref}.{hcn}.hc_norm.weight"] = mx.array((rng.standard_normal((HC_W,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
        steering[f"{pref}.{hcn}.block_inject_weight.weight"] = mx.array((rng.standard_normal((HC, HC_W)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
        _make_packed_lin(rng, f"{hcn}.input_mix_weight_down", 256, HC_W, "lm8", lt, lmeta)
        _make_packed_lin(rng, f"{hcn}.input_mix_weight_up", HC_W, 256, "lm8", lt, lmeta)
    _make_packed_lin(rng, "self_attn.q_proj", 8192, H, "lm6", lt, lmeta)
    _make_packed_lin(rng, "self_attn.o_proj", H, 4096, "lm6", lt, lmeta)
    steering[f"{pref}.self_attn.k_proj.weight"] = mx.array((rng.standard_normal((512, H)) * 0.03).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.self_attn.v_proj.weight"] = mx.array((rng.standard_normal((512, H)) * 0.03).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.self_attn.q_norm.weight"] = mx.array((rng.standard_normal((256,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.self_attn.k_norm.weight"] = mx.array((rng.standard_normal((256,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.self_attn.indexer.index_qk_proj.weight"] = mx.array((rng.standard_normal((640, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.self_attn.indexer.q_layernorm.weight"] = mx.array((rng.standard_normal((128,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.self_attn.indexer.k_layernorm.weight"] = mx.array((rng.standard_normal((128,)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.mlp.gate.weight"] = mx.array((rng.standard_normal((E, H)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    steering[f"{pref}.mlp.shared_expert_gate.weight"] = mx.array((rng.standard_normal((1, H)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    _make_packed_lin(rng, "mlp.shared_expert.gate_proj", SI, H, "lm8", lt, lmeta)
    _make_packed_lin(rng, "mlp.shared_expert.up_proj", SI, H, "lm8", lt, lmeta)
    _make_packed_lin(rng, "mlp.shared_expert.down_proj", H, SI, "lm8", lt, lmeta)

    fid2, fid3 = FMT_TO_ID["rtr2"], FMT_TO_ID["rtr3"]
    lt["exp.gu.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32))
    gu_fmt = np.array([fid2] * 192 + [fid3] * 64, dtype=np.uint8)
    gu_slot = np.array(list(range(192)) + list(range(64)), dtype=np.int32)
    lt["exp.gu.fmt"] = lt["exp.dn.fmt"] = mx.array(gu_fmt)
    lt["exp.gu.slot"] = lt["exp.dn.slot"] = mx.array(gu_slot)
    lt["exp.gu.rtr2.codes"] = mx.array(rng.integers(0, 256, size=(192, 2 * I, (H * 2) // 8), dtype=np.uint8))
    lt["exp.gu.rtr2.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(192, 2 * I)).astype(np.float32), dtype=mx.float16)
    lt["exp.gu.rtr3.codes"] = mx.array(rng.integers(0, 256, size=(64, 2 * I, (H * 3) // 8), dtype=np.uint8))
    lt["exp.gu.rtr3.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(64, 2 * I)).astype(np.float32), dtype=mx.float16)
    lt["exp.dn.rtr2.codes"] = mx.array(rng.integers(0, 256, size=(192, H, (I * 2) // 8), dtype=np.uint8))
    lt["exp.dn.rtr2.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(192, H)).astype(np.float32), dtype=mx.float16)
    lt["exp.dn.rtr2.s_in_bits"] = mx.array(_pack_signs_bits(rng.choice([-1, 1], size=(192, I)).astype(np.int8)))
    lt["exp.dn.rtr3.codes"] = mx.array(rng.integers(0, 256, size=(64, H, (I * 3) // 8), dtype=np.uint8))
    lt["exp.dn.rtr3.scales"] = mx.array(rng.uniform(0.01, 0.03, size=(64, H)).astype(np.float32), dtype=mx.float16)
    lt["exp.dn.rtr3.s_in_bits"] = mx.array(_pack_signs_bits(rng.choice([-1, 1], size=(64, I)).astype(np.int8)))
    if mapped:
        _save_mapped_layer(d / "layer_00_packed.safetensors", lt)
    else:
        mx.save_safetensors(str(d / "layer_00_packed.safetensors"), lt)
    mx.save_safetensors(str(d / "steering.safetensors"), steering)
    meta = {
        "format": "qwen4-mtp-1",
        "layer_idx": 0,
        "layer_type": "full_attention",
        "linears": lmeta,
        "experts": {
            "hidden_size": H,
            "intermediate_size": I,
            "num_experts": E,
            "gu_formats": {"rtr2": {"count": 192, "out_rot": False}, "rtr3": {"count": 64, "out_rot": False}},
            "dn_formats": {"rtr2": {"count": 192, "out_rot": False}, "rtr3": {"count": 64, "out_rot": False}},
        },
    }
    (d / "layer_00_meta.json").write_text(json.dumps(meta))
    (d / "manifest.json").write_text(json.dumps({"format": "qwen4-mtp-1"}))
    return d


def _build_synth_df2_dir(root: Path, seed: int = 4040) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "qwen4_df2_synth"
    d.mkdir(parents=True)
    V, H, INTER, L, R = 512, 2048, 1024, 2, 256
    cfg = {
        "model_type": "qwen4_dflash2",
        "vocab_size": V,
        "hidden_size": H,
        "num_hidden_layers": L,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": INTER,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "is_causal": True,
        "sliding_window": 8,
        "dflash_config": {
            "block_size": 4,
            "target_layer_ids": [0, 1, 2],
            "mask_token_id": 5,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": R,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
        },
    }
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "manifest.json").write_text(json.dumps({"format": "qwen4-dflash2-1"}))

    def bf(shape, s=0.03):
        return mx.array((rng.standard_normal(shape) * s).astype(np.float32), dtype=mx.bfloat16)

    w: dict[str, mx.array] = {
        "fc.weight": bf((H, 3 * H), 0.02),
        "hidden_norm.weight": bf((H,), 0.05) + 1.0,
        "norm.weight": bf((H,), 0.05) + 1.0,
        "candidate_selector.hidden_projection.weight": bf((R, H), 0.03),
        "candidate_selector.predecessor_codebook": bf((V, R), 0.1),
        "candidate_selector.successor_codebook": bf((V, R), 0.1),
    }
    for i in range(L):
        p = f"layers.{i}"
        w[f"{p}.input_layernorm.weight"] = bf((H,), 0.05) + 1.0
        w[f"{p}.post_attention_layernorm.weight"] = bf((H,), 0.05) + 1.0
        w[f"{p}.self_attn.q_norm.weight"] = bf((128,), 0.05) + 1.0
        w[f"{p}.self_attn.k_norm.weight"] = bf((128,), 0.05) + 1.0
        w[f"{p}.self_attn.q_proj.weight"] = bf((2048, H))
        w[f"{p}.self_attn.k_proj.weight"] = bf((256, H))
        w[f"{p}.self_attn.v_proj.weight"] = bf((256, H))
        w[f"{p}.self_attn.o_proj.weight"] = bf((H, 2048))
        w[f"{p}.mlp.gate_proj.weight"] = bf((INTER, H))
        w[f"{p}.mlp.up_proj.weight"] = bf((INTER, H))
        w[f"{p}.mlp.down_proj.weight"] = bf((H, INTER))
        w[f"{p}.attention_conv.base_kernel"] = bf((2, 2, 128, 16), 0.1)
        w[f"{p}.attention_conv.kernel_projection.weight"] = bf((512, H))
        w[f"{p}.mlp_conv.base_kernel"] = bf((2, 2, 128, 16), 0.1)
        w[f"{p}.mlp_conv.kernel_projection.weight"] = bf((512, H))
    mx.save_safetensors(str(d / "model.safetensors"), w)
    return d


def test_cached_mtp_suffix_keeps_checkpoint_and_final_row_on_same_path(synth_model, tmp_path, monkeypatch):
    """Use native panels below 64 rows and keep the original prefix chunk size."""
    from runtime_mlx.qwen4.generate import stream_qwen4
    from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx
    from runtime_mlx.qwen4.prompt_cache import Qwen4PromptCache

    model = synth_model
    engine = model._get_native_engine()

    def unexpected_draft_cache():
        pytest.fail("Native MTP must reuse target embeddings")

    monkeypatch.setattr(model, "get_draft_embed_cache", unexpected_draft_cache)
    drafter = load_qwen4_drafter_mlx(_build_synth_mtp_dir(tmp_path), model)
    prefix = list(range(32))
    key = json.dumps((
        str(model.packed_dir), model._prefix_identity, model.active_router_mode,
        model.kv_mode, drafter._prefix_identity,
    ))
    panels = []
    forward = engine.forward

    def record(ids, cache, **kwargs):
        panels.append((ids.shape[1], kwargs["logits_mode"]))
        return forward(ids, cache, **kwargs)

    monkeypatch.setattr(engine, "forward", record)
    for length, widths in ((1, [1]), (49, [16, 16, 16, 1]), (63, [16, 16, 16, 14, 1]), (64, [])):
        cache = model.make_cache(max_seq=112)
        dk = drafter.make_cache(max_seq=112)
        dk.start_streaming()
        model.prefill(prefix, cache, drafter=drafter, d_kv=dk, output_head=False)
        chunk = cache.prefill_chunk
        pc = Qwen4PromptCache(max_entries=1, min_tokens=4)
        pc.put_hot(prefix, cache, dk, model_key=key)
        stats = {}
        panels.clear()
        prompt = prefix + list(range(32, 32 + length))
        out = list(stream_qwen4(
            model, prompt, drafter=drafter, prompt_cache=pc, max_tokens=1,
            temp=1.0, top_k=20, top_p=0.95, seed=101, stats_out=stats,
        ))
        assert len(out) == 1
        assert stats["prompt_cached_tokens"] == len(prefix)
        assert stats["prefill_chunk"] == chunk
        assert panels == [(w, "none" if i + 1 < len(widths) else "last") for i, w in enumerate(widths)]
        # A one-token request restores the checkpoint for an exact retry.
        assert cache.seen_tokens == len(prompt) - 1
        assert dk.seen == len(prompt) - 2
        assert dk.last_hidden is not None
        pc.release_hot()
        engine.clear_dynamic_maps()


def test_qwen4_native_mtp_and_dflash2_and_drafter_switch(synth_model: Qwen4MLXModel, tmp_path: Path, monkeypatch):
    """Verify 1-CB Native MTP, zero-MLX mtp_step_fast + anchor + mtp_sync_fast, AND switching to DFlash2 with ring wrap!"""
    import gc
    import weakref
    from runtime_mlx.qwen4 import mapped_moe
    from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx

    m = synth_model
    eng = m._get_native_engine()
    assert eng is not None

    # --- Part 1: Native MTP parity, zero-MLX step, bytes anchor rewind, fused sync ---
    mtp_dir = _build_synth_mtp_dir(tmp_path, mapped=True)
    prompt = [5, 11, 42, 7, 19, 100, 200, 33]
    tok0 = 17
    if m._mapped_expert_bytes:
        # Bind the resident reference first, then replace it with the exact same file mapped in place.
        with monkeypatch.context() as patch:
            patch.setattr(mapped_moe, "_has_mpp", lambda: False)
            resident = load_qwen4_drafter_mlx(mtp_dir, m)
        assert not resident._mapped_expert_bytes
        assert resident._get_native_engine() is eng
        rc = m.make_cache(max_seq=64)
        rk = resident.make_cache(max_seq=64)
        rk.start_streaming()
        _, rh = m.prefill(prompt, rc, drafter=resident, d_kv=rk)
        resident_logits = eng.mtp_step_fast(tok0, rh, rk, logits_mode=1)[0].copy()
        eng.clear_dynamic_maps()
        del resident, rc, rk, rh

    mtp = load_qwen4_drafter_mlx(mtp_dir, m)
    assert mtp._get_native_engine() is eng
    if m._mapped_expert_bytes:
        mapped_data = weakref.ref(mtp.layer.mlp._gu_side.weights.data)

    c_ref = m.make_cache(max_seq=64)
    c_nat = m.make_cache(max_seq=64)
    dk_ref = mtp.make_cache(max_seq=64)
    dk_nat = mtp.make_cache(max_seq=64)
    dk_ref.start_streaming()
    dk_nat.start_streaming()

    _, h_ref = m.prefill(prompt, c_ref, drafter=mtp, d_kv=dk_ref)
    _, h_nat = m.prefill(prompt, c_nat, drafter=mtp, d_kv=dk_nat)
    mx.eval(h_ref, h_nat)

    # Run 2 chained MTP steps via MLX reference vs zero-MLX mtp_step_fast + bytes mark_anchor/truncate!
    emb0 = m.embed.lookup_np(np.array([[tok0]], dtype=np.int64))
    saved_deng = mtp._native_engine
    mtp._native_engine = None
    mtp._native_checked = True
    try:
        lg_r0, h_r1 = mtp.step(emb0, h_ref, kv_cache=dk_ref, logits=True)
        dk_ref.mark_anchor()
        tok1 = int(mx.argmax(lg_r0[0, 0]).item())
        emb1 = m.embed.lookup_np(np.array([[tok1]], dtype=np.int64))
        lg_r1, _ = mtp.step(emb1, h_r1, kv_cache=dk_ref, logits=True)
        mx.eval(lg_r0, lg_r1)
    finally:
        mtp._native_engine = saved_deng

    lg_n0, top2_0 = eng.mtp_step_fast(tok0, h_nat, dk_nat, logits_mode=1)
    if m._mapped_expert_bytes:
        np.testing.assert_array_equal(lg_n0, resident_logits)
    dk_nat.mark_anchor()
    assert isinstance(dk_nat._anchor[1], bytes)  # 0.3 us raw bytes snapshot!
    assert top2_0[0] == tok1
    assert float(np.abs(np.array(lg_r0[0, 0]) - lg_n0[0]).max()) < 0.08

    lg_n1, top2_1 = eng.mtp_step_fast(tok1, None, dk_nat, row_off=0, logits_mode=1)
    assert top2_1[0] == int(mx.argmax(lg_r1[0, 0]).item())
    assert float(np.abs(np.array(lg_r1[0, 0]) - lg_n1[0]).max()) < 0.08

    # Rewind both caches to anchor and verify fused mtp_sync_fast (concurrent target rollback + MTP cache update)!
    v_np = np.array([[tok0, tok1, 55, 66]], dtype=np.int64)
    eng.forward_verify_greedy(v_np, c_nat, record_hist=True, return_wide_hidden=True, skip_wide_copy=True)
    dk_nat.truncate(len(prompt))
    assert dk_nat._native_owned is True
    eng.mtp_sync_fast(
        c_nat, dk_nat, sync_mode=1, n_keep=2, target_start_pos=len(prompt),
        upd_tok_ids=[tok1], upd_h_rows=[0],
    )
    assert c_nat.seen_tokens == len(prompt) + 2
    assert dk_nat.seen == len(prompt) + 1

    # Unload MTP and GC before loading DFlash2 on the EXACT SAME engine (regression test for wrap_fresh!)
    del mtp, dk_ref, dk_nat
    gc.collect()
    mx.clear_cache()

    # --- Part 2: DFlash2 on SAME engine (including sliding-window ring wrap seen > ring_cap!) ---
    df2_dir = _build_synth_df2_dir(tmp_path)
    df2 = load_qwen4_drafter_mlx(df2_dir, m)
    assert df2._get_native_engine(m) is eng
    if m._mapped_expert_bytes:
        assert mapped_data() is None

    c_df_ref = m.make_cache(max_seq=64)
    c_df_nat = m.make_cache(max_seq=64)
    dk_df_ref = df2.make_cache(max_seq=64)
    dk_df_nat = df2.make_cache(max_seq=64)
    # 10 prompt tokens > sliding_window(8) -> exercises ring wrap!
    p_wrap = [3, 9, 27, 81, 14, 28, 56, 112, 224, 15]
    m.prefill(p_wrap, c_df_ref, drafter=df2, d_kv=dk_df_ref)
    m.prefill(p_wrap, c_df_nat, drafter=df2, d_kv=dk_df_nat)

    # Verify target forward + fused 1-CB df2_sync_propose (rollback + append_kv + propose across ring wrap!)
    v2 = np.array([[15, 22, 33, 44]], dtype=np.int64)
    _, aux_r = _run_mlx_only(m, mx.array(v2, dtype=mx.int32), c_df_ref, record_hist=True, aux_layer_ids=df2.target_layer_ids)
    c_df_ref.rollback_verify(2, len(p_wrap))
    # Force MLX append & propose on reference
    saved_df_eng = df2._native_engine
    df2._native_engine = None
    df2._native_checked = True
    try:
        df2.append_target_hidden(aux_r[:, :2, :], dk_df_ref, start_pos=len(p_wrap))
        anc_emb = m.embed.lookup_np(np.array([[99]], dtype=np.int64))
        h_dr = df2.forward_block(anc_emb, dk_df_ref, target=m, block_size=4)
        cid_r, uval_r = df2._topk_candidates(h_dr[:, 1:, :], m)
        cand_r, sc_r = df2._score_lattice(h_dr[:, 1:, :], cid_r, uval_r, 99)
    finally:
        df2._native_engine = saved_df_eng

    eng.forward_verify_greedy(v2, c_df_nat, record_hist=True, aux_layer_ids=df2.target_layer_ids, skip_aux_copy=True)
    cand_n, sc_n = eng.df2_sync_propose(
        c_df_nat, dk_df_nat, 99, 4, do_rollback=True, n_keep=2, start_pos=len(p_wrap),
    )
    assert c_df_nat.seen_tokens == c_df_ref.seen_tokens == len(p_wrap) + 2
    assert dk_df_nat.seen == dk_df_ref.seen == len(p_wrap) + 2
    # High top-16 candidate overlap and exact top-1 score agreement across ring wrap!
    for slot in range(3):
        ov = len(set(cand_r[slot].tolist()) & set(cand_n[slot].tolist()))
        assert ov >= 14, f"DF2 ring-wrap slot={slot} overlap={ov}/16"
    assert int(cand_n[0, int(np.argmax(sc_n[0, 0]))]) == int(cand_r[0, int(np.argmax(sc_r[0, 0]))])


def test_qwen4_native_dynamic_va_lifecycle_restore_and_growth(synth_model: Qwen4MLXModel, tmp_path: Path):
    """Regression test for B2 (VA aliasing after snapshot restore, capacity growth, and drafter_only DFlash2 reuse)."""
    import gc
    from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx
    from runtime_mlx.qwen4.native.native_decode import Qwen4NativeEngine

    m = synth_model
    eng = m._get_native_engine()
    assert eng is not None

    # 1. Prompt-cache snapshot -> restore -> ensure_capacity growth -> multi-token T=4 & T=8 parity (zero NaN / drift!)
    prompt = [4, 17, 29, 88, 102, 211, 305, 412, 9, 21, 33, 45, 57, 69, 81, 93, 105, 117, 129, 141]
    c_ref = m.make_cache(max_seq=64)
    c_nat = m.make_cache(max_seq=64)
    m.prefill(prompt, c_ref)
    m.prefill(prompt, c_nat)
    snap_ref = c_ref.snapshot_cpu()
    snap_nat = c_nat.snapshot_cpu()

    # Decode a few tokens to populate mapped_dynamic_cache at cap=64
    for tok in (11, 22, 33):
        _run_mlx_only(m, mx.array([[tok]], dtype=mx.int32), c_ref)
        m(mx.array([[tok]], dtype=mx.int32), c_nat)

    # Restore snapshot into the SAME cache object AND force capacity growth (64 -> 128 -> 256)
    c_ref.restore_from_snapshot(snap_ref)
    c_nat.restore_from_snapshot(snap_nat)
    c_ref.ensure_capacity(140)
    c_nat.ensure_capacity(140)
    gc.collect()
    mx.clear_cache()

    for blk_toks in ([12, 34, 56, 78], [90, 101, 112, 123, 134, 145, 156, 167]):
        arr = mx.array([blk_toks], dtype=mx.int32)
        lg_r = _run_mlx_only(m, arr, c_ref)
        lg_n = m(arr, c_nat)
        mx.eval(lg_r, lg_n)
        rn = np.array(lg_r, dtype=np.float32).reshape(-1)
        nn = np.array(lg_n, dtype=np.float32).reshape(-1)
        assert np.all(np.isfinite(nn)), "NaN/Inf detected after snapshot restore + capacity growth!"
        cos = float(np.dot(rn, nn) / (np.linalg.norm(rn) * np.linalg.norm(nn) + 1e-12))
        assert cos > 0.998, f"post-restore/growth parity dropped: cos={cos}"
        lg_r_np = np.array(lg_r[0], dtype=np.float32)
        nat_top1 = np.argmax(np.array(lg_n[0], dtype=np.float32), axis=-1)
        gaps = lg_r_np.max(axis=-1) - lg_r_np[np.arange(len(blk_toks)), nat_top1]
        assert float(gaps.max()) < 0.03, f"post-restore/growth top-1 logit gap too large: {gaps}"

    # 2. drafter_only=True engine: 4 consecutive DFlash2 cache lifecycles (forcing VA reuse!) + fused 1-CB aux_hidden sync
    df2_dir = _build_synth_df2_dir(tmp_path, seed=5050)
    df2 = load_qwen4_drafter_mlx(df2_dir, m)
    d_eng = Qwen4NativeEngine(m, drafter_only=True)
    try:
        assert d_eng.bind_dflash2(df2)
        rng = np.random.default_rng(777)
        for rep in range(4):
            dk_r = df2.make_cache(max_seq=16)
            dk_n = df2.make_cache(max_seq=16)
            aux1 = mx.array((rng.standard_normal((1, 4, 3 * 2048)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
            aux2 = mx.array((rng.standard_normal((1, 6, 3 * 2048)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(aux1, aux2)
            # MLX reference (disable native engine temporarily)
            saved_e, saved_c = df2._native_engine, df2._native_checked
            df2._native_engine, df2._native_checked = None, True
            try:
                df2.append_target_hidden(aux1, dk_r, start_pos=0)
                df2.append_target_hidden(aux2[:, :3, :], dk_r, start_pos=4)
                anc_id = 30 + rep
                anc_emb = m.embed.lookup_np(np.array([[anc_id]], dtype=np.int64))
                h_dr = df2.forward_block(anc_emb, dk_r, target=m, block_size=4)
                cid_r, uval_r = df2._topk_candidates(h_dr[:, 1:, :], m)
                cand_r, sc_r = df2._score_lattice(h_dr[:, 1:, :], cid_r, uval_r, anc_id)
            finally:
                df2._native_engine, df2._native_checked = saved_e, saved_c

            # Native drafter_only: append aux1 then fused 1-CB df2_sync_propose with aux_hidden=aux2, n_keep=3, do_rollback=False!
            d_eng.df2_append_kv(aux1, dk_n, start_pos=0)
            cand_n, sc_n = d_eng.df2_sync_propose(
                None, dk_n, anc_id, 4, do_rollback=False, n_keep=3, start_pos=4, aux_hidden=aux2,
            )
            assert dk_n.seen == dk_r.seen == 7
            assert np.all(np.isfinite(sc_n))
            assert int(cand_n[0, int(np.argmax(sc_n[0, 0]))]) == int(cand_r[0, int(np.argmax(sc_r[0, 0]))])
            del dk_r, dk_n, aux1, aux2
            gc.collect()
            mx.clear_cache()
    finally:
        d_eng.close()


def test_qwen4_native_temp_sampling_plain_and_verify(synth_model: Qwen4MLXModel):
    """Verify Qwen4 Metal 4 forward_sample_token and forward_verify_sampled match MLX reference distribution."""
    from runtime_mlx.common.speculative import sampling_probs

    m = synth_model
    eng = m._get_native_engine()
    assert eng is not None
    c_ref = m.make_cache(max_seq=64)
    c_nat = m.make_cache(max_seq=64)
    prompt = np.array([[5, 11, 19, 27]], dtype=np.int64)
    m.prefill(prompt, c_ref)
    m.prefill(prompt, c_nat)

    # 1. Plain T=1 sampled decode (temp=0.7, top_p=0.95, top_k=20)
    nxt_id = 31
    lg_ref = _run_mlx_only(m, mx.array([[nxt_id]], dtype=mx.int32), c_ref)
    mx.eval(lg_ref)
    p_ref = np.array(sampling_probs(lg_ref[0, 0], 0.7, 0.95, 20), dtype=np.float64)
    tok_nat = eng.forward_sample_token(nxt_id, c_nat, temp=0.7, top_p=0.95, top_k=20, u_val=0.35)
    assert p_ref[tok_nat] > 0.0, f"Sampled token {tok_nat} has zero reference prob!"

    # 2. Speculative T=4 sampled verification (deterministic lookup & sparse draft)
    verify_ids = [tok_nat, 41, 42, 43]
    v_np = np.array([verify_ids], dtype=np.int64)
    lg_v = _run_mlx_only(m, mx.array(v_np, dtype=mx.int32), c_ref, record_hist=True)
    mx.eval(lg_v)
    pv_ref = np.array(sampling_probs(lg_v[0], 0.7, 0.95, 20), dtype=np.float64)

    # Pick row 0..2 top-1 tokens as proposals with small u_accept -> high acceptance, valid final token!
    props = [int(np.argmax(pv_ref[j])) for j in range(3)]
    v_np2 = np.array([[tok_nat, *props]], dtype=np.int64)
    accepted, n_match, _ = eng.forward_verify_sampled(
        v_np2,
        c_nat,
        temp=0.7,
        top_p=0.95,
        top_k=20,
        proposals=props,
        draft_q_sel=None,
        draft_mode=0,
        draft_q_cnt=None,
        draft_q_stride=0,
        draft_q_ids_np=None,
        draft_q_probs_np=None,
        u_accept=np.array([0.001, 0.001, 0.001], dtype=np.float32),
        u_final=0.41,
        record_hist=True,
    )
    assert len(accepted) == n_match + 1
    assert accepted[:n_match] == props[:n_match]
    assert 0 <= accepted[-1] < m.config.vocab_size
    c_nat.rollback_verify(n_match + 1, 5)
    assert c_nat.seen_tokens == 5 + n_match + 1


def _build_cert4p1_qwen4(
    root: Path, *, seed: int = 4041, force_overflow: bool = False, q6_prefix: bool = False,
) -> Path:
    """Build a 12-bucket Qwen4 (`b0..b7` prefix + `b8..b11` `lm5` tail, V=4608) exercising Cert4p1 + overflow fallback."""
    import shutil

    base_dir = _build_full_geom_qwen4(root / f"base_{seed}_{int(force_overflow)}", seed=seed)
    target_dir = root / f"qwen4_cert4p1_{seed}_{int(force_overflow)}"
    shutil.copytree(base_dir, target_dir)

    rng = np.random.default_rng(seed + 100)
    H = 2048
    # 12 buckets: b0=fp16(64), b1=lm8(64), b2=lm6(64), b3..b7=lm5(64*5=320) -> prefix=512;
    # b8..b11=lm5(512, 512, 1024, 2048 = 4096 tail rows -> V = 4608 > 2048!).
    bucket_specs = [
        (0, "fp16", 64, 16),
        (1, "lm8", 64, 8),
        (2, "lm6", 64, 6),
        (3, "lm5", 64, 5),
        (4, "lm5", 64, 5),
        (5, "lm5", 64, 5),
        (6, "lm5", 64, 5),
        (7, "lm5", 64, 5),
        (8, "lm5", 512, 5),
        (9, "lm5", 512, 5),
        (10, "lm5", 1024, 5),
        (11, "lm5", 2048, 5),
    ]
    if q6_prefix:
        # Exercise the resident pack's Q6 prefix, which requires at least 4096 rows.
        bucket_specs[6] = (6, "lm5", 3840, 5)
    V = sum(spec[2] for spec in bucket_specs)
    cfg_dict = json.loads((target_dir / "config.json").read_text())
    cfg_dict["vocab_size"] = V
    (target_dir / "config.json").write_text(json.dumps(cfg_dict))

    mx.save_safetensors(
        str(target_dir / "embed_packed.safetensors"),
        {
            "b0.rows": mx.array(np.arange(V, dtype=np.int32)),
            "b0.dense": mx.array((rng.standard_normal((V, H)) * 0.04).astype(np.float32), dtype=mx.bfloat16),
        },
    )
    (target_dir / "embed_meta.json").write_text(
        json.dumps({"shape": [V, H], "buckets": [{"bucket": 0, "fmt": "fp16", "rows": V}]})
    )

    perm = rng.permutation(V).astype(np.int32)
    head_t: dict[str, mx.array] = {}
    head_buckets: list[dict[str, Any]] = []
    cur = 0
    for bk, fmt, m, bits in bucket_specs:
        rows_b = perm[cur : cur + m]
        cur += m
        head_t[f"b{bk}.rows"] = mx.array(rows_b)
        if fmt == "fp16":
            arr = np.zeros((m, H), dtype=np.float32) if force_overflow else (rng.standard_normal((m, H)) * 0.04).astype(np.float32)
            head_t[f"b{bk}.dense"] = mx.array(arr, dtype=mx.bfloat16)
        else:
            head_t[f"b{bk}.codes"] = mx.array(rng.integers(0, 256, size=(m, (H * bits) // 8), dtype=np.uint8))
            sc_val = np.zeros((m,), dtype=np.float32) if force_overflow else rng.uniform(0.01, 0.04, size=(m,)).astype(np.float32)
            # Make a couple of tail rows win in non-overflow mode so survivor path is ALSO exercised!
            if not force_overflow and bk == 10:
                sc_val[:4] = 0.25
            head_t[f"b{bk}.scales"] = mx.array(sc_val, dtype=mx.float16)
            head_t[f"b{bk}.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32))
        head_buckets.append({"bucket": bk, "fmt": fmt, "rows": m})
    mx.save_safetensors(str(target_dir / "head_packed.safetensors"), head_t)
    (target_dir / "head_meta.json").write_text(json.dumps({"shape": [V, H], "buckets": head_buckets}))
    return target_dir


def test_certified_probabilities_match_full_head_across_eight_rows(tmp_path, monkeypatch):
    """Compare every retained probability, including mixed prefix and tail winners."""
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1", "1")
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1_PRE_Q6", "1")
    model = Qwen4MLXModel(_build_cert4p1_qwen4(tmp_path, q6_prefix=True))
    try:
        eng = model._get_native_engine()
        assert eng is not None and model.lm_head._pre_q6 is not None
        eng.set_forward_profile(detailed=True)
        cache = model.make_cache(max_seq=64)
        model.prefill([11, 22, 33, 44], cache)
        state = cache.snapshot_cpu()
        rng = np.random.default_rng(109)
        ranks = np.asarray(model.lm_head.inv_perm)
        prefix_rows = model.lm_head._cert4p1.prefix_rows
        tail_hits = 0
        k = 20
        for width in (1, 4, 8, 9, 16):
            ids = rng.integers(0, 4096, size=(1, width), dtype=np.int64)
            cache.restore_from_snapshot(state)
            logits = np.array(eng.forward(ids, cache, record_hist=True)[0], dtype=np.float64)
            cache.restore_from_snapshot(state)
            eng.forward_verify_sampled(
                ids, cache, temp=2.0, top_p=1.0, top_k=k, proposals=ids[0, 1:].tolist(),
                draft_mode=0, draft_q_sel=None, draft_q_cnt=None, draft_q_stride=0,
                draft_q_ids_np=None, draft_q_probs_np=None,
                u_accept=np.full(width - 1, 0.5, dtype=np.float32), u_final=0.25,
            )
            assert not eng.last_forward_profile["overflow"]
            ranked = np.argsort(-logits, axis=1, kind="stable")[:, :k]
            tail_hits += np.count_nonzero(ranks[ranked] >= prefix_rows)
            scores = np.take_along_axis(logits, ranked, axis=1)
            weights = np.exp((scores - scores[:, :1]) / 2.0)
            expected = weights / weights.sum(axis=1, keepdims=True)
            np.testing.assert_array_equal(eng._io_topk_ids_u32[:width, :k], ranked)
            np.testing.assert_allclose(eng._io_topk_probs_f32[:width, :k], expected, atol=3e-7, rtol=2e-6)
        assert tail_hits > 0
    finally:
        model.close()


def test_qwen4_native_cert4p1_exact_and_overflow_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify Cert4p1 LM head pruning + 1-CB fused sampling + MTP + DFlash2 + overflow fallback match DenseStage."""
    from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx

    # --- Part A: Normal 12-bucket pack (tail rows boosted so survivor path actively merges tail winners!) ---
    pack_dir = _build_cert4p1_qwen4(tmp_path, seed=4041, force_overflow=False)
    monkeypatch.setenv("LAMQ_QWEN4_MTP_TAIL_BUCKETS", "-1")
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1", "0")
    m_ref = Qwen4MLXModel(pack_dir)
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1", "1")
    m_c4 = Qwen4MLXModel(pack_dir)
    assert m_ref.lm_head._cert4p1 is None
    assert m_c4.lm_head._cert4p1 is not None

    eng_ref = m_ref._get_native_engine()
    eng_c4 = m_c4._get_native_engine()
    assert eng_ref is not None and eng_c4 is not None
    assert not eng_ref._has_cert4p1 and eng_c4._has_cert4p1

    try:
        prompt = np.array([[5, 11, 42, 7, 19, 100]], dtype=np.int64)
        c_ref = m_ref.make_cache(max_seq=64)
        c_c4 = m_c4.make_cache(max_seq=64)
        m_ref.prefill(prompt, c_ref)
        m_c4.prefill(prompt, c_c4)
        snap_base = c_ref.snapshot_cpu()

        # 1. Full logits exact parity (T=1 and T=4)
        ids_t4 = np.array([[17, 29, 88, 103]], dtype=np.int64)
        lg_ref = eng_ref.forward(ids_t4, c_ref, logits_mode="all")
        lg_c4 = eng_c4.forward(ids_t4, c_c4, logits_mode="all")
        mx.eval(lg_ref, lg_c4)
        max_diff = float(np.abs(np.array(lg_ref) - np.array(lg_c4)).max())
        r_f = np.array(lg_ref, dtype=np.float64).reshape(-1)
        c_f = np.array(lg_c4, dtype=np.float64).reshape(-1)
        cos = float(np.dot(r_f, c_f) / (np.linalg.norm(r_f) * np.linalg.norm(c_f) + 1e-12))
        assert max_diff < 0.015 and cos > 0.99999, f"Cert4p1 full logits max_diff={max_diff} cos={cos}"

        # 2. Greedy T=1 & verify_greedy T=4 exact token parity
        c_ref.restore_from_snapshot(snap_base)
        c_c4.restore_from_snapshot(snap_base)
        t1_ref = eng_ref.forward_greedy_token(33, c_ref)
        t1_c4 = eng_c4.forward_greedy_token(33, c_c4)
        assert t1_c4 == t1_ref, f"Greedy T=1 mismatch: {t1_c4} vs {t1_ref}"
        vg_ref, _ = eng_ref.forward_verify_greedy(ids_t4, c_ref, record_hist=False)
        vg_c4, _ = eng_c4.forward_verify_greedy(ids_t4, c_c4, record_hist=False)
        assert vg_c4 == vg_ref, f"Verify greedy T=4 mismatch: {vg_c4} vs {vg_ref}"

        # 3. 1-CB Fused Sampled T=1 (top_k=16, 20, 64; top_p=0.95; min_p=0.05) exact parity!
        for tk, tp, mp, uval in [(20, 0.95, 0.0, 0.37), (16, 0.9, 0.05, 0.61), (64, 1.0, 0.0, 0.12)]:
            c_ref.restore_from_snapshot(snap_base)
            c_c4.restore_from_snapshot(snap_base)
            s_ref = eng_ref.forward_sample_token(33, c_ref, temp=0.7, top_p=tp, top_k=tk, min_p=mp, u_val=uval)
            s_c4 = eng_c4.forward_sample_token(33, c_c4, temp=0.7, top_p=tp, top_k=tk, min_p=mp, u_val=uval)
            assert s_c4 == s_ref, f"1-CB sample mismatch (k={tk}, p={tp}, mp={mp}): {s_c4} vs {s_ref}"

        # 4. 1-CB Fused Sampled Verification (draft_mode=0 AND draft_mode=1) exact parity!
        props = [int(vg_ref[0]), int(vg_ref[1]), int(vg_ref[2])]
        v_ids = np.array([[33, *props]], dtype=np.int64)
        u_acc = np.array([0.05, 0.99, 0.5], dtype=np.float32)
        c_ref.restore_from_snapshot(snap_base)
        c_c4.restore_from_snapshot(snap_base)
        acc_r0, nm_r0, _ = eng_ref.forward_verify_sampled(
            v_ids, c_ref, temp=0.7, top_p=0.95, top_k=20, proposals=props,
            draft_q_sel=None, draft_mode=0, draft_q_cnt=None, draft_q_stride=0,
            draft_q_ids_np=None, draft_q_probs_np=None, u_accept=u_acc, u_final=0.43, record_hist=False,
        )
        acc_c0, nm_c0, _ = eng_c4.forward_verify_sampled(
            v_ids, c_c4, temp=0.7, top_p=0.95, top_k=20, proposals=props,
            draft_q_sel=None, draft_mode=0, draft_q_cnt=None, draft_q_stride=0,
            draft_q_ids_np=None, draft_q_probs_np=None, u_accept=u_acc, u_final=0.43, record_hist=False,
        )
        assert nm_c0 == nm_r0 and acc_c0 == acc_r0, f"1-CB verify(mode=0) mismatch: {(acc_c0, nm_c0)} vs {(acc_r0, nm_r0)}"

        # Stochastic draft_mode=1 with sparse q
        q_sel = np.array([0.8, 0.9, 0.7], dtype=np.float32)
        q_cnt = np.array([2, 2, 2], dtype=np.uint32)
        q_ids = np.array([[props[0], 10], [props[1], 11], [props[2], 12]], dtype=np.uint32)
        q_prs = np.array([[0.8, 0.2], [0.9, 0.1], [0.7, 0.3]], dtype=np.float32)
        c_ref.restore_from_snapshot(snap_base)
        c_c4.restore_from_snapshot(snap_base)
        acc_r1, nm_r1, _ = eng_ref.forward_verify_sampled(
            v_ids, c_ref, temp=0.7, top_p=0.95, top_k=20, proposals=props,
            draft_q_sel=q_sel, draft_mode=1, draft_q_cnt=q_cnt, draft_q_stride=2,
            draft_q_ids_np=q_ids, draft_q_probs_np=q_prs, u_accept=u_acc, u_final=0.43, record_hist=False,
        )
        eng_c4.set_forward_profile(detailed=True)
        try:
            acc_c1, nm_c1, _ = eng_c4.forward_verify_sampled(
                v_ids, c_c4, temp=0.7, top_p=0.95, top_k=20, proposals=props,
                draft_q_sel=q_sel, draft_mode=1, draft_q_cnt=q_cnt, draft_q_stride=2,
                draft_q_ids_np=q_ids, draft_q_probs_np=q_prs, u_accept=u_acc, u_final=0.43, record_hist=False,
            )
            profile = eng_c4.last_forward_profile
        finally:
            eng_c4.set_forward_profile(False)
        assert profile is not None and (profile["T"], profile["top_k"]) == (4, 20)
        if profile["gpu_ms"] is not None:
            assert profile["gpu_ms"] == pytest.approx(sum(profile["stages_ms"].values()))
            assert {"cert_projection", "cert_prefix", "cert_filter", "cert_refine", "cert_merge"} <= profile["stages_ms"].keys()
            if profile["routed_layers"]:
                assert profile["expert_weight_bytes"] > 0
                units = profile["units_rtr234"]
                assert sum(units["gu_single"] + units["gu_group"]) == sum(units["dn_single"] + units["dn_group"])
        assert nm_c1 == nm_r1 and acc_c1 == acc_r1, f"1-CB verify(mode=1) mismatch: {(acc_c1, nm_c1)} vs {(acc_r1, nm_r1)}"

        # 5. MTP 1-CB mtp_step_sample + greedy mtp_step_fast parity!
        mtp_dir = _build_synth_mtp_dir(tmp_path / "c4_mtp", seed=4141)
        mtp_ref = load_qwen4_drafter_mlx(mtp_dir, m_ref)
        mtp_c4 = load_qwen4_drafter_mlx(mtp_dir, m_c4)
        assert eng_ref.bind_mtp(mtp_ref) and eng_c4.bind_mtp(mtp_c4)
        dk_r = mtp_ref.make_cache(max_seq=32)
        dk_c = mtp_c4.make_cache(max_seq=32)
        hw = mx.array((np.random.default_rng(99).standard_normal((1, 1, 8192)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(hw)
        lg_mr, top2_r = eng_ref.mtp_step_fast(33, hw, dk_r, logits_mode=2, compute_top2=True)
        lg_mc, top2_c = eng_c4.mtp_step_fast(33, hw, dk_c, logits_mode=2, compute_top2=True)
        assert top2_c[0] == top2_r[0] and abs(top2_c[1] - top2_r[1]) < 1e-3
        assert float(np.abs(lg_mr - lg_mc).max()) < 5e-3

        # 1-CB MTP sampled step parity vs exact sampling_probs on reference draft logits!
        from runtime_mlx.common.speculative import sampling_probs

        dk_r2 = mtp_ref.make_cache(max_seq=32)
        dk_c2 = mtp_c4.make_cache(max_seq=32)
        lg_mr2, _ = eng_ref.mtp_step_fast(33, hw, dk_r2, logits_mode=2, compute_top2=False)
        d_vids_r = np.asarray(m_ref.lm_head.draft_vocab_ids_np, dtype=np.uint32)
        p_ref_sub = np.array(sampling_probs(mx.array(lg_mr2[0]), 0.7, 0.95, 20), dtype=np.float64)
        nz_loc = np.flatnonzero(p_ref_sub > 0.0)
        nz_ord = nz_loc[np.argsort(-p_ref_sub[nz_loc], kind="stable")]
        exp_ids = d_vids_r[nz_ord]
        exp_prs = p_ref_sub[nz_ord]
        tok_c, prob_c, qc_c, qids_c, qprs_c = eng_c4.mtp_step_sample(
            33, hw, dk_c2, logits_mode=2, temp=0.7, top_p=0.95, top_k=20, u_val=0.29,
        )
        assert qc_c == int(exp_ids.size), f"MTP 1-CB support count {qc_c} != {exp_ids.size}"
        assert set(qids_c.tolist()) == set(exp_ids.tolist()), "MTP 1-CB top-K support mismatch"
        ref_map = {int(tid): float(pr) for tid, pr in zip(exp_ids.tolist(), exp_prs.tolist())}
        for tid_c, pr_c in zip(qids_c.tolist(), qprs_c.tolist()):
            assert abs(pr_c - ref_map[int(tid_c)]) < 5e-4, f"MTP 1-CB prob mismatch for {tid_c}: {pr_c} vs {ref_map[int(tid_c)]}"
        assert tok_c in ref_map and abs(prob_c - ref_map[tok_c]) < 5e-4

        # 6. DFlash2 Cert4p1 pruned top-16 + lattice parity!
        df2_dir = _build_synth_df2_dir(tmp_path / "c4_df2", seed=4242)
        # Update DFlash2 vocab_size to match 12-bucket pack (V = 4608)
        df2_cfg = json.loads((df2_dir / "config.json").read_text())
        df2_cfg["vocab_size"] = m_ref.config.vocab_size
        (df2_dir / "config.json").write_text(json.dumps(df2_cfg))
        rng_cb = np.random.default_rng(4243)
        df2_st = mx.load(str(df2_dir / "model.safetensors"))
        df2_st["candidate_selector.predecessor_codebook"] = mx.array((rng_cb.standard_normal((m_ref.config.vocab_size, 256)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
        df2_st["candidate_selector.successor_codebook"] = mx.array((rng_cb.standard_normal((m_ref.config.vocab_size, 256)) * 0.04).astype(np.float32), dtype=mx.bfloat16)
        mx.save_safetensors(str(df2_dir / "model.safetensors"), df2_st)

        df2_r = load_qwen4_drafter_mlx(df2_dir, m_ref)
        df2_c = load_qwen4_drafter_mlx(df2_dir, m_c4)
        assert eng_ref.bind_dflash2(df2_r) and eng_c4.bind_dflash2(df2_c)
        fk_r = df2_r.make_cache(max_seq=16)
        fk_c = df2_c.make_cache(max_seq=16)
        aux = mx.array((np.random.default_rng(77).standard_normal((1, 4, 3 * 2048)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(aux)
        eng_ref.df2_append_kv(aux, fk_r, start_pos=0)
        eng_c4.df2_append_kv(aux, fk_c, start_pos=0)
        cand_r, sc_r = eng_ref.df2_propose(33, None, fk_r, 4)
        cand_c, sc_c = eng_c4.df2_propose(33, None, fk_c, 4)
        assert np.array_equal(cand_c, cand_r), f"DFlash2 Cert4p1 top-16 mismatch:\n{cand_c}\nvs\n{cand_r}"
        assert float(np.abs(sc_c - sc_r).max()) < 0.015
    finally:
        eng_ref.close()
        eng_c4.close()

    # --- Part B: Forced Overflow Fallback (4096 all-zero tail rows -> >2048 survivors triggers overflow[t]=1!) ---
    ovf_dir = _build_cert4p1_qwen4(tmp_path, seed=4099, force_overflow=True)
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1", "0")
    m_ovf_ref = Qwen4MLXModel(ovf_dir)
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1", "1")
    m_ovf_c4 = Qwen4MLXModel(ovf_dir)
    e_or = m_ovf_ref._get_native_engine()
    e_oc = m_ovf_c4._get_native_engine()
    assert e_or is not None and e_oc is not None
    try:
        co_r = m_ovf_ref.make_cache(max_seq=32)
        co_c = m_ovf_c4.make_cache(max_seq=32)
        p_ovf = np.array([[5, 11]], dtype=np.int64)
        m_ovf_ref.prefill(p_ovf, co_r)
        m_ovf_c4.prefill(p_ovf, co_c)
        snap_o = co_r.snapshot_cpu()

        assert e_oc.forward_greedy_token(7, co_c) == e_or.forward_greedy_token(7, co_r) == 0

        co_r.restore_from_snapshot(snap_o)
        co_c.restore_from_snapshot(snap_o)
        sr_o = e_or.forward_sample_token(7, co_r, temp=0.7, top_p=0.95, top_k=20, u_val=0.45)
        sc_o = e_oc.forward_sample_token(7, co_c, temp=0.7, top_p=0.95, top_k=20, u_val=0.45)
        assert sc_o == sr_o == 8

        # Flat logits overflow the survivor buffer and the common sampler's sparse limit.
        # Every row must retain the lowest token IDs on ties, including rows after eight.
        from runtime_mlx.common.speculative import build_dfs_tree

        e_oc.set_forward_profile(detailed=True)
        for width in (9, 16):
            co_c.restore_from_snapshot(snap_o)
            tree = build_dfs_tree(7, [list(range(1, width))])
            uniforms = (np.arange(width, dtype=np.float32) + 0.25) / width
            ids, probs, counts, sampled, _ = e_oc.forward_verify_tree_sampled(
                np.array([tree.tokens], dtype=np.int64), co_c, tree,
                temp=1.0, top_p=0.5, top_k=16, u_vals=uniforms,
            )
            assert e_oc.last_forward_profile["overflow"]
            if e_oc.last_forward_profile["gpu_ms"] is not None:
                assert e_oc.last_forward_profile["stages_ms"]["cert_fallback"] > 0
            # Inclusive top-p retains the token with exactly 0.5 preceding mass.
            assert counts == [9] * width
            np.testing.assert_array_equal(ids[:, :9], np.tile(np.arange(9), (width, 1)))
            np.testing.assert_allclose(probs[:, :9], 1.0 / 9.0, atol=1e-7)
            assert sampled == np.floor(9 * uniforms).tolist()

        co_c.restore_from_snapshot(snap_o)
        proposals = [0] * 15
        accepted, matches, _ = e_oc.forward_verify_sampled(
            np.array([[7, *proposals]], dtype=np.int64), co_c,
            temp=1.0, top_p=0.5, top_k=16, proposals=proposals, draft_mode=0,
            draft_q_sel=None, draft_q_cnt=None, draft_q_stride=0,
            draft_q_ids_np=None, draft_q_probs_np=None,
            u_accept=np.array([0.0] * 14 + [0.5], dtype=np.float32), u_final=0.01,
        )
        assert e_oc.last_forward_profile["overflow"]
        assert matches == 14
        assert accepted == [0] * 14 + [1]

        # Without a bonus row, acceptance still tests the final proposal.
        for last_u, last_token, n_accepted in [(0.0, 0, 15), (0.5, 1, 14)]:
            co_c.restore_from_snapshot(snap_o)
            accepted, matches, _ = e_oc.forward_verify_sampled(
                np.array([[7, *proposals[:-1]]], dtype=np.int64), co_c,
                temp=1.0, top_p=0.5, top_k=16, proposals=proposals, draft_mode=0,
                draft_q_sel=None, draft_q_cnt=None, draft_q_stride=0,
                draft_q_ids_np=None, draft_q_probs_np=None,
                u_accept=np.array([0.0] * 14 + [last_u], dtype=np.float32), u_final=0.01,
            )
            assert e_oc.last_forward_profile["overflow"]
            assert matches == n_accepted
            assert accepted == [0] * 14 + [last_token]

        # Unbounded top-k uses the common eight-row verifier. Cross both panel
        # boundaries before rejecting a different proposal in the final row.
        for reject_at in (7, 14, 15):
            co_r.restore_from_snapshot(snap_o)
            proposals = [1] * 15
            uniforms = np.zeros(15, dtype=np.float32)
            if reject_at < 15:
                proposals[reject_at] = 0
                uniforms[reject_at] = 0.9
            rows = np.array(proposals, dtype=np.uint32)[:, None]
            accepted, matches, _ = e_or.forward_verify_sampled(
                np.array([[7, *proposals]], dtype=np.int64), co_r,
                temp=1.0, top_p=1.0, top_k=0, proposals=proposals, draft_mode=1,
                draft_q_sel=np.ones(15, dtype=np.float32),
                draft_q_cnt=np.ones(15, dtype=np.uint32), draft_q_stride=1,
                draft_q_ids_np=rows, draft_q_probs_np=np.ones_like(rows, dtype=np.float32),
                u_accept=uniforms, u_final=1e-7,
            )
            assert matches == reject_at
            assert accepted == [1] * matches + [int(matches < 15)]
    finally:
        e_or.close()
        e_oc.close()


@pytest.mark.parametrize("automatic", [False, True])
def test_qwen4_native_cert4p1_mode_c_and_mtp_chain_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, automatic):
    """Verify Mode C prompt-tail recovery (`b8..b11`) and Single-CB GPU-gated `mtp_chain_sample`."""
    from runtime_mlx.common.speculative import DinkelbachStoppingPolicy, calibrated_sampling_step_accept
    from runtime_mlx.qwen4.generate import _build_mtp_chain_gate_cfg, _extra_tail_start
    from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx

    pack_dir = _build_cert4p1_qwen4(tmp_path, seed=4061, force_overflow=False)
    monkeypatch.setenv("LAMQ_QWEN4_CERT4P1", "1")
    if automatic:
        monkeypatch.delenv("LAMQ_QWEN4_MTP_TAIL_BUCKETS", raising=False)
    else:
        monkeypatch.setenv("LAMQ_QWEN4_MTP_TAIL_BUCKETS", "1")
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN_GATE", "1")

    m_c4 = Qwen4MLXModel(pack_dir)
    assert m_c4.lm_head._cert4p1 is not None
    eng = m_c4._get_native_engine()
    assert eng is not None and eng._has_cert4p1 and eng.has_mtp_chain_gate

    mtp_dir = _build_synth_mtp_dir(tmp_path / "c4_mode_c_mtp", seed=4161)
    mtp = load_qwen4_drafter_mlx(mtp_dir, m_c4)
    assert eng.bind_mtp(mtp)

    try:
        hw = mx.array(
            (np.random.default_rng(123).standard_normal((1, 1, 8192)) * 0.25).astype(np.float32),
            dtype=mx.bfloat16,
        )
        mx.eval(hw)

        # --- Part 1: Mode C (`LAMQ_QWEN4_MTP_TAIL_BUCKETS=1` + `set_mtp_prompt_tail_cands`) ---
        # `b10` rows [:4] have boosted scales (0.25 vs 0.01..0.04) and live in tail mat 3 (outside b7).
        b10_rows = np.array(mx.load(str(pack_dir / "head_packed.safetensors"))["b10.rows"], dtype=np.int32)
        boosted_b10_ids = [int(x) for x in b10_rows[:4].tolist()]
        for tid in boosted_b10_ids:
            hit = m_c4.lm_head._cert4p1.lookup_tail_entry(tid, min_mat=1)
            assert hit is not None and hit[1] == 3

        # Both draft vocabularies exclude the boosted b10 tokens without prompt candidates.
        eng.set_mtp_prompt_tail_cands(None, version=0, owner_id=0)
        dk_np = mtp.make_cache(max_seq=32)
        _, _, _, qids_no_prompt, _ = eng.mtp_step_sample(
            33, hw, dk_np, logits_mode=2, temp=0.7, top_p=0.95, top_k=20, u_val=0.31,
        )
        assert not (set(qids_no_prompt.tolist()) & set(boosted_b10_ids))

        # With Mode C prompt tail cands uploaded: boosted b10 tokens are directly refined & recovered!
        start = _extra_tail_start(m_c4.lm_head, 262144) if automatic else 1
        assert start == (3 if automatic else 1)
        p_cands, seen_set = m_c4.lm_head.build_prompt_tail_cands(boosted_b10_ids, min_mat=start)
        assert p_cands.shape == (4, 2) and seen_set == set(boosted_b10_ids)
        eng.set_mtp_prompt_tail_cands(p_cands, version=1, owner_id=77)
        dk_wp = mtp.make_cache(max_seq=32)
        _, _, _, qids_with_prompt, qprs_with_prompt = eng.mtp_step_sample(
            33, hw, dk_wp, logits_mode=2, temp=0.7, top_p=0.95, top_k=20, u_val=0.31,
        )
        recovered = set(qids_with_prompt.tolist()) & set(boosted_b10_ids)
        assert len(recovered) >= 1, f"Mode C failed to recover boosted b10 prompt tokens: {qids_with_prompt.tolist()}"
        assert abs(float(qprs_with_prompt.sum()) - 1.0) < 1e-4

        # --- Part 2: Single-CB GPU-gated `mtp_chain_sample(..., gate_cfg=...)` ---
        u_vals = [0.21, 0.37, 0.53, 0.69, 0.17]
        K = 5

        # 2a. Un-gated reference chain (`gate_cfg=None`, K=5)
        dk_ref = mtp.make_cache(max_seq=32)
        ref_toks, ref_prs, ref_qcs, ref_qids, ref_qprs = eng.mtp_chain_sample(
            dk_ref, tok_id=33, chain_len=K, u_vals=u_vals, h_wide_mx=hw,
            logits_mode=2, temp=0.7, top_p=0.95, top_k=20, save_anchor_after_0=True, gate_cfg=None,
        )
        assert len(ref_toks) == K and dk_ref.seen_tokens == K
        ref_k_np = np.array(dk_ref.k_cache[0])

        # Compare the chain against independent command buffers using the same uniforms.
        # Comparing two chain modes alone misses errors in their shared device-token path.
        dk_step = mtp.make_cache(max_seq=32)
        prev = 33
        eng.set_forward_profile(detailed=True)
        for i, u in enumerate(u_vals):
            tok, prob, count, qids, qprs = eng.mtp_step_sample(
                prev, hw if i == 0 else None, dk_step, logits_mode=2,
                temp=0.7, top_p=0.95, top_k=20, u_val=u,
            )
            assert tok == ref_toks[i] and count == ref_qcs[i]
            assert prob == pytest.approx(ref_prs[i], abs=1e-6)
            np.testing.assert_array_equal(qids, ref_qids[i])
            np.testing.assert_allclose(qprs, ref_qprs[i], atol=1e-6)
            if eng.last_mtp_stages_ms:
                assert {"prefix_kv_sync", "qsa_index", "moe_dn", "cert_merge"} <= eng.last_mtp_stages_ms.keys()
            prev = tok
        eng.set_forward_profile(False)
        assert eng.last_mtp_stages_ms is None
        np.testing.assert_array_equal(np.array(dk_step.k_cache[0])[:, :, :K], ref_k_np[:, :, :K])
        np.testing.assert_array_equal(
            np.array(dk_step.qsa_k_raw[0].view(mx.uint16)), np.array(dk_ref.qsa_k_raw[0].view(mx.uint16)),
        )

        # 2b. Full chain completion under GPU gate (`tau_step=0.0`, no EOS match) -> bit-exact match!
        dk_full = mtp.make_cache(max_seq=32)
        full_cfg = {
            "enabled": True,
            "use_cal_samp": True,
            "eos_ids": [],
            "ema_step_acc": 0.78,
            "cal": 1.0,
            "tau_step": [0.0] * 16,
            "rho_next": [1.0] * 16,
        }
        f_toks, f_prs, f_qcs, _, _ = eng.mtp_chain_sample(
            dk_full, tok_id=33, chain_len=K, u_vals=u_vals, h_wide_mx=hw,
            logits_mode=2, temp=0.7, top_p=0.95, top_k=20, save_anchor_after_0=True, gate_cfg=full_cfg,
        )
        assert f_toks == ref_toks and f_qcs == ref_qcs
        assert np.allclose(f_prs, ref_prs, atol=1e-6)
        assert dk_full.seen_tokens == K
        assert np.array_equal(np.array(dk_full.k_cache[0])[:, :, :K], ref_k_np[:, :, :K])

        # 2c. EOS early-exit (pick a token from `ref_toks` -> stops at its first occurrence `eos_n_ok < K`!)
        eos_tok = next((t for t in ref_toks[1 : K - 1] if t != ref_toks[0]), ref_toks[0])
        eos_n_ok = ref_toks.index(eos_tok) + 1
        assert eos_n_ok < K
        dk_eos = mtp.make_cache(max_seq=32)
        eng._ensure_mtp_cache_ready(dk_eos, 32, 33)
        mx.eval(dk_eos.k_cache[0])
        eos_k_before = np.array(dk_eos.k_cache[0]).copy()
        eos_cfg = dict(full_cfg, eos_ids=[int(eos_tok)])
        e_toks, e_prs, _, _, _ = eng.mtp_chain_sample(
            dk_eos, tok_id=33, chain_len=K, u_vals=u_vals, h_wide_mx=hw,
            logits_mode=2, temp=0.7, top_p=0.95, top_k=20, save_anchor_after_0=True, gate_cfg=eos_cfg,
        )
        assert len(e_toks) == eos_n_ok and e_toks == ref_toks[:eos_n_ok]
        assert np.allclose(e_prs, ref_prs[:eos_n_ok], atol=1e-6)
        eos_k_after = np.array(dk_eos.k_cache[0])
        assert np.array_equal(eos_k_after[:, :, :eos_n_ok], ref_k_np[:, :, :eos_n_ok])
        assert np.array_equal(eos_k_after[:, :, eos_n_ok:K], eos_k_before[:, :, eos_n_ok:K]), "Skipped KV slots mutated after EOS!"
        assert dk_eos.seen_tokens == eos_n_ok

        # 2d. Exact DinkelbachStoppingPolicy early-exit (`_build_mtp_chain_gate_cfg` matches CPU policy!)
        dink = DinkelbachStoppingPolicy(base_steps=2, max_steps=K, sampling_mode=True)
        # Compute CPU ground-truth stop step using the exact same DinkelbachStoppingPolicy
        cpu_n_ok = 0
        cum_c = 1.0
        for s_i in range(K):
            cpu_n_ok = s_i + 1
            s_acc = calibrated_sampling_step_accept(ref_prs[s_i])
            cum_c *= s_acc
            if s_i + 1 < K and not dink.should_continue_step(s_i + 1, s_acc, cum_c, K):
                break
        # Force an early-exit if synthetic random logits happened to pass all 5 steps
        gcfg_dink = _build_mtp_chain_gate_cfg(dink, eos_ids=None, k_max=K)
        assert gcfg_dink is not None
        if cpu_n_ok == K:
            gcfg_dink["tau_step"][2] = 0.9999
            cpu_n_ok = 3
        dk_dink = mtp.make_cache(max_seq=32)
        dk_dink.start_streaming()
        eng._ensure_mtp_cache_ready(dk_dink, 32, 33)
        mx.eval(dk_dink.k_cache[0])
        dink_k_before = np.array(dk_dink.k_cache[0]).copy()
        d_toks, d_prs, _, _, _ = eng.mtp_chain_sample(
            dk_dink, tok_id=33, chain_len=K, u_vals=u_vals, h_wide_mx=hw,
            logits_mode=2, temp=0.7, top_p=0.95, top_k=20, save_anchor_after_0=True, gate_cfg=gcfg_dink,
        )
        assert len(d_toks) == cpu_n_ok and d_toks == ref_toks[:cpu_n_ok]
        assert np.allclose(d_prs, ref_prs[:cpu_n_ok], atol=1e-6)
        dink_k_after = np.array(dk_dink.k_cache[0])
        assert np.array_equal(dink_k_after[:, :, :cpu_n_ok], ref_k_np[:, :, :cpu_n_ok])
        assert np.array_equal(dink_k_after[:, :, cpu_n_ok:K], dink_k_before[:, :, cpu_n_ok:K]), "Skipped KV slots mutated!"
        assert dk_dink.seen_tokens == cpu_n_ok
        # Verify anchor truncation cleanly restores to step 0 anchor (`pos=1`)!
        dk_dink.truncate(1)
        assert dk_dink.seen_tokens == 1

        # Check the resident gate immediately either side of its CPU threshold.
        from runtime_mlx.qwen4.generate import _LongPromptMTPPolicy, _MTP_COST, _SampledMTPPolicy

        policy = _LongPromptMTPPolicy if automatic else _SampledMTPPolicy
        resident = policy(
            base_steps=3, max_steps=K, sampling_mode=True, prior_tau=0.4, cost_profile=_MTP_COST,
        )
        cfg = _build_mtp_chain_gate_cfg(resident, eos_ids=None, k_max=K)
        assert cfg and cfg["resident_sampling"]
        reach = 1.0
        for j, prob in enumerate(ref_prs[: K - 1]):
            estimate = resident.step_accept(prob, j)
            reach *= estimate
            marginal = reach * resident.expected_next_accept(j + 1, estimate)
            for delta, expected in [(1e-4, j + 1), (-1e-4, K)]:
                thresholds = [0.0] * 16
                thresholds[j] = marginal + delta
                dk_gate = mtp.make_cache(max_seq=32)
                tokens, probs, counts, _, _ = eng.mtp_chain_sample(
                    dk_gate, tok_id=33, chain_len=K, u_vals=u_vals, h_wide_mx=hw,
                    logits_mode=2, temp=0.7, top_p=0.95, top_k=20, save_anchor_after_0=True,
                    gate_cfg=dict(cfg, tau_step=thresholds),
                )
                assert dk_gate.seen_tokens == expected
                assert tokens == ref_toks[:expected] and counts == ref_qcs[:expected]
                np.testing.assert_allclose(probs, ref_prs[:expected], atol=1e-6)
    finally:
        eng.close()


def _build_split_qwen4(root: Path, seed: int = 7771) -> Path:
    """Convert a 3-layer full-geometry Qwen4 pack into a real split pack (32 hot + 224 cold experts/layer)."""
    target_dir = _build_full_geom_qwen4(root, seed=seed)
    rng = np.random.default_rng(seed + 1)
    H, I, E = 2048, 512, 256
    fid_to_fmt = {v: k for k, v in FMT_TO_ID.items()}

    # Add a second split router mode ("balanced") to steering.safetensors
    steering = dict(mx.load(str(target_dir / "steering.safetensors")))
    for li in range(3):
        steering[f"split.routers.stock.layer_{li:02d}"] = steering[f"model.language_model.layers.{li}.mlp.gate.weight"]
        steering[f"split.routers.balanced.layer_{li:02d}"] = mx.array(
            (rng.standard_normal((E, H)) * 0.08).astype(np.float32), dtype=mx.bfloat16,
        )
    mx.save_safetensors(str(target_dir / "steering.safetensors"), steering)

    # Keep 32 hot experts (16 rtr2, 10 rtr3, 6 rtr4) and move the remaining 224 to layer_XX_cold.bin!
    hot_set = set(list(range(0, 16)) + list(range(160, 170)) + list(range(224, 230)))
    for li in range(3):
        lt = dict(mx.load(str(target_dir / f"layer_{li:02d}_packed.safetensors")))
        meta = json.loads((target_dir / f"layer_{li:02d}_meta.json").read_text())
        gu_fmt = np.array(lt["exp.gu.fmt"], dtype=np.uint8)
        dn_fmt = np.array(lt["exp.dn.fmt"], dtype=np.uint8)
        old_slot = np.array(lt["exp.gu.slot"], dtype=np.int32)

        new_gu_slot = np.full((E,), -1, dtype=np.int32)
        new_dn_slot = np.full((E,), -1, dtype=np.int32)
        hot_by_fmt: dict[str, list[int]] = {"rtr2": [], "rtr3": [], "rtr4": []}
        cold_index: dict[str, Any] = {}
        cold_chunks: list[bytes] = []
        cursor = 0

        raw_gu = {
            f: (np.array(lt[f"exp.gu.{f}.codes"]).view(np.uint32), np.array(lt[f"exp.gu.{f}.scales"], dtype=np.float16))
            for f in ("rtr2", "rtr3", "rtr4")
        }
        raw_dn = {
            f: (
                np.array(lt[f"exp.dn.{f}.codes"]).view(np.uint32),
                np.array(lt[f"exp.dn.{f}.scales"], dtype=np.float16),
                np.array(lt[f"exp.dn.{f}.s_in_bits"], dtype=np.uint8),
            )
            for f in ("rtr2", "rtr3", "rtr4")
        }

        for e in range(E):
            gf = fid_to_fmt[int(gu_fmt[e])]
            df = fid_to_fmt[int(dn_fmt[e])]
            os_i = int(old_slot[e])
            if e in hot_set:
                new_gu_slot[e] = len(hot_by_fmt[gf])
                new_dn_slot[e] = len(hot_by_fmt[df])
                hot_by_fmt[gf].append(os_i)
            else:
                gc = np.ascontiguousarray(raw_gu[gf][0][os_i])
                gs = np.ascontiguousarray(raw_gu[gf][1][os_i])
                dc = np.ascontiguousarray(raw_dn[df][0][os_i])
                ds = np.ascontiguousarray(raw_dn[df][1][os_i])
                sb = np.ascontiguousarray(raw_dn[df][2][os_i])
                parts = [
                    {"side": "gu", "name": "codes", "dtype": "uint32", "shape": list(gc.shape), "nbytes": int(gc.nbytes)},
                    {"side": "gu", "name": "scales", "dtype": "float16", "shape": list(gs.shape), "nbytes": int(gs.nbytes)},
                    {"side": "dn", "name": "codes", "dtype": "uint32", "shape": list(dc.shape), "nbytes": int(dc.nbytes)},
                    {"side": "dn", "name": "scales", "dtype": "float16", "shape": list(ds.shape), "nbytes": int(ds.nbytes)},
                    {"side": "dn", "name": "s_in_bits", "dtype": "uint8", "shape": list(sb.shape), "nbytes": int(sb.nbytes)},
                ]
                blob = gc.tobytes() + gs.tobytes() + dc.tobytes() + ds.tobytes() + sb.tobytes()
                cold_index[str(e)] = {
                    "offset": cursor,
                    "nbytes": len(blob),
                    "gu_fmt": gf,
                    "dn_fmt": df,
                    "parts": parts,
                }
                cold_chunks.append(blob)
                cursor += len(blob)

        (target_dir / f"layer_{li:02d}_cold.bin").write_bytes(b"".join(cold_chunks))
        lt.pop("exp.gu.slot", None)
        lt.pop("exp.dn.slot", None)
        lt["exp.gu.hot_slot"] = mx.array(new_gu_slot)
        lt["exp.dn.hot_slot"] = mx.array(new_dn_slot)
        for f in ("rtr2", "rtr3", "rtr4"):
            idx = np.array(hot_by_fmt[f], dtype=np.int32)
            lt[f"exp.gu.{f}.codes"] = mx.array(raw_gu[f][0][idx].view(np.uint8))
            lt[f"exp.gu.{f}.scales"] = mx.array(raw_gu[f][1][idx], dtype=mx.float16)
            lt[f"exp.dn.{f}.codes"] = mx.array(raw_dn[f][0][idx].view(np.uint8))
            lt[f"exp.dn.{f}.scales"] = mx.array(raw_dn[f][1][idx], dtype=mx.float16)
            lt[f"exp.dn.{f}.s_in_bits"] = mx.array(raw_dn[f][2][idx], dtype=mx.uint8)
        mx.save_safetensors(str(target_dir / f"layer_{li:02d}_packed.safetensors"), lt)
        meta["is_split"] = True
        meta["experts"]["cold_file"] = f"layer_{li:02d}_cold.bin"
        meta["experts"]["cold_index"] = cold_index
        (target_dir / f"layer_{li:02d}_meta.json").write_text(json.dumps(meta))

    manifest = json.loads((target_dir / "manifest.json").read_text())
    manifest["format"] = "qwen4-packed-1-split"
    manifest["router_modes"] = ["stock", "balanced"]
    (target_dir / "manifest.json").write_text(json.dumps(manifest))
    return target_dir


@pytest.mark.parametrize("gpu_cache_mb", [0, 32, 4])
def test_qwen4_native_split_parity_and_modes(tmp_path: Path, monkeypatch, gpu_cache_mb: int) -> None:
    """Verify Native Metal 4 Qwen4 split engine across gpu_cache_mb=0, normal LRU pool, and overflow pool."""
    from runtime_mlx.common.speculative import build_dfs_tree

    split_dir = _build_split_qwen4(tmp_path / f"sp_{gpu_cache_mb}", seed=7771 + gpu_cache_mb)

    monkeypatch.setenv("LAMQ_QWEN4_NATIVE_SPLIT", "0")
    m_ref = Qwen4MLXModel(split_dir, gpu_expert_cache_mb=gpu_cache_mb)
    assert m_ref.is_split and m_ref._get_native_engine() is None

    monkeypatch.setenv("LAMQ_QWEN4_NATIVE_SPLIT", "1")
    m_nat = Qwen4MLXModel(split_dir, gpu_expert_cache_mb=gpu_cache_mb)
    assert m_nat.is_split and can_use_native_qwen4(m_nat)
    eng = m_nat._get_native_engine()
    assert eng is not None and eng._is_split

    try:
        prompt = np.array([[5, 19, 44, 77, 102, 13, 88, 211]], dtype=np.int64)
        c_ref = m_ref.make_cache(max_seq=64)
        c_nat = m_nat.make_cache(max_seq=64)
        m_ref.prefill(prompt, c_ref)
        m_nat.prefill(prompt, c_nat)
        snap = c_ref.snapshot_cpu()

        # 1. T=1, T=4, and T=6 full logits parity (testing both mmap & pread paths!)
        for io_mode, seq in [("mmap", [[33]]), ("pread", [[33, 41, 52, 63]]), ("mmap", [[12, 24, 36, 48, 60, 72]])]:
            monkeypatch.setenv("LAMQ_QWEN4_SPLIT_IO_MODE", io_mode)
            c_ref.restore_from_snapshot(snap)
            c_nat.restore_from_snapshot(snap)
            ids_np = np.array(seq, dtype=np.int64)
            lg_ref = m_ref(mx.array(ids_np, dtype=mx.int32), cache=c_ref, ids_np=ids_np, logits_mode="all")
            lg_nat = eng.forward(ids_np, c_nat, logits_mode="all")
            mx.eval(lg_ref, lg_nat)
            r_np = np.array(lg_ref, dtype=np.float32)
            n_np = np.array(lg_nat, dtype=np.float32)
            max_diff = float(np.abs(r_np - n_np).max())
            cos = float(np.dot(r_np.ravel(), n_np.ravel()) / (np.linalg.norm(r_np) * np.linalg.norm(n_np) + 1e-12))
            assert cos > 0.9995 and max_diff < 0.10, f"Split T={len(seq[0])} io={io_mode} cache={gpu_cache_mb}: max_diff={max_diff} cos={cos}"
            # Verify exact argmax on all non-tied positions and tight logit margin on synthetic Gaussian ties.
            for ti in range(r_np.shape[1]):
                r_row = r_np[0, ti]
                n_row = n_np[0, ti]
                ri = int(np.argmax(r_row))
                ni = int(np.argmax(n_row))
                if ri != ni:
                    row_max_diff = float(np.abs(r_row - n_row).max())
                    gap = float(r_row[ri] - r_row[ni])
                    assert gap <= 2.0 * row_max_diff + 1e-4, (
                        f"Split T={len(seq[0])} t={ti}: argmax mismatch {ri} vs {ni} "
                        f"with gap={gap:.4f} > 2*max_diff={2.0 * row_max_diff:.4f}"
                    )

        monkeypatch.delenv("LAMQ_QWEN4_SPLIT_IO_MODE", raising=False)

        # 2. Sequential multi-step decode (exercises LRU hits, misses, evictions, and stats!)
        c_ref.restore_from_snapshot(snap)
        c_nat.restore_from_snapshot(snap)
        tok_r = tok_n = 33
        for _ in range(5):
            ids_r = np.array([[tok_r]], dtype=np.int64)
            lg_r = m_ref(mx.array(ids_r, dtype=mx.int32), cache=c_ref, ids_np=ids_r, logits_mode="last")
            mx.eval(lg_r)
            tok_r = int(mx.argmax(lg_r[0, -1]).item())
            tok_n = eng.forward_greedy_token(tok_n, c_nat)
            assert tok_n == tok_r
        assert m_nat.cold_store is not None and m_nat.cold_store.misses > 0 and m_nat.cold_store.bytes_read > 0
        if gpu_cache_mb > 0:
            st = m_nat.gpu_expert_cache_stats()
            assert st["slots"] > 0 and st["resident"] > 0 and (st["hits"] + st["misses"]) > 0

        # 3. Rollback & SpecTree verification parity
        c_ref.restore_from_snapshot(snap)
        c_nat.restore_from_snapshot(snap)
        v_np = np.array([[33, 17, 29, 88]], dtype=np.int64)
        lg_r_rb = m_ref(mx.array(v_np, dtype=mx.int32), cache=c_ref, ids_np=v_np, record_hist=True)
        toks_n_rb, _ = eng.forward_verify_greedy(v_np, c_nat, record_hist=True)
        mx.eval(lg_r_rb)
        assert toks_n_rb == [int(x) for x in mx.argmax(lg_r_rb[0], axis=-1).tolist()]
        c_ref.rollback_verify(2, len(prompt[0]))
        c_nat.rollback_verify(2, len(prompt[0]))
        nxt_r = m_ref(mx.array([[55]], dtype=mx.int32), cache=c_ref, ids_np=np.array([[55]], dtype=np.int64), logits_mode="last")
        mx.eval(nxt_r)
        assert eng.forward_greedy_token(55, c_nat) == int(mx.argmax(nxt_r[0, -1]).item())

        # SpecTree verify + commit
        tree = build_dfs_tree(33, [[17, 29], [88]])
        c_ref.restore_from_snapshot(snap)
        c_nat.restore_from_snapshot(snap)
        t_np = np.array([tree.tokens], dtype=np.int64)
        lg_tr = m_ref(mx.array(t_np, dtype=mx.int32), cache=c_ref, ids_np=t_np, record_hist=True, spec_tree=tree)
        toks_tn, _ = eng.forward_verify_tree_greedy(t_np, c_nat, tree, return_wide_hidden=False)
        mx.eval(lg_tr)
        assert toks_tn == [int(x) for x in mx.argmax(lg_tr[0], axis=-1).tolist()]
        c_ref.commit_tree_verify([0, 3], len(prompt[0]), layers=m_ref.layers, cos_table=m_ref.cos_table, sin_table=m_ref.sin_table)
        c_nat.commit_tree_verify([0, 3], len(prompt[0]), layers=m_nat.layers, cos_table=m_nat.cos_table, sin_table=m_nat.sin_table)
        aft_r = m_ref(mx.array([[71]], dtype=mx.int32), cache=c_ref, ids_np=np.array([[71]], dtype=np.int64), logits_mode="last")
        mx.eval(aft_r)
        assert eng.forward_greedy_token(71, c_nat) == int(mx.argmax(aft_r[0, -1]).item())

        # 4. Router mode switch (`set_router_mode`) updates native engine cleanly
        m_ref.set_router_mode("balanced")
        m_nat.set_router_mode("balanced")
        c_ref.restore_from_snapshot(snap)
        c_nat.restore_from_snapshot(snap)
        rb_r = m_ref(mx.array([[33]], dtype=mx.int32), cache=c_ref, ids_np=np.array([[33]], dtype=np.int64), logits_mode="last")
        mx.eval(rb_r)
        assert eng.forward_greedy_token(33, c_nat) == int(mx.argmax(rb_r[0, -1]).item())
    finally:
        m_ref.close()
        m_nat.close()


def test_qwen4_split_stream_mtp_sampled_native_and_fallback(tmp_path: Path, monkeypatch) -> None:
    """Verify stream_qwen4 MTP sampled works both with Native Split=1 AND Native Split=0 (drafter_only fallback!)."""
    from runtime_mlx.qwen4 import load_qwen4_drafter_mlx, stream_qwen4

    split_dir = _build_split_qwen4(tmp_path / "sp_mtp", seed=7788)
    mtp_dir = _build_synth_mtp_dir(tmp_path / "sp_mtp_drafter", seed=7789)
    prompt = [5, 19, 44, 77]

    for nat_split in ("0", "1"):
        monkeypatch.setenv("LAMQ_QWEN4_NATIVE_SPLIT", nat_split)
        model = Qwen4MLXModel(split_dir, gpu_expert_cache_mb=0)
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        try:
            toks: list[int] = []
            for chunk in stream_qwen4(
                model,
                prompt,
                max_tokens=12,
                temp=0.7,
                top_p=0.95,
                top_k=20,
                seed=42,
                drafter=drafter,
                draft_steps=3,
            ):
                toks.extend(int(t) for t in chunk)
            assert len(toks) > 0 and all(0 <= t < model.config.vocab_size for t in toks)
        finally:
            model.close()


def test_qwen4_nax_chunk_gdn_and_hc_prefill_parity(synth_model: Qwen4MLXModel, monkeypatch) -> None:
    """Verify Metal 4 NAX Chunkwise GDN, Fused NAX HC, and full prefill->decode parity vs MLX."""
    from runtime_mlx.common.dense_stage import _has_mpp, _u32
    from runtime_mlx.common.metal_ops import gdn_step_tiled_ab_kernel, run_gdn_chunk_nax
    from runtime_mlx.qwen4.kernels import run_q4_hc_nax_q8
    from runtime_mlx.qwen4.ops import _hc_q_body_c

    if not _has_mpp() or mx.default_device() != mx.gpu:
        pytest.skip("Requires Apple M5/M6 Metal 4 NAX GPU")

    rng = np.random.default_rng(8080)
    HK, HV, D = 16, 32, 128
    for T in (64, 74, 256):
        q = mx.array(rng.standard_normal((T, HK, D)).astype(np.float32))
        q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (D ** -0.5)
        k = mx.array(rng.standard_normal((T, HK, D)).astype(np.float32))
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        v = mx.array(rng.standard_normal((T, HV, D)).astype(np.float32))
        x_gdn = mx.concatenate([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], axis=-1)
        ab_p = mx.array(rng.standard_normal((T, 2 * HV)).astype(np.float32), dtype=mx.bfloat16)
        A_en = -mx.exp(mx.array((rng.standard_normal(HV) * 0.5 - 1.0).astype(np.float32)))
        dtb = mx.array(rng.standard_normal(HV).astype(np.float32))
        S_in = mx.array((rng.standard_normal((HV, D, D)) * 0.1).astype(np.float32))
        t_m = _u32(T)
        mx.eval(x_gdn, ab_p, A_en, dtb, S_in, t_m)

        y_ref, S_ref = gdn_step_tiled_ab_kernel(
            inputs=[x_gdn, ab_p, A_en, dtb, S_in, t_m],
            template=[("HK", HK), ("HV", HV), ("DK", D), ("DV", D)],
            grid=(32, D // 8, HV),
            threadgroup=(32, 4, 1),
            output_shapes=[(T, HV * D), (HV, D, D)],
            output_dtypes=[mx.float32, mx.float32],
        )
        y_got, S_got = run_gdn_chunk_nax(x_gdn, ab_p, A_en, dtb, S_in, t_m, T=T, HK=HK, HV=HV)
        mx.eval(y_ref, S_ref, y_got, S_got)
        y_cos = float(mx.sum(y_ref * y_got) / (mx.linalg.norm(y_ref) * mx.linalg.norm(y_got) + 1e-12))
        s_cos = float(mx.sum(S_ref * S_got) / (mx.linalg.norm(S_ref) * mx.linalg.norm(S_got) + 1e-12))
        assert y_cos > 0.9999 and s_cos > 0.9999, f"GDN T={T}: y_cos={y_cos}, s_cos={s_cos}"

    # Fused NAX HC Q8 parity (explicitly quantize Q8 test weights regardless of default REPACK_HC=6)
    hc = synth_model.layers[0].attn_hc
    assert hc._fast_q8 and hc._hc_bits in (6, 8)
    w_dn_ref = mx.dequantize(*hc._dn_q8, group_size=64, bits=hc._hc_bits).astype(mx.bfloat16)
    w_up_ref = mx.dequantize(*hc._up_q8, group_size=64, bits=hc._hc_bits).astype(mx.bfloat16)
    wq_d, sc_d, bi_d = mx.quantize(w_dn_ref, group_size=64, bits=8)
    wq_u, sc_u, bi_u = mx.quantize(w_up_ref, group_size=64, bits=8)
    mx.eval(wq_d, sc_d, bi_d, wq_u, sc_u, bi_u)
    for T in (128, 137):
        hn = mx.array((rng.standard_normal((1, T, 8192)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(hn)
        ref_m, ref_i = _hc_q_body_c(hn, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u, 256, 0.25, 4, 2048, 8, 0)
        got_m, got_i = run_q4_hc_nax_q8(hn, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u)
        mx.eval(ref_m, ref_i, got_m, got_i)
        cm = float(mx.sum(ref_m.astype(mx.float32) * got_m.astype(mx.float32)) / (
            mx.linalg.norm(ref_m.astype(mx.float32)) * mx.linalg.norm(got_m.astype(mx.float32)) + 1e-12
        ))
        ci = float(mx.sum(ref_i.astype(mx.float32) * got_i.astype(mx.float32)) / (
            mx.linalg.norm(ref_i.astype(mx.float32)) * mx.linalg.norm(got_i.astype(mx.float32)) + 1e-12
        ))
        assert cm > 0.9999 and ci > 0.9999, f"HC T={T}: cm={cm}, ci={ci}"

    # Full E2E prefill (137 tokens) -> greedy decode parity with NAX GDN+HC ON vs OFF!
    prompt = list(rng.integers(1, synth_model.config.vocab_size, size=137))
    monkeypatch.setenv("LAMQ_QWEN4_NAX_GDN", "0")
    monkeypatch.setenv("LAMQ_QWEN4_NAX_HC", "0")
    c_off = synth_model.make_cache(max_seq=256)
    lg_off, _ = synth_model.prefill(prompt, c_off)
    mx.eval(lg_off)
    tok_off = int(mx.argmax(lg_off[0, -1]).item())

    monkeypatch.setenv("LAMQ_QWEN4_NAX_GDN", "1")
    monkeypatch.setenv("LAMQ_QWEN4_NAX_HC", "1")
    c_on = synth_model.make_cache(max_seq=256)
    lg_on, _ = synth_model.prefill(prompt, c_on)
    mx.eval(lg_on)
    tok_on = int(mx.argmax(lg_on[0, -1]).item())

    rf = lg_off.reshape(-1).astype(mx.float32)
    nf = lg_on.reshape(-1).astype(mx.float32)
    cos_e2e = float(mx.sum(rf * nf) / (mx.linalg.norm(rf) * mx.linalg.norm(nf) + 1e-12))
    assert cos_e2e > 0.998 and tok_on == tok_off, f"E2E prefill: cos={cos_e2e}, tok={tok_on} vs {tok_off}"
    # Verify post-prefill native decode step matches too!
    eng = synth_model._get_native_engine()
    assert eng is not None
    nxt_off = eng.forward_greedy_token(tok_off, c_off)
    nxt_on = eng.forward_greedy_token(tok_on, c_on)
    assert nxt_on == nxt_off


def test_qwen4_async_ple_overlap_and_incremental_prefetch_parity(
    synth_model: Qwen4MLXModel, tmp_path: Path, monkeypatch,
) -> None:
    """Verify bit-exact Layer-0/PLE 2-CB overlap, incremental PLE prefetch, and DFlash2 n_keep>8 lookup safety."""
    from runtime_mlx.common.speculative import build_dfs_tree
    from runtime_mlx.qwen4.generate import _PLEPrefetcher, stream_qwen4
    from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx

    m = synth_model
    eng = m._get_native_engine()
    assert eng is not None and len(m._ple_layers) == 1 and m._ple_pool is not None
    ple_lyr = m._ple_layers[0]
    eos_id = m.config.eos_token_id
    ctx_len = m.config.ngram_size - 1

    # 1. Bit-exact read_ple_with_prefetched vs read_ple & read_ple_tree (including EOS + partial/full hits)
    for prev_arr in (
        np.array([[eos_id, 17]], dtype=np.int64),
        np.array([[42, eos_id]], dtype=np.int64),
        np.array([[11, 29]], dtype=np.int64),
    ):
        ids_lin = np.array([[5, 19, 31, 47, 61]], dtype=np.int64)
        ref_r, ref_p, ref_n = ple_lyr.read_ple(ids_lin, prev_arr)

        # Partial hit (only tokens 0, 1, 2 prefetched) and full hit (all 5 prefetched)
        for n_pre in (1, 3, 5):
            pref = _PLEPrefetcher(ple_lyr, m._ple_pool)
            pref.submit_span(prev_arr, [int(x) for x in ids_lin[0, :n_pre]])
            got_r, got_p, got_n = ple_lyr.read_ple_with_prefetched(ids_lin, prev_arr, pref.futures)
            assert np.array_equal(got_r, ref_r)
            assert np.array_equal(got_p, ref_p)
            assert np.array_equal(got_n, ref_n)

        # Multi-branch DFS SpecTree parity (main branch + sibling fork prefetched)
        tree = build_dfs_tree(5, [[19, 31, 47], [88, 99]])
        ids_tr = np.array([list(tree.tokens)], dtype=np.int64)
        tp = {"parents": list(tree.parents)}
        ref_tr, ref_tp, _ = ple_lyr.read_ple_tree(ids_tr, prev_arr, tp)
        pref_tr = _PLEPrefetcher(ple_lyr, m._ple_pool)
        ctx_after_root = pref_tr.submit(prev_arr, 5)
        pref_tr.submit_span(ctx_after_root, [19, 31])
        pref_tr.submit(ctx_after_root, 88)
        got_tr, got_tp, _ = ple_lyr.read_ple_with_prefetched(ids_tr, prev_arr, pref_tr.futures, tree_plan=tp)
        assert np.array_equal(got_tr, ref_tr)
        assert np.array_equal(got_tp, ref_tp)

    # 2. Exact native forward parity: LAMQ_QWEN4_ASYNC_PLE=1 vs 0 across T=1 greedy, sampled, verify, and tree!
    prompt = [5, 11, 42, 7, 19, 100, 200, 33, 55, 77]
    c0 = m.make_cache(max_seq=64)
    c1 = m.make_cache(max_seq=64)
    m.prefill(prompt, c0)
    m.prefill(prompt, c1)

    monkeypatch.setenv("LAMQ_QWEN4_ASYNC_PLE", "0")
    t_off = eng.forward_greedy_token(23, c0)
    s_off = eng.forward_sample_token(t_off, c0, temp=0.7, top_p=0.95, top_k=16, u_val=0.37)
    v_ids = np.array([[s_off, 14, 28, 42, 56]], dtype=np.int64)
    vg_off, _ = eng.forward_verify_greedy(v_ids, c0, record_hist=True)
    c0.rollback_verify(2, c0.seen_tokens - 5)
    tree_v = build_dfs_tree(vg_off[1], [[12, 24], [36]])
    vt_off, _ = eng.forward_verify_tree_greedy(np.array([list(tree_v.tokens)], dtype=np.int64), c0, tree_v)

    monkeypatch.setenv("LAMQ_QWEN4_ASYNC_PLE", "1")
    t_on = eng.forward_greedy_token(23, c1)
    s_on = eng.forward_sample_token(t_on, c1, temp=0.7, top_p=0.95, top_k=16, u_val=0.37)
    # Mix prefetched anchor + async tail for verify_greedy and verify_tree_greedy!
    pref_v = _PLEPrefetcher(ple_lyr, m._ple_pool)
    pref_v.submit(c1.ple_ctx[ple_lyr.layer_idx], s_on)
    vg_on, _ = eng.forward_verify_greedy(v_ids, c1, record_hist=True, prefetched_ple=pref_v.futures)
    c1.rollback_verify(2, c1.seen_tokens - 5)
    pref_vt = _PLEPrefetcher(ple_lyr, m._ple_pool)
    c_after = pref_vt.submit(c1.ple_ctx[ple_lyr.layer_idx], vg_on[1])
    pref_vt.submit(c_after, 12)
    vt_on, _ = eng.forward_verify_tree_greedy(
        np.array([list(tree_v.tokens)], dtype=np.int64), c1, tree_v, prefetched_ple=pref_vt.futures,
    )
    assert t_on == t_off
    assert s_on == s_off
    assert vg_on == vg_off
    assert vt_on == vt_off
    assert np.array_equal(c0.ple_ctx[ple_lyr.layer_idx], c1.ple_ctx[ple_lyr.layer_idx])
    assert ctx_len >= 1

    # 3. E2E stream_qwen4 MTP + DFlash2 bit-exactness (including DFlash2 long PromptLookup n_keep > 8 regression!)
    mtp = load_qwen4_drafter_mlx(_build_synth_mtp_dir(tmp_path, seed=9101), m)
    monkeypatch.setenv("LAMQ_QWEN4_DINKELBACH", "0")
    monkeypatch.setenv("LAMQ_QWEN4_ASYNC_PLE", "0")
    monkeypatch.setenv("LAMQ_QWEN4_PREFETCH_PLE", "0")
    out_mtp_off = [t for ch in stream_qwen4(m, prompt, max_tokens=20, temp=0.0, drafter=mtp, draft_steps=3) for t in ch]
    monkeypatch.setenv("LAMQ_QWEN4_ASYNC_PLE", "1")
    monkeypatch.setenv("LAMQ_QWEN4_PREFETCH_PLE", "1")
    out_mtp_on = [t for ch in stream_qwen4(m, prompt, max_tokens=20, temp=0.0, drafter=mtp, draft_steps=3) for t in ch]
    assert out_mtp_on == out_mtp_off
    del mtp

    df2 = load_qwen4_drafter_mlx(_build_synth_df2_dir(tmp_path, seed=9102), m)
    try:
        # Repeating prompt triggers PromptLookup matches > 8 tokens (regression test for df2_drafter_only_fuse!)
        rep_prompt = [5, 11, 42, 7, 19, 23, 29, 31, 37, 41, 43, 47] * 4
        monkeypatch.setenv("LAMQ_QWEN4_ASYNC_PLE", "0")
        monkeypatch.setenv("LAMQ_QWEN4_PREFETCH_PLE", "0")
        out_df_off = [t for ch in stream_qwen4(m, rep_prompt, max_tokens=24, temp=0.0, drafter=df2) for t in ch]
        monkeypatch.setenv("LAMQ_QWEN4_ASYNC_PLE", "1")
        monkeypatch.setenv("LAMQ_QWEN4_PREFETCH_PLE", "1")
        out_df_on = [t for ch in stream_qwen4(m, rep_prompt, max_tokens=24, temp=0.0, drafter=df2) for t in ch]
        assert out_df_on == out_df_off
    finally:
        df2.close()
