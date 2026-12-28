"""End-to-end pure-MLX tests for the Qwen4 inference stack (zero PyTorch, zero downloaded weights).

Builds a tiny synthetic `qwen4-packed-1` checkpoint (linear-attention GDN layer + full-attention QSA
layer with PLE n-gram table) and a matching synthetic `qwen4-mtp-1` native MTP drafter in `tmp_path`,
then verifies:
  1. Model load, chunked vs single-chunk prefill parity, and autoregressive decode.
  2. Native MTP drafting & speculative decoding (`stream_qwen4`) matching non-drafted greedy tokens
     bit-for-bit, plus seeded sampled speculative decoding and SSD-embed reuse.
  3. Pure-disk streaming `Qwen4PromptCache` save (`store_from_caches`), incremental delta save, and
     restore (`match_into_caches`) parity with and without native MTP drafter (across `bf16` and `q8_0` KV).
  4. `Runtime.detect_format` / `inspect_model` / `Runtime.load` integration and lazy import hygiene
     (importing `runtime_mlx.qwen4` must not eagerly load Inkling model/generate/drafter modules).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.qwen4.codec import FMT_TO_ID
from runtime_mlx.qwen4 import (
    Qwen4MLXModel,
    Qwen4NativeMTPMLX,
    Qwen4PromptCache,
    load_qwen4_drafter_mlx,
    stream_qwen4,
)
from runtime_mlx.runtime import Runtime, detect_format, inspect_model


def _pack_signs_bits(signs_pm1: np.ndarray) -> np.ndarray:
    """Pack +/-1 int8 sign array `[..., n]` into little-endian uint8 bits `[..., n // 8]`."""
    bits = (signs_pm1 > 0).astype(np.uint8)
    return np.packbits(bits, axis=-1, bitorder="little")


def _make_packed_linear_tensors(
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
            rng.standard_normal((m, n)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
        )
        return
    if fmt == "lm8":
        codes = rng.integers(0, 256, size=(m, n), dtype=np.uint8)
    elif fmt == "rtr4":
        codes = rng.integers(0, 256, size=(m, n // 2), dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported synthetic fmt={fmt}")
    tensors[pref + "codes"] = mx.array(codes)
    tensors[pref + "scales"] = mx.array(rng.uniform(0.01, 0.05, size=(m,)).astype(np.float32), dtype=mx.float16)
    tensors[pref + "s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(n,)).astype(np.float32))


def _make_layer_files(
    rng: np.random.Generator,
    layer_idx: int,
    layer_type: str,
    cfg_dict: dict[str, Any],
    steering: dict[str, mx.array],
    *,
    prefix: str,
    has_ple: bool = False,
    native_mtp: bool = False,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    H = cfg_dict["hidden_size"]
    HC = cfg_dict["hc_count"]
    HC_W = HC * H
    HC_LR = cfg_dict["hc_lowrank"]
    I = cfg_dict["moe_intermediate_size"]
    SI = cfg_dict["shared_expert_intermediate_size"]
    E = cfg_dict["num_experts"]
    tensors: dict[str, mx.array] = {}
    linears_meta: dict[str, Any] = {}

    # Hyper-connection weights (attn + mlp)
    for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
        steering[f"{prefix}.{hc_name}.hc_norm.weight"] = mx.array(
            rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.{hc_name}.block_inject_weight.weight"] = mx.array(
            rng.standard_normal((HC, HC_W)).astype(np.float32) * 0.03, dtype=mx.bfloat16,
        )
        _make_packed_linear_tensors(rng, f"{hc_name}.input_mix_weight_down", HC_LR, HC_W, "lm8", tensors, linears_meta)
        _make_packed_linear_tensors(rng, f"{hc_name}.input_mix_weight_up", HC_W, HC_LR, "lm8", tensors, linears_meta)

    # PLE weights (layer_idx + 1 in ple_layer_ids)
    if has_ple:
        ple_dim = cfg_dict["ple_embed_dim"]
        _make_packed_linear_tensors(rng, "ple.key_proj", HC_W, ple_dim, "rtr4", tensors, linears_meta)
        _make_packed_linear_tensors(rng, "ple.value_proj", H, ple_dim, "fp16", tensors, linears_meta)
        steering[f"{prefix}.ple.norm_key.weight"] = mx.array(
            rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.ple.norm_query.weight"] = mx.array(
            rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.ple.norm_conv.weight"] = mx.array(
            rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.ple.conv1d.weight"] = mx.array(
            rng.standard_normal((HC_W, 1, cfg_dict["ple_conv_kernel_size"])).astype(np.float32) * 0.05,
            dtype=mx.float32,
        )
        n_ng = cfg_dict["ngram_size"] - 1
        heads_per_ng = cfg_dict["heads_per_ngram"]
        n_heads_total = n_ng * heads_per_ng
        # 1D multipliers of length ngram_size
        steering[f"{prefix}.ple.ple_embedding.layer_multipliers"] = mx.array(
            np.array([31, 17, 13][: cfg_dict["ngram_size"]], dtype=np.int64),
        )
        steering[f"{prefix}.ple.ple_embedding.ngram_heads_vocab_sizes"] = mx.array(
            np.full((n_heads_total,), 32, dtype=np.int64),
        )
        steering[f"{prefix}.ple.ple_embedding.ngram_heads_offsets"] = mx.array(
            np.arange(n_heads_total, dtype=np.int64) * 32,
        )

    # Attention block
    if layer_type == "linear_attention":
        HK = cfg_dict["linear_num_key_heads"]
        HV = cfg_dict["linear_num_value_heads"]
        DK = cfg_dict["linear_key_head_dim"]
        DV = cfg_dict["linear_value_head_dim"]
        kd = HK * DK
        vd = HV * DV
        cd = 2 * kd + vd
        _make_packed_linear_tensors(rng, "linear_attn.in_proj_qkv", cd, H, "lm8", tensors, linears_meta)
        _make_packed_linear_tensors(rng, "linear_attn.in_proj_z", vd, H, "lm8", tensors, linears_meta)
        _make_packed_linear_tensors(rng, "linear_attn.out_proj", H, vd, "lm8", tensors, linears_meta)
        steering[f"{prefix}.linear_attn.in_proj_a.weight"] = mx.array(
            rng.standard_normal((HV, H)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.linear_attn.in_proj_b.weight"] = mx.array(
            rng.standard_normal((HV, H)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.linear_attn.conv1d.weight"] = mx.array(
            rng.standard_normal((cd, 1, cfg_dict["linear_conv_kernel_dim"])).astype(np.float32) * 0.05,
            dtype=mx.float32,
        )
        steering[f"{prefix}.linear_attn.A_log"] = mx.array(
            rng.uniform(-2.0, 0.0, size=(HV,)).astype(np.float32), dtype=mx.float32,
        )
        steering[f"{prefix}.linear_attn.dt_bias"] = mx.array(
            rng.standard_normal((HV,)).astype(np.float32) * 0.1, dtype=mx.float32,
        )
        steering[f"{prefix}.linear_attn.norm.weight"] = mx.array(
            rng.standard_normal((DV,)).astype(np.float32) * 0.05 + 1.0, dtype=mx.bfloat16,
        )
    else:
        nh = cfg_dict["num_attention_heads"]
        nkv = cfg_dict["num_key_value_heads"]
        hd = cfg_dict["head_dim"]
        ih = cfg_dict["indexer_n_heads"]
        idim = cfg_dict["indexer_head_dim"]
        _make_packed_linear_tensors(rng, "self_attn.q_proj", nh * hd * 2, H, "lm8", tensors, linears_meta)
        _make_packed_linear_tensors(rng, "self_attn.o_proj", H, nh * hd, "lm8", tensors, linears_meta)
        if native_mtp:
            steering[f"{prefix}.self_attn.k_proj.weight"] = mx.array(
                rng.standard_normal((nkv * hd, H)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
            )
            steering[f"{prefix}.self_attn.v_proj.weight"] = mx.array(
                rng.standard_normal((nkv * hd, H)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
            )
        else:
            _make_packed_linear_tensors(rng, "self_attn.k_proj", nkv * hd, H, "fp16", tensors, linears_meta)
            _make_packed_linear_tensors(rng, "self_attn.v_proj", nkv * hd, H, "fp16", tensors, linears_meta)
        steering[f"{prefix}.self_attn.q_norm.weight"] = mx.array(
            rng.standard_normal((hd,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.self_attn.k_norm.weight"] = mx.array(
            rng.standard_normal((hd,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.self_attn.indexer.index_qk_proj.weight"] = mx.array(
            rng.standard_normal(((ih + 1) * idim, H)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.self_attn.indexer.q_layernorm.weight"] = mx.array(
            rng.standard_normal((idim,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )
        steering[f"{prefix}.self_attn.indexer.k_layernorm.weight"] = mx.array(
            rng.standard_normal((idim,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        )

    # MoE + shared expert
    steering[f"{prefix}.mlp.gate.weight"] = mx.array(
        rng.standard_normal((E, H)).astype(np.float32) * 0.1, dtype=mx.float32,
    )
    steering[f"{prefix}.mlp.shared_expert_gate.weight"] = mx.array(
        rng.standard_normal((1, H)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
    )
    _make_packed_linear_tensors(rng, "mlp.shared_expert.gate_proj", SI, H, "lm8", tensors, linears_meta)
    _make_packed_linear_tensors(rng, "mlp.shared_expert.up_proj", SI, H, "lm8", tensors, linears_meta)
    _make_packed_linear_tensors(rng, "mlp.shared_expert.down_proj", H, SI, "lm8", tensors, linears_meta)

    fid_rtr4 = FMT_TO_ID["rtr4"]
    tensors["exp.gu.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32))
    tensors["exp.gu.fmt"] = mx.array(np.full((E,), fid_rtr4, dtype=np.uint8))
    tensors["exp.dn.fmt"] = mx.array(np.full((E,), fid_rtr4, dtype=np.uint8))
    tensors["exp.gu.slot"] = mx.array(np.arange(E, dtype=np.int32))
    tensors["exp.dn.slot"] = mx.array(np.arange(E, dtype=np.int32))

    tensors["exp.gu.rtr4.codes"] = mx.array(rng.integers(0, 256, size=(E, 2 * I, H // 2), dtype=np.uint8))
    tensors["exp.gu.rtr4.scales"] = mx.array(rng.uniform(0.01, 0.04, size=(E, 2 * I)).astype(np.float32), dtype=mx.float16)
    tensors["exp.dn.rtr4.codes"] = mx.array(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
    tensors["exp.dn.rtr4.scales"] = mx.array(rng.uniform(0.01, 0.04, size=(E, H)).astype(np.float32), dtype=mx.float16)
    dn_s_in = rng.choice([-1, 1], size=(E, I)).astype(np.int8)
    tensors["exp.dn.rtr4.s_in_bits"] = mx.array(_pack_signs_bits(dn_s_in))

    layer_meta = {
        "layer_idx": layer_idx,
        "layer_type": layer_type,
        "linears": linears_meta,
        "experts": {
            "hidden_size": H,
            "intermediate_size": I,
            "num_experts": E,
            "gu_formats": {"rtr4": {"count": E, "out_rot": False}},
            "dn_formats": {"rtr4": {"count": E, "out_rot": False}},
        },
    }
    return tensors, layer_meta


def _build_synthetic_qwen4_and_mtp(root: Path, seed: int = 123) -> tuple[Path, Path]:
    """Create a tiny self-contained `qwen4-packed-1` target + `qwen4-mtp-1` native drafter."""
    rng = np.random.default_rng(seed)
    target_dir = root / "qwen4_tiny"
    mtp_dir = root / "qwen4_tiny_mtp"
    target_dir.mkdir(parents=True)
    mtp_dir.mkdir(parents=True)

    V, H, HC = 256, 256, 4
    cfg_dict: dict[str, Any] = {
        "model_type": "qwen4",
        "vocab_size": V,
        "hidden_size": H,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hc_count": HC,
        "hc_lowrank": 256,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "output_gate_type": "sigmoid",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 64,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": 256,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "eos_token_id": 255,
        "max_position_embeddings": 1024,
    }
    (target_dir / "config.json").write_text(json.dumps(cfg_dict))
    (target_dir / "manifest.json").write_text(json.dumps({
        "format": "qwen4-packed-1",
        "num_hidden_layers": 2,
        "vocab_size": V,
        "hidden_size": H,
    }))

    # Shared LUTs (lm8 + rtr4)
    luts = {
        "lm8": mx.array(np.linspace(-1.0, 1.0, 256, dtype=np.float32)),
        "rtr4": mx.array(rng.standard_normal((4096,)).astype(np.float32) * 0.2, dtype=mx.float32),
    }
    mx.save_safetensors(str(target_dir / "luts.safetensors"), luts)

    # Dense BF16 embedding table (exercises StreamingEmbedding SSD pread AND optional GPU-resident lookup)
    embed_meta = {"shape": [V, H], "buckets": [{"bucket": 0, "fmt": "fp16", "rows": V}]}
    (target_dir / "embed_meta.json").write_text(json.dumps(embed_meta))
    mx.save_safetensors(
        str(target_dir / "embed_packed.safetensors"),
        {
            "b0.rows": mx.array(np.arange(V, dtype=np.int32)),
            "b0.dense": mx.array(rng.standard_normal((V, H)).astype(np.float32) * 0.2, dtype=mx.bfloat16),
        },
    )

    # 3-bucket LM head (fp16 + lm8 + rtr4) exercising DenseStage AND draft_logits prefix matmul
    perm = rng.permutation(V).astype(np.int32)
    b0_n, b1_n = 32, 112
    b2_n = V - b0_n - b1_n
    head_meta = {
        "shape": [V, H],
        "buckets": [
            {"bucket": 0, "fmt": "fp16", "rows": b0_n},
            {"bucket": 1, "fmt": "lm8", "rows": b1_n},
            {"bucket": 2, "fmt": "rtr4", "rows": b2_n},
        ],
    }
    (target_dir / "head_meta.json").write_text(json.dumps(head_meta))
    mx.save_safetensors(
        str(target_dir / "head_packed.safetensors"),
        {
            "b0.rows": mx.array(perm[:b0_n], dtype=mx.int32),
            "b0.dense": mx.array(rng.standard_normal((b0_n, H)).astype(np.float32) * 0.1, dtype=mx.float16),
            "b1.rows": mx.array(perm[b0_n : b0_n + b1_n], dtype=mx.int32),
            "b1.codes": mx.array(rng.integers(0, 256, size=(b1_n, H), dtype=np.uint8)),
            "b1.scales": mx.array(rng.uniform(0.02, 0.08, size=(b1_n,)).astype(np.float32), dtype=mx.float16),
            "b1.s_in": mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32)),
            "b2.rows": mx.array(perm[b0_n + b1_n :], dtype=mx.int32),
            "b2.codes": mx.array(rng.integers(0, 256, size=(b2_n, H // 2), dtype=np.uint8)),
            "b2.scales": mx.array(rng.uniform(0.02, 0.08, size=(b2_n,)).astype(np.float32), dtype=mx.float16),
            "b2.s_in": mx.array(rng.choice([-1.0, 1.0], size=(H,)).astype(np.float32)),
        },
    )

    # Sharded BF16 PLE n-gram table (4 heads * 32 rows = 128 rows; per-head dim = ple_embed_dim // 4 = 64)
    ple_rows = 128
    n_ple_heads = (cfg_dict["ngram_size"] - 1) * cfg_dict["heads_per_ngram"]
    ple_dim = cfg_dict["ple_embed_dim"] // n_ple_heads
    ple_arr = mx.array(rng.standard_normal((ple_rows, ple_dim)).astype(np.float32) * 0.1, dtype=mx.bfloat16)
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

    # Target steering + 2 decoder layers
    steering: dict[str, mx.array] = {}
    for li, lt_name in enumerate(cfg_dict["layer_types"]):
        lt_tensors, lt_meta = _make_layer_files(
            rng, li, lt_name, cfg_dict, steering,
            prefix=f"model.language_model.layers.{li}",
            has_ple=(li + 1) in cfg_dict["ple_layer_ids"],
            native_mtp=False,
        )
        mx.save_safetensors(str(target_dir / f"layer_{li:02d}_packed.safetensors"), lt_tensors)
        (target_dir / f"layer_{li:02d}_meta.json").write_text(json.dumps(lt_meta))

    # Final hyper-connection mixer
    HC_W = HC * H
    HC_LR = cfg_dict["hc_lowrank"]
    steering["model.language_model.hyper_connection_mixer.hc_norm.weight"] = mx.array(
        rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
    )
    steering["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = mx.array(
        rng.standard_normal((HC_LR, HC_W)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
    )
    steering["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = mx.array(
        rng.standard_normal((HC_W, HC_LR)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
    )
    mx.save_safetensors(str(target_dir / "steering.safetensors"), steering)

    # Native MTP drafter (`qwen4-mtp-1`)
    mtp_steering: dict[str, mx.array] = {
        "mtp.pre_fc_norm_embedding.weight": mx.array(
            rng.standard_normal((H,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        ),
        "mtp.pre_fc_norm_hidden.weight": mx.array(
            rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        ),
        "mtp.fc_embedding.weight": mx.array(
            rng.standard_normal((H, H)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
        ),
        "mtp.fc_hidden.weight": mx.array(
            rng.standard_normal((H, H)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
        ),
        "mtp.hyper_connection_mixer.hc_norm.weight": mx.array(
            rng.standard_normal((HC_W,)).astype(np.float32) * 0.05, dtype=mx.bfloat16,
        ),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": mx.array(
            rng.standard_normal((HC_LR, HC_W)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
        ),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": mx.array(
            rng.standard_normal((HC_W, HC_LR)).astype(np.float32) * 0.04, dtype=mx.bfloat16,
        ),
    }
    mtp_tensors, mtp_meta = _make_layer_files(
        rng, 0, "full_attention", cfg_dict, mtp_steering,
        prefix="mtp.layers.0", has_ple=False, native_mtp=True,
    )
    mx.save_safetensors(str(mtp_dir / "luts.safetensors"), luts)
    mx.save_safetensors(str(mtp_dir / "layer_00_packed.safetensors"), mtp_tensors)
    mx.save_safetensors(str(mtp_dir / "steering.safetensors"), mtp_steering)
    (mtp_dir / "layer_00_meta.json").write_text(json.dumps(mtp_meta))
    (mtp_dir / "manifest.json").write_text(json.dumps({
        "format": "qwen4-mtp-1",
        "files": ["luts.safetensors", "layer_00_packed.safetensors", "layer_00_meta.json", "steering.safetensors"],
    }))

    return target_dir, mtp_dir


@pytest.fixture(scope="module")
def synthetic_qwen4_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _build_synthetic_qwen4_and_mtp(tmp_path_factory.mktemp("qwen4_mlx_e2e"))


def test_qwen4_prefill_chunk_parity_and_decode(synthetic_qwen4_dirs: tuple[Path, Path]) -> None:
    target_dir, _ = synthetic_qwen4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode="bf16")
    try:
        # Prompt length 24 > indexer_budget=16 exercises BOTH dense and sparse QSA paths, plus PLE + GDN.
        prompt = list(range(1, 25))
        c_full = model.make_cache(max_seq=64)
        logits_full, _ = model.prefill(prompt, c_full, chunk=24)

        c_chunked = model.make_cache(max_seq=64)
        logits_chunked, _ = model.prefill(prompt, c_chunked, chunk=7)

        mx.eval(logits_full, logits_chunked)
        diff = float(mx.max(mx.abs(logits_full - logits_chunked)).item())
        assert logits_full.shape == (1, 1, 256)
        assert diff < 0.15, f"Chunked vs single-chunk prefill logit drift too large: {diff}"
        assert int(mx.argmax(logits_full[0, -1]).item()) == int(mx.argmax(logits_chunked[0, -1]).item())

        # Autoregressive decode continuation from both caches stays consistent
        tok = int(mx.argmax(logits_full[0, -1]).item())
        l1 = model(mx.array([[tok]], dtype=mx.int32), c_full, logits_mode="last")
        l2 = model(mx.array([[tok]], dtype=mx.int32), c_chunked, logits_mode="last")
        mx.eval(l1, l2)
        assert float(mx.max(mx.abs(l1 - l2)).item()) < 0.15
    finally:
        model.close()


def test_qwen4_native_mtp_greedy_and_sampled_speculation(
    synthetic_qwen4_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_dir, mtp_dir = synthetic_qwen4_dirs
    # Enable draft-only frequency-bucket prefix matmul on the 3-bucket synthetic head
    monkeypatch.setenv("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "2")
    # Force SSD-streamed embeddings so verify-embedding reuse is exercised directly
    monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", "0")

    model = Qwen4MLXModel(target_dir, kv_mode="bf16")
    try:
        assert model.embed._gpu_dense is None
        assert model.lm_head.can_draft_vocab is True
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        assert isinstance(drafter, Qwen4NativeMTPMLX)

        prompt = list(range(3, 27))
        assert list(stream_qwen4(model, prompt, max_tokens=0, drafter=drafter)) == []
        plain_tokens = [
            tok
            for chunk in stream_qwen4(
                model, prompt, max_tokens=12, temp=0.0, eos_ids={-1},
            )
            for tok in chunk
        ]
        assert len(plain_tokens) == 12

        # Include a verification block beyond the old six-token Metal limit.
        for draft_steps in (2, 4, 8):
            stats: dict[str, Any] = {}
            mtp_tokens = [
                tok
                for chunk in stream_qwen4(
                    model, prompt, max_tokens=12, temp=0.0, eos_ids={-1},
                    drafter=drafter, draft_steps=draft_steps, stats_out=stats,
                )
                for tok in chunk
            ]
            assert mtp_tokens == plain_tokens, (
                f"Native MTP (k={draft_steps}) diverged from plain greedy: {mtp_tokens} != {plain_tokens}"
            )
            assert stats.get("decode_tokens", 0) == 11
            assert stats.get("tokens_per_check", 0.0) >= 1.0

        # Sampled speculative decoding (temp > 0, top_p < 1, top_k > 0, seeded) must be deterministic & valid
        sampled_a = [
            tok
            for chunk in stream_qwen4(
                model, prompt, max_tokens=10, temp=0.8, top_p=0.95, top_k=20, seed=42, eos_ids={255},
                drafter=drafter, draft_steps=3,
            )
            for tok in chunk
        ]
        sampled_b = [
            tok
            for chunk in stream_qwen4(
                model, prompt, max_tokens=10, temp=0.8, top_p=0.95, top_k=20, seed=42, eos_ids={255},
                drafter=drafter, draft_steps=3,
            )
            for tok in chunk
        ]
        assert 1 <= len(sampled_a) <= 10
        assert sampled_a == sampled_b
        assert all(0 <= t < 256 for t in sampled_a)
    finally:
        model.close()


@pytest.mark.parametrize("disk", [False, True])
def test_prefill_chunk_is_chosen_once_per_cached_request(synthetic_qwen4_dirs, tmp_path, monkeypatch, disk):
    target_dir, _ = synthetic_qwen4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode="bf16")
    sizes = []

    def choose(cache, d_kv, length, batch_size):
        sizes.append(length)
        return 512 if length > 1 else 256

    monkeypatch.setattr(model, "prefill_chunk_size", choose)
    prompt = list(range(1, 25))
    cache = Qwen4PromptCache(max_entries=0 if disk else 1, min_tokens=8, cache_dir=tmp_path if disk else None)
    try:
        outputs = []
        for cached, step in ((0, 512), (len(prompt) - 1, 256)):
            stats = {}
            outputs.append(list(stream_qwen4(model, prompt, prompt_cache=cache, max_tokens=1, stats_out=stats)))
            assert stats["prompt_cached_tokens"] == cached
            assert stats["prefill_chunk"] == step
        assert outputs[0] == outputs[1]
        assert sizes == [len(prompt) - 1, 1]
    finally:
        model.close()


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0"])
def test_qwen4_streaming_disk_prompt_cache_roundtrip(
    synthetic_qwen4_dirs: tuple[Path, Path],
    tmp_path: Path,
    kv_mode: str,
) -> None:
    target_dir, mtp_dir = synthetic_qwen4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode=kv_mode)
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        cache_dir = tmp_path / f"pc_{kv_mode}"
        pc = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir, min_disk_grow=4)

        prefix1 = list(range(5, 25))   # 20 tokens (> indexer_budget=16)
        prefix2 = prefix1 + [40, 41, 42, 43, 44, 45]  # 26 tokens -> delta save on top of prefix1
        full_prompt = prefix2 + [50, 51, 52]

        # 1. Fresh reference prefill of full_prompt (target + native MTP drafter)
        c_ref = model.make_cache(max_seq=64)
        d_ref = drafter.make_cache(max_seq=64)
        logits_ref, _ = model.prefill(full_prompt, c_ref, chunk=64, drafter=drafter, d_kv=d_ref)
        ref_next = int(mx.argmax(logits_ref[0, -1]).item())
        ref_draft_logits, _ = drafter.step(
            model.embed.lookup_np(np.array([[ref_next]], dtype=np.int64)),
            d_ref.last_hidden,
            kv_cache=d_ref,
            logits=True,
        )
        mx.eval(logits_ref, ref_draft_logits)

        # 2. Save base entry (prefix1), then delta entry (prefix2) via pure-disk streaming
        c_save = model.make_cache(max_seq=64)
        d_save = drafter.make_cache(max_seq=64)
        model.prefill(prefix1, c_save, chunk=64, drafter=drafter, d_kv=d_save)
        pc.store_from_caches(prefix1, c_save, d_save, model_key="m", disk_key="dk")

        model.prefill(prefix2[len(prefix1) :], c_save, chunk=64, drafter=drafter, d_kv=d_save)
        pc.store_from_caches(prefix2, c_save, d_save, model_key="m", disk_key="dk")

        # Confirm delta chain on disk has depth 1 (parent -> child)
        metas = list(pc._disk_index.values())
        assert len(metas) == 2
        assert any(m["parent_id"] is not None for m in metas)

        # 3. Reload a fresh cache manager pointing at the same disk directory and stream-restore into fresh caches
        pc_reload = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir, min_disk_grow=4)
        c_hit = model.make_cache(max_seq=64)
        d_hit = drafter.make_cache(max_seq=64)
        matched = pc_reload.match_into_caches(full_prompt, c_hit, d_hit, model_key="m", disk_key="dk")
        assert matched == len(prefix2)
        assert c_hit.seen_tokens == len(prefix2)
        assert d_hit.seen == len(prefix2) - 1

        logits_hit, _ = model.prefill(full_prompt[matched:], c_hit, chunk=64, drafter=drafter, d_kv=d_hit)
        hit_next = int(mx.argmax(logits_hit[0, -1]).item())
        hit_draft_logits, _ = drafter.step(
            model.embed.lookup_np(np.array([[hit_next]], dtype=np.int64)),
            d_hit.last_hidden,
            kv_cache=d_hit,
            logits=True,
        )
        mx.eval(logits_hit, hit_draft_logits)

        assert hit_next == ref_next
        assert float(mx.max(mx.abs(logits_hit - logits_ref)).item()) < 0.05
        assert float(mx.max(mx.abs(hit_draft_logits - ref_draft_logits)).item()) < 0.05
    finally:
        model.close()


def test_runtime_detection_and_lazy_inkling_import(synthetic_qwen4_dirs: tuple[Path, Path]) -> None:
    target_dir, _ = synthetic_qwen4_dirs
    assert detect_format(target_dir) == "qwen4-packed-1"
    info = inspect_model(target_dir)
    assert info["format"] == "qwen4-packed-1"

    # Verify clean decoupling in a fresh subprocess: importing runtime_mlx.qwen4 and runtime_mlx.common
    # must load ZERO runtime_mlx.legacy.* modules.
    code = (
        "import sys, runtime_mlx.common, runtime_mlx.qwen4; "
        "bad = [m for m in sys.modules if m == 'runtime_mlx.legacy' or m.startswith('runtime_mlx.legacy.')]; "
        "assert not bad, f'Unexpected legacy imports: {bad}'; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "OK"
    assert hasattr(Runtime, "load")


def test_mtp_cache_only_updates_and_streaming_rewind(synthetic_qwen4_dirs):
    target_dir, mtp_dir = synthetic_qwen4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode="bf16")
    try:
        mtp = Qwen4NativeMTPMLX(mtp_dir, model)
        full = mtp.make_cache(64)
        stream = mtp.make_cache(64)
        stream.start_streaming()
        cfg = mtp.config
        h = mx.random.normal((1, 32, cfg.hidden_size * cfg.hc_count), dtype=mx.bfloat16)
        x = model.embed.lookup_np(np.arange(1, 33)[None])
        positions = np.arange(32)[None] + np.arange(3)[:, None]

        def compare_at(pos):
            assert stream.seen == full.seen == pos
            assert stream.raw_history is None
            assert full.raw_history is not None
            for name in ("k_cache", "v_cache"):
                a, b = getattr(full, name)[0], getattr(stream, name)[0]
                assert mx.array_equal(a[:, :, :pos], b[:, :, :pos]).item()
            groups = pos // cfg.indexer_compress_ratio
            assert mx.array_equal(full.qsa_k_cmp[0][:, :groups], stream.qsa_k_cmp[0][:, :groups]).item()
            assert mx.array_equal(full.qsa_k_raw[0], stream.qsa_k_raw[0]).item()

        for lo, hi in [(0, 11), (11, 12), (12, 27)]:
            kwargs = {"position_ids_3d": positions[:, lo:hi]}
            mtp.step(x[:, lo:hi], h[:, lo:hi], full, logits=False, **kwargs)
            mtp.update_cache(x[:, lo:hi], h[:, lo:hi], stream, **kwargs)
            compare_at(hi)
            if hi == 12:
                stream.mark_anchor()
        # The draft crossed the end of the raw ring. A saved reference must still rewind exactly.
        full.truncate(12)
        stream.truncate(12)
        compare_at(12)
        with pytest.raises(ValueError, match="anchor"):
            stream.truncate(11)
        out = [mtp.step(x[:, 27:29], h[:, 27:29], cache) for cache in (full, stream)]
        compare_at(14)
        for a, b in zip(*out, strict=True):
            assert mx.array_equal(a, b).item()
        stream.restore_from_snapshot(full.snapshot_cpu())
        stream.truncate(11)
        assert stream.seen == 11
    finally:
        model.close()


def test_mtp_resident_and_streamed_embeddings_match(synthetic_qwen4_dirs, monkeypatch):
    target_dir, mtp_dir = synthetic_qwen4_dirs
    tokens = []
    for resident in ("0", "1"):
        monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", resident)
        model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
        try:
            assert (model.embed._gpu_dense is not None) == (resident == "1")
            mtp = Qwen4NativeMTPMLX(mtp_dir, model)
            blocks = stream_qwen4(
                model, list(range(1, 25)), drafter=mtp, max_tokens=17, draft_steps=3,
                temp=0.8, top_p=0.95, top_k=20, seed=31, eos_ids={-1},
            )
            tokens.append([token for block in blocks for token in block])
        finally:
            model.close()
    assert len(tokens[0]) == 17
    assert tokens[0] == tokens[1]


@pytest.mark.parametrize("resident", ["0", "1"])
def test_lookup_verification_replays_the_anchor_after_full_and_partial_matches(
    synthetic_qwen4_dirs, monkeypatch, resident,
):
    from runtime_mlx.common.prompt_lookup import PromptLookup

    monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", resident)
    model = Qwen4MLXModel(synthetic_qwen4_dirs[0], kv_mode="q4_0")
    try:
        draft = Qwen4NativeMTPMLX(synthetic_qwen4_dirs[1], model)
        prompt = list(range(1, 25))
        params = dict(max_tokens=33, temp=0.0, eos_ids={-1})
        greedy = [i for block in stream_qwen4(model, prompt, **params) for i in block]
        calls = []

        def propose(lookup, limit):
            # Control the candidates, including the rejected first token. The
            # target, prompt prefill, MTP replay and cache rewind are all real.
            pos = len(lookup._ids) - len(prompt)
            candidates = greedy[pos:pos + limit]
            calls.append((pos, limit))
            if len(calls) in (3, 4):
                j = 2 if len(calls) == 3 else 0
                candidates[j] = (candidates[j] + 1) % model.config.vocab_size
            return candidates if len(calls) <= 4 else []

        monkeypatch.setattr(PromptLookup, "propose", propose)
        stats = {}
        blocks = list(stream_qwen4(model, prompt, drafter=draft, stats_out=stats, **params))
        assert [i for block in blocks for i in block] == greedy
        assert calls[:4] == [(1, 3), (5, 7), (13, 7), (16, 3)]
        assert (stats["lookup_checks"], stats["lookup_matches"]) == (4, 12)

        def exact(lookup, limit):
            pos = len(lookup._ids) - len(prompt)
            calls.append((pos, limit))
            return greedy[pos:pos + limit]

        monkeypatch.setattr(PromptLookup, "propose", exact)
        for budget in (10, 11):
            calls.clear()
            blocks = stream_qwen4(model, prompt, drafter=draft, max_tokens=budget, eos_ids={-1})
            assert [i for block in blocks for i in block] == greedy[:budget]
            assert calls == [(1, 3), (5, 3), (9, budget - 9)]

        def unexpected(*args):
            pytest.fail("Non-default fixed draft lengths must bypass prompt lookup")

        monkeypatch.setattr(PromptLookup, "propose", unexpected)
        list(stream_qwen4(model, prompt, drafter=draft, max_tokens=6, eos_ids={-1}, draft_steps=2))

        # Sampled generation uses lossless PromptLookup and remains strictly seeded-reproducible.
        sampled_calls = []

        def sampled_propose(lookup, limit):
            pos = len(lookup._ids) - len(prompt)
            sampled_calls.append((pos, limit))
            return greedy[pos : pos + limit]

        monkeypatch.setattr(PromptLookup, "propose", sampled_propose)
        for s_opts in ({"temp": 0.8, "top_k": 20, "seed": 33}, {"temp": 0.8, "top_p": 0.95, "top_k": 0, "seed": 33}):
            sampled_calls.clear()
            st_s = {}
            out_a = [t for b in stream_qwen4(model, prompt, drafter=draft, max_tokens=10, eos_ids={-1}, stats_out=st_s, **s_opts) for t in b]
            out_b = [t for b in stream_qwen4(model, prompt, drafter=draft, max_tokens=10, eos_ids={-1}, **s_opts) for t in b]
            assert out_a == out_b
            assert len(out_a) == 10
            assert len(sampled_calls) > 0 and st_s["lookup_checks"] > 0

        # Explicit default learned depth (draft_steps == default_draft_steps) retains automatic prompt lookup.
        calls.clear()
        monkeypatch.setattr(PromptLookup, "propose", exact)
        blocks_def = list(stream_qwen4(model, prompt, drafter=draft, draft_steps=draft.default_draft_steps, max_tokens=10, eos_ids={-1}))
        assert [i for block in blocks_def for i in block] == greedy[:10]
        assert len(calls) > 0
    finally:
        model.close()


def test_ngram_read_ahead_restores_prefix_and_tail(synthetic_qwen4_dirs, monkeypatch):
    from runtime_mlx.qwen4 import model as model_module

    model = Qwen4MLXModel(synthetic_qwen4_dirs[0], kv_mode="bf16")
    try:
        def resume():
            cache = model.make_cache(max_seq=512)
            model.prefill([10, 11, 12], cache, output_head=False)
            prompt = [i % 250 for i in range(259)]
            prompt[127] = model.config.eos_token_id
            logits, hidden = model.prefill(prompt, cache, chunk=128)
            return logits, hidden, cache

        actual, h, cache = resume()
        batches = model_module._prefill_batches
        monkeypatch.setattr(
            model_module, "_prefill_batches",
            lambda ids, ranges, layers, cache, pool: batches(ids, ranges, layers, cache, None),
        )
        reference, h_ref, serial = resume()
        assert mx.array_equal(actual, reference).item()
        assert mx.array_equal(h, h_ref).item()
        assert cache.seen_tokens == serial.seen_tokens == 262
        assert cache.ple_ctx
        for layer in cache.ple_ctx:
            np.testing.assert_array_equal(cache.ple_ctx[layer], serial.ple_ctx[layer])
            assert mx.array_equal(cache.ple_conv[layer], serial.ple_conv[layer]).item()
    finally:
        model.close()


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0"])
@pytest.mark.parametrize("use_mtp", [False, True])
def test_qwen4_hot_and_post_gen_cache_multiturn_parity(
    synthetic_qwen4_dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    use_mtp: bool,
) -> None:
    target_dir, mtp_dir = synthetic_qwen4_dirs
    # Pin Q8 HC on this tiny synthetic H=128 model so bf16 prefill-vs-decode matmul order
    # does not flip a random-Gaussian argmax tie while testing hot prompt-cache rewinding.
    monkeypatch.setenv("LAMQ_QWEN4_REPACK_HC", "8")
    model = Qwen4MLXModel(target_dir, kv_mode=kv_mode)
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model) if use_mtp else None
        cache_dir = tmp_path / f"hot_{kv_mode}_{use_mtp}"
        pc = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir)

        def run_tokens(prompt, *, prompt_cache, max_tokens=8, eos_ids=None, stats_out=None):
            return [
                tok
                for block in stream_qwen4(
                    model,
                    prompt,
                    max_tokens=max_tokens,
                    temp=0.0,
                    eos_ids=eos_ids if eos_ids is not None else {-1},
                    drafter=drafter,
                    draft_steps=3 if use_mtp else 0,
                    prompt_cache=prompt_cache,
                    stats_out=stats_out,
                )
                for tok in block
            ]

        prompt1 = list(range(5, 25))  # 20 tokens (> indexer_budget=16)
        ref1 = run_tokens(prompt1, prompt_cache=None, max_tokens=8)
        # Force an EOS mid-generation to verify EOS rollback + MTP cache sync.
        mid_eos = ref1[4]
        ref1_eos = run_tokens(prompt1, prompt_cache=None, max_tokens=10, eos_ids={mid_eos})
        assert ref1_eos[-1] == mid_eos and len(ref1_eos) >= 2

        st1: dict = {}
        got1 = run_tokens(prompt1, prompt_cache=pc, max_tokens=10, eos_ids={mid_eos}, stats_out=st1)
        assert got1 == ref1_eos
        assert st1["prompt_cached_tokens"] == 0

        # Turn 2 extends prompt1 + generated assistant tokens + new user tokens:
        # must hit live hot cache with ZERO disk restores and reuse all generated tokens except final EOS.
        disk_restores = [0]
        orig_match_into = pc.match_into_caches

        def counted_match_into(*args, **kwargs):
            disk_restores[0] += 1
            return orig_match_into(*args, **kwargs)

        monkeypatch.setattr(pc, "match_into_caches", counted_match_into)

        prompt2 = prompt1 + got1 + [60, 61, 62]
        ref2 = run_tokens(prompt2, prompt_cache=None, max_tokens=8)
        st2: dict = {}
        got2 = run_tokens(prompt2, prompt_cache=pc, max_tokens=8, stats_out=st2)
        assert got2 == ref2
        assert st2["prompt_cached_tokens"] == len(prompt1) + len(got1) - 1
        assert disk_restores[0] == 0

        # Exact-prompt retry ("Regenerate") must rewind via pre-gen rollback checkpoint with 0 disk restores.
        st_retry: dict = {}
        got_retry = run_tokens(prompt2, prompt_cache=pc, max_tokens=8, stats_out=st_retry)
        assert got_retry == ref2
        assert st_retry["prompt_cached_tokens"] == len(prompt2) - 1
        assert disk_restores[0] == 0

        # Branching right after prompt2 (diverging from generated assistant token) also rewinds in-place.
        alt_tok = (got2[0] + 7) % 250 + 1
        prompt_branch = prompt2 + [alt_tok, 77]
        ref_branch = run_tokens(prompt_branch, prompt_cache=None, max_tokens=6)
        st_branch: dict = {}
        got_branch = run_tokens(prompt_branch, prompt_cache=pc, max_tokens=6, stats_out=st_branch)
        assert got_branch == ref_branch
        assert st_branch["prompt_cached_tokens"] == len(prompt2) - 1
        assert disk_restores[0] == 0

        # Simulated restart: fresh cache instance restores post-gen disk snapshot via batched streaming restore.
        pc_reload = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir)
        prompt3 = prompt2 + got2 + [80, 81, 82]
        ref3 = run_tokens(prompt3, prompt_cache=None, max_tokens=6)
        st3: dict = {}
        got3 = run_tokens(prompt3, prompt_cache=pc_reload, max_tokens=6, stats_out=st3)
        assert got3 == ref3
        assert st3["prompt_cached_tokens"] == len(prompt2) + len(got2) - 1
    finally:
        model.close()


def test_qwen4_deferred_disk_save_and_abort_parity(
    synthetic_qwen4_dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    target_dir, mtp_dir = synthetic_qwen4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        cache_dir = tmp_path / "deferred_pc"
        pc = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir, defer_disk_save=True)

        prompt1 = list(range(10, 30))
        gen = stream_qwen4(
            model, prompt1, max_tokens=12, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3, prompt_cache=pc,
        )
        # Consume only 2 chunks and close early (simulating client disconnect / abort).
        emitted: list[int] = []
        for idx, blk in enumerate(gen):
            emitted.extend(blk)
            if idx == 1:
                break
        gen.close()

        # Deferred mode: nothing written to disk yet before flush_pending_disk().
        assert list(cache_dir.glob("*.safetensors")) == []
        assert pc.flush_pending_disk() is True
        assert len(list(cache_dir.glob("*.safetensors"))) == 1
        assert pc.flush_pending_disk() is False

        # Next turn continuing from the aborted prefix matches exact tokens and parity.
        prompt2 = prompt1 + emitted + [90, 91]
        ref2 = [
            tok
            for blk in stream_qwen4(
                model, prompt2, max_tokens=6, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3,
            )
            for tok in blk
        ]
        st2: dict = {}
        got2 = [
            tok
            for blk in stream_qwen4(
                model, prompt2, max_tokens=6, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3,
                prompt_cache=pc, stats_out=st2,
            )
            for tok in blk
        ]
        assert got2 == ref2
        assert st2["prompt_cached_tokens"] == len(prompt1) + len(emitted) - 1

        # Session switch (hot miss) automatically persists pending deferred cache before releasing RAM.
        other_prompt = list(range(100, 120))
        st_other: dict = {}
        list(stream_qwen4(
            model, other_prompt, max_tokens=4, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3,
            prompt_cache=pc, stats_out=st_other,
        ))
        assert st_other["prompt_cached_tokens"] == 0
        # Cancel pending save for other_prompt; prompt2's snapshot must already be on disk from the hot miss.
        pc.cancel_pending_disk()
        assert pc.flush_pending_disk() is False
        pc_disk = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir)
        assert pc_disk._best_disk_prefix(prompt2 + got2 + [95], pc_disk._disk_index[next(iter(pc_disk._disk_index))]["disk_key"]) is not None

        # Short Turn-1 prompt (< min_tokens) that grows past min_tokens during generation must still cache for Turn 2.
        pc_short = Qwen4PromptCache(max_entries=0, min_tokens=16, cache_dir=tmp_path / "short_t1")
        short_p1 = [1, 2, 3, 4, 5, 6]  # 6 < 16
        gen_s1 = [
            tok
            for blk in stream_qwen4(
                model, short_p1, max_tokens=14, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3, prompt_cache=pc_short,
            )
            for tok in blk
        ]
        # 6 + 13 = 19 >= 16 -> cached for Turn 2!
        short_p2 = short_p1 + gen_s1 + [99, 100]
        ref_s2 = [
            tok
            for blk in stream_qwen4(model, short_p2, max_tokens=6, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3)
            for tok in blk
        ]
        st_s2: dict = {}
        got_s2 = [
            tok
            for blk in stream_qwen4(
                model, short_p2, max_tokens=6, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3,
                prompt_cache=pc_short, stats_out=st_s2,
            )
            for tok in blk
        ]
        assert got_s2 == ref_s2
        assert st_s2["prompt_cached_tokens"] == len(short_p1) + len(gen_s1) - 1
    finally:
        model.close()


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0"])
@pytest.mark.parametrize("use_mtp", [False, True])
def test_qwen4_multi_checkpoint_late_divergence_rollback_parity(
    synthetic_qwen4_dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kv_mode: str,
    use_mtp: bool,
) -> None:
    target_dir, mtp_dir = synthetic_qwen4_dirs
    # Pin Q8 HC on this tiny synthetic H=128 model so bf16 prefill-vs-decode matmul order
    # does not flip a random-Gaussian argmax tie while testing hot prompt-cache rewinding.
    monkeypatch.setenv("LAMQ_QWEN4_REPACK_HC", "8")
    model = Qwen4MLXModel(target_dir, kv_mode=kv_mode)
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model) if use_mtp else None
        cache_dir = tmp_path / f"ckpt_{kv_mode}_{use_mtp}"
        pc = Qwen4PromptCache(
            max_entries=0,
            min_tokens=8,
            cache_dir=cache_dir,
            checkpoint_interval=6,
            max_checkpoints=4,
        )

        def run_tokens(prompt, *, prompt_cache, max_tokens=10, stats_out=None):
            return [
                tok
                for blk in stream_qwen4(
                    model,
                    prompt,
                    max_tokens=max_tokens,
                    temp=0.0,
                    eos_ids={-1},
                    drafter=drafter,
                    draft_steps=3 if use_mtp else 0,
                    prompt_cache=prompt_cache,
                    stats_out=stats_out,
                )
                for tok in blk
            ]

        prompt1 = list(range(5, 25))  # 20 tokens
        gen1 = run_tokens(prompt1, prompt_cache=pc, max_tokens=22)
        assert len(gen1) == 22
        assert pc._hot is not None
        assert len(pc._hot["checkpoints"]) >= 2
        if use_mtp:
            # Native MTP starts streaming before bulk prefill, never allocating raw_history.
            assert pc._hot["d_kv"].raw_history is None

        disk_restores = [0]
        orig_match_into = pc.match_into_caches

        def counted_match_into(*args, **kwargs):
            disk_restores[0] += 1
            return orig_match_into(*args, **kwargs)

        monkeypatch.setattr(pc, "match_into_caches", counted_match_into)

        # Simulate a 2-token BPE split near the end of the assistant turn (divergence at -3).
        div_idx = len(prompt1) + len(gen1) - 3
        alt1 = (gen1[-3] + 11) % 240 + 1
        alt2 = (gen1[-2] + 17) % 240 + 1
        prompt_late_div = prompt1 + gen1[:-3] + [alt1, alt2, 91, 92]

        ref_late = run_tokens(prompt_late_div, prompt_cache=None, max_tokens=8)
        st_late: dict = {}
        got_late = run_tokens(prompt_late_div, prompt_cache=pc, max_tokens=8, stats_out=st_late)
        assert got_late == ref_late
        assert disk_restores[0] == 0
        # Must restore a mid-generation checkpoint strictly past pre-gen rollback and <= divergence point.
        assert len(prompt1) <= st_late["prompt_cached_tokens"] <= div_idx

        # Earlier divergence (first generated token) still falls back to exact earlier checkpoint / pre-gen.
        early_alt = (got_late[0] + 5) % 240 + 1
        prompt_early_div = prompt_late_div + [early_alt, 93]
        ref_early = run_tokens(prompt_early_div, prompt_cache=None, max_tokens=6)
        st_early: dict = {}
        got_early = run_tokens(prompt_early_div, prompt_cache=pc, max_tokens=6, stats_out=st_early)
        assert got_early == ref_early
        assert st_early["prompt_cached_tokens"] == len(prompt_late_div) - 1
        assert disk_restores[0] == 0
    finally:
        model.close()


def test_qwen4_async_disk_io_stats_finally_fingerprint_and_prefill_cancel(
    synthetic_qwen4_dirs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from runtime_mlx.common.capacity import CapacityController, InferenceCancelled
    from runtime_mlx.qwen4.prompt_cache import _qwen4_disk_fingerprint

    target_dir, mtp_dir = synthetic_qwen4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        # 1. Early close still publishes decode statistics via `finally`.
        st_early: dict = {}
        gen = stream_qwen4(
            model, list(range(5, 25)), max_tokens=16, temp=0.0, eos_ids={-1},
            drafter=drafter, draft_steps=3, stats_out=st_early,
        )
        first = next(gen)
        second = next(gen)
        gen.close()
        assert len(first) == 1 and len(second) >= 1
        assert "tokens_per_check" in st_early and st_early["decode_tokens"] >= 1
        assert st_early["rounds_s"] >= 0.0

        # 2. Fingerprint caching avoids re-reading manifest/config and reacts to repack/PLE identity.
        fp1 = _qwen4_disk_fingerprint(model, drafter)
        orig_read_bytes = Path.read_bytes
        reads = [0]

        def counted_read_bytes(self_p: Path):
            reads[0] += 1
            return orig_read_bytes(self_p)

        monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)
        fp2 = _qwen4_disk_fingerprint(model, drafter)
        assert fp1 == fp2 and reads[0] == 0
        monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)

        orig_repack = model._repack_config
        model._repack_config = (6, 8, 0)
        fp_repack = _qwen4_disk_fingerprint(model, drafter)
        assert fp_repack != fp1
        model._repack_config = orig_repack

        if model.ple_reader is not None:
            orig_ple_id = model.ple_reader.cache_identity
            model.ple_reader.cache_identity = ("alt", [(1, 2, 3)])
            assert _qwen4_disk_fingerprint(model, drafter) != fp1
            model.ple_reader.cache_identity = orig_ple_id

        # 3. Async background disk persistence + abort_check + no RAM duplication when live hot slot exists.
        cache_dir = tmp_path / "async_pc"
        pc = Qwen4PromptCache(max_entries=1, min_tokens=8, cache_dir=cache_dir, defer_disk_save=True)
        try:
            p1 = list(range(10, 30))
            out1 = [t for blk in stream_qwen4(model, p1, max_tokens=8, eos_ids={-1}, drafter=drafter, prompt_cache=pc) for t in blk]
            # Abort check true -> defers cleanly without writing yet.
            assert pc.flush_pending_disk(wait=False, abort_check=lambda: True) is False
            assert list(cache_dir.glob("*.safetensors")) == []
            # Background write offloads to CPU I/O thread without duplicating live hot into `_entries`.
            assert pc.flush_pending_disk(wait=False) is True
            assert len(pc) == 0
            assert pc.wait_disk_io(timeout=5.0) is True
            assert len(list(cache_dir.glob("*.safetensors"))) == 1

            # Reload from fresh instance matches exact parity.
            pc_reload = Qwen4PromptCache(max_entries=0, min_tokens=8, cache_dir=cache_dir)
            p2 = p1 + out1 + [88, 89]
            ref2 = [t for blk in stream_qwen4(model, p2, max_tokens=6, eos_ids={-1}, drafter=drafter) for t in blk]
            st2: dict = {}
            got2 = [t for blk in stream_qwen4(model, p2, max_tokens=6, eos_ids={-1}, drafter=drafter, prompt_cache=pc_reload, stats_out=st2) for t in blk]
            assert got2 == ref2
            assert st2["prompt_cached_tokens"] == len(p1) + len(out1) - 1
        finally:
            pc.close()

        # 4. Cancellation between prefill chunks works independently of 100% capacity pacing.
        calls = [0]
        orig_call = Qwen4MLXModel.__call__

        def counted_call(self_m, *args, **kwargs):
            calls[0] += 1
            return orig_call(self_m, *args, **kwargs)

        monkeypatch.setattr(Qwen4MLXModel, "__call__", counted_call)
        ctrl = CapacityController(100)
        cache = model.make_cache(max_seq=64)
        with ctrl.scope(cancel_check=lambda: calls[0] >= 2):
            with pytest.raises(InferenceCancelled):
                model.prefill(list(range(1, 25)), cache, chunk=4)
        assert calls[0] == 2
    finally:
        model.close()


def test_incremental_lookup_adaptive_depth_and_subset_sampling_e2e(
    synthetic_qwen4_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify §2.6A/C (incremental PromptLookup + adaptive depth) and §3.10 (top_k=0 draft-subset sampling)."""
    from runtime_mlx.common.prompt_lookup import PromptLookup

    target_dir, mtp_dir = synthetic_qwen4_dirs
    monkeypatch.setenv("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "2")
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        assert model.lm_head.can_draft_vocab is True

        # 1. Incremental PromptLookup retained across hot-cache turns and checkpoint rollback (§2.6C).
        pc = Qwen4PromptCache(max_entries=1, min_tokens=8, checkpoint_interval=4, max_checkpoints=4)
        init_calls = [0]
        pushed_lens: list[int] = []
        orig_init = PromptLookup.__init__
        orig_push = PromptLookup.push

        def tracked_init(self_l, prompt, budget):
            init_calls[0] += 1
            return orig_init(self_l, prompt, budget)

        def tracked_push(self_l, tokens):
            pushed_lens.append(len(tokens))
            return orig_push(self_l, tokens)

        monkeypatch.setattr(PromptLookup, "__init__", tracked_init)
        monkeypatch.setattr(PromptLookup, "push", tracked_push)

        p1 = list(range(10, 40))
        out1 = [t for blk in stream_qwen4(model, p1, max_tokens=10, eos_ids={-1}, drafter=drafter, prompt_cache=pc) for t in blk]
        assert init_calls[0] == 1

        # Turn 2 extends Turn 1: reuses hot PromptLookup without calling __init__, only pushing the new suffix.
        pushed_lens.clear()
        p2 = p1 + out1 + [70, 71, 72]
        ref2 = [t for blk in stream_qwen4(model, p2, max_tokens=8, eos_ids={-1}) for t in blk]
        st2: dict = {}
        out2 = [t for blk in stream_qwen4(model, p2, max_tokens=8, eos_ids={-1}, drafter=drafter, prompt_cache=pc, stats_out=st2) for t in blk]
        assert out2 == ref2
        assert init_calls[0] == 1  # zero full rebuild on hot hit
        assert max(pushed_lens) <= 6  # only the 4-token suffix + decode blocks, never the 40-token prefix

        # Turn 3 diverges near the end -> checkpoint rollback still reuses hot PromptLookup incrementally.
        pushed_lens.clear()
        p3 = p2 + out2[:-2] + [(out2[-2] + 5) % 250 + 1, 91]
        ref3 = [t for blk in stream_qwen4(model, p3, max_tokens=6, eos_ids={-1}) for t in blk]
        out3 = [t for blk in stream_qwen4(model, p3, max_tokens=6, eos_ids={-1}, drafter=drafter, prompt_cache=pc) for t in blk]
        assert out3 == ref3
        assert init_calls[0] == 1

        # 2. Adaptive depth in auto mode preserves exact greedy parity (§2.6A).
        plain = [t for blk in stream_qwen4(model, p1, max_tokens=20, eos_ids={-1}) for t in blk]
        st_auto: dict = {}
        auto = [t for blk in stream_qwen4(model, p1, max_tokens=20, eos_ids={-1}, drafter=drafter, stats_out=st_auto) for t in blk]
        assert auto == plain
        assert 1 <= st_auto["draft_steps"] <= 4

        # 3. top_k == 0 sampled generation uses draft_logits subset proposal + exact rejection (§3.10).
        draft_head_calls = [0]
        orig_draft_logits = model.lm_head.draft_logits

        def counted_draft_logits(x):
            draft_head_calls[0] += 1
            return orig_draft_logits(x)

        monkeypatch.setattr(model.lm_head, "draft_logits", counted_draft_logits)
        s_a = [
            t
            for blk in stream_qwen4(
                model, p1, max_tokens=10, temp=0.8, top_p=0.95, top_k=0, seed=123, eos_ids={-1},
                drafter=drafter, draft_steps=3,
            )
            for t in blk
        ]
        assert draft_head_calls[0] > 0
        s_b = [
            t
            for blk in stream_qwen4(
                model, p1, max_tokens=10, temp=0.8, top_p=0.95, top_k=0, seed=123, eos_ids={-1},
                drafter=drafter, draft_steps=3,
            )
            for t in blk
        ]
        assert s_a == s_b
        assert len(s_a) == 10
        assert all(0 <= t < model.config.vocab_size for t in s_a)
    finally:
        model.close()


def test_draft_vocab_gpu_embed_cache_whole_ram_only_and_exact(
    synthetic_qwen4_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whole-RAM packs cache draft-vocab embeddings on GPU; split packs and opt-out stay at zero GPU bytes."""
    target_dir, mtp_dir = synthetic_qwen4_dirs
    monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", "0")
    monkeypatch.setenv("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "2")

    model = Qwen4MLXModel(target_dir, kv_mode="bf16")
    try:
        assert model.embed._gpu_dense is None
        assert model.lm_head.can_draft_vocab is True
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        cache = model.get_draft_embed_cache()
        assert cache is not None
        tbl, id_map = cache
        ids_np = model.lm_head.draft_vocab_ids_np
        assert ids_np is not None
        assert tbl.shape == (int(ids_np.size), model.config.hidden_size)
        ref = model.embed.lookup_np(ids_np.reshape(1, -1))[0]
        assert mx.array_equal(tbl, ref).item()
        assert len(id_map) == int(ids_np.size)

        prompt = list(range(3, 27))
        with_cache = [t for ch in stream_qwen4(model, prompt, max_tokens=10, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3) for t in ch]
        # Disabling via env must return None and produce bit-exact identical tokens
        monkeypatch.setenv("LAMQ_QWEN4_DRAFT_GPU_EMBED", "0")
        model._draft_embed_cache = None
        model._draft_embed_checked = False
        assert model.get_draft_embed_cache() is None
        without_cache = [t for ch in stream_qwen4(model, prompt, max_tokens=10, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3) for t in ch]
        assert with_cache == without_cache

        # Split models must never allocate the GPU draft-vocab table
        monkeypatch.delenv("LAMQ_QWEN4_DRAFT_GPU_EMBED", raising=False)
        model.is_split = True
        model._draft_embed_cache = None
        model._draft_embed_checked = False
        assert model.get_draft_embed_cache() is None
    finally:
        model.close()


def test_lookup_streak_ramp_short_gate_and_confidence_mtp_e2e(
    synthetic_qwen4_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify K=3->7->11->15 copy-streak ramp, MTP-1-gated short lookup, and 2-stage confidence MTP."""
    from runtime_mlx.common.prompt_lookup import PromptLookup
    from runtime_mlx.common.speculative import DraftConfidencePolicy
    from runtime_mlx.qwen4 import generate as gen_mod

    target_dir, mtp_dir = synthetic_qwen4_dirs
    monkeypatch.setenv("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "2")
    monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", "1")
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        prompt = list(range(3, 27))
        plain64 = [t for blk in stream_qwen4(model, prompt, max_tokens=64, temp=0.0, eos_ids={-1}) for t in blk]
        assert len(plain64) == 64

        # 1. Copy-streak ramp: K=3 -> 7 -> 7 -> 11 -> 15 with partial mismatch rollback at K=15.
        ramp_calls: list[int] = []

        def ramp_propose(self_lk, limit):
            pos = len(self_lk._ids) - len(prompt)
            ramp_calls.append(limit)
            cand = list(plain64[pos : pos + limit])
            # Inject a mismatch mid-block on the first K=15 call to test T=16 rollback exactness.
            if limit == 15 and ramp_calls.count(15) == 1 and len(cand) > 5:
                cand[5] = (cand[5] + 1) % model.config.vocab_size
            return cand

        with monkeypatch.context() as mp:
            mp.setattr(PromptLookup, "propose", ramp_propose)
            st_ramp: dict[str, Any] = {}
            out_ramp = [
                t
                for blk in stream_qwen4(model, prompt, max_tokens=64, temp=0.0, eos_ids={-1}, drafter=drafter, stats_out=st_ramp)
                for t in blk
            ]
        assert out_ramp == plain64
        assert ramp_calls[:6] == [3, 7, 7, 11, 15, 3]
        assert st_ramp["lookup_checks"] >= 6

        # 2. MTP-1-gated short lookup (accept path + reject path + multi-turn cache d_kv alignment).
        pc = Qwen4PromptCache(max_entries=1, min_tokens=8)
        with monkeypatch.context() as mp:
            mp.setattr(PromptLookup, "propose", lambda self_lk, limit: [])
            short_hits = [0]

            def fake_propose_short(self_lk, limit):
                pos = len(self_lk._ids) - len(prompt)
                short_hits[0] += 1
                self_lk._pending_short_end = max(5, pos)
                self_lk._pending_short_len = 8 if short_hits[0] == 1 else 6
                return list(plain64[pos : pos + limit])

            mp.setattr(PromptLookup, "propose_short", fake_propose_short)
            # First call passes MTP-1 gate, second rejects to exercise both paths cleanly.
            gate_calls = [0]

            def fake_gate(*args, **kwargs):
                gate_calls[0] += 1
                return mx.array(gate_calls[0] == 1)

            mp.setattr(gen_mod, "_short_match_gate", fake_gate)
            st_short: dict[str, Any] = {}
            out_short = [
                t
                for blk in stream_qwen4(
                    model, prompt, max_tokens=20, temp=0.0, eos_ids={-1}, drafter=drafter, prompt_cache=pc, stats_out=st_short,
                )
                for t in blk
            ]
        assert out_short == plain64[:20]
        assert st_short["short_lookup_checks"] >= 1
        # Verify Turn 2 hot-cache continuation matches normal cached Turn 2 and d_kv stayed 100% aligned.
        assert pc._hot is not None
        assert pc._hot["d_kv"].seen == pc._hot["cache"].seen_tokens - 1
        pc_norm = Qwen4PromptCache(max_entries=1, min_tokens=8)
        out_norm = [
            t
            for blk in stream_qwen4(
                model, prompt, max_tokens=20, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3, prompt_cache=pc_norm,
            )
            for t in blk
        ]
        assert out_norm == out_short
        prompt2 = prompt + out_short + [71, 72]
        ref2 = [t for blk in stream_qwen4(model, prompt2, max_tokens=8, temp=0.0, eos_ids={-1}, drafter=drafter, draft_steps=3, prompt_cache=pc_norm) for t in blk]
        st2: dict[str, Any] = {}
        got2 = [t for blk in stream_qwen4(model, prompt2, max_tokens=8, temp=0.0, eos_ids={-1}, drafter=drafter, prompt_cache=pc, stats_out=st2) for t in blk]
        assert got2 == ref2
        assert st2["prompt_cached_tokens"] == len(prompt) + len(out_short) - 1

        # 3. 2-Stage confidence-gated adaptive MTP (chained extension on short ctx AND early exit + extension on per-step sync).
        with monkeypatch.context() as mp:
            # Force chained Stage-2 extension on short ctx (gpu_embed=True, zero per-step sync).
            mp.setattr(
                gen_mod,
                "DraftConfidencePolicy",
                lambda **kw: DraftConfidencePolicy(
                    base_steps=3, max_steps=6, extend_cum_threshold=0.0, extend_high_threshold=0.0,
                ),
            )
            st_ext: dict[str, Any] = {}
            out_ext = [
                t
                for blk in stream_qwen4(model, prompt, max_tokens=24, temp=0.0, eos_ids={-1}, drafter=drafter, stats_out=st_ext)
                for t in blk
            ]
            assert out_ext == plain64[:24]
            assert st_ext["mtp_extended_blocks"] > 0

        # Force per-step sync path (host-backed embeddings) with high early-exit threshold -> triggers early exits.
        with monkeypatch.context() as mp:
            mp.setenv("LAMQ_QWEN4_GPU_EMBED", "0")
            mp.setenv("LAMQ_QWEN4_DRAFT_GPU_EMBED", "0")
            model_host = Qwen4MLXModel(target_dir, kv_mode="q8_0")
            try:
                drafter_host = load_qwen4_drafter_mlx(mtp_dir, model_host)
                mp.setattr(
                    gen_mod,
                    "DraftConfidencePolicy",
                    lambda **kw: DraftConfidencePolicy(
                        base_steps=3, max_steps=6, early_exit_step_threshold=0.999999, early_exit_cum_threshold=0.999999,
                    ),
                )
                st_early: dict[str, Any] = {}
                out_early = [
                    t
                    for blk in stream_qwen4(model_host, prompt, max_tokens=16, temp=0.0, eos_ids={-1}, drafter=drafter_host, stats_out=st_early)
                    for t in blk
                ]
                assert out_early == plain64[:16]
                assert st_early["mtp_early_exits"] > 0

                # Sampled per-step sync early-exit remains strictly seeded-reproducible.
                s1 = [
                    t
                    for blk in stream_qwen4(
                        model_host, prompt, max_tokens=12, temp=0.8, top_p=0.95, top_k=20, seed=77, eos_ids={-1}, drafter=drafter_host,
                    )
                    for t in blk
                ]
                s2 = [
                    t
                    for blk in stream_qwen4(
                        model_host, prompt, max_tokens=12, temp=0.8, top_p=0.95, top_k=20, seed=77, eos_ids={-1}, drafter=drafter_host,
                    )
                    for t in blk
                ]
                assert s1 == s2 and len(s1) == 12
            finally:
                model_host.close()
    finally:
        model.close()
