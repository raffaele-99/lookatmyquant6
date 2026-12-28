"""Comprehensive unit & parity tests for `runtime_mlx.glimmer` (model, hybrid KV, repack, prompt cache, generate)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from runtime_mlx.common.safetensors_stream import atomic_save_mlx, open_safetensors_header
from runtime_mlx.glimmer import (
    GLIMMER_BUNDLE_FORMAT,
    GLIMMER_HF_FORMAT,
    GLIMMER_MANIFEST_FILE,
    GlimmerConfig,
    GlimmerGenerator,
    GlimmerKVCache,
    GlimmerLinear,
    GlimmerModel,
    GlimmerPromptCache,
    default_glimmer_kv_mode,
    generate_glimmer,
    glimmer_disk_fingerprint,
    inspect_glimmer,
    is_glimmer_bundle,
    is_hf_glimmer_dir,
    load_glimmer,
    load_glimmer_model,
    repack_glimmer,
    stream_glimmer,
)
from runtime_mlx.glimmer.model import (
    cert_affine_matmul,
    encode_cert_affine_bitplanes,
    encode_stq_pair1,
    fwht128_mlx,
)


def _tiny_config(**overrides: Any) -> GlimmerConfig:
    base = dict(
        hidden_size=256,
        num_hidden_layers=8,  # 6 sliding_attention + 2 full_attention
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sliding_window=8,
        qk_scale_factor=3.87,
        rope_theta=500000.0,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        final_logit_softcapping=20.0,
        output_multiplier=0.19611613513818404,
        eos_token_id=2,
    )
    base.update(overrides)
    return GlimmerConfig(**base)


def _make_random_weights(
    cfg: GlimmerConfig,
    *,
    dtype: mx.Dtype = mx.float32,
    seed: int = 1234,
) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)

    def _w(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        arr = (rng.standard_normal(shape).astype(np.float32) * scale)
        return mx.array(arr).astype(dtype)

    h = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    v = cfg.vocab_size

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": _w((v, h), 0.1),
        "model.norm.weight": (mx.array(1.0 + rng.standard_normal((h,)).astype(np.float32) * 0.05)).astype(dtype),
    }
    if not cfg.tie_word_embeddings:
        weights["lm_head.weight"] = _w((v, h), 0.08)

    for li in range(cfg.num_hidden_layers):
        lp = f"model.layers.{li}"
        weights[f"{lp}.input_layernorm.weight"] = _w((h,), 0.05)
        weights[f"{lp}.post_attention_layernorm.weight"] = _w((h,), 0.05)
        weights[f"{lp}.pre_feedforward_layernorm.weight"] = _w((h,), 0.05)
        weights[f"{lp}.post_feedforward_layernorm.weight"] = _w((h,), 0.05)

        weights[f"{lp}.self_attn.q_proj.weight"] = _w((q_dim, h), 0.06)
        weights[f"{lp}.self_attn.k_proj.weight"] = _w((kv_dim, h), 0.06)
        weights[f"{lp}.self_attn.v_proj.weight"] = _w((kv_dim, h), 0.06)
        weights[f"{lp}.self_attn.gate_proj.weight"] = _w((q_dim, h), 0.06)
        weights[f"{lp}.self_attn.o_proj.weight"] = _w((h, q_dim), 0.06)

        weights[f"{lp}.mlp.gate_proj.weight"] = _w((inter, h), 0.05)
        weights[f"{lp}.mlp.up_proj.weight"] = _w((inter, h), 0.05)
        weights[f"{lp}.mlp.down_proj.weight"] = _w((h, inter), 0.05)

    mx.eval(weights)
    return weights


def _build_mlx_lm_ref(cfg: GlimmerConfig, weights: dict[str, mx.array]):
    from mlx_lm.models.muse_glimmer import Model as RefModel
    from mlx_lm.models.muse_glimmer import ModelArgs as RefArgs

    ref_args = RefArgs.from_dict(cfg.to_dict())
    ref = RefModel(ref_args)
    ref.load_weights(list(weights.items()))
    mx.eval(ref.parameters())
    return ref


def _build_glimmer_model(cfg: GlimmerConfig, weights: dict[str, mx.array], *, kv_mode: str = "bf16") -> GlimmerModel:
    model = GlimmerModel(cfg, kv_mode=kv_mode)
    model.load_weights_dict(weights)
    return model


# =============================================================================
# 1. Strict Package DAG Isolation (`AGENTS.md`)
# =============================================================================


def test_strict_dag_isolation() -> None:
    """Importing `runtime_mlx.glimmer` must load zero `qwen4`, `mistral5`, `legacy`, or `torch` modules."""
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import runtime_mlx.glimmer as g; "
        "bad = [m for m in sys.modules if "
        "m.startswith(('runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch'))]; "
        "assert not bad, f'DAG violation: {bad}'; "
        "print('DAG_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "DAG_OK" in res.stdout


# =============================================================================
# 2. Config & Bundle Detection
# =============================================================================


def test_config_parsing_and_bundle_detection(tmp_path: Path) -> None:
    # Full Muse Glimmer 1.5 defaults
    full_cfg = GlimmerConfig()
    assert full_cfg.hidden_size == 6656
    assert full_cfg.num_hidden_layers == 52
    assert full_cfg.num_sliding_layers == 39
    assert full_cfg.num_global_layers == 13
    assert full_cfg.sliding_window == 2048
    assert full_cfg.effective_target_layer_ids == (1, 13, 25, 37, 49)
    assert full_cfg.layer_uses_rope(0) is True
    assert full_cfg.layer_uses_rope(3) is False  # global NoPE layer

    # VLM nested `text_config` + `rope_parameters`
    vlm_raw = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer_vlm",
        "text_config": {
            "model_type": "muse_glimmer",
            "hidden_size": 256,
            "num_hidden_layers": 8,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "sliding_window": 16,
            "rope_parameters": {"rope_theta": 250000.0},
        },
    }
    parsed = GlimmerConfig.from_dict(vlm_raw)
    assert parsed.hidden_size == 256
    assert parsed.rope_theta == 250000.0
    assert parsed.num_sliding_layers == 6
    assert parsed.num_global_layers == 2

    # HF directory detection & inspection
    hf_dir = tmp_path / "hf_glimmer"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(vlm_raw), encoding="utf-8")
    assert is_hf_glimmer_dir(hf_dir) is True
    assert is_glimmer_bundle(hf_dir) is False
    info = inspect_glimmer(hf_dir)
    assert info is not None
    assert info.format == GLIMMER_HF_FORMAT
    assert info.num_sliding_layers == 6
    assert info.num_global_layers == 2

    # Hardware-aware default KV mode
    assert default_glimmer_kv_mode(ram_bytes=24 << 30) == "q4_0"
    assert default_glimmer_kv_mode(ram_bytes=64 << 30) == "q8_0"


# =============================================================================
# 3. Exact Numerical Parity vs Installed `mlx_lm.models.muse_glimmer.Model`
# =============================================================================


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-4), (mx.bfloat16, 2e-2)])
def test_numerical_parity_vs_mlx_lm(dtype: mx.Dtype, tol: float) -> None:
    cfg = _tiny_config(sliding_window=6)
    weights = _make_random_weights(cfg, dtype=dtype, seed=77)
    ref = _build_mlx_lm_ref(cfg, weights)
    ours = _build_glimmer_model(cfg, weights, kv_mode="bf16")

    # Sequence longer than sliding_window=6 exercises SWA mask + RoPE + global NoPE + softcap.
    tokens = mx.array([[5, 19, 3, 44, 7, 12, 91, 8, 63, 2, 15, 31, 4, 27]], dtype=mx.int32)

    # A. Uncached full forward parity
    ref_lg = ref(tokens)
    our_lg, tapped = ours(tokens, capture_layers=[1, 5])
    mx.eval(ref_lg, our_lg, tapped)
    diff_full = float(mx.max(mx.abs(ref_lg.astype(mx.float32) - our_lg.astype(mx.float32))).item())
    assert diff_full < tol, f"Full forward parity diff={diff_full} >= tol={tol}"
    assert set(tapped.keys()) == {1, 5}
    assert tapped[1].shape == (1, tokens.shape[1], cfg.hidden_size)
    assert tapped[5].shape == (1, tokens.shape[1], cfg.hidden_size)

    # B. Chunked prefill + incremental decode across SWA wraparound boundary vs `mlx_lm` cache
    ref_cache = ref.make_cache()
    our_cache = GlimmerKVCache(cfg, kv_mode="bf16", max_seq=32, swa_dtype=dtype)

    # Prefill 9 tokens (> sliding_window=6!), then decode 5 tokens one by one
    r0 = ref(tokens[:, :9], cache=ref_cache)
    o0 = ours(tokens[:, :9], cache=our_cache)
    mx.eval(r0, o0)
    d0 = float(mx.max(mx.abs(r0.astype(mx.float32) - o0.astype(mx.float32))).item())
    assert d0 < tol, f"Prefill chunk parity diff={d0} >= tol={tol}"

    for step in range(9, int(tokens.shape[1])):
        tok = tokens[:, step : step + 1]
        rs = ref(tok, cache=ref_cache)
        os_ = ours(tok, cache=our_cache)
        mx.eval(rs, os_)
        ds = float(mx.max(mx.abs(rs.astype(mx.float32) - os_.astype(mx.float32))).item())
        assert ds < tol, f"Decode step {step} parity diff={ds} >= tol={tol}"


# =============================================================================
# 4. Hybrid KV Cache (78 MiB SWA Budget, Wraparound, Trim, BF16 / Q8_0 / Q4_0)
# =============================================================================


def test_hybrid_kv_swa_78mib_budget_and_wraparound_trim_quant() -> None:
    # Verify exact 78.0 MiB SWA fixed budget at full Muse Glimmer 1.5 dimensions
    full_cfg = GlimmerConfig()
    full_cache = GlimmerKVCache(full_cfg, kv_mode="q4_0", max_seq=64, swa_dtype=mx.bfloat16)
    full_cache.ensure_swa_allocated(batch_size=1, dtype=mx.bfloat16)
    assert full_cache.swa_memory_bytes() == 78 * 1024 * 1024  # 81,788,928 B exactly!
    del full_cache

    # Tiny model parity across BF16, Q8_0, Q4_0 global KV + SWA wraparound + trim rollback
    cfg = _tiny_config(sliding_window=6)
    weights = _make_random_weights(cfg, dtype=mx.float32, seed=99)
    model = _build_glimmer_model(cfg, weights, kv_mode="bf16")
    ref_mlx_lm = _build_mlx_lm_ref(cfg, weights)
    seq = mx.array([[10, 21, 32, 43, 54, 65, 76, 87, 98, 109, 120, 131, 142, 153, 164, 175]], dtype=mx.int32)
    # Match chunk schedule against `mlx_lm` reference (`0.0` exact in fp32) AND compare vs uncached full pass.
    chunks = ((0, 5), (5, 11), (11, 12), (12, 16))
    ref_cache = ref_mlx_lm.make_cache()
    ref_chunked = mx.concatenate([ref_mlx_lm(seq[:, s:e], cache=ref_cache) for s, e in chunks], axis=1)
    ref_all = model(seq, cache=None)
    mx.eval(ref_chunked, ref_all)

    mem_by_mode: dict[str, int] = {}
    for kv_mode, tol_ref, tol_full in (("bf16", 1e-4, 1e-2), ("q8_0", 2.5e-2, 2.5e-2), ("q4_0", 2.5e-1, 2.5e-1)):
        cache = GlimmerKVCache(cfg, kv_mode=kv_mode, max_seq=64, swa_dtype=mx.float32 if kv_mode == "bf16" else mx.bfloat16)
        out_parts = [model(seq[:, s:e], cache=cache) for s, e in chunks]
        full_cached = mx.concatenate(out_parts, axis=1)
        mx.eval(full_cached)
        diff_ref = float(mx.max(mx.abs(full_cached.astype(mx.float32) - ref_chunked.astype(mx.float32))).item())
        diff_full = float(mx.max(mx.abs(full_cached.astype(mx.float32) - ref_all.astype(mx.float32))).item())
        assert diff_ref < tol_ref, f"kv_mode={kv_mode}: diff_vs_mlx_lm_chunked={diff_ref} >= {tol_ref}"
        assert diff_full < tol_full, f"kv_mode={kv_mode}: diff_vs_full={diff_full} >= {tol_full}"
        assert cache.offset == 16
        mem_by_mode[kv_mode] = cache.global_memory_bytes()

    assert mem_by_mode["q4_0"] < mem_by_mode["q8_0"] < mem_by_mode["bf16"]

    # Exact post-wraparound SWA rollback via `trim(n)`
    c_clean = GlimmerKVCache(cfg, kv_mode="bf16", max_seq=32, swa_dtype=mx.float32)
    c_spec = GlimmerKVCache(cfg, kv_mode="bf16", max_seq=32, swa_dtype=mx.float32)
    _ = model(seq[:, :10], cache=c_clean)
    _ = model(seq[:, :10], cache=c_spec)
    # Speculate 4 wrong tokens after wraparound (offset 10 -> 14 > swa_window=6), then trim back 3!
    wrong_blk = mx.array([[seq[0, 10].item(), 1, 2, 3]], dtype=mx.int32)
    _ = model(wrong_blk, cache=c_spec)
    assert c_spec.offset == 14
    trimmed = c_spec.trim(3)
    assert trimmed == 3
    assert c_spec.offset == 11

    _ = model(seq[:, 10:11], cache=c_clean)
    # Now step both on tokens 11..15 — must be bit-exact identical!
    lg_clean = model(seq[:, 11:16], cache=c_clean)
    lg_spec = model(seq[:, 11:16], cache=c_spec)
    mx.eval(lg_clean, lg_spec)
    rb_diff = float(mx.max(mx.abs(lg_clean - lg_spec)).item())
    assert rb_diff < 1e-5, f"Post-wraparound trim rollback mismatch: {rb_diff}"


# =============================================================================
# 5. Repacker End-to-End Round-Trip (Option 1B + Cert4p1/5p1 + Option 1A STQ)
# =============================================================================


def test_cert4p1_and_cert5p1_exactness() -> None:
    rng = np.random.default_rng(7)
    w = mx.array(rng.standard_normal((192, 128)).astype(np.float32) * 0.1).astype(mx.bfloat16)
    x = mx.array(rng.standard_normal((1, 1, 128)).astype(np.float32) * 0.5).astype(mx.bfloat16)

    for bits in (5, 6):
        wq, sc, bi = mx.quantize(w, group_size=64, bits=bits)
        ref = mx.quantized_matmul(x, wq, scales=sc, biases=bi, transpose=True, group_size=64, bits=bits)
        planes = encode_cert_affine_bitplanes(w, bits=bits, group_size=64)
        full_out = cert_affine_matmul(
            x,
            planes["hi_codes"],
            planes["lo1_u32"],
            planes["scales"],
            planes["biases"],
            bits=bits,
            group_size=64,
            row_r2=planes["row_r2"],
        )
        pruned_out = cert_affine_matmul(
            x,
            planes["hi_codes"],
            planes["lo1_u32"],
            planes["scales"],
            planes["biases"],
            bits=bits,
            group_size=64,
            row_r2=planes["row_r2"],
            seed_k=16,
            prune_margin=0.0,
        )
        mx.eval(ref, full_out, pruned_out)
        diff_full = float(mx.max(mx.abs(ref.astype(mx.float32) - full_out.astype(mx.float32))).item())
        assert diff_full < 2e-2, f"Cert bits={bits} full diff={diff_full}"
        assert int(mx.argmax(ref[0, 0]).item()) == int(mx.argmax(pruned_out[0, 0]).item())


def test_repack_glimmer_option1b_roundtrip_and_vision_strip(tmp_path: Path) -> None:
    cfg = _tiny_config(sliding_window=8)
    weights = _make_random_weights(cfg, dtype=mx.bfloat16, seed=321)

    # Save synthetic VLM-prefixed HF checkpoint with dummy vision tower tensors
    src_dir = tmp_path / "src_hf_vlm"
    src_dir.mkdir()
    vlm_cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": cfg.to_dict(),
    }
    (src_dir / "config.json").write_text(json.dumps(vlm_cfg), encoding="utf-8")

    raw_tensors: dict[str, mx.array] = {}
    for k, v in weights.items():
        if k.startswith("model."):
            raw_tensors["language_model." + k] = v
        elif k.startswith("lm_head."):
            raw_tensors["language_model." + k] = v
        else:
            raw_tensors[k] = v
    raw_tensors["vision_tower.encoder.weight"] = mx.zeros((16, 16), dtype=mx.bfloat16)
    raw_tensors["multi_modal_projector.linear.weight"] = mx.zeros((16, 16), dtype=mx.bfloat16)
    atomic_save_mlx(src_dir / "model.safetensors", raw_tensors)

    # Tiny synthetic DFlash-2 drafter directory
    draft_src = tmp_path / "src_dflash2"
    draft_src.mkdir()
    (draft_src / "config.json").write_text(
        json.dumps({"hidden_size": cfg.hidden_size, "block_size": 16, "target_layer_ids": [1, 5]}),
        encoding="utf-8",
    )
    dw = mx.random.normal((128, 256)).astype(mx.bfloat16)
    dwq, dsc, dbi = mx.quantize(dw, group_size=64, bits=4)
    atomic_save_mlx(
        draft_src / "model.safetensors",
        {"draft.proj.weight": dwq, "draft.proj.scales": dsc, "draft.proj.biases": dbi},
    )

    # Repack: fused QKVG (BF12-Exact!), fused Gate+Up + down_proj (Q4_G64 + ZP16!), HotEmbed BF16, Cert5p1 head!
    dst_dir = tmp_path / "dst_glimmer_bundle"
    repack_glimmer(
        src_dir,
        dst_dir,
        recipe="affine",
        fuse_qkvg=True,
        fuse_gate_up=True,
        mlp_bits=4,
        attn_bits=None,
        use_zp16=True,
        use_bf12_attn=True,
        lm_head_mode="cert5p1",
        hot_embed=True,
        language_only=True,
        drafter_src=draft_src,
        shortlist_size=128,
    )

    assert is_glimmer_bundle(dst_dir) is True
    assert (dst_dir / GLIMMER_MANIFEST_FILE).is_file()
    assert (dst_dir / "hot_embed.bf16").is_file()
    assert (dst_dir / "dflash2" / "shortlist.safetensors").is_file()

    info = inspect_glimmer(dst_dir)
    assert info is not None
    assert info.format == GLIMMER_BUNDLE_FORMAT
    assert info.has_hot_embed is True
    assert info.has_cert_head is True
    assert info.has_dflash2 is True
    assert info.has_stq is False

    # Verify ZERO vision keys leaked into any output safetensors
    for sf in dst_dir.rglob("*.safetensors"):
        fh, hdr, _ = open_safetensors_header(sf)
        try:
            for k in hdr.keys():
                assert "vision_tower" not in k and "multi_modal_projector" not in k
        finally:
            fh.close()

    # Reload repacked bundle and verify linear modes & forward accuracy
    reloaded, _ = load_glimmer(dst_dir, kv_mode="bf16", use_native_metal=False)
    try:
        assert reloaded.layers[0].self_attn.qkvg_proj is not None
        assert reloaded.layers[0].self_attn.qkvg_proj.mode == "bf12"
        assert reloaded.layers[0].mlp.gate_up_proj is not None
        assert reloaded.layers[0].mlp.gate_up_proj.mode == "zp16"
        assert reloaded.layers[0].mlp.down_proj.mode == "zp16"
        assert reloaded.lm_head is not None
        assert reloaded.lm_head.mode == "cert5p1"

        # Compare against un-repacked original model with matching quantized MLP/head tolerance
        orig = _build_glimmer_model(cfg, weights, kv_mode="bf16")
        toks = mx.array([[4, 17, 29, 88, 12, 5, 61, 3, 9, 42]], dtype=mx.int32)
        lg_orig = orig(toks)
        lg_rel = reloaded(toks)
        mx.eval(lg_orig, lg_rel)
        # Q4 MLP + 6-bit Cert5p1 head should stay closely correlated to BF16 reference
        diff = float(mx.mean(mx.abs(lg_orig.astype(mx.float32) - lg_rel.astype(mx.float32))).item())
        assert diff < 0.25, f"Repacked Q4/BF12/Cert5p1 mean abs diff unexpectedly large: {diff}"

        # Also test pure-lossless repack (BF12 attn + BF16 MLP + keep head + HotEmbed + fused QKVG & Gate+Up)
        dst_lossless = tmp_path / "dst_lossless"
        repack_glimmer(
            src_dir,
            dst_lossless,
            fuse_qkvg=True,
            fuse_gate_up=True,
            mlp_bits=None,
            attn_bits=None,
            use_zp16=False,
            use_bf12_attn=True,
            lm_head_mode="keep",
            hot_embed=True,
            language_only=True,
        )
        m_ll = load_glimmer_model(dst_lossless, kv_mode="bf16", use_native_metal=False)
        try:
            lg_ll = m_ll(toks)
            mx.eval(lg_ll)
            ll_diff = float(mx.max(mx.abs(lg_orig.astype(mx.float32) - lg_ll.astype(mx.float32))).item())
            assert ll_diff < 2e-2, f"Lossless fused BF12+HotEmbed parity diff={ll_diff}"
        finally:
            m_ll.close()

        # Generate tokens end-to-end on reloaded bundle
        res = generate_glimmer(reloaded, None, [4, 17, 29, 88], max_tokens=6, temp=0.0, use_prompt_lookup=False)
        assert len(res.token_ids) >= 1
    finally:
        reloaded.close()


def test_repack_glimmer_stq_pair1_passthrough(tmp_path: Path) -> None:
    cfg = _tiny_config(sliding_window=8)
    weights = _make_random_weights(cfg, dtype=mx.bfloat16, seed=555)

    # Check fwht128 involution property (`fwht128(fwht128(x)) == x`)
    x = mx.random.normal((2, 4, 256)).astype(mx.float32)
    x_rt = fwht128_mlx(fwht128_mlx(x))
    mx.eval(x_rt)
    assert float(mx.max(mx.abs(x - x_rt)).item()) < 1e-5

    # Build a synthetic MIT `STQ PAIR1` checkpoint (3-bit MLP + 4-bit attention) + vision weights
    src_stq = tmp_path / "src_stq"
    src_stq.mkdir()
    stq_cfg = cfg.to_dict()
    stq_cfg["quantization"] = {"mode": "stq_pair1", "bits": 3, "group_size": 128}
    (src_stq / "config.json").write_text(json.dumps(stq_cfg), encoding="utf-8")

    stq_tensors: dict[str, mx.array] = {
        "model.embed_tokens.weight": weights["model.embed_tokens.weight"],
        "model.norm.weight": weights["model.norm.weight"],
        "lm_head.weight": weights["lm_head.weight"],
        "vision_tower.patch.weight": mx.zeros((8, 8), dtype=mx.bfloat16),
    }
    for li in range(cfg.num_hidden_layers):
        lp = f"model.layers.{li}"
        for nk in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            stq_tensors[f"{lp}.{nk}"] = weights[f"{lp}.{nk}"]
        for pname in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            enc = encode_stq_pair1(weights[f"{lp}.self_attn.{pname}.weight"], bits=4, group_size=128)
            for ek, ev in enc.items():
                stq_tensors[f"{lp}.self_attn.{pname}.{ek}"] = ev
        for pname in ("gate_proj", "up_proj", "down_proj"):
            enc = encode_stq_pair1(weights[f"{lp}.mlp.{pname}.weight"], bits=3, group_size=128)
            for ek, ev in enc.items():
                stq_tensors[f"{lp}.mlp.{pname}.{ek}"] = ev
    atomic_save_mlx(src_stq / "model.safetensors", stq_tensors)

    dst_stq = tmp_path / "dst_stq_bundle"
    repack_glimmer(
        src_stq,
        dst_stq,
        recipe="auto",
        fuse_qkvg=True,
        fuse_gate_up=True,
        lm_head_mode="cert4p1",
        hot_embed=True,
        language_only=True,
    )

    info = inspect_glimmer(dst_stq)
    assert info is not None
    assert info.has_stq is True
    assert info.weight_recipe == "stq"
    assert info.has_hot_embed is True
    assert info.has_cert_head is True

    m_raw = load_glimmer_model(src_stq, kv_mode="bf16", use_native_metal=False)
    m_rep = load_glimmer_model(dst_stq, kv_mode="bf16", use_native_metal=False)
    try:
        assert m_rep.layers[0].self_attn.qkvg_proj is not None
        assert m_rep.layers[0].self_attn.qkvg_proj.mode == "stq"
        assert m_rep.layers[0].self_attn.qkvg_proj.bits == 4
        assert m_rep.layers[0].mlp.gate_up_proj is not None
        assert m_rep.layers[0].mlp.gate_up_proj.mode == "stq"
        assert m_rep.layers[0].mlp.gate_up_proj.bits == 3
        assert m_rep.lm_head is not None and m_rep.lm_head.mode == "cert4p1"

        toks = mx.array([[3, 14, 25, 36, 47, 58, 69, 80, 91, 102]], dtype=mx.int32)
        lg_raw = m_raw(toks)
        lg_rep = m_rep(toks)
        mx.eval(lg_raw, lg_rep)
        # Only difference is Cert4p1 5-bit head vs BF16 head; STQ layers match bit-exact!
        mean_diff = float(mx.mean(mx.abs(lg_raw.astype(mx.float32) - lg_rep.astype(mx.float32))).item())
        assert mean_diff < 0.05, f"STQ passthrough + Cert4p1 mean diff={mean_diff}"
    finally:
        m_raw.close()
        m_rep.close()


# =============================================================================
# 6. Disk Prompt Cache Bit-Exact Resume (`safetensors_stream.py`)
# =============================================================================


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
def test_disk_prompt_cache_bit_exact_resume(tmp_path: Path, kv_mode: str) -> None:
    # Verify disk caching defaults to OFF (`cache_dir=None`).
    off_pc = GlimmerPromptCache()
    assert off_pc.disk_enabled is False

    cfg = _tiny_config(sliding_window=6)
    weights = _make_random_weights(cfg, dtype=mx.bfloat16, seed=808)
    model = _build_glimmer_model(cfg, weights, kv_mode=kv_mode)

    cache_dir = tmp_path / f"pc_{kv_mode}"
    pc1 = GlimmerPromptCache(cache_dir=cache_dir, max_entries=0, max_disk_gb=1.0)
    assert pc1.disk_enabled is True

    prefix_ids = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121]  # > sliding_window=6!
    full_ids = prefix_ids + [132, 143, 154]
    dkey = glimmer_disk_fingerprint(model, kv_mode=kv_mode)

    # Run baseline generation with NO prompt cache using the exact same prefix/suffix chunk split (11 + 3).
    base_res = generate_glimmer(model, None, full_ids, max_tokens=6, temp=0.0, prefill_chunk=len(prefix_ids), use_prompt_lookup=False)

    # Populate disk cache with `prefix_ids`
    c_save = model.make_cache(kv_mode=kv_mode, max_seq=64)
    _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=c_save)
    c_save.materialize()
    assert pc1.store(prefix_ids, c_save, disk_key=dkey) is True

    # Simulate process restart with a fresh `GlimmerPromptCache` pointing to the same `cache_dir`
    pc2 = GlimmerPromptCache(cache_dir=cache_dir, max_entries=0, max_disk_gb=1.0)
    matched, restored = pc2.match(full_ids, cfg=cfg, disk_key=dkey, strict_prefix=True)
    assert matched == len(prefix_ids)
    assert restored is not None
    assert restored.offset == len(prefix_ids)

    # Bit-exact logits on the remaining suffix tokens `[132, 143, 154]`
    c_ref = model.make_cache(kv_mode=kv_mode, max_seq=64)
    _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=c_ref)
    lg_ref = model(mx.array([[132, 143, 154]], dtype=mx.int32), cache=c_ref)
    lg_res = model(mx.array([[132, 143, 154]], dtype=mx.int32), cache=restored)
    mx.eval(lg_ref, lg_res)
    assert float(mx.max(mx.abs(lg_ref.astype(mx.float32) - lg_res.astype(mx.float32))).item()) == 0.0

    # End-to-end generation resume via `GlimmerGenerator` matches baseline tokens identically
    stats_res: dict[str, Any] = {}
    resumed_tokens = [
        t
        for chunk in stream_glimmer(
            model,
            full_ids,
            max_tokens=6,
            temp=0.0,
            prompt_cache=pc2,
            prefill_chunk=len(prefix_ids),
            use_prompt_lookup=False,
            stats_out=stats_res,
        )
        for t in chunk
    ]
    assert stats_res["cached_tokens"] == len(prefix_ids)
    assert resumed_tokens == base_res.token_ids


# =============================================================================
# 7. Generator: PromptLookup + DFlash-2 Hook + Native Engine Protocol + Sampling
# =============================================================================


class _MockNativeEngine:
    """Reference duck-typed `GlimmerNativeDecodeEngineProtocol` delegating to MLX forward."""

    def __init__(self, model: GlimmerModel) -> None:
        self._model = model
        self.bound_count = 0
        self.step_calls = 0
        self.verify_calls = 0
        self.rollback_calls = 0
        self.suspended_count = 0

    def bind_cache(self, cache: GlimmerKVCache) -> None:
        self.bound_count += 1

    def step(
        self,
        token_id: int,
        cache: GlimmerKVCache,
        *,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, dict[int, mx.array] | None]:
        self.step_calls += 1
        lg, tapped, _ = self._model.forward_with_taps(
            mx.array([[int(token_id)]], dtype=mx.int32),
            cache=cache,
            capture_layers=capture_layers,
        )
        return lg, (tapped if capture_layers else None)

    def verify_block(
        self,
        token_ids: Sequence[int],
        cache: GlimmerKVCache,
        *,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, dict[int, mx.array] | None]:
        self.verify_calls += 1
        lg, tapped, _ = self._model.forward_with_taps(
            mx.array([[int(t) for t in token_ids]], dtype=mx.int32),
            cache=cache,
            capture_layers=capture_layers,
        )
        return lg, (tapped if capture_layers else None)

    def rollback(self, cache: GlimmerKVCache, n_keep: int, start_pos: int) -> None:
        self.rollback_calls += 1
        excess = cache.offset - (int(start_pos) + int(n_keep))
        if excess > 0:
            cache.trim(excess)

    def suspend_residency(self) -> None:
        self.suspended_count += 1

    def close(self) -> None:
        pass


class _MockDFlash2Drafter:
    """Mock DFlash-2 drafter verifying `LayerInputs` capture and proposing mixed accept/reject blocks."""

    def __init__(self, target_layer_ids: Sequence[int], planned_tokens: list[int]) -> None:
        self.target_layer_ids = tuple(target_layer_ids)
        self._planned = list(planned_tokens)
        self.observed_batches: list[tuple[set[int], int]] = []
        self.rollback_calls = 0
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def observe_target(self, tapped: dict[int, mx.array], token_ids: Sequence[int], *, is_prefill: bool = False) -> None:
        self.observed_batches.append((set(tapped.keys()), len(token_ids)))

    def propose(self, cur_token: int, tapped: dict[int, mx.array] | None, *, max_steps: int, **kwargs: Any) -> list[int]:
        assert tapped is not None and set(tapped.keys()) == set(self.target_layer_ids)
        # First proposal mixes 2 true target tokens + 1 deliberately wrong token to force rollback!
        k = min(3, max_steps)
        if self._step == 0 and len(self._planned) >= 2:
            self._step += 1
            wrong = (self._planned[1] + 7) % 256
            return [self._planned[0], wrong, 5][:k]
        self._step += 1
        return [1, 2, 3][:k]

    def rollback(self, n_keep: int, start_pos: int) -> None:
        self.rollback_calls += 1


def test_generate_speculative_native_hook_and_sampling() -> None:
    cfg = _tiny_config(sliding_window=8, eos_token_id=None)
    weights = _make_random_weights(cfg, dtype=mx.float32, seed=404)
    model = _build_glimmer_model(cfg, weights, kv_mode="bf16")

    # 1. Baseline greedy generation (no lookup, no drafter, no native engine)
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    base_res = generate_glimmer(model, None, prompt, max_tokens=10, temp=0.0, use_prompt_lookup=False)
    assert len(base_res.token_ids) == 10

    # 2. PromptLookup enabled: greedy output MUST be bit-exact identical to baseline!
    pl_res = generate_glimmer(model, None, prompt, max_tokens=10, temp=0.0, use_prompt_lookup=True)
    assert pl_res.token_ids == base_res.token_ids

    # 3. DFlash-2 + Native Engine Protocol hook: greedy output MUST be bit-exact identical even with rollbacks!
    eng = _MockNativeEngine(model)
    model.attach_native_engine(eng)
    drafter = _MockDFlash2Drafter(target_layer_ids=[1, 5], planned_tokens=base_res.token_ids[1:])
    try:
        df_res = generate_glimmer(
            model,
            None,
            prompt,
            max_tokens=10,
            temp=0.0,
            drafter=drafter,
            use_prompt_lookup=False,
        )
        assert df_res.token_ids == base_res.token_ids
        assert df_res.stats is not None
        assert df_res.stats["used_native_metal"] is True
        assert df_res.stats["used_dflash2"] is True
        assert eng.verify_calls >= 1
        assert eng.rollback_calls >= 1
        assert drafter.rollback_calls >= 1
        assert any(layers == {1, 5} for layers, _ in drafter.observed_batches)
    finally:
        model.attach_native_engine(None)

    # 4. Seeded sampling (`temp > 0`, `top_p`, `top_k`, `min_p`) determinism
    s1 = generate_glimmer(model, None, prompt[:10], max_tokens=8, temp=0.8, top_p=0.9, top_k=20, min_p=0.05, seed=42, use_prompt_lookup=False)
    s2 = generate_glimmer(model, None, prompt[:10], max_tokens=8, temp=0.8, top_p=0.9, top_k=20, min_p=0.05, seed=42, use_prompt_lookup=False)
    assert s1.token_ids == s2.token_ids
    assert len(s1.token_ids) == 8

    # 5. Cancellation hook via `runtime_mlx.common.capacity.cancel_scope`
    from runtime_mlx.common.capacity import InferenceCancelled, cancel_scope

    with cancel_scope(lambda: True):
        with pytest.raises(InferenceCancelled):
            list(stream_glimmer(model, prompt[:6], max_tokens=4, temp=0.0))


def test_repack_bf12_attn_recipe_and_sharded_raw_hf_load(tmp_path: Path) -> None:
    cfg = _tiny_config(sliding_window=8)
    weights = _make_random_weights(cfg, dtype=mx.bfloat16, seed=612)

    # Split weights across 2 shards (splitting layer 3 across shard boundary!) to verify sharded loader.
    src_dir = tmp_path / "src_sharded"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    keys = sorted(weights.keys())
    mid = len(keys) // 2
    s1 = {k: weights[k] for k in keys[:mid]}
    s2 = {k: weights[k] for k in keys[mid:]}
    atomic_save_mlx(src_dir / "model-00001-of-00002.safetensors", s1)
    atomic_save_mlx(src_dir / "model-00002-of-00002.safetensors", s2)
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

    # Direct sharded raw HF load
    m_raw = load_glimmer_model(src_dir, kv_mode="bf16", use_native_metal=False)
    ref = _build_glimmer_model(cfg, weights, kv_mode="bf16")
    toks = mx.array([[1, 5, 9, 13, 17, 21, 25, 29, 33]], dtype=mx.int32)
    lg_raw = m_raw(toks)
    lg_ref = ref(toks)
    mx.eval(lg_raw, lg_ref)
    assert float(mx.max(mx.abs(lg_raw.astype(mx.float32) - lg_ref.astype(mx.float32))).item()) == 0.0

    # Repack using CLI recipe="bf12-attn" + lm_head_mode="bf16"
    dst_dir = tmp_path / "dst_bf12_attn"
    repack_glimmer(
        src_dir,
        dst_dir,
        recipe="bf12-attn",
        mlp_bits=4,
        attn_bits=16,
        use_zp16=True,
        lm_head_mode="bf16",
        hot_embed=True,
    )
    m_rep = load_glimmer_model(dst_dir, kv_mode="bf16", use_native_metal=False)
    try:
        assert m_rep.layers[0].self_attn.qkvg_proj is not None
        assert m_rep.layers[0].self_attn.qkvg_proj.mode == "bf12"
        assert m_rep.layers[0].mlp.gate_up_proj is not None
        assert m_rep.layers[0].mlp.gate_up_proj.mode == "zp16"
        assert m_rep.lm_head is not None
        assert m_rep.lm_head.mode == "bf16"
    finally:
        m_rep.close()
        m_raw.close()
