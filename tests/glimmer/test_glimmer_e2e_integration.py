"""End-to-end integration tests for native Apple Silicon Metal 4 + MLX Muse Glimmer 1.5.

Exercises the full cross-module pipeline with ZERO mocks:
  `repack_glimmer` (HotEmbed + fused QKVG/Gate+Up + BF12-Exact + ZP16 + Cert5p1 + DFlash-2 + shortlist)
  -> `Runtime.load` (zero-copy `HotEmbedTable` + `GlimmerNativeDecodeEngine` Metal 4 + `DFlash2Runner`)
  -> chunked GPU prefill -> native Metal 4 decode + DFlash-2 verification + `PromptLookup`
  -> disk prompt cache save/reload across `bf16` / `q8_0` / `q4_0`
  -> exact numerical parity against installed `mlx_lm.models.muse_glimmer.Model`
  -> strict `AGENTS.md` package DAG isolation.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.cli import main as cli_main
from runtime_mlx.common.dflash2 import DFlash2Config, DFlash2Runner
from runtime_mlx.common.hot_embed import HotEmbedTable
from runtime_mlx.common.safetensors_stream import atomic_save_mlx
from runtime_mlx.glimmer import (
    GLIMMER_BUNDLE_FORMAT,
    GlimmerConfig,
    GlimmerPromptCache,
    inspect_glimmer,
    repack_glimmer,
    stream_glimmer,
)
from runtime_mlx.glimmer.native import GlimmerNativeDecodeEngine
from runtime_mlx.runtime import Runtime, detect_format
from runtime_mlx.server import add_serve_args
from runtime_mlx.server.engine import Engine


def _tiny_glimmer_config(**overrides: Any) -> GlimmerConfig:
    base = dict(
        hidden_size=256,
        num_hidden_layers=8,  # 6 SWA + 2 global NoPE (layers 3 and 7)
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


def _make_glimmer_weights(cfg: GlimmerConfig, *, seed: int = 2026) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)

    def _bf16(shape: tuple[int, ...], scale: float = 0.06) -> mx.array:
        return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(mx.bfloat16)

    h = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    v = cfg.vocab_size

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": _bf16((v, h), 0.12),
        "model.norm.weight": mx.array(1.0 + rng.standard_normal((h,)).astype(np.float32) * 0.04).astype(mx.bfloat16),
        "lm_head.weight": _bf16((v, h), 0.09),
    }
    for li in range(cfg.num_hidden_layers):
        lp = f"model.layers.{li}"
        weights[f"{lp}.input_layernorm.weight"] = _bf16((h,), 0.04)
        weights[f"{lp}.post_attention_layernorm.weight"] = _bf16((h,), 0.04)
        weights[f"{lp}.pre_feedforward_layernorm.weight"] = _bf16((h,), 0.04)
        weights[f"{lp}.post_feedforward_layernorm.weight"] = _bf16((h,), 0.04)

        weights[f"{lp}.self_attn.q_proj.weight"] = _bf16((q_dim, h), 0.06)
        weights[f"{lp}.self_attn.k_proj.weight"] = _bf16((kv_dim, h), 0.06)
        weights[f"{lp}.self_attn.v_proj.weight"] = _bf16((kv_dim, h), 0.06)
        weights[f"{lp}.self_attn.gate_proj.weight"] = _bf16((q_dim, h), 0.06)
        weights[f"{lp}.self_attn.o_proj.weight"] = _bf16((h, q_dim), 0.06)

        weights[f"{lp}.mlp.gate_proj.weight"] = _bf16((inter, h), 0.05)
        weights[f"{lp}.mlp.up_proj.weight"] = _bf16((inter, h), 0.05)
        weights[f"{lp}.mlp.down_proj.weight"] = _bf16((h, inter), 0.05)

    mx.eval(weights)
    return weights


def _write_synthetic_hf_glimmer(dst: Path, cfg: GlimmerConfig, weights: dict[str, mx.array]) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    vlm_cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer_vlm",
        "text_config": cfg.to_dict(),
    }
    (dst / "config.json").write_text(json.dumps(vlm_cfg), encoding="utf-8")

    # Save with VLM `language_model.*` prefix + dummy vision weights to exercise stripping.
    raw: dict[str, mx.array] = {}
    for k, v in weights.items():
        raw[f"language_model.{k}"] = v
    raw["vision_tower.encoder.blocks.0.weight"] = mx.zeros((16, 16), dtype=mx.bfloat16)
    raw["multi_modal_projector.linear.weight"] = mx.zeros((16, 16), dtype=mx.bfloat16)
    atomic_save_mlx(dst / "model.safetensors", raw)
    return dst


def _write_synthetic_dflash2_dir(
    dst: Path,
    target_cfg: GlimmerConfig,
    *,
    quantize_q4: bool = True,
    seed: int = 909,
) -> Path:
    """Create a complete synthetic DFlash-2 drafter checkpoint matching `target_cfg`."""
    dst.mkdir(parents=True, exist_ok=True)
    df_cfg = DFlash2Config(
        hidden_size=target_cfg.hidden_size,
        num_heads=target_cfg.num_attention_heads,
        num_kv_heads=target_cfg.num_key_value_heads,
        intermediate_size=target_cfg.intermediate_size,
        head_dim=target_cfg.head_dim,
        num_layers=2,
        vocab_size=target_cfg.vocab_size,
        sliding_window=target_cfg.sliding_window,
        block_size=4,
        mask_token_id=target_cfg.vocab_size - 1,
        target_layer_ids=(1, 5),
        is_causal=False,
        draft_softcap=False,
        output_multiplier=target_cfg.output_multiplier,
        final_logit_softcapping=target_cfg.final_logit_softcapping,
        rms_norm_eps=target_cfg.rms_norm_eps,
        rope_theta=target_cfg.rope_theta,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=8,
    )
    (dst / "config.json").write_text(json.dumps(df_cfg.to_dict()), encoding="utf-8")

    rng = np.random.default_rng(seed)

    def _bf16(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(mx.bfloat16)

    h = df_cfg.hidden_size
    q_dim = df_cfg.q_size
    kv_dim = df_cfg.kv_size
    inter = df_cfg.intermediate_size
    n_taps = len(df_cfg.target_layer_ids)
    conv_out = 2 * df_cfg.conv_kernel_size * df_cfg.conv_num_groups

    tensors: dict[str, mx.array] = {}

    def _put_linear(prefix: str, w: mx.array) -> None:
        if quantize_q4 and int(w.shape[1]) % 64 == 0:
            wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
            tensors[f"{prefix}.weight"] = wq
            tensors[f"{prefix}.scales"] = sc
            tensors[f"{prefix}.biases"] = bi
        else:
            tensors[f"{prefix}.weight"] = w

    _put_linear("fc", _bf16((h, n_taps * h), 0.04))
    tensors["hidden_norm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
    tensors["norm.weight"] = mx.ones((h,), dtype=mx.bfloat16)

    for li in range(df_cfg.num_layers):
        lp = f"layers.{li}"
        tensors[f"{lp}.input_layernorm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
        tensors[f"{lp}.post_attention_layernorm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
        tensors[f"{lp}.self_attn.q_norm.weight"] = mx.ones((df_cfg.head_dim,), dtype=mx.bfloat16)
        tensors[f"{lp}.self_attn.k_norm.weight"] = mx.ones((df_cfg.head_dim,), dtype=mx.bfloat16)
        _put_linear(f"{lp}.self_attn.q_proj", _bf16((q_dim, h), 0.05))
        _put_linear(f"{lp}.self_attn.k_proj", _bf16((kv_dim, h), 0.05))
        _put_linear(f"{lp}.self_attn.v_proj", _bf16((kv_dim, h), 0.05))
        _put_linear(f"{lp}.self_attn.o_proj", _bf16((h, q_dim), 0.05))
        _put_linear(f"{lp}.mlp.gate_proj", _bf16((inter, h), 0.05))
        _put_linear(f"{lp}.mlp.up_proj", _bf16((inter, h), 0.05))
        _put_linear(f"{lp}.mlp.down_proj", _bf16((h, inter), 0.05))
        tensors[f"{lp}.attention_conv.base_kernel"] = _bf16(
            (2, df_cfg.conv_kernel_size, df_cfg.conv_num_groups, df_cfg.conv_group_size), 0.02
        )
        _put_linear(f"{lp}.attention_conv.kernel_projection", _bf16((conv_out, h), 0.03))
        tensors[f"{lp}.mlp_conv.base_kernel"] = _bf16(
            (2, df_cfg.conv_kernel_size, df_cfg.conv_num_groups, df_cfg.conv_group_size), 0.02
        )
        _put_linear(f"{lp}.mlp_conv.kernel_projection", _bf16((conv_out, h), 0.03))

    _put_linear("candidate_selector.hidden_projection", _bf16((df_cfg.selector_rank, h), 0.05))
    tensors["candidate_selector.predecessor_codebook"] = _bf16((df_cfg.vocab_size, df_cfg.selector_rank), 0.05)
    tensors["candidate_selector.successor_codebook"] = _bf16((df_cfg.vocab_size, df_cfg.selector_rank), 0.05)

    mx.eval(tensors)
    atomic_save_mlx(dst / "model.safetensors", tensors)
    return dst


def _build_mlx_lm_ref(cfg: GlimmerConfig, weights: dict[str, mx.array]):
    from mlx_lm.models.muse_glimmer import Model as RefModel
    from mlx_lm.models.muse_glimmer import ModelArgs as RefArgs

    ref_args = RefArgs.from_dict(cfg.to_dict())
    ref = RefModel(ref_args)
    ref.load_weights(list(weights.items()))
    mx.eval(ref.parameters())
    return ref


def _greedy_mlx_lm(ref: Any, prompt_ids: list[int], max_tokens: int, *, prefill_chunk: int | None = None) -> tuple[list[int], mx.array]:
    """Run ground-truth greedy decode on `mlx_lm.models.muse_glimmer.Model`."""
    cache = ref.make_cache()
    chunk_sz = len(prompt_ids) if (prefill_chunk is None or prefill_chunk <= 0) else int(prefill_chunk)
    lg = None
    for pos in range(0, len(prompt_ids), chunk_sz):
        lg = ref(mx.array([prompt_ids[pos : pos + chunk_sz]], dtype=mx.int32), cache=cache)
    assert lg is not None
    last_lg = lg[:, -1:, :]
    mx.eval(last_lg)
    first_logits = last_lg[0, 0].astype(mx.float32)
    tok = int(mx.argmax(first_logits).item())
    out = [tok]
    for _ in range(max_tokens - 1):
        lg = ref(mx.array([[tok]], dtype=mx.int32), cache=cache)
        mx.eval(lg)
        tok = int(mx.argmax(lg[0, 0].astype(mx.float32)).item())
        out.append(tok)
    return out, first_logits


def test_e2e_repack_runtime_load_native_metal_dflash2_prompt_lookup_and_parity(tmp_path: Path) -> None:
    """Full end-to-end pipeline: repack -> Runtime.load -> Metal 4 + DFlash-2 + PromptLookup + mlx_lm parity."""
    cfg = _tiny_glimmer_config(sliding_window=8, eos_token_id=None)
    weights = _make_glimmer_weights(cfg, seed=123)
    src_hf = _write_synthetic_hf_glimmer(tmp_path / "src_hf", cfg, weights)
    src_df2 = _write_synthetic_dflash2_dir(tmp_path / "src_dflash2", cfg, quantize_q4=True, seed=909)

    # 1. Repack lossless BF12-Exact attention + BF16 MLP + BF16 head + HotEmbed + ZP16 DFlash-2 + shortlist.
    dst_lossless = tmp_path / "bundle_lossless"
    repack_glimmer(
        src_hf,
        dst_lossless,
        recipe="bf12-attn",
        fuse_qkvg=True,
        fuse_gate_up=True,
        mlp_bits=None,
        attn_bits=None,
        use_zp16=True,
        use_bf12_attn=True,
        lm_head_mode="bf16",
        hot_embed=True,
        language_only=True,
        drafter_src=src_df2,
        shortlist_size=128,
    )
    assert detect_format(dst_lossless) == GLIMMER_BUNDLE_FORMAT
    info = inspect_glimmer(dst_lossless)
    assert info is not None
    assert info.has_hot_embed is True
    assert info.has_dflash2 is True

    # 2. Load via top-level `Runtime.load` (auto-discovers bundled `dflash2/` + attaches native Metal 4!).
    rt = Runtime.load(dst_lossless, global_kv="bf16")
    try:
        assert rt.format == GLIMMER_BUNDLE_FORMAT
        assert isinstance(rt.model.embed_tokens, HotEmbedTable)
        assert rt.model.embed_tokens.is_mmap is True
        assert rt.model.embed_tokens.gpu_nbytes == 0
        assert isinstance(rt.model.native_engine, GlimmerNativeDecodeEngine)
        assert rt.model.native_engine.supports_metal4 is True
        # Confirm ALL 3 common Metal 4 shader libraries are linked into the live Metal 4 engine!
        assert rt.model.native_engine.has_kernel("lamq_cert5p1_full_t1_f32") is True
        assert rt.model.native_engine.has_kernel("lamq_stq_gemv_4bit_bf16") is True
        assert rt.model.native_engine.has_kernel("lamq_df2_gconv_2tap_bf16") is True
        assert isinstance(rt.drafter, DFlash2Runner)
        assert rt.drafter.shortlist is not None
        assert rt.drafter.shortlist.shortlist_size == 128

        # 3. Direct numerical parity of native Metal 4 decode after prefill vs `mlx_lm.models.muse_glimmer.Model`!
        ref = _build_mlx_lm_ref(cfg, weights)
        prompt = [4, 17, 29, 88, 12, 5, 61, 3, 9, 42, 77, 15, 21, 63]  # 14 > sliding_window=8!
        ref_tokens_full, _ = _greedy_mlx_lm(ref, prompt, max_tokens=10)
        ref_tokens_chunked, _ = _greedy_mlx_lm(ref, prompt, max_tokens=10, prefill_chunk=5)

        # (a) MLX forward on repacked lossless BF12-Exact + HotEmbed + fused QKVG/Gate+Up matches `mlx_lm` tightly
        #     (`0.0` bit-exact on L>4 chunks, `< 2e-2` on L<=4 chunks where BF12 fused FP32-accum Metal GEMV runs).
        ref_c = ref.make_cache()
        our_c = rt.model.make_cache(kv_mode="bf16", max_seq=64)
        for pos in range(0, len(prompt), 5):
            chunk = mx.array([prompt[pos : pos + 5]], dtype=mx.int32)
            ref_pre = ref(chunk, cache=ref_c)
            our_pre = rt.model(chunk, cache=our_c)
            mx.eval(ref_pre, our_pre)
            chunk_diff = float(mx.max(mx.abs(ref_pre.astype(mx.float32) - our_pre.astype(mx.float32))).item())
            if int(chunk.shape[1]) > 4:
                assert chunk_diff == 0.0, f"Unexpected BF12 chunk diff at pos={pos}: {chunk_diff}"
            else:
                assert chunk_diff < 2e-2, f"Unexpected BF12 GEMV chunk diff at pos={pos}: {chunk_diff}"

        # (b) Step-by-step native Metal 4 decode after chunked prefill matches `mlx_lm` tightly (`max_diff < 8e-2`, exact top-1).
        our_c.materialize()
        rt.model.native_engine.sync_from_mlx_cache(our_c)

        max_logit_diff = 0.0
        mean_logit_diff = 0.0
        for tid in ref_tokens_chunked[:5]:
            lg_ref = ref(mx.array([[tid]], dtype=mx.int32), cache=ref_c)
            lg_nat, tapped_nat = rt.model.native_engine.step(tid, our_c, capture_layers=(1, 5))
            mx.eval(lg_ref, lg_nat, tapped_nat)
            r_f = lg_ref[0, 0].astype(mx.float32)
            n_f = lg_nat[0, 0].astype(mx.float32)
            d = float(mx.max(mx.abs(r_f - n_f)).item())
            m_d = float(mx.mean(mx.abs(r_f - n_f)).item())
            cos = float((mx.sum(r_f * n_f) / (mx.linalg.norm(r_f) * mx.linalg.norm(n_f))).item())
            max_logit_diff = max(max_logit_diff, d)
            mean_logit_diff = max(mean_logit_diff, m_d)
            assert cos > 0.995, f"Native Metal 4 vs mlx_lm cosine similarity too low: {cos}"
            assert int(mx.argmax(r_f).item()) == int(mx.argmax(n_f).item())
            assert tapped_nat is not None and set(tapped_nat.keys()) == {1, 5}
        assert max_logit_diff < 8e-2, f"Native Metal 4 vs mlx_lm max_logit_diff={max_logit_diff}"
        assert mean_logit_diff < 2e-2, f"Native Metal 4 vs mlx_lm mean_logit_diff={mean_logit_diff}"

        # 4. End-to-end `Runtime.stream_tokens` / `stream_glimmer` greedy parity across all decode modes:
        #    (a) Serial native Metal 4 (no drafter, no lookup)
        stats_serial: dict[str, Any] = {}
        toks_serial = [
            t
            for ch in stream_glimmer(
                rt.model,
                prompt,
                max_tokens=10,
                temp=0.0,
                drafter=None,
                prefill_chunk=5,
                use_prompt_lookup=False,
                stats_out=stats_serial,
            )
            for t in ch
        ]
        assert stats_serial["used_native_metal"] is True
        assert stats_serial["used_dflash2"] is False
        assert toks_serial == ref_tokens_chunked

        #    (b) Native Metal 4 + real `DFlash2Runner` speculative block verification + rollback
        stats_df2: dict[str, Any] = {}
        toks_df2 = [
            t
            for ch in stream_glimmer(
                rt.model,
                prompt,
                max_tokens=10,
                temp=0.0,
                drafter=rt.drafter,
                prefill_chunk=5,
                draft_steps=3,
                use_prompt_lookup=False,
                stats_out=stats_df2,
            )
            for t in ch
        ]
        assert stats_df2["used_native_metal"] is True
        assert stats_df2["used_dflash2"] is True
        assert stats_df2["verify_rounds"] >= 1
        assert toks_df2 == toks_serial

        #    (c) `Runtime.stream_tokens` with BOTH `PromptLookup` and `DFlash2Runner` enabled!
        rep_prompt = prompt + prompt[:8]
        toks_rep_serial = [
            t
            for ch in stream_glimmer(
                rt.model,
                rep_prompt,
                max_tokens=10,
                temp=0.0,
                drafter=None,
                prefill_chunk=6,
                use_prompt_lookup=False,
            )
            for t in ch
        ]
        chunks_rt = list(
            rt.stream_tokens(
                rep_prompt,
                max_tokens=10,
                temp=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                draft_steps=3,
                use_drafter=True,
                prefill_chunk=6,
            )
        )
        toks_rt = [t for ch in chunks_rt for t in ch.token_ids]
        final_stats = chunks_rt[-1].stats or {}
        assert final_stats["used_native_metal"] is True
        assert final_stats["verify_rounds"] >= 1
        assert toks_rt == toks_rep_serial

        #    (d) Seeded sampling (`temp > 0`) using sparse `verify_sampled_sparse_q` with real `DFlash2Runner`!
        s1 = [
            t
            for ch in stream_glimmer(
                rt.model,
                prompt,
                max_tokens=8,
                temp=0.7,
                top_p=0.9,
                top_k=16,
                min_p=0.02,
                seed=777,
                drafter=rt.drafter,
                prefill_chunk=5,
                draft_steps=3,
                use_prompt_lookup=False,
            )
            for t in ch
        ]
        s2 = [
            t
            for ch in stream_glimmer(
                rt.model,
                prompt,
                max_tokens=8,
                temp=0.7,
                top_p=0.9,
                top_k=16,
                min_p=0.02,
                seed=777,
                drafter=rt.drafter,
                prefill_chunk=5,
                draft_steps=3,
                use_prompt_lookup=False,
            )
            for t in ch
        ]
        assert len(s1) == 8
        assert s1 == s2
    finally:
        rt.close()


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
def test_e2e_disk_prompt_cache_reload_with_native_metal_and_dflash2(tmp_path: Path, kv_mode: str) -> None:
    """Repacked ZP16/BF12/Cert5p1/HotEmbed/DFlash-2 bundle: disk prompt cache save/reload across KV modes."""
    # Verify disk cache is OFF by default per AGENTS.md storage safety rules.
    assert GlimmerPromptCache().disk_enabled is False

    cfg = _tiny_glimmer_config(sliding_window=8, eos_token_id=None)
    weights = _make_glimmer_weights(cfg, seed=314)
    src_hf = _write_synthetic_hf_glimmer(tmp_path / f"src_hf_{kv_mode}", cfg, weights)
    src_df2 = _write_synthetic_dflash2_dir(tmp_path / f"src_df2_{kv_mode}", cfg, quantize_q4=True, seed=271)

    dst_bundle = tmp_path / f"bundle_{kv_mode}"
    repack_glimmer(
        src_hf,
        dst_bundle,
        recipe="bf12-attn",
        fuse_qkvg=True,
        fuse_gate_up=True,
        mlp_bits=4,
        attn_bits=None,
        use_zp16=True,
        use_bf12_attn=True,
        lm_head_mode="cert5p1",
        hot_embed=True,
        language_only=True,
        drafter_src=src_df2,
        shortlist_size=128,
    )

    cache_dir = tmp_path / f"disk_pc_{kv_mode}"
    prefix = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]  # 11 > sliding_window=8!
    extended = prefix + [120, 130, 140]

    # Run 1: populate disk prompt cache with `prefix` via fresh Runtime (native Metal 4 + DFlash-2 + Cert5p1 + ZP16).
    rt1 = Runtime.load(dst_bundle, global_kv=kv_mode)
    try:
        assert isinstance(rt1.model.native_engine, GlimmerNativeDecodeEngine)
        assert isinstance(rt1.drafter, DFlash2Runner)
        assert rt1.model.lm_head is not None and rt1.model.lm_head.mode == "cert5p1"
        assert rt1.model.layers[0].mlp.gate_up_proj is not None
        assert rt1.model.layers[0].mlp.gate_up_proj.mode == "zp16"

        # Baseline without prompt cache (same 11 + 3 chunk boundary).
        base_stats: dict[str, Any] = {}
        base_toks = [
            t
            for ch in stream_glimmer(
                rt1.model,
                extended,
                max_tokens=8,
                temp=0.0,
                drafter=rt1.drafter,
                prefill_chunk=len(prefix),
                draft_steps=3,
                use_prompt_lookup=False,
                stats_out=base_stats,
            )
            for t in ch
        ]
        assert base_stats["used_native_metal"] is True
        assert base_stats["used_dflash2"] is True

        pc1 = GlimmerPromptCache(cache_dir=cache_dir, max_entries=0, max_disk_gb=1.0)
        _ = list(
            stream_glimmer(
                rt1.model,
                prefix,
                max_tokens=2,
                temp=0.0,
                drafter=rt1.drafter,
                prompt_cache=pc1,
                prefill_chunk=len(prefix),
                use_prompt_lookup=False,
            )
        )
        pc1.close()
    finally:
        rt1.close()

    # Run 2: simulate process restart with brand-new Runtime.load and fresh GlimmerPromptCache.
    rt2 = Runtime.load(dst_bundle, global_kv=kv_mode)
    pc2 = GlimmerPromptCache(cache_dir=cache_dir, max_entries=0, max_disk_gb=1.0)
    try:
        res_stats: dict[str, Any] = {}
        res_toks = [
            t
            for ch in stream_glimmer(
                rt2.model,
                extended,
                max_tokens=8,
                temp=0.0,
                drafter=rt2.drafter,
                prompt_cache=pc2,
                prefill_chunk=len(prefix),
                draft_steps=3,
                use_prompt_lookup=False,
                stats_out=res_stats,
            )
            for t in ch
        ]
        assert res_stats["cached_tokens"] == len(prefix)
        assert res_stats["prompt_cached_tokens"] == len(prefix)
        assert res_stats["used_native_metal"] is True
        assert res_stats["used_dflash2"] is True
        assert res_toks == base_toks
    finally:
        pc2.close()
        rt2.close()


def test_e2e_cli_repack_info_and_server_engine_real_bundle(tmp_path: Path) -> None:
    """Exercise real `lamq6 repack-glimmer`, `lamq6 info`, and `server.Engine` with zero mocks."""
    cfg = _tiny_glimmer_config(sliding_window=8, eos_token_id=2)
    weights = _make_glimmer_weights(cfg, seed=707)
    src_hf = _write_synthetic_hf_glimmer(tmp_path / "cli_src", cfg, weights)
    src_df2 = _write_synthetic_dflash2_dir(tmp_path / "cli_df2", cfg, quantize_q4=True, seed=708)
    dst_bundle = tmp_path / "cli_dst"

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli_main(
            [
                "repack-glimmer",
                str(src_hf),
                str(dst_bundle),
                "--recipe",
                "affine",
                "--mlp-bits",
                "4",
                "--lm-head-mode",
                "cert5p1",
                "--drafter-src",
                str(src_df2),
                "--shortlist-size",
                "128",
                "--json",
            ]
        )
    assert rc == 0 and err.getvalue() == ""
    summary = json.loads(out.getvalue())
    assert Path(summary["output"]).resolve() == dst_bundle.resolve()

    info_out = io.StringIO()
    with contextlib.redirect_stdout(info_out):
        assert cli_main(["info", str(dst_bundle)]) == 0
    info_json = json.loads(info_out.getvalue())
    assert info_json["format"] == GLIMMER_BUNDLE_FORMAT
    assert info_json["has_hot_embed"] is True
    assert info_json["has_dflash2"] is True

    # Load inside `server.Engine` and run one real request with a lightweight tokenizer shim.
    ap = argparse.ArgumentParser()
    add_serve_args(ap)
    args = ap.parse_args([str(dst_bundle), "--no-warmup", "--global-kv", "q8_0"])
    assert args.prompt_cache_dir is None
    eng = Engine(args)
    try:
        assert eng.fmt == GLIMMER_BUNDLE_FORMAT
        assert eng.prompt_cache is None
        assert isinstance(eng.m.native_engine, GlimmerNativeDecodeEngine)
        assert isinstance(eng.drafter, DFlash2Runner)

        class _SimpleTok:
            eos_token_id = 2

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(f"t{int(i)}" for i in ids if not (skip_special_tokens and int(i) == 2))

        eng.tok = _SimpleTok()
        eng.hf = eng.tok
        events: list[tuple[str, Any]] = []
        job = {
            "ids": [5, 11, 17, 23, 29, 35, 41, 47, 53, 59],
            "effort": "off",
            "tool_names": [],
            "tool_schemas": {},
            "max_tokens": 6,
            "temp": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "seed": None,
            "use_cache": False,
            "vision": None,
            "bypass_capacity": True,
        }
        usage, finish = eng.run(job, lambda k, v: events.append((k, v)), lambda: False)
        assert finish in ("stop", "length")
        assert usage["prompt_tokens"] == 10
        assert usage["completion_tokens"] >= 1
    finally:
        eng.close()


def test_e2e_strict_dag_isolation_and_zero_torch() -> None:
    """Verify strict `AGENTS.md` package DAG across `glimmer`, `qwen4`, `mistral5`, and `common`."""
    repo_root = Path(__file__).resolve().parents[2]
    snippets = (
        (
            "import sys; "
            "import runtime_mlx.glimmer, runtime_mlx.glimmer.native, "
            "runtime_mlx.common.hot_embed, runtime_mlx.common.dflash2; "
            "bad = [m for m in sys.modules if "
            "m.startswith(('runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch'))]; "
            "assert not bad, f'glimmer DAG violation: {bad}'"
        ),
        (
            "import sys; import runtime_mlx.qwen4; "
            "bad = [m for m in sys.modules if "
            "m.startswith(('runtime_mlx.glimmer', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch'))]; "
            "assert not bad, f'qwen4 DAG violation: {bad}'"
        ),
        (
            "import sys; import runtime_mlx.mistral5; "
            "bad = [m for m in sys.modules if "
            "m.startswith(('runtime_mlx.glimmer', 'runtime_mlx.qwen4', 'runtime_mlx.legacy', 'torch'))]; "
            "assert not bad, f'mistral5 DAG violation: {bad}'"
        ),
    )
    for snippet in snippets:
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"DAG check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_e2e_global_sparse_k_propagation_and_rollback_envelope_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify global_sparse_k propagation and exact envelope invalidation across rollback."""
    cfg = _tiny_glimmer_config(max_position_embeddings=512, sliding_window=16)
    weights = _make_glimmer_weights(cfg, seed=4242)
    src_hf = _write_synthetic_hf_glimmer(tmp_path / "hf_sparse", cfg, weights)

    monkeypatch.setenv("LAMQ_GLIMMER_GLOBAL_SPARSE_K", "128")
    rt = Runtime.load(src_hf, drafter=False, global_kv="q4_0")
    try:
        m = rt.model
        eng = m.native_engine
        assert m.global_sparse_k == 128
        assert isinstance(eng, GlimmerNativeDecodeEngine)
        assert eng.global_sparse_k == 128

        # Explicit configure_global_sparse updates both model and native decode engine.
        m.configure_global_sparse(k=64, threshold=128, sink=64, recent=64)
        assert m.global_sparse_k == 64
        assert eng.global_sparse_k == 64

        prompt = [int((i * 17 + 5) % cfg.vocab_size) for i in range(192)]
        tail_tokens = [int((i * 23 + 11) % cfg.vocab_size) for i in range(70)]
        anchor = 13
        next_tok = 41

        def _run_path(*, force_full_rebuild: bool) -> mx.array:
            c = m.make_cache(kv_mode="q4_0", max_seq=384)
            m.forward_with_taps(mx.array([prompt], dtype=mx.int32), cache=c, compute_logits="none")
            c.materialize()
            eng.sync_from_mlx_cache(c)
            eng.verify_block([anchor, 77, 88, 99], c)
            eng.rollback(c, n_keep=1, start_pos=192)
            c.offset = 193
            for tok in tail_tokens:
                eng.step(tok, c)
            if force_full_rebuild:
                eng.invalidate_cache()
            lg, _ = eng.step(next_tok, c)
            return lg

        # Incremental envelope (invalidated only by rollback) must match full from-scratch rebuild bit-for-bit.
        lg_inc = _run_path(force_full_rebuild=False)
        lg_fresh = _run_path(force_full_rebuild=True)

        mx.eval(lg_inc, lg_fresh)
        max_diff = float(mx.max(mx.abs(lg_inc.astype(mx.float32) - lg_fresh.astype(mx.float32))).item())
        assert max_diff == 0.0, f"Stale sparse envelope after rollback caused drift: max_diff={max_diff}"
    finally:
        rt.close()
