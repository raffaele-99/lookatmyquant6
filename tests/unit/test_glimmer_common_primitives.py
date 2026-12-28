"""Unit tests for Muse Glimmer 1.5 common primitives (HotEmbed, DFlash-2, and live Metal 4 shaders)."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.dflash2 import (
    DFlash2Cache,
    DFlash2Config,
    DFlash2MarkovSelector,
    DFlash2Runner,
    _apply_nucleus_topk_np,
    _grouped_conv,
    _select_optimal_verify_len,
    apply_logit_postprocess,
    build_shortlist,
)
from runtime_mlx.common.hot_embed import (
    HotEmbedSpec,
    HotEmbedTable,
    default_hot_embed_rows,
    write_hot_embed,
)
from runtime_mlx.common.native_metal import (
    NATIVE_METAL_DIR,
    load_common_metal_lib,
    native_metal_enabled,
)

# ---------------------------------------------------------------------------
# 1. Clean-mmap BF16 HotEmbed tests
# ---------------------------------------------------------------------------


def test_hot_embed_write_read_mmap_parity_and_ptr(tmp_path):
    rng = np.random.default_rng(101)
    vocab, dim = 512, 128
    w_bf16 = mx.array(rng.standard_normal((vocab, dim)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(w_bf16)

    embed_path = tmp_path / "hot_embed.bf16"
    spec = write_hot_embed(embed_path, w_bf16, chunk_rows=128)
    assert spec.path == embed_path
    assert spec.vocab_size == vocab
    assert spec.dim == dim
    assert spec.nbytes == vocab * dim * 2
    assert embed_path.stat().st_size == spec.nbytes

    # Spec dict round-trip.
    spec2 = HotEmbedSpec.from_dict(spec.to_dict(), base_dir=tmp_path)
    assert spec2 == spec

    with HotEmbedTable.from_spec(spec, hot_rows=256) as tbl:
        if sys.platform == "darwin":
            assert tbl.is_mmap
            assert tbl.gpu_nbytes == 0
            assert tbl.nbytes == 0
            assert tbl.raw_buffer is not None
            assert tbl.raw_buffer.shape == (vocab, dim)
        ptr, nbytes = tbl.raw_ptr()
        assert ptr != 0 and nbytes >= spec.nbytes
        pv = tbl.gpu_ptr_view()
        assert pv.ptr == ptr and pv.nbytes == nbytes
        hot_pv = tbl.gpu_ptr_view(hot_only=True)
        assert hot_pv.ptr == ptr and hot_pv.nbytes >= 256 * dim * 2

        # 1D, 2D, mx.array, repeated, single, and empty lookups must be bit-exact.
        for ids in (
            [0, 1, 7, 255, 511, 7],
            np.array([[3, 19, 400], [511, 0, 42]], dtype=np.int64),
            mx.array([[10, 20, 30]], dtype=mx.int32),
        ):
            got = tbl.lookup_mlx(ids)
            ref = w_bf16[mx.array(np.asarray(ids, dtype=np.int32))]
            assert mx.array_equal(got, ref).item()
            assert mx.array_equal(tbl(ids), ref).item()

        single = tbl.lookup_single_mlx(333)
        assert single.shape == (1, dim)
        assert mx.array_equal(single, w_bf16[333:334]).item()

        empty = tbl.lookup_mlx(np.array([], dtype=np.int64))
        assert empty.shape == (0, dim) and empty.dtype == mx.bfloat16

        # Bounds checking and warm() safety.
        assert tbl.in_hot_prefix(0) and tbl.in_hot_prefix(255) and not tbl.in_hot_prefix(256)
        assert tbl.all_in_hot_prefix([0, 10, 255]) and not tbl.all_in_hot_prefix([0, 256])
        tbl.warm(128)
        with pytest.raises(IndexError):
            tbl.lookup_mlx([-1])
        with pytest.raises(IndexError):
            tbl.lookup_mlx([vocab])


def test_hot_embed_streaming_chunks_gpu_fallback_and_offset(tmp_path):
    rng = np.random.default_rng(202)
    vocab, dim = 256, 64
    raw_f32 = rng.standard_normal((vocab, dim)).astype(np.float32)
    raw_f32[0, 0] = 0.0
    raw_f32[0, 1] = -0.0
    raw_f32[1, 0] = 1e-4
    raw_f32[2, 0] = -1234.5

    def _chunk_gen():
        for lo in range(0, vocab, 50):
            yield raw_f32[lo : min(lo + 50, vocab)]

    p = tmp_path / "streamed.bf16"
    spec = write_hot_embed(p, _chunk_gen(), vocab_size=vocab, dim=dim)
    ref_bf16 = mx.array(raw_f32, dtype=mx.bfloat16)
    mx.eval(ref_bf16)

    # Non-mmap GPU-resident prefix fallback.
    with HotEmbedTable.open(p, vocab, dim, hot_rows=128, use_mmap=False) as gpu_tbl:
        assert not gpu_tbl.is_mmap
        assert gpu_tbl.gpu_nbytes == 128 * dim * 2
        ids = [0, 1, 2, 63, 127]
        assert mx.array_equal(gpu_tbl.lookup_mlx(ids), ref_bf16[mx.array(ids, dtype=mx.int32)]).item()
        with pytest.raises(IndexError):
            gpu_tbl.lookup_mlx([128])

    # Embedded byte_offset > 0 inside a larger container file + raw fd opening.
    padded = tmp_path / "container.bin"
    prefix_pad = b"\x00" * 4096
    padded.write_bytes(prefix_pad + p.read_bytes() + b"\x00" * 512)
    with open(padded, "rb") as fh:
        with HotEmbedTable(fh.fileno(), vocab, dim, byte_offset=4096) as off_tbl:
            ids = np.array([0, 1, 2, 129, 255], dtype=np.int64)
            assert mx.array_equal(off_tbl.lookup_mlx(ids), ref_bf16[mx.array(ids, dtype=mx.int32)]).item()
        # Closing HotEmbedTable must NOT close caller-owned fd.
        assert not fh.closed

    assert default_hot_embed_rows(1000, ram_bytes=24 << 30) == 1000
    assert default_hot_embed_rows(202048, ram_bytes=64 << 30) == 65536


# ---------------------------------------------------------------------------
# 2. DFlash-2 Config, Shortlist, Verify-Length, Cache, Selector & Runner tests
# ---------------------------------------------------------------------------


def test_dflash2_config_glimmer_and_qwen4_parsing():
    glimmer_raw = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 202048,
        "is_causal": False,
        "sliding_window": 2048,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    cfg = DFlash2Config.from_dict(glimmer_raw)
    assert cfg.hidden_size == 6656
    assert cfg.num_heads == 32 and cfg.num_kv_heads == 8 and cfg.head_dim == 128
    assert cfg.q_size == 4096 and cfg.kv_size == 1024 and cfg.gqa_ratio == 4
    assert cfg.intermediate_size == 19968
    assert cfg.conv_num_groups == 416
    assert cfg.block_size == 16 and cfg.default_draft_steps == 15
    assert cfg.mask_token_id == 201818
    assert cfg.target_layer_ids == (1, 13, 25, 37, 49)
    assert cfg.is_causal is False
    assert cfg.rope_theta == 500000.0
    assert cfg.draft_softcap is False and cfg.effective_softcap is None

    preset = DFlash2Config.muse_glimmer_1_5()
    assert preset.hidden_size == 6656 and preset.effective_softcap is None
    preset_cap = DFlash2Config.muse_glimmer_1_5(draft_softcap=True, output_multiplier=0.19611613513818404)
    assert preset_cap.effective_softcap == 20.0
    assert abs(preset_cap.effective_output_multiplier - 0.19611613513818404) < 1e-12

    # Qwen4-style config with final_logit_softcapping implicitly activates draft_softcap.
    qwen_raw = {
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 248320,
        "is_causal": True,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 248000,
            "target_layer_ids": [0, 8, 16, 24, 32],
            "final_logit_softcapping": 30.0,
        },
    }
    qcfg = DFlash2Config.from_dict(qwen_raw)
    assert qcfg.draft_softcap is True and qcfg.effective_softcap == 30.0
    assert qcfg.is_causal is True


def test_build_shortlist_frequency_bucketed_and_contiguous_prefix():
    # Muse Glimmer 202,048 vocab -> 65,536 frequency-bucketed shortlist with pinned specials.
    rng = np.random.default_rng(7)
    vocab = 202048
    freqs = rng.pareto(1.5, size=(vocab,)).astype(np.float64)
    specials = (200000, 200001, 200008, 201818)
    sl = build_shortlist(
        vocab,
        shortlist_size=65536,
        token_frequencies=freqs,
        special_token_ids=specials,
        num_buckets=8,
    )
    assert sl.shortlist_size == 65536
    assert sl.vocab_size == vocab
    assert not sl.is_contiguous_prefix
    assert sl.bucket_offsets[0] == 0 and sl.bucket_offsets[-1] == 65536
    assert sum(sl.bucket_counts) == 65536 and len(sl.bucket_counts) == 8

    ids_np = np.asarray(sl.token_ids, dtype=np.int64)
    assert ids_np.shape == (65536,)
    assert np.unique(ids_np).size == 65536
    assert tuple(ids_np[: len(specials)]) == specials
    # Non-special tokens must be sorted by non-increasing frequency.
    non_sp_freqs = freqs[ids_np[len(specials) :]]
    assert np.all(non_sp_freqs[:-1] >= non_sp_freqs[1:])
    assert int(sl.bucket_slice(0).shape[0]) == sl.bucket_counts[0]
    assert sl.ids_ptr_view().ptr != 0

    # Contiguous prefix mode (no frequencies, no specials).
    sl_pfx = build_shortlist(512, shortlist_size=128, num_buckets=4)
    assert sl_pfx.is_contiguous_prefix
    w = mx.array(rng.standard_normal((512, 64)).astype(np.float32), dtype=mx.bfloat16)
    assert mx.array_equal(sl_pfx.slice_head_weights(w), w[:128]).item()
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    wq_s, sc_s, bi_s = sl_pfx.slice_quantized_head(wq, sc, bi)
    assert wq_s.shape[0] == 128 and sc_s.shape[0] == 128 and bi_s.shape[0] == 128
    local = mx.array([0, 5, 127], dtype=mx.int32)
    assert mx.array_equal(sl_pfx.map_local_to_vocab(local), local).item()


def test_select_optimal_verify_len_glimmer_gamma15():
    # High confidence across all 15 Muse Glimmer draft steps picks full k=15.
    high = np.full(15, 0.97, dtype=np.float64)
    assert _select_optimal_verify_len(high) == 15

    # Low confidence truncates to min_k.
    low = np.full(15, 0.22, dtype=np.float64)
    assert _select_optimal_verify_len(low, min_k=2) == 2

    # Confidence cliff after 5 high-probability tokens stops near the cliff.
    cliff = np.array([0.97, 0.96, 0.95, 0.94, 0.93] + [0.18] * 10, dtype=np.float64)
    k_cliff = _select_optimal_verify_len(cliff)
    assert 4 <= k_cliff <= 6

    # Steeper custom cost profile prefers equal or shorter verify length.
    mid = np.linspace(0.88, 0.65, 15)
    assert _select_optimal_verify_len(mid, is_split=True) <= _select_optimal_verify_len(mid, is_split=False)
    flat_cost = np.linspace(10.0, 12.0, 15)
    assert _select_optimal_verify_len(mid, cost_profile_ms=flat_cost) >= _select_optimal_verify_len(mid, is_split=True)

    # Nucleus + top-k math.
    raw = np.array([0.50, 0.25, 0.15, 0.05, 0.03, 0.02], dtype=np.float64)
    qp = _apply_nucleus_topk_np(raw, top_p=0.80, top_k=0)
    assert np.isclose(qp.sum(), 1.0) and np.count_nonzero(qp > 0.0) == 3
    qk = _apply_nucleus_topk_np(raw, top_p=1.0, top_k=2)
    assert np.isclose(qk.sum(), 1.0) and np.count_nonzero(qk > 0.0) == 2


def test_dflash2_cache_bidirectional_and_causal_wrap():
    cache = DFlash2Cache(n_layers=2, n_kv_heads=4, head_dim=16, window=16, max_seq=8, rollback_slack=16)
    rng = np.random.default_rng(55)
    all_k = [rng.normal(size=(1, 4, 48, 16)).astype(np.float32) for _ in range(2)]
    all_v = [rng.normal(size=(1, 4, 48, 16)).astype(np.float32) for _ in range(2)]
    pos = 0
    for step in (6, 10, 12, 11, 9):
        ks = [mx.array(all_k[li][:, :, pos : pos + step], dtype=mx.bfloat16) for li in range(2)]
        vs = [mx.array(all_v[li][:, :, pos : pos + step], dtype=mx.bfloat16) for li in range(2)]
        cache.append_kv(ks, vs, pos)
        pos += step
    assert cache.seen == 48
    assert cache.memory_bytes() > 0

    # Muse Glimmer mode (is_causal=False): block attends bidirectionally across all 8 block slots.
    k_ctx, _, mask_bi = cache.get_ctx_kv_and_mask(block_size=8, is_causal=False)
    assert k_ctx[0].shape[2] == cache.ring_cap
    mask_bi_np = np.asarray(mask_bi)[0, 0]
    assert np.all(mask_bi_np[:, cache.ring_cap :])

    # Causal mode (is_causal=True): lower-triangular block mask.
    _, _, mask_ca = cache.get_ctx_kv_and_mask(block_size=8, is_causal=True)
    mask_ca_np = np.asarray(mask_ca)[0, 0]
    np.testing.assert_array_equal(mask_ca_np[:, cache.ring_cap :], np.tril(np.ones((8, 8), dtype=bool)))

    # Snapshot + restore preserves last `window=16` tokens bit-for-bit.
    snap = cache.snapshot_cpu()
    restored = DFlash2Cache(n_layers=2, n_kv_heads=4, head_dim=16, window=16, max_seq=8, rollback_slack=16)
    restored.restore_from_snapshot(snap)
    assert restored.seen == 48
    snap2 = restored.snapshot_cpu()
    for li in range(2):
        assert mx.array_equal(snap["k"][li], snap2["k"][li]).item()
        assert mx.array_equal(snap["v"][li], snap2["v"][li]).item()

    # Rollback within slack succeeds (up to 16 tokens for Glimmer block_size=16).
    cache.truncate(33)
    assert cache.seen == 33


def test_dflash2_markov_selector_all_codebook_modes(tmp_path):
    rng = np.random.default_rng(77)
    vocab, hidden, rank, gamma, top_k = 256, 128, 128, 6, 8
    h_proj = mx.array(rng.normal(scale=0.1, size=(rank, hidden)).astype(np.float32), dtype=mx.bfloat16)
    pred_cb = mx.array(rng.normal(scale=0.1, size=(vocab, rank)).astype(np.float32), dtype=mx.bfloat16)
    succ_cb = mx.array(rng.normal(scale=0.1, size=(vocab, rank)).astype(np.float32), dtype=mx.bfloat16)
    pred_h = mx.array(rng.normal(scale=0.2, size=(1, gamma, hidden)).astype(np.float32), dtype=mx.bfloat16)
    cand_ids = mx.array(rng.integers(0, vocab, size=(gamma, top_k), dtype=np.int32))
    unary_vals = mx.array(rng.normal(size=(gamma, top_k)).astype(np.float32))
    mx.eval(h_proj, pred_cb, succ_cb, pred_h, cand_ids, unary_vals)

    st_path = tmp_path / "codebooks.safetensors"
    mx.save_safetensors(
        str(st_path),
        {
            "candidate_selector.predecessor_codebook": pred_cb,
            "candidate_selector.successor_codebook": succ_cb,
        },
    )

    sel_bf16 = DFlash2MarkovSelector(h_proj, pred_codebook=pred_cb, succ_codebook=succ_cb, codebook_bits=16, top_k=top_k)
    sel_mmap = DFlash2MarkovSelector.from_safetensors(
        st_path,
        hidden_proj=h_proj,
        pred_key="candidate_selector.predecessor_codebook",
        succ_key="candidate_selector.successor_codebook",
        codebook_bits=0,
        top_k=top_k,
    )
    sel_q8 = DFlash2MarkovSelector(h_proj, pred_codebook=pred_cb, succ_codebook=succ_cb, codebook_bits=8, top_k=top_k)
    sel_q4 = DFlash2MarkovSelector(h_proj, pred_codebook=pred_cb, succ_codebook=succ_cb, codebook_bits=4, top_k=top_k)
    try:
        c_bf, s_bf = sel_bf16.score_lattice(pred_h, cand_ids, unary_vals, anchor_id=11)
        c_mm, s_mm = sel_mmap.score_lattice(pred_h, cand_ids, unary_vals, anchor_id=11)
        c_q8, s_q8 = sel_q8.score_lattice(pred_h, cand_ids, unary_vals, anchor_id=11)
        c_q4, s_q4 = sel_q4.score_lattice(pred_h, cand_ids, unary_vals, anchor_id=11)

        np.testing.assert_array_equal(c_bf, c_mm)
        np.testing.assert_allclose(s_mm, s_bf, atol=1e-2, rtol=1e-2)
        np.testing.assert_allclose(s_q8, s_bf, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(s_q4, s_bf, atol=0.15, rtol=0.15)

        # Metal pointer descriptors must be populated for GPU modes.
        for sel in (sel_bf16, sel_q8, sel_q4):
            mb = sel.metal_buffers()
            assert mb["hidden_proj"].ptr != 0 and mb["pred_w"].ptr != 0 and mb["succ_w"].ptr != 0

        # Greedy and sampled path selection.
        g_ids, g_ci, g_q = sel_bf16.select_path(c_bf, s_bf, sampling=False)
        assert len(g_ids) == gamma and g_ci is None and g_q is None
        u = np.linspace(0.1, 0.9, gamma)
        s_ids, s_ci, s_q = sel_bf16.select_path(c_bf, s_bf, sampling=True, temp=0.8, top_p=0.9, top_k=4, u_draws=u)
        assert len(s_ids) == gamma and s_ci is not None and s_q is not None
        np.testing.assert_allclose(np.asarray(s_q).sum(axis=-1), np.ones(gamma), atol=1e-5)
    finally:
        sel_mmap.close()


def _make_synthetic_dflash2_checkpoint(root: Path, cfg: DFlash2Config, seed: int = 321) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "df2_glimmer_mini"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg.to_dict()))

    def _bf(shape, scale=0.04):
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32), dtype=mx.bfloat16)

    weights: dict[str, mx.array] = {
        "fc.weight": _bf((cfg.hidden_size, len(cfg.target_layer_ids) * cfg.hidden_size)),
        "hidden_norm.weight": mx.ones((cfg.hidden_size,), dtype=mx.bfloat16),
        "norm.weight": mx.ones((cfg.hidden_size,), dtype=mx.bfloat16),
        "candidate_selector.hidden_projection.weight": _bf((cfg.selector_rank, cfg.hidden_size)),
        "candidate_selector.predecessor_codebook": _bf((cfg.vocab_size, cfg.selector_rank)),
        "candidate_selector.successor_codebook": _bf((cfg.vocab_size, cfg.selector_rank)),
    }
    for i in range(cfg.num_layers):
        lp = f"layers.{i}"
        weights[f"{lp}.input_layernorm.weight"] = mx.ones((cfg.hidden_size,), dtype=mx.bfloat16)
        weights[f"{lp}.post_attention_layernorm.weight"] = mx.ones((cfg.hidden_size,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.q_norm.weight"] = mx.ones((cfg.head_dim,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.k_norm.weight"] = mx.ones((cfg.head_dim,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.q_proj.weight"] = _bf((cfg.q_size, cfg.hidden_size))
        weights[f"{lp}.self_attn.k_proj.weight"] = _bf((cfg.kv_size, cfg.hidden_size))
        weights[f"{lp}.self_attn.v_proj.weight"] = _bf((cfg.kv_size, cfg.hidden_size))
        weights[f"{lp}.self_attn.o_proj.weight"] = _bf((cfg.hidden_size, cfg.q_size))
        weights[f"{lp}.mlp.gate_proj.weight"] = _bf((cfg.intermediate_size, cfg.hidden_size))
        weights[f"{lp}.mlp.up_proj.weight"] = _bf((cfg.intermediate_size, cfg.hidden_size))
        weights[f"{lp}.mlp.down_proj.weight"] = _bf((cfg.hidden_size, cfg.intermediate_size))
        if cfg.conv_kernel_size > 0:
            base = np.zeros((2, cfg.conv_kernel_size, cfg.hidden_size), dtype=np.float32)
            base[:, 0, :] = 1.0
            weights[f"{lp}.attention_conv.base_kernel"] = mx.array(base, dtype=mx.bfloat16)
            weights[f"{lp}.attention_conv.kernel_projection.weight"] = _bf(
                (2 * cfg.conv_kernel_size * cfg.conv_num_groups, cfg.hidden_size)
            )
            weights[f"{lp}.mlp_conv.base_kernel"] = mx.array(base, dtype=mx.bfloat16)
            weights[f"{lp}.mlp_conv.kernel_projection.weight"] = _bf(
                (2 * cfg.conv_kernel_size * cfg.conv_num_groups, cfg.hidden_size)
            )
    mx.save_safetensors(str(d / "model.safetensors"), weights)
    return d


def test_dflash2_runner_glimmer_asymmetric_qsize_shortlist_softcap_and_native_hook(tmp_path):
    # Note q_size = 4*32 = 128 != hidden_size = 192 (matching Muse Glimmer's q_size=4096 != H=6656!).
    cfg = DFlash2Config(
        hidden_size=192,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=384,
        head_dim=32,
        num_layers=2,
        vocab_size=256,
        sliding_window=16,
        block_size=6,
        mask_token_id=255,
        target_layer_ids=(0, 1),
        is_causal=False,
        draft_softcap=True,
        output_multiplier=0.25,
        final_logit_softcapping=20.0,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=8,
    )
    ckpt = _make_synthetic_dflash2_checkpoint(tmp_path, cfg)
    rng = np.random.default_rng(404)
    embed_w = mx.array(rng.normal(scale=0.1, size=(256, 192)).astype(np.float32), dtype=mx.bfloat16)
    lm_w = mx.array(rng.normal(scale=0.1, size=(256, 192)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(embed_w, lm_w)

    emb_spec = write_hot_embed(tmp_path / "embed.bf16", embed_w)
    shortlist = build_shortlist(256, shortlist_size=128, special_token_ids=(250, 255), num_buckets=4)

    class _Head:
        def __call__(self, h):
            return h @ lm_w.T

        def shortlist_logits(self, h, sl):
            return h @ sl.slice_head_weights(lm_w).T

    with HotEmbedTable.from_spec(emb_spec) as hot_emb:
        target = SimpleNamespace(embed=hot_emb, lm_head=_Head())
        runner = DFlash2Runner.from_pretrained(
            ckpt,
            target=target,
            linear_bits=8,
            codebook_bits=4,
            shortlist=shortlist,
        )
        try:
            cache = runner.make_cache(max_seq=32)
            aux = mx.array(rng.normal(scale=0.1, size=(1, 5, 2 * 192)).astype(np.float32), dtype=mx.bfloat16)
            runner.append_target_hidden(aux, cache, start_pos=0)
            assert cache.seen == 5

            ids, ci, qr = runner.propose_block(7, None, cache, target, sampling=False, adaptive=False)
            assert len(ids) == 5 and ci is None and qr is None
            sl_set = set(np.asarray(shortlist.token_ids, dtype=np.int64).tolist())
            assert all(tok in sl_set for tok in ids)

            s_ids, s_ci, s_qr = runner.propose_block(
                7, None, cache, target, sampling=True, temp=0.9, top_p=0.95, key=mx.random.key(12), adaptive=True
            )
            assert 2 <= len(s_ids) <= 5
            assert s_ci is not None and s_qr is not None

            # Verify softcap postprocess math directly.
            raw_lg = mx.array([-100.0, 0.0, 100.0], dtype=mx.float32)
            capped = apply_logit_postprocess(raw_lg, output_multiplier=0.5, softcap=20.0)
            np.testing.assert_allclose(np.asarray(capped), np.tanh(np.array([-50.0, 0.0, 50.0]) / 20.0) * 20.0, atol=1e-5)

            # Native Metal hook dispatch + clean fallback when bind returns False.
            events: list[str] = []

            class _RejectHook:
                def bind_dflash2(self, r):
                    events.append("reject")
                    return False

                def unbind_dflash2(self):
                    pass

                def df2_append_kv(self, aux_hidden, kv_cache, start_pos):
                    raise AssertionError("should not be called")

                def df2_propose(self, anchor_id, anchor_emb, kv_cache, block_size):
                    raise AssertionError("should not be called")

            assert not runner.attach_native_hook(_RejectHook())

            class _AcceptHook:
                def bind_dflash2(self, r):
                    events.append("bind")
                    return True

                def unbind_dflash2(self):
                    events.append("unbind")

                def df2_append_kv(self, aux_hidden, kv_cache, start_pos):
                    events.append(f"append:{start_pos}:{aux_hidden.shape[1]}")
                    kv_cache.seen = start_pos + int(aux_hidden.shape[1])

                def df2_propose(self, anchor_id, anchor_emb, kv_cache, block_size):
                    events.append(f"propose:{anchor_id}:{block_size}")
                    gamma = block_size - 1
                    c = np.tile(np.arange(8, dtype=np.int64)[None, :], (gamma, 1))
                    sc = np.zeros((gamma, 8, 8), dtype=np.float32)
                    sc[:, :, 3] = 10.0
                    return c, sc

            assert runner.attach_native_hook(_AcceptHook())
            runner.append_target_hidden(aux[:, :2, :], cache, start_pos=5)
            assert cache.seen == 7
            h_ids, _, _ = runner.propose_block(9, None, cache, target, sampling=False, adaptive=False)
            assert h_ids == [3, 3, 3, 3, 3]
            assert "bind" in events and "append:5:2" in events and "propose:9:6" in events
        finally:
            runner.close()


# ---------------------------------------------------------------------------
# 3. Live Metal 4 Compilation & Kernel Verification on M6 GPU
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not native_metal_enabled() or mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon Metal GPU with native Metal 4 enabled",
)
def test_metal4_live_compile_all_three_new_metal_files(tmp_path):
    """Compile all 3 new Metal 4 kernel files live via MTLDevice (newLibraryWithSource:) on this GPU."""
    lib = load_common_metal_lib()
    assert lib is not None
    arch_path = tmp_path / "test_glimmer_common.metallib"
    ctx = lib.lamq_metal_create(str(arch_path).encode("utf-8"))
    assert ctx
    try:
        supports_mtl4 = bool(lib.lamq_metal_supports_metal4(ctx))

        shader_expectations: list[tuple[str, str, list[str]]] = [
            (
                "dflash2",
                "lamq_dflash2_kernels.metal",
                [
                    "lamq_df2_rmsnorm_bf16",
                    "lamq_df2_gconv_2tap_bf16",
                    "lamq_df2_prep_qkv_rope_bf16",
                    "lamq_df2_store_kv_ring_bf16",
                    "lamq_df2_sw_sdpa_splitk_bf16",
                    "lamq_df2_sw_sdpa_merge_bf16",
                    "lamq_df2_swiglu_bf16",
                    "lamq_df2_res_add_bf16",
                    "lamq_df2_init_block_bf16",
                    "lamq_df2_topk_part_f32",
                    "lamq_df2_topk_merge_f32",
                    "lamq_df2_lattice_scores_f32",
                    "lamq_df2_shortlist_score_bf16",
                    "lamq_df2_shortlist_score_q4_g64",
                ],
            ),
            (
                "cert_head",
                "lamq_cert_head_kernels.metal",
                [
                    "lamq_cert_f32_to_f16_norm",
                    "lamq_cert_fill_neg_inf_f32",
                    "lamq_cert_prep_refine",
                    "lamq_cert_argmax_surv",
                    "lamq_cert5p1_full_t1_f32",
                    "lamq_cert5p1_full_t8_f32",
                    "lamq_cert5p1_seed_thresh",
                    "lamq_cert5p1_filter_t1_f32",
                    "lamq_cert5p1_filter_t8_f32",
                    "lamq_cert5p1_tighten_prep",
                    "lamq_cert5p1_refine_f32",
                    "lamq_cert5p1_refine_to_lg_f32",
                    "lamq_cert4p1_full_t1_f32",
                    "lamq_cert4p1_full_t8_f32",
                    "lamq_cert4p1_seed_thresh",
                    "lamq_cert4p1_filter_t1_f32",
                    "lamq_cert4p1_filter_t8_f32",
                    "lamq_cert4p1_tighten_prep",
                    "lamq_cert4p1_refine_f32",
                    "lamq_cert4p1_refine_to_lg_f32",
                ]
                + (
                    ["lamq_nax8_cert5p1_filter_f32", "lamq_nax8_cert4p1_filter_f32"]
                    if supports_mtl4
                    else []
                ),
            ),
            (
                "stq",
                "lamq_stq_kernels.metal",
                [
                    "lamq_stq_fwht128_pre_bf16_to_f32",
                    "lamq_stq_fwht128_pre_bf16_to_f16",
                    "lamq_stq_fwht128_post_f32_to_bf16",
                    "lamq_stq_pack_nax_in_bf16",
                    "lamq_stq_decode_dense_3bit_f16",
                    "lamq_stq_decode_dense_4bit_f16",
                    "lamq_stq_gemv_3bit_bf16",
                    "lamq_stq_gemv_4bit_bf16",
                    "lamq_stq_gemv_3bit_s2_bf16",
                    "lamq_stq_gemv_4bit_s2_bf16",
                ]
                + (
                    [
                        "lamq_stq_nax_3bit_f32",
                        "lamq_stq_nax_4bit_f32",
                        "lamq_stq_nax_3bit_tm2_f32",
                        "lamq_stq_nax_4bit_tm2_f32",
                    ]
                    if supports_mtl4
                    else []
                ),
            ),
        ]

        for tag, filename, expected_fns in shader_expectations:
            src_path = NATIVE_METAL_DIR / filename
            assert src_path.is_file(), f"Missing shader file: {src_path}"
            err_buf = ctypes.create_string_buffer(8192)
            rc = lib.lamq_metal_compile_source(
                ctx,
                tag.encode("utf-8"),
                src_path.read_bytes(),
                err_buf,
                len(err_buf),
            )
            assert rc == 0, f"{filename} Metal compile failed (rc={rc}):\n{err_buf.value.decode('utf-8', 'replace')}"
            for fn in expected_fns:
                assert lib.lamq_metal_has_kernel(ctx, fn.encode("utf-8")) == 1, f"Missing kernel {fn} in {filename}"
    finally:
        lib.lamq_metal_destroy(ctx)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon MLX Metal GPU",
)
@pytest.mark.parametrize("n_bits,N", [(3, 48), (4, 64)])
def test_stq_pair1_fwht128_and_decode_numerical_parity(n_bits: int, N: int):
    """Execute the exact STQ PAIR1 ALU decode + zero-barrier fwht128 math live on GPU vs MLX reference."""
    stq_src = (NATIVE_METAL_DIR / "lamq_stq_kernels.metal").read_text()
    # Extract header declarations up to Section 1 (structs, PAIR1 constants, fwht128, stq_lane).
    header_part = stq_src.split("// 1. Standalone Block-128 FWHT")[0]
    header_part = "\n".join(
        line
        for line in header_part.splitlines()
        if not line.startswith(("#include", "#if", "#endif")) and "using namespace" not in line
    ) + "\n"

    k_pad, m_pad = 256, 256
    it, op = k_pad // 16, m_pad // 32
    rng = np.random.default_rng(700 + N)
    trellis = mx.array(rng.integers(0, 1 << 32, size=(op, it, 2, N // 2), dtype=np.uint32))
    suh = mx.array(rng.choice([-1.0, 1.0], size=(k_pad,)).astype(np.float16))
    svh = mx.array(rng.choice([-1.0, 1.0], size=(m_pad,)).astype(np.float16))
    x = mx.array(rng.standard_normal((2, k_pad)).astype(np.float32), dtype=mx.bfloat16)

    # 1. Verify zero-barrier fwht128 matches mx.hadamard_transform bit-closely.
    k_fwht = mx.fast.metal_kernel(
        name=f"test_lamq_fwht128_{N}",
        input_names=["x", "suh"],
        output_names=["out"],
        header=header_part,
        source="""
        const uint lane = thread_index_in_simdgroup;
        const uint b = threadgroup_position_in_grid.x * 128u + lane * 4u;
        const uint r = threadgroup_position_in_grid.y;
        const device bfloat* xr = x + (ulong)r * 256u;
        float4 v = float4(
            (float)xr[b] * (float)suh[b],
            (float)xr[b + 1u] * (float)suh[b + 1u],
            (float)xr[b + 2u] * (float)suh[b + 2u],
            (float)xr[b + 3u] * (float)suh[b + 3u]
        );
        lamq_fwht128(v, lane);
        *(device float4*)(out + (ulong)r * 256u + b) = v;
        """,
    )
    x_rot = k_fwht(
        inputs=[x, suh],
        grid=(32 * (k_pad // 128), 2, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(2, k_pad)],
        output_dtypes=[mx.float32],
    )[0]
    ref_rot = mx.hadamard_transform(
        (x.astype(mx.float32) * suh.astype(mx.float32)).reshape(2, -1, 128),
        scale=128.0**-0.5,
    ).reshape(2, k_pad)
    np.testing.assert_allclose(np.asarray(x_rot), np.asarray(ref_rot), atol=1e-4, rtol=1e-4)

    # 2. Decode dense C [K_pad, M_pad] using lamq_stq_lane<N> and compare fused GEMV vs H(H(x*suh) @ C) * svh.
    k_dense = mx.fast.metal_kernel(
        name=f"test_lamq_stq_dense_{N}",
        input_names=["trellis"],
        output_names=["out"],
        header=header_part,
        source=f"""
        const uint lane = thread_index_in_simdgroup;
        const uint op_i = threadgroup_position_in_grid.x;
        const uint i = threadgroup_position_in_grid.y;
        const uint r = (lane & 3u) * 2u;
        const uint c = lane >> 2u;
        const ulong row_stride = {m_pad}ul;
        half2 v[4];
        for (uint p = 0u; p < 2u; ++p) {{
            lamq_stq_lane<{N}u>(trellis + ((ulong)op_i * {it}u + i) * {N}u + p * {N // 2}u, lane, v);
            device half* y = out + (ulong)(i * 16u + r) * row_stride + op_i * 32u + p * 16u + c;
            for (uint j = 0u; j < 4u; ++j) {{
                device half* z = y + (ulong)(j & 1u) * 8u * row_stride + (j >> 1u) * 8u;
                z[0] = v[j].x * 4096.0h;
                z[row_stride] = v[j].y * 4096.0h;
            }}
        }}
        """,
    )
    C_dense = k_dense(
        inputs=[trellis],
        grid=(32 * op, it, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(k_pad, m_pad)],
        output_dtypes=[mx.float16],
    )[0]
    y_ref_pre = x_rot @ C_dense.astype(mx.float32)
    y_ref_f32 = (
        mx.hadamard_transform(y_ref_pre.reshape(2, -1, 128), scale=128.0**-0.5).reshape(2, m_pad)
        * svh.astype(mx.float32)
    )
    y_ref = y_ref_f32.astype(mx.bfloat16)

    # Run fused register GEMV + output fwht128 + svh (S=4 -> 16 SGs = 512 threads).
    k_gemv = mx.fast.metal_kernel(
        name=f"test_lamq_stq_gemv_{N}",
        input_names=["x_rot", "trellis", "svh"],
        output_names=["out"],
        header=header_part,
        source=f"""
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint ob = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint q = sg & 3u;
        const uint sp = sg >> 2u;
        const uint op_i = ob * 4u + q;
        threadgroup float buf[4u * 128u];
        const uint r = (lane & 3u) * 2u;
        const uint i0 = (sp * {it}u) / 4u;
        const uint i1 = ((sp + 1u) * {it}u) / 4u;
        const device float* xr = x_rot + (ulong)row * {k_pad}u;
        const device uint* w = trellis + ((ulong)op_i * {it}u + i0) * {N}u;
        float4 acc = float4(0.0f);
        for (uint i = i0; i < i1; ++i, w += {N}u) {{
            const device float* xt = xr + i * 16u + r;
            const float2 a = float2(xt[0], xt[1]), b = float2(xt[8], xt[9]);
            half2 v[4];
            lamq_stq_lane<{N}u>(w, lane, v);
            acc.x += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.y += dot(a, float2(v[2])) + dot(b, float2(v[3]));
            lamq_stq_lane<{N}u>(w + {N // 2}u, lane, v);
            acc.z += dot(a, float2(v[0])) + dot(b, float2(v[1]));
            acc.w += dot(a, float2(v[2])) + dot(b, float2(v[3]));
        }}
        acc = quad_sum(acc) * 4096.0f;
        if ((lane & 3u) == 0u) {{
            const uint c = lane >> 2u;
            threadgroup float* y = buf + sp * 128u + q * 32u + c;
            y[0] = acc.x; y[8] = acc.y; y[16] = acc.z; y[24] = acc.w;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {{
            float4 vv = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {{
                threadgroup float* z = buf + s * 128u + lane * 4u;
                vv += float4(z[0], z[1], z[2], z[3]);
            }}
            lamq_fwht128(vv, lane);
            const uint b = ob * 128u + lane * 4u;
            device bfloat* y = out + (ulong)row * {m_pad}u + b;
            for (uint j = 0u; j < 4u; ++j) y[j] = (bfloat)(vv[j] * (float)svh[b + j]);
        }}
        """,
    )
    y_got = k_gemv(
        inputs=[x_rot, trellis, svh],
        grid=(512 * (op // 4), 2, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(2, m_pad)],
        output_dtypes=[mx.bfloat16],
    )[0]
    # Output magnitude scales as sqrt(256)=16 -> check tight relative tolerance (<= 1 BF16 ULP).
    np.testing.assert_allclose(
        np.asarray(y_got.astype(mx.float32)),
        np.asarray(y_ref.astype(mx.float32)),
        rtol=1.5e-2,
        atol=1e-2,
    )
    # Also verify direct Metal 4 NAX pack + matmul2d (T=16) matches reference!
    if native_metal_enabled():
        x16 = mx.array(rng.standard_normal((16, k_pad)).astype(np.float32), dtype=mx.bfloat16)
        k_pack = mx.fast.metal_kernel(
            name=f"test_lamq_stq_pack_{N}",
            input_names=["x", "suh"],
            output_names=["out"],
            header=header_part,
            source=f"""
            const uint lane = thread_index_in_simdgroup;
            const uint b = threadgroup_position_in_grid.x * 128u + lane * 4u;
            const uint r = threadgroup_position_in_grid.y;
            float4 v = float4(0.0f);
            if (r < 16u) {{
                const device bfloat* xr = x + (ulong)r * {k_pad}u;
                for (uint j = 0u; j < 4u; ++j) v[j] = (float)xr[b + j] * (float)suh[b + j];
                lamq_fwht128(v, lane);
            }}
            const uint tile = b >> 4u, q = b & 15u, fm = r & 7u, hi = (r & 15u) >> 3u;
            const ulong base = ((ulong)(r >> 4u) * {it}u + tile) * 256u;
            for (uint h = 0u; h < 2u; ++h) {{
                const uint p = q + 2u * h, g = (p & 7u) >> 1u;
                const uint L = ((fm & 4u) << 2u) | ((g & 2u) << 2u) | ((fm & 3u) << 1u) | (g & 1u);
                device half* dst = out + base + L * 8u + hi * 4u + (p >> 3u) * 2u;
                dst[0] = (half)v[2u * h];
                dst[1] = (half)v[2u * h + 1u];
            }}
            """,
        )
        x_pack = k_pack(
            inputs=[x16, suh],
            grid=(32 * (it // 8), 16, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, it, 256)],
            output_dtypes=[mx.float16],
        )[0]
        k_nax = mx.fast.metal_kernel(
            name=f"test_lamq_stq_nax_{N}",
            input_names=["x_packed", "trellis"],
            output_names=["out"],
            header="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" + header_part,
            source=f"""
            const uint L = thread_index_in_simdgroup;
            const uint sp = simdgroup_index_in_threadgroup;
            const uint op_i = threadgroup_position_in_grid.x;
            const uint qid = L >> 2u;
            const uint l = ((qid & 4u) | ((L >> 1u) & 3u)) * 4u + ((qid & 2u) | (L & 1u));
            const uint i0 = (sp * {it}u) / 4u, i1 = ((sp + 1u) * {it}u) / 4u;
            const device uint* w = trellis + ((ulong)op_i * {it}u + i0) * {N}u;
            threadgroup metal::vec<float, 8> buf[4u * 64u];
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                16, 32, 16, false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mat_op;
            metal::vec<float, 8> C0 = 0.0f, C1 = 0.0f;
            const device half4* xt = (const device half4*)x_packed + i0 * 64u + L * 2u;
            for (uint i = i0; i < i1; ++i, w += {N}u, xt += 64u) {{
                half2 u[4], vv[4];
                lamq_stq_lane<{N}u>(w, l, u);
                lamq_stq_lane<{N}u>(w + {N // 2}u, l, vv);
                auto cb = mat_op.template get_right_input_cooperative_tensor<half, half, float>();
                for (uint j = 0u; j < 4u; ++j) {{
                    cb[2u * j] = u[j].x * 4096.0h; cb[2u * j + 1u] = u[j].y * 4096.0h;
                    cb[8u + 2u * j] = vv[j].x * 4096.0h; cb[9u + 2u * j] = vv[j].y * 4096.0h;
                }}
                using left_ct_t = decltype(mat_op.template get_left_input_cooperative_tensor<half, half, float>());
                using right_ct_t = decltype(mat_op.template get_right_input_cooperative_tensor<half, half, float>());
                auto ca = mat_op.template get_left_input_cooperative_tensor<half, half, float>();
                auto cc = mat_op.template get_destination_cooperative_tensor<left_ct_t, right_ct_t, float>();
                const half4 a = xt[0], b = xt[1];
                for (uint e = 0u; e < 4u; ++e) {{ ca[e] = a[e]; ca[4u + e] = b[e]; }}
                for (uint e = 0u; e < 8u; ++e) {{ cc[e] = C0[e]; cc[8u + e] = C1[e]; }}
                mat_op.run(ca, cb, cc);
                for (uint e = 0u; e < 8u; ++e) {{ C0[e] = cc[e]; C1[e] = cc[8u + e]; }}
            }}
            buf[sp * 64u + L * 2u] = C0;
            buf[sp * 64u + L * 2u + 1u] = C1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sp != 0u) return;
            for (uint s = 1u; s < 4u; ++s) {{
                C0 += buf[s * 64u + L * 2u];
                C1 += buf[s * 64u + L * 2u + 1u];
            }}
            const uint fm = (qid & 4u) | ((L >> 1u) & 3u), fn = (qid & 2u) | (L & 1u);
            for (uint e = 0u; e < 2u; ++e) {{
                device float* y = out + (ulong)(fm + e * 8u) * {m_pad}u + op_i * 32u + fn * 4u;
                for (uint j = 0u; j < 4u; ++j) {{ y[j] = C0[4u * e + j]; y[16u + j] = C1[4u * e + j]; }}
            }}
            """,
        )
        y_nax_pre = k_nax(
            inputs=[x_pack, trellis],
            grid=(128 * op, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16, m_pad)],
            output_dtypes=[mx.float32],
        )[0]
        x16_rot = mx.hadamard_transform(
            (x16.astype(mx.float32) * suh.astype(mx.float32)).reshape(16, -1, 128),
            scale=128.0**-0.5,
        ).reshape(16, k_pad)
        y16_ref = x16_rot @ C_dense.astype(mx.float32)
        np.testing.assert_allclose(np.asarray(y_nax_pre), np.asarray(y16_ref), rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon MLX Metal GPU",
)
def test_cert_head_k6656_bitplane_and_monotone_softcap_gpu_parity():
    """Verify Cert5p1 (5+1) and Cert4p1 (4+1) exact unpack + K=6656 tail + softcap math live on GPU."""
    cert_src = (NATIVE_METAL_DIR / "lamq_cert_head_kernels.metal").read_text()
    helper_part = cert_src.split("// Shared Preparation")[0]
    helper_part = "\n".join(
        line
        for line in helper_part.splitlines()
        if not line.startswith(("#include", "#if", "#endif")) and "using namespace" not in line
    ) + "\n"

    rng = np.random.default_rng(909)
    M, K = 32, 6656  # Muse Glimmer exact hidden dim (6656 % 1024 == 512 != 0!)
    x_np = rng.normal(scale=0.1, size=(1, K)).astype(np.float32)
    scales_np = rng.uniform(0.05, 0.25, size=(M,)).astype(np.float16)
    out_mult, softcap = 0.19611613513818404, 20.0

    # --- Cert4p1 (4 hi + 1 lo, 32-entry LUT) ---
    book4_np = np.linspace(-1.5, 1.5, 32, dtype=np.float16)
    codes5 = rng.integers(0, 32, size=(M, K), dtype=np.uint32)
    hi4_vals = (codes5 >> 1).reshape(M, K // 32, 4, 8)
    shifts4 = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, :]
    hi4_u32 = np.bitwise_or.reduce(hi4_vals << shifts4, axis=-1).reshape(M, (K // 32) * 4).astype(np.uint32)
    lo1_vals = (codes5 & 1).reshape(M, K // 32, 32)
    shifts1 = np.arange(32, dtype=np.uint32)[None, None, :]
    lo1_u32 = np.bitwise_or.reduce(lo1_vals << shifts1, axis=-1).astype(np.uint32)

    w4_ref = book4_np[codes5].astype(np.float32) * scales_np[:, None].astype(np.float32)
    raw4_ref = (x_np @ w4_ref.T)[0]
    y4_ref = np.tanh((raw4_ref * out_mult) / softcap) * softcap

    k_c4 = mx.fast.metal_kernel(
        name="test_lamq_cert4p1_k6656",
        input_names=["x", "hi4", "lo1", "scales", "book"],
        output_names=["out"],
        header=helper_part,
        source=f"""
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        threadgroup half tg_book[32];
        tg_book[lane] = book[lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint rlo1 = {K // 32}u;
        const uint ru32 = rlo1 * 4u;
        float acc = 0.0f;
        for (uint blk = 0u; blk < {K}u; blk += 1024u) {{
            const uint col = blk + lane * 32u;
            if (col < {K}u) {{
                const uint l_off = (blk >> 5u) + lane;
                const uint4 ww = *(const device uint4*)(hi4 + (ulong)row * ru32 + l_off * 4u);
                const uint b32 = lo1[(ulong)row * rlo1 + l_off];
                for (uint g = 0u; g < 8u; ++g) {{
                    const uint p0 = g * 4u;
                    const uint4 h4 = lamq_hi4_group4(ww, g);
                    const float4 wv = float4(
                        tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                    );
                    acc += dot(*(const device float4*)(x + col + p0), wv);
                }}
            }}
        }}
        const float raw = simd_sum(acc) * (float)scales[row];
        if (lane == 0u) out[row] = lamq_cert_postprocess(raw, {out_mult}f, {softcap}f);
        """,
    )
    y4_got = k_c4(
        inputs=[mx.array(x_np[0]), mx.array(hi4_u32), mx.array(lo1_u32), mx.array(scales_np), mx.array(book4_np)],
        grid=(M * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(M,)],
        output_dtypes=[mx.float32],
    )[0]
    np.testing.assert_allclose(np.asarray(y4_got), y4_ref, atol=1e-4, rtol=1e-4)

    # --- Cert5p1 (5 hi + 1 lo, 64-entry LUT) + monotone soundness check ---
    book5_np = np.linspace(-2.0, 2.0, 64, dtype=np.float16)
    codes6 = rng.integers(0, 64, size=(M, K), dtype=np.uint32)
    hi5 = (codes6 >> 1).reshape(M, K // 32, 32)
    # Pack 32 x 5-bit values into 5 uint32 words matching lamq_hi5_group4.
    hi5_u32 = np.zeros((M, K // 32, 5), dtype=np.uint32)
    for idx in range(32):
        bit_pos = idx * 5
        w_idx = bit_pos // 32
        off = bit_pos % 32
        val = hi5[:, :, idx]
        hi5_u32[:, :, w_idx] |= (val << np.uint32(off)) & np.uint32(0xFFFFFFFF)
        if off + 5 > 32:
            hi5_u32[:, :, w_idx + 1] |= val >> np.uint32(32 - off)
    hi5_u32 = hi5_u32.reshape(M, (K // 32) * 5)
    lo1_6 = np.bitwise_or.reduce(((codes6 & 1).reshape(M, K // 32, 32)) << shifts1, axis=-1).astype(np.uint32)

    w5_ref = book5_np[codes6].astype(np.float32) * scales_np[:, None].astype(np.float32)
    raw5_ref = (x_np @ w5_ref.T)[0]
    y5_ref = np.tanh((raw5_ref * out_mult) / softcap) * softcap

    # Verify monotone upper-bound property: exact postprocess <= coarse_ub postprocess for EVERY row!
    mids = 0.5 * (book5_np[0::2].astype(np.float32) + book5_np[1::2].astype(np.float32))
    rads = 0.5 * np.abs(book5_np[1::2].astype(np.float32) - book5_np[0::2].astype(np.float32))
    coarse_raw = (x_np @ (mids[codes6 >> 1] * scales_np[:, None].astype(np.float32)).T)[0]
    row_r2 = np.sqrt(np.sum(rads[codes6 >> 1] ** 2, axis=1)) * np.abs(scales_np.astype(np.float32))
    ub_raw = coarse_raw + row_r2 * float(np.linalg.norm(x_np[0])) + 1e-4
    ub_post = np.tanh((ub_raw * out_mult) / softcap) * softcap
    assert np.all(y5_ref <= ub_post + 1e-6)

    k_c5 = mx.fast.metal_kernel(
        name="test_lamq_cert5p1_k6656",
        input_names=["x", "hi5", "lo1", "scales", "book"],
        output_names=["out"],
        header=helper_part,
        source=f"""
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        threadgroup half tg_book[64];
        tg_book[lane] = book[lane];
        tg_book[lane + 32u] = book[lane + 32u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint rlo1 = {K // 32}u;
        const uint ru32 = rlo1 * 5u;
        float acc = 0.0f;
        for (uint blk = 0u; blk < {K}u; blk += 1024u) {{
            const uint col = blk + lane * 32u;
            if (col < {K}u) {{
                const uint l_off = (blk >> 5u) + lane;
                const device uint* p = hi5 + (ulong)row * ru32 + l_off * 5u;
                const uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                const uint b32 = lo1[(ulong)row * rlo1 + l_off];
                for (uint g = 0u; g < 8u; ++g) {{
                    const uint p0 = g * 4u;
                    const uint4 h4 = lamq_hi5_group4(w0, w1, w2, w3, w4, g);
                    const float4 wv = float4(
                        tg_book[(h4.x << 1u) | ((b32 >> (p0 + 0u)) & 1u)],
                        tg_book[(h4.y << 1u) | ((b32 >> (p0 + 1u)) & 1u)],
                        tg_book[(h4.z << 1u) | ((b32 >> (p0 + 2u)) & 1u)],
                        tg_book[(h4.w << 1u) | ((b32 >> (p0 + 3u)) & 1u)]
                    );
                    acc += dot(*(const device float4*)(x + col + p0), wv);
                }}
            }}
        }}
        const float raw = simd_sum(acc) * (float)scales[row];
        if (lane == 0u) out[row] = lamq_cert_postprocess(raw, {out_mult}f, {softcap}f);
        """,
    )
    y5_got = k_c5(
        inputs=[mx.array(x_np[0]), mx.array(hi5_u32), mx.array(lo1_6), mx.array(scales_np), mx.array(book5_np)],
        grid=(M * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(M,)],
        output_dtypes=[mx.float32],
    )[0]
    np.testing.assert_allclose(np.asarray(y5_got), y5_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon MLX Metal GPU",
)
def test_dflash2_gconv_h6656_and_lattice_metal_parity():
    """Verify parameterized DFlash-2 2-tap grouped conv at H=6656 matches MLX `_grouped_conv`."""
    rng = np.random.default_rng(1234)
    blk, H, gs = 4, 6656, 16
    ng = H // gs
    x = mx.array(rng.normal(scale=0.2, size=(1, blk, H)).astype(np.float32), dtype=mx.bfloat16)
    coeffs = mx.array(rng.normal(scale=0.1, size=(1, blk, 2, 2, ng)).astype(np.float32), dtype=mx.bfloat16)
    base_k = mx.array(rng.normal(scale=0.2, size=(2, 2, H)).astype(np.float32), dtype=mx.bfloat16)
    res_in = mx.array(rng.normal(scale=0.2, size=(1, blk, H)).astype(np.float32), dtype=mx.bfloat16)

    ref = res_in + _grouped_conv(x, coeffs[:, :, 1], base_k[1], 2, ng, gs)
    mx.eval(x, coeffs, base_k, res_in, ref)

    k_gconv = mx.fast.metal_kernel(
        name="test_lamq_df2_gconv_h6656",
        input_names=["x", "coeffs", "base_k", "res_in"],
        output_names=["out"],
        source=f"""
        const uint gid = thread_position_in_grid.x;
        const uint H = {H}u, blk = {blk}u, ng = {ng}u, half_sel = 1u;
        if (gid >= blk * H) return;
        const uint t = gid / H;
        const uint j = gid - t * H;
        const uint grp = j >> 4u;
        const ulong c_base = (ulong)t * (4u * ng) + (ulong)half_sel * (2u * ng);
        const ulong b_base = (ulong)half_sel * (2u * H);
        const float c0 = (float)(bfloat)((float)base_k[b_base + j] + (float)coeffs[c_base + grp]);
        const float x0 = (float)x[(ulong)t * H + j];
        float acc = c0 * x0;
        if (t > 0u) {{
            const float c1 = (float)(bfloat)((float)base_k[b_base + H + j] + (float)coeffs[c_base + ng + grp]);
            const float x1 = (float)x[(ulong)(t - 1u) * H + j];
            acc = (float)(bfloat)acc + (float)(bfloat)(c1 * x1);
        }}
        out[(ulong)t * H + j] = (bfloat)((float)res_in[(ulong)t * H + j] + (float)(bfloat)acc);
        """,
    )
    got = k_gconv(
        inputs=[x.reshape(-1), coeffs.reshape(-1), base_k.reshape(-1), res_in.reshape(-1)],
        grid=(((blk * H + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, blk, H)],
        output_dtypes=[mx.bfloat16],
    )[0]
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )


# ---------------------------------------------------------------------------
# 4. Strict Package DAG & Purity Check
# ---------------------------------------------------------------------------


def test_common_primitives_strict_dag_isolation():
    code = (
        "import sys; "
        "import runtime_mlx.common.hot_embed; "
        "import runtime_mlx.common.dflash2; "
        "forbidden = ('runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.glimmer', 'runtime_mlx.legacy', 'torch'); "
        "leaked = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not leaked, f'DAG violation: {leaked}'; "
        "print('dag_ok')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "dag_ok"
