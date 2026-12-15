"""Unit and synthetic end-to-end tests for the Qwen4 MLX DFlash2 parallel drafter."""
from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx import cli
from runtime_mlx.common.speculative import verify_sampled_sparse_q
from runtime_mlx.qwen4 import codec
from runtime_mlx.qwen4.dflash2 import (
    QWEN4_DFLASH2_REPO,
    Qwen4DFlash2CacheMLX,
    Qwen4DFlash2MLX,
    _apply_nucleus_topk_np,
    _grouped_conv,
    _select_optimal_verify_len,
)
from runtime_mlx.service import ServiceConfig, build_serve_argv


def _write_synthetic_dflash2_dir(
    root,
    *,
    hidden_size: int = 128,
    inter_size: int = 256,
    vocab_size: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    target_layer_ids: tuple[int, ...] = (0, 1),
    block_size: int = 4,
    sliding_window: int = 16,
    selector_rank: int = 32,
    selector_top_k: int = 8,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    d = root / "dflash2_ckpt"
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "vocab_size": vocab_size,
        "draft_vocab_size": vocab_size,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000,
        "is_causal": True,
        "sliding_window": sliding_window,
        "block_size": block_size,
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": list(target_layer_ids),
            "mask_token_id": vocab_size - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    (d / "config.json").write_text(json.dumps(cfg))

    def _bf(shape, scale=0.05):
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32), dtype=mx.bfloat16)

    num_groups = hidden_size // 16
    weights = {
        "fc.weight": _bf((hidden_size, len(target_layer_ids) * hidden_size)),
        "hidden_norm.weight": mx.ones((hidden_size,), dtype=mx.bfloat16),
        "norm.weight": mx.ones((hidden_size,), dtype=mx.bfloat16),
        "candidate_selector.hidden_projection.weight": _bf((selector_rank, hidden_size)),
        "candidate_selector.predecessor_codebook": _bf((vocab_size, selector_rank)),
        "candidate_selector.successor_codebook": _bf((vocab_size, selector_rank)),
    }
    q_size = n_heads * head_dim
    kv_size = n_kv_heads * head_dim
    for i in range(n_layers):
        lp = f"layers.{i}"
        base = np.zeros((2, 2, hidden_size), dtype=np.float32)
        base[:, 0, :] = 1.0
        base[:, 1, :] = rng.normal(0.0, 0.05, size=(2, hidden_size)).astype(np.float32)
        weights[f"{lp}.input_layernorm.weight"] = mx.ones((hidden_size,), dtype=mx.bfloat16)
        weights[f"{lp}.post_attention_layernorm.weight"] = mx.ones((hidden_size,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.q_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.k_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.q_proj.weight"] = _bf((q_size, hidden_size))
        weights[f"{lp}.self_attn.k_proj.weight"] = _bf((kv_size, hidden_size))
        weights[f"{lp}.self_attn.v_proj.weight"] = _bf((kv_size, hidden_size))
        weights[f"{lp}.self_attn.o_proj.weight"] = _bf((hidden_size, q_size))
        weights[f"{lp}.mlp.gate_proj.weight"] = _bf((inter_size, hidden_size))
        weights[f"{lp}.mlp.up_proj.weight"] = _bf((inter_size, hidden_size))
        weights[f"{lp}.mlp.down_proj.weight"] = _bf((hidden_size, inter_size))
        weights[f"{lp}.attention_conv.base_kernel"] = mx.array(base, dtype=mx.bfloat16)
        weights[f"{lp}.attention_conv.kernel_projection.weight"] = _bf((4 * num_groups, hidden_size))
        weights[f"{lp}.mlp_conv.base_kernel"] = mx.array(base, dtype=mx.bfloat16)
        weights[f"{lp}.mlp_conv.kernel_projection.weight"] = _bf((4 * num_groups, hidden_size))

    mx.save_safetensors(str(d / "model.safetensors"), weights)
    return d


def test_dflash2_format_detection_and_source_resolution(tmp_path):
    d = _write_synthetic_dflash2_dir(tmp_path)
    assert codec.qwen4_drafter_format(d) == "qwen4-dflash2-1"

    target = SimpleNamespace(is_split=False, packed_dir=tmp_path, manifest={"mtp_repo": codec.QWEN4_MTP_REPO})
    assert codec.qwen4_drafter_source("dflash2", target) == QWEN4_DFLASH2_REPO
    assert codec.qwen4_drafter_source(QWEN4_DFLASH2_REPO, target) == QWEN4_DFLASH2_REPO


def test_grouped_conv_2tap_matches_numpy_reference():
    rng = np.random.default_rng(7)
    b, t, ng, gs = 1, 8, 8, 16
    h = ng * gs
    x_np = rng.normal(size=(b, t, h)).astype(np.float32)
    delta_np = rng.normal(scale=0.1, size=(b, t, 2, ng)).astype(np.float32)
    base_np = rng.normal(scale=0.2, size=(2, h)).astype(np.float32)

    got = np.asarray(
        _grouped_conv(mx.array(x_np), mx.array(delta_np), mx.array(base_np), 2, ng, gs)
    )
    # Exact SGLang _grouped_conv reference.
    blk = x_np.reshape(b, t, ng, gs)
    coeff = base_np.reshape(1, 1, 2, ng, gs) + delta_np[..., None]
    ref = coeff[:, :, 0] * blk
    shifted = np.concatenate([np.zeros((b, 1, ng, gs), dtype=np.float32), blk[:, :-1]], axis=1)
    ref = (ref + coeff[:, :, 1] * shifted).reshape(b, t, h)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_dflash2_ring_cache_wrap_mask_and_snapshot_round_trip():
    cache = Qwen4DFlash2CacheMLX(n_layers=2, n_kv_heads=2, head_dim=8, window=16, max_seq=8)
    rng = np.random.default_rng(99)

    # Append 40 tokens in chunks to wrap the 32-slot ring (window=16 + slack=16).
    all_k = [rng.normal(size=(1, 2, 40, 8)).astype(np.float32) for _ in range(2)]
    all_v = [rng.normal(size=(1, 2, 40, 8)).astype(np.float32) for _ in range(2)]
    pos = 0
    for step in (5, 7, 11, 9, 8):
        ks = [mx.array(all_k[li][:, :, pos : pos + step], dtype=mx.bfloat16) for li in range(2)]
        vs = [mx.array(all_v[li][:, :, pos : pos + step], dtype=mx.bfloat16) for li in range(2)]
        cache.append_kv(ks, vs, pos)
        pos += step
    assert cache.seen == 40

    # Verify sliding-window mask allows exactly positions > q_pos - 16 and < 40.
    k_ctx, _, mask = cache.get_ctx_kv_and_mask(block_size=4, is_causal=True)
    assert k_ctx[0].shape[2] == cache.ring_cap
    mask_np = np.asarray(mask)[0, 0]  # [4, ring_cap + 4]
    head = 40 % cache.ring_cap
    k_pos = (40 - cache.ring_cap) + ((np.arange(cache.ring_cap) - head) % cache.ring_cap)
    for qi in range(4):
        q_abs = 40 + qi
        expected_ctx = (k_pos > q_abs - 16) & (k_pos < 40)
        np.testing.assert_array_equal(mask_np[qi, : cache.ring_cap], expected_ctx)
        expected_blk = np.arange(4) <= qi
        np.testing.assert_array_equal(mask_np[qi, cache.ring_cap :], expected_blk)

    # Verify chronological snapshot + restore matches last 16 tokens exactly.
    snap = cache.snapshot_cpu()
    assert snap["seen"] == 40
    assert snap["k"][0].shape == (1, 2, 16, 8)
    for li in range(2):
        expected_tail = np.asarray(mx.array(all_k[li][:, :, 24:40], dtype=mx.bfloat16).astype(mx.float32))
        got_tail = np.asarray(snap["k"][li].astype(mx.float32))
        np.testing.assert_allclose(got_tail, expected_tail, atol=0.0)

    restored = Qwen4DFlash2CacheMLX(n_layers=2, n_kv_heads=2, head_dim=8, window=16, max_seq=8)
    restored.restore_from_snapshot(snap)
    assert restored.seen == 40
    snap2 = restored.snapshot_cpu()
    for li in range(2):
        assert mx.array_equal(snap["k"][li], snap2["k"][li]).item()
        assert mx.array_equal(snap["v"][li], snap2["v"][li]).item()

    # Rollback within slack succeeds.
    cache.truncate(37)
    assert cache.seen == 37


def test_dflash2_mmap_vs_gpu_codebook_parity_and_quant_modes(tmp_path, monkeypatch):
    d = _write_synthetic_dflash2_dir(tmp_path)
    rng = np.random.default_rng(42)
    embed_table = mx.array(rng.normal(scale=0.1, size=(128, 128)).astype(np.float32), dtype=mx.bfloat16)
    lm_w = mx.array(rng.normal(scale=0.1, size=(128, 128)).astype(np.float32), dtype=mx.bfloat16)

    class _FakeEmbed:
        _gpu_dense = embed_table

        def lookup_gpu(self, ids):
            return embed_table[ids]

        def lookup_np(self, ids_np):
            return embed_table[mx.array(ids_np, dtype=mx.int32)]

    class _FakeHead:
        can_draft_vocab = False

        def __call__(self, h):
            return h @ lm_w.T

    target = SimpleNamespace(embed=_FakeEmbed(), lm_head=_FakeHead())

    monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_BITS", "16")
    monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_GPU_CODEBOOKS", "1")
    d_gpu = Qwen4DFlash2MLX(d, target)

    monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_GPU_CODEBOOKS", "0")
    d_mmap = Qwen4DFlash2MLX(d, target)

    try:
        aux = mx.array(rng.normal(scale=0.1, size=(1, 6, 256)).astype(np.float32), dtype=mx.bfloat16)
        c_gpu = d_gpu.make_cache(max_seq=32)
        c_mmap = d_mmap.make_cache(max_seq=32)
        d_gpu.append_target_hidden(aux, c_gpu, start_pos=0)
        d_mmap.append_target_hidden(aux, c_mmap, start_pos=0)

        anc_emb = embed_table[mx.array([[5]], dtype=mx.int32)]
        ids_gpu, _, _ = d_gpu.propose_block(5, anc_emb, c_gpu, target, sampling=False)
        ids_mmap, _, _ = d_mmap.propose_block(5, anc_emb, c_mmap, target, sampling=False)
        assert ids_gpu == ids_mmap and len(ids_gpu) == 3

        s_gpu, ci_gpu, q_gpu = d_gpu.propose_block(5, anc_emb, c_gpu, target, sampling=True, temp=1.0, key=mx.random.key(9))
        s_mmap, ci_mmap, q_mmap = d_mmap.propose_block(5, anc_emb, c_mmap, target, sampling=True, temp=1.0, key=mx.random.key(9))
        assert s_gpu == s_mmap
        assert mx.array_equal(ci_gpu, ci_mmap).item()
        np.testing.assert_allclose(np.asarray(q_gpu), np.asarray(q_mmap), atol=1e-4)

        # Quantized Q8 and Q4 modes (both linears and Q4/Q8 GPU codebooks) load cleanly and run valid proposals.
        d64 = _write_synthetic_dflash2_dir(tmp_path / "r64", selector_rank=64)
        for bits, cb_bits in (("6", "4"), ("8", "8"), ("4", "0")):
            monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_BITS", bits)
            monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_CODEBOOK_BITS", cb_bits)
            dq = Qwen4DFlash2MLX(d64, target)
            try:
                assert dq.codebook_bits == (int(cb_bits) if (cb_bits == "0" or mx.default_device() == mx.gpu) else 16)
                cq = dq.make_cache(max_seq=32)
                dq.append_target_hidden(aux, cq, start_pos=0)
                q_ids, _, _ = dq.propose_block(5, anc_emb, cq, target, sampling=False)
                assert len(q_ids) == 3
                s_ids, ci, qr = dq.propose_block(5, anc_emb, cq, target, sampling=True, temp=1.0, key=mx.random.key(3))
                assert len(s_ids) == 3 and ci is not None and qr is not None
            finally:
                dq.close()
    finally:
        d_gpu.close()
        d_mmap.close()


def test_verify_sampled_sparse_q_preserves_target_distribution():
    rng = np.random.default_rng(2026)
    vocab = 32
    top_k = 8
    p_true = rng.dirichlet(np.ones(vocab) * 0.7).astype(np.float64)
    p_bonus = rng.dirichlet(np.ones(vocab) * 0.7).astype(np.float64)
    q_idx = rng.choice(vocab, size=top_k, replace=False)
    q_prob = rng.dirichlet(np.ones(top_k) * 0.9).astype(np.float64)

    p_dense = mx.array(np.stack([p_true, p_bonus]).astype(np.float32))
    q_idxs = mx.array(q_idx[None, :], dtype=mx.int32)
    q_probs = mx.array(q_prob[None, :], dtype=mx.float32)

    draws = 8000
    counts = np.zeros(vocab, dtype=np.int64)
    key = mx.random.key(314)
    for i in range(draws):
        key, k_step = mx.random.split(key)
        prop_tok = int(q_idx[rng.choice(top_k, p=q_prob)])
        accepted, _ = verify_sampled_sparse_q(
            mx.array([prop_tok], dtype=mx.int32),
            q_idxs,
            q_probs,
            p_dense,
            key=k_step,
        )
        counts[accepted[0]] += 1

    empirical = counts / draws
    tv = 0.5 * float(np.abs(empirical - p_true).sum())
    assert tv < 0.03, f"Total variation distance {tv:.4f} exceeded lossless tolerance"


def test_dflash2_cli_and_service_config_wiring():
    parser = cli.build_parser()
    for argv in (
        ["generate", "m", "--dflash2", "-p", "hi"],
        ["chat", "m", "--dflash2"],
        ["benchmark", "m", "--tokens", "1", "--dflash2"],
        ["serve", "m", "--dflash2"],
    ):
        args = parser.parse_args(argv)
        assert args.drafter == "dflash2"

    cfg = ServiceConfig.from_dict({"model": "m", "drafter": "dflash2"})
    assert cfg.drafter == "dflash2"
    argv_df = build_serve_argv(cfg)
    assert "--drafter" in argv_df and "dflash2" in argv_df

    cfg_none = ServiceConfig.from_dict({"model": "m", "drafter": "none"})
    argv_none = build_serve_argv(cfg_none)
    assert "--no-mtp" in argv_none


def test_dflash2_adaptive_verify_selector_and_nucleus_matching():
    # High confidence across all 7 slots picks full verify block k=7.
    high = np.array([0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92], dtype=np.float64)
    assert _select_optimal_verify_len(high) == 7

    # Uncertain sequence truncates to short verify block k=2.
    low = np.array([0.35, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20], dtype=np.float64)
    assert _select_optimal_verify_len(low) == 2

    # High prefix followed by confidence cliff stops near the cliff (before paying T=8 cost).
    cliff = np.array([0.96, 0.95, 0.94, 0.25, 0.20, 0.20, 0.20], dtype=np.float64)
    k_cliff = _select_optimal_verify_len(cliff)
    assert 3 <= k_cliff <= 4

    # Split checkpoints use a steeper verify cost curve and prefer shorter blocks under uncertainty.
    mid = np.array([0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68], dtype=np.float64)
    assert _select_optimal_verify_len(mid, is_split=True) <= _select_optimal_verify_len(mid, is_split=False)

    # Nucleus + top-k truncation produces a valid normalized probability vector with expected support.
    raw = np.array([0.50, 0.25, 0.15, 0.05, 0.03, 0.02], dtype=np.float64)
    q_p = _apply_nucleus_topk_np(raw, top_p=0.80, top_k=0)
    assert np.isclose(q_p.sum(), 1.0)
    assert np.count_nonzero(q_p > 0.0) == 3  # 0.50 + 0.25 + 0.15 (cumulative before 3rd is 0.75 <= 0.80)

    q_k = _apply_nucleus_topk_np(raw, top_p=1.0, top_k=2)
    assert np.isclose(q_k.sum(), 1.0)
    assert np.count_nonzero(q_k > 0.0) == 2
    assert q_k[0] > q_k[1] > 0.0


def test_dflash2_stream_qwen4_e2e_parity_sampling_and_disk_prompt_cache(tmp_path, monkeypatch):
    from runtime_mlx.qwen4 import Qwen4MLXModel, Qwen4PromptCache, load_qwen4_drafter_mlx, stream_qwen4
    try:
        from tests.qwen4.test_qwen4_mlx_e2e import _build_synthetic_qwen4_and_mtp
    except ModuleNotFoundError:
        from test_qwen4_mlx_e2e import _build_synthetic_qwen4_and_mtp

    target_dir, _ = _build_synthetic_qwen4_and_mtp(tmp_path, seed=77)
    dflash_dir = _write_synthetic_dflash2_dir(
        tmp_path,
        hidden_size=256,
        inter_size=512,
        vocab_size=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        target_layer_ids=(0, 1),
        block_size=4,
        sliding_window=12,
        selector_rank=32,
        selector_top_k=8,
        seed=88,
    )

    monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_BITS", "8")
    monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_GPU_CODEBOOKS", "0")
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    drafter = load_qwen4_drafter_mlx(dflash_dir, model)
    assert isinstance(drafter, Qwen4DFlash2MLX)

    try:
        # 1. Short prompt (< sliding_window=12) crossing window boundary mid-decode: exact greedy parity.
        short_prompt = [3, 11, 19, 27, 35, 43, 51, 59]
        ref_short = [t for ch in stream_qwen4(model, short_prompt, max_tokens=16, temp=0.0, eos_ids=set()) for t in ch]
        df_stats: dict[str, object] = {}
        got_short = [
            t
            for ch in stream_qwen4(
                model, short_prompt, max_tokens=16, temp=0.0, eos_ids=set(), drafter=drafter, stats_out=df_stats
            )
            for t in ch
        ]
        assert got_short == ref_short
        assert float(df_stats["tokens_per_check"]) >= 1.0

        # 2. Long prompt (> ring_cap=28) with chunked prefill skipping early chunks: exact greedy parity.
        long_prompt = [int((i * 17 + 5) % 240) for i in range(36)]
        ref_long = [
            t
            for ch in stream_qwen4(model, long_prompt, max_tokens=12, temp=0.0, eos_ids=set(), prefill_chunk=8)
            for t in ch
        ]
        got_long = [
            t
            for ch in stream_qwen4(
                model, long_prompt, max_tokens=12, temp=0.0, eos_ids=set(), drafter=drafter, prefill_chunk=8
            )
            for t in ch
        ]
        assert got_long == ref_long

        # 3. Sampled verification: both top_k > 0 (sparse-sparse) and top_k = 0 (sparse-q vs dense-p).
        for tk in (16, 0):
            samp = [
                t
                for ch in stream_qwen4(
                    model,
                    short_prompt,
                    max_tokens=10,
                    temp=0.9,
                    top_p=0.95,
                    top_k=tk,
                    seed=42,
                    eos_ids=set(),
                    drafter=drafter,
                )
                for t in ch
            ]
            assert len(samp) == 10
            assert all(0 <= t < 256 for t in samp)

        # 4. Pure-disk PromptCache save + fresh-instance restart restore matches uncached greedy bit-for-bit.
        cache_dir = tmp_path / "dflash2_pcache"
        pc1 = Qwen4PromptCache(max_entries=0, cache_dir=cache_dir, min_tokens=4)
        try:
            turn1 = [
                t
                for ch in stream_qwen4(
                    model,
                    long_prompt,
                    max_tokens=8,
                    temp=0.0,
                    eos_ids=set(),
                    drafter=drafter,
                    prompt_cache=pc1,
                    prefill_chunk=8,
                )
                for t in ch
            ]
            assert turn1 == ref_long[:8]
            pc1.flush_pending_disk()
            pc1.wait_disk_io()
        finally:
            pc1.close()

        follow_prompt = long_prompt + turn1 + [7, 13, 21, 29]
        ref_follow = [
            t
            for ch in stream_qwen4(model, follow_prompt, max_tokens=10, temp=0.0, eos_ids=set(), prefill_chunk=8)
            for t in ch
        ]
        pc2 = Qwen4PromptCache(max_entries=0, cache_dir=cache_dir, min_tokens=4)
        try:
            stats_hit: dict[str, object] = {}
            got_follow = [
                t
                for ch in stream_qwen4(
                    model,
                    follow_prompt,
                    max_tokens=10,
                    temp=0.0,
                    eos_ids=set(),
                    drafter=drafter,
                    prompt_cache=pc2,
                    prefill_chunk=8,
                    stats_out=stats_hit,
                )
                for t in ch
            ]
            assert int(stats_hit["prompt_cached_tokens"]) >= len(long_prompt)
            assert got_follow == ref_follow
        finally:
            pc2.close()

        # 5. Draft-vocab candidate shortlist preserves exact greedy parity.
        monkeypatch.setenv("LAMQ_QWEN4_DFLASH2_DRAFT_VOCAB", "1")
        drafter_dv = load_qwen4_drafter_mlx(dflash_dir, model)
        try:
            got_dv = [
                t
                for ch in stream_qwen4(model, short_prompt, max_tokens=16, temp=0.0, eos_ids=set(), drafter=drafter_dv)
                for t in ch
            ]
            assert got_dv == ref_short
        finally:
            drafter_dv.close()
    finally:
        drafter.close()
        model.close()
