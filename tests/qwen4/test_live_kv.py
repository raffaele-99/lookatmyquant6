"""Isolated unit tests for Qwen4 zero-sync GPU LRU `SympQ-E8` live KV compression."""
from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.kv_tans import fp8_e8m0_to_f32_mx, pack_fp8_e4m3_e8m0
from runtime_mlx.qwen4.cache import Qwen4CacheMLX
from runtime_mlx.qwen4.codec import Qwen4Config
from runtime_mlx.qwen4.live_kv import (
    Qwen4SympQE8Layer,
    _q4_fp8_sparse_sdpa_kernel,
    resolve_qwen4_live_kv_mode,
)
from runtime_mlx.qwen4.prompt_cache import _restore_qwen4_cache_part, _serialize_qwen4_cache_part

pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal GPU required for Qwen4 Live KV kernels")


def _tiny_cfg() -> Qwen4Config:
    return Qwen4Config(
        vocab_size=1024,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        hc_count=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        output_gate_type="silu",
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        ple_layer_ids=(),
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        eos_token_id=0,
        max_position_embeddings=32768,
        layer_types=("linear_attention", "full_attention"),
    )


def _correlated_kv(n: int, seed: int = 7) -> tuple[mx.array, mx.array]:
    """Synthetic correlated `(1, 2, n, 256)` bf16 K/V matching low-rank transformer KV statistics."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((2, n, 32)).astype(np.float32)
    bk = rng.standard_normal((2, 32, 256)).astype(np.float32) * 0.35
    bv = rng.standard_normal((2, 32, 256)).astype(np.float32) * 0.30
    k = np.einsum("hnr,hrd->hnd", z, bk) + rng.standard_normal((2, n, 256)).astype(np.float32) * 0.08
    v = np.einsum("hnr,hrd->hnd", z, bv) + rng.standard_normal((2, n, 256)).astype(np.float32) * 0.08
    return mx.array(k[None], mx.bfloat16), mx.array(v[None], mx.bfloat16)


def test_fp8_sparse_sdpa_matches_reference():
    rng = np.random.default_rng(42)
    cap = 64
    n_q = 4
    k_sel = 24
    q = mx.array(rng.standard_normal((1, 16, n_q, 256)).astype(np.float32), mx.bfloat16)
    k = mx.array(rng.standard_normal((2, cap, 256)).astype(np.float32) * 0.5, mx.bfloat16)
    v = mx.array(rng.standard_normal((2, cap, 256)).astype(np.float32) * 0.5, mx.bfloat16)
    kc, ks = pack_fp8_e4m3_e8m0(k, 128)
    vc, vs = pack_fp8_e4m3_e8m0(v, 128)

    sel_np = rng.integers(0, cap, size=(1, n_q, k_sel), dtype=np.uint32)
    sel_np[0, 0, -4:] = 0xFFFFFFFF
    sel_mx = mx.array(sel_np, mx.uint32)

    out_full = _q4_fp8_sparse_sdpa_kernel(False)(
        inputs=[mx.contiguous(q), kc, ks, vc, vs, sel_mx, mx.array([n_q, k_sel, cap], mx.uint32)],
        grid=(256, n_q, 2),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 16, n_q, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]

    # Reference in FP32 from exact dequantized FP8
    kf = fp8_e8m0_to_f32_mx(kc, ks)
    vf = fp8_e8m0_to_f32_mx(vc, vs)
    mx.eval(out_full, kf, vf)
    kf_np = np.asarray(kf, np.float32)
    vf_np = np.asarray(vf, np.float32)
    q_np = np.asarray(q.astype(mx.float32), np.float32)[0]
    out_np = np.asarray(out_full.astype(mx.float32), np.float32)[0]

    for t in range(n_q):
        ids = sel_np[0, t]
        valid = ids < cap
        ids_v = ids[valid]
        for h_kv in range(2):
            kv_k = kf_np[h_kv, ids_v]  # (m, 256)
            kv_v = vf_np[h_kv, ids_v]
            qh = q_np[h_kv * 8 : (h_kv + 1) * 8, t, :]  # (8, 256)
            sc = (qh @ kv_k.T) * 0.0625
            sc -= sc.max(axis=-1, keepdims=True)
            pr = np.exp(sc)
            pr /= pr.sum(axis=-1, keepdims=True)
            ref = pr @ kv_v
            got = out_np[h_kv * 8 : (h_kv + 1) * 8, t, :]
            assert np.max(np.abs(got - ref)) < 0.025


def test_qwen4_live_kv_flush_zerosync_prefill_parity_and_truncate():
    k_all, v_all = _correlated_kv(4608, seed=11)
    layer = Qwen4SympQE8Layer(sk=0.18, sv=0.26, flush_trigger=4096, flush_block=3072)
    # Append in prefill chunks of 512 crossing _FLUSH_TRIGGER (4096)
    for st in range(0, 4608, 512):
        layer.append(st, k_all[:, :, st : st + 512, :], v_all[:, :, st : st + 512, :], allow_flush=True)
    assert layer.n_compressed == 3104  # 32 sink + 3072 E8
    assert layer.seen == 4608
    assert layer.tail_len == 1504
    # Compression ratio vs q8_0 (4608 * 1152 B = 5.31 MB) must be meaningfully smaller
    q8_bytes = 3104 * 1152
    e8_bytes = layer.heads[0].nbytes() + layer.heads[1].nbytes()
    assert e8_bytes < q8_bytes * 0.75

    # Compare _sparse_decode_zerosync (T=1 and T=4, cold & warm LRU) vs _sparse_prefill_tile!
    rng = np.random.default_rng(99)
    q = mx.array(rng.standard_normal((1, 16, 4, 256)).astype(np.float32) * 0.4, mx.bfloat16)
    # Build group_ids selecting mix of sink (0..7), E8 (8..775), and tail (776..1150)
    gids_np = np.zeros((1, 4, 512), dtype=np.int32)
    for ti in range(4):
        picks = np.concatenate([
            np.arange(0, 8, dtype=np.int32),
            rng.choice(np.arange(8, 776, dtype=np.int32), size=400, replace=False),
            rng.choice(np.arange(776, 1150, dtype=np.int32), size=104, replace=False),
        ])
        gids_np[0, ti] = picks
    gids = mx.array(gids_np, mx.int32)
    counts = mx.array([[[4605], [4606], [4607], [4608]]], mx.int32)

    # Zero-sync decode pass 1 (cold LRU) and pass 2 (warm 100% hit LRU)
    out_dec_cold = layer.sparse_attention_tile(q, gids, counts, gs=4)
    out_dec_warm = layer.sparse_attention_tile(q, gids, counts, gs=4)
    # Transform-space prefill slab reference on the exact same group_ids & counts
    out_prefill = layer.sparse_prefill_slab(q, gids, counts, gs=4)
    mx.eval(out_dec_cold, out_dec_warm, out_prefill)

    cold_np = np.asarray(out_dec_cold.astype(mx.float32), np.float32)
    warm_np = np.asarray(out_dec_warm.astype(mx.float32), np.float32)
    pref_np = np.asarray(out_prefill.astype(mx.float32), np.float32)

    # Cold vs warm LRU must be strictly bit-exact!
    assert np.array_equal(cold_np, warm_np)
    # Zero-sync transform-space decode vs transform-space prefill slab must match tightly!
    assert float(np.max(np.abs(cold_np - pref_np))) < 0.015
    assert float(np.mean(np.abs(cold_np - pref_np))) < 0.002

    # Snapshot + export/restore round-trip
    snap = layer.snapshot_cpu()
    restored = Qwen4SympQE8Layer.from_snapshot(snap)
    out_rest = restored.sparse_attention_tile(q, gids, counts, gs=4)
    mx.eval(out_rest)
    assert np.array_equal(np.asarray(out_rest.astype(mx.float32)), warm_np)

    tensors, meta = layer.export_state("t.lkv.1")
    rest_state = Qwen4SympQE8Layer.from_state("t.lkv.1", tensors, meta)
    out_state = rest_state.sparse_attention_tile(q, gids, counts, gs=4)
    mx.eval(out_state)
    assert np.array_equal(np.asarray(out_state.astype(mx.float32)), warm_np)

    # Truncate inside tail (O(1))
    layer.truncate(4000)
    assert layer.seen == 4000 and layer.n_compressed == 3104
    # Truncate across n_compressed boundary (rebuilds tail + slices E8 cleanly)
    layer.truncate(2060)
    assert layer.seen == 2060
    assert layer.n_compressed == 32 + ((2060 - 32) // 32) * 32
    assert layer.tail_len == 2060 - layer.n_compressed


def test_qwen4_cache_and_prompt_cache_live_kv_roundtrip():
    cfg = _tiny_cfg()
    cache = Qwen4CacheMLX(cfg, max_seq=4608, kv_mode="q8_0", live_kv_mode="e8")
    cache.live_kv[1] = Qwen4SympQE8Layer(sk=0.18, sv=0.26, flush_trigger=4096, flush_block=3072)
    k_all, v_all = _correlated_kv(4608, seed=3)
    for st in range(0, 4608, 512):
        cache.append_kv(1, st, k_all[:, :, st : st + 512, :], v_all[:, :, st : st + 512, :])
    cache.seen_tokens = 4608
    cache.qsa_k_cmp[1] = mx.zeros((1, cache.cap // 4, 128), mx.bfloat16)
    cache.qsa_k_raw[1] = mx.zeros((1, cache.raw_ring, 128), mx.bfloat16)
    cache.materialize()

    snap = cache.snapshot_cpu()
    assert snap["live_kv_mode"] == "e8"
    assert not snap["k_cache"]

    tensors, meta = _serialize_qwen4_cache_part("t", snap)
    assert meta["live_kv_mode"] == "e8"
    snap2 = _restore_qwen4_cache_part("t", [meta], [tensors])

    cache2 = Qwen4CacheMLX(cfg, max_seq=4608, kv_mode="q8_0")
    cache2.restore_from_snapshot(snap2)
    assert cache2.live_kv_mode == "e8"
    assert cache2.live_kv[1].seen == 4608
    assert cache2.live_kv[1].n_compressed == 3104


def test_resolve_qwen4_live_kv_policy(monkeypatch):
    # Explicit overrides
    monkeypatch.setenv("LAMQ_QWEN4_LIVE_KV", "off")
    assert resolve_qwen4_live_kv_mode("q8_0", 262144, active_bytes=18 << 30) == "off"
    monkeypatch.setenv("LAMQ_QWEN4_LIVE_KV", "e8")
    assert resolve_qwen4_live_kv_mode("q8_0", 4096) == "e8"
    # Auto policy stays off at short/medium contexts and activates under working-set pressure
    monkeypatch.setenv("LAMQ_QWEN4_LIVE_KV", "auto")
    assert resolve_qwen4_live_kv_mode("q8_0", 8192, active_bytes=15 << 30) == "off"
    assert resolve_qwen4_live_kv_mode("bf16", 262144, active_bytes=15 << 30) == "off"
    assert resolve_qwen4_live_kv_mode("q8_0", 262144, n_qsa_layers=11, active_bytes=15 << 30) == "e8"


def test_qwen4_live_kv_package_dag_isolation():
    code = (
        "import sys, runtime_mlx.qwen4, runtime_mlx.qwen4.live_kv; "
        "bad = [m for m in sys.modules if 'mistral5' in m or 'legacy' in m]; "
        "assert not bad, f'DAG violation: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
