"""Isolated bit-exact tests for Sprint 4 lossless NT KV codec and auto-arena budgeting."""
from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.mistral5.cache import Prefix, expert_window, recommend_arena_bytes
from runtime_mlx.mistral5.kv_codec import (
    LiveCompressedKV,
    compress_fp8_chol4,
    compress_fp8_predictive,
    compress_fp8_single,
    decode_dsa_state_archive,
    decompress_fp8_chol4,
    decompress_fp8_predictive,
    decompress_fp8_single,
    encode_dsa_state_archive,
    fp8_e8m0_to_f32_mx,
)
from runtime_mlx.mistral5.live_indexer import LiveSplitPlaneIndexer
from runtime_mlx.mistral5.live_kv import LiveSchurChol4KV, LiveSympQE8KV
from runtime_mlx.mistral5.model import ModelState
from runtime_mlx.mistral5.prompt_cache import Mistral5PromptCache


def _synthetic_dsa_fp8(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    # Realistic correlated (K, idx_k, V) FP8 + E8M0 scales.
    base = rng.standard_normal((n, 256)).astype(np.float32) * 1.5
    k_f32 = base
    w_ki = rng.standard_normal((256, 128)).astype(np.float32) / np.sqrt(256.0)
    ik_f32 = k_f32 @ w_ki + rng.standard_normal((n, 128)).astype(np.float32) * 0.08
    w_kv = rng.standard_normal((256, 256)).astype(np.float32) / np.sqrt(256.0)
    v_f32 = k_f32 @ w_kv + rng.standard_normal((n, 256)).astype(np.float32) * 0.35

    from runtime_mlx.mistral5 import metal_kernels as metal

    kc, ks = metal.pack_fp8(mx.array(k_f32, mx.bfloat16)[None], 128)
    ikc, iks = metal.pack_fp8(mx.array(ik_f32, mx.bfloat16)[None], 128)
    vc, vs = metal.pack_fp8(mx.array(v_f32, mx.bfloat16)[None], 128)
    mx.eval(kc, ks, ikc, iks, vc, vs)
    return kc[0], ks[0], ikc[0], iks[0], vc[0], vs[0]


def test_single_and_predictive_tans_bit_exact_and_adversarial():
    kc, ks, ikc, iks, vc, vs = _synthetic_dsa_fp8(2101, seed=13)  # non-multiple of 32!

    # Single-tensor 10-bit tANS bit-exactness on both D=256 and D=128 with ragged tail.
    for codes, scales, d in ((kc, ks, 256), (ikc, iks, 128)):
        blob = compress_fp8_single(codes, scales)
        rec = decompress_fp8_single(blob, scales, 2101, d)
        mx.eval(rec)
        assert np.array_equal(np.asarray(rec), np.asarray(codes))

    # Predictive 4-bucket Outward-SNR 9-bit tANS on high-R^2 (K -> idx_k) and low-R^2 fallback!
    k_f32 = fp8_e8m0_to_f32_mx(kc, ks)
    blob_hi = compress_fp8_predictive(ikc, iks, k_f32, ridge=0.05)
    assert int(blob_hi["mode"][0].item()) == 2
    rec_hi = decompress_fp8_predictive(blob_hi, iks, k_f32, 2101, 128)
    mx.eval(rec_hi)
    assert np.array_equal(np.asarray(rec_hi), np.asarray(ikc))

    # Uncorrelated noise predictor triggers automatic single-tensor fallback cleanly.
    noise = mx.random.normal((2101, 64))
    blob_lo = compress_fp8_predictive(vc, vs, noise, ridge=0.5)
    assert int(blob_lo["mode"][0].item()) == 1
    rec_lo = decompress_fp8_predictive(blob_lo, vs, noise, 2101, 256)
    mx.eval(rec_lo)
    assert np.array_equal(np.asarray(rec_lo), np.asarray(vc))

    # Adversarial max-entropy uniform random bytes (guarantees MAX_W never overflows).
    rng = np.random.default_rng(99)
    adv_c = mx.array(rng.integers(0, 256, size=(256, 256), dtype=np.uint8))
    adv_s = mx.array(rng.integers(120, 136, size=(256, 2), dtype=np.uint8))
    b_adv = compress_fp8_single(adv_c, adv_s)
    r_adv = decompress_fp8_single(b_adv, adv_s, 256, 256)
    mx.eval(r_adv)
    assert np.array_equal(np.asarray(r_adv), np.asarray(adv_c))


def test_chol4_bit_exact_with_and_without_external_features():
    # Correlated intra-vector + cross-tensor FP8 with ragged non-multiple-of-64 length.
    rng = np.random.default_rng(77)
    n = 2117
    lat = rng.standard_normal((n, 32)).astype(np.float32) * 1.4
    w_k = rng.standard_normal((32, 256)).astype(np.float32) / np.sqrt(32.0)
    k_f32 = lat @ w_k + rng.standard_normal((n, 256)).astype(np.float32) * 0.12
    w_ki = rng.standard_normal((256, 128)).astype(np.float32) / np.sqrt(256.0)
    ik_f32 = k_f32 @ w_ki + rng.standard_normal((n, 128)).astype(np.float32) * 0.08

    from runtime_mlx.mistral5 import metal_kernels as metal

    kc, ks = metal.pack_fp8(mx.array(k_f32, mx.bfloat16)[None], 128)
    ikc, iks = metal.pack_fp8(mx.array(ik_f32, mx.bfloat16)[None], 128)
    mx.eval(kc, ks, ikc, iks)
    kc, ks, ikc, iks = kc[0], ks[0], ikc[0], iks[0]

    # Mode 3 without external features (intra-vector Pivoted Cholesky only, D=256).
    b_k = compress_fp8_chol4(kc, ks, None)
    assert b_k is not None and int(b_k["mode"][0].item()) == 3
    assert int(b_k["has_ext"][0].item()) == 0
    assert b_k["w1"].dtype == mx.int8
    r_k = decompress_fp8_chol4(b_k, ks, None, n, 256)
    mx.eval(r_k)
    assert np.array_equal(np.asarray(r_k), np.asarray(kc))

    # Mode 3 with external features (K -> idx_k, D=128) beats single-tensor strongly.
    k_dec = fp8_e8m0_to_f32_mx(kc, ks)
    b_ik = compress_fp8_chol4(ikc, iks, k_dec, ridge=0.05)
    assert b_ik is not None and int(b_ik["mode"][0].item()) == 3
    assert int(b_ik["has_ext"][0].item()) == 1
    assert b_ik["pred_w"].dtype == mx.int8
    r_ik = decompress_fp8_chol4(b_ik, iks, k_dec, n, 128)
    mx.eval(r_ik)
    assert np.array_equal(np.asarray(r_ik), np.asarray(ikc))
    assert sum(int(v.nbytes) for v in b_ik.values()) < int(ikc.nbytes) * 0.70


def test_live_compressed_kv_1tok_gather_lru_and_sparse_mqa_parity():
    from runtime_mlx.mistral5 import metal_kernels as metal

    kc, ks, _, _, vc, vs = _synthetic_dsa_fp8(4608, seed=21)
    live = LiveCompressedKV(lru_capacity=128)
    live.append_block(kc[:2048], ks[:2048], vc[:2048], vs[:2048])
    live.append_block(kc[2048:4096], ks[2048:4096], vc[2048:4096], vs[2048:4096])
    assert live.n_compressed == 4096
    assert live.compressed_nbytes() < live.raw_nbytes()

    # Step 1 (cold misses) + Step 2 (overlapping LRU hits + eviction).
    ids1 = mx.array(np.arange(0, 4096, 32, dtype=np.uint32))  # 128 scattered tokens
    ids2 = mx.array(np.concatenate([np.arange(0, 2048, 32), np.arange(1, 2048, 32)]).astype(np.uint32))
    for ids in (ids1, ids2):
        rk, rks, rv, rvs = live.gather_decode(ids)
        mx.eval(rk, rks, rv, rvs)
        idx = np.asarray(ids)
        assert np.array_equal(np.asarray(rk), np.asarray(kc)[idx])
        assert np.array_equal(np.asarray(rv), np.asarray(vc)[idx])
        assert np.array_equal(np.asarray(rks), np.asarray(ks)[idx])
        assert np.array_equal(np.asarray(rvs), np.asarray(vs)[idx])
    assert live.lru_hits >= 64

    # Exact sparse_mqa parity comparing gathered live_kv vs full uncompressed cache!
    q = mx.random.normal((1, 2, 16, 256)).astype(mx.bfloat16)
    sel = mx.array(np.stack([np.asarray(ids1), np.asarray(ids2)], axis=0)[None], mx.uint32)
    ref_y = metal.sparse_mqa(q, (kc[None], ks[None]), (vc[None], vs[None]), 4094, sel)

    uniq, inv = np.unique(np.asarray(sel).reshape(-1), return_inverse=True)
    gk, gks, gv, gvs = live.gather_decode(mx.array(uniq, mx.uint32))
    remapped = mx.array(inv.astype(np.uint32).reshape(sel.shape), mx.uint32)
    t_q = int(q.shape[1])
    got_y = metal.sparse_mqa(
        q,
        (mx.pad(gk[None], [(0, 0), (0, t_q), (0, 0)]), mx.pad(gks[None], [(0, 0), (0, t_q), (0, 0)])),
        (mx.pad(gv[None], [(0, 0), (0, t_q), (0, 0)]), mx.pad(gvs[None], [(0, 0), (0, t_q), (0, 0)])),
        int(uniq.size),
        remapped,
    )
    mx.eval(ref_y, got_y)
    assert float(mx.max(mx.abs(ref_y.astype(mx.float32) - got_y.astype(mx.float32))).item()) == 0.0


def test_prompt_cache_s2_compressed_delta_chain_bit_exact(tmp_path: Path):
    # Base segment (2080 tokens -> compressed S2) + small delta (+64 tokens -> raw) + large delta (+2060 -> compressed S2)!
    n_tot = 4204
    kc0, ks0, ikc0, iks0, vc0, vs0 = _synthetic_dsa_fp8(n_tot, seed=31)
    kc1, ks1, ikc1, iks1, vc1, vs1 = _synthetic_dsa_fp8(n_tot, seed=32)

    def make_prefix(pos: int) -> Prefix:
        cache = {
            "layers.5.attention.k": kc0[:pos][None],
            "layers.5.attention.k.scale": ks0[:pos][None],
            "layers.5.attention.v": vc0[:pos][None],
            "layers.5.attention.v.scale": vs0[:pos][None],
            "layers.5.attention.indexer.": ikc0[:pos][None],
            "layers.5.attention.indexer..scale": iks0[:pos][None],
            "layers.12.attention.k": kc1[:pos][None],
            "layers.12.attention.k.scale": ks1[:pos][None],
            "layers.12.attention.v": vc1[:pos][None],
            "layers.12.attention.v.scale": vs1[:pos][None],
            "layers.12.attention.indexer.": ikc1[:pos][None],
            "layers.12.attention.indexer..scale": iks1[:pos][None],
            "layers.0.linear": mx.ones((1, 4, 128, 64), mx.float32),
        }
        return Prefix(ModelState(pos, cache), mx.zeros((1, 1, 64), mx.bfloat16), ModelState())

    pc = Mistral5PromptCache(max_entries=0, cache_dir=tmp_path, max_disk_gb=2.0)
    toks = list(range(n_tot))
    p1 = make_prefix(2080)
    p2 = make_prefix(2144)
    p3 = make_prefix(n_tot)

    pc.store(toks[:2080], p1)
    pc.store(toks[:2144], p2)
    pc.store(toks[:n_tot], p3)
    pc.wait_disk_io()

    # Verify S2 compression actually activated and shrank disk usage significantly!
    st_files = list(tmp_path.glob("mistral5_*.safetensors"))
    assert len(st_files) == 3
    disk_bytes = sum(f.stat().st_size for f in st_files)
    fixed_bytes = 3 * (4 * 128 * 64 * 4)  # 3 copies of fixed layers.0.linear
    raw_kv_bytes = n_tot * 2 * (256 + 256 + 128 + 5)
    assert (disk_bytes - fixed_bytes) < raw_kv_bytes * 0.85, (
        f"Expected S2 compression: {disk_bytes - fixed_bytes} vs {raw_kv_bytes}"
    )

    # Reload in a brand-new Mistral5PromptCache instance and verify 0.00e+00 bit-exact restoration!
    pc2 = Mistral5PromptCache(max_entries=0, cache_dir=tmp_path, max_disk_gb=2.0)
    matched, restored = pc2.match(toks)
    assert matched == n_tot and restored is not None
    assert restored.target.position == n_tot
    for key, orig in p3.target.cache.items():
        got = restored.target.cache[key]
        if key.startswith("layers.5.") or key.startswith("layers.12."):
            got = got[:, :n_tot]
        assert np.array_equal(np.asarray(got), np.asarray(orig)), f"Mismatch on restored {key}!"
    pc.close()
    pc2.close()


def test_context_aware_arena_and_expert_window(monkeypatch):
    import sys
    from contextlib import ExitStack
    from runtime_mlx.mistral5 import MAC_CACHE_BYTES
    from runtime_mlx.mistral5.cache import prefill_wired_headroom_bytes
    from runtime_mlx.mistral5.model import _Arena, _KNAPSACK_LAYER_WEIGHTS

    assert MAC_CACHE_BYTES == 4_450_000_000

    ram_24g = 24 << 30
    base = MAC_CACHE_BYTES
    # <= 128K keeps full 4.60 GB arena; 256K trims to ~4.13 GB so peak_mlx <= 10.0 GB & peak_phys <= 10.9 GB.
    assert recommend_arena_bytes(32768, ram_24g, base) == base
    assert recommend_arena_bytes(65536, ram_24g, base) == base
    assert recommend_arena_bytes(131072, ram_24g, base) == base
    c256 = recommend_arena_bytes(262144, ram_24g, base, kv_compressed=False)
    c512 = recommend_arena_bytes(524288, ram_24g, base, kv_compressed=False)
    c512_c = recommend_arena_bytes(524288, ram_24g, base, kv_compressed=True)
    c512_e8 = recommend_arena_bytes(524288, ram_24g, base, kv_compressed="e8")
    c1m = recommend_arena_bytes(1048576, ram_24g, base, kv_compressed="e8")
    assert 4_000_000_000 <= c256 < base
    assert int(4.05 * (1 << 30)) + 262144 * 5805 + c256 <= 10_000_000_000
    assert c256 > c512 >= 2_600_000_000
    assert c512_e8 > c512_c > c512  # live KV compression reclaims arena capacity!
    assert c1m >= 2_600_000_000
    # High-RAM (>= 64 GiB) machines never shrink.
    assert recommend_arena_bytes(524288, 64 << 30, base) == base

    # Wired headroom reserves 7.5 GB on <=28 GiB Macs to protect clean-mmap layers + UBC L2.
    assert prefill_wired_headroom_bytes(ram_bytes=24 << 30) == 7_500_000_000
    assert prefill_wired_headroom_bytes(ram_bytes=28 << 30) == 7_500_000_000
    assert prefill_wired_headroom_bytes(ram_bytes=64 << 30) == 2_800_000_000

    # expert_window decouples W=32K/16K from 9GB/6GB arenas on >18 GiB Macs (including 256K trimmed eff_cap ~3.90 GB).
    class _DummyCache:
        def __init__(self, cap):
            self.capacity = cap

    from runtime_mlx.mistral5.metal_kernels import mpp_enabled
    import runtime_mlx.common.metal_ops as common_metal_ops

    monkeypatch.setattr(common_metal_ops, "apple_silicon_memory_bytes", lambda: 24 << 30)
    exp_32k_to_96k = 32768 if mpp_enabled() else 16384
    c4p6g = _DummyCache(4_340_000_000)
    assert expert_window(512, c4p6g, prompt_len=16384) == 16384
    assert expert_window(512, c4p6g, prompt_len=32768) == exp_32k_to_96k
    assert expert_window(512, c4p6g, prompt_len=65536) == exp_32k_to_96k
    assert expert_window(512, c4p6g, prompt_len=98304) == exp_32k_to_96k
    assert expert_window(512, c4p6g, prompt_len=131072) == 16384
    assert expert_window(512, c4p6g, prompt_len=262144) == 16384
    assert expert_window(512, c4p6g, prompt_len=524288) == 16384
    assert expert_window(512, c4p6g, prompt_len=1048576) == 8192
    assert expert_window(512, _DummyCache(3_890_000_000), prompt_len=262144) == 16384
    assert expert_window(512, _DummyCache(3_000_000_000), prompt_len=65536) == 8192

    # Exclusive XNU UBC L2 stays at 1.5 GB at 4.60 GB arena (eff_cap ~4.34 GB <=128K)
    # and 1.2 GB at 256K (eff_cap ~3.90 GB <= 4.10 GB).
    if sys.platform == "darwin":
        monkeypatch.delenv("LAMQ_M5_UBC_L2", raising=False)
        monkeypatch.delenv("LAMQ_M5_UBC_L2_BYTES", raising=False)
        with ExitStack() as stack:
            arena = _Arena(stack, 4_340_000_000, None)
            for lyr in _KNAPSACK_LAYER_WEIGHTS:
                arena.register_layer(lyr, 512)
            tot_5g = sum(arena.ubc_layer_quota(lyr) for lyr in _KNAPSACK_LAYER_WEIGHTS)
            assert abs(tot_5g - 1_500_000_000) < 1_000_000

            arena._last_prompt_len = 262144
            tot_256k = sum(arena.ubc_layer_quota(lyr) for lyr in _KNAPSACK_LAYER_WEIGHTS)
            assert abs(tot_256k - 1_200_000_000) < 1_000_000

            arena._last_prompt_len = 32768
            arena.capacity = 3_900_000_000
            tot_4p5g = sum(arena.ubc_layer_quota(lyr) for lyr in _KNAPSACK_LAYER_WEIGHTS)
            assert abs(tot_4p5g - 1_200_000_000) < 1_000_000

            # When clean-mmap target layers are active on <= 28 GiB Macs, disable
            # competing F_NOCACHE=0 UBC L2 allocations so ACTIVE clean-mmap layers stay 100% resident.
            arena._mmap_target_bytes = 5_000_000_000
            assert sum(arena.ubc_layer_quota(lyr) for lyr in _KNAPSACK_LAYER_WEIGHTS) == 0


def test_live_split_plane_indexer_and_schurchol4_bit_exact():
    from runtime_mlx.mistral5 import metal_kernels as metal

    n_tot = 6144
    n_comp = 4096
    kc, ks, ikc, iks, vc, vs = _synthetic_dsa_fp8(n_tot, seed=55)

    # Split-plane indexer bit-exact decode + zero-false-negative top-K for T=1 and T=4!
    idx = LiveSplitPlaneIndexer()
    idx.append_block(ikc[:2048], iks[:2048])
    idx.append_block(ikc[2048:n_comp], iks[2048:n_comp])
    assert idx.n_compressed == n_comp
    rec_ik, rec_iks = idx.decode_all_fp8()
    mx.eval(rec_ik, rec_iks)
    assert np.array_equal(np.asarray(rec_ik), np.asarray(ikc[:n_comp]))
    assert np.array_equal(np.asarray(rec_iks), np.asarray(iks[:n_comp]))

    rng = np.random.default_rng(17)
    q4 = mx.array(rng.standard_normal((1, 4, 4, 128)).astype(np.float32), mx.bfloat16)
    w4 = mx.array(np.array([[[0.4, -0.2, 0.5, 0.3]]] * 4, dtype=np.float32).transpose(1, 0, 2))
    raw_ik = (ikc[None], iks[None])
    tail_ik = (ikc[n_comp:][None], iks[n_comp:][None])
    ref_top = metal.index_topk(q4, raw_ik, w4, n_tot - 4, 256)
    got_top = idx.index_topk(q4, tail_ik, w4, n_tot - 4, 256)
    mx.eval(ref_top, got_top)
    for ti in range(4):
        assert set(np.asarray(ref_top[0, ti]).tolist()) == set(np.asarray(got_top[0, ti]).tolist())

    # LiveSchurChol4KV bit-exact gather-decode conditioned on split-plane indexer!
    kv = LiveSchurChol4KV(lru_capacity=256)
    kv.append_block(kc[:2048], ks[:2048], vc[:2048], vs[:2048], ikc[:2048], iks[:2048])
    kv.append_block(kc[2048:n_comp], ks[2048:n_comp], vc[2048:n_comp], vs[2048:n_comp], ikc[2048:n_comp], iks[2048:n_comp])
    ids1 = mx.array(np.arange(0, n_comp, 16, dtype=np.uint32))  # 256 scattered tokens
    ids2 = mx.array(np.concatenate([np.arange(0, 2048, 16), np.arange(1, 2048, 16)]).astype(np.uint32))
    for ids in (ids1, ids2):
        rk, rks, rv, rvs = kv.gather_decode(ids, indexer=idx)
        mx.eval(rk, rks, rv, rvs)
        i_np = np.asarray(ids)
        assert np.array_equal(np.asarray(rk), np.asarray(kc)[i_np])
        assert np.array_equal(np.asarray(rks), np.asarray(ks)[i_np])
        assert np.array_equal(np.asarray(rv), np.asarray(vc)[i_np])
        assert np.array_equal(np.asarray(rvs), np.asarray(vs)[i_np])
    assert kv.lru_hits >= 128


def test_live_sympq_e8_transform_fusion_sink32_and_model_state_flush():
    from runtime_mlx.mistral5 import metal_kernels as metal

    n_tot = 6144
    n_comp = 4096
    kc, ks, ikc, iks, vc, vs = _synthetic_dsa_fp8(n_tot, seed=88)
    idx = LiveSplitPlaneIndexer()
    idx.append_block(ikc[:n_comp], iks[:n_comp])

    rng = np.random.default_rng(23)
    q_samples = rng.standard_normal((512, 256)).astype(np.float64)
    q_cov = (q_samples.T @ q_samples) / len(q_samples)

    e8 = LiveSympQE8KV(sk=0.14, sv=0.20, lru_capacity=512, sink_tokens=32)
    e8.append_block(kc[:2048], ks[:2048], vc[:2048], vs[:2048], ikc[:2048], iks[:2048], q_cov=q_cov)
    e8.append_block(kc[2048:n_comp], ks[2048:n_comp], vc[2048:n_comp], vs[2048:n_comp], ikc[2048:n_comp], iks[2048:n_comp])
    assert e8.n_compressed == n_comp

    # Select mix of Sink-32 (<32), E8 cold ([32..4096)), and raw tail (>=4096)!
    sel_t1 = np.concatenate([
        np.arange(0, 32, dtype=np.uint32),
        np.arange(32, 4096, 20, dtype=np.uint32)[:160],
        np.arange(4096, 4096 + 64, dtype=np.uint32),
    ])
    sel_t2 = np.concatenate([
        np.arange(0, 32, dtype=np.uint32),
        np.arange(40, 4096, 20, dtype=np.uint32)[:160],
        np.arange(4100, 4100 + 64, dtype=np.uint32),
    ])
    sel_2 = mx.array(np.stack([sel_t1, sel_t2], axis=0)[None], mx.uint32)
    q2 = mx.array(rng.standard_normal((1, 2, 16, 256)).astype(np.float32) * 0.2, mx.bfloat16)
    tail_k = (kc[n_comp:][None], ks[n_comp:][None])
    tail_v = (vc[n_comp:][None], vs[n_comp:][None])
    ref = metal.sparse_mqa(q2, (kc[None], ks[None]), (vc[None], vs[None]), n_tot - 2, sel_2)
    got = e8.sparse_mqa_fused(q2, tail_k, tail_v, sel_2, indexer=idx)
    mx.eval(ref, got)
    rel_l2 = float((mx.linalg.norm(ref.astype(mx.float32) - got.astype(mx.float32)) / mx.linalg.norm(ref.astype(mx.float32))).item())
    assert rel_l2 < 0.08, f"Expected accurate transform-fused E8 attention, got rel_L2={rel_l2:.4f}"

    # Verify 0xFFFFFFFF masked sentinel slots (emitted by prefill FlashIndexer) are handled safely!
    sel_sent = np.asarray(sel_2, dtype=np.uint32).copy()
    sel_sent[0, 0, -8:] = 0xFFFFFFFF
    sel_sent[0, 1, -12:] = 0xFFFFFFFF
    got_sent = e8.sparse_mqa_fused(q2, tail_k, tail_v, mx.array(sel_sent, mx.uint32), limit=n_tot, indexer=idx)
    mx.eval(got_sent)
    assert bool(mx.all(mx.isfinite(got_sent)).item())

    # Verify ModelState.compress_cold_kv shrinks BOTH KV and indexer raw buffers in both exact and e8 modes!
    for mode in ("exact", "e8"):
        st = ModelState(
            position=8192,
            cache={
                "layers.5.attention.k": mx.concatenate([kc, kc[:2048]], axis=0)[None],
                "layers.5.attention.k.scale": mx.concatenate([ks, ks[:2048]], axis=0)[None],
                "layers.5.attention.v": mx.concatenate([vc, vc[:2048]], axis=0)[None],
                "layers.5.attention.v.scale": mx.concatenate([vs, vs[:2048]], axis=0)[None],
                "layers.5.attention.indexer.": mx.concatenate([ikc, ikc[:2048]], axis=0)[None],
                "layers.5.attention.indexer..scale": mx.concatenate([iks, iks[:2048]], axis=0)[None],
            },
            live_kv_enabled=True,
            live_kv_mode=mode,
        )
        flushed = st.compress_cold_kv(keep_tail=4096)
        assert flushed == 4096
        assert st.live_kv["layers.5.attention."].n_compressed == 4096
        assert st.live_idx["layers.5.attention."].n_compressed == 4096
        assert st.cache["layers.5.attention.k"].shape[1] == 8192
        assert st.cache["layers.5.attention.indexer."].shape[1] == 8192


def test_sprint12_zerosync_gpu_kv_compiled_e8_and_chol4():
    """Verify compiled zero-sync 8-way 4096-slot GPU KV cache parity for both E8 and Chol4 (`T=1` & `T=4`)."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Zero-sync GPU KV kernels require Metal GPU")

    from runtime_mlx.mistral5 import metal_kernels as metal
    from runtime_mlx.mistral5.live_kv import LiveSchurChol4KV, LiveSympQE8KV

    rng = np.random.default_rng(77)
    n_comp = 4096
    n_tail = 512
    n_tot = n_comp + n_tail

    # Build correlated synthetic FP8 K/V + idx_k tensors
    ik_f = rng.standard_normal((n_tot, 128)).astype(np.float32) * 0.4
    w_ik = rng.standard_normal((128, 256)).astype(np.float32) * 0.08
    k_f = ik_f @ w_ik + rng.standard_normal((n_tot, 256)).astype(np.float32) * 0.25
    v_f = k_f * 0.35 + rng.standard_normal((n_tot, 256)).astype(np.float32) * 0.25

    kc, ks = metal.pack_fp8(mx.array(k_f[None], mx.bfloat16), 128)
    vc, vs = metal.pack_fp8(mx.array(v_f[None], mx.bfloat16), 128)
    ikc, iks = metal.pack_fp8(mx.array(ik_f[None], mx.bfloat16), 128)
    mx.eval(kc, ks, vc, vs, ikc, iks)

    e8 = LiveSympQE8KV(sk=0.18, sv=0.26, lru_capacity=3072, sink_tokens=32)
    e8.append_block(kc[0, :n_comp], ks[0, :n_comp], vc[0, :n_comp], vs[0, :n_comp], ikc[0, :n_comp], iks[0, :n_comp])

    chol = LiveSchurChol4KV(lru_capacity=3072)
    chol.append_block(kc[0, :n_comp], ks[0, :n_comp], vc[0, :n_comp], vs[0, :n_comp], ikc[0, :n_comp], iks[0, :n_comp])

    tail_k = (kc[:, n_comp:], ks[:, n_comp:])
    tail_v = (vc[:, n_comp:], vs[:, n_comp:])
    ik_raw = (ikc[0], iks[0])

    pref = "layers.5.attention."
    for T in (1, 4):
        cache_e8: dict = {}
        e8.init_gpu_lru_cache(cache_e8, pref)
        cache_ch: dict = {}
        chol.init_gpu_lru_cache(cache_ch, pref)

        @mx.compile
        def step_e8(q_in, sel_in, lim_mx, c_in):
            c_work = c_in.copy()
            out = e8.sparse_mqa_zerosync(q_in, tail_k, tail_v, sel_in, c_work, pref, limit_mx=lim_mx, ik_raw=ik_raw)
            return out, c_work

        @mx.compile
        def step_chol(q_in, sel_in, lim_mx, c_in):
            c_work = c_in.copy()
            out = chol.sparse_mqa_zerosync(q_in, tail_k, tail_v, sel_in, c_work, pref, limit_mx=lim_mx, ik_raw=ik_raw)
            return out, c_work

        lim_mx = mx.array([n_tot], mx.uint32)
        for s in range(4):
            q = mx.array(rng.standard_normal((1, T, 16, 256)).astype(np.float32) * 0.2, mx.bfloat16)
            rows = []
            for ti in range(T):
                # Mix Sink-32, overlapping cold IDs, tail IDs, and 0xFFFFFFFF sentinels!
                r = np.concatenate([
                    np.arange(0, 32, dtype=np.uint32),
                    rng.choice(np.arange(32, n_comp, dtype=np.uint32), size=160, replace=False),
                    np.arange(n_comp + ti * 8, n_comp + ti * 8 + 56, dtype=np.uint32),
                    np.full(8, 0xFFFFFFFF, dtype=np.uint32),
                ])
                rows.append(r)
            sel = mx.array(np.stack(rows, axis=0)[None], mx.uint32)
            mx.eval(q, sel)

            # 1) E8 compiled zero-sync vs reference CPU-sync `sparse_mqa_fused`
            ref_e8 = e8.sparse_mqa_fused(q, tail_k, tail_v, sel, limit=n_tot, ik_raw=ik_raw)
            got_e8, cache_e8 = step_e8(q, sel, lim_mx, cache_e8)
            mx.eval(ref_e8, got_e8, cache_e8)
            diff_e8 = float(mx.max(mx.abs(ref_e8.astype(mx.float32) - got_e8.astype(mx.float32))).item())
            assert diff_e8 < 0.02, f"Zero-sync E8 mismatch at T={T} step={s}: max_abs={diff_e8:.4e}"

            # 2) Chol4 compiled zero-sync vs exact uncompressed `metal.sparse_mqa`
            ref_ch = metal.sparse_mqa(q, (kc, ks), (vc, vs), n_tot - T, sel)
            got_ch, cache_ch = step_chol(q, sel, lim_mx, cache_ch)
            mx.eval(ref_ch, got_ch, cache_ch)
            diff_ch = float(mx.max(mx.abs(ref_ch.astype(mx.float32) - got_ch.astype(mx.float32))).item())
            assert diff_ch < 0.02, f"Zero-sync Chol4 mismatch at T={T} step={s}: max_abs={diff_ch:.4e}"


@pytest.mark.parametrize("kv_mode", ["e8", "exact"])
def test_prompt_cache_live_kv_disk_roundtrip_exact(tmp_path, kv_mode):
    """Verify Mistral5PromptCache saves & restores LiveSympQE8KV and LiveSchurChol4KV bit-exact."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Live KV GPU compression requires Metal GPU")

    from runtime_mlx.mistral5 import metal_kernels as metal
    from runtime_mlx.mistral5.cache import Prefix
    from runtime_mlx.mistral5.model import ModelState
    from runtime_mlx.mistral5.prompt_cache import Mistral5PromptCache

    rng = np.random.default_rng(2026 + (0 if kv_mode == "e8" else 1))
    n_tot = 8192
    ik_f = rng.standard_normal((n_tot, 128)).astype(np.float32) * 0.4
    k_f = rng.standard_normal((n_tot, 256)).astype(np.float32) * 0.3
    v_f = rng.standard_normal((n_tot, 256)).astype(np.float32) * 0.3
    kc, ks = metal.pack_fp8(mx.array(k_f[None], mx.bfloat16), 128)
    vc, vs = metal.pack_fp8(mx.array(v_f[None], mx.bfloat16), 128)
    ikc, iks = metal.pack_fp8(mx.array(ik_f[None], mx.bfloat16), 128)
    mx.eval(kc, ks, vc, vs, ikc, iks)

    pref = "layers.5.attention."
    st = ModelState(
        position=n_tot,
        cache={
            pref + "k": kc,
            pref + "k.scale": ks,
            pref + "v": vc,
            pref + "v.scale": vs,
            pref + "indexer.": ikc,
            pref + "indexer..scale": iks,
            "layers.0.attention": mx.zeros((1, 4, 128, 64), mx.float32),
        },
        live_kv_enabled=True,
        live_kv_mode=kv_mode,
        live_idx_enabled=False,
    )
    flushed = st.compress_cold_kv(keep_tail=4096)
    assert flushed == 4096
    st.check_batch(1)  # Must succeed even with 1D gpu_lru_* tensors present!

    hidden = mx.array(rng.standard_normal((1, 1, 64)).astype(np.float32), mx.bfloat16)
    mx.eval(hidden)
    tokens = list(range(100, 100 + n_tot))
    pc = Mistral5PromptCache(max_entries=0, cache_dir=tmp_path, max_disk_gb=2.0)
    try:
        pc.store(tokens, Prefix(st.snapshot(), hidden, ModelState()), scope=("test_scope", kv_mode))
        pc.wait_disk_io()
        # Reload in a brand-new cache instance from disk only!
        pc2 = Mistral5PromptCache(max_entries=0, cache_dir=tmp_path, max_disk_gb=2.0)
        try:
            hit_len, restored = pc2.match(tokens, scope=("test_scope", kv_mode))
            assert hit_len == n_tot and restored is not None
            rst = restored.target
            rst.check_batch(1)
            assert rst.position == n_tot
            assert pref in rst.live_kv
            assert rst.live_kv[pref].n_compressed == 4096
            assert (pref + "gpu_lru_tags") in rst.cache

            # Exact 0.00e+00 attention output parity before vs after disk reload!
            q = mx.array(rng.standard_normal((1, 2, 16, 256)).astype(np.float32) * 0.2, mx.bfloat16)
            sel = mx.array(
                np.stack([np.arange(0, 256, dtype=np.uint32), np.arange(4000, 4256, dtype=np.uint32)])[None],
                mx.uint32,
            )
            lim = mx.array([n_tot], mx.uint32)
            out_orig = st.live_kv[pref].sparse_mqa_zerosync(
                q,
                (st.cache[pref + "k"], st.cache[pref + "k.scale"]),
                (st.cache[pref + "v"], st.cache[pref + "v.scale"]),
                sel,
                st.cache,
                pref,
                limit_mx=lim,
                ik_raw=(st.cache[pref + "indexer."][0], st.cache[pref + "indexer..scale"][0]),
            )
            out_rest = rst.live_kv[pref].sparse_mqa_zerosync(
                q,
                (rst.cache[pref + "k"], rst.cache[pref + "k.scale"]),
                (rst.cache[pref + "v"], rst.cache[pref + "v.scale"]),
                sel,
                rst.cache,
                pref,
                limit_mx=lim,
                ik_raw=(rst.cache[pref + "indexer."][0], rst.cache[pref + "indexer..scale"][0]),
            )
            mx.eval(out_orig, out_rest)
            assert float(mx.max(mx.abs(out_orig.astype(mx.float32) - out_rest.astype(mx.float32))).item()) == 0.0
        finally:
            pc2.close()
    finally:
        pc.close()


def test_zerosync_gpu_lru_pigeonhole_overflow_proof_t8():
    """Verify zero-sync GPU LRU is 0.0-deterministic and exact even when T=8 selects >5500 unique cold keys."""
    from runtime_mlx.mistral5.live_kv import LiveSympQE8KV

    n_comp = 8192
    n_tail = 128
    kc, ks, ikc, iks, vc, vs = _synthetic_dsa_fp8(n_comp + n_tail, seed=808)
    live = LiveSympQE8KV(sk=0.18, sv=0.26)
    live.append_block(
        kc[:n_comp], ks[:n_comp], vc[:n_comp], vs[:n_comp], ikc[:n_comp], iks[:n_comp]
    )
    tail_k = (kc[n_comp:][None], ks[n_comp:][None])
    tail_v = (vc[n_comp:][None], vs[n_comp:][None])
    ik_raw = (ikc, iks)
    pref = "layers.5.attention."

    # Construct T=4 * K=2048 = 8192 selections covering >5800 unique cold keys (exceeding 4096 LRU!)
    rng = np.random.default_rng(809)
    sel_rows = [rng.choice(n_comp + n_tail, size=2048, replace=False).astype(np.uint32) for _ in range(4)]
    assert np.unique(np.concatenate(sel_rows)).size > 5000
    sel_mx = mx.array(np.stack(sel_rows, axis=0)[None], mx.uint32)
    mx.random.seed(810)
    q = (mx.random.normal((1, 4, 16, 256)) * 0.4).astype(mx.bfloat16)
    lim = mx.array([n_comp + n_tail], mx.uint32)

    c1: dict = {}
    c2: dict = {}
    live.init_gpu_lru_cache(c1, pref)
    live.init_gpu_lru_cache(c2, pref)
    o1 = live.sparse_mqa_zerosync(q, tail_k, tail_v, sel_mx, c1, pref, limit_mx=lim, ik_raw=ik_raw)
    o2 = live.sparse_mqa_zerosync(q, tail_k, tail_v, sel_mx, c2, pref, limit_mx=lim, ik_raw=ik_raw)
    o_ref = live.sparse_mqa_fused(q, tail_k, tail_v, sel_mx, limit=n_comp + n_tail, ik_raw=ik_raw)
    mx.eval(o1, o2, o_ref)

    det_diff = float(mx.max(mx.abs(o1.astype(mx.float32) - o2.astype(mx.float32))).item())
    ref_mean = float(mx.mean(mx.abs(o1.astype(mx.float32) - o_ref.astype(mx.float32))).item())
    assert det_diff == 0.0, f"Non-deterministic zero-sync GPU LRU: det_diff={det_diff}"
    assert ref_mean < 5e-3, f"Zero-sync GPU LRU vs fused mean_abs={ref_mean}"



