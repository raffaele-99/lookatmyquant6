"""Isolated bit-exact tests for Sprint 4 lossless NT KV codec and auto-arena budgeting."""
from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import numpy as np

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


def test_context_aware_arena_and_expert_window():
    ram_24g = 24 << 30
    base = int(11.0 * (1 << 30))
    # <= 64K keeps full arena; 256K / 512K / 1M trim cleanly to prevent 24 GiB swap.
    assert recommend_arena_bytes(32768, ram_24g, base) == base
    c256 = recommend_arena_bytes(262144, ram_24g, base, kv_compressed=False)
    c512 = recommend_arena_bytes(524288, ram_24g, base, kv_compressed=False)
    c512_c = recommend_arena_bytes(524288, ram_24g, base, kv_compressed=True)
    c512_e8 = recommend_arena_bytes(524288, ram_24g, base, kv_compressed="e8")
    c1m = recommend_arena_bytes(1048576, ram_24g, base, kv_compressed="e8")
    assert base > c256 > c512 >= int(4.5 * (1 << 30))
    assert c512_e8 > c512_c > c512  # live KV compression reclaims arena capacity!
    assert c1m >= int(4.5 * (1 << 30))
    # High-RAM (>= 64 GiB) machines never shrink.
    assert recommend_arena_bytes(524288, 64 << 30, base) == base

    class _DummyCache:
        capacity = 11_000_000_000

    assert expert_window(512, _DummyCache(), prompt_len=65536) == 16384
    assert expert_window(512, _DummyCache(), prompt_len=131072) == 16384
    assert expert_window(512, _DummyCache(), prompt_len=1048576) == 8192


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
