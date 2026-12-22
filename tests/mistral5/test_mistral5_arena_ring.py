"""Isolated unit and stress tests for Sprint 10 C11 FastArenaRing, Dual-FD UBC L2, and raw-idx live KV."""
from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.mistral5.arena_ring import FastArenaRing, load_arena_ring_lib
from runtime_mlx.mistral5.model import (
    ModelState,
    _Arena,
    _resolve_live_idx_policy,
)


def _make_synthetic_mixed_bank(tmp_path, stack: ExitStack, n_layers: int = 4, n_experts: int = 32):
    """Create tiny multi-rate expert files with unique uint32 fingerprints per (layer, expert)."""
    # 4 mixed record sizes (all multiples of 16 bytes for _blocks alignment)
    rate_sizes = {3: 1024, 4: 1280, 5: 1536, 6: 1792}
    rng = np.random.default_rng(12345)

    fds = {}
    ubc_fds = {}
    rates = {}
    rate_np = {}
    sizes = {}
    file_offsets = {}
    expected_words = {}

    for lyr in range(n_layers):
        r_ids = rng.choice([3, 4, 5, 6], size=n_experts, p=[0.6, 0.15, 0.12, 0.13]).tolist()
        szs = tuple(rate_sizes[r] for r in r_ids)
        offs = []
        pos = 0
        chunks = []
        for e, sz in enumerate(szs):
            offs.append(pos)
            pos += sz
            n_w = sz // 4
            # Unique deterministic fingerprint per (layer, expert, word_idx)
            base_tag = np.uint32(((lyr + 1) << 24) | ((e + 1) << 12))
            arr = base_tag + np.arange(n_w, dtype=np.uint32)
            expected_words[(lyr, e)] = arr
            chunks.append(arr.tobytes())
        fpath = tmp_path / f"experts_layer_{lyr:02d}.bin"
        fpath.write_bytes(b"".join(chunks))
        import os

        fd1 = os.open(fpath, os.O_RDONLY)
        fd2 = os.open(fpath, os.O_RDONLY)
        stack.callback(os.close, fd1)
        stack.callback(os.close, fd2)
        fds[lyr] = fd1
        ubc_fds[lyr] = fd2
        rates[lyr] = r_ids
        rate_np[lyr] = np.asarray(r_ids, dtype=np.uint8)
        sizes[lyr] = szs
        file_offsets[lyr] = offs

    bank = SimpleNamespace(
        mixed=True,
        layer_base=0,
        experts=n_experts,
        top_k=4,
        fds=fds,
        ubc_fds=ubc_fds,
        rates=rates,
        _rate_np=rate_np,
        sizes=sizes,
        file_offsets=file_offsets,
    )
    return bank, rate_sizes, expected_words


def test_c11_fast_arena_ring_bit_exact_reclaim_and_roundtrip(tmp_path):
    """Stress-test C11 FastArenaRing across multi-rate evictions, page reclaims, LA hits/cancels, and close()."""
    if load_arena_ring_lib() is None:
        pytest.skip("C compiler unavailable")

    rng = np.random.default_rng(7)
    with ExitStack() as stack:
        bank, rate_sizes, expected_words = _make_synthetic_mixed_bank(
            tmp_path, stack, n_layers=4, n_experts=32
        )
        # Deliberately tight capacity (~45% of total 180 KB) to force heavy eviction + cross-rate page reclaims!
        # Needs capacity >= 128 * max_sz (~230 KB) OR pass directly to FastArenaRing.
        # Use 84 KB so all 4 rates must share pages and reclaim dynamically!
        cap = 96 * 1024
        arena = _Arena(stack, capacity=cap, slots=None)
        for lyr in range(4):
            arena.register_layer(lyr, 32)
        size_counts = {sz: 32 for sz in rate_sizes.values()}
        arena.reserve(
            rate_sizes.values(),
            1,
            32,
            min_bytes=24 * 1024,
            size_counts=size_counts,
        )
        # Pre-populate a few hot experts via Python _Arena (simulating post-prefill state)
        for lyr in range(4):
            for e in range(4):
                sz = bank.sizes[lyr][e]
                arena.try_admit((lyr, e), sz, expected_words[(lyr, e)])
        arena.rebalance_hot()

        ring = FastArenaRing(
            arena,
            bank,
            ring_headroom_bytes=24 * 1024,
            num_workers=4,
            dyn_quota=True,
        )
        assert ring.verify_invariants() == 0

        # Run 120 decode steps (T=1 and T=4 mixed) across 4 layers with lookahead!
        for step in range(120):
            t_len = 1 if (step % 3 != 0) else 4
            for lyr in range(4):
                ids_np = np.stack(
                    [rng.choice(32, size=4, replace=False).astype(np.int32) for _ in range(t_len)],
                    axis=0,
                )
                (blks_mx, rates_mx), n_crit, _ = ring.resolve_layer(lyr, bank, ids_np)
                ring.join_layer(n_crit)

                # Submit lookahead for next layer (alternating true future hint + noisy scores)
                nxt = (lyr + 1) % 4
                scores = rng.standard_normal((t_len, 32)).astype(np.float32) * 0.1
                scores[:, :4] += 0.5
                ring.submit_lookahead(nxt, bank, scores)

                # Verify EVERY single byte in arena.slab matches the exact expert fingerprint!
                blks = np.asarray(blks_mx, dtype=np.uint32).reshape(-1)
                rts = np.asarray(rates_mx, dtype=np.uint8).reshape(-1)
                flat_ids = ids_np.reshape(-1)
                for idx_r, e in enumerate(flat_ids.tolist()):
                    woff = int(blks[idx_r]) * 4
                    exp_arr = expected_words[(lyr, e)]
                    got_arr = arena.host[woff : woff + exp_arr.size]
                    assert int(rts[idx_r]) == int(bank.rates[lyr][e])
                    assert np.array_equal(got_arr, exp_arr), (
                        f"Data mismatch at step={step} lyr={lyr} e={e}"
                    )

                assert ring.verify_invariants() == 0

        # Verify stats and zero-copy LA admission actually exercised
        ring.sync_stats_to_arena()
        assert arena.hits > 0
        assert arena.misses > 0
        assert ring.la_submitted > 0
        assert ring.zero_copy_admits > 0

        # Close and verify clean round-trip back to Python _Arena
        ring.close()
        assert len(arena.hot) > 0
        assert arena.used > 0
        for (akey, e), view in arena.hot.items():
            assert np.array_equal(view, expected_words[(akey, e)]), (
                f"Corrupted hot entry after close() for {(akey, e)}"
            )
            assert arena.block_offsets[(akey, e)] == arena.offsets[(akey, e)] >> 2


def test_live_idx_policy_and_multi_flush_raw_indexer(monkeypatch):
    """Verify raw FP8 idx_k is kept up to 256K and multi-flush compress_cold_kv slices ik_raw at n_comp."""
    monkeypatch.delenv("LAMQ_M5_LIVE_INDEXER", raising=False)
    assert _resolve_live_idx_policy(131072, True, "exact") is False
    assert _resolve_live_idx_policy(262144, True, "e8") is False
    assert _resolve_live_idx_policy(393216, True, "e8") is True
    assert _resolve_live_idx_policy(524288, True, "exact") is True
    assert _resolve_live_idx_policy(524288, False, "off") is False

    monkeypatch.setenv("LAMQ_M5_LIVE_INDEXER", "1")
    assert _resolve_live_idx_policy(131072, True, "exact") is True
    monkeypatch.setenv("LAMQ_M5_LIVE_INDEXER", "0")
    assert _resolve_live_idx_policy(524288, True, "exact") is False
    monkeypatch.delenv("LAMQ_M5_LIVE_INDEXER", raising=False)

    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required for LiveSchurChol4KV / LiveSympQE8KV")

    rng = np.random.default_rng(42)
    n_tot = 12288  # 2 consecutive 4096-token flushes + 4096 tail
    kc = mx.array(rng.integers(0, 256, size=(1, n_tot, 256), dtype=np.uint8))
    ks = mx.array(rng.integers(120, 134, size=(1, n_tot, 2), dtype=np.uint8))
    vc = mx.array(rng.integers(0, 256, size=(1, n_tot, 256), dtype=np.uint8))
    vs = mx.array(rng.integers(120, 134, size=(1, n_tot, 2), dtype=np.uint8))
    ikc = mx.array(rng.integers(0, 256, size=(1, n_tot, 128), dtype=np.uint8))
    iks = mx.array(rng.integers(120, 134, size=(1, n_tot, 1), dtype=np.uint8))
    mx.eval(kc, ks, vc, vs, ikc, iks)

    # Flush 1 at pos=8192, Flush 2 at pos=12288 with live_idx_enabled=False (raw FP8 idx_k retained!)
    st = ModelState(
        position=8192,
        cache={
            "layers.5.attention.k": kc[:, :8192],
            "layers.5.attention.k.scale": ks[:, :8192],
            "layers.5.attention.v": vc[:, :8192],
            "layers.5.attention.v.scale": vs[:, :8192],
            "layers.5.attention.indexer.": ikc[:, :8192],
            "layers.5.attention.indexer..scale": iks[:, :8192],
        },
        live_kv_enabled=True,
        live_kv_mode="exact",
        live_idx_enabled=False,
    )
    assert st.compress_cold_kv(keep_tail=4096) == 4096
    assert "layers.5.attention." not in st.live_idx
    assert st.live_kv["layers.5.attention."].n_compressed == 4096

    # Append next 4096 tokens cleanly (simulating second prefill window)
    st.cache["layers.5.attention.k"] = mx.concatenate([st.cache["layers.5.attention.k"][:, :4096], kc[:, 8192:]], axis=1)
    st.cache["layers.5.attention.k.scale"] = mx.concatenate([st.cache["layers.5.attention.k.scale"][:, :4096], ks[:, 8192:]], axis=1)
    st.cache["layers.5.attention.v"] = mx.concatenate([st.cache["layers.5.attention.v"][:, :4096], vc[:, 8192:]], axis=1)
    st.cache["layers.5.attention.v.scale"] = mx.concatenate([st.cache["layers.5.attention.v.scale"][:, :4096], vs[:, 8192:]], axis=1)
    st.cache["layers.5.attention.indexer."] = ikc
    st.cache["layers.5.attention.indexer..scale"] = iks
    st.position = 12288

    assert st.compress_cold_kv(keep_tail=4096) == 4096
    assert "layers.5.attention." not in st.live_idx
    live = st.live_kv["layers.5.attention."]
    assert live.n_compressed == 8192

    # Verify 100% bit-exact gather across BOTH compressed blocks (0..4095 and 4096..8191) using raw ik_raw!
    probe = mx.array([0, 17, 4095, 4096, 5123, 8191], mx.uint32)
    dk, dks, dv, dvs = live.gather_decode(
        probe, indexer=None, ik_raw=(ikc[0], iks[0])
    )
    mx.eval(dk, dks, dv, dvs)
    assert mx.array_equal(dk, kc[0][probe]).item()
    assert mx.array_equal(dks, ks[0][probe]).item()
    assert mx.array_equal(dv, vc[0][probe]).item()
    assert mx.array_equal(dvs, vs[0][probe]).item()


def test_sprint11_bf12_decode_and_online_oco_lookahead():
    """Verify bit-exact BF12 router decode and OnlineLookaheadPredictor OCO-AdaGrad + Bellman-Overhang."""
    from runtime_mlx.common.weight_codecs import encode_bf12_exact
    from runtime_mlx.mistral5.lookahead import OnlineLookaheadPredictor, _decode_bf12_to_f32

    rng = np.random.default_rng(99)
    # 1. Bit-exact BF12Matrix -> FP32 decode parity (including rare escapes!)
    w_f32 = (rng.standard_normal((32, 64)) * 0.15).astype(np.float32)
    w_f32[0, 3] = 1e-12   # forces escape exponent!
    w_f32[7, 41] = 250.0  # forces high-exponent escape!
    w_bf16 = mx.array(w_f32, mx.bfloat16)
    mx.eval(w_bf16)
    mat = encode_bf12_exact(w_bf16)
    assert mat is not None
    dec = _decode_bf12_to_f32(mat)
    ref = np.asarray(w_bf16.astype(mx.float32), dtype=np.float32)
    assert np.array_equal(dec, ref), "BF12 decode must be 0.00e+00 bit-exact"

    # 2. OnlineLookaheadPredictor end-to-end calibration, union law, and Bellman admission
    layers = [5, 7, 9, 12]
    n_exp = 64
    biases = np.zeros((4, n_exp), dtype=np.float32)
    wn_ratio = np.ones((4, n_exp), dtype=np.float32)
    bilin_u = {li: (rng.standard_normal((n_exp, 8)) * 0.2).astype(np.float16) for li in range(1, 4)}
    bilin_v = {li: (rng.standard_normal((8, n_exp)) * 0.2).astype(np.float16) for li in range(1, 4)}
    pred = OnlineLookaheadPredictor(
        layers, n_exp, biases, wn_ratio, bilin_u, bilin_v, top_k=10, scan_k=24
    )

    class _FakeRing:
        active_la_count = 0

        def check_absent(self, layer, ids):
            # Mark experts >= 16 as cold
            return ids >= 16

    fake = _FakeRing()
    # Strong signal on cold experts [18, 22] at T=1 and [18, 22, 25] at T=4
    for step in range(12):
        scores_t1 = rng.uniform(0.05, 0.25, size=(1, n_exp)).astype(np.float32)
        scores_t1[0, :8] += 0.65  # hot top-8
        scores_t1[0, [18, 22]] += 0.70  # strong cold top-2
        admitted = pred.select_candidates(7, scores_t1, fake, is_dsa_target=False)
        assert 18 in admitted and 22 in admitted
        pred.observe_truth(7, np.array([0, 1, 2, 3, 4, 5, 6, 7, 18, 22], dtype=np.int32))

    # T=4 probabilistic union law: each token boosts a distinct cold expert
    scores_t4 = rng.uniform(0.05, 0.20, size=(4, n_exp)).astype(np.float32)
    scores_t4[:, :8] += 0.60
    scores_t4[0, 18] += 0.72
    scores_t4[1, 22] += 0.72
    scores_t4[2, 25] += 0.72
    admitted_t4 = pred.select_candidates(12, scores_t4, fake, is_dsa_target=True)
    assert len(admitted_t4) >= 3
    assert set([18, 22, 25]).issubset(set(admitted_t4.tolist()))

