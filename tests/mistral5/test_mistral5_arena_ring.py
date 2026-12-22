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


def test_c11_fast_arena_ring_split_resolve_invariants(tmp_path):
    """Verify split ready/pending resolution, ST_FALLBACK_INFLIGHT safety, and exact pre-join reads."""
    if load_arena_ring_lib() is None:
        pytest.skip("C compiler unavailable")

    rng = np.random.default_rng(2026)
    with ExitStack() as stack:
        bank, rate_sizes, expected_words = _make_synthetic_mixed_bank(
            tmp_path, stack, n_layers=4, n_experts=32
        )
        cap = 96 * 1024
        arena = _Arena(stack, capacity=cap, slots=None)
        for lyr in range(4):
            arena.register_layer(lyr, 32)
        arena.reserve(
            rate_sizes.values(),
            1,
            32,
            min_bytes=24 * 1024,
            size_counts={sz: 32 for sz in rate_sizes.values()},
        )
        for lyr in range(4):
            for e in range(6):
                arena.try_admit((lyr, e), bank.sizes[lyr][e], expected_words[(lyr, e)])
        arena.rebalance_hot()

        ring = FastArenaRing(
            arena,
            bank,
            ring_headroom_bytes=24 * 1024,
            num_workers=4,
            dyn_quota=True,
        )
        assert ring.verify_invariants() == 0

        saw_both = 0
        saw_all_ready = 0
        saw_all_pend = 0

        for step in range(96):
            t_len = [1, 2, 4, 8][step % 4]
            for lyr in range(4):
                if step == 0 and lyr == 0:
                    # Force 100% ready (experts 0..3 pre-admitted)
                    ids_np = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (t_len, 1))
                elif step == 1 and lyr == 1:
                    # Force 100% pending (experts 24..27 cold)
                    ids_np = np.tile(np.array([[24, 25, 26, 27]], dtype=np.int32), (t_len, 1))
                else:
                    ids_np = np.stack(
                        [
                            rng.choice(32, size=4, replace=False).astype(np.int32)
                            for _ in range(t_len)
                        ],
                        axis=0,
                    )

                (ready, pend, inv_perm_mx, max_m), n_crit = ring.resolve_layer_split(
                    lyr, bank, ids_np, top_k=4
                )
                # Invariants MUST hold even BEFORE join_layer while ST_FALLBACK_INFLIGHT is active!
                assert ring.verify_invariants() == 0

                if ready is not None and pend is not None:
                    saw_both += 1
                elif ready is not None:
                    saw_all_ready += 1
                else:
                    saw_all_pend += 1

                inv_perm = np.asarray(inv_perm_mx, dtype=np.uint32)
                flat_ids = ids_np.reshape(-1)
                n_routes = int(flat_ids.size)
                assert sorted(inv_perm.tolist()) == list(range(n_routes))

                # BEFORE join_layer: EVERY ready slot MUST already contain 100% valid bytes!
                def _unpack_group_map(grp, max_m_val):
                    out_map: dict[int, tuple[int, int, int]] = {}
                    if grp is None:
                        return out_map, 0
                    g_r3, g_oth = grp
                    cur_base = 0
                    if g_r3 is not None:
                        rb, rc, rs, rtok, n_ru, n_rr_sub = g_r3
                        rb_np = np.asarray(rb, dtype=np.uint32)
                        rc_np = np.asarray(rc, dtype=np.uint32)
                        rs_np = np.asarray(rs, dtype=np.uint8)
                        rtok_np = np.asarray(rtok, dtype=np.uint8)
                        for u in range(n_ru):
                            woff = int(rb_np[u]) * 4
                            for mi in range(int(rc_np[u])):
                                lrow = int(rs_np[u * max_m_val + mi])
                                out_map[cur_base + lrow] = (woff, 3, int(rtok_np[lrow]))
                        cur_base += n_rr_sub
                    if g_oth is not None:
                        ob, or_, oc, os_, otok, n_ou, n_or_sub = g_oth
                        ob_np = np.asarray(ob, dtype=np.uint32)
                        or_np = np.asarray(or_, dtype=np.uint8)
                        oc_np = np.asarray(oc, dtype=np.uint32)
                        os_np = np.asarray(os_, dtype=np.uint8)
                        otok_np = np.asarray(otok, dtype=np.uint8)
                        for u in range(n_ou):
                            woff = int(ob_np[u]) * 4
                            rt = int(or_np[u])
                            if g_r3 is not None:
                                assert rt != 3
                            for mi in range(int(oc_np[u])):
                                lrow = int(os_np[u * max_m_val + mi])
                                out_map[cur_base + lrow] = (woff, rt, int(otok_np[lrow]))
                        cur_base += n_or_sub
                    assert len(out_map) == cur_base
                    return out_map, cur_base

                ready_map, n_rr = _unpack_group_map(ready, max_m)
                if ready is not None:
                    for r_idx, p_row in enumerate(inv_perm.tolist()):
                        if p_row < n_rr:
                            woff, rt, tok = ready_map[p_row]
                            e = int(flat_ids[r_idx])
                            assert tok == r_idx // 4
                            assert rt == int(bank.rates[lyr][e])
                            exp_arr = expected_words[(lyr, e)]
                            got_arr = arena.host[woff : woff + exp_arr.size]
                            assert np.array_equal(got_arr, exp_arr), (
                                f"Pre-join ready corruption at step={step} lyr={lyr} e={e}"
                            )

                ring.join_layer(n_crit)
                assert ring.verify_invariants() == 0

                # AFTER join_layer: EVERY pending slot MUST match exact fingerprint!
                pend_map, n_pr = _unpack_group_map(pend, max_m)
                assert n_rr + n_pr == n_routes
                if pend is not None:
                    for r_idx, p_row in enumerate(inv_perm.tolist()):
                        if p_row >= n_rr:
                            woff, rt, tok = pend_map[p_row - n_rr]
                            e = int(flat_ids[r_idx])
                            assert tok == r_idx // 4
                            assert rt == int(bank.rates[lyr][e])
                            exp_arr = expected_words[(lyr, e)]
                            got_arr = arena.host[woff : woff + exp_arr.size]
                            assert np.array_equal(got_arr, exp_arr), (
                                f"Post-join pend corruption at step={step} lyr={lyr} e={e}"
                            )

                nxt = (lyr + 1) % 4
                scores = rng.standard_normal((t_len, 32)).astype(np.float32) * 0.1
                scores[:, :6] += 0.5
                ring.submit_lookahead(nxt, bank, scores)

        assert saw_both > 0 and saw_all_ready > 0 and saw_all_pend > 0
        ring.close()
        for (akey, e), view in arena.hot.items():
            assert np.array_equal(view, expected_words[(akey, e)])


def test_split_mixed_moe_bit_exact_parity():
    """Verify Pass A + Pass B + weighted_sum_rmsnorm_perm is 0.00e+00 bit-exact vs unsplit mixed_moe."""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required for Fiber128 Metal kernels")

    from runtime_mlx.mistral5 import MIXED_RATES
    from runtime_mlx.mistral5 import metal_kernels as metal

    rng = np.random.default_rng(777)
    dim, inter, top = 768, 4096, 10
    n_experts = 21  # 3 experts of each of all 7 mixed rates (0..6)

    # Build a valid synthetic mixed slab covering ALL 7 rates (rtr1..rtr2p5)!
    books_np = (rng.standard_normal((7, 4096)) * 0.25).astype(np.float16)
    books_np[4] = books_np[3]
    books_np[5] = books_np[3]
    books_np[6] = books_np[3]
    books = mx.array(books_np, mx.float16)
    fiber128 = metal.mixed_fiber128_tables(books)
    assert fiber128 is not None
    expert_rates = [i % 7 for i in range(n_experts)]
    rec_words = [metal.expert_bytes(dim, inter, MIXED_RATES[r]) // 4 for r in expert_rates]
    # Align each expert to 4 words (16 bytes) for block_offset = word_off >> 2
    offsets_w = []
    cur = 0
    for nw in rec_words:
        aligned = (nw + 3) & ~3
        offsets_w.append(cur)
        cur += aligned
    slab_np = rng.integers(0, 0xFFFFFFFF, size=cur, dtype=np.uint32)
    # Set valid finite FP16 scales (0.05..0.2) inside every expert's W1 & W2 scale regions!
    for idx_e, r in enumerate(expert_rates):
        w_off = offsets_w[idx_e]
        width = 8 + 2 * r
        s1 = (dim * width + 255) // 256
        s2 = (inter * width + 255) // 256
        w1_sc_w = w_off + inter * s1
        w2_start = w_off + inter * s1 + inter // 2
        w2_sc_w = w2_start + dim * s2
        sc1 = rng.uniform(0.05, 0.2, size=inter).astype(np.float16).view(np.uint32)
        sc2 = rng.uniform(0.05, 0.2, size=dim).astype(np.float16).view(np.uint32)
        slab_np[w1_sc_w : w1_sc_w + sc1.size] = sc1
        slab_np[w2_sc_w : w2_sc_w + sc2.size] = sc2

    slab = mx.array(slab_np, mx.uint32)
    norm_w = mx.array(rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32), mx.bfloat16)
    mx.eval(slab, books, norm_w, fiber128[0], fiber128[1])

    for t_len in (1, 2, 4, 8):
        x = mx.array(rng.standard_normal((1, t_len, dim)).astype(np.float32) * 0.5, mx.bfloat16)
        weights = mx.array(rng.uniform(0.05, 0.5, size=(1, t_len, top)).astype(np.float32), mx.float32)
        ids_np = np.stack(
            [rng.choice(n_experts, size=top, replace=False).astype(np.int32) for _ in range(t_len)],
            axis=0,
        ).reshape(1, t_len, top)
        blks_np = np.array([offsets_w[e] >> 2 for e in ids_np.reshape(-1)], dtype=np.uint32).reshape(ids_np.shape)
        rts_np = np.array([expert_rates[e] for e in ids_np.reshape(-1)], dtype=np.uint8).reshape(ids_np.shape)

        # Reference unsplit output
        ref_raw = metal.mixed_moe(
            x,
            (slab, mx.array(blks_np, mx.uint32), mx.array(rts_np, mx.uint8)),
            None,
            books,
            inter,
            fiber128=fiber128,
        )
        ref_out = metal.weighted_sum_rmsnorm(ref_raw, weights, norm_w)
        mx.eval(ref_out)

        # Split into 0%, ~65%, and 100% ready partitions (by unique expert)
        uniq_list = sorted(set(ids_np.reshape(-1).tolist()))
        max_m = 4 if t_len <= 4 else 8
        z1 = metal.mixed_moe_rotate_input(x)
        for frac in (0.0, 0.65, 1.0):
            cut = int(round(len(uniq_list) * frac))
            ready_set = set(uniq_list[:cut])
            flat_ids = ids_np.reshape(-1).tolist()

            def _pack_split_r3(wanted_ready: bool, base_row: int):
                inv = {}
                cur_base = 0
                grps = []
                for want_r3 in (True, False):
                    u_b, u_r, u_c, u_s, s_tok = [], [], [], [], []
                    cur_row = 0
                    for e in uniq_list:
                        if (e in ready_set) != wanted_ready:
                            continue
                        if (expert_rates[e] == 3) != want_r3:
                            continue
                        r_idxs = [ri for ri, ev in enumerate(flat_ids) if ev == e]
                        u_b.append(offsets_w[e] >> 2)
                        u_r.append(expert_rates[e])
                        u_c.append(len(r_idxs))
                        slots_row = [0] * max_m
                        for mi, ri in enumerate(r_idxs):
                            slots_row[mi] = cur_row
                            s_tok.append(ri // top)
                            inv[ri] = base_row + cur_base + cur_row
                            cur_row += 1
                        u_s.extend(slots_row)
                    if u_b:
                        if want_r3:
                            grps.append((
                                mx.array(u_b, mx.uint32),
                                mx.array(u_c, mx.uint32),
                                mx.array(u_s, mx.uint8),
                                mx.array(s_tok, mx.uint8),
                                len(u_b),
                                cur_row,
                            ))
                        else:
                            grps.append((
                                mx.array(u_b, mx.uint32),
                                mx.array(u_r, mx.uint8),
                                mx.array(u_c, mx.uint32),
                                mx.array(u_s, mx.uint8),
                                mx.array(s_tok, mx.uint8),
                                len(u_b),
                                cur_row,
                            ))
                    else:
                        grps.append(None)
                    cur_base += cur_row
                grp = (grps[0], grps[1]) if (grps[0] is not None or grps[1] is not None) else None
                return grp, cur_base, inv

            grp_r, n_rr, inv_r = _pack_split_r3(True, 0)
            grp_p, n_pr, inv_p = _pack_split_r3(False, n_rr)
            inv_perm = [0] * len(flat_ids)
            for ri, dst in inv_r.items():
                inv_perm[ri] = dst
            for ri, dst in inv_p.items():
                inv_perm[ri] = dst

            out_r = (
                metal.mixed_moe_run_split_group(
                    z1, slab, grp_r, books, inter, top=top, max_m=max_m, fiber128=fiber128
                )
                if grp_r is not None
                else None
            )
            out_p = (
                metal.mixed_moe_run_split_group(
                    z1, slab, grp_p, books, inter, top=top, max_m=max_m, fiber128=fiber128
                )
                if grp_p is not None
                else None
            )
            if out_r is not None and out_p is not None:
                out_all = mx.concatenate([out_r, out_p], axis=0)
            else:
                out_all = out_r if out_r is not None else out_p
            got_out = metal.weighted_sum_rmsnorm_perm(
                out_all, mx.array(inv_perm, mx.uint32), weights, norm_w
            )
            mx.eval(got_out)
            assert mx.array_equal(got_out, ref_out).item(), (
                f"Split MoE mismatch at T={t_len}, frac={frac}"
            )


def test_c11_oco_predictor_calibration_and_queue_accounting(tmp_path):
    """Verify C11 OCO predictor, per-token supervision, P1 promotion, immediate cancel, and queue conservation."""
    if load_arena_ring_lib() is None:
        pytest.skip("C compiler unavailable")

    from runtime_mlx.mistral5.lookahead import OnlineLookaheadPredictor

    rng = np.random.default_rng(314)
    n_layers, n_exp, top_k = 4, 32, 4
    with ExitStack() as stack:
        bank, rate_sizes, expected_words = _make_synthetic_mixed_bank(
            tmp_path, stack, n_layers=n_layers, n_experts=n_exp
        )
        cap = 96 * 1024
        arena = _Arena(stack, capacity=cap, slots=None)
        for lyr in range(n_layers):
            arena.register_layer(lyr, n_exp)
        arena.reserve(
            rate_sizes.values(),
            1,
            n_exp,
            min_bytes=24 * 1024,
            size_counts={sz: n_exp for sz in rate_sizes.values()},
        )
        for lyr in range(n_layers):
            for e in range(4):
                arena.try_admit((lyr, e), bank.sizes[lyr][e], expected_words[(lyr, e)])
        arena.rebalance_hot()

        biases = rng.uniform(-0.1, 0.1, size=(n_layers, n_exp)).astype(np.float32)
        wn_ratio = rng.uniform(0.8, 1.2, size=(n_layers, n_exp)).astype(np.float32)
        bilin_u = {li: (rng.standard_normal((n_exp, 8)) * 0.2).astype(np.float16) for li in range(1, n_layers)}
        bilin_v = {li: (rng.standard_normal((8, n_exp)) * 0.2).astype(np.float16) for li in range(1, n_layers)}

        pred = OnlineLookaheadPredictor(
            list(range(n_layers)), n_exp, biases, wn_ratio, bilin_u, bilin_v, top_k=top_k, scan_k=16
        )
        w0 = pred.w.copy()

        ring = FastArenaRing(arena, bank, ring_headroom_bytes=24 * 1024, num_workers=4, dyn_quota=True)
        ring.predictor = pred
        assert ring._c_pred_active is True

        for step in range(40):
            t_len = 1 if step % 2 == 0 else 4
            for lyr in range(n_layers):
                ids_np = np.stack(
                    [rng.choice(n_exp, size=top_k, replace=False).astype(np.int32) for _ in range(t_len)],
                    axis=0,
                )
                _, n_crit = ring.resolve_layer_split(lyr, bank, ids_np, top_k=top_k)
                nxt = (lyr + 1) % n_layers
                scores = rng.uniform(0.05, 0.25, size=(t_len, n_exp)).astype(np.float32)
                scores[:, :4] += 0.55
                scores[:, 12:16] += 0.65
                ring.prepare_lookahead(nxt, scores, is_dsa_target=(nxt == 0))
                ring.join_layer(n_crit)
                ring.commit_lookahead(nxt)
                assert ring.verify_invariants() == 0

        # Ensure live service EWMA updated and round-trip export persists OCO weights back to Python
        assert 0.04 <= ring.service_ms_ewma <= 2.0
        assert ring.la_submitted > 0
        ring.close()
        assert not np.allclose(pred.w, w0), "C11 OCO-AdaGrad weights must update and export on close()"
        assert np.all(np.isfinite(pred.w))
        assert np.all(np.isfinite(pred.b_layer))
        assert float(pred.online_freq.sum()) > 0.0
        for (akey, e), view in arena.hot.items():
            assert np.array_equal(view, expected_words[(akey, e)])


def test_routing_hist_roundtrip_and_dual_fd_kkt():
    """Verify compact zlib routing histogram encode/apply round-trip (~18 KB, 0 MB extra RAM)."""
    from collections import defaultdict
    from runtime_mlx.mistral5.prompt_cache import _apply_routing_hist, _encode_routing_hist

    freq = {(5, 3): 42.0, (5, 19): 17.0, (7, 0): 120.0, (7, 511): 5.0}
    rt_src = SimpleNamespace(
        cache=SimpleNamespace(freq=freq, layer_routes=defaultdict(float)),
        target=SimpleNamespace(
            bank=SimpleNamespace(fds={5: 1, 7: 2}, experts=512, layer_base=0),
            _la_predictor=None,
        ),
    )
    hist = _encode_routing_hist((rt_src, True, 4096))
    assert hist is not None
    assert hist["layers"] == [5, 7]
    assert len(hist["zlib_b64"]) < 512  # heavily compressed!

    rt_dst = SimpleNamespace(
        cache=SimpleNamespace(freq={}, layer_routes=defaultdict(float), _lookahead_ring=None),
        target=SimpleNamespace(
            bank=SimpleNamespace(fds={5: 1, 7: 2}, experts=512, layer_base=0),
            _la_predictor=SimpleNamespace(
                layer_to_li={5: 0, 7: 1},
                online_freq=np.zeros((2, 512), dtype=np.float32),
            ),
        ),
    )
    _apply_routing_hist((rt_dst, True, 4096), hist)
    assert rt_dst.cache.freq[(5, 3)] == 42.0
    assert rt_dst.cache.freq[(7, 0)] == 120.0
    assert rt_dst.cache.layer_routes[5] == 59.0
    assert rt_dst.cache.layer_routes[7] == 125.0
    assert float(rt_dst.target._la_predictor.online_freq[0, 3]) == 42.0
    assert float(rt_dst.target._la_predictor.online_freq[1, 511]) == 5.0


def test_fused_lm6_touter_fp32_bit_exact_and_live_kv_sig_eviction():
    """Verify zero-spill FusedLM6 FP32 kernel (T=2..8) is 0.00e+00 bit-exact and _live_kv_sig evicts stale closures."""
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required for FusedLM6 Metal kernels")

    from runtime_mlx.mistral5 import metal_kernels as metal
    from runtime_mlx.mistral5.model import _Decoder

    rng = np.random.default_rng(999)
    n = 512
    splits = (64, 96, 64)
    row_bytes = (n * 6) // 8
    table = mx.array(rng.standard_normal((64,)).astype(np.float16) * 0.2, mx.float16)
    parts = []
    for idx, m in enumerate(splits):
        codes = mx.array(rng.integers(0, 256, size=(m, row_bytes), dtype=np.uint8))
        scales = mx.array(rng.uniform(0.05, 0.25, size=(m,)).astype(np.float16), mx.float16)
        parts.append({"rate": "lm6", "shape": (m, n), "codes": codes, "scales": scales, "seed": idx + 1, "block": 0})
    flm6 = metal.build_fused_lm6(parts, table)
    assert flm6 is not None

    for t_len in (2, 4, 6, 7, 8):
        x = mx.array(rng.standard_normal((1, t_len, n)).astype(np.float32) * 0.4, mx.bfloat16)
        mx.eval(x)
        got = metal.fused_lm6_call(x, flm6)
        # Reference using original _lm6_fused_bf16_kernel (sg=4, rps=2, fp32=True)
        z = mx.contiguous(metal._rotate_fused_lm6(x, flm6))
        gx = (flm6.rows // 8) * 128
        ref_cat = metal._lm6_fused_bf16_kernel(4, 2, True, False)(
            inputs=[z, flm6.codes, flm6.scales, flm6.book16, flm6.tg_part_8],
            template=[("M_ROWS", flm6.rows), ("N_COLS", n), ("BATCH", t_len)],
            grid=(gx, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t_len, flm6.rows)],
            output_dtypes=[mx.bfloat16],
        )[0].reshape(1, t_len, flm6.rows)
        got_cat = mx.concatenate(got, axis=-1)
        mx.eval(got_cat, ref_cat)
        assert mx.array_equal(got_cat, ref_cat).item(), f"FusedLM6 t-outer mismatch at T={t_len}"

    # Verify _live_kv_sig distinguishes equal-length distinct LiveKV instances and evicts old closures!
    dummy = object.__new__(_Decoder)
    dummy.graphs = {}
    kv_a = {"layers.5.attention.": SimpleNamespace(n_compressed=126976)}
    kv_b = {"layers.5.attention.": SimpleNamespace(n_compressed=126976)}
    sig_a = dummy._live_kv_sig(kv_a)
    dummy.graphs[("stream_la_sp_zkv", True, True, None, sig_a)] = "graph_a"
    sig_b = dummy._live_kv_sig(kv_b)
    assert sig_a != sig_b
    assert ("stream_la_sp_zkv", True, True, None, sig_a) not in dummy.graphs





