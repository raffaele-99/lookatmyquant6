"""Isolated unit tests for Sprint 5 pebble-optimal prefill, fused HC kernels, and arena aliasing."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from runtime_mlx.mistral5 import metal_kernels as metal
from runtime_mlx.mistral5.model import _Arena


def test_compiled_clamped_relu2_bit_exact_and_nested_compile():
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((1, 128, 512)).astype(np.float32) * 10.0
    x = mx.array(x_np).astype(mx.bfloat16)

    for routed in (False, True):
        got = metal.clamped_relu2(x, routed=routed)
        z = 16 * mx.tanh(x.astype(mx.float32) / 16)
        if routed:
            z = z.astype(x.dtype).astype(mx.float32)
        ref = mx.square(mx.maximum(z, 0)).astype(x.dtype)
        mx.eval(got, ref)
        assert np.array_equal(
            np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16))
        ), f"Bit mismatch in clamped_relu2(routed={routed})"

    # Ensure nested mx.compile works cleanly (used inside _stream_graph / _stream_draft).
    fn = mx.compile(lambda t: metal.clamped_relu2(t, routed=False))
    got_c = fn(x)
    ref_c = metal.clamped_relu2(x, routed=False)
    mx.eval(got_c, ref_c)
    assert np.array_equal(
        np.asarray(got_c.view(mx.uint16)), np.asarray(ref_c.view(mx.uint16))
    )


def test_fused_hyper_connection_kernels_bit_exact():
    rng = np.random.default_rng(7)
    b, t, s_cnt, d = 1, 32, 3, 512
    streams = mx.array(rng.standard_normal((b, t, s_cnt, d))).astype(mx.bfloat16)
    upd = mx.array(rng.standard_normal((b, t, d))).astype(mx.bfloat16)
    routed = mx.array(rng.standard_normal((b, t, d))).astype(mx.bfloat16)
    shared = mx.array(rng.standard_normal((b, t, d))).astype(mx.bfloat16)
    write_w = mx.array([0.85, 1.12, 0.43], mx.float32)
    keep_w = mx.array([0.96, 0.91, 0.98], mx.float32)
    factors = mx.array([0.31, 0.54, 0.19], mx.bfloat16)
    norm_w = mx.array(rng.uniform(0.5, 1.5, size=(d,))).astype(mx.bfloat16)
    mx.eval(streams, upd, routed, shared, write_w, keep_w, factors, norm_w)

    # 1. fused_write_read_norm
    ns_ref = metal.residual_write(streams, upd, write_w, keep_w)
    rn_ref = metal.read_norm(ns_ref, factors, norm_w)
    ns_got, rn_got = metal.fused_write_read_norm(
        streams, upd, write_w, keep_w, factors, norm_w
    )
    mx.eval(ns_ref, rn_ref, ns_got, rn_got)
    assert np.array_equal(
        np.asarray(ns_got.view(mx.uint16)), np.asarray(ns_ref.view(mx.uint16))
    )
    assert np.array_equal(
        np.asarray(rn_got.view(mx.uint16)), np.asarray(rn_ref.view(mx.uint16))
    )

    # 2. fused_combine_write_read_norm
    comb_u = routed.astype(mx.float32) + shared.astype(mx.float32)
    ns2_ref = metal.residual_write(streams, comb_u, write_w, keep_w)
    rn2_ref = metal.read_norm(ns2_ref, factors, norm_w)
    ns2_got, rn2_got = metal.fused_combine_write_read_norm(
        streams, routed, shared, write_w, keep_w, factors, norm_w
    )
    mx.eval(ns2_ref, rn2_ref, ns2_got, rn2_got)
    assert np.array_equal(
        np.asarray(ns2_got.view(mx.uint16)), np.asarray(ns2_ref.view(mx.uint16))
    )
    assert np.array_equal(
        np.asarray(rn2_got.view(mx.uint16)), np.asarray(rn2_ref.view(mx.uint16))
    )

    # 3. fused_combine_write
    ns3_got = metal.fused_combine_write(streams, routed, shared, write_w, keep_w)
    mx.eval(ns3_got)
    assert np.array_equal(
        np.asarray(ns3_got.view(mx.uint16)), np.asarray(ns2_ref.view(mx.uint16))
    )


def test_sparse_mqa_dense_subtile_bit_exact():
    rng = np.random.default_rng(123)
    b, t, h, d = 1, 512, 16, 256
    q = mx.array(rng.standard_normal((b, t, h, d)) * 0.2).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((b, t, d)) * 0.2).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((b, t, d)) * 0.2).astype(mx.bfloat16)
    mx.eval(q, k, v)

    got = metal.sparse_mqa(q, k, v, position=0, indices=None, cursor=None)
    ref = mx.fast.scaled_dot_product_attention(
        q.swapaxes(1, 2).astype(mx.float32),
        k[:, None].astype(mx.float32),
        v[:, None].astype(mx.float32),
        scale=d**-0.5,
        mask="causal",
    ).swapaxes(1, 2).astype(q.dtype)
    mx.eval(got, ref)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert diff == 0.0, f"Dense sub-tiled SDPA drift: {diff}"


def test_arena_borrow_prefill_bufs_zero_copy_and_fallback():
    from contextlib import ExitStack

    sizes = [1385984, 1582592, 1779200, 1975808]
    with ExitStack() as stack:
        # Large enough mixed arena with bypass headroom -> borrows zero-copy from slab.
        arena = _Arena(stack, 450_000_000, None)
        arena.reserve(sizes, 512)
        assert arena._bypass_headroom > 0
        pages_before = len(arena.pages)
        bufs, release = arena.borrow_prefill_bufs(32 << 20)
        assert len(bufs) == 2
        assert len(arena.pages) < pages_before
        # Verify genuine zero-copy aliasing into arena.slab!
        assert np.shares_memory(np.asarray(bufs[0]), arena.host)
        assert np.shares_memory(np.asarray(bufs[1]), arena.host)
        release()
        assert len(arena.pages) == pages_before
        # Idempotent release!
        release()
        assert len(arena.pages) == pages_before

        # Tiny arena without surplus pages -> safely allocates standalone fallback buffers.
        tiny = _Arena(stack, 8_000_000, None)
        tiny.reserve([1385984, 1582592], 512)
        pages_tiny = len(tiny.pages)
        bufs_t, rel_t = tiny.borrow_prefill_bufs(8 << 20)
        assert len(bufs_t) == 2
        assert len(tiny.pages) == pages_tiny
        rel_t()
        assert len(tiny.pages) == pages_tiny


def test_lookahead_ring_zero_extra_ram_confirmed_admission_and_lifecycle(tmp_path):
    from contextlib import ExitStack
    from types import SimpleNamespace
    import os

    # Create a tiny mixed-rate binary file on disk with deterministic expert payloads.
    s0, s1 = 16384, 20480
    n_exp = 192
    rates_l5 = [3 if i % 2 == 0 else 4 for i in range(n_exp)]
    sizes_l5 = tuple(s0 if r == 3 else s1 for r in rates_l5)
    offs_l5 = []
    p5 = tmp_path / "l5.bin"
    with open(p5, "wb") as f:
        cur = 0
        for e, sz in enumerate(sizes_l5):
            offs_l5.append(cur)
            payload = np.full(sz // 4, 0xA5000000 | e, dtype=np.uint32)
            f.write(payload.tobytes())
            cur += sz

    with ExitStack() as stack:
        arena = _Arena(stack, 8_000_000, None)
        arena.reserve([s0, s1], n_exp)
        arena.register_layer(5, n_exp)
        arena.register_layer(7, n_exp)
        orig_cap = arena.capacity
        slab_bytes = arena.slab.nbytes

        fd5 = os.open(p5, os.O_RDONLY)
        stack.callback(os.close, fd5)
        bank = SimpleNamespace(
            layer_base=0,
            top_k=4,
            fds={5: fd5, 7: fd5},
            sizes={5: sizes_l5, 7: sizes_l5},
            file_offsets={5: offs_l5, 7: offs_l5},
            _rate_np={5: np.array(rates_l5, dtype=np.uint8), 7: np.array(rates_l5, dtype=np.uint8)},
        )

        ring = arena.get_lookahead_ring(n_slots=16)
        assert ring is not None
        assert arena.slab.nbytes == slab_bytes  # 0 B extra Metal RAM!

        # Submit lookahead for Layer 5: experts [0, 1, 2, 3] clearly above threshold
        scores = np.zeros((1, n_exp), dtype=np.float32)
        scores[0, :6] = [0.9, 0.85, 0.8, 0.75, 0.2, 0.1]
        ring.submit_lookahead(5, bank, scores, tau=0.015, max_k=6)
        assert ring.la_submitted == 4  # only experts 0..3 pass margin gate!

        # Resolve Layer 5 with [0, 1, 10, 11]: 0 & 1 are LA hits, 10 & 11 fallback misses, 2 & 3 wasted!
        (blks, rts), la_futs, fb_jobs = ring.resolve_layer(
            5, bank, np.array([[[0, 1, 10, 11]]], dtype=np.uint32)
        )
        ring.join_layer(la_futs, fb_jobs)
        assert ring.la_hits == 2
        # Verify exact payload bytes at returned block offsets!
        blks_np = np.asarray(blks).reshape(-1)
        for idx, e in enumerate([0, 1, 10, 11]):
            word_off = int(blks_np[idx]) * 4
            assert int(arena.host[word_off]) == (0xA5000000 | e)
        # False positives 2 & 3 were NOT admitted into arena.hot!
        assert (5, 2) not in arena.hot and (5, 3) not in arena.hot

        # Next layer (7) flushes deferred Confirmed-Hit admission for (5, 0) and (5, 1)!
        ring.resolve_layer(7, bank, np.array([[[20, 21, 22, 23]]], dtype=np.uint32))
        ring.join_layer([], [])
        assert (5, 0) in arena.hot and (5, 1) in arena.hot
        assert (5, 2) not in arena.hot and (5, 3) not in arena.hot

        # Releasing lookahead (e.g. before prefill or close) restores exact capacity!
        arena.release_lookahead()
        assert arena._lookahead_ring is None
        assert arena.capacity == orig_cap
