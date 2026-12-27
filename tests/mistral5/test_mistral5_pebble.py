"""Isolated unit tests for Sprint 5 pebble-optimal prefill, fused HC kernels, and arena aliasing."""
from __future__ import annotations

import os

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


def test_round3_flash_indexer_and_sparse_mqa_prefill_parity():
    """Verify FlashIndexer Pass 1+3 (K=D, cT.store, 1 TG/block) and Sparse MQA prefill (desc_qk 64x16x128, desc_pv 16x128x64)."""
    from runtime_mlx.mistral5.mpp_kernels import (
        mpp_enabled,
        mpp_index_topk_prefill,
        mpp_sparse_mqa_prefill,
    )

    if not mpp_enabled() or mx.default_device() != mx.gpu:
        return

    mx.random.seed(17)
    for h in (4, 16):
        s_len, t_len, topk = 8192, 16, 2048
        k_u8 = mx.random.randint(0, 255, (1, s_len, 128), dtype=mx.uint8)
        k_sc = mx.random.randint(115, 130, (1, s_len, 1), dtype=mx.uint8)
        q = mx.random.normal((1, t_len, h, 128)).astype(mx.bfloat16)
        w = mx.random.uniform(0.0, 1.0, (1, t_len, h)).astype(mx.float32)
        mx.eval(k_u8, k_sc, q, w)
        out, ovf = mpp_index_topk_prefill(q, (k_u8, k_sc), w, s_len - t_len, topk)
        ref_scores, _ = metal._index_scores_and_maxima(
            q, (k_u8, k_sc), w, s_len - t_len, block_width=0
        )
        ref_top = mx.argpartition(-ref_scores, kth=topk, axis=-1)[..., :topk]
        mx.eval(out, ovf, ref_top)
        assert int(ovf.item()) == 0
        o_np, r_np = np.asarray(out[0]), np.asarray(ref_top[0])
        for row in range(t_len):
            overlap = len(set(o_np[row].tolist()) & set(r_np[row].tolist()))
            assert overlap == topk, f"FlashIndexer H={h} row={row} overlap={overlap}/{topk}"

    # Sparse MQA prefill with real FP8 values AND extreme E8M0 scale guard (eb in [100, 140], zero NaNs!)
    s_len, t_len = 4096, 16
    k_raw = mx.random.normal((1, s_len, 256)).astype(mx.bfloat16) * 2.0
    v_raw = mx.random.normal((1, s_len, 256)).astype(mx.bfloat16) * 2.0
    k_u8, k_sc = metal.pack_fp8(k_raw, 128)
    v_u8, v_sc = metal.pack_fp8(v_raw, 128)
    q_mqa = mx.random.normal((1, t_len, 16, 256)).astype(mx.bfloat16) * 2.0
    idx = mx.random.randint(0, s_len, (1, t_len, 2048), dtype=mx.uint32)
    mx.eval(k_u8, k_sc, v_u8, v_sc, q_mqa, idx)
    out_mpp = mpp_sparse_mqa_prefill(q_mqa, k_u8, k_sc, v_u8, v_sc, s_len - t_len, idx)
    mx.eval(out_mpp)
    old_env = os.environ.get("LAMQ_M5_MPP")
    try:
        os.environ["LAMQ_M5_MPP"] = "0"
        ref_mqa = metal.sparse_mqa(q_mqa, (k_u8, k_sc), (v_u8, v_sc), s_len - t_len, idx, cursor=None)
        mx.eval(ref_mqa)
    finally:
        if old_env is None:
            os.environ.pop("LAMQ_M5_MPP", None)
        else:
            os.environ["LAMQ_M5_MPP"] = old_env
    o_f = np.asarray(out_mpp.astype(mx.float32))
    r_f = np.asarray(ref_mqa.astype(mx.float32))
    cos = float(np.sum(o_f * r_f) / (np.linalg.norm(o_f) * np.linalg.norm(r_f) + 1e-12))
    assert cos >= 0.999995, f"SparseMQA parity cos={cos}"

    # Extreme scale clamp guard (eb up to 140 must produce zero NaNs)
    k_sc_hi = mx.random.randint(100, 140, (1, s_len, 2), dtype=mx.uint8)
    v_sc_hi = mx.random.randint(100, 140, (1, s_len, 2), dtype=mx.uint8)
    out_hi = mpp_sparse_mqa_prefill(q_mqa, k_u8, k_sc_hi, v_u8, v_sc_hi, s_len - t_len, idx)
    mx.eval(out_hi)
    assert not np.isnan(np.asarray(out_hi.astype(mx.float32))).any()


def test_round3_inplace_kv_append_cow_and_packed_qkv_conv_residual_write():
    """Verify zero-copy in-place FP8 KV append (0-diff + COW snapshot safety), packed bfloat4 QKV conv, and Metal residual_write."""
    from runtime_mlx.mistral5.model import ModelState, _PrefillRing, _RingStream

    if mx.default_device() != mx.gpu:
        return

    mx.random.seed(23)
    # 1. Bit-exact in-place FP8 append + snapshot COW safety
    st = ModelState()
    st.min_capacity = 2048
    x0 = mx.random.normal((1, 256, 256)).astype(mx.bfloat16) * 8.0
    x1 = mx.random.normal((1, 256, 256)).astype(mx.bfloat16) * 0.002
    x2 = mx.zeros((1, 128, 256), dtype=mx.bfloat16)
    mx.eval(x0, x1, x2)
    st.append("layers.5.attention.k", x0, fp8=True)
    st.position = 256
    snap = st.snapshot()
    snap_before = np.asarray(snap.cache["layers.5.attention.k"][:, :256]).copy()
    st.append("layers.5.attention.k", x1, fp8=True)
    st.position = 512
    st.append("layers.5.attention.k", x2, fp8=True)
    st.position = 640
    mx.eval(st.cache["layers.5.attention.k"], st.cache["layers.5.attention.k.scale"], snap.cache["layers.5.attention.k"])
    assert np.array_equal(snap_before, np.asarray(snap.cache["layers.5.attention.k"][:, :256]))
    for seg, pos in ((x0, 0), (x1, 256), (x2, 512)):
        rc, rs = metal.pack_fp8(seg, 128)
        mx.eval(rc, rs)
        t_s = seg.shape[1]
        assert bool(mx.array_equal(st.cache["layers.5.attention.k"][:, pos : pos + t_s], rc).item())
        assert bool(mx.array_equal(st.cache["layers.5.attention.k.scale"][:, pos : pos + t_s], rs).item())

    # 2. Strided bfloat4 fused_qkv_causal_conv_packed bit-exact parity
    dq, dk, dv, dg, t_c = 64, 192, 96, 32, 37
    y_full = mx.random.normal((1, t_c, dq + dk + dv + dg)).astype(mx.bfloat16)
    win = mx.random.normal((1, 3, dq + dk + dv)).astype(mx.bfloat16)
    conv = mx.random.normal((dq + dk + dv, 4)).astype(mx.bfloat16)
    mx.eval(y_full, win, conv)
    ref_conv = metal.fused_qkv_causal_conv(
        y_full[..., :dq], y_full[..., dq : dq + dk], y_full[..., dq + dk : dq + dk + dv], win, conv
    )
    got_conv = metal.fused_qkv_causal_conv_packed(y_full, dq, dk, dv, win, conv)
    mx.eval(*ref_conv, *got_conv)
    for a, b in zip(ref_conv, got_conv):
        assert bool(mx.array_equal(a, b).item())

    # 3. Pure-MLX Metal bfloat4 residual_write bit-exact parity (including small 1-token constant buffer case!)
    for t_r in (1, 17, 64):
        streams = mx.random.normal((1, t_r, 3, 256)).astype(mx.bfloat16)
        update = mx.random.normal((1, t_r, 256)).astype(mx.bfloat16)
        ww = mx.random.uniform(0.5, 1.5, (3,)).astype(mx.float32)
        kw = mx.random.uniform(0.5, 1.0, (3,)).astype(mx.float32)
        mx.eval(streams, update, ww, kw)
        r_ref = metal._residual_write_generic(streams, update, ww, kw)
        r_got = metal.residual_write(streams, update, ww, kw)
        mx.eval(r_ref, r_got)
        assert bool(mx.array_equal(r_ref, r_got).item())

    # 4. _PrefillRing FIFO layer priority, unbound cap, & immediate cross-layer handoff
    bufs = [mx.zeros((4,), mx.uint32) for _ in range(4)]
    ring = _PrefillRing(bufs)
    order_log = []
    s0 = _RingStream(ring, [("L0_b0", 1), ("L0_b1", 1), ("L0_b2", 1), ("L0_b3", 1)], lambda b, _: order_log.append(b) or [], max_unbound=2)
    s1 = _RingStream(ring, [("L1_b0", 1), ("L1_b1", 1)], lambda b, _: order_log.append(b) or [], max_unbound=2)
    ring.register(s0)
    ring.register(s1)
    # Unbound stream stops at max_unbound=2 so bind() can prune dead experts from remaining batches.
    assert order_log == ["L0_b0", "L0_b1"]
    s0.bound = True
    ring.pump()
    assert order_log == ["L0_b0", "L0_b1", "L0_b2", "L0_b3"]
    _, _, b0, _ = s0.in_flight.popleft()
    ring.release(b0)
    assert order_log == ["L0_b0", "L0_b1", "L0_b2", "L0_b3", "L1_b0"]
    s0.cleanup()
    s1.cleanup()
    assert len(ring.free) == 4


def test_mpp_hot_expert_sram_unpack_parity():
    """Verify 8 KiB SRAM tg_lut[4096] pre-scaled FP16 unpack + relu2_qhad4096 matches fused MPP."""
    from runtime_mlx.mistral5.mpp_kernels import (
        mpp_enabled,
        mpp_moe_projection,
        mpp_moe_unpack_hot_f16,
        mpp_relu2_quant_hadamard4096_f16_2d,
        quant_hadamard4096_f16,
    )

    if not mpp_enabled() or mx.default_device() != mx.gpu:
        return
    rng = np.random.default_rng(77)
    n_words = metal.expert_bytes(768, 4096, "rtr2") // 4
    slab = mx.array(rng.integers(0, 1 << 32, size=n_words, dtype=np.uint32))
    # Populate valid small finite scales at the tail of W1 (4096x768) and W2 (768x4096) in the packed expert record.
    w1_stride = (768 * 16 + 255) // 256  # rtr2 = rate 4 -> width = 8 + 2*4 = 16
    w2_start = 4096 * w1_stride + 4096 // 2
    w2_stride = (4096 * 16 + 255) // 256
    slab_np = np.asarray(slab).copy()
    sc1_f16 = np.full(4096, 0.05, dtype=np.float16).view(np.uint32)
    sc2_f16 = np.full(768, 0.05, dtype=np.float16).view(np.uint32)
    slab_np[4096 * w1_stride : 4096 * w1_stride + sc1_f16.size] = sc1_f16
    slab_np[w2_start + 768 * w2_stride : w2_start + 768 * w2_stride + sc2_f16.size] = sc2_f16
    slab = mx.array(slab_np, mx.uint32)

    blocks = mx.array([0], mx.uint32)
    rates = mx.array([4], mx.uint8)  # rtr2 -> MIXED_RATES index 4, width=16
    shifts = metal.mixed_shifts()
    e_id = mx.array([0], mx.uint32)
    book16 = mx.array(rng.normal(0.0, 0.25, size=(7, 4096)).astype(np.float16))
    signs4096 = metal._signs(4096, 0)
    z = mx.array(rng.normal(0.0, 0.2, size=(1, 256, 768)).astype(np.float16))
    mx.eval(slab, blocks, rates, shifts, e_id, book16, signs4096, z)

    args = [slab, blocks, rates, shifts, e_id]
    y1_ref = mpp_moe_projection(z, args, book16, "mixed", False, 4096, 768, False)
    z2_ref = quant_hadamard4096_f16(y1_ref, signs4096)
    y2_ref = mpp_moe_projection(z2_ref, args, book16, "mixed", True, 768, 4096, False)[0]

    w1, w2 = mpp_moe_unpack_hot_f16(slab, blocks, rates, shifts, e_id, book16)
    p1 = mx.matmul(z[0], w1.T)
    z2_got = mpp_relu2_quant_hadamard4096_f16_2d(p1, signs4096)
    y2_got = mx.matmul(z2_got, w2.T).astype(mx.bfloat16)
    mx.eval(y2_ref, y2_got)
    a, b = y2_ref.astype(mx.float32).reshape(-1), y2_got.astype(mx.float32).reshape(-1)
    cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
    assert cos > 0.9999, f"Hot expert SRAM unpack parity cos={cos}"


def test_flash_indexer_finalize_barrier_determinism_and_exact_parity():
    """Guard against the n_eq == need threadgroup race in nano_mpp_prefill_finalize_topk."""
    from runtime_mlx.mistral5.mpp_kernels import mpp_enabled

    if not mpp_enabled() or mx.default_device() != mx.gpu:
        return
    mx.random.seed(42)
    t_len, n_keys, ih, idim, topk = 512, 2560, 4, 128, 2048
    pos = n_keys - t_len
    iq = mx.random.normal((1, t_len, ih, idim)).astype(mx.bfloat16)
    ik_u8 = mx.random.randint(0, 255, (1, n_keys, idim), dtype=mx.uint8)
    ik_sc = mx.random.randint(100, 140, (1, n_keys, 1), dtype=mx.uint8)
    iw = mx.random.normal((1, t_len, ih)).astype(mx.float32)
    mx.eval(iq, ik_u8, ik_sc, iw)

    old_env = os.environ.get("LAMQ_M5_TILED_INDEXER")
    try:
        os.environ["LAMQ_M5_TILED_INDEXER"] = "1"
        runs = [metal.index_topk(iq, (ik_u8, ik_sc), iw, pos, topk) for _ in range(4)]
        mx.eval(*runs)
        for idx in range(1, len(runs)):
            assert int(mx.sum(runs[0] != runs[idx]).item()) == 0, f"FlashIndexer non-deterministic on run {idx}"

        os.environ["LAMQ_M5_TILED_INDEXER"] = "0"
        ref = metal.index_topk(iq, (ik_u8, ik_sc), iw, pos, topk)
        mx.eval(ref)
        diff = int(mx.sum(mx.sort(runs[0], axis=-1) != mx.sort(ref, axis=-1)).item())
        assert diff == 0, f"FlashIndexer vs reference mismatch: {diff}"
    finally:
        if old_env is None:
            os.environ.pop("LAMQ_M5_TILED_INDEXER", None)
        else:
            os.environ["LAMQ_M5_TILED_INDEXER"] = old_env


def test_direct_packed_and_perm_hyb_prefill_parity():
    """Verify LAMQ_M5_DIRECT_PACKED=1 and PERM_HYB=1 match fallback PERM_HYB=0 on mixed-rate MoE prefill."""
    from runtime_mlx.mistral5.mpp_kernels import mpp_enabled

    if not mpp_enabled() or mx.default_device() != mx.gpu:
        return
    rng = np.random.default_rng(109)
    n_exp = 8
    # Pack 8 small mixed-rate experts (rate 4 = rtr2, width 16) into one contiguous slab.
    ebytes = metal.expert_bytes(768, 4096, "rtr2")
    n_words = ebytes // 4
    w1_stride = (768 * 16 + 255) // 256
    w2_start = 4096 * w1_stride + 4096 // 2
    w2_stride = (4096 * 16 + 255) // 256
    slab_np = rng.integers(0, 1 << 32, size=n_exp * n_words, dtype=np.uint32)
    sc1 = np.full(4096, 0.04, dtype=np.float16).view(np.uint32)
    sc2 = np.full(768, 0.04, dtype=np.float16).view(np.uint32)
    for e in range(n_exp):
        base = e * n_words
        slab_np[base + 4096 * w1_stride : base + 4096 * w1_stride + sc1.size] = sc1
        slab_np[base + w2_start + 768 * w2_stride : base + w2_start + 768 * w2_stride + sc2.size] = sc2
    slab = mx.array(slab_np, mx.uint32)
    blocks = mx.array([e * (n_words // 4) for e in range(n_exp)], mx.uint32)
    rates = mx.array([4] * n_exp, mx.uint8)
    book16 = mx.array(rng.normal(0.0, 0.25, size=(7, 4096)).astype(np.float16))
    t_len, top = 40, 4
    x = mx.array(rng.normal(0.0, 0.2, size=(1, t_len, 768)).astype(np.float32)).astype(mx.bfloat16)
    ids = mx.array(rng.integers(0, n_exp, size=(1, t_len, top), dtype=np.int32))
    wts = mx.array(rng.uniform(0.1, 0.5, size=(1, t_len, top)).astype(np.float32))
    norm_w = mx.array(rng.uniform(0.5, 1.5, size=(768,)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(slab, blocks, rates, book16, x, ids, wts, norm_w)

    saved = {k: os.environ.get(k) for k in ("LAMQ_M5_PERM_HYB", "LAMQ_M5_DIRECT_PACKED")}
    outs = {}
    try:
        for tag, ph, dp in (("direct", "1", "1"), ("perm", "1", "0"), ("acc", "0", "0")):
            os.environ["LAMQ_M5_PERM_HYB"] = ph
            os.environ["LAMQ_M5_DIRECT_PACKED"] = dp
            y_slabs = metal._prefill(
                x,
                (slab, blocks, rates),
                ids,
                "mixed",
                book16,
                4096,
                True,
                weights=wts,
                slab_sizes=[t_len],
                norm_w=norm_w,
                norm_eps=1e-5,
            )
            y = y_slabs[0]
            mx.eval(y)
            outs[tag] = np.asarray(y.astype(mx.float32)).reshape(-1)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    for tag in ("direct", "perm"):
        a, b = outs[tag], outs["acc"]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        assert cos > 0.9999, f"MoE prefill {tag} vs acc cos={cos}"
    assert np.allclose(outs["direct"], outs["perm"], atol=1e-2, rtol=1e-2)


def test_runtime_embed_partial_hot_embed_hit():
    """Verify M5RuntimeMLX.embed() mixes GPU HotEmbedCache rows with cold fallback rows accurately."""
    from types import SimpleNamespace
    from runtime_mlx.mistral5.model import M5RuntimeMLX

    rng = np.random.default_rng(31)
    vocab, hot_n, dim = 64, 32, 16
    full_tbl = mx.array(rng.normal(0.0, 1.0, size=(vocab, dim)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(full_tbl)

    class _HotStub:
        num_rows = hot_n
        table = full_tbl[:hot_n]

        def lookup_gpu(self, idx):
            return self.table[idx]

    rt = object.__new__(M5RuntimeMLX)
    rt.config = SimpleNamespace(dim=dim, vocab_size=vocab)
    rt.hot_embed = _HotStub()
    rt._embeddings = {}
    rt._embed_cold_rows = lambda cold_ids: full_tbl[mx.array(cold_ids, mx.int32)]

    # Mix hot (< 32) and cold (>= 32) token IDs across a 2D batch.
    tok_ids = np.array([[0, 35, 17, 63, 31, 32, 5, 48]], dtype=np.int64)
    got = rt.embed(tok_ids)
    ref = full_tbl[mx.array(tok_ids, mx.int32)]
    mx.eval(got, ref)
    assert np.array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))
