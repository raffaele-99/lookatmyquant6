"""DFlash-2 checkpoint, Metal 4, adaptive verification and prompt reuse tests."""
from __future__ import annotations

import gc
import json
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common import dflash2 as df
from runtime_mlx.common.native_metal import mx_ptr_view, native_metal_enabled
from runtime_mlx.common.speculative import (
    DinkelbachStoppingPolicy,
    build_dfs_tree,
    verify_tree_greedy,
    verify_tree_sampled_sparse,
)
from runtime_mlx.common.weight_codecs import ZP16Scales, try_encode_zp16
from runtime_mlx.glimmer import GlimmerGenerator, GlimmerPromptCache
from runtime_mlx.glimmer.model import GlimmerLinear, GlimmerModel, encode_cert_affine_bitplanes
from tests.glimmer.test_glimmer_model_and_repack import (
    _build_glimmer_model,
    _make_random_weights,
    _MockNativeEngine,
    _tiny_config,
)


metal = pytest.mark.skipif(not native_metal_enabled(), reason="Metal 4 disabled")


def _config(**kwargs):
    values = dict(hidden_size=256, num_heads=4, num_kv_heads=2, head_dim=64,
                  intermediate_size=512, num_layers=2, target_layer_ids=(0, 2),
                  vocab_size=311, mask_token_id=310, sliding_window=32, selector_rank=64,
                  selector_top_k=8, block_size=16, conv_group_size=16, conv_kernel_size=2,
                  is_causal=False, output_multiplier=0.7, draft_softcap=True,
                  final_logit_softcapping=3.0)
    return df.DFlash2Config(**(values | kwargs))


def _rand(rng, shape, scale=1.0, dtype=mx.bfloat16):
    return mx.array(rng.standard_normal(shape, dtype=np.float32) * scale, dtype=dtype)


def _words(rng, shape):
    return mx.array(rng.integers(0, 2**32, size=shape, dtype=np.uint32))


def _linear_tensors(rng, m, k, fmt, scale=0.2):
    """Allocate packed codes directly. Never form a full-size dense draft matrix."""
    if fmt.startswith("stq"):
        n = int(fmt[3:])
        kp, mp = (k + 127) // 128 * 128, (m + 127) // 128 * 128
        return {"trellis": _words(rng, (mp // 32, kp // 16, 2, n // 2)),
                "suh": mx.array(rng.choice([-1, 1], size=kp), mx.float16),
                "svh": mx.full((mp,), scale / k**0.5, mx.float16)}
    if fmt == "bf16":
        return {"weight": _rand(rng, (m, k), scale / k**0.5)}
    if fmt == "meta":
        assert k % 256 == 0
        return {"weight_packed": _words(rng, (m, k // 8)).view(mx.uint8),
                "weight_scale": mx.full((m, k // 256), scale / (4.6 * k**0.5), mx.float16),
                "weight_offset": mx.full((m, k // 256), -7.5, mx.float16)}
    bits = 4 if fmt == "zp16" else int(fmt[1:])
    codes = _words(rng, (m, k * bits // 32))
    s = scale * 12**0.5 / ((2**bits) * k**0.5)
    sc = mx.array(rng.uniform(s * 0.75, s * 1.25, (m, k // 64)).astype(np.float32), mx.bfloat16)
    bi = sc * -(2**(bits - 1))
    if fmt == "zp16":
        # The packer only compresses when its LUT overhead pays for itself.
        rep = max(1, 513 // sc.size + 1)
        zp = try_encode_zp16(mx.tile(sc, (rep, 1)), mx.tile(bi, (rep, 1)))
        assert zp is not None
        return {"weight": codes, "packed_sb": zp.packed_sb[:m], "zp_lut": zp.zp_lut}
    return {"weight": codes, "scales": sc, "biases": bi}


def _weights(c, fmt, seed=755):
    rng = np.random.default_rng(seed)
    h, q, kv, i = c.hidden_size, c.q_size, c.kv_size, c.intermediate_size
    w = {}

    def linear(key, m, k, kind=None):
        tensors = _linear_tensors(rng, m, k, kind or fmt)
        mx.eval(tensors)
        w.update({key + "." + name: arr for name, arr in tensors.items()})

    linear("fc", h, h * len(c.target_layer_ids))
    for key in ("hidden_norm", "norm"):
        w[key + ".weight"] = mx.ones((h,), mx.bfloat16)
    linear("candidate_selector.hidden_projection", c.selector_rank, h)
    for key in ("predecessor", "successor"):
        suffix = "" if fmt == "meta" else ".weight"
        w["candidate_selector." + key + "_codebook" + suffix] = _rand(rng, (c.vocab_size, c.selector_rank), 0.1)
    for l in range(c.num_layers):
        prefix = f"layers.{l}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[prefix + name + ".weight"] = mx.ones((h,), mx.bfloat16)
        for name in ("q_norm", "k_norm"):
            w[prefix + "self_attn." + name + ".weight"] = mx.ones((c.head_dim,), mx.bfloat16)
        for name, m, k in (("q", q, h), ("k", kv, h), ("v", kv, h), ("o", h, q)):
            linear(prefix + "self_attn." + name + "_proj", m, k)
        for name, m, k in (("gate", i, h), ("up", i, h), ("down", h, i)):
            linear(prefix + "mlp." + name + "_proj", m, k)
        if c.conv_kernel_size:
            for name in ("attention_conv", "mlp_conv"):
                base = _rand(rng, (2, 2, h), 0.025)
                base[:, 0, :] += 1
                w[prefix + name + ".base_kernel"] = base
                linear(prefix + name + ".kernel_projection", 4 * c.conv_num_groups, h,
                       "bf16" if fmt == "meta" else fmt)
    mx.eval(w)
    return w


def _target(c, fmt="q4", seed=721):
    rng = np.random.default_rng(seed)
    kind = "bf16" if fmt.startswith("cert") else fmt
    values = _linear_tensors(rng, c.vocab_size, c.hidden_size, kind, scale=0.5)
    emb = _rand(rng, (c.vocab_size if c.vocab_size < 4096 else 32, c.hidden_size))
    if fmt.startswith("cert"):
        # Plant the winner outside the contiguous shortlist prefix to test remapping.
        values["weight"][282] = emb[c.mask_token_id] * (0.2 / c.hidden_size**0.5)
        bits = 5 if fmt == "cert4p1" else 6
        planes = encode_cert_affine_bitplanes(values["weight"], bits=bits)
        head = GlimmerLinear.from_cert_affine(**planes, bits=bits)
    elif fmt == "zp16":
        head = GlimmerLinear.from_zp16(values["weight"], ZP16Scales(values["packed_sb"], values["zp_lut"]))
    elif fmt == "bf16":
        head = GlimmerLinear.from_dense(values["weight"])
    else:
        head = GlimmerLinear.from_affine(**values, bits=int(fmt[1:]))
    return SimpleNamespace(lm_head=head, embed_tokens=lambda ids: emb[ids % emb.shape[0]])


def _error(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _reference_lattice(runner, cache, target, token, emb, block):
    hidden = runner.forward_block(emb, cache, block_size=block)
    ids, vals = runner._topk_candidates(hidden[:, 1:], target)
    return hidden, *runner.selector.score_lattice(hidden[:, 1:], ids, vals, token)


@metal
@pytest.mark.parametrize("fmt", ["q4", "q6", "q8", "meta", "zp16", "stq48", "stq64", "bf16", "cert4p1", "cert5p1"])
def test_metal_forward_and_sync_parity(fmt):
    c = _config()
    weights = _weights(c, "q4" if fmt.startswith("cert") else fmt)
    target = _target(c, "q4" if fmt in ("meta", "stq48", "stq64") else fmt)
    shortlist = df.build_shortlist(c.vocab_size, shortlist_size=173, special_token_ids=(282, 299))
    args = dict(target=target, shortlist=shortlist, codebook_bits=16, linear_bits=16 if fmt == "bf16" else 6)
    ref = df.DFlash2Runner(c, weights, use_native_metal=False, **args)
    fast = df.DFlash2Runner(c, weights, **args)
    try:
        assert fast._native_bound
        bridge = fast._native_hook
        if fmt == "meta":
            assert fast.fc[3] == 4 and fast.fc[1].dtype == mx.float16
            assert len(fast.layers[0]["att_conv_proj"]) == 1
        elif fmt == "q4":
            assert fast.fc[3] == 4 and fast.fc[0] is weights["fc.weight"]
        elif fmt.startswith("stq"):
            assert fast.fc.n == int(fmt[3:])
            assert "q_proj" in fast.layers[0] and "gate_proj" in fast.layers[0]
        token, block = 14, 16
        emb = df._lookup_token_embedding(target, token)
        rc, nc = ref.make_cache(), fast.make_cache()
        rng = np.random.default_rng(205)
        aux = _rand(rng, (1, 5, 2 * c.hidden_size))
        ref.append_target_hidden(aux, rc)
        ids, scores = bridge.df2_sync_propose(None, nc, token, block, n_keep=5, start_pos=0, aux_hidden=aux)
        assert nc.seen == 5 and bridge.last_gpu_ms > 0
        hidden, ref_ids, ref_scores = _reference_lattice(ref, rc, target, token, emb, block)
        got = fast.forward_block(emb, nc, block_size=block)
        diff = _error(hidden, got)
        kv_diff = max(_error(a, b) for a, b in zip(rc.pending_arrays(), nc.pending_arrays()))
        # Lower ranks can exchange places within a BF16 ULP. Compare the same
        # predecessor/successor IDs, including rows on either side of the Kth tie.
        raw = target.lm_head(hidden[:, 1:])[0].astype(mx.float32)
        unary = df.apply_logit_postprocess(raw, output_multiplier=c.effective_output_multiplier,
                                           softcap=c.effective_softcap)
        selected = mx.take_along_axis(unary, mx.array(ids), axis=1)
        _, aligned = ref.selector.score_lattice(hidden[:, 1:], mx.array(ids), selected, token)
        score_diff = float(np.max(np.abs(scores - aligned)))
        print(fmt, "hidden", diff, "kv", kv_diff, "scores", score_diff)
        np.testing.assert_array_equal(ids[:, 0], ref_ids[:, 0])
        if fmt.startswith("cert"):
            assert (ids[:, 0] == 282).all()
        assert all(len(set(row)) == c.selector_top_k for row in ids.tolist())
        assert set(ids.ravel()).issubset(set(shortlist.token_ids.tolist()))
        kth = mx.take_along_axis(unary, mx.array(ref_ids[:, -1:]), axis=1)
        assert float(mx.max(kth - selected).item()) < 0.05
        assert diff < 0.05 and kv_diff < 0.05
        # The Markov path is the proposed token sequence, not the unary head order.
        assert ref.selector.select_path(ids, scores)[0] == ref.selector.select_path(ref_ids, ref_scores)[0]
        assert score_diff < 0.05
        assert bridge.last_gpu_ms > 0
    finally:
        fast.close()
        ref.close()


@metal
@pytest.mark.parametrize("fmt", ["q4", "zp16"])
def test_metal_tiled_layout_is_lossless(fmt, tmp_path):
    """Compare identical NAX arithmetic with resident tiles and original row-major weights."""
    c = _config(hidden_size=1024, num_heads=8, head_dim=128, intermediate_size=1024,
                num_layers=1, vocab_size=1536)
    weights, target = _weights(c, fmt), _target(c, fmt)
    shortlist = df.build_shortlist(c.vocab_size, shortlist_size=1024, special_token_ids=(1280, 1400))
    args = dict(target=target, shortlist=shortlist, codebook_bits=16)
    aux = _rand(np.random.default_rng(205), (1, 5, 2 * c.hidden_size))
    emb = df._lookup_token_embedding(target, 14)
    _write_aligned_checkpoint(tmp_path, c, weights)

    mapped = df.DFlash2Runner.from_pretrained(tmp_path, mmap_weights=True, **args)
    with closing(mapped) as tiled:
        assert isinstance(tiled.fc, df._NaxQ4) and not shortlist.is_contiguous_prefix
        with closing(df.DFlash2Runner.from_pretrained(
                tmp_path, mmap_weights=True, pack_nax_tiles=False, pack_shortlist_head=False, **args)) as plain:
            assert not isinstance(plain.fc, df._NaxQ4)
            outputs = []
            for runner in (tiled, plain):
                cache = runner.make_cache()
                ids, scores = runner._native_hook.df2_sync_propose(
                    None, cache, 14, 16, n_keep=5, start_pos=0, aux_hidden=aux,
                )
                native = runner.forward_block(emb, cache)
                runner.attach_native_hook(None)
                mlx_cache = runner.make_cache()
                runner.append_target_hidden(aux, mlx_cache)
                hidden = runner.forward_block(emb, mlx_cache)
                assert _error(hidden, native) < 0.05
                outputs.append((ids, scores, native, hidden))
            for actual, expected in zip(*outputs, strict=True):
                if isinstance(actual, mx.array):
                    assert _error(actual, expected) == 0
                else:
                    np.testing.assert_array_equal(actual, expected)


@metal
def test_metal_swa2048_wrapped_ring_and_65k_topk():
    """Exercise the D=128, GQA=4 path and all 64 shortlist partitions on a small drafter."""
    c = _config(head_dim=128, num_heads=8, num_kv_heads=2, sliding_window=2048,
                vocab_size=65536, selector_top_k=16)
    weights, target = _weights(c, "q4"), _target(c)
    rng = np.random.default_rng(233)
    args = dict(target=target, codebook_bits=16)
    with closing(df.DFlash2Runner(c, weights, use_native_metal=False, **args)) as ref, \
            closing(df.DFlash2Runner(c, weights, **args)) as fast:
        assert fast._native_bound
        cache = fast.make_cache(max_seq=2080)
        for buffers in (cache.k, cache.v):
            for i, arr in enumerate(buffers):
                buffers[i] = _rand(rng, arr.shape, 0.3)
        cache.seen = cache.ring_cap + 59
        emb = df._lookup_token_embedding(target, 17)
        expected = ref.forward_block(emb, cache)
        hidden = fast.forward_block(emb, cache)
        assert _error(hidden, expected) < 0.05
        ids, _ = fast._native_hook.df2_propose(17, emb, cache, c.block_size)
        logits = target.lm_head(hidden[:, 1:])[0]
        selected = mx.take_along_axis(logits, mx.array(ids), axis=1)
        k = c.selector_top_k
        assert all(len(set(row)) == k for row in ids.tolist())
        expected_topk = -mx.sort(-logits, axis=-1)[:, :k]
        assert _error(mx.sort(selected, axis=-1), mx.sort(expected_topk, axis=-1)) < 0.05


@metal
@pytest.mark.parametrize("bits,block", [(5, 8), (6, 16)])
def test_metal_tiered_cert_shortlist(bits, block):
    """Exercise both Cert tiles and the 202K top-K reduction with exactly representable logits."""
    v, n = 202048, 65536
    c = _config(vocab_size=v, hidden_size=64, num_layers=1, selector_top_k=16,
                conv_kernel_size=0, draft_softcap=False, output_multiplier=1.)
    sl = df.build_shortlist(v, shortlist_size=n, special_token_ids=(v - 7,))
    tail = np.array([90001, 131077, 190009], dtype=np.int32)
    winners = [*range(20, 35), v - 7, *tail.tolist(), v - 1]
    # Identical inputs and unit residuals isolate the head, remap and lattice.
    weights = _weights(c, "q4")
    for name in ("layers.0.self_attn.o_proj", "layers.0.mlp.down_proj"):
        for suffix in ("scales", "biases"):
            key = f"{name}.{suffix}"
            weights[key] = mx.zeros_like(weights[key])
    for name in ("predecessor", "successor"):
        key = f"candidate_selector.{name}_codebook.weight"
        weights[key] = mx.zeros_like(weights[key])
    values = mx.zeros((v, 1), dtype=mx.bfloat16)
    values[mx.array(winners), 0] = mx.arange(1, len(winners)+1).astype(mx.bfloat16) / 64
    head = GlimmerLinear.from_cert_affine(
        mx.zeros((v, 2*(bits-1)), mx.uint32), mx.full((v, 2), 0xffffffff, mx.uint32),
        values, mx.zeros_like(values), bits=bits,
    )
    target = SimpleNamespace(lm_head=head)
    emb = mx.ones((1, 1, c.hidden_size), mx.bfloat16)
    with closing(df.DFlash2Runner(c, weights, target=target, mask_emb=emb, shortlist=sl,
                                 pack_shortlist_head=True, codebook_bits=16)) as runner:
        cache = runner.make_cache()
        hidden = runner.forward_block(emb, cache, block_size=block)[:, 1:]
        for tier, extra, winner in [(0, None, v - 7), (0, tail, tail[-1]), (1, tail, v - 1)]:
            kwargs = dict(vocab_tier=tier, extra_oov_ids=extra)
            ids, scores = runner._native_hook.df2_propose(14, emb, cache, block, **kwargs)
            ref_ids, vals = runner._topk_candidates(hidden, target, **kwargs)
            assert (ids[:, 0] == winner).all()
            np.testing.assert_array_equal(ids, np.asarray(ref_ids))
            np.testing.assert_array_equal(scores, np.broadcast_to(np.asarray(vals)[:, None], scores.shape))


@metal
def test_tiled_cert5_bitplanes_and_tail_match_gather():
    c = _config(selector_top_k=16)
    target = _target(c, "cert5p1")
    sl = df.build_shortlist(c.vocab_size, shortlist_size=192, special_token_ids=(295,))
    with closing(df.DFlash2Runner(c, _weights(c, "q4"), target=target, shortlist=sl)) as runner:
        cache = runner.make_cache()
        outputs = []
        for compact in (True, False):
            hook = df.GlimmerDFlash2NativeBridge(target, pack_shortlist_head=compact)
            assert runner.attach_native_hook(hook)
            outputs.append(hook.df2_propose(14, None, cache, 16, extra_oov_ids=[282, 289, 294]))
        (ids, scores), (ref_ids, ref_scores) = outputs
        assert (ids[:, 0] == 282).all()
        np.testing.assert_array_equal(ids, ref_ids)
        np.testing.assert_allclose(scores, ref_scores, atol=1e-5)


def _write_aligned_checkpoint(tmp_path, c, weights):
    (tmp_path / "config.json").write_text(json.dumps(c.to_dict()))
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), weights)
    # Safetensors permits whitespace after the JSON. Align the first tensor to an Apple page.
    data = path.read_bytes()
    end = 8 + int.from_bytes(data[:8], "little")
    header = data[8:end].ljust((end + 16383) // 16384 * 16384 - 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + data[end:])


@metal
def test_metal_mmap_weights_and_codebooks(tmp_path: Path):
    c = _config()
    weights, target = _weights(c, "q4"), _target(c)
    _write_aligned_checkpoint(tmp_path, c, weights)
    mapped = df.DFlash2Runner.from_pretrained(tmp_path, target=target, mmap_weights=True, codebook_bits=0)
    with closing(mapped), closing(df.DFlash2Runner(c, weights, target=target, codebook_bits=16)) as resident:
        assert mapped._native_bound and resident._native_bound
        assert not mapped.selector.is_gpu
        assert len(mapped._mappings) == 1 and not mapped._mappings[0].flags.writeable
        assert mapped._native_hook.file_backed_bytes >= sum(a.nbytes for a in weights.values())
        assert resident._native_hook.file_backed_bytes == 0
        aux = _rand(np.random.default_rng(25), (1, 6, 2 * c.hidden_size))

        def run(runner):
            return runner._native_hook.df2_sync_propose(
                None, runner.make_cache(), 12, 16, n_keep=6, start_pos=0, aux_hidden=aux
            )

        ids, scores = run(mapped)
        ref_ids, ref_scores = run(resident)
        np.testing.assert_array_equal(ids, ref_ids)
        np.testing.assert_allclose(scores, ref_scores, atol=0.01)


@metal
@pytest.mark.parametrize("fmt", ["stq48", "q4", "zp16"])
def test_m6_full_shape_draft_cycle(fmt):
    """Time a real, single-CB append and proposal against five distinct weight sets."""
    if mx.device_info().get("architecture") != "applegpu_g18g":
        pytest.skip("Cycle budget is for the M6")
    c = df.DFlash2Config.muse_glimmer_1_5()
    rng = np.random.default_rng(937)
    runner = weights = target = cache = bridge = aux = None
    try:
        weights = _weights(c, fmt)
        # Real full-vocabulary target head with a non-contiguous 65,536-token shortlist.
        target = _target(c)
        freq = rng.random(c.vocab_size)
        sl = df.build_shortlist(c.vocab_size, shortlist_size=65536, token_frequencies=freq)
        runner = df.DFlash2Runner(c, weights, target=target, shortlist=sl, codebook_bits=4)
        assert runner._native_bound
        bridge = runner._native_hook
        matrices = [df._linear_arrays(layer["down_proj"])[0] for layer in runner.layers]
        assert len({mx_ptr_view(w).ptr for w in matrices}) == 5
        del matrices
        byte_count = sum(a.nbytes for k, a in weights.items() if k.startswith("layers."))
        assert byte_count > (900_000_000 if fmt == "stq48" else 1_280_000_000)
        del weights
        weights = None
        cache = runner.make_cache(max_seq=2080)
        for bufs in (cache.k, cache.v):
            for i in range(c.num_layers):
                bufs[i] = _rand(rng, bufs[i].shape, 0.3)
        cache.seen = 2044
        aux = _rand(rng, (1, 4, c.hidden_size * len(c.target_layer_ids)))
        mx.eval(aux, *cache.pending_arrays())
        mx.clear_cache()
        gpu, wall = [], []
        for iteration in range(16):
            start = time.perf_counter_ns()
            ids, scores = bridge.df2_sync_propose(None, cache, iteration + 3, 16, n_keep=4,
                                                   start_pos=cache.seen, aux_hidden=aux)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            assert ids.shape == (15, 16) and scores.shape == (15, 16, 16) and np.isfinite(scores).all()
            assert cache.seen >= 2048 and bridge.last_gpu_ms > 0.0
            if iteration >= 5:
                gpu.append(bridge.last_gpu_ms)
                wall.append(elapsed)
        print(f"{fmt}: distinct layer bytes={byte_count:,} median GPU={np.median(gpu):.5f} ms "
              f"wall={np.median(wall):.5f} ms (n={len(gpu)}, GPU range={min(gpu):.5f}..{max(gpu):.5f})")
        assert np.median(gpu) <= (12.5 if fmt == "stq48" else 14.0)
    finally:
        if runner is not None:
            runner.close()
        del weights, runner, target, cache, bridge, aux
        gc.collect()
        mx.clear_cache()


def _lattice(anchor, steps, confidence=0.8):
    # Two chains. Successive rows must use the *previous* token's rank.
    main = np.arange(anchor + 1, anchor + steps + 1)
    ids = np.stack((main, main + 64), axis=1)
    p = confidence
    rows = np.array([[p, 1 - p], [1 - p, p]])
    scores = np.tile(np.log(rows), (steps, 1, 1))
    scores[0, 1] = scores[0, 0]
    return ids, scores


def _runner(model):
    c = _config(vocab_size=model.config.vocab_size, mask_token_id=model.config.vocab_size - 1,
                sliding_window=16, selector_top_k=2)
    return df.DFlash2Runner(c, _weights(c, "q4"), target=model, use_native_metal=False, codebook_bits=16)


def _tiny_target(kv_mode="bf16"):
    c = _tiny_config(sliding_window=16, num_hidden_layers=4)
    return _build_glimmer_model(c, _make_random_weights(c), kv_mode=kv_mode)


@pytest.mark.parametrize("policy_cls", [df.GlimmerDFlash2Policy, DinkelbachStoppingPolicy])
def test_parallel_cost_units_and_context_width(policy_cls):
    lengths = []
    for context, slope in [(4096, .58), (262144, 5.5)]:
        assert df.glimmer_context_marginal_ms(context) == pytest.approx(slope, abs=.003)
        policy = policy_cls(ctx_len=context, max_steps=15, cost_profile=df.GLIMMER_VERIFY_COST_PROFILE)
        costs = df._verify_cost_profile(15, policy=policy)
        assert costs[-1] - costs[-2] == pytest.approx(slope, abs=.003)
        lengths.append(df._select_optimal_verify_len(np.full(15, .8), policy=policy))
        for i in range(3):
            policy.record_cycle(16, 3, 100., 85., 15, 15.)
            costs = df._verify_cost_profile(15, policy=policy)
            # The shared policy discards the first verify time to avoid cold-start bias.
            if i or context == 4096:
                assert 95 < costs[-1] < 101
            assert costs[-1] - costs[-2] == pytest.approx(slope, abs=.003)
            if isinstance(policy, df.GlimmerDFlash2Policy):
                assert policy.ctx_len == context + 3 * (i + 1)
                assert policy._ema_draft_ms == policy.parallel_draft_ms
                assert policy.parallel_draft_ms == pytest.approx(15 - 2.5 * .8**(i+1))
    assert lengths[1] < lengths[0]


@pytest.mark.parametrize("policy_cls", [df.GlimmerDFlash2Policy, DinkelbachStoppingPolicy])
@pytest.mark.parametrize("context,observed", [(4096, 5.5), (262144, .8), (262144, 5.5)])
def test_measured_verify_slope_overrides_context_prior(policy_cls, context, observed):
    policy = policy_cls(ctx_len=context, cost_profile=df.GLIMMER_VERIFY_COST_PROFILE)
    for t in (8, 2, 14, 2, 14):
        policy.record_cycle(t, 2, 110, 80 + (t-1)*observed, t-1, 12.5)
    prices = df._verify_cost_profile(15, policy=policy)
    assert prices[-1] - prices[-2] == pytest.approx(observed, abs=.04)


def test_tiered_vocab_bursts_and_promotion():
    sl = df.build_shortlist(128, shortlist_size=16, special_token_ids=(90,))
    tracker = df.TieredVocabTracker(sl, window=3, max_oov=3)
    assert tracker.select_tier(90) == 0 and tracker.select_tier(105) == 1
    tracker.observe_prompt([103, 103, 90, 90, 105, 90])
    assert tracker.extra_oov_ids.dtype == np.int32
    assert tracker.extra_oov_ids.tolist() == [103, 105]
    assert tracker.select_tier(90) == 1
    tracker.observe_tokens([105, 90])
    assert tracker.select_tier(103) == 0
    tracker.observe_tokens([106, 106, 105])
    assert tracker.select_tier(106) == 1
    tracker.observe_tokens([103])
    assert tracker.select_tier(106) == 0
    tracker.observe_tokens([107, 90, 90, 90])
    assert set(tracker.extra_oov_ids) == {105, 106, 107}
    assert tracker.select_tier(103) == 1 and tracker.select_tier(107) == 0


def test_grouped_conv_fp32_residual_and_bf16_default(monkeypatch):
    monkeypatch.setattr(df, "apple_silicon_memory_bytes", lambda: 24 << 30)
    assert df._resolve_codebook_bits(256) == 16
    assert df._resolve_codebook_bits(256, 0) == 0
    rng = np.random.default_rng(104)
    for taps in (2, 3):
        x, residual = (_rand(rng, (1, 11, 64)) for _ in range(2))
        delta, base = _rand(rng, (1, 11, taps, 4)), _rand(rng, (taps, 64))
        got = df._grouped_conv(x, delta, base, taps, 4, 16, residual=residual)
        coeff = base.astype(mx.float32) + mx.repeat(delta.astype(mx.float32), 16, axis=-1)
        ref = coeff[:, :, 0] * x
        for j in range(1, taps):
            ref[:, j:] += coeff[:, j:, j] * x[:, :-j]
        assert got.dtype == mx.bfloat16
        assert _error(got, (ref + residual).astype(mx.bfloat16)) == 0


def test_adaptive_verify_uses_measured_marginal_cost(monkeypatch):
    costs, profile = df.GLIMMER_CYCLE_COST_MS, df.GLIMMER_VERIFY_COST_PROFILE
    assert costs.shape == (16,) and costs[0] > profile.draft_ms
    np.testing.assert_allclose(np.diff(costs), [profile.row_cost(t) for t in range(2, 17)])
    model = _tiny_target()
    with closing(_runner(model)) as runner:
        np.testing.assert_array_equal(runner.cost_profile_ms, costs[1:])
        lattice = _lattice(10, 15)
        monkeypatch.setattr(runner.selector, "score_lattice", lambda *a, **kw: lattice)
        lengths = []
        for marginal_ms in (0.5, 4.0):
            policy = DinkelbachStoppingPolicy(max_steps=15, cost_profile=profile)
            for width in [1, *range(1, 17)]:
                verify_ms = 100 + (width - 1) * marginal_ms
                policy.record_cycle(verify_t=width, emitted=1, cycle_ms=verify_ms + 12,
                                    verify_ms=verify_ms, draft_steps=1, draft_ms=12, accepted=0, tested_steps=1)
            assert set(policy._verify_ms_by_t) == set(range(1, 17))
            path, _, _ = runner.propose_block(10, None, runner.make_cache(), model, policy=policy, adaptive=True)
            assert path == list(range(11, 11 + len(path)))
            lengths.append(len(path))
        assert 1 <= lengths[1] < lengths[0] <= 15


def test_greedy_markov_tree_and_short_match_gate(monkeypatch):
    model = _tiny_target()
    with closing(_runner(model)) as runner:
        ids, scores = _lattice(10, 7, 0.6)
        monkeypatch.setattr(runner.selector, "score_lattice", lambda *a, **kw: (ids, scores))
        cache = runner.make_cache()
        tree = runner.propose_tree(10, None, cache, model, max_draft=7, max_nodes=16, adaptive=False)
        assert tree.tokens[0] == 10 and 2 <= tree.size <= 16
        assert len(tree.children[0]) == 2
        for node in range(tree.size):
            assert tree.tree_mask[node] == sum(1 << i for i in tree.path_to(node))
        # The target takes the runner-up on row zero and follows that Markov chain.
        winners = [75] + [tok + 1 for tok in tree.tokens[1:]]
        produced, path = verify_tree_greedy(tree, winners)
        assert len(path) >= 2 and produced == list(range(75, 75 + len(path)))
        short = [11, 31, 41, 51]
        for threshold, accepted in ((0.5, True), (0.7, False)):
            meta = {}
            proposed, _, _ = runner.propose_block(
                10, None, cache, model, max_draft=7, short_cand=short, short_gate_prob=threshold, meta_out=meta
            )
            assert (proposed == short) is accepted
            assert meta["short_accepted"] == accepted


def test_sampled_markov_children_and_mixed_lookup_residual():
    ids, scores = _lattice(10, 8, 0.6)
    meta = {}
    with closing(_runner(_tiny_target())) as runner:
        select = runner.selector.select_tree
        tree = select(ids, scores, anchor_id=10, sampling=True, temp=1, top_k=2,
                      u_draws=np.full(8, 0.9), meta_out=meta)
        assert tree.size == 16 and not meta["tree_det_nodes"]
        # The first draw follows rank 1. Later distributions must condition on that rank.
        for parent, order in meta["tree_child_order"].items():
            depth = len(tree.path_to(parent)) - 1
            row_ids, probs = meta["tree_q_by_node"][parent]
            np.testing.assert_array_equal(row_ids, ids[depth])
            np.testing.assert_allclose(probs, [0.4, 0.6] if depth else [0.6, 0.4])
            assert [tree.tokens[i] for i in order] == list(row_ids[::-1][:len(order)])
        assert len(meta["tree_child_order"][0]) == 2

        meta = {}
        tree = select(ids, scores, anchor_id=10, sampling=True, temp=1, top_k=2,
                      u_draws=np.full(8, 0.1), lookup_cands=[(5, 22, [75, 77, 79], 0.25)], meta_out=meta)
        first, hedge = meta["tree_child_order"][0]
        assert meta["hedge"] and first not in meta["tree_det_nodes"] and hedge in meta["tree_det_nodes"]
        p_ids = np.tile([99, 0, 0], (tree.size, 1))
        p = np.tile([1., 0., 0.], (tree.size, 1))
        p_ids[0], p[0] = [11, 75, 33], [0.3, 0.6, 0.1]
        # P(11)/Q(11)=1/2. After rejection the residual is {75: 2/3, 33: 1/3}.
        for draws, expected, path in [([0.2], [11, 99], [0, first]),
                                      ([0.8, 0.5], [75, 99], [0, hedge]),
                                      ([0.8, 0.9], [33], [0])]:
            it = iter(draws)
            result = verify_tree_sampled_sparse(
                tree, p_ids, p, [3] * tree.size, meta["tree_q_by_node"], meta["tree_child_order"],
                [99] * tree.size, lambda: next(it, 0.5), meta["tree_det_nodes"],
            )
            assert result == (expected, path)


@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
def test_width16_tree_verify_and_compact_across_swa_wrap(kv_mode):
    from runtime_mlx.glimmer.generate import _commit_tree_cache, _forward_verify_tree_mlx

    model = _tiny_target(kv_mode)
    prompt = mx.array([list(range(10, 40))])
    serial, speculative = model.make_cache(), model.make_cache()
    logits = model(prompt, cache=serial)
    model(prompt, cache=speculative)
    start = speculative.offset
    stores = ("swa_k", "swa_v", "global_k", "global_v", "global_k_scale", "global_v_scale",
              "global_k_bias", "global_v_bias")
    before = {(name, li): np.array(arr) for name in stores for li, arr in getattr(speculative, name).items()}
    taps = (0, 2)
    expected, serial_taps = [], []
    anchor = int(mx.argmax(logits[0, -1]).item())
    tok = anchor
    for _ in range(8):
        logits, tapped, _ = model.forward_with_taps(mx.array([[tok]]), cache=serial, capture_layers=taps)
        tok = int(mx.argmax(logits[0, 0]).item())
        expected.append(tok)
        serial_taps.append(tapped)
    # Force the surviving branch to be non-contiguous in DFS order.
    wrong = [(expected[0] + 1) % model.config.vocab_size] * 8
    tree = build_dfs_tree(anchor, [wrong, expected[:-1]])
    assert tree.size == 16 and start % speculative.swa_window == 14
    logits, tapped = _forward_verify_tree_mlx(model, tree, speculative, capture_layers=taps)
    produced, path = verify_tree_greedy(tree, mx.argmax(logits[0], axis=-1).tolist())
    assert produced == expected and path == [0, *range(9, 16)]
    for li in taps:
        expected_taps = mx.concatenate([h[li] for h in serial_taps], axis=1)
        assert _error(tapped[li][:, path, :], expected_taps) < 0.05
    # Compare raw packed codes and scales to the exact selected rows, independent of GEMM rounding.
    for (name, li), want in before.items():
        cap = want.shape[2]
        dst = (start + np.arange(len(path))) % cap
        src = (start + np.array(path)) % cap
        want[:, :, dst] = np.asarray(getattr(speculative, name)[li])[:, :, src]
    _commit_tree_cache(model, speculative, start, path)
    assert speculative.offset == serial.offset == start + len(path)
    for (name, li), want in before.items():
        got = getattr(speculative, name)[li]
        np.testing.assert_array_equal(np.asarray(got)[:, :, :serial.offset], want[:, :, :serial.offset])
    nxt = mx.array([[expected[-1]]])
    reference, resumed = model(nxt, cache=serial), model(nxt, cache=speculative)
    assert _error(reference, resumed) < 0.05
    assert int(mx.argmax(reference).item()) == int(mx.argmax(resumed).item())


def _tokens(generator, prompt, n, **kwargs):
    return [t for chunk in generator.stream_tokens(prompt, max_tokens=n, **kwargs) for t in chunk]


def _counting_model():
    # Zero transformer projections leave the one-hot residual unchanged.
    model = GlimmerModel(_tiny_config(sliding_window=16, num_hidden_layers=4), kv_mode="bf16")
    model.embed_tokens.weight = mx.eye(256)
    model.lm_head.weight = mx.roll(mx.eye(256), 1, axis=0) * 32
    return model


def test_prompt_lookup_copy_streak_escalates_to_k15():
    model = _counting_model()
    prompt = [*range(10, 95), 230, *range(10, 25)]
    baseline = _tokens(GlimmerGenerator(model), prompt, 55, use_prompt_lookup=False)
    stats = {}
    out = _tokens(GlimmerGenerator(model), prompt, 55, draft_steps=3, stats_out=stats)
    assert out == baseline == list(range(25, 80))
    hist = stats["verify_t_histogram"]
    assert {4, 8, 12, 16} <= hist.keys()
    assert stats["mean_verify_t"] == pytest.approx(sum(t * n for t, n in hist.items()) / sum(hist.values()))
    assert stats["copy_streak_hits"] > 0 and stats["lookup_hits"] >= 15


@pytest.mark.parametrize("case", ["direct", "hedge", "graft", "sampled_graft"])
def test_prompt_lookup_multi_and_graft(monkeypatch, case):
    model = _counting_model()
    graft = case.endswith("graft")
    # Force a root miss. The automaton can now recognise even a three-token suffix.
    if graft:
        from runtime_mlx.common.prompt_lookup import PromptLookup
        monkeypatch.setattr(PromptLookup, "propose_multi", lambda *args, **kw: [])
    prompt = [*range(10, 60), 230, *range(10, 13 if graft else 14)]
    baseline = _tokens(GlimmerGenerator(model), prompt, 12, use_prompt_lookup=False)

    def score(hidden, cand_ids, unary, anchor_id, **kwargs):
        ids, scores = _lattice(anchor_id, len(cand_ids), 0.6 if case == "hedge" else 0.999)
        if case == "hedge":
            ids[0] = ids[0, ::-1]
        ids[1:] += 16  # Only lookup can supply the correct continuation.
        return ids, scores

    mixed = []
    if case == "sampled_graft":
        def verify(tree, ids, mass, counts, q_by_node, order, samples, draw, det_nodes):
            mixed.append((tree, q_by_node, det_nodes))
            return verify_tree_sampled_sparse(tree, ids, mass, counts, q_by_node, order, samples, draw, det_nodes)

        monkeypatch.setattr("runtime_mlx.glimmer.generate.verify_tree_sampled_sparse", verify)

    with closing(_runner(model)) as runner:
        monkeypatch.setattr(runner.selector, "score_lattice", score)
        stats = {}
        generated = _tokens(GlimmerGenerator(model, drafter=runner), prompt, 12, draft_steps=7, stats_out=stats,
                            temp=0.5 if case == "sampled_graft" else 0.0, top_k=2, seed=17)
        assert generated == baseline
        if graft:
            assert stats["graft_checks"] >= stats["graft_matches"] >= 1
            if case == "sampled_graft":
                tree, rows, deterministic = mixed[0]
                # The sampled first token now expands both draft and graft continuations.
                root_child = next(j for j in tree.children[0] if tree.tokens[j] == 14)
                assert 0 in rows and root_child in rows and root_child not in deterministic
                assert any(j in deterministic and tree.tokens[j] == 15 for j in tree.children[root_child])
                assert any(j not in deterministic for j in tree.children[root_child])
                np.testing.assert_array_equal(rows[0][0], [14, 78])
                expected = np.square([0.999, 0.001])
                np.testing.assert_allclose(rows[0][1], expected / expected.sum())
        else:
            assert stats["short_lookup_checks"] > 0
            if case == "hedge":
                assert stats["tree_checks"] >= stats["tree_alt_wins"] >= 1
                assert stats["tree_accepted"] > 0
            else:
                assert stats["lookup_hits"] > 0


@pytest.mark.parametrize("matched", [9, 41])
@pytest.mark.parametrize("snapshot", [None, "memory", "disk"])
def test_draft_swa_hydration_on_prompt_hit(tmp_path, monkeypatch, matched, snapshot):
    model = _tiny_target("q8_0")
    prefix = list(range(10, 10 + matched))
    prompt = [*prefix, 112, 113]
    baseline = _tokens(GlimmerGenerator(model), prompt, 6, use_prompt_lookup=False)
    pc = GlimmerPromptCache(tmp_path, max_entries=2, max_disk_gb=0.01 if snapshot == "disk" else 0)
    with closing(_runner(model)) as runner:
        caches = []
        make_cache = runner.make_cache
        restores = []
        restore = df.DFlash2Cache.restore_from_snapshot

        def tracked_cache(*args, **kwargs):
            cache = make_cache(*args, **kwargs)
            caches.append(cache)
            return cache

        def tracked_restore(cache, snap):
            restores.append(snap["seen"])
            return restore(cache, snap)

        monkeypatch.setattr(runner, "make_cache", tracked_cache)
        monkeypatch.setattr(df.DFlash2Cache, "restore_from_snapshot", tracked_restore)
        prime = GlimmerGenerator(model, drafter=runner if snapshot else None, prompt_cache=pc)
        _tokens(prime, prefix, 1, use_prompt_lookup=False)
        if snapshot == "disk":
            assert len(list(tmp_path.glob("df2_*.safetensors"))) == 1
            # A fresh cache object cannot access the in-memory sidecar.
            pc = GlimmerPromptCache(tmp_path)
        else:
            assert not list(tmp_path.iterdir())
        gen = GlimmerGenerator(model, drafter=runner, prompt_cache=pc)
        stream = gen.stream_tokens(prompt, max_tokens=6, use_prompt_lookup=False)
        first = next(stream)
        draft = caches[-1]
        assert draft.seen + draft.rope_delta == len(prompt)
        assert draft.seen >= min(matched, draft.window)
        assert bool(restores) == bool(snapshot)
        after = draft.snapshot_cpu()
        for key in ("k", "v"):
            for arr in after[key]:
                assert arr.shape[2] == min(len(prompt), draft.window)
                assert float(mx.max(mx.abs(arr[:, :, :-2])).item()) > 0
            if snapshot:
                before = caches[0].snapshot_cpu()
                for old, new in zip(before[key], after[key], strict=True):
                    n = new.shape[2] - 2
                    assert _error(old[:, :, -n:], new[:, :, :n]) == 0
        assert first + [t for chunk in stream for t in chunk] == baseline
        assert gen.last_stats.cached_tokens == matched


@pytest.mark.parametrize("stop", ["legacy", "length", "sample", "eos", "close"])
def test_native_verify_handoff_and_flush(stop):
    """Every rejected anchor must be committed once, including when the consumer closes early."""
    model = _counting_model()
    modern = stop != "legacy"
    commits = []
    checks = []

    class Engine(_MockNativeEngine):
        def verify_block_argmax(self, ids, cache, *, capture_layers, tap_layout, keep_taps_on_gpu,
                                tree_mask=None, tree_pos_offsets=None):
            assert capture_layers == (0, 2) and tap_layout == 1 and keep_taps_on_gpu
            if tree_mask:
                assert tree_pos_offsets == [m.bit_count() - 1 for m in tree_mask]
            checks.append("tree" if tree_mask else "argmax")
            cache.offset += len(ids)
            return [t + 1 for t in ids], None

        def verify_block_sample(self, ids, cache, *, proposals, draft_q_sel, keep_taps_on_gpu,
                                tap_layout, capture_layers):
            assert keep_taps_on_gpu and tap_layout == 1 and capture_layers == (0, 2)
            assert list(proposals) == ids[1:] and all(p == 1 for p in draft_q_sel)
            checks.append("sample")
            cache.offset += len(ids)
            return 0, ids[0] + 1, None

        def step_argmax(self, token, cache, *, capture_layers, tap_layout, keep_taps_on_gpu):
            assert keep_taps_on_gpu and tap_layout == 1 and capture_layers == (0, 2)
            checks.append("step")
            cache.offset += 1
            return token + 1, None

        step_sample = step_argmax

    class Bridge:
        can_read_taps = can_rollback = modern

        def bind_dflash2(self, runner):
            return True

        def unbind_dflash2(self):
            pass

        def df2_append_kv(self, aux, draft, start, *, n_keep=None):
            assert draft.seen == start
            if start:
                assert (aux is None) == modern
                commits.append(("flush" if modern else "host", start))
            draft.seen += n_keep if aux is None else aux.shape[1]

        def df2_propose(self, anchor, emb, draft, block):
            # Both candidates miss. This exercises rollback on every verification.
            k = 2 if modern and stop != "sample" else 1
            return np.tile([210, 211][:k], (block - 1, 1)), np.zeros((block - 1, k, k))

        def df2_sync_propose(self, cache, draft, anchor, block, *, do_rollback, n_keep, start_pos, aux_hidden):
            assert do_rollback and n_keep == 1 and aux_hidden is None
            assert draft.seen == start_pos and cache.offset > start_pos + n_keep
            cache.offset = draft.seen = start_pos + n_keep
            commits.append(("fused", start_pos))
            return self.df2_propose(anchor, None, draft, block)

    engine = Engine(model) if modern else _MockNativeEngine(model)
    model.attach_native_engine(engine)
    with closing(_runner(model)) as runner:
        assert runner.attach_native_hook(Bridge())
        gen = GlimmerGenerator(model, drafter=runner)
        stream = gen.stream_tokens([10, 11, 12], max_tokens=5, use_prompt_lookup=False, draft_steps=3,
                                   eos_ids=[15] if stop == "eos" else [], temp=0.5 if stop == "sample" else 0, seed=1)
        assert next(stream) == [13] and next(stream) == [14]
        if modern:
            assert not commits and not engine.rollback_calls
        if stop == "close":
            stream.close()
            assert commits == [("flush", 3)]
            return
        assert list(stream) == ([[15]] if stop == "eos" else [[15], [16], [17]])
        assert gen.last_stats.used_native_metal
        if not modern:
            assert engine.step_calls == 1 and engine.verify_calls == 3
            assert commits == [("host", i) for i in range(3, 7)]
        else:
            assert engine.step_calls == engine.verify_calls == 0
            assert checks[0] == ("sample" if stop == "sample" else "tree")
            if stop == "eos":
                assert commits == [("fused", 3), ("flush", 4)]
            else:
                assert checks[-1] == "step"
                assert commits == [("fused", 3), ("fused", 4), ("flush", 5), ("flush", 6)]


@metal
@pytest.mark.parametrize("kv_mode", ["bf16", "q8_0", "q4_0"])
def test_native_tree_target_compaction_wraparound(kv_mode, monkeypatch):
    """Compare a non-prefix path with MLX commit, including overwritten ring history."""
    from runtime_mlx.glimmer.generate import _DraftHandoff, _commit_tree_cache
    from runtime_mlx.glimmer.native import GlimmerNativeDecodeEngine

    cfg = _tiny_config(head_dim=128, sliding_window=16)
    model = _build_glimmer_model(cfg, _make_random_weights(cfg, dtype=mx.bfloat16), kv_mode=kv_mode)
    c = _config(vocab_size=cfg.vocab_size, mask_token_id=cfg.vocab_size - 1)
    start, path = 30, [0, 2, 3, 5, 7]
    masks = [1, 3, 5, 13, 29, 45, 109, 173]
    engine = GlimmerNativeDecodeEngine(model)
    model.attach_native_engine(engine)

    def verified_cache():
        target = model.make_cache(max_seq=64)
        for i in (0, 15):
            engine.verify_block_argmax(list(range(i, i + 15)), target)
        engine.verify_block_argmax(list(range(100, 108)), target, tree_mask=masks,
                                   capture_layers=c.target_layer_ids, keep_taps_on_gpu=True, tap_layout=1)
        return target

    def buffers(cache):
        for field in ("swa_k", "swa_v", "global_k", "global_v", "global_k_scale",
                      "global_v_scale", "global_k_bias", "global_v_bias"):
            for arr in getattr(cache, field).values():
                yield np.asarray(arr.view(mx.uint16))

    def unexpected(*args, **kwargs):
        pytest.fail("The native path must not evaluate MLX or rebind target KV")

    try:
        expected = verified_cache()
        _commit_tree_cache(model, expected, start, path, used_native=True)
        with closing(df.DFlash2Runner(c, _weights(c, "q4"), target=model, codebook_bits=16)) as runner:
            for flush in (False, True):
                target = verified_cache()
                generation, desc = target.alloc_gen, engine.cache_desc_ptr
                draft = runner.make_cache(max_seq=64)
                handoff = _DraftHandoff(model, runner, target, draft, c.target_layer_ids)
                assert handoff.enabled and handoff.hook.can_compact_target_kv
                # Pin the draft ring once, as the prefill would.
                handoff.hook._args(draft, start)
                with monkeypatch.context() as patch:
                    patch.setattr(mx, "eval", unexpected)
                    patch.setattr(engine, "bind_cache", unexpected)
                    handoff.defer(start, path, len(masks))
                    assert target.offset == start + len(masks)
                    if flush:
                        handoff.flush()
                    else:
                        runner.propose_block(17, None, draft, model, fused_sync=handoff.pending)
                assert draft.seen == target.offset == expected.offset == start + len(path)
                assert target.alloc_gen == generation and engine.cache_desc_ptr == desc
                for actual, ref in zip(buffers(target), buffers(expected), strict=True):
                    np.testing.assert_array_equal(actual, ref)
    finally:
        model.attach_native_engine(None)


def test_online_tree_newton_caps_modes_and_window():
    fit = df.OnlineTreeCalibrator()
    original = fit.theta[0].copy()
    # The first 64 labels fall outside the rolling window. Capped negatives
    # contribute a constant cost and must not pull the slope towards zero.
    fit.observe([(3, .9, True, 1.)] * 64)
    labels = [(0, .75, i < 12, 1.) for i in range(16)]
    labels += [(1, .75, i < 4, 1.) for i in range(16)]
    labels += [(2, .95, False, .1)] * 32
    for _ in range(8):
        fit.observe(labels)
    fit.fit()
    assert fit.predict(.75, 0) == pytest.approx(.75, abs=.05)
    assert fit.predict(.75, 1) == pytest.approx(.25, abs=.05)
    assert fit.predict(.95, 2, cap=.1) == .1
    np.testing.assert_allclose(fit.theta[0, 3:], original[3:], atol=1e-7)
    np.testing.assert_array_equal(fit.theta[1], original)
    converged = fit.theta.copy()
    fit.fit()
    np.testing.assert_allclose(fit.theta, converged, atol=1e-7)


def test_calibrated_tree_merges_lookup_and_stops_at_eos():
    ids, scores = _lattice(10, 3, .65)
    fit = df.OnlineTreeCalibrator()
    chain = [11, 12, 77, 200, 201]
    meta = {}
    with closing(_runner(_tiny_target())) as runner:
        tree = runner.selector.select_tree(
            ids, scores, 10, calibrator=fit, lookup_cands=[(12, 10, chain)], meta_out=meta, stop_ids=[200],
        )
    assert tree.size <= 16
    for cs in tree.children:
        assert len(cs) == len({tree.tokens[j] for j in cs})
    path = [0]
    for tok in chain[:-1]:
        path.append(next(j for j in tree.children[path[-1]] if tree.tokens[j] == tok))
    assert not tree.children[path[-1]]
    # Joined nodes carry draft and chain labels, including a divergent runner-up.
    assert all(meta["tree_edges"][j][0] > 0 for j in path[1:-1])
    assert [meta["tree_edges"][j][2] for j in path[1:]] == [0, 0, 1, 3]
    assert {tree.tokens[j] for j in tree.children[path[2]]} == {13, 77}
    assert meta["tree_edges"][next(j for j in tree.children[path[2]] if tree.tokens[j] == 13)][1] < .5
    winners = [0] * tree.size
    for i, tok in zip(path, chain):
        winners[i] = tok
    assert verify_tree_greedy(tree, winners) == (chain, path)
    prior = fit.chain_rates(12)
    fit.observe_tree(tree, path, chain, meta)
    assert all(fit.chain_rates(12)[0, [0, 1, 3]] > prior[0, [0, 1, 3]])
    assert fit.chain_rates(12)[0, 2] == prior[0, 2]
    np.testing.assert_array_equal(prior, fit.chain_rates(12, sampling=True))


def test_sampled_chain_preserves_target_mass():
    # Exhaust the two stochastic outcomes. The chain token is outside Q.
    ids, scores = _lattice(10, 2, .6)
    target = {11: .2, 75: .5, 91: .2, 92: .1}
    empirical = dict.fromkeys(target, 0.)
    with closing(_runner(_tiny_target())) as runner:
        for draw, weight in [(0.1, .6), (0.9, .4)]:
            meta = {}
            tree = runner.selector.select_tree(
                ids, scores, 10, sampling=True, temp=1., top_k=2, u_draws=np.full(15, draw),
                lookup_cands=[(8, 10, [91, 92])], meta_out=meta,
            )
            first, hedge = meta["tree_child_order"][0]
            assert first not in meta["tree_det_nodes"] and hedge in meta["tree_det_nodes"]
            p_ids = np.tile(list(target), (tree.size, 1))
            p = np.tile(list(target.values()), (tree.size, 1))
            for i in range(6):
                for j in range(4):
                    uniforms = iter(((i + .5) / 6, (j % 2 + .5) / 2, (j // 2 + .5) / 2))
                    out, _ = verify_tree_sampled_sparse(
                        tree, p_ids, p, [4] * tree.size, meta["tree_q_by_node"], meta["tree_child_order"],
                        [92] * tree.size, lambda: next(uniforms, .5), meta["tree_det_nodes"],
                    )
                    empirical[out[0]] += weight / 24
    assert empirical == pytest.approx(target, abs=1e-9)


@metal
@pytest.mark.parametrize("k", [8, 16])
def test_metal_select_tree_matches_reference(k):
    c = _config(selector_top_k=k)
    target = _target(c)
    fit = df.OnlineTreeCalibrator()
    fit.theta[0] = np.r_[1.25, np.linspace(.2, -.6, 15)]
    with closing(df.DFlash2Runner(c, _weights(c, "q4"), target=target, codebook_bits=16)) as runner:
        cache = runner.make_cache()
        bridge = runner._native_hook
        for gamma, adaptive in [(3, False), (15, True), (15, False)]:
            ids, scores = bridge.df2_propose(17, None, cache, gamma + 1)
            chain = [int(ids[0, scores[0, 0].argmax()]), int(ids[1, 1]), 19, 88, 102]
            for lookup in ([], [(7, 10, chain)]):
                opts = dict(max_nodes=16, lookup_cands=lookup, stop_ids=(88,), adaptive=adaptive, calibrator=fit)
                ref_meta, gpu_meta = {}, {}
                expected = runner.selector.select_tree(
                    ids, scores, 17, meta_out=ref_meta, cost_profile_ms=runner.cost_profile_ms, **opts,
                )
                actual = runner.propose_tree(17, None, cache, target, max_draft=gamma, meta_out=gpu_meta, **opts)
                assert expected == actual
                assert ref_meta["tree_child_order"] == gpu_meta["tree_child_order"]
                np.testing.assert_allclose(ref_meta["tree_edges"], gpu_meta["tree_edges"], atol=2e-6)
