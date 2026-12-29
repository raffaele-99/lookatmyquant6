"""CPU checks for the resident verifier and sampled draft policy."""

from types import SimpleNamespace

import numpy as np
import pytest

from runtime_mlx.common.speculative import DinkelbachStoppingPolicy
from runtime_mlx.qwen4.generate import _UniformBuffer, _build_mtp_chain_gate_cfg, _draft_block_native_mtp


class _Uniforms(_UniformBuffer):
    def __init__(self, seed):
        super().__init__(None)
        self.rng = np.random.default_rng(seed)

    def _block(self, n):
        return self.rng.random(n, dtype=np.float32)


@pytest.mark.parametrize("offset", [0, 49, 50, 61, 62, 63, 64])
def test_chain_uniforms_preserve_stepwise_draws(offset):
    for used in range(16):
        expected, actual = _Uniforms(101), _Uniforms(101)
        for stream in (expected, actual):
            stream.draw_n(offset)
        peeked = actual.peek_n(15)
        np.testing.assert_array_equal(peeked, actual.peek_n(15))
        for i in range(used):
            assert expected.draw_one() == actual.draw_one() == peeked[i]
        # Preserve the verification stream, including the existing draw_n block boundary.
        np.testing.assert_array_equal(actual.draw_n(used), expected.draw_n(used))
        assert actual.draw_one() == expected.draw_one()
        np.testing.assert_array_equal(actual.draw_n(64), expected.draw_n(64))


class _Engine:
    _has_cert4p1 = True
    has_gpu_embed = True

    def __init__(self, gated, probabilities, limit):
        self.has_mtp_chain_gate = gated
        self.probabilities = probabilities
        self.limit = limit
        self.calls = 0
        self.tokens = []

    def _step(self, token, u):
        assert token == (self.tokens[-1] if self.tokens else 5)
        i = len(self.tokens)
        p = self.probabilities[min(i, len(self.probabilities) - 1)]
        ids = np.array([10 + i, 40 + i], dtype=np.uint32)
        probs = np.array([p, 1 - p], dtype=np.float32)
        idx = int(u >= p)
        self.tokens.append(int(ids[idx]))
        return int(ids[idx]), float(probs[idx]), 2, ids, probs

    def mtp_step_sample(self, token, *args, u_val, **kw):
        self.calls += 1
        return self._step(token, u_val)

    def mtp_chain_sample(self, kv, *, tok_id, chain_len, u_vals, gate_cfg, save_anchor_after_0, **kw):
        assert save_anchor_after_0 == (self.calls == 0)
        self.calls += 1
        assert self.has_mtp_chain_gate == (gate_cfg is not None)
        assert len(u_vals) == chain_len
        cols = ([], [], [], [], [])
        for u in u_vals:
            if len(self.tokens) == self.limit:
                break
            row = self._step(tok_id, u)
            tok_id = row[0]
            for col, val in zip(cols, row):
                col.append(val)
        return cols


def _draft(monkeypatch, mode, *, seed=42, probabilities=(1.0,), limit=11, eos=None, graft=None):
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN", str(int(mode != "single")))
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN_BASE", "3")
    engine = _Engine(mode == "gated", probabilities, limit)
    policy = DinkelbachStoppingPolicy(
        base_steps=3, max_steps=11, sampling_mode=True, prior_tau=0.4, ood_rho=(1.0,) * 12,
    )
    model = SimpleNamespace(
        lm_head=SimpleNamespace(draft_vocab_ids_np=np.arange(120, dtype=np.int32), can_draft_vocab=False),
        # A streamed target must not build a second embedding table to draft.
        embed=SimpleNamespace(_gpu_dense=None),
        is_split=False,
    )
    stream = _Uniforms(seed)
    stream.draw_n(62)
    ids, *_, meta = _draft_block_native_mtp(
        model, None, engine, SimpleNamespace(seen_tokens=10, mark_anchor=lambda: None), 5, None, 0, 3,
        remaining=15, sampling=True, temp=1.0, top_p=0.95, top_k=20,
        u_buf=stream, confidence_policy=policy, short_cand=None, short_gate_prob=0.25,
        lookup_cands=None, lookup_obj=graft, graft_limit=3, eos_ids=eos, allow_tree=False,
    )
    return ids, meta, stream.draw_n(len(ids)), stream.draw_one(), engine.calls


@pytest.mark.parametrize("seed", [42, 101, 2026])
@pytest.mark.parametrize("mode", ["gated", "ungated"])
@pytest.mark.parametrize("case", ["long", "uncertain", "eos", "graft"])
def test_chain_matches_stepwise_proposals_and_verifier_draws(monkeypatch, seed, mode, case):
    args = dict(seed=seed)
    if case == "uncertain":
        args["probabilities"] = (0.5,)
    elif case == "eos":
        args["eos"] = {11}
    elif case == "graft":
        args["graft"] = SimpleNamespace(propose_graft=lambda *a, **kw: (9, 42, [60, 61, 62, 63, 64]))
    single = _draft(monkeypatch, "single", **args)
    chained = _draft(monkeypatch, mode, **args)
    if case == "long":
        assert len(chained[0]) == 11
        assert chained[-1] == (1 if mode == "gated" else 4)
    elif case == "graft":
        assert chained[0] == [10, 60, 61, 62, 63, 64]
    elif case == "uncertain":
        # 0.74 ** 2 * 0.762 clears 0.40. The third draw falls below it.
        assert len(chained[0]) == 3
    else:
        assert chained[0] == [10, 11]
    assert single[0] == chained[0]
    for a, b in zip(single[1]["native_q"], chained[1]["native_q"]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(single[2], chained[2])
    assert single[3] == chained[3]


@pytest.mark.parametrize("limit", [0, 1, 2, 4])
def test_cert_overflow_keeps_only_the_certified_prefix(monkeypatch, limit):
    ids, meta, acceptance, bonus, _ = _draft(monkeypatch, "gated", limit=limit)
    assert ids == list(range(10, 10 + limit))
    assert (meta["native_q"] is None) == (limit == 0)
    ref = _Uniforms(42)
    ref.draw_n(62)
    for _ in ids:
        ref.draw_one()
    np.testing.assert_array_equal(acceptance, ref.draw_n(limit))
    assert bonus == ref.draw_one()


def test_policy_counts_trials_and_respects_eos_capacity():
    policy = DinkelbachStoppingPolicy(base_steps=3, max_steps=11, sampling_mode=True)
    assert _build_mtp_chain_gate_cfg(policy, set(range(9)), 11) is None
    # The policy sees a one-step rejection followed by a ten-step success.
    for _ in range(100):
        for hits, trials in [(0, 1), (10, 10)]:
            policy.record_cycle(11, hits + 1, 35.0, 30.0, 11, 5.0, accepted=hits, tested_steps=trials)
    assert policy._ema_step_acc == pytest.approx(10 / (10 + 0.88))


def _sparse_verifier():
    """Run the actual verifier with host arrays in place of the Metal outputs."""
    from runtime_mlx.qwen4.native.native_decode import Qwen4NativeEngine

    def forward(_, args):
        assert args.sample_mode == args.sample_write_q == 1
        for i in range(args.T):
            args.sample_q_cnt_out[i] = 3
            u = args.sample_u[i]
            args.sample_tok_out[i] = 11 if u < 0.5 else (3 if u < 0.75 else 1)
        return 0

    # P = {11: 1/2, 3: 1/4, 1: 1/4}. Q = {11: 1/4, 3: 1/2, 9: 1/4}.
    # Exactly half the proposals match. Residual sampling splits evenly between 1 and 11.
    engine = SimpleNamespace(
        has_gpu_embed=True, _has_cert4p1=True, flush_deferred_gdn=lambda: None,
        _ensure_cache_ready=lambda *a, **kw: None, _prepare_ple=lambda *a, **kw: (None, None, [None]),
        _build_cache_desc=lambda *a, **kw: (None, None), _run_forward=forward,
        _io_topk_ids_u32=np.array([[11, 3, 1]] * 3, dtype=np.uint32),
        _io_topk_probs_f32=np.array([[0.5, 0.25, 0.25]] * 3, dtype=np.float32),
    )

    def verify(proposals, ua, uf, width):
        cache = SimpleNamespace(seen_tokens=4096)
        inputs = [100, *proposals][:width]
        count = len(proposals)
        accepted, n, _ = Qwen4NativeEngine.forward_verify_sampled(
            engine, np.array([inputs]), cache, temp=1.0, top_p=0.95, top_k=20,
            proposals=proposals, record_hist=False, draft_mode=int(bool(proposals)),
            draft_q_sel=np.array([0.5 if token == 3 else 0.25 for token in proposals]),
            draft_q_cnt=np.full(count, 3), draft_q_stride=3,
            draft_q_ids_np=np.array([[11, 3, 9]] * count),
            draft_q_probs_np=np.array([[0.25, 0.5, 0.25]] * count),
            u_accept=np.array(ua), u_final=uf,
        )
        assert cache.seen_tokens == 4096 + width
        assert len(accepted) == min(width, n + 1)
        return accepted, n

    return verify


@pytest.mark.parametrize("bonus", [False, True])
def test_native_sparse_rejection_known_marginal(bonus):
    verify = _sparse_verifier()
    counts = {11: 0, 3: 0, 1: 0}
    matches = 0
    for draft in (11, 3, 3, 9):
        for ua in (0.25, 0.75):
            for uf in (0.125, 0.375, 0.625, 0.875):
                out, n = verify([draft], [ua], uf, 1 + int(bonus))
                counts[out[0]] += 1
                matches += n
    assert counts == {11: 16, 3: 8, 1: 8}
    assert matches == 16
    assert verify([], [], 0.875, 1) == ([1], 0)


def _resident_policy(*, long_prompt=False):
    from runtime_mlx.qwen4.generate import _LongPromptMTPPolicy, _MTP_COST, _SampledMTPPolicy

    policy = _LongPromptMTPPolicy if long_prompt else _SampledMTPPolicy
    return policy(
        base_steps=3, max_steps=11, sampling_mode=True, prior_tau=0.4,
        tau_floor=0.34, tau_ceil=0.52, cost_profile=_MTP_COST,
    )


def test_long_prompt_draft_extends_only_uncovered_buckets():
    from runtime_mlx.qwen4.generate import _extra_tail_start

    head = SimpleNamespace(
        _cert4p1=SimpleNamespace(mat_rows=[64, 512, 512, 1024, 2048]),
        can_draft_vocab=True, _draft_cfg=(9, 0, None), _fast_groups=[{}, {"n_mats": 6}],
    )
    assert _extra_tail_start(head, 4096) == -1
    assert _extra_tail_start(head, 262144) == 3
    for matrices in (5, 11):
        head._draft_cfg = (matrices, 0, None)
        assert _extra_tail_start(head, 262144) == -1
    head.can_draft_vocab = False
    head._draft_cfg = None
    assert _extra_tail_start(head, 262144) == -1


def test_long_prompt_estimate_only_changes_near_certain_successors():
    short = _resident_policy()
    long = _resident_policy(long_prompt=True)
    for depth in range(15):
        assert long.step_accept(1.0, depth) == pytest.approx(0.96)
        for p in (0.05, 0.5, 0.998):
            assert long.step_accept(p, depth) == short.step_accept(p, depth)
    assert _build_mtp_chain_gate_cfg(long, None, 15)["long_prompt"]
    assert not _build_mtp_chain_gate_cfg(short, None, 11)["long_prompt"]


def test_resident_policy_charges_target_rows_and_adapts_to_latency():
    policy = _resident_policy()
    assert policy.marginal_verify_ms(4) == pytest.approx(2.5)
    assert policy.marginal_verify_ms(5) == pytest.approx(3.7)
    assert policy.tau_chain(2) < policy.tau_chain(3)
    assert policy.tau_bonus(4) < policy.tau_chain(3)
    # The same prefix can justify a cheap fourth row but not a fifth.
    assert policy.should_continue_step(2, 0.90, 0.50, 11)
    assert not policy.should_continue_step(3, 0.90, 0.50, 11)
    assert not policy.should_continue_step(2, 1.0, 1.0, 2)

    # Equal average throughput, different measured costs for an extra target row.
    fast, slow = _resident_policy(), _resident_policy()
    for n in range(128):
        width = 2 + n % 5
        for pol, slope in [(fast, 1.0), (slow, 5.0)]:
            ms = 27.0 + (width - 4) * slope
            pol.record_cycle(width, 3, ms + 3.0, ms, 3, 3.0)
    assert fast.marginal_verify_ms(5) < policy.marginal_verify_ms(5) < slow.marginal_verify_ms(5)
    assert fast.tau_chain(3) < policy.tau_chain(3) < slow.tau_chain(3)
    assert fast.tau_bonus(4) < slow.tau_bonus(4)


def test_resident_cost_fit_excludes_one_time_queue_attachment():
    steady, cold = _resident_policy(), _resident_policy()
    for policy, extra in ((steady, 0.0), (cold, 55.0)):
        policy.record_cycle(7, 4, 45.0 + extra, 39.0 + extra, 6, 6.0)
        for width in (2, 4, 3, 4, 5):
            ms = 16.0 + 3.0 * width
            policy.record_cycle(width, 2, ms + 3.0, ms, 3, 3.0)
    assert cold.lambda_tok_per_ms < steady.lambda_tok_per_ms
    for width in range(2, 9):
        assert cold.marginal_verify_ms(width) == steady.marginal_verify_ms(width)


@pytest.mark.parametrize("long_prompt", [False, True])
def test_adaptive_bonus_preserves_second_token_distribution(long_prompt):
    from collections import Counter
    from itertools import product

    policy = _resident_policy(long_prompt=long_prompt)
    verify = _sparse_verifier()
    second = Counter()
    widths = set()
    for tokens in product((11, 3, 3, 9), repeat=2):
        q = [0.5 if token == 3 else 0.25 for token in tokens]
        for draws in product((0.25, 0.75), repeat=2):
            width = policy.verify_width(q, draws)
            widths.add(width)
            for u_final in (0.125, 0.375, 0.625, 0.875):
                out, matches = verify(list(tokens), draws, u_final, width)
                if matches:
                    second[out[1]] += 1
    assert widths == {2, 3}
    assert second == {11: 64, 3: 32, 1: 32}


def test_bonus_stopping_uses_only_the_verified_prefix():
    policy = _resident_policy()
    # Changing the first proposal's acceptance draw can only affect row two or later.
    assert policy.verify_width([0.01], [0.99]) == 1
    assert policy.verify_width([0.01], [0.01]) == 2
    for p in (0.01, 0.50, 1.0):
        for u in (0.0, 0.9):
            assert policy.verify_width([0.01, p], [0.99, u]) == 1
            assert policy.verify_width([1.0, p], [0.5, u]) >= 2
    assert policy.verify_width([1.0, 1.0], [0.5, 0.5]) == 3


def _stream_stubs(engine):
    class Head:
        can_draft_vocab = True
        draft_vocab_ids_np = np.arange(120, dtype=np.int32)
        _draft_cfg = object()

    kv = SimpleNamespace(
        seen=0, seen_tokens=0, _streaming=True, last_hidden=None, start_streaming=lambda: None,
        truncate=lambda n: None, mark_anchor=lambda: None,
    )
    model = SimpleNamespace(
        lm_head=Head(), embed=SimpleNamespace(_gpu_dense=object()), is_split=False,
        config=SimpleNamespace(eos_token_id=111, vocab_size=120),
        make_cache=lambda **kw: SimpleNamespace(seen_tokens=0, prefill_chunk=512),
        prefill=lambda *a, **kw: (np.zeros((1, 1, 120)), None),
        _get_native_engine=lambda: engine,
    )
    drafter = SimpleNamespace(
        default_draft_steps=3, needs_wide_hidden=True,
        make_cache=lambda **kw: kv, _get_native_engine=lambda: engine,
    )
    return model, drafter


def test_no_bonus_full_match_keeps_only_verified_hidden_rows(monkeypatch):
    import importlib

    gen = importlib.import_module("runtime_mlx.qwen4.generate")
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN", "0")
    monkeypatch.setenv("LAMQ_QWEN4_SAMPLED_TREE", "0")
    monkeypatch.setenv("LAMQ_QWEN4_DINKELBACH", "1")
    monkeypatch.setattr(gen, "_sample_next_mx", lambda *a, **kw: 5)
    monkeypatch.setattr(gen, "apple_silicon_memory_bytes", lambda: 0)
    monkeypatch.setattr(gen, "current_capacity_controller", lambda: None)
    draws = SimpleNamespace(draw_one=lambda: 0.0, draw_n=lambda n: np.full(n, 0.99, np.float32))
    monkeypatch.setattr(gen, "_UniformBuffer", lambda _: draws)
    events = []

    class Engine(_Engine):
        def mtp_sync_and_step_sample(self, cache, dk, *, tok_id, n_keep, row_off, upd_tok_ids, upd_h_rows, **kw):
            assert (tok_id, n_keep, row_off, upd_tok_ids, upd_h_rows) == (10, 1, 0, [], [])
            events.append("sync")
            return self._step(tok_id, kw["u_val"])

        def forward_verify_sampled(self, ids, cache, *, proposals, **kw):
            assert ids.tolist() == ([[5]] if not events else [[10]])
            assert proposals == [10 + len(self.tokens) - 1]
            events.append("verify")
            cache.seen_tokens += 1
            return proposals, 1, None

    engine = Engine(False, (0.01,), 2)
    model, drafter = _stream_stubs(engine)
    stats = {}
    out = list(gen.stream_qwen4(
        model, [1, 2], max_tokens=4, drafter=drafter, eos_ids={11},
        temp=1.0, top_p=0.95, top_k=20, stats_out=stats,
    ))
    assert out == [[5], [10], [11]]
    assert events == ["verify", "sync", "verify"]
    assert stats["verify_t_histogram"] == {1: 2}


def test_forward_profile_collects_stages_without_double_counting():
    from runtime_mlx.qwen4.native.native_decode import Q4ForwardArgs, _ForwardProfile

    p = _ForwardProfile(count=4, frequency=10_000, replay_delta=1, candidates=13)
    p.survivors[0:2] = [3, 1]
    p.routed_layers = 1
    p.units[0:12] = [10, 0, 0, 0, 10, 0, 3, 0, 0, 0, 3, 0]
    p.stamps[0].stage = b"start"
    for i, stage in enumerate([b"moe", b"inter_cb_gap", b"moe"], 1):
        p.stamps[i].stage = stage
        p.stamps[i].ticks = 10 * i
    args = Q4ForwardArgs(T=2, logits_mode=2, sample_top_k=20, gdn_n_pending=4)
    assert p.summary(args) == {
        "T": 2, "top_k": 20, "pending": 4, "replay_delta": True, "candidates": 13,
        "survivors": [3, 1], "overflow": False, "gpu_ms": 6.0,
        "stages_ms": {"moe": 4.0, "inter_cb_gap": 2.0},
        "routed_layers": 1, "expert_weight_bytes": 13 * (1024 * 514 + 2048 * 194),
        "units_rtr234": {
            "gu_single": [10, 0, 0], "dn_single": [0, 10, 0],
            "gu_group": [3, 0, 0], "dn_group": [0, 3, 0],
        },
    }
    assert _ForwardProfile().summary(args)["gpu_ms"] is None


@pytest.mark.parametrize("total", [2, 3, 4, 5])
def test_linear_mtp_output_budget_and_pending_sync(monkeypatch, total):
    """Drive the real stream with host-only target, drafter and uniform stubs."""
    import importlib

    gen = importlib.import_module("runtime_mlx.qwen4.generate")
    events = []
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN", "0")
    monkeypatch.setenv("LAMQ_QWEN4_SAMPLED_TREE", "0")
    monkeypatch.setattr(gen, "_sample_next_mx", lambda *a, **kw: 5)
    monkeypatch.setattr(gen, "_UniformBuffer", lambda _: _Uniforms(42))
    monkeypatch.setattr(gen, "apple_silicon_memory_bytes", lambda: 0)
    monkeypatch.setattr(gen, "current_capacity_controller", lambda: None)

    class Engine(_Engine):
        def forward_verify_sampled(self, ids, cache, *, proposals, draft_q_sel, **kw):
            assert ids.tolist() == [[5, *proposals]]
            assert len(proposals) == min(total - 2, 2)
            np.testing.assert_array_equal(draft_q_sel, np.ones(len(proposals)))
            events.append("verify")
            cache.seen_tokens += ids.shape[1]
            return [*proposals, 77], len(proposals), None

        def mtp_sync_fast(self, *args, n_keep, upd_tok_ids, **kw):
            assert n_keep == 3 and upd_tok_ids == [10, 11]
            events.append("sync")

        def forward_sample_token(self, token, *args, **kw):
            assert token == (5 if total == 2 else 77)
            events.append("single")
            return 78

    engine = Engine(False, (1.0,), 2)
    model, drafter = _stream_stubs(engine)
    stats = {}
    out = list(gen.stream_qwen4(
        model, [1, 2], max_tokens=total, drafter=drafter, draft_steps=2,
        temp=1.0, top_p=0.95, top_k=20, stats_out=stats,
    ))
    assert sum(map(len, out)) == total
    assert engine.calls == min(total - 2, 2)
    expected = {2: ["single"], 3: ["verify"], 4: ["verify"], 5: ["verify", "sync", "single"]}
    assert events == expected[total]
    assert stats["tokens_per_check"] == (total - 1) / (2 if total == 5 else 1)
    widths = {2: {1: 1}, 3: {2: 1}, 4: {3: 1}, 5: {3: 1, 1: 1}}
    assert stats["verify_t_histogram"] == widths[total]
    assert stats["mean_verify_t"] == stats["tokens_per_check"]  # Every proposal matched.
    assert stats["mean_verify_ms_by_t"].keys() == widths[total].keys()
    assert min(stats["mean_verify_ms_by_t"].values()) >= 0.0

@pytest.mark.parametrize("deferred", [False, True])
def test_rollback_uses_latest_written_half(deferred):
    from runtime_mlx.qwen4.native.native_decode import Q4CacheDesc, Qwen4NativeEngine

    def rollback(_, desc, keep, off, pos):
        assert (keep, off, pos) == (3, 16, 4096)
        return 0

    def cache_desc(cache, alt, swap_rec):
        assert swap_rec != deferred
        assert (alt is None) == deferred
        return Q4CacheDesc(), None

    cache = SimpleNamespace(_gdn_last_deferred_write=deferred, _gdn_last_write_off=16)
    engine = SimpleNamespace(
        _gdn_pending_cache=cache, _build_cache_desc=cache_desc, _s_alt_pool={}, _handle=None,
        lib=SimpleNamespace(q4_engine_rollback_ex=rollback),
    )
    Qwen4NativeEngine.rollback(engine, cache, 3, 4096)
    assert engine._gdn_pending_cache is None
    assert cache._gdn_pending_slots == [] and not cache._gdn_last_deferred_write


@pytest.mark.parametrize("slots, width, tree, expected", [
    ([16, 17, 18], 13, False, 19),
    ([16, 17, 18], 14, False, 0),
    ([16, 18], 2, False, 0),
    ([16, 17], 2, True, 0),
    ([16, 17, 18, 19, 20, 21], 2, False, 0),
])
def test_deferred_gdn_appends_only_short_linear_prefixes(slots, width, tree, expected):
    from runtime_mlx.qwen4.native.native_decode import Qwen4NativeEngine

    cache = SimpleNamespace(_gdn_pending_slots=slots, _gdn_write_half=0)
    engine = SimpleNamespace(_flush_other_pending_gdn=lambda cache: None)
    off, n, packed = Qwen4NativeEngine._pack_gdn_pending(engine, cache, for_tree=tree, append_rows=width)
    assert (off, n, list(packed[:n])) == (expected, len(slots), slots)


def test_restore_discards_stale_gdn_history():
    from runtime_mlx.qwen4.cache import Qwen4CacheMLX
    from runtime_mlx.qwen4.native.native_decode import Qwen4NativeEngine

    cache = Qwen4CacheMLX(SimpleNamespace(indexer_compress_ratio=4), kv_mode="q8_0")
    snap = cache.clone_state()
    cache._gdn_pending = 2
    cache._gdn_pending_slots = [16, 17]
    cache._gdn_last_write_off = 16
    cache._gdn_last_deferred_write = True
    cache._gdn_flush_fn = lambda: pytest.fail("Replayed discarded history")
    cache.restore_state(snap)
    cache.flush_deferred_gdn()
    engine = SimpleNamespace(_flush_other_pending_gdn=lambda cache: None)
    off, n, slots = Qwen4NativeEngine._pack_gdn_pending(engine, cache)
    assert (off, n) == (0, 0) and not any(slots)
    assert cache._gdn_last_write_off == 0 and not cache._gdn_last_deferred_write
