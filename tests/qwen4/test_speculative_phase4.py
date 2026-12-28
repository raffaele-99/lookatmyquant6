"""Unit and synthetic E2E tests for Phase 4 Qwen4 speculative decoding (Dinkelbach, grafting, tree verification)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.dense_stage import _u32, build_fast_luts
from runtime_mlx.common.metal_ops import (
    gdn_pre_dyn_kernel,
    gdn_pre_tree_kernel,
    gdn_rollback_path_ab_kernel,
    gdn_step_dyn_ab_kernel,
    gdn_step_tree_ab_kernel,
)
from runtime_mlx.common.speculative import (
    DinkelbachStoppingPolicy,
    build_dfs_tree,
    verify_sampled_sparse,
    verify_tree_sampled_sparse,
)
from runtime_mlx.qwen4 import Qwen4MLXModel, stream_qwen4
from runtime_mlx.qwen4.generate import (
    _PromptTailCandTracker,
    _build_mtp_chain_gate_cfg,
    _build_sampled_graft_native_q,
    _draft_block_native_mtp,
)
from runtime_mlx.qwen4.kernels import build_qwen4_tree_plan
from runtime_mlx.qwen4.linear import PackedQwen4LMHeadMLX
from runtime_mlx.qwen4.mtp import load_qwen4_drafter_mlx
from runtime_mlx.qwen4.prompt_cache import Qwen4PromptCache
from tests.qwen4.test_qwen4_mlx_e2e import _build_synthetic_qwen4_and_mtp


@pytest.fixture(scope="module")
def synthetic_phase4_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _build_synthetic_qwen4_and_mtp(tmp_path_factory.mktemp("qwen4_phase4"))


def test_gdn_tree_metal_kernels_bit_exact() -> None:
    """Tree GDN pre-conv, DFS recurrence, and path rollback match linear single-branch execution bit-exact."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(1234)
    HK, HV, DK, DV = 4, 8, 64, 64
    CD = 2 * HK * DK + HV * DV

    # Multi-branch tree with depth-3 primary branch + depth-2 hedge branch + depth-1 sibling (max_stack=1)
    # Plus nested-fork tree (max_stack=2).
    trees = [
        build_dfs_tree(10, [[11, 12, 13], [21, 22], [31]]),
        build_dfs_tree(10, [[11, 12, 13], [11, 14], [21]]),
    ]
    for tree in trees:
        T = tree.size
        plan = build_qwen4_tree_plan(tree, start_pos=5)
        qkv = mx.array(rng.standard_normal((T, CD)).astype(np.float32), mx.bfloat16)
        cs_in = mx.array(rng.standard_normal((3, CD)).astype(np.float32), mx.bfloat16)
        conv_w = mx.array(rng.standard_normal((4, CD)).astype(np.float32), mx.float32)
        ab_p = mx.array(rng.standard_normal((T, 2 * HV)).astype(np.float32), mx.bfloat16)
        A_exp_neg = mx.array(-np.exp(rng.uniform(-2.0, 0.0, size=(HV,)).astype(np.float32)), mx.float32)
        dt_bias = mx.array(rng.uniform(-0.5, 0.5, size=(HV,)).astype(np.float32), mx.float32)
        S_in = mx.array(rng.standard_normal((HV, DV, DK)).astype(np.float32), mx.float32)

        (x_tree,) = gdn_pre_tree_kernel(
            inputs=[qkv, cs_in, conv_w, plan["gdn_conv_anc_mx"], _u32(T)],
            template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mx.bfloat16)],
            grid=(CD, 1, 1), threadgroup=(DK, 1, 1),
            output_shapes=[(T, CD)], output_dtypes=[mx.float32],
        )
        (y_tree,) = gdn_step_tree_ab_kernel(
            inputs=[x_tree, ab_p, A_exp_neg, dt_bias, S_in, plan["parents_mx"], plan["child_counts_mx"], _u32(T)],
            template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV), ("MAX_STACK", plan["max_stack"])],
            grid=(32, DV, HV), threadgroup=(32, 8, 1),
            output_shapes=[(T, HV * DV)], output_dtypes=[mx.float32],
        )
        mx.eval(x_tree, y_tree)
        x_tree_np = np.asarray(x_tree, dtype=np.float32)
        y_tree_np = np.asarray(y_tree, dtype=np.float32)

        # Verify EVERY node's ancestor path matches linear gdn_pre_dyn + gdn_step_dyn_ab BIT-EXACT (0.00e+00)!
        for node in range(T):
            path = tree.path_to(node)
            p_len = len(path)
            p_mx = mx.array(path, dtype=mx.int32)
            x_lin, _ = gdn_pre_dyn_kernel(
                inputs=[qkv[p_mx], cs_in, conv_w, _u32(p_len)],
                template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mx.bfloat16)],
                grid=(CD, 1, 1), threadgroup=(DK, 1, 1),
                output_shapes=[(p_len, CD), (3, CD)], output_dtypes=[mx.float32, mx.bfloat16],
            )
            y_lin, S_lin = gdn_step_dyn_ab_kernel(
                inputs=[x_lin, ab_p[p_mx], A_exp_neg, dt_bias, S_in, _u32(p_len)],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV), threadgroup=(32, 8, 1),
                output_shapes=[(p_len, HV * DV), (HV, DV, DK)], output_dtypes=[mx.float32, mx.float32],
            )
            (S_rb,) = gdn_rollback_path_ab_kernel(
                inputs=[x_tree, ab_p, A_exp_neg, dt_bias, S_in, mx.array(path, dtype=mx.uint32), _u32(p_len)],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV), threadgroup=(32, 8, 1),
                output_shapes=[(HV, DV, DK)], output_dtypes=[mx.float32],
            )
            mx.eval(x_lin, y_lin, S_lin, S_rb)
            assert np.array_equal(x_tree_np[node], np.asarray(x_lin[-1], dtype=np.float32))
            assert np.array_equal(y_tree_np[node], np.asarray(y_lin[-1], dtype=np.float32))
            assert np.array_equal(np.asarray(S_rb, dtype=np.float32), np.asarray(S_lin, dtype=np.float32))


def test_qwen4_full_model_tree_verify_dense_and_sparse_parity(
    synthetic_phase4_dirs: tuple[Path, Path],
) -> None:
    """Full Qwen4MLXModel tree forward + commit_tree_verify matches sequential forward on EVERY branch (dense & sparse)."""
    target_dir, _ = synthetic_phase4_dirs
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    try:
        tree = build_dfs_tree(10, [[11, 12, 13], [21, 22], [31]])
        tree_np = np.array([list(tree.tokens)], dtype=np.int64)
        tree_mx = mx.array(tree_np, dtype=mx.int32)

        # Test BOTH dense (prefix=14 < budget) AND sparse (prefix=budget + 11, crossing gs=4 boundaries!).
        budget = model.config.indexer_budget
        for prefix_len in (14, budget + 11):
            rng = np.random.default_rng(77 + prefix_len)
            prefix = rng.integers(1, model.config.vocab_size - 1, size=prefix_len, dtype=np.int64).tolist()
            base_cache = model.make_cache(max_seq=prefix_len + 32)
            model.prefill(prefix, base_cache, output_head=False)
            base_snap = base_cache.snapshot_cpu()

            # Run single tree forward pass from prefix boundary
            c_tree = model.make_cache(max_seq=prefix_len + 32)
            c_tree.restore_from_snapshot(base_snap)
            lg_tree, h_tree = model(
                tree_mx, cache=c_tree, return_hidden=True, ids_np=tree_np,
                record_hist=True, return_wide_hidden=True, spec_tree=tree,
            )
            mx.eval(lg_tree, h_tree)
            lg_tree_np = np.asarray(lg_tree[0], dtype=np.float32)

            # Verify EVERY branch leaf's logits AND post-commit next-token logits match sequential execution!
            for leaf in (3, 5, 6):  # primary branch [0,1,2,3], hedge branch [0,4,5], sibling [0,6]
                path = tree.path_to(leaf)
                seq_toks = [tree.tokens[u] for u in path]
                c_seq = model.make_cache(max_seq=prefix_len + 32)
                c_seq.restore_from_snapshot(base_snap)
                seq_np = np.array([seq_toks], dtype=np.int64)
                lg_seq = model(mx.array(seq_np, dtype=mx.int32), cache=c_seq, ids_np=seq_np)
                mx.eval(lg_seq)
                lg_seq_np = np.asarray(lg_seq[0], dtype=np.float32)
                for step_i, node_u in enumerate(path):
                    max_diff = float(np.max(np.abs(lg_tree_np[node_u] - lg_seq_np[step_i])))
                    assert max_diff < 2e-2, f"prefix={prefix_len} path={path} step={step_i} max_diff={max_diff}"

                # Now commit `path` on a fresh tree cache and verify the FOLLOWING token matches sequential!
                c_com = model.make_cache(max_seq=prefix_len + 32)
                c_com.restore_from_snapshot(base_snap)
                lg_t2, _ = model(
                    tree_mx, cache=c_com, return_hidden=True, ids_np=tree_np,
                    record_hist=True, return_wide_hidden=True, spec_tree=tree,
                )
                mx.eval(lg_t2)
                c_com.commit_tree_verify(
                    path, prefix_len, layers=model.layers, cos_table=model.cos_table, sin_table=model.sin_table,
                )
                nxt_np = np.array([[42]], dtype=np.int64)
                nxt_mx = mx.array(nxt_np, dtype=mx.int32)
                lg_after_tree = model(nxt_mx, cache=c_com, ids_np=nxt_np)
                lg_after_seq = model(nxt_mx, cache=c_seq, ids_np=nxt_np)
                mx.eval(lg_after_tree, lg_after_seq)
                post_diff = float(np.max(np.abs(
                    np.asarray(lg_after_tree, dtype=np.float32) - np.asarray(lg_after_seq, dtype=np.float32)
                )))
                assert post_diff < 2e-2, f"Post-commit mismatch prefix={prefix_len} path={path} diff={post_diff}"
    finally:
        model.close()


def test_stream_qwen4_dinkelbach_graft_and_tree_e2e(
    synthetic_phase4_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Dinkelbach stopping, Mid-Tree SA-IS grafting, and Tree Verification preserve exact greedy output & cache alignment."""
    from runtime_mlx.common.prompt_lookup import PromptLookup

    target_dir, mtp_dir = synthetic_phase4_dirs
    monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", "1")
    model = Qwen4MLXModel(target_dir, kv_mode="q8_0")
    try:
        drafter = load_qwen4_drafter_mlx(mtp_dir, model)
        prompt = list(range(3, 35))
        plain = [t for blk in stream_qwen4(model, prompt, max_tokens=28, temp=0.0, eos_ids={-1}) for t in blk]

        # 1. Default Dinkelbach + Mid-Tree SA-IS Grafting (forced graft trigger on step 0)
        with monkeypatch.context() as mp:
            mp.setenv("LAMQ_QWEN4_DINKELBACH", "1")
            mp.setenv("LAMQ_QWEN4_TREE_VERIFY", "0")
            mp.setattr(PromptLookup, "propose", lambda self_lk, limit: [])
            mp.setattr(PromptLookup, "propose_multi", lambda self_lk, limit, **kw: [])
            mp.setattr(PromptLookup, "propose_short", lambda self_lk, limit: [])
            graft_fired = [0]

            def fake_graft(self_lk, extra_tok, limit, **kw):
                graft_fired[0] += 1
                return 6, 10, [int(extra_tok) % 50 + 1, 7]

            mp.setattr(PromptLookup, "propose_graft", fake_graft)
            st_g: dict[str, Any] = {}
            out_g = [
                t for blk in stream_qwen4(model, prompt, max_tokens=28, temp=0.0, eos_ids={-1}, drafter=drafter, stats_out=st_g)
                for t in blk
            ]
        assert out_g == plain

        # 2. Resident Tree Verification (`LAMQ_QWEN4_TREE_VERIFY=1`, low tau_sib to guarantee forks fire!)
        pc = Qwen4PromptCache(max_entries=1, min_tokens=8)
        with monkeypatch.context() as mp:
            mp.setenv("LAMQ_QWEN4_DINKELBACH", "1")
            mp.setenv("LAMQ_QWEN4_TREE_VERIFY", "1")
            mp.setenv("LAMQ_QWEN4_TAU_SIB", "0.0")
            st_t: dict[str, Any] = {}
            out_t = [
                t for blk in stream_qwen4(
                    model, prompt, max_tokens=28, temp=0.0, eos_ids={-1}, drafter=drafter, prompt_cache=pc, stats_out=st_t,
                )
                for t in blk
            ]
        assert out_t == plain
        assert st_t["tree_checks"] >= 1
        assert pc._hot is not None
        assert pc._hot["d_kv"].seen == pc._hot["cache"].seen_tokens - 1
    finally:
        model.close()


def test_verify_tree_sampled_sparse_mixed_det_nodes_exact_marginal() -> None:
    """Prove `verify_tree_sampled_sparse(..., det_nodes=...)` yields exact `P(X = x) == p(x)`."""
    rng = np.random.default_rng(20261228)
    vocab = np.arange(6, dtype=np.uint32)
    # Deliberately mismatched draft q_0 vs target p_0 with out-of-support token 5 and strong lookup token 2.
    q0 = np.array([0.45, 0.25, 0.18, 0.08, 0.04, 0.00], dtype=np.float32)
    p0 = np.array([0.12, 0.08, 0.55, 0.15, 0.05, 0.05], dtype=np.float32)
    q0_ids = vocab[:5].copy()
    q0_prs = q0[:5].copy()

    # Conditional next-token distributions p_1(. | x) and q_1(. | d_0)
    p1_table = np.array(
        [
            [0.10, 0.40, 0.20, 0.15, 0.10, 0.05],
            [0.30, 0.10, 0.10, 0.25, 0.15, 0.10],
            [0.05, 0.05, 0.10, 0.60, 0.15, 0.05],  # lookup root x=2 heavily favors lookup child y=3!
            [0.20, 0.20, 0.20, 0.10, 0.20, 0.10],
            [0.15, 0.15, 0.30, 0.10, 0.10, 0.20],
            [0.25, 0.25, 0.10, 0.10, 0.15, 0.15],
        ],
        dtype=np.float32,
    )
    q1_table = np.array(
        [
            [0.25, 0.25, 0.25, 0.15, 0.10, 0.00],
            [0.20, 0.30, 0.10, 0.20, 0.20, 0.00],
            [0.15, 0.15, 0.30, 0.25, 0.15, 0.00],
            [0.10, 0.30, 0.20, 0.20, 0.20, 0.00],
            [0.20, 0.20, 0.20, 0.20, 0.20, 0.00],
        ],
        dtype=np.float32,
    )
    p2_lu = np.array([0.05, 0.05, 0.05, 0.10, 0.70, 0.05], dtype=np.float32)

    lu_branch = [2, 3, 4]
    n_trials = 60_000
    x0_counts = np.zeros(6, dtype=np.int64)
    x1_given_lu2 = np.zeros(6, dtype=np.int64)
    lu_wins = 0
    draw_u = rng.random

    for _ in range(n_trials):
        d0 = int(rng.choice(5, p=q0_prs))
        q1_prs = q1_table[d0, :5]
        d1 = int(rng.choice(5, p=q1_prs))
        if d0 != lu_branch[0]:
            tree = build_dfs_tree(99, [[d0, d1], lu_branch])
            node_pfx: list[tuple[int, ...]] = [()] * tree.size
            for u in range(1, tree.size):
                node_pfx[u] = node_pfx[tree.parents[u]] + (int(tree.tokens[u]),)
            det_nodes = {u for u in range(1, tree.size) if node_pfx[u][0] == lu_branch[0]}
            tok_to_c0 = {int(tree.tokens[c]): int(c) for c in tree.children[0]}
            c_mtp = tok_to_c0[d0]
            c_lu = tok_to_c0[lu_branch[0]]
            ch_order = {0: [c_mtp, c_lu]}
            q_by_node = {0: (q0_ids, q0_prs), c_mtp: (q0_ids, q1_prs)}
            for u in range(1, tree.size):
                if tree.children[u]:
                    ch_order[u] = [int(c) for c in tree.children[u]]
        else:
            tree = build_dfs_tree(99, [[d0, d1]])
            det_nodes = None
            c_mtp = int(tree.children[0][0])
            c_lu = -1
            ch_order = {0: [c_mtp], c_mtp: [int(tree.children[c_mtp][0])]}
            q_by_node = {0: (q0_ids, q0_prs), c_mtp: (q0_ids, q1_prs)}

        p_ids_all = np.broadcast_to(vocab[None, :], (tree.size, 6)).copy()
        p_probs_all = np.zeros((tree.size, 6), dtype=np.float32)
        p_probs_all[0] = p0
        for u in range(1, tree.size):
            par = tree.parents[u]
            if par == 0:
                p_probs_all[u] = p1_table[int(tree.tokens[u])]
            elif det_nodes is not None and u in det_nodes and int(tree.tokens[u]) == 3:
                p_probs_all[u] = p2_lu
            else:
                p_probs_all[u] = p0
        p_cnts = [6] * tree.size
        sample_toks = [0] * tree.size

        prod, path = verify_tree_sampled_sparse(
            tree, p_ids_all, p_probs_all, p_cnts, q_by_node, ch_order, sample_toks, draw_u,
            det_nodes=det_nodes,
        )
        x0_counts[prod[0]] += 1
        if len(path) >= 2 and path[1] == c_lu:
            lu_wins += 1
        if prod[0] == 2 and len(prod) >= 2:
            x1_given_lu2[prod[1]] += 1

    emp_p0 = x0_counts / float(n_trials)
    assert lu_wins > 8_000, f"Expected heavy deterministic lookup wins, got {lu_wins}"
    assert float(np.max(np.abs(emp_p0 - p0))) < 0.008, f"Root marginal mismatch: emp={emp_p0} vs p0={p0}"

    emp_p1_lu2 = x1_given_lu2 / float(x1_given_lu2.sum())
    assert float(np.max(np.abs(emp_p1_lu2 - p1_table[2]))) < 0.012, (
        f"Conditional lookup-branch marginal mismatch: emp={emp_p1_lu2} vs {p1_table[2]}"
    )

    # Edge case: singleton stochastic q_0 = {0: 1.0} empties q_rem before deterministic child c_lu = 2 is tested!
    tree_sg = build_dfs_tree(99, [[0], [2]])
    tok_to_c_sg = {int(tree_sg.tokens[c]): int(c) for c in tree_sg.children[0]}
    c0_sg, c2_sg = tok_to_c_sg[0], tok_to_c_sg[2]
    p_sg_root = np.array([0.20, 0.00, 0.60, 0.00, 0.00, 0.20], dtype=np.float32)
    p_ids_sg = np.broadcast_to(vocab[None, :], (tree_sg.size, 6)).copy()
    p_prs_sg = np.broadcast_to(p_sg_root[None, :], (tree_sg.size, 6)).copy()
    q_sg = {0: (np.array([0], dtype=np.uint32), np.array([1.0], dtype=np.float32))}
    ch_sg = {0: [c0_sg, c2_sg]}
    det_sg = {c2_sg}
    sg_counts = np.zeros(6, dtype=np.int64)
    sg_lu_wins = 0
    for _ in range(25_000):
        prod, path = verify_tree_sampled_sparse(
            tree_sg, p_ids_sg, p_prs_sg, [6] * tree_sg.size, q_sg, ch_sg, [0] * tree_sg.size, draw_u,
            det_nodes=det_sg,
        )
        sg_counts[prod[0]] += 1
        if len(path) >= 2 and path[1] == c2_sg:
            sg_lu_wins += 1
    emp_sg = sg_counts / 25_000.0
    assert sg_lu_wins > 13_000
    assert float(np.max(np.abs(emp_sg - p_sg_root))) < 0.01


def test_sampled_graft_native_q_and_zero_fallback_1cb_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sampled graft `native_q`, exact Leviathan distribution, and 1-CB zero-fallback lookup/hedge paths."""
    q0_ids = np.array([11, 22, 33], dtype=np.uint32)
    q0_prs = np.array([0.75, 0.15, 0.10], dtype=np.float32)
    grafted = [11, 44, 55, 66]
    q_sel, q_cnt, q_stride, q_ids_2d, q_prs_2d = _build_sampled_graft_native_q(0.75, (3, q0_ids, q0_prs), grafted)

    assert q_sel.dtype == np.float32 and q_sel.tolist() == pytest.approx([0.75, 1.0, 1.0, 1.0])
    assert q_cnt.dtype == np.uint32 and q_cnt.tolist() == [3, 1, 1, 1]
    assert q_stride == 3
    assert np.array_equal(q_ids_2d[0], q0_ids)
    assert np.allclose(q_prs_2d[0], q0_prs)
    for j_g in range(1, len(grafted)):
        assert int(q_ids_2d[j_g, 0]) == grafted[j_g]
        assert float(q_prs_2d[j_g, 0]) == 1.0
        assert np.all(q_prs_2d[j_g, 1:] == 0.0)

    # Prove exact Leviathan marginal distribution for sampled graft (step 0 sparse q_0 + step 1..m singleton 1.0).
    rng = np.random.default_rng(4242)
    p0_ids = np.array([11, 22, 33, 44], dtype=np.int32)
    p0_prs = np.array([0.65, 0.20, 0.05, 0.10], dtype=np.float32)
    p1_ids = np.array([44, 55, 66, 77], dtype=np.int32)
    p1_prs = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float32)
    x0_hits: dict[int, int] = {int(t): 0 for t in p0_ids}
    x1_hits: dict[int, int] = {int(t): 0 for t in p1_ids}
    n_mc = 4_000
    for trial in range(n_mc):
        d0_idx = int(rng.choice(3, p=q0_prs))
        d0 = int(q0_ids[d0_idx])
        p0_sel = float(q0_prs[d0_idx])
        g_seq = [d0, 44]
        _, _, _, gi, gp = _build_sampled_graft_native_q(p0_sel, (3, q0_ids, q0_prs), g_seq)
        acc, n_m = verify_sampled_sparse(
            mx.array(g_seq, dtype=mx.int32),
            mx.array(gi.astype(np.int32)),
            mx.array(gp),
            mx.array(np.stack([p0_ids, p1_ids, p1_ids], axis=0)),
            mx.array(np.stack([p0_prs, p1_prs, p1_prs], axis=0)),
            key=mx.random.key(trial + 100),
        )
        x0_hits[acc[0]] += 1
        if n_m >= 1 and d0 == 11:
            x1_hits[acc[1]] += 1
    emp0 = np.array([x0_hits[int(t)] / float(n_mc) for t in p0_ids])
    assert float(np.max(np.abs(emp0 - p0_prs))) < 0.025
    tot1 = float(sum(x1_hits.values()))
    assert tot1 > 2_000
    emp1 = np.array([x1_hits[int(t)] / tot1 for t in p1_ids])
    assert float(np.max(np.abs(emp1 - p1_prs))) < 0.03

    # Stub native MTP engine verifying ZERO fallback to mtp_step_fast + sampled hedge tree + sampled graft!
    class _StubLMHead:
        can_draft_vocab = True
        draft_vocab_ids_np = np.arange(100, dtype=np.int32)

    class _StubEmbed:
        _gpu_dense = object()

    class _StubModel:
        lm_head = _StubLMHead()
        embed = _StubEmbed()
        is_split = False

    class _StubDKV:
        seen_tokens = 10
        rope_delta = 0

        def mark_anchor(self) -> None:
            pass

    class _StubNatEng:
        _has_cert4p1 = True
        has_gpu_embed = True

        def __init__(self, step_outputs: list[tuple[int, float, np.ndarray, np.ndarray]]):
            self._steps = list(step_outputs)
            self.sample_calls = 0
            self.fast_calls = 0

        def mtp_step_sample(self, *args, **kwargs):
            tok, pr, ids, prs = self._steps[min(self.sample_calls, len(self._steps) - 1)]
            self.sample_calls += 1
            return tok, pr, int(ids.size), ids, prs

        def mtp_step_fast(self, *args, **kwargs):
            self.fast_calls += 1
            raise AssertionError("Should never fall back to slow 2-CB mtp_step_fast during 1-CB sampled lookup!")

    class _StubLookup:
        def __init__(self, span: list[int], match_len: int = 8):
            self._span = span
            self._match_len = match_len

        def propose_graft(self, tok0_int: int, limit: int, min_len: int = 5):
            if self._match_len < min_len:
                return 0, 0, []
            return self._match_len, 42, self._span[:limit]

    monkeypatch.setenv("LAMQ_QWEN4_SAMPLED_TREE", "1")
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN", "0")
    model_s = _StubModel()

    # Case 1: Zero-fallback 1-CB direct lookup accept (pr >= 0.65)
    eng_dir = _StubNatEng([(11, 0.80, np.array([11, 22], dtype=np.uint32), np.array([0.80, 0.20], dtype=np.float32))])
    d_ids, _, _, _, _, meta_dir = _draft_block_native_mtp(
        model_s, None, eng_dir, _StubDKV(), 5, None, 0, 3,
        remaining=16, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=None,
        short_cand=None, short_gate_prob=0.25,
        lookup_cands=[(8, 77, [11, 12, 13, 14, 15, 16], 0.15)],
        lookup_obj=None, graft_limit=0, eos_ids={99}, allow_tree=True,
    )
    assert eng_dir.sample_calls == 1 and eng_dir.fast_calls == 0
    assert meta_dir["short_accepted"] is True
    assert meta_dir["native_q"] is None
    assert d_ids == [11, 12, 13, 14, 15, 16]

    # Case 2: Zero-fallback 1-CB 2-branch mixed-root sampled hedge tree (mlen >= 6, span[0] != d0, 0.15 <= pr < 0.65)
    eng_hdg = _StubNatEng([
        (11, 0.55, np.array([11, 22, 33], dtype=np.uint32), np.array([0.55, 0.25, 0.20], dtype=np.float32)),
        (12, 0.85, np.array([12, 13], dtype=np.uint32), np.array([0.85, 0.15], dtype=np.float32)),
        (13, 0.90, np.array([13, 14], dtype=np.uint32), np.array([0.90, 0.10], dtype=np.float32)),
    ])
    _, _, _, _, _, meta_hdg = _draft_block_native_mtp(
        model_s, None, eng_hdg, _StubDKV(), 5, None, 0, 3,
        remaining=16, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=None,
        short_cand=None, short_gate_prob=0.25,
        lookup_cands=[(8, 88, [22, 23, 24, 25, 26, 27], 0.15)],
        lookup_obj=None, graft_limit=0, eos_ids={99}, allow_tree=True,
    )
    assert eng_hdg.fast_calls == 0
    tree_h = meta_hdg["spec_tree"]
    assert tree_h is not None and meta_hdg["tree_kind"] == "hedge"
    assert tree_h.size == 1 + 3 + 6 and tree_h.max_stack <= 4
    ch0 = meta_hdg["tree_child_order"][0]
    assert len(ch0) == 2
    assert int(tree_h.tokens[ch0[0]]) == 11  # stochastic MTP branch FIRST!
    assert int(tree_h.tokens[ch0[1]]) == 22  # deterministic lookup branch SECOND!
    det_h = meta_hdg["tree_det_nodes"]
    assert det_h is not None and ch0[0] not in det_h and ch0[1] in det_h and len(det_h) == 6

    # Case 3: Tightened sampled graft (`min_len >= 7`, `p0 >= 0.80`, span up to 5-6) constructs valid native_q.
    eng_gr = _StubNatEng([(11, 0.82, np.array([11, 22], dtype=np.uint32), np.array([0.82, 0.18], dtype=np.float32))])
    g_ids, _, _, _, _, meta_gr = _draft_block_native_mtp(
        model_s, None, eng_gr, _StubDKV(), 5, None, 0, 3,
        remaining=16, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=None,
        short_cand=None, short_gate_prob=0.25,
        lookup_cands=None, lookup_obj=_StubLookup([44, 55, 66, 77, 88, 89], match_len=8),
        graft_limit=3, eos_ids={99}, allow_tree=True,
    )
    assert meta_gr["graft_accepted"] is True
    assert g_ids == [11, 44, 55, 66, 77, 88]
    assert meta_gr["native_q"] is not None
    nq_sel, nq_cnt, nq_stride, nq_ids, nq_prs = meta_gr["native_q"]
    assert nq_sel.tolist() == pytest.approx([0.82, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert nq_cnt.tolist() == [2, 1, 1, 1, 1, 1]
    assert nq_stride == 2
    assert nq_ids[0].tolist() == [11, 22]
    assert nq_ids[1:, 0].tolist() == [44, 55, 66, 77, 88]
    assert np.all(nq_prs[1:, 0] == 1.0)

    # The first MTP sample determines the graft. A future suffix cannot change q_1.
    class _StubChainEng:
        _has_cert4p1 = True
        has_gpu_embed = True
        has_mtp_chain_gate = True

        def __init__(self, out_len: int):
            self.out_len = out_len
            self.last_gate_cfg = None
            self.last_prompt_cands = None

        def set_mtp_prompt_tail_cands(self, cands, *, version: int = 0, owner_id: int = 0) -> None:
            self.last_prompt_cands = (None if cands is None else cands.copy(), version, owner_id)

        def mtp_chain_sample(self, *args, gate_cfg=None, **kwargs):
            self.last_gate_cfg = gate_cfg
            toks = [11 + i for i in range(self.out_len)]
            prs = [0.85] * self.out_len
            qcs = [2] * self.out_len
            qids = [np.array([t, t + 50], dtype=np.uint32) for t in toks]
            qprs = [np.array([0.85, 0.15], dtype=np.float32) for _ in toks]
            return toks, prs, qcs, qids, qprs

    monkeypatch.delenv("LAMQ_QWEN4_SAMPLED_TREE", raising=False)
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN", "1")
    dink = DinkelbachStoppingPolicy(base_steps=3, max_steps=11, sampling_mode=True)

    # The same graft is eligible whether the chain computed two or eight rows.
    eng_long = _StubChainEng(out_len=8)
    ids_long, _, _, _, _, meta_long = _draft_block_native_mtp(
        model_s, None, eng_long, _StubDKV(), 5, None, 0, 3,
        remaining=16, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=dink,
        short_cand=None, short_gate_prob=0.25,
        lookup_cands=None, lookup_obj=_StubLookup([44, 55, 66, 77, 88], match_len=8),
        graft_limit=3, eos_ids={99}, allow_tree=True,
    )
    assert eng_long.last_gate_cfg is not None and eng_long.last_gate_cfg["enabled"] is True
    assert meta_long["graft_accepted"] is True
    assert ids_long == [11, 44, 55, 66, 77, 88]
    assert meta_long["native_q"][1].tolist() == [2, 1, 1, 1, 1, 1]

    # Short 2-token early-exit MTP chain gets extended by 7-token (`g_len=10`) verbatim graft!
    eng_short = _StubChainEng(out_len=2)
    ids_short, _, _, _, _, meta_short = _draft_block_native_mtp(
        model_s, None, eng_short, _StubDKV(), 5, None, 0, 3,
        remaining=16, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=dink,
        short_cand=None, short_gate_prob=0.25,
        lookup_cands=None, lookup_obj=_StubLookup([44, 55, 66, 77, 88, 89], match_len=10),
        graft_limit=3, eos_ids={99}, allow_tree=True,
    )
    assert meta_short["graft_accepted"] is True
    assert ids_short == [11, 44, 55, 66, 77, 88, 89]
    assert meta_short["native_q"] is not None
    assert meta_short["native_q"][0].tolist() == pytest.approx([0.85, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    # Verify `_PromptTailCandTracker` O(1) incremental tracking and `_build_mtp_chain_gate_cfg` (pure CPU).
    class _StubTail:
        def __init__(self) -> None:
            # Vocab 0..9 in prefix, 10..13 in b7 (mat 0), 14..19 in b8..b9 (mat 1..2)
            self._map = {10: (0, 0), 11: (1, 0), 14: (4, 1), 15: (5, 1), 18: (8, 2)}

        def lookup_tail_entry(self, tok_id: int, *, min_mat: int = 0):
            hit = self._map.get(int(tok_id))
            return hit if (hit is not None and hit[1] >= min_mat) else None

        def build_prompt_tail_cands(self, token_ids, *, min_mat: int = 1, max_cands: int = 2048):
            hits = sorted({(self._map[t][0], self._map[t][1], t) for t in token_ids if t in self._map and self._map[t][1] >= min_mat})
            cands = np.array([[r, 1 | (m << 16)] for r, m, _ in hits[:max_cands]], dtype=np.uint32).reshape(-1, 2)
            return cands, {t for _, _, t in hits[:max_cands]}

    tracker = _PromptTailCandTracker(_StubTail(), [1, 10, 18, 14, 14], min_mat=1, max_cands=8)
    assert tracker.version == 1
    assert tracker.active_view().tolist() == [[4, 1 | (1 << 16)], [8, 1 | (2 << 16)]]
    tracker.push([14, 10, 2])  # already seen or mat < 1 -> no version bump!
    assert tracker.version == 1
    tracker.push([15])  # brand-new mat-1 token -> appended & version bumped!
    assert tracker.version == 2
    assert tracker.active_view().tolist() == [[4, 1 | (1 << 16)], [8, 1 | (2 << 16)], [5, 1 | (1 << 16)]]
    gcfg = _build_mtp_chain_gate_cfg(dink, {248044, 248046}, 11)
    assert gcfg is not None and gcfg["eos_ids"] == [248044, 248046] and gcfg["use_cal_samp"] is True


def test_widened_sampled_wor_tree_n12_and_n16_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify widened `STREE_MAX_N` defaults to 12, scales to 16, and stays <= 8 when `model.is_split`."""

    class _StubLMHead:
        can_draft_vocab = True
        draft_vocab_ids_np = np.arange(200, dtype=np.int32)

    class _StubEmbed:
        _gpu_dense = object()

    class _StubModel:
        def __init__(self, *, is_split: bool):
            self.lm_head = _StubLMHead()
            self.embed = _StubEmbed()
            self.is_split = is_split

    class _StubDKV:
        seen_tokens = 10
        rope_delta = 0

        def mark_anchor(self) -> None:
            pass

        def restore_to_anchor(self) -> None:
            pass

    class _StubTreeEng:
        _has_cert4p1 = True
        has_gpu_embed = True

        def __init__(self) -> None:
            self._io_wide_u16 = np.zeros((16, 8192), dtype=np.uint16)
            self._next_tok = 30
            self.max_tree_total = 0

        def mtp_step_sample(self, *args, **kwargs):
            # Uncertain step 0 (`p1=0.45`, `rem=0.55`, `other=0.35`) triggers WOR fork immediately.
            ids = np.array([10, 11, 12], dtype=np.uint32)
            prs = np.array([0.45, 0.35, 0.20], dtype=np.float32)
            return 10, 0.45, 3, ids, prs

        def mtp_step_tree_batch_sample(self, tok_ids, h_wide_u16, kv_cache, *, tree_n_prev, **kwargs):
            B = len(tok_ids)
            self.max_tree_total = max(self.max_tree_total, int(tree_n_prev) + B)
            out_toks: list[int] = []
            out_prs: list[float] = []
            out_qcs: list[int] = []
            out_qids = np.zeros((B, 64), dtype=np.uint32)
            out_qprs = np.zeros((B, 64), dtype=np.float32)
            for bi in range(B):
                t0 = self._next_tok
                self._next_tok += 2
                out_toks.append(t0)
                out_prs.append(0.88)
                out_qcs.append(2)
                out_qids[bi, :2] = [t0, t0 + 1]
                out_qprs[bi, :2] = [0.88, 0.12]
            return out_toks, out_prs, out_qcs, out_qids, out_qprs, np.zeros((B, 8192), dtype=np.uint16)

    monkeypatch.setenv("LAMQ_QWEN4_SAMPLED_TREE", "1")
    monkeypatch.setenv("LAMQ_QWEN4_MTP_CHAIN", "0")
    monkeypatch.setenv("LAMQ_QWEN4_STREE_TAU_SCALE", "0.0")

    # 1. Default `STREE_MAX_N` = 12 produces > 8 nodes cleanly (up to 12).
    monkeypatch.delenv("LAMQ_QWEN4_STREE_MAX_N", raising=False)
    monkeypatch.delenv("LAMQ_QWEN4_STREE_MAX_CBS", raising=False)
    eng12 = _StubTreeEng()
    _, _, _, _, _, meta12 = _draft_block_native_mtp(
        _StubModel(is_split=False), None, eng12, _StubDKV(), 5, None, 0, 4,
        remaining=20, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=None,
        short_cand=None, short_gate_prob=0.25, lookup_cands=None,
        lookup_obj=None, graft_limit=0, eos_ids={199}, allow_tree=True,
    )
    assert meta12["spec_tree"] is not None and meta12["tree_kind"] == "sampled_fork"
    assert 9 <= meta12["spec_tree"].size <= 12

    # 2. Explicit `LAMQ_QWEN4_STREE_MAX_N=16` scales cleanly up to 16 nodes (> 8 KV slots written!).
    monkeypatch.setenv("LAMQ_QWEN4_STREE_MAX_N", "16")
    eng16 = _StubTreeEng()
    _, _, _, _, _, meta16 = _draft_block_native_mtp(
        _StubModel(is_split=False), None, eng16, _StubDKV(), 5, None, 0, 4,
        remaining=20, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=None,
        short_cand=None, short_gate_prob=0.25, lookup_cands=None,
        lookup_obj=None, graft_limit=0, eos_ids={199}, allow_tree=True,
    )
    assert meta16["spec_tree"] is not None
    assert 13 <= meta16["spec_tree"].size <= 16
    assert eng16.max_tree_total > 8

    # 3. `model.is_split = True` stays strictly capped at <= 8 nodes even when STREE_MAX_N=16.
    eng_sp = _StubTreeEng()
    _, _, _, _, _, meta_sp = _draft_block_native_mtp(
        _StubModel(is_split=True), None, eng_sp, _StubDKV(), 5, None, 0, 4,
        remaining=20, sampling=True, temp=0.8, top_p=0.95, top_k=20,
        u_buf=None, next_key=lambda: None, confidence_policy=None,
        short_cand=None, short_gate_prob=0.25, lookup_cands=None,
        lookup_obj=None, graft_limit=0, eos_ids={199}, allow_tree=True,
    )
    assert meta_sp["spec_tree"] is not None
    assert meta_sp["spec_tree"].size <= 8
    assert eng_sp.max_tree_total <= 8


def test_cert4p1_b7_split_exact_logit_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving `b7` (`lm5`) into `Cert4p1` tail preserves exact full and draft logits across all buckets."""
    if mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(7070)
    D = 2048
    bucket_specs = [
        ("fp16", 16),
        ("lm8", 16),
        ("lm8", 16),
        ("lm8", 16),
        ("lm8", 16),
        ("lm8", 16),
        ("lm6", 32),
        ("lm5", 64),
        ("lm5", 64),
        ("lm5", 64),
        ("lm5", 64),
        ("lm5", 64),
    ]
    V = sum(m for _, m in bucket_specs)
    perm = rng.permutation(V).astype(np.int32)
    luts = {
        "lm8": mx.array(np.linspace(-1.0, 1.0, 256, dtype=np.float32)),
        "lm6": mx.array(np.linspace(-1.0, 1.0, 64, dtype=np.float32)),
        "lm5": mx.array(np.linspace(-1.0, 1.0, 32, dtype=np.float32)),
    }
    fast_luts = build_fast_luts({})

    def _write_head(head_dir: Path, specs: list[tuple[str, int]]) -> None:
        head_dir.mkdir(parents=True, exist_ok=True)
        v_tot = sum(m for _, m in specs)
        p_arr = perm[:v_tot] if v_tot == V else rng.permutation(v_tot).astype(np.int32)
        meta_buckets = []
        tensors: dict[str, mx.array] = {}
        off = 0
        for kb, (fmt, m) in enumerate(specs):
            meta_buckets.append({"bucket": kb, "fmt": fmt, "rows": m})
            tensors[f"b{kb}.rows"] = mx.array(p_arr[off : off + m], dtype=mx.int32)
            off += m
            if fmt == "fp16":
                tensors[f"b{kb}.dense"] = mx.array(rng.standard_normal((m, D)).astype(np.float32) * 0.05, dtype=mx.float16)
            else:
                bits = int(fmt[2:])
                nbytes = (D * bits) // 8
                tensors[f"b{kb}.codes"] = mx.array(rng.integers(0, 256, size=(m, nbytes), dtype=np.uint8))
                tensors[f"b{kb}.scales"] = mx.array(rng.uniform(0.02, 0.08, size=(m,)).astype(np.float32), dtype=mx.float16)
                tensors[f"b{kb}.s_in"] = mx.array(rng.choice([-1.0, 1.0], size=(D,)).astype(np.float32))
        (head_dir / "head_meta.json").write_text(json.dumps({"shape": [v_tot, D], "buckets": meta_buckets}))
        mx.save_safetensors(str(head_dir / "head_packed.safetensors"), tensors)

    head_dir = tmp_path / "head_12b"
    _write_head(head_dir, bucket_specs)

    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "0")
        head_ref = PackedQwen4LMHeadMLX(head_dir, luts, fast_luts)
    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "1")
        mp.delenv("LAMQ_QWEN4_CERT4P1_START_BUCKET", raising=False)
        head_b7 = PackedQwen4LMHeadMLX(head_dir, luts, fast_luts)
    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "1")
        mp.setenv("LAMQ_QWEN4_CERT4P1_START_BUCKET", "8")
        head_b8 = PackedQwen4LMHeadMLX(head_dir, luts, fast_luts)

    assert head_ref._cert4p1 is None
    assert head_b7._cert4p1 is not None and head_b7._cert4p1_start_bucket == 7
    assert head_b7._cert4p1.n_mats == 5
    assert head_b7._cert4p1.prefix_rows == 128
    assert head_b7._cert4p1.total_rows == 320
    assert head_b8._cert4p1 is not None and head_b8._cert4p1_start_bucket == 8
    assert head_b8._cert4p1.n_mats == 4
    assert head_b8._cert4p1.prefix_rows == 192

    assert np.array_equal(head_b7.draft_vocab_ids_np, head_ref.draft_vocab_ids_np)
    assert np.array_equal(head_b8.draft_vocab_ids_np, head_ref.draft_vocab_ids_np)
    combined_vocab = np.concatenate([
        np.asarray(head_b7._cert4p1.top_to_vocab, dtype=np.int32),
        np.asarray(head_b7._cert4p1.tail_to_vocab, dtype=np.int32),
    ])
    assert np.array_equal(np.sort(combined_vocab), np.arange(V, dtype=np.int32))

    for T in (1, 4):
        x = mx.array(rng.standard_normal((1, T, D)).astype(np.float32), dtype=mx.bfloat16)
        y_ref = head_ref(x)
        y_b7 = head_b7(x)
        y_b8 = head_b8(x)
        d_ref, id_ref = head_ref.draft_logits(x)
        d_b7, id_b7 = head_b7.draft_logits(x)
        dw_ref, idw_ref = head_ref.draft_logits(x, wide=True)
        dw_b7, idw_b7 = head_b7.draft_logits(x, wide=True)
        mx.eval(y_ref, y_b7, y_b8, d_ref, d_b7, dw_ref, dw_b7, id_ref, id_b7, idw_ref, idw_b7)
        assert float(mx.max(mx.abs(y_b7 - y_ref)).item()) < 1e-2
        assert float(mx.max(mx.abs(y_b7 - y_b8)).item()) < 1e-2
        assert np.array_equal(np.asarray(id_b7), np.asarray(id_ref))
        assert float(mx.max(mx.abs(d_b7 - d_ref)).item()) < 1e-2
        assert np.array_equal(np.asarray(idw_b7), np.asarray(idw_ref))
        assert float(mx.max(mx.abs(dw_b7 - dw_ref)).item()) < 1e-2

    # Compatibility: if b7 is `lm6` (not `lm5`), Cert4p1 automatically starts at b8.
    b7_lm6_specs = list(bucket_specs)
    b7_lm6_specs[7] = ("lm6", 64)
    head_b7_lm6_dir = tmp_path / "head_12b_b7_lm6"
    _write_head(head_b7_lm6_dir, b7_lm6_specs)
    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "1")
        mp.delenv("LAMQ_QWEN4_CERT4P1_START_BUCKET", raising=False)
        head_b7_lm6 = PackedQwen4LMHeadMLX(head_b7_lm6_dir, luts, fast_luts)
    assert head_b7_lm6._cert4p1 is not None and head_b7_lm6._cert4p1_start_bucket == 8
    assert head_b7_lm6._cert4p1.n_mats == 4

    # Verify `pre_q6` shrinks cleanly when prefix >= 4096 rows and `b7` moves into Cert4p1 tail.
    preq6_specs = list(bucket_specs)
    preq6_specs[6] = ("lm6", 4096)
    head_pq6_dir = tmp_path / "head_12b_pq6"
    _write_head(head_pq6_dir, preq6_specs)
    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "1")
        mp.delenv("LAMQ_QWEN4_CERT4P1_START_BUCKET", raising=False)
        head_pq6_b7 = PackedQwen4LMHeadMLX(head_pq6_dir, luts, fast_luts)
    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "1")
        mp.setenv("LAMQ_QWEN4_CERT4P1_START_BUCKET", "8")
        head_pq6_b8 = PackedQwen4LMHeadMLX(head_pq6_dir, luts, fast_luts)
    assert head_pq6_b7._pre_q6 is not None and head_pq6_b8._pre_q6 is not None
    assert head_pq6_b7._pre_q6.m == 4192
    assert head_pq6_b8._pre_q6.m == 4192 + 64

    # Compatibility: synthetic 3-bucket head does NOT activate Cert4p1 by default.
    head3_dir = tmp_path / "head_3b"
    _write_head(head3_dir, [("fp16", 16), ("lm8", 32), ("lm5", 64)])
    with monkeypatch.context() as mp:
        mp.setenv("LAMQ_QWEN4_CERT4P1", "1")
        mp.delenv("LAMQ_QWEN4_CERT4P1_START_BUCKET", raising=False)
        head_3b = PackedQwen4LMHeadMLX(head3_dir, luts, fast_luts)
    assert head_3b._cert4p1 is None
