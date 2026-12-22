"""Unit and synthetic E2E tests for Phase 4 Qwen4 speculative decoding (Dinkelbach, grafting, tree verification)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.dense_stage import _u32
from runtime_mlx.common.metal_ops import (
    gdn_pre_dyn_kernel,
    gdn_pre_tree_kernel,
    gdn_rollback_path_ab_kernel,
    gdn_step_dyn_ab_kernel,
    gdn_step_tree_ab_kernel,
)
from runtime_mlx.common.speculative import build_dfs_tree
from runtime_mlx.qwen4 import Qwen4MLXModel, stream_qwen4
from runtime_mlx.qwen4.kernels import build_qwen4_tree_plan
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
