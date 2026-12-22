"""Unit tests for Phase 5 Split-MoE Qwen4 primitives (C11 pread pool, KKT quotas, Dual-FD UBC L2, Lookahead)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from runtime_mlx.common.kkt_quota import select_ubc_l2_experts, solve_kkt_quotas
from runtime_mlx.common.lookahead import BilinearLookaheadPredictor
from runtime_mlx.common.pread_pool import CPreReadPool


def test_c11_pread_pool_p0_and_p1_bit_exact(tmp_path: Path) -> None:
    """C11 8-worker priority pread pool reads disjoint spans bit-exact for P0 batches and P1 lookahead."""
    data = np.arange(1 << 20, dtype=np.uint32).view(np.uint8)
    blob = tmp_path / "cold.bin"
    blob.write_bytes(data.tobytes())
    fd = os.open(str(blob), os.O_RDONLY)
    pool = CPreReadPool(num_workers=4)
    try:
        # P0 multi-item out-of-order batch (sorted by offset inside C11 pool)
        spans = [(300_000, 65536), (12_288, 32768), (900_000, 16384), (100_000, 4096)]
        bufs = [np.empty(nb, dtype=np.uint8) for _, nb in spans]
        pool.read_batch_p0([(fd, off, buf, nb) for (off, nb), buf in zip(spans, bufs)])
        for (off, nb), buf in zip(spans, bufs):
            assert np.array_equal(buf, data[off : off + nb])

        # P1 lookahead submit + wait + bit-exact verify
        p1_buf = np.empty(65536, dtype=np.uint8)
        jid = pool.submit_p1(fd, 500_000, p1_buf, 65536)
        assert jid >= 0
        pool.wait_job(jid)
        assert np.array_equal(p1_buf, data[500_000 : 500_000 + 65536])

        # Drain cleanly
        pool.drain()
    finally:
        pool.close()
        os.close(fd)


def test_kkt_quota_and_ubc_l2_selection() -> None:
    """KKT solver conserves total budget and shifts RAM to high-miss layers; UBC L2 stays disjoint from L1."""
    total = 4096 << 20
    # 40 layers with 5x miss skew
    miss_mass = [float((10 + i * 5) << 20) for i in range(40)]
    cur = [float(total // 40)] * 40
    caps = [240 << 20] * 40
    quotas = solve_kkt_quotas(total, miss_mass, cur, layer_caps=caps)
    assert len(quotas) == 40
    assert sum(quotas) <= total
    assert sum(quotas) >= int(total * 0.99)
    assert quotas[-1] > quotas[0] * 1.5
    assert all(0 < q <= c for q, c in zip(quotas, caps))

    # Exclusive Rank-2 UBC L2 must NEVER include L1-resident or non-cold experts
    n_e = 64
    cold = np.ones(n_e, dtype=bool)
    cold[:8] = False
    l1_res = np.zeros(n_e, dtype=bool)
    l1_res[8:24] = True
    counts = np.arange(n_e, dtype=np.float32) * 10.0
    sizes = np.full(n_e, 500_000, dtype=np.int64)
    ubc = select_ubc_l2_experts(counts, sizes, l1_res, cold, ubc_budget_bytes=5_000_000)
    assert len(ubc) == 10
    assert all(cold[e] and not l1_res[e] for e in ubc)
    # Highest-count cold non-L1 experts (54..63) should be chosen
    assert ubc == set(range(54, 64))


def test_bilinear_lookahead_predictor_online_flow() -> None:
    """Rank-32 BilinearLookaheadPredictor scores T=1 and T=4 unions and updates OCO-AdaGrad weights online."""
    rng = np.random.default_rng(7)
    rws = [rng.standard_normal((64, 128)).astype(np.float32) for _ in range(4)]
    pred = BilinearLookaheadPredictor([0, 1, 2, 3], rws, top_k=8, scan_k=16, rank=16)
    pred.observe_truth(0, np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32))

    # Construct strong top logits at layer 1 so Bellman-Overhang admits top absent experts
    logits = np.full((1, 64), -2.0, dtype=np.float32)
    logits[0, :8] = np.linspace(4.0, 2.5, 8)
    absent = np.ones(64, dtype=bool)
    absent[:4] = False  # 0..3 resident, 4..7 absent high-prob
    cands = pred.select_candidates(1, logits, lambda top: absent[top], active_la_count=0)
    assert len(cands) >= 1
    assert all(absent[e] for e in cands)

    # Multi-token T=4 union
    logits4 = np.repeat(logits, 4, axis=0)
    cands4 = pred.select_candidates(1, logits4, lambda top: absent[top], active_la_count=0)
    assert len(cands4) >= 1

    # Online OCO-AdaGrad update moves weights cleanly without NaN
    w_before = pred.w.copy()
    pred.observe_truth(1, np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32))
    assert np.all(np.isfinite(pred.w))
    assert not np.array_equal(pred.w, w_before)


def test_package_dag_isolation_after_phase5() -> None:
    """Importing runtime_mlx.qwen4 loads zero mistral5 or legacy modules."""
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, runtime_mlx.qwen4; "
            "bad = [m for m in sys.modules if 'mistral5' in m or '.legacy' in m]; "
            "assert not bad, f'DAG violation: {bad}'; print('OK')",
        ],
        text=True,
    )
    assert out.strip() == "OK"
