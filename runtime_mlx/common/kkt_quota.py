"""Lagrange KKT per-layer cache quota solver and Dirichlet fractional-knapsack L1/L2 partitioner."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def solve_kkt_quotas(
    total_budget: int,
    miss_mass: Sequence[float],
    cur_quotas: Sequence[float] | None = None,
    *,
    layer_caps: Sequence[int] | None = None,
    weights: Sequence[float] | None = None,
    min_ratio: float = 0.40,
    max_ratio: float = 2.20,
    floor_bytes: float = 256.0 * 1024.0,
) -> list[int]:
    """Solve the Lagrange KKT fixed point `C_l ~ sqrt(w_l * (m_l + eps) * C_prev)` subject to bounds.

    Returns exact integer byte budgets summing to `<= total_budget` while respecting optional
    per-layer cold-size caps `layer_caps` and `[min_ratio * mean, max_ratio * mean]` clamps.
    """
    n_layers = len(miss_mass)
    if n_layers == 0 or total_budget <= 0:
        return [0] * n_layers
    if n_layers == 1:
        cap0 = int(layer_caps[0]) if layer_caps is not None else int(total_budget)
        return [min(int(total_budget), max(0, cap0))]

    mean_q = float(total_budget) / float(n_layers)
    lo = float(min_ratio) * mean_q
    hi = float(max_ratio) * mean_q
    raw = [0.0] * n_layers
    sum_raw = 0.0
    for i in range(n_layers):
        c_prev = float(cur_quotas[i]) if (cur_quotas is not None and cur_quotas[i] > 1.0) else mean_q
        w_l = float(weights[i]) if (weights is not None and weights[i] > 0.0) else 1.0
        m_l = max(0.0, float(miss_mass[i])) + float(floor_bytes)
        val = math.sqrt(w_l * m_l * c_prev)
        raw[i] = val
        sum_raw += val
    if sum_raw <= 0.0:
        base = int(total_budget) // n_layers
        return [base] * n_layers

    # Iterative water-filling projection onto [lo, hi_i] with exact budget conservation.
    caps = [
        min(hi, float(layer_caps[i])) if layer_caps is not None else hi
        for i in range(n_layers)
    ]
    los = [min(lo, caps[i]) for i in range(n_layers)]
    quotas = [float(total_budget) * (r / sum_raw) for r in raw]
    for _ in range(6):
        clamped = [max(los[i], min(caps[i], quotas[i])) for i in range(n_layers)]
        diff = float(total_budget) - sum(clamped)
        if abs(diff) <= 1024.0:
            quotas = clamped
            break
        if diff > 0.0:
            free = [i for i in range(n_layers) if clamped[i] < caps[i] - 1.0]
        else:
            free = [i for i in range(n_layers) if clamped[i] > los[i] + 1.0]
        if not free:
            quotas = clamped
            break
        free_w = sum(raw[i] for i in free)
        if free_w <= 0.0:
            quotas = clamped
            break
        for i in free:
            clamped[i] += diff * (raw[i] / free_w)
        quotas = clamped

    out = [int(max(0.0, min(caps[i], q))) for i, q in enumerate(quotas)]
    # Ensure strict <= total_budget after integer truncation
    excess = sum(out) - int(total_budget)
    if excess > 0:
        order = sorted(range(n_layers), key=lambda i: out[i], reverse=True)
        for i in order:
            take = min(excess, out[i])
            out[i] -= take
            excess -= take
            if excess <= 0:
                break
    return out


def select_ubc_l2_experts(
    counts: np.ndarray,
    sizes: np.ndarray,
    l1_resident_mask: np.ndarray,
    cold_mask: np.ndarray,
    ubc_budget_bytes: int,
    *,
    latency_bytes: float = 16384.0,
) -> set[int]:
    """Select the disjoint Rank-2 expert set for Exclusive XNU UBC L2 (`0 MB phys_footprint`).

    Uses Empirical-Bayes Dirichlet fractional-knapsack priority
    `(count_e + 0.5) * (1 + latency_bytes / size_e)` over cold experts NOT already in L1.
    """
    if ubc_budget_bytes <= 0:
        return set()
    eligible = np.flatnonzero(cold_mask & (~l1_resident_mask))
    if eligible.size == 0:
        return set()
    c_el = counts[eligible].astype(np.float64, copy=False)
    s_el = np.maximum(sizes[eligible].astype(np.float64, copy=False), 1.0)
    prio = (c_el + 0.5) * (1.0 + float(latency_bytes) / s_el)
    order = np.argsort(-prio, kind="stable")
    selected: set[int] = set()
    used = 0
    for idx in order.tolist():
        e = int(eligible[idx])
        sz = int(sizes[e])
        if sz <= 0:
            continue
        if used + sz <= ubc_budget_bytes:
            selected.add(e)
            used += sz
    return selected


__all__ = [
    "select_ubc_l2_experts",
    "solve_kkt_quotas",
]
