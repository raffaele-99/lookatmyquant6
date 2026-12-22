"""Model-agnostic Online Rank-32 Bilinear + OCO-AdaGrad + Bellman-Overhang lookahead predictor.

Purely online self-calibrating scheduler for speculative P1 `k=+1` cold-expert prefetching.
Strictly zero quality loss: affects only background speculative prefetch ordering and admission.
"""
from __future__ import annotations

import numpy as np


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


class BilinearLookaheadPredictor:
    """Rank-32 bilinear router-alignment + OCO-AdaGrad + Bellman-Overhang lookahead scheduler.

    Supports softmax MoE routers (e.g. Qwen4 256-expert top-8) and optional router biases.
    """

    def __init__(
        self,
        layer_ids: list[int],
        router_weights_f32: list[np.ndarray],
        *,
        top_k: int = 8,
        scan_k: int = 24,
        rank: int = 32,
        theta_t1: float = 0.36,
        theta_tm: float = 0.42,
        kappa_t1: float = 0.25,
        kappa_tm: float = 0.40,
        t_exp_ms: float = 0.45,
        max_sub_t1: int = 6,
        max_sub_tm: int = 8,
    ) -> None:
        self.layer_ids = list(layer_ids)
        self.layer_to_li = {lyr: li for li, lyr in enumerate(self.layer_ids)}
        self.n_layers = len(self.layer_ids)
        assert self.n_layers == len(router_weights_f32) and self.n_layers >= 1
        self.n_experts = int(router_weights_f32[0].shape[0])
        self.top_k = int(top_k)
        self.scan_k = min(int(scan_k), self.n_experts)

        self.wn_ratio = np.ones((self.n_layers, self.n_experts), dtype=np.float32)
        self.bilin_u: dict[int, np.ndarray] = {}
        self.bilin_v: dict[int, np.ndarray] = {}
        self.bilin_scale: dict[int, float] = {}

        prev_w: np.ndarray | None = None
        for li, w_np in enumerate(router_weights_f32):
            w_f = np.asarray(w_np, dtype=np.float32)
            norms = np.linalg.norm(w_f, axis=1).astype(np.float32)
            med = float(np.median(norms)) + 1e-6
            self.wn_ratio[li] = norms / med
            if prev_w is not None and rank > 0:
                gram = w_f @ prev_w.T  # (E, E)
                r_use = min(int(rank), gram.shape[0], gram.shape[1])
                u, s, vt = np.linalg.svd(gram, full_matrices=False)
                u_r = (u[:, :r_use] * s[:r_use]).astype(np.float16)
                v_r = vt[:r_use, :].astype(np.float16)
                self.bilin_u[li] = u_r.astype(np.float32)
                self.bilin_v[li] = v_r.astype(np.float32)
                self.bilin_scale[li] = float(np.std(self.bilin_u[li])) * 0.5 + 1e-4
                del gram, u, s, vt
            prev_w = w_f

        # 7-feature OCO-AdaGrad online posterior:
        # [1, d_mid/sd_top, margin_norm_z, log1p(rank)-2, bilin_z, rec_dec, log1p(freq)*0.5]
        self.w_init = np.array([-0.55, 1.35, 0.35, -1.15, 0.25, 0.22, 0.18], dtype=np.float64)
        self.w = self.w_init.copy()
        self.g2 = np.full(7, 4.0, dtype=np.float64)
        self.b_layer = np.zeros(self.n_layers, dtype=np.float64)
        self.g2_layer = np.full(self.n_layers, 4.0, dtype=np.float64)

        self.rec_dec = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.online_freq = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.last_ids: dict[int, np.ndarray] = {}
        self._pending_obs: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        self.theta_t1 = float(theta_t1)
        self.theta_tm = float(theta_tm)
        self.kappa_t1 = float(kappa_t1)
        self.kappa_tm = float(kappa_tm)
        self.t_exp_ms = float(t_exp_ms)
        self.max_sub_t1 = int(max_sub_t1)
        self.max_sub_tm = int(max_sub_tm)
        self._log1p_ranks = np.log1p(np.arange(self.scan_k, dtype=np.float32)) - 2.0

    def _compute_bilinear(self, li: int, cand_ids: np.ndarray) -> np.ndarray:
        u = self.bilin_u.get(li)
        v = self.bilin_v.get(li)
        if u is None or v is None or li <= 0:
            return np.zeros(cand_ids.size, dtype=np.float32)
        prev_ids = self.last_ids.get(li - 1)
        if prev_ids is None or prev_ids.size == 0:
            return np.zeros(cand_ids.size, dtype=np.float32)
        v_mean = v[:, prev_ids].mean(axis=1)
        b_c = u[cand_ids] @ v_mean
        sd = float(b_c.std()) + self.bilin_scale[li] if b_c.size > 2 else self.bilin_scale[li]
        return np.clip((b_c - float(b_c.mean())) / sd, -4.0, 4.0)

    def select_candidates(
        self,
        next_layer: int,
        logits_np: np.ndarray,
        absent_mask_fn,
        *,
        active_la_count: int = 0,
        slack_ms: float = 0.85,
    ) -> list[int]:
        """Score absent top-scan_k cold candidates and admit via Bellman-Overhang in descending p_e order."""
        li = self.layer_to_li.get(next_layer)
        if li is None:
            return []
        lg2 = np.asarray(logits_np, dtype=np.float32)
        if lg2.ndim == 1:
            lg2 = lg2[None, :]
        t_len = int(lg2.shape[0])
        scan_k = self.scan_k
        k_lo = min(self.top_k - 1, scan_k - 1)
        k_hi = min(self.top_k, scan_k - 1)

        wn_l = self.wn_ratio[li]
        rec_l = self.rec_dec[li]
        freq_l = self.online_freq[li]
        w_vec = self.w
        bl = float(self.b_layer[li])

        union_not: dict[int, float] = {}
        obs_cands: list[np.ndarray] = []
        obs_feats: list[np.ndarray] = []

        for tk in range(t_len):
            sp = lg2[tk]
            if scan_k < self.n_experts:
                top_idx = np.argpartition(-sp, scan_k - 1)[:scan_k]
                top_idx = top_idx[np.argsort(-sp[top_idx])]
            else:
                top_idx = np.argsort(-sp)
            top_i32 = top_idx.astype(np.int32, copy=False)
            cold_mask = absent_mask_fn(top_i32)
            if not np.any(cold_mask):
                continue
            ranks = np.flatnonzero(cold_mask)
            cands = top_i32[ranks]
            top_vals = sp[top_i32]
            mid = 0.5 * (float(top_vals[k_lo]) + float(top_vals[k_hi]))
            sd_top = float(top_vals.std()) + 1e-4

            d_mid = sp[cands] - mid
            margin_z = np.clip((d_mid / sd_top) / (wn_l[cands] + 1e-4), -6.0, 6.0)
            n_c = cands.size
            x_mat = np.empty((n_c, 7), dtype=np.float64)
            x_mat[:, 0] = 1.0
            x_mat[:, 1] = np.clip(d_mid / sd_top, -5.0, 5.0)
            x_mat[:, 2] = margin_z
            x_mat[:, 3] = self._log1p_ranks[ranks]
            x_mat[:, 4] = self._compute_bilinear(li, cands)
            x_mat[:, 5] = rec_l[cands]
            x_mat[:, 6] = np.log1p(freq_l[cands]) * 0.5

            probs = _sigmoid_np(x_mat @ w_vec + bl)
            obs_cands.append(cands)
            obs_feats.append(x_mat)
            for idx_c in range(n_c):
                e_id = int(cands[idx_c])
                union_not[e_id] = union_not.get(e_id, 1.0) * (1.0 - float(probs[idx_c]))

        if obs_cands:
            self._pending_obs[li] = (
                obs_cands[0] if len(obs_cands) == 1 else np.concatenate(obs_cands, axis=0),
                obs_feats[0] if len(obs_feats) == 1 else np.concatenate(obs_feats, axis=0),
            )
        if not union_not:
            return []

        items = sorted(((1.0 - q_not, e) for e, q_not in union_not.items()), reverse=True)
        is_multi = t_len > 1
        base_theta = self.theta_tm if is_multi else self.theta_t1
        kappa = self.kappa_tm if is_multi else self.kappa_t1
        max_sub = self.max_sub_tm if is_multi else self.max_sub_t1

        admitted: list[int] = []
        q_ms = float(active_la_count) * self.t_exp_ms
        for prob, e_id in items:
            if len(admitted) >= max_sub:
                break
            overhang = max(0.0, q_ms + self.t_exp_ms - slack_ms)
            theta_dyn = max(base_theta, min(0.92, (overhang + kappa * self.t_exp_ms) / max(self.t_exp_ms, 1e-4)))
            if prob < theta_dyn:
                break
            admitted.append(int(e_id))
            q_ms += self.t_exp_ms
        return admitted

    def observe_truth(self, layer_idx: int, routed_ids: np.ndarray) -> None:
        """Update temporal recency, frequency, and OCO-AdaGrad weights from observed routed IDs."""
        li = self.layer_to_li.get(layer_idx)
        if li is None:
            return
        ids_u = np.unique(np.asarray(routed_ids, dtype=np.int32).reshape(-1))
        self.last_ids[li] = ids_u
        self.rec_dec[li] *= 0.60
        if ids_u.size > 0:
            self.rec_dec[li, ids_u] = 1.0
            self.online_freq[li, ids_u] += 1.0

        pending = self._pending_obs.pop(li, None)
        if pending is None:
            return
        cands, x_mat = pending
        if cands.size == 0:
            return
        y_true = np.isin(cands, ids_u).astype(np.float64)
        pred = _sigmoid_np(x_mat @ self.w + float(self.b_layer[li]))
        err = pred - y_true  # (M,)
        # Clipped OCO-AdaGrad step with gentle L2 pull toward zero-shot prior
        grad_w = (x_mat.T @ err) / float(cands.size) + 0.01 * (self.w - self.w_init)
        grad_b = float(err.mean()) + 0.01 * float(self.b_layer[li])
        self.g2 += grad_w * grad_w
        self.w -= 0.12 * grad_w / np.sqrt(self.g2)
        self.g2_layer[li] += grad_b * grad_b
        self.b_layer[li] -= 0.12 * grad_b / np.sqrt(self.g2_layer[li])


__all__ = ["BilinearLookaheadPredictor"]
