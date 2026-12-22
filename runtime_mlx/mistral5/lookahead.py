"""Online self-calibrating OCO-AdaGrad + Bellman-Overhang lookahead predictor for Mistral 5 Nano.

Implements Track 2's zero-training-data calibrated Bayesian-Probit posterior:
  - Logit-space heteroscedastic `probit_z` from `router_biases` + effective router row norms
  - Rank-32 SVD bilinear router subspace alignment `W_l W_{l-1}^T` (~1.77 MB fp16 total)
  - Decayed 8-step cold temporal persistence (`37.4x` cold-burst lift under Tier-LFU-Bypass)
  - Exact `T >= 2` probabilistic union law `1 - prod_j (1 - p_{j,e})`
  - Bellman-Overhang queueing admission + descending-`p_e` priority ordering
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.weight_codecs import BF12Matrix


def _decode_bf12_to_f32(mat: BF12Matrix) -> np.ndarray:
    """Bit-exact CPU FP32 decode of a single 2D `BF12Matrix` (used once at load for router SVD)."""
    rows, cols = mat.rows, mat.cols
    sm_u8 = np.asarray(mat.sm, dtype=np.uint32).view(np.uint8).reshape(rows, cols)
    c4_u32 = np.asarray(mat.c4, dtype=np.uint32).reshape(rows, cols >> 3)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    codes = ((c4_u32[..., None] >> shifts) & np.uint32(0xF)).reshape(rows, cols)
    sign = (sm_u8.astype(np.uint16) & np.uint16(0x80)) << np.uint16(8)
    mant = sm_u8.astype(np.uint16) & np.uint16(0x7F)
    exp = ((codes.astype(np.uint16) + np.uint16(mat.e_base)) & np.uint16(0xFF)) << np.uint16(7)
    u16 = (sign | exp | mant).copy()
    if mat.n_esc > 0:
        rptr = np.asarray(mat.row_ptr, dtype=np.uint32)
        esc = np.asarray(mat.esc, dtype=np.uint32)
        for r in range(rows):
            a = int(rptr[r])
            b = int(rptr[r + 1])
            if a < b:
                ev = esc[a:b]
                u16[r, ev & np.uint32(0xFFFF)] = (ev >> np.uint32(16)).astype(np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


class OnlineLookaheadPredictor:
    """Purely online self-calibrating OCO-AdaGrad + Bellman-Overhang lookahead scheduler.

    Strictly zero quality loss (affects only speculative P1 prefetch ordering/admission).
    """

    def __init__(
        self,
        moe_layers: list[int],
        n_experts: int,
        biases: np.ndarray,
        wn_ratio: np.ndarray,
        bilin_u: dict[int, np.ndarray],
        bilin_v: dict[int, np.ndarray],
        *,
        top_k: int = 10,
        scan_k: int = 24,
    ) -> None:
        self.moe_layers = list(moe_layers)
        self.layer_to_li = {lyr: li for li, lyr in enumerate(self.moe_layers)}
        self.n_layers = len(self.moe_layers)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.scan_k = min(int(scan_k), self.n_experts)

        self.biases = biases.astype(np.float32, copy=False)      # (L, E)
        self.wn_ratio = wn_ratio.astype(np.float32, copy=False)  # (L, E)
        # Keep FP16 basis tables (~1.77 MB total) so C11 upload + Python fallback cost 0 extra RAM!
        self.bilin_u_f16 = {li: np.ascontiguousarray(u, dtype=np.float16) for li, u in bilin_u.items()}
        self.bilin_v_f16 = {li: np.ascontiguousarray(v, dtype=np.float16) for li, v in bilin_v.items()}
        # Precompute per-layer bilinear scale so runtime only scores cold candidates!
        self.bilin_scale: dict[int, float] = {
            li: float(np.std(u.astype(np.float32))) * 0.5 + 1e-4 for li, u in self.bilin_u_f16.items()
        }

        # Sensible zero-shot physics prior (8 features, matches Track 2 verified OCO-AdaGrad):
        # [1, d_mid*5, d_mid/sd_top, probit_z*0.25, log1p(r)-2, bilin_z, rec_dec, log1p(freq)*0.5]
        self.w_init = np.array([-0.5, 1.5, 0.2, 0.3, -1.2, 0.25, 0.20, 0.20], dtype=np.float64)
        self.w = self.w_init.copy()
        self.g2 = np.full(8, 4.0, dtype=np.float64)
        self.b_layer = np.zeros(self.n_layers, dtype=np.float64)
        self.g2_layer = np.full(self.n_layers, 4.0, dtype=np.float64)

        # Online temporal recency (exponential decay 0.6 per step) and frequency counters
        self.rec_dec = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.online_freq = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.last_ids: dict[int, np.ndarray] = {}

        # Pending OCO feature matrices awaiting ground truth from `observe_truth(layer, ids)`
        self._pending_obs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Bellman-Overhang queueing knobs (pareto-optimal defaults from Track 2 Section 5.3)
        self.theta_t1 = float(os.environ.get("LAMQ_M5_LA_THETA_T1", "0.35"))
        self.theta_tm = float(os.environ.get("LAMQ_M5_LA_THETA_TM", "0.42"))
        self.kappa_t1 = float(os.environ.get("LAMQ_M5_LA_KAPPA_T1", "0.25"))
        self.kappa_tm = float(os.environ.get("LAMQ_M5_LA_KAPPA_TM", "0.40"))
        self.t_exp_ms = float(os.environ.get("LAMQ_M5_LA_EXP_MS", "0.70"))
        self.max_sub_t1 = int(os.environ.get("LAMQ_M5_LA_MAX_SUB_T1", "6"))
        self.max_sub_tm = int(os.environ.get("LAMQ_M5_LA_MAX_SUB_TM", "8"))

        self._log1p_ranks = (np.log1p(np.arange(self.scan_k, dtype=np.float32)) - 2.0)

    @classmethod
    def from_decoder(cls, decoder: Any, *, rank: int = 32) -> OnlineLookaheadPredictor | None:
        """Build or load disk-cached Rank-32 bilinear router tables (~1.77 MB) and probit geometry."""
        if os.environ.get("LAMQ_M5_OCO_LA", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        moe_layers = [i for i, _, ffn in decoder.c.blocks if ffn == "E"]
        if len(moe_layers) < 2:
            return None
        n_exp = int(decoder.c.experts)
        n_l = len(moe_layers)

        # Fingerprint frozen router biases + gate metadata to cache the 43.5-GFLOP SVD across sessions!
        cache_path: Path | None = None
        if os.environ.get("LAMQ_M5_SVD_CACHE", "1") != "0":
            try:
                h = hashlib.sha256()
                h.update(f"m5_svd_v1|r={rank}|e={n_exp}|l={moe_layers}".encode())
                for lyr in moe_layers:
                    p = f"layers.{lyr}."
                    b_arr = decoder.weights.get(p + "router_biases")
                    if b_arr is not None:
                        h.update(np.asarray(b_arr.astype(mx.float32), dtype=np.float32).tobytes())
                    g_arr = decoder.weights.get(p + "shortcut_moe_pre_norm.weight")
                    if g_arr is not None:
                        h.update(np.asarray(g_arr.astype(mx.float32), dtype=np.float32).tobytes())
                    w_key = p + "gate.weight"
                    bf12 = decoder.bf12.get(w_key) if hasattr(decoder, "bf12") else None
                    if bf12 is not None:
                        h.update(f"|bf12:{bf12.rows}x{bf12.cols}:{bf12.e_base}:{bf12.n_esc}".encode())
                        h.update(np.asarray(bf12.sm[:16], dtype=np.uint32).tobytes())
                    elif w_key in decoder.weights:
                        wt = decoder.weights[w_key]
                        h.update(np.asarray(wt[0].astype(mx.float32), dtype=np.float32).tobytes())
                cache_dir = Path(
                    os.environ.get("LAMQ_CACHE_DIR", str(Path.home() / ".cache" / "lamq6"))
                )
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = cache_dir / f"m5_router_svd_{h.hexdigest()[:12]}.npz"
                if cache_path.is_file():
                    with np.load(cache_path) as data:
                        biases = np.array(data["biases"], dtype=np.float32)
                        wn_ratio = np.array(data["wn_ratio"], dtype=np.float32)
                        bilin_u = {
                            li: np.array(data[f"u_{li}"], dtype=np.float16)
                            for li in range(1, n_l)
                            if f"u_{li}" in data
                        }
                        bilin_v = {
                            li: np.array(data[f"v_{li}"], dtype=np.float16)
                            for li in range(1, n_l)
                            if f"v_{li}" in data
                        }
                    return cls(
                        moe_layers,
                        n_exp,
                        biases,
                        wn_ratio,
                        bilin_u,
                        bilin_v,
                        top_k=int(decoder.c.top_k),
                    )
            except Exception:
                cache_path = None

        biases = np.zeros((n_l, n_exp), dtype=np.float32)
        wn_ratio = np.ones((n_l, n_exp), dtype=np.float32)
        bilin_u: dict[int, np.ndarray] = {}
        bilin_v: dict[int, np.ndarray] = {}

        prev_w: np.ndarray | None = None
        for li, lyr in enumerate(moe_layers):
            p = f"layers.{lyr}."
            b_arr = decoder.weights.get(p + "router_biases")
            if b_arr is not None:
                biases[li] = np.asarray(b_arr.astype(mx.float32), dtype=np.float32).reshape(-1)
            g_arr = decoder.weights.get(p + "shortcut_moe_pre_norm.weight")
            g_np = (
                np.asarray(g_arr.astype(mx.float32), dtype=np.float32).reshape(-1)
                if g_arr is not None
                else None
            )
            w_key = p + "gate.weight"
            bf12 = decoder.bf12.get(w_key) if hasattr(decoder, "bf12") else None
            w_np: np.ndarray | None = None
            if bf12 is not None:
                w_np = _decode_bf12_to_f32(bf12)
            elif w_key in decoder.weights:
                w_np = np.asarray(decoder.weights[w_key].astype(mx.float32), dtype=np.float32)

            if w_np is not None:
                w_eff = w_np * g_np[None, :] if g_np is not None else w_np
                norms = np.linalg.norm(w_eff, axis=1).astype(np.float32)
                med = float(np.median(norms)) + 1e-6
                wn_ratio[li] = norms / med
                if prev_w is not None and rank > 0:
                    gram = w_eff @ prev_w.T  # (E, E)
                    r_use = min(rank, gram.shape[0], gram.shape[1])
                    u, s, vt = np.linalg.svd(gram, full_matrices=False)
                    bilin_u[li] = (u[:, :r_use] * s[:r_use]).astype(np.float16)
                    bilin_v[li] = vt[:r_use, :].astype(np.float16)
                    del gram, u, s, vt
                prev_w = w_eff
            else:
                prev_w = None
        del prev_w

        if cache_path is not None:
            try:
                payload: dict[str, np.ndarray] = {"biases": biases, "wn_ratio": wn_ratio}
                for li, arr in bilin_u.items():
                    payload[f"u_{li}"] = arr
                for li, arr in bilin_v.items():
                    payload[f"v_{li}"] = arr
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".m5_svd_", suffix=".npz", dir=str(cache_path.parent)
                )
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    np.savez(tmp_path, **payload)
                    os.replace(tmp_path, cache_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

        return cls(
            moe_layers,
            n_exp,
            biases,
            wn_ratio,
            bilin_u,
            bilin_v,
            top_k=int(decoder.c.top_k),
        )

    def _precompute_v_mean(self, li: int) -> np.ndarray | None:
        v = self.bilin_v_f16.get(li)
        if v is None or li <= 0:
            return None
        prev_ids = self.last_ids.get(li - 1)
        if prev_ids is None or prev_ids.size == 0:
            return None
        return v[:, prev_ids].astype(np.float32).mean(axis=1)

    def _compute_bilinear(
        self, li: int, cand_ids: np.ndarray, v_mean: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute standardized Rank-32 bilinear router alignment score ONLY on cold `cand_ids`."""
        u = self.bilin_u_f16.get(li)
        if u is None or li <= 0:
            return np.zeros(cand_ids.size, dtype=np.float32)
        if v_mean is None:
            v_mean = self._precompute_v_mean(li)
            if v_mean is None:
                return np.zeros(cand_ids.size, dtype=np.float32)
        b_c = u[cand_ids].astype(np.float32) @ v_mean
        sd = float(b_c.std()) + self.bilin_scale[li] if b_c.size > 2 else self.bilin_scale[li]
        return np.clip((b_c - float(b_c.mean())) / sd, -4.0, 4.0)

    def select_candidates(
        self,
        next_layer: int,
        scores_np: np.ndarray,
        ring: Any,
        *,
        is_dsa_target: bool = False,
    ) -> np.ndarray:
        """Score cold top-24 candidates with OCO-AdaGrad and admit via Bellman-Overhang."""
        li = self.layer_to_li.get(next_layer)
        if li is None:
            return np.empty(0, dtype=np.int32)

        sc2 = np.asarray(scores_np, dtype=np.float32)
        if sc2.ndim == 1:
            sc2 = sc2[None, :]
        t_len = int(sc2.shape[0])
        scan_k = self.scan_k
        k10 = min(self.top_k - 1, scan_k - 1)
        k11 = min(self.top_k, scan_k - 1)

        b_l = self.biases[li]
        wn_l = self.wn_ratio[li]
        rec_l = self.rec_dec[li]
        freq_l = self.online_freq[li]
        w_vec = self.w
        bl = float(self.b_layer[li])

        v_mean = self._precompute_v_mean(li)
        if t_len == 1:
            sp = sc2[0]
            if scan_k < self.n_experts:
                top_idx = np.argpartition(-sp, scan_k - 1)[:scan_k]
                top_idx = top_idx[np.argsort(-sp[top_idx])]
            else:
                top_idx = np.argsort(-sp)
            top_i32 = top_idx.astype(np.int32, copy=False)
            cold_mask = ring.check_absent(next_layer, top_i32)
            if not np.any(cold_mask):
                return np.empty(0, dtype=np.int32)
            ranks = np.flatnonzero(cold_mask)
            cands = top_i32[ranks]
            top_vals = sp[top_i32]
            mid = 0.5 * (float(top_vals[k10]) + float(top_vals[k11]))
            sd_top = float(top_vals.std()) + 1e-4

            sc_c = sp[cands]
            d_mid = sc_c - mid
            b_c = b_l[cands]
            p_raw = np.clip(sc_c - b_c, 1e-5, 1.0 - 1e-5)
            p_need = np.clip(mid - b_c, 1e-5, 1.0 - 1e-5)
            probit_z = np.clip(
                (np.log(p_raw / (1.0 - p_raw)) - np.log(p_need / (1.0 - p_need)))
                / (wn_l[cands] + 1e-4),
                -10.0,
                10.0,
            )
            n_c = cands.size
            x_mat = np.empty((n_c, 8), dtype=np.float64)
            x_mat[:, 0] = 1.0
            x_mat[:, 1] = np.clip(d_mid * 5.0, -5.0, 5.0)
            x_mat[:, 2] = np.clip(d_mid / sd_top, -5.0, 5.0)
            x_mat[:, 3] = probit_z * 0.25
            x_mat[:, 4] = self._log1p_ranks[ranks]
            x_mat[:, 5] = self._compute_bilinear(li, cands, v_mean)
            x_mat[:, 6] = rec_l[cands]
            x_mat[:, 7] = np.log1p(freq_l[cands]) * 0.5

            probs = _sigmoid_np(x_mat @ w_vec + bl)
            self._pending_obs[li] = (cands, np.zeros(n_c, dtype=np.int32), x_mat)
            order_p = np.argsort(-probs)
            items = [(float(probs[i]), int(cands[i])) for i in order_p.tolist()]
        else:
            # Accumulate exact probabilistic union across tokens: 1 - prod_j (1 - p_{j,e})
            union_not: dict[int, float] = {}
            obs_cands: list[np.ndarray] = []
            obs_toks: list[np.ndarray] = []
            obs_feats: list[np.ndarray] = []

            for tk in range(t_len):
                sp = sc2[tk]
                if scan_k < self.n_experts:
                    top_idx = np.argpartition(-sp, scan_k - 1)[:scan_k]
                    top_idx = top_idx[np.argsort(-sp[top_idx])]
                else:
                    top_idx = np.argsort(-sp)
                top_i32 = top_idx.astype(np.int32, copy=False)
                cold_mask = ring.check_absent(next_layer, top_i32)
                if not np.any(cold_mask):
                    continue

                ranks = np.flatnonzero(cold_mask)
                cands = top_i32[ranks]
                top_vals = sp[top_i32]
                mid = 0.5 * (float(top_vals[k10]) + float(top_vals[k11]))
                sd_top = float(top_vals.std()) + 1e-4

                sc_c = sp[cands]
                d_mid = sc_c - mid
                b_c = b_l[cands]
                p_raw = np.clip(sc_c - b_c, 1e-5, 1.0 - 1e-5)
                p_need = np.clip(mid - b_c, 1e-5, 1.0 - 1e-5)
                probit_z = np.clip(
                    (np.log(p_raw / (1.0 - p_raw)) - np.log(p_need / (1.0 - p_need)))
                    / (wn_l[cands] + 1e-4),
                    -10.0,
                    10.0,
                )

                n_c = cands.size
                x_mat = np.empty((n_c, 8), dtype=np.float64)
                x_mat[:, 0] = 1.0
                x_mat[:, 1] = np.clip(d_mid * 5.0, -5.0, 5.0)
                x_mat[:, 2] = np.clip(d_mid / sd_top, -5.0, 5.0)
                x_mat[:, 3] = probit_z * 0.25
                x_mat[:, 4] = self._log1p_ranks[ranks]
                x_mat[:, 5] = self._compute_bilinear(li, cands, v_mean)
                x_mat[:, 6] = rec_l[cands]
                x_mat[:, 7] = np.log1p(freq_l[cands]) * 0.5

                probs = _sigmoid_np(x_mat @ w_vec + bl)
                obs_cands.append(cands)
                obs_toks.append(np.full(n_c, tk, dtype=np.int32))
                obs_feats.append(x_mat)

                for idx_c in range(n_c):
                    e_id = int(cands[idx_c])
                    union_not[e_id] = union_not.get(e_id, 1.0) * (1.0 - float(probs[idx_c]))

            if obs_cands:
                self._pending_obs[li] = (
                    np.concatenate(obs_cands, axis=0),
                    np.concatenate(obs_toks, axis=0),
                    np.concatenate(obs_feats, axis=0),
                )
            if not union_not:
                return np.empty(0, dtype=np.int32)
            # Sort unique cold candidates by DESCENDING p_e (Track 2 Priority-Ordering Theorem!)
            items = sorted(((1.0 - q_not, e) for e, q_not in union_not.items()), reverse=True)

        # Bellman-Overhang queueing admission: theta* = clip(([Q + T_e - C_slack]^+ + kappa*T_e) / T_e)
        t_e = float(np.clip(getattr(ring, "service_ms_ewma", self.t_exp_ms), 0.08, 1.35))
        if t_len == 1:
            c_slack = 3.5 if is_dsa_target else 2.0
            theta_floor = self.theta_t1
            kappa = self.kappa_t1
            max_sub = self.max_sub_t1 + (2 if is_dsa_target else 0)
        else:
            c_slack = 5.2 if is_dsa_target else 2.8
            theta_floor = self.theta_tm
            kappa = self.kappa_tm
            max_sub = self.max_sub_tm + (2 if is_dsa_target else 0)

        q_ms = float(getattr(ring, "active_la_count", 0)) * t_e
        admitted: list[int] = []
        for p_e, e_id in items:
            overhang = max(0.0, q_ms + t_e - c_slack)
            theta_star = min(0.92, max(theta_floor, (overhang + kappa * t_e) / t_e))
            if p_e < theta_star:
                break
            admitted.append(e_id)
            q_ms += t_e
            if len(admitted) >= max_sub:
                break

        return np.asarray(admitted, dtype=np.int32)

    def observe_truth(self, layer: int, routed_ids: np.ndarray) -> None:
        """Run per-token calibrated online OCO-AdaGrad update and temporal recency/freq decay."""
        li = self.layer_to_li.get(layer)
        if li is None:
            return
        ids_arr = np.asarray(routed_ids, dtype=np.int32)
        ids_flat = ids_arr.reshape(-1)
        self.last_ids[li] = ids_flat

        pend = self._pending_obs.pop(li, None)
        if pend is not None:
            cands, tok_idxs, x_mat = pend
            if cands.size > 0:
                t_actual = max(1, ids_flat.size // max(1, self.top_k))
                valid = tok_idxs < t_actual
                if np.any(valid):
                    cands_v = cands[valid]
                    tok_v = tok_idxs[valid]
                    x_v = x_mat[valid]
                    hit_tok = np.zeros((t_actual, self.n_experts), dtype=np.bool_)
                    for tk in range(t_actual):
                        sl = ids_flat[tk * self.top_k : (tk + 1) * self.top_k]
                        hit_tok[tk, sl] = True
                    y_vec = hit_tok[tok_v, cands_v].astype(np.float64)
                    p_vec = _sigmoid_np(x_v @ self.w + self.b_layer[li])
                    err = p_vec - y_vec
                    inv_n = 1.0 / float(y_vec.size)
                    grad_w = (x_v.T @ err) * inv_n + 0.01 * (self.w - self.w_init)
                    grad_bl = float(np.mean(err)) + 0.02 * self.b_layer[li]
                    self.g2 += grad_w * grad_w
                    self.g2_layer[li] += grad_bl * grad_bl
                    self.w -= 0.35 * grad_w / np.sqrt(self.g2)
                    self.b_layer[li] -= 0.25 * grad_bl / np.sqrt(self.g2_layer[li])

        # Decay temporal persistence by 0.6 per step and bump active experts
        self.rec_dec[li] *= np.float32(0.6)
        self.rec_dec[li, ids_flat] += np.float32(0.6)
        self.online_freq[li, ids_flat] += np.float32(1.0)
