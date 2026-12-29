"""Model-agnostic sampling and lossless speculative rejection verification for MLX."""
from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .topk import block_topk_indices


def _temp_softmax(logits: mx.array, temp: float) -> mx.array:
    """Convert shifted logits to float32 probabilities at temperature `temp`."""
    return mx.softmax(logits.astype(mx.float32) * (1.0 / float(temp)), axis=-1)


def sampling_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    """Return a normalised sampling distribution for each vocabulary row."""
    logits = logits.astype(mx.float32)
    if temp <= 0.0:
        return (mx.arange(logits.shape[-1]) == mx.argmax(logits, axis=-1, keepdims=True)).astype(mx.float32)
    wide_temp = not 2.0**-126 <= temp <= 2.0**126
    if 0 < top_k < logits.shape[-1] and not wide_temp:
        top_idx, top_probs = sparse_topk_probs(logits, temp, top_p, top_k)
        return mx.put_along_axis(mx.zeros_like(logits), top_idx, top_probs, axis=-1)
    with mx.stream(mx.cpu) if wide_temp else nullcontext():
        if wide_temp:
            logits = logits.astype(mx.float64)
        order = None
        if 0.0 < top_p < 1.0:
            order = mx.argsort(-logits, axis=-1)
            logits = mx.take_along_axis(logits, order, axis=-1)
        if 0 < top_k < logits.shape[-1]:
            if order is not None:
                threshold = logits[..., top_k - 1 : top_k]
            else:
                idx = logits.shape[-1] - top_k
                threshold = mx.partition(logits, idx, axis=-1)[..., idx : idx + 1]
            logits = mx.where(logits >= threshold, logits, -math.inf)
        logits = logits - mx.max(logits, axis=-1, keepdims=True)
        if wide_temp:
            logits = mx.where(logits == -math.inf, -math.inf, logits / mx.array(temp, mx.float64)).astype(mx.float32)
            temp = 1.0
    probs = _temp_softmax(logits, temp)
    if order is not None:
        kept = mx.where(mx.cumsum(probs, axis=-1, inclusive=False) <= top_p, probs, 0.0)
        kept = kept / mx.sum(kept, axis=-1, keepdims=True)
        probs = mx.put_along_axis(mx.zeros_like(probs), order, kept, axis=-1)
    return probs


def draw_token(weights: mx.array, key: mx.array | None) -> mx.array:
    """Draw a token index from unnormalised non-negative weights."""
    return mx.random.categorical(mx.log(weights), key=key)


@mx.compile
def verification_weights(probs: mx.array) -> mx.array:
    """Scale probabilities by a power of two while preserving FP32 subnormal mantissas on Metal."""
    probs = probs.astype(mx.float32)
    bits = probs.view(mx.uint32)
    return mx.where(bits < (1 << 23), bits.astype(mx.float32) * 2.0**-117, probs * 2.0**32)


def verify_sampled(
    proposals: mx.array,
    draft_probs: mx.array,
    target_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Verify a draft block with dense target/draft distributions and draw correction or bonus token."""
    k = proposals.shape[0]
    if k == 0:
        return [int(draw_token(verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p = verification_weights(target_probs[rows, proposals])
    q = verification_weights(draft_probs[rows, proposals])
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (q > 0) & ((p >= q) | (uniforms * q < p))
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = verification_weights(target_probs[matches])
    q_row = verification_weights(draft_probs[mx.minimum(matches, k - 1)])
    residual = mx.maximum(p_row - q_row, 0.0)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


def verify_sampled_subset(
    proposals: mx.array,
    draft_prop_probs: mx.array,
    draft_sub_probs: mx.array,
    draft_vocab_ids: mx.array,
    target_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Lossless rejection-sampling verification when draft proposals are supported on `draft_vocab_ids`.

    The proposal distribution `q` equals `draft_sub_probs` on `draft_vocab_ids` and `0` everywhere else,
    so every out-of-subset token retains its full target probability `p(x)` in the rejection residual.
    """
    k = int(proposals.shape[0])
    if k == 0:
        return [int(draw_token(verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p = verification_weights(target_probs[rows, proposals])
    q = verification_weights(draft_prop_probs)
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (q > 0) & ((p >= q) | (uniforms * q < p))
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = verification_weights(target_probs[matches])
    q_sub_row = verification_weights(draft_sub_probs[mx.minimum(matches, k - 1)])
    q_row = mx.put_along_axis(mx.zeros_like(p_row), draft_vocab_ids, q_sub_row, axis=-1)
    residual = mx.maximum(p_row - q_row, 0.0)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


def verify_deterministic(
    proposals: mx.array,
    target_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact Leviathan et al. rejection sampling for deterministic proposals (`q(d_j) = 1`)."""
    k = int(proposals.shape[0])
    if k == 0:
        return [int(draw_token(verification_weights(target_probs[0]), key).item())], 0
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    rows = mx.arange(k)
    p_w = verification_weights(target_probs[rows, proposals])
    one_w = mx.array(2.0**32, dtype=mx.float32)
    uniforms = mx.random.uniform(shape=(k,), key=accept_key)
    accept = (p_w >= one_w) | (uniforms * one_w < p_w)
    matches = mx.sum(mx.cumprod(accept.astype(mx.int32), axis=0)).astype(mx.int32)

    p_row = verification_weights(target_probs[matches])
    rej_tok = proposals[mx.minimum(matches, k - 1)]
    mask = mx.arange(p_row.shape[-1], dtype=rej_tok.dtype) == rej_tok
    residual = mx.where(mask, mx.array(0.0, dtype=mx.float32), p_row)
    weights = mx.where((matches == k) | ~mx.any(residual > 0), p_row, residual)
    final_token = draw_token(weights, final_key)
    mx.eval(matches, final_token, proposals)
    n = int(matches.item())
    return proposals.tolist()[:n] + [int(final_token.item())], n


@dataclass(frozen=True)
class DraftConfidencePolicy:
    """Two-stage confidence gating for adaptive linear MTP draft depth (`K=1..6`)."""

    base_steps: int = 3
    max_steps: int = 6
    extend_cum_threshold: float = 0.72
    extend_high_threshold: float = 0.85
    extend_step_threshold: float = 0.75
    extend_extra_low: int = 2
    extend_extra_high: int = 3
    early_exit_step_threshold: float = 0.25
    early_exit_cum_threshold: float = 0.20

    def extra_steps_for_chained(self, cum_conf: float, base_done: int, remaining: int) -> int:
        """Return extra zero-sync Stage-2 steps from Stage-1 cumulative confidence."""
        if base_done < self.base_steps or remaining <= base_done:
            return 0
        cap = min(self.max_steps, remaining) - base_done
        if cap <= 0 or cum_conf <= self.extend_cum_threshold:
            return 0
        extra = self.extend_extra_high if cum_conf >= self.extend_high_threshold else self.extend_extra_low
        return max(0, min(cap, extra))

    def should_continue_step(self, step_done: int, step_conf: float, cum_conf: float, remaining: int) -> bool:
        """Decide whether to draft another step when per-step host sync is already active."""
        if step_done >= min(self.max_steps, remaining):
            return False
        if step_done < self.base_steps:
            return step_conf >= self.early_exit_step_threshold and cum_conf >= self.early_exit_cum_threshold
        return cum_conf > self.extend_cum_threshold and step_conf >= self.extend_step_threshold


def calibrated_sampling_accept(q_renyi2: float) -> float:
    """Empirical Leviathan step-acceptance probability from sparse draft Rényi-2 purity `sum(q^2)`."""
    r = max(0.0, min(1.0, float(q_renyi2)))
    if r >= 0.95:
        return 0.94 + 0.30 * (r - 0.95)
    if r >= 0.85:
        return 0.66 + 2.80 * (r - 0.85)
    if r >= 0.55:
        return 0.53 + 0.4333 * (r - 0.55)
    if r >= 0.30:
        return 0.34 + 0.76 * (r - 0.30)
    return 0.22 + 0.40 * r


def calibrated_sampling_step_accept(p_sel: float) -> float:
    """Empirical conditional Leviathan step acceptance `P(accept | q(d_j) = p_sel)` after sampling `d_j`."""
    p = max(0.0, min(1.0, float(p_sel)))
    if p >= 0.88:
        return 0.94 + 0.35 * (p - 0.88)
    if p >= 0.65:
        return 0.80 + 0.6087 * (p - 0.65)
    if p >= 0.35:
        return 0.68 + 0.40 * (p - 0.35)
    if p >= 0.12:
        return 0.54 + 0.6087 * (p - 0.12)
    return 0.44 + 0.8333 * p


@dataclass(frozen=True)
class VerifyCostProfile:
    """Give the estimated marginal costs in milliseconds for a resident model."""

    draft_ms: float
    marginal_ms: float
    # Entry zero is the cost of growing the target batch from one row to two.
    increments_ms: tuple[float, ...]

    def __post_init__(self) -> None:
        for cost in (self.draft_ms, self.marginal_ms, *self.increments_ms):
            if not math.isfinite(cost) or cost <= 0.0:
                raise ValueError("Speculative costs must be positive finite values")

    def row_cost(self, width: int) -> float:
        if 2 <= width < 2 + len(self.increments_ms):
            return self.increments_ms[width - 2]
        return self.marginal_ms


class DinkelbachStoppingPolicy:
    """Renewal-reward elasticity-aware adaptive stopping for speculative drafting (`K = 1..7`).

    Maintains online EMAs of cycle throughput `lam` (tok/ms), marginal per-token
    verify latency `dC_verify` (ms/tok), and draft step cost `c_draft` (ms/step)
    so the stopping threshold `tau* = lam * (dC_verify + c_draft)` automatically
    adapts to NVMe miss pressure, context length, and hardware speed.
    """

    _OOD_RHO = (1.0, 0.94, 0.88, 0.79, 0.70, 0.62, 0.55, 0.48, 0.43, 0.39, 0.35, 0.32, 0.29, 0.26, 0.24, 0.22)

    def __init__(
        self,
        *,
        base_steps: int = 3,
        max_steps: int = 7,
        ctx_len: int = 4096,
        tau_floor: float = 0.34,
        tau_ceil: float = 0.62,
        gamma_sib: float = 0.72,
        prior_tau: float | None = None,
        early_exit_scale: float = 1.0,
        ood_rho: tuple[float, ...] | None = None,
        sampling_mode: bool = False,
        cost_profile: VerifyCostProfile | None = None,
    ) -> None:
        self.base_steps = max(1, int(base_steps))
        self.max_steps = max(self.base_steps, int(max_steps))
        self.ctx_len = int(ctx_len)
        self.tau_floor = float(tau_floor)
        self.tau_ceil = float(tau_ceil)
        self.gamma_sib = float(gamma_sib)
        self.early_exit_scale = float(early_exit_scale)
        self._ood_rho = tuple(ood_rho) if ood_rho is not None else self._OOD_RHO
        self.sampling_mode = bool(sampling_mode)
        self.cost_profile = cost_profile
        self._verify_slope = cost_profile.marginal_ms if cost_profile else None

        # Physics-anchored prior before online EMAs warm up (Track 4 Section 2.1)
        self._prior_tau = (
            float(prior_tau)
            if prior_tau is not None
            else (0.48 if ctx_len > 8192 else 0.42)
        )
        self._ema_emit: float = 0.0
        self._ema_cycle_ms: float = 0.0
        self._ema_draft_ms = cost_profile.draft_ms if cost_profile else 2.5
        self._samples: int = 0
        # Per-T verify latency EMAs to estimate empirical marginal dC_verify(T)
        self._verify_ms_by_t: dict[int, float] = {}
        self._verify_n_by_t: dict[int, int] = {}
        # Online acceptance calibration + cold-miss NVMe marginal cost telemetry
        self._ema_acc_obs: float = 1.6
        self._ema_conf_pred: float = 1.6
        self._ema_step_acc: float = 0.78
        self._ema_step_trials: float = float(self.base_steps)
        self._ema_miss_scale: float = 0.0
        self._ema_service_ms: float = 0.45

    @property
    def lambda_tok_per_ms(self) -> float:
        if self._samples < 3 or self._ema_cycle_ms <= 0.0:
            return 0.0
        return self._ema_emit / self._ema_cycle_ms

    @property
    def acceptance_cal(self) -> float:
        """Online ratio of observed accepted tokens to raw predicted cumulative confidence."""
        return max(0.38, min(1.05, self._ema_acc_obs / max(self._ema_conf_pred, 0.15)))

    @property
    def _in_cold_low_al_storm(self) -> bool:
        """True only when both heavy NVMe cold-miss storms and low MTP acceptance coincide."""
        return (
            self._samples >= 4
            and self._ema_miss_scale >= 30.0
            and self.acceptance_cal < 0.72
        )

    def _fit_verify_cost(self) -> None:
        """Fit the resident width cost with a weak prior on its slope."""
        if self.cost_profile is None or len(self._verify_ms_by_t) < 2:
            return
        # Each bucket is an EMA. Cap the influence of frequently visited widths.
        weights = {t: min(4, n) for t, n in self._verify_n_by_t.items()}
        centre = sum(t * w for t, w in weights.items()) / sum(weights.values())
        # A four-row span has the same influence as the initial estimate.
        variance = 16.0
        prior = self.cost_profile.marginal_ms
        covariance = variance * prior
        for t, w in weights.items():
            dx = t - centre
            covariance += w * dx * self._verify_ms_by_t[t]
            variance += w * dx * dx
        self._verify_slope = max(0.5, min(1.8 * prior, covariance / variance))

    def marginal_verify_ms(self, next_t: int) -> float | None:
        """Estimate marginal verify cost (ms) of growing verify batch from `next_t - 1` to `next_t`."""
        if self.cost_profile is not None and self._verify_slope is not None:
            # Scale the width curve to this device. Then use neighbouring observations.
            ms, counts = self._verify_ms_by_t, self._verify_n_by_t
            slope = self._verify_slope * self.cost_profile.row_cost(next_t) / self.cost_profile.marginal_ms
            if next_t in ms and next_t - 1 in ms:
                confidence = min(0.4, 0.05 * min(counts[next_t], counts[next_t - 1]))
                local = max(0.5 * slope, min(1.5 * slope, ms[next_t] - ms[next_t - 1]))
                slope += confidence * (local - slope)
            return slope
        dt_pow = float(max(2, next_t) ** 0.72 - max(1, next_t - 1) ** 0.72)
        dc_emp: float | None = None
        if len(self._verify_ms_by_t) >= 2:
            if self._ema_miss_scale < 5.0 and not self._in_cold_low_al_storm:
                # Resident models have non-concave verify slopes (convex jump at T=6..8 on Apple GPU):
                # use local piecewise-linear empirical slope from observed per-T buckets!
                if (next_t - 1) in self._verify_ms_by_t and next_t in self._verify_ms_by_t:
                    dc_emp = max(0.5, self._verify_ms_by_t[next_t] - self._verify_ms_by_t[next_t - 1])
                else:
                    ts = sorted(self._verify_ms_by_t.keys())
                    lows = [t for t in ts if t < next_t]
                    highs = [t for t in ts if t >= next_t]
                    if lows and highs:
                        t_lo, t_hi = lows[-1], highs[0]
                    else:
                        t_lo, t_hi = ts[0], ts[-1]
                    if t_hi > t_lo:
                        dc_emp = max(
                            0.5,
                            (self._verify_ms_by_t[t_hi] - self._verify_ms_by_t[t_lo]) / float(t_hi - t_lo),
                        )
            else:
                ts = sorted(self._verify_ms_by_t.keys())
                t_lo = ts[0]
                t_hi = ts[-1]
                if t_hi > t_lo:
                    span = float(t_hi**0.72 - t_lo**0.72)
                    c1 = max(
                        0.0,
                        (self._verify_ms_by_t[t_hi] - self._verify_ms_by_t[t_lo]) / max(span, 1e-6),
                    )
                    dc_emp = c1 * dt_pow
        dc_phys: float | None = None
        if self._in_cold_low_al_storm:
            dc_phys = (3.5 + self._ema_miss_scale * self._ema_service_ms) * dt_pow
        if dc_emp is not None and dc_phys is not None:
            return max(dc_emp, dc_phys)
        return dc_phys if dc_phys is not None else dc_emp

    def _row_threshold(self, width: int, *, draft: bool) -> float:
        """Price a new target row. A bonus row costs no additional draft step."""
        profile = self.cost_profile
        assert profile is not None
        reference_rate = self._prior_tau / (profile.marginal_ms + profile.draft_ms)
        prior = reference_rate * (profile.row_cost(width) + (profile.draft_ms if draft else 0.0))
        rate = self.lambda_tok_per_ms
        if rate <= 0.0:
            return prior
        dc = self.marginal_verify_ms(width)
        assert dc is not None
        observed = rate * (dc + (self._ema_draft_ms if draft else 0.0))
        # Use a shrinking tolerance to suppress timing jitter on short runs.
        # The rate estimator switches to exponential smoothing after 64 cycles.
        radius = 2.0 * prior / math.sqrt(min(64, self._samples))
        return max(observed - radius, min(prior, observed + radius))

    def tau_bonus(self, step_done: int) -> float:
        """Price the bonus after verifying step_done proposals."""
        if self.cost_profile is None:
            dc = self.marginal_verify_ms(step_done + 1)
            rate = self.lambda_tok_per_ms
            return dc * rate if dc is not None and rate > 0.0 else self._prior_tau
        return self._row_threshold(step_done + 1, draft=False)

    def tau_chain(self, step_done: int) -> float:
        """Return the threshold for adding one more proposal and its target row."""
        if self.cost_profile is not None:
            tau = self._row_threshold(step_done + 2, draft=True)
            return max(self.tau_floor, min(self.tau_ceil, tau))
        lam = self.lambda_tok_per_ms
        dc = self.marginal_verify_ms(step_done + 2)
        if lam <= 0.0 or dc is None:
            return self._prior_tau
        raw_tau = lam * (dc + self._ema_draft_ms)
        clamped = max(self.tau_floor, min(self.tau_ceil, raw_tau))
        w = min(1.0, max(0.0, (self._samples - 3) / 9.0))
        return (1.0 - w) * self._prior_tau + w * clamped

    def tau_sibling(self) -> float:
        """Return Dinkelbach admission threshold for a 0-draft-cost depth-1 sibling leaf."""
        lam = self.lambda_tok_per_ms
        dc = self.marginal_verify_ms(3)
        if lam <= 0.0 or dc is None:
            return max(0.20, min(0.28, self._prior_tau * 0.50))
        # A 0-draft-cost depth-1 leaf adds only ~0.72 * dC_verify (no draft step) and converts
        # a 0-accept miss into a 2-token hit; optimal threshold is lam * 0.55 * dC_verify.
        raw = lam * (0.55 * self.gamma_sib * dc)
        return max(0.18, min(0.32, raw))

    def calibrated_step_prob(self, step_idx_1based: int, raw_prob: float) -> float:
        """Apply OOD hidden-state drift discount `rho_d` to raw draft probability."""
        p = max(0.0, min(1.0, float(raw_prob)))
        rho = self._ood_rho[min(max(0, step_idx_1based - 1), len(self._ood_rho) - 1)]
        if self.sampling_mode:
            return min(0.995, calibrated_sampling_accept(p) * rho)
        return min(0.995, 0.98 * (p**0.96) * rho)

    def should_drop_step0(self, step0_conf: float) -> bool:
        """Drop a very low-confidence draft_0 under heavy cold-storm low-AL bursts to verify T=1."""
        if self._samples < 5 or self._ema_miss_scale < 40.0 or self.acceptance_cal >= 0.65:
            return False
        lam = self.lambda_tok_per_ms
        dc2 = self.marginal_verify_ms(2)
        if lam <= 0.0 or dc2 is None:
            return False
        exp_acc = self.acceptance_cal * self.calibrated_step_prob(1, step0_conf)
        return exp_acc < lam * dc2 * 0.90

    def expected_next_accept(self, step_done: int, q_cur: float) -> float:
        rho_next = self._ood_rho[min(max(0, step_done), len(self._ood_rho) - 1)]
        if self.sampling_mode:
            return min(0.94, max(0.50, 0.55 * self._ema_step_acc + 0.45 * q_cur) * rho_next)
        return min(0.95, (0.50 + 0.45 * q_cur) * rho_next)

    def should_continue_step(
        self, step_done: int, step_conf: float, cum_conf: float, remaining: int
    ) -> bool:
        """Decide whether to draft step `step_done + 1` via Dinkelbach renewal-reward threshold."""
        if step_done >= min(self.max_steps, remaining):
            return False
        q_cur = max(0.0, min(1.0, float(step_conf)))
        exp_next_p = self.expected_next_accept(step_done, q_cur)
        cal = self.acceptance_cal if self._in_cold_low_al_storm else 1.0
        expected_marginal_acc = cal * float(cum_conf) * exp_next_p
        tau = self.tau_chain(step_done)
        if step_done < self.base_steps and self.early_exit_scale != 1.0:
            tau *= self.early_exit_scale
        return expected_marginal_acc >= tau

    def extra_steps_for_chained(self, cum_conf: float, base_done: int, remaining: int) -> int:
        """Compatibility helper for Stage-2 chained extension."""
        if base_done < self.base_steps or remaining <= base_done:
            return 0
        cap = min(self.max_steps, remaining) - base_done
        tau = self.tau_chain(base_done)
        if cap <= 0 or cum_conf < max(0.70, tau + 0.22):
            return 0
        return min(cap, 3 if cum_conf >= 0.88 else 2)

    def record_cycle(
        self,
        verify_t: int,
        emitted: int,
        cycle_ms: float,
        verify_ms: float,
        draft_steps: int,
        draft_ms: float,
        *,
        accepted: int | None = None,
        tested_steps: int | None = None,
        pred_acc: float | None = None,
        cold_misses: int | None = None,
        service_ms: float | None = None,
        update_verify_bucket: bool = True,
    ) -> None:
        """Update online Dinkelbach throughput and marginal-cost EMAs after a cycle."""
        a = 1.0 / min(64, self._samples + 1) if self.cost_profile is not None else 0.22
        if self._samples == 0:
            self._ema_emit = float(emitted)
            self._ema_cycle_ms = max(1.0, float(cycle_ms))
        else:
            self._ema_emit = (1.0 - a) * self._ema_emit + a * float(emitted)
            self._ema_cycle_ms = (1.0 - a) * self._ema_cycle_ms + a * max(1.0, float(cycle_ms))
        self._samples += 1
        if draft_steps > 0 and draft_ms > 0.0:
            step_ms = draft_ms / float(draft_steps)
            # Clamp one-off cold-residency warmup spikes so a single outlier cannot poison tau_chain.
            step_cap = max(12.0, self._ema_draft_ms * 3.0)
            self._ema_draft_ms = 0.8 * self._ema_draft_ms + 0.2 * min(step_ms, step_cap)
        if accepted is not None and draft_steps > 0:
            if tested_steps is not None:
                # Estimate per-token acceptance from the ratio of two EMAs.
                # A first-token rejection contributes one trial, a long run contributes many.
                if not 0 <= accepted <= tested_steps <= draft_steps:
                    raise ValueError("Invalid number of tested draft tokens")
                if tested_steps:
                    hits = self._ema_step_acc * self._ema_step_trials
                    self._ema_step_trials = 0.88 * self._ema_step_trials + 0.12 * tested_steps
                    self._ema_step_acc = (0.88 * hits + 0.12 * accepted) / self._ema_step_trials
            else:
                trials = min(int(draft_steps), int(accepted) + 1)
                if trials > 0:
                    obs_p = float(accepted) / float(trials)
                    self._ema_step_acc = 0.88 * self._ema_step_acc + 0.12 * obs_p
        if accepted is not None and pred_acc is not None and pred_acc > 0.0:
            a_cal = 0.18
            self._ema_acc_obs = (1.0 - a_cal) * self._ema_acc_obs + a_cal * float(accepted)
            self._ema_conf_pred = (1.0 - a_cal) * self._ema_conf_pred + a_cal * float(pred_acc)
        if cold_misses is not None and verify_t >= 1:
            scale_obs = float(max(0, cold_misses)) / float(max(1, verify_t) ** 0.72)
            self._ema_miss_scale = 0.75 * self._ema_miss_scale + 0.25 * scale_obs
        if service_ms is not None and service_ms > 0.0:
            svc_eff = max(0.25, min(1.10, float(service_ms) * 0.50))
            self._ema_service_ms = 0.80 * self._ema_service_ms + 0.20 * svc_eff
        # The first resident call can pay for attaching the entire weight set.
        # Count that time in throughput, but do not price later rows from it.
        if self.cost_profile is not None and self._samples == 1:
            return
        if update_verify_bucket and verify_t >= (1 if self.cost_profile else 2) and verify_ms > 0.0:
            prev_n = self._verify_n_by_t.get(verify_t, 0)
            if prev_n == 0:
                self._verify_ms_by_t[verify_t] = float(verify_ms)
            else:
                self._verify_ms_by_t[verify_t] = (
                    0.75 * self._verify_ms_by_t[verify_t] + 0.25 * float(verify_ms)
                )
            self._verify_n_by_t[verify_t] = prev_n + 1
            if self.cost_profile is not None:
                self._fit_verify_cost()


@mx.compile
def greedy_top1_and_prob(logits_1d: mx.array) -> tuple[mx.array, mx.array]:
    """Return `(argmax_idx, top1_softmax_prob)` for a 1D logit vector without materialising softmax."""
    lg = logits_1d.astype(mx.float32)
    idx = mx.argmax(lg)
    m = lg[idx]
    lse = mx.logsumexp(lg)
    return idx, mx.exp(m - lse)


@mx.compile
def greedy_top2_and_probs(
    logits_1d: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Return `(top1_idx, top1_prob, top2_idx, top2_prob)` in one compiled pass."""
    lg = logits_1d.astype(mx.float32)
    idx1 = mx.argmax(lg)
    m1 = lg[idx1]
    lse = mx.logsumexp(lg)
    p1 = mx.exp(m1 - lse)
    masked = mx.where(mx.arange(lg.shape[0], dtype=idx1.dtype) == idx1, -math.inf, lg)
    idx2 = mx.argmax(masked)
    m2 = lg[idx2]
    p2 = mx.exp(m2 - lse)
    return idx1, p1, idx2, p2


@dataclass(frozen=True)
class SpecTree:
    """Canonical DFS-preorder speculative verification tree (`T <= 12`, `max_stack <= 2`)."""

    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    child_counts: tuple[int, ...]
    children: tuple[tuple[int, ...], ...]
    tree_mask: tuple[int, ...]
    max_stack: int

    @property
    def size(self) -> int:
        return len(self.tokens)

    def path_to(self, node: int) -> list[int]:
        path: list[int] = []
        cur = int(node)
        while cur != -1:
            path.append(cur)
            cur = self.parents[cur]
        path.reverse()
        return path


def build_dfs_tree(root_tok: int, branches: list[list[int]]) -> SpecTree:
    """Build a canonical DFS-preorder `SpecTree` from root token and distinct non-empty root branches.

    Sorts branches by descending length (visiting smaller subtrees last) so DFS
    checkpoint stack depth stays bounded by `max_stack <= 1` for 2-branch trees.
    """
    # Deduplicate branches by shared prefixes cleanly while preserving descending length order
    clean_br = [list(b) for b in branches if b]
    clean_br.sort(key=len, reverse=True)

    # Build trie first so overlapping branch prefixes merge automatically
    trie_toks: list[int] = [int(root_tok)]
    trie_children: list[list[int]] = [[]]
    for br in clean_br:
        cur = 0
        for tok in br:
            t_int = int(tok)
            nxt = next((c for c in trie_children[cur] if trie_toks[c] == t_int), None)
            if nxt is None:
                nxt = len(trie_toks)
                trie_toks.append(t_int)
                trie_children.append([])
                trie_children[cur].append(nxt)
            cur = nxt

    # Re-index into strict DFS preorder (larger subtrees first -> minimal DFS stack)
    sub_size = [1] * len(trie_toks)
    for u in range(len(trie_toks) - 1, -1, -1):
        sub_size[u] = 1 + sum(sub_size[c] for c in trie_children[u])
    for u in range(len(trie_toks)):
        trie_children[u].sort(key=lambda c: sub_size[c], reverse=True)

    tokens: list[int] = []
    parents: list[int] = []
    children_dfs: list[list[int]] = []

    def _visit(u: int, par_dfs: int) -> None:
        my_id = len(tokens)
        tokens.append(trie_toks[u])
        parents.append(par_dfs)
        children_dfs.append([])
        if par_dfs >= 0:
            children_dfs[par_dfs].append(my_id)
        for c in trie_children[u]:
            _visit(c, my_id)

    _visit(0, -1)
    t = len(tokens)
    child_counts = tuple(len(ch) for ch in children_dfs)
    masks: list[int] = []
    for u in range(t):
        m = 0
        cur = u
        while cur != -1:
            m |= 1 << cur
            cur = parents[cur]
        masks.append(m)

    # Exact DFS stack depth required by `_gdp_tree_step_delta_kernel`
    rem = list(child_counts)
    sp = 0
    max_sp = 0
    prev = -1
    for node in range(t):
        if node > 0:
            par = parents[node]
            if par != prev:
                rem[par] -= 1
                if rem[par] == 0:
                    sp -= 1
            else:
                rem[par] -= 1
                if rem[par] > 0:
                    sp += 1
                    if sp > max_sp:
                        max_sp = sp
        prev = node

    return SpecTree(
        tokens=tuple(tokens),
        parents=tuple(parents),
        child_counts=child_counts,
        children=tuple(tuple(ch) for ch in children_dfs),
        tree_mask=tuple(masks),
        max_stack=max(1, max_sp),
    )


def verify_tree_greedy(
    tree: SpecTree,
    target_winners: list[int],
) -> tuple[list[int], list[int]]:
    """Bit-exact greedy tree verification returning `(produced_tokens, accepted_path_nodes)`."""
    path = [0]
    produced: list[int] = []
    cur = 0
    while True:
        win = int(target_winners[cur])
        matched_child = next(
            (c for c in tree.children[cur] if tree.tokens[c] == win),
            None,
        )
        if matched_child is None:
            produced.append(win)
            return produced, path
        produced.append(win)
        path.append(matched_child)
        cur = matched_child


def verify_tree_sampled(
    tree: SpecTree,
    target_probs: np.ndarray,
    *,
    draft_q_by_node: dict[int, np.ndarray] | None = None,
    node_is_det: dict[int, bool] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[int]]:
    """Lossless `temp > 0` tree verification (Adaptive Method A Det-Top-m + Method B Without-Repl).

    - When a node's children are deterministic (or `sum_{c in C} q(c) >= 0.85`): uses
      Deterministic Top-m sequential rejection with exact acceptance `sum_{c in C} p(c)`
      and exact residual `p(x) * 1_{x not in C}`.
    - Otherwise (stochastic without-replacement children drawn from `q`): uses sequential
      without-replacement residual coupling (`p_next = norm((p - q_j)_+)`, zeroing rejected
      `c_j` from `q`), preserving 100% of out-of-shortlist target mass `p(V \\ S)`.
    """
    gen = rng if rng is not None else np.random.default_rng()
    path = [0]
    produced: list[int] = []
    cur = 0
    v_size = int(target_probs.shape[-1])
    while True:
        p_cur = np.asarray(target_probs[cur], dtype=np.float64).copy()
        p_sum = float(p_cur.sum())
        if p_sum > 0.0:
            p_cur /= p_sum
        ch_nodes = tree.children[cur]
        if not ch_nodes:
            u = float(gen.random())
            pick = min(v_size - 1, int(np.searchsorted(np.cumsum(p_cur), u, side="right")))
            produced.append(pick)
            return produced, path

        q_vec = draft_q_by_node.get(cur) if draft_q_by_node else None
        is_det = (node_is_det.get(cur, True) if node_is_det else True) or (q_vec is None)
        if is_det:
            # Method A: Deterministic Top-m sequential rejection (single uniform exact partition)
            u = float(gen.random())
            cum = 0.0
            accepted_node: int | None = None
            for cn in ch_nodes:
                tok_c = tree.tokens[cn]
                cum += float(p_cur[tok_c])
                if u < cum:
                    accepted_node = cn
                    break
            if accepted_node is not None:
                produced.append(tree.tokens[accepted_node])
                path.append(accepted_node)
                cur = accepted_node
                continue
            for cn in ch_nodes:
                p_cur[tree.tokens[cn]] = 0.0
            rem_s = float(p_cur.sum())
            if rem_s > 1e-15:
                p_cur /= rem_s
            else:
                p_cur = np.asarray(target_probs[cur], dtype=np.float64)
                p_cur /= max(float(p_cur.sum()), 1e-15)
            u_res = float(gen.random())
            pick = min(v_size - 1, int(np.searchsorted(np.cumsum(p_cur), u_res, side="right")))
            produced.append(pick)
            return produced, path

        # Method B: Without-Replacement Sequential Residual Rejection
        q_cur = np.asarray(q_vec, dtype=np.float64).copy()
        accepted_node = None
        for cn in ch_nodes:
            tok_c = tree.tokens[cn]
            q_s = float(q_cur.sum())
            if q_s <= 1e-15:
                break
            q_j = q_cur / q_s
            qv = float(q_j[tok_c])
            pv = float(p_cur[tok_c])
            alpha = min(1.0, pv / qv) if qv > 0.0 else 0.0
            if float(gen.random()) < alpha:
                accepted_node = cn
                break
            diff = np.maximum(0.0, p_cur - q_j)
            d_s = float(diff.sum())
            if d_s > 1e-15:
                p_cur = diff / d_s
            q_cur[tok_c] = 0.0
        if accepted_node is not None:
            produced.append(tree.tokens[accepted_node])
            path.append(accepted_node)
            cur = accepted_node
            continue
        u_res = float(gen.random())
        pick = min(v_size - 1, int(np.searchsorted(np.cumsum(p_cur), u_res, side="right")))
        produced.append(pick)
        return produced, path


def verify_tree_sampled_sparse(
    tree: SpecTree,
    p_ids_all: np.ndarray,
    p_probs_all: np.ndarray,
    p_cnts: list[int] | np.ndarray,
    q_by_node: dict[int, tuple[np.ndarray, np.ndarray]],
    child_order_by_node: dict[int, list[int]],
    sample_toks: list[int] | np.ndarray,
    draw_u: Callable[[], float],
    det_nodes: set[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Exact SpecInfer Theorem 1 without-replacement tree verification on sparse top-K rows.

    Supports mixed stochastic + deterministic children via optional `det_nodes` (each node
    in `det_nodes` is tested as a deterministic singleton `delta_{tok}` against the current
    residual distribution `p_map`), preserving the exact target distribution `P(x) = p(x)`
    for every token in the full vocabulary with zero dense `[V]` allocation (`< 5 us` on CPU).
    """
    path = [0]
    produced: list[int] = []
    cur = 0
    while True:
        ch_order = child_order_by_node.get(cur)
        if not ch_order:
            # Leaf node: draw exact bonus token from target distribution p_cur
            pc = int(p_cnts[cur])
            if pc <= 0:
                produced.append(int(sample_toks[cur]))
                return produced, path
            u_fin = min(max(float(draw_u()), 0.0), 0.99999994)
            p_ids = p_ids_all[cur]
            p_prs = p_probs_all[cur]
            acc = 0.0
            pick = int(p_ids[pc - 1])
            for i in range(pc):
                acc += float(p_prs[i])
                if acc > u_fin:
                    pick = int(p_ids[i])
                    break
            produced.append(pick)
            return produced, path

        pc = int(p_cnts[cur])
        p_ids = p_ids_all[cur]
        p_prs = p_probs_all[cur]
        p_map: dict[int, float] = {}
        for i in range(pc):
            pr = float(p_prs[i])
            if pr > 0.0:
                tid = int(p_ids[i])
                p_map[tid] = p_map.get(tid, 0.0) + pr
        p_sum = sum(p_map.values())
        if p_sum > 0.0:
            inv_p = 1.0 / p_sum
            for tid in p_map:
                p_map[tid] *= inv_p

        q_pair = q_by_node.get(cur)
        if q_pair is None:
            # Deterministic children (e.g. lookup branch): exact sequential rejection
            accepted_node: int | None = None
            for cn in ch_order:
                tok_c = int(tree.tokens[cn])
                pv = p_map.get(tok_c, 0.0)
                if pv > 0.0 and (pv >= 1.0 or float(draw_u()) < pv):
                    accepted_node = cn
                    break
                if tok_c in p_map:
                    del p_map[tok_c]
                    rem = sum(p_map.values())
                    if rem > 1e-15:
                        inv_r = 1.0 / rem
                        for tid in p_map:
                            p_map[tid] *= inv_r
                    else:
                        p_map.clear()
                        break
            if accepted_node is not None:
                produced.append(int(tree.tokens[accepted_node]))
                path.append(accepted_node)
                cur = accepted_node
                continue
        else:
            q_ids_n, q_prs_n = q_pair
            q_rem: dict[int, float] = {}
            for iq in range(int(q_ids_n.size)):
                qv = float(q_prs_n[iq])
                if qv > 0.0:
                    tid = int(q_ids_n[iq])
                    q_rem[tid] = q_rem.get(tid, 0.0) + qv
            accepted_node = None
            for cn in ch_order:
                tok_c = int(tree.tokens[cn])
                if det_nodes is not None and cn in det_nodes:
                    # Deterministic singleton draft child tested against current residual `p_map`:
                    # accept with prob `p_map[tok_c]`, else zero `tok_c` and renormalize (exact!).
                    pv = p_map.get(tok_c, 0.0)
                    if pv > 0.0 and (pv >= 1.0 or float(draw_u()) < pv):
                        accepted_node = cn
                        break
                    if tok_c in p_map:
                        del p_map[tok_c]
                        rem = sum(p_map.values())
                        if rem > 1e-15:
                            inv_r = 1.0 / rem
                            for tid in p_map:
                                p_map[tid] *= inv_r
                        else:
                            p_map.clear()
                            break
                    q_rem.pop(tok_c, None)
                    continue
                q_s = sum(q_rem.values())
                if q_s <= 1e-15:
                    break
                inv_qs = 1.0 / q_s
                qv = q_rem.get(tok_c, 0.0) * inv_qs
                pv = p_map.get(tok_c, 0.0)
                if qv > 0.0 and (pv >= qv or float(draw_u()) * qv < pv):
                    accepted_node = cn
                    break
                # Exact residual update: p_cur <- norm(max(0, p_cur - q_r)), remove tok_c from q_rem
                new_p: dict[int, float] = {}
                tot_r = 0.0
                for tid, p_val in p_map.items():
                    q_val = q_rem.get(tid, 0.0) * inv_qs
                    rv = p_val - q_val
                    if rv > 0.0:
                        new_p[tid] = rv
                        tot_r += rv
                if tot_r > 1e-15:
                    inv_tr = 1.0 / tot_r
                    for tid in new_p:
                        new_p[tid] *= inv_tr
                    p_map = new_p
                q_rem.pop(tok_c, None)
            if accepted_node is not None:
                produced.append(int(tree.tokens[accepted_node]))
                path.append(accepted_node)
                cur = accepted_node
                continue

        # All children rejected: sample exact residual token from p_map
        if not p_map:
            produced.append(int(sample_toks[cur]))
            return produced, path
        items = sorted(p_map.items())
        tot_w = sum(w for _, w in items)
        u_tgt = min(max(float(draw_u()), 0.0), 0.99999994) * tot_w
        acc = 0.0
        pick = items[-1][0]
        for tid, w in items:
            acc += w
            if acc > u_tgt:
                pick = tid
                break
        produced.append(pick)
        return produced, path


def short_match_gate(
    logits_1d: mx.array,
    cand_idx: int,
    *,
    temp: float = 0.0,
    top_r: int = 3,
    prob_threshold: float = 0.25,
) -> mx.array:
    """Deterministic MTP-1 gate: accept `cand_idx` if top-1 (greedy) or top-`top_r` with prob >= `prob_threshold`."""
    lg = logits_1d.astype(mx.float32)
    top1 = mx.argmax(lg)
    c_idx = mx.array(cand_idx, dtype=top1.dtype)
    is_top1 = top1 == c_idx
    sampling = temp > 0.0 and 2.0**-126 <= temp <= 2.0**126
    if top_r <= 1 and not sampling:
        return is_top1
    inv_t = (1.0 / float(temp)) if sampling else 1.0
    scaled = lg * inv_t if inv_t != 1.0 else lg
    cand_val = scaled[cand_idx]
    rank_gt = mx.sum((scaled > cand_val).astype(mx.int32))
    cand_prob = mx.exp(cand_val - mx.logsumexp(scaled))
    if sampling:
        return (rank_gt < top_r) & (cand_prob >= prob_threshold)
    return is_top1 | ((rank_gt < top_r) & (cand_prob >= prob_threshold))


class AdaptiveDraftDepth:
    """Adapt learned MTP draft depth (1..4) from rolling cycle throughput with hysteresis."""

    def __init__(
        self,
        initial: int = 3,
        *,
        min_depth: int = 1,
        max_depth: int = 4,
        prefer_depth: int = 3,
        hold_steps: int = 4,
        reprobe_interval: int = 24,
        hysteresis: float = 0.06,
        alpha: float = 0.25,
    ) -> None:
        self.min_depth = max(1, int(min_depth))
        self.max_depth = max(self.min_depth, int(max_depth))
        self.prefer_depth = max(self.min_depth, min(self.max_depth, int(prefer_depth)))
        self.hold_steps = max(1, int(hold_steps))
        self.reprobe_interval = max(self.hold_steps, int(reprobe_interval))
        self.hysteresis = float(hysteresis)
        self.alpha = float(alpha)

        self.depth = max(self.min_depth, min(self.max_depth, int(initial)))
        self._ema_emit: dict[int, float] = {}
        self._ema_time: dict[int, float] = {}
        self._ema_acc: dict[int, float] = {}
        self._samples: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self._failed_acc: dict[int, float] = {}
        self._total_steps = 0
        self._steps_at_depth = 0
        self._probe_from: int | None = None

    def throughput(self, depth: int) -> float | None:
        if self._samples.get(depth, 0) <= 0:
            return None
        return self._ema_emit[depth] / max(self._ema_time[depth], 1e-9)

    def _switch_margin(self, src: int, dst: int) -> float:
        if src == self.prefer_depth and dst != self.prefer_depth:
            return self.hysteresis + 0.02
        if dst == self.prefer_depth and src != self.prefer_depth:
            return max(0.02, self.hysteresis - 0.02)
        return self.hysteresis

    def _start_probe(self, cand: int) -> None:
        self._probe_from = self.depth
        # Reset stale measurement on re-probe so a regime shift is evaluated cleanly.
        self._samples[cand] = 0
        self.depth = cand
        self._steps_at_depth = 0

    def record(self, depth: int, n_match: int, emitted: int, cycle_s: float) -> int:
        """Record one completed learned-drafter cycle and return the next depth."""
        d = int(depth)
        if d != self.depth or d < self.min_depth or d > self.max_depth:
            return self.depth
        dt = max(float(cycle_s), 1e-6)
        acc = max(0.0, min(1.0, float(n_match) / float(d)))
        em = float(max(1, emitted))

        self._total_steps += 1
        self._steps_at_depth += 1
        self._last_seen[d] = self._total_steps
        prev_n = self._samples.get(d, 0)
        if prev_n == 0:
            self._ema_emit[d] = em
            self._ema_time[d] = dt
            self._ema_acc[d] = acc
        else:
            a = self.alpha
            self._ema_emit[d] = (1.0 - a) * self._ema_emit[d] + a * em
            self._ema_time[d] = (1.0 - a) * self._ema_time[d] + a * dt
            self._ema_acc[d] = (1.0 - a) * self._ema_acc[d] + a * acc
        self._samples[d] = prev_n + 1

        if self._steps_at_depth < self.hold_steps:
            return self.depth

        cur_tps = self.throughput(d)
        assert cur_tps is not None
        cur_acc = self._ema_acc[d]

        # Finish an active probe: keep candidate only if it beats the prior depth by margin.
        if self._probe_from is not None:
            origin = self._probe_from
            self._probe_from = None
            origin_tps = self.throughput(origin)
            if origin_tps is not None and cur_tps < origin_tps * (1.0 + self._switch_margin(origin, d)):
                self._failed_acc[d] = self._ema_acc.get(origin, cur_acc)
                self.depth = origin
                self._steps_at_depth = 0
                return self.depth
            self._failed_acc.pop(d, None)

        # Downward pressure on low acceptance (avoids wasted draft + verification rows).
        if d > self.min_depth and cur_acc < 0.35:
            cand = d - 1
            cand_tps = self.throughput(cand)
            failed_at = self._failed_acc.get(cand)
            regime_shifted = failed_at is None or (failed_at - cur_acc) >= 0.25
            cooldown = self.hold_steps * 2 if (cur_acc < 0.20 and regime_shifted) else self.reprobe_interval
            stale = (self._total_steps - self._last_seen.get(cand, -self.reprobe_interval)) >= cooldown
            if cand_tps is None or stale:
                self._start_probe(cand)
                return self.depth
            if cand_tps > cur_tps * (1.0 + self._switch_margin(d, cand)):
                self.depth = cand
                self._steps_at_depth = 0
                return self.depth

        # Upward pressure on high acceptance (captures longer repetitive runs).
        if d < self.max_depth and cur_acc >= 0.78:
            cand = d + 1
            cand_tps = self.throughput(cand)
            failed_at = self._failed_acc.get(cand)
            regime_shifted = failed_at is None or (cur_acc - failed_at) >= 0.25
            cooldown = self.hold_steps * 2 if (cur_acc >= 0.85 and regime_shifted) else self.reprobe_interval
            stale = (self._total_steps - self._last_seen.get(cand, -self.reprobe_interval)) >= cooldown
            if cand_tps is None or stale:
                self._start_probe(cand)
                return self.depth
            if cand_tps > cur_tps * (1.0 + self._switch_margin(d, cand)):
                self.depth = cand
                self._steps_at_depth = 0
                return self.depth

        # Opportunistic switch to a fresh neighbor with clearly higher measured throughput.
        for cand in (d - 1, d + 1):
            if cand < self.min_depth or cand > self.max_depth:
                continue
            cand_tps = self.throughput(cand)
            if cand_tps is not None and (self._total_steps - self._last_seen.get(cand, 0)) < self.reprobe_interval:
                if cand_tps > cur_tps * (1.0 + self._switch_margin(d, cand)):
                    self.depth = cand
                    self._steps_at_depth = 0
                    return self.depth

        return self.depth


def sparse_topk_probs(logits: mx.array, temp: float, top_p: float, top_k: int) -> tuple[mx.array, mx.array]:
    """Return sparse `(top_idx[..., K], top_probs[..., K])` without allocating a full-vocab array."""
    logits = logits.astype(mx.float32)
    vocab = int(logits.shape[-1])
    ordered = False
    if 0 < top_k < vocab:
        top_idx = block_topk_indices(logits, top_k)
        if top_idx is None:
            top_idx = mx.argpartition(-logits, top_k, axis=-1)[..., :top_k]
        else:
            ordered = True
        top_vals = mx.take_along_axis(logits, top_idx, axis=-1)
    else:
        top_idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.uint32), logits.shape)
        top_vals = logits
    if not ordered and 0.0 < top_p < 1.0:
        sub_ord = mx.argsort(-top_vals, axis=-1)
        top_idx = mx.take_along_axis(top_idx, sub_ord, axis=-1)
        top_vals = mx.take_along_axis(top_vals, sub_ord, axis=-1)
    top_vals = top_vals - mx.max(top_vals, axis=-1, keepdims=True)
    top_probs = _temp_softmax(top_vals, temp)
    if 0.0 < top_p < 1.0:
        kept = mx.where(mx.cumsum(top_probs, axis=-1, inclusive=False) <= top_p, top_probs, 0.0)
        top_probs = kept / mx.sum(kept, axis=-1, keepdims=True)
    return top_idx, top_probs


def verify_sampled_sparse(
    proposals: mx.array,
    q_idxs: mx.array,
    q_probs: mx.array,
    p_idxs: mx.array,
    p_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification on sparse top-K distributions (zero full-vocab allocation)."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    u_final_mx = mx.random.uniform(shape=(), key=final_key)
    mx.eval(proposals, q_idxs, q_probs, p_idxs, p_probs, u_arr, u_final_mx)
    props = [int(x) for x in proposals.tolist()]
    qi_np = np.asarray(q_idxs, dtype=np.int64)
    qp_np = np.asarray(q_probs, dtype=np.float64)
    pi_np = np.asarray(p_idxs, dtype=np.int64)
    pp_np = np.asarray(p_probs, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)
    u_final = float(u_final_mx.item())

    n = 0
    for j in range(k):
        tok = props[j]
        pm = pp_np[j, pi_np[j] == tok]
        qm = qp_np[j, qi_np[j] == tok]
        pv = float(pm.sum()) if pm.size else 0.0
        qv = float(qm.sum()) if qm.size else 0.0
        if qv > 0.0 and (pv >= qv or us[j] * qv < pv):
            n += 1
        else:
            break

    p_map: dict[int, float] = {}
    for idx_v, pr_v in zip(pi_np[n], pp_np[n]):
        if pr_v > 0.0:
            p_map[int(idx_v)] = p_map.get(int(idx_v), 0.0) + float(pr_v)
    if n < k:
        q_map: dict[int, float] = {}
        for idx_v, qr_v in zip(qi_np[n], qp_np[n]):
            if qr_v > 0.0:
                q_map[int(idx_v)] = q_map.get(int(idx_v), 0.0) + float(qr_v)
        res = {tid: pv - q_map.get(tid, 0.0) for tid, pv in p_map.items() if pv > q_map.get(tid, 0.0)}
        cand = res if res else p_map
    else:
        cand = p_map
    if not cand:
        cand = {int(pi_np[n, 0]): 1.0}
    ids_c = sorted(cand.keys())
    w_c = np.array([cand[tid] for tid in ids_c], dtype=np.float64)
    w_c /= w_c.sum()
    pick = int(np.searchsorted(np.cumsum(w_c), u_final, side="right"))
    pick = min(pick, len(ids_c) - 1)
    return props[:n] + [ids_c[pick]], n


def verify_sampled_sparse_q(
    proposals: mx.array,
    q_idxs: mx.array,
    q_probs: mx.array,
    p_dense: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification with sparse proposal `q` (`[K, top_k]`) and dense target `p` (`[K+1, V]`)."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    p_at = mx.take_along_axis(p_dense[:k], proposals[:, None], axis=-1).squeeze(-1) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    mx.eval(proposals, q_idxs, q_probs, p_at, u_arr)
    props = [int(x) for x in proposals.tolist()]
    qi_np = np.asarray(q_idxs, dtype=np.int64)
    qp_np = np.asarray(q_probs, dtype=np.float64)
    pa_np = np.asarray(p_at, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)

    n = 0
    for j in range(k):
        tok = props[j]
        qm = qp_np[j, qi_np[j] == tok]
        qv = float(qm.sum()) if qm.size else 0.0
        pv = float(pa_np[j])
        if qv > 0.0 and (pv >= qv or us[j] * qv < pv):
            n += 1
        else:
            break

    p_row = p_dense[n].astype(mx.float32)
    if n < k:
        q_row = mx.zeros_like(p_row)
        q_row = mx.put_along_axis(q_row, q_idxs[n].astype(mx.int32), q_probs[n].astype(mx.float32), axis=-1)
        res = mx.maximum(p_row - q_row, 0.0)
        z = mx.sum(res)
        bonus_probs = mx.where(z > 0.0, res / mx.maximum(z, 1e-30), p_row)
    else:
        bonus_probs = p_row
    bonus = int(draw_token(bonus_probs, final_key).item())
    return props[:n] + [bonus], n


def verify_deterministic_sparse(
    proposals: mx.array,
    p_idxs: mx.array,
    p_probs: mx.array,
    *,
    key: mx.array | None = None,
) -> tuple[list[int], int]:
    """Exact rejection-sampling verification for deterministic proposals on sparse top-K distributions."""
    k = int(proposals.shape[0])
    accept_key, final_key = (None, None) if key is None else mx.random.split(key)
    u_arr = mx.random.uniform(shape=(k,), key=accept_key) if k > 0 else mx.zeros((0,), dtype=mx.float32)
    u_final_mx = mx.random.uniform(shape=(), key=final_key)
    mx.eval(proposals, p_idxs, p_probs, u_arr, u_final_mx)
    props = [int(x) for x in proposals.tolist()]
    pi_np = np.asarray(p_idxs, dtype=np.int64)
    pp_np = np.asarray(p_probs, dtype=np.float64)
    us = np.asarray(u_arr, dtype=np.float64)
    u_final = float(u_final_mx.item())

    n = 0
    for j in range(k):
        tok = props[j]
        row_sum = float(pp_np[j].sum())
        pm = pp_np[j, pi_np[j] == tok]
        pv = (float(pm.sum()) / row_sum) if (pm.size and row_sum > 0.0) else 0.0
        if pv > 0.0 and (pv >= 1.0 or us[j] < pv):
            n += 1
        else:
            break

    p_map: dict[int, float] = {}
    for idx_v, pr_v in zip(pi_np[n], pp_np[n]):
        if pr_v > 0.0:
            p_map[int(idx_v)] = p_map.get(int(idx_v), 0.0) + float(pr_v)
    if n < k:
        res = {tid: pv for tid, pv in p_map.items() if tid != props[n]}
        cand = res if res else p_map
    else:
        cand = p_map
    if not cand:
        cand = {int(pi_np[n, 0]): 1.0}
    ids_c = sorted(cand.keys())
    w_c = np.array([cand[tid] for tid in ids_c], dtype=np.float64)
    w_c /= w_c.sum()
    pick = int(np.searchsorted(np.cumsum(w_c), u_final, side="right"))
    pick = min(pick, len(ids_c) - 1)
    return props[:n] + [ids_c[pick]], n


def sample_next_mx(
    logits: mx.array,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    *,
    key: mx.array | None = None,
) -> int:
    """Sample the next token ID from a single logit vector."""
    lg = logits.astype(mx.float32).reshape(-1)
    if temp <= 0.0:
        tok = mx.argmax(lg)
        mx.eval(tok)
        return int(tok.item())
    if 0 < top_k < lg.shape[-1] and (2.0**-126 <= temp <= 2.0**126):
        ti, tp = sparse_topk_probs(lg, temp, top_p, top_k)
        local = draw_token(tp, key)
        tok = ti[local]
        mx.eval(tok)
        return int(tok.item())
    return int(draw_token(sampling_probs(lg, temp, top_p, top_k), key).item())
