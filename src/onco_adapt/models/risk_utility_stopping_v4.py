"""Gate G6 Risk-Utility Controlled Sequential Conformal Stopping & Dual-Estimand Audit (V4).

Implements V4 Section 8 & tests V4-T24..V4-T30:
- Exact finite-sample class-conditional conformal quantiles (empty / rank > n -> +inf, NEVER fabricated!)
- Exact Tibshirani et al. (2019) per-test-point weighted conformal quantiles + ESS reporting
- Strict path alpha ledger enforcing sum_j alpha_{j,y} <= alpha_y over ALL permissible paths
- Single unified Cost & Utility Oracle with explicit referral cost (c_ref = 0.35 primary + sensitivity
  [0.00, 0.20, 0.35, 0.60]), eliminating V3's c_ref = 0.00 zero-coverage illusion!
- Dual-estimand reporting:
    1. Population wrong-singleton rate: P(decision = 1-y AND decided | Y = y)  [conformal target]
    2. Selective / decided-only error:  P(decision = 1-y | Y = y, decided)     [NA if denom==0]
- Complete matched policy suite: P0a..P0d, P1 (naive negative control), P2 (equal split),
  P3 (prespecified unequal split), P4 (weighted exploratory sensitivity), P5 (predictor-only unc),
  P6 (propagated coherent mask + predictor unc), P8 (dev-utility-optimized sequential conformal / COINS-Vopt),
  Always-Abstain, and Random-Upgrade sanity controls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Finite-Sample & Weighted Conformal Quantiles (V4-T25, V4-T26)
# ---------------------------------------------------------------------------

def class_conditional_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Exact finite-sample split conformal quantile ceil((n+1)*(1-alpha)); returns +inf if empty or rank > n."""
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0 or alpha <= 0.0:
        return float("inf")
    if alpha >= 1.0:
        return float(np.min(arr))
    rank = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    if rank > n:
        return float("inf")
    rank = max(1, rank)
    sorted_scores = np.sort(arr)
    return float(sorted_scores[rank - 1])


def weighted_pointwise_conformal_quantile(
    cal_scores: Sequence[float],
    cal_weights: Sequence[float],
    test_weight: float,
    alpha: float,
) -> float:
    """Exact Tibshirani et al. (2019) weighted quantile with per-test mass w_test / (sum w_i + w_test) at +inf."""
    s = np.asarray(cal_scores, dtype=np.float64)
    w = np.asarray(cal_weights, dtype=np.float64)
    valid = np.isfinite(s) & np.isfinite(w) & (w >= 0.0)
    s, w = s[valid], w[valid]
    if s.size == 0 or not np.isfinite(test_weight) or test_weight < 0.0 or alpha <= 0.0:
        return float("inf")
    denom = float(np.sum(w)) + float(test_weight)
    if denom <= 0.0:
        return float("inf")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    p_sorted = w[order] / denom
    cdf = np.cumsum(p_sorted)
    target = 1.0 - float(alpha)
    idx = int(np.searchsorted(cdf, target - 1e-12, side="left"))
    if idx >= s_sorted.size:
        return float("inf")
    return float(s_sorted[idx])


def effective_sample_size(weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if w.size == 0:
        return 0.0
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return float((s1 * s1) / max(s2, 1e-15))


# ---------------------------------------------------------------------------
# 2. Strict Sequential Path Alpha Ledger (V4-T24)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SequentialAlphaLedger:
    """Enforces sum_j alpha_{j,y} <= alpha_y across all potentially inspected stages."""

    alpha_fn_budget: float
    alpha_fp_budget: float
    stage_alphas_fn: Tuple[float, ...]
    stage_alphas_fp: Tuple[float, ...]
    allow_invalid_negative_control: bool = False

    def __post_init__(self) -> None:
        if len(self.stage_alphas_fn) != len(self.stage_alphas_fp) or len(self.stage_alphas_fn) == 0:
            raise ValueError("stage_alphas_fn and stage_alphas_fp must be non-empty and equal length.")
        if any(a < 0.0 or a > 1.0 for a in self.stage_alphas_fn + self.stage_alphas_fp):
            raise ValueError("Stage alphas must lie in [0, 1].")
        if not self.allow_invalid_negative_control:
            if sum(self.stage_alphas_fn) > self.alpha_fn_budget + 1e-9:
                raise ValueError(
                    f"FN path alpha budget exceeded: sum={sum(self.stage_alphas_fn):.4f} > {self.alpha_fn_budget:.4f}"
                )
            if sum(self.stage_alphas_fp) > self.alpha_fp_budget + 1e-9:
                raise ValueError(
                    f"FP path alpha budget exceeded: sum={sum(self.stage_alphas_fp):.4f} > {self.alpha_fp_budget:.4f}"
                )

    @property
    def is_valid_sequential(self) -> bool:
        return (
            sum(self.stage_alphas_fn) <= self.alpha_fn_budget + 1e-9
            and sum(self.stage_alphas_fp) <= self.alpha_fp_budget + 1e-9
        )


# ---------------------------------------------------------------------------
# 3. Single Unified Cost & Decision Utility Oracle (V4-T29)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UtilityCostOracle:
    """Hypothetical research utility oracle charging every action identically across all policies."""

    c_abbreviated: float = 1.00
    c_delayed_upgrade: float = 0.15
    c_visit_overhead: float = 0.40
    c_referral: float = 0.35
    c_wrong_fn: float = 4.00
    c_wrong_fp: float = 2.00

    def patient_cost_components(
        self,
        y_true: int,
        decision: int,  # 0 = STOP_0, 1 = STOP_1, -1 = ABSTAIN_REFER
        did_upgrade_phase: bool,
        did_defer_visit: bool = False,
        did_clinical_only: bool = False,
    ) -> Dict[str, float]:
        acq_cost = 0.0 if did_clinical_only else self.c_abbreviated
        if did_upgrade_phase:
            acq_cost += self.c_delayed_upgrade
        if did_defer_visit:
            acq_cost += self.c_visit_overhead
        ref_cost = self.c_referral if (decision == -1) else 0.0
        err_cost = 0.0
        if decision == 0 and y_true == 1:
            err_cost = self.c_wrong_fn
        elif decision == 1 and y_true == 0:
            err_cost = self.c_wrong_fp
        return {
            "acquisition_cost": acq_cost,
            "referral_cost": ref_cost,
            "error_cost": err_cost,
            "total_utility_loss": acq_cost + ref_cost + err_cost,
        }


# ---------------------------------------------------------------------------
# 4. Dual-Estimand & Wilson CI Policy Evaluator (V4-T30)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_policy_dual_estimands(
    y_true: Sequence[int],
    decisions: Sequence[int],            # 0, 1, or -1 (ABSTAIN_REFER)
    did_upgrade_phase: Sequence[bool],
    did_defer_visit: Optional[Sequence[bool]] = None,
    did_clinical_only: Optional[Sequence[bool]] = None,
    stage_stopped: Optional[Sequence[str]] = None,
    oracle: UtilityCostOracle = UtilityCostOracle(),
    c_ref_sensitivity: Sequence[float] = (0.00, 0.20, 0.35, 0.60),
) -> Dict[str, object]:
    """Compute exact dual estimands (population wrong-singleton vs decided-only), coverage, and costs."""
    y = np.asarray(y_true, dtype=int)
    dec = np.asarray(decisions, dtype=int)
    upg = np.asarray(did_upgrade_phase, dtype=bool)
    n = int(y.size)
    d_vis = np.zeros(n, dtype=bool) if did_defer_visit is None else np.asarray(did_defer_visit, dtype=bool)
    d_clin = np.zeros(n, dtype=bool) if did_clinical_only is None else np.asarray(did_clinical_only, dtype=bool)

    decided = (dec == 0) | (dec == 1)
    abstained = (dec == -1)

    pos_mask = (y == 1)
    neg_mask = (y == 0)
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    # Population wrong-singleton counts (the exact conformal error target!)
    fn_wrong = int(np.sum(pos_mask & (dec == 0)))
    fp_wrong = int(np.sum(neg_mask & (dec == 1)))

    # Selective / decided-only denominators
    n_pos_decided = int(np.sum(pos_mask & decided))
    n_neg_decided = int(np.sum(neg_mask & decided))
    n_decided = int(decided.sum())
    n_correct_decided = int(np.sum(decided & (dec == y)))

    pop_fn_rate = (fn_wrong / n_pos) if n_pos > 0 else None
    pop_fp_rate = (fp_wrong / n_neg) if n_neg > 0 else None
    sel_fn_rate = (fn_wrong / n_pos_decided) if n_pos_decided > 0 else None
    sel_fp_rate = (fp_wrong / n_neg_decided) if n_neg_decided > 0 else None
    decided_acc = (n_correct_decided / n_decided) if n_decided > 0 else None

    # Per-patient cost under primary oracle + c_ref sensitivity
    acq_costs = np.zeros(n, dtype=np.float64)
    ref_costs = np.zeros(n, dtype=np.float64)
    err_costs = np.zeros(n, dtype=np.float64)
    tot_costs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        c = oracle.patient_cost_components(
            int(y[i]), int(dec[i]), bool(upg[i]), bool(d_vis[i]), bool(d_clin[i])
        )
        acq_costs[i] = c["acquisition_cost"]
        ref_costs[i] = c["referral_cost"]
        err_costs[i] = c["error_cost"]
        tot_costs[i] = c["total_utility_loss"]

    sens_losses: Dict[str, float] = {}
    for cref in c_ref_sensitivity:
        o_tmp = UtilityCostOracle(
            c_abbreviated=oracle.c_abbreviated,
            c_delayed_upgrade=oracle.c_delayed_upgrade,
            c_visit_overhead=oracle.c_visit_overhead,
            c_referral=float(cref),
            c_wrong_fn=oracle.c_wrong_fn,
            c_wrong_fp=oracle.c_wrong_fp,
        )
        s_loss = np.mean(
            [
                o_tmp.patient_cost_components(
                    int(y[i]), int(dec[i]), bool(upg[i]), bool(d_vis[i]), bool(d_clin[i])
                )["total_utility_loss"]
                for i in range(n)
            ]
        )
        sens_losses[f"c_ref_{cref:.2f}"] = float(s_loss)

    stage_counts: Dict[str, int] = {}
    if stage_stopped is not None:
        for st in stage_stopped:
            stage_counts[str(st)] = stage_counts.get(str(st), 0) + 1

    return {
        "n_total": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_decided": n_decided,
        "n_abstained": int(abstained.sum()),
        "n_upgraded_phase": int(upg.sum()),
        "n_deferred_visit": int(d_vis.sum()),
        "coverage_overall": float(n_decided / max(n, 1)),
        "coverage_pos": float(n_pos_decided / n_pos) if n_pos > 0 else None,
        "coverage_neg": float(n_neg_decided / n_neg) if n_neg > 0 else None,
        "abstain_rate": float(abstained.mean()) if n > 0 else 0.0,
        "early_stop_rate": float(np.mean((~upg) & decided)) if n > 0 else 0.0,
        "upgrade_phase_rate": float(upg.mean()) if n > 0 else 0.0,
        "fn_wrong_singleton_count": fn_wrong,
        "pop_fn_wrong_singleton_rate": pop_fn_rate,
        "pop_fn_wilson_ci95": list(wilson_ci(fn_wrong, n_pos)),
        "fp_wrong_singleton_count": fp_wrong,
        "pop_fp_wrong_singleton_rate": pop_fp_rate,
        "pop_fp_wilson_ci95": list(wilson_ci(fp_wrong, n_neg)),
        "selective_fn_rate_decided_only": sel_fn_rate,
        "selective_fn_denom": n_pos_decided,
        "selective_fn_wilson_ci95": list(wilson_ci(fn_wrong, n_pos_decided)),
        "selective_fp_rate_decided_only": sel_fp_rate,
        "selective_fp_denom": n_neg_decided,
        "selective_fp_wilson_ci95": list(wilson_ci(fp_wrong, n_neg_decided)),
        "decided_accuracy": decided_acc,
        "decided_acc_wilson_ci95": list(wilson_ci(n_correct_decided, n_decided)),
        "mean_acquisition_cost": float(acq_costs.mean()) if n > 0 else 0.0,
        "mean_referral_cost": float(ref_costs.mean()) if n > 0 else 0.0,
        "mean_error_cost": float(err_costs.mean()) if n > 0 else 0.0,
        "mean_total_utility_loss": float(tot_costs.mean()) if n > 0 else 0.0,
        "utility_loss_sensitivity": sens_losses,
        "stage_stop_counts": stage_counts,
        "per_patient_total_loss": tot_costs.tolist(),
    }


# ---------------------------------------------------------------------------
# 5. Stagewise Nonconformity Scores & Two-Stage Sequential Conformal Controller
# ---------------------------------------------------------------------------

def compute_uncertainty_scaled_nonconformity(
    probs: np.ndarray,
    unc_scale: Optional[np.ndarray] = None,
    tau: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return class-conditional nonconformity scores (s_y0, s_y1).

    For true class y=0: nonconformity of predicting y=0 is p / denom (higher p -> less conforming with y=0).
    For true class y=1: nonconformity of predicting y=1 is (1-p) / denom (lower p -> less conforming with y=1).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if unc_scale is None:
        denom = np.ones_like(p)
    else:
        u = np.maximum(np.asarray(unc_scale, dtype=np.float64), 0.0)
        denom = u + float(tau)
    s0 = p / denom
    s1 = (1.0 - p) / denom
    return s0, s1


def conformal_set_to_action(
    s0: float,
    s1: float,
    q0: float,
    q1: float,
    is_final_stage: bool,
    allow_upgrade: bool = True,
) -> Tuple[int, str, str]:
    """Map raw conformal prediction set C(x) = {y : s_y <= q_y} to operational decision & raw set label.

    Preserves raw conformal set explicitly (`{0}`, `{1}`, `{0,1}`, `empty`) so empty sets are NEVER
    silently labeled covered! Empty sets map operationally to ABSTAIN_REFER (final) or UPGRADE_PHASE (stage 1).
    """
    in0 = (s0 <= q0)
    in1 = (s1 <= q1)
    if in0 and not in1:
        return 0, "STOP_0", "{0}"
    if in1 and not in0:
        return 1, "STOP_1", "{1}"
    raw_set = "{0,1}" if (in0 and in1) else "empty"
    if not is_final_stage and allow_upgrade:
        return -2, "UPGRADE_PHASE", raw_set
    return -1, "ABSTAIN_REFER", raw_set


@dataclass
class TwoStageConformalThresholds:
    q1_y0: float
    q1_y1: float
    q2_y0: float
    q2_y1: float
    n_cal_y0: int
    n_cal_y1: int
    ledger: SequentialAlphaLedger
    tau: float = 0.05
    voi_upgrade_max_cost_gap: Optional[float] = None  # optional dev-fitted VOI gate (strictly uses stage-1 info!)


def fit_two_stage_conformal_controller(
    y_cal: np.ndarray,
    p_stage1_cal: np.ndarray,
    p_stage2_cal: np.ndarray,
    ledger: SequentialAlphaLedger,
    unc1_cal: Optional[np.ndarray] = None,
    unc2_cal: Optional[np.ndarray] = None,
    tau: float = 0.05,
    voi_upgrade_max_cost_gap: Optional[float] = None,
) -> TwoStageConformalThresholds:
    """Calibrate stage-1 (early-only) and stage-2 (authorized full-phase) quantiles strictly on calibration."""
    y = np.asarray(y_cal, dtype=int)
    s1_0, s1_1 = compute_uncertainty_scaled_nonconformity(p_stage1_cal, unc1_cal, tau=tau)
    s2_0, s2_1 = compute_uncertainty_scaled_nonconformity(p_stage2_cal, unc2_cal, tau=tau)

    m0 = (y == 0)
    m1 = (y == 1)
    # Note: FN error occurs when Y=1 and y=1 is excluded from C(x) -> controlled by alpha_fn on Y=1 scores!
    # FP error occurs when Y=0 and y=0 is excluded from C(x) -> controlled by alpha_fp on Y=0 scores!
    q1_y0 = class_conditional_conformal_quantile(s1_0[m0], ledger.stage_alphas_fp[0])
    q1_y1 = class_conditional_conformal_quantile(s1_1[m1], ledger.stage_alphas_fn[0])
    q2_y0 = class_conditional_conformal_quantile(s2_0[m0], ledger.stage_alphas_fp[1])
    q2_y1 = class_conditional_conformal_quantile(s2_1[m1], ledger.stage_alphas_fn[1])
    return TwoStageConformalThresholds(
        q1_y0=q1_y0,
        q1_y1=q1_y1,
        q2_y0=q2_y0,
        q2_y1=q2_y1,
        n_cal_y0=int(m0.sum()),
        n_cal_y1=int(m1.sum()),
        ledger=ledger,
        tau=float(tau),
        voi_upgrade_max_cost_gap=voi_upgrade_max_cost_gap,
    )


def run_two_stage_conformal_policy(
    thresh: TwoStageConformalThresholds,
    p_stage1: np.ndarray,
    p_stage2_provider,
    unc1: Optional[np.ndarray] = None,
    unc2_provider=None,
    voi_benefit_stage1: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Strictly causal two-stage policy execution: NEVER calls `p_stage2_provider(i)` unless UPGRADE_PHASE logged!

    `p_stage2_provider` is a callable `(i: int) -> float` so tests (V4-T28) can prove that early-stopped
    or stage-1-abstained patients NEVER read stage-2 predictions or late-phase pixels!
    """
    n = int(len(p_stage1))
    s1_0, s1_1 = compute_uncertainty_scaled_nonconformity(p_stage1, unc1, tau=thresh.tau)

    decisions = np.full(n, -1, dtype=int)
    did_upgrade = np.zeros(n, dtype=bool)
    stage_stopped: List[str] = []
    raw_sets_stage1: List[str] = []
    raw_sets_final: List[str] = []
    stage2_access_indices: List[int] = []

    for i in range(n):
        allow_upg = True
        # Optional strictly causal Stage-1 VOI gate (V4 Section 8.3): if predicted upgrade value is negative
        # (using ONLY Stage-1 features/predictions), refer immediately instead of wasting delayed acquisition!
        if (
            thresh.voi_upgrade_max_cost_gap is not None
            and voi_benefit_stage1 is not None
            and float(voi_benefit_stage1[i]) < float(thresh.voi_upgrade_max_cost_gap)
        ):
            allow_upg = False

        dec1, act1, rset1 = conformal_set_to_action(
            float(s1_0[i]), float(s1_1[i]), thresh.q1_y0, thresh.q1_y1, is_final_stage=False, allow_upgrade=allow_upg
        )
        raw_sets_stage1.append(rset1)
        if act1 in ("STOP_0", "STOP_1"):
            decisions[i] = dec1
            stage_stopped.append(f"stage1_early_{act1}")
            raw_sets_final.append(rset1)
            continue
        if act1 == "ABSTAIN_REFER":
            decisions[i] = -1
            stage_stopped.append("stage1_early_ABSTAIN_REFER")
            raw_sets_final.append(rset1)
            continue

        # Action == UPGRADE_PHASE -> ONLY NOW unlock stage-2 authorized prediction!
        did_upgrade[i] = True
        stage2_access_indices.append(i)
        p2_i = float(p_stage2_provider(i))
        u2_i = float(unc2_provider(i)) if unc2_provider is not None else None
        s2_0_i, s2_1_i = compute_uncertainty_scaled_nonconformity(
            np.array([p2_i]), np.array([u2_i]) if u2_i is not None else None, tau=thresh.tau
        )
        dec2, act2, rset2 = conformal_set_to_action(
            float(s2_0_i[0]), float(s2_1_i[0]), thresh.q2_y0, thresh.q2_y1, is_final_stage=True, allow_upgrade=False
        )
        decisions[i] = dec2
        stage_stopped.append(f"stage2_full_{act2}")
        raw_sets_final.append(rset2)

    return {
        "decisions": decisions,
        "did_upgrade_phase": did_upgrade,
        "stage_stopped": stage_stopped,
        "raw_sets_stage1": raw_sets_stage1,
        "raw_sets_final": raw_sets_final,
        "stage2_access_indices": stage2_access_indices,
    }


def run_pointwise_weighted_two_stage_sensitivity(
    y_cal: np.ndarray,
    p1_cal: np.ndarray,
    p2_cal: np.ndarray,
    w_cal: np.ndarray,
    p1_test: np.ndarray,
    p2_test_provider,
    w_test: np.ndarray,
    ledger: SequentialAlphaLedger,
) -> Dict[str, object]:
    """Exploratory P4 pointwise-weighted covariate-shift sensitivity (strictly stage-1 weights ONLY!)."""
    y_c = np.asarray(y_cal, dtype=int)
    m0, m1 = (y_c == 0), (y_c == 1)
    s1_c0, s1_c1 = compute_uncertainty_scaled_nonconformity(p1_cal)
    s2_c0, s2_c1 = compute_uncertainty_scaled_nonconformity(p2_cal)
    s1_t0, s1_t1 = compute_uncertainty_scaled_nonconformity(p1_test)

    n = int(len(p1_test))
    decisions = np.full(n, -1, dtype=int)
    did_upgrade = np.zeros(n, dtype=bool)
    stage_stopped: List[str] = []
    n_inf_q1 = 0
    n_inf_q2 = 0

    for i in range(n):
        wi = float(w_test[i])
        q1_0 = weighted_pointwise_conformal_quantile(s1_c0[m0], w_cal[m0], wi, ledger.stage_alphas_fp[0])
        q1_1 = weighted_pointwise_conformal_quantile(s1_c1[m1], w_cal[m1], wi, ledger.stage_alphas_fn[0])
        if not (np.isfinite(q1_0) and np.isfinite(q1_1)):
            n_inf_q1 += 1
        dec1, act1, _ = conformal_set_to_action(float(s1_t0[i]), float(s1_t1[i]), q1_0, q1_1, is_final_stage=False)
        if act1 in ("STOP_0", "STOP_1"):
            decisions[i] = dec1
            stage_stopped.append(f"stage1_early_{act1}")
            continue
        did_upgrade[i] = True
        p2_i = float(p2_test_provider(i))
        s2_0_i, s2_1_i = compute_uncertainty_scaled_nonconformity(np.array([p2_i]))
        q2_0 = weighted_pointwise_conformal_quantile(s2_c0[m0], w_cal[m0], wi, ledger.stage_alphas_fp[1])
        q2_1 = weighted_pointwise_conformal_quantile(s2_c1[m1], w_cal[m1], wi, ledger.stage_alphas_fn[1])
        if not (np.isfinite(q2_0) and np.isfinite(q2_1)):
            n_inf_q2 += 1
        dec2, act2, _ = conformal_set_to_action(float(s2_0_i[0]), float(s2_1_i[0]), q2_0, q2_1, is_final_stage=True)
        decisions[i] = dec2
        stage_stopped.append(f"stage2_full_{act2}")

    return {
        "decisions": decisions,
        "did_upgrade_phase": did_upgrade,
        "stage_stopped": stage_stopped,
        "ess_y0": effective_sample_size(w_cal[m0]),
        "ess_y1": effective_sample_size(w_cal[m1]),
        "cal_weight_range": [float(np.min(w_cal)), float(np.max(w_cal))],
        "test_weight_range": [float(np.min(w_test)), float(np.max(w_test))],
        "inf_quantile_rate_stage1": float(n_inf_q1 / max(n, 1)),
        "inf_quantile_rate_stage2": float(n_inf_q2 / max(n, 1)),
    }


def optimize_vopt_coins_policy_on_val(
    y_val: np.ndarray,
    p1_val: np.ndarray,
    p2_val: np.ndarray,
    unc1_val: Optional[np.ndarray],
    unc2_val: Optional[np.ndarray],
    alpha_fn_budget: float = 0.12,
    alpha_fp_budget: float = 0.15,
    oracle: UtilityCostOracle = UtilityCostOracle(),
    tau: float = 0.05,
    min_coverage_target: float = 0.30,
) -> Dict[str, object]:
    """Faithful dev-utility-optimized sequential conformal (P8 / COINS-Vopt style) tuned ONLY on val!

    Uses 2-fold internal cross-fitting strictly inside `val` (NEVER touching `calibration` or `test`!)
    to jointly optimize stage-1/stage-2 alpha split fractions and stage-1 VOI upgrade gating under the
    exact utility oracle with explicit referral cost `c_ref`.
    """
    y = np.asarray(y_val, dtype=int)
    n = int(y.size)
    # Deterministic stratified 2-fold split inside val ONLY
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    f_cal = np.concatenate([idx0[0::2], idx1[0::2]])
    f_eval = np.concatenate([idx0[1::2], idx1[1::2]])

    # Stage-1 causal VOI proxy: high stage-1 entropy / proximity to 0.5 implies higher value of delayed phase
    p1_clip = np.clip(p1_val, 1e-6, 1.0 - 1e-6)
    stage1_ent = -(p1_clip * np.log(p1_clip) + (1.0 - p1_clip) * np.log(1.0 - p1_clip))

    grid_fracs = [0.20, 0.33, 0.50, 0.67, 0.80]
    grid_voi = [None, 0.35, 0.50, 0.60]  # min entropy required to justify paying c_delayed_upgrade

    best = None
    for f_fn in grid_fracs:
        for f_fp in grid_fracs:
            ledger = SequentialAlphaLedger(
                alpha_fn_budget=alpha_fn_budget,
                alpha_fp_budget=alpha_fp_budget,
                stage_alphas_fn=(round(alpha_fn_budget * f_fn, 6), round(alpha_fn_budget * (1.0 - f_fn), 6)),
                stage_alphas_fp=(round(alpha_fp_budget * f_fp, 6), round(alpha_fp_budget * (1.0 - f_fp), 6)),
            )
            for voi_th in grid_voi:
                # Cross-fit both halves of val
                losses, covs = [], []
                for cal_i, ev_i in ((f_cal, f_eval), (f_eval, f_cal)):
                    th = fit_two_stage_conformal_controller(
                        y[cal_i],
                        p1_val[cal_i],
                        p2_val[cal_i],
                        ledger,
                        unc1_cal=unc1_val[cal_i] if unc1_val is not None else None,
                        unc2_cal=unc2_val[cal_i] if unc2_val is not None else None,
                        tau=tau,
                        voi_upgrade_max_cost_gap=voi_th,
                    )
                    out = run_two_stage_conformal_policy(
                        th,
                        p1_val[ev_i],
                        p_stage2_provider=lambda k, ev=ev_i: p2_val[ev[k]],
                        unc1=unc1_val[ev_i] if unc1_val is not None else None,
                        unc2_provider=(lambda k, ev=ev_i: unc2_val[ev[k]]) if unc2_val is not None else None,
                        voi_benefit_stage1=stage1_ent[ev_i],
                    )
                    ev = evaluate_policy_dual_estimands(
                        y[ev_i], out["decisions"], out["did_upgrade_phase"], oracle=oracle
                    )
                    losses.append(float(ev["mean_total_utility_loss"]))
                    covs.append(float(ev["coverage_overall"]))
                mean_loss = float(np.mean(losses))
                mean_cov = float(np.mean(covs))
                # Soft penalty if coverage collapses below dev engineering target
                obj = mean_loss + (0.50 * max(0.0, min_coverage_target - mean_cov))
                if best is None or obj < best["objective"]:
                    best = {
                        "objective": obj,
                        "val_cv_loss": mean_loss,
                        "val_cv_coverage": mean_cov,
                        "frac_fn_stage1": f_fn,
                        "frac_fp_stage1": f_fp,
                        "stage_alphas_fn": ledger.stage_alphas_fn,
                        "stage_alphas_fp": ledger.stage_alphas_fp,
                        "voi_entropy_threshold": voi_th,
                        "tau": tau,
                    }
    return best
