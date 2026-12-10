"""Pillar 3: Bi-Level Asymmetric Conformal Optimal Stopping.

Implements distribution-free, finite-sample risk control across two real breast MRI
acquisition hierarchies:
  Level 1 (Intra-Exam): Abbreviated DCE-MRI (pre + early) vs. Full DCE-MRI (+ delayed/SER).
  Level 2 (Inter-Visit): Early stopping at T0/T1 vs. Deferral to T2/T3 vs. Abstention/Referral.

Supports:
- Class-conditional Asymmetric Conformal Risk Control (separate error budgets alpha_fn, alpha_fp).
- Optional Covariate-Shift Importance Weighting (unlabeled likelihood ratio weights w(x))
  for separately reported shift-aware conformal sensitivity experiments.
- Safety invariant: if all modalities/visits are missing, ALWAYS returns ABSTAIN.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class StoppingAction(str, Enum):
    STOP_PREDICT_PCR = "STOP_PREDICT_PCR"
    STOP_PREDICT_NON_PCR = "STOP_PREDICT_NON_PCR"
    UPGRADE_FULL_PHASE = "UPGRADE_FULL_PHASE"
    DEFER_NEXT_VISIT = "DEFER_NEXT_VISIT"
    ABSTAIN_REFER = "ABSTAIN_REFER"


def weighted_conformal_quantile(
    scores: np.ndarray,
    alpha: float,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute finite-sample conformal quantile (standard or covariate-shift weighted).

    Under exchangeability (uniform weights), returns the (ceil((n+1)*(1-alpha))/n)
    empirical quantile, guaranteeing P(score_test <= q_hat) >= 1 - alpha.
    Under covariate shift with importance weights w_i = p_target(x_i) / p_source(x_i),
    follows Tibshirani et al. (2019) weighted conformal quantile.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return 1.0
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    order = np.argsort(scores)
    sorted_scores = scores[order]

    if weights is None:
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        if k > n:
            return float(np.inf)
        return float(sorted_scores[max(0, k - 1)])

    w = np.asarray(weights, dtype=np.float64)[order]
    if np.any(w < 0):
        raise ValueError("Conformal importance weights must be non-negative.")
    # Include conservative test-point weight mass (max calibrated weight)
    w_test = float(np.max(w)) if len(w) > 0 else 1.0
    total_w = float(np.sum(w)) + w_test
    if total_w <= 0.0:
        return float(np.inf)

    cdf = np.cumsum(w) / total_w
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    if idx >= n:
        return float(np.inf)
    return float(sorted_scores[idx])


@dataclass
class AsymmetricConformalCalibration:
    """Fitted class-conditional conformal thresholds for a single (visit, phase) stage."""

    q_non_pcr: float  # Nonconformity quantile for y=0 (controls FP / non-pCR miscoverage)
    q_pcr: float      # Nonconformity quantile for y=1 (controls FN / pCR miscoverage)
    alpha_fn: float
    alpha_fp: float
    n_cal_pos: int
    n_cal_neg: int


class AsymmetricConformalRiskController:
    """Calibrates Mondrian (class-conditional) conformal sets with asymmetric risk bounds.

    Nonconformity score:
        s(x, y=1) = 1 - p(y=1 | x) + beta * unc(x)
        s(x, y=0) = p(y=1 | x)     + beta * unc(x)
    where unc(x) is trajectory epistemic standard deviation from the Mechanistic Neural SDE.
    """

    def __init__(
        self,
        alpha_fn: float = 0.10,
        alpha_fp: float = 0.15,
        uncertainty_weight: float = 0.25,
    ):
        self.alpha_fn = alpha_fn
        self.alpha_fp = alpha_fp
        self.uncertainty_weight = uncertainty_weight
        self.stage_calibrations: Dict[str, AsymmetricConformalCalibration] = {}

    def _scores(self, probs: np.ndarray, unc: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        u = np.zeros_like(p) if unc is None else np.clip(np.asarray(unc, dtype=np.float64), 0.0, 2.0)
        score_y1 = (1.0 - p) + self.uncertainty_weight * u
        score_y0 = p + self.uncertainty_weight * u
        return score_y0, score_y1

    def fit_stage(
        self,
        stage_name: str,
        y_cal: np.ndarray,
        probs_cal: np.ndarray,
        unc_cal: Optional[np.ndarray] = None,
        shift_weights: Optional[np.ndarray] = None,
        alpha_fn_override: Optional[float] = None,
        alpha_fp_override: Optional[float] = None,
    ) -> AsymmetricConformalCalibration:
        """Fit conformal quantiles strictly on dedicated internal calibration split.

        Supports Lan-DeMets / O'Brien-Fleming sequential alpha-spending via per-stage
        alpha_fn_override and alpha_fp_override so sum_k alpha_k <= alpha_total.
        """
        y = np.asarray(y_cal, dtype=np.int64)
        s0, s1 = self._scores(probs_cal, unc_cal)

        a_fn = self.alpha_fn if alpha_fn_override is None else float(alpha_fn_override)
        a_fp = self.alpha_fp if alpha_fp_override is None else float(alpha_fp_override)

        pos_mask = y == 1
        neg_mask = y == 0
        w_pos = None if shift_weights is None else np.asarray(shift_weights)[pos_mask]
        w_neg = None if shift_weights is None else np.asarray(shift_weights)[neg_mask]

        q_pcr = weighted_conformal_quantile(s1[pos_mask], alpha=a_fn, weights=w_pos)
        q_non_pcr = weighted_conformal_quantile(s0[neg_mask], alpha=a_fp, weights=w_neg)

        cal = AsymmetricConformalCalibration(
            q_non_pcr=q_non_pcr,
            q_pcr=q_pcr,
            alpha_fn=a_fn,
            alpha_fp=a_fp,
            n_cal_pos=int(pos_mask.sum()),
            n_cal_neg=int(neg_mask.sum()),
        )
        self.stage_calibrations[stage_name] = cal
        return cal

    def predict_sets(
        self,
        stage_name: str,
        probs: np.ndarray,
        unc: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, ...]]:
        """Return conformal prediction set C(x) subset of {0, 1} for each patient."""
        if stage_name not in self.stage_calibrations:
            raise KeyError(f"Stage '{stage_name}' has not been calibrated.")
        cal = self.stage_calibrations[stage_name]
        s0, s1 = self._scores(probs, unc)

        sets: List[Tuple[int, ...]] = []
        for a0, a1 in zip(s0, s1):
            items = []
            if a0 <= cal.q_non_pcr:
                items.append(0)
            if a1 <= cal.q_pcr:
                items.append(1)
            sets.append(tuple(items))
        return sets


class BiLevelStoppingPolicy:
    """Executes Bi-Level Conformal Optimal Stopping across contrast phases & MRI visits.

    Decision hierarchy for each patient at visit k:
      1. Safety check: if no clinical AND no imaging data observed -> ABSTAIN_REFER.
      2. Evaluate Abbreviated DCE-MRI conformal set C_ab:
         - If |C_ab| == 1 (singleton certified within asymmetric risk budget) -> STOP & CERTIFY!
         - Else if expected conformal value of delayed phase exceeds lambda * phase_cost -> UPGRADE_FULL_PHASE.
      3. Evaluate Full DCE-MRI conformal set C_full:
         - If |C_full| == 1 -> STOP & CERTIFY!
         - Else if next visit (k + 1) is legally permitted and VoI exceeds lambda * visit_cost -> DEFER_NEXT_VISIT.
         - Else -> ABSTAIN_REFER (ambiguous case flagged for specialist review).
    """

    def __init__(
        self,
        controller: AsymmetricConformalRiskController,
        phase_cost: float = 0.15,
        visit_cost: float = 0.40,
        cost_weight: float = 1.0,
    ):
        self.controller = controller
        self.phase_cost = phase_cost
        self.visit_cost = visit_cost
        self.cost_weight = cost_weight

    def decide_patient(
        self,
        stage_probs: Dict[str, float],
        stage_uncs: Dict[str, float],
        stage_voi: Dict[str, float],
        visit_order: List[str],
        any_data_observed: bool = True,
    ) -> Dict[str, object]:
        """Run sequential Bi-Level Conformal Stopping for a single patient."""
        if not any_data_observed or not visit_order:
            return {
                "action": StoppingAction.ABSTAIN_REFER,
                "predicted_pcr": None,
                "stopped_stage": "NONE",
                "total_proxy_cost": 0.0,
                "abstained": True,
                "conformal_set": (),
            }

        total_cost = 0.0
        last_stage = "NONE"
        last_set: Tuple[int, ...] = ()

        for idx, visit in enumerate(visit_order):
            ab_stage = f"{visit}_abbreviated"
            full_stage = f"{visit}_full"

            # Level 1A: Abbreviated DCE-MRI evaluation (pre + early post-contrast)
            if ab_stage in stage_probs and ab_stage in self.controller.stage_calibrations:
                total_cost += 1.0  # Base abbreviated visit unit cost
                c_ab = self.controller.predict_sets(
                    ab_stage,
                    np.array([stage_probs[ab_stage]]),
                    np.array([stage_uncs.get(ab_stage, 0.0)]),
                )[0]
                last_stage, last_set = ab_stage, c_ab
                if len(c_ab) == 1:
                    pred = int(c_ab[0])
                    return {
                        "action": StoppingAction.STOP_PREDICT_PCR if pred == 1 else StoppingAction.STOP_PREDICT_NON_PCR,
                        "predicted_pcr": pred,
                        "stopped_stage": ab_stage,
                        "total_proxy_cost": total_cost,
                        "abstained": False,
                        "conformal_set": c_ab,
                    }

                # Check whether upgrading to Full phase (delayed wash-out/SER) is worthwhile
                voi_phase = stage_voi.get(full_stage, 1.0)
                should_upgrade = (full_stage in stage_probs) and (voi_phase >= self.cost_weight * self.phase_cost)
            else:
                should_upgrade = full_stage in stage_probs

            # Level 1B: Full DCE-MRI evaluation (+ delayed phase / SER)
            if should_upgrade and full_stage in self.controller.stage_calibrations:
                total_cost += self.phase_cost if ab_stage in stage_probs else (1.0 + self.phase_cost)
                c_full = self.controller.predict_sets(
                    full_stage,
                    np.array([stage_probs[full_stage]]),
                    np.array([stage_uncs.get(full_stage, 0.0)]),
                )[0]
                last_stage, last_set = full_stage, c_full
                if len(c_full) == 1:
                    pred = int(c_full[0])
                    return {
                        "action": StoppingAction.STOP_PREDICT_PCR if pred == 1 else StoppingAction.STOP_PREDICT_NON_PCR,
                        "predicted_pcr": pred,
                        "stopped_stage": full_stage,
                        "total_proxy_cost": total_cost,
                        "abstained": False,
                        "conformal_set": c_full,
                    }

            # Level 2: Decide whether to defer to the next longitudinal visit
            has_next = idx + 1 < len(visit_order)
            if has_next:
                next_visit = visit_order[idx + 1]
                voi_next = stage_voi.get(f"{next_visit}_abbreviated", stage_voi.get(f"{next_visit}_full", 1.0))
                if voi_next < self.cost_weight * self.visit_cost:
                    return {
                        "action": StoppingAction.ABSTAIN_REFER,
                        "predicted_pcr": None,
                        "stopped_stage": last_stage,
                        "total_proxy_cost": total_cost,
                        "abstained": True,
                        "conformal_set": last_set,
                    }
                total_cost += self.visit_cost

        # Reached max legal landmark without singleton certification -> Abstain for clinical review
        return {
            "action": StoppingAction.ABSTAIN_REFER,
            "predicted_pcr": None,
            "stopped_stage": last_stage,
            "total_proxy_cost": total_cost,
            "abstained": True,
            "conformal_set": last_set,
        }
