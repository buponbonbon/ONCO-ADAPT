"""Pillar 3: Prespecified Unequal-Alpha Bi-Level Conformal Stopping.

Implements finite-sample, class-conditional (Mondrian) sequential conformal stopping
across two breast DCE-MRI acquisition hierarchies:
  Level 1 (Intra-Exam): Abbreviated DCE-MRI (pre + early) vs. Full DCE-MRI (+ delayed/SER).
  Level 2 (Inter-Visit): Early stopping at baseline T0 vs. Deferral to early-treatment T1.
  Unified Bi-Level Graph: T0_abbreviated -> T0_full -> T1_abbreviated -> T1_full.

Scientific Rigor Invariants (V3 Audit Remediation — SCI-03, SCI-04, SCI-05, SCI-13, SCI-14):
1. Hard global union-bound alpha budget enforcement:
      sum_j alpha_{j, FN} <= alpha_FN_global
      sum_j alpha_{j, FP} <= alpha_FP_global
   Invalid stage allocations raise ValueError before inference (unless explicitly
   disabled for the P1 naive no-alpha-spending negative-control comparator).
2. Exact Tibshirani et al. (2019) Theorem 1 weighted conformal quantile with
   per-test-point weight mass w(x_test) at +infinity (returning +inf when cumulative
   calibration mass < 1 - alpha). Under uniform weights, reduces identically to
   standard split conformal ceil((n+1)*(1-alpha))/n.
3. Explicit abstention set semantics: whenever a policy abstains, `decision_set` is
   (0, 1) (preserving safety semantics), while `raw_conformal_set` is also preserved.
4. Single centralized proxy cost oracle `compute_action_proxy_cost(actions_taken)`
   shared identically across ALL stopping policies (P0-P4).
5. Full dual-estimand reporting: population wrong-singleton rates AND decided-only
   error rates, each with exact k/n counts and Wilson 95% confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class StoppingAction(str, Enum):
    STOP_PREDICT_PCR = "STOP_PREDICT_PCR"
    STOP_PREDICT_NON_PCR = "STOP_PREDICT_NON_PCR"
    UPGRADE_FULL_PHASE = "UPGRADE_FULL_PHASE"
    DEFER_NEXT_VISIT = "DEFER_NEXT_VISIT"
    ABSTAIN_REFER = "ABSTAIN_REFER"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score binomial 95% confidence interval for k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def compute_action_proxy_cost(
    actions_taken: Sequence[str],
    base_abbrev_cost: float = 1.0,
    phase_cost: float = 0.15,
    visit_cost: float = 0.40,
    referral_cost: float = 0.0,
    abstained: bool = False,
) -> float:
    """Centralized proxy imaging-cost oracle shared identically by ALL policies (P0-P4).

    `actions_taken` is an ordered list of distinct acquired stage names, e.g.:
      - ["T0_abbreviated"]                          -> 1.00
      - ["T0_abbreviated", "T0_full"]               -> 1.15
      - ["T0_full"]                                 -> 1.15
      - ["T0_full", "T1_full"]                      -> 1.15 + 0.40 + 1.15 = 2.70
      - ["T0_abbreviated", "T1_abbreviated"]        -> 1.00 + 0.40 + 1.00 = 2.40
      - ["T0_abbreviated", "T0_full", "T1_abbreviated", "T1_full"] -> 1.15 + 0.40 + 1.15 = 2.70
      - []                                          -> 0.00 (+ referral_cost if abstained)
    """
    if not actions_taken:
        return float(referral_cost if abstained else 0.0)

    seen_visits: List[str] = []
    visit_has_abbrev: Dict[str, bool] = {}
    visit_has_full: Dict[str, bool] = {}
    cost = 0.0

    for st in actions_taken:
        if "_" not in st:
            raise ValueError(f"Invalid stage name '{st}'; expected '<VISIT>_abbreviated' or '<VISIT>_full'.")
        visit, mode = st.split("_", 1)
        if visit not in visit_has_abbrev:
            if len(seen_visits) > 0:
                cost += float(visit_cost)
            seen_visits.append(visit)
            visit_has_abbrev[visit] = False
            visit_has_full[visit] = False

        if mode == "abbreviated":
            if not visit_has_abbrev[visit] and not visit_has_full[visit]:
                cost += float(base_abbrev_cost)
                visit_has_abbrev[visit] = True
        elif mode == "full":
            if visit_has_full[visit]:
                continue
            if visit_has_abbrev[visit]:
                cost += float(phase_cost)
            else:
                cost += float(base_abbrev_cost + phase_cost)
            visit_has_full[visit] = True
        else:
            raise ValueError(f"Unknown stage mode '{mode}' in '{st}'.")

    if abstained:
        cost += float(referral_cost)
    return float(round(cost, 6))


def weighted_conformal_quantile(
    scores: np.ndarray,
    alpha: float,
    weights: Optional[np.ndarray] = None,
    test_weight: Optional[float] = None,
) -> float:
    """Compute finite-sample conformal quantile (standard split or Tibshirani 2019 weighted).

    Under exchangeability (weights=None):
        k = ceil((n + 1) * (1 - alpha))
        Returns sorted_scores[k - 1] if k <= n else +inf.

    Under covariate shift with non-negative calibration weights w_1..w_n and
    test-point weight w_test = w(x_test) (Tibshirani et al., NeurIPS 2019, Theorem 1):
        p_i = w_i / (sum(w) + w_test),   p_inf = w_test / (sum(w) + w_test).
        Returns smallest s_(m) such that sum_{i=1}^m p_(i) >= 1 - alpha,
        or +inf if sum_{i=1}^n p_(i) < 1 - alpha (capturing point mass p_inf at +inf).

    Note: When all w_i = c > 0 and test_weight = c, sum_{i=1}^m p_i = m / (n + 1),
    which matches standard split conformal ceil((n+1)*(1-alpha)) identically.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(scores)
    if n == 0:
        return float(np.inf)

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]

    if weights is None:
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        if k > n:
            return float(np.inf)
        return float(sorted_scores[max(0, k - 1)])

    w = np.asarray(weights, dtype=np.float64)
    if len(w) != n:
        raise ValueError(f"weights length ({len(w)}) must match scores length ({n}).")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("Conformal calibration weights must be finite and non-negative.")

    w_sorted = w[order]
    if test_weight is None:
        # Conservative fallback only when caller does not supply per-point w(x_test)
        w_t = float(np.max(w_sorted)) if n > 0 else 1.0
    else:
        w_t = float(test_weight)
        if not np.isfinite(w_t) or w_t < 0.0:
            raise ValueError(f"test_weight must be finite and non-negative, got {w_t}")

    sum_cal = float(np.sum(w_sorted))
    total_w = sum_cal + w_t
    if total_w <= 0.0 or sum_cal <= 0.0:
        return float(np.inf)

    # Exact mass at +infinity is w_t / total_w; if max calibration CDF < 1 - alpha, quantile is +inf
    cdf = np.cumsum(w_sorted) / total_w
    if cdf[-1] + 1e-12 < (1.0 - alpha):
        return float(np.inf)

    idx = int(np.searchsorted(cdf, 1.0 - alpha - 1e-12, side="left"))
    if idx >= n:
        return float(np.inf)
    return float(sorted_scores[idx])


@dataclass
class AsymmetricConformalCalibration:
    """Fitted class-conditional conformal calibration state for a single (visit, phase) stage."""

    q_non_pcr: float
    q_pcr: float
    alpha_fn: float
    alpha_fp: float
    n_cal_pos: int
    n_cal_neg: int
    scores_pos: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    scores_neg: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    weights_pos: Optional[np.ndarray] = None
    weights_neg: Optional[np.ndarray] = None


class AsymmetricConformalRiskController:
    """Calibrates class-conditional (Mondrian) sequential conformal sets with hard budget checks.

    Nonconformity scores:
        s(x, y=1) = (1 - p(y=1 | x)) + beta * unc(x)
        s(x, y=0) = p(y=1 | x)       + beta * unc(x)
    """

    def __init__(
        self,
        alpha_fn: float = 0.12,
        alpha_fp: float = 0.15,
        uncertainty_weight: float = 0.25,
        enforce_budget: bool = True,
    ):
        if not (0.0 < alpha_fn < 1.0) or not (0.0 < alpha_fp < 1.0):
            raise ValueError(f"Global budgets must be in (0,1), got alpha_fn={alpha_fn}, alpha_fp={alpha_fp}")
        self.alpha_fn = float(alpha_fn)
        self.alpha_fp = float(alpha_fp)
        self.uncertainty_weight = float(uncertainty_weight)
        self.enforce_budget = bool(enforce_budget)
        self.stage_calibrations: Dict[str, AsymmetricConformalCalibration] = {}

    def _scores(self, probs: np.ndarray, unc: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        u = np.zeros_like(p) if unc is None else np.clip(np.asarray(unc, dtype=np.float64), 0.0, 2.0)
        score_y1 = (1.0 - p) + self.uncertainty_weight * u
        score_y0 = p + self.uncertainty_weight * u
        return score_y0, score_y1

    def validate_global_alpha_budget(self, stages: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Verify union-bound alpha budget sum_j alpha_j <= global_alpha for both classes."""
        keys = list(self.stage_calibrations.keys()) if stages is None else [s for s in stages if s in self.stage_calibrations]
        sum_fn = float(sum(self.stage_calibrations[k].alpha_fn for k in keys))
        sum_fp = float(sum(self.stage_calibrations[k].alpha_fp for k in keys))
        if sum_fn > self.alpha_fn + 1e-12:
            raise ValueError(
                f"Global FN alpha budget violated across stages {keys}: sum={sum_fn:.6f} > nominal={self.alpha_fn:.6f}"
            )
        if sum_fp > self.alpha_fp + 1e-12:
            raise ValueError(
                f"Global FP alpha budget violated across stages {keys}: sum={sum_fp:.6f} > nominal={self.alpha_fp:.6f}"
            )
        return {
            "sum_alpha_fn": sum_fn,
            "nominal_alpha_fn": self.alpha_fn,
            "sum_alpha_fp": sum_fp,
            "nominal_alpha_fp": self.alpha_fp,
        }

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
        """Fit class-conditional conformal thresholds strictly on untouched calibration labels."""
        y = np.asarray(y_cal, dtype=np.int64)
        s0, s1 = self._scores(probs_cal, unc_cal)

        a_fn = self.alpha_fn if alpha_fn_override is None else float(alpha_fn_override)
        a_fp = self.alpha_fp if alpha_fp_override is None else float(alpha_fp_override)
        if not (0.0 < a_fn < 1.0) or not (0.0 < a_fp < 1.0):
            raise ValueError(f"Stage alpha must be in (0,1), got a_fn={a_fn}, a_fp={a_fp}")

        # Pre-check union bound BEFORE registering stage when enforce_budget=True
        if self.enforce_budget:
            other_fn = sum(v.alpha_fn for k, v in self.stage_calibrations.items() if k != stage_name)
            other_fp = sum(v.alpha_fp for k, v in self.stage_calibrations.items() if k != stage_name)
            if other_fn + a_fn > self.alpha_fn + 1e-12:
                raise ValueError(
                    f"Adding stage '{stage_name}' (alpha_fn={a_fn}) violates global budget "
                    f"{other_fn + a_fn:.6f} > {self.alpha_fn:.6f}"
                )
            if other_fp + a_fp > self.alpha_fp + 1e-12:
                raise ValueError(
                    f"Adding stage '{stage_name}' (alpha_fp={a_fp}) violates global budget "
                    f"{other_fp + a_fp:.6f} > {self.alpha_fp:.6f}"
                )

        pos_mask = y == 1
        neg_mask = y == 0
        w_pos = None if shift_weights is None else np.asarray(shift_weights, dtype=np.float64)[pos_mask]
        w_neg = None if shift_weights is None else np.asarray(shift_weights, dtype=np.float64)[neg_mask]

        q_pcr = weighted_conformal_quantile(s1[pos_mask], alpha=a_fn, weights=w_pos)
        q_non_pcr = weighted_conformal_quantile(s0[neg_mask], alpha=a_fp, weights=w_neg)

        cal = AsymmetricConformalCalibration(
            q_non_pcr=q_non_pcr,
            q_pcr=q_pcr,
            alpha_fn=a_fn,
            alpha_fp=a_fp,
            n_cal_pos=int(pos_mask.sum()),
            n_cal_neg=int(neg_mask.sum()),
            scores_pos=s1[pos_mask].copy(),
            scores_neg=s0[neg_mask].copy(),
            weights_pos=None if w_pos is None else w_pos.copy(),
            weights_neg=None if w_neg is None else w_neg.copy(),
        )
        self.stage_calibrations[stage_name] = cal
        return cal

    def predict_sets(
        self,
        stage_name: str,
        probs: np.ndarray,
        unc: Optional[np.ndarray] = None,
        test_weights: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, ...]]:
        """Return conformal prediction set C(x) subset of {0, 1} for each patient.

        When the stage was calibrated with shift_weights AND per-patient `test_weights`
        are provided, computes exact per-patient weighted conformal quantiles using
        w(x_test) mass at +infinity (Tibshirani et al., 2019, Theorem 1).
        """
        if stage_name not in self.stage_calibrations:
            raise KeyError(f"Stage '{stage_name}' has not been calibrated.")
        cal = self.stage_calibrations[stage_name]
        s0, s1 = self._scores(probs, unc)
        n_pts = len(s0)

        use_pointwise = (test_weights is not None) and (cal.weights_pos is not None) and (cal.weights_neg is not None)
        if use_pointwise:
            tw = np.asarray(test_weights, dtype=np.float64)
            if len(tw) != n_pts:
                raise ValueError(f"test_weights length ({len(tw)}) != probs length ({n_pts}).")

        sets: List[Tuple[int, ...]] = []
        for idx in range(n_pts):
            if use_pointwise:
                wt_i = float(tw[idx])
                q0 = weighted_conformal_quantile(cal.scores_neg, cal.alpha_fp, weights=cal.weights_neg, test_weight=wt_i)
                q1 = weighted_conformal_quantile(cal.scores_pos, cal.alpha_fn, weights=cal.weights_pos, test_weight=wt_i)
            else:
                q0 = cal.q_non_pcr
                q1 = cal.q_pcr

            items = []
            if s0[idx] <= q0:
                items.append(0)
            if s1[idx] <= q1:
                items.append(1)
            sets.append(tuple(items))
        return sets


class BiLevelStoppingPolicy:
    """Executes VoI-gated Bi-Level Conformal Sequential Stopping across contrast phases & visits.

    Guarantees:
    - Uses centralized `compute_action_proxy_cost(actions_taken)` oracle.
    - Enforces consistent abstention set semantics: whenever abstained=True,
      `decision_set = (0, 1)` (preserving class-conditional coverage semantics),
      while `raw_conformal_set` records the final stage's raw set.
    - Passes per-patient `stage_test_weights` through to `predict_sets` when weighted
      conformal sensitivity mode is active.
    """

    def __init__(
        self,
        controller: AsymmetricConformalRiskController,
        phase_cost: float = 0.15,
        visit_cost: float = 0.40,
        cost_weight: float = 1.0,
        base_abbrev_cost: float = 1.0,
        referral_cost: float = 0.0,
    ):
        self.controller = controller
        self.phase_cost = float(phase_cost)
        self.visit_cost = float(visit_cost)
        self.cost_weight = float(cost_weight)
        self.base_abbrev_cost = float(base_abbrev_cost)
        self.referral_cost = float(referral_cost)

    def _finalize(
        self,
        action: StoppingAction,
        predicted_pcr: Optional[int],
        stopped_stage: str,
        actions_taken: List[str],
        abstained: bool,
        raw_set: Tuple[int, ...],
    ) -> Dict[str, object]:
        decision_set: Tuple[int, ...] = (0, 1) if abstained else (int(predicted_pcr),)  # type: ignore[arg-type]
        total_cost = compute_action_proxy_cost(
            actions_taken,
            base_abbrev_cost=self.base_abbrev_cost,
            phase_cost=self.phase_cost,
            visit_cost=self.visit_cost,
            referral_cost=self.referral_cost,
            abstained=abstained,
        )
        return {
            "action": action,
            "predicted_pcr": predicted_pcr,
            "stopped_stage": stopped_stage,
            "actions_taken": list(actions_taken),
            "total_proxy_cost": total_cost,
            "abstained": abstained,
            "conformal_set": decision_set,
            "decision_set": decision_set,
            "raw_conformal_set": raw_set,
        }

    def decide_patient(
        self,
        stage_probs: Dict[str, float],
        stage_uncs: Dict[str, float],
        stage_voi: Dict[str, float],
        visit_order: List[str],
        any_data_observed: bool = True,
        stage_test_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, object]:
        """Run sequential Bi-Level Conformal Stopping for a single patient."""
        if not any_data_observed or not visit_order:
            return self._finalize(
                action=StoppingAction.ABSTAIN_REFER,
                predicted_pcr=None,
                stopped_stage="NONE",
                actions_taken=[],
                abstained=True,
                raw_set=(),
            )

        actions_taken: List[str] = []
        last_stage = "NONE"
        last_set: Tuple[int, ...] = ()

        for idx, visit in enumerate(visit_order):
            ab_stage = f"{visit}_abbreviated"
            full_stage = f"{visit}_full"

            # Level 1A: Abbreviated DCE-MRI evaluation (pre + early post-contrast)
            if ab_stage in stage_probs and ab_stage in self.controller.stage_calibrations:
                actions_taken.append(ab_stage)
                tw_ab = None if (stage_test_weights is None or ab_stage not in stage_test_weights) else np.array([stage_test_weights[ab_stage]])
                c_ab = self.controller.predict_sets(
                    ab_stage,
                    np.array([stage_probs[ab_stage]]),
                    np.array([stage_uncs.get(ab_stage, 0.0)]),
                    test_weights=tw_ab,
                )[0]
                last_stage, last_set = ab_stage, c_ab
                if len(c_ab) == 1:
                    pred = int(c_ab[0])
                    return self._finalize(
                        action=StoppingAction.STOP_PREDICT_PCR if pred == 1 else StoppingAction.STOP_PREDICT_NON_PCR,
                        predicted_pcr=pred,
                        stopped_stage=ab_stage,
                        actions_taken=actions_taken,
                        abstained=False,
                        raw_set=c_ab,
                    )

                voi_phase = stage_voi.get(full_stage, 1.0)
                should_upgrade = (full_stage in stage_probs) and (voi_phase >= self.cost_weight * self.phase_cost)
            else:
                should_upgrade = full_stage in stage_probs

            # Level 1B: Full DCE-MRI evaluation (+ delayed phase / SER)
            if should_upgrade and full_stage in self.controller.stage_calibrations:
                actions_taken.append(full_stage)
                tw_fu = None if (stage_test_weights is None or full_stage not in stage_test_weights) else np.array([stage_test_weights[full_stage]])
                c_full = self.controller.predict_sets(
                    full_stage,
                    np.array([stage_probs[full_stage]]),
                    np.array([stage_uncs.get(full_stage, 0.0)]),
                    test_weights=tw_fu,
                )[0]
                last_stage, last_set = full_stage, c_full
                if len(c_full) == 1:
                    pred = int(c_full[0])
                    return self._finalize(
                        action=StoppingAction.STOP_PREDICT_PCR if pred == 1 else StoppingAction.STOP_PREDICT_NON_PCR,
                        predicted_pcr=pred,
                        stopped_stage=full_stage,
                        actions_taken=actions_taken,
                        abstained=False,
                        raw_set=c_full,
                    )

            # Level 2: Decide whether to defer to the next longitudinal visit
            has_next = idx + 1 < len(visit_order)
            if has_next:
                next_visit = visit_order[idx + 1]
                voi_next = stage_voi.get(f"{next_visit}_abbreviated", stage_voi.get(f"{next_visit}_full", 1.0))
                if voi_next < self.cost_weight * self.visit_cost:
                    return self._finalize(
                        action=StoppingAction.ABSTAIN_REFER,
                        predicted_pcr=None,
                        stopped_stage=last_stage,
                        actions_taken=actions_taken,
                        abstained=True,
                        raw_set=last_set,
                    )

        # Reached max legal landmark without singleton certification -> Abstain (decision_set = (0, 1))
        return self._finalize(
            action=StoppingAction.ABSTAIN_REFER,
            predicted_pcr=None,
            stopped_stage=last_stage,
            actions_taken=actions_taken,
            abstained=True,
            raw_set=last_set,
        )


def evaluate_stopping_decisions_v3(
    y_true: np.ndarray,
    decisions: Sequence[Dict[str, object]],
    stage_names: Sequence[str],
) -> Dict[str, object]:
    """Comprehensive dual-estimand stopping evaluation with exact counts & Wilson 95% CIs."""
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    abstained = np.array([bool(d["abstained"]) for d in decisions], dtype=bool)
    preds = np.array([-1 if d["predicted_pcr"] is None else int(d["predicted_pcr"]) for d in decisions], dtype=np.int64)
    costs = np.array([float(d["total_proxy_cost"]) for d in decisions], dtype=np.float64)
    stages = [str(d["stopped_stage"]) for d in decisions]

    decided = ~abstained
    n_dec = int(decided.sum())
    n_correct = int((preds[decided] == y[decided]).sum()) if n_dec > 0 else 0

    # Population wrong-singleton counts (standard conformal miscoverage when abstention = {0,1})
    fn_pop_k = int(((y == 1) & decided & (preds == 0)).sum())
    fp_pop_k = int(((y == 0) & decided & (preds == 1)).sum())

    # Decided-only error counts (selective risk among certified patients)
    dec_pos_n = int(((y == 1) & decided).sum())
    dec_neg_n = int(((y == 0) & decided).sum())

    # Per-stage non-abstained stop breakdown
    stage_stop_pct = {
        st: round(100.0 * sum((not abstained[i]) and (stages[i] == st) for i in range(n)) / max(n, 1), 1)
        for st in stage_names
    }

    return {
        "n_total": int(n),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "n_decided": int(n_dec),
        "n_abstained": int(abstained.sum()),
        "coverage_pct": round(100.0 * n_dec / max(n, 1), 1),
        "abstention_pct": round(100.0 * float(abstained.mean()), 1),
        "class_coverage_pos_pct": round(100.0 * dec_pos_n / max(n_pos, 1), 1),
        "class_coverage_neg_pct": round(100.0 * dec_neg_n / max(n_neg, 1), 1),
        "stage_stop_pct": stage_stop_pct,
        "certified_accuracy": round(n_correct / max(n_dec, 1), 4) if n_dec > 0 else 0.0,
        "certified_accuracy_k_n": f"{n_correct}/{n_dec}",
        "certified_accuracy_wilson95": [round(x, 4) for x in wilson_ci(n_correct, n_dec)],
        "conformal_fn_miscoverage": round(fn_pop_k / max(n_pos, 1), 4),
        "conformal_fn_k_n": f"{fn_pop_k}/{n_pos}",
        "conformal_fn_wilson95": [round(x, 4) for x in wilson_ci(fn_pop_k, n_pos)],
        "conformal_fp_miscoverage": round(fp_pop_k / max(n_neg, 1), 4),
        "conformal_fp_k_n": f"{fp_pop_k}/{n_neg}",
        "conformal_fp_wilson95": [round(x, 4) for x in wilson_ci(fp_pop_k, n_neg)],
        "decided_only_fn_rate": round(fn_pop_k / max(dec_pos_n, 1), 4) if dec_pos_n > 0 else 0.0,
        "decided_only_fn_k_n": f"{fn_pop_k}/{dec_pos_n}",
        "decided_only_fn_wilson95": [round(x, 4) for x in wilson_ci(fn_pop_k, dec_pos_n)] if dec_pos_n > 0 else [0.0, 1.0],
        "decided_only_fp_rate": round(fp_pop_k / max(dec_neg_n, 1), 4) if dec_neg_n > 0 else 0.0,
        "decided_only_fp_k_n": f"{fp_pop_k}/{dec_neg_n}",
        "decided_only_fp_wilson95": [round(x, 4) for x in wilson_ci(fp_pop_k, dec_neg_n)] if dec_neg_n > 0 else [0.0, 1.0],
        "avg_proxy_cost": round(float(costs.mean()), 4),
    }
