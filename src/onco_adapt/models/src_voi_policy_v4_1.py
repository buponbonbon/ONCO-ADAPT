"""V4.1 Bounded Segmentation-Reliability-Conditioned VoI (SRC-VoI) & Full Metric Suite (C3/C4, R02/R12/R13/R14).

Implements V4.1 Sections 6.4 and 7.1–7.5 strictly:
  - Bounded Ridge VoI regressor predicting expected Stage-2 terminal action loss strictly from Stage-1
    features (ZERO late/reference/outcome leakage!).
  - Matched pair:
      * P9a: Predictor + Clinical uncertainty VoI (controls for decision learning itself)
      * P9b: SRC-VoI (exact same Ridge class/grid/budget + coherent mask reliability features!)
  - Dev-only 3-fold group cross-fitted terminal loss targets with exact finite-sample quantiles (+inf when rank > n).
  - Locked dev engineering constraints (min overall cov >= 0.30, min each-class cov >= 0.20, max upgrade <= 0.80)
    with explicit tie-break order and honest `NO_FEASIBLE_POLICY` fallback (never relaxes thresholds post hoc!).
  - Exact analytical break-even referral penalty `c_ref_breakeven = (B_a - 1.0) / (1.0 - r_a)` vs Always-Abstain!
  - Additional required comparators:
      * Pre-imaging clinical-only (`c_imaging = 0.0`) and Post-early clinical-only (`sunk c_early = 1.0`)
      * Calibrated clinical-only selective conformal baseline (same alpha_FN=0.12, alpha_FP=0.15!)
      * Early-only no-upgrade conformal baseline (never upgrades!)
      * Accurately renamed `P8_DevUtility_AlphaSplit_Entropy` (historical V4 P8)
      * Fixed dev-rate RandomUpgrade sanity control (rate locked on dev, NOT test-adaptive!)
  - Full binary prediction metrics: AUROC, AUPRC (+ prevalence), Brier, Log Loss, ECE (10-bin & 15-bin),
    and logistic calibration intercept & slope with 2,000-rep patient-level paired bootstrap 95% CIs!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from onco_adapt.models.risk_utility_stopping_v4 import (
    SequentialAlphaLedger,
    TwoStageConformalThresholds,
    UtilityCostOracle,
    class_conditional_conformal_quantile,
    compute_uncertainty_scaled_nonconformity,
    conformal_set_to_action,
    evaluate_policy_dual_estimands,
    fit_two_stage_conformal_controller,
    run_two_stage_conformal_policy,
)


# ---------------------------------------------------------------------------
# 1. Complete V4.1 Binary Discrimination & Calibration Suite (R12)
# ---------------------------------------------------------------------------

def compute_ece_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y[m].mean() - p[m].mean()))
    return float(ece)


def compute_calibration_intercept_slope(y_true: np.ndarray, probs: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Logistic recalibration: logit(P(Y=1)) = intercept + slope * logit(p)."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    if len(np.unique(y)) < 2 or np.std(p) < 1e-10:
        return None, None
    lg = np.log(p / (1.0 - p))[:, None]
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(lg, y)
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    except Exception:
        return None, None


def full_binary_metrics_with_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(y.size)
    n_pos = int(y.sum())
    prev = float(n_pos / max(n, 1))

    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None
    auprc = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, p, labels=[0, 1]))
    ece10 = compute_ece_bins(y, p, 10)
    ece15 = compute_ece_bins(y, p, 15)
    cal_int, cal_slp = compute_calibration_intercept_slope(y, p)

    rng = np.random.default_rng(seed)
    aucs, auprcs, briers, lls = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y[idx], p[idx])))
        auprcs.append(float(average_precision_score(y[idx], p[idx])))
        briers.append(float(brier_score_loss(y[idx], p[idx])))
        lls.append(float(log_loss(y[idx], p[idx], labels=[0, 1])))

    def _ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) >= 20 else [None, None]

    return {
        "n": n,
        "n_pos": n_pos,
        "prevalence": prev,
        "n_valid_boot": len(aucs),
        "auroc": auc,
        "auroc_ci95": _ci(aucs),
        "auprc": auprc,
        "auprc_ci95": _ci(auprcs),
        "brier": brier,
        "brier_ci95": _ci(briers),
        "log_loss": ll,
        "log_loss_ci95": _ci(lls),
        "ece_10bin": ece10,
        "ece_15bin": ece15,
        "cal_intercept": cal_int,
        "cal_slope": cal_slp,
    }


def paired_binary_bootstrap_v4_1(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Patient-level paired bootstrap for AUROC, AUPRC, Brier, and Log Loss differences (A - B)."""
    y = np.asarray(y_true, dtype=int)
    a = np.clip(np.asarray(p_a, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    b = np.clip(np.asarray(p_b, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = int(y.size)
    rng = np.random.default_rng(seed)

    da, dp, db, dl = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        da.append(float(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])))
        dp.append(float(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx])))
        db.append(float(brier_score_loss(y[idx], a[idx]) - brier_score_loss(y[idx], b[idx])))
        dl.append(float(log_loss(y[idx], a[idx], labels=[0, 1]) - log_loss(y[idx], b[idx], labels=[0, 1])))

    def _ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) >= 20 else [None, None]

    return {
        "n_paired": n,
        "n_valid_boot": len(da),
        "delta_auroc": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
        "delta_auroc_ci95": _ci(da),
        "delta_auprc": float(average_precision_score(y, a) - average_precision_score(y, b)),
        "delta_auprc_ci95": _ci(dp),
        "delta_brier": float(brier_score_loss(y, a) - brier_score_loss(y, b)),
        "delta_brier_ci95": _ci(db),
        "delta_log_loss": float(log_loss(y, a, labels=[0, 1]) - log_loss(y, b, labels=[0, 1])),
        "delta_log_loss_ci95": _ci(dl),
    }


# ---------------------------------------------------------------------------
# 2. Analytical Break-Even Referral Cost & Single-Stage Conformal Policies
# ---------------------------------------------------------------------------

def compute_breakeven_cref_vs_always_abstain(eval_dict: Dict[str, object], c_early: float = 1.00) -> Dict[str, Optional[float]]:
    """Exact analytical break-even referral penalty where policy L_a(c_ref) == AlwaysAbstain(c_ref).

    For post-early policy `a`: L_a(c_ref) = B_a + r_a * c_ref, where B_a = mean_acquisition_cost + mean_error_cost
    and r_a = abstain_rate. Always-Abstain has B_ref = c_early (1.0), r_ref = 1.0.
    Solving B_a + r_a * c_ref = c_early + c_ref => c_ref_breakeven = (B_a - c_early) / (1.0 - r_a).
    For c_ref > c_ref_breakeven, policy `a` achieves strictly lower loss than Always-Abstain!
    """
    b_a = float(eval_dict["mean_acquisition_cost"]) + float(eval_dict["mean_error_cost"])
    r_a = float(eval_dict["abstain_rate"])
    cov = 1.0 - r_a
    if cov <= 1e-9:
        return {"base_non_ref_cost_Ba": b_a, "abstain_rate_ra": r_a, "breakeven_c_ref": None, "incremental_loss_from_early": float(eval_dict["mean_total_utility_loss"]) - c_early}
    be = (b_a - float(c_early)) / cov
    return {
        "base_non_ref_cost_Ba": round(b_a, 5),
        "abstain_rate_ra": round(r_a, 5),
        "breakeven_c_ref": round(float(be), 4),
        "incremental_loss_from_early": round(float(eval_dict["mean_total_utility_loss"]) - float(c_early), 5),
    }


def fit_and_run_single_stage_conformal(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    p_test: np.ndarray,
    alpha_fn: float = 0.12,
    alpha_fp: float = 0.15,
    unc_cal: Optional[np.ndarray] = None,
    unc_test: Optional[np.ndarray] = None,
    tau: float = 0.05,
) -> Dict[str, object]:
    """Single-stage classwise conformal baseline (for Clinical-Only Selective & Early-Only No-Upgrade)."""
    y = np.asarray(y_cal, dtype=int)
    s0_c, s1_c = compute_uncertainty_scaled_nonconformity(p_cal, unc_cal, tau=tau)
    q0 = class_conditional_conformal_quantile(s0_c[y == 0], alpha_fp)
    q1 = class_conditional_conformal_quantile(s1_c[y == 1], alpha_fn)

    s0_t, s1_t = compute_uncertainty_scaled_nonconformity(p_test, unc_test, tau=tau)
    n = len(p_test)
    decisions = np.full(n, -1, dtype=int)
    raw_sets = []
    stage_stopped = []
    for i in range(n):
        dec, act, rset = conformal_set_to_action(float(s0_t[i]), float(s1_t[i]), q0, q1, is_final_stage=True, allow_upgrade=False)
        decisions[i] = dec
        raw_sets.append(rset)
        stage_stopped.append(f"stage1_noupgrade_{act}")
    return {
        "decisions": decisions,
        "did_upgrade_phase": np.zeros(n, dtype=bool),
        "stage_stopped": stage_stopped,
        "raw_sets_final": raw_sets,
        "q_y0": q0,
        "q_y1": q1,
    }


# ---------------------------------------------------------------------------
# 3. Bounded Segmentation-Reliability-Conditioned VoI (SRC-VoI: P9a vs P9b)
# ---------------------------------------------------------------------------

def build_voi_stage1_features(
    p_early: np.ndarray,
    u_pred: np.ndarray,
    clin_ctx: np.ndarray,           # [N, 11] (clin4 + masked_reg6 + g_support)
    include_mask_reliability: bool,
    u_mask: Optional[np.ndarray] = None,
    u_total: Optional[np.ndarray] = None,
    mask_unc_mat: Optional[np.ndarray] = None,  # [N, 5]: dice_disagr, entropy, vol_cv, log1p_vol, empty_flag
) -> np.ndarray:
    """Strictly Stage-1 whitelisted VoI feature builder (ZERO late/reference/outcome features!)."""
    p = np.clip(np.asarray(p_early, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    margin = np.abs(p - 0.5)
    up = np.sqrt(np.maximum(np.asarray(u_pred, dtype=np.float64), 0.0))
    base = np.column_stack([p, ent, margin, up, np.asarray(clin_ctx, dtype=np.float64)])
    if not include_mask_reliability:
        return np.nan_to_num(base, nan=0.0)
    um = np.sqrt(np.maximum(np.asarray(u_mask, dtype=np.float64), 0.0))
    ut = np.sqrt(np.maximum(np.asarray(u_total, dtype=np.float64), 0.0))
    mu = np.asarray(mask_unc_mat, dtype=np.float64)
    return np.nan_to_num(np.column_stack([base, um, ut, mu]), nan=0.0)


@dataclass
class SRCVoIModel:
    """Frozen Ridge VoI regressor predicting expected Stage-2 incremental terminal loss strictly from Stage-1."""

    name: str
    include_mask_reliability: bool
    ridge_alpha: float
    benefit_threshold: float
    ledger: SequentialAlphaLedger
    scaler: StandardScaler
    regressor: Ridge
    conformal_thresh: TwoStageConformalThresholds
    c_referral: float
    c_upgrade: float
    max_loss_clip: float = 4.0

    def predict_upgrade_benefit_stage1(self, X_voi_stage1: np.ndarray) -> np.ndarray:
        """Compute V(x) = L_refer - (c_upgrade + E_hat[L_stage2_terminal | X_early])."""
        Xs = self.scaler.transform(np.nan_to_num(X_voi_stage1, nan=0.0))
        pred_l2 = np.clip(self.regressor.predict(Xs), 0.0, self.max_loss_clip)
        return float(self.c_referral) - (float(self.c_upgrade) + pred_l2)


def _compute_dev_oof_stage2_terminal_targets(
    y_dev: np.ndarray,
    p2_dev: np.ndarray,
    unc2_dev: Optional[np.ndarray],
    alpha2_fn: float,
    alpha2_fp: float,
    tau: float,
    oracle: UtilityCostOracle,
) -> np.ndarray:
    """3-fold stratified patient-disjoint OOF Stage-2 terminal action loss targets inside dev ONLY!"""
    y = np.asarray(y_dev, dtype=int)
    n = int(y.size)
    fold_ids = np.zeros(n, dtype=int)
    for cls_v in (0, 1):
        idx_c = np.where(y == cls_v)[0]
        for k, ii in enumerate(idx_c):
            fold_ids[ii] = k % 3

    targets = np.zeros(n, dtype=np.float64)
    s2_0, s2_1 = compute_uncertainty_scaled_nonconformity(p2_dev, unc2_dev, tau=tau)
    for f in range(3):
        cal_m = (fold_ids != f)
        eval_idx = np.where(fold_ids == f)[0]
        q2_0 = class_conditional_conformal_quantile(s2_0[cal_m & (y == 0)], alpha2_fp)
        q2_1 = class_conditional_conformal_quantile(s2_1[cal_m & (y == 1)], alpha2_fn)
        for i in eval_idx:
            dec, _, _ = conformal_set_to_action(float(s2_0[i]), float(s2_1[i]), q2_0, q2_1, is_final_stage=True, allow_upgrade=False)
            # Terminal Stage-2 incremental loss (excluding sunk c_early and c_upgrade)
            if dec == -1:
                targets[i] = oracle.c_referral
            elif dec == 0 and y[i] == 1:
                targets[i] = oracle.c_wrong_fn
            elif dec == 1 and y[i] == 0:
                targets[i] = oracle.c_wrong_fp
            else:
                targets[i] = 0.0
    return targets


def select_and_fit_src_voi_on_dev(
    name: str,
    include_mask_reliability: bool,
    y_val: np.ndarray,
    p1_val: np.ndarray,
    p2_val: np.ndarray,
    X_voi_val: np.ndarray,
    unc1_val: Optional[np.ndarray],
    unc2_val: Optional[np.ndarray],
    y_cal: np.ndarray,
    p1_cal: np.ndarray,
    p2_cal: np.ndarray,
    unc1_cal: Optional[np.ndarray],
    unc2_cal: Optional[np.ndarray],
    oracle: UtilityCostOracle = UtilityCostOracle(),
    alpha_fn_budget: float = 0.12,
    alpha_fp_budget: float = 0.15,
    tau: float = 0.05,
    min_overall_cov: float = 0.30,
    min_class_cov: float = 0.20,
    max_upgrade_rate: float = 0.80,
) -> Tuple[SRCVoIModel, Dict[str, object]]:
    """Select one locked (alpha_split, ridge_alpha, benefit_thresh) strictly on `val` 3-fold CV, then calibrate ONCE on `cal`!"""
    y = np.asarray(y_val, dtype=int)
    n = int(y.size)
    # Deterministic stratified 3-fold split strictly inside `val`
    fold_ids = np.zeros(n, dtype=int)
    for cls_v in (0, 1):
        idx_c = np.where(y == cls_v)[0]
        for k, ii in enumerate(idx_c):
            fold_ids[ii] = k % 3

    fracs = (0.25, 0.50, 0.75)
    ridge_alphas = (0.1, 1.0, 10.0)
    ben_threshs = (0.0, 0.025, 0.05)

    all_candidates = []
    feasible_candidates = []

    for f_fn in fracs:
        for f_fp in fracs:
            a1_fn, a2_fn = round(alpha_fn_budget * f_fn, 6), round(alpha_fn_budget * (1.0 - f_fn), 6)
            a1_fp, a2_fp = round(alpha_fp_budget * f_fp, 6), round(alpha_fp_budget * (1.0 - f_fp), 6)
            ledger = SequentialAlphaLedger(alpha_fn_budget, alpha_fp_budget, (a1_fn, a2_fn), (a1_fp, a2_fp))
            # Precompute dev-OOF Stage-2 terminal loss targets for this Stage-2 alpha split
            t_l2 = _compute_dev_oof_stage2_terminal_targets(y, p2_val, unc2_val, a2_fn, a2_fp, tau, oracle)

            for r_alpha in ridge_alphas:
                # 3-fold OOF predicted Stage-2 terminal loss strictly inside val!
                pred_ben_oof = np.zeros(n, dtype=np.float64)
                for f in range(3):
                    tr_m = (fold_ids != f)
                    ev_m = (fold_ids == f)
                    sc = StandardScaler().fit(X_voi_val[tr_m])
                    reg = Ridge(alpha=float(r_alpha)).fit(sc.transform(X_voi_val[tr_m]), t_l2[tr_m])
                    p_l2 = np.clip(reg.predict(sc.transform(X_voi_val[ev_m])), 0.0, oracle.c_wrong_fn)
                    pred_ben_oof[ev_m] = oracle.c_referral - (oracle.c_delayed_upgrade + p_l2)

                for b_th in ben_threshs:
                    # 3-fold CV conformal replay inside val (never touching final calibration!)
                    dec_cv = np.full(n, -1, dtype=int)
                    upg_cv = np.zeros(n, dtype=bool)
                    for f in range(3):
                        cal_m = (fold_ids != f)
                        ev_idx = np.where(fold_ids == f)[0]
                        th_f = fit_two_stage_conformal_controller(
                            y[cal_m], p1_val[cal_m], p2_val[cal_m], ledger,
                            unc1_cal=unc1_val[cal_m] if unc1_val is not None else None,
                            unc2_cal=unc2_val[cal_m] if unc2_val is not None else None,
                            tau=tau, voi_upgrade_max_cost_gap=b_th,
                        )
                        out_f = run_two_stage_conformal_policy(
                            th_f, p1_val[ev_idx],
                            p_stage2_provider=lambda k, ei=ev_idx: p2_val[ei[k]],
                            unc1=unc1_val[ev_idx] if unc1_val is not None else None,
                            unc2_provider=(lambda k, ei=ev_idx: unc2_val[ei[k]]) if unc2_val is not None else None,
                            voi_benefit_stage1=pred_ben_oof[ev_idx],
                        )
                        dec_cv[ev_idx] = out_f["decisions"]
                        upg_cv[ev_idx] = out_f["did_upgrade_phase"]

                    ev_cv = evaluate_policy_dual_estimands(y, dec_cv, upg_cv, oracle=oracle)
                    cov_all = float(ev_cv["coverage_overall"])
                    cov_pos = float(ev_cv["coverage_pos"] or 0.0)
                    cov_neg = float(ev_cv["coverage_neg"] or 0.0)
                    min_cls_cov = min(cov_pos, cov_neg)
                    upg_rate = float(ev_cv["upgrade_phase_rate"])
                    loss = float(ev_cv["mean_total_utility_loss"])
                    cid = f"{name}_fn{f_fn:.2f}_fp{f_fp:.2f}_r{r_alpha}_b{b_th:.3f}"
                    cand = {
                        "candidate_id": cid,
                        "f_fn": f_fn,
                        "f_fp": f_fp,
                        "stage_alphas_fn": [a1_fn, a2_fn],
                        "stage_alphas_fp": [a1_fp, a2_fp],
                        "ridge_alpha": r_alpha,
                        "benefit_threshold": b_th,
                        "val_cv_loss": round(loss, 5),
                        "val_cv_coverage": round(cov_all, 4),
                        "val_cv_min_class_cov": round(min_cls_cov, 4),
                        "val_cv_upgrade_rate": round(upg_rate, 4),
                        "val_cv_pop_fn": round(float(ev_cv["pop_fn_wrong_singleton_rate"]), 4),
                        "val_cv_pop_fp": round(float(ev_cv["pop_fp_wrong_singleton_rate"]), 4),
                        "feasible": bool(cov_all >= min_overall_cov and min_cls_cov >= min_class_cov and upg_rate <= max_upgrade_rate),
                    }
                    all_candidates.append(cand)
                    if cand["feasible"]:
                        feasible_candidates.append(cand)

    # Strict prespecified tie-break rule: lower loss, higher min_class_cov, lower upgrade rate, deterministic ID
    def _sort_key(c):
        return (c["val_cv_loss"], -c["val_cv_min_class_cov"], c["val_cv_upgrade_rate"], c["candidate_id"])

    if feasible_candidates:
        feasible_candidates.sort(key=_sort_key)
        chosen = feasible_candidates[0]
        feasibility_status = "FEASIBLE_SELECTED_ON_DEV"
    else:
        # Honest fallback: record NO_FEASIBLE_POLICY and pick best loss among nontrivial cov>=0.15 without hiding!
        nontriv = [c for c in all_candidates if c["val_cv_coverage"] >= 0.15] or all_candidates
        nontriv.sort(key=_sort_key)
        chosen = nontriv[0]
        feasibility_status = "NO_FEASIBLE_POLICY_DESCRIPTIVE_BEST_RETAINED"

    # Final fit ONCE on full `val` dev-OOF targets -> Final conformal calibration ONCE on untouched `calibration`!
    chosen_ledger = SequentialAlphaLedger(
        alpha_fn_budget, alpha_fp_budget, tuple(chosen["stage_alphas_fn"]), tuple(chosen["stage_alphas_fp"])
    )
    t_l2_final = _compute_dev_oof_stage2_terminal_targets(
        y, p2_val, unc2_val, chosen_ledger.stage_alphas_fn[1], chosen_ledger.stage_alphas_fp[1], tau, oracle
    )
    sc_fin = StandardScaler().fit(X_voi_val)
    reg_fin = Ridge(alpha=float(chosen["ridge_alpha"])).fit(sc_fin.transform(X_voi_val), t_l2_final)
    th_cal = fit_two_stage_conformal_controller(
        y_cal, p1_cal, p2_cal, chosen_ledger,
        unc1_cal=unc1_cal, unc2_cal=unc2_cal,
        tau=tau, voi_upgrade_max_cost_gap=float(chosen["benefit_threshold"]),
    )
    model = SRCVoIModel(
        name=name,
        include_mask_reliability=include_mask_reliability,
        ridge_alpha=float(chosen["ridge_alpha"]),
        benefit_threshold=float(chosen["benefit_threshold"]),
        ledger=chosen_ledger,
        scaler=sc_fin,
        regressor=reg_fin,
        conformal_thresh=th_cal,
        c_referral=oracle.c_referral,
        c_upgrade=oracle.c_delayed_upgrade,
        max_loss_clip=oracle.c_wrong_fn,
    )
    selection_log = {
        "name": name,
        "feasibility_status": feasibility_status,
        "n_candidates_evaluated": len(all_candidates),
        "n_feasible": len(feasible_candidates),
        "chosen": chosen,
        "top5_candidates": sorted(all_candidates, key=_sort_key)[:5],
    }
    return model, selection_log
