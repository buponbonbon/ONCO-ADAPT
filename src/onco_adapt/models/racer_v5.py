"""V5 Core Algorithm: RECOVER-Guard Action-Specific Recoverability Selector & Split-Conformal Harm Guard.

Implements ONCO-ADAPT V5 Sections 4.3, 4.4, 6.2, 6.3 and tests T23-T34:
  - Strictly label-free feature extraction in 3 locked variants:
      * F1_raw_qc: raw image QC + candidate preprocessing diagnostics (zero candidate mask passes -> B8).
      * F2_generic_unc: F1 + generic B0/candidate segmentation uncertainty (zero signed action deltas -> B7/B13).
      * F3_action_response: F2 + paired action-response descriptors comparing C_a(x) vs C_0(x) (B9/B10).
  - RecoverGuardSelector: bounded Ridge (alpha in {0.1, 1.0, 10.0}) fit via 5-fold patient-grouped CV
    with fold-local StandardScaler, equal per-patient weighting, clipped predictions [-1, 1], and
    deterministic cost/ID tie-breaking (0_identity < G_robust_gain < R_weighted_ngf < RG_seq).
  - GenericUncertaintyGateB7 & CalibratedGenericGuardB13: fair strong comparators using F2 generic QC
    (and exact same Split-Conformal calibration rule for B13!).
  - SplitConformalHarmGuard: exact finite-sample marginal upper prediction bound on selected-action
    signed harm H = L_{a*} - L_0 using patient-level grouped max nonconformity scores
    s_i = max_j (H_ij - hhat_ij), rank = ceil((n+1)(1-alpha)), with q = +inf edge cases (n=0 or rank>n).
    Explicitly states marginal exchangeability scope only (NO conditional/external guarantee claimed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from onco_adapt.imaging.phase_correction_v5 import CANDIDATE_ACTIONS
from onco_adapt.models.invariant_representation_v4 import compute_foreground_anchor


# Deterministic action priority (lower compute cost first, then fixed ID -> T23)
ACTION_PRIORITY: Dict[str, int] = {
    "0_identity": 0,
    "G_robust_gain": 1,
    "R_weighted_ngf": 2,
    "RG_seq": 3,
}
NON_IDENTITY_ACTIONS: Tuple[str, ...] = ("G_robust_gain", "R_weighted_ngf", "RG_seq")

# Forbidden feature tokens strictly banned from inference / selector inputs (T24, T33)
FORBIDDEN_FEATURE_TOKENS: Tuple[str, ...] = (
    "ref_",
    "_ref",
    "mask_ref",
    "true_",
    "oracle",
    "label_pcr",
    "pcr",
    "corruption",
    "cond_id",
    "gt_",
    "delta_dice",
    "dice_0",
    "dice_a",
    "patient_key",
    "late_",
    "ser_",
    "site_outcome",
)

F1_RAW_QC_COLS: Tuple[str, ...] = (
    "raw_pre_fg_frac",
    "raw_pre_early_ncc",
    "raw_pre_early_ngf_loss",
    "raw_log_ratio_med",
    "raw_log_ratio_mad",
    "raw_high_grad_mismatch",
    "raw_noise_proxy",
    "spacing_d_mm",
    "spacing_h_mm",
    "spacing_w_mm",
    "timing_known",
    "early_delay_norm",
    "cand_reg_trans_mm",
    "cand_reg_rot_deg",
    "cand_reg_ngf_gain",
    "cand_reg_valid_overlap",
    "cand_reg_inv_consist_mm",
    "cand_gain_abs_log_scale",
    "cand_gain_log_scale",
    "cand_gain_support_frac",
    "cand_gain_mad",
    "cand_valid_flag",
)

F2_GENERIC_UNC_COLS: Tuple[str, ...] = F1_RAW_QC_COLS + (
    "b0_prob_entropy",
    "b0_ens_disagreement",
    "b0_vol_cv",
    "b0_log_vol_cc",
    "b0_peak_prob",
    "b0_empty_flag",
    "cand_prob_entropy",
    "cand_ens_disagreement",
    "cand_vol_cv",
    "cand_log_vol_cc",
    "cand_peak_prob",
    "cand_empty_flag",
)

F3_ACTION_RESPONSE_COLS: Tuple[str, ...] = F2_GENERIC_UNC_COLS + (
    "delta_prob_entropy",
    "delta_ens_disagreement",
    "delta_vol_cv",
    "delta_peak_prob",
    "mask_0_vs_a_overlap",
    "mask_0_vs_a_iou",
    "signed_log_vol_ratio",
    "abs_vol_change_cc",
    "prob_l1_shift_union",
    "centroid_shift_mm",
    "recovered_from_empty_flag",
    "collapsed_to_empty_flag",
    "cand_enh_contrast_ratio",
)

# V5.1 Domain-Invariant Feature Subsets (strictly drops protocol/metadata/absolute-scale shortcuts:
# timing_known, early_delay_norm, spacing_*, raw_pre_fg_frac, raw_log_ratio_med, *_log_vol_cc, abs_vol_change_cc)
PROTOCOL_SHORTCUT_COLS: Tuple[str, ...] = (
    "timing_known",
    "early_delay_norm",
    "spacing_d_mm",
    "spacing_h_mm",
    "spacing_w_mm",
    "raw_pre_fg_frac",
    "raw_log_ratio_med",
    "b0_log_vol_cc",
    "cand_log_vol_cc",
    "abs_vol_change_cc",
)
F1_DOMAIN_INVARIANT_COLS: Tuple[str, ...] = tuple(c for c in F1_RAW_QC_COLS if c not in PROTOCOL_SHORTCUT_COLS)
F2_DOMAIN_INVARIANT_COLS: Tuple[str, ...] = tuple(c for c in F2_GENERIC_UNC_COLS if c not in PROTOCOL_SHORTCUT_COLS)
F3_DOMAIN_INVARIANT_COLS: Tuple[str, ...] = tuple(c for c in F3_ACTION_RESPONSE_COLS if c not in PROTOCOL_SHORTCUT_COLS)

ACTION_STRATUM: Dict[str, str] = {
    "0_identity": "identity",
    "R_weighted_ngf": "geometric",
    "G_robust_gain": "intensity",
    "RG_seq": "intensity",
}

FEATURE_SETS: Dict[str, Tuple[str, ...]] = {
    "F1_raw_qc": F1_RAW_QC_COLS,
    "F2_generic_unc": F2_GENERIC_UNC_COLS,
    "F3_action_response": F3_ACTION_RESPONSE_COLS,
    "F1_domain_invariant": F1_DOMAIN_INVARIANT_COLS,
    "F2_domain_invariant": F2_DOMAIN_INVARIANT_COLS,
    "F3_domain_invariant": F3_DOMAIN_INVARIANT_COLS,
}


def assert_no_forbidden_features(feature_names: Sequence[str]) -> None:
    """Hard runtime guard verifying ZERO target/reference/corruption-label/ID features (T24, T33)."""
    bad = []
    for name in feature_names:
        low = str(name).lower()
        for tok in FORBIDDEN_FEATURE_TOKENS:
            if tok in low:
                bad.append((name, tok))
    if bad:
        raise ValueError(f"Forbidden inference features detected (T24/T33 violation): {bad}")


def extract_raw_image_qc_features(
    pre: np.ndarray,
    early: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    early_delay_s: float = -1.0,
    timing_known: bool = False,
) -> Dict[str, float]:
    """Extract strictly label-free raw pre+early image QC descriptors (no mask, no reference, no late!)."""
    anch = compute_foreground_anchor(pre)
    if (not anch.valid) or (not np.all(np.isfinite(early))):
        return {
            "raw_pre_fg_frac": 0.0,
            "raw_pre_early_ncc": 0.0,
            "raw_pre_early_ngf_loss": 1.0,
            "raw_log_ratio_med": 0.0,
            "raw_log_ratio_mad": 1.0,
            "raw_high_grad_mismatch": 1.0,
            "raw_noise_proxy": 1.0,
            "spacing_d_mm": float(spacing_dhw_mm[0]),
            "spacing_h_mm": float(spacing_dhw_mm[1]),
            "spacing_w_mm": float(spacing_dhw_mm[2]),
            "timing_known": 1.0 if timing_known else 0.0,
            "early_delay_norm": float(early_delay_s / 180.0) if (timing_known and early_delay_s > 0) else 0.0,
        }

    a0 = float(anch.anchor)
    s0 = np.maximum(pre.astype(np.float32), 0.0)
    s1 = np.maximum(early.astype(np.float32), 0.0)
    fg = s0 > (0.10 * a0)
    fg_frac = float(fg.mean())

    # Normalized cross-correlation inside foreground
    p_fg = s0[fg]
    e_fg = s1[fg]
    if p_fg.size > 32:
        p0 = p_fg - p_fg.mean()
        e0 = e_fg - e_fg.mean()
        ncc = float(np.dot(p0, e0) / (np.linalg.norm(p0) * np.linalg.norm(e0) + 1e-8))
        pos_both = (s0 > 0.12 * a0) & (s1 > 0.05 * a0)
        if int(pos_both.sum()) > 32:
            lr = np.log(np.maximum(s1[pos_both], 1e-6) / np.maximum(s0[pos_both], 1e-6))
            lr_med = float(np.median(lr))
            lr_mad = float(1.4826 * np.median(np.abs(lr - lr_med)))
        else:
            lr_med, lr_mad = 0.0, 1.0
    else:
        ncc, lr_med, lr_mad = 0.0, 0.0, 1.0

    # Fast finite-difference NGF alignment loss & high-frequency noise proxy
    p_n = np.clip(s0 / a0, 0.0, 4.0) / 4.0
    e_n = np.clip(s1 / max(float(np.percentile(e_fg, 75.0)) if e_fg.size > 16 else a0, 1e-5), 0.0, 4.0) / 4.0
    gd0 = p_n[2:, 1:-1, 1:-1] - p_n[:-2, 1:-1, 1:-1]
    gh0 = p_n[1:-1, 2:, 1:-1] - p_n[1:-1, :-2, 1:-1]
    gw0 = p_n[1:-1, 1:-1, 2:] - p_n[1:-1, 1:-1, :-2]
    gd1 = e_n[2:, 1:-1, 1:-1] - e_n[:-2, 1:-1, 1:-1]
    gh1 = e_n[1:-1, 2:, 1:-1] - e_n[1:-1, :-2, 1:-1]
    gw1 = e_n[1:-1, 1:-1, 2:] - e_n[1:-1, 1:-1, :-2]
    eps2 = 0.03 * 0.03
    n0 = np.sqrt(gd0 * gd0 + gh0 * gh0 + gw0 * gw0 + eps2)
    n1 = np.sqrt(gd1 * gd1 + gh1 * gh1 + gw1 * gw1 + eps2)
    dot = (gd0 * gd1 + gh0 * gh1 + gw0 * gw1) / (n0 * n1)
    fg_in = fg[1:-1, 1:-1, 1:-1]
    if np.any(fg_in):
        ngf_loss = float(np.mean(1.0 - dot[fg_in] ** 2))
        g_mag0 = np.sqrt(gd0 * gd0 + gh0 * gh0 + gw0 * gw0)
        hi_g = fg_in & (g_mag0 > float(np.percentile(g_mag0[fg_in], 75.0)))
        hi_mismatch = float(np.mean(np.abs(e_n[1:-1, 1:-1, 1:-1][hi_g] - p_n[1:-1, 1:-1, 1:-1][hi_g]))) if np.any(hi_g) else 0.0
    else:
        ngf_loss, hi_mismatch = 1.0, 1.0

    # High-frequency Laplacian noise proxy inside foreground (MAD of 3D discrete Laplacian)
    lap = (
        p_n[2:, 1:-1, 1:-1] + p_n[:-2, 1:-1, 1:-1]
        + p_n[1:-1, 2:, 1:-1] + p_n[1:-1, :-2, 1:-1]
        + p_n[1:-1, 1:-1, 2:] + p_n[1:-1, 1:-1, :-2]
        - 6.0 * p_n[1:-1, 1:-1, 1:-1]
    )
    noise_proxy = float(1.4826 * np.median(np.abs(lap[fg_in] - np.median(lap[fg_in])))) if np.any(fg_in) else 0.0

    return {
        "raw_pre_fg_frac": round(fg_frac, 6),
        "raw_pre_early_ncc": round(float(np.clip(ncc, -1.0, 1.0)), 6),
        "raw_pre_early_ngf_loss": round(ngf_loss, 6),
        "raw_log_ratio_med": round(float(np.clip(lr_med, -2.0, 2.0)), 6),
        "raw_log_ratio_mad": round(float(np.clip(lr_mad, 0.0, 3.0)), 6),
        "raw_high_grad_mismatch": round(float(np.clip(hi_mismatch, 0.0, 2.0)), 6),
        "raw_noise_proxy": round(float(np.clip(noise_proxy, 0.0, 2.0)), 6),
        "spacing_d_mm": round(float(spacing_dhw_mm[0]), 4),
        "spacing_h_mm": round(float(spacing_dhw_mm[1]), 4),
        "spacing_w_mm": round(float(spacing_dhw_mm[2]), 4),
        "timing_known": 1.0 if timing_known else 0.0,
        "early_delay_norm": round(float(early_delay_s / 180.0), 4) if (timing_known and early_delay_s > 0) else 0.0,
    }


def extract_action_pair_features(
    raw_qc: Dict[str, float],
    action_meta: Dict[str, object],
    b0_out: Dict[str, object],
    cand_out: Dict[str, object],
    pre: np.ndarray,
    early_corr: np.ndarray,
) -> Dict[str, float]:
    """Compute complete F1/F2/F3 feature dict for candidate action `a` vs baseline `0` (strictly label-free!)."""
    f = dict(raw_qc)
    # Candidate preprocessing diagnostics (F1)
    f["cand_reg_trans_mm"] = round(float(action_meta.get("reg_trans_norm_mm", 0.0)), 5)
    f["cand_reg_rot_deg"] = round(float(action_meta.get("reg_rot_norm_deg", 0.0)), 5)
    f["cand_reg_ngf_gain"] = round(float(action_meta.get("reg_ngf_gain", 0.0)), 6)
    f["cand_reg_valid_overlap"] = round(float(action_meta.get("reg_valid_overlap", 1.0)), 5)
    f["cand_reg_inv_consist_mm"] = round(float(action_meta.get("reg_inv_consist_mm", 0.0)), 6)
    gls = float(action_meta.get("gain_log_scale", 0.0))
    f["cand_gain_abs_log_scale"] = round(abs(gls), 6)
    f["cand_gain_log_scale"] = round(gls, 6)
    f["cand_gain_support_frac"] = round(float(action_meta.get("gain_support_frac", 1.0)), 5)
    f["cand_gain_mad"] = round(min(float(action_meta.get("gain_mad", 0.0)), 3.0), 5)
    f["cand_valid_flag"] = 1.0 if bool(action_meta.get("valid", True)) else 0.0

    # Generic B0 & candidate uncertainty descriptors (F2)
    b0_ent = float(b0_out["seg_prob_entropy"])
    b0_dis = float(b0_out["seg_dice_disagreement"])
    b0_vcv = float(b0_out["seg_vol_cv"])
    b0_vol = float(b0_out["vol_cc"])
    b0_pk = float(b0_out["peak_prob"])
    b0_emp = 1.0 if bool(b0_out["empty_flag"]) else 0.0

    ca_ent = float(cand_out["seg_prob_entropy"])
    ca_dis = float(cand_out["seg_dice_disagreement"])
    ca_vcv = float(cand_out["seg_vol_cv"])
    ca_vol = float(cand_out["vol_cc"])
    ca_pk = float(cand_out["peak_prob"])
    ca_emp = 1.0 if bool(cand_out["empty_flag"]) else 0.0

    f["b0_prob_entropy"] = round(b0_ent, 6)
    f["b0_ens_disagreement"] = round(b0_dis, 6)
    f["b0_vol_cv"] = round(min(b0_vcv, 5.0), 6)
    f["b0_log_vol_cc"] = round(math.log1p(max(b0_vol, 0.0)), 6)
    f["b0_peak_prob"] = round(b0_pk, 6)
    f["b0_empty_flag"] = b0_emp

    f["cand_prob_entropy"] = round(ca_ent, 6)
    f["cand_ens_disagreement"] = round(ca_dis, 6)
    f["cand_vol_cv"] = round(min(ca_vcv, 5.0), 6)
    f["cand_log_vol_cc"] = round(math.log1p(max(ca_vol, 0.0)), 6)
    f["cand_peak_prob"] = round(ca_pk, 6)
    f["cand_empty_flag"] = ca_emp

    # Paired action-response descriptors (F3)
    f["delta_prob_entropy"] = round(ca_ent - b0_ent, 6)
    f["delta_ens_disagreement"] = round(ca_dis - b0_dis, 6)
    f["delta_vol_cv"] = round(min(ca_vcv, 5.0) - min(b0_vcv, 5.0), 6)
    f["delta_peak_prob"] = round(ca_pk - b0_pk, 6)

    m0 = b0_out["consensus_mask"] > 0
    ma = cand_out["consensus_mask"] > 0
    s0_m = int(m0.sum())
    sa_m = int(ma.sum())
    inter = int((m0 & ma).sum())
    union = s0_m + sa_m - inter
    if s0_m == 0 and sa_m == 0:
        m_dice, m_iou = 1.0, 1.0
    elif s0_m == 0 or sa_m == 0:
        m_dice, m_iou = 0.0, 0.0
    else:
        m_dice = float(2.0 * inter / (s0_m + sa_m))
        m_iou = float(inter / max(union, 1))

    p0 = b0_out["mean_prob"]
    pa = cand_out["mean_prob"]
    supp_u = (p0 >= 0.05) | (pa >= 0.05)
    prob_l1 = float(np.abs(pa[supp_u] - p0[supp_u]).mean()) if np.any(supp_u) else 0.0

    c0 = np.array(b0_out["centroid_mm"], dtype=np.float64)
    ca = np.array(cand_out["centroid_mm"], dtype=np.float64)
    cent_shift = float(np.linalg.norm(ca - c0)) if (s0_m > 0 and sa_m > 0) else 0.0

    # Label-free enhancement contrast ratio inside predicted candidate mask vs breast foreground
    anch = compute_foreground_anchor(pre)
    if sa_m > 0 and anch.valid:
        a0_v = float(anch.anchor)
        enh_in = float(np.mean((early_corr[ma] - pre[ma]) / max(a0_v, 1e-5)))
        enh_ratio = float(np.clip(enh_in, -2.0, 6.0))
    else:
        enh_ratio = 0.0

    f["mask_0_vs_a_overlap"] = round(m_dice, 6)
    f["mask_0_vs_a_iou"] = round(m_iou, 6)
    f["signed_log_vol_ratio"] = round(float(math.log((ca_vol + 0.1) / (b0_vol + 0.1))), 6)
    f["abs_vol_change_cc"] = round(abs(ca_vol - b0_vol), 6)
    f["prob_l1_shift_union"] = round(prob_l1, 6)
    f["centroid_shift_mm"] = round(min(cent_shift, 100.0), 5)
    f["recovered_from_empty_flag"] = 1.0 if (b0_emp > 0.5 and ca_emp < 0.5) else 0.0
    f["collapsed_to_empty_flag"] = 1.0 if (b0_emp < 0.5 and ca_emp > 0.5) else 0.0
    f["cand_enh_contrast_ratio"] = round(enh_ratio, 6)

    assert_no_forbidden_features(list(f.keys()))
    return f


# ---------------------------------------------------------------------------
# 2. RecoverGuardSelector (Action-Specific Ridge, Patient-Grouped 5-Fold CV)
# ---------------------------------------------------------------------------

class RecoverGuardSelector:
    """Bounded action-specific paired-gain predictor (Ridge) + deterministic selector.

    Fits one Ridge(alpha) per non-identity action a in {G_robust_gain, R_weighted_ngf, RG_seq}
    to predict paired Dice gain Delta_a = Dice_a - Dice_0 from label-free features.
    """

    def __init__(
        self,
        feature_variant: str = "F3_action_response",
        alpha_grid: Sequence[float] = (0.1, 1.0, 10.0),
        lambda_cost: float = 0.0,
        action_costs: Optional[Dict[str, float]] = None,
        z_clip: Optional[float] = None,
    ):
        if feature_variant not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_variant: {feature_variant}")
        self.feature_variant = feature_variant
        self.feature_cols = list(FEATURE_SETS[feature_variant])
        assert_no_forbidden_features(self.feature_cols)
        self.alpha_grid = [float(a) for a in alpha_grid]
        self.lambda_cost = float(lambda_cost)
        self.z_clip = None if z_clip is None else float(z_clip)
        self.action_costs = action_costs or {"0_identity": 0.0, "G_robust_gain": 0.005, "R_weighted_ngf": 0.05, "RG_seq": 0.055}

        self.best_alpha_by_action: Dict[str, float] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.models: Dict[str, Ridge] = {}
        self.cv_summary: Dict[str, object] = {}
        self.is_fitted: bool = False

    @staticmethod
    def _equal_patient_weights(patient_keys: np.ndarray) -> np.ndarray:
        vals, counts = np.unique(patient_keys, return_counts=True)
        cnt_map = dict(zip(vals.tolist(), counts.tolist()))
        w = np.array([1.0 / float(cnt_map[p]) for p in patient_keys.tolist()], dtype=np.float64)
        return w * (len(w) / max(float(w.sum()), 1e-12))

    def fit_grouped_cv(
        self,
        df_dev: pd.DataFrame,
        n_splits: int = 5,
        shuffle_targets_seed: Optional[int] = None,
    ) -> Dict[str, object]:
        """Fit action-specific Ridge models strictly via patient-grouped CV on dev table.

        `df_dev` has rows keyed by (patient_key, cond_id, action) with label-free feature columns
        plus dev-only supervision column `delta_dice` (= Dice_a - Dice_0).
        If `shuffle_targets_seed` is provided, permutes `delta_dice` within dev ONLY as negative-control ablation!
        """
        assert_no_forbidden_features(self.feature_cols)
        unique_patients = sorted(df_dev["patient_key"].astype(str).unique().tolist())
        n_pat = len(unique_patients)
        eff_splits = min(n_splits, max(2, n_pat))
        gkf = GroupKFold(n_splits=eff_splits)

        oof_preds_all: Dict[Tuple[str, str, str], float] = {}
        cv_report: Dict[str, object] = {
            "feature_variant": self.feature_variant,
            "n_features": len(self.feature_cols),
            "n_dev_patients": n_pat,
            "n_splits": eff_splits,
            "shuffled_dev_control": shuffle_targets_seed is not None,
            "actions": {},
        }

        rng_shuf = np.random.default_rng(shuffle_targets_seed) if shuffle_targets_seed is not None else None

        for act in NON_IDENTITY_ACTIONS:
            sub = df_dev[df_dev["action"] == act].reset_index(drop=True)
            X = sub[self.feature_cols].to_numpy(dtype=np.float64)
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            y = sub["delta_dice"].to_numpy(dtype=np.float64)
            if rng_shuf is not None:
                y = rng_shuf.permutation(y)
            groups = sub["patient_key"].astype(str).to_numpy()
            weights = self._equal_patient_weights(groups)

            best_alpha = self.alpha_grid[0]
            best_mse = float("inf")
            best_oof = np.zeros_like(y)
            alpha_scores = {}

            for alpha in self.alpha_grid:
                oof_pred = np.zeros_like(y)
                fold_coefs = []
                for tr_idx, va_idx in gkf.split(X, y, groups=groups):
                    # Verify zero patient overlap between train and val fold (T25, T27)
                    tr_pats = set(groups[tr_idx].tolist())
                    va_pats = set(groups[va_idx].tolist())
                    assert tr_pats.isdisjoint(va_pats), "Patient leakage detected inside GroupKFold!"

                    sc = StandardScaler()
                    X_tr = sc.fit_transform(X[tr_idx])
                    X_va = sc.transform(X[va_idx])
                    if self.z_clip is not None:
                        X_tr = np.clip(X_tr, -self.z_clip, self.z_clip)
                        X_va = np.clip(X_va, -self.z_clip, self.z_clip)
                    reg = Ridge(alpha=float(alpha))
                    reg.fit(X_tr, y[tr_idx], sample_weight=weights[tr_idx])
                    oof_pred[va_idx] = np.clip(reg.predict(X_va), -1.0, 1.0)
                    fold_coefs.append(reg.coef_.copy())

                w_mse = float(np.average((y - oof_pred) ** 2, weights=weights))
                w_mae = float(np.average(np.abs(y - oof_pred), weights=weights))
                alpha_scores[str(alpha)] = {"weighted_mse": round(w_mse, 6), "weighted_mae": round(w_mae, 6)}
                if w_mse < best_mse:
                    best_mse = w_mse
                    best_alpha = float(alpha)
                    best_oof = oof_pred.copy()
                    best_fold_coefs = np.stack(fold_coefs, axis=0)

            # Fit final frozen scaler + Ridge on all dev rows for this action
            sc_final = StandardScaler()
            X_all_s = sc_final.fit_transform(X)
            if self.z_clip is not None:
                X_all_s = np.clip(X_all_s, -self.z_clip, self.z_clip)
            reg_final = Ridge(alpha=best_alpha)
            reg_final.fit(X_all_s, y, sample_weight=weights)

            self.best_alpha_by_action[act] = best_alpha
            self.scalers[act] = sc_final
            self.models[act] = reg_final

            for i_row in range(len(sub)):
                key = (str(sub.loc[i_row, "patient_key"]), str(sub.loc[i_row, "cond_id"]), act)
                oof_preds_all[key] = float(best_oof[i_row])

            # Coefficient stability across folds (top-5 features by |coef|)
            coef_map = {c: round(float(v), 5) for c, v in zip(self.feature_cols, reg_final.coef_.tolist())}
            coef_std = {c: round(float(v), 5) for c, v in zip(self.feature_cols, np.std(best_fold_coefs, axis=0).tolist())}
            top_feats = sorted(coef_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]

            cv_report["actions"][act] = {
                "best_alpha": best_alpha,
                "alpha_grid_scores": alpha_scores,
                "oof_weighted_mae": round(float(np.average(np.abs(y - best_oof), weights=weights)), 5),
                "oof_weighted_mse": round(best_mse, 6),
                "intercept": round(float(reg_final.intercept_), 5),
                "top_features_coef": dict(top_feats),
                "coef_fold_std": {k: coef_std[k] for k, _ in top_feats},
            }

        self.cv_summary = cv_report
        self.is_fitted = True
        return {"cv_report": cv_report, "oof_preds": oof_preds_all}

    def predict_action_gains(self, action_feature_map: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Predict clipped paired gain g_a(z) in [-1, 1] for every valid non-identity candidate action."""
        if not self.is_fitted:
            raise RuntimeError("RecoverGuardSelector must be fitted before prediction.")
        preds: Dict[str, float] = {"0_identity": 0.0}
        for act in NON_IDENTITY_ACTIONS:
            if act not in action_feature_map:
                preds[act] = float("-inf")
                continue
            fdict = action_feature_map[act]
            if float(fdict.get("cand_valid_flag", 1.0)) < 0.5:
                preds[act] = float("-inf")
                continue
            x = np.array([[float(fdict.get(c, 0.0)) for c in self.feature_cols]], dtype=np.float64)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            xs = self.scalers[act].transform(x)
            if self.z_clip is not None:
                xs = np.clip(xs, -self.z_clip, self.z_clip)
            g_hat = float(np.clip(self.models[act].predict(xs)[0], -1.0, 1.0))
            preds[act] = g_hat
        return preds

    def select_action(self, pred_gains: Dict[str, float]) -> Tuple[str, float]:
        """Deterministic selection a*(x) = argmax_{a valid nonzero} (g_a - lambda_cost * c_a) if > 0 else 0_identity.

        Tie-breaking strictly follows ACTION_PRIORITY (lower cost first, then fixed ID -> T23).
        """
        best_act = "0_identity"
        best_util = 0.0
        best_gain = 0.0

        # Evaluate in deterministic priority order so ties keep lower priority index!
        for act in sorted(NON_IDENTITY_ACTIONS, key=lambda a: ACTION_PRIORITY[a]):
            g_a = float(pred_gains.get(act, float("-inf")))
            if not math.isfinite(g_a):
                continue
            util = g_a - self.lambda_cost * float(self.action_costs.get(act, 0.0))
            if util > best_util + 1e-12:
                best_util = util
                best_act = act
                best_gain = g_a
        return best_act, best_gain

    def to_serializable_dict(self) -> Dict[str, object]:
        return {
            "feature_variant": self.feature_variant,
            "feature_cols": self.feature_cols,
            "lambda_cost": self.lambda_cost,
            "z_clip": self.z_clip,
            "action_costs": self.action_costs,
            "best_alpha_by_action": self.best_alpha_by_action,
            "cv_summary": self.cv_summary,
            "actions": {
                act: {
                    "scaler_mean": self.scalers[act].mean_.tolist(),
                    "scaler_scale": self.scalers[act].scale_.tolist(),
                    "ridge_coef": self.models[act].coef_.tolist(),
                    "ridge_intercept": float(self.models[act].intercept_),
                }
                for act in NON_IDENTITY_ACTIONS
            },
        }

    @classmethod
    def from_serializable_dict(cls, d: Dict[str, object]) -> "RecoverGuardSelector":
        obj = cls(
            feature_variant=str(d["feature_variant"]),
            lambda_cost=float(d["lambda_cost"]),
            action_costs=dict(d["action_costs"]),
            z_clip=None if d.get("z_clip") is None else float(d["z_clip"]),
        )
        obj.best_alpha_by_action = {k: float(v) for k, v in dict(d["best_alpha_by_action"]).items()}
        obj.cv_summary = dict(d.get("cv_summary", {}))
        for act in NON_IDENTITY_ACTIONS:
            ad = d["actions"][act]
            sc = StandardScaler()
            sc.mean_ = np.array(ad["scaler_mean"], dtype=np.float64)
            sc.scale_ = np.array(ad["scaler_scale"], dtype=np.float64)
            sc.var_ = sc.scale_ ** 2
            sc.n_features_in_ = len(obj.feature_cols)
            reg = Ridge(alpha=obj.best_alpha_by_action[act])
            reg.coef_ = np.array(ad["ridge_coef"], dtype=np.float64)
            reg.intercept_ = float(ad["ridge_intercept"])
            reg.n_features_in_ = len(obj.feature_cols)
            obj.scalers[act] = sc
            obj.models[act] = reg
        obj.is_fitted = True
        return obj


# ---------------------------------------------------------------------------
# 3. Fair Generic Uncertainty Comparators (B7 Generic Gate & B13 Calibrated Generic Guard)
# ---------------------------------------------------------------------------

class GenericUncertaintyGateB7:
    """B7 Comparator: Generic uncertainty-based QC/correction gate (NO paired action-delta supervision!).

    Fits a single generic quality estimator predicting absolute Dice_a from generic uncertainty + raw QC
    features (F2), OR gates execution on B0 generic uncertainty (entropy/disagreement) using a threshold
    tuned strictly on dev CV to choose the lowest-uncertainty / highest-predicted-Dice valid candidate.
    """

    def __init__(self, alpha_grid: Sequence[float] = (0.1, 1.0, 10.0)):
        self.feature_cols = [
            "cand_prob_entropy",
            "cand_ens_disagreement",
            "cand_vol_cv",
            "cand_log_vol_cc",
            "cand_peak_prob",
            "cand_empty_flag",
            "raw_pre_early_ncc",
            "raw_pre_early_ngf_loss",
            "raw_log_ratio_mad",
            "raw_noise_proxy",
            "cand_valid_flag",
        ]
        assert_no_forbidden_features(self.feature_cols)
        self.alpha_grid = [float(a) for a in alpha_grid]
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=1.0)
        self.min_margin_tau: float = 0.01
        self.best_alpha: float = 1.0
        self.is_fitted: bool = False

    def fit_dev(self, df_dev_all_actions: pd.DataFrame) -> Dict[str, object]:
        """Fit generic absolute Dice estimator on all valid candidate rows (NO paired action-delta target!)."""
        sub = df_dev_all_actions.reset_index(drop=True)
        X = np.nan_to_num(sub[self.feature_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = sub["dice_action"].to_numpy(dtype=np.float64)
        groups = sub["patient_key"].astype(str).to_numpy()
        gkf = GroupKFold(n_splits=min(5, max(2, len(np.unique(groups)))))

        best_mse = float("inf")
        best_oof = np.zeros_like(y)
        for alpha in self.alpha_grid:
            oof = np.zeros_like(y)
            for tr, va in gkf.split(X, y, groups=groups):
                sc = StandardScaler()
                reg = Ridge(alpha=alpha)
                reg.fit(sc.fit_transform(X[tr]), y[tr])
                oof[va] = np.clip(reg.predict(sc.transform(X[va])), 0.0, 1.0)
            mse = float(np.mean((y - oof) ** 2))
            if mse < best_mse:
                best_mse = mse
                self.best_alpha = float(alpha)
                best_oof = oof.copy()

        self.scaler = StandardScaler()
        self.model = Ridge(alpha=self.best_alpha)
        self.model.fit(self.scaler.fit_transform(X), y)

        # Tune generic margin tau strictly on dev OOF predictions (requiring clean mean Dice >= B0 - 0.01)
        sub_oof = sub[["patient_key", "cond_id", "action", "dice_action", "cand_valid_flag"]].copy()
        sub_oof["pred_dice"] = best_oof
        best_tau = 0.02
        best_stress = -1e9
        for tau in (0.00, 0.01, 0.02, 0.04, 0.06, 0.08):
            clean_d, stress_d = [], []
            for (pk, cid), grp in sub_oof.groupby(["patient_key", "cond_id"]):
                d0_row = grp[grp["action"] == "0_identity"].iloc[0]
                p0 = float(d0_row["pred_dice"])
                chosen_dice = float(d0_row["dice_action"])
                best_p = p0 + tau
                for _, r in grp.iterrows():
                    a = str(r["action"])
                    if a == "0_identity" or float(r["cand_valid_flag"]) < 0.5:
                        continue
                    if float(r["pred_dice"]) > best_p + 1e-12:
                        best_p = float(r["pred_dice"])
                        chosen_dice = float(r["dice_action"])
                if cid == "clean":
                    clean_d.append(chosen_dice)
                else:
                    stress_d.append(chosen_dice)
            # Check clean preservation relative to B0 on dev
            b0_clean = float(sub_oof[(sub_oof["cond_id"] == "clean") & (sub_oof["action"] == "0_identity")]["dice_action"].mean())
            if float(np.mean(clean_d)) >= b0_clean - 0.01 and float(np.mean(stress_d)) > best_stress:
                best_stress = float(np.mean(stress_d))
                best_tau = float(tau)
        self.min_margin_tau = best_tau
        self.is_fitted = True
        return {"best_alpha": self.best_alpha, "oof_mse": round(best_mse, 6), "min_margin_tau": self.min_margin_tau}

    def predict_and_select(self, action_feature_map: Dict[str, Dict[str, float]]) -> Tuple[str, float]:
        if not self.is_fitted:
            raise RuntimeError("GenericUncertaintyGateB7 must be fitted first.")
        p_map: Dict[str, float] = {}
        for act, fd in action_feature_map.items():
            if act != "0_identity" and float(fd.get("cand_valid_flag", 1.0)) < 0.5:
                p_map[act] = float("-inf")
                continue
            x = np.array([[float(fd.get(c, 0.0)) for c in self.feature_cols]], dtype=np.float64)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            p_map[act] = float(np.clip(self.model.predict(self.scaler.transform(x))[0], 0.0, 1.0))

        p0 = p_map.get("0_identity", 0.0)
        best_act = "0_identity"
        best_p = p0 + self.min_margin_tau
        for act in sorted(NON_IDENTITY_ACTIONS, key=lambda a: ACTION_PRIORITY[a]):
            pa = p_map.get(act, float("-inf"))
            if pa > best_p + 1e-12:
                best_p = pa
                best_act = act
        return best_act, float(p_map.get(best_act, p0) - p0)

    def to_serializable_dict(self) -> Dict[str, object]:
        return {
            "feature_cols": self.feature_cols,
            "best_alpha": self.best_alpha,
            "min_margin_tau": self.min_margin_tau,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "ridge_coef": self.model.coef_.tolist(),
            "ridge_intercept": float(self.model.intercept_),
        }

    @classmethod
    def from_serializable_dict(cls, d: Dict[str, object]) -> "GenericUncertaintyGateB7":
        obj = cls()
        obj.best_alpha = float(d["best_alpha"])
        obj.min_margin_tau = float(d["min_margin_tau"])
        obj.scaler = StandardScaler()
        obj.scaler.mean_ = np.array(d["scaler_mean"], dtype=np.float64)
        obj.scaler.scale_ = np.array(d["scaler_scale"], dtype=np.float64)
        obj.scaler.var_ = obj.scaler.scale_ ** 2
        obj.scaler.n_features_in_ = len(obj.feature_cols)
        obj.model = Ridge(alpha=obj.best_alpha)
        obj.model.coef_ = np.array(d["ridge_coef"], dtype=np.float64)
        obj.model.intercept_ = float(d["ridge_intercept"])
        obj.model.n_features_in_ = len(obj.feature_cols)
        obj.is_fitted = True
        return obj


class StandardRegGenericHarmPredictorB13:
    """B13 Comparator: Standard unweighted NGF registration (B3) + Generic QC/uncertainty harm estimator + SAME conformal guard!

    Isolates whether RECOVER-Guard's gain comes strictly from conformal filtering alone vs
    multi-action recoverability + action-response descriptors + enhancement-preserving R/G/RG.
    """

    def __init__(
        self,
        alpha_grid: Sequence[float] = (0.1, 1.0, 10.0),
        feature_variant: str = "F2_generic_unc",
        z_clip: Optional[float] = None,
    ):
        self.feature_variant = str(feature_variant)
        self.feature_cols = list(FEATURE_SETS[self.feature_variant])
        assert_no_forbidden_features(self.feature_cols)
        self.alpha_grid = [float(a) for a in alpha_grid]
        self.z_clip = None if z_clip is None else float(z_clip)
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=1.0)
        self.best_alpha: float = 1.0
        self.is_fitted: bool = False

    def fit_dev(self, df_dev_b3: pd.DataFrame) -> Dict[str, object]:
        sub = df_dev_b3.reset_index(drop=True)
        X = np.nan_to_num(sub[self.feature_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = sub["delta_dice"].to_numpy(dtype=np.float64)  # Dice_B3 - Dice_0
        groups = sub["patient_key"].astype(str).to_numpy()
        w = RecoverGuardSelector._equal_patient_weights(groups)
        gkf = GroupKFold(n_splits=min(5, max(2, len(np.unique(groups)))))

        best_mse = float("inf")
        for alpha in self.alpha_grid:
            oof = np.zeros_like(y)
            for tr, va in gkf.split(X, y, groups=groups):
                sc = StandardScaler()
                X_tr = sc.fit_transform(X[tr])
                X_va = sc.transform(X[va])
                if self.z_clip is not None:
                    X_tr = np.clip(X_tr, -self.z_clip, self.z_clip)
                    X_va = np.clip(X_va, -self.z_clip, self.z_clip)
                reg = Ridge(alpha=alpha)
                reg.fit(X_tr, y[tr], sample_weight=w[tr])
                oof[va] = np.clip(reg.predict(X_va), -1.0, 1.0)
            mse = float(np.average((y - oof) ** 2, weights=w))
            if mse < best_mse:
                best_mse = mse
                self.best_alpha = float(alpha)

        self.scaler = StandardScaler()
        X_s = self.scaler.fit_transform(X)
        if self.z_clip is not None:
            X_s = np.clip(X_s, -self.z_clip, self.z_clip)
        self.model = Ridge(alpha=self.best_alpha)
        self.model.fit(X_s, y, sample_weight=w)
        self.is_fitted = True
        return {"best_alpha": self.best_alpha, "oof_weighted_mse": round(best_mse, 6)}

    def predict_gain_b3(self, fdict_b3: Dict[str, float]) -> float:
        if float(fdict_b3.get("cand_valid_flag", 1.0)) < 0.5:
            return float("-inf")
        x = np.array([[float(fdict_b3.get(c, 0.0)) for c in self.feature_cols]], dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        xs = self.scaler.transform(x)
        if self.z_clip is not None:
            xs = np.clip(xs, -self.z_clip, self.z_clip)
        return float(np.clip(self.model.predict(xs)[0], -1.0, 1.0))

    def to_serializable_dict(self) -> Dict[str, object]:
        return {
            "feature_variant": self.feature_variant,
            "feature_cols": self.feature_cols,
            "z_clip": self.z_clip,
            "best_alpha": self.best_alpha,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "ridge_coef": self.model.coef_.tolist(),
            "ridge_intercept": float(self.model.intercept_),
        }

    @classmethod
    def from_serializable_dict(cls, d: Dict[str, object]) -> "StandardRegGenericHarmPredictorB13":
        obj = cls(
            feature_variant=str(d.get("feature_variant", "F2_generic_unc")),
            z_clip=None if d.get("z_clip") is None else float(d["z_clip"]),
        )
        obj.best_alpha = float(d["best_alpha"])
        obj.scaler = StandardScaler()
        obj.scaler.mean_ = np.array(d["scaler_mean"], dtype=np.float64)
        obj.scaler.scale_ = np.array(d["scaler_scale"], dtype=np.float64)
        obj.scaler.var_ = obj.scaler.scale_ ** 2
        obj.scaler.n_features_in_ = len(obj.feature_cols)
        obj.model = Ridge(alpha=obj.best_alpha)
        obj.model.coef_ = np.array(d["ridge_coef"], dtype=np.float64)
        obj.model.intercept_ = float(d["ridge_intercept"])
        obj.model.n_features_in_ = len(obj.feature_cols)
        obj.is_fitted = True
        return obj


# ---------------------------------------------------------------------------
# 4. Exact Split-Conformal Paired-Loss Harm Guard (V5 Section 4.4, T28-T32)
# ---------------------------------------------------------------------------

@dataclass
class SplitConformalHarmGuard:
    """Exchangeability-qualified one-sided upper prediction bound on selected-action harm H = -Delta_{a*}.

    Exact split-conformal finite-sample guarantee (for FIXED pre-frozen selector a*(x)):
      Calibration scores (patient-level grouped max over locked schedule J):
        s_i = max_{j in J} (H_ij - hhat_ij),  i = 1..n_patients
      Order statistic rank: k = ceil((n + 1) * (1 - alpha))
        q = s_(k)  if 1 <= k <= n  else  +inf   (q = +inf when n == 0 or k > n -> T29!)
      Decision rule at test time:
        Execute a*(x) iff (a*(x) != 0_identity) AND valid(a*) AND (U(x) = hhat(x) + q <= -eta).
        Otherwise fall back to 0_identity.
      Event inclusion proof (T30):
        {exists j in J: executed(x_j) AND H_j > -eta}
        subset {exists j in J: H_j - hhat_j > q} = {s_new > q},
        whose marginal probability across exchangeable patients is <= alpha.
      Scope caveat (T41):
        Does NOT guarantee conditional harm among corrected scans, OOD stress families,
        or non-exchangeable external site/scanner shifts.
    """

    alpha: float = 0.10
    eta: float = 0.00
    rule_name: str = "patient_level_max_over_clean_plus_6_locked_stress"
    n_cal_patients: int = 0
    rank_k: int = 0
    q_quantile: float = float("inf")
    s_min: Optional[float] = None
    s_median: Optional[float] = None
    s_max: Optional[float] = None

    @classmethod
    def fit_patient_grouped_max(
        cls,
        patient_keys: Sequence[str],
        harm_true: Sequence[float],
        harm_pred: Sequence[float],
        alpha: float = 0.10,
        eta: float = 0.00,
        rule_name: str = "patient_level_max_over_clean_plus_6_locked_stress",
    ) -> "SplitConformalHarmGuard":
        """Fit split-conformal quantile q strictly using patient-level maximum residuals (T32)."""
        if len(patient_keys) != len(harm_true) or len(patient_keys) != len(harm_pred):
            raise ValueError("Mismatched lengths for conformal calibration inputs.")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

        by_pat: Dict[str, List[float]] = {}
        for pk, ht, hp in zip(patient_keys, harm_true, harm_pred):
            res = float(ht) - float(hp)
            if not math.isfinite(res):
                res = float("inf")
            by_pat.setdefault(str(pk), []).append(res)

        n = len(by_pat)
        if n == 0:
            return cls(alpha=alpha, eta=eta, rule_name=rule_name, n_cal_patients=0, rank_k=1, q_quantile=float("inf"))

        # Patient-level max nonconformity score (T32: denominator is unique patients n, NEVER replicates!)
        s_pat = np.array([max(vals) for vals in by_pat.values()], dtype=np.float64)
        s_sorted = np.sort(s_pat)
        rank_k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
        if rank_k <= 0:
            q = float(s_sorted[0])
        elif rank_k > n:
            q = float("inf")
        else:
            q = float(s_sorted[rank_k - 1])

        return cls(
            alpha=float(alpha),
            eta=float(eta),
            rule_name=rule_name,
            n_cal_patients=int(n),
            rank_k=int(rank_k),
            q_quantile=q,
            s_min=float(s_sorted[0]) if math.isfinite(s_sorted[0]) else None,
            s_median=float(np.median(s_sorted)) if np.all(np.isfinite(s_sorted)) else None,
            s_max=float(s_sorted[-1]) if math.isfinite(s_sorted[-1]) else None,
        )

    @classmethod
    def fit_mixture_single_draw(
        cls,
        patient_keys: Sequence[str],
        cond_ids: Sequence[str],
        harm_true: Sequence[float],
        harm_pred: Sequence[float],
        alpha: float = 0.10,
        eta: float = 0.00,
        seed: int = 42,
    ) -> "SplitConformalHarmGuard":
        """Secondary diagnostic rule: one fixed deterministic condition draw per calibration patient."""
        by_pat: Dict[str, List[Tuple[str, float, float]]] = {}
        for pk, cid, ht, hp in zip(patient_keys, cond_ids, harm_true, harm_pred):
            by_pat.setdefault(str(pk), []).append((str(cid), float(ht), float(hp)))
        rng = np.random.default_rng(seed)
        p_out, ht_out, hp_out = [], [], []
        for pk in sorted(by_pat.keys()):
            items = sorted(by_pat[pk], key=lambda x: x[0])
            idx = int(rng.integers(0, len(items)))
            p_out.append(pk)
            ht_out.append(items[idx][1])
            hp_out.append(items[idx][2])
        return cls.fit_patient_grouped_max(
            p_out, ht_out, hp_out, alpha=alpha, eta=eta, rule_name="mixture_single_draw_per_patient"
        )

    def upper_harm_bound(self, pred_gain_selected: float) -> float:
        """Compute U(x) = hhat(x) + q = -g_{a*}(z) + q."""
        if (not math.isfinite(self.q_quantile)) or (not math.isfinite(pred_gain_selected)):
            return float("inf")
        return float(-float(pred_gain_selected) + self.q_quantile)

    def decide(
        self,
        selected_action: str,
        pred_gain_selected: float,
        cand_valid: bool = True,
        eta_override: Optional[float] = None,
    ) -> Tuple[str, bool, float]:
        """Apply frozen harm guard to pre-selected action a*(x).

        Returns `(final_action, executed_correction_bool, upper_harm_bound_U)`.
        Deterministic tie handling: executes strictly when U(x) <= -eta (within 1e-12).
        """
        if selected_action == "0_identity" or (not cand_valid):
            return "0_identity", False, 0.0
        eta_use = self.eta if eta_override is None else float(eta_override)
        u_val = self.upper_harm_bound(pred_gain_selected)
        if math.isfinite(u_val) and (u_val <= -eta_use + 1e-12):
            return str(selected_action), True, float(u_val)
        return "0_identity", False, float(u_val)

    def to_dict(self) -> Dict[str, object]:
        return {
            "alpha": self.alpha,
            "eta": self.eta,
            "rule_name": self.rule_name,
            "n_cal_patients": self.n_cal_patients,
            "rank_k": self.rank_k,
            "q_quantile": self.q_quantile if math.isfinite(self.q_quantile) else "inf",
            "s_min": self.s_min,
            "s_median": self.s_median,
            "s_max": self.s_max,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "SplitConformalHarmGuard":
        qv = d["q_quantile"]
        q_float = float("inf") if (qv == "inf" or qv is None) else float(qv)
        return cls(
            alpha=float(d["alpha"]),
            eta=float(d["eta"]),
            rule_name=str(d["rule_name"]),
            n_cal_patients=int(d["n_cal_patients"]),
            rank_k=int(d["rank_k"]),
            q_quantile=q_float,
            s_min=d.get("s_min"),
            s_median=d.get("s_median"),
            s_max=d.get("s_max"),
        )


# ---------------------------------------------------------------------------
# 5. V5.1 Mondrian Action-Stratified Split-Conformal Harm Guard (Geo vs Intensity)
# ---------------------------------------------------------------------------

@dataclass
class MondrianSplitConformalHarmGuard:
    """Action-stratified finite-sample Split-Conformal harm guard separating geometric (R) vs intensity ({G, RG}).

    Exact finite-sample union-bound proof over ALL n unique calibration patients (T47):
      For physical action stratum m in {"geometric", "intensity"} with budget alpha_m = alpha / 2:
        - Single-draw exchangeable rule: draw one deterministic schedule condition J_i per patient i=1..n,
          and set s_i^(m) = (H_{i,J_i} - hhat_{i,J_i}) if stratum(a*(x_{i,J_i})) == m else 0.0.
        - Patient-max simultaneous rule: s_i^(m) = max_{j: stratum(a*(x_{ij})) == m} (H_{ij} - hhat_{ij})
          (0.0 if patient i never selects stratum m).
      Set rank k_m = ceil((n + 1) * (1 - alpha_m)), q_m = s_(k_m)^(m) if 1 <= k_m <= n else +inf.
      Execute a*(x) iff valid AND hhat(x) + q_{stratum(a*)} <= -eta.
      Then for a new exchangeable test patient:
        E_m = {exec AND stratum(a*) == m AND H > -eta} subset {s_new^(m) > q_m} => P(E_m) <= alpha / 2.
      By union bound: P(E_geo U E_int) <= alpha/2 + alpha/2 = alpha!
      Scope caveat (T41): Marginal over exchangeable patients ONLY; NOT conditional on executed scans,
      NOT guaranteed under external site/protocol shift, retrospective replay qualified on I-SPY2 calibration.
    """

    alpha: float = 0.10
    eta: float = 0.00
    rule_name: str = "mondrian_single_draw_stratified_alpha_half"
    n_cal_patients: int = 0
    rank_k_per_stratum: int = 0
    q_geometric: float = float("inf")
    q_intensity: float = float("inf")
    n_active_geo: int = 0
    n_active_int: int = 0

    @classmethod
    def fit_stratified(
        cls,
        patient_keys: Sequence[str],
        cond_ids: Sequence[str],
        selected_actions: Sequence[str],
        harm_true: Sequence[float],
        harm_pred: Sequence[float],
        alpha: float = 0.10,
        eta: float = 0.00,
        mode: str = "single_draw",
        seed: int = 42,
    ) -> "MondrianSplitConformalHarmGuard":
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        if mode not in ("single_draw", "patient_max"):
            raise ValueError(f"Unknown mode: {mode}")

        by_pat: Dict[str, List[Tuple[str, str, float, float]]] = {}
        for pk, cid, act, ht, hp in zip(patient_keys, cond_ids, selected_actions, harm_true, harm_pred):
            by_pat.setdefault(str(pk), []).append((str(cid), str(act), float(ht), float(hp)))

        n = len(by_pat)
        alpha_m = float(alpha) / 2.0
        rank_k = int(math.ceil((n + 1) * (1.0 - alpha_m)))
        rule_name = (
            "mondrian_single_draw_stratified_alpha_half"
            if mode == "single_draw"
            else "mondrian_patient_max_stratified_alpha_half"
        )
        if n == 0 or rank_k > n:
            return cls(
                alpha=float(alpha),
                eta=float(eta),
                rule_name=rule_name,
                n_cal_patients=n,
                rank_k_per_stratum=rank_k,
                q_geometric=float("inf"),
                q_intensity=float("inf"),
            )

        rng = np.random.default_rng(seed)
        s_geo: List[float] = []
        s_int: List[float] = []
        n_act_geo = 0
        n_act_int = 0

        for pk in sorted(by_pat.keys()):
            items = sorted(by_pat[pk], key=lambda x: x[0])
            if mode == "single_draw":
                pick = items[int(rng.integers(0, len(items)))]
                _, act, ht, hp = pick
                st = ACTION_STRATUM.get(act, "identity")
                res = ht - hp
                if not math.isfinite(res):
                    res = float("inf")
                if st == "geometric":
                    s_geo.append(res)
                    s_int.append(0.0)
                    n_act_geo += 1
                elif st == "intensity":
                    s_geo.append(0.0)
                    s_int.append(res)
                    n_act_int += 1
                else:
                    s_geo.append(0.0)
                    s_int.append(0.0)
            else:
                g_vals = [ht - hp for _, act, ht, hp in items if ACTION_STRATUM.get(act) == "geometric"]
                i_vals = [ht - hp for _, act, ht, hp in items if ACTION_STRATUM.get(act) == "intensity"]
                if g_vals:
                    n_act_geo += 1
                    s_geo.append(float(max(g_vals)))
                else:
                    s_geo.append(0.0)
                if i_vals:
                    n_act_int += 1
                    s_int.append(float(max(i_vals)))
                else:
                    s_int.append(0.0)

        q_geo = float(np.sort(np.asarray(s_geo, dtype=np.float64))[rank_k - 1])
        q_int = float(np.sort(np.asarray(s_int, dtype=np.float64))[rank_k - 1])
        return cls(
            alpha=float(alpha),
            eta=float(eta),
            rule_name=rule_name,
            n_cal_patients=n,
            rank_k_per_stratum=rank_k,
            q_geometric=q_geo,
            q_intensity=q_int,
            n_active_geo=n_act_geo,
            n_active_int=n_act_int,
        )

    def quantile_for_action(self, selected_action: str) -> float:
        st = ACTION_STRATUM.get(str(selected_action), "identity")
        if st == "geometric":
            return self.q_geometric
        if st == "intensity":
            return self.q_intensity
        return 0.0

    def upper_harm_bound(self, selected_action: str, pred_gain_selected: float) -> float:
        q = self.quantile_for_action(selected_action)
        if (not math.isfinite(q)) or (not math.isfinite(pred_gain_selected)):
            return float("inf")
        return float(-float(pred_gain_selected) + q)

    def decide(
        self,
        selected_action: str,
        pred_gain_selected: float,
        cand_valid: bool = True,
        eta_override: Optional[float] = None,
    ) -> Tuple[str, bool, float]:
        if selected_action == "0_identity" or (not cand_valid):
            return "0_identity", False, 0.0
        eta_use = self.eta if eta_override is None else float(eta_override)
        u_val = self.upper_harm_bound(selected_action, pred_gain_selected)
        if math.isfinite(u_val) and (u_val <= -eta_use + 1e-12):
            return str(selected_action), True, float(u_val)
        return "0_identity", False, float(u_val)

    def to_dict(self) -> Dict[str, object]:
        return {
            "alpha": self.alpha,
            "eta": self.eta,
            "rule_name": self.rule_name,
            "n_cal_patients": self.n_cal_patients,
            "rank_k_per_stratum": self.rank_k_per_stratum,
            "q_geometric": self.q_geometric if math.isfinite(self.q_geometric) else "inf",
            "q_intensity": self.q_intensity if math.isfinite(self.q_intensity) else "inf",
            "n_active_geo": self.n_active_geo,
            "n_active_int": self.n_active_int,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "MondrianSplitConformalHarmGuard":
        def _fq(v: object) -> float:
            return float("inf") if (v == "inf" or v is None) else float(v)

        return cls(
            alpha=float(d["alpha"]),
            eta=float(d["eta"]),
            rule_name=str(d["rule_name"]),
            n_cal_patients=int(d["n_cal_patients"]),
            rank_k_per_stratum=int(d["rank_k_per_stratum"]),
            q_geometric=_fq(d["q_geometric"]),
            q_intensity=_fq(d["q_intensity"]),
            n_active_geo=int(d.get("n_active_geo", 0)),
            n_active_int=int(d.get("n_active_int", 0)),
        )
