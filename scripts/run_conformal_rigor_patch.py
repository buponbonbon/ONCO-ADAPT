"""Reviewer Patch #2 & #3:
1. Unlabeled Covariate-Shift Importance-Weighted Alpha-Spending Conformal Stopping
   (Tibshirani et al. 2019 density-ratio weighting w(x) = p_target(x)/p_source(x) fitted
   STRICTLY on unlabeled clinical + PK-habitat covariates — ZERO external label access!).
2. Head-to-head comparison against 3 Sequential Stopping Baselines:
   - P0: Fixed Entropy Threshold (heuristic uncertainty stopping)
   - P1: Naive Non-Alpha-Spending Conformal (uncorrected full alpha at both stages)
   - P2: Equal-Split Sequential Conformal (COINS-style alpha/2 equal budget)
   - P3: PK-STOP Lan-DeMets Alpha-Spending Conformal (pure zero-shot external)
   - P4: PK-STOP Unlabeled Covariate-Shift Weighted Alpha-Spending Conformal
3. Cost-Weight (lambda) Sensitivity Sweep generating true Risk-Cost-Coverage Pareto curves.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)


CLINICAL_COLS = ["age", "menopause", "HR", "HER2", "TripleNeg", "HER2pos", "HRposHER2neg", "tum_vol"]
PK_ABBREV_COLS = [
    "ftv_cc_log", "longest_diam_mm", "surf_to_vol_ratio", "bpe_pe_early_med",
    "core_pe_early_mean", "core_pe_early_std", "core_pe_early_p90", "core_high_enh_frac",
    "rim_pe_early_mean", "rim_pe_early_std", "rim_pe_early_p90", "rim_high_enh_frac",
    "bpe_pe_early_mean", "bpe_pe_early_std", "rim_to_core_pe_early",
]


def estimate_unlabeled_covariate_shift_weights(
    x_source_cal: np.ndarray,
    x_target_unlabeled: np.ndarray,
    clip_range: Tuple[float, float] = (0.2, 5.0),
) -> Tuple[np.ndarray, float]:
    """Estimate density-ratio importance weights w(x) = p_target(x) / p_source(x)
    STRICTLY using unlabeled covariates (domain classifier: source=0 vs target=1).

    ZERO outcome labels (y) are ever passed or used.
    """
    scaler = StandardScaler()
    x_all = np.vstack([x_source_cal, x_target_unlabeled])
    x_all = np.nan_to_num(x_all, nan=0.0)
    x_all_s = scaler.fit_transform(x_all)

    d_labels = np.concatenate([np.zeros(len(x_source_cal), dtype=int), np.ones(len(x_target_unlabeled), dtype=int)])
    clf = LogisticRegression(C=0.25, max_iter=1000, random_state=2026)
    clf.fit(x_all_s, d_labels)

    p_tgt_on_cal = np.clip(clf.predict_proba(x_all_s[: len(x_source_cal)])[:, 1], 0.05, 0.95)
    prior_ratio = len(x_source_cal) / max(len(x_target_unlabeled), 1)
    w = (p_tgt_on_cal / (1.0 - p_tgt_on_cal)) * prior_ratio
    w = np.clip(w, clip_range[0], clip_range[1])
    w = w / np.mean(w)  # normalize mean weight to 1.0

    # Effective sample size (ESS) diagnostic
    ess = float((np.sum(w) ** 2) / np.sum(w ** 2))
    return w, ess


def binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def evaluate_stopping_decisions(
    y: np.ndarray,
    decisions: List[Dict],
    early_stage_name: str,
    stage2_name: str,
) -> Dict[str, object]:
    n = len(y)
    early_n = sum(1 for d in decisions if d["stopped_stage"] == early_stage_name and not d["abstained"])
    s2_n = sum(1 for d in decisions if d["stopped_stage"] == stage2_name and not d["abstained"])
    ab_n = sum(1 for d in decisions if d["abstained"])

    cert_idx = [i for i, d in enumerate(decisions) if not d["abstained"]]
    cov = 100.0 * len(cert_idx) / max(n, 1)
    cert_acc = float(np.mean([decisions[i]["predicted_pcr"] == y[i] for i in cert_idx])) if cert_idx else float("nan")

    # Population-level and certified-level asymmetric FN / FP error rates
    pos_all = np.where(y == 1)[0]
    neg_all = np.where(y == 0)[0]
    pos_cert = [i for i in cert_idx if y[i] == 1]
    neg_cert = [i for i in cert_idx if y[i] == 0]

    # Miscoverage rate (standard conformal metric: P(y not in C(x)), abstained sets C={0,1} cover y!)
    fn_miscov = float(np.mean([(not decisions[i]["abstained"]) and (decisions[i]["predicted_pcr"] == 0) for i in pos_all]))
    fp_miscov = float(np.mean([(not decisions[i]["abstained"]) and (decisions[i]["predicted_pcr"] == 1) for i in neg_all]))
    cert_fn = float(np.mean([decisions[i]["predicted_pcr"] == 0 for i in pos_cert])) if pos_cert else 0.0
    cert_fp = float(np.mean([decisions[i]["predicted_pcr"] == 1 for i in neg_cert])) if neg_cert else 0.0

    return {
        "early_stop_pct": round(100.0 * early_n / n, 1),
        "stage2_stop_pct": round(100.0 * s2_n / n, 1),
        "abstain_pct": round(100.0 * ab_n / n, 1),
        "coverage_pct": round(cov, 1),
        "certified_accuracy": round(cert_acc, 4) if not np.isnan(cert_acc) else None,
        "conformal_fn_miscoverage": round(fn_miscov, 4),
        "conformal_fp_miscoverage": round(fp_miscov, 4),
        "certified_only_fn_rate": round(cert_fn, 4),
        "certified_only_fp_rate": round(cert_fp, 4),
        "avg_proxy_cost": round(float(np.mean([d["total_proxy_cost"] for d in decisions])), 4),
    }


def run_entropy_policy(
    p1: np.ndarray,
    p2: np.ndarray,
    ent_thresh_early: float,
    ent_thresh_stage2: float,
    phase_cost: float = 0.15,
) -> List[Dict]:
    h1 = binary_entropy(p1)
    h2 = binary_entropy(p2)
    decs = []
    for i in range(len(p1)):
        if h1[i] <= ent_thresh_early:
            decs.append({
                "stopped_stage": "T0_abbreviated",
                "predicted_pcr": int(p1[i] >= 0.5),
                "abstained": False,
                "total_proxy_cost": 1.0,
            })
        elif h2[i] <= ent_thresh_stage2:
            decs.append({
                "stopped_stage": "T0_full",
                "predicted_pcr": int(p2[i] >= 0.5),
                "abstained": False,
                "total_proxy_cost": 1.0 + phase_cost,
            })
        else:
            decs.append({
                "stopped_stage": "T0_full",
                "predicted_pcr": None,
                "abstained": True,
                "total_proxy_cost": 1.0 + phase_cost,
            })
    return decs


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    # Reload exact frozen G4 predictions for I-SPY2 cal and locked external I-SPY1
    # Need cal probabilities -> re-run lightweight inference strictly from frozen G4 checkpoints
    sys.path.insert(0, str(root / "scripts"))
    import torch
    from torch.utils.data import DataLoader
    from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
    from train_real_multimodal import (
        CLINICAL_COLS as T_CLIN,
        PK_ABBREV_COLS as T_AB,
        PK_DELAYED_COLS as T_DEL,
        PKStopCrossTrialNet,
        RealBreastMultimodalDataset,
        fit_temperature,
        predict_loader,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_splits = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    dev_df = dev_splits.merge(ispy2_pk, on="patient_key", how="inner")
    train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
    cal_df = dev_df[dev_df["split"] == "calibration"].copy().reset_index(drop=True)

    ext_meta = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    ext_pk = pd.read_parquet(root / "data" / "processed" / "ispy1_t0_pk_features.parquet")
    ext_df = ext_meta.merge(ext_pk, on="patient_key", how="inner").reset_index(drop=True)

    pk_full_cols = T_AB + T_DEL
    clin_prep = TrainOnlyTabularPreprocessor(T_CLIN).fit(train_df)
    pk_ab_prep = TrainOnlyTabularPreprocessor(T_AB).fit(train_df)
    pk_full_prep = TrainOnlyTabularPreprocessor(pk_full_cols).fit(train_df)

    x_tr_c, m_tr_c = clin_prep.transform(train_df)
    clin_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=2026)
    clin_lr.fit(np.concatenate([x_tr_c, m_tr_c], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

    def build_loader(sub_df, npz_dir):
        xc, mc = clin_prep.transform(sub_df)
        xpa, _ = pk_ab_prep.transform(sub_df)
        xpf, _ = pk_full_prep.transform(sub_df)
        cp = np.clip(clin_lr.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        cl = np.log(cp / (1.0 - cp)).astype(np.float32)
        ds = RealBreastMultimodalDataset(sub_df, npz_dir, xc, mc, xpa, xpf, cl, augment=False)
        return DataLoader(ds, batch_size=16, shuffle=False)

    ca_loader = build_loader(cal_df, root / "data" / "processed" / "ispy2_t0")
    ext_loader = build_loader(ext_df, root / "data" / "processed" / "ispy1_t0")
    y_ca = cal_df["label_pcr"].to_numpy(dtype=np.int64)
    y_ext = ext_df["label_pcr"].to_numpy(dtype=np.int64)

    # Load frozen G4 PK_STOP_full ensemble
    mcfg = dict(num_clin=len(T_CLIN), num_pk_ab=len(T_AB), num_pk_full=len(pk_full_cols), use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True)
    models = []
    for s in (17, 29, 43):
        m = PKStopCrossTrialNet(**mcfg).to(device)
        m.load_state_dict(torch.load(root / "artifacts" / "checkpoints_g4" / f"PK_STOP_full_seed{s}.pt", map_location=device, weights_only=True))
        m.eval()
        models.append(m)

    def run_ens(loader):
        ps = [predict_loader(m, loader, device, mc_samples=16) for m in models]
        out = {k: np.mean([p[k] for p in ps], axis=0) for k in ps[0]}
        out["unc_ab"] = out["unc_ab"] + np.std([p["prob_ab"] for p in ps], axis=0)
        out["unc_full"] = out["unc_full"] + np.std([p["prob_full"] for p in ps], axis=0)
        return out

    ca_o = run_ens(ca_loader)
    ex_o = run_ens(ext_loader)
    t_ab = fit_temperature(ca_o["logit_ab"], y_ca)
    t_fu = fit_temperature(ca_o["logit_full"], y_ca)
    ca_p_ab = 1.0 / (1.0 + np.exp(-ca_o["logit_ab"] / t_ab))
    ca_p_fu = 1.0 / (1.0 + np.exp(-ca_o["logit_full"] / t_fu))
    ex_p_ab = 1.0 / (1.0 + np.exp(-ex_o["logit_ab"] / t_ab))
    ex_p_fu = 1.0 / (1.0 + np.exp(-ex_o["logit_full"] / t_fu))

    # Estimate UNLABELED covariate-shift weights w(x) strictly from clinical + abbreviated PK covariates!
    cov_cols = CLINICAL_COLS + PK_ABBREV_COLS
    w_cal, ess = estimate_unlabeled_covariate_shift_weights(
        cal_df[cov_cols].to_numpy(dtype=np.float64),
        ext_df[cov_cols].to_numpy(dtype=np.float64),
    )

    def run_conformal_variant(a1_fn, a1_fp, a2_fn, a2_fp, weights=None, cost_weight=0.10):
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25)
        ctrl.fit_stage("T0_abbreviated", y_ca, ca_p_ab, ca_o["unc_ab"], shift_weights=weights, alpha_fn_override=a1_fn, alpha_fp_override=a1_fp)
        ctrl.fit_stage("T0_full", y_ca, ca_p_fu, ca_o["unc_full"], shift_weights=weights, alpha_fn_override=a2_fn, alpha_fp_override=a2_fp)
        pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=cost_weight)
        decs = []
        for i in range(len(y_ext)):
            decs.append(
                pol.decide_patient(
                    stage_probs={"T0_abbreviated": float(ex_p_ab[i]), "T0_full": float(ex_p_fu[i])},
                    stage_uncs={"T0_abbreviated": float(ex_o["unc_ab"][i]), "T0_full": float(ex_o["unc_full"][i])},
                    stage_voi={"T0_full": float(ex_o["voi_upgrade"][i]) + 0.05},
                    visit_order=["T0"],
                    any_data_observed=True,
                )
            )
        return evaluate_stopping_decisions(y_ext, decs, "T0_abbreviated", "T0_full")

    # Match P0 Entropy threshold on I-SPY2 calibration to similar ~50% coverage for fair comparison
    cal_h1 = binary_entropy(ca_p_ab)
    cal_h2 = binary_entropy(ca_p_fu)
    p0_decs = run_entropy_policy(ex_p_ab, ex_p_fu, float(np.percentile(cal_h1, 40)), float(np.percentile(cal_h2, 55)))

    policies = {
        "P0_Fixed_Entropy_Threshold": evaluate_stopping_decisions(y_ext, p0_decs, "T0_abbreviated", "T0_full"),
        "P1_Naive_Conformal_NoAlphaSpending": run_conformal_variant(0.12, 0.15, 0.12, 0.15, weights=None),
        "P2_COINS_EqualSplit_Conformal": run_conformal_variant(0.06, 0.075, 0.06, 0.075, weights=None),
        "P3_PK_STOP_AlphaSpending_ZeroShot": run_conformal_variant(0.05, 0.06, 0.08, 0.10, weights=None),
        "P4_PK_STOP_ShiftWeighted_Unlabeled": run_conformal_variant(0.05, 0.06, 0.08, 0.10, weights=w_cal),
    }

    # Cost sensitivity sweep (lambda in [0.0, 0.05, 0.15, 0.30, 0.50, 1.0]) on P4 Shift-Weighted
    lambda_sweep = []
    for lam in (0.0, 0.05, 0.15, 0.30, 0.50, 1.0):
        res_l = run_conformal_variant(0.05, 0.06, 0.08, 0.10, weights=w_cal, cost_weight=lam)
        lambda_sweep.append({"lambda_cost": lam, **res_l})

    report = {
        "external_cohort": "TCIA_ISPY1 (N=158)",
        "unlabeled_shift_weight_diagnostics": {
            "n_cal": int(len(w_cal)),
            "effective_sample_size_ess": round(ess, 1),
            "weight_min_max": [round(float(w_cal.min()), 3), round(float(w_cal.max()), 3)],
        },
        "stopping_policy_comparison_ispy1": policies,
        "cost_lambda_sensitivity_sweep": lambda_sweep,
    }

    out = root / "reports" / "g5_conformal_stopping_baselines_and_shift.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
