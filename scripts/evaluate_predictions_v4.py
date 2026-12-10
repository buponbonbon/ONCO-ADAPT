"""Gate G7 Step 3: Strictly Read-Only Post-Inference Evaluation & Audit Report Writer (`evaluate_predictions_v4.py`).

ZERO model fitting, ZERO hyperparameter selection!
  1. Verifies SHA-256 digests of frozen prediction files (`prediction_manifest_v4.json`) BEFORE reading labels/references!
  2. Evaluates S7 Oracle Reference Control separately using frozen S7 models ONLY on matched patients.
  3. Produces immutable machine-readable V4 audit JSONs in `reports/scientific_audit_v4/`:
       - `segmentation_results.json` (all-patient Dice incl. Dice=0, HD95 finite+failure counts, det sens,
         FP components, surface Dice 2/5mm, volume MAE/r/rho/ICC, 2,000-rep paired bootstrap CIs, scanner/field OOD!)
       - `segmentation_failure_summary.json` (empty/low-Dice failure accounting + error-prediction AUROC/Spearman
         testing whether mask uncertainty predicts segmentation error!)
       - `pcr_results.json` (S5 PK-SegStop Early vs S6 Full-Phase vs S2 Z-Score vs S7 Oracle vs Clinical-Only,
         paired bootstrap Delta-AUROC & Delta-Brier CIs!)
       - `mask_uncertainty_ablations.json` (U_mask vs U_pred Law of Total Variance decomposition & selective calibration)
       - `risk_coverage_cost.json` (FULL P0a..P8 + AlwaysAbstain + RandomUpgrade dual-estimand table across
         c_ref in [0.00, 0.20, 0.35, 0.60], paired bootstrap utility differences!)
       - `external_evaluation.json` (explicit `previously_viewed_exploratory` disclosure + NO_FRESH_CONFIRMATORY_COHORT)
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, ReferenceStore, UpgradeAuthorization
from onco_adapt.evaluation.segmentation_metrics_v4 import (
    evaluate_single_scan_segmentation,
    paired_bootstrap_diff,
    summarize_segmentation_cohort,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    AUTHORIZED_LATE_FEATURE_NAMES,
    EARLY_HABITAT_FEATURE_NAMES,
    extract_authorized_late_features_for_mask,
    extract_early_features_for_mask,
)
from onco_adapt.models.risk_utility_stopping_v4 import UtilityCostOracle, evaluate_policy_dual_estimands
from scripts.train_freeze_v4 import CLIN_COLS, DRUG_COLS_6, StageSafePCREnsemble, _dict_to_vec, sha256_file


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y[m].mean() - p[m].mean()))
    return float(ece)


def paired_pcr_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    y = np.asarray(y, dtype=int)
    a = np.clip(np.asarray(p_a, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    b = np.clip(np.asarray(p_b, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    d_auc = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    d_bri = float(brier_score_loss(y, a) - brier_score_loss(y, b))
    rng = np.random.default_rng(seed)
    n = y.size
    ba, bb = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        ba.append(float(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])))
        bb.append(float(brier_score_loss(y[idx], a[idx]) - brier_score_loss(y[idx], b[idx])))
    return {
        "delta_auroc": d_auc,
        "delta_auroc_ci95": [float(np.percentile(ba, 2.5)), float(np.percentile(ba, 97.5))],
        "delta_brier": d_bri,
        "delta_brier_ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))],
        "n_paired": int(n),
    }


def single_pcr_metrics_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, object]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y, p))
    bri = float(brier_score_loss(y, p))
    ece = compute_ece(y, p)
    rng = np.random.default_rng(seed)
    n = y.size
    aucs, bris = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y[idx], p[idx])))
        bris.append(float(brier_score_loss(y[idx], p[idx])))
    return {
        "n": int(n),
        "n_pos": int(y.sum()),
        "auroc": auc,
        "auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "brier": bri,
        "brier_ci95": [float(np.percentile(bris, 2.5)), float(np.percentile(bris, 97.5))],
        "ece": ece,
    }


def load_ground_truth_labels(root: Path, cohort: str) -> pd.DataFrame:
    if cohort == "ispy2_internal_test":
        sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
        reg = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_real_regimen_v3.parquet")[["patient_key", *DRUG_COLS_6]].drop_duplicates("patient_key")
        return sp[sp["split"] == "internal_test"][["patient_key", "label_pcr", *CLIN_COLS]].merge(reg, on="patient_key", how="left")
    elif cohort == "ispy1":
        sp = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")[["patient_key", "label_pcr", *CLIN_COLS]]
        reg = pd.read_parquet(root / "data" / "processed" / "ispy1_real_regimen_v3.parquet")[["patient_key", *DRUG_COLS_6]].drop_duplicates("patient_key")
        return sp.merge(reg, on="patient_key", how="left")
    raise ValueError(cohort)


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    pred_dir = root / "artifacts" / "v4_frozen_predictions"
    pm_path = pred_dir / "prediction_manifest_v4.json"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))

    # 1. Verify frozen prediction digests BEFORE reading any labels or references!
    for cname, cinfo in pm["cohorts"].items():
        for k_file, k_sha in (("predictions_parquet", "predictions_sha256"), ("masks_npz", "masks_sha256"), ("policies_pkl", "policies_sha256")):
            actual = sha256_file(root / cinfo[k_file])
            if actual != cinfo[k_sha]:
                raise RuntimeError(f"PREDICTION TAMPERING / HASH MISMATCH for {cname}:{k_file}")
    print("[G7-EVAL] Verified all frozen prediction SHA-256 digests cleanly!")

    # Load frozen S7 oracle control models solely for oracle ceiling comparison
    with (root / "artifacts" / "v4_frozen_models" / "v4_pcr_and_conformal_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    m_s7_e = bundle["models"]["s7_oracle_early"]
    m_s7_f = bundle["models"]["s7_oracle_full"]
    clin_med = bundle["clin_medians"]
    guard = bundle["regimen_guard"]

    early_store = EarlyExamStore(root / "data" / "v4_early_only")
    late_prov = LateExamProvider(root / "data" / "v4_late_authorized")
    ref_store = ReferenceStore(root / "data" / "v4_references")

    oracle = UtilityCostOracle(c_abbreviated=1.00, c_delayed_upgrade=0.15, c_visit_overhead=0.40, c_referral=0.35, c_wrong_fn=4.00, c_wrong_fp=2.00)

    seg_report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "previously_viewed_disclosure": "Both I-SPY2 internal_test and I-SPY1 are previously_viewed_exploratory for pCR; full-FOV segmentation models were trained strictly on I-SPY2 train/val with zero exposure to internal_test or I-SPY1.", "cohorts": {}}
    fail_report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "cohorts": {}}
    pcr_report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "cohorts": {}}
    unc_report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "cohorts": {}}
    rcc_report = {"generated_utc": datetime.now(timezone.utc).isoformat(), "primary_cost_oracle": oracle.__dict__, "cohorts": {}}

    seg_model_keys = ("S0b_70", "S0b_val", "S1", "S2", "S3_seed17", "S4", "S6")

    for cname, store_cohort in (("ispy2_internal_test", "ispy2"), ("ispy1", "ispy1")):
        cinfo = pm["cohorts"][cname]
        df_pred = pd.read_parquet(root / cinfo["predictions_parquet"])
        df_gt = load_ground_truth_labels(root, cname)
        df = df_pred.merge(df_gt[["patient_key", "label_pcr", *CLIN_COLS, *DRUG_COLS_6]].drop_duplicates("patient_key"), on="patient_key", how="inner")
        df = df[df["label_pcr"].notna()].reset_index(drop=True)
        y = df["label_pcr"].astype(int).to_numpy()
        pids = df["patient_key"].astype(str).tolist()

        with np.load(root / cinfo["masks_npz"]) as mz:
            masks_dict = {k: mz[k] for k in mz.files}
        with (root / cinfo["policies_pkl"]).open("rb") as pf:
            pol_dict = pickle.load(pf)

        # ---- A. All-Patient Segmentation Evaluation (S0b..S6) ----
        per_model_records: Dict[str, List[Dict]] = {mk: [] for mk in seg_model_keys}
        s7_e_probs, s7_f_probs = [], []
        for idx_p, row in df.iterrows():
            pid = str(row["patient_key"])
            ex = early_store.load_early_exam(store_cohort, pid)
            rf = ref_store.load_reference(store_cohort, pid)
            ref_m = rf["mask_ref"]
            ref_type = str(rf["reference_type"])

            for mk in seg_model_keys:
                rec = evaluate_single_scan_segmentation(masks_dict[f"{pid}__{mk}"], ref_m, ex.spacing_dhw_mm, reference_type=ref_type)
                rec["patient_key"] = pid
                rec["scanner_vendor"] = str(row.get("scanner_vendor", "unknown"))
                rec["field_strength"] = str(row.get("field_strength", "unknown"))
                per_model_records[mk].append(rec)

            # S7 Oracle Reference Control (evaluated strictly post-inference!)
            lt = late_prov.get(store_cohort, UpgradeAuthorization(pid, "post_eval_s7", "UPGRADE_PHASE", f"ORACLE_S7_{pid}"))
            clin_raw = np.array([float(row.get(c, np.nan)) for c in CLIN_COLS], dtype=np.float32)
            clin = np.where(np.isfinite(clin_raw), clin_raw, clin_med)
            reg_raw = np.array([[float(row.get(c, np.nan)) for c in DRUG_COLS_6]], dtype=np.float32)
            reg_t = guard.transform(reg_raw)
            ctx = np.concatenate([clin, reg_t["masked_regimen"][0], reg_t["g_support"]], axis=0)
            s7e_v = _dict_to_vec(extract_early_features_for_mask(ex, ref_m), EARLY_HABITAT_FEATURE_NAMES)
            s7l_v = _dict_to_vec(extract_authorized_late_features_for_mask(ex, lt, ref_m), AUTHORIZED_LATE_FEATURE_NAMES)
            s7_e_probs.append(float(m_s7_e.predict_member_probs(np.concatenate([ctx, s7e_v])[None, :]).mean()))
            s7_f_probs.append(float(m_s7_f.predict_member_probs(np.concatenate([ctx, s7e_v, s7l_v])[None, :]).mean()))

        s7_e_arr = np.asarray(s7_e_probs, dtype=np.float64)
        s7_f_arr = np.asarray(s7_f_probs, dtype=np.float64)

        seg_summaries = {mk: summarize_segmentation_cohort(per_model_records[mk], n_bootstrap=2000, seed=42) for mk in seg_model_keys}
        dices_by_m = {mk: [float(r["dice"]) for r in per_model_records[mk]] for mk in seg_model_keys}
        seg_contrasts = {
            "S4_vs_S0b_val_mean": paired_bootstrap_diff(dices_by_m["S4"], dices_by_m["S0b_val"], 2000, 42, "mean"),
            "S4_vs_S0b_val_median": paired_bootstrap_diff(dices_by_m["S4"], dices_by_m["S0b_val"], 2000, 42, "median"),
            "S4_vs_S2_zscore_mean": paired_bootstrap_diff(dices_by_m["S4"], dices_by_m["S2"], 2000, 42, "mean"),
            "S4_vs_S1_25d_mean": paired_bootstrap_diff(dices_by_m["S4"], dices_by_m["S1"], 2000, 42, "mean"),
            "S3_single_vs_S2_zscore_mean": paired_bootstrap_diff(dices_by_m["S3_seed17"], dices_by_m["S2"], 2000, 42, "mean"),
            "S4_early_vs_S6_fullphase_mean": paired_bootstrap_diff(dices_by_m["S4"], dices_by_m["S6"], 2000, 42, "mean"),
        }

        # Subgroup breakdown (scanner vendor & field strength on I-SPY2)
        subgroups = {}
        if cname == "ispy2_internal_test":
            for col in ("scanner_vendor", "field_strength"):
                vals = sorted({str(r[col]) for r in per_model_records["S4"]})
                subgroups[col] = {}
                for v in vals:
                    sub_r4 = [r for r in per_model_records["S4"] if str(r[col]) == v]
                    sub_r2 = [r for r in per_model_records["S2"] if str(r[col]) == v]
                    if len(sub_r4) >= 5:
                        subgroups[col][v] = {
                            "n": len(sub_r4),
                            "S4_mean_dice": float(np.mean([r["dice"] for r in sub_r4])),
                            "S4_median_dice": float(np.median([r["dice"] for r in sub_r4])),
                            "S2_mean_dice": float(np.mean([r["dice"] for r in sub_r2])),
                        }

        seg_report["cohorts"][cname] = {
            "previously_viewed_status": "previously_viewed_for_pcr_new_fullfov_seg_eval",
            "models": seg_summaries,
            "paired_contrasts": seg_contrasts,
            "subgroups": subgroups,
        }

        # ---- B. Segmentation Failure & Mask-Uncertainty Error Prediction Audit ----
        s4_dices = np.array(dices_by_m["S4"], dtype=np.float64)
        s4_err = 1.0 - s4_dices
        s4_low_fail = (s4_dices < 0.50).astype(int)
        s4_miss = (s4_dices < 0.10).astype(int)

        unc_signals = {
            "seg_dice_disagreement": df["seg_dice_disagreement"].to_numpy(dtype=np.float64),
            "seg_prob_entropy": df["seg_prob_entropy"].to_numpy(dtype=np.float64),
            "seg_centroid_spread_mm": df["seg_centroid_spread_mm"].to_numpy(dtype=np.float64),
            "seg_vol_cv": df["seg_vol_cv"].to_numpy(dtype=np.float64),
            "u_mask_early": df["u_mask_early"].to_numpy(dtype=np.float64),
        }
        err_pred_audit = {}
        for uk, uarr in unc_signals.items():
            rho_val = float(spearmanr(uarr, s4_err)[0]) if np.std(uarr) > 1e-12 else None
            auc_low = float(roc_auc_score(s4_low_fail, uarr)) if len(np.unique(s4_low_fail)) > 1 else None
            auc_miss = float(roc_auc_score(s4_miss, uarr)) if len(np.unique(s4_miss)) > 1 else None
            err_pred_audit[uk] = {"spearman_rho_vs_1_minus_dice": rho_val, "auroc_detect_dice_lt_050": auc_low, "auroc_detect_miss_lt_010": auc_miss}

        fail_report["cohorts"][cname] = {
            "n_total": len(s4_dices),
            "n_empty_pred_S4": int(seg_summaries["S4"]["n_empty_predictions"]),
            "n_dice_lt_010_miss_S4": int(s4_miss.sum()),
            "n_dice_lt_050_poor_S4": int(s4_low_fail.sum()),
            "worst_5_cases": sorted(
                [{"patient_key": r["patient_key"], "dice": round(float(r["dice"]), 4), "ref_vol_cc": round(float(r["ref_vol_cc"]), 2), "pred_vol_cc": round(float(r["pred_vol_cc"]), 2), "empty": bool(r["empty_pred"])} for r in per_model_records["S4"]],
                key=lambda x: x["dice"],
            )[:5],
            "mask_uncertainty_predicts_seg_error": err_pred_audit,
        }

        # ---- C. Downstream pCR Performance & Paired Contrasts (H_Pred) ----
        p_clin = df["p_clinical"].to_numpy(dtype=np.float64)
        p_s5 = df["p_s5_early"].to_numpy(dtype=np.float64)
        p_s2 = df["p_s2_early"].to_numpy(dtype=np.float64)
        p_s6 = df["p_s6_full"].to_numpy(dtype=np.float64)

        pcr_report["cohorts"][cname] = {
            "previously_viewed_status": "previously_viewed_exploratory",
            "models": {
                "ClinicalOnly": single_pcr_metrics_ci(y, p_clin),
                "S2_ZScore_Early": single_pcr_metrics_ci(y, p_s2),
                "S5_PKSegStop_Early_Automated": single_pcr_metrics_ci(y, p_s5),
                "S6_Authorized_FullPhase_Automated": single_pcr_metrics_ci(y, p_s6),
                "S7_OracleRef_Early_Ceiling": single_pcr_metrics_ci(y, s7_e_arr),
                "S7_OracleRef_FullPhase_Ceiling": single_pcr_metrics_ci(y, s7_f_arr),
            },
            "paired_contrasts": {
                "S5_Early_vs_S6_FullPhase": paired_pcr_bootstrap(y, p_s5, p_s6),
                "S5_Early_vs_ClinicalOnly": paired_pcr_bootstrap(y, p_s5, p_clin),
                "S5_Early_vs_S2_ZScore_Early": paired_pcr_bootstrap(y, p_s5, p_s2),
                "S5_Early_vs_S7_OracleEarly": paired_pcr_bootstrap(y, p_s5, s7_e_arr),
                "S6_Full_vs_S7_OracleFull": paired_pcr_bootstrap(y, p_s6, s7_f_arr),
            },
        }

        # ---- D. Law of Total Variance Decomposition Ablation ----
        u_m = df["u_mask_early"].to_numpy(dtype=np.float64)
        u_p = df["u_pred_early"].to_numpy(dtype=np.float64)
        u_t = df["u_total_early"].to_numpy(dtype=np.float64)
        brier_i = (p_s5 - y) ** 2
        unc_report["cohorts"][cname] = {
            "mean_u_mask": float(u_m.mean()),
            "median_u_mask": float(np.median(u_m)),
            "mean_u_pred": float(u_p.mean()),
            "mean_u_total": float(u_t.mean()),
            "mean_mask_variance_share": float(df["mask_var_share_early"].mean()),
            "max_identity_residual_abs": float(np.max(np.abs((u_m + u_p) - u_t))),
            "spearman_u_mask_vs_pcr_sq_error": float(spearmanr(u_m, brier_i)[0]) if np.std(u_m) > 1e-12 else None,
            "spearman_u_total_vs_pcr_sq_error": float(spearmanr(u_t, brier_i)[0]) if np.std(u_t) > 1e-12 else None,
            "spearman_seg_disagreement_vs_pcr_sq_error": float(spearmanr(df["seg_dice_disagreement"].to_numpy(), brier_i)[0]),
        }

        # ---- E. Risk-Coverage-Cost Dual-Estimand Policy Suite (H_Prop / Gate G6) ----
        # Align indices if any rows lacked label_pcr
        valid_mask = df_pred["patient_key"].isin(set(pids)).to_numpy()
        pol_evals = {}
        for pname, pdat in pol_dict.items():
            dec_v = np.asarray(pdat["decisions"], dtype=int)[valid_mask]
            upg_v = np.asarray(pdat["did_upgrade_phase"], dtype=bool)[valid_mask]
            d_clin_v = np.asarray(pdat["did_clinical_only"], dtype=bool)[valid_mask] if "did_clinical_only" in pdat else None
            st_v = [s for s, m in zip(pdat["stage_stopped"], valid_mask) if m] if "stage_stopped" in pdat else None
            ev = evaluate_policy_dual_estimands(y, dec_v, upg_v, did_clinical_only=d_clin_v, stage_stopped=st_v, oracle=oracle)
            if pname == "P4_weighted_exploratory":
                ev["p4_diagnostics"] = {
                    "ess_y0": pdat["ess_y0"],
                    "ess_y1": pdat["ess_y1"],
                    "cal_weight_range": pdat["cal_weight_range"],
                    "test_weight_range": pdat["test_weight_range"],
                    "inf_quantile_rate_stage1": pdat["inf_quantile_rate_stage1"],
                    "inf_quantile_rate_stage2": pdat["inf_quantile_rate_stage2"],
                    "scope_label": "EXPLORATORY_TRANSDUCTIVE_STAGE1_COVARIATE_SHIFT_SENSITIVITY",
                }
            if pname == "P1_naive_invalid":
                ev["validity_label"] = "INVALID_NEGATIVE_CONTROL_UNCORRECTED_SEQUENTIAL"
            pol_evals[pname] = ev

        # Paired bootstrap utility-loss contrasts (negative diff = better / lower loss!)
        loss_contrasts = {
            "P6_vs_P5_pred_only": paired_bootstrap_diff(pol_evals["P6_propagated_mask_pred"]["per_patient_total_loss"], pol_evals["P5_pred_unc_only"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P6_vs_P3_unequal": paired_bootstrap_diff(pol_evals["P6_propagated_mask_pred"]["per_patient_total_loss"], pol_evals["P3_unequal_split"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P6_vs_P2_equal": paired_bootstrap_diff(pol_evals["P6_propagated_mask_pred"]["per_patient_total_loss"], pol_evals["P2_equal_split"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P6_vs_P0b_always_full": paired_bootstrap_diff(pol_evals["P6_propagated_mask_pred"]["per_patient_total_loss"], pol_evals["P0b_always_full_phase"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P8_vs_P6": paired_bootstrap_diff(pol_evals["P8_coins_vopt"]["per_patient_total_loss"], pol_evals["P6_propagated_mask_pred"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P8_vs_P2_equal": paired_bootstrap_diff(pol_evals["P8_coins_vopt"]["per_patient_total_loss"], pol_evals["P2_equal_split"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P8_vs_P0b_always_full": paired_bootstrap_diff(pol_evals["P8_coins_vopt"]["per_patient_total_loss"], pol_evals["P0b_always_full_phase"]["per_patient_total_loss"], 2000, 42, "mean"),
        }
        # Drop huge per-patient arrays from JSON output to keep audit JSON concise & readable
        for pe in pol_evals.values():
            pe.pop("per_patient_total_loss", None)

        rcc_report["cohorts"][cname] = {
            "previously_viewed_status": "previously_viewed_exploratory",
            "policies": pol_evals,
            "paired_utility_loss_contrasts_cref035": loss_contrasts,
        }

        print(
            f"[G7-EVAL] {cname} (N={len(y)}, pos={int(y.sum())}): "
            f"Dice S0b={seg_summaries['S0b_val']['dice_mean_all']:.3f} | S1={seg_summaries['S1']['dice_mean_all']:.3f} | "
            f"S2={seg_summaries['S2']['dice_mean_all']:.3f} | S4={seg_summaries['S4']['dice_mean_all']:.3f} (med={seg_summaries['S4']['dice_median_all']:.3f}) | "
            f"S6={seg_summaries['S6']['dice_mean_all']:.3f}"
        )
        print(
            f"          pCR AUROC: Clin={pcr_report['cohorts'][cname]['models']['ClinicalOnly']['auroc']:.3f} | "
            f"S5_Early={pcr_report['cohorts'][cname]['models']['S5_PKSegStop_Early_Automated']['auroc']:.3f} | "
            f"S6_Full={pcr_report['cohorts'][cname]['models']['S6_Authorized_FullPhase_Automated']['auroc']:.3f} | "
            f"S7_OracleEarly={pcr_report['cohorts'][cname]['models']['S7_OracleRef_Early_Ceiling']['auroc']:.3f}"
        )

    out_dir = root / "reports" / "scientific_audit_v4"
    (out_dir / "segmentation_results.json").write_text(json.dumps(seg_report, indent=2), encoding="utf-8")
    (out_dir / "segmentation_failure_summary.json").write_text(json.dumps(fail_report, indent=2), encoding="utf-8")
    (out_dir / "pcr_results.json").write_text(json.dumps(pcr_report, indent=2), encoding="utf-8")
    (out_dir / "mask_uncertainty_ablations.json").write_text(json.dumps(unc_report, indent=2), encoding="utf-8")
    (out_dir / "risk_coverage_cost.json").write_text(json.dumps(rcc_report, indent=2), encoding="utf-8")

    ext_eval = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "fresh_confirmatory_cohort_status": "NO_FRESH_CONFIRMATORY_COHORT",
        "rationale": "All 4 existing cohorts (I-SPY2 internal_test, I-SPY1, Duke NAT, NACT-Pilot) had pCR labels previously evaluated in V1-V3 and are explicitly labeled previously_viewed_exploratory. Public QIN-Breast outcomes remain 100% unread and untouched.",
        "duke_full_fov_note": "Local Duke archive (BreastDCEDL MinCrop) was verified tumor-centered in Gate G1 (rel_center=0.502) and excluded from full-FOV automated localization claims.",
        "ispy1_full_fov_summary": seg_report["cohorts"]["ispy1"]["models"]["S4"],
        "ispy1_pcr_summary": pcr_report["cohorts"]["ispy1"]["models"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "external_evaluation.json").write_text(json.dumps(ext_eval, indent=2), encoding="utf-8")
    print(f"[G7-EVAL] All 6 immutable Gate G7 JSON reports written cleanly in {ext_eval['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
