"""V4.1 Stage C5 Step 2: Strictly Read-Only Post-Inference Evaluation (`evaluate_predictions_v4_1.py`).

Resolves R02, R04, R12, R13, R14:
  - Verifies prediction SHA-256 hashes BEFORE joining labels/references!
  - Full R12 binary metric suite: AUROC, AUPRC (+ prevalence), Brier, Log Loss, ECE (10/15-bin),
    calibration intercept & slope, and 2,000-rep patient-level paired bootstrap 95% CIs!
  - Strict R04 noninferiority criterion (`delta_auroc_ci95[0] >= -0.02` ONLY — NEVER point estimate!).
  - Full policy evaluation across ALL 19 policies (`P0a_pre/post`, `ClinSelective_Pre/Post`, `EarlyNoUpgrade`,
    `P0b`, `P0c`, `P0d`, `RandomDevFixed`, `AlwaysAbstain`, `P1..P6`, `P8_DevUtility_AlphaSplit_Entropy`,
    `P9a_PredOnly_VoI`, `P9b_SRC_VoI`, `P9_ShuffledMaskUnc_NegCtrl`) with:
      * Dual estimands + Wilson 95% CIs
      * Analytical break-even `c_ref` vs Always-Abstain
      * Sensitivity across `c_ref in [0.00, 0.20, 0.35, 0.60, 1.00, 1.50]`
      * Paired utility contrasts (`P9b - P9a`, `P6 - P5`, `P9b - P2`, `P9b - P0b`, `P9b - AlwaysAbstain`)!

Writes immutable V4.1 JSONs in `reports/scientific_audit_v4_1/`:
  - `pcr_results.json`
  - `mask_uncertainty_ablations.json`
  - `risk_coverage_cost.json`
  - `external_evaluation.json`
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, ReferenceStore, UpgradeAuthorization
from onco_adapt.evaluation.segmentation_metrics_v4 import paired_bootstrap_diff
from onco_adapt.models.probabilistic_habitats_v4 import (
    AUTHORIZED_LATE_FEATURE_NAMES,
    EARLY_HABITAT_FEATURE_NAMES,
    extract_authorized_late_features_for_mask,
    extract_early_features_for_mask,
)
from onco_adapt.models.risk_utility_stopping_v4 import UtilityCostOracle, evaluate_policy_dual_estimands
from onco_adapt.models.src_voi_policy_v4_1 import (
    SRCVoIModel,
    compute_breakeven_cref_vs_always_abstain,
    full_binary_metrics_with_ci,
    paired_binary_bootstrap_v4_1,
)
from scripts.train_freeze_v4_1 import CLIN_COLS, DRUG_COLS_6, SimpleRegularizedLogisticV41, StageSafePCREnsembleV41, _dict_to_vec, sha256_file


def load_gt_labels_and_clin(root: Path, cname: str) -> pd.DataFrame:
    if cname == "ispy2_internal_test":
        sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
        reg = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_real_regimen_v3.parquet")[["patient_key", *DRUG_COLS_6]].drop_duplicates("patient_key")
        return sp[sp["split"] == "internal_test"][["patient_key", "label_pcr", *CLIN_COLS]].merge(reg, on="patient_key", how="left")
    sp = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")[["patient_key", "label_pcr", *CLIN_COLS]]
    reg = pd.read_parquet(root / "data" / "processed" / "ispy1_real_regimen_v3.parquet")[["patient_key", *DRUG_COLS_6]].drop_duplicates("patient_key")
    return sp.merge(reg, on="patient_key", how="left")


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    pm_p = root / "artifacts" / "v4_1" / "frozen_predictions" / "prediction_manifest_v4_1.json"
    pm = json.loads(pm_p.read_text(encoding="utf-8"))

    for cname, ci in pm["cohorts"].items():
        if sha256_file(root / ci["predictions_parquet"]) != ci["predictions_sha256"]:
            raise RuntimeError(f"Prediction parquet hash mismatch: {cname}")
        if sha256_file(root / ci["policies_pkl"]) != ci["policies_sha256"]:
            raise RuntimeError(f"Policies pkl hash mismatch: {cname}")
    print("[C5-EVAL-V4.1] Verified frozen prediction & policy SHA-256 digests cleanly!", flush=True)

    with (root / "artifacts" / "v4_1" / "frozen_models" / "v4_1_pcr_and_policy_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    m_s7_e: StageSafePCREnsembleV41 = bundle["models"]["s7_oracle_early"]
    m_s7_f: StageSafePCREnsembleV41 = bundle["models"]["s7_oracle_full"]
    clin_med = bundle["clin_medians"]
    guard = bundle["regimen_guard"]

    es = EarlyExamStore(root / "data" / "v4_early_only")
    lp = LateExamProvider(root / "data" / "v4_late_authorized")
    rs = ReferenceStore(root / "data" / "v4_references")

    oracle = UtilityCostOracle(c_abbreviated=1.00, c_delayed_upgrade=0.15, c_visit_overhead=0.40, c_referral=0.35, c_wrong_fn=4.00, c_wrong_fp=2.00)
    cref_grid = (0.00, 0.20, 0.35, 0.60, 1.00, 1.50)

    pcr_rep = {"generated_utc": datetime.now(timezone.utc).isoformat(), "protocol_version": "4.1", "exploratory_noninferiority_margin": -0.02, "cohorts": {}}
    unc_rep = {"generated_utc": datetime.now(timezone.utc).isoformat(), "cohorts": {}}
    rcc_rep = {"generated_utc": datetime.now(timezone.utc).isoformat(), "primary_cost_oracle": oracle.__dict__, "c_ref_sensitivity_grid": list(cref_grid), "cohorts": {}}

    for cname, store_c in (("ispy2_internal_test", "ispy2"), ("ispy1", "ispy1")):
        ci = pm["cohorts"][cname]
        df_p = pd.read_parquet(root / ci["predictions_parquet"])
        df_gt = load_gt_labels_and_clin(root, cname)
        assert df_p["patient_key"].is_unique and df_gt["patient_key"].is_unique
        df = df_p.merge(df_gt[["patient_key", "label_pcr", *CLIN_COLS, *DRUG_COLS_6]], on="patient_key", how="inner")
        df = df[df["label_pcr"].notna()].reset_index(drop=True)
        y = df["label_pcr"].astype(int).to_numpy()
        with (root / ci["policies_pkl"]).open("rb") as pf:
            pol_d = pickle.load(pf)

        # Separate offline S7 oracle reference-mask control
        s7e_p, s7f_p = [], []
        for _, row in df.iterrows():
            pid = str(row["patient_key"])
            ex = es.load_early_exam(store_c, pid)
            lt = lp.get(store_c, UpgradeAuthorization(pid, "post_eval_s7", "UPGRADE_PHASE", f"ORACLE41_{pid}"))
            rf = rs.load_reference(store_c, pid)["mask_ref"]
            clin_raw = np.array([float(row.get(c, np.nan)) for c in CLIN_COLS], dtype=np.float32)
            clin = np.where(np.isfinite(clin_raw), clin_raw, clin_med)
            reg_t = guard.transform(np.array([[float(row.get(c, np.nan)) for c in DRUG_COLS_6]], dtype=np.float32))
            ctx = np.concatenate([clin, reg_t["masked_regimen"][0], reg_t["g_support"]], axis=0)
            ve = _dict_to_vec(extract_early_features_for_mask(ex, rf), EARLY_HABITAT_FEATURE_NAMES)
            vl = _dict_to_vec(extract_authorized_late_features_for_mask(ex, lt, rf), AUTHORIZED_LATE_FEATURE_NAMES)
            s7e_p.append(float(m_s7_e.predict_member_probs(np.concatenate([ctx, ve])[None, :]).mean()))
            s7f_p.append(float(m_s7_f.predict_member_probs(np.concatenate([ctx, ve, vl])[None, :]).mean()))
        s7e_arr, s7f_arr = np.asarray(s7e_p), np.asarray(s7f_p)

        # ---- A. Full R12 pCR Metrics & Strict R04 Noninferiority ----
        p_map = {
            "ClinicalContextOnly": df["p_clinical"].to_numpy(),
            "ClinicalSimpleLogistic": df["p_clin_simple_logistic"].to_numpy(),
            "ClinicalPlusPredEarlyVol": df["p_clin_plus_pred_vol"].to_numpy(),
            "S2_Independent_OOF_Early": df["p_s2_independent_early"].to_numpy(),
            "S2_Crossed_Into_S5_Sensitivity": df["p_s2_crossed_into_s5"].to_numpy(),
            "S5_StrictOOF_Early_Coherent": df["p_s5_early"].to_numpy(),
            "S5_SimpleLogistic_Early": df["p_s5_simple_logistic"].to_numpy(),
            "S5_ConsensusHard_Ablation": df["p_s5_consensus_hard"].to_numpy(),
            "S6_StrictOOF_FullPhase": df["p_s6_full"].to_numpy(),
            "S7_OracleRef_Early_Control": s7e_arr,
            "S7_OracleRef_Full_Control": s7f_arr,
        }
        models_m = {k: full_binary_metrics_with_ci(y, v, 2000, 42) for k, v in p_map.items()}
        c_s5_s6 = paired_binary_bootstrap_v4_1(y, p_map["S5_StrictOOF_Early_Coherent"], p_map["S6_StrictOOF_FullPhase"])
        c_s5_s2 = paired_binary_bootstrap_v4_1(y, p_map["S5_StrictOOF_Early_Coherent"], p_map["S2_Independent_OOF_Early"])
        c_s5_cl = paired_binary_bootstrap_v4_1(y, p_map["S5_StrictOOF_Early_Coherent"], p_map["ClinicalContextOnly"])
        c_s5_co = paired_binary_bootstrap_v4_1(y, p_map["S5_StrictOOF_Early_Coherent"], p_map["S5_ConsensusHard_Ablation"])
        c_s5_s7 = paired_binary_bootstrap_v4_1(y, p_map["S5_StrictOOF_Early_Coherent"], s7e_arr)

        ni_met = bool(c_s5_s6["delta_auroc_ci95"][0] is not None and c_s5_s6["delta_auroc_ci95"][0] >= -0.02)
        pcr_rep["cohorts"][cname] = {
            "previously_viewed_status": "previously_viewed_exploratory",
            "n_pcr_denominator": int(len(y)),
            "models": models_m,
            "paired_contrasts": {
                "S5_Early_vs_S6_Full": c_s5_s6,
                "S5_Early_vs_S2_Independent": c_s5_s2,
                "S5_Early_vs_ClinicalOnly": c_s5_cl,
                "S5_Coherent_vs_S5_ConsensusHard": c_s5_co,
                "S5_Early_vs_S7_OracleEarly": c_s5_s7,
            },
            "strict_noninferiority_ci_ge_minus_002_met": ni_met,
        }

        # ---- B. Uncertainty Decomposition & Reliability Diagnostics (R14) ----
        u_m = df["u_mask_early"].to_numpy()
        u_p = df["u_pred_early"].to_numpy()
        u_t = df["u_total_early"].to_numpy()
        sq_err = (p_map["S5_StrictOOF_Early_Coherent"] - y) ** 2
        unc_rep["cohorts"][cname] = {
            "mean_u_mask": float(u_m.mean()),
            "mean_u_pred": float(u_p.mean()),
            "mean_u_total": float(u_t.mean()),
            "mean_mask_variance_share": float(df["mask_var_share_early"].mean()),
            "max_ltv_arithmetic_residual": float(np.max(np.abs((u_m + u_p) - u_t))),
            "spearman_u_mask_vs_sq_err": float(spearmanr(u_m, sq_err)[0]) if np.std(u_m) > 1e-12 else None,
            "spearman_u_total_vs_sq_err": float(spearmanr(u_t, sq_err)[0]) if np.std(u_t) > 1e-12 else None,
            "spearman_seg_disagreement_vs_sq_err": float(spearmanr(df["seg_dice_disagreement"].to_numpy(), sq_err)[0]),
            "note_r14": "Exact LTV decomposes finite-ensemble variability (K=9 coherent hard masks x E=5 predictors), not total calibrated clinical uncertainty.",
        }

        # ---- C. Risk-Coverage-Cost Across All Policies + Break-Even c_ref (R02/R13) ----
        valid_mask = df_p["patient_key"].isin(set(df["patient_key"])).to_numpy()
        pol_evals = {}
        for pname, pdat in pol_d.items():
            dec_v = np.asarray(pdat["decisions"], dtype=int)[valid_mask]
            upg_v = np.asarray(pdat["did_upgrade_phase"], dtype=bool)[valid_mask]
            dc_v = np.asarray(pdat["did_clinical_only"], dtype=bool)[valid_mask] if "did_clinical_only" in pdat else None
            st_v = [s for s, m in zip(pdat["stage_stopped"], valid_mask) if m] if "stage_stopped" in pdat else None
            ev = evaluate_policy_dual_estimands(y, dec_v, upg_v, did_clinical_only=dc_v, stage_stopped=st_v, oracle=oracle, c_ref_sensitivity=cref_grid)
            is_pre_clin = bool(dc_v is not None and np.all(dc_v))
            ev["landmark"] = "pre_imaging_zero_mri_cost" if is_pre_clin else "post_early_sunk_cost_1.00"
            if not is_pre_clin:
                ev["breakeven_vs_always_abstain"] = compute_breakeven_cref_vs_always_abstain(ev, c_early=1.00)
            if pname == "P4_weighted_exploratory":
                ev["p4_diagnostics"] = {k: pdat[k] for k in ("ess_y0", "ess_y1", "cal_weight_range", "test_weight_range", "inf_quantile_rate_stage1", "inf_quantile_rate_stage2")}
            pol_evals[pname] = ev

        contrasts_u = {
            "P9b_SRC_VoI_vs_P9a_PredOnly_VoI": paired_bootstrap_diff(pol_evals["P9b_SRC_VoI"]["per_patient_total_loss"], pol_evals["P9a_PredOnly_VoI"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P9b_SRC_VoI_vs_P9_ShuffledCtrl": paired_bootstrap_diff(pol_evals["P9b_SRC_VoI"]["per_patient_total_loss"], pol_evals["P9_ShuffledMaskUnc_NegCtrl"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P9b_SRC_VoI_vs_P2_equal": paired_bootstrap_diff(pol_evals["P9b_SRC_VoI"]["per_patient_total_loss"], pol_evals["P2_equal_split"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P9b_SRC_VoI_vs_EarlyNoUpgrade": paired_bootstrap_diff(pol_evals["P9b_SRC_VoI"]["per_patient_total_loss"], pol_evals["EarlyNoUpgrade_Conformal"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P9b_SRC_VoI_vs_P0b_always_full": paired_bootstrap_diff(pol_evals["P9b_SRC_VoI"]["per_patient_total_loss"], pol_evals["P0b_always_full_phase"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P9b_SRC_VoI_vs_AlwaysAbstain": paired_bootstrap_diff(pol_evals["P9b_SRC_VoI"]["per_patient_total_loss"], pol_evals["AlwaysAbstain_sanity"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P6_vs_P5_original_HProp": paired_bootstrap_diff(pol_evals["P6_propagated_mask_pred"]["per_patient_total_loss"], pol_evals["P5_pred_unc_only"]["per_patient_total_loss"], 2000, 42, "mean"),
            "P8_vs_P2_equal": paired_bootstrap_diff(pol_evals["P8_DevUtility_AlphaSplit_Entropy"]["per_patient_total_loss"], pol_evals["P2_equal_split"]["per_patient_total_loss"], 2000, 42, "mean"),
        }
        for pe in pol_evals.values():
            pe.pop("per_patient_total_loss", None)

        rcc_rep["cohorts"][cname] = {
            "previously_viewed_status": "previously_viewed_exploratory",
            "policies": pol_evals,
            "paired_utility_contrasts_cref035": contrasts_u,
        }
        print(
            f"[C5-EVAL-V4.1] {cname} (N={len(y)}): AUROC Clin={models_m['ClinicalContextOnly']['auroc']:.3f} | "
            f"S2_Ind={models_m['S2_Independent_OOF_Early']['auroc']:.3f} | S5={models_m['S5_StrictOOF_Early_Coherent']['auroc']:.3f} (AUPRC={models_m['S5_StrictOOF_Early_Coherent']['auprc']:.3f}) | "
            f"S6={models_m['S6_StrictOOF_FullPhase']['auroc']:.3f} | NI_met={ni_met}",
            flush=True,
        )
        print(
            f"               Policy loss@0.35: P9a={pol_evals['P9a_PredOnly_VoI']['mean_total_utility_loss']:.3f} (cov={pol_evals['P9a_PredOnly_VoI']['coverage_overall']*100:.1f}%, upg={pol_evals['P9a_PredOnly_VoI']['upgrade_phase_rate']*100:.1f}%) | "
            f"P9b={pol_evals['P9b_SRC_VoI']['mean_total_utility_loss']:.3f} (cov={pol_evals['P9b_SRC_VoI']['coverage_overall']*100:.1f}%, upg={pol_evals['P9b_SRC_VoI']['upgrade_phase_rate']*100:.1f}%) | "
            f"EarlyNoUpg={pol_evals['EarlyNoUpgrade_Conformal']['mean_total_utility_loss']:.3f} | AlwaysAbs={pol_evals['AlwaysAbstain_sanity']['mean_total_utility_loss']:.3f}",
            flush=True,
        )

    out_dir = root / "reports" / "scientific_audit_v4_1"
    (out_dir / "pcr_results.json").write_text(json.dumps(pcr_rep, indent=2), encoding="utf-8")
    (out_dir / "mask_uncertainty_ablations.json").write_text(json.dumps(unc_rep, indent=2), encoding="utf-8")
    (out_dir / "risk_coverage_cost.json").write_text(json.dumps(rcc_rep, indent=2), encoding="utf-8")
    (out_dir / "external_evaluation.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "fresh_confirmatory_cohort_status": "NO_FRESH_CONFIRMATORY_COHORT",
                "ispy1_pcr": pcr_rep["cohorts"]["ispy1"],
                "ispy1_policies_headline": {
                    k: {m: rcc_rep["cohorts"]["ispy1"]["policies"][k][m] for m in ("coverage_overall", "upgrade_phase_rate", "pop_fn_wrong_singleton_rate", "pop_fp_wrong_singleton_rate", "mean_total_utility_loss")}
                    for k in ("P9b_SRC_VoI", "P9a_PredOnly_VoI", "P6_propagated_mask_pred", "P5_pred_unc_only", "P2_equal_split", "EarlyNoUpgrade_Conformal", "AlwaysAbstain_sanity", "P0b_always_full_phase")
                },
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[C5-EVAL-V4.1] ALL immutable evaluation JSONs saved in {round(time.perf_counter()-t0, 2)}s!", flush=True)


if __name__ == "__main__":
    main()
