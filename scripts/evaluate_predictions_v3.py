"""Gate G5b (SEPARATE OUTCOME JOIN & STATISTICAL EVALUATION):
Loads frozen prediction parquets & stopping decisions produced by Gate G5a (`scripts/infer_frozen_v3.py`),
joins ground-truth surgical pCR outcomes, and computes:
  - AUROC, AUPRC, Brier, ECE, AURC across all matched comparators (B01, B02, M1-M6)
  - 2,000-replicate paired patient-level bootstrap 95% CIs (Delta-AUROC, Delta-AUPRC, Delta-Brier)
  - Dual-estimand conformal stopping evaluation (population wrong-singleton AND decided-only error)
    with exact k/n counts, Wilson 95% CIs, class-specific coverage, and centralized proxy cost!
  - Explicitly labels previously viewed cohorts (`I-SPY1`, `Duke`) as `post_audit_exploratory_reevaluation`
    and `Breast-MRI-NACT-Pilot` as `fresh_untouched_confirmatory_holdout_post_G4_freeze`!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from idc_index import IDCClient

from onco_adapt.evaluation.metrics import compute_all_metrics, paired_bootstrap_delta
from onco_adapt.models.conformal_stopping import evaluate_stopping_decisions_v3


def evaluate_track2_cohort(
    pred_path: Path,
    stop_path: Path,
    y_map: Dict[str, int],
    stage_names: List[str],
    governance_label: str,
) -> Dict:
    pdf = pd.read_parquet(pred_path)
    pdf["label_pcr"] = pdf["patient_key"].astype(str).map(y_map)
    valid_mask = pdf["label_pcr"].notna().to_numpy()
    pdf = pdf[valid_mask].reset_index(drop=True)
    y = pdf["label_pcr"].to_numpy(dtype=np.int64)

    model_cols = [
        ("B01_Clinical_T0", "B01_Clinical_T0"),
        ("B02_RawUnit_FTVDelta", "B02_RawUnit_FTVDelta"),
        ("M1_SameInput_LogReg", "M1_SameInput_LogReg"),
        ("M2_SameInput_GBDT", "M2_SameInput_GBDT"),
        ("M3_DeltaMLP_t1", "M3_SameInput_Residual_DeltaMLP"),
        ("M4_TimeGRU_t1", "M4_SameInput_Residual_TimeGRU"),
        ("M5_NeuralODE_t1", "M5_SameInput_Residual_NeuralODE"),
        ("M6_NeuralSDE_t0", "M6_PK_STOP_V3_Stage1_T0_Only"),
        ("M6_NeuralSDE_t1", "M6_PK_STOP_V3_NeuralSDE"),
    ]
    metrics = {}
    for col, label in model_cols:
        if col in pdf.columns:
            metrics[label] = compute_all_metrics(y, pdf[col].to_numpy(dtype=np.float64))

    p_sde = pdf["M6_NeuralSDE_t1"].to_numpy(dtype=np.float64)
    boot = {}
    for col, label in model_cols[:-1]:
        if col in pdf.columns:
            boot[f"M6_vs_{label}"] = paired_bootstrap_delta(y, p_sde, pdf[col].to_numpy(dtype=np.float64), n_boot=2000, seed=2026)

    stop_raw = json.loads(stop_path.read_text(encoding="utf-8"))
    stop_eval = {
        "ess_stage1": stop_raw["ess_stage1"],
        "ess_stage2": stop_raw["ess_stage2"],
        "policies": {
            pk: evaluate_stopping_decisions_v3(y, [d for d, keep in zip(dlist, valid_mask) if keep], stage_names)
            for pk, dlist in stop_raw["policies"].items()
        },
        "lambda_sweep_p3": {
            lam: evaluate_stopping_decisions_v3(y, [d for d, keep in zip(dlist, valid_mask) if keep], stage_names)
            for lam, dlist in stop_raw["lambda_sweep_p3"].items()
        },
    }

    return {
        "governance_status": governance_label,
        "n_evaluated": int(len(y)),
        "n_pcr_pos": int(y.sum()),
        "pcr_rate_pct": round(100.0 * float(y.mean()), 2),
        "models": metrics,
        "paired_bootstrap_2000": boot,
        "stopping": stop_eval,
    }


def evaluate_track1_cohort(
    pred_path: Path,
    stop_path: Path,
    y_map: Dict[str, int],
    governance_label: str,
) -> Dict:
    pdf = pd.read_parquet(pred_path)
    pdf["label_pcr"] = pdf["patient_key"].astype(str).map(y_map)
    valid_mask = pdf["label_pcr"].notna().to_numpy()
    pdf = pdf[valid_mask].reset_index(drop=True)
    y = pdf["label_pcr"].to_numpy(dtype=np.int64)

    metrics = {
        "B01_Clinical_T0": compute_all_metrics(y, pdf["B01_Clinical_T0"].to_numpy()),
        "PK_STOP_T0_Abbreviated_ValCal": compute_all_metrics(y, pdf["PK_STOP_T0_Abbreviated"].to_numpy(), pdf["unc_ab"].to_numpy()),
        "PK_STOP_T0_Full_ValCal": compute_all_metrics(y, pdf["PK_STOP_T0_Full"].to_numpy(), pdf["unc_fu"].to_numpy()),
    }
    boot = {
        "Abbrev_vs_Clinical": paired_bootstrap_delta(y, pdf["PK_STOP_T0_Abbreviated"].to_numpy(), pdf["B01_Clinical_T0"].to_numpy(), n_boot=2000, seed=2026),
        "Full_vs_Clinical": paired_bootstrap_delta(y, pdf["PK_STOP_T0_Full"].to_numpy(), pdf["B01_Clinical_T0"].to_numpy(), n_boot=2000, seed=2026),
        "Full_vs_Abbrev": paired_bootstrap_delta(y, pdf["PK_STOP_T0_Full"].to_numpy(), pdf["PK_STOP_T0_Abbreviated"].to_numpy(), n_boot=2000, seed=2026),
    }

    stop_raw = json.loads(stop_path.read_text(encoding="utf-8"))
    stage_names = ["T0_abbreviated", "T0_full"]
    stop_eval = {
        "ess_stage1": stop_raw["ess_stage1"],
        "policies": {
            pk: evaluate_stopping_decisions_v3(y, [d for d, keep in zip(dlist, valid_mask) if keep], stage_names)
            for pk, dlist in stop_raw["policies"].items()
        },
        "lambda_sweep_p3": {
            lam: evaluate_stopping_decisions_v3(y, [d for d, keep in zip(dlist, valid_mask) if keep], stage_names)
            for lam, dlist in stop_raw["lambda_sweep_p3"].items()
        },
    }
    return {
        "governance_status": governance_label,
        "n_evaluated": int(len(y)),
        "n_pcr_pos": int(y.sum()),
        "pcr_rate_pct": round(100.0 * float(y.mean()), 2),
        "models": metrics,
        "paired_bootstrap_2000": boot,
        "stopping": stop_eval,
    }


def load_nact_pilot_pcr_outcomes() -> Dict[str, int]:
    """Read NACT-Pilot surgical pathology outcomes ONLY at Gate G5b (AFTER G4 freeze & G5a inference!).

    Harmonized surgical pCR definition (matching I-SPY1/I-SPY2/Duke):
      - `path_size_cm == 0` AND (`ln` == 0 or negative) -> pCR = 1
      - `path_size_cm > 0` OR positive `ln`             -> pCR = 0
      - Missing `path_size_cm`                          -> excluded (None)
    """
    c = IDCClient()
    c.fetch_index("clinical_index")
    df = c.get_clinical_table("breast_mri_nact_pilot_clinical")
    ymap: Dict[str, int] = {}
    for r in df.itertuples(index=False):
        pid = str(r.dicom_patient_id)
        ps_s = str(getattr(r, "path_size_cm", "")).strip()
        ln_s = str(getattr(r, "ln", "")).strip().lower()
        if ps_s in ("", "nan", "none", "na"):
            continue
        try:
            ps = float(ps_s)
        except ValueError:
            continue
        # ln column in NACT-Pilot: number of positive lymph nodes (0 = node negative; empty/NA treated carefully)
        if ln_s in ("", "nan", "none", "na"):
            # If path_size_cm > 0, clearly non-pCR (0); if 0 with unknown LN, exclude to avoid mislabeling!
            if ps > 0.0:
                ymap[pid] = 0
            continue
        try:
            ln_pos = float(ln_s)
            ymap[pid] = 1 if (ps == 0.0 and ln_pos == 0.0) else 0
        except ValueError:
            if ps > 0.0:
                ymap[pid] = 0
    return ymap


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    pred_dir = root / "artifacts" / "predictions_v3"
    out_dir = root / "reports" / "scientific_audit_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify Gate G4 freeze manifest exists BEFORE touching any outcomes!
    manifest = json.loads((root / "splits" / "freeze_manifest_v3.json").read_text(encoding="utf-8"))

    ispy2_sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_y = dict(zip(ispy2_sp["patient_key"].astype(str), ispy2_sp["label_pcr"].astype(int)))
    ispy1_y = dict(
        zip(
            pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")["patient_key"].astype(str),
            pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")["label_pcr"].astype(int),
        )
    )
    duke_y = dict(
        zip(
            pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")["patient_key"].astype(str),
            pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")["label_pcr"].astype(int),
        )
    )

    results = {
        "gate": "G5b_SEPARATE_OUTCOME_EVALUATION_V3",
        "freeze_manifest_utc": manifest["frozen_utc"],
        "protocol_sha256": manifest["sha256_manifest"]["configs/protocol_v3.yaml"],
        "track1_ispy2_internal_test": evaluate_track1_cohort(
            pred_dir / "ispy2_t0_internal_test_predictions.parquet",
            pred_dir / "ispy2_t0_internal_test_stopping.json",
            ispy2_y,
            "internal_locked_test_ispy2",
        ),
        "track1_ispy1_t0": evaluate_track1_cohort(
            pred_dir / "ispy1_t0_post_audit_predictions.parquet",
            pred_dir / "ispy1_t0_post_audit_stopping.json",
            ispy1_y,
            "post_audit_exploratory_reevaluation_previously_viewed",
        ),
        "track1_duke_t0": evaluate_track1_cohort(
            pred_dir / "duke_t0_post_audit_predictions.parquet",
            pred_dir / "duke_t0_post_audit_stopping.json",
            duke_y,
            "post_audit_exploratory_reevaluation_previously_viewed",
        ),
        "track2_ispy2_internal_test_with_3dhab": evaluate_track2_cohort(
            pred_dir / "ispy2_longitudinal_internal_test_predictions.parquet",
            pred_dir / "ispy2_longitudinal_internal_test_stopping.json",
            ispy2_y,
            ["T0_full", "T1_full"],
            "internal_locked_test_ispy2",
        ),
        "track2_ispy2_internal_test_universal": evaluate_track2_cohort(
            pred_dir / "ispy2_longitudinal_universal_internal_test_predictions.parquet",
            pred_dir / "ispy2_longitudinal_universal_internal_test_stopping.json",
            ispy2_y,
            ["T0_full", "T1_full"],
            "internal_locked_test_ispy2",
        ),
        "track2_ispy1_longitudinal_with_3dhab": evaluate_track2_cohort(
            pred_dir / "ispy1_longitudinal_post_audit_predictions.parquet",
            pred_dir / "ispy1_longitudinal_post_audit_stopping.json",
            ispy1_y,
            ["T0_full", "T1_full"],
            "post_audit_exploratory_reevaluation_previously_viewed",
        ),
        "track2_ispy1_longitudinal_universal": evaluate_track2_cohort(
            pred_dir / "ispy1_longitudinal_universal_post_audit_predictions.parquet",
            pred_dir / "ispy1_longitudinal_universal_post_audit_stopping.json",
            ispy1_y,
            ["T0_full", "T1_full"],
            "post_audit_exploratory_reevaluation_previously_viewed",
        ),
    }

    # ONE-SHOT FRESH CONFIRMATORY HOLDOUT: Breast-MRI-NACT-Pilot (first-ever outcome read!)
    nact_pred = pred_dir / "nact_pilot_fresh_confirmatory_predictions.parquet"
    if nact_pred.exists():
        nact_y = load_nact_pilot_pcr_outcomes()
        results["track2_nact_pilot_fresh_confirmatory"] = evaluate_track2_cohort(
            nact_pred,
            pred_dir / "nact_pilot_fresh_confirmatory_stopping.json",
            nact_y,
            ["T0_full", "T1_full"],
            "FRESH_UNTOUCHED_CONFIRMATORY_HOLDOUT_ONE_SHOT_POST_G4_FREEZE",
        )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_path = out_dir / "g5_v3_external_evaluation_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Gate G5b] Saved full evaluation results to {out_path}")

    for k in ("track1_ispy1_t0", "track1_duke_t0", "track2_ispy1_longitudinal_with_3dhab", "track2_nact_pilot_fresh_confirmatory"):
        if k in results:
            r = results[k]
            print(f"\n=== {k} ({r['governance_status']}, N={r['n_evaluated']}, pCR={r['n_pcr_pos']}) ===")
            for mk, mv in r["models"].items():
                print(f"  {mk:34s} | AUROC={mv['auroc']:.4f} AUPRC={mv['auprc']:.4f} Brier={mv['brier']:.4f} ECE={mv['ece']:.4f} AURC={mv['aurc']:.4f}")
            for pk, pv in r["stopping"]["policies"].items():
                print(
                    f"  STOP {pk:40s} | Cov={pv['coverage_pct']:4.1f}% Acc={pv['certified_accuracy']*100:4.1f}% "
                    f"FN_pop={pv['conformal_fn_k_n']}({pv['conformal_fn_miscoverage']*100:.1f}%) "
                    f"FP_pop={pv['conformal_fp_k_n']}({pv['conformal_fp_miscoverage']*100:.1f}%) "
                    f"FN_dec={pv['decided_only_fn_k_n']} FP_dec={pv['decided_only_fp_k_n']} Cost={pv['avg_proxy_cost']:.2f}"
                )


if __name__ == "__main__":
    main()
