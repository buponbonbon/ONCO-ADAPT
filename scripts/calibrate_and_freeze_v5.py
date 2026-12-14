"""V5 Gate G4: Independent Split-Conformal Harm Guard Calibration (calibration N=92) & Source/Artifact Freeze.

Implements ONCO-ADAPT V5 Sections 4.4, 5.1, 8, 9, and Gate G4:
  - Loads pre-frozen G3 selector (`artifacts/v5_frozen_policy/frozen_selectors_v5.json`) WITHOUT modifying any
    selector weights, scalers, feature sets, or hyperparameters!
  - Evaluates frozen candidates A={0, R, G, RG} + B3 (for B13) on ALL 92 I-SPY2 calibration patients across
    clean + 6 locked primary stress conditions (644 scan-conditions) on exact native NIfTI reference grids.
  - Fits `SplitConformalHarmGuard` ONCE on calibration N=92:
      * Primary deployable guard for B10 (`RECOVER-Guard`): `patient_level_max_over_clean_plus_6_locked_stress`,
        alpha=0.10, eta=0.00 (and prespecified sensitivity eta=0.01; parallel alpha in {0.05, 0.20} diagnostics).
      * Secondary prespecified diagnostic guards: `clean_only_cal` and `mixture_single_draw_per_patient`.
      * Matched B13 guard (`B3_ngf_unweighted` + `StandardRegGenericHarmPredictorB13`): calibrated with the
        EXACT SAME `patient_level_max` rule at alpha=0.10, eta=0.00 so B10 vs B13 isolates recoverability!
  - Checks git working tree status (`source_tree_dirty_at_freeze`), records SHA-256 digests of protocol,
    reused V4.1 checkpoints, label-free inputs, frozen selector, and frozen conformal guard into:
      * `artifacts/v5_frozen_policy/frozen_conformal_guard_v5.json`
      * `reports/scientific_audit_v5/calibration_guard.json`
      * `splits/freeze_manifest_v5.json`
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore
from onco_adapt.evaluation.paired_action_metrics_v5 import (
    evaluate_single_scan_native_fast_exact,
    inverse_resample_mask_nearest_v5,
)
from onco_adapt.imaging.phase_correction_v5 import CANDIDATE_ACTIONS, apply_perturbation_v5
from onco_adapt.models.racer_v5 import (
    RecoverGuardSelector,
    SplitConformalHarmGuard,
    StandardRegGenericHarmPredictorB13,
)
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline, load_native_ref_ispy2


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
POL5 = ROOT / "artifacts" / "v5_frozen_policy"
CAL_CACHE = ROOT / "artifacts" / "v5_cal_cache"


def _keep_windows_awake(enable: bool = True) -> None:
    try:
        flags = (0x80000000 | 0x00000001) if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_source_dirty(root: Path) -> Dict[str, object]:
    """Check whether tracked source files (configs/, src/, scripts/, tests/) have uncommitted modifications."""
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "configs", "src", "scripts", "tests"],
        cwd=root,
        text=True,
    ).strip()
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return {"source_tree_dirty_at_freeze": len(lines) > 0, "dirty_source_paths": lines}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-cal-cache", action="store_true", help="Reuse cached calibration scores if protocol/selector match.")
    parser.add_argument("--require-clean-source", action="store_true", help="Fail if tracked source files are uncommitted at freeze.")
    args = parser.parse_args()

    _keep_windows_awake(True)
    t0 = time.perf_counter()
    AUD5.mkdir(parents=True, exist_ok=True)
    POL5.mkdir(parents=True, exist_ok=True)
    CAL_CACHE.mkdir(parents=True, exist_ok=True)

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty_info = check_source_dirty(ROOT)
    if args.require_clean_source and dirty_info["source_tree_dirty_at_freeze"]:
        raise RuntimeError(f"G4 freeze blocked: uncommitted source files exist: {dirty_info['dirty_source_paths']}")

    proto_path = ROOT / "configs" / "protocol_v5.yaml"
    proto_hash = sha256_file(proto_path)
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))

    sel_path = POL5 / "frozen_selectors_v5.json"
    sel_hash = sha256_file(sel_path)
    sel_bundle = json.loads(sel_path.read_text(encoding="utf-8"))
    sel_f3 = RecoverGuardSelector.from_serializable_dict(sel_bundle["B9_B10_F3_action_response"])
    b13_pred = StandardRegGenericHarmPredictorB13.from_serializable_dict(sel_bundle["B13_reg_generic_harm_pred"])

    df_cal_lf = pd.read_parquet(ROOT / "data" / "v5_early_inputs" / "ispy2_calibration_label_free.parquet")
    df_cal_lf = df_cal_lf.sort_values("patient_key").reset_index(drop=True)
    conds = [{"id": "clean", "family": "clean"}] + list(proto["perturbation_schedule"]["primary_locked_stress_6"])

    cal_pq = CAL_CACHE / "cal_scores_92.parquet"
    cal_meta_p = CAL_CACHE / "cal_scores_meta.json"
    can_reuse = (
        args.reuse_cal_cache
        and cal_pq.exists()
        and cal_meta_p.exists()
        and json.loads(cal_meta_p.read_text(encoding="utf-8")).get("protocol_sha256") == proto_hash
        and json.loads(cal_meta_p.read_text(encoding="utf-8")).get("selector_sha256") == sel_hash
    )

    if can_reuse:
        print("[G4-V5] Reusing fingerprint-verified calibration score cache (N=92)...", flush=True)
        df_cal = pd.read_parquet(cal_pq)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = V5CandidatePipeline(ROOT, device=device)
        es = EarlyExamStore(ROOT / "data" / "v4_early_only")
        print(f"[G4-V5] Running frozen candidates on I-SPY2 calibration (N={len(df_cal_lf)} x {len(conds)} = {len(df_cal_lf)*len(conds)} scan-conds)...", flush=True)
        rows = []
        t_loop = time.perf_counter()
        for idx_p, row in df_cal_lf.iterrows():
            pid = str(row["patient_key"])
            ex = es.load_early_exam("ispy2", pid)
            ref_nat, sp_nat = load_native_ref_ispy2(ROOT, pid)
            nat_dhw = ref_nat.shape

            for cspec in conds:
                cid = str(cspec["id"])
                if cid == "clean":
                    pre_p, early_p = ex.pre, ex.early
                else:
                    pert = apply_perturbation_v5(ex.pre, ex.early, ex.spacing_dhw_mm, cspec, pid, rep=0, device=device)
                    pre_p, early_p = pert["pre_pert"], pert["early_pert"]

                out = pipe.run_single_scan_condition(
                    pre_p, early_p, ex.spacing_dhw_mm,
                    early_delay_s=float(row["early_delay_s"]),
                    timing_known=bool(row["timing_known"]),
                    include_baselines=True,
                    include_tta36=False,  # TTA36 not needed for calibration guard fit
                )

                # Native-grid Dice for A={0, R, G, RG} + B3
                d_map = {}
                for k in list(CANDIDATE_ACTIONS) + ["B3_ngf_unweighted"]:
                    pred_nat = inverse_resample_mask_nearest_v5(out["masks_canon"][k], nat_dhw)
                    d_map[k] = float(evaluate_single_scan_native_fast_exact(pred_nat, ref_nat, sp_nat, compute_surface=False, compute_cc=False)["dice"])

                # Fixed frozen selector a*(x) — NEVER modified using calibration data (T28, T31)!
                pg_f3 = sel_f3.predict_action_gains(out["action_features"])
                a_star, g_star = sel_f3.select_action(pg_f3)
                d0 = d_map["0_identity"]
                h_true_b10 = 0.0 if a_star == "0_identity" else (d0 - d_map[a_star])
                h_pred_b10 = 0.0 if a_star == "0_identity" else (-g_star)

                # Fixed frozen B13 harm predictor on B3_ngf_unweighted
                g_b13 = b13_pred.predict_gain_b3(out["b3_features"]) if out["b3_valid"] else float("-inf")
                a_b13 = "B3_ngf_unweighted" if (np.isfinite(g_b13) and g_b13 > 0.0) else "0_identity"
                h_true_b13 = 0.0 if a_b13 == "0_identity" else (d0 - d_map["B3_ngf_unweighted"])
                h_pred_b13 = 0.0 if a_b13 == "0_identity" else (-g_b13)

                rows.append({
                    "patient_key": pid,
                    "cond_id": cid,
                    "dice_0": d0,
                    "dice_a_star": d_map[a_star],
                    "a_star": a_star,
                    "g_star": float(g_star),
                    "h_true_b10": float(h_true_b10),
                    "h_pred_b10": float(h_pred_b10),
                    "a_b13": a_b13,
                    "g_b13": float(g_b13) if np.isfinite(g_b13) else -1.0,
                    "h_true_b13": float(h_true_b13),
                    "h_pred_b13": float(h_pred_b13),
                    "b3_valid": bool(out["b3_valid"]),
                })

            if (idx_p + 1) % 15 == 0 or (idx_p + 1) == len(df_cal_lf):
                el = time.perf_counter() - t_loop
                print(f"  [G4-V5] Calibrated scans {idx_p+1}/{len(df_cal_lf)} ({el:.1f}s)", flush=True)

        df_cal = pd.DataFrame(rows)
        df_cal.to_parquet(cal_pq, index=False)
        cal_meta_p.write_text(json.dumps({"protocol_sha256": proto_hash, "selector_sha256": sel_hash}, indent=2), encoding="utf-8")

    # Fit exact Split-Conformal Harm Guards ONCE on calibration N=92!
    alpha_p = float(proto["conformal_harm_guard"]["alpha_primary"])
    eta_p = float(proto["conformal_harm_guard"]["eta_primary"])
    eta_s = float(proto["conformal_harm_guard"]["eta_sensitivity"])

    # Primary deployable B10 guard: patient-level grouped max over clean + 6 locked stress
    g_b10_primary = SplitConformalHarmGuard.fit_patient_grouped_max(
        df_cal["patient_key"].tolist(),
        df_cal["h_true_b10"].tolist(),
        df_cal["h_pred_b10"].tolist(),
        alpha=alpha_p,
        eta=eta_p,
        rule_name="patient_level_max_over_clean_plus_6_locked_stress",
    )
    # Parallel predeclared sensitivity guards (NOT tuned on test!)
    g_b10_eta001 = SplitConformalHarmGuard.fit_patient_grouped_max(
        df_cal["patient_key"].tolist(), df_cal["h_true_b10"].tolist(), df_cal["h_pred_b10"].tolist(),
        alpha=alpha_p, eta=eta_s, rule_name="patient_level_max_eta_001",
    )
    g_b10_alpha005 = SplitConformalHarmGuard.fit_patient_grouped_max(
        df_cal["patient_key"].tolist(), df_cal["h_true_b10"].tolist(), df_cal["h_pred_b10"].tolist(),
        alpha=0.05, eta=eta_p, rule_name="patient_level_max_alpha_005",
    )
    g_b10_alpha020 = SplitConformalHarmGuard.fit_patient_grouped_max(
        df_cal["patient_key"].tolist(), df_cal["h_true_b10"].tolist(), df_cal["h_pred_b10"].tolist(),
        alpha=0.20, eta=eta_p, rule_name="patient_level_max_alpha_020",
    )
    # Secondary diagnostic guards per Section 4.4: clean-only & single-draw mixture
    df_cal_clean = df_cal[df_cal["cond_id"] == "clean"]
    g_b10_clean_only = SplitConformalHarmGuard.fit_patient_grouped_max(
        df_cal_clean["patient_key"].tolist(), df_cal_clean["h_true_b10"].tolist(), df_cal_clean["h_pred_b10"].tolist(),
        alpha=alpha_p, eta=eta_p, rule_name="clean_only_cal",
    )
    g_b10_mixture = SplitConformalHarmGuard.fit_mixture_single_draw(
        df_cal["patient_key"].tolist(), df_cal["cond_id"].tolist(),
        df_cal["h_true_b10"].tolist(), df_cal["h_pred_b10"].tolist(),
        alpha=alpha_p, eta=eta_p, seed=42,
    )

    # Matched B13 guard using the EXACT SAME patient-level max calibration rule!
    g_b13_primary = SplitConformalHarmGuard.fit_patient_grouped_max(
        df_cal["patient_key"].tolist(),
        df_cal["h_true_b13"].tolist(),
        df_cal["h_pred_b13"].tolist(),
        alpha=alpha_p,
        eta=eta_p,
        rule_name="patient_level_max_over_clean_plus_6_locked_stress",
    )

    # Diagnostic check: action coverage of frozen guard on dev val N=140 (using OOF predicted gains — NO test read!)
    df_dev_sum = pd.read_parquet(ROOT / "artifacts" / "v5_dev_cache" / "dev_summary_full_140.parquet")
    df_dev_feat = pd.read_parquet(ROOT / "artifacts" / "v5_dev_cache" / "dev_features_full_140.parquet")
    # Quick replay of frozen selector + frozen guard on dev clean & stress to verify non-trivial guard coverage!
    dev_exec_clean, dev_exec_stress = [], []
    feat_by_key = {}
    for _, r in df_dev_feat.iterrows():
        feat_by_key.setdefault((str(r["patient_key"]), str(r["cond_id"])), {})[str(r["action"])] = {
            c: float(r[c]) for c in sel_f3.feature_cols
        }
    for _, r in df_dev_sum.iterrows():
        pk, cid = str(r["patient_key"]), str(r["cond_id"])
        pg = sel_f3.predict_action_gains(feat_by_key[(pk, cid)])
        a_s, g_s = sel_f3.select_action(pg)
        _, ex_flag, _ = g_b10_primary.decide(a_s, g_s, cand_valid=True)
        if cid == "clean":
            dev_exec_clean.append(ex_flag)
        else:
            dev_exec_stress.append(ex_flag)

    dev_cov_stress = float(np.mean(dev_exec_stress))
    dev_cov_clean = float(np.mean(dev_exec_clean))

    guard_bundle = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "selector_sha256": sel_hash,
        "B10_primary_guard": g_b10_primary.to_dict(),
        "B10_sensitivity_eta001": g_b10_eta001.to_dict(),
        "B10_sensitivity_alpha005": g_b10_alpha005.to_dict(),
        "B10_sensitivity_alpha020": g_b10_alpha020.to_dict(),
        "B10_diagnostic_clean_only": g_b10_clean_only.to_dict(),
        "B10_diagnostic_mixture_single_draw": g_b10_mixture.to_dict(),
        "B13_matched_primary_guard": g_b13_primary.to_dict(),
    }
    guard_path = POL5 / "frozen_conformal_guard_v5.json"
    guard_path.write_text(json.dumps(guard_bundle, indent=2), encoding="utf-8")
    guard_hash = sha256_file(guard_path)

    cal_audit = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "calibration_cohort": "I-SPY2 calibration split (N=92 unique patients; historically viewed in V4.1 -> exchangeability explicitly qualified as retrospective replay!)",
        "n_calibration_patients": int(df_cal["patient_key"].nunique()),
        "n_calibration_scan_conditions": int(len(df_cal)),
        "guards": {
            "B10_primary": g_b10_primary.to_dict(),
            "B10_sensitivity_eta001": g_b10_eta001.to_dict(),
            "B10_sensitivity_alpha005": g_b10_alpha005.to_dict(),
            "B10_sensitivity_alpha020": g_b10_alpha020.to_dict(),
            "B10_diagnostic_clean_only": g_b10_clean_only.to_dict(),
            "B10_diagnostic_mixture_single_draw": g_b10_mixture.to_dict(),
            "B13_matched_primary": g_b13_primary.to_dict(),
        },
        "dev_coverage_diagnostic_post_calibration": {
            "dev_clean_action_coverage": round(dev_cov_clean, 5),
            "dev_stress_action_coverage": round(dev_cov_stress, 5),
            "non_trivial_guard": bool(dev_cov_stress >= 0.15),
        },
        "guarantee_scope_statement": proto["conformal_harm_guard"]["guarantee_scope"],
        "historical_inspection_qualification": "The 92 I-SPY2 calibration patients were used in V4.1 pCR/risk calibration; although completely untouched during V5 selector fitting, finite-sample exchangeability is explicitly qualified as conditional on historical pipeline independence and empirical replay.",
        "status": "PASS_CALIBRATED_AND_FROZEN" if np.isfinite(g_b10_primary.q_quantile) else "TRIVIAL_INFINITE_GUARD",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (AUD5 / "calibration_guard.json").write_text(json.dumps(cal_audit, indent=2), encoding="utf-8")

    # Build authoritative splits/freeze_manifest_v5.json!
    ckpt_hashes = {}
    for pat in ("S3_3d_gaininv_seed17.pt", "S3_3d_gaininv_seed29.pt", "S3_3d_gaininv_seed43.pt",
                "S2_3d_zscore_seed17.pt", "S2_3d_zscore_seed29.pt", "S2_3d_zscore_seed43.pt"):
        p = ROOT / "artifacts" / "v4_seg_early_only" / pat
        ckpt_hashes[pat] = sha256_file(p)

    freeze_manifest = {
        "schema_version": "v5.0",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "v5_frozen_source_commit": git_sha,
        "source_tree_dirty_at_freeze": bool(dirty_info["source_tree_dirty_at_freeze"]),
        "dirty_source_paths": dirty_info["dirty_source_paths"],
        "protocol_path": "configs/protocol_v5.yaml",
        "protocol_sha256": proto_hash,
        "label_free_manifest_sha256": sha256_file(ROOT / "data" / "v5_early_inputs" / "v5_label_free_manifest.json"),
        "frozen_selector_path": "artifacts/v5_frozen_policy/frozen_selectors_v5.json",
        "frozen_selector_sha256": sel_hash,
        "frozen_conformal_guard_path": "artifacts/v5_frozen_policy/frozen_conformal_guard_v5.json",
        "frozen_conformal_guard_sha256": guard_hash,
        "locked_strongest_conventional_comparator_B_star": sel_bundle["locked_B_star_conventional"],
        "reused_v4_1_checkpoint_sha256": ckpt_hashes,
        "backbone_retraining_jobs": 0,
        "longitudinal_retraining_jobs": 0,
    }
    (ROOT / "splits" / "freeze_manifest_v5.json").write_text(json.dumps(freeze_manifest, indent=2), encoding="utf-8")

    print(
        f"[G4-V5] COMPLETE in {cal_audit['elapsed_sec']}s | dirty={dirty_info['source_tree_dirty_at_freeze']} | "
        f"B10 q={g_b10_primary.q_quantile:.5f} (k={g_b10_primary.rank_k}/{g_b10_primary.n_cal_patients}) | "
        f"B10 mixture q={g_b10_mixture.q_quantile:.5f} | B13 q={g_b13_primary.q_quantile:.5f} | "
        f"Dev cov: clean={dev_cov_clean:.1%}, stress={dev_cov_stress:.1%}",
        flush=True,
    )
    _keep_windows_awake(False)


if __name__ == "__main__":
    main()
