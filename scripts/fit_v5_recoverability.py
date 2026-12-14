"""V5 Gate G3: Patient-Grouped Dev CV Recoverability Selector Fitting, Ablations, & Strongest Comparator B* Lock.

Implements ONCO-ADAPT V5 Sections 4.3, 6.2, 6.3, and Gate G3:
  - Uses STRICTLY I-SPY2 dev (`val` N=140) cached candidate benchmarks (ZERO calibration/test/external reads!).
  - Fits bounded Ridge (alpha in {0.1, 1.0, 10.0}) via 5-fold patient-grouped CV with equal patient weights:
      * B8 (`F1_raw_qc`): raw image QC + preprocessing diagnostics only (proposal-only, zero extra mask passes!)
      * F2 (`F2_generic_unc`): generic uncertainty + raw QC ablation
      * B9 / B10 base (`F3_action_response`): full paired action-response recoverability selector
      * Shuffled-dev-target control (negative control per Section 6.3)
      * B7 (`GenericUncertaintyGateB7`): generic predicted absolute Dice gate (no paired action-delta target)
      * B13 base (`StandardRegGenericHarmPredictorB13`): standard B3 NGF registration + F2 generic harm estimator
  - Locks strongest conventional comparator B* strictly from {B2_nmi, B3_ngf_unweighted, B4_gain_only,
    B6_tta9, B6_tta36, B7_generic_unc_gate} subject to clean preservation (excluding proposed B5_R/B5_RG
    per Section 6.2, while recording B5_R and B5_RG explicitly as proposed always-apply ablations!).
  - Freezes selector artifacts to `artifacts/v5_frozen_policy/frozen_selectors_v5.json`.
  - Outputs:
      * `reports/scientific_audit_v5/dev_selector_cv.json`
      * `reports/scientific_audit_v5/selected_baseline_and_policy.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from onco_adapt.evaluation.paired_action_metrics_v5 import paired_patient_bootstrap_diff
from onco_adapt.imaging.phase_correction_v5 import CANDIDATE_ACTIONS
from onco_adapt.models.racer_v5 import (
    NON_IDENTITY_ACTIONS,
    GenericUncertaintyGateB7,
    RecoverGuardSelector,
    StandardRegGenericHarmPredictorB13,
)


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
CACHE5 = ROOT / "artifacts" / "v5_dev_cache"
POL5 = ROOT / "artifacts" / "v5_frozen_policy"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_oof_selector(
    df_sum: pd.DataFrame,
    df_feat: pd.DataFrame,
    oof_preds: Dict,
    selector: RecoverGuardSelector,
) -> Dict[str, object]:
    """Evaluate strictly out-of-fold dev selector predictions on clean and stress schedules."""
    # Map (patient_key, cond_id, action) -> valid flag and dice
    valid_map = {
        (str(r["patient_key"]), str(r["cond_id"]), str(r["action"])): (float(r["cand_valid_flag"]) > 0.5)
        for _, r in df_feat[["patient_key", "cond_id", "action", "cand_valid_flag"]].iterrows()
    }
    dice_map = {
        (str(r["patient_key"]), str(r["cond_id"]), str(r["action"])): float(r["dice_action"])
        for _, r in df_feat[["patient_key", "cond_id", "action", "dice_action"]].iterrows()
    }

    rows = []
    for _, r in df_sum.iterrows():
        pk, cid = str(r["patient_key"]), str(r["cond_id"])
        pg = {"0_identity": 0.0}
        for act in NON_IDENTITY_ACTIONS:
            if valid_map.get((pk, cid, act), False):
                pg[act] = float(oof_preds[(pk, cid, act)])
            else:
                pg[act] = float("-inf")
        chosen_act, chosen_g = selector.select_action(pg)
        chosen_d = dice_map[(pk, cid, chosen_act)]
        rows.append({
            "patient_key": pk,
            "cond_id": cid,
            "chosen_action": chosen_act,
            "pred_gain": chosen_g,
            "dice_chosen": chosen_d,
            "dice_b0": float(r["B0_identity"]),
            "executed": chosen_act != "0_identity",
        })
    dfr = pd.DataFrame(rows)
    cl = dfr[dfr["cond_id"] == "clean"].set_index("patient_key")
    st = dfr[dfr["cond_id"] != "clean"]
    st_pat = st.groupby("patient_key")[["dice_chosen", "dice_b0", "executed"]].mean()

    cl_diff = paired_patient_bootstrap_diff(cl["dice_chosen"].to_numpy(), cl["dice_b0"].to_numpy(), n_bootstrap=2000, seed=42)
    st_diff = paired_patient_bootstrap_diff(st_pat["dice_chosen"].to_numpy(), st_pat["dice_b0"].to_numpy(), n_bootstrap=2000, seed=42)

    return {
        "clean_mean_dice": round(float(cl["dice_chosen"].mean()), 5),
        "clean_delta_vs_B0": cl_diff,
        "clean_exec_rate": round(float(cl["executed"].mean()), 5),
        "clean_harm_gt002_rate": round(float(((cl["dice_chosen"] - cl["dice_b0"]) < -0.02).mean()), 5),
        "stress_patient_mean_dice": round(float(st_pat["dice_chosen"].mean()), 5),
        "stress_delta_vs_B0": st_diff,
        "stress_exec_rate": round(float(st["executed"].mean()), 5),
        "stress_harm_gt002_rate_rows": round(float(((st["dice_chosen"] - st["dice_b0"]) < -0.02).mean()), 5),
        "stress_action_counts": {str(k): int(v) for k, v in st["chosen_action"].value_counts().items()},
        "_patient_stress_series": st_pat["dice_chosen"],
        "_patient_clean_series": cl["dice_chosen"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="full_140", help="Dev cache tag (default full_140).")
    args = parser.parse_args()

    AUD5.mkdir(parents=True, exist_ok=True)
    POL5.mkdir(parents=True, exist_ok=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    proto_path = ROOT / "configs" / "protocol_v5.yaml"
    proto_hash = sha256_file(proto_path)

    df_sum = pd.read_parquet(CACHE5 / f"dev_summary_{args.tag}.parquet")
    df_feat = pd.read_parquet(CACHE5 / f"dev_features_{args.tag}.parquet")
    df_b3 = pd.read_parquet(CACHE5 / f"dev_b3_features_{args.tag}.parquet")
    n_pat = int(df_sum["patient_key"].nunique())
    print(f"[G3-V5] Fitting recoverability selectors strictly on dev cache `{args.tag}` (N={n_pat} unique patients)...", flush=True)

    # 1. Fit the 3 locked feature variants + shuffled-dev-target control (5-fold patient-grouped CV)
    sel_f1 = RecoverGuardSelector(feature_variant="F1_raw_qc", alpha_grid=(0.1, 1.0, 10.0), lambda_cost=0.0)
    res_f1 = sel_f1.fit_grouped_cv(df_feat, n_splits=5)
    ev_f1 = _eval_oof_selector(df_sum, df_feat, res_f1["oof_preds"], sel_f1)

    sel_f2 = RecoverGuardSelector(feature_variant="F2_generic_unc", alpha_grid=(0.1, 1.0, 10.0), lambda_cost=0.0)
    res_f2 = sel_f2.fit_grouped_cv(df_feat, n_splits=5)
    ev_f2 = _eval_oof_selector(df_sum, df_feat, res_f2["oof_preds"], sel_f2)

    sel_f3 = RecoverGuardSelector(feature_variant="F3_action_response", alpha_grid=(0.1, 1.0, 10.0), lambda_cost=0.0)
    res_f3 = sel_f3.fit_grouped_cv(df_feat, n_splits=5)
    ev_f3 = _eval_oof_selector(df_sum, df_feat, res_f3["oof_preds"], sel_f3)

    sel_shuf = RecoverGuardSelector(feature_variant="F3_action_response", alpha_grid=(0.1, 1.0, 10.0), lambda_cost=0.0)
    res_shuf = sel_shuf.fit_grouped_cv(df_feat, n_splits=5, shuffle_targets_seed=2026)
    ev_shuf = _eval_oof_selector(df_sum, df_feat, res_shuf["oof_preds"], sel_shuf)

    # 2. Fit B7 (generic uncertainty gate) & B13 base (standard B3 registration + F2 generic harm estimator)
    b7_gate = GenericUncertaintyGateB7(alpha_grid=(0.1, 1.0, 10.0))
    b7_fit_info = b7_gate.fit_dev(df_feat)

    # Evaluate B7 on dev via patient-grouped OOF so B* selection has zero optimism!
    from sklearn.model_selection import GroupKFold
    groups_all = df_feat["patient_key"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=min(5, max(2, n_pat)))
    b7_oof_rows = []
    # Build lookup of features per (pk, cid, act)
    feat_lookup: Dict[tuple, Dict[str, float]] = {}
    for _, r in df_feat.iterrows():
        pk, cid, act = str(r["patient_key"]), str(r["cond_id"]), str(r["action"])
        feat_lookup[(pk, cid, act)] = {c: float(r[c]) for c in b7_gate.feature_cols}
    dice_lookup = {
        (str(r["patient_key"]), str(r["cond_id"]), str(r["action"])): float(r["dice_action"])
        for _, r in df_feat[["patient_key", "cond_id", "action", "dice_action"]].iterrows()
    }
    uniq_pats = np.array(sorted(df_sum["patient_key"].astype(str).unique().tolist()))
    for tr_i, va_i in gkf.split(uniq_pats, groups=uniq_pats):
        tr_set = set(uniq_pats[tr_i].tolist())
        va_set = set(uniq_pats[va_i].tolist())
        g_fold = GenericUncertaintyGateB7(alpha_grid=(0.1, 1.0, 10.0))
        g_fold.fit_dev(df_feat[df_feat["patient_key"].isin(tr_set)])
        for _, r in df_sum[df_sum["patient_key"].isin(va_set)].iterrows():
            pk, cid = str(r["patient_key"]), str(r["cond_id"])
            amap = {act: feat_lookup[(pk, cid, act)] for act in CANDIDATE_ACTIONS}
            c_act, _ = g_fold.predict_and_select(amap)
            b7_oof_rows.append({
                "patient_key": pk,
                "cond_id": cid,
                "chosen_action": c_act,
                "dice_chosen": dice_lookup[(pk, cid, c_act)],
                "dice_b0": float(r["B0_identity"]),
                "executed": c_act != "0_identity",
            })
    df_b7_oof = pd.DataFrame(b7_oof_rows)
    b7_cl = df_b7_oof[df_b7_oof["cond_id"] == "clean"].set_index("patient_key")
    b7_st = df_b7_oof[df_b7_oof["cond_id"] != "clean"].groupby("patient_key")[["dice_chosen", "dice_b0"]].mean()

    b13_pred = StandardRegGenericHarmPredictorB13(alpha_grid=(0.1, 1.0, 10.0))
    b13_fit_info = b13_pred.fit_dev(df_b3)

    # 3. Lock strongest conventional comparator B* strictly on dev (excluding proposed B5_R/B5_RG per Section 6.2!)
    cl_sum = df_sum[df_sum["cond_id"] == "clean"].set_index("patient_key")
    st_sum_pat = df_sum[df_sum["cond_id"] != "clean"].groupby("patient_key")[
        ["B0_identity", "B1_s2_zscore", "B2_nmi", "B3_ngf_unweighted", "B4_gain_only", "B5_R_weighted", "B5_RG_seq", "B6_tta9", "B6_tta36", "B11_oracle"]
    ].mean()

    b0_clean_mean = float(cl_sum["B0_identity"].mean())
    b0_stress_mean = float(st_sum_pat["B0_identity"].mean())

    conv_candidates = {
        "B2_nmi": {"clean_mean": float(cl_sum["B2_nmi"].mean()), "stress_mean": float(st_sum_pat["B2_nmi"].mean())},
        "B3_ngf_unweighted": {"clean_mean": float(cl_sum["B3_ngf_unweighted"].mean()), "stress_mean": float(st_sum_pat["B3_ngf_unweighted"].mean())},
        "B4_gain_only": {"clean_mean": float(cl_sum["B4_gain_only"].mean()), "stress_mean": float(st_sum_pat["B4_gain_only"].mean())},
        "B6_tta9": {"clean_mean": float(cl_sum["B6_tta9"].mean()), "stress_mean": float(st_sum_pat["B6_tta9"].mean())},
        "B6_tta36": {"clean_mean": float(cl_sum["B6_tta36"].mean()), "stress_mean": float(st_sum_pat["B6_tta36"].mean())},
        "B7_generic_unc_gate": {"clean_mean": float(b7_cl["dice_chosen"].mean()), "stress_mean": float(b7_st["dice_chosen"].mean())},
    }
    for k, v in conv_candidates.items():
        v["clean_delta_vs_B0"] = round(v["clean_mean"] - b0_clean_mean, 5)
        v["stress_delta_vs_B0"] = round(v["stress_mean"] - b0_stress_mean, 5)
        v["passes_clean_margin_ge_m002"] = bool(v["clean_delta_vs_B0"] >= -0.02)
        v["clean_mean"] = round(v["clean_mean"], 5)
        v["stress_mean"] = round(v["stress_mean"], 5)

    eligible = [k for k, v in conv_candidates.items() if v["passes_clean_margin_ge_m002"]]
    b_star_name = max(eligible, key=lambda k: conv_candidates[k]["stress_mean"]) if eligible else max(conv_candidates, key=lambda k: conv_candidates[k]["stress_mean"])

    # Also compare B9 (F3 selector) vs B* and vs B8 (F1) and vs B5_R/B5_RG on dev OOF!
    b_star_dev_series = b7_st["dice_chosen"] if b_star_name == "B7_generic_unc_gate" else st_sum_pat[b_star_name]
    common_pats = sorted(st_sum_pat.index.tolist())
    f3_vs_bstar_dev = paired_patient_bootstrap_diff(
        ev_f3["_patient_stress_series"].loc[common_pats].to_numpy(),
        b_star_dev_series.loc[common_pats].to_numpy(),
        n_bootstrap=2000, seed=42,
    )
    f3_vs_f1_dev = paired_patient_bootstrap_diff(
        ev_f3["_patient_stress_series"].loc[common_pats].to_numpy(),
        ev_f1["_patient_stress_series"].loc[common_pats].to_numpy(),
        n_bootstrap=2000, seed=42,
    )
    f3_vs_f2_dev = paired_patient_bootstrap_diff(
        ev_f3["_patient_stress_series"].loc[common_pats].to_numpy(),
        ev_f2["_patient_stress_series"].loc[common_pats].to_numpy(),
        n_bootstrap=2000, seed=42,
    )
    f3_vs_b5r_dev = paired_patient_bootstrap_diff(
        ev_f3["_patient_stress_series"].loc[common_pats].to_numpy(),
        st_sum_pat.loc[common_pats, "B5_R_weighted"].to_numpy(),
        n_bootstrap=2000, seed=42,
    )

    # Strip private series before serializing
    def _clean_ev(d: Dict) -> Dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    # Freeze selector models to disk!
    frozen_bundle = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "dev_cache_tag": args.tag,
        "n_dev_patients": n_pat,
        "locked_B_star_conventional": b_star_name,
        "B12_dev_matched_exec_rate_stress": float(ev_f3["stress_exec_rate"]),
        "B8_F1_raw_qc": sel_f1.to_serializable_dict(),
        "ablation_F2_generic_unc": sel_f2.to_serializable_dict(),
        "B9_B10_F3_action_response": sel_f3.to_serializable_dict(),
        "ablation_shuffled_dev": sel_shuf.to_serializable_dict(),
        "B7_generic_unc_gate": b7_gate.to_serializable_dict(),
        "B13_reg_generic_harm_pred": b13_pred.to_serializable_dict(),
    }
    frozen_sel_path = POL5 / "frozen_selectors_v5.json"
    frozen_sel_path.write_text(json.dumps(frozen_bundle, indent=2), encoding="utf-8")
    sel_hash = sha256_file(frozen_sel_path)

    cv_out = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "dev_cache_tag": args.tag,
        "n_dev_patients": n_pat,
        "B0_dev_clean_mean_dice": round(b0_clean_mean, 5),
        "B0_dev_stress_mean_dice": round(b0_stress_mean, 5),
        "proposed_always_apply_dev": {
            "B5_R_weighted_clean": round(float(cl_sum["B5_R_weighted"].mean()), 5),
            "B5_R_weighted_stress": round(float(st_sum_pat["B5_R_weighted"].mean()), 5),
            "B5_RG_seq_clean": round(float(cl_sum["B5_RG_seq"].mean()), 5),
            "B5_RG_seq_stress": round(float(st_sum_pat["B5_RG_seq"].mean()), 5),
            "B11_oracle_stress": round(float(st_sum_pat["B11_oracle"].mean()), 5),
        },
        "feature_variant_cv": {
            "B8_F1_raw_qc": {"cv": res_f1["cv_report"], "oof_eval": _clean_ev(ev_f1)},
            "F2_generic_unc": {"cv": res_f2["cv_report"], "oof_eval": _clean_ev(ev_f2)},
            "B9_F3_action_response": {"cv": res_f3["cv_report"], "oof_eval": _clean_ev(ev_f3)},
            "shuffled_dev_control": {"cv": res_shuf["cv_report"], "oof_eval": _clean_ev(ev_shuf)},
        },
        "B7_generic_unc_gate_dev_oof": {
            "fit_info": b7_fit_info,
            "clean_mean_dice": round(float(b7_cl["dice_chosen"].mean()), 5),
            "stress_patient_mean_dice": round(float(b7_st["dice_chosen"].mean()), 5),
            "clean_exec_rate": round(float(b7_cl["executed"].mean()), 5),
            "stress_exec_rate": round(float(df_b7_oof[df_b7_oof["cond_id"] != "clean"]["executed"].mean()), 5),
        },
        "B13_reg_generic_harm_pred_dev_fit": b13_fit_info,
        "dev_oof_paired_contrasts": {
            "B9_F3_vs_Bstar_stress": f3_vs_bstar_dev,
            "B9_F3_vs_B8_F1_stress": f3_vs_f1_dev,
            "B9_F3_vs_F2_stress": f3_vs_f2_dev,
            "B9_F3_vs_B5_R_weighted_stress": f3_vs_b5r_dev,
        },
        "status": "PASS_SELECTOR_FROZEN",
    }
    (AUD5 / "dev_selector_cv.json").write_text(json.dumps(cv_out, indent=2), encoding="utf-8")

    policy_out = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "frozen_selector_artifact": str(frozen_sel_path.relative_to(ROOT)).replace("\\", "/"),
        "frozen_selector_sha256": sel_hash,
        "locked_primary_selector": "B9_B10_F3_action_response",
        "locked_strongest_conventional_comparator_B_star": b_star_name,
        "B_star_selection_rule": "Max patient-averaged stress Dice on dev val N=140 among conventional comparators {B2_nmi, B3_ngf_unweighted, B4_gain_only, B6_tta9, B6_tta36, B7_generic_unc_gate} subject to clean delta >= -0.02 (proposed B5_R/B5_RG excluded from B* per Section 6.2 and reported separately; B13 calibrated with same conformal rule reported alongside).",
        "conventional_comparator_dev_table": conv_candidates,
        "B12_random_dev_matched_exec_rate": float(ev_f3["stress_exec_rate"]),
        "status": "LOCKED_BEFORE_CALIBRATION_AND_TEST",
    }
    (AUD5 / "selected_baseline_and_policy.json").write_text(json.dumps(policy_out, indent=2), encoding="utf-8")

    print(
        f"[G3-V5] COMPLETE! Locked B*={b_star_name} (dev stress={conv_candidates[b_star_name]['stress_mean']:.4f}, clean={conv_candidates[b_star_name]['clean_mean']:.4f}) | "
        f"B9(F3) dev OOF stress={ev_f3['stress_patient_mean_dice']:.4f} (vs B0 {ev_f3['stress_delta_vs_B0']['point_diff']:+.4f}, "
        f"vs B* {f3_vs_bstar_dev['point_diff']:+.4f}, vs B8 {f3_vs_f1_dev['point_diff']:+.4f}) | "
        f"clean={ev_f3['clean_mean_dice']:.4f} (vs B0 {ev_f3['clean_delta_vs_B0']['point_diff']:+.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
