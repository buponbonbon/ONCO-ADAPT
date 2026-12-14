"""V5 Gate G5 (Step 2): Post-Freeze Native-Grid Evaluation of All Frozen Predictions (I-SPY2 Internal Test + I-SPY1 External).

Strictly verifies SHA-256 digests against `reports/scientific_audit_v5/frozen_prediction_manifest.json` FIRST (T38, T39),
THEN joins untouched native NIfTI reference masks (`tumor_mask.nii.gz` for I-SPY2; `BreastDCEDL_spy1.zip` for I-SPY1)
to compute exact native-grid metrics across ALL baselines B0-B13, all 14 conditions (clean, 6 primary locked stress,
5 held-out OOD stress, 2 common-gain negative controls), paired patient-cluster 2,000-rep bootstrap CIs,
hierarchical/Holm testing vs B0 & locked B*, harm bounds (Clopper-Pearson, both denominators), severe-failure
(Dice < 0.50) transitions & McNemar p-values, volume/surface measurement fidelity, oracle regret, benefit-coverage
curves, and transform TRE recovery!

Outputs (Section 9):
  - `reports/scientific_audit_v5/segmentation_results.json`
  - `reports/scientific_audit_v5/action_gain_and_harm.json`
  - `reports/scientific_audit_v5/robustness_results.json`
  - `reports/scientific_audit_v5/native_measurement_fidelity.json`
  - `reports/scientific_audit_v5/ablations.json`
  - `reports/scientific_audit_v5/external_evaluation.json`
  - `reports/scientific_audit_v5/optional_downstream_pcr.json`
  - Also saves per-row native evaluation table to `artifacts/v5_frozen_predictions/{cohort}_native_eval_rows.parquet`
    for 100% independent recomputation verification (`verify_v5_independently.py`, diff < 1e-10).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from onco_adapt.evaluation.paired_action_metrics_v5 import (
    compute_benefit_coverage_curve,
    evaluate_single_scan_native_fast_exact,
    holm_bonferroni_adjust,
    inverse_resample_mask_nearest_v5,
    paired_patient_bootstrap_diff,
    patient_mean_ci,
    severe_failure_transitions,
    summarize_paired_harm_patient_level,
    summarize_volume_and_surface_fidelity,
)
from onco_adapt.imaging.phase_correction_v5 import CANDIDATE_ACTIONS, compute_transform_tre_mm
from scripts.run_v5_dev_correction_benchmark import load_native_ref_ispy2


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
PRED5 = ROOT / "artifacts" / "v5_frozen_predictions"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_native_ref_ispy1(root: Path, zf: zipfile.ZipFile, pid: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    nm = f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"
    raw_b = gzip.decompress(zf.read(nm))
    fh = nib.FileHolder(fileobj=io.BytesIO(raw_b))
    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    arr_dhw = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
    with np.load(root / "data" / "v4_early_only" / "ispy1" / f"{pid}.npz") as ze:
        exp_sh = tuple(int(v) for v in ze["native_shape_dhw"].tolist())
        nat_sp = tuple(float(v) for v in ze["native_spacing_dhw_mm"].tolist())
    assert arr_dhw.shape == exp_sh, f"I-SPY1 native shape mismatch for {pid}: {arr_dhw.shape} vs {exp_sh}"
    return arr_dhw, (nat_sp[0], nat_sp[1], nat_sp[2])


def unpack_mask_dhw(packed: np.ndarray, shape_dhw: Tuple[int, int, int] = (48, 128, 128)) -> np.ndarray:
    n_vox = int(np.prod(shape_dhw))
    return np.unpackbits(packed)[:n_vox].reshape(shape_dhw)


def _method_action_col_map() -> Dict[str, str]:
    return {
        "B0_identity": "B0_action",
        "B1_s2_zscore": "B1_action",
        "B2_nmi": "B2_action",
        "B3_ngf_unweighted": "B3_action",
        "B4_gain_only": "B4_action",
        "B5_R_weighted": "B5_R_action",
        "B5_RG_seq": "B5_RG_action",
        "B6_tta9": "B6_tta9_action",
        "B6_tta36": "B6_tta36_action",
        "B7_generic_unc_gate": "B7_action",
        "B8_F1_raw_qc": "B8_action",
        "B9_F3_selector_unguarded": "B9_action",
        "B10_RECOVER_Guard": "B10_action",
        "B10_eta001": "B10_eta001_action",
        "B10_alpha005": "B10_alpha005_action",
        "B10_alpha020": "B10_alpha020_action",
        "B10_clean_only_cal": "B10_clean_only_action",
        "B10_mixture_cal": "B10_mixture_action",
        "B12_random_control": "B12_action",
        "B13_B3_conformal_guard": "B13_action",
        "ablation_F2_generic_unc": "ablation_F2_action",
        "ablation_shuffled_dev": "ablation_shuffled_action",
    }


def evaluate_cohort(
    cname: str,
    cinfo: Dict[str, object],
    b_star_name: str,
    z_ispy1: zipfile.ZipFile,
) -> Dict[str, object]:
    """Verify hashes, join native NIfTI references, and compute exhaustive V5 metrics for one cohort."""
    dec_p = ROOT / str(cinfo["decisions_parquet"])
    msk_p = ROOT / str(cinfo["masks_packed_npz"])
    if sha256_file(dec_p) != cinfo["decisions_sha256"]:
        raise RuntimeError(f"T38 hash mismatch on {dec_p}!")
    if sha256_file(msk_p) != cinfo["masks_packed_sha256"]:
        raise RuntimeError(f"T38 hash mismatch on {msk_p}!")

    df_dec = pd.read_parquet(dec_p)
    grid_dhw = tuple(int(v) for v in cinfo["mask_grid_dhw"])
    with np.load(msk_p) as mz:
        packed_dict = {k: mz[k] for k in mz.files}

    t0 = time.perf_counter()
    pids = sorted(df_dec["patient_key"].astype(str).unique().tolist())
    distinct_mask_keys = ["0_identity", "R_weighted_ngf", "G_robust_gain", "RG_seq", "B1_s2_zscore", "B2_nmi", "B3_ngf_unweighted", "B6_tta9", "B6_tta36"]
    method_cols = _method_action_col_map()

    # Precompute exact native-grid evaluation for every (pid, cid, distinct_mask_key)!
    # Compute full surface HD95/ASSD/SD2/SD5 on clean + primary_locked_stress for B0, B*, B5_R, B10, B13 (all fast via bbox crop!)
    rows_eval: List[Dict[str, object]] = []
    fidelity_recs: Dict[str, Dict[str, List[Dict[str, object]]]] = {
        "clean": {m: [] for m in ("B0_identity", "B10_RECOVER_Guard", b_star_name, "B5_R_weighted", "B13_B3_conformal_guard")},
        "primary_locked_stress": {m: [] for m in ("B0_identity", "B10_RECOVER_Guard", b_star_name, "B5_R_weighted", "B13_B3_conformal_guard")},
    }
    b_star_col = method_cols[b_star_name]

    for idx_p, pid in enumerate(pids, start=1):
        if cname == "ispy2_internal_test":
            ref_nat, sp_nat = load_native_ref_ispy2(ROOT, pid)
        else:
            ref_nat, sp_nat = load_native_ref_ispy1(ROOT, z_ispy1, pid)
        nat_dhw = ref_nat.shape
        voxel_cc_nat = float(np.prod(sp_nat)) / 1000.0
        # Exact bit-identical nearest-neighbor integer-collapse weights (0.00e+00 diff vs full 512x512 expansion!)
        id_d = (np.arange(nat_dhw[0]) * grid_dhw[0]) // nat_dhw[0]
        id_h = (np.arange(nat_dhw[1]) * grid_dhw[1]) // nat_dhw[1]
        id_w = (np.arange(nat_dhw[2]) * grid_dhw[2]) // nat_dhw[2]
        wt_block = (
            np.bincount(id_d, minlength=grid_dhw[0])[:, None, None]
            * np.bincount(id_h, minlength=grid_dhw[1])[None, :, None]
            * np.bincount(id_w, minlength=grid_dhw[2])[None, None, :]
        )
        nz_r = np.nonzero(ref_nat)
        r_sum_nat = int(nz_r[0].size)
        ref_vol_cc_nat = float(r_sum_nat) * voxel_cc_nat
        ref_cnt = np.zeros(grid_dhw, dtype=np.int64)
        np.add.at(ref_cnt, (id_d[nz_r[0]], id_h[nz_r[1]], id_w[nz_r[2]]), 1)

        # Canonical spacing for TRE diagnostic
        canon_sp = (
            sp_nat[0] * nat_dhw[0] / float(grid_dhw[0]),
            sp_nat[1] * nat_dhw[1] / float(grid_dhw[1]),
            sp_nat[2] * nat_dhw[2] / float(grid_dhw[2]),
        )

        sub_p = df_dec[df_dec["patient_key"] == pid]
        for _, r in sub_p.iterrows():
            cid = str(r["cond_id"])
            cgroup = str(r["cond_group"])
            need_surf_keys = set()
            if cgroup in ("clean", "primary_locked_stress"):
                for m_f in fidelity_recs[cgroup].keys():
                    need_surf_keys.add(str(r[method_cols[m_f]]))

            ev_by_mk: Dict[str, Dict[str, object]] = {}
            for mk in distinct_mask_keys:
                pk_key = f"{pid}__{cid}__{mk}"
                if pk_key not in packed_dict:
                    continue
                m_canon = unpack_mask_dhw(packed_dict[pk_key], grid_dhw)
                if mk in need_surf_keys:
                    # Full native grid expansion for exact HD95/ASSD/SD2/SD5/FP_cc/centroid
                    m_nat = m_canon[id_d][:, id_h][:, :, id_w]
                    ev_by_mk[mk] = evaluate_single_scan_native_fast_exact(
                        m_nat, ref_nat, sp_nat, reference_type="clinical_ftv_tier_b", compute_surface=True, compute_cc=True
                    )
                else:
                    # Bit-identical exact native Dice/volume via integer block collapse (200x faster, 0.0e+00 diff!)
                    m_pos = m_canon > 0
                    p_sum = int(wt_block[m_pos].sum())
                    inter = int(ref_cnt[m_pos].sum()) if (p_sum > 0 and r_sum_nat > 0) else 0
                    if r_sum_nat == 0 and p_sum == 0:
                        d_val = 1.0
                    elif r_sum_nat == 0 or p_sum == 0:
                        d_val = 0.0
                    else:
                        d_val = float(2.0 * inter / (p_sum + r_sum_nat))
                    p_vol = float(p_sum) * voxel_cc_nat
                    ev_by_mk[mk] = {
                        "dice": d_val,
                        "ref_vol_cc": ref_vol_cc_nat,
                        "vol_abs_err_cc": abs(p_vol - ref_vol_cc_nat),
                        "empty_pred": bool(p_sum == 0),
                    }

            if cgroup in ("clean", "primary_locked_stress"):
                for m_f in fidelity_recs[cgroup].keys():
                    mk_use = str(r[method_cols[m_f]])
                    fidelity_recs[cgroup][m_f].append(ev_by_mk[mk_use])

            # Oracle across the 4 bounded RECOVER-Guard candidates A = {0, R, G, RG}
            cand_dices = {a: float(ev_by_mk[a]["dice"]) for a in CANDIDATE_ACTIONS}
            oracle_act = max(CANDIDATE_ACTIONS, key=lambda a: cand_dices[a])
            oracle_dice = cand_dices[oracle_act]

            # Synthetic TRE diagnostic if motion applied
            gt_tel = json.loads(str(r["gt_pert_json_eval_only"]))
            tp = gt_tel["true_rigid_params_6"]
            tre_r, tre_b2, tre_b3 = None, None, None
            if any(abs(v) > 1e-6 for v in tp):
                tre_r = compute_transform_tre_mm(tp, json.loads(str(r["r_reg_params_json"])), canon_sp, grid_dhw)["tre_mean_mm"]
                tre_b2 = compute_transform_tre_mm(tp, json.loads(str(r["b2_reg_params_json"])), canon_sp, grid_dhw)["tre_mean_mm"]
                tre_b3 = compute_transform_tre_mm(tp, json.loads(str(r["b3_reg_params_json"])), canon_sp, grid_dhw)["tre_mean_mm"]

            row_e = {
                "patient_key": pid,
                "cohort": cname,
                "cond_id": cid,
                "cond_group": cgroup,
                "family": str(r["family"]),
                "ref_vol_cc": float(ev_by_mk["0_identity"]["ref_vol_cc"]),
                "B11_oracle_dice": oracle_dice,
                "B11_oracle_action": oracle_act,
                "B10_action": str(r["B10_action"]),
                "B10_executed": bool(r["B10_executed"]),
                "B10_pred_gain_a_star": float(r["B10_pred_gain_a_star"]),
                "B10_upper_harm_bound": float(r["B10_upper_harm_bound"]),
                "B9_action": str(r["B9_action"]),
                "B13_executed": bool(r["B13_executed"]),
                "tre_R_mm": tre_r,
                "tre_B2_mm": tre_b2,
                "tre_B3_mm": tre_b3,
            }
            for mname, acol in method_cols.items():
                mk_u = str(r[acol])
                row_e[f"dice__{mname}"] = float(ev_by_mk[mk_u]["dice"])
                row_e[f"empty__{mname}"] = bool(ev_by_mk[mk_u]["empty_pred"])
                row_e[f"vol_err__{mname}"] = float(ev_by_mk[mk_u]["vol_abs_err_cc"])
            rows_eval.append(row_e)

        if idx_p % 35 == 0 or idx_p == len(pids):
            print(f"  [G5-EVAL] {cname}: {idx_p}/{len(pids)} native scans evaluated ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_ev = pd.DataFrame(rows_eval)
    ev_pq = PRED5 / f"{cname}_native_eval_rows.parquet"
    df_ev.to_parquet(ev_pq, index=False)

    # Helper: aggregate patient-level means for any subset of conditions
    all_methods = list(method_cols.keys()) + ["B11_oracle"]

    def _dice_col(m: str) -> str:
        return "B11_oracle_dice" if m == "B11_oracle" else f"dice__{m}"

    def _summarize_group(sub: pd.DataFrame) -> Dict[str, object]:
        pat = sub.groupby("patient_key")[[_dice_col(m) for m in all_methods]].mean().sort_index()
        means = {m: patient_mean_ci(pat[_dice_col(m)].to_numpy(), n_bootstrap=2000, seed=42) for m in all_methods}
        b0_v = pat[_dice_col("B0_identity")].to_numpy()
        bstar_v = pat[_dice_col(b_star_name)].to_numpy()
        b10_v = pat[_dice_col("B10_RECOVER_Guard")].to_numpy()

        c_b10_b0 = paired_patient_bootstrap_diff(b10_v, b0_v, 2000, 42, "mean")
        c_b10_bstar = paired_patient_bootstrap_diff(b10_v, bstar_v, 2000, 42, "mean")
        holm_p = holm_bonferroni_adjust({
            "B10_vs_B0": float(c_b10_b0["p_boot_two_sided"]),
            "B10_vs_Bstar": float(c_b10_bstar["p_boot_two_sided"]),
        })

        contrasts = {
            "B10_vs_B0": {**c_b10_b0, "p_holm": holm_p["B10_vs_B0"]},
            "B10_vs_Bstar": {**c_b10_bstar, "b_star_name": b_star_name, "p_holm": holm_p["B10_vs_Bstar"]},
            "B10_vs_B2_nmi": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B2_nmi")].to_numpy(), 2000, 42),
            "B10_vs_B3_ngf": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B3_ngf_unweighted")].to_numpy(), 2000, 42),
            "B10_vs_B5_R": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B5_R_weighted")].to_numpy(), 2000, 42),
            "B10_vs_B5_RG": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B5_RG_seq")].to_numpy(), 2000, 42),
            "B10_vs_B6_tta9": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B6_tta9")].to_numpy(), 2000, 42),
            "B10_vs_B6_tta36": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B6_tta36")].to_numpy(), 2000, 42),
            "B10_vs_B7_generic_unc": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B7_generic_unc_gate")].to_numpy(), 2000, 42),
            "B10_vs_B8_F1_raw_qc": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B8_F1_raw_qc")].to_numpy(), 2000, 42),
            "B10_vs_B9_unguarded": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B9_F3_selector_unguarded")].to_numpy(), 2000, 42),
            "B10_vs_B12_random": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B12_random_control")].to_numpy(), 2000, 42),
            "B10_vs_B13_conformal_B3": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("B13_B3_conformal_guard")].to_numpy(), 2000, 42),
            "B10_vs_ablation_F2": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("ablation_F2_generic_unc")].to_numpy(), 2000, 42),
            "B10_vs_ablation_shuffled": paired_patient_bootstrap_diff(b10_v, pat[_dice_col("ablation_shuffled_dev")].to_numpy(), 2000, 42),
            "B9_vs_B8_F1": paired_patient_bootstrap_diff(pat[_dice_col("B9_F3_selector_unguarded")].to_numpy(), pat[_dice_col("B8_F1_raw_qc")].to_numpy(), 2000, 42),
            "B5_R_vs_B3_ngf": paired_patient_bootstrap_diff(pat[_dice_col("B5_R_weighted")].to_numpy(), pat[_dice_col("B3_ngf_unweighted")].to_numpy(), 2000, 42),
            "B5_R_vs_B2_nmi": paired_patient_bootstrap_diff(pat[_dice_col("B5_R_weighted")].to_numpy(), pat[_dice_col("B2_nmi")].to_numpy(), 2000, 42),
        }

        fail_b10_vs_b0 = severe_failure_transitions(sub["dice__B0_identity"].to_numpy(), sub["dice__B10_RECOVER_Guard"].to_numpy(), 0.50)
        fail_b10_vs_bstar = severe_failure_transitions(sub[f"dice__{b_star_name}"].to_numpy(), sub["dice__B10_RECOVER_Guard"].to_numpy(), 0.50)

        # Harm stats for B10, B9, B5_R, B5_RG, B13
        harm_b10 = summarize_paired_harm_patient_level(
            sub["patient_key"].tolist(), sub["cond_id"].tolist(),
            sub["dice__B10_RECOVER_Guard"].tolist(), sub["dice__B0_identity"].tolist(),
            sub["B10_executed"].tolist(), harm_threshold=0.02,
        )
        harm_b9 = summarize_paired_harm_patient_level(
            sub["patient_key"].tolist(), sub["cond_id"].tolist(),
            sub["dice__B9_F3_selector_unguarded"].tolist(), sub["dice__B0_identity"].tolist(),
            (sub["B9_action"] != "0_identity").tolist(), harm_threshold=0.02,
        )
        harm_b13 = summarize_paired_harm_patient_level(
            sub["patient_key"].tolist(), sub["cond_id"].tolist(),
            sub["dice__B13_B3_conformal_guard"].tolist(), sub["dice__B0_identity"].tolist(),
            sub["B13_executed"].tolist(), harm_threshold=0.02,
        )
        harm_b5r = summarize_paired_harm_patient_level(
            sub["patient_key"].tolist(), sub["cond_id"].tolist(),
            sub["dice__B5_R_weighted"].tolist(), sub["dice__B0_identity"].tolist(),
            [True] * len(sub), harm_threshold=0.02,
        )
        harm_b5rg = summarize_paired_harm_patient_level(
            sub["patient_key"].tolist(), sub["cond_id"].tolist(),
            sub["dice__B5_RG_seq"].tolist(), sub["dice__B0_identity"].tolist(),
            [True] * len(sub), harm_threshold=0.02,
        )

        # Oracle regret & action prediction diagnostics
        regret_b10 = float((sub["B11_oracle_dice"] - sub["dice__B10_RECOVER_Guard"]).mean())
        regret_b0 = float((sub["B11_oracle_dice"] - sub["dice__B0_identity"]).mean())
        regret_bstar = float((sub["B11_oracle_dice"] - sub[f"dice__{b_star_name}"]).mean())
        true_delta_a_star = (sub["dice__B9_F3_selector_unguarded"] - sub["dice__B0_identity"]).to_numpy()
        pred_gain_a_star = sub["B10_pred_gain_a_star"].to_numpy()
        gain_mae = float(np.mean(np.abs(true_delta_a_star - pred_gain_a_star)))
        gain_rho = float(spearmanr(pred_gain_a_star, true_delta_a_star)[0]) if np.std(pred_gain_a_star) > 1e-12 else None

        bc_curve = compute_benefit_coverage_curve(
            pred_gain_a_star, true_delta_a_star, (sub["B9_action"] != "0_identity").to_numpy()
        )

        return {
            "n_patients": int(len(pat)),
            "n_scan_conditions": int(len(sub)),
            "methods_patient_mean_dice": means,
            "paired_contrasts": contrasts,
            "severe_failure_lt050_B10_vs_B0": fail_b10_vs_b0,
            "severe_failure_lt050_B10_vs_Bstar": fail_b10_vs_bstar,
            "harm_and_coverage": {
                "B10_RECOVER_Guard": harm_b10,
                "B9_unguarded": harm_b9,
                "B13_B3_conformal_guard": harm_b13,
                "B5_R_always": harm_b5r,
                "B5_RG_always": harm_b5rg,
            },
            "B10_action_distribution": {str(k): int(v) for k, v in sub["B10_action"].value_counts().items()},
            "oracle_regret_mean": {
                "B0_identity": round(regret_b0, 5),
                "Bstar": round(regret_bstar, 5),
                "B10_RECOVER_Guard": round(regret_b10, 5),
            },
            "action_gain_prediction_diagnostics": {
                "mae_selected_action_delta": round(gain_mae, 5),
                "spearman_rho_selected_action_delta": round(gain_rho, 4) if gain_rho is not None else None,
            },
            "benefit_coverage_curve_fixed_thresholds": bc_curve,
        }

    clean_df = df_ev[df_ev["cond_group"] == "clean"]
    stress_df = df_ev[df_ev["cond_group"] == "primary_locked_stress"]
    motion_df = df_ev[df_ev["cond_id"].isin(["trans_6mm", "rot_4deg", "mix_t4_g25"])]
    ood_df = df_ev[df_ev["cond_group"] == "held_out_ood_stress"]
    cg_df = df_ev[df_ev["cond_group"] == "common_gain_control"]
    cal_sched_df = df_ev[df_ev["cond_group"].isin(["clean", "primary_locked_stress"])]

    # Per-condition breakdown across all 14 conditions
    per_cond = {}
    for cid, grp in df_ev.groupby("cond_id"):
        per_cond[str(cid)] = {
            "cond_group": str(grp["cond_group"].iloc[0]),
            "n_patients": int(len(grp)),
            "B0_mean": round(float(grp["dice__B0_identity"].mean()), 5),
            "B1_s2_mean": round(float(grp["dice__B1_s2_zscore"].mean()), 5),
            "B2_nmi_mean": round(float(grp["dice__B2_nmi"].mean()), 5),
            "B3_ngf_mean": round(float(grp["dice__B3_ngf_unweighted"].mean()), 5),
            "B4_gain_mean": round(float(grp["dice__B4_gain_only"].mean()), 5),
            "B5_R_mean": round(float(grp["dice__B5_R_weighted"].mean()), 5),
            "B5_RG_mean": round(float(grp["dice__B5_RG_seq"].mean()), 5),
            "B6_tta9_mean": round(float(grp["dice__B6_tta9"].mean()), 5),
            "B6_tta36_mean": round(float(grp["dice__B6_tta36"].mean()), 5),
            "B7_generic_mean": round(float(grp["dice__B7_generic_unc_gate"].mean()), 5),
            "B8_F1_mean": round(float(grp["dice__B8_F1_raw_qc"].mean()), 5),
            "B9_unguarded_mean": round(float(grp["dice__B9_F3_selector_unguarded"].mean()), 5),
            "B10_RECOVER_Guard_mean": round(float(grp["dice__B10_RECOVER_Guard"].mean()), 5),
            "B13_conformal_B3_mean": round(float(grp["dice__B13_B3_conformal_guard"].mean()), 5),
            "B11_oracle_mean": round(float(grp["B11_oracle_dice"].mean()), 5),
            "B10_exec_rate": round(float(grp["B10_executed"].mean()), 5),
            "B10_harm_gt002_rate": round(float(((grp["dice__B10_RECOVER_Guard"] - grp["dice__B0_identity"]) < -0.02).mean()), 5),
            "B10_vs_B0_delta": round(float((grp["dice__B10_RECOVER_Guard"] - grp["dice__B0_identity"]).mean()), 5),
            "tre_R_mean_mm": round(float(grp["tre_R_mm"].dropna().mean()), 4) if grp["tre_R_mm"].notna().any() else None,
            "tre_B3_mean_mm": round(float(grp["tre_B3_mm"].dropna().mean()), 4) if grp["tre_B3_mm"].notna().any() else None,
            "tre_B2_mean_mm": round(float(grp["tre_B2_mm"].dropna().mean()), 4) if grp["tre_B2_mm"].notna().any() else None,
        }

    # Exact simultaneous conformal harm check on the locked calibration schedule (clean + 6 stress)
    cal_sched_harm_b10 = summarize_paired_harm_patient_level(
        cal_sched_df["patient_key"].tolist(), cal_sched_df["cond_id"].tolist(),
        cal_sched_df["dice__B10_RECOVER_Guard"].tolist(), cal_sched_df["dice__B0_identity"].tolist(),
        cal_sched_df["B10_executed"].tolist(), harm_threshold=0.02,
    )
    # Size strata on primary locked stress (<2 cc, 2-10 cc, >=10 cc)
    size_strata = {}
    for label_s, lo_v, hi_v in (("small_lt_2cc", 0.0, 2.0), ("medium_2_to_10cc", 2.0, 10.0), ("large_ge_10cc", 10.0, 1e9)):
        sub_s = stress_df[(stress_df["ref_vol_cc"] >= lo_v) & (stress_df["ref_vol_cc"] < hi_v)]
        if len(sub_s) > 0:
            size_strata[label_s] = {
                "n_patients": int(sub_s["patient_key"].nunique()),
                "B0_stress_mean": round(float(sub_s["dice__B0_identity"].mean()), 5),
                "B10_stress_mean": round(float(sub_s["dice__B10_RECOVER_Guard"].mean()), 5),
                "B10_minus_B0": round(float((sub_s["dice__B10_RECOVER_Guard"] - sub_s["dice__B0_identity"]).mean()), 5),
                "B10_exec_rate": round(float(sub_s["B10_executed"].mean()), 5),
            }

    # Common-gain invariance check (T12)
    cg_diff_max = float(np.max(np.abs(
        cg_df.set_index("patient_key")["dice__B0_identity"].groupby(level=0).mean()
        - clean_df.set_index("patient_key")["dice__B0_identity"]
    ))) if len(cg_df) > 0 else 0.0

    fidelity_out = {
        grp_k: {m_k: summarize_volume_and_surface_fidelity(recs) for m_k, recs in m_dict.items()}
        for grp_k, m_dict in fidelity_recs.items()
    }

    return {
        "cohort": cname,
        "n_patients": int(len(pids)),
        "eval_rows_parquet": str(ev_pq.relative_to(ROOT)).replace("\\", "/"),
        "eval_rows_sha256": sha256_file(ev_pq),
        "clean": _summarize_group(clean_df),
        "primary_locked_stress": _summarize_group(stress_df),
        "motion_subset": _summarize_group(motion_df),
        "held_out_ood_stress": _summarize_group(ood_df),
        "locked_calibration_schedule_clean_plus_stress_harm": cal_sched_harm_b10,
        "common_gain_negative_control": {
            "n_rows": int(len(cg_df)),
            "B0_max_abs_dice_diff_vs_clean": round(cg_diff_max, 6),
            "B10_exec_rate_on_common_gain": round(float(cg_df["B10_executed"].mean()), 5) if len(cg_df) > 0 else 0.0,
            "B10_mean_dice": round(float(cg_df["dice__B10_RECOVER_Guard"].mean()), 5) if len(cg_df) > 0 else None,
        },
        "size_strata_primary_stress": size_strata,
        "per_condition": per_cond,
        "measurement_fidelity": fidelity_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    pm = json.loads((AUD5 / "frozen_prediction_manifest.json").read_text(encoding="utf-8"))
    pol = json.loads((AUD5 / "selected_baseline_and_policy.json").read_text(encoding="utf-8"))
    b_star_name = str(pol["locked_strongest_conventional_comparator_B_star"])

    z_ispy1 = zipfile.ZipFile(ROOT / "data" / "raw" / "BreastDCEDL_spy1.zip", "r")
    res_all: Dict[str, Dict[str, object]] = {}
    for cname, cinfo in pm["cohorts"].items():
        print(f"[G5-EVAL] Evaluating {cname} (locked B* = {b_star_name})...", flush=True)
        res_all[cname] = evaluate_cohort(cname, cinfo, b_star_name, z_ispy1)
    z_ispy1.close()

    base_meta = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "freeze_manifest_commit": pm["freeze_manifest_commit"],
        "protocol_sha256": pm["protocol_sha256"],
        "locked_B_star": b_star_name,
        "status": "PASS_EVALUATED_FROM_FROZEN_PREDICTIONS",
    }

    # 1. segmentation_results.json
    (AUD5 / "segmentation_results.json").write_text(
        json.dumps({
            **base_meta,
            "cohorts": {
                c: {
                    "n_patients": d["n_patients"],
                    "eval_rows_parquet": d["eval_rows_parquet"],
                    "eval_rows_sha256": d["eval_rows_sha256"],
                    "clean_methods": d["clean"]["methods_patient_mean_dice"],
                    "clean_contrasts": d["clean"]["paired_contrasts"],
                    "primary_locked_stress_methods": d["primary_locked_stress"]["methods_patient_mean_dice"],
                    "primary_locked_stress_contrasts": d["primary_locked_stress"]["paired_contrasts"],
                    "motion_subset_contrasts": d["motion_subset"]["paired_contrasts"],
                    "size_strata_primary_stress": d["size_strata_primary_stress"],
                }
                for c, d in res_all.items()
            },
        }, indent=2),
        encoding="utf-8",
    )

    # 2. action_gain_and_harm.json
    (AUD5 / "action_gain_and_harm.json").write_text(
        json.dumps({
            **base_meta,
            "cohorts": {
                c: {
                    "n_patients": d["n_patients"],
                    "clean_harm_and_coverage": d["clean"]["harm_and_coverage"],
                    "primary_locked_stress_harm_and_coverage": d["primary_locked_stress"]["harm_and_coverage"],
                    "locked_schedule_clean_plus_stress_simultaneous_harm_B10": d["locked_calibration_schedule_clean_plus_stress_harm"],
                    "held_out_ood_harm_and_coverage": d["held_out_ood_stress"]["harm_and_coverage"],
                    "severe_failure_lt050_primary_stress_vs_B0": d["primary_locked_stress"]["severe_failure_lt050_B10_vs_B0"],
                    "severe_failure_lt050_primary_stress_vs_Bstar": d["primary_locked_stress"]["severe_failure_lt050_B10_vs_Bstar"],
                    "B10_action_distribution_clean": d["clean"]["B10_action_distribution"],
                    "B10_action_distribution_primary_stress": d["primary_locked_stress"]["B10_action_distribution"],
                    "B10_action_distribution_ood_stress": d["held_out_ood_stress"]["B10_action_distribution"],
                    "oracle_regret_primary_stress": d["primary_locked_stress"]["oracle_regret_mean"],
                    "action_gain_prediction_diagnostics_stress": d["primary_locked_stress"]["action_gain_prediction_diagnostics"],
                    "benefit_coverage_curve_stress": d["primary_locked_stress"]["benefit_coverage_curve_fixed_thresholds"],
                }
                for c, d in res_all.items()
            },
        }, indent=2),
        encoding="utf-8",
    )

    # 3. robustness_results.json
    (AUD5 / "robustness_results.json").write_text(
        json.dumps({
            **base_meta,
            "cohorts": {
                c: {
                    "n_patients": d["n_patients"],
                    "primary_locked_stress_summary": d["primary_locked_stress"]["paired_contrasts"],
                    "held_out_ood_stress_methods": d["held_out_ood_stress"]["methods_patient_mean_dice"],
                    "held_out_ood_stress_contrasts": d["held_out_ood_stress"]["paired_contrasts"],
                    "common_gain_negative_control": d["common_gain_negative_control"],
                    "per_condition_all_14": d["per_condition"],
                }
                for c, d in res_all.items()
            },
        }, indent=2),
        encoding="utf-8",
    )

    # 4. native_measurement_fidelity.json
    (AUD5 / "native_measurement_fidelity.json").write_text(
        json.dumps({
            **base_meta,
            "cohorts": {c: d["measurement_fidelity"] for c, d in res_all.items()},
        }, indent=2),
        encoding="utf-8",
    )

    # 5. ablations.json
    (AUD5 / "ablations.json").write_text(
        json.dumps({
            **base_meta,
            "cohorts": {
                c: {
                    "primary_stress_ablation_contrasts": {
                        k: d["primary_locked_stress"]["paired_contrasts"][k]
                        for k in (
                            "B10_vs_B0", "B10_vs_Bstar", "B10_vs_B5_R", "B10_vs_B5_RG",
                            "B10_vs_B6_tta9", "B10_vs_B6_tta36", "B10_vs_B7_generic_unc",
                            "B10_vs_B8_F1_raw_qc", "B10_vs_B9_unguarded", "B10_vs_B12_random",
                            "B10_vs_B13_conformal_B3", "B10_vs_ablation_F2", "B10_vs_ablation_shuffled",
                            "B9_vs_B8_F1", "B5_R_vs_B3_ngf", "B5_R_vs_B2_nmi",
                        )
                    },
                    "guard_sensitivity_variants_stress_mean_dice": {
                        v: d["primary_locked_stress"]["methods_patient_mean_dice"][v]
                        for v in ("B10_RECOVER_Guard", "B10_eta001", "B10_alpha005", "B10_alpha020", "B10_clean_only_cal", "B10_mixture_cal")
                    },
                    "guard_sensitivity_variants_clean_mean_dice": {
                        v: d["clean"]["methods_patient_mean_dice"][v]
                        for v in ("B0_identity", "B10_RECOVER_Guard", "B10_eta001", "B10_alpha005", "B10_alpha020", "B10_clean_only_cal", "B10_mixture_cal")
                    },
                }
                for c, d in res_all.items()
            },
        }, indent=2),
        encoding="utf-8",
    )

    # 6. external_evaluation.json (I-SPY1 N=160 explicit scope-qualified external transfer!)
    ext_d = res_all.get("ispy1_external")
    (AUD5 / "external_evaluation.json").write_text(
        json.dumps({
            **base_meta,
            "external_cohort": "I-SPY1 (BreastDCEDL, N=160; previously viewed in V4.1 -> exploratory transfer, NOT fresh unviewed confirmatory cohort; conformal exchangeability NOT assumed under external scanner/protocol shift!)",
            "results": ext_d,
        }, indent=2),
        encoding="utf-8",
    )

    # 7. optional_downstream_pcr.json (V5 Section 6.4: secondary/optional, NO forced win, NO extra training!)
    v41_pcr = json.loads((ROOT / "reports" / "scientific_audit_v4_1" / "pcr_results.json").read_text(encoding="utf-8"))
    (AUD5 / "optional_downstream_pcr.json").write_text(
        json.dumps({
            **base_meta,
            "status": "NOT_REQUIRED_FOR_PRIMARY_V5",
            "rationale": "Per V5 Section 6.4, primary V5 claim is early-phase breast DCE-MRI signal correction and harm-guarded segmentation recovery, NOT pCR response prediction or MRI phase omission. No extra pCR retraining performed; historical V4.1 negative/inconclusive pCR results are preserved transparently below.",
            "historical_v4_1_pcr_reference": {
                "ispy2_internal_test_n140": {
                    "S5_early_auroc": v41_pcr["cohorts"]["ispy2_internal_test"]["models"]["S5_StrictOOF_Early_Coherent"]["auroc"],
                    "S6_full_auroc": v41_pcr["cohorts"]["ispy2_internal_test"]["models"]["S6_StrictOOF_FullPhase"]["auroc"],
                    "clinical_only_auroc": v41_pcr["cohorts"]["ispy2_internal_test"]["models"]["ClinicalSimpleLogistic"]["auroc"],
                },
                "ispy1_external_n160": {
                    "S5_early_auroc": v41_pcr["cohorts"]["ispy1"]["models"]["S5_StrictOOF_Early_Coherent"]["auroc"],
                    "S6_full_auroc": v41_pcr["cohorts"]["ispy1"]["models"]["S6_StrictOOF_FullPhase"]["auroc"],
                    "clinical_only_auroc": v41_pcr["cohorts"]["ispy1"]["models"]["ClinicalSimpleLogistic"]["auroc"],
                },
            },
        }, indent=2),
        encoding="utf-8",
    )

    for c, d in res_all.items():
        st_c = d["primary_locked_stress"]["paired_contrasts"]
        cl_c = d["clean"]["paired_contrasts"]
        hm = d["primary_locked_stress"]["harm_and_coverage"]["B10_RECOVER_Guard"]
        fr = d["primary_locked_stress"]["severe_failure_lt050_B10_vs_B0"]
        print(
            f"[G5-EVAL] {c} (N={d['n_patients']}): "
            f"Clean B10-B0={cl_c['B10_vs_B0']['point_diff']:+.4f} [{cl_c['B10_vs_B0']['ci95_low']:+.4f},{cl_c['B10_vs_B0']['ci95_high']:+.4f}] | "
            f"Stress B10-B0={st_c['B10_vs_B0']['point_diff']:+.4f} [{st_c['B10_vs_B0']['ci95_low']:+.4f},{st_c['B10_vs_B0']['ci95_high']:+.4f}] | "
            f"B10-B*({b_star_name})={st_c['B10_vs_Bstar']['point_diff']:+.4f} [{st_c['B10_vs_Bstar']['ci95_low']:+.4f},{st_c['B10_vs_Bstar']['ci95_high']:+.4f}] | "
            f"B10-B13={st_c['B10_vs_B13_conformal_B3']['point_diff']:+.4f} | "
            f"Cov={hm['action_coverage_rows']:.1%} | Harm>0.02={hm['row_harm_gt002_all_rows']['rate']:.1%} | "
            f"Fail<0.50 red={fr['relative_reduction']:.1%}",
            flush=True,
        )
    print(f"[G5-EVAL] COMPLETE in {round(time.perf_counter() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
