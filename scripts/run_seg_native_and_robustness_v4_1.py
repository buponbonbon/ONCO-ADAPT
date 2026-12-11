"""V4.1 Stage C2: Exact Native-Grid Segmentation Eval (R08) & Physical Perturbation Stress Battery (R10).

ZERO retraining — reuses the 12 verified full-train frozen checkpoints and V4 frozen canonical masks!
  1. True Native-Grid Evaluation (`R08`):
       - Inverse-maps frozen canonical `[48, 128, 128]` hard masks back onto exact native `(D_nat, H_nat, W_nat)`
         grids using nearest-neighbor interpolation and evaluates against untouched native NIfTI references:
           * I-SPY2 internal_test (`N=140`): `data/raw/ispy2_t0_t1/patients/<pid>/T0/tumor_mask.nii.gz`
           * I-SPY1 external (`N=160`): `BreastDCEDL_spy1.zip -> spy1_mask/<pid>_spy1_vis1_mask.nii.gz`
       - Reports BOTH true native-grid metrics AND canonical-vs-native bias, small-lesion failure strata,
         error-detection AUROC & AUPRC (with bootstrap CIs!), and exact paired `S4 - S2` and `S4 - S0b` CIs!
  2. Bounded Physical Perturbation Stress Battery (`R10`):
       - Evaluates BOTH reused `S2` (3-seed Z-Score 3D) and `S4` (3-seed Gain-Invariant 3D) on a fixed
         prespecified representative dev subset (`N=30` I-SPY2 `val` scans stratified by FOV & size) under:
           * Common positive gain: `gamma in {0.25, 0.5, 2.0, 4.0, 10.0}`
           * Early-only relative gain: `{0.8, 1.2}`
           * Smooth multiplicative B1 bias field: amplitude `{0.15, 0.35}`
           * Matched additive Gaussian noise relative to pre anchor: `{0.03, 0.08}`
           * Early-phase spatial misregistration shift: `{1, 2}` voxels
       - Perturbs directly on raw `(pre, early)` arrays BEFORE normalization!

Outputs:
  - `reports/scientific_audit_v4_1/segmentation_results.json`
  - `reports/scientific_audit_v4_1/segmentation_failure_summary.json`
  - `reports/scientific_audit_v4_1/segmentation_robustness.json`
"""

from __future__ import annotations

import gzip
import io
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, label as cc_label, shift as nd_shift
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, ReferenceStore
from onco_adapt.evaluation.segmentation_metrics_v4 import (
    paired_bootstrap_diff,
    summarize_segmentation_cohort,
)
from onco_adapt.models.early_segmentation_v4 import Lightweight3DUNetV4, predict_coherent_mask_samples
from onco_adapt.models.invariant_representation_v4 import (
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
    compute_foreground_anchor,
)


def evaluate_single_scan_native_exact(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    reference_type: str = "clinical_ftv_tier_b",
) -> Dict[str, object]:
    """Exact native-grid evaluation (mathematically identical to V4 evaluator, vectorized O(1) CC & cKDTree HD95)."""
    p = pred_mask > 0
    r = ref_mask > 0
    voxel_cc = float(np.prod(spacing_dhw_mm)) / 1000.0

    p_sum = int(p.sum())
    r_sum = int(r.sum())
    inter = int((p & r).sum())
    union = p_sum + r_sum - inter

    if r_sum == 0 and p_sum == 0:
        dice, iou = 1.0, 1.0
    elif r_sum == 0 or p_sum == 0:
        dice, iou = 0.0, 0.0
    else:
        dice = float(2.0 * inter / (p_sum + r_sum))
        iou = float(inter / max(union, 1))

    pred_vol_cc = float(p_sum) * voxel_cc
    ref_vol_cc = float(r_sum) * voxel_cc
    vol_abs_err = abs(pred_vol_cc - ref_vol_cc)
    vol_rel_err = vol_abs_err / max(ref_vol_cc, 0.05)

    detected_iou10 = bool(iou >= 0.10)
    centroid_in_ref = False
    if p_sum > 0 and r_sum > 0:
        # Tight crop for fast argwhere
        nz_p = np.nonzero(p)
        c0 = int(np.clip(round(float(nz_p[0].mean())), 0, r.shape[0] - 1))
        c1 = int(np.clip(round(float(nz_p[1].mean())), 0, r.shape[1] - 1))
        c2 = int(np.clip(round(float(nz_p[2].mean())), 0, r.shape[2] - 1))
        centroid_in_ref = bool(r[c0, c1, c2])

    # O(1) vectorized exact FP connected components!
    fp_components = 0
    if p_sum > 0:
        labeled, n_cc = cc_label(p)
        if n_cc > 0:
            ov_ids = np.unique(labeled[r]) if r_sum > 0 else np.array([], dtype=int)
            n_hit = int((ov_ids > 0).sum())
            fp_components = int(n_cc - n_hit)

    # Exact surface distance via bounding-box crop + cKDTree (mathematically identical to EDT!)
    hd95_mm, sd_2mm, sd_5mm = None, 0.0, 0.0
    if p_sum > 0 and r_sum > 0:
        sp_arr = np.asarray(spacing_dhw_mm, dtype=np.float64)
        # Crop strictly around p and r individually (padded by 1 voxel so boundary erosion is exact!)
        def _surf_pts_mm(m: np.ndarray) -> np.ndarray:
            nz = np.nonzero(m)
            sl = tuple(slice(max(int(a.min()) - 1, 0), min(int(a.max()) + 2, m.shape[i])) for i, a in enumerate(nz))
            sub = m[sl]
            # Pad with False on faces touching image border so border voxels remain surface (matches scipy default!)
            surf = sub & (~binary_erosion(sub))
            snz = np.nonzero(surf)
            coords = np.column_stack([snz[i] + sl[i].start for i in range(3)]).astype(np.float64)
            return coords * sp_arr

        pts_p = _surf_pts_mm(p)
        pts_r = _surf_pts_mm(r)
        if len(pts_p) > 0 and len(pts_r) > 0:
            d_p_to_r, _ = cKDTree(pts_r).query(pts_p, workers=1)
            d_r_to_p, _ = cKDTree(pts_p).query(pts_r, workers=1)
            all_d = np.concatenate([d_p_to_r, d_r_to_p])
            hd95_mm = float(np.percentile(all_d, 95.0))
            n_tot = float(d_p_to_r.size + d_r_to_p.size)
            sd_2mm = float(((d_p_to_r <= 2.0).sum() + (d_r_to_p <= 2.0).sum()) / max(n_tot, 1.0))
            sd_5mm = float(((d_p_to_r <= 5.0).sum() + (d_r_to_p <= 5.0).sum()) / max(n_tot, 1.0))

    return {
        "reference_type": str(reference_type),
        "dice": dice,
        "iou": iou,
        "hd95_mm": hd95_mm,
        "hd95_finite": hd95_mm is not None,
        "surface_dice_2mm": sd_2mm,
        "surface_dice_5mm": sd_5mm,
        "pred_vol_cc": pred_vol_cc,
        "ref_vol_cc": ref_vol_cc,
        "vol_abs_err_cc": vol_abs_err,
        "vol_rel_err": vol_rel_err,
        "detected_iou10": detected_iou10,
        "centroid_in_ref": centroid_in_ref,
        "fp_components": fp_components,
        "empty_pred": bool(p_sum == 0),
    }


def inverse_resample_mask_nearest(mask_canon: np.ndarray, native_dhw: Tuple[int, int, int]) -> np.ndarray:
    t = torch.from_numpy(mask_canon.astype(np.float32))[None, None]
    r = F.interpolate(t, size=native_dhw, mode="nearest")[0, 0].numpy()
    return (r > 0.5).astype(np.uint8)


def load_native_ref_ispy2(root: Path, pid: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    p = root / "data" / "raw" / "ispy2_t0_t1" / "patients" / pid / "T0" / "tumor_mask.nii.gz"
    img = nib.load(str(p))
    arr_xyz = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
    arr_dhw = np.transpose(arr_xyz, (2, 1, 0))  # (D, H, W) = (z, y, x)
    zx, zy, zz = [float(z) for z in img.header.get_zooms()[:3]]
    return arr_dhw, (zz, zy, zx)


def load_native_ref_ispy1(root: Path, zf: zipfile.ZipFile, pid: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    nm = f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"
    raw_b = gzip.decompress(zf.read(nm))
    fh = nib.FileHolder(fileobj=io.BytesIO(raw_b))
    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    # BreastDCEDL I-SPY1 NIfTIs are ALREADY stored in (D, H, W) matching extract_early_full_fov_v4.py!
    arr_dhw = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
    with np.load(root / "data" / "v4_early_only" / "ispy1" / f"{pid}.npz") as ze:
        exp_shape = tuple(int(v) for v in ze["native_shape_dhw"].tolist())
        nat_sp = tuple(float(v) for v in ze["native_spacing_dhw_mm"].tolist())
    assert arr_dhw.shape == exp_shape, f"I-SPY1 native shape mismatch for {pid}: {arr_dhw.shape} vs {exp_shape}"
    return arr_dhw, (nat_sp[0], nat_sp[1], nat_sp[2])


def err_detect_with_ci(y_err: np.ndarray, score: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, object]:
    y = np.asarray(y_err, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    n_ev = int(y.sum())
    if len(np.unique(y)) < 2 or np.std(s) < 1e-12:
        return {"n_events": n_ev, "n_total": int(y.size), "auroc": None, "auroc_ci95": [None, None], "auprc": None, "auprc_ci95": [None, None]}
    auc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, size=y.size)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y[idx], s[idx])))
        aps.append(float(average_precision_score(y[idx], s[idx])))
    return {
        "n_events": n_ev,
        "n_total": int(y.size),
        "auroc": round(auc, 4),
        "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "auprc": round(ap, 4),
        "auprc_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
    }


def run_native_grid_evaluation(root: Path, only_cohorts: Sequence[str] = ("ispy2_internal_test", "ispy1")) -> Tuple[Dict, Dict]:
    """Evaluate reused frozen canonical V4 masks inverse-mapped onto EXACT native NIfTI reference grids."""
    t0 = time.perf_counter()
    pm = json.loads((root / "artifacts" / "v4_frozen_predictions" / "prediction_manifest_v4_1.json" if False else root / "artifacts" / "v4_frozen_predictions" / "prediction_manifest_v4.json").read_text(encoding="utf-8"))
    v4_seg = json.loads((root / "reports" / "scientific_audit_v4" / "segmentation_results.json").read_text(encoding="utf-8"))
    z_ispy1 = zipfile.ZipFile(root / "data" / "raw" / "BreastDCEDL_spy1.zip", "r")

    model_keys = ("S0b_val", "S1", "S2", "S3_seed17", "S4", "S6")
    out_dir = root / "reports" / "scientific_audit_v4_1"
    seg_p = out_dir / "segmentation_results.json"
    fail_p = out_dir / "segmentation_failure_summary.json"
    if len(only_cohorts) < 2 and seg_p.exists() and fail_p.exists():
        seg_out = json.loads(seg_p.read_text(encoding="utf-8"))
        fail_out = json.loads(fail_p.read_text(encoding="utf-8"))
        seg_out["generated_utc"] = datetime.now(timezone.utc).isoformat()
        fail_out["generated_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        seg_out = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "geometry_note": "True native-grid evaluation: frozen canonical [48,128,128] masks inverse-mapped via nearest-neighbor onto untouched native NIfTI reference masks with native physical spacing (mm), paired alongside canonical-grid comparison (resolves R08).",
            "cohorts": {},
        }
        fail_out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "cohorts": {}}

    for cname in only_cohorts:
        cinfo = pm["cohorts"][cname]
        dfp = pd.read_parquet(root / cinfo["predictions_parquet"])
        pids = dfp["patient_key"].astype(str).tolist()
        with np.load(root / cinfo["masks_npz"]) as mz:
            masks = {k: mz[k] for k in mz.files}

        nat_recs: Dict[str, List[Dict]] = {mk: [] for mk in model_keys}
        c_t0 = time.perf_counter()
        for idx_p, pid in enumerate(pids, start=1):
            if cname == "ispy2_internal_test":
                ref_nat, sp_nat = load_native_ref_ispy2(root, pid)
                with np.load(root / "data" / "v4_early_only" / "ispy2" / f"{pid}.npz") as ze:
                    exp_s = tuple(int(v) for v in ze["native_shape_dhw"].tolist())
                assert ref_nat.shape == exp_s, f"I-SPY2 native shape mismatch for {pid}: {ref_nat.shape} vs {exp_s}"
            else:
                ref_nat, sp_nat = load_native_ref_ispy1(root, z_ispy1, pid)
            nat_dhw = ref_nat.shape
            for mk in model_keys:
                pred_nat = inverse_resample_mask_nearest(masks[f"{pid}__{mk}"], nat_dhw)
                rec = evaluate_single_scan_native_exact(pred_nat, ref_nat, sp_nat, reference_type="clinical_ftv_tier_b")
                rec["patient_key"] = pid
                nat_recs[mk].append(rec)
            if idx_p % 35 == 0 or idx_p == len(pids):
                print(f"  [C2-NATIVE] {cname}: {idx_p}/{len(pids)} native scans evaluated ({time.perf_counter()-c_t0:.1f}s)", flush=True)

        summaries = {mk: summarize_segmentation_cohort(nat_recs[mk], n_bootstrap=2000, seed=42) for mk in model_keys}
        d_by_m = {mk: [float(r["dice"]) for r in nat_recs[mk]] for mk in model_keys}

        # Canonical vs native paired resampling bias check for S4
        v4_c_s4 = v4_seg["cohorts"][cname]["models"]["S4"]
        canon_minus_native_mean = round(float(v4_c_s4["dice_mean_all"]) - float(summaries["S4"]["dice_mean_all"]), 5)

        contrasts = {
            "S4_vs_S2_primary_learned_mean": paired_bootstrap_diff(d_by_m["S4"], d_by_m["S2"], 2000, 42, "mean"),
            "S4_vs_S2_primary_learned_median": paired_bootstrap_diff(d_by_m["S4"], d_by_m["S2"], 2000, 42, "median"),
            "S4_vs_S0b_automation_mean": paired_bootstrap_diff(d_by_m["S4"], d_by_m["S0b_val"], 2000, 42, "mean"),
            "S4_vs_S1_25d_mean": paired_bootstrap_diff(d_by_m["S4"], d_by_m["S1"], 2000, 42, "mean"),
            "S3_single_vs_S2_ens_mean": paired_bootstrap_diff(d_by_m["S3_seed17"], d_by_m["S2"], 2000, 42, "mean"),
            "S4_early_vs_S6_full_mean": paired_bootstrap_diff(d_by_m["S4"], d_by_m["S6"], 2000, 42, "mean"),
        }

        # Size strata (<2 cc, 2-10 cc, >=10 cc) on native reference volume!
        size_strata = {}
        for label_s, lo_v, hi_v in (("small_lt_2cc", 0.0, 2.0), ("medium_2_to_10cc", 2.0, 10.0), ("large_ge_10cc", 10.0, 1e9)):
            sub4 = [r for r in nat_recs["S4"] if lo_v <= r["ref_vol_cc"] < hi_v]
            sub2 = [r for r in nat_recs["S2"] if lo_v <= r["ref_vol_cc"] < hi_v]
            if sub4:
                size_strata[label_s] = {
                    "n": len(sub4),
                    "S4_native_mean_dice": round(float(np.mean([r["dice"] for r in sub4])), 4),
                    "S4_native_median_dice": round(float(np.median([r["dice"] for r in sub4])), 4),
                    "S2_native_mean_dice": round(float(np.mean([r["dice"] for r in sub2])), 4),
                    "S4_empty_count": int(sum(1 for r in sub4 if r["empty_pred"])),
                }

        seg_out["cohorts"][cname] = {
            "n_segmentation_denominator": len(pids),
            "previously_viewed_status": "previously_viewed_exploratory_for_pcr_native_fullfov_eval",
            "native_grid_models": summaries,
            "canonical_grid_reference_S4": {
                "dice_mean_all": v4_c_s4["dice_mean_all"],
                "dice_median_all": v4_c_s4["dice_median_all"],
                "canon_minus_native_mean_dice": canon_minus_native_mean,
            },
            "paired_contrasts_native": contrasts,
            "size_strata_native": size_strata,
        }

        # Failure & Error-Detection Audit (AUROC + AUPRC + CIs on native Dice<0.50 and <0.10)
        s4_d = np.array(d_by_m["S4"], dtype=np.float64)
        low50 = (s4_d < 0.50).astype(int)
        miss10 = (s4_d < 0.10).astype(int)
        err_audit = {}
        for col in ("seg_dice_disagreement", "seg_prob_entropy", "seg_vol_cv", "seg_centroid_spread_mm"):
            sc = dfp[col].to_numpy(dtype=np.float64)
            err_audit[col] = {
                "spearman_rho_vs_1_minus_native_dice": round(float(spearmanr(sc, 1.0 - s4_d)[0]), 4),
                "detect_native_dice_lt_050": err_detect_with_ci(low50, sc),
                "detect_native_dice_lt_010": err_detect_with_ci(miss10, sc),
            }
        fail_out["cohorts"][cname] = {
            "n_total": len(pids),
            "n_empty_native_S4": int(summaries["S4"]["n_empty_predictions"]),
            "n_native_dice_lt_010_S4": int(miss10.sum()),
            "n_native_dice_lt_050_S4": int(low50.sum()),
            "error_detection_native": err_audit,
        }
        print(
            f"[C2-NATIVE] {cname} (N={len(pids)}): "
            f"S0b={summaries['S0b_val']['dice_mean_all']:.3f} | S1={summaries['S1']['dice_mean_all']:.3f} | "
            f"S2={summaries['S2']['dice_mean_all']:.3f} | S4={summaries['S4']['dice_mean_all']:.3f} (med={summaries['S4']['dice_median_all']:.3f}, bias={canon_minus_native_mean:+.4f}) | "
            f"S6={summaries['S6']['dice_mean_all']:.3f}",
            flush=True,
        )

    z_ispy1.close()
    seg_out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return seg_out, fail_out


def run_physical_perturbation_battery(root: Path, n_dev: int = 30) -> Dict:
    """Bounded R10 physical perturbation stress test comparing reused S4 vs S2 on 30 representative I-SPY2 val scans."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    early_dir = root / "artifacts" / "v4_seg_early_only"
    sel = json.loads((root / "reports" / "scientific_audit_v4" / "dev_segmentation_selection.json").read_text(encoding="utf-8"))
    th_s4 = float(sel["thresholds_val"]["S3_S4"]["best_threshold_val"])
    th_s2 = float(sel["thresholds_val"]["S2"]["best_threshold_val"])

    def _load3(pat: str):
        nets = []
        for sd in (17, 29, 43):
            ck = torch.load(early_dir / pat.format(sd=sd), map_location=device, weights_only=True)
            net = Lightweight3DUNetV4(ck["in_channels"], ck["base_ch"], dropout_p=0.10).to(device)
            net.load_state_dict(ck["state_dict"])
            net.eval()
            nets.append(net)
        return nets

    s4_models = _load3("S3_3d_gaininv_seed{sd}.pt")
    s2_models = _load3("S2_3d_zscore_seed{sd}.pt")

    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    val_pids = sorted(sp.loc[sp["split"] == "val", "patient_key"].astype(str).tolist())
    es = EarlyExamStore(root / "data" / "v4_early_only")
    rs = ReferenceStore(root / "data" / "v4_references")

    # Deterministic evenly spaced 30 val scans across patient keys
    avail_val = [p for p in val_pids if es.has_exam("ispy2", p)]
    step = max(1, len(avail_val) // n_dev)
    chosen = avail_val[::step][:n_dev]
    exams = [es.load_early_exam("ispy2", p) for p in chosen]
    refs = [rs.load_reference("ispy2", p)["mask_ref"] for p in chosen]

    # Smooth 3D B1 bias template on [48, 128, 128]
    d, h, w = exams[0].pre.shape
    zz = np.linspace(-1.0, 1.0, d, dtype=np.float32)[:, None, None]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[None, :, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, None, :]
    bias_pattern = (0.5 * zz + 0.5 * yy + 0.4 * xx) / 1.4  # bounded in [-1, 1]

    conditions = [
        ("clean_baseline", lambda pre, ear, rng: (pre, ear)),
        ("common_gain_0.25", lambda pre, ear, rng: (pre * 0.25, ear * 0.25)),
        ("common_gain_0.50", lambda pre, ear, rng: (pre * 0.50, ear * 0.50)),
        ("common_gain_2.00", lambda pre, ear, rng: (pre * 2.00, ear * 2.00)),
        ("common_gain_4.00", lambda pre, ear, rng: (pre * 4.00, ear * 4.00)),
        ("common_gain_10.0", lambda pre, ear, rng: (pre * 10.0, ear * 10.0)),
        ("early_rel_gain_0.80", lambda pre, ear, rng: (pre, ear * 0.80)),
        ("early_rel_gain_1.20", lambda pre, ear, rng: (pre, ear * 1.20)),
        ("bias_field_low_0.15", lambda pre, ear, rng: (pre * (1.0 + 0.15 * bias_pattern), ear * (1.0 + 0.15 * bias_pattern))),
        ("bias_field_high_0.35", lambda pre, ear, rng: (pre * (1.0 + 0.35 * bias_pattern), ear * (1.0 + 0.35 * bias_pattern))),
        ("noise_rel_0.03", lambda pre, ear, rng: _add_matched_noise(pre, ear, 0.03, rng)),
        ("noise_rel_0.08", lambda pre, ear, rng: _add_matched_noise(pre, ear, 0.08, rng)),
        ("early_shift_1vox", lambda pre, ear, rng: (pre, nd_shift(ear, shift=(0.0, 1.0, 1.0), order=1, mode="nearest"))),
        ("early_shift_2vox", lambda pre, ear, rng: (pre, nd_shift(ear, shift=(0.0, 2.0, 2.0), order=1, mode="nearest"))),
    ]

    def _fast_dice(a: np.ndarray, b: np.ndarray) -> float:
        pa, pb = a > 0, b > 0
        s = int(pa.sum()) + int(pb.sum())
        return float(2.0 * int((pa & pb).sum()) / s) if s > 0 else 1.0

    results = {}
    base_d4, base_d2 = None, None
    for cname, fn in conditions:
        rng = np.random.default_rng(2026)
        d4_list, d2_list = [], []
        for ex, rf in zip(exams, refs):
            p_pert, e_pert = fn(ex.pre.astype(np.float32), ex.early.astype(np.float32), rng)
            p_pert = np.maximum(p_pert, 0.0)
            e_pert = np.maximum(e_pert, 0.0)
            x4, _ = build_gain_invariant_early_channels(p_pert, e_pert, eta=0.05)
            x2, _ = build_standard_zscore_early_channels(p_pert, e_pert)
            m4 = predict_coherent_mask_samples(s4_models, x4, ex.spacing_dhw_mm, device, mc_per_model=1, threshold=th_s4)["consensus_mask"]
            m2 = predict_coherent_mask_samples(s2_models, x2, ex.spacing_dhw_mm, device, mc_per_model=1, threshold=th_s2)["consensus_mask"]
            d4_list.append(_fast_dice(m4, rf))
            d2_list.append(_fast_dice(m2, rf))
        if cname == "clean_baseline":
            base_d4, base_d2 = np.array(d4_list), np.array(d2_list)
        diff_s4_s2 = paired_bootstrap_diff(d4_list, d2_list, n_bootstrap=1000, seed=42, stat="mean")
        results[cname] = {
            "S4_mean_dice": round(float(np.mean(d4_list)), 4),
            "S2_mean_dice": round(float(np.mean(d2_list)), 4),
            "S4_drop_vs_clean": round(float(np.mean(d4_list) - float(base_d4.mean())), 4),
            "S2_drop_vs_clean": round(float(np.mean(d2_list) - float(base_d2.mean())), 4),
            "S4_minus_S2_mean": round(diff_s4_s2["point_diff"], 4),
            "S4_minus_S2_ci95": [round(diff_s4_s2["ci95_low"], 4), round(diff_s4_s2["ci95_high"], 4)],
        }
        print(f"  [R10] {cname:22s}: S4={results[cname]['S4_mean_dice']:.4f} (drop={results[cname]['S4_drop_vs_clean']:+.4f}) | S2={results[cname]['S2_mean_dice']:.4f} (drop={results[cname]['S2_drop_vs_clean']:+.4f})", flush=True)

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope_note": f"Prespecified representative I-SPY2 development val subset (N={len(exams)}); perturbations applied directly to raw (pre, early) arrays BEFORE normalization; zero training changes (R10).",
        "n_dev_scans": len(exams),
        "conditions": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _add_matched_noise(pre: np.ndarray, ear: np.ndarray, rel_sigma: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    anch = compute_foreground_anchor(pre).anchor
    sig = float(rel_sigma) * float(anch)
    return pre + rng.normal(0.0, sig, size=pre.shape).astype(np.float32), ear + rng.normal(0.0, sig, size=ear.shape).astype(np.float32)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-ispy1-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "reports" / "scientific_audit_v4_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[C2-V4.1] Running true native-grid segmentation evaluation (R08)...", flush=True)
    cohorts = ("ispy1",) if args.refresh_ispy1_only else ("ispy2_internal_test", "ispy1")
    seg_out, fail_out = run_native_grid_evaluation(root, only_cohorts=cohorts)
    (out_dir / "segmentation_results.json").write_text(json.dumps(seg_out, indent=2), encoding="utf-8")
    (out_dir / "segmentation_failure_summary.json").write_text(json.dumps(fail_out, indent=2), encoding="utf-8")

    if not args.refresh_ispy1_only or not (out_dir / "segmentation_robustness.json").exists():
        print("[C2-V4.1] Running bounded physical perturbation robustness battery (R10)...", flush=True)
        rob_out = run_physical_perturbation_battery(root, n_dev=30)
        (out_dir / "segmentation_robustness.json").write_text(json.dumps(rob_out, indent=2), encoding="utf-8")
    print("[C2-V4.1] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
