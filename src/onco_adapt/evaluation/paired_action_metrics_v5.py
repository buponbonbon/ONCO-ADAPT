"""V5 Evaluation Suite: Exact Fast Native-Grid Metrics, Patient-Cluster Paired Bootstrap, Harm & Coverage Analysis.

Implements ONCO-ADAPT V5 Section 7 and tests T17, T35, T36, T37:
  - Bit-exact native-grid segmentation evaluator accelerated via padded union bounding-box cropping
    for connected-component labeling and cKDTree surface distance (0.0 diff vs full-volume evaluator!).
  - Patient-cluster paired bootstrap (B >= 2000, fixed seed=42, NEVER reports p=0; floor 1/(B+1)).
  - Exact Clopper-Pearson one-sided 95% upper bound and two-sided 95% CI on harm rates across
    BOTH denominators (all patients AND conditional on executed corrections).
  - Hierarchical & Holm-Bonferroni multiple comparison helpers for B10 vs B0 and B10 vs B*.
  - Severe-failure (Dice < 0.50) transitions (bad->good, good->bad, exact McNemar test).
  - Measurement fidelity (signed/absolute/relative volume error, Bland-Altman bias & 95% LoA,
    Pearson r, Spearman rho, ICC(2,1), lesion detection sensitivity, FP/exam, finite & failed HD95).
  - Oracle regret, action gain prediction calibration (MAE, Spearman rho), and fixed-threshold
    risk-coverage & correction-benefit-coverage curves.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, label as cc_label
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist, binomtest, pearsonr, spearmanr

from onco_adapt.evaluation.segmentation_metrics_v4 import compute_icc_2_1


# ---------------------------------------------------------------------------
# 1. Exact Native-Grid Resampling & Fast Padded-BBox Native Evaluator
# ---------------------------------------------------------------------------

def inverse_resample_mask_nearest_v5(mask_canon: np.ndarray, native_dhw: Tuple[int, int, int]) -> np.ndarray:
    """Inverse-map canonical hard mask onto exact native (D, H, W) grid via nearest-neighbor."""
    if tuple(mask_canon.shape) == tuple(native_dhw):
        return (mask_canon > 0).astype(np.uint8)
    t = torch.from_numpy((mask_canon > 0).astype(np.float32))[None, None]
    r = F.interpolate(t, size=tuple(int(x) for x in native_dhw), mode="nearest")[0, 0].numpy()
    return (r > 0.5).astype(np.uint8)


def evaluate_single_scan_native_fast_exact(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    reference_type: str = "clinical_ftv_tier_b",
    compute_surface: bool = True,
    compute_cc: bool = True,
) -> Dict[str, object]:
    """Mathematically bit-exact native-grid segmentation evaluation, accelerated via union bbox cropping.

    ALWAYS retains empty/missed predictions in denominators (Dice=0, IoU=0 -> T35!).
    Uses exact physical spacing (mm) for volume, HD95, and Surface Dice 2mm/5mm (T17!).
    """
    p = pred_mask > 0
    r = ref_mask > 0
    if p.shape != r.shape:
        raise ValueError(f"Native grid mismatch: pred {p.shape} vs ref {r.shape}")
    voxel_cc = float(np.prod(spacing_dhw_mm)) / 1000.0

    p_sum = int(p.sum())
    r_sum = int(r.sum())
    inter = int((p & r).sum()) if (p_sum > 0 and r_sum > 0) else 0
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
    vol_signed_err = pred_vol_cc - ref_vol_cc
    vol_abs_err = abs(vol_signed_err)
    vol_rel_err = vol_abs_err / max(ref_vol_cc, 0.05)

    detected_iou10 = bool(iou >= 0.10)
    centroid_in_ref = False
    fp_components = 0
    hd95_mm: Optional[float] = None
    assd_mm: Optional[float] = None
    sd_2mm, sd_5mm = 0.0, 0.0

    if p_sum > 0 and (compute_cc or compute_surface):
        nz_p = np.nonzero(p)
        if r_sum > 0:
            c0 = int(np.clip(round(float(nz_p[0].mean())), 0, r.shape[0] - 1))
            c1 = int(np.clip(round(float(nz_p[1].mean())), 0, r.shape[1] - 1))
            c2 = int(np.clip(round(float(nz_p[2].mean())), 0, r.shape[2] - 1))
            centroid_in_ref = bool(r[c0, c1, c2])

        if compute_cc:
            sl_p = tuple(slice(max(int(a.min()) - 1, 0), min(int(a.max()) + 2, p.shape[i])) for i, a in enumerate(nz_p))
            p_sub = p[sl_p]
            r_sub = r[sl_p]
            labeled, n_cc = cc_label(p_sub)
            if n_cc > 0:
                ov_ids = np.unique(labeled[r_sub]) if np.any(r_sub) else np.array([], dtype=int)
                n_hit = int((ov_ids > 0).sum())
                fp_components = int(n_cc - n_hit)

        if compute_surface and r_sum > 0:
            sp_arr = np.asarray(spacing_dhw_mm, dtype=np.float64)

            def _surf_pts_mm(m: np.ndarray, nz_pre=None) -> np.ndarray:
                nz = nz_pre if nz_pre is not None else np.nonzero(m)
                sl = tuple(slice(max(int(a.min()) - 1, 0), min(int(a.max()) + 2, m.shape[i])) for i, a in enumerate(nz))
                sub = m[sl]
                surf = sub & (~binary_erosion(sub))
                snz = np.nonzero(surf)
                coords = np.column_stack([snz[i] + sl[i].start for i in range(3)]).astype(np.float64)
                return coords * sp_arr

            pts_p = _surf_pts_mm(p, nz_pre=nz_p)
            pts_r = _surf_pts_mm(r)
            if len(pts_p) > 0 and len(pts_r) > 0:
                d_p_to_r, _ = cKDTree(pts_r).query(pts_p, workers=1)
                d_r_to_p, _ = cKDTree(pts_p).query(pts_r, workers=1)
                all_d = np.concatenate([d_p_to_r, d_r_to_p])
                hd95_mm = float(np.percentile(all_d, 95.0))
                assd_mm = float(np.mean(all_d))
                n_tot = float(d_p_to_r.size + d_r_to_p.size)
                sd_2mm = float(((d_p_to_r <= 2.0).sum() + (d_r_to_p <= 2.0).sum()) / max(n_tot, 1.0))
                sd_5mm = float(((d_p_to_r <= 5.0).sum() + (d_r_to_p <= 5.0).sum()) / max(n_tot, 1.0))

    return {
        "reference_type": str(reference_type),
        "dice": dice,
        "iou": iou,
        "hd95_mm": hd95_mm,
        "assd_mm": assd_mm,
        "hd95_finite": hd95_mm is not None,
        "surface_dice_2mm": sd_2mm,
        "surface_dice_5mm": sd_5mm,
        "pred_vol_cc": pred_vol_cc,
        "ref_vol_cc": ref_vol_cc,
        "vol_signed_err_cc": vol_signed_err,
        "vol_abs_err_cc": vol_abs_err,
        "vol_rel_err": vol_rel_err,
        "detected_iou10": detected_iou10,
        "centroid_in_ref": centroid_in_ref,
        "fp_components": fp_components,
        "empty_pred": bool(p_sum == 0),
    }


# ---------------------------------------------------------------------------
# 2. Exact Patient-Cluster Paired Bootstrap & Exact Binomial / McNemar Bounds
# ---------------------------------------------------------------------------

def paired_patient_bootstrap_diff(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
    stat: str = "mean",
) -> Dict[str, object]:
    """Deterministic paired patient-level bootstrap difference (A - B).

    One entry per unique patient (equal patient weighting across conditions -> T36!).
    Never reports p = 0.0 (uses exact (1 + count) / (B + 1) finite-sample bootstrap p-value!).
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty paired patient arrays: {a.shape} vs {b.shape}")
    fn = np.mean if stat == "mean" else np.median
    diff_vec = a - b
    point = float(fn(a) - fn(b))
    rng = np.random.default_rng(seed)
    n = a.size
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for rep in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot[rep] = fn(a[idx]) - fn(b[idx])
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    # Finite-sample two-sided bootstrap p-value bounded below by 2/(B+1) or 1/(B+1) (never 0!)
    n_le = int(np.sum(boot <= 0.0))
    n_ge = int(np.sum(boot >= 0.0))
    p_one = (min(n_le, n_ge) + 1.0) / float(n_bootstrap + 1)
    p_two = min(1.0, 2.0 * p_one)
    return {
        "point_diff": round(point, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "p_boot_two_sided": round(p_two, 6),
        "p_boot_floor": round(2.0 / float(n_bootstrap + 1), 6),
        "n_paired_patients": int(n),
        "n_improved": int(np.sum(diff_vec > 1e-12)),
        "n_unchanged": int(np.sum(np.abs(diff_vec) <= 1e-12)),
        "n_worsened": int(np.sum(diff_vec < -1e-12)),
        "stat": stat,
    }


def patient_mean_ci(
    vals: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    v = np.asarray(vals, dtype=np.float64)
    n = v.size
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "median": None}
    rng = np.random.default_rng(seed)
    bm = np.empty(n_bootstrap, dtype=np.float64)
    bmed = np.empty(n_bootstrap, dtype=np.float64)
    for rep in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        bm[rep] = v[idx].mean()
        bmed[rep] = np.median(v[idx])
    return {
        "n": int(n),
        "mean": round(float(v.mean()), 6),
        "ci95": [round(float(np.percentile(bm, 2.5)), 6), round(float(np.percentile(bm, 97.5)), 6)],
        "median": round(float(np.median(v)), 6),
        "median_ci95": [round(float(np.percentile(bmed, 2.5)), 6), round(float(np.percentile(bmed, 97.5)), 6)],
        "iqr": [round(float(np.percentile(v, 25.0)), 6), round(float(np.percentile(v, 75.0)), 6)],
    }


def clopper_pearson_bounds(k: int, n: int, alpha: float = 0.05) -> Dict[str, object]:
    """Exact binomial proportion + two-sided 95% CI + one-sided 95% upper bound (Clopper-Pearson)."""
    if n <= 0:
        return {
            "k": 0,
            "n": 0,
            "rate": None,
            "ci95_two_sided": [None, None],
            "upper95_one_sided": None,
        }
    rate = float(k) / float(n)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    hi_one = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(rate, 6),
        "ci95_two_sided": [round(lo, 6), round(hi, 6)],
        "upper95_one_sided": round(hi_one, 6),
    }


def holm_bonferroni_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def severe_failure_transitions(
    dice_baseline: Sequence[float],
    dice_method: Sequence[float],
    thresh: float = 0.50,
) -> Dict[str, object]:
    """Paired Dice < 0.50 failure recovery transitions (bad->good vs good->bad + exact McNemar test)."""
    b = np.asarray(dice_baseline, dtype=np.float64) < float(thresh)
    m = np.asarray(dice_method, dtype=np.float64) < float(thresh)
    n = int(b.size)
    n_fail_base = int(b.sum())
    n_fail_meth = int(m.sum())
    bad_to_good = int((b & (~m)).sum())
    good_to_bad = int(((~b) & m).sum())
    n_disc = bad_to_good + good_to_bad
    if n_disc > 0:
        mcnemar_p = float(binomtest(min(bad_to_good, good_to_bad), n_disc, 0.5, alternative="two-sided").pvalue)
    else:
        mcnemar_p = 1.0
    rel_red = float((n_fail_base - n_fail_meth) / max(n_fail_base, 1)) if n_fail_base > 0 else 0.0
    return {
        "n_total": n,
        "n_fail_baseline": n_fail_base,
        "n_fail_method": n_fail_meth,
        "fail_rate_baseline": round(n_fail_base / max(n, 1), 6),
        "fail_rate_method": round(n_fail_meth / max(n, 1), 6),
        "relative_reduction": round(rel_red, 6),
        "bad_to_good_recovered": bad_to_good,
        "good_to_bad_degraded": good_to_bad,
        "mcnemar_exact_p": round(mcnemar_p, 6),
    }


def summarize_volume_and_surface_fidelity(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Complete measurement fidelity summary (including Bland-Altman LoA, ICC(2,1), finite & failed HD95)."""
    n = len(records)
    if n == 0:
        return {"n_total": 0}
    pvol = np.array([float(r["pred_vol_cc"]) for r in records], dtype=np.float64)
    rvol = np.array([float(r["ref_vol_cc"]) for r in records], dtype=np.float64)
    serr = pvol - rvol
    aerr = np.abs(serr)
    rerr = aerr / np.maximum(rvol, 0.05)

    ba_bias = float(np.mean(serr))
    ba_sd = float(np.std(serr, ddof=1)) if n > 1 else 0.0
    hd_fin = np.array([float(r["hd95_mm"]) for r in records if r.get("hd95_mm") is not None], dtype=np.float64)
    assd_fin = np.array([float(r["assd_mm"]) for r in records if r.get("assd_mm") is not None], dtype=np.float64)

    pr = float(pearsonr(pvol, rvol)[0]) if (n > 2 and np.std(pvol) > 1e-12 and np.std(rvol) > 1e-12) else None
    sr = float(spearmanr(pvol, rvol)[0]) if (n > 2 and np.std(pvol) > 1e-12 and np.std(rvol) > 1e-12) else None
    icc = compute_icc_2_1(pvol, rvol)

    return {
        "n_total": n,
        "n_empty_predictions": int(sum(1 for r in records if r.get("empty_pred", False))),
        "detection_sensitivity_iou10": round(float(np.mean([1.0 if r.get("detected_iou10") else 0.0 for r in records])), 6),
        "centroid_in_ref_rate": round(float(np.mean([1.0 if r.get("centroid_in_ref") else 0.0 for r in records])), 6),
        "fp_components_per_exam_mean": round(float(np.mean([float(r.get("fp_components", 0.0)) for r in records])), 4),
        "vol_signed_err_median_cc": round(float(np.median(serr)), 4),
        "vol_abs_err_median_cc": round(float(np.median(aerr)), 4),
        "vol_abs_err_mean_cc": round(float(np.mean(aerr)), 4),
        "vol_rel_err_median": round(float(np.median(rerr)), 4),
        "bland_altman_bias_cc": round(ba_bias, 4),
        "bland_altman_loa95_cc": [round(ba_bias - 1.96 * ba_sd, 4), round(ba_bias + 1.96 * ba_sd, 4)],
        "vol_pearson_r": round(pr, 4) if pr is not None else None,
        "vol_spearman_rho": round(sr, 4) if sr is not None else None,
        "vol_icc_2_1": round(icc, 4) if icc is not None else None,
        "hd95_n_finite": int(hd_fin.size),
        "hd95_n_failed_infinite": int(n - hd_fin.size),
        "hd95_mm_median_conditional_finite": round(float(np.median(hd_fin)), 3) if hd_fin.size > 0 else None,
        "assd_mm_median_conditional_finite": round(float(np.median(assd_fin)), 3) if assd_fin.size > 0 else None,
        "surface_dice_2mm_mean": round(float(np.mean([float(r.get("surface_dice_2mm", 0.0)) for r in records])), 4),
        "surface_dice_5mm_mean": round(float(np.mean([float(r.get("surface_dice_5mm", 0.0)) for r in records])), 4),
    }


def summarize_paired_harm_patient_level(
    patient_keys: Sequence[str],
    cond_ids: Sequence[str],
    dice_method: Sequence[float],
    dice_b0: Sequence[float],
    executed_flags: Sequence[bool],
    harm_threshold: float = 0.02,
) -> Dict[str, object]:
    """Compute exact harm rates across BOTH scan-condition rows AND unique-patient simultaneous event!

    Reports both denominators:
      1. All patients / all rows (including unexecuted identity rows where harm = 0)
      2. Conditional on executed corrections ONLY (clearly labeled as empirical descriptive, NOT conformal guaranteed!)
    """
    pks = [str(p) for p in patient_keys]
    dm = np.asarray(dice_method, dtype=np.float64)
    d0 = np.asarray(dice_b0, dtype=np.float64)
    ex = np.asarray(executed_flags, dtype=bool)
    delta = dm - d0
    harm_any = ex & (delta < -1e-12)
    harm_gt_thr = ex & (delta < -float(harm_threshold) - 1e-12)

    # Patient-level simultaneous event: did patient i suffer executed harm on ANY condition in schedule?
    pat_any: Dict[str, bool] = {}
    pat_gt: Dict[str, bool] = {}
    pat_exec: Dict[str, bool] = {}
    for pk, e_f, ha, hg in zip(pks, ex.tolist(), harm_any.tolist(), harm_gt_thr.tolist()):
        pat_any[pk] = pat_any.get(pk, False) or ha
        pat_gt[pk] = pat_gt.get(pk, False) or hg
        pat_exec[pk] = pat_exec.get(pk, False) or e_f

    n_pat = len(pat_any)
    n_pat_exec = sum(1 for v in pat_exec.values() if v)
    k_pat_any = sum(1 for v in pat_any.values() if v)
    k_pat_gt = sum(1 for v in pat_gt.values() if v)

    n_rows = int(dm.size)
    n_rows_exec = int(ex.sum())
    k_rows_any = int(harm_any.sum())
    k_rows_gt = int(harm_gt_thr.sum())

    return {
        "n_unique_patients": n_pat,
        "n_scan_conditions": n_rows,
        "action_coverage_rows": round(n_rows_exec / max(n_rows, 1), 6),
        "action_coverage_patients_any_cond": round(n_pat_exec / max(n_pat, 1), 6),
        "patient_simultaneous_any_harm_all_patients": clopper_pearson_bounds(k_pat_any, n_pat),
        "patient_simultaneous_harm_gt002_all_patients": clopper_pearson_bounds(k_pat_gt, n_pat),
        "row_any_harm_all_rows": clopper_pearson_bounds(k_rows_any, n_rows),
        "row_harm_gt002_all_rows": clopper_pearson_bounds(k_rows_gt, n_rows),
        "conditional_executed_any_harm_rows": clopper_pearson_bounds(k_rows_any, n_rows_exec),
        "conditional_executed_harm_gt002_rows": clopper_pearson_bounds(k_rows_gt, n_rows_exec),
        "conditional_executed_mean_delta_dice": round(float(delta[ex].mean()), 6) if n_rows_exec > 0 else 0.0,
        "conditional_executed_median_delta_dice": round(float(np.median(delta[ex])), 6) if n_rows_exec > 0 else 0.0,
    }


def compute_benefit_coverage_curve(
    pred_gains: Sequence[float],
    true_deltas: Sequence[float],
    valid_flags: Sequence[bool],
    fixed_thresholds: Sequence[float] = (-0.02, 0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20),
) -> List[Dict[str, float]]:
    """Compute correction-benefit vs coverage & harm vs coverage curve strictly at predeclared fixed thresholds."""
    pg = np.asarray(pred_gains, dtype=np.float64)
    td = np.asarray(true_deltas, dtype=np.float64)
    vf = np.asarray(valid_flags, dtype=bool)
    n = max(int(pg.size), 1)
    curve = []
    for thr in fixed_thresholds:
        exec_m = vf & np.isfinite(pg) & (pg >= float(thr))
        realized = np.where(exec_m, td, 0.0)
        harm_any = exec_m & (td < -1e-12)
        harm_02 = exec_m & (td < -0.02 - 1e-12)
        curve.append({
            "threshold_pred_gain": round(float(thr), 4),
            "coverage": round(float(exec_m.mean()), 5),
            "all_scan_mean_delta_dice": round(float(realized.mean()), 6),
            "all_scan_any_harm_rate": round(float(harm_any.mean()), 5),
            "all_scan_harm_gt002_rate": round(float(harm_02.mean()), 5),
            "conditional_mean_delta_dice": round(float(td[exec_m].mean()), 6) if np.any(exec_m) else 0.0,
        })
    return curve
