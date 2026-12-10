"""Gate G3/G7 All-Patient Segmentation & Measurement Fidelity Evaluation Suite (V4).

Implements V4 Sections 5.4, 9.3, and tests V4-T12, V4-T13, V4-T14, V4-T33:
- ALWAYS includes detection failures / empty predictions in primary denominators (Dice=0, IoU=0)!
- Never silently drops failed scans from HD95: reports failure count + finite-only conditional HD95 separately!
- Reports detection sensitivity (IoU >= 0.10 AND centroid-in-mask), false-positive components/scan,
  Surface Dice at 2 mm and 5 mm, volume MAE, relative volume error, Pearson r, Spearman rho, and ICC(2,1).
- Provides deterministic paired patient-level bootstrap (2,000 replicates) for metric differences!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label as cc_label
from scipy.stats import pearsonr, spearmanr


def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    m = mask > 0
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    return m & (~binary_erosion(m))


def compute_surface_distances_mm(
    pred: np.ndarray,
    ref: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
) -> Tuple[Optional[float], float, float]:
    """Compute (HD95_mm, SurfaceDice_2mm, SurfaceDice_5mm). Returns (None, 0.0, 0.0) if either empty."""
    p = pred > 0
    r = ref > 0
    if not p.any() or not r.any():
        return None, 0.0, 0.0

    sp = _surface_voxels(p)
    sr = _surface_voxels(r)
    dt_r = distance_transform_edt(~sr, sampling=spacing_dhw_mm)
    dt_p = distance_transform_edt(~sp, sampling=spacing_dhw_mm)
    d_p_to_r = dt_r[sp]
    d_r_to_p = dt_p[sr]
    all_d = np.concatenate([d_p_to_r, d_r_to_p])
    hd95 = float(np.percentile(all_d, 95.0))

    n_tot = float(d_p_to_r.size + d_r_to_p.size)
    sd2 = float(((d_p_to_r <= 2.0).sum() + (d_r_to_p <= 2.0).sum()) / max(n_tot, 1.0))
    sd5 = float(((d_p_to_r <= 5.0).sum() + (d_r_to_p <= 5.0).sum()) / max(n_tot, 1.0))
    return hd95, sd2, sd5


def evaluate_single_scan_segmentation(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    reference_type: str = "clinical_ftv_tier_b",
) -> Dict[str, object]:
    """Evaluate a single patient prediction against reference mask on exact aligned grid."""
    p = (pred_mask > 0)
    r = (ref_mask > 0)
    voxel_cc = float(np.prod(spacing_dhw_mm)) / 1000.0

    p_sum = int(p.sum())
    r_sum = int(r.sum())
    inter = int((p & r).sum())
    union = int((p | r).sum())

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

    # Detection sensitivity: IoU >= 0.10 and centroid-in-reference
    detected_iou10 = bool(iou >= 0.10)
    centroid_in_ref = False
    if p_sum > 0 and r_sum > 0:
        c_idx = np.round(np.argwhere(p).mean(axis=0)).astype(int)
        c_idx = np.clip(c_idx, [0, 0, 0], np.array(r.shape) - 1)
        centroid_in_ref = bool(r[c_idx[0], c_idx[1], c_idx[2]])

    # False-positive disconnected components (predicted 3D components with 0 overlap with ref)
    fp_components = 0
    if p_sum > 0:
        labeled, n_cc = cc_label(p)
        for cid in range(1, n_cc + 1):
            if not ((labeled == cid) & r).any():
                fp_components += 1

    hd95_mm, sd_2mm, sd_5mm = compute_surface_distances_mm(p, r, spacing_dhw_mm)
    empty_pred = bool(p_sum == 0)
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
        "empty_pred": empty_pred,
    }


def compute_icc_2_1(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Two-way random-effects absolute-agreement single-measure ICC(2,1) for volume fidelity."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    mat = np.stack([x, y], axis=1)  # [n, k=2]
    k = 2.0
    mean_row = mat.mean(axis=1, keepdims=True)
    mean_col = mat.mean(axis=0, keepdims=True)
    grand = mat.mean()
    ms_r = k * np.sum((mean_row - grand) ** 2) / (n - 1.0)
    ms_c = n * np.sum((mean_col - grand) ** 2) / (k - 1.0)
    ss_e = np.sum((mat - mean_row - mean_col + grand) ** 2)
    ms_e = ss_e / ((n - 1.0) * (k - 1.0))
    denom = ms_r + (k - 1.0) * ms_e + k * (ms_c - ms_e) / n
    if abs(denom) < 1e-12:
        return None
    return float((ms_r - ms_e) / denom)


def summarize_segmentation_cohort(
    per_scan_records: Sequence[Dict[str, object]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Aggregate all-patient segmentation metrics (NEVER dropping failures from primary Dice/detection!)."""
    n = len(per_scan_records)
    if n == 0:
        return {"n_total": 0}
    ref_types = sorted({str(r.get("reference_type", "unknown")) for r in per_scan_records})
    if len(ref_types) > 1:
        raise ValueError(f"Mixed reference target types in single metric summary forbidden (V4-T12): {ref_types}")

    dices = np.array([float(r["dice"]) for r in per_scan_records], dtype=np.float64)
    ious = np.array([float(r["iou"]) for r in per_scan_records], dtype=np.float64)
    sd2 = np.array([float(r["surface_dice_2mm"]) for r in per_scan_records], dtype=np.float64)
    sd5 = np.array([float(r["surface_dice_5mm"]) for r in per_scan_records], dtype=np.float64)
    det = np.array([1.0 if r["detected_iou10"] else 0.0 for r in per_scan_records], dtype=np.float64)
    cen = np.array([1.0 if r["centroid_in_ref"] else 0.0 for r in per_scan_records], dtype=np.float64)
    emp = np.array([1.0 if r["empty_pred"] else 0.0 for r in per_scan_records], dtype=np.float64)
    fp_cc = np.array([float(r["fp_components"]) for r in per_scan_records], dtype=np.float64)
    pvol = np.array([float(r["pred_vol_cc"]) for r in per_scan_records], dtype=np.float64)
    rvol = np.array([float(r["ref_vol_cc"]) for r in per_scan_records], dtype=np.float64)
    hd_fin = np.array([float(r["hd95_mm"]) for r in per_scan_records if r["hd95_mm"] is not None], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_mean_dice = np.empty(n_bootstrap, dtype=np.float64)
    boot_med_dice = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_mean_dice[b] = dices[idx].mean()
        boot_med_dice[b] = np.median(dices[idx])

    pr = float(pearsonr(pvol, rvol)[0]) if (np.std(pvol) > 1e-12 and np.std(rvol) > 1e-12) else None
    sr = float(spearmanr(pvol, rvol)[0]) if (np.std(pvol) > 1e-12 and np.std(rvol) > 1e-12) else None
    icc = compute_icc_2_1(pvol, rvol)

    return {
        "n_total": n,
        "reference_type": ref_types[0],
        "n_empty_predictions": int(emp.sum()),
        "empty_prediction_rate": float(emp.mean()),
        "n_detected_iou10": int(det.sum()),
        "detection_sensitivity_iou10": float(det.mean()),
        "centroid_in_ref_rate": float(cen.mean()),
        "dice_mean_all": float(dices.mean()),
        "dice_mean_ci95": [float(np.percentile(boot_mean_dice, 2.5)), float(np.percentile(boot_mean_dice, 97.5))],
        "dice_median_all": float(np.median(dices)),
        "dice_median_ci95": [float(np.percentile(boot_med_dice, 2.5)), float(np.percentile(boot_med_dice, 97.5))],
        "dice_iqr_all": [float(np.percentile(dices, 25.0)), float(np.percentile(dices, 75.0))],
        "iou_mean_all": float(ious.mean()),
        "surface_dice_2mm_mean": float(sd2.mean()),
        "surface_dice_5mm_mean": float(sd5.mean()),
        "fp_components_per_scan_mean": float(fp_cc.mean()),
        "hd95_n_finite": int(hd_fin.size),
        "hd95_n_failed_infinite": int(n - hd_fin.size),
        "hd95_mm_median_conditional_finite": float(np.median(hd_fin)) if hd_fin.size > 0 else None,
        "hd95_mm_mean_conditional_finite": float(hd_fin.mean()) if hd_fin.size > 0 else None,
        "vol_mae_cc": float(np.mean(np.abs(pvol - rvol))),
        "vol_rel_err_median": float(np.median(np.abs(pvol - rvol) / np.maximum(rvol, 0.05))),
        "vol_pearson_r": pr,
        "vol_spearman_rho": sr,
        "vol_icc_2_1": icc,
    }


def paired_bootstrap_diff(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
    stat: str = "mean",
) -> Dict[str, float]:
    """Deterministic patient-level paired bootstrap difference (A - B)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {a.shape} vs {b.shape}")
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(a) - fn(b))
    rng = np.random.default_rng(seed)
    n = a.size
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for rep in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[rep] = fn(a[idx]) - fn(b[idx])
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value proxy
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "point_diff": point,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_boot_two_sided": min(1.0, p_two),
        "n_paired": int(n),
    }
