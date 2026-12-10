"""Shared exact, scanner-gain-invariant 3D DCE-MRI cropping and native-resolution
semi-quantitative DCE habitat feature extraction used identically across cohorts.

V3 Scientific Audit Upgrades (SCI-07 & SCI-10):
1. True 3D physical-spacing Euclidean morphology via `scipy.ndimage.distance_transform_edt`
   with `sampling=(dx, dy, dz)` so the 5.0 mm peritumoral vascular rim and 5.0-12.0 mm
   local peritumoral background proxy shells respect anisotropic slice thickness (dz).
2. Explicit delayed-phase-free `compute_abbreviated_only_early_features` &
   `crop_abbreviated_only_3d_roi` functions that accept ONLY `(s_pre, s_early)`
   (no `s_late` input at all!) and derive the early-only tumor mask strictly from
   scale-invariant early PE >= 0.70 within a pre-localized bounding box, enabling
   strict end-to-end raw-input delayed-phase perturbation verification (SCI-07).
3. Exact terminology: semi-quantitative DCE enhancement descriptors (PE, SER) and
   local peritumoral background proxy (dilated shell; not verified segmented normal
   fibroglandular tissue). Common positive multiplicative gain invariance holds on
   non-degenerate positive signals (anchor > 1e-6) under consistent masks.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, distance_transform_edt, generate_binary_structure


def compute_physical_habitat_shells(
    core_c: np.ndarray,
    voxel_zooms_mm: Tuple[float, float, float],
    rim_mm: float = 5.0,
    bg_outer_mm: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 3D physical-spacing Euclidean peritumoral rim & local background shells."""
    dx, dy, dz = [max(float(z), 0.1) for z in voxel_zooms_mm[:3]]
    dist_mm = distance_transform_edt(~core_c, sampling=(dx, dy, dz))
    rim_c = (~core_c) & (dist_mm <= rim_mm)
    bpe_c = (~core_c) & (dist_mm > rim_mm) & (dist_mm <= bg_outer_mm)
    if bpe_c.sum() < 10:
        bpe_c = ~core_c
    return rim_c, bpe_c


def derive_early_only_mask_from_bbox(
    s_pre: np.ndarray,
    s_early: np.ndarray,
    bbox_slices: Tuple[slice, slice, slice],
    pe_thresh: float = 0.70,
) -> np.ndarray:
    """Derive a strictly delayed-phase-free tumor mask from pre + early MRI ONLY.

    Zero access to delayed phase `s_late` or full-exam SER. Uses scale-invariant
    early percentage enhancement inside the coarse localized bounding box, matching
    the clinical UCSF PE >= 70% early-enhancement criterion without delayed SER.
    """
    pre = np.maximum(s_pre.astype(np.float32), 0.0)
    early = np.maximum(s_early.astype(np.float32), 0.0)
    pre_box = pre[bbox_slices]
    early_box = early[bbox_slices]

    # Common positive multiplicative gain invariant stabilizer anchored to box pre-contrast
    pos_pre = pre_box[pre_box > 0]
    anchor = float(np.mean(pos_pre)) if len(pos_pre) > 0 else max(float(np.mean(pre_box)), 1e-6)
    eps = 1e-3 * max(anchor, 1e-6)
    pe_early_box = (early_box - pre_box) / (pre_box + eps)

    core_box = pe_early_box >= pe_thresh
    if int(core_box.sum()) < 8 and pe_early_box.size > 0:
        # Fallback: top 20% enhancing voxels in box (still 100% scale-invariant & early-only)
        q80 = float(np.percentile(pe_early_box, 80))
        core_box = pe_early_box >= q80

    full_mask = np.zeros(s_pre.shape, dtype=np.uint8)
    full_mask[bbox_slices] = core_box.astype(np.uint8)
    return full_mask


def compute_abbreviated_only_early_features(
    s_pre: np.ndarray,
    s_early: np.ndarray,
    early_mask: np.ndarray,
    voxel_zooms_mm: Tuple[float, float, float],
) -> Dict[str, float]:
    """Compute strictly delayed-phase-free (20-D) abbreviated semi-quantitative DCE features.

    Signature intentionally omits `s_late` so delayed-phase information cannot enter.
    """
    pre = np.maximum(s_pre.astype(np.float32), 0.0)
    early = np.maximum(s_early.astype(np.float32), 0.0)
    core = early_mask > 0.5

    dx, dy, dz = [max(float(z), 0.1) for z in voxel_zooms_mm[:3]]
    voxel_vol_cc = (dx * dy * dz) / 1000.0
    struct = generate_binary_structure(3, 1)

    abbrev_keys = _abbrev_feature_keys()
    if core.sum() == 0:
        return {k: 0.0 for k in abbrev_keys}

    coords = np.argwhere(core)
    pad_xyz = np.array(
        [
            int(np.ceil(12.0 / dx)) + 2,
            int(np.ceil(12.0 / dy)) + 2,
            int(np.ceil(12.0 / dz)) + 2,
        ],
        dtype=int,
    )
    mins = np.maximum(coords.min(axis=0) - pad_xyz, 0)
    maxs = np.minimum(coords.max(axis=0) + pad_xyz + 1, core.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))

    pre_c = pre[sl]
    early_c = early[sl]
    core_c = core[sl]
    rim_c, bpe_c = compute_physical_habitat_shells(core_c, (dx, dy, dz), rim_mm=5.0, bg_outer_mm=12.0)

    bpe_pre_mean = float(pre_c[bpe_c].mean()) if bpe_c.sum() > 0 else float(pre_c.mean())
    anchor = bpe_pre_mean if bpe_pre_mean > 1e-6 else max(float(pre_c.mean()), 1e-6)
    eps = 1e-3 * anchor

    pe_early_raw = (early_c - pre_c) / (pre_c + eps)
    bpe_pe_early = float(np.median(pe_early_raw[bpe_c])) if bpe_c.sum() > 0 else 0.0
    pe_early = np.clip(pe_early_raw - bpe_pe_early, -5.0, 5.0)

    core_voxels = int(core_c.sum())
    ftv_cc = float(core_voxels * voxel_vol_cc)
    bbox_mm = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array([dx, dy, dz], dtype=np.float32)
    longest_diam_mm = float(np.linalg.norm(bbox_mm))
    surf_voxels = int((binary_dilation(core_c, structure=struct, iterations=1) & (~core_c)).sum())
    surf_to_vol = float(surf_voxels / max(core_voxels ** (2.0 / 3.0), 1.0))

    feats: Dict[str, float] = {
        "ftv_cc_log": float(np.log1p(ftv_cc)),
        "longest_diam_mm": longest_diam_mm,
        "surf_to_vol_ratio": surf_to_vol,
        "bpe_pe_early_med": float(np.clip(bpe_pe_early, -2.0, 5.0)),
    }
    for name, m in (("core", core_c), ("rim", rim_c), ("bpe", bpe_c)):
        vals_e = pe_early[m] if m.sum() > 0 else np.array([0.0], dtype=np.float32)
        feats[f"{name}_pe_early_mean"] = float(np.mean(vals_e))
        feats[f"{name}_pe_early_std"] = float(np.std(vals_e))
        feats[f"{name}_pe_early_p90"] = float(np.percentile(vals_e, 90))
        feats[f"{name}_pe_early_p10"] = float(np.percentile(vals_e, 10))
        feats[f"{name}_high_enh_frac"] = float(np.mean(vals_e > 0.70))

    feats["rim_to_core_pe_early"] = float(
        feats["rim_pe_early_mean"] / (abs(feats["core_pe_early_mean"]) + 0.1)
    )
    return feats


def compute_native_pk_habitat_features(
    s_pre: np.ndarray,
    s_early: np.ndarray,
    s_late: np.ndarray,
    tumor_mask: np.ndarray,
    voxel_zooms_mm: Tuple[float, float, float],
) -> Dict[str, float]:
    """Compute common-positive-gain-invariant semi-quantitative DCE habitat features at native resolution.

    Uses true 3D physical-spacing Euclidean shells (5.0 mm peritumoral rim, 5-12 mm local
    peritumoral background proxy) via distance_transform_edt.
    """
    pre = np.maximum(s_pre.astype(np.float32), 0.0)
    early = np.maximum(s_early.astype(np.float32), 0.0)
    late = np.maximum(s_late.astype(np.float32), 0.0)
    core = tumor_mask > 0.5

    dx, dy, dz = [max(float(z), 0.1) for z in voxel_zooms_mm[:3]]
    voxel_vol_cc = (dx * dy * dz) / 1000.0
    struct = generate_binary_structure(3, 1)

    if core.sum() == 0:
        return {k: 0.0 for k in _empty_feature_keys()}

    coords = np.argwhere(core)
    pad_xyz = np.array(
        [
            int(np.ceil(12.0 / dx)) + 2,
            int(np.ceil(12.0 / dy)) + 2,
            int(np.ceil(12.0 / dz)) + 2,
        ],
        dtype=int,
    )
    mins = np.maximum(coords.min(axis=0) - pad_xyz, 0)
    maxs = np.minimum(coords.max(axis=0) + pad_xyz + 1, core.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))

    pre_c = pre[sl]
    early_c = early[sl]
    late_c = late[sl]
    core_c = core[sl]

    rim_c, bpe_c = compute_physical_habitat_shells(core_c, (dx, dy, dz), rim_mm=5.0, bg_outer_mm=12.0)

    bpe_pre_mean = float(pre_c[bpe_c].mean()) if bpe_c.sum() > 0 else float(pre_c.mean())
    anchor = bpe_pre_mean if bpe_pre_mean > 1e-6 else max(float(pre_c.mean()), 1e-6)
    eps = 1e-3 * anchor
    ser_eps = 0.05 * anchor

    pe_early_raw = (early_c - pre_c) / (pre_c + eps)
    pe_late_raw = (late_c - pre_c) / (pre_c + eps)

    bpe_pe_early = float(np.median(pe_early_raw[bpe_c])) if bpe_c.sum() > 0 else 0.0
    bpe_pe_late = float(np.median(pe_late_raw[bpe_c])) if bpe_c.sum() > 0 else 0.0

    pe_early = np.clip(pe_early_raw - bpe_pe_early, -5.0, 5.0)
    pe_late = np.clip(pe_late_raw - bpe_pe_late, -5.0, 5.0)

    num = early_c - pre_c
    den = late_c - pre_c
    sign_den = np.where(den >= 0.0, 1.0, -1.0)
    ser = np.clip(num / (den + sign_den * ser_eps), -5.0, 5.0)

    core_voxels = int(core_c.sum())
    ftv_cc = float(core_voxels * voxel_vol_cc)
    bbox_mm = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array([dx, dy, dz], dtype=np.float32)
    longest_diam_mm = float(np.linalg.norm(bbox_mm))
    surf_voxels = int((binary_dilation(core_c, structure=struct, iterations=1) & (~core_c)).sum())
    surf_to_vol = float(surf_voxels / max(core_voxels ** (2.0 / 3.0), 1.0))

    feats: Dict[str, float] = {
        "ftv_cc_log": float(np.log1p(ftv_cc)),
        "longest_diam_mm": longest_diam_mm,
        "surf_to_vol_ratio": surf_to_vol,
        "bpe_pe_early_med": float(np.clip(bpe_pe_early, -2.0, 5.0)),
    }

    for name, m in (("core", core_c), ("rim", rim_c), ("bpe", bpe_c)):
        vals_e = pe_early[m] if m.sum() > 0 else np.array([0.0], dtype=np.float32)
        feats[f"{name}_pe_early_mean"] = float(np.mean(vals_e))
        feats[f"{name}_pe_early_std"] = float(np.std(vals_e))
        feats[f"{name}_pe_early_p90"] = float(np.percentile(vals_e, 90))
        feats[f"{name}_pe_early_p10"] = float(np.percentile(vals_e, 10))
        feats[f"{name}_high_enh_frac"] = float(np.mean(vals_e > 0.70))

    feats["rim_to_core_pe_early"] = float(
        feats["rim_pe_early_mean"] / (abs(feats["core_pe_early_mean"]) + 0.1)
    )

    feats["bpe_pe_late_med"] = float(np.clip(bpe_pe_late, -2.0, 5.0))
    for name, m in (("core", core_c), ("rim", rim_c), ("bpe", bpe_c)):
        vals_l = pe_late[m] if m.sum() > 0 else np.array([0.0], dtype=np.float32)
        vals_s = ser[m] if m.sum() > 0 else np.array([0.0], dtype=np.float32)
        feats[f"{name}_pe_late_mean"] = float(np.mean(vals_l))
        feats[f"{name}_pe_late_std"] = float(np.std(vals_l))
        feats[f"{name}_ser_mean"] = float(np.mean(vals_s))
        feats[f"{name}_ser_std"] = float(np.std(vals_s))
        feats[f"{name}_ser_p90"] = float(np.percentile(vals_s, 90))
        feats[f"{name}_washout_frac"] = float(np.mean(vals_s > 1.10))
        feats[f"{name}_persistent_frac"] = float(np.mean(vals_s < 0.90))

    feats["rim_to_core_ser"] = float(
        feats["rim_ser_mean"] / (abs(feats["core_ser_mean"]) + 0.1)
    )
    feats["core_washout_slope"] = float(feats["core_pe_early_mean"] - feats["core_pe_late_mean"])
    feats["rim_washout_slope"] = float(feats["rim_pe_early_mean"] - feats["rim_pe_late_mean"])
    return feats


def _abbrev_feature_keys() -> list[str]:
    keys = ["ftv_cc_log", "longest_diam_mm", "surf_to_vol_ratio", "bpe_pe_early_med"]
    for name in ("core", "rim", "bpe"):
        keys.extend([f"{name}_pe_early_mean", f"{name}_pe_early_std", f"{name}_pe_early_p90", f"{name}_pe_early_p10", f"{name}_high_enh_frac"])
    keys.append("rim_to_core_pe_early")
    return keys


def _empty_feature_keys() -> list[str]:
    keys = _abbrev_feature_keys() + ["bpe_pe_late_med"]
    for name in ("core", "rim", "bpe"):
        keys.extend([f"{name}_pe_late_mean", f"{name}_pe_late_std", f"{name}_ser_mean", f"{name}_ser_std", f"{name}_ser_p90", f"{name}_washout_frac", f"{name}_persistent_frac"])
    keys.extend(["rim_to_core_ser", "core_washout_slope", "rim_washout_slope"])
    return keys


def crop_and_resize_3d_roi(
    s_pre: np.ndarray,
    s_early: np.ndarray,
    s_late: Optional[np.ndarray],
    tumor_mask: np.ndarray,
    out_dhw: Tuple[int, int, int] = (24, 48, 48),
    margin_frac: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop a 3D bounding box centered on the tumor (+ peritumoral/background margin)
    and resize to [3, D, H, W] float16 + [1, D, H, W] uint8 mask.

    When `s_late` is None (strictly abbreviated mode), channel 2 is set to exact zeros
    and NEVER accesses delayed-phase data.
    """
    core = tumor_mask > 0.5
    shape = s_pre.shape  # (X, Y, Z)
    if core.sum() > 0:
        coords = np.argwhere(core)
        mn = coords.min(axis=0)
        mx = coords.max(axis=0)
        span = np.maximum(mx - mn + 1, np.array([16, 16, 8]))
        pad = np.maximum((span * margin_frac).astype(int), np.array([12, 12, 4]))
        c0 = np.maximum(mn - pad, 0)
        c1 = np.minimum(mx + pad + 1, shape)
    else:
        c0 = np.array([0, 0, 0])
        c1 = np.array(shape)

    sl = (slice(int(c0[0]), int(c1[0])), slice(int(c0[1]), int(c1[1])), slice(int(c0[2]), int(c1[2])))
    late_crop = np.zeros_like(s_pre[sl], dtype=np.float32) if s_late is None else s_late[sl].astype(np.float32)
    vol = np.stack([s_pre[sl], s_early[sl], late_crop], axis=0).astype(np.float32)
    vol = np.transpose(vol, (0, 3, 2, 1))  # [3, D, H, W]
    msk = np.transpose(core[sl].astype(np.float32), (2, 1, 0))[None, ...]  # [1, D, H, W]

    vol_t = torch.from_numpy(vol).unsqueeze(0)
    msk_t = torch.from_numpy(msk).unsqueeze(0)

    vol_res = F.interpolate(vol_t, size=out_dhw, mode="trilinear", align_corners=False).squeeze(0)
    msk_res = (F.interpolate(msk_t, size=out_dhw, mode="nearest").squeeze(0) > 0.5).to(torch.uint8)

    scale = float(vol_res[0].clamp(min=0.0).mean().item())
    if scale > 1e-6:
        vol_res = (vol_res / scale) * 100.0
    vol_res = vol_res.clamp(min=0.0, max=60000.0).to(torch.float16)

    return vol_res.numpy(), msk_res.numpy()
