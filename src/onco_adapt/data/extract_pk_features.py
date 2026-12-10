"""Shared exact, scanner-gain-invariant 3D DCE-MRI cropping and native-resolution
Pharmacokinetic-Habitat feature extraction used identically across I-SPY2 and I-SPY1.

Guarantees identical preprocessing semantics across development and locked external cohorts
with ZERO dataset-level statistics (strictly per-patient BPE-anchored normalization).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, generate_binary_structure


def compute_native_pk_habitat_features(
    s_pre: np.ndarray,
    s_early: np.ndarray,
    s_late: np.ndarray,
    tumor_mask: np.ndarray,
    voxel_zooms_mm: Tuple[float, float, float],
) -> Dict[str, float]:
    """Compute 100% scanner-gain-invariant biophysical PK-Habitat features at native resolution.

    Handles both 'abbreviated' (pre + early) and 'full' (+ late/SER) features cleanly.
    For any multiplicative scanner gain gamma > 0, all enhancement & SER features are
    mathematically invariant because epsilon is anchored to the patient's own BPE signal.
    """
    pre = np.maximum(s_pre.astype(np.float32), 0.0)
    early = np.maximum(s_early.astype(np.float32), 0.0)
    late = np.maximum(s_late.astype(np.float32), 0.0)
    core = tumor_mask > 0.5

    dx, dy, dz = [max(float(z), 0.1) for z in voxel_zooms_mm[:3]]
    voxel_vol_cc = (dx * dy * dz) / 1000.0

    # Physical ~5mm peritumoral vascular rim and ~12mm local BPE shell
    rim_iters = max(1, int(round(5.0 / min(dx, dy))))
    bpe_iters = max(rim_iters + 2, int(round(12.0 / min(dx, dy))))
    struct = generate_binary_structure(3, 1)

    if core.sum() == 0:
        return {k: 0.0 for k in _empty_feature_keys()}

    # Crop tightly around tumor + bpe margin for fast morphological dilation
    coords = np.argwhere(core)
    pad = bpe_iters + 2
    mins = np.maximum(coords.min(axis=0) - pad, 0)
    maxs = np.minimum(coords.max(axis=0) + pad + 1, core.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mins, maxs))

    pre_c = pre[sl]
    early_c = early[sl]
    late_c = late[sl]
    core_c = core[sl]

    dil_rim = binary_dilation(core_c, structure=struct, iterations=rim_iters)
    rim_c = dil_rim & (~core_c)
    dil_bpe = binary_dilation(dil_rim, structure=struct, iterations=max(1, bpe_iters - rim_iters))
    bpe_c = dil_bpe & (~dil_rim)
    if bpe_c.sum() < 10:
        bpe_c = ~core_c

    # Per-patient BPE pre-contrast anchor scale (guarantees exact multiplicative gain invariance)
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

    # Geometric / FTV biomarkers (scale-invariant)
    core_voxels = int(core_c.sum())
    ftv_cc = float(core_voxels * voxel_vol_cc)
    bbox_mm = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array([dx, dy, dz], dtype=np.float32)
    longest_diam_mm = float(np.linalg.norm(bbox_mm))
    # Surface proxy via 1-voxel outer boundary
    surf_voxels = int((binary_dilation(core_c, structure=struct, iterations=1) & (~core_c)).sum())
    surf_to_vol = float(surf_voxels / max(core_voxels ** (2.0 / 3.0), 1.0))

    # Abbreviated-available features (pre + early ONLY)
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

    # Rim-to-core early perfusion gradient (abbreviated-safe!)
    feats["rim_to_core_pe_early"] = float(
        feats["rim_pe_early_mean"] / (abs(feats["core_pe_early_mean"]) + 0.1)
    )

    # Full-phase-only features (+ delayed wash-out & SER)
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


def _empty_feature_keys() -> list[str]:
    keys = ["ftv_cc_log", "longest_diam_mm", "surf_to_vol_ratio", "bpe_pe_early_med"]
    for name in ("core", "rim", "bpe"):
        keys.extend([f"{name}_pe_early_mean", f"{name}_pe_early_std", f"{name}_pe_early_p90", f"{name}_pe_early_p10", f"{name}_high_enh_frac"])
    keys.extend(["rim_to_core_pe_early", "bpe_pe_late_med"])
    for name in ("core", "rim", "bpe"):
        keys.extend([f"{name}_pe_late_mean", f"{name}_pe_late_std", f"{name}_ser_mean", f"{name}_ser_std", f"{name}_ser_p90", f"{name}_washout_frac", f"{name}_persistent_frac"])
    keys.extend(["rim_to_core_ser", "core_washout_slope", "rim_washout_slope"])
    return keys


def crop_and_resize_3d_roi(
    s_pre: np.ndarray,
    s_early: np.ndarray,
    s_late: np.ndarray,
    tumor_mask: np.ndarray,
    out_dhw: Tuple[int, int, int] = (24, 48, 48),
    margin_frac: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop a 3D bounding box centered on the tumor (+ generous peritumoral/BPE margin)
    and resize to [3, D, H, W] float16 + [1, D, H, W] uint8 mask.

    Note: Preserves raw relative intensities across phases (no per-phase rescaling!) so
    downstream BPE-anchored PK map computation remains 100% exact and scale-invariant.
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
    # Transpose (X, Y, Z) -> (Z, Y, X) = (D, H, W)
    vol = np.stack([s_pre[sl], s_early[sl], s_late[sl]], axis=0).astype(np.float32)
    vol = np.transpose(vol, (0, 3, 2, 1))  # [3, D, H, W]
    msk = np.transpose(core[sl].astype(np.float32), (2, 1, 0))[None, ...]  # [1, D, H, W]

    vol_t = torch.from_numpy(vol).unsqueeze(0)
    msk_t = torch.from_numpy(msk).unsqueeze(0)

    vol_res = F.interpolate(vol_t, size=out_dhw, mode="trilinear", align_corners=False).squeeze(0)
    msk_res = (F.interpolate(msk_t, size=out_dhw, mode="nearest").squeeze(0) > 0.5).to(torch.uint8)

    # Normalize global volume scale safely by a SINGLE scalar factor (mean positive pre)
    # so float16 never overflows (>65504) while preserving EXACT inter-phase ratios!
    scale = float(vol_res[0].clamp(min=0.0).mean().item())
    if scale > 1e-6:
        vol_res = (vol_res / scale) * 100.0
    vol_res = vol_res.clamp(min=0.0, max=60000.0).to(torch.float16)

    return vol_res.numpy(), msk_res.numpy()
