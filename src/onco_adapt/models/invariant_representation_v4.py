"""Algorithm A (V4-07): Whole-FOV Common-Gain-Invariant Input Transform (Zero Oracle ROI).

Mathematical Guarantee (Restricted Common Positive Gain Invariance):
For any non-degenerate pre/early images (S0, S1) with strictly positive common scaling
(S0', S1') = (gamma * S0, gamma * S1) for gamma > 0:
  1. Foreground set F(S0) = {v : S0(v) > 0} is strictly invariant to gamma > 0.
  2. Anchor A(S0) = percentile_75(S0[F(S0)]) satisfies exact degree-1 homogeneity: A(gamma * S0) = gamma * A(S0).
  3. Normalized channels:
       Z0 = clip(S0 / A(S0), 0, 6)
       Z1 = clip(S1 / A(S0), 0, 8)
       D  = clip((S1 - S0) / A(S0), -2, 6)
       PE = clip((S1 - S0) / (S0 + eta * A(S0)), -1, 5)
     are identically invariant to gamma > 0 (up to floating-point rounding).
  4. Explicit physical scope: does NOT claim invariance under additive offset, non-uniform B1/bias,
     or additive Rician noise. Degenerate (all-zero, NaN, Inf) inputs return `valid=False` cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class AnchorResult:
    anchor: float
    valid: bool
    reason: str
    pos_voxel_frac: float


def compute_foreground_anchor(pre: np.ndarray, min_pos_frac: float = 0.005) -> AnchorResult:
    """Compute strictly degree-1 homogeneous positive foreground anchor A(S0) with zero tumor ROI."""
    if pre is None or pre.size == 0:
        return AnchorResult(0.0, False, "empty_input", 0.0)
    if not np.all(np.isfinite(pre)):
        return AnchorResult(0.0, False, "nonfinite_pre", 0.0)
    pos = pre[pre > 0.0]
    frac = float(pos.size) / float(pre.size)
    if pos.size < 16 or frac < min_pos_frac:
        return AnchorResult(0.0, False, "degenerate_zero_pre", frac)
    anchor = float(np.percentile(pos, 75.0))
    if not np.isfinite(anchor) or anchor <= 0.0:
        return AnchorResult(0.0, False, "nonpositive_anchor", frac)
    return AnchorResult(anchor, True, "ok", frac)


def compute_image_derived_breast_foreground(pre: np.ndarray, anchor: float, rel_thresh: float = 0.08) -> np.ndarray:
    """Deterministic scale-invariant breast/body foreground mask (S0 > rel_thresh * A(S0))."""
    return (pre > (float(rel_thresh) * float(anchor))).astype(np.uint8)


def build_gain_invariant_early_channels(
    pre: np.ndarray,
    early: np.ndarray,
    eta: float = 0.05,
) -> Tuple[np.ndarray, AnchorResult]:
    """Build 4-channel [4, D, H, W] common-gain-invariant full-FOV input tensor strictly from pre + early."""
    if pre.shape != early.shape or pre.ndim != 3:
        return np.zeros((4,) + pre.shape, dtype=np.float32), AnchorResult(0.0, False, "shape_mismatch", 0.0)
    if not np.all(np.isfinite(early)):
        return np.zeros((4,) + pre.shape, dtype=np.float32), AnchorResult(0.0, False, "nonfinite_early", 0.0)

    anch = compute_foreground_anchor(pre)
    if not anch.valid:
        return np.zeros((4,) + pre.shape, dtype=np.float32), anch

    a = float(anch.anchor)
    s0 = np.maximum(pre.astype(np.float32), 0.0)
    s1 = np.maximum(early.astype(np.float32), 0.0)

    z0 = np.clip(s0 / a, 0.0, 6.0)
    z1 = np.clip(s1 / a, 0.0, 8.0)
    diff = np.clip((s1 - s0) / a, -2.0, 6.0)
    pe = np.clip((s1 - s0) / (s0 + float(eta) * a), -1.0, 5.0)
    return np.stack([z0, z1, diff, pe], axis=0).astype(np.float32), anch


def build_standard_zscore_early_channels(
    pre: np.ndarray,
    early: np.ndarray,
) -> Tuple[np.ndarray, AnchorResult]:
    """Fair standard normalization comparator for S2 (per-volume foreground z-score + normalized subtraction)."""
    if pre.shape != early.shape or pre.ndim != 3:
        return np.zeros((4,) + pre.shape, dtype=np.float32), AnchorResult(0.0, False, "shape_mismatch", 0.0)
    if not np.all(np.isfinite(early)):
        return np.zeros((4,) + pre.shape, dtype=np.float32), AnchorResult(0.0, False, "nonfinite_early", 0.0)

    anch = compute_foreground_anchor(pre)
    if not anch.valid:
        return np.zeros((4,) + pre.shape, dtype=np.float32), anch

    s0 = pre.astype(np.float32)
    s1 = early.astype(np.float32)
    fg = s0 > 0.0
    m0, sd0 = float(s0[fg].mean()), max(float(s0[fg].std()), 1e-5)
    m1, sd1 = float(s1[fg].mean()), max(float(s1[fg].std()), 1e-5)
    sub = s1 - s0
    ms, sds = float(sub[fg].mean()), max(float(sub[fg].std()), 1e-5)

    c0 = np.clip((s0 - m0) / sd0, -4.0, 6.0)
    c1 = np.clip((s1 - m1) / sd1, -4.0, 6.0)
    c2 = np.clip((sub - ms) / sds, -4.0, 6.0)
    c3 = np.clip(sub / np.maximum(s0, 1.0), -1.0, 5.0)  # ordinary raw fixed-floor PE (+1.0 breaks gain invariance!)
    return np.stack([c0, c1, c2, c3], axis=0).astype(np.float32), anch


def build_full_phase_authorized_channels(
    pre: np.ndarray,
    early: np.ndarray,
    late: np.ndarray,
    eta: float = 0.05,
) -> Tuple[np.ndarray, AnchorResult]:
    """Separately authorized 6-channel full-phase representation for S6 comparator ONLY."""
    c4, anch = build_gain_invariant_early_channels(pre, early, eta=eta)
    if not anch.valid or late.shape != pre.shape or not np.all(np.isfinite(late)):
        return np.zeros((6,) + pre.shape, dtype=np.float32), AnchorResult(0.0, False, "invalid_full_phase", 0.0)

    a = float(anch.anchor)
    s0 = np.maximum(pre.astype(np.float32), 0.0)
    s1 = np.maximum(early.astype(np.float32), 0.0)
    s2 = np.maximum(late.astype(np.float32), 0.0)
    pe_late = np.clip((s2 - s0) / (s0 + float(eta) * a), -1.0, 5.0)
    num = s1 - s0
    den = s2 - s0
    sgn = np.where(den >= 0.0, 1.0, -1.0).astype(np.float32)
    ser = np.clip(num / (den + sgn * 0.05 * a), -5.0, 5.0)
    return np.concatenate([c4, pe_late[None], ser[None]], axis=0).astype(np.float32), anch
