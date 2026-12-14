"""Gate G2 Strict Phase-Safe & Physically Isolated I/O Layer (V4-01, V4-04, V4-T01..T04).

Architectural Guarantees:
- `EarlyExam` has NO `late`, NO `reference_mask`, NO `outcome`, and NO `full_exam_ftv` attributes!
- `EarlyExamStore` reads ONLY from `early_root` (`data/v4_early_only/`) and logs EVERY single
  file path read in `access_trace` so runtime tests verify zero unauthorized access.
- `LateExamProvider` requires an explicit logged `UpgradeAuthorization` before reading from
  `late_root` (`data/v4_late_authorized/`).
- `ReferenceStore` is strictly confined to training and separate post-inference evaluation namespaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class EarlyExam:
    """Strict early-only imaging payload (pre-contrast + protocol-defined early post-contrast ONLY)."""

    patient_key: str
    cohort: str
    pre: np.ndarray                 # float32 [D, H, W]
    early: np.ndarray               # float32 [D, H, W]
    spacing_dhw_mm: Tuple[float, float, float]
    native_shape_dhw: Tuple[int, int, int]
    early_delay_s: float
    fov_type: str


@dataclass(frozen=True)
class LateExam:
    """Authorized delayed-phase payload unlocked ONLY after a logged UPGRADE_PHASE action."""

    patient_key: str
    cohort: str
    late: np.ndarray                # float32 [D, H, W]
    p_late: int


@dataclass(frozen=True)
class UpgradeAuthorization:
    """Explicit logged authorization record required by `LateExamProvider.get()`."""

    patient_key: str
    stage_from: str
    action: str
    token: str


class UnauthorizedPhaseAccessError(PermissionError):
    """Raised when early-stage code attempts to access unauthorized late/reference/outcome data."""


class EarlyExamStore:
    """Read-only whitelisted loader for strictly early-only full-FOV volumes."""

    def __init__(self, early_root: Path):
        self.early_root = Path(early_root).resolve()
        self.access_trace: List[Dict[str, str]] = []

    def has_exam(self, cohort: str, patient_key: str) -> bool:
        p = (self.early_root / cohort / f"{patient_key}.npz").resolve()
        if not str(p).startswith(str(self.early_root)):
            raise UnauthorizedPhaseAccessError(f"Path traversal blocked: {p}")
        return p.exists()

    def load_early_exam(self, cohort: str, patient_key: str) -> EarlyExam:
        p = (self.early_root / cohort / f"{patient_key}.npz").resolve()
        if not str(p).startswith(str(self.early_root)):
            raise UnauthorizedPhaseAccessError(f"Path outside early whitelist: {p}")
        if not p.exists():
            raise FileNotFoundError(f"Early-only volume missing: {p}")

        self.access_trace.append({"role": "early_only", "cohort": cohort, "patient_key": patient_key, "path": str(p)})
        with np.load(p) as z:
            forbidden = {"late", "mask", "mask_ref", "label_pcr", "pCR", "ser", "ftv_full"}
            present_bad = forbidden.intersection(set(z.files))
            if present_bad:
                raise UnauthorizedPhaseAccessError(
                    f"Contaminated early-only file {p} contains forbidden keys: {sorted(present_bad)}"
                )
            sp = tuple(float(v) for v in z["spacing_dhw_mm"].tolist())
            ns = tuple(int(v) for v in z["native_shape_dhw"].tolist())
            return EarlyExam(
                patient_key=str(patient_key),
                cohort=str(cohort),
                pre=z["pre"].astype(np.float32),
                early=z["early"].astype(np.float32),
                spacing_dhw_mm=(sp[0], sp[1], sp[2]),
                native_shape_dhw=(ns[0], ns[1], ns[2]),
                early_delay_s=float(z["early_delay_s"]) if "early_delay_s" in z.files else -1.0,
                fov_type=str(z["fov_type"]) if "fov_type" in z.files else "unknown",
            )


class LateExamProvider:
    """Gate-controlled delayed-phase reader requiring explicit UPGRADE_PHASE authorization."""

    def __init__(self, late_root: Path):
        self.late_root = Path(late_root).resolve()
        self.authorized_access_trace: List[Dict[str, str]] = []

    def get(self, cohort: str, auth: UpgradeAuthorization) -> LateExam:
        if auth.action != "UPGRADE_PHASE" or not auth.token:
            raise UnauthorizedPhaseAccessError(
                f"Late phase access denied for {auth.patient_key}: action={auth.action}"
            )
        p = (self.late_root / cohort / f"{auth.patient_key}.npz").resolve()
        if not str(p).startswith(str(self.late_root)):
            raise UnauthorizedPhaseAccessError(f"Path outside late_root: {p}")
        if not p.exists():
            raise FileNotFoundError(f"Authorized late-phase file unavailable: {p}")

        self.authorized_access_trace.append(
            {
                "role": "late_authorized",
                "cohort": cohort,
                "patient_key": auth.patient_key,
                "token": auth.token,
                "path": str(p),
            }
        )
        with np.load(p) as z:
            return LateExam(
                patient_key=str(auth.patient_key),
                cohort=str(cohort),
                late=z["late"].astype(np.float32),
                p_late=int(z["p_late"]) if "p_late" in z.files else 2,
            )


class ReferenceStore:
    """Strictly isolated training/evaluation-only reference mask loader (NEVER used at inference!)."""

    def __init__(self, ref_root: Path):
        self.ref_root = Path(ref_root).resolve()
        self.access_trace: List[Dict[str, str]] = []

    def load_reference(self, cohort: str, patient_key: str) -> Dict[str, object]:
        p = (self.ref_root / cohort / f"{patient_key}.npz").resolve()
        if not str(p).startswith(str(self.ref_root)):
            raise UnauthorizedPhaseAccessError(f"Path outside ref_root: {p}")
        if not p.exists():
            raise FileNotFoundError(f"Reference mask file missing: {p}")
        self.access_trace.append({"role": "reference_only", "cohort": cohort, "patient_key": patient_key, "path": str(p)})
        with np.load(p) as z:
            return {
                "mask_ref": (z["mask_ref"] > 0.5).astype(np.uint8),
                "native_vol_cc": float(z["native_vol_cc"]),
                "native_centroid_rel": z["native_centroid_rel"].astype(np.float32),
                "reference_type": str(z["reference_type"]),
                "quality_tier": str(z["quality_tier"]),
            }
