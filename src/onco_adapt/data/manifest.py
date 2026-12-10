"""Data manifest guardrails, leakage-safe splitting, and mechanistic drug encoding."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DRUG_MECHANISM_CLASSES: Tuple[str, ...] = (
    "taxane",
    "anthracycline",
    "platinum",
    "anti_her2",
    "immunotherapy",
    "targeted_kinase",
)

FORBIDDEN_FUTURE_COLUMNS = frozenset(
    {
        "pcr",
        "label_pcr",
        "rcb",
        "rcb_class",
        "surgery_pathology",
        "rfs_days",
        "rfs_event",
        "post_surgery_treatment",
        "t4_volume",
        "t3_pre_surgery_ftv",
    }
)

LANDMARK_ORDER: Dict[str, int] = {
    "baseline_T0": 0,
    "early_T1": 1,
    "inter_regimen_T2": 2,
    "pre_surgery_T3": 3,
}


def encode_drug_mechanisms(regimen_text: str) -> np.ndarray:
    """Map free-form regimen descriptions into a standardized 6-D mechanism vector.

    Avoids overfitting to trial-specific arm IDs so I-SPY2 models transfer cleanly
    to I-SPY1 (AC-T) and Duke NAT regimens.
    """
    vec = np.zeros(len(DRUG_MECHANISM_CLASSES), dtype=np.float32)
    if not isinstance(regimen_text, str) or not regimen_text.strip():
        return vec
    s = regimen_text.lower()

    if any(k in s for k in ("paclitaxel", "docetaxel", "taxol", "taxane", "abraxane", "t")):
        # Careful: avoid matching stray 't' unless explicit token or drug name
        if any(k in s for k in ("paclitaxel", "docetaxel", "taxol", "taxane", "abraxane", "ac-t", "act", "t-ac")):
            vec[0] = 1.0
    if any(k in s for k in ("doxorubicin", "epirubicin", "adriamycin", "anthracycline", "ac-t", "ac ", "ec ", "fac", "fec")):
        vec[1] = 1.0
    if any(k in s for k in ("carboplatin", "cisplatin", "platinum", "veliparib+carbo")):
        vec[2] = 1.0
    if any(k in s for k in ("trastuzumab", "pertuzumab", "neratinib", "t-dm1", "herceptin", "lapatinib", "anti-her2", "her2")):
        vec[3] = 1.0
    if any(k in s for k in ("pembrolizumab", "durvalumab", "atezolizumab", "nivolumab", "pembro", "immuno", "pd-1", "pd-l1")):
        vec[4] = 1.0
    if any(k in s for k in ("mk-2206", "ganitumab", "veliparib", "trebananib", "sapanisertib", "akt", "parp", "kinase", "inhibitor")):
        vec[5] = 1.0
    return vec


def assert_no_future_features(
    feature_columns: Iterable[str],
    feature_available_at: Dict[str, str],
    target_landmark: str,
) -> None:
    """Strictly verify no label or post-landmark feature leaks into model inputs."""
    if target_landmark not in LANDMARK_ORDER:
        raise ValueError(f"Unknown landmark: {target_landmark}")
    max_order = LANDMARK_ORDER[target_landmark]

    for col in feature_columns:
        low = col.lower()
        if low in FORBIDDEN_FUTURE_COLUMNS or "label" in low or "pcr" in low:
            raise ValueError(f"Leakage detected: forbidden target/future column '{col}' in inputs.")
        if col not in feature_available_at:
            raise ValueError(f"Feature '{col}' missing provenance entry in feature_available_at.")
        avail = feature_available_at[col]
        if avail not in LANDMARK_ORDER:
            raise ValueError(f"Feature '{col}' has unrecognized availability landmark '{avail}'.")
        if LANDMARK_ORDER[avail] > max_order:
            raise ValueError(
                f"Temporal leakage detected: feature '{col}' is only available at '{avail}', "
                f"which is after target landmark '{target_landmark}'."
            )


def make_patient_grouped_splits(
    df: pd.DataFrame,
    patient_col: str = "patient_key",
    label_col: str = "label_pcr",
    ratios: Tuple[float, float, float, float] = (0.60, 0.15, 0.10, 0.15),
    seed: int = 2026,
) -> Tuple[pd.DataFrame, str]:
    """Create reproducible, stratified, patient-grouped train/val/cal/test splits.

    Guarantees:
    - Zero patient overlap across splits (all series/visits of a patient stay together).
    - Stratified by binary pCR outcome at the patient level.
    - Returns SHA-256 hash of split assignments for immutable lock auditing.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    if patient_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{patient_col}' and '{label_col}'.")

    # Verify each patient has a unique consistent label
    per_patient = df.groupby(patient_col)[label_col].nunique()
    if (per_patient > 1).any():
        bad = per_patient[per_patient > 1].index.tolist()[:5]
        raise ValueError(f"Inconsistent labels within patient_key: {bad}")

    patient_df = (
        df[[patient_col, label_col]]
        .drop_duplicates(subset=[patient_col])
        .sort_values(patient_col)
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)
    split_names = ("train", "val", "calibration", "internal_test")
    patient_to_split: Dict[str, str] = {}

    for _, grp in patient_df.groupby(label_col):
        pids = grp[patient_col].to_numpy().copy()
        rng.shuffle(pids)
        n = len(pids)
        c1 = int(round(ratios[0] * n))
        c2 = c1 + int(round(ratios[1] * n))
        c3 = c2 + int(round(ratios[2] * n))
        bounds = [
            (0, c1, split_names[0]),
            (c1, c2, split_names[1]),
            (c2, c3, split_names[2]),
            (c3, n, split_names[3]),
        ]
        for start, end, sname in bounds:
            for pid in pids[start:end]:
                patient_to_split[str(pid)] = sname

    out = df.copy()
    out["split"] = out[patient_col].astype(str).map(patient_to_split)

    # Assert disjointness
    seen = set()
    for sname in split_names:
        cur = set(out.loc[out["split"] == sname, patient_col].astype(str))
        overlap = seen.intersection(cur)
        if overlap:
            raise RuntimeError(f"Internal bug: patient overlap detected: {overlap}")
        seen.update(cur)

    # Compute immutable SHA-256 hash
    canonical = (
        out[[patient_col, "split"]]
        .drop_duplicates()
        .sort_values(patient_col)
        .to_json(orient="records")
    )
    split_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return out, split_hash


class TrainOnlyTabularPreprocessor:
    """Fits numeric mean/std and median imputation STRICTLY on training rows."""

    def __init__(self, numeric_cols: Sequence[str]):
        self.numeric_cols = list(numeric_cols)
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.fitted_split_: Optional[str] = None

    def fit(self, df: pd.DataFrame, split_col: str = "split") -> "TrainOnlyTabularPreprocessor":
        if split_col in df.columns:
            unique_splits = set(df[split_col].unique())
            if unique_splits != {"train"}:
                raise ValueError(
                    f"Leakage guard: TrainOnlyTabularPreprocessor.fit() received non-train splits: {unique_splits}"
                )
        arr = df[self.numeric_cols].to_numpy(dtype=np.float64)
        self.medians_ = np.nanmedian(arr, axis=0)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        imputed = np.where(np.isnan(arr), self.medians_, arr)
        self.means_ = np.mean(imputed, axis=0)
        self.stds_ = np.std(imputed, axis=0)
        self.stds_ = np.where(self.stds_ < 1e-6, 1.0, self.stds_)
        self.fitted_split_ = "train"
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (standardized_values, observed_mask) with explicit missingness indicators."""
        if self.means_ is None or self.stds_ is None or self.medians_ is None:
            raise RuntimeError("Preprocessor must be fitted on training split before transform().")
        arr = df[self.numeric_cols].to_numpy(dtype=np.float64)
        obs_mask = (~np.isnan(arr)).astype(np.float32)
        imputed = np.where(np.isnan(arr), self.medians_, arr)
        scaled = ((imputed - self.means_) / self.stds_).astype(np.float32)
        return scaled, obs_mask


@dataclass
class ExternalLockGuard:
    """Prevents modeling agents from accessing locked external test labels before G4."""

    lock_file: Path

    def create_lock(self, cohort_name: str, split_hash: str) -> None:
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cohort": cohort_name,
            "locked": True,
            "dev_split_hash": split_hash,
            "model_checkpoint_hash": None,
        }
        self.lock_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def is_locked(self) -> bool:
        if not self.lock_file.exists():
            return True
        data = json.loads(self.lock_file.read_text(encoding="utf-8"))
        return bool(data.get("locked", True))

    def assert_unlocked_for_final_eval(self, checkpoint_hash: str) -> None:
        if self.is_locked():
            raise PermissionError(
                "External cohort is LOCKED. Complete G4 model freeze and record checkpoint_hash "
                "before accessing external outcomes."
            )
        data = json.loads(self.lock_file.read_text(encoding="utf-8"))
        if data.get("model_checkpoint_hash") != checkpoint_hash:
            raise PermissionError(
                "Checkpoint hash mismatch against external_lock.json! External evaluation aborted."
            )

    def unlock_after_g4(self, checkpoint_hash: str) -> None:
        if not self.lock_file.exists():
            raise FileNotFoundError(f"Lock file missing: {self.lock_file}")
        data = json.loads(self.lock_file.read_text(encoding="utf-8"))
        data["locked"] = False
        data["model_checkpoint_hash"] = checkpoint_hash
        self.lock_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
