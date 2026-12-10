"""Step G0/G2: Create immutable ISPY2 patient-grouped splits, lock external cohorts (ISPY1 & Duke),
and run strict development-only clinical baselines (B00, B01, B02) on ISPY2 val.

NEVER accesses or logs external labels (ISPY1/Duke) during development.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.manifest import ExternalLockGuard, make_patient_grouped_splits
from onco_adapt.models.baselines import run_tabular_baselines


CLINICAL_FEATURE_COLS = [
    "age",
    "menopause",
    "HR",
    "HER2",
    "TripleNeg",
    "HER2pos",
    "HRposHER2neg",
    "tum_vol",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    meta_path = root / "data" / "raw" / "BreastDCEDL_metadata_min_crop.csv"
    df = pd.read_csv(meta_path)

    # Filter strictly to patients with non-null pCR label
    labeled = df[df["pCR"].notna()].copy()
    labeled["label_pcr"] = labeled["pCR"].astype(int)
    labeled["patient_key"] = labeled["pid"].astype(str)

    # Verify zero patient_key overlap across cohorts
    cohort_sets = {
        c: set(grp["patient_key"])
        for c, grp in labeled.groupby("dataset")
    }
    cohorts = list(cohort_sets.keys())
    for i in range(len(cohorts)):
        for j in range(i + 1, len(cohorts)):
            ov = cohort_sets[cohorts[i]].intersection(cohort_sets[cohorts[j]])
            if ov:
                raise RuntimeError(f"Cross-cohort patient overlap detected between {cohorts[i]} and {cohorts[j]}: {len(ov)}")

    dev_df = labeled[labeled["dataset"] == "spy2"].copy().reset_index(drop=True)
    ext_ispy1 = labeled[labeled["dataset"] == "spy1"].copy().reset_index(drop=True)
    ext_duke = labeled[labeled["dataset"] == "duke"].copy().reset_index(drop=True)

    # Create immutable patient-grouped 60/15/10/15 splits on I-SPY2 ONLY
    dev_split_df, split_hash = make_patient_grouped_splits(
        dev_df,
        patient_col="patient_key",
        label_col="label_pcr",
        ratios=(0.60, 0.15, 0.10, 0.15),
        seed=2026,
    )

    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Save private split assignment (gitignored pattern private_*) and public hash only
    dev_split_path = splits_dir / "private_ispy2_splits_v1.parquet"
    dev_split_df.to_parquet(dev_split_path, index=False)
    (splits_dir / "ispy2_splits_v1.sha256").write_text(split_hash + "\n", encoding="utf-8")

    # Quarantine external cohorts into locked manifests (not touched until G4 checkpoint freeze)
    ext_ispy1.to_parquet(splits_dir / "private_external_ispy1_locked.parquet", index=False)
    ext_duke.to_parquet(splits_dir / "private_external_duke_locked.parquet", index=False)

    guard = ExternalLockGuard(splits_dir / "external_lock.json")
    guard.create_lock(cohort_name="ISPY1_and_DUKE_NAT", split_hash=split_hash)

    # Run clinical baselines strictly on ISPY2 train -> val (and internal_test only for reference, never tuning)
    val_baselines = run_tabular_baselines(
        dev_split_df,
        feature_cols=CLINICAL_FEATURE_COLS,
        label_col="label_pcr",
        eval_split="val",
        seed=2026,
    )

    split_summary = {}
    for sname, grp in dev_split_df.groupby("split"):
        split_summary[str(sname)] = {
            "n_patients": int(len(grp)),
            "pcr_positive": int(grp["label_pcr"].sum()),
            "pcr_prevalence": round(float(grp["label_pcr"].mean()), 4),
        }

    report = {
        "cohort_flow": {
            "total_csv_rows": int(len(df)),
            "ispy2_dev_usable_pcr": int(len(dev_df)),
            "ispy1_external_locked_usable_pcr": int(len(ext_ispy1)),
            "duke_external_locked_usable_pcr": int(len(ext_duke)),
            "cross_cohort_patient_overlap": 0,
        },
        "ispy2_dev_split_hash_sha256": split_hash,
        "ispy2_split_counts": split_summary,
        "external_lock_status": "LOCKED (ISPY1 + DUKE quarantined until G4 model freeze)",
        "ispy2_val_clinical_baselines": {
            k: {m: round(v, 4) for m, v in metrics.items()}
            for k, metrics in val_baselines.items()
        },
    }

    out_path = root / "reports" / "g2_split_lock_and_clinical_baselines.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
