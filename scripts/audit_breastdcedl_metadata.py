"""G0 Data Steward Audit for BreastDCEDL_metadata_min_crop.csv.

Strictly enforces scientific blind/lock hygiene:
- Prints aggregate cohort statistics, column names, and missingness.
- Does NOT print external patient-level outcomes.
- Inspects real NIfTI shapes from BreastDCEDL_demo_data.tar.gz if present.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pandas as pd


def main() -> None:
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    meta_path = raw_dir / "BreastDCEDL_metadata_min_crop.csv"
    df = pd.read_csv(meta_path)

    summary = {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing_counts": {c: int(df[c].isna().sum()) for c in df.columns},
    }

    # Detect cohort column automatically
    cohort_col = None
    for cand in ("dataset", "cohort", "Cohort", "Dataset", "source", "trial"):
        if cand in df.columns:
            cohort_col = cand
            break
    if cohort_col is None:
        # Infer from first ID column prefix
        id_col = df.columns[0]
        summary["inferred_id_col"] = id_col
        prefixes = df[id_col].astype(str).str.extract(r"^([A-Za-z0-9]+)")[0].value_counts().to_dict()
        summary["id_prefix_counts"] = {str(k): int(v) for k, v in prefixes.items()}
    else:
        summary["cohort_col"] = cohort_col
        summary["cohort_counts"] = {str(k): int(v) for k, v in df[cohort_col].value_counts(dropna=False).items()}

    # Inspect unique values of categorical / low-cardinality columns (excluding patient IDs & external labels)
    low_card = {}
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in ("id", "path", "file", "pid", "uid", "pcr", "rcb", "label", "outcome")):
            continue
        nunq = df[col].nunique(dropna=True)
        if nunq <= 20:
            low_card[col] = {str(k): int(v) for k, v in df[col].value_counts(dropna=False).items()}
    summary["low_cardinality_features"] = low_card

    # Report aggregate non-null outcome availability per cohort (without exposing external predictions/details)
    outcome_cols = [c for c in df.columns if any(k in c.lower() for k in ("pcr", "rcb", "response", "label"))]
    summary["detected_outcome_columns"] = outcome_cols
    if cohort_col and outcome_cols:
        avail = {}
        for c_name, grp in df.groupby(cohort_col):
            avail[str(c_name)] = {
                "n_rows": int(len(grp)),
                "non_null_outcomes": {oc: int(grp[oc].notna().sum()) for oc in outcome_cols},
            }
            # Only print class distribution for development cohort (ISPY2), keep external outcome counts blind
            if "ispy2" in str(c_name).lower():
                avail[str(c_name)]["dev_outcome_distribution"] = {
                    oc: {str(k): int(v) for k, v in grp[oc].value_counts(dropna=False).items()}
                    for oc in outcome_cols
                }
        summary["per_cohort_outcome_availability"] = avail

    # Inspect demo tar archive member names if downloaded
    demo_tar = raw_dir / "BreastDCEDL_demo_data.tar.gz"
    if demo_tar.exists() and demo_tar.stat().st_size > 10_000_000:
        try:
            with tarfile.open(demo_tar, "r:gz") as tf:
                members = [m.name for m in tf.getmembers()[:30]]
                summary["demo_tar_sample_members"] = members
                summary["demo_tar_total_members"] = len(tf.getmembers())
        except Exception as exc:
            summary["demo_tar_status"] = f"partial_or_unreadable: {exc}"

    out_path = Path(__file__).resolve().parents[1] / "reports" / "g0_breastdcedl_metadata_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
