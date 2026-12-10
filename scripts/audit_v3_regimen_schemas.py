"""Inspect exact clinical columns for real treatment regimens across I-SPY2, I-SPY1, Duke,
and column names ONLY (zero outcomes!) for Breast-MRI-NACT-Pilot.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from idc_index import IDCClient


def main() -> None:
    c = IDCClient()
    c.fetch_index("clinical_index")

    for tname in ("ispy2_clinical", "ispy1_clinical", "ispy1_outcome", "acrin_6698_clinical"):
        df = c.get_clinical_table(tname)
        print(f"\n=== {tname} (rows={len(df)}) ===")
        print("  cols:", list(df.columns))
        print("  sample row 0:", df.iloc[0].to_dict())

    dk = c.get_clinical_table("duke_breast_cancer_mri_clinical")
    tx_cols = [col for col in dk.columns if any(k in col.lower() for k in ("chemo", "therap", "her2", "endo", "neo", "resp", "pcr", "pathol", "patient"))]
    print(f"\n=== duke_breast_cancer_mri_clinical tx cols ({len(tx_cols)}) ===")
    for col in tx_cols:
        vc = dk[col].dropna().astype(str).value_counts().head(6).to_dict()
        print(f"  {col}: non_null={dk[col].notna().sum()} | {vc}")

    # STRICTLY BLINDED SCHEMA-ONLY CHECK for breast_mri_nact_pilot (NO outcome values read!)
    nact = c.get_clinical_table("breast_mri_nact_pilot_clinical")
    print(f"\n=== breast_mri_nact_pilot_clinical SCHEMA ONLY (rows={len(nact)}) ===")
    print("  all cols:", list(nact.columns))
    # Only inspect non-outcome columns: patient id & chemo/regimen/hr_her2
    safe_cols = [col for col in nact.columns if any(k in col.lower() for k in ("patient", "id", "chemo", "ac_only", "hr_her2", "her2", "age"))]
    for col in safe_cols:
        if "pcr" in col.lower() or "resp" in col.lower() or "dfs" in col.lower() or "rcb" in col.lower():
            continue
        vc = nact[col].dropna().astype(str).value_counts().head(8).to_dict()
        print(f"  [SAFE NON-OUTCOME] {col}: non_null={nact[col].notna().sum()} | {vc}")


if __name__ == "__main__":
    main()
