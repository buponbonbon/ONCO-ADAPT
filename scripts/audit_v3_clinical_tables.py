"""Inspect official NCI IDC v25 clinical tables for real treatment regimens, arms,
and visit landmarks across I-SPY2, ACRIN-6698, I-SPY1, Duke, and schema-only
(BLINDED — zero outcome access!) for Breast-MRI-NACT-Pilot.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from idc_index import IDCClient


def main() -> None:
    c = IDCClient()
    c.fetch_index("clinical_index")
    ci = c.clinical_index

    target_cols = ["ispy2", "acrin_6698", "ispy1", "duke_breast_cancer_mri", "breast_mri_nact_pilot", "qin_breast"]
    tables = (
        ci[ci["collection_id"].isin(target_cols)][["collection_id", "short_table_name"]]
        .drop_duplicates()
        .sort_values(["collection_id", "short_table_name"])
    )
    print("=== OFFICIAL IDC v25 BREAST CLINICAL TABLES ===")
    for r in tables.itertuples(index=False):
        print(f"  {r.collection_id} -> {r.short_table_name}")

    summary = {}
    for r in tables.itertuples(index=False):
        tname = r.short_table_name
        try:
            df = c.get_clinical_table(tname)
        except Exception as exc:
            print(f"  [ERR] {tname}: {exc}")
            continue

        # STRICT BLINDING: Never touch or print outcomes of NACT-PILOT or QIN-BREAST!
        is_blinded = r.collection_id in ("breast_mri_nact_pilot", "qin_breast")
        cols = list(df.columns)
        regimen_cols = [
            col
            for col in cols
            if any(
                k in col.lower()
                for k in ("arm", "treat", "regim", "chemo", "drug", "agent", "her2", "endo", "hormon", "tax", "ac", "pcr", "sub", "time", "day")
            )
        ]
        info = {
            "collection_id": r.collection_id,
            "n_rows": int(len(df)),
            "n_cols": int(len(cols)),
            "all_cols": cols,
            "regimen_and_key_cols": regimen_cols,
        }
        if not is_blinded:
            samples = {}
            for col in regimen_cols:
                if any(k in col.lower() for k in ("arm", "treat", "regim", "chemo", "drug", "agent")):
                    vc = df[col].dropna().astype(str).value_counts().head(15).to_dict()
                    samples[col] = {"non_null": int(df[col].notna().sum()), "top_values": vc}
            info["regimen_samples"] = samples
        else:
            info["blinded_note"] = "OUTCOMES STRICTLY UNVIEWED (schema inspection only before Gate G4 freeze)"
        summary[tname] = info

    out = Path("reports/scientific_audit_v3/g1_idc_clinical_tables_audit.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in summary.items():
        print(f"\n--- {k} ({v['collection_id']}, rows={v['n_rows']}, cols={v['n_cols']}) ---")
        print("  key cols:", v["regimen_and_key_cols"][:25])
        if "regimen_samples" in v and v["regimen_samples"]:
            for rc, rv in v["regimen_samples"].items():
                print(f"    {rc} (non_null={rv['non_null']}): {rv['top_values']}")
        elif "blinded_note" in v:
            print("   ", v["blinded_note"])


if __name__ == "__main__":
    main()
