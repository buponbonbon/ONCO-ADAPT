"""Gate G1 Audit: Real per-patient StudyDate delta_t_days + IDC clinical index & official TCIA clinical tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from idc_index import IDCClient


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "reports" / "scientific_audit_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    c = IDCClient()
    idx = c.index

    # 1. Exact I-SPY2 T0 -> T1 real per-patient delta_t_days from NCI IDC StudyDates
    sl = pd.read_csv(root / "data" / "raw" / "ispy2_t0_t1" / "series_list.csv")
    idc_sub = idx[idx["collection_id"].isin(["ispy2", "acrin_6698"])][
        ["PatientID", "SeriesInstanceUID", "StudyDate", "StudyDescription"]
    ].copy()
    print("Sample IDC StudyDate:", idc_sub["StudyDate"].dropna().head(5).tolist())

    m = sl.merge(idc_sub, left_on="Series Instance UID", right_on="SeriesInstanceUID", how="left")
    t0 = m[m["Timepoint"] == "T0"].dropna(subset=["StudyDate"]).groupby("Patient ID")["StudyDate"].first()
    t1 = m[m["Timepoint"] == "T1"].dropna(subset=["StudyDate"]).groupby("Patient ID")["StudyDate"].first()
    paired = pd.DataFrame({"T0_date": t0, "T1_date": t1}).dropna()
    paired["T0_dt"] = pd.to_datetime(paired["T0_date"], errors="coerce")
    paired["T1_dt"] = pd.to_datetime(paired["T1_date"], errors="coerce")
    paired["delta_t_days"] = (paired["T1_dt"] - paired["T0_dt"]).dt.days
    valid = paired["delta_t_days"].dropna()
    print(
        f"REAL I-SPY2 delta_t_days (series_list): n={len(valid)}/{sl['Patient ID'].nunique()}, "
        f"median={valid.median():.1f}, IQR=({valid.quantile(0.25):.1f}, {valid.quantile(0.75):.1f}), "
        f"min={valid.min()}, max={valid.max()}, <=0: {int((valid <= 0).sum())}"
    )

    # Save exact I-SPY2 real dates table for G1/G3
    l801 = pd.read_parquet(root / "data" / "processed" / "ispy2_longitudinal_t0_t1_features.parquet")
    paired_out = paired.reset_index().rename(columns={"Patient ID": "patient_key"})
    paired_out.to_parquet(root / "data" / "processed" / "ispy2_real_study_dates.parquet", index=False)
    l801_m = l801[["patient_key"]].merge(paired_out[["patient_key", "delta_t_days"]], on="patient_key", how="left")
    v801 = l801_m["delta_t_days"].dropna()
    print(
        f"REAL I-SPY2 delta_t_days (801 longitudinal): n={len(v801)}/{len(l801)}, "
        f"median={v801.median():.1f}, IQR=({v801.quantile(0.25):.1f}, {v801.quantile(0.75):.1f}), "
        f"min={v801.min()}, max={v801.max()}, <=0: {int((v801 <= 0).sum())}"
    )

    # 2. Check IDC clinical_index for official TCIA clinical tables (regimens, arms, outcomes)!
    print("\nIDCClient methods:", [a for a in dir(c) if not a.startswith("_")])
    if hasattr(c, "indices_overview"):
        print("IDC indices_overview keys:", list(c.indices_overview.keys()))
    try:
        c.fetch_index("clinical_index")
        clin_idx = c.clinical_index
        print("\nIDC clinical_index shape:", clin_idx.shape, "cols:", list(clin_idx.columns))
        b_clin = clin_idx[
            clin_idx["collection_id"].astype(str).str.lower().str.contains("spy|duke|nact|breast|acrin|qin", na=False)
        ]
        print("Breast clinical tables in IDC:")
        for r in b_clin.itertuples(index=False):
            print(" ", dict(r._asdict()))
    except Exception as exc:
        print("IDC clinical_index err:", exc)


if __name__ == "__main__":
    main()
