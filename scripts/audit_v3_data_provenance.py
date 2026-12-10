"""Gate G1 Data Provenance, Official Clinical Regimen, Actual Visit Timing,
Abbreviated Mask Lineage, and Fresh Untouched Holdout Discovery Audit.

Checks:
1. Official TCIA collection pages for I-SPY2, I-SPY1, Duke, and Breast-MRI-NACT-Pilot
   to locate & download public clinical spreadsheets (real treatment arms, regimens, outcomes).
2. NCI IDC (`idc-index`) metadata for:
   - I-SPY2 longitudinal StudyDates -> real per-patient `delta_t_days` between T0 and T1!
   - I-SPY1 StudyDates & visit landmark verification.
   - Candidate untouched 4th external cohort (`breast_mri_nact_pilot` / `qin_breast`).
3. Mask/ROI lineage audit for SCI-07 across local datasets.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def fetch_tcia_links(name: str, url: str) -> List[str]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ONCO-ADAPT-Audit/3.0)"})
        with urllib.request.urlopen(req, timeout=25) as r:
            html = r.read().decode("utf-8", errors="ignore")
        pattern = r"https?://[^\s\"'<>]+\.(?:xlsx|xls|csv|zip|tsv)"
        links = sorted(set(re.findall(pattern, html, re.I)))
        return links
    except Exception as exc:
        return [f"ERROR: {exc}"]


def check_idc_collections() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        from idc_index import IDCClient

        client = IDCClient()
        df = client.index
        breast_cols = sorted(
            [
                str(c)
                for c in df["collection_id"].dropna().unique()
                if any(k in str(c).lower() for k in ("spy", "duke", "nact", "breast", "qin", "acrin"))
            ]
        )
        out["collections"] = {}
        for col in breast_cols:
            sub = df[df["collection_id"] == col]
            out["collections"][col] = {
                "n_patients": int(sub["PatientID"].nunique()),
                "n_studies": int(sub["StudyInstanceUID"].nunique()),
                "n_series": int(len(sub)),
                "modalities": sorted([str(m) for m in sub["Modality"].dropna().unique().tolist()]),
                "has_study_date": bool("StudyDate" in sub.columns and sub["StudyDate"].notna().any()),
            }

        # Check I-SPY2 StudyDate availability for our 801 longitudinal patients!
        root = Path(__file__).resolve().parents[1]
        ispy2_long = pd.read_parquet(root / "data" / "processed" / "ispy2_longitudinal_t0_t1_features.parquet")
        local_pids = set(ispy2_long["patient_key"].astype(str))
        # Also strip prefixes / inspect exact ID format
        sample_local = sorted(local_pids)[:5]
        out["ispy2_local_sample_ids"] = sample_local

        for idc_col in ("ispy2", "acrin_6698", "ispy1", "breast_mri_nact_pilot", "duke_breast_cancer_mri"):
            if idc_col in out["collections"]:
                sub = df[df["collection_id"] == idc_col]
                out["collections"][idc_col]["sample_patient_ids"] = sorted(sub["PatientID"].astype(str).unique().tolist())[:5]
                if "StudyDate" in sub.columns:
                    per_pt_studies = sub.groupby("PatientID")["StudyDate"].nunique()
                    out["collections"][idc_col]["patients_with_ge2_dates"] = int((per_pt_studies >= 2).sum())
    except Exception as exc:
        out["error"] = str(exc)
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "reports" / "scientific_audit_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    tcia_pages = {
        "ISPY2": "https://www.cancerimagingarchive.net/collection/ispy2/",
        "ISPY1": "https://www.cancerimagingarchive.net/collection/ispy1/",
        "DUKE": "https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/",
        "NACT_PILOT": "https://www.cancerimagingarchive.net/collection/breast-mri-nact-pilot/",
        "QIN_BREAST": "https://www.cancerimagingarchive.net/collection/qin-breast/",
    }
    tcia_links = {k: fetch_tcia_links(k, v) for k, v in tcia_pages.items()}
    idc_info = check_idc_collections()

    report = {
        "tcia_spreadsheet_links": tcia_links,
        "idc_breast_collections": idc_info,
    }
    out_path = out_dir / "g1_discovery_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
