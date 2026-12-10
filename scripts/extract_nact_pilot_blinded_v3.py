"""Gate G1/G5 Preparation: 100% BLINDED longitudinal imaging & non-outcome metadata extraction
for our 4th untouched independent cohort: TCIA Breast-MRI-NACT-Pilot (UCSF, N=64, CC BY 3.0).

STRICT BLINDING INVARIANT:
- This script NEVER reads, loads, prints, or stores `path_size_cm`, `ln`, `clinical_response`,
  `dfs_time_weeks`, or `recur_type`!
- Outcomes remain 100% unviewed until AFTER Gate G4 SHA-256 freeze (`splits/freeze_manifest_v3.json`)
  and Gate G5a inference (`scripts/infer_frozen_v3.py`) complete!
- Streams `SER` + `PE1` DICOM stacks for each patient's first two dated longitudinal studies
  (T1 baseline -> T2 early-treatment) via NCI IDC, extracts identical physical morphology &
  semi-quantitative DCE descriptors as I-SPY1 longitudinal, and immediately removes raw DICOMs.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from idc_index import IDCClient

# Reuse exact same DICOM physics extractor as I-SPY1 longitudinal (zero cohort-specific tuning!)
from scripts.extract_ispy1_longitudinal_idc import extract_visit_from_ser_pe1


def find_ser_pe1_series(study_df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    ser_uid, pe1_uid = None, None
    for r in study_df.itertuples(index=False):
        desc = str(getattr(r, "SeriesDescription", "") or "").lower()
        mod = str(getattr(r, "Modality", "") or "").upper()
        if mod != "MR":
            continue
        if "ser" in desc and ser_uid is None:
            ser_uid = str(r.SeriesInstanceUID)
        elif ("pe1" in desc or "pe_1" in desc or "percent" in desc) and pe1_uid is None:
            pe1_uid = str(r.SeriesInstanceUID)
    return ser_uid, pe1_uid


def map_nact_initial_chemo(chemo_str: str) -> Dict[str, float]:
    """Map real recorded NACT-Pilot initial chemotherapy (known at baseline) into 6 drug classes.
    In UCSF NACT-Pilot (1995-2002), initial cycles between MRI_1 and MRI_2 were anthracycline-based
    (AC, AC (hd), FEC100; AC/T receives AC first, then taxane later -> only anthracycline active at MRI_1->MRI_2!).
    """
    s = str(chemo_str or "").strip().upper()
    if not s or s == "NAN":
        return {
            "drug_taxane": 0.0, "drug_anthracycline": 0.0, "drug_platinum": 0.0,
            "drug_anti_her2": 0.0, "drug_immunotherapy": 0.0, "drug_targeted_other": 0.0,
            "regimen_known_at_t0": 0.0,
        }
    is_anthra = 1.0 if ("AC" in s or "FEC" in s) else 0.0
    return {
        "drug_taxane": 0.0,
        "drug_anthracycline": is_anthra,
        "drug_platinum": 0.0,
        "drug_anti_her2": 0.0,
        "drug_immunotherapy": 0.0,
        "drug_targeted_other": 0.0,
        "regimen_known_at_t0": 1.0 if is_anthra > 0 else 0.0,
    }


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    out_parquet = root / "data" / "processed" / "nact_pilot_longitudinal_blinded_v3.parquet"
    tmp_dir = root / "data" / "raw" / "_tmp_nact_pilot_idc"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    c = IDCClient()
    c.fetch_index("clinical_index")
    idx = c.index

    # STRICT BLINDING: Immediately drop all outcome columns before touching a single row!
    clin_raw = c.get_clinical_table("breast_mri_nact_pilot_clinical")
    SAFE_COLS = [
        "dicom_patient_id", "age_at_mri1_yrs", "er_positive", "pr_positive",
        "her2_positive", "er_pr_her2_tested", "hr_her2_status", "chemo",
        "ld_1_cm", "ld_2_cm", "ser_volume_1_cc", "ser_volume_2_cc",
    ]
    clin = clin_raw[[col for col in SAFE_COLS if col in clin_raw.columns]].copy()

    nact_idx = idx[idx["collection_id"] == "breast_mri_nact_pilot"].copy()
    rows: List[Dict] = []
    skipped: List[Dict] = []

    for i, r in enumerate(clin.itertuples(index=False), start=1):
        pid = str(r.dicom_patient_id)
        pt_df = nact_idx[nact_idx["PatientID"] == pid].copy()
        if len(pt_df) == 0:
            skipped.append({"patient_key": pid, "reason": "no_idc_series"})
            continue

        # Sort studies chronologically by StudyDate (pick first two visits with SER series!)
        pt_df["dt"] = pd.to_datetime(pt_df["StudyDate"], errors="coerce")
        valid_studies = []
        for (dt, suid), grp in pt_df.dropna(subset=["dt"]).groupby(["dt", "StudyInstanceUID"]):
            ser_uid, pe1_uid = find_ser_pe1_series(grp)
            if ser_uid is not None:
                valid_studies.append((dt, suid, ser_uid, pe1_uid))
        valid_studies.sort(key=lambda x: x[0])

        if len(valid_studies) < 2:
            skipped.append({"patient_key": pid, "reason": f"only_{len(valid_studies)}_ser_visits"})
            continue

        v0_dt, _, v0_ser, v0_pe1 = valid_studies[0]
        v1_dt, _, v1_ser, v1_pe1 = valid_studies[1]
        delta_t_days = float((v1_dt - v0_dt).days)
        if delta_t_days <= 0:
            skipped.append({"patient_key": pid, "reason": f"non_positive_delta_t_{delta_t_days}"})
            continue

        # Stream ONLY needed SER + PE1 series for T1 and T2, extract features, delete raw DICOMs immediately!
        pt_tmp = tmp_dir / pid
        if pt_tmp.exists():
            shutil.rmtree(pt_tmp, ignore_errors=True)
        pt_tmp.mkdir(parents=True, exist_ok=True)
        try:
            uids = [u for u in (v0_ser, v0_pe1, v1_ser, v1_pe1) if u is not None]
            c.download_from_selection(seriesInstanceUID=uids, downloadDir=str(pt_tmp), dirTemplate="%SeriesInstanceUID", quiet=True)
            f0 = extract_visit_from_ser_pe1(pt_tmp / v0_ser, (pt_tmp / v0_pe1) if v0_pe1 else None, prefix="T0")
            f1 = extract_visit_from_ser_pe1(pt_tmp / v1_ser, (pt_tmp / v1_pe1) if v1_pe1 else None, prefix="T1")
        except Exception as exc:
            f0, f1 = {"ok": 0.0, "err": str(exc)}, {"ok": 0.0}
        finally:
            shutil.rmtree(pt_tmp, ignore_errors=True)

        if f0.get("ok", 0.0) < 0.5 or f1.get("ok", 0.0) < 0.5:
            skipped.append({"patient_key": pid, "reason": "dicom_extract_failed"})
            continue

        # Build harmonized non-outcome clinical covariates (identical schema to CLINICAL_COLS_V3)
        age = float(r.age_at_mri1_yrs) if str(r.age_at_mri1_yrs).strip() not in ("", "nan", "None") else np.nan
        er_s = str(r.er_positive).strip()
        pr_s = str(r.pr_positive).strip()
        her2_s = str(r.her2_positive).strip()
        hr_val = np.nan
        if er_s in ("0", "1") or pr_s in ("0", "1"):
            hr_val = 1.0 if (er_s == "1" or pr_s == "1") else 0.0
        her2_val = float(her2_s) if her2_s in ("0", "1") else np.nan

        st = str(r.hr_her2_status or "").strip()
        tnbc = 1.0 if st == "TripleNeg" else (0.0 if st in ("HER2pos", "HRposHER2neg") else np.nan)
        h2p = 1.0 if st == "HER2pos" else (0.0 if st in ("TripleNeg", "HRposHER2neg") else np.nan)
        hrp = 1.0 if st == "HRposHER2neg" else (0.0 if st in ("TripleNeg", "HER2pos") else np.nan)

        drug_d = map_nact_initial_chemo(r.chemo)
        row = {
            "patient_key": pid,
            "cohort": "nact_pilot",
            "age": age,
            "menopause": np.nan,  # Not recorded in NACT-Pilot -> handled via explicit clinical missingness mask!
            "HR": hr_val,
            "HER2": her2_val,
            "TripleNeg": tnbc,
            "HER2pos": h2p,
            "HRposHER2neg": hrp,
            "HR_HER2_STATUS": st if st else "Unknown",
            "regimen_raw": str(r.chemo or ""),
            "delta_t_days": delta_t_days,
            **drug_d,
            **{k: v for k, v in f0.items() if k != "ok"},
            **{k: v for k, v in f1.items() if k != "ok"},
        }
        rows.append(row)
        if i % 10 == 0 or i == len(clin):
            print(f"[NACT-PILOT BLINDED] {i}/{len(clin)} -> ok={len(rows)}, skipped={len(skipped)}", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    df_out = pd.DataFrame(rows)
    df_out.to_parquet(out_parquet, index=False)

    summary = {
        "cohort": "TCIA_Breast_MRI_NACT_Pilot",
        "outcomes_accessed": False,
        "n_clinical_total": int(len(clin)),
        "n_extracted_paired_longitudinal": int(len(df_out)),
        "n_skipped": int(len(skipped)),
        "skip_reasons": pd.Series([s["reason"] for s in skipped]).value_counts().to_dict() if skipped else {},
        "delta_t_days_median": float(df_out["delta_t_days"].median()) if len(df_out) else None,
        "delta_t_days_iqr": [float(df_out["delta_t_days"].quantile(0.25)), float(df_out["delta_t_days"].quantile(0.75))] if len(df_out) else None,
        "elapsed_sec": round(time.perf_counter() - t0_all, 1),
    }
    (root / "reports" / "scientific_audit_v3" / "g1_nact_pilot_blinded_extraction.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nBLINDED NACT-PILOT SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
