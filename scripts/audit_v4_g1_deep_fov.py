"""Gate G1 Deep Full-FOV & Reference Mask Provenance Audit (Read-Only Inspection):
1. Check `data/raw/ispy2_t0_t1/patients/` and `BreastDCEDL_spy1.zip` exact volume geometry & FOV coverage.
2. Check NCI IDC v25 exact series structure, per-patient download size (MB), and SEG provenance for:
   - I-SPY2 + ACRIN-6698 (original DCE + VOLSER Analysis Mask vs full bilateral DCE)
   - I-SPY1 (full acquired DCE + SEG)
   - Duke NAT (full bilateral axial pre + post_1 + AIMI SEG)
   - Breast-MRI-NACT-Pilot (Dynamic-3dfgre raw DCE + SEG)
   - Check if `advanced_mri_breast_lesions` or `ispy1` has clinical pCR or expert STV tables in IDC v25.
"""

from __future__ import annotations

import gzip
import io
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from idc_index import IDCClient


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    report = {}

    # 1. Inspect data/raw/ispy2_t0_t1/patients (what is actually stored locally?)
    p_dir = raw / "ispy2_t0_t1" / "patients"
    sample_pt = sorted([d for d in p_dir.iterdir() if d.is_dir()])[0]
    sub_files = {}
    for f in sorted(sample_pt.rglob("*")):
        if f.is_file():
            rel = str(f.relative_to(sample_pt))
            if f.name.endswith(".json"):
                sub_files[rel] = json.loads(f.read_text(encoding="utf-8"))
            elif f.name.endswith(".nii.gz"):
                img = nib.load(str(f))
                arr = np.asarray(img.dataobj)
                nz = np.argwhere(arr > 0)
                sub_files[rel] = {
                    "shape": list(arr.shape),
                    "zooms": [round(float(z), 3) for z in img.header.get_zooms()[:3]],
                    "nonzero_voxels": int(len(nz)),
                    "rel_centroid": [round(float(c / s), 3) for c, s in zip(nz.mean(axis=0), arr.shape)] if len(nz) else None,
                }
            else:
                sub_files[rel] = {"bytes": f.stat().st_size}
    report["local_ispy2_sample_patient"] = {"patient": sample_pt.name, "files": sub_files}

    # Check if local ispy2_t0_t1 has full image NIfTIs or only masks/metadata
    all_nii = list(p_dir.rglob("*.nii.gz"))
    nii_names = pd.Series([f.name for f in all_nii]).value_counts().to_dict()
    report["local_ispy2_nii_counts"] = {str(k): int(v) for k, v in nii_names.items()}

    # 2. Inspect BreastDCEDL_spy1.zip image volume vs mask coverage (is it true full unilateral sagittal FOV?)
    with zipfile.ZipFile(raw / "BreastDCEDL_spy1.zip") as zf:
        img_names = sorted([n for n in zf.namelist() if n.endswith(".nii.gz") and "mask" not in n.lower()])
        msk_names = sorted([n for n in zf.namelist() if n.endswith(".nii.gz") and "mask" in n.lower()])
        spy1_check = []
        for m in msk_names[:8]:
            pid = Path(m).name.replace("_spy1_vis1_mask.nii.gz", "")
            phases = [n for n in img_names if pid in n]
            mb = gzip.decompress(zf.read(m))
            mfh = nib.FileHolder(fileobj=io.BytesIO(mb))
            mimg = nib.Nifti1Image.from_file_map({"header": mfh, "image": mfh})
            marr = np.asarray(mimg.dataobj)
            nz = np.argwhere(marr > 0)
            # Load pre-contrast image to check air/background vs breast tissue across FOV!
            p0 = sorted(phases)[0]
            pb = gzip.decompress(zf.read(p0))
            pfh = nib.FileHolder(fileobj=io.BytesIO(pb))
            pimg = nib.Nifti1Image.from_file_map({"header": pfh, "image": pfh})
            parr = np.asarray(pimg.dataobj)
            fg_frac = float((parr > np.percentile(parr, 20) * 1.1 + 1e-3).mean())
            zero_frac = float((parr <= 1e-3).mean())
            spy1_check.append({
                "pid": pid,
                "n_phases_in_zip": len(phases),
                "phase_names": [Path(x).name for x in sorted(phases)],
                "img_shape": list(parr.shape),
                "mask_shape": list(marr.shape),
                "img_min_p50_p99_max": [round(float(x), 1) for x in [parr.min(), np.median(parr), np.percentile(parr, 99), parr.max()]],
                "zero_voxel_frac": round(zero_frac, 3),
                "mask_rel_bbox_min": [round(float(a / s), 3) for a, s in zip(nz.min(axis=0), marr.shape)],
                "mask_rel_bbox_max": [round(float(a / s), 3) for a, s in zip(nz.max(axis=0), marr.shape)],
                "mask_rel_centroid": [round(float(a / s), 3) for a, s in zip(nz.mean(axis=0), marr.shape)],
            })
        report["spy1_zip_fov_audit"] = spy1_check

    # 3. Check NCI IDC v25 I-SPY2 + ACRIN-6698 baseline T0 original DCE + Analysis Mask sizes!
    c = IDCClient()
    idx = c.index
    c.fetch_index("clinical_index")
    clin_tables = sorted(c.indices_overview.keys()) if hasattr(c, "indices_overview") else []
    ct_df = c.clinical_index
    breast_ct = ct_df[ct_df["collection_id"].str.contains("spy|duke|breast|acrin|nact", case=False, na=False)][
        ["collection_id", "table_name"]
    ].drop_duplicates().to_dict(orient="records")
    report["idc_breast_clinical_tables"] = breast_ct

    sp2 = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_pids = set(sp2["patient_key"].astype(str))
    idc_i2 = idx[idx["PatientID"].isin(ispy2_pids)].copy()
    # Check VOLSER original DCE & Analysis Mask coverage at T0 (earliest study per patient!)
    idc_i2["dt"] = pd.to_datetime(idc_i2["StudyDate"], errors="coerce")
    t0_dates = idc_i2.dropna(subset=["dt"]).groupby("PatientID")["dt"].min().to_dict()
    idc_i2["is_t0"] = idc_i2.apply(lambda r: r["dt"] == t0_dates.get(r["PatientID"]), axis=1)
    t0_i2 = idc_i2[idc_i2["is_t0"]]

    volser_orig = t0_i2[t0_i2["SeriesDescription"].str.contains("original DCE", case=False, na=False)]
    volser_mask = t0_i2[t0_i2["SeriesDescription"].str.contains("Analysis Mask", case=False, na=False)]
    # Also check non-VOLSER raw full-FOV dynamic series at T0!
    non_volser_mr = t0_i2[(t0_i2["Modality"] == "MR") & (~t0_i2["SeriesDescription"].str.contains("VOLSER|LOC|T2|DWI|ADC|CALIB", case=False, na=False))]
    report["idc_ispy2_t0_audit"] = {
        "n_our_ispy2_splits": len(ispy2_pids),
        "n_matched_in_idc": int(idc_i2["PatientID"].nunique()),
        "volser_orig_dce_t0_patients": int(volser_orig["PatientID"].nunique()),
        "volser_orig_dce_t0_total_gb": round(float(volser_orig["series_size_MB"].sum()) / 1024.0, 2),
        "volser_orig_dce_median_mb": round(float(volser_orig["series_size_MB"].median()), 2) if len(volser_orig) else None,
        "volser_mask_t0_patients": int(volser_mask["PatientID"].nunique()),
        "volser_mask_t0_total_gb": round(float(volser_mask["series_size_MB"].sum()) / 1024.0, 2),
        "non_volser_mr_t0_patients": int(non_volser_mr["PatientID"].nunique()),
        "volser_desc_counts": volser_orig["SeriesDescription"].value_counts().head(5).to_dict(),
    }

    # Check Duke NAT 240 in IDC v25 (pre + post_1 + AIMI SEG total GB!)
    dk_sp = pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")
    dk_pids = set(dk_sp["patient_key"].astype(str))
    idc_dk = idx[idx["PatientID"].isin(dk_pids)].copy()
    dk_mr = idc_dk[idc_dk["Modality"] == "MR"]
    dk_seg = idc_dk[idc_dk["Modality"] == "SEG"]
    report["idc_duke_nat_240_audit"] = {
        "n_matched_in_idc": int(idc_dk["PatientID"].nunique()),
        "mr_total_gb_all_series": round(float(dk_mr["series_size_MB"].sum()) / 1024.0, 2),
        "seg_patients": int(dk_seg["PatientID"].nunique()),
        "seg_total_mb": round(float(dk_seg["series_size_MB"].sum()), 1),
        "top_mr_descs": dk_mr["SeriesDescription"].value_counts().head(10).to_dict(),
    }

    # Check I-SPY1 158 in IDC v25 (raw DCE + SEG)
    i1_sp = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    i1_pids = set(i1_sp["patient_key"].astype(str))
    idc_i1 = idx[idx["PatientID"].isin(i1_pids)].copy()
    report["idc_ispy1_158_audit"] = {
        "n_matched_in_idc": int(idc_i1["PatientID"].nunique()),
        "total_gb": round(float(idc_i1["series_size_MB"].sum()) / 1024.0, 2),
        "seg_descs": idc_i1[idc_i1["Modality"] == "SEG"]["SeriesDescription"].value_counts().head(8).to_dict(),
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
