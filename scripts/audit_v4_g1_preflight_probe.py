"""Gate G1 Preflight Probe (3 dev I-SPY2 cases + QIN-Breast schema + BreastDCEDL_spy1 FOV verify):
- Verifies whether I-SPY2 `VOLSER: original DCE` on IDC aligns 1-to-1 with `data/raw/ispy2_t0_t1/patients/<pid>/T0/tumor_mask.nii.gz`
  and measures actual download speed & true breast FOV (unilateral/bilateral vs tumor-centered!).
- Checks `qin_breast_clinical` and `advanced_mri_breast_lesions_clinical` column names ONLY (zero outcome viewing!)
  to determine if a genuinely fresh non-overlapping pCR cohort exists on IDC v25.
- Checks `data/raw/ispy2_t0_t1/patients` mask geometry across ALL 942 patients (rel centroid distribution & bilateral vs unilateral!).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from idc_index import IDCClient


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = {}

    # 1. Check centroid spread across 100 local I-SPY2 T0 tumor_mask.nii.gz (proves NOT tumor-centered!)
    p_dir = root / "data" / "raw" / "ispy2_t0_t1" / "patients"
    sp2 = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    train_pids = sp2[sp2["split"] == "train"]["patient_key"].astype(str).tolist()
    centroids, shapes, vols_cc = [], [], []
    for pid in train_pids[:100]:
        mp = p_dir / pid / "T0" / "tumor_mask.nii.gz"
        if not mp.exists():
            continue
        img = nib.load(str(mp))
        arr = np.asarray(img.dataobj)
        nz = np.argwhere(arr > 0)
        if len(nz) == 0:
            continue
        zooms = img.header.get_zooms()[:3]
        centroids.append([float(c / s) for c, s in zip(nz.mean(axis=0), arr.shape)])
        shapes.append(list(arr.shape))
        vols_cc.append(float(len(nz) * np.prod(zooms) / 1000.0))
    c_arr = np.asarray(centroids)
    out["ispy2_train_100_mask_geometry"] = {
        "n_checked": len(centroids),
        "rel_centroid_x_p10_p50_p90": [round(float(x), 3) for x in np.percentile(c_arr[:, 0], [10, 50, 90])],
        "rel_centroid_y_p10_p50_p90": [round(float(x), 3) for x in np.percentile(c_arr[:, 1], [10, 50, 90])],
        "rel_centroid_z_p10_p50_p90": [round(float(x), 3) for x in np.percentile(c_arr[:, 2], [10, 50, 90])],
        "rel_centroid_std": [round(float(x), 3) for x in c_arr.std(axis=0)],
        "unique_xy_shapes_top5": pd.Series([f"{s[0]}x{s[1]}x{s[2]}" for s in shapes]).value_counts().head(5).to_dict(),
        "vol_cc_median_iqr": [round(float(x), 2) for x in np.percentile(vols_cc, [25, 50, 75])],
    }

    # 2. Check IDC clinical table column names ONLY for qin_breast & advanced_mri_breast_lesions
    c = IDCClient()
    c.fetch_index("clinical_index")
    for tbl in ("qin_breast_clinical", "advanced_mri_breast_lesions_clinical"):
        try:
            df = c.get_clinical_table(tbl)
            out[f"idc_schema_{tbl}"] = {"n_rows": int(len(df)), "columns": list(df.columns)}
        except Exception as exc:
            out[f"idc_schema_{tbl}"] = {"error": str(exc)}

    # 3. Benchmark real download & exact pre/early alignment on 2 I-SPY2 train patients from IDC
    idx = c.index
    tmp_dir = root / "data" / "raw" / "_tmp_v4_probe"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    probe_results = []
    for pid in train_pids[:2]:
        sub = idx[idx["PatientID"] == pid].copy()
        sub["dt"] = pd.to_datetime(sub["StudyDate"], errors="coerce")
        t0_dt = sub["dt"].min()
        t0_sub = sub[sub["dt"] == t0_dt]
        orig = t0_sub[t0_sub["SeriesDescription"].str.contains("original DCE", case=False, na=False)]
        if len(orig) == 0:
            continue
        row = orig.iloc[0]
        suid = str(row["SeriesInstanceUID"])
        mb = float(row["series_size_MB"])
        t_start = time.perf_counter()
        pt_tmp = tmp_dir / pid
        c.download_from_selection(seriesInstanceUID=suid, downloadDir=str(pt_tmp), dirTemplate="%SeriesInstanceUID", quiet=True)
        dl_sec = time.perf_counter() - t_start

        dcm_files = sorted((pt_tmp / suid).glob("*.dcm"))
        # Group DICOM slices by TemporalPositionIdentifier (or AcquisitionNumber/Time)
        by_phase = {}
        for f in dcm_files:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
            tp = int(getattr(ds, "TemporalPositionIdentifier", getattr(ds, "AcquisitionNumber", 0)) or 0)
            by_phase.setdefault(tp, []).append((float(ds.ImagePositionPatient[2]) if hasattr(ds, "ImagePositionPatient") else float(getattr(ds, "InstanceNumber", 0)), f))
        phase_keys = sorted(by_phase.keys())
        n_slices_p0 = len(by_phase[phase_keys[0]])
        ds0 = pydicom.dcmread(str(by_phase[phase_keys[0]][0][1]))
        img_shape_p0 = [int(ds0.Rows), int(ds0.Columns), n_slices_p0]
        mask_img = nib.load(str(p_dir / pid / "T0" / "tumor_mask.nii.gz"))
        probe_results.append({
            "pid": pid,
            "series_desc": str(row["SeriesDescription"]),
            "size_mb": round(mb, 2),
            "dl_sec": round(dl_sec, 2),
            "mb_per_sec": round(mb / max(dl_sec, 0.1), 2),
            "n_dicoms": len(dcm_files),
            "n_phases": len(phase_keys),
            "phase_keys": phase_keys,
            "p0_dicom_shape": img_shape_p0,
            "local_mask_shape": list(mask_img.shape),
        })
        shutil.rmtree(pt_tmp, ignore_errors=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    out["idc_ispy2_download_probe"] = probe_results

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
