"""Gate G0/G1 Forensic Data & Full-FOV Audit:
1. Inspect local archives (`data/raw/ispy2_t0_t1`, `data/raw/BreastDCEDL_spy1.zip`, `data/raw/ispy1_idc_sr`)
   for true acquired FOV vs target-centered MinCrop!
2. Inspect NCI IDC v25 collections for full-FOV pre/early DCE-MRI series and expert STV vs FTV SEG/RTSTRUCT masks
   across I-SPY2, I-SPY1, Duke, NACT-Pilot, and any other breast MRI collections in IDC!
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


def inspect_local_raw(root: Path) -> dict:
    raw = root / "data" / "raw"
    out = {}

    # 1. Inspect data/raw/ispy2_t0_t1/patients
    p_dir = raw / "ispy2_t0_t1" / "patients"
    if p_dir.exists():
        pts = sorted([d for d in p_dir.iterdir() if d.is_dir()])
        sample_info = []
        for d in pts[:5]:
            files = sorted([f.name for f in d.rglob("*") if f.is_file()])
            sample_info.append({"dir": d.name, "n_files": len(files), "sample_files": files[:8]})
        out["ispy2_t0_t1_local"] = {"n_patient_dirs": len(pts), "samples": sample_info}

    # 2. Inspect BreastDCEDL_spy1.zip (are volumes full acquired FOV or target-centered MinCrop?)
    z_path = raw / "BreastDCEDL_spy1.zip"
    if z_path.exists():
        with zipfile.ZipFile(z_path) as zf:
            names = zf.namelist()
            nii_imgs = [n for n in names if n.endswith(".nii.gz") and "mask" not in n.lower()]
            nii_msks = [n for n in names if n.endswith(".nii.gz") and "mask" in n.lower()]
            samples = []
            for mname in nii_msks[:5]:
                raw_b = gzip.decompress(zf.read(mname))
                fh = nib.FileHolder(fileobj=io.BytesIO(raw_b))
                img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
                arr = np.asarray(img.dataobj)
                nz = np.argwhere(arr > 0)
                bbox_min = nz.min(axis=0).tolist() if len(nz) else None
                bbox_max = nz.max(axis=0).tolist() if len(nz) else None
                centroid = nz.mean(axis=0).tolist() if len(nz) else None
                rel_center = [round(c / s, 3) for c, s in zip(centroid, arr.shape)] if centroid else None
                samples.append({
                    "name": mname,
                    "shape": list(arr.shape),
                    "zooms": [round(float(z), 3) for z in img.header.get_zooms()[:3]],
                    "bbox_min": bbox_min,
                    "bbox_max": bbox_max,
                    "rel_centroid": rel_center,
                })
            out["breastdcedl_spy1_zip"] = {
                "n_entries": len(names),
                "n_img_nii": len(nii_imgs),
                "n_mask_nii": len(nii_msks),
                "sample_masks": samples,
            }

    # 3. Inspect BreastDCEDL_metadata_min_crop.csv (check sraw/eraw/scol/ecol vs n_xy/n_z!)
    meta_csv = raw / "BreastDCEDL_metadata_min_crop.csv"
    if meta_csv.exists():
        df = pd.read_csv(meta_csv)
        by_ds = {}
        for ds, g in df.groupby("dataset"):
            cx = ((g["sraw"] + g["eraw"]) / 2.0 / g["n_xy"].clip(lower=1)).describe().to_dict()
            cy = ((g["scol"] + g["ecol"]) / 2.0 / g["n_xy"].clip(lower=1)).describe().to_dict()
            by_ds[str(ds)] = {
                "n": int(len(g)),
                "n_xy_median": float(g["n_xy"].median()),
                "n_z_median": float(g["n_z"].median()),
                "rel_row_center_iqr": [round(cx["25%"], 3), round(cx["50%"], 3), round(cx["75%"], 3)],
                "rel_col_center_iqr": [round(cy["25%"], 3), round(cy["50%"], 3), round(cy["75%"], 3)],
            }
        out["breastdcedl_metadata_min_crop"] = by_ds

    return out


def inspect_idc_breast_collections() -> dict:
    c = IDCClient()
    idx = c.index
    # Find ALL breast MRI collections in NCI IDC v25
    mr_idx = idx[idx["Modality"].isin(["MR", "SEG", "RTSTRUCT", "SR"])]
    colls = sorted(mr_idx["collection_id"].dropna().unique().tolist())
    breast_colls = [k for k in colls if any(tok in k.lower() for tok in ("breast", "ispy", "spy", "duke", "nact", "mama", "acrin", "tcga_brca"))]
    summary = {}
    for cid in breast_colls:
        sub = idx[idx["collection_id"] == cid]
        mods = sub["Modality"].value_counts().to_dict()
        # Check analysis results / SEG descriptions
        segs = sub[sub["Modality"].isin(["SEG", "RTSTRUCT"])]
        seg_desc = segs["SeriesDescription"].value_counts().head(8).to_dict() if len(segs) else {}
        seg_pts = int(segs["PatientID"].nunique()) if len(segs) else 0
        mr_sub = sub[sub["Modality"] == "MR"]
        mr_desc = mr_sub["SeriesDescription"].value_counts().head(8).to_dict() if len(mr_sub) else {}
        summary[cid] = {
            "n_patients": int(sub["PatientID"].nunique()),
            "n_series": int(len(sub)),
            "total_gb": round(float(sub["series_size_MB"].sum()) / 1024.0, 2),
            "modalities": {str(k): int(v) for k, v in mods.items()},
            "seg_patients": seg_pts,
            "top_seg_desc": {str(k): int(v) for k, v in seg_desc.items()},
            "top_mr_desc": {str(k): int(v) for k, v in mr_desc.items()},
        }
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res = {
        "local_raw": inspect_local_raw(root),
        "idc_v25_breast_collections": inspect_idc_breast_collections(),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
