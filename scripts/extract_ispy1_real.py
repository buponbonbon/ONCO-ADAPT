"""Extract 3D PK-Habitat ROI tensors and native-resolution biophysical features for LOCKED EXTERNAL I-SPY1.

Strictly blind to outcomes: reads only NIfTI images/masks and phase indices (pre, post_early, post_late).
"""

from __future__ import annotations

import gzip
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.extract_pk_features import (
    compute_native_pk_habitat_features,
    crop_and_resize_3d_roi,
)


def load_nifti_from_zip_bytes(raw_bytes: bytes) -> tuple[np.ndarray, tuple[float, float, float]]:
    fh = nib.FileHolder(fileobj=gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)))
    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    arr = np.asarray(img.dataobj, dtype=np.float32)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return arr, zooms


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    zip_path = root / "data" / "raw" / "BreastDCEDL_spy1.zip"
    meta_path = root / "data" / "raw" / "BreastDCEDL_metadata_min_crop.csv"
    out_dir = root / "data" / "processed" / "ispy1_t0"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(meta_path)
    spy1 = meta[(meta["dataset"] == "spy1") & (meta["pCR"].notna())].copy()
    # Drop outcome column immediately to enforce blind preprocessing
    spy1 = spy1.drop(columns=["pCR"], errors="ignore")

    t0 = time.perf_counter()
    rows = []
    failed = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        name_set = set(zf.namelist())
        for idx, r in enumerate(spy1.itertuples(index=False), start=1):
            pid = str(r.pid)
            pre_idx = int(r.pre)
            early_idx = int(r.post_early)
            late_idx = int(r.post_late)

            f_pre = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq{pre_idx}.nii.gz"
            f_early = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq{early_idx}.nii.gz"
            f_late = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq{late_idx}.nii.gz"
            f_mask = f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"

            if not all(f in name_set for f in (f_pre, f_early, f_late, f_mask)):
                failed.append({"pid": pid, "reason": "missing_nifti_in_zip"})
                continue

            try:
                s_pre, zooms = load_nifti_from_zip_bytes(zf.read(f_pre))
                s_early, _ = load_nifti_from_zip_bytes(zf.read(f_early))
                s_late, _ = load_nifti_from_zip_bytes(zf.read(f_late))
                tmask, _ = load_nifti_from_zip_bytes(zf.read(f_mask))

                feats = compute_native_pk_habitat_features(s_pre, s_early, s_late, tmask, zooms)
                vol_f16, msk_u8 = crop_and_resize_3d_roi(s_pre, s_early, s_late, tmask, out_dhw=(24, 48, 48))

                np.savez_compressed(
                    out_dir / f"{pid}.npz",
                    vol=vol_f16,
                    mask=msk_u8,
                )
                row = {"patient_key": pid, "cohort": "spy1", "visit": "T0", **feats}
                rows.append(row)
            except Exception as exc:
                failed.append({"pid": pid, "reason": str(exc)})

            if idx % 40 == 0 or idx == len(spy1):
                print(f"[ISPY1] Processed {idx}/{len(spy1)} ({len(rows)} ok, {len(failed)} failed)", flush=True)

    feat_df = pd.DataFrame(rows)
    feat_path = root / "data" / "processed" / "ispy1_t0_pk_features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    summary = {
        "cohort": "spy1_external_locked",
        "total_expected": int(len(spy1)),
        "extracted_ok": int(len(rows)),
        "failed_count": int(len(failed)),
        "failed_samples": failed[:5],
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "feature_columns": int(len(feat_df.columns) - 3) if len(feat_df) else 0,
    }
    (root / "reports" / "g0_ispy1_extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
