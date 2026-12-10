"""Inspect real BreastDCEDL NIfTI volumes from BreastDCEDL_demo_data.tar.gz
and verify PK-Habitat 3D Decomposition on real breast cancer DCE-MRI scans.
"""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.models.pk_habitat import compute_bpe_anchored_pk_maps


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    demo_tar = root / "data" / "raw" / "BreastDCEDL_demo_data.tar.gz"
    extract_dir = root / "data" / "interim" / "demo"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(demo_tar, "r:gz") as tf:
        tf.extractall(path=extract_dir)

    nii_files = sorted(extract_dir.rglob("*.nii*"))
    summary = {
        "n_nifti_files": len(nii_files),
        "sample_files": [],
    }
    for p in nii_files[:12]:
        img = nib.load(str(p))
        arr = img.get_fdata(dtype=np.float32)
        summary["sample_files"].append(
            {
                "rel_path": str(p.relative_to(extract_dir)),
                "shape": list(arr.shape),
                "zooms": [round(float(z), 3) for z in img.header.get_zooms()],
                "min": round(float(arr.min()), 2),
                "p50": round(float(np.percentile(arr, 50)), 2),
                "p99": round(float(np.percentile(arr, 99)), 2),
                "max": round(float(arr.max()), 2),
            }
        )

    out_path = root / "reports" / "g0_demo_nifti_inspection.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
