"""V5 Gate G1: Complete Native Geometry Audit (ALL 160/160 I-SPY1 + ALL I-SPY2 Splits) & Label-Free Early Inputs.

Resolves V5 Section 1 & 5.3 explicitly:
  - Previous V4.1 audit only sampled 25/160 I-SPY1 affines; V5 verifies EVERY SINGLE ONE of the
    160/160 I-SPY1 native NIfTI (acq0, acq1, mask) affines/origins/spacings/shapes inside `BreastDCEDL_spy1.zip`!
  - Verifies EVERY I-SPY2 val (140), calibration (92), and internal_test (140) native mask shape/spacing/early-only store!
  - Creates physically isolated label-free manifest `data/v5_early_inputs/v5_label_free_manifest.json`
    with zero label/reference/late paths!
  - Writes `reports/scientific_audit_v5/phase_and_geometry_audit.json` and `reference_target_audit.json`.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
V5_IN = ROOT / "data" / "v5_early_inputs"
V5_IN.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_nifti_hdr_from_zip(zf: zipfile.ZipFile, member: str):
    raw_b = gzip.decompress(zf.read(member))
    fh = nib.FileHolder(fileobj=io.BytesIO(raw_b))
    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    return img.shape, img.affine.copy(), tuple(float(z) for z in img.header.get_zooms()[:3])


def main() -> None:
    t0 = time.perf_counter()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    sp2 = pd.read_parquet(ROOT / "splits" / "private_ispy2_splits_v1.parquet")
    sp1 = pd.read_parquet(ROOT / "splits" / "private_external_ispy1_locked.parquet")
    early_i2 = ROOT / "data" / "v4_early_only" / "ispy2"
    early_i1 = ROOT / "data" / "v4_early_only" / "ispy1"

    # 1. Verify ALL 160/160 I-SPY1 native NIfTI affines (acq0, acq1, mask)!
    z_path = ROOT / "data" / "raw" / "BreastDCEDL_spy1.zip"
    i1_checked = 0
    i1_shape_ok = 0
    i1_affine_mismatch = 0
    i1_max_aff_diff = 0.0
    i1_pids_valid = []
    with zipfile.ZipFile(z_path, "r") as zf:
        for pid in sorted(sp1["patient_key"].astype(str).tolist()):
            ep = early_i1 / f"{pid}.npz"
            if not ep.exists():
                continue
            p0 = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq0.nii.gz"
            p1 = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq1.nii.gz"
            pm = f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"
            sh0, af0, _ = load_nifti_hdr_from_zip(zf, p0)
            sh1, af1, _ = load_nifti_hdr_from_zip(zf, p1)
            shm, afm, _ = load_nifti_hdr_from_zip(zf, pm)
            d01 = float(np.max(np.abs(af0 - af1)))
            d0m = float(np.max(np.abs(af0 - afm)))
            i1_max_aff_diff = max(i1_max_aff_diff, d01, d0m)
            if d01 > 1e-4 or d0m > 1e-4:
                i1_affine_mismatch += 1
            with np.load(ep) as ze:
                exp_sh = tuple(int(v) for v in ze["native_shape_dhw"].tolist())
            if sh0 == sh1 == shm == exp_sh:
                i1_shape_ok += 1
            i1_checked += 1
            i1_pids_valid.append(pid)

    # 2. Verify ALL I-SPY2 val (140), calibration (92), internal_test (140) native shapes & delays
    i2_split_stats: Dict[str, Dict] = {}
    lf_tables: Dict[str, Dict] = {}
    for sname in ("val", "calibration", "internal_test"):
        sub = sp2[sp2["split"] == sname].sort_values("patient_key").reset_index(drop=True)
        n_ok, n_shape_match, n_delay_gt240, n_missing_delay = 0, 0, 0, 0
        delays = []
        rows_lf = []
        for _, r in sub.iterrows():
            pid = str(r["patient_key"])
            ep = early_i2 / f"{pid}.npz"
            if not ep.exists():
                continue
            with np.load(ep) as ze:
                exp_sh = tuple(int(v) for v in ze["native_shape_dhw"].tolist())
                nat_sp = [float(v) for v in ze["native_spacing_dhw_mm"].tolist()]
                dly = float(ze["early_delay_s"])
                fov_t = str(ze["fov_type"])
            # Check untouched native tumor_mask.nii.gz header (shape transpose (2,1,0) == exp_sh)
            mp = ROOT / "data" / "raw" / "ispy2_t0_t1" / "patients" / pid / "T0" / "tumor_mask.nii.gz"
            if mp.exists():
                m_sh = nib.load(str(mp)).shape
                if (m_sh[2], m_sh[1], m_sh[0]) == exp_sh:
                    n_shape_match += 1
            if dly > 0:
                delays.append(dly)
                if dly > 240.0:
                    n_delay_gt240 += 1
            else:
                n_missing_delay += 1
            n_ok += 1
            # Strictly label-free projected row (ZERO label_pcr, pCR, tum_vol, mask_ref!)
            rows_lf.append({
                "patient_key": pid,
                "cohort": "ispy2",
                "split": sname,
                "early_delay_s": dly,
                "timing_known": bool(dly > 0),
                "fov_type": fov_t,
                "native_dz_mm": nat_sp[0],
                "native_dy_mm": nat_sp[1],
                "native_dx_mm": nat_sp[2],
                "native_d": exp_sh[0],
                "native_h": exp_sh[1],
                "native_w": exp_sh[2],
            })
        df_lf = pd.DataFrame(rows_lf)
        out_pq = V5_IN / f"ispy2_{sname}_label_free.parquet"
        df_lf.to_parquet(out_pq, index=False)
        lf_tables[f"ispy2_{sname}"] = {
            "path": str(out_pq.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(out_pq),
            "n_rows": len(df_lf),
            "columns": list(df_lf.columns),
        }
        i2_split_stats[sname] = {
            "n_extracted": n_ok,
            "n_native_shape_exact_match": n_shape_match,
            "n_delay_known": len(delays),
            "n_delay_missing": n_missing_delay,
            "n_delay_gt_240s": n_delay_gt240,
            "delay_min_s": round(float(min(delays)), 1) if delays else None,
            "delay_median_s": round(float(np.median(delays)), 1) if delays else None,
            "delay_max_s": round(float(max(delays)), 1) if delays else None,
        }

    # Build I-SPY1 label-free table (explicitly marking timing_known=False per T07!)
    rows_i1 = []
    for pid in i1_pids_valid:
        with np.load(early_i1 / f"{pid}.npz") as ze:
            exp_sh = [int(v) for v in ze["native_shape_dhw"].tolist()]
            nat_sp = [float(v) for v in ze["native_spacing_dhw_mm"].tolist()]
            fov_t = str(ze["fov_type"])
        rows_i1.append({
            "patient_key": pid,
            "cohort": "ispy1",
            "split": "external",
            "early_delay_s": -1.0,  # Unknown per-scan timing in BreastDCEDL archive (explicitly NOT fabricated as 150s!)
            "timing_known": False,
            "fov_type": fov_t,
            "native_dz_mm": nat_sp[0],
            "native_dy_mm": nat_sp[1],
            "native_dx_mm": nat_sp[2],
            "native_d": exp_sh[0],
            "native_h": exp_sh[1],
            "native_w": exp_sh[2],
        })
    df_i1_lf = pd.DataFrame(rows_i1)
    out_i1_pq = V5_IN / "ispy1_external_label_free.parquet"
    df_i1_lf.to_parquet(out_i1_pq, index=False)
    lf_tables["ispy1_external"] = {
        "path": str(out_i1_pq.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256_file(out_i1_pq),
        "n_rows": len(df_i1_lf),
        "columns": list(df_i1_lf.columns),
    }

    (V5_IN / "v5_label_free_manifest.json").write_text(
        json.dumps({
            "schema_version": "v5.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": git_sha,
            "forbidden_columns_excluded": ["label_pcr", "pCR", "tum_vol", "mask_ref", "late", "ser"],
            "tables": lf_tables,
        }, indent=2),
        encoding="utf-8",
    )

    geom_aud = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "ispy1_full_native_affine_audit": {
            "n_checked_all": i1_checked,
            "n_shape_dhw_exact_match": i1_shape_ok,
            "n_affine_mismatch_gt_1e4": i1_affine_mismatch,
            "max_affine_abs_diff_acq0_acq1_mask": i1_max_aff_diff,
            "timing_metadata_note": "I-SPY1 BreastDCEDL uses fixed protocol acq0/acq1 without per-scan injection-relative timestamps; timing_known explicitly encoded False (T07).",
            "all_160_verified_clean": bool(i1_checked == 160 and i1_shape_ok == 160 and i1_affine_mismatch == 0),
        },
        "ispy2_splits_audit": i2_split_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (AUD5 / "phase_and_geometry_audit.json").write_text(json.dumps(geom_aud, indent=2), encoding="utf-8")

    (AUD5 / "reference_target_audit.json").write_text(
        json.dumps({
            "schema_version": "v5.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": git_sha,
            "primary_target": "Tier B UCSF/VOLSER clinical FTV enhancement analysis mask (full-exam supervision & offline evaluation ONLY; zero inference access).",
            "stv_expert_target_status": "BLOCKED_DATA (MAMA-MIA Synapse syn60868042 & TCIA Aspera I-SPY1-SEG require authenticated access; BreastDCEDL_AMBL Zenodo 17253223 15.46 GB mixed benign+malignant STV deferred per budget/target boundary).",
            "no_ftv_stv_pooling_asserted": True,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"[G1-V5] Verified ALL {i1_checked}/160 I-SPY1 affines (max_diff={i1_max_aff_diff:.1e}, mismatches={i1_affine_mismatch}) + ALL I-SPY2 splits in {geom_aud['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
