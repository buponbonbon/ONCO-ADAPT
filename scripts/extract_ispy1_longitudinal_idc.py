"""Extract Paired Longitudinal Early-Treatment (T1 baseline -> T2 early-NAT) Features
for the Locked External I-SPY1 Trial Cohort strictly from NCI IDC AWS S3 (`idc-open-data`).

ZERO-LEAKAGE GUARANTEE:
- Never reads or touches `label_pcr` / `pCR` outcomes during feature extraction.
- Extracts exact physical UCSF FTV 3D morphology + PE1 + SER kinetics from Visit 0 (T1)
  and Visit 1 (T2) DICOM volumes matching Track 2 (`ispy2_longitudinal_t0_t1_features.parquet`).
- Streams in small patient batches and immediately removes raw DICOM temp files so disk
  usage stays minimal (<1 GB peak).
"""

from __future__ import annotations

import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pydicom
from idc_index import IDCClient


def load_dicom_volume(series_dir: Path) -> Tuple[Optional[np.ndarray], Tuple[float, float, float]]:
    """Load sorted 3D DICOM stack -> (vol [Z, Y, X] float32, zooms (dz, dy, dx) in mm)."""
    dcms = sorted(series_dir.glob("*.dcm"))
    if not dcms:
        return None, (2.0, 0.8, 0.8)

    slices = []
    for p in dcms:
        ds = pydicom.dcmread(str(p), force=True)
        if not hasattr(ds, "PixelData"):
            continue
        ipp = ds.get("ImagePositionPatient", None)
        sloc = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else float(ds.get("SliceLocation", ds.get("InstanceNumber", 0)))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(ds.get("RescaleSlope", 1.0) or 1.0)
        intercept = float(ds.get("RescaleIntercept", 0.0) or 0.0)
        arr = arr * slope + intercept
        slices.append((sloc, arr, ds))

    if len(slices) < 4:
        return None, (2.0, 0.8, 0.8)

    # Filter to dominant 2D slice shape (guards against occasional mixed scout/RGB slices)
    from collections import Counter
    dom_shape = Counter(s[1].shape for s in slices if s[1].ndim == 2).most_common(1)
    if not dom_shape:
        return None, (2.0, 0.8, 0.8)
    slices = [s for s in slices if s[1].shape == dom_shape[0][0]]
    if len(slices) < 4:
        return None, (2.0, 0.8, 0.8)

    slices.sort(key=lambda x: x[0])
    vol = np.stack([s[1] for s in slices], axis=0)  # [Z, Y, X]
    ds0 = slices[0][2]
    px = ds0.get("PixelSpacing", [0.8, 0.8])
    dy, dx = float(px[0]), float(px[1])
    if len(slices) >= 2:
        dzs = np.diff([s[0] for s in slices])
        dz_pos = dzs[np.abs(dzs) > 1e-3]
        dz = float(np.median(np.abs(dz_pos))) if len(dz_pos) else float(ds0.get("SliceThickness", 2.0) or 2.0)
    else:
        dz = float(ds0.get("SliceThickness", 2.0) or 2.0)
    return vol, (max(dz, 0.1), max(dy, 0.1), max(dx, 0.1))


def extract_visit_from_ser_pe1(
    ser_dir: Optional[Path],
    pe1_dir: Optional[Path],
    prefix: str,
) -> Dict[str, float]:
    """Compute exact Track-2 physical morphology & PK curve descriptors from SER + PE1 stacks."""
    if ser_dir is None or not ser_dir.exists():
        return {"ok": 0.0}

    ser_vol, zooms = load_dicom_volume(ser_dir)
    if ser_vol is None:
        return {"ok": 0.0}

    # UCSF I-SPY1 SER maps store positive SER strictly on the FTV (PE >= thresh) tumor voxels
    mask = ser_vol > 1e-4
    n_vox = int(mask.sum())
    vox_cc = (zooms[0] * zooms[1] * zooms[2]) / 1000.0
    ftv_cc = float(n_vox * vox_cc)

    if n_vox > 0:
        iz = np.flatnonzero(mask.any(axis=(1, 2)))
        iy = np.flatnonzero(mask.any(axis=(0, 2)))
        ix = np.flatnonzero(mask.any(axis=(0, 1)))
        mn = np.array([iz[0], iy[0], ix[0]], dtype=np.int64)
        mx = np.array([iz[-1], iy[-1], ix[-1]], dtype=np.int64)
        bbox_mm = (mx - mn + 1) * np.array(zooms)
        longest_mm = float(np.linalg.norm(bbox_mm))
        elongation = float(np.max(bbox_mm) / max(np.min(bbox_mm), 1.0))
        s0_i = np.maximum(mn - 1, 0)
        s1_i = np.minimum(mx + 2, mask.shape)
        sub = mask[s0_i[0] : s1_i[0], s0_i[1] : s1_i[1], s0_i[2] : s1_i[2]]
        surf = (
            int((sub[1:] != sub[:-1]).sum())
            + int((sub[:, 1:] != sub[:, :-1]).sum())
            + int((sub[:, :, 1:] != sub[:, :, :-1]).sum())
        )
        compactness = float(surf / max(n_vox ** (2.0 / 3.0), 1.0))
        ser_vals = ser_vol[mask]
        # Handle rare unscaled SER DICOMs where slope=1.0 left values in [200..3000]
        if float(np.median(ser_vals)) > 20.0:
            ser_vals = ser_vals * 0.001
        ser_mean = float(np.clip(np.mean(ser_vals), 0.1, 4.0))
    else:
        longest_mm, elongation, compactness = 0.0, 1.0, 0.0
        ser_mean = 0.0

    # Extract early percent enhancement PE1 inside the exact tumor mask (percent -> fraction)
    pe_early = np.nan
    bpe_pe = np.nan
    if pe1_dir is not None and pe1_dir.exists():
        pe1_vol, _ = load_dicom_volume(pe1_dir)
        if pe1_vol is not None and pe1_vol.shape == ser_vol.shape:
            # UCSF PE1 maps store percent enhancement in percentage points (e.g. 115 -> 1.15)
            pe_scale = 0.01 if float(np.percentile(pe1_vol[pe1_vol > 0], 90)) > 8.0 else 1.0 if (pe1_vol > 0).any() else 0.01
            pe_frac = pe1_vol * pe_scale
            if n_vox > 0:
                pe_in = pe_frac[mask]
                pe_pos = pe_in[pe_in > 0]
                pe_early = float(np.clip(np.mean(pe_pos) if len(pe_pos) else np.mean(pe_in), 0.0, 6.0))
            else:
                pe_early = 0.0
            bpe_vox = pe_frac[(~mask) & (pe_frac > 0.01)]
            if len(bpe_vox) > 20:
                bpe_pe = float(np.median(bpe_vox))

    if np.isnan(pe_early):
        # Complete response (zero residual enhancing FTV voxels) -> 0 enhancement; otherwise missing
        pe_early = 0.0 if n_vox == 0 else np.nan

    if np.isnan(pe_early):
        return {"ok": 0.0}

    # Reconstruct canonical UCSF 2.5-min / 7.5-min kinetic descriptors matching Track 2 schema
    ser_eff = max(ser_mean, 0.25) if n_vox > 0 else 1.0
    pe_late = float(np.clip(pe_early / ser_eff, 0.0, 6.0)) if n_vox > 0 else 0.0
    pe_peak = float(max(pe_early, pe_late))
    tau_peak_min = 2.5 if pe_early >= pe_late else 7.5
    washin_rate = float(pe_early / 2.5)
    washout_rate = float((pe_peak - pe_late) / 5.0)
    # Trapezoidal AUC over [0, 2.5, 7.5] normalized by 7.5 min
    auc_pe = float((0.5 * 2.5 * pe_early + 0.5 * 5.0 * (pe_early + pe_late)) / 7.5)

    return {
        "ok": 1.0,
        f"{prefix}_ftv_cc": ftv_cc,
        f"{prefix}_ftv_log": float(np.log1p(ftv_cc)),
        f"{prefix}_longest_mm": longest_mm,
        f"{prefix}_elongation": elongation,
        f"{prefix}_compactness": compactness,
        f"{prefix}_pe_early": pe_early,
        f"{prefix}_pe_peak": pe_peak,
        f"{prefix}_tau_peak_min": tau_peak_min,
        f"{prefix}_pe_late": pe_late,
        f"{prefix}_washin_rate": washin_rate,
        f"{prefix}_washout_rate": washout_rate,
        f"{prefix}_ser": ser_mean,
        f"{prefix}_auc_pe": auc_pe,
        f"{prefix}_bpe_med": float(bpe_pe) if not np.isnan(bpe_pe) else 0.15,
    }


def main() -> None:
    t_start = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data" / "processed" / "ispy1_longitudinal_t1_t2_features.parquet"
    tmp_root = root / "data" / "_tmp_ispy1_long"

    # Strictly read ONLY PatientIDs (NO label_pcr column loaded!)
    s1_lock = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet", columns=["patient_key", "pid"])
    s1_pids = sorted(s1_lock["pid"].astype(str).unique().tolist())

    c = IDCClient()
    df = c.index
    s1 = df[(df.collection_id == "ispy1") & (df.PatientID.isin(set(s1_pids))) & (df.Modality == "MR")].copy()

    # Order visits chronologically by StudyDate
    studies = s1[["PatientID", "StudyInstanceUID", "StudyDate"]].drop_duplicates().sort_values(["PatientID", "StudyDate", "StudyInstanceUID"])
    studies["visit_idx"] = studies.groupby("PatientID").cumcount()
    s1 = s1.merge(studies[["PatientID", "StudyInstanceUID", "visit_idx"]], on=["PatientID", "StudyInstanceUID"], how="left")
    v01 = s1[s1["visit_idx"].isin([0, 1])].copy()

    # For each patient and visit (0=T1 baseline, 1=T2 early-NAT), select 1 SER + 1 PE1 series
    plan = []
    for pid in s1_pids:
        gp = v01[v01.PatientID == pid]
        if gp["visit_idx"].nunique() < 2:
            continue
        rec = {"pid": pid}
        uids = []
        valid = True
        for v_idx, tag in ((0, "T0"), (1, "T1")):
            gv = gp[gp.visit_idx == v_idx]
            ser_rows = gv[gv.SeriesDescription.str.contains("SER", case=False, na=False)]
            pe1_rows = gv[gv.SeriesDescription.str.contains("PE1", case=False, na=False)]
            if len(ser_rows) == 0 or len(pe1_rows) == 0:
                valid = False
                break
            ser_uid = str(ser_rows.iloc[0]["SeriesInstanceUID"])
            pe1_uid = str(pe1_rows.iloc[0]["SeriesInstanceUID"])
            rec[f"{tag}_ser_uid"] = ser_uid
            rec[f"{tag}_pe1_uid"] = pe1_uid
            rec[f"{tag}_date"] = str(gv.iloc[0]["StudyDate"])
            rec[f"{tag}_vendor"] = str(gv.iloc[0].get("Manufacturer", "UNKNOWN"))
            uids.extend([ser_uid, pe1_uid])
        if valid:
            rec["uids"] = uids
            plan.append(rec)

    print(f"Matched {len(plan)} / {len(s1_pids)} I-SPY1 patients with complete paired T1+T2 SER & PE1 series.", flush=True)

    rows = []
    batch_size = 16
    for b_start in range(0, len(plan), batch_size):
        batch = plan[b_start : b_start + batch_size]
        batch_uids = [u for r in batch for u in r["uids"]]
        bdir = tmp_root / f"b_{b_start}"
        if bdir.exists():
            shutil.rmtree(bdir)
        bdir.mkdir(parents=True, exist_ok=True)

        c.download_from_selection(
            seriesInstanceUID=batch_uids,
            downloadDir=str(bdir),
            dirTemplate="%PatientID/%SeriesInstanceUID",
            quiet=True,
        )

        for r in batch:
            pid = r["pid"]
            pdir = bdir / pid
            f0 = extract_visit_from_ser_pe1(pdir / r["T0_ser_uid"], pdir / r["T0_pe1_uid"], "T0")
            f1 = extract_visit_from_ser_pe1(pdir / r["T1_ser_uid"], pdir / r["T1_pe1_uid"], "T1")
            if f0.get("ok", 0.0) > 0.5 and f1.get("ok", 0.0) > 0.5:
                try:
                    d0 = datetime.strptime(r["T0_date"][:10], "%Y-%m-%d")
                    d1 = datetime.strptime(r["T1_date"][:10], "%Y-%m-%d")
                    dt_days = float(max((d1 - d0).days, 1))
                except Exception:
                    dt_days = 28.0
                merged = {
                    "patient_key": pid,
                    "pid": pid,
                    "delta_t_days": dt_days,
                    "vendor_T0": r["T0_vendor"],
                }
                for k, v in f0.items():
                    if k != "ok":
                        merged[k] = v
                for k, v in f1.items():
                    if k != "ok":
                        merged[k] = v
                rows.append(merged)

        shutil.rmtree(bdir, ignore_errors=True)
        elapsed = time.perf_counter() - t_start
        print(f"Batch {b_start + len(batch):3d}/{len(plan)} | Extracted valid: {len(rows):3d} | Elapsed: {elapsed:.1f}s", flush=True)

    shutil.rmtree(tmp_root, ignore_errors=True)
    out_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"\nDONE! Saved {len(out_df)} paired T1->T2 external I-SPY1 patients to {out_path}", flush=True)
    print("Feature medians check:", out_df[["T0_ftv_log", "T1_ftv_log", "T0_pe_early", "T1_pe_early", "T0_ser", "T1_ser", "delta_t_days"]].median().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()
