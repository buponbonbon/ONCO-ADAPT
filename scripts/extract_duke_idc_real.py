"""Stream-Extract 3rd Independent External Cohort: Duke-Breast-Cancer-MRI (NAT pCR, N<=262 with AIMI Tumor SEG)
strictly from NCI IDC AWS S3 (`idc-open-data`).

ZERO-LEAKAGE GUARANTEE:
- Never reads or touches `label_pcr` / `pCR` outcomes during extraction.
- Uses the EXACT same `compute_native_pk_habitat_features` and `crop_and_resize_3d_roi`
  functions as I-SPY2 and I-SPY1 (strictly per-patient BPE-anchored normalization).
- Deletes raw DICOM temp folders immediately after each batch (peak disk < 3 GB).
- Supports automatic resume from existing extracted `.npz` & partial parquet checkpoints.
"""

from __future__ import annotations

import concurrent.futures
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pydicom
from idc_index import IDCClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.extract_pk_features import (
    compute_native_pk_habitat_features,
    crop_and_resize_3d_roi,
)


def load_mr_stack_with_z(series_dir: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Tuple[float, float, float]]:
    """Load 3D DICOM MR series sorted by IPP-z -> (vol [Z, Y, X], z_coords [Z], (dx, dy, dz))."""
    dcms = sorted(series_dir.glob("*.dcm"))
    if len(dcms) < 8:
        return None, None, (0.8, 0.8, 1.1)

    slices = []
    for p in dcms:
        ds = pydicom.dcmread(str(p), force=True)
        if not hasattr(ds, "PixelData"):
            continue
        ipp = ds.get("ImagePositionPatient", None)
        z = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else float(ds.get("SliceLocation", ds.get("InstanceNumber", 0)))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(ds.get("RescaleSlope", 1.0) or 1.0)
        intercept = float(ds.get("RescaleIntercept", 0.0) or 0.0)
        slices.append((z, arr * slope + intercept, ds))

    if len(slices) < 8:
        return None, None, (0.8, 0.8, 1.1)

    slices.sort(key=lambda x: x[0])
    z_coords = np.array([s[0] for s in slices], dtype=np.float64)
    vol = np.stack([s[1] for s in slices], axis=0)  # [Z, Y, X]
    ds0 = slices[0][2]
    px = ds0.get("PixelSpacing", [0.8, 0.8])
    dy, dx = float(px[0]), float(px[1])
    dzs = np.diff(z_coords)
    dz_pos = dzs[np.abs(dzs) > 1e-3]
    dz = float(np.median(np.abs(dz_pos))) if len(dz_pos) else float(ds0.get("SliceThickness", 1.1) or 1.1)
    return vol, z_coords, (max(dx, 0.1), max(dy, 0.1), max(dz, 0.1))


def load_aimi_tumor_mask(seg_dir: Path, z_coords: np.ndarray, hw_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """Load AIMI DICOM SEG strictly selecting the Mass/Tumor segment aligned to MR z_coords."""
    dcms = sorted(seg_dir.glob("*.dcm"))
    if not dcms:
        return None
    ds = pydicom.dcmread(str(dcms[0]), force=True)
    if not hasattr(ds, "SegmentSequence") or not hasattr(ds, "PerFrameFunctionalGroupsSequence"):
        return None

    tumor_seg_nums = set()
    for seg in ds.SegmentSequence:
        lbl = f"{seg.get('SegmentLabel', '')} {seg.get('SegmentDescription', '')}".lower()
        if "mass" in lbl or "tumor" in lbl or "lesion" in lbl:
            tumor_seg_nums.add(int(seg.SegmentNumber))
    if not tumor_seg_nums:
        return None

    arr = ds.pixel_array
    if arr.ndim == 2:
        arr = arr[None, ...]
    mask_zyx = np.zeros((len(z_coords), hw_shape[0], hw_shape[1]), dtype=np.uint8)

    for idx, frame in enumerate(ds.PerFrameFunctionalGroupsSequence):
        seg_num = int(frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        if seg_num not in tumor_seg_nums:
            continue
        fz = float(frame.PlanePositionSequence[0].ImagePositionPatient[2])
        zi = int(np.argmin(np.abs(z_coords - fz)))
        if abs(z_coords[zi] - fz) <= 2.5 and arr[idx].shape == hw_shape:
            mask_zyx[zi] = np.maximum(mask_zyx[zi], (arr[idx] > 0).astype(np.uint8))

    if int(mask_zyx.sum()) < 5:
        return None
    return mask_zyx


def pick_duke_3phase_uids(g_mr: pd.DataFrame) -> Optional[Tuple[str, str, str]]:
    """Select exact pre-contrast, early post-contrast (1st pass / Ph1), and delayed post-contrast (3rd/4th pass)."""
    g = g_mr.copy()
    g["dl"] = g["SeriesDescription"].fillna("").str.lower()
    dyn = g[
        g["dl"].str.contains("dyn|ph1|ph2|ph3|ph4|pass", regex=True)
        & ~g["dl"].str.contains("sub|mip|cad|loc|scout|t2|dwi|adc", regex=True)
    ].copy()
    if len(dyn) < 3:
        return None

    # Sort by SeriesNumber (or description order if SeriesNumber missing)
    dyn["snum"] = pd.to_numeric(dyn.get("SeriesNumber", 0), errors="coerce").fillna(0)
    dyn = dyn.sort_values(["snum", "SeriesDescription"]).reset_index(drop=True)

    # Identify pre-contrast explicitly if labeled
    pre_rows = dyn[dyn["dl"].str.contains("pre") | (~dyn["dl"].str.contains("ph1|ph2|ph3|ph4|1st|2nd|3rd|4th|pass"))]
    early_rows = dyn[dyn["dl"].str.contains("1st|ph1")]
    late_rows = dyn[dyn["dl"].str.contains("3rd|ph3|4th|ph4")]

    if len(pre_rows) >= 1 and len(early_rows) >= 1 and len(late_rows) >= 1:
        pre_u = str(pre_rows.iloc[0]["SeriesInstanceUID"])
        ear_u = str(early_rows.iloc[0]["SeriesInstanceUID"])
        lat_u = str(late_rows.iloc[-1]["SeriesInstanceUID"])
        if len({pre_u, ear_u, lat_u}) == 3:
            return pre_u, ear_u, lat_u

    # Fallback: chronological SeriesNumber order (first=pre, second=early, last=late)
    pre_u = str(dyn.iloc[0]["SeriesInstanceUID"])
    ear_u = str(dyn.iloc[1]["SeriesInstanceUID"])
    lat_u = str(dyn.iloc[-1]["SeriesInstanceUID"])
    if len({pre_u, ear_u, lat_u}) == 3:
        return pre_u, ear_u, lat_u
    return None


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    out_npz_dir = root / "data" / "processed" / "duke_t0"
    out_npz_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = root / "data" / "processed" / "duke_t0_pk_features.parquet"
    tmp_root = root / "data" / "_tmp_duke_idc"

    # Load ONLY locked Duke NAT PatientIDs (ZERO label access!)
    dk_lock = pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet", columns=["patient_key", "pid"])
    pid_to_key = dict(zip(dk_lock["pid"].astype(str), dk_lock["patient_key"].astype(str)))
    dk_pids = sorted(pid_to_key.keys())

    # Resume support
    existing_rows: Dict[str, Dict] = {}
    if out_parquet.exists():
        prev = pd.read_parquet(out_parquet)
        for rec in prev.to_dict("records"):
            existing_rows[str(rec["patient_key"])] = rec

    c = IDCClient()
    df = c.index
    dk = df[(df.collection_id == "duke_breast_cancer_mri") & (df.PatientID.isin(set(dk_pids)))].copy()

    plan = []
    for pid in dk_pids:
        pkey = pid_to_key[pid]
        if pkey in existing_rows and (out_npz_dir / f"{pkey}.npz").exists():
            continue
        gp = dk[dk.PatientID == pid]
        seg_rows = gp[(gp.Modality == "SEG") & (gp.SeriesDescription.str.contains("AIMI", case=False, na=False))]
        if len(seg_rows) == 0:
            continue
        # Prefer radiologist-corrected AIMI SEG if available, else AIMI AI SEG
        rad_seg = seg_rows[seg_rows.SeriesDescription.str.contains("radiologist", case=False, na=False)]
        seg_uid = str((rad_seg.iloc[0] if len(rad_seg) else seg_rows.iloc[0])["SeriesInstanceUID"])

        uids_3 = pick_duke_3phase_uids(gp[gp.Modality == "MR"])
        if uids_3 is None:
            continue
        pre_u, ear_u, lat_u = uids_3
        plan.append({
            "pid": pid,
            "patient_key": pkey,
            "seg_uid": seg_uid,
            "pre_uid": pre_u,
            "ear_uid": ear_u,
            "lat_uid": lat_u,
            "uids": [seg_uid, pre_u, ear_u, lat_u],
        })

    print(f"Duke NAT locked: {len(dk_pids)} | Already done: {len(existing_rows)} | Remaining with AIMI SEG + 3-phase DCE: {len(plan)}", flush=True)

    batch_size = 16
    errors = 0

    def process_one(r: Dict, bdir: Path) -> Optional[Dict]:
        pdir = bdir / r["pid"]
        v_pre, z_pre, zooms = load_mr_stack_with_z(pdir / r["pre_uid"])
        v_ear, _, _ = load_mr_stack_with_z(pdir / r["ear_uid"])
        v_lat, _, _ = load_mr_stack_with_z(pdir / r["lat_uid"])
        if v_pre is None or v_ear is None or v_lat is None:
            return None
        if v_pre.shape != v_ear.shape or v_pre.shape != v_lat.shape:
            return None
        mask_zyx = load_aimi_tumor_mask(pdir / r["seg_uid"], z_pre, (v_pre.shape[1], v_pre.shape[2]))
        if mask_zyx is None:
            return None

        s_pre = np.transpose(v_pre, (2, 1, 0))
        s_ear = np.transpose(v_ear, (2, 1, 0))
        s_lat = np.transpose(v_lat, (2, 1, 0))
        msk_xyz = np.transpose(mask_zyx, (2, 1, 0))

        feats = compute_native_pk_habitat_features(s_pre, s_ear, s_lat, msk_xyz, zooms)
        vol_roi, msk_roi = crop_and_resize_3d_roi(s_pre, s_ear, s_lat, msk_xyz, out_dhw=(24, 48, 48))
        np.savez_compressed(out_npz_dir / f"{r['patient_key']}.npz", vol=vol_roi, mask=msk_roi)
        return {"patient_key": r["patient_key"], **feats}

    for b_start in range(0, len(plan), batch_size):
        batch = plan[b_start : b_start + batch_size]
        batch_uids = [u for r in batch for u in r["uids"]]
        bdir = tmp_root / f"b_{b_start}"
        if bdir.exists():
            shutil.rmtree(bdir, ignore_errors=True)
        bdir.mkdir(parents=True, exist_ok=True)

        try:
            c.download_from_selection(
                seriesInstanceUID=batch_uids,
                downloadDir=str(bdir),
                dirTemplate="%PatientID/%SeriesInstanceUID",
                quiet=True,
            )
        except Exception as exc:
            print(f"[WARN] Batch {b_start} download error: {exc}", flush=True)
            shutil.rmtree(bdir, ignore_errors=True)
            errors += len(batch)
            continue

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(process_one, r, bdir): r for r in batch}
            for fut in concurrent.futures.as_completed(futs):
                r = futs[fut]
                try:
                    rec = fut.result()
                    if rec is not None:
                        existing_rows[rec["patient_key"]] = rec
                    else:
                        errors += 1
                except Exception as exc:
                    errors += 1
                    print(f"  [ERR] {r['pid']}: {exc}", flush=True)

        # Immediately flush parquet checkpoint & delete raw DICOM batch!
        if existing_rows:
            pd.DataFrame(list(existing_rows.values())).to_parquet(out_parquet, index=False)
        shutil.rmtree(bdir, ignore_errors=True)
        elapsed = time.perf_counter() - t0
        done_b = b_start + len(batch)
        eta_min = ((elapsed / max(done_b, 1)) * (len(plan) - done_b)) / 60.0
        print(f"Duke Batch {done_b:3d}/{len(plan)} | Total extracted: {len(existing_rows):3d} | Err: {errors} | Elapsed: {elapsed/60:.1f}m | ETA: {eta_min:.1f}m", flush=True)

    shutil.rmtree(tmp_root, ignore_errors=True)
    if existing_rows:
        out_df = pd.DataFrame(list(existing_rows.values()))
        out_df.to_parquet(out_parquet, index=False)
        print(f"\nDONE! Saved {len(out_df)} Duke NAT external patients to {out_parquet}", flush=True)


if __name__ == "__main__":
    main()
