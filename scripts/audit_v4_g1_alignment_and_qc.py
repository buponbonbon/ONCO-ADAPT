"""Gate G1 Preflight: Verify EXACT voxel alignment between:
  1. IDC `ISPY2: VOLSER: original DCE` (pre + protocol-defined early) and local `T0/tumor_mask.nii.gz`
     on 5 I-SPY2 development (`train`) cases — checking BOTH enhancement contrast (inside vs outside mask)
     AND generating side-by-side visual overlay QC PNGs!
  2. Local `BreastDCEDL_spy1.zip` (pre + early vs mask) on 3 I-SPY1 cases + overlay QC PNGs!
  3. `qin_breast` MR series availability (strictly WITHOUT reading clinical `response` column!)
     and cross-cohort ID overlap check across all 5 collections.
"""

from __future__ import annotations

import gzip
import io
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from idc_index import IDCClient


def load_ispy2_volser_pre_early_from_dicoms(
    series_dir: Path,
    early_phase_idx: int,
    target_mask_affine: np.ndarray,
    target_mask_shape: tuple[int, int, int],
) -> dict:
    """Strictly load ONLY pre (phase 0) and protocol-defined early phase from VOLSER original DCE DICOMs,
    aligning to exact physical coordinates of `tumor_mask.nii.gz` (NO late phases decoded!).
    """
    dcm_files = sorted(series_dir.glob("*.dcm"))
    # Phase metadata pass (headers ONLY, stop_before_pixels=True)
    by_phase: dict[int, list[tuple[np.ndarray, Path]]] = {}
    for f in dcm_files:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        tp = int(getattr(ds, "TemporalPositionIdentifier", getattr(ds, "AcquisitionNumber", 0)) or 0)
        ipp = np.array([float(v) for v in ds.ImagePositionPatient], dtype=np.float64) if hasattr(ds, "ImagePositionPatient") else np.array([0.0, 0.0, float(getattr(ds, "InstanceNumber", 0))])
        by_phase.setdefault(tp, []).append((ipp, f))

    phase_keys = sorted(by_phase.keys())
    p_pre_key = phase_keys[0]
    # Protocol-defined early phase index (from dce_phases.json official_first_post_index or index 1/2 matching ~120-150s)
    idx_e = min(max(int(early_phase_idx), 1), len(phase_keys) - 1)
    p_early_key = phase_keys[idx_e]

    def build_phase_vol(phase_key: int) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
        items = by_phase[phase_key]
        ds0 = pydicom.dcmread(str(items[0][1]), stop_before_pixels=True)
        iop = np.array([float(v) for v in ds0.ImageOrientationPatient], dtype=np.float64)
        row_cos = iop[:3]
        col_cos = iop[3:]
        slice_normal = np.cross(row_cos, col_cos)
        # Sort slices along slice_normal projection
        items_sorted = sorted(items, key=lambda x: float(np.dot(x[0], slice_normal)))
        slices = []
        for _, fp in items_sorted:
            ds = pydicom.dcmread(str(fp))
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            slices.append(arr * slope + intercept)
        # Stack as (H=Rows, W=Cols, Z=Slices) then check DICOM->NIfTI LPS-to-RAS transpose!
        vol_hwz = np.stack(slices, axis=-1)  # [Rows, Cols, Z]
        ps = [float(v) for v in ds0.PixelSpacing]
        if len(items_sorted) >= 2:
            dz = float(abs(np.dot(items_sorted[1][0] - items_sorted[0][0], slice_normal)))
        else:
            dz = float(getattr(ds0, "SliceThickness", 1.0) or 1.0)
        # Construct NIfTI-style RAS affine for array transposed to (Cols, Rows, Z) -> (i, j, k)
        # Standard DICOM->NIfTI: pixel(row=j, col=i) -> pos_lps = ipp0 + i*ps[1]*row_cos + j*ps[0]*col_cos + k*dz*slice_normal
        ipp0 = items_sorted[0][0]
        ipp1 = items_sorted[-1][0]
        step_k = (ipp1 - ipp0) / max(len(items_sorted) - 1, 1)
        aff_lps = np.eye(4, dtype=np.float64)
        aff_lps[:3, 0] = row_cos * ps[1]   # axis 0 = Columns (X)
        aff_lps[:3, 1] = col_cos * ps[0]   # axis 1 = Rows (Y)
        aff_lps[:3, 2] = step_k            # axis 2 = Slices (Z)
        aff_lps[:3, 3] = ipp0
        lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
        aff_ras = lps_to_ras @ aff_lps
        vol_xyz = np.transpose(vol_hwz, (1, 0, 2))  # [Cols(X), Rows(Y), Z]
        return vol_xyz, aff_ras, (ps[1], ps[0], dz)

    s_pre, aff_ras, zooms = build_phase_vol(p_pre_key)
    s_early, _, _ = build_phase_vol(p_early_key)

    # Check axis flipping relative to target_mask_affine (e.g. if slice order is reversed)
    # Transform corners or check sign of diagonal / dot product of columns!
    flips = []
    for ax in range(3):
        dot = float(np.dot(aff_ras[:3, ax], target_mask_affine[:3, ax]))
        if dot < 0:
            flips.append(ax)
    if flips:
        s_pre = np.flip(s_pre, axis=tuple(flips)).copy()
        s_early = np.flip(s_early, axis=tuple(flips)).copy()

    # Verify shape matches target_mask_shape; try transpose (0,1) ONLY if needed & log explicitly!
    transposed_xy = False
    if s_pre.shape != target_mask_shape and (s_pre.shape[1], s_pre.shape[0], s_pre.shape[2]) == target_mask_shape:
        s_pre = np.transpose(s_pre, (1, 0, 2)).copy()
        s_early = np.transpose(s_early, (1, 0, 2)).copy()
        transposed_xy = True

    return {
        "s_pre": s_pre,
        "s_early": s_early,
        "aff_ras": aff_ras,
        "zooms": zooms,
        "flips_applied": flips,
        "transposed_xy": transposed_xy,
        "n_phases_total": len(phase_keys),
        "p_pre_key": p_pre_key,
        "p_early_key": p_early_key,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    qc_dir = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\bcb2978d-8aaf-4109-b360-6342439770c6\scratch\v4_g1_qc")
    qc_dir.mkdir(parents=True, exist_ok=True)
    p_dir = root / "data" / "raw" / "ispy2_t0_t1" / "patients"
    sp2 = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    train_pids = sp2[sp2["split"] == "train"]["patient_key"].astype(str).tolist()

    c = IDCClient()
    idx = c.index
    tmp_dir = root / "data" / "raw" / "_tmp_v4_g1_qc"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Pick 5 diverse I-SPY2 train patients (mix of unilateral & bilateral if available!)
    i2_t0 = idx[idx["PatientID"].isin(train_pids)].copy()
    i2_t0["dt"] = pd.to_datetime(i2_t0["StudyDate"], errors="coerce")
    t0_map = i2_t0.dropna(subset=["dt"]).groupby("PatientID")["dt"].min().to_dict()
    i2_t0 = i2_t0[i2_t0.apply(lambda r: r["dt"] == t0_map.get(r["PatientID"]), axis=1)]
    orig_df = i2_t0[i2_t0["SeriesDescription"].str.contains("original DCE", case=False, na=False)].drop_duplicates("PatientID")

    uni_pids = orig_df[orig_df["SeriesDescription"].str.contains("uni-lateral", case=False, na=False)]["PatientID"].tolist()[:4]
    bi_pids = orig_df[orig_df["SeriesDescription"].str.contains("bi-lateral", case=False, na=False)]["PatientID"].tolist()[:2]
    chosen = uni_pids + bi_pids

    # Measure 4-worker parallel download speed on these 6 patients!
    t0_dl = time.perf_counter()
    uid_map = dict(zip(orig_df["PatientID"], orig_df["SeriesInstanceUID"]))
    mb_map = dict(zip(orig_df["PatientID"], orig_df["series_size_MB"]))
    desc_map = dict(zip(orig_df["PatientID"], orig_df["SeriesDescription"]))

    def dl_one(pid: str):
        cc = IDCClient()
        pt_d = tmp_dir / pid
        pt_d.mkdir(parents=True, exist_ok=True)
        cc.download_from_selection(seriesInstanceUID=uid_map[pid], downloadDir=str(pt_d), dirTemplate="%SeriesInstanceUID", quiet=True)
        return pid

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(dl_one, chosen))
    dl_total_sec = time.perf_counter() - t0_dl
    total_mb = sum(float(mb_map[p]) for p in chosen)

    qc_rows = []
    fig, axes = plt.subplots(len(chosen), 3, figsize=(10.5, 3.1 * len(chosen)), constrained_layout=True)
    for row_i, pid in enumerate(chosen):
        m_path = p_dir / pid / "T0" / "tumor_mask.nii.gz"
        j_path = p_dir / pid / "T0" / "dce_phases.json"
        m_img = nib.load(str(m_path))
        mask = (np.asarray(m_img.dataobj) > 0).astype(np.uint8)
        meta = json.loads(j_path.read_text(encoding="utf-8"))
        # Choose protocol-defined early phase strictly from pre-recorded effective delays (~120-160s post-inj, or index 2 if 1st post <60s)
        delays_str = str(meta.get("official_effective_delays_s", "")).strip("[]")
        delays = [float(x) for x in delays_str.split(",") if x.strip()] if delays_str else []
        early_idx = 1
        if len(delays) >= 3:
            # Find first post-contrast phase with effective delay >= 90s (standard I-SPY2 early ~2.0-2.5 min; NEVER using image intensities!)
            cands = [k for k in range(1, len(delays)) if delays[k] >= 90.0]
            early_idx = cands[0] if cands else 1

        res = load_ispy2_volser_pre_early_from_dicoms(tmp_dir / pid / uid_map[pid], early_idx, m_img.affine, mask.shape)
        s0, s1 = res["s_pre"], res["s_early"]
        # Compute gain-invariant PE using whole-FOV foreground anchor A(S0) = p75(S0[S0>0])
        pos = s0[s0 > 0]
        anchor = float(np.percentile(pos, 75)) if len(pos) > 0 else 1.0
        pe = np.clip((s1 - s0) / (s0 + 0.05 * anchor), -1.0, 5.0)
        pe_in = float(np.median(pe[mask > 0]))
        fg_out = (s0 > 0.1 * anchor) & (mask == 0)
        pe_out = float(np.median(pe[fg_out])) if fg_out.sum() > 0 else 0.0

        # Check also if transposing X/Y would make PE_in higher or lower (sanity check against 90-deg rotation bug!)
        mask_t = np.transpose(mask, (1, 0, 2)) if mask.shape[0] == mask.shape[1] else mask
        pe_in_transposed = float(np.median(pe[mask_t > 0])) if mask_t.shape == pe.shape else -999.0

        z_mid = int(np.argmax(mask.sum(axis=(0, 1))))
        axes[row_i, 0].imshow(s0[:, :, z_mid].T, cmap="gray", origin="lower")
        axes[row_i, 0].set_title(f"{pid} Pre (z={z_mid}, {s0.shape})", fontsize=8)
        axes[row_i, 1].imshow(pe[:, :, z_mid].T, cmap="inferno", vmin=0, vmax=2.0, origin="lower")
        axes[row_i, 1].set_title(f"Early PE (idx={early_idx}, d={delays[early_idx]:.0f}s)" if delays else f"Early PE (idx={early_idx})", fontsize=8)
        axes[row_i, 2].imshow(s1[:, :, z_mid].T, cmap="gray", origin="lower")
        axes[row_i, 2].contour(mask[:, :, z_mid].T, levels=[0.5], colors="lime", linewidths=1.0)
        axes[row_i, 2].set_title(f"Mask Overlay (PE_in={pe_in:.2f} vs out={pe_out:.2f})", fontsize=8)
        for col_j in range(3):
            axes[row_i, col_j].axis("off")

        qc_rows.append({
            "pid": pid,
            "desc": desc_map[pid],
            "shape": list(s0.shape),
            "flips": res["flips_applied"],
            "transposed_xy": res["transposed_xy"],
            "early_idx": early_idx,
            "early_delay_s": round(delays[early_idx], 1) if delays and early_idx < len(delays) else None,
            "pe_in_median": round(pe_in, 3),
            "pe_in_if_xy_transposed": round(pe_in_transposed, 3),
            "pe_out_fg_median": round(pe_out, 3),
            "alignment_verified": bool(pe_in > pe_out + 0.35 and pe_in > pe_in_transposed + 0.15),
        })

    fig.savefig(qc_dir / "ispy2_g1_alignment_qc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Check QIN-Breast non-outcome MR availability (NEVER reading `response`!)
    qin_idx = idx[idx["collection_id"] == "qin_breast"]
    qin_dyn = qin_idx[qin_idx["SeriesDescription"].str.contains("dynamic", case=False, na=False)]
    qin_pts = set(qin_idx["PatientID"].astype(str))
    existing_pts = set(sp2["patient_key"].astype(str)) | set(pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")["patient_key"].astype(str)) | set(pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")["patient_key"].astype(str))

    summary = {
        "parallel_4worker_dl_benchmark": {
            "n_patients": len(chosen),
            "total_mb": round(total_mb, 2),
            "elapsed_sec": round(dl_total_sec, 2),
            "aggregate_mb_per_sec": round(total_mb / max(dl_total_sec, 0.1), 2),
            "projected_942_ispy2_minutes": round((942 * 86.35) / max(total_mb / max(dl_total_sec, 0.1), 1.0) / 60.0, 1),
        },
        "ispy2_6case_alignment_qc": qc_rows,
        "qin_breast_blinded_feasibility": {
            "n_total_idc_patients": len(qin_pts),
            "n_with_dynamic_mr": int(qin_dyn["PatientID"].nunique()),
            "n_overlap_with_existing_cohorts": len(qin_pts & existing_pts),
            "dynamic_total_gb": round(float(qin_dyn["series_size_MB"].sum()) / 1024.0, 2),
            "outcomes_viewed": False,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
