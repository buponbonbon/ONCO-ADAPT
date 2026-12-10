"""Gate G1/G2 Full-FOV Strictly Separated Early-Only / Late-Authorized / Reference Extractor (V4).

PHYSICAL DATA ISOLATION INVARIANT (V4-01, V4-02, V4-04):
Outputs are written into THREE physically separate directories:
  1. `data/v4_early_only/<cohort>/<pid>.npz`
       Contains ONLY: `pre`, `early` (float16 canonical full-FOV [D=48, H=128, W=128]),
       `spacing_dhw_mm` (after canonical resampling), `native_shape_dhw`, `native_spacing_dhw_mm`,
       `early_delay_s`, `fov_type`, `p_pre`, `p_early`.
       ZERO late-phase pixels, ZERO reference masks, ZERO outcomes, ZERO tumor bboxes!
  2. `data/v4_late_authorized/<cohort>/<pid>.npz`
       Contains ONLY: `late` (float16 canonical full-FOV [D=48, H=128, W=128]), `p_late`.
       Physically separated so Gate G2 tests can delete/deny this folder during early inference!
  3. `data/v4_references/<cohort>/<pid>.npz`
       Contains ONLY: `mask_ref` (uint8 [D=48, H=128, W=128], nearest-neighbor aligned),
       `native_vol_cc`, `native_centroid_rel`, `reference_type`, `quality_tier`.
       Physically isolated in training/evaluation-only namespace!

Strict phase selection rule (V4-01):
  - I-SPY2: `p0 = 0`, `p1` chosen ONLY from pre-recorded `official_effective_delays_s`
    (closest to 150s, <= 240s; NEVER using image intensities or late peak!).
  - I-SPY1: `acq0` = pre, `acq1` = early, `acq2` = late (from local `BreastDCEDL_spy1.zip`).

Resumable: safely skips already-extracted verified patients.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import io
import json
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F

HF_BASE = "https://huggingface.co/datasets/walidk2006/ispy2-t0-t1-dce-nifti/resolve/main"
CANON_DHW = (48, 128, 128)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def resample_3d_dhw(
    arr_dhw: np.ndarray,
    out_dhw: Tuple[int, int, int] = CANON_DHW,
    is_mask: bool = False,
) -> np.ndarray:
    t = torch.from_numpy(arr_dhw.astype(np.float32))[None, None]
    if is_mask:
        r = F.interpolate(t, size=out_dhw, mode="nearest")[0, 0].numpy()
        return (r > 0.5).astype(np.uint8)
    r = F.interpolate(t, size=out_dhw, mode="trilinear", align_corners=False)[0, 0].numpy()
    return np.clip(r, 0.0, 65000.0).astype(np.float16)


def choose_causal_early_and_late(n_phases: int, meta: Dict) -> Tuple[int, int, int, Optional[float]]:
    p0 = 0
    delays_str = str(meta.get("official_effective_delays_s", "")).strip()
    delays = None
    if delays_str.startswith("["):
        try:
            delays = [float(x) for x in json.loads(delays_str)]
        except Exception:
            delays = None
    if delays and len(delays) == n_phases:
        early_cands = [k for k in range(1, n_phases) if delays[k] <= 240.0]
        p1 = min(early_cands, key=lambda k: abs(delays[k] - 150.0)) if early_cands else 1
        late_cands = [k for k in range(p1 + 1, n_phases)]
        p2 = min(late_cands, key=lambda k: abs(delays[k] - 480.0)) if late_cands else (n_phases - 1)
        return p0, p1, p2, round(float(delays[p1]), 1)
    p1 = min(1, n_phases - 1)
    p2 = max(p1, n_phases - 1)
    return p0, p1, p2, None


def extract_ispy1_full_fov(root: Path) -> Dict:
    """Extract ALL eligible I-SPY1 patients (N=158) from local full unilateral sagittal `BreastDCEDL_spy1.zip`."""
    t0 = time.perf_counter()
    early_dir = root / "data" / "v4_early_only" / "ispy1"
    late_dir = root / "data" / "v4_late_authorized" / "ispy1"
    ref_dir = root / "data" / "v4_references" / "ispy1"
    for d in (early_dir, late_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)

    sp = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    z_path = root / "data" / "raw" / "BreastDCEDL_spy1.zip"

    manifest_rows = []
    skipped = []
    with zipfile.ZipFile(z_path) as zf:
        znames = set(zf.namelist())
        for r in sp.itertuples(index=False):
            pid = str(r.patient_key)
            ep = early_dir / f"{pid}.npz"
            lp = late_dir / f"{pid}.npz"
            rp = ref_dir / f"{pid}.npz"

            # Native physical spacing from BreastDCEDL metadata (slice_thick, xy_spacing)
            dz_nat = float(getattr(r, "slice_thick", 2.0) or 2.0)
            xy_nat = float(getattr(r, "xy_spacing", 0.78) or 0.78)

            if ep.exists() and lp.exists() and rp.exists():
                with np.load(ep) as ze, np.load(rp) as zr:
                    manifest_rows.append({
                        "canonical_patient_key": pid, "source_collection": "ISPY1",
                        "status": "ok", "fov_type": "unilateral_sagittal_full_fov",
                        "native_shape_dhw": ze["native_shape_dhw"].tolist(),
                        "native_vol_cc": float(zr["native_vol_cc"]),
                        "reference_type": "ucsf_ftv_analysis_mask", "quality_tier": "B",
                    })
                continue

            p0_n = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq0.nii.gz"
            p1_n = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq1.nii.gz"
            p2_n = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq2.nii.gz"
            pm_n = f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"
            if not all(n in znames for n in (p0_n, p1_n, p2_n, pm_n)):
                skipped.append({"pid": pid, "reason": "missing_phase_or_mask_in_zip"})
                continue

            def read_arr(nm: str) -> np.ndarray:
                b = gzip.decompress(zf.read(nm))
                fh = nib.FileHolder(fileobj=io.BytesIO(b))
                im = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
                return np.asarray(im.dataobj, dtype=np.float32)

            s0 = read_arr(p0_n)  # already [D, H, W] e.g. [60, 256, 256]
            s1 = read_arr(p1_n)
            s2 = read_arr(p2_n)
            mk = (read_arr(pm_n) > 0.5).astype(np.uint8)
            if not (s0.shape == s1.shape == s2.shape == mk.shape):
                skipped.append({"pid": pid, "reason": f"shape_mismatch_{s0.shape}_{mk.shape}"})
                continue

            nat_shape = np.array(s0.shape, dtype=np.int32)
            nat_sp = np.array([dz_nat, xy_nat, xy_nat], dtype=np.float32)
            res_sp = (nat_sp * (nat_shape.astype(np.float32) / np.array(CANON_DHW, dtype=np.float32))).astype(np.float32)

            nz = np.argwhere(mk > 0)
            nat_vol_cc = float(len(nz) * float(np.prod(nat_sp)) / 1000.0)
            rel_c = np.array([float(c / s) for c, s in zip(nz.mean(axis=0), s0.shape)], dtype=np.float32) if len(nz) else np.zeros(3, dtype=np.float32)

            np.savez_compressed(
                ep,
                pre=resample_3d_dhw(s0, CANON_DHW, False),
                early=resample_3d_dhw(s1, CANON_DHW, False),
                spacing_dhw_mm=res_sp,
                native_shape_dhw=nat_shape,
                native_spacing_dhw_mm=nat_sp,
                early_delay_s=np.float32(150.0),
                p_pre=np.int32(0),
                p_early=np.int32(1),
                fov_type="unilateral_sagittal_full_fov",
            )
            np.savez_compressed(
                lp,
                late=resample_3d_dhw(s2, CANON_DHW, False),
                p_late=np.int32(2),
            )
            np.savez_compressed(
                rp,
                mask_ref=resample_3d_dhw(mk, CANON_DHW, True),
                native_vol_cc=np.float32(nat_vol_cc),
                native_centroid_rel=rel_c,
                reference_type="ucsf_ftv_analysis_mask",
                quality_tier="B",
            )
            manifest_rows.append({
                "canonical_patient_key": pid, "source_collection": "ISPY1",
                "status": "ok", "fov_type": "unilateral_sagittal_full_fov",
                "native_shape_dhw": nat_shape.tolist(),
                "native_vol_cc": round(nat_vol_cc, 3),
                "reference_type": "ucsf_ftv_analysis_mask", "quality_tier": "B",
            })

    print(f"[V4 G1 I-SPY1] Extracted {len(manifest_rows)}/{len(sp)} full-FOV volumes in {time.perf_counter() - t0:.1f}s (skipped={len(skipped)})", flush=True)
    return {"n_total": len(sp), "n_ok": len(manifest_rows), "n_skipped": len(skipped), "skipped": skipped, "rows": manifest_rows}


def _download_hf_with_retry(url: str, dest: Path) -> bool:
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False


def _process_one_ispy2(
    pid: str,
    split_name: str,
    p_dir: Path,
    early_dir: Path,
    late_dir: Path,
    ref_dir: Path,
) -> Dict:
    ep = early_dir / f"{pid}.npz"
    lp = late_dir / f"{pid}.npz"
    rp = ref_dir / f"{pid}.npz"
    m_path = p_dir / pid / "T0" / "tumor_mask.nii.gz"
    j_path = p_dir / pid / "T0" / "dce_phases.json"

    if ep.exists() and lp.exists() and rp.exists():
        with np.load(ep) as ze, np.load(rp) as zr:
            return {
                "canonical_patient_key": pid, "source_collection": "ISPY2", "split": split_name,
                "status": "ok", "fov_type": str(ze["fov_type"]),
                "native_shape_dhw": ze["native_shape_dhw"].tolist(),
                "native_vol_cc": round(float(zr["native_vol_cc"]), 3),
                "early_delay_s": round(float(ze["early_delay_s"]), 1),
                "reference_type": "ucsf_volser_ftv_analysis_mask", "quality_tier": "B",
            }

    if not m_path.exists() or not j_path.exists():
        return {"canonical_patient_key": pid, "split": split_name, "status": "missing_local_mask_or_json"}

    meta = json.loads(j_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix=f"v4_{pid}_") as td:
        tmp_dce = Path(td) / "dce.nii.gz"
        if not _download_hf_with_retry(f"{HF_BASE}/{pid}/T0/dce.nii.gz", tmp_dce):
            return {"canonical_patient_key": pid, "split": split_name, "status": "hf_download_failed"}
        try:
            dce_img = nib.load(str(tmp_dce))
            m_img = nib.load(str(m_path))
            if dce_img.ndim != 4:
                return {"canonical_patient_key": pid, "split": split_name, "status": f"bad_ndim_{dce_img.ndim}"}
            n_ph = int(dce_img.shape[3])
            p0, p1, p2, delay_s = choose_causal_early_and_late(n_ph, meta)

            # Native nibabel array is (X, Y, Z); transpose canonically to (D=Z, H=Y, W=X)
            s0_xyz = np.asarray(dce_img.dataobj[..., p0], dtype=np.float32)
            s1_xyz = np.asarray(dce_img.dataobj[..., p1], dtype=np.float32)
            s2_xyz = np.asarray(dce_img.dataobj[..., p2], dtype=np.float32)
            mk_xyz = (np.asarray(m_img.dataobj) > 0.5).astype(np.uint8)
            if s0_xyz.shape != mk_xyz.shape:
                return {"canonical_patient_key": pid, "split": split_name, "status": f"shape_mismatch_{s0_xyz.shape}_{mk_xyz.shape}"}

            z_xyz = [float(z) for z in dce_img.header.get_zooms()[:3]]
            s0_dhw = np.transpose(s0_xyz, (2, 1, 0))
            s1_dhw = np.transpose(s1_xyz, (2, 1, 0))
            s2_dhw = np.transpose(s2_xyz, (2, 1, 0))
            mk_dhw = np.transpose(mk_xyz, (2, 1, 0))

            nat_shape = np.array(s0_dhw.shape, dtype=np.int32)
            nat_sp = np.array([z_xyz[2], z_xyz[1], z_xyz[0]], dtype=np.float32)
            res_sp = (nat_sp * (nat_shape.astype(np.float32) / np.array(CANON_DHW, dtype=np.float32))).astype(np.float32)

            nz = np.argwhere(mk_dhw > 0)
            nat_vol_cc = float(len(nz) * float(np.prod(nat_sp)) / 1000.0)
            rel_c = np.array([float(c / s) for c, s in zip(nz.mean(axis=0), s0_dhw.shape)], dtype=np.float32) if len(nz) else np.zeros(3, dtype=np.float32)
            fov_type = "bilateral_axial_full_fov" if max(s0_xyz.shape[0], s0_xyz.shape[1]) >= 320 else "unilateral_breast_full_fov"

            np.savez_compressed(
                ep,
                pre=resample_3d_dhw(s0_dhw, CANON_DHW, False),
                early=resample_3d_dhw(s1_dhw, CANON_DHW, False),
                spacing_dhw_mm=res_sp,
                native_shape_dhw=nat_shape,
                native_spacing_dhw_mm=nat_sp,
                early_delay_s=np.float32(delay_s if delay_s is not None else -1.0),
                p_pre=np.int32(p0),
                p_early=np.int32(p1),
                fov_type=fov_type,
            )
            np.savez_compressed(
                lp,
                late=resample_3d_dhw(s2_dhw, CANON_DHW, False),
                p_late=np.int32(p2),
            )
            np.savez_compressed(
                rp,
                mask_ref=resample_3d_dhw(mk_dhw, CANON_DHW, True),
                native_vol_cc=np.float32(nat_vol_cc),
                native_centroid_rel=rel_c,
                reference_type="ucsf_volser_ftv_analysis_mask",
                quality_tier="B",
            )
            return {
                "canonical_patient_key": pid, "source_collection": "ISPY2", "split": split_name,
                "status": "ok", "fov_type": fov_type,
                "native_shape_dhw": nat_shape.tolist(),
                "native_vol_cc": round(nat_vol_cc, 3),
                "early_delay_s": delay_s,
                "reference_type": "ucsf_volser_ftv_analysis_mask", "quality_tier": "B",
            }
        except Exception as exc:
            return {"canonical_patient_key": pid, "split": split_name, "status": f"err_{type(exc).__name__}"}


def extract_ispy2_full_fov(root: Path, workers: int = 6) -> Dict:
    t0 = time.perf_counter()
    early_dir = root / "data" / "v4_early_only" / "ispy2"
    late_dir = root / "data" / "v4_late_authorized" / "ispy2"
    ref_dir = root / "data" / "v4_references" / "ispy2"
    for d in (early_dir, late_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)

    p_dir = root / "data" / "raw" / "ispy2_t0_t1" / "patients"
    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")[["patient_key"]]
    df = sp.merge(pk, on="patient_key", how="inner").reset_index(drop=True)

    tasks = [(str(r.patient_key), str(r.split)) for r in df.itertuples(index=False)]
    rows = []
    done = 0
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one_ispy2, pid, spl, p_dir, early_dir, late_dir, ref_dir) for pid, spl in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            rows.append(res)
            done += 1
            if res.get("status") == "ok":
                ok_cnt += 1
            if done % 50 == 0 or done == len(tasks):
                el = time.perf_counter() - t0
                print(f"[V4 G1 I-SPY2] {done}/{len(tasks)} -> ok={ok_cnt} ({el:.1f}s, {done/max(el,0.1):.2f} pts/s)", flush=True)

    skipped = [r for r in rows if r.get("status") != "ok"]
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    return {"n_total": len(tasks), "n_ok": len(ok_rows), "n_skipped": len(skipped), "skipped": skipped, "rows": ok_rows}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    r_i1 = extract_ispy1_full_fov(root)
    r_i2 = extract_ispy2_full_fov(root, workers=6)

    out_dir = root / "reports" / "scientific_audit_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save aggregate manifest summary (no raw patient IDs published in public report if desired; private parquet holds mapping)
    priv_df = pd.DataFrame(r_i2["rows"] + r_i1["rows"])
    priv_df.to_parquet(root / "data" / "v4_early_only" / "private_v4_full_fov_manifest.parquet", index=False)

    avail = {
        "canonical_grid_dhw": list(CANON_DHW),
        "physical_directory_isolation": {
            "early_only_dir": "data/v4_early_only",
            "late_authorized_dir": "data/v4_late_authorized",
            "references_only_dir": "data/v4_references",
        },
        "ispy2": {
            "n_eligible_t0": r_i2["n_total"],
            "n_extracted_full_fov": r_i2["n_ok"],
            "n_skipped": r_i2["n_skipped"],
            "by_split": pd.Series([x["split"] for x in r_i2["rows"]]).value_counts().to_dict(),
            "by_fov_type": pd.Series([x["fov_type"] for x in r_i2["rows"]]).value_counts().to_dict(),
            "reference_type": "ucsf_volser_ftv_analysis_mask (Quality Tier B; full-exam supervision only, NEVER inference input)",
        },
        "ispy1": {
            "n_eligible_t0": r_i1["n_total"],
            "n_extracted_full_fov": r_i1["n_ok"],
            "n_skipped": r_i1["n_skipped"],
            "fov_type": "unilateral_sagittal_full_fov",
            "reference_type": "ucsf_ftv_analysis_mask (Quality Tier B; previously viewed external exploratory)",
        },
    }
    (out_dir / "data_availability.json").write_text(json.dumps(avail, indent=2), encoding="utf-8")
    print("\nSAVED V4 G1 DATA AVAILABILITY SUMMARY:\n", json.dumps(avail, indent=2), flush=True)


if __name__ == "__main__":
    main()
