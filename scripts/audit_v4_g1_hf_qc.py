"""Gate G1 Fast Preflight & Visual Overlay QC:
1. Stream 6 I-SPY2 dev (`train`) patients from `walidk2006/ispy2-t0-t1-dce-nifti` (exact 1:1 aligned to local `tumor_mask.nii.gz`),
   verify true unilateral/bilateral breast FOV (NOT tumor-centered crop!), verify PE_in >> PE_out,
   measure 6-worker HTTP streaming speed, and save visual overlay QC PNG.
2. Verify 4 I-SPY1 full unilateral sagittal FOV volumes from local `BreastDCEDL_spy1.zip` + overlay QC PNG.
3. Check `qin_breast` MR availability & zero patient overlap WITHOUT reading `response` column!
"""

from __future__ import annotations

import concurrent.futures
import gzip
import io
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import requests
from idc_index import IDCClient

HF_BASE = "https://huggingface.co/datasets/walidk2006/ispy2-t0-t1-dce-nifti/resolve/main"


def download_file(url: str, dest: Path) -> float:
    t0 = time.perf_counter()
    with requests.get(url, stream=True, timeout=(15, 90)) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return time.perf_counter() - t0


def choose_causal_early_idx(n_phases: int, meta: dict) -> tuple[int, int, float | None]:
    """Strictly causal protocol-defined early phase selection (uses ONLY pre-recorded timing delays,
    NEVER uses image intensities or late-phase peak!)."""
    p0 = 0
    delays_str = str(meta.get("official_effective_delays_s", "")).strip()
    delays = None
    if delays_str.startswith("["):
        try:
            delays = [float(x) for x in json.loads(delays_str)]
        except Exception:
            delays = None
    if delays and len(delays) == n_phases:
        # First post-contrast phase with effective delay closest to 150s (standard I-SPY2 ~2.5 min early window, strictly <= 240s)
        early_cands = [k for k in range(1, n_phases) if delays[k] <= 240.0]
        if early_cands:
            p1 = min(early_cands, key=lambda k: abs(delays[k] - 150.0))
        else:
            p1 = 1
        return p0, p1, round(delays[p1], 1)
    return 0, min(1, n_phases - 1), None


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    shutil.rmtree(root / "data" / "raw" / "_tmp_v4_g1_qc", ignore_errors=True)
    qc_dir = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\bcb2978d-8aaf-4109-b360-6342439770c6\scratch\v4_g1_qc")
    qc_dir.mkdir(parents=True, exist_ok=True)

    p_dir = root / "data" / "raw" / "ispy2_t0_t1" / "patients"
    sp2 = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    train_pids = [p for p in sp2[sp2["split"] == "train"]["patient_key"].astype(str).tolist() if (p_dir / p / "T0" / "tumor_mask.nii.gz").exists()][:6]

    # 1. Stream 6 I-SPY2 train cases in parallel over HTTP CDN
    tmp_dir = Path(tempfile.mkdtemp(prefix="v4_hf_qc_"))
    t_all = time.perf_counter()

    def fetch_one(pid: str):
        dest = tmp_dir / f"{pid}_dce.nii.gz"
        dt = download_file(f"{HF_BASE}/{pid}/T0/dce.nii.gz", dest)
        return pid, dest, dest.stat().st_size / (1024 * 1024), dt

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        dl_res = list(ex.map(fetch_one, train_pids))
    total_sec = time.perf_counter() - t_all
    total_mb = sum(r[2] for r in dl_res)

    qc_i2 = []
    fig, axes = plt.subplots(len(dl_res), 3, figsize=(10.5, 3.0 * len(dl_res)), constrained_layout=True)
    for i, (pid, dce_p, mb, _) in enumerate(dl_res):
        dce_img = nib.load(str(dce_p))
        m_img = nib.load(str(p_dir / pid / "T0" / "tumor_mask.nii.gz"))
        meta = json.loads((p_dir / pid / "T0" / "dce_phases.json").read_text(encoding="utf-8"))
        n_ph = int(dce_img.shape[3])
        p0, p1, delay_s = choose_causal_early_idx(n_ph, meta)
        s0 = np.asarray(dce_img.dataobj[..., p0], dtype=np.float32)
        s1 = np.asarray(dce_img.dataobj[..., p1], dtype=np.float32)
        mask = (np.asarray(m_img.dataobj) > 0).astype(np.uint8)
        zooms = [round(float(z), 3) for z in dce_img.header.get_zooms()[:3]]

        pos = s0[s0 > 0]
        anchor = float(np.percentile(pos, 75)) if len(pos) > 0 else 1.0
        pe = np.clip((s1 - s0) / (s0 + 0.05 * anchor), -1.0, 5.0)
        pe_in = float(np.median(pe[mask > 0]))
        fg_out = (s0 > 0.1 * anchor) & (mask == 0)
        pe_out = float(np.median(pe[fg_out])) if fg_out.sum() > 0 else 0.0
        nz = np.argwhere(mask > 0)
        rel_c = [round(float(c / s), 3) for c, s in zip(nz.mean(axis=0), mask.shape)]

        z_mid = int(np.argmax(mask.sum(axis=(0, 1))))
        axes[i, 0].imshow(s0[:, :, z_mid].T, cmap="gray", origin="lower")
        axes[i, 0].set_title(f"{pid} Pre {s0.shape} z={z_mid}", fontsize=8)
        axes[i, 1].imshow(pe[:, :, z_mid].T, cmap="inferno", vmin=0, vmax=2.0, origin="lower")
        axes[i, 1].set_title(f"Early PE (p1={p1}, {delay_s}s)", fontsize=8)
        axes[i, 2].imshow(s1[:, :, z_mid].T, cmap="gray", origin="lower")
        axes[i, 2].contour(mask[:, :, z_mid].T, levels=[0.5], colors="lime", linewidths=1.0)
        axes[i, 2].set_title(f"Ref Mask Overlay (PE_in={pe_in:.2f} vs out={pe_out:.2f})", fontsize=8)
        for j in range(3):
            axes[i, j].axis("off")

        qc_i2.append({
            "pid": pid, "mb": round(mb, 1), "shape": list(s0.shape), "zooms": zooms,
            "n_phases": n_ph, "p0": p0, "p1": p1, "early_delay_s": delay_s,
            "rel_centroid": rel_c, "pe_in": round(pe_in, 3), "pe_out": round(pe_out, 3),
            "affine_max_diff": round(float(np.abs(dce_img.affine - m_img.affine).max()), 6),
        })

    fig.savefig(qc_dir / "ispy2_hf_g1_qc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 2. Verify 4 I-SPY1 cases from local BreastDCEDL_spy1.zip
    i1_sp = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    qc_i1 = []
    fig2, axes2 = plt.subplots(4, 3, figsize=(10.5, 11.5), constrained_layout=True)
    with zipfile.ZipFile(root / "data" / "raw" / "BreastDCEDL_spy1.zip") as zf:
        names = set(zf.namelist())
        ok_i = 0
        for r in i1_sp.itertuples(index=False):
            if ok_i >= 4:
                break
            pid = str(r.patient_key)
            p_pre = f"BreastDCEDL_spy1/spy1_images/{pid}_spy1_vis1_pre.nii.gz"
            p_ear = f"BreastDCEDL_spy1/spy1_images/{pid}_spy1_vis1_early.nii.gz"
            p_msk = f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"
            if not (p_pre in names and p_ear in names and p_msk in names):
                continue
            def read_z(nm):
                b = gzip.decompress(zf.read(nm))
                fh = nib.FileHolder(fileobj=io.BytesIO(b))
                return nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
            im0, im1, imm = read_z(p_pre), read_z(p_ear), read_z(p_msk)
            s0 = np.asarray(im0.dataobj, dtype=np.float32)
            s1 = np.asarray(im1.dataobj, dtype=np.float32)
            mask = (np.asarray(imm.dataobj) > 0).astype(np.uint8)
            pos = s0[s0 > 0]
            anchor = float(np.percentile(pos, 75)) if len(pos) > 0 else 1.0
            pe = np.clip((s1 - s0) / (s0 + 0.05 * anchor), -1.0, 5.0)
            pe_in = float(np.median(pe[mask > 0]))
            pe_out = float(np.median(pe[(s0 > 0.1 * anchor) & (mask == 0)]))
            z_mid = int(np.argmax(mask.sum(axis=(1, 2))))
            axes2[ok_i, 0].imshow(s0[z_mid], cmap="gray")
            axes2[ok_i, 0].set_title(f"{pid} Pre {s0.shape} z={z_mid}", fontsize=8)
            axes2[ok_i, 1].imshow(pe[z_mid], cmap="inferno", vmin=0, vmax=2.0)
            axes2[ok_i, 1].set_title("I-SPY1 Early PE (Full Unilateral FOV)", fontsize=8)
            axes2[ok_i, 2].imshow(s1[z_mid], cmap="gray")
            axes2[ok_i, 2].contour(mask[z_mid], levels=[0.5], colors="lime", linewidths=1.0)
            axes2[ok_i, 2].set_title(f"Mask Overlay (PE_in={pe_in:.2f} vs out={pe_out:.2f})", fontsize=8)
            for j in range(3):
                axes2[ok_i, j].axis("off")
            qc_i1.append({"pid": pid, "shape": list(s0.shape), "pe_in": round(pe_in, 3), "pe_out": round(pe_out, 3)})
            ok_i += 1
    fig2.savefig(qc_dir / "ispy1_zip_g1_qc.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # 3. Blinded QIN-Breast feasibility (ZERO outcome viewing!)
    c = IDCClient()
    idx = c.index
    qin_idx = idx[idx["collection_id"] == "qin_breast"]
    qin_dyn = qin_idx[qin_idx["SeriesDescription"].str.contains("dynamic", case=False, na=False)]
    qin_pts = set(qin_idx["PatientID"].astype(str))
    existing_pts = set(sp2["patient_key"].astype(str)) | set(i1_sp["patient_key"].astype(str)) | set(pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")["patient_key"].astype(str))

    print(json.dumps({
        "hf_ispy2_dl_benchmark": {
            "n_patients": len(dl_res),
            "total_mb": round(total_mb, 1),
            "elapsed_sec": round(total_sec, 1),
            "mb_per_sec": round(total_mb / max(total_sec, 0.1), 2),
            "projected_942_minutes": round((942 * (total_mb / len(dl_res))) / max(total_mb / max(total_sec, 0.1), 1.0) / 60.0, 1),
        },
        "ispy2_qc": qc_i2,
        "ispy1_qc": qc_i1,
        "qin_breast_blinded": {
            "n_patients_idc": len(qin_pts),
            "n_with_dynamic_mr": int(qin_dyn["PatientID"].nunique()),
            "overlap_with_existing_4_cohorts": len(qin_pts & existing_pts),
            "dynamic_gb": round(float(qin_dyn["series_size_MB"].sum()) / 1024.0, 2),
            "outcomes_viewed": False,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
