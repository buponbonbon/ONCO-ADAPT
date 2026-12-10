"""Parallel streaming 3D PK-Habitat extractor for real I-SPY2 + ACRIN-6698 (942 patients, T0 and T1).

Streams 4D dce.nii.gz from Hugging Face CDN (CC BY 4.0), extracts:
  1. Native-resolution 43-D scanner-gain-invariant BPE-Anchored PK-Habitat biophysical features
  2. Compact [3, 24, 48, 48] float16 ROI crop + [1, 24, 48, 48] uint8 tumor mask (.npz, ~350 KB)
  3. Scanner metadata (Manufacturer, MagneticFieldStrength, TR, TE, FlipAngle, acquisition delays)

Immediately deletes temporary raw 4D NIfTI after extraction so local disk stays < 1 GB.
Fully resumable: skips patients whose .npz and feature JSON already exist.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.extract_pk_features import (
    compute_native_pk_habitat_features,
    crop_and_resize_3d_roi,
)

HF_BASE = "https://huggingface.co/datasets/walidk2006/ispy2-t0-t1-dce-nifti/resolve/main"


def _download_to_path(url: str, dest: Path, timeout: Tuple[int, int] = (20, 120)) -> bool:
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False


def _choose_phase_indices(
    n_phases: int,
    phases_json: Dict,
    meta_row: Optional[Dict],
    visit: str,
) -> Tuple[int, int, int]:
    """Select canonical (pre, post_early, post_late) phase indices."""
    if visit == "T0" and meta_row is not None:
        p0 = int(np.clip(int(meta_row["pre"]), 0, n_phases - 1))
        p1 = int(np.clip(int(meta_row["post_early"]), 0, n_phases - 1))
        p2 = int(np.clip(int(meta_row["post_late"]), 0, n_phases - 1))
        if p1 == p0 and n_phases > 1:
            p1 = 1
        if p2 <= p1 and n_phases > 2:
            p2 = n_phases - 1
        return p0, p1, p2

    # For T1 (or fallback): use official UCSF effective delays (~120-180s early, ~450-600s late)
    p0 = 0
    delays_str = phases_json.get("official_effective_delays_s", "")
    delays = None
    if isinstance(delays_str, str) and delays_str.startswith("["):
        try:
            delays = [float(x) for x in json.loads(delays_str)]
        except Exception:
            delays = None

    if delays and len(delays) == n_phases:
        # Early post-contrast closest to 150s (excluding pre=0), late closest to 480s or last
        cands = list(range(1, n_phases))
        p1 = min(cands, key=lambda i: abs(delays[i] - 150.0)) if cands else 0
        cands_late = [i for i in cands if i > p1] or cands
        p2 = min(cands_late, key=lambda i: abs(delays[i] - 480.0)) if cands_late else p1
        return p0, p1, p2

    p1 = min(1, n_phases - 1)
    p2 = n_phases - 1
    return p0, p1, p2


def process_one_patient(
    pid: str,
    visit: str,
    meta_row: Optional[Dict],
    raw_cache_dir: Path,
    out_dir: Path,
) -> Dict:
    npz_path = out_dir / f"{pid}.npz"
    feat_json_path = out_dir / f"{pid}.json"
    if npz_path.exists() and feat_json_path.exists():
        return json.loads(feat_json_path.read_text(encoding="utf-8"))

    # Load or download tiny tumor_mask.nii.gz and dce_phases.json
    p_cache = raw_cache_dir / "patients" / pid / visit
    p_cache.mkdir(parents=True, exist_ok=True)
    mask_path = p_cache / "tumor_mask.nii.gz"
    json_path = p_cache / "dce_phases.json"

    if not json_path.exists():
        _download_to_path(f"{HF_BASE}/{pid}/{visit}/dce_phases.json", json_path)
    if not mask_path.exists():
        if not _download_to_path(f"{HF_BASE}/{pid}/{visit}/tumor_mask.nii.gz", mask_path):
            return {"patient_key": pid, "visit": visit, "status": "missing_mask"}

    phases_json = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dce = Path(tmpdir) / "dce.nii.gz"
        ok = _download_to_path(f"{HF_BASE}/{pid}/{visit}/dce.nii.gz", tmp_dce)
        if not ok:
            return {"patient_key": pid, "visit": visit, "status": "missing_dce"}

        try:
            dce_img = nib.load(str(tmp_dce))
            mask_img = nib.load(str(mask_path))

            zooms = tuple(float(z) for z in dce_img.header.get_zooms()[:3])
            tmask = np.asarray(mask_img.dataobj, dtype=np.float32)

            if dce_img.ndim != 4:
                return {"patient_key": pid, "visit": visit, "status": f"unexpected_ndim_{dce_img.ndim}"}

            n_phases = int(dce_img.shape[3])
            p0, p1, p2 = _choose_phase_indices(n_phases, phases_json, meta_row, visit)

            # Slice ONLY the 3 canonical phases via dataobj to keep RAM tiny!
            s_pre = np.asarray(dce_img.dataobj[..., p0], dtype=np.float32)
            s_early = np.asarray(dce_img.dataobj[..., p1], dtype=np.float32)
            s_late = np.asarray(dce_img.dataobj[..., p2], dtype=np.float32)

            if tmask.shape != s_pre.shape:
                return {"patient_key": pid, "visit": visit, "status": f"shape_mismatch_{tmask.shape}_vs_{s_pre.shape}"}

            feats = compute_native_pk_habitat_features(s_pre, s_early, s_late, tmask, zooms)
            vol_f16, msk_u8 = crop_and_resize_3d_roi(s_pre, s_early, s_late, tmask, out_dhw=(24, 48, 48))

            np.savez_compressed(npz_path, vol=vol_f16, mask=msk_u8)

            # Also extract clean scanner/kinetics metadata from dce_phases.json
            t_means = phases_json.get("tumour_mean_per_phase", [])
            row = {
                "patient_key": pid,
                "cohort": "spy2",
                "visit": visit,
                "status": "ok",
                "n_phases_total": n_phases,
                "p_pre": p0,
                "p_early": p1,
                "p_late": p2,
                "scanner_vendor": str(phases_json.get("Manufacturer", "UNKNOWN")),
                "field_strength": str(phases_json.get("MagneticFieldStrength", "UNKNOWN")),
                "json_n_curve_pts": len(t_means) if isinstance(t_means, list) else 0,
                **feats,
            }
            feat_json_path.write_text(json.dumps(row), encoding="utf-8")
            return row
        except Exception as exc:
            return {"patient_key": pid, "visit": visit, "status": f"error: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visit", choices=["T0", "T1"], default="T0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick testing (0 = all)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_cache_dir = root / "data" / "raw" / "ispy2_t0_t1"
    meta_df = pd.read_csv(root / "data" / "raw" / "BreastDCEDL_metadata_min_crop.csv")
    meta_spy2 = meta_df[meta_df["dataset"] == "spy2"].set_index("pid").to_dict(orient="index")

    series_df = pd.read_csv(raw_cache_dir / "series_list.csv")
    pids = sorted(series_df["Patient ID"].dropna().astype(str).unique().tolist())
    if args.limit > 0:
        pids = pids[: args.limit]

    out_dir = root / "data" / "processed" / f"ispy2_{args.visit.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = []
    ok_count = 0
    fail_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(process_one_patient, pid, args.visit, meta_spy2.get(pid), raw_cache_dir, out_dir): pid
            for pid in pids
        }
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            res = fut.result()
            results.append(res)
            if res.get("status") == "ok":
                ok_count += 1
            else:
                fail_count += 1
            if idx % 25 == 0 or idx == len(pids):
                elapsed = max(1e-3, time.perf_counter() - t0)
                rate = idx / elapsed
                eta_min = (len(pids) - idx) / max(rate, 1e-6) / 60.0
                print(
                    f"[ISPY2-{args.visit}] {idx}/{len(pids)} ({ok_count} ok, {fail_count} fail) "
                    f"@ {rate:.2f} pts/s | ETA: {eta_min:.1f} min",
                    flush=True,
                )

    ok_rows = [r for r in results if r.get("status") == "ok"]
    feat_df = pd.DataFrame(ok_rows)
    feat_path = root / "data" / "processed" / f"ispy2_{args.visit.lower()}_pk_features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    summary = {
        "cohort": f"ispy2_{args.visit}",
        "total_requested": len(pids),
        "extracted_ok": ok_count,
        "failed_count": fail_count,
        "failed_samples": [r for r in results if r.get("status") != "ok"][:10],
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (root / "reports" / f"g0_ispy2_{args.visit.lower()}_extraction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
