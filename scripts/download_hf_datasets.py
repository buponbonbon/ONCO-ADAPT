"""Parallel downloader for real I-SPY2 T0+T1 metadata/kinetics/3D-masks and I-SPY1 3D DCE-MRI.

Sources (all public CC BY 4.0 / CC BY 3.0 TCIA derivatives on Hugging Face CDN):
  1. walidk2006/ispy2-t0-t1-dce-nifti (942 patients, T0 & T1 DCE-MRI, masks, dce_phases.json)
  2. naomifridman/BreastDCEDL_ISPY (BreastDCEDL_spy1.zip — 172 I-SPY1 patients, 3.0 GB)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import pandas as pd
import requests


HF_ISPY2_BASE = "https://huggingface.co/datasets/walidk2006/ispy2-t0-t1-dce-nifti/resolve/main"
HF_ISPY1_ZIP = "https://huggingface.co/datasets/naomifridman/BreastDCEDL_ISPY/resolve/main/BreastDCEDL_spy1.zip"


def download_small_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                dest.write_bytes(r.content)
                return True
            if r.status_code == 404:
                return False
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return False


def download_large_file_parallel(url: str, dest: Path, num_workers: int = 8) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])

    if dest.exists() and dest.stat().st_size == total_size:
        print(f"[SKIP] {dest.name} already complete ({total_size / 1e9:.2f} GB)", flush=True)
        return {"file": dest.name, "size_gb": round(total_size / 1e9, 3), "status": "cached"}

    # Split into 32 MB chunks for fast parallel range download + clean resume
    chunk_size = 32 * 1024 * 1024
    parts_dir = dest.parent / f".parts_{dest.stem}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    ranges = []
    idx = 0
    for start in range(0, total_size, chunk_size):
        end = min(total_size - 1, start + chunk_size - 1)
        ranges.append((idx, start, end))
        idx += 1

    def fetch_part(item: tuple[int, int, int]) -> int:
        p_idx, s, e = item
        part_path = parts_dir / f"part_{p_idx:04d}.bin"
        expected = e - s + 1
        if part_path.exists() and part_path.stat().st_size == expected:
            return expected
        for attempt in range(4):
            try:
                r = requests.get(url, headers={"Range": f"bytes={s}-{e}"}, timeout=(20, 120))
                if r.status_code in (200, 206) and len(r.content) == expected:
                    part_path.write_bytes(r.content)
                    return expected
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed downloading range {s}-{e} for {dest.name}")

    t0 = time.perf_counter()
    done_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = [ex.submit(fetch_part, r) for r in ranges]
        for fut in concurrent.futures.as_completed(futs):
            done_bytes += fut.result()
            elapsed = max(1e-3, time.perf_counter() - t0)
            if done_bytes % (chunk_size * 4) < chunk_size or done_bytes == total_size:
                print(
                    f"[DL-PAR] {dest.name}: {100.0 * done_bytes / total_size:.1f}% "
                    f"({done_bytes / 1e9:.2f}/{total_size / 1e9:.2f} GB) @ {done_bytes / elapsed / 1e6:.2f} MB/s",
                    flush=True,
                )

    # Assemble parts into final archive
    with dest.open("wb") as out_f:
        for p_idx, _, _ in ranges:
            part_path = parts_dir / f"part_{p_idx:04d}.bin"
            out_f.write(part_path.read_bytes())
            part_path.unlink()
    parts_dir.rmdir()

    elapsed = max(1e-3, time.perf_counter() - t0)
    speed = total_size / elapsed / 1e6
    print(f"[DONE] {dest.name}: {total_size / 1e9:.2f} GB in {elapsed:.1f}s ({speed:.2f} MB/s)", flush=True)
    return {"file": dest.name, "size_gb": round(total_size / 1e9, 3), "elapsed_s": round(elapsed, 1), "speed_mb_s": round(speed, 2)}


def fetch_ispy2_kinetics_and_masks(out_dir: Path, num_workers: int = 16) -> dict:
    """Download series_list.csv + T0/T1 dce_phases.json + T0/T1 tumor_mask.nii.gz for all 942 patients (~80 MB)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    series_csv = out_dir / "series_list.csv"
    download_small_file(f"{HF_ISPY2_BASE}/series_list.csv", series_csv)
    download_small_file(f"{HF_ISPY2_BASE}/conversion_log.csv", out_dir / "conversion_log.csv")

    df = pd.read_csv(series_csv)
    patients = sorted(df["Patient ID"].dropna().astype(str).unique().tolist())

    tasks = []
    for pid in patients:
        for tp in ("T0", "T1"):
            for fname in ("dce_phases.json", "tumor_mask.nii.gz"):
                url = f"{HF_ISPY2_BASE}/{pid}/{tp}/{fname}"
                dest = out_dir / "patients" / pid / tp / fname
                tasks.append((url, dest))

    t0 = time.perf_counter()
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(lambda args: download_small_file(*args), tasks):
            if res:
                ok += 1
    elapsed = time.perf_counter() - t0
    summary = {
        "n_patients": len(patients),
        "total_files_requested": len(tasks),
        "files_downloaded_ok": ok,
        "elapsed_s": round(elapsed, 1),
    }
    print("[DONE] ISPY2 T0+T1 kinetics & 3D masks:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ispy2_meta_masks", "ispy1_zip", "both"], required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1] / "data" / "raw"
    if args.mode in ("ispy2_meta_masks", "both"):
        fetch_ispy2_kinetics_and_masks(root / "ispy2_t0_t1", num_workers=max(12, args.workers))
    if args.mode in ("ispy1_zip", "both"):
        download_large_file_parallel(HF_ISPY1_ZIP, root / "BreastDCEDL_spy1.zip", num_workers=args.workers)


if __name__ == "__main__":
    main()
