"""Resilient Zenodo BreastDCEDL downloader with checksum verification and speed benchmark.

Downloads ONLY explicitly requested files to G:/ONCO-ADAPT-DATA/raw (outside git repo).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

RECORD_ID = "18114231"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"


def fetch_record_manifest() -> dict[str, dict]:
    r = requests.get(API_URL, timeout=30)
    r.raise_for_status()
    data = r.json()
    manifest = {}
    for f in data.get("files", []):
        manifest[f["key"]] = {
            "url": f["links"]["self"],
            "size": int(f["size"]),
            "checksum": f.get("checksum", ""),
        }
    return manifest


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(key: str, meta: dict, dest_dir: Path) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / key
    expected_size = meta["size"]
    expected_md5 = meta["checksum"].replace("md5:", "") if meta["checksum"].startswith("md5:") else ""

    if out_path.exists() and out_path.stat().st_size == expected_size:
        if not expected_md5 or md5_file(out_path) == expected_md5:
            print(f"[SKIP] {key} already verified ({expected_size / 1e6:.1f} MB)", flush=True)
            return {"key": key, "status": "cached_verified", "size_bytes": expected_size, "path": str(out_path)}

    # Support HTTP Range resume if partial download exists
    existing = out_path.stat().st_size if out_path.exists() else 0
    if existing > expected_size:
        out_path.unlink()
        existing = 0

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    t0 = time.perf_counter()
    mode = "ab" if existing > 0 else "wb"

    with requests.get(meta["url"], headers=headers, stream=True, timeout=(30, 120)) as r:
        if existing > 0 and r.status_code != 206:
            existing = 0
            mode = "wb"
        r.raise_for_status()
        downloaded = existing
        last_log = t0
        with out_path.open(mode) as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = time.perf_counter()
                if now - last_log >= 10.0:
                    mb_s = (downloaded - existing) / max(1e-3, now - t0) / 1e6
                    pct = 100.0 * downloaded / max(1, expected_size)
                    print(f"[DL] {key}: {pct:.1f}% ({downloaded / 1e6:.1f}/{expected_size / 1e6:.1f} MB) @ {mb_s:.2f} MB/s", flush=True)
                    last_log = now

    elapsed = max(1e-3, time.perf_counter() - t0)
    mb_s = (out_path.stat().st_size - existing) / elapsed / 1e6
    actual_md5 = md5_file(out_path) if expected_md5 else ""
    md5_ok = (not expected_md5) or (actual_md5 == expected_md5)
    status = "verified" if (out_path.stat().st_size == expected_size and md5_ok) else "checksum_mismatch"
    print(f"[DONE] {key}: {status} in {elapsed:.1f}s ({mb_s:.2f} MB/s)", flush=True)
    return {
        "key": key,
        "status": status,
        "size_bytes": out_path.stat().st_size,
        "speed_mb_s": round(mb_s, 2),
        "elapsed_s": round(elapsed, 2),
        "md5_ok": md5_ok,
        "path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=str, default=r"G:\ONCO-ADAPT-DATA\raw")
    parser.add_argument("--files", nargs="+", required=True)
    args = parser.parse_args()

    manifest = fetch_record_manifest()
    dest = Path(args.dest)
    results = []
    for key in args.files:
        if key not in manifest:
            raise KeyError(f"File '{key}' not found in Zenodo record {RECORD_ID}. Available: {list(manifest.keys())}")
        results.append(download_file(key, manifest[key], dest))

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
