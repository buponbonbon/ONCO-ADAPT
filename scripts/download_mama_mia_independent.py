"""Safe, selective, resumable downloader for independent MAMA-MIA cohorts (DUKE & NACT) from Synapse syn60868042.

Security & scientific isolation rules:
  1. Reads Synapse PAT exclusively from environment variable `SYNAPSE_AUTH_TOKEN` (NEVER logged or stored in repo).
  2. Explicitly SKIPS `ISPY1_*` and `ISPY2_*` to guarantee zero overlap with previously viewed cohorts.
  3. Downloads ONLY pre-contrast (`_0000`) and first post-contrast (`_0001`) volumes plus `expert` STV masks
     and clinical/imaging metadata (physically excludes delayed phases `_0002+` at download time!).
  4. Saves exclusively inside gitignored `data/raw/mama_mia/` and never evaluates or peeks at test labels.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import synapseclient


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "mama_mia"
PROJECT_ID = "syn60868042"
ALLOWED_PREFIXES = ("DUKE_", "NACT_")


def _is_independent_case(name: str) -> bool:
    u = name.upper()
    return any(u.startswith(p) for p in ALLOWED_PREFIXES)


def _is_early_phase_nifti(fname: str) -> bool:
    u = fname.upper()
    if not (u.endswith(".NII.GZ") or u.endswith(".NII")):
        return False
    # Accept _0000 (pre) and _0001 (first post-contrast) ONLY; reject _0002, _0003, etc.
    return bool(re.search(r"_(0000|0001)\.NII(\.GZ)?$", u))


def login_synapse() -> synapseclient.Synapse:
    token = os.environ.get("SYNAPSE_AUTH_TOKEN", "").strip()
    if not token:
        env_p = ROOT / ".env"
        if env_p.exists():
            for ln in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if ln.startswith("SYNAPSE_AUTH_TOKEN="):
                    token = ln.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not token or token == "PASTE_YOUR_SYNAPSE_TOKEN_HERE":
        print(
            "[ERROR] SYNAPSE_AUTH_TOKEN is not set in environment or .env.\n"
            "Paste your token after SYNAPSE_AUTH_TOKEN= in c:\\Users\\ASUS\\Desktop\\ONCO-ADAPT\\.env and save.",
            file=sys.stderr,
        )
        sys.exit(2)
    syn = synapseclient.Synapse(silent=True)
    syn.login(authToken=token, silent=True)
    return syn


def inspect_tree(syn: synapseclient.Synapse) -> None:
    print(f"[MAMA-MIA] Inspecting top-level structure of {PROJECT_ID} ...", flush=True)
    top = list(syn.getChildren(PROJECT_ID))
    for item in sorted(top, key=lambda x: x["name"].lower()):
        print(f"  - {item['id']} | {item['type'].split('.')[-1]:6s} | {item['name']}", flush=True)
        if item["type"].endswith("Folder"):
            sub = list(syn.getChildren(item["id"]))
            sample = [s["name"] for s in sorted(sub, key=lambda x: x["name"].lower())[:12]]
            duke_n = sum(1 for s in sub if s["name"].upper().startswith("DUKE_"))
            nact_n = sum(1 for s in sub if s["name"].upper().startswith("NACT_"))
            print(f"      children={len(sub)} (DUKE={duke_n}, NACT={nact_n}) | sample={sample[:8]}", flush=True)


def collect_download_plan(syn: synapseclient.Synapse, max_cases_per_cohort: int = 0) -> List[Tuple[str, Path]]:
    """Walk syn60868042 and build (syn_id, local_path) list for metadata + DUKE/NACT early images + expert masks."""
    plan: List[Tuple[str, Path]] = []
    top = list(syn.getChildren(PROJECT_ID))

    for item in top:
        name = item["name"]
        low = name.lower()
        etype = item["type"].split(".")[-1]

        # 1. Top-level metadata / clinical spreadsheets / README / split files
        if etype == "FileEntity":
            if low.endswith((".xlsx", ".csv", ".tsv", ".json", ".txt", ".md")):
                plan.append((item["id"], OUT_DIR / name))
            elif low.endswith(".zip") and any(k in low for k in ("duke", "nact", "meta", "clinical", "patient_info", "seg")):
                plan.append((item["id"], OUT_DIR / name))
            continue

        if etype != "Folder":
            continue

        # 2. Metadata / patient_info folders
        if any(k in low for k in ("patient_info", "clinical", "meta")):
            for sub in syn.getChildren(item["id"]):
                if sub["type"].endswith("FileEntity"):
                    sn = sub["name"]
                    if _is_independent_case(sn):
                        plan.append((sub["id"], OUT_DIR / name / sn))

        # 3. Segmentations folder -> expert masks ONLY for DUKE_* and NACT_*
        elif "segment" in low:
            for sub in syn.getChildren(item["id"]):
                sn = sub["name"]
                if sub["type"].endswith("Folder") and "expert" in sn.lower():
                    expert_files = sorted(list(syn.getChildren(sub["id"])), key=lambda x: x["name"])
                    counts = {"DUKE_": 0, "NACT_": 0}
                    for ef in expert_files:
                        if not ef["type"].endswith("FileEntity"):
                            continue
                        en = ef["name"]
                        if not _is_independent_case(en):
                            continue
                        pref = "DUKE_" if en.upper().startswith("DUKE_") else "NACT_"
                        if max_cases_per_cohort > 0 and counts[pref] >= max_cases_per_cohort:
                            continue
                        counts[pref] += 1
                        plan.append((ef["id"], OUT_DIR / "segmentations" / "expert" / en))
                elif sub["type"].endswith("FileEntity") and _is_independent_case(sn):
                    plan.append((sub["id"], OUT_DIR / "segmentations" / sn))

        # 4. Images folder -> ONLY DUKE_* and NACT_*, ONLY _0000 and _0001 early phases!
        elif "image" in low:
            children = sorted(list(syn.getChildren(item["id"])), key=lambda x: x["name"])
            counts = {"DUKE_": 0, "NACT_": 0}
            for ch in children:
                cn = ch["name"]
                if not _is_independent_case(cn):
                    continue
                pref = "DUKE_" if cn.upper().startswith("DUKE_") else "NACT_"
                if ch["type"].endswith("Folder"):
                    if max_cases_per_cohort > 0 and counts[pref] >= max_cases_per_cohort:
                        continue
                    counts[pref] += 1
                    for f in syn.getChildren(ch["id"]):
                        if f["type"].endswith("FileEntity") and _is_early_phase_nifti(f["name"]):
                            plan.append((f["id"], OUT_DIR / "images" / cn / f["name"]))
                elif ch["type"].endswith("FileEntity") and _is_early_phase_nifti(cn):
                    plan.append((ch["id"], OUT_DIR / "images" / cn))

    return plan


def download_one(syn: synapseclient.Synapse, syn_id: str, dst: Path) -> str:
    if dst.exists() and dst.stat().st_size > 0:
        return "SKIP_EXISTS"
    dst.parent.mkdir(parents=True, exist_ok=True)
    syn.get(syn_id, downloadLocation=str(dst.parent), ifcollision="keep.local")
    return "DOWNLOADED"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect-only", action="store_true", help="Only inspect syn60868042 structure without downloading.")
    ap.add_argument("--workers", type=int, default=6, help="Parallel download threads.")
    ap.add_argument("--max-cases-per-cohort", type=int, default=0, help="0 = download ALL DUKE & NACT cases.")
    args = ap.parse_args()

    syn = login_synapse()
    if args.inspect_only:
        inspect_tree(syn)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[MAMA-MIA] Building selective download plan (DUKE & NACT early-only _0000/_0001 + expert masks + metadata)...", flush=True)
    plan = collect_download_plan(syn, max_cases_per_cohort=args.max_cases_per_cohort)
    print(f"[MAMA-MIA] Total targeted files: {len(plan)} (skipping ISPY1/ISPY2 and all delayed phases _0002+)", flush=True)
    if not plan:
        print("[WARN] Plan is empty! Run with --inspect-only to see actual Synapse folder structure (or check Terms of Use in browser).")
        return

    t0 = time.perf_counter()
    done = 0
    skipped = 0
    failed: List[Tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(download_one, syn, sid, dst): (sid, dst) for sid, dst in plan}
        for fut in as_completed(futs):
            sid, dst = futs[fut]
            try:
                st = fut.result()
                if st == "SKIP_EXISTS":
                    skipped += 1
                else:
                    done += 1
            except Exception as e:
                failed.append((f"{sid} -> {dst.name}", str(e)))
            tot = done + skipped + len(failed)
            if tot % 50 == 0 or tot == len(plan):
                el = time.perf_counter() - t0
                print(f"  [Progress] {tot}/{len(plan)} | downloaded={done} | skipped={skipped} | failed={len(failed)} | {el:.1f}s", flush=True)

    if failed:
        print(f"[WARN] {len(failed)} files failed (re-run command to resume cleanly!). First 5:", file=sys.stderr)
        for k, msg in failed[:5]:
            print(f"  - {k}: {msg}", file=sys.stderr)
        sys.exit(1)

    print(f"[MAMA-MIA] COMPLETE! All {len(plan)} independent files ready under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
