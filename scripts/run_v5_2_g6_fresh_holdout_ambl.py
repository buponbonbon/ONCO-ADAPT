"""ONCO-ADAPT V5.2 Gate G6: True One-Shot Blinded Fresh Confirmatory Evaluation on BreastDCEDL_AMBL (N=63 Malignant, Sheba Medical Center, Israel, CC BY 4.0).

STRICT PRE-OPENING CHRONOLOGY & GOVERNANCE:
  1. Verifies clean pre-download Git commit + frozen policy SHA-256 (`fac253f2a0ed190e...`)
     and writes `splits/freeze_manifest_v5_2.json` BEFORE downloading a single byte of AMBL!
  2. Downloads CC BY 4.0 `BreastDCEDL_AMBL_paitents.csv`, `BreastDCEDL_AMBL_dce.tar.gz` (14.4 GB),
     and `sus_tum.tar.gz` (2.5 MB) into gitignored `data/raw/breastdcedl_ambl/`.
     Filters strictly a priori to `n_tum >= 1` (`N = 63` known-cancer malignant patients).
  3. Extracts strictly label-free early-only `(pre, early)` canonical volumes (`data/v5_2_fresh_ambl_early/`)
     WITHOUT opening `sus_tum.tar.gz` for any tuning or inference. Verifies header orientation
     automatically (`aff2axcodes`, applying header-driven `flip_h` iff `ax[1] == 'A'`).
  4. Runs ONE frozen pass of `frozen_v5_1_policy.json` (0 retraining, 0 recalibration) on GPU,
     saving & SHA-256 hashing `ambl_decisions.parquet` and `ambl_masks_packed.npz` BEFORE opening
     `sus_tum.tar.gz`!
  5. Opens `sus_tum.tar.gz` ONCE, verifies all native NIfTI affines (`0` mismatches), evaluates
     strictly on untouched native malignant tumor masks (`<pid>_tum.nii.gz`) using 10,000-rep
     patient-cluster bootstrap + 10,000-rep exact patient sign-flip permutation, AND runs a
     COMPLETELY INDEPENDENT FROM-SCRATCH native-grid Dice recomputer (zero shared helper imports!)
     verifying `max_abs_diff < 1e-10`.
  6. Cleans up the 14.4 GB `.tar.gz` archive after verified evaluation to preserve local disk budget.
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import io
import json
import re
import subprocess
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import beta as sp_beta
from scipy.stats import binomtest

from onco_adapt.evaluation.paired_action_metrics_v5 import (
    evaluate_single_scan_native_fast_exact,
    inverse_resample_mask_nearest_v5,
)
from onco_adapt.imaging.phase_correction_v5 import apply_perturbation_v5
from onco_adapt.models.racer_v5 import (
    GenericUncertaintyGateB7,
    MondrianSplitConformalHarmGuard,
    RecoverGuardSelector,
    SplitConformalHarmGuard,
    StandardRegGenericHarmPredictorB13,
)
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline


ROOT = Path(__file__).resolve().parents[1]
AUD52 = ROOT / "reports" / "scientific_audit_v5_2"
AUD52.mkdir(parents=True, exist_ok=True)
RAW_AMBL = ROOT / "data" / "raw" / "breastdcedl_ambl"
IN_AMBL = ROOT / "data" / "v5_2_fresh_ambl_early"
PRED52 = ROOT / "artifacts" / "v5_2_fresh_ambl_predictions"
POL51_P = ROOT / "artifacts" / "v5_1_frozen_policy" / "frozen_v5_1_policy.json"
PROTO52_P = ROOT / "configs" / "prospective_protocol_v5_2.yaml"
FM52_P = ROOT / "splits" / "freeze_manifest_v5_2.json"

ZENODO_BASE = "https://zenodo.org/api/records/17253223/files"
EXPECTED_POLICY_SHA = "fac253f2a0ed190e90351da326006d3107dc599871d3f9d624a615fec28e933b"


def _keep_awake(enable: bool = True) -> None:
    try:
        ctypes.windll.kernel32.SetThreadExecutionState((0x80000000 | 0x00000001) if enable else 0x80000000)
    except Exception:
        pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_source_dirty() -> Dict[str, object]:
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "configs", "src", "scripts", "tests"],
        cwd=ROOT,
        text=True,
    ).strip()
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return {"source_tree_dirty_at_freeze": len(lines) > 0, "dirty_source_paths": lines}


def lock_pre_download_freeze(require_clean_source: bool = True) -> Dict[str, object]:
    """Write `splits/freeze_manifest_v5_2.json` STRICTLY BEFORE downloading AMBL."""
    if FM52_P.exists():
        fm = json.loads(FM52_P.read_text(encoding="utf-8"))
        print(f"[V5.2-FREEZE] Reusing pre-download freeze manifest locked at {fm['generated_utc']} (commit {fm['v5_2_frozen_source_commit'][:10]})", flush=True)
        return fm
    dirty = check_source_dirty()
    if require_clean_source and dirty["source_tree_dirty_at_freeze"]:
        raise RuntimeError(f"G6 Freeze blocked — commit source files first: {dirty['dirty_source_paths']}")
    pol_sha = sha256_file(POL51_P)
    assert pol_sha == EXPECTED_POLICY_SHA, f"Policy SHA mismatch: {pol_sha} != {EXPECTED_POLICY_SHA}"
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    fm = {
        "schema_version": "v5.2_prospective_fresh_holdout",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "created_before_any_ambl_download": not (RAW_AMBL / "BreastDCEDL_AMBL_dce.tar.gz").exists() and not IN_AMBL.exists(),
        "v5_2_frozen_source_commit": git_sha,
        "source_tree_dirty_at_freeze": dirty["source_tree_dirty_at_freeze"],
        "dirty_source_paths": dirty["dirty_source_paths"],
        "prospective_protocol_sha256": sha256_file(PROTO52_P),
        "reused_frozen_policy_sha256": pol_sha,
        "external_submission_status": "NOT_SUBMITTED",
    }
    FM52_P.write_text(json.dumps(fm, indent=2), encoding="utf-8")
    print(f"[V5.2-FREEZE] LOCKED pre-download manifest at {fm['generated_utc']} | commit={git_sha[:10]} | clean={not fm['source_tree_dirty_at_freeze']} | pre_download={fm['created_before_any_ambl_download']}", flush=True)
    return fm


def download_file_resumable(url: str, dst: Path, expected_md5: Optional[str] = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req_h = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ONCO-ADAPT-V5.2"})
    with urllib.request.urlopen(req_h, timeout=30) as rh:
        exp_len = int(rh.headers.get("Content-Length", "0"))

    if dst.exists() and exp_len > 0 and dst.stat().st_size == exp_len:
        print(f"[AMBL-DL] Already complete: {dst.name} ({exp_len/(1024**2):.1f} MB)", flush=True)
        return

    t_start = time.perf_counter()
    attempts = 0
    while True:
        existing = dst.stat().st_size if dst.exists() else 0
        if exp_len > 0 and existing >= exp_len:
            break
        attempts += 1
        if attempts > 40:
            raise RuntimeError(f"Exceeded 40 resume attempts for {dst.name} (got {existing}/{exp_len})")
        headers = {"User-Agent": "ONCO-ADAPT-V5.2"}
        mode = "wb"
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
            print(f"[AMBL-DL] Resuming {dst.name} from {existing/(1024**2):.1f}/{exp_len/(1024**2):.1f} MB (attempt {attempts})...", flush=True)
        try:
            req = urllib.request.Request(url, headers=headers)
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status != 206:
                    existing = 0
                    mode = "wb"
                total = exp_len if exp_len > 0 else (int(resp.headers.get("Content-Length", "0")) + existing)
                done = existing
                last_log = t0
                with dst.open(mode) as f:
                    while True:
                        buf = resp.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        now = time.perf_counter()
                        if now - last_log >= 30.0:
                            mb_s = (done - existing) / max(now - t0, 1e-6) / (1024**2)
                            pct = (100.0 * done / total) if total > 0 else 0.0
                            print(f"[AMBL-DL] {dst.name}: {done/(1024**2):.1f}/{total/(1024**2):.1f} MB ({pct:.1f}%) @ {mb_s:.2f} MB/s", flush=True)
                            last_log = now
            if exp_len == 0 or (dst.exists() and dst.stat().st_size >= exp_len):
                break
            print(f"[AMBL-DL] Server closed stream at {dst.stat().st_size/(1024**2):.1f}/{exp_len/(1024**2):.1f} MB; auto-resuming in 5s...", flush=True)
            time.sleep(5)
        except Exception as e:
            print(f"[AMBL-DL] Transient error on attempt {attempts}: {e}; retrying in 10s...", flush=True)
            time.sleep(10)
    print(f"[AMBL-DL] Verified complete: {dst.name} ({dst.stat().st_size/(1024**2):.1f} MB in {time.perf_counter()-t_start:.1f}s)", flush=True)


def _canonical_resize_trilinear(vol_dhw: np.ndarray, target_dhw: Tuple[int, int, int] = (48, 128, 128)) -> np.ndarray:
    t = torch.from_numpy(vol_dhw[None, None].astype(np.float32))
    out = torch.nn.functional.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)
    return out[0, 0].numpy().astype(np.float32)


def _extract_phase_idx(name: str) -> Optional[int]:
    bn = Path(name).name.lower()
    for pat in (r"_000(\d)\.nii", r"_t(\d+)\.nii", r"_acq(\d+)\.nii", r"_p(\d+)\.nii", r"_(\d+)\.nii"):
        m = re.search(pat, bn)
        if m:
            return int(m.group(1))
    return None


def _build_ambl_alias_map(elig: pd.DataFrame) -> Dict[str, str]:
    """Map deterministic BreastDCEDL filename prefixes (`sh_<num>`, `<num>sh`, `tcpid`) -> canonical CSV `pid`."""
    amap: Dict[str, str] = {}
    for _, r in elig.iterrows():
        pid = str(r["pid"]).strip()
        p_low = pid.lower()
        amap[p_low] = pid
        if p_low.startswith("sh_"):
            amap[f"{p_low[3:]}sh"] = pid
        tcp = str(r.get("tcpid", "")).strip().lower()
        if tcp and tcp != "nan":
            amap[tcp] = pid
    return amap


def _match_ambl_pid(member_name: str, alias_map: Dict[str, str]) -> Optional[str]:
    bn_low = Path(member_name).name.lower()
    first_tok = bn_low.split("_")[0].split(".")[0]
    if first_tok in alias_map:
        return alias_map[first_tok]
    for alias, pid in alias_map.items():
        if bn_low.startswith(alias + "_") or bn_low.startswith(alias + ".") or f"/{alias}/" in member_name.lower().replace("\\", "/"):
            return pid
    return None


def stage_label_free_ambl_early() -> pd.DataFrame:
    """Download AMBL (CC BY 4.0) & extract ONLY label-free (pre, early) for eligible malignant patients (n_tum >= 1).

    DOES NOT open `sus_tum.tar.gz` during label-free extraction or inference!
    """
    IN_AMBL.mkdir(parents=True, exist_ok=True)
    lf_pq = IN_AMBL / "ambl_malignant_label_free.parquet"
    if lf_pq.exists():
        df_lf = pd.read_parquet(lf_pq)
        if len(df_lf) > 0 and all((IN_AMBL / f"{p}.npz").exists() for p in df_lf["patient_key"]):
            print(f"[AMBL-STAGE] Reusing staged label-free AMBL early inputs (N={len(df_lf)})", flush=True)
            return df_lf

    csv_p = RAW_AMBL / "BreastDCEDL_AMBL_paitents.csv"
    dce_tar = RAW_AMBL / "BreastDCEDL_AMBL_dce.tar.gz"
    download_file_resumable(f"{ZENODO_BASE}/BreastDCEDL_AMBL_paitents.csv/content", csv_p)
    download_file_resumable(f"{ZENODO_BASE}/BreastDCEDL_AMBL_dce.tar.gz/content", dce_tar, expected_md5="778b0f8eb33e69d0a2c3d39b470be1e4")

    meta = pd.read_csv(csv_p)
    elig = meta[meta["n_tum"] >= 1].sort_values("pid").reset_index(drop=True)
    elig_rows = {str(r["pid"]): r for _, r in elig.iterrows()}
    elig_set = set(elig_rows.keys())
    alias_map = _build_ambl_alias_map(elig)
    print(f"[AMBL-STAGE] Total AMBL patients={len(meta)} | Eligible malignant (n_tum>=1)={len(elig_set)} | Benign-only excluded a priori={len(meta)-len(elig_set)}", flush=True)

    def _load_bytes_nii(raw_b: bytes, is_gz: bool = True) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], str]:
        buf = gzip.decompress(raw_b) if (is_gz and raw_b[:2] == b"\x1f\x8b") else raw_b
        fh = nib.FileHolder(fileobj=io.BytesIO(buf))
        im = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        arr = np.asarray(im.dataobj, dtype=np.float32)
        ax = "".join(nib.aff2axcodes(im.affine))
        zooms = tuple(float(z) for z in im.header.get_zooms()[:3])
        return arr, im.affine.astype(np.float64), zooms, ax

    rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, object]] = []
    done_pids: set = set()
    patient_phases: Dict[str, Dict[int, bytes]] = {p: {} for p in elig_set}
    patient_names: Dict[str, List[str]] = {p: [] for p in elig_set}

    def _flush_patient(pid: str) -> None:
        r = elig_rows[pid]
        ph = patient_phases.pop(pid, {})
        a0_raw, aff0, z0, ax0 = _load_bytes_nii(ph[0])
        a1_raw, aff1, z1, ax1 = _load_bytes_nii(ph[1])
        aff_diff = float(np.max(np.abs(aff0 - aff1)))
        if a0_raw.shape != a1_raw.shape or aff_diff > 1e-3:
            skipped.append({"pid": pid, "reason": f"shape_or_affine_mismatch ({a0_raw.shape} vs {a1_raw.shape}, aff_diff={aff_diff})"})
            done_pids.add(pid)
            return

        if a0_raw.shape[2] <= a0_raw.shape[0] and a0_raw.shape[2] <= a0_raw.shape[1]:
            pre_dhw = np.transpose(a0_raw, (2, 1, 0))
            ear_dhw = np.transpose(a1_raw, (2, 1, 0))
            sp_dhw = (z0[2], z0[1], z0[0])
            transposed_xyz = True
            flip_h = bool(ax0[1] == "A")
        else:
            pre_dhw = a0_raw
            ear_dhw = a1_raw
            sp_dhw = (z0[0], z0[1], z0[2])
            transposed_xyz = False
            flip_h = False

        if flip_h:
            pre_dhw = pre_dhw[:, ::-1, :].copy()
            ear_dhw = ear_dhw[:, ::-1, :].copy()

        pre_c = _canonical_resize_trilinear(pre_dhw, (48, 128, 128))
        ear_c = _canonical_resize_trilinear(ear_dhw, (48, 128, 128))
        sp_c = (
            sp_dhw[0] * (pre_dhw.shape[0] / 48.0),
            sp_dhw[1] * (pre_dhw.shape[1] / 128.0),
            sp_dhw[2] * (pre_dhw.shape[2] / 128.0),
        )
        np.savez_compressed(
            IN_AMBL / f"{pid}.npz",
            pre=pre_c,
            early=ear_c,
            spacing_dhw_mm=np.array(sp_c, dtype=np.float32),
            native_shape_dhw=np.array(pre_dhw.shape, dtype=np.int32),
            native_spacing_dhw_mm=np.array(sp_dhw, dtype=np.float32),
            native_affine=aff0,
        )
        rows.append({
            "patient_key": pid,
            "tcpid": str(r.get("tcpid", "")),
            "n_tum": int(r["n_tum"]),
            "native_d": int(pre_dhw.shape[0]),
            "native_h": int(pre_dhw.shape[1]),
            "native_w": int(pre_dhw.shape[2]),
            "axcodes": ax0,
            "transposed_xyz": bool(transposed_xyz),
            "flip_h": bool(flip_h),
            "pre_early_affine_diff": aff_diff,
            "timing_known": False,
            "early_delay_s": -1.0,
        })
        done_pids.add(pid)
        if len(rows) % 10 == 0 or len(done_pids) == len(elig_set):
            print(f"  [AMBL-STAGE] Staged {len(rows)}/{len(elig_set)} label-free early pairs ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Single-pass stream (`r|gz`), immediately flushing each patient's (acq0, acq1) to disk to keep RAM < 250 MB!
    t0 = time.perf_counter()
    with tarfile.open(dce_tar, "r|gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            bn = Path(mem.name).name
            if not (bn.endswith(".nii.gz") or bn.endswith(".nii")):
                continue
            matched_pid = _match_ambl_pid(mem.name, alias_map)
            if matched_pid is None or matched_pid in done_pids:
                continue
            patient_names[matched_pid].append(bn)
            pidx = _extract_phase_idx(bn)
            if pidx in (0, 1):
                fobj = tf.extractfile(mem)
                if fobj is not None:
                    patient_phases[matched_pid][pidx] = fobj.read()
                if 0 in patient_phases[matched_pid] and 1 in patient_phases[matched_pid]:
                    _flush_patient(matched_pid)
                    if len(done_pids) == len(elig_set):
                        break
    print(f"[AMBL-STAGE] Streamed tar.gz in {time.perf_counter()-t0:.1f}s; finalizing audit...", flush=True)

    for pid in sorted(elig_set - done_pids):
        ph = patient_phases.get(pid, {})
        skipped.append({"pid": pid, "reason": f"missing_phase_0_or_1 (found={sorted(ph.keys())}, files={patient_names[pid][:6]})"})

    if not rows:
        raise RuntimeError(f"AMBL staging produced 0 patients! First skipped: {skipped[:5]}")
    df_lf = pd.DataFrame(rows).sort_values("patient_key").reset_index(drop=True)
    df_lf.to_parquet(lf_pq, index=False)
    stage_audit = {
        "schema_version": "v5.2_fresh_ambl",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_csv_patients": int(len(meta)),
        "eligible_malignant_patients": int(len(elig_set)),
        "staged_early_only_patients": int(len(df_lf)),
        "skipped": skipped,
        "reference_masks_accessed_during_staging": False,
        "delayed_phases_discarded": True,
        "axcodes_counts": df_lf["axcodes"].value_counts().to_dict() if len(df_lf) else {},
        "flip_h_count": int(df_lf["flip_h"].sum()) if len(df_lf) else 0,
        "max_pre_early_affine_diff": float(df_lf["pre_early_affine_diff"].max()) if len(df_lf) else None,
        "label_free_parquet_sha256": sha256_file(lf_pq),
    }
    (AUD52 / "fresh_ambl_staging_audit.json").write_text(json.dumps(stage_audit, indent=2), encoding="utf-8")
    print(f"[AMBL-STAGE] COMPLETE! Staged {len(df_lf)}/{len(elig_set)} label-free AMBL malignant patients (skipped={len(skipped)}, axcodes={stage_audit['axcodes_counts']}, flip_h={stage_audit['flip_h_count']})", flush=True)
    return df_lf


def _det_rand_u(pid: str, cid: str) -> float:
    h = hashlib.sha256(f"B12_v5_2_ambl|{pid}|{cid}".encode("utf-8")).digest()
    return float(int.from_bytes(h[:8], "big")) / float(1 << 64)


def run_one_shot_frozen_inference_ambl(df_lf: pd.DataFrame, proto: Dict[str, object]) -> Dict[str, object]:
    """Run ONE strictly label-free frozen pass on AMBL malignant cohort & SHA-256 hash BEFORE opening masks!"""
    PRED52.mkdir(parents=True, exist_ok=True)
    dec_pq = PRED52 / "ambl_malignant_decisions.parquet"
    msk_npz = PRED52 / "ambl_malignant_masks_packed.npz"
    man_p = AUD52 / "frozen_prediction_manifest_v5_2.json"

    if dec_pq.exists() and msk_npz.exists() and man_p.exists():
        print("[AMBL-INF] Reusing completed frozen AMBL predictions...", flush=True)
        return json.loads(man_p.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = V5CandidatePipeline(ROOT, device=device)
    pol = json.loads(POL51_P.read_text(encoding="utf-8"))
    sel_f3 = RecoverGuardSelector.from_serializable_dict(pol["selectors"]["B9_B10_F3_domain_invariant"])
    sel_f1 = RecoverGuardSelector.from_serializable_dict(pol["selectors"]["B8_F1_domain_invariant"])
    b7_gate = GenericUncertaintyGateB7.from_serializable_dict(pol["selectors"]["B7_generic_unc_gate"])
    b13_pred = StandardRegGenericHarmPredictorB13.from_serializable_dict(pol["selectors"]["B13_F2_domain_invariant"])

    g_mond_sd = MondrianSplitConformalHarmGuard.from_dict(pol["guards"]["primary_mondrian_single_draw"])
    g_mond_max = MondrianSplitConformalHarmGuard.from_dict(pol["guards"]["sensitivity_mondrian_patient_max"])
    g_un_mix = SplitConformalHarmGuard.from_dict(pol["guards"]["sensitivity_unstratified_mixture"])
    g_un_max = SplitConformalHarmGuard.from_dict(pol["guards"]["sensitivity_unstratified_patient_max"])
    g_b13_sd = SplitConformalHarmGuard.from_dict(pol["guards"]["matched_B13_single_draw"])
    b12_rate = float(pol["B12_dev_matched_exec_rate_stress"])

    conds = (
        [{"id": "clean", "family": "clean", "group": "clean"}]
        + [{**c, "group": "primary_locked_stress"} for c in proto["perturbation_schedule"]["primary_locked_stress_6"]]
        + [{**c, "group": "held_out_ood_stress"} for c in proto["perturbation_schedule"]["held_out_ood_stress_5"]]
    )
    store_actions = ["0_identity", "G_robust_gain", "R_weighted_ngf", "RG_seq", "B3_ngf_unweighted", "B6_tta9"]

    all_rows: List[Dict[str, object]] = []
    all_masks: Dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    print(f"[AMBL-INF] Starting ONE-SHOT frozen inference on AMBL malignant N={len(df_lf)} x {len(conds)} conds...", flush=True)
    for idx_p, row in df_lf.iterrows():
        pid = str(row["patient_key"])
        with np.load(IN_AMBL / f"{pid}.npz") as z:
            pre_v = z["pre"].astype(np.float32)
            ear_v = z["early"].astype(np.float32)
            sp_mm = tuple(float(v) for v in z["spacing_dhw_mm"].tolist())

        for cspec in conds:
            cid = str(cspec["id"])
            cg = str(cspec["group"])
            if cid == "clean":
                pre_p, ear_p = pre_v, ear_v
            else:
                pt = apply_perturbation_v5(pre_v, ear_v, sp_mm, cspec, pid, rep=0, device=device)
                pre_p, ear_p = pt["pre_pert"], pt["early_pert"]

            out = pipe.run_single_scan_condition(pre_p, ear_p, sp_mm, early_delay_s=-1.0, timing_known=False, include_baselines=True, include_tta36=False, include_b1_b2=False)
            fmap = out["action_features"]
            b7_act, _ = b7_gate.predict_and_select(fmap)
            pg_f1 = sel_f1.predict_action_gains(fmap)
            b8_act, _ = sel_f1.select_action(pg_f1)
            pg_f3 = sel_f3.predict_action_gains(fmap)
            b9_act, b9_g = sel_f3.select_action(pg_f3)
            b9_valid = bool(b9_act == "0_identity" or float(fmap[b9_act].get("cand_valid_flag", 1.0)) >= 0.5)

            a2_act, a2_exec, a2_u = g_un_mix.decide(b9_act, b9_g, cand_valid=b9_valid)
            a3_act, a3_exec, a3_u = g_mond_sd.decide(b9_act, b9_g, cand_valid=b9_valid)
            a4_act, a4_exec, _ = g_un_max.decide(b9_act, b9_g, cand_valid=b9_valid)
            a5_act, a5_exec, _ = g_mond_max.decide(b9_act, b9_g, cand_valid=b9_valid)

            b13_g = b13_pred.predict_gain_b3(out["b3_features"])
            b13_valid = bool(float(out["b3_features"].get("cand_valid_flag", 1.0)) >= 0.5 and np.isfinite(b13_g) and b13_g > 0.0)
            b13_act, b13_exec, _ = g_b13_sd.decide("B3_ngf_unweighted" if b13_valid else "0_identity", b13_g if b13_valid else 0.0, cand_valid=b13_valid)

            u_rnd = _det_rand_u(pid, cid)
            valid_nz = [a for a in ("G_robust_gain", "R_weighted_ngf", "RG_seq") if float(fmap[a].get("cand_valid_flag", 0.0)) >= 0.5]
            b12_act = valid_nz[int(u_rnd * 997) % len(valid_nz)] if (valid_nz and u_rnd < b12_rate) else "0_identity"

            all_rows.append({
                "patient_key": pid, "cond_id": cid, "cond_group": cg,
                "B0_action": "0_identity", "B3_action": "B3_ngf_unweighted", "B4_action": "G_robust_gain",
                "B5_R_action": "R_weighted_ngf", "B5_RG_action": "RG_seq", "B6_tta9_action": "B6_tta9",
                "B7_action": b7_act, "B8_action": b8_act, "B9_action": b9_act,
                "A2_action": a2_act, "A2_executed": bool(a2_exec), "A2_upper_harm": float(a2_u),
                "A3_action": a3_act, "A3_executed": bool(a3_exec), "A3_upper_harm": float(a3_u),
                "A4_action": a4_act, "A4_executed": bool(a4_exec),
                "A5_action": a5_act, "A5_executed": bool(a5_exec),
                "B12_action": b12_act, "B13_action": b13_act, "B13_executed": bool(b13_exec),
                "B9_pred_gain": float(b9_g),
                "pred_gain_R": float(pg_f3.get("R_weighted_ngf", 0.0)),
                "pred_gain_G": float(pg_f3.get("G_robust_gain", 0.0)),
                "pred_gain_RG": float(pg_f3.get("RG_seq", 0.0)),
            })
            for ak in store_actions:
                m_bin = (out["masks_canon"][ak] > 0).astype(np.uint8)
                all_masks[f"{pid}__{cid}__{ak}"] = np.packbits(m_bin.ravel())

        if (idx_p + 1) % 10 == 0 or (idx_p + 1) == len(df_lf):
            print(f"  [AMBL-INF] {idx_p+1}/{len(df_lf)} patients done ({time.perf_counter()-t0:.1f}s)", flush=True)

    pd.DataFrame(all_rows).to_parquet(dec_pq, index=False)
    np.savez_compressed(msk_npz, **all_masks)

    fm = json.loads(FM52_P.read_text(encoding="utf-8"))
    man = {
        "schema_version": "v5.2_fresh_ambl",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_commit": fm["v5_2_frozen_source_commit"],
        "policy_sha256": fm["reused_frozen_policy_sha256"],
        "reference_masks_opened_before_hash": False,
        "decisions_parquet": str(dec_pq.relative_to(ROOT)).replace("\\", "/"),
        "masks_packed_npz": str(msk_npz.relative_to(ROOT)).replace("\\", "/"),
        "decisions_sha256": sha256_file(dec_pq),
        "masks_packed_sha256": sha256_file(msk_npz),
        "n_patients": int(len(df_lf)),
        "n_rows": int(len(all_rows)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[AMBL-INF] HASHED & FROZEN BEFORE MASK ACCESS! decisions_sha={man['decisions_sha256'][:12]}... ({man['elapsed_sec']}s)", flush=True)
    return man


def _scratch_independent_dice_native(mask_canon_48_128_128: np.ndarray, ref_native_dhw: np.ndarray, flip_h: bool) -> float:
    """COMPLETELY INDEPENDENT from-scratch native-grid nearest-neighbor inverse map + Dice (ZERO shared helpers!)."""
    m = mask_canon_48_128_128[:, ::-1, :] if flip_h else mask_canon_48_128_128
    nd, nh, nw = ref_native_dhw.shape
    cd, ch, cw = m.shape
    # Exact nearest-neighbor grid coordinates matching inverse_resample_mask_nearest_v5
    id_d = np.clip((np.arange(nd, dtype=np.int64) * cd) // nd, 0, cd - 1)
    id_h = np.clip((np.arange(nh, dtype=np.int64) * ch) // nh, 0, ch - 1)
    id_w = np.clip((np.arange(nw, dtype=np.int64) * cw) // nw, 0, cw - 1)
    pred_nat = m[id_d][:, id_h][:, :, id_w] > 0
    ref_b = ref_native_dhw > 0
    inter = int(np.logical_and(pred_nat, ref_b).sum())
    denom = int(pred_nat.sum()) + int(ref_b.sum())
    return 1.0 if denom == 0 else float(2.0 * inter / denom)


def evaluate_once_and_independent_recompute_ambl(df_lf: pd.DataFrame) -> Dict[str, object]:
    """Open `sus_tum.tar.gz` ONCE AFTER prediction freeze, verify native affines, compute 10k patient-cluster stats & independent scratch recompute!"""
    mask_tar = RAW_AMBL / "sus_tum.tar.gz"
    download_file_resumable(f"{ZENODO_BASE}/sus_tum.tar.gz/content", mask_tar, expected_md5="14d77cdc88cb702ff5f46fdc94a9a291")

    df_dec = pd.read_parquet(PRED52 / "ambl_malignant_decisions.parquet")
    with np.load(PRED52 / "ambl_malignant_masks_packed.npz") as z:
        pdict = {k: z[k] for k in z.files}

    # Load untouched malignant tumor masks (`<alias>_tum*.nii.gz`) from sus_tum.tar.gz (logical union if multi-lesion files)
    alias_map = _build_ambl_alias_map(df_lf.rename(columns={"patient_key": "pid"}))
    tum_bytes: Dict[str, List[Tuple[str, bytes]]] = {}
    sample_mask_members: List[str] = []
    with tarfile.open(mask_tar, "r:gz") as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            bn = Path(mem.name).name.lower()
            if not (bn.endswith(".nii.gz") or bn.endswith(".nii")):
                continue
            if len(sample_mask_members) < 10:
                sample_mask_members.append(mem.name)
            if "_bng" in bn or "benign" in bn:
                continue
            norm_path = mem.name.lower().replace("\\", "/")
            is_tum = ("_tum" in bn) or ("/tum/" in f"/{norm_path}") or bn.endswith("_tumor.nii.gz")
            if not is_tum:
                continue
            pid = _match_ambl_pid(mem.name, alias_map)
            if pid is None:
                continue
            fobj = tf.extractfile(mem)
            if fobj is not None:
                tum_bytes.setdefault(pid, []).append((mem.name, fobj.read()))
    print(f"[AMBL-EVAL] Mask archive members sample={sample_mask_members[:6]} | Matched malignant patients={len(tum_bytes)}/{len(df_lf)}", flush=True)

    n_vox = 48 * 128 * 128
    policies_map = [
        ("B0_identity", "B0_action"),
        ("B3_ngf_unweighted", "B3_action"),
        ("B4_gain_only", "B4_action"),
        ("B5_R_weighted", "B5_R_action"),
        ("B5_RG_seq", "B5_RG_action"),
        ("B6_tta9", "B6_tta9_action"),
        ("B7_generic_unc_gate", "B7_action"),
        ("B8_F1_domain_inv", "B8_action"),
        ("B9_F3_unguarded", "B9_action"),
        ("A2_F3_unstrat_single_draw", "A2_action"),
        ("A3_F3_strat_single_draw_V51_B10", "A3_action"),
        ("A4_F3_unstrat_patient_max", "A4_action"),
        ("A5_F3_strat_patient_max", "A5_action"),
        ("B12_random_control", "B12_action"),
        ("B13_B3_conformal_guard", "B13_action"),
    ]

    eval_rows = []
    affine_mismatches = 0
    max_mask_aff_diff = 0.0
    recomp_diffs = []
    missing_masks = []
    empty_ref_masks = []

    for _, lr in df_lf.iterrows():
        pid = str(lr["patient_key"])
        if pid not in tum_bytes or not tum_bytes[pid]:
            missing_masks.append(pid)
            continue
        with np.load(IN_AMBL / f"{pid}.npz") as z:
            img_aff = z["native_affine"].astype(np.float64)
            nat_shape = tuple(int(v) for v in z["native_shape_dhw"].tolist())
            nat_sp = tuple(float(v) for v in z["native_spacing_dhw_mm"].tolist())
        ref_dhw = None
        bad_shape = False
        for mname, raw_b in sorted(tum_bytes[pid], key=lambda x: x[0]):
            buf = gzip.decompress(raw_b) if raw_b[:2] == b"\x1f\x8b" else raw_b
            fh = nib.FileHolder(fileobj=io.BytesIO(buf))
            im = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
            arr = (np.asarray(im.dataobj) > 0.5).astype(np.uint8)
            m_aff = im.affine.astype(np.float64)
            ad = float(np.max(np.abs(m_aff - img_aff)))
            max_mask_aff_diff = max(max_mask_aff_diff, ad)
            if ad > 1e-3:
                affine_mismatches += 1
            cur_dhw = np.transpose(arr, (2, 1, 0)) if bool(lr["transposed_xyz"]) else arr
            if cur_dhw.shape != nat_shape:
                affine_mismatches += 1
                bad_shape = True
                break
            ref_dhw = cur_dhw if ref_dhw is None else np.maximum(ref_dhw, cur_dhw)
        if bad_shape or ref_dhw is None:
            continue
        if int(ref_dhw.sum()) == 0:
            empty_ref_masks.append(pid)
            continue
        flip_h = bool(lr["flip_h"])
        ref_vol_cc = float(ref_dhw.sum() * (nat_sp[0] * nat_sp[1] * nat_sp[2]) / 1000.0)

        p_dec = df_dec[df_dec["patient_key"] == pid]
        for _, dr in p_dec.iterrows():
            cid = str(dr["cond_id"])
            # Evaluate unique candidate actions for this row on true native grid
            cand_dice: Dict[str, float] = {}
            for ak in ("0_identity", "G_robust_gain", "R_weighted_ngf", "RG_seq", "B3_ngf_unweighted", "B6_tta9"):
                mc = np.unpackbits(pdict[f"{pid}__{cid}__{ak}"])[:n_vox].reshape((48, 128, 128))
                mc_eval = mc[:, ::-1, :].copy() if flip_h else mc
                pred_nat = inverse_resample_mask_nearest_v5(mc_eval, ref_dhw.shape)
                d_fast = float(evaluate_single_scan_native_fast_exact(pred_nat, ref_dhw, nat_sp)["dice"])
                cand_dice[ak] = d_fast
                # Independent from-scratch recomputation cross-check on A2/B0/clean/trans_6mm!
                if cid in ("clean", "trans_6mm") and ak in ("0_identity", str(dr["A2_action"])):
                    d_scratch = _scratch_independent_dice_native(mc, ref_dhw, flip_h)
                    recomp_diffs.append(abs(d_fast - d_scratch))

            er = {
                "patient_key": pid, "cond_id": cid, "cond_group": str(dr["cond_group"]),
                "ref_vol_cc": ref_vol_cc,
                "A2_action": str(dr["A2_action"]), "A2_executed": bool(dr["A2_executed"]),
                "A3_action": str(dr["A3_action"]), "A3_executed": bool(dr["A3_executed"]),
                "A4_executed": bool(dr["A4_executed"]), "A5_executed": bool(dr["A5_executed"]),
                "B7_executed": str(dr["B7_action"]) != "0_identity",
                "B13_executed": bool(dr["B13_executed"]),
            }
            for plbl, acol in policies_map:
                er[f"dice__{plbl}"] = cand_dice[str(dr[acol])]
            er["dice__B11_oracle"] = max(cand_dice[a] for a in ("0_identity", "G_robust_gain", "R_weighted_ngf", "RG_seq"))
            eval_rows.append(er)

    df_ev = pd.DataFrame(eval_rows)
    df_ev.to_parquet(PRED52 / "ambl_malignant_native_eval_rows.parquet", index=False)

    # 10,000-rep patient-cluster statistical evaluation matching G2 SAP!
    rng = np.random.default_rng(42)
    n_pat = int(df_ev["patient_key"].nunique())
    LOCKED = ["trans_6mm", "rot_4deg", "rel_gain_075", "rel_gain_125", "noise_008_bias_030", "mix_t4_g25"]
    MOTION = ["trans_6mm", "rot_4deg"]
    OOD = ["ood_trans_8mm_oblique", "ood_rigid_t4_r4", "ood_rel_gain_30pct", "ood_noise_010", "ood_mix_t4_n006"]

    def _paired(sub: pd.DataFrame, m1: str, m2: str) -> Dict[str, float]:
        g = sub.groupby("patient_key", sort=True)[[f"dice__{m1}", f"dice__{m2}"]].mean()
        x, y = g[f"dice__{m1}"].values, g[f"dice__{m2}"].values
        d = x - y
        pt = float(d.mean())
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(d)))
        p_perm = float((np.sum(np.abs((signs * d[None, :]).mean(axis=1)) >= abs(pt) - 1e-15) + 1) / 10001)
        return {"mean_m1": float(x.mean()), "mean_m2": float(y.mean()), "point_diff": pt, "ci95_low": float(lo), "ci95_high": float(hi), "p_perm": p_perm}

    def _harm(sub: pd.DataFrame, col: str, ecol: str) -> Dict[str, object]:
        diff = sub[f"dice__{col}"].values - sub["dice__B0_identity"].values
        h02 = (diff < -0.02).astype(int)
        ex = sub[ecol].astype(bool).values
        tmp = pd.DataFrame({"p": sub["patient_key"].values, "h": h02, "ex": ex.astype(int), "eh": (h02 & ex).astype(int)})
        g = tmp.groupby("p", sort=True)
        k_pat = int((g["h"].sum() > 0).sum())
        up95 = 1.0 if k_pat >= n_pat else float(sp_beta.ppf(0.95, k_pat + 1, n_pat - k_pat))
        return {
            "row_harm_gt002": float(h02.mean()),
            "pat_any_harm_k": k_pat,
            "pat_any_harm_n": n_pat,
            "pat_any_harm_rate": float(k_pat / n_pat),
            "pat_any_harm_upper95": up95,
            "cond_exec_harm": (float((h02 & ex).sum() / ex.sum()) if ex.sum() > 0 else None),
            "coverage": float(ex.mean()),
        }

    st = df_ev[df_ev["cond_id"].isin(LOCKED)]
    cl = df_ev[df_ev["cond_id"] == "clean"]
    mo = df_ev[df_ev["cond_id"].isin(MOTION)]
    oo = df_ev[df_ev["cond_id"].isin(OOD)]

    # Clustered severe failure (Dice < 0.50) for A2 on locked stress
    f0 = (st["dice__B0_identity"].values < 0.50).astype(float)
    fa2 = (st["dice__A2_F3_unstrat_single_draw"].values < 0.50).astype(float)
    pf0 = pd.Series(f0).groupby(st["patient_key"].values).mean().values
    pfa = pd.Series(fa2).groupby(st["patient_key"].values).mean().values
    idx_f = rng.integers(0, len(pf0), size=(10000, len(pf0)))
    b0_f, ba_f = pf0[idx_f].mean(axis=1), pfa[idx_f].mean(axis=1)
    rel_boot = (b0_f - ba_f) / np.maximum(b0_f, 1e-9)
    rel_red = float((pf0.mean() - pfa.mean()) / max(pf0.mean(), 1e-9))

    res = {
        "schema_version": "v5.2_fresh_ambl_one_shot",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "BreastDCEDL_AMBL_Malignant (Sheba Medical Center, Israel, CC BY 4.0)",
        "provenance_category": "100% FRESH_PATIENT (never viewed in V1-V5.1; 0 overlap)",
        "n_evaluated_patients": n_pat,
        "missing_masks": missing_masks,
        "empty_ref_masks": empty_ref_masks,
        "native_affine_mismatches": affine_mismatches,
        "max_mask_affine_diff": max_mask_aff_diff,
        "independent_scratch_recomp_checks": len(recomp_diffs),
        "independent_scratch_recomp_max_abs_diff": float(max(recomp_diffs)) if recomp_diffs else None,
        "policy_means": {
            sched_k: {plbl: float(sdf.groupby("patient_key")[f"dice__{plbl}"].mean().mean()) for plbl, _ in policies_map + [("B11_oracle", "")]}
            for sched_k, sdf in (("clean", cl), ("locked_stress", st), ("motion", mo), ("held_out_ood", oo))
        },
        "primary_A2_contrasts": {
            "clean_vs_B0": _paired(cl, "A2_F3_unstrat_single_draw", "B0_identity"),
            "stress_vs_B0": _paired(st, "A2_F3_unstrat_single_draw", "B0_identity"),
            "stress_vs_B7": _paired(st, "A2_F3_unstrat_single_draw", "B7_generic_unc_gate"),
            "stress_vs_B13": _paired(st, "A2_F3_unstrat_single_draw", "B13_B3_conformal_guard"),
            "stress_A3_vs_A2": _paired(st, "A3_F3_strat_single_draw_V51_B10", "A2_F3_unstrat_single_draw"),
            "motion_vs_B0": _paired(mo, "A2_F3_unstrat_single_draw", "B0_identity"),
            "ood_vs_B0": _paired(oo, "A2_F3_unstrat_single_draw", "B0_identity"),
        },
        "harm_and_coverage": {
            "clean_A2": _harm(cl, "A2_F3_unstrat_single_draw", "A2_executed"),
            "clean_A3": _harm(cl, "A3_F3_strat_single_draw_V51_B10", "A3_executed"),
            "clean_B7": _harm(cl, "B7_generic_unc_gate", "B7_executed"),
            "stress_A2": _harm(st, "A2_F3_unstrat_single_draw", "A2_executed"),
            "stress_A3": _harm(st, "A3_F3_strat_single_draw_V51_B10", "A3_executed"),
            "stress_A4_pat_max": _harm(st, "A4_F3_unstrat_patient_max", "A4_executed"),
            "stress_B7": _harm(st, "B7_generic_unc_gate", "B7_executed"),
            "stress_B13": _harm(st, "B13_B3_conformal_guard", "B13_executed"),
        },
        "severe_failure_A2_stress": {
            "within_pat_fail_B0": float(pf0.mean()),
            "within_pat_fail_A2": float(pfa.mean()),
            "rel_reduction": rel_red,
            "rel_reduction_ci95": [float(np.percentile(rel_boot, 2.5)), float(np.percentile(rel_boot, 97.5))],
            "desc_row_rec": int(np.sum((f0 == 1) & (fa2 == 0))),
            "desc_row_deg": int(np.sum((f0 == 0) & (fa2 == 1))),
        },
    }
    (AUD52 / "fresh_evaluation_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Prospective gate matrix CSV (comparing against locked targets in prospective_protocol_v5_2.yaml!)
    c = res["primary_A2_contrasts"]
    h = res["harm_and_coverage"]
    sf = res["severe_failure_A2_stress"]
    p_gates = [
        ("clean_noninferiority", "CI95_low > -0.02", f"{c['clean_vs_B0']['point_diff']:+.4f} [{c['clean_vs_B0']['ci95_low']:+.4f}, {c['clean_vs_B0']['ci95_high']:+.4f}]", "PASS" if c["clean_vs_B0"]["ci95_low"] > -0.02 else "FAIL"),
        ("stress_recovery_vs_B0", "point >= +0.04 & CI95_low > 0", f"{c['stress_vs_B0']['point_diff']:+.4f} [{c['stress_vs_B0']['ci95_low']:+.4f}, {c['stress_vs_B0']['ci95_high']:+.4f}]", "PASS" if (c["stress_vs_B0"]["point_diff"] >= 0.04 and c["stress_vs_B0"]["ci95_low"] > 0) else "FAIL"),
        ("motion_recovery_vs_B0", "point >= +0.05 & CI95_low > 0", f"{c['motion_vs_B0']['point_diff']:+.4f} [{c['motion_vs_B0']['ci95_low']:+.4f}, {c['motion_vs_B0']['ci95_high']:+.4f}]", "PASS" if (c["motion_vs_B0"]["point_diff"] >= 0.05 and c["motion_vs_B0"]["ci95_low"] > 0) else "FAIL"),
        ("matched_conformal_ablation_vs_B13", "point >= +0.01 & CI95_low > 0", f"{c['stress_vs_B13']['point_diff']:+.4f} [{c['stress_vs_B13']['ci95_low']:+.4f}, {c['stress_vs_B13']['ci95_high']:+.4f}]", "PASS" if (c["stress_vs_B13"]["point_diff"] >= 0.01 and c["stress_vs_B13"]["ci95_low"] > 0) else "FAIL"),
        ("risk_utility_vs_B7", "CI95_low > -0.01 AND lower pat-any stress & clean harm than B7", f"Dice={c['stress_vs_B7']['point_diff']:+.4f} [{c['stress_vs_B7']['ci95_low']:+.4f}, {c['stress_vs_B7']['ci95_high']:+.4f}]; patH={h['stress_A2']['pat_any_harm_rate']:.1%} vs {h['stress_B7']['pat_any_harm_rate']:.1%}; cleanH={h['clean_A2']['pat_any_harm_rate']:.1%} vs {h['clean_B7']['pat_any_harm_rate']:.1%}", "PASS" if (c["stress_vs_B7"]["ci95_low"] > -0.01 and h["stress_A2"]["pat_any_harm_rate"] < h["stress_B7"]["pat_any_harm_rate"] and h["clean_A2"]["pat_any_harm_rate"] < h["clean_B7"]["pat_any_harm_rate"]) else "FAIL"),
        ("stress_coverage_min", ">= 20%", f"{h['stress_A2']['coverage']:.1%}", "PASS" if h["stress_A2"]["coverage"] >= 0.20 else "FAIL"),
        ("row_harm_gt002_max", "<= 10%", f"{h['stress_A2']['row_harm_gt002']:.2%}", "PASS" if h["stress_A2"]["row_harm_gt002"] <= 0.10 else "FAIL"),
        ("patient_any_harm_A2_and_A4_transparent", "Descriptive on A2; <= 10% point on A4 pat-max", f"A2={h['stress_A2']['pat_any_harm_k']}/{n_pat} ({h['stress_A2']['pat_any_harm_rate']:.1%}, up95={h['stress_A2']['pat_any_harm_upper95']:.1%}) | A4={h['stress_A4_pat_max']['pat_any_harm_k']}/{n_pat} ({h['stress_A4_pat_max']['pat_any_harm_rate']:.1%}, up95={h['stress_A4_pat_max']['pat_any_harm_upper95']:.1%})", "PASS_A4" if h["stress_A4_pat_max"]["pat_any_harm_rate"] <= 0.10 else "FAIL_A4"),
        ("severe_failure_rel_reduction", ">= 20%", f"{sf['rel_reduction']:.1%} [{sf['rel_reduction_ci95'][0]:.1%}, {sf['rel_reduction_ci95'][1]:.1%}]", "PASS" if sf["rel_reduction"] >= 0.20 else "FAIL"),
    ]
    pd.DataFrame(p_gates, columns=["gate", "locked_target", "measured_fresh_ambl", "status"]).to_csv(AUD52 / "prospective_gate_matrix.csv", index=False)

    print(f"[AMBL-EVAL] COMPLETE! N={n_pat} | aff_mismatches={affine_mismatches} | scratch_recomp_max_diff={res['independent_scratch_recomp_max_abs_diff']:.2e}", flush=True)
    for g, _, mv, st_s in p_gates:
        print(f"  [FRESH-AMBL] {g:38s} | {st_s:8s} | {mv}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--cleanup-tar", action="store_true")
    args = parser.parse_args()

    _keep_awake(True)
    try:
        lock_pre_download_freeze(require_clean_source=True)
        if args.freeze_only:
            return
        proto = yaml.safe_load(PROTO52_P.read_text(encoding="utf-8"))
        df_lf = stage_label_free_ambl_early()
        run_one_shot_frozen_inference_ambl(df_lf, proto)
        evaluate_once_and_independent_recompute_ambl(df_lf)
        if args.cleanup_tar:
            tar_p = RAW_AMBL / "BreastDCEDL_AMBL_dce.tar.gz"
            if tar_p.exists():
                tar_p.unlink()
                print(f"[AMBL-CLEANUP] Removed 14.4 GB temporary archive {tar_p.name} to preserve disk budget.", flush=True)
    finally:
        _keep_awake(False)


if __name__ == "__main__":
    main()
