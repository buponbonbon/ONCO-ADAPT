"""V5.1 Single-Pass Frozen Inference, True Native-Grid Evaluation & Independent Recomputation Across ALL 4 Cohorts (N=655).

Cohorts evaluated strictly in ONE frozen pass (0 backbone retraining, 0 test tuning):
  Retrospective Tier B FTV benchmarks:
    1. ispy2_internal_test (N=140, axial multi-vendor)
    2. ispy1_external      (N=160, sagittal 1.5T; verifies V5.0 -16.8 sigma bug fix)
  BRAND-NEW FRESH UNVIEWED Tier A Expert STV Confirmatory Cohorts (MAMA-MIA syn60868042):
    3. mamamia_nact        (N=64,  sagittal 1.5T GE, Expert Radiologist STV)
    4. mamamia_duke        (N=291, bilateral axial 1.5T/3.0T GE+Siemens, Expert Radiologist STV)

Strict Leakage & Governance Enforcement:
  - Locks `splits/freeze_manifest_v5_1.json` (source commit, dirty check, policy SHA-256) BEFORE inference.
  - Strictly label-free inference: ZERO reference masks, outcomes, or delayed phases opened during inference.
  - Resumable per-cohort chunked checkpoints (every 25 patients); SHA-256 hashes predictions BEFORE reference join.
  - Reverses canonical `flip_h` bit-exactly on DUKE predictions prior to evaluating against untouched native expert NIfTIs.
  - Independently recomputes native-grid metrics directly from raw NIfTI files (verifies max_abs_diff < 1e-10).
"""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore
from onco_adapt.evaluation.paired_action_metrics_v5 import (
    clopper_pearson_bounds,
    compute_icc_2_1,
    evaluate_single_scan_native_fast_exact,
    holm_bonferroni_adjust,
    inverse_resample_mask_nearest_v5,
    paired_patient_bootstrap_diff,
    patient_mean_ci,
    severe_failure_transitions,
)
from onco_adapt.imaging.phase_correction_v5 import CANDIDATE_ACTIONS, apply_perturbation_v5
from onco_adapt.models.racer_v5 import (
    ACTION_PRIORITY,
    GenericUncertaintyGateB7,
    MondrianSplitConformalHarmGuard,
    RecoverGuardSelector,
    SplitConformalHarmGuard,
    StandardRegGenericHarmPredictorB13,
)
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline


ROOT = Path(__file__).resolve().parents[1]
AUD51 = ROOT / "reports" / "scientific_audit_v5_1"
POL51 = ROOT / "artifacts" / "v5_1_frozen_policy"
PRED51 = ROOT / "artifacts" / "v5_1_frozen_predictions"
V51_IN = ROOT / "data" / "v5_1_early_inputs"
V5_IN = ROOT / "data" / "v5_early_inputs"
MM_RAW = ROOT / "data" / "raw" / "mama_mia"


def _keep_windows_awake(enable: bool = True) -> None:
    try:
        flags = (0x80000000 | 0x00000001) if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_source_dirty(root: Path) -> Dict[str, object]:
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "configs", "src", "scripts", "tests"],
        cwd=root,
        text=True,
    ).strip()
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return {"source_tree_dirty_at_freeze": len(lines) > 0, "dirty_source_paths": lines}


def write_freeze_manifest_v5_1(require_clean_source: bool = False) -> Dict[str, object]:
    dirty = check_source_dirty(ROOT)
    if require_clean_source and dirty["source_tree_dirty_at_freeze"]:
        raise RuntimeError(f"V5.1 Freeze blocked: uncommitted tracked source files: {dirty['dirty_source_paths']}")
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    proto_p = ROOT / "configs" / "protocol_v5_1.yaml"
    pol_p = POL51 / "frozen_v5_1_policy.json"
    fm = {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "v5_1_frozen_source_commit": git_sha,
        "source_tree_dirty_at_freeze": dirty["source_tree_dirty_at_freeze"],
        "dirty_source_paths": dirty["dirty_source_paths"],
        "protocol_sha256": sha256_file(proto_p),
        "frozen_v5_1_policy_sha256": sha256_file(pol_p),
        "label_free_input_hashes": {
            "ispy2_internal_test": sha256_file(V5_IN / "ispy2_internal_test_label_free.parquet"),
            "ispy1_external": sha256_file(V5_IN / "ispy1_external_label_free.parquet"),
            "mamamia_duke": sha256_file(V51_IN / "mamamia_duke_label_free.parquet"),
            "mamamia_nact": sha256_file(V51_IN / "mamamia_nact_label_free.parquet"),
        },
        "external_submission_status": "NOT_SUBMITTED",
    }
    fm_p = ROOT / "splits" / "freeze_manifest_v5_1.json"
    fm_p.write_text(json.dumps(fm, indent=2), encoding="utf-8")
    return fm


def _load_early_pair_label_free(cname: str, pid: str, es_v4: EarlyExamStore) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    if cname == "ispy2_internal_test":
        ex = es_v4.load_early_exam("ispy2", pid)
        return ex.pre.astype(np.float32), ex.early.astype(np.float32), ex.spacing_dhw_mm
    if cname == "ispy1_external":
        ex = es_v4.load_early_exam("ispy1", pid)
        return ex.pre.astype(np.float32), ex.early.astype(np.float32), ex.spacing_dhw_mm
    # MAMA-MIA strictly label-free early-only .npz store!
    npz_p = V51_IN / cname / f"{pid}.npz"
    with np.load(npz_p) as z:
        pre = z["pre"].astype(np.float32)
        ear = z["early"].astype(np.float32)
        sp = tuple(float(v) for v in z["spacing_dhw_mm"].tolist())
    return pre, ear, sp


def _load_raw_native_reference(cname: str, pid: str, z_ispy1: Optional[zipfile.ZipFile]) -> Tuple[np.ndarray, Tuple[float, float, float], bool]:
    """Load untouched native NIfTI reference mask (ONLY called AFTER frozen predictions are hashed!)."""
    if cname == "ispy2_internal_test":
        im = nib.load(str(ROOT / "data" / "raw" / "ispy2_t0_t1" / "patients" / pid / "T0" / "tumor_mask.nii.gz"))
        ref = np.transpose((np.asarray(im.dataobj) > 0.5).astype(np.uint8), (2, 1, 0))
        z = tuple(float(v) for v in im.header.get_zooms()[:3])
        return ref, (z[2], z[1], z[0]), False
    if cname == "ispy1_external":
        assert z_ispy1 is not None
        raw_b = gzip.decompress(z_ispy1.read(f"BreastDCEDL_spy1/spy1_mask/{pid}_spy1_vis1_mask.nii.gz"))
        fh = nib.FileHolder(fileobj=io.BytesIO(raw_b))
        im = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        ref = (np.asarray(im.dataobj) > 0.5).astype(np.uint8)
        z = tuple(float(v) for v in im.header.get_zooms()[:3])
        return ref, (z[0], z[1], z[2]), False
    # MAMA-MIA Expert Radiologist Tier A STV mask (untouched raw NIfTI!)
    im = nib.load(str(MM_RAW / "segmentations" / "expert" / f"{pid}.nii.gz"))
    ref = np.transpose((np.asarray(im.dataobj) > 0.5).astype(np.uint8), (2, 1, 0))
    z = tuple(float(v) for v in im.header.get_zooms()[:3])
    ax = "".join(nib.aff2axcodes(im.affine))
    flip_h = bool(cname == "mamamia_duke" and ax[1] == "A")
    return ref, (z[2], z[1], z[0]), flip_h


def _deterministic_rand_u(pid: str, cid: str) -> float:
    h = hashlib.sha256(f"B12_v5_1|{pid}|{cid}".encode("utf-8")).digest()
    return float(int.from_bytes(h[:8], "big")) / float(1 << 64)


def run_frozen_inference_cohort(
    cname: str,
    proto: Dict[str, object],
    pol: Dict[str, object],
    pipe: V5CandidatePipeline,
    es_v4: EarlyExamStore,
    device: torch.device,
) -> Dict[str, object]:
    """Run strictly label-free frozen V5.1 inference on one cohort (resumable per 25 patients)."""
    PRED51.mkdir(parents=True, exist_ok=True)
    dec_pq = PRED51 / f"{cname}_decisions.parquet"
    msk_npz = PRED51 / f"{cname}_masks_packed.npz"
    ckpt_dir = PRED51 / f"_ckpt_{cname}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if dec_pq.exists() and msk_npz.exists():
        print(f"[V5.1-INF] Reusing completed frozen predictions for {cname}...", flush=True)
        return {
            "decisions_parquet": str(dec_pq.relative_to(ROOT)).replace("\\", "/"),
            "masks_packed_npz": str(msk_npz.relative_to(ROOT)).replace("\\", "/"),
            "decisions_sha256": sha256_file(dec_pq),
            "masks_packed_sha256": sha256_file(msk_npz),
            "mask_grid_dhw": [48, 128, 128],
            "n_rows": int(len(pd.read_parquet(dec_pq))),
        }

    lf_path = (V5_IN / f"{cname}_label_free.parquet") if cname.startswith("ispy") else (V51_IN / f"{cname}_label_free.parquet")
    df_lf = pd.read_parquet(lf_path).sort_values("patient_key").reset_index(drop=True)

    sel_f3 = RecoverGuardSelector.from_serializable_dict(pol["selectors"]["B9_B10_F3_domain_invariant"])
    sel_f1 = RecoverGuardSelector.from_serializable_dict(pol["selectors"]["B8_F1_domain_invariant"])
    b7_gate = GenericUncertaintyGateB7.from_serializable_dict(pol["selectors"]["B7_generic_unc_gate"])
    b13_pred = StandardRegGenericHarmPredictorB13.from_serializable_dict(pol["selectors"]["B13_F2_domain_invariant"])

    g_mond_sd = MondrianSplitConformalHarmGuard.from_dict(pol["guards"]["primary_mondrian_single_draw"])
    g_mond_max = MondrianSplitConformalHarmGuard.from_dict(pol["guards"]["sensitivity_mondrian_patient_max"])
    g_un_mix = SplitConformalHarmGuard.from_dict(pol["guards"]["sensitivity_unstratified_mixture"])
    g_un_max = SplitConformalHarmGuard.from_dict(pol["guards"]["sensitivity_unstratified_patient_max"])
    g_b13_sd = SplitConformalHarmGuard.from_dict(pol["guards"]["matched_B13_single_draw"])
    g_b13_max = SplitConformalHarmGuard.from_dict(pol["guards"]["matched_B13_patient_max"])
    b12_rate = float(pol["B12_dev_matched_exec_rate_stress"])

    conds = (
        [{"id": "clean", "family": "clean", "group": "clean"}]
        + [{**c, "group": "primary_locked_stress"} for c in proto["perturbation_schedule"]["primary_locked_stress_6"]]
        + [{**c, "group": "held_out_ood_stress"} for c in proto["perturbation_schedule"]["held_out_ood_stress_5"]]
    )
    store_actions = ["0_identity", "G_robust_gain", "R_weighted_ngf", "RG_seq", "B3_ngf_unweighted", "B6_tta9"]

    # Check already-checkpointed patients
    done_pids = {p.stem for p in ckpt_dir.glob("*.parquet")}
    print(f"[V5.1-INF] Running frozen label-free inference on {cname}: N={len(df_lf)} x {len(conds)} conds (resuming {len(done_pids)} done)...", flush=True)
    t0 = time.perf_counter()
    n_run = 0

    for idx_p, row in df_lf.iterrows():
        pid = str(row["patient_key"])
        if pid in done_pids:
            continue
        pre_v, ear_v, sp_mm = _load_early_pair_label_free(cname, pid, es_v4)
        p_rows: List[Dict[str, object]] = []
        p_masks: Dict[str, np.ndarray] = {}

        for cspec in conds:
            cid = str(cspec["id"])
            cg = str(cspec["group"])
            if cid == "clean":
                pre_p, ear_p = pre_v, ear_v
            else:
                pt = apply_perturbation_v5(pre_v, ear_v, sp_mm, cspec, pid, rep=0, device=device)
                pre_p, ear_p = pt["pre_pert"], pt["early_pert"]

            # Fast batched GPU candidate execution (skips slow CPU B2 NMI & 36-pass TTA36; keeps B0, R, G, RG, B3, B6_tta9!)
            out = pipe.run_single_scan_condition(
                pre_p, ear_p, sp_mm,
                early_delay_s=float(row.get("early_delay_s", -1.0)),
                timing_known=bool(row.get("timing_known", False)),
                include_baselines=True,
                include_tta36=False,
                include_b1_b2=False,
            )

            fmap = out["action_features"]
            # B7 (B*) generic QC gate
            b7_act, b7_sc = b7_gate.predict_and_select(fmap)
            # B8 F1 domain-invariant selector
            pg_f1 = sel_f1.predict_action_gains(fmap)
            b8_act, b8_g = sel_f1.select_action(pg_f1)
            # B9 F3 domain-invariant selector (unguarded)
            pg_f3 = sel_f3.predict_action_gains(fmap)
            b9_act, b9_g = sel_f3.select_action(pg_f3)
            b9_valid = bool(b9_act == "0_identity" or float(fmap[b9_act].get("cand_valid_flag", 1.0)) >= 0.5)

            # B10 Primary: Mondrian Action-Stratified Single-Draw Split-Conformal Guard!
            b10_act, b10_exec, b10_u = g_mond_sd.decide(b9_act, b9_g, cand_valid=b9_valid)
            # Sensitivity guards (all frozen, zero test tuning!)
            b10_mmax_act, b10_mmax_exec, _ = g_mond_max.decide(b9_act, b9_g, cand_valid=b9_valid)
            b10_umix_act, b10_umix_exec, _ = g_un_mix.decide(b9_act, b9_g, cand_valid=b9_valid)
            b10_umax_act, b10_umax_exec, _ = g_un_max.decide(b9_act, b9_g, cand_valid=b9_valid)

            # Matched B13 (standard unweighted NGF B3 + F2_domain_invariant + SAME single-draw / max conformal rules!)
            b13_g = b13_pred.predict_gain_b3(out["b3_features"])
            b13_valid = bool(float(out["b3_features"].get("cand_valid_flag", 1.0)) >= 0.5 and np.isfinite(b13_g) and b13_g > 0.0)
            b13_act, b13_exec, _ = g_b13_sd.decide("B3_ngf_unweighted" if b13_valid else "0_identity", b13_g if b13_valid else 0.0, cand_valid=b13_valid)
            b13_max_act, b13_max_exec, _ = g_b13_max.decide("B3_ngf_unweighted" if b13_valid else "0_identity", b13_g if b13_valid else 0.0, cand_valid=b13_valid)

            # B12 dev-matched random control
            u_rnd = _deterministic_rand_u(pid, cid)
            valid_nz = [a for a in ("G_robust_gain", "R_weighted_ngf", "RG_seq") if float(fmap[a].get("cand_valid_flag", 0.0)) >= 0.5]
            if u_rnd < b12_rate and valid_nz:
                b12_act = valid_nz[int((u_rnd / max(b12_rate, 1e-9)) * len(valid_nz)) % len(valid_nz)]
            else:
                b12_act = "0_identity"

            p_rows.append({
                "patient_key": pid,
                "cohort": cname,
                "cond_id": cid,
                "cond_group": cg,
                "B0_action": "0_identity",
                "B3_action": "B3_ngf_unweighted",
                "B4_action": "G_robust_gain",
                "B5_R_action": "R_weighted_ngf",
                "B5_RG_action": "RG_seq",
                "B6_tta9_action": "B6_tta9",
                "B7_action": b7_act,
                "B8_action": b8_act,
                "B9_action": b9_act,
                "B10_action": b10_act,
                "B10_executed": bool(b10_exec),
                "B10_pred_gain": float(b9_g),
                "B10_upper_harm": float(b10_u),
                "B10_mmax_action": b10_mmax_act,
                "B10_mmax_executed": bool(b10_mmax_exec),
                "B10_umix_action": b10_umix_act,
                "B10_umix_executed": bool(b10_umix_exec),
                "B10_umax_action": b10_umax_act,
                "B10_umax_executed": bool(b10_umax_exec),
                "B12_action": b12_act,
                "B13_action": b13_act,
                "B13_executed": bool(b13_exec),
                "B13_max_action": b13_max_act,
                "B13_max_executed": bool(b13_max_exec),
                "pred_gain_R": float(pg_f3.get("R_weighted_ngf", float("-inf"))),
                "pred_gain_G": float(pg_f3.get("G_robust_gain", float("-inf"))),
                "pred_gain_RG": float(pg_f3.get("RG_seq", float("-inf"))),
            })

            for ak in store_actions:
                m_bin = (out["masks_canon"][ak] > 0).astype(np.uint8).ravel()
                p_masks[f"{pid}__{cid}__{ak}"] = np.packbits(m_bin)

        pd.DataFrame(p_rows).to_parquet(ckpt_dir / f"{pid}.parquet", index=False)
        np.savez(ckpt_dir / f"{pid}.npz", **p_masks)
        n_run += 1
        done_now = len(done_pids) + n_run
        if n_run % 10 == 0 or done_now == len(df_lf):
            el = time.perf_counter() - t0
            rem = (el / max(n_run, 1)) * (len(df_lf) - done_now) / 60.0
            print(f"  [{cname}] {done_now}/{len(df_lf)} patients ({el/60:.1f}m elapsed, ~{rem:.1f}m left)", flush=True)

    # Assemble final immutable prediction files & hash BEFORE reference join!
    print(f"[V5.1-INF] Assembling final packed predictions for {cname}...", flush=True)
    all_dfs = [pd.read_parquet(ckpt_dir / f"{pid}.parquet") for pid in df_lf["patient_key"].astype(str)]
    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_parquet(dec_pq, index=False)

    merged_masks: Dict[str, np.ndarray] = {}
    for pid in df_lf["patient_key"].astype(str):
        with np.load(ckpt_dir / f"{pid}.npz") as z:
            for k in z.files:
                merged_masks[k] = z[k]
    np.savez(msk_npz, **merged_masks)

    rec = {
        "decisions_parquet": str(dec_pq.relative_to(ROOT)).replace("\\", "/"),
        "masks_packed_npz": str(msk_npz.relative_to(ROOT)).replace("\\", "/"),
        "decisions_sha256": sha256_file(dec_pq),
        "masks_packed_sha256": sha256_file(msk_npz),
        "mask_grid_dhw": [48, 128, 128],
        "n_rows": int(len(df_all)),
    }
    print(f"[V5.1-INF] Locked & hashed {cname}: rows={rec['n_rows']}, dec_sha={rec['decisions_sha256'][:14]}...", flush=True)
    return rec


def evaluate_cohort_true_native(
    cname: str,
    cinfo: Dict[str, object],
    z_ispy1: Optional[zipfile.ZipFile],
) -> Dict[str, object]:
    """Evaluate hashed frozen predictions strictly against untouched raw native NIfTI references."""
    dec_p = ROOT / str(cinfo["decisions_parquet"])
    msk_p = ROOT / str(cinfo["masks_packed_npz"])
    assert sha256_file(dec_p) == cinfo["decisions_sha256"], f"Decisions SHA mismatch on {cname}!"
    assert sha256_file(msk_p) == cinfo["masks_packed_sha256"], f"Masks SHA mismatch on {cname}!"

    df_dec = pd.read_parquet(dec_p)
    grid_dhw = tuple(int(v) for v in cinfo["mask_grid_dhw"])
    n_vox = int(np.prod(grid_dhw))
    with np.load(msk_p) as mz:
        pdict = {k: mz[k] for k in mz.files}

    pids = sorted(df_dec["patient_key"].astype(str).unique().tolist())
    store_actions = ["0_identity", "G_robust_gain", "R_weighted_ngf", "RG_seq", "B3_ngf_unweighted", "B6_tta9"]

    eval_rows = []
    fid_accum: Dict[str, List[Dict[str, object]]] = {
        k: [] for k in ("B0_identity", "B7_generic_unc_gate", "B13_B3_conformal_guard", "B10_RECOVER_Guard_Plus")
    }
    t0 = time.perf_counter()

    for p_idx, pid in enumerate(pids):
        ref_nat, sp_nat, flip_h = _load_raw_native_reference(cname, pid, z_ispy1)
        nat_dhw = ref_nat.shape
        # Exact integer-block weights for bit-exact nearest-neighbor native Dice & volume!
        id_d = (np.arange(nat_dhw[0], dtype=np.int32) * grid_dhw[0]) // nat_dhw[0]
        id_h = (np.arange(nat_dhw[1], dtype=np.int32) * grid_dhw[1]) // nat_dhw[1]
        id_w = (np.arange(nat_dhw[2], dtype=np.int32) * grid_dhw[2]) // nat_dhw[2]
        cd = np.bincount(id_d, minlength=grid_dhw[0]).astype(np.int64)
        ch = np.bincount(id_h, minlength=grid_dhw[1]).astype(np.int64)
        cw = np.bincount(id_w, minlength=grid_dhw[2]).astype(np.int64)
        cell_vol = (cd[:, None, None] * ch[None, :, None] * cw[None, None, :]).ravel()
        rz, ry, rx = np.nonzero(ref_nat)
        ref_tot = int(rz.size)
        if ref_tot > 0:
            flat_r = (id_d[rz] * grid_dhw[1] + id_h[ry]) * grid_dhw[2] + id_w[rx]
            ref_cell_pos = np.bincount(flat_r, minlength=n_vox).astype(np.int64)
        else:
            ref_cell_pos = np.zeros(n_vox, dtype=np.int64)

        vox_cc = float(sp_nat[0] * sp_nat[1] * sp_nat[2]) / 1000.0
        ref_vol_cc = float(ref_tot) * vox_cc

        p_sub = df_dec[df_dec["patient_key"] == pid]
        for _, r in p_sub.iterrows():
            cid = str(r["cond_id"])
            cg = str(r["cond_group"])
            d_act: Dict[str, float] = {}
            v_act: Dict[str, float] = {}
            iou_act: Dict[str, float] = {}
            for ak in store_actions:
                m_c = np.unpackbits(pdict[f"{pid}__{cid}__{ak}"])[:n_vox].reshape(grid_dhw)
                if flip_h:
                    m_c = m_c[:, ::-1, :]  # Exact inverse of header-driven canonical Anterior-top flip!
                mf = m_c.ravel() > 0
                p_tot = int(cell_vol[mf].sum())
                inter = int(ref_cell_pos[mf].sum())
                denom = p_tot + ref_tot
                union = p_tot + ref_tot - inter
                d_act[ak] = 1.0 if denom == 0 else float(2.0 * inter / float(denom))
                iou_act[ak] = 1.0 if union == 0 else float(inter / float(union))
                v_act[ak] = float(p_tot) * vox_cc

            # Oracle over {0, G, R, RG}
            orc_d = max(d_act[a] for a in CANDIDATE_ACTIONS)

            rec_row = {
                "patient_key": pid,
                "cond_id": cid,
                "cond_group": cg,
                "ref_vol_cc": ref_vol_cc,
                "B10_action": str(r["B10_action"]),
                "B10_executed": bool(r["B10_executed"]),
                "B10_mmax_executed": bool(r["B10_mmax_executed"]),
                "B10_umix_executed": bool(r["B10_umix_executed"]),
                "B10_umax_executed": bool(r["B10_umax_executed"]),
                "B13_executed": bool(r["B13_executed"]),
                "dice__B0_identity": d_act["0_identity"],
                "dice__B3_ngf_unweighted": d_act["B3_ngf_unweighted"],
                "dice__B4_gain_only": d_act["G_robust_gain"],
                "dice__B5_R_weighted": d_act["R_weighted_ngf"],
                "dice__B5_RG_seq": d_act["RG_seq"],
                "dice__B6_tta9": d_act["B6_tta9"],
                "dice__B7_generic_unc_gate": d_act[str(r["B7_action"])],
                "dice__B8_F1_domain_inv": d_act[str(r["B8_action"])],
                "dice__B9_F3_unguarded": d_act[str(r["B9_action"])],
                "dice__B10_RECOVER_Guard_Plus": d_act[str(r["B10_action"])],
                "dice__B10_mondrian_max": d_act[str(r["B10_mmax_action"])],
                "dice__B10_unstrat_mix": d_act[str(r["B10_umix_action"])],
                "dice__B10_unstrat_max": d_act[str(r["B10_umax_action"])],
                "dice__B12_random_control": d_act[str(r["B12_action"])],
                "dice__B13_B3_conformal_guard": d_act[str(r["B13_action"])],
                "dice__B13_B3_conformal_max": d_act[str(r["B13_max_action"])],
                "dice__B11_oracle": orc_d,
            }
            eval_rows.append(rec_row)

            # Fast native volumetric/detection fidelity on primary locked stress
            if cg == "primary_locked_stress":
                for m_tag, col_act in (
                    ("B0_identity", "0_identity"),
                    ("B7_generic_unc_gate", str(r["B7_action"])),
                    ("B13_B3_conformal_guard", str(r["B13_action"])),
                    ("B10_RECOVER_Guard_Plus", str(r["B10_action"])),
                ):
                    fid_accum[m_tag].append({
                        "ref_vol_cc": ref_vol_cc,
                        "pred_vol_cc": v_act[col_act],
                        "iou": iou_act[col_act],
                        "empty": v_act[col_act] <= 1e-9,
                    })

        if (p_idx + 1) % 50 == 0 or (p_idx + 1) == len(pids):
            print(f"  [EVAL {cname}] {p_idx+1}/{len(pids)} native volumes scored ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_ev = pd.DataFrame(eval_rows)
    df_ev.to_parquet(PRED51 / f"{cname}_native_eval_rows.parquet", index=False)

    # Aggregate patient-cluster statistics, paired bootstrap CIs, Holm-Bonferroni, harm & McNemar!
    methods = [
        "B0_identity", "B3_ngf_unweighted", "B4_gain_only", "B5_R_weighted", "B5_RG_seq",
        "B6_tta9", "B7_generic_unc_gate", "B8_F1_domain_inv", "B9_F3_unguarded",
        "B10_RECOVER_Guard_Plus", "B10_mondrian_max", "B10_unstrat_mix", "B10_unstrat_max",
        "B12_random_control", "B13_B3_conformal_guard", "B13_B3_conformal_max", "B11_oracle",
    ]
    groups = {
        "clean": df_ev[df_ev["cond_group"] == "clean"],
        "primary_locked_stress": df_ev[df_ev["cond_group"] == "primary_locked_stress"],
        "motion_subset": df_ev[df_ev["cond_id"].isin(["trans_6mm", "rot_4deg", "mix_t4_g25"])],
        "held_out_ood_stress": df_ev[df_ev["cond_group"] == "held_out_ood_stress"],
    }

    summaries: Dict[str, object] = {}
    for gname, gdf in groups.items():
        pat_means = gdf.groupby("patient_key")[[f"dice__{m}" for m in methods]].mean().sort_index()
        summaries[gname] = {
            m: patient_mean_ci(pat_means[f"dice__{m}"].to_numpy(), seed=42)
            for m in methods
        }

    # Paired contrasts for primary B10_RECOVER_Guard_Plus
    contrasts: Dict[str, Dict[str, object]] = {}
    for gname, gdf in groups.items():
        pm = gdf.groupby("patient_key")[[f"dice__{m}" for m in methods]].mean().sort_index()
        b10_v = pm["dice__B10_RECOVER_Guard_Plus"].to_numpy()
        c_dict = {
            "B10_vs_B0": paired_patient_bootstrap_diff(b10_v, pm["dice__B0_identity"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_Bstar_B7": paired_patient_bootstrap_diff(b10_v, pm["dice__B7_generic_unc_gate"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B13_conformal_B3": paired_patient_bootstrap_diff(b10_v, pm["dice__B13_B3_conformal_guard"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B3_ngf": paired_patient_bootstrap_diff(b10_v, pm["dice__B3_ngf_unweighted"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B6_tta9": paired_patient_bootstrap_diff(b10_v, pm["dice__B6_tta9"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B8_F1": paired_patient_bootstrap_diff(b10_v, pm["dice__B8_F1_domain_inv"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B9_unguarded": paired_patient_bootstrap_diff(b10_v, pm["dice__B9_F3_unguarded"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B5_R": paired_patient_bootstrap_diff(b10_v, pm["dice__B5_R_weighted"].to_numpy(), n_bootstrap=2000, seed=42),
            "B10_vs_B5_RG": paired_patient_bootstrap_diff(b10_v, pm["dice__B5_RG_seq"].to_numpy(), n_bootstrap=2000, seed=42),
        }
        p_adj = holm_bonferroni_adjust({
            "B10_vs_B0": float(c_dict["B10_vs_B0"]["p_boot_two_sided"]),
            "B10_vs_Bstar_B7": float(c_dict["B10_vs_Bstar_B7"]["p_boot_two_sided"]),
        })
        c_dict["B10_vs_B0"]["p_holm"] = p_adj["B10_vs_B0"]
        c_dict["B10_vs_Bstar_B7"]["p_holm"] = p_adj["B10_vs_Bstar_B7"]
        contrasts[gname] = c_dict

    # Harm, coverage, severe-failure reduction & action routing
    def _harm_block(sub_df: pd.DataFrame, m_col: str, ex_col: str) -> Dict[str, object]:
        d0 = sub_df["dice__B0_identity"].to_numpy()
        dm = sub_df[m_col].to_numpy()
        ex = sub_df[ex_col].to_numpy(dtype=bool)
        diff = dm - d0
        h_any = ex & (diff < -1e-12)
        h_02 = ex & (diff < -0.02 - 1e-12)
        n_rows = int(len(sub_df))
        n_ex = int(ex.sum())
        tmp = pd.DataFrame({"pk": sub_df["patient_key"].values, "h_any": h_any, "h_02": h_02, "ex": ex})
        pat_any = tmp.groupby("pk")["h_any"].any()
        pat_02 = tmp.groupby("pk")["h_02"].any()
        return {
            "n_patients": int(len(pat_any)),
            "n_rows": n_rows,
            "coverage_rows": round(float(n_ex / max(n_rows, 1)), 6),
            "row_any_harm": clopper_pearson_bounds(int(h_any.sum()), n_rows),
            "row_harm_gt002": clopper_pearson_bounds(int(h_02.sum()), n_rows),
            "patient_any_harm": clopper_pearson_bounds(int(pat_any.sum()), int(len(pat_any))),
            "patient_harm_gt002": clopper_pearson_bounds(int(pat_02.sum()), int(len(pat_02))),
            "conditional_exec_harm_gt002": clopper_pearson_bounds(int(h_02.sum()), n_ex) if n_ex > 0 else {"k": 0, "n": 0, "rate": 0.0},
            "conditional_exec_mean_delta": round(float(diff[ex].mean()), 6) if n_ex > 0 else 0.0,
        }

    st_df = groups["primary_locked_stress"]
    cl_df = groups["clean"]
    ood_df = groups["held_out_ood_stress"]
    sched_df = df_ev[df_ev["cond_group"].isin(["clean", "primary_locked_stress"])]

    harm_and_cov = {
        "clean_B10": _harm_block(cl_df, "dice__B10_RECOVER_Guard_Plus", "B10_executed"),
        "stress_B10": _harm_block(st_df, "dice__B10_RECOVER_Guard_Plus", "B10_executed"),
        "ood_B10": _harm_block(ood_df, "dice__B10_RECOVER_Guard_Plus", "B10_executed"),
        "schedule_clean_plus_stress_B10": _harm_block(sched_df, "dice__B10_RECOVER_Guard_Plus", "B10_executed"),
        "stress_B10_mondrian_max": _harm_block(st_df, "dice__B10_mondrian_max", "B10_mmax_executed"),
        "stress_B13": _harm_block(st_df, "dice__B13_B3_conformal_guard", "B13_executed"),
    }

    sev_vs_b0 = severe_failure_transitions(
        st_df["dice__B0_identity"].to_numpy(),
        st_df["dice__B10_RECOVER_Guard_Plus"].to_numpy(),
        thresh=0.50,
    )
    sev_vs_b7 = severe_failure_transitions(
        st_df["dice__B7_generic_unc_gate"].to_numpy(),
        st_df["dice__B10_RECOVER_Guard_Plus"].to_numpy(),
        thresh=0.50,
    )

    # Per-condition breakdown
    per_cond = {}
    for cid, grp in df_ev.groupby("cond_id", sort=True):
        per_cond[str(cid)] = {
            "B0_mean": round(float(grp["dice__B0_identity"].mean()), 6),
            "B3_mean": round(float(grp["dice__B3_ngf_unweighted"].mean()), 6),
            "B5_R_mean": round(float(grp["dice__B5_R_weighted"].mean()), 6),
            "B7_Bstar_mean": round(float(grp["dice__B7_generic_unc_gate"].mean()), 6),
            "B13_mean": round(float(grp["dice__B13_B3_conformal_guard"].mean()), 6),
            "B10_mean": round(float(grp["dice__B10_RECOVER_Guard_Plus"].mean()), 6),
            "B10_exec_rate": round(float(grp["B10_executed"].mean()), 6),
        }

    # Fidelity summary
    fidelity = {}
    for m_tag, flist in fid_accum.items():
        fdf = pd.DataFrame(flist)
        rv = fdf["ref_vol_cc"].to_numpy()
        pv = fdf["pred_vol_cc"].to_numpy()
        fidelity[m_tag] = {
            "detection_sensitivity_iou10": round(float((fdf["iou"] >= 0.10).mean()), 6),
            "n_empty": int(fdf["empty"].sum()),
            "vol_abs_err_median_cc": round(float(np.median(np.abs(pv - rv))), 4),
            "vol_icc_2_1": round(float(compute_icc_2_1(rv, pv)), 4),
        }

    # Subgroup breakdown for MAMA-MIA DUKE (vendor & field strength!)
    subgroups = {}
    if cname == "mamamia_duke":
        meta_lf = pd.read_parquet(V51_IN / "mamamia_duke_label_free.parquet")[["patient_key", "manufacturer", "field_strength"]]
        st_m = st_df.merge(meta_lf, on="patient_key", how="left")
        cl_m = cl_df.merge(meta_lf, on="patient_key", how="left")
        for col in ("manufacturer", "field_strength"):
            subgroups[col] = {}
            for val, grp in st_m.groupby(col):
                pm = grp.groupby("patient_key")[["dice__B0_identity", "dice__B7_generic_unc_gate", "dice__B13_B3_conformal_guard", "dice__B10_RECOVER_Guard_Plus"]].mean()
                cl_g = cl_m[cl_m[col] == val].groupby("patient_key")[["dice__B0_identity", "dice__B10_RECOVER_Guard_Plus"]].mean()
                subgroups[col][str(val)] = {
                    "n_patients": int(len(pm)),
                    "clean_B0": round(float(cl_g["dice__B0_identity"].mean()), 4),
                    "clean_B10": round(float(cl_g["dice__B10_RECOVER_Guard_Plus"].mean()), 4),
                    "stress_B0": round(float(pm["dice__B0_identity"].mean()), 4),
                    "stress_B7": round(float(pm["dice__B7_generic_unc_gate"].mean()), 4),
                    "stress_B13": round(float(pm["dice__B13_B3_conformal_guard"].mean()), 4),
                    "stress_B10": round(float(pm["dice__B10_RECOVER_Guard_Plus"].mean()), 4),
                    "stress_delta_B10_B0": round(float((pm["dice__B10_RECOVER_Guard_Plus"] - pm["dice__B0_identity"]).mean()), 4),
                }

    return {
        "n_patients": len(pids),
        "n_rows": len(df_ev),
        "summaries": summaries,
        "contrasts": contrasts,
        "harm_and_coverage": harm_and_cov,
        "severe_failure_lt050_vs_B0": sev_vs_b0,
        "severe_failure_lt050_vs_B7": sev_vs_b7,
        "action_distribution_clean": cl_df["B10_action"].value_counts().to_dict(),
        "action_distribution_stress": st_df["B10_action"].value_counts().to_dict(),
        "action_distribution_ood": ood_df["B10_action"].value_counts().to_dict(),
        "per_condition": per_cond,
        "native_fidelity_primary_stress": fidelity,
        "subgroups": subgroups,
    }


def run_independent_recomp_all_4(manifest: Dict[str, object], master: Dict[str, object], z_ispy1: Optional[zipfile.ZipFile]) -> Dict[str, object]:
    """Independently recompute primary native Dice directly from raw NIfTIs & packed masks (full-3D cross-check on 10/cohort)."""
    diffs: Dict[str, float] = {}
    cohorts_out: Dict[str, object] = {}
    for cname, cinfo in manifest["cohorts"].items():
        dec_p = ROOT / str(cinfo["decisions_parquet"])
        msk_p = ROOT / str(cinfo["masks_packed_npz"])
        df_dec = pd.read_parquet(dec_p)
        sub_df = df_dec[df_dec["cond_group"].isin(["clean", "primary_locked_stress"])].copy()
        grid_dhw = tuple(int(v) for v in cinfo["mask_grid_dhw"])
        n_vox = int(np.prod(grid_dhw))
        with np.load(msk_p) as mz:
            pdict = {k: mz[k] for k in mz.files}

        pids = sorted(sub_df["patient_key"].astype(str).unique().tolist())
        rows = []
        full3d_max = 0.0
        for p_idx, pid in enumerate(pids):
            ref_nat, _, flip_h = _load_raw_native_reference(cname, pid, z_ispy1)
            nat_dhw = ref_nat.shape
            id_d = (np.arange(nat_dhw[0], dtype=np.int32) * grid_dhw[0]) // nat_dhw[0]
            id_h = (np.arange(nat_dhw[1], dtype=np.int32) * grid_dhw[1]) // nat_dhw[1]
            id_w = (np.arange(nat_dhw[2], dtype=np.int32) * grid_dhw[2]) // nat_dhw[2]
            cd = np.bincount(id_d, minlength=grid_dhw[0]).astype(np.int64)
            ch = np.bincount(id_h, minlength=grid_dhw[1]).astype(np.int64)
            cw = np.bincount(id_w, minlength=grid_dhw[2]).astype(np.int64)
            cell_vol = (cd[:, None, None] * ch[None, :, None] * cw[None, None, :]).ravel()
            rz, ry, rx = np.nonzero(ref_nat)
            ref_tot = int(rz.size)
            ref_cell = np.bincount((id_d[rz] * grid_dhw[1] + id_h[ry]) * grid_dhw[2] + id_w[rx], minlength=n_vox).astype(np.int64) if ref_tot > 0 else np.zeros(n_vox, dtype=np.int64)

            for r_idx, (_, r) in enumerate(sub_df[sub_df["patient_key"] == pid].iterrows()):
                cid = str(r["cond_id"])
                vals = {}
                for tag, col in (("B0", "B0_action"), ("B7", "B7_action"), ("B10", "B10_action")):
                    mk = str(r[col])
                    mc = np.unpackbits(pdict[f"{pid}__{cid}__{mk}"])[:n_vox].reshape(grid_dhw)
                    if flip_h:
                        mc = mc[:, ::-1, :]
                    mf = mc.ravel() > 0
                    p_tot = int(cell_vol[mf].sum())
                    inter = int(ref_cell[mf].sum())
                    d_ex = 1.0 if (p_tot + ref_tot) == 0 else float(2.0 * inter / float(p_tot + ref_tot))
                    if p_idx < 5 and r_idx < 2:
                        mn = (mc > 0)[id_d][:, id_h][:, :, id_w]
                        rn = ref_nat > 0
                        s_tot = int(mn.sum()) + int(rn.sum())
                        d3 = 1.0 if s_tot == 0 else float(2.0 * int((mn & rn).sum()) / float(s_tot))
                        full3d_max = max(full3d_max, abs(d_ex - d3))
                        assert abs(d_ex - d3) < 1e-12
                    vals[tag] = d_ex
                rows.append({"patient_key": pid, "cond_group": str(r["cond_group"]), **vals})

        dfr = pd.DataFrame(rows)
        st = dfr[dfr["cond_group"] == "primary_locked_stress"].groupby("patient_key")[["B0", "B7", "B10"]].mean()
        cl = dfr[dfr["cond_group"] == "clean"]
        rep = master["cohorts"][cname]
        re_b10_st = round(float(st["B10"].mean()), 6)
        re_db0 = round(float((st["B10"] - st["B0"]).mean()), 6)
        re_db7 = round(float((st["B10"] - st["B7"]).mean()), 6)
        re_cl = round(float((cl["B10"] - cl["B0"]).mean()), 6)

        cdiffs = {
            f"{cname}__stress_B10": abs(re_b10_st - float(rep["summaries"]["primary_locked_stress"]["B10_RECOVER_Guard_Plus"]["mean"])),
            f"{cname}__stress_delta_B0": abs(re_db0 - float(rep["contrasts"]["primary_locked_stress"]["B10_vs_B0"]["point_diff"])),
            f"{cname}__stress_delta_B7": abs(re_db7 - float(rep["contrasts"]["primary_locked_stress"]["B10_vs_Bstar_B7"]["point_diff"])),
            f"{cname}__clean_delta_B0": abs(re_cl - float(rep["contrasts"]["clean"]["B10_vs_B0"]["point_diff"])),
        }
        diffs.update(cdiffs)
        cohorts_out[cname] = {"n_patients": len(pids), "max_abs_diff": max(cdiffs.values()), "full3d_crosscheck_max_diff": full3d_max}

    max_diff = max(diffs.values()) if diffs else 0.0
    return {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tolerance": 1e-10,
        "max_abs_diff": max_diff,
        "status": "PASS" if max_diff < 1e-10 else "FAIL",
        "cohorts": cohorts_out,
        "diffs_by_metric": diffs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-clean-source", action="store_true")
    ap.add_argument("--cohorts", nargs="+", default=["ispy2_internal_test", "ispy1_external", "mamamia_nact", "mamamia_duke"])
    args = ap.parse_args()

    _keep_windows_awake(True)
    AUD51.mkdir(parents=True, exist_ok=True)
    PRED51.mkdir(parents=True, exist_ok=True)

    proto = yaml.safe_load((ROOT / "configs" / "protocol_v5_1.yaml").read_text(encoding="utf-8"))
    pol = json.loads((POL51 / "frozen_v5_1_policy.json").read_text(encoding="utf-8"))
    fm = write_freeze_manifest_v5_1(require_clean_source=args.require_clean_source)
    print(f"[V5.1-FREEZE] Locked commit={fm['v5_1_frozen_source_commit'][:10]} (dirty={fm['source_tree_dirty_at_freeze']})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = V5CandidatePipeline(ROOT, device=device)
    es_v4 = EarlyExamStore(ROOT / "data" / "v4_early_only")

    # Stage 1: Strictly Label-Free Frozen Inference across ALL requested cohorts (ZERO reference masks loaded!)
    manifest = {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_commit": fm["v5_1_frozen_source_commit"],
        "protocol_sha256": fm["protocol_sha256"],
        "policy_sha256": fm["frozen_v5_1_policy_sha256"],
        "reference_access_before_hash": False,
        "cohorts": {},
    }
    for cname in args.cohorts:
        manifest["cohorts"][cname] = run_frozen_inference_cohort(cname, proto, pol, pipe, es_v4, device)

    man_p = AUD51 / "frozen_prediction_manifest_v5_1.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[V5.1-INF] ALL {len(args.cohorts)} COHORTS FROZEN & SHA-256 HASHED BEFORE REFERENCE JOIN!", flush=True)

    # Free GPU memory before pure CPU native-grid evaluation
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: True Untouched Native-Grid Evaluation across ALL 4 cohorts
    z_ispy1 = zipfile.ZipFile(ROOT / "data" / "raw" / "BreastDCEDL_spy1.zip", "r")
    master = {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_commit": fm["v5_1_frozen_source_commit"],
        "protocol_sha256": fm["protocol_sha256"],
        "policy_sha256": fm["frozen_v5_1_policy_sha256"],
        "guards_used": pol["guards"],
        "cohorts": {},
    }
    for cname in args.cohorts:
        print(f"[V5.1-EVAL] Evaluating true native-grid metrics for {cname}...", flush=True)
        master["cohorts"][cname] = evaluate_cohort_true_native(cname, manifest["cohorts"][cname], z_ispy1)

    (AUD51 / "v5_1_master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Stage 3: Independent Raw-NIfTI Recomputation (< 1e-10)
    print("[V5.1-RECOMP] Running independent raw-NIfTI metric recomputation across all cohorts...", flush=True)
    recomp = run_independent_recomp_all_4(manifest, master, z_ispy1)
    z_ispy1.close()
    (AUD51 / "independent_recomputation_v5_1.json").write_text(json.dumps(recomp, indent=2), encoding="utf-8")

    # Print crisp executive summary across ALL 4 cohorts!
    print("\n================ V5.1 (RECOVER-Guard+) 4-COHORT SUMMARY ================", flush=True)
    for cname in args.cohorts:
        c = master["cohorts"][cname]
        cl_d = c["contrasts"]["clean"]["B10_vs_B0"]
        st_b0 = c["contrasts"]["primary_locked_stress"]["B10_vs_B0"]
        st_b7 = c["contrasts"]["primary_locked_stress"]["B10_vs_Bstar_B7"]
        st_b13 = c["contrasts"]["primary_locked_stress"]["B10_vs_B13_conformal_B3"]
        ood_b0 = c["contrasts"]["held_out_ood_stress"]["B10_vs_B0"]
        cov = c["harm_and_coverage"]["stress_B10"]["coverage_rows"]
        h02 = c["harm_and_coverage"]["stress_B10"]["row_harm_gt002"]["rate"]
        fred = c["severe_failure_lt050_vs_B0"]["relative_reduction"]
        b0_cl = c["summaries"]["clean"]["B0_identity"]["mean"]
        b10_cl = c["summaries"]["clean"]["B10_RECOVER_Guard_Plus"]["mean"]
        b0_st = c["summaries"]["primary_locked_stress"]["B0_identity"]["mean"]
        b7_st = c["summaries"]["primary_locked_stress"]["B7_generic_unc_gate"]["mean"]
        b10_st = c["summaries"]["primary_locked_stress"]["B10_RECOVER_Guard_Plus"]["mean"]
        print(
            f"  {cname:20s} (N={c['n_patients']:3d}) | "
            f"Clean: {b0_cl:.4f}->{b10_cl:.4f} ({cl_d['point_diff']:+.4f} [{cl_d['ci95_low']:+.4f},{cl_d['ci95_high']:+.4f}]) | "
            f"Stress: B0={b0_st:.4f}, B*={b7_st:.4f}, B10={b10_st:.4f} (vsB0={st_b0['point_diff']:+.4f}, vsB*={st_b7['point_diff']:+.4f}, vsB13={st_b13['point_diff']:+.4f}) | "
            f"OOD vsB0={ood_b0['point_diff']:+.4f} | cov={cov:.1%}, harm>0.02={h02:.1%}, fail_red={fred:.1%}",
            flush=True,
        )
    print(f"Independent recomputation: status={recomp['status']}, max_abs_diff={recomp['max_abs_diff']:.2e}", flush=True)


if __name__ == "__main__":
    main()
