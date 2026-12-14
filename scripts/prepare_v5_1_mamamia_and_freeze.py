"""V5.1 Preparation, Dev Fit (I-SPY2 val N=140), & Independent Calibration (I-SPY2 cal N=92).

Strictly BEFORE any frozen inference on I-SPY2 test, I-SPY1, MAMA-MIA DUKE, or MAMA-MIA NACT:
  1. Audits ALL 291 DUKE + 64 NACT = 355 fresh MAMA-MIA native NIfTI headers/affines and
     verifies ZERO patient overlap across all 6 cohorts/splits.
  2. Extracts strictly label-free canonical (48, 128, 128) early-only pairs (pre _0000, early _0001)
     for DUKE & NACT into `data/v5_1_early_inputs/` (applying header-driven Anterior-top flip_h
     strictly when NIfTI axcodes[1] == 'A' so axial DUKE matches I-SPY2 canonical orientation;
     zero reference mask, delayed phase, or outcome access!).
  3. Fits V5.1 domain-invariant bounded selectors (`F3_domain_invariant`, `F1_domain_invariant`,
     `B7`, and matched `B13` with `F2_domain_invariant`, `z_clip=3.5`) strictly on I-SPY2 val (N=140).
  4. Runs frozen candidate features ONCE on I-SPY2 calibration (N=92 x 7 = 644 scan-conds, cached
     permanently) and fits the exact finite-sample Mondrian Action-Stratified Split-Conformal Harm
     Guard (and all prespecified sensitivity guards + matched B13 guard).
  5. Writes `artifacts/v5_1_frozen_policy/frozen_v5_1_policy.json`,
     `reports/scientific_audit_v5_1/mamamia_geometry_and_overlap_audit.json`, and
     `reports/scientific_audit_v5_1/v5_1_dev_and_calibration.json`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore
from onco_adapt.evaluation.paired_action_metrics_v5 import (
    evaluate_single_scan_native_fast_exact,
    inverse_resample_mask_nearest_v5,
)
from onco_adapt.imaging.phase_correction_v5 import CANDIDATE_ACTIONS, apply_perturbation_v5
from onco_adapt.models.racer_v5 import (
    F1_DOMAIN_INVARIANT_COLS,
    F2_DOMAIN_INVARIANT_COLS,
    F3_DOMAIN_INVARIANT_COLS,
    GenericUncertaintyGateB7,
    MondrianSplitConformalHarmGuard,
    RecoverGuardSelector,
    SplitConformalHarmGuard,
    StandardRegGenericHarmPredictorB13,
)
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline, load_native_ref_ispy2


ROOT = Path(__file__).resolve().parents[1]
MM_RAW = ROOT / "data" / "raw" / "mama_mia"
V51_IN = ROOT / "data" / "v5_1_early_inputs"
AUD51 = ROOT / "reports" / "scientific_audit_v5_1"
POL51 = ROOT / "artifacts" / "v5_1_frozen_policy"
CAL51 = ROOT / "artifacts" / "v5_1_cal_cache"
CANON_DHW = (48, 128, 128)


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


def _resample_trilinear_np(vol_dhw: np.ndarray, out_dhw: Tuple[int, int, int] = CANON_DHW) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(vol_dhw, dtype=np.float32))[None, None]
    out = F.interpolate(t, size=out_dhw, mode="trilinear", align_corners=False)
    return out[0, 0].numpy().astype(np.float32)


def _extract_one_mamamia_case(args: Tuple[str, str, str, str]) -> Dict[str, object]:
    """Worker: extract strictly label-free early pair (0000, 0001) + header-only affine audit."""
    ds, pid, mm_raw_str, out_dir_str = args
    mm = Path(mm_raw_str)
    out_dir = Path(out_dir_str)
    p0 = mm / "images" / pid / f"{pid}_0000.nii.gz"
    p1 = mm / "images" / pid / f"{pid}_0001.nii.gz"
    pm = mm / "segmentations" / "expert" / f"{pid}.nii.gz"

    im0 = nib.load(str(p0))
    im1 = nib.load(str(p1))
    imm = nib.load(str(pm))  # Header-only check; mask dataobj is NEVER read here!
    aff_diff = float(max(np.max(np.abs(im0.affine - im1.affine)), np.max(np.abs(im0.affine - imm.affine))))
    shape_match = bool(im0.shape == im1.shape == imm.shape)
    axcodes = "".join(nib.aff2axcodes(im0.affine))

    # Native (X, Y, Z) -> transpose (2, 1, 0) -> (D=Z, H=Y, W=X)
    zooms_xyz = tuple(float(z) for z in im0.header.get_zooms()[:3])
    nat_dhw = (int(im0.shape[2]), int(im0.shape[1]), int(im0.shape[0]))
    sp_nat_dhw = (zooms_xyz[2], zooms_xyz[1], zooms_xyz[0])
    # Header-driven canonical Anterior-top flip strictly for axial LAI (DUKE) to match I-SPY2!
    flip_h = bool(ds == "DUKE" and axcodes[1] == "A")

    npz_path = out_dir / f"{pid}.npz"
    if not npz_path.exists():
        pre_nat = np.transpose(np.asarray(im0.dataobj, dtype=np.float32), (2, 1, 0))
        ear_nat = np.transpose(np.asarray(im1.dataobj, dtype=np.float32), (2, 1, 0))
        if flip_h:
            pre_nat = pre_nat[:, ::-1, :].copy()
            ear_nat = ear_nat[:, ::-1, :].copy()
        pre_c = _resample_trilinear_np(pre_nat, CANON_DHW)
        ear_c = _resample_trilinear_np(ear_nat, CANON_DHW)
        # Canonical physical spacing in mm on (48, 128, 128) grid
        sp_canon = np.array([
            sp_nat_dhw[0] * (nat_dhw[0] / float(CANON_DHW[0])),
            sp_nat_dhw[1] * (nat_dhw[1] / float(CANON_DHW[1])),
            sp_nat_dhw[2] * (nat_dhw[2] / float(CANON_DHW[2])),
        ], dtype=np.float32)
        np.savez_compressed(
            npz_path,
            pre=pre_c.astype(np.float16),
            early=ear_c.astype(np.float16),
            spacing_dhw_mm=sp_canon,
            native_dhw=np.array(nat_dhw, dtype=np.int32),
            native_spacing_dhw_mm=np.array(sp_nat_dhw, dtype=np.float32),
            flip_h=np.array([1 if flip_h else 0], dtype=np.uint8),
        )

    return {
        "patient_key": pid,
        "cohort": f"mamamia_{ds.lower()}",
        "dataset": ds,
        "fov_type": "bilateral_axial_full_fov" if ds == "DUKE" else "unilateral_sagittal_full_fov",
        "axcodes": axcodes,
        "flip_h_canonical": flip_h,
        "native_d": nat_dhw[0],
        "native_h": nat_dhw[1],
        "native_w": nat_dhw[2],
        "native_dz_mm": round(sp_nat_dhw[0], 4),
        "native_dy_mm": round(sp_nat_dhw[1], 4),
        "native_dx_mm": round(sp_nat_dhw[2], 4),
        "affine_max_diff": aff_diff,
        "shape_match": shape_match,
    }


def prepare_mamamia_label_free_inputs(workers: int = 4) -> Dict[str, object]:
    """Extract strictly label-free early-only inputs for DUKE (291) & NACT (64) and audit geometry/overlap."""
    t0 = time.perf_counter()
    V51_IN.mkdir(parents=True, exist_ok=True)
    AUD51.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_excel(MM_RAW / "clinical_and_imaging_info.xlsx")
    summary: Dict[str, object] = {}

    for ds in ("DUKE", "NACT"):
        cname = f"mamamia_{ds.lower()}"
        out_dir = V51_IN / cname
        out_dir.mkdir(parents=True, exist_ok=True)
        pids = sorted([d.name for d in (MM_RAW / "images").iterdir() if d.is_dir() and d.name.startswith(ds + "_")])
        print(f"[V5.1-PREP] Extracting label-free early pairs for {cname} (N={len(pids)}, workers={workers})...", flush=True)
        tasks = [(ds, pid, str(MM_RAW), str(out_dir)) for pid in pids]
        rows: List[Dict[str, object]] = []
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_extract_one_mamamia_case, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if i % 50 == 0 or i == len(pids):
                    print(f"  [{cname}] {i}/{len(pids)} extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

        df_lf = pd.DataFrame(rows).sort_values("patient_key").reset_index(drop=True)
        # Attach strictly scanner/protocol label-free metadata (NO outcome, NO pCR, NO tumor ROI!)
        meta_sub = df_meta[df_meta["dataset"] == ds][
            ["patient_id", "manufacturer", "field_strength", "fat_suppressed", "view", "bilateral_mri"]
        ].rename(columns={"patient_id": "patient_key"})
        df_lf = df_lf.merge(meta_sub, on="patient_key", how="left")
        df_lf["early_delay_s"] = -1.0
        df_lf["timing_known"] = False  # Intentionally unused by V5.1 domain-invariant selector!
        pq_path = V51_IN / f"{cname}_label_free.parquet"
        df_lf.to_parquet(pq_path, index=False)

        assert int((df_lf["affine_max_diff"] >= 1e-4).sum()) == 0, f"Affine mismatch found in {cname}!"
        assert bool(df_lf["shape_match"].all()), f"Shape mismatch found in {cname}!"
        summary[cname] = {
            "n_patients": int(len(df_lf)),
            "all_affines_verified_clean": True,
            "max_affine_diff": float(df_lf["affine_max_diff"].max()),
            "axcodes_counts": df_lf["axcodes"].value_counts().to_dict(),
            "flip_h_applied_count": int(df_lf["flip_h_canonical"].sum()),
            "manufacturer_counts": df_lf["manufacturer"].fillna("UNKNOWN").value_counts().to_dict(),
            "field_strength_counts": {str(k): int(v) for k, v in df_lf["field_strength"].value_counts().items()},
            "parquet_path": str(pq_path.relative_to(ROOT)).replace("\\", "/"),
            "parquet_sha256": sha256_file(pq_path),
        }

    # Verify ZERO patient overlap across ALL 6 cohorts/splits!
    v5_in = ROOT / "data" / "v5_early_inputs"
    id_sets = {
        "ispy2_val": set(pd.read_parquet(v5_in / "ispy2_val_label_free.parquet")["patient_key"].astype(str)),
        "ispy2_calibration": set(pd.read_parquet(v5_in / "ispy2_calibration_label_free.parquet")["patient_key"].astype(str)),
        "ispy2_internal_test": set(pd.read_parquet(v5_in / "ispy2_internal_test_label_free.parquet")["patient_key"].astype(str)),
        "ispy1_external": set(pd.read_parquet(v5_in / "ispy1_external_label_free.parquet")["patient_key"].astype(str)),
        "mamamia_duke": set(pd.read_parquet(V51_IN / "mamamia_duke_label_free.parquet")["patient_key"].astype(str)),
        "mamamia_nact": set(pd.read_parquet(V51_IN / "mamamia_nact_label_free.parquet")["patient_key"].astype(str)),
    }
    overlaps = {}
    keys = sorted(id_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ov = len(id_sets[keys[i]] & id_sets[keys[j]])
            overlaps[f"{keys[i]}__vs__{keys[j]}"] = ov
            assert ov == 0, f"Patient overlap detected between {keys[i]} and {keys[j]}!"

    audit = {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_ALL_355_VERIFIED_ZERO_OVERLAP",
        "fresh_confirmatory_cohorts": summary,
        "pairwise_overlaps_all_6_splits": overlaps,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (AUD51 / "mamamia_geometry_and_overlap_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[V5.1-PREP] All 355 MAMA-MIA early pairs extracted & verified (0 affine mismatches, 0 overlaps, {audit['elapsed_sec']}s)!", flush=True)
    return audit


def fit_dev_and_calibrate_v5_1(proto: Dict[str, object]) -> Dict[str, object]:
    """Fit V5.1 domain-invariant selectors strictly on I-SPY2 val (N=140) and calibrate strictly on I-SPY2 cal (N=92)."""
    t0 = time.perf_counter()
    POL51.mkdir(parents=True, exist_ok=True)
    CAL51.mkdir(parents=True, exist_ok=True)
    AUD51.mkdir(parents=True, exist_ok=True)

    scfg = proto["selector_and_guard"]
    z_clip = float(scfg["z_clip"])
    alpha_grid = [float(a) for a in scfg["alpha_grid"]]
    conf_alpha = float(scfg["conformal_alpha"])
    conf_eta = float(scfg["conformal_eta_primary"])

    # 1. Fit strictly on I-SPY2 val (N=140) cached features (ZERO test/external/MAMA-MIA access!)
    df_dev = pd.read_parquet(ROOT / "artifacts" / "v5_dev_cache" / "dev_features_full_140.parquet")
    df_dev_b3 = pd.read_parquet(ROOT / "artifacts" / "v5_dev_cache" / "dev_b3_features_full_140.parquet")
    print(f"[V5.1-DEV] Fitting domain-invariant selectors on I-SPY2 val (N=140, z_clip={z_clip})...", flush=True)

    sel_f3 = RecoverGuardSelector(feature_variant="F3_domain_invariant", alpha_grid=alpha_grid, lambda_cost=0.0, z_clip=z_clip)
    rep_f3 = sel_f3.fit_grouped_cv(df_dev, n_splits=5)

    sel_f1 = RecoverGuardSelector(feature_variant="F1_domain_invariant", alpha_grid=alpha_grid, lambda_cost=0.0, z_clip=z_clip)
    rep_f1 = sel_f1.fit_grouped_cv(df_dev, n_splits=5)

    b7 = GenericUncertaintyGateB7(alpha_grid=alpha_grid)
    rep_b7 = b7.fit_dev(df_dev)

    b13_pred = StandardRegGenericHarmPredictorB13(alpha_grid=alpha_grid, feature_variant="F2_domain_invariant", z_clip=z_clip)
    rep_b13 = b13_pred.fit_dev(df_dev_b3)

    # 2. Extract / reuse cached full features on I-SPY2 calibration (N=92 x 7 = 644 scan-conds)
    cal_feat_pq = CAL51 / "cal_features_92.parquet"
    cal_b3_pq = CAL51 / "cal_b3_features_92.parquet"

    if cal_feat_pq.exists() and cal_b3_pq.exists():
        print("[V5.1-CAL] Reusing cached I-SPY2 calibration (N=92) full feature tables...", flush=True)
        df_cal_feat = pd.read_parquet(cal_feat_pq)
        df_cal_b3 = pd.read_parquet(cal_b3_pq)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = V5CandidatePipeline(ROOT, device=device)
        es = EarlyExamStore(ROOT / "data" / "v4_early_only")
        df_cal_lf = pd.read_parquet(ROOT / "data" / "v5_early_inputs" / "ispy2_calibration_label_free.parquet").sort_values("patient_key").reset_index(drop=True)
        conds = [{"id": "clean", "family": "clean"}] + list(proto["perturbation_schedule"]["primary_locked_stress_6"])

        print(f"[V5.1-CAL] Computing frozen candidates & native Dice on I-SPY2 calibration (N={len(df_cal_lf)} x {len(conds)} = {len(df_cal_lf)*len(conds)})...", flush=True)
        feat_rows = []
        b3_rows = []
        t_c = time.perf_counter()
        for idx_p, row in df_cal_lf.iterrows():
            pid = str(row["patient_key"])
            ex = es.load_early_exam("ispy2", pid)
            ref_nat, sp_nat = load_native_ref_ispy2(ROOT, pid)
            nat_dhw = ref_nat.shape
            for cspec in conds:
                cid = str(cspec["id"])
                if cid == "clean":
                    pre_p, ear_p = ex.pre, ex.early
                else:
                    pt = apply_perturbation_v5(ex.pre, ex.early, ex.spacing_dhw_mm, cspec, pid, rep=0, device=device)
                    pre_p, ear_p = pt["pre_pert"], pt["early_pert"]
                out = pipe.run_single_scan_condition(
                    pre_p, ear_p, ex.spacing_dhw_mm,
                    early_delay_s=float(row["early_delay_s"]),
                    timing_known=bool(row["timing_known"]),
                    include_baselines=True,
                    include_tta36=False,
                    include_b1_b2=False,
                )
                d_map = {}
                for k in list(CANDIDATE_ACTIONS) + ["B3_ngf_unweighted"]:
                    m_nat = inverse_resample_mask_nearest_v5(out["masks_canon"][k], nat_dhw)
                    d_map[k] = float(evaluate_single_scan_native_fast_exact(m_nat, ref_nat, sp_nat)["dice"])
                d0 = d_map["0_identity"]
                for act in CANDIDATE_ACTIONS:
                    fr = dict(out["action_features"][act])
                    fr["patient_key"] = pid
                    fr["cond_id"] = cid
                    fr["action"] = act
                    fr["dice_0"] = d0
                    fr["dice_action"] = d_map[act]
                    fr["delta_dice"] = d_map[act] - d0
                    feat_rows.append(fr)
                fb3 = dict(out["b3_features"])
                fb3["patient_key"] = pid
                fb3["cond_id"] = cid
                fb3["dice_0"] = d0
                fb3["dice_action"] = d_map["B3_ngf_unweighted"]
                fb3["delta_dice"] = d_map["B3_ngf_unweighted"] - d0
                b3_rows.append(fb3)
            if (idx_p + 1) % 10 == 0 or (idx_p + 1) == len(df_cal_lf):
                el = time.perf_counter() - t_c
                eta_m = (el / (idx_p + 1)) * (len(df_cal_lf) - (idx_p + 1)) / 60.0
                print(f"  [V5.1-CAL] {idx_p+1}/{len(df_cal_lf)} patients ({el/60:.1f}m elapsed, ~{eta_m:.1f}m left)", flush=True)

        df_cal_feat = pd.DataFrame(feat_rows)
        df_cal_b3 = pd.DataFrame(b3_rows)
        df_cal_feat.to_parquet(cal_feat_pq, index=False)
        df_cal_b3.to_parquet(cal_b3_pq, index=False)

    # 3. Evaluate fixed frozen V5.1 selector on I-SPY2 calibration (N=92) and fit exact conformal guards!
    pks, cids, sel_acts, h_true, h_pred = [], [], [], [], []
    for (pid, cid), grp in df_cal_feat.groupby(["patient_key", "cond_id"], sort=True):
        fmap = {str(r["action"]): r.to_dict() for _, r in grp.iterrows()}
        dmap = {str(r["action"]): float(r["dice_action"]) for _, r in grp.iterrows()}
        d0 = dmap["0_identity"]
        pg = sel_f3.predict_action_gains(fmap)
        a_star, g_star = sel_f3.select_action(pg)
        pks.append(str(pid))
        cids.append(str(cid))
        sel_acts.append(str(a_star))
        h_true.append(0.0 if a_star == "0_identity" else float(d0 - dmap[a_star]))
        h_pred.append(0.0 if a_star == "0_identity" else float(-g_star))

    g_mondrian_sd = MondrianSplitConformalHarmGuard.fit_stratified(
        pks, cids, sel_acts, h_true, h_pred, alpha=conf_alpha, eta=conf_eta, mode="single_draw", seed=42
    )
    g_mondrian_max = MondrianSplitConformalHarmGuard.fit_stratified(
        pks, cids, sel_acts, h_true, h_pred, alpha=conf_alpha, eta=conf_eta, mode="patient_max", seed=42
    )
    g_unstrat_mix = SplitConformalHarmGuard.fit_mixture_single_draw(
        pks, cids, h_true, h_pred, alpha=conf_alpha, eta=conf_eta, seed=42
    )
    g_unstrat_max = SplitConformalHarmGuard.fit_patient_grouped_max(
        pks, h_true, h_pred, alpha=conf_alpha, eta=conf_eta
    )

    # Matched B13 calibration on EXACT same 92 patients!
    b13_pks, b13_cids, b13_ht, b13_hp = [], [], [], []
    for _, r in df_cal_b3.sort_values(["patient_key", "cond_id"]).iterrows():
        gb3 = b13_pred.predict_gain_b3(r.to_dict())
        use_b3 = bool(np.isfinite(gb3) and gb3 > 0.0)
        b13_pks.append(str(r["patient_key"]))
        b13_cids.append(str(r["cond_id"]))
        b13_ht.append(float(-r["delta_dice"]) if use_b3 else 0.0)
        b13_hp.append(float(-gb3) if use_b3 else 0.0)
    g_b13_mix = SplitConformalHarmGuard.fit_mixture_single_draw(
        b13_pks, b13_cids, b13_ht, b13_hp, alpha=conf_alpha, eta=conf_eta, seed=42
    )
    g_b13_max = SplitConformalHarmGuard.fit_patient_grouped_max(
        b13_pks, b13_ht, b13_hp, alpha=conf_alpha, eta=conf_eta
    )

    # Compute B12 dev-matched random execution rate on val stress
    val_exec_stress = []
    for (pid, cid), grp in df_dev[df_dev["cond_id"] != "clean"].groupby(["patient_key", "cond_id"]):
        fmap = {str(r["action"]): r.to_dict() for _, r in grp.iterrows()}
        pg = sel_f3.predict_action_gains(fmap)
        a_s, g_s = sel_f3.select_action(pg)
        _, ex_b, _ = g_mondrian_sd.decide(a_s, g_s, cand_valid=(a_s != "0_identity"))
        val_exec_stress.append(1.0 if ex_b else 0.0)
    b12_rate = float(np.mean(val_exec_stress))

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    proto_sha = sha256_file(ROOT / "configs" / "protocol_v5_1.yaml")

    policy_bundle = {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_sha,
        "locked_B_star": "B7_generic_unc_gate",
        "B12_dev_matched_exec_rate_stress": round(b12_rate, 6),
        "selectors": {
            "B9_B10_F3_domain_invariant": sel_f3.to_serializable_dict(),
            "B8_F1_domain_invariant": sel_f1.to_serializable_dict(),
            "B7_generic_unc_gate": b7.to_serializable_dict(),
            "B13_F2_domain_invariant": b13_pred.to_serializable_dict(),
        },
        "guards": {
            "primary_mondrian_single_draw": g_mondrian_sd.to_dict(),
            "sensitivity_mondrian_patient_max": g_mondrian_max.to_dict(),
            "sensitivity_unstratified_mixture": g_unstrat_mix.to_dict(),
            "sensitivity_unstratified_patient_max": g_unstrat_max.to_dict(),
            "matched_B13_single_draw": g_b13_mix.to_dict(),
            "matched_B13_patient_max": g_b13_max.to_dict(),
        },
        "scope_qualification": (
            "Marginal finite-sample guarantee over exchangeable patients on the locked calibration schedule ONLY "
            "(NOT conditional on executed corrections; NOT external site/protocol shift guaranteed; "
            "retrospective replay qualified on I-SPY2 calibration N=92)."
        ),
    }
    pol_path = POL51 / "frozen_v5_1_policy.json"
    pol_path.write_text(json.dumps(policy_bundle, indent=2), encoding="utf-8")

    report = {
        "schema_version": "v5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_sha,
        "policy_sha256": sha256_file(pol_path),
        "dev_fit_summary": {
            "n_dev_patients": 140,
            "F3_domain_invariant_n_features": len(F3_DOMAIN_INVARIANT_COLS),
            "F1_domain_invariant_n_features": len(F1_DOMAIN_INVARIANT_COLS),
            "F2_domain_invariant_n_features": len(F2_DOMAIN_INVARIANT_COLS),
            "z_clip": z_clip,
            "F3_cv": rep_f3["cv_report"],
            "B7_dev": rep_b7,
            "B13_dev": rep_b13,
            "B12_dev_matched_exec_rate_stress": round(b12_rate, 4),
        },
        "calibration_summary_n92": policy_bundle["guards"],
        "scope_qualification": policy_bundle["scope_qualification"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "status": "PASS_V5_1_CALIBRATED_READY_FOR_CLEAN_FREEZE",
    }
    (AUD51 / "v5_1_dev_and_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[V5.1-CAL] COMPLETE! Mondrian Single-Draw: q_geo={g_mondrian_sd.q_geometric:.4f}, q_int={g_mondrian_sd.q_intensity:.4f} | "
        f"Mondrian Max: q_geo={g_mondrian_max.q_geometric:.4f}, q_int={g_mondrian_max.q_intensity:.4f} | "
        f"Unstrat Mix: q={g_unstrat_mix.q_quantile:.4f} | B13 Mix: q={g_b13_mix.q_quantile:.4f} | "
        f"dev_exec_rate={b12_rate:.1%}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-prep", action="store_true")
    args = ap.parse_args()
    _keep_windows_awake(True)
    proto = yaml.safe_load((ROOT / "configs" / "protocol_v5_1.yaml").read_text(encoding="utf-8"))
    if not args.skip_prep:
        prepare_mamamia_label_free_inputs(workers=args.workers)
    fit_dev_and_calibrate_v5_1(proto)


if __name__ == "__main__":
    main()
