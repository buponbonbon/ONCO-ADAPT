"""V5 Gate G2: Digital Phantom Validation, 24-Scan Pilot Headroom Check, & Full Dev (val N=140) Benchmark.

Implements ONCO-ADAPT V5 Sections 6.1, 6.2, 6.3, and Gate G2:
  - Runs 3D Digital Nuisance Phantom (`nuisance_phantom_validation.json`) verifying exact mm translation,
    inverse warp, non-periodic border padding, rotation center, contrast retention (>90%), and T22 counterexample.
  - Exposes reusable `V5CandidatePipeline` (zero backbone retraining: reuses frozen V4.1 S4 & S2 3-seed ensembles,
    batched GPU inference, exact candidate actions A={0, R, G, RG}, plus matched baselines B1 S2, B2 NMI, B3 NGF,
    B4 G, B5 R/RG, B6 matched TTA 9-pass & 36-pass).
  - Benchmarks I-SPY2 development `val` split (pilot N=24 first, then full N=140) across clean + 6 locked primary
    stress conditions, evaluating EVERY mask on exact native NIfTI reference grids (`evaluate_single_scan_native_fast_exact`)!
  - Caches per-(patient, condition) candidate features & metrics cleanly to `artifacts/v5_dev_cache/` keyed by
    config fingerprint so G3 selector fitting runs in seconds without recomputing GPU inference!
  - Outputs:
      * `reports/scientific_audit_v5/nuisance_phantom_validation.json`
      * `reports/scientific_audit_v5/perturbation_manifest.json`
      * `reports/scientific_audit_v5/dev_candidate_benchmark.json`
      * `reports/scientific_audit_v5/dev_action_headroom.json`
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml

from onco_adapt.data.phase_safe_io_v4 import EarlyExam, EarlyExamStore
from onco_adapt.evaluation.paired_action_metrics_v5 import (
    evaluate_single_scan_native_fast_exact,
    inverse_resample_mask_nearest_v5,
    paired_patient_bootstrap_diff,
)
from onco_adapt.imaging.phase_correction_v5 import (
    CANDIDATE_ACTIONS,
    apply_candidate_action,
    apply_perturbation_v5,
    compute_transform_tre_mm,
    predict_batched_frozen_ensemble,
    predict_matched_tta_s4,
    register_early_to_pre_rigid,
    run_digital_phantom_validation,
)
from onco_adapt.models.early_segmentation_v4 import Lightweight3DUNetV4
from onco_adapt.models.invariant_representation_v4 import (
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
)
from onco_adapt.models.racer_v5 import (
    extract_action_pair_features,
    extract_raw_image_qc_features,
)


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
CACHE5 = ROOT / "artifacts" / "v5_dev_cache"


def _keep_windows_awake(enable: bool = True) -> None:
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_native_ref_ispy2(root: Path, pid: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    p = root / "data" / "raw" / "ispy2_t0_t1" / "patients" / pid / "T0" / "tumor_mask.nii.gz"
    img = nib.load(str(p))
    arr_xyz = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
    arr_dhw = np.transpose(arr_xyz, (2, 1, 0))
    zx, zy, zz = [float(z) for z in img.header.get_zooms()[:3]]
    return arr_dhw, (zz, zy, zx)


class V5CandidatePipeline:
    """Reusable frozen-backbone V5 inference engine (ZERO reference/late/outcome inputs!)."""

    def __init__(self, root: Path, device: Optional[torch.device] = None):
        self.root = Path(root)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        sel = json.loads((self.root / "reports" / "scientific_audit_v4" / "dev_segmentation_selection.json").read_text(encoding="utf-8"))
        self.th_s4 = float(sel["thresholds_val"]["S3_S4"]["best_threshold_val"])
        self.th_s2 = float(sel["thresholds_val"]["S2"]["best_threshold_val"])

        early_dir = self.root / "artifacts" / "v4_seg_early_only"
        self.s4_models = self._load_ensemble(early_dir, "S3_3d_gaininv_seed{sd}.pt")
        self.s2_models = self._load_ensemble(early_dir, "S2_3d_zscore_seed{sd}.pt")

    def _load_ensemble(self, ckpt_dir: Path, pattern: str) -> List[Lightweight3DUNetV4]:
        nets = []
        for sd in (17, 29, 43):
            ck = torch.load(ckpt_dir / pattern.format(sd=sd), map_location=self.device, weights_only=True)
            net = Lightweight3DUNetV4(ck["in_channels"], ck["base_ch"], dropout_p=0.10).to(self.device)
            net.load_state_dict(ck["state_dict"])
            net.eval()
            nets.append(net)
        return nets

    def run_single_scan_condition(
        self,
        pre: np.ndarray,
        early: np.ndarray,
        spacing_dhw_mm: Tuple[float, float, float],
        early_delay_s: float = -1.0,
        timing_known: bool = False,
        include_baselines: bool = True,
        include_tta36: bool = True,
        include_b1_b2: bool = True,
    ) -> Dict[str, object]:
        """Execute strictly label-free candidate generation & frozen backbone inference on one (pre, early) pair.

        Returns candidate masks, baseline masks, strictly label-free F1/F2/F3 feature dicts per candidate
        (and for B3_ngf_unweighted used by B13), registration params, and exact wall-clock timings.
        """
        t_all = time.perf_counter()
        raw_qc = extract_raw_image_qc_features(pre, early, spacing_dhw_mm, early_delay_s=early_delay_s, timing_known=timing_known)

        # 1. Generate the 4 bounded RECOVER-Guard candidates A = {0, R, G, RG}
        t_cand = time.perf_counter()
        a0_meta = apply_candidate_action(pre, early, spacing_dhw_mm, "0_identity", device=self.device)
        ar_meta = apply_candidate_action(pre, early, spacing_dhw_mm, "R_weighted_ngf", device=self.device)
        ag_meta = apply_candidate_action(pre, early, spacing_dhw_mm, "G_robust_gain", device=self.device)
        arg_meta = apply_candidate_action(
            pre, early, spacing_dhw_mm, "RG_seq", device=self.device, cached_r_res=ar_meta.get("_r_res")
        )
        cand_metas = {
            "0_identity": a0_meta,
            "R_weighted_ngf": ar_meta,
            "G_robust_gain": ag_meta,
            "RG_seq": arg_meta,
        }
        t_cand_ms = (time.perf_counter() - t_cand) * 1000.0

        # 2. Generate conventional registration comparators B2 (NMI) & B3 (unweighted NGF)
        # Share the identical coarse-grid initializer across R/B2/B3 for fair basin capture AND 3x speedup!
        b2_reg = None
        b3_reg = None
        if include_baselines:
            r_obj = ar_meta.get("_r_res")
            shared_init = r_obj.coarse_init_4 if (r_obj is not None) else None
            if include_b1_b2:
                b2_reg = register_early_to_pre_rigid(pre, early, spacing_dhw_mm, method="B2_nmi", device=self.device, precomputed_coarse_init=shared_init)
            b3_reg = register_early_to_pre_rigid(pre, early, spacing_dhw_mm, method="B3_ngf_unweighted", device=self.device, precomputed_coarse_init=shared_init)

        # 3. Build 4-channel gain-invariant tensors (deduplicating bit-identical identity fallbacks!) & ONE batched K=9 S4 sweep!
        t_inf = time.perf_counter()
        batch_keys: List[str] = ["0_identity", "R_weighted_ngf", "G_robust_gain", "RG_seq"]
        batch_early: List[np.ndarray] = [cand_metas[k]["early_corr"] for k in batch_keys]
        if include_baselines:
            if include_b1_b2 and b2_reg is not None:
                batch_keys.append("B2_nmi")
                batch_early.append(b2_reg.early_corrected)
            batch_keys.append("B3_ngf_unweighted")
            batch_early.append(b3_reg.early_corrected)

        uniq_x4: List[np.ndarray] = []
        uniq_sigs: List[bytes] = []
        key_to_uniq: Dict[str, int] = {}
        x4_0: Optional[np.ndarray] = None
        for k, ec in zip(batch_keys, batch_early):
            sig = hashlib.blake2b(ec.tobytes(), digest_size=16).digest()
            if sig in uniq_sigs:
                key_to_uniq[k] = uniq_sigs.index(sig)
            else:
                x4_k = build_gain_invariant_early_channels(pre, ec, eta=0.05)[0]
                if k == "0_identity":
                    x4_0 = x4_k
                key_to_uniq[k] = len(uniq_x4)
                uniq_x4.append(x4_k)
                uniq_sigs.append(sig)
        if x4_0 is None:
            x4_0 = uniq_x4[0]

        s4_uniq_outs = predict_batched_frozen_ensemble(
            self.s4_models, uniq_x4, spacing_dhw_mm, self.device, mc_per_model=3, threshold=self.th_s4, base_seed=2026
        )
        out_by_key = {k: s4_uniq_outs[key_to_uniq[k]] for k in batch_keys}
        t_s4_ms = (time.perf_counter() - t_inf) * 1000.0

        # 4. Run B1 (S2 Z-score ensemble) and B6 (matched TTA: extract TTA9 for FREE inside TTA36!)
        b1_out = None
        b6_9_out = None
        b6_36_out = None
        if include_baselines:
            if include_b1_b2:
                x2_s2, _ = build_standard_zscore_early_channels(pre, early)
                b1_out = predict_batched_frozen_ensemble(
                    self.s2_models, [x2_s2], spacing_dhw_mm, self.device, mc_per_model=3, threshold=self.th_s2, base_seed=2026
                )[0]
            if include_tta36:
                b6_36_out = predict_matched_tta_s4(
                    self.s4_models, x4_0, spacing_dhw_mm, self.device, threshold=self.th_s4, n_aug_per_model=12
                )
                b6_9_out = b6_36_out["tta9_free"]
            else:
                b6_9_out = predict_matched_tta_s4(
                    self.s4_models, x4_0, spacing_dhw_mm, self.device, threshold=self.th_s4, n_aug_per_model=3
                )

        # 5. Extract strictly label-free F1/F2/F3 feature dicts for all 4 candidate actions + B3 (for B13)
        b0_res = out_by_key["0_identity"]
        action_features: Dict[str, Dict[str, float]] = {}
        for act in CANDIDATE_ACTIONS:
            action_features[act] = extract_action_pair_features(
                raw_qc, cand_metas[act], b0_res, out_by_key[act], pre, cand_metas[act]["early_corr"]
            )

        b3_features = None
        if include_baselines and b3_reg is not None:
            p3 = b3_reg.params_6
            b3_meta = {
                "valid": b3_reg.valid,
                "reg_trans_norm_mm": float(np.linalg.norm(p3[:3])),
                "reg_rot_norm_deg": float(np.linalg.norm(p3[3:6])),
                "reg_ngf_gain": float(b3_reg.ngf_gain),
                "reg_valid_overlap": float(b3_reg.valid_overlap_frac),
                "reg_inv_consist_mm": float(b3_reg.inv_consist_mm),
                "gain_log_scale": 0.0,
                "gain_support_frac": 1.0,
                "gain_mad": 0.0,
            }
            b3_features = extract_action_pair_features(raw_qc, b3_meta, b0_res, out_by_key["B3_ngf_unweighted"], pre, b3_reg.early_corrected)

        masks_canon: Dict[str, np.ndarray] = {k: out_by_key[k]["consensus_mask"] for k in batch_keys}
        if include_baselines:
            if b1_out is not None:
                masks_canon["B1_s2_zscore"] = b1_out["consensus_mask"]
            masks_canon["B6_tta9"] = b6_9_out["consensus_mask"]
            if b6_36_out is not None:
                masks_canon["B6_tta36"] = b6_36_out["consensus_mask"]

        reg_params = {
            "R_weighted_ngf": list(ar_meta["reg_params_6"]),
            "B2_nmi": list(b2_reg.params_6) if b2_reg is not None else [0.0] * 6,
            "B3_ngf_unweighted": list(b3_reg.params_6) if b3_reg is not None else [0.0] * 6,
        }

        return {
            "masks_canon": masks_canon,
            "action_features": action_features,
            "b3_features": b3_features,
            "cand_valid": {k: bool(cand_metas[k]["valid"]) for k in CANDIDATE_ACTIONS},
            "cand_reasons": {k: str(cand_metas[k]["reason"]) for k in CANDIDATE_ACTIONS},
            "b3_valid": bool(b3_reg.valid) if b3_reg is not None else False,
            "reg_params": reg_params,
            "gain_scales": {
                "G_robust_gain": float(ag_meta["gain_scale_applied"]),
                "RG_seq": float(arg_meta["gain_scale_applied"]),
            },
            "timings_ms": {
                "cand_prep_ms": round(t_cand_ms, 2),
                "s4_batched_ms": round(t_s4_ms, 2),
                "total_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
                "r_reg_ms": float(ar_meta["elapsed_ms"]),
                "g_corr_ms": float(ag_meta["elapsed_ms"]),
                "b2_nmi_ms": float(b2_reg.elapsed_ms) if b2_reg is not None else 0.0,
                "b3_ngf_ms": float(b3_reg.elapsed_ms) if b3_reg is not None else 0.0,
            },
        }


def run_dev_benchmark(pilot_n: Optional[int] = None) -> None:
    _keep_windows_awake(True)
    t_start = time.perf_counter()
    AUD5.mkdir(parents=True, exist_ok=True)
    CACHE5.mkdir(parents=True, exist_ok=True)

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    proto_path = ROOT / "configs" / "protocol_v5.yaml"
    proto_hash = sha256_file(proto_path)
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Digital Nuisance Phantom Validation (T13-T16, T21-T22)
    print("[G2-V5] Running 3D Digital Nuisance Phantom validation...", flush=True)
    ph_res = run_digital_phantom_validation(device=device)
    ph_out = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "status": "PASS" if ph_res["all_phantom_checks_pass"] else "FAIL",
        **ph_res,
    }
    (AUD5 / "nuisance_phantom_validation.json").write_text(json.dumps(ph_out, indent=2), encoding="utf-8")
    print(
        f"[G2-V5] Phantom status={ph_out['status']} | shift_err={ph_res['translation_sign_err_mm']}mm "
        f"| R_weighted TRE={ph_res['registration_recovery_motion_t6_r35']['R_weighted_ngf']['tre_mean_mm']}mm "
        f"(enh_ret={ph_res['registration_recovery_motion_t6_r35']['R_weighted_ngf']['lesion_enhancement_retention']}) "
        f"| B3 TRE={ph_res['registration_recovery_motion_t6_r35']['B3_ngf_unweighted']['tre_mean_mm']}mm "
        f"| B2 TRE={ph_res['registration_recovery_motion_t6_r35']['B2_nmi']['tre_mean_mm']}mm "
        f"| Gain err={ph_res['gain_recovery_120']['scale_abs_err']} "
        f"| T22 nonidentifiable={ph_res['identifiability_counterexample_T22']['identical_observations_nonidentifiable']}",
        flush=True,
    )

    # 2. Load label-free dev table (I-SPY2 val N=140)
    df_val = pd.read_parquet(ROOT / "data" / "v5_early_inputs" / "ispy2_val_label_free.parquet")
    df_val = df_val.sort_values("patient_key").reset_index(drop=True)
    if pilot_n is not None and pilot_n < len(df_val):
        step = max(1, len(df_val) // int(pilot_n))
        df_run = df_val.iloc[::step].head(int(pilot_n)).reset_index(drop=True)
        run_tag = f"pilot_{len(df_run)}"
    else:
        df_run = df_val
        run_tag = f"full_{len(df_run)}"

    conds = [{"id": "clean", "family": "clean"}] + list(proto["perturbation_schedule"]["primary_locked_stress_6"])
    pipe = V5CandidatePipeline(ROOT, device=device)
    es = EarlyExamStore(ROOT / "data" / "v4_early_only")

    print(f"[G2-V5] Running dev benchmark ({run_tag}: {len(df_run)} val scans x {len(conds)} conditions = {len(df_run)*len(conds)} scan-conds) on {device}...", flush=True)

    rows_features: List[Dict[str, object]] = []
    rows_b3: List[Dict[str, object]] = []
    rows_summary: List[Dict[str, object]] = []
    pert_manifest_entries: List[Dict[str, object]] = []

    t_loop = time.perf_counter()
    for idx_p, row in df_run.iterrows():
        pid = str(row["patient_key"])
        ex: EarlyExam = es.load_early_exam("ispy2", pid)
        ref_nat, sp_nat = load_native_ref_ispy2(ROOT, pid)
        nat_dhw = ref_nat.shape

        for cspec in conds:
            cid = str(cspec["id"])
            if cid == "clean":
                pre_p, early_p = ex.pre, ex.early
                gt_tel = {"true_rigid_params_6": [0.0] * 6, "true_rel_gain": 1.0, "true_common_gain": 1.0, "true_bias_amp": 0.0, "true_noise_rel": 0.0}
                p_seed = 0
                ov_p = 1.0
            else:
                pert = apply_perturbation_v5(ex.pre, ex.early, ex.spacing_dhw_mm, cspec, pid, rep=0, device=device)
                pre_p, early_p = pert["pre_pert"], pert["early_pert"]
                gt_tel = pert["gt_telemetry_eval_only"]
                p_seed = pert["seed"]
                ov_p = pert["valid_overlap_frac"]

            out = pipe.run_single_scan_condition(
                pre_p, early_p, ex.spacing_dhw_mm,
                early_delay_s=float(row["early_delay_s"]),
                timing_known=bool(row["timing_known"]),
                include_baselines=True,
                include_tta36=True,
            )

            # Evaluate EVERY baseline & candidate on exact untouched NATIVE NIfTI reference grid!
            dice_map: Dict[str, float] = {}
            vol_err_map: Dict[str, float] = {}
            empty_map: Dict[str, bool] = {}
            for mkey, cmask in out["masks_canon"].items():
                pred_nat = inverse_resample_mask_nearest_v5(cmask, nat_dhw)
                ev = evaluate_single_scan_native_fast_exact(pred_nat, ref_nat, sp_nat, compute_surface=False, compute_cc=False)
                dice_map[mkey] = float(ev["dice"])
                vol_err_map[mkey] = float(ev["vol_abs_err_cc"])
                empty_map[mkey] = bool(ev["empty_pred"])

            d0 = dice_map["0_identity"]
            oracle_d = max(dice_map[a] for a in CANDIDATE_ACTIONS)
            oracle_act = max(CANDIDATE_ACTIONS, key=lambda a: dice_map[a])

            # Compute synthetic transform TRE if motion applied (eval-only diagnostic!)
            tre_r, tre_b3, tre_b2 = None, None, None
            tp = gt_tel["true_rigid_params_6"]
            if any(abs(v) > 1e-6 for v in tp):
                tre_r = compute_transform_tre_mm(tp, out["reg_params"]["R_weighted_ngf"], ex.spacing_dhw_mm, ex.pre.shape)["tre_mean_mm"]
                tre_b3 = compute_transform_tre_mm(tp, out["reg_params"]["B3_ngf_unweighted"], ex.spacing_dhw_mm, ex.pre.shape)["tre_mean_mm"]
                tre_b2 = compute_transform_tre_mm(tp, out["reg_params"]["B2_nmi"], ex.spacing_dhw_mm, ex.pre.shape)["tre_mean_mm"]

            rows_summary.append({
                "patient_key": pid,
                "cond_id": cid,
                "family": str(cspec["family"]),
                "B0_identity": d0,
                "B1_s2_zscore": dice_map["B1_s2_zscore"],
                "B2_nmi": dice_map["B2_nmi"],
                "B3_ngf_unweighted": dice_map["B3_ngf_unweighted"],
                "B4_gain_only": dice_map["G_robust_gain"],
                "B5_R_weighted": dice_map["R_weighted_ngf"],
                "B5_RG_seq": dice_map["RG_seq"],
                "B6_tta9": dice_map["B6_tta9"],
                "B6_tta36": dice_map["B6_tta36"],
                "B11_oracle": oracle_d,
                "oracle_action": oracle_act,
                "oracle_headroom": oracle_d - d0,
                "tre_R_mm": tre_r,
                "tre_B3_mm": tre_b3,
                "tre_B2_mm": tre_b2,
                "r_valid": out["cand_valid"]["R_weighted_ngf"],
                "g_valid": out["cand_valid"]["G_robust_gain"],
                "rg_valid": out["cand_valid"]["RG_seq"],
                "b3_valid": out["b3_valid"],
                "total_ms": out["timings_ms"]["total_ms"],
                "cand_prep_ms": out["timings_ms"]["cand_prep_ms"],
                "s4_batched_ms": out["timings_ms"]["s4_batched_ms"],
            })

            # Store strictly label-free feature rows + dev-only paired targets for G3 fitting
            for act in CANDIDATE_ACTIONS:
                frow = {
                    "patient_key": pid,
                    "cond_id": cid,
                    "action": act,
                    "dice_0": d0,
                    "dice_action": dice_map[act],
                    "delta_dice": dice_map[act] - d0,
                    **out["action_features"][act],
                }
                rows_features.append(frow)

            rows_b3.append({
                "patient_key": pid,
                "cond_id": cid,
                "action": "B3_ngf_unweighted",
                "dice_0": d0,
                "dice_action": dice_map["B3_ngf_unweighted"],
                "delta_dice": dice_map["B3_ngf_unweighted"] - d0,
                **out["b3_features"],
            })

            if idx_p < 5:
                pert_manifest_entries.append({
                    "patient_key": pid,
                    "cond_id": cid,
                    "seed": int(p_seed),
                    "valid_overlap_frac": ov_p,
                    **gt_tel,
                })

        if (idx_p + 1) % 4 == 0 or (idx_p + 1) == len(df_run):
            el = time.perf_counter() - t_loop
            rate = (idx_p + 1) / max(el, 1e-6)
            eta_s = (len(df_run) - idx_p - 1) / max(rate, 1e-6)
            df_tmp = pd.DataFrame(rows_summary)
            st = df_tmp[df_tmp["cond_id"] != "clean"]
            cl = df_tmp[df_tmp["cond_id"] == "clean"]
            print(
                f"  [G2-V5 {run_tag}] {idx_p+1}/{len(df_run)} ({el:.1f}s, ETA {eta_s:.0f}s) | "
                f"Clean: B0={cl['B0_identity'].mean():.4f} R={cl['B5_R_weighted'].mean():.4f} RG={cl['B5_RG_seq'].mean():.4f} | "
                f"Stress: B0={st['B0_identity'].mean():.4f} B2={st['B2_nmi'].mean():.4f} B3={st['B3_ngf_unweighted'].mean():.4f} "
                f"R={st['B5_R_weighted'].mean():.4f} RG={st['B5_RG_seq'].mean():.4f} TTA9={st['B6_tta9'].mean():.4f} "
                f"Oracle={st['B11_oracle'].mean():.4f} (headroom={st['oracle_headroom'].mean():+.4f})",
                flush=True,
            )

    df_sum = pd.DataFrame(rows_summary)
    df_feat = pd.DataFrame(rows_features)
    df_b3 = pd.DataFrame(rows_b3)

    # Save dev cache keyed by tag
    df_sum.to_parquet(CACHE5 / f"dev_summary_{run_tag}.parquet", index=False)
    df_feat.to_parquet(CACHE5 / f"dev_features_{run_tag}.parquet", index=False)
    df_b3.to_parquet(CACHE5 / f"dev_b3_features_{run_tag}.parquet", index=False)

    # Aggregate patient-averaged stress & per-condition breakdown
    methods_cols = ["B0_identity", "B1_s2_zscore", "B2_nmi", "B3_ngf_unweighted", "B4_gain_only", "B5_R_weighted", "B5_RG_seq", "B6_tta9", "B6_tta36", "B11_oracle"]
    by_cond = {}
    for cid, grp in df_sum.groupby("cond_id"):
        by_cond[str(cid)] = {
            "n_patients": int(len(grp)),
            **{m: round(float(grp[m].mean()), 5) for m in methods_cols},
            "oracle_headroom_mean": round(float(grp["oracle_headroom"].mean()), 5),
            "oracle_gain_gt002_frac": round(float((grp["oracle_headroom"] > 0.02).mean()), 5),
            "tre_R_mean_mm": round(float(grp["tre_R_mm"].dropna().mean()), 4) if grp["tre_R_mm"].notna().any() else None,
            "tre_B3_mean_mm": round(float(grp["tre_B3_mm"].dropna().mean()), 4) if grp["tre_B3_mm"].notna().any() else None,
            "tre_B2_mean_mm": round(float(grp["tre_B2_mm"].dropna().mean()), 4) if grp["tre_B2_mm"].notna().any() else None,
        }

    stress_df = df_sum[df_sum["cond_id"] != "clean"]
    clean_df = df_sum[df_sum["cond_id"] == "clean"]
    pat_stress = stress_df.groupby("patient_key")[methods_cols + ["oracle_headroom"]].mean()
    pat_clean = clean_df.set_index("patient_key")[methods_cols]

    stress_means = {m: round(float(pat_stress[m].mean()), 5) for m in methods_cols}
    clean_means = {m: round(float(pat_clean[m].mean()), 5) for m in methods_cols}
    clean_harm_gt002 = {
        m: round(float(((pat_clean[m] - pat_clean["B0_identity"]) < -0.02).mean()), 5)
        for m in methods_cols if m != "B0_identity"
    }

    headroom_mean = float(pat_stress["oracle_headroom"].mean())
    headroom_gt002 = float((stress_df["oracle_headroom"] > 0.02).mean())
    headroom_pass = bool(headroom_mean >= 0.04 and headroom_gt002 >= 0.20)

    bench_out = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "run_tag": run_tag,
        "n_dev_patients": int(len(df_run)),
        "n_conditions_per_patient": int(len(conds)),
        "status": "PASS" if headroom_pass else "LOW_HEADROOM_STOP",
        "clean_patient_mean_dice": clean_means,
        "clean_harm_gt002_rate_vs_B0": clean_harm_gt002,
        "stress_patient_mean_dice": stress_means,
        "by_condition": by_cond,
        "timing_profile_ms": {
            "median_total_ms": round(float(df_sum["total_ms"].median()), 2),
            "p95_total_ms": round(float(df_sum["total_ms"].quantile(0.95)), 2),
            "median_cand_prep_ms": round(float(df_sum["cand_prep_ms"].median()), 2),
            "median_s4_batched_ms": round(float(df_sum["s4_batched_ms"].median()), 2),
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    headroom_out = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "protocol_sha256": proto_hash,
        "run_tag": run_tag,
        "n_dev_patients": int(len(df_run)),
        "oracle_stress_headroom_mean_dice": round(headroom_mean, 5),
        "oracle_stress_gain_gt002_frac": round(headroom_gt002, 5),
        "oracle_action_distribution_stress": {
            str(k): int(v) for k, v in stress_df["oracle_action"].value_counts().items()
        },
        "always_apply_R_clean_harm_gt002": clean_harm_gt002["B5_R_weighted"],
        "always_apply_RG_clean_harm_gt002": clean_harm_gt002["B5_RG_seq"],
        "headroom_gate_passed": headroom_pass,
        "status": "PASS_PROCEED_TO_G3" if headroom_pass else "NEGATIVE_STOP_NO_HEADROOM",
    }

    (AUD5 / "perturbation_manifest.json").write_text(
        json.dumps({
            "schema_version": "v5.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": git_sha,
            "protocol_sha256": proto_hash,
            "primary_locked_stress_6": proto["perturbation_schedule"]["primary_locked_stress_6"],
            "held_out_ood_stress_5": proto["perturbation_schedule"]["held_out_ood_stress_5"],
            "common_gain_negative_controls": proto["perturbation_schedule"]["common_gain_negative_controls"],
            "sample_patient_perturbation_seeds": pert_manifest_entries,
        }, indent=2),
        encoding="utf-8",
    )
    (AUD5 / "dev_candidate_benchmark.json").write_text(json.dumps(bench_out, indent=2), encoding="utf-8")
    (AUD5 / "dev_action_headroom.json").write_text(json.dumps(headroom_out, indent=2), encoding="utf-8")
    print(f"[G2-V5] COMPLETE ({run_tag}) in {bench_out['elapsed_sec']}s -> headroom={headroom_mean:+.4f}, gate={headroom_out['status']}", flush=True)
    _keep_windows_awake(False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-n", type=int, default=None, help="Run pilot on N dev scans (e.g. 24); omit for full val N=140.")
    args = parser.parse_args()
    run_dev_benchmark(pilot_n=args.pilot_n)


if __name__ == "__main__":
    main()
