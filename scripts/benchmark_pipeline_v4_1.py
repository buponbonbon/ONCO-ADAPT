"""V4.1 Stage C5 Resource & Pipeline Latency Benchmark (`benchmark_pipeline_v4_1.py`, R16).

Measures ALL THREE execution stages separately with REAL stage-safe clinical context (never dummy zeros!):
  1. Canonical NPZ -> Stage-1 Early Decision (3-seed x MC=3=9 coherent masks + habitats + pCR + SRC-VoI action)
  2. Native NIfTI Decode + Trilinear Resample -> Stage-1 Early Decision (real local I-SPY1 native NIfTIs from zip)
  3. Stage-2 Authorized Full-Phase Upgrade Path (separately: full-phase 6ch 3-seed x MC=3 + late habitats + Stage-2 decision)

Explicitly logs:
  - Cold vs warm latencies (p50, p95, max across 15 warm GPU scans and 5 warm CPU scans)
  - GPU peak allocated & reserved VRAM (MB), CPU process RSS (MB)
  - Exact segmentation parameter count and checkpoint sizes on disk
  - Explicit scope note: raw clinical DICOM-to-scanner PACS integration is NOT measured; K1 single-seed timing is
    engineering-only and does NOT inherit K9 calibrated decision performance!

Outputs:
  - `reports/scientific_audit_v4_1/compute_latency.json`
"""

from __future__ import annotations

import gzip
import io
import json
import os
import pickle
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from onco_adapt.data.phase_safe_io_v4 import EarlyExam, EarlyExamStore, LateExamProvider, UpgradeAuthorization
from onco_adapt.models.early_segmentation_v4 import Lightweight3DUNetV4, predict_coherent_mask_samples
from onco_adapt.models.invariant_representation_v4 import (
    build_full_phase_authorized_channels,
    build_gain_invariant_early_channels,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    AUTHORIZED_LATE_FEATURE_NAMES,
    EARLY_HABITAT_FEATURE_NAMES,
    decompose_total_uncertainty,
    extract_coherent_sample_feature_bundle,
)
from onco_adapt.models.src_voi_policy_v4_1 import SRCVoIModel, build_voi_stage1_features
from scripts.train_freeze_v4_1 import (
    CLIN_COLS,
    DRUG_COLS_6,
    SimpleRegularizedLogisticV41,
    StageSafePCREnsembleV41,
    _dict_to_vec,
)


CANON_DHW = (48, 128, 128)


def get_process_rss_mb() -> float:
    try:
        import psutil
        return round(float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)), 2)
    except Exception:
        return -1.0


def load_models_for_device(root: Path, device: torch.device) -> Tuple[List[Lightweight3DUNetV4], List[Lightweight3DUNetV4], int, int]:
    early_dir = root / "artifacts" / "v4_seg_early_only"
    s6_dir = root / "artifacts" / "v4_seg_fullphase_authorized"
    s4_m, s6_m = [], []
    total_bytes = 0
    for sd in (17, 29, 43):
        p4 = early_dir / f"S3_3d_gaininv_seed{sd}.pt"
        p6 = s6_dir / f"S6_3d_fullphase6ch_seed{sd}.pt"
        total_bytes += p4.stat().st_size + p6.stat().st_size
        ck4 = torch.load(p4, map_location=device, weights_only=True)
        n4 = Lightweight3DUNetV4(ck4["in_channels"], ck4["base_ch"], dropout_p=0.10).to(device)
        n4.load_state_dict(ck4["state_dict"])
        n4.eval()
        s4_m.append(n4)

        ck6 = torch.load(p6, map_location=device, weights_only=True)
        n6 = Lightweight3DUNetV4(ck6["in_channels"], ck6["base_ch"], dropout_p=0.10).to(device)
        n6.load_state_dict(ck6["state_dict"])
        n6.eval()
        s6_m.append(n6)
    n_params_one = int(sum(p.numel() for p in s4_m[0].parameters()))
    return s4_m, s6_m, n_params_one, total_bytes


def decode_native_ispy1_to_early_exam(root: Path, zf: zipfile.ZipFile, pid: str, delay_s: float) -> EarlyExam:
    """Real native NIfTI decode + trilinear resample to canonical [48, 128, 128] (already DHW in BreastDCEDL zip)."""
    vols = []
    with np.load(root / "data" / "v4_early_only" / "ispy1" / f"{pid}.npz") as ze:
        nat_sp = tuple(float(v) for v in ze["native_spacing_dhw_mm"].tolist())
    spacing_dhw = (2.0, 1.0, 1.0)
    native_shape = CANON_DHW
    for acq in (0, 1):
        nm = f"BreastDCEDL_spy1/spt1_dce/{pid}_spy1_vis1_acq{acq}.nii.gz"
        raw_b = gzip.decompress(zf.read(nm))
        fh = nib.FileHolder(fileobj=io.BytesIO(raw_b))
        img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        arr = np.asarray(img.dataobj, dtype=np.float32)  # already (D, H, W)
        if acq == 0:
            d0, h0, w0 = arr.shape
            native_shape = (int(d0), int(h0), int(w0))
            spacing_dhw = (nat_sp[0] * d0 / CANON_DHW[0], nat_sp[1] * h0 / CANON_DHW[1], nat_sp[2] * w0 / CANON_DHW[2])
        t = torch.from_numpy(arr)[None, None]
        res = F.interpolate(t, size=CANON_DHW, mode="trilinear", align_corners=False)[0, 0].numpy()
        vols.append(res)
    return EarlyExam(
        patient_key=pid,
        cohort="ispy1",
        pre=vols[0],
        early=vols[1],
        spacing_dhw_mm=spacing_dhw,
        native_shape_dhw=native_shape,
        early_delay_s=delay_s,
        fov_type="unilateral_native_nifti",
    )


def summarize_times_ms(ms_list: List[float]) -> Dict[str, float]:
    arr = np.asarray(ms_list, dtype=np.float64)
    return {
        "n_warm": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    with (root / "artifacts" / "v4_1" / "frozen_models" / "v4_1_pcr_and_policy_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    th = bundle["thresholds_seg"]
    m_s5: StageSafePCREnsembleV41 = bundle["models"]["s5_early"]
    m_s6: StageSafePCREnsembleV41 = bundle["models"]["s6_full"]
    p9b: SRCVoIModel = bundle["src_voi_models"]["P9b_SRC_VoI"]
    clin_med = bundle["clin_medians"]
    guard = bundle["regimen_guard"]

    # Real stage-safe label-free clinical context from I-SPY1 (fixed first 16 scans, deterministic, not test-selected!)
    df_lf = pd.read_parquet(root / "data" / "v4_1_inference_inputs" / "ispy1_input_only.parquet").sort_values("patient_key").reset_index(drop=True)
    pids = df_lf["patient_key"].astype(str).tolist()[:16]  # 1 cold + 15 warm GPU
    es = EarlyExamStore(root / "data" / "v4_early_only")
    lp = LateExamProvider(root / "data" / "v4_late_authorized")
    zf = zipfile.ZipFile(root / "data" / "raw" / "BreastDCEDL_spy1.zip", "r")

    ctx_by_pid: Dict[str, np.ndarray] = {}
    for _, r in df_lf[df_lf["patient_key"].isin(pids)].iterrows():
        pid = str(r["patient_key"])
        cr = np.array([float(r.get(c, np.nan)) for c in CLIN_COLS], dtype=np.float32)
        cl = np.where(np.isfinite(cr), cr, clin_med)
        rg = guard.transform(np.array([[float(r.get(c, np.nan)) for c in DRUG_COLS_6]], dtype=np.float32))
        ctx_by_pid[pid] = np.concatenate([cl, rg["masked_regimen"][0], rg["g_support"]], axis=0)

    def _run_stage1(ex: EarlyExam, pid: str, s4_m, dev: torch.device, mc_per: int) -> Tuple[float, Dict]:
        st = time.perf_counter()
        x4, _ = build_gain_invariant_early_channels(ex.pre, ex.early, eta=0.05)
        out = predict_coherent_mask_samples(s4_m, x4, ex.spacing_dhw_mm, dev, mc_per_model=mc_per, threshold=th["S4"], base_seed=2026)
        hb = extract_coherent_sample_feature_bundle(ex, out["mask_samples"], out["prob_samples"], out["consensus_mask"])
        ctx = ctx_by_pid[pid]
        X_kf = np.stack([np.concatenate([ctx, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES)]) for er in hb["sample_early_rows"]], axis=0)
        dec = decompose_total_uncertainty(m_s5.predict_member_probs(X_kf))
        cons_v = _dict_to_vec(hb["consensus_early"], EARLY_HABITAT_FEATURE_NAMES)
        mu5 = np.array([[hb["mask_uncertainty"]["mask_dice_disagreement"], hb["mask_uncertainty"]["mask_prob_entropy"], hb["mask_uncertainty"]["vol_cv"], float(np.log1p(max(cons_v[0], 0.0))), hb["mask_uncertainty"]["empty_mask_prob"]]])
        x_voi = build_voi_stage1_features(np.array([dec["p_mean"]]), np.array([dec["u_pred"]]), ctx[None, :], True, np.array([dec["u_mask"]]), np.array([dec["u_total"]]), mu5)
        _ = p9b.predict_upgrade_benefit_stage1(x_voi)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - st) * 1000.0, {"dec": dec, "x4_ok": True}

    def _run_stage2(ex: EarlyExam, pid: str, s6_m, dev: torch.device) -> float:
        st = time.perf_counter()
        lt = lp.get("ispy1", UpgradeAuthorization(pid, "bench_v41", "UPGRADE_PHASE", f"BENCH_{pid}"))
        x6, _ = build_full_phase_authorized_channels(ex.pre, ex.early, lt.late, eta=0.05)
        out6 = predict_coherent_mask_samples(s6_m, x6, ex.spacing_dhw_mm, dev, mc_per_model=3, threshold=th["S6"], base_seed=3026)
        hb6 = extract_coherent_sample_feature_bundle(ex, out6["mask_samples"], out6["prob_samples"], out6["consensus_mask"], late_exam=lt)
        ctx = ctx_by_pid[pid]
        X6 = np.stack([np.concatenate([ctx, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(lr, AUTHORIZED_LATE_FEATURE_NAMES)]) for er, lr in zip(hb6["sample_early_rows"], hb6["sample_late_rows"])], axis=0)
        _ = decompose_total_uncertainty(m_s6.predict_member_probs(X6))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - st) * 1000.0

    results: Dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "real_stage_safe_clinical_context_used": True,
        "dummy_context_used": False,
        "scope_disclaimers": {
            "dicom_scanner_pacs": "NOT_MEASURED (local retrospective NPZ and NIfTI benchmarks only; clinical PACS/DICOM ingestion and scanner console latency are outside scope).",
            "k1_single_seed": "Engineering-only latency profile; K1 single-seed does NOT inherit K9 calibrated conformal coverage or SRC-VoI utility.",
            "stage2_note": "Stage-2 compute latency measures inference compute ONLY and excludes physical MRI delayed-phase acquisition wait time.",
        },
    }

    # 1. GPU Benchmark (1 cold + 15 warm)
    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(gpu)
        s4_g, s6_g, n_params, ckpt_bytes = load_models_for_device(root, gpu)
        results["model_footprint"] = {
            "single_3d_unet_params": n_params,
            "stage1_ensemble_3seeds_params": n_params * 3,
            "stage1_plus_stage2_6ckpts_mb": round(ckpt_bytes / (1024 ** 2), 2),
            "gpu_name": torch.cuda.get_device_name(0),
        }

        # (a) Canonical NPZ -> Stage-1 K9 (1 cold + 15 warm)
        canon_ms, k1_ms, s2_ms, nat_decode_ms, nat_e2e_ms = [], [], [], [], []
        for idx, pid in enumerate(pids):
            ex_c = es.load_early_exam("ispy1", pid)
            dt_c, _ = _run_stage1(ex_c, pid, s4_g, gpu, mc_per=3)
            dt_k1, _ = _run_stage1(ex_c, pid, s4_g[:1], gpu, mc_per=1)
            dt_s2 = _run_stage2(ex_c, pid, s6_g, gpu)

            t_nd = time.perf_counter()
            ex_nat = decode_native_ispy1_to_early_exam(root, zf, pid, ex_c.early_delay_s)
            dt_dec = (time.perf_counter() - t_nd) * 1000.0
            dt_inf_nat, _ = _run_stage1(ex_nat, pid, s4_g, gpu, mc_per=3)

            if idx == 0:
                cold_gpu = {
                    "canonical_stage1_k9_cold_ms": round(dt_c, 2),
                    "native_nifti_decode_resample_cold_ms": round(dt_dec, 2),
                    "native_to_stage1_k9_e2e_cold_ms": round(dt_dec + dt_inf_nat, 2),
                    "stage2_full_upgrade_cold_ms": round(dt_s2, 2),
                }
            else:
                canon_ms.append(dt_c)
                k1_ms.append(dt_k1)
                s2_ms.append(dt_s2)
                nat_decode_ms.append(dt_dec)
                nat_e2e_ms.append(dt_dec + dt_inf_nat)

        results["gpu_benchmark"] = {
            "cold_first_scan": cold_gpu,
            "warm_canonical_npz_to_stage1_k9": summarize_times_ms(canon_ms),
            "warm_native_nifti_decode_resample_only": summarize_times_ms(nat_decode_ms),
            "warm_native_nifti_to_stage1_k9_e2e": summarize_times_ms(nat_e2e_ms),
            "warm_stage2_authorized_full_upgrade_only": summarize_times_ms(s2_ms),
            "warm_canonical_stage1_k1_engineering_only": summarize_times_ms(k1_ms),
            "gpu_peak_allocated_mb": round(float(torch.cuda.max_memory_allocated(gpu) / (1024 ** 2)), 2),
            "gpu_peak_reserved_mb": round(float(torch.cuda.max_memory_reserved(gpu) / (1024 ** 2)), 2),
        }
        del s4_g, s6_g
        torch.cuda.empty_cache()

    # 2. CPU Benchmark (1 cold + 5 warm)
    cpu = torch.device("cpu")
    s4_c, s6_c, _, _ = load_models_for_device(root, cpu)
    cpu_canon_ms, cpu_nat_e2e_ms, cpu_s2_ms = [], [], []
    for idx, pid in enumerate(pids[:6]):
        ex_c = es.load_early_exam("ispy1", pid)
        dt_c, _ = _run_stage1(ex_c, pid, s4_c, cpu, mc_per=3)
        dt_s2 = _run_stage2(ex_c, pid, s6_c, cpu)
        t_nd = time.perf_counter()
        ex_nat = decode_native_ispy1_to_early_exam(root, zf, pid, ex_c.early_delay_s)
        dt_dec = (time.perf_counter() - t_nd) * 1000.0
        dt_inf_nat, _ = _run_stage1(ex_nat, pid, s4_c, cpu, mc_per=3)
        if idx > 0:
            cpu_canon_ms.append(dt_c)
            cpu_nat_e2e_ms.append(dt_dec + dt_inf_nat)
            cpu_s2_ms.append(dt_s2)

    results["cpu_benchmark"] = {
        "warm_canonical_npz_to_stage1_k9": summarize_times_ms(cpu_canon_ms),
        "warm_native_nifti_to_stage1_k9_e2e": summarize_times_ms(cpu_nat_e2e_ms),
        "warm_stage2_authorized_full_upgrade_only": summarize_times_ms(cpu_s2_ms),
        "process_rss_mb": get_process_rss_mb(),
    }
    zf.close()
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    out_p = root / "reports" / "scientific_audit_v4_1" / "compute_latency.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    g = results.get("gpu_benchmark", {})
    print(
        f"[C5-BENCH-V4.1] GPU p50 -> canon_S1={g.get('warm_canonical_npz_to_stage1_k9',{}).get('p50_ms')} ms | "
        f"native_E2E_S1={g.get('warm_native_nifti_to_stage1_k9_e2e',{}).get('p50_ms')} ms | "
        f"Stage2_upg={g.get('warm_stage2_authorized_full_upgrade_only',{}).get('p50_ms')} ms | "
        f"VRAM_alloc={g.get('gpu_peak_allocated_mb')} MB | CPU_canon_p50={results['cpu_benchmark']['warm_canonical_npz_to_stage1_k9']['p50_ms']} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
