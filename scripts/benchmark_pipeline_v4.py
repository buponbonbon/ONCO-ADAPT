"""Gate G8 End-to-End Whole-Pipeline Latency, VRAM & RAM Profiler (`benchmark_pipeline_v4.py`).

Profiles ACTUAL realistic full-FOV scans (N=20 real I-SPY2 test scans, batch=1, warm & cold)
on BOTH GPU (RTX 2050 4 GB with `torch.cuda.synchronize()`) and CPU fallback, measuring every
stage separately:
  1. Disk load + decode (`EarlyExamStore`)
  2. Gain-invariant 4ch transformation (`build_gain_invariant_early_channels`)
  3. Automated 3D U-Net segmentation (single-seed fast mode `S3` AND full 3-seed x MC=3 `K=9` `S4`!)
  4. Physical-mm EDT + Soft Habitat + Mask-Uncertainty extraction (`K=9` samples!)
  5. Downstream pCR ensemble + Law-of-Total-Variance decomposition + Conformal policy decision
  6. Total end-to-end latency (p50, p95, max), peak allocated/reserved GPU VRAM (MB), RAM,
     and total model parameter counts & serialized checkpoint sizes (MB)!

Writes `reports/scientific_audit_v4/compute_latency.json`.
"""

from __future__ import annotations

import json
import pickle
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import psutil
import torch

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore
from onco_adapt.models.early_segmentation_v4 import Lightweight3DUNetV4, predict_coherent_mask_samples
from onco_adapt.models.invariant_representation_v4 import build_gain_invariant_early_channels
from onco_adapt.models.probabilistic_habitats_v4 import (
    EARLY_HABITAT_FEATURE_NAMES,
    decompose_total_uncertainty,
    extract_coherent_sample_feature_bundle,
)
from onco_adapt.models.risk_utility_stopping_v4 import conformal_set_to_action, compute_uncertainty_scaled_nonconformity
from scripts.train_freeze_v4 import StageSafePCREnsemble, _dict_to_vec


def _pct_summary(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50.0)), 2),
        "p95_ms": round(float(np.percentile(a, 95.0)), 2),
        "max_ms": round(float(a.max()), 2),
    }


def profile_device(root: Path, pids: List[str], device: torch.device, bundle: Dict, mc_per_model: int, use_single_seed: bool) -> Dict:
    early_dir = root / "artifacts" / "v4_seg_early_only"
    ckpt_paths = [early_dir / "S3_3d_gaininv_seed17.pt"] if use_single_seed else [early_dir / f"S3_3d_gaininv_seed{sd}.pt" for sd in (17, 29, 43)]
    models = []
    total_params = 0
    total_bytes = 0
    for p in ckpt_paths:
        total_bytes += p.stat().st_size
        ck = torch.load(p, map_location=device, weights_only=True)
        net = Lightweight3DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        total_params += int(sum(x.numel() for x in net.parameters()))
        models.append(net)

    m_early = bundle["models"]["s5_early"]
    p6_ctrl = bundle["controllers"]["P6_propagated_mask_pred"]
    p6_hp = bundle["p6_hyperparams"]
    th_s4 = float(bundle["thresholds_seg"]["S4"])
    early_store = EarlyExamStore(root / "data" / "v4_early_only")
    ctx_dummy = np.zeros(11, dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_disk, t_norm, t_seg, t_hab, t_pcr, t_tot = [], [], [], [], [], []
    cold_ms = None
    proc = psutil.Process()
    peak_rss_mb = 0.0

    for i, pid in enumerate(pids):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        # 1. Disk read
        exam = early_store.load_early_exam("ispy2", pid)
        t1 = time.perf_counter()

        # 2. Gain-invariant normalization
        x_gi, _ = build_gain_invariant_early_channels(exam.pre, exam.early, eta=0.05)
        t2 = time.perf_counter()

        # 3. 3D U-Net coherent segmentation ensemble
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seg_out = predict_coherent_mask_samples(models, x_gi, exam.spacing_dhw_mm, device, mc_per_model=mc_per_model, threshold=th_s4)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        # 4. Physical EDT + coherent soft habitats + mask uncertainty
        hab = extract_coherent_sample_feature_bundle(exam, seg_out["mask_samples"], seg_out["prob_samples"], seg_out["consensus_mask"], late_exam=None)
        t4 = time.perf_counter()

        # 5. pCR ensemble + Law of Total Variance + Stage-1 conformal stopping decision
        X_kf = np.stack([np.concatenate([ctx_dummy, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES)]) for er in hab["sample_early_rows"]], axis=0)
        dec = decompose_total_uncertainty(m_early.predict_member_probs(X_kf))
        seg_u = hab["mask_uncertainty"]["mask_dice_disagreement"] + hab["mask_uncertainty"]["empty_mask_prob"]
        u1 = float(np.sqrt(dec["u_pred"] + p6_hp["w_mask"] * dec["u_mask"] + (p6_hp["w_seg"] * seg_u) ** 2))
        s0, s1 = compute_uncertainty_scaled_nonconformity(np.array([dec["p_mean"]]), np.array([u1]), tau=p6_ctrl.tau)
        _ = conformal_set_to_action(float(s0[0]), float(s1[0]), p6_ctrl.q1_y0, p6_ctrl.q1_y1, is_final_stage=False)
        t5 = time.perf_counter()

        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        if i == 0:
            cold_ms = round((t5 - t0) * 1000.0, 2)
        else:
            t_disk.append((t1 - t0) * 1000.0)
            t_norm.append((t2 - t1) * 1000.0)
            t_seg.append((t3 - t2) * 1000.0)
            t_hab.append((t4 - t3) * 1000.0)
            t_pcr.append((t5 - t4) * 1000.0)
            t_tot.append((t5 - t0) * 1000.0)

    vram_alloc_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    vram_res_mb = float(torch.cuda.max_memory_reserved(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    return {
        "device": str(device),
        "n_models": len(models),
        "mc_per_model": mc_per_model,
        "coherent_samples_K": len(models) * mc_per_model,
        "total_seg_params": total_params,
        "total_seg_ckpt_mb": round(total_bytes / (1024 * 1024), 2),
        "n_warm_scans": len(t_tot),
        "cold_first_scan_ms": cold_ms,
        "stage_breakdown_warm": {
            "disk_load_decode": _pct_summary(t_disk),
            "gain_invariant_transform": _pct_summary(t_norm),
            "segmentation_ensemble": _pct_summary(t_seg),
            "edt_habitats_and_uncertainty": _pct_summary(t_hab),
            "pcr_and_conformal_policy": _pct_summary(t_pcr),
            "total_end_to_end": _pct_summary(t_tot),
        },
        "peak_gpu_vram_allocated_mb": round(vram_alloc_mb, 2),
        "peak_gpu_vram_reserved_mb": round(vram_res_mb, 2),
        "peak_process_ram_mb": round(peak_rss_mb, 1),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "artifacts" / "v4_frozen_models" / "v4_pcr_and_conformal_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    # Use 16 realistic full-FOV scans (1 cold + 15 warm)
    all_npzs = sorted((root / "data" / "v4_early_only" / "ispy2").glob("*.npz"))[:16]
    pids = [p.stem for p in all_npzs]

    res = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        },
        "input_volume_grid_dhw": [48, 128, 128],
        "typical_early_to_late_mri_window_sec": [180.0, 360.0],
        "profiles": {},
    }

    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        res["profiles"]["gpu_full_coherent_S4_K9"] = profile_device(root, pids, gpu, bundle, mc_per_model=3, use_single_seed=False)
        res["profiles"]["gpu_fast_single_seed_S3_K1"] = profile_device(root, pids, gpu, bundle, mc_per_model=1, use_single_seed=True)
    res["profiles"]["cpu_fallback_full_coherent_S4_K9"] = profile_device(root, pids[:6], torch.device("cpu"), bundle, mc_per_model=3, use_single_seed=False)

    out_p = root / "reports" / "scientific_audit_v4" / "compute_latency.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[G8-BENCH] Complete -> {out_p}")
    for k, v in res["profiles"].items():
        tot = v["stage_breakdown_warm"]["total_end_to_end"]
        print(f"  {k:34s}: p50={tot['p50_ms']:.1f}ms p95={tot['p95_ms']:.1f}ms max={tot['max_ms']:.1f}ms | VRAM={v['peak_gpu_vram_allocated_mb']:.1f}MB (res={v['peak_gpu_vram_reserved_mb']:.1f}MB) | params={v['total_seg_params']:,}")


if __name__ == "__main__":
    main()
