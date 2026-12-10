"""SCI-16 Matched Edge Deployment Benchmark:
Benchmarks EXACT evaluated configurations (single-model AND 3/5-seed ensembles) for BOTH:
  - Track 1 3D Multimodal (PK-STOP 3D single MC=8, PK-STOP 3D evaluated 3-seed MC=16 ensemble, B03 Raw 3D, B08 Nishizawa-2025)
  - Track 2 Longitudinal Feature-Based (PK-STOP V3 single MC=20, PK-STOP V3 evaluated 5-seed MC=20 ensemble, M4 Time-GRU 5-seed, M5 Neural ODE 5-seed)
Reporting p50/p95 ms (batch=1, 10 warmup + 50 timed synchronized runs), parameter count, FP16 size,
and BOTH peak allocated AND peak reserved CUDA memory!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import torch

from onco_adapt.models.pk_stop_v3 import MatchedResidualTimeGRU, UnifiedPKStopV3
from scripts.run_nishizawa_repro_and_curves import Nishizawa2025Model
from scripts.train_real_multimodal import PKStopCrossTrialNet


def bench_fn(fn: Callable, device: torch.device, n_warmup: int = 10, n_runs: int = 50) -> Dict:
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        if is_cuda:
            torch.cuda.synchronize(device)
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            if is_cuda:
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "throughput_pts_per_sec": round(float(1000.0 / max(np.percentile(arr, 50), 1e-6)), 1),
        "peak_vram_allocated_mb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2) if is_cuda else 0.0,
        "peak_vram_reserved_mb": round(float(torch.cuda.max_memory_reserved(device) / (1024 ** 2)), 2) if is_cuda else 0.0,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "reports" / "scientific_audit_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"

    rows = []

    # --- Track 1: 3D Multimodal (Input [1, 3, 24, 48, 48]) ---
    vol_g = torch.randn(1, 3, 24, 48, 48, device=gpu)
    msk_g = (torch.rand(1, 1, 24, 48, 48, device=gpu) > 0.7).float()
    xc_g, mc_g = torch.randn(1, 8, device=gpu), torch.ones(1, 8, device=gpu)
    ab_g, fu_g = torch.randn(1, 20, device=gpu), torch.randn(1, 45, device=gpu)
    pr_g = torch.zeros(1, device=gpu)

    t1_single = PKStopCrossTrialNet(8, 20, 45, use_pk_maps=True, use_kinetic_sde=True, use_residual_prior=True).to(gpu).eval()
    t1_ens3 = [PKStopCrossTrialNet(8, 20, 45, use_pk_maps=True, use_kinetic_sde=True, use_residual_prior=True).to(gpu).eval() for _ in range(3)]
    b03_single = PKStopCrossTrialNet(8, 20, 45, use_pk_maps=False, use_kinetic_sde=False, use_residual_prior=False).to(gpu).eval()
    b08_single = Nishizawa2025Model(num_clin_in=16).to(gpu).eval()

    p_t1 = sum(p.numel() for p in t1_single.parameters())
    p_b03 = sum(p.numel() for p in b03_single.parameters())
    p_b08 = sum(p.numel() for p in b08_single.parameters())

    rows.append({
        "track": "Track1_3D", "config": "PK_STOP_3D_Single_MC8", "device": str(gpu),
        "params": p_t1, "fp16_mb": round(p_t1 * 2 / (1024 ** 2), 3),
        **bench_fn(lambda: t1_single(vol_g, msk_g, xc_g, mc_g, ab_g, fu_g, pr_g, mc_samples=8), gpu),
    })
    rows.append({
        "track": "Track1_3D", "config": "PK_STOP_3D_Evaluated_3Seed_MC16_Ensemble", "device": str(gpu),
        "params": p_t1 * 3, "fp16_mb": round(p_t1 * 3 * 2 / (1024 ** 2), 3),
        **bench_fn(lambda: [m(vol_g, msk_g, xc_g, mc_g, ab_g, fu_g, pr_g, mc_samples=16) for m in t1_ens3], gpu),
    })
    rows.append({
        "track": "Track1_3D", "config": "B03_Raw3DCNN_Single", "device": str(gpu),
        "params": p_b03, "fp16_mb": round(p_b03 * 2 / (1024 ** 2), 3),
        **bench_fn(lambda: b03_single(vol_g, msk_g, xc_g, mc_g, ab_g, fu_g, pr_g, mc_samples=1), gpu),
    })
    rows.append({
        "track": "Track1_3D", "config": "B08_Nishizawa2025_Single", "device": str(gpu),
        "params": p_b08, "fp16_mb": round(p_b08 * 2 / (1024 ** 2), 3),
        **bench_fn(lambda: b08_single(vol_g[:, 1:2], vol_g[:, 2:3], torch.cat([xc_g, mc_g], dim=-1)), gpu),
    })

    # --- Track 2: Longitudinal Feature-Based (CPU & GPU, Single & Evaluated 5-Seed Ensemble!) ---
    for dev in (cpu, gpu) if torch.cuda.is_available() else (cpu,):
        v0 = torch.randn(1, 12, device=dev)
        v1 = torch.randn(1, 12, device=dev)
        h3 = torch.randn(1, 24, device=dev)
        dl = torch.randn(1, 6, device=dev)
        xc = torch.randn(1, 7, device=dev)
        mc = torch.ones(1, 7, device=dev)
        dr = torch.zeros(1, 7, device=dev)
        tm = torch.tensor([[0.0, 1.0]], device=dev)
        om = torch.ones(1, 2, device=dev)
        p0, p1 = torch.zeros(1, device=dev), torch.zeros(1, device=dev)

        sde1 = UnifiedPKStopV3(zero_diffusion=False).to(dev).eval()
        sde5 = [UnifiedPKStopV3(zero_diffusion=False).to(dev).eval() for _ in range(5)]
        ode5 = [UnifiedPKStopV3(zero_diffusion=True).to(dev).eval() for _ in range(5)]
        gru5 = [MatchedResidualTimeGRU().to(dev).eval() for _ in range(5)]

        psde = sum(p.numel() for p in sde1.parameters())
        pgru = sum(p.numel() for p in gru5[0].parameters())

        rows.append({
            "track": "Track2_Longitudinal", "config": "PK_STOP_V3_Single_MC20", "device": str(dev),
            "params": psde, "fp16_mb": round(psde * 2 / (1024 ** 2), 3),
            **bench_fn(lambda: sde1(v0, v1, h3, dl, xc, mc, dr, tm, om, p0, p1, mc_samples=20), dev),
        })
        rows.append({
            "track": "Track2_Longitudinal", "config": "PK_STOP_V3_Evaluated_5Seed_MC20_Ensemble", "device": str(dev),
            "params": psde * 5, "fp16_mb": round(psde * 5 * 2 / (1024 ** 2), 3),
            **bench_fn(lambda: [m(v0, v1, h3, dl, xc, mc, dr, tm, om, p0, p1, mc_samples=20) for m in sde5], dev),
        })
        rows.append({
            "track": "Track2_Longitudinal", "config": "M5_NeuralODE_Evaluated_5Seed_Ensemble", "device": str(dev),
            "params": psde * 5, "fp16_mb": round(psde * 5 * 2 / (1024 ** 2), 3),
            **bench_fn(lambda: [m(v0, v1, h3, dl, xc, mc, dr, tm, om, p0, p1, mc_samples=1) for m in ode5], dev),
        })
        rows.append({
            "track": "Track2_Longitudinal", "config": "M4_TimeGRU_Evaluated_5Seed_Ensemble", "device": str(dev),
            "params": pgru * 5, "fp16_mb": round(pgru * 5 * 2 / (1024 ** 2), 3),
            **bench_fn(lambda: [m(v0, v1, h3, dl, xc, mc, dr, tm, om, p0, p1) for m in gru5], dev),
        })

    report = {
        "hardware_gpu": gpu_name,
        "batch_size": 1,
        "warmup_runs": 10,
        "timed_runs": 50,
        "note_scope": "Inference-only latency (excludes DICOM I/O and tumor segmentation preprocessing); reports BOTH single-model and exact evaluated 3-seed/5-seed ensemble configurations alongside allocated and reserved VRAM (SCI-16).",
        "benchmarks": rows,
    }
    out_path = out_dir / "g5_edge_latency_v3_matched.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
