"""Edge & Clinical Workstation Inference Latency / Memory Footprint Benchmark.

Compares PK-STOP against B03 Raw 3D CNN and B08 Nishizawa-2025 on identical hardware
(AMD Ryzen 5 7535HS CPU vs NVIDIA GeForce RTX 2050 4GB GPU) using real extracted I-SPY1 tensors.
Reports warmup-excluded p50 / p95 latency (ms/patient), parameter count, disk footprint (MB),
and peak VRAM allocated (MB).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_nishizawa_repro_and_curves import Nishizawa2025Model
from train_real_multimodal import CLINICAL_COLS, PK_ABBREV_COLS, PK_DELAYED_COLS, PKStopCrossTrialNet


def measure_model(name: str, model: torch.nn.Module, fn_call, device: torch.device, n_warmup: int = 10, n_runs: int = 50) -> dict:
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    fp16_mb = (n_params * 2) / (1024 ** 2)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            fn_call(model, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn_call(model, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "model": name,
        "device": device.type,
        "parameters": int(n_params),
        "fp16_weights_mb": round(fp16_mb, 2),
        "latency_p50_ms": round(float(np.percentile(times_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
        "throughput_pts_per_sec": round(1000.0 / float(np.mean(times_ms)), 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sample_npz = sorted((root / "data" / "processed" / "ispy1_t0").glob("*.npz"))[0]
    with np.load(sample_npz) as d:
        vol_np = d["vol"].astype(np.float32)[None, ...]   # [1, 3, 24, 48, 48]
        msk_np = d["mask"].astype(np.float32)[None, ...]  # [1, 1, 24, 48, 48]

    n_clin = len(CLINICAL_COLS)
    n_ab = len(PK_ABBREV_COLS)
    n_full = n_ab + len(PK_DELAYED_COLS)
    base_dims = dict(num_clin=n_clin, num_pk_ab=n_ab, num_pk_full=n_full)

    pk_stop = PKStopCrossTrialNet(**base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True)
    raw_3d = PKStopCrossTrialNet(**base_dims, use_pk_maps=False, use_habitat_pooling=False, use_kinetic_sde=False, use_residual_prior=False)
    nish = Nishizawa2025Model(num_clin_in=n_clin * 2, embedding_size=8)

    def call_pk(m, dev):
        v = torch.from_numpy(vol_np).to(dev)
        mk = torch.from_numpy(msk_np).to(dev)
        cv = torch.zeros((1, n_clin), device=dev)
        cm = torch.ones((1, n_clin), device=dev)
        pa = torch.zeros((1, n_ab), device=dev)
        pf = torch.zeros((1, n_full), device=dev)
        pr = torch.zeros((1,), device=dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            return m(v, mk, cv, cm, pa, pf, pr, mc_samples=8)

    def call_nish(m, dev):
        v = torch.from_numpy(vol_np).to(dev)
        cx = torch.ones((1, n_clin * 2), device=dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            return m(v[:, 1:2], v[:, 2:3], cx)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    rows = []
    for dev in devices:
        rows.append(measure_model("PK_STOP_SingleModel (MC=8)", pk_stop, call_pk, dev))
        rows.append(measure_model("B03_Raw3DCNN_SingleModel", raw_3d, call_pk, dev))
        rows.append(measure_model("B08_Nishizawa2025_SingleModel", nish, call_nish, dev))

    report = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "roi_shape_dhw": [24, 48, 48],
            "batch_size": 1,
        },
        "benchmarks": rows,
    }
    out = root / "reports" / "g5_edge_latency_benchmark.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
