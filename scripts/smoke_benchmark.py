"""Engineering Smoke Benchmark & Sanity Verification on Local GPU (SYNTHETIC FIXTURES ONLY).

WARNING: This script uses strictly synthetic 4D DCE-MRI + clinical fixtures for software,
VRAM, latency, label-shuffle, scanner-gain invariance, and conformal stopping verification.
Results MUST NEVER be reported as clinical/scientific validation evidence.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.evaluation.metrics import paired_bootstrap_auroc_ci, summarize_predictions
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)
from onco_adapt.models.pk_stop import PKStopModel, compute_pk_stop_loss


def generate_synthetic_cohort(
    n_patients: int,
    seed: int,
    scanner_gain_range: tuple[float, float] = (0.8, 1.2),
    roi_shape: tuple[int, int, int] = (24, 48, 48),
    shuffle_labels: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate synthetic 4D DCE-MRI + clinical + drug mechanism fixtures with known PK kinetics."""
    rng = np.random.default_rng(seed)
    d, h, w = roi_shape
    t_visits = 2  # T0 baseline, T1 early

    labels = rng.integers(0, 2, size=n_patients).astype(np.float32)
    dce = np.zeros((n_patients, t_visits, 3, d, h, w), dtype=np.float32)
    masks = np.zeros((n_patients, t_visits, 1, d, h, w), dtype=np.float32)
    visit_mask = np.ones((n_patients, t_visits), dtype=np.float32)
    visit_times = np.zeros((n_patients, t_visits), dtype=np.float32)
    clin_vals = rng.normal(0.0, 1.0, size=(n_patients, 6)).astype(np.float32)
    clin_mask = np.ones((n_patients, 6), dtype=np.float32)
    drug_mech = np.zeros((n_patients, t_visits, 6), dtype=np.float32)

    for i in range(n_patients):
        y = labels[i]
        gain = rng.uniform(*scanner_gain_range)
        # Tumor core coordinates
        cz, cy, cx = d // 2, h // 2, w // 2
        r = 5 if y == 1 else 6
        masks[i, :, 0, cz - r : cz + r, cy - r : cy + r, cx - r : cx + r] = 1.0

        # Mechanistic regimen (taxane + anthracycline + optional anti-HER2)
        drug_mech[i, :, 0] = 1.0
        drug_mech[i, :, 1] = 1.0
        if clin_vals[i, 1] > 0.3:
            drug_mech[i, :, 3] = 1.0

        visit_times[i, 1] = rng.uniform(0.15, 0.45)

        # Synthetic pharmacokinetic contrast kinetics:
        # Responders (y=1) exhibit stronger wash-out attenuation from T0 -> T1 and higher HR-/HER2+ signal
        clin_vals[i, 0] += 0.6 * (y - 0.5)
        for v in range(t_visits):
            base = (100.0 + rng.normal(0.0, 5.0, size=(d, h, w))).clip(20.0, None)
            early_enh = 0.25 + rng.normal(0.0, 0.03, size=(d, h, w))
            late_enh = 0.22 + rng.normal(0.0, 0.03, size=(d, h, w))

            # Tumor core & rim contrast behavior
            core_sl = (slice(cz - r, cz + r), slice(cy - r, cy + r), slice(cx - r, cx + r))
            if v == 0:
                early_enh[core_sl] += 1.4 if y == 1 else 1.2
                late_enh[core_sl] += 0.9 if y == 1 else 1.15  # Distinct SER wash-out signature
            else:
                # At T1 early treatment, responders drop enhancement substantially
                early_enh[core_sl] += 0.45 if y == 1 else 1.15
                late_enh[core_sl] += 0.40 if y == 1 else 1.10

            s_pre = base * gain
            s_early = base * (1.0 + np.clip(early_enh, 0.0, 4.0)) * gain
            s_late = base * (1.0 + np.clip(late_enh, 0.0, 4.0)) * gain
            dce[i, v, 0] = s_pre
            dce[i, v, 1] = s_early
            dce[i, v, 2] = s_late

    if shuffle_labels:
        rng.shuffle(labels)

    return {
        "dce": torch.from_numpy(dce),
        "masks": torch.from_numpy(masks),
        "visit_mask": torch.from_numpy(visit_mask),
        "visit_times": torch.from_numpy(visit_times),
        "clin_vals": torch.from_numpy(clin_vals),
        "clin_mask": torch.from_numpy(clin_mask),
        "drug_mech": torch.from_numpy(drug_mech),
        "labels": torch.from_numpy(labels),
    }


def train_and_eval_model(
    model: PKStopModel,
    train_data: dict[str, torch.Tensor],
    eval_data: dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 4,
    use_amp: bool = True,
) -> dict[str, object]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_train = len(train_data["labels"])
    step_times_ms = []
    loss_history = []

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch = {k: v[idx].to(device, non_blocking=True) for k, v in train_data.items()}

            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
                out_ab = model(
                    batch["dce"], batch["masks"], batch["visit_mask"], batch["visit_times"],
                    batch["clin_vals"], batch["clin_mask"], batch["drug_mech"], phase_mode="abbreviated", mc_samples=2,
                )
                out_full = model(
                    batch["dce"], batch["masks"], batch["visit_mask"], batch["visit_times"],
                    batch["clin_vals"], batch["clin_mask"], batch["drug_mech"], phase_mode="full", mc_samples=2,
                )
                loss_dict = compute_pk_stop_loss(out_ab, out_full, batch["labels"])
                loss = loss_dict["total_loss"]

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
            ep_loss += float(loss.item())
            n_batches += 1
        loss_history.append(ep_loss / max(1, n_batches))

    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # Evaluate on held-out synthetic split
    model.eval()
    probs_ab_list, probs_full_list, unc_ab_list, unc_full_list, voi_ab_list = [], [], [], [], []
    n_eval = len(eval_data["labels"])
    with torch.no_grad():
        for start in range(0, n_eval, batch_size):
            batch = {k: v[start : start + batch_size].to(device) for k, v in eval_data.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
                o_ab = model(
                    batch["dce"], batch["masks"], batch["visit_mask"], batch["visit_times"],
                    batch["clin_vals"], batch["clin_mask"], batch["drug_mech"], phase_mode="abbreviated", mc_samples=8,
                )
                o_full = model(
                    batch["dce"], batch["masks"], batch["visit_mask"], batch["visit_times"],
                    batch["clin_vals"], batch["clin_mask"], batch["drug_mech"], phase_mode="full", mc_samples=8,
                )
            probs_ab_list.append(o_ab["probs"].float().cpu().numpy())
            probs_full_list.append(o_full["probs"].float().cpu().numpy())
            unc_ab_list.append(o_ab["epistemic_unc"].float().cpu().numpy())
            unc_full_list.append(o_full["epistemic_unc"].float().cpu().numpy())
            voi_ab_list.append(o_ab["expected_voi"].float().cpu().numpy())

    return {
        "loss_start": round(loss_history[0], 4),
        "loss_end": round(loss_history[-1], 4),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "median_step_ms": round(float(np.median(step_times_ms)), 2),
        "probs_ab": np.concatenate(probs_ab_list, axis=0),
        "probs_full": np.concatenate(probs_full_list, axis=0),
        "unc_ab": np.concatenate(unc_ab_list, axis=0),
        "unc_full": np.concatenate(unc_full_list, axis=0),
        "voi_ab": np.concatenate(voi_ab_list, axis=0),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    # Synthetic Dev (Train + Cal) vs Synthetic Shifted External (5x Scanner Gain Shift!)
    train_data = generate_synthetic_cohort(32, seed=101, scanner_gain_range=(0.8, 1.2))
    cal_data = generate_synthetic_cohort(24, seed=202, scanner_gain_range=(0.8, 1.2))
    shifted_ext = generate_synthetic_cohort(32, seed=303, scanner_gain_range=(4.5, 6.0))
    shuffled_train = generate_synthetic_cohort(32, seed=404, scanner_gain_range=(0.8, 1.2), shuffle_labels=True)

    # 1. Full PK-STOP (PK-Habitat + Mechanistic Neural SDE)
    pk_stop = PKStopModel(num_clinical_features=6, latent_dim=64, clinical_dim=32, base_channels=16, use_pk_maps=True, use_habitat_pooling=True, use_mechanistic_sde=True)
    n_params = sum(p.numel() for p in pk_stop.parameters())
    res_pk_shifted = train_and_eval_model(pk_stop, train_data, shifted_ext, device=device, epochs=12, batch_size=4)

    # 2. Ablation Comparator: Raw-Intensity 3D CNN + GRU (no PK maps, no SDE) under 5x Scanner Shift
    raw_gru = PKStopModel(num_clinical_features=6, latent_dim=64, clinical_dim=32, base_channels=16, use_pk_maps=False, use_habitat_pooling=False, use_mechanistic_sde=False)
    res_raw_shifted = train_and_eval_model(raw_gru, train_data, shifted_ext, device=device, epochs=12, batch_size=4)

    # 3. Label-Shuffle Leakage Sanity Check (must produce near-random ~0.50 AUROC)
    pk_shuffle = PKStopModel(num_clinical_features=6, latent_dim=64, clinical_dim=32, base_channels=16)
    res_shuffle = train_and_eval_model(pk_shuffle, shuffled_train, shifted_ext, device=device, epochs=8, batch_size=4)

    y_ext = shifted_ext["labels"].numpy().astype(int)
    m_pk = summarize_predictions(y_ext, res_pk_shifted["probs_full"][:, 1], res_pk_shifted["unc_full"][:, 1])
    m_raw = summarize_predictions(y_ext, res_raw_shifted["probs_full"][:, 1], res_raw_shifted["unc_full"][:, 1])
    m_shuf = summarize_predictions(y_ext, res_shuffle["probs_full"][:, 1], res_shuffle["unc_full"][:, 1])
    boot = paired_bootstrap_auroc_ci(y_ext, res_pk_shifted["probs_full"][:, 1], res_raw_shifted["probs_full"][:, 1], n_bootstrap=500)

    # 4. Calibrate Bi-Level Conformal Optimal Stopping on synthetic calibration split
    pk_stop.eval()
    with torch.no_grad():
        cal_gpu = {k: v.to(device) for k, v in cal_data.items()}
        c_ab = pk_stop(cal_gpu["dce"], cal_gpu["masks"], cal_gpu["visit_mask"], cal_gpu["visit_times"], cal_gpu["clin_vals"], cal_gpu["clin_mask"], cal_gpu["drug_mech"], phase_mode="abbreviated", mc_samples=8)
        c_full = pk_stop(cal_gpu["dce"], cal_gpu["masks"], cal_gpu["visit_mask"], cal_gpu["visit_times"], cal_gpu["clin_vals"], cal_gpu["clin_mask"], cal_gpu["drug_mech"], phase_mode="full", mc_samples=8)

    y_cal = cal_data["labels"].numpy().astype(int)
    ctrl = AsymmetricConformalRiskController(alpha_fn=0.10, alpha_fp=0.15)
    for t_idx, vname in enumerate(("T0", "T1")):
        ctrl.fit_stage(f"{vname}_abbreviated", y_cal, c_ab["probs"][:, t_idx].cpu().numpy(), c_ab["epistemic_unc"][:, t_idx].cpu().numpy())
        ctrl.fit_stage(f"{vname}_full", y_cal, c_full["probs"][:, t_idx].cpu().numpy(), c_full["epistemic_unc"][:, t_idx].cpu().numpy())

    policy = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40)
    decisions = []
    for i in range(len(y_ext)):
        stage_probs = {
            "T0_abbreviated": float(res_pk_shifted["probs_ab"][i, 0]),
            "T0_full": float(res_pk_shifted["probs_full"][i, 0]),
            "T1_abbreviated": float(res_pk_shifted["probs_ab"][i, 1]),
            "T1_full": float(res_pk_shifted["probs_full"][i, 1]),
        }
        stage_uncs = {
            "T0_abbreviated": float(res_pk_shifted["unc_ab"][i, 0]),
            "T0_full": float(res_pk_shifted["unc_full"][i, 0]),
            "T1_abbreviated": float(res_pk_shifted["unc_ab"][i, 1]),
            "T1_full": float(res_pk_shifted["unc_full"][i, 1]),
        }
        stage_voi = {
            "T0_full": float(res_pk_shifted["voi_ab"][i, 0]) + 0.2,
            "T1_abbreviated": float(res_pk_shifted["voi_ab"][i, 0]) + 0.5,
            "T1_full": float(res_pk_shifted["voi_ab"][i, 1]) + 0.2,
        }
        decisions.append(policy.decide_patient(stage_probs, stage_uncs, stage_voi, visit_order=["T0", "T1"]))

    stopped_early_t0 = sum(1 for d in decisions if str(d["stopped_stage"]).startswith("T0"))
    abstained = sum(1 for d in decisions if d["abstained"])
    avg_cost = float(np.mean([d["total_proxy_cost"] for d in decisions]))
    certified_preds = [(d["predicted_pcr"], y_ext[i]) for i, d in enumerate(decisions) if not d["abstained"]]
    certified_acc = float(np.mean([p == y for p, y in certified_preds])) if certified_preds else float("nan")

    report = {
        "disclaimer": "SYNTHETIC FIXTURE BENCHMARK ONLY — ENGINEERING & INVARIANCE VERIFICATION, NOT CLINICAL EVIDENCE",
        "device": f"{device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})",
        "pk_stop_parameters": n_params,
        "rtx2050_amp_fp16_benchmark": {
            "roi_shape_dhw": [24, 48, 48],
            "batch_size": 4,
            "peak_vram_allocated_mb": res_pk_shifted["peak_vram_allocated_mb"],
            "peak_vram_reserved_mb": res_pk_shifted["peak_vram_reserved_mb"],
            "median_train_step_ms": res_pk_shifted["median_step_ms"],
            "train_loss_start": res_pk_shifted["loss_start"],
            "train_loss_end": res_pk_shifted["loss_end"],
        },
        "synthetic_5x_scanner_shift_check": {
            "pk_stop_auroc": round(m_pk["auroc"], 4),
            "pk_stop_brier": round(m_pk["brier"], 4),
            "raw_cnn_gru_auroc": round(m_raw["auroc"], 4),
            "raw_cnn_gru_brier": round(m_raw["brier"], 4),
            "paired_delta_auroc_ci95": [round(x, 4) for x in boot["delta_auroc"]],
            "label_shuffle_sanity_auroc": round(m_shuf["auroc"], 4),
        },
        "synthetic_bilevel_conformal_stopping": {
            "n_patients": len(decisions),
            "certified_at_T0_count": stopped_early_t0,
            "abstained_count": abstained,
            "certified_accuracy": round(certified_acc, 4) if not np.isnan(certified_acc) else None,
            "avg_proxy_cost_vs_full_2_55": round(avg_cost, 3),
        },
    }

    out_path = Path(__file__).resolve().parents[1] / "reports" / "phase0_synthetic_smoke_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
