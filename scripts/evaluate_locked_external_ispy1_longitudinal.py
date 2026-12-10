"""One-Shot Locked Cross-Trial Longitudinal External Validation:
   Train strictly on I-SPY2 (T0 -> T1) -> Freeze SHA-256 -> Evaluate ONCE on External I-SPY1 (T1 -> T2).

Evaluates:
  1. B01: Clinical + Baseline Volume (T0)
  2. B02: Classic Longitudinal FTV-Delta + Clinical (T0 -> T1)
  3. B03: Discrete Longitudinal GRU Fusion (Raw/Unanchored, no Neural SDE, no PK-Habitat)
  4. PK-STOP (Stage 1: T0 Baseline + 3D PK-Habitat only)
  5. PK-STOP (Stage 2: Unified 3-Pillar Longitudinal T0 -> T1 Mechanistic Neural SDE)
  6. Sequential Inter-Visit Optimal Stopping Policy Comparison (Stop at T0 vs Defer to T1 vs Abstain):
     - P0: Fixed Entropy Threshold
     - P1: Naive Non-Alpha-Spending Conformal
     - P2: COINS-Style Equal-Split Conformal
     - P3: PK-STOP Lan-DeMets Alpha-Spending (Zero-Shot External)
     - P4: PK-STOP Unlabeled Covariate-Shift Weighted Alpha-Spending (Tibshirani 2019)
  7. True Inter-Visit Cost-Weight (lambda) Risk-Cost-Coverage Pareto Frontier (scans saved vs accuracy).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import paired_bootstrap_auroc_ci, summarize_predictions
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)
from run_conformal_rigor_patch import (
    binary_entropy,
    estimate_unlabeled_covariate_shift_weights,
    evaluate_stopping_decisions,
)
from run_track2_v2_unified import CLINICAL_COLS, HABITAT_3D_COLS, UnifiedPKStopLongitudinal


VISIT_T0_COLS = [
    "T0_ftv_log", "T0_longest_mm", "T0_elongation", "T0_compactness",
    "T0_pe_early", "T0_pe_peak", "T0_tau_peak_min", "T0_pe_late",
    "T0_washin_rate", "T0_washout_rate", "T0_ser", "T0_auc_pe",
]
VISIT_T1_COLS = [c.replace("T0_", "T1_") for c in VISIT_T0_COLS]


class RawLongitudinalGRUBaseline(nn.Module):
    """Discrete longitudinal GRU baseline without 3D PK-Habitat or continuous Mechanistic SDE."""

    def __init__(self, num_clin: int, num_visit: int, hidden_dim: int = 48):
        super().__init__()
        self.clin_enc = nn.Sequential(nn.Linear(num_clin * 2, 24), nn.LayerNorm(24), nn.SiLU(), nn.Dropout(0.30))
        self.gru = nn.GRU(input_size=num_visit, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 24, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.30), nn.Linear(32, 1)
        )

    def forward(self, v0: torch.Tensor, v1: torch.Tensor, xc: torch.Tensor, mc: torch.Tensor) -> torch.Tensor:
        seq = torch.stack([v0, v1], dim=1)
        h, _ = self.gru(seq)
        c = self.clin_enc(torch.cat([xc * mc, mc], dim=-1))
        return self.head(torch.cat([h[:, 1], c], dim=-1)).squeeze(-1)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

    def clos():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lt / torch.exp(log_t).clamp(0.3, 4.0), yt)
        loss.backward()
        return loss

    opt.step(clos)
    return float(torch.exp(log_t).clamp(0.3, 4.0).item())


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")

    # 1. Load I-SPY2 development longitudinal cohort (STRICTLY I-SPY2 train / val / calibration)
    ispy2_long = pd.read_parquet(root / "data" / "processed" / "ispy2_longitudinal_t0_t1_features.parquet")
    ispy2_hab = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")[["patient_key"] + HABITAT_3D_COLS]
    ispy2_df = ispy2_long.merge(ispy2_hab, on="patient_key", how="inner")

    train_df = ispy2_df[ispy2_df["split"] == "train"].copy().reset_index(drop=True)
    val_df = ispy2_df[ispy2_df["split"] == "val"].copy().reset_index(drop=True)
    cal_df = ispy2_df[ispy2_df["split"] == "calibration"].copy().reset_index(drop=True)

    # 2. Load LOCKED External I-SPY1 Longitudinal cohort (T1 -> T2)
    ext_meta = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    ext_hab = pd.read_parquet(root / "data" / "processed" / "ispy1_t0_pk_features.parquet")[["patient_key"] + HABITAT_3D_COLS]
    ext_long = pd.read_parquet(root / "data" / "processed" / "ispy1_longitudinal_t1_t2_features.parquet")
    ext_df = ext_meta.merge(ext_hab, on="patient_key", how="inner").merge(ext_long, on=["patient_key", "pid"], how="inner").reset_index(drop=True)

    print(f"I-SPY2 Dev Splits: train={len(train_df)}, val={len(val_df)}, cal={len(cal_df)}")
    print(f"LOCKED External I-SPY1 Longitudinal (T1->T2): N={len(ext_df)}, pCR={int(ext_df['label_pcr'].sum())} ({100.0*ext_df['label_pcr'].mean():.1f}%)")
    print(f"Median I-SPY1 inter-visit delta_t: {ext_df['delta_t_days'].median():.1f} days (IQR {ext_df['delta_t_days'].quantile(0.25):.1f}-{ext_df['delta_t_days'].quantile(0.75):.1f})")

    # 3. Strict Train-Only I-SPY2 Preprocessing
    c_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df.assign(split="train"))
    h_prep = TrainOnlyTabularPreprocessor(HABITAT_3D_COLS).fit(train_df.assign(split="train"))
    v0_prep = TrainOnlyTabularPreprocessor(VISIT_T0_COLS).fit(train_df.assign(split="train"))
    v1_prep = TrainOnlyTabularPreprocessor(VISIT_T1_COLS).fit(train_df.assign(split="train"))

    def pack(d: pd.DataFrame):
        xc, mc = c_prep.transform(d)
        xh, _ = h_prep.transform(d)
        xv0, _ = v0_prep.transform(d)
        xv1, _ = v1_prep.transform(d)
        drug = d[["TripleNeg", "HER2pos", "HRposHER2neg"]].fillna(0.0).to_numpy(dtype=np.float32)
        y = d["label_pcr"].to_numpy(dtype=np.int64)
        return xc, mc, xh, xv0, xv1, drug, y

    tr, va, ca, ex = pack(train_df), pack(val_df), pack(cal_df), pack(ext_df)
    y_ca, y_ex = ca[6], ex[6]

    # 4. Fit Clinical Prior (B01) and FTV-Delta Baseline (B02) strictly on I-SPY2 train
    b01 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(np.concatenate([tr[0], tr[1]], axis=1), tr[6])

    def ftv_feats(a):
        return np.concatenate([a[0], a[1], a[3][:, 0:1], a[4][:, 0:1], a[4][:, 0:1] - a[3][:, 0:1]], axis=1)

    b02 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(ftv_feats(tr), tr[6])

    def get_priors(a):
        p0 = np.clip(b01.predict_proba(np.concatenate([a[0], a[1]], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        p1 = np.clip(b02.predict_proba(ftv_feats(a))[:, 1], 1e-4, 1.0 - 1e-4)
        return p0, np.log(p0 / (1.0 - p0)).astype(np.float32), p1, np.log(p1 / (1.0 - p1)).astype(np.float32)

    _, l0_tr, _, l1_tr = get_priors(tr)
    _, l0_va, _, l1_va = get_priors(va)
    _, l0_ca, _, l1_ca = get_priors(ca)
    p0_ex, l0_ex, p1_ex, l1_ex = get_priors(ex)

    # 5. Train 5-seed Discrete GRU Baseline (B03) strictly on I-SPY2 train/val
    gru_ca_logits, gru_ex_logits = [], []
    for seed in (17, 29, 43, 59, 71):
        torch.manual_seed(seed)
        np.random.seed(seed)
        gru = RawLongitudinalGRUBaseline(len(CLINICAL_COLS), len(VISIT_T0_COLS)).to(device)
        opt = torch.optim.AdamW(gru.parameters(), lr=2e-3, weight_decay=5e-2)
        best_auc, best_sd = -1.0, None
        for _ in range(70):
            gru.train()
            opt.zero_grad()
            lg = gru(torch.from_numpy(tr[3]), torch.from_numpy(tr[4]), torch.from_numpy(tr[0]), torch.from_numpy(tr[1]))
            loss = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(tr[6].astype(np.float32)))
            loss.backward()
            opt.step()
            gru.eval()
            with torch.no_grad():
                lv = gru(torch.from_numpy(va[3]), torch.from_numpy(va[4]), torch.from_numpy(va[0]), torch.from_numpy(va[1]))
                auc = float(roc_auc_score(va[6], torch.sigmoid(lv).numpy()))
                if auc > best_auc:
                    best_auc = auc
                    best_sd = {k: v.clone() for k, v in gru.state_dict().items()}
        gru.load_state_dict(best_sd)
        gru.eval()
        with torch.no_grad():
            gru_ca_logits.append(gru(torch.from_numpy(ca[3]), torch.from_numpy(ca[4]), torch.from_numpy(ca[0]), torch.from_numpy(ca[1])).numpy())
            gru_ex_logits.append(gru(torch.from_numpy(ex[3]), torch.from_numpy(ex[4]), torch.from_numpy(ex[0]), torch.from_numpy(ex[1])).numpy())

    gru_ca_l = np.mean(gru_ca_logits, axis=0)
    gru_ex_l = np.mean(gru_ex_logits, axis=0)
    t_gru = fit_temperature(gru_ca_l, y_ca)
    p_gru_ex = 1.0 / (1.0 + np.exp(-gru_ex_l / t_gru))

    # 6. Train & Freeze 5-seed Unified 3-Pillar Longitudinal PK-STOP strictly on I-SPY2 train/val
    ckpt_dir = root / "artifacts" / "checkpoints_track2_frozen"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    h_sha = hashlib.sha256()

    cal_ens, ex_ens = [], []
    for seed in (17, 29, 43, 59, 71):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = UnifiedPKStopLongitudinal(len(CLINICAL_COLS), len(HABITAT_3D_COLS), len(VISIT_T0_COLS)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=5e-2)
        best_auc, best_sd = -1.0, None
        for _ in range(70):
            net.train()
            opt.zero_grad()
            o = net(
                torch.from_numpy(tr[3]), torch.from_numpy(tr[4]), torch.from_numpy(tr[2]),
                torch.from_numpy(tr[0]), torch.from_numpy(tr[1]), torch.from_numpy(tr[5]),
                torch.from_numpy(l0_tr), torch.from_numpy(l1_tr), mc_samples=4,
            )
            y_t = torch.from_numpy(tr[6].astype(np.float32))
            l0 = F.binary_cross_entropy_with_logits(o["logit_t0"], y_t, reduction="none")
            l1 = F.binary_cross_entropy_with_logits(o["logit_t1"], y_t, reduction="none")
            voi_t = torch.clamp((l0 - l1).detach(), min=0.0)
            loss = l1.mean() + 0.4 * l0.mean() + 0.25 * F.smooth_l1_loss(o["voi_t0_to_t1"], voi_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            net.eval()
            with torch.no_grad():
                ov = net(
                    torch.from_numpy(va[3]), torch.from_numpy(va[4]), torch.from_numpy(va[2]),
                    torch.from_numpy(va[0]), torch.from_numpy(va[1]), torch.from_numpy(va[5]),
                    torch.from_numpy(l0_va), torch.from_numpy(l1_va), mc_samples=12,
                )
                auc = float(roc_auc_score(va[6], ov["prob_t1"].numpy()))
                if auc > best_auc:
                    best_auc = auc
                    best_sd = {k: v.clone() for k, v in net.state_dict().items()}

        ckpt_path = ckpt_dir / f"PK_STOP_longitudinal_seed{seed}.pt"
        torch.save(best_sd, ckpt_path)
        h_sha.update(ckpt_path.read_bytes())

        net.load_state_dict(best_sd)
        net.eval()
        with torch.no_grad():
            for arr, l0a, l1a, store in ((ca, l0_ca, l1_ca, cal_ens), (ex, l0_ex, l1_ex, ex_ens)):
                oo = net(
                    torch.from_numpy(arr[3]), torch.from_numpy(arr[4]), torch.from_numpy(arr[2]),
                    torch.from_numpy(arr[0]), torch.from_numpy(arr[1]), torch.from_numpy(arr[5]),
                    torch.from_numpy(l0a), torch.from_numpy(l1a), mc_samples=20,
                )
                store.append({k: v.numpy() for k, v in oo.items()})

    def agg(ps):
        out = {k: np.mean([p[k] for p in ps], axis=0) for k in ps[0]}
        out["unc_t0"] = out["unc_t0"] + np.std([p["prob_t0"] for p in ps], axis=0)
        out["unc_t1"] = out["unc_t1"] + np.std([p["prob_t1"] for p in ps], axis=0)
        return out

    pk_ca, pk_ex = agg(cal_ens), agg(ex_ens)
    t0_temp = fit_temperature(pk_ca["logit_t0"], y_ca)
    t1_temp = fit_temperature(pk_ca["logit_t1"], y_ca)

    ca_p0 = 1.0 / (1.0 + np.exp(-pk_ca["logit_t0"] / t0_temp))
    ca_p1 = 1.0 / (1.0 + np.exp(-pk_ca["logit_t1"] / t1_temp))
    ex_p0 = 1.0 / (1.0 + np.exp(-pk_ex["logit_t0"] / t0_temp))
    ex_p1 = 1.0 / (1.0 + np.exp(-pk_ex["logit_t1"] / t1_temp))

    # 7. Save out-of-sample prediction curves for ROC/PR/Calibration figures
    np.savez_compressed(
        root / "artifacts" / "predictions" / "g5_ispy1_longitudinal_ext_curves.npz",
        y=y_ex,
        p_clinical=p0_ex,
        p_ftv_delta=p1_ex,
        p_raw_gru=p_gru_ex,
        p_pk_stop_t0=ex_p0,
        p_pk_stop_t1=ex_p1,
        unc_t0=pk_ex["unc_t0"],
        unc_t1=pk_ex["unc_t1"],
    )

    # 8. Inter-Visit Stopping Policy Comparison + Unlabeled Covariate-Shift Weighting + Lambda Pareto Sweep
    cov_cols = CLINICAL_COLS + ["T0_ftv_log", "T0_pe_early", "T0_ser", "T1_ftv_log", "T1_pe_early", "T1_ser"]
    w_cal, ess = estimate_unlabeled_covariate_shift_weights(
        cal_df[cov_cols].to_numpy(dtype=np.float64),
        ext_df[cov_cols].to_numpy(dtype=np.float64),
    )

    def run_intervisit_conformal(a1_fn, a1_fp, a2_fn, a2_fp, weights=None, cost_weight=0.08):
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25)
        ctrl.fit_stage("T0_full", y_ca, ca_p0, pk_ca["unc_t0"], shift_weights=weights, alpha_fn_override=a1_fn, alpha_fp_override=a1_fp)
        ctrl.fit_stage("T1_full", y_ca, ca_p1, pk_ca["unc_t1"], shift_weights=weights, alpha_fn_override=a2_fn, alpha_fp_override=a2_fp)
        pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=cost_weight)
        decs = []
        for i in range(len(y_ex)):
            decs.append(
                pol.decide_patient(
                    stage_probs={"T0_full": float(ex_p0[i]), "T1_full": float(ex_p1[i])},
                    stage_uncs={"T0_full": float(pk_ex["unc_t0"][i]), "T1_full": float(pk_ex["unc_t1"][i])},
                    stage_voi={"T1_full": float(pk_ex["voi_t0_to_t1"][i]) + 0.05},
                    visit_order=["T0", "T1"],
                    any_data_observed=True,
                )
            )
        return evaluate_stopping_decisions(y_ex, decs, "T0_full", "T1_full")

    # P0 Fixed Entropy on inter-visit T0 -> T1
    h0_ca, h1_ca = binary_entropy(ca_p0), binary_entropy(ca_p1)
    th0, th1 = float(np.percentile(h0_ca, 30)), float(np.percentile(h1_ca, 65))
    h0_ex, h1_ex = binary_entropy(ex_p0), binary_entropy(ex_p1)
    p0_decs = []
    for i in range(len(y_ex)):
        if h0_ex[i] <= th0:
            p0_decs.append({"stopped_stage": "T0_full", "predicted_pcr": int(ex_p0[i] >= 0.5), "abstained": False, "total_proxy_cost": 1.15})
        elif h1_ex[i] <= th1:
            p0_decs.append({"stopped_stage": "T1_full", "predicted_pcr": int(ex_p1[i] >= 0.5), "abstained": False, "total_proxy_cost": 1.55})
        else:
            p0_decs.append({"stopped_stage": "T1_full", "predicted_pcr": None, "abstained": True, "total_proxy_cost": 1.55})

    stopping_policies = {
        "P0_Fixed_Entropy_Threshold": evaluate_stopping_decisions(y_ex, p0_decs, "T0_full", "T1_full"),
        "P1_Naive_Conformal_NoAlphaSpending": run_intervisit_conformal(0.12, 0.15, 0.12, 0.15, weights=None),
        "P2_COINS_EqualSplit_Conformal": run_intervisit_conformal(0.06, 0.075, 0.06, 0.075, weights=None),
        "P3_PK_STOP_AlphaSpending_ZeroShot": run_intervisit_conformal(0.04, 0.05, 0.08, 0.10, weights=None),
        "P4_PK_STOP_ShiftWeighted_Unlabeled": run_intervisit_conformal(0.04, 0.05, 0.08, 0.10, weights=w_cal),
    }

    # Cost-weight lambda Pareto sweep on P3 Zero-Shot (shows crisp Early-Stop T0 vs Defer-to-T1 frontier!)
    pareto_p3 = []
    for lam in (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.60, 1.0):
        res_l = run_intervisit_conformal(0.04, 0.05, 0.08, 0.10, weights=None, cost_weight=lam)
        pareto_p3.append({"lambda_cost": lam, **res_l})

    # Subgroup AUROCs on External Longitudinal I-SPY1
    subgroups = {}
    for col, label in (("TripleNeg", "TNBC"), ("HER2pos", "HER2+"), ("HRposHER2neg", "HR+/HER2-")):
        idx = np.where(ext_df[col].fillna(0).to_numpy() == 1)[0]
        if len(idx) >= 8 and len(np.unique(y_ex[idx])) == 2:
            subgroups[label] = {
                "n": int(len(idx)),
                "pcr_n": int(y_ex[idx].sum()),
                "B01_Clinical_AUROC": round(float(roc_auc_score(y_ex[idx], p0_ex[idx])), 4),
                "B02_FTV_Delta_AUROC": round(float(roc_auc_score(y_ex[idx], p1_ex[idx])), 4),
                "B03_Raw_GRU_AUROC": round(float(roc_auc_score(y_ex[idx], p_gru_ex[idx])), 4),
                "PK_STOP_T1_AUROC": round(float(roc_auc_score(y_ex[idx], ex_p1[idx])), 4),
            }

    report = {
        "protocol": "ONE-SHOT LOCKED CROSS-TRIAL LONGITUDINAL EXTERNAL VALIDATION (Train I-SPY2 T0->T1 -> Locked External I-SPY1 T1->T2)",
        "frozen_ensemble_sha256": h_sha.hexdigest(),
        "n_ispy2_dev": {"train": len(train_df), "val": len(val_df), "calibration": len(cal_df)},
        "n_external_ispy1_longitudinal": int(len(ext_df)),
        "external_pcr_count": int(y_ex.sum()),
        "external_pcr_rate": round(float(y_ex.mean()), 4),
        "external_median_delta_t_days": round(float(ext_df["delta_t_days"].median()), 1),
        "temperatures": {"T0": round(t0_temp, 4), "T1": round(t1_temp, 4), "GRU": round(t_gru, 4)},
        "models_external_ispy1_longitudinal": {
            "B01_Clinical_T0": summarize_predictions(y_ex, p0_ex, binary_entropy(p0_ex)),
            "B02_FTV_Delta_Clinical": summarize_predictions(y_ex, p1_ex, binary_entropy(p1_ex)),
            "B03_Raw_Longitudinal_GRU": summarize_predictions(y_ex, p_gru_ex, binary_entropy(p_gru_ex)),
            "PK_STOP_Stage1_T0_Only": summarize_predictions(y_ex, ex_p0, pk_ex["unc_t0"]),
            "PK_STOP_Unified_T0_to_T1": summarize_predictions(y_ex, ex_p1, pk_ex["unc_t1"]),
        },
        "paired_bootstrap_comparisons_2000": {
            "PK_STOP_T1_vs_B01_Clinical": paired_bootstrap_auroc_ci(y_ex, ex_p1, p0_ex, n_bootstrap=2000),
            "PK_STOP_T1_vs_B02_FTV_Delta": paired_bootstrap_auroc_ci(y_ex, ex_p1, p1_ex, n_bootstrap=2000),
            "PK_STOP_T1_vs_B03_Raw_GRU": paired_bootstrap_auroc_ci(y_ex, ex_p1, p_gru_ex, n_bootstrap=2000),
            "PK_STOP_T1_vs_PK_STOP_T0": paired_bootstrap_auroc_ci(y_ex, ex_p1, ex_p0, n_bootstrap=2000),
        },
        "subgroups_external_ispy1_longitudinal": subgroups,
        "unlabeled_shift_diagnostics": {
            "n_cal": int(len(w_cal)),
            "ess": round(ess, 1),
            "weight_min_max": [round(float(w_cal.min()), 3), round(float(w_cal.max()), 3)],
        },
        "intervisit_stopping_policies": stopping_policies,
        "intervisit_lambda_pareto_p3": pareto_p3,
        "elapsed_sec": round(time.perf_counter() - t0_all, 1),
    }

    out = root / "reports" / "g5_locked_external_ispy1_longitudinal_final.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== LOCKED EXTERNAL I-SPY1 LONGITUDINAL (T1->T2) RESULTS ===")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
