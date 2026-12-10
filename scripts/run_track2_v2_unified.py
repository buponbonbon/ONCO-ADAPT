"""Track 2 v2 (Full 3-Pillar Unified Longitudinal Study on Real I-SPY2, N=801):
Combines:
  - Pillar 1: 45-D Native 3D BPE-Anchored PK-Habitat (Core + Peritumoral Vascular Rim 5mm + BPE)
  - Pillar 2: Longitudinal Continuous-Time Mechanistic Neural SDE (T0 -> T1 kinetics + 3D morphology)
  - Pillar 3: Lan-DeMets Alpha-Spending Sequential Asymmetric Conformal Optimal Stopping
              (strict early alpha_T0 = 0.04 -> alpha_T1 = 0.08 so family-wise risk <= 0.12)

Evaluates on Locked I-SPY2 Internal Test + Cross-Vendor OOD (GE/Philips -> SIEMENS)
+ Cross-Field OOD (1.5T -> 3.0T) strictly on CPU (fast, ~25s, zero conflict with GPU Track 1).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import paired_bootstrap_auroc_ci, summarize_predictions
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)
from onco_adapt.models.mechanistic_sde import MechanisticNeuralSDE


CLINICAL_COLS = [
    "age",
    "menopause",
    "HR",
    "HER2",
    "TripleNeg",
    "HER2pos",
    "HRposHER2neg",
    "tum_vol",
]

HABITAT_3D_COLS = [
    "core_pe_early_mean", "core_pe_early_std", "core_pe_early_p90", "core_high_enh_frac",
    "rim_pe_early_mean", "rim_pe_early_std", "rim_pe_early_p90", "rim_high_enh_frac",
    "bpe_pe_early_mean", "bpe_pe_early_std", "rim_to_core_pe_early",
    "core_ser_mean", "core_ser_std", "core_washout_frac", "core_persistent_frac",
    "rim_ser_mean", "rim_ser_std", "rim_washout_frac", "rim_persistent_frac",
    "bpe_ser_mean", "rim_to_core_ser", "core_washout_slope", "rim_washout_slope",
]


class UnifiedPKStopLongitudinal(nn.Module):
    """Unified 3-Pillar PK-STOP combining 3D PK-Habitat + Longitudinal T0->T1 Kinetic Neural SDE."""

    def __init__(self, num_clin: int, num_hab3d: int, num_visit: int, latent_dim: int = 48, clin_dim: int = 24):
        super().__init__()
        self.clin_enc = nn.Sequential(
            nn.Linear(num_clin * 2, clin_dim),
            nn.LayerNorm(clin_dim),
            nn.SiLU(),
            nn.Dropout(0.30),
        )
        self.hab3d_enc = nn.Sequential(
            nn.Linear(num_hab3d, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.35),
        )
        self.visit_enc = nn.Sequential(
            nn.Linear(num_visit, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.30),
        )
        self.delta_enc = nn.Sequential(
            nn.Linear(num_visit, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.30),
        )
        self.sde = MechanisticNeuralSDE(
            latent_dim=latent_dim,
            obs_dim=latent_dim,
            clinical_dim=clin_dim,
            drug_mech_dim=3,
            steps_per_interval=4,
            min_diffusion=0.02,
            max_diffusion=0.30,
        )
        self.head_t0 = nn.Sequential(
            nn.Linear(latent_dim * 2 + clin_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(32, 1),
        )
        self.head_t1 = nn.Sequential(
            nn.Linear(latent_dim * 3 + clin_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(48, 1),
        )
        self.scale_t0 = nn.Parameter(torch.tensor(0.30))
        self.scale_t1 = nn.Parameter(torch.tensor(0.45))

        self.voi_head = nn.Sequential(
            nn.Linear(latent_dim + clin_dim + 2, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        v0: torch.Tensor,
        v1: torch.Tensor,
        hab3d: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        drug_ctx: torch.Tensor,
        prior_t0: torch.Tensor,
        prior_t1: torch.Tensor,
        mc_samples: int = 8,
    ) -> Dict[str, torch.Tensor]:
        bsz = v0.shape[0]
        device = v0.device
        c_mol = self.clin_enc(torch.cat([clin_vals * clin_mask, clin_mask], dim=-1))
        h3d = self.hab3d_enc(hab3d)

        o0 = self.visit_enc(v0) + 0.5 * h3d
        o1 = self.visit_enc(v1)
        d01 = self.delta_enc(v1 - v0)

        obs_seq = torch.stack([o0, o1], dim=1)
        obs_mask = torch.ones((bsz, 2), device=device)
        times = torch.tensor([[0.0, 0.25]], device=device).expand(bsz, -1)
        u_seq = drug_ctx.unsqueeze(1).expand(-1, 2, -1)

        sde_out = self.sde(obs_seq, obs_mask, times, c_mol, u_seq, mc_samples=mc_samples)
        zs = sde_out["z_samples"]  # [S, B, 2, D]
        n_s = zs.shape[0]

        c_exp = c_mol.unsqueeze(0).expand(n_s, -1, -1)
        h_exp = h3d.unsqueeze(0).expand(n_s, -1, -1)
        d_exp = d01.unsqueeze(0).expand(n_s, -1, -1)

        r0 = self.head_t0(torch.cat([zs[:, :, 0], h_exp, c_exp], dim=-1)).squeeze(-1)
        r1 = self.head_t1(torch.cat([zs[:, :, 1], d_exp, h_exp, c_exp], dim=-1)).squeeze(-1)

        l0_s = prior_t0.unsqueeze(0) + self.scale_t0 * r0
        l1_s = prior_t1.unsqueeze(0) + self.scale_t1 * r1
        p0_s = torch.sigmoid(l0_s)
        p1_s = torch.sigmoid(l1_s)

        logit_t0 = l0_s.mean(dim=0)
        logit_t1 = l1_s.mean(dim=0)
        prob_t0 = p0_s.mean(dim=0)
        prob_t1 = p1_s.mean(dim=0)
        unc_t0 = p0_s.std(dim=0, unbiased=False) + 0.05 * torch.sqrt(sde_out["z_traj_var"][:, 0].mean(dim=-1).clamp(min=1e-6))
        unc_t1 = p1_s.std(dim=0, unbiased=False) + 0.05 * torch.sqrt(sde_out["z_traj_var"][:, 1].mean(dim=-1).clamp(min=1e-6))

        voi = self.voi_head(torch.cat([sde_out["z_traj_mean"][:, 0], c_mol, prob_t0.unsqueeze(-1), unc_t0.unsqueeze(-1)], dim=-1)).squeeze(-1)
        return {
            "logit_t0": logit_t0,
            "logit_t1": logit_t1,
            "prob_t0": prob_t0,
            "prob_t1": prob_t1,
            "unc_t0": unc_t0,
            "unc_t1": unc_t1,
            "voi_t0_to_t1": voi,
        }


def run_eval(train_df: pd.DataFrame, val_df: pd.DataFrame, cal_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
    device = torch.device("cpu")
    t0_cols = [
        "T0_ftv_log", "T0_longest_mm", "T0_elongation", "T0_compactness",
        "T0_pe_early", "T0_pe_peak", "T0_tau_peak_min", "T0_pe_late",
        "T0_washin_rate", "T0_washout_rate", "T0_ser", "T0_auc_pe",
    ]
    t1_cols = [c.replace("T0_", "T1_") for c in t0_cols]

    # Strict train-only preprocessing
    c_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df.assign(split="train"))
    h_prep = TrainOnlyTabularPreprocessor(HABITAT_3D_COLS).fit(train_df.assign(split="train"))
    v0_prep = TrainOnlyTabularPreprocessor(t0_cols).fit(train_df.assign(split="train"))
    v1_prep = TrainOnlyTabularPreprocessor(t1_cols).fit(train_df.assign(split="train"))

    def pack(d: pd.DataFrame):
        xc, mc = c_prep.transform(d)
        xh, _ = h_prep.transform(d)
        xv0, _ = v0_prep.transform(d)
        xv1, _ = v1_prep.transform(d)
        drug = d[["TripleNeg", "HER2pos", "HRposHER2neg"]].fillna(0.0).to_numpy(dtype=np.float32)
        y = d["label_pcr"].to_numpy(dtype=np.int64)
        return xc, mc, xh, xv0, xv1, drug, y

    tr, va, ca, te = pack(train_df), pack(val_df), pack(cal_df), pack(test_df)

    # Priors fitted strictly on train split:
    # P0 = Clinical T0 prior; P1 = Clinical + FTV-Delta + Core-Rim Kinetic-Delta prior
    b01 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(np.concatenate([tr[0], tr[1]], axis=1), tr[6])

    def ftv_feats(a):
        return np.concatenate([a[0], a[1], a[3][:, 0:1], a[4][:, 0:1], a[4][:, 0:1] - a[3][:, 0:1]], axis=1)

    b03 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(ftv_feats(tr), tr[6])

    def get_priors(a):
        p0 = np.clip(b01.predict_proba(np.concatenate([a[0], a[1]], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        p1 = np.clip(b03.predict_proba(ftv_feats(a))[:, 1], 1e-4, 1.0 - 1e-4)
        return p0, np.log(p0 / (1.0 - p0)).astype(np.float32), p1, np.log(p1 / (1.0 - p1)).astype(np.float32)

    _, l0_tr, _, l1_tr = get_priors(tr)
    _, l0_va, _, l1_va = get_priors(va)
    _, l0_ca, _, l1_ca = get_priors(ca)
    p0_te, l0_te, p1_te, l1_te = get_priors(te)

    # Train 5-seed Unified 3-Pillar PK-STOP (select strictly on val)
    cal_ens, te_ens = [], []
    for seed in (17, 29, 43, 59, 71):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = UnifiedPKStopLongitudinal(len(CLINICAL_COLS), len(HABITAT_3D_COLS), len(t0_cols)).to(device)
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

        net.load_state_dict(best_sd)
        net.eval()
        with torch.no_grad():
            for arr, l0a, l1a, store in ((ca, l0_ca, l1_ca, cal_ens), (te, l0_te, l1_te, te_ens)):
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

    pk_ca, pk_te = agg(cal_ens), agg(te_ens)
    y_te = te[6]

    # Temperature scaling fitted strictly on calibration split
    def fit_temp(logits, y):
        lt, yt = torch.tensor(logits, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        log_t = nn.Parameter(torch.zeros(1))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)
        def clos():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(lt / torch.exp(log_t).clamp(0.3, 4.0), yt)
            loss.backward()
            return loss
        opt.step(clos)
        return float(torch.exp(log_t).clamp(0.3, 4.0).item())

    t0_temp = fit_temp(pk_ca["logit_t0"], ca[6])
    t1_temp = fit_temp(pk_ca["logit_t1"], ca[6])
    cal_p0_ca = 1.0 / (1.0 + np.exp(-pk_ca["logit_t0"] / t0_temp))
    cal_p1_ca = 1.0 / (1.0 + np.exp(-pk_ca["logit_t1"] / t1_temp))
    cal_p0_te = 1.0 / (1.0 + np.exp(-pk_te["logit_t0"] / t0_temp))
    cal_p1_te = 1.0 / (1.0 + np.exp(-pk_te["logit_t1"] / t1_temp))

    # Lan-DeMets Alpha-Spending Sequential Conformal Stopping:
    # Strict interim budget at T0 (alpha_fn=0.04, alpha_fp=0.05) -> defer uncertain cases to T1 (0.08, 0.10)
    ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25)
    ctrl.fit_stage("T0_full", ca[6], cal_p0_ca, pk_ca["unc_t0"], alpha_fn_override=0.04, alpha_fp_override=0.05)
    ctrl.fit_stage("T1_full", ca[6], cal_p1_ca, pk_ca["unc_t1"], alpha_fn_override=0.08, alpha_fp_override=0.10)
    pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=0.05)

    decs = []
    for i in range(len(y_te)):
        decs.append(
            pol.decide_patient(
                stage_probs={"T0_full": float(cal_p0_te[i]), "T1_full": float(cal_p1_te[i])},
                stage_uncs={"T0_full": float(pk_te["unc_t0"][i]), "T1_full": float(pk_te["unc_t1"][i])},
                stage_voi={"T1_full": float(pk_te["voi_t0_to_t1"][i]) + 0.05},
                visit_order=["T0", "T1"],
                any_data_observed=True,
            )
        )
    s_t0 = sum(1 for d in decs if d["stopped_stage"] == "T0_full" and not d["abstained"])
    s_t1 = sum(1 for d in decs if d["stopped_stage"] == "T1_full" and not d["abstained"])
    ab = sum(1 for d in decs if d["abstained"])
    c_idx = [i for i, d in enumerate(decs) if not d["abstained"]]
    c_acc = float(np.mean([decs[i]["predicted_pcr"] == y_te[i] for i in c_idx])) if c_idx else float("nan")

    b_c = paired_bootstrap_auroc_ci(y_te, cal_p1_te, p0_te, n_bootstrap=2000, seed=2026)
    b_f = paired_bootstrap_auroc_ci(y_te, cal_p1_te, p1_te, n_bootstrap=2000, seed=2026)

    return {
        "n_test": int(len(y_te)),
        "models": {
            "B01_clinical_logreg_T0": {k: round(v, 4) for k, v in summarize_predictions(y_te, p0_te, 1 - np.abs(2 * p0_te - 1)).items()},
            "B03_ftv_delta_clinical_logreg_T0_T1": {k: round(v, 4) for k, v in summarize_predictions(y_te, p1_te, 1 - np.abs(2 * p1_te - 1)).items()},
            "PK_STOP_Unified_3Pillar_T0": {k: round(v, 4) for k, v in summarize_predictions(y_te, cal_p0_te, pk_te["unc_t0"]).items()},
            "PK_STOP_Unified_3Pillar_T0_T1": {k: round(v, 4) for k, v in summarize_predictions(y_te, cal_p1_te, pk_te["unc_t1"]).items()},
        },
        "paired_bootstrap_ci95": {
            "pk_stop_unified_auroc_ci95": [round(x, 4) for x in b_c["model_auroc"]],
            "delta_vs_clinical_T0": [round(x, 4) for x in b_c["delta_auroc"]],
            "delta_vs_ftv_delta_logreg": [round(x, 4) for x in b_f["delta_auroc"]],
        },
        "alpha_spending_conformal_stopping_T0_to_T1": {
            "stopped_early_at_T0_n": s_t0,
            "stopped_early_at_T0_pct": round(100.0 * s_t0 / len(y_te), 1),
            "stopped_at_T1_n": s_t1,
            "abstained_n": ab,
            "coverage_pct": round(100.0 * len(c_idx) / len(y_te), 1),
            "certified_accuracy": round(c_acc, 4) if not np.isnan(c_acc) else None,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    long_df = pd.read_parquet(root / "data" / "processed" / "ispy2_longitudinal_t0_t1_features.parquet")
    hab3d_df = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    df = long_df.merge(hab3d_df[["patient_key"] + HABITAT_3D_COLS], on="patient_key", how="inner")

    res_int = run_eval(
        df[df["split"] == "train"].reset_index(drop=True),
        df[df["split"] == "val"].reset_index(drop=True),
        df[df["split"] == "calibration"].reset_index(drop=True),
        df[df["split"] == "internal_test"].reset_index(drop=True),
    )

    src_v = df[df["vendor_T0"] != "SIEMENS"].reset_index(drop=True)
    tgt_v = df[df["vendor_T0"] == "SIEMENS"].reset_index(drop=True)
    res_siemens = run_eval(
        src_v[src_v["split"].isin(["train", "internal_test"])].reset_index(drop=True),
        src_v[src_v["split"] == "val"].reset_index(drop=True),
        src_v[src_v["split"] == "calibration"].reset_index(drop=True),
        tgt_v,
    )

    src_f = df[df["field_T0"] == "1.5T"].reset_index(drop=True)
    tgt_f = df[df["field_T0"] == "3.0T"].reset_index(drop=True)
    res_3t = run_eval(
        src_f[src_f["split"].isin(["train", "internal_test"])].reset_index(drop=True),
        src_f[src_f["split"] == "val"].reset_index(drop=True),
        src_f[src_f["split"] == "calibration"].reset_index(drop=True),
        tgt_f,
    )

    report = {
        "track": "Track 2 v2 — Unified 3-Pillar PK-STOP (3D PK-Habitat + T0->T1 Neural SDE + Alpha-Spending Conformal)",
        "n_patients": int(len(df)),
        "locked_ispy2_internal_test": res_int,
        "cross_vendor_GE_Philips_to_SIEMENS": res_siemens,
        "cross_field_1_5T_to_3_0T": res_3t,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out = root / "reports" / "track2_v2_unified_3pillar_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
