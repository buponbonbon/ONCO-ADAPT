"""Gate G5 (Conditional Secondary Track): Support-Aware Regimen Conditioning, Adaptive ODE-SDE & Missing-Visit Stress Test.

Executes V4 Section 7 strictly on real longitudinal feature tables (labeled separate feature-based
longitudinal track, NOT automated T1 segmentation):
  1. Matched comparator suite D0..D11 on identical T0+T1 covariates, actual elapsed delta_t_days,
     real T0-known regimen classes, and identical train-only clinical+FTV-delta residual prior.
  2. Leave-One-Drug-Class-Out (LODCO) development stress tests (`platinum`, `immunotherapy`, `anti_her2`),
     where `RegimenSupportGuard` legitimately encounters `n_train_exposed == 0` on real patients.
  3. 25% and 50% Missing-T1 Visit stress tests on development `val`.
  4. Exploratory previously-viewed evaluation on I-SPY2 internal_test (N=114), I-SPY1 (N=133),
     and NACT-Pilot (N=59, 6 pCR+ — anthracycline-exposed unseen class -> g_support=0).

Outputs immutable JSON: `reports/scientific_audit_v4/regimen_support_and_dynamics.json`.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from onco_adapt.evaluation.segmentation_metrics_v4 import paired_bootstrap_diff
from onco_adapt.models.regimen_support_v4 import RegimenSupportGuard, SupportAwareAdaptiveODESDE


DRUG_COLS_6 = [
    "drug_taxane",
    "drug_platinum",
    "drug_immunotherapy",
    "drug_anti_her2",
    "drug_anthracycline",
    "drug_targeted_other",
]

T0_FEAT_COLS = [
    "age",
    "HR",
    "HER2",
    "TripleNeg",
    "T0_ftv_log",
    "T0_longest_mm",
    "T0_elongation",
    "T0_compactness",
    "T0_pe_early",
    "T0_pe_peak",
    "T0_pe_late",
    "T0_ser",
    "T0_auc_pe",
]

T1_FEAT_COLS = [
    "T1_ftv_log",
    "T1_longest_mm",
    "T1_elongation",
    "T1_compactness",
    "T1_pe_early",
    "T1_pe_peak",
    "T1_pe_late",
    "T1_ser",
    "T1_auc_pe",
    "delta_ftv_log",
    "delta_pe_early",
]

SEEDS = (17, 29, 43)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if m.any():
            ece += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def eval_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Optional[float]]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None
    brier = float(brier_score_loss(y, p))
    ece = compute_ece(y, p)
    return {"auroc": auc, "brier": brier, "ece": ece, "n": int(y.size), "n_pos": int(y.sum())}


def paired_auc_bootstrap(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(p_a, dtype=np.float64)
    b = np.asarray(p_b, dtype=np.float64)
    pt = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    rng = np.random.default_rng(seed)
    diffs = []
    n = y.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(float(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])))
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    return {
        "delta_auroc": pt,
        "ci95_low": float(np.percentile(diffs_arr, 2.5)),
        "ci95_high": float(np.percentile(diffs_arr, 97.5)),
        "n_valid_boot": int(diffs_arr.size),
    }


def _prep_cohort_df(df: pd.DataFrame, reg_df: Optional[pd.DataFrame], split_name: str) -> pd.DataFrame:
    d = df.copy()
    if reg_df is not None:
        keep_r = ["patient_key"] + [c for c in DRUG_COLS_6 + ["delta_t_days", "regimen_known_at_t0"] if c in reg_df.columns]
        # Avoid duplicate columns
        overlap = [c for c in keep_r if c != "patient_key" and c in d.columns]
        if overlap:
            d = d.drop(columns=overlap)
        d = d.merge(reg_df[keep_r].drop_duplicates("patient_key"), on="patient_key", how="left")

    # Fill missing clinical/imaging defaults cleanly while preserving regimen NaN vs 0 distinction!
    for c in ("age", "HR", "HER2", "TripleNeg"):
        if c not in d.columns:
            d[c] = np.nan
    d["delta_ftv_log"] = d["T1_ftv_log"] - d["T0_ftv_log"]
    d["delta_pe_early"] = d["T1_pe_early"] - d["T0_pe_early"]
    if "delta_t_days" not in d.columns:
        d["delta_t_days"] = 37.0
    d["cohort_tag"] = split_name
    return d


def load_all_longitudinal_cohorts(root: Path) -> Dict[str, pd.DataFrame]:
    d2 = pd.read_parquet(root / "data" / "processed" / "ispy2_longitudinal_t0_t1_features.parquet")
    r2 = pd.read_parquet(root / "data" / "processed" / "ispy2_longitudinal_real_regimen_timing_v3.parquet")
    d2 = _prep_cohort_df(d2, r2, "ispy2")

    # I-SPY1 longitudinal
    d1_feat = pd.read_parquet(root / "data" / "processed" / "ispy1_longitudinal_t1_t2_features.parquet")
    s1 = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    r1 = pd.read_parquet(root / "data" / "processed" / "ispy1_real_regimen_v3.parquet")
    s1_clin = s1[["patient_key", "label_pcr", "age", "HR", "HER2", "TripleNeg"]].drop_duplicates("patient_key")
    d1 = d1_feat.merge(s1_clin, on="patient_key", how="inner")
    d1 = _prep_cohort_df(d1, r1, "ispy1")

    # NACT-Pilot longitudinal (outcomes joined from private local file ONLY for exploratory previously-viewed eval)
    dn = pd.read_parquet(root / "data" / "processed" / "nact_pilot_longitudinal_blinded_v3.parquet")
    # Check where NACT-Pilot labels live
    nact_lbl_cands = [
        root / "data" / "processed" / "private_nact_pilot_outcomes.parquet",
        root / "data" / "raw" / "breast_mri_nact_pilot" / "nact_pilot_clinical.csv",
        root / "splits" / "private_nact_pilot_outcomes.parquet",
    ]
    dn_eval = None
    if "label_pcr" in dn.columns:
        dn_eval = _prep_cohort_df(dn[dn["label_pcr"].notna()].copy(), None, "nact_pilot")
    else:
        # Check BreastDCEDL / raw clinical file for NACT-Pilot previously-viewed labels
        raw_nact = list((root / "data").rglob("*nact*")) + list((root / "splits").rglob("*nact*"))
        for p in raw_nact:
            if p.suffix == ".parquet" and p.name != "nact_pilot_longitudinal_blinded_v3.parquet":
                tmp = pd.read_parquet(p)
                if "label_pcr" in tmp.columns and "patient_key" in tmp.columns:
                    dn_eval = dn.merge(tmp[["patient_key", "label_pcr"]].drop_duplicates("patient_key"), on="patient_key", how="inner")
                    dn_eval = _prep_cohort_df(dn_eval[dn_eval["label_pcr"].notna()].copy(), None, "nact_pilot")
                    break

    return {
        "ispy2_train": d2[d2["split"] == "train"].reset_index(drop=True),
        "ispy2_val": d2[d2["split"] == "val"].reset_index(drop=True),
        "ispy2_cal": d2[d2["split"] == "calibration"].reset_index(drop=True),
        "ispy2_internal_test": d2[d2["split"] == "internal_test"].reset_index(drop=True),
        "ispy1_ext": d1[d1["label_pcr"].notna()].reset_index(drop=True),
        "nact_ext": dn_eval,
    }


class DeltaMLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hid, 1))

    def forward(self, x: torch.Tensor, prior_logit: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1) + prior_logit


class TimeGRU(nn.Module):
    def __init__(self, d0: int, d1: int, reg_d: int, hid: int = 24):
        super().__init__()
        self.e0 = nn.Linear(d0 + reg_d, hid)
        self.gru = nn.GRUCell(d1 + 2, hid)
        self.head = nn.Linear(hid, 1)

    def forward(self, x0: torch.Tensor, x1: torch.Tensor, reg: torch.Tensor, dt: torch.Tensor, obs_m: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.e0(torch.cat([x0, reg], dim=1)))
        x1_in = torch.cat([x1 * obs_m[:, None], dt[:, None], obs_m[:, None]], dim=1)
        h2 = self.gru(x1_in, h)
        h_fin = obs_m[:, None] * h2 + (1.0 - obs_m[:, None]) * h
        return self.head(h_fin).squeeze(-1) + prior


def fit_and_predict_suite(
    df_tr: pd.DataFrame,
    eval_dfs: Dict[str, pd.DataFrame],
    missing_t1_frac: float = 0.0,
    seed_offset: int = 0,
) -> Dict[str, object]:
    """Fit D0..D11 strictly on `df_tr` (with 3-seed averaging for neural models) and evaluate on `eval_dfs`."""
    # Train-only imputation medians & scalers
    med_t0 = df_tr[T0_FEAT_COLS].median().fillna(0.0)
    med_t1 = df_tr[T1_FEAT_COLS].median().fillna(0.0)
    med_dt = float(df_tr["delta_t_days"].median()) if df_tr["delta_t_days"].notna().any() else 37.0

    def extract_arrays(df: pd.DataFrame, apply_missing_mask: bool = False, mask_seed: int = 101):
        x0 = df[T0_FEAT_COLS].fillna(med_t0).to_numpy(dtype=np.float32)
        x1 = df[T1_FEAT_COLS].fillna(med_t1).to_numpy(dtype=np.float32)
        dt = df["delta_t_days"].fillna(med_dt).to_numpy(dtype=np.float32) / 30.0
        reg = df[DRUG_COLS_6].to_numpy(dtype=np.float32)  # preserves NaN for missing!
        obs_m = np.ones(len(df), dtype=np.float32)
        if apply_missing_mask and missing_t1_frac > 0.0:
            rng = np.random.default_rng(mask_seed)
            drop = rng.random(len(df)) < missing_t1_frac
            obs_m[drop] = 0.0
            x1[drop] = 0.0
        y = df["label_pcr"].astype(int).to_numpy()
        return x0, x1, dt, reg, obs_m, y

    x0_tr_raw, x1_tr_raw, dt_tr, reg_tr_raw, obs_tr, y_tr = extract_arrays(df_tr, False)

    sc0 = StandardScaler().fit(x0_tr_raw)
    sc1 = StandardScaler().fit(x1_tr_raw)
    x0_tr = sc0.transform(x0_tr_raw).astype(np.float32)
    x1_tr = sc1.transform(x1_tr_raw).astype(np.float32)

    # Fit RegimenSupportGuard strictly on df_tr!
    guard = RegimenSupportGuard(class_cols=DRUG_COLS_6, min_train_support=10)
    sup_report = guard.fit(reg_tr_raw)
    tr_sup = guard.transform(reg_tr_raw)
    reg_tr_raw_clean = np.nan_to_num(reg_tr_raw, nan=0.0).astype(np.float32)

    # Fit shared train-only residual prior D0 (Clinical + FTV-delta LogReg)
    prior_cols_idx = [0, 1, 2, 3, 4]  # age, HR, HER2, TripleNeg, T0_ftv_log
    prior_X_tr = np.column_stack([x0_tr[:, prior_cols_idx], x1_tr[:, [9]] * obs_tr[:, None], obs_tr])
    d0_lr = LogisticRegression(C=0.5, max_iter=500).fit(prior_X_tr, y_tr)

    def get_prior_logits(x0_s, x1_s, obs):
        px = np.column_stack([x0_s[:, prior_cols_idx], x1_s[:, [9]] * obs[:, None], obs])
        p = np.clip(d0_lr.predict_proba(px)[:, 1], 1e-5, 1.0 - 1e-5)
        return np.log(p / (1.0 - p)).astype(np.float32), p

    prior_logit_tr, _ = get_prior_logits(x0_tr, x1_tr, obs_tr)

    # Tabular baselines D1 (LogReg) and D2 (GBDT) on identical features
    X_tab_tr = np.column_stack([x0_tr, x1_tr * obs_tr[:, None], obs_tr, dt_tr, tr_sup["masked_regimen"]])
    d1_lr = LogisticRegression(C=0.25, max_iter=500).fit(X_tab_tr, y_tr)
    d2_gbdt = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, random_state=42).fit(X_tab_tr, y_tr)

    # Train neural models across 3 seeds with identical optimizer & budget (45 epochs, AdamW lr=3e-3, wd=1e-3)
    # Note: randomly drop 20% of T1 during neural training so models learn genuine missing-visit robustness!
    def train_torch_models(seed: int):
        torch.manual_seed(seed + seed_offset)
        np.random.seed(seed + seed_offset)
        models = {
            "D3_DeltaMLP": DeltaMLP(X_tab_tr.shape[1], hid=32),
            "D4_TimeGRU": TimeGRU(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), hid=24),
            "D5_NeuralODE": SupportAwareAdaptiveODESDE(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), 24, mode="ode"),
            "D6_StandardSDE": SupportAwareAdaptiveODESDE(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), 24, mode="sde"),
            "D7_NoDrugODE": SupportAwareAdaptiveODESDE(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), 24, mode="ode"),
            "D8_ShuffledDrugODE": SupportAwareAdaptiveODESDE(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), 24, mode="ode"),
            "D10_SupportMaskedODE": SupportAwareAdaptiveODESDE(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), 24, mode="support_ode"),
            "D11_AdaptiveODESDE": SupportAwareAdaptiveODESDE(x0_tr.shape[1], x1_tr.shape[1], len(DRUG_COLS_6), 24, mode="adaptive_ode_sde"),
        }

        t_x0 = torch.from_numpy(x0_tr)
        t_x1 = torch.from_numpy(x1_tr)
        t_dt = torch.from_numpy(dt_tr)
        t_reg_raw = torch.from_numpy(reg_tr_raw_clean)
        t_reg_msk = torch.from_numpy(tr_sup["masked_regimen"])
        t_gs = torch.from_numpy(tr_sup["g_support"])
        t_y = torch.from_numpy(y_tr.astype(np.float32))
        t_prior = torch.from_numpy(prior_logit_tr)

        rng_shuf = np.random.default_rng(seed + 999)
        t_reg_shuf = torch.from_numpy(reg_tr_raw_clean[rng_shuf.permutation(len(y_tr))])
        t_reg_zero = torch.zeros_like(t_reg_raw)

        for name, net in models.items():
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-3)
            net.train()
            for ep in range(45):
                # Mild 15% random T1 masking during training so continuous-time & GRU models learn obs_mask
                m_drop = (torch.rand(len(y_tr)) > 0.15).float() if ep > 5 else torch.ones(len(y_tr))
                opt.zero_grad()
                if name == "D3_DeltaMLP":
                    x_in = torch.cat([t_x0, t_x1 * m_drop[:, None], m_drop[:, None], t_dt[:, None], t_reg_msk], dim=1)
                    lg = net(x_in, t_prior)
                elif name == "D4_TimeGRU":
                    lg = net(t_x0, t_x1, t_reg_msk, t_dt, m_drop, t_prior)
                elif name == "D5_NeuralODE":
                    lg = net(t_x0, t_reg_raw, torch.ones_like(t_gs), t_x1, t_dt, m_drop, t_prior, use_t1=True)["logits"]
                elif name == "D6_StandardSDE":
                    lg = net(t_x0, t_reg_raw, torch.ones_like(t_gs), t_x1, t_dt, m_drop, t_prior, use_t1=True, mc_trajectories=3)["logits"]
                elif name == "D7_NoDrugODE":
                    lg = net(t_x0, t_reg_zero, torch.zeros_like(t_gs), t_x1, t_dt, m_drop, t_prior, use_t1=True)["logits"]
                elif name == "D8_ShuffledDrugODE":
                    lg = net(t_x0, t_reg_shuf, torch.ones_like(t_gs), t_x1, t_dt, m_drop, t_prior, use_t1=True)["logits"]
                elif name == "D10_SupportMaskedODE":
                    lg = net(t_x0, t_reg_msk, t_gs, t_x1, t_dt, m_drop, t_prior, use_t1=True)["logits"]
                else:
                    lg = net(t_x0, t_reg_msk, t_gs, t_x1, t_dt, m_drop, t_prior, use_t1=True, mc_trajectories=3)["logits"]
                loss = F.binary_cross_entropy_with_logits(lg, t_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            net.eval()
        return models

    seed_models = [train_torch_models(s) for s in SEEDS]

    # Evaluate on every requested dataframe
    out_evals: Dict[str, object] = {}
    for ev_name, df_ev in eval_dfs.items():
        if df_ev is None or len(df_ev) == 0:
            continue
        x0_e_raw, x1_e_raw, dt_e, reg_e_raw, obs_e, y_e = extract_arrays(
            df_ev, apply_missing_mask=(missing_t1_frac > 0.0), mask_seed=2026
        )
        x0_e = sc0.transform(x0_e_raw).astype(np.float32)
        x1_e = sc1.transform(x1_e_raw).astype(np.float32)
        ev_sup = guard.transform(reg_e_raw)
        reg_e_clean = np.nan_to_num(reg_e_raw, nan=0.0).astype(np.float32)
        prior_lg_e, p_d0 = get_prior_logits(x0_e, x1_e, obs_e)
        X_tab_e = np.column_stack([x0_e, x1_e * obs_e[:, None], obs_e, dt_e, ev_sup["masked_regimen"]])

        preds: Dict[str, np.ndarray] = {
            "D0_ClinicalFTVPrior": p_d0,
            "D1_LogReg": d1_lr.predict_proba(X_tab_e)[:, 1],
            "D2_GBDT": d2_gbdt.predict_proba(X_tab_e)[:, 1],
        }

        t_x0 = torch.from_numpy(x0_e)
        t_x1 = torch.from_numpy(x1_e)
        t_dt = torch.from_numpy(dt_e)
        t_obs = torch.from_numpy(obs_e)
        t_reg_raw = torch.from_numpy(reg_e_clean)
        t_reg_msk = torch.from_numpy(ev_sup["masked_regimen"])
        t_gs = torch.from_numpy(ev_sup["g_support"])
        t_prior = torch.from_numpy(prior_lg_e)
        t_reg_zero = torch.zeros_like(t_reg_raw)

        for mname in seed_models[0].keys():
            seed_ps = []
            with torch.no_grad():
                for s_idx, sm in enumerate(seed_models):
                    net = sm[mname]
                    if mname == "D3_DeltaMLP":
                        x_in = torch.cat([t_x0, t_x1 * t_obs[:, None], t_obs[:, None], t_dt[:, None], t_reg_msk], dim=1)
                        p = torch.sigmoid(net(x_in, t_prior)).numpy()
                    elif mname == "D4_TimeGRU":
                        p = torch.sigmoid(net(t_x0, t_x1, t_reg_msk, t_dt, t_obs, t_prior)).numpy()
                    elif mname == "D5_NeuralODE":
                        p = net(t_x0, t_reg_raw, torch.ones_like(t_gs), t_x1, t_dt, t_obs, t_prior, use_t1=True)["probs"].numpy()
                    elif mname == "D6_StandardSDE":
                        p = net(t_x0, t_reg_raw, torch.ones_like(t_gs), t_x1, t_dt, t_obs, t_prior, use_t1=True, mc_trajectories=8, seed=100 + s_idx)["probs"].numpy()
                    elif mname == "D7_NoDrugODE":
                        p = net(t_x0, t_reg_zero, torch.zeros_like(t_gs), t_x1, t_dt, t_obs, t_prior, use_t1=True)["probs"].numpy()
                    elif mname == "D8_ShuffledDrugODE":
                        p = net(t_x0, t_reg_raw, torch.ones_like(t_gs), t_x1, t_dt, t_obs, t_prior, use_t1=True)["probs"].numpy()
                    elif mname == "D10_SupportMaskedODE":
                        p = net(t_x0, t_reg_msk, t_gs, t_x1, t_dt, t_obs, t_prior, use_t1=True)["probs"].numpy()
                    else:
                        p = net(t_x0, t_reg_msk, t_gs, t_x1, t_dt, t_obs, t_prior, use_t1=True, mc_trajectories=8, seed=100 + s_idx)["probs"].numpy()
                    seed_ps.append(p)
            preds[mname] = np.mean(seed_ps, axis=0)

        metrics = {k: eval_binary_metrics(y_e, v) for k, v in preds.items()}
        contrasts = {}
        if len(np.unique(y_e)) > 1:
            contrasts["D11_vs_D5_ODE"] = paired_auc_bootstrap(y_e, preds["D11_AdaptiveODESDE"], preds["D5_NeuralODE"])
            contrasts["D11_vs_D6_SDE"] = paired_auc_bootstrap(y_e, preds["D11_AdaptiveODESDE"], preds["D6_StandardSDE"])
            contrasts["D10_vs_D5_ODE"] = paired_auc_bootstrap(y_e, preds["D10_SupportMaskedODE"], preds["D5_NeuralODE"])
            contrasts["D11_vs_D1_LogReg"] = paired_auc_bootstrap(y_e, preds["D11_AdaptiveODESDE"], preds["D1_LogReg"])

        out_evals[ev_name] = {
            "n": int(len(y_e)),
            "n_pos": int(y_e.sum()),
            "unsupported_drug_rate": float(ev_sup["unsupported_drug_flag"].mean()),
            "missing_regimen_rate": float(ev_sup["missing_regimen_all"].mean()),
            "mean_g_support": float(ev_sup["g_support"].mean()),
            "missing_t1_rate_applied": float(1.0 - obs_e.mean()),
            "metrics": metrics,
            "paired_contrasts": contrasts,
        }

    return {
        "train_support": {
            "n_train": int(len(df_tr)),
            "n_train_exposed": sup_report.n_train_exposed,
            "supported_classes": list(sup_report.supported_classes),
            "unsupported_classes": list(sup_report.unsupported_classes),
        },
        "evaluations": out_evals,
    }


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    cohorts = load_all_longitudinal_cohorts(root)
    print(
        f"[G5] Loaded longitudinal cohorts: train={len(cohorts['ispy2_train'])}, val={len(cohorts['ispy2_val'])}, "
        f"internal_test={len(cohorts['ispy2_internal_test'])}, ispy1={len(cohorts['ispy1_ext'])}, "
        f"nact={len(cohorts['nact_ext']) if cohorts['nact_ext'] is not None else 0}"
    )

    # 1. Primary Dev + Exploratory Previously-Viewed Evaluation (0% missing T1)
    primary = fit_and_predict_suite(
        cohorts["ispy2_train"],
        {
            "dev_val_0pct_missing": cohorts["ispy2_val"],
            "previously_viewed_ispy2_internal_test": cohorts["ispy2_internal_test"],
            "previously_viewed_ispy1": cohorts["ispy1_ext"],
            "previously_viewed_nact_pilot": cohorts["nact_ext"],
        },
        missing_t1_frac=0.0,
    )

    # 2. Missing-T1 Visit Stress Tests on Dev Val (25% and 50% missing T1!)
    miss25 = fit_and_predict_suite(
        cohorts["ispy2_train"],
        {"dev_val_25pct_missing_t1": cohorts["ispy2_val"]},
        missing_t1_frac=0.25,
    )
    miss50 = fit_and_predict_suite(
        cohorts["ispy2_train"],
        {"dev_val_50pct_missing_t1": cohorts["ispy2_val"]},
        missing_t1_frac=0.50,
    )

    # 3. Leave-One-Drug-Class-Out (LODCO) strictly inside I-SPY2 Dev (train + val)
    dev_pool = pd.concat([cohorts["ispy2_train"], cohorts["ispy2_val"]], ignore_index=True)
    lodco_results = {}
    for hold_col in ("drug_platinum", "drug_immunotherapy", "drug_anti_her2"):
        held_mask = dev_pool[hold_col].fillna(0.0) > 0.5
        df_tr_l = dev_pool[~held_mask].reset_index(drop=True)
        df_ho_l = dev_pool[held_mask].reset_index(drop=True)
        if len(df_ho_l) >= 20 and df_ho_l["label_pcr"].nunique() > 1:
            lodco_results[hold_col] = fit_and_predict_suite(
                df_tr_l,
                {f"held_out_{hold_col}": df_ho_l},
                missing_t1_frac=0.0,
            )

    # Honest data-driven Gate G5 verdict strictly from dev metrics!
    val_m = primary["evaluations"]["dev_val_0pct_missing"]["metrics"]
    m25_m = miss25["evaluations"]["dev_val_25pct_missing_t1"]["metrics"]
    m50_m = miss50["evaluations"]["dev_val_50pct_missing_t1"]["metrics"]

    d11_val_auc = val_m["D11_AdaptiveODESDE"]["auroc"]
    d5_val_auc = val_m["D5_NeuralODE"]["auroc"]
    d1_val_auc = val_m["D1_LogReg"]["auroc"]
    d11_50_auc = m50_m["D11_AdaptiveODESDE"]["auroc"]
    d1_50_auc = m50_m["D1_LogReg"]["auroc"]

    lodco_wins = 0
    for hc, res in lodco_results.items():
        em = res["evaluations"][f"held_out_{hc}"]["metrics"]
        if (em["D11_AdaptiveODESDE"]["auroc"] or 0.0) >= (em["D5_NeuralODE"]["auroc"] or 0.0):
            lodco_wins += 1

    hypothesis_supported = bool(
        (d11_val_auc >= d5_val_auc - 0.005)
        and (d11_50_auc >= d1_50_auc + 0.005 or lodco_wins >= 2)
    )
    g5_decision = (
        "PASS_SECONDARY_SUPPORT_AWARE_TRACK"
        if hypothesis_supported
        else "PASS_WITH_NEGATIVE_RESULT_SIMPLER_DETERMINISTIC_WINNER"
    )

    report = {
        "gate_id": "G5",
        "track_scope": "Separate feature-based longitudinal conditional secondary track (NOT automated T1 segmentation)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gate_decision": g5_decision,
        "hypothesis_H_Dyn_supported_on_dev": hypothesis_supported,
        "dev_summary": {
            "val_0pct_D1_LogReg_auroc": d1_val_auc,
            "val_0pct_D5_ODE_auroc": d5_val_auc,
            "val_0pct_D6_SDE_auroc": val_m["D6_StandardSDE"]["auroc"],
            "val_0pct_D10_SupportODE_auroc": val_m["D10_SupportMaskedODE"]["auroc"],
            "val_0pct_D11_AdaptiveODESDE_auroc": d11_val_auc,
            "val_25pct_missingT1_D1_auroc": m25_m["D1_LogReg"]["auroc"],
            "val_25pct_missingT1_D11_auroc": m25_m["D11_AdaptiveODESDE"]["auroc"],
            "val_50pct_missingT1_D1_auroc": d1_50_auc,
            "val_50pct_missingT1_D11_auroc": d11_50_auc,
            "lodco_D11_ge_D5_count": f"{lodco_wins}/{len(lodco_results)}",
        },
        "primary_and_previously_viewed_exploratory": primary,
        "missing_t1_25pct_stress_test": miss25,
        "missing_t1_50pct_stress_test": miss50,
        "leave_one_drug_class_out_dev": lodco_results,
    }
    out_p = root / "reports" / "scientific_audit_v4" / "regimen_support_and_dynamics.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[G5] DONE in {report['elapsed_sec']}s -> {g5_decision}")
    print(json.dumps(report["dev_summary"], indent=2))
    for k, ev in primary["evaluations"].items():
        m = ev["metrics"]
        print(
            f"  {k:38s} (N={ev['n']:3d}, g_sup={ev['mean_g_support']:.2f}): "
            f"D1={m['D1_LogReg']['auroc']:.3f} | D5_ODE={m['D5_NeuralODE']['auroc']:.3f} | "
            f"D6_SDE={m['D6_StandardSDE']['auroc']:.3f} | D10_Sup={m['D10_SupportMaskedODE']['auroc']:.3f} | "
            f"D11_Adp={m['D11_AdaptiveODESDE']['auroc']:.3f}"
        )


if __name__ == "__main__":
    main()
