"""Gate G3: Fair Same-Input Matched Ablations & End-to-End 4-Stage Bi-Level Conformal Verification
STRICTLY on I-SPY2 Development Splits (ZERO External Cohort Access!).

Closes Scientific Audit Findings:
- SCI-01 (Real 6-D IDC v25 randomized arms + mask; ablations: no drug, subtype proxy, real drug, shuffled drug)
- SCI-02 (Real per-patient IDC v25 StudyDate delta_t_days + obs_mask; fixed vs real dt; missing-visit causality & variance test)
- SCI-03 (Strict sum_j alpha_j <= global_alpha budget assertion across 2-stage and 4-stage trajectories)
- SCI-05 (Tibshirani 2019 per-test-point w(x_test) weighted conformal quantile + stage-specific covariates only)
- SCI-06 (Temperature scaling strictly on `val`; `calibration` labels 100% untouched until conformal quantile step)
- SCI-09 (P2 accurately renamed Equal-Split Sequential Conformal)
- SCI-11 (Raw-unit FTV/kinetic deltas before scaling; matched same-input LogReg, GBDT, Delta-MLP, Time-GRU, Neural ODE, Neural SDE)
- SCI-13 (Single centralized cost oracle across all policies; dual estimands + Wilson 95% CIs)
- SCI-14 (End-to-end 4-stage bi-level stopping graph T0_abbreviated -> T0_full -> T1_abbreviated -> T1_full)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import compute_all_metrics, paired_bootstrap_delta
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
    compute_action_proxy_cost,
    evaluate_stopping_decisions_v3,
)
from onco_adapt.models.pk_stop_v3 import (
    CLINICAL_COLS_V3,
    DRUG_CLASS_COLS_V3,
    HABITAT_3D_ABBREV_COLS_V3,
    HABITAT_3D_COLS_V3,
    RAW_DELTA_COLS_V3,
    VISIT_T0_COLS_V3,
    VISIT_T1_COLS_V3,
    MatchedResidualDeltaMLP,
    MatchedResidualTimeGRU,
    UnifiedPKStopV3,
    add_raw_longitudinal_deltas,
)

SEEDS = (17, 29, 43, 59, 71)


def fit_temperature_on_val(logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 STRICTLY on validation split (disjoint from calibration!)."""
    l_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_val, dtype=torch.float32)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def clos():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.3, 4.0)
        loss = F.binary_cross_entropy_with_logits(l_t / t, y_t)
        loss.backward()
        return loss

    opt.step(clos)
    return float(torch.exp(log_t).clamp(0.3, 4.0).item())


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(q * np.log(q) + (1.0 - q) * np.log(1.0 - q))


def estimate_stage_density_ratios(
    x_cal: np.ndarray,
    x_tgt: np.ndarray,
    clip_bounds: Tuple[float, float] = (0.2, 5.0),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Estimate unlabeled density ratios w(x) = p_tgt(x) / p_cal(x) for BOTH cal & target points."""
    med = np.nanmedian(x_cal, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    xc = np.where(np.isfinite(x_cal), x_cal, med)
    xt = np.where(np.isfinite(x_tgt), x_tgt, med)

    scaler = StandardScaler().fit(np.vstack([xc, xt]))
    xc_s = scaler.transform(xc)
    xt_s = scaler.transform(xt)

    X_dom = np.vstack([xc_s, xt_s])
    y_dom = np.concatenate([np.zeros(len(xc_s)), np.ones(len(xt_s))])
    clf = LogisticRegression(C=0.25, max_iter=1000, random_state=2026).fit(X_dom, y_dom)

    ratio_prior = len(xc_s) / max(len(xt_s), 1)
    p_cal = np.clip(clf.predict_proba(xc_s)[:, 1], 0.05, 0.95)
    p_tgt = np.clip(clf.predict_proba(xt_s)[:, 1], 0.05, 0.95)
    w_cal = np.clip((p_cal / (1.0 - p_cal)) * ratio_prior, clip_bounds[0], clip_bounds[1])
    w_tgt = np.clip((p_tgt / (1.0 - p_tgt)) * ratio_prior, clip_bounds[0], clip_bounds[1])
    ess = float((np.sum(w_cal) ** 2) / max(np.sum(w_cal ** 2), 1e-12))
    return w_cal, w_tgt, round(ess, 1)


def prepare_regime_packs(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    drug_mode: str = "real",
    fixed_dt: bool = False,
) -> Dict:
    """Strict train-only preprocessing with RAW-UNIT longitudinal deltas computed BEFORE scaling."""
    tr_d = add_raw_longitudinal_deltas(train_df)
    va_d = add_raw_longitudinal_deltas(val_df)
    ca_d = add_raw_longitudinal_deltas(cal_df)
    te_d = add_raw_longitudinal_deltas(test_df)

    c_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS_V3).fit(tr_d.assign(split="train"))
    h_prep = TrainOnlyTabularPreprocessor(HABITAT_3D_COLS_V3).fit(tr_d.assign(split="train"))
    v0_prep = TrainOnlyTabularPreprocessor(VISIT_T0_COLS_V3).fit(tr_d.assign(split="train"))
    v1_prep = TrainOnlyTabularPreprocessor(VISIT_T1_COLS_V3).fit(tr_d.assign(split="train"))
    d_prep = TrainOnlyTabularPreprocessor(RAW_DELTA_COLS_V3).fit(tr_d.assign(split="train"))

    train_median_dt = float(tr_d["delta_t_days"].median())
    rng_shuf = np.random.default_rng(20261210)

    def pack(df: pd.DataFrame, is_train: bool = False) -> Dict[str, np.ndarray]:
        xc, mc = c_prep.transform(df)
        xh, _ = h_prep.transform(df)
        xv0, _ = v0_prep.transform(df)
        xv1, _ = v1_prep.transform(df)
        xd, _ = d_prep.transform(df)

        if drug_mode == "real":
            drug = df[DRUG_CLASS_COLS_V3].fillna(0.0).to_numpy(dtype=np.float32)
        elif drug_mode == "none":
            drug = np.zeros((len(df), len(DRUG_CLASS_COLS_V3)), dtype=np.float32)
        elif drug_mode == "subtype_proxy":
            sub = df[["TripleNeg", "HER2pos", "HRposHER2neg"]].fillna(0.0).to_numpy(dtype=np.float32)
            drug = np.zeros((len(df), len(DRUG_CLASS_COLS_V3)), dtype=np.float32)
            drug[:, :3] = sub
        elif drug_mode == "shuffled":
            real_d = df[DRUG_CLASS_COLS_V3].fillna(0.0).to_numpy(dtype=np.float32)
            perm = rng_shuf.permutation(len(df))
            drug = real_d[perm]
        else:
            raise ValueError(f"Unknown drug_mode={drug_mode}")

        if fixed_dt:
            dt_norm = np.ones((len(df), 1), dtype=np.float32)
        else:
            dt_raw = df["delta_t_days"].fillna(train_median_dt).to_numpy(dtype=np.float32)
            dt_norm = np.clip(dt_raw / max(train_median_dt, 1.0), 0.05, 4.0)[:, None]
        times = np.concatenate([np.zeros((len(df), 1), dtype=np.float32), dt_norm], axis=1)
        obs_mask = np.ones((len(df), 2), dtype=np.float32)

        y = df["label_pcr"].to_numpy(dtype=np.int64)
        # Flat full-input matrix for matched tabular comparators (M1 LogReg, M2 GBDT)
        x_full = np.concatenate([xc, mc, xh, xv0, xv1, xd, drug, dt_norm], axis=1).astype(np.float32)
        # Raw-unit prior feature matrices (computed BEFORE scaling, then train-standardized via c_prep/v0_prep/d_prep)
        x_p0 = np.concatenate([xc, mc, xv0[:, 0:1]], axis=1).astype(np.float32)
        x_p1 = np.concatenate([xc, mc, xv0[:, 0:1], xv1[:, 0:1], xd[:, 0:2]], axis=1).astype(np.float32)
        return {
            "xc": xc, "mc": mc, "xh": xh, "xv0": xv0, "xv1": xv1, "xd": xd,
            "drug": drug, "times": times, "obs_mask": obs_mask, "y": y,
            "x_full": x_full, "x_p0": x_p0, "x_p1": x_p1,
        }

    tr, va, ca, te = pack(tr_d, True), pack(va_d), pack(ca_d), pack(te_d)

    # Fit shared priors strictly on train
    b01 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(tr["x_p0"], tr["y"])
    b02 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(tr["x_p1"], tr["y"])

    for p in (tr, va, ca, te):
        pr0 = np.clip(b01.predict_proba(p["x_p0"])[:, 1], 1e-4, 1.0 - 1e-4)
        pr1 = np.clip(b02.predict_proba(p["x_p1"])[:, 1], 1e-4, 1.0 - 1e-4)
        p["p0_prior"] = pr0
        p["l0_prior"] = np.log(pr0 / (1.0 - pr0)).astype(np.float32)
        p["p1_prior"] = pr1
        p["l1_prior"] = np.log(pr1 / (1.0 - pr1)).astype(np.float32)

    return {"tr": tr, "va": va, "ca": ca, "te": te, "train_median_dt": train_median_dt, "ca_df": ca_d, "te_df": te_d}


def train_eval_neural_family(
    packs: Dict,
    model_kind: str,
    bilevel_4stage: bool = False,
) -> Dict:
    """Train 5-seed ensemble strictly on train/val, fit temperature STRICTLY on val (SCI-06!)."""
    tr, va, ca, te = packs["tr"], packs["va"], packs["ca"], packs["te"]
    device = torch.device("cpu")

    def to_t(p: Dict):
        return {k: torch.from_numpy(p[k]).to(device) for k in ("xv0", "xv1", "xh", "xd", "xc", "mc", "drug", "times", "obs_mask", "l0_prior", "l1_prior")}

    t_tr, t_va, t_ca, t_te = to_t(tr), to_t(va), to_t(ca), to_t(te)
    y_tr_t = torch.from_numpy(tr["y"].astype(np.float32))

    va_preds, ca_preds, te_preds = [], [], []
    per_seed_te_auroc, per_seed_te_brier = [], []
    n_params = 0
    trained_models = []

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)

        if model_kind == "delta_mlp":
            net = MatchedResidualDeltaMLP().to(device)
        elif model_kind == "time_gru":
            net = MatchedResidualTimeGRU().to(device)
        elif model_kind == "neural_ode":
            net = UnifiedPKStopV3(zero_diffusion=True, use_residual_prior=True).to(device)
        elif model_kind == "neural_sde":
            net = UnifiedPKStopV3(zero_diffusion=False, use_residual_prior=True).to(device)
        elif model_kind == "neural_sde_no_prior":
            net = UnifiedPKStopV3(zero_diffusion=False, use_residual_prior=False).to(device)
        else:
            raise ValueError(model_kind)

        n_params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=5e-2)
        best_auc, best_sd = -1.0, None

        for _ in range(70):
            net.train()
            opt.zero_grad()
            if isinstance(net, UnifiedPKStopV3):
                o = net(
                    t_tr["xv0"], t_tr["xv1"], t_tr["xh"], t_tr["xd"], t_tr["xc"], t_tr["mc"],
                    t_tr["drug"], t_tr["times"], t_tr["obs_mask"], t_tr["l0_prior"], t_tr["l1_prior"],
                    mc_samples=4, return_bilevel_4stage=bilevel_4stage,
                )
            else:
                o = net(
                    t_tr["xv0"], t_tr["xv1"], t_tr["xh"], t_tr["xd"], t_tr["xc"], t_tr["mc"],
                    t_tr["drug"], t_tr["times"], t_tr["obs_mask"], t_tr["l0_prior"], t_tr["l1_prior"],
                )

            l0 = F.binary_cross_entropy_with_logits(o["logit_t0"], y_tr_t, reduction="none")
            l1 = F.binary_cross_entropy_with_logits(o["logit_t1"], y_tr_t, reduction="none")
            loss = l1.mean() + 0.4 * l0.mean()
            if isinstance(net, UnifiedPKStopV3):
                voi_v = torch.clamp((l0 - l1).detach(), min=0.0)
                loss = loss + 0.25 * F.smooth_l1_loss(o["voi_visit"], voi_v)
                if bilevel_4stage:
                    l0_ab = F.binary_cross_entropy_with_logits(o["logit_t0_ab"], y_tr_t, reduction="none")
                    l1_ab = F.binary_cross_entropy_with_logits(o["logit_t1_ab"], y_tr_t, reduction="none")
                    voi_p = torch.clamp((l0_ab - l0).detach(), min=0.0)
                    loss = loss + 0.35 * l0_ab.mean() + 0.35 * l1_ab.mean() + 0.20 * F.smooth_l1_loss(o["voi_t0_ab_to_full"], voi_p)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            net.eval()
            with torch.no_grad():
                torch.manual_seed(seed + 1000)
                if isinstance(net, UnifiedPKStopV3):
                    ov = net(
                        t_va["xv0"], t_va["xv1"], t_va["xh"], t_va["xd"], t_va["xc"], t_va["mc"],
                        t_va["drug"], t_va["times"], t_va["obs_mask"], t_va["l0_prior"], t_va["l1_prior"],
                        mc_samples=12, return_bilevel_4stage=False,
                    )
                else:
                    ov = net(
                        t_va["xv0"], t_va["xv1"], t_va["xh"], t_va["xd"], t_va["xc"], t_va["mc"],
                        t_va["drug"], t_va["times"], t_va["obs_mask"], t_va["l0_prior"], t_va["l1_prior"],
                    )
                auc = float(roc_auc_score(va["y"], ov["prob_t1"].numpy()))
                if auc > best_auc:
                    best_auc = auc
                    best_sd = {k: v.clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_sd)
        net.eval()
        trained_models.append(net)

        with torch.no_grad():
            for idx_s, (tt, store) in enumerate(((t_va, va_preds), (t_ca, ca_preds), (t_te, te_preds))):
                torch.manual_seed(seed + 5000 + idx_s)
                if isinstance(net, UnifiedPKStopV3):
                    oo = net(
                        tt["xv0"], tt["xv1"], tt["xh"], tt["xd"], tt["xc"], tt["mc"],
                        tt["drug"], tt["times"], tt["obs_mask"], tt["l0_prior"], tt["l1_prior"],
                        mc_samples=20, return_bilevel_4stage=bilevel_4stage,
                    )
                else:
                    oo = net(
                        tt["xv0"], tt["xv1"], tt["xh"], tt["xd"], tt["xc"], tt["mc"],
                        tt["drug"], tt["times"], tt["obs_mask"], tt["l0_prior"], tt["l1_prior"],
                    )
                store.append({k: v.numpy() for k, v in oo.items()})

        # Per-seed temperature scaling fitted strictly on val!
        t_seed = fit_temperature_on_val(va_preds[-1]["logit_t1"], va["y"])
        p_seed = sigmoid_np(te_preds[-1]["logit_t1"] / t_seed)
        m_seed = compute_all_metrics(te["y"], p_seed)
        per_seed_te_auroc.append(m_seed["auroc"])
        per_seed_te_brier.append(m_seed["brier"])

    def agg(plist):
        out = {k: np.mean([p[k] for p in plist], axis=0) for k in plist[0]}
        for st in ("t0", "t1", "t0_ab", "t1_ab"):
            pk = f"prob_{st}"
            uk = f"unc_{st}"
            if pk in out and uk in out:
                out[uk] = out[uk] + np.std([p[pk] for p in plist], axis=0)
        return out

    va_agg, ca_agg, te_agg = agg(va_preds), agg(ca_preds), agg(te_preds)

    # Temperature fitted STRICTLY on validation split (SCI-06!)
    temps = {}
    for st in ("t0", "t1", "t0_ab", "t1_ab"):
        lk = f"logit_{st}"
        if lk in va_agg:
            t_s = fit_temperature_on_val(va_agg[lk], va["y"])
            temps[st] = round(t_s, 4)
            va_agg[f"cal_prob_{st}"] = sigmoid_np(va_agg[lk] / t_s)
            ca_agg[f"cal_prob_{st}"] = sigmoid_np(ca_agg[lk] / t_s)
            te_agg[f"cal_prob_{st}"] = sigmoid_np(te_agg[lk] / t_s)

    ens_metrics = compute_all_metrics(te["y"], te_agg["cal_prob_t1"])
    return {
        "n_params_single": int(n_params),
        "temperatures_fitted_on_val": temps,
        "per_seed_auroc_mean": round(float(np.mean(per_seed_te_auroc)), 4),
        "per_seed_auroc_sd": round(float(np.std(per_seed_te_auroc, ddof=1)), 4),
        "per_seed_brier_mean": round(float(np.mean(per_seed_te_brier)), 4),
        "per_seed_brier_sd": round(float(np.std(per_seed_te_brier, ddof=1)), 4),
        "ensemble_metrics_t1": ens_metrics,
        "ca_agg": ca_agg,
        "te_agg": te_agg,
        "models": trained_models,
    }


def run_4stage_bilevel_conformal(
    ca_agg: Dict[str, np.ndarray],
    te_agg: Dict[str, np.ndarray],
    y_ca: np.ndarray,
    y_te: np.ndarray,
    ca_df: pd.DataFrame,
    te_df: pd.DataFrame,
) -> Dict:
    """End-to-end 4-stage unified Bi-Level Conformal Stopping (T0_abbrev -> T0_full -> T1_abbrev -> T1_full)
    with ONE global union-bound alpha ledger (0.12 FN / 0.15 FP), centralized cost oracle,
    per-test-point weighted conformal mass (Tibshirani 2019), and STRICT stage-specific covariates!
    """
    stages = ["T0_abbreviated", "T0_full", "T1_abbreviated", "T1_full"]

    # Stage-specific unlabeled shift weights (ZERO future covariates in earlier stages! SCI-05!)
    c0_ab = CLINICAL_COLS_V3 + HABITAT_3D_ABBREV_COLS_V3[:6]
    c0_fu = c0_ab + ["T0_ser", "T0_pe_late"]
    c1_ab = c0_fu + ["T1_ftv_log", "T1_pe_early"]
    c1_fu = c1_ab + ["T1_ser", "T1_pe_late"]

    stage_w_cal, stage_w_te, stage_ess = {}, {}, {}
    for st, cols in zip(stages, (c0_ab, c0_fu, c1_ab, c1_fu)):
        wc, wt, ess = estimate_stage_density_ratios(
            ca_df[cols].to_numpy(dtype=np.float64),
            te_df[cols].to_numpy(dtype=np.float64),
        )
        stage_w_cal[st] = wc
        stage_w_te[st] = wt
        stage_ess[st] = ess

    def run_policy(alloc_fn: List[float], alloc_fp: List[float], enforce: bool, weighted: bool) -> Dict:
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25, enforce_budget=enforce)
        key_map = {"T0_abbreviated": "t0_ab", "T0_full": "t0", "T1_abbreviated": "t1_ab", "T1_full": "t1"}
        for st, afn, afp in zip(stages, alloc_fn, alloc_fp):
            km = key_map[st]
            ctrl.fit_stage(
                st, y_ca, ca_agg[f"cal_prob_{km}"], ca_agg[f"unc_{km}"],
                shift_weights=(stage_w_cal[st] if weighted else None),
                alpha_fn_override=afn, alpha_fp_override=afp,
            )
        if enforce:
            ctrl.validate_global_alpha_budget(stages)
        pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=0.08)
        decs = []
        for i in range(len(y_te)):
            tw_map = {st: float(stage_w_te[st][i]) for st in stages} if weighted else None
            decs.append(
                pol.decide_patient(
                    stage_probs={st: float(te_agg[f"cal_prob_{key_map[st]}"][i]) for st in stages},
                    stage_uncs={st: float(te_agg[f"unc_{key_map[st]}"][i]) for st in stages},
                    stage_voi={
                        "T0_full": float(te_agg["voi_t0_ab_to_full"][i]) + 0.05,
                        "T1_abbreviated": float(te_agg["voi_t0_to_t1"][i]) + 0.05,
                        "T1_full": float(te_agg["voi_t0_ab_to_full"][i]) + 0.05,
                    },
                    visit_order=["T0", "T1"],
                    any_data_observed=True,
                    stage_test_weights=tw_map,
                )
            )
        return evaluate_stopping_decisions_v3(y_te, decs, stages)

    # P0 Fixed Entropy using THE EXACT SAME centralized compute_action_proxy_cost oracle (SCI-13!)
    h_ca = {st: binary_entropy(ca_agg[f"cal_prob_{km}"]) for st, km in (("T0_abbreviated", "t0_ab"), ("T0_full", "t0"), ("T1_abbreviated", "t1_ab"), ("T1_full", "t1"))}
    h_te = {st: binary_entropy(te_agg[f"cal_prob_{km}"]) for st, km in (("T0_abbreviated", "t0_ab"), ("T0_full", "t0"), ("T1_abbreviated", "t1_ab"), ("T1_full", "t1"))}
    ths = {st: float(np.percentile(h_ca[st], q)) for st, q in (("T0_abbreviated", 25), ("T0_full", 40), ("T1_abbreviated", 55), ("T1_full", 70))}
    km_map = {"T0_abbreviated": "t0_ab", "T0_full": "t0", "T1_abbreviated": "t1_ab", "T1_full": "t1"}
    p0_decs = []
    for i in range(len(y_te)):
        taken = []
        decided = False
        for st in stages:
            taken.append(st)
            if h_te[st][i] <= ths[st]:
                pred = int(te_agg[f"cal_prob_{km_map[st]}"][i] >= 0.5)
                p0_decs.append({
                    "stopped_stage": st, "predicted_pcr": pred, "abstained": False,
                    "actions_taken": list(taken),
                    "total_proxy_cost": compute_action_proxy_cost(taken, abstained=False),
                })
                decided = True
                break
        if not decided:
            p0_decs.append({
                "stopped_stage": stages[-1], "predicted_pcr": None, "abstained": True,
                "actions_taken": list(taken),
                "total_proxy_cost": compute_action_proxy_cost(taken, abstained=True),
            })

    return {
        "stage_ess_unlabeled": stage_ess,
        "P0_Fixed_Entropy_4Stage": evaluate_stopping_decisions_v3(y_te, p0_decs, stages),
        "P1_Naive_NoAlphaSpending_4Stage": run_policy([0.12, 0.12, 0.12, 0.12], [0.15, 0.15, 0.15, 0.15], enforce=False, weighted=False),
        "P2_EqualSplit_Sequential_4Stage": run_policy([0.03, 0.03, 0.03, 0.03], [0.0375, 0.0375, 0.0375, 0.0375], enforce=True, weighted=False),
        "P3_PK_STOP_UnequalAlpha_4Stage": run_policy([0.02, 0.03, 0.03, 0.04], [0.025, 0.035, 0.04, 0.05], enforce=True, weighted=False),
        "P4_PK_STOP_PointwiseWeighted_4Stage": run_policy([0.02, 0.03, 0.03, 0.04], [0.025, 0.035, 0.04, 0.05], enforce=True, weighted=True),
    }


def run_missing_visit_stress_test(models: List[UnifiedPKStopV3], packs: Dict) -> Dict:
    """Verify exact T0 causality and latent variance behavior when T1 is unobserved (SCI-02)."""
    te = packs["te"]
    rng = np.random.default_rng(999)
    t_te = {k: torch.from_numpy(te[k]) for k in ("xv0", "xv1", "xh", "xd", "xc", "mc", "drug", "times", "obs_mask", "l0_prior", "l1_prior")}

    # Corrupt T1 features + raw deltas + set obs_mask[:, 1] = 0
    xv1_bad = torch.from_numpy(rng.normal(50.0, 20.0, size=te["xv1"].shape).astype(np.float32))
    xd_bad = torch.from_numpy(rng.normal(-50.0, 20.0, size=te["xd"].shape).astype(np.float32))
    m_miss = t_te["obs_mask"].clone()
    m_miss[:, 1] = 0.0

    max_t0_drift = 0.0
    var_obs_list, var_miss_list = [], []
    with torch.no_grad():
        for idx_m, net in enumerate(models):
            torch.manual_seed(777 + idx_m)
            o_obs = net(
                t_te["xv0"], t_te["xv1"], t_te["xh"], t_te["xd"], t_te["xc"], t_te["mc"],
                t_te["drug"], t_te["times"], t_te["obs_mask"], t_te["l0_prior"], t_te["l1_prior"],
                mc_samples=20,
            )
            torch.manual_seed(777 + idx_m)
            o_miss = net(
                t_te["xv0"], xv1_bad, t_te["xh"], xd_bad, t_te["xc"], t_te["mc"],
                t_te["drug"], t_te["times"], m_miss, t_te["l0_prior"], t_te["l1_prior"],
                mc_samples=20,
            )
            max_t0_drift = max(max_t0_drift, float((o_obs["prob_t0"] - o_miss["prob_t0"]).abs().max().item()))
            var_obs_list.append(float(o_obs["latent_var_t1"].mean().item()))
            var_miss_list.append(float(o_miss["latent_var_t1"].mean().item()))

    return {
        "max_t0_prob_drift_when_t1_corrupted_and_masked": round(max_t0_drift, 8),
        "strict_t0_causality_verified": bool(max_t0_drift < 1e-6),
        "mean_t1_latent_var_observed": round(float(np.mean(var_obs_list)), 6),
        "mean_t1_latent_var_missing": round(float(np.mean(var_miss_list)), 6),
        "variance_widens_when_t1_missing": bool(np.mean(var_miss_list) > np.mean(var_obs_list)),
    }


def evaluate_regime_full_matrix(name: str, train_df: pd.DataFrame, val_df: pd.DataFrame, cal_df: pd.DataFrame, test_df: pd.DataFrame, run_extra_ablations: bool = False) -> Dict:
    print(f"\n=== G3 Regime: {name} (train={len(train_df)}, val={len(val_df)}, cal={len(cal_df)}, test={len(test_df)}) ===", flush=True)
    packs = prepare_regime_packs(train_df, val_df, cal_df, test_df, drug_mode="real", fixed_dt=False)
    tr, va, te = packs["tr"], packs["va"], packs["te"]
    y_te = te["y"]

    # Reference baselines & matched tabular comparators (M1, M2) with val temperature calibration
    m1_lr = LogisticRegression(C=0.25, max_iter=1000, random_state=2026).fit(tr["x_full"], tr["y"])
    m1_va_l = np.log(np.clip(m1_lr.predict_proba(va["x_full"])[:, 1], 1e-4, 1 - 1e-4) / (1.0 - np.clip(m1_lr.predict_proba(va["x_full"])[:, 1], 1e-4, 1 - 1e-4)))
    m1_te_l = np.log(np.clip(m1_lr.predict_proba(te["x_full"])[:, 1], 1e-4, 1 - 1e-4) / (1.0 - np.clip(m1_lr.predict_proba(te["x_full"])[:, 1], 1e-4, 1 - 1e-4)))
    t_m1 = fit_temperature_on_val(m1_va_l, va["y"])
    p_m1 = sigmoid_np(m1_te_l / t_m1)

    gbdt_va_l, gbdt_te_l = [], []
    gbdt_seed_auc, gbdt_seed_brier = [], []
    for s in SEEDS:
        gb = HistGradientBoostingClassifier(max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=20, l2_regularization=2.0, random_state=s).fit(tr["x_full"], tr["y"])
        pva = np.clip(gb.predict_proba(va["x_full"])[:, 1], 1e-4, 1 - 1e-4)
        pte = np.clip(gb.predict_proba(te["x_full"])[:, 1], 1e-4, 1 - 1e-4)
        lva, lte = np.log(pva / (1 - pva)), np.log(pte / (1 - pte))
        ts = fit_temperature_on_val(lva, va["y"])
        ps = sigmoid_np(lte / ts)
        ms = compute_all_metrics(y_te, ps)
        gbdt_seed_auc.append(ms["auroc"])
        gbdt_seed_brier.append(ms["brier"])
        gbdt_va_l.append(lva)
        gbdt_te_l.append(lte)
    t_m2 = fit_temperature_on_val(np.mean(gbdt_va_l, axis=0), va["y"])
    p_m2 = sigmoid_np(np.mean(gbdt_te_l, axis=0) / t_m2)

    # Matched neural families (M3 Delta-MLP, M4 Time-GRU, M5 Neural ODE, M6 Neural SDE)
    r_m3 = train_eval_neural_family(packs, "delta_mlp", bilevel_4stage=False)
    r_m4 = train_eval_neural_family(packs, "time_gru", bilevel_4stage=False)
    r_m5 = train_eval_neural_family(packs, "neural_ode", bilevel_4stage=False)
    r_m6 = train_eval_neural_family(packs, "neural_sde", bilevel_4stage=True)

    p_b01 = te["p0_prior"]
    p_b02 = te["p1_prior"]
    p_m3 = r_m3["te_agg"]["cal_prob_t1"]
    p_m4 = r_m4["te_agg"]["cal_prob_t1"]
    p_m5 = r_m5["te_agg"]["cal_prob_t1"]
    p_m6 = r_m6["te_agg"]["cal_prob_t1"]

    res = {
        "n_train": len(train_df), "n_val": len(val_df), "n_cal": len(cal_df), "n_test": len(test_df),
        "test_pcr_pos": int(y_te.sum()),
        "train_median_delta_t_days": round(packs["train_median_dt"], 2),
        "matched_matrix": {
            "B01_Clinical_T0_LogReg": compute_all_metrics(y_te, p_b01),
            "B02_RawUnit_FTVDelta_LogReg": compute_all_metrics(y_te, p_b02),
            "M1_SameInput_LogReg": compute_all_metrics(y_te, p_m1),
            "M2_SameInput_GBDT": {
                **compute_all_metrics(y_te, p_m2),
                "per_seed_auroc_mean": round(float(np.mean(gbdt_seed_auc)), 4),
                "per_seed_auroc_sd": round(float(np.std(gbdt_seed_auc, ddof=1)), 4),
                "per_seed_brier_mean": round(float(np.mean(gbdt_seed_brier)), 4),
                "per_seed_brier_sd": round(float(np.std(gbdt_seed_brier, ddof=1)), 4),
            },
            "M3_SameInput_Residual_DeltaMLP": {
                **r_m3["ensemble_metrics_t1"],
                "n_params": r_m3["n_params_single"],
                "per_seed_auroc_mean": r_m3["per_seed_auroc_mean"],
                "per_seed_auroc_sd": r_m3["per_seed_auroc_sd"],
                "per_seed_brier_mean": r_m3["per_seed_brier_mean"],
                "per_seed_brier_sd": r_m3["per_seed_brier_sd"],
            },
            "M4_SameInput_Residual_TimeGRU": {
                **r_m4["ensemble_metrics_t1"],
                "n_params": r_m4["n_params_single"],
                "per_seed_auroc_mean": r_m4["per_seed_auroc_mean"],
                "per_seed_auroc_sd": r_m4["per_seed_auroc_sd"],
                "per_seed_brier_mean": r_m4["per_seed_brier_mean"],
                "per_seed_brier_sd": r_m4["per_seed_brier_sd"],
            },
            "M5_SameInput_Residual_NeuralODE": {
                **r_m5["ensemble_metrics_t1"],
                "n_params": r_m5["n_params_single"],
                "per_seed_auroc_mean": r_m5["per_seed_auroc_mean"],
                "per_seed_auroc_sd": r_m5["per_seed_auroc_sd"],
                "per_seed_brier_mean": r_m5["per_seed_brier_mean"],
                "per_seed_brier_sd": r_m5["per_seed_brier_sd"],
            },
            "M6_PK_STOP_V3_NeuralSDE": {
                **r_m6["ensemble_metrics_t1"],
                "n_params": r_m6["n_params_single"],
                "per_seed_auroc_mean": r_m6["per_seed_auroc_mean"],
                "per_seed_auroc_sd": r_m6["per_seed_auroc_sd"],
                "per_seed_brier_mean": r_m6["per_seed_brier_mean"],
                "per_seed_brier_sd": r_m6["per_seed_brier_sd"],
            },
        },
        "paired_bootstrap_m6_vs_comparators_2000": {
            "M6_vs_B01_Clinical_T0": paired_bootstrap_delta(y_te, p_m6, p_b01, n_boot=2000, seed=2026),
            "M6_vs_B02_RawFTVDelta": paired_bootstrap_delta(y_te, p_m6, p_b02, n_boot=2000, seed=2026),
            "M6_vs_M1_SameInput_LogReg": paired_bootstrap_delta(y_te, p_m6, p_m1, n_boot=2000, seed=2026),
            "M6_vs_M2_SameInput_GBDT": paired_bootstrap_delta(y_te, p_m6, p_m2, n_boot=2000, seed=2026),
            "M6_vs_M3_DeltaMLP": paired_bootstrap_delta(y_te, p_m6, p_m3, n_boot=2000, seed=2026),
            "M6_vs_M4_TimeGRU": paired_bootstrap_delta(y_te, p_m6, p_m4, n_boot=2000, seed=2026),
            "M6_vs_M5_NeuralODE": paired_bootstrap_delta(y_te, p_m6, p_m5, n_boot=2000, seed=2026),
        },
        "bilevel_4stage_conformal": run_4stage_bilevel_conformal(
            r_m6["ca_agg"], r_m6["te_agg"], packs["ca"]["y"], y_te, packs["ca_df"], packs["te_df"]
        ),
    }

    if run_extra_ablations:
        # Mechanism ablations (SCI-01, SCI-02, SCI-11)
        a1 = train_eval_neural_family(packs, "neural_sde_no_prior", bilevel_4stage=False)
        packs_fdt = prepare_regime_packs(train_df, val_df, cal_df, test_df, drug_mode="real", fixed_dt=True)
        a2 = train_eval_neural_family(packs_fdt, "neural_sde", bilevel_4stage=False)
        packs_nodrug = prepare_regime_packs(train_df, val_df, cal_df, test_df, drug_mode="none", fixed_dt=False)
        a3 = train_eval_neural_family(packs_nodrug, "neural_sde", bilevel_4stage=False)
        packs_sub = prepare_regime_packs(train_df, val_df, cal_df, test_df, drug_mode="subtype_proxy", fixed_dt=False)
        a4 = train_eval_neural_family(packs_sub, "neural_sde", bilevel_4stage=False)
        packs_shuf = prepare_regime_packs(train_df, val_df, cal_df, test_df, drug_mode="shuffled", fixed_dt=False)
        a5 = train_eval_neural_family(packs_shuf, "neural_sde", bilevel_4stage=False)

        res["mechanism_ablations"] = {
            "A1_SDE_NoResidualPrior": {**a1["ensemble_metrics_t1"], "per_seed_auroc_mean": a1["per_seed_auroc_mean"], "per_seed_auroc_sd": a1["per_seed_auroc_sd"]},
            "A2_SDE_FixedDeltaT": {**a2["ensemble_metrics_t1"], "per_seed_auroc_mean": a2["per_seed_auroc_mean"], "per_seed_auroc_sd": a2["per_seed_auroc_sd"]},
            "A3_SDE_NoDrugContext": {**a3["ensemble_metrics_t1"], "per_seed_auroc_mean": a3["per_seed_auroc_mean"], "per_seed_auroc_sd": a3["per_seed_auroc_sd"]},
            "A4_SDE_SubtypeProxyDrug": {**a4["ensemble_metrics_t1"], "per_seed_auroc_mean": a4["per_seed_auroc_mean"], "per_seed_auroc_sd": a4["per_seed_auroc_sd"]},
            "A5_SDE_ShuffledDrugControl": {**a5["ensemble_metrics_t1"], "per_seed_auroc_mean": a5["per_seed_auroc_mean"], "per_seed_auroc_sd": a5["per_seed_auroc_sd"]},
        }
        res["A6_missing_visit_stress_test"] = run_missing_visit_stress_test(r_m6["models"], packs)

    # Concise console summary
    for k, v in res["matched_matrix"].items():
        print(f"  {k:34s} | AUROC={v['auroc']:.4f} AUPRC={v['auprc']:.4f} Brier={v['brier']:.4f} ECE={v['ece']:.4f} AURC={v['aurc']:.4f}", flush=True)
    return res


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    out_dir = root / "reports" / "scientific_audit_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load I-SPY2 development longitudinal table + 3D habitats + REAL IDC regimens & StudyDates (ZERO external data!)
    l_df = pd.read_parquet(proc / "ispy2_longitudinal_t0_t1_features.parquet")
    h_df = pd.read_parquet(proc / "ispy2_t0_pk_features.parquet")[["patient_key"] + HABITAT_3D_COLS_V3]
    r_df = pd.read_parquet(proc / "ispy2_longitudinal_real_regimen_timing_v3.parquet")[
        ["patient_key", "delta_t_days"] + DRUG_CLASS_COLS_V3
    ]
    df = l_df.merge(h_df, on="patient_key", how="inner").merge(r_df, on="patient_key", how="inner").reset_index(drop=True)
    assert len(df) == 801, f"Expected 801 I-SPY2 longitudinal rows, got {len(df)}"
    assert int(df["delta_t_days"].notna().sum()) == 801
    assert int(df["regimen_known_at_t0"].sum()) == 801

    # 1. Locked I-SPY2 Internal Split (full ablation matrix + mechanism ablations + 4-stage bi-level conformal)
    tr_int = df[df["split"] == "train"].reset_index(drop=True)
    va_int = df[df["split"] == "val"].reset_index(drop=True)
    ca_int = df[df["split"] == "calibration"].reset_index(drop=True)
    te_int = df[df["split"] == "internal_test"].reset_index(drop=True)
    res_int = evaluate_regime_full_matrix("ISPY2_Internal_Locked", tr_int, va_int, ca_int, te_int, run_extra_ablations=True)

    # 2. Cross-Vendor OOD within I-SPY2 (Train GE/Philips -> Test unseen SIEMENS)
    dev_v = df[df["vendor_T0"].isin(["GE", "Philips"])].reset_index(drop=True)
    te_v = df[df["vendor_T0"] == "SIEMENS"].reset_index(drop=True)
    res_ven = evaluate_regime_full_matrix(
        "ISPY2_VendorOOD_SIEMENS",
        dev_v[dev_v["split"].isin(["train", "internal_test"])].reset_index(drop=True),
        dev_v[dev_v["split"] == "val"].reset_index(drop=True),
        dev_v[dev_v["split"] == "calibration"].reset_index(drop=True),
        te_v,
        run_extra_ablations=False,
    )

    # 3. Cross-Field OOD within I-SPY2 (Train 1.5T -> Test unseen 3.0T)
    dev_f = df[df["field_T0"] == "1.5T"].reset_index(drop=True)
    te_f = df[df["field_T0"] == "3.0T"].reset_index(drop=True)
    res_fld = evaluate_regime_full_matrix(
        "ISPY2_FieldOOD_3_0T",
        dev_f[dev_f["split"].isin(["train", "internal_test"])].reset_index(drop=True),
        dev_f[dev_f["split"] == "val"].reset_index(drop=True),
        dev_f[dev_f["split"] == "calibration"].reset_index(drop=True),
        te_f,
        run_extra_ablations=False,
    )

    report = {
        "protocol_version": "3.0",
        "gate": "G3_development_matched_ablations",
        "external_cohorts_accessed": False,
        "temperature_fitted_strictly_on": "val",
        "conformal_calibrated_strictly_on": "calibration",
        "real_drug_regimens_used": True,
        "real_per_patient_delta_t_used": True,
        "raw_unit_deltas_before_scaling": True,
        "seeds": list(SEEDS),
        "regimes": {
            "ispy2_internal_locked": res_int,
            "ispy2_vendor_ood_siemens": res_ven,
            "ispy2_field_ood_3_0t": res_fld,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = out_dir / "ablation_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved G3 matched ablation results to {out_path} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
