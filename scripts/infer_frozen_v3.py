"""Gate G5a (STRICTLY INFERENCE-ONLY): Verify all SHA-256 hashes from `splits/freeze_manifest_v3.json`,
load frozen Gate G4 artifacts, and generate immutable prediction & conformal-decision artifacts.

GOVERNANCE INVARIANTS (SCI-08 — Statically Audited by AST Test #13):
- ZERO optimizer, ZERO `.backward()`, ZERO `.step()`, ZERO training loops!
- NEVER reads, imports, or accesses outcome column `label_pcr` (or NACT-Pilot `path_size_cm`/`ln`)!
- Refuses to execute if ANY SHA-256 digest fails verification against `splits/freeze_manifest_v3.json`!
- Uses ONLY stage-specific unlabeled covariates for P4 point-wise Tibshirani (2019) weights!
- Uses ONE single centralized `compute_action_proxy_cost()` oracle across ALL policies (P0-P4)!
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
    compute_action_proxy_cost,
)
from onco_adapt.models.pk_stop_v3 import (
    CLINICAL_COLS_V3,
    DRUG_CLASS_COLS_V3,
    HABITAT_3D_COLS_V3,
    RAW_DELTA_COLS_V3,
    VISIT_T0_COLS_V3,
    VISIT_T1_COLS_V3,
    MatchedResidualDeltaMLP,
    MatchedResidualTimeGRU,
    UnifiedPKStopV3,
    add_raw_longitudinal_deltas,
)

SEEDS_TRACK2 = (17, 29, 43, 59, 71)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze_manifest(root: Path) -> Dict:
    m_path = root / "splits" / "freeze_manifest_v3.json"
    if not m_path.exists():
        raise FileNotFoundError(f"Gate G4 freeze manifest missing: {m_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    for rel, expected in manifest["sha256_manifest"].items():
        if rel.startswith("configs/"):
            p = root / rel
        elif rel.startswith("checkpoints_g4/"):
            p = root / "artifacts" / rel
        else:
            p = root / "artifacts" / "freeze_v3" / rel
        if not p.exists():
            raise FileNotFoundError(f"Frozen artifact missing: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"SHA-256 MISMATCH for {rel}: expected {expected}, got {actual}")
    return manifest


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


def run_2stage_policies(
    stage1_name: str,
    stage2_name: str,
    visit_order: List[str],
    y_ca: np.ndarray,
    ca_p1: np.ndarray, ca_u1: np.ndarray,
    ca_p2: np.ndarray, ca_u2: np.ndarray,
    ex_p1: np.ndarray, ex_u1: np.ndarray,
    ex_p2: np.ndarray, ex_u2: np.ndarray,
    ex_voi: np.ndarray,
    w_cal_s1: np.ndarray, w_ex_s1: np.ndarray, ess_s1: float,
    w_cal_s2: np.ndarray, w_ex_s2: np.ndarray, ess_s2: float,
    p0_q1: float = 35.0,
    p0_q2: float = 65.0,
) -> Dict:
    """Run all 5 stopping policies (P0-P4) under ONE centralized cost oracle & strict budget checks."""
    n = len(ex_p1)

    def run_conf(a1_fn: float, a1_fp: float, a2_fn: float, a2_fp: float, enforce: bool, weighted: bool, lam: float = 0.08):
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25, enforce_budget=enforce)
        ctrl.fit_stage(stage1_name, y_ca, ca_p1, ca_u1, shift_weights=(w_cal_s1 if weighted else None), alpha_fn_override=a1_fn, alpha_fp_override=a1_fp)
        ctrl.fit_stage(stage2_name, y_ca, ca_p2, ca_u2, shift_weights=(w_cal_s2 if weighted else None), alpha_fn_override=a2_fn, alpha_fp_override=a2_fp)
        if enforce:
            ctrl.validate_global_alpha_budget([stage1_name, stage2_name])
        pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=lam)
        decs = []
        for i in range(n):
            tw = {stage1_name: float(w_ex_s1[i]), stage2_name: float(w_ex_s2[i])} if weighted else None
            decs.append(
                pol.decide_patient(
                    stage_probs={stage1_name: float(ex_p1[i]), stage2_name: float(ex_p2[i])},
                    stage_uncs={stage1_name: float(ex_u1[i]), stage2_name: float(ex_u2[i])},
                    stage_voi={stage2_name: float(ex_voi[i]) + 0.05},
                    visit_order=visit_order,
                    any_data_observed=True,
                    stage_test_weights=tw,
                )
            )
        return decs

    # P0 Fixed Entropy using THE EXACT SAME centralized compute_action_proxy_cost oracle (SCI-13!)
    th1 = float(np.percentile(binary_entropy(ca_p1), p0_q1))
    th2 = float(np.percentile(binary_entropy(ca_p2), p0_q2))
    h1, h2 = binary_entropy(ex_p1), binary_entropy(ex_p2)
    p0_decs = []
    for i in range(n):
        if h1[i] <= th1:
            acts = [stage1_name]
            p0_decs.append({"stopped_stage": stage1_name, "predicted_pcr": int(ex_p1[i] >= 0.5), "abstained": False, "actions_taken": acts, "total_proxy_cost": compute_action_proxy_cost(acts, abstained=False)})
        elif h2[i] <= th2:
            acts = [stage1_name, stage2_name]
            p0_decs.append({"stopped_stage": stage2_name, "predicted_pcr": int(ex_p2[i] >= 0.5), "abstained": False, "actions_taken": acts, "total_proxy_cost": compute_action_proxy_cost(acts, abstained=False)})
        else:
            acts = [stage1_name, stage2_name]
            p0_decs.append({"stopped_stage": stage2_name, "predicted_pcr": None, "abstained": True, "actions_taken": acts, "total_proxy_cost": compute_action_proxy_cost(acts, abstained=True)})

    # STRICT SCI-03 VALID BUDGETS: 0.04 + 0.08 = 0.12 (FN), 0.05 + 0.10 = 0.15 (FP)!
    return {
        "ess_stage1": ess_s1,
        "ess_stage2": ess_s2,
        "policies": {
            "P0_Fixed_Entropy_Threshold": p0_decs,
            "P1_Naive_Conformal_NoAlphaSpending": run_conf(0.12, 0.15, 0.12, 0.15, enforce=False, weighted=False),
            "P2_EqualSplit_Sequential_Conformal": run_conf(0.06, 0.075, 0.06, 0.075, enforce=True, weighted=False),
            "P3_PK_STOP_UnequalAlpha_ZeroShot": run_conf(0.04, 0.05, 0.08, 0.10, enforce=True, weighted=False),
            "P4_PK_STOP_PointwiseWeighted_Sensitivity": run_conf(0.04, 0.05, 0.08, 0.10, enforce=True, weighted=True),
        },
        "lambda_sweep_p3": {
            str(lam): run_conf(0.04, 0.05, 0.08, 0.10, enforce=True, weighted=False, lam=lam)
            for lam in (0.0, 0.08, 0.20, 0.40, 0.60, 1.0)
        },
    }


def infer_track2_cohort(
    root: Path,
    suite_name: str,
    cohort_name: str,
    feat_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Strictly inference-only execution for a longitudinal cohort using frozen Gate G4 suite."""
    suite_dir = root / "artifacts" / "freeze_v3" / suite_name
    with (suite_dir / "preprocessors_and_calibration.pkl").open("rb") as f:
        bundle = pickle.load(f)

    d = add_raw_longitudinal_deltas(feat_df)
    xc, mc = bundle["c_prep"].transform(d)
    xv0, _ = bundle["v0_prep"].transform(d)
    xv1, _ = bundle["v1_prep"].transform(d)
    xd, _ = bundle["d_prep"].transform(d)
    if bundle["include_habitat_3d"] and bundle["h_prep"] is not None:
        xh, _ = bundle["h_prep"].transform(d)
    else:
        xh = np.zeros((len(d), len(HABITAT_3D_COLS_V3)), dtype=np.float32)

    drug = d[DRUG_CLASS_COLS_V3].fillna(0.0).to_numpy(dtype=np.float32)
    dt_raw = d["delta_t_days"].fillna(bundle["train_median_dt"]).to_numpy(dtype=np.float32)
    dt_norm = np.clip(dt_raw / max(bundle["train_median_dt"], 1.0), 0.05, 4.0)[:, None]
    times = np.concatenate([np.zeros((len(d), 1), dtype=np.float32), dt_norm], axis=1)
    obs_mask = np.ones((len(d), 2), dtype=np.float32)

    x_p0 = np.concatenate([xc, mc, xv0[:, 0:1]], axis=1).astype(np.float32)
    x_p1 = np.concatenate([xc, mc, xv0[:, 0:1], xv1[:, 0:1], xd[:, 0:2]], axis=1).astype(np.float32)
    x_full = np.concatenate([xc, mc, xh, xv0, xv1, xd, drug, dt_norm], axis=1).astype(np.float32)

    p_b01 = np.clip(bundle["b01"].predict_proba(x_p0)[:, 1], 1e-4, 1.0 - 1e-4)
    p_b02 = np.clip(bundle["b02"].predict_proba(x_p1)[:, 1], 1e-4, 1.0 - 1e-4)
    l0_p = np.log(p_b01 / (1.0 - p_b01)).astype(np.float32)
    l1_p = np.log(p_b02 / (1.0 - p_b02)).astype(np.float32)

    temps = bundle["temperatures_val"]
    m1_p = np.clip(bundle["m1_lr"].predict_proba(x_full)[:, 1], 1e-4, 1.0 - 1e-4)
    p_m1 = sigmoid_np(np.log(m1_p / (1.0 - m1_p)) / temps["M1_LogReg"]["t1"])
    m2_l = np.mean([np.log(np.clip(g.predict_proba(x_full)[:, 1], 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(g.predict_proba(x_full)[:, 1], 1e-4, 1.0 - 1e-4))) for g in bundle["m2_gbdts"]], axis=0)
    p_m2 = sigmoid_np(m2_l / temps["M2_GBDT"]["t1"])

    tt = {
        "xv0": torch.from_numpy(xv0), "xv1": torch.from_numpy(xv1), "xh": torch.from_numpy(xh),
        "xd": torch.from_numpy(xd), "xc": torch.from_numpy(xc), "mc": torch.from_numpy(mc),
        "drug": torch.from_numpy(drug), "times": torch.from_numpy(times), "obs_mask": torch.from_numpy(obs_mask),
        "l0_prior": torch.from_numpy(l0_p), "l1_prior": torch.from_numpy(l1_p),
    }

    preds = {
        "patient_key": d["patient_key"].astype(str).tolist(),
        "B01_Clinical_T0": p_b01,
        "B02_RawUnit_FTVDelta": p_b02,
        "M1_SameInput_LogReg": p_m1,
        "M2_SameInput_GBDT": p_m2,
    }
    sde_extra = {}

    for mkey, cls_fn, is_sde in (
        ("M3_DeltaMLP", lambda: MatchedResidualDeltaMLP(), False),
        ("M4_TimeGRU", lambda: MatchedResidualTimeGRU(), False),
        ("M5_NeuralODE", lambda: UnifiedPKStopV3(zero_diffusion=True, use_residual_prior=True), True),
        ("M6_NeuralSDE", lambda: UnifiedPKStopV3(zero_diffusion=False, use_residual_prior=True), True),
    ):
        outs = []
        for seed in SEEDS_TRACK2:
            net = cls_fn()
            net.load_state_dict(torch.load(suite_dir / f"{mkey}_seed{seed}.pt", map_location="cpu", weights_only=True))
            net.eval()
            with torch.no_grad():
                torch.manual_seed(seed + 8000)
                if is_sde:
                    oo = net(tt["xv0"], tt["xv1"], tt["xh"], tt["xd"], tt["xc"], tt["mc"], tt["drug"], tt["times"], tt["obs_mask"], tt["l0_prior"], tt["l1_prior"], mc_samples=20)
                else:
                    oo = net(tt["xv0"], tt["xv1"], tt["xh"], tt["xd"], tt["xc"], tt["mc"], tt["drug"], tt["times"], tt["obs_mask"], tt["l0_prior"], tt["l1_prior"])
                outs.append({k: v.numpy() for k, v in oo.items()})
        l0 = np.mean([o["logit_t0"] for o in outs], axis=0)
        l1 = np.mean([o["logit_t1"] for o in outs], axis=0)
        preds[f"{mkey}_t0"] = sigmoid_np(l0 / temps[mkey]["t0"])
        preds[f"{mkey}_t1"] = sigmoid_np(l1 / temps[mkey]["t1"])
        if mkey == "M6_NeuralSDE":
            sde_extra["u0"] = np.mean([o["unc_t0"] for o in outs], axis=0) + np.std([o["prob_t0"] for o in outs], axis=0)
            sde_extra["u1"] = np.mean([o["unc_t1"] for o in outs], axis=0) + np.std([o["prob_t1"] for o in outs], axis=0)
            sde_extra["voi"] = np.mean([o["voi_visit"] for o in outs], axis=0)

    # STRICT SCI-05: Stage-1 weights use ONLY T0 covariates; Stage-2 weights use T0 + T1 covariates!
    ca_cov_df = bundle["cal_df_cov"]
    c_s1 = CLINICAL_COLS_V3 + ["T0_ftv_log", "T0_pe_early", "T0_ser"]
    c_s2 = c_s1 + ["T1_ftv_log", "T1_pe_early", "T1_ser"]
    w_ca_s1, w_ex_s1, ess_s1 = estimate_stage_density_ratios(ca_cov_df[c_s1].to_numpy(dtype=np.float64), d[c_s1].to_numpy(dtype=np.float64))
    w_ca_s2, w_ex_s2, ess_s2 = estimate_stage_density_ratios(ca_cov_df[c_s2].to_numpy(dtype=np.float64), d[c_s2].to_numpy(dtype=np.float64))

    cp = bundle["cal_pack_sde"]
    stopping = run_2stage_policies(
        "T0_full", "T1_full", ["T0", "T1"],
        cp["y_ca"], cp["ca_p0"], cp["ca_u0"], cp["ca_p1"], cp["ca_u1"],
        preds["M6_NeuralSDE_t0"], sde_extra["u0"], preds["M6_NeuralSDE_t1"], sde_extra["u1"], sde_extra["voi"],
        w_ca_s1, w_ex_s1, ess_s1, w_ca_s2, w_ex_s2, ess_s2,
    )

    pd.DataFrame(preds).to_parquet(out_dir / f"{cohort_name}_predictions.parquet", index=False)
    # Strip Enum objects for clean JSON serialization
    def clean_dec(dlist):
        return [{k: (v.value if hasattr(v, "value") else list(v) if isinstance(v, tuple) else v) for k, v in item.items()} for item in dlist]

    stop_json = {
        "ess_stage1": stopping["ess_stage1"],
        "ess_stage2": stopping["ess_stage2"],
        "policies": {k: clean_dec(v) for k, v in stopping["policies"].items()},
        "lambda_sweep_p3": {k: clean_dec(v) for k, v in stopping["lambda_sweep_p3"].items()},
    }
    (out_dir / f"{cohort_name}_stopping.json").write_text(json.dumps(stop_json, indent=2), encoding="utf-8")
    print(f"[Gate G5a Inference-Only] Wrote {cohort_name} (n={len(d)}, suite={suite_name})", flush=True)


def infer_track1_cohort(
    root: Path,
    cohort_name: str,
    meta_df: pd.DataFrame,
    pk_df: pd.DataFrame,
    roi_dir: Path,
    out_dir: Path,
) -> None:
    """Strictly inference-only Track 1 3D baseline inference (zero labels accessed!)."""
    from scripts.train_real_multimodal import (
        CLINICAL_COLS,
        PK_ABBREV_COLS,
        PK_DELAYED_COLS,
        PKStopCrossTrialNet,
        predict_loader,
    )
    from torch.utils.data import Dataset

    class Blind3DDataset(Dataset):
        def __init__(self, pids, npz_dir, xc, mc, xab, xfu, l0):
            self.vols, self.masks = [], []
            for pid in pids:
                with np.load(npz_dir / f"{pid}.npz") as z:
                    self.vols.append(z["vol"].copy())
                    self.masks.append(z["mask"].copy())
            self.xc, self.mc, self.xab, self.xfu, self.l0 = xc.astype(np.float32), mc.astype(np.float32), xab.astype(np.float32), xfu.astype(np.float32), l0.astype(np.float32)

        def __len__(self):
            return len(self.vols)

        def __getitem__(self, i):
            return {
                "vol": torch.from_numpy(self.vols[i].astype(np.float32)),
                "mask": torch.from_numpy(self.masks[i].astype(np.float32)),
                "clin_vals": torch.from_numpy(self.xc[i]),
                "clin_mask": torch.from_numpy(self.mc[i]),
                "pk_ab": torch.from_numpy(self.xab[i]),
                "pk_full": torch.from_numpy(self.xfu[i]),
                "clin_prior_logit": torch.tensor(self.l0[i], dtype=torch.float32),
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with (root / "artifacts" / "freeze_v3" / "track1_3d" / "track1_val_cal_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    # Drop any outcome column defensively before inference!
    safe_meta = meta_df.drop(columns=[c for c in meta_df.columns if "pcr" in c.lower()], errors="ignore")
    d = safe_meta.merge(pk_df, on="patient_key", how="inner").reset_index(drop=True)

    xc, mc = bundle["c_prep"].transform(d)
    xab, _ = bundle["ab_prep"].transform(d)
    xfu, _ = bundle["fu_prep"].transform(d)
    p0 = np.clip(bundle["b01"].predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
    l0 = np.log(p0 / (1.0 - p0)).astype(np.float32)

    ds = Blind3DDataset(d["patient_key"].astype(str).tolist(), roi_dir, xc, mc, xab, xfu, l0)
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS
    ps = []
    for seed in (17, 29, 43):
        m = PKStopCrossTrialNet(
            num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(pk_full_cols),
            use_pk_maps=True, use_kinetic_sde=True, use_residual_prior=True,
        ).to(device)
        m.load_state_dict(torch.load(root / "artifacts" / "checkpoints_g4" / f"PK_STOP_full_seed{seed}.pt", map_location=device, weights_only=True))
        m.eval()
        torch.manual_seed(seed + 9000)
        ps.append(predict_loader(m, loader, device, mc_samples=16))

    ex_l_ab = np.mean([p["logit_ab"] for p in ps], axis=0)
    ex_l_fu = np.mean([p["logit_full"] for p in ps], axis=0)
    ex_p_ab = sigmoid_np(ex_l_ab / bundle["t_ab_val"])
    ex_p_fu = sigmoid_np(ex_l_fu / bundle["t_fu_val"])
    ex_u_ab = np.mean([p["unc_ab"] for p in ps], axis=0) + np.std([p["prob_ab"] for p in ps], axis=0)
    ex_u_fu = np.mean([p["unc_full"] for p in ps], axis=0) + np.std([p["prob_full"] for p in ps], axis=0)
    ex_voi = np.mean([p["voi_upgrade"] for p in ps], axis=0)

    # STRICT SCI-05: Stage-1 & Stage-2 unlabeled shift weights use ONLY stage-available covariates!
    ca_cov = bundle["ca_cov_df"]
    c_s1 = CLINICAL_COLS + PK_ABBREV_COLS[:12]
    w_ca_s1, w_ex_s1, ess_s1 = estimate_stage_density_ratios(ca_cov[c_s1].to_numpy(dtype=np.float64), d[c_s1].to_numpy(dtype=np.float64))

    stopping = run_2stage_policies(
        "T0_abbreviated", "T0_full", ["T0"],
        bundle["y_ca"], bundle["ca_p_ab"], bundle["ca_u_ab"], bundle["ca_p_fu"], bundle["ca_u_fu"],
        ex_p_ab, ex_u_ab, ex_p_fu, ex_u_fu, ex_voi,
        w_ca_s1, w_ex_s1, ess_s1, w_ca_s1, w_ex_s1, ess_s1,
        p0_q1=40.0, p0_q2=55.0,
    )

    pd.DataFrame(
        {
            "patient_key": d["patient_key"].astype(str).tolist(),
            "B01_Clinical_T0": p0,
            "PK_STOP_T0_Abbreviated": ex_p_ab,
            "PK_STOP_T0_Full": ex_p_fu,
            "unc_ab": ex_u_ab,
            "unc_fu": ex_u_fu,
        }
    ).to_parquet(out_dir / f"{cohort_name}_predictions.parquet", index=False)

    def clean_dec(dlist):
        return [{k: (v.value if hasattr(v, "value") else list(v) if isinstance(v, tuple) else v) for k, v in item.items()} for item in dlist]

    stop_json = {
        "ess_stage1": stopping["ess_stage1"],
        "ess_stage2": stopping["ess_stage2"],
        "policies": {k: clean_dec(v) for k, v in stopping["policies"].items()},
        "lambda_sweep_p3": {k: clean_dec(v) for k, v in stopping["lambda_sweep_p3"].items()},
    }
    (out_dir / f"{cohort_name}_stopping.json").write_text(json.dumps(stop_json, indent=2), encoding="utf-8")
    print(f"[Gate G5a Inference-Only] Wrote {cohort_name} (n={len(d)}, Track 1 3D)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    out_dir = root / "artifacts" / "predictions_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify EVERY pre-frozen SHA-256 hash BEFORE running any inference!
    manifest = verify_freeze_manifest(root)
    print(f"[Gate G5a] Verified {len(manifest['sha256_manifest'])} frozen SHA-256 hashes from {manifest['frozen_utc']}", flush=True)

    # 2. Track 1 Baseline T0: I-SPY2 Internal Locked Test (N=141), I-SPY1 (N=158), Duke NAT (N=240)
    ispy2_sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_test_meta = ispy2_sp[ispy2_sp["split"] == "internal_test"].reset_index(drop=True)
    ispy2_pk = pd.read_parquet(proc / "ispy2_t0_pk_features.parquet")
    infer_track1_cohort(root, "ispy2_t0_internal_test", ispy2_test_meta, ispy2_pk, proc / "ispy2_t0", out_dir)

    ispy1_meta = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    ispy1_pk = pd.read_parquet(proc / "ispy1_t0_pk_features.parquet")
    infer_track1_cohort(root, "ispy1_t0_post_audit", ispy1_meta, ispy1_pk, proc / "ispy1_t0", out_dir)

    duke_meta = pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")
    duke_pk = pd.read_parquet(proc / "duke_t0_pk_features.parquet")
    infer_track1_cohort(root, "duke_t0_post_audit", duke_meta, duke_pk, proc / "duke_t0", out_dir)

    # 3. Track 2 Longitudinal: I-SPY2 Internal Locked Test (N=114) & I-SPY1 (N=133)
    ispy2_long = pd.read_parquet(proc / "ispy2_longitudinal_t0_t1_features.parquet")
    ispy2_reg = pd.read_parquet(proc / "ispy2_longitudinal_real_regimen_timing_v3.parquet")[
        ["patient_key", "delta_t_days"] + DRUG_CLASS_COLS_V3
    ]
    ispy2_l_test = (
        ispy2_long[ispy2_long["split"] == "internal_test"]
        .drop(columns=[c for c in ispy2_long.columns if "pcr" in c.lower()], errors="ignore")
        .merge(ispy2_pk[["patient_key"] + HABITAT_3D_COLS_V3], on="patient_key", how="inner")
        .merge(ispy2_reg, on="patient_key", how="inner")
        .reset_index(drop=True)
    )
    infer_track2_cohort(root, "track2_with_3dhab", "ispy2_longitudinal_internal_test", ispy2_l_test, out_dir)
    infer_track2_cohort(root, "track2_universal", "ispy2_longitudinal_universal_internal_test", ispy2_l_test, out_dir)

    ispy1_long = pd.read_parquet(proc / "ispy1_longitudinal_t1_t2_features.parquet")
    ispy1_reg = pd.read_parquet(proc / "ispy1_real_regimen_v3.parquet")
    safe_ispy1_meta = ispy1_meta.drop(columns=[c for c in ispy1_meta.columns if "pcr" in c.lower()], errors="ignore")
    ispy1_l_df = (
        safe_ispy1_meta.merge(ispy1_pk[["patient_key"] + HABITAT_3D_COLS_V3], on="patient_key", how="inner")
        .merge(ispy1_long, on=["patient_key", "pid"], how="inner")
        .merge(ispy1_reg[["patient_key"] + DRUG_CLASS_COLS_V3], on="patient_key", how="inner")
        .reset_index(drop=True)
    )
    infer_track2_cohort(root, "track2_with_3dhab", "ispy1_longitudinal_post_audit", ispy1_l_df, out_dir)
    infer_track2_cohort(root, "track2_universal", "ispy1_longitudinal_universal_post_audit", ispy1_l_df, out_dir)

    # 4. FRESH UNTOUCHED 4TH COHORT: Breast-MRI-NACT-Pilot (BLINDED — ZERO OUTCOMES EXIST IN INPUT!)
    nact_path = proc / "nact_pilot_longitudinal_blinded_v3.parquet"
    if nact_path.exists():
        nact_df = pd.read_parquet(nact_path)
        infer_track2_cohort(root, "track2_universal", "nact_pilot_fresh_confirmatory", nact_df, out_dir)

    print(f"[Gate G5a] All frozen inference completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
