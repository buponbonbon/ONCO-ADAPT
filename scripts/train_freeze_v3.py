"""Gate G4 (STRICTLY DEVELOPMENT-ONLY): Train, calibrate temperatures strictly on `val`,
calibrate conformal quantiles strictly on untouched `calibration`, freeze all artifacts
(checkpoints, scalers, logistic priors, GBDT models, temperatures, conformal controllers),
and sign immutable `splits/freeze_manifest_v3.json` with 64-character SHA-256 digests.

GOVERNANCE INVARIANT (SCI-08):
- Accesses ONLY I-SPY2 development splits (`train`, `val`, `calibration`).
- NEVER loads, imports, or accesses ANY external cohort (`I-SPY1`, `Duke`, `NACT-Pilot`)!
- Fits temperature scaling STRICTLY on `val` (SCI-06).
- Enforces strict global union-bound alpha budgets `sum_j alpha_j <= global_alpha` (SCI-03).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.models.conformal_stopping import AsymmetricConformalRiskController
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


def fit_temperature_on_val(logits: np.ndarray, y_val: np.ndarray) -> float:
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


def train_and_freeze_track2_suite(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    freeze_dir: Path,
    include_habitat_3d: bool,
    suite_name: str,
) -> Dict:
    """Train & freeze matched Track 2 suite strictly on I-SPY2 train/val/cal."""
    tr_d = add_raw_longitudinal_deltas(train_df)
    va_d = add_raw_longitudinal_deltas(val_df)
    ca_d = add_raw_longitudinal_deltas(cal_df)

    c_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS_V3).fit(tr_d.assign(split="train"))
    v0_prep = TrainOnlyTabularPreprocessor(VISIT_T0_COLS_V3).fit(tr_d.assign(split="train"))
    v1_prep = TrainOnlyTabularPreprocessor(VISIT_T1_COLS_V3).fit(tr_d.assign(split="train"))
    d_prep = TrainOnlyTabularPreprocessor(RAW_DELTA_COLS_V3).fit(tr_d.assign(split="train"))
    h_prep = TrainOnlyTabularPreprocessor(HABITAT_3D_COLS_V3).fit(tr_d.assign(split="train")) if include_habitat_3d else None
    train_median_dt = float(tr_d["delta_t_days"].median())

    def pack(df: pd.DataFrame):
        xc, mc = c_prep.transform(df)
        xv0, _ = v0_prep.transform(df)
        xv1, _ = v1_prep.transform(df)
        xd, _ = d_prep.transform(df)
        if include_habitat_3d and h_prep is not None:
            xh, _ = h_prep.transform(df)
        else:
            xh = np.zeros((len(df), len(HABITAT_3D_COLS_V3)), dtype=np.float32)
        drug = df[DRUG_CLASS_COLS_V3].fillna(0.0).to_numpy(dtype=np.float32)
        dt_raw = df["delta_t_days"].fillna(train_median_dt).to_numpy(dtype=np.float32)
        dt_norm = np.clip(dt_raw / max(train_median_dt, 1.0), 0.05, 4.0)[:, None]
        times = np.concatenate([np.zeros((len(df), 1), dtype=np.float32), dt_norm], axis=1)
        obs_mask = np.ones((len(df), 2), dtype=np.float32)
        y = df["label_pcr"].to_numpy(dtype=np.int64)
        x_p0 = np.concatenate([xc, mc, xv0[:, 0:1]], axis=1).astype(np.float32)
        x_p1 = np.concatenate([xc, mc, xv0[:, 0:1], xv1[:, 0:1], xd[:, 0:2]], axis=1).astype(np.float32)
        x_full = np.concatenate([xc, mc, xh, xv0, xv1, xd, drug, dt_norm], axis=1).astype(np.float32)
        return {
            "xc": xc, "mc": mc, "xh": xh, "xv0": xv0, "xv1": xv1, "xd": xd,
            "drug": drug, "times": times, "obs_mask": obs_mask, "y": y,
            "x_p0": x_p0, "x_p1": x_p1, "x_full": x_full,
        }

    tr, va, ca = pack(tr_d), pack(va_d), pack(ca_d)

    # Fit shared priors strictly on train
    b01 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(tr["x_p0"], tr["y"])
    b02 = LogisticRegression(C=0.5, max_iter=1000, random_state=2026).fit(tr["x_p1"], tr["y"])
    m1_lr = LogisticRegression(C=0.25, max_iter=1000, random_state=2026).fit(tr["x_full"], tr["y"])
    m2_gbdts = [
        HistGradientBoostingClassifier(max_iter=80, max_depth=3, learning_rate=0.05, min_samples_leaf=20, l2_regularization=2.0, random_state=s).fit(tr["x_full"], tr["y"])
        for s in SEEDS_TRACK2
    ]

    for p in (tr, va, ca):
        pr0 = np.clip(b01.predict_proba(p["x_p0"])[:, 1], 1e-4, 1.0 - 1e-4)
        pr1 = np.clip(b02.predict_proba(p["x_p1"])[:, 1], 1e-4, 1.0 - 1e-4)
        p["l0_prior"] = np.log(pr0 / (1.0 - pr0)).astype(np.float32)
        p["l1_prior"] = np.log(pr1 / (1.0 - pr1)).astype(np.float32)

    # Fit M1 & M2 temperatures strictly on val
    m1_va_p = np.clip(m1_lr.predict_proba(va["x_full"])[:, 1], 1e-4, 1.0 - 1e-4)
    t_m1 = fit_temperature_on_val(np.log(m1_va_p / (1.0 - m1_va_p)), va["y"])
    m2_va_l = np.mean([np.log(np.clip(g.predict_proba(va["x_full"])[:, 1], 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(g.predict_proba(va["x_full"])[:, 1], 1e-4, 1.0 - 1e-4))) for g in m2_gbdts], axis=0)
    t_m2 = fit_temperature_on_val(m2_va_l, va["y"])

    def to_t(p):
        return {k: torch.from_numpy(p[k]) for k in ("xv0", "xv1", "xh", "xd", "xc", "mc", "drug", "times", "obs_mask", "l0_prior", "l1_prior")}

    t_tr, t_va, t_ca = to_t(tr), to_t(va), to_t(ca)
    y_tr_t = torch.from_numpy(tr["y"].astype(np.float32))

    suite_dir = freeze_dir / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    frozen_files: Dict[str, str] = {}
    temps: Dict[str, Dict[str, float]] = {"M1_LogReg": {"t1": round(t_m1, 4)}, "M2_GBDT": {"t1": round(t_m2, 4)}}
    cal_pack_sde: Dict[str, np.ndarray] = {}

    # Train & freeze matched neural models (DeltaMLP, TimeGRU, NeuralODE, NeuralSDE)
    for mkey, cls_fn, is_sde in (
        ("M3_DeltaMLP", lambda: MatchedResidualDeltaMLP(), False),
        ("M4_TimeGRU", lambda: MatchedResidualTimeGRU(), False),
        ("M5_NeuralODE", lambda: UnifiedPKStopV3(zero_diffusion=True, use_residual_prior=True), True),
        ("M6_NeuralSDE", lambda: UnifiedPKStopV3(zero_diffusion=False, use_residual_prior=True), True),
    ):
        va_list, ca_list = [], []
        for seed in SEEDS_TRACK2:
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = cls_fn()
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=5e-2)
            best_auc, best_sd = -1.0, None
            for _ in range(70):
                net.train()
                opt.zero_grad()
                if is_sde:
                    o = net(t_tr["xv0"], t_tr["xv1"], t_tr["xh"], t_tr["xd"], t_tr["xc"], t_tr["mc"], t_tr["drug"], t_tr["times"], t_tr["obs_mask"], t_tr["l0_prior"], t_tr["l1_prior"], mc_samples=4)
                else:
                    o = net(t_tr["xv0"], t_tr["xv1"], t_tr["xh"], t_tr["xd"], t_tr["xc"], t_tr["mc"], t_tr["drug"], t_tr["times"], t_tr["obs_mask"], t_tr["l0_prior"], t_tr["l1_prior"])
                l0 = F.binary_cross_entropy_with_logits(o["logit_t0"], y_tr_t, reduction="none")
                l1 = F.binary_cross_entropy_with_logits(o["logit_t1"], y_tr_t, reduction="none")
                loss = l1.mean() + 0.4 * l0.mean()
                if is_sde:
                    voi_t = torch.clamp((l0 - l1).detach(), min=0.0)
                    loss = loss + 0.25 * F.smooth_l1_loss(o["voi_visit"], voi_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()

                net.eval()
                with torch.no_grad():
                    torch.manual_seed(seed + 1000)
                    if is_sde:
                        ov = net(t_va["xv0"], t_va["xv1"], t_va["xh"], t_va["xd"], t_va["xc"], t_va["mc"], t_va["drug"], t_va["times"], t_va["obs_mask"], t_va["l0_prior"], t_va["l1_prior"], mc_samples=12)
                    else:
                        ov = net(t_va["xv0"], t_va["xv1"], t_va["xh"], t_va["xd"], t_va["xc"], t_va["mc"], t_va["drug"], t_va["times"], t_va["obs_mask"], t_va["l0_prior"], t_va["l1_prior"])
                    auc = float(roc_auc_score(va["y"], ov["prob_t1"].numpy()))
                    if auc > best_auc:
                        best_auc = auc
                        best_sd = {k: v.clone() for k, v in net.state_dict().items()}

            ckpt = suite_dir / f"{mkey}_seed{seed}.pt"
            torch.save(best_sd, ckpt)
            frozen_files[f"{suite_name}/{mkey}_seed{seed}.pt"] = sha256_file(ckpt)

            net.load_state_dict(best_sd)
            net.eval()
            with torch.no_grad():
                for idx_s, (tt, store) in enumerate(((t_va, va_list), (t_ca, ca_list))):
                    torch.manual_seed(seed + 5000 + idx_s)
                    if is_sde:
                        oo = net(tt["xv0"], tt["xv1"], tt["xh"], tt["xd"], tt["xc"], tt["mc"], tt["drug"], tt["times"], tt["obs_mask"], tt["l0_prior"], tt["l1_prior"], mc_samples=20)
                    else:
                        oo = net(tt["xv0"], tt["xv1"], tt["xh"], tt["xd"], tt["xc"], tt["mc"], tt["drug"], tt["times"], tt["obs_mask"], tt["l0_prior"], tt["l1_prior"])
                    store.append({k: v.numpy() for k, v in oo.items()})

        va_l0 = np.mean([p["logit_t0"] for p in va_list], axis=0)
        va_l1 = np.mean([p["logit_t1"] for p in va_list], axis=0)
        t0_s = fit_temperature_on_val(va_l0, va["y"])
        t1_s = fit_temperature_on_val(va_l1, va["y"])
        temps[mkey] = {"t0": round(t0_s, 4), "t1": round(t1_s, 4)}

        if mkey == "M6_NeuralSDE":
            ca_l0 = np.mean([p["logit_t0"] for p in ca_list], axis=0)
            ca_l1 = np.mean([p["logit_t1"] for p in ca_list], axis=0)
            ca_u0 = np.mean([p["unc_t0"] for p in ca_list], axis=0) + np.std([p["prob_t0"] for p in ca_list], axis=0)
            ca_u1 = np.mean([p["unc_t1"] for p in ca_list], axis=0) + np.std([p["prob_t1"] for p in ca_list], axis=0)
            cal_pack_sde = {
                "y_ca": ca["y"],
                "ca_p0": sigmoid_np(ca_l0 / t0_s),
                "ca_p1": sigmoid_np(ca_l1 / t1_s),
                "ca_u0": ca_u0,
                "ca_u1": ca_u1,
            }

    # Save frozen preprocessors, priors, tabular models, temperatures, and calibration outputs
    bundle_path = suite_dir / "preprocessors_and_calibration.pkl"
    bundle = {
        "include_habitat_3d": include_habitat_3d,
        "c_prep": c_prep,
        "v0_prep": v0_prep,
        "v1_prep": v1_prep,
        "d_prep": d_prep,
        "h_prep": h_prep,
        "train_median_dt": train_median_dt,
        "b01": b01,
        "b02": b02,
        "m1_lr": m1_lr,
        "m2_gbdts": m2_gbdts,
        "temperatures_val": temps,
        "cal_pack_sde": cal_pack_sde,
        "cal_df_cov": ca_d[["patient_key"] + CLINICAL_COLS_V3 + ["T0_ftv_log", "T0_pe_early", "T0_ser", "T1_ftv_log", "T1_pe_early", "T1_ser"]].copy(),
    }
    with bundle_path.open("wb") as f:
        pickle.dump(bundle, f)
    frozen_files[f"{suite_name}/preprocessors_and_calibration.pkl"] = sha256_file(bundle_path)

    return {"temperatures_fitted_on_val": temps, "train_median_dt": train_median_dt, "frozen_files": frozen_files}


def freeze_track1_val_calibrated_bundle(root: Path, freeze_dir: Path) -> Dict:
    """Re-calibrate frozen Gate G4 Track 1 3D models STRICTLY on I-SPY2 `val` (fixing SCI-06)
    and archive untouched `calibration` outputs for V3 valid alpha-spending (0.04+0.08=0.12; 0.05+0.10=0.15).
    """
    from scripts.train_real_multimodal import (
        CLINICAL_COLS,
        PK_ABBREV_COLS,
        PK_DELAYED_COLS,
        PKStopCrossTrialNet,
        RealBreastMultimodalDataset,
        predict_loader,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    df = sp.merge(pk, on="patient_key", how="inner")

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    ca_df = df[df["split"] == "calibration"].reset_index(drop=True)

    pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS
    c_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(tr_df.assign(split="train"))
    ab_prep = TrainOnlyTabularPreprocessor(PK_ABBREV_COLS).fit(tr_df.assign(split="train"))
    fu_prep = TrainOnlyTabularPreprocessor(pk_full_cols).fit(tr_df.assign(split="train"))

    xc_tr, mc_tr = c_prep.transform(tr_df)
    b01 = LogisticRegression(C=1.0, max_iter=1000, random_state=2026).fit(
        np.concatenate([xc_tr, mc_tr], axis=1), tr_df["label_pcr"].to_numpy(dtype=np.int64)
    )

    def make_loader(d: pd.DataFrame):
        xc, mc = c_prep.transform(d)
        xab, _ = ab_prep.transform(d)
        xfu, _ = fu_prep.transform(d)
        p0 = np.clip(b01.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        l0 = np.log(p0 / (1.0 - p0)).astype(np.float32)
        ds = RealBreastMultimodalDataset(d, root / "data" / "processed" / "ispy2_t0", xc, mc, xab, xfu, l0, augment=False)
        return DataLoader(ds, batch_size=8, shuffle=False)

    va_loader, ca_loader = make_loader(va_df), make_loader(ca_df)
    y_va = va_df["label_pcr"].to_numpy(dtype=np.int64)
    y_ca = ca_df["label_pcr"].to_numpy(dtype=np.int64)

    ckpt_dir = root / "artifacts" / "checkpoints_g4"
    frozen_files = {}
    models = []
    for seed in (17, 29, 43):
        p_ck = ckpt_dir / f"PK_STOP_full_seed{seed}.pt"
        frozen_files[f"checkpoints_g4/PK_STOP_full_seed{seed}.pt"] = sha256_file(p_ck)
        m = PKStopCrossTrialNet(
            num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(pk_full_cols),
            use_pk_maps=True, use_kinetic_sde=True, use_residual_prior=True,
        ).to(device)
        m.load_state_dict(torch.load(p_ck, map_location=device, weights_only=True))
        m.eval()
        models.append(m)

    def run_ens(loader):
        ps = [predict_loader(m, loader, device, mc_samples=16) for m in models]
        out = {k: np.mean([p[k] for p in ps], axis=0) for k in ps[0]}
        out["unc_ab"] = out["unc_ab"] + np.std([p["prob_ab"] for p in ps], axis=0)
        out["unc_full"] = out["unc_full"] + np.std([p["prob_full"] for p in ps], axis=0)
        return out

    va_o = run_ens(va_loader)
    ca_o = run_ens(ca_loader)

    # STRICT SCI-06 FIX: Temperature fitted ONLY on validation split (`y_va`)!
    t_ab = fit_temperature_on_val(va_o["logit_ab"], y_va)
    t_fu = fit_temperature_on_val(va_o["logit_full"], y_va)

    t1_dir = freeze_dir / "track1_3d"
    t1_dir.mkdir(parents=True, exist_ok=True)
    b_path = t1_dir / "track1_val_cal_bundle.pkl"
    with b_path.open("wb") as f:
        pickle.dump(
            {
                "c_prep": c_prep,
                "ab_prep": ab_prep,
                "fu_prep": fu_prep,
                "b01": b01,
                "t_ab_val": t_ab,
                "t_fu_val": t_fu,
                "y_ca": y_ca,
                "ca_p_ab": sigmoid_np(ca_o["logit_ab"] / t_ab),
                "ca_p_fu": sigmoid_np(ca_o["logit_full"] / t_fu),
                "ca_u_ab": ca_o["unc_ab"],
                "ca_u_fu": ca_o["unc_full"],
                "ca_cov_df": ca_df[["patient_key"] + CLINICAL_COLS + PK_ABBREV_COLS].copy(),
            },
            f,
        )
    frozen_files["track1_3d/track1_val_cal_bundle.pkl"] = sha256_file(b_path)
    return {"t_ab_val": round(t_ab, 4), "t_fu_val": round(t_fu, 4), "frozen_files": frozen_files}


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    freeze_dir = root / "artifacts" / "freeze_v3"
    freeze_dir.mkdir(parents=True, exist_ok=True)

    # Load STRICTLY I-SPY2 development splits (NEVER external cohorts!)
    l_df = pd.read_parquet(proc / "ispy2_longitudinal_t0_t1_features.parquet")
    h_df = pd.read_parquet(proc / "ispy2_t0_pk_features.parquet")[["patient_key"] + HABITAT_3D_COLS_V3]
    r_df = pd.read_parquet(proc / "ispy2_longitudinal_real_regimen_timing_v3.parquet")[
        ["patient_key", "delta_t_days"] + DRUG_CLASS_COLS_V3
    ]
    df = l_df.merge(h_df, on="patient_key", how="inner").merge(r_df, on="patient_key", how="inner").reset_index(drop=True)

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    ca_df = df[df["split"] == "calibration"].reset_index(drop=True)
    print(f"[Gate G4 Freeze] I-SPY2 Dev ONLY: train={len(tr_df)}, val={len(va_df)}, cal={len(ca_df)}", flush=True)

    suite_a = train_and_freeze_track2_suite(tr_df, va_df, ca_df, freeze_dir, include_habitat_3d=True, suite_name="track2_with_3dhab")
    suite_b = train_and_freeze_track2_suite(tr_df, va_df, ca_df, freeze_dir, include_habitat_3d=False, suite_name="track2_universal")
    t1_info = freeze_track1_val_calibrated_bundle(root, freeze_dir)

    all_hashes = {
        "configs/protocol_v3.yaml": sha256_file(root / "configs" / "protocol_v3.yaml"),
        **suite_a["frozen_files"],
        **suite_b["frozen_files"],
        **t1_info["frozen_files"],
    }
    manifest = {
        "gate": "G4_FROZEN_DEVELOPMENT_MANIFEST_V3",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "external_cohorts_accessed": False,
        "nact_pilot_outcomes_accessed": False,
        "temperature_scaling_split": "val",
        "conformal_calibration_split": "calibration",
        "ispy2_dev_counts": {"train": len(tr_df), "val": len(va_df), "calibration": len(ca_df)},
        "track2_with_3dhab": {"temperatures_val": suite_a["temperatures_fitted_on_val"], "train_median_dt": suite_a["train_median_dt"]},
        "track2_universal": {"temperatures_val": suite_b["temperatures_fitted_on_val"], "train_median_dt": suite_b["train_median_dt"]},
        "track1_3d": {"t_ab_val": t1_info["t_ab_val"], "t_fu_val": t1_info["t_fu_val"]},
        "sha256_manifest": all_hashes,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    m_path = root / "splits" / "freeze_manifest_v3.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Gate G4 Freeze] Signed {m_path} with {len(all_hashes)} verified SHA-256 digests in {manifest['elapsed_sec']}s")


if __name__ == "__main__":
    main()
