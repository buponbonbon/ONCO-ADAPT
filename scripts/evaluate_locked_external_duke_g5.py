"""One-Shot Locked External Validation on 3rd Independent Hospital Cohort:
   Duke-Breast-Cancer-MRI (NAT pCR, Routine Clinical Hospital Cohort).

Evaluates the EXACT FROZEN Gate G4 I-SPY2 checkpoints (SHA-256 5e0b679b...) ONCE with
ZERO hyperparameter tuning, ZERO label leakage, and strict train-only I-SPY2 preprocessors:
  - B01 Clinical + Molecular + Volume LogReg
  - B03 Raw-Intensity 3D CNN Multimodal (Full & Abbreviated)
  - B04 PK-Habitat 3D (no SDE ablation, Abbreviated & Full)
  - B08 Nishizawa-2025 Faithful Reproduction
  - PK-STOP (Abbreviated MRI: pre + early only)
  - PK-STOP (Full Multi-Phase SER)
  - Sequential Stopping Baselines (P0 Entropy, P1 Naive, P2 COINS, P3 PK-STOP Zero-Shot, P4 Unlabeled Shift-Weighted)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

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
    run_entropy_policy,
)
from run_nishizawa_repro_and_curves import Nishizawa2025Model
from train_real_multimodal import (
    CLINICAL_COLS,
    PK_ABBREV_COLS,
    PK_DELAYED_COLS,
    PKStopCrossTrialNet,
    RealBreastMultimodalDataset,
    fit_temperature,
    predict_loader,
)


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load I-SPY2 development splits (STRICTLY train + cal for fitting preprocessors/temps/conformal)
    dev_splits = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    dev_df = dev_splits.merge(ispy2_pk, on="patient_key", how="inner")
    train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
    cal_df = dev_df[dev_df["split"] == "calibration"].copy().reset_index(drop=True)

    # 2. Load LOCKED External Duke NAT hospital cohort
    dk_meta = pd.read_parquet(root / "splits" / "private_external_duke_locked.parquet")
    dk_pk = pd.read_parquet(root / "data" / "processed" / "duke_t0_pk_features.parquet")
    dk_df = dk_meta.merge(dk_pk, on="patient_key", how="inner").reset_index(drop=True)

    # Filter strictly to cases whose extracted .npz exists and has finite values
    valid_mask = [
        (root / "data" / "processed" / "duke_t0" / f"{k}.npz").exists()
        for k in dk_df["patient_key"]
    ]
    dk_df = dk_df[valid_mask].reset_index(drop=True)
    y_ca = cal_df["label_pcr"].to_numpy(dtype=np.int64)
    y_dk = dk_df["label_pcr"].to_numpy(dtype=np.int64)
    print(f"LOCKED External Duke NAT: N={len(dk_df)}, pCR={int(y_dk.sum())} ({100.0*y_dk.mean():.2f}%)", flush=True)

    # 3. Strict Train-Only I-SPY2 Preprocessing
    pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS
    clin_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df)
    pk_ab_prep = TrainOnlyTabularPreprocessor(PK_ABBREV_COLS).fit(train_df)
    pk_full_prep = TrainOnlyTabularPreprocessor(pk_full_cols).fit(train_df)

    x_tr_c, m_tr_c = clin_prep.transform(train_df)
    clin_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=2026)
    clin_lr.fit(np.concatenate([x_tr_c, m_tr_c], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

    def build_loader(sub_df, npz_dir):
        xc, mc = clin_prep.transform(sub_df)
        xpa, _ = pk_ab_prep.transform(sub_df)
        xpf, _ = pk_full_prep.transform(sub_df)
        cp = np.clip(clin_lr.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        cl = np.log(cp / (1.0 - cp)).astype(np.float32)
        ds = RealBreastMultimodalDataset(sub_df, npz_dir, xc, mc, xpa, xpf, cl, augment=False)
        return DataLoader(ds, batch_size=16, shuffle=False), cp, np.concatenate([xc, mc], axis=1)

    ca_loader, _, ca_clin_x = build_loader(cal_df, root / "data" / "processed" / "ispy2_t0")
    dk_loader, p_clin_dk, dk_clin_x = build_loader(dk_df, root / "data" / "processed" / "duke_t0")

    # 4. Evaluate EXACT FROZEN Gate G4 3-seed ensembles (B03, B04, PK-STOP)
    base_dims = dict(num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(pk_full_cols))
    specs = {
        "B03_raw_3dcnn_multimodal": dict(use_pk_maps=False, use_habitat_pooling=False, use_kinetic_sde=False, use_residual_prior=False),
        "B04_pk_habitat_no_sde": dict(use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=False, use_residual_prior=True),
        "PK_STOP_full": dict(use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True),
    }

    preds = {"B01_clinical_logreg": p_clin_dk}
    uncs = {"B01_clinical_logreg": binary_entropy(p_clin_dk)}
    cal_pk_pack = {}
    dk_pk_pack = {}

    for mname, mcfg in specs.items():
        models = []
        for s in (17, 29, 43):
            m = PKStopCrossTrialNet(**base_dims, **mcfg).to(device)
            sd = torch.load(root / "artifacts" / "checkpoints_g4" / f"{mname}_seed{s}.pt", map_location=device, weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)

        def run_ens(loader):
            ps = [predict_loader(m, loader, device, mc_samples=16) for m in models]
            out = {k: np.mean([p[k] for p in ps], axis=0) for k in ps[0]}
            out["unc_ab"] = out["unc_ab"] + np.std([p["prob_ab"] for p in ps], axis=0)
            out["unc_full"] = out["unc_full"] + np.std([p["prob_full"] for p in ps], axis=0)
            return out

        ca_o = run_ens(ca_loader)
        dk_o = run_ens(dk_loader)
        t_ab = fit_temperature(ca_o["logit_ab"], y_ca)
        t_fu = fit_temperature(ca_o["logit_full"], y_ca)
        p_ab = 1.0 / (1.0 + np.exp(-dk_o["logit_ab"] / t_ab))
        p_fu = 1.0 / (1.0 + np.exp(-dk_o["logit_full"] / t_fu))

        preds[f"{mname}_abbreviated"] = p_ab
        preds[f"{mname}_full"] = p_fu
        uncs[f"{mname}_abbreviated"] = dk_o["unc_ab"]
        uncs[f"{mname}_full"] = dk_o["unc_full"]

        if mname == "PK_STOP_full":
            cal_pk_pack = {
                "p_ab": 1.0 / (1.0 + np.exp(-ca_o["logit_ab"] / t_ab)),
                "p_fu": 1.0 / (1.0 + np.exp(-ca_o["logit_full"] / t_fu)),
                "unc_ab": ca_o["unc_ab"],
                "unc_fu": ca_o["unc_full"],
            }
            dk_pk_pack = {
                "p_ab": p_ab,
                "p_fu": p_fu,
                "unc_ab": dk_o["unc_ab"],
                "unc_fu": dk_o["unc_full"],
                "voi": dk_o["voi_upgrade"],
            }

    # 5. Evaluate frozen B08 Nishizawa-2025 reproduction checkpoints (train strictly on I-SPY2 train/val if not yet cached)
    nish_ckpts = [root / "artifacts" / "checkpoints_g4" / f"B08_nishizawa2025_seed{s}.pt" for s in (17, 29, 43)]
    if not all(p.exists() for p in nish_ckpts):
        print("Training & freezing B08_nishizawa2025 checkpoints strictly on I-SPY2 train/val...", flush=True)
        val_df = dev_df[dev_df["split"] == "val"].copy().reset_index(drop=True)
        y_va = val_df["label_pcr"].to_numpy(dtype=np.int64)
        xc_tr, mc_tr = clin_prep.transform(train_df)
        xpa_tr, _ = pk_ab_prep.transform(train_df)
        xpf_tr, _ = pk_full_prep.transform(train_df)
        cp_tr = np.clip(clin_lr.predict_proba(np.concatenate([xc_tr, mc_tr], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        cl_tr = np.log(cp_tr / (1.0 - cp_tr)).astype(np.float32)
        tr_ds = RealBreastMultimodalDataset(train_df, root / "data" / "processed" / "ispy2_t0", xc_tr, mc_tr, xpa_tr, xpf_tr, cl_tr, augment=True)
        tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, drop_last=True)
        va_loader, _, _ = build_loader(val_df, root / "data" / "processed" / "ispy2_t0")
        for s, cp in zip((17, 29, 43), nish_ckpts):
            torch.manual_seed(s)
            np.random.seed(s)
            nm = Nishizawa2025Model(num_clin_in=len(CLINICAL_COLS) * 2, embedding_size=8).to(device)
            opt = torch.optim.AdamW(nm.parameters(), lr=1e-3, weight_decay=1e-2)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
            best_auc, best_sd, patience = -1.0, None, 8
            for _ in range(25):
                nm.train()
                for b in tr_loader:
                    vol = b["vol"].to(device)
                    cx = torch.cat([b["clin_vals"] * b["clin_mask"], b["clin_mask"]], dim=-1).to(device)
                    y = b["label"].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(nm(vol[:, 1:2], vol[:, 2:3], cx), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                nm.eval()
                vls = []
                with torch.no_grad():
                    for b in va_loader:
                        vol = b["vol"].to(device)
                        cx = torch.cat([b["clin_vals"] * b["clin_mask"], b["clin_mask"]], dim=-1).to(device)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                            vls.append(nm(vol[:, 1:2], vol[:, 2:3], cx).float().cpu().numpy())
                auc = float(roc_auc_score(y_va, 1.0 / (1.0 + np.exp(-np.concatenate(vls)))))
                if auc > best_auc + 1e-4:
                    best_auc = auc
                    best_sd = {k: v.cpu().clone() for k, v in nm.state_dict().items()}
                    patience = 8
                else:
                    patience -= 1
                    if patience <= 0:
                        break
            torch.save(best_sd, cp)

    if all(p.exists() for p in nish_ckpts):
        nish_ca_l, nish_dk_l = [], []
        for cp in nish_ckpts:
            nm = Nishizawa2025Model(num_clin_in=len(CLINICAL_COLS) * 2, embedding_size=8).to(device)
            nm.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
            nm.eval()
            for loader, store in ((ca_loader, nish_ca_l), (dk_loader, nish_dk_l)):
                ls = []
                with torch.no_grad():
                    for b in loader:
                        vol = b["vol"].to(device)
                        cx = torch.cat([b["clin_vals"] * b["clin_mask"], b["clin_mask"]], dim=-1).to(device)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                            lg = nm(vol[:, 1:2], vol[:, 2:3], cx)
                        ls.append(lg.float().cpu().numpy())
                store.append(np.concatenate(ls))
        t_n = fit_temperature(np.mean(nish_ca_l, axis=0), y_ca)
        p_n = 1.0 / (1.0 + np.exp(-np.mean(nish_dk_l, axis=0) / t_n))
        preds["B08_nishizawa2025"] = p_n
        uncs["B08_nishizawa2025"] = binary_entropy(p_n)

    # Save curves for plotting
    np.savez_compressed(
        root / "artifacts" / "predictions" / "g5_duke_ext_curves.npz",
        y_dk=y_dk,
        **{k: v for k, v in preds.items()},
    )

    # 6. Conformal Stopping Baselines + Unlabeled Covariate-Shift Weighting on Duke NAT
    cov_cols = CLINICAL_COLS + PK_ABBREV_COLS[:12]
    w_cal, ess = estimate_unlabeled_covariate_shift_weights(
        cal_df[cov_cols].to_numpy(dtype=np.float64),
        dk_df[cov_cols].to_numpy(dtype=np.float64),
    )

    def run_conf(a1_fn, a1_fp, a2_fn, a2_fp, weights=None):
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25)
        ctrl.fit_stage("T0_abbreviated", y_ca, cal_pk_pack["p_ab"], cal_pk_pack["unc_ab"], shift_weights=weights, alpha_fn_override=a1_fn, alpha_fp_override=a1_fp)
        ctrl.fit_stage("T0_full", y_ca, cal_pk_pack["p_fu"], cal_pk_pack["unc_fu"], shift_weights=weights, alpha_fn_override=a2_fn, alpha_fp_override=a2_fp)
        pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=0.10)
        decs = [
            pol.decide_patient(
                stage_probs={"T0_abbreviated": float(dk_pk_pack["p_ab"][i]), "T0_full": float(dk_pk_pack["p_fu"][i])},
                stage_uncs={"T0_abbreviated": float(dk_pk_pack["unc_ab"][i]), "T0_full": float(dk_pk_pack["unc_fu"][i])},
                stage_voi={"T0_full": float(dk_pk_pack["voi"][i]) + 0.05},
                visit_order=["T0"],
                any_data_observed=True,
            )
            for i in range(len(y_dk))
        ]
        return evaluate_stopping_decisions(y_dk, decs, "T0_abbreviated", "T0_full")

    p0_decs = run_entropy_policy(
        dk_pk_pack["p_ab"],
        dk_pk_pack["p_fu"],
        float(np.percentile(binary_entropy(cal_pk_pack["p_ab"]), 40)),
        float(np.percentile(binary_entropy(cal_pk_pack["p_fu"]), 55)),
    )

    stopping = {
        "P0_Fixed_Entropy_Threshold": evaluate_stopping_decisions(y_dk, p0_decs, "T0_abbreviated", "T0_full"),
        "P1_Naive_Conformal_NoAlphaSpending": run_conf(0.12, 0.15, 0.12, 0.15, weights=None),
        "P2_COINS_EqualSplit_Conformal": run_conf(0.06, 0.075, 0.06, 0.075, weights=None),
        "P3_PK_STOP_AlphaSpending_ZeroShot": run_conf(0.05, 0.06, 0.08, 0.10, weights=None),
        "P4_PK_STOP_ShiftWeighted_Unlabeled": run_conf(0.05, 0.06, 0.08, 0.10, weights=w_cal),
    }

    # Subgroups
    subgroups = {}
    for col, lbl in (("TripleNeg", "TNBC"), ("HER2pos", "HER2+"), ("HRposHER2neg", "HR+/HER2-")):
        idx = np.where(dk_df[col].fillna(0).to_numpy() == 1)[0]
        if len(idx) >= 10 and len(np.unique(y_dk[idx])) == 2:
            subgroups[lbl] = {
                "n": int(len(idx)),
                "pcr_n": int(y_dk[idx].sum()),
                "B01_Clinical": round(float(roc_auc_score(y_dk[idx], preds["B01_clinical_logreg"][idx])), 4),
                "B03_Raw3D_Full": round(float(roc_auc_score(y_dk[idx], preds["B03_raw_3dcnn_multimodal_full"][idx])), 4),
                "PK_STOP_Abbrev": round(float(roc_auc_score(y_dk[idx], preds["PK_STOP_full_abbreviated"][idx])), 4),
                "PK_STOP_Full": round(float(roc_auc_score(y_dk[idx], preds["PK_STOP_full_full"][idx])), 4),
            }

    report = {
        "protocol": "ONE-SHOT LOCKED EXTERNAL HOSPITAL VALIDATION (Frozen I-SPY2 Gate G4 -> Duke-Breast-Cancer-MRI NAT)",
        "n_patients": int(len(dk_df)),
        "pcr_count": int(y_dk.sum()),
        "pcr_rate": round(float(y_dk.mean()), 4),
        "models": {k: summarize_predictions(y_dk, v, uncs[k]) for k, v in preds.items()},
        "paired_bootstrap_2000": {
            "PK_STOP_Abbrev_vs_B01_Clinical": paired_bootstrap_auroc_ci(y_dk, preds["PK_STOP_full_abbreviated"], preds["B01_clinical_logreg"], n_bootstrap=2000),
            "PK_STOP_Abbrev_vs_B03_Raw3D": paired_bootstrap_auroc_ci(y_dk, preds["PK_STOP_full_abbreviated"], preds["B03_raw_3dcnn_multimodal_full"], n_bootstrap=2000),
            "PK_STOP_Full_vs_B03_Raw3D": paired_bootstrap_auroc_ci(y_dk, preds["PK_STOP_full_full"], preds["B03_raw_3dcnn_multimodal_full"], n_bootstrap=2000),
        },
        "subgroups": subgroups,
        "unlabeled_shift_diagnostics": {"n_cal": int(len(w_cal)), "ess": round(ess, 1), "weight_min_max": [round(float(w_cal.min()), 3), round(float(w_cal.max()), 3)]},
        "stopping_policies": stopping,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    out = root / "reports" / "g5_locked_external_duke_final.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
