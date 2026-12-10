"""Gate G5: One-Shot Locked External Evaluation on TCIA I-SPY1 (N=158) Using Frozen G4 Checkpoints.

Strict zero-leakage protocol:
  - Loads EXACT frozen G4 checkpoints from artifacts/checkpoints_g4/ and verifies SHA-256 hash.
  - Fits preprocessors, clinical prior, temperature scaling, and Alpha-Spending Conformal thresholds
    STRICTLY on I-SPY2 development splits (train / calibration).
  - Unlocks splits/external_lock.json ONLY with verified G4 checkpoint hash.
  - Evaluates ONCE on all 158 unseen I-SPY1 external patients with 2,000-replicate paired bootstrap CIs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from onco_adapt.data.manifest import ExternalLockGuard, TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import paired_bootstrap_auroc_ci, summarize_predictions
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)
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
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Verify frozen G4 report & checkpoint SHA-256 hash
    g4_report = json.loads((root / "reports" / "g5_real_multimodal_results.json").read_text(encoding="utf-8"))
    expected_hash = g4_report["g4_checkpoint_hash_sha256"]

    pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS
    base_dims = dict(num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(pk_full_cols))
    model_specs = {
        "B03_raw_3dcnn_multimodal": dict(
            **base_dims, use_pk_maps=False, use_habitat_pooling=False, use_kinetic_sde=False, use_residual_prior=False
        ),
        "B04_pk_habitat_no_sde": dict(
            **base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=False, use_residual_prior=True
        ),
        "PK_STOP_full": dict(
            **base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True
        ),
    }
    seeds = [17, 29, 43]
    ckpt_dir = root / "artifacts" / "checkpoints_g4"

    hasher = hashlib.sha256()
    ensembles: Dict[str, List[torch.nn.Module]] = {}
    for mname, mcfg in model_specs.items():
        models = []
        for s in seeds:
            p = ckpt_dir / f"{mname}_seed{s}.pt"
            hasher.update(p.read_bytes())
            m = PKStopCrossTrialNet(**mcfg).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.eval()
            models.append(m)
        ensembles[mname] = models

    actual_hash = hasher.hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError(f"G4 checkpoint hash mismatch! expected={expected_hash} actual={actual_hash}")

    # 2. Unlock ExternalLockGuard with verified G4 hash
    guard = ExternalLockGuard(root / "splits" / "external_lock.json")
    guard.unlock_after_g4(actual_hash)
    guard.assert_unlocked_for_final_eval(actual_hash)

    # 3. Fit preprocessors, clinical prior, and calibration strictly on I-SPY2 train/calibration
    dev_splits = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    dev_df = dev_splits.merge(ispy2_pk, on="patient_key", how="inner")

    train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
    cal_df = dev_df[dev_df["split"] == "calibration"].copy().reset_index(drop=True)

    clin_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df)
    pk_ab_prep = TrainOnlyTabularPreprocessor(PK_ABBREV_COLS).fit(train_df)
    pk_full_prep = TrainOnlyTabularPreprocessor(pk_full_cols).fit(train_df)

    x_tr_c, m_tr_c = clin_prep.transform(train_df)
    clin_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=2026)
    clin_lr.fit(np.concatenate([x_tr_c, m_tr_c], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

    # Also fit a clean PK-Biophysical + Clinical Linear Comparator (B02_pk_biophysical_logreg) strictly on train
    x_tr_pf, _ = pk_full_prep.transform(train_df)
    bio_lr = LogisticRegression(C=0.05, max_iter=1000, random_state=2026)
    bio_lr.fit(np.concatenate([x_tr_c, m_tr_c, x_tr_pf], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

    def build_ds(sub_df: pd.DataFrame, npz_dir: Path):
        xc, mc = clin_prep.transform(sub_df)
        xpa, _ = pk_ab_prep.transform(sub_df)
        xpf, _ = pk_full_prep.transform(sub_df)
        c_prob = np.clip(clin_lr.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        b_prob = np.clip(bio_lr.predict_proba(np.concatenate([xc, mc, xpf], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        c_logit = np.log(c_prob / (1.0 - c_prob)).astype(np.float32)
        ds = RealBreastMultimodalDataset(sub_df, npz_dir, xc, mc, xpa, xpf, c_logit, augment=False)
        return ds, c_prob, b_prob

    ca_ds, _, _ = build_ds(cal_df, root / "data" / "processed" / "ispy2_t0")
    ca_loader = DataLoader(ca_ds, batch_size=16, shuffle=False)
    y_ca = cal_df["label_pcr"].to_numpy(dtype=np.int64)

    # Load LOCKED EXTERNAL I-SPY1 (N=158)
    ext_meta = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    ext_pk = pd.read_parquet(root / "data" / "processed" / "ispy1_t0_pk_features.parquet")
    ext_df = ext_meta.merge(ext_pk, on="patient_key", how="inner").reset_index(drop=True)
    ext_ds, ext_clin_prob, ext_bio_prob = build_ds(ext_df, root / "data" / "processed" / "ispy1_t0")
    ext_loader = DataLoader(ext_ds, batch_size=16, shuffle=False)
    y_ext = ext_df["label_pcr"].to_numpy(dtype=np.int64)

    def run_ens(mname: str, loader: DataLoader) -> Dict[str, np.ndarray]:
        preds = [predict_loader(m, loader, device, mc_samples=16) for m in ensembles[mname]]
        out = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
        out["unc_ab"] = out["unc_ab"] + np.std([p["prob_ab"] for p in preds], axis=0)
        out["unc_full"] = out["unc_full"] + np.std([p["prob_full"] for p in preds], axis=0)
        return out

    # Temperature calibration on I-SPY2 cal ONLY, then one-shot inference on I-SPY1 external
    cal_outputs = {}
    ext_outputs = {}
    for mname in model_specs:
        cp = run_ens(mname, ca_loader)
        ep = run_ens(mname, ext_loader)
        t_ab = fit_temperature(cp["logit_ab"], y_ca)
        t_full = fit_temperature(cp["logit_full"], y_ca)
        cp["cal_prob_ab"] = 1.0 / (1.0 + np.exp(-cp["logit_ab"] / t_ab))
        cp["cal_prob_full"] = 1.0 / (1.0 + np.exp(-cp["logit_full"] / t_full))
        ep["cal_prob_ab"] = 1.0 / (1.0 + np.exp(-ep["logit_ab"] / t_ab))
        ep["cal_prob_full"] = 1.0 / (1.0 + np.exp(-ep["logit_full"] / t_full))
        cal_outputs[mname] = cp
        ext_outputs[mname] = ep

    # Assemble metrics table on LOCKED EXTERNAL I-SPY1
    models_res = {
        "B01_clinical_logreg": {
            k: round(v, 4) for k, v in summarize_predictions(y_ext, ext_clin_prob, 1 - np.abs(2 * ext_clin_prob - 1)).items()
        },
        "B02_pk_biophysical_clinical_logreg": {
            k: round(v, 4) for k, v in summarize_predictions(y_ext, ext_bio_prob, 1 - np.abs(2 * ext_bio_prob - 1)).items()
        },
    }
    for mname in model_specs:
        ep = ext_outputs[mname]
        models_res[f"{mname}_abbreviated"] = {
            k: round(v, 4) for k, v in summarize_predictions(y_ext, ep["cal_prob_ab"], ep["unc_ab"]).items()
        }
        models_res[f"{mname}_full"] = {
            k: round(v, 4) for k, v in summarize_predictions(y_ext, ep["cal_prob_full"], ep["unc_full"]).items()
        }

    # Paired 2,000-replicate bootstrap CIs on I-SPY1
    pk_p = ext_outputs["PK_STOP_full"]["cal_prob_full"]
    b04_p = ext_outputs["B04_pk_habitat_no_sde"]["cal_prob_full"]
    raw_p = ext_outputs["B03_raw_3dcnn_multimodal"]["cal_prob_full"]

    b_pk_vs_clin = paired_bootstrap_auroc_ci(y_ext, pk_p, ext_clin_prob, n_bootstrap=2000, seed=2026)
    b_pk_vs_raw = paired_bootstrap_auroc_ci(y_ext, pk_p, raw_p, n_bootstrap=2000, seed=2026)
    b_b04_vs_clin = paired_bootstrap_auroc_ci(y_ext, b04_p, ext_clin_prob, n_bootstrap=2000, seed=2026)
    b_b04_vs_raw = paired_bootstrap_auroc_ci(y_ext, b04_p, raw_p, n_bootstrap=2000, seed=2026)

    # Alpha-Spending Conformal Optimal Stopping (Abbreviated MRI -> Full MRI -> Abstain) calibrated ONLY on I-SPY2 cal
    ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.25)
    ctrl.fit_stage(
        "T0_abbreviated",
        y_ca,
        cal_outputs["PK_STOP_full"]["cal_prob_ab"],
        cal_outputs["PK_STOP_full"]["unc_ab"],
        alpha_fn_override=0.05,
        alpha_fp_override=0.06,
    )
    ctrl.fit_stage(
        "T0_full",
        y_ca,
        cal_outputs["PK_STOP_full"]["cal_prob_full"],
        cal_outputs["PK_STOP_full"]["unc_full"],
        alpha_fn_override=0.08,
        alpha_fp_override=0.10,
    )
    policy = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=0.10)

    pk_ep = ext_outputs["PK_STOP_full"]
    decs = []
    for i in range(len(y_ext)):
        decs.append(
            policy.decide_patient(
                stage_probs={"T0_abbreviated": float(pk_ep["cal_prob_ab"][i]), "T0_full": float(pk_ep["cal_prob_full"][i])},
                stage_uncs={"T0_abbreviated": float(pk_ep["unc_ab"][i]), "T0_full": float(pk_ep["unc_full"][i])},
                stage_voi={"T0_full": float(pk_ep["voi_upgrade"][i]) + 0.05},
                visit_order=["T0"],
                any_data_observed=True,
            )
        )

    cert_ab = sum(1 for d in decs if d["stopped_stage"] == "T0_abbreviated" and not d["abstained"])
    cert_full = sum(1 for d in decs if d["stopped_stage"] == "T0_full" and not d["abstained"])
    abstained = sum(1 for d in decs if d["abstained"])
    c_idx = [i for i, d in enumerate(decs) if not d["abstained"]]
    c_acc = float(np.mean([decs[i]["predicted_pcr"] == y_ext[i] for i in c_idx])) if c_idx else float("nan")
    fn_rate = float(np.mean([decs[i]["predicted_pcr"] == 0 for i in c_idx if y_ext[i] == 1])) if any(y_ext[i] == 1 for i in c_idx) else float("nan")
    fp_rate = float(np.mean([decs[i]["predicted_pcr"] == 1 for i in c_idx if y_ext[i] == 0])) if any(y_ext[i] == 0 for i in c_idx) else float("nan")

    # Also compute subtype breakdown on I-SPY1 (HR+/HER2-, HER2+, TripleNeg)
    subgroups = {}
    for st in ("HRposHER2neg", "HER2pos", "TripleNeg"):
        m_sub = ext_df[st].fillna(0).to_numpy() == 1
        if m_sub.sum() >= 10 and len(np.unique(y_ext[m_sub])) == 2:
            subgroups[st] = {
                "n": int(m_sub.sum()),
                "pcr_pos": int(y_ext[m_sub].sum()),
                "clinical_auroc": round(float(summarize_predictions(y_ext[m_sub], ext_clin_prob[m_sub], np.zeros(m_sub.sum()))["auroc"]), 4),
                "raw3dcnn_auroc": round(float(summarize_predictions(y_ext[m_sub], raw_p[m_sub], np.zeros(m_sub.sum()))["auroc"]), 4),
                "pk_stop_auroc": round(float(summarize_predictions(y_ext[m_sub], pk_p[m_sub], np.zeros(m_sub.sum()))["auroc"]), 4),
            }

    g5_result = {
        "gate": "G5_ONE_SHOT_LOCKED_EXTERNAL_EVALUATION",
        "verified_g4_checkpoint_hash_sha256": actual_hash,
        "external_cohort": "TCIA_ISPY1_ACRIN6657",
        "n_patients": int(len(y_ext)),
        "pcr_positive": int(y_ext.sum()),
        "pcr_prevalence": round(float(y_ext.mean()), 4),
        "models": models_res,
        "paired_bootstrap_ci95_2000rep": {
            "pk_stop_auroc_ci95": [round(x, 4) for x in b_pk_vs_clin["model_auroc"]],
            "b04_pk_habitat_auroc_ci95": [round(x, 4) for x in b_b04_vs_clin["model_auroc"]],
            "clinical_auroc_ci95": [round(x, 4) for x in b_pk_vs_clin["baseline_auroc"]],
            "raw3dcnn_auroc_ci95": [round(x, 4) for x in b_pk_vs_raw["baseline_auroc"]],
            "pk_stop_vs_clinical_delta_auroc": [round(x, 4) for x in b_pk_vs_clin["delta_auroc"]],
            "pk_stop_vs_raw3dcnn_delta_auroc": [round(x, 4) for x in b_pk_vs_raw["delta_auroc"]],
            "b04_vs_clinical_delta_auroc": [round(x, 4) for x in b_b04_vs_clin["delta_auroc"]],
            "b04_vs_raw3dcnn_delta_auroc": [round(x, 4) for x in b_b04_vs_raw["delta_auroc"]],
        },
        "alpha_spending_conformal_abbreviated_to_full": {
            "certified_abbreviated_only_n": cert_ab,
            "certified_abbreviated_only_pct": round(100.0 * cert_ab / len(y_ext), 1),
            "certified_after_full_phase_n": cert_full,
            "abstained_for_review_n": abstained,
            "coverage_pct": round(100.0 * len(c_idx) / len(y_ext), 1),
            "certified_accuracy": round(c_acc, 4) if not np.isnan(c_acc) else None,
            "certified_fn_rate": round(fn_rate, 4) if not np.isnan(fn_rate) else None,
            "certified_fp_rate": round(fp_rate, 4) if not np.isnan(fp_rate) else None,
            "avg_proxy_cost_vs_full_1_15": round(float(np.mean([d["total_proxy_cost"] for d in decs])), 4),
        },
        "subtype_external_auroc": subgroups,
    }

    out_path = root / "reports" / "g5_locked_external_ispy1_final.json"
    out_path.write_text(json.dumps(g5_result, indent=2), encoding="utf-8")
    print(json.dumps(g5_result, indent=2), flush=True)


if __name__ == "__main__":
    main()
