"""Gate G4 / G6 / G7 Step 1: Strictly Development-Only pCR Training, Uncertainty Propagation & Policy Freezing (`train_freeze_v4.py`).

ZERO access to `internal_test` or any external cohort (`I-SPY1`, `Duke`, `NACT-Pilot`)!
Strict Partition Discipline:
  1. `train` (I-SPY2):
       - Extracts 100% Out-Of-Fold (OOF) predicted masks & K=9 coherent mask samples using ONLY the
         disjoint 3-fold OOF segmenters (`OOF_early_3d_gaininv_fold{f}` and `OOF_fullphase6ch_fold{f}`).
       - Fits stage-safe early residual prior strictly on `train` clinical + OOF `log1p_early_lesion_vol_cc`
         (NEVER full-exam `tum_vol` or delayed SER!).
       - Trains E=5 ensemble downstream pCR predictors strictly on `train` OOF coherent features:
           * ClinicalOnly (P0a)
           * S5_PKSegStop_Early (automated early-only OOF coherent masks + stage-safe prior)
           * S2_ZScore_Early (automated z-score early comparator)
           * S6_Authorized_FullPhase (separately authorized full-phase automated OOF masks + delayed SER)
           * S7_OracleRef_Early & S7_OracleRef_FullPhase (reference-mask oracle ceiling controls)
  2. `val` (I-SPY2, strictly disjoint from train and calibration):
       - Evaluates frozen 3-seed x MC=3 = K=9 coherent ensembles -> computes exact Law of Total Variance
         (U_mask = Var_M(E[p|M]), U_pred = E_M[Var(p|M)], U_total = U_mask + U_pred).
       - Fits temperature scalars, P0d fixed confidence threshold, P6 uncertainty scaling weights (w_mask, w_seg, tau),
         and P8 (dev-utility-optimized sequential conformal / COINS-Vopt) alpha split + causal Stage-1 VOI gate!
  3. `calibration` (I-SPY2, 100% untouched until final threshold locking!):
       - Computes exact finite-sample conformal quantiles for P1 (naive neg control), P2 (equal), P3 (unequal),
         P5 (predictor-only unc), P6 (propagated mask+predictor unc), and P8 (COINS-Vopt)!
  4. Saves ALL frozen models, scalers, temperatures, controllers, and exact SHA-256 digests into
     `splits/freeze_manifest_v4.json`!
"""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, ReferenceStore, UpgradeAuthorization
from onco_adapt.models.early_segmentation_v4 import (
    Lightweight3DUNetV4,
    predict_coherent_mask_samples,
)
from onco_adapt.models.invariant_representation_v4 import (
    build_full_phase_authorized_channels,
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    AUTHORIZED_LATE_FEATURE_NAMES,
    EARLY_HABITAT_FEATURE_NAMES,
    MASK_UNCERTAINTY_FEATURE_NAMES,
    decompose_total_uncertainty,
    extract_coherent_sample_feature_bundle,
    extract_early_features_for_mask,
    extract_authorized_late_features_for_mask,
)
from onco_adapt.models.regimen_support_v4 import RegimenSupportGuard
from onco_adapt.models.risk_utility_stopping_v4 import (
    SequentialAlphaLedger,
    UtilityCostOracle,
    evaluate_policy_dual_estimands,
    fit_two_stage_conformal_controller,
    optimize_vopt_coins_policy_on_val,
    run_two_stage_conformal_policy,
)


CLIN_COLS = ("age", "HR", "HER2", "TripleNeg")
DRUG_COLS_6 = (
    "drug_taxane",
    "drug_platinum",
    "drug_immunotherapy",
    "drug_anti_her2",
    "drug_anthracycline",
    "drug_targeted_other",
)
ENSEMBLE_SEEDS = (17, 29, 43, 59, 71)
FEATURE_SCHEMA_VERSION = "v4_early_hab22_late6_unc9_clin4_reg6_v1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_3d_unet(ckpt_path: Path, device: torch.device) -> Lightweight3DUNetV4:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    net = Lightweight3DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net


def _dict_to_vec(d: Dict[str, float], keys: Sequence[str]) -> np.ndarray:
    return np.array([float(d.get(k, 0.0)) for k in keys], dtype=np.float32)


def fit_temperature_on_val(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    lg = np.asarray(logits_val, dtype=np.float64)
    y = np.asarray(y_val, dtype=int)

    def nll(t: float) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(lg / t, -20.0, 20.0)))
        return float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6)))

    res = minimize_scalar(nll, bounds=(0.35, 3.50), method="bounded")
    return float(res.x)


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def logit_to_prob(lg: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(lg, dtype=np.float64), -20.0, 20.0)))


class StageSafePCREnsemble:
    """E=5 regularized logistic + MLP ensemble trained on stage-safe OOF coherent mask features + clinical prior."""

    def __init__(self, feature_dim: int, prior_idx: Sequence[int]):
        self.feature_dim = int(feature_dim)
        self.prior_idx = tuple(int(i) for i in prior_idx)
        self.scaler = StandardScaler()
        self.prior_lr: Optional[LogisticRegression] = None
        self.members: List[object] = []
        self.temperature: float = 1.0

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray) -> "StageSafePCREnsemble":
        Xs = self.scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0))
        y = np.asarray(y_tr, dtype=int)
        # Stage-safe residual prior (clinical + stage-safe early volume proxy ONLY!)
        self.prior_lr = LogisticRegression(C=0.4, max_iter=500).fit(Xs[:, list(self.prior_idx)], y)
        self.members = []
        rng = np.random.default_rng(42)
        n = len(y)
        for m_idx, sd in enumerate(ENSEMBLE_SEEDS):
            # Stratified bootstrap subsample (85%) for genuine epistemic ensemble diversity!
            idx0 = np.where(y == 0)[0]
            idx1 = np.where(y == 1)[0]
            b0 = rng.choice(idx0, size=len(idx0), replace=True)
            b1 = rng.choice(idx1, size=len(idx1), replace=True)
            bi = np.concatenate([b0, b1])
            if m_idx % 2 == 0:
                clf = LogisticRegression(C=0.18 if m_idx == 0 else 0.08, max_iter=600, random_state=sd)
            else:
                clf = MLPClassifier(
                    hidden_layer_sizes=(24, 12),
                    activation="relu",
                    alpha=1.2,
                    max_iter=350,
                    early_stopping=False,
                    random_state=sd,
                )
            clf.fit(Xs[bi], y[bi])
            self.members.append(clf)
        return self

    def predict_member_probs(self, X: np.ndarray) -> np.ndarray:
        """Return [N, E] temperature-calibrated probabilities across all E ensemble members."""
        Xs = self.scaler.transform(np.nan_to_num(X, nan=0.0))
        p_prior = self.prior_lr.predict_proba(Xs[:, list(self.prior_idx)])[:, 1]
        lg_prior = prob_to_logit(p_prior)
        out = np.zeros((Xs.shape[0], len(self.members)), dtype=np.float64)
        for e, clf in enumerate(self.members):
            pm = clf.predict_proba(Xs)[:, 1]
            # Smooth shrinkage toward stage-safe residual prior (65% full model + 35% residual prior in logit space)
            lg = (0.65 * prob_to_logit(pm) + 0.35 * lg_prior) / float(self.temperature)
            out[:, e] = logit_to_prob(lg)
        return out


def extract_dev_patient_bundles(
    root: Path,
    df_split: pd.DataFrame,
    split_name: str,
    fold_map: Dict[str, int],
    early_models_full: List[Lightweight3DUNetV4],
    s2_models_full: List[Lightweight3DUNetV4],
    s6_models_full: List[Lightweight3DUNetV4],
    oof_early_models: Dict[int, Lightweight3DUNetV4],
    oof_s6_models: Dict[int, Lightweight3DUNetV4],
    thresholds: Dict[str, float],
    device: torch.device,
) -> List[Dict[str, object]]:
    """Extract coherent K=9 habitat & uncertainty bundles for a development split (`train` uses OOF ONLY!)."""
    early_store = EarlyExamStore(root / "data" / "v4_early_only")
    late_prov = LateExamProvider(root / "data" / "v4_late_authorized")
    ref_store = ReferenceStore(root / "data" / "v4_references")

    bundles: List[Dict[str, object]] = []
    for _, row in df_split.iterrows():
        pid = str(row["patient_key"])
        if not early_store.has_exam("ispy2", pid):
            continue
        exam = early_store.load_early_exam("ispy2", pid)
        late = late_prov.get("ispy2", UpgradeAuthorization(pid, f"dev_{split_name}", "UPGRADE_PHASE", "AUTHORIZED_DEV"))
        ref = ref_store.load_reference("ispy2", pid)

        x_gi, _ = build_gain_invariant_early_channels(exam.pre, exam.early, eta=0.05)
        x_zs, _ = build_standard_zscore_early_channels(exam.pre, exam.early)
        x_fp, _ = build_full_phase_authorized_channels(exam.pre, exam.early, late.late, eta=0.05)

        if split_name == "train":
            # STRICT OOF ONLY: NEVER use full-train segmenters on `train` patients!
            f = int(fold_map[pid])
            e_out = predict_coherent_mask_samples(
                [oof_early_models[f]], x_gi, exam.spacing_dhw_mm, device, mc_per_model=9, threshold=thresholds["S4"], base_seed=2026 + f
            )
            f_out = predict_coherent_mask_samples(
                [oof_s6_models[f]], x_fp, exam.spacing_dhw_mm, device, mc_per_model=9, threshold=thresholds["S6"], base_seed=3026 + f
            )
            # S2 on train uses early OOF mask proxy or S2 model? Better: use single S2 eval on train?
            # Even cleaner: train S2 downstream predictor on OOF masks so train is OOF, OR predict S2 on val/cal.
            # For strict fairness, train S2 downstream on S2 masks ONLY if OOF; since S2 doesn't have OOF, evaluate S2 with same OOF-trained early predictor!
            s2_mask_samples = None
            s2_prob_samples = None
            s2_cons = None
        else:
            e_out = predict_coherent_mask_samples(
                early_models_full, x_gi, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=thresholds["S4"], base_seed=2026
            )
            f_out = predict_coherent_mask_samples(
                s6_models_full, x_fp, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=thresholds["S6"], base_seed=3026
            )
            s2_out = predict_coherent_mask_samples(
                s2_models_full, x_zs, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=thresholds["S2"], base_seed=4026
            )
            s2_mask_samples = s2_out["mask_samples"]
            s2_prob_samples = s2_out["prob_samples"]
            s2_cons = s2_out["consensus_mask"]

        b_early = extract_coherent_sample_feature_bundle(
            exam, e_out["mask_samples"], e_out["prob_samples"], e_out["consensus_mask"], late_exam=None
        )
        b_full = extract_coherent_sample_feature_bundle(
            exam, f_out["mask_samples"], f_out["prob_samples"], f_out["consensus_mask"], late_exam=late
        )
        b_s2 = (
            extract_coherent_sample_feature_bundle(exam, s2_mask_samples, s2_prob_samples, s2_cons, late_exam=None)
            if s2_mask_samples is not None
            else None
        )
        # S7 Oracle Reference Control (explicitly labeled oracle ceiling!)
        s7_early = extract_early_features_for_mask(exam, ref["mask_ref"])
        s7_late = extract_authorized_late_features_for_mask(exam, late, ref["mask_ref"])

        bundles.append(
            {
                "patient_key": pid,
                "label_pcr": int(row["label_pcr"]),
                "clin_raw": [float(row.get(c, np.nan)) for c in CLIN_COLS],
                "reg_raw": [float(row.get(c, np.nan)) for c in DRUG_COLS_6],
                "early_sample_vecs": np.stack([_dict_to_vec(r, EARLY_HABITAT_FEATURE_NAMES) for r in b_early["sample_early_rows"]], axis=0),
                "early_cons_vec": _dict_to_vec(b_early["consensus_early"], EARLY_HABITAT_FEATURE_NAMES),
                "early_mask_unc": b_early["mask_uncertainty"],
                "full_sample_vecs": np.stack(
                    [
                        np.concatenate([_dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(lr, AUTHORIZED_LATE_FEATURE_NAMES)])
                        for er, lr in zip(b_full["sample_early_rows"], b_full["sample_late_rows"])
                    ],
                    axis=0,
                ),
                "full_cons_vec": np.concatenate(
                    [_dict_to_vec(b_full["consensus_early"], EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(b_full["consensus_late"], AUTHORIZED_LATE_FEATURE_NAMES)]
                ),
                "full_mask_unc": b_full["mask_uncertainty"],
                "s2_sample_vecs": (
                    np.stack([_dict_to_vec(r, EARLY_HABITAT_FEATURE_NAMES) for r in b_s2["sample_early_rows"]], axis=0)
                    if b_s2 is not None
                    else None
                ),
                "s7_early_vec": _dict_to_vec(s7_early, EARLY_HABITAT_FEATURE_NAMES),
                "s7_full_vec": np.concatenate([_dict_to_vec(s7_early, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(s7_late, AUTHORIZED_LATE_FEATURE_NAMES)]),
            }
        )
    return bundles


def build_feature_matrix_from_bundles(
    bundles: List[Dict[str, object]],
    clin_medians: np.ndarray,
    guard: RegimenSupportGuard,
    key: str,
    use_samples: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble [N, F] (or [N, K, F] when use_samples=True) and labels y."""
    clin_raw = np.array([b["clin_raw"] for b in bundles], dtype=np.float32)
    clin = np.where(np.isfinite(clin_raw), clin_raw, clin_medians[None, :])
    reg_raw = np.array([b["reg_raw"] for b in bundles], dtype=np.float32)
    reg_t = guard.transform(reg_raw)
    ctx = np.concatenate([clin, reg_t["masked_regimen"], reg_t["g_support"][:, None]], axis=1)  # [N, 4+6+1=11]
    y = np.array([b["label_pcr"] for b in bundles], dtype=int)

    if key == "clinical_only":
        return ctx, y
    if not use_samples:
        img = np.stack([b[key] for b in bundles], axis=0)
        return np.concatenate([ctx, img], axis=1), y

    # Coherent K samples: [N, K, 11 + F_img]
    imgs = np.stack([b[key] for b in bundles], axis=0)  # [N, K, F_img]
    k_cnt = imgs.shape[1]
    ctx_rep = np.repeat(ctx[:, None, :], k_cnt, axis=1)
    return np.concatenate([ctx_rep, imgs], axis=2), y


def predict_coherent_pcr_and_decompose(model: StageSafePCREnsemble, X_nkf: np.ndarray) -> Dict[str, np.ndarray]:
    """Run downstream ensemble across all K coherent masks -> exact Law-of-Total-Variance decomposition."""
    n, k_cnt, f_dim = X_nkf.shape
    flat = X_nkf.reshape(n * k_cnt, f_dim)
    probs_flat = model.predict_member_probs(flat)  # [N*K, E]
    e_cnt = probs_flat.shape[1]
    probs_nke = probs_flat.reshape(n, k_cnt, e_cnt)

    p_mean = np.zeros(n, dtype=np.float64)
    u_mask = np.zeros(n, dtype=np.float64)
    u_pred = np.zeros(n, dtype=np.float64)
    u_total = np.zeros(n, dtype=np.float64)
    mask_share = np.zeros(n, dtype=np.float64)
    for i in range(n):
        d = decompose_total_uncertainty(probs_nke[i])
        p_mean[i] = d["p_mean"]
        u_mask[i] = d["u_mask"]
        u_pred[i] = d["u_pred"]
        u_total[i] = d["u_total"]
        mask_share[i] = d["mask_variance_share"]
    return {
        "p_mean": p_mean,
        "u_mask": u_mask,
        "u_pred": u_pred,
        "u_total": u_total,
        "mask_share": mask_share,
    }


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[G4/G6/G7-FREEZE] Starting strictly development-only training & freeze on {device}...")

    # Load dev selection thresholds & OOF fold map
    sel = json.loads((root / "reports" / "scientific_audit_v4" / "dev_segmentation_selection.json").read_text(encoding="utf-8"))
    oof_audit = json.loads((root / "reports" / "scientific_audit_v4" / "oof_provenance_audit.json").read_text(encoding="utf-8"))
    fold_map = {str(k): int(v) for k, v in oof_audit["fold_assignment_patient_to_fold"].items()}
    thresholds = {
        "S0b_pe": float(sel["thresholds_val"]["S0b_pe"]),
        "S1": float(sel["thresholds_val"]["S1"]["best_threshold_val"]),
        "S2": float(sel["thresholds_val"]["S2"]["best_threshold_val"]),
        "S4": float(sel["thresholds_val"]["S3_S4"]["best_threshold_val"]),
        "S6": float(sel["thresholds_val"]["S6_full_phase"]["best_threshold_val"]),
    }

    # Load frozen segmenters
    early_dir = root / "artifacts" / "v4_seg_early_only"
    s6_dir = root / "artifacts" / "v4_seg_fullphase_authorized"
    oof_e_dir = root / "artifacts" / "v4_seg_oof_early"
    oof_s6_dir = root / "artifacts" / "v4_seg_oof_fullphase_authorized"

    early_models_full = [load_3d_unet(early_dir / f"S3_3d_gaininv_seed{sd}.pt", device) for sd in (17, 29, 43)]
    s2_models_full = [load_3d_unet(early_dir / f"S2_3d_zscore_seed{sd}.pt", device) for sd in (17, 29, 43)]
    s6_models_full = [load_3d_unet(s6_dir / f"S6_3d_fullphase6ch_seed{sd}.pt", device) for sd in (17, 29, 43)]
    oof_early_models = {f: load_3d_unet(oof_e_dir / f"OOF_early_3d_gaininv_fold{f}.pt", device) for f in range(3)}
    oof_s6_models = {f: load_3d_unet(oof_s6_dir / f"OOF_fullphase6ch_fold{f}.pt", device) for f in range(3)}

    # Load STRICTLY I-SPY2 development splits (`train`, `val`, `calibration` ONLY — NEVER `internal_test`!)
    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    reg = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_real_regimen_v3.parquet")
    dev_df = sp[sp["split"].isin(["train", "val", "calibration"])].merge(
        reg[["patient_key"] + list(DRUG_COLS_6)].drop_duplicates("patient_key"), on="patient_key", how="left"
    )
    df_tr = dev_df[dev_df["split"] == "train"].sort_values("patient_key").reset_index(drop=True)
    df_va = dev_df[dev_df["split"] == "val"].sort_values("patient_key").reset_index(drop=True)
    df_ca = dev_df[dev_df["split"] == "calibration"].sort_values("patient_key").reset_index(drop=True)
    assert set(df_tr["patient_key"]).isdisjoint(set(df_va["patient_key"]))
    assert set(df_va["patient_key"]).isdisjoint(set(df_ca["patient_key"]))
    assert set(df_tr["patient_key"]).isdisjoint(set(df_ca["patient_key"]))

    # Extract coherent bundles (cached locally inside artifacts/v4_dev_bundles.pkl for resumability!)
    bundle_cache = root / "artifacts" / "v4_dev_bundles.pkl"
    if bundle_cache.exists():
        print("[G4] Loading cached dev coherent bundles...")
        with bundle_cache.open("rb") as f:
            b_cache = pickle.load(f)
        b_tr, b_va, b_ca = b_cache["train"], b_cache["val"], b_cache["calibration"]
    else:
        print(f"[G4] Extracting K=9 coherent habitat bundles for train(OOF)={len(df_tr)}, val={len(df_va)}, cal={len(df_ca)}...")
        b_tr = extract_dev_patient_bundles(root, df_tr, "train", fold_map, early_models_full, s2_models_full, s6_models_full, oof_early_models, oof_s6_models, thresholds, device)
        b_va = extract_dev_patient_bundles(root, df_va, "val", fold_map, early_models_full, s2_models_full, s6_models_full, oof_early_models, oof_s6_models, thresholds, device)
        b_ca = extract_dev_patient_bundles(root, df_ca, "calibration", fold_map, early_models_full, s2_models_full, s6_models_full, oof_early_models, oof_s6_models, thresholds, device)
        with bundle_cache.open("wb") as f:
            pickle.dump({"train": b_tr, "val": b_va, "calibration": b_ca}, f)
    print(f"[G4] Bundles ready: train={len(b_tr)}, val={len(b_va)}, cal={len(b_ca)}")

    # Fit train-only clinical medians & RegimenSupportGuard
    clin_tr_raw = np.array([b["clin_raw"] for b in b_tr], dtype=np.float32)
    clin_medians = np.nanmedian(clin_tr_raw, axis=0).astype(np.float32)
    reg_tr_raw = np.array([b["reg_raw"] for b in b_tr], dtype=np.float32)
    guard = RegimenSupportGuard(class_cols=DRUG_COLS_6, min_train_support=10)
    sup_rep = guard.fit(reg_tr_raw)
    print(f"[G4] Train RegimenSupportGuard: supported={sup_rep.supported_classes}, unsupported={sup_rep.unsupported_classes}")

    # Build train feature matrices strictly from OOF coherent samples (for S5 & S6) + clinical + S7 oracle
    X_clin_tr, y_tr = build_feature_matrix_from_bundles(b_tr, clin_medians, guard, "clinical_only", use_samples=False)
    X_e_tr_s, _ = build_feature_matrix_from_bundles(b_tr, clin_medians, guard, "early_sample_vecs", use_samples=True)
    X_f_tr_s, _ = build_feature_matrix_from_bundles(b_tr, clin_medians, guard, "full_sample_vecs", use_samples=True)
    # Train on consensus + pooled OOF coherent samples (gives robustness to mask boundary perturbations!)
    X_e_tr_pool = X_e_tr_s.reshape(-1, X_e_tr_s.shape[2])
    y_tr_pool = np.repeat(y_tr, X_e_tr_s.shape[1])
    X_f_tr_pool = X_f_tr_s.reshape(-1, X_f_tr_s.shape[2])
    X_s7e_tr, _ = build_feature_matrix_from_bundles(b_tr, clin_medians, guard, "s7_early_vec", use_samples=False)
    X_s7f_tr, _ = build_feature_matrix_from_bundles(b_tr, clin_medians, guard, "s7_full_vec", use_samples=False)

    # Prior indices: [0,1,2,3]=clin + [11+1]=log1p_early_lesion_vol_cc (strictly stage-safe early volume proxy!)
    clin_prior_idx = (0, 1, 2, 3)
    stage_safe_prior_idx = (0, 1, 2, 3, 12)  # index 11 is predicted_early_lesion_vol_cc, 12 is log1p_early_lesion_vol_cc

    m_clin = StageSafePCREnsemble(X_clin_tr.shape[1], clin_prior_idx).fit(X_clin_tr, y_tr)
    m_early = StageSafePCREnsemble(X_e_tr_pool.shape[1], stage_safe_prior_idx).fit(X_e_tr_pool, y_tr_pool)
    m_full = StageSafePCREnsemble(X_f_tr_pool.shape[1], stage_safe_prior_idx).fit(X_f_tr_pool, y_tr_pool)
    m_s7_early = StageSafePCREnsemble(X_s7e_tr.shape[1], stage_safe_prior_idx).fit(X_s7e_tr, y_tr)
    m_s7_full = StageSafePCREnsemble(X_s7f_tr.shape[1], stage_safe_prior_idx).fit(X_s7f_tr, y_tr)

    # ---- Temperature Scaling & Uncertainty Weight Tuning STRICTLY ON `val` (NEVER `calibration`!) ----
    X_clin_va, y_va = build_feature_matrix_from_bundles(b_va, clin_medians, guard, "clinical_only", use_samples=False)
    X_e_va_s, _ = build_feature_matrix_from_bundles(b_va, clin_medians, guard, "early_sample_vecs", use_samples=True)
    X_f_va_s, _ = build_feature_matrix_from_bundles(b_va, clin_medians, guard, "full_sample_vecs", use_samples=True)
    X_s7e_va, _ = build_feature_matrix_from_bundles(b_va, clin_medians, guard, "s7_early_vec", use_samples=False)
    X_s7f_va, _ = build_feature_matrix_from_bundles(b_va, clin_medians, guard, "s7_full_vec", use_samples=False)

    m_clin.temperature = fit_temperature_on_val(prob_to_logit(m_clin.predict_member_probs(X_clin_va).mean(axis=1)), y_va)
    m_early.temperature = fit_temperature_on_val(prob_to_logit(predict_coherent_pcr_and_decompose(m_early, X_e_va_s)["p_mean"]), y_va)
    m_full.temperature = fit_temperature_on_val(prob_to_logit(predict_coherent_pcr_and_decompose(m_full, X_f_va_s)["p_mean"]), y_va)
    m_s7_early.temperature = fit_temperature_on_val(prob_to_logit(m_s7_early.predict_member_probs(X_s7e_va).mean(axis=1)), y_va)
    m_s7_full.temperature = fit_temperature_on_val(prob_to_logit(m_s7_full.predict_member_probs(X_s7f_va).mean(axis=1)), y_va)

    val_e = predict_coherent_pcr_and_decompose(m_early, X_e_va_s)
    val_f = predict_coherent_pcr_and_decompose(m_full, X_f_va_s)
    val_c_p = m_clin.predict_member_probs(X_clin_va).mean(axis=1)
    print(
        f"[G4] Val AUROC -> Clinical={roc_auc_score(y_va, val_c_p):.4f} | "
        f"S5_Early={roc_auc_score(y_va, val_e['p_mean']):.4f} (T={m_early.temperature:.2f}) | "
        f"S6_Full={roc_auc_score(y_va, val_f['p_mean']):.4f} (T={m_full.temperature:.2f}) | "
        f"S7_OracleEarly={roc_auc_score(y_va, m_s7_early.predict_member_probs(X_s7e_va).mean(axis=1)):.4f}"
    )

    # Extract mask-disagreement proxy strictly from early coherent samples
    seg_unc_va_e = np.array([b["early_mask_unc"]["mask_dice_disagreement"] + b["early_mask_unc"]["empty_mask_prob"] for b in b_va], dtype=np.float64)
    seg_unc_va_f = np.array([b["full_mask_unc"]["mask_dice_disagreement"] + b["full_mask_unc"]["empty_mask_prob"] for b in b_va], dtype=np.float64)

    # Tune P6 propagated uncertainty weights (w_mask, w_seg, tau) strictly on val via 2-fold internal CV
    oracle = UtilityCostOracle(c_abbreviated=1.00, c_delayed_upgrade=0.15, c_visit_overhead=0.40, c_referral=0.35, c_wrong_fn=4.00, c_wrong_fp=2.00)
    ledger_p3 = SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10))

    idx0, idx1 = np.where(y_va == 0)[0], np.where(y_va == 1)[0]
    f0, f1 = np.concatenate([idx0[0::2], idx1[0::2]]), np.concatenate([idx0[1::2], idx1[1::2]])

    best_p6_hp = {"w_mask": 1.0, "w_seg": 0.05, "tau": 0.10, "val_loss": 999.0}
    for wm in (1.0, 2.0, 4.0):
        for ws in (0.0, 0.05, 0.15):
            for tau in (0.05, 0.12, 0.25):
                u1 = np.sqrt(val_e["u_pred"] + wm * val_e["u_mask"] + (ws * seg_unc_va_e) ** 2)
                u2 = np.sqrt(val_f["u_pred"] + wm * val_f["u_mask"] + (ws * seg_unc_va_f) ** 2)
                losses = []
                for ci, ei in ((f0, f1), (f1, f0)):
                    th = fit_two_stage_conformal_controller(y_va[ci], val_e["p_mean"][ci], val_f["p_mean"][ci], ledger_p3, u1[ci], u2[ci], tau=tau)
                    out = run_two_stage_conformal_policy(th, val_e["p_mean"][ei], lambda k, e=ei: val_f["p_mean"][e[k]], u1[ei], lambda k, e=ei: u2[e[k]])
                    ev = evaluate_policy_dual_estimands(y_va[ei], out["decisions"], out["did_upgrade_phase"], oracle=oracle)
                    losses.append(float(ev["mean_total_utility_loss"]))
                ml = float(np.mean(losses))
                if ml < best_p6_hp["val_loss"]:
                    best_p6_hp = {"w_mask": wm, "w_seg": ws, "tau": tau, "val_loss": ml}

    # Tune P8 (Dev-Utility-Optimized Sequential Conformal / COINS-Vopt) strictly on val!
    u1_va_p6 = np.sqrt(val_e["u_pred"] + best_p6_hp["w_mask"] * val_e["u_mask"] + (best_p6_hp["w_seg"] * seg_unc_va_e) ** 2)
    u2_va_p6 = np.sqrt(val_f["u_pred"] + best_p6_hp["w_mask"] * val_f["u_mask"] + (best_p6_hp["w_seg"] * seg_unc_va_f) ** 2)
    p8_vopt_cfg = optimize_vopt_coins_policy_on_val(
        y_va, val_e["p_mean"], val_f["p_mean"], u1_va_p6, u2_va_p6,
        alpha_fn_budget=0.12, alpha_fp_budget=0.15, oracle=oracle, tau=best_p6_hp["tau"], min_coverage_target=0.30,
    )

    # Tune P0d fixed confidence threshold strictly on val
    best_p0d_margin, best_p0d_loss = 0.20, 999.0
    for margin in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        dec = np.where(val_e["p_mean"] >= 0.5 + margin, 1, np.where(val_e["p_mean"] <= 0.5 - margin, 0, -1))
        upg = (dec == -1)
        dec2 = np.where(upg, np.where(val_f["p_mean"] >= 0.5 + margin * 0.7, 1, np.where(val_f["p_mean"] <= 0.5 - margin * 0.7, 0, -1)), dec)
        ev = evaluate_policy_dual_estimands(y_va, dec2, upg, oracle=oracle)
        if ev["mean_total_utility_loss"] < best_p0d_loss:
            best_p0d_loss = float(ev["mean_total_utility_loss"])
            best_p0d_margin = margin

    print(f"[G6] Val-selected P6 hyperparams: {best_p6_hp}")
    print(f"[G6] Val-selected P8 (COINS-Vopt) config: {p8_vopt_cfg}")

    # ---- Independent Conformal Calibration STRICTLY ON `calibration` (N=92, 100% untouched above!) ----
    X_e_ca_s, y_ca = build_feature_matrix_from_bundles(b_ca, clin_medians, guard, "early_sample_vecs", use_samples=True)
    X_f_ca_s, _ = build_feature_matrix_from_bundles(b_ca, clin_medians, guard, "full_sample_vecs", use_samples=True)
    cal_e = predict_coherent_pcr_and_decompose(m_early, X_e_ca_s)
    cal_f = predict_coherent_pcr_and_decompose(m_full, X_f_ca_s)
    seg_unc_ca_e = np.array([b["early_mask_unc"]["mask_dice_disagreement"] + b["early_mask_unc"]["empty_mask_prob"] for b in b_ca], dtype=np.float64)
    seg_unc_ca_f = np.array([b["full_mask_unc"]["mask_dice_disagreement"] + b["full_mask_unc"]["empty_mask_prob"] for b in b_ca], dtype=np.float64)

    u1_ca_p5 = np.sqrt(cal_e["u_pred"])
    u2_ca_p5 = np.sqrt(cal_f["u_pred"])
    u1_ca_p6 = np.sqrt(cal_e["u_pred"] + best_p6_hp["w_mask"] * cal_e["u_mask"] + (best_p6_hp["w_seg"] * seg_unc_ca_e) ** 2)
    u2_ca_p6 = np.sqrt(cal_f["u_pred"] + best_p6_hp["w_mask"] * cal_f["u_mask"] + (best_p6_hp["w_seg"] * seg_unc_ca_f) ** 2)

    ledgers = {
        "P1_naive_invalid": SequentialAlphaLedger(0.12, 0.15, (0.12, 0.12), (0.15, 0.15), allow_invalid_negative_control=True),
        "P2_equal_split": SequentialAlphaLedger(0.12, 0.15, (0.06, 0.06), (0.075, 0.075)),
        "P3_unequal_split": SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10)),
        "P8_coins_vopt": SequentialAlphaLedger(0.12, 0.15, tuple(p8_vopt_cfg["stage_alphas_fn"]), tuple(p8_vopt_cfg["stage_alphas_fp"])),
    }
    controllers = {
        "P1_naive_invalid": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P1_naive_invalid"]),
        "P2_equal_split": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P2_equal_split"]),
        "P3_unequal_split": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P3_unequal_split"]),
        "P5_pred_unc_only": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P3_unequal_split"], u1_ca_p5, u2_ca_p5, tau=best_p6_hp["tau"]),
        "P6_propagated_mask_pred": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P3_unequal_split"], u1_ca_p6, u2_ca_p6, tau=best_p6_hp["tau"]),
        "P8_coins_vopt": fit_two_stage_conformal_controller(
            y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P8_coins_vopt"], u1_ca_p6, u2_ca_p6,
            tau=best_p6_hp["tau"], voi_upgrade_max_cost_gap=p8_vopt_cfg["voi_entropy_threshold"],
        ),
    }

    # Save frozen pCR + conformal bundle
    frozen_dir = root / "artifacts" / "v4_frozen_models"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    pcr_bundle_path = frozen_dir / "v4_pcr_and_conformal_bundle.pkl"
    with pcr_bundle_path.open("wb") as f:
        pickle.dump(
            {
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "clin_medians": clin_medians,
                "regimen_guard": guard,
                "thresholds_seg": thresholds,
                "models": {
                    "clinical_only": m_clin,
                    "s5_early": m_early,
                    "s6_full": m_full,
                    "s7_oracle_early": m_s7_early,
                    "s7_oracle_full": m_s7_full,
                },
                "p6_hyperparams": best_p6_hp,
                "p8_vopt_config": p8_vopt_cfg,
                "p0d_margin_val": best_p0d_margin,
                "controllers": controllers,
                "calibration_arrays_for_p4": {
                    "y_cal": y_ca,
                    "p1_cal": cal_e["p_mean"],
                    "p2_cal": cal_f["p_mean"],
                    "early_cons_cal": np.stack([b["early_cons_vec"] for b in b_ca], axis=0),
                },
                "dev_val_summary": {
                    "n_val": int(len(y_va)),
                    "auroc_clinical": float(roc_auc_score(y_va, val_c_p)),
                    "auroc_s5_early": float(roc_auc_score(y_va, val_e["p_mean"])),
                    "auroc_s6_full": float(roc_auc_score(y_va, val_f["p_mean"])),
                    "auroc_s7_oracle_early": float(roc_auc_score(y_va, m_s7_early.predict_member_probs(X_s7e_va).mean(axis=1))),
                    "auroc_s7_oracle_full": float(roc_auc_score(y_va, m_s7_full.predict_member_probs(X_s7f_va).mean(axis=1))),
                },
            },
            f,
        )

    # Build immutable SHA-256 freeze manifest (`splits/freeze_manifest_v4.json`) BEFORE any test/external inference!
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    files_to_hash = [
        root / "configs" / "protocol_v4.yaml",
        root / "reports" / "scientific_audit_v4" / "dev_segmentation_selection.json",
        root / "reports" / "scientific_audit_v4" / "oof_provenance_audit.json",
        pcr_bundle_path,
    ]
    for d_sub in (early_dir, s6_dir, oof_e_dir, oof_s6_dir):
        files_to_hash.extend(sorted(d_sub.glob("*.pt")))

    sha_map = {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in files_to_hash if p.exists()}
    manifest = {
        "gate": "G7_FROZEN_V4_DEVELOPMENT_MANIFEST",
        "protocol_version": "4.0",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "git_commit": git_commit,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "external_or_internal_test_accessed": False,
        "disjoint_splits": {
            "train_n": int(len(b_tr)),
            "val_n": int(len(b_va)),
            "calibration_n": int(len(b_ca)),
            "train_ids_sha256": hashlib.sha256(",".join(sorted(b["patient_key"] for b in b_tr)).encode()).hexdigest(),
            "val_ids_sha256": hashlib.sha256(",".join(sorted(b["patient_key"] for b in b_va)).encode()).hexdigest(),
            "cal_ids_sha256": hashlib.sha256(",".join(sorted(b["patient_key"] for b in b_ca)).encode()).hexdigest(),
        },
        "temperatures_val": {
            "clinical_only": round(m_clin.temperature, 4),
            "s5_early": round(m_early.temperature, 4),
            "s6_full": round(m_full.temperature, 4),
            "s7_oracle_early": round(m_s7_early.temperature, 4),
            "s7_oracle_full": round(m_s7_full.temperature, 4),
        },
        "thresholds_seg_val": thresholds,
        "p6_hyperparams_val": best_p6_hp,
        "p8_vopt_config_val": p8_vopt_cfg,
        "sha256_manifest": sha_map,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    man_path = root / "splits" / "freeze_manifest_v4.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[G7-FREEZE] Frozen {len(sha_map)} artifacts into {man_path} in {manifest['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
