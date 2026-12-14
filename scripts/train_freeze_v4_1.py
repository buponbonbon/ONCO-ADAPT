"""V4.1 Stage C3/C4 Strictly Fingerprinted Dev Training, Matched S2 OOF Refit, SRC-VoI & Freeze (`train_freeze_v4_1.py`).

Resolves R01, R02, R03, R05, R11, R13, R14:
  - Uses ONLY the 9 strict fixed-epoch OOF models in `artifacts/v4_1/oof_segmenters/` for `train` (N=570):
      * `gaininv_early` OOF -> S5_StrictOOF_Early + S5_ConsensusHard + Clin+PredVol
      * `zscore_early` OOF  -> S2_Independent_OOF_Early (independent S2 downstream pipeline, fixes R03!)
      * `authorized_full` OOF -> S6_StrictOOF_Full
  - Reuses the 12 verified full-train segmenters for `val` (N=140) and `calibration` (N=92).
  - Fingerprinted cache (`artifacts/v4_1/dev_bundles_<fp12>.pkl`) invalidates automatically if any OOF
    checkpoint, code schema, or fold map changes (V41-T06).
  - Quantifies R11 MC9 single-OOF vs 3x3 ensemble feature/uncertainty mismatch strictly on `val`.
  - Uses IDENTICAL deployed probability/temperature operator across `val`, `calibration`, and `test` (V41-T18).
  - Fits bounded Ridge VoI pair (`P9a` predictor/clinical vs `P9b` SRC-VoI mask-reliability) strictly on
    `val` 3-fold CV with locked feasibility constraints, then calibrates ALL policies ONCE on `calibration` (N=92).
  - Locks `splits/freeze_manifest_v4_1.json` with REAL V4.1 source commit SHA + source-tree digest (R05!).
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, ReferenceStore, UpgradeAuthorization
from onco_adapt.models.early_segmentation_v4 import Lightweight3DUNetV4, predict_coherent_mask_samples
from onco_adapt.models.invariant_representation_v4 import (
    build_full_phase_authorized_channels,
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    AUTHORIZED_LATE_FEATURE_NAMES,
    EARLY_HABITAT_FEATURE_NAMES,
    decompose_total_uncertainty,
    extract_authorized_late_features_for_mask,
    extract_coherent_sample_feature_bundle,
    extract_early_features_for_mask,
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
from onco_adapt.models.src_voi_policy_v4_1 import (
    build_voi_stage1_features,
    select_and_fit_src_voi_on_dev,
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
FEATURE_SCHEMA_VERSION_V41 = "v4_1_strict_oof_hab22_late6_unc9_clin4_reg6_v1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_source_tree_sha256(root: Path) -> str:
    h = hashlib.sha256()
    paths = sorted(
        list((root / "src" / "onco_adapt").rglob("*.py"))
        + list((root / "scripts").glob("*v4_1*.py"))
        + [root / "configs" / "protocol_v4_1.yaml"]
    )
    for p in paths:
        h.update(str(p.relative_to(root)).replace("\\", "/").encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def load_3d_unet(ckpt_path: Path, device: torch.device) -> Lightweight3DUNetV4:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    net = Lightweight3DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net


def _dict_to_vec(d: Dict[str, float], keys: Sequence[str]) -> np.ndarray:
    return np.array([float(d.get(k, 0.0)) for k in keys], dtype=np.float32)


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def logit_to_prob(lg: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(lg, dtype=np.float64), -20.0, 20.0)))


class StageSafePCREnsembleV41:
    """E=5 regularized logistic + MLP ensemble with exact consistent deployed temperature operator (V41-T18)."""

    def __init__(self, feature_dim: int, prior_idx: Sequence[int]):
        self.feature_dim = int(feature_dim)
        self.prior_idx = tuple(int(i) for i in prior_idx)
        self.scaler = StandardScaler()
        self.prior_lr: Optional[LogisticRegression] = None
        self.members: List[object] = []
        self.temperature: float = 1.0

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        patient_weights: Optional[np.ndarray] = None,
        patient_groups: Optional[np.ndarray] = None,
    ) -> "StageSafePCREnsembleV41":
        Xs = self.scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0))
        y = np.asarray(y_tr, dtype=int)
        w = np.ones(len(y), dtype=np.float64) if patient_weights is None else np.asarray(patient_weights, dtype=np.float64)
        self.prior_lr = LogisticRegression(C=0.4, max_iter=600).fit(Xs[:, list(self.prior_idx)], y, sample_weight=w)
        self.members = []
        rng = np.random.default_rng(42)

        # Patient is ALWAYS the unit of analysis for bootstrap resampling (Section 6.1)!
        if patient_groups is None:
            grp = np.arange(len(y))
        else:
            grp = np.asarray(patient_groups)
        uniq_g = np.unique(grp)
        g_to_rows: Dict[int, np.ndarray] = {}
        g_y = np.zeros(len(uniq_g), dtype=int)
        for gi, gv in enumerate(uniq_g):
            rows_g = np.where(grp == gv)[0]
            g_to_rows[int(gv)] = rows_g
            g_y[gi] = int(y[rows_g[0]])
        g0 = uniq_g[g_y == 0]
        g1 = uniq_g[g_y == 1]

        for m_idx, sd in enumerate(ENSEMBLE_SEEDS):
            bg0 = rng.choice(g0, size=len(g0), replace=True)
            bg1 = rng.choice(g1, size=len(g1), replace=True)
            bi = np.concatenate([g_to_rows[int(gv)] for gv in np.concatenate([bg0, bg1])])
            if m_idx % 2 == 0:
                clf = LogisticRegression(C=0.18 if m_idx == 0 else 0.08, max_iter=600, random_state=sd)
                clf.fit(Xs[bi], y[bi], sample_weight=w[bi])
            else:
                clf = MLPClassifier(hidden_layer_sizes=(24, 12), activation="relu", alpha=1.2, max_iter=450, random_state=sd)
                clf.fit(Xs[bi], y[bi])
            self.members.append(clf)
        return self

    def predict_member_probs(self, X: np.ndarray, temperature_override: Optional[float] = None) -> np.ndarray:
        """Exact deployed operator: applies temperature consistently to every ensemble member logit."""
        t_val = float(self.temperature if temperature_override is None else temperature_override)
        Xs = self.scaler.transform(np.nan_to_num(X, nan=0.0))
        lg_prior = prob_to_logit(self.prior_lr.predict_proba(Xs[:, list(self.prior_idx)])[:, 1])
        out = np.zeros((Xs.shape[0], len(self.members)), dtype=np.float64)
        for e, clf in enumerate(self.members):
            pm = clf.predict_proba(Xs)[:, 1]
            lg = (0.65 * prob_to_logit(pm) + 0.35 * lg_prior) / t_val
            out[:, e] = logit_to_prob(lg)
        return out

    def fit_temperature_exact_operator(self, X_val: np.ndarray, y_val: np.ndarray, is_3d_samples: bool = False) -> float:
        """Optimize temperature T on the EXACT deployed mean-probability operator (resolves V41-T18!)."""
        y = np.asarray(y_val, dtype=int)

        def nll(t: float) -> float:
            if is_3d_samples:
                n, k, f = X_val.shape
                pr = self.predict_member_probs(X_val.reshape(n * k, f), temperature_override=t).reshape(n, k, -1).mean(axis=(1, 2))
            else:
                pr = self.predict_member_probs(X_val, temperature_override=t).mean(axis=1)
            return float(log_loss(y, np.clip(pr, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

        res = minimize_scalar(nll, bounds=(0.35, 3.50), method="bounded")
        self.temperature = float(res.x)
        return self.temperature


class SimpleRegularizedLogisticV41:
    """Simple regularized logistic regression baseline (`C in {0.1, 0.5, 1.0}` selected by val log loss, Section 6.1)."""

    def __init__(self, c_grid: Sequence[float] = (0.1, 0.5, 1.0)):
        self.c_grid = tuple(float(c) for c in c_grid)
        self.scaler = StandardScaler()
        self.clf: Optional[LogisticRegression] = None
        self.chosen_c: float = 0.5
        self.temperature: float = 1.0

    def fit_select_on_val(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        w_tr: Optional[np.ndarray] = None,
        is_samples_val: bool = False,
    ) -> "SimpleRegularizedLogisticV41":
        Xs = self.scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0))
        y = np.asarray(y_tr, dtype=int)
        w = np.ones(len(y), dtype=np.float64) if w_tr is None else np.asarray(w_tr, dtype=np.float64)
        best_ll, best_clf, best_c = 1e9, None, self.c_grid[0]
        for c_val in self.c_grid:
            clf = LogisticRegression(C=c_val, max_iter=800, random_state=42).fit(Xs, y, sample_weight=w)
            self.clf = clf
            p_va = self.predict_prob(X_va, is_samples=is_samples_val, temperature_override=1.0)
            ll = float(log_loss(y_va, np.clip(p_va, 1e-6, 1.0 - 1e-6)))
            if ll < best_ll:
                best_ll, best_clf, best_c = ll, clf, c_val
        self.clf = best_clf
        self.chosen_c = float(best_c)
        # Fit exact-operator temperature on val
        res = minimize_scalar(
            lambda t: float(log_loss(y_va, np.clip(self.predict_prob(X_va, is_samples=is_samples_val, temperature_override=float(t)), 1e-6, 1.0 - 1e-6))),
            bounds=(0.35, 3.0),
            method="bounded",
        )
        self.temperature = float(res.x)
        return self

    def predict_prob(self, X: np.ndarray, is_samples: bool = False, temperature_override: Optional[float] = None) -> np.ndarray:
        t_val = float(self.temperature if temperature_override is None else temperature_override)
        if not is_samples:
            Xs = self.scaler.transform(np.nan_to_num(X, nan=0.0))
            lg = prob_to_logit(self.clf.predict_proba(Xs)[:, 1])
            return logit_to_prob(lg / max(t_val, 0.25))
        n, k, d = X.shape
        Xs = self.scaler.transform(np.nan_to_num(X.reshape(-1, d), nan=0.0))
        lg = prob_to_logit(self.clf.predict_proba(Xs)[:, 1])
        return logit_to_prob(lg / max(t_val, 0.25)).reshape(n, k).mean(axis=1)


def predict_coherent_pcr_and_decompose(model: StageSafePCREnsembleV41, X_nkf: np.ndarray) -> Dict[str, np.ndarray]:
    n, k_cnt, f_dim = X_nkf.shape
    probs_nke = model.predict_member_probs(X_nkf.reshape(n * k_cnt, f_dim)).reshape(n, k_cnt, -1)
    p_mean = np.zeros(n, dtype=np.float64)
    u_mask = np.zeros(n, dtype=np.float64)
    u_pred = np.zeros(n, dtype=np.float64)
    u_total = np.zeros(n, dtype=np.float64)
    mask_share = np.zeros(n, dtype=np.float64)
    for i in range(n):
        d = decompose_total_uncertainty(probs_nke[i])
        p_mean[i], u_mask[i], u_pred[i], u_total[i], mask_share[i] = (
            d["p_mean"], d["u_mask"], d["u_pred"], d["u_total"], d["mask_variance_share"]
        )
    return {"p_mean": p_mean, "u_mask": u_mask, "u_pred": u_pred, "u_total": u_total, "mask_share": mask_share}


def extract_dev_bundles_v41(
    root: Path,
    df_split: pd.DataFrame,
    split_name: str,
    fold_map: Dict[str, int],
    s4_full: List[Lightweight3DUNetV4],
    s2_full: List[Lightweight3DUNetV4],
    s6_full: List[Lightweight3DUNetV4],
    oof_gi: Dict[int, Lightweight3DUNetV4],
    oof_zs: Dict[int, Lightweight3DUNetV4],
    oof_fp: Dict[int, Lightweight3DUNetV4],
    thresholds: Dict[str, float],
    device: torch.device,
) -> List[Dict[str, object]]:
    """Extract strictly OOF bundles on `train` (incl. S2-specific OOF!) and full-ensemble bundles on `val`/`cal`."""
    early_store = EarlyExamStore(root / "data" / "v4_early_only")
    late_prov = LateExamProvider(root / "data" / "v4_late_authorized")
    ref_store = ReferenceStore(root / "data" / "v4_references")

    bundles: List[Dict[str, object]] = []
    for _, row in df_split.iterrows():
        pid = str(row["patient_key"])
        if not early_store.has_exam("ispy2", pid):
            continue
        exam = early_store.load_early_exam("ispy2", pid)
        late = late_prov.get("ispy2", UpgradeAuthorization(pid, f"dev41_{split_name}", "UPGRADE_PHASE", "AUTHORIZED_DEV41"))
        ref = ref_store.load_reference("ispy2", pid)

        x_gi, _ = build_gain_invariant_early_channels(exam.pre, exam.early, eta=0.05)
        x_zs, _ = build_standard_zscore_early_channels(exam.pre, exam.early)
        x_fp, _ = build_full_phase_authorized_channels(exam.pre, exam.early, late.late, eta=0.05)

        if split_name == "train":
            f = int(fold_map[pid])
            e_out = predict_coherent_mask_samples([oof_gi[f]], x_gi, exam.spacing_dhw_mm, device, mc_per_model=9, threshold=thresholds["S4"], base_seed=2026 + f)
            s2_out = predict_coherent_mask_samples([oof_zs[f]], x_zs, exam.spacing_dhw_mm, device, mc_per_model=9, threshold=thresholds["S2"], base_seed=4026 + f)
            f_out = predict_coherent_mask_samples([oof_fp[f]], x_fp, exam.spacing_dhw_mm, device, mc_per_model=9, threshold=thresholds["S6"], base_seed=3026 + f)
            mc9_val_diag = None
        else:
            e_out = predict_coherent_mask_samples(s4_full, x_gi, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=thresholds["S4"], base_seed=2026)
            s2_out = predict_coherent_mask_samples(s2_full, x_zs, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=thresholds["S2"], base_seed=4026)
            f_out = predict_coherent_mask_samples(s6_full, x_fp, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=thresholds["S6"], base_seed=3026)
            # R11 diagnostic on val ONLY: compare single-model MC9 vs 3-seed MC3 uncertainty distribution!
            if split_name == "val":
                m9_out = predict_coherent_mask_samples([s4_full[0]], x_gi, exam.spacing_dhw_mm, device, mc_per_model=9, threshold=thresholds["S4"], base_seed=2026)
                b_m9 = extract_coherent_sample_feature_bundle(exam, m9_out["mask_samples"], m9_out["prob_samples"], m9_out["consensus_mask"], late_exam=None)
                mc9_val_diag = b_m9["mask_uncertainty"]
            else:
                mc9_val_diag = None

        b_e = extract_coherent_sample_feature_bundle(exam, e_out["mask_samples"], e_out["prob_samples"], e_out["consensus_mask"], late_exam=None)
        b_s2 = extract_coherent_sample_feature_bundle(exam, s2_out["mask_samples"], s2_out["prob_samples"], s2_out["consensus_mask"], late_exam=None)
        b_f = extract_coherent_sample_feature_bundle(exam, f_out["mask_samples"], f_out["prob_samples"], f_out["consensus_mask"], late_exam=late)
        s7_e = extract_early_features_for_mask(exam, ref["mask_ref"])
        s7_l = extract_authorized_late_features_for_mask(exam, late, ref["mask_ref"])

        bundles.append(
            {
                "patient_key": pid,
                "label_pcr": int(row["label_pcr"]),
                "clin_raw": [float(row.get(c, np.nan)) for c in CLIN_COLS],
                "reg_raw": [float(row.get(c, np.nan)) for c in DRUG_COLS_6],
                "early_sample_vecs": np.stack([_dict_to_vec(r, EARLY_HABITAT_FEATURE_NAMES) for r in b_e["sample_early_rows"]], axis=0),
                "early_cons_vec": _dict_to_vec(b_e["consensus_early"], EARLY_HABITAT_FEATURE_NAMES),
                "early_mask_unc": b_e["mask_uncertainty"],
                "s2_sample_vecs": np.stack([_dict_to_vec(r, EARLY_HABITAT_FEATURE_NAMES) for r in b_s2["sample_early_rows"]], axis=0),
                "s2_cons_vec": _dict_to_vec(b_s2["consensus_early"], EARLY_HABITAT_FEATURE_NAMES),
                "s2_mask_unc": b_s2["mask_uncertainty"],
                "full_sample_vecs": np.stack(
                    [np.concatenate([_dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(lr, AUTHORIZED_LATE_FEATURE_NAMES)]) for er, lr in zip(b_f["sample_early_rows"], b_f["sample_late_rows"])],
                    axis=0,
                ),
                "full_cons_vec": np.concatenate([_dict_to_vec(b_f["consensus_early"], EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(b_f["consensus_late"], AUTHORIZED_LATE_FEATURE_NAMES)]),
                "full_mask_unc": b_f["mask_uncertainty"],
                "s7_early_vec": _dict_to_vec(s7_e, EARLY_HABITAT_FEATURE_NAMES),
                "s7_full_vec": np.concatenate([_dict_to_vec(s7_e, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(s7_l, AUTHORIZED_LATE_FEATURE_NAMES)]),
                "r11_mc9_val_unc": mc9_val_diag,
            }
        )
    return bundles


def build_ctx_and_features(
    bundles: List[Dict[str, object]],
    clin_medians: np.ndarray,
    guard: RegimenSupportGuard,
    key: str,
    use_samples: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    clin_raw = np.array([b["clin_raw"] for b in bundles], dtype=np.float32)
    clin = np.where(np.isfinite(clin_raw), clin_raw, clin_medians[None, :])
    reg_raw = np.array([b["reg_raw"] for b in bundles], dtype=np.float32)
    reg_t = guard.transform(reg_raw)
    ctx = np.concatenate([clin, reg_t["masked_regimen"], reg_t["g_support"][:, None]], axis=1)
    y = np.array([b["label_pcr"] for b in bundles], dtype=int)
    if key == "clinical_only":
        return ctx, y, ctx
    if key == "clinical_plus_pred_vol":
        vols = np.array([[b["early_cons_vec"][1], b["early_cons_vec"][20]] for b in bundles], dtype=np.float32)  # log1p_vol + empty_flag
        return np.concatenate([ctx, vols], axis=1), y, ctx
    if not use_samples:
        img = np.stack([b[key] for b in bundles], axis=0)
        return np.concatenate([ctx, img], axis=1), y, ctx
    imgs = np.stack([b[key] for b in bundles], axis=0)
    ctx_rep = np.repeat(ctx[:, None, :], imgs.shape[1], axis=1)
    return np.concatenate([ctx_rep, imgs], axis=2), y, ctx


def _extract_mask_unc_5mat(bundles: List[Dict[str, object]]) -> np.ndarray:
    return np.array(
        [
            [
                b["early_mask_unc"]["mask_dice_disagreement"],
                b["early_mask_unc"]["mask_prob_entropy"],
                b["early_mask_unc"]["vol_cv"],
                float(np.log1p(max(b["early_cons_vec"][0], 0.0))),
                b["early_mask_unc"]["empty_mask_prob"],
            ]
            for b in bundles
        ],
        dtype=np.float64,
    )


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    src_status = subprocess.check_output(["git", "status", "--porcelain", "--", "configs", "src", "scripts", "tests"], cwd=root, text=True).strip()
    git_dirty = bool(src_status)
    all_status_lines = [ln for ln in subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).splitlines() if ln.strip()]
    src_tree_sha = compute_source_tree_sha256(root)
    print(f"[C3/C4-FREEZE-V4.1] Starting strictly development-only refit on {device} (git={git_sha[:10]}, src_dirty={git_dirty}, total_status={len(all_status_lines)})", flush=True)

    sel = json.loads((root / "reports" / "scientific_audit_v4" / "dev_segmentation_selection.json").read_text(encoding="utf-8"))
    oof_aud = json.loads((root / "reports" / "scientific_audit_v4_1" / "oof_provenance_audit.json").read_text(encoding="utf-8"))
    fold_map = {str(k): int(v) for k, v in json.loads((root / "artifacts" / "v4_1" / "private_oof_fold_map_v4_1.json").read_text(encoding="utf-8")).items()}
    thresholds = {
        "S0b_pe": float(sel["thresholds_val"]["S0b_pe"]),
        "S1": float(sel["thresholds_val"]["S1"]["best_threshold_val"]),
        "S2": float(sel["thresholds_val"]["S2"]["best_threshold_val"]),
        "S4": float(sel["thresholds_val"]["S3_S4"]["best_threshold_val"]),
        "S6": float(sel["thresholds_val"]["S6_full_phase"]["best_threshold_val"]),
    }

    early_dir = root / "artifacts" / "v4_seg_early_only"
    s6_dir = root / "artifacts" / "v4_seg_fullphase_authorized"
    oof_dir = root / "artifacts" / "v4_1" / "oof_segmenters"

    s4_full = [load_3d_unet(early_dir / f"S3_3d_gaininv_seed{sd}.pt", device) for sd in (17, 29, 43)]
    s2_full = [load_3d_unet(early_dir / f"S2_3d_zscore_seed{sd}.pt", device) for sd in (17, 29, 43)]
    s6_full = [load_3d_unet(s6_dir / f"S6_3d_fullphase6ch_seed{sd}.pt", device) for sd in (17, 29, 43)]
    oof_gi = {f: load_3d_unet(oof_dir / f"OOF_v41_gaininv_early_fold{f}.pt", device) for f in range(3)}
    oof_zs = {f: load_3d_unet(oof_dir / f"OOF_v41_zscore_early_fold{f}.pt", device) for f in range(3)}
    oof_fp = {f: load_3d_unet(oof_dir / f"OOF_v41_authorized_full_fold{f}.pt", device) for f in range(3)}

    # Dependency-fingerprinted bundle cache (V41-T06: auto-invalidates on ANY OOF or schema change!)
    oof_shas = sorted(sha256_file(p) for p in oof_dir.glob("*.pt"))
    cache_fp = hashlib.sha256(f"{FEATURE_SCHEMA_VERSION_V41}|{oof_aud['private_fold_map_sha256']}|{'|'.join(oof_shas)}".encode()).hexdigest()[:12]
    cache_path = root / "artifacts" / "v4_1" / f"dev_bundles_v41_{cache_fp}.pkl"

    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    reg = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_real_regimen_v3.parquet")
    dev_df = sp[sp["split"].isin(["train", "val", "calibration"])].merge(
        reg[["patient_key", *DRUG_COLS_6]].drop_duplicates("patient_key"), on="patient_key", how="left"
    )
    df_tr = dev_df[dev_df["split"] == "train"].sort_values("patient_key").reset_index(drop=True)
    df_va = dev_df[dev_df["split"] == "val"].sort_values("patient_key").reset_index(drop=True)
    df_ca = dev_df[dev_df["split"] == "calibration"].sort_values("patient_key").reset_index(drop=True)

    cache_log = {"cache_fingerprint": cache_fp, "cache_path": str(cache_path.relative_to(root)).replace("\\", "/")}
    if cache_path.exists():
        print(f"[C3-V4.1] Fingerprint matched -> loading cached dev bundles {cache_path.name}", flush=True)
        with cache_path.open("rb") as f:
            bc = pickle.load(f)
        b_tr, b_va, b_ca = bc["train"], bc["val"], bc["calibration"]
        cache_log["cache_hit"] = True
    else:
        print(f"[C3-V4.1] Fingerprint {cache_fp} miss -> extracting strict OOF train + val + cal bundles...", flush=True)
        b_tr = extract_dev_bundles_v41(root, df_tr, "train", fold_map, s4_full, s2_full, s6_full, oof_gi, oof_zs, oof_fp, thresholds, device)
        b_va = extract_dev_bundles_v41(root, df_va, "val", fold_map, s4_full, s2_full, s6_full, oof_gi, oof_zs, oof_fp, thresholds, device)
        b_ca = extract_dev_bundles_v41(root, df_ca, "calibration", fold_map, s4_full, s2_full, s6_full, oof_gi, oof_zs, oof_fp, thresholds, device)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as f:
            pickle.dump({"fingerprint": cache_fp, "train": b_tr, "val": b_va, "calibration": b_ca}, f)
        cache_log["cache_hit"] = False
    (root / "reports" / "scientific_audit_v4_1" / "cache_invalidation_log.json").write_text(json.dumps(cache_log, indent=2), encoding="utf-8")

    # R11 quantitative MC9 single-OOF vs 3x3 ensemble distribution diagnostic strictly on `val`
    mc9_dis = np.array([b["r11_mc9_val_unc"]["mask_dice_disagreement"] for b in b_va], dtype=np.float64)
    e33_dis = np.array([b["early_mask_unc"]["mask_dice_disagreement"] for b in b_va], dtype=np.float64)
    mc9_ent = np.array([b["r11_mc9_val_unc"]["mask_prob_entropy"] for b in b_va], dtype=np.float64)
    e33_ent = np.array([b["early_mask_unc"]["mask_prob_entropy"] for b in b_va], dtype=np.float64)
    r11_diag = {
        "n_val": len(b_va),
        "single_MC9_mean_dice_disagreement": round(float(mc9_dis.mean()), 4),
        "deploy_3x3_mean_dice_disagreement": round(float(e33_dis.mean()), 4),
        "ratio_3x3_over_MC9_disagreement": round(float(e33_dis.mean() / max(mc9_dis.mean(), 1e-6)), 3),
        "single_MC9_mean_prob_entropy": round(float(mc9_ent.mean()), 4),
        "deploy_3x3_mean_prob_entropy": round(float(e33_ent.mean()), 4),
        "disclosure": "Training OOF used single-model MC=9 for compute efficiency; deployment (val/cal/test) uses identically configured 3-seed x MC=3=9 ensemble. 3x3 captures inter-seed epistemic spread and yields higher spatial disagreement than single-model MC9.",
    }

    # Fit train-only clinical medians & RegimenSupportGuard
    clin_medians = np.nanmedian(np.array([b["clin_raw"] for b in b_tr], dtype=np.float32), axis=0).astype(np.float32)
    guard = RegimenSupportGuard(class_cols=DRUG_COLS_6, min_train_support=10)
    guard.fit(np.array([b["reg_raw"] for b in b_tr], dtype=np.float32))

    # Build train matrices (pooled K=9 samples with equal 1/K per-patient weight so each patient weighs 1.0!)
    X_clin_tr, y_tr, _ = build_ctx_and_features(b_tr, clin_medians, guard, "clinical_only", False)
    X_cvol_tr, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "clinical_plus_pred_vol", False)
    X_e_tr_s, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "early_sample_vecs", True)
    X_e_tr_c, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "early_cons_vec", False)
    X_s2_tr_s, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "s2_sample_vecs", True)
    X_f_tr_s, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "full_sample_vecs", True)
    X_s7e_tr, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "s7_early_vec", False)
    X_s7f_tr, _, _ = build_ctx_and_features(b_tr, clin_medians, guard, "s7_full_vec", False)

    k_tr = X_e_tr_s.shape[1]
    y_pool = np.repeat(y_tr, k_tr)
    w_pool = np.full(len(y_pool), 1.0 / float(k_tr), dtype=np.float64)
    g_pool = np.repeat(np.arange(len(y_tr)), k_tr)

    clin_idx = (0, 1, 2, 3)
    stage_safe_idx = (0, 1, 2, 3, 12)  # age, HR, HER2, TripleNeg, log1p_early_lesion_vol_cc

    m_clin = StageSafePCREnsembleV41(X_clin_tr.shape[1], clin_idx).fit(X_clin_tr, y_tr)
    m_cvol = StageSafePCREnsembleV41(X_cvol_tr.shape[1], (0, 1, 2, 3, 11)).fit(X_cvol_tr, y_tr)
    m_s5_early = StageSafePCREnsembleV41(X_e_tr_s.shape[2], stage_safe_idx).fit(X_e_tr_s.reshape(-1, X_e_tr_s.shape[2]), y_pool, w_pool, g_pool)
    m_s5_cons = StageSafePCREnsembleV41(X_e_tr_c.shape[1], stage_safe_idx).fit(X_e_tr_c, y_tr)
    m_s2_indep = StageSafePCREnsembleV41(X_s2_tr_s.shape[2], stage_safe_idx).fit(X_s2_tr_s.reshape(-1, X_s2_tr_s.shape[2]), y_pool, w_pool, g_pool)
    m_s6_full = StageSafePCREnsembleV41(X_f_tr_s.shape[2], stage_safe_idx).fit(X_f_tr_s.reshape(-1, X_f_tr_s.shape[2]), y_pool, w_pool, g_pool)
    m_s7_early = StageSafePCREnsembleV41(X_s7e_tr.shape[1], stage_safe_idx).fit(X_s7e_tr, y_tr)
    m_s7_full = StageSafePCREnsembleV41(X_s7f_tr.shape[1], stage_safe_idx).fit(X_s7f_tr, y_tr)

    # ---- Exact-Operator Temperature Scaling strictly on `val` (NEVER `calibration`!) ----
    X_clin_va, y_va, ctx_va = build_ctx_and_features(b_va, clin_medians, guard, "clinical_only", False)
    X_cvol_va, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "clinical_plus_pred_vol", False)
    X_e_va_s, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "early_sample_vecs", True)
    X_e_va_c, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "early_cons_vec", False)
    X_s2_va_s, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "s2_sample_vecs", True)
    X_f_va_s, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "full_sample_vecs", True)
    X_s7e_va, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "s7_early_vec", False)
    X_s7f_va, _, _ = build_ctx_and_features(b_va, clin_medians, guard, "s7_full_vec", False)

    m_clin.fit_temperature_exact_operator(X_clin_va, y_va, False)
    m_cvol.fit_temperature_exact_operator(X_cvol_va, y_va, False)
    m_s5_early.fit_temperature_exact_operator(X_e_va_s, y_va, True)
    m_s5_cons.fit_temperature_exact_operator(X_e_va_c, y_va, False)
    m_s2_indep.fit_temperature_exact_operator(X_s2_va_s, y_va, True)
    m_s6_full.fit_temperature_exact_operator(X_f_va_s, y_va, True)
    m_s7_early.fit_temperature_exact_operator(X_s7e_va, y_va, False)
    m_s7_full.fit_temperature_exact_operator(X_s7f_va, y_va, False)

    # Simple regularized logistic baselines (C in {0.1, 0.5, 1.0} by val log loss, Section 6.1)
    m_s5_lr = SimpleRegularizedLogisticV41().fit_select_on_val(
        X_e_tr_s.reshape(-1, X_e_tr_s.shape[2]), y_pool, X_e_va_s, y_va, w_tr=w_pool, is_samples_val=True
    )
    m_clin_lr = SimpleRegularizedLogisticV41().fit_select_on_val(
        X_clin_tr, y_tr, X_clin_va, y_va, w_tr=None, is_samples_val=False
    )

    val_e = predict_coherent_pcr_and_decompose(m_s5_early, X_e_va_s)
    val_s2 = predict_coherent_pcr_and_decompose(m_s2_indep, X_s2_va_s)
    val_f = predict_coherent_pcr_and_decompose(m_s6_full, X_f_va_s)
    val_c_p = m_clin.predict_member_probs(X_clin_va).mean(axis=1)
    print(
        f"[C3-V4.1] Val AUROC -> Clin={roc_auc_score(y_va, val_c_p):.4f} | "
        f"S2_Indep={roc_auc_score(y_va, val_s2['p_mean']):.4f} | "
        f"S5_Early={roc_auc_score(y_va, val_e['p_mean']):.4f} | "
        f"S6_Full={roc_auc_score(y_va, val_f['p_mean']):.4f}",
        flush=True,
    )

    # ---- Stage C4: Policy Hyperparameter & SRC-VoI Selection strictly on `val` ----
    oracle = UtilityCostOracle(c_abbreviated=1.00, c_delayed_upgrade=0.15, c_visit_overhead=0.40, c_referral=0.35, c_wrong_fn=4.00, c_wrong_fp=2.00)
    ledger_p3 = SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10))

    seg_u_va_e = np.array([b["early_mask_unc"]["mask_dice_disagreement"] + b["early_mask_unc"]["empty_mask_prob"] for b in b_va], dtype=np.float64)
    seg_u_va_f = np.array([b["full_mask_unc"]["mask_dice_disagreement"] + b["full_mask_unc"]["empty_mask_prob"] for b in b_va], dtype=np.float64)

    idx0, idx1 = np.where(y_va == 0)[0], np.where(y_va == 1)[0]
    f0, f1 = np.concatenate([idx0[0::2], idx1[0::2]]), np.concatenate([idx0[1::2], idx1[1::2]])
    best_p6 = {"w_mask": 1.0, "w_seg": 0.05, "tau": 0.05, "val_loss": 999.0}
    for wm in (1.0, 2.0, 4.0):
        for ws in (0.0, 0.05, 0.15):
            for tau in (0.05, 0.12, 0.25):
                u1 = np.sqrt(val_e["u_pred"] + wm * val_e["u_mask"] + (ws * seg_u_va_e) ** 2)
                u2 = np.sqrt(val_f["u_pred"] + wm * val_f["u_mask"] + (ws * seg_u_va_f) ** 2)
                ls = []
                for ci, ei in ((f0, f1), (f1, f0)):
                    th = fit_two_stage_conformal_controller(y_va[ci], val_e["p_mean"][ci], val_f["p_mean"][ci], ledger_p3, u1[ci], u2[ci], tau=tau)
                    out = run_two_stage_conformal_policy(th, val_e["p_mean"][ei], lambda k, e=ei: val_f["p_mean"][e[k]], u1[ei], lambda k, e=ei: u2[e[k]])
                    ls.append(float(evaluate_policy_dual_estimands(y_va[ei], out["decisions"], out["did_upgrade_phase"], oracle=oracle)["mean_total_utility_loss"]))
                if float(np.mean(ls)) < best_p6["val_loss"]:
                    best_p6 = {"w_mask": wm, "w_seg": ws, "tau": tau, "val_loss": float(np.mean(ls))}

    u1_va_p5 = np.sqrt(val_e["u_pred"])
    u2_va_p5 = np.sqrt(val_f["u_pred"])
    u1_va_p6 = np.sqrt(val_e["u_pred"] + best_p6["w_mask"] * val_e["u_mask"] + (best_p6["w_seg"] * seg_u_va_e) ** 2)
    u2_va_p6 = np.sqrt(val_f["u_pred"] + best_p6["w_mask"] * val_f["u_mask"] + (best_p6["w_seg"] * seg_u_va_f) ** 2)

    p8_cfg = optimize_vopt_coins_policy_on_val(
        y_va, val_e["p_mean"], val_f["p_mean"], u1_va_p6, u2_va_p6,
        alpha_fn_budget=0.12, alpha_fp_budget=0.15, oracle=oracle, tau=best_p6["tau"], min_coverage_target=0.30,
    )

    best_p0d_margin, best_p0d_loss = 0.20, 999.0
    for margin in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        dec1 = np.where(val_e["p_mean"] >= 0.5 + margin, 1, np.where(val_e["p_mean"] <= 0.5 - margin, 0, -1))
        upg = (dec1 == -1)
        dec2 = np.where(upg, np.where(val_f["p_mean"] >= 0.5 + margin * 0.7, 1, np.where(val_f["p_mean"] <= 0.5 - margin * 0.7, 0, -1)), dec1)
        l_m = float(evaluate_policy_dual_estimands(y_va, dec2, upg, oracle=oracle)["mean_total_utility_loss"])
        if l_m < best_p0d_loss:
            best_p0d_loss, best_p0d_margin = l_m, margin

    # ---- Independent Conformal Calibration ONCE on untouched `calibration` (N=92) ----
    X_clin_ca, y_ca, ctx_ca = build_ctx_and_features(b_ca, clin_medians, guard, "clinical_only", False)
    X_e_ca_s, _, _ = build_ctx_and_features(b_ca, clin_medians, guard, "early_sample_vecs", True)
    X_f_ca_s, _, _ = build_ctx_and_features(b_ca, clin_medians, guard, "full_sample_vecs", True)
    cal_c_p = m_clin.predict_member_probs(X_clin_ca).mean(axis=1)
    cal_e = predict_coherent_pcr_and_decompose(m_s5_early, X_e_ca_s)
    cal_f = predict_coherent_pcr_and_decompose(m_s6_full, X_f_ca_s)
    seg_u_ca_e = np.array([b["early_mask_unc"]["mask_dice_disagreement"] + b["early_mask_unc"]["empty_mask_prob"] for b in b_ca], dtype=np.float64)
    seg_u_ca_f = np.array([b["full_mask_unc"]["mask_dice_disagreement"] + b["full_mask_unc"]["empty_mask_prob"] for b in b_ca], dtype=np.float64)

    u1_ca_p5, u2_ca_p5 = np.sqrt(cal_e["u_pred"]), np.sqrt(cal_f["u_pred"])
    u1_ca_p6 = np.sqrt(cal_e["u_pred"] + best_p6["w_mask"] * cal_e["u_mask"] + (best_p6["w_seg"] * seg_u_ca_e) ** 2)
    u2_ca_p6 = np.sqrt(cal_f["u_pred"] + best_p6["w_mask"] * cal_f["u_mask"] + (best_p6["w_seg"] * seg_u_ca_f) ** 2)

    # Fit bounded matched VoI pair: P9a (predictor/clinical ONLY) vs P9b (SRC-VoI: predictor + mask reliability!)
    X_voi_va_p9a = build_voi_stage1_features(val_e["p_mean"], val_e["u_pred"], ctx_va, include_mask_reliability=False)
    X_voi_va_p9b = build_voi_stage1_features(val_e["p_mean"], val_e["u_pred"], ctx_va, include_mask_reliability=True, u_mask=val_e["u_mask"], u_total=val_e["u_total"], mask_unc_mat=_extract_mask_unc_5mat(b_va))

    p9a_model, p9a_log = select_and_fit_src_voi_on_dev(
        "P9a_PredOnly_VoI", False, y_va, val_e["p_mean"], val_f["p_mean"], X_voi_va_p9a,
        u1_va_p5, u2_va_p5, y_ca, cal_e["p_mean"], cal_f["p_mean"], u1_ca_p5, u2_ca_p5,
        oracle=oracle, tau=best_p6["tau"], min_overall_cov=0.30, min_class_cov=0.20, max_upgrade_rate=0.80,
    )
    p9b_model, p9b_log = select_and_fit_src_voi_on_dev(
        "P9b_SRC_VoI", True, y_va, val_e["p_mean"], val_f["p_mean"], X_voi_va_p9b,
        u1_va_p6, u2_va_p6, y_ca, cal_e["p_mean"], cal_f["p_mean"], u1_ca_p6, u2_ca_p6,
        oracle=oracle, tau=best_p6["tau"], min_overall_cov=0.30, min_class_cov=0.20, max_upgrade_rate=0.80,
    )
    print(f"[C4-V4.1] P9a ({p9a_log['feasibility_status']}): {p9a_log['chosen']}", flush=True)
    print(f"[C4-V4.1] P9b ({p9b_log['feasibility_status']}): {p9b_log['chosen']}", flush=True)

    # Shuffled-mask-uncertainty negative control VoI (dev-fitted on permuted mask reliability!)
    rng_sh = np.random.default_rng(777)
    perm_va = rng_sh.permutation(len(b_va))
    X_voi_va_shuf = build_voi_stage1_features(val_e["p_mean"], val_e["u_pred"], ctx_va, include_mask_reliability=True, u_mask=val_e["u_mask"][perm_va], u_total=val_e["u_total"][perm_va], mask_unc_mat=_extract_mask_unc_5mat(b_va)[perm_va])
    p9_shuf_model, p9_shuf_log = select_and_fit_src_voi_on_dev(
        "P9_ShuffledMaskUnc_NegCtrl", True, y_va, val_e["p_mean"], val_f["p_mean"], X_voi_va_shuf,
        u1_va_p5, u2_va_p5, y_ca, cal_e["p_mean"], cal_f["p_mean"], u1_ca_p5, u2_ca_p5,
        oracle=oracle, tau=best_p6["tau"], min_overall_cov=0.30, min_class_cov=0.20, max_upgrade_rate=0.80,
    )

    ledgers = {
        "P1_naive_invalid": SequentialAlphaLedger(0.12, 0.15, (0.12, 0.12), (0.15, 0.15), allow_invalid_negative_control=True),
        "P2_equal_split": SequentialAlphaLedger(0.12, 0.15, (0.06, 0.06), (0.075, 0.075)),
        "P3_unequal_split": SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10)),
        "P8_DevUtility_AlphaSplit_Entropy": SequentialAlphaLedger(0.12, 0.15, tuple(p8_cfg["stage_alphas_fn"]), tuple(p8_cfg["stage_alphas_fp"])),
    }
    controllers = {
        "P1_naive_invalid": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P1_naive_invalid"]),
        "P2_equal_split": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P2_equal_split"]),
        "P3_unequal_split": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P3_unequal_split"]),
        "P5_pred_unc_only": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P3_unequal_split"], u1_ca_p5, u2_ca_p5, tau=best_p6["tau"]),
        "P6_propagated_mask_pred": fit_two_stage_conformal_controller(y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P3_unequal_split"], u1_ca_p6, u2_ca_p6, tau=best_p6["tau"]),
        "P8_DevUtility_AlphaSplit_Entropy": fit_two_stage_conformal_controller(
            y_ca, cal_e["p_mean"], cal_f["p_mean"], ledgers["P8_DevUtility_AlphaSplit_Entropy"], u1_ca_p6, u2_ca_p6,
            tau=best_p6["tau"], voi_upgrade_max_cost_gap=p8_cfg["voi_entropy_threshold"],
        ),
    }
    # Lock dev upgrade rate of P9b on val for fair non-adaptive RandomUpgrade comparator!
    dev_locked_random_upg_rate = float(p9b_log["chosen"]["val_cv_upgrade_rate"])

    # Save policy dev selection log
    (root / "reports" / "scientific_audit_v4_1" / "policy_dev_selection.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "r11_mc9_vs_3x3_val_diagnostic": r11_diag,
                "p6_val_hyperparams": best_p6,
                "p8_DevUtility_AlphaSplit_Entropy_val": p8_cfg,
                "p0d_val_margin": best_p0d_margin,
                "p9a_PredOnly_VoI": p9a_log,
                "p9b_SRC_VoI": p9b_log,
                "p9_ShuffledMaskUnc_NegCtrl": p9_shuf_log,
                "dev_locked_random_upgrade_rate": dev_locked_random_upg_rate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    frozen_dir = root / "artifacts" / "v4_1" / "frozen_models"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = frozen_dir / "v4_1_pcr_and_policy_bundle.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(
            {
                "feature_schema_version": FEATURE_SCHEMA_VERSION_V41,
                "clin_medians": clin_medians,
                "regimen_guard": guard,
                "thresholds_seg": thresholds,
                "models": {
                    "clinical_only": m_clin,
                    "clinical_simple_logistic": m_clin_lr,
                    "clinical_plus_pred_vol": m_cvol,
                    "s5_early": m_s5_early,
                    "s5_simple_logistic": m_s5_lr,
                    "s5_consensus_hard": m_s5_cons,
                    "s2_independent_early": m_s2_indep,
                    "s6_full": m_s6_full,
                    "s7_oracle_early": m_s7_early,
                    "s7_oracle_full": m_s7_full,
                },
                "p6_hyperparams": best_p6,
                "p8_config": p8_cfg,
                "p0d_margin_val": best_p0d_margin,
                "dev_locked_random_upg_rate": dev_locked_random_upg_rate,
                "controllers": controllers,
                "src_voi_models": {"P9a_PredOnly_VoI": p9a_model, "P9b_SRC_VoI": p9b_model, "P9_ShuffledMaskUnc_NegCtrl": p9_shuf_model},
                "calibration_arrays": {
                    "y_cal": y_ca,
                    "p_clin_cal": cal_c_p,
                    "p1_cal": cal_e["p_mean"],
                    "p2_cal": cal_f["p_mean"],
                    "u1_p6_cal": u1_ca_p6,
                    "early_cons_cal": np.stack([b["early_cons_vec"] for b in b_ca], axis=0),
                },
            },
            f,
        )

    # Build immutable freeze manifest `splits/freeze_manifest_v4_1.json` with REAL V4.1 source commit SHA (R05!)
    files_to_hash = [
        root / "configs" / "protocol_v4_1.yaml",
        root / "reports" / "scientific_audit_v4_1" / "oof_provenance_audit.json",
        root / "reports" / "scientific_audit_v4_1" / "policy_dev_selection.json",
        root / "data" / "v4_1_inference_inputs" / "label_free_input_manifest_v4_1.json",
        bundle_path,
    ]
    for d_sub in (early_dir, s6_dir, oof_dir):
        files_to_hash.extend(sorted(d_sub.glob("*.pt")))

    sha_map = {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in files_to_hash if p.exists()}
    manifest = {
        "gate": "C5_FROZEN_V4_1_DEVELOPMENT_MANIFEST",
        "protocol_version": "4.1",
        "feature_schema_version": FEATURE_SCHEMA_VERSION_V41,
        "source_git_commit": git_sha,
        "source_tree_dirty_at_freeze": git_dirty,
        "repo_generated_or_untracked_count_at_freeze": len(all_status_lines),
        "source_tree_sha256": src_tree_sha,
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
        "temperatures_val_exact_operator": {
            "clinical_only": round(m_clin.temperature, 4),
            "clinical_plus_pred_vol": round(m_cvol.temperature, 4),
            "s5_early": round(m_s5_early.temperature, 4),
            "s5_consensus_hard": round(m_s5_cons.temperature, 4),
            "s2_independent_early": round(m_s2_indep.temperature, 4),
            "s6_full": round(m_s6_full.temperature, 4),
            "s7_oracle_early": round(m_s7_early.temperature, 4),
            "s7_oracle_full": round(m_s7_full.temperature, 4),
        },
        "sha256_manifest": sha_map,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    man_p = root / "splits" / "freeze_manifest_v4_1.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[C4-FREEZE-V4.1] Frozen {len(sha_map)} artifacts (git={git_sha[:10]}, dirty={git_dirty}) in {manifest['elapsed_sec']}s -> {man_p}", flush=True)


if __name__ == "__main__":
    main()
