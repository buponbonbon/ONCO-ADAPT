"""Statistical evaluation, paired bootstrap CIs, calibration, and selective risk metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with fixed uniform bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def compute_aurc(y_true: np.ndarray, y_prob: np.ndarray, uncertainty: np.ndarray) -> float:
    """Area Under the Risk-Coverage curve (lower is better)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob) >= 0.5).astype(np.int64)
    errors = (y_pred != y_true).astype(np.float64)
    order = np.argsort(np.asarray(uncertainty, dtype=np.float64))  # most certain first
    sorted_err = errors[order]
    n = len(sorted_err)
    if n == 0:
        return 0.0
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1)
    return float(np.mean(cum_risk))


def paired_bootstrap_auroc_ci(
    y_true: np.ndarray,
    prob_model: np.ndarray,
    prob_baseline: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> Dict[str, Tuple[float, float, float]]:
    """Stratified patient-level paired bootstrap for AUROC and Delta-AUROC (95% CI)."""
    y = np.asarray(y_true, dtype=np.int64)
    pm = np.asarray(prob_model, dtype=np.float64)
    pb = np.asarray(prob_baseline, dtype=np.float64)

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both positive and negative classes are required for AUROC.")

    auroc_m = float(roc_auc_score(y, pm))
    auroc_b = float(roc_auc_score(y, pb))
    delta_point = auroc_m - auroc_b

    rng = np.random.default_rng(seed)
    boot_m, boot_b, boot_d = [], [], []
    for _ in range(n_bootstrap):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        am = roc_auc_score(y[idx], pm[idx])
        ab = roc_auc_score(y[idx], pb[idx])
        boot_m.append(am)
        boot_b.append(ab)
        boot_d.append(am - ab)

    return {
        "model_auroc": (auroc_m, float(np.percentile(boot_m, 2.5)), float(np.percentile(boot_m, 97.5))),
        "baseline_auroc": (auroc_b, float(np.percentile(boot_b, 2.5)), float(np.percentile(boot_b, 97.5))),
        "delta_auroc": (delta_point, float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))),
    }


def summarize_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty: np.ndarray,
) -> Dict[str, float]:
    """Compute core discrimination, calibration, and selective reliability metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": compute_ece(y, p, n_bins=10),
        "aurc": compute_aurc(y, p, uncertainty),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty: np.ndarray | None = None,
) -> Dict[str, float]:
    """Rounded full metric summary using binary entropy fallback if uncertainty is None."""
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if uncertainty is None:
        unc = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    else:
        unc = np.asarray(uncertainty, dtype=np.float64)
    raw = summarize_predictions(y_true, p, unc)
    return {k: round(float(v), 4) for k, v in raw.items()}


def paired_bootstrap_delta(
    y_true: np.ndarray,
    prob_model: np.ndarray,
    prob_baseline: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, object]:
    """Stratified patient-level paired bootstrap 95% CIs for AUROC, AUPRC, and Brier deltas."""
    y = np.asarray(y_true, dtype=np.int64)
    pm = np.clip(np.asarray(prob_model, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pb = np.clip(np.asarray(prob_baseline, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    d_auc = float(roc_auc_score(y, pm) - roc_auc_score(y, pb))
    d_ap = float(average_precision_score(y, pm) - average_precision_score(y, pb))
    d_br = float(brier_score_loss(y, pm) - brier_score_loss(y, pb))

    rng = np.random.default_rng(seed)
    b_auc, b_ap, b_br = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        b_auc.append(roc_auc_score(y[idx], pm[idx]) - roc_auc_score(y[idx], pb[idx]))
        b_ap.append(average_precision_score(y[idx], pm[idx]) - average_precision_score(y[idx], pb[idx]))
        b_br.append(brier_score_loss(y[idx], pm[idx]) - brier_score_loss(y[idx], pb[idx]))

    return {
        "delta_auroc": round(d_auc, 4),
        "delta_auroc_ci95": [round(float(np.percentile(b_auc, 2.5)), 4), round(float(np.percentile(b_auc, 97.5)), 4)],
        "delta_auprc": round(d_ap, 4),
        "delta_auprc_ci95": [round(float(np.percentile(b_ap, 2.5)), 4), round(float(np.percentile(b_ap, 97.5)), 4)],
        "delta_brier": round(d_br, 4),
        "delta_brier_ci95": [round(float(np.percentile(b_br, 2.5)), 4), round(float(np.percentile(b_br, 97.5)), 4)],
    }
