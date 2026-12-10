"""Clinical & Tabular Baselines (B00 Majority/Prevalence, B01 ElasticNet Logistic, B02 HistGBDT).

Uses strictly TrainOnlyTabularPreprocessor and locked patient-grouped splits.
Can be executed immediately once real harmonized clinical CSV/Parquet is prepared in G0.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import summarize_predictions


def run_tabular_baselines(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str = "label_pcr",
    eval_split: str = "val",
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Train B00, B01, B02 strictly on split=='train' and evaluate on eval_split."""
    train_df = df[df["split"] == "train"].copy()
    eval_df = df[df["split"] == eval_split].copy()
    if len(train_df) == 0 or len(eval_df) == 0:
        raise ValueError(f"Empty train ({len(train_df)}) or eval ({len(eval_df)}) split.")

    prep = TrainOnlyTabularPreprocessor(feature_cols).fit(train_df)
    x_tr, m_tr = prep.transform(train_df)
    x_ev, m_ev = prep.transform(eval_df)
    x_tr_full = np.concatenate([x_tr, m_tr], axis=1)
    x_ev_full = np.concatenate([x_ev, m_ev], axis=1)

    y_tr = train_df[label_col].to_numpy(dtype=np.int64)
    y_ev = eval_df[label_col].to_numpy(dtype=np.int64)

    results: Dict[str, Dict[str, float]] = {}

    # B00: Prevalence baseline
    prev = float(np.mean(y_tr))
    p_b00 = np.full(len(y_ev), prev, dtype=np.float64)
    results["B00_prevalence"] = summarize_predictions(y_ev, p_b00, np.ones_like(p_b00))

    # B01: Regularized Logistic Regression (strong small-sample clinical baseline)
    b01 = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    b01.fit(x_tr_full, y_tr)
    p_b01 = b01.predict_proba(x_ev_full)[:, 1]
    u_b01 = 1.0 - np.abs(2.0 * p_b01 - 1.0)
    results["B01_clinical_logreg"] = summarize_predictions(y_ev, p_b01, u_b01)

    # B02: Nonlinear HistGradientBoosting tabular baseline
    b02 = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, random_state=seed)
    b02.fit(x_tr_full, y_tr)
    p_b02 = b02.predict_proba(x_ev_full)[:, 1]
    u_b02 = 1.0 - np.abs(2.0 * p_b02 - 1.0)
    results["B02_clinical_hgbdt"] = summarize_predictions(y_ev, p_b02, u_b02)

    return results
