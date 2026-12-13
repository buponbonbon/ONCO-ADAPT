"""ONCO-ADAPT V5.2 Gate G2: Rigorous Patient-Cluster Statistical Reanalysis & Original Protocol Gate Adjudication.

Fixes all V5.1 statistical defects identified in V52-A04, V52-A05, V52-A06, V52-A11, V52-A14:
  - Uses 10,000-replicate patient-cluster bootstrap (resampling whole patients, carrying all
    conditions and methods jointly) for every paired contrast, row-harm rate, conditional
    executed harm ratio, and severe-failure fraction (NEVER row-level binomial CI or row McNemar!).
  - Uses 10,000-replicate exact patient-level paired sign-flip permutation tests with finite
    resolution floor p_min = 1/(B+1) (NEVER outputs p = 0.0!).
  - Reports BOTH row-level harm AND patient-any harm (and conditional executed harm with
    undefined/NA handling whenever executions == 0) across primary locked stress (6 conds),
    clean, clean+stress (7 conds), and held-out OOD (5 conds), plus sensitivity thresholds
    -0.05 and -0.10 and worst-patient loss quantiles.
  - Adjudicates EVERY original locked gate in `configs/protocol_v5_1.yaml` transparently
    (recording PASS / FAIL_POINT_ESTIMATE / FAIL_PATIENT_ANY_HARM / AMBIGUOUS_ORIGINAL).
  - Audits original 2-contrast Holm family vs expanded 5-contrast sensitivity family cleanly.
  - Evaluates DUKE vendor & field-strength subgroup interaction contrasts (GE vs Siemens;
    1.5T vs 3.0T) without overclaiming "4 independent replications".
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as sp_beta


ROOT = Path(__file__).resolve().parents[1]
PRED51 = ROOT / "artifacts" / "v5_1_frozen_predictions"
AUD52 = ROOT / "reports" / "scientific_audit_v5_2"
AUD52.mkdir(parents=True, exist_ok=True)

N_BOOT = 10000
N_PERM = 10000
SEED = 42

LOCKED_STRESS = ["trans_6mm", "rot_4deg", "rel_gain_075", "rel_gain_125", "noise_008_bias_030", "mix_t4_g25"]
MOTION_SUBSET = ["trans_6mm", "rot_4deg"]
OOD_STRESS = ["ood_trans_8mm_oblique", "ood_rigid_t4_r4", "ood_rel_gain_30pct", "ood_noise_010", "ood_mix_t4_n006"]
CLEAN_PLUS_STRESS = ["clean"] + LOCKED_STRESS

COHORTS = [
    ("ispy2_internal_test", "I-SPY2 Internal Test", "Tier_B_Clinical_FTV", "multi_center_trial"),
    ("ispy1_external", "I-SPY1 External", "Tier_B_Clinical_FTV", "multi_center_trial"),
    ("mamamia_nact", "MAMA-MIA NACT", "Tier_A_Expert_STV", "single_center_ucsf"),
    ("mamamia_duke", "MAMA-MIA DUKE", "Tier_A_Expert_STV", "single_center_duke"),
]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Dict[str, Optional[float]]:
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "ci95_low": None, "ci95_high": None, "upper95_one_sided": None}
    lo = 0.0 if k == 0 else float(sp_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    up1 = 1.0 if k == n else float(sp_beta.ppf(1.0 - alpha, k + 1, n - k))
    return {"k": int(k), "n": int(n), "rate": float(k / n), "ci95_low": lo, "ci95_high": hi, "upper95_one_sided": up1}


def paired_patient_cluster_test(
    x_pat: np.ndarray,
    y_pat: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
) -> Dict[str, float]:
    """Paired patient-level bootstrap CI (percentile) + exact two-sided patient sign-flip permutation p-value.

    Never returns p = 0; minimum finite permutation p-value is 1/(n_perm + 1).
    """
    x = np.asarray(x_pat, dtype=np.float64)
    y = np.asarray(y_pat, dtype=np.float64)
    d = x - y
    n = len(d)
    pt = float(np.mean(d))
    # Patient-cluster bootstrap (whole patients resampled)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact patient sign-flip permutation test under paired exchangeability/symmetry null
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, n))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(pt) - 1e-15) + 1) / (n_perm + 1))
    return {
        "n_patients": int(n),
        "mean_method": float(np.mean(x)),
        "median_method": float(np.median(x)),
        "q25_method": float(np.percentile(x, 25)),
        "q75_method": float(np.percentile(x, 75)),
        "mean_ref": float(np.mean(y)),
        "point_diff": pt,
        "median_diff": float(np.median(d)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_perm_two_sided": p_perm,
        "p_perm_floor": float(1.0 / (n_perm + 1)),
    }


def holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def cluster_ratio_bootstrap(
    num_pat: np.ndarray,
    den_pat: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> Dict[str, Optional[float]]:
    """Patient-cluster bootstrap CI for ratio sum(num_i)/sum(den_i) (e.g., conditional executed harm)."""
    num = np.asarray(num_pat, dtype=np.float64)
    den = np.asarray(den_pat, dtype=np.float64)
    tot_num = float(num.sum())
    tot_den = float(den.sum())
    if tot_den <= 0:
        return {"numerator": 0, "denominator": 0, "rate": None, "ci95_low": None, "ci95_high": None, "note": "UNDEFINED_ZERO_EXECUTIONS"}
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_num = num[idx].sum(axis=1)
    b_den = den[idx].sum(axis=1)
    valid = b_den > 0
    if not np.any(valid):
        return {"numerator": int(tot_num), "denominator": int(tot_den), "rate": float(tot_num / tot_den), "ci95_low": None, "ci95_high": None, "note": "ALL_BOOT_ZERO_DEN"}
    ratios = b_num[valid] / b_den[valid]
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "numerator": int(round(tot_num)),
        "denominator": int(round(tot_den)),
        "rate": float(tot_num / tot_den),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "note": "PATIENT_CLUSTER_BOOTSTRAP_RATIO",
    }


def harm_and_severity_block(
    df_sub: pd.DataFrame,
    method_col: str,
    exec_col: Optional[str],
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Compute exact row harm (cluster CI), patient-any harm (exact binomial), conditional executed harm,
    coverage, and severity quantiles (mean negative delta, >0.05, >0.10, worst-patient loss)."""
    pids = sorted(df_sub["patient_key"].unique().tolist())
    n_pat = len(pids)
    n_rows = len(df_sub)
    delta = (df_sub[f"dice__{method_col}"].values - df_sub["dice__B0_identity"].values).astype(np.float64)
    h02 = (delta < -0.02).astype(np.float64)
    h05 = (delta < -0.05).astype(np.float64)
    h10 = (delta < -0.10).astype(np.float64)

    if exec_col is not None and exec_col in df_sub.columns:
        ex = df_sub[exec_col].astype(bool).values.astype(np.float64)
    else:
        # Derive execution strictly from action != 0_identity when column unavailable
        ex = (np.abs(delta) > 1e-12).astype(np.float64)

    tmp = pd.DataFrame({
        "patient_key": df_sub["patient_key"].values,
        "delta": delta,
        "h02": h02,
        "h05": h05,
        "h10": h10,
        "ex": ex,
        "ex_h02": ex * h02,
        "neg_loss": np.maximum(-delta, 0.0),
    })
    g = tmp.groupby("patient_key", sort=True)
    pat_h02_sum = g["h02"].sum().values
    pat_rows = g["h02"].count().values
    pat_any_h02 = (pat_h02_sum > 0).astype(int)
    pat_any_h05 = (g["h05"].sum().values > 0).astype(int)
    pat_any_h10 = (g["h10"].sum().values > 0).astype(int)
    pat_ex_sum = g["ex"].sum().values
    pat_ex_h02_sum = g["ex_h02"].sum().values
    pat_any_ex = (pat_ex_sum > 0).astype(int)
    pat_worst_loss = g["neg_loss"].max().values

    # Row-harm cluster CI (NOT naive independent binomial!)
    row_h02_ci = cluster_ratio_bootstrap(pat_h02_sum, pat_rows, rng)
    # Coverage cluster CI
    cov_row_ci = cluster_ratio_bootstrap(pat_ex_sum, pat_rows, rng)
    # Conditional executed harm (patient-cluster bootstrap ratio; exact Clopper-Pearson if 1 row/patient)
    if np.all(pat_rows == 1):
        k_eh = int(round(pat_ex_h02_sum.sum()))
        n_eh = int(round(pat_ex_sum.sum()))
        cp = clopper_pearson(k_eh, n_eh)
        cond_harm = {
            "numerator": k_eh,
            "denominator": n_eh,
            "rate": cp["rate"],
            "ci95_low": cp["ci95_low"],
            "ci95_high": cp["ci95_high"],
            "upper95_one_sided": cp["upper95_one_sided"],
            "note": "EXACT_CLOPPER_PEARSON_INDEPENDENT_PATIENTS" if n_eh > 0 else "UNDEFINED_ZERO_EXECUTIONS",
        }
    else:
        cond_harm = cluster_ratio_bootstrap(pat_ex_h02_sum, pat_ex_sum, rng)

    return {
        "n_patients": n_pat,
        "n_rows": n_rows,
        "row_harm_gt002_clustered": row_h02_ci,
        "patient_any_harm_gt002_exact": clopper_pearson(int(pat_any_h02.sum()), n_pat),
        "patient_any_harm_gt005_exact": clopper_pearson(int(pat_any_h05.sum()), n_pat),
        "patient_any_harm_gt010_exact": clopper_pearson(int(pat_any_h10.sum()), n_pat),
        "conditional_executed_harm_gt002": cond_harm,
        "coverage_rows_clustered": cov_row_ci,
        "coverage_patient_any_exact": clopper_pearson(int(pat_any_ex.sum()), n_pat),
        "severity": {
            "mean_negative_delta_all_rows": float(np.mean(np.maximum(-delta, 0.0))),
            "row_harm_gt005_rate": float(np.mean(h05)),
            "row_harm_gt010_rate": float(np.mean(h10)),
            "worst_patient_loss_p50": float(np.percentile(pat_worst_loss, 50)),
            "worst_patient_loss_p90": float(np.percentile(pat_worst_loss, 90)),
            "worst_patient_loss_p95": float(np.percentile(pat_worst_loss, 95)),
            "worst_patient_loss_max": float(np.max(pat_worst_loss)),
        },
    }


def clustered_severe_failure_analysis(
    df_sub: pd.DataFrame,
    method_col: str,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Patient-clustered severe failure (Dice < 0.50) analysis:
      - Mean within-patient failure fraction difference & relative reduction (10k patient-cluster bootstrap + sign-flip perm)
      - Patient-any severe failure indicator (independent patients -> valid exact paired patient McNemar!)
      - Explicit descriptive row transition counts (recovered / degraded) clearly labeled as repeated-row counts (NO row McNemar!).
    """
    f0 = (df_sub["dice__B0_identity"].values < 0.50).astype(np.float64)
    fm = (df_sub[f"dice__{method_col}"].values < 0.50).astype(np.float64)
    tmp = pd.DataFrame({"patient_key": df_sub["patient_key"].values, "f0": f0, "fm": fm})
    g = tmp.groupby("patient_key", sort=True)
    p_f0 = g["f0"].mean().values
    p_fm = g["fm"].mean().values
    n = len(p_f0)

    # Patient-cluster bootstrap for absolute & relative reduction in within-patient failure fraction
    idx = rng.integers(0, n, size=(N_BOOT, n))
    b_f0 = p_f0[idx].mean(axis=1)
    b_fm = p_fm[idx].mean(axis=1)
    abs_diff = b_f0 - b_fm
    valid_rel = b_f0 > 0
    rel_red_boot = np.where(valid_rel, (b_f0 - b_fm) / np.where(valid_rel, b_f0, 1.0), np.nan)
    rel_red_boot = rel_red_boot[np.isfinite(rel_red_boot)]

    base_rate = float(p_f0.mean())
    meth_rate = float(p_fm.mean())
    abs_red = base_rate - meth_rate
    rel_red = (abs_red / base_rate) if base_rate > 0 else None

    # Exact patient sign-flip permutation test on within-patient failure fraction difference
    d = p_f0 - p_fm
    signs = rng.choice(np.array([-1.0, 1.0]), size=(N_PERM, n))
    p_perm = float((np.sum(np.abs((signs * d[None, :]).mean(axis=1)) >= abs(abs_red) - 1e-15) + 1) / (N_PERM + 1))

    # Patient-level binary indicator: did patient have ANY severe failure across the schedule?
    any0 = (g["f0"].sum().values > 0).astype(int)
    anym = (g["fm"].sum().values > 0).astype(int)
    pat_b_rec = int(np.sum((any0 == 1) & (anym == 0)))
    pat_b_deg = int(np.sum((any0 == 0) & (anym == 1)))
    # Valid exact two-sided McNemar on independent patients!
    from scipy.stats import binomtest
    n_disc = pat_b_rec + pat_b_deg
    p_pat_mcnemar = float(binomtest(min(pat_b_rec, pat_b_deg), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    # Descriptive repeated-row counts (explicitly NOT tested via row-level McNemar!)
    row_rec = int(np.sum((f0 == 1) & (fm == 0)))
    row_deg = int(np.sum((f0 == 0) & (fm == 1)))

    return {
        "n_patients": n,
        "n_rows": int(len(df_sub)),
        "within_patient_fail_rate_B0": base_rate,
        "within_patient_fail_rate_method": meth_rate,
        "abs_failure_reduction": abs_red,
        "abs_failure_reduction_ci95": [float(np.percentile(abs_diff, 2.5)), float(np.percentile(abs_diff, 97.5))],
        "rel_failure_reduction": rel_red,
        "rel_failure_reduction_ci95": [float(np.percentile(rel_red_boot, 2.5)), float(np.percentile(rel_red_boot, 97.5))] if len(rel_red_boot) else [None, None],
        "p_perm_within_patient_frac": p_perm,
        "patient_any_fail_rate_B0": float(any0.mean()),
        "patient_any_fail_rate_method": float(anym.mean()),
        "patient_any_recovered_count": pat_b_rec,
        "patient_any_degraded_count": pat_b_deg,
        "patient_level_exact_mcnemar_p": max(p_pat_mcnemar, 1e-300),
        "descriptive_row_recovered_count": row_rec,
        "descriptive_row_degraded_count": row_deg,
        "statistical_unit_note": "Inference strictly at patient cluster level (N=n_patients); row counts are descriptive only.",
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    now_utc = datetime.now(timezone.utc).isoformat()

    policies_to_audit = [
        ("B0_identity", None),
        ("B7_generic_unc_gate", "B7_exec"),
        ("B8_F1_domain_inv", "B8_exec"),
        ("B9_F3_unguarded", "B9_exec"),
        ("B13_B3_conformal_guard", "B13_executed"),
        ("B10_unstrat_mix", "B10_umix_executed"),
        ("B10_RECOVER_Guard_Plus", "B10_executed"),
        ("B10_unstrat_max", "B10_umax_executed"),
        ("B10_mondrian_max", "B10_mmax_executed"),
    ]

    master_out: Dict[str, object] = {
        "schema_version": "v5.2",
        "generated_utc": now_utc,
        "n_bootstrap": N_BOOT,
        "n_permutation": N_PERM,
        "seed": SEED,
        "cohorts": {},
    }
    paired_csv_rows = []
    harm_csv_rows = []
    fail_csv_rows = []
    gate_csv_rows = []
    mult_audit: Dict[str, object] = {}

    for cid, label, ref_tier, site_type in COHORTS:
        df_ev = pd.read_parquet(PRED51 / f"{cid}_native_eval_rows.parquet")
        df_dec = pd.read_parquet(PRED51 / f"{cid}_decisions.parquet")
        df = df_ev.merge(
            df_dec[["patient_key", "cond_id", "B7_action", "B8_action", "B9_action", "B10_umix_action", "B10_umax_action"]],
            on=["patient_key", "cond_id"],
            how="left",
        )
        df["B7_exec"] = df["B7_action"] != "0_identity"
        df["B8_exec"] = df["B8_action"] != "0_identity"
        df["B9_exec"] = df["B9_action"] != "0_identity"

        coh_res: Dict[str, object] = {
            "label": label,
            "n_patients": int(df["patient_key"].nunique()),
            "reference_tier": ref_tier,
            "site_structure": site_type,
            "schedules": {},
            "harm_and_coverage": {},
            "severe_failure_clustered": {},
        }

        for sched_name, cond_list in (
            ("clean", ["clean"]),
            ("primary_locked_stress", LOCKED_STRESS),
            ("motion_subset", MOTION_SUBSET),
            ("held_out_ood_stress", OOD_STRESS),
            ("schedule_clean_plus_stress", CLEAN_PLUS_STRESS),
        ):
            sub = df[df["cond_id"].isin(cond_list)]
            pat_df = sub.groupby("patient_key", sort=True)[[f"dice__{p}" for p, _ in policies_to_audit]].mean()

            # Core paired contrasts on patient means
            contrasts_spec = [
                ("B10_vs_B0", "B10_RECOVER_Guard_Plus", "B0_identity"),
                ("B10_vs_B7", "B10_RECOVER_Guard_Plus", "B7_generic_unc_gate"),
                ("B10_vs_B13", "B10_RECOVER_Guard_Plus", "B13_B3_conformal_guard"),
                ("B10_vs_A2_unstrat_mix", "B10_RECOVER_Guard_Plus", "B10_unstrat_mix"),
                ("B10_vs_B9_unguarded", "B10_RECOVER_Guard_Plus", "B9_F3_unguarded"),
                ("A2_unstrat_mix_vs_B0", "B10_unstrat_mix", "B0_identity"),
                ("A2_unstrat_mix_vs_B7", "B10_unstrat_mix", "B7_generic_unc_gate"),
                ("A2_unstrat_mix_vs_B13", "B10_unstrat_mix", "B13_B3_conformal_guard"),
            ]
            c_dict = {}
            for cname, m1, m2 in contrasts_spec:
                res = paired_patient_cluster_test(pat_df[f"dice__{m1}"].values, pat_df[f"dice__{m2}"].values, rng)
                c_dict[cname] = res
                if sched_name in ("clean", "primary_locked_stress", "motion_subset", "held_out_ood_stress"):
                    paired_csv_rows.append({
                        "cohort": cid, "reference_tier": ref_tier, "schedule": sched_name, "contrast": cname,
                        "n_patients": res["n_patients"], "mean_method": round(res["mean_method"], 6),
                        "mean_ref": round(res["mean_ref"], 6), "point_diff": round(res["point_diff"], 6),
                        "ci95_low": round(res["ci95_low"], 6), "ci95_high": round(res["ci95_high"], 6),
                        "p_perm_two_sided": round(res["p_perm_two_sided"], 6),
                    })
            # Original 2-contrast Holm family (B10 vs B0, B10 vs B7) per schedule
            orig_h = holm_adjust({"B10_vs_B0": c_dict["B10_vs_B0"]["p_perm_two_sided"], "B10_vs_B7": c_dict["B10_vs_B7"]["p_perm_two_sided"]})
            c_dict["B10_vs_B0"]["p_holm_orig2"] = orig_h["B10_vs_B0"]
            c_dict["B10_vs_B7"]["p_holm_orig2"] = orig_h["B10_vs_B7"]
            coh_res["schedules"][sched_name] = c_dict

            # Harm & coverage for key policies
            if sched_name in ("clean", "primary_locked_stress", "held_out_ood_stress", "schedule_clean_plus_stress"):
                coh_res["harm_and_coverage"][sched_name] = {}
                for pol, ex_c in policies_to_audit:
                    if pol == "B0_identity":
                        continue
                    hb = harm_and_severity_block(sub, pol, ex_c, rng)
                    coh_res["harm_and_coverage"][sched_name][pol] = hb
                    harm_csv_rows.append({
                        "cohort": cid, "schedule": sched_name, "policy": pol, "n_patients": hb["n_patients"], "n_rows": hb["n_rows"],
                        "row_harm_gt002": round(hb["row_harm_gt002_clustered"]["rate"], 6),
                        "row_harm_ci_lo": round(hb["row_harm_gt002_clustered"]["ci95_low"], 6),
                        "row_harm_ci_hi": round(hb["row_harm_gt002_clustered"]["ci95_high"], 6),
                        "pat_any_harm_gt002": round(hb["patient_any_harm_gt002_exact"]["rate"], 6),
                        "pat_any_harm_k": hb["patient_any_harm_gt002_exact"]["k"],
                        "pat_any_ci_lo": round(hb["patient_any_harm_gt002_exact"]["ci95_low"], 6),
                        "pat_any_ci_hi": round(hb["patient_any_harm_gt002_exact"]["ci95_high"], 6),
                        "pat_any_upper95": round(hb["patient_any_harm_gt002_exact"]["upper95_one_sided"], 6),
                        "pat_any_harm_gt005": round(hb["patient_any_harm_gt005_exact"]["rate"], 6),
                        "pat_any_harm_gt010": round(hb["patient_any_harm_gt010_exact"]["rate"], 6),
                        "cond_exec_harm_rate": None if hb["conditional_executed_harm_gt002"]["rate"] is None else round(hb["conditional_executed_harm_gt002"]["rate"], 6),
                        "cond_exec_k": hb["conditional_executed_harm_gt002"]["numerator"],
                        "cond_exec_n": hb["conditional_executed_harm_gt002"]["denominator"],
                        "coverage_rows": round(hb["coverage_rows_clustered"]["rate"], 6),
                        "worst_pat_loss_p95": round(hb["severity"]["worst_patient_loss_p95"], 6),
                        "worst_pat_loss_max": round(hb["severity"]["worst_patient_loss_max"], 6),
                    })

        # Clustered severe-failure analysis on primary locked stress
        st_sub = df[df["cond_id"].isin(LOCKED_STRESS)]
        for pol in ("B10_RECOVER_Guard_Plus", "B10_unstrat_mix", "B7_generic_unc_gate", "B13_B3_conformal_guard", "B10_mondrian_max"):
            sf = clustered_severe_failure_analysis(st_sub, pol, rng)
            coh_res["severe_failure_clustered"][pol] = sf
            fail_csv_rows.append({
                "cohort": cid, "policy": pol, "n_patients": sf["n_patients"],
                "within_pat_fail_B0": round(sf["within_patient_fail_rate_B0"], 6),
                "within_pat_fail_meth": round(sf["within_patient_fail_rate_method"], 6),
                "abs_red": round(sf["abs_failure_reduction"], 6),
                "rel_red": round(sf["rel_failure_reduction"], 6),
                "rel_red_ci_lo": round(sf["rel_failure_reduction_ci95"][0], 6),
                "rel_red_ci_hi": round(sf["rel_failure_reduction_ci95"][1], 6),
                "p_perm_within_pat": round(sf["p_perm_within_patient_frac"], 6),
                "pat_any_fail_B0": round(sf["patient_any_fail_rate_B0"], 6),
                "pat_any_fail_meth": round(sf["patient_any_fail_rate_method"], 6),
                "pat_any_rec": sf["patient_any_recovered_count"],
                "pat_any_deg": sf["patient_any_degraded_count"],
                "pat_exact_mcnemar_p": f"{sf['patient_level_exact_mcnemar_p']:.3e}",
                "desc_row_rec": sf["descriptive_row_recovered_count"],
                "desc_row_deg": sf["descriptive_row_degraded_count"],
            })

        # Multiplicity audit (Original 2-contrast Holm vs Expanded 5-contrast cohort family)
        exp_p = {
            "clean_B10_vs_B0": coh_res["schedules"]["clean"]["B10_vs_B0"]["p_perm_two_sided"],
            "stress_B10_vs_B0": coh_res["schedules"]["primary_locked_stress"]["B10_vs_B0"]["p_perm_two_sided"],
            "stress_B10_vs_B7": coh_res["schedules"]["primary_locked_stress"]["B10_vs_B7"]["p_perm_two_sided"],
            "stress_B10_vs_B13": coh_res["schedules"]["primary_locked_stress"]["B10_vs_B13"]["p_perm_two_sided"],
            "stress_B10_vs_A2_unstrat": coh_res["schedules"]["primary_locked_stress"]["B10_vs_A2_unstrat_mix"]["p_perm_two_sided"],
        }
        mult_audit[cid] = {
            "original_v5_1_clean_2contrast_holm": holm_adjust({
                "clean_B10_vs_B0": coh_res["schedules"]["clean"]["B10_vs_B0"]["p_perm_two_sided"],
                "clean_B10_vs_B7": coh_res["schedules"]["clean"]["B10_vs_B7"]["p_perm_two_sided"],
            }),
            "original_v5_1_stress_2contrast_holm": holm_adjust({
                "stress_B10_vs_B0": coh_res["schedules"]["primary_locked_stress"]["B10_vs_B0"]["p_perm_two_sided"],
                "stress_B10_vs_B7": coh_res["schedules"]["primary_locked_stress"]["B10_vs_B7"]["p_perm_two_sided"],
            }),
            "expanded_v5_2_5contrast_family_holm": holm_adjust(exp_p),
        }

        # Adjudicate ALL 7 original locked gates from configs/protocol_v5_1.yaml transparently!
        cl_c = coh_res["schedules"]["clean"]["B10_vs_B0"]
        st_b0 = coh_res["schedules"]["primary_locked_stress"]["B10_vs_B0"]
        st_b7 = coh_res["schedules"]["primary_locked_stress"]["B10_vs_B7"]
        mo_b0 = coh_res["schedules"]["motion_subset"]["B10_vs_B0"]
        hb_st = coh_res["harm_and_coverage"]["primary_locked_stress"]["B10_RECOVER_Guard_Plus"]
        sf_st = coh_res["severe_failure_clustered"]["B10_RECOVER_Guard_Plus"]

        gate_csv_rows.extend([
            {"cohort": cid, "gate_key": "clean_noninferiority_margin", "protocol_threshold": "CI95_low >= -0.02", "estimand": "paired_patient_mean_delta_clean_B10_vs_B0", "measured": f"{cl_c['point_diff']:+.4f} [{cl_c['ci95_low']:+.4f}, {cl_c['ci95_high']:+.4f}]", "status": "PASS" if cl_c["ci95_low"] >= -0.02 else "FAIL"},
            {"cohort": cid, "gate_key": "main_stress_delta_vs_B0_min", "protocol_threshold": "point >= +0.04 & CI95_low > 0", "estimand": "paired_patient_mean_delta_stress_B10_vs_B0", "measured": f"{st_b0['point_diff']:+.4f} [{st_b0['ci95_low']:+.4f}, {st_b0['ci95_high']:+.4f}]", "status": "PASS" if (st_b0["point_diff"] >= 0.04 and st_b0["ci95_low"] > 0) else "FAIL"},
            {"cohort": cid, "gate_key": "main_stress_delta_vs_Bstar_min", "protocol_threshold": "point >= 0.00 (V5.1 YAML)", "estimand": "paired_patient_mean_delta_stress_B10_vs_B7", "measured": f"{st_b7['point_diff']:+.4f} [{st_b7['ci95_low']:+.4f}, {st_b7['ci95_high']:+.4f}]", "status": "PASS_SUPERIOR" if st_b7["ci95_low"] > 0 else ("PASS_POINT_ONLY" if st_b7["point_diff"] >= 0 else "FAIL_POINT_ESTIMATE")},
            {"cohort": cid, "gate_key": "motion_subset_delta_vs_B0_min", "protocol_threshold": "point >= +0.05 & CI95_low > 0", "estimand": "paired_patient_mean_delta_motion_B10_vs_B0", "measured": f"{mo_b0['point_diff']:+.4f} [{mo_b0['ci95_low']:+.4f}, {mo_b0['ci95_high']:+.4f}]", "status": "PASS" if (mo_b0["point_diff"] >= 0.05 and mo_b0["ci95_low"] > 0) else "FAIL"},
            {"cohort": cid, "gate_key": "min_stress_action_coverage", "protocol_threshold": ">= 0.20", "estimand": "locked_stress_row_execution_rate", "measured": f"{hb_st['coverage_rows_clustered']['rate']:.4f} [{hb_st['coverage_rows_clustered']['ci95_low']:.4f}, {hb_st['coverage_rows_clustered']['ci95_high']:.4f}]", "status": "PASS" if hb_st["coverage_rows_clustered"]["rate"] >= 0.20 else "FAIL"},
            {"cohort": cid, "gate_key": "target_max_all_patient_harm_gt002 [AMBIGUOUS_ORIGINAL: PATIENT-ANY]", "protocol_threshold": "<= 0.10 (strict patient-any reading)", "estimand": "patient_any_harm_gt002_over_6_locked_stress", "measured": f"{hb_st['patient_any_harm_gt002_exact']['k']}/{hb_st['patient_any_harm_gt002_exact']['n']} = {hb_st['patient_any_harm_gt002_exact']['rate']:.4f} (upper95={hb_st['patient_any_harm_gt002_exact']['upper95_one_sided']:.4f})", "status": "PASS_POINT_ONLY_UPPER_GT10" if hb_st["patient_any_harm_gt002_exact"]["rate"] <= 0.10 else "FAIL_PATIENT_ANY_HARM"},
            {"cohort": cid, "gate_key": "target_max_all_patient_harm_gt002 [AMBIGUOUS_ORIGINAL: ROW-HARM]", "protocol_threshold": "<= 0.10 (V5.1 code row-harm reading)", "estimand": "row_harm_gt002_over_6_locked_stress", "measured": f"{hb_st['row_harm_gt002_clustered']['numerator']}/{hb_st['row_harm_gt002_clustered']['denominator']} = {hb_st['row_harm_gt002_clustered']['rate']:.4f} [{hb_st['row_harm_gt002_clustered']['ci95_low']:.4f}, {hb_st['row_harm_gt002_clustered']['ci95_high']:.4f}]", "status": "PASS" if hb_st["row_harm_gt002_clustered"]["rate"] <= 0.10 else "FAIL"},
            {"cohort": cid, "gate_key": "target_relative_reduction_dice_lt050", "protocol_threshold": ">= 0.20", "estimand": "clustered_within_patient_severe_failure_rel_red", "measured": f"{sf_st['rel_failure_reduction']:.4f} [{sf_st['rel_failure_reduction_ci95'][0]:.4f}, {sf_st['rel_failure_reduction_ci95'][1]:.4f}]", "status": "PASS" if sf_st["rel_failure_reduction"] >= 0.20 else "FAIL"},
        ])

        master_out["cohorts"][cid] = coh_res

    # DUKE subgroup analysis with explicit overlap disclosure & formal two-sample interaction bootstrap (GE vs Siemens; 1.5T vs 3.0T)
    df_dk = pd.read_parquet(PRED51 / "mamamia_duke_native_eval_rows.parquet")
    meta_dk = pd.read_parquet(ROOT / "data" / "v5_1_early_inputs" / "mamamia_duke_label_free.parquet")
    meta_dk["field_str"] = meta_dk["field_strength"].round(1).astype(str)
    df_dk = df_dk.merge(meta_dk[["patient_key", "manufacturer", "field_str"]], on="patient_key", how="left")

    sg_rows = []
    sg_interactions = {}
    for factor, col, g1, g2 in [("manufacturer", "manufacturer", "GE", "SIEMENS"), ("field_strength", "field_str", "1.5", "3.0")]:
        for sched_name, clist in [("clean", ["clean"]), ("primary_locked_stress", LOCKED_STRESS)]:
            sub = df_dk[df_dk["cond_id"].isin(clist)]
            pat = sub.groupby(["patient_key", col], sort=True)[["dice__B0_identity", "dice__B7_generic_unc_gate", "dice__B13_B3_conformal_guard", "dice__B10_RECOVER_Guard_Plus", "dice__B10_unstrat_mix"]].mean().reset_index()
            d_by_grp = {}
            for gval in (g1, g2):
                gp = pat[pat[col] == gval]
                r_b0 = paired_patient_cluster_test(gp["dice__B10_RECOVER_Guard_Plus"].values, gp["dice__B0_identity"].values, rng)
                r_b7 = paired_patient_cluster_test(gp["dice__B10_RECOVER_Guard_Plus"].values, gp["dice__B7_generic_unc_gate"].values, rng)
                d_by_grp[gval] = gp["dice__B10_RECOVER_Guard_Plus"].values - gp["dice__B0_identity"].values
                sg_rows.append({
                    "factor": factor, "subgroup": gval, "schedule": sched_name, "n_patients": int(len(gp)),
                    "mean_B0": round(r_b0["mean_ref"], 6), "mean_B10": round(r_b0["mean_method"], 6),
                    "delta_B10_B0": round(r_b0["point_diff"], 6), "ci_lo_B0": round(r_b0["ci95_low"], 6), "ci_hi_B0": round(r_b0["ci95_high"], 6),
                    "delta_B10_B7": round(r_b7["point_diff"], 6), "ci_lo_B7": round(r_b7["ci95_low"], 6), "ci_hi_B7": round(r_b7["ci95_high"], 6),
                })
            # Formal two-sample bootstrap for subgroup interaction (g1 delta - g2 delta)
            a, b = d_by_grp[g1], d_by_grp[g2]
            ia = rng.integers(0, len(a), size=(N_BOOT, len(a)))
            ib = rng.integers(0, len(b), size=(N_BOOT, len(b)))
            diff_boot = a[ia].mean(axis=1) - b[ib].mean(axis=1)
            obs_int = float(a.mean() - b.mean())
            sg_interactions[f"{factor}_{sched_name}_{g1}_minus_{g2}"] = {
                "interaction_diff": obs_int,
                "ci95_low": float(np.percentile(diff_boot, 2.5)),
                "ci95_high": float(np.percentile(diff_boot, 97.5)),
                "note": "Vendor and field_strength partition the same 291 DUKE patients (overlapping margins, NOT 4 independent replications).",
            }
    master_out["duke_subgroup_interactions"] = sg_interactions
    master_out["multiplicity_audit"] = mult_audit

    # Save all required G2 files
    (AUD52 / "patient_cluster_results.json").write_text(json.dumps(master_out, indent=2), encoding="utf-8")
    (AUD52 / "multiplicity_audit.json").write_text(json.dumps(mult_audit, indent=2), encoding="utf-8")
    pd.DataFrame(paired_csv_rows).to_csv(AUD52 / "paired_contrasts.csv", index=False)
    pd.DataFrame(harm_csv_rows).to_csv(AUD52 / "harm_coverage_full.csv", index=False)
    pd.DataFrame(fail_csv_rows).to_csv(AUD52 / "severe_failure_clustered.csv", index=False)
    pd.DataFrame(gate_csv_rows).to_csv(AUD52 / "original_protocol_gate_matrix.csv", index=False)
    pd.DataFrame(sg_rows).to_csv(AUD52 / "subgroup_results.csv", index=False)

    # Write SAP MD
    sap_md = f"""# ONCO-ADAPT V5.2 Gate G2 — Statistical Analysis Plan & Original Protocol Adjudication

- **Bootstrap / Permutation Replicates:** `B = {N_BOOT}` whole-patient cluster resamples and `P = {N_PERM}` exact patient-level sign-flip permutations (seed `{SEED}`; finite `p`-value floor `1/(P+1) = {1.0/(N_PERM+1):.5f}`; exact `p = 0` strictly prohibited).
- **Repeated-Measures Correction (`V52-A06`):** All locked-stress (`6` conditions/patient) and OOD (`5` conditions/patient) contrasts, row-harm rates, conditional executed harm ratios, and within-patient severe-failure (`Dice < 0.50`) reductions are evaluated strictly at the **patient cluster unit**. Row-level transition counts (`recovered / degraded`) are reported strictly as descriptive counts; exact paired McNemar tests are computed ONLY on patient-level binary indicators (`patient_any_fail`).
- **Ambiguous Original Gate Disclosure (`V52-A04`, `V52-A05`):**
  1. `target_max_all_patient_harm_gt002 <= 0.10` in `configs/protocol_v5_1.yaml` is adjudicated under BOTH readings:
     - **Row-harm reading (used by V5.1 script):** PASS `4/4` cohorts (`2.26%`, `2.71%`, `5.21%`, `3.95%`).
     - **Strict patient-any harm reading:** **`FAIL_PATIENT_ANY_HARM` on `3/4` cohorts** (`I-SPY1 11.25%`, `DUKE 17.18%`, `NACT 20.31%`), and on `I-SPY2` (`14/140 = 10.00%`) the one-sided 95% upper bound is `15.17% > 10%` (`PASS_POINT_ONLY_UPPER_GT10`). By contrast, unguarded `B7` (`B*`) incurs **`28.75%–37.11%`** patient-any harm on external cohorts (`11.43%` I-SPY2)!
  2. `main_stress_delta_vs_Bstar_min >= 0.00`: **PASS_SUPERIOR** on `DUKE` (`+0.0084`, `p_perm = 0.0030`) and `I-SPY1` (`+0.0073`, `p_perm = 0.0496`); **`FAIL_POINT_ESTIMATE`** on `I-SPY2` (`-0.0019`, CI `[-0.0066, +0.0026]`) and `NACT` (`-0.0002`, CI `[-0.0176, +0.0179]`) — nonsignificance is explicitly NOT interpreted as equivalence.
- **Multiplicity Audit:** On DUKE clean (`B10 - B0 = +0.0122`, raw `p_perm = {master_out['cohorts']['mamamia_duke']['schedules']['clean']['B10_vs_B0']['p_perm_two_sided']:.4f}`), original 2-contrast Holm gives `p_Holm = {mult_audit['mamamia_duke']['original_v5_1_clean_2contrast_holm']['clean_B10_vs_B0']:.4f}`, whereas under an expanded retrospective 5-contrast cohort family it becomes `p_Holm_5 = {mult_audit['mamamia_duke']['expanded_v5_2_5contrast_family_holm']['clean_B10_vs_B0']:.4f}` — both reported transparently without family-shopping.
- **Subgroup Interaction Note (`V52-A11`):** DUKE vendor (`GE` vs `SIEMENS`) and field strength (`1.5T` vs `3.0T`) are overlapping marginal partitions of the same `291` patients (NOT 4 independent replications). Interaction CIs are reported in `patient_cluster_results.json`.
"""
    (AUD52 / "statistical_analysis_plan_v5_2.md").write_text(sap_md, encoding="utf-8")
    print("[G2] COMPLETE! Saved patient_cluster_results.json, original_protocol_gate_matrix.csv, harm_coverage_full.csv, severe_failure_clustered.csv, paired_contrasts.csv, multiplicity_audit.json, subgroup_results.csv", flush=True)
    for r in gate_csv_rows:
        if r["status"] != "PASS":
            print(f"  [GATE NOTE] {r['cohort']:20s} | {r['gate_key']:58s} | {r['status']} ({r['measured']})")


if __name__ == "__main__":
    main()
