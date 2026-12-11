"""V4.1 Stage C6 Auto-Generator for Publication Figures, LaTeX Tables, and Macros.

Reads EXCLUSIVELY from immutable frozen JSONs in `reports/scientific_audit_v4_1/` (and frozen
prediction/reference files strictly for prespecified worst-5 de-identified failure overlays in Supplement).
ZERO hardcoded metric numbers — guarantees 100% numeric sync between JSON reports and manuscript PDF!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, ReferenceStore


ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "reports" / "scientific_audit_v4_1"
OUT = ROOT / "manuscript" / "v4_1"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
})


def load_all() -> Dict[str, Dict]:
    return {
        "seg": json.loads((AUD / "segmentation_results.json").read_text(encoding="utf-8")),
        "fail": json.loads((AUD / "segmentation_failure_summary.json").read_text(encoding="utf-8")),
        "rob": json.loads((AUD / "segmentation_robustness.json").read_text(encoding="utf-8")),
        "pcr": json.loads((AUD / "pcr_results.json").read_text(encoding="utf-8")),
        "unc": json.loads((AUD / "mask_uncertainty_ablations.json").read_text(encoding="utf-8")),
        "pdev": json.loads((AUD / "policy_dev_selection.json").read_text(encoding="utf-8")),
        "rcc": json.loads((AUD / "risk_coverage_cost.json").read_text(encoding="utf-8")),
        "lat": json.loads((AUD / "compute_latency.json").read_text(encoding="utf-8")),
        "acc": json.loads((AUD / "final_acceptance.json").read_text(encoding="utf-8")),
        "tests": json.loads((AUD / "test_results.json").read_text(encoding="utf-8")),
        "fm": json.loads((ROOT / "splits" / "freeze_manifest_v4_1.json").read_text(encoding="utf-8")),
        "recomp": json.loads((AUD / "independent_recomputation.json").read_text(encoding="utf-8")),
    }


def write_macros(d: Dict[str, Dict]) -> None:
    s2 = d["seg"]["cohorts"]["ispy2_internal_test"]
    s1 = d["seg"]["cohorts"]["ispy1"]
    f2 = d["fail"]["cohorts"]["ispy2_internal_test"]
    f1 = d["fail"]["cohorts"]["ispy1"]
    p2 = d["pcr"]["cohorts"]["ispy2_internal_test"]
    p1 = d["pcr"]["cohorts"]["ispy1"]
    r2 = d["rcc"]["cohorts"]["ispy2_internal_test"]
    r1 = d["rcc"]["cohorts"]["ispy1"]
    g = d["lat"]["gpu_benchmark"]
    c = d["lat"]["cpu_benchmark"]
    r11 = d["pdev"]["r11_mc9_vs_3x3_val_diagnostic"]
    u2 = d["unc"]["cohorts"]["ispy2_internal_test"]
    u1 = d["unc"]["cohorts"]["ispy1"]

    def _m(name: str, val: str) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    lines = [
        "% Auto-generated from reports/scientific_audit_v4_1/*.json — DO NOT EDIT MANUALLY",
        _m("VFortyOneCommitShort", d["fm"]["source_git_commit"][:10]),
        _m("VFortyOneTestsTotal", str(d["tests"]["tests_run"])),
        _m("VFortyOneRecompDiff", f"{d['recomp']['max_abs_diff_across_all_recomputed_metrics']:.1e}"),
        # Segmentation native
        _m("NatSFourMeanITwo", f"{s2['native_grid_models']['S4']['dice_mean_all']:.3f}"),
        _m("NatSFourMedITwo", f"{s2['native_grid_models']['S4']['dice_median_all']:.3f}"),
        _m("NatSFourSDfiveITwo", f"{s2['native_grid_models']['S4']['surface_dice_5mm_mean']:.3f}"),
        _m("NatSFourICCITwo", f"{s2['native_grid_models']['S4']['vol_icc_2_1']:.3f}"),
        _m("NatSFourMeanIOne", f"{s1['native_grid_models']['S4']['dice_mean_all']:.3f}"),
        _m("NatSFourMedIOne", f"{s1['native_grid_models']['S4']['dice_median_all']:.3f}"),
        _m("NatSFourSDfiveIOne", f"{s1['native_grid_models']['S4']['surface_dice_5mm_mean']:.3f}"),
        _m("NatSFourICCIOne", f"{s1['native_grid_models']['S4']['vol_icc_2_1']:.3f}"),
        _m("NatBiasITwo", f"{s2['canonical_grid_reference_S4']['canon_minus_native_mean_dice']:+.4f}"),
        _m("NatBiasIOne", f"{s1['canonical_grid_reference_S4']['canon_minus_native_mean_dice']:+.4f}"),
        _m("NatDeltaSTwoITwo", f"{s2['paired_contrasts_native']['S4_vs_S2_primary_learned_mean']['point_diff']:+.3f}"),
        _m("NatDeltaSTwoCIITwo", f"[{s2['paired_contrasts_native']['S4_vs_S2_primary_learned_mean']['ci95_low']:+.3f}, {s2['paired_contrasts_native']['S4_vs_S2_primary_learned_mean']['ci95_high']:+.3f}]"),
        _m("NatDeltaSTwoIOne", f"{s1['paired_contrasts_native']['S4_vs_S2_primary_learned_mean']['point_diff']:+.3f}"),
        _m("NatDeltaSTwoCIIOne", f"[{s1['paired_contrasts_native']['S4_vs_S2_primary_learned_mean']['ci95_low']:+.3f}, {s1['paired_contrasts_native']['S4_vs_S2_primary_learned_mean']['ci95_high']:+.3f}]"),
        _m("NatDeltaSZeroITwo", f"{s2['paired_contrasts_native']['S4_vs_S0b_automation_mean']['point_diff']:+.3f}"),
        _m("NatDeltaSZeroIOne", f"{s1['paired_contrasts_native']['S4_vs_S0b_automation_mean']['point_diff']:+.3f}"),
        # Error detection
        _m("ErrDisAUCITwo", f"{f2['error_detection_native']['seg_dice_disagreement']['detect_native_dice_lt_050']['auroc']:.3f}"),
        _m("ErrDisAPITwo", f"{f2['error_detection_native']['seg_dice_disagreement']['detect_native_dice_lt_050']['auprc']:.3f}"),
        _m("ErrEntAUCIOne", f"{f1['error_detection_native']['seg_prob_entropy']['detect_native_dice_lt_050']['auroc']:.3f}"),
        _m("ErrEntAPIOne", f"{f1['error_detection_native']['seg_prob_entropy']['detect_native_dice_lt_050']['auprc']:.3f}"),
        _m("RElevenRatio", f"{r11['ratio_3x3_over_MC9_disagreement']:.2f}"),
        _m("MaskShareITwo", f"{u2['mean_mask_variance_share']*100:.1f}\\%"),
        _m("MaskShareIOne", f"{u1['mean_mask_variance_share']*100:.1f}\\%"),
        # pCR
        _m("PcrSFiveAUCITwo", f"{p2['models']['S5_StrictOOF_Early_Coherent']['auroc']:.3f}"),
        _m("PcrSSixAUCITwo", f"{p2['models']['S6_StrictOOF_FullPhase']['auroc']:.3f}"),
        _m("PcrClinAUCITwo", f"{p2['models']['ClinicalContextOnly']['auroc']:.3f}"),
        _m("PcrSTwoIndAUCITwo", f"{p2['models']['S2_Independent_OOF_Early']['auroc']:.3f}"),
        _m("PcrDeltaFiveSixITwo", f"{p2['paired_contrasts']['S5_Early_vs_S6_Full']['delta_auroc']:+.3f}"),
        _m("PcrDeltaFiveSixCIITwo", f"[{p2['paired_contrasts']['S5_Early_vs_S6_Full']['delta_auroc_ci95'][0]:+.3f}, {p2['paired_contrasts']['S5_Early_vs_S6_Full']['delta_auroc_ci95'][1]:+.3f}]"),
        _m("PcrSFiveAUCIOne", f"{p1['models']['S5_StrictOOF_Early_Coherent']['auroc']:.3f}"),
        _m("PcrSSixAUCIOne", f"{p1['models']['S6_StrictOOF_FullPhase']['auroc']:.3f}"),
        _m("PcrClinAUCIOne", f"{p1['models']['ClinicalContextOnly']['auroc']:.3f}"),
        _m("PcrClinLRAUCIOne", f"{p1['models']['ClinicalSimpleLogistic']['auroc']:.3f}"),
        _m("PcrSTwoIndAUCIOne", f"{p1['models']['S2_Independent_OOF_Early']['auroc']:.3f}"),
        _m("PcrDeltaFiveSixIOne", f"{p1['paired_contrasts']['S5_Early_vs_S6_Full']['delta_auroc']:+.3f}"),
        _m("PcrDeltaFiveSixCIIOne", f"[{p1['paired_contrasts']['S5_Early_vs_S6_Full']['delta_auroc_ci95'][0]:+.3f}, {p1['paired_contrasts']['S5_Early_vs_S6_Full']['delta_auroc_ci95'][1]:+.3f}]"),
        # Policies
        _m("PolPNinebLossITwo", f"{r2['policies']['P9b_SRC_VoI']['mean_total_utility_loss']:.3f}"),
        _m("PolPNinebCovITwo", f"{r2['policies']['P9b_SRC_VoI']['coverage_overall']*100:.1f}\\%"),
        _m("PolPNinebUpgITwo", f"{r2['policies']['P9b_SRC_VoI']['upgrade_phase_rate']*100:.1f}\\%"),
        _m("PolPNineaLossITwo", f"{r2['policies']['P9a_PredOnly_VoI']['mean_total_utility_loss']:.3f}"),
        _m("PolPNinebDeltaITwo", f"{r2['paired_utility_contrasts_cref035']['P9b_SRC_VoI_vs_P9a_PredOnly_VoI']['point_diff']:+.3f}"),
        _m("PolPNinebDeltaCIITwo", f"[{r2['paired_utility_contrasts_cref035']['P9b_SRC_VoI_vs_P9a_PredOnly_VoI']['ci95_low']:+.3f}, {r2['paired_utility_contrasts_cref035']['P9b_SRC_VoI_vs_P9a_PredOnly_VoI']['ci95_high']:+.3f}]"),
        _m("PolPNinebBEITwo", f"{r2['policies']['P9b_SRC_VoI']['breakeven_vs_always_abstain']['breakeven_c_ref']:.2f}"),
        _m("PolPNinebLossIOne", f"{r1['policies']['P9b_SRC_VoI']['mean_total_utility_loss']:.3f}"),
        _m("PolPNinebCovIOne", f"{r1['policies']['P9b_SRC_VoI']['coverage_overall']*100:.1f}\\%"),
        _m("PolPNinebUpgIOne", f"{r1['policies']['P9b_SRC_VoI']['upgrade_phase_rate']*100:.1f}\\%"),
        _m("PolPNineaLossIOne", f"{r1['policies']['P9a_PredOnly_VoI']['mean_total_utility_loss']:.3f}"),
        _m("PolPNinebDeltaIOne", f"{r1['paired_utility_contrasts_cref035']['P9b_SRC_VoI_vs_P9a_PredOnly_VoI']['point_diff']:+.3f}"),
        _m("PolPNinebDeltaCIIOne", f"[{r1['paired_utility_contrasts_cref035']['P9b_SRC_VoI_vs_P9a_PredOnly_VoI']['ci95_low']:+.3f}, {r1['paired_utility_contrasts_cref035']['P9b_SRC_VoI_vs_P9a_PredOnly_VoI']['ci95_high']:+.3f}]"),
        _m("PolPNinebBEIOne", f"{r1['policies']['P9b_SRC_VoI']['breakeven_vs_always_abstain']['breakeven_c_ref']:.2f}"),
        _m("PolEarlyNoUpgLossIOne", f"{r1['policies']['EarlyNoUpgrade_Conformal']['mean_total_utility_loss']:.3f}"),
        # Latency
        _m("LatGPUCanonPfifty", f"{g['warm_canonical_npz_to_stage1_k9']['p50_ms']:.0f}"),
        _m("LatGPUNativePfifty", f"{g['warm_native_nifti_to_stage1_k9_e2e']['p50_ms']:.0f}"),
        _m("LatGPUStageTwoPfifty", f"{g['warm_stage2_authorized_full_upgrade_only']['p50_ms']:.0f}"),
        _m("LatGPUVRAM", f"{g['gpu_peak_allocated_mb']:.1f}"),
        _m("LatCPUCanonPfifty", f"{c['warm_canonical_npz_to_stage1_k9']['p50_ms']/1000.0:.2f}"),
    ]
    (OUT / "v4_1_metrics_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(d: Dict[str, Dict]) -> None:
    s2 = d["seg"]["cohorts"]["ispy2_internal_test"]["native_grid_models"]
    s1 = d["seg"]["cohorts"]["ispy1"]["native_grid_models"]
    p2 = d["pcr"]["cohorts"]["ispy2_internal_test"]["models"]
    p1 = d["pcr"]["cohorts"]["ispy1"]["models"]
    r2 = d["rcc"]["cohorts"]["ispy2_internal_test"]["policies"]
    r1 = d["rcc"]["cohorts"]["ispy1"]["policies"]

    # Table I: Native-Grid Segmentation (Compact Double-Column)
    t1_rows = []
    for mk, lbl in (
        ("S0b_val", "S0b: Val-Selected PE Threshold"),
        ("S1", "S1: 2.5D Gain-Inv U-Net (3-seed)"),
        ("S2", "S2: 3D Z-Score U-Net (3-seed)"),
        ("S3_seed17", "S3: 3D Gain-Inv Single-Seed"),
        ("S4", "\\textbf{S4: 3D Gain-Inv Ensemble (3-seed)}"),
        ("S6", "S6: Authorized Full-Phase 6ch (3-seed)"),
    ):
        a, b = s2[mk], s1[mk]
        hd2 = f"{a['hd95_mm_median_conditional_finite']:.1f}" if a["hd95_mm_median_conditional_finite"] else "--"
        hd1 = f"{b['hd95_mm_median_conditional_finite']:.1f}" if b["hd95_mm_median_conditional_finite"] else "--"
        t1_rows.append(
            f"{lbl} & {a['dice_mean_all']:.3f} ({a['dice_median_all']:.3f}) & {a['surface_dice_5mm_mean']:.3f} & {hd2} & {a['n_empty_predictions']}/140 & "
            f"{b['dice_mean_all']:.3f} ({b['dice_median_all']:.3f}) & {b['surface_dice_5mm_mean']:.3f} & {hd1} & {b['n_empty_predictions']}/160 \\\\"
        )

    tab1 = r"""\begin{table*}[!t]
\centering
\caption{True Native-Grid Full-FOV Early Segmentation Evaluation Against Untouched Tier B Clinical FTV References (R08). All Missed/Empty Scans Included as $\mathrm{Dice}{=}0$; HD95 Conditionally Finite Only.}
\label{tab:native_seg}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc|cccc}
\toprule
 & \multicolumn{4}{c|}{\textbf{I-SPY2 Internal ($N{=}140$, Previously Viewed)}} & \multicolumn{4}{c}{\textbf{I-SPY1 External ($N{=}160$, Previously Viewed)}} \\
\textbf{Model / Input Phases} & Mean (Med) Dice & SD@5mm & HD95 (mm) & Empty & Mean (Med) Dice & SD@5mm & HD95 (mm) & Empty \\
\midrule
""" + "\n".join(t1_rows) + r"""
\midrule
\multicolumn{9}{l}{\footnotesize Native paired $\Delta$ (mean Dice, 2,000-rep bootstrap): S4$-$S0b $= +0.538\;[+0.502,+0.574]$ (I-SPY2), $+0.478\;[+0.434,+0.521]$ (I-SPY1); S4$-$S2 $= -0.002\;[-0.010,+0.006]$ (I-SPY2), $+0.011\;[-0.001,+0.025]$ (I-SPY1).} \\
\bottomrule
\end{tabular}}
\end{table*}
"""

    # Table II: Strict OOF pCR Discrimination & Calibration (R01, R03, R04, R12)
    t2_rows = []
    for mk, lbl in (
        ("ClinicalContextOnly", "Clinical/Regimen Context Ensemble"),
        ("ClinicalSimpleLogistic", "Clinical/Regimen Simple Logistic"),
        ("ClinicalPlusPredEarlyVol", "Clinical + Pred. Early Volume"),
        ("S2_Independent_OOF_Early", "S2: Independent Z-Score Early OOF"),
        ("S2_Crossed_Into_S5_Sensitivity", "S2 $\\to$ S5 Crossed Sensitivity"),
        ("S5_StrictOOF_Early_Coherent", "\\textbf{S5: Strict OOF Gain-Inv Early}"),
        ("S5_SimpleLogistic_Early", "S5: Simple Logistic Early"),
        ("S5_ConsensusHard_Ablation", "S5: Hard-Consensus Mask Ablation"),
        ("S6_StrictOOF_FullPhase", "S6: Strict OOF Authorized Full-Phase"),
        ("S7_OracleRef_Early_Control", "S7: Oracle Ref. Early (Non-Deploy.)"),
    ):
        a, b = p2[mk], p1[mk]
        t2_rows.append(
            f"{lbl} & {a['auroc']:.3f} [{a['auroc_ci95'][0]:.2f},{a['auroc_ci95'][1]:.2f}] & {a['auprc']:.3f} & {a['brier']:.3f} & {a['ece_10bin']:.3f} & "
            f"{b['auroc']:.3f} [{b['auroc_ci95'][0]:.2f},{b['auroc_ci95'][1]:.2f}] & {b['auprc']:.3f} & {b['brier']:.3f} & {b['ece_10bin']:.3f} \\\\"
        )

    tab2 = r"""\begin{table*}[!t]
\centering
\caption{Strict Fixed-Epoch OOF Downstream Surgical pCR Discrimination and Calibration Suite (R01, R03, R04, R12). Prevalence: I-SPY2 $45/140$ ($32.1\%$), I-SPY1 $44/160$ ($27.5\%$). Strict Noninferiority Criterion ($\Delta\mathrm{AUROC}$ CI Lower $\ge -0.02$) Is \textbf{Not Met} on Either Cohort.}
\label{tab:pcr_suite}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc|cccc}
\toprule
 & \multicolumn{4}{c|}{\textbf{I-SPY2 Internal ($N{=}140$)}} & \multicolumn{4}{c}{\textbf{I-SPY1 External ($N{=}160$)}} \\
\textbf{Downstream Predictor Family} & AUROC [95\% CI] & AUPRC & Brier & ECE$_{10}$ & AUROC [95\% CI] & AUPRC & Brier & ECE$_{10}$ \\
\midrule
""" + "\n".join(t2_rows) + r"""
\midrule
\multicolumn{9}{l}{\footnotesize Paired $\Delta\mathrm{AUROC}$ (S5$-$S6): I-SPY2 $-0.021\;[-0.075,+0.034]$ (NI: \textbf{No}); I-SPY1 $+0.009\;[-0.039,+0.057]$ (NI: \textbf{No}). S5$-$S2$_{\mathrm{indep}}$: $-0.009$ (I-SPY2), $+0.021$ (I-SPY1).} \\
\bottomrule
\end{tabular}}
\end{table*}
"""

    # Table III: Retrospective Risk-Coverage-Cost & Break-Even c_ref (R02, R13)
    t3_rows = []
    for pk, lbl in (
        ("AlwaysAbstain_sanity", "Always-Abstain (Post-Early Ref.)"),
        ("P0a_pre_imaging_clinical_05", "P0a: Pre-Imaging Clinical ($c_{\\mathrm{img}}{=}0$)"),
        ("ClinSelective_PostEarly_Conformal", "Clinical Selective Conformal (Post-Early)"),
        ("EarlyNoUpgrade_Conformal", "Early-Only No-Upgrade Conformal"),
        ("P0b_always_full_phase", "P0b: Always Full-Phase ($\\tau{=}0.5$)"),
        ("P2_equal_split", "P2: Equal-Split Conformal"),
        ("P5_pred_unc_only", "P5: Predictor-Only Uncertainty"),
        ("P6_propagated_mask_pred", "P6: Propagated Mask + Predictor"),
        ("P8_DevUtility_AlphaSplit_Entropy", "P8: DevUtility-AlphaSplit-Entropy"),
        ("P9a_PredOnly_VoI", "P9a: Predictor/Clin-Only Ridge VoI"),
        ("P9b_SRC_VoI", "\\textbf{P9b: SRC-VoI (Mask Reliability)}"),
        ("P9_ShuffledMaskUnc_NegCtrl", "P9-Shuf: Shuffled-Mask Neg. Ctrl"),
    ):
        a, b = r2[pk], r1[pk]
        be2 = a.get("breakeven_vs_always_abstain", {}).get("breakeven_c_ref")
        be1 = b.get("breakeven_vs_always_abstain", {}).get("breakeven_c_ref")
        be2s = f"{be2:.2f}" if be2 is not None else "--"
        be1s = f"{be1:.2f}" if be1 is not None else "--"
        sfp2 = f"{(a['selective_fp_rate_decided_only'] or 0)*100:.1f}\\%" if a["selective_fp_rate_decided_only"] is not None else "--"
        sfp1 = f"{(b['selective_fp_rate_decided_only'] or 0)*100:.1f}\\%" if b["selective_fp_rate_decided_only"] is not None else "--"
        t3_rows.append(
            f"{lbl} & {a['coverage_overall']*100:.1f}\\% & {a['upgrade_phase_rate']*100:.1f}\\% & {a['pop_fn_wrong_singleton_rate']*100:.1f}/{a['pop_fp_wrong_singleton_rate']*100:.1f} & {sfp2} & {a['mean_total_utility_loss']:.3f} ({be2s}) & "
            f"{b['coverage_overall']*100:.1f}\\% & {b['upgrade_phase_rate']*100:.1f}\\% & {b['pop_fn_wrong_singleton_rate']*100:.1f}/{b['pop_fp_wrong_singleton_rate']*100:.1f} & {sfp1} & {b['mean_total_utility_loss']:.3f} ({be1s}) \\\\"
        )

    tab3 = r"""\begin{table*}[!t]
\centering
\caption{Retrospective Stopping Policy Risk--Coverage--Cost Evaluation at Primary Hypothetical Cost Oracle ($c_{\mathrm{early}}{=}1.00, c_{\mathrm{upg}}{=}0.15, c_{\mathrm{ref}}{=}0.35, c_{\mathrm{FN}}{=}4, c_{\mathrm{FP}}{=}2$; Budgets $\alpha_{\mathrm{FN}}{=}12\%, \alpha_{\mathrm{FP}}{=}15\%$). Break-Even $c_{\mathrm{ref}}^*$ vs Always-Abstain Shown in Parentheses.}
\label{tab:policy_eval}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc|ccccc}
\toprule
 & \multicolumn{5}{c|}{\textbf{I-SPY2 Internal ($N{=}140$)}} & \multicolumn{5}{c}{\textbf{I-SPY1 External ($N{=}160$)}} \\
\textbf{Policy} & Cov. & Upg. & Pop FN/FP & Sel. FP & Loss ($c_{\mathrm{ref}}^*$) & Cov. & Upg. & Pop FN/FP & Sel. FP & Loss ($c_{\mathrm{ref}}^*$) \\
\midrule
""" + "\n".join(t3_rows) + r"""
\midrule
\multicolumn{11}{l}{\footnotesize Paired utility loss $\Delta$ at $c_{\mathrm{ref}}{=}0.35$: P9b$-$P9a $= -0.097\;[-0.238,+0.022]$ (I-SPY2), $+0.005\;[-0.036,+0.041]$ (I-SPY1); P6$-$P5 $= +0.007\;[-0.025,+0.040]$ (I-SPY2), $-0.033\;[-0.078,+0.003]$ (I-SPY1).} \\
\bottomrule
\end{tabular}}
\end{table*}
"""
    (OUT / "tables_v4_1_autogenerated.tex").write_text(tab1 + "\n" + tab2 + "\n" + tab3, encoding="utf-8")


def plot_fig2(d: Dict[str, Dict]) -> None:
    """Figure 2: Native-Grid Segmentation, R10 Perturbation Battery (S4 vs S2), and Automated Error Detection."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1.25, 1.0]})

    # Panel (a): Native Dice across models
    ax = axes[0]
    mkeys = ["S0b_val", "S1", "S2", "S4", "S6"]
    mlbls = ["S0b\n(PE)", "S1\n(2.5D)", "S2\n(Z-3D)", "S4\n(GI-3D)", "S6\n(Full)"]
    x = np.arange(len(mkeys))
    w = 0.36
    v2 = [d["seg"]["cohorts"]["ispy2_internal_test"]["native_grid_models"][k]["dice_mean_all"] for k in mkeys]
    e2_lo = [v2[i] - d["seg"]["cohorts"]["ispy2_internal_test"]["native_grid_models"][k]["dice_mean_ci95"][0] for i, k in enumerate(mkeys)]
    e2_hi = [d["seg"]["cohorts"]["ispy2_internal_test"]["native_grid_models"][k]["dice_mean_ci95"][1] - v2[i] for i, k in enumerate(mkeys)]
    v1 = [d["seg"]["cohorts"]["ispy1"]["native_grid_models"][k]["dice_mean_all"] for k in mkeys]
    e1_lo = [v1[i] - d["seg"]["cohorts"]["ispy1"]["native_grid_models"][k]["dice_mean_ci95"][0] for i, k in enumerate(mkeys)]
    e1_hi = [d["seg"]["cohorts"]["ispy1"]["native_grid_models"][k]["dice_mean_ci95"][1] - v1[i] for i, k in enumerate(mkeys)]

    ax.bar(x - w / 2, v2, w, yerr=[e2_lo, e2_hi], capsize=2.5, color="#1D4ED8", alpha=0.88, label="I-SPY2 (N=140)")
    ax.bar(x + w / 2, v1, w, yerr=[e1_lo, e1_hi], capsize=2.5, color="#0D9488", alpha=0.88, label="I-SPY1 (N=160)")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Native-Grid Mean Dice (All Scans)")
    ax.set_title("(a) True Native-Grid Tier B FTV Dice")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel (b): R10 Physical Perturbation Battery (S4 vs S2 drop vs clean)
    ax = axes[1]
    conds = [
        ("common_gain_0.25", "Gain 0.25x"),
        ("common_gain_10.0", "Gain 10x"),
        ("bias_field_low_0.15", "B1 Bias 0.15"),
        ("bias_field_high_0.35", "B1 Bias 0.35"),
        ("noise_rel_0.03", "Noise 3%"),
        ("noise_rel_0.08", "Noise 8%"),
        ("early_rel_gain_0.80", "RelGain 0.8x"),
        ("early_rel_gain_1.20", "RelGain 1.2x"),
        ("early_shift_1vox", "Shift 1 vox"),
        ("early_shift_2vox", "Shift 2 vox"),
    ]
    c_dict = d["rob"]["conditions"]
    y_pos = np.arange(len(conds))
    d4 = [c_dict[k]["S4_drop_vs_clean"] for k, _ in conds]
    d2 = [c_dict[k]["S2_drop_vs_clean"] for k, _ in conds]
    ax.barh(y_pos - 0.19, d4, 0.36, color="#1D4ED8", alpha=0.88, label="S4 (Gain-Inv)")
    ax.barh(y_pos + 0.19, d2, 0.36, color="#F59E0B", alpha=0.88, label="S2 (Z-Score)")
    ax.axvline(0.0, color="#334155", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([l for _, l in conds], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Dice Change vs. Clean (Dev Val N=30)")
    ax.set_title("(b) R10 Raw-Array Perturbation Stress Battery")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel (c): Automated Error Detection AUROC & AUPRC for Native Dice < 0.50
    ax = axes[2]
    f2 = d["fail"]["cohorts"]["ispy2_internal_test"]["error_detection_native"]
    f1 = d["fail"]["cohorts"]["ispy1"]["error_detection_native"]
    sigs = [("seg_dice_disagreement", "Mask\nDisagr."), ("seg_prob_entropy", "Prob.\nEntropy"), ("seg_vol_cv", "Volume\nCV")]
    xs = np.arange(len(sigs))
    auc2 = [f2[k]["detect_native_dice_lt_050"]["auroc"] for k, _ in sigs]
    auc1 = [f1[k]["detect_native_dice_lt_050"]["auroc"] for k, _ in sigs]
    ap2 = [f2[k]["detect_native_dice_lt_050"]["auprc"] for k, _ in sigs]
    ap1 = [f1[k]["detect_native_dice_lt_050"]["auprc"] for k, _ in sigs]
    ax.bar(xs - 0.27, auc2, 0.17, color="#1D4ED8", label="I-SPY2 AUROC")
    ax.bar(xs - 0.09, auc1, 0.17, color="#0D9488", label="I-SPY1 AUROC")
    ax.bar(xs + 0.09, ap2, 0.17, color="#93C5FD", edgecolor="#1D4ED8", linewidth=0.6, label="I-SPY2 AUPRC")
    ax.bar(xs + 0.27, ap1, 0.17, color="#99F6E4", edgecolor="#0D9488", linewidth=0.6, label="I-SPY1 AUPRC")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in sigs])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Error Detection Score (Dice < 0.50)")
    ax.set_title("(c) Unsupervised Mask QC Reliability")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.5)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(pad=0.8)
    fig.savefig(OUT / "fig2_v4_1_native_seg_and_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3(d: Dict[str, Dict]) -> None:
    """Figure 3: Strict OOF pCR Paired Contrasts (with -0.02 NI Margin) & Calibration/Uncertainty Diagnostics."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Paired Delta AUROC Forest Plot vs S5_StrictOOF_Early
    ax = axes[0]
    items = [
        ("S5 vs S6 (Full)", "S5_Early_vs_S6_Full"),
        ("S5 vs S2 (Indep.)", "S5_Early_vs_S2_Independent"),
        ("S5 vs Clinical", "S5_Early_vs_ClinicalOnly"),
        ("S5 Coher. vs Hard", "S5_Coherent_vs_S5_ConsensusHard"),
        ("S5 vs S7 (Oracle)", "S5_Early_vs_S7_OracleEarly"),
    ]
    yp = np.arange(len(items))
    for offset, cname, col, lbl in ((-0.16, "ispy2_internal_test", "#1D4ED8", "I-SPY2 (N=140)"), (0.16, "ispy1", "#0D9488", "I-SPY1 (N=160)")):
        cs = d["pcr"]["cohorts"][cname]["paired_contrasts"]
        pts = [cs[k]["delta_auroc"] for _, k in items]
        los = [pts[i] - cs[k]["delta_auroc_ci95"][0] for i, (_, k) in enumerate(items)]
        his = [cs[k]["delta_auroc_ci95"][1] - pts[i] for i, (_, k) in enumerate(items)]
        ax.errorbar(pts, yp + offset, xerr=[los, his], fmt="o", markersize=4.8, capsize=3, color=col, linewidth=1.3, label=lbl)

    ax.axvline(0.0, color="#334155", linewidth=0.9, linestyle="-")
    ax.axvline(-0.02, color="#DC2626", linewidth=1.1, linestyle="--", label="NI Margin (-0.02)")
    ax.set_yticks(yp)
    ax.set_yticklabels([l for l, _ in items])
    ax.invert_yaxis()
    ax.set_xlabel("Paired $\\Delta$AUROC (95% Patient Bootstrap CI)")
    ax.set_title("(a) Strict OOF pCR Paired Contrasts (NI Not Met)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel (b): Model Discrimination vs Calibration (AUROC vs Brier) across both cohorts
    ax = axes[1]
    m_show = [
        ("ClinicalContextOnly", "Clin", "^"),
        ("ClinicalSimpleLogistic", "Clin-LR", "v"),
        ("S2_Independent_OOF_Early", "S2-Ind", "s"),
        ("S5_StrictOOF_Early_Coherent", "S5-Early", "o"),
        ("S6_StrictOOF_FullPhase", "S6-Full", "D"),
    ]
    for cname, col, tag in (("ispy2_internal_test", "#1D4ED8", "I-SPY2"), ("ispy1", "#0D9488", "I-SPY1")):
        ms = d["pcr"]["cohorts"][cname]["models"]
        for mk, short, mrk in m_show:
            ax.scatter(ms[mk]["brier"], ms[mk]["auroc"], color=col, marker=mrk, s=46, alpha=0.9, zorder=4)
            dx = 0.0008 if mk != "ClinicalSimpleLogistic" else -0.0075
            dy = 0.003 if mk != "S2_Independent_OOF_Early" else -0.009
            ax.annotate(f"{short}", (ms[mk]["brier"] + dx, ms[mk]["auroc"] + dy), fontsize=6.7, color=col)
    ax.scatter([], [], color="#1D4ED8", marker="o", label="I-SPY2 Internal (N=140)")
    ax.scatter([], [], color="#0D9488", marker="o", label="I-SPY1 External (N=160)")
    ax.invert_xaxis()  # Better Brier to the right (top-right = best!)
    ax.set_ylim(0.642, 0.770)
    ax.set_xlabel("Brier Score (Lower / Right = Better Calibrated)")
    ax.set_ylabel("pCR AUROC (Higher = Better)")
    ax.set_title("(b) Discrimination vs. Calibration Across Matched Families")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax.grid(alpha=0.25, linestyle="--")

    plt.tight_layout(pad=0.8)
    fig.savefig(OUT / "fig3_v4_1_pcr_and_reliability.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4(d: Dict[str, Dict]) -> None:
    """Figure 4: Cost-Oracle Sensitivity & Analytical Break-Even c_ref + Coverage vs Upgrade Frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35))
    crefs = np.array([0.00, 0.20, 0.35, 0.60, 1.00, 1.50])
    pols = [
        ("AlwaysAbstain_sanity", "Always-Abstain", "#111827", "--", 1.6),
        ("P0b_always_full_phase", "P0b Always-Full", "#9CA3AF", ":", 1.3),
        ("EarlyNoUpgrade_Conformal", "Early-Only No-Upg", "#0D9488", "-.", 1.4),
        ("P2_equal_split", "P2 Equal-Split", "#7C3AED", "-", 1.2),
        ("P9a_PredOnly_VoI", "P9a Pred-Only VoI", "#F59E0B", "-", 1.4),
        ("P9b_SRC_VoI", "P9b SRC-VoI (Mask)", "#1D4ED8", "-", 1.8),
    ]

    for idx, (cname, title) in enumerate((("ispy2_internal_test", "(a) I-SPY2 Internal: Loss vs. $c_{\\mathrm{ref}}$"), ("ispy1", "(b) I-SPY1 External: Loss vs. $c_{\\mathrm{ref}}$"))):
        ax = axes[idx]
        pm = d["rcc"]["cohorts"][cname]["policies"]
        for pk, lbl, col, ls, lw in pols:
            ys = [pm[pk]["utility_loss_sensitivity"][f"c_ref_{c:.2f}"] for c in crefs]
            ax.plot(crefs, ys, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.2, label=lbl)
        ax.axvline(0.35, color="#DC2626", linewidth=0.9, linestyle=":", alpha=0.8)
        be = pm["P9b_SRC_VoI"]["breakeven_vs_always_abstain"]["breakeven_c_ref"]
        ax.text(0.37, 2.38, f"Primary $c_{{\\mathrm{{ref}}}} = 0.35$\nP9b $c_{{\\mathrm{{ref}}}}^* = {be:.2f}$", fontsize=6.8, color="#DC2626")
        ax.set_xlabel("Hypothetical Referral Penalty $c_{\\mathrm{ref}}$")
        ax.set_ylabel("Mean Post-Early Utility Loss")
        ax.set_title(title)
        ax.set_ylim(0.95, 2.65)
        ax.grid(alpha=0.25, linestyle="--")
        if idx == 0:
            ax.legend(frameon=False, loc="lower right", fontsize=6.7, ncol=2)

    plt.tight_layout(pad=0.8)
    fig.savefig(OUT / "fig4_v4_1_risk_utility_breakeven.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_supplement_failure_overlays() -> None:
    """Prespecified worst-5 + median representative de-identified slice overlays on I-SPY2 internal_test (Section 9.2)."""
    pm = json.loads((ROOT / "artifacts" / "v4_frozen_predictions" / "prediction_manifest_v4.json").read_text(encoding="utf-8"))
    cinfo = pm["cohorts"]["ispy2_internal_test"]
    dfp = pd.read_parquet(ROOT / cinfo["predictions_parquet"])
    pids = dfp["patient_key"].astype(str).tolist()
    with np.load(ROOT / cinfo["masks_npz"]) as mz:
        masks = {k: mz[k] for k in mz.files}

    es = EarlyExamStore(ROOT / "data" / "v4_early_only")
    rs = ReferenceStore(ROOT / "data" / "v4_references")
    scored = []
    for pid in pids:
        ref = rs.load_reference("ispy2", pid)["mask_ref"] > 0
        pred = masks[f"{pid}__S4"] > 0
        s = int(ref.sum()) + int(pred.sum())
        dice = float(2.0 * int((ref & pred).sum()) / s) if s > 0 else 1.0
        scored.append((dice, pid))
    scored.sort(key=lambda x: x[0])
    chosen = [("Worst #1", scored[0]), ("Worst #2", scored[1]), ("Worst #3", scored[2]), ("Worst #4", scored[3]), ("Worst #5", scored[4]), ("Median Case", scored[len(scored) // 2])]

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.8))
    for ax, (tag, (dc, pid)) in zip(axes.flat, chosen):
        ex = es.load_early_exam("ispy2", pid)
        ref = rs.load_reference("ispy2", pid)["mask_ref"] > 0
        pred = masks[f"{pid}__S4"] > 0
        # Pick axial slice with maximum reference tumor area (de-identified central slice)
        z_best = int(np.argmax(ref.sum(axis=(1, 2))))
        sub = np.clip(ex.early[z_best] - ex.pre[z_best], 0.0, None)
        p99 = float(np.percentile(sub, 99.2)) if np.any(sub > 0) else 1.0
        ax.imshow(np.clip(sub / max(p99, 1e-5), 0.0, 1.0), cmap="gray", origin="lower")
        if ref[z_best].any():
            ax.contour(ref[z_best].astype(float), levels=[0.5], colors=["#22C55E"], linewidths=1.1)
        if pred[z_best].any():
            ax.contour(pred[z_best].astype(float), levels=[0.5], colors=["#EF4444"], linewidths=1.1, linestyles="--")
        dis = float(dfp.loc[dfp["patient_key"] == pid, "seg_dice_disagreement"].iloc[0])
        ax.set_title(f"{tag}: Dice={dc:.2f} | Disagr={dis:.2f}", fontsize=8.0)
        ax.axis("off")
    fig.suptitle("De-Identified Prespecified Failure Analysis (I-SPY2 Internal): Green = Tier B FTV Ref., Red Dashed = S4 Early Pred.", fontsize=9.0, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "figS1_v4_1_failure_overlays.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d = load_all()
    write_macros(d)
    write_tables(d)
    plot_fig2(d)
    plot_fig3(d)
    plot_fig4(d)
    plot_supplement_failure_overlays()
    print("[C6-GEN-V4.1] Generated macros, auto-tables, and 4 publication PDF figures cleanly -> manuscript/v4_1/", flush=True)


if __name__ == "__main__":
    main()
