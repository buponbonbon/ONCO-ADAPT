# Cover Letter — IEEE Journal of Biomedical and Health Informatics (J-BHI)

**Date:** December 10, 2026  
**To:** Editor-in-Chief, *IEEE Journal of Biomedical and Health Informatics*  
**From:** Tran An Khang, FPT University, Ho Chi Minh City, Vietnam (`ORCID: 0009-0004-7530-1104`, `khangtase201860@fpt.edu.vn`)  
**Manuscript Title:** *PK-STOP: Semi-Quantitative DCE-MRI Habitat Neural SDEs with Conformal Stopping for Breast Cancer Response Prediction*  
**Format:** Original Research Paper (8 pages main text + Supplementary Material + 300-DPI Graphical Abstract)

Dear Editor-in-Chief and Associate Editors,

I am pleased to submit the original manuscript *"PK-STOP: Semi-Quantitative DCE-MRI Habitat Neural SDEs with Conformal Stopping for Breast Cancer Response Prediction"* for consideration as a Regular Paper in *IEEE Journal of Biomedical and Health Informatics*.

Predicting pathological complete response (pCR) to neoadjuvant therapy in breast cancer from dynamic contrast-enhanced magnetic resonance imaging (DCE-MRI) and clinical biomarkers remains vulnerable to cross-scanner intensity drift, automated segmentation variability, irregular longitudinal visit intervals, and the absence of finite-sample error control for sequential imaging acquisition decisions. In this work, we present **PK-STOP**, a lightweight, thoroughly audited multimodal framework integrating:

1. **Local-Background-Anchored Semi-Quantitative 3D Habitats (Pillar 1):** Exact 3D anisotropic Euclidean distance shells (intratumoral core, 5 mm peritumoral rim, and 5–12 mm local peritumoral background proxy) whose scale-proportional enhancement descriptors are strictly invariant to common positive multiplicative scanner gain ($\gamma > 0$), preventing cross-trial 3D convolutional collapse on external I-SPY1 baseline imaging ($N=158$: AUROC 0.765, AUPRC 0.530, ECE 0.034 vs. 0.734–0.736 for raw 3D CNN and Nishizawa-2025).
2. **Continuous-Time Mechanistic Neural SDE with Residual Prior Gating (Pillar 2):** Incorporating 100% real NCI IDC v25 randomized treatment-class indicators (13 I-SPY2 arms) and real patient-specific DICOM `StudyDate` inter-scan intervals, evaluated against seven matched same-input comparators (including Logistic Regression, GBDT, Residual Delta-MLP, Time-GRU, and parameter-matched deterministic Neural ODE $\sigma=0$). PK-STOP Neural SDE leads all seven comparators on unseen 3.0 T Field OOD ($N=218$: AUROC 0.794, AUPRC 0.639, Brier 0.181, AURC 0.155) and uniquely propagates epistemic variance ($+52.8\%$) across missing visits with exact `0.000000` $T_0$ causality.
3. **Unified Alpha-Spending Bi-Level Conformal Stopping (Pillar 3):** Hard-enforced global union-bound budgets ($\sum_j \alpha_j \le \alpha$), disjoint validation temperature scaling, exact Tibshirani (2019) pointwise shift weighting, and a centralized proxy cost oracle. Under unified 4-stage bi-level stopping ($T_{0,\mathrm{ab}} \to T_{0,\mathrm{full}} \to T_{1,\mathrm{ab}} \to T_{1,\mathrm{full}}$), pointwise-weighted PK-STOP satisfies both $\alpha_{\mathrm{FN}}=12\%$ and $\alpha_{\mathrm{FP}}=15\%$ across internal, unseen SIEMENS, and unseen 3.0 T regimes (83.3%–86.7% decided accuracy, $<6\%$ FN/FP).
4. **Full Scientific Transparency & Reproducibility Across Four Cohorts ($N=1,400$):** In addition to I-SPY2 ($N=942/801$), post-audit I-SPY1 ($N=158/133$), and post-audit Duke NAT ($N=240$, where official IDC v25 BAMF AIMI radiologist QA revealed 12/20 = 60% major mask defects), we performed a pre-frozen, SHA-256-locked, one-shot confirmatory holdout on fresh untouched **TCIA Breast-MRI-NACT-Pilot** ($N=59$ with surgical pathology, 6 pCR+, 1995–2002 AC-only) and transparently report all negative cross-regimen findings (deterministic ODE outperforming SDE on I-SPY1 AC/19 d; baseline $T_0$ outperforming longitudinal transfer on historical NACT-Pilot; and unweighted conformal violations triggering protective P4 abstention under unseen regimen shift).

All code, 27 automated anti-leakage and scientific-audit unit tests, 47-digest SHA-256 freeze manifests, immutable audit registers, matched single/ensemble edge latency benchmarks (66.9 ms CPU 5-seed Track 2; 164.0 ms GPU 3-seed Track 1 on RTX 2050), and a local-first retrospective research workbench are publicly archived at `https://github.com/buponbonbon/ONCO-ADAPT`.

This manuscript is original, has not been published previously, and is not under consideration elsewhere. The sole author confirms no competing financial or non-financial interests and full compliance with TRIPOD+AI, CLAIM, and IEEE J-BHI policies.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City, Vietnam  
ORCID: `0009-0004-7530-1104` | Email: `khangtase201860@fpt.edu.vn`
