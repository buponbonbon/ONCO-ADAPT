# Title Options, KBS Highlights, and Cover Letters (Sole-Author Final Submission Package)

**Author:** Tran An Khang  
**Affiliation:** FPT University, Ho Chi Minh City, Vietnam  
**ORCID:** `0009-0004-7530-1104`  
**Correspondence:** `khangtase201860@fpt.edu.vn`  
**Repository:** `https://github.com/buponbonbon/ONCO-ADAPT`

---

## 1. Punchy, Short, High-Impact Title Options

1. **(Recommended — Sharpest & Most Eye-Catching, 13 words):**
   **PK-STOP: Pharmacokinetic Neural SDEs with Conformal Stopping for Breast Cancer Response Prediction**
2. **(Emphasizing Multimodal + Cross-Trial Generalization, 13 words):**
   **Scanner-Invariant Pharmacokinetic Neural SDEs with Conformal Stopping for Multimodal Breast Oncology**
3. **(Clinical Imaging Punch — Great for IEEE J-BHI, 13 words):**
   **When to Stop Scanning? Pharmacokinetic Neural SDEs for Multimodal Breast Cancer Response**

---

## 2. Mandatory Elsevier KBS Highlights (Each strictly <= 85 characters including spaces!)

- `BPE-anchored 3D pharmacokinetic habitats prevent cross-trial MRI gain collapse.` *(79 chars)*
- `Mechanistic Neural SDEs lead external longitudinal I-SPY1 (0.786 AUROC, 4/4 Brier).` *(83 chars)*
- `Alpha-spending conformal stopping satisfies FN/FP bounds on 3/3 external cohorts.` *(81 chars)*
- `Lightweight 0.35 MB model runs in 67 ms on 4 GB laptop GPU with web workbench.` *(78 chars)*

---

## 2b. IEEE J-BHI Graphical Abstract Caption (`manuscript/figures/graphical_abstract.png`, 43 words)

> **PK-STOP** unifies scanner-gain-invariant 3D pharmacokinetic habitats, continuous-time mechanistic Drift–Kill Neural SDEs, and alpha-spending conformal optimal stopping in a 0.35 MB model validated across three independent breast cancer cohorts ($N=1{,}340$), achieving 4/4 best longitudinal Brier accuracy, 3/3 external conformal safety, and 67.3 ms consumer-GPU inference.

---

## 3. Cover Letter — Primary Target #1: IEEE Journal of Biomedical and Health Informatics (IEEE J-BHI)

Dear Editor-in-Chief and Associate Editors of *IEEE Journal of Biomedical and Health Informatics*,

I am pleased to submit my original research manuscript entitled **"PK-STOP: Pharmacokinetic Neural SDEs with Conformal Stopping for Breast Cancer Response Prediction"** for consideration as a Regular Paper (strictly within the 8-page limit, with mathematical proofs, full 64-character SHA-256 provenance manifests, cross-cohort mask/habitat shift audits, edge latency benchmarks, clinical research workbench details, and TRIPOD+AI/CLAIM checklists provided in Supplementary Material).

**Why this work addresses a critical unresolved gap in biomedical informatics:**
Predicting pathological complete response (pCR) early during neoadjuvant therapy (NAT) in breast cancer is central to adaptive precision oncology. However, recent multi-trial studies (Nishizawa et al., *J. Transl. Med.* 2025; Cruz et al., *MICCAI AMAI* 2026) highlight three unresolved barriers: (1) raw 3D DCE-MRI networks suffer scanner-gain and domain-shift collapse across trials and hospitals; (2) discrete fusion models cannot handle irregular longitudinal visits without zero-imputation; and (3) existing predictors ignore imaging acquisition cost and lack distribution-free sequential error control for abbreviated-protocol or early-visit stopping.

**Key methodological, empirical, and applied engineering contributions:**
1. **Exact Scanner-Gain-Invariant 3D PK-Habitat Decomposition:** Anchoring percentage enhancement ($\mathrm{PE}$) and signal enhancement ratio ($\mathrm{SER}$) to each patient's own background parenchymal enhancement (BPE) proves exact invariance to positive multiplicative scanner gain across intratumoral core, 5 mm peritumoral vascular rim, and BPE habitats.
2. **Continuous-Time Mechanistic Drift–Kill Neural SDE:** Disentangles subtype proliferation from pharmacological kill dynamics across irregular visits via precision-weighted Kalman updates and a calibrated residual clinical prior.
3. **Lan–DeMets Alpha-Spending Bi-Level Conformal Optimal Stopping:** Governs both abbreviated-vs-full MRI and $T_0 \to T_1$ stopping under explicit missed-pCR and false-positive budgets, benchmarked against fixed entropy, naive conformal, COINS equal-split conformal, and unlabeled covariate-shift weighting.
4. **Triple-Cohort Leakage-Free Validation ($N=1{,}340$) & Edge Workbench:** Developed on I-SPY2 ($N=942$ baseline; $N=801$ longitudinal), audited to ban I-SPY2-contaminated foundation backbones (Triad), and evaluated **once** under cryptographic checkpoint locks across three external benchmarks—**I-SPY1 $T_0$ ($N=158$)**, **longitudinal I-SPY1 $T_1 \to T_2$ ($N=133$, median $\Delta t=19$ days)**, and **routine-hospital Duke NAT ($N=240$)**—plus unseen SIEMENS and 3.0 T OOD splits. PK-STOP achieves the **highest external longitudinal AUROC (0.786)** and **best proper Brier score across 4/4 regimes**, is the **only zero-shot stopping policy satisfying both $\alpha_{\mathrm{FN}} \le 12\%$ and $\alpha_{\mathrm{FP}} \le 15\%$ across all three external cohorts**, runs in **67.3 ms** (0.35 MB FP16, 14.4 MB VRAM) on a 4 GB laptop GPU, and includes a local-first retrospective research workbench (`https://github.com/buponbonbon/ONCO-ADAPT`).

This manuscript reports original retrospective research, has not been published or submitted elsewhere, adheres strictly to TRIPOD+AI and CLAIM guidelines, and includes 42 live-DOI-verified references alongside complete open-source code and unit-tested anti-leakage guardrails. I intend to publish via the traditional subscription route.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City, Vietnam  
ORCID: `0009-0004-7530-1104`  
Email: `khangtase201860@fpt.edu.vn`
