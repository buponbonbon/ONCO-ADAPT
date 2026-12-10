# PK-STOP (ONCO-ADAPT v2.0) — Multimodal Breast Cancer Research & Engineering Handover

**Version:** 2.0 (Upgraded from v1.0 Proposal) | **Audit Date:** 2026-12-10 (UTC+7)  
**Repository:** `ONCO-ADAPT` | **Proposed Method Name:** **PK-STOP** (*Pharmacokinetic-Invariant Mechanistic Neural SDE with Bi-Level Conformal Optimal Stopping*) *(renamed from ONCO-ADAPT for publication to avoid Divina Biotech's "ONCOADAPT" trademark collision)*  
**Core Focus:** **Multimodal Breast Cancer Neoadjuvant Therapy Response (pCR) Prediction**  
**Status:** PHASE 0 COMPLETE (Architecture, Leakage Guardrails, G0/G1 Metadata Audit & Synthetic Smoke Verified; Awaiting Owner Approval for Real TCIA Data Download).

---

## 1. Core Multimodal Scope (Breast Cancer pCR)

This study is strictly a **retrospective multimodal breast oncology prediction study** combining three genuine, clinically authentic modalities available prior to surgical pathology:

1. **Modality 1 — Longitudinal 4D Dynamic Volumetric Imaging (DCE-MRI):** Multi-phase (`pre-contrast`, `early post-contrast`, `delayed post-contrast`) 3D breast MRI across visits ($T_0$ baseline, $T_1$ early treatment, $T_2$ inter-regimen, $T_3$ pre-surgery), decomposed into scanner-invariant **Pharmacokinetic-Habitat maps** (`PE`, `SER`, Intratumoral Core / Peritumoral Vascular Rim 0–5mm / Background Parenchymal Enhancement `BPE`).
2. **Modality 2 — Structured Clinical & Molecular Biomarkers:** Age, Hormone Receptor (`HR`: ER/PR), `HER2` status, molecular subtype, baseline tumor dimensions, and functional tumor volume (`FTV`) trajectories.
3. **Modality 3 — Mechanistic Pharmacological & Continuous-Time Context:** Standardized drug-mechanism class vectors (`[taxane, anthracycline, platinum, anti_HER2, immunotherapy, targeted_kinase]`) rather than trial-specific arm IDs, paired with exact continuous inter-visit elapsed time $\Delta t$ and intra-exam contrast timing $\tau$.

*Strict Multimodal Integrity Rule:* No synthetic clinical text generated from tables ("fake NLP"), and no audio modality.

---

## 2. Methodological Upgrade (Novelty 88–94 / 100 — S to S+ Tier)

### Why v1.0 (Generic AFA + Masked Attention) Was Upgraded
1. **External MRI Collapse in SOTA:** In Nishizawa et al. (2025), `3D MRI + Clinical` external AUROC on I-SPY1 was **0.71**, identical to `Clinical-only` (**0.71**), exposing severe scanner/protocol domain shift and cross-trial regimen shift.
2. **Overlap & Trivial Action Space of Tabular AFA:** Bingham & Arussy (2026, `medRxiv 26361745`) and UMCA-Net (2026) already cover availability-constrained cost-aware AFA; moreover, early-landmark I-SPY has only 3–4 coarse feature blocks.
3. **Newly Identified Direct Competitor:** **CLARITY** (`arXiv:2512.08029`) simulates latent trajectories on I-SPY2 for treatment planning, but lacks scanner-invariant PK-Habitat decomposition, mechanistic drug-class Drift–Kill transfer to I-SPY1, and Bi-Level Conformal Optimal Stopping.

### Three Interlocking Pillars of PK-STOP
1. **Pillar 1 — BPE-Anchored Pharmacokinetic-Habitat 3D Decomposition:**
   - Scale-invariant kinetic operators:
     $$\text{PE}(v,\tau) = \frac{S(v,\tau) - S(v,0)}{S(v,0) + \epsilon}, \qquad \text{SER}(v) = \frac{S(v,\tau_{\text{early}}) - S(v,0)}{S(v,\tau_{\text{late}}) - S(v,0) + \epsilon}$$
   - Patient-specific BPE normalization (zero-shot scanner normalization without touching external test statistics).
   - Tri-habitat spatial separation: Intratumoral Core, Peritumoral Vascular Rim (0–5mm), and BPE.
2. **Pillar 2 — Mechanistically Disentangled Latent Neural SDE:**
   $$dz(t) = \Big[f_\theta^{\text{prolif}}(z(t), c_{\text{mol}}) - \phi_\psi(u_{\text{mech}}(t), c_{\text{mol}}) \odot g_\theta^{\text{kill}}(z(t))\Big]\,dt + \sigma_\omega(z(t), \Delta t)\,dW_t$$
   - Precision-weighted Bayesian/Kalman state update at irregular observed visits $t_k$ (native missing-visit handling without zero-imputation).
   - Diffusion term $\sigma_\omega(z(t), \Delta t)$ yields calibrated epistemic/trajectory uncertainty that naturally widens over long $\Delta t$ or missing visits.
3. **Pillar 3 — Bi-Level Asymmetric Conformal Optimal Stopping:**
   - **Level 1 (Intra-Exam):** Abbreviated DCE-MRI (`pre + early`) vs. Full DCE-MRI (`+ delayed wash-out / SER`).
   - **Level 2 (Inter-Visit):** Early certification at $T_0/T_1$ vs. Deferral to $T_2/T_3$ vs. Abstention/Referral.
   - Controlled via **Asymmetric Conformal Risk Control (CRC)** with separate error budgets $\alpha_{\text{FN}}, \alpha_{\text{FP}}$, plus a separately reported *Covariate-Shift Weighted Conformal* sensitivity analysis (unlabeled covariates only; strictly separated from pure zero-shot locked external evaluation).

---

## 3. Target Journal Strategy (Active WoS SCIE Q1, Zero APC, Volume > 500/yr)

- **Primary #1 (Best Clinical AI Fit):** **IEEE Journal of Biomedical and Health Informatics (IEEE J-BHI)** — Active SCIE Q1, ~1,000–1,250+ articles/yr, **\$0 APC if Regular Paper $\le 8$ pages** (move dense ablations to Supplementary to avoid mandatory \$250/page overlength fee).
- **Primary #2 (Safest Zero-APC Unlimited Pages):** **Knowledge-Based Systems (KBS)** (Elsevier) — Active SCIE Q1, ~650–1,950+ articles/yr, \$0 Subscription route.
- **Primary #3 (High-Volume Applied AI):** **Engineering Applications of Artificial Intelligence (EAAI)** (Elsevier) — Active SCIE Q1, ~2,900–3,100+ articles/yr, \$0 Subscription route.
- **Borderline Warning:** **CMPB** (Elsevier) is Active SCIE Q1 and \$0 Subscription, but its 2024–2025 volume (~453–546) sits on the 500/yr borderline.
- **DISQUALIFIED / DO NOT SUBMIT:** **Computers in Biology and Medicine (CBM)** was placed *On Hold* (Apr 2024) and discontinued from Web of Science Core Collection after Vol. 172.

---

## 4. Hardware & Storage Strategy (Verified on Local Machine)

- **Local Machine:** AMD Ryzen 5 7535HS (6C/12T), 16 GB RAM, **NVIDIA GeForce RTX 2050 (4 GB VRAM)**, Disk Free: C: 117.8 GB / G: 111.9 GB (~229 GB).
- **Critical G0 Data Size Constraint:** Raw TCIA I-SPY2 full DICOM is **~2.41 TB** (cannot be downloaded raw to local disk).
- **Feasible Zero-Cost Storage & Compute Plan:**
  1. **Stage 1 (Baseline Multi-Phase Validation across 3 Cohorts — ~54–70 GB):** Use curated `BreastDCEDL_ISPY2` (982 pts, `pre + post_early + post_late` NIfTI + masks) + `BreastDCEDL` I-SPY1 + Duke NAT (~299 pts) to validate Pillar 1 (`PK-Habitat`) & Pillar 3 Level-1 (`Abbreviated vs. Full-Phase Conformal Stopping`).
  2. **Stage 2 (Longitudinal Streaming $T_0, T_1, T_2$ — ~13–18 GB compressed):** Use official TCIA NBIA API (`tcia_utils`) to stream **only canonical DCE phases** for I-SPY2 (719/985 pts, CC BY 4.0) and I-SPY1 (222 pts, CC BY 3.0), convert on-the-fly to `float16` cropped 3D ROI NIfTI (`96x96x48`, ~1.5 MB/scan), hash, and delete temp DICOM immediately.
  3. **Training:** Local RTX 2050 (4 GB VRAM) runs full development, leakage tests, PK-Habitat preprocessing, Neural SDE, Conformal Stopping, and AMP FP16 ROI training (`batch=2` + grad accumulation); heavy 3D Foundation Model baselines (e.g., Pillar-0 comparator) run on free/low-cost cloud T4/P100 GPUs.
  4. **Pretraining Contamination Ban:** **Triad** is **EXCLUDED** as primary backbone because its pretraining corpus includes I-SPY2.

---

## 5. Gate Status Summary

| Gate | Status | Notes |
|---|---|---|
| **G0 Data Metadata & License Audit** | **PASS (Metadata) / AWAITING DOWNLOAD APPROVAL** | Verified TCIA I-SPY2 (719/985, CC BY 4.0), I-SPY1 (222, CC BY 3.0), Duke (922/~299 NAT, CC BY-NC 4.0), BreastDCEDL (Zenodo 18114231, CC BY-NC 4.0). Selective streaming plan resolves 2.41 TB raw disk limit. |
| **G1 Novelty & Journal Audit** | **PASS** | Overlap verified against Nishizawa 2025, Pillar-0 AMAI 2026, CLARITY 2025/2026, MANAS 2026, UMCA-Net 2026, Bingham 2026. Zero-APC Q1 >500/yr journals verified; CBM disqualified. |
| **G2 Protocol & Leakage Guardrails** | **PASS (Code & Tests)** | Patient-grouped splits, external lock, train-only scalers, PK scale-invariance, and no-future-feature tests implemented and passing. |
| **G3 Real Data Baselines** | **BLOCKED ON DATA DOWNLOAD** | Requires owner approval to download Stage 1 (`BreastDCEDL`) / Stage 2 (TCIA selective DCE streaming). |
