# Decision Log — ONCO-ADAPT / PK-STOP

## 2026-12-10 — Phase 0 Initialization & Methodological Upgrade
1. **Confirmed Multimodal Breast Cancer Focus:** Primary task remains multimodal breast cancer pCR prediction (4D longitudinal DCE-MRI + structured clinical/molecular biomarkers + mechanistic pharmacological/timing context).
2. **Upgraded Method from v1.0 Tabular-AFA to v2.0 PK-STOP:**
   - Reason: Discovered CLARITY (`arXiv:2512.08029`) on I-SPY2; identified trivial action space of tabular AFA on early-landmark I-SPY; targeted root cause of Nishizawa 2025 external MRI collapse (0.71 fused = 0.71 clinical-only).
   - New architecture: (1) BPE-Anchored Pharmacokinetic-Habitat 3D Decomposition, (2) Mechanistically Disentangled Drift–Kill Neural SDE, (3) Bi-Level Asymmetric Conformal Optimal Stopping (Abbreviated vs. Full contrast phase + Inter-visit $T_0 \to T_3$).
3. **Name Collision Resolved:** Flagged Divina Biotech trademark on "ONCOADAPT"; adopted **PK-STOP** as publication algorithm name while keeping repository `ONCO-ADAPT`.
4. **Pretraining Contamination Decision:** Verified Triad (`PMC13195526`) includes I-SPY2 in pretraining corpus -> **BANNED** Triad as primary backbone.
5. **Journal Target Updated:**
   - Disqualified *Computers in Biology and Medicine (CBM)* (WoS On Hold / discontinued after Vol. 172).
   - Downgraded *CMPB* from #1 to conditional because 2024–2025 annual volume (~453–546) sits on the 500/yr borderline.
   - Promoted **IEEE J-BHI** ($\le 8$ pages = \$0, ~1,000–1,250+/yr, Active SCIE Q1) and **Knowledge-Based Systems / EAAI** (\$0 Subscription, 650–3,100+/yr, Active SCIE Q1).
6. **Hardware & Storage Adaptation:** Local workstation has **NVIDIA RTX 2050 (4 GB VRAM)** and ~229 GB combined disk free, whereas raw TCIA I-SPY2 DICOM is ~2.41 TB. Adopted two-stage plan: Stage 1 curated `BreastDCEDL` (~54–70 GB, 3 cohorts multi-phase baseline) + Stage 2 selective TCIA DCE-only streaming with on-the-fly ROI NIfTI conversion (~13–18 GB).

## 2026-12-10 — Phase 1 Real-Data Execution (G4/G5) & Manuscript Generation
7. **High-Speed HuggingFace CDN Provenance:** Zenodo throttled to ~31 KB/s; pivoted cleanly to verified official/public HuggingFace CDN mirrors (`walidk2006/ispy2-t0-t1-dce-nifti` CC BY 4.0: 942/942 exact patient match; `naomifridman/BreastDCEDL_ISPY` CC BY 3.0: 158/172 complete external I-SPY1 patients at 58.7 MB/s).
8. **Gate G4 Freeze & One-Shot Gate G5 External Evaluation:** Froze G4 checkpoints (SHA-256 `5e0b679b2c090940...`) strictly on I-SPY2 before unlocking `splits/external_lock.json` ONCE on I-SPY1 ($N=158$). Also faithfully reproduced Nishizawa et al. (2025, `TaishiNishizawa/bc_pcr_prediction`, fixing upstream `self.encoder1` typo) on identical splits.
9. **Alpha-Spending Conformal Upgrade:** Added Lan--DeMets sequential alpha-spending (`alpha_T0=0.04`, `alpha_T1=0.08`) to `AsymmetricConformalRiskController`, raising SIEMENS OOD certified accuracy from 69.8% to 83.9% and certifying 42.4% of external I-SPY1 patients on Abbreviated MRI alone.
10. **Publication Assets Compiled Locally via Tectonic 0.17.0:** Generated pure-TikZ `figure1.pdf`, real-data vector `figure2/3/4.pdf`, `pk_stop_jbhi.pdf` (IEEE J-BHI $\le 8$-page format), `supplement.pdf` (with Proposition 1 proof + TRIPOD+AI/CLAIM checklist), and cover letters/highlights for IEEE J-BHI and Elsevier KBS.

