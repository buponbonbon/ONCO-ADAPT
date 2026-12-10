# Multimodal Data Dictionary & Landmark Availability Contract (G0/G2)

This document defines the strict column semantics, availability landmarks, and leakage rules for the **PK-STOP** multimodal breast cancer pCR study.

## 1. Cohort Registry (Verified Metadata)

| Cohort | Role | Source / License | Subjects | Imaging Scope | Overlap & Quarantine Rules |
|---|---|---|---:|---|---|
| **TCIA I-SPY2 + ACRIN-6698** (`Cohort 1`) | Development (`train` / `val` / `cal` / `internal_test`) | TCIA / **CC BY 4.0** | 719 core (985 combined) | Serial 4D DCE-MRI ($T_0, T_1, T_2, T_3$), clinical, receptor, regimen, surgical pCR | Crosswalk patient IDs & DICOM UIDs between ISPY2 and ACRIN-6698; never double-count patients across splits |
| **TCIA I-SPY1 (ACRIN-6657)** | Locked Primary External Validation | TCIA / **CC BY 3.0** | 222 with imaging | Serial 4D DCE-MRI ($T_1$–$T_4$), clinical, HR/HER2, AC-T regimen, surgical pCR & RFS | Strict lock (`external_lock.json`) until G4 checkpoint hash freeze |
| **TCIA Duke-Breast-Cancer-MRI** | Locked Secondary External (Baseline-Only) | TCIA / **CC BY-NC 4.0** | 922 total (~299 NAT pCR) | Pre-treatment ($T_0$) multi-phase DCE-MRI + clinical + pCR | Baseline landmark (`baseline_T0`) only; non-commercial research attribution required |
| **BreastDCEDL / BreastDCEDL_ISPY2** | Stage-1 Curated Pre-Treatment Resource | Zenodo `10.5281/zenodo.18114231` / **CC BY-NC 4.0** | 982 ISPY2 + ISPY1 + Duke | Standardized NIfTI `pre`, `post_early`, `post_late` + binary 3D tumor masks | Derived from raw TCIA cohorts — NEVER treated as independent external data vs raw TCIA |

## 2. Multimodal Input Schema & Legal Landmark Whitelist

| Modality | Feature / Tensor | Shape / Type | Legal Availability Landmark | Notes |
|---|---|---|---|---|
| **M1: 4D DCE-MRI** | `dce_pre`, `dce_early`, `dce_late` | `[B, T, 3, D, H, W]` float16/32 | Visit-specific (`T0` / `T1` / `T2`) | Transformed into BPE-anchored `PE_early`, `PE_late`, `SER` |
| **M1: 3D Habitat Mask** | `tumor_mask` | `[B, T, 1, D, H, W]` binary | Visit-specific (never future-derived!) | Decomposed into Intratumoral Core, Peritumoral Rim (0–5 mm), and BPE |
| **M2: Clinical/Molecular** | `age` | float (years) | `baseline_T0` | Standardized on `train` split only + missingness indicator |
| **M2: Clinical/Molecular** | `hr_status` (ER/PR positive) | binary `{0, 1}` + mask | `baseline_T0` | Harmonized across I-SPY2, I-SPY1, Duke |
| **M2: Clinical/Molecular** | `her2_status` | binary `{0, 1}` + mask | `baseline_T0` | Harmonized across cohorts |
| **M2: Clinical/Molecular** | `baseline_longest_diameter`, `baseline_ftv` | float + mask | `baseline_T0` | Computed strictly from $T_0$ MRI |
| **M2: Clinical/Molecular** | `early_ftv`, `early_ftv_pct_change` | float + mask | `early_T1` | Strictly prohibited at `baseline_T0` |
| **M3: Mechanistic Drug** | `u_mech` (`taxane`, `anthracycline`, `platinum`, `anti_her2`, `immunotherapy`, `targeted_kinase`) | `[B, T, 6]` binary | Active interval $\le$ landmark | Replaces trial-specific arm IDs for cross-trial transfer |
| **M3: Continuous Time** | `visit_times` ($\Delta t$ days / 100) | `[B, T]` float | Observed visit timestamp | Drives continuous Neural SDE drift and diffusion |

## 3. Strictly Forbidden Input Columns (Automatic Leakage Rejection)

Any presence of the following columns in model input tensors raises `ValueError` via `assert_no_future_features()`:
`pcr`, `label_pcr`, `rcb`, `rcb_class`, `surgery_pathology`, `rfs_days`, `rfs_event`, `post_surgery_treatment`, `t4_volume`, `t3_pre_surgery_ftv`.
