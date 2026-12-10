# PK-STOP (`ONCO-ADAPT`)

**PK-STOP: Pharmacokinetic Neural SDEs with Conformal Stopping for Breast Cancer Response Prediction**

**Author:** Tran An Khang (FPT University, Ho Chi Minh City, Vietnam; ORCID: `0009-0004-7530-1104`; `khangtase201860@fpt.edu.vn`)  
**Disclaimer:** *Retrospective research codebase and local prototype only — NOT FDA/CE cleared for clinical decision-making.*

---

## Overview

**PK-STOP** is a lightweight (`184,517` parameters, `0.35 MB` FP16) scanner-invariant multimodal deep learning and decision-theoretic framework predicting pathological complete response (**pCR**) after neoadjuvant therapy (NAT) in breast cancer from three clinically authentic modalities:

1. **4D Volumetric DCE-MRI (`Modality 1`):** Multi-phase (`pre-contrast`, `early post-contrast`, `delayed post-contrast`) 3D breast MRI across visits ($T_0 \to T_1$), decomposed via **Pillar 1** (`BPE-Anchored 3D PK-Habitat`) into representations mathematically invariant to positive multiplicative scanner gain ($\gamma > 0$) across intratumoral core, 5 mm peritumoral vascular rim, and background parenchymal enhancement (BPE) habitats.
2. **Clinical & Molecular Biomarkers (`Modality 2`):** Age, menopausal status, `HR`, `HER2`, molecular subtype, and baseline tumor volume with explicit missingness masks (excluding demographic race shortcuts).
3. **Mechanistic Regimen & Continuous-Time Context (`Modality 3`):** Standardized pharmacological mechanism vectors paired with irregular inter-visit timing $\Delta t$ modeled via **Pillar 2** (`Mechanistic Drift–Kill Latent Neural SDE` with precision-weighted Kalman updates and residual biophysical prior gating).

**Pillar 3 (`Lan–DeMets Alpha-Spending Bi-Level Conformal Optimal Stopping`)** governs both intra-exam (`Abbreviated` vs. `Full SER` DCE-MRI) and inter-visit ($T_0 \to T_1$) stopping under asymmetric missed-pCR ($\alpha_{\mathrm{FN}}$) and false-positive ($\alpha_{\mathrm{FP}}$) safety budgets with mandatory abstention under ambiguity or total missingness.

---

## Verified Real-Data Results ($N = 1{,}340$ Unique Patients, Zero Leakage)

Evaluated across three independent public cohorts (**I-SPY2 / ACRIN-6698** $N=942$ / $801$ longitudinal, **Locked External I-SPY1 / ACRIN-6657** $N=158$ baseline & $N=133$ paired longitudinal $T_1 \to T_2$, and **Locked External Duke-Breast-Cancer-MRI NAT** $N=240$ routine clinical hospital) with SHA-256 split/checkpoint locks and strict pretraining decontamination (Triad excluded due to I-SPY2 pretraining overlap):

| Benchmark Regime | Key Metric | PK-STOP | Matched Comparators |
| :--- | :--- | :---: | :--- |
| **External I-SPY1 $T_0$ ($N=158$)** | AUROC / AUPRC / ECE | **0.762 / 0.531 / 0.034** *(Abbrev MRI)* | Raw 3D CNN `0.736 / 0.475 / 0.062`; Nishizawa-2025 `0.734 / 0.516 / 0.047` |
| **External Longitudinal I-SPY1 $T_1 \to T_2$ ($N=133$)** | AUROC / AUPRC / Brier | **0.786 / 0.568 / 0.158** | Clinical `0.742`; FTV-Delta `0.757`; Raw GRU `0.777 / 0.173` |
| **Cross-Vendor OOD (GE/Philips $\to$ SIEMENS, $N=192$)** | AUROC / Brier / ECE | **0.761 / 0.189 / 0.048** | Clinical `0.709`; Raw GRU `0.738 / 0.119`; FTV-Delta `0.743 / 0.091` |
| **Cross-Field OOD (1.5 T $\to$ 3.0 T, $N=218$)** | AUROC / Brier / ECE | **0.773 / 0.189 / 0.069** | Clinical `0.727`; Raw GRU `0.764 / 0.137`; FTV-Delta `0.781 / 0.124` |
| **3-Cohort Conformal Safety ($\alpha_{\mathrm{FN}}\!\le\!12\%, \alpha_{\mathrm{FP}}\!\le\!15\%$)** | Zero-Shot Pass Rate | **3 / 3 External Cohorts PASS** | P0 Entropy (`0/3`), P1 Naive CP (`0/3`), P2 COINS (`2/3`) |
| **Edge Inference (RTX 2050 4 GB GPU, Batch=1)** | Params / FP16 / p50 / VRAM | **185K / 0.35 MB / 67.3 ms / 14.4 MB** | Nishizawa-2025 `901K / 1.72 MB` (`4.9x` larger) |

---

## Repository Structure

```text
ONCO-ADAPT/
  app/                      # Local-first FastAPI + HTML5 Retrospective Clinical Research Workbench
  configs/                  # Locked study protocol YAML
  docs/                     # Handover, data dictionary, decision log, literature & journal audits
  manuscript/
    main/                   # 8-page IEEE J-BHI LaTeX source, 42 live-DOI-verified refs, compiled PDF
    supplement/             # 3-page Forensic Supplement (Proposition 1 proof, SHA-256, shift audit)
    figures/                # Pure-TikZ Figure 1 + publication vector PDFs (Figures 2, 3, 4, S1)
    cover_letter/           # IEEE J-BHI / EAAI / KBS cover letter & Highlights
  reports/                  # Verified JSON experiment outputs, forensic SHA-256 & live DOI audit logs
  scripts/                  # Reproducible streaming extractors, training, one-shot G5 & benchmark scripts
  splits/                   # SHA-256 split hashes & external lock manifest (patient parquets gitignored)
  src/onco_adapt/           # Core PK-Habitat, Mechanistic Neural SDE, Conformal Stopping & leakage guards
  tests/                    # 11 automated anti-leakage, gain-invariance & conformal coverage unit tests
```

---

## Quickstart & Reproducibility

### 1. Run the 11 Automated Anti-Leakage & Mathematical Invariance Unit Tests
```powershell
python -m unittest discover -s tests -v
```

### 2. Verify All 42 Reference DOIs Live Against `doi.org` + CrossRef / DataCite
```powershell
python scripts/verify_all_references_live.py
```

### 3. Launch the Local-First Retrospective Clinical Research Workbench
*(Requires locally extracted I-SPY2/I-SPY1 `.npz` ROIs and frozen Gate G4 checkpoints)*
```powershell
uvicorn app.pk_stop_server:app --host 127.0.0.1 --port 8050
```
Open `http://127.0.0.1:8050` in any browser to inspect 4-panel 3D PK-Habitat slices, interactive $(\alpha_{\mathrm{FN}}, \alpha_{\mathrm{FP}})$ conformal decisions, and live multiplicative scanner-gain perturbation ($\gamma \in [0.5\times, 10\times]$, exact `0.000000` drift).

---

## Strict Scientific & Privacy Guardrails

- **No Raw Patient Data or Weights Committed:** `/data/`, `/splits/*.parquet`, `/artifacts/`, `*.dcm`, `*.nii.gz`, and `*.pt` remain gitignored.
- **No Pretraining Leakage:** Foundation models pretrained on I-SPY2 (e.g., Triad) are banned as primary backbones.
- **Cryptographic Provenance:** Full 64-character SHA-256 split and checkpoint manifests are recorded in `reports/forensic_provenance_and_shift_audit.json`.
