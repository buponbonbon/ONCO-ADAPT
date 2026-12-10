# PK-STOP: Semi-Quantitative DCE-MRI Habitat Neural SDEs with Conformal Stopping for Breast Cancer Response Prediction

**Author:** Tran An Khang (FPT University, Ho Chi Minh City, Vietnam | ORCID: `0009-0004-7530-1104` | `khangtase201860@fpt.edu.vn`)
**Protocol:** V3 Remediated (`configs/protocol_v3.yaml`) | **Automated Audit Suite:** `27/27 PASS` | **Gate G4 Freeze:** `47` SHA-256 verified artifacts (`splits/freeze_manifest_v3.json`)

> **Disclaimer:** Retrospective Research Prototype Only — Not FDA/CE cleared for clinical decision-making.

---

## Overview

**PK-STOP** is a lightweight multimodal breast oncology framework evaluated across **1,400 unique real patients** from four non-overlapping public cohorts (`I-SPY2/ACRIN-6698`, `I-SPY1/ACRIN-6657`, `Duke-Breast-Cancer-MRI NAT`, and fresh untouched `TCIA Breast-MRI-NACT-Pilot`):

1. **Pillar 1 — Local-Background-Anchored Semi-Quantitative 3D Habitats (`src/onco_adapt/data/extract_pk_features.py`, `src/onco_adapt/models/pk_habitat.py`):** Exact 3D anisotropic Euclidean distance shells (Intratumoral Core, 5 mm Peritumoral Rim, 5–12 mm Local Peritumoral Background Proxy) with scale-proportional stabilizers strictly invariant to common positive multiplicative scanner gain ($\gamma > 0$).
2. **Pillar 2 — Continuous-Time Mechanistic Neural SDE with Residual Clinical Prior (`src/onco_adapt/models/mechanistic_sde.py`, `src/onco_adapt/models/pk_stop_v3.py`):** Driven by **100% real NCI IDC v25 randomized treatment arms** (13 I-SPY2 arms mapped to 6 drug classes + explicit mask) and **100% real per-patient DICOM `StudyDate` intervals** ($\Delta t$ median 37.0 d I-SPY2, 19.0 d I-SPY1, 35.0 d NACT-Pilot), enforcing strict $T_0$ causality (`0.000000` drift) and `+52.8%` latent variance widening when $T_1$ is missing without zero-imputation.
3. **Pillar 3 — Unified Alpha-Spending Bi-Level Conformal Stopping (`src/onco_adapt/models/conformal_stopping.py`):** Hard runtime global union-bound enforcement ($\sum_j \alpha_j \le \alpha$), disjoint `val`-only temperature scaling, exact Tibshirani (2019) Theorem 1 pointwise test-weight quantiles, centralized proxy cost oracle across all policies (`P0`–`P4`), dual-estimand reporting (population & decided-only error with Wilson 95% CIs), and explicit abstention sets $\mathcal{C}_{\mathrm{dec}} = \{0,1\}$.

---

## Verified V3 Benchmark Summary (Single Source of Truth: `reports/scientific_audit_v3/`)

### Track 2: Longitudinal Fair Same-Input Matched Ablations ($T_0 \to T_1$, Real Regimens & Real $\Delta t$)
| Regime (Governance Status) | B01 Clinical $T_0$ | B02 FTV-Delta | M1 LogReg | M2 GBDT | M4 Time-GRU | M5 Neural ODE ($\sigma=0$) | **M6 PK-STOP V3 SDE** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **I-SPY2 Internal** ($N=114$, Locked) | 0.600 / 0.213 | 0.689 / 0.194 | **0.740** / 0.185 | 0.719 / 0.188 | 0.729 / 0.184 | 0.709 / 0.190 | **0.732 / 0.183** (#1 AUPRC 0.593) |
| **Vendor OOD SIEMENS** ($N=192$) | 0.717 / 0.209 | 0.751 / 0.193 | 0.751 / 0.200 | 0.735 / 0.202 | **0.756 / 0.191** | 0.754 / 0.192 | **0.754 / 0.191** (AUPRC 0.710) |
| **Field OOD 3.0 T** ($N=218$) | 0.728 / 0.211 | 0.782 / 0.197 | 0.768 / 0.191 | 0.750 / 0.200 | 0.790 / 0.184 | 0.790 / 0.186 | **0.794 / 0.181** (#1 all 4 metrics) |
| **I-SPY1 $T_1\!\to\!T_2$** ($N=133$, Post-Audit, AC/19d) | 0.720 / 0.170 | 0.761 / 0.156 | 0.777 / 0.166 | 0.794 / **0.153** | 0.769 / 0.159 | **0.807** / 0.154 | 0.767 / 0.161 |
| **Fresh NACT-Pilot** ($N=59$, 6 pCR+, One-Shot) | **0.761** / 0.101 | 0.610 / 0.118 | 0.698 / 0.117 | 0.676 / 0.107 | 0.632 / 0.113 | 0.579 / 0.109 | 0.607 / 0.104 ($T_0$-only: **0.758 / 0.095**) |

*(Format: AUROC / Brier score. Full AUPRC, ECE, AURC, and 2,000-replicate paired bootstrap 95% CIs are archived in `reports/scientific_audit_v3/ablation_results.json` and `g5_v3_external_evaluation_results.json`.)*

### Key Conformal Stopping & Audit Findings ($\alpha_{\mathrm{FN}}=12\%$, $\alpha_{\mathrm{FP}}=15\%$)
- **Unified 4-Stage Bi-Level (`T0_ab -> T0_fu -> T1_ab -> T1_fu`):** Exact pointwise-weighted **P4** satisfies both bounds across all 3 I-SPY2/OOD regimes (`Internal` 5.7%/2.5% Acc 83.3%; `SIEMENS` 1.3%/0.9% Acc 86.7%; `3.0 T` 2.5%/5.1% Acc 83.9%).
- **Track 1 Post-Audit Abbreviated Replay (`0.04+0.08` / `0.05+0.10`):** **P3** satisfies both bounds on `I-SPY1 T0` (AUROC 0.765, FN 9.1%, FP 12.3%, 39.2% early stop) and `Duke NAT T0` (AUROC 0.670, FN 8.2%, FP 11.5%, 65.0% safe abstention — where official IDC v25 BAMF AIMI radiologist QA found **12/20 = 60.0%** tumor masks required major edits or were unusable).
- **Honest Non-Exchangeable Shift Limits:** Under unseen AC-era longitudinal shift (`I-SPY1 T1->T2` 19d AC and fresh `NACT-Pilot` 1995–2002 AC), unweighted P3 exceeds 12% FN (25.7% & 1/6=16.7%), whereas exact pointwise-weighted P4 flags severe shift via 95.5%–100% abstention.
- **Matched Edge Latency (RTX 2050 4 GB & CPU, inference-only excl. DICOM/seg):** Track 1 single MC=8 `58.2 ms` (`0.35 MB`) / evaluated 3-seed MC=16 `164.0 ms` (`1.06 MB`, `20.4/32.0 MB` VRAM); Track 2 evaluated 5-seed MC=20 `66.9 ms` CPU / `150.8 ms` GPU (`0.26 MB`).

---

## Reproducing the Audited V3 Pipeline

```powershell
# 1. Run full 27-test scientific audit & anti-leakage verification suite (27/27 PASS)
$env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Run Gate G3 fair same-input dev ablations & 4-stage bi-level conformal (I-SPY2 dev only)
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts\run_v3_dev_ablations.py

# 3. Run Gate G4 strictly dev-only training, val-only temperature calibration, and SHA-256 freeze
$env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\train_freeze_v3.py

# 4. Run Gate G5a strictly inference-only (SHA-256 verified, zero outcome access) & Gate G5b outcome join
$env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\infer_frozen_v3.py
$env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\evaluate_predictions_v3.py

# 5. Launch local-first Retrospective Clinical Research Workbench (FastAPI + HTML5)
.\.venv\Scripts\uvicorn.exe app.pk_stop_server:app --host 127.0.0.1 --port 8088
```

## Audit Trail & Manuscript Files
- Manuscript & Supplement: [`manuscript/main/pk_stop_jbhi.pdf`](manuscript/main/pk_stop_jbhi.pdf), [`manuscript/supplement/supplement.pdf`](manuscript/supplement/supplement.pdf), [`manuscript/figures/graphical_abstract.png`](manuscript/figures/graphical_abstract.png)
- V3 Scientific Audit Closure Artifacts: [`reports/scientific_audit_v3/issue_register.json`](reports/scientific_audit_v3/issue_register.json), [`claim_evidence_matrix.csv`](reports/scientific_audit_v3/claim_evidence_matrix.csv), [`external_access_history.md`](reports/scientific_audit_v3/external_access_history.md), [`protocol_amendments.md`](reports/scientific_audit_v3/protocol_amendments.md), [`reproducibility_log.md`](reports/scientific_audit_v3/reproducibility_log.md)
