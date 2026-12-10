# External Cohort Access History & Governance Log (Gate G0)

**Generated:** 2026-12-10 (Post-Audit V3 Remediation Baseline)  
**Baseline Preserved Commit:** `6e6218d` (pre-submission polish on top of `7be8eba` / `c26c0c0`)  
**Repository:** `https://github.com/buponbonbon/ONCO-ADAPT`

---

## 1. Purpose
Per Scientific Audit Finding `SCI-08`, this document permanently records when each external cohort's outcomes (`label_pcr`) were previously accessed and evaluated during V1/V2 development. **No previously viewed cohort may be re-locked to simulate an untouched one-shot confirmatory holdout after post-audit model or policy modifications.**

---

## 2. Historical Access Chronology (Preserved Immutable Record)

| Cohort | Source | Usable $N$ | First Outcome Evaluation Date (UTC+7) | Script / Report Artifact Preserved | Status for V3 Post-Audit Runs |
|---|---|---:|---|---|---|
| **I-SPY2 + ACRIN-6698** (`T0` & `T0->T1`) | TCIA / BreastDCEDL / HuggingFace mirror | 942 (`T0`); 801 (`T0->T1`) | 2026-12-09 | `reports/g5_real_multimodal_results.json`, `reports/track2_v2_unified_3pillar_results.json` | Development & internal/OOD benchmark cohort (train/val/cal/internal test; SHA-256 locked `b326a97e...`) |
| **I-SPY1 / ACRIN-6657 Baseline (`T0`)** | TCIA / BreastDCEDL | 158 (44 pCR+) | 2026-12-09 | `reports/g5_locked_external_ispy1_final.json`, `reports/g5_conformal_stopping_baselines_and_shift.json` | **PREVIOUSLY VIEWED EXTERNAL COHORT** — V3 reruns labeled explicitly as *post-audit exploratory re-evaluation* |
| **I-SPY1 / ACRIN-6657 Longitudinal (`T1->T2`)** | NCI IDC (`ispy1`) + BreastDCEDL labels | 133 (35 pCR+) | 2026-12-10 | `reports/g5_locked_external_ispy1_longitudinal_final.json` | **PREVIOUSLY VIEWED EXTERNAL COHORT** (overlaps patient pool with I-SPY1 `T0`) — V3 reruns labeled explicitly as *post-audit exploratory re-evaluation* |
| **Duke-Breast-Cancer-MRI NAT (`T0`)** | NCI IDC (`duke_breast_cancer_mri`) + BreastDCEDL labels | 240 (49 pCR+) | 2026-12-10 | `reports/g5_locked_external_duke_final.json` | **PREVIOUSLY VIEWED EXTERNAL COHORT** — V3 reruns labeled explicitly as *post-audit exploratory re-evaluation* |
| **Breast-MRI-NACT-Pilot** *(if verified & lawfully acquired in G1)* | TCIA / NCI IDC (`breast_mri_nact_pilot`) | TBD (G1 audit) | **NEVER EVALUATED** (outcomes locked until Gate G4 freeze) | None yet | **CANDIDATE FRESH UNTOUCHED CONFIRMATORY HOLDOUT** (strictly zero outcome access until G4 SHA-256 freeze manifest is signed!) |

---

## 3. Governance Rules Enforced Going Forward (V3)
1. **Preservation of Prior Record:** All V1/V2 JSON reports in `reports/` and `configs/protocol_v1.yaml` are preserved unmodified. All V3 remediation outputs live under `reports/scientific_audit_v3/` and `configs/protocol_v3.yaml`.
2. **Strict Process Separation (`SCI-08`):**
   - `scripts/train_freeze_v3.py` (Gate G4): accesses **ONLY I-SPY2 development splits** (`train`, `val`, `calibration`), fits all models, scalers, temperature scaling (strictly on `val`), and conformal quantiles (strictly on `calibration`), saves frozen checkpoints/pickles, and writes `splits/freeze_manifest_v3.json` with SHA-256 digests + UTC timestamp.
   - `scripts/infer_frozen_v3.py` (Gate G5a): loads frozen artifacts, verifies every SHA-256 digest against `freeze_manifest_v3.json`, contains **zero optimizer or training code**, never reads `label_pcr`, and writes prediction parquet/JSON files.
   - `scripts/evaluate_predictions_v3.py` (Gate G5b): joins frozen predictions against outcomes and writes immutable evaluation JSONs with full 95% CIs (paired patient bootstrap + Wilson binomial CIs).
3. **Zero External Hyperparameter Tuning:** Every model architecture choice, ablation selection, temperature scaling, conformal quantile, and policy hyperparameter is selected strictly on I-SPY2 `train`/`val`/`calibration`.
