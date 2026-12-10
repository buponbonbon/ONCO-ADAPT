# ONCO-ADAPT / PK-STOP — Canonical V3 Scientific Audit Handover

> **Status:** V3 Full Scientific Remediation Complete (`SCI-01` .. `SCI-17` Closed)  
> **Single Source of Truth:** `configs/protocol_v3.yaml` & `reports/scientific_audit_v3/*.json`  
> **Prior Baseline Archived:** Commit `6e6218d` & `reports/*.json` preserved unmodified.

## Summary of V3 Remediation Outcomes
- **27/27 Automated Unit & Scientific Audit Tests PASS** (`tests/test_leakage_and_invariants.py`, `tests/test_native_pk_invariance.py`, `tests/test_scientific_audit_v3.py`).
- **Real Clinical Data Integration (`SCI-01`, `SCI-02`, `SCI-15`):**
  - 100% real NCI IDC v25 randomized arms in I-SPY2 (`942/942` baseline, `801/801` longitudinal, 13 arms, 6–8 arms per subtype) mapped to 6 drug classes + mask.
  - 100% real per-patient IDC DICOM `StudyDate` intervals: I-SPY2 `37.0 d` (IQR `33–43 d`), I-SPY1 `19.0 d` (IQR `15–24 d`), fresh NACT-Pilot `35.0 d` (IQR `21.75–64.75 d`).
  - Official IDC v25 BAMF AIMI radiologist QA on Duke NAT (`240` cohort): `12/20` (`60.0%`) audited tumor masks rated Major edits (`8/20`) or Unusable (`4/20`).
- **Strict Conformal & Calibration Rigor (`SCI-03` .. `SCI-06`, `SCI-09`, `SCI-13`, `SCI-14`):**
  - Disjoint `val`-only temperature scaling (`calibration` split 100% untouched until conformal quantiles).
  - Hard runtime global union-bound budget enforcement (`sum_j alpha_j <= global_alpha`) across 2-stage (`0.04+0.08=0.12` / `0.05+0.10=0.15`) and unified 4-stage (`0.02+0.03+0.03+0.04=0.12` / `0.025+0.035+0.04+0.05=0.15`) stopping.
  - Exact Tibshirani (2019) Theorem 1 pointwise test-weight conformal quantiles using stage-specific unlabeled covariates only; centralized proxy cost oracle; dual estimands (population & decided-only) + Wilson 95% CIs; `P2` accurately named Equal-Split Sequential Conformal.
- **Governance & Fresh Untouched 4th Cohort (`SCI-08`):**
  - Gate G4 (`scripts/train_freeze_v3.py`) froze 47 SHA-256 digests strictly on I-SPY2 dev (`splits/freeze_manifest_v3.json`, `2026-12-10T06:49:39Z`).
  - Gate G5a (`scripts/infer_frozen_v3.py`, AST-verified zero training/outcome access) verified all 47 digests and produced frozen predictions.
  - Gate G5b (`scripts/evaluate_predictions_v3.py`) evaluated previously viewed `I-SPY1` & `Duke` explicitly as *post-audit exploratory re-evaluation* and performed one-shot post-freeze unblinding on fresh untouched **`TCIA Breast-MRI-NACT-Pilot`** (`N=59` with pathology, `6` pCR+), preserving all negative findings transparently.

See [`reports/scientific_audit_v3/issue_register.json`](../reports/scientific_audit_v3/issue_register.json) and [`reports/scientific_audit_v3/claim_evidence_matrix.csv`](../reports/scientific_audit_v3/claim_evidence_matrix.csv) for exact unrounded figures and per-issue closure verification.
