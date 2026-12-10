# ONCO-ADAPT / PK-STOP V4 — Permanent External & Internal Access History

| Cohort | Source / Collection | Previously Viewed Before V4? | Exact Prior Access Timestamp / Version | Allowed V4 Governance Label |
|---|---|---|---|---|
| **I-SPY2 + ACRIN-6698** (`internal_test`, $N=140$/114) | TCIA / BreastDCEDL / IDC v25 | **YES** (V1, V2, V3) | 2026-12-09 to 2026-12-10 (`d21b4c4`) | `previously_viewed_internal` (retained out of training/calibration; historical comparative benchmark) |
| **I-SPY1 / ACRIN-6657** ($N=158$ $T_0$; $N=133$ overlapping long.) | TCIA / BreastDCEDL / IDC v25 | **YES** (V1, V2, V3) | 2026-12-09 to 2026-12-10 (`d21b4c4`) | `previously_viewed_external_exploratory` (NO tuning; NO fresh pCR claim) |
| **Duke-Breast-Cancer-MRI NAT** ($N=240$ $T_0$) | TCIA / BreastDCEDL / IDC v25 | **YES** (V2, V3) | 2026-12-09 to 2026-12-10 (`d21b4c4`) | `previously_viewed_external_exploratory` (NO tuning; NO fresh pCR claim; AIMI QA 12/20 applies strictly to 20 reviewed cases) |
| **Breast-MRI-NACT-Pilot** ($N=59$ labeled, 6 pCR+) | TCIA / IDC v25 | **YES** (Unblinded once in V3 Gate G5b) | 2026-12-10T07:04Z (`d21b4c4`) | `previously_viewed_external_exploratory` (NO longer fresh in V4!) |
| **MAMA-MIA** ($N=1{,}506$) | Scientific Data 2025 / Synapse `syn60868042` | Source patients **OVERLAP** all 4 collections above | Literature audit 2026-12-10 | **NOT a 5th cohort**; pretrained weights **BANNED** (contaminated); annotation source only if lawfully accessible without login bypass |
| **QIN-Breast** (Vanderbilt NAT DCE-MRI, $N=59$ clinical rows) | NCI IDC v25 `qin_breast` | **Outcomes NEVER viewed** (only column names inspected 2026-12-10) | Audited for FOV/phase feasibility in V4 G1 | Candidate untouched external ONLY if pre+early DCE-MRI & pathology endpoint are verified suitable before G7 freeze; otherwise declare `NO_FRESH_CONFIRMATORY_COHORT` |
