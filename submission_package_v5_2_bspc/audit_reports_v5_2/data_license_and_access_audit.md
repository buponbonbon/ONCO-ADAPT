# ONCO-ADAPT V5.2 — Data License, Governance & Redistribution Audit

| Dataset / Source | Repository / Identifier | License / Governance | Local Use Compliance | Git Redistribution Policy |
|---|---|---|---|---|
| **I-SPY2** | TCIA (`10.7937/TCIA.D8Z0-9T85`) | CC BY 4.0 (de-identified retrospective) | Full compliance; no re-identification | Raw NIfTI & `private_*.parquet` excluded via `.gitignore` |
| **I-SPY1 / ACRIN 6657** | TCIA (`10.7937/K9/TCIA.2016.HdHpgJLK`) via BreastDCEDL (`10.1038/s41597-026-06589-6`) | CC BY 4.0 (de-identified retrospective) | Full compliance; no re-identification | Raw NIfTI & `private_*.parquet` excluded via `.gitignore` |
| **MAMA-MIA (DUKE & NACT)** | Synapse `syn60868042` (`10.1038/s41597-025-04707-4`; Duke `10.1038/s41416-018-0185-8`) | Synapse registered research access (CC BY-NC 4.0 / TCIA terms) | Downloaded lawfully with owner's read-only PAT (`.env` deleted); delayed phases `_0002+` physically excluded | Raw NIfTI, expert masks, metadata Excel, & patient-level `.parquet`/`.npz` strictly excluded from Git & ZIP; only de-identified aggregate metrics and 3 representative slice overlays included per CC BY-NC academic use |
| **Ethics / IRB Disclosure** | Retrospective public de-identified imaging | Exemption / secondary analysis of public de-identified datasets | No new human enrollment; do NOT claim institutional IRB approval unless formally obtained | Disclosed transparently in Ethics & Data Availability |
