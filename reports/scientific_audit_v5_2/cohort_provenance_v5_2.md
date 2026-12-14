# ONCO-ADAPT V5.2 Gate G1 — Full Historical Patient Crosswalk & Honest Cohort Provenance

**Gate Status:** `PASS_PROVENANCE` (Issues `V52-A01`, `V52-A02` resolved with exact verified counts; zero training contamination found; unsupported *"355 brand-new never-viewed patients"* claim formally withdrawn).

## 1. Verified Cross-Project Provenance Table (`N = 655` Evaluated Patients)
| V5.1 Evaluated Cohort | N | Reference Target | Used in Backbone Train (`S4`) or Selector/Cal? | Previously Seen in V1–V3 (pCR only)? | Strictly Fresh Patient Pre-V5.1 | Brand-New Segmentation Task & Expert STV Mask Pre-V5.1 | Post-V5.1 Status (for V5.2) |
|---|---:|---|---:|---:|---:|---:|---|
| **I-SPY2 Internal Test** | 140 | Tier B Clinical FTV | **0** (`0` overlap w/ train 590, val 140, cal 92) | 140 (V1–V5.0) | 0 | 0 | Already viewed |
| **I-SPY1 External** | 160 | Tier B Clinical FTV | **0** | 160 (V1–V5.0) | 0 | 0 | Already viewed |
| **MAMA-MIA DUKE** | 291 | **Tier A Expert STV** | **0** | **278** in V1–V3 locked NAT (`225` evaluated for pCR; concordance: pCR `278/278`, age `278/278`) | **13** | **291 / 291 (100%)** | Already viewed |
| **MAMA-MIA NACT** | 64 | **Tier A Expert STV** | **0** | **64** in V3 NACT-Pilot (`60` extracted, `4` failed DICOM extract; age concordance `60/60`) | **0** | **64 / 64 (100%)** | Already viewed |
| **Total Unique Evaluated** | **655** | 300 FTV / 355 STV | **0 / 655 (ZERO leakage)** | 642 | **13** | **355 / 355 STV** | **All 655 viewed** |

## 2. Exact Claim Corrections Mandatory for V5.2 Manuscript & README
1. **Withdrawn phrase:** *"355 brand-new never-viewed confirmatory patients"*.
2. **Verified accurate replacement:** *"355 previously unaccessed MAMA-MIA Expert Radiologist STV segmentation exams (DUKE `N=291`, NACT `N=64`; zero overlap with segmentation training `N=570`, dev `N=140`, or calibration `N=92`), comprising 13 strictly new DUKE patients plus 342 source-collection patients (278 DUKE, 64 NACT) whose earlier TCIA images had been accessed only in separate historical pCR benchmarks (V1–V3) without ever accessing segmentation masks or tuning segmentation/correction parameters."*
3. **Collection vs. Site precision:** Never equate *"4 cohorts"* with *"4 independent clinical sites"* — I-SPY1 and I-SPY2 are multi-center trials, whereas DUKE and NACT-Pilot are single-center source collections, and Tier B FTV vs. Tier A STV are distinct reference targets that are never pooled into a single accuracy average.
