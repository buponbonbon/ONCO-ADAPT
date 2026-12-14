# FINAL OWNER REVIEW — ONCO-ADAPT / PK-SegStop V4.1

- **Author:** Tran An Khang (FPT University, Ho Chi Minh City, Vietnam; ORCID `0009-0004-7530-1104`)
- **Frozen Source Commit:** `75e78820fedb32cd8b666f7cb558033628e5f35b` (`dirty=False`)
- **Manuscript Scope Selected:** `SCOPE_B_SCOPE_RESTRICTED_RETROSPECTIVE`
- **Submission Verdict:** **`SCOPE_RESTRICTED_OWNER_REVIEW`** | **External Submission Status:** **`NOT_SUBMITTED`**

## 1. Executive Summary: V4 Baseline vs Corrected V4.1
| Metric / Endpoint | V4 Baseline (I-SPY2 / I-SPY1) | V4.1 Corrected (I-SPY2 / I-SPY1) | Status / Takeaway |
|---|---:|---:|---|
| S4 Segmentation Mean Dice | 0.6122 / 0.5747 (canonical) | 0.6161 / 0.5750 (**true native**) | True native grid verified; canon-native bias -0.0038 / -0.0003 |
| S4 vs S2 Learned Delta (Native) | -0.0005 / +0.0125 (canon) | -0.0019 / +0.0110 | Equivalent internally; modest external diff; no broad invariance claim |
| S4 vs S0b PE Threshold (Native) | +0.5353 / +0.4787 (canon) | +0.5381 / +0.4784 | Strong automation proof on full-FOV Tier B FTV |
| Seg Error Detection (`Dice<0.50`) | 0.913 / 0.873 (canon) | 0.9086 / 0.871 (native) | Reliable automated failure flagging without ground-truth mask |
| pCR AUROC: Clinical Context Only | 0.6573 / 0.7272 | 0.6561 / 0.7252 | Strongest external baseline remains competitive |
| pCR AUROC: S2 Independent Early | *(crossed only: 0.6667/0.7116)* | 0.6643 / 0.7222 | Matched independent S2 OOF pipeline completed (R03) |
| pCR AUROC: S5 Automated Early | 0.6777 / 0.6953 | 0.6552 / 0.7431 | Strict fixed-epoch OOF (R01) |
| pCR AUROC: S6 Automated Full | 0.6742 / 0.7138 | 0.6765 / 0.7341 | Strict NI CI lower >= -0.02 met: I-SPY2=False, I-SPY1=False |
| Policy Loss@0.35: P9b SRC-VoI | *(new in V4.1)* | 1.4864 / 1.4984 (cov 17.1%/7.5%, upg 7.1%/83.1%) | P9b-P9a: -0.0971 / +0.0050; AlwaysAbstain=1.3500 |

## 2. Section 10.1 Single Final Decision Table
| Question | Required Evidence | Decision |
|---|---|---|
| Strict early-only full-FOV data path and no target-reference inference? | `phase_access_audit.json` (0 label/ref reads), `reference_and_phase_audit.json` (942/942 causal delays) | **VERIFIED PASS** |
| Strict OOF selection and matched S2 pipeline? | `oof_provenance_audit.json` (9 fixed-epoch jobs, target fold 100% excluded), `pcr_results.json` (`S2_Independent_OOF_Early`) | **VERIFIED PASS** |
| Segmentation estimate target and native/canonical geometry truthful? | `segmentation_results.json` (140+160 untouched native NIfTIs, affine diff=0.0, Tier B FTV scope) | **VERIFIED PASS (Tier B FTV)** |
| Learned baseline comparison supports new segmentation contribution? | `segmentation_results.json` (`S4-S2` native CI) + `segmentation_robustness.json` (14-cond perturbation) | **EQUIVALENT / NOT SUPERIOR** |
| pCR early-vs-full noninferiority met under original -0.02 margin? | `pcr_results.json` strict CI lower >= -0.02 (I-SPY2=False, I-SPY1=False) | **NOT ESTABLISHED** |
| Mask uncertainty adds downstream utility? | `risk_coverage_cost.json` (`P6-P5` & `P9b-P9a` paired CIs) | **NOT ESTABLISHED (NEGATIVE)** |
| Acquisition avoidance meaningful without inflated referral burden? | `risk_coverage_cost.json` frozen operating points + analytical break-even `c_ref` | **TRADEOFF CHARACTERIZED (NOT CLINICAL SAVINGS)** |
| Clinical-only/no-upgrade/always-refer compared fairly? | `risk_coverage_cost.json` pre/post landmarks, `ClinSelective`, `EarlyNoUpgrade`, `AlwaysAbstain` | **VERIFIED PASS** |
| Classwise conformal validity and scope? | Exact finite-sample rank, union bound under exchangeability, Wilson CIs reported | **VERIFIED PASS (EXCHANGEABILITY QUALIFIED)** |
| Novelty claims verified against closest prior work? | `manuscript/v4_1/` targeted novelty matrix & verified DOIs; COINS misattribution removed | **VERIFIED PASS** |
| Frozen source, artifacts, outcomes and metrics reproducible? | `freeze_manifest_v4_1.json` clean SHA + `independent_recomputation.json` (`max_diff=0.0e+00`) | **VERIFIED PASS (LOCAL DATA ACCESS CAVEAT)** |
| Submission files compile and match evidence? | `manuscript/v4_1/pk_stop_v4_1_jbhi.pdf` (8 pp.) + supplement + `submission_package_v4_1/` | **READY FOR OWNER INSPECTION** |
| Final J-BHI GO or scope-restricted/NO-GO? | `final_acceptance.json` + `submission_verdict.md` | **`SCOPE_RESTRICTED_OWNER_REVIEW`** |

## 3. Concrete Owner Tasks Remaining Before Any External Upload
1. Inspect compiled `manuscript/v4_1/pk_stop_v4_1_jbhi.pdf` (8 pages) and `pk_stop_v4_1_supplement.pdf`.
2. Confirm sole-author identity (`Tran An Khang`, FPT University, HCMC, ORCID `0009-0004-7530-1104`, `khangtase201860@fpt.edu.vn`), funding, COI, ethics/TCIA license wording, and AI-assistance disclosure in `submission_package_v4_1/cover_letter_v4_1.md`.
3. Decide whether to submit this `SCOPE_B_SCOPE_RESTRICTED_RETROSPECTIVE` manuscript to IEEE J-BHI (or an imaging-informatics journal) and, if desired, manually upload via IEEE ScholarOne (`NOT_SUBMITTED` automatically).
4. Authorize `git push origin fix/pk-stop-v4.1-final-consolidation` and PR creation on GitHub if desired.
