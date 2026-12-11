# ONCO-ADAPT / PK-SegStop (V4.1 Final Consolidated Retrospective Release)

> **Research Prototype Only — Not FDA/CE Cleared — Not for Clinical Decision-Making or Scan Omission.**  
> **Sole Author:** Tran An Khang (FPT University, Ho Chi Minh City, Vietnam; ORCID `0009-0004-7530-1104`; `khangtase201860@fpt.edu.vn`)  
> **Release Branch:** `fix/pk-stop-v4.1-final-consolidation` | **Frozen V4.1 Source Commit:** `75e78820fedb32cd8b666f7cb558033628e5f35b`  
> **Submission Verdict:** `SCOPE_RESTRICTED_OWNER_REVIEW` (`SCOPE_B_SCOPE_RESTRICTED_RETROSPECTIVE`) | **External Submission:** `NOT_SUBMITTED`

## Overview
**PK-SegStop V4.1** is a strictly leakage-audited, native-grid-verified retrospective methodological study investigating fully automated, full-acquired-FOV, baseline ($T_0$) pre+early-only ($\le 240$\,s) breast DCE-MRI estimation of clinical functional tumor volume (FTV)-like enhancement targets (Quality **Tier B**, not expert structural tumor volume), unsupervised segmentation reliability for failure flagging, strict fixed-epoch out-of-fold (OOF) surgical pathological complete response (pCR) prediction, and bounded segmentation-reliability-conditioned value-of-information (`SRC-VoI`) conformal stopping across 1,102 extracted known-cancer neoadjuvant chemotherapy (NAC) studies from public TCIA collections (`I-SPY2` train/val/cal/internal-test `570/140/92/140`; `I-SPY1` external `160`; both **previously viewed exploratory cohorts**, `NO_FRESH_CONFIRMATORY_COHORT`).

All historical V1–V4 audit reports and freeze manifests (`reports/scientific_audit_v3/`, `reports/scientific_audit_v4/`, `splits/freeze_manifest_v3.json`, `splits/freeze_manifest_v4.json`) are preserved **byte-for-byte unchanged** (`44/44` SHA-256 verified).

## Headline V4.1 Verified Results (Honest Scope B Summary)
| Evaluation Axis | I-SPY2 Internal (`N=140`, Prev. Viewed) | I-SPY1 External (`N=160`, Prev. Viewed) | Scientific Takeaway |
|---|---:|---:|---|
| **Native-Grid Seg: S4 (Gain-Inv 3D)** | Mean `0.616` (Med `0.647`, SD@5mm `0.791`) | Mean `0.575` (Med `0.627`, SD@5mm `0.780`) | True native NIfTI grid (`affine_diff=0.0`); canon–native bias `-0.0038` / `-0.0003` |
| **Native Paired `S4 - S0b` (PE Thresh)** | `+0.538 [+0.502, +0.574]` | `+0.478 [+0.434, +0.521]` | Strong full-FOV automation proof on Tier B FTV |
| **Native Paired `S4 - S2` (Z-Score 3D)** | `-0.002 [-0.010, +0.006]` | `+0.011 [-0.001, +0.025]` | Statistically equivalent internally; no broad scanner-invariance superiority |
| **Unsupervised QC (`Native Dice < 0.50`)** | Disagreement AUROC `0.909` (AUPRC `0.685`) | Entropy AUROC `0.871` (AUPRC `0.704`) | Reliable reference-free localization failure detection |
| **Strict OOF pCR AUROC (`S5` vs `S6`)** | `0.655` vs `0.676` (`Δ=-0.021 [-0.075,+0.034]`) | `0.743` vs `0.734` (`Δ=+0.009 [-0.039,+0.057]`) | **Noninferiority (`CI lower >= -0.02`) NOT MET** on either cohort |
| **Matched pCR Comparators (`Clin` / `S2_Ind`)** | `0.656` (`Clin-LR 0.664`) / `0.664` | `0.725` (`Clin-LR 0.751`) / `0.722` | Clinical context remains highly competitive externally |
| **Stopping Loss @ `c_ref=0.35` (`P9b` vs `P9a`)** | `1.486` (`cov 17.1%, upg 7.1%`) vs `1.584` (`Δ=-0.097 [-0.238,+0.022]`) | `1.498` (`cov 7.5%, upg 83.1%`) vs `1.493` (`Δ=+0.005 [-0.036,+0.041]`) | **Incremental mask-utility NOT established**; Always-Abstain=`1.350` (`c_ref* >= 1.15/2.33`) |
| **Local Runtime (RTX 2050 4GB, Real Context)** | Canon S1 p50 `956 ms` · Native NIfTI→S1 p50 `1343 ms` · Stage-2 `1185 ms` | Peak VRAM `101.6 MB` · CPU canon p50 `2.92 s` | Local retrospective compute only; raw DICOM/PACS **NOT_MEASURED** |

## Repository Layout & Deliverables
- `configs/protocol_v4_1.yaml` — Prospectively locked V4.1 consolidation protocol and compute budget.
- `splits/freeze_manifest_v4_1.json` — Clean frozen source commit (`75e78820fe`, `source_tree_dirty_at_freeze: false`) + 26 SHA-256 artifact digests.
- `reports/scientific_audit_v4_1/` — Complete immutable V4.1 JSON/CSV/MD audit trail (`issue_register.json` R01–R17, `claim_evidence_matrix.csv`, `final_acceptance.json`, `independent_recomputation.json` with `max_abs_diff = 0.0e+00`, `test_results.json` with `73/73` PASS, `FINAL_OWNER_REVIEW.md`, `run_commands.md`).
- `manuscript/v4_1/` — Scope B 8-page IEEE J-BHI LaTeX source, auto-generated tables/macros, verified BibTeX, figures, and compiled `pk_stop_v4_1_jbhi.pdf` & `pk_stop_v4_1_supplement.pdf`.
- `submission_package_v4_1/` & `submission_package_v4_1.zip` — Self-contained permitted submission package (`NOT_SUBMITTED`, awaiting owner review).
- `tests/` — Complete 73-test executable suite (`43` preserved historical V3/V4 tests + `30` new V4.1 checks `V41-T01`–`V41-T30`).

## Reproducibility & Local Data Note
Raw TCIA DCE-MRI volumes (`I-SPY2`, `I-SPY1` via BreastDCEDL) and patient-level `private_*.parquet` files are excluded from Git in accordance with TCIA data-use governance. To run the synthetic + manifest test suite on a fresh clone (or reproduce full local execution once TCIA data are staged per `reports/scientific_audit_v4_1/run_commands.md`):

```powershell
# Install pinned environment (requirements_v4_1_lock.txt) and run full 73-test suite:
$env:PYTHONPATH=".;src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Known Limitations
1. Supervision and native evaluation target **Quality Tier B clinical FTV enhancement masks**, not expert structural tumor volume (STV); gated STV portals (MAMA-MIA Synapse `syn60868042`, TCIA Aspera I-SPY1-SEG) are recorded `BLOCKED_DATA` without authentication bypass.
2. Both I-SPY2 internal (`N=140`) and I-SPY1 (`N=160`) cohorts were previously viewed in V1–V4 (`NO_FRESH_CONFIRMATORY_COHORT`).
3. Inter-phase spatial misregistration (`2`-voxel shift) degrades segmentation Dice by `-0.16`, and conformal coverage degrades under I-SPY2→I-SPY1 domain shift.
4. Archived V4 longitudinal adaptive ODE–SDE experiments remain frozen without retraining (no consistent advantage over TimeGRU; see Supplement Section S4).
