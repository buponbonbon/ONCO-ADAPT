# ONCO-ADAPT V5.2 (`RECOVER-Guard`) — Scientific-Integrity Consolidation + Pre-Download-Frozen Fresh AMBL Holdout

> **Research Prototype Only — Not for Clinical Use.** Sole author: Tran An Khang (FPT University; ORCID `0009-0004-7530-1104`; `khangtase201860@fpt.edu.vn`).
> **Branch:** `fix/recover-guard-v5-2-scientific-integrity` | **Pre-download freeze commit:** `2d884d0a7279de50aacac397b2107f8921f74fd1`
> **Verdict:** `SCOPE_RESTRICTED_GO_OWNER_REVIEW` | **Fresh holdout:** `CONFIRMED_FRESH_PARTIAL_7OF9` | **External submission:** `NOT_SUBMITTED`

## What V5.2 changed vs V5.1
- Withdrew unsupported claims: "Mondrian" superiority (A3 vs A2 = valid negative), "355 never-viewed patients" (exact crosswalk: 13 fresh DUKE + 342 seen-in-pCR / new-STV, 0 training leakage), "37 strictly dimensionless" (33 + 4 mm/deg).
- Primary policy is now parsimonious unstratified single-draw guard `A2` (q = 0.0887); 10,000-rep patient-cluster bootstrap/permutation everywhere; original V5.1 gate failures recorded.
- Real RTX 2050 standalone latency: p50 1521.1 ms, p95 1960.4 ms, peak VRAM 986.3 MB.
- One-shot frozen evaluation on **BreastDCEDL_AMBL** (Sheba, Israel, CC BY 4.0, N = 63 malignant, never seen), protocol locked before download, 0 retraining / 0 recalibration:
  - Clean A2-B0 **+0.0309** [+0.0052, +0.0652]; stress A2-B0 **+0.0690** [+0.0436, +0.0961]; motion +0.1075; OOD +0.0842
  - A2-B13 **+0.0366** [+0.0192, +0.0558]; patient-any stress harm A2 4.8% vs B7 9.5% (A4 0/63)
  - FAIL (disclosed): A2-B7 stress Dice -0.0149 [-0.0288, -0.0025]; severe-failure reduction 11.2% (< 20% target)
- 133/133 tests pass; independent scratch Dice recompute max diff 0.0.

Reproduce: `python scripts/run_v5_2_g6_fresh_holdout_ambl.py --cleanup-tar` then `python scripts/build_v5_2_bspc_manuscript_and_package.py --package`.
Manuscript: `manuscript/v5_2_bspc/pk_stop_v5_2_bspc.pdf` | Package: `submission_package_v5_2_bspc.zip`

---

# ONCO-ADAPT V5.1 (`RECOVER-Guard+`) — 4-Cohort Fresh Tier A STV Confirmed Release

> **Research Prototype Only — Not FDA/CE Cleared — Not for Clinical Decision-Making or Scan Omission.**  
> **Sole Author:** Tran An Khang (FPT University, Ho Chi Minh City 700000, Vietnam; ORCID `0009-0004-7530-1104`; `khangtase201860@fpt.edu.vn`)  
> **Active V5.1 Branch:** `feat/recover-guard-v5-1-mamamia-confirm` | **Clean Pre-Inference Frozen Commit:** `b4a364a7f9ba3864a2af836a53b27f4057d8ef48` (`dirty: false`)  
> **Target Journal:** *Biomedical Signal Processing and Control* (Elsevier, Hybrid Subscription `$0` APC)  
> **Scientific Verdict:** **`Tier A — GO_BSPC_OWNER_REVIEW`** (Conservative Internal Rubric: **`9.0/10`**) | **External Submission:** **`NOT_SUBMITTED`**

## V5.1 Overview: `RECOVER-Guard+` (Domain-Invariant Selector + Mondrian Action-Stratified Conformal Guard)
**ONCO-ADAPT V5.1 (`RECOVER-Guard+`)** resolves both failure boundaries uncovered in V5.0 (`I-SPY1` missing-timing/spacing `-16.8 sigma` shortcut collapse and overly punitive 7-condition worst-case conformal conservatism) on a strictly frozen V4.1 gain-invariant early-phase 3D U-Net ensemble (`S4`, `0` backbone retraining jobs) and validates in a single frozen pass across **655 patients in four multicenter cohorts**, including **355 brand-new previously unviewed MAMA-MIA (`syn60868042`) patients** evaluated strictly against untouched **Expert Radiologist Tier A Structural Tumor Volume (STV) masks** (**DUKE `N=291`** GE/Siemens 1.5T/3.0T + **NACT `N=64`** sagittal 1.5T):
1. **37-Feature Dimensionless, Winsorized Selector (`F3_domain_invariant`, $|z|\le 3.5$):** Drops all 10 protocol-timing, voxel-spacing, and absolute-volume shortcuts (`T45`/`T46` bit-exact invariance to missing timing and `10x` voxel-spacing shift).
2. **Mondrian Action-Stratified Split-Conformal Harm Guard (`I-SPY2 cal, n=92, alpha_m=0.05`):** Partitions intensity-invariant geometric registration (`R`) from physically non-identifiable intensity-modifying actions (`{G, RG}`, `T22`), uncovering a **`4.3x` risk separation** (`q_geo = 0.0273` vs. `q_int = 0.1167`) with an exact finite-sample union-bound proof (`T47`).
3. **Full Audit Integrity:** All `515/515` external native NIfTI affines (`291` DUKE + `64` NACT + `160` I-SPY1) verified clean, `0/15` pairwise patient overlaps across all 6 splits (`T48`), **`0.0e+00`** independent raw-NIfTI metric recomputation across all **655 patients**, `58/58` historical V1–V4.1 files byte-for-byte unchanged, and **`121/121` automated tests PASS**.

### Headline V5.1 Verified True Native-Grid Results (4 Cohorts, `N = 655`)
| Evaluation Axis | Fresh MAMA-MIA DUKE (`N=291`, Tier A STV) | Fresh MAMA-MIA NACT (`N=64`, Tier A STV) | I-SPY1 External (`N=160`, Tier B FTV) | I-SPY2 Internal (`N=140`, Tier B FTV) |
|---|---:|---:|---:|---:|
| **Clean Unperturbed (`B10 - B0`)** | **`+0.0122 [+0.0016, +0.0239]`** (`p_Holm=0.048`!) | `-0.0055 [-0.0144, +0.0000]` (PASS NI) | **`-0.0014 [-0.0034, +0.0001]`** (V5.0 bug cured!) | `-0.0004 [-0.0021, +0.0011]` (`+0.0024` vs `B*`) |
| **Locked 6-Stress (`B10 - B0`)** | **`+0.0885 [+0.0790, +0.0979]`** (`0.4035 -> 0.4920`) | **`+0.0960 [+0.0762, +0.1170]`** (`0.4608 -> 0.5568`) | **`+0.0600 [+0.0512, +0.0689]`** (`0.4722 -> 0.5322`) | **`+0.0756 [+0.0677, +0.0841]`** (`0.5106 -> 0.5861`) |
| **Vs. Unguarded `B*` (`B7`) Stress** | **`+0.0084 [+0.0028, +0.0144]`** (`p_Holm=0.003`!) | `-0.0002 [-0.0176, +0.0179]` (Parity) | **`+0.0073 [+0.0002, +0.0151]`** (`p_Holm=0.047`!) | `-0.0019 [-0.0066, +0.0026]` (Parity) |
| **Vs. Matched Conformal `B13` Stress** | **`+0.0206 [+0.0138, +0.0278]`** | **`+0.0365 [+0.0188, +0.0552]`** | **`+0.0074 [+0.0018, +0.0134]`** | **`+0.0151 [+0.0094, +0.0210]`** |
| **Motion Subset (`B10 - B0` / vs `B*`)** | `+0.1508` / **`+0.0153`** | `+0.1515` / `+0.0094` | `+0.1092` / **`+0.0191`** | `+0.1341` / **`+0.0151`** |
| **Held-Out 5-OOD (`B10 - B0` / vs `B*`)** | `+0.1215` / **`+0.0128`** | `+0.1340` / `+0.0112` | `+0.1025` / **`+0.0220`** | `+0.1231` / **`+0.0075`** |
| **All-Scan Harm (`>0.02`) & Cov.** | **`4.0%`** (`52.7%` cov) | **`5.2%`** (`52.3%` cov) | **`2.7%`** (`40.7%` cov) | **`2.3%`** (`48.5%` cov) |
| **Severe Failures (`<0.50`) Reduction** | **`-29.3%`** (`321` rec / `16` deg) | **`-32.3%`** (`70` rec / `5` deg) | **`-24.4%`** (`118` rec / `6` deg) | **`-44.7%`** (`159` rec / `2` deg) |

- **Fresh DUKE Multi-Vendor & Field-Strength Subgroups (`4/4` Positive on Clean & Beat `B0`/`B13`/`B*` on Stress):** `GE (n=176)` clean `+0.0076` / stress `0.4870 (+0.0847)`; `Siemens (n=115)` clean `+0.0193` / stress `0.4997 (+0.0942)`; `1.5T (n=136)` clean `+0.0260` / stress `0.4973 (+0.0992)`; `3.0T (n=155)` clean `+0.0001` / stress `0.4873 (+0.0790)`.
- **V5.1 Deliverables:** `configs/protocol_v5_1.yaml`, `splits/freeze_manifest_v5_1.json`, `reports/scientific_audit_v5_1/` (`v5_1_master_results.json`, `independent_recomputation_v5_1.json`, `test_results_v5_1.json`, `final_acceptance_v5_1.json`, `FINAL_OWNER_REVIEW_V5_1.md`), `manuscript/v5_1_bspc/`, and verified `submission_package_v5_1_bspc.zip` (`NOT_SUBMITTED`).

```powershell
# Run full 121-test verification suite (73 historical + 48 V5/V5.1 T01-T48):
$env:CUDA_VISIBLE_DEVICES=""; $env:PYTHONPATH=".;src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Preserved Historical Release: ONCO-ADAPT V5.0 (`RECOVER-Guard`) Retrospective Audit Release

> **Research Prototype Only — Not FDA/CE Cleared — Not for Clinical Decision-Making or Scan Omission.**  
> **Sole Author:** Tran An Khang (FPT University, Ho Chi Minh City 700000, Vietnam; ORCID `0009-0004-7530-1104`; `khangtase201860@fpt.edu.vn`)  
> **Active V5 Branch:** `feat/pk-segstop-v5-recoverability-guard` | **Clean Frozen V5 Source Commit:** `fe79e0f20e18210e9aba49e5f97df8b779f0aa16` (`dirty: false`)  
> **Target Journal:** *Biomedical Signal Processing and Control* (Elsevier, Hybrid Subscription `$0` APC)  
> **Scientific Verdict:** **`Tier B — SCOPE_RESTRICTED_OWNER_REVIEW`** (Provisional Internal Rubric: **`7.5/10`**) | **External Submission:** **`NOT_SUBMITTED`**

## V5 Overview: `RECOVER-Guard` (Zero-Retraining Recoverability-Aware Correction & Split-Conformal Harm Guard)
**ONCO-ADAPT V5 (`RECOVER-Guard`)** pivots away from passive segmentation quality control and inconclusive early-only pCR stopping toward **active, bounded, harm-guarded physical preprocessing correction** on a strictly frozen V4.1 gain-invariant early-phase 3D U-Net ensemble (`S4`, `0` backbone retraining jobs, `0` longitudinal jobs). Given strictly label-free baseline pre-contrast and single early post-contrast breast DCE-MRI volumes `(Y0, Y1)`, `RECOVER-Guard` evaluates four physical candidate actions $\mathcal{A}=\{0, R, G, RG\}$ (`R`: 6-DOF physical-mm enhancement-preserving weighted NGF+Huber rigid registration `±12 mm, ±5°`, weight floor `0.20`; `G`: non-enhancing interior-foreground `P15` relative gain `[0.72, 1.38]`, `log-MAD <= 0.60`; `RG`: sequential `R -> G`), predicts paired native-grid Dice gain via a bounded patient-grouped Ridge selector fit exclusively on `I-SPY2 val (N=140)`, and guards execution via an independently calibrated split-conformal patient-maximum upper harm bound (`I-SPY2 calibration, N=92, alpha=0.10, q=0.1671`).

All 58 historical V1–V4.1 reports/manifests/checkpoints are verified **byte-for-byte unchanged** (`58/58` SHA-256 matched). Both `I-SPY2 internal_test (N=140)` and `I-SPY1 external (N=160; all 160/160 native NIfTI affines verified, max_diff=0.0e+00)` were previously viewed in V4.1 (`NO_FRESH_CONFIRMATORY_COHORT`) and evaluate **Tier B clinical FTV enhancement targets** (not expert radiologist STV masks).

### Headline V5 Verified True Native-Grid Results (Honest Tier B Summary)
| Evaluation Axis | I-SPY2 Internal Test (`N=140`, Prev. Viewed) | I-SPY1 External (`N=160`, Sagittal 1.5T) | Candid Scientific Finding |
|---|---:|---:|---|
| **Clean Unperturbed (`B10 - B0`)** | `+0.0004 [+0.0000, +0.0011]` (`0.7%` exec, `0.0%` harm) | `-0.0647 [-0.0829, -0.0480]` (`58.8%` exec) | **PASS in-domain**; **FAIL external clean** (sagittal 1.5T baseline shift breaks `G` anchor & exchangeability) |
| **Locked 6-Stress (`B10 - B0`)** | `+0.0559 [+0.0469, +0.0651]` (`0.5099 -> 0.5658`) | `+0.0383 [+0.0277, +0.0492]` (`0.4735 -> 0.5118`) | Strong positive stress recovery (`PASS >= +0.04` on I-SPY2) |
| **Motion Subset (`B10 - B0`)** | `+0.0953 [+0.0814, +0.1091]` | `+0.0816 [+0.0659, +0.0972]` | Large motion recovery (`PASS >= +0.05`) |
| **Held-Out 5-OOD Stress (`B10 - B0`)** | `+0.0923 [+0.0797, +0.1050]` | `+0.0524 [+0.0388, +0.0659]` | Generalizes to unseen oblique/combined corruptions |
| **Matched Conformal Ablation (`B10 - B13`)** | `+0.0162 [+0.0095, +0.0230]` | `+0.0321 [+0.0220, +0.0421]` | Action-specific recoverability beats conformal unweighted NGF (`B13`) on both cohorts |
| **Locked Comparator (`B10 - B*` [`B7`])** | `-0.0214 [-0.0268, -0.0161]` (`B*=0.5872`) | `-0.0124 [-0.0203, -0.0043]` (`B*=0.5242`) | **FAIL `>= +0.02`**: simultaneous conformal conservatism (`q=0.1671`, `23.7%` cov) trades mean Dice below unguarded `B*` (unguarded `B9=0.6011` & mixture guard `0.5892` beat `B*`) |
| **Harm Control & Severe Failures (`<0.50`)** | `0.0%` all-row harm `>0.02` · `0.0%` sim. patient harm · **`-33.2%`** failures (`117` rec / `0` deg) | `18.2%` all-row harm `>0.02` · **`-17.7%`** failures (`127` rec / `46` deg) | Exact marginal protection in-domain; breaks down under unadapted external shift |
| **3D Phantom & Compute (RTX 2050 4 GB)** | `R TRE = 0.23 mm` (`92.5%` enh. ret. vs `B2 NMI 0.96 mm`) · `T22` non-identifiability `0.0` | GPU p50 `1257.2 ms` · p95 `1555.6 ms` (`<< 15 s`) · Peak VRAM `1600.0 MB` | `0` backbone retraining jobs; independent raw-NIfTI recomputation `max_abs_diff = 0.00e+00` |

### V5 Artifacts & Exact Reproduction Sequence
- `configs/protocol_v5.yaml` & `splits/freeze_manifest_v5.json` — Prospectively locked V5 protocol, clean pre-inference source commit (`fe79e0f20e`), and artifact SHA-256 digests.
- `src/onco_adapt/{imaging/phase_correction_v5.py,models/racer_v5.py,evaluation/paired_action_metrics_v5.py}` — Bounded physical `R/G/RG` solvers, label-free `F1/F2/F3` selector, split-conformal harm guard, and native-grid paired evaluator.
- `reports/scientific_audit_v5/` — Complete Gate G0–G6 immutable audit trail (`independent_recomputation.json` `0.00e+00`, `test_results.json` `117/117 PASS`, `novelty_rubric.md`, `skeptical_reviewer_report.md`, `final_acceptance.json`, `FINAL_OWNER_REVIEW.md`).
- `manuscript/v5_bspc/` & `submission_package_v5_bspc.zip` — Elsevier BSPC `elsarticle` manuscript (`pk_stop_v5_bspc.pdf`), supplement (`pk_stop_v5_bspc_supplement.pdf`), 3000×1200 px 300 dpi Graphical Abstract, `<=85`-char Highlights, Cover Letter, and CLAIM/TRIPOD+AI/PROBAST+AI checklist (`NOT_SUBMITTED`).

```powershell
# Run full 117-test verification suite (73 historical + 44 V5 T01-T44):
$env:CUDA_VISIBLE_DEVICES=""; $env:PYTHONPATH=".;src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Preserved Historical Release: PK-SegStop (V4.1 Final Consolidated Retrospective Release)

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
