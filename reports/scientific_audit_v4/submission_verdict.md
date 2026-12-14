# ONCO-ADAPT V4 Scientific Execution & Submission Verdict

- **Overall Technical Gate Status (G0–G8):** ALL EXECUTION GATES COMPLETED WITH INDEPENDENT VERIFICATION PASS
- **Fresh Confirmatory Cohort Status:** `NO_FRESH_CONFIRMATORY_COHORT` (all previously evaluated pCR cohorts honestly framed as `previously_viewed_exploratory`; QIN-Breast outcomes remain 100% unread)
- **Recommended Submission Framing:** **EXPLORATORY RETROSPECTIVE METHODOLOGICAL STUDY — READY FOR OWNER REVIEW** (targeting IEEE Journal of Biomedical and Health Informatics, 8 pages + Supplement)

## Headline Verified V4 Findings (Zero Fabrication, All Failures Included)
1. **Automated Full-FOV Early-Only Segmentation (`H_Seg`):**
   - I-SPY2 Internal (`N=140`): **S4 Gain-Invariant 3D U-Net Ensemble** achieves mean Dice **`0.612`** (median **`0.639`**, det sens **`99.3%`**, empty rate **`0.7%`**) vs **S0b PE Threshold** (`0.077`, paired Delta `+0.535`, 95% CI `[+0.500, +0.571]`) and **S2 Standard Z-Score 3D U-Net** (`0.613`, Delta `-0.001`) vs **S6 Separately Authorized Full-Phase** (`0.598`).
   - I-SPY1 External Full-FOV (`N=160`): **S4** achieves mean Dice **`0.575`** (median **`0.635`**) vs **S0b** (`0.096`) and **S2** (`0.562`, Delta `+0.013`).
2. **Downstream OOF-Trained Automated pCR Prediction (`H_Pred`):**
   - I-SPY2 Internal: **S5 Automated Early-Only** AUROC **`0.678`** vs **S6 Authorized Full-Phase** **`0.674`** (Delta `+0.004`, 95% CI `[-0.049, +0.057]`), vs **S7 Oracle Reference Ceiling** **`0.665`**.
   - I-SPY1 External: **S5 Early-Only** AUROC **`0.695`** vs **S6 Full-Phase** **`0.714`**.
3. **Risk-Utility Conformal Stopping (`H_Prop`, `c_ref=0.35`, `alpha_FN=0.12`, `alpha_FP=0.15`):**
   - I-SPY2 Internal: **P6** loss=`1.578` (cov=`17.9%`, pop FN=`0.000`, pop FP=`0.105`); **P8 (COINS-Vopt)** loss=`1.636` (cov=`43.6%`); **P2** loss=`1.605`; **P0b Always-Full** loss=`2.164`.
4. **Conditional Longitudinal Track (`G5`):** `PASS_SECONDARY_SUPPORT_AWARE_TRACK`.
5. **End-to-End Resource Profile (RTX 2050 4GB):** Full `S4 (K=9)` pipeline p50 = **`1231.5 ms`**, peak VRAM = **`89.4 MB`** (well inside 180–360 s early-to-late MRI acquisition window; retrospective feasibility only).

## CLAIM / TRIPOD+AI / PROBAST+AI Compliance Summary
- Retrospective design, source/target shift, Tier B clinical FTV supervision vs inference separation, OOF provenance, previously-viewed pCR disclosure, hypothetical cost weights, and non-clinical prototype scope are all explicitly reported.
