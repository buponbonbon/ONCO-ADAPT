# Cover Letter Draft — Biomedical Signal Processing and Control (Elsevier)

> **Status:** `DRAFT_PENDING_OWNER_CONFIRMATION` | **External Submission Status:** `NOT_SUBMITTED`  
> **Target Journal:** *Biomedical Signal Processing and Control* (Elsevier — Hybrid Subscription Route, **$0 APC**)  
> **Article Type:** Full Length Research Paper (`elsarticle`, Abstract 232 words $\le 250$, 5 Highlights $\le 85$ chars/bullet, 300 dpi Graphical Abstract included)

---

**Date:** December 11, 2026  
**To:** Editors-in-Chief, *Biomedical Signal Processing and Control* (Elsevier)  

Dear Editors-in-Chief,

I am pleased to submit the original research manuscript entitled **"PK-SegStop: Automated Early-Phase Breast DCE-MRI Enhancement-Target Estimation, Unsupervised Segmentation Reliability, and Failure-Mode Audit for Retrospective Response Decisions"** for consideration in *Biomedical Signal Processing and Control*.

### Alignment with the Scope of *Biomedical Signal Processing and Control*
Abbreviated breast dynamic contrast-enhanced MRI (DCE-MRI) restricts image acquisition to pre-contrast ($S_0$) and early post-contrast ($S_1 \le 240$\,s) volumes, yet most automated neoadjuvant chemotherapy (NAC) response pipelines still rely on manual full-exam contours, delayed washout phases, or resampled canonical-grid proxies. Aligned directly with *Biomedical Signal Processing and Control*'s focus on quantitative biomedical image/signal processing, robustness analysis, and decision-support reliability, this study presents a strictly leakage-audited retrospective framework and failure-mode investigation (**PK-SegStop V4.1**) across 1,102 baseline ($T_0$) known-cancer NAC studies from public TCIA multicenter collections (I-SPY2 train/val/cal/internal-test $570/140/92/140$; I-SPY1 external $160$):

1. **Gain-Invariant Early-Phase Representation & 14-Condition Physical Perturbation Audit:** Evaluated on untouched native NIfTI grids (verified $0.0$\,mm affine alignment; canonical-to-native Dice bias $<0.004$) against Tier B clinical FTV-like enhancement references, our 3-seed gain-invariant 3D U-Net ensemble (S4) surpasses whole-FOV percent-enhancement thresholding by $+0.538/+0.478$ native Dice ($0.616/0.575$), matches a 3-seed Z-score ensemble (S2) on clean scans, and exhibits markedly stronger resilience to 8\% additive Gaussian noise ($-0.001$ vs.\ $-0.020$ Dice drop).
2. **Reference-Free Unsupervised Segmentation Quality Control:** Extending recent pre-registered I-SPY2 phase-necessity benchmarking (Kairat et al., *J. Imaging*, Oct 2026, `doi:10.3390/jimaging12110537`) from segmentation ablation alone to operational reliability and downstream clinical response, coherent 3-seed $\times$ MC=3 mask ensembles detect severe native localization failures ($\mathrm{Dice}<0.50$) without ground-truth contours at AUROC $0.909$ (I-SPY2) and $0.871$ (I-SPY1).
3. **Transparent Failure-Mode Discovery Preventing Premature Clinical Scan Omission:** Under strict fixed-epoch OOF training, physically isolated label-free inference (0 label/reference reads), and 73 executable verification checks (`0.0e+00` independent recomputation discrepancy), we quantitatively expose three concrete barriers preventing automated clinical scan omission: (i) 2-voxel inter-phase spatial misregistration drops Dice by $-0.162$; (ii) early-only surgical pCR noninferiority versus full-phase prediction ($-0.02$ margin) is not established on either cohort while baseline clinical models remain competitive; and (iii) bounded segmentation-reliability-conditioned value-of-information conformal stopping (`SRC-VoI`, P9b) fails cross-trial coverage transfer ($7.5\%$ on I-SPY1) and requires break-even referral penalties $c_{\mathrm{ref}}^*\ge 1.15$--$2.33$ to outperform always-abstain under primary proxy costs ($c_{\mathrm{ref}}=0.35$).

### Mandatory Author Declarations *(OWNER_CONFIRMATION_REQUIRED prior to Editorial Manager upload)*
- **Sole Author:** Tran An Khang, FPT University, Ho Chi Minh City 700000, Vietnam (`ORCID: 0009-0004-7530-1104`, `khangtase201860@fpt.edu.vn`).
- **Originality & Dual Submission:** This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal.
- **Subscription Publishing Choice:** Traditional subscription route (**$0 APC**, declining paid Gold Open Access).
- **CRediT, Funding, Competing Interests, Ethics & Generative AI Disclosures:** Included verbatim inside the manuscript in compliance with Elsevier policies; retrospective analysis uses de-identified public TCIA cohorts (`NO_FRESH_CONFIRMATORY_COHORT`; previously viewed exploratory disclosure stated explicitly). Not FDA/CE cleared; research prototype only.

Thank you for considering this manuscript for publication in *Biomedical Signal Processing and Control*.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City, Vietnam  
ORCID: `0009-0004-7530-1104`  
Email: `khangtase201860@fpt.edu.vn`
