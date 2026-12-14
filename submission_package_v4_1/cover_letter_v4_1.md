# Cover Letter Draft — IEEE Journal of Biomedical and Health Informatics (IEEE J-BHI)

> **Status:** `DRAFT_PENDING_OWNER_CONFIRMATION` | **External Submission Status:** `NOT_SUBMITTED`  
> **Target Journal:** IEEE Journal of Biomedical and Health Informatics (Regular Paper, 8-page double-column limit; official guidelines accessed `2026-12-11` at `https://www.embs.org/jbhi/`).

---

**Date:** December 11, 2026  
**To:** Editor-in-Chief, *IEEE Journal of Biomedical and Health Informatics*  

Dear Editor-in-Chief,

I am pleased to submit the retrospective methodological manuscript entitled **"PK-SegStop: Automated Early-Phase Breast DCE-MRI Enhancement-Target Estimation and Segmentation Reliability for Retrospective Response-Prediction Decisions"** for consideration as a Regular Paper in *IEEE Journal of Biomedical and Health Informatics*.

### Scope and Specific Methodological Contribution
Abbreviated early-phase breast DCE-MRI protocols ($S_0$ pre-contrast + $S_1$ early post-contrast $\le 240$\,s) offer substantial scan-time efficiency, yet automated neoadjuvant chemotherapy (NAC) response pipelines frequently rely on full-exam manual tumor contours, delayed washout phases, or canonical-grid proxies. This manuscript presents a strictly leakage-audited retrospective consolidation (**PK-SegStop V4.1**) across 1,102 extracted known-cancer NAC cases from public TCIA collections (I-SPY2 train/val/cal/internal-test $570/140/92/140$; I-SPY1 external $160$) featuring:

1. **Physically isolated early-only full-FOV estimation verified on true native NIfTI grids** against untouched Tier B clinical FTV-like enhancement references (mean native Dice $0.616$ internal and $0.575$ external vs.\ $0.078/0.097$ for whole-FOV percent-enhancement thresholding; canonical-to-native bias $<0.004$), paired with a 14-condition raw-array physical perturbation stress battery against a matched 3-seed Z-score 3D ensemble (S2).
2. **Unsupervised segmentation reliability and failure flagging** without ground-truth masks (ensemble disagreement and entropy detect native $\mathrm{Dice}<0.50$ failures at AUROC $0.909$ on I-SPY2 and $0.871$ on I-SPY1), directly extending recent pre-registered I-SPY2 phase-ablation work (Kairat et al., *J. Imaging*, Oct 2026, `doi:10.3390/jimaging12110537`) from segmentation phase necessity alone to segmentation reliability, coherent LTV uncertainty propagation, downstream surgical pCR modeling, risk–utility stopping, and cross-trial I-SPY1 validation.
3. **Transparent reporting of negative/unestablished downstream hypotheses under strict fixed-epoch OOF validation**: early-vs-full pCR noninferiority under a $-0.02$ AUROC margin is **not established** on either cohort, baseline clinical/regimen models remain competitive externally, and a bounded segmentation-reliability-conditioned value-of-information (SRC-VoI, P9b) conformal stopping policy does **not** establish consistent incremental utility over matched predictor-only VoI (P9a) or always-abstain under primary proxy costs ($c_{\mathrm{ref}}=0.35$; analytical break-even $c_{\mathrm{ref}}^*\ge 1.15$).

### Governance, Originality, and Mandatory Declarations *(OWNER_CONFIRMATION_REQUIRED prior to upload)*
- **Sole Author:** Tran An Khang, FPT University, Ho Chi Minh City 700000, Vietnam (`ORCID: 0009-0004-7530-1104`, `khangtase201860@fpt.edu.vn`). *(Owner to confirm affiliation & CRediT sole-author attestation.)*
- **Originality & Dual Submission:** This manuscript is original, has not been published elsewhere, and is not under simultaneous consideration by another journal.
- **Ethics & Data Availability:** Retrospective analysis of de-identified public TCIA collections (I-SPY2, I-SPY1) conducted under TCIA data-use terms; both evaluation cohorts were previously viewed during iterative development (`NO_FRESH_CONFIRMATORY_COHORT`). No protected health information is redistributed.
- **Funding & Conflicts of Interest:** None declared (unfunded academic research). *(Owner to confirm before upload.)*
- **AI Assistance Disclosure:** Large-language-model coding and editing tools assisted with software verification, audit automation, and LaTeX formatting; the sole author takes full responsibility for scientific design, validation, and accuracy. *(Owner to confirm before upload.)*
- **Non-Clinical Disclaimer:** This software is a retrospective research prototype only (not FDA/CE cleared; not validated for clinical scan omission or treatment decisions).

Thank you for your time and consideration.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City, Vietnam  
ORCID: `0009-0004-7530-1104`  
Email: `khangtase201860@fpt.edu.vn`
