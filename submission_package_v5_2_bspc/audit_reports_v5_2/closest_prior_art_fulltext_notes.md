# ONCO-ADAPT V5.2 Gate G4 — Closest Prior Art Verification Notes

**Audit Date (UTC):** `2026-12-13T11:00:15.641558+00:00`
**Access Transparency Rule:** Only legally accessible public APIs (PubMed E-utilities, Europe PMC, OpenAlex) were queried; HTTP 403 / anti-bot publisher gates were respected without bypass. Every paper carries its exact verified access level.

## 1. PubMed-Verified Abstracts of Closest Newly Audited Works
### CONReg (2026) — PMID `41814074` (`ABSTRACT_ONLY (PMC PMC9999483 empty)`)
- **Title:** CONReg: Uncertainty-Aware Medical Image Registration Using Conformal Prediction.
- **Venue/Year:** Journal of imaging informatics in medicine (2026)
- **Abstract (excerpt):** Deep learning (DL) has advanced medical image registration, but most models produce only point estimates of dense displacement fields (DDFs) without providing information on model uncertainty, which limits clinical reliability. Uncertainty quantification (UQ) addresses this gap by identifying regions and cases where predictions may be less trustworthy. We present CONReg, a framework that integrates quantile regression with conformal prediction (CP) to provide voxelwise and case-level UQ in registration. A 3D U-Net was trained on publicly available brain and lung datasets to predict DDFs along with lower and upper quantile bounds, yielding pre...

### SicTTA (2026) — PMID `41207141` (`ABSTRACT_VERIFIED_PUBMED`)
- **Title:** SicTTA: Single image continual test time adaptation for medical image segmentation.
- **Venue/Year:** Medical image analysis (2026)
- **Abstract (excerpt):** Test Time Adaptation (TTA) enhances model robustness by adapting to unseen domains during testing. Existing methods typically rely on large batch sizes or pseudo-label generation, which are often impractical in clinical settings where data is limited and subject to continual distribution shifts. Moreover, pseudo-labels can fail to align with the source domain distribution, leading to unreliable results. To address these challenges, we propose SicTTA, a novel approach for single-image continual test time adaptation in medical image segmentation. SicTTA introduces Class Compact Density (CCD) analysis to estimate uncertainty and select Source-Fr...

### Norajitra et al. (2027/2026) — PMID `42981922` (`ABSTRACT_VERIFIED_PUBMED`)
- **Title:** Ensemble-based uncertainty enables large-scale 3D segmentation quality control in population imaging.
- **Venue/Year:** Medical image analysis (2027)
- **Abstract (excerpt):** Modern Deep-Learning facilitates automatic segmentation in large imaging studies. To prevent segmentation errors from impacting data analysis, automated quality control (QC) for filtering segmentations and identifying errors (segmentation selection) is essential. QC must be fast and require minimal expert delineations for application to various ROIs in large datasets. Uncertainty quantification methods capable of estimating segmentation error without ground truth offer a promising foundation. However, their implicit error estimation may lack accuracy, making suitability for segmentation selection unclear. Unfortunately, commonly employed eval...

### Karani et al. (2021) — PMID `33341496` (`ABSTRACT_VERIFIED_PUBMED`)
- **Title:** Test-time adaptable neural networks for robust medical image segmentation.
- **Venue/Year:** Medical image analysis (2021)
- **Abstract (excerpt):** Convolutional Neural Networks (CNNs) work very well for supervised learning problems when the training dataset is representative of the variations expected to be encountered at test time. In medical image segmentation, this premise is violated when there is a mismatch between training and test images in terms of their acquisition details, such as the scanner model or the protocol. Remarkable performance degradation of CNNs in this scenario is well documented in the literature. To address this problem, we design the segmentation CNN as a concatenation of two sub-networks: a relatively shallow image normalization CNN, followed by a deep CNN tha...

### MAMA-MIA Challenge (2026) — PMID `42785274` (`ABSTRACT_VERIFIED_PUBMED`)
- **Title:** The MAMA-MIA Challenge: Advancing Generalizability and Fairness in Breast MRI Tumor Segmentation and Treatment Response Prediction.
- **Venue/Year:** IEEE transactions on medical imaging (2026)
- **Abstract (excerpt):** Breast cancer is the most frequently diagnosed malignancy among women worldwide and a leading cause of cancer-related mortality. Dynamic contrast-enhanced magnetic resonance imaging plays a central role in tumor characterization and treatment monitoring, particularly in patients receiving neoadjuvant chemotherapy. However, existing artificial intelligence models for breast magnetic resonance imaging are typically developed and evaluated using heterogeneous datasets, study populations, and assessment protocols, making direct comparison difficult and limiting understanding of model robustness across institutions and clinically relevant patient ...

## 2. Explicit Distinction vs. Closest Works
- **vs. `L01` (Tsai & Lee, BSPC Vol. 130, 111588, closed access `is_oa=False`):** `L01` performs dual-representation breast DCE-MRI segmentation with disagreement-guided passive QC flagging. **What remains unknown without institutional full-text PDF:** whether `L01` includes any post-hoc test-time registration/gain intervention or conformal fallback. **Owner action:** verify `L01` full text via institutional Elsevier subscription prior to submission.
- **vs. `L04` (Krikun & Alkhateeb, EJRAI Vol. 8, 100132, OpenAlex `is_oa=True`):** Confirmed Open Access on ScienceDirect/EJRAI (`S3050577126000630`), though automated Python client received HTTP 403. Abstract/metadata confirm cross-cohort reliability and failure attribution (BPE, temporal/morphological factors) without active test-time physical correction. **Owner action:** open `https://doi.org/10.1016/j.ejrai.2026.100132` in a normal browser for 2-minute final full-text verification.
- **vs. `CONReg` (`10.1007/s10278-026-01878-3`, PMID `41814074`):** CONReg applies conformalized quantile regression to dense displacement fields (DDF) to produce spatial registration uncertainty bounding boxes (UBBx) on brain/lung MRI. By contrast, our method applies split-conformal calibration to **downstream paired segmentation Dice harm** to decide whether to accept or reject a bounded physical preprocessing action (`0, R, G, RG`) on a frozen breast DCE-MRI segmenter.
- **vs. `Karani et al.` (MedIA 2021), `Zhu et al.` (MedIA 2025), `SicTTA` (PMID `41207141`), `Chun et al.` (Med. Phys. 2025):** These TTA/TTO methods update neural network parameters (normalization subnetworks, BN statistics, or mean-teacher weights) at test time. Our framework leaves all 1.42M segmentation weights **100% frozen**, directly resolves 3D physical inter-phase rigid misregistration + relative gain, and enforces finite-sample split-conformal fallback to unmodified identity (`0`).
- **vs. `SPIBB` (Laroche et al., ICML 2019):** Conceptual ancestor for baseline-bootstrapped safe policy improvement under uncertainty; explicitly cited as conceptual inspiration rather than claiming originality of baseline-fallback safety.
