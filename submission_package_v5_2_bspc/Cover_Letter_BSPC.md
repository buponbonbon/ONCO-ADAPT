# Cover Letter — *Biomedical Signal Processing and Control* (Elsevier)

**Date:** December 13, 2026  
**To:** Editor-in-Chief, *Biomedical Signal Processing and Control* (Elsevier)  
**From:** Tran An Khang, FPT University, Ho Chi Minh City 700000, Vietnam (`khangtase201860@fpt.edu.vn`, ORCID: `0009-0004-7530-1104`)  
**Submission Route:** Hybrid Subscription (`$0` APC) — **DRAFT ONLY (`NOT_SUBMITTED`, awaiting owner review)**

Dear Editor-in-Chief,

I am pleased to submit the manuscript entitled **“Recoverability-Aware Selective Correction and Split-Conformal Harm Guarding for Early-Phase Breast DCE-MRI Segmentation”** for consideration in *Biomedical Signal Processing and Control*.

Automated tumor segmentation from abbreviated early-phase breast DCE-MRI (`pre-contrast` + single early post-contrast phase) degrades substantially under inter-phase patient motion and relative contrast-gain mismatch, whereas indiscriminate preprocessing harms unperturbed scans. While recent work in *Biomedical Signal Processing and Control* (Tsai & Lee, Vol. 130, 111588) and related venues has advanced passive quality control and failure attribution, passive flagging cannot determine which bounded physical signal repair will improve a frozen segmenter without introducing harm.

In this work, I present and rigorously audit a zero-retraining biomedical signal-processing pipeline combining: (i) bounded physical candidate actions $\mathcal{A}=\{0, R, G, RG\}$ built from enhancement-preserving weighted NGF+Huber 6-DOF rigid registration ($R$) and non-enhancing $P_{15}$ relative gain ($G$, explicitly audited for gain–enhancement non-identifiability) on a strictly frozen 3D U-Net ensemble (`0` backbone retraining jobs), (ii) a 37-feature metadata-pruned, Winsorized ($|z|\le 3.5$) paired-gain Ridge selector eliminating ten timing, voxel-spacing, and volume shortcuts, and (iii) split-conformal non-harm fallback guarding (`I-SPY2 cal`, $n=92$, $\alpha=0.10$), where controlled matched-guard ablations ($A_0$--$A_{14}$) establish parsimonious unstratified single-draw guarding ($A_2$, $q=0.0887$) as primary over action-stratified guarding ($A_3$, transparently reported as a valid negative increment).

To ensure maximal statistical and provenance rigor, all repeated-measure evaluations use 10,000-replicate whole-patient cluster bootstrapping and exact patient sign-flip permutations (reporting both row-level and patient-any harm explicitly), and we complement four fully crosswalked retrospective multicenter cohorts (`N=655`: I-SPY2, I-SPY1, MAMA-MIA DUKE/NACT; zero training contamination) with a **strictly pre-download-frozen, one-shot external evaluation** on a completely unseen international malignant cohort (**BreastDCEDL_AMBL**, Sheba Medical Center, Israel, `CC BY 4.0`, locked commit `2d884d0` prior to download). Across cohorts, the framework preserves unperturbed accuracy, delivers robust stress/motion/OOD Dice recovery, outperforms matched conformal unweighted registration ($B_{13}$) across cohorts, cuts unguarded generic-QC ($B_7$) patient-any stress harm 2--3.5$\times$ and clean harm 4--9$\times$, and runs in ~1.96 s measured standalone p95 latency on a 4 GB laptop GPU with 133/133 passing verification tests and `0.0e+00` independent from-scratch recomputation error.

This manuscript is original, has not been published elsewhere, is not under consideration by another journal, declares zero competing interests, and transparently documents all limitations and negative ablations. Complete code and audit artifacts are archived at https://github.com/buponbonbon/ONCO-ADAPT.

Thank you for your time and consideration.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City 700000, Vietnam  
Email: khangtase201860@fpt.edu.vn | ORCID: 0009-0004-7530-1104
