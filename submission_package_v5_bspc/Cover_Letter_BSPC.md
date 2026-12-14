# Cover Letter — *Biomedical Signal Processing and Control* (Elsevier)

**Date:** December 12, 2026  
**To:** Editor-in-Chief, *Biomedical Signal Processing and Control* (Elsevier)  
**From:** Tran An Khang, FPT University, Ho Chi Minh City 700000, Vietnam (`khangtase201860@fpt.edu.vn`, ORCID: `0009-0004-7530-1104`)  
**Submission Route:** Hybrid Subscription (`$0` APC) — **DRAFT ONLY (`NOT_SUBMITTED`, awaiting owner review)**

Dear Editor-in-Chief,

I am pleased to submit the manuscript entitled **“Recoverability-Aware and Harm-Guarded Correction of Early-Phase Breast DCE-MRI Enhancement-Target Segmentation”** for consideration in *Biomedical Signal Processing and Control*.

Automated tumor segmentation from abbreviated early-phase breast DCE-MRI (`pre-contrast` + single early post-contrast phase) is highly vulnerable to inter-phase motion and relative contrast-gain drift, yet indiscriminate test-time preprocessing can degrade unperturbed scans. While recent work in *Biomedical Signal Processing and Control* (Tsai & Lee, Vol. 130, 111588) and related venues has advanced passive disagreement-guided quality control and failure attribution, passive flagging cannot determine which low-cost signal-level correction will improve a frozen segmenter without introducing harm.

In this work, I introduce **RECOVER-Guard**, a zero-retraining biomedical signal-processing framework combining: (i) a bounded physical candidate family $\mathcal{A}=\{0, R, G, RG\}$ built from enhancement-preserving weighted normalized-gradient-field rigid registration ($R$) and non-enhancing-tissue relative gain correction ($G$, explicitly audited for non-identifiability via a digital counterexample), (ii) a patient-grouped Ridge selector predicting paired native-grid Dice gain $\Delta_a = \mathrm{Dice}_a - \mathrm{Dice}_0$ from strictly label-free descriptors, and (iii) an exchangeability-qualified split-conformal harm guard calibrated on an independent cohort ($N=92$).

To ensure rigorous transparency and avoid selective reporting, the manuscript reports both positive in-domain findings and clear empirical failure boundaries:
1. On **I-SPY2 internal test** ($N=140$, true native-grid evaluation with zero backbone retraining), **RECOVER-Guard** improves locked 6-condition stress Dice by **+0.0559** (`95% CI [+0.0469, +0.0651]`; motion **+0.0953**; held-out OOD **+0.0923**), outperforms matched conformal unweighted registration ($B_{13}$) by **+0.0162** (`[+0.0095, +0.0230]`), preserves unperturbed clean Dice (**+0.0004**), reduces severe failures ($\mathrm{Dice}<0.50$) by **33.2%**, and achieves **0.00%** simultaneous patient-level harm at `1.56 s` GPU p95 latency.
2. We candidly report two scope-restricting boundaries: conservative simultaneous patient-max guarding ($q=0.1671$) trades mean stress Dice below the unguarded generic-QC gate $B^*$ ($B_7$, $\Delta = -0.0214$, whereas unguarded $B_9$ and single-draw mixture guarding surpass $B^*$), and unadapted external transfer to **I-SPY1 sagittal 1.5T** exams ($N=160$, 160/160 native affines verified) exposes clean-scan degradation (`-0.0647`) caused by cross-protocol intensity-ratio shift breaking both gain anchoring and split-conformal exchangeability.

All experiments were executed under an immutable pre-inference code freeze (`fe79e0f20e`), zero unauthorized delayed/reference reads, `0.0e+00` independent raw-NIfTI metric recomputation difference, and 117/117 automated unit and integration tests. This manuscript is original, has not been published elsewhere, is not under consideration by another journal, and declares zero competing interests. Complete code and audit logs are archived at https://github.com/buponbonbon/ONCO-ADAPT.

Thank you for your time and consideration.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City 700000, Vietnam  
Email: khangtase201860@fpt.edu.vn | ORCID: 0009-0004-7530-1104
