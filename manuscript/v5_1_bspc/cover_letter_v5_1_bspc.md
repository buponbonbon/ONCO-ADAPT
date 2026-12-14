# Cover Letter — *Biomedical Signal Processing and Control* (Elsevier)

**Date:** December 13, 2026  
**To:** Editor-in-Chief, *Biomedical Signal Processing and Control* (Elsevier)  
**From:** Tran An Khang, FPT University, Ho Chi Minh City 700000, Vietnam (`khangtase201860@fpt.edu.vn`, ORCID: `0009-0004-7530-1104`)  
**Submission Route:** Hybrid Subscription (`$0` APC) — **DRAFT ONLY (`NOT_SUBMITTED`, awaiting owner review)**

Dear Editor-in-Chief,

I am pleased to submit the manuscript entitled **“Recoverability-Aware Correction and Mondrian Conformal Harm Guarding for Early-Phase Breast DCE-MRI Segmentation”** for consideration in *Biomedical Signal Processing and Control*.

Automated tumor segmentation from abbreviated early-phase breast DCE-MRI (`pre-contrast` + single early post-contrast phase) degrades severely under inter-phase patient motion and relative contrast-gain drift, whereas indiscriminate test-time preprocessing harms unperturbed clinical exams. While recent work in *Biomedical Signal Processing and Control* (Tsai & Lee, Vol. 130, 111588) and related venues has advanced passive disagreement-guided quality control and failure attribution, passive flagging cannot determine which bounded physical signal correction will repair a frozen segmenter without introducing harm.

In this work, I introduce **RECOVER-Guard+**, a zero-retraining biomedical signal-processing framework integrating three tightly coupled advances:
1. **Bounded Enhancement-Preserving Physical Candidate Family ($\mathcal{A}=\{0, R, G, RG\}$):** Weighted normalized-gradient-field plus Huber 6-DOF rigid registration ($R$, floor $0.20$, phantom `TRE = 0.23 mm`, `92.5%` lesion contrast retention) and non-enhancing $P_{15}$ relative gain ($G$, explicitly audited for non-identifiability via a bit-exact digital counterexample) executed on an untouched frozen 3D U-Net ensemble (`0` backbone retraining jobs).
2. **Dimensionless, Winsorized Domain-Invariant Recoverability Selector (`F3_domain_invariant`, 37 features, $|z|\le 3.5$):** Eliminates all protocol-timing, voxel-spacing, and absolute-volume shortcuts (verified bit-exact invariant to missing timing and `10x` spacing shifts), resolving cross-protocol shortcut failure prior to external confirmation.
3. **Physically Motivated Mondrian Action-Stratified Split-Conformal Harm Guard:** Partitions intensity-invariant geometric registration ($R$) from non-identifiable intensity-modifying actions ($\{G, RG\}$) under an exact union-bound budget ($\alpha_m = \alpha/2 = 0.05$, calibrated independently on I-SPY2 $n=92$), uncovering a `4.3x` physical risk separation ($q_{\mathrm{geo}} = 0.0273$ vs. $q_{\mathrm{int}} = 0.1167$).

Single-pass frozen evaluation across **655 patients in four multicenter cohorts**—including **355 previously unviewed MAMA-MIA patients** scored strictly against untouched **expert radiologist structural tumor volume (STV) masks** (**DUKE $N=291$**, GE/Siemens 1.5T/3.0T; **NACT $N=64$**, sagittal 1.5T) plus retrospective **I-SPY1 ($N=160$)** and **I-SPY2 ($N=140$)**—demonstrates:
- **Real-world clean clinical gain:** On unperturbed MAMA-MIA DUKE hospital MRIs ($N=291$), **RECOVER-Guard+** significantly improves native STV Dice over the frozen backbone by **+0.0122** (`95% CI [+0.0016, +0.0239]`, `p_Holm = 0.048`) while preserving clean accuracy across all four cohorts (curing I-SPY1 clean to `-0.0014`).
- **Strong multi-vendor stress, motion, and OOD recovery:** Improves locked-stress native Dice by **+0.0600 to +0.0960** over $B_0$ (motion **+0.1092 to +0.1515**; held-out OOD **+0.1025 to +0.1340**), significantly outperforms matched conformal unweighted registration ($B_{13}$) in **4/4 cohorts** (`+0.0074` to `+0.0365`), significantly outperforms the unguarded generic-QC gate $B^*$ ($B_7$) on fresh DUKE (`+0.0084` stress, `p_Holm = 0.003`; `+0.0153` motion; `+0.0128` OOD) and I-SPY1 (`+0.0188` clean; `+0.0073` stress; `+0.0220` OOD), and wins across **4/4 DUKE vendor/field subgroups** (GE, Siemens, 1.5T, 3.0T).
- **Controlled harm and severe-failure reduction:** Restricts all-scan harm (`>0.02` Dice drop) to **2.3%–5.2%** (`<< 10%`), cuts severe segmentation failures ($\mathrm{Dice}<0.50$) by **24.4%–44.7%** (`321` recovered vs. `16` degraded on fresh DUKE), and runs at `1.56 s` GPU p95 latency.

All experiments were executed under an immutable clean pre-inference code freeze (`b4a364a7f9`), `515/515` verified external native affines, zero pairwise patient overlap across all six splits, `0.0e+00` independent raw-NIfTI metric recomputation difference across all 655 patients, and `121/121` passing automated verification tests. Remaining honest caveats—including locked-stress parity vs. unguarded $B^*$ on I-SPY2/NACT, marginal exchangeability scope, and `ABSTRACT_ONLY` verification of two paywalled references pending institutional full-text access—are transparently disclosed. This manuscript is original, has not been published elsewhere, is not under consideration by another journal, and declares zero competing interests. Complete code and audit logs are archived at https://github.com/buponbonbon/ONCO-ADAPT.

Thank you for your time and consideration.

Sincerely,  
**Tran An Khang**  
FPT University, Ho Chi Minh City 700000, Vietnam  
Email: khangtase201860@fpt.edu.vn | ORCID: 0009-0004-7530-1104
