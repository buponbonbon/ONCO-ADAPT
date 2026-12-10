# Protocol Amendments Log: `protocol_v1.yaml` $\to$ `protocol_v3.yaml` (Gate G0/G2)

**Original Frozen Protocol (Preserved):** `configs/protocol_v1.yaml`  
**Amended V3 Protocol (Single Source of Truth):** `configs/protocol_v3.yaml` (finalized after G1 audit and frozen at G4)

---

## Summary of Documented Amendments & Scientific Rationale

| Parameter | `protocol_v1.yaml` (Original) | V2 Actual Code (Drift Caught by Audit) | `protocol_v3.yaml` (Corrected Single Source of Truth) | Audit ID & Rationale |
|---|---|---|---|---|
| **3D ROI Shape** | `[32, 64, 64]` | `[24, 48, 48]` | `[24, 48, 48]` | `SCI-17`: VRAM-constrained 4 GB RTX 2050 batching; documented transparently instead of drifting from protocol. |
| **Nominal Conformal Budgets** | `alpha_fn: 0.10`, `alpha_fp: 0.15` | `alpha_fn: 0.12`, `alpha_fp: 0.15`, with Track 1 stage sum `0.05+0.08=0.13` and `0.06+0.10=0.16` (VIOLATION!) | `alpha_fn: 0.12`, `alpha_fp: 0.15`, strictly enforced via `sum(stage_alpha[y]) <= global_alpha[y]` (`0.04 + 0.08 = 0.12`, `0.05 + 0.10 = 0.15` for 2-stage; valid 4-stage partition summing strictly to `<= 0.12 / <= 0.15` for bi-level). | `SCI-03`: Fixes arithmetic over-spend (`0.13 > 0.12`, `0.16 > 0.15`) and logs the post-hoc change from `0.10` to `0.12` (due to finite calibration positive count `n_cal_pos ~ 26–30`, where `alpha_1 = 0.03` makes `ceil((n+1)(1-alpha)) > n`). Not claimed as pre-registered. |
| **Temperature Scaling Split** | Unspecified (fitted on `cal` in V2 scripts) | Fitted on `cal` (same labels as conformal!) | Fitted strictly on `val` split (`calibration` labels strictly untouched until conformal quantile step). | `SCI-06`: Restores standard split-conformal exchangeability between calibration and test scores. |
| **Weighted Conformal Quantile** | Cited Tibshirani (2019) | Used scalar `w_test = max(w_cal)` + included `T1` covariates in `T0` longitudinal P4 | Per-test-point `w(x_test)` mass at $+\infty$ per Tibshirani (2019) Theorem 1; stage-specific covariates ONLY (`T0`-only for Stage 1); explicitly labeled exploratory sensitivity analysis under estimated density ratios. | `SCI-05`: Closes mathematical implementation gap and eliminates future-covariate leakage in P4. |
| **Drug Context (`u_mech`)** | 6 drug classes declared | 3 molecular subtype indicators used as proxy | Determined strictly by G1 official TCIA clinical provenance audit: actual mapped drug classes where verified with missingness masks (Remediation A), OR explicit `Subtype-Conditioned` reframing where regimen data are absent (Remediation B). | `SCI-01`: Eliminates claim–implementation mismatch. |
| **Visit Timing (`delta_t`)** | Irregular continuous time | Hardcoded `[0.0, 0.25]` / `[0.0, 0.5]` | Actual per-patient `delta_t_days` (normalized using train-only scale) where DICOM/IDC dates exist; explicitly audited and ablated vs fixed landmark. | `SCI-02`: Eliminates claim–implementation mismatch. |
| **Stopping Comparator P2** | Named `COINS_EqualSplit_Conformal` | Equal-split `0.06/0.06` & `0.075/0.075` | Renamed `Equal-Split Sequential Conformal` (no claim of faithful COINS reproduction). | `SCI-09`: Accurate scientific attribution. |
| **Proxy Cost Accounting** | `phase_cost=0.15, visit_cost=0.40` | P0 entropy used `1.15/1.55` while policy used up to `2.70` | Single centralized `compute_action_proxy_cost()` oracle used identically across all policies (`P0`–`P4`). | `SCI-13`: Eliminates mismatched cost comparison. |
| **FTV-Delta Baseline Feature** | `early_ftv_pct_change` | Subtracted separately z-scored `T1` and `T0` columns | Compute raw-unit `T1_ftv_log - T0_ftv_log` and `% change` BEFORE train-only scaling. | `SCI-11`: Corrects physical delta scaling distortion. |
| **Seeds** | `[17, 29, 43]` (3 seeds) | 3 seeds Track 1, 5 seeds Track 2 | Explicit per-track seed list (`3` seeds Track 1 3D CNN/SDE; `5` seeds Track 2 longitudinal) with mean $\pm$ SD across seeds and matched single vs ensemble latency reporting. | `SCI-16`, `SCI-17`: Exact code-protocol alignment. |
