# ONCO-ADAPT V5.2 Gate G5 — Statistical Power, Precision & Fresh Holdout Plan

**Zero Test Peeking:** All variance parameters below are estimated strictly from **I-SPY2 `val` (`N = 140`)** prior to opening any candidate fresh holdout.

## 1. DEV (`I-SPY2 val`, `N = 140`) Paired Effect Standard Deviations
- Stress paired patient-level SD (`R` vs `B0`): `SD = 0.0336`
- Stress paired patient-level SD (`RG` vs `B0`, conservative upper SD): `SD = 0.0752`
- Clean paired patient-level SD (`R` vs `B0`): `SD = 0.0120`

## 2. Power & Sample Size Table (Two-Sided `alpha = 0.05`, Conservative `SD = 0.0752`)
| Endpoint & Target Effect | Min `N` for 80% Power | Power at `N = 63` (`BreastDCEDL_AMBL` Malignant) | Power at `N = 100` (`Yunnan Breast DCE-MRI`) |
|---|---:|---:|---:|
| Stress recovery `Delta vs B0 >= +0.04` | 28 | **98.8%** | **100.0%** |
| Stress recovery `Delta vs B0 >= +0.06` | 13 | **100.0%** | **100.0%** |
| Incremental utility `Delta vs B13 >= +0.015` (assuming `SD = 0.045`) | 71 | 75.4% | **91.5%** |
| Clean noninferiority `CI_low > -0.02` (true `Delta = 0`, `SD = 0.0120`) | 3 | **100.0%** | **100.0%** |

## 3. Exact Binomial Precision for Patient-Any Harm (`alpha = 0.05`, One-Sided 95% Upper Bound)
- Illustrative `0` harm events: `N = 29` achieves upper bound `9.8% < 10%`; at `N = 63`, `0` events -> `4.6%`, `3` events (`4.8%`) -> `11.8%`, `6` events (`9.5%`) -> `17.9%`.
- At `N = 100`: `0` events -> `3.0%`, `5` events (`5.0%`) -> `10.2%`, `10` events (`10.0%`) -> `16.4%`.
- **Precision Honesty Rule:** If empirical external patient-any harm under `A2`/`A3` is `~10%–17%` (as observed retrospectively on DUKE/I-SPY1), neither `N = 63` nor `N = 100` can *certify* an upper bound `<= 10%` on single-draw guards — whereas **schedule-level patient-max (`A4/A5`, empirical `0.6%–3.1%`)** CAN achieve a certified upper bound `< 10%` if `<= 5/100` or `<= 2/63` patients are harmed! Therefore, our prospective fresh evaluation will lock **ONE frozen policy (`A2`: simpler unstratified single-draw `q=0.0887` already frozen in `frozen_v5_1_policy.json`, with `A3` stratified & `A4` patient-max as prespecified secondary comparators)**, pre-specify exact endpoints BEFORE downloading/inspecting any fresh image/mask, and evaluate strictly ONCE!
