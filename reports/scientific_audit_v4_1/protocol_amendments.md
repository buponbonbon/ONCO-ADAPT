# V4.1 Consolidation Protocol Amendments

1. **R01 Strict OOF Fix:** Replaced outer-fold validation checkpointing with strict fixed-epoch (9 epochs) cross-fitting across 9 new OOF jobs (`gaininv_early`, `zscore_early`, `authorized_full`) with target fold 100% removed from training/validation loaders.
2. **R03 Independent S2 Pipeline:** Added independent 3-fold `zscore_early` OOF and independent S2 downstream pCR predictor + val temperature; crossed S2->S5 ablation retained explicitly as secondary sensitivity.
3. **R07 Label-Free Inference Inputs:** Projected strictly label-free `data/v4_1_inference_inputs/*.parquet` prior to frozen inference.
4. **R08 True Native-Grid Evaluation:** Inverse-mapped frozen canonical predictions back onto exact native NIfTI reference masks (`tumor_mask.nii.gz` for I-SPY2, `spy1_mask` for I-SPY1) alongside canonical comparison.
5. **R02 / R13 Bounded SRC-VoI (`P9a`/`P9b`) & COINS Renaming:** Renamed V4 `P8` accurately to `DevUtility-AlphaSplit-Entropy`; added one bounded reliability-conditioned Ridge VoI candidate (`P9b` vs matched predictor-only `P9a`), pre/post-early clinical-only landmarks, calibrated clinical selective baseline, early-only no-upgrade conformal, and exact analytical `c_ref` break-even vs Always-Abstain.
