# ONCO-ADAPT V4 Reproducibility & Verification Log

- **Generated (UTC):** `2026-12-10T17:14:00.531231+00:00`
- **Git Commit:** `d21b4c409dae474419e9f806a68e87156fafa679`
- **Protocol Hash (`configs/protocol_v4.yaml`):** `994b78aee8fc5e23bfc6129fb36fc29673aad73b92a15dd910f0d21df3d76de7`
- **Freeze Manifest (`splits/freeze_manifest_v4.json`):** `22` SHA-256 digests (`all_verified=True`)
- **Independent Raw Prediction Recomputation Match:** `True` (`{"ispy2_internal_test": {"auroc_abs_diff": 0.0, "brier_abs_diff": 0.0, "n": 140}, "ispy1": {"auroc_abs_diff": 0.0, "brier_abs_diff": 0.0, "n": 160}}`)
- **Early-Only Physical Path Audit (`phase_access_and_perturbation.json`):** `early_store_all_paths_in_early_only=True`
- **V3 Historical Artifacts Untouched (`git diff d21b4c4`):** `True`

## Executed V4 Pipeline Commands
1. `python scripts/extract_early_full_fov_v4.py` -> isolated `data/v4_early_only/`, `data/v4_late_authorized/`, `data/v4_references/`
2. `python -m unittest discover -s tests -v` -> 43/43 tests PASS (27 V3 + 16 V4 covering V4-T01..V4-T35)
3. `python scripts/run_v4_regimen_and_dynamics.py` -> `reports/scientific_audit_v4/regimen_support_and_dynamics.json`
4. `python scripts/train_segmentation_v4.py` -> matched S0b..S6 + 3-fold OOF segmenters
5. `python scripts/train_freeze_v4.py` -> `splits/freeze_manifest_v4.json`
6. `python scripts/infer_frozen_v4.py` -> `artifacts/v4_frozen_predictions/prediction_manifest_v4.json`
7. `python scripts/evaluate_predictions_v4.py` -> 6 immutable Gate G7 JSON reports
8. `python scripts/benchmark_pipeline_v4.py` -> `reports/scientific_audit_v4/compute_latency.json`
9. `python scripts/verify_v4_independent_and_build_audit.py` -> independent checks & Gate G8 audit closure
