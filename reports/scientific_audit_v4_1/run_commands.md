# Exact V4.1 Reproducible Execution Commands (Windows PowerShell 5.1)

```powershell
$env:PYTHONPATH=".;src"; $env:PYTHONUNBUFFERED="1"
# Stage C0: Preflight & label-free input projection
.\.venv\Scripts\python.exe scripts/audit_v4_1_preflight.py
.\.venv\Scripts\python.exe scripts/prepare_v4_1_label_free_inputs.py

# Stage C1: 9 strict fixed-epoch OOF segmentation jobs (target fold 100% excluded)
.\.venv\Scripts\python.exe scripts/train_strict_oof_v4_1.py --fixed-epochs 9 --batch-size 4

# Stage C2: True native-grid evaluation + 14-condition physical perturbation battery
.\.venv\Scripts\python.exe scripts/run_seg_native_and_robustness_v4_1.py

# Stage C3/C4: Strict OOF downstream refit, matched S2, SRC-VoI selection, calibration & freeze
.\.venv\Scripts\python.exe scripts/train_freeze_v4_1.py

# Stage C5: Label-free frozen inference -> read-only eval -> latency -> independent verification
.\.venv\Scripts\python.exe scripts/infer_frozen_v4_1.py
.\.venv\Scripts\python.exe scripts/evaluate_predictions_v4_1.py
.\.venv\Scripts\python.exe scripts/benchmark_pipeline_v4_1.py
.\.venv\Scripts\python.exe scripts/verify_v4_1_and_build_audit.py

# Regression test suite (historical 43 tests + V4.1 30-check suite)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Stage C6: Auto-generate figures/tables & compile 8-page IEEE J-BHI manuscript + supplement
.\.venv\Scripts\python.exe scripts/generate_v4_1_figures_and_tables.py
.\.venv\Scripts\tectonic.exe -o manuscript/v4_1 manuscript/v4_1/pk_stop_v4_1_jbhi.tex
.\.venv\Scripts\tectonic.exe -o manuscript/v4_1 manuscript/v4_1/pk_stop_v4_1_supplement.tex
```
