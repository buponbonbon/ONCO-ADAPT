# ONCO-ADAPT V5 Reproducibility & Execution Log

- **Generated UTC:** `2026-12-12T04:08:27.135224+00:00`
- **Active Branch:** `feat/pk-segstop-v5-recoverability-guard`
- **Frozen Source Commit (`freeze_manifest_v5.json`):** `fe79e0f20e18210e9aba49e5f97df8b779f0aa16` (`source_tree_dirty_at_freeze: False`)
- **Current Verification Commit:** `fe79e0f20e18210e9aba49e5f97df8b779f0aa16`
- **Protocol SHA-256 (`configs/protocol_v5.yaml`):** `f9a94d777c51c6bb731d5399771c789f9d000c35c85046aac77cdd4d2baf422c`
- **Frozen Selector SHA-256:** `5280dca680f780acad3580a85b3b042ff3d2fad600e514c8d439891249e8a9cc`
- **Frozen Conformal Guard SHA-256:** `f99bec31eacc92466eafc5685381eaef4dc8e30ded84572a637b58313a02296e`
- **Platform:** Python `3.10.11`, PyTorch `2.5.1+cu121`, GPU `NVIDIA GeForce RTX 2050`
- **Compute Budget Used:** `0` full segmentation backbone retraining jobs; `0` longitudinal ODE/SDE retraining jobs; RECOVER-Guard GPU latency p50 = `1257.2 ms`, p95 = `1555.6 ms`, peak VRAM reserved = `1600.0 MB`.

## Exact Reproduction Sequence
```powershell
$env:PYTHONPATH=".;src"; $env:PYTHONUNBUFFERED="1"
.\.venv\Scripts\python.exe scripts\audit_v5_literature_and_data.py
.\.venv\Scripts\python.exe scripts\prepare_v5_native_early_inputs.py
.\.venv\Scripts\python.exe scripts\run_v5_dev_correction_benchmark.py
.\.venv\Scripts\python.exe scripts\fit_v5_recoverability.py --tag full_140
.\.venv\Scripts\python.exe scripts\calibrate_and_freeze_v5.py --require-clean-source
.\.venv\Scripts\python.exe scripts\infer_frozen_v5.py
.\.venv\Scripts\python.exe scripts\evaluate_frozen_v5.py
.\.venv\Scripts\python.exe scripts\verify_v5_independently.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
