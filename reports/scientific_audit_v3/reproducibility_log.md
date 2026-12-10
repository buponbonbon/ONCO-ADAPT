# PK-STOP V3 Scientific Remediation Reproducibility Log

- **Generated (UTC):** `2026-12-10T07:07:14.390993+00:00`
- **Protocol Single Source of Truth:** `configs/protocol_v3.yaml` (SHA-256: `cbf84365e9f86b3dabd21312b70c811a392b853127f199390b5ccbaa6a727f9c`)
- **Gate G4 Freeze Timestamp (UTC):** `2026-12-10T06:49:39.676805+00:00` (`47` verified SHA-256 artifacts; zero external cohorts accessed)
- **Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM) + CPU, Windows 11, Python `.venv` (PyTorch CUDA, scikit-learn, SciPy, nibabel, pydicom, idc-index v25)
- **Random Seeds:** Track 1 3D ensemble `(17, 29, 43)`; Track 2 longitudinal ensemble `(17, 29, 43, 59, 71)`; paired patient bootstrap `2,000` replicates (`seed=2026`).

## Canonical Reproduction Pipeline (Exact Order)
1. **G1 Clinical Regimen, StudyDate Timing, Radiologist QA, and NIfTI Perturbation Audit:**
   ```powershell
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\build_v3_provenance_and_regimens.py
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\audit_v3_sci07_and_nact.py
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\extract_nact_pilot_blinded_v3.py
   ```
2. **G2 Automated 27-Test Scientific Audit & Invariance Suite (All 27/27 PASS):**
   ```powershell
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
3. **G3 Fair Same-Input Matched Dev Ablations & End-to-End 4-Stage Bi-Level Conformal (I-SPY2 Dev ONLY):**
   ```powershell
   $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe scripts\run_v3_dev_ablations.py
   ```
4. **G4 Strict Dev-Only Model Training, Val-Only Temperature Calibration, and SHA-256 Freeze:**
   ```powershell
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\train_freeze_v3.py
   ```
5. **G5a Strictly Inference-Only Prediction & Conformal Decision Generation (SHA-256 Verified, Zero Labels):**
   ```powershell
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\infer_frozen_v3.py
   ```
6. **G5b Separate Outcome Join & Paired Bootstrap / Dual-Estimand Evaluation (First-Ever Unblinding of NACT-Pilot):**
   ```powershell
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\evaluate_predictions_v3.py
   ```
7. **Matched Edge Latency & VRAM Benchmark (Single vs Evaluated Ensembles):**
   ```powershell
   $env:PYTHONPATH=".;src"; .\.venv\Scripts\python.exe scripts\benchmark_edge_v3_matched.py
   ```
