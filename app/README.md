# PK-STOP Retrospective Clinical Research Workbench

> **SAFETY DISCLAIMER:** This web application is a **Retrospective Research Prototype** for academic inspection and reproducibility only. It is **NOT** FDA-cleared or CE-marked and must **NOT** be used for prospective clinical decision-making.

## Quickstart (Local Hospital / Research Workstation)

```powershell
# From repository root (ONCO-ADAPT):
& ".\.venv\Scripts\uvicorn.exe" app.pk_stop_server:app --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050` in any modern browser (fully offline/local-first, zero external cloud or CDN dependencies).

## Verified Capabilities
- **Frozen Gate G4 PyTorch Inference:** Loads the exact 3-seed I-SPY2 PK-STOP ensemble (`0.35 MB` FP16/model, `189 ms` 3-seed MC=16 ensemble latency on RTX 2050 laptop GPU) and train-only preprocessors with zero external data leakage.
- **Interactive 4-Panel 3D DCE-MRI & PK-Habitat Slice Viewer:** Renders synced `Pre-Contrast T1`, `Early Post-Contrast`, `PK-Habitat (Core / 5mm Rim)`, and `BPE-Anchored PE Map` slices.
- **Live Multiplicative Scanner-Gain Stress Test ($\gamma \in [0.5\times, 10.0\times]$):** Scales live 3D DCE-MRI tensors on the fly and verifies exact $\gamma$-invariance (`|Δp| = 0.000000` at fixed MC seed).
- **Interactive Asymmetric Conformal Optimal Stopping:** Dynamically updates Lan–DeMets alpha-spending prediction sets $\mathcal{C}(x) \in \{\{0\}, \{1\}, \{0, 1\}\}$ for user-selected $(\alpha_{\text{FN}}, \alpha_{\text{FP}})$ risk budgets.
