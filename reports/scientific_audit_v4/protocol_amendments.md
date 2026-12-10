# ONCO-ADAPT / PK-STOP V4 — Protocol Amendments Log

- **2026-12-10T07:51:00Z (`v4.0` Initial Protocol Freeze):**
  - Branched `feat/pk-stop-v4-segmentation-risk-utility` from verified V3 baseline commit `d21b4c409dae474419e9f806a68e87156fafa679`.
  - Preserved all V1–V3 reports (`reports/*.json`, `reports/scientific_audit_v3/*`, `configs/protocol_v1.yaml`, `configs/protocol_v3.yaml`) unmodified.
  - Pivoted primary contribution to **End-to-End Automated Early-Only Full-FOV 3D Breast DCE-MRI Lesion Segmentation (`PK-SegStop`) with Coherent Mask-Sample Uncertainty Propagation into OOF-Trained pCR Prediction and Utility-Aware Sequential Conformal Stopping**.
  - Explicitly reclassified ALL four V3 cohorts (`I-SPY2 internal`, `I-SPY1`, `Duke NAT`, `NACT-Pilot`) as `previously_viewed` for pCR; banned `Triad` and `MAMA-MIA` pretrained weights due to patient overlap.
  - Added explicit referral cost `c_ref = 0.35` (with sensitivity `[0.00, 0.20, 0.35, 0.60]`) to prevent zero-coverage conformal utility collapse observed in V3 P4.
  - Scoped Support-Aware Regimen Conditioning & Adaptive ODE-SDE as a conditional secondary track (G5), retained in the main paper only if dev held-regimen and missing-visit evidence supports it.


## Amendment 2026-12-10-A2 (Pre-Training Canonical Grid Resolution Upgrade)
- **Timestamp (UTC):** `2026-12-10T08:20:16Z` (strictly BEFORE any Gate G3 model training or evaluation)
- **Change:** Updated `configs/protocol_v4.yaml` `canonical_full_fov_grid_dhw` from `[48, 96, 96]` to `[48, 128, 128]`.
- **Rationale:** Matches exact extracted canonical grid of `scripts/extract_early_full_fov_v4.py` (`942/942` I-SPY2 full-FOV including `757` unilateral + `185` bilateral axial scans, and `160/172` I-SPY1 unilateral sagittal full-FOV scans), improving in-plane spatial resolution by 1.78x while remaining safely under 2.0 GB VRAM in AMP FP16 (`batch_size=2`) on local RTX 2050 4 GB hardware.
- **Data Isolation Impact:** None; strictly isolated directories (`data/v4_early_only/`, `data/v4_late_authorized/`, `data/v4_references/`) preserved unchanged.
