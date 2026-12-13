# ONCO-ADAPT V5.2 Gate G0 — Verified UTC Chronology & Reference Access Audit (`V52-A03`)

**Finding (`V52-A03` CONFIRMED & CORRECTED):** The V5.1 manuscript wording (*"downloaded strictly after freezing the V5.1 source commit"*) does **not** match the actual UTC timestamps recorded in the repository audit logs. Specifically:

| Event UTC Timestamp | Verified Artifact / Action | Reference Voxel Access? |
|---|---|---|
| `2026-12-12T14:18:48.598999+00:00` | MAMA-MIA download + native affine/header audit + label-free canonical input extraction (`mamamia_geometry_and_overlap_audit.json`) — reads image headers and mask affines ONLY, NOT reference voxel masks for tuning | Header/affine check ONLY (no reference voxels read for training/tuning) |
| `2026-12-12T15:05:06.387316+00:00` | V5.1 selector (`F3_domain_invariant`) fit on I-SPY2 `val (N=140)` & Mondrian conformal calibration on I-SPY2 `cal (N=92)` -> `frozen_v5_1_policy.json` (zero MAMA-MIA access; source commit at fit was `5f17d6a` with dirty V5.1 edits) | None |
| `2026-12-12T22:07:57+07:00` | Clean pre-inference source freeze commit `b4a364a7f9` (`source_tree_dirty_at_freeze: False`) | None |
| `2026-12-13T06:17:18.942911+00:00` | Final V5.1 freeze manifest written immediately prior to frozen inference (`splits/freeze_manifest_v5_1.json`) | None |
| `2026-12-13T06:17:21.488155+00:00` | Frozen bit-packed prediction digests hashed BEFORE native reference join (`frozen_prediction_manifest_v5_1.json`) | None |
| `2026-12-13T07:41:54.237355+00:00` | Native-grid reference evaluation completed across all 4 cohorts (`v5_1_master_results.json`) | YES — final frozen evaluation join AFTER prediction hash |

### Audit Qualification
1. **No MAMA-MIA label leakage occurred during dev/calibration:** `prepare_v5_1_mamamia_and_freeze.py` fit `F3_domain_invariant` exclusively on `I-SPY2 val (N=140)` and calibrated the guard exclusively on `I-SPY2 cal (N=92)`. However, because MAMA-MIA files were already staged locally and their NIfTI headers (`axcodes='LAI'`, requiring anterior–posterior `flip_h=True`) were inspected prior to commit `b4a364a7f9`, the manuscript MUST NOT claim that MAMA-MIA was downloaded after freezing the source commit.
2. **Resume path audit (`infer_and_evaluate_v5_1_frozen.py`):** Per-patient `.npz` checkpoints resumed DUKE cleanly after laptop sleep, and every resulting `*_predictions.parquet` and `*_masks_packed.npz` file matches its recorded SHA-256 in `frozen_prediction_manifest_v5_1.json` (`100%` match verified). In V5.2 we add explicit fail-closed hash/policy-version validation checks on resume caches (`T49`).
3. **Preregistration qualification:** Locally generated SHA-256 digests and Git commit timestamps verify internal artifact identity and file immutability, **not** independent third-party preregistration.
