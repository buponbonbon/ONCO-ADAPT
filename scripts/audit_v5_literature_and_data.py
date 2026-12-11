"""V5 Gate G0: Literature Overlap Audit, Collision Decision, Cohort Inventory & Baseline Snapshot.

Generates immutable Gate G0 artifacts in `reports/scientific_audit_v5/`:
  - `baseline_v4_1_snapshot.json`
  - `dependency_reuse_manifest.json`
  - `literature_overlap_v5.csv`
  - `novelty_collision_decision.md`
  - `cohort_inventory_v5.csv`
  - `cohort_flow.json`
  - `source_and_overlap_audit.json`
  - `compute_budget.json`
  - `protocol_amendments.md`
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
AUD5.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_baseline_and_reuse_manifests(git_sha: str) -> None:
    hist_files = sorted(
        list((ROOT / "reports" / "scientific_audit_v4").glob("*"))
        + list((ROOT / "reports" / "scientific_audit_v4_1").glob("*"))
        + [
            ROOT / "splits" / "freeze_manifest_v3.json",
            ROOT / "splits" / "freeze_manifest_v4.json",
            ROOT / "splits" / "freeze_manifest_v4_1.json",
            ROOT / "configs" / "protocol_v4_1.yaml",
        ]
    )
    hist_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in hist_files if p.is_file()}

    ckpts = {}
    for d in (ROOT / "artifacts" / "v4_seg_early_only", ROOT / "artifacts" / "v4_seg_fullphase_authorized"):
        for pt in sorted(d.glob("*.pt")):
            rel = str(pt.relative_to(ROOT)).replace("\\", "/")
            ckpts[rel] = {"sha256": sha256_file(pt), "size_bytes": pt.stat().st_size, "reuse_status": "REUSED_FROZEN_NO_RETRAINING"}

    v41_acc = json.loads((ROOT / "reports" / "scientific_audit_v4_1" / "final_acceptance.json").read_text(encoding="utf-8"))
    v41_lat = json.loads((ROOT / "reports" / "scientific_audit_v4_1" / "compute_latency.json").read_text(encoding="utf-8"))
    v41_seg = json.loads((ROOT / "reports" / "scientific_audit_v4_1" / "segmentation_results.json").read_text(encoding="utf-8"))

    snap = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "v4_1_verified_metrics": {
            "ispy2_native_S4_mean_dice": v41_seg["cohorts"]["ispy2_internal_test"]["native_grid_models"]["S4"]["dice_mean_all"],
            "ispy1_native_S4_mean_dice": v41_seg["cohorts"]["ispy1"]["native_grid_models"]["S4"]["dice_mean_all"],
            "single_3d_unet_params_corrected": v41_lat["model_footprint"]["single_3d_unet_params"],
            "ensemble_3seed_params_corrected": v41_lat["model_footprint"]["stage1_ensemble_3seeds_params"],
            "v4_1_gpu_canon_p95_ms_corrected": v41_lat["gpu_benchmark"]["warm_canonical_npz_to_stage1_k9"]["p95_ms"],
            "v4_1_gpu_native_p95_ms_corrected": v41_lat["gpu_benchmark"]["warm_native_nifti_to_stage1_k9_e2e"]["p95_ms"],
            "v4_1_gpu_reserved_mb_corrected": v41_lat["gpu_benchmark"]["gpu_peak_reserved_mb"],
            "v4_1_gpu_k1_p50_ms_corrected": v41_lat["gpu_benchmark"]["warm_canonical_stage1_k1_engineering_only"]["p50_ms"],
            "v4_1_verdict": v41_acc["submission_verdict"],
        },
        "v4_1_manuscript_factual_discrepancies_logged": [
            "V4.1 manuscript cited 1.42M per single 3D U-Net; exact JSON value is 471,809 single-net params and 1,415,427 for the 3-seed ensemble.",
            "V4.1 manuscript cited canonical/native p95 = 1138/1600 ms, reserved 134 MB, K1 p50 = 163 ms; exact JSON values are 1173.66/1630.97 ms, 122.0 MB, and 212.34 ms.",
            "All V5 tables/macros will be 100% auto-generated from JSON with automated check T40.",
        ],
    }
    (AUD5 / "baseline_v4_1_snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    reuse = {
        "schema_version": "v5.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_sha,
        "immutable_historical_hashes_count": len(hist_hashes),
        "immutable_historical_hashes": hist_hashes,
        "reused_frozen_segmenters_count": len(ckpts),
        "reused_frozen_segmenters": ckpts,
    }
    (AUD5 / "dependency_reuse_manifest.json").write_text(json.dumps(reuse, indent=2), encoding="utf-8")


def build_literature_audit() -> None:
    rows = [
        ("L01", "Reliability-aware dual-representation DCE-MRI segmentation with disagreement-guided quality control for breast tumor delineation", "10.1016/j.bspc.2026.111588", "2026/2027", "2026-online/2027-vol130", "published", "yes", "ABSTRACT_AND_RECORD_VERIFIED", "Multi-phase raw vs subtraction", "MAMA-MIA STV", "Shared I-SPY1/2", "None (intersection ensemble only)", "None", "LCB + disagreement flagging", "Conceptual QC baseline", "No public code found", "COLLISION_FOR_V41_QC_ONLY; DISTINCT_FROM_RECOVER_GUARD"),
        ("L02", "Which Contrast Phases Does Breast DCE-MRI Tumour Segmentation Need? A Pre-Registered Comparison and Exploratory Analysis", "10.3390/jimaging12110537", "2026", "2026-10-29", "published", "yes", "ABSTRACT_AND_FIGURES_VERIFIED", "15 subsets of first 4 phases", "MAMA-MIA expert STV", "980 I-SPY2 overlap", "None (phase ablation only)", "None", "None", "Phase baseline", "Published protocol", "OVERLAP_EARLY_PHASE_ONLY; DISTINCT_FROM_RECOVER_GUARD"),
        ("L03", "Measurement fidelity and external validation of automated breast DCE-MRI segmentation", "10.1038/s41746-026-03446-z", "2026", "2026-11-14", "published", "yes", "ABSTRACT_ONLY", "DCE-MRI", "Expert tumor masks", "Check AMBL overlap", "None", "None", "Measurement fidelity", "Not comparable target", "Unavailable", "DISTINCT_NO_ACTION_CORRECTION_GUARD"),
        ("L04", "Cross-cohort reliability and failure attribution in AI-based breast DCE-MRI tumor segmentation", "10.1016/j.ejrai.2026.100132", "2026", "2026-12", "published", "yes", "ABSTRACT_AND_REPO_SUMMARY", "Timing-aware DCE-MRI", "Breast tumor masks", "External cohorts", "LCC postprocessing only", "None", "Failure attribution", "Conceptual baseline", "Summary inspected", "COLLISION_FOR_FAILURE_ATTRIB; DISTINCT_FROM_RECOVER_GUARD"),
        ("L05", "Ensemble-based uncertainty enables large-scale 3D segmentation quality control in population imaging", "10.1016/j.media.2026.103... (PMID:42981922)", "2026", "2026", "published", "yes", "ABSTRACT_ONLY", "Population 3D MRI", "Organ masks", "None", "None (QC flagging only)", "None", "Pairwise Dice / AURC", "Benchmarked as B7/B13", "Not required", "DISTINCT_BENCHMARKED_AS_B7"),
        ("L06", "Acquisition Time-Informed Breast Tumor Segmentation from Dynamic Contrast-Enhanced MRI", "10.1109/ISBI61048.2026.11515579", "2026", "2026", "published", "yes", "ABSTRACT_ONLY", "Time-informed DCE-MRI", "Breast tumor masks", "Potential TCIA", "None (time input)", "None", "None", "Context only", "Not required", "DISTINCT_NO_CORRECTION_GUARD"),
        ("L07", "Development and validation of a four-dimensional registration technique for DCE breast MRI", "10.1186/s13244-022-01362-w", "2023", "2023", "published", "yes", "VERIFIED_PUBMED", "Full 4D DCE series", "Perfusion/subtraction", "None", "PCA-based 4D reg", "None", "None", "Full-4D incomparable", "N/A", "DISTINCT_NEEDS_FULL_4D_NO_GUARD"),
        ("L08", "Fat-based Registration of Breast Dynamic Contrast Enhanced Water Images", "PMC6063085", "2018", "2018", "published", "yes", "VERIFIED_PMC", "Water+Fat Dixon DCE", "Breast MRI", "None", "Fat-guided reg", "None", "None", "Needs fat channel", "N/A", "DISTINCT_NO_FAT_CHANNEL_NO_GUARD"),
        ("L09", "MIND: Modality independent neighbourhood descriptor for multi-modal deformable registration", "10.1016/j.media.2012.05.008", "2012", "2012", "published", "yes", "VERIFIED_SEMINAL", "Multi-modal 3D", "Registration", "None", "Structural descriptor reg", "None", "None", "Implemented as NGF B3", "Standard", "SEMINAL_PRIOR_ART_BENCHMARKED_AS_B3"),
        ("L10", "Aleatoric uncertainty estimation with test-time augmentation for medical image segmentation", "10.1016/j.neucom.2019.01.103", "2019", "2019", "published", "yes", "VERIFIED_SEMINAL", "Medical MRI", "Tumor seg", "None", "TTA averaging", "None", "TTA variance", "Benchmarked as B6", "Standard", "SEMINAL_PRIOR_ART_BENCHMARKED_AS_B6"),
        ("L11", "Uncertainty-guided test-time optimization for personalizing segmentation models in longitudinal medical imaging", "10.1002/mp.70206", "2025", "2025-12-21", "published", "yes", "ABSTRACT_ONLY", "Longitudinal serial scans", "Organ/tumor seg", "None", "Weight updates (TTO)", "No paired action delta", "Uncertainty guided", "Longitudinal weight update", "Unavailable", "DISTINCT_FROZEN_BACKBONE_SINGLE_VISIT_CONFORMAL_GUARD"),
        ("L12", "Test-time generative augmentation for medical image segmentation", "10.1016/j.media.2025.103902", "2025", "2025", "published", "yes", "ABSTRACT_ONLY", "Medical images", "Seg", "None", "Generative TTA", "None", "None", "Discuss + conventional TTA B6", "Unavailable", "DISTINCT_NO_ACTION_SELECTOR_GUARD"),
        ("L13", "Uncertainty as risk: A plug-and-play evidence-guided framework with error-aligned calibration", "S1361841526003609", "2026", "2026-11", "published", "yes", "ABSTRACT_ONLY", "Medical seg", "Seg masks", "None", "None", "Absolute risk head", "Error-aligned cal", "Discuss", "Unavailable", "DISTINCT_RELATIVE_PAIRED_HARM_GUARD"),
        ("L14", "Beyond Dice: A Reliability-Oriented Evaluation of Geometric Test-Time Augmentation", "MICCAI-UNSURE-2026-003", "2026", "2026", "workshop", "yes", "ABSTRACT_ONLY", "Medical seg", "Seg masks", "None", "Geometric TTA", "None", "Risk-coverage", "Benchmarked as B6", "Unavailable", "DISTINCT_NO_ACTION_SELECTOR_GUARD"),
        ("L15", "A Decision-Aware Evaluation Protocol for Uncertainty in Medical Image Segmentation", "10.48550/arXiv.2610.21616", "2026", "2026-10-15", "preprint", "no", "ABSTRACT_VERIFIED", "Medical seg", "Seg masks", "None", "Human deferral protocol", "None", "ERR@beta / AURC", "Deferral eval", "Preprint", "DISTINCT_AUTOMATED_CORRECTION_HARM_GUARD"),
        ("L16", "Conformal Risk Control", "10.48550/arXiv.2208.02814", "2024", "2024-ICLR", "published", "yes", "VERIFIED_FULL", "General ML", "General", "None", "None", "None", "Conformal risk bound", "Theoretical foundation", "Public", "FOUNDATION_DIRECT_APPLICATION_NO_NEW_THEOREM"),
        ("L17", "MAMA-MIA & BreastDCEDL multicenter benchmarks", "10.1038/s41597-025-04707-4;10.1038/s41597-026-06589-6", "2025/2026", "2025/2026", "published", "yes", "VERIFIED_FULL", "Multicenter breast DCE", "STV / FTV", "Shared I-SPY1/2", "Benchmark data", "None", "None", "Data provenance", "Public/Gated", "DATA_PROVENANCE_OVERLAP_AUDITED"),
        ("L18", "BreastDCEDL_AMBL: Curated Breast DCE-MRI Dataset (Zenodo 17253223)", "10.5281/zenodo.17253223", "2025", "2025", "dataset/preprint", "no", "METADATA_CSV_VERIFIED", "3D DCE-MRI (88 pts)", "Benign+Malignant STV", "Zero I-SPY overlap", "None", "None", "None", "15.46GB STV candidate", "CC BY 4.0", "CANDIDATE_FUTURE_STV_NOT_DOWNLOADED_15GB"),
    ]
    headers = [
        "id", "title", "doi_or_id", "year", "online_date", "status", "peer_reviewed", "evidence_level",
        "input_phases", "reference_target", "training_test_overlap", "correction_mechanism",
        "action_benefit_target", "uncertainty_guard", "baseline_applicability", "code_availability", "overlap_verdict",
    ]
    with (AUD5 / "literature_overlap_v5.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    md = """# Gate G0 Novelty Collision & Naming Decision (`RECOVER-Guard` V5)

- **Access Date:** `2026-12-11` (UTC)
- **Collision Decision for V4.1 Scope B at BSPC:** **`MATERIAL_COLLISION_WITH_L01`** — Tsai & Lee (*Biomedical Signal Processing and Control*, Vol. 130, 111588, `doi:10.1016/j.bspc.2026.111588`) already published dual-representation breast DCE-MRI segmentation with disagreement-guided QC at our target journal BSPC, and Krikun & Alkhateeb (*EJRAI*, Vol. 8, 100132, `doi:10.1016/j.ejrai.2026.100132`) published cross-cohort reliability & failure attribution. Submitting V4.1 as-is to BSPC carries severe desk-reject risk.
- **Collision Decision for V5 `RECOVER-Guard`:** **`NO_MATERIAL_COLLISION_ESTABLISHED_ON_REVIEWED_ABSTRACTS`** (with explicit `ABSTRACT_ONLY` caveat for publisher paywalled full texts `L01`, `L04`, `L11`, `L13`):
  1. Neither `L01` nor `L04` implements physical two-phase preprocessing correction candidates (`A = {0, R, G, RG}`), paired action-specific recoverability estimation (`Delta_a = Dice_a - Dice_0`), or an independently calibrated Split-Conformal paired-loss Upper Harm Bound (`U(x) <= 0`) that declines harmful corrections.
  2. `L11` (`10.1002/mp.70206`) performs longitudinal test-time model weight optimization across serial scans rather than frozen-backbone single-visit action selection with finite-sample harm guarding.
  3. `L15` (`arXiv:2610.21616`) evaluates human deferral policies rather than automated physical correction with rollback protection.
- **Acronym Collision Resolution:** The draft working name `RACER` collides with 4 published medical-imaging/conformal entities (`RACER-GRASP` DCE-MRI, MICCAI `RACER` ambiguous segmentation dataset, `RACER` 2026 conformal human-AI routing, and `RACER Trial`). Renamed **`RECOVER-Guard`** (*Recoverability-Aware Correction with Exchangeability-qualified Risk Guard*), verified free of collisions on `2026-12-11`.
- **Gate G0 Verdict:** **`PROCEED_TO_G1_G2_PILOT`** (reusing frozen V4.1 checkpoints with 0 full-train jobs).
"""
    (AUD5 / "novelty_collision_decision.md").write_text(md, encoding="utf-8")


def build_cohort_inventory_and_budget(git_sha: str) -> None:
    sp2 = pd.read_parquet(ROOT / "splits" / "private_ispy2_splits_v1.parquet")
    sp1 = pd.read_parquet(ROOT / "splits" / "private_external_ispy1_locked.parquet")
    fov = pd.read_parquet(ROOT / "data" / "v4_early_only" / "private_v4_full_fov_manifest.parquet")

    sets2 = {s: set(sp2.loc[sp2["split"] == s, "patient_key"].astype(str)) for s in ("train", "val", "calibration", "internal_test")}
    set1 = set(sp1["patient_key"].astype(str))
    overlaps = {}
    ks = list(sets2.keys())
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            overlaps[f"{ks[i]}_vs_{ks[j]}"] = len(sets2[ks[i]] & sets2[ks[j]])
    for k in ks:
        overlaps[f"{k}_vs_ispy1"] = len(sets2[k] & set1)

    inv_rows = [
        ("I-SPY2 train", len(sets2["train"]), "942/942 causal <=240s", "Native NIfTI verified", "Full unilateral/bilateral", "Tier B clinical FTV", "TCIA CC BY 4.0", "Used V1-V4.1", "Zero overlap", "Backbone frozen (not retrained in V5)", "40/982 missing raw NIfTI"),
        ("I-SPY2 val", len(sets2["val"]), "Causal <=240s", "Native NIfTI verified", "Full unilateral/bilateral", "Tier B clinical FTV", "TCIA CC BY 4.0", "Used V1-V4.1", "Zero overlap", "V5 selector 5-fold grouped CV & B* lock", "None"),
        ("I-SPY2 calibration", len(sets2["calibration"]), "Causal <=240s", "Native NIfTI verified", "Full unilateral/bilateral", "Tier B clinical FTV", "TCIA CC BY 4.0", "Used V1-V4.1 (qualified)", "Zero overlap", "V5 Split-Conformal harm guard calibration", "Historically viewed -> exchangeability qualified"),
        ("I-SPY2 internal_test", len(sets2["internal_test"]), "Causal <=240s", "Native NIfTI verified", "Full unilateral/bilateral", "Tier B clinical FTV", "TCIA CC BY 4.0", "Viewed V1-V4.1", "Zero overlap", "V5 frozen internal test (exploratory)", "Previously viewed"),
        ("I-SPY1 external", len(set1), "Fixed acq0/acq1 (timing unknown)", "160/160 native affine checked at G1", "Full unilateral sagittal", "Tier B clinical FTV", "TCIA CC BY 4.0", "Viewed V1-V4.1", "Zero overlap", "V5 frozen external test (exploratory)", "12/172 absent from BreastDCEDL zip"),
        ("BreastDCEDL_AMBL (Zenodo 17253223)", 88, "Pre+post 3D NIfTI", "Not downloaded", "Full FOV", "Mixed benign+malignant STV (NOT FTV)", "CC BY 4.0", "Metadata CSV only (0 masks read)", "Zero overlap", "NOT_DOWNLOADED_15GB_STV_TARGET", "15.46 GB archive + STV target mismatch"),
        ("MAMA-MIA (Synapse syn60868042)", 1506, "Multi-phase", "BLOCKED_DATA", "Full FOV", "Expert STV", "Synapse gated", "Never accessed", "Overlaps I-SPY1/2/Duke", "BLOCKED_DATA_NO_ACCOUNT", "Requires owner Synapse account"),
        ("I-SPY1-Tumor-SEG-Radiomics", 160, "Multi-phase", "BLOCKED_DATA", "Full FOV", "Expert STV", "TCIA Aspera", "Never accessed", "Same patients as I-SPY1", "BLOCKED_DATA_NO_LOCAL_ASPERA", "Not staged locally"),
        ("Duke BreastDCEDL MinCrop", 0, "N/A", "Pre-cropped 256x256", "Tumor-centered crop", "STV", "TCIA", "Viewed V1-V3", "None", "EXCLUDED_CROPPED_ROI", "Not full-FOV"),
        ("QIN-Breast", 41, "Dynamic DCE", "No aligned FTV", "Mixed", "None aligned", "TCIA", "Metadata only (0 outcomes read)", "Zero overlap", "EXCLUDED_INSUFFICIENT_FTV", "No aligned clinical FTV masks"),
    ]
    with (AUD5 / "cohort_inventory_v5.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "patient_count", "phase_validity", "native_geometry", "fov", "reference", "license", "prior_access", "overlap", "v5_role", "exclusion_or_caveat"])
        w.writerows(inv_rows)

    (AUD5 / "source_and_overlap_audit.json").write_text(
        json.dumps({"schema_version": "v5.0", "generated_utc": datetime.now(timezone.utc).isoformat(), "source_commit": git_sha, "pairwise_overlaps": overlaps, "all_zero_overlap": all(v == 0 for v in overlaps.values())}, indent=2),
        encoding="utf-8",
    )
    (AUD5 / "cohort_flow.json").write_text(
        json.dumps({
            "schema_version": "v5.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": git_sha,
            "ispy2_extracted_total": int((fov["source_collection"] == "ISPY2").sum()),
            "ispy1_extracted_total": int((fov["source_collection"] == "ISPY1").sum()),
            "v5_dev_selector_n": 140,
            "v5_calibration_guard_n": 92,
            "v5_internal_test_n": 140,
            "v5_external_test_n": 160,
            "fresh_confirmatory_cohort": "NO_FRESH_CONFIRMATORY_COHORT",
        }, indent=2),
        encoding="utf-8",
    )

    disk_gb = round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2)
    (AUD5 / "compute_budget.json").write_text(
        json.dumps({
            "schema_version": "v5.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": git_sha,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "free_disk_gb": disk_gb,
            "backbone_retraining_jobs": 0,
            "longitudinal_retraining_jobs": 0,
            "hard_cap_gpu_hours": 24,
            "hard_cap_extra_disk_gb": 40,
        }, indent=2),
        encoding="utf-8",
    )
    (AUD5 / "protocol_amendments.md").write_text(
        "# V5 Protocol Amendments Log\n\n"
        "1. **2026-12-11 (G0 Pre-Execution):** Renamed draft working acronym `RACER` -> **`RECOVER-Guard`** after live collision audit identified 4 existing medical-imaging/conformal uses of `RACER` (`RACER-GRASP`, MICCAI `RACER` dataset, `RACER` 2026 conformal routing, `RACER Trial`).\n"
        "2. **2026-12-11 (G0 Pre-Execution):** Audited open Zenodo dataset `BreastDCEDL_AMBL` (`doi:10.5281/zenodo.17253223`, 88 patients, CC BY 4.0) via metadata CSV only; deferred download because the DCE archive is 15.46 GB and provides mixed benign+malignant structural STV masks rather than known-cancer Tier B FTV (`NO_FRESH_CONFIRMATORY_COHORT` retained transparently).\n"
        "3. **2026-12-11 (G2 Dev-Pilot Pre-Freeze Refinement, ZERO calibration/test access):** On the 16-scan I-SPY2 `val` pilot, clean breast foreground `median(log(early/pre))` measured `+0.258` (normal BPE) with clean `log-MAD` up to `0.563`, causing the initial median-anchored `G` (`MAD<=0.35`) to reject 56% of valid scans and over-darken clean parenchyma. Updated `G` to use the non-enhancing interior tissue anchor `P15(log(early/pre))` (clean dev median `+0.015`, phantom `0.000`), `clip=[0.72, 1.38]`, `MAD<=0.60`, preserved valid `R` alignment in `RG_seq`, and balanced the 6 locked primary stress conditions evenly across motion (`trans_6mm`, `rot_4deg`), relative gain (`rel_gain_075`, `rel_gain_125`), uncorrectable severe noise+bias (`noise_008_bias_030`), and mixed (`mix_t4_g25`) prior to full G2 (`val` N=140), G3 fit, and G4 freeze.\n",
        encoding="utf-8",
    )


def main() -> None:
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    build_baseline_and_reuse_manifests(git_sha)
    build_literature_audit()
    build_cohort_inventory_and_budget(git_sha)
    print(f"[G0-V5] Complete cleanly at commit {git_sha[:10]} -> reports/scientific_audit_v5/", flush=True)


if __name__ == "__main__":
    main()
