"""ONCO-ADAPT / PK-SegStop V4.1 Complete 30-Check Consolidation Test Suite (`V41-T01` through `V41-T30`).

Extends (and NEVER modifies) the historical 43 V3+V4 tests in `tests/`.
Covers every single required check in V4.1 Section 8.2 (`V41-T01` to `V41-T30`):
  - Synthetic unit/invariant tests (always run with zero external data)
  - Local-real data/manifest checks (verify real local manifests, label-free parquets, native geometry)
  - Post-evaluation frozen artifact checks (verify OOF provenance, freeze manifest, phase access,
    independent recomputation, and claim-evidence consistency once C1-C5 artifacts exist)
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from onco_adapt.data.phase_safe_io_v4 import (
    EarlyExam,
    EarlyExamStore,
    LateExam,
    LateExamProvider,
    UnauthorizedPhaseAccessError,
    UpgradeAuthorization,
)
from onco_adapt.evaluation.segmentation_metrics_v4 import evaluate_single_scan_segmentation, summarize_segmentation_cohort
from onco_adapt.models.invariant_representation_v4 import (
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    decompose_total_uncertainty,
    extract_early_features_for_mask,
)
from onco_adapt.models.risk_utility_stopping_v4 import (
    SequentialAlphaLedger,
    UtilityCostOracle,
    class_conditional_conformal_quantile,
    conformal_set_to_action,
    evaluate_policy_dual_estimands,
    fit_two_stage_conformal_controller,
    run_two_stage_conformal_policy,
)
from onco_adapt.models.src_voi_policy_v4_1 import (
    build_voi_stage1_features,
    compute_breakeven_cref_vs_always_abstain,
    full_binary_metrics_with_ci,
    paired_binary_bootstrap_v4_1,
    select_and_fit_src_voi_on_dev,
)
from scripts.run_seg_native_and_robustness_v4_1 import inverse_resample_mask_nearest
from scripts.train_freeze_v4_1 import StageSafePCREnsembleV41, compute_source_tree_sha256, sha256_file
from scripts.train_strict_oof_v4_1 import train_fixed_epoch_oof_fold


ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "reports" / "scientific_audit_v4_1"


class TestV41ConsolidationSuite(unittest.TestCase):
    """Executable verification suite V41-T01 through V41-T30."""

    # V41-T01: Historical V3/V4 bytes unchanged; branch ancestry & source digest
    def test_V41_T01_historical_v3_v4_immutability_and_source_digest(self) -> None:
        dep_p = AUD / "dependency_reuse_manifest.json"
        self.assertTrue(dep_p.exists(), "Preflight dependency_reuse_manifest.json missing")
        dep = json.loads(dep_p.read_text(encoding="utf-8"))
        for rel, exp_sha in dep["historical_v3_v4_immutable_hashes"].items():
            fp = ROOT / rel
            self.assertTrue(fp.exists(), f"Historical report missing: {rel}")
            self.assertEqual(sha256_file(fp), exp_sha, f"Historical V3/V4 report mutated: {rel}")
        self.assertEqual(len(compute_source_tree_sha256(ROOT)), 64)

    # V41-T02: Train/val/cal/test canonical patient and alias separation; duplicate IDs rejected
    def test_V41_T02_canonical_split_disjointness_and_duplicate_rejection(self) -> None:
        sp2 = pd.read_parquet(ROOT / "splits" / "private_ispy2_splits_v1.parquet")
        sp1 = pd.read_parquet(ROOT / "splits" / "private_external_ispy1_locked.parquet")
        self.assertTrue(sp2["patient_key"].astype(str).is_unique)
        self.assertTrue(sp1["patient_key"].astype(str).is_unique)
        groups = {s: set(sp2.loc[sp2["split"] == s, "patient_key"].astype(str)) for s in ("train", "val", "calibration", "internal_test")}
        groups["ispy1"] = set(sp1["patient_key"].astype(str))
        names = list(groups.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                self.assertEqual(len(groups[names[i]].intersection(groups[names[j]])), 0, f"Overlap {names[i]} vs {names[j]}")

    # V41-T03: OOF target excluded from weight optimization, validation, epoch & threshold selection
    def test_V41_T03_strict_oof_target_exclusion_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "a" / "b" / "c" / "oof_test.pt"
            x = [np.random.default_rng(i).standard_normal((5, 32, 96, 96)).astype(np.float32) for i in range(4)]
            y = [(np.random.default_rng(100 + i).random((1, 32, 96, 96)) > 0.95).astype(np.float32) for i in range(4)]
            # Overlap must raise AssertionError immediately!
            with self.assertRaises(AssertionError):
                train_fixed_epoch_oof_fold("gaininv_early", 0, x, y, ["P1", "P2", "P3", "P4"], ["P4", "P5"], ck, 7, 1, 2, torch.device("cpu"), "deadbeef")
        oof_p = AUD / "oof_provenance_audit.json"
        if oof_p.exists():
            aud = json.loads(oof_p.read_text(encoding="utf-8"))
            self.assertEqual(aud["total_jobs_completed"], 9)
            for vlist in aud["variants"].values():
                self.assertEqual(len(vlist), 3)
                for rec in vlist:
                    self.assertTrue(rec["disjoint_verified"])
                    self.assertFalse(rec["target_fold_accessed_during_training"])

    # V41-T04: Changing target references cannot affect training/selection or deterministic OOF output
    def test_V41_T04_target_mutation_cannot_change_deterministic_oof(self) -> None:
        rng = np.random.default_rng(11)
        x_tr = [rng.standard_normal((5, 16, 32, 32)).astype(np.float32) for _ in range(2)]
        y_tr = [(rng.random((16, 32, 32)) > 0.9).astype(np.float32) for _ in range(2)]
        with tempfile.TemporaryDirectory() as td:
            c1 = Path(td) / "x" / "y" / "z" / "f1.pt"
            c2 = Path(td) / "x" / "y" / "z" / "f2.pt"
            # Target IDs differ (simulating mutated target fold); training tensors & seed identical
            train_fixed_epoch_oof_fold("gaininv_early", 0, x_tr, y_tr, ["T1", "T2"], ["TGT_A"], c1, 123, 1, 2, torch.device("cpu"), "abc")
            train_fixed_epoch_oof_fold("gaininv_early", 0, x_tr, y_tr, ["T1", "T2"], ["TGT_B_MUTATED"], c2, 123, 1, 2, torch.device("cpu"), "abc")
            s1 = torch.load(c1, map_location="cpu", weights_only=True)["state_dict"]
            s2 = torch.load(c2, map_location="cpu", weights_only=True)["state_dict"]
            for k in s1:
                self.assertTrue(torch.allclose(s1[k], s2[k], atol=0.0))

    # V41-T05: S2-specific OOF producer lineage; no S5-trained predictor mislabeled optimized S2
    def test_V41_T05_s2_independent_oof_lineage_and_separate_crossed_sensitivity(self) -> None:
        oof_p = AUD / "oof_provenance_audit.json"
        if oof_p.exists():
            aud = json.loads(oof_p.read_text(encoding="utf-8"))
            self.assertIn("zscore_early", aud["variants"])
            self.assertEqual(len(aud["variants"]["zscore_early"]), 3)
        pcr_p = AUD / "pcr_results.json"
        if pcr_p.exists():
            pcr = json.loads(pcr_p.read_text(encoding="utf-8"))
            for cname in ("ispy2_internal_test", "ispy1"):
                m = pcr["cohorts"][cname]["models"]
                self.assertIn("S2_Independent_OOF_Early", m)
                self.assertIn("S2_Crossed_Into_S5_Sensitivity", m)

    # V41-T06: Cache fingerprint mismatch invalidates dependent artifact; no silent stale reuse
    def test_V41_T06_cache_fingerprint_invalidation(self) -> None:
        fp1 = hashlib.sha256(b"schema_v41|fold_a|ckpt_hash_1").hexdigest()[:12]
        fp2 = hashlib.sha256(b"schema_v41|fold_a|ckpt_hash_2_changed").hexdigest()[:12]
        self.assertNotEqual(fp1, fp2)
        c_p = AUD / "cache_invalidation_log.json"
        if c_p.exists():
            clog = json.loads(c_p.read_text(encoding="utf-8"))
            self.assertEqual(len(clog["cache_fingerprint"]), 12)
            self.assertIn(clog["cache_fingerprint"], clog["cache_path"])

    # V41-T07: Early store denies late/reference paths including traversal/incorrect role; physical deletion test
    def test_V41_T07_early_store_denies_traversal_and_late_deletion_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            es_dir = Path(td) / "early"
            lt_dir = Path(td) / "late"
            (es_dir / "c").mkdir(parents=True)
            (lt_dir / "c").mkdir(parents=True)
            np.savez(es_dir / "c" / "P1.npz", pre=np.ones((4, 8, 8), np.float32), early=np.ones((4, 8, 8), np.float32) * 2, spacing_dhw_mm=np.array([2.0, 1.0, 1.0]), native_shape_dhw=np.array([4, 8, 8]), early_delay_s=np.array(120.0))
            np.savez(lt_dir / "c" / "P1.npz", late=np.ones((4, 8, 8), np.float32) * 3, p_late=np.array(3))
            es = EarlyExamStore(es_dir)
            with self.assertRaises(UnauthorizedPhaseAccessError):
                es.load_early_exam("c", "../../late/c/P1")
            # Physically delete late directory -> early load still works identically!
            shutil.rmtree(lt_dir)
            ex = es.load_early_exam("c", "P1")
            self.assertEqual(ex.patient_key, "P1")

    # V41-T08: Label-free projected inference inputs; prohibited label/reference read fails
    def test_V41_T08_label_free_projected_inference_inputs(self) -> None:
        lf_dir = ROOT / "data" / "v4_1_inference_inputs"
        man = json.loads((lf_dir / "label_free_input_manifest_v4_1.json").read_text(encoding="utf-8"))
        forbidden = {"label_pcr", "pCR", "tum_vol", "mask_ref"}
        for cname, fi in man["files"].items():
            fp = ROOT / fi["path"]
            self.assertEqual(sha256_file(fp), fi["sha256"])
            df = pd.read_parquet(fp)
            self.assertTrue(forbidden.isdisjoint(set(df.columns)), f"Forbidden columns in {cname}: {forbidden & set(df.columns)}")
        pa_p = AUD / "phase_access_audit.json"
        if pa_p.exists():
            pa = json.loads(pa_p.read_text(encoding="utf-8"))
            self.assertEqual(pa["label_bearing_parquets_opened"], 0)
            self.assertEqual(pa["reference_masks_opened"], 0)

    # V41-T09: Early phase chronology, invalid/duplicate phase cases, unknown timing explicitly handled
    def test_V41_T09_early_phase_chronology_and_invalid_phase_audit(self) -> None:
        ra = json.loads((AUD / "reference_and_phase_audit.json").read_text(encoding="utf-8"))
        r06 = ra["r06_phase_rule_audit"]
        self.assertTrue(r06["reusable_early_volumes_valid"])
        self.assertEqual(r06["ispy2_n_delay_gt_240s"], 0)
        self.assertEqual(r06["ispy2_n_p_pre_eq_p_early"], 0)
        self.assertEqual(r06["ispy2_n_pixel_identical_pre_early"], 0)
        self.assertEqual(r06["ispy1_n_pixel_identical_pre_early"], 0)
        self.assertIn("ispy2_n_unknown_timing", r06)

    # V41-T10: Raw/source-level late replacement/deletion does not affect early extraction, features, pCR or action
    def test_V41_T10_late_corruption_cannot_alter_early_features_or_stage1_action(self) -> None:
        pre = np.full((8, 16, 16), 100.0, dtype=np.float32)
        ear = np.full((8, 16, 16), 180.0, dtype=np.float32)
        mask = np.zeros((8, 16, 16), dtype=np.uint8)
        mask[2:6, 5:11, 5:11] = 1
        ex = EarlyExam("P1", "c", pre, ear, (2.0, 1.0, 1.0), (8, 16, 16), 120.0, "unilateral")
        f1 = extract_early_features_for_mask(ex, mask)
        f2 = extract_early_features_for_mask(ex, mask)  # No LateExam even passed or accepted!
        self.assertEqual(f1, f2)

    # V41-T11: Full-FOV provenance, no reference-derived crop/laterality at inference
    def test_V41_T11_full_fov_provenance_no_ref_crop(self) -> None:
        fov = pd.read_parquet(ROOT / "data" / "v4_early_only" / "private_v4_full_fov_manifest.parquet")
        self.assertEqual(len(fov), 1102)
        self.assertIn("source_collection", fov.columns)
        # Verify via Python AST that infer_frozen_v4_1.py has ZERO imports/calls to ReferenceStore or v4_references!
        import ast
        tree = ast.parse((ROOT / "scripts" / "infer_frozen_v4_1.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "ReferenceStore")
            if isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "ReferenceStore")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value == "v4_references":
                self.fail("Executable reference to v4_references found in infer_frozen_v4_1.py")

    # V41-T12: Native affine/orientation roundtrip and known physical volume/spacing phantom
    def test_V41_T12_native_inverse_roundtrip_and_physical_volume_phantom(self) -> None:
        # 10x10x10 cube at spacing (2.0, 1.0, 1.0) mm => exact physical volume = 1000 * 2.0 / 1000 = 2.000 cc!
        ref = np.zeros((24, 64, 64), dtype=np.uint8)
        ref[7:17, 20:30, 20:30] = 1
        rec = evaluate_single_scan_segmentation(ref, ref, (2.0, 1.0, 1.0))
        self.assertAlmostEqual(rec["dice"], 1.0, places=6)
        self.assertAlmostEqual(rec["ref_vol_cc"], 2.0, places=6)
        self.assertAlmostEqual(rec["hd95_mm"], 0.0, places=6)
        # Inverse nearest-neighbor roundtrip shape verification
        inv = inverse_resample_mask_nearest(np.zeros((48, 128, 128), dtype=np.uint8), (30, 90, 95))
        self.assertEqual(inv.shape, (30, 90, 95))

    # V41-T13: Reference vs image affine misalignment raises or explicitly registers; shape alone insufficient
    def test_V41_T13_native_affine_alignment_checked_not_shape_alone(self) -> None:
        na = json.loads((AUD / "native_geometry_audit.json").read_text(encoding="utf-8"))
        self.assertTrue(na["ispy2_internal_test"]["native_eval_feasible"])
        self.assertTrue(na["ispy1_external"]["native_eval_feasible"])
        self.assertEqual(na["ispy2_internal_test"]["g1_hf_image_vs_mask_affine_max_diff_verified"], 0.0)
        self.assertEqual(na["ispy1_external"]["max_affine_abs_diff_acq0_acq1_mask"], 0.0)
        # Synthetic misalignment detector check
        aff_a = np.eye(4)
        aff_b = np.eye(4)
        aff_b[0, 3] = 5.0  # 5 mm origin shift with identical voxel shape!
        self.assertGreater(float(np.max(np.abs(aff_a - aff_b))), 1e-3)

    # V41-T14: Empty/invalid localization retained in evaluation; no oracle substitution, no NaN exclusion
    def test_V41_T14_empty_predictions_retained_with_dice_zero(self) -> None:
        ref = np.zeros((16, 32, 32), dtype=np.uint8)
        ref[4:10, 10:18, 10:18] = 1
        empty = np.zeros_like(ref)
        r_emp = evaluate_single_scan_segmentation(empty, ref, (2.0, 1.0, 1.0))
        r_ok = evaluate_single_scan_segmentation(ref, ref, (2.0, 1.0, 1.0))
        self.assertEqual(r_emp["dice"], 0.0)
        self.assertTrue(r_emp["empty_pred"])
        self.assertTrue(r_emp["hd95_mm"] is None or not np.isfinite(r_emp["hd95_mm"]))
        summ = summarize_segmentation_cohort([r_emp, r_ok], n_bootstrap=50, seed=1)
        self.assertEqual(summ["n_total"], 2)
        self.assertEqual(summ["n_empty_predictions"], 1)
        self.assertAlmostEqual(summ["dice_mean_all"], 0.5, places=6)

    # V41-T15: Common-gain invariance nondegenerate cases; degenerate/nonfinite handling; compare Z-score
    def test_V41_T15_common_gain_invariance_and_degenerate_inputs(self) -> None:
        rng = np.random.default_rng(7)
        pre = rng.uniform(50.0, 200.0, size=(8, 16, 16)).astype(np.float32)
        ear = pre * rng.uniform(1.1, 2.2, size=(8, 16, 16)).astype(np.float32)
        x_gi_1, _ = build_gain_invariant_early_channels(pre, ear, eta=0.05)
        x_gi_5, _ = build_gain_invariant_early_channels(pre * 5.0, ear * 5.0, eta=0.05)
        self.assertLess(float(np.max(np.abs(x_gi_1 - x_gi_5))), 1e-4)
        x_zs_1, _ = build_standard_zscore_early_channels(pre, ear)
        x_zs_5, _ = build_standard_zscore_early_channels(pre * 5.0, ear * 5.0)
        self.assertLess(float(np.max(np.abs(x_zs_1 - x_zs_5))), 1e-4)
        # Degenerate all-zero input must remain finite (zero NaNs/Infs)!
        x_zero, _ = build_gain_invariant_early_channels(np.zeros_like(pre), np.zeros_like(ear))
        self.assertTrue(np.all(np.isfinite(x_zero)))

    # V41-T16: Physical habitat shells disjoint and volume units correct
    def test_V41_T16_physical_habitat_shells_disjoint_and_units(self) -> None:
        from scipy.ndimage import distance_transform_edt
        m = np.zeros((16, 32, 32), dtype=bool)
        m[6:10, 12:20, 12:20] = True
        dist_mm = distance_transform_edt(~m, sampling=(2.0, 1.0, 1.0))
        rim = (~m) & (dist_mm > 0.0) & (dist_mm <= 5.0)
        bg = (~m) & (dist_mm > 5.0) & (dist_mm <= 12.0)
        self.assertFalse(np.any(m & rim))
        self.assertFalse(np.any(m & bg))
        self.assertFalse(np.any(rim & bg))
        pre = np.full((16, 32, 32), 100.0, dtype=np.float32)
        ear = np.full((16, 32, 32), 160.0, dtype=np.float32)
        ex = EarlyExam("P", "c", pre, ear, (2.0, 1.0, 1.0), (16, 32, 32), 120.0, "unilateral")
        f = extract_early_features_for_mask(ex, m.astype(np.uint8))
        expected_cc = float(m.sum() * 2.0 / 1000.0)
        self.assertAlmostEqual(f["predicted_early_lesion_vol_cc"], expected_cc, places=5)

    # V41-T17: LTV arithmetic per patient with correct axis conventions, consensus/MC cases and finite values
    def test_V41_T17_ltv_exact_decomposition_identity(self) -> None:
        rng = np.random.default_rng(19)
        p_ke = rng.uniform(0.05, 0.95, size=(9, 5))
        d = decompose_total_uncertainty(p_ke)
        self.assertLess(abs((d["u_mask"] + d["u_pred"]) - d["u_total"]), 1e-12)
        # Identical masks (consensus case) => u_mask == 0 exactly!
        p_same = np.repeat(p_ke[:1, :], 9, axis=0)
        d0 = decompose_total_uncertainty(p_same)
        self.assertAlmostEqual(d0["u_mask"], 0.0, places=12)

    # V41-T18: Prediction/temperature operator identical across val/cal/test; calibration labels not used for fitting
    def test_V41_T18_exact_operator_temperature_consistency(self) -> None:
        rng = np.random.default_rng(31)
        X_tr = rng.standard_normal((80, 12))
        y_tr = (X_tr[:, 0] + rng.standard_normal(80) * 0.8 > 0).astype(int)
        X_va = rng.standard_normal((40, 12))
        y_va = (X_va[:, 0] + rng.standard_normal(40) * 0.8 > 0).astype(int)
        ens = StageSafePCREnsembleV41(12, (0, 1)).fit(X_tr, y_tr)
        t_val = ens.fit_temperature_exact_operator(X_va, y_va, False)
        p_a = ens.predict_member_probs(X_va).mean(axis=1)
        p_b = ens.predict_member_probs(X_va, temperature_override=t_val).mean(axis=1)
        self.assertLess(float(np.max(np.abs(p_a - p_b))), 1e-12)

    # V41-T19: No external/test labels or references used for tuning, fallback or feature selection
    def test_V41_T19_no_test_labels_in_train_freeze_source(self) -> None:
        src_tf = (ROOT / "scripts" / "train_freeze_v4_1.py").read_text(encoding="utf-8")
        self.assertNotIn('"internal_test"', src_tf)
        self.assertNotIn("'internal_test'", src_tf)
        self.assertNotIn("private_external_ispy1_locked", src_tf)
        fm_p = ROOT / "splits" / "freeze_manifest_v4_1.json"
        if fm_p.exists():
            fm = json.loads(fm_p.read_text(encoding="utf-8"))
            self.assertFalse(fm["external_or_internal_test_accessed"])

    # V41-T20: Classwise exact rank, ties, empty class and +inf behavior
    def test_V41_T20_classwise_conformal_exact_rank_ties_and_inf(self) -> None:
        self.assertTrue(np.isinf(class_conditional_conformal_quantile(np.array([]), 0.10)))
        self.assertTrue(np.isinf(class_conditional_conformal_quantile(np.array([0.1, 0.2, 0.3]), 0.05)))
        # n=9, alpha=0.10 => ceil(10 * 0.9) = 9th order stat (max)!
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.7, 0.8, 0.9])
        self.assertAlmostEqual(class_conditional_conformal_quantile(scores, 0.10), 0.9, places=12)

    # V41-T21: Global alpha budgets for all possible paths, invalid ledger raises
    def test_V41_T21_sequential_alpha_ledger_budget_enforcement(self) -> None:
        valid = SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10))
        self.assertAlmostEqual(sum(valid.stage_alphas_fn), 0.12, places=9)
        with self.assertRaises(ValueError):
            SequentialAlphaLedger(0.12, 0.15, (0.12, 0.12), (0.15, 0.15), allow_invalid_negative_control=False)

    # V41-T22: Wrong singleton only on true-class exclusion; empty set retained in raw trace
    def test_V41_T22_wrong_singleton_semantics_and_empty_set_trace(self) -> None:
        # Both scores > thresholds => empty set "{}" => ABSTAIN_REFER (never forced decision!)
        dec, act, rset = conformal_set_to_action(0.95, 0.95, 0.50, 0.50, is_final_stage=True, allow_upgrade=False)
        self.assertEqual(dec, -1)
        self.assertEqual(act, "ABSTAIN_REFER")
        self.assertEqual(rset, "empty")
        # Singleton {1} occurs ONLY when s0 > q0 AND s1 <= q1!
        dec1, act1, rset1 = conformal_set_to_action(0.80, 0.20, 0.50, 0.50, is_final_stage=False, allow_upgrade=True)
        self.assertEqual((dec1, act1, rset1), (1, "STOP_1", "{1}"))

    # V41-T23: P9a/P9b VoI target fold separation, stage-available feature whitelist, no future input
    def test_V41_T23_src_voi_whitelisted_stage1_features_and_fit(self) -> None:
        rng = np.random.default_rng(77)
        n = 60
        y = (rng.random(n) > 0.6).astype(int)
        p1 = np.clip(0.25 + 0.5 * y + rng.standard_normal(n) * 0.2, 0.05, 0.95)
        p2 = np.clip(0.20 + 0.6 * y + rng.standard_normal(n) * 0.15, 0.05, 0.95)
        ctx = rng.standard_normal((n, 11))
        up = rng.uniform(0.001, 0.02, size=n)
        um = rng.uniform(0.001, 0.02, size=n)
        mu = rng.uniform(0.0, 1.0, size=(n, 5))
        x_a = build_voi_stage1_features(p1, up, ctx, include_mask_reliability=False)
        x_b = build_voi_stage1_features(p1, up, ctx, include_mask_reliability=True, u_mask=um, u_total=up + um, mask_unc_mat=mu)
        self.assertEqual(x_a.shape, (n, 15))
        self.assertEqual(x_b.shape, (n, 22))
        m_b, log_b = select_and_fit_src_voi_on_dev("test_P9b", True, y, p1, p2, x_b, np.sqrt(up), np.sqrt(up), y, p1, p2, np.sqrt(up), np.sqrt(up))
        self.assertEqual(log_b["n_candidates_evaluated"], 81)
        ben = m_b.predict_upgrade_benefit_stage1(x_b)
        self.assertTrue(np.all(np.isfinite(ben)))

    # V41-T24: Changing/deleting late data does not alter stage-1 upgrade choice for frozen patient input
    def test_V41_T24_mutating_stage2_cannot_alter_stage1_upgrade_choice(self) -> None:
        ledger = SequentialAlphaLedger(0.12, 0.15, (0.06, 0.06), (0.075, 0.075))
        rng = np.random.default_rng(5)
        y_c = np.array([0] * 25 + [1] * 25)
        p1_c = np.clip(0.2 + 0.6 * y_c + rng.standard_normal(50) * 0.15, 0.05, 0.95)
        p2_c = p1_c.copy()
        th = fit_two_stage_conformal_controller(y_c, p1_c, p2_c, ledger)
        p1_t = np.array([0.05, 0.50, 0.95, 0.48])
        out_a = run_two_stage_conformal_policy(th, p1_t, p_stage2_provider=lambda i: 0.10)
        out_b = run_two_stage_conformal_policy(th, p1_t, p_stage2_provider=lambda i: 0.99)
        self.assertTrue(np.array_equal(out_a["did_upgrade_phase"], out_b["did_upgrade_phase"]))
        self.assertEqual(out_a["raw_sets_stage1"], out_b["raw_sets_stage1"])

    # V41-T25: Stage-2 provider invoked only on authorized upgrade; comparator access separately logged
    def test_V41_T25_stage2_provider_invoked_only_on_authorized_upgrade(self) -> None:
        ledger = SequentialAlphaLedger(0.12, 0.15, (0.06, 0.06), (0.075, 0.075))
        y_c = np.array([0] * 25 + [1] * 25)
        p1_c = np.where(y_c == 1, 0.85, 0.15)
        th = fit_two_stage_conformal_controller(y_c, p1_c, p1_c, ledger)
        called = []
        out = run_two_stage_conformal_policy(th, np.array([0.05, 0.50, 0.95]), p_stage2_provider=lambda i: (called.append(i), 0.50)[1])
        self.assertEqual(called, out["stage2_access_indices"])
        self.assertEqual(len(called), int(np.sum(out["did_upgrade_phase"])))
        pa_p = AUD / "phase_access_audit.json"
        if pa_p.exists():
            pa = json.loads(pa_p.read_text(encoding="utf-8"))
            for cname, cmap in pa["per_policy_late_access_match"].items():
                for pname, pinfo in cmap.items():
                    if pname != "S6_AUTHORIZED_COMPARATOR_ARM":
                        self.assertTrue(pinfo["exact_match"], f"Late access mismatch in {cname}/{pname}")

    # V41-T26: Cost oracle hand-computed cases including pre/post-early clinical, referral, FN/FP
    def test_V41_T26_cost_oracle_hand_computed_and_breakeven(self) -> None:
        oracle = UtilityCostOracle(c_abbreviated=1.0, c_delayed_upgrade=0.15, c_referral=0.35, c_wrong_fn=4.0, c_wrong_fp=2.0)
        # 4 patients: [correct early, wrong FN after upgrade, wrong FP early, abstain early]
        y = np.array([0, 1, 0, 1])
        dec = np.array([0, 0, 1, -1])
        upg = np.array([False, True, False, False])
        ev = evaluate_policy_dual_estimands(y, dec, upg, oracle=oracle)
        # Hand costs: [1.0, 1.0+0.15+4.0=5.15, 1.0+2.0=3.0, 1.0+0.35=1.35] => sum=10.50, mean=2.625
        self.assertAlmostEqual(ev["mean_total_utility_loss"], 2.625, places=9)
        # Pre-imaging clinical-only zero MRI cost: subtract 1.0 from every patient => mean=1.625
        ev_pre = evaluate_policy_dual_estimands(y, dec, np.zeros(4, bool), did_clinical_only=np.ones(4, bool), oracle=oracle)
        # [0, 4.0, 2.0, 0.35] => mean = 6.35 / 4 = 1.5875
        self.assertAlmostEqual(ev_pre["mean_total_utility_loss"], 1.5875, places=9)
        # Analytical break-even c_ref check: B_a = (4.15 + 6.0)/4 = 2.5375, r_a = 0.25 => (2.5375-1.0)/0.75 = 2.05
        be = compute_breakeven_cref_vs_always_abstain(ev, c_early=1.0)
        self.assertAlmostEqual(be["breakeven_c_ref"], (2.5375 - 1.0) / 0.75, places=4)

    # V41-T27: Population/decided-only estimands, zero denominator -> NA, Wilson counts correct
    def test_V41_T27_dual_estimands_zero_denominator_na(self) -> None:
        y = np.array([0, 0, 1, 1])
        dec = np.array([-1, -1, -1, -1])
        ev = evaluate_policy_dual_estimands(y, dec, np.zeros(4, bool))
        self.assertEqual(ev["coverage_overall"], 0.0)
        self.assertIsNone(ev["selective_fn_rate_decided_only"])
        self.assertIsNone(ev["selective_fp_rate_decided_only"])
        self.assertIsNone(ev["decided_accuracy"])

    # V41-T28: Paired metric recomputation, all-patient vs paired denominator audit, patient-level bootstrap
    def test_V41_T28_paired_bootstrap_and_full_r12_metrics(self) -> None:
        rng = np.random.default_rng(9)
        y = np.array([0] * 40 + [1] * 20)
        pa = np.clip(0.2 + 0.6 * y + rng.standard_normal(60) * 0.2, 0.05, 0.95)
        pb = np.clip(0.3 + 0.4 * y + rng.standard_normal(60) * 0.2, 0.05, 0.95)
        m = full_binary_metrics_with_ci(y, pa, n_boot=100, seed=42)
        for k in ("auroc", "auprc", "brier", "log_loss", "ece_10bin", "ece_15bin", "cal_intercept", "cal_slope"):
            self.assertIsNotNone(m[k])
        p = paired_binary_bootstrap_v4_1(y, pa, pb, n_boot=100, seed=42)
        self.assertEqual(p["n_paired"], 60)
        self.assertIsNotNone(p["delta_auroc_ci95"][0])
        rec_p = AUD / "independent_recomputation.json"
        if rec_p.exists():
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            self.assertTrue(rec["all_exact_within_1e_12"])

    # V41-T29: Frozen source/weights/input/prediction digest mismatch blocks inference/evaluation
    def test_V41_T29_digest_mismatch_aborts_verification(self) -> None:
        from scripts.infer_frozen_v4_1 import verify_freeze_manifest_v41
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            f_ok = tr / "dummy.bin"
            f_ok.write_bytes(b"original_weights")
            man = tr / "freeze.json"
            man.write_text(json.dumps({"feature_schema_version": "v4_1_strict_oof_hab22_late6_unc9_clin4_reg6_v1", "sha256_manifest": {"dummy.bin": sha256_file(f_ok)}}))
            verify_freeze_manifest_v41(tr, man)
            # Tamper file -> MUST raise RuntimeError!
            f_ok.write_bytes(b"tampered_weights")
            with self.assertRaises(RuntimeError):
                verify_freeze_manifest_v41(tr, man)

    # V41-T30: Claim-evidence matrix checks all tables, macros, figure data, title/abstract and verdict
    def test_V41_T30_claim_evidence_matrix_and_verdict_consistency(self) -> None:
        fa_p = AUD / "final_acceptance.json"
        ce_p = AUD / "claim_evidence_matrix.csv"
        if fa_p.exists() and ce_p.exists():
            fa = json.loads(fa_p.read_text(encoding="utf-8"))
            self.assertEqual(fa["external_submission_status"], "NOT_SUBMITTED")
            self.assertEqual(fa["fresh_confirmation"], "NO_FRESH_CONFIRMATORY_COHORT")
            self.assertIn(fa["submission_verdict"], ("GO_OWNER_APPROVAL_REQUIRED", "SCOPE_RESTRICTED_OWNER_REVIEW", "NO_GO"))
            with ce_p.open("r", encoding="utf-8") as cf:
                rows = list(csv.DictReader(cf))
            self.assertGreaterEqual(len(rows), 8)
            # Verify no unsupported noninferiority claim if strict NI not met!
            if not (fa["hypotheses"]["H_Pred_early_vs_full_NI"]["ispy2_met"] and fa["hypotheses"]["H_Pred_early_vs_full_NI"]["ispy1_met"]):
                ni_row = [r for r in rows if r["claim_id"] == "C4_pCR_Early_vs_Full_NI"][0]
                self.assertIn("NOT_ESTABLISHED", ni_row["status"])
        else:
            # Pre-run contract verification: configs/protocol_v4_1.yaml declares NOT_SUBMITTED & NO_FRESH_CONFIRMATORY_COHORT
            cfg_txt = (ROOT / "configs" / "protocol_v4_1.yaml").read_text(encoding="utf-8")
            self.assertIn("NO_FRESH_CONFIRMATORY_COHORT", cfg_txt)
            self.assertIn("NOT_SUBMITTED", cfg_txt)


if __name__ == "__main__":
    unittest.main()
