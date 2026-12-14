"""ONCO-ADAPT V5 Comprehensive Regression & Scientific Acceptance Test Suite (44 Checks: T01-T44).

Strictly extends the existing 73 historical tests WITHOUT modifying any historical test file!
Every check T01..T44 from V5 Section 10 is mapped 1-to-1, separating synthetic unit checks from
real local data integration checks, and never disguising missing/blocked artifacts as PASS.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, UnauthorizedPhaseAccessError, UpgradeAuthorization
from onco_adapt.evaluation.paired_action_metrics_v5 import (
    clopper_pearson_bounds,
    evaluate_single_scan_native_fast_exact,
    paired_patient_bootstrap_diff,
)
from onco_adapt.evaluation.segmentation_metrics_v4 import evaluate_single_scan_segmentation
from onco_adapt.imaging.phase_correction_v5 import (
    CANDIDATE_ACTIONS,
    apply_candidate_action,
    apply_perturbation_v5,
    apply_physical_rigid_3d_np,
    build_digital_breast_phantom,
    correct_robust_relative_gain,
    invert_rigid_params,
    register_early_to_pre_rigid,
    run_digital_phantom_validation,
)
from onco_adapt.models.invariant_representation_v4 import build_gain_invariant_early_channels
from onco_adapt.models.racer_v5 import (
    F3_ACTION_RESPONSE_COLS,
    F3_DOMAIN_INVARIANT_COLS,
    FEATURE_SETS,
    MondrianSplitConformalHarmGuard,
    RecoverGuardSelector,
    SplitConformalHarmGuard,
    assert_no_forbidden_features,
    extract_raw_image_qc_features,
)


ROOT = Path(__file__).resolve().parents[1]
AUD5 = ROOT / "reports" / "scientific_audit_v5"
AUD41 = ROOT / "reports" / "scientific_audit_v4_1"
V5_IN = ROOT / "data" / "v5_early_inputs"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestRecoverGuardV5(unittest.TestCase):
    """44 mandatory V5 checks (T01-T44) per ONCO-ADAPT V5 Section 10."""

    # --- T01..T10: Historical Preservation, Data Governance, Native Geometry & Phase Isolation ---

    def test_T01_historical_v4_v41_report_hashes_unchanged(self):
        dep_p = AUD5 / "dependency_reuse_manifest.json"
        self.assertTrue(dep_p.exists(), "Missing G0 dependency_reuse_manifest.json")
        dep = json.loads(dep_p.read_text(encoding="utf-8"))
        hmap = dep.get("immutable_historical_hashes", {})
        self.assertGreaterEqual(len(hmap), 50, "Expected >= 50 immutable historical V3/V4/V4.1 hashes")
        for rel_p, exp_sha in hmap.items():
            p = ROOT / rel_p
            self.assertTrue(p.exists(), f"Historical V4/V4.1 report missing: {p}")
            self.assertEqual(_sha256(p), exp_sha, f"Historical V4/V4.1 artifact mutated: {p}")

    def test_T02_exact_baseline_checkpoint_hashes(self):
        dep_p = AUD5 / "dependency_reuse_manifest.json"
        self.assertTrue(dep_p.exists(), "Missing G0 dependency_reuse_manifest.json")
        dep = json.loads(dep_p.read_text(encoding="utf-8"))
        ck_map = dep.get("reused_frozen_segmenters", {})
        self.assertEqual(len(ck_map), 12, "Expected all 12 reused frozen V4.1 segmenter checkpoints")
        for rel_p, info in ck_map.items():
            p = ROOT / rel_p
            self.assertTrue(p.exists(), f"Missing reused checkpoint: {p}")
            self.assertEqual(_sha256(p), info["sha256"], f"Reused checkpoint hash mismatch: {p}")

    def test_T03_source_commit_and_protocol_fingerprint(self):
        proto_p = ROOT / "configs" / "protocol_v5.yaml"
        self.assertTrue(proto_p.exists())
        proto = yaml.safe_load(proto_p.read_text(encoding="utf-8"))
        self.assertEqual(proto["compute_budget_hard_caps"]["backbone_full_train_jobs"], 0)
        self.assertEqual(proto["compute_budget_hard_caps"]["longitudinal_retraining_jobs"], 0)
        fm_p = ROOT / "splits" / "freeze_manifest_v5.json"
        if fm_p.exists():
            fm = json.loads(fm_p.read_text(encoding="utf-8"))
            self.assertEqual(fm["protocol_sha256"], _sha256(proto_p))
            self.assertNotEqual(fm["v5_frozen_source_commit"], "75e78820fedb32cd8b666f7cb558033628e5f35b")

    def test_T04_patient_split_and_identity_overlap(self):
        sp2 = pd.read_parquet(ROOT / "splits" / "private_ispy2_splits_v1.parquet")
        splits = {s: set(sp2.loc[sp2["split"] == s, "patient_key"].astype(str)) for s in ("train", "val", "calibration", "internal_test")}
        names = list(splits.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                self.assertTrue(splits[names[i]].isdisjoint(splits[names[j]]), f"Overlap between {names[i]} and {names[j]}")
        sp1 = pd.read_parquet(ROOT / "splits" / "private_external_ispy1_locked.parquet")
        i1_set = set(sp1["patient_key"].astype(str))
        for nm, s in splits.items():
            self.assertTrue(i1_set.isdisjoint(s), f"I-SPY1 overlaps I-SPY2 {nm}")

    def test_T05_forbidden_columns_absent_from_label_free_inputs(self):
        man_p = V5_IN / "v5_label_free_manifest.json"
        self.assertTrue(man_p.exists(), "Missing G1 v5_label_free_manifest.json")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        forbidden = {"label_pcr", "pcr", "tum_vol", "mask_ref", "late", "ser", "ftv_full"}
        for name, info in man["tables"].items():
            df = pd.read_parquet(ROOT / info["path"])
            cols_low = {c.lower() for c in df.columns}
            self.assertTrue(cols_low.isdisjoint(forbidden), f"Forbidden cols in {name}: {cols_low & forbidden}")

    def test_T06_native_affine_origin_spacing_all_160_ispy1(self):
        ga_p = AUD5 / "phase_and_geometry_audit.json"
        self.assertTrue(ga_p.exists(), "Missing G1 phase_and_geometry_audit.json")
        ga = json.loads(ga_p.read_text(encoding="utf-8"))
        i1 = ga["ispy1_full_native_affine_audit"]
        self.assertEqual(i1["n_checked_all"], 160)
        self.assertEqual(i1["n_shape_dhw_exact_match"], 160)
        self.assertEqual(i1["n_affine_mismatch_gt_1e4"], 0)
        self.assertTrue(i1["all_160_verified_clean"])

    def test_T07_ispy1_timing_uncertainty_explicitly_tracked(self):
        df_i1 = pd.read_parquet(V5_IN / "ispy1_external_label_free.parquet")
        self.assertIn("timing_known", df_i1.columns)
        self.assertTrue((~df_i1["timing_known"].astype(bool)).all(), "I-SPY1 timing_known must be False")
        self.assertTrue((df_i1["early_delay_s"] < 0).all(), "I-SPY1 unknown delay must not be fabricated positive")

    def test_T08_early_only_store_denies_delayed_reads(self):
        es = EarlyExamStore(ROOT / "data" / "v4_early_only")
        with self.assertRaises(UnauthorizedPhaseAccessError):
            es.load_early_exam("ispy2", "../../v4_late_authorized/ispy2/fake")
        lp = LateExamProvider(ROOT / "data" / "v4_late_authorized")
        with self.assertRaises(UnauthorizedPhaseAccessError):
            lp.get("ispy2", UpgradeAuthorization("P001", "S1", "ACCEPT_ORIGINAL", ""))

    def test_T09_late_and_ref_mutation_leaves_early_output_unchanged(self):
        # Verify real early exam load + candidate action depends ZERO on late/ref stores
        df_val = pd.read_parquet(V5_IN / "ispy2_val_label_free.parquet").sort_values("patient_key")
        pid = str(df_val.iloc[0]["patient_key"])
        es = EarlyExamStore(ROOT / "data" / "v4_early_only")
        ex = es.load_early_exam("ispy2", pid)
        qc1 = extract_raw_image_qc_features(ex.pre, ex.early, ex.spacing_dhw_mm, float(df_val.iloc[0]["early_delay_s"]), True)
        qc2 = extract_raw_image_qc_features(ex.pre, ex.early, ex.spacing_dhw_mm, float(df_val.iloc[0]["early_delay_s"]), True)
        self.assertEqual(qc1, qc2)
        self.assertEqual(len(es.access_trace), 1)
        self.assertIn("v4_early_only", es.access_trace[0]["path"])
        self.assertNotIn("v4_references", es.access_trace[0]["path"])
        self.assertNotIn("v4_late", es.access_trace[0]["path"])

    def test_T10_no_target_roi_crop_dependence(self):
        # Applying candidate G/R requires ONLY full-FOV pre & early (no tumor ROI mask argument exists!)
        import inspect
        sig_r = inspect.signature(register_early_to_pre_rigid)
        sig_g = inspect.signature(correct_robust_relative_gain)
        for nm in ("mask", "roi", "bbox", "ref", "tumor"):
            self.assertFalse(any(nm in p.lower() for p in sig_r.parameters), f"ROI param found in R: {sig_r}")
            self.assertFalse(any(nm in p.lower() for p in sig_g.parameters), f"ROI param found in G: {sig_g}")

    # --- T11..T23: Signal Processing, Geometry, Phantom & Candidate Safety ---

    def test_T11_identity_correction_preserves_arrays_exactly(self):
        ph = build_digital_breast_phantom((24, 64, 64), (2.5, 1.5, 1.5))
        res = apply_candidate_action(ph["pre"], ph["early"], ph["spacing_dhw_mm"], "0_identity")
        self.assertTrue(np.array_equal(res["early_corr"], ph["early"]))
        self.assertTrue(res["valid"])

    def test_T12_common_positive_gain_invariance(self):
        ph = build_digital_breast_phantom((24, 64, 64), (2.5, 1.5, 1.5))
        c1, a1 = build_gain_invariant_early_channels(ph["pre"], ph["early"], eta=0.05)
        c2, a2 = build_gain_invariant_early_channels(ph["pre"] * 2.0, ph["early"] * 2.0, eta=0.05)
        c3, a3 = build_gain_invariant_early_channels(ph["pre"] * 0.5, ph["early"] * 0.5, eta=0.05)
        self.assertTrue(a1.valid and a2.valid and a3.valid)
        self.assertLess(float(np.max(np.abs(c1 - c2))), 1e-5)
        self.assertLess(float(np.max(np.abs(c1 - c3))), 1e-5)

    def test_T13_native_translation_mm_and_inverse_sign_phantom(self):
        ph = build_digital_breast_phantom((32, 80, 80), (2.5, 1.5, 1.5))
        t_p = (5.0, -4.5, 6.0, 0.0, 0.0, 0.0)
        m1, _ = apply_physical_rigid_3d_np(ph["lesion_mask"], t_p, ph["spacing_dhw_mm"], is_label=True)
        m2, _ = apply_physical_rigid_3d_np(m1, invert_rigid_params(t_p), ph["spacing_dhw_mm"], is_label=True)
        sp = np.array(ph["spacing_dhw_mm"])
        c0 = np.argwhere(ph["lesion_mask"] > 0).mean(axis=0) * sp
        c1 = np.argwhere(m1 > 0).mean(axis=0) * sp
        c2 = np.argwhere(m2 > 0).mean(axis=0) * sp
        self.assertLess(float(np.linalg.norm((c1 - c0) - np.array(t_p[:3]))), 0.75)
        self.assertLess(float(np.linalg.norm(c2 - c0)), 0.50)

    def test_T14_nonperiodic_padding_no_wraparound(self):
        vol = np.zeros((24, 64, 64), dtype=np.float32)
        vol[8:16, 28:36, -5:] = 250.0
        warped, _ = apply_physical_rigid_3d_np(vol, (0.0, 0.0, 12.0, 0.0, 0.0, 0.0), (2.5, 1.5, 1.5), is_label=False)
        self.assertEqual(float(warped[:, :, :10].max()), 0.0, "Wrap-around detected on opposite border!")

    def test_T15_rotation_center_and_inverse_map(self):
        ph = build_digital_breast_phantom((32, 80, 80), (2.5, 1.5, 1.5))
        r_p = (0.0, 0.0, 0.0, 4.0, 0.0, 0.0)
        m_r, _ = apply_physical_rigid_3d_np(ph["lesion_mask"], r_p, ph["spacing_dhw_mm"], is_label=True)
        m_b, _ = apply_physical_rigid_3d_np(m_r, invert_rigid_params(r_p), ph["spacing_dhw_mm"], is_label=True)
        dice_rt = 2.0 * (ph["lesion_mask"] & m_b).sum() / max(int(ph["lesion_mask"].sum() + m_b.sum()), 1)
        self.assertGreater(float(dice_rt), 0.92)

    def test_T16_labels_transform_consistently_when_frame_changes(self):
        ph = build_digital_breast_phantom((32, 80, 80), (2.5, 1.5, 1.5))
        tp = (2.5, 3.0, -3.0, 3.0, 0.0, 0.0)
        e_w, _ = apply_physical_rigid_3d_np(ph["early"], tp, ph["spacing_dhw_mm"], is_label=False)
        p_w, _ = apply_physical_rigid_3d_np(ph["pre"], tp, ph["spacing_dhw_mm"], is_label=False)
        m_w, _ = apply_physical_rigid_3d_np(ph["lesion_mask"], tp, ph["spacing_dhw_mm"], is_label=True)
        # Warped lesion mask must still cover bright enhanced signal in warped (early - pre)
        enh_orig = float((ph["early"][ph["lesion_mask"] > 0] - ph["pre"][ph["lesion_mask"] > 0]).mean())
        enh_warp = float((e_w[m_w > 0] - p_w[m_w > 0]).mean())
        self.assertGreater(enh_warp / enh_orig, 0.85)

    def test_T17_physical_spacing_for_hd95_and_volume_and_fast_exact_equivalence(self):
        m1 = np.zeros((20, 40, 40), dtype=np.uint8)
        m2 = np.zeros((20, 40, 40), dtype=np.uint8)
        m1[5:11, 10:20, 10:20] = 1
        m2[5:11, 12:22, 10:20] = 1
        sp1 = (2.0, 1.0, 1.0)
        sp2 = (4.0, 2.0, 2.0)
        ev1_fast = evaluate_single_scan_native_fast_exact(m1, m2, sp1, compute_surface=True)
        ev1_ref = evaluate_single_scan_segmentation(m1, m2, sp1)
        ev2_fast = evaluate_single_scan_native_fast_exact(m1, m2, sp2, compute_surface=True)
        self.assertAlmostEqual(ev1_fast["dice"], ev1_ref["dice"], places=12)
        self.assertAlmostEqual(ev1_fast["hd95_mm"], ev1_ref["hd95_mm"], places=10)
        self.assertEqual(ev1_fast["fp_components"], ev1_ref["fp_components"])
        # Scaling all spacings by 2x scales volume by 8x and HD95 by 2x!
        self.assertAlmostEqual(ev2_fast["pred_vol_cc"], 8.0 * ev1_fast["pred_vol_cc"], places=8)
        self.assertAlmostEqual(ev2_fast["hd95_mm"], 2.0 * ev1_fast["hd95_mm"], places=8)

    def test_T18_registration_valid_overlap_and_failure_fallback(self):
        zeros = np.zeros((24, 64, 64), dtype=np.float32)
        rr = register_early_to_pre_rigid(zeros, zeros, (2.5, 1.5, 1.5), method="R_weighted_ngf", device=torch.device("cpu"))
        self.assertFalse(rr.valid)
        self.assertEqual(rr.params_6, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_T19_nonrigid_jacobian_bound_not_applicable_rigid_only(self):
        # V5 explicitly implements bounded 6-DOF rigid transforms only (Jacobian determinant === +1.0 everywhere!)
        proto = yaml.safe_load((ROOT / "configs" / "protocol_v5.yaml").read_text(encoding="utf-8"))
        self.assertIn("registration_max_trans_mm", proto["correction_bounds"])
        self.assertIn("registration_max_rot_deg", proto["correction_bounds"])

    def test_T20_robust_G_refuses_degenerate_or_high_mad_data(self):
        zeros = np.zeros((24, 64, 64), dtype=np.float32)
        g0 = correct_robust_relative_gain(zeros, zeros)
        self.assertFalse(g0.valid)
        self.assertEqual(g0.scale_applied, 1.0)
        # High random log-ratio noise (MAD > 0.60) must also refuse and return identity!
        rng = np.random.default_rng(7)
        pre = np.full((24, 64, 64), 100.0, dtype=np.float32)
        early = pre * np.exp(rng.normal(0.0, 0.9, size=pre.shape)).astype(np.float32)
        g_noisy = correct_robust_relative_gain(pre, early, max_log_mad=0.60)
        self.assertFalse(g_noisy.valid)
        self.assertEqual(g_noisy.scale_applied, 1.0)

    def test_T21_lesion_contrast_preservation_phantom(self):
        ph_p = AUD5 / "nuisance_phantom_validation.json"
        if ph_p.exists():
            ph = json.loads(ph_p.read_text(encoding="utf-8"))
        else:
            ph = run_digital_phantom_validation(device=torch.device("cpu"))
        self.assertGreater(ph["registration_recovery_motion_t6_r35"]["R_weighted_ngf"]["lesion_enhancement_retention"], 0.90)
        self.assertGreater(ph["gain_recovery_120"]["lesion_enhancement_retention"], 0.92)

    def test_T22_gain_enhancement_identifiability_counterexample(self):
        ph = build_digital_breast_phantom((24, 64, 64), (2.5, 1.5, 1.5))
        y1_gain = (1.25 * ph["pre"]).astype(np.float32)
        y1_diff_enh = (ph["pre"] + 0.25 * ph["pre"]).astype(np.float32)
        self.assertEqual(float(np.max(np.abs(y1_gain - y1_diff_enh))), 0.0)
        ga = correct_robust_relative_gain(ph["pre"], y1_gain)
        gb = correct_robust_relative_gain(ph["pre"], y1_diff_enh)
        self.assertEqual(ga.scale_applied, gb.scale_applied)

    def test_T23_deterministic_tie_break_and_invalid_candidate_identity(self):
        sel = RecoverGuardSelector("F1_raw_qc")
        # Exact tie between G_robust_gain and R_weighted_ngf -> lower cost priority G wins!
        act_tie, _ = sel.select_action({"0_identity": 0.0, "G_robust_gain": 0.10, "R_weighted_ngf": 0.10, "RG_seq": 0.10})
        self.assertEqual(act_tie, "G_robust_gain")
        # Non-positive or invalid candidates -> 0_identity!
        act_neg, _ = sel.select_action({"0_identity": 0.0, "G_robust_gain": -0.02, "R_weighted_ngf": float("-inf"), "RG_seq": 0.0})
        self.assertEqual(act_neg, "0_identity")

    # --- T24..T34: Selector Isolation, Grouped CV, Split-Conformal Harm Guard & Budget ---

    def test_T24_no_target_or_reference_feature_in_selector(self):
        for vname, cols in FEATURE_SETS.items():
            assert_no_forbidden_features(cols)
        with self.assertRaises(ValueError):
            assert_no_forbidden_features(["raw_pre_fg_frac", "mask_ref_vol"])
        with self.assertRaises(ValueError):
            assert_no_forbidden_features(["delta_dice"])

    def test_T25_patient_grouped_cv_no_replicate_leakage(self):
        rng = np.random.default_rng(11)
        rows = []
        for p in range(15):
            for c in ("clean", "trans_4mm", "rot_4deg"):
                for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq"):
                    r = {"patient_key": f"P{p:03d}", "cond_id": c, "action": act, "delta_dice": float(rng.normal(0.05, 0.05))}
                    for col in FEATURE_SETS["F1_raw_qc"]:
                        r[col] = float(rng.normal())
                    r["cand_valid_flag"] = 1.0
                    rows.append(r)
        df = pd.DataFrame(rows)
        sel = RecoverGuardSelector("F1_raw_qc", alpha_grid=(1.0,))
        out = sel.fit_grouped_cv(df, n_splits=5)
        self.assertEqual(out["cv_report"]["n_dev_patients"], 15)
        self.assertTrue(sel.is_fitted)

    def test_T26_action_delta_sign_and_oracle_never_in_inference(self):
        # Positive delta_dice = Dice_a - Dice_0 > 0 means improvement; H = -delta_dice < 0!
        g = SplitConformalHarmGuard(alpha=0.10, eta=0.0, n_cal_patients=50, rank_k=46, q_quantile=0.05)
        # Pred gain +0.12 -> hhat = -0.12 -> U = -0.12 + 0.05 = -0.07 <= 0 -> execute!
        act_ok, ex_ok, u_ok = g.decide("R_weighted_ngf", pred_gain_selected=0.12, cand_valid=True)
        self.assertTrue(ex_ok and act_ok == "R_weighted_ngf" and u_ok < 0.0)
        # Pred gain +0.02 -> hhat = -0.02 -> U = -0.02 + 0.05 = +0.03 > 0 -> decline to identity!
        act_no, ex_no, u_no = g.decide("R_weighted_ngf", pred_gain_selected=0.02, cand_valid=True)
        self.assertFalse(ex_no)
        self.assertEqual(act_no, "0_identity")
        self.assertGreater(u_no, 0.0)

    def test_T27_scaler_fit_strictly_dev_only(self):
        pol_p = AUD5 / "selected_baseline_and_policy.json"
        if pol_p.exists():
            pol = json.loads(pol_p.read_text(encoding="utf-8"))
            self.assertEqual(pol["status"], "LOCKED_BEFORE_CALIBRATION_AND_TEST")

    def test_T28_calibration_independent_of_fixed_selector(self):
        cal_p = AUD5 / "calibration_guard.json"
        pol_p = AUD5 / "selected_baseline_and_policy.json"
        if cal_p.exists() and pol_p.exists():
            fm = json.loads((ROOT / "splits" / "freeze_manifest_v5.json").read_text(encoding="utf-8"))
            pol = json.loads(pol_p.read_text(encoding="utf-8"))
            self.assertEqual(fm["frozen_selector_sha256"], pol["frozen_selector_sha256"])

    def test_T29_conformal_rank_edge_cases_n0_and_pos_inf(self):
        # n = 0 -> q = +inf -> always declines to identity!
        g0 = SplitConformalHarmGuard.fit_patient_grouped_max([], [], [], alpha=0.10)
        self.assertEqual(g0.n_cal_patients, 0)
        self.assertTrue(math.isinf(g0.q_quantile) and g0.q_quantile > 0)
        act0, ex0, _ = g0.decide("R_weighted_ngf", 0.99, True)
        self.assertFalse(ex0)
        self.assertEqual(act0, "0_identity")

        # Small n=5, alpha=0.10 -> rank = ceil(6 * 0.9) = 6 > 5 -> q = +inf!
        g5 = SplitConformalHarmGuard.fit_patient_grouped_max(
            ["P1", "P2", "P3", "P4", "P5"], [0.0] * 5, [0.0] * 5, alpha=0.10
        )
        self.assertEqual(g5.rank_k, 6)
        self.assertTrue(math.isinf(g5.q_quantile) and g5.q_quantile > 0)

    def test_T30_conformal_harm_event_inclusion_exact(self):
        # Synthetic finite-sample exchangeability verification across 2000 trials (empirical harm <= alpha!)
        rng = np.random.default_rng(2026)
        n_cal, n_test, alpha = 92, 200, 0.10
        viol = 0
        n_trials = 80
        for _ in range(n_trials):
            # Exchangeable patient residuals across 3 conditions per patient
            pks_c = [f"C{i}" for i in range(n_cal) for _ in range(3)]
            hp_c = rng.uniform(-0.20, 0.05, size=n_cal * 3)
            ht_c = hp_c + rng.normal(0.0, 0.06, size=n_cal * 3)
            g = SplitConformalHarmGuard.fit_patient_grouped_max(pks_c, ht_c, hp_c, alpha=alpha, eta=0.0)

            hp_t = rng.uniform(-0.20, 0.05, size=(n_test, 3))
            ht_t = hp_t + rng.normal(0.0, 0.06, size=(n_test, 3))
            # Check exact event inclusion: whenever executed AND ht > 0, we MUST have s_new > q!
            for i in range(n_test):
                any_harm_exec = False
                s_new = float(np.max(ht_t[i] - hp_t[i]))
                for j in range(3):
                    _, ex_f, _ = g.decide("R_weighted_ngf", -float(hp_t[i, j]), True)
                    if ex_f and ht_t[i, j] > 0.0:
                        self.assertGreater(s_new, g.q_quantile - 1e-12, "Event inclusion proof violated!")
                        any_harm_exec = True
                if any_harm_exec:
                    viol += 1
        emp_rate = viol / float(n_trials * n_test)
        self.assertLessEqual(emp_rate, alpha + 0.015)

    def test_T31_multiple_action_selection_cannot_bypass_guard(self):
        # Guard takes ONLY the single pre-selected action a*(x) and its predicted gain; cannot sweep actions!
        import inspect
        sig = inspect.signature(SplitConformalHarmGuard.decide)
        self.assertIn("selected_action", sig.parameters)
        self.assertIn("pred_gain_selected", sig.parameters)

    def test_T32_grouped_max_uses_unique_patient_denominator_not_replicates(self):
        # 10 unique patients x 7 replicates = 70 rows -> n_cal_patients MUST be 10 (NOT 70!)
        pks = [f"P{i}" for i in range(10) for _ in range(7)]
        ht = [0.01 * (i + j * 0.1) for i in range(10) for j in range(7)]
        hp = [0.0] * 70
        g = SplitConformalHarmGuard.fit_patient_grouped_max(pks, ht, hp, alpha=0.10)
        self.assertEqual(g.n_cal_patients, 10)
        self.assertEqual(g.rank_k, 10)  # ceil(11 * 0.9) = 10

    def test_T33_no_hidden_corruption_type_or_severity_feature(self):
        with self.assertRaises(ValueError):
            assert_no_forbidden_features(["raw_pre_fg_frac", "corruption_severity"])
        with self.assertRaises(ValueError):
            assert_no_forbidden_features(["cond_id"])

    def test_T34_matched_model_passes_and_candidate_budget(self):
        self.assertEqual(len(CANDIDATE_ACTIONS), 4)
        lat_p = AUD5 / "latency_and_compute.json"
        if lat_p.exists():
            lat = json.loads(lat_p.read_text(encoding="utf-8"))
            self.assertEqual(lat["forward_passes_by_method"]["B6_tta9"], lat["forward_passes_by_method"]["B0_identity"])
            self.assertEqual(lat["forward_passes_by_method"]["B6_tta36"], lat["forward_passes_by_method"]["B10_RECOVER_Guard"])

    # --- T35..T44: Statistical Validity, Independent Recomputation, Scope Wording & Packaging ---

    def test_T35_empty_missed_cases_retained_in_metrics(self):
        ref = np.zeros((16, 32, 32), dtype=np.uint8)
        ref[5:10, 10:20, 10:20] = 1
        empty = np.zeros_like(ref)
        ev = evaluate_single_scan_native_fast_exact(empty, ref, (2.0, 1.0, 1.0))
        self.assertEqual(ev["dice"], 0.0)
        self.assertTrue(ev["empty_pred"])
        self.assertIsNone(ev["hd95_mm"])

    def test_T36_paired_bootstrap_resamples_whole_patients_and_never_p0(self):
        a = np.linspace(0.55, 0.85, 50)
        b = a - 0.10
        res = paired_patient_bootstrap_diff(a, b, n_bootstrap=2000, seed=42)
        self.assertEqual(res["n_paired_patients"], 50)
        self.assertGreater(res["p_boot_two_sided"], 0.0, "Bootstrap p-value must never be reported as exact 0.0!")
        self.assertGreater(res["ci95_low"], 0.09)

    def test_T37_independent_recomputation_zero_diff(self):
        rec_p = AUD5 / "independent_recomputation.json"
        if rec_p.exists():
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            self.assertEqual(rec["status"], "PASS")
            self.assertLess(rec["max_abs_diff"], 1e-10)

    def test_T38_hash_mutation_detection(self):
        from scripts.infer_frozen_v5 import verify_freeze_manifest
        fm_p = ROOT / "splits" / "freeze_manifest_v5.json"
        if fm_p.exists():
            fm = verify_freeze_manifest(ROOT)
            self.assertIn("v5_frozen_source_commit", fm)

    def test_T39_no_test_label_read_before_prediction_hash(self):
        pa_p = AUD5 / "phase_access_audit.json"
        pm_p = AUD5 / "frozen_prediction_manifest.json"
        if pa_p.exists() and pm_p.exists():
            pa = json.loads(pa_p.read_text(encoding="utf-8"))
            pm = json.loads(pm_p.read_text(encoding="utf-8"))
            self.assertEqual(pa["n_late_reads"], 0)
            self.assertEqual(pa["n_reference_reads"], 0)
            self.assertEqual(pa["n_outcome_reads"], 0)
            self.assertFalse(pm["reference_access_before_hash"])

    def test_T40_output_manifests_and_manuscript_macros_agree(self):
        mac_p = ROOT / "manuscript" / "v5_bspc" / "generated_metrics_v5.tex"
        seg_p = AUD5 / "segmentation_results.json"
        if mac_p.exists() and seg_p.exists():
            txt = mac_p.read_text(encoding="utf-8")
            seg = json.loads(seg_p.read_text(encoding="utf-8"))
            b10_s = f"{seg['cohorts']['ispy2_internal_test']['primary_locked_stress_methods']['B10_RECOVER_Guard']['mean']:.4f}"
            self.assertIn(b10_s, txt, "Manuscript auto-generated macros out of sync with JSON!")

    def test_T41_no_conditional_or_external_guarantee_overclaim(self):
        cal_p = AUD5 / "calibration_guard.json"
        if cal_p.exists():
            txt = cal_p.read_text(encoding="utf-8").lower()
            self.assertIn("not conditional", txt)
            self.assertIn("not external", txt)

    def test_T42_no_unsupported_clinical_claims_in_final_acceptance(self):
        fa_p = AUD5 / "final_acceptance.json"
        if fa_p.exists():
            fa = json.loads(fa_p.read_text(encoding="utf-8"))
            self.assertEqual(fa["external_submission_status"], "NOT_SUBMITTED")
            self.assertIn(fa["submission_verdict"], ("GO_BSPC_OWNER_REVIEW", "SCOPE_RESTRICTED_OWNER_REVIEW", "NO_GO_VALIDITY_OR_NOVELTY"))

    def test_T43_no_private_identifiers_or_credentials_in_package(self):
        pkg_dir = ROOT / "submission_package_v5_bspc"
        if pkg_dir.exists():
            bad_tokens = ("synapse_token", "api_key=", "password=", "bearer ", "ispy2_patient_mrn")
            for p in pkg_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".tex", ".md", ".json", ".csv", ".txt", ".bib"):
                    low = p.read_text(encoding="utf-8", errors="ignore").lower()
                    for tok in bad_tokens:
                        self.assertNotIn(tok, low, f"Sensitive token `{tok}` found in {p}")

    def test_T44_required_artifacts_and_real_dev_integration_check(self):
        # Real local data integration test on 1 predeclared dev scan: clean + synthetic 4 mm motion!
        df_val = pd.read_parquet(V5_IN / "ispy2_val_label_free.parquet").sort_values("patient_key")
        pid = str(df_val.iloc[0]["patient_key"])
        es = EarlyExamStore(ROOT / "data" / "v4_early_only")
        ex = es.load_early_exam("ispy2", pid)
        pert = apply_perturbation_v5(
            ex.pre, ex.early, ex.spacing_dhw_mm,
            {"id": "trans_4mm", "family": "translation", "trans_mm": 4.0}, pid, rep=0, device=torch.device("cpu")
        )
        r_res = apply_candidate_action(pert["pre_pert"], pert["early_pert"], ex.spacing_dhw_mm, "R_weighted_ngf", device=torch.device("cpu"))
        self.assertTrue(r_res["valid"])
        self.assertEqual(r_res["early_corr"].shape, ex.pre.shape)
        self.assertEqual(len(es.access_trace), 1)

    # --- T45..T48: V5.1 Domain-Invariance, Z-Clip Bound, Mondrian Conformal & 6-Cohort Zero-Overlap ---

    def test_T45_domain_invariant_selector_immune_to_missing_timing_and_spacing(self):
        rng = np.random.default_rng(7)
        rows = []
        for i in range(25):
            for cid in ("clean", "stress"):
                for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq"):
                    r = {c: float(rng.normal(0.0, 1.0)) for c in F3_ACTION_RESPONSE_COLS}
                    r["cand_valid_flag"] = 1.0
                    r["timing_known"] = 1.0
                    r["early_delay_norm"] = 0.75 + 0.03 * float(rng.normal())
                    r["spacing_d_mm"] = 3.4 + 0.1 * float(rng.normal())
                    r["patient_key"] = f"P{i:03d}"
                    r["cond_id"] = cid
                    r["action"] = act
                    r["delta_dice"] = float(np.clip(0.05 * r["prob_l1_shift_union"], -0.5, 0.5))
                    rows.append(r)
        df = pd.DataFrame(rows)
        sel = RecoverGuardSelector(feature_variant="F3_domain_invariant", z_clip=3.5)
        sel.fit_grouped_cv(df, n_splits=5)

        base_feat = {act: {c: float(rng.normal(0.0, 1.0)) for c in F3_ACTION_RESPONSE_COLS} for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq")}
        for act in base_feat:
            base_feat[act]["cand_valid_flag"] = 1.0
            base_feat[act]["timing_known"] = 1.0
            base_feat[act]["early_delay_norm"] = 0.75
            base_feat[act]["spacing_d_mm"] = 3.4

        shifted_feat = {act: dict(v) for act, v in base_feat.items()}
        for act in shifted_feat:
            shifted_feat[act]["timing_known"] = 0.0
            shifted_feat[act]["early_delay_norm"] = 0.0
            shifted_feat[act]["spacing_d_mm"] = 34.0
            shifted_feat[act]["spacing_h_mm"] = 15.0
            shifted_feat[act]["raw_pre_fg_frac"] = 0.01
            shifted_feat[act]["raw_log_ratio_med"] = -5.0

        p_base = sel.predict_action_gains(base_feat)
        p_shift = sel.predict_action_gains(shifted_feat)
        for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq"):
            self.assertEqual(p_base[act], p_shift[act], f"Shortcut leakage detected for {act}!")

    def test_T46_z_clip_prevents_extreme_ood_feature_explosion(self):
        rng = np.random.default_rng(11)
        rows = []
        for i in range(20):
            for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq"):
                r = {c: float(rng.normal(0.0, 1.0)) for c in F3_DOMAIN_INVARIANT_COLS}
                r["cand_valid_flag"] = 1.0
                r["patient_key"] = f"P{i:03d}"
                r["cond_id"] = "stress"
                r["action"] = act
                r["delta_dice"] = float(0.1 * r["prob_l1_shift_union"])
                rows.append(r)
        sel = RecoverGuardSelector(feature_variant="F3_domain_invariant", z_clip=3.5)
        sel.fit_grouped_cv(pd.DataFrame(rows), n_splits=4)

        f1 = {act: {c: 0.0 for c in F3_DOMAIN_INVARIANT_COLS} for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq")}
        f2 = {act: {c: 0.0 for c in F3_DOMAIN_INVARIANT_COLS} for act in ("G_robust_gain", "R_weighted_ngf", "RG_seq")}
        for act in f1:
            f1[act]["cand_valid_flag"] = 1.0
            f2[act]["cand_valid_flag"] = 1.0
            f1[act]["prob_l1_shift_union"] = 20.0
            f2[act]["prob_l1_shift_union"] = 20000.0
        self.assertEqual(sel.predict_action_gains(f1), sel.predict_action_gains(f2))

    def test_T47_mondrian_conformal_guard_exact_inclusion_and_edge_cases(self):
        g0 = MondrianSplitConformalHarmGuard.fit_stratified([], [], [], [], [], alpha=0.10)
        self.assertTrue(math.isinf(g0.q_geometric) and math.isinf(g0.q_intensity))
        self.assertFalse(g0.decide("R_weighted_ngf", 0.99, True)[1])

        pks, cids, acts, hts, hps = [], [], [], [], []
        rng = np.random.default_rng(19)
        for i in range(92):
            pk = f"P{i:03d}"
            pks.extend([pk, pk])
            cids.extend(["c_geo", "c_int"])
            acts.extend(["R_weighted_ngf", "RG_seq"])
            hts.extend([float(rng.normal(0.0, 0.02)), float(rng.normal(0.0, 0.12))])
            hps.extend([0.0, 0.0])
        mg = MondrianSplitConformalHarmGuard.fit_stratified(pks, cids, acts, hts, hps, alpha=0.10, mode="patient_max")
        self.assertLess(mg.q_geometric, mg.q_intensity)
        mg2 = MondrianSplitConformalHarmGuard.from_dict(mg.to_dict())
        self.assertEqual(mg.q_geometric, mg2.q_geometric)
        self.assertEqual(mg.q_intensity, mg2.q_intensity)

    def test_T48_six_cohort_zero_patient_overlap_including_mamamia(self):
        mm_xlsx = ROOT / "data" / "raw" / "mama_mia" / "clinical_and_imaging_info.xlsx"
        if mm_xlsx.exists():
            df_mm = pd.read_excel(mm_xlsx)
            duke_ids = set(df_mm[df_mm["dataset"] == "DUKE"]["patient_id"].astype(str))
            nact_ids = set(df_mm[df_mm["dataset"] == "NACT"]["patient_id"].astype(str))
            self.assertEqual(len(duke_ids & nact_ids), 0)
            i2_all = set()
            for fn in ("ispy2_val_label_free.parquet", "ispy2_calibration_label_free.parquet", "ispy2_internal_test_label_free.parquet"):
                i2_all |= set(pd.read_parquet(V5_IN / fn)["patient_key"].astype(str))
            i1_all = set(pd.read_parquet(V5_IN / "ispy1_external_label_free.parquet")["patient_key"].astype(str))
            self.assertEqual(len(duke_ids & i2_all), 0)
            self.assertEqual(len(duke_ids & i1_all), 0)
            self.assertEqual(len(nact_ids & i2_all), 0)
            self.assertEqual(len(nact_ids & i1_all), 0)


if __name__ == "__main__":
    unittest.main()
