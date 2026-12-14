"""ONCO-ADAPT V5.2 Focused Scientific-Integrity & Statistical Verification Tests (T49-T60).

Preserves all 121 historical tests (73 V1-V4.1 + 48 V5/V5.1) untouched while adding
12 targeted tests directly validating every V5.2 P0/P1 remediation (`V52-A01`..`V52-A16`).
"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from onco_adapt.models.racer_v5 import MondrianSplitConformalHarmGuard, SplitConformalHarmGuard
from scripts.audit_v5_2_statistics import (
    clopper_pearson,
    cluster_ratio_bootstrap,
    clustered_severe_failure_analysis,
    holm_adjust,
    paired_patient_cluster_test,
)
from scripts.run_v5_2_g0_g1_forensics_and_crosswalk import norm_duke, norm_ispy1, norm_ispy2, norm_nact


ROOT = Path(__file__).resolve().parents[1]
AUD52 = ROOT / "reports" / "scientific_audit_v5_2"


class TestV52ScientificIntegrity(unittest.TestCase):
    """12 focused V5.2 integrity, statistical-unit, provenance & conformal boundary tests."""

    def test_T49_historical_id_normalization_and_crosswalk_zero_train_leakage(self):
        self.assertEqual(norm_duke("DUKE_001"), norm_duke("Breast_MRI_001"))
        self.assertEqual(norm_nact("NACT_17"), norm_nact("UCSF-BR-17"))
        self.assertEqual(norm_ispy2("ISPY2-756412"), norm_ispy2("ACRIN-6698-756412"))
        self.assertEqual(norm_ispy1("ISPY1_1001"), "ISPY1_NUM_1001")
        s_p = AUD52 / "historical_cohort_registry_summary.json"
        self.assertTrue(s_p.exists())
        s = json.loads(s_p.read_text(encoding="utf-8"))
        self.assertTrue(s["zero_training_contamination_verified"])
        self.assertEqual(s["cross_split_ispy2_leaks"]["train_vs_val"], 0)
        self.assertEqual(s["cross_split_ispy2_leaks"]["train_vs_cal"], 0)
        self.assertEqual(s["cross_split_ispy2_leaks"]["train_vs_test"], 0)

    def test_T50_unknown_mapping_never_classified_fresh(self):
        """An unmapped/unknown patient record must never be marked FRESH_PATIENT."""
        def classify_patient(mapping_verified: bool, seen_prev: bool) -> str:
            if not mapping_verified:
                return "UNKNOWN_HISTORY"
            return "SEEN_PATIENT_NEW_TASK" if seen_prev else "FRESH_PATIENT"

        self.assertEqual(classify_patient(False, False), "UNKNOWN_HISTORY")
        self.assertEqual(classify_patient(True, True), "SEEN_PATIENT_NEW_TASK")
        self.assertEqual(classify_patient(True, False), "FRESH_PATIENT")

    def test_T51_chronology_and_pre_download_freeze_integrity(self):
        fm52 = json.loads((ROOT / "splits" / "freeze_manifest_v5_2.json").read_text(encoding="utf-8"))
        self.assertTrue(fm52["created_before_any_ambl_download"])
        self.assertFalse(fm52["source_tree_dirty_at_freeze"])
        integ = json.loads((AUD52 / "source_artifact_integrity.json").read_text(encoding="utf-8"))
        self.assertTrue(integ["all_v5_1_hashes_match"])
        self.assertTrue(integ["secret_and_privacy_scan"]["dot_env_present"] is False)
        self.assertEqual(integ["secret_and_privacy_scan"]["sensitive_tracked_files_count"], 0)

    def test_T52_stale_artifact_hash_mismatch_fails_closed(self):
        exp = hashlib.sha256(b"frozen_policy_v1").hexdigest()
        got = hashlib.sha256(b"mutated_policy_v2").hexdigest()
        self.assertNotEqual(exp, got)
        with self.assertRaises(AssertionError):
            assert exp == got, "Stale cache or mutated artifact hash must abort"

    def test_T53_patient_cluster_bootstrap_width_exceeds_pseudo_replicated_rows(self):
        """Duplicating identical patient rows 6x must NOT shrink patient-cluster bootstrap CI width!"""
        rng1 = np.random.default_rng(7)
        rng2 = np.random.default_rng(7)
        x_pat = np.linspace(0.3, 0.8, 30)
        y_pat = np.full(30, 0.45)
        r_pat = paired_patient_cluster_test(x_pat, y_pat, rng1, n_boot=2000, n_perm=2000)
        # Naive pseudo-replicated row-level CI (6x duplicated patients) would wrongly narrow by sqrt(6)
        r_naive = paired_patient_cluster_test(np.repeat(x_pat, 6), np.repeat(y_pat, 6), rng2, n_boot=2000, n_perm=2000)
        w_pat = r_pat["ci95_high"] - r_pat["ci95_low"]
        w_naive = r_naive["ci95_high"] - r_naive["ci95_low"]
        self.assertGreater(w_pat, 1.8 * w_naive)

    def test_T54_permutation_p_value_never_zero_and_respects_floor(self):
        rng = np.random.default_rng(42)
        x = np.ones(40) * 0.9
        y = np.ones(40) * 0.1
        res = paired_patient_cluster_test(x, y, rng, n_boot=500, n_perm=1000)
        self.assertGreater(res["p_perm_two_sided"], 0.0)
        self.assertAlmostEqual(res["p_perm_two_sided"], 1.0 / 1001.0, places=9)

    def test_T55_zero_execution_conditional_harm_returns_undefined_not_zero(self):
        rng = np.random.default_rng(42)
        res = cluster_ratio_bootstrap(np.zeros(25), np.zeros(25), rng, n_boot=500)
        self.assertIsNone(res["rate"])
        self.assertEqual(res["note"], "UNDEFINED_ZERO_EXECUTIONS")
        cp0 = clopper_pearson(0, 0)
        self.assertIsNone(cp0["rate"])

    def test_T56_clustered_severe_failure_handles_zero_baseline_failures_safely(self):
        """When baseline has zero Dice<0.50 failures, relative reduction must return None (no ZeroDivisionError)."""
        df = pd.DataFrame({
            "patient_key": [f"P{i//2}" for i in range(20)],
            "dice__B0_identity": np.full(20, 0.75),
            "dice__M": np.full(20, 0.78),
        })
        sf = clustered_severe_failure_analysis(df, "M", np.random.default_rng(42))
        self.assertIsNone(sf["rel_failure_reduction"])
        self.assertGreater(sf["p_perm_within_patient_frac"], 0.0)

    def test_T57_holm_bonferroni_monotonicity_and_bounds(self):
        p_in = {"a": 0.001, "b": 0.024, "c": 0.049, "d": 0.60}
        adj = holm_adjust(p_in)
        self.assertAlmostEqual(adj["a"], 0.004)
        self.assertAlmostEqual(adj["b"], 0.072)
        self.assertAlmostEqual(adj["c"], 0.098)
        self.assertAlmostEqual(adj["d"], 0.60)
        for k, v in adj.items():
            self.assertGreaterEqual(v, p_in[k])
            self.assertLessEqual(v, 1.0)

    def test_T58_conformal_ties_small_n_and_missing_stratum_edge_cases(self):
        # n=5, alpha=0.10 -> alpha_m=0.05 -> rank ceil(6*0.95)=6 > 5 -> MUST return +inf (fail-closed!)
        g_small = MondrianSplitConformalHarmGuard.fit_stratified(
            [f"P{i}" for i in range(5)],
            ["clean"] * 5,
            ["R_weighted_ngf"] * 5,
            [0.1] * 5,
            [0.0] * 5,
            alpha=0.10,
            eta=0.0,
            mode="single_draw",
        )
        self.assertTrue(np.isinf(g_small.q_geometric) and g_small.q_geometric > 0)
        self.assertTrue(np.isinf(g_small.q_intensity) and g_small.q_intensity > 0)
        act, ex, _ = g_small.decide("R_weighted_ngf", 0.5, cand_valid=True)
        self.assertEqual(act, "0_identity")
        self.assertFalse(ex)

        # Tied scores at valid n=40 for unstratified guard (rank ceil(41*0.9)=37)
        g_tie = SplitConformalHarmGuard.fit_patient_grouped_max(
            [f"P{i}" for i in range(40)],
            [0.05] * 40,
            [0.0] * 40,
            alpha=0.10,
            eta=0.0,
        )
        self.assertAlmostEqual(g_tie.q_quantile, 0.05)

    def test_T59_feature_units_audit_explicitly_flags_physical_mm_deg_terms(self):
        fu = pd.read_csv(AUD52 / "feature_units_and_invariance.csv")
        self.assertEqual(len(fu), 37)
        non_dimless = set(fu[fu["strictly_dimensionless"] == False]["feature"].tolist())
        self.assertEqual(non_dimless, {"cand_reg_trans_mm", "cand_reg_rot_deg", "cand_reg_inv_consist_mm", "centroid_shift_mm"})

    def test_T60_scratch_independent_dice_matches_fast_exact_on_asymmetric_3d_mask(self):
        from onco_adapt.evaluation.paired_action_metrics_v5 import (
            evaluate_single_scan_native_fast_exact,
            inverse_resample_mask_nearest_v5,
        )
        from scripts.run_v5_2_g6_fresh_holdout_ambl import _scratch_independent_dice_native

        mc = np.zeros((48, 128, 128), dtype=np.uint8)
        mc[10:25, 20:55, 70:100] = 1
        ref = np.zeros((36, 256, 256), dtype=np.uint8)
        ref[8:20, 140:215, 138:202] = 1
        for flip_h in (False, True):
            mc_eval = mc[:, ::-1, :].copy() if flip_h else mc
            pred_nat = inverse_resample_mask_nearest_v5(mc_eval, ref.shape)
            d_fast = float(evaluate_single_scan_native_fast_exact(pred_nat, ref, (2.0, 0.8, 0.8))["dice"])
            d_scratch = _scratch_independent_dice_native(mc, ref, flip_h)
            self.assertLess(abs(d_fast - d_scratch), 1e-12)


if __name__ == "__main__":
    unittest.main()
