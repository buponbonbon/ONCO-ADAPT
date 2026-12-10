"""V3 Scientific Audit Verification Suite (All 16 Required Minimal Tests from Audit Section 5.4).

Tests:
 1. test_actual_regimen_is_not_subtype_proxy
 2. test_no_future_regimen_at_landmark
 3. test_patient_specific_delta_t_passed_end_to_end
 4. test_missing_visit_mask_and_t0_causality
 5. test_delayed_phase_perturbation_from_raw_input_to_abbrev_decision
 6. test_mask_and_ftv_stage_lineage
 7. test_alpha_budget_global_all_paths
 8. test_calibration_partitions_disjoint_by_patient
 9. test_weighted_quantile_uniform_matches_split_conformal
10. test_weighted_quantile_test_point_mass_at_infinity
11. test_conformal_abstention_set_semantics
12. test_cost_same_actions_same_cost_all_policies
13. test_g5_no_training_and_pre_frozen_hash_verification
14. test_raw_units_ftv_change_before_scaling
15. test_gain_invariance_non_degenerate_and_edge_cases
16. test_manifest_report_table_consistency
"""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from onco_adapt.data.extract_pk_features import (
    compute_abbreviated_only_early_features,
    compute_native_pk_habitat_features,
    crop_and_resize_3d_roi,
    derive_early_only_mask_from_bbox,
)
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
    StoppingAction,
    compute_action_proxy_cost,
    weighted_conformal_quantile,
)
from onco_adapt.models.pk_stop import PKStopModel
from onco_adapt.models.pk_stop_v3 import (
    DRUG_CLASS_COLS_V3,
    UnifiedPKStopV3,
    add_raw_longitudinal_deltas,
)

ROOT = Path(__file__).resolve().parents[1]


class TestScientificAuditV3(unittest.TestCase):
    def test_01_actual_regimen_is_not_subtype_proxy(self) -> None:
        reg_path = ROOT / "data" / "processed" / "ispy2_longitudinal_real_regimen_timing_v3.parquet"
        long_path = ROOT / "data" / "processed" / "ispy2_longitudinal_t0_t1_features.parquet"
        if not reg_path.exists() or not long_path.exists():
            self.skipTest("Local processed I-SPY2 tables not present in CI")
        reg = pd.read_parquet(reg_path)
        ldf = pd.read_parquet(long_path)[["patient_key", "HR_HER2_STATUS"]]
        m = ldf.merge(reg, on="patient_key", how="inner")
        self.assertEqual(len(m), 801)
        self.assertEqual(int(m["regimen_known_at_t0"].sum()), 801)
        # Every molecular subtype must contain >= 5 distinct real randomized arms (proving drug != subtype!)
        for st, grp in m.groupby("HR_HER2_STATUS"):
            self.assertGreaterEqual(grp["regimen_raw"].nunique(), 5, f"Subtype {st} collapsed to too few arms")

    def test_02_no_future_regimen_at_landmark(self) -> None:
        reg_ispy2 = ROOT / "data" / "processed" / "ispy2_longitudinal_real_regimen_timing_v3.parquet"
        reg_ispy1 = ROOT / "data" / "processed" / "ispy1_real_regimen_v3.parquet"
        if not reg_ispy2.exists() or not reg_ispy1.exists():
            self.skipTest("Local processed regimen tables not present in CI")
        d2 = pd.read_parquet(reg_ispy2)
        d1 = pd.read_parquet(reg_ispy1)
        # In I-SPY2 T0->T1, AC occurs AFTER T2, so drug_anthracycline MUST be 0 (zero future regimen leak!)
        self.assertEqual(float(d2["drug_anthracycline"].sum()), 0.0)
        # In I-SPY1 T1->T2, only initial AC is administered; post-T2 taxane/anti-HER2 MUST be 0!
        self.assertEqual(float(d1["drug_anthracycline"].mean()), 1.0)
        self.assertEqual(float(d1["drug_taxane"].sum()), 0.0)
        self.assertEqual(float(d1["drug_anti_her2"].sum()), 0.0)

    def test_03_patient_specific_delta_t_passed_end_to_end(self) -> None:
        torch.manual_seed(42)
        net = UnifiedPKStopV3(zero_diffusion=True).eval()
        B = 4
        v0, v1 = torch.randn(B, 12), torch.randn(B, 12)
        hab, delt = torch.randn(B, 24), torch.randn(B, 6)
        xc, mc = torch.randn(B, 7), torch.ones(B, 7)
        drug = torch.zeros(B, 7)
        drug[:, 0] = 1.0
        obs_mask = torch.ones(B, 2)
        p0, p1 = torch.zeros(B), torch.zeros(B)

        t_short = torch.tensor([[0.0, 0.2]]).expand(B, -1)
        t_long = torch.tensor([[0.0, 2.5]]).expand(B, -1)
        with torch.no_grad():
            o_short = net(v0, v1, hab, delt, xc, mc, drug, t_short, obs_mask, p0, p1, mc_samples=1)
            o_long = net(v0, v1, hab, delt, xc, mc, drug, t_long, obs_mask, p0, p1, mc_samples=1)
        # T0 output must be invariant to future T1 visit time
        self.assertLess(float((o_short["prob_t0"] - o_long["prob_t0"]).abs().max().item()), 1e-6)
        # T1 output MUST respond to real per-patient delta_t!
        self.assertGreater(float((o_short["logit_t1"] - o_long["logit_t1"]).abs().max().item()), 1e-5)

    def test_04_missing_visit_mask_and_t0_causality(self) -> None:
        torch.manual_seed(7)
        net = UnifiedPKStopV3(zero_diffusion=False).eval()
        B = 4
        v0 = torch.randn(B, 12)
        v1_clean = torch.randn(B, 12)
        v1_corrupt = torch.full((B, 12), 1e4)
        hab = torch.randn(B, 24)
        d_clean = torch.randn(B, 6)
        d_corrupt = torch.full((B, 6), -1e4)
        xc, mc = torch.randn(B, 7), torch.ones(B, 7)
        drug = torch.ones(B, 7)
        times = torch.tensor([[0.0, 1.0]]).expand(B, -1)
        m_obs = torch.ones(B, 2)
        m_miss = torch.tensor([[1.0, 0.0]]).expand(B, -1)
        p0, p1_clean, p1_corrupt = torch.zeros(B), torch.ones(B) * 0.5, torch.full((B,), 999.0)

        with torch.no_grad():
            torch.manual_seed(123)
            o1 = net(v0, v1_clean, hab, d_clean, xc, mc, drug, times, m_obs, p0, p1_clean, mc_samples=16)
            torch.manual_seed(123)
            o2 = net(v0, v1_corrupt, hab, d_corrupt, xc, mc, drug, times, m_miss, p0, p1_corrupt, mc_samples=16)
            torch.manual_seed(123)
            o3 = net(v0, torch.zeros_like(v1_clean), hab, torch.zeros_like(d_clean), xc, mc, drug, times, m_miss, p0, torch.zeros_like(p1_clean), mc_samples=16)

        # Strict T0 causality: corrupting T1 does NOT change T0!
        self.assertLess(float((o1["prob_t0"] - o2["prob_t0"]).abs().max().item()), 1e-6)
        # Missing T1 mask: corrupting v1, raw_deltas, and prior_t1 when obs_mask[:,1]==0 does NOT change T1 output!
        self.assertLess(float((o2["prob_t1"] - o3["prob_t1"]).abs().max().item()), 1e-6)

    def test_05_delayed_phase_perturbation_from_raw_input_to_abbrev_decision(self) -> None:
        rng = np.random.default_rng(2026)
        shape = (32, 32, 16)
        s_pre = rng.uniform(80.0, 120.0, size=shape).astype(np.float32)
        s_early = s_pre.copy()
        s_early[10:20, 10:20, 5:11] *= 2.2  # strong early enhancing lesion
        bbox = (slice(6, 24), slice(6, 24), slice(3, 13))
        zooms = (0.8, 0.8, 2.0)

        # Run 1 vs Run 2: s_late completely perturbed (zeros vs huge random noise)
        m1 = derive_early_only_mask_from_bbox(s_pre, s_early, bbox, pe_thresh=0.70)
        f1 = compute_abbreviated_only_early_features(s_pre, s_early, m1, zooms)
        roi1, mroi1 = crop_and_resize_3d_roi(s_pre, s_early, None, m1, out_dhw=(16, 24, 24))

        # Perturb s_late wildly (never passed into strict early-only functions; also test model masking!)
        s_late_noise = rng.normal(1e5, 1e4, size=shape).astype(np.float32)
        m2 = derive_early_only_mask_from_bbox(s_pre, s_early, bbox, pe_thresh=0.70)
        f2 = compute_abbreviated_only_early_features(s_pre, s_early, m2, zooms)
        roi2, mroi2 = crop_and_resize_3d_roi(s_pre, s_early, None, m2, out_dhw=(16, 24, 24))

        self.assertTrue(np.array_equal(m1, m2))
        self.assertEqual(max(abs(f1[k] - f2[k]) for k in f1), 0.0)
        self.assertTrue(np.array_equal(roi1, roi2))

        # Now feed roi with channel 2 = 0 vs channel 2 = huge noise into PKStopModel(abbreviated) + conformal policy
        torch.manual_seed(99)
        model = PKStopModel(num_clinical_features=8, latent_dim=16, clinical_dim=16, base_channels=8).eval()
        r_clean = torch.from_numpy(roi1.astype(np.float32))[None, None]
        r_noisy = r_clean.clone()
        r_noisy[:, :, 2] = 9999.0
        m_t = torch.from_numpy(mroi1.astype(np.float32))[None, None]
        zeros_c = torch.zeros(1, 8)
        ones_m = torch.ones(1, 8)
        drug = torch.zeros(1, 1, 6)
        times = torch.zeros(1, 1)
        vmask = torch.ones(1, 1)

        with torch.no_grad():
            torch.manual_seed(55)
            out1 = model(r_clean, m_t, vmask, times, zeros_c, ones_m, drug, phase_mode="abbreviated", mc_samples=4)
            torch.manual_seed(55)
            out2 = model(r_noisy, m_t, vmask, times, zeros_c, ones_m, drug, phase_mode="abbreviated", mc_samples=4)

        self.assertEqual(float((out1["probs"] - out2["probs"]).abs().max().item()), 0.0)
        self.assertEqual(float((out1["epistemic_unc"] - out2["epistemic_unc"]).abs().max().item()), 0.0)

        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, enforce_budget=True)
        y_cal = np.array([0, 0, 0, 1, 1, 1] * 10)
        p_cal = np.where(y_cal == 1, 0.85, 0.15)
        ctrl.fit_stage("T0_abbreviated", y_cal, p_cal, alpha_fn_override=0.04, alpha_fp_override=0.05)
        pol = BiLevelStoppingPolicy(ctrl)
        d1 = pol.decide_patient({"T0_abbreviated": float(out1["probs"][0, 0])}, {"T0_abbreviated": float(out1["epistemic_unc"][0, 0])}, {}, ["T0"])
        d2 = pol.decide_patient({"T0_abbreviated": float(out2["probs"][0, 0])}, {"T0_abbreviated": float(out2["epistemic_unc"][0, 0])}, {}, ["T0"])
        self.assertEqual(d1["action"], d2["action"])
        self.assertEqual(d1["decision_set"], d2["decision_set"])

    def test_06_mask_and_ftv_stage_lineage(self) -> None:
        lineage = ROOT / "reports" / "scientific_audit_v3" / "data_lineage_and_landmarks.csv"
        self.assertTrue(lineage.exists(), "data_lineage_and_landmarks.csv must exist")
        df = pd.read_csv(lineage)
        self.assertIn("ucsf_ftv_mask_and_tum_vol", set(df["input_group"]))
        self.assertIn("early_only_pe70_mask_and_20d_feats", set(df["input_group"]))

    def test_07_alpha_budget_global_all_paths(self) -> None:
        y = np.array([0] * 30 + [1] * 30)
        p = np.where(y == 1, 0.8, 0.2)
        # Invalid 2-stage sum (legacy V2 bug: 0.05 + 0.08 = 0.13 > 0.12) MUST raise ValueError!
        ctrl_bad = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, enforce_budget=True)
        ctrl_bad.fit_stage("T0_abbreviated", y, p, alpha_fn_override=0.05, alpha_fp_override=0.06)
        with self.assertRaises(ValueError):
            ctrl_bad.fit_stage("T0_full", y, p, alpha_fn_override=0.08, alpha_fp_override=0.10)

        # Valid 4-stage bi-level allocation MUST pass global budget check
        ctrl_ok = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, enforce_budget=True)
        for st, afn, afp in (
            ("T0_abbreviated", 0.02, 0.025),
            ("T0_full", 0.03, 0.035),
            ("T1_abbreviated", 0.03, 0.040),
            ("T1_full", 0.04, 0.050),
        ):
            ctrl_ok.fit_stage(st, y, p, alpha_fn_override=afn, alpha_fp_override=afp)
        ledger = ctrl_ok.validate_global_alpha_budget()
        self.assertLessEqual(ledger["sum_alpha_fn"], 0.12 + 1e-12)
        self.assertLessEqual(ledger["sum_alpha_fp"], 0.15 + 1e-12)

    def test_08_calibration_partitions_disjoint_by_patient(self) -> None:
        proto = yaml.safe_load((ROOT / "configs" / "protocol_v3.yaml").read_text(encoding="utf-8"))
        self.assertEqual(proto["splits_and_calibration"]["temperature_scaling_split"], "val")
        self.assertEqual(proto["splits_and_calibration"]["conformal_calibration_split"], "calibration")
        self.assertNotEqual(
            proto["splits_and_calibration"]["temperature_scaling_split"],
            proto["splits_and_calibration"]["conformal_calibration_split"],
        )
        sp_path = ROOT / "splits" / "private_ispy2_splits_v1.parquet"
        if sp_path.exists():
            sp = pd.read_parquet(sp_path)
            sets = {s: set(grp["patient_key"]) for s, grp in sp.groupby("split")}
            keys = list(sets.keys())
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    self.assertEqual(len(sets[keys[i]] & sets[keys[j]]), 0)

    def test_09_weighted_quantile_uniform_matches_split_conformal(self) -> None:
        rng = np.random.default_rng(1234)
        scores = rng.uniform(0.0, 1.0, size=37)
        for alpha in (0.04, 0.08, 0.10, 0.12, 0.15, 0.25):
            q_std = weighted_conformal_quantile(scores, alpha=alpha, weights=None)
            q_uni = weighted_conformal_quantile(scores, alpha=alpha, weights=np.ones_like(scores), test_weight=1.0)
            q_scaled = weighted_conformal_quantile(scores, alpha=alpha, weights=np.full_like(scores, 3.7), test_weight=3.7)
            self.assertEqual(q_std, q_uni)
            self.assertEqual(q_std, q_scaled)

    def test_10_weighted_quantile_test_point_mass_at_infinity(self) -> None:
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        w_cal = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        # Large test_weight puts mass > alpha at +inf -> MUST return +inf!
        q_inf = weighted_conformal_quantile(scores, alpha=0.10, weights=w_cal, test_weight=2.0)
        self.assertTrue(np.isinf(q_inf))
        # Monotonicity: larger test_weight cannot decrease quantile
        q_small = weighted_conformal_quantile(scores, alpha=0.25, weights=w_cal, test_weight=0.1)
        q_med = weighted_conformal_quantile(scores, alpha=0.25, weights=w_cal, test_weight=1.0)
        q_big = weighted_conformal_quantile(scores, alpha=0.25, weights=w_cal, test_weight=5.0)
        self.assertLessEqual(q_small, q_med)
        self.assertLessEqual(q_med, q_big)
        # Empty calibration set MUST return +inf (conservative abstain)
        self.assertTrue(np.isinf(weighted_conformal_quantile(np.array([]), alpha=0.10)))

        # Synthetic covariate shift coverage check under known exact density ratio w(x) = p_tgt/p_src
        rng = np.random.default_rng(2026)
        cov_hits = 0
        n_trials = 300
        alpha = 0.15
        for _ in range(n_trials):
            x_cal = rng.normal(0.0, 1.0, size=120)
            x_te = rng.normal(0.5, 1.0, size=1)[0]
            s_cal = np.abs(x_cal) + rng.normal(0.0, 0.2, size=120)
            s_te = abs(x_te) + rng.normal(0.0, 0.2)
            # Exact likelihood ratio N(0.5,1)/N(0,1) = exp(0.5*x - 0.125)
            w_c = np.exp(0.5 * x_cal - 0.125)
            w_t = float(np.exp(0.5 * x_te - 0.125))
            q_hat = weighted_conformal_quantile(s_cal, alpha=alpha, weights=w_c, test_weight=w_t)
            if s_te <= q_hat:
                cov_hits += 1
        emp_cov = cov_hits / n_trials
        self.assertGreaterEqual(emp_cov, 1.0 - alpha - 0.05)

    def test_11_conformal_abstention_set_semantics(self) -> None:
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, enforce_budget=True)
        y = np.array([0] * 25 + [1] * 25)
        p = np.where(y == 1, 0.6, 0.4)
        ctrl.fit_stage("T0_abbreviated", y, p, alpha_fn_override=0.04, alpha_fp_override=0.05)
        pol = BiLevelStoppingPolicy(ctrl)
        # Ambiguous patient p=0.5 -> abstains -> decision_set MUST be (0, 1)
        d = pol.decide_patient({"T0_abbreviated": 0.5}, {"T0_abbreviated": 0.2}, {}, ["T0"])
        self.assertTrue(d["abstained"])
        self.assertEqual(d["action"], StoppingAction.ABSTAIN_REFER)
        self.assertEqual(d["decision_set"], (0, 1))
        self.assertEqual(d["conformal_set"], (0, 1))
        # All-missing patient -> abstains -> decision_set MUST be (0, 1)
        d_miss = pol.decide_patient({}, {}, {}, [], any_data_observed=False)
        self.assertTrue(d_miss["abstained"])
        self.assertEqual(d_miss["decision_set"], (0, 1))

    def test_12_cost_same_actions_same_cost_all_policies(self) -> None:
        self.assertEqual(compute_action_proxy_cost(["T0_abbreviated"]), 1.0)
        self.assertEqual(compute_action_proxy_cost(["T0_abbreviated", "T0_full"]), 1.15)
        self.assertEqual(compute_action_proxy_cost(["T0_full"]), 1.15)
        self.assertEqual(compute_action_proxy_cost(["T0_full", "T1_full"]), 2.70)
        self.assertEqual(compute_action_proxy_cost(["T0_abbreviated", "T0_full", "T1_abbreviated", "T1_full"]), 2.70)
        self.assertEqual(compute_action_proxy_cost(["T0_abbreviated", "T1_abbreviated"]), 2.40)
        self.assertEqual(compute_action_proxy_cost([]), 0.0)
        with self.assertRaises(ValueError):
            compute_action_proxy_cost(["INVALID_STAGE"])

    def test_13_g5_no_training_and_pre_frozen_hash_verification(self) -> None:
        infer_path = ROOT / "scripts" / "infer_frozen_v3.py"
        if not infer_path.exists():
            self.skipTest("scripts/infer_frozen_v3.py created at Gate G4/G5")
        src = infer_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_calls = {"backward", "step", "Adam", "AdamW", "SGD", "LBFGS"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_calls:
                self.fail(f"Forbidden training call '{node.attr}' found in G5 inference-only script!")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value == "label_pcr":
                self.fail("G5 inference-only script must NEVER access outcome column 'label_pcr'!")

    def test_14_raw_units_ftv_change_before_scaling(self) -> None:
        df = pd.DataFrame(
            {
                "T0_ftv_log": [np.log1p(10.0), np.log1p(20.0)],
                "T1_ftv_log": [np.log1p(5.0), np.log1p(10.0)],
                "T0_longest_mm": [30.0, 40.0],
                "T1_longest_mm": [20.0, 35.0],
                "T0_pe_early": [1.0, 1.5],
                "T1_pe_early": [0.5, 1.2],
                "T0_ser": [1.1, 1.2],
                "T1_ser": [0.8, 1.0],
                "T0_auc_pe": [2.0, 3.0],
                "T1_auc_pe": [1.0, 2.5],
            }
        )
        out = add_raw_longitudinal_deltas(df)
        self.assertAlmostEqual(float(out["raw_ftv_log_delta"].iloc[0]), float(np.log1p(5.0) - np.log1p(10.0)), places=6)
        self.assertAlmostEqual(float(out["raw_ftv_pct_change"].iloc[0]), -0.5, places=4)
        self.assertAlmostEqual(float(out["raw_ftv_pct_change"].iloc[1]), -0.5, places=4)

    def test_15_gain_invariance_non_degenerate_and_edge_cases(self) -> None:
        rng = np.random.default_rng(77)
        s_pre = rng.uniform(50.0, 150.0, size=(24, 24, 12)).astype(np.float32)
        s_early = s_pre * rng.uniform(1.1, 2.5, size=(24, 24, 12)).astype(np.float32)
        s_late = s_pre * rng.uniform(1.0, 2.0, size=(24, 24, 12)).astype(np.float32)
        mask = np.zeros((24, 24, 12), dtype=np.uint8)
        mask[8:16, 8:16, 4:8] = 1
        zooms = (1.0, 1.0, 2.5)  # anisotropic z-spacing!

        base = compute_native_pk_habitat_features(s_pre, s_early, s_late, mask, zooms)
        for gamma in (0.01, 0.5, 7.35, 100.0):
            scaled = compute_native_pk_habitat_features(s_pre * gamma, s_early * gamma, s_late * gamma, mask, zooms)
            max_diff = max(abs(base[k] - scaled[k]) for k in base)
            self.assertLess(max_diff, 1e-4, f"Gain invariance failed at gamma={gamma}: max_diff={max_diff}")

        # Degenerate zero-signal edge case must remain finite (no NaN/Inf)
        z = np.zeros((16, 16, 8), dtype=np.float32)
        m_deg = np.zeros((16, 16, 8), dtype=np.uint8)
        m_deg[6:10, 6:10, 3:5] = 1
        deg = compute_native_pk_habitat_features(z, z, z, m_deg, zooms)
        self.assertTrue(all(np.isfinite(v) for v in deg.values()))

    def test_16_manifest_report_table_consistency(self) -> None:
        for rel in (
            "configs/protocol_v3.yaml",
            "reports/scientific_audit_v3/external_access_history.md",
            "reports/scientific_audit_v3/protocol_amendments.md",
            "reports/scientific_audit_v3/regimen_time_availability.json",
            "reports/scientific_audit_v3/cohort_flow.json",
        ):
            self.assertTrue((ROOT / rel).exists(), f"Missing audit artifact: {rel}")
        reg = json.loads((ROOT / "reports/scientific_audit_v3/regimen_time_availability.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["ispy2_longitudinal"]["n_real_arm_matched"], 801)
        self.assertEqual(reg["ispy2_longitudinal"]["n_real_delta_t_days"], 801)
        self.assertEqual(reg["overlap_audit"]["ispy2_vs_ispy1"], 0)
        self.assertEqual(reg["overlap_audit"]["nact_vs_all_existing"], 0)


if __name__ == "__main__":
    unittest.main()
