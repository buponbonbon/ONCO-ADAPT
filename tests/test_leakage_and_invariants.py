"""Unit & leakage tests for ONCO-ADAPT / PK-STOP.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.manifest import (
    ExternalLockGuard,
    TrainOnlyTabularPreprocessor,
    assert_no_future_features,
    encode_drug_mechanisms,
    make_patient_grouped_splits,
)
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
    StoppingAction,
)
from onco_adapt.models.pk_habitat import compute_bpe_anchored_pk_maps
from onco_adapt.models.pk_stop import PKStopModel, compute_pk_stop_loss


class TestLeakageAndInvariants(unittest.TestCase):
    def test_no_patient_overlap_and_reproducible_split_hash(self):
        rows = []
        for pid in range(100):
            label = 1 if pid % 3 == 0 else 0
            for visit in ("baseline_T0", "early_T1", "inter_regimen_T2"):
                rows.append({"patient_key": f"PT_{pid:04d}", "visit": visit, "label_pcr": label})
        df = pd.DataFrame(rows)

        s1, h1 = make_patient_grouped_splits(df, seed=2026)
        s2, h2 = make_patient_grouped_splits(df, seed=2026)
        self.assertEqual(h1, h2)

        # Ensure every patient appears in exactly ONE split
        splits_per_patient = s1.groupby("patient_key")["split"].nunique()
        self.assertTrue((splits_per_patient == 1).all())

        # Ensure all 4 splits exist and are pairwise disjoint
        groups = [set(s1.loc[s1["split"] == name, "patient_key"]) for name in ("train", "val", "calibration", "internal_test")]
        for i in range(len(groups)):
            self.assertGreater(len(groups[i]), 0)
            for j in range(i + 1, len(groups)):
                self.assertEqual(len(groups[i].intersection(groups[j])), 0)

    def test_no_future_features_and_label_not_in_inputs(self):
        avail = {
            "age": "baseline_T0",
            "hr_status": "baseline_T0",
            "early_ftv": "early_T1",
            "pre_surgery_ftv": "pre_surgery_T3",
        }
        # Valid at early_T1
        assert_no_future_features(["age", "hr_status", "early_ftv"], avail, "early_T1")

        # Must block future feature at baseline_T0
        with self.assertRaises(ValueError):
            assert_no_future_features(["age", "early_ftv"], avail, "baseline_T0")

        # Must block post-landmark feature at early_T1
        with self.assertRaises(ValueError):
            assert_no_future_features(["age", "pre_surgery_ftv"], avail, "early_T1")

        # Must block target/outcome columns
        with self.assertRaises(ValueError):
            assert_no_future_features(["age", "label_pcr"], {**avail, "label_pcr": "baseline_T0"}, "early_T1")
        with self.assertRaises(ValueError):
            assert_no_future_features(["age", "rcb_class"], {**avail, "rcb_class": "baseline_T0"}, "early_T1")

    def test_train_only_scaler_blocks_leakage(self):
        df = pd.DataFrame(
            {
                "age": [40.0, 50.0, np.nan, 60.0],
                "ftv": [10.0, 20.0, 30.0, 40.0],
                "split": ["train", "train", "val", "internal_test"],
            }
        )
        prep = TrainOnlyTabularPreprocessor(["age", "ftv"])
        # Fitting on mixed splits MUST fail
        with self.assertRaises(ValueError):
            prep.fit(df)

        # Fitting on train-only succeeds and transforms val/test cleanly with missingness mask
        prep.fit(df[df["split"] == "train"])
        scaled, mask = prep.transform(df[df["split"] == "val"])
        self.assertEqual(scaled.shape, (1, 2))
        self.assertEqual(mask[0, 0], 0.0)  # NaN age flagged as missing
        self.assertEqual(mask[0, 1], 1.0)  # Observed ftv flagged as present

    def test_external_lock_guard_blocks_before_g4(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = ExternalLockGuard(Path(tmp) / "external_lock.json")
            guard.create_lock("TCIA_ISPY1", split_hash="abc123")
            self.assertTrue(guard.is_locked())
            with self.assertRaises(PermissionError):
                guard.assert_unlocked_for_final_eval("ckpt_hash_v1")

            guard.unlock_after_g4("ckpt_hash_v1")
            guard.assert_unlocked_for_final_eval("ckpt_hash_v1")
            with self.assertRaises(PermissionError):
                guard.assert_unlocked_for_final_eval("different_ckpt_hash")

    def test_mechanistic_drug_encoder_cross_trial_mapping(self):
        ispy1_regimen = encode_drug_mechanisms("Doxorubicin + Cyclophosphamide followed by Paclitaxel (AC-T)")
        ispy2_her2 = encode_drug_mechanisms("Paclitaxel + Pertuzumab + Trastuzumab -> AC")
        ispy2_io = encode_drug_mechanisms("Paclitaxel + Pembrolizumab -> AC")

        # Both I-SPY1 and I-SPY2 share taxane (idx 0) and anthracycline (idx 1)
        self.assertEqual(ispy1_regimen[0], 1.0)
        self.assertEqual(ispy1_regimen[1], 1.0)
        self.assertEqual(ispy1_regimen[3], 0.0)
        self.assertEqual(ispy2_her2[3], 1.0)   # anti-HER2
        self.assertEqual(ispy2_io[4], 1.0)     # immunotherapy

    def test_pk_maps_exact_scanner_gain_invariance(self):
        """Multiplicative scanner gain S' = gamma * S must leave PK maps & habitat stats invariant."""
        torch.manual_seed(42)
        dce = torch.rand(2, 3, 16, 24, 24) * 500.0 + 50.0
        mask = torch.zeros(2, 1, 16, 24, 24)
        mask[:, :, 5:11, 8:16, 8:16] = 1.0

        pk_orig, bio_orig = compute_bpe_anchored_pk_maps(dce, mask, phase_mode="full")
        gamma = 7.35
        pk_scaled, bio_scaled = compute_bpe_anchored_pk_maps(dce * gamma, mask, phase_mode="full")

        max_diff_pk = (pk_orig - pk_scaled).abs().max().item()
        max_diff_bio = (bio_orig - bio_scaled).abs().max().item()
        self.assertLess(max_diff_pk, 1e-4, f"PK map failed scanner gain invariance: max_diff={max_diff_pk}")
        self.assertLess(max_diff_bio, 1e-4, f"Habitat summary failed gain invariance: max_diff={max_diff_bio}")

    def test_abbreviated_vs_full_phase_semantics(self):
        torch.manual_seed(0)
        dce = torch.rand(2, 3, 16, 24, 24) * 200.0 + 20.0
        mask = torch.zeros(2, 1, 16, 24, 24)
        mask[:, :, 4:10, 8:14, 8:14] = 1.0

        pk_ab, _ = compute_bpe_anchored_pk_maps(dce, mask, phase_mode="abbreviated")
        pk_full, _ = compute_bpe_anchored_pk_maps(dce, mask, phase_mode="full")

        # In abbreviated mode, delayed PE (ch1), SER (ch2), and delayed flag (ch3) must be zero
        self.assertEqual(pk_ab[:, 1:4].abs().max().item(), 0.0)
        self.assertEqual(pk_full[:, 3].min().item(), 1.0)
        # Early PE channel (ch0) must match exactly between abbreviated and full
        self.assertLess((pk_ab[:, 0] - pk_full[:, 0]).abs().max().item(), 1e-6)

    def test_pk_stop_forward_missing_visit_and_backward(self):
        torch.manual_seed(7)
        model = PKStopModel(num_clinical_features=6, latent_dim=32, clinical_dim=16, base_channels=8, sde_steps=2)
        b, t, p, d, h, w = 2, 2, 3, 16, 24, 24
        dce = torch.rand(b, t, p, d, h, w) * 100.0 + 10.0
        masks = torch.zeros(b, t, 1, d, h, w)
        masks[:, :, :, 4:10, 8:14, 8:14] = 1.0
        visit_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])  # Patient 2 missing T1 visit
        visit_times = torch.tensor([[0.0, 0.25], [0.0, 0.60]])
        clin_vals = torch.randn(b, 6)
        clin_mask = torch.ones(b, 6)
        drug_mech = torch.zeros(b, t, 6)
        drug_mech[:, :, 0] = 1.0
        targets = torch.tensor([1.0, 0.0])

        out_ab = model(dce, masks, visit_mask, visit_times, clin_vals, clin_mask, drug_mech, phase_mode="abbreviated")
        out_full = model(dce, masks, visit_mask, visit_times, clin_vals, clin_mask, drug_mech, phase_mode="full")
        losses = compute_pk_stop_loss(out_ab, out_full, targets)
        losses["total_loss"].backward()

        self.assertEqual(out_full["probs"].shape, (b, t))
        self.assertTrue(torch.isfinite(losses["total_loss"]).item())

    def test_conformal_all_missing_returns_abstain_and_risk_control(self):
        rng = np.random.default_rng(123)
        ctrl = AsymmetricConformalRiskController(alpha_fn=0.10, alpha_fp=0.15)
        policy = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40)

        # Invariant 1: All missing data MUST return ABSTAIN_REFER
        res_missing = policy.decide_patient({}, {}, {}, visit_order=["T0"], any_data_observed=False)
        self.assertEqual(res_missing["action"], StoppingAction.ABSTAIN_REFER)
        self.assertTrue(res_missing["abstained"])

        # Invariant 2: Verify exact Mondrian conformal coverage theorem across 50 i.i.d. splits
        pos_covs, neg_covs = [], []
        for _ in range(50):
            n_cal, n_test = 200, 200
            y_cal = rng.integers(0, 2, size=n_cal)
            p_cal = np.clip(0.15 + 0.70 * y_cal + rng.normal(0, 0.18, size=n_cal), 0.01, 0.99)
            u_cal = rng.uniform(0.01, 0.10, size=n_cal)

            c_trial = AsymmetricConformalRiskController(alpha_fn=0.10, alpha_fp=0.15)
            c_trial.fit_stage("T0_abbreviated", y_cal, p_cal, u_cal)

            y_test = rng.integers(0, 2, size=n_test)
            p_test = np.clip(0.15 + 0.70 * y_test + rng.normal(0, 0.18, size=n_test), 0.01, 0.99)
            u_test = rng.uniform(0.01, 0.10, size=n_test)
            sets = c_trial.predict_sets("T0_abbreviated", p_test, u_test)

            pos_covs.append(np.mean([1 in c for y, c in zip(y_test, sets) if y == 1]))
            neg_covs.append(np.mean([0 in c for y, c in zip(y_test, sets) if y == 0]))

        # Expected marginal coverage must meet >= 1 - alpha within tight Monte Carlo SE (~0.005)
        self.assertGreaterEqual(float(np.mean(pos_covs)), 1.0 - 0.10 - 0.015)
        self.assertGreaterEqual(float(np.mean(neg_covs)), 1.0 - 0.15 - 0.015)


if __name__ == "__main__":
    unittest.main()
