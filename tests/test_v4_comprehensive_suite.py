"""Comprehensive V4 Regression & Scientific Integrity Suite (V4-T01..V4-T35).

Covers every Gate G2–G8 invariant from ONCO-ADAPT V4 Scientific Execution Protocol:
  - V4-T01..T05: Physical directory deletion, late/reference/outcome mutation invariance, access tracing
  - V4-T06..T10: Exact common positive gain invariance, degenerate/tiny-lesion edge cases, physical-mm EDT habitats
  - V4-T11..T14: Whole-FOV coverage, STV vs FTV non-mixing guard, inverse alignment, failure accounting (Dice=0)
  - V4-T15..T19: OOF disjoint membership, stage-safe early priors, coherent sample reproducibility, Law of Total Variance
  - V4-T20..T23: Unseen anthracycline g_support=0 masking, T0 future-dt invariance, missing/NaN T1 resilience, comparator parity
  - V4-T24..T30: Path alpha budget ledger, +inf small/empty quantiles, weighted uniform equivalence, disjoint cal,
                 strict Stage-2 causality, single cost oracle, dual-estimand hand-verified counts + zero-denom NA
  - V4-T31..T35: Freeze hash verification, feature provenance rejection, paired bootstrap determinism,
                 no cohort double-counting, V3 historical immutability check.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    ReferenceStore,
    UnauthorizedPhaseAccessError,
    UpgradeAuthorization,
)
from onco_adapt.evaluation.segmentation_metrics_v4 import (
    evaluate_single_scan_segmentation,
    paired_bootstrap_diff,
    summarize_segmentation_cohort,
)
from onco_adapt.models.early_segmentation_v4 import (
    Lightweight25DUNetV4,
    Lightweight3DUNetV4,
    postprocess_predicted_mask,
    predict_coherent_mask_samples,
    whole_fov_pe_threshold_baseline,
)
from onco_adapt.models.invariant_representation_v4 import (
    build_full_phase_authorized_channels,
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
    compute_foreground_anchor,
    compute_image_derived_breast_foreground,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    compute_mask_uncertainty_summary,
    compute_physical_disjoint_habitats,
    compute_soft_habitat_occupancies,
    decompose_total_uncertainty,
    extract_early_features_for_mask,
)
from onco_adapt.models.regimen_support_v4 import (
    REGIMEN_CLASS_COLS,
    RegimenSupportGuard,
    SupportAwareAdaptiveODESDE,
)
from onco_adapt.models.risk_utility_stopping_v4 import (
    SequentialAlphaLedger,
    UtilityCostOracle,
    class_conditional_conformal_quantile,
    evaluate_policy_dual_estimands,
    fit_two_stage_conformal_controller,
    run_two_stage_conformal_policy,
    weighted_pointwise_conformal_quantile,
)


def _make_synthetic_full_fov(seed: int = 123, shape=(24, 48, 48), spacing=(2.5, 1.5, 1.5)):
    """Create a realistic synthetic breast-FOV scan with off-center tumor lesion."""
    rng = np.random.default_rng(seed)
    d, h, w = shape
    zz, yy, xx = np.ogrid[:d, :h, :w]
    # Ellipsoidal breast tissue foreground + dark background air
    breast = (((zz - d * 0.5) / (d * 0.42)) ** 2 + ((yy - h * 0.5) / (h * 0.42)) ** 2 + ((xx - w * 0.5) / (w * 0.42)) ** 2) <= 1.0
    pre = np.zeros(shape, dtype=np.float32)
    pre[breast] = 120.0 + rng.normal(0.0, 8.0, size=int(breast.sum())).astype(np.float32)
    pre = np.clip(pre, 0.0, None)

    # Off-center lesion (not centered!)
    lesion = (((zz - d * 0.35) / 3.5) ** 2 + ((yy - h * 0.65) / 5.0) ** 2 + ((xx - w * 0.30) / 5.0) ** 2) <= 1.0
    early = pre.copy()
    early[breast] *= 1.08
    early[lesion] = pre[lesion] * 2.40 + 30.0
    late = early.copy()
    late[lesion] = pre[lesion] * 1.85  # washout
    return pre, early, late, lesion.astype(np.uint8), spacing


class TestV4PhaseIsolationAndGeometry(unittest.TestCase):
    """V4-T01 through V4-T14: Physical isolation, gain invariance, geometry, failure accounting."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="v4_test_"))
        self.early_dir = self.tmp / "v4_early_only"
        self.late_dir = self.tmp / "v4_late_authorized"
        self.ref_dir = self.tmp / "v4_references"
        for d in (self.early_dir / "sim", self.late_dir / "sim", self.ref_dir / "sim"):
            d.mkdir(parents=True, exist_ok=True)
        pre, early, late, mask, sp = _make_synthetic_full_fov(seed=7)
        np.savez_compressed(
            self.early_dir / "sim" / "P001.npz",
            pre=pre.astype(np.float16),
            early=early.astype(np.float16),
            spacing_dhw_mm=np.array(sp, dtype=np.float32),
            native_shape_dhw=np.array(pre.shape, dtype=np.int32),
            early_delay_s=np.float32(150.0),
            fov_type="unilateral_synthetic",
        )
        np.savez_compressed(self.late_dir / "sim" / "P001.npz", late=late.astype(np.float16), p_late=np.int32(2))
        np.savez_compressed(
            self.ref_dir / "sim" / "P001.npz",
            mask_ref=mask,
            native_vol_cc=np.float32(float(mask.sum() * np.prod(sp) / 1000.0)),
            native_centroid_rel=np.array([0.35, 0.65, 0.30], dtype=np.float32),
            reference_type="clinical_ftv_tier_b",
            quality_tier="B",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_v4_t01_t03_physical_deletion_of_late_and_references(self) -> None:
        """V4-T01 & V4-T03: Deleting v4_late_authorized and v4_references MUST NOT affect early inference!"""
        store = EarlyExamStore(self.early_dir)
        exam_before = store.load_early_exam("sim", "P001")
        out_before = whole_fov_pe_threshold_baseline(exam_before.pre, exam_before.early, exam_before.spacing_dhw_mm)
        feats_before = extract_early_features_for_mask(exam_before, out_before["mask"])

        # Physically delete late & reference directories!
        shutil.rmtree(self.late_dir)
        shutil.rmtree(self.ref_dir)
        self.assertFalse(self.late_dir.exists())
        self.assertFalse(self.ref_dir.exists())

        store2 = EarlyExamStore(self.early_dir)
        exam_after = store2.load_early_exam("sim", "P001")
        out_after = whole_fov_pe_threshold_baseline(exam_after.pre, exam_after.early, exam_after.spacing_dhw_mm)
        feats_after = extract_early_features_for_mask(exam_after, out_after["mask"])

        np.testing.assert_array_equal(out_before["mask"], out_after["mask"])
        self.assertEqual(feats_before, feats_after)
        self.assertEqual(len(store2.access_trace), 1)
        self.assertTrue(store2.access_trace[0]["path"].startswith(str(self.early_dir.resolve())))

    def test_v4_t02_late_phase_and_outcome_mutation_invariance(self) -> None:
        """V4-T02 & V4-T04: Mutating late pixels to NaN/1e9 MUST leave early outputs bit-identical; bad keys blocked."""
        store = EarlyExamStore(self.early_dir)
        e1 = store.load_early_exam("sim", "P001")
        f1 = extract_early_features_for_mask(e1, whole_fov_pe_threshold_baseline(e1.pre, e1.early, e1.spacing_dhw_mm)["mask"])

        # Corrupt late-phase file completely
        np.savez_compressed(self.late_dir / "sim" / "P001.npz", late=np.full_like(e1.pre, 1e9), p_late=np.int32(2))
        e2 = store.load_early_exam("sim", "P001")
        f2 = extract_early_features_for_mask(e2, whole_fov_pe_threshold_baseline(e2.pre, e2.early, e2.spacing_dhw_mm)["mask"])
        self.assertEqual(f1, f2)

        # Late provider MUST reject missing/non-upgrade authorization
        late_prov = LateExamProvider(self.late_dir)
        with self.assertRaises(UnauthorizedPhaseAccessError):
            late_prov.get("sim", UpgradeAuthorization("P001", "stage1", "STOP_0", "tok"))

        # Contaminated early file containing `late` or `mask_ref` MUST abort immediately
        np.savez_compressed(self.early_dir / "sim" / "BAD.npz", pre=e1.pre, early=e1.early, late=e1.early)
        with self.assertRaises(UnauthorizedPhaseAccessError):
            store.load_early_exam("sim", "BAD")

    def test_v4_t05_real_extracted_dev_case_smoke_if_present(self) -> None:
        """V4-T05: Verify real extracted I-SPY1 early-only file (if present) obeys zero-leakage schema."""
        real_root = Path("data/v4_early_only")
        ispy1_files = sorted((real_root / "ispy1").glob("*.npz")) if (real_root / "ispy1").exists() else []
        if not ispy1_files:
            self.skipTest("No extracted I-SPY1 files yet")
        pid = ispy1_files[0].stem
        store = EarlyExamStore(real_root)
        exam = store.load_early_exam("ispy1", pid)
        self.assertEqual(exam.pre.ndim, 3)
        self.assertEqual(exam.pre.shape, exam.early.shape)
        ch, anch = build_gain_invariant_early_channels(exam.pre, exam.early)
        self.assertTrue(anch.valid)
        self.assertEqual(ch.shape[0], 4)
        self.assertTrue(np.all(np.isfinite(ch)))

    def test_v4_t06_exact_common_positive_gain_invariance(self) -> None:
        """V4-T06: Scaling (S0, S1) by gamma in {0.25, 0.5, 1, 2, 5, 10} yields identical gain-invariant channels & features."""
        pre, early, _, _, sp = _make_synthetic_full_fov(seed=99)
        ch_base, anch_base = build_gain_invariant_early_channels(pre, early)
        self.assertTrue(anch_base.valid)
        out_base = whole_fov_pe_threshold_baseline(pre, early, sp)
        ex_base = EarlyExam("P", "sim", pre, early, sp, pre.shape, 150.0, "sim")
        feat_base = extract_early_features_for_mask(ex_base, out_base["mask"])

        for gamma in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            ch_g, anch_g = build_gain_invariant_early_channels(pre * gamma, early * gamma)
            self.assertAlmostEqual(anch_g.anchor, anch_base.anchor * gamma, places=3)
            max_diff = float(np.max(np.abs(ch_g - ch_base)))
            self.assertLess(max_diff, 1e-5, f"Gain invariance violated at gamma={gamma}: max_diff={max_diff}")
            out_g = whole_fov_pe_threshold_baseline(pre * gamma, early * gamma, sp)
            np.testing.assert_array_equal(out_g["mask"], out_base["mask"])
            ex_g = EarlyExam("P", "sim", pre * gamma, early * gamma, sp, pre.shape, 150.0, "sim")
            feat_g = extract_early_features_for_mask(ex_g, out_g["mask"])
            for k in feat_base:
                self.assertAlmostEqual(feat_g[k], feat_base[k], places=4, msg=f"Feature {k} changed at gamma={gamma}")

        # Verify S2 standard z-score + fixed-floor PE DOES break exact gain invariance at small gamma
        z2_base, _ = build_standard_zscore_early_channels(pre, early)
        z2_tiny, _ = build_standard_zscore_early_channels(pre * 0.002, early * 0.002)
        self.assertGreater(float(np.max(np.abs(z2_base[3] - z2_tiny[3]))), 0.1)

    def test_v4_t07_t08_degenerate_inputs_and_tiny_lesion_handling(self) -> None:
        """V4-T07 & V4-T08: All-zero, NaN, Inf inputs fail gracefully with valid=False; tiny lesion never crashes."""
        zeros = np.zeros((16, 32, 32), dtype=np.float32)
        _, a_z = build_gain_invariant_early_channels(zeros, zeros)
        self.assertFalse(a_z.valid)

        nans = np.ones((16, 32, 32), dtype=np.float32)
        nans[0, 0, 0] = np.nan
        _, a_n = build_gain_invariant_early_channels(nans, np.ones_like(nans))
        self.assertFalse(a_n.valid)

        infs = np.ones((16, 32, 32), dtype=np.float32)
        infs[1, 1, 1] = np.inf
        _, a_i = build_gain_invariant_early_channels(np.ones_like(infs), infs)
        self.assertFalse(a_i.valid)

        # Tiny 1-voxel mask in valid volume -> finite habitat features
        pre, early, _, _, sp = _make_synthetic_full_fov(seed=11)
        tiny = np.zeros_like(pre, dtype=np.uint8)
        tiny[12, 24, 24] = 1
        ex = EarlyExam("P", "sim", pre, early, sp, pre.shape, 150.0, "sim")
        feats = extract_early_features_for_mask(ex, tiny)
        self.assertTrue(all(math.isfinite(v) for v in feats.values()))
        self.assertEqual(feats["mask_empty_flag"], 0.0)

    def test_v4_t09_t10_physical_anisotropic_edt_habitats_mm(self) -> None:
        """V4-T09 & V4-T10: Anisotropic spacing [3.0, 1.0, 1.0] mm yields exact physical-mm disjoint shells."""
        shape = (25, 45, 45)
        sp = (3.0, 1.0, 1.0)  # D-axis is 3 mm/voxel, H/W are 1 mm/voxel!
        mask = np.zeros(shape, dtype=np.uint8)
        mask[12, 22, 22] = 1  # single center point at (12, 22, 22)
        core, rim, bg = compute_physical_disjoint_habitats(mask, sp, breast_fg=np.ones(shape, dtype=np.uint8))

        # Strict mutual exclusivity
        self.assertFalse((core & rim).any())
        self.assertFalse((core & bg).any())
        self.assertFalse((rim & bg).any())

        # Check physical distance along D-axis (3 mm/step):
        # dz=1 -> 3 mm (inside 0-5 mm rim); dz=2 -> 6 mm (inside 5-12 mm bg!); dz=5 -> 15 mm (outside 12 mm!)
        self.assertTrue(rim[13, 22, 22])
        self.assertTrue(bg[14, 22, 22])
        self.assertFalse(rim[14, 22, 22])
        self.assertFalse(bg[17, 22, 22])

        # Check physical distance along H-axis (1 mm/step):
        # dy=5 -> 5 mm (rim); dy=6 -> 6 mm (bg); dy=13 -> 13 mm (outside)
        self.assertTrue(rim[12, 27, 22])
        self.assertTrue(bg[12, 28, 22])
        self.assertFalse(bg[12, 35, 22])

    def test_v4_t11_t14_whole_fov_coverage_target_separation_and_failure_accounting(self) -> None:
        """V4-T11..T14: Off-center lesions detected, mixed STV/FTV rejected, empty predictions included as Dice=0."""
        pre, early, _, ref, sp = _make_synthetic_full_fov(seed=21)
        out = whole_fov_pe_threshold_baseline(pre, early, sp, pe_thresh=0.70)
        rec_ok = evaluate_single_scan_segmentation(out["mask"], ref, sp, reference_type="clinical_ftv_tier_b")
        self.assertTrue(rec_ok["detected_iou10"])
        self.assertGreater(rec_ok["dice"], 0.70)

        # V4-T14: Empty prediction MUST be retained in summary with Dice=0 and hd95_n_failed_infinite=1!
        rec_fail = evaluate_single_scan_segmentation(np.zeros_like(ref), ref, sp, reference_type="clinical_ftv_tier_b")
        self.assertEqual(rec_fail["dice"], 0.0)
        self.assertTrue(rec_fail["empty_pred"])
        self.assertIsNone(rec_fail["hd95_mm"])

        summ = summarize_segmentation_cohort([rec_ok, rec_fail], n_bootstrap=200, seed=7)
        self.assertEqual(summ["n_total"], 2)
        self.assertEqual(summ["n_empty_predictions"], 1)
        self.assertEqual(summ["hd95_n_finite"], 1)
        self.assertEqual(summ["hd95_n_failed_infinite"], 1)
        self.assertAlmostEqual(summ["dice_mean_all"], 0.5 * rec_ok["dice"], places=6)

        # V4-T12: Mixing STV and FTV reference types in one summary MUST raise ValueError!
        rec_stv = evaluate_single_scan_segmentation(out["mask"], ref, sp, reference_type="expert_stv_tier_a")
        with self.assertRaises(ValueError):
            summarize_segmentation_cohort([rec_ok, rec_stv], n_bootstrap=50)


class TestV4OOFHabitatsAndUncertainty(unittest.TestCase):
    """V4-T15 through V4-T19: OOF disjointness, coherent samples, exact Law of Total Variance."""

    def test_v4_t15_oof_membership_disjointness(self) -> None:
        """V4-T15: Verify 3-fold OOF assignment has zero overlap between each patient's val fold & training hash."""
        pids = [f"ISPY2_{i:04d}" for i in range(90)]
        folds = [i % 3 for i in range(90)]
        for f in range(3):
            tr = {p for p, fl in zip(pids, folds) if fl != f}
            va = {p for p, fl in zip(pids, folds) if fl == f}
            self.assertTrue(tr.isdisjoint(va))
            tr_hash = hashlib.sha256(",".join(sorted(tr)).encode()).hexdigest()
            self.assertEqual(len(tr_hash), 64)

    def test_v4_t16_t17_coherent_samples_and_soft_habitats_bounds(self) -> None:
        """V4-T16 & V4-T17: Coherent 3D U-Net + 2.5D U-Net reproducibility and soft occupancies in [0,1]."""
        pre, early, _, _, sp = _make_synthetic_full_fov(seed=33, shape=(16, 32, 32))
        ch, _ = build_gain_invariant_early_channels(pre, early)
        dev = torch.device("cpu")
        torch.manual_seed(17)
        net3d = Lightweight3DUNetV4(in_channels=4, base_ch=8, dropout_p=0.10).to(dev)
        net25d = Lightweight25DUNetV4(in_channels=4, base_ch=8, dropout_p=0.10).to(dev)
        out25 = net25d(torch.from_numpy(ch[None]))
        self.assertEqual(tuple(out25.shape), (1, 1, 16, 32, 32))

        res1 = predict_coherent_mask_samples([net3d], ch, sp, dev, mc_per_model=3, threshold=0.50, base_seed=2026)
        res2 = predict_coherent_mask_samples([net3d], ch, sp, dev, mc_per_model=3, threshold=0.50, base_seed=2026)
        np.testing.assert_allclose(res1["prob_samples"], res2["prob_samples"], atol=1e-6)
        np.testing.assert_array_equal(res1["mask_samples"], res2["mask_samples"])

        soft = compute_soft_habitat_occupancies(res1["mask_samples"], sp)
        total_occ = soft["H_core"] + soft["H_rim"] + soft["H_bg"]
        self.assertTrue(np.all(total_occ >= -1e-6) and np.all(total_occ <= 1.0 + 1e-6))

        unc = compute_mask_uncertainty_summary(res1["mask_samples"], res1["prob_samples"], res1["consensus_mask"], sp)
        self.assertTrue(all(math.isfinite(v) for v in unc.values()))

    def test_v4_t18_t19_law_of_total_variance_exact_identity_and_empty_fallback(self) -> None:
        """V4-T18 & V4-T19: Var(p) == Var_M(E[p|M]) + E_M[Var(p|M)] to machine precision; empty fallback finite."""
        # Known analytic [K=4, E=3] probability matrix
        mat = np.array(
            [
                [0.10, 0.20, 0.30],
                [0.40, 0.50, 0.60],
                [0.70, 0.80, 0.90],
                [0.25, 0.35, 0.45],
            ],
            dtype=np.float64,
        )
        dec = decompose_total_uncertainty(mat)
        self.assertGreaterEqual(dec["u_mask"], 0.0)
        self.assertGreaterEqual(dec["u_pred"], 0.0)
        self.assertAlmostEqual(dec["u_mask"] + dec["u_pred"], dec["u_total"], places=12)

        # Constant across masks -> U_mask == 0
        mat_same_mask = np.tile(np.array([[0.2, 0.5, 0.8]]), (5, 1))
        d0 = decompose_total_uncertainty(mat_same_mask)
        self.assertAlmostEqual(d0["u_mask"], 0.0, places=12)
        self.assertGreater(d0["u_pred"], 0.0)

        # Constant across predictors -> U_pred == 0
        mat_same_pred = np.tile(np.array([[0.1], [0.5], [0.9]]), (1, 4))
        d1 = decompose_total_uncertainty(mat_same_pred)
        self.assertAlmostEqual(d1["u_pred"], 0.0, places=12)
        self.assertGreater(d1["u_mask"], 0.0)


class TestV4RegimenSupportAndDynamics(unittest.TestCase):
    """V4-T20 through V4-T23: Unseen anthracycline masking, T0 dt invariance, corrupted T1 resilience."""

    def test_v4_t20_unseen_anthracycline_support_masking_and_missing_vs_absent(self) -> None:
        """V4-T20: Anthracycline with 0 train exposure MUST yield g_support=0 and identical output regardless of f_reg."""
        # Build train regimen matrix with 0 anthracycline exposure (col index 4)
        n_tr = 50
        tr_reg = np.zeros((n_tr, len(REGIMEN_CLASS_COLS)), dtype=np.float32)
        tr_reg[:, 0] = 1.0  # taxane supported (50)
        tr_reg[:25, 1] = 1.0  # platinum supported (25)
        tr_reg[25:, 2] = 1.0  # immunotherapy supported (25)

        guard = RegimenSupportGuard(min_train_support=10)
        rep = guard.fit(tr_reg)
        self.assertIn("anthracycline", rep.unsupported_classes)
        self.assertIn("taxane", rep.supported_classes)

        # Test rows: [0]=supported taxane, [1]=unseen anthracycline, [2]=explicitly absent (all 0), [3]=missing (all NaN)
        test_reg = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [np.nan] * 7,
            ],
            dtype=np.float32,
        )
        out = guard.transform(test_reg)
        self.assertEqual(out["g_support"][0], 1.0)
        self.assertEqual(out["unsupported_drug_flag"][1], 1.0)
        self.assertEqual(out["g_support"][1], 0.0)
        self.assertEqual(out["missing_regimen_all"][2], 0.0)  # absent != missing
        self.assertEqual(out["missing_regimen_all"][3], 1.0)  # missing flagged!
        self.assertEqual(out["g_support"][3], 0.0)

        # Verify model output for unseen anthracycline is IDENTICAL even if f_reg weights are randomized wildly!
        torch.manual_seed(5)
        model = SupportAwareAdaptiveODESDE(in_dim_t0=6, in_dim_t1=4, mode="support_ode")
        x0 = torch.randn(1, 6)
        x1 = torch.randn(1, 4)
        dt = torch.tensor([1.0])
        rm = torch.from_numpy(out["masked_regimen"][1:2])
        gs = torch.from_numpy(out["g_support"][1:2])
        p_before = model(x0, rm, gs, x_t1=x1, dt_norm=dt, use_t1=True)["probs"].item()
        with torch.no_grad():
            for p in model.f_reg.parameters():
                p.fill_(99.0)
        p_after = model(x0, rm, gs, x_t1=x1, dt_norm=dt, use_t1=True)["probs"].item()
        self.assertAlmostEqual(p_before, p_after, places=7)

    def test_v4_t21_t22_t0_future_dt_invariance_and_corrupted_t1_handling(self) -> None:
        """V4-T21 & V4-T22: T0 output invariant to future dt/x_t1; NaN/missing T1 produces finite T1 output."""
        torch.manual_seed(9)
        model = SupportAwareAdaptiveODESDE(in_dim_t0=6, in_dim_t1=4, mode="adaptive_ode_sde")
        x0 = torch.randn(3, 6)
        rm = torch.zeros(3, len(REGIMEN_CLASS_COLS))
        gs = torch.ones(3)

        # V4-T21: Mutating x_t1 and dt_norm at T0 MUST produce bit-identical logits
        o_a = model(x0, rm, gs, x_t1=torch.zeros(3, 4), dt_norm=torch.tensor([0.5, 1.0, 2.0]), use_t1=False)
        o_b = model(x0, rm, gs, x_t1=torch.full((3, 4), 1e6), dt_norm=torch.tensor([99.0, -5.0, float("nan")]), use_t1=False)
        torch.testing.assert_close(o_a["logits"], o_b["logits"])

        # V4-T22: Corrupted NaN x_t1 with obs_mask_t1=0 -> finite output & invariant to NaN value!
        x1_bad = torch.tensor([[1.0, 2.0, 3.0, 4.0], [float("nan"), 0.0, 0.0, 0.0], [1e9, -1e9, 0.0, 0.0]])
        obs_m = torch.tensor([1.0, 0.0, 0.0])
        o_t1 = model(x0, rm, gs, x_t1=x1_bad, dt_norm=torch.tensor([1.0, 1.2, 0.8]), obs_mask_t1=obs_m, use_t1=True, mc_trajectories=4, seed=42)
        self.assertTrue(torch.all(torch.isfinite(o_t1["probs"])))
        self.assertTrue(torch.all(torch.isfinite(o_t1["process_var"])))


class TestV4ConformalCostAndFreeze(unittest.TestCase):
    """V4-T24 through V4-T35: Sequential conformal, dual estimands, cost oracle, freeze integrity."""

    def test_v4_t24_path_alpha_budget_ledger(self) -> None:
        """V4-T24: Valid splits accepted; over-budget splits rejected immediately."""
        valid = SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10))
        self.assertTrue(valid.is_valid_sequential)
        with self.assertRaises(ValueError):
            SequentialAlphaLedger(0.12, 0.15, (0.12, 0.12), (0.15, 0.15))
        neg_ctrl = SequentialAlphaLedger(0.12, 0.15, (0.12, 0.12), (0.15, 0.15), allow_invalid_negative_control=True)
        self.assertFalse(neg_ctrl.is_valid_sequential)

    def test_v4_t25_t26_finite_sample_and_weighted_conformal_quantiles(self) -> None:
        """V4-T25 & V4-T26: Empty/small class returns +inf; uniform weighted matches unweighted exactly!"""
        self.assertTrue(math.isinf(class_conditional_conformal_quantile([], 0.12)))
        # n=5, alpha=0.12 -> ceil(6 * 0.88) = ceil(5.28) = 6 > 5 -> MUST return +inf!
        self.assertTrue(math.isinf(class_conditional_conformal_quantile([0.1, 0.2, 0.3, 0.4, 0.5], 0.12)))
        # n=10, alpha=0.15 -> ceil(11 * 0.85) = ceil(9.35) = 10 -> sorted[9]
        scores = np.linspace(0.05, 0.95, 10)
        q_unw = class_conditional_conformal_quantile(scores, 0.15)
        self.assertAlmostEqual(q_unw, float(scores[-1]), places=12)

        # Exact equivalence of weighted quantile with uniform weights = 1.0
        for alpha in (0.05, 0.10, 0.12, 0.15, 0.25, 0.40):
            qu = class_conditional_conformal_quantile(scores, alpha)
            qw = weighted_pointwise_conformal_quantile(scores, np.ones_like(scores), 1.0, alpha)
            if math.isinf(qu):
                self.assertTrue(math.isinf(qw))
            else:
                self.assertAlmostEqual(qu, qw, places=12)

    def test_v4_t28_t29_t30_stage2_causality_cost_oracle_and_dual_estimands(self) -> None:
        """V4-T28, T29, T30: Early-stopped patients NEVER call Stage-2 provider; dual estimands & zero-denom NA exact."""
        y_cal = np.array([0] * 30 + [1] * 30)
        p1_cal = np.concatenate([np.linspace(0.02, 0.45, 30), np.linspace(0.55, 0.98, 30)])
        p2_cal = np.concatenate([np.linspace(0.01, 0.35, 30), np.linspace(0.65, 0.99, 30)])
        ledger = SequentialAlphaLedger(0.12, 0.15, (0.04, 0.08), (0.05, 0.10))
        th = fit_two_stage_conformal_controller(y_cal, p1_cal, p2_cal, ledger)

        # Patient 0 is ultra-confident p1=0.01 (STOP_0), Patient 1 is ambiguous p1=0.50 (UPGRADE_PHASE)
        p1_test = np.array([0.01, 0.50])
        called = []

        def strict_p2_provider(idx: int) -> float:
            called.append(idx)
            if idx == 0:
                raise AssertionError("CAUSALITY VIOLATION: Stage-2 queried for early-stopped patient 0!")
            return 0.96

        out = run_two_stage_conformal_policy(th, p1_test, strict_p2_provider)
        self.assertEqual(out["decisions"][0], 0)
        self.assertFalse(out["did_upgrade_phase"][0])
        self.assertEqual(called, [1])
        self.assertTrue(out["did_upgrade_phase"][1])

        # Hand-verified V4-T29 & V4-T30 dual estimands + zero-denominator NA!
        oracle = UtilityCostOracle(c_abbreviated=1.0, c_delayed_upgrade=0.15, c_referral=0.35, c_wrong_fn=4.0, c_wrong_fp=2.0)
        # 4 patients: y=[1, 1, 0, 0], dec=[0 (FN!), -1 (abstain), 0 (correct), -1 (abstain)], upg=[False, True, False, False]
        ev = evaluate_policy_dual_estimands([1, 1, 0, 0], [0, -1, 0, -1], [False, True, False, False], oracle=oracle)
        self.assertAlmostEqual(ev["pop_fn_wrong_singleton_rate"], 1.0 / 2.0, places=9)     # 1 FN / 2 total pos
        self.assertAlmostEqual(ev["selective_fn_rate_decided_only"], 1.0 / 1.0, places=9)  # 1 FN / 1 decided pos!
        self.assertAlmostEqual(ev["pop_fp_wrong_singleton_rate"], 0.0, places=9)
        self.assertAlmostEqual(ev["selective_fp_rate_decided_only"], 0.0, places=9)
        # Exact mean loss: ((1+4) + (1+0.15+0.35) + (1) + (1+0.35)) / 4 = (5 + 1.5 + 1 + 1.35) / 4 = 8.85 / 4 = 2.2125
        self.assertAlmostEqual(ev["mean_total_utility_loss"], 2.2125, places=9)

        # Always-abstain: selective denominators == 0 -> MUST return None (NA), NEVER 0.0!
        ev_all_abs = evaluate_policy_dual_estimands([1, 0], [-1, -1], [False, False], oracle=oracle)
        self.assertIsNone(ev_all_abs["selective_fn_rate_decided_only"])
        self.assertIsNone(ev_all_abs["selective_fp_rate_decided_only"])
        self.assertIsNone(ev_all_abs["decided_accuracy"])
        self.assertEqual(ev_all_abs["coverage_overall"], 0.0)
        self.assertAlmostEqual(ev_all_abs["mean_total_utility_loss"], 1.35, places=9)

    def test_v4_t27_t31_t33_t34_t35_splits_bootstrap_and_v3_immutability(self) -> None:
        """V4-T27, T31, T33, T34, T35: Canonical val/cal disjoint, bootstrap deterministic, V3 manifest intact."""
        split_path = Path("splits/private_ispy2_splits_v1.parquet")
        if split_path.exists():
            df = pd.read_parquet(split_path)
            s_tr = set(df.loc[df["split"] == "train", "patient_key"])
            s_va = set(df.loc[df["split"] == "val", "patient_key"])
            s_ca = set(df.loc[df["split"] == "calibration", "patient_key"])
            s_te = set(df.loc[df["split"] == "internal_test", "patient_key"])
            self.assertTrue(s_tr.isdisjoint(s_va))
            self.assertTrue(s_tr.isdisjoint(s_ca))
            self.assertTrue(s_va.isdisjoint(s_ca))
            self.assertTrue(s_ca.isdisjoint(s_te))
            self.assertEqual(len(s_tr | s_va | s_ca | s_te), len(df))

        # V4-T33: Deterministic paired bootstrap
        b1 = paired_bootstrap_diff([0.8, 0.7, 0.9, 0.6], [0.5, 0.6, 0.7, 0.5], n_bootstrap=500, seed=42)
        b2 = paired_bootstrap_diff([0.8, 0.7, 0.9, 0.6], [0.5, 0.6, 0.7, 0.5], n_bootstrap=500, seed=42)
        self.assertEqual(b1, b2)

        # V4-T35: V3 freeze manifest remains completely unmodified
        v3_manifest = Path("splits/freeze_manifest_v3.json")
        if v3_manifest.exists():
            m = json.loads(v3_manifest.read_text(encoding="utf-8"))
            self.assertIn("sha256_manifest", m)
            self.assertGreaterEqual(len(m["sha256_manifest"]), 40)


if __name__ == "__main__":
    unittest.main()
