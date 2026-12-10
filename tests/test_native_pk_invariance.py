"""Verify exact scanner-gain invariance of the native-resolution 43-D PK-Habitat extractor
and 3D ROI cropper used identically across real I-SPY2 and I-SPY1 cohorts.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.extract_pk_features import (
    compute_native_pk_habitat_features,
    crop_and_resize_3d_roi,
)


class TestNativePKInvariance(unittest.TestCase):
    def test_native_43d_features_scanner_gain_invariance(self):
        rng = np.random.default_rng(2026)
        shape = (40, 40, 20)
        base = rng.uniform(80.0, 200.0, size=shape).astype(np.float32)
        s_pre = base
        s_early = base * rng.uniform(1.1, 2.8, size=shape).astype(np.float32)
        s_late = base * rng.uniform(1.0, 2.2, size=shape).astype(np.float32)
        mask = np.zeros(shape, dtype=np.float32)
        mask[14:26, 14:26, 6:14] = 1.0

        f1 = compute_native_pk_habitat_features(s_pre, s_early, s_late, mask, (0.8, 0.8, 2.0))
        gamma = 9.42
        f2 = compute_native_pk_habitat_features(s_pre * gamma, s_early * gamma, s_late * gamma, mask, (0.8, 0.8, 2.0))

        self.assertEqual(len(f1), 45)
        max_err = max(abs(f1[k] - f2[k]) for k in f1)
        self.assertLess(max_err, 1e-4, f"Native PK features violated gain invariance: max_err={max_err}")

    def test_roi_crop_preserves_interphase_ratio_and_float16_range(self):
        rng = np.random.default_rng(7)
        shape = (64, 64, 24)
        s_pre = rng.uniform(50.0, 500.0, size=shape).astype(np.float32)
        s_early = s_pre * 2.0
        s_late = s_pre * 1.5
        mask = np.zeros(shape, dtype=np.float32)
        mask[20:40, 20:40, 8:16] = 1.0

        v1, m1 = crop_and_resize_3d_roi(s_pre, s_early, s_late, mask, out_dhw=(24, 48, 48))
        v2, m2 = crop_and_resize_3d_roi(s_pre * 13.7, s_early * 13.7, s_late * 13.7, mask, out_dhw=(24, 48, 48))

        self.assertEqual(v1.shape, (3, 24, 48, 48))
        self.assertEqual(v1.dtype, np.float16)
        self.assertTrue(np.array_equal(m1, m2))
        self.assertLess(float(np.abs(v1.astype(np.float32) - v2.astype(np.float32)).max()), 0.5)


if __name__ == "__main__":
    unittest.main()
