"""Unit tests for IFS math, guided filtering, Ridge regression, and frozen GF-Ridge inference."""

from __future__ import annotations

import unittest

import numpy as np

from src.fusion import (
    ALPHAS,
    FEATURE_NAMES_11,
    FusionPair,
    GFRidgeModel,
    estimate_noise_mad,
    fit_ridge_subset,
    guided_denoise,
    guided_filter_fusion,
    intuitionistic,
    modality_feature_vector,
    predict_linear,
    verify_frozen_config_parity,
)


class TestFusionCore(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(17)
        self.a = rng.random((48, 48))
        self.b = rng.random((48, 48))

    def test_intuitionistic_axioms_and_published_numeric(self) -> None:
        m, n, h = intuitionistic(np.array([[0.0, 0.5, 1.0]]), 2.0)
        np.testing.assert_allclose(m, [[1.0, 0.75, 0.0]])
        np.testing.assert_allclose(n, [[0.0, 1.0 / 13.0, 1.0]])
        np.testing.assert_allclose(h, [[0.0, 1.0 - 0.75 - 1.0 / 13.0, 0.0]])
        for alpha in ALPHAS:
            m2, n2, h2 = intuitionistic(self.a, alpha)
            self.assertGreaterEqual(float(min(m2.min(), n2.min(), h2.min())), -1e-12)
            np.testing.assert_allclose(m2 + n2 + h2, 1.0, atol=1e-12)

    def test_fusion_pair_symmetry_and_identity(self) -> None:
        for alpha in ALPHAS:
            np.testing.assert_allclose(FusionPair(self.a, self.a).fuse(alpha), self.a, atol=1e-12)
            np.testing.assert_allclose(FusionPair(self.a, self.b).fuse(alpha), FusionPair(self.b, self.a).fuse(alpha), atol=1e-12)

    def test_guided_denoise_and_noise_estimation(self) -> None:
        np.testing.assert_array_equal(guided_denoise(self.a, 0.0), self.a)
        smoothed = guided_denoise(self.a, 0.1)
        self.assertLess(smoothed.std(), self.a.std())
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        clean = np.clip(0.5 + 0.3 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        noisy = np.clip(clean + np.random.default_rng(3).normal(0.0, 0.08, clean.shape), 0.0, 1.0)
        self.assertGreater(estimate_noise_mad(noisy), estimate_noise_mad(clean))

    def test_ridge_fit_predict_and_feature_vector(self) -> None:
        pair = FusionPair(self.a, self.b)
        f1, f2 = pair.fast_features()
        phi = modality_feature_vector(f1, f2)
        self.assertEqual(phi.shape, (len(FEATURE_NAMES_11),))

        rng = np.random.default_rng(5)
        X = rng.normal(0.0, 1.0, (40, len(FEATURE_NAMES_11)))
        y = 2.0 + 0.5 * X[:, 0] - 0.3 * X[:, 10]
        model = fit_ridge_subset(X, y, l2=0.5)
        pred = predict_linear(model, X[0])
        self.assertTrue(np.isfinite(pred))

    def test_frozen_gf_ridge_symmetry_identity_and_config(self) -> None:
        parity = verify_frozen_config_parity()
        self.assertTrue(parity["disk_file_checked"])

        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        clean = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        rng = np.random.default_rng(99)
        an = np.clip(clean + rng.normal(0.0, 0.08, clean.shape), 0.0, 1.0)
        bn = np.clip(clean + rng.normal(0.0, 0.02, clean.shape), 0.0, 1.0)

        for domain in ("brats", "harvard", "ixi", "ct_mri"):
            runner = GFRidgeModel.from_frozen(source_domain=domain)
            f_ab, w_ab = runner.fuse_with_weights(an, bn)
            f_ba, w_ba = runner.fuse_with_weights(bn, an)
            np.testing.assert_allclose(f_ab, f_ba, atol=1e-12)
            np.testing.assert_allclose(w_ab + w_ba, 1.0, atol=1e-12)
            np.testing.assert_allclose(runner(clean, clean), clean, atol=1e-12)
            self.assertTrue(((f_ab >= 0.0) & (f_ab <= 1.0)).all())

        out_helper = guided_filter_fusion(an, bn, GFRidgeModel.from_frozen("ixi").ridge_model)
        self.assertEqual(out_helper.shape, an.shape)


if __name__ == "__main__":
    unittest.main()
