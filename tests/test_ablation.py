"""Unit tests for Phase 1.9 controlled ablation ladder (A0-A5 and B1-B5)."""

from __future__ import annotations

import unittest

import numpy as np

from src.baselines import PatelOriginalRunner
from src.fusion import AblationRunner, FusionPair, build_frozen_runners, select_ablation_base


class TestAblationLadder(unittest.TestCase):
    def setUp(self) -> None:
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        self.clean_a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        self.clean_b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
        rng = np.random.default_rng(44)
        self.an = np.clip(self.clean_a + rng.normal(0.0, 0.08, self.clean_a.shape), 0.0, 1.0)
        self.bn = np.clip(self.clean_b + rng.normal(0.0, 0.02, self.clean_b.shape), 0.0, 1.0)

    def test_a0_matches_patel_and_b2_gamma0_matches_b1(self) -> None:
        a0 = AblationRunner.from_variant("A0_Patel")
        patel = PatelOriginalRunner()
        np.testing.assert_array_equal(a0(self.an, self.bn), patel(self.an, self.bn))

        pair = FusionPair(self.an, self.bn)
        feats = pair.fast_features()
        b1, w1 = select_ablation_base(pair.ba, pair.bb, "lv", gamma=0.0, features=feats)
        b2_zero, w2 = select_ablation_base(pair.ba, pair.bb, "b2", gamma=0.0, features=feats)
        np.testing.assert_allclose(b1, b2_zero, atol=1e-12)
        np.testing.assert_allclose(w1, w2, atol=1e-12)

    def test_symmetry_and_stability_for_a0_to_a5(self) -> None:
        frozen_a5 = build_frozen_runners("brats")["A5_B2_GF_Ridge"]
        variants = [
            "A0_Patel",
            "A1_LV_Raw",
            "A2_B2_Raw",
            "A3_B2_GF_Ungated",
            "A4_B2_GF_Gated",
            "A5_B2_GF_Ridge",
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                runner = AblationRunner.from_variant(
                    variant, gamma=0.75, kappa=5.0, ridge_model=frozen_a5.ridge_model
                )
                f_ab, w_ab = runner.fuse_with_weights(self.an, self.bn)
                f_ba, w_ba = runner.fuse_with_weights(self.bn, self.an)
                np.testing.assert_allclose(f_ab, f_ba, atol=1e-12)
                np.testing.assert_allclose(w_ab + w_ba, 1.0, atol=1e-12)
                self.assertTrue(np.all(np.isfinite(f_ab)))
                self.assertTrue(((f_ab >= 0.0) & (f_ab <= 1.0)).all())

    def test_all_base_selectors_valid(self) -> None:
        pair = FusionPair(self.an, self.bn)
        feats = pair.fast_features()
        for rule in ("ifs", "lv", "b2"):
            base, w1 = select_ablation_base(pair.ba, pair.bb, rule, gamma=0.5, features=feats)
            self.assertEqual(base.shape, self.an.shape)
            self.assertTrue(((w1 >= 0.0) & (w1 <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
