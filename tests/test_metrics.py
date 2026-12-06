"""Unit tests for all 8 image fusion quality metrics and statistical testing utilities."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluation import (
    METRIC_KEYS,
    EdgeMetric,
    apply_holm_correction,
    bootstrap_ci,
    compute_all_metrics,
    is_asymmetric_condition,
    nmi,
    paired_stats,
    ssim_pair,
)


class TestMetricsAndStats(unittest.TestCase):
    def test_all_eight_metrics_identity_and_edge_preference(self) -> None:
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
        flat = np.full_like(a, 0.5)

        scores_a = compute_all_metrics(a, b, a)
        self.assertEqual(list(scores_a.keys()), METRIC_KEYS)
        self.assertTrue(all(np.isfinite(v) for v in scores_a.values()))
        self.assertAlmostEqual(ssim_pair(a, a), 1.0, places=6)

        edge_m = EdgeMetric(a, a)
        self.assertGreater(edge_m(a), edge_m(flat))
        self.assertAlmostEqual(nmi(a, a), 1.0, places=6)

    def test_paired_stats_holm_and_asymmetric_classifier(self) -> None:
        scores_a = {f"c{i}": float(v) for i, v in enumerate(np.linspace(0.45, 0.65, 20))}
        scores_b = {k: v - 0.05 for k, v in scores_a.items()}
        st = paired_stats(scores_a, scores_b, "A_vs_B", n_boot=200)
        self.assertGreater(st["mean_diff"], 0.0)
        self.assertEqual(st["wins"], 20)
        self.assertLess(st["wilcoxon_p"], 0.01)

        diffs = np.array([scores_a[k] - scores_b[k] for k in sorted(scores_a)])
        lo, hi = bootstrap_ci(diffs, n_boot=200, seed=771)
        self.assertAlmostEqual(lo, 0.05, places=6)
        self.assertAlmostEqual(hi, 0.05, places=6)

        rows = [
            {"p_raw": 0.001, "metric": "qabf"},
            {"p_raw": 0.04, "metric": "ssim"},
        ]
        apply_holm_correction(rows, p_key="p_raw", out_key="p_holm")
        self.assertAlmostEqual(rows[0]["p_holm"], 0.002)
        self.assertAlmostEqual(rows[1]["p_holm"], 0.04)

        from src.preprocessing import get_external_noise_conditions

        conds = {c["name"]: c for c in get_external_noise_conditions("ct_mri")}
        self.assertEqual(is_asymmetric_condition(conds["asym_rician_10_2"]), "A")
        self.assertEqual(is_asymmetric_condition(conds["asym_gaussian_10_2"]), "A")
        self.assertEqual(is_asymmetric_condition(conds["ct_ultralow_mri_2pct"]), "A")
        self.assertEqual(is_asymmetric_condition(conds["asym_rician_2_10"]), "B")
        self.assertIsNone(is_asymmetric_condition(conds["both_rician_5pct"]))
        self.assertIsNone(is_asymmetric_condition(conds["clean"]))


if __name__ == "__main__":
    unittest.main()
