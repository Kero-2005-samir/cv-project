"""CLI --help verification, Phase 3B/4A/4B artifact verification, and src-vs-legacy numerical parity tests."""

from __future__ import annotations

import importlib
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import GFFOriginalRunner, PatelOriginalRunner  # noqa: E402
from src.evaluation import METRIC_KEYS, compute_all_metrics  # noqa: E402
from src.fusion import FROZEN_CONFIG_SHA256, GFRidgeModel  # noqa: E402


class TestCliAndParity(unittest.TestCase):
    def test_src_vs_archival_numerical_parity(self) -> None:
        exp_p2 = REPO_ROOT / "experiments" / "phase2_external_validation"
        exp_p1 = REPO_ROOT / "experiments" / "phase1_model_development"
        for p in (exp_p2, exp_p1):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        phase2_core = importlib.import_module("phase2_core")
        p19_parity = phase2_core.verify_numerical_parity_with_phase19()
        self.assertEqual(p19_parity["sha256"], FROZEN_CONFIG_SHA256)
        for dom in ("harvard", "brats"):
            dom_rep = p19_parity["domains"][dom]
            self.assertEqual(dom_rep["status"], "EXACT_PARITY")
            self.assertLess(dom_rep["max_diff_a4"], 1e-12)
            self.assertLess(dom_rep["max_diff_a5"], 1e-12)

        # Also compare directly against the preserved Phase 1.9 archival ablation script
        p19_mod = importlib.import_module("phase1_9_final_ablation")
        legacy_cfg = phase2_core.FROZEN_PHASE1_9_CONFIG["per_dataset"]

        disk_chk = phase2_core.verify_frozen_config_matches_disk()
        self.assertTrue(disk_chk["disk_file_checked"])
        self.assertEqual(disk_chk["sha256"], FROZEN_CONFIG_SHA256)

        rng = np.random.default_rng(20261201)
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        clean_a = np.clip(0.45 + 0.30 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        clean_b = np.clip(0.45 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
        noisy_a = np.clip(clean_a + rng.normal(0.0, 0.08, clean_a.shape), 0.0, 1.0)
        noisy_b = np.clip(clean_b + rng.normal(0.0, 0.02, clean_b.shape), 0.0, 1.0)

        for domain in ("harvard", "brats"):
            legacy_runners = dict(phase2_core.build_phase2_runners(domain))
            src_a5 = GFRidgeModel.from_frozen(source_domain=domain)
            src_patel = PatelOriginalRunner()
            src_gff = GFFOriginalRunner()

            f_src, w_src = src_a5.fuse_with_weights(noisy_a, noisy_b)
            f_leg, w_leg = legacy_runners["A5_B2_GF_Ridge"].fuse_with_weights(noisy_a, noisy_b)
            np.testing.assert_allclose(f_src, f_leg, atol=1e-12)
            np.testing.assert_allclose(w_src, w_leg, atol=1e-12)
            np.testing.assert_allclose(src_patel(noisy_a, noisy_b), legacy_runners["Patel_original"](noisy_a, noisy_b), atol=1e-12)
            np.testing.assert_allclose(src_gff(noisy_a, noisy_b), legacy_runners["GFF_original"](noisy_a, noisy_b), atol=1e-12)

            p = legacy_cfg[domain]["params"]
            arch_a5 = p19_mod.AblationRunner.from_variant(
                "A5_B2_GF_Ridge",
                gamma=p["gamma"],
                kappa=p["kappa"],
                tau_n=p["tau_n"],
                base_win=p["base_win"],
                gf_win=p["gf_win"],
                ridge_model=legacy_cfg[domain]["a5_ridge_model"],
            )
            np.testing.assert_allclose(f_src, arch_a5(noisy_a, noisy_b), atol=1e-12)

            # Verify metric parity between src.evaluation and phase2_core
            m_src = compute_all_metrics(clean_a, clean_b, f_src)
            m_leg = phase2_core.compute_all_metrics(clean_a, clean_b, f_leg)
            for k in METRIC_KEYS:
                self.assertAlmostEqual(m_src[k], m_leg[k], places=12)

    def test_phase3b_core_imports_and_phase4ab_verifiers(self) -> None:
        exp_p3b = REPO_ROOT / "experiments" / "phase3b_dl_benchmark"
        exp_p4a = REPO_ROOT / "experiments" / "phase4a_extended_ablation"
        exp_p4b = REPO_ROOT / "experiments" / "phase4b_failure_analysis"
        exp_p4c = REPO_ROOT / "experiments" / "phase4c_bias_validation"
        for p in (exp_p3b, exp_p4a, exp_p4b, exp_p4c):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        phase3b_core = importlib.import_module("phase3b_core")
        self.assertEqual(phase3b_core.DEFAULT_DL_METHODS, ["IFCNN_MAX", "SwinFusion_Med", "CDDFuse_MIF", "EMMA"])
        self.assertIn("CGCN_Fusion_2025", phase3b_core.UNAVAILABLE_MODELS)
        self.assertEqual(phase3b_core.A5_METHOD, "A5_B2_GF_Ridge")

        run_brats4a = importlib.import_module("run_brats4a")
        rep_4a = run_brats4a.verify_phase4a_artifacts(REPO_ROOT / "results")
        self.assertEqual(rep_4a["status"], "PASS")
        self.assertEqual(rep_4a["brats_methods"], 8)
        self.assertLess(rep_4a["external_max_archive_diff"], 1e-12)

        smoke_4a = run_brats4a.run_smoke()
        self.assertEqual(smoke_4a["status"], "PASS")
        self.assertEqual(smoke_4a["methods_evaluated"], 8)

        phase4b = importlib.import_module("phase4b_failure_analysis")
        rep_4b = phase4b.verify_phase4b_artifacts(REPO_ROOT / "results")
        self.assertEqual(rep_4b["status"], "PASS")
        self.assertEqual(rep_4b["failure_summary_rows"], 18)
        self.assertEqual(rep_4b["figure_count"], 6)
        self.assertLess(rep_4b["max_edge_decomposition_residual"], 1e-12)

        gff_diag = importlib.import_module("audit_gff_phase4c")
        rep_gff = gff_diag.verify_gff_diagnostic()
        self.assertEqual(rep_gff["status"], "PASS")
        self.assertEqual(rep_gff["rows"], 840)
        self.assertEqual(rep_gff["near_unity_counts"], {"ct_mri": 114, "ixi": 208})
        self.assertLess(rep_gff["max_archive_diff"], 1e-12)

    def test_cli_help_commands_without_datasets(self) -> None:
        cli_invocations = [
            ["scripts/run_experiments.py", "--help"],
            ["scripts/run_experiments.py", "check-frozen"],
            ["scripts/download_datasets.py", "--help"],
            ["scripts/generate_figures.py", "--help"],
            ["experiments/phase1_9_ablation_confirmatory/phase1_9_final_ablation.py", "--help"],
            ["experiments/phase2_external_validation/phase2_core.py", "--help"],
            ["experiments/phase2_external_validation/phase2_data.py", "--help"],
            ["experiments/phase3a_denoising_controls/phase3a.py", "--help"],
            ["experiments/phase3b_dl_benchmark/phase3b_core.py", "--help"],
            ["experiments/phase3c_roi_and_timing/phase3c_analysis.py", "--help"],
            ["experiments/phase4a_extended_ablation/run_brats4a.py", "--help"],
            ["experiments/phase4b_failure_analysis/phase4b_failure_analysis.py", "--help"],
            ["experiments/phase4c_bias_validation/phase4c_bias.py", "--help"],
            ["experiments/phase4c_bias_validation/audit_gff_phase4c.py", "--help"],
            ["scripts/run_experiments.py", "run-phase", "phase4c_bias", "--", "--help"],
            ["scripts/run_experiments.py", "run-phase", "phase4c_gff_audit", "--", "--help"],
        ]
        for args in cli_invocations:
            res = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / args[0]), *args[1:]],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=f"CLI failed for {args}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
