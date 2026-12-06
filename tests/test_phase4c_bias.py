"""Unit and artifact-integrity tests for Phase 4C NMI noise-shift bias validation."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
P4C_DIR = REPO_ROOT / "experiments" / "phase4c_bias_validation"
for _p in (REPO_ROOT, P4C_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase4c_bias as p4c  # noqa: E402
from src.evaluation import nmi  # noqa: E402
from src.fusion import FROZEN_CONFIG_SHA256  # noqa: E402


class TestPhase4CBiasValidation(unittest.TestCase):
    def test_asymmetric_condition_identification(self) -> None:
        ixi_asym = p4c.get_asymmetric_conditions("ixi")
        ct_asym = p4c.get_asymmetric_conditions("ct_mri")

        self.assertEqual(len(ixi_asym), 3)
        self.assertEqual({c["name"]: c["noisier"] for c in ixi_asym}, {
            "asym_rician_10_2": "A",
            "asym_rician_2_10": "B",
            "asym_gaussian_10_2": "A",
        })

        self.assertEqual(len(ct_asym), 5)
        self.assertEqual({c["name"]: c["noisier"] for c in ct_asym}, {
            "asym_rician_10_2": "A",
            "asym_rician_2_10": "B",
            "asym_gaussian_10_2": "A",
            "ct_lowdose_mri_2pct": "A",
            "ct_ultralow_mri_2pct": "A",
        })

        self.assertIsNone(p4c.determine_noisier_modality({"name": "clean", "modA": ("clean", 0.0), "modB": ("clean", 0.0)}))
        self.assertIsNone(
            p4c.determine_noisier_modality({"name": "both_rician_5pct", "modA": ("rician", 0.05), "modB": ("rician", 0.05)})
        )
        with self.assertRaises(ValueError):
            z = np.zeros((16, 16), dtype=np.float64)
            p4c.compute_slice_nmi_bias(
                z, z, z, z, z, {"name": "clean", "modA": ("clean", 0.0), "modB": ("clean", 0.0)}
            )

    def test_source_specific_vs_pair_average_shift_distinction(self) -> None:
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        clean_a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        clean_b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
        rng = np.random.default_rng(123)
        noisy_a = np.clip(clean_a + rng.normal(0.0, 0.10, clean_a.shape), 0.0, 1.0)
        noisy_b = np.clip(clean_b + rng.normal(0.0, 0.02, clean_b.shape), 0.0, 1.0)
        fused = 0.7 * noisy_a + 0.3 * clean_b

        cond_a = {"name": "asym_gaussian_10_2", "modA": ("gaussian", 0.10), "modB": ("gaussian", 0.02), "noisier": "A"}
        res_a = p4c.compute_slice_nmi_bias(clean_a, clean_b, noisy_a, noisy_b, fused, cond_a, method="Synthetic")
        expected_target = nmi(noisy_a, fused) - nmi(clean_a, fused)
        expected_pair = 0.5 * (nmi(noisy_a, fused) + nmi(noisy_b, fused)) - 0.5 * (nmi(clean_a, fused) + nmi(clean_b, fused))

        self.assertEqual(res_a["noisy_side"], "modA")
        self.assertAlmostEqual(res_a["noise_shift_delta"], expected_target, places=12)
        self.assertAlmostEqual(res_a["pair_nmi_shift"], expected_pair, places=12)
        self.assertNotAlmostEqual(res_a["noise_shift_delta"], res_a["pair_nmi_shift"], places=5)

        cond_b = {"name": "asym_rician_2_10", "modA": ("rician", 0.02), "modB": ("rician", 0.10), "noisier": "B"}
        res_b = p4c.compute_slice_nmi_bias(clean_a, clean_b, noisy_a, noisy_b, fused, cond_b, method="Synthetic")
        self.assertEqual(res_b["noisy_side"], "modB")
        self.assertAlmostEqual(res_b["nmi_target_clean_gt"], nmi(clean_b, fused), places=12)
        self.assertAlmostEqual(res_b["nmi_target_corrupt_in"], nmi(noisy_b, fused), places=12)

    def test_checkpoint_validation_rejects_stale_or_incomplete(self) -> None:
        smoke = p4c.run_classical_bias_smoke()
        self.assertEqual(smoke["status"], "PASS")
        self.assertEqual(smoke["n_methods_evaluated"], 10)
        self.assertEqual(smoke["ixi_noisy_bias_rows"], 10)

        sample_row = p4c.compute_slice_nmi_bias(
            np.zeros((16, 16)),
            np.ones((16, 16)),
            np.zeros((16, 16)),
            np.ones((16, 16)),
            np.full((16, 16), 0.5),
            {"name": "asym_rician_10_2", "modA": ("rician", 0.10), "modB": ("rician", 0.02), "noisier": "A"},
            method="A5_B2_GF_Ridge",
            dataset="ixi",
            case_id="IXI_TEST",
            slice_index=0,
        )
        base_ckpt = {
            "dataset": "ixi",
            "case_id": "IXI_TEST",
            "protocol_id": p4c.EXPECTED_PROTOCOL_ID,
            "frozen_model_sha256": FROZEN_CONFIG_SHA256,
            "records": [sample_row],
        }

        # Rejects wrong protocol_id
        bad_proto = copy.deepcopy(base_ckpt)
        bad_proto["protocol_id"] = "stale_protocol_hash"
        with self.assertRaises(ValueError):
            p4c.validate_bias_checkpoint(
                bad_proto, expected_dataset="ixi", expected_methods=["A5_B2_GF_Ridge"], expected_slices=1
            )

        # Rejects wrong frozen SHA256
        bad_sha = copy.deepcopy(base_ckpt)
        bad_sha["frozen_model_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            p4c.validate_bias_checkpoint(
                bad_sha, expected_dataset="ixi", expected_methods=["A5_B2_GF_Ridge"], expected_slices=1
            )

        # Rejects incomplete condition set (only 1 of 3 IXI conditions)
        with self.assertRaises(ValueError):
            p4c.validate_bias_checkpoint(
                base_ckpt, expected_dataset="ixi", expected_methods=["A5_B2_GF_Ridge"], expected_slices=1
            )

        # Rejects NaN metric
        nan_row = dict(sample_row, noise_shift_delta=float("nan"))
        with self.assertRaises(ValueError):
            p4c.validate_bias_checkpoint(
                {**base_ckpt, "records": [nan_row]},
                expected_dataset="ixi",
                expected_methods=["A5_B2_GF_Ridge"],
                expected_slices=1,
            )

    def test_verify_phase4c_artifacts_full_aggregation_parity(self) -> None:
        report = p4c.verify_phase4c_artifacts(
            results_dir=REPO_ROOT / "results",
            configs_dir=REPO_ROOT / "configs",
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["per_slice_rows"], 11760)
        self.assertEqual(report["n_methods"], 14)
        self.assertEqual(report["dl_checkpoints_verified"], 4)
        self.assertLess(report["max_diff_target_patient_condition"], 1e-12)
        self.assertLess(report["max_diff_target_patient"], 1e-12)
        self.assertLess(report["max_diff_target_condition_summary"], 1e-12)
        for ds in ("ixi", "ct_mri"):
            self.assertLess(report["max_diff_noisy_bias_full"][ds], 1e-12)
            self.assertLess(report["max_diff_pair_nmi_shift_vs_per_slice"][ds], 1e-7)
        self.assertLess(report["archive_nmi_parity_non_emma_max"], 1e-12)
        self.assertLess(report["archive_nmi_parity_emma_max"], 3.5e-6)


if __name__ == "__main__":
    unittest.main()
