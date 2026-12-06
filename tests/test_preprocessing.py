"""Unit tests for normalization, 3D registration/QC, and noise corruption protocols."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.preprocessing import (
    align_and_extract_subject,
    corrupt_modality,
    fit_slice_256,
    foreground_mask,
    get_external_noise_conditions,
    mask_dice,
    normalize_intensity,
)


class TestPreprocessing(unittest.TestCase):
    def test_ct_and_mri_normalization_and_256_fit(self) -> None:
        ct = np.array([[-1024.0, -100.0, 100.0, 300.0, 900.0]])
        np.testing.assert_allclose(normalize_intensity(ct, "ct_hu"), [[0.0, 0.0, 0.5, 1.0, 1.0]])

        mri = np.array([[0.0, 50.0, 100.0, 200.0, 400.0]])
        mr_norm = normalize_intensity(mri, "mri")
        self.assertEqual(float(mr_norm.min()), 0.0)
        self.assertLessEqual(float(mr_norm.max()), 1.0)

        big = np.ones((320, 200), dtype=np.float32)
        fitted = fit_slice_256(big, target_hw=256)
        self.assertEqual(fitted.shape, (256, 256))
        self.assertGreaterEqual(float(fitted.min()), 0.0)
        self.assertLessEqual(float(fitted.max()), 1.0)

    def test_noise_conditions_determinism_and_bounds(self) -> None:
        ixi_conds = get_external_noise_conditions("ixi")
        ct_conds = get_external_noise_conditions("ct_mri")
        self.assertEqual(len(ixi_conds), 12)
        self.assertEqual(len(ct_conds), 14)

        img = np.full((32, 32), 0.4, dtype=np.float64)
        for kind, param in [("clean", 0.0), ("rician", 0.05), ("gaussian", 0.08), ("ct_compound", {"I0": 80.0, "sigma_e": 0.025})]:
            c1 = corrupt_modality(img, kind, param, np.random.default_rng(42))
            c2 = corrupt_modality(img, kind, param, np.random.default_rng(42))
            np.testing.assert_array_equal(c1, c2)
            self.assertTrue(np.all(np.isfinite(c1)))
            if kind != "rician":
                self.assertGreaterEqual(float(c1.min()), 0.0)
                self.assertLessEqual(float(c1.max()), 1.0)

    def test_synthetic_3d_alignment_and_qc_extraction(self) -> None:
        zz, yy, xx = np.mgrid[0:36, 0:64, 0:64].astype(np.float64)
        r2 = ((zz - 18.0) / 14.0) ** 2 + ((yy - 32.0) / 22.0) ** 2 + ((xx - 32.0) / 20.0) ** 2
        brain = r2 <= 1.0
        v_ref = np.where(brain, 500.0 + 100.0 * np.sin(xx / 5.0), 0.0)
        v_mov = np.where(brain, 400.0 + 100.0 * np.cos(yy / 5.0), 0.0)
        m1 = foreground_mask(np.transpose(v_ref, (2, 1, 0)), "mri")
        self.assertAlmostEqual(mask_dice(m1, m1), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            p_ref = Path(tmp) / "ref.nii.gz"
            p_mov = Path(tmp) / "mov.nii.gz"
            out_npz = Path(tmp) / "subj.npz"
            nib.save(nib.Nifti1Image(np.transpose(v_ref, (2, 1, 0)).astype(np.float32), np.eye(4)), str(p_ref))
            nib.save(nib.Nifti1Image(np.transpose(v_mov, (2, 1, 0)).astype(np.float32), np.eye(4)), str(p_mov))
            rec = align_and_extract_subject(
                p_ref, p_mov, "mri", "mri", "SYNTH01", 1, out_npz, min_dice=0.75, use_sitk=False
            )
            self.assertEqual(rec["status"], "included")
            self.assertGreaterEqual(rec["post_reg_dice"], 0.99)
            with np.load(out_npz) as obj:
                self.assertEqual(obj["pairs"].shape, (3, 2, 256, 256))


if __name__ == "__main__":
    unittest.main()
