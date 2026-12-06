"""Unit tests for classical, denoise-then-fuse, and official deep learning baseline adapters."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.baselines import (
    DenoiseThenGFFRunner,
    DenoiseThenPatelRunner,
    GFFFixedEpsDetailRunner,
    GFFOriginalRunner,
    PatelOriginalRunner,
    build_phase3a_control_runners,
    patel_fusion,
)
from src.baselines.deep_learning import (
    ADAPTER_CLASSES,
    DEFAULT_DL_METHODS,
    IFCNN_PROVENANCE,
    UNAVAILABLE_MODELS,
    get_adapter,
    list_provenances,
    quantize_uint8_float64,
    verify_checkpoint_integrity,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestBaselinesAndAdapters(unittest.TestCase):
    def setUp(self) -> None:
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        self.clean_a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
        self.clean_b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)

    def test_classical_runners_and_phase3a_controls(self) -> None:
        p = PatelOriginalRunner()
        np.testing.assert_allclose(p(self.clean_a, self.clean_b), patel_fusion(self.clean_a, self.clean_b))
        gff = GFFOriginalRunner()
        out_gff = gff(self.clean_a, self.clean_b)
        self.assertEqual(out_gff.shape, self.clean_a.shape)
        self.assertTrue(((out_gff >= 0.0) & (out_gff <= 1.0)).all())

        gff_det = GFFFixedEpsDetailRunner()
        out_det = gff_det(self.clean_a, self.clean_b)
        self.assertTrue(np.all(np.isfinite(out_det)))

        # Verify gated controls bypass denoising cleanly on near-noise-free inputs
        controls = build_phase3a_control_runners()
        self.assertEqual(list(controls.keys()), ["Bilateral_Patel", "Bilateral_GFF", "NLM_Patel", "NLM_GFF"])
        np.testing.assert_allclose(controls["Bilateral_Patel"](self.clean_a, self.clean_b), p(self.clean_a, self.clean_b), atol=1e-12)
        np.testing.assert_allclose(controls["NLM_GFF"](self.clean_a, self.clean_b), gff(self.clean_a, self.clean_b), atol=1e-12)
        self.assertIsInstance(controls["NLM_Patel"], DenoiseThenPatelRunner)
        self.assertIsInstance(controls["NLM_GFF"], DenoiseThenGFFRunner)

    def test_dl_provenance_registry_and_unavailable_cgcn(self) -> None:
        self.assertEqual(DEFAULT_DL_METHODS, ["IFCNN_MAX", "SwinFusion_Med", "CDDFuse_MIF", "EMMA"])
        self.assertEqual(set(ADAPTER_CLASSES), set(DEFAULT_DL_METHODS))
        self.assertIn("CGCN_Fusion_2025", UNAVAILABLE_MODELS)
        self.assertEqual(UNAVAILABLE_MODELS["CGCN_Fusion_2025"]["status"], "unavailable_unverified")

        provs = list_provenances()
        self.assertEqual(len(provs), 4)
        for key in DEFAULT_DL_METHODS:
            adapter = get_adapter(key)
            self.assertFalse(adapter.is_loaded)
            with self.assertRaises(RuntimeError):
                adapter.fuse_pair(self.clean_a, self.clean_b)

        q = quantize_uint8_float64(np.array([[0.0, 0.5, 1.0]]))
        np.testing.assert_allclose(q, [[0.0, 128.0 / 255.0, 1.0]])

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "fake.pth"
            bad.write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError):
                verify_checkpoint_integrity(bad, IFCNN_PROVENANCE)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in local environment")
    def test_ifcnn_architecture_cpu_forward_smoke(self) -> None:
        from src.baselines.deep_learning.ifcnn import _build_verbatim_ifcnn

        model = _build_verbatim_ifcnn(fuse_scheme=0)
        model.eval()
        import torch

        ta = torch.zeros((1, 3, 32, 32))
        tb = torch.ones((1, 3, 32, 32))
        with torch.no_grad():
            out = model(ta, tb)
        self.assertEqual(tuple(out.shape), (1, 3, 32, 32))


if __name__ == "__main__":
    unittest.main()
