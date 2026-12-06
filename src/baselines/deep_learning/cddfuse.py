"""Official CDDFuse-MIF (Zhaozixiang1228/MMIF-CDDFuse, CVPR 2023) adapter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    AdapterProvenance,
    DLModelAdapter,
    download_official_file,
    pad_to_multiple_reflect,
    quantize_uint8_float64,
    strip_module_prefix,
    verify_checkpoint_integrity,
)

CDDFUSE_RAW_NET_URL = "https://raw.githubusercontent.com/Zhaozixiang1228/MMIF-CDDFuse/main/net.py"

CDDFUSE_PROVENANCE = AdapterProvenance(
    method_key="CDDFuse_MIF",
    display_name="CDDFuse-MIF (CVPR 2023)",
    year=2023,
    venue="CVPR 2023",
    paper_reference="Zhao et al., CVPR (2023) 5906-5916",
    repo_url="https://github.com/Zhaozixiang1228/MMIF-CDDFuse",
    checkpoint_relpath="models/CDDFuse_MIF.pth",
    checkpoint_raw_url="https://raw.githubusercontent.com/Zhaozixiang1228/MMIF-CDDFuse/main/models/CDDFuse_MIF.pth",
    expected_git_blob_sha1="072e39abce5979c0568ee510713c123c28160f12",
    expected_size_bytes=4824735,
    training_datasets="Dedicated medical fine-tuned checkpoint (CDDFuse_MIF.pth) for Harvard CT/PET/SPECT-MRI fusion",
    domain_overlap_note=(
        "Dedicated MIF weights trained in-domain on Harvard CT/PET/SPECT-MRI pairs; zero patient "
        "overlap with IXI T1/T2 MRI or Zenodo 2025 Paired Head CT-MRI (evaluated zero-shot on IXI)."
    ),
    official_preprocessing=(
        "Official test_MIF.py: single-channel float32 [0, 1], shared Restormer Encoder + summed "
        "Base/Detail features -> Decoder(None, fF_B, fF_D) -> per-image min-max normalization -> uint8."
    ),
    input_dtype="float32_single_channel_0_1",
    modality_order_note="Symmetric in (modA, modB): shared Encoder with element-wise summation of base and detail features.",
)


def _import_cddfuse_modules(repo_dir: Path | None, allow_download: bool = False):
    if repo_dir is None:
        raise FileNotFoundError("CDDFuse requires repo_dir containing net.py")
    net_py = Path(repo_dir) / "net.py"
    if not net_py.exists():
        if allow_download:
            download_official_file(CDDFUSE_RAW_NET_URL, net_py, min_bytes=5_000)
        else:
            raise FileNotFoundError(f"Missing official CDDFuse net.py: {net_py}")
    spec = importlib.util.spec_from_file_location("official_cddfuse_net", net_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {net_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["official_cddfuse_net"] = mod
    spec.loader.exec_module(mod)
    return (
        mod.Restormer_Encoder,
        mod.Restormer_Decoder,
        mod.BaseFeatureExtraction,
        mod.DetailFeatureExtraction,
    )


class CDDFuseMIFAdapter(DLModelAdapter):
    """Adapter for official CVPR 2023 CDDFuse Medical Image Fusion checkpoint."""

    provenance = CDDFUSE_PROVENANCE

    def __init__(self) -> None:
        super().__init__()
        self.encoder = None
        self.decoder = None
        self.base_fuse = None
        self.detail_fuse = None
        self.device = None

    def load(
        self,
        repo_dir: Path | None = None,
        checkpoint_path: Path | None = None,
        device: str = "auto",
        allow_download: bool = False,
        verify_hash: bool = True,
    ) -> dict[str, Any]:
        import torch

        self.device = self._resolve_device(device)
        if repo_dir is None:
            raise FileNotFoundError("CDDFuse requires repo_dir containing net.py")
        repo_path = Path(repo_dir)
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else repo_path / self.provenance.checkpoint_relpath
        if not ckpt.exists() and allow_download:
            download_official_file(self.provenance.checkpoint_raw_url, ckpt, min_bytes=1_000_000)

        info = (
            verify_checkpoint_integrity(ckpt, self.provenance)
            if verify_hash
            else {"method": self.provenance.method_key, "path": str(ckpt), "verified": False}
        )
        enc_cls, dec_cls, base_cls, det_cls = _import_cddfuse_modules(repo_path, allow_download=allow_download)
        self.encoder = enc_cls().to(self.device)
        self.decoder = dec_cls().to(self.device)
        self.base_fuse = base_cls(dim=64, num_heads=8).to(self.device)
        self.detail_fuse = det_cls(num_layers=1).to(self.device)

        checkpoint = torch.load(ckpt, map_location=self.device)
        enc_key = "CDDF_Encoder" if "CDDF_Encoder" in checkpoint else "DIDF_Encoder"
        dec_key = "CDDF_Decoder" if "CDDF_Decoder" in checkpoint else "DIDF_Decoder"
        self.encoder.load_state_dict(strip_module_prefix(checkpoint[enc_key]), strict=True)
        self.decoder.load_state_dict(strip_module_prefix(checkpoint[dec_key]), strict=True)
        self.base_fuse.load_state_dict(strip_module_prefix(checkpoint["BaseFuseLayer"]), strict=True)
        self.detail_fuse.load_state_dict(strip_module_prefix(checkpoint["DetailFuseLayer"]), strict=True)

        self.encoder.eval()
        self.decoder.eval()
        self.base_fuse.eval()
        self.detail_fuse.eval()
        self.checkpoint_info = info
        self.is_loaded = True
        return info

    def _forward_pair_tensor(
        self,
        a_np: np.ndarray,
        b_np: np.ndarray,
        *,
        dataset: str,
        modal_names: tuple[str, str] | None = None,
    ) -> np.ndarray:
        import torch

        t_a, (h_orig, w_orig) = pad_to_multiple_reflect(
            torch.from_numpy(a_np[None, None, :, :]).to(self.device), multiple=8
        )
        t_b, _ = pad_to_multiple_reflect(
            torch.from_numpy(b_np[None, None, :, :]).to(self.device), multiple=8
        )
        with torch.no_grad():
            f_a_b, f_a_d, _ = self.encoder(t_a)
            f_b_b, f_b_d, _ = self.encoder(t_b)
            f_f_b = self.base_fuse(f_a_b + f_b_b)
            f_f_d = self.detail_fuse(f_a_d + f_b_d)
            data_fuse, _ = self.decoder(None, f_f_b, f_f_d)
            data_fuse = data_fuse[:, :, :h_orig, :w_orig]
            d_min = torch.min(data_fuse)
            d_max = torch.max(data_fuse)
            data_fuse = (data_fuse - d_min) / (d_max - d_min).clamp_min(1e-8)
            out_np = data_fuse[0, 0].clamp(0.0, 1.0).detach().cpu().numpy()
        return quantize_uint8_float64(out_np)
