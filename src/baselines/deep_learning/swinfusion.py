"""Official SwinFusion Medical CT-MRI (Linfeng-Tang/SwinFusion, IEEE/CAA JAS 2022) adapter."""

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
    quantize_uint8_float64,
    strip_module_prefix,
    verify_checkpoint_integrity,
)

SWINFUSION_RAW_NET_URL = (
    "https://raw.githubusercontent.com/Linfeng-Tang/SwinFusion/master/models/network_swinfusion1.py"
)

SWINFUSION_PROVENANCE = AdapterProvenance(
    method_key="SwinFusion_Med",
    display_name="SwinFusion-Med (2022)",
    year=2022,
    venue="IEEE/CAA Journal of Automatica Sinica",
    paper_reference="Ma et al., IEEE/CAA JAS 9(7) (2022) 1200-1217",
    repo_url="https://github.com/Linfeng-Tang/SwinFusion",
    checkpoint_relpath="Model/Medical_Fusion-CT-MRI/Medical_Fusion/models/10000_E.pth",
    checkpoint_raw_url=(
        "https://raw.githubusercontent.com/Linfeng-Tang/SwinFusion/master/"
        "Model/Medical_Fusion-CT-MRI/Medical_Fusion/models/10000_E.pth"
    ),
    expected_git_blob_sha1="aebccd35a8728387fd957120d65bbfa15608455f",
    expected_size_bytes=55310401,
    training_datasets="Harvard Whole Brain Atlas CT-MRI (Medical_Fusion-CT-MRI checkpoint, 10000_E.pth EMA weights)",
    domain_overlap_note=(
        "Trained on Harvard CT-MRI (same CT-MRI domain as Zenodo CT-MRI cohort, though zero patient "
        "overlap with Zenodo 2025 Head CT-MRI or IXI T1/T2 MRI; evaluated zero-shot on IXI T1/T2)."
    ),
    official_preprocessing=(
        "Official test_swinfusion.py: single-channel float32 [0, 1], window_size=8 flip-padding, "
        "cropped back to (H, W) and quantized via util.tensor2uint; modality order mapped A=MRI, B=CT "
        "matching train_swinfusion_med_220330_095230.json."
    ),
    input_dtype="float32_single_channel_0_1",
    modality_order_note="Asymmetric branches (Ex_A trained on MRI, Ex_B trained on CT): mapped MRI->img_a, CT->img_b for ct_mri.",
)


def _import_swinfusion_class(repo_dir: Path | None, allow_download: bool = False):
    """Import official SwinFusion class from cloned repo or cached network_swinfusion1.py."""
    if repo_dir is None:
        raise FileNotFoundError("SwinFusion repo_dir is required to load official network_swinfusion1.py")
    net_py = Path(repo_dir) / "models" / "network_swinfusion1.py"
    if not net_py.exists():
        if allow_download:
            download_official_file(SWINFUSION_RAW_NET_URL, net_py, min_bytes=5_000)
        else:
            raise FileNotFoundError(f"Missing official SwinFusion network file: {net_py}")
    spec = importlib.util.spec_from_file_location("official_swinfusion1", net_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {net_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["official_swinfusion1"] = mod
    spec.loader.exec_module(mod)
    return mod.SwinFusion


class SwinFusionMedAdapter(DLModelAdapter):
    """Adapter for official SwinFusion Medical CT-MRI checkpoint (10000_E.pth)."""

    provenance = SWINFUSION_PROVENANCE

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.device = None
        self.window_size = 8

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
            raise FileNotFoundError("SwinFusion requires repo_dir containing models/network_swinfusion1.py")
        repo_path = Path(repo_dir)
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else repo_path / self.provenance.checkpoint_relpath
        if not ckpt.exists() and allow_download:
            download_official_file(self.provenance.checkpoint_raw_url, ckpt, min_bytes=10_000_000)

        info = (
            verify_checkpoint_integrity(ckpt, self.provenance)
            if verify_hash
            else {"method": self.provenance.method_key, "path": str(ckpt), "verified": False}
        )
        swin_cls = _import_swinfusion_class(repo_path, allow_download=allow_download)
        model = swin_cls(
            upscale=1,
            in_chans=1,
            img_size=128,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6],
            embed_dim=60,
            num_heads=[6, 6, 6, 6],
            mlp_ratio=2,
            upsampler=None,
            resi_connection="1conv",
        )
        raw_ckpt = torch.load(ckpt, map_location=self.device)
        state = raw_ckpt["params"] if isinstance(raw_ckpt, dict) and "params" in raw_ckpt else raw_ckpt
        model.load_state_dict(strip_module_prefix(state), strict=True)
        model.to(self.device)
        model.eval()
        self.model = model
        self.checkpoint_info = info
        self.is_loaded = True
        return info

    @staticmethod
    def _align_modalities(
        a_np: np.ndarray,
        b_np: np.ndarray,
        dataset: str,
        modal_names: tuple[str, str] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map dataset channels to SwinFusion's trained (A=MRI, B=CT) branch order."""
        if modal_names is not None and tuple(m.upper() for m in modal_names) == ("CT", "MRI"):
            return b_np, a_np
        if dataset == "ct_mri":
            return b_np, a_np
        return a_np, b_np

    def _forward_pair_tensor(
        self,
        a_np: np.ndarray,
        b_np: np.ndarray,
        *,
        dataset: str,
        modal_names: tuple[str, str] | None = None,
    ) -> np.ndarray:
        import torch

        in_a, in_b = self._align_modalities(a_np, b_np, dataset, modal_names)
        img_a = torch.from_numpy(in_a[None, None, :, :]).to(self.device)
        img_b = torch.from_numpy(in_b[None, None, :, :]).to(self.device)
        _, _, h_old, w_old = img_a.size()
        ws = self.window_size
        h_pad = (h_old // ws + 1) * ws - h_old
        w_pad = (w_old // ws + 1) * ws - w_old
        img_a = torch.cat([img_a, torch.flip(img_a, [2])], 2)[:, :, : h_old + h_pad, :]
        img_a = torch.cat([img_a, torch.flip(img_a, [3])], 3)[:, :, :, : w_old + w_pad]
        img_b = torch.cat([img_b, torch.flip(img_b, [2])], 2)[:, :, : h_old + h_pad, :]
        img_b = torch.cat([img_b, torch.flip(img_b, [3])], 3)[:, :, :, : w_old + w_pad]
        with torch.no_grad():
            out = self.model(img_a, img_b)[..., :h_old, :w_old]
            out_np = out.detach()[0, 0].clamp(0.0, 1.0).cpu().numpy()
        return quantize_uint8_float64(out_np)
