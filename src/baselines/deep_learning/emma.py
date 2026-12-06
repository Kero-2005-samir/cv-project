"""Official EMMA (Zhaozixiang1228/MMIF-EMMA, CVPR 2024) adapter."""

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

EMMA_RAW_NET_URL = "https://raw.githubusercontent.com/Zhaozixiang1228/MMIF-EMMA/main/nets/Ufuser.py"

EMMA_PROVENANCE = AdapterProvenance(
    method_key="EMMA",
    display_name="EMMA (CVPR 2024)",
    year=2024,
    venue="CVPR 2024",
    paper_reference="Zhao et al., CVPR (2024) Equivariant Multi-Modality Image Fusion",
    repo_url="https://github.com/Zhaozixiang1228/MMIF-EMMA",
    checkpoint_relpath="model/EMMA.pth",
    checkpoint_raw_url="https://raw.githubusercontent.com/Zhaozixiang1228/MMIF-EMMA/main/model/EMMA.pth",
    expected_git_blob_sha1="46f382475767323b83f3f7f52dc2bed0ac6b7476",
    expected_size_bytes=6187700,
    training_datasets="MSRS multi-modal dataset with equivariant self-supervised training (evaluated on IVF and Harvard MIF in CVPR 2024)",
    domain_overlap_note=(
        "Zero training overlap with IXI or Zenodo CT-MRI (self-supervised training on MSRS); "
        "evaluated zero-shot on both IXI T1/T2 and Zenodo CT-MRI."
    ),
    official_preprocessing=(
        "Official test.py: single-channel float32 [0, 1], Ufuser(i, v) with 32-px divisibility "
        "handling (exact for 256x256), per-image min-max normalization -> uint8."
    ),
    input_dtype="float32_single_channel_0_1",
    modality_order_note="Dual-encoder (i, v): mapped (CT->i, MRI->v) for ct_mri and (T2->i, T1->v) for ixi.",
)


def _import_emma_ufuser(repo_dir: Path | None, allow_download: bool = False):
    if repo_dir is None:
        raise FileNotFoundError("EMMA requires repo_dir containing nets/Ufuser.py")
    net_py = Path(repo_dir) / "nets" / "Ufuser.py"
    if not net_py.exists():
        if allow_download:
            download_official_file(EMMA_RAW_NET_URL, net_py, min_bytes=5_000)
        else:
            raise FileNotFoundError(f"Missing official EMMA Ufuser.py: {net_py}")
    spec = importlib.util.spec_from_file_location("official_emma_ufuser", net_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {net_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["official_emma_ufuser"] = mod
    spec.loader.exec_module(mod)
    return mod.Ufuser


class EMMAAdapter(DLModelAdapter):
    """Adapter for official CVPR 2024 EMMA U-Fuser checkpoint."""

    provenance = EMMA_PROVENANCE

    def __init__(self) -> None:
        super().__init__()
        self.model = None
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
            raise FileNotFoundError("EMMA requires repo_dir containing nets/Ufuser.py")
        repo_path = Path(repo_dir)
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else repo_path / self.provenance.checkpoint_relpath
        if not ckpt.exists() and allow_download:
            download_official_file(self.provenance.checkpoint_raw_url, ckpt, min_bytes=1_000_000)

        info = (
            verify_checkpoint_integrity(ckpt, self.provenance)
            if verify_hash
            else {"method": self.provenance.method_key, "path": str(ckpt), "verified": False}
        )
        ufuser_cls = _import_emma_ufuser(repo_path, allow_download=allow_download)
        model = ufuser_cls().to(self.device)
        state = torch.load(ckpt, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(strip_module_prefix(state), strict=True)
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
        """Map (mod_a, mod_b) -> (i, v) for EMMA's Ufuser(i, v)."""
        if modal_names is not None and tuple(m.upper() for m in modal_names) == ("CT", "MRI"):
            return a_np, b_np
        if dataset == "ct_mri":
            return a_np, b_np
        return b_np, a_np

    def _forward_pair_tensor(
        self,
        a_np: np.ndarray,
        b_np: np.ndarray,
        *,
        dataset: str,
        modal_names: tuple[str, str] | None = None,
    ) -> np.ndarray:
        import torch

        in_i, in_v = self._align_modalities(a_np, b_np, dataset, modal_names)
        t_i, (h_orig, w_orig) = pad_to_multiple_reflect(
            torch.from_numpy(in_i[None, None, :, :]).to(self.device), multiple=32
        )
        t_v, _ = pad_to_multiple_reflect(
            torch.from_numpy(in_v[None, None, :, :]).to(self.device), multiple=32
        )
        with torch.no_grad():
            data_fuse = self.model(t_i, t_v)[:, :, :h_orig, :w_orig]
            d_min = torch.min(data_fuse)
            d_max = torch.max(data_fuse)
            data_fuse = (data_fuse - d_min) / (d_max - d_min).clamp_min(1e-8)
            out_np = data_fuse[0, 0].clamp(0.0, 1.0).detach().cpu().numpy()
        return quantize_uint8_float64(out_np)
