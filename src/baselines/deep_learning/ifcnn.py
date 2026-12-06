"""Official IFCNN-MAX (uzeful/IFCNN, Inf. Fusion 2020) adapter."""

from __future__ import annotations

import importlib.util
import math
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

IFCNN_PROVENANCE = AdapterProvenance(
    method_key="IFCNN_MAX",
    display_name="IFCNN-MAX (2020)",
    year=2020,
    venue="Information Fusion",
    paper_reference="Zhang et al., Information Fusion 54 (2020) 99-118",
    repo_url="https://github.com/uzeful/IFCNN",
    checkpoint_relpath="Code/snapshots/IFCNN-MAX.pth",
    checkpoint_raw_url="https://raw.githubusercontent.com/uzeful/IFCNN/master/Code/snapshots/IFCNN-MAX.pth",
    expected_git_blob_sha1="93c6324ba2c63ffc01561d7311aef52578b1e3ef",
    expected_size_bytes=337094,
    training_datasets="Large-scale multi-focus NYU-Depth2 dataset (~1449 RGB-D pairs), evaluated zero-shot on CT-MRI and IV",
    domain_overlap_note="Zero training overlap with IXI or Zenodo Paired Head CT-MRI (trained on NYU-Depth2 RGB-D).",
    official_preprocessing="Official IFCNN_Main.py MD mode: 3-ch grayscale [0, 1] float32 with mean=[0,0,0], std=[1,1,1], element-wise max fusion, RGB2GRAY uint8 output.",
    input_dtype="float32_rgb_replicated_0_1",
    modality_order_note="Symmetric in (modA, modB) via element-wise torch.max over shared ResNet101-conv1 + conv2 features.",
)


def _build_verbatim_ifcnn(fuse_scheme: int = 0):
    """Instantiate exact IFCNN architecture matching uzeful/IFCNN Code/model.py."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as tv_models

    class ConvBlock(nn.Module):
        def __init__(self, inplane: int, outplane: int) -> None:
            super().__init__()
            self.padding = (1, 1, 1, 1)
            self.conv = nn.Conv2d(inplane, outplane, kernel_size=3, padding=0, stride=1, bias=False)
            self.bn = nn.BatchNorm2d(outplane)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            out = F.pad(x, self.padding, "replicate")
            out = self.conv(out)
            out = self.bn(out)
            out = self.relu(out)
            return out

    class IFCNN(nn.Module):
        def __init__(self, resnet, fuse_scheme: int = 0) -> None:
            super().__init__()
            self.fuse_scheme = fuse_scheme
            self.conv2 = ConvBlock(64, 64)
            self.conv3 = ConvBlock(64, 64)
            self.conv4 = nn.Conv2d(64, 3, kernel_size=1, padding=0, stride=1, bias=True)
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    m.weight.data.normal_(0, math.sqrt(2.0 / n))
            for p in resnet.parameters():
                p.requires_grad = False
            self.conv1 = resnet.conv1
            self.conv1.stride = 1
            self.conv1.padding = (0, 0)

        def forward(self, *tensors):
            outs = [F.pad(t, (3, 3, 3, 3), mode="replicate") for t in tensors]
            outs = [self.conv2(self.conv1(t)) for t in outs]
            if self.fuse_scheme == 1:
                out = sum(outs[1:], outs[0])
            elif self.fuse_scheme == 2:
                out = sum(outs[1:], outs[0]) / len(outs)
            else:
                out = outs[0]
                for t in outs[1:]:
                    out = torch.max(out, t)
            out = self.conv3(out)
            out = self.conv4(out)
            return out

    try:
        resnet = tv_models.resnet101(weights=None)
    except TypeError:
        resnet = tv_models.resnet101(pretrained=False)
    return IFCNN(resnet, fuse_scheme=fuse_scheme)


def build_ifcnn_model(repo_dir: Path | None = None, fuse_scheme: int = 0):
    """Build IFCNN model, preferring cloned official Code/model.py when weights=None works."""
    if repo_dir is not None:
        model_py = Path(repo_dir) / "Code" / "model.py"
        if model_py.exists():
            spec = importlib.util.spec_from_file_location("official_ifcnn_model", model_py)
            if spec and spec.loader:
                import torchvision.models as tv_models

                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                try:
                    resnet = tv_models.resnet101(weights=None)
                except TypeError:
                    resnet = tv_models.resnet101(pretrained=False)
                return mod.IFCNN(resnet, fuse_scheme=fuse_scheme)
    return _build_verbatim_ifcnn(fuse_scheme=fuse_scheme)


def _rgb_uint8_to_gray_01(rgb_float01: np.ndarray) -> np.ndarray:
    """Match official IFCNN_Main.py uint8 RGB -> OpenCV RGB2GRAY -> [0, 1] float64."""
    rgb_u8 = np.uint8(np.round(np.clip(rgb_float01, 0.0, 1.0) * 255.0))
    try:
        import cv2

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    except Exception:
        gray = np.round(
            0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]
        ).astype(np.uint8)
    return gray.astype(np.float64) / 255.0


class IFCNNMaxAdapter(DLModelAdapter):
    """Adapter for official pretrained IFCNN-MAX model."""

    provenance = IFCNN_PROVENANCE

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
        ckpt = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else (Path(repo_dir) / self.provenance.checkpoint_relpath if repo_dir is not None else None)
        )
        if ckpt is None:
            raise FileNotFoundError("IFCNN-MAX checkpoint path or repo_dir must be provided")
        if not ckpt.exists() and allow_download:
            download_official_file(self.provenance.checkpoint_raw_url, ckpt, min_bytes=100_000)

        info = (
            verify_checkpoint_integrity(ckpt, self.provenance)
            if verify_hash
            else {"method": self.provenance.method_key, "path": str(ckpt), "verified": False}
        )
        model = build_ifcnn_model(repo_dir=repo_dir, fuse_scheme=0)
        state = torch.load(ckpt, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(strip_module_prefix(state), strict=True)
        model.to(self.device)
        model.eval()
        self.model = model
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

        t_a = torch.from_numpy(np.repeat(a_np[None, None, :, :], 3, axis=1)).to(self.device)
        t_b = torch.from_numpy(np.repeat(b_np[None, None, :, :], 3, axis=1)).to(self.device)
        with torch.no_grad():
            res = self.model(t_a, t_b)[0].clamp(0.0, 1.0).detach().cpu().numpy()
        rgb = np.transpose(res, (1, 2, 0))
        return quantize_uint8_float64(_rgb_uint8_to_gray_01(rgb))
