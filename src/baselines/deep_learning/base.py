"""Base classes, provenance registry, and checkpoint verification for DL benchmark adapters."""

from __future__ import annotations

import hashlib
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AdapterProvenance:
    """Verified provenance and preprocessing specification for a published DL model."""

    method_key: str
    display_name: str
    year: int
    venue: str
    paper_reference: str
    repo_url: str
    checkpoint_relpath: str
    checkpoint_raw_url: str
    expected_git_blob_sha1: str
    expected_size_bytes: int
    training_datasets: str
    domain_overlap_note: str
    official_preprocessing: str
    input_dtype: str
    modality_order_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


UNAVAILABLE_MODELS: dict[str, dict[str, Any]] = {
    "CGCN_Fusion_2025": {
        "title": "CGCN-Fusion (2025)",
        "publication": "Computers and Electrical Engineering, Vol. 124, 110359 (2025)",
        "doi": "10.1016/j.compeleceng.2025.110359",
        "status": "unavailable_unverified",
        "reason": (
            "Systematic search across GitHub, GitLab, and publication supplementary links "
            "confirmed no official public source repository or pretrained checkpoint weights "
            "have been released by the authors. Per protocol integrity rules, no architecture "
            "or weights were fabricated."
        ),
        "replacement_methods": ["CDDFuse_MIF", "EMMA"],
        "replacement_justification": (
            "Replaced by two peer-reviewed CVPR state-of-the-art multimodal image fusion models "
            "with complete official PyTorch architectures and SHA-verified pretrained checkpoints "
            "distributed directly inside their authors' repositories: CDDFuse (CVPR 2023, dedicated "
            "medical fusion weights CDDFuse_MIF.pth) and EMMA (CVPR 2024, equivariant self-supervised "
            "U-Fuser EMMA.pth)."
        ),
    }
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1_file(path: Path) -> str:
    """Compute Git blob SHA1 (`blob <size>\\0<bytes>`) to verify GitHub asset identity."""
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


def download_official_file(url: str, dest: Path, min_bytes: int = 1024, timeout: int = 60) -> Path:
    """Download an official repository asset atomically if missing or empty."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "GF-Ridge-DLBenchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {url} is unexpectedly small ({dest})")
    tmp.replace(dest)
    return dest


def verify_checkpoint_integrity(path: Path, provenance: AdapterProvenance) -> dict[str, Any]:
    """Verify downloaded checkpoint size and Git blob SHA1 against official repo metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    size = path.stat().st_size
    blob_sha1 = git_blob_sha1_file(path)
    sha256 = sha256_file(path)
    if provenance.expected_size_bytes > 0 and size != provenance.expected_size_bytes:
        raise RuntimeError(
            f"{provenance.method_key} checkpoint size mismatch: got {size}, "
            f"expected {provenance.expected_size_bytes}"
        )
    if provenance.expected_git_blob_sha1 and blob_sha1 != provenance.expected_git_blob_sha1:
        raise RuntimeError(
            f"{provenance.method_key} checkpoint Git blob SHA1 mismatch: got {blob_sha1}, "
            f"expected {provenance.expected_git_blob_sha1}"
        )
    return {
        "method": provenance.method_key,
        "path": str(path),
        "size_bytes": int(size),
        "git_blob_sha1": blob_sha1,
        "sha256": sha256,
        "verified": True,
    }


def strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip DataParallel 'module.' prefix from state dict keys if present."""
    if any(k.startswith("module.") for k in state_dict):
        return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    return state_dict


def pad_to_multiple_reflect(tensor, multiple: int):
    """Pad a 4D (B, C, H, W) torch tensor symmetrically/reflectively to a multiple."""
    import torch.nn.functional as F

    _, _, h, w = tensor.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (h, w)
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return padded, (h, w)


def quantize_uint8_float64(arr: np.ndarray) -> np.ndarray:
    """Match official PyTorch fusion image save/eval convention (uint8 round -> [0, 1] float64)."""
    clipped = np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0)
    return np.uint8(np.round(clipped * 255.0)).astype(np.float64) / 255.0


class DLModelAdapter(ABC):
    """Unified runtime adapter wrapping an official published PyTorch fusion model."""

    provenance: AdapterProvenance

    def __init__(self) -> None:
        self.device_str: str = "cpu"
        self.checkpoint_info: dict[str, Any] = {}
        self.is_loaded: bool = False

    @abstractmethod
    def load(
        self,
        repo_dir: Path | None = None,
        checkpoint_path: Path | None = None,
        device: str = "auto",
        allow_download: bool = False,
        verify_hash: bool = True,
    ) -> dict[str, Any]:
        """Instantiate architecture, load weights, set eval mode, and return verification dict."""

    @abstractmethod
    def _forward_pair_tensor(
        self,
        a_np: np.ndarray,
        b_np: np.ndarray,
        *,
        dataset: str,
        modal_names: tuple[str, str] | None = None,
    ) -> np.ndarray:
        """Run single pair through official preprocessing, network forward, and postprocessing."""

    def fuse_pair(
        self,
        mod_a: np.ndarray,
        mod_b: np.ndarray,
        *,
        dataset: str = "ixi",
        modal_names: tuple[str, str] | None = None,
    ) -> np.ndarray:
        """Fuse two 2D [0, 1] images using the loaded deep learning model."""
        if not self.is_loaded:
            raise RuntimeError(f"{self.provenance.method_key} adapter is not loaded")
        a = np.clip(np.asarray(mod_a, dtype=np.float32), 0.0, 1.0)
        b = np.clip(np.asarray(mod_b, dtype=np.float32), 0.0, 1.0)
        if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
            raise ValueError(f"Expected matching 2D arrays, got {a.shape} and {b.shape}")
        fused = self._forward_pair_tensor(a, b, dataset=dataset, modal_names=modal_names)
        return np.clip(np.asarray(fused, dtype=np.float64), 0.0, 1.0)

    def _resolve_device(self, device: str):
        import torch

        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = device
        self.device_str = resolved
        return torch.device(resolved)
