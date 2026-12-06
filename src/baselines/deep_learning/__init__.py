"""Official deep learning fusion model adapters and provenance registry."""

from __future__ import annotations

from .base import (
    UNAVAILABLE_MODELS,
    AdapterProvenance,
    DLModelAdapter,
    download_official_file,
    git_blob_sha1_file,
    quantize_uint8_float64,
    sha256_file,
    verify_checkpoint_integrity,
)
from .cddfuse import CDDFUSE_PROVENANCE, CDDFuseMIFAdapter
from .emma import EMMA_PROVENANCE, EMMAAdapter
from .ifcnn import IFCNN_PROVENANCE, IFCNNMaxAdapter
from .swinfusion import SWINFUSION_PROVENANCE, SwinFusionMedAdapter

ADAPTER_CLASSES: dict[str, type[DLModelAdapter]] = {
    "IFCNN_MAX": IFCNNMaxAdapter,
    "SwinFusion_Med": SwinFusionMedAdapter,
    "CDDFuse_MIF": CDDFuseMIFAdapter,
    "EMMA": EMMAAdapter,
}

DEFAULT_REPO_SUBDIRS: dict[str, str] = {
    "IFCNN_MAX": "IFCNN",
    "SwinFusion_Med": "SwinFusion",
    "CDDFuse_MIF": "MMIF-CDDFuse",
    "EMMA": "MMIF-EMMA",
}

DEFAULT_DL_METHODS: list[str] = ["IFCNN_MAX", "SwinFusion_Med", "CDDFuse_MIF", "EMMA"]


def get_adapter(method_key: str) -> DLModelAdapter:
    """Instantiate an unloaded official DL model adapter by registry key."""
    if method_key not in ADAPTER_CLASSES:
        raise KeyError(f"Unknown DL adapter {method_key!r}; valid: {list(ADAPTER_CLASSES)}")
    return ADAPTER_CLASSES[method_key]()


def list_provenances() -> list[dict]:
    """Return serializable provenance metadata dicts for all registered adapters."""
    return [cls.provenance.to_dict() for cls in ADAPTER_CLASSES.values()]


__all__ = [
    "ADAPTER_CLASSES",
    "CDDFUSE_PROVENANCE",
    "CDDFuseMIFAdapter",
    "DEFAULT_DL_METHODS",
    "DEFAULT_REPO_SUBDIRS",
    "DLModelAdapter",
    "EMMAAdapter",
    "EMMA_PROVENANCE",
    "IFCNNMaxAdapter",
    "IFCNN_PROVENANCE",
    "SWINFUSION_PROVENANCE",
    "SwinFusionMedAdapter",
    "UNAVAILABLE_MODELS",
    "AdapterProvenance",
    "download_official_file",
    "get_adapter",
    "git_blob_sha1_file",
    "list_provenances",
    "quantize_uint8_float64",
    "sha256_file",
    "verify_checkpoint_integrity",
]
