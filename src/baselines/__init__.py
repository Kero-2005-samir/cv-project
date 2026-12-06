"""Classical, denoise-then-fuse, and deep learning baseline runners."""

from __future__ import annotations

from .denoise_then_fuse import (
    DenoiseThenGFFRunner,
    DenoiseThenPatelRunner,
    bilateral_filter_exact,
    build_phase3a_control_runners,
    nlm_filter,
)
from .gff import GFFFixedEpsDetailRunner, GFFOriginalRunner, gff_saliency_weights
from .patel import PatelOriginalRunner, patel_fusion

__all__ = [
    "DenoiseThenGFFRunner",
    "DenoiseThenPatelRunner",
    "GFFFixedEpsDetailRunner",
    "GFFOriginalRunner",
    "PatelOriginalRunner",
    "bilateral_filter_exact",
    "build_phase3a_control_runners",
    "gff_saliency_weights",
    "nlm_filter",
    "patel_fusion",
]
