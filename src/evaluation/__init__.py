"""Evaluation metrics, paired statistics, and timing benchmark helpers."""

from __future__ import annotations

from .metrics import (
    METRIC_KEYS,
    EdgeMetric,
    compute_all_metrics,
    edges,
    fmi_gradient,
    ms_ssim_pair,
    nmi,
    shannon_entropy,
    spatial_frequency,
    ssim_pair,
    vif_pair,
)
from .runtime_benchmark import bench_callable, collect_hardware_profile
from .statistical_tests import (
    BOOTSTRAP_SEED,
    apply_holm_correction,
    bootstrap_ci,
    is_asymmetric_condition,
    paired_stats,
)

__all__ = [
    "BOOTSTRAP_SEED",
    "EdgeMetric",
    "METRIC_KEYS",
    "apply_holm_correction",
    "bench_callable",
    "bootstrap_ci",
    "collect_hardware_profile",
    "compute_all_metrics",
    "edges",
    "fmi_gradient",
    "is_asymmetric_condition",
    "ms_ssim_pair",
    "nmi",
    "paired_stats",
    "shannon_entropy",
    "spatial_frequency",
    "ssim_pair",
    "vif_pair",
]
