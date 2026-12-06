"""Linear-time O(N) self-guided box filtering and detail-branch max-abs selection."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from .noise_estimation import EPS


def max_abs_detail(da: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Select maximum-absolute detail coefficient, averaging exact ties."""
    abs_a = np.abs(da)
    abs_b = np.abs(db)
    return np.where(abs_a > abs_b, da, np.where(abs_b > abs_a, db, 0.5 * (da + db)))


def guided_denoise(detail: np.ndarray, eps: float, size: int = 5) -> np.ndarray:
    """Apply O(N) self-guided box filter (Li et al., 2013) to preserve edges while smoothing noise."""
    if eps <= EPS:
        return detail

    mean_i = uniform_filter(detail, size=size, mode="reflect")
    corr_i = uniform_filter(detail * detail, size=size, mode="reflect")
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)

    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    mean_a = uniform_filter(a, size=size, mode="reflect")
    mean_b = uniform_filter(b, size=size, mode="reflect")
    return mean_a * detail + mean_b


def guided_filter_2d(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """General linear-time guided filter O(N) for spatial weight refinement (Li et al., 2013)."""
    size = 2 * r + 1
    mean_i = uniform_filter(guide, size=size, mode="reflect")
    mean_p = uniform_filter(src, size=size, mode="reflect")
    corr_i = uniform_filter(guide * guide, size=size, mode="reflect")
    corr_ip = uniform_filter(guide * src, size=size, mode="reflect")
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return uniform_filter(a, size=size, mode="reflect") * guide + uniform_filter(b, size=size, mode="reflect")
