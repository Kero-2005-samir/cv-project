"""Clinical CT Hounsfield windowing, MRI percentile normalization, and 256x256 slice fitting."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom


def normalize_intensity(arr: np.ndarray, mode: str) -> np.ndarray:
    """Normalize 3D/2D intensity volume to [0, 1] using modality-specific clinical scaling."""
    arr_f = np.asarray(arr, dtype=np.float64)
    if mode == "ct_hu":
        # Clinical head CT window [-100, +300] HU -> [0, 1] preserving brain & cranial bone
        return np.clip((arr_f + 100.0) / 400.0, 0.0, 1.0)
    pos = arr_f[arr_f > 0]
    if pos.size == 0:
        return np.zeros_like(arr_f, dtype=np.float64)
    scale = float(np.percentile(pos, 99.5))
    return np.clip(arr_f / max(scale, 1e-8), 0.0, 1.0)


def fit_slice_256(img2d: np.ndarray, target_hw: int = 256) -> np.ndarray:
    """Deterministically aspect-preserving fit/crop/pad a 2D slice into (256, 256)."""
    h, w = img2d.shape
    arr = np.asarray(img2d, dtype=np.float64)
    if max(h, w) > target_hw:
        scale = float(target_hw) / float(max(h, w))
        arr = zoom(arr, zoom=(scale, scale), order=1)
        h, w = arr.shape
    out = np.zeros((target_hw, target_hw), dtype=np.float32)
    y0 = (target_hw - h) // 2
    x0 = (target_hw - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = arr.astype(np.float32)
    return np.clip(out, 0.0, 1.0)
