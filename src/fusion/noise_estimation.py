"""High-pass MAD noise proxy estimation and strided two-scale descriptors."""

from __future__ import annotations

import numpy as np

MAD_NORMAL_SCALE = 0.6744897501960817
EPS = 1e-12
NOISE_FLOOR = 0.015


def mad_noise(highpass_values: np.ndarray) -> float:
    """Compute Gaussian-calibrated MAD noise proxy from high-pass coefficients."""
    median_val = np.median(highpass_values)
    mad = np.median(np.abs(highpass_values - median_val))
    return float(mad / MAD_NORMAL_SCALE)


def estimate_noise_mad(img: np.ndarray) -> float:
    """Estimate image-domain diagonal high-pass MAD noise proxy."""
    arr = np.asarray(img, dtype=np.float64)
    hh = 0.5 * (arr[:-1, :-1] - arr[1:, :-1] - arr[:-1, 1:] + arr[1:, 1:])
    return mad_noise(hh)


def extract_strided_features(
    a: np.ndarray,
    ba: np.ndarray,
    da: np.ndarray,
    b: np.ndarray,
    bb: np.ndarray,
    db: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Extract strided 2x noise, contrast, and detail descriptors reusing decomposed layers."""
    descriptors = []
    for img, smooth, det in ((a, ba, da), (b, bb, db)):
        sub = smooth[::2, ::2]
        mask = (
            (sub[1:-1, 1:-1] > 0.05)
            & (sub[:-2, 1:-1] > 0.05)
            & (sub[2:, 1:-1] > 0.05)
            & (sub[1:-1, :-2] > 0.05)
            & (sub[1:-1, 2:] > 0.05)
        )
        height, width = mask.shape
        img_crop = img[2 : 2 + 2 * height : 2, 2 : 2 + 2 * width : 2]
        det_crop = det[2 : 2 + 2 * height : 2, 2 : 2 + 2 * width : 2]

        if mask.sum() < 50:
            mask = np.ones((height, width), dtype=bool)

        p10, p90 = np.percentile(img_crop[mask], [10, 90])
        hh = 0.5 * (img[:-1:2, :-1:2] - img[1::2, :-1:2] - img[:-1:2, 1::2] + img[1::2, 1::2])
        noise = mad_noise(hh[1 : 1 + height, 1 : 1 + width][mask])
        contrast = float(p90 - p10)
        detail_energy = float(np.mean(np.abs(det_crop[mask])))
        descriptors.append((noise, contrast, detail_energy))

    return descriptors[0], descriptors[1]
