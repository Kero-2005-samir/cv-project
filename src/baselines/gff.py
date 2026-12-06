"""Li et al. (2013) Guided Filtering Fusion (GFF) baseline runners."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, laplace, uniform_filter

from src.fusion.gf_ridge import FusionPair
from src.fusion.guided_filter import guided_denoise, guided_filter_2d, max_abs_detail
from src.fusion.noise_estimation import EPS


def gff_saliency_weights(
    a: np.ndarray,
    b: np.ndarray,
    r_w: int = 45,
    eps_w: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Li et al. (2013) Laplacian + Gaussian saliency + guided weight refinement."""
    h1 = np.abs(laplace(a, mode="reflect"))
    h2 = np.abs(laplace(b, mode="reflect"))
    s1 = gaussian_filter(h1, sigma=5.0, radius=5, mode="reflect")
    s2 = gaussian_filter(h2, sigma=5.0, radius=5, mode="reflect")
    p1 = np.where(s1 > s2, 1.0, np.where(s2 > s1, 0.0, 0.5))
    p2 = 1.0 - p1
    w1 = np.clip(guided_filter_2d(a, p1, r_w, eps_w), 0.0, 1.0)
    w2 = np.clip(guided_filter_2d(b, p2, r_w, eps_w), 0.0, 1.0)
    w_sum = w1 + w2
    with np.errstate(divide="ignore", invalid="ignore"):
        w1_norm = np.where(w_sum > EPS, w1 / w_sum, 0.5)
        w2_norm = np.where(w_sum > EPS, w2 / w_sum, 0.5)
    return w1_norm, w2_norm


class GFFOriginalRunner:
    """Li et al. (2013) Image Fusion With Guided Filtering (r1=45, eps1=0.3; r2=7, eps2=1e-6)."""

    def __init__(
        self,
        avg_size: int = 31,
        r1: int = 45,
        eps1: float = 0.3,
        r2: int = 7,
        eps2: float = 1e-6,
    ) -> None:
        self.avg_size = avg_size
        self.r1 = r1
        self.eps1 = eps1
        self.r2 = r2
        self.eps2 = eps2

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        b1 = uniform_filter(an, size=self.avg_size, mode="reflect")
        b2 = uniform_filter(bn, size=self.avg_size, mode="reflect")
        d1, d2 = an - b1, bn - b2
        wb1, wb2 = gff_saliency_weights(an, bn, r_w=self.r1, eps_w=self.eps1)
        wd1, wd2 = gff_saliency_weights(an, bn, r_w=self.r2, eps_w=self.eps2)
        fused = (wb1 * b1 + wb2 * b2) + (wd1 * d1 + wd2 * d2)
        return np.clip(fused, 0.0, 1.0)


class GFFFixedEpsDetailRunner:
    """GFF saliency base + detail-branch self-guided denoising with fixed eps."""

    def __init__(self, eps_detail: float = 0.001, r1: int = 45, eps1: float = 0.3) -> None:
        self.eps_detail = float(eps_detail)
        self.r1 = r1
        self.eps1 = eps1

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        wb1, wb2 = gff_saliency_weights(an, bn, r_w=self.r1, eps_w=self.eps1)
        base = wb1 * pair.ba + wb2 * pair.bb
        da = guided_denoise(pair.da, self.eps_detail)
        db = guided_denoise(pair.db, self.eps_detail)
        return np.clip(base + max_abs_detail(da, db), 0.0, 1.0)
