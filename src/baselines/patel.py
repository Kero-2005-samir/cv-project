"""Patel et al. (2025) intuitionistic fuzzy sets fusion baseline."""

from __future__ import annotations

import numpy as np

from src.fusion.base_selection import FIXED_ALPHA
from src.fusion.gf_ridge import FusionPair


def patel_fusion(
    mod_a: np.ndarray,
    mod_b: np.ndarray,
    alpha: float = FIXED_ALPHA,
    sigma: float = 1.0,
) -> np.ndarray:
    """Run Patel et al. (2025) fixed-alpha IFS base + local-similarity detail fusion."""
    return FusionPair(mod_a, mod_b, sigma=sigma).fuse(float(alpha))


class PatelOriginalRunner:
    """Patel et al. (2025) unmodified baseline runner with fixed alpha=0.0."""

    def __init__(self, alpha: float = FIXED_ALPHA, sigma: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.sigma = float(sigma)

    def __call__(self, mod_a: np.ndarray, mod_b: np.ndarray) -> np.ndarray:
        return FusionPair(mod_a, mod_b, sigma=self.sigma).fuse(self.alpha)
