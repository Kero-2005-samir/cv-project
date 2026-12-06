"""Denoise-then-fuse baseline controls (Bilateral and gated NLM pre-filtering + Patel / GFF)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter

try:
    import bm3d  # optional external package
except ImportError:
    bm3d = None

from src.fusion.base_selection import FIXED_ALPHA
from src.fusion.gf_ridge import FusionPair
from src.fusion.noise_estimation import EPS, NOISE_FLOOR, estimate_noise_mad

from .gff import GFFOriginalRunner


def bilateral_filter_exact(
    img: np.ndarray,
    radius: int = 4,
    sigma_s: float = 2.0,
    sigma_r: float = 0.10,
) -> np.ndarray:
    """Exact 2D joint-spatial/range bilateral filter matching Phase 1/3A controls."""
    h, w = img.shape
    pad = np.pad(img, radius, mode="reflect")
    num = np.zeros_like(img, dtype=np.float64)
    den = np.zeros_like(img, dtype=np.float64)
    inv_2s2 = 0.5 / (sigma_s * sigma_s)
    inv_2r2 = 0.5 / (sigma_r * sigma_r)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            w_s = np.exp(-(dy * dy + dx * dx) * inv_2s2)
            nbr = pad[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            diff = nbr - img
            wt = w_s * np.exp(-(diff * diff) * inv_2r2)
            num += wt * nbr
            den += wt
    return num / np.maximum(den, EPS)


def nlm_filter(
    img: np.ndarray,
    h_param: float = 0.03,
    patch: int = 5,
    search: int = 11,
) -> np.ndarray:
    """2D non-local means filter with configurable smoothing bandwidth h_param."""
    half_s = search // 2
    pad = patch // 2 + half_s
    padded = np.pad(img, pad, mode="reflect")
    h2 = max(h_param * h_param, 1e-8)
    acc = np.zeros_like(img, dtype=np.float64)
    w_sum = np.zeros_like(img, dtype=np.float64)
    rows, cols = img.shape
    for dy in range(-half_s, half_s + 1):
        for dx in range(-half_s, half_s + 1):
            shifted = padded[pad + dy : pad + dy + rows, pad + dx : pad + dx + cols]
            d2 = uniform_filter((img - shifted) ** 2, size=patch, mode="reflect")
            w = np.exp(-d2 / h2)
            acc += w * shifted
            w_sum += w
    return acc / np.maximum(w_sum, EPS)


class _DenoiseBaseRunner:
    """Shared input denoiser supporting optional MAD noise gate."""

    def __init__(
        self,
        method: str,
        param: float = 1.0,
        gated: bool = False,
        noise_floor: float = NOISE_FLOOR,
    ) -> None:
        self.method = method
        self.param = float(param)
        self.gated = bool(gated)
        self.noise_floor = float(noise_floor)

    def _denoise_one(self, img: np.ndarray) -> np.ndarray:
        n_est = estimate_noise_mad(img)
        if self.gated and n_est <= self.noise_floor:
            return img
        if self.method == "gaussian":
            return gaussian_filter(img, sigma=self.param, mode="reflect")
        if self.method == "median":
            return median_filter(img, size=int(self.param), mode="reflect")
        if self.method == "bilateral":
            return bilateral_filter_exact(img, radius=4, sigma_s=2.0, sigma_r=self.param)
        if self.method == "nlm_fixed":
            return nlm_filter(img, h_param=self.param, patch=5, search=11)
        if self.method == "nlm_blind":
            h_eff = max(0.0, n_est - (self.noise_floor if self.gated else 0.0)) * self.param
            return nlm_filter(img, h_param=max(h_eff, 1e-3), patch=5, search=11) if h_eff > 0 else img
        if self.method == "bm3d_blind":
            if bm3d is None:
                raise ImportError("bm3d package is required for method='bm3d_blind'")
            sig = max(1e-4, n_est - (self.noise_floor if self.gated else 0.0)) * self.param
            return bm3d.bm3d(np.clip(img, 0.0, 1.0), sigma_psd=sig)
        raise ValueError(f"Unsupported denoising control method: {self.method!r}")

    def prefilter_pair(self, an: np.ndarray, bn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ad = np.clip(self._denoise_one(an), 0.0, 1.0)
        bd = np.clip(self._denoise_one(bn), 0.0, 1.0)
        return ad, bd


class DenoiseThenPatelRunner(_DenoiseBaseRunner):
    """Denoise both inputs with optional MAD gate, then fuse via Patel (alpha=0.0)."""

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        ad, bd = self.prefilter_pair(an, bn)
        return FusionPair(ad, bd).fuse(FIXED_ALPHA)


class DenoiseThenGFFRunner(_DenoiseBaseRunner):
    """Denoise both inputs with optional MAD gate, then fuse via Li et al. (2013) GFF."""

    def __init__(
        self,
        method: str,
        param: float = 1.0,
        gated: bool = True,
        noise_floor: float = NOISE_FLOOR,
    ) -> None:
        super().__init__(method=method, param=param, gated=gated, noise_floor=noise_floor)
        self._gff = GFFOriginalRunner()

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        ad, bd = self.prefilter_pair(an, bn)
        return self._gff(ad, bd)


def build_phase3a_control_runners() -> dict[str, _DenoiseBaseRunner]:
    """Return the four locked Phase 3A denoise-then-fuse control runners."""
    return {
        "Bilateral_Patel": DenoiseThenPatelRunner("bilateral", 0.06, gated=True, noise_floor=NOISE_FLOOR),
        "Bilateral_GFF": DenoiseThenGFFRunner("bilateral", 0.06, gated=True, noise_floor=NOISE_FLOOR),
        "NLM_Patel": DenoiseThenPatelRunner("nlm_blind", 1.0, gated=True, noise_floor=NOISE_FLOOR),
        "NLM_GFF": DenoiseThenGFFRunner("nlm_blind", 1.0, gated=True, noise_floor=NOISE_FLOOR),
    }
