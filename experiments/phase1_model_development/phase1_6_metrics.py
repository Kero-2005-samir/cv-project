"""Non-gradient and perceptual fusion evaluation metrics for Phase 1.6.

All metrics operate on [0, 1] float64 2D arrays using pure NumPy/SciPy so
evaluations require no optional third-party vision packages and remain exact
and reproducible across environments.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from fusion import EPS, EdgeMetric, nmi

_MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
_VIF_SIGMA_NSQ_255 = 2.0  # Standard Sheikh & Bovik (2006) HVS noise variance on [0, 255]


def _gauss_win(arr: np.ndarray, sigma: float = 1.5, truncate: float = 3.5) -> np.ndarray:
    return gaussian_filter(arr, sigma=sigma, truncate=truncate, mode="reflect")


def ssim_pair(
    ref: np.ndarray,
    fused: np.ndarray,
    data_range: float = 1.0,
    return_cs: bool = False,
) -> float | tuple[float, float]:
    """Wang et al. (2004) SSIM with Gaussian window (sigma=1.5, valid crop=5px)."""
    x = np.asarray(ref, dtype=np.float64)
    y = np.asarray(fused, dtype=np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ux = _gauss_win(x)
    uy = _gauss_win(y)
    vx = np.maximum(_gauss_win(x * x) - ux * ux, 0.0)
    vy = np.maximum(_gauss_win(y * y) - uy * uy, 0.0)
    vxy = _gauss_win(x * y) - ux * uy

    num_l = 2.0 * ux * uy + c1
    den_l = ux * ux + uy * uy + c1
    num_cs = 2.0 * vxy + c2
    den_cs = vx + vy + c2

    ssim_map = (num_l * num_cs) / (den_l * den_cs)
    cs_map = num_cs / den_cs

    pad = 5 if min(x.shape) > 12 else 0
    if pad > 0:
        ssim_map = ssim_map[pad:-pad, pad:-pad]
        cs_map = cs_map[pad:-pad, pad:-pad]

    val = float(np.mean(ssim_map))
    if return_cs:
        return val, float(np.mean(cs_map))
    return val


def ms_ssim_pair(ref: np.ndarray, fused: np.ndarray, data_range: float = 1.0) -> float:
    """Wang et al. (2003) 5-scale MS-SSIM for 2D images."""
    x = np.asarray(ref, dtype=np.float64)
    y = np.asarray(fused, dtype=np.float64)
    weights = _MS_SSIM_WEIGHTS
    mcs_vals = []
    ssim_last = 0.0

    for scale_idx in range(len(weights)):
        ssim_val, cs_val = ssim_pair(x, y, data_range=data_range, return_cs=True)
        if scale_idx == len(weights) - 1:
            ssim_last = max(ssim_val, 0.0)
        else:
            mcs_vals.append(max(cs_val, 0.0))
            h, w = x.shape
            h2, w2 = (h // 2) * 2, (w // 2) * 2
            if h2 < 16 or w2 < 16:
                # Fallback if image becomes tiny: hold last valid scale
                ssim_last = max(ssim_val, 0.0)
                while len(mcs_vals) < len(weights) - 1:
                    mcs_vals.append(max(cs_val, 0.0))
                break
            x = 0.25 * (x[:h2:2, :w2:2] + x[1:h2:2, :w2:2] + x[:h2:2, 1:w2:2] + x[1:h2:2, 1:w2:2])
            y = 0.25 * (y[:h2:2, :w2:2] + y[1:h2:2, :w2:2] + y[:h2:2, 1:w2:2] + y[1:h2:2, 1:w2:2])

    prod = 1.0
    for cs_val, w in zip(mcs_vals, weights[:-1]):
        prod *= cs_val ** w
    prod *= ssim_last ** weights[-1]
    return float(prod)


def vif_pair(ref: np.ndarray, fused: np.ndarray) -> float:
    """Sheikh & Bovik (2006) 4-scale pixel-domain Visual Information Fidelity (VIFP)."""
    x = np.asarray(ref, dtype=np.float64) * 255.0
    y = np.asarray(fused, dtype=np.float64) * 255.0
    sigma_nsq = _VIF_SIGMA_NSQ_255
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        n_win = 2 ** (4 - scale + 1) + 1
        sigma = n_win / 5.0
        if scale > 1:
            x = gaussian_filter(x, sigma=sigma, truncate=2.5, mode="reflect")[::2, ::2]
            y = gaussian_filter(y, sigma=sigma, truncate=2.5, mode="reflect")[::2, ::2]

        mu1 = gaussian_filter(x, sigma=sigma, truncate=2.5, mode="reflect")
        mu2 = gaussian_filter(y, sigma=sigma, truncate=2.5, mode="reflect")
        sig1_sq = np.maximum(gaussian_filter(x * x, sigma=sigma, truncate=2.5, mode="reflect") - mu1 * mu1, 0.0)
        sig2_sq = np.maximum(gaussian_filter(y * y, sigma=sigma, truncate=2.5, mode="reflect") - mu2 * mu2, 0.0)
        sig12 = gaussian_filter(x * y, sigma=sigma, truncate=2.5, mode="reflect") - mu1 * mu2

        sig1_sq[sig1_sq < 1e-10] = 0.0
        sig2_sq[sig2_sq < 1e-10] = 0.0

        g = np.where(sig1_sq > 1e-10, sig12 / np.maximum(sig1_sq, 1e-10), 0.0)
        sv_sq = sig2_sq - g * sig12

        mask1 = sig1_sq < 1e-10
        mask2 = sig2_sq < 1e-10
        g[mask1] = 0.0
        sv_sq[mask1] = sig2_sq[mask1]
        g[mask2] = 0.0
        sv_sq[mask2] = 0.0

        neg_g = g < 0.0
        sv_sq[neg_g] = sig2_sq[neg_g]
        g[neg_g] = 0.0
        sv_sq = np.maximum(sv_sq, 1e-10)

        num += float(np.sum(np.log10(1.0 + g * g * sig1_sq / (sv_sq + sigma_nsq))))
        den += float(np.sum(np.log10(1.0 + sig1_sq / sigma_nsq)))

    return float(num / den) if den > EPS else 1.0


def _grad_mag(img: np.ndarray) -> np.ndarray:
    gx = sobel(img, axis=1, mode="reflect")
    gy = sobel(img, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def fmi_gradient(ref_a: np.ndarray, ref_b: np.ndarray, fused: np.ndarray, bins: int = 64) -> float:
    """Gradient-feature Mutual Information: mean NMI between Sobel gradient maps."""
    ga = _grad_mag(np.asarray(ref_a, dtype=np.float64))
    gb = _grad_mag(np.asarray(ref_b, dtype=np.float64))
    gf = _grad_mag(np.asarray(fused, dtype=np.float64))
    # Normalize each gradient map to [0, 1] by its max (or 1 if constant)
    ga_n = ga / max(float(ga.max()), EPS)
    gb_n = gb / max(float(gb.max()), EPS)
    gf_n = gf / max(float(gf.max()), EPS)
    return float(0.5 * (nmi(ga_n, gf_n, bins=bins) + nmi(gb_n, gf_n, bins=bins)))


def spatial_frequency(img: np.ndarray) -> float:
    """Eskicioglu & Fisher (1995) Spatial Frequency on [0, 1] scale."""
    arr = np.asarray(img, dtype=np.float64)
    rf2 = float(np.mean(np.diff(arr, axis=1) ** 2))
    cf2 = float(np.mean(np.diff(arr, axis=0) ** 2))
    return float(np.sqrt(rf2 + cf2))


def shannon_entropy(img: np.ndarray) -> float:
    """8-bit quantized Shannon entropy (bits/pixel, range [0, 8])."""
    q = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    counts = np.bincount(q.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / q.size
    return float(-np.sum(probs * np.log2(probs)))


def compute_all_metrics(
    src_a: np.ndarray,
    src_b: np.ndarray,
    fused: np.ndarray,
    edge_metric: EdgeMetric | None = None,
) -> dict[str, float]:
    """Compute full 8-metric fusion battery against given (clean or noisy) source pair."""
    em = edge_metric if edge_metric is not None else EdgeMetric(src_a, src_b)
    return {
        "qabf": float(em(fused)),
        "nmi": float(0.5 * (nmi(src_a, fused) + nmi(src_b, fused))),
        "ssim": float(0.5 * (ssim_pair(src_a, fused) + ssim_pair(src_b, fused))),
        "ms_ssim": float(0.5 * (ms_ssim_pair(src_a, fused) + ms_ssim_pair(src_b, fused))),
        "vif": float(0.5 * (vif_pair(src_a, fused) + vif_pair(src_b, fused))),
        "fmi_grad": fmi_gradient(src_a, src_b, fused),
        "sf": spatial_frequency(fused),
        "entropy": shannon_entropy(fused),
    }
