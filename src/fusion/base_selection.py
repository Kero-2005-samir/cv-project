"""Intuitionistic Fuzzy Set (IFS) and noise-corrected local-variance (B2) base selection."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from .noise_estimation import NOISE_FLOOR

ALPHAS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
FIXED_ALPHA = 0.0


def intuitionistic(base: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute IFS membership, non-membership, and hesitancy (Patel et al., 2025 Eqs. 6-9)."""
    if not 0.0 <= alpha <= 2.5:
        raise ValueError("Pilot alpha range is [0, 2.5]")

    lo = base.min()
    hi = base.max()
    mu = (hi - base) / (hi - lo) if hi > lo else np.full_like(base, 0.5)

    membership = (1.0 + alpha) * mu / (1.0 + alpha * mu)
    nonmembership = (1.0 - mu) / (1.0 + (3.0 * alpha + alpha * alpha + 1.0) * mu)
    hesitancy = 1.0 - membership - nonmembership
    return membership, nonmembership, hesitancy


def similarity_map(base: np.ndarray, alpha: float) -> np.ndarray:
    """Compute pixelwise IFS similarity to the crisp target C=(1, 0, 0) (Eqs. 10-11)."""
    membership, nonmembership, hesitancy = intuitionistic(base, alpha)
    result = np.zeros_like(base)

    for delta in (1.0 - membership, nonmembership, hesitancy):
        dmin = delta.min()
        dmax = delta.max()
        result += (2.0 - delta - dmax) / (2.0 + dmin - dmax) * (1.0 - delta)

    return result / 3.0


def ifs_base_layer(ba: np.ndarray, bb: np.ndarray, alpha: float = FIXED_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Compute IFS 2x2 non-overlapping block base selection."""
    sa = similarity_map(ba, float(alpha))
    sb = similarity_map(bb, float(alpha))
    height, width = ba.shape

    diff = (
        sa.reshape(height // 2, 2, width // 2, 2).sum(axis=(1, 3))
        - sb.reshape(height // 2, 2, width // 2, 2).sum(axis=(1, 3))
    )
    selection = np.sign(diff).repeat(2, axis=0).repeat(2, axis=1)
    base = np.where(selection > 0, ba, np.where(selection < 0, bb, 0.5 * (ba + bb)))
    return base, selection


def local_variance_wxw(base: np.ndarray, size: int = 5) -> np.ndarray:
    """Compute non-negative WxW local variance map of a base layer."""
    mean_b = uniform_filter(base, size=size, mode="reflect")
    mean_b2 = uniform_filter(base * base, size=size, mode="reflect")
    return np.maximum(mean_b2 - mean_b * mean_b, 0.0)


def select_ablation_base(
    ba: np.ndarray,
    bb: np.ndarray,
    base_mode: str,
    gamma: float = 0.25,
    tau_n: float = NOISE_FLOOR,
    base_win: int = 5,
    features: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused base layer and weight map w_A in [0, 1] for {'ifs', 'lv', 'b2'}."""
    if base_mode == "ifs":
        base, sel = ifs_base_layer(ba, bb, FIXED_ALPHA)
        w_a = np.where(sel > 0, 1.0, np.where(sel < 0, 0.0, 0.5))
        return base, w_a

    va = local_variance_wxw(ba, size=base_win)
    vb = local_variance_wxw(bb, size=base_win)

    if base_mode == "lv":
        sa, sb = va, vb
    elif base_mode == "b2":
        if features is None:
            raise ValueError("features are required for 'b2' base_mode")
        f1, f2 = features
        ea = max(0.0, f1[0] - tau_n)
        eb = max(0.0, f2[0] - tau_n)
        sa = np.maximum(0.0, va - gamma * (ea * ea))
        sb = np.maximum(0.0, vb - gamma * (eb * eb))
    else:
        raise ValueError(f"Unknown base_mode: {base_mode}")

    w_a = np.where(sa > sb, 1.0, np.where(sb > sa, 0.0, 0.5))
    base = np.where(sa > sb, ba, np.where(sb > sa, bb, 0.5 * (ba + bb)))
    return base, w_a
