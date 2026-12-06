"""Reference-cached & fused-shared exact fast metric evaluator matching src/evaluation/metrics.py to <1e-13."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import (
    EPS,
    _MS_SSIM_WEIGHTS,
    _VIF_SIGMA_NSQ_255,
    EdgeMetric,
    _gauss_win,
    nmi,
)


def _prepare_ssim_scales(arr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    x = np.asarray(arr, dtype=np.float64)
    scales: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    for scale_idx in range(len(_MS_SSIM_WEIGHTS)):
        ux = _gauss_win(x)
        vx = np.maximum(_gauss_win(x * x) - ux * ux, 0.0)
        pad = 5 if min(x.shape) > 12 else 0
        scales.append((x, ux, vx, pad))
        if scale_idx < len(_MS_SSIM_WEIGHTS) - 1:
            h, w = x.shape
            h2, w2 = (h // 2) * 2, (w // 2) * 2
            if h2 < 16 or w2 < 16:
                break
            x = 0.25 * (x[:h2:2, :w2:2] + x[1:h2:2, :w2:2] + x[:h2:2, 1:w2:2] + x[1:h2:2, 1:w2:2])
    return scales


def _prepare_vif_scales(
    arr: np.ndarray, compute_den: bool = True
) -> tuple[list[tuple[np.ndarray, float, np.ndarray, np.ndarray]], float]:
    x = np.asarray(arr, dtype=np.float64) * 255.0
    scales: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]] = []
    den = 0.0
    for scale in range(1, 5):
        n_win = 2 ** (4 - scale + 1) + 1
        sigma = n_win / 5.0
        if scale > 1:
            x = gaussian_filter(x, sigma=sigma, truncate=2.5, mode="reflect")[::2, ::2]
        mu = gaussian_filter(x, sigma=sigma, truncate=2.5, mode="reflect")
        sig_sq = np.maximum(gaussian_filter(x * x, sigma=sigma, truncate=2.5, mode="reflect") - mu * mu, 0.0)
        sig_sq[sig_sq < 1e-10] = 0.0
        if compute_den:
            den += float(np.sum(np.log10(1.0 + sig_sq / _VIF_SIGMA_NSQ_255)))
        scales.append((x, sigma, mu, sig_sq))
    return scales, den


class FastPairMetricCache:
    """Reference-cached and fused-shared evaluator for QAB/F, SSIM, MS-SSIM, VIF, and NMI."""

    def __init__(self, ref_a: np.ndarray, ref_b: np.ndarray) -> None:
        self.ref_a = np.asarray(ref_a, dtype=np.float64)
        self.ref_b = np.asarray(ref_b, dtype=np.float64)
        self.edge = EdgeMetric(self.ref_a, self.ref_b)
        self.c1 = (0.01 * 1.0) ** 2
        self.c2 = (0.03 * 1.0) ** 2
        self.ssim_a = _prepare_ssim_scales(self.ref_a)
        self.ssim_b = _prepare_ssim_scales(self.ref_b)
        self.vif_a, self.vif_den_a = _prepare_vif_scales(self.ref_a)
        self.vif_b, self.vif_den_b = _prepare_vif_scales(self.ref_b)

    def _ssim_pair_from_scales(
        self,
        ref_scales: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
        fused_scales: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
        include_ms_ssim: bool,
    ) -> tuple[float, float]:
        if not include_ms_ssim:
            x, ux, vx, pad = ref_scales[0]
            y, uy, vy, _ = fused_scales[0]
            vxy = _gauss_win(x * y) - ux * uy
            ssim_map = ((2.0 * ux * uy + self.c1) * (2.0 * vxy + self.c2)) / (
                (ux * ux + uy * uy + self.c1) * (vx + vy + self.c2)
            )
            if pad > 0:
                ssim_map = ssim_map[pad:-pad, pad:-pad]
            return float(np.mean(ssim_map)), np.nan

        mcs_vals = []
        ssim_first = 0.0
        ssim_last = 0.0
        n_weights = len(_MS_SSIM_WEIGHTS)
        for scale_idx in range(n_weights):
            x, ux, vx, pad = ref_scales[scale_idx]
            y, uy, vy, _ = fused_scales[scale_idx]
            vxy = _gauss_win(x * y) - ux * uy
            num_l = 2.0 * ux * uy + self.c1
            den_l = ux * ux + uy * uy + self.c1
            num_cs = 2.0 * vxy + self.c2
            den_cs = vx + vy + self.c2
            ssim_map = (num_l * num_cs) / (den_l * den_cs)
            cs_map = num_cs / den_cs
            if pad > 0:
                ssim_map = ssim_map[pad:-pad, pad:-pad]
                cs_map = cs_map[pad:-pad, pad:-pad]
            ssim_val = float(np.mean(ssim_map))
            cs_val = float(np.mean(cs_map))
            if scale_idx == 0:
                ssim_first = ssim_val
            if scale_idx == n_weights - 1:
                ssim_last = max(ssim_val, 0.0)
            else:
                mcs_vals.append(max(cs_val, 0.0))
                if scale_idx + 1 >= len(fused_scales):
                    ssim_last = max(ssim_val, 0.0)
                    while len(mcs_vals) < n_weights - 1:
                        mcs_vals.append(max(cs_val, 0.0))
                    break
        prod = 1.0
        for cs_val, w in zip(mcs_vals, _MS_SSIM_WEIGHTS[:-1]):
            prod *= cs_val ** w
        prod *= ssim_last ** _MS_SSIM_WEIGHTS[-1]
        return ssim_first, float(prod)

    def _vif_pair_from_scales(
        self,
        ref_scales: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]],
        ref_den: float,
        fused_scales: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]],
    ) -> float:
        num = 0.0
        for (x, sigma, mu1, sig1_sq), (y, _, mu2, sig2_sq) in zip(ref_scales, fused_scales):
            sig12 = gaussian_filter(x * y, sigma=sigma, truncate=2.5, mode="reflect") - mu1 * mu2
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
            num += float(np.sum(np.log10(1.0 + g * g * sig1_sq / (sv_sq + _VIF_SIGMA_NSQ_255))))
        return float(num / ref_den) if ref_den > EPS else 1.0

    def eval_subset(self, fused: np.ndarray, include_ms_ssim: bool = True, include_nmi: bool = True) -> dict[str, float]:
        y = np.asarray(fused, dtype=np.float64)
        q = float(self.edge(y))

        if include_ms_ssim:
            f_ssim = _prepare_ssim_scales(y)
        else:
            uy = _gauss_win(y)
            vy = np.maximum(_gauss_win(y * y) - uy * uy, 0.0)
            pad = 5 if min(y.shape) > 12 else 0
            f_ssim = [(y, uy, vy, pad)]

        sa, msa = self._ssim_pair_from_scales(self.ssim_a, f_ssim, include_ms_ssim)
        sb, msb = self._ssim_pair_from_scales(self.ssim_b, f_ssim, include_ms_ssim)

        f_vif, _ = _prepare_vif_scales(y, compute_den=False)
        va = self._vif_pair_from_scales(self.vif_a, self.vif_den_a, f_vif)
        vb = self._vif_pair_from_scales(self.vif_b, self.vif_den_b, f_vif)

        out = {
            "qabf": q,
            "ssim": float(0.5 * (sa + sb)),
            "vif": float(0.5 * (va + vb)),
        }
        if include_ms_ssim:
            out["ms_ssim"] = float(0.5 * (msa + msb))
        if include_nmi:
            out["nmi"] = float(0.5 * (nmi(self.ref_a, y) + nmi(self.ref_b, y)))
        return out
