"""Texture-resistant noise estimators (N0, N1, N2) and CleanGateSoftRunner.

Keeps S2_r2_eps1e-3 soft base weights, two-scale decomposition, and detail
filtering completely isolated under experiments/clean_gate_exp/ without
modifying any existing baseline or soft_base_exp files.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import convolve, sobel

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from soft_base import (
    SoftBaseConfig,
    compute_b2_scores,
    compute_base_weights_from_scores,
)
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.noise_estimation import MAD_NORMAL_SCALE, mad_noise
from src.fusion.ridge_regression import FROZEN_PHASE1_9_CONFIG

IMMERKAER_MASK = np.array(
    [
        [1.0, -2.0, 1.0],
        [-2.0, 4.0, -2.0],
        [1.0, -2.0, 1.0],
    ],
    dtype=np.float64,
)

FROZEN_SOFT_BASE_CFG = SoftBaseConfig(
    name="S2_r2_eps1e-3",
    rule="s2",
    p=1.0,
    use_u5=False,
    r_b=2,
    eps_b=1e-3,
)


@dataclass(frozen=True)
class CleanGateConfig:
    """Configuration for noise estimator and gating threshold."""

    name: str
    estimator: str  # "N0", "N1", or "N2"
    q: float  # percentile (15, 25, 35) for N1/N2; 100.0 for N0
    tau: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "estimator": self.estimator,
            "q": float(self.q),
            "tau": float(self.tau),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CleanGateConfig":
        return cls(
            name=str(d["name"]),
            estimator=str(d["estimator"]),
            q=float(d["q"]),
            tau=float(d["tau"]),
        )


def gate_candidate_grid() -> list[CleanGateConfig]:
    """Return the dev candidate grid for N0, N1, and N2."""
    cfgs: list[CleanGateConfig] = []
    for tau in (0.015, 0.025, 0.035):
        cfgs.append(CleanGateConfig(name=f"N0_tau{tau:.3f}", estimator="N0", q=100.0, tau=tau))
    for est in ("N1", "N2"):
        for q in (15, 25, 35):
            for tau in (0.010, 0.015, 0.020, 0.025):
                cfgs.append(CleanGateConfig(name=f"{est}_q{q}_tau{tau:.3f}", estimator=est, q=float(q), tau=tau))
    return cfgs


def _foreground_block_mask(smooth: np.ndarray) -> np.ndarray:
    """Exact strided 2x2 foreground block mask matching src/fusion/noise_estimation.py."""
    sub = smooth[::2, ::2]
    mask = (
        (sub[1:-1, 1:-1] > 0.05)
        & (sub[:-2, 1:-1] > 0.05)
        & (sub[2:, 1:-1] > 0.05)
        & (sub[1:-1, :-2] > 0.05)
        & (sub[1:-1, 2:] > 0.05)
    )
    if mask.sum() < 50:
        return np.ones(mask.shape, dtype=bool)
    return mask


def _foreground_pixel_mask(smooth: np.ndarray) -> np.ndarray:
    """Interior foreground pixel mask excluding 1px border & background."""
    mask = (
        (smooth[1:-1, 1:-1] > 0.05)
        & (smooth[:-2, 1:-1] > 0.05)
        & (smooth[2:, 1:-1] > 0.05)
        & (smooth[1:-1, :-2] > 0.05)
        & (smooth[1:-1, 2:] > 0.05)
    )
    if mask.sum() < 200:
        return np.ones(mask.shape, dtype=bool)
    return mask


def _base_grad_mag(smooth: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of base layer B."""
    gx = sobel(smooth, axis=1, mode="reflect")
    gy = sobel(smooth, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def estimate_noise_single(
    img: np.ndarray,
    smooth: np.ndarray,
    estimator: str,
    q: float = 25.0,
) -> float:
    """Estimate noise sigma for one 2D image using N0, N1, or N2."""
    if estimator == "N0":
        mask = _foreground_block_mask(smooth)
        h, w = mask.shape
        hh = 0.5 * (img[:-1:2, :-1:2] - img[1::2, :-1:2] - img[:-1:2, 1::2] + img[1::2, 1::2])
        return mad_noise(hh[1 : 1 + h, 1 : 1 + w][mask])

    if estimator == "N1":
        mask = _foreground_block_mask(smooth)
        h, w = mask.shape
        grad_b = _base_grad_mag(smooth)[2 : 2 + 2 * h : 2, 2 : 2 + 2 * w : 2]
        thresh = float(np.percentile(grad_b[mask], q))
        low_mask = mask & (grad_b <= thresh)
        if low_mask.sum() < 16:
            low_mask = mask
        hh = 0.5 * (img[:-1:2, :-1:2] - img[1::2, :-1:2] - img[:-1:2, 1::2] + img[1::2, 1::2])
        return mad_noise(hh[1 : 1 + h, 1 : 1 + w][low_mask])

    if estimator == "N2":
        mask = _foreground_pixel_mask(smooth)
        grad_b = _base_grad_mag(smooth)[1:-1, 1:-1]
        thresh = float(np.percentile(grad_b[mask], q))
        low_mask = mask & (grad_b <= thresh)
        if low_mask.sum() < 64:
            low_mask = mask
        resp = convolve(img, IMMERKAER_MASK, mode="reflect")[1:-1, 1:-1]
        vals = resp[low_mask]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        return float(mad / (6.0 * MAD_NORMAL_SCALE))

    raise ValueError(f"Unknown noise estimator: {estimator!r}")


def extract_features_with_estimator(
    pair: FusionPair,
    estimator: str,
    q: float = 25.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Keep contrast c and detail energy d identical to fast_features(), replacing only noise proxy n."""
    f1_orig, f2_orig = pair.fast_features()
    if estimator == "N0":
        return f1_orig, f2_orig
    n1 = estimate_noise_single(pair.a, pair.ba, estimator, q=q)
    n2 = estimate_noise_single(pair.b, pair.bb, estimator, q=q)
    return (n1, f1_orig[1], f1_orig[2]), (n2, f2_orig[1], f2_orig[2])


class CleanGateSoftRunner:
    """Picklable runner combining S2_r2_eps1e-3 soft base with N0/N1/N2 noise gate."""

    def __init__(
        self,
        name: str,
        detail_mode: str,
        gate_cfg: CleanGateConfig,
        gamma: float,
        kappa: float,
        base_win: int = 5,
        gf_win: int = 5,
        ridge_model: dict[str, Any] | None = None,
        base_cfg: SoftBaseConfig = FROZEN_SOFT_BASE_CFG,
    ) -> None:
        self.name = name
        self.detail_mode = detail_mode
        self.gate_cfg = gate_cfg
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.base_win = int(base_win)
        self.gf_win = int(gf_win)
        self.ridge_model = ridge_model
        self.base_cfg = base_cfg

    @classmethod
    def from_domain_params(
        cls,
        domain: str,
        detail_variant: str,
        gate_cfg: CleanGateConfig,
        ridge_model: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> "CleanGateSoftRunner":
        resolved = FROZEN_PHASE1_9_CONFIG["transfer_mapping"].get(domain, domain)
        cfg = FROZEN_PHASE1_9_CONFIG["per_dataset"][resolved]
        p = cfg["params"]
        if detail_variant == "A4":
            dm = "guided_gated"
            rm = None
        elif detail_variant == "A5":
            dm = "guided_ridge"
            if ridge_model is None:
                raise ValueError("ridge_model is required for A5 CleanGateSoftRunner")
            rm = ridge_model
        else:
            raise ValueError(f"Unknown detail_variant: {detail_variant!r}")
        return cls(
            name=name or f"{detail_variant}_Soft_{gate_cfg.name}",
            detail_mode=dm,
            gate_cfg=gate_cfg,
            gamma=p["gamma"],
            kappa=p["kappa"],
            base_win=p["base_win"],
            gf_win=p["gf_win"],
            ridge_model=rm,
        )

    def fuse_with_diagnostics(self, an: np.ndarray, bn: np.ndarray) -> dict[str, Any]:
        pair = FusionPair(an, bn)
        feats = extract_features_with_estimator(pair, self.gate_cfg.estimator, q=self.gate_cfg.q)
        s1, s2 = compute_b2_scores(
            pair.ba,
            pair.bb,
            feats,
            gamma=self.gamma,
            tau_n=self.gate_cfg.tau,
            base_win=self.base_win,
        )
        base, w1 = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, self.base_cfg)
        detail, k1, k2 = compute_ablation_detail(
            pair,
            self.detail_mode,
            kappa=self.kappa,
            tau_n=self.gate_cfg.tau,
            gf_win=self.gf_win,
            ridge_model=self.ridge_model,
            features=feats,
        )
        fused = np.clip(base + detail, 0.0, 1.0)
        return {
            "fused": fused,
            "w1": w1,
            "base": base,
            "ba": pair.ba,
            "bb": pair.bb,
            "s1": s1,
            "s2": s2,
            "n1": float(feats[0][0]),
            "n2": float(feats[1][0]),
            "k1": float(k1),
            "k2": float(k2),
        }

    def fuse_with_weights(self, an: np.ndarray, bn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        res = self.fuse_with_diagnostics(an, bn)
        return res["fused"], res["w1"]

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        return self.fuse_with_diagnostics(an, bn)["fused"]
