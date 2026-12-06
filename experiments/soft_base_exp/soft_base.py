"""Soft base-layer weighting rules (Option S1 and Option S2) for GF-Ridge.

Keeps the two-scale Gaussian decomposition, noise-corrected local-variance
score s = max(0, v - gamma * e^2), and the entire detail-layer pipeline
(A4 gated / A5 frozen Ridge) strictly unchanged.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fusion.base_selection import local_variance_wxw
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.guided_filter import guided_filter_2d
from src.fusion.noise_estimation import NOISE_FLOOR
from src.fusion.ridge_regression import FROZEN_PHASE1_9_CONFIG


@dataclass(frozen=True)
class SoftBaseConfig:
    """Configuration for a base-layer weighting rule."""

    name: str
    rule: str  # "hard", "s1", or "s2"
    p: float = 1.0
    use_u5: bool = False
    r_b: int = 4
    eps_b: float = 1e-2

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rule": self.rule,
            "p": self.p,
            "use_u5": self.use_u5,
            "r_b": self.r_b,
            "eps_b": self.eps_b,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SoftBaseConfig":
        return cls(
            name=str(d["name"]),
            rule=str(d["rule"]),
            p=float(d.get("p", 1.0)),
            use_u5=bool(d.get("use_u5", False)),
            r_b=int(d.get("r_b", 4)),
            eps_b=float(d.get("eps_b", 1e-2)),
        )


def candidate_grid() -> list[SoftBaseConfig]:
    """Return the hard baseline + all S1 and S2 candidate configurations."""
    candidates: list[SoftBaseConfig] = [
        SoftBaseConfig(name="Hard_WTA", rule="hard"),
    ]
    for p in (1.0, 2.0):
        for use_u5 in (False, True):
            tag = "U5" if use_u5 else "raw"
            candidates.append(
                SoftBaseConfig(
                    name=f"S1_p{p:.0f}_{tag}",
                    rule="s1",
                    p=p,
                    use_u5=use_u5,
                )
            )
    for r_b in (2, 4, 8):
        for eps_b in (1e-3, 1e-2, 1e-1):
            candidates.append(
                SoftBaseConfig(
                    name=f"S2_r{r_b}_eps{eps_b:.0e}".replace("e-0", "e-"),
                    rule="s2",
                    r_b=r_b,
                    eps_b=eps_b,
                )
            )
    return candidates


def compute_b2_scores(
    ba: np.ndarray,
    bb: np.ndarray,
    features: tuple[tuple[float, float, float], tuple[float, float, float]],
    gamma: float,
    tau_n: float = NOISE_FLOOR,
    base_win: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute noise-corrected local-variance scores s1, s2 = max(0, v - gamma * e^2)."""
    va = local_variance_wxw(ba, size=base_win)
    vb = local_variance_wxw(bb, size=base_win)
    f1, f2 = features
    e1 = max(0.0, float(f1[0]) - float(tau_n))
    e2 = max(0.0, float(f2[0]) - float(tau_n))
    s1 = np.maximum(0.0, va - float(gamma) * (e1 * e1))
    s2 = np.maximum(0.0, vb - float(gamma) * (e2 * e2))
    return s1, s2


def compute_base_weights_from_scores(
    ba: np.ndarray,
    bb: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    cfg: SoftBaseConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused base layer BF and source-1 weight w1 from precomputed scores s1, s2."""
    if cfg.rule == "hard":
        w1 = np.where(s1 > s2, 1.0, np.where(s2 > s1, 0.0, 0.5))
        base = np.where(s1 > s2, ba, np.where(s2 > s1, bb, 0.5 * (ba + bb)))
        return base, w1

    if cfg.rule == "s1":
        if cfg.p == 1.0:
            s1_p = s1
            s2_p = s2
        elif cfg.p == 2.0:
            s1_p = s1 * s1
            s2_p = s2 * s2
        else:
            s1_p = np.power(s1, cfg.p)
            s2_p = np.power(s2, cfg.p)
        w1 = (s1_p + 1e-8) / (s1_p + s2_p + 2e-8)
        if cfg.use_u5:
            w1 = np.clip(uniform_filter(w1, size=5, mode="reflect"), 0.0, 1.0)
        base = w1 * ba + (1.0 - w1) * bb
        return base, w1

    if cfg.rule == "s2":
        p1 = (s1 > s2).astype(np.float64) + 0.5 * (s1 == s2)
        p2 = 1.0 - p1
        w1_raw = np.clip(guided_filter_2d(ba, p1, r=cfg.r_b, eps=cfg.eps_b), 0.0, 1.0)
        w2_raw = np.clip(guided_filter_2d(bb, p2, r=cfg.r_b, eps=cfg.eps_b), 0.0, 1.0)
        w1 = (w1_raw + 1e-8) / (w1_raw + w2_raw + 2e-8)
        base = w1 * ba + (1.0 - w1) * bb
        return base, w1

    raise ValueError(f"Unknown soft base rule: {cfg.rule!r}")


class SoftBaseRunner:
    """Drop-in picklable GF-Ridge runner with configurable soft base-layer weighting."""

    def __init__(
        self,
        name: str,
        detail_mode: str,
        base_cfg: SoftBaseConfig,
        gamma: float,
        kappa: float,
        tau_n: float = NOISE_FLOOR,
        base_win: int = 5,
        gf_win: int = 5,
        ridge_model: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.detail_mode = detail_mode
        self.base_cfg = base_cfg
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.tau_n = float(tau_n)
        self.base_win = int(base_win)
        self.gf_win = int(gf_win)
        self.ridge_model = ridge_model

    @classmethod
    def from_frozen_domain(
        cls,
        domain: str,
        detail_variant: str,
        base_cfg: SoftBaseConfig,
        name: str | None = None,
    ) -> "SoftBaseRunner":
        resolved = FROZEN_PHASE1_9_CONFIG["transfer_mapping"].get(domain, domain)
        cfg = FROZEN_PHASE1_9_CONFIG["per_dataset"][resolved]
        p = cfg["params"]
        if detail_variant == "A4":
            dm = "guided_gated"
            rm = None
        elif detail_variant == "A5":
            dm = "guided_ridge"
            rm = cfg["a5_ridge_model"]
        else:
            raise ValueError(f"Unknown detail_variant: {detail_variant!r}; expected 'A4' or 'A5'")
        return cls(
            name=name or f"{detail_variant}_{base_cfg.name}",
            detail_mode=dm,
            base_cfg=base_cfg,
            gamma=p["gamma"],
            kappa=p["kappa"],
            tau_n=p["tau_n"],
            base_win=p["base_win"],
            gf_win=p["gf_win"],
            ridge_model=rm,
        )

    def fuse_with_weights(self, an: np.ndarray, bn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = FusionPair(an, bn)
        feats = pair.fast_features()
        s1, s2 = compute_b2_scores(
            pair.ba,
            pair.bb,
            feats,
            gamma=self.gamma,
            tau_n=self.tau_n,
            base_win=self.base_win,
        )
        base, w1 = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, self.base_cfg)
        detail, _, _ = compute_ablation_detail(
            pair,
            self.detail_mode,
            kappa=self.kappa,
            tau_n=self.tau_n,
            gf_win=self.gf_win,
            ridge_model=self.ridge_model,
            features=feats,
        )
        return np.clip(base + detail, 0.0, 1.0), w1

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        fused, _ = self.fuse_with_weights(an, bn)
        return fused


def verify_frozen_sha256() -> str:
    """Assert embedded frozen Phase 1.9 config matches configs/frozen_final_model.json on disk."""
    import hashlib

    blob = json.dumps(FROZEN_PHASE1_9_CONFIG, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(blob).hexdigest()
    disk_path = REPO_ROOT / "configs" / "frozen_final_model.json"
    disk = json.loads(disk_path.read_text(encoding="utf-8"))
    for ds in ("harvard", "brats"):
        assert disk["per_dataset"][ds]["params"] == FROZEN_PHASE1_9_CONFIG["per_dataset"][ds]["params"]
        m_disk = disk["per_dataset"][ds]["a5_ridge_model"]
        m_emb = FROZEN_PHASE1_9_CONFIG["per_dataset"][ds]["a5_ridge_model"]
        assert abs(m_disk["intercept"] - m_emb["intercept"]) < 1e-12
        np.testing.assert_allclose(m_disk["coefficients"], m_emb["coefficients"], atol=1e-12)
        np.testing.assert_allclose(m_disk["feature_mean"], m_emb["feature_mean"], atol=1e-12)
        np.testing.assert_allclose(m_disk["feature_scale"], m_emb["feature_scale"], atol=1e-12)
    return sha
