"""Core GF-Ridge inference, two-scale decomposition, and controlled ablation runners."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from .base_selection import FIXED_ALPHA, ifs_base_layer, select_ablation_base
from .guided_filter import guided_denoise, max_abs_detail
from .noise_estimation import NOISE_FLOOR, extract_strided_features
from .ridge_regression import FROZEN_PHASE1_9_CONFIG, modality_feature_vector, predict_linear


class FusionPair:
    """Two-scale Gaussian decomposition container for paired 2D source images."""

    def __init__(self, a: np.ndarray, b: np.ndarray, sigma: float = 1.0) -> None:
        self.a = np.asarray(a, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)

        if self.a.shape != self.b.shape or self.a.ndim != 2:
            raise ValueError("Matched 2D images required")
        if any(dim % 2 for dim in self.a.shape):
            raise ValueError("Even image dimensions required for 2x2 blocks")
        if not np.isfinite(self.a).all() or not np.isfinite(self.b).all():
            raise ValueError("Nonfinite input")

        self.ba = gaussian_filter(self.a, sigma=sigma, radius=2, mode="reflect")
        self.bb = gaussian_filter(self.b, sigma=sigma, radius=2, mode="reflect")
        self.da = self.a - self.ba
        self.db = self.b - self.bb
        self.detail = max_abs_detail(self.da, self.db)

    def fast_features(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return extract_strided_features(self.a, self.ba, self.da, self.b, self.bb, self.db)

    def base_layer(self, alpha: float = FIXED_ALPHA) -> tuple[np.ndarray, np.ndarray]:
        return ifs_base_layer(self.ba, self.bb, alpha)

    def fuse(
        self,
        alpha: float = FIXED_ALPHA,
        return_selection: bool = False,
        eps_a: float = 0.0,
        eps_b: float = 0.0,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        base, selection = self.base_layer(alpha)
        if eps_a > 0.0 or eps_b > 0.0:
            da_clean = guided_denoise(self.da, eps_a) if eps_a > 0.0 else self.da
            db_clean = guided_denoise(self.db, eps_b) if eps_b > 0.0 else self.db
            detail = max_abs_detail(da_clean, db_clean)
        else:
            detail = self.detail
        fused = np.clip(base + detail, 0.0, 1.0)
        return (fused, selection) if return_selection else fused


def compute_ablation_detail(
    pair: FusionPair,
    detail_mode: str,
    kappa: float = 3.0,
    tau_n: float = NOISE_FLOOR,
    gf_win: int = 5,
    ridge_model: dict[str, Any] | None = None,
    features: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Compute fused detail layer and multipliers for {'raw', 'guided_ungated', 'guided_gated', 'guided_ridge'}."""
    if detail_mode == "raw":
        return pair.detail, 0.0, 0.0

    f1, f2 = pair.fast_features() if features is None else features
    if detail_mode == "guided_ungated":
        e1, e2 = f1[0], f2[0]
        k1 = k2 = float(kappa)
    elif detail_mode == "guided_gated":
        e1 = max(0.0, f1[0] - tau_n)
        e2 = max(0.0, f2[0] - tau_n)
        k1 = float(kappa) if e1 > 0.0 else 0.0
        k2 = float(kappa) if e2 > 0.0 else 0.0
    elif detail_mode == "guided_ridge":
        if ridge_model is None:
            raise ValueError("ridge_model is required for guided_ridge")
        floor = float(ridge_model.get("noise_floor", tau_n))
        e1 = max(0.0, f1[0] - floor)
        e2 = max(0.0, f2[0] - floor)
        k1 = predict_linear(ridge_model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
        k2 = predict_linear(ridge_model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
    else:
        raise ValueError(f"Unknown detail_mode: {detail_mode}")

    eps_a = (k1 * e1) ** 2
    eps_b = (k2 * e2) ** 2
    da = guided_denoise(pair.da, eps_a, size=gf_win) if eps_a > 0.0 else pair.da
    db = guided_denoise(pair.db, eps_b, size=gf_win) if eps_b > 0.0 else pair.db
    return max_abs_detail(da, db), k1, k2


class AblationRunner:
    """Unified, picklable runner for ablation variants A0..A5."""

    _VARIANT_MAP = {
        "A0_Patel": ("ifs", "raw"),
        "A1_LV_Raw": ("lv", "raw"),
        "A2_B2_Raw": ("b2", "raw"),
        "A3_B2_GF_Ungated": ("b2", "guided_ungated"),
        "A4_B2_GF_Gated": ("b2", "guided_gated"),
        "A5_B2_GF_Ridge": ("b2", "guided_ridge"),
    }

    def __init__(
        self,
        name: str,
        base_mode: str,
        detail_mode: str,
        gamma: float = 0.25,
        kappa: float = 3.0,
        tau_n: float = NOISE_FLOOR,
        base_win: int = 5,
        gf_win: int = 5,
        ridge_model: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.base_mode = base_mode
        self.detail_mode = detail_mode
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.tau_n = float(tau_n)
        self.base_win = int(base_win)
        self.gf_win = int(gf_win)
        self.ridge_model = ridge_model

    @classmethod
    def from_variant(
        cls,
        variant: str,
        gamma: float = 0.25,
        kappa: float = 3.0,
        tau_n: float = NOISE_FLOOR,
        base_win: int = 5,
        gf_win: int = 5,
        ridge_model: dict[str, Any] | None = None,
    ) -> "AblationRunner":
        if variant not in cls._VARIANT_MAP:
            raise ValueError(f"Unknown ablation variant: {variant}")
        bm, dm = cls._VARIANT_MAP[variant]
        return cls(
            name=variant,
            base_mode=bm,
            detail_mode=dm,
            gamma=gamma,
            kappa=kappa,
            tau_n=tau_n,
            base_win=base_win,
            gf_win=gf_win,
            ridge_model=ridge_model,
        )

    def fuse_with_weights(self, an: np.ndarray, bn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = FusionPair(an, bn)
        feats = pair.fast_features() if (self.base_mode == "b2" or self.detail_mode != "raw") else None
        base, w_a = select_ablation_base(
            pair.ba,
            pair.bb,
            self.base_mode,
            gamma=self.gamma,
            tau_n=self.tau_n,
            base_win=self.base_win,
            features=feats,
        )
        detail, _, _ = compute_ablation_detail(
            pair,
            self.detail_mode,
            kappa=self.kappa,
            tau_n=self.tau_n,
            gf_win=self.gf_win,
            ridge_model=self.ridge_model,
            features=feats,
        )
        return np.clip(base + detail, 0.0, 1.0), w_a

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        fused, _ = self.fuse_with_weights(an, bn)
        return fused


class GFRidgeModel:
    """Clean frozen inference interface for A5_B2_GF_Ridge."""

    def __init__(self, source_domain: str = "brats") -> None:
        resolved = FROZEN_PHASE1_9_CONFIG["transfer_mapping"].get(source_domain, source_domain)
        if resolved not in FROZEN_PHASE1_9_CONFIG["per_dataset"]:
            raise ValueError(f"Unknown domain {source_domain!r}; expected 'brats', 'harvard', 'ixi', or 'ct_mri'")
        cfg = FROZEN_PHASE1_9_CONFIG["per_dataset"][resolved]
        p = cfg["params"]
        self.domain = resolved
        self.runner = AblationRunner.from_variant(
            "A5_B2_GF_Ridge",
            gamma=p["gamma"],
            kappa=p["kappa"],
            tau_n=p["tau_n"],
            base_win=p["base_win"],
            gf_win=p["gf_win"],
            ridge_model=cfg["a5_ridge_model"],
        )

    @classmethod
    def from_frozen(cls, source_domain: str = "brats") -> "GFRidgeModel":
        return cls(source_domain=source_domain)

    def __call__(self, img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
        return self.runner(img_a, img_b)

    def fuse_with_weights(self, img_a: np.ndarray, img_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.runner.fuse_with_weights(img_a, img_b)

    @property
    def gamma(self) -> float:
        return self.runner.gamma

    @property
    def ridge_model(self) -> dict[str, Any] | None:
        return self.runner.ridge_model


def guided_filter_fusion(
    a: np.ndarray,
    b: np.ndarray,
    model: dict[str, Any],
    alpha: float = FIXED_ALPHA,
    sigma: float = 1.0,
    return_details: bool = False,
):
    """Run legacy IFS-base GF-Ridge single-pass fusion."""
    pair = FusionPair(a, b, sigma)
    f1, f2 = pair.fast_features()
    floor = float(model.get("noise_floor", 0.0))
    e1 = max(0.0, f1[0] - floor)
    e2 = max(0.0, f2[0] - floor)
    k1 = predict_linear(model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
    k2 = predict_linear(model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
    fused = pair.fuse(alpha, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)
    return (fused, k1, k2, f1, f2) if return_details else fused


def build_frozen_runners(source_domain: str) -> dict[str, AblationRunner]:
    """Build exact frozen A0, A1, A4, A5 runners for 'harvard' or 'brats'."""
    cfg = FROZEN_PHASE1_9_CONFIG["per_dataset"][source_domain]
    p = cfg["params"]
    return {
        "Patel_original": AblationRunner.from_variant("A0_Patel"),
        "A1_LV_Raw": AblationRunner.from_variant("A1_LV_Raw", base_win=p["base_win"]),
        "A4_B2_GF_Gated": AblationRunner.from_variant(
            "A4_B2_GF_Gated",
            gamma=p["gamma"],
            kappa=p["kappa"],
            tau_n=p["tau_n"],
            base_win=p["base_win"],
            gf_win=p["gf_win"],
        ),
        "A5_B2_GF_Ridge": AblationRunner.from_variant(
            "A5_B2_GF_Ridge",
            gamma=p["gamma"],
            kappa=p["kappa"],
            tau_n=p["tau_n"],
            base_win=p["base_win"],
            gf_win=p["gf_win"],
            ridge_model=cfg["a5_ridge_model"],
        ),
    }
