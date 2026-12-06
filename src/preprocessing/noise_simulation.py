"""Deterministic Rician, Gaussian, and Poisson+Gaussian compound CT noise simulation."""

from __future__ import annotations

from typing import Any

import numpy as np

SEED_BASE_INTERNAL = 20261113
SEED_BASE_EXTERNAL = 20261201


def corrupt_rician(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Apply image-domain Rician stress noise on normalized magnitude images."""
    arr = np.asarray(image, dtype=np.float64)
    if sigma == 0.0:
        return arr.copy()
    real = arr + rng.normal(0.0, float(sigma), arr.shape)
    imag = rng.normal(0.0, float(sigma), arr.shape)
    return np.sqrt(real ** 2 + imag ** 2)


def corrupt_gaussian(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Apply additive white Gaussian noise clipped to [0, 1]."""
    arr = np.asarray(image, dtype=np.float64)
    if sigma == 0.0:
        return arr.copy()
    return np.clip(arr + rng.normal(0.0, float(sigma), arr.shape), 0.0, 1.0)


def corrupt_ct_compound(
    image: np.ndarray,
    i0: float,
    sigma_e: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate quantum Poisson photon counts plus electronic Gaussian detector readout noise."""
    arr = np.asarray(image, dtype=np.float64)
    lam = np.maximum(arr, 0.0) * float(i0)
    photons = rng.poisson(lam).astype(np.float64) / float(i0)
    readout = rng.normal(0.0, float(sigma_e), arr.shape)
    return np.clip(photons + readout, 0.0, 1.0)


def corrupt_modality(image: np.ndarray, kind: str, param: Any, rng: np.random.Generator) -> np.ndarray:
    """Dispatch deterministic corruption by noise model key."""
    arr = np.asarray(image, dtype=np.float64)
    if kind in ("clean", "none"):
        return arr.copy()
    if kind == "rician":
        return corrupt_rician(arr, float(param), rng)
    if kind == "gaussian":
        return corrupt_gaussian(arr, float(param), rng)
    if kind == "ct_compound":
        return corrupt_ct_compound(arr, float(param["I0"]), float(param["sigma_e"]), rng)
    raise ValueError(f"Unknown noise kind: {kind}")


def get_external_noise_conditions(dataset_key: str) -> list[dict[str, Any]]:
    """Return locked Phase 2/3A/3B external evaluation noise conditions."""
    conds: list[dict[str, Any]] = [
        {"name": "clean", "group": "clean", "modA": ("clean", 0.0), "modB": ("clean", 0.0), "noisier": None},
        {"name": "both_rician_2pct", "group": "prev_symmetric", "modA": ("rician", 0.02), "modB": ("rician", 0.02), "noisier": None},
        {"name": "both_rician_5pct", "group": "prev_symmetric", "modA": ("rician", 0.05), "modB": ("rician", 0.05), "noisier": None},
        {"name": "both_rician_10pct", "group": "prev_symmetric", "modA": ("rician", 0.10), "modB": ("rician", 0.10), "noisier": None},
        {"name": "asym_rician_10_2", "group": "prev_asymmetric", "modA": ("rician", 0.10), "modB": ("rician", 0.02), "noisier": "A"},
        {"name": "asym_rician_2_10", "group": "prev_asymmetric", "modA": ("rician", 0.02), "modB": ("rician", 0.10), "noisier": "B"},
        {"name": "both_gaussian_4pct", "group": "unseen_gaussian", "modA": ("gaussian", 0.04), "modB": ("gaussian", 0.04), "noisier": None},
        {"name": "both_gaussian_8pct", "group": "unseen_gaussian", "modA": ("gaussian", 0.08), "modB": ("gaussian", 0.08), "noisier": None},
        {"name": "asym_gaussian_10_2", "group": "unseen_gaussian", "modA": ("gaussian", 0.10), "modB": ("gaussian", 0.02), "noisier": "A"},
        {"name": "both_rician_3pct", "group": "unseen_rician", "modA": ("rician", 0.03), "modB": ("rician", 0.03), "noisier": None},
        {"name": "both_rician_7pct", "group": "unseen_rician", "modA": ("rician", 0.07), "modB": ("rician", 0.07), "noisier": None},
        {"name": "both_rician_15pct", "group": "unseen_rician", "modA": ("rician", 0.15), "modB": ("rician", 0.15), "noisier": None},
    ]
    if dataset_key == "ct_mri":
        conds.extend(
            [
                {
                    "name": "ct_lowdose_mri_2pct",
                    "group": "ct_physics_noise",
                    "modA": ("ct_compound", {"I0": 250.0, "sigma_e": 0.015}),
                    "modB": ("rician", 0.02),
                    "noisier": "A",
                },
                {
                    "name": "ct_ultralow_mri_2pct",
                    "group": "ct_physics_noise",
                    "modA": ("ct_compound", {"I0": 80.0, "sigma_e": 0.025}),
                    "modB": ("rician", 0.02),
                    "noisier": "A",
                },
            ]
        )
    return conds


def generate_external_corrupted_pair(
    dataset: str,
    uid: int,
    slice_index: int,
    a: np.ndarray,
    b: np.ndarray,
    cond_index: int,
    cond: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically generate corrupted pair matching Phase 2/3A/3B seeds."""
    offset = 1_000_000 if dataset == "ct_mri" else 0
    seed = SEED_BASE_EXTERNAL + offset + int(uid) * 1000 + slice_index * 50 + cond_index
    rng = np.random.default_rng(seed)
    an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
    bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)
    return an, bn
