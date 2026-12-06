"""Symmetric 11-feature closed-form Ridge regression and frozen Phase 1.9 parameters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .noise_estimation import NOISE_FLOOR

L2_REG = 0.5
FEATURE_NAMES_11 = [
    "ni",
    "nj",
    "ci",
    "cj",
    "di",
    "dj",
    "ni^2",
    "ni*ci",
    "ci/(ni+1e-3)",
    "log1p(100*ni)",
    "ni-nj",
]
TARGET_ONLY_INDICES_7 = [0, 2, 4, 6, 7, 8, 9]
TARGET_ONLY_INDICES_3 = [0, 2, 4]

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_CONFIG_SHA256 = "a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a"

FROZEN_PHASE1_9_CONFIG: dict[str, Any] = {
    "selected_variant": "A5_B2_GF_Ridge",
    "parsimony_threshold_qabf": 0.002,
    "rationale": (
        "Selected A5 (Adaptive Ridge) because mean dev Q_AB/F gain over "
        "fixed-kappa A4 was +0.00521 (>= +0.0020 threshold)."
    ),
    "transfer_mapping": {"ixi": "brats", "ct_mri": "harvard"},
    "per_dataset": {
        "harvard": {
            "params": {"gamma": 0.25, "kappa": 3.0, "tau_n": 0.015, "base_win": 5, "gf_win": 5},
            "dev_a4_qabf": 0.573014,
            "dev_a5_qabf": 0.576067,
            "dev_a5_minus_a4": 0.003053,
            "a5_ridge_model": {
                "columns": None,
                "l2": 0.5,
                "noise_floor": 0.015,
                "feature_mean": [
                    0.04661536649671945,
                    0.04661536649671944,
                    0.5934262761897633,
                    0.5934262761897632,
                    0.043816084573203705,
                    0.043816084573203705,
                    0.002770900895511811,
                    0.027727181041390974,
                    18.27900457469066,
                    1.6301756369431755,
                    0.0,
                ],
                "feature_scale": [
                    0.02445216763169152,
                    0.024452167631691515,
                    0.19544648945555163,
                    0.19544648945555163,
                    0.014610353926167427,
                    0.014610353926167429,
                    0.0024444229184825803,
                    0.01823638892787622,
                    17.794808263896194,
                    0.471026993653112,
                    0.03069559455742271,
                ],
                "intercept": 3.5095454545454214,
                "coefficients": [
                    -1.6549132663066857,
                    -0.7554441812011334,
                    1.2687203166306342,
                    -0.274256900139287,
                    -2.3311791195712295,
                    0.022250308279957023,
                    3.2586946777822856,
                    -2.5282581530234736,
                    -0.516877279002223,
                    3.517944758071538,
                    -0.7165187436738527,
                ],
                "clip": [0.0, 8.0],
            },
        },
        "brats": {
            "params": {"gamma": 0.75, "kappa": 5.0, "tau_n": 0.015, "base_win": 5, "gf_win": 5},
            "dev_a4_qabf": 0.531796,
            "dev_a5_qabf": 0.539171,
            "dev_a5_minus_a4": 0.007375,
            "a5_ridge_model": {
                "columns": None,
                "l2": 0.5,
                "noise_floor": 0.015,
                "feature_mean": [
                    0.04410122552104208,
                    0.04410122552104207,
                    0.47019334288411735,
                    0.47019334288411735,
                    0.037374542203287356,
                    0.037374542203287356,
                    0.0024750002167882386,
                    0.022887167728571106,
                    12.629808436065387,
                    1.5912052124423728,
                    0.0,
                ],
                "feature_scale": [
                    0.023023512423833686,
                    0.023023512423833686,
                    0.17225649590290515,
                    0.17225649590290515,
                    0.013257619243338493,
                    0.013257619243338493,
                    0.002196945146048247,
                    0.016668743964691115,
                    6.530476375150118,
                    0.4501928897603829,
                    0.028788102735220724,
                ],
                "intercept": 4.570075757575778,
                "coefficients": [
                    -6.167088630320296,
                    -4.345242664778641,
                    -0.1457060223939399,
                    -0.17856023290938816,
                    -2.365135904894387,
                    1.6308226321138948,
                    3.6397373003411024,
                    0.47925190718035177,
                    -0.8683780572515017,
                    6.589710986285741,
                    -1.4570356931071264,
                ],
                "clip": [0.0, 8.0],
            },
        },
    },
}


def modality_feature_vector(
    fi: tuple[float, float, float],
    fj: tuple[float, float, float],
) -> np.ndarray:
    """Build 11-element descriptor vector for target modality i conditioned on companion j."""
    ni, ci, di = fi
    nj, cj, dj = fj
    return np.array(
        [
            ni,
            nj,
            ci,
            cj,
            di,
            dj,
            ni ** 2,
            ni * ci,
            ci / (ni + 1e-3),
            np.log1p(ni * 100.0),
            ni - nj,
        ],
        dtype=np.float64,
    )


def predict_linear(model: dict[str, Any], x: np.ndarray) -> float:
    """Evaluate a standardized linear (OLS or Ridge) model and clip output to bounds."""
    cols = model.get("columns")
    arr = np.asarray(x, dtype=np.float64)[cols] if cols is not None else np.asarray(x, dtype=np.float64)
    z = (arr - np.array(model["feature_mean"])) / np.array(model["feature_scale"])
    raw = float(model["intercept"]) + float(z @ np.array(model["coefficients"]))
    return float(np.clip(raw, *model["clip"]))


def fit_ridge_subset(
    x: np.ndarray,
    y: np.ndarray,
    cols: list[int] | None = None,
    l2: float = L2_REG,
    clip: tuple[float, float] = (0.0, 8.0),
    noise_floor: float = NOISE_FLOOR,
) -> dict[str, Any]:
    """Fit standardized closed-form Ridge regression with an unpenalized intercept."""
    xa = np.asarray(x, dtype=np.float64)
    if cols is not None:
        xa = xa[:, cols]
    ya = np.asarray(y, dtype=np.float64)
    mean = xa.mean(axis=0)
    scale = np.where(xa.std(axis=0) > 1e-12, xa.std(axis=0), 1.0)
    design = np.column_stack([np.ones(len(xa)), (xa - mean) / scale])
    reg = np.eye(design.shape[1]) * l2
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ ya)
    raw_pred = design @ coef
    pred = np.clip(raw_pred, *clip)
    ss_tot = float(np.sum((ya - ya.mean()) ** 2))
    ss_res = float(np.sum((ya - raw_pred) ** 2))
    return {
        "columns": cols,
        "l2": float(l2),
        "noise_floor": float(noise_floor),
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "intercept": float(coef[0]),
        "coefficients": coef[1:].tolist(),
        "clip": list(clip),
        "dev_mse": float(np.mean((ya - pred) ** 2)),
        "dev_rmse": float(np.sqrt(np.mean((ya - pred) ** 2))),
        "dev_r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0,
    }


def regression_eval(y_true: np.ndarray, y_pred_clipped: np.ndarray, y_pred_raw: np.ndarray | None = None) -> dict[str, float]:
    """Compute regression MSE, RMSE, MAE, and R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred_clipped, dtype=np.float64)
    yr = yp if y_pred_raw is None else np.asarray(y_pred_raw, dtype=np.float64)
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mse": float(np.mean((yp - yt) ** 2)),
        "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "mae": float(np.mean(np.abs(yp - yt))),
        "r2": float(1.0 - np.sum((yr - yt) ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0,
    }


def frozen_config_sha256() -> str:
    """Compute canonical SHA256 digest of the locked Phase 1.9 configuration."""
    blob = json.dumps(FROZEN_PHASE1_9_CONFIG, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_frozen_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load frozen model config from configs/frozen_final_model.json."""
    path = config_path or (REPO_ROOT / "configs" / "frozen_final_model.json")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_frozen_config_parity(config_path: Path | None = None) -> dict[str, Any]:
    """Confirm configs/frozen_final_model.json matches embedded Phase 1.9 weights to <1e-12."""
    sha = frozen_config_sha256()
    if sha != FROZEN_CONFIG_SHA256:
        raise RuntimeError(f"Frozen config SHA mismatch: {sha} != {FROZEN_CONFIG_SHA256}")
    path = config_path or (REPO_ROOT / "configs" / "frozen_final_model.json")
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen config: {path}")
    disk = load_frozen_config(path)
    assert disk["selected_variant"] == FROZEN_PHASE1_9_CONFIG["selected_variant"]
    for ds in ("harvard", "brats"):
        assert disk["per_dataset"][ds]["params"] == FROZEN_PHASE1_9_CONFIG["per_dataset"][ds]["params"]
        m_disk = disk["per_dataset"][ds]["a5_ridge_model"]
        m_emb = FROZEN_PHASE1_9_CONFIG["per_dataset"][ds]["a5_ridge_model"]
        assert abs(m_disk["intercept"] - m_emb["intercept"]) < 1e-12
        np.testing.assert_allclose(m_disk["coefficients"], m_emb["coefficients"], atol=1e-12)
        np.testing.assert_allclose(m_disk["feature_mean"], m_emb["feature_mean"], atol=1e-12)
        np.testing.assert_allclose(m_disk["feature_scale"], m_emb["feature_scale"], atol=1e-12)
        assert m_disk["clip"] == m_emb["clip"]
    return {"disk_file_checked": True, "disk_path": str(path), "sha256": sha}
