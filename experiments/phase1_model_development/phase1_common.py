"""Shared dataset, metric, label-generation, and baseline utilities for Phase 1.5.

Guarantees identical evaluation protocol across all Phase 1/1.5 experiments:
- Uses CLEAN uncorrupted references (a, b) in EdgeMetric(a, b) and NMI
- Uses equal 1/6 condition averaging per case/subject (clean once, 5 noisy twice)
- Never leaks test cases into dev hyperparameter selection or model fitting
"""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import concurrent.futures
import json
from dataclasses import dataclass
from pathlib import Path

try:
    import bm3d
except ImportError:
    bm3d = None
import numpy as np
from scipy.ndimage import gaussian_filter, laplace, median_filter, uniform_filter

from fusion import (
    ALPHAS,
    EPS,
    EdgeMetric,
    FusionPair,
    _mad_noise,
    _max_abs_detail,
    corrupt,
    guided_denoise,
    modality_feature_vector,
    nmi,
    predict_linear,
)

ROOT = Path(__file__).resolve().parent
SEED_BASE = 20261113
BOOTSTRAP_SEED = 771
NOISE_FLOOR = 0.015
L2_REG = 0.5
FIXED_ALPHA = 0.0

COARSE_KAPPA_GRID = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
FINE_KAPPA_GRID = np.arange(0.0, 4.25, 0.25, dtype=np.float64)
FIXED_KAPPA_SWEEP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]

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


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    data_dir: Path
    dev_ids: list[str]
    test_ids: list[str]
    uid_map: dict[str, int]
    conditions: list[tuple[str, float, float]]


def load_benchmark(name: str) -> BenchmarkSpec:
    """Load split and deterministic UID map for 'harvard' or 'brats'."""
    if name == "harvard":
        data_dir = ROOT / "data"
        split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
        conditions = [
            ("clean", 0.0, 0.0),
            ("both_2pct", 0.02, 0.02),
            ("both_5pct", 0.05, 0.05),
            ("both_10pct", 0.10, 0.10),
            ("CT_high", 0.10, 0.02),
            ("MRI_high", 0.02, 0.10),
        ]
        uid_map = {k: int(v) for k, v in split["case_uid"].items()}
        return BenchmarkSpec(
            name="harvard",
            data_dir=data_dir,
            dev_ids=sorted(split["development"]),
            test_ids=sorted(split["test"]),
            uid_map=uid_map,
            conditions=conditions,
        )
    if name == "brats":
        data_dir = ROOT / "data_brats"
        split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
        conditions = [
            ("clean", 0.0, 0.0),
            ("both_2pct", 0.02, 0.02),
            ("both_5pct", 0.05, 0.05),
            ("both_10pct", 0.10, 0.10),
            ("T1_high", 0.10, 0.02),
            ("T2_high", 0.02, 0.10),
        ]
        all_ids = sorted(split["development"] + split["test"])
        uid_map = {sid: int(sid.split("_")[1]) for sid in all_ids}
        return BenchmarkSpec(
            name="brats",
            data_dir=data_dir,
            dev_ids=sorted(split["development"]),
            test_ids=sorted(split["test"]),
            uid_map=uid_map,
            conditions=conditions,
        )
    raise ValueError(f"Unknown benchmark: {name}")


def load_case_pairs(data_dir: Path, case_id: str) -> np.ndarray:
    return np.load(data_dir / f"{case_id}.npz")["pairs"]


def iter_case_instances(spec: BenchmarkSpec, case_id: str):
    """Yield (slice_idx, cond_idx, cond_name, rep, seed, a, b, an, bn) for one case."""
    pairset = load_case_pairs(spec.data_dir, case_id)
    uid = int(spec.uid_map[case_id])
    for slice_idx, (a, b) in enumerate(pairset):
        for cond_idx, (cond_name, na, nb) in enumerate(spec.conditions):
            repeats = 1 if cond_idx == 0 else 2
            for rep in range(repeats):
                seed = SEED_BASE + uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                rng = np.random.default_rng(seed)
                an = corrupt(a, na, rng)
                bn = corrupt(b, nb, rng)
                yield slice_idx, cond_idx, cond_name, rep, seed, a, b, an, bn


# ---------------------------------------------------------------------------
# Case-level aggregation and bootstrap statistics (CLEAN reference only)
# ---------------------------------------------------------------------------
def aggregate_case_scores(
    spec: BenchmarkSpec,
    case_ids: list[str],
    per_instance_rows: list[dict],
) -> tuple[dict[str, float], dict[str, dict[str, float]], float]:
    """Compute equal-condition (1/6 each) case-level Q_AB/F and overall NMI."""
    case_q = {}
    cond_stats: dict[str, dict[str, float]] = {}
    for cond_name, _, _ in spec.conditions:
        rows_c = [r for r in per_instance_rows if r["condition"] == cond_name]
        cond_stats[cond_name] = {
            "qabf": float(np.mean([r["qabf"] for r in rows_c])),
            "nmi": float(np.mean([r["nmi"] for r in rows_c])),
        }
    for cid in sorted(case_ids):
        c_means = []
        for cond_name, _, _ in spec.conditions:
            vals = [
                r["qabf"]
                for r in per_instance_rows
                if r["case_id"] == cid and r["condition"] == cond_name
            ]
            c_means.append(float(np.mean(vals)))
        case_q[cid] = float(np.mean(c_means))
    mean_nmi = float(np.mean([r["nmi"] for r in per_instance_rows]))
    return case_q, cond_stats, mean_nmi


def bootstrap_ci(delta_values: np.ndarray | list[float], n_boot: int = 10000) -> tuple[float, float]:
    """10,000-resample case-level percentile 95% CI matching experiment.py seed=771."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    arr = np.asarray(delta_values, dtype=np.float64)
    means = np.mean(rng.choice(arr, (n_boot, len(arr)), replace=True), axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compare_against(
    case_scores: dict[str, float],
    ref_scores: dict[str, float],
) -> dict[str, float | int]:
    keys = sorted(ref_scores)
    vals = np.array([case_scores[k] for k in keys], dtype=np.float64)
    ref = np.array([ref_scores[k] for k in keys], dtype=np.float64)
    delta = vals - ref
    ci_lo, ci_hi = bootstrap_ci(delta)
    mean_q = float(vals.mean())
    ref_q = float(ref.mean())
    return {
        "qabf": mean_q,
        "delta": float(delta.mean()),
        "rel_pct": float(100.0 * delta.mean() / ref_q),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "better": int(np.sum(delta > 1e-10)),
        "worse": int(np.sum(delta < -1e-10)),
    }


# ---------------------------------------------------------------------------
# Parallel evaluation over cases
# ---------------------------------------------------------------------------
def _eval_case_worker(args):
    spec, case_id, method_callable = args
    rows = []
    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        metric = EdgeMetric(a, b)  # CLEAN uncorrupted reference
        fused = method_callable(an, bn)
        q = metric(fused)
        m_nmi = 0.5 * (nmi(a, fused) + nmi(b, fused))
        rows.append(
            {
                "case_id": case_id,
                "slice_index": si,
                "condition": cond_name,
                "rep": rep,
                "seed": seed,
                "qabf": float(q),
                "nmi": float(m_nmi),
            }
        )
    return rows


def evaluate_callable(
    spec: BenchmarkSpec,
    case_ids: list[str],
    method_callable,
    workers: int = 6,
) -> tuple[dict[str, float], dict[str, dict[str, float]], float, list[dict]]:
    """Evaluate a fusion function f(an, bn) -> fused across cases in parallel."""
    sorted_ids = sorted(case_ids)
    all_rows: list[dict] = []
    if workers > 1 and len(sorted_ids) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            tasks = [(spec, cid, method_callable) for cid in sorted_ids]
            for part in ex.map(_eval_case_worker, tasks):
                all_rows.extend(part)
    else:
        for cid in sorted_ids:
            all_rows.extend(_eval_case_worker((spec, cid, method_callable)))
    case_q, cond_stats, mean_nmi = aggregate_case_scores(spec, sorted_ids, all_rows)
    return case_q, cond_stats, mean_nmi, all_rows


# ---------------------------------------------------------------------------
# Parallel 2D kappa label collector on dev (CLEAN reference EdgeMetric(a, b))
# ---------------------------------------------------------------------------
def _collect_case_labels_worker(args):
    spec, case_id, kappa_grid, noise_floor = args
    x_rows, y_rows, meta_rows = [], [], []
    ks = np.asarray(kappa_grid, dtype=np.float64)
    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)  # CLEAN uncorrupted reference
        base0, _ = pair.base_layer(FIXED_ALPHA)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - noise_floor)
        e2 = max(0.0, f2[0] - noise_floor)

        da_grid = [
            guided_denoise(pair.da, (k1 * e1) ** 2) if e1 > 0.0 and k1 > 0.0 else pair.da
            for k1 in ks
        ]
        db_grid = [
            guided_denoise(pair.db, (k2 * e2) ** 2) if e2 > 0.0 and k2 > 0.0 else pair.db
            for k2 in ks
        ]

        best_q, best_k1, best_k2 = -1.0, 0.0, 0.0
        for k1, da_c in zip(ks, da_grid):
            for k2, db_c in zip(ks, db_grid):
                fused = np.clip(base0 + _max_abs_detail(da_c, db_c), 0.0, 1.0)
                q = metric(fused)
                if q > best_q + 1e-12:
                    best_q, best_k1, best_k2 = q, float(k1), float(k2)
                if e2 == 0.0:
                    break
            if e1 == 0.0:
                break

        x_rows.append(modality_feature_vector(f1, f2))
        y_rows.append(best_k1)
        meta_rows.append((case_id, cond_name, f1[0], e1, best_k1))

        x_rows.append(modality_feature_vector(f2, f1))
        y_rows.append(best_k2)
        meta_rows.append((case_id, cond_name, f2[0], e2, best_k2))
    return x_rows, y_rows, meta_rows


def collect_dev_labels(
    spec: BenchmarkSpec,
    kappa_grid: np.ndarray,
    noise_floor: float = NOISE_FLOOR,
    workers: int = 6,
) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    """Collect dev-only 2D argmax kappa labels (2 symmetric rows per pair instance)."""
    tasks = [(spec, cid, kappa_grid, noise_floor) for cid in spec.dev_ids]
    x_all, y_all, meta_all = [], [], []
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for xr, yr, mr in ex.map(_collect_case_labels_worker, tasks):
                x_all.extend(xr)
                y_all.extend(yr)
                meta_all.extend(mr)
    else:
        for t in tasks:
            xr, yr, mr = _collect_case_labels_worker(t)
            x_all.extend(xr)
            y_all.extend(yr)
            meta_all.extend(mr)
    return np.asarray(x_all, dtype=np.float64), np.asarray(y_all, dtype=np.float64), meta_all


# ---------------------------------------------------------------------------
# Fitting & callable wrappers (top-level picklable classes for multiprocessing)
# ---------------------------------------------------------------------------
def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return np.column_stack([np.ones(len(x)), (x - mean) / scale]), mean, scale


def fit_ridge_subset(
    x: np.ndarray,
    y: np.ndarray,
    cols: list[int] | None = None,
    l2: float = L2_REG,
    clip: tuple[float, float] = (0.0, 4.0),
    noise_floor: float = NOISE_FLOOR,
) -> dict:
    xa = np.asarray(x, dtype=np.float64)
    if cols is not None:
        xa = xa[:, cols]
    ya = np.asarray(y, dtype=np.float64)
    design, mean, scale = _standardize(xa)
    reg = np.eye(design.shape[1]) * l2
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ ya)
    pred = np.clip(design @ coef, *clip)
    raw_pred = design @ coef
    ss_tot = float(np.sum((ya - ya.mean()) ** 2))
    ss_res_raw = float(np.sum((ya - raw_pred) ** 2))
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
        "dev_r2": float(1.0 - ss_res_raw / ss_tot) if ss_tot > 1e-12 else 0.0,
    }


def regression_eval(y_true: np.ndarray, y_pred_clipped: np.ndarray, y_pred_raw: np.ndarray | None = None) -> dict:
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


class FixedKappaRunner:
    def __init__(self, kappa: float, noise_floor: float = NOISE_FLOOR) -> None:
        self.kappa = float(kappa)
        self.noise_floor = float(noise_floor)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        return pair.fuse(
            FIXED_ALPHA,
            eps_a=(self.kappa * e1) ** 2,
            eps_b=(self.kappa * e2) ** 2,
        )


class LinearKappaRunner:
    def __init__(self, model: dict, cols: list[int] | None = None, noise_floor: float | None = None) -> None:
        self.model = model
        self.cols = cols
        self.noise_floor = float(model.get("noise_floor", NOISE_FLOOR) if noise_floor is None else noise_floor)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        v1 = modality_feature_vector(f1, f2)
        v2 = modality_feature_vector(f2, f1)
        k1 = predict_linear(self.model, v1) if e1 > 0.0 else 0.0
        k2 = predict_linear(self.model, v2) if e2 > 0.0 else 0.0
        return pair.fuse(FIXED_ALPHA, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)


class SlopeExcessRunner:
    """Simple 2-parameter dev-fitted rule: kappa = clip(a * e_i + b, 0, 4)."""

    def __init__(self, a_slope: float, b_intercept: float, noise_floor: float = NOISE_FLOOR) -> None:
        self.a_slope = float(a_slope)
        self.b_intercept = float(b_intercept)
        self.noise_floor = float(noise_floor)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        k1 = float(np.clip(self.a_slope * e1 + self.b_intercept, 0.0, 4.0)) if e1 > 0.0 else 0.0
        k2 = float(np.clip(self.a_slope * e2 + self.b_intercept, 0.0, 4.0)) if e2 > 0.0 else 0.0
        return pair.fuse(FIXED_ALPHA, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)


class LookupTableRunner:
    """1D lookup table on n_i fitted via dev bin means."""

    def __init__(self, edges: np.ndarray, values: np.ndarray, noise_floor: float = NOISE_FLOOR) -> None:
        self.edges = np.asarray(edges, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        self.noise_floor = float(noise_floor)

    def predict_scalar(self, ni: float) -> float:
        idx = int(np.searchsorted(self.edges[1:-1], ni, side="right"))
        return float(np.clip(self.values[idx], 0.0, 4.0))

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        k1 = self.predict_scalar(f1[0]) if e1 > 0.0 else 0.0
        k2 = self.predict_scalar(f2[0]) if e2 > 0.0 else 0.0
        return pair.fuse(FIXED_ALPHA, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)


class SklearnKappaRunner:
    def __init__(self, scaler, est, noise_floor: float = NOISE_FLOOR) -> None:
        self.scaler = scaler
        self.est = est
        self.noise_floor = float(noise_floor)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        if e1 > 0.0 or e2 > 0.0:
            vecs = []
            if e1 > 0.0:
                vecs.append(modality_feature_vector(f1, f2))
            if e2 > 0.0:
                vecs.append(modality_feature_vector(f2, f1))
            preds = np.clip(self.est.predict(self.scaler.transform(np.asarray(vecs))), 0.0, 4.0)
            idx = 0
            k1 = float(preds[idx]) if e1 > 0.0 else 0.0
            if e1 > 0.0:
                idx += 1
            k2 = float(preds[idx]) if e2 > 0.0 else 0.0
        else:
            k1, k2 = 0.0, 0.0
        return pair.fuse(FIXED_ALPHA, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)


# ---------------------------------------------------------------------------
# Phase B: Base selector variants sharing IDENTICAL GF-Ridge detail branch
# ---------------------------------------------------------------------------
def guided_filter_2d(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """General linear-time guided filter O(N) for weight refinement (Li et al., 2013)."""
    size = 2 * r + 1
    mean_i = uniform_filter(guide, size=size, mode="reflect")
    mean_p = uniform_filter(src, size=size, mode="reflect")
    corr_i = uniform_filter(guide * guide, size=size, mode="reflect")
    corr_ip = uniform_filter(guide * src, size=size, mode="reflect")
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return uniform_filter(a, size=size, mode="reflect") * guide + uniform_filter(b, size=size, mode="reflect")


def gff_saliency_weights(a: np.ndarray, b: np.ndarray, r_w: int = 45, eps_w: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Li et al. (2013) Laplacian + Gaussian saliency + guided weight refinement."""
    h1 = np.abs(laplace(a, mode="reflect"))
    h2 = np.abs(laplace(b, mode="reflect"))
    # r_g = 5, sigma_g = 5.0 -> 11x11 Gaussian filter (truncate=1.0 gives radius 5)
    s1 = gaussian_filter(h1, sigma=5.0, radius=5, mode="reflect")
    s2 = gaussian_filter(h2, sigma=5.0, radius=5, mode="reflect")
    p1 = np.where(s1 > s2, 1.0, np.where(s2 > s1, 0.0, 0.5))
    p2 = 1.0 - p1
    w1 = np.clip(guided_filter_2d(a, p1, r_w, eps_w), 0.0, 1.0)
    w2 = np.clip(guided_filter_2d(b, p2, r_w, eps_w), 0.0, 1.0)
    w_sum = w1 + w2
    with np.errstate(divide="ignore", invalid="ignore"):
        w1_norm = np.where(w_sum > EPS, w1 / w_sum, 0.5)
        w2_norm = np.where(w_sum > EPS, w2 / w_sum, 0.5)
    return w1_norm, w2_norm


class BaseSelectorWithGFRidgeDetail:
    """Hold GF-Ridge detail branch fixed and vary ONLY the base-layer selector."""

    def __init__(self, selector_name: str, model: dict, noise_floor: float = NOISE_FLOOR) -> None:
        self.selector_name = selector_name
        self.model = model
        self.noise_floor = float(noise_floor)

    def _gf_detail(self, pair: FusionPair) -> np.ndarray:
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        k1 = predict_linear(self.model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
        k2 = predict_linear(self.model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
        eps_a = (k1 * e1) ** 2
        eps_b = (k2 * e2) ** 2
        da = guided_denoise(pair.da, eps_a) if eps_a > 0.0 else pair.da
        db = guided_denoise(pair.db, eps_b) if eps_b > 0.0 else pair.db
        return _max_abs_detail(da, db)

    def _select_base(self, pair: FusionPair) -> np.ndarray:
        if self.selector_name == "ifs_alpha0":
            base, _ = pair.base_layer(FIXED_ALPHA)
            return base
        if self.selector_name == "local_energy":
            ea = uniform_filter(pair.ba ** 2, size=5, mode="reflect")
            eb = uniform_filter(pair.bb ** 2, size=5, mode="reflect")
            return np.where(ea > eb, pair.ba, np.where(eb > ea, pair.bb, 0.5 * (pair.ba + pair.bb)))
        if self.selector_name == "local_variance":
            ma = uniform_filter(pair.ba, size=5, mode="reflect")
            mb = uniform_filter(pair.bb, size=5, mode="reflect")
            va = np.maximum(uniform_filter(pair.ba ** 2, size=5, mode="reflect") - ma ** 2, 0.0)
            vb = np.maximum(uniform_filter(pair.bb ** 2, size=5, mode="reflect") - mb ** 2, 0.0)
            return np.where(va > vb, pair.ba, np.where(vb > va, pair.bb, 0.5 * (pair.ba + pair.bb)))
        if self.selector_name == "average":
            return 0.5 * (pair.ba + pair.bb)
        if self.selector_name == "max_abs":
            return _max_abs_detail(pair.ba, pair.bb)
        if self.selector_name == "gff_saliency_weighted":
            w1, w2 = gff_saliency_weights(pair.a, pair.b, r_w=45, eps_w=0.3)
            return w1 * pair.ba + w2 * pair.bb
        if self.selector_name == "gff_saliency_wta":
            w1, w2 = gff_saliency_weights(pair.a, pair.b, r_w=45, eps_w=0.3)
            return np.where(w1 > w2, pair.ba, np.where(w2 > w1, pair.bb, 0.5 * (pair.ba + pair.bb)))
        raise ValueError(self.selector_name)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        base = self._select_base(pair)
        det = self._gf_detail(pair)
        return np.clip(base + det, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Phase C: Denoise-then-fuse baselines and GFF (Li et al., 2013)
# ---------------------------------------------------------------------------
def _estimate_noise_mad(img: np.ndarray) -> float:
    hh = 0.5 * (img[:-1, :-1] - img[1:, :-1] - img[:-1, 1:] + img[1:, 1:])
    return _mad_noise(hh)


def bilateral_filter_exact(img: np.ndarray, radius: int = 4, sigma_s: float = 2.0, sigma_r: float = 0.10) -> np.ndarray:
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


def nlm_filter(img: np.ndarray, h_param: float = 0.03, patch: int = 5, search: int = 11) -> np.ndarray:
    half_p = patch // 2
    half_s = search // 2
    pad = half_p + half_s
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


class DenoiseThenPatelRunner:
    """Denoise inputs (optional gate matched to tau_n), then Patel baseline alpha=0.0."""

    def __init__(self, method: str, param: float = 1.0, gated: bool = False, noise_floor: float = NOISE_FLOOR) -> None:
        self.method = method
        self.param = float(param)
        self.gated = bool(gated)
        self.noise_floor = float(noise_floor)

    def _denoise_one(self, img: np.ndarray) -> np.ndarray:
        n_est = _estimate_noise_mad(img)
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
        raise ValueError(self.method)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        ad = np.clip(self._denoise_one(an), 0.0, 1.0)
        bd = np.clip(self._denoise_one(bn), 0.0, 1.0)
        return FusionPair(ad, bd).fuse(FIXED_ALPHA)


class GFFOriginalRunner:
    """Li et al. (2013) Image Fusion With Guided Filtering (exact documented settings).

    Settings: 31x31 box base/detail split, |Laplacian| + Gaussian(r=5, sigma=5)
    saliency, WTA map, guided filter refinement r1=45, eps1=0.3 (base) and
    r2=7, eps2=1e-6 (detail). Normalized [0, 1] inputs.
    """

    def __init__(self, avg_size: int = 31, r1: int = 45, eps1: float = 0.3, r2: int = 7, eps2: float = 1e-6) -> None:
        self.avg_size = avg_size
        self.r1 = r1
        self.eps1 = eps1
        self.r2 = r2
        self.eps2 = eps2

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        b1 = uniform_filter(an, size=self.avg_size, mode="reflect")
        b2 = uniform_filter(bn, size=self.avg_size, mode="reflect")
        d1, d2 = an - b1, bn - b2
        wb1, wb2 = gff_saliency_weights(an, bn, r_w=self.r1, eps_w=self.eps1)
        wd1, wd2 = gff_saliency_weights(an, bn, r_w=self.r2, eps_w=self.eps2)
        fused = (wb1 * b1 + wb2 * b2) + (wd1 * d1 + wd2 * d2)
        return np.clip(fused, 0.0, 1.0)


class GFFFixedEpsDetailRunner:
    """GFF saliency base + detail-branch self-guided denoising with fixed eps."""

    def __init__(self, eps_detail: float = 0.001, r1: int = 45, eps1: float = 0.3) -> None:
        self.eps_detail = float(eps_detail)
        self.r1 = r1
        self.eps1 = eps1

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        pair = FusionPair(an, bn)
        wb1, wb2 = gff_saliency_weights(an, bn, r_w=self.r1, eps_w=self.eps1)
        base = wb1 * pair.ba + wb2 * pair.bb
        da = guided_denoise(pair.da, self.eps_detail)
        db = guided_denoise(pair.db, self.eps_detail)
        return np.clip(base + _max_abs_detail(da, db), 0.0, 1.0)
