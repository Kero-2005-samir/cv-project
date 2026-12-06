"""Fixed-protocol evaluation and Guided Filter Ridge detail-denoising pipeline.

Grid search is used ONLY offline to obtain development labels and separately
as a post-hoc test oracle diagnostic. The test oracle is never fitted.
"""

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from fusion import (
    ALPHAS,
    EdgeMetric,
    FusionPair,
    _max_abs_detail,
    corrupt,
    features,
    fusion,
    guided_denoise,
    guided_filter_fusion,
    modality_feature_vector,
    nmi,
    predict_linear,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

CONDITIONS = [
    ("clean", 0.0, 0.0),
    ("both_2pct", 0.02, 0.02),
    ("both_5pct", 0.05, 0.05),
    ("both_10pct", 0.10, 0.10),
    ("CT_high", 0.10, 0.02),
    ("MRI_high", 0.02, 0.10),
]
METHODS = [
    "paper_alpha2",
    "tuned_fixed",
    "contrast_linear",
    "noise_contrast_linear",
    "guided_filter_ridge",
]
KS_2D = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
NOISE_FLOOR = 0.015


def instances(case_ids: list[str], uid_map: dict[str, int]):
    """Yield deterministic clean/corrupted CT/MRI pair instances for the given case IDs."""
    for case_id in sorted(case_ids):
        pairset = np.load(ROOT / "data" / f"{case_id}.npz")["pairs"]
        case_uid = int(uid_map[case_id])

        for slice_idx, (a, b) in enumerate(pairset):
            for cond_idx, (condition, noise_a, noise_b) in enumerate(CONDITIONS):
                repeats = 1 if cond_idx == 0 else 2
                for rep in range(repeats):
                    seed = 20261113 + case_uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                    rng = np.random.default_rng(seed)
                    an = corrupt(a, noise_a, rng)
                    bn = corrupt(b, noise_b, rng)
                    info = {
                        "case_id": case_id,
                        "slice_index": slice_idx,
                        "condition": condition,
                        "rep": rep,
                        "seed": seed,
                    }
                    yield info, a, b, an, bn


def _standardize_design(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize feature matrix and prepend an intercept column."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    return design, mean, scale


def fit_ols(x: np.ndarray, y: np.ndarray, cols: list[int]) -> dict:
    """Fit closed-form OLS linear regression on selected feature columns."""
    x_sub = np.asarray(x, dtype=np.float64)[:, cols]
    design, mean, scale = _standardize_design(x_sub)
    coef, _, rank, _ = np.linalg.lstsq(design, np.asarray(y, dtype=np.float64), rcond=None)
    return {
        "type": "Ordinary Least Squares Linear Regression; closed-form least squares",
        "columns": cols,
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "intercept": float(coef[0]),
        "coefficients": coef[1:].tolist(),
        "rank": int(rank),
        "clip": [0.0, 2.5],
    }


def fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    l2: float = 0.5,
    clip: tuple[float, float] = (0.0, 4.0),
    noise_floor: float = NOISE_FLOOR,
) -> dict:
    """Fit closed-form Ridge regression without penalizing the intercept."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    design, mean, scale = _standardize_design(x_arr)

    reg = np.eye(design.shape[1]) * l2
    reg[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ y_arr)
    return {
        "type": "Ridge Linear Regression (closed-form); per-modality excess-noise Guided Filter regularization multiplier",
        "l2": float(l2),
        "noise_floor": float(noise_floor),
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "intercept": float(coef[0]),
        "coefficients": coef[1:].tolist(),
        "clip": list(clip),
    }


def predict(model: dict, x: np.ndarray) -> float:
    """Predict scalar parameter from a fitted linear model."""
    return predict_linear(model, x)


def save_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of uniform dictionaries to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: np.ndarray | list[float]) -> list[float]:
    """Compute 95% case-level bootstrap confidence interval (10,000 resamples)."""
    rng = np.random.default_rng(771)
    arr = np.asarray(values)
    means = np.mean(rng.choice(arr, (10000, len(arr)), replace=True), axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def regression_metrics(model: dict, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R^2 for a fitted regression model."""
    preds = np.array([predict_linear(model, xi) for xi in x])
    residuals = preds - y
    mse = float(np.mean(residuals ** 2))
    denom = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum(residuals ** 2) / denom) if denom > 0.0 else 0.0
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residuals))),
        "r2": r2,
    }


def collect_development_alpha_labels(dev_ids: list[str], uid_map: dict[str, int]):
    """Generate offline alpha argmax labels and sensitivity traces on development data."""
    dev_rows, features_list, targets, score_grid, sensitivity = [], [], [], [], []
    for idx, (info, a, b, an, bn) in enumerate(instances(dev_ids, uid_map)):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        scores = np.array([metric(pair.fuse(alpha)) for alpha in ALPHAS])

        candidates = np.flatnonzero(scores >= scores.max() - 1e-10)
        best = candidates[np.argmin(np.abs(ALPHAS[candidates] - 2.0))]

        feat = features(an, bn)
        features_list.append(feat)
        targets.append(ALPHAS[best])
        score_grid.append(scores)
        dev_rows.append(
            {
                **info,
                **dict(zip(["noise_CT", "noise_MRI", "contrast_CT", "contrast_MRI"], feat)),
                "target_alpha": ALPHAS[best],
                "oracle_qabf": scores[best],
                "alpha_sensitivity": float(np.ptp(scores)),
            }
        )
        for alpha, score in zip(ALPHAS, scores):
            sensitivity.append({**info, "split": "development", "alpha": alpha, "qabf": score})
        if (idx + 1) % 110 == 0:
            print("Development alpha pass", idx + 1, flush=True)

    return dev_rows, np.asarray(features_list), np.asarray(targets), np.asarray(score_grid), sensitivity


def collect_development_guided_labels(dev_ids: list[str], uid_map: dict[str, int], fixed_alpha: float):
    """Generate offline per-modality Guided Filter kappa labels on development data."""
    x_mod, y_kappa = [], []
    for idx, (_, a, b, an, bn) in enumerate(instances(dev_ids, uid_map)):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        base, _ = pair.base_layer(fixed_alpha)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)

        # Precompute denoised detail candidates per modality (5+5 filter calls instead of 25+25).
        da_grid = [guided_denoise(pair.da, (k1 * e1) ** 2) if e1 > 0.0 and k1 > 0.0 else pair.da for k1 in KS_2D]
        db_grid = [guided_denoise(pair.db, (k2 * e2) ** 2) if e2 > 0.0 and k2 > 0.0 else pair.db for k2 in KS_2D]

        best_q, best_k1, best_k2 = -1.0, 0.0, 0.0
        for k1, da_c in zip(KS_2D, da_grid):
            for k2, db_c in zip(KS_2D, db_grid):
                fused = np.clip(base + _max_abs_detail(da_c, db_c), 0.0, 1.0)
                q = metric(fused)
                if q > best_q + 1e-12:
                    best_q, best_k1, best_k2 = q, float(k1), float(k2)
                if e2 == 0.0:
                    break
            if e1 == 0.0:
                break

        x_mod.append(modality_feature_vector(f1, f2))
        y_kappa.append(best_k1)
        x_mod.append(modality_feature_vector(f2, f1))
        y_kappa.append(best_k2)
        if (idx + 1) % 110 == 0:
            print("Development guided-filter pass", idx + 1, flush=True)

    return np.asarray(x_mod), np.asarray(y_kappa)


def evaluate_test_set(test_ids: list[str], uid_map: dict[str, int], models: dict, fixed_alpha: float, sensitivity: list[dict]):
    """Evaluate all frozen methods and post-hoc oracle diagnostic on held-out test cases."""
    rows, oracle = [], []
    example_case = sorted(test_ids)[0]

    for idx, (info, a, b, an, bn) in enumerate(instances(test_ids, uid_map)):
        feat = features(an, bn)
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        alpha_for = {
            "paper_alpha2": 2.0,
            "tuned_fixed": fixed_alpha,
            "contrast_linear": predict(models["contrast_linear"], feat),
            "noise_contrast_linear": predict(models["noise_contrast_linear"], feat),
        }

        base, sel_base = pair.fuse(fixed_alpha, return_selection=True)
        outputs = {}
        for method, alpha in alpha_for.items():
            fused, selection = pair.fuse(alpha, return_selection=True)
            outputs[method] = fused
            rows.append(
                {
                    **info,
                    "method": method,
                    "alpha": alpha,
                    "kappa_ct": 0.0,
                    "kappa_mri": 0.0,
                    "qabf": metric(fused),
                    "mean_intensity_nmi": 0.5 * (nmi(a, fused) + nmi(b, fused)),
                    "changed_selection_fraction": float(np.mean(selection != sel_base)),
                    "mae_to_tuned_fixed": float(np.mean(np.abs(fused - base))),
                }
            )

        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)
        k1 = predict_linear(models["guided_filter_ridge"], modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
        k2 = predict_linear(models["guided_filter_ridge"], modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0

        fused_gf, sel_gf = pair.fuse(fixed_alpha, return_selection=True, eps_a=(k1 * e1) ** 2, eps_b=(k2 * e2) ** 2)
        outputs["guided_filter_ridge"] = fused_gf
        rows.append(
            {
                **info,
                "method": "guided_filter_ridge",
                "alpha": fixed_alpha,
                "kappa_ct": k1,
                "kappa_mri": k2,
                "qabf": metric(fused_gf),
                "mean_intensity_nmi": 0.5 * (nmi(a, fused_gf) + nmi(b, fused_gf)),
                "changed_selection_fraction": float(np.mean(sel_gf != sel_base)),
                "mae_to_tuned_fixed": float(np.mean(np.abs(fused_gf - base))),
            }
        )

        # Post-hoc upper bound: not a deployable comparator and never used in fitting.
        scores = np.array([metric(pair.fuse(alpha)) for alpha in ALPHAS])
        best_idx = int(np.argmax(scores))
        oracle.append(
            {
                **info,
                "oracle_alpha": float(ALPHAS[best_idx]),
                "oracle_qabf": float(scores[best_idx]),
                "alpha_sensitivity": float(np.ptp(scores)),
            }
        )
        for alpha, score in zip(ALPHAS, scores):
            sensitivity.append({**info, "split": "test", "alpha": alpha, "qabf": score})

        is_example = (
            info["case_id"] == example_case
            and info["slice_index"] == 0
            and info["rep"] == 0
            and info["condition"] in ("clean", "both_10pct", "CT_high")
        )
        if is_example:
            np.savez_compressed(
                OUT / f"example_{info['condition']}.npz",
                a=a,
                b=b,
                an=an,
                bn=bn,
                **outputs,
                alpha=np.array([alpha_for.get(m, fixed_alpha) for m in METHODS]),
                kappa=np.array([k1, k2]),
                case_id=np.array(example_case),
            )

        if (idx + 1) % 55 == 0:
            print("Test instances", idx + 1, flush=True)

    return rows, oracle, example_case


def summarize_results(rows: list[dict], oracle: list[dict], test_ids: list[str]):
    """Aggregate equal-condition, equal-case test metrics and per-condition means."""
    sorted_ids = sorted(test_ids)
    case_scores = {}
    for method in METHODS:
        case_scores[method] = [
            float(
                np.mean(
                    [
                        np.mean([r["qabf"] for r in rows if r["case_id"] == cid and r["method"] == method and r["condition"] == cond[0]])
                        for cond in CONDITIONS
                    ]
                )
            )
            for cid in sorted_ids
        ]

    baseline = np.array(case_scores["tuned_fixed"])
    summary = {}
    for method in METHODS:
        vals = np.array(case_scores[method])
        delta = vals - baseline
        mean_nmi = float(np.mean([r["mean_intensity_nmi"] for r in rows if r["method"] == method]))
        summary[method] = {
            "qabf": float(vals.mean()),
            "nmi": mean_nmi,
            "delta_vs_tuned_fixed": float(delta.mean()),
            "relative_percent": float(100.0 * delta.mean() / baseline.mean()),
            "delta_95pct_case_bootstrap": bootstrap_ci(delta),
            "cases_better": int(np.sum(delta > 1e-10)),
            "cases_worse": int(np.sum(delta < -1e-10)),
        }

    cond_summary = []
    for condition, _, _ in CONDITIONS:
        for method in METHODS:
            chosen = [r for r in rows if r["method"] == method and r["condition"] == condition]
            cond_summary.append(
                {
                    "condition": condition,
                    "method": method,
                    "qabf": float(np.mean([r["qabf"] for r in chosen])),
                    "nmi": float(np.mean([r["mean_intensity_nmi"] for r in chosen])),
                    "mean_alpha": float(np.mean([r["alpha"] for r in chosen])),
                }
            )

    upper = [
        float(
            np.mean(
                [
                    np.mean([r["oracle_qabf"] for r in oracle if r["case_id"] == cid and r["condition"] == cond[0]])
                    for cond in CONDITIONS
                ]
            )
        )
        for cid in sorted_ids
    ]
    return case_scores, summary, cond_summary, float(np.mean(upper)), float(np.mean(upper) - baseline.mean())


def benchmark_timing(models: dict, fixed_alpha: float) -> tuple[dict, str]:
    """Measure CPU latency across 30 runs (after 5 warmups) on a representative noisy pair."""
    example = np.load(OUT / "example_both_10pct.npz")
    an, bn = example["an"], example["bn"]
    shape_str = f"{an.shape[0]}x{an.shape[1]}"
    timing = {}

    for method in METHODS:
        durations = []
        for step in range(35):
            t0 = time.perf_counter()
            if method == "guided_filter_ridge":
                guided_filter_fusion(an, bn, models["guided_filter_ridge"], alpha=fixed_alpha)
            elif method in models:
                alpha = predict(models[method], features(an, bn))
                fusion(an, bn, alpha)
            else:
                alpha = 2.0 if method == "paper_alpha2" else fixed_alpha
                fusion(an, bn, alpha)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if step >= 5:
                durations.append(elapsed_ms)

        timing[method] = {
            "median_ms": float(np.median(durations)),
            "p10_ms": float(np.percentile(durations, 10)),
            "p90_ms": float(np.percentile(durations, 90)),
            "repeats": 30,
        }
    return timing, shape_str


def main() -> None:
    split = json.loads((ROOT / "data/split.json").read_text(encoding="utf-8"))
    uid_map = split["case_uid"]
    assert not set(split["development"]) & set(split["test"])
    start = time.perf_counter()

    dev_rows, x_arr, ys_arr, grid, sensitivity = collect_development_alpha_labels(split["development"], uid_map)
    fixed_alpha = float(ALPHAS[np.argmax(grid.mean(axis=0))])
    x_mod_arr, y_k_arr = collect_development_guided_labels(split["development"], uid_map, fixed_alpha)

    models = {
        "contrast_linear": fit_ols(x_arr, ys_arr, [2, 3]),
        "noise_contrast_linear": fit_ols(x_arr, ys_arr, [0, 1, 2, 3]),
        "guided_filter_ridge": fit_ridge(x_mod_arr, y_k_arr, l2=0.5, clip=(0.0, 4.0), noise_floor=NOISE_FLOOR),
    }
    reg_stats = {
        "contrast_linear": regression_metrics(models["contrast_linear"], x_arr, ys_arr),
        "noise_contrast_linear": regression_metrics(models["noise_contrast_linear"], x_arr, ys_arr),
        "guided_filter_ridge": regression_metrics(models["guided_filter_ridge"], x_mod_arr, y_k_arr),
    }
    model_doc = {
        "feature_names": ["noise_CT", "noise_MRI", "contrast_CT", "contrast_MRI"],
        "guided_feature_names": [
            "ni", "nj", "ci", "cj", "di", "dj",
            "ni^2", "ni*ci", "ci/(ni+1e-3)", "log1p(100*ni)", "ni-nj",
        ],
        "fixed_alpha": fixed_alpha,
        "models": models,
        "development_regression_stats": reg_stats,
        "development_cases": split["development"],
        "target": "Argmax of clean-reference Q_AB/F over alpha grid (OLS) or per-modality Guided Filter kappa grid (guided_filter_ridge) on Train development only",
        "alpha_grid": ALPHAS.tolist(),
        "kappa_grid": KS_2D.tolist(),
    }
    (OUT / "models.json").write_text(json.dumps(model_doc, indent=2), encoding="utf-8")
    save_csv(OUT / "development_labels.csv", dev_rows)

    rows, oracle, example_case = evaluate_test_set(split["test"], uid_map, models, fixed_alpha, sensitivity)
    save_csv(OUT / "test_results.csv", rows)
    save_csv(OUT / "test_oracle_diagnostic.csv", oracle)
    save_csv(OUT / "sensitivity.csv", sensitivity)

    case_scores, summary, cond_summary, oracle_qabf, oracle_gain = summarize_results(rows, oracle, split["test"])
    save_csv(OUT / "condition_summary.csv", cond_summary)
    timing, example_shape = benchmark_timing(models, fixed_alpha)

    n_dev = len(split["development"])
    n_test = len(split["test"])
    result = {
        "dataset": "Medical-image-fusion-dataset-master (CT + MRI)",
        "protocol": f"{n_dev + n_test} CT/MRI pairs; {n_dev} Train (development) / {n_test} Test; 6 equally weighted noise conditions; 2 noise draws (clean once)",
        "n_development_cases": n_dev,
        "n_test_cases": n_test,
        "conditions": [c[0] for c in CONDITIONS],
        "example_case": example_case,
        "example_shape": example_shape,
        "summary": summary,
        "case_scores": case_scores,
        "timing": timing,
        "development_regression_stats": reg_stats,
        "test_oracle_qabf": oracle_qabf,
        "test_oracle_gain_vs_fixed": oracle_gain,
        "development_mean_scores": dict(zip(map(str, ALPHAS), grid.mean(axis=0).tolist())),
        "fixed_alpha": fixed_alpha,
        "n_development_instances": len(dev_rows),
        "n_test_instances": len(oracle),
        "n_test_method_outputs": len(rows),
        "elapsed_seconds": time.perf_counter() - start,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
