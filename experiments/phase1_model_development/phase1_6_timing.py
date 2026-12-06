"""Dedicated single-process, single-thread CPU latency benchmark for Phase 1.6.

Must be run in a clean, idle Python process with single-thread BLAS/OMP env
settings so results are unaffected by ProcessPoolExecutor churn.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fusion import FusionPair, _max_abs_detail, guided_denoise, modality_feature_vector, predict_linear
from phase1_common import (
    NOISE_FLOOR,
    BaseSelectorWithGFRidgeDetail,
    FixedKappaRunner,
    GFFOriginalRunner,
    LinearKappaRunner,
    gff_saliency_weights,
    iter_case_instances,
    load_benchmark,
)


def _bench(fn, *args, warmups: int = 20, repeats: int = 120) -> dict:
    gc.collect()
    times = []
    for i in range(warmups + repeats):
        t0 = time.perf_counter()
        _ = fn(*args)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmups:
            times.append(dt)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p10_ms": round(float(np.percentile(arr, 10)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "warmups": warmups,
        "repeats": repeats,
    }


def _select_base_only(selector_name: str, pair: FusionPair) -> np.ndarray:
    return BaseSelectorWithGFRidgeDetail(selector_name, {})._select_base(pair)


def run_timing_suite(models_json_path: Path | None = None, tiny: bool = False) -> dict:
    """Benchmark end-to-end and per-component CPU latency on canonical test pairs."""
    warmups = 3 if tiny else 20
    repeats = 15 if tiny else 120

    loaded_models = {}
    if models_json_path is not None and models_json_path.exists():
        loaded_models = json.loads(models_json_path.read_text(encoding="utf-8"))

    # Load BM3D reference timing from Phase 1.5 without recomputing BM3D
    p15_path = ROOT / "results" / "phase1" / "phase1_5_summary.json"
    p15 = json.loads(p15_path.read_text(encoding="utf-8")) if p15_path.exists() else {}

    out = {"warmups": warmups, "repeats": repeats, "datasets": {}}

    for ds in ("harvard", "brats"):
        spec = load_benchmark(ds)
        sample_case = spec.test_ids[0]
        _, _, _, _, _, _, _, an, bn = next(
            x for x in iter_case_instances(spec, sample_case) if x[0] == 0 and x[1] == 3 and x[3] == 0
        )

        ds_models = loaded_models.get(ds, {})
        ridge_ifs = ds_models.get("ridge_ifs_coarse") or {
            "columns": None,
            "noise_floor": NOISE_FLOOR,
            "feature_mean": [0.0] * 11,
            "feature_scale": [1.0] * 11,
            "intercept": 2.0,
            "coefficients": [0.1] * 11,
            "clip": [0.0, 4.0],
        }
        best_base = ds_models.get("dev_selected_base", "local_variance")
        ridge_best = ds_models.get("ridge_new_candidate", ridge_ifs)
        ridge_gff_w = ds_models.get("ridge_gff_weighted", ridge_ifs)

        runners = [
            ("Patel_tuned_fixed (alpha=0)", FixedKappaRunner(0.0, 1.0)),
            ("GF-Ridge (IFS + 11feat Ridge)", LinearKappaRunner(ridge_ifs)),
            (f"New_Candidate ({best_base} + ext Ridge)", BaseSelectorWithGFRidgeDetail(best_base, ridge_best)),
            ("GFF_adaptive_eps", BaseSelectorWithGFRidgeDetail("gff_saliency_weighted", ridge_gff_w)),
            ("GFF_original (Li 2013)", GFFOriginalRunner()),
        ]

        e2e = {}
        for label, runner in runners:
            stats = _bench(runner, an, bn, warmups=warmups, repeats=repeats)
            stats["shape"] = f"{an.shape[0]}x{an.shape[1]}"
            stats["sample_case"] = sample_case
            e2e[label] = stats

        # Append BM3D reference latency recorded in Phase 1.5 (not recomputed)
        if ds in p15.get("datasets", {}):
            bm_row = next((r for r in p15["datasets"][ds]["C"] if r["method"] == "BM3D_blind+Patel"), None)
            if bm_row:
                e2e["BM3D_blind+Patel (Phase 1.5 ref)"] = {
                    "mean_ms": bm_row["median_ms"],
                    "std_ms": 0.0,
                    "median_ms": bm_row["median_ms"],
                    "p10_ms": bm_row["median_ms"],
                    "p90_ms": bm_row["median_ms"],
                    "warmups": 1,
                    "repeats": 5,
                    "shape": f"{an.shape[0]}x{an.shape[1]}",
                    "sample_case": sample_case,
                }

        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        v1 = modality_feature_vector(f1, f2)
        v2 = modality_feature_vector(f2, f1)
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)
        k1 = predict_linear(ridge_best, v1) if e1 > 0.0 else 0.0
        k2 = predict_linear(ridge_best, v2) if e2 > 0.0 else 0.0
        eps_a, eps_b = (k1 * e1) ** 2, (k2 * e2) ** 2
        base_ifs = _select_base_only("ifs_alpha0", pair)

        def _ridge_pred_both(m, fa, fb):
            x1 = modality_feature_vector(fa, fb)
            x2 = modality_feature_vector(fb, fa)
            return predict_linear(m, x1), predict_linear(m, x2)

        def _detail_guided_fuse(p, bs, ea, eb):
            da = guided_denoise(p.da, ea) if ea > 0.0 else p.da
            db = guided_denoise(p.db, eb) if eb > 0.0 else p.db
            return np.clip(bs + _max_abs_detail(da, db), 0.0, 1.0)

        components = {
            "1_gaussian_decomp": _bench(FusionPair, an, bn, warmups=warmups, repeats=repeats),
            "2_fast_features": _bench(pair.fast_features, warmups=warmups, repeats=repeats),
            "3_ridge_predict_2mod": _bench(_ridge_pred_both, ridge_best, f1, f2, warmups=warmups, repeats=repeats),
            "4a_base_ifs_alpha0": _bench(_select_base_only, "ifs_alpha0", pair, warmups=warmups, repeats=repeats),
            f"4b_base_{best_base}": _bench(_select_base_only, best_base, pair, warmups=warmups, repeats=repeats),
            "4c_base_gff_saliency_weighted": _bench(gff_saliency_weights, an, bn, 45, 0.3, warmups=warmups, repeats=repeats),
            "5_guided_detail_and_fuse": _bench(_detail_guided_fuse, pair, base_ifs, eps_a, eps_b, warmups=warmups, repeats=repeats),
        }

        out["datasets"][ds] = {
            "shape": f"{an.shape[0]}x{an.shape[1]}",
            "sample_case": sample_case,
            "end_to_end": e2e,
            "components": components,
        }
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--models-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()

    res = run_timing_suite(args.models_json, tiny=args.tiny)
    txt = json.dumps(res, indent=2)
    if args.out_json:
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)
