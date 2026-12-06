"""Evaluate three fast classical denoise-then-fuse baselines (Gaussian 3x3, Median 3x3, Wiener 5x5 + GFF).

Runs on external cohorts IXI (n=35) and CT-MRI (n=35) using exact frozen
SEED_BASE_EXTERNAL noise seeds and FastPairMetricCache clean-reference metrics,
plus single-thread 256x256 CPU latency benchmarking.

Outputs written to results/paper_assets/extra_denoisers/:
  - patient_overall_scores.csv
  - patient_clean_scores.csv
  - summary_overall_and_clean.csv
  - runtime_extra_denoisers.csv
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import wiener

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
CLEAN_EXP_DIR = REPO_ROOT / "experiments" / "clean_gate_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, CLEAN_EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from noise_estimators import CleanGateConfig, CleanGateSoftRunner
from src.baselines.gff import GFFOriginalRunner
from src.evaluation.runtime_benchmark import bench_callable

_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_EXTERNAL = _ns_mod.SEED_BASE_EXTERNAL
corrupt_modality = _ns_mod.corrupt_modality
get_external_noise_conditions = _ns_mod.get_external_noise_conditions

METRICS: tuple[str, ...] = ("qabf", "ssim", "ms_ssim", "vif", "nmi")


def denoise_gaussian_3x3(x: np.ndarray) -> np.ndarray:
    """Fast 3x3 Gaussian filter (sigma=1.0, truncate=1.0 -> radius 1 / 3x3 support)."""
    return np.clip(gaussian_filter(x, 1.0, truncate=1.0), 0.0, 1.0)


def denoise_median_3x3(x: np.ndarray) -> np.ndarray:
    """Fast 3x3 reflection-padded median filter."""
    return np.clip(median_filter(x, size=3, mode="reflect"), 0.0, 1.0)


def denoise_wiener_5x5(x: np.ndarray) -> np.ndarray:
    """Adaptive 5x5 Wiener filter with flat-patch zero-variance NaN fallback to x."""
    with np.errstate(divide="ignore", invalid="ignore"):
        w = wiener(x, (5, 5))
    w = np.where(np.isfinite(w), w, x)
    return np.clip(w, 0.0, 1.0)


class ExtraDenoiseGFFRunner:
    """Ungated pre-denoiser + exact Li et al. (2013) GFF fusion."""

    def __init__(self, method_key: str) -> None:
        self.method_key = method_key
        if method_key == "Gaussian_3x3_GFF":
            self._fn = denoise_gaussian_3x3
        elif method_key == "Median_3x3_GFF":
            self._fn = denoise_median_3x3
        elif method_key == "Wiener_5x5_GFF":
            self._fn = denoise_wiener_5x5
        else:
            raise ValueError(f"Unknown method_key: {method_key}")
        self._gff = GFFOriginalRunner()

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        return self._gff(self._fn(an), self._fn(bn))


METHOD_SPECS: list[tuple[str, str]] = [
    ("Gaussian_3x3_GFF", "Gaussian 3x3 + GFF"),
    ("Median_3x3_GFF", "Median 3x3 + GFF"),
    ("Wiener_5x5_GFF", "Wiener 5x5 + GFF"),
]


def _worker_case(task: tuple[str, str, int, str]) -> list[dict[str, Any]]:
    dataset_key, case_id, uid, npz_path_str = task
    pairs = np.load(npz_path_str, allow_pickle=False)["pairs"]
    conditions = get_external_noise_conditions(dataset_key)
    ds_offset = 1_000_000 if dataset_key == "ct_mri" else 0
    runners = {mkey: ExtraDenoiseGFFRunner(mkey) for mkey, _ in METHOD_SPECS}

    rows: list[dict[str, Any]] = []
    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        mcache = FastPairMetricCache(a, b)

        for cond_idx, cond in enumerate(conditions):
            seed = SEED_BASE_EXTERNAL + ds_offset + uid * 1000 + slice_idx * 50 + cond_idx
            rng = np.random.default_rng(seed)
            an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
            bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)

            for mkey, _ in METHOD_SPECS:
                fused = runners[mkey](an, bn)
                scores = mcache.eval_subset(fused, include_ms_ssim=True, include_nmi=True)
                rows.append(
                    {
                        "dataset": dataset_key,
                        "case_id": case_id,
                        "slice_idx": int(slice_idx),
                        "condition": cond["name"],
                        "is_clean": bool(cond["name"] == "clean"),
                        "method": mkey,
                        **{mk: float(scores[mk]) for mk in METRICS},
                    }
                )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    data_root = REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project"
    out_dir = REPO_ROOT / "results" / "paper_assets" / "extra_denoisers"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, int, str]] = []
    for ds in ("ixi", "ct_mri"):
        manifest = json.loads((REPO_ROOT / "data" / "manifests" / f"{ds}_manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["included"]:
            cid = entry["case_id"]
            uid = int(entry["uid"])
            npz_path = data_root / "fuzzy_fusion_phase2" / "preprocessed" / ds / f"{cid}.npz"
            tasks.append((ds, cid, uid, str(npz_path)))

    print(f"Evaluating 3 extra denoisers across {len(tasks)} external cases on {min(6, os.cpu_count() or 1)} workers...", flush=True)
    all_rows: list[dict[str, Any]] = []
    max_workers = min(6, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res_rows in pool.map(_worker_case, tasks):
            all_rows.extend(res_rows)

    df = pd.DataFrame(all_rows)

    # Aggregate patient-level overall & clean scores
    ov_df = (
        df.groupby(["dataset", "case_id", "method"], as_index=False)[list(METRICS)]
        .mean()
        .sort_values(["dataset", "method", "case_id"])
    )
    cl_df = (
        df[df["is_clean"]]
        .groupby(["dataset", "case_id", "method"], as_index=False)[list(METRICS)]
        .mean()
        .sort_values(["dataset", "method", "case_id"])
    )
    ov_df.to_csv(out_dir / "patient_overall_scores.csv", index=False)
    cl_df.to_csv(out_dir / "patient_clean_scores.csv", index=False)

    # Summary table (mean across patients)
    sum_rows = []
    label_map = dict(METHOD_SPECS)
    for regime, rdf in (("overall", ov_df), ("clean", cl_df)):
        for ds in ("ixi", "ct_mri"):
            sub = rdf[rdf["dataset"] == ds]
            for mkey, _ in METHOD_SPECS:
                s = sub[sub["method"] == mkey]
                assert len(s) == 35
                sum_rows.append(
                    {
                        "regime": regime,
                        "dataset": ds,
                        "method_key": mkey,
                        "display_name": label_map[mkey],
                        "n_subjects": len(s),
                        **{mk: float(s[mk].mean()) for mk in METRICS},
                        **{f"{mk}_std": float(s[mk].std(ddof=1)) for mk in METRICS},
                    }
                )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_dir / "summary_overall_and_clean.csv", index=False)

    # Single-thread 256x256 CPU runtime benchmark (matching bench_callable protocol)
    sample_npz = data_root / "fuzzy_fusion_phase2" / "preprocessed" / "ixi" / "IXI002.npz"
    sample_pairs = np.load(sample_npz, allow_pickle=False)["pairs"]
    a0 = np.asarray(sample_pairs[1, 0], dtype=np.float64)
    b0 = np.asarray(sample_pairs[1, 1], dtype=np.float64)
    rng = np.random.default_rng(12345)
    an0 = corrupt_modality(a0, "rician", 0.10, rng)
    bn0 = corrupt_modality(b0, "rician", 0.02, rng)

    gate_cfg = CleanGateConfig(name="N2_q25_tau0.015", estimator="N2", q=25.0, tau=0.015)
    bench_targets = [
        ("Gaussian_3x3_GFF", "Gaussian 3x3 + GFF", ExtraDenoiseGFFRunner("Gaussian_3x3_GFF")),
        ("Median_3x3_GFF", "Median 3x3 + GFF", ExtraDenoiseGFFRunner("Median_3x3_GFF")),
        ("Wiener_5x5_GFF", "Wiener 5x5 + GFF", ExtraDenoiseGFFRunner("Wiener_5x5_GFF")),
        ("GFF_original", "GFF (reference check)", GFFOriginalRunner()),
        ("A4_Soft_NewGate", "NA-SGF (reference check)", CleanGateSoftRunner.from_domain_params("brats", "A4", gate_cfg)),
    ]
    timing_rows = []
    for mkey, disp, runner in bench_targets:
        res = bench_callable(runner, an0, bn0, warmups=20, repeats=120)
        timing_rows.append(
            {
                "method_key": mkey,
                "display_name": disp,
                "hardware": "CPU (1-thread)",
                "fps": float(1000.0 / res["mean_ms"]),
                **res,
            }
        )
    tdf = pd.DataFrame(timing_rows)
    tdf.to_csv(out_dir / "runtime_extra_denoisers.csv", index=False)

    elapsed = time.perf_counter() - t0
    print(f"Completed in {elapsed:.1f}s -> {out_dir}", flush=True)
    print("\n--- Summary Metrics ---")
    print(sum_df[["regime", "dataset", "display_name", *METRICS]].to_string(index=False))
    print("\n--- Single-Thread 256x256 CPU Runtime ---")
    print(tdf[["display_name", "mean_ms", "median_ms", "fps"]].to_string(index=False))


if __name__ == "__main__":
    main()
