"""Step 1 & 2: Synthetic calibration check + dev-only clean-gate selection.

Evaluates N0, N1 (q in {15, 25, 35}), and N2 (q in {15, 25, 35}) across tau
thresholds on:
  - Synthetic 2%, 5%, 10% Gaussian noise calibration (flat & textured images)
  - 50 Harvard dev pairs and 12 BraTS dev subjects using A4-Soft (S2_r2_eps1e-3)

NEVER touches disjoint BraTS test, IXI, or external CT-MRI.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from noise_estimators import (
    FROZEN_SOFT_BASE_CFG,
    CleanGateConfig,
    estimate_noise_single,
    extract_features_with_estimator,
    gate_candidate_grid,
)
from soft_base import compute_b2_scores, compute_base_weights_from_scores
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.ridge_regression import FROZEN_PHASE1_9_CONFIG

_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_INTERNAL = _ns_mod.SEED_BASE_INTERNAL
corrupt_rician = _ns_mod.corrupt_rician
corrupt_gaussian = _ns_mod.corrupt_gaussian

HARVARD_CONDITIONS = [
    ("clean", 0.0, 0.0, None),
    ("both_2pct", 0.02, 0.02, None),
    ("both_5pct", 0.05, 0.05, None),
    ("both_10pct", 0.10, 0.10, None),
    ("CT_high", 0.10, 0.02, "A"),
    ("MRI_high", 0.02, 0.10, "B"),
]

BRATS_CONDITIONS = [
    ("clean", 0.0, 0.0, None),
    ("both_2pct", 0.02, 0.02, None),
    ("both_5pct", 0.05, 0.05, None),
    ("both_10pct", 0.10, 0.10, None),
    ("T1_high", 0.10, 0.02, "A"),
    ("T2_high", 0.02, 0.10, "B"),
]


def run_synthetic_calibration_check() -> pd.DataFrame:
    """Verify N0, N1, N2 calibration on synthetic 2%, 5%, 10% Gaussian noise."""
    rng = np.random.default_rng(20261206)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float64)
    flat = np.full((256, 256), 0.5, dtype=np.float64)
    # Multi-frequency smooth + cortical-like texture phantom inside circular brain mask
    r2 = ((xx - 128.0) / 96.0) ** 2 + ((yy - 128.0) / 110.0) ** 2
    brain_mask = (r2 < 1.0).astype(np.float64)
    textured = brain_mask * np.clip(
        0.45 + 0.18 * np.sin(xx / 4.5) * np.cos(yy / 4.0) + 0.12 * np.cos(xx / 18.0 + yy / 15.0),
        0.10,
        0.90,
    )

    rows = []
    for img_name, base_img in (("flat_0.5", flat), ("textured_phantom", textured)):
        for sigma in (0.0, 0.02, 0.05, 0.10):
            noisy = corrupt_gaussian(base_img, sigma, rng) if sigma > 0 else base_img.copy()
            pair = FusionPair(noisy, noisy)
            for est, qs in (("N0", (100,)), ("N1", (15, 25, 35)), ("N2", (15, 25, 35))):
                for q in qs:
                    n_est = estimate_noise_single(pair.a, pair.ba, est, q=float(q))
                    rows.append(
                        {
                            "phantom": img_name,
                            "true_sigma": sigma,
                            "estimator": est,
                            "q": int(q),
                            "estimated_sigma": n_est,
                            "abs_error": abs(n_est - sigma),
                        }
                    )
    df = pd.DataFrame(rows)
    return df


def _eval_dev_case_worker(payload: tuple) -> dict[str, list[dict[str, Any]]]:
    domain, npz_path, case_id, uid, conditions, gate_cfgs = payload
    p = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]
    pairs = np.load(npz_path, allow_pickle=False)["pairs"]

    est_pairs = sorted({(c.estimator, c.q) for c in gate_cfgs})
    metric_rows: list[dict[str, Any]] = []
    proxy_rows: list[dict[str, Any]] = []

    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        mcache = FastPairMetricCache(a, b)

        for cond_idx, (cname, na, nb, _) in enumerate(conditions):
            repeats = 1 if cond_idx == 0 else 2
            for rep in range(repeats):
                seed = SEED_BASE_INTERNAL + uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                rng = np.random.default_rng(seed)
                an = corrupt_rician(a, na, rng)
                bn = corrupt_rician(b, nb, rng)

                pair = FusionPair(an, bn)
                feats_by_est: dict[tuple[str, float], tuple] = {}
                for est, q in est_pairs:
                    feats = extract_features_with_estimator(pair, est, q=q)
                    feats_by_est[(est, q)] = feats
                    proxy_rows.append(
                        {
                            "domain": domain,
                            "case_id": case_id,
                            "slice_index": slice_idx,
                            "condition": cname,
                            "repeat": rep,
                            "estimator": est,
                            "q": q,
                            "true_sigma_a": na,
                            "true_sigma_b": nb,
                            "n_est_a": float(feats[0][0]),
                            "n_est_b": float(feats[1][0]),
                        }
                    )

                # Cache fused metrics by exact (e1, e2) so zero-excess configs share computation
                eval_cache: dict[tuple[float, float], dict[str, float]] = {}
                for gcfg in gate_cfgs:
                    f1, f2 = feats_by_est[(gcfg.estimator, gcfg.q)]
                    e1 = max(0.0, float(f1[0]) - gcfg.tau)
                    e2 = max(0.0, float(f2[0]) - gcfg.tau)
                    ekey = (round(e1, 12), round(e2, 12))
                    if ekey not in eval_cache:
                        s1, s2 = compute_b2_scores(
                            pair.ba,
                            pair.bb,
                            (f1, f2),
                            gamma=p["gamma"],
                            tau_n=gcfg.tau,
                            base_win=p["base_win"],
                        )
                        base, _ = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, FROZEN_SOFT_BASE_CFG)
                        det, _, _ = compute_ablation_detail(
                            pair,
                            "guided_gated",
                            kappa=p["kappa"],
                            tau_n=gcfg.tau,
                            gf_win=p["gf_win"],
                            features=(f1, f2),
                        )
                        fused = np.clip(base + det, 0.0, 1.0)
                        eval_cache[ekey] = mcache.eval_subset(fused, include_ms_ssim=True, include_nmi=True)

                    scores = eval_cache[ekey]
                    metric_rows.append(
                        {
                            "domain": domain,
                            "case_id": case_id,
                            "slice_index": slice_idx,
                            "condition": cname,
                            "repeat": rep,
                            "gate_cfg": gcfg.name,
                            "estimator": gcfg.estimator,
                            "q": gcfg.q,
                            "tau": gcfg.tau,
                            "active_a": int(f1[0] > gcfg.tau),
                            "active_b": int(f2[0] > gcfg.tau),
                            "active_any": int((f1[0] > gcfg.tau) or (f2[0] > gcfg.tau)),
                            **scores,
                        }
                    )

    return {"metrics": metric_rows, "proxies": proxy_rows}


def run_dev_domain(
    domain: str,
    data_root: Path,
    gate_cfgs: list[CleanGateConfig],
    ckpt_root: Path,
    workers: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if domain == "harvard":
        ddir = data_root / "fuzzy_fusion" / "data"
        split = json.loads((ddir / "split.json").read_text(encoding="utf-8"))
        dev_ids = sorted(split["development"])
        uid_map = {k: int(v) for k, v in split["case_uid"].items()}
        conds = HARVARD_CONDITIONS
    elif domain == "brats":
        ddir = data_root / "fuzzy_fusion" / "data_brats"
        split = json.loads((ddir / "split.json").read_text(encoding="utf-8"))
        dev_ids = sorted(split["development"])
        uid_map = {sid: int(sid.split("_")[1]) for sid in dev_ids}
        conds = BRATS_CONDITIONS
    else:
        raise ValueError(f"Unknown domain: {domain}")

    ckpt_dir = ckpt_root / domain
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_m, all_p = [], []
    pending = []
    for cid in dev_ids:
        cp = ckpt_dir / f"{cid}.pkl"
        if cp.exists():
            with open(cp, "rb") as fh:
                res = pickle.load(fh)
            all_m.extend(res["metrics"])
            all_p.extend(res["proxies"])
        else:
            pending.append((domain, ddir / f"{cid}.npz", cid, uid_map[cid], conds, gate_cfgs))

    done = len(dev_ids) - len(pending)
    if done:
        print(f"    [{domain.upper()}] Resumed {done}/{len(dev_ids)} cached dev cases", flush=True)

    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_eval_dev_case_worker, t): t[2] for t in pending}
            for fut in concurrent.futures.as_completed(futs):
                cid = futs[fut]
                res = fut.result()
                tmp = ckpt_dir / f"{cid}.pkl.tmp"
                with open(tmp, "wb") as fh:
                    pickle.dump(res, fh)
                os.replace(tmp, ckpt_dir / f"{cid}.pkl")
                all_m.extend(res["metrics"])
                all_p.extend(res["proxies"])
                done += 1
                if done % 5 == 0 or done == len(dev_ids):
                    print(f"    [{domain.upper()}] {done}/{len(dev_ids)} dev cases completed", flush=True)

    return pd.DataFrame(all_m), pd.DataFrame(all_p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project",
        help="Root directory containing fuzzy_fusion/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "clean_gate_exp" / "dev",
        help="Output directory for dev clean-gate selection.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Worker processes.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Running synthetic Gaussian calibration check (2%, 5%, 10%)...", flush=True)
    cal_df = run_synthetic_calibration_check()
    cal_df.to_csv(args.out_dir / "synthetic_calibration_check.csv", index=False)
    print(
        cal_df[cal_df.phantom == "textured_phantom"]
        .pivot(index=["estimator", "q"], columns="true_sigma", values="estimated_sigma")
        .to_string(float_format=lambda x: f"{x:.4f}")
    )

    gate_cfgs = gate_candidate_grid()
    summaries = []
    proxy_summaries = []
    for dom in ("harvard", "brats"):
        print(f"\n[2/3] Running dev clean-gate sweep on {dom.upper()} ({len(gate_cfgs)} configs)...", flush=True)
        mdf, pdf = run_dev_domain(dom, args.data_root, gate_cfgs, args.out_dir / "checkpoints", workers=args.workers)

        # Noise estimation accuracy & correlation vs true sigma
        p_long = pd.concat(
            [
                pdf[["domain", "case_id", "slice_index", "condition", "repeat", "estimator", "q", "true_sigma_a", "n_est_a"]].rename(
                    columns={"true_sigma_a": "true_sigma", "n_est_a": "n_est"}
                ),
                pdf[["domain", "case_id", "slice_index", "condition", "repeat", "estimator", "q", "true_sigma_b", "n_est_b"]].rename(
                    columns={"true_sigma_b": "true_sigma", "n_est_b": "n_est"}
                ),
            ],
            ignore_index=True,
        )
        for (est, q), sub in p_long.groupby(["estimator", "q"]):
            corr = float(np.corrcoef(sub["true_sigma"], sub["n_est"])[0, 1])
            rmse = float(np.sqrt(np.mean((sub["n_est"] - sub["true_sigma"]) ** 2)))
            clean_sub = sub[sub["true_sigma"] == 0.0]
            n2_sub = sub[sub["true_sigma"] == 0.02]
            proxy_summaries.append(
                {
                    "domain": dom,
                    "estimator": est,
                    "q": q,
                    "corr_vs_true_sigma": corr,
                    "rmse_vs_true_sigma": rmse,
                    "clean_mean_n": float(clean_sub["n_est"].mean()),
                    "clean_p95_n": float(np.percentile(clean_sub["n_est"], 95)),
                    "sigma02_mean_n": float(n2_sub["n_est"].mean()),
                    "sigma02_p05_n": float(np.percentile(n2_sub["n_est"], 5)),
                }
            )

        # Equal 1/6 condition mean per case
        mcols = ["qabf", "ssim", "ms_ssim", "vif", "nmi"]
        gcols = ["domain", "gate_cfg", "estimator", "q", "tau"]
        cond_df = mdf.groupby(gcols + ["case_id", "condition"], as_index=False)[mcols].mean()
        ov_df = cond_df.groupby(gcols + ["case_id"], as_index=False)[mcols].mean().groupby(gcols, as_index=False)[mcols].mean()
        cl_df = (
            cond_df[cond_df.condition == "clean"]
            .groupby(gcols + ["case_id"], as_index=False)[mcols]
            .mean()
            .groupby(gcols, as_index=False)[mcols]
            .mean()
            .rename(columns={c: f"clean_{c}" for c in mcols})
        )

        # Gate activation rates on clean vs 2% noise
        cl_act = (
            mdf[mdf.condition == "clean"]
            .groupby(gcols, as_index=False)[["active_a", "active_b", "active_any"]]
            .mean()
        )
        cl_act["clean_src_act_pct"] = 50.0 * (cl_act["active_a"] + cl_act["active_b"])
        cl_act["clean_a_pct"] = 100.0 * cl_act["active_a"]
        cl_act["clean_b_pct"] = 100.0 * cl_act["active_b"]

        n2_act = (
            mdf[mdf.condition == "both_2pct"]
            .groupby(gcols, as_index=False)[["active_a", "active_b"]]
            .mean()
        )
        n2_act["noise2pct_src_act_pct"] = 50.0 * (n2_act["active_a"] + n2_act["active_b"])

        merged = (
            ov_df.merge(cl_df, on=gcols)
            .merge(cl_act[gcols + ["clean_src_act_pct", "clean_a_pct", "clean_b_pct"]], on=gcols)
            .merge(n2_act[gcols + ["noise2pct_src_act_pct"]], on=gcols)
        )
        summaries.append(merged)

    proxy_df = pd.DataFrame(proxy_summaries)
    proxy_df.to_csv(args.out_dir / "dev_noise_calibration_real.csv", index=False)
    full_df = pd.concat(summaries, ignore_index=True)
    full_df.to_csv(args.out_dir / "dev_gate_candidates.csv", index=False)

    print("\n=== REAL DEV NOISE PROXY SUMMARY ===")
    print(proxy_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    for dom in ("harvard", "brats"):
        print(f"\n=== {dom.upper()} DEV CANDIDATES (A4-Soft + S2_r2_eps1e-3) ===")
        sub = full_df[full_df.domain == dom].sort_values(["clean_src_act_pct", "qabf"], ascending=[True, False])
        cols = ["gate_cfg", "clean_src_act_pct", "noise2pct_src_act_pct", "clean_qabf", "clean_vif", "qabf", "ssim", "vif", "nmi"]
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n[3/3] Dev clean-gate selection complete in {time.perf_counter() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
