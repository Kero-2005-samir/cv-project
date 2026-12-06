"""Step 3: Development-set selection of soft base-layer rules (Harvard dev + BraTS dev).

Evaluates Hard_WTA, Option S1 (p in {1, 2}, raw & U5), and Option S2
(r_b in {2, 4, 8}, eps_b in {1e-3, 1e-2, 1e-1}) strictly on development sets
(50 Harvard dev pairs, 12 BraTS dev subjects) with fixed A4 and frozen A5 detail rules.

NEVER touches BraTS test/confirmatory, IXI, or external CT-MRI.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
for _p in (REPO_ROOT, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from soft_base import (
    SoftBaseConfig,
    SoftBaseRunner,
    candidate_grid,
    compute_b2_scores,
    compute_base_weights_from_scores,
)
from test_symmetry import run_symmetry_and_parity_checks
from src.evaluation.runtime_benchmark import bench_callable
import importlib.util
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.ridge_regression import FROZEN_PHASE1_9_CONFIG

_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_INTERNAL = _ns_mod.SEED_BASE_INTERNAL
corrupt_rician = _ns_mod.corrupt_rician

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


def switch_jump_metrics(
    w_hard: np.ndarray,
    ba: np.ndarray,
    bb: np.ndarray,
    base: np.ndarray,
    fused: np.ndarray,
    fg: np.ndarray,
) -> dict[str, float]:
    """Compute base/fused intensity jump at hard-WTA switch boundaries and overall foreground."""
    sw_base_sum = 0.0
    sw_fused_sum = 0.0
    sw_count = 0
    fg_fused_sum = 0.0
    fg_count = 0

    for axis in (0, 1):
        l = [slice(None)] * 2
        r = l.copy()
        l[axis] = slice(None, -1)
        r[axis] = slice(1, None)
        l_t, r_t = tuple(l), tuple(r)
        valid = fg[l_t] & fg[r_t]
        dw_hard = w_hard[r_t] - w_hard[l_t]
        sw_mask = valid & (np.abs(dw_hard) > 0)
        db = np.abs(base[r_t] - base[l_t])
        df = np.abs(fused[r_t] - fused[l_t])
        if sw_mask.any():
            sw_base_sum += float(db[sw_mask].sum())
            sw_fused_sum += float(df[sw_mask].sum())
            sw_count += int(sw_mask.sum())
        if valid.any():
            fg_fused_sum += float(df[valid].sum())
            fg_count += int(valid.sum())

    return {
        "switch_base_jump": sw_base_sum / sw_count if sw_count > 0 else np.nan,
        "switch_fused_jump": sw_fused_sum / sw_count if sw_count > 0 else np.nan,
        "fg_fused_jump": fg_fused_sum / fg_count if fg_count > 0 else np.nan,
    }


def _eval_dev_case_worker(payload: tuple[str, Path, str, int, list[tuple], list[SoftBaseConfig]]) -> dict[str, list[dict[str, Any]]]:
    domain, npz_path, case_id, uid, conditions, cfgs = payload
    cfg_dom = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]
    p = cfg_dom["params"]
    ridge_model = cfg_dom["a5_ridge_model"]
    pairs = np.load(npz_path, allow_pickle=False)["pairs"]

    metric_rows: list[dict[str, Any]] = []
    jump_rows: list[dict[str, Any]] = []
    bias_rows: list[dict[str, Any]] = []

    hard_cfg = next(c for c in cfgs if c.rule == "hard")

    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        mcache = FastPairMetricCache(a, b)
        fg_clean = (a > 0.05) | (b > 0.05)

        for cond_idx, (cname, na, nb, noisier) in enumerate(conditions):
            repeats = 1 if cond_idx == 0 else 2
            for rep in range(repeats):
                seed = SEED_BASE_INTERNAL + uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                rng = np.random.default_rng(seed)
                an = corrupt_rician(a, na, rng)
                bn = corrupt_rician(b, nb, rng)

                pair = FusionPair(an, bn)
                feats = pair.fast_features()
                s1, s2 = compute_b2_scores(
                    pair.ba,
                    pair.bb,
                    feats,
                    gamma=p["gamma"],
                    tau_n=p["tau_n"],
                    base_win=p["base_win"],
                )
                det_a4, _, _ = compute_ablation_detail(
                    pair,
                    "guided_gated",
                    kappa=p["kappa"],
                    tau_n=p["tau_n"],
                    gf_win=p["gf_win"],
                    features=feats,
                )
                det_a5, _, _ = compute_ablation_detail(
                    pair,
                    "guided_ridge",
                    kappa=p["kappa"],
                    tau_n=p["tau_n"],
                    gf_win=p["gf_win"],
                    ridge_model=ridge_model,
                    features=feats,
                )
                fg_noisy = (pair.ba > 0.05) | (pair.bb > 0.05)
                _, w_hard = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, hard_cfg)

                for bcfg in cfgs:
                    base_arr, w1 = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, bcfg)
                    for det_name, det_arr in (("A4", det_a4), ("A5", det_a5)):
                        fused = np.clip(base_arr + det_arr, 0.0, 1.0)
                        scores = mcache.eval_subset(fused, include_ms_ssim=False, include_nmi=False)

                        metric_rows.append(
                            {
                                "domain": domain,
                                "case_id": case_id,
                                "slice_index": slice_idx,
                                "condition": cname,
                                "repeat": rep,
                                "detail": det_name,
                                "base_rule": bcfg.name,
                                **scores,
                            }
                        )

                        if cond_idx == 0:
                            jm = switch_jump_metrics(w_hard, pair.ba, pair.bb, base_arr, fused, fg_clean)
                            jump_rows.append(
                                {
                                    "domain": domain,
                                    "case_id": case_id,
                                    "slice_index": slice_idx,
                                    "detail": det_name,
                                    "base_rule": bcfg.name,
                                    **jm,
                                }
                            )

                        if noisier in ("A", "B") and fg_noisy.any():
                            w_noisy = w1[fg_noisy] if noisier == "A" else (1.0 - w1[fg_noisy])
                            bias_rows.append(
                                {
                                    "domain": domain,
                                    "case_id": case_id,
                                    "slice_index": slice_idx,
                                    "condition": cname,
                                    "repeat": rep,
                                    "detail": det_name,
                                    "base_rule": bcfg.name,
                                    "noisy_weight_mean": float(w_noisy.mean()),
                                }
                            )

    return {"metrics": metric_rows, "jumps": jump_rows, "bias": bias_rows}


def benchmark_dev_runtimes(data_root: Path, cfgs: list[SoftBaseConfig]) -> pd.DataFrame:
    """Measure single-thread CPU runtime (ms per 256x256 pair) for each candidate under A5."""
    h_npz = data_root / "fuzzy_fusion" / "data" / "TRAIN_01.npz"
    arr = np.load(h_npz, allow_pickle=False)["pairs"][0]
    # Center-crop / 2x-stride 512x512 dev pair to 256x256 so timing reflects 256x256 without touching test data
    a256 = arr[0, ::2, ::2].astype(np.float64)
    b256 = arr[1, ::2, ::2].astype(np.float64)
    rng = np.random.default_rng(20261113)
    an = corrupt_rician(a256, 0.10, rng)
    bn = corrupt_rician(b256, 0.02, rng)

    rows = []
    for cfg in cfgs:
        runner = SoftBaseRunner.from_frozen_domain("harvard", "A5", cfg)
        st = bench_callable(runner, an, bn, warmups=5, repeats=25)
        rows.append(
            {
                "base_rule": cfg.name,
                "mean_ms_256": float(st["mean_ms"]),
                "median_ms_256": float(st["median_ms"]),
                "std_ms_256": float(st["std_ms"]),
            }
        )
    return pd.DataFrame(rows)


def run_dev_domain(
    domain: str,
    data_root: Path,
    cfgs: list[SoftBaseConfig],
    ckpt_root: Path,
    workers: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pickle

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
        raise ValueError(f"Unknown dev domain: {domain}")

    ckpt_dir = ckpt_root / domain
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    all_m, all_j, all_b = [], [], []
    pending_tasks = []
    for cid in dev_ids:
        cpath = ckpt_dir / f"{cid}.pkl"
        if cpath.exists():
            with open(cpath, "rb") as fh:
                res = pickle.load(fh)
            all_m.extend(res["metrics"])
            all_j.extend(res["jumps"])
            all_b.extend(res["bias"])
        else:
            pending_tasks.append((domain, ddir / f"{cid}.npz", cid, uid_map[cid], conds, cfgs))

    done_count = len(dev_ids) - len(pending_tasks)
    if done_count:
        print(f"    [{domain.upper()}] Resumed {done_count}/{len(dev_ids)} cached cases", flush=True)

    if pending_tasks:
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_eval_dev_case_worker, t): t[2] for t in pending_tasks}
                for fut in concurrent.futures.as_completed(futs):
                    cid = futs[fut]
                    res = fut.result()
                    tmp = ckpt_dir / f"{cid}.pkl.tmp"
                    with open(tmp, "wb") as fh:
                        pickle.dump(res, fh)
                    os.replace(tmp, ckpt_dir / f"{cid}.pkl")
                    all_m.extend(res["metrics"])
                    all_j.extend(res["jumps"])
                    all_b.extend(res["bias"])
                    done_count += 1
                    if done_count % 5 == 0 or done_count == len(dev_ids):
                        print(f"    [{domain.upper()}] {done_count}/{len(dev_ids)} dev cases completed", flush=True)
        else:
            for t in pending_tasks:
                cid = t[2]
                res = _eval_dev_case_worker(t)
                with open(ckpt_dir / f"{cid}.pkl", "wb") as fh:
                    pickle.dump(res, fh)
                all_m.extend(res["metrics"])
                all_j.extend(res["jumps"])
                all_b.extend(res["bias"])
                done_count += 1
                if done_count % 5 == 0 or done_count == len(dev_ids):
                    print(f"    [{domain.upper()}] {done_count}/{len(dev_ids)} dev cases completed", flush=True)

    return pd.DataFrame(all_m), pd.DataFrame(all_j), pd.DataFrame(all_b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project",
        help="Root directory containing fuzzy_fusion/ and fuzzy_fusion_phase2/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "soft_base_exp" / "dev",
        help="Output directory for dev selection results.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Worker processes for dev sweep.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[1/4] Running automated symmetry and hard-parity checks...", flush=True)
    sym = run_symmetry_and_parity_checks(data_root=args.data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "symmetry_check_report.json").write_text(json.dumps(sym, indent=2), encoding="utf-8")
    print(
        f"  Symmetry PASS (max fused diff={sym['max_overall_fused_asymmetry']:.2e}, "
        f"max weight err={sym['max_overall_weight_err']:.2e})",
        flush=True,
    )

    cfgs = candidate_grid()
    print("[2/4] Benchmarking single-thread CPU runtime (256x256)...", flush=True)
    timing_df = benchmark_dev_runtimes(args.data_root, cfgs)
    timing_df.to_csv(args.out_dir / "dev_runtime_256x256.csv", index=False)

    summaries = []
    for dom in ("harvard", "brats"):
        print(f"[3/4] Running dev sweep on {dom.upper()}...", flush=True)
        mdf, jdf, bdf = run_dev_domain(dom, args.data_root, cfgs, args.out_dir / "checkpoints", workers=args.workers)

        # Equal 1/6 condition averaging per case (matching Phase 1.9)
        metric_cols = ["qabf", "ssim", "vif"]
        cond_df = mdf.groupby(["domain", "detail", "base_rule", "case_id", "condition"], as_index=False)[metric_cols].mean()
        ov_case = cond_df.groupby(["domain", "detail", "base_rule", "case_id"], as_index=False)[metric_cols].mean()
        ov_summary = ov_case.groupby(["domain", "detail", "base_rule"], as_index=False)[metric_cols].mean()

        clean_case = cond_df[cond_df.condition == "clean"].groupby(["domain", "detail", "base_rule", "case_id"], as_index=False)[metric_cols].mean()
        clean_summary = clean_case.groupby(["domain", "detail", "base_rule"], as_index=False)[metric_cols].mean()
        clean_summary = clean_summary.rename(columns={c: f"clean_{c}" for c in metric_cols})

        j_case = jdf.groupby(["domain", "detail", "base_rule", "case_id"], as_index=False)[
            ["switch_base_jump", "switch_fused_jump", "fg_fused_jump"]
        ].mean()
        j_summary = j_case.groupby(["domain", "detail", "base_rule"], as_index=False)[
            ["switch_base_jump", "switch_fused_jump", "fg_fused_jump"]
        ].mean()

        b_case = bdf.groupby(["domain", "detail", "base_rule", "case_id", "condition"], as_index=False)[["noisy_weight_mean"]].mean()
        b_summary = b_case.groupby(["domain", "detail", "base_rule"], as_index=False)[["noisy_weight_mean"]].mean()

        merged = (
            ov_summary.merge(clean_summary, on=["domain", "detail", "base_rule"])
            .merge(j_summary, on=["domain", "detail", "base_rule"])
            .merge(b_summary, on=["domain", "detail", "base_rule"])
            .merge(timing_df[["base_rule", "mean_ms_256", "median_ms_256"]], on="base_rule")
        )
        summaries.append(merged)

        # Parity check against Phase 1.9 saved dev A4/A5 Q_AB/F
        hard_a4_q = float(merged[(merged.detail == "A4") & (merged.base_rule == "Hard_WTA")]["qabf"].iloc[0])
        hard_a5_q = float(merged[(merged.detail == "A5") & (merged.base_rule == "Hard_WTA")]["qabf"].iloc[0])
        exp_a4_q = float(FROZEN_PHASE1_9_CONFIG["per_dataset"][dom]["dev_a4_qabf"])
        exp_a5_q = float(FROZEN_PHASE1_9_CONFIG["per_dataset"][dom]["dev_a5_qabf"])
        assert abs(hard_a4_q - exp_a4_q) < 1e-5, (dom, "A4", hard_a4_q, exp_a4_q)
        assert abs(hard_a5_q - exp_a5_q) < 1e-5, (dom, "A5", hard_a5_q, exp_a5_q)
        print(
            f"  {dom.upper()} Hard parity OK: A4={hard_a4_q:.6f} (exp {exp_a4_q:.6f}), "
            f"A5={hard_a5_q:.6f} (exp {exp_a5_q:.6f})",
            flush=True,
        )

    full_df = pd.concat(summaries, ignore_index=True)
    full_df.to_csv(args.out_dir / "dev_candidate_summary.csv", index=False)

    # Print concise A5 dev comparison
    a5_df = full_df[full_df.detail == "A5"].copy()
    for dom in ("harvard", "brats"):
        sub = a5_df[a5_df.domain == dom].sort_values("qabf", ascending=False)
        print(f"\n=== {dom.upper()} DEV (A5 Frozen Ridge) ===")
        cols = ["base_rule", "qabf", "ssim", "vif", "switch_base_jump", "switch_fused_jump", "noisy_weight_mean", "mean_ms_256"]
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n[4/4] Dev selection sweep completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
