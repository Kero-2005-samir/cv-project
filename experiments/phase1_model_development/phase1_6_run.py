"""Phase 1.6 Comprehensive Validation Runner — Closing Gaps Before Phase 2.

Implements all 6 technical requirements with zero test-set leakage, strict
patient/case-level pairing, persistent disk caching, per-step timing logs, and
BM3D reuse from Phase 1.5 outputs:
1. Paired significance (bootstrap CI, Wilcoxon p, Holm-Bonferroni, effect size)
2. Retrain per base selector (5 bases, dev-only selection + 5-fold dev CV)
3. Extended kappa range 0..8 step 0.5 & clip [0,4] binding analysis
4. 8-metric bias check (Q_AB/F, NMI, SSIM, MS-SSIM, VIF, FMI_grad, SF, Entropy)
   against clean sources and noisy inputs + BraTS NMI drop root-cause analysis
5. Dev-selected New Candidate vs GFF_original, BM3D_blind+Patel (loaded from
   Phase 1.5), GFF_adaptive_eps across all 6 conditions with paired CIs
6. Dedicated single-process single-thread CPU latency benchmark via subprocess
"""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import concurrent.futures
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fusion import (
    EdgeMetric,
    FusionPair,
    _max_abs_detail,
    guided_denoise,
    modality_feature_vector,
    nmi,
    predict_linear,
)
from phase1_6_metrics import compute_all_metrics
from phase1_6_stats import apply_holm_correction, paired_stats
from phase1_common import (
    BOOTSTRAP_SEED,
    COARSE_KAPPA_GRID,
    FINE_KAPPA_GRID,
    FIXED_ALPHA,
    L2_REG,
    NOISE_FLOOR,
    TARGET_ONLY_INDICES_3,
    TARGET_ONLY_INDICES_7,
    BaseSelectorWithGFRidgeDetail,
    BenchmarkSpec,
    FixedKappaRunner,
    GFFOriginalRunner,
    LinearKappaRunner,
    SklearnKappaRunner,
    _eval_case_worker,
    aggregate_case_scores,
    fit_ridge_subset,
    iter_case_instances,
    load_benchmark,
)

BASE_SELECTORS_5 = [
    "ifs_alpha0",
    "local_variance",
    "local_energy",
    "max_abs",
    "gff_saliency_wta",
]
EXTENDED_KAPPA_GRID = np.arange(0.0, 8.5, 0.5, dtype=np.float64)
FIXED_SWEEP_0_TO_8 = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [CSV] {path.name}", flush=True)


def eval_with_pool(
    spec: BenchmarkSpec,
    case_ids: list[str],
    method_callable,
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]], float, list[dict]]:
    """Evaluate f(an, bn) reusing an existing ProcessPoolExecutor to avoid spawn overhead."""
    sorted_ids = sorted(case_ids)
    all_rows: list[dict] = []
    if executor is not None and len(sorted_ids) > 1:
        tasks = [(spec, cid, method_callable) for cid in sorted_ids]
        for part in executor.map(_eval_case_worker, tasks):
            all_rows.extend(part)
    else:
        for cid in sorted_ids:
            all_rows.extend(_eval_case_worker((spec, cid, method_callable)))
    case_q, cond_stats, mean_nmi = aggregate_case_scores(spec, sorted_ids, all_rows)
    return case_q, cond_stats, mean_nmi, all_rows


def _compute_base_by_name(pair: FusionPair, base_name: str) -> np.ndarray:
    return BaseSelectorWithGFRidgeDetail(base_name, {})._select_base(pair)


def load_phase15_bm3d_refs(dataset_name: str) -> dict:
    """Load BM3D_blind+Patel and BM3D_blind_gated+Patel from Phase 1.5 files (no recompute)."""
    p15_json = ROOT / "results" / "phase1" / "phase1_5_summary.json"
    p15_cond = ROOT / "results" / "phase1" / f"{dataset_name}_C_per_condition.csv"
    out = {"overall": {}, "per_condition": {}}
    if p15_json.exists():
        d = json.loads(p15_json.read_text(encoding="utf-8"))
        for r in d["datasets"][dataset_name]["C"]:
            if "BM3D" in r["method"]:
                out["overall"][r["method"]] = r
    if p15_cond.exists():
        with open(p15_cond, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if "BM3D" in r["method"]:
                    out["per_condition"].setdefault(r["method"], {})[r["condition"]] = {
                        "qabf": float(r["qabf"]),
                        "nmi": float(r["nmi"]),
                    }
    return out


# ---------------------------------------------------------------------------
# Efficient cached multi-base 2D label collector (computed once per instance)
# ---------------------------------------------------------------------------
def _multi_base_labels_worker(args):
    spec, case_id, base_names, kappa_grid, noise_floor = args
    ks = np.asarray(kappa_grid, dtype=np.float64)
    x_rows = []
    meta_rows = []
    y_by_base = {b: [] for b in base_names}

    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - noise_floor)
        e2 = max(0.0, f2[0] - noise_floor)

        bases = {bnm: _compute_base_by_name(pair, bnm) for bnm in base_names}
        da_grid = [
            guided_denoise(pair.da, (k1 * e1) ** 2) if e1 > 0.0 and k1 > 0.0 else pair.da
            for k1 in ks
        ]
        db_grid = [
            guided_denoise(pair.db, (k2 * e2) ** 2) if e2 > 0.0 and k2 > 0.0 else pair.db
            for k2 in ks
        ]

        best = {bnm: (-1.0, 0.0, 0.0) for bnm in base_names}
        for k1, da_c in zip(ks, da_grid):
            for k2, db_c in zip(ks, db_grid):
                det = _max_abs_detail(da_c, db_c)
                for bnm in base_names:
                    q = metric(np.clip(bases[bnm] + det, 0.0, 1.0))
                    if q > best[bnm][0] + 1e-12:
                        best[bnm] = (q, float(k1), float(k2))
                if e2 == 0.0:
                    break
            if e1 == 0.0:
                break

        x_rows.append(modality_feature_vector(f1, f2))
        meta_rows.append((case_id, cond_name, f1[0], e1))
        x_rows.append(modality_feature_vector(f2, f1))
        meta_rows.append((case_id, cond_name, f2[0], e2))
        for bnm in base_names:
            _, bk1, bk2 = best[bnm]
            y_by_base[bnm].append(bk1)
            y_by_base[bnm].append(bk2)

    return case_id, x_rows, meta_rows, y_by_base


def get_or_collect_multibase_labels(
    spec: BenchmarkSpec,
    dev_ids: list[str],
    base_names: list[str],
    kappa_grid: np.ndarray,
    grid_tag: str,
    cache_dir: Path,
    executor: concurrent.futures.ProcessPoolExecutor | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Collect or load cached 2D dev labels for one or more base selectors."""
    missing = []
    loaded_y = {}
    X_shared, g_shared = None, None

    for bnm in base_names:
        cpath = cache_dir / f"labels_{spec.name}_{bnm}_{grid_tag}.npz"
        p15_path = ROOT / "results" / "phase1" / f"cache_{spec.name}_coarse.npz"
        if cpath.exists():
            d = np.load(cpath, allow_pickle=False)
            X_shared, g_shared = d["X"], d["groups"]
            loaded_y[bnm] = d["y"]
        elif bnm == "ifs_alpha0" and grid_tag == "coarse_0to4" and len(dev_ids) == len(spec.dev_ids) and p15_path.exists():
            d = np.load(p15_path, allow_pickle=False)
            X_shared, g_shared = d["X"], d["groups"]
            loaded_y[bnm] = d["y"]
            np.savez_compressed(cpath, X=X_shared, y=loaded_y[bnm], groups=g_shared)
        else:
            missing.append(bnm)

    if missing:
        t0 = time.perf_counter()
        print(f"  [STEP] Collecting {grid_tag} dev labels for {missing} ({len(dev_ids)} cases)...", flush=True)
        tasks = [(spec, cid, missing, kappa_grid, NOISE_FLOOR) for cid in dev_ids]
        x_all, meta_all = [], []
        y_all = {b: [] for b in missing}
        done_cnt = 0
        if executor is not None and len(tasks) > 1:
            for cid, xr, mr, yb in executor.map(_multi_base_labels_worker, tasks):
                done_cnt += 1
                x_all.extend(xr)
                meta_all.extend(mr)
                for b in missing:
                    y_all[b].extend(yb[b])
                if done_cnt % 10 == 0 or done_cnt == len(tasks):
                    print(f"    ... {grid_tag}: {done_cnt}/{len(tasks)} cases ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            for t in tasks:
                cid, xr, mr, yb = _multi_base_labels_worker(t)
                done_cnt += 1
                x_all.extend(xr)
                meta_all.extend(mr)
                for b in missing:
                    y_all[b].extend(yb[b])
                print(f"    ... {grid_tag}: {done_cnt}/{len(tasks)} ({cid}, {time.perf_counter()-t0:.1f}s)", flush=True)

        X_new = np.asarray(x_all, dtype=np.float64)
        g_new = np.array([m[0] for m in meta_all])
        X_shared, g_shared = X_new, g_new
        for b in missing:
            yv = np.asarray(y_all[b], dtype=np.float64)
            loaded_y[b] = yv
            cpath = cache_dir / f"labels_{spec.name}_{b}_{grid_tag}.npz"
            np.savez_compressed(cpath, X=X_shared, y=yv, groups=g_shared)
        print(f"  [DONE] {grid_tag} labels ({missing}) in {time.perf_counter()-t0:.1f}s.", flush=True)

    return X_shared, g_shared, loaded_y


# ---------------------------------------------------------------------------
# Cache 1D fixed-kappa (base, kappa) evaluations once per instance
# ---------------------------------------------------------------------------
def _fixed_sweep_case_worker(args):
    spec, case_id, base_names, kappas, noise_floor = args
    n_b, n_k = len(base_names), len(kappas)
    rows = []
    q_mat = []
    nmi_mat = []
    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - noise_floor)
        e2 = max(0.0, f2[0] - noise_floor)
        bases = [_compute_base_by_name(pair, bnm) for bnm in base_names]
        inst_q = np.zeros((n_b, n_k), dtype=np.float64)
        inst_n = np.zeros((n_b, n_k), dtype=np.float64)
        for ki, k in enumerate(kappas):
            da_c = guided_denoise(pair.da, (k * e1) ** 2) if (e1 > 0.0 and k > 0.0) else pair.da
            db_c = guided_denoise(pair.db, (k * e2) ** 2) if (e2 > 0.0 and k > 0.0) else pair.db
            det = _max_abs_detail(da_c, db_c)
            for bi, bs in enumerate(bases):
                fused = np.clip(bs + det, 0.0, 1.0)
                inst_q[bi, ki] = metric(fused)
                inst_n[bi, ki] = 0.5 * (nmi(a, fused) + nmi(b, fused))
        rows.append((case_id, si, cond_name, rep, seed))
        q_mat.append(inst_q)
        nmi_mat.append(inst_n)
    return rows, np.asarray(q_mat), np.asarray(nmi_mat)


def get_or_cache_fixed_sweep(
    spec: BenchmarkSpec,
    split_tag: str,
    case_ids: list[str],
    base_names: list[str],
    kappas: list[float],
    cache_dir: Path,
    executor: concurrent.futures.ProcessPoolExecutor | None,
) -> dict:
    """Cache per-instance Q_AB/F and NMI for every (base_selector, kappa) once."""
    cpath = cache_dir / f"fixed_sweep_{spec.name}_{split_tag}.npz"
    if cpath.exists():
        d = np.load(cpath, allow_pickle=False)
        if list(d["base_names"]) == base_names and np.allclose(d["kappas"], kappas):
            print(f"  [CACHE] Loaded {cpath.name} ({len(d['case_id'])} instances).", flush=True)
            return {
                "case_id": d["case_id"],
                "condition": d["condition"],
                "base_names": list(d["base_names"]),
                "kappas": d["kappas"].tolist(),
                "qabf": d["qabf"],
                "nmi": d["nmi"],
            }

    t0 = time.perf_counter()
    print(f"  [STEP] Caching 1D fixed sweep ({spec.name}/{split_tag}: {len(case_ids)} cases, {len(base_names)} bases x {len(kappas)} kappas)...", flush=True)
    tasks = [(spec, cid, base_names, kappas, NOISE_FLOOR) for cid in sorted(case_ids)]
    meta_all, q_all, n_all = [], [], []
    if executor is not None and len(tasks) > 1:
        for r, qm, nm in executor.map(_fixed_sweep_case_worker, tasks):
            meta_all.extend(r)
            q_all.append(qm)
            n_all.append(nm)
    else:
        for t in tasks:
            r, qm, nm = _fixed_sweep_case_worker(t)
            meta_all.extend(r)
            q_all.append(qm)
            n_all.append(nm)

    q_arr = np.concatenate(q_all, axis=0)
    n_arr = np.concatenate(n_all, axis=0)
    cids = np.array([m[0] for m in meta_all])
    conds = np.array([m[2] for m in meta_all])
    np.savez_compressed(
        cpath,
        case_id=cids,
        condition=conds,
        base_names=np.array(base_names),
        kappas=np.array(kappas, dtype=np.float64),
        qabf=q_arr,
        nmi=n_arr,
    )
    print(f"  [DONE] Cached fixed sweep in {time.perf_counter()-t0:.1f}s.", flush=True)
    return {
        "case_id": cids,
        "condition": conds,
        "base_names": base_names,
        "kappas": kappas,
        "qabf": q_arr,
        "nmi": n_arr,
    }


def case_scores_from_fixed_cache(
    spec: BenchmarkSpec,
    cache: dict,
    case_ids: list[str],
    base_name: str,
    kappa: float,
) -> tuple[dict[str, float], float]:
    bi = cache["base_names"].index(base_name)
    ki = cache["kappas"].index(float(kappa))
    qv = cache["qabf"][:, bi, ki]
    nv = cache["nmi"][:, bi, ki]
    cids = cache["case_id"]
    conds = cache["condition"]

    case_q = {}
    for cid in sorted(case_ids):
        c_means = []
        for cond_name, _, _ in spec.conditions:
            mask = (cids == cid) & (conds == cond_name)
            c_means.append(float(qv[mask].mean()))
        case_q[cid] = float(np.mean(c_means))
    return case_q, float(nv.mean())


def dev_cv_fusion_qabf(
    spec: BenchmarkSpec,
    dev_ids: list[str],
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    g_dev: np.ndarray,
    base_name: str,
    clip: tuple[float, float] = (0.0, 4.0),
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> tuple[dict[str, float], float]:
    """5-fold case-grouped CV over DEV computing actual downstream fusion Q_AB/F."""
    unique_g = np.unique(g_dev)
    n_splits = min(5, len(unique_g))
    gkf = GroupKFold(n_splits=n_splits)
    case_q_cv = {}
    all_nmi = []
    for tr, va in gkf.split(X_dev, y_dev, g_dev):
        val_cases = sorted(set(g_dev[va].tolist()))
        mf = fit_ridge_subset(X_dev[tr], y_dev[tr], cols=None, l2=L2_REG, clip=clip)
        runner = BaseSelectorWithGFRidgeDetail(base_name, mf)
        cq, _, nm, rows = eval_with_pool(spec, val_cases, runner, executor)
        case_q_cv.update(cq)
        all_nmi.extend([r["nmi"] for r in rows])
    return case_q_cv, float(np.mean(all_nmi))


# ---------------------------------------------------------------------------
# Item 4: 8-Metric Evaluation & BraTS NMI Drop Root-Cause Worker (NO BM3D)
# ---------------------------------------------------------------------------
def _full_metrics_case_worker(args):
    spec, case_id, named_runners = args
    rows_clean = []
    rows_noisy = []
    sel_diag_rows = []
    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        em_clean = EdgeMetric(a, b)
        em_noisy = EdgeMetric(an, bn)
        pair = FusionPair(an, bn)
        fg_mask = (pair.ba > 0.05) | (pair.bb > 0.05)

        for mname, runner in named_runners:
            fused = runner(an, bn)
            mc = compute_all_metrics(a, b, fused, em_clean)
            mn = compute_all_metrics(an, bn, fused, em_noisy)
            rows_clean.append({"case_id": case_id, "condition": cond_name, "method": mname, **mc})
            rows_noisy.append({"case_id": case_id, "condition": cond_name, "method": mname, **mn})

            if mname in ("GF-Ridge (IFS)", "local_variance + GF-Ridge", "New_Candidate"):
                b_sel_name = "ifs_alpha0" if mname == "GF-Ridge (IFS)" else "local_variance"
                if b_sel_name == "ifs_alpha0":
                    _, sel = pair.base_layer(FIXED_ALPHA)
                    frac_a = float(np.mean(sel[fg_mask] > 0)) if fg_mask.any() else 0.5
                    frac_b = float(np.mean(sel[fg_mask] < 0)) if fg_mask.any() else 0.5
                else:
                    ma = scipy.ndimage.uniform_filter(pair.ba, size=5, mode="reflect")
                    mb = scipy.ndimage.uniform_filter(pair.bb, size=5, mode="reflect")
                    va = np.maximum(scipy.ndimage.uniform_filter(pair.ba ** 2, size=5, mode="reflect") - ma ** 2, 0.0)
                    vb = np.maximum(scipy.ndimage.uniform_filter(pair.bb ** 2, size=5, mode="reflect") - mb ** 2, 0.0)
                    frac_a = float(np.mean((va > vb)[fg_mask])) if fg_mask.any() else 0.5
                    frac_b = float(np.mean((vb > va)[fg_mask])) if fg_mask.any() else 0.5
                sel_diag_rows.append(
                    {
                        "case_id": case_id,
                        "condition": cond_name,
                        "method": mname,
                        "nmi_A_clean": float(nmi(a, fused)),
                        "nmi_B_clean": float(nmi(b, fused)),
                        "nmi_mean_clean": mc["nmi"],
                        "fg_frac_base_A": frac_a,
                        "fg_frac_base_B": frac_b,
                    }
                )
    return rows_clean, rows_noisy, sel_diag_rows


def aggregate_multi_metrics(
    spec: BenchmarkSpec,
    case_ids: list[str],
    rows: list[dict],
    methods: list[str],
    metric_keys: list[str],
) -> tuple[dict, list[dict]]:
    by_method_case: dict[str, dict[str, dict[str, float]]] = {}
    summary_rows = []
    for m in methods:
        m_rows = [r for r in rows if r["method"] == m]
        case_dict: dict[str, dict[str, float]] = {k: {} for k in metric_keys}
        for cid in sorted(case_ids):
            for mk in metric_keys:
                c_vals = [
                    float(np.mean([r[mk] for r in m_rows if r["case_id"] == cid and r["condition"] == cn]))
                    for cn, _, _ in spec.conditions
                ]
                case_dict[mk][cid] = float(np.mean(c_vals))
        by_method_case[m] = case_dict
        srow = {"method": m}
        for mk in metric_keys:
            srow[mk] = round(float(np.mean(list(case_dict[mk].values()))), 6)
        summary_rows.append(srow)
    return by_method_case, summary_rows


def condition_paired_stats(
    spec: BenchmarkSpec,
    case_ids: list[str],
    rows: list[dict],
    method_cand: str,
    method_ref: str,
    metric: str = "qabf",
) -> list[dict]:
    out = []
    cand_rows = [r for r in rows if r["method"] == method_cand]
    ref_rows = [r for r in rows if r["method"] == method_ref]
    for cond_name, _, _ in spec.conditions:
        sc = {cid: float(np.mean([r[metric] for r in cand_rows if r["case_id"] == cid and r["condition"] == cond_name])) for cid in sorted(case_ids)}
        sr = {cid: float(np.mean([r[metric] for r in ref_rows if r["case_id"] == cid and r["condition"] == cond_name])) for cid in sorted(case_ids)}
        st = paired_stats(sc, sr, f"{method_cand} vs {method_ref} [{cond_name}]")
        out.append({"comparator": method_ref, "condition": cond_name, **st})
    return out


def run_dataset_phase1_6(
    dataset_name: str,
    out_dir: Path,
    jobs: int,
    executor: concurrent.futures.ProcessPoolExecutor | None,
    tiny: bool = False,
) -> dict:
    spec = load_benchmark(dataset_name)
    # In --tiny: pick 2 small 256x256 Harvard dev cases (TRAIN_49, TRAIN_50) so runtime < 2 min
    dev_ids = spec.dev_ids[-2:] if tiny else spec.dev_ids
    test_ids = spec.test_ids[:2] if tiny else spec.test_ids
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    workers = jobs

    fine_grid_use = np.array([0.0, 2.0, 4.0], dtype=np.float64) if tiny else FINE_KAPPA_GRID
    ext_grid_use = np.array([0.0, 4.0, 8.0], dtype=np.float64) if tiny else EXTENDED_KAPPA_GRID
    sweep_kappas = [0.0, 1.0, 2.0, 4.0, 8.0] if tiny else FIXED_SWEEP_0_TO_8
    sweep_a12 = [1.0, 2.0, 4.0] if tiny else [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]

    print("\n" + "#" * 78, flush=True)
    print(f"# PHASE 1.6 SUITE: {dataset_name.upper()} (dev={len(dev_ids)}, test={len(test_ids)}, jobs={workers}, tiny={tiny})", flush=True)
    print("#" * 78, flush=True)

    bm3d_p15 = load_phase15_bm3d_refs(dataset_name)

    # ------------------------------------------------------------------
    # STEP 0: Cache dev/test fixed sweeps & base labels
    # ------------------------------------------------------------------
    fixed_dev_cache = get_or_cache_fixed_sweep(spec, "dev", dev_ids, BASE_SELECTORS_5, sweep_kappas, cache_dir, executor)
    fixed_test_cache = get_or_cache_fixed_sweep(spec, "test", test_ids, BASE_SELECTORS_5, sweep_kappas, cache_dir, executor)

    all_bases_to_train = BASE_SELECTORS_5 + ["gff_saliency_weighted"]
    X_c, g_c, y_c_map = get_or_collect_multibase_labels(
        spec, dev_ids, all_bases_to_train, COARSE_KAPPA_GRID, "coarse_0to4", cache_dir, executor
    )

    p15_fine = ROOT / "results" / "phase1" / f"cache_{dataset_name}_fine.npz"
    if not tiny and p15_fine.exists():
        df = np.load(p15_fine, allow_pickle=False)
        X_f, y_f_ifs, g_f = df["X"], df["y"], df["groups"]
        print(f"  [CACHE] Reused {p15_fine.name} ({len(y_f_ifs)} rows).", flush=True)
    else:
        X_f, g_f, yf_map = get_or_collect_multibase_labels(
            spec, dev_ids, ["ifs_alpha0"], fine_grid_use, "fine_dry" if tiny else "fine_0to4", cache_dir, executor
        )
        y_f_ifs = yf_map["ifs_alpha0"]

    # ==================================================================
    # PART 1: PAIRED SIGNIFICANCE ON EXISTING PHASE 1.5 COMPARISONS
    # ==================================================================
    t_p1 = time.perf_counter()
    print("\n--- Part 1: Paired Significance & Re-issued Verdicts ---", flush=True)
    m_ifs_11 = fit_ridge_subset(X_c, y_c_map["ifs_alpha0"], cols=None, l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_6 = fit_ridge_subset(X_c, y_c_map["ifs_alpha0"], cols=[0, 1, 2, 3, 4, 5], l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_1 = fit_ridge_subset(X_c, y_c_map["ifs_alpha0"], cols=[0], l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_ns7 = fit_ridge_subset(X_c, y_c_map["ifs_alpha0"], cols=TARGET_ONLY_INDICES_7, l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_ns3 = fit_ridge_subset(X_c, y_c_map["ifs_alpha0"], cols=TARGET_ONLY_INDICES_3, l2=L2_REG, clip=(0.0, 4.0))

    m_ifs_11_f = fit_ridge_subset(X_f, y_f_ifs, cols=None, l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_6_f = fit_ridge_subset(X_f, y_f_ifs, cols=[0, 1, 2, 3, 4, 5], l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_1_f = fit_ridge_subset(X_f, y_f_ifs, cols=[0], l2=L2_REG, clip=(0.0, 4.0))
    m_ifs_ns7_f = fit_ridge_subset(X_f, y_f_ifs, cols=TARGET_ONLY_INDICES_7, l2=L2_REG, clip=(0.0, 4.0))

    c_ng_path = cache_dir / f"labels_{dataset_name}_ifs_alpha0_coarse_nogate.npz"
    if c_ng_path.exists():
        dng = np.load(c_ng_path, allow_pickle=False)
        X_ng, y_ng = dng["X"], dng["y"]
    else:
        t_ng = time.perf_counter()
        print("  [STEP] Collecting coarse no-gate dev labels...", flush=True)
        ng_tasks = [(BenchmarkSpec(spec.name, spec.data_dir, dev_ids, test_ids, spec.uid_map, spec.conditions), cid, ["ifs_alpha0"], COARSE_KAPPA_GRID, 0.0) for cid in dev_ids]
        x_ng_l, y_ng_l = [], []
        if executor is not None and len(ng_tasks) > 1:
            for _, xr, _, yb in executor.map(_multi_base_labels_worker, ng_tasks):
                x_ng_l.extend(xr)
                y_ng_l.extend(yb["ifs_alpha0"])
        else:
            for nt in ng_tasks:
                _, xr, _, yb = _multi_base_labels_worker(nt)
                x_ng_l.extend(xr)
                y_ng_l.extend(yb["ifs_alpha0"])
        X_ng, y_ng = np.asarray(x_ng_l, dtype=np.float64), np.asarray(y_ng_l, dtype=np.float64)
        np.savez_compressed(c_ng_path, X=X_ng, y=y_ng)
        print(f"  [DONE] Coarse no-gate labels in {time.perf_counter()-t_ng:.1f}s.", flush=True)
    m_ng_retrain = fit_ridge_subset(X_ng, y_ng, cols=None, l2=L2_REG, clip=(0.0, 4.0), noise_floor=0.0)

    sk_runners = {}
    for gname, Xg, yg in [("coarse", X_c, y_c_map["ifs_alpha0"]), ("fine", X_f, y_f_ifs)]:
        for rname, make_est in [
            ("MLP_2x32", lambda: MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=1000, early_stopping=True, random_state=42)),
            ("GradBoost", lambda: GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)),
            ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)),
        ]:
            sc = StandardScaler().fit(Xg)
            est = make_est().fit(sc.transform(Xg), yg)
            sk_runners[f"{rname}_{gname}"] = SklearnKappaRunner(sc, est)

    best_dev_k_gate = max(sweep_a12, key=lambda k: np.mean(list(case_scores_from_fixed_cache(spec, fixed_dev_cache, dev_ids, "ifs_alpha0", k)[0].values())))
    q_fixed_k_gate, _ = case_scores_from_fixed_cache(spec, fixed_test_cache, test_ids, "ifs_alpha0", best_dev_k_gate)
    q_patel_fixed, _ = case_scores_from_fixed_cache(spec, fixed_test_cache, test_ids, "ifs_alpha0", 0.0)

    best_dev_k_ng, best_dev_q_ng = None, -1.0
    for k in sweep_a12:
        dq, _, _, _ = eval_with_pool(spec, dev_ids, FixedKappaRunner(k, 0.0), executor)
        mq = float(np.mean(list(dq.values())))
        if mq > best_dev_q_ng:
            best_dev_q_ng, best_dev_k_ng = mq, k
    q_fixed_k_nogate, _, _, _ = eval_with_pool(spec, test_ids, FixedKappaRunner(best_dev_k_ng, 0.0), executor)

    case_map = {
        "Patel_fixed_a0": q_patel_fixed,
        "Fixed_kappa_gate": q_fixed_k_gate,
        "Fixed_kappa_nogate": q_fixed_k_nogate,
    }
    eval_specs = {
        "Ridge_11_coarse": LinearKappaRunner(m_ifs_11),
        "Ridge_6_coarse": LinearKappaRunner(m_ifs_6),
        "Ridge_1_coarse": LinearKappaRunner(m_ifs_1),
        "Ridge_ns7_coarse": LinearKappaRunner(m_ifs_ns7),
        "Ridge_ns3_coarse": LinearKappaRunner(m_ifs_ns3),
        "Ridge_11_fine": LinearKappaRunner(m_ifs_11_f),
        "Ridge_6_fine": LinearKappaRunner(m_ifs_6_f),
        "Ridge_1_fine": LinearKappaRunner(m_ifs_1_f),
        "Ridge_ns7_fine": LinearKappaRunner(m_ifs_ns7_f),
        "Ridge_inf_nogate": LinearKappaRunner(m_ifs_11, noise_floor=0.0),
        "Ridge_retrain_nogate": LinearKappaRunner(m_ng_retrain, noise_floor=0.0),
        **sk_runners,
        "LV_frozen_Ridge": BaseSelectorWithGFRidgeDetail("local_variance", m_ifs_11),
        "GFF_original": GFFOriginalRunner(),
    }
    for ename, erun in eval_specs.items():
        cq, _, _, _ = eval_with_pool(spec, test_ids, erun, executor)
        case_map[ename] = cq

    item1_pairs = [
        ("1. GF-Ridge vs Patel fixed (a=0)", "Ridge_11_coarse", "Patel_fixed_a0"),
        (f"2. Ridge (11f) vs Dev-fixed k*={best_dev_k_gate}", "Ridge_11_coarse", "Fixed_kappa_gate"),
        ("3a. Gate vs Frozen No-Gate (Ridge)", "Ridge_11_coarse", "Ridge_inf_nogate"),
        ("3b. Gate vs Retrained No-Gate (Ridge)", "Ridge_11_coarse", "Ridge_retrain_nogate"),
        (f"3c. Gate (k*={best_dev_k_gate}) vs No-Gate (k*={best_dev_k_ng}) Fixed", "Fixed_kappa_gate", "Fixed_kappa_nogate"),
        ("4a. Symmetric (11f) vs Target-Only (7f) [Coarse]", "Ridge_11_coarse", "Ridge_ns7_coarse"),
        ("4b. Symmetric (11f) vs Target-Only (7f) [Fine]", "Ridge_11_fine", "Ridge_ns7_fine"),
        ("4c. Symmetric (6f) vs Target-Only (3f) [Coarse]", "Ridge_6_coarse", "Ridge_ns3_coarse"),
        ("5a. 11 feat vs n_i only [Coarse]", "Ridge_11_coarse", "Ridge_1_coarse"),
        ("5b. 11 feat vs 6 linear [Coarse]", "Ridge_11_coarse", "Ridge_6_coarse"),
        ("5c. 6 linear vs n_i only [Coarse]", "Ridge_6_coarse", "Ridge_1_coarse"),
        ("5d. 11 feat vs 6 linear [Fine]", "Ridge_11_fine", "Ridge_6_fine"),
        ("6. Fine Grid (0.25) vs Coarse Grid (1.0) [Ridge]", "Ridge_11_fine", "Ridge_11_coarse"),
        ("7. MLP_2x32 vs Ridge_11feat [Coarse]", "MLP_2x32_coarse", "Ridge_11_coarse"),
        ("8. GradBoost vs Ridge_11feat [Coarse]", "GradBoost_coarse", "Ridge_11_coarse"),
        ("9. RandomForest vs Ridge_11feat [Coarse]", "RandomForest_coarse", "Ridge_11_coarse"),
        ("10. MLP_2x32 vs Ridge_11feat [Fine]", "MLP_2x32_fine", "Ridge_11_fine"),
        ("11. GradBoost vs Ridge_11feat [Fine]", "GradBoost_fine", "Ridge_11_fine"),
        ("12. RandomForest vs Ridge_11feat [Fine]", "RandomForest_fine", "Ridge_11_fine"),
    ]
    sig_rows = [paired_stats(case_map[a], case_map[b], label) for label, a, b in item1_pairs]
    apply_holm_correction(sig_rows)

    extra_pairs = [
        ("B. local_variance vs IFS (frozen GF-Ridge)", "LV_frozen_Ridge", "Ridge_11_coarse"),
        ("C1. GFF_original vs GF-Ridge", "GFF_original", "Ridge_11_coarse"),
    ]
    extra_sig = [paired_stats(case_map[a], case_map[b], label) for label, a, b in extra_pairs]
    # Add BM3D comparisons loaded directly from Phase 1.5 (NOT recomputed)
    for tag, bm_name in [("C2. BM3D_blind+Patel vs GF-Ridge", "BM3D_blind+Patel"), ("C3. BM3D_blind_gated+Patel vs GF-Ridge", "BM3D_blind_gated+Patel")]:
        bm = bm3d_p15["overall"].get(bm_name)
        if bm:
            extra_sig.append(
                {
                    "comparison": tag,
                    "n_cases": len(spec.test_ids),
                    "mean_a": float(bm["qabf"]),
                    "mean_b": float(np.mean(list(case_map["Ridge_11_coarse"].values()))),
                    "mean_diff": float(bm["delta_vs_gfr"]),
                    "rel_pct": float(bm["pct_vs_gfr"]),
                    "ci_lo": float(bm["ci_vs_gfr_lo"]),
                    "ci_hi": float(bm["ci_vs_gfr_hi"]),
                    "ci_includes_zero": bool(float(bm["ci_vs_gfr_lo"]) <= 0.0 <= float(bm["ci_vs_gfr_hi"])),
                    "wilcoxon_p": float("nan"),
                    "cohens_dz": float("nan"),
                    "rank_biserial": float("nan"),
                    "wins": int(bm["better_vs_gfr"]),
                    "losses": int(bm["worse_vs_gfr"]),
                    "ties": 0,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )

    for r in sig_rows:
        print(
            f"  [SIG] {r['comparison']:48s}: d={r['mean_diff']:+.5f} ({r['rel_pct']:+.2f}%) "
            f"CI=[{r['ci_lo']:+.5f},{r['ci_hi']:+.5f}] p={r['wilcoxon_p']:.4g} "
            f"holm={r['holm_p']:.4g} dz={r['cohens_dz']:+.2f} inc0={r['ci_includes_zero']}",
            flush=True,
        )
    save_csv(out_dir / f"{dataset_name}_1_significance.csv", sig_rows + extra_sig)
    print(f"  [DONE] Part 1 finished in {time.perf_counter()-t_p1:.1f}s.", flush=True)

    # ==================================================================
    # PART 2: RETRAIN PER BASE SELECTOR (DEV SELECTION ONLY)
    # ==================================================================
    t_p2 = time.perf_counter()
    print("\n--- Part 2: Retrain Per Base Selector (Coarse 0..4, Dev Selection -> Test) ---", flush=True)
    per_base_rows = []
    retrained_models_coarse = {}

    for bnm in BASE_SELECTORS_5:
        yb = y_c_map[bnm]
        mb = fit_ridge_subset(X_c, yb, cols=None, l2=L2_REG, clip=(0.0, 4.0))
        retrained_models_coarse[bnm] = mb

        dev_cv_q, dev_cv_nmi = dev_cv_fusion_qabf(spec, dev_ids, X_c, yb, g_c, bnm, clip=(0.0, 4.0), executor=executor)
        dev_fixed_k = max(
            sweep_a12,
            key=lambda k: np.mean(list(case_scores_from_fixed_cache(spec, fixed_dev_cache, dev_ids, bnm, k)[0].values())),
        )
        dev_fixed_q_dict, _ = case_scores_from_fixed_cache(spec, fixed_dev_cache, dev_ids, bnm, dev_fixed_k)

        test_ridge_q, _, test_ridge_nmi, _ = eval_with_pool(
            spec, test_ids, BaseSelectorWithGFRidgeDetail(bnm, mb), executor
        )
        test_fixed_q, test_fixed_nmi = case_scores_from_fixed_cache(spec, fixed_test_cache, test_ids, bnm, dev_fixed_k)

        st_ridge_vs_fixed = paired_stats(test_ridge_q, test_fixed_q, f"{bnm}: Ridge vs fixed k*={dev_fixed_k}")
        per_base_rows.append(
            {
                "base_selector": bnm,
                "dev_cv_ridge_qabf": round(float(np.mean(list(dev_cv_q.values()))), 6),
                "dev_cv_ridge_nmi": round(dev_cv_nmi, 6),
                "dev_selected_fixed_k": dev_fixed_k,
                "dev_fixed_qabf": round(float(np.mean(list(dev_fixed_q_dict.values()))), 6),
                "test_ridge_qabf": round(float(np.mean(list(test_ridge_q.values()))), 6),
                "test_ridge_nmi": round(test_ridge_nmi, 6),
                "test_fixed_qabf": round(float(np.mean(list(test_fixed_q.values()))), 6),
                "test_fixed_nmi": round(test_fixed_nmi, 6),
                "test_ridge_minus_fixed": round(st_ridge_vs_fixed["mean_diff"], 6),
                "ci_lo": round(st_ridge_vs_fixed["ci_lo"], 6),
                "ci_hi": round(st_ridge_vs_fixed["ci_hi"], 6),
                "ridge_label_r2": round(mb["dev_r2"], 4),
                "pct_label_at_4": round(float(100.0 * np.mean(yb >= 4.0 - 1e-9)), 1),
                "selected_on_dev": False,
            }
        )
        print(
            f"  [BASE] {bnm:18s}: dev_CV_Q={per_base_rows[-1]['dev_cv_ridge_qabf']:.5f} "
            f"(fixed k*={dev_fixed_k} dev_Q={per_base_rows[-1]['dev_fixed_qabf']:.5f}) | "
            f"test_Ridge={per_base_rows[-1]['test_ridge_qabf']:.5f} vs test_fixed={per_base_rows[-1]['test_fixed_qabf']:.5f} "
            f"(NMI={test_ridge_nmi:.4f}, @4={per_base_rows[-1]['pct_label_at_4']}%)",
            flush=True,
        )

    best_row = max(per_base_rows, key=lambda r: r["dev_cv_ridge_qabf"])
    best_row["selected_on_dev"] = True
    dev_selected_base = best_row["base_selector"]
    print(f"  => DEV-SELECTED BEST BASE: {dev_selected_base} (dev_CV_Q={best_row['dev_cv_ridge_qabf']:.5f}, "
          f"test_Q={best_row['test_ridge_qabf']:.5f}) [{time.perf_counter()-t_p2:.1f}s]", flush=True)
    save_csv(out_dir / f"{dataset_name}_2_retrain_per_base.csv", per_base_rows)

    m_gff_w_coarse = fit_ridge_subset(X_c, y_c_map["gff_saliency_weighted"], cols=None, l2=L2_REG, clip=(0.0, 4.0))

    # ==================================================================
    # PART 3: EXTENDED KAPPA RANGE 0..8 (STEP 0.5) & CLIP BINDING TEST
    # ==================================================================
    t_p3 = time.perf_counter()
    print("\n--- Part 3: Extended Kappa Range (0..8, step 0.5) & Clip [0,4] Check ---", flush=True)
    ext_bases = sorted(set(["ifs_alpha0", dev_selected_base, "gff_saliency_weighted"]))
    ext_tag = "ext_dry" if tiny else "ext_0to8_step0.5"
    X_ext, g_ext, y_ext_map = get_or_collect_multibase_labels(
        spec, dev_ids, ext_bases, ext_grid_use, ext_tag, cache_dir, executor
    )

    ext_rows = []
    ext_models = {}
    for bnm in ext_bases:
        y_e = y_ext_map[bnm]
        pct_gt4 = float(100.0 * np.mean(y_e > 4.0 + 1e-9))
        pct_at8 = float(100.0 * np.mean(y_e >= 8.0 - 1e-9))

        m_clip4 = fit_ridge_subset(X_ext, y_e, cols=None, l2=L2_REG, clip=(0.0, 4.0))
        m_clip8 = fit_ridge_subset(X_ext, y_e, cols=None, l2=L2_REG, clip=(0.0, 8.0))
        ext_models[f"{bnm}_clip4"] = m_clip4
        ext_models[f"{bnm}_clip8"] = m_clip8

        test_preds_raw = []
        for cid in test_ids:
            for _, _, _, _, _, _, _, an, bn in iter_case_instances(spec, cid):
                p = FusionPair(an, bn)
                f1, f2 = p.fast_features()
                if f1[0] > NOISE_FLOOR:
                    test_preds_raw.append(predict_linear(m_clip8, modality_feature_vector(f1, f2)))
                if f2[0] > NOISE_FLOOR:
                    test_preds_raw.append(predict_linear(m_clip8, modality_feature_vector(f2, f1)))
        preds_arr = np.asarray(test_preds_raw, dtype=np.float64)
        pct_pred_gt4 = float(100.0 * np.mean(preds_arr > 4.0 + 1e-9)) if len(preds_arr) else 0.0
        max_pred = float(preds_arr.max()) if len(preds_arr) else 0.0

        dev_cv_4, _ = dev_cv_fusion_qabf(spec, dev_ids, X_ext, y_e, g_ext, bnm, clip=(0.0, 4.0), executor=executor)
        dev_cv_8, _ = dev_cv_fusion_qabf(spec, dev_ids, X_ext, y_e, g_ext, bnm, clip=(0.0, 8.0), executor=executor)
        tq_c4, _, nmi_c4, _ = eval_with_pool(spec, test_ids, BaseSelectorWithGFRidgeDetail(bnm, m_clip4), executor)
        tq_c8, _, nmi_c8, _ = eval_with_pool(spec, test_ids, BaseSelectorWithGFRidgeDetail(bnm, m_clip8), executor)
        st_8v4 = paired_stats(tq_c8, tq_c4, f"{bnm}: ext[0,8] vs ext[0,4]")

        base_coarse_m = m_gff_w_coarse if bnm == "gff_saliency_weighted" else retrained_models_coarse[bnm]
        tq_coarse, _, _, _ = eval_with_pool(spec, test_ids, BaseSelectorWithGFRidgeDetail(bnm, base_coarse_m), executor)
        st_8vc = paired_stats(tq_c8, tq_coarse, f"{bnm}: ext[0,8] vs coarse[0,4]")

        row = {
            "base_selector": bnm,
            "pct_dev_labels_gt4": round(pct_gt4, 1),
            "pct_dev_labels_at8": round(pct_at8, 1),
            "pct_active_test_pred_gt4": round(pct_pred_gt4, 1),
            "max_test_pred_kappa": round(max_pred, 3),
            "dev_cv_qabf_clip4": round(float(np.mean(list(dev_cv_4.values()))), 6),
            "dev_cv_qabf_clip8": round(float(np.mean(list(dev_cv_8.values()))), 6),
            "test_qabf_coarse_0to4": round(float(np.mean(list(tq_coarse.values()))), 6),
            "test_qabf_ext_clip4": round(st_8v4["mean_b"], 6),
            "test_qabf_ext_clip8": round(st_8v4["mean_a"], 6),
            "delta_clip8_minus_clip4": round(st_8v4["mean_diff"], 6),
            "ci_8v4_lo": round(st_8v4["ci_lo"], 6),
            "ci_8v4_hi": round(st_8v4["ci_hi"], 6),
            "delta_ext8_minus_coarse4": round(st_8vc["mean_diff"], 6),
            "ci_8vc_lo": round(st_8vc["ci_lo"], 6),
            "ci_8vc_hi": round(st_8vc["ci_hi"], 6),
            "test_nmi_ext_clip4": round(nmi_c4, 6),
            "test_nmi_ext_clip8": round(nmi_c8, 6),
        }
        ext_rows.append(row)
        print(
            f"  [EXT0-8] {bnm:22s}: labels>4={row['pct_dev_labels_gt4']}% @8={row['pct_dev_labels_at8']}% "
            f"test_pred>4={row['pct_active_test_pred_gt4']}% (max={row['max_test_pred_kappa']:.2f}) | "
            f"test[0,8]={row['test_qabf_ext_clip8']:.5f} vs test[0,4]={row['test_qabf_ext_clip4']:.5f} "
            f"(d={row['delta_clip8_minus_clip4']:+.5f}, CI=[{row['ci_8v4_lo']:+.5f},{row['ci_8v4_hi']:+.5f}])",
            flush=True,
        )
    save_csv(out_dir / f"{dataset_name}_3_extended_kappa_0to8.csv", ext_rows)
    print(f"  [DONE] Part 3 finished in {time.perf_counter()-t_p3:.1f}s.", flush=True)

    cand_row = next(r for r in ext_rows if r["base_selector"] == dev_selected_base)
    cand_clip_tag = "clip8" if cand_row["dev_cv_qabf_clip8"] >= cand_row["dev_cv_qabf_clip4"] else "clip4"
    new_candidate_model = ext_models[f"{dev_selected_base}_{cand_clip_tag}"]
    gff_adapt_row = next(r for r in ext_rows if r["base_selector"] == "gff_saliency_weighted")
    gff_adapt_model = ext_models[
        "gff_saliency_weighted_clip8" if gff_adapt_row["dev_cv_qabf_clip8"] >= gff_adapt_row["dev_cv_qabf_clip4"] else "gff_saliency_weighted_clip4"
    ]

    # ==================================================================
    # PART 4 & PART 5: 8-METRIC BIAS CHECK + PER-CONDITION CANDIDATE EVAL
    # ==================================================================
    t_p4 = time.perf_counter()
    print("\n--- Parts 4 & 5: 8-Metric Check + Per-Condition Candidate Comparison (BM3D loaded from Phase 1.5) ---", flush=True)
    metric_keys = ["qabf", "nmi", "ssim", "ms_ssim", "vif", "fmi_grad", "sf", "entropy"]
    methods_8m = [
        ("Patel_IFS_fixed", FixedKappaRunner(0.0, 1.0)),
        ("GF-Ridge (IFS)", LinearKappaRunner(m_ifs_11)),
        ("local_variance + GF-Ridge", BaseSelectorWithGFRidgeDetail("local_variance", m_ifs_11)),
        ("New_Candidate", BaseSelectorWithGFRidgeDetail(dev_selected_base, new_candidate_model)),
        ("GFF_original", GFFOriginalRunner()),
        ("GFF_adaptive_eps", BaseSelectorWithGFRidgeDetail("gff_saliency_weighted", gff_adapt_model)),
    ]

    m_cache_path = cache_dir / f"metrics8_{dataset_name}.json"
    if m_cache_path.exists() and not tiny:
        cached_m = json.loads(m_cache_path.read_text(encoding="utf-8"))
        rows_clean, rows_noisy, sel_diag_rows = cached_m["clean"], cached_m["noisy"], cached_m["diag"]
        print(f"  [CACHE] Loaded 8-metric rows from {m_cache_path.name}.", flush=True)
    else:
        tasks_m = [(spec, cid, methods_8m) for cid in sorted(test_ids)]
        rows_clean, rows_noisy, sel_diag_rows = [], [], []
        if executor is not None and len(tasks_m) > 1:
            for rc, rn, sd in executor.map(_full_metrics_case_worker, tasks_m):
                rows_clean.extend(rc)
                rows_noisy.extend(rn)
                sel_diag_rows.extend(sd)
        else:
            for t in tasks_m:
                rc, rn, sd = _full_metrics_case_worker(t)
                rows_clean.extend(rc)
                rows_noisy.extend(rn)
                sel_diag_rows.extend(sd)
        if not tiny:
            m_cache_path.write_text(
                json.dumps({"clean": rows_clean, "noisy": rows_noisy, "diag": sel_diag_rows}),
                encoding="utf-8",
            )
        print(f"  [DONE] 8-metric battery across 6 fast methods in {time.perf_counter()-t_p4:.1f}s.", flush=True)

    method_names_all = [m[0] for m in methods_8m]
    case_clean, sum_clean = aggregate_multi_metrics(spec, test_ids, rows_clean, method_names_all, metric_keys)
    case_noisy, sum_noisy = aggregate_multi_metrics(spec, test_ids, rows_noisy, method_names_all, metric_keys)

    save_csv(out_dir / f"{dataset_name}_4_metrics_vs_clean.csv", sum_clean)
    save_csv(out_dir / f"{dataset_name}_4_metrics_vs_noisy.csv", sum_noisy)

    print("  [CLEAN REF] 8-Metric Summary:", flush=True)
    for r in sum_clean:
        print(f"    {r['method']:26s} Q={r['qabf']:.4f} NMI={r['nmi']:.4f} SSIM={r['ssim']:.4f} "
              f"MSSSIM={r['ms_ssim']:.4f} VIF={r['vif']:.4f} FMI={r['fmi_grad']:.4f} SF={r['sf']:.4f} EN={r['entropy']:.3f}", flush=True)
    print("  [NOISY INPUTS] 8-Metric Summary:", flush=True)
    for r in sum_noisy:
        print(f"    {r['method']:26s} Q={r['qabf']:.4f} NMI={r['nmi']:.4f} SSIM={r['ssim']:.4f} "
              f"MSSSIM={r['ms_ssim']:.4f} VIF={r['vif']:.4f} FMI={r['fmi_grad']:.4f} SF={r['sf']:.4f} EN={r['entropy']:.3f}", flush=True)

    # Diagnostic for BraTS NMI drop
    nmi_diag_rows = []
    for mname in ("GF-Ridge (IFS)", "local_variance + GF-Ridge", "New_Candidate"):
        sub = [r for r in sel_diag_rows if r["method"] == mname]
        for cond_name, _, _ in spec.conditions:
            sc = [r for r in sub if r["condition"] == cond_name]
            nmi_diag_rows.append(
                {
                    "method": mname,
                    "condition": cond_name,
                    "nmi_A": round(float(np.mean([r["nmi_A_clean"] for r in sc])), 4),
                    "nmi_B": round(float(np.mean([r["nmi_B_clean"] for r in sc])), 4),
                    "nmi_mean": round(float(np.mean([r["nmi_mean_clean"] for r in sc])), 4),
                    "fg_frac_A": round(float(np.mean([r["fg_frac_base_A"] for r in sc])), 4),
                    "fg_frac_B": round(float(np.mean([r["fg_frac_base_B"] for r in sc])), 4),
                }
            )
    save_csv(out_dir / f"{dataset_name}_4_nmi_diagnostic.csv", nmi_diag_rows)

    # Item 5: Overall + per-condition paired comparison vs GFF_original, GFF_adaptive_eps, GF-Ridge, and Phase 1.5 BM3D_blind+Patel
    cand_overall_rows = []
    cand_cond_rows = []
    for comp_name in ("GFF_original", "GFF_adaptive_eps", "GF-Ridge (IFS)"):
        st_q = paired_stats(case_clean["New_Candidate"]["qabf"], case_clean[comp_name]["qabf"], f"New_Candidate vs {comp_name} [Q_AB/F]")
        st_n = paired_stats(case_clean["New_Candidate"]["nmi"], case_clean[comp_name]["nmi"], f"New_Candidate vs {comp_name} [NMI]")
        st_v = paired_stats(case_clean["New_Candidate"]["vif"], case_clean[comp_name]["vif"], f"New_Candidate vs {comp_name} [VIF]")
        st_s = paired_stats(case_clean["New_Candidate"]["ssim"], case_clean[comp_name]["ssim"], f"New_Candidate vs {comp_name} [SSIM]")
        cand_overall_rows.append(
            {
                "comparator": comp_name,
                "cand_qabf": round(st_q["mean_a"], 6),
                "comp_qabf": round(st_q["mean_b"], 6),
                "delta_qabf": round(st_q["mean_diff"], 6),
                "rel_pct_qabf": round(st_q["rel_pct"], 2),
                "ci_qabf_lo": round(st_q["ci_lo"], 6),
                "ci_qabf_hi": round(st_q["ci_hi"], 6),
                "wins_losses": f"{st_q['wins']}/{st_q['losses']}",
                "cand_nmi": round(st_n["mean_a"], 4),
                "comp_nmi": round(st_n["mean_b"], 4),
                "delta_nmi": round(st_n["mean_diff"], 4),
                "delta_ssim": round(st_s["mean_diff"], 4),
                "delta_vif": round(st_v["mean_diff"], 4),
            }
        )
        print(
            f"  [CAND vs {comp_name:16s}] Q={st_q['mean_a']:.5f} vs {st_q['mean_b']:.5f} "
            f"(d={st_q['mean_diff']:+.5f}, {st_q['rel_pct']:+.2f}%, CI=[{st_q['ci_lo']:+.5f},{st_q['ci_hi']:+.5f}], "
            f"W/L={st_q['wins']}/{st_q['losses']}) | NMI {st_n['mean_a']:.4f} vs {st_n['mean_b']:.4f}",
            flush=True,
        )
        cand_cond_rows.extend(condition_paired_stats(spec, test_ids, rows_clean, "New_Candidate", comp_name, "qabf"))

    # Append BM3D_blind+Patel from Phase 1.5 summary/per-condition CSVs (without recomputing BM3D)
    bm_ov = bm3d_p15["overall"].get("BM3D_blind+Patel")
    bm_pc = bm3d_p15["per_condition"].get("BM3D_blind+Patel", {})
    if bm_ov:
        cand_q = float(np.mean(list(case_clean["New_Candidate"]["qabf"].values())))
        cand_nmi = float(np.mean(list(case_clean["New_Candidate"]["nmi"].values())))
        comp_q = float(bm_ov["qabf"])
        comp_nmi = float(bm_ov["nmi"])
        dq = cand_q - comp_q
        cand_vs_gfr = paired_stats(case_clean["New_Candidate"]["qabf"], case_clean["GF-Ridge (IFS)"]["qabf"], "cand-gfr")
        # Conservative interval bound via Phase 1.5 (BM3D - GFR) CI + exact (Cand - GFR) CI
        approx_lo = cand_vs_gfr["ci_lo"] - float(bm_ov["ci_vs_gfr_hi"])
        approx_hi = cand_vs_gfr["ci_hi"] - float(bm_ov["ci_vs_gfr_lo"])
        cand_overall_rows.append(
            {
                "comparator": "BM3D_blind+Patel (Phase1.5)",
                "cand_qabf": round(cand_q, 6),
                "comp_qabf": round(comp_q, 6),
                "delta_qabf": round(dq, 6),
                "rel_pct_qabf": round(100.0 * dq / comp_q, 2),
                "ci_qabf_lo": round(approx_lo, 6),
                "ci_qabf_hi": round(approx_hi, 6),
                "wins_losses": "N/A (P1.5)",
                "cand_nmi": round(cand_nmi, 4),
                "comp_nmi": round(comp_nmi, 4),
                "delta_nmi": round(cand_nmi - comp_nmi, 4),
                "delta_ssim": float("nan"),
                "delta_vif": float("nan"),
            }
        )
        print(
            f"  [CAND vs BM3D_blind+Patel] Q={cand_q:.5f} vs {comp_q:.5f} (d={dq:+.5f}, {100*dq/comp_q:+.2f}%, "
            f"conservative bound CI=[{approx_lo:+.5f},{approx_hi:+.5f}]) | NMI {cand_nmi:.4f} vs {comp_nmi:.4f}",
            flush=True,
        )
        cand_rows = [r for r in rows_clean if r["method"] == "New_Candidate"]
        for cond_name, _, _ in spec.conditions:
            sc = {cid: float(np.mean([r["qabf"] for r in cand_rows if r["case_id"] == cid and r["condition"] == cond_name])) for cid in sorted(test_ids)}
            cmean = float(np.mean(list(sc.values())))
            bm_cq = bm_pc.get(cond_name, {}).get("qabf", float("nan"))
            st_c = paired_stats(sc, {k: bm_cq for k in sc}, f"New_Candidate vs BM3D_blind+Patel [{cond_name}]")
            # Note: CI here reflects New_Candidate case variance around BM3D condition mean (per-case BM3D vectors not stored in P1.5)
            cand_cond_rows.append({"comparator": "BM3D_blind+Patel (Phase1.5)", "condition": cond_name, **st_c})

    save_csv(out_dir / f"{dataset_name}_5_candidate_overall.csv", cand_overall_rows)
    save_csv(out_dir / f"{dataset_name}_5_candidate_per_condition.csv", cand_cond_rows)

    return {
        "dataset": dataset_name,
        "dev_selected_fixed_kappa_gate": best_dev_k_gate,
        "dev_selected_fixed_kappa_nogate": best_dev_k_ng,
        "significance": sig_rows,
        "extra_verdict_sig": extra_sig,
        "retrain_per_base": per_base_rows,
        "dev_selected_base": dev_selected_base,
        "extended_kappa_0to8": ext_rows,
        "candidate_clip_choice": cand_clip_tag,
        "metrics_clean": sum_clean,
        "metrics_noisy": sum_noisy,
        "nmi_diagnostic": nmi_diag_rows,
        "candidate_overall": cand_overall_rows,
        "candidate_per_condition": cand_cond_rows,
        "models": {
            "dev_selected_base": dev_selected_base,
            "ridge_ifs_coarse": m_ifs_11,
            "ridge_new_candidate": new_candidate_model,
            "ridge_gff_weighted": gff_adapt_model,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true", help="Run fast <2 min sanity dry run")
    parser.add_argument("--jobs", type=int, default=6, help="Worker processes")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "results" / ("phase1_6_tiny" if args.tiny else "phase1_6")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_cores": os.cpu_count(),
        "jobs": args.jobs,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "seed_base": 20261113,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "tiny": bool(args.tiny),
    }

    summary = {"environment": env, "datasets": {}}
    models_dump = {}
    if args.jobs > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for ds in ("harvard", "brats"):
                res = run_dataset_phase1_6(ds, out_dir, jobs=args.jobs, executor=ex, tiny=args.tiny)
                models_dump[ds] = res.pop("models")
                summary["datasets"][ds] = res
    else:
        for ds in ("harvard", "brats"):
            res = run_dataset_phase1_6(ds, out_dir, jobs=args.jobs, executor=None, tiny=args.tiny)
            models_dump[ds] = res.pop("models")
            summary["datasets"][ds] = res

    models_path = out_dir / "phase1_6_models.json"
    models_path.write_text(json.dumps(models_dump, indent=2), encoding="utf-8")

    if not args.skip_timing:
        t_tim = time.perf_counter()
        print("\n--- Part 6: Single-Process, Single-Thread Timing Subprocess ---", flush=True)
        timing_out = out_dir / "timing_single_thread.json"
        cmd = [
            sys.executable,
            str(ROOT / "phase1_6_timing.py"),
            "--models-json",
            str(models_path),
            "--out-json",
            str(timing_out),
        ]
        if args.tiny:
            cmd.append("--tiny")
        sub_env = os.environ.copy()
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            sub_env[v] = "1"
        subprocess.run(cmd, check=True, env=sub_env)
        summary["timing"] = json.loads(timing_out.read_text(encoding="utf-8"))
        print(f"  [DONE] Part 6 timing finished in {time.perf_counter()-t_tim:.1f}s.", flush=True)

    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary_path = out_dir / "phase1_6_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nPHASE 1.6 DONE in {summary['total_elapsed_s']}s -> {summary_path}", flush=True)

    if not args.skip_report:
        from phase1_6_report import append_project_log, make_figures, write_report

        make_figures(summary, out_dir)
        write_report(summary, out_dir)
        if not args.tiny:
            append_project_log(summary)


if __name__ == "__main__":
    main()
