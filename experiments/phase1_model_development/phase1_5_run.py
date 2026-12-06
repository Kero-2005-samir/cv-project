"""Phase 1.5 Master Execution Script — Harvard CT/MRI & BraTS T1w/T2w.

Runs all reconciliation and Phase 1 ablation steps strictly without leakage:
1. Blocking Reproduction Check (Harvard + BraTS to 4+ decimals)
2. Inconsistency diagnostics & predicted kappa distributions per condition
3. Detail-branch ablations (A1-A7) with dev-only selection & shared coarse/fine labels
4. IFS Base-Selector Necessity Test (B) with identical GF-Ridge detail branch
5. Denoise-then-fuse & Li et al. (2013) GFF external baselines (C) with per-condition breakdown
6. Saves structured JSON + CSVs under results/phase1/ for phase1_5_report.py
"""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import bm3d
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
    predict_linear,
)
from phase1_common import (
    COARSE_KAPPA_GRID,
    FEATURE_NAMES_11,
    FINE_KAPPA_GRID,
    FIXED_ALPHA,
    FIXED_KAPPA_SWEEP,
    L2_REG,
    NOISE_FLOOR,
    TARGET_ONLY_INDICES_3,
    TARGET_ONLY_INDICES_7,
    BaseSelectorWithGFRidgeDetail,
    BenchmarkSpec,
    DenoiseThenPatelRunner,
    FixedKappaRunner,
    GFFFixedEpsDetailRunner,
    GFFOriginalRunner,
    LinearKappaRunner,
    LookupTableRunner,
    SklearnKappaRunner,
    SlopeExcessRunner,
    collect_dev_labels,
    compare_against,
    evaluate_callable,
    fit_ridge_subset,
    iter_case_instances,
    load_benchmark,
    regression_eval,
)

OUT = ROOT / "results" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)
WORKERS = 6


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [CSV] {path.name}", flush=True)


def measure_latency_ms(runner, spec: BenchmarkSpec, sample_case: str, repeats: int = 30, warmups: int = 5) -> dict:
    """Measure CPU inference latency across timed runs after warmups."""
    # Use slice 0, cond both_10pct (cond_idx=3), rep=0
    pair_items = [x for x in iter_case_instances(spec, sample_case) if x[0] == 0 and x[1] == 3 and x[3] == 0]
    _, _, _, _, _, _, _, an, bn = pair_items[0]
    times = []
    for step in range(warmups + repeats):
        t0 = time.perf_counter()
        _ = runner(an, bn)
        dt = (time.perf_counter() - t0) * 1000.0
        if step >= warmups:
            times.append(dt)
    return {
        "median_ms": float(np.median(times)),
        "p10_ms": float(np.percentile(times, 10)),
        "p90_ms": float(np.percentile(times, 90)),
        "shape": f"{an.shape[0]}x{an.shape[1]}",
    }


def compute_vif_and_corr(x: np.ndarray) -> tuple[list[dict], list[dict], np.ndarray]:
    """Compute VIF on 11 features, VIF on 10 independent features (no ni-nj), and corr(ni, ni^2, log1p)."""
    n, p = x.shape

    def _vifs(mat, names):
        out = []
        for j, name in enumerate(names):
            yj = mat[:, j]
            xj = np.delete(mat, j, axis=1)
            A = np.column_stack([np.ones(len(yj)), xj])
            c, _, _, _ = np.linalg.lstsq(A, yj, rcond=None)
            ss_res = float(np.sum((yj - A @ c) ** 2))
            ss_tot = float(np.sum((yj - yj.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
            v = 1.0 / (1.0 - r2) if r2 < 1.0 - 1e-10 else float("inf")
            out.append({"feature": name, "r2_on_others": r2, "vif": v})
        return out

    vif11 = _vifs(x, FEATURE_NAMES_11)
    vif10 = _vifs(x[:, :10], FEATURE_NAMES_11[:10])
    # 3x3 correlation of ni (0), ni^2 (6), log1p(100*ni) (9)
    sub = x[:, [0, 6, 9]]
    corr3 = np.corrcoef(sub, rowvar=False)
    return vif11, vif10, corr3


def coef_bootstrap_stability(x: np.ndarray, y: np.ndarray, case_groups: np.ndarray, n_boot: int = 200) -> list[dict]:
    """Check stability of standardized 11 Ridge coefficients across dev case-level resamples."""
    rng = np.random.default_rng(2026)
    unique_cases = np.unique(case_groups)
    base_model = fit_ridge_subset(x, y, cols=None, l2=L2_REG)
    base_coef = np.asarray(base_model["coefficients"])

    coefs = []
    for _ in range(n_boot):
        sampled_cases = rng.choice(unique_cases, size=len(unique_cases), replace=True)
        idx = np.concatenate([np.flatnonzero(case_groups == c) for c in sampled_cases])
        m = fit_ridge_subset(x[idx], y[idx], cols=None, l2=L2_REG)
        coefs.append(m["coefficients"])
    coef_arr = np.asarray(coefs)
    rows = []
    for j, name in enumerate(FEATURE_NAMES_11):
        base_sign = np.sign(base_coef[j])
        flips = int(np.sum(np.sign(coef_arr[:, j]) != base_sign))
        rows.append(
            {
                "feature": name,
                "full_coef": float(base_coef[j]),
                "boot_mean": float(coef_arr[:, j].mean()),
                "boot_std": float(coef_arr[:, j].std()),
                "boot_min": float(coef_arr[:, j].min()),
                "boot_max": float(coef_arr[:, j].max()),
                "sign_flips_of_200": flips,
            }
        )
    return rows


def run_benchmark_suite(dataset_name: str) -> dict:
    spec = load_benchmark(dataset_name)
    print("\n" + "#" * 75, flush=True)
    print(f"# RUNNING PHASE 1.5 SUITE ON: {dataset_name.upper()} (dev={len(spec.dev_ids)}, test={len(spec.test_ids)})", flush=True)
    print("#" * 75, flush=True)

    # ------------------------------------------------------------------
    # Cache/collect dev coarse & fine labels (2D search, CLEAN EdgeMetric)
    # ------------------------------------------------------------------
    cache_coarse = OUT / f"cache_{dataset_name}_coarse.npz"
    cache_fine = OUT / f"cache_{dataset_name}_fine.npz"

    if cache_coarse.exists():
        d = np.load(cache_coarse, allow_pickle=False)
        X_coarse, y_coarse, g_coarse = d["X"], d["y"], d["groups"]
        print(f"Loaded cached coarse dev labels: {X_coarse.shape}", flush=True)
    else:
        t0 = time.perf_counter()
        print("Collecting dev coarse labels (5x5 2D search, CLEAN EdgeMetric)...", flush=True)
        X_coarse, y_coarse, meta_c = collect_dev_labels(spec, COARSE_KAPPA_GRID, NOISE_FLOOR, WORKERS)
        g_coarse = np.array([m[0] for m in meta_c])
        np.savez_compressed(cache_coarse, X=X_coarse, y=y_coarse, groups=g_coarse)
        print(f"Coarse dev labels done in {time.perf_counter()-t0:.1f}s: N={len(y_coarse)}", flush=True)

    # Train paper coarse Ridge from scratch on dev
    paper_ridge_fitted = fit_ridge_subset(X_coarse, y_coarse, cols=None, l2=L2_REG, clip=(0.0, 4.0), noise_floor=NOISE_FLOOR)
    if dataset_name == "harvard":
        mj = json.loads((ROOT / "results" / "models.json").read_text(encoding="utf-8"))
        paper_ridge_ref = mj["models"]["guided_filter_ridge"]
        # Assert exact match to frozen models.json
        assert np.allclose(paper_ridge_fitted["intercept"], paper_ridge_ref["intercept"], atol=1e-8)
        assert np.allclose(paper_ridge_fitted["coefficients"], paper_ridge_ref["coefficients"], atol=1e-8)
        print("  [PASS] Fitted Harvard coarse Ridge matches frozen results/models.json to <1e-8", flush=True)

    # ------------------------------------------------------------------
    # STEP 1: BLOCKING REPRODUCTION CHECK
    # ------------------------------------------------------------------
    print("\n--- Step 1: Blocking Reproduction Check ---", flush=True)
    tfx_test_q, tfx_cond, tfx_nmi, tfx_rows = evaluate_callable(spec, spec.test_ids, FixedKappaRunner(0.0, 1.0), WORKERS)
    gfr_test_q, gfr_cond, gfr_nmi, gfr_rows = evaluate_callable(spec, spec.test_ids, LinearKappaRunner(paper_ridge_fitted), WORKERS)

    mean_tfx = float(np.mean(list(tfx_test_q.values())))
    mean_gfr = float(np.mean(list(gfr_test_q.values())))

    expected = {
        "harvard": {"tfx": 0.26417497293880016, "gfr": 0.28473916003913685},
        "brats": {"tfx": 0.38242848281449265, "gfr": 0.42518101004389647, "intercept": 2.435606},
    }[dataset_name]

    diff_tfx = abs(mean_tfx - expected["tfx"])
    diff_gfr = abs(mean_gfr - expected["gfr"])
    print(f"  tuned_fixed: repro={mean_tfx:.6f}  expected={expected['tfx']:.6f}  diff={diff_tfx:.2e}", flush=True)
    print(f"  GF-Ridge:    repro={mean_gfr:.6f}  expected={expected['gfr']:.6f}  diff={diff_gfr:.2e}", flush=True)
    if diff_tfx > 1e-5 or diff_gfr > 1e-5:
        raise RuntimeError(f"REPRODUCTION CHECK FAILED on {dataset_name}: diff_tfx={diff_tfx}, diff_gfr={diff_gfr}")
    print(f"  [PASS] {dataset_name.upper()} reproduction confirmed to <1e-5.", flush=True)

    # ------------------------------------------------------------------
    # STEP 2d: Kappa label & test prediction distributions per condition
    # ------------------------------------------------------------------
    print("\n--- Predicted Kappa Distribution (Test Set, Paper Ridge) ---", flush=True)
    k_dist_rows = []
    for cond_name, _, _ in spec.conditions:
        ks_a, ks_b = [], []
        for cid in spec.test_ids:
            for si, ci, cn, rep, seed, a, b, an, bn in iter_case_instances(spec, cid):
                if cn != cond_name:
                    continue
                p = FusionPair(an, bn)
                f1, f2 = p.fast_features()
                e1 = max(0.0, f1[0] - NOISE_FLOOR)
                e2 = max(0.0, f2[0] - NOISE_FLOOR)
                k1 = predict_linear(paper_ridge_fitted, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
                k2 = predict_linear(paper_ridge_fitted, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
                ks_a.append(k1)
                ks_b.append(k2)
        ka, kb = np.array(ks_a), np.array(ks_b)
        row = {
            "condition": cond_name,
            "n_instances": len(ka),
            "kappa_A_mean": round(float(ka.mean()), 4),
            "kappa_A_std": round(float(ka.std()), 4),
            "kappa_A_pct_gated": round(float(100.0 * np.mean(ka == 0.0)), 1),
            "kappa_B_mean": round(float(kb.mean()), 4),
            "kappa_B_std": round(float(kb.std()), 4),
            "kappa_B_pct_gated": round(float(100.0 * np.mean(kb == 0.0)), 1),
            "gfr_qabf": round(gfr_cond[cond_name]["qabf"], 6),
            "tfx_qabf": round(tfx_cond[cond_name]["qabf"], 6),
        }
        k_dist_rows.append(row)
        print(
            f"  {cond_name:11s}: kA={row['kappa_A_mean']:.3f}+-{row['kappa_A_std']:.2f} (gated {row['kappa_A_pct_gated']}%), "
            f"kB={row['kappa_B_mean']:.3f}+-{row['kappa_B_std']:.2f} (gated {row['kappa_B_pct_gated']}%), "
            f"Q={row['gfr_qabf']:.4f} vs {row['tfx_qabf']:.4f}",
            flush=True,
        )
    save_csv(OUT / f"{dataset_name}_kappa_distribution.csv", k_dist_rows)

    unique_p, cnts_p = np.unique(y_coarse, return_counts=True)
    coarse_dist = {float(k): int(c) for k, c in zip(unique_p, cnts_p)}
    print(f"  Coarse dev kappa label distribution (N={len(y_coarse)}): {coarse_dist}", flush=True)

    # ------------------------------------------------------------------
    # Collect fine grid dev labels (17x17 2D search)
    # ------------------------------------------------------------------
    if cache_fine.exists():
        d = np.load(cache_fine, allow_pickle=False)
        X_fine, y_fine, g_fine = d["X"], d["y"], d["groups"]
        print(f"Loaded cached fine dev labels: {X_fine.shape}", flush=True)
    else:
        t0 = time.perf_counter()
        print("Collecting dev fine labels (step 0.25, 17x17 2D search, CLEAN EdgeMetric)...", flush=True)
        X_fine, y_fine, meta_f = collect_dev_labels(spec, FINE_KAPPA_GRID, NOISE_FLOOR, WORKERS)
        g_fine = np.array([m[0] for m in meta_f])
        np.savez_compressed(cache_fine, X=X_fine, y=y_fine, groups=g_fine)
        print(f"Fine dev labels done in {time.perf_counter()-t0:.1f}s: N={len(y_fine)}", flush=True)

    unique_f, cnts_f = np.unique(y_fine, return_counts=True)
    fine_dist = {float(k): int(c) for k, c in zip(unique_f, cnts_f)}
    print(f"  Fine dev kappa label mean={y_fine.mean():.3f}, std={y_fine.std():.3f}", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: A1/A2 — DEV-SELECTED FIXED KAPPA (NO LEAKAGE) + FULL CURVES
    # ------------------------------------------------------------------
    print("\n--- A1/A2: Fixed-Kappa Sweep (Dev Selection -> Held-out Test) ---", flush=True)
    a12_rows = []
    dev_best = {}
    for gate_label, tau in [("with_gate", NOISE_FLOOR), ("no_gate", 0.0)]:
        best_dev_k, best_dev_q = None, -1.0
        temp_rows = []
        for k in FIXED_KAPPA_SWEEP:
            runner = FixedKappaRunner(k, tau)
            dev_q, _, dev_nmi, _ = evaluate_callable(spec, spec.dev_ids, runner, WORKERS)
            tst_q, tst_cond, tst_nmi, _ = evaluate_callable(spec, spec.test_ids, runner, WORKERS)
            m_dev_q = float(np.mean(list(dev_q.values())))
            comp_t = compare_against(tst_q, tfx_test_q)
            comp_g = compare_against(tst_q, gfr_test_q)
            row = {
                "gate_mode": gate_label,
                "tau_n": tau,
                "kappa": k,
                "dev_qabf": round(m_dev_q, 6),
                "test_qabf": round(comp_t["qabf"], 6),
                "test_nmi": round(tst_nmi, 6),
                "delta_vs_fixed": round(comp_t["delta"], 6),
                "pct_vs_fixed": round(comp_t["rel_pct"], 3),
                "ci_lo": round(comp_t["ci_lo"], 6),
                "ci_hi": round(comp_t["ci_hi"], 6),
                "better_vs_fixed": comp_t["better"],
                "worse_vs_fixed": comp_t["worse"],
                "delta_vs_gfr": round(comp_g["delta"], 6),
                "pct_vs_gfr": round(comp_g["rel_pct"], 3),
                "gfr_ci_lo": round(comp_g["ci_lo"], 6),
                "gfr_ci_hi": round(comp_g["ci_hi"], 6),
                "selected_on_dev": False,
            }
            temp_rows.append(row)
            if m_dev_q > best_dev_q:
                best_dev_q, best_dev_k = m_dev_q, k
            print(
                f"  [{gate_label:9s}] kappa={k:.1f}: dev_Q={m_dev_q:.5f} | "
                f"test_Q={comp_t['qabf']:.5f} ({comp_t['rel_pct']:+.2f}%) NMI={tst_nmi:.4f}",
                flush=True,
            )
        for r in temp_rows:
            if r["kappa"] == best_dev_k:
                r["selected_on_dev"] = True
                dev_best[gate_label] = r
        a12_rows.extend(temp_rows)
        print(f"  => DEV-SELECTED [{gate_label}]: kappa*={best_dev_k} -> test_Q={dev_best[gate_label]['test_qabf']:.5f} "
              f"({dev_best[gate_label]['pct_vs_fixed']:+.2f}%)", flush=True)
    save_csv(OUT / f"{dataset_name}_A1A2_fixed_kappa.csv", a12_rows)

    # Also test Fixed kappa = 0.0..4.0 step 0.25 if dev sweep stopped below 4? Prompt specifically says {0.5,1,1.5,2,2.5,3,4} for A1/A2.

    # ------------------------------------------------------------------
    # STEP 4: A3 — RIDGE WITHOUT GATE
    # ------------------------------------------------------------------
    print("\n--- A3: Ridge Without Gate ---", flush=True)
    # 1) Frozen paper Ridge evaluated with tau_n = 0.0 at inference
    q_r_ng_inf, _, nmi_r_ng_inf, _ = evaluate_callable(
        spec, spec.test_ids, LinearKappaRunner(paper_ridge_fitted, noise_floor=0.0), WORKERS
    )
    # 2) Also Ridge retrained on dev labels generated WITH tau_n = 0.0
    X_ng, y_ng, _ = collect_dev_labels(spec, COARSE_KAPPA_GRID, 0.0, WORKERS)
    m_ng_retrain = fit_ridge_subset(X_ng, y_ng, cols=None, l2=L2_REG, clip=(0.0, 4.0), noise_floor=0.0)
    q_r_ng_ret, _, nmi_r_ng_ret, _ = evaluate_callable(
        spec, spec.test_ids, LinearKappaRunner(m_ng_retrain, noise_floor=0.0), WORKERS
    )

    a3_rows = []
    for label, qs, nm in [
        ("GFR_with_gate (paper)", gfr_test_q, gfr_nmi),
        ("GFR_frozen_inference_nogate", q_r_ng_inf, nmi_r_ng_inf),
        ("GFR_retrained_and_tested_nogate", q_r_ng_ret, nmi_r_ng_ret),
    ]:
        c_tfx = compare_against(qs, tfx_test_q)
        c_gfr = compare_against(qs, gfr_test_q)
        r = {
            "variant": label,
            "qabf": round(c_tfx["qabf"], 6),
            "nmi": round(nm, 6),
            "delta_vs_fixed": round(c_tfx["delta"], 6),
            "pct_vs_fixed": round(c_tfx["rel_pct"], 3),
            "ci_lo": round(c_tfx["ci_lo"], 6),
            "ci_hi": round(c_tfx["ci_hi"], 6),
            "delta_vs_gfr": round(c_gfr["delta"], 6),
            "better_vs_fixed": c_tfx["better"],
            "worse_vs_fixed": c_tfx["worse"],
        }
        a3_rows.append(r)
        print(f"  {label:32s}: Q={r['qabf']:.5f} ({r['pct_vs_fixed']:+.2f}%) NMI={r['nmi']:.4f} dGFR={r['delta_vs_gfr']:+.5f}", flush=True)
    save_csv(OUT / f"{dataset_name}_A3_ridge_no_gate.csv", a3_rows)

    # ------------------------------------------------------------------
    # STEP 5: A4 / A5 / A6 / A7 ON IDENTICAL LABELS (BOTH COARSE & FINE GRIDS)
    # ------------------------------------------------------------------
    a4_rows, a5_rows, a6_rows = [], [], []
    a7_rows = []

    for grid_label, X_g, y_g, g_g in [
        ("coarse_0to4_step1", X_coarse, y_coarse, g_coarse),
        ("fine_0to4_step0.25", X_fine, y_fine, g_fine),
    ]:
        print(f"\n--- A4/A5/A6 on {grid_label} (N={len(y_g)}) ---", flush=True)

        # ---- A4: Non-symmetric (target-only) vs symmetric ----
        # Verify exact subsets on IDENTICAL (X_g, y_g)
        for name_a4, cols_a4 in [
            ("symmetric_11", list(range(11))),
            ("symmetric_6_no_nl", [0, 1, 2, 3, 4, 5]),
            ("nonsym_target_only_7", TARGET_ONLY_INDICES_7),
            ("nonsym_target_only_3", TARGET_ONLY_INDICES_3),
        ]:
            m_a4 = fit_ridge_subset(X_g, y_g, cols=cols_a4, l2=L2_REG)
            runner_a4 = LinearKappaRunner(m_a4)
            tq, _, tnmi, _ = evaluate_callable(spec, spec.test_ids, runner_a4, WORKERS)
            comp = compare_against(tq, tfx_test_q)
            comp_gfr = compare_against(tq, gfr_test_q)
            row = {
                "grid": grid_label,
                "variant": name_a4,
                "n_feats": len(cols_a4),
                "dev_rmse": round(m_a4["dev_rmse"], 4),
                "dev_r2": round(m_a4["dev_r2"], 4),
                "qabf": round(comp["qabf"], 6),
                "nmi": round(tnmi, 6),
                "pct_vs_fixed": round(comp["rel_pct"], 3),
                "ci_lo": round(comp["ci_lo"], 6),
                "ci_hi": round(comp["ci_hi"], 6),
                "delta_vs_paper_gfr": round(comp_gfr["delta"], 6),
                "better_vs_fixed": comp["better"],
                "worse_vs_fixed": comp["worse"],
            }
            a4_rows.append(row)
            print(f"  [A4 {grid_label}] {name_a4:22s}: R2={row['dev_r2']:.4f} RMSE={row['dev_rmse']:.4f} "
                  f"Q={row['qabf']:.5f} ({row['pct_vs_fixed']:+.2f}%) NMI={row['nmi']:.4f}", flush=True)

        # ---- A6: Feature subsets on IDENTICAL (X_g, y_g) ----
        for name_a6, cols_a6 in [
            ("n_i_only (1)", [0]),
            ("n_i+n_j (2)", [0, 1]),
            ("n_i,n_j,c_i,c_j (4)", [0, 1, 2, 3]),
            ("n,c,d_sym (6)", [0, 1, 2, 3, 4, 5]),
            ("full_11 (11)", list(range(11))),
        ]:
            m_a6 = fit_ridge_subset(X_g, y_g, cols=cols_a6, l2=L2_REG)
            runner_a6 = LinearKappaRunner(m_a6)
            tq, _, tnmi, _ = evaluate_callable(spec, spec.test_ids, runner_a6, WORKERS)
            comp = compare_against(tq, tfx_test_q)
            row = {
                "grid": grid_label,
                "subset": name_a6,
                "n_feats": len(cols_a6),
                "dev_rmse": round(m_a6["dev_rmse"], 4),
                "dev_r2": round(m_a6["dev_r2"], 4),
                "qabf": round(comp["qabf"], 6),
                "nmi": round(tnmi, 6),
                "pct_vs_fixed": round(comp["rel_pct"], 3),
                "ci_lo": round(comp["ci_lo"], 6),
                "ci_hi": round(comp["ci_hi"], 6),
                "better_vs_fixed": comp["better"],
                "worse_vs_fixed": comp["worse"],
            }
            a6_rows.append(row)
            print(f"  [A6 {grid_label}] {name_a6:22s}: R2={row['dev_r2']:.4f} Q={row['qabf']:.5f} ({row['pct_vs_fixed']:+.2f}%)", flush=True)

        # ---- A5: Alternative regressors + case-grouped 5-fold CV + latency ----
        # Active excess mask for 1D noise rules
        e_dev = np.maximum(0.0, X_g[:, 0] - NOISE_FLOOR)
        act_mask = e_dev > 0.0
        gkf = GroupKFold(n_splits=min(5, len(np.unique(g_g))))

        # 0) Ridge 11-feat reference on this grid
        m_r11 = fit_ridge_subset(X_g, y_g, cols=None, l2=L2_REG)
        cv_preds_r11 = np.zeros_like(y_g)
        for tr, va in gkf.split(X_g, y_g, g_g):
            mf = fit_ridge_subset(X_g[tr], y_g[tr], cols=None, l2=L2_REG)
            cv_preds_r11[va] = [predict_linear(mf, xv) for xv in X_g[va]]
        cv_r11 = regression_eval(y_g, cv_preds_r11)
        run_r11 = LinearKappaRunner(m_r11)
        tq, _, tnmi, _ = evaluate_callable(spec, spec.test_ids, run_r11, WORKERS)
        comp = compare_against(tq, tfx_test_q)
        lat = measure_latency_ms(run_r11, spec, spec.test_ids[0])
        a5_rows.append({
            "grid": grid_label, "regressor": "Ridge_11feat",
            "dev_rmse": round(m_r11["dev_rmse"], 4), "dev_r2": round(m_r11["dev_r2"], 4),
            "cv_rmse": round(cv_r11["rmse"], 4), "cv_r2": round(cv_r11["r2"], 4),
            "qabf": round(comp["qabf"], 6), "nmi": round(tnmi, 6),
            "pct_vs_fixed": round(comp["rel_pct"], 3), "ci_lo": round(comp["ci_lo"], 6), "ci_hi": round(comp["ci_hi"], 6),
            "median_ms": round(lat["median_ms"], 2),
        })
        if grid_label == "coarse_0to4_step1":
            a7_rows.append({"grid": "Coarse {0,1,2,3,4}", **a5_rows[-1]})
        else:
            a7_rows.append({"grid": "Fine {0..4 step 0.25}", **a5_rows[-1]})

        # a) Linear: kappa = a * e_i + b (fitted on e_i > 0 active dev samples)
        A_e = np.column_stack([e_dev[act_mask], np.ones(act_mask.sum())])
        coef_e, _, _, _ = np.linalg.lstsq(A_e, y_g[act_mask], rcond=None)
        a_sl, b_in = float(coef_e[0]), float(coef_e[1])
        pred_e = np.where(e_dev > 0.0, np.clip(a_sl * e_dev + b_in, 0.0, 4.0), 0.0)
        dev_stats_e = regression_eval(y_g, pred_e)
        cv_preds_e = np.zeros_like(y_g)
        for tr, va in gkf.split(X_g, y_g, g_g):
            et = e_dev[tr]; am = et > 0.0
            cf, _, _, _ = np.linalg.lstsq(np.column_stack([et[am], np.ones(am.sum())]), y_g[tr][am], rcond=None)
            ev = e_dev[va]
            cv_preds_e[va] = np.where(ev > 0.0, np.clip(cf[0] * ev + cf[1], 0.0, 4.0), 0.0)
        cv_e = regression_eval(y_g, cv_preds_e)
        run_e = SlopeExcessRunner(a_sl, b_in)
        tq, _, tnmi, _ = evaluate_callable(spec, spec.test_ids, run_e, WORKERS)
        comp = compare_against(tq, tfx_test_q)
        lat = measure_latency_ms(run_e, spec, spec.test_ids[0])
        a5_rows.append({
            "grid": grid_label, "regressor": f"Linear(a*e+b)",
            "dev_rmse": round(dev_stats_e["rmse"], 4), "dev_r2": round(dev_stats_e["r2"], 4),
            "cv_rmse": round(cv_e["rmse"], 4), "cv_r2": round(cv_e["r2"], 4),
            "qabf": round(comp["qabf"], 6), "nmi": round(tnmi, 6),
            "pct_vs_fixed": round(comp["rel_pct"], 3), "ci_lo": round(comp["ci_lo"], 6), "ci_hi": round(comp["ci_hi"], 6),
            "median_ms": round(lat["median_ms"], 2),
        })

        # b) Lookup table on n_i (10 quantile bins)
        edges = np.quantile(X_g[:, 0], np.linspace(0.0, 1.0, 11))
        edges = np.unique(edges)
        if len(edges) < 3:
            edges = np.linspace(X_g[:, 0].min(), X_g[:, 0].max() + 1e-6, 11)
        edges[0] -= 1e-9; edges[-1] += 1e-9
        def _fit_lut(xv, yv, ed):
            vals = []
            for b in range(len(ed) - 1):
                m = (xv >= ed[b]) & (xv < ed[b + 1])
                vals.append(float(yv[m].mean()) if m.any() else float(yv.mean()))
            return np.array(vals)
        lut_vals = _fit_lut(X_g[:, 0], y_g, edges)
        run_lut = LookupTableRunner(edges, lut_vals)
        pred_lut = np.array([run_lut.predict_scalar(ni) if ni > NOISE_FLOOR else 0.0 for ni in X_g[:, 0]])
        dev_stats_lut = regression_eval(y_g, pred_lut)
        cv_preds_lut = np.zeros_like(y_g)
        for tr, va in gkf.split(X_g, y_g, g_g):
            ed_f = np.unique(np.quantile(X_g[tr, 0], np.linspace(0.0, 1.0, 11)))
            ed_f[0] -= 1e-9; ed_f[-1] += 1e-9
            r_tmp = LookupTableRunner(ed_f, _fit_lut(X_g[tr, 0], y_g[tr], ed_f))
            cv_preds_lut[va] = [r_tmp.predict_scalar(ni) if ni > NOISE_FLOOR else 0.0 for ni in X_g[va, 0]]
        cv_lut = regression_eval(y_g, cv_preds_lut)
        tq, _, tnmi, _ = evaluate_callable(spec, spec.test_ids, run_lut, WORKERS)
        comp = compare_against(tq, tfx_test_q)
        lat = measure_latency_ms(run_lut, spec, spec.test_ids[0])
        a5_rows.append({
            "grid": grid_label, "regressor": "LookupTable_10bin(ni)",
            "dev_rmse": round(dev_stats_lut["rmse"], 4), "dev_r2": round(dev_stats_lut["r2"], 4),
            "cv_rmse": round(cv_lut["rmse"], 4), "cv_r2": round(cv_lut["r2"], 4),
            "qabf": round(comp["qabf"], 6), "nmi": round(tnmi, 6),
            "pct_vs_fixed": round(comp["rel_pct"], 3), "ci_lo": round(comp["ci_lo"], 6), "ci_hi": round(comp["ci_hi"], 6),
            "median_ms": round(lat["median_ms"], 2),
        })

        # c, d) MLP, GradBoost, RandomForest
        for reg_name, make_est in [
            ("MLP_2x32", lambda: MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=1000, early_stopping=True, random_state=42)),
            ("GradBoost", lambda: GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)),
            ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)),
        ]:
            sc = StandardScaler().fit(X_g)
            est = make_est().fit(sc.transform(X_g), y_g)
            pred_in = np.clip(est.predict(sc.transform(X_g)), 0.0, 4.0)
            dev_stats = regression_eval(y_g, pred_in)
            cv_p = np.zeros_like(y_g)
            for tr, va in gkf.split(X_g, y_g, g_g):
                sf = StandardScaler().fit(X_g[tr])
                ef = make_est().fit(sf.transform(X_g[tr]), y_g[tr])
                cv_p[va] = np.clip(ef.predict(sf.transform(X_g[va])), 0.0, 4.0)
            cv_st = regression_eval(y_g, cv_p)
            run_sk = SklearnKappaRunner(sc, est)
            tq, _, tnmi, _ = evaluate_callable(spec, spec.test_ids, run_sk, WORKERS)
            comp = compare_against(tq, tfx_test_q)
            lat = measure_latency_ms(run_sk, spec, spec.test_ids[0])
            a5_rows.append({
                "grid": grid_label, "regressor": reg_name,
                "dev_rmse": round(dev_stats["rmse"], 4), "dev_r2": round(dev_stats["r2"], 4),
                "cv_rmse": round(cv_st["rmse"], 4), "cv_r2": round(cv_st["r2"], 4),
                "qabf": round(comp["qabf"], 6), "nmi": round(tnmi, 6),
                "pct_vs_fixed": round(comp["rel_pct"], 3), "ci_lo": round(comp["ci_lo"], 6), "ci_hi": round(comp["ci_hi"], 6),
                "median_ms": round(lat["median_ms"], 2),
            })
            print(f"  [A5 {grid_label}] {reg_name:20s}: dev_R2={dev_stats['r2']:.3f} cv_R2={cv_st['r2']:.3f} "
                  f"Q={comp['qabf']:.5f} ({comp['rel_pct']:+.2f}%) {lat['median_ms']:.1f}ms", flush=True)

    save_csv(OUT / f"{dataset_name}_A4_sym_vs_asym.csv", a4_rows)
    save_csv(OUT / f"{dataset_name}_A5_regressors.csv", a5_rows)
    save_csv(OUT / f"{dataset_name}_A6_feature_ablation.csv", a6_rows)
    save_csv(OUT / f"{dataset_name}_A7_fine_vs_coarse.csv", a7_rows)

    # VIF + Correlation + Coefficient Stability (on paper coarse labels)
    vif11, vif10, corr3 = compute_vif_and_corr(X_coarse)
    stab = coef_bootstrap_stability(X_coarse, y_coarse, g_coarse)
    save_csv(OUT / f"{dataset_name}_A6_vif11.csv", [{k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()} for r in vif11])
    save_csv(OUT / f"{dataset_name}_A6_vif10_nocol.csv", [{k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()} for r in vif10])
    save_csv(OUT / f"{dataset_name}_A6_coef_stability.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in stab])
    corr_rows = []
    corr_names = ["ni", "ni^2", "log1p(100*ni)"]
    for i, rn in enumerate(corr_names):
        corr_rows.append({"var": rn, **{cn: round(float(corr3[i, j]), 6) for j, cn in enumerate(corr_names)}})
    save_csv(OUT / f"{dataset_name}_A6_corr_noise_terms.csv", corr_rows)
    print(f"  3x3 Corr(ni, ni^2, log1p): {corr3.round(4).tolist()}", flush=True)

    # ------------------------------------------------------------------
    # STEP 6: PHASE B — IFS NECESSITY TEST (IDENTICAL DETAIL BRANCH)
    # ------------------------------------------------------------------
    print("\n--- Phase B: IFS Base Selector Necessity Test ---", flush=True)
    # Sanity check: verify detail branch is literally identical across all selectors
    _test_an, _test_bn = next(
        (x[7], x[8]) for x in iter_case_instances(spec, spec.test_ids[0]) if x[0] == 0 and x[1] == 3 and x[3] == 0
    )
    _pair_chk = FusionPair(_test_an, _test_bn)
    _sel_ifs = BaseSelectorWithGFRidgeDetail("ifs_alpha0", paper_ridge_fitted)
    _sel_lv = BaseSelectorWithGFRidgeDetail("local_variance", paper_ridge_fitted)
    np.testing.assert_allclose(_sel_ifs(_test_an, _test_bn), LinearKappaRunner(paper_ridge_fitted)(_test_an, _test_bn), atol=1e-12)
    np.testing.assert_allclose(_sel_ifs._gf_detail(_pair_chk), _sel_lv._gf_detail(_pair_chk), atol=1e-12)
    print("  [PASS] Verified identical detail branch and bit-exact match of ifs_alpha0 to GF-Ridge.", flush=True)

    b_rows = []
    b_selectors = [
        "ifs_alpha0",
        "local_energy",
        "local_variance",
        "average",
        "max_abs",
        "gff_saliency_weighted",
        "gff_saliency_wta",
    ]
    for sname in b_selectors:
        runner = BaseSelectorWithGFRidgeDetail(sname, paper_ridge_fitted)
        tq, tcond, tnmi, _ = evaluate_callable(spec, spec.test_ids, runner, WORKERS)
        c_tfx = compare_against(tq, tfx_test_q)
        c_gfr = compare_against(tq, gfr_test_q)
        row = {
            "base_selector": sname,
            "qabf": round(c_tfx["qabf"], 6),
            "nmi": round(tnmi, 6),
            "delta_vs_ifs_gfr": round(c_gfr["delta"], 6),
            "pct_vs_ifs_gfr": round(c_gfr["rel_pct"], 3),
            "ci_vs_ifs_lo": round(c_gfr["ci_lo"], 6),
            "ci_vs_ifs_hi": round(c_gfr["ci_hi"], 6),
            "better_vs_ifs": c_gfr["better"],
            "worse_vs_ifs": c_gfr["worse"],
            "pct_vs_patel_fixed": round(c_tfx["rel_pct"], 3),
            "clean_qabf": round(tcond["clean"]["qabf"], 6),
        }
        b_rows.append(row)
        print(
            f"  [B] {sname:22s}: Q={row['qabf']:.5f} (clean={row['clean_qabf']:.4f}) "
            f"d_vs_IFS={row['delta_vs_ifs_gfr']:+.5f} ({row['pct_vs_ifs_gfr']:+.2f}%) "
            f"CI=[{row['ci_vs_ifs_lo']:+.5f},{row['ci_vs_ifs_hi']:+.5f}] W/L={row['better_vs_ifs']}/{row['worse_vs_ifs']} "
            f"NMI={row['nmi']:.4f}",
            flush=True,
        )
    save_csv(OUT / f"{dataset_name}_B_base_selectors.csv", b_rows)

    # ------------------------------------------------------------------
    # STEP 7: PHASE C — DENOISE-THEN-FUSE + ORIGINAL GFF (CLEAN + NOISY)
    # ------------------------------------------------------------------
    print("\n--- Phase C: Denoise-then-Fuse & GFF External Baselines ---", flush=True)
    # Tune GFF_fixed_eps eps_detail on DEV ONLY (no leakage)
    best_gff_eps, best_gff_dev_q = 1e-3, -1.0
    for eps_try in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]:
        dq, _, _, _ = evaluate_callable(spec, spec.dev_ids, GFFFixedEpsDetailRunner(eps_detail=eps_try), WORKERS)
        mq = float(np.mean(list(dq.values())))
        if mq > best_gff_dev_q:
            best_gff_dev_q, best_gff_eps = mq, eps_try
    print(f"  Dev-tuned GFF_fixed_eps: eps*={best_gff_eps} (dev_Q={best_gff_dev_q:.5f})", flush=True)

    c_runners = [
        ("Patel_tuned_fixed (ref)", FixedKappaRunner(0.0, 1.0)),
        ("GF-Ridge (paper ref)", LinearKappaRunner(paper_ridge_fitted)),
        ("Gaussian(s=1.0)+Patel", DenoiseThenPatelRunner("gaussian", 1.0, gated=False)),
        ("Gaussian_gated(s=1.0)+Patel", DenoiseThenPatelRunner("gaussian", 1.0, gated=True)),
        ("Median(3x3)+Patel", DenoiseThenPatelRunner("median", 3, gated=False)),
        ("Median_gated(3x3)+Patel", DenoiseThenPatelRunner("median", 3, gated=True)),
        ("Bilateral(r=4,sr=0.1)+Patel", DenoiseThenPatelRunner("bilateral", 0.10, gated=False)),
        ("Bilateral_gated+Patel", DenoiseThenPatelRunner("bilateral", 0.10, gated=True)),
        ("NLM(h=0.03)+Patel", DenoiseThenPatelRunner("nlm_fixed", 0.03, gated=False)),
        ("NLM_blind_gated+Patel", DenoiseThenPatelRunner("nlm_blind", 1.5, gated=True)),
        ("BM3D_blind+Patel", DenoiseThenPatelRunner("bm3d_blind", 1.0, gated=False)),
        ("BM3D_blind_gated+Patel", DenoiseThenPatelRunner("bm3d_blind", 1.0, gated=True)),
        ("GFF_original (Li 2013)", GFFOriginalRunner(avg_size=31, r1=45, eps1=0.3, r2=7, eps2=1e-6)),
        (f"GFF_fixed_eps(dev={best_gff_eps})", GFFFixedEpsDetailRunner(eps_detail=best_gff_eps)),
    ]

    c_rows, c_cond_rows = [], []
    for cname, crun in c_runners:
        t0 = time.perf_counter()
        tq, tcond, tnmi, _ = evaluate_callable(spec, spec.test_ids, crun, WORKERS)
        elapsed_eval = time.perf_counter() - t0
        is_heavy = ("BM3D" in cname or "NLM" in cname)
        lat_c = measure_latency_ms(crun, spec, spec.test_ids[0], repeats=5 if is_heavy else 30, warmups=1 if is_heavy else 5)
        c_tfx = compare_against(tq, tfx_test_q)
        c_gfr = compare_against(tq, gfr_test_q)
        row = {
            "method": cname,
            "qabf": round(c_tfx["qabf"], 6),
            "nmi": round(tnmi, 6),
            "delta_vs_fixed": round(c_tfx["delta"], 6),
            "pct_vs_fixed": round(c_tfx["rel_pct"], 3),
            "delta_vs_gfr": round(c_gfr["delta"], 6),
            "pct_vs_gfr": round(c_gfr["rel_pct"], 3),
            "ci_vs_gfr_lo": round(c_gfr["ci_lo"], 6),
            "ci_vs_gfr_hi": round(c_gfr["ci_hi"], 6),
            "better_vs_gfr": c_gfr["better"],
            "worse_vs_gfr": c_gfr["worse"],
            "clean_qabf": round(tcond["clean"]["qabf"], 6),
            "median_ms": round(lat_c["median_ms"], 2),
            "eval_s": round(elapsed_eval, 1),
        }
        c_rows.append(row)
        for cond_name, _, _ in spec.conditions:
            c_cond_rows.append(
                {
                    "method": cname,
                    "condition": cond_name,
                    "qabf": round(tcond[cond_name]["qabf"], 6),
                    "nmi": round(tcond[cond_name]["nmi"], 6),
                }
            )
        print(
            f"  [C] {cname:28s}: Q={row['qabf']:.5f} (clean={row['clean_qabf']:.4f}) "
            f"vs_GFR={row['delta_vs_gfr']:+.5f} ({row['pct_vs_gfr']:+.2f}%) NMI={row['nmi']:.4f} [{elapsed_eval:.1f}s]",
            flush=True,
        )

    save_csv(OUT / f"{dataset_name}_C_baselines.csv", c_rows)
    save_csv(OUT / f"{dataset_name}_C_per_condition.csv", c_cond_rows)

    return {
        "dataset": dataset_name,
        "reproduction": {
            "tuned_fixed": mean_tfx,
            "expected_tuned_fixed": expected["tfx"],
            "gf_ridge": mean_gfr,
            "expected_gf_ridge": expected["gfr"],
            "ridge_intercept": paper_ridge_fitted["intercept"],
        },
        "coarse_label_dist": coarse_dist,
        "fine_label_mean_std": [float(y_fine.mean()), float(y_fine.std())],
        "dev_selected_fixed_kappa": dev_best,
        "A3": a3_rows,
        "A4": a4_rows,
        "A5": a5_rows,
        "A6": a6_rows,
        "A7": a7_rows,
        "B": b_rows,
        "C": c_rows,
        "C_per_condition": c_cond_rows,
        "kappa_dist": k_dist_rows,
        "vif11": vif11,
        "vif10": vif10,
        "corr_noise_terms": corr_rows,
        "coef_stability": stab,
        "dev_tuned_gff_eps": best_gff_eps,
    }


def main() -> None:
    t0 = time.perf_counter()
    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_cores": os.cpu_count() if "os" in globals() else __import__("os").cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "bm3d": getattr(bm3d, "__version__", "4.0.3"),
        "seed_base": 20261113,
        "bootstrap_seed": 771,
        "workers": WORKERS,
    }
    print("Environment:", json.dumps(env, indent=2), flush=True)

    results_all = {"environment": env, "datasets": {}}
    for ds in ("harvard", "brats"):
        results_all["datasets"][ds] = run_benchmark_suite(ds)

    results_all["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary_path = OUT / "phase1_5_summary.json"
    summary_path.write_text(json.dumps(results_all, indent=2, default=str), encoding="utf-8")
    print(f"\nALL DONE in {results_all['total_elapsed_s']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
