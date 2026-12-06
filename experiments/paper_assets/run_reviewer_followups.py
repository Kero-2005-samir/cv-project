"""Task 5 reviewer follow-up experiments (additive, strictly frozen NA-SGF config).

Runs cleanly into results/paper_assets/reviewer_followups/ without modifying any prior files:
  1. A4 Hard + N2 (completing the 2x2 factorial ablation: Hard/Soft x N0/N2)
     evaluated on BraTS confirmatory (n=16), IXI (n=35), CT-MRI (n=35).
  2. N2 + NLM + GFF (matched clean-gate denoising control matching N2 + NLM + SwinFusion-Med)
     evaluated on IXI (n=35), CT-MRI (n=35) + single-thread 256x256 CPU runtime.
  3. Subject-level boundary jumps (A5 hard vs NA-SGF) and noisy-source weights (A1, A5 hard, NA-SGF)
     with 10,000-resample percentile bootstrap 95% CIs (seed 771) and Wilcoxon tests.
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

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
CLEAN_EXP_DIR = REPO_ROOT / "experiments" / "clean_gate_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, CLEAN_EXP_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from noise_estimators import CleanGateConfig, CleanGateSoftRunner, extract_features_with_estimator
from run_frozen_eval import BRATS_CONDITIONS, switch_jump_decomposition
from run_nlm_swinfusion_kaggle import nlm_denoise_gated_n2
from soft_base import (
    SoftBaseConfig,
    SoftBaseRunner,
    compute_b2_scores,
    compute_base_weights_from_scores,
    local_variance_wxw,
)
from src.baselines.gff import GFFOriginalRunner
from src.evaluation.runtime_benchmark import bench_callable
from src.evaluation.statistical_tests import bootstrap_ci, paired_stats
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.ridge_regression import FROZEN_PHASE1_9_CONFIG

_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_INTERNAL = _ns_mod.SEED_BASE_INTERNAL
SEED_BASE_EXTERNAL = _ns_mod.SEED_BASE_EXTERNAL
corrupt_modality = _ns_mod.corrupt_modality
get_external_noise_conditions = _ns_mod.get_external_noise_conditions

METRICS: tuple[str, ...] = ("qabf", "ssim", "ms_ssim", "vif", "nmi")


def _run_a4_hard_n2(pair: FusionPair, domain: str, gcfg: CleanGateConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact A4 (fixed kappa, B2 score) with Hard WTA base and N2_q25_tau0.015 gate."""
    cfg_dom = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]
    gamma = float(cfg_dom["gamma"])
    kappa_fix = float(cfg_dom["kappa"])

    feats_new = extract_features_with_estimator(pair, gcfg.estimator, q=gcfg.q)
    s1, s2 = compute_b2_scores(pair.ba, pair.bb, feats_new, gamma=gamma, tau_n=gcfg.tau, base_win=int(cfg_dom["base_win"]))
    base, w1 = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, SoftBaseConfig("Hard_WTA", "hard"))
    detail, _, _ = compute_ablation_detail(
        pair,
        "guided_gated",
        kappa=kappa_fix,
        tau_n=gcfg.tau,
        gf_win=int(cfg_dom["gf_win"]),
        features=feats_new,
    )
    return np.clip(base + detail, 0.0, 1.0), base, w1


def _worker_case(payload: tuple[str, str, str, int, str]) -> dict[str, list[dict[str, Any]]]:
    dataset_key, domain, case_id, uid, npz_path_str = payload
    gcfg = CleanGateConfig(name="N2_q25_tau0.015", estimator="N2", q=25.0, tau=0.015)
    hard_cfg = SoftBaseConfig("Hard_WTA", "hard")
    a5_hard_runner = SoftBaseRunner.from_frozen_domain(domain, "A5", hard_cfg)
    na_sgf_runner = CleanGateSoftRunner.from_domain_params(domain, "A4", gcfg)
    gff_runner = GFFOriginalRunner()

    gamma = float(FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]["gamma"])
    tau_old = float(FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]["tau_n"])

    conditions = BRATS_CONDITIONS if dataset_key == "brats_confirmatory" else get_external_noise_conditions(dataset_key)
    ds_offset = 1_000_000 if dataset_key == "ct_mri" else 0
    pairs = np.load(npz_path_str, allow_pickle=False)["pairs"]

    metric_rows: list[dict[str, Any]] = []
    jump_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []

    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        mcache = FastPairMetricCache(a, b)
        fg_clean = (a > 0.05) | (b > 0.05)

        for cond_idx, cond in enumerate(conditions):
            cname = cond["name"]
            noisier = cond["noisier"]
            repeats = int(cond.get("repeats", 1))

            for rep in range(repeats):
                if dataset_key == "brats_confirmatory":
                    seed = SEED_BASE_INTERNAL + uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                else:
                    seed = SEED_BASE_EXTERNAL + ds_offset + uid * 1000 + slice_idx * 50 + cond_idx

                rng = np.random.default_rng(seed)
                an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
                bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)
                pair = FusionPair(an, bn)

                # 1. A4 Hard + N2
                fused_hn2, _, _ = _run_a4_hard_n2(pair, domain, gcfg)
                sc_hn2 = mcache.eval_subset(fused_hn2, include_ms_ssim=True, include_nmi=True)
                metric_rows.append(
                    {
                        "dataset": dataset_key,
                        "case_id": case_id,
                        "slice_idx": int(slice_idx),
                        "condition": cname,
                        "is_clean": bool(cname == "clean"),
                        "method": "A4_Hard_NewGate",
                        **{mk: float(sc_hn2[mk]) for mk in METRICS},
                    }
                )

                # 2. N2 + NLM + GFF (external IXI and CT-MRI only)
                if dataset_key in ("ixi", "ct_mri"):
                    f1_n, f2_n = extract_features_with_estimator(pair, "N2", q=25.0)
                    ad = nlm_denoise_gated_n2(an, f1_n[0], tau=0.015)
                    bd = nlm_denoise_gated_n2(bn, f2_n[0], tau=0.015)
                    fused_n2nlm = gff_runner(ad, bd)
                    sc_n2nlm = mcache.eval_subset(fused_n2nlm, include_ms_ssim=True, include_nmi=True)
                    metric_rows.append(
                        {
                            "dataset": dataset_key,
                            "case_id": case_id,
                            "slice_idx": int(slice_idx),
                            "condition": cname,
                            "is_clean": bool(cname == "clean"),
                            "method": "N2_NLM_GFF",
                            **{mk: float(sc_n2nlm[mk]) for mk in METRICS},
                        }
                    )

                # 3. Clean slice boundary jumps (A5 hard vs NA-SGF matching run_frozen_eval.py exactly)
                if cname == "clean" and rep == 0:
                    feats_o = pair.fast_features()
                    s1_o, s2_o = compute_b2_scores(pair.ba, pair.bb, feats_o, gamma=gamma, tau_n=tau_old, base_win=5)
                    base_h, w_hard = compute_base_weights_from_scores(pair.ba, pair.bb, s1_o, s2_o, hard_cfg)
                    fused_h = a5_hard_runner(an, bn)
                    diag_s = na_sgf_runner.fuse_with_diagnostics(an, bn)
                    jp_h = switch_jump_decomposition(w_hard, base_h, fused_h, fg_clean)
                    jp_s = switch_jump_decomposition(w_hard, diag_s["base"], diag_s["fused"], fg_clean)
                    for m_lbl, jp in (("A5_hard", jp_h), ("A4_Soft_NewGate", jp_s)):
                        jump_rows.append(
                            {
                                "dataset": dataset_key,
                                "case_id": case_id,
                                "slice_idx": int(slice_idx),
                                "method": m_lbl,
                                "base_jump": float(jp["switch_mean_abs_base_jump"]),
                                "fused_jump": float(jp["switch_mean_abs_fused_jump"]),
                            }
                        )

                # 4. Asymmetric noisy-source foreground weights (A1, A5 hard, NA-SGF)
                if noisier in ("A", "B"):
                    feats_o = pair.fast_features()
                    s1_o, s2_o = compute_b2_scores(pair.ba, pair.bb, feats_o, gamma=gamma, tau_n=tau_old, base_win=5)
                    _, w1_h = compute_base_weights_from_scores(pair.ba, pair.bb, s1_o, s2_o, hard_cfg)

                    v1_r = local_variance_wxw(pair.ba, size=5)
                    v2_r = local_variance_wxw(pair.bb, size=5)
                    w1_a1 = np.where(v1_r > v2_r, 1.0, np.where(v2_r > v1_r, 0.0, 0.5))

                    w1_na = na_sgf_runner.fuse_with_diagnostics(an, bn)["w1"]
                    fg_n = (pair.ba > 0.05) | (pair.bb > 0.05)
                    if fg_n.any():
                        for m_lbl, w1_map in (("A1_RawLV", w1_a1), ("A5_hard", w1_h), ("A4_Soft_NewGate", w1_na)):
                            w_noisy = w1_map if noisier == "A" else (1.0 - w1_map)
                            vals = w_noisy[fg_n]
                            weight_rows.append(
                                {
                                    "dataset": dataset_key,
                                    "case_id": case_id,
                                    "slice_idx": int(slice_idx),
                                    "condition": cname,
                                    "rep": int(rep),
                                    "method": m_lbl,
                                    "noisy_weight_mean": float(vals.mean()),
                                }
                            )

    return {"metrics": metric_rows, "jumps": jump_rows, "weights": weight_rows}


def main() -> None:
    t0 = time.perf_counter()
    data_root = REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project"
    out_dir = REPO_ROOT / "results" / "paper_assets" / "reviewer_followups"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, str, int, str]] = []
    # BraTS confirmatory (n=16)
    b_conf = json.loads((REPO_ROOT / "data" / "manifests" / "brats_confirmatory_split.json").read_text(encoding="utf-8"))["confirmatory"]
    for idx, cid in enumerate(b_conf, start=1):
        uid = int(cid.split("_")[-1]) if cid.split("_")[-1].isdigit() else idx
        npz_path = data_root / "fuzzy_fusion" / "data_brats_confirmatory" / f"{cid}.npz"
        tasks.append(("brats_confirmatory", "brats", cid, uid, str(npz_path)))

    # IXI (n=35) and CT-MRI (n=35)
    for ds_key, dom in (("ixi", "brats"), ("ct_mri", "harvard")):
        entries = json.loads((REPO_ROOT / "data" / "manifests" / f"{ds_key}_manifest.json").read_text(encoding="utf-8"))["included"]
        for entry in entries:
            cid = entry["case_id"]
            uid = int(entry["uid"])
            npz_path = data_root / "fuzzy_fusion_phase2" / "preprocessed" / ds_key / f"{cid}.npz"
            tasks.append((ds_key, dom, cid, uid, str(npz_path)))

    max_workers = min(6, os.cpu_count() or 1)
    print(f"Running Task 5 follow-ups across {len(tasks)} subjects on {max_workers} workers...", flush=True)
    m_rows, j_rows, w_rows = [], [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_worker_case, tasks):
            m_rows.extend(res["metrics"])
            j_rows.extend(res["jumps"])
            w_rows.extend(res["weights"])

    df_m = pd.DataFrame(m_rows)
    df_j = pd.DataFrame(j_rows)
    df_w = pd.DataFrame(w_rows)

    # Save patient-level metric tables
    ov = df_m.groupby(["dataset", "case_id", "method"], as_index=False)[list(METRICS)].mean()
    cl = df_m[df_m["is_clean"]].groupby(["dataset", "case_id", "method"], as_index=False)[list(METRICS)].mean()
    ov.to_csv(out_dir / "patient_overall_scores.csv", index=False)
    cl.to_csv(out_dir / "patient_clean_scores.csv", index=False)

    # Summary for A4_Hard_NewGate and N2_NLM_GFF
    sum_rows = []
    for reg, rdf in (("overall", ov), ("clean", cl)):
        for (ds, mkey), g in rdf.groupby(["dataset", "method"]):
            sum_rows.append(
                {
                    "regime": reg,
                    "dataset": ds,
                    "method": mkey,
                    "n_subjects": int(len(g)),
                    **{mk: float(g[mk].mean()) for mk in METRICS},
                    **{f"{mk}_std": float(g[mk].std(ddof=1)) for mk in METRICS},
                }
            )
    sum_df = pd.DataFrame(sum_rows).sort_values(["regime", "dataset", "method"])
    sum_df.to_csv(out_dir / "summary_metrics.csv", index=False)

    # Subject-level CIs for boundary jumps & reductions
    pj = df_j.groupby(["dataset", "case_id", "method"], as_index=False)[["base_jump", "fused_jump"]].mean()
    pj.to_csv(out_dir / "patient_boundary_jumps.csv", index=False)

    ci_rows = []
    for ds in ("brats_confirmatory", "ixi", "ct_mri"):
        sub = pj[pj["dataset"] == ds]
        for m_lbl in ("A5_hard", "A4_Soft_NewGate"):
            arr_b = sub[sub["method"] == m_lbl].sort_values("case_id")["base_jump"].to_numpy()
            arr_f = sub[sub["method"] == m_lbl].sort_values("case_id")["fused_jump"].to_numpy()
            blo, bhi = bootstrap_ci(arr_b, n_boot=10000, seed=771)
            flo, fhi = bootstrap_ci(arr_f, n_boot=10000, seed=771)
            ci_rows.append(
                {
                    "dataset": ds,
                    "quantity": "boundary_jump",
                    "method": m_lbl,
                    "n_subjects": len(arr_b),
                    "base_mean": float(arr_b.mean()),
                    "base_ci_lo": blo,
                    "base_ci_hi": bhi,
                    "fused_mean": float(arr_f.mean()),
                    "fused_ci_lo": flo,
                    "fused_ci_hi": fhi,
                }
            )
        # Paired difference A5_hard - NA-SGF
        sb_h = dict(zip(sub[sub["method"] == "A5_hard"]["case_id"], sub[sub["method"] == "A5_hard"]["base_jump"]))
        sb_n = dict(zip(sub[sub["method"] == "A4_Soft_NewGate"]["case_id"], sub[sub["method"] == "A4_Soft_NewGate"]["base_jump"]))
        sf_h = dict(zip(sub[sub["method"] == "A5_hard"]["case_id"], sub[sub["method"] == "A5_hard"]["fused_jump"]))
        sf_n = dict(zip(sub[sub["method"] == "A4_Soft_NewGate"]["case_id"], sub[sub["method"] == "A4_Soft_NewGate"]["fused_jump"]))
        ps_b = paired_stats(sb_n, sb_h, "NA-SGF_vs_A5hard_base_jump")
        ps_f = paired_stats(sf_n, sf_h, "NA-SGF_vs_A5hard_fused_jump")
        ci_rows.append(
            {
                "dataset": ds,
                "quantity": "paired_jump_diff_NA_minus_hard",
                "method": "NA-SGF minus A5_hard",
                "n_subjects": ps_b["n_cases"],
                "base_mean": ps_b["mean_diff"],
                "base_ci_lo": ps_b["ci_lo"],
                "base_ci_hi": ps_b["ci_hi"],
                "base_wilcoxon_p": ps_b["wilcoxon_p"],
                "fused_mean": ps_f["mean_diff"],
                "fused_ci_lo": ps_f["ci_lo"],
                "fused_ci_hi": ps_f["ci_hi"],
                "fused_wilcoxon_p": ps_f["wilcoxon_p"],
            }
        )

    # Subject-level CIs for asymmetric noisy-source weights
    pw = df_w.groupby(["dataset", "case_id", "method"], as_index=False)[["noisy_weight_mean"]].mean()
    pw.to_csv(out_dir / "patient_noisy_weights.csv", index=False)
    for ds in ("brats_confirmatory", "ixi", "ct_mri"):
        sub = pw[pw["dataset"] == ds]
        for m_lbl in ("A1_RawLV", "A5_hard", "A4_Soft_NewGate"):
            arr_w = sub[sub["method"] == m_lbl].sort_values("case_id")["noisy_weight_mean"].to_numpy()
            wlo, whi = bootstrap_ci(arr_w, n_boot=10000, seed=771)
            ci_rows.append(
                {
                    "dataset": ds,
                    "quantity": "asymmetric_noisy_weight",
                    "method": m_lbl,
                    "n_subjects": len(arr_w),
                    "base_mean": float(arr_w.mean()),
                    "base_ci_lo": wlo,
                    "base_ci_hi": whi,
                }
            )
    pd.DataFrame(ci_rows).to_csv(out_dir / "subject_level_jump_weight_cis.csv", index=False)

    # Single-thread CPU timing check for N2+NLM+GFF and A4_Hard_NewGate
    sample = np.load(data_root / "fuzzy_fusion_phase2" / "preprocessed" / "ixi" / "IXI002.npz", allow_pickle=False)["pairs"]
    a0, b0 = np.asarray(sample[1, 0], dtype=np.float64), np.asarray(sample[1, 1], dtype=np.float64)
    rng = np.random.default_rng(12345)
    an0 = corrupt_modality(a0, "rician", 0.10, rng)
    bn0 = corrupt_modality(b0, "rician", 0.02, rng)
    gff_r = GFFOriginalRunner()
    gc = CleanGateConfig("N2_q25_tau0.015", "N2", 25.0, 0.015)

    def _run_n2_nlm_gff(x1, x2):
        pr = FusionPair(x1, x2)
        f1_n, f2_n = extract_features_with_estimator(pr, "N2", q=25.0)
        return gff_r(nlm_denoise_gated_n2(x1, f1_n[0], tau=0.015), nlm_denoise_gated_n2(x2, f2_n[0], tau=0.015))

    def _run_hn2(x1, x2):
        return _run_a4_hard_n2(FusionPair(x1, x2), "brats", gc)[0]

    tm_rows = []
    for mkey, fn, rep_n in (("A4_Hard_NewGate", _run_hn2, 80), ("N2_NLM_GFF", _run_n2_nlm_gff, 40)):
        r = bench_callable(fn, an0, bn0, warmups=10, repeats=rep_n)
        tm_rows.append({"method": mkey, "fps": 1000.0 / r["mean_ms"], **r})
    pd.DataFrame(tm_rows).to_csv(out_dir / "runtime_followups.csv", index=False)

    print(f"Completed Task 5 follow-ups in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)
    print("\n=== Summary Metrics ===")
    print(sum_df[["regime", "dataset", "method", *METRICS]].to_string(index=False))
    print("\n=== Subject-Level CIs (Jumps & Weights) ===")
    print(pd.DataFrame(ci_rows)[["dataset", "quantity", "method", "base_mean", "base_ci_lo", "base_ci_hi", "fused_mean", "fused_ci_lo", "fused_ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
