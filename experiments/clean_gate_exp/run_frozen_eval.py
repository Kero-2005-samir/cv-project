"""Step 4 & 5: Frozen single-shot evaluation of A4-Soft-NewGate and A5-Soft-NewGate.

Evaluates once on disjoint BraTS confirmatory (n=16), IXI (n=35), and
external CT-MRI (n=35) using exact Phase 1.9 / Phase 2 deterministic noise
seeds, reporting:
  - Clean gate activation rate (%) per cohort and per modality (e.g. IXI T1 vs T2)
  - Clean-only & overall noisy-mixture QAB/F, SSIM, MS-SSIM, VIF, NMI
  - Clean subject-level win rates vs GFF
  - Switch-boundary intensity jump, asymmetric noisy-source weight, 256x256 CPU runtime
  - Subject-level paired statistics (Wilcoxon, bootstrap 95% CI, Holm-Bonferroni)
  - Master comparison table vs A5 (hard), A5-Soft (old gate), GFF, and SwinFusion-Med
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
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
for _p in (REPO_ROOT, SOFT_EXP_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from fit_ridge_and_cv import check_symmetry
from noise_estimators import (
    FROZEN_SOFT_BASE_CFG,
    CleanGateConfig,
    CleanGateSoftRunner,
    extract_features_with_estimator,
)
from soft_base import SoftBaseConfig, SoftBaseRunner, compute_b2_scores, compute_base_weights_from_scores
from src.baselines import GFFOriginalRunner
from src.evaluation.runtime_benchmark import bench_callable
from src.evaluation.statistical_tests import apply_holm_correction, paired_stats
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.noise_estimation import EPS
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

METRIC_COLS = ["qabf", "ssim", "ms_ssim", "vif", "nmi"]

BRATS_CONDITIONS = [
    {"name": "clean", "group": "clean", "modA": ("clean", 0.0), "modB": ("clean", 0.0), "noisier": None, "repeats": 1},
    {"name": "both_2pct", "group": "prev_symmetric", "modA": ("rician", 0.02), "modB": ("rician", 0.02), "noisier": None, "repeats": 2},
    {"name": "both_5pct", "group": "prev_symmetric", "modA": ("rician", 0.05), "modB": ("rician", 0.05), "noisier": None, "repeats": 2},
    {"name": "both_10pct", "group": "prev_symmetric", "modA": ("rician", 0.10), "modB": ("rician", 0.10), "noisier": None, "repeats": 2},
    {"name": "T1_high", "group": "prev_asymmetric", "modA": ("rician", 0.10), "modB": ("rician", 0.02), "noisier": "A", "repeats": 2},
    {"name": "T2_high", "group": "prev_asymmetric", "modA": ("rician", 0.02), "modB": ("rician", 0.10), "noisier": "B", "repeats": 2},
]


def switch_jump_decomposition(
    w_hard: np.ndarray,
    base: np.ndarray | None,
    fused: np.ndarray,
    fg: np.ndarray,
) -> dict[str, float]:
    """Compute base/fused intensity jump at hard-WTA switch boundaries on foreground."""
    sw_base_sum = 0.0
    sw_fused_sum = 0.0
    sw_count = 0
    for axis in (0, 1):
        l = [slice(None)] * 2
        r = l.copy()
        l[axis] = slice(None, -1)
        r[axis] = slice(1, None)
        l_t, r_t = tuple(l), tuple(r)
        valid = fg[l_t] & fg[r_t]
        dw_hard = w_hard[r_t] - w_hard[l_t]
        sw_mask = valid & (np.abs(dw_hard) > 0)
        if sw_mask.any():
            df = np.abs(fused[r_t] - fused[l_t])
            sw_fused_sum += float(df[sw_mask].sum())
            if base is not None:
                db = np.abs(base[r_t] - base[l_t])
                sw_base_sum += float(db[sw_mask].sum())
            sw_count += int(sw_mask.sum())
    return {
        "switch_mean_abs_base_jump": sw_base_sum / sw_count if (sw_count > 0 and base is not None) else np.nan,
        "switch_mean_abs_fused_jump": sw_fused_sum / sw_count if sw_count > 0 else np.nan,
    }


def _eval_subject_worker(payload: tuple) -> dict[str, list[dict[str, Any]]]:
    dataset_key, domain, npz_path, case_id, uid, conditions, gate_dict, ridge_new = payload
    gcfg = CleanGateConfig.from_dict(gate_dict)
    hard_cfg = SoftBaseConfig(name="Hard_WTA", rule="hard")

    cfg_dom = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]
    p = cfg_dom["params"]
    gff_runner = GFFOriginalRunner()

    pairs = np.load(npz_path, allow_pickle=False)["pairs"]
    ds_offset = 1_000_000 if dataset_key == "ct_mri" else 0
    src_a_name = "CT" if dataset_key == "ct_mri" else "T1"
    src_b_name = "MRI" if dataset_key == "ct_mri" else "T2"

    metric_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    jump_rows: list[dict[str, Any]] = []
    bias_rows: list[dict[str, Any]] = []

    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        mcache = FastPairMetricCache(a, b)
        fg_clean = (a > 0.05) | (b > 0.05)

        for cond_idx, cond in enumerate(conditions):
            cname = cond["name"]
            cgroup = cond["group"]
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
                feats_old = pair.fast_features()
                feats_new = extract_features_with_estimator(pair, gcfg.estimator, q=gcfg.q)

                # Hard base scores & mask on clean slice for switch-jump reference
                if cond_idx == 0:
                    s1_old, s2_old = compute_b2_scores(
                        pair.ba, pair.bb, feats_old, gamma=p["gamma"], tau_n=p["tau_n"], base_win=p["base_win"]
                    )
                    _, w_hard_ref = compute_base_weights_from_scores(pair.ba, pair.bb, s1_old, s2_old, hard_cfg)

                s1_new, s2_new = compute_b2_scores(
                    pair.ba, pair.bb, feats_new, gamma=p["gamma"], tau_n=gcfg.tau, base_win=p["base_win"]
                )
                base_soft, w_soft = compute_base_weights_from_scores(
                    pair.ba, pair.bb, s1_new, s2_new, FROZEN_SOFT_BASE_CFG
                )

                det_a4, k1_a4, k2_a4 = compute_ablation_detail(
                    pair, "guided_gated", kappa=p["kappa"], tau_n=gcfg.tau, gf_win=p["gf_win"], features=feats_new
                )
                det_a5, k1_a5, k2_a5 = compute_ablation_detail(
                    pair,
                    "guided_ridge",
                    kappa=p["kappa"],
                    tau_n=gcfg.tau,
                    gf_win=p["gf_win"],
                    ridge_model=ridge_new,
                    features=feats_new,
                )

                # Gate activation tracking (new gate & old gate for direct verification)
                for gate_label, feats_use, tau_use, k_pair in (
                    ("NewGate_A4", feats_new, gcfg.tau, (k1_a4, k2_a4)),
                    ("NewGate_A5", feats_new, gcfg.tau, (k1_a5, k2_a5)),
                    ("OldGate_A4", feats_old, p["tau_n"], (p["kappa"], p["kappa"])),
                ):
                    for sname, f_s, k_s in ((src_a_name, feats_use[0], k_pair[0]), (src_b_name, feats_use[1], k_pair[1])):
                        ex = max(0.0, float(f_s[0]) - float(tau_use))
                        eps = (float(k_s) * ex) ** 2
                        gate_rows.append(
                            {
                                "dataset": dataset_key,
                                "case_id": case_id,
                                "slice_index": slice_idx,
                                "condition": cname,
                                "group": cgroup,
                                "gate": gate_label,
                                "source": sname,
                                "noise_proxy": float(f_s[0]),
                                "tau": float(tau_use),
                                "gate_exceeded": int(float(f_s[0]) > float(tau_use)),
                                "filter_active": int(eps > EPS),
                            }
                        )

                fg_noisy = (pair.ba > 0.05) | (pair.bb > 0.05)
                for mname, det_arr in (("A4_Soft_NewGate", det_a4), ("A5_Soft_NewGate", det_a5)):
                    fused = np.clip(base_soft + det_arr, 0.0, 1.0)
                    scores = mcache.eval_subset(fused, include_ms_ssim=True, include_nmi=True)
                    metric_rows.append(
                        {
                            "dataset": dataset_key,
                            "case_id": case_id,
                            "slice_index": slice_idx,
                            "condition": cname,
                            "group": cgroup,
                            "repeat": rep,
                            "method": mname,
                            **scores,
                        }
                    )
                    if cond_idx == 0:
                        jm = switch_jump_decomposition(w_hard_ref, base_soft, fused, fg_clean)
                        jump_rows.append(
                            {"dataset": dataset_key, "case_id": case_id, "slice_index": slice_idx, "method": mname, **jm}
                        )
                    if noisier in ("A", "B") and fg_noisy.any():
                        w_noisy = w_soft[fg_noisy] if noisier == "A" else (1.0 - w_soft[fg_noisy])
                        bias_rows.append(
                            {
                                "dataset": dataset_key,
                                "case_id": case_id,
                                "slice_index": slice_idx,
                                "condition": cname,
                                "repeat": rep,
                                "method": mname,
                                "noisy_weight_mean": float(w_noisy.mean()),
                                "noisy_frac_gt_0.5": float((w_noisy > 0.5).mean()),
                            }
                        )

                # Also evaluate GFF on clean slices for exact subject-level clean win-rate comparisons
                if cond_idx == 0:
                    fused_gff = gff_runner(an, bn)
                    scores_gff = mcache.eval_subset(fused_gff, include_ms_ssim=True, include_nmi=True)
                    metric_rows.append(
                        {
                            "dataset": dataset_key,
                            "case_id": case_id,
                            "slice_index": slice_idx,
                            "condition": cname,
                            "group": cgroup,
                            "repeat": rep,
                            "method": "GFF_original",
                            **scores_gff,
                        }
                    )

    return {"metrics": metric_rows, "gates": gate_rows, "jumps": jump_rows, "bias": bias_rows}


def build_cohort_tasks(dataset_key: str, data_root: Path, gate_cfg: CleanGateConfig, ridge_new: dict) -> list[tuple]:
    if dataset_key == "brats_confirmatory":
        ddir = data_root / "fuzzy_fusion" / "data_brats_confirmatory"
        split = json.loads((REPO_ROOT / "data" / "manifests" / "brats_confirmatory_split.json").read_text(encoding="utf-8"))
        cases = sorted(split["confirmatory"])
        return [
            (dataset_key, "brats", ddir / f"{cid}.npz", cid, int(cid.split("_")[1]), BRATS_CONDITIONS, gate_cfg.to_dict(), ridge_new)
            for cid in cases
        ]
    if dataset_key == "ixi":
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / "ixi"
        mf = json.loads((REPO_ROOT / "data" / "manifests" / "ixi_manifest.json").read_text(encoding="utf-8"))["included"]
        conds = [{**c, "repeats": 1} for c in get_external_noise_conditions("ixi")]
        return [
            (dataset_key, "brats", ddir / f"{e['case_id']}.npz", e["case_id"], int(e["uid"]), conds, gate_cfg.to_dict(), ridge_new)
            for e in mf
        ]
    if dataset_key == "ct_mri":
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / "ct_mri"
        mf = json.loads((REPO_ROOT / "data" / "manifests" / "ct_mri_manifest.json").read_text(encoding="utf-8"))["included"]
        conds = [{**c, "repeats": 1} for c in get_external_noise_conditions("ct_mri")]
        return [
            (dataset_key, "harvard", ddir / f"{e['case_id']}.npz", e["case_id"], int(e["uid"]), conds, gate_cfg.to_dict(), ridge_new)
            for e in mf
        ]
    raise ValueError(dataset_key)


def benchmark_runtimes(
    data_root: Path,
    per_domain_gates: dict[str, CleanGateConfig],
    ridge_models: dict[str, dict],
) -> pd.DataFrame:
    hard_cfg = SoftBaseConfig(name="Hard_WTA", rule="hard")
    gff = GFFOriginalRunner()
    rows = []

    for ds_key, dom, subdir, mf_name, cond_idx in (
        ("ixi", "brats", "ixi", "ixi_manifest.json", 4),
        ("ct_mri", "harvard", "ct_mri", "ct_mri_manifest.json", 4),
    ):
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / subdir
        mf = json.loads((REPO_ROOT / "data" / "manifests" / mf_name).read_text(encoding="utf-8"))["included"]
        idxs = np.linspace(0, len(mf) - 1, 5, dtype=int)
        runners = [
            ("A5_hard", SoftBaseRunner.from_frozen_domain(dom, "A5", hard_cfg)),
            ("A5_Soft_oldGate", SoftBaseRunner.from_frozen_domain(dom, "A5", FROZEN_SOFT_BASE_CFG)),
            ("A4_Soft_NewGate", CleanGateSoftRunner.from_domain_params(dom, "A4", per_domain_gates[dom])),
            ("A5_Soft_NewGate", CleanGateSoftRunner.from_domain_params(dom, "A5", per_domain_gates[dom], ridge_model=ridge_models[dom])),
            ("GFF_original", gff),
        ]
        for idx in idxs:
            entry = mf[idx]
            cid = entry["case_id"]
            arr = np.load(ddir / f"{cid}.npz", allow_pickle=False)["pairs"][1]
            rng = np.random.default_rng(SEED_BASE_EXTERNAL + int(entry["uid"]) * 1000 + 50 + cond_idx)
            an = corrupt_modality(arr[0].astype(np.float64), "rician", 0.10, rng)
            bn = corrupt_modality(arr[1].astype(np.float64), "rician", 0.02, rng)
            for mname, fn in runners:
                st = bench_callable(fn, an, bn, warmups=5, repeats=25)
                rows.append(
                    {
                        "dataset": ds_key,
                        "case_id": cid,
                        "shape": "256x256",
                        "method": mname,
                        "mean_ms": float(st["mean_ms"]),
                        "median_ms": float(st["median_ms"]),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-gate-config",
        type=Path,
        default=REPO_ROOT / "results" / "clean_gate_exp" / "frozen_clean_gate_config.json",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "clean_gate_exp" / "frozen_eval",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg_json = json.loads(args.frozen_gate_config.read_text(encoding="utf-8"))
    per_domain_gates = {
        dom: CleanGateConfig.from_dict(cfg_json["per_domain"][dom]["gate"])
        for dom in ("harvard", "brats")
    }
    ridge_models = {dom: cfg_json["per_domain"][dom]["a5_ridge_model"] for dom in ("harvard", "brats")}

    sym = check_symmetry(per_domain_gates, ridge_models, args.data_root)
    print(f"[1/4] Symmetry PASS (max fused diff={sym['max_fused_asymmetry']:.2e})", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("[2/4] Benchmarking single-thread 256x256 CPU runtime...", flush=True)
    tm_cases = benchmark_runtimes(args.data_root, per_domain_gates, ridge_models)
    tm_cases.to_csv(args.out_dir / "timing_per_case_256x256.csv", index=False)
    tm_overall = tm_cases.groupby("method", as_index=False)[["mean_ms", "median_ms"]].mean()
    tm_overall.to_csv(args.out_dir / "timing_summary_overall_256x256.csv", index=False)

    all_m, all_g, all_j, all_b = [], [], [], []
    cohort_domain = {"brats_confirmatory": "brats", "ixi": "brats", "ct_mri": "harvard"}
    print("[3/4] Running single-shot frozen test evaluation across 86 subjects...", flush=True)
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        dom = cohort_domain[ds_key]
        tasks = build_cohort_tasks(ds_key, args.data_root, per_domain_gates[dom], ridge_models[dom])
        t_ds = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, res in enumerate(ex.map(_eval_subject_worker, tasks), start=1):
                all_m.extend(res["metrics"])
                all_g.extend(res["gates"])
                all_j.extend(res["jumps"])
                all_b.extend(res["bias"])
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"    [{ds_key}] {idx}/{len(tasks)} subjects done", flush=True)
        print(f"  Completed {ds_key} in {time.perf_counter() - t_ds:.1f}s", flush=True)

    mdf = pd.DataFrame(all_m)
    gdf = pd.DataFrame(all_g)
    jdf = pd.DataFrame(all_j)
    bdf = pd.DataFrame(all_b)

    # Aggregate patient-level overall & clean scores
    cond_df = mdf.groupby(["dataset", "case_id", "method", "group", "condition"], as_index=False)[METRIC_COLS].mean()
    new_only = cond_df[cond_df.method.isin(["A4_Soft_NewGate", "A5_Soft_NewGate"])]
    ov_patient_new = new_only.groupby(["dataset", "case_id", "method"], as_index=False)[METRIC_COLS].mean()
    clean_patient_all = cond_df[cond_df.group == "clean"].groupby(["dataset", "case_id", "method"], as_index=False)[METRIC_COLS].mean()

    # Load saved soft_base_exp patient scores (A5_hard, A5_Soft) for exact paired comparisons
    soft_eval_dir = REPO_ROOT / "results" / "soft_base_exp" / "frozen_eval"
    ov_patient_old = pd.read_csv(soft_eval_dir / "patient_overall_scores.csv")
    ov_patient_old = ov_patient_old[ov_patient_old.method.isin(["A5_hard", "A5_Soft"])].replace({"A5_Soft": "A5_Soft_oldGate"})
    clean_patient_old = pd.read_csv(soft_eval_dir / "patient_clean_scores.csv")
    clean_patient_old = clean_patient_old[clean_patient_old.method.isin(["A5_hard", "A5_Soft"])].replace({"A5_Soft": "A5_Soft_oldGate"})

    ov_patient = pd.concat([ov_patient_old, ov_patient_new], ignore_index=True)
    clean_patient = pd.concat([clean_patient_old, clean_patient_all], ignore_index=True)

    ov_patient.to_csv(args.out_dir / "patient_overall_scores.csv", index=False)
    clean_patient.to_csv(args.out_dir / "patient_clean_scores.csv", index=False)

    ov_summary = ov_patient.groupby(["dataset", "method"], as_index=False)[METRIC_COLS].mean()
    clean_summary = clean_patient.groupby(["dataset", "method"], as_index=False)[METRIC_COLS].mean()
    ov_summary.to_csv(args.out_dir / "overall_summary.csv", index=False)
    clean_summary.to_csv(args.out_dir / "clean_summary.csv", index=False)

    # Gate activation summary (overall cohort + per modality)
    gate_source = (
        gdf.groupby(["dataset", "gate", "group", "source"], as_index=False)[["noise_proxy", "gate_exceeded", "filter_active"]]
        .mean()
    )
    gate_cohort_clean = (
        gdf[gdf.group == "clean"]
        .groupby(["dataset", "gate"], as_index=False)[["noise_proxy", "gate_exceeded", "filter_active"]]
        .mean()
    )
    gate_source.to_csv(args.out_dir / "gate_activation_by_source.csv", index=False)
    gate_cohort_clean.to_csv(args.out_dir / "gate_activation_clean_cohort.csv", index=False)

    # Jumps & bias summaries
    j_summary = (
        jdf.groupby(["dataset", "case_id", "method"], as_index=False)[["switch_mean_abs_base_jump", "switch_mean_abs_fused_jump"]]
        .mean()
        .groupby(["dataset", "method"], as_index=False)[["switch_mean_abs_base_jump", "switch_mean_abs_fused_jump"]]
        .mean()
    )
    b_summary = (
        bdf.groupby(["dataset", "case_id", "condition", "method"], as_index=False)[["noisy_weight_mean", "noisy_frac_gt_0.5"]]
        .mean()
        .groupby(["dataset", "case_id", "method"], as_index=False)[["noisy_weight_mean", "noisy_frac_gt_0.5"]]
        .mean()
        .groupby(["dataset", "method"], as_index=False)[["noisy_weight_mean", "noisy_frac_gt_0.5"]]
        .mean()
    )
    j_summary.to_csv(args.out_dir / "switch_boundary_jump_summary.csv", index=False)
    b_summary.to_csv(args.out_dir / "asymmetric_bias_summary.csv", index=False)

    # Paired statistics (Holm-corrected within each (regime, dataset) family)
    stat_rows = []
    for regime_label, ptable, contrasts in (
        (
            "overall",
            ov_patient,
            [
                ("A5_Soft_NewGate", "A4_Soft_NewGate"),
                ("A5_Soft_NewGate", "A5_Soft_oldGate"),
                ("A5_Soft_NewGate", "A5_hard"),
                ("A4_Soft_NewGate", "A5_Soft_oldGate"),
                ("A4_Soft_NewGate", "A5_hard"),
            ],
        ),
        (
            "clean",
            clean_patient,
            [
                ("A5_Soft_NewGate", "A4_Soft_NewGate"),
                ("A5_Soft_NewGate", "A5_Soft_oldGate"),
                ("A5_Soft_NewGate", "A5_hard"),
                ("A5_Soft_NewGate", "GFF_original"),
                ("A4_Soft_NewGate", "GFF_original"),
            ],
        ),
    ):
        for ds_key, sub in ptable.groupby("dataset"):
            family = []
            for ma, mb in contrasts:
                for mk in METRIC_COLS:
                    xa = sub[sub.method == ma].set_index("case_id")[mk].to_dict()
                    xb = sub[sub.method == mb].set_index("case_id")[mk].to_dict()
                    assert xa.keys() == xb.keys()
                    family.append(
                        {
                            "regime": regime_label,
                            "dataset": ds_key,
                            "metric": mk,
                            **paired_stats(xa, xb, f"{ma} minus {mb}"),
                        }
                    )
            stat_rows.extend(apply_holm_correction(family, p_key="wilcoxon_p", out_key="holm_p"))

    pd.DataFrame(stat_rows).to_csv(args.out_dir / "paired_statistics.csv", index=False)

    # Build master comparison table (6 methods: A5_hard, A5_Soft_oldGate, A4_Soft_NewGate, A5_Soft_NewGate, GFF_original, SwinFusion_Med)
    tbl_dir = REPO_ROOT / "results" / "tables"
    tim_dir = REPO_ROOT / "results" / "timing"
    p4a_brats_ov = pd.read_csv(tbl_dir / "phase4a_brats_overall_summary.csv")
    p4a_brats_reg = pd.read_csv(tbl_dir / "phase4a_brats_regime_summary.csv")
    p3b_ixi_ov = pd.read_csv(tbl_dir / "phase3b_ixi_overall.csv")
    p3b_ixi_cl = pd.read_csv(tbl_dir / "phase3b_ixi_clean.csv")
    p3b_ct_ov = pd.read_csv(tbl_dir / "phase3b_ct_mri_overall.csv")
    p3b_ct_cl = pd.read_csv(tbl_dir / "phase3b_ct_mri_clean.csv")
    p3b_tm = pd.read_csv(tim_dir / "phase3b_timing_benchmark.csv").set_index("method")

    soft_j = pd.read_csv(soft_eval_dir / "switch_boundary_jump_summary.csv")
    soft_b = pd.read_csv(soft_eval_dir / "asymmetric_bias_overall_summary.csv")
    tm_map = tm_overall.set_index("method")["mean_ms"].to_dict()

    master_rows = []
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        for method in ("A5_hard", "A5_Soft_oldGate", "A4_Soft_NewGate", "A5_Soft_NewGate", "GFF_original", "SwinFusion_Med"):
            if method == "SwinFusion_Med" and ds_key == "brats_confirmatory":
                continue
            rec: dict[str, Any] = {"dataset": ds_key, "method": method}

            if method in ("A5_hard", "A5_Soft_oldGate", "A4_Soft_NewGate", "A5_Soft_NewGate"):
                ro = ov_summary[(ov_summary.dataset == ds_key) & (ov_summary.method == method)].iloc[0]
                rc = clean_summary[(clean_summary.dataset == ds_key) & (clean_summary.method == method)].iloc[0]
                if method in ("A4_Soft_NewGate", "A5_Soft_NewGate"):
                    rj = j_summary[(j_summary.dataset == ds_key) & (j_summary.method == method)].iloc[0]
                    rb = b_summary[(b_summary.dataset == ds_key) & (b_summary.method == method)].iloc[0]
                    g_key = "NewGate_A4" if method == "A4_Soft_NewGate" else "NewGate_A5"
                    rg = gate_cohort_clean[(gate_cohort_clean.dataset == ds_key) & (gate_cohort_clean.gate == g_key)].iloc[0]
                    rec["clean_gate_act_pct"] = 100.0 * float(rg["gate_exceeded"])
                else:
                    orig_m = "A5_hard" if method == "A5_hard" else "A5_Soft"
                    rj = soft_j[(soft_j.dataset == ds_key) & (soft_j.method == orig_m)].iloc[0]
                    rb = soft_b[(soft_b.dataset == ds_key) & (soft_b.method == orig_m)].iloc[0]
                    rg = gate_cohort_clean[(gate_cohort_clean.dataset == ds_key) & (gate_cohort_clean.gate == "OldGate_A4")].iloc[0]
                    rec["clean_gate_act_pct"] = 100.0 * float(rg["gate_exceeded"])
                rec["switch_base_jump"] = float(rj["switch_mean_abs_base_jump"])
                rec["switch_fused_jump"] = float(rj["switch_mean_abs_fused_jump"])
                rec["asym_noisy_weight"] = float(rb["noisy_weight_mean"])
                rec["runtime_256_ms"] = f"{float(tm_map[method]):.2f} (CPU)"
            elif method == "GFF_original":
                if ds_key == "brats_confirmatory":
                    ro = p4a_brats_ov[p4a_brats_ov.method == "GFF_original"].iloc[0]
                    rc = p4a_brats_reg[(p4a_brats_reg.group == "clean") & (p4a_brats_reg.method == "GFF_original")].iloc[0]
                elif ds_key == "ixi":
                    ro = p3b_ixi_ov[p3b_ixi_ov.method == "GFF_original"].iloc[0]
                    rc = p3b_ixi_cl[p3b_ixi_cl.method == "GFF_original"].iloc[0]
                else:
                    ro = p3b_ct_ov[p3b_ct_ov.method == "GFF_original"].iloc[0]
                    rc = p3b_ct_cl[p3b_ct_cl.method == "GFF_original"].iloc[0]
                rj = soft_j[(soft_j.dataset == ds_key) & (soft_j.method == "GFF_original")].iloc[0]
                rec["clean_gate_act_pct"] = None
                rec["switch_base_jump"] = None
                rec["switch_fused_jump"] = float(rj["switch_mean_abs_fused_jump"])
                rec["asym_noisy_weight"] = None
                rec["runtime_256_ms"] = f"{float(tm_map['GFF_original']):.2f} (CPU)"
            else:
                if ds_key == "ixi":
                    ro = p3b_ixi_ov[p3b_ixi_ov.method == "SwinFusion_Med"].iloc[0]
                    rc = p3b_ixi_cl[p3b_ixi_cl.method == "SwinFusion_Med"].iloc[0]
                else:
                    ro = p3b_ct_ov[p3b_ct_ov.method == "SwinFusion_Med"].iloc[0]
                    rc = p3b_ct_cl[p3b_ct_cl.method == "SwinFusion_Med"].iloc[0]
                rec["clean_gate_act_pct"] = None
                rec["switch_base_jump"] = None
                rec["switch_fused_jump"] = None
                rec["asym_noisy_weight"] = None
                rec["runtime_256_ms"] = f"{float(p3b_tm.loc['SwinFusion_Med', 'mean_ms']):.2f} (CUDA)"

            for k in METRIC_COLS:
                rec[f"overall_{k}"] = float(ro[k])
                rec[f"clean_{k}"] = float(rc[k])
            master_rows.append(rec)

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(args.out_dir / "master_comparison_table.csv", index=False)
    print(f"[4/4] Frozen evaluation complete in {time.perf_counter() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
