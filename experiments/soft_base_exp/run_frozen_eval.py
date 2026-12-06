"""Step 4 & 5: Frozen evaluation of winning soft-base GF-Ridge variants.

Evaluates A4-Soft and A5-Soft (alongside hard A4/A5 parity baselines) on:
  - Disjoint BraTS confirmatory test cohort (16 subjects)
  - External IXI T1/T2 cohort (35 subjects)
  - External CT-MRI cohort (35 subjects)

Uses exact Phase 1.9 / Phase 2 deterministic noise seeds, subject-level paired
statistics (Wilcoxon signed-rank, paired bootstrap 95% CI seed=771, Holm
correction), Phase 4B switch-boundary intensity jump decomposition, asymmetric
noisy-source weight bias, and single-thread CPU timing on 256x256 pairs.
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
for _p in (REPO_ROOT, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from soft_base import (
    SoftBaseConfig,
    SoftBaseRunner,
    compute_b2_scores,
    compute_base_weights_from_scores,
    verify_frozen_sha256,
)
from test_symmetry import run_symmetry_and_parity_checks
from src.baselines import GFFOriginalRunner
from src.evaluation.runtime_benchmark import bench_callable
from src.evaluation.statistical_tests import apply_holm_correction, paired_stats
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
    w_method: np.ndarray | None,
    ba: np.ndarray,
    bb: np.ndarray,
    base: np.ndarray | None,
    fused: np.ndarray,
    fg: np.ndarray,
) -> dict[str, float]:
    """Compute Phase 4B edge jumps at the exact hard-WTA switch boundaries."""
    sw_base_sum = 0.0
    sw_fused_sum = 0.0
    sw_term_sum = 0.0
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
        df = np.abs(fused[r_t] - fused[l_t])
        if sw_mask.any():
            sw_fused_sum += float(df[sw_mask].sum())
            if base is not None:
                db = np.abs(base[r_t] - base[l_t])
                sw_base_sum += float(db[sw_mask].sum())
            if w_method is not None:
                dw = w_method[r_t] - w_method[l_t]
                switch = dw * ((ba[r_t] + ba[l_t] - bb[r_t] - bb[l_t]) / 2.0)
                sw_term_sum += float(np.abs(switch[sw_mask]).sum())
            sw_count += int(sw_mask.sum())
        if valid.any():
            fg_fused_sum += float(df[valid].sum())
            fg_count += int(valid.sum())

    return {
        "switch_edges": sw_count,
        "switch_mean_abs_base_jump": sw_base_sum / sw_count if (sw_count > 0 and base is not None) else np.nan,
        "switch_mean_abs_fused_jump": sw_fused_sum / sw_count if sw_count > 0 else np.nan,
        "switch_mean_abs_switch_term": sw_term_sum / sw_count if (sw_count > 0 and w_method is not None) else np.nan,
        "fg_mean_abs_fused_jump": fg_fused_sum / fg_count if fg_count > 0 else np.nan,
    }


def _eval_test_subject_worker(payload: tuple) -> dict[str, list[dict[str, Any]]]:
    dataset_key, domain, npz_path, case_id, uid, conditions, soft_cfg_dict = payload
    soft_cfg = SoftBaseConfig.from_dict(soft_cfg_dict)
    hard_cfg = SoftBaseConfig(name="Hard_WTA", rule="hard")

    cfg_dom = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]
    p = cfg_dom["params"]
    ridge_model = cfg_dom["a5_ridge_model"]
    gff_runner = GFFOriginalRunner()

    pairs = np.load(npz_path, allow_pickle=False)["pairs"]
    ds_offset = 1_000_000 if dataset_key == "ct_mri" else 0

    metric_rows: list[dict[str, Any]] = []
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
                feats = pair.fast_features()
                s1, s2 = compute_b2_scores(
                    pair.ba, pair.bb, feats, gamma=p["gamma"], tau_n=p["tau_n"], base_win=p["base_win"]
                )
                det_a4, _, _ = compute_ablation_detail(
                    pair, "guided_gated", kappa=p["kappa"], tau_n=p["tau_n"], gf_win=p["gf_win"], features=feats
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

                base_hard, w_hard = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, hard_cfg)
                base_soft, w_soft = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, soft_cfg)
                fg_noisy = (pair.ba > 0.05) | (pair.bb > 0.05)

                variants = [
                    ("A4_hard", base_hard, w_hard, det_a4),
                    ("A5_hard", base_hard, w_hard, det_a5),
                    ("A4_Soft", base_soft, w_soft, det_a4),
                    ("A5_Soft", base_soft, w_soft, det_a5),
                ]
                for mname, base_arr, w1, det_arr in variants:
                    fused = np.clip(base_arr + det_arr, 0.0, 1.0)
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
                        jm = switch_jump_decomposition(w_hard, w1, pair.ba, pair.bb, base_arr, fused, fg_clean)
                        jump_rows.append(
                            {
                                "dataset": dataset_key,
                                "case_id": case_id,
                                "slice_index": slice_idx,
                                "method": mname,
                                **jm,
                            }
                        )
                    if noisier in ("A", "B") and fg_noisy.any():
                        w_noisy = w1[fg_noisy] if noisier == "A" else (1.0 - w1[fg_noisy])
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

                if cond_idx == 0:
                    fused_gff = gff_runner(an, bn)
                    jm_gff = switch_jump_decomposition(w_hard, None, pair.ba, pair.bb, None, fused_gff, fg_clean)
                    jump_rows.append(
                        {
                            "dataset": dataset_key,
                            "case_id": case_id,
                            "slice_index": slice_idx,
                            "method": "GFF_original",
                            **jm_gff,
                        }
                    )

    return {"metrics": metric_rows, "jumps": jump_rows, "bias": bias_rows}


def build_cohort_tasks(
    dataset_key: str,
    data_root: Path,
    soft_cfg: SoftBaseConfig,
) -> list[tuple]:
    if dataset_key == "brats_confirmatory":
        ddir = data_root / "fuzzy_fusion" / "data_brats_confirmatory"
        split = json.loads((REPO_ROOT / "data" / "manifests" / "brats_confirmatory_split.json").read_text(encoding="utf-8"))
        cases = sorted(split["confirmatory"])
        assert len(cases) == 16
        return [
            (dataset_key, "brats", ddir / f"{cid}.npz", cid, int(cid.split("_")[1]), BRATS_CONDITIONS, soft_cfg.to_dict())
            for cid in cases
        ]
    if dataset_key == "ixi":
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / "ixi"
        mf = json.loads((REPO_ROOT / "data" / "manifests" / "ixi_manifest.json").read_text(encoding="utf-8"))["included"]
        conds = [{**c, "repeats": 1} for c in get_external_noise_conditions("ixi")]
        assert len(mf) == 35
        return [
            (dataset_key, "brats", ddir / f"{e['case_id']}.npz", e["case_id"], int(e["uid"]), conds, soft_cfg.to_dict())
            for e in mf
        ]
    if dataset_key == "ct_mri":
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / "ct_mri"
        mf = json.loads((REPO_ROOT / "data" / "manifests" / "ct_mri_manifest.json").read_text(encoding="utf-8"))["included"]
        conds = [{**c, "repeats": 1} for c in get_external_noise_conditions("ct_mri")]
        assert len(mf) == 35
        return [
            (dataset_key, "harvard", ddir / f"{e['case_id']}.npz", e["case_id"], int(e["uid"]), conds, soft_cfg.to_dict())
            for e in mf
        ]
    raise ValueError(f"Unknown dataset_key: {dataset_key}")


def benchmark_frozen_runtimes(data_root: Path, per_domain_cfgs: dict[str, SoftBaseConfig]) -> pd.DataFrame:
    """Measure single-thread CPU latency (ms per 256x256 pair) across 5 IXI + 5 CT-MRI cases."""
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
            ("A4_hard", SoftBaseRunner.from_frozen_domain(dom, "A4", hard_cfg)),
            ("A5_hard", SoftBaseRunner.from_frozen_domain(dom, "A5", hard_cfg)),
            ("A4_Soft", SoftBaseRunner.from_frozen_domain(dom, "A4", per_domain_cfgs[dom])),
            ("A5_Soft", SoftBaseRunner.from_frozen_domain(dom, "A5", per_domain_cfgs[dom])),
            ("GFF_original", gff),
        ]
        for idx in idxs:
            entry = mf[idx]
            cid = entry["case_id"]
            arr = np.load(ddir / f"{cid}.npz", allow_pickle=False)["pairs"][1]
            rng = np.random.default_rng(SEED_BASE_EXTERNAL + int(entry["uid"]) * 1000 + 50 + cond_idx)
            an = corrupt_modality(arr[0].astype(np.float64), "rician", 0.10, rng)
            bn = corrupt_modality(arr[1].astype(np.float64), "rician", 0.02, rng)
            assert an.shape == (256, 256)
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
    df = pd.DataFrame(rows)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-soft-config",
        type=Path,
        default=REPO_ROOT / "results" / "soft_base_exp" / "frozen_soft_base_config.json",
        help="Path to frozen soft-base config JSON selected on dev.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project",
        help="Root directory containing fuzzy_fusion/ and fuzzy_fusion_phase2/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "soft_base_exp" / "frozen_eval",
        help="Output directory for frozen evaluation.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Worker processes.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    frozen_soft = json.loads(args.frozen_soft_config.read_text(encoding="utf-8"))
    per_domain_cfgs = {
        dom: SoftBaseConfig.from_dict(frozen_soft["per_domain"][dom])
        for dom in ("brats", "harvard")
    }
    sha = verify_frozen_sha256()
    print(f"[1/5] Frozen Phase 1.9 SHA256 verified: {sha}", flush=True)
    print(f"      Frozen soft base: brats={per_domain_cfgs['brats'].name}, harvard={per_domain_cfgs['harvard'].name}", flush=True)

    # Symmetry check on winning configs + Hard_WTA
    sym = run_symmetry_and_parity_checks(
        configs=[SoftBaseConfig("Hard_WTA", "hard"), per_domain_cfgs["brats"], per_domain_cfgs["harvard"]],
        data_root=args.data_root,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "symmetry_check_frozen.json").write_text(json.dumps(sym, indent=2), encoding="utf-8")
    print(f"[2/5] Symmetry check PASS (max fused diff={sym['max_overall_fused_asymmetry']:.2e})", flush=True)

    print("[3/5] Benchmarking single-thread CPU runtime (256x256)...", flush=True)
    timing_cases = benchmark_frozen_runtimes(args.data_root, per_domain_cfgs)
    timing_cases.to_csv(args.out_dir / "timing_per_case_256x256.csv", index=False)
    timing_summary = timing_cases.groupby(["dataset", "method"], as_index=False)[["mean_ms", "median_ms"]].mean()
    timing_overall = timing_cases.groupby(["method"], as_index=False)[["mean_ms", "median_ms"]].mean()
    timing_summary.to_csv(args.out_dir / "timing_summary_by_dataset.csv", index=False)
    timing_overall.to_csv(args.out_dir / "timing_summary_overall_256x256.csv", index=False)

    all_metrics, all_jumps, all_bias = [], [], []
    cohort_domain = {"brats_confirmatory": "brats", "ixi": "brats", "ct_mri": "harvard"}
    print("[4/5] Running frozen test evaluation on BraTS (16), IXI (35), CT-MRI (35)...", flush=True)
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        t_ds = time.perf_counter()
        tasks = build_cohort_tasks(ds_key, args.data_root, per_domain_cfgs[cohort_domain[ds_key]])
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, res in enumerate(ex.map(_eval_test_subject_worker, tasks), start=1):
                all_metrics.extend(res["metrics"])
                all_jumps.extend(res["jumps"])
                all_bias.extend(res["bias"])
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"    [{ds_key}] {idx}/{len(tasks)} subjects done", flush=True)
        print(f"  Completed {ds_key} in {time.perf_counter() - t_ds:.1f}s", flush=True)

    mdf = pd.DataFrame(all_metrics)
    jdf = pd.DataFrame(all_jumps)
    bdf = pd.DataFrame(all_bias)

    # Condition-mean -> Patient-level overall & clean-only aggregation
    cond_df = mdf.groupby(["dataset", "case_id", "method", "group", "condition"], as_index=False)[METRIC_COLS].mean()
    ov_patient = cond_df.groupby(["dataset", "case_id", "method"], as_index=False)[METRIC_COLS].mean()
    clean_patient = cond_df[cond_df.group == "clean"].groupby(["dataset", "case_id", "method"], as_index=False)[METRIC_COLS].mean()
    regime_patient = cond_df.groupby(["dataset", "case_id", "group", "method"], as_index=False)[METRIC_COLS].mean()

    ov_patient.to_csv(args.out_dir / "patient_overall_scores.csv", index=False)
    clean_patient.to_csv(args.out_dir / "patient_clean_scores.csv", index=False)
    regime_patient.to_csv(args.out_dir / "patient_regime_scores.csv", index=False)

    ov_summary = ov_patient.groupby(["dataset", "method"], as_index=False)[METRIC_COLS].mean()
    clean_summary = clean_patient.groupby(["dataset", "method"], as_index=False)[METRIC_COLS].mean()
    regime_summary = regime_patient.groupby(["dataset", "group", "method"], as_index=False)[METRIC_COLS].mean()

    ov_summary.to_csv(args.out_dir / "overall_summary.csv", index=False)
    clean_summary.to_csv(args.out_dir / "clean_summary.csv", index=False)
    regime_summary.to_csv(args.out_dir / "regime_summary.csv", index=False)

    # Switch-boundary jump summary
    j_patient = jdf.groupby(["dataset", "case_id", "method"], as_index=False)[
        ["switch_mean_abs_base_jump", "switch_mean_abs_fused_jump", "switch_mean_abs_switch_term", "fg_mean_abs_fused_jump"]
    ].mean()
    j_summary = j_patient.groupby(["dataset", "method"], as_index=False)[
        ["switch_mean_abs_base_jump", "switch_mean_abs_fused_jump", "switch_mean_abs_switch_term", "fg_mean_abs_fused_jump"]
    ].mean()
    j_summary.to_csv(args.out_dir / "switch_boundary_jump_summary.csv", index=False)

    # Asymmetric bias summary
    b_cond = bdf.groupby(["dataset", "case_id", "condition", "method"], as_index=False)[
        ["noisy_weight_mean", "noisy_frac_gt_0.5"]
    ].mean()
    b_patient = b_cond.groupby(["dataset", "case_id", "method"], as_index=False)[
        ["noisy_weight_mean", "noisy_frac_gt_0.5"]
    ].mean()
    b_summary = b_patient.groupby(["dataset", "method"], as_index=False)[
        ["noisy_weight_mean", "noisy_frac_gt_0.5"]
    ].mean()
    b_cond_summary = b_cond.groupby(["dataset", "condition", "method"], as_index=False)[
        ["noisy_weight_mean", "noisy_frac_gt_0.5"]
    ].mean()
    b_summary.to_csv(args.out_dir / "asymmetric_bias_overall_summary.csv", index=False)
    b_cond_summary.to_csv(args.out_dir / "asymmetric_bias_by_condition.csv", index=False)

    # Exact parity checks against saved Phase 4A & Phase 4B baselines
    print("[5/5] Verifying parity with archived baselines & computing paired statistics...", flush=True)
    p4a_brats = pd.read_csv(REPO_ROOT / "results" / "tables" / "phase4a_brats_overall_summary.csv")
    p4a_ext = pd.read_csv(REPO_ROOT / "results" / "tables" / "phase4a_external_overall_summary.csv")
    p4a_all = pd.concat([p4a_brats, p4a_ext], ignore_index=True)
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        for m_new, m_old in (("A4_hard", "A4_B2_GF_Gated"), ("A5_hard", "A5_B2_GF_Ridge")):
            row_new = ov_summary[(ov_summary.dataset == ds_key) & (ov_summary.method == m_new)].iloc[0]
            row_old = p4a_all[(p4a_all.dataset == ds_key) & (p4a_all.method == m_old)].iloc[0]
            for mk in METRIC_COLS:
                diff = abs(float(row_new[mk]) - float(row_old[mk]))
                assert diff < 1e-6, f"Archive parity failed for {ds_key}/{m_new}/{mk}: diff={diff}"

    p4b = pd.read_csv(REPO_ROOT / "results" / "tables" / "phase4b_source_map_cohort_summary.csv")
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        row_j = j_summary[(j_summary.dataset == ds_key) & (j_summary.method == "A5_hard")].iloc[0]
        row_p4b = p4b[p4b.dataset == ds_key].iloc[0]
        for col in ("switch_mean_abs_base_jump", "switch_mean_abs_fused_jump"):
            diff = abs(float(row_j[col]) - float(row_p4b[col]))
            assert diff < 1e-10, f"Phase 4B jump parity failed for {ds_key}/{col}: diff={diff}"
    print("  Archive parity PASS (<1e-6 metrics, <1e-10 switch jumps)!", flush=True)

    # Subject-level paired statistics: A5_Soft vs A5_hard and A4_Soft vs A4_hard (overall & clean)
    stat_rows = []
    for regime_label, ptable in (("overall", ov_patient), ("clean", clean_patient)):
        for ds_key, sub in ptable.groupby("dataset"):
            family = []
            for ma, mb in (("A5_Soft", "A5_hard"), ("A4_Soft", "A4_hard")):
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

    # Also paired stats for switch-boundary jump & asymmetric noisy weight (A5_Soft vs A5_hard)
    for ds_key, sub in j_patient.groupby("dataset"):
        xa = sub[sub.method == "A5_Soft"].set_index("case_id")["switch_mean_abs_fused_jump"].to_dict()
        xb = sub[sub.method == "A5_hard"].set_index("case_id")["switch_mean_abs_fused_jump"].to_dict()
        stat_rows.append({"regime": "clean_switch_jump", "dataset": ds_key, "metric": "switch_fused_jump", **paired_stats(xa, xb, "A5_Soft minus A5_hard"), "holm_p": np.nan})
        xa_b = sub[sub.method == "A5_Soft"].set_index("case_id")["switch_mean_abs_base_jump"].to_dict()
        xb_b = sub[sub.method == "A5_hard"].set_index("case_id")["switch_mean_abs_base_jump"].to_dict()
        stat_rows.append({"regime": "clean_switch_jump", "dataset": ds_key, "metric": "switch_base_jump", **paired_stats(xa_b, xb_b, "A5_Soft minus A5_hard"), "holm_p": np.nan})

    for ds_key, sub in b_patient.groupby("dataset"):
        xa = sub[sub.method == "A5_Soft"].set_index("case_id")["noisy_weight_mean"].to_dict()
        xb = sub[sub.method == "A5_hard"].set_index("case_id")["noisy_weight_mean"].to_dict()
        stat_rows.append({"regime": "asymmetric_bias", "dataset": ds_key, "metric": "noisy_weight_mean", **paired_stats(xa, xb, "A5_Soft minus A5_hard"), "holm_p": np.nan})

    pd.DataFrame(stat_rows).to_csv(args.out_dir / "paired_statistics.csv", index=False)
    print(f"Frozen evaluation complete in {time.perf_counter() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
