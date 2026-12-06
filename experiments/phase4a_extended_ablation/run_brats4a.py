"""Phase 4A: Extended Ablation & Gate Diagnostics Runner (Confirmatory BraTS n=16).

Evaluates Patel_original, GFF_original, A1_LV_Raw, A2_B2_Raw, A3_B2_GF_Ungated,
A4_B2_GF_Gated, A4_gamma0, and A5_B2_GF_Ridge on the locked confirmatory BraTS cohort
(or runs a fast synthetic smoke / archived CSV parity check without external scans).

Uses frozen Phase 1.9 parameters (`SHA256 = a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`)
and repository-relative paths under `configs/`, `data/`, and `results/`.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT,
    REPO_ROOT / "experiments" / "phase2_external_validation",
    REPO_ROOT / "experiments" / "phase1_model_development",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import phase2_core as p2
from phase1_common import BenchmarkSpec, iter_case_instances
from src.evaluation import METRIC_KEYS, EdgeMetric, apply_holm_correction, compute_all_metrics, paired_stats
from src.fusion import EPS, FROZEN_CONFIG_SHA256, AblationRunner, FusionPair, modality_feature_vector, predict_linear

BRATS_CONDITIONS = [
    ("clean", 0.0, 0.0),
    ("both_2pct", 0.02, 0.02),
    ("both_5pct", 0.05, 0.05),
    ("both_10pct", 0.10, 0.10),
    ("T1_high", 0.10, 0.02),
    ("T2_high", 0.02, 0.10),
]

PHASE4A_CONTRASTS = [
    ("A2_B2_Raw", "A1_LV_Raw"),
    ("A3_B2_GF_Ungated", "A2_B2_Raw"),
    ("A4_B2_GF_Gated", "A3_B2_GF_Ungated"),
    ("A5_B2_GF_Ridge", "A4_B2_GF_Gated"),
    ("A4_B2_GF_Gated", "A4_gamma0"),
    ("A4_B2_GF_Gated", "A2_B2_Raw"),
]


def runners_for(domain: str) -> dict[str, Any]:
    """Build extended Phase 4A ablation runners using frozen Phase 1.9 hyperparameters."""
    cfg = p2.FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]
    params = cfg["params"]
    runners = dict(p2.build_phase2_runners(domain))
    for name in ("A2_B2_Raw", "A3_B2_GF_Ungated"):
        runners[name] = AblationRunner.from_variant(name, **params)
    runners["A4_gamma0"] = AblationRunner.from_variant("A4_B2_GF_Gated", **{**params, "gamma": 0.0})
    return runners


def brats_instances(brats_spec: BenchmarkSpec, case: str):
    """Yield exact deterministic confirmatory BraTS slice and corruption instances."""
    for si, ci, name, rep, seed, a, b, an, bn in iter_case_instances(brats_spec, case):
        group = "clean" if ci == 0 else ("prev_symmetric" if ci <= 3 else "prev_asymmetric")
        noisier = "A" if name == "T1_high" else ("B" if name == "T2_high" else None)
        yield si, name, group, rep, seed, noisier, a, b, an, bn


def evaluate_case(ds: str, case: str, domain: str, instances) -> dict[str, list[dict[str, Any]]]:
    """Evaluate all 8 ablation comparators, B2 gate diagnostics, and asymmetric bias on one subject."""
    runners = runners_for(domain)
    params = p2.FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]
    model = runners["A5_B2_GF_Ridge"].ridge_model
    metrics, bias, gate = [], [], []

    for si, name, group, rep, seed, noisier, a, b, an, bn in instances:
        record = {
            "dataset": ds,
            "case_id": case,
            "slice_index": si,
            "condition": name,
            "group": group,
            "repeat": rep,
            "seed": seed,
        }
        clean_edge = EdgeMetric(a, b)
        noisy_edge = EdgeMetric(an, bn)
        pair = FusionPair(an, bn)
        fa, fb = pair.fast_features()
        fg = (pair.ba > 0.05) | (pair.bb > 0.05)

        for j, (fi, fj) in enumerate(((fa, fb), (fb, fa))):
            for variant in ("A4", "A5"):
                tau = params["tau_n"] if variant == "A4" else model.get("noise_floor", params["tau_n"])
                excess = max(0.0, fi[0] - tau)
                kappa = (
                    params["kappa"] if variant == "A4" else predict_linear(model, modality_feature_vector(fi, fj))
                ) if excess > 0 else 0.0
                eps = (kappa * excess) ** 2
                src_name = ("CT" if ds == "ct_mri" else "T1") if j == 0 else ("MRI" if ds == "ct_mri" else "T2")
                gate.append(
                    {
                        **record,
                        "source": src_name,
                        "variant": variant,
                        "noise_proxy": float(fi[0]),
                        "tau": float(tau),
                        "excess": float(excess),
                        "kappa": float(kappa),
                        "epsilon": float(eps),
                        "gate_exceeded": int(excess > 0),
                        "filter_active": int(eps > EPS),
                    }
                )

        for method, runner in runners.items():
            if hasattr(runner, "fuse_with_weights"):
                fused, w = runner.fuse_with_weights(an, bn)
            else:
                fused, w = runner(an, bn), None
            for reference, x, y, edge in (("clean", a, b, clean_edge), ("noisy", an, bn, noisy_edge)):
                metrics.append({**record, "method": method, "reference": reference, **compute_all_metrics(x, y, fused, edge)})
            if w is not None and noisier in ("A", "B") and fg.any():
                w_noisy = w[fg] if noisier == "A" else 1.0 - w[fg]
                bias.append(
                    {
                        **record,
                        "method": method,
                        "noisy_weight_mean": float(w_noisy.mean()),
                        "noisy_frac_gt_0.5": float((w_noisy > 0.5).mean()),
                    }
                )
    return {"metrics": metrics, "bias": bias, "gate": gate}


def _export_statistics_and_gate_outputs(
    frames: dict[str, pd.DataFrame],
    overall: pd.DataFrame,
    regimes: pd.DataFrame,
    out_dir: Path,
    run_full_stats: bool = True,
) -> None:
    """Export Phase 4A overall/regime summaries, paired Holm statistics, gate stats, and noise proxy plots."""
    clean = overall[overall.reference == "clean"]
    clean.groupby(["dataset", "method"])[METRIC_KEYS].mean().to_csv(out_dir / "overall_summary.csv")
    regimes[regimes.reference == "clean"].groupby(["dataset", "group", "method"])[METRIC_KEYS].mean().to_csv(
        out_dir / "regime_summary.csv"
    )

    if run_full_stats:
        records = []
        for ds, table in clean.groupby("dataset"):
            family = []
            for a, b in PHASE4A_CONTRASTS:
                for metric in ("qabf", "nmi", "ssim", "ms_ssim", "vif", "fmi_grad"):
                    x = table[table.method == a].set_index("case_id")[metric].to_dict()
                    y = table[table.method == b].set_index("case_id")[metric].to_dict()
                    assert x.keys() == y.keys()
                    family.append({"dataset": ds, "metric": metric, **paired_stats(x, y, f"{a} minus {b}")})
            records.extend(apply_holm_correction(family))
        pd.DataFrame(records).to_csv(out_dir / "paired_statistics.csv", index=False)

        clean_regime = regimes[(regimes.reference == "clean") & (regimes.group == "clean")]
        clean_records = []
        for ds, table in clean_regime.groupby("dataset"):
            family = []
            for metric in ("qabf", "ssim", "vif"):
                x = table[table.method == "A4_B2_GF_Gated"].set_index("case_id")[metric].to_dict()
                y = table[table.method == "A2_B2_Raw"].set_index("case_id")[metric].to_dict()
                assert x.keys() == y.keys()
                family.append({"dataset": ds, "metric": metric, **paired_stats(x, y, "A4 minus A2 on unperturbed images")})
            clean_records.extend(apply_holm_correction(family))
        pd.DataFrame(clean_records).to_csv(out_dir / "clean_filter_effect.csv", index=False)

    gate = frames["gate"]
    gkeys = ["dataset", "case_id", "source", "variant", "group", "condition"]
    gate_patient = gate.groupby(gkeys, as_index=False)[["noise_proxy", "gate_exceeded", "filter_active", "epsilon"]].mean()
    gate_summary = gate_patient.groupby(["dataset", "source", "variant", "group"])[
        ["noise_proxy", "gate_exceeded", "filter_active", "epsilon"]
    ].mean()
    gate_summary.to_csv(out_dir / "gate_summary.csv")

    if not frames["bias"].empty:
        bp = frames["bias"].groupby(["dataset", "case_id", "condition", "method"], as_index=False)[
            ["noisy_weight_mean", "noisy_frac_gt_0.5"]
        ].mean()
        bp.to_csv(out_dir / "patient_asymmetric_bias.csv", index=False)
        bp.groupby(["dataset", "condition", "method"])[["noisy_weight_mean", "noisy_frac_gt_0.5"]].mean().to_csv(
            out_dir / "asymmetric_bias_summary.csv"
        )

    for ds, g in gate[(gate.condition == "clean") & (gate.variant == "A4")].groupby("dataset"):
        fig, ax = plt.subplots(figsize=(6, 3))
        for src, t in g.groupby("source"):
            ax.hist(t.noise_proxy, bins=20, alpha=0.55, label=src)
        ax.axvline(g.tau.iloc[0], color="black", linestyle="--", label="Frozen threshold")
        ax.set(xlabel="Noise proxy on unperturbed acquisitions", ylabel="Slice count", title=ds)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{ds}_clean_noise_proxy.png", dpi=220)
        plt.close(fig)


def verify_phase4a_artifacts(results_dir: Path | None = None) -> dict[str, Any]:
    """Verify curated Phase 4A BraTS and external CSV exports and frozen model SHA256."""
    res_dir = results_dir or (REPO_ROOT / "results")
    assert p2.frozen_config_sha256() == FROZEN_CONFIG_SHA256
    assert p2.verify_frozen_config_matches_disk()["disk_file_checked"]

    brats_par = pd.read_csv(res_dir / "tables" / "phase4a_brats_archive_parity.csv")
    ext_par = pd.read_csv(res_dir / "tables" / "phase4a_external_archive_parity.csv")
    assert float(brats_par["max_abs_difference"].max()) < 1e-6
    assert float(ext_par["max_abs_difference"].max()) < 1e-12

    brats_ov = pd.read_csv(res_dir / "tables" / "phase4a_brats_overall_summary.csv")
    ext_ov = pd.read_csv(res_dir / "tables" / "phase4a_external_overall_summary.csv")
    return {
        "status": "PASS",
        "frozen_model_sha256": FROZEN_CONFIG_SHA256,
        "brats_methods": len(brats_ov),
        "external_rows": len(ext_ov),
        "brats_max_archive_diff": float(brats_par["max_abs_difference"].max()),
        "external_max_archive_diff": float(ext_par["max_abs_difference"].max()),
    }


def run_smoke() -> dict[str, Any]:
    """Run a synthetic 64x64 single-slice check of all 8 Phase 4A ablation runners."""
    assert p2.frozen_config_sha256() == FROZEN_CONFIG_SHA256
    assert p2.verify_frozen_config_matches_disk()["disk_file_checked"]
    rng = np.random.default_rng(20261201)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
    b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
    an = np.clip(a + rng.normal(0.0, 0.08, a.shape), 0.0, 1.0)
    bn = np.clip(b + rng.normal(0.0, 0.02, b.shape), 0.0, 1.0)
    res = evaluate_case("brats_confirmatory", "SMOKE_001", "brats", [(0, "T1_high", "prev_asymmetric", 0, 1, "A", a, b, an, bn)])
    return {
        "status": "PASS",
        "methods_evaluated": len({r["method"] for r in res["metrics"]}),
        "metric_rows": len(res["metrics"]),
        "gate_rows": len(res["gate"]),
        "bias_rows": len(res["bias"]),
    }


def _evaluate_brats_worker(payload: tuple[BenchmarkSpec, str]) -> dict[str, list[dict[str, Any]]]:
    brats_spec, case = payload
    out = evaluate_case("brats_confirmatory", case, "brats", brats_instances(brats_spec, case))
    print(case, "completed", flush=True)
    return out


def run_brats_confirmatory(
    data_dir: Path,
    archive_tables_dir: Path,
    archive_reports_dir: Path,
    out_dir: Path,
    workers: int = 4,
) -> dict[str, Any]:
    """Run full Phase 4A extended ablation over local confirmatory BraTS NPZ volumes."""
    assert p2.frozen_config_sha256() == FROZEN_CONFIG_SHA256
    assert p2.verify_frozen_config_matches_disk()["disk_file_checked"]
    if not data_dir.exists():
        raise FileNotFoundError(
            f"BraTS confirmatory directory not found: {data_dir}. "
            "Acquire MSD BraTS data per data/README.md or run with --verify-results / --smoke."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = data_dir / "split.json"
    if not split_file.exists():
        split_file = REPO_ROOT / "data" / "manifests" / "brats_confirmatory_split.json"
    cases = sorted(json.loads(split_file.read_text(encoding="utf-8"))["confirmatory"])

    p19_summary = archive_reports_dir / "phase1_9_summary.json"
    if p19_summary.exists():
        assert cases == sorted(json.loads(p19_summary.read_text(encoding="utf-8"))["confirmatory"]["case_ids"])
    assert len(cases) == len(set(cases)) == 16

    for case in cases:
        with np.load(data_dir / f"{case}.npz", allow_pickle=False) as z:
            arr = z["pairs"]
            assert arr.shape == (3, 2, 240, 240) and np.isfinite(arr).all() and 0.0 <= arr.min() <= arr.max() <= 1.0

    brats_spec = BenchmarkSpec(
        "brats_confirmatory",
        data_dir,
        [],
        cases,
        {c: int(c.split("_")[1]) for c in cases},
        BRATS_CONDITIONS,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        all_results = list(ex.map(_evaluate_brats_worker, [(brats_spec, c) for c in cases]))

    frames = {key: pd.DataFrame([row for r in all_results for row in r[key]]) for key in ("metrics", "bias", "gate")}
    for key, frame in frames.items():
        frame.to_csv(out_dir / f"{key}_per_slice.csv", index=False)

    metrics = frames["metrics"]
    keys = ["dataset", "case_id", "reference", "method"]
    assert len(metrics) == 16 * 3 * 11 * 8 * 2
    assert not metrics.duplicated(keys + ["slice_index", "condition", "repeat"]).any()
    conditions = metrics.groupby(keys + ["group", "condition"], as_index=False)[METRIC_KEYS].mean()
    overall = conditions.groupby(keys, as_index=False)[METRIC_KEYS].mean()
    regimes = conditions.groupby(keys + ["group"], as_index=False)[METRIC_KEYS].mean()
    for name, frame in (("condition", conditions), ("overall", overall), ("regime", regimes)):
        frame.to_csv(out_dir / f"patient_{name}_scores.csv", index=False)

    parity = []
    old_path = archive_tables_dir / "phase1_9_brats_confirmatory_overall.csv"
    if not old_path.exists():
        old_path = archive_tables_dir / "brats_confirmatory_overall.csv"
    old = pd.read_csv(old_path).replace({"A0_Patel": "Patel_original"}).set_index("method")
    current = overall[overall.reference == "clean"].groupby("method")[METRIC_KEYS].mean()
    for method in old.index:
        for metric in METRIC_KEYS:
            delta = abs(float(current.loc[method, metric]) - float(old.loc[method, metric]))
            parity.append({"method": method, "metric": metric, "max_abs_difference": delta})
    pd.DataFrame(parity).to_csv(out_dir / "archive_parity.csv", index=False)
    assert max(r["max_abs_difference"] for r in parity) < 1e-6

    _export_statistics_and_gate_outputs(frames, overall, regimes, out_dir, run_full_stats=True)

    summary = {
        "mode": "FULL",
        "cohorts": {"brats_confirmatory": 16},
        "frozen_model_sha256": FROZEN_CONFIG_SHA256,
        "archive_parity": "passed (rounded Phase 1.9 cohort table)",
        "interpretation": "Post-hoc follow-up on previously inspected confirmatory subjects, not a new independent confirmatory experiment.",
        "input_hashes": {c: hashlib.sha256((data_dir / f"{c}.npz").read_bytes()).hexdigest() for c in cases},
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4A extended ablation runner (confirmatory BraTS & artifact check).")
    parser.add_argument(
        "--verify-results",
        action="store_true",
        help="Verify exported Phase 4A parity tables and frozen config SHA256 without raw datasets.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run a synthetic single-slice extended ablation smoke check.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "brats_confirmatory",
        help="Path to confirmatory BraTS .npz cohort directory.",
    )
    parser.add_argument(
        "--archive-tables-dir",
        type=Path,
        default=REPO_ROOT / "results" / "tables",
        help="Path to archived CSV tables (defaults to results/tables).",
    )
    parser.add_argument(
        "--archive-reports-dir",
        type=Path,
        default=REPO_ROOT / "results" / "reports",
        help="Path to archived report JSONs (defaults to results/reports).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "phase4a_local_run",
        help="Output directory for local BraTS Phase 4A runs.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4).")
    args = parser.parse_args()

    if args.smoke:
        print(json.dumps(run_smoke(), indent=2))
        return
    if args.verify_results:
        print(json.dumps(verify_phase4a_artifacts(), indent=2))
        return

    summary = run_brats_confirmatory(
        data_dir=args.data_dir,
        archive_tables_dir=args.archive_tables_dir,
        archive_reports_dir=args.archive_reports_dir,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    print(json.dumps({"status": "DONE", "cohorts": summary["cohorts"], "out_dir": str(args.out_dir)}, indent=2))


if __name__ == "__main__":
    main()
