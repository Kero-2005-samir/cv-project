"""Frozen GF-Ridge Phase 4B Failure & Source-Selection-Map Analysis.

Analyzes worst/median unperturbed Q_AB/F cases across all 86 subjects
(16 BraTS confirmatory, 35 IXI, 35 CT-MRI) and performs exact adjacent-pixel
B2 weight-switching edge gradient decomposition without altering frozen parameters.
"""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "experiments" / "phase2_external_validation"):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from phase2_core import FROZEN_PHASE1_9_CONFIG, build_phase2_runners, frozen_config_sha256, verify_frozen_config_matches_disk
from src.evaluation import EdgeMetric
from src.fusion import FROZEN_CONFIG_SHA256, FusionPair, select_ablation_base as compute_ablation_base


def _load_patient_pair_tables(source: Path, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load patient overall and regime score CSVs from either a zip archive or a directory."""
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            return pd.read_csv(z.open("patient_overall_scores.csv")), pd.read_csv(z.open("patient_regime_scores.csv"))

    for overall_name, regime_name in (
        ("patient_overall_scores.csv", "patient_regime_scores.csv"),
        (f"{prefix}overall_scores.csv", f"{prefix}regime_scores.csv"),
    ):
        po = source / overall_name
        pr = source / regime_name
        if po.exists() and pr.exists():
            return pd.read_csv(po), pd.read_csv(pr)
    raise FileNotFoundError(f"Could not find patient overall/regime score CSVs inside {source}")


def load_scores(external_results: Path, brats_results: Path) -> pd.DataFrame:
    """Load clean-reference paired Q_AB/F deltas against GFF_original, A2_B2_Raw, and A4_B2_GF_Gated."""
    ext_ov, ext_reg = _load_patient_pair_tables(external_results, "phase4a_external_patient_")
    brats_ov, brats_reg = _load_patient_pair_tables(brats_results, "phase4a_brats_patient_")
    overall = pd.concat([ext_ov, brats_ov], ignore_index=True)
    regime = pd.concat([ext_reg, brats_reg], ignore_index=True)

    clean = regime[(regime.reference == "clean") & (regime.group == "clean")].drop(columns="group")
    overall = overall[overall.reference == "clean"]
    allrows = []
    for label, table in (("overall", overall), ("unperturbed", clean)):
        for ds, cohort in table.groupby("dataset"):
            pivot = cohort.pivot(index="case_id", columns="method", values="qabf")
            for comparator in ("GFF_original", "A2_B2_Raw", "A4_B2_GF_Gated"):
                delta = pivot["A5_B2_GF_Ridge"] - pivot[comparator]
                for cid, value in delta.items():
                    allrows.append(
                        {
                            "dataset": ds,
                            "regime": label,
                            "case_id": cid,
                            "comparator": comparator,
                            "a5": float(pivot.loc[cid, "A5_B2_GF_Ridge"]),
                            "baseline": float(pivot.loc[cid, comparator]),
                            "delta": float(value),
                        }
                    )
    return pd.DataFrame(allrows)


def edge_diagnostics(
    w: np.ndarray,
    ba: np.ndarray,
    bb: np.ndarray,
    base: np.ndarray,
    fused: np.ndarray,
    fg: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Exact adjacent-pixel base gradient decomposition on foreground edges."""
    rows = []
    switch_map = np.zeros(w.shape)
    term_map = np.zeros(w.shape)
    residual = 0.0
    for axis in (0, 1):
        l = [slice(None)] * 2
        r = l.copy()
        l[axis] = slice(None, -1)
        r[axis] = slice(1, None)
        l, r = tuple(l), tuple(r)
        dw = w[r] - w[l]
        wm = (w[r] + w[l]) / 2.0
        source = wm * (ba[r] - ba[l]) + (1.0 - wm) * (bb[r] - bb[l])
        switch = dw * ((ba[r] + ba[l] - bb[r] - bb[l]) / 2.0)
        db = base[r] - base[l]
        df = fused[r] - fused[l]
        valid = fg[l] & fg[r]
        changed = np.abs(dw) > 0
        residual = max(residual, float(np.max(np.abs(db - source - switch))))
        switch_map[r] = np.maximum(switch_map[r], np.abs(dw))
        term_map[r] = np.maximum(term_map[r], np.abs(switch))
        for flag in (True, False):
            mask = valid & (changed == flag)
            rows.append(
                (
                    flag,
                    int(mask.sum()),
                    float(np.abs(db[mask]).sum()),
                    float(np.abs(df[mask]).sum()),
                    float(np.abs(switch[mask]).sum()),
                    float(np.abs(source[mask]).sum()),
                )
            )
    stats: dict[str, Any] = {"decomposition_max_abs_residual": residual}
    assert residual < 1e-12
    for flag, label in ((True, "switch"), (False, "non_switch")):
        selected = [row for row in rows if row[0] == flag]
        n = sum(row[1] for row in selected)
        stats[f"{label}_edges"] = n
        for j, name in enumerate(("base_jump", "fused_jump", "switch_term", "source_term"), 2):
            stats[f"{label}_mean_abs_{name}"] = sum(row[j] for row in selected) / n if n else np.nan
    total = stats["switch_edges"] + stats["non_switch_edges"]
    stats["switch_fraction"] = stats["switch_edges"] / total if total else np.nan
    return stats, switch_map, term_map


def verify_phase4b_artifacts(results_dir: Path | None = None) -> dict[str, Any]:
    """Verify exported Phase 4B failure tables, edge decomposition residuals, and 6 clean map PNGs."""
    res_dir = results_dir or (REPO_ROOT / "results")
    assert frozen_config_sha256() == FROZEN_CONFIG_SHA256
    assert verify_frozen_config_matches_disk()["disk_file_checked"]

    scores = load_scores(res_dir / "patient_scores", res_dir / "patient_scores")
    disk_fail = pd.read_csv(res_dir / "tables" / "phase4b_failure_summary.csv")
    re_summary = (
        scores.groupby(["dataset", "regime", "comparator"])
        .delta.agg(
            n="size",
            mean="mean",
            median="median",
            minimum="min",
            losses=lambda x: (x < -1e-12).sum(),
            wins=lambda x: (x > 1e-12).sum(),
        )
        .reset_index()
    )
    re_summary["ties"] = re_summary.n - re_summary.losses - re_summary.wins
    merged = disk_fail.merge(re_summary, on=["dataset", "regime", "comparator"], suffixes=("_disk", "_re"))
    assert len(merged) == 18
    max_diff = float(max((merged["mean_disk"] - merged["mean_re"]).abs().max(), (merged["minimum_disk"] - merged["minimum_re"]).abs().max()))
    assert max_diff < 1e-12

    slice_diag = pd.read_csv(res_dir / "patient_scores" / "phase4b_source_map_slice_diagnostics.csv")
    max_res = float(slice_diag["decomposition_max_abs_residual"].max())
    assert len(slice_diag) == 86 * 3 and max_res < 1e-12
    figs = list((res_dir / "figures" / "phase4b").glob("*.png"))
    assert len(figs) == 6
    return {
        "status": "PASS",
        "frozen_model_sha256": FROZEN_CONFIG_SHA256,
        "failure_summary_rows": len(merged),
        "max_failure_stat_diff": max_diff,
        "slice_diagnostics_rows": len(slice_diag),
        "max_edge_decomposition_residual": max_res,
        "figure_count": len(figs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-results",
        action="store_true",
        help="Audit existing Phase 4B outputs in results/ without requiring raw imaging scans.",
    )
    parser.add_argument(
        "--code",
        type=Path,
        default=None,
        help="Optional legacy code directory path (unneeded when running inside repository).",
    )
    parser.add_argument(
        "--external-results",
        type=Path,
        default=REPO_ROOT / "results" / "patient_scores",
        help="Directory or zip containing Phase 4A external patient_overall/regime CSVs.",
    )
    parser.add_argument(
        "--brats-results",
        type=Path,
        default=REPO_ROOT / "results" / "patient_scores",
        help="Directory or zip containing Phase 4A BraTS patient_overall/regime CSVs.",
    )
    parser.add_argument(
        "--brats-data",
        type=Path,
        default=REPO_ROOT / "data" / "brats_confirmatory",
        help="Confirmatory BraTS .npz directory.",
    )
    parser.add_argument(
        "--external-data",
        type=Path,
        default=None,
        help="Optional preprocessed directory containing ixi/ and ct_mri/ .npz files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "phase4b_local_run",
        help="Output directory for generated Phase 4B tables and figures.",
    )
    args = parser.parse_args()

    if args.code is not None and str(args.code.resolve()) not in sys.path:
        sys.path.insert(0, str(args.code.resolve()))

    if args.verify_results:
        print(json.dumps(verify_phase4b_artifacts(), indent=2))
        return

    assert frozen_config_sha256() == FROZEN_CONFIG_SHA256
    assert verify_frozen_config_matches_disk()["disk_file_checked"]
    args.out.mkdir(parents=True, exist_ok=True)

    scores = load_scores(args.external_results, args.brats_results)
    scores.to_csv(args.out / "patient_failure_scores.csv", index=False)
    summary = (
        scores.groupby(["dataset", "regime", "comparator"])
        .delta.agg(
            n="size",
            mean="mean",
            median="median",
            minimum="min",
            losses=lambda x: (x < -1e-12).sum(),
            wins=lambda x: (x > 1e-12).sum(),
        )
        .reset_index()
    )
    summary["ties"] = summary.n - summary.losses - summary.wins
    summary.to_csv(args.out / "failure_summary.csv", index=False)

    selected = []
    diagnostics = []
    parity = []
    processed = []
    for ds, subset in scores[(scores.regime == "unperturbed") & (scores.comparator == "GFF_original")].groupby("dataset"):
        subset = subset.sort_values(["delta", "case_id"])
        assert len(subset) == (16 if ds == "brats_confirmatory" else 35)
        chosen = {subset.iloc[0].case_id: "worst_clean", subset.iloc[len(subset) // 2].case_id: "median_clean"}
        selected.extend({"dataset": ds, "case_id": cid, "selection": label} for cid, label in chosen.items())

        directory = args.brats_data if ds == "brats_confirmatory" else (args.external_data / ds if args.external_data else None)
        if directory is None or not directory.exists():
            continue
        domain = "harvard" if ds == "ct_mri" else "brats"
        runners = dict(build_phase2_runners(domain))
        cfg = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]

        for cid in subset.case_id:
            with np.load(directory / f"{cid}.npz", allow_pickle=False) as z:
                pairs = z["pairs"]
            assert pairs.shape == (3, 2, 240, 240) if ds == "brats_confirmatory" else pairs.shape == (3, 2, 256, 256)
            assert np.isfinite(pairs).all() and 0.0 <= pairs.min() <= pairs.max() <= 1.0
            diffs = []
            for si, (a, b) in enumerate(pairs):
                if ds != "brats_confirmatory":
                    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
                pair = FusionPair(a, b)
                base, w = compute_ablation_base(pair, "b2", gamma=cfg["gamma"], tau_n=cfg["tau_n"], base_win=cfg["base_win"])
                a4, w4 = runners["A4_B2_GF_Gated"].fuse_with_weights(a, b)
                a5, w5 = runners["A5_B2_GF_Ridge"].fuse_with_weights(a, b)
                gff = runners["GFF_original"](a, b)
                assert np.array_equal(w, w4) and np.array_equal(w, w5)
                edge = EdgeMetric(a, b)
                dq = float(edge(a5) - edge(gff))
                diffs.append(dq)
                stats, sm, term = edge_diagnostics(w, pair.ba, pair.bb, base, a5, (a > 0.05) | (b > 0.05))
                diagnostics.append({"dataset": ds, "case_id": cid, "slice_index": si, "delta_qabf": dq, **stats})
                if cid in chosen and si == 1:
                    fig, axs = plt.subplots(2, 4, figsize=(12, 6))
                    imgs = [a, b, gff, a5, base, w, sm, term]
                    titles = ["Source A", "Source B", "GFF", "GF-Ridge", "B2 fused base", "Source A weight", "Switch magnitude", "|Switch term|"]
                    for ax, im, title in zip(axs.flat, imgs, titles):
                        disp = ax.imshow(
                            im,
                            cmap="gray" if title != "|Switch term|" else "magma",
                            vmin=0,
                            vmax=1 if title != "|Switch term|" else max(float(term.max()), 1e-6),
                        )
                        ax.set_title(title)
                        ax.axis("off")
                        if title == "|Switch term|":
                            fig.colorbar(disp, ax=ax, fraction=0.046)
                    fig.suptitle(f"{ds} / {cid} / {chosen[cid]} — unperturbed middle slice")
                    fig.tight_layout()
                    fig.savefig(args.out / f"{ds}_{chosen[cid]}_maps.png", dpi=180)
                    plt.close(fig)
            old = float(subset.loc[subset.case_id == cid, "delta"].iloc[0])
            discrepancy = abs(float(np.mean(diffs)) - old)
            parity.append({"dataset": ds, "case_id": cid, "abs_delta_difference": discrepancy})
            assert discrepancy < 1e-6, (ds, cid, discrepancy)
        processed.append(ds)

    pd.DataFrame(selected).to_csv(args.out / "selected_cases.csv", index=False)
    d = pd.DataFrame(diagnostics)
    d.to_csv(args.out / "source_map_slice_diagnostics.csv", index=False)
    if not d.empty:
        cols = [
            "delta_qabf",
            "switch_fraction",
            "switch_mean_abs_base_jump",
            "non_switch_mean_abs_base_jump",
            "switch_mean_abs_fused_jump",
            "non_switch_mean_abs_fused_jump",
            "switch_mean_abs_switch_term",
            "switch_mean_abs_source_term",
        ]
        patients = d.groupby(["dataset", "case_id"])[cols].mean().reset_index()
        patients.to_csv(args.out / "source_map_patient_diagnostics.csv", index=False)
        patients.groupby("dataset")[cols].mean().to_csv(args.out / "source_map_cohort_summary.csv")
    pd.DataFrame(parity).to_csv(args.out / "map_reproduction_parity.csv", index=False)
    (args.out / "run_summary.json").write_text(
        json.dumps(
            {
                "frozen_model_sha256": frozen_config_sha256(),
                "ranked_cohorts": sorted(scores.dataset.unique()),
                "source_map_cohorts": processed,
                "missing_map_cohorts": sorted(set(scores.dataset) - set(processed)),
                "scope": "Descriptive post-hoc analysis, no clinical artifact ground truth or model adjustment.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print("Source maps complete:", processed)


if __name__ == "__main__":
    main()
