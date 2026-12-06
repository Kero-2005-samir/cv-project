"""Reproduce manuscript summary figures directly from verified CSV tables under results/."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_phase3b_overall_comparison(tables_dir: Path, out_dir: Path) -> list[Path]:
    """Generate side-by-side overall Q_AB/F, NMI, SSIM, and VIF bars for all 14 comparators."""
    ixi_rows = _read_csv(tables_dir / "phase3b_ixi_overall.csv")
    ct_rows = _read_csv(tables_dir / "phase3b_ct_mri_overall.csv")
    methods = [r["method"] for r in ixi_rows if r["method"] != "A5_float32_matched"]
    ixi_map = {r["method"]: r for r in ixi_rows}
    ct_map = {r["method"]: r for r in ct_rows}

    metrics = [("qabf", "Q_AB/F (Primary)"), ("nmi", "NMI"), ("ssim", "SSIM"), ("vif", "VIF")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    x = np.arange(len(methods))
    width = 0.38

    for ax, (key, title) in zip(axes.flat, metrics):
        ixi_vals = [float(ixi_map[m][key]) for m in methods]
        ct_vals = [float(ct_map[m][key]) for m in methods]
        ax.bar(x - width / 2, ixi_vals, width, label="IXI T1/T2 (n=35)", color="#2b6cb0")
        ax.bar(x + width / 2, ct_vals, width, label="CT-MRI (n=35)", color="#dd6b20")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Phase 3B External Benchmark (13 Distinct Algorithms, Clean Source Reference)", fontsize=13, y=1.02)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"reproduced_phase3b_overall.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def plot_confirmatory_ablation(tables_dir: Path, out_dir: Path) -> list[Path]:
    """Generate clean confirmatory BraTS (n=16) metric comparison bar plot."""
    rows = _read_csv(tables_dir / "phase1_9_brats_confirmatory_overall.csv")
    methods = [r["method"] for r in rows]
    metrics = [("qabf", "Q_AB/F"), ("nmi", "NMI"), ("ssim", "SSIM"), ("vif", "VIF")]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    x = np.arange(len(methods))
    w = 0.2
    for idx, (k, lbl) in enumerate(metrics):
        vals = [float(r[k]) for r in rows]
        ax.bar(x + (idx - 1.5) * w, vals, w, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Mean Score")
    ax.set_title("Locked Confirmatory BraTS Cohort (n=16)")
    ax.legend(frameon=False, ncol=4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    saved = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"reproduced_confirmatory_brats.{ext}"
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary figures from verified GF-Ridge CSV outputs.")
    parser.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "results" / "tables")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "figures" / "reproduced")
    args = parser.parse_args()

    outputs = []
    outputs.extend(plot_phase3b_overall_comparison(args.tables_dir, args.out_dir))
    outputs.extend(plot_confirmatory_ablation(args.tables_dir, args.out_dir))
    for p in outputs:
        print(f"Generated: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
