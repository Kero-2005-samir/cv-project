"""Generate architecture diagrams, evaluation charts, and visual example panels."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

BLUE = "#2457A7"
TEAL = "#087F8C"
INK = "#192B40"
GRAY = "#64748B"
ORANGE = "#D17A22"
PURPLE = "#8B5CF6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.titleweight": "bold",
        "text.color": INK,
        "axes.labelcolor": INK,
    }
)


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, color: str = BLUE, fill: str = "#EFF4FC", size: int = 11) -> None:
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=.025",
        linewidth=1.4,
        edgecolor=color,
        facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)


def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = GRAY) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": color, "connectionstyle": "arc3,rad=0"},
    )


def method_diagram() -> None:
    """Plot side-by-side comparison of baseline alpha-only OLS vs Guided Filter + Ridge."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 8.6))
    for ax, is_new in zip(axs, (False, True)):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        color = TEAL if is_new else BLUE
        title = "NEW: GUIDED FILTER + RIDGE" if is_new else "OLD: FIXED / ALPHA-ONLY OLS"
        ax.text(0.5, 0.98, title, ha="center", fontsize=15, fontweight="bold", color=color)

        _draw_box(ax, 0.5, 0.885, 0.8, 0.085, "Registered CT + MRI\nNormalized [0, 1]", color)
        if is_new:
            _draw_box(ax, 0.5, 0.735, 0.8, 0.11, "Cached fast features + noise floor\nSymmetric Ridge predicts kappa_i per modality", color, "#E8F5F3")
        else:
            _draw_box(ax, 0.5, 0.735, 0.8, 0.11, "Fixed alpha or OLS alpha selector\nDetail branch receives no denoising", color)
        _draw_arrow(ax, 0.5, 0.84, 0.5, 0.80)

        _draw_box(ax, 0.5, 0.585, 0.8, 0.08, "Gaussian split: base + detail", color)
        _draw_arrow(ax, 0.5, 0.675, 0.5, 0.63)

        _draw_box(ax, 0.26, 0.405, 0.40, 0.16, "Base branch\nIFS + similarity (fixed alpha)\n2 x 2 block selection", color)
        if is_new:
            _draw_box(ax, 0.75, 0.405, 0.38, 0.16, "Detail branch\nGuided Filter per modality\nMax-abs detail fusion", TEAL, "#E8F5F3")
        else:
            _draw_box(ax, 0.75, 0.405, 0.38, 0.16, "Detail branch\nUnfiltered maximum\nabsolute coefficient", GRAY, "#F3F4F6")
        _draw_arrow(ax, 0.38, 0.54, 0.26, 0.49)
        _draw_arrow(ax, 0.62, 0.54, 0.75, 0.49)

        _draw_box(ax, 0.5, 0.205, 0.8, 0.085, "Add fused base + fused detail\nClip to [0,1]", color)
        _draw_arrow(ax, 0.26, 0.32, 0.40, 0.25)
        _draw_arrow(ax, 0.75, 0.32, 0.60, 0.25)

        caption = (
            "Guided Filter + Ridge targets the detail branch directly while protecting clean inputs."
            if is_new
            else "Alpha affects only the base branch; detail noise passes untouched."
        )
        ax.text(0.5, 0.075, caption, ha="center", va="center", fontsize=10, color=GRAY)

    fig.suptitle("Controlled architecture comparison: detail-branch Guided Filter + Ridge vs baseline", fontsize=18, fontweight="bold", y=1.015)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"old_vs_new.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def training_diagram(n_dev: int = 50) -> None:
    """Plot offline development fitting vs single-pass test inference workflow."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    ax.text(0.24, 0.95, "OFFLINE DEVELOPMENT", ha="center", fontsize=16, fontweight="bold", color=BLUE)
    ax.text(0.76, 0.95, "NEW IMAGE PAIR", ha="center", fontsize=16, fontweight="bold", color=TEAL)

    _draw_box(ax, 0.24, 0.79, 0.39, 0.13, f"{n_dev} Train CT/MRI pairs\nClean + corrupted pairs")
    _draw_box(ax, 0.24, 0.57, 0.39, 0.15, "Offline grid search for (kappa1, kappa2)\nMaximize clean-reference Q_AB/F\nwith excess-noise floor = 0.015")
    _draw_box(ax, 0.24, 0.32, 0.39, 0.14, "Fit symmetric Ridge Regression\n11 features, closed-form L2=0.5\nFreeze scaling, weights and bias")

    _draw_box(ax, 0.76, 0.79, 0.39, 0.13, "Extract cached fast features\nReuse Gaussian base/detail layers", TEAL, "#E8F5F3")
    _draw_box(ax, 0.76, 0.57, 0.39, 0.15, "Predict kappa_i per modality\nZero regularization below noise floor\nNo iterative parameter search", TEAL, "#E8F5F3")
    _draw_box(ax, 0.76, 0.32, 0.39, 0.14, "Apply O(N) Guided Filter on details\nFuse once and return image", TEAL, "#E8F5F3")

    _draw_arrow(ax, 0.24, 0.72, 0.24, 0.655)
    _draw_arrow(ax, 0.24, 0.49, 0.24, 0.40)
    _draw_arrow(ax, 0.76, 0.72, 0.76, 0.655)
    _draw_arrow(ax, 0.76, 0.49, 0.76, 0.40)
    _draw_arrow(ax, 0.445, 0.34, 0.55, 0.55)

    ax.text(
        0.50,
        0.07,
        "Test labels and test oracle values never enter training.\nOffline label generation is distinct from single-pass inference.",
        ha="center",
        fontsize=12,
        color=GRAY,
    )
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"linear_training_inference.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_contact_sheet() -> None:
    """Plot representative CT/MRI pairs across Train (development) and Test splits."""
    split = json.loads((ROOT / "data/split.json").read_text(encoding="utf-8"))
    dev = split["development"]
    test = split["test"]
    sample_ids = [dev[0], dev[14], dev[15], dev[-1], test[0], test[4], test[9], test[-1]]

    fig, axs = plt.subplots(4, 4, figsize=(11, 11))
    for idx, cid in enumerate(sample_ids):
        a, b = np.load(ROOT / "data" / f"{cid}.npz")["pairs"][0]
        r, c = divmod(idx, 2)
        ax_ct = axs[r, c * 2]
        ax_mri = axs[r, c * 2 + 1]
        ax_ct.imshow(a, cmap="gray", vmin=0.0, vmax=1.0)
        ax_ct.set_title(f"{cid} CT ({a.shape[0]}px)", fontsize=9)
        ax_ct.axis("off")
        ax_mri.imshow(b, cmap="gray", vmin=0.0, vmax=1.0)
        ax_mri.set_title(f"{cid} MRI", fontsize=9)
        ax_mri.axis("off")

    fig.suptitle(f"Medical-image-fusion-dataset-master samples ({len(dev)} Train / {len(test)} Test)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "data_contact_sheet.png", dpi=160)
    plt.close(fig)


def plot_results_comparison(summary: dict, conds: list[str]) -> None:
    """Plot per-condition Q_AB/F curves and 95% case-bootstrap differences."""
    with open(OUT / "condition_summary.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    methods = ["paper_alpha2", "tuned_fixed", "contrast_linear", "noise_contrast_linear", "guided_filter_ridge"]
    names = ["Paper alpha=2", "Tuned fixed", "Contrast OLS", "Noise + contrast OLS", "Guided Filter + Ridge"]
    colors = [GRAY, BLUE, ORANGE, PURPLE, TEAL]

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for method, name, color in zip(methods, names, colors):
        vals = [float(next(r["qabf"] for r in rows if r["method"] == method and r["condition"] == c)) for c in conds]
        axs[0].plot(range(len(conds)), vals, "o-", label=name, color=color, lw=1.8, markersize=4.5)

    axs[0].set_xticks(range(len(conds)), ["Clean", "2% / 2%", "5% / 5%", "10% / 10%", "10% / 2%", "2% / 10%"], rotation=25, ha="right")
    axs[0].set(title="Edge preservation against uncorrupted sources", ylabel="Q_AB/F (higher is better)", xlabel="Added noise scale: CT / MRI")
    axs[0].legend(fontsize=8.5)
    axs[0].grid(alpha=0.2)

    for idx, (method, _, color) in enumerate(zip(methods[2:], names[2:], colors[2:])):
        stats = summary["summary"][method]
        lo, hi = stats["delta_95pct_case_bootstrap"]
        val = stats["delta_vs_tuned_fixed"]
        axs[1].errorbar(val, idx, xerr=[[val - lo], [hi - val]], fmt="o", color=color, capsize=5, markersize=8)

    axs[1].axvline(0, color=GRAY, lw=1, ls="--")
    axs[1].set_yticks([0, 1, 2], names[2:])
    axs[1].set(title="Difference from tuned fixed baseline", xlabel="Absolute Q_AB/F difference; 95% case-bootstrap CI", ylim=(-0.6, 2.6))
    axs[1].grid(axis="x", alpha=0.2)
    axs[1].xaxis.set_major_locator(MaxNLocator(4))
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    axs[1].xaxis.set_major_formatter(formatter)

    n_test = summary.get("n_test_cases", len(summary["case_scores"]["tuned_fixed"]))
    fig.suptitle(f"Held-out evaluation: {n_test} CT/MRI test pairs, equal weighting across noise conditions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "results_comparison.png", dpi=180)
    plt.close(fig)


def plot_parameter_sensitivity(conds: list[str]) -> None:
    """Plot development-set Q_AB/F sensitivity across alpha values."""
    with open(OUT / "sensitivity.csv", encoding="utf-8") as handle:
        sens = list(csv.DictReader(handle))

    alphas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for cond in conds:
        yy = [
            np.mean([float(r["qabf"]) for r in sens if r["split"] == "development" and r["condition"] == cond and float(r["alpha"]) == al])
            for al in alphas
        ]
        ax.plot(alphas, yy, "o-", label=cond)

    ax.set(title="Development sensitivity to the fuzzification parameter", xlabel="alpha", ylabel="Q_AB/F")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "parameter_sensitivity.png", dpi=180)
    plt.close(fig)


def plot_fusion_example(summary: dict) -> None:
    """Plot representative held-out CT/MRI pair comparison under 10%/10% noise."""
    ex = np.load(OUT / "example_both_10pct.npz")
    k1, k2 = ex["kappa"]
    case_label = str(ex["case_id"]) if "case_id" in ex else summary.get("example_case", "TEST_01")
    arrays = [
        ex["a"],
        ex["b"],
        ex["an"],
        ex["bn"],
        ex["paper_alpha2"],
        ex["tuned_fixed"],
        ex["guided_filter_ridge"],
        np.abs(ex["guided_filter_ridge"] - ex["tuned_fixed"]),
    ]
    titles = [
        "Original CT",
        "Original MRI",
        "Noisy CT (10%)",
        "Noisy MRI (10%)",
        "Paper alpha=2",
        f"Tuned fixed alpha={summary['fixed_alpha']:g}",
        f"Guided Filter + Ridge\nkappa=({k1:.2f}, {k2:.2f})",
        "Absolute difference from fixed",
    ]

    fig, axs = plt.subplots(2, 4, figsize=(13, 7.4))
    for idx, (ax, arr, title) in enumerate(zip(axs.ravel(), arrays, titles)):
        is_diff = idx == 7
        im = ax.imshow(arr, cmap="magma" if is_diff else "gray", vmin=0.0, vmax=0.10 if is_diff else 1.0)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if is_diff:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Held-out test example: {case_label} under 10%/10% Rician noise\n"
        "Difference map uses a 0-0.10 scale; not a clinical quality assessment",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fusion_example.png", dpi=180)
    plt.close(fig)


def main() -> None:
    method_diagram()
    if (OUT / "summary.json").exists():
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        conds = summary["conditions"]
        training_diagram(summary["n_development_cases"])
        plot_contact_sheet()
        plot_results_comparison(summary, conds)
        plot_parameter_sensitivity(conds)
        plot_fusion_example(summary)
    else:
        training_diagram()


if __name__ == "__main__":
    main()
