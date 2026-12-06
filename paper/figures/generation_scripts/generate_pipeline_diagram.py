"""Generate clean publication-quality vector schematic fig0_pipeline.pdf/.png for NA-SGF."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    lw: float = 1.4,
    title_color: str = "#0F172A",
    ls: str = "-",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            y + h * 0.34,
            subtitle,
            ha="center",
            va="center",
            fontsize=7.6,
            color="#334155",
            linespacing=1.35,
            zorder=3,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )


def arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#475569", lw: float = 1.4, rad: float = 0.0) -> None:
    p = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        zorder=4,
    )
    ax.add_patch(p)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]

    for fname in (
        "fig1_qualitative_comparison.pdf",
        "fig2_weight_maps_and_jumps.pdf",
        "fig3_clean_gate_separation.pdf",
    ):
        src = repo_root / "results" / "paper_assets" / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Zone background containers (exact coords, pad=0)
    base_zone = FancyBboxPatch(
        (0.325, 0.56), 0.51, 0.40,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.2, linestyle="--", zorder=1
    )
    det_zone = FancyBboxPatch(
        (0.325, 0.04), 0.51, 0.44,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor="#F0FDFA", edgecolor="#5EEAD4", linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(base_zone)
    ax.add_patch(det_zone)
    ax.text(0.338, 0.925, "Base Fusion Branch (Edge-Aligned Soft Weights S2)", fontsize=8.4, fontweight="bold", color="#1D4ED8", ha="left")
    ax.text(0.338, 0.445, "Detail Branch (Training-Free Clean-Gated Self-Guided Filtering A4)", fontsize=8.4, fontweight="bold", color="#0F766E", ha="left")

    # Column 1: Inputs
    draw_box(ax, 0.015, 0.60, 0.115, 0.28, "Inputs\n$I_1, I_2$", "Registered pair\n$[0,1]$ (T1/T2,\nCT/MRI)", fc="#F1F5F9", ec="#475569")

    # Column 2: Decomposition & Noise Gate
    draw_box(
        ax, 0.155, 0.59, 0.140, 0.30,
        "Two-Scale\nDecomposition",
        "$B_i = G_{\\sigma} * I_i$\n$D_i = I_i - B_i$\n($\\sigma{=}1.0,\\ 5{\\times}5$)",
        fc="#FFFFFF", ec="#334155",
    )
    draw_box(
        ax, 0.155, 0.09, 0.140, 0.35,
        "Low-Grad Noise\nGate ($N2, q{=}25\\%$)",
        "Smooth FG ($|\\nabla B_i|$ bottom 25%)\nImmerkaer $3{\\times}3$ MAD $\\hat{\\sigma}_i$\n$e_i = \\max(0,\\, \\hat{\\sigma}_i - \\tau)$\nShared $\\tau = 0.015$",
        fc="#FEF3C7", ec="#D97706", title_color="#92400E", lw=1.6,
    )

    # Column 3 (Top - Base)
    draw_box(
        ax, 0.340, 0.61, 0.148, 0.27,
        "Noise-Corrected Score",
        "$v_i = \\mathrm{Var}_{5{\\times}5}(B_i)$\n$s_i = \\max(0,\\, v_i - \\gamma e_i^2)$\nBinary $P_1 = \\mathbf{1}[s_1 > s_2]$",
        fc="#FFFFFF", ec="#2563EB", title_color="#1E40AF",
    )
    draw_box(
        ax, 0.510, 0.61, 0.175, 0.27,
        "Guided Soft Weights ($S2$)",
        "$W_i = \\mathrm{GF}(B_i, P_i; r_b{=}2, \\varepsilon_b{=}10^{-3})$\n$w_1 = (W_1{+}10^{-8})/(W_1{+}W_2{+}2{\\cdot}10^{-8})$\nOrder-symmetric & smooth",
        fc="#DBEAFE", ec="#1D4ED8", title_color="#1E3A8A", lw=1.5,
    )
    draw_box(
        ax, 0.707, 0.63, 0.115, 0.23,
        "Soft Base",
        "$B_F = w_1 B_1 + w_2 B_2$\n($w_2 = 1 - w_1$)",
        fc="#FFFFFF", ec="#2563EB", title_color="#1E40AF",
    )

    # Column 3 (Bottom - Detail)
    draw_box(
        ax, 0.340, 0.14, 0.150, 0.27,
        "Clean-Gate Decision",
        "Clean ($e_i = 0$): $\\tilde{D}_i = D_i$\nNoisy ($e_i > 0$): $\\varepsilon_i = (\\kappa_{\\mathrm{fix}} e_i)^2$\nTraining-free $\\kappa_{\\mathrm{fix}} \\in \\{3,5\\}$",
        fc="#FFFFFF", ec="#0D9488", title_color="#115E59",
    )
    draw_box(
        ax, 0.512, 0.14, 0.173, 0.27,
        "Self-Guided Detail Filter",
        "$5{\\times}5$ local linear filter on $D_i$\n$\\tilde{D}_i = U_5(a_i) D_i + U_5(b_i)$\n$a_i = v_i^d / (v_i^d + \\varepsilon_i)$",
        fc="#CCFBF1", ec="#0F766E", title_color="#115E59", lw=1.5,
    )
    draw_box(
        ax, 0.707, 0.16, 0.115, 0.23,
        "Max-Abs Detail",
        "$D_F = \\tilde{D}_{k^*}$\n$k^* = \\arg\\max_i |\\tilde{D}_i|$",
        fc="#FFFFFF", ec="#0D9488", title_color="#115E59",
    )

    ax.text(
        0.580, 0.082,
        "Ridge ablation comparator (A5-Soft-NewGate): $\\kappa(\\phi_i)$ from 11-feature Ridge (overfits OOD 15% Rician noise)",
        ha="center", va="center", fontsize=7.35, style="italic", color="#475569", zorder=3,
    )

    # Column 4: Final Reconstruction
    draw_box(
        ax, 0.858, 0.34, 0.128, 0.36,
        "Fused Output\n(NA-SGF)",
        "$F = \\mathrm{clip}(B_F + D_F, 0, 1)$\n\n- Training-free\n- Order-symmetric\n- 36.4 ms CPU (256$^2$)",
        fc="#DCFCE7", ec="#15803D", title_color="#14532D", lw=1.7,
    )

    # Clean non-overlapping arrows
    arrow(ax, 0.130, 0.74, 0.155, 0.74)                     # Inputs -> Decomp
    arrow(ax, 0.072, 0.60, 0.155, 0.26, rad=0.22)           # Inputs -> Noise Gate
    arrow(ax, 0.225, 0.59, 0.225, 0.44)                     # B_i -> Noise Gate
    arrow(ax, 0.295, 0.745, 0.340, 0.745)                   # B_i -> Base score
    arrow(ax, 0.295, 0.62, 0.340, 0.32, rad=-0.05)          # D_i -> Detail clean gate
    arrow(ax, 0.295, 0.36, 0.340, 0.67, color="#D97706")    # e_i -> Base score
    arrow(ax, 0.295, 0.265, 0.340, 0.265, color="#D97706")  # e_i -> Detail gate

    arrow(ax, 0.488, 0.745, 0.510, 0.745, color="#2563EB")
    arrow(ax, 0.685, 0.745, 0.707, 0.745, color="#2563EB")
    arrow(ax, 0.490, 0.275, 0.512, 0.275, color="#0D9488")
    arrow(ax, 0.685, 0.275, 0.707, 0.275, color="#0D9488")

    arrow(ax, 0.822, 0.745, 0.858, 0.58, color="#15803D")
    arrow(ax, 0.822, 0.275, 0.858, 0.46, color="#15803D")

    fig.tight_layout(pad=0.25)
    fig.savefig(out_dir / "fig0_pipeline.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig0_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean {out_dir / 'fig0_pipeline.pdf'}")


if __name__ == "__main__":
    main()
