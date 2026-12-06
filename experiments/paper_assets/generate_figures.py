"""Generate publication-quality Figures 1, 2, and 3 (300 DPI PNG + vector PDF).

Outputs saved to results/paper_assets/:
  - fig1_qualitative_comparison.pdf/.png
  - fig2_weight_maps_and_jumps.pdf/.png
  - fig3_clean_gate_separation.pdf/.png
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.ndimage import sobel, uniform_filter

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
CLEAN_EXP_DIR = REPO_ROOT / "experiments" / "clean_gate_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, CLEAN_EXP_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from noise_estimators import CleanGateConfig, CleanGateSoftRunner, extract_features_with_estimator
from soft_base import SoftBaseConfig, SoftBaseRunner
from src.baselines import GFFOriginalRunner
from src.evaluation.metrics import EdgeMetric
from src.fusion.gf_ridge import AblationRunner, FusionPair
from src.fusion.ridge_regression import FROZEN_PHASE1_9_CONFIG

_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_EXTERNAL = _ns_mod.SEED_BASE_EXTERNAL
corrupt_modality = _ns_mod.corrupt_modality
get_external_noise_conditions = _ns_mod.get_external_noise_conditions


def deterministic_roi_crop(a: np.ndarray, b: np.ndarray, size: int = 64) -> tuple[int, int, int]:
    """Exact Phase 3B deterministic 64x64 peak-gradient ROI inside foreground."""
    h, w = a.shape
    size = min(size, h, w)
    grad = np.hypot(sobel(a, 0), sobel(a, 1)) + np.hypot(sobel(b, 0), sobel(b, 1))
    mask = ((a > 0.05) | (b > 0.05)).astype(np.float64)
    score = uniform_filter(grad * mask, size=size, mode="constant")
    half = size // 2
    valid = score[half : h - (size - half), half : w - (size - half)]
    if valid.size == 0:
        return 0, 0, size
    cy, cx = np.unravel_index(np.argmax(valid), valid.shape)
    return int(cy), int(cx), int(size)


def _extract_swinfusion_panels(phase3b_png: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract SwinFusion_Med full image (with ROI box) & zoomed 64x64 ROI from saved Phase 3B grid."""
    im = np.array(Image.open(phase3b_png))[:, :, :3]
    # Exact subplot bounds verified against Phase 3B 3327x873 grids (col 5 = SwinFusion_Med)
    # Full panel: rows 119:473, cols 2117:2471; Zoomed ROI: rows 501:855, cols 2117:2471
    full_rgb = im[119:473, 2117:2471, :]
    roi_rgb = im[501:855, 2117:2471, :]
    q_label = "0.469" if "ixi_" in phase3b_png.name else "0.453"
    return full_rgb, roi_rgb, q_label


def _load_external_case(data_root: Path, ds_key: str, idx: int = 0) -> tuple[str, int, np.ndarray, np.ndarray]:
    mf_name = "ixi_manifest.json" if ds_key == "ixi" else "ct_mri_manifest.json"
    entry = json.loads((REPO_ROOT / "data" / "manifests" / mf_name).read_text(encoding="utf-8"))["included"][idx]
    cid = entry["case_id"]
    uid = int(entry["uid"])
    npz = data_root / "fuzzy_fusion_phase2" / "preprocessed" / ds_key / f"{cid}.npz"
    pairs = np.load(npz, allow_pickle=False)["pairs"]
    return cid, uid, np.asarray(pairs[1, 0], dtype=np.float64), np.asarray(pairs[1, 1], dtype=np.float64)


def make_figure1_qualitative(data_root: Path, out_dir: Path, gate_cfg: CleanGateConfig) -> None:
    """Figure 1: Qualitative comparison + 64x64 ROI zoom on IXI and CT-MRI asymmetric noise."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )

    specs = [
        {
            "ds": "ixi",
            "domain": "brats",
            "row_label": "IXI Brain MRI\n(IXI002, T1 10% / T2 2% Rician)",
            "src_names": ("Clean T1\n(Reference)", "Noisy T1\n(10% Rician)", "Noisy T2\n(2% Rician)"),
            "phase3b_png": REPO_ROOT / "results" / "figures" / "phase3b" / "ixi_IXI002_asym_rician_10_2_roi_grid.png",
        },
        {
            "ds": "ct_mri",
            "domain": "harvard",
            "row_label": "External CT–MRI\n(sub-01, CT 10% / MRI 2% Rician)",
            "src_names": ("Clean CT\n(Reference)", "Noisy CT\n(10% Rician)", "Noisy MRI\n(2% Rician)"),
            "phase3b_png": REPO_ROOT / "results" / "figures" / "phase3b" / "ct_mri_cerebrovascular-disease__sub-01_asym_rician_10_2_roi_grid.png",
        },
    ]

    fig, axes = plt.subplots(4, 7, figsize=(16.0, 9.6), gridspec_kw={"height_ratios": [1.0, 1.0, 1.0, 1.0]})

    for row_idx, sp in enumerate(specs):
        ds = sp["ds"]
        dom = sp["domain"]
        cid, uid, a, b = _load_external_case(data_root, ds, idx=0)
        conds = get_external_noise_conditions(ds)
        c_idx, cond = next((i, c) for i, c in enumerate(conds) if c["name"] == "asym_rician_10_2")
        offset = 1_000_000 if ds == "ct_mri" else 0
        rng = np.random.default_rng(SEED_BASE_EXTERNAL + offset + uid * 1000 + 1 * 50 + c_idx)
        an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
        bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)

        y0, x0, crop_sz = deterministic_roi_crop(a, b, size=64)
        em = EdgeMetric(a, b)

        gff = GFFOriginalRunner()(an, bn)
        a5_hard = SoftBaseRunner.from_frozen_domain(dom, "A5", SoftBaseConfig("Hard_WTA", "hard"))(an, bn)
        a4_new = CleanGateSoftRunner.from_domain_params(dom, "A4", gate_cfg)(an, bn)
        swin_full_rgb, swin_roi_rgb, swin_q = _extract_swinfusion_panels(sp["phase3b_png"])

        cols = [
            (sp["src_names"][0], a, None, False),
            (sp["src_names"][1], an, None, False),
            (sp["src_names"][2], bn, None, False),
            (f"GFF\n($Q_{{AB/F}}$={em(gff):.3f})", gff, None, True),
            (f"SwinFusion-Med\n($Q_{{AB/F}}$={swin_q})", swin_full_rgb, swin_roi_rgb, True),
            (f"A5 (hard)\n($Q_{{AB/F}}$={em(a5_hard):.3f})", a5_hard, None, True),
            (f"A4-Soft-NewGate\n($Q_{{AB/F}}$={em(a4_new):.3f})", a4_new, None, True),
        ]

        r_full = row_idx * 2
        r_zoom = row_idx * 2 + 1
        for col_idx, (title, img, roi_override, is_fused) in enumerate(cols):
            ax_f = axes[r_full, col_idx]
            ax_z = axes[r_zoom, col_idx]

            if roi_override is None:
                ax_f.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
                rect = Rectangle((x0, y0), crop_sz, crop_sz, linewidth=1.4, edgecolor="#EF4444", facecolor="none")
                ax_f.add_patch(rect)
                ax_z.imshow(img[y0 : y0 + crop_sz, x0 : x0 + crop_sz], cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax_f.imshow(img)
                ax_z.imshow(roi_override)

            # Frame the zoomed inset in matching accent color
            for spine in ax_z.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#0F766E" if col_idx == 6 else "#EF4444")
                spine.set_linewidth(1.8 if col_idx == 6 else 1.2)
            ax_z.set_xticks([])
            ax_z.set_yticks([])
            ax_f.axis("off")

            if row_idx == 0:
                ax_f.set_title(title, fontsize=9.0, pad=5, color="#0F766E" if col_idx == 6 else "#0F172A")
            else:
                # Row 2 shows condition-specific titles cleanly
                if col_idx < 3:
                    ax_f.set_title(title, fontsize=8.5, pad=4, color="#0F172A")
                else:
                    q_line = title.split("\n")[1]
                    ax_f.set_title(q_line, fontsize=8.5, pad=4, color="#0F766E" if col_idx == 6 else "#0F172A")

            if col_idx == 0:
                ax_f.text(
                    -0.08, 0.5, sp["row_label"],
                    transform=ax_f.transAxes, rotation=90, va="center", ha="right",
                    fontsize=8.8, fontweight="bold", color="#1E293B",
                )
                ax_z.text(
                    -0.08, 0.5, "64×64 ROI Zoom",
                    transform=ax_z.transAxes, rotation=90, va="center", ha="right",
                    fontsize=8.2, color="#475569",
                )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.02, hspace=0.18, wspace=0.06)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_qualitative_comparison.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_qualitative_comparison.png/.pdf", flush=True)


def make_figure2_weights_and_jumps(data_root: Path, out_dir: Path, gate_cfg: CleanGateConfig) -> None:
    """Figure 2: Base weight maps (A1, A5 hard, A4-Soft-NewGate) + 1D switch-boundary profile."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )

    cases = [
        ("ixi", "brats", "IXI002 (T1 10% / T2 2% Rician)", "Source 1 (Noisy T1) Weight $w_1$"),
        ("ct_mri", "harvard", "CT–MRI sub-01 (CT 10% / MRI 2% Rician)", "Source 1 (Noisy CT) Weight $w_1$"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.45]})

    for r_idx, (ds, dom, row_lbl, w_lbl) in enumerate(cases):
        cid, uid, a, b = _load_external_case(data_root, ds, idx=0)
        conds = get_external_noise_conditions(ds)
        c_idx, cond = next((i, c) for i, c in enumerate(conds) if c["name"] == "asym_rician_10_2")
        offset = 1_000_000 if ds == "ct_mri" else 0
        rng = np.random.default_rng(SEED_BASE_EXTERNAL + offset + uid * 1000 + 1 * 50 + c_idx)
        an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
        bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)

        p = FROZEN_PHASE1_9_CONFIG["per_dataset"][dom]["params"]
        fg = (a > 0.05) | (b > 0.05)
        y0, x0, crop_sz = deterministic_roi_crop(a, b, size=64)

        _, w_a1 = AblationRunner.from_variant("A1_LV_Raw", base_win=p["base_win"]).fuse_with_weights(an, bn)
        f_hard, w_hard = SoftBaseRunner.from_frozen_domain(dom, "A5", SoftBaseConfig("Hard_WTA", "hard")).fuse_with_weights(an, bn)
        diag_soft = CleanGateSoftRunner.from_domain_params(dom, "A4", gate_cfg).fuse_with_diagnostics(an, bn)
        f_soft, w_soft = diag_soft["fused"], diag_soft["w1"]

        # Pick the row inside the 64x64 ROI with the largest hard switch jump
        dw_roi = np.abs(np.diff(w_hard[y0 : y0 + crop_sz, x0 : x0 + crop_sz], axis=1))
        df_roi = np.abs(np.diff(f_hard[y0 : y0 + crop_sz, x0 : x0 + crop_sz], axis=1))
        fg_roi = fg[y0 : y0 + crop_sz, x0 : x0 + crop_sz - 1] & fg[y0 : y0 + crop_sz, x0 + 1 : x0 + crop_sz]
        row_scores = np.where((dw_roi > 0.5) & fg_roi, df_roi, 0.0).max(axis=1)
        best_r_rel = int(np.argmax(row_scores))
        prof_y = y0 + best_r_rel
        xs = np.arange(x0, x0 + crop_sz)

        # Compute mean foreground weight on noisier Source 1
        wm_a1 = float(w_a1[fg].mean())
        wm_hard = float(w_hard[fg].mean())
        wm_soft = float(w_soft[fg].mean())

        w_panels = [
            (f"A1 (Raw LV)\nFG Noisy Wt = {wm_a1:.3f}", w_a1),
            (f"A5 (Hard WTA)\nFG Noisy Wt = {wm_hard:.3f}", w_hard),
            (f"A4-Soft-NewGate\nFG Noisy Wt = {wm_soft:.3f}", w_soft),
        ]
        for c_idx, (tit, wmap) in enumerate(w_panels):
            ax = axes[r_idx, c_idx]
            im = ax.imshow(wmap, cmap="viridis", vmin=0.0, vmax=1.0)
            ax.axhline(prof_y, color="#F43F5E", lw=1.1, ls="--", xmin=x0 / 256.0, xmax=(x0 + crop_sz) / 256.0)
            ax.add_patch(Rectangle((x0, y0), crop_sz, crop_sz, lw=1.0, edgecolor="#F43F5E", facecolor="none"))
            ax.set_title(tit, fontsize=8.8)
            ax.axis("off")
            if c_idx == 0:
                ax.text(
                    -0.08, 0.5, row_lbl,
                    transform=ax.transAxes, rotation=90, va="center", ha="right",
                    fontsize=8.8, fontweight="bold", color="#1E293B",
                )
            if c_idx == 2:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label(w_lbl, fontsize=7.5)
                cbar.ax.tick_params(labelsize=7.5)

        # Column 4: 1D horizontal intensity profile across switch boundary
        ax_p = axes[r_idx, 3]
        prof_hard = f_hard[prof_y, x0 : x0 + crop_sz]
        prof_soft = f_soft[prof_y, x0 : x0 + crop_sz]
        ax_p.plot(xs, prof_hard, color="#DC2626", lw=1.6, ls="-", label="A5 (hard)")
        ax_p.plot(xs, prof_soft, color="#0F766E", lw=1.9, ls="-", label="A4-Soft-NewGate")

        # Mark hard switch transitions along the row
        sw_cols = np.where(np.abs(np.diff(w_hard[prof_y, x0 : x0 + crop_sz])) > 0.5)[0]
        max_jump_hard = 0.0
        jump_soft_at_max = 0.0
        for sc in sw_cols:
            ax_p.axvline(x0 + sc + 0.5, color="#94A3B8", lw=0.8, ls=":", zorder=1)
            jh = abs(float(prof_hard[sc + 1] - prof_hard[sc]))
            js = abs(float(prof_soft[sc + 1] - prof_soft[sc]))
            if jh > max_jump_hard:
                max_jump_hard = jh
                jump_soft_at_max = js

        ax_p.set_xlim(xs[0], xs[-1])
        ax_p.set_ylim(-0.02, 1.05)
        ax_p.set_xlabel(f"Column $x$ along row $y={prof_y}$ (ROI)", fontsize=8.5)
        ax_p.set_ylabel("Fused Intensity [0, 1]", fontsize=8.5)
        red_pct = 100.0 * (1.0 - jump_soft_at_max / max_jump_hard) if max_jump_hard > 1e-8 else 0.0
        ax_p.set_title(
            f"1D Profile Across Switch Boundary\nPeak jump: {max_jump_hard:.3f} → {jump_soft_at_max:.3f} (-{red_pct:.0f}%)",
            fontsize=8.6,
        )
        ax_p.grid(alpha=0.25, ls="--")
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        ax_p.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout(w_pad=1.4, h_pad=1.4)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_weight_maps_and_jumps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_weight_maps_and_jumps.png/.pdf", flush=True)


def make_figure3_clean_gate(data_root: Path, out_dir: Path) -> None:
    """Figure 3: Clean vs 2%-noise external slice noise-proxy distributions for N0 vs N2_q25."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )

    panels = [
        ("ixi", 0, "IXI T1 MRI (105 Slices: 35 Subjects × 3)"),
        ("ct_mri", 1, "External CT–MRI: MRI Channel (105 Slices: 35 Subjects × 3)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    tau = 0.015

    for ax, (ds, mod_idx, title) in zip(axes, panels):
        mf_name = "ixi_manifest.json" if ds == "ixi" else "ct_mri_manifest.json"
        entries = json.loads((REPO_ROOT / "data" / "manifests" / mf_name).read_text(encoding="utf-8"))["included"]
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / ds
        conds = get_external_noise_conditions(ds)
        c2_idx = next(i for i, c in enumerate(conds) if c["name"] == "both_rician_2pct")
        offset = 1_000_000 if ds == "ct_mri" else 0

        vals = {"N0_clean": [], "N0_2pct": [], "N2_clean": [], "N2_2pct": []}
        for e in entries:
            cid = e["case_id"]
            uid = int(e["uid"])
            pairs = np.load(ddir / f"{cid}.npz", allow_pickle=False)["pairs"]
            for si in range(pairs.shape[0]):
                a = np.asarray(pairs[si, 0], dtype=np.float64)
                b = np.asarray(pairs[si, 1], dtype=np.float64)
                p_clean = FusionPair(a, b)
                f_n0_c = extract_features_with_estimator(p_clean, "N0", q=100.0)
                f_n2_c = extract_features_with_estimator(p_clean, "N2", q=25.0)
                vals["N0_clean"].append(float(f_n0_c[mod_idx][0]))
                vals["N2_clean"].append(float(f_n2_c[mod_idx][0]))

                rng = np.random.default_rng(SEED_BASE_EXTERNAL + offset + uid * 1000 + si * 50 + c2_idx)
                an = corrupt_modality(a, "rician", 0.02, rng)
                bn = corrupt_modality(b, "rician", 0.02, rng)
                p_n2 = FusionPair(an, bn)
                f_n0_n = extract_features_with_estimator(p_n2, "N0", q=100.0)
                f_n2_n = extract_features_with_estimator(p_n2, "N2", q=25.0)
                vals["N0_2pct"].append(float(f_n0_n[mod_idx][0]))
                vals["N2_2pct"].append(float(f_n2_n[mod_idx][0]))

        groups = [
            ("N0\nClean", np.array(vals["N0_clean"]), "#DC2626"),
            ("N0\n2% Noise", np.array(vals["N0_2pct"]), "#F97316"),
            ("N2 (q=25%)\nClean", np.array(vals["N2_clean"]), "#0F766E"),
            ("N2 (q=25%)\n2% Noise", np.array(vals["N2_2pct"]), "#2563EB"),
        ]

        positions = np.array([1.0, 2.0, 3.3, 4.3])
        vp = ax.violinplot([g[1] for g in groups], positions=positions, widths=0.68, showmeans=False, showmedians=True, showextrema=False)
        for body, (_, _, col) in zip(vp["bodies"], groups):
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.28)
        vp["cmedians"].set_color("#0F172A")
        vp["cmedians"].set_linewidth(1.5)

        rng_jit = np.random.default_rng(123)
        y_top_label = 0.041
        for pos, (_, arr, col) in zip(positions, groups):
            jit = rng_jit.uniform(-0.14, 0.14, size=len(arr))
            ax.scatter(pos + jit, arr, s=11, color=col, alpha=0.65, edgecolors="none", zorder=3)
            act_pct = 100.0 * float((arr > tau).mean())
            y_txt = float(arr.max()) + 0.0016
            y_top_label = max(y_top_label, y_txt + 0.0038)
            ax.text(
                pos,
                y_txt,
                f"{act_pct:.1f}% > $\\tau$",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=col,
            )

        ax.axhline(tau, color="#0F172A", lw=1.4, ls="--", label="Gate threshold $\\tau = 0.015$")
        ax.axvline(2.65, color="#CBD5E1", lw=1.0, ls="-")
        ax.set_xticks(positions)
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.6)
        ax.set_ylim(-0.001, max(0.044, y_top_label))
        ax.set_title(title, fontsize=9.6, pad=8)
        ax.grid(axis="y", alpha=0.25, ls="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    axes[0].set_ylabel("Estimated Noise Proxy $\\hat{\\sigma}$", fontsize=9.5)
    fig.tight_layout(w_pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_clean_gate_separation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_clean_gate_separation.png/.pdf", flush=True)


def main() -> None:
    data_root = REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project"
    out_dir = REPO_ROOT / "results" / "paper_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_cfg = CleanGateConfig(name="N2_q25_tau0.015", estimator="N2", q=25.0, tau=0.015)

    make_figure1_qualitative(data_root, out_dir, gate_cfg)
    make_figure2_weights_and_jumps(data_root, out_dir, gate_cfg)
    make_figure3_clean_gate(data_root, out_dir)


if __name__ == "__main__":
    main()
