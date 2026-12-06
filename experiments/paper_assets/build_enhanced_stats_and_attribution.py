"""Generate enhanced paired statistics CSV (W, n_eff, Cohen's dz, W/L/T) and Figure 5.

Reads strictly frozen patient-level CSVs and consolidated summary CSVs:
  - results/paper_assets/paired_stats_a4_soft_newgate.csv
  - results/paper_assets/nlm_swinfusion_out/paired_vs_a4_soft_newgate.csv
  - results/paper_assets/final_paper_tables.csv
  - results/soft_base_exp/frozen_eval/overall_summary.csv

Outputs:
  - results/paper_assets/extra_denoisers/paired_stats_enhanced.csv
  - manuscript_q1/figures/fig5_component_attribution.pdf (and .png)
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from consolidate_tables import load_unified_patient_scores

METRICS: tuple[str, ...] = ("qabf", "ssim", "ms_ssim", "vif", "nmi")


def compute_exact_paired_details(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
) -> dict[str, Any]:
    """Compute exact Wilcoxon W = min(W+, W-), n_eff, Cohen's dz, rank-biserial, and W/L/T."""
    keys = sorted(scores_b)
    xa = np.array([scores_a[k] for k in keys], dtype=np.float64)
    xb = np.array([scores_b[k] for k in keys], dtype=np.float64)
    diff = xa - xb
    nz = diff[np.abs(diff) > 1e-15]
    n_eff = int(len(nz))
    if n_eff == 0:
        w_stat = 0.0
        w_p = 1.0
        rb = 0.0
    else:
        res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        w_stat = float(res.statistic)
        w_p = float(res.pvalue)
        ranks = rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        rb = float((w_plus - w_minus) / (w_plus + w_minus))
        assert abs(min(w_plus, w_minus) - w_stat) < 1e-9

    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    mean_diff = float(diff.mean())
    dz = float(mean_diff / sd) if sd > 1e-12 else 0.0
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    return {
        "n_cases": len(keys),
        "n_eff": n_eff,
        "wilcoxon_W": w_stat,
        "wilcoxon_p_recomp": w_p,
        "cohens_dz_recomp": dz,
        "rank_biserial_recomp": rb,
        "wins_recomp": wins,
        "losses_recomp": losses,
        "ties_recomp": ties,
        "wlt": f"{wins}/{losses}/{ties}",
    }


def build_enhanced_paired_csv() -> pd.DataFrame:
    """Enhance paired_stats_a4_soft_newgate.csv + nlm_swinfusion_out paired CSV with exact W and n_eff."""
    ov_all, cl_all = load_unified_patient_scores()
    nlm_dir = REPO_ROOT / "results" / "paper_assets" / "nlm_swinfusion_out"
    nlm_ov = pd.read_csv(nlm_dir / "patient_overall_scores.csv")[["dataset", "case_id", "method", *METRICS]]
    nlm_cl = pd.read_csv(nlm_dir / "patient_clean_scores.csv")[["dataset", "case_id", "method", *METRICS]]
    ov_all = pd.concat([ov_all, nlm_ov], ignore_index=True)
    cl_all = pd.concat([cl_all, nlm_cl], ignore_index=True)

    p_main = pd.read_csv(REPO_ROOT / "results" / "paper_assets" / "paired_stats_a4_soft_newgate.csv")
    p_nlm = pd.read_csv(nlm_dir / "paired_vs_a4_soft_newgate.csv")

    enhanced_rows: list[dict[str, Any]] = []
    for _, row in p_main.iterrows():
        regime = str(row["regime"])
        ds = str(row["dataset"])
        comp_key = str(row["comparator_key"])
        mk = str(row["metric"])
        rdf = ov_all if regime == "overall" else cl_all
        sub = rdf[rdf["dataset"] == ds]

        sa = dict(zip(sub[sub["method"] == "A4_Soft_NewGate"]["case_id"], sub[sub["method"] == "A4_Soft_NewGate"][mk]))
        # Handle comparator_key alias if needed
        mkey = "A5_B2_GF_Ridge" if comp_key == "A5_B2_GF_Ridge" else comp_key
        sb = dict(zip(sub[sub["method"] == mkey]["case_id"], sub[sub["method"] == mkey][mk]))
        assert len(sa) == int(row["n_cases"]) and len(sb) == int(row["n_cases"]), (
            f"Count mismatch for {regime}/{ds}/{mkey}/{mk}: {len(sa)}, {len(sb)}"
        )

        det = compute_exact_paired_details(sa, sb)
        # Strict cross-check against frozen CSV values
        assert abs(det["wilcoxon_p_recomp"] - float(row["wilcoxon_p"])) < 1e-12
        assert abs(det["cohens_dz_recomp"] - float(row["cohens_dz"])) < 1e-9
        assert det["wins_recomp"] == int(row["wins"]) and det["losses_recomp"] == int(row["losses"])

        # For NLM + SwinFusion-Med, use exact Kaggle family Holm p from paired_vs_a4_soft_newgate.csv when clean/overall match
        out_row = dict(row)
        out_row["n_eff"] = det["n_eff"]
        out_row["wilcoxon_W"] = det["wilcoxon_W"]
        out_row["wlt"] = det["wlt"]
        # Cross-check NLM + SwinFusion against Kaggle CSV values
        if comp_key == "NLM_SwinFusion_Med":
            krow = p_nlm[(p_nlm["dataset"] == ds) & (p_nlm["regime"] == regime) & (p_nlm["metric"] == mk)]
            if len(krow) == 1:
                assert abs(float(krow["wilcoxon_p"].iloc[0]) - float(row["wilcoxon_p"])) < 1e-12
        enhanced_rows.append(out_row)

    out_df = pd.DataFrame(enhanced_rows)
    out_dir = REPO_ROOT / "results" / "paper_assets" / "extra_denoisers"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "paired_stats_enhanced.csv", index=False)
    print(f"Saved {out_dir / 'paired_stats_enhanced.csv'} ({len(out_df)} rows)", flush=True)
    return out_df


def make_figure5_component_attribution() -> None:
    """Generate clean 2-panel vector PDF Figure 5 (Component Attribution + OOD Generalization)."""
    tbl = pd.read_csv(REPO_ROOT / "results" / "paper_assets" / "final_paper_tables.csv")
    soft_ov = pd.read_csv(REPO_ROOT / "results" / "soft_base_exp" / "frozen_eval" / "overall_summary.csv")

    ab = tbl[(tbl["section"] == "ablation_ladder") & (tbl["regime"] == "overall")].copy()

    def get_val(ds: str, mkey: str, metric: str) -> float:
        if mkey == "A4_Soft_oldGate":
            sub = soft_ov[(soft_ov["dataset"] == ds) & (soft_ov["method"] == "A4_Soft")]
            return float(sub[metric].iloc[0])
        sub = ab[(ab["dataset"] == ds) & (ab["source_method_key"] == mkey)]
        return float(sub[metric].iloc[0])

    stages = [
        ("A0\u2192A1\n(Base LV)", "Patel_original", "A1_LV_Raw"),
        ("A1\u2192A2\n(Noise corr.)", "A1_LV_Raw", "A2_B2_Raw"),
        ("A2\u2192A4\n(Gated GF)", "A2_B2_Raw", "A4_B2_GF_Gated"),
        ("Hard\u2192Soft\nBase (S2)", "A4_B2_GF_Gated", "A4_Soft_oldGate"),
        ("OldGate\u2192\nN2 (q=25%)", "A4_Soft_oldGate", "A4_Soft_NewGate"),
        ("A4\u2192A5\n(Ridge abl.)", "A4_Soft_NewGate", "A5_Soft_NewGate"),
    ]

    datasets = [
        ("brats_confirmatory", "BraTS Test (n=16)", "#2563EB"),
        ("ixi", "IXI MRI (n=35)", "#059669"),
        ("ct_mri", "CT\u2013MRI (n=35)", "#D97706"),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(13.6, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.34)

    # Left panel stacked top/bottom for QAB/F and SSIM increments
    ax_q = fig.add_subplot(gs[0, 0])
    ax_s = fig.add_subplot(gs[1, 0], sharex=ax_q)
    ax_r = fig.add_subplot(gs[:, 1])

    x = np.arange(len(stages))
    bw = 0.25

    for i_ds, (ds_key, ds_lbl, color) in enumerate(datasets):
        offset = (i_ds - 1) * bw
        dq = [get_val(ds_key, m_to, "qabf") - get_val(ds_key, m_from, "qabf") for _, m_from, m_to in stages]
        ds_val = [get_val(ds_key, m_to, "ssim") - get_val(ds_key, m_from, "ssim") for _, m_from, m_to in stages]

        ax_q.bar(x + offset, dq, width=bw, color=color, alpha=0.90, edgecolor="#1E293B", linewidth=0.4, label=ds_lbl)
        ax_s.bar(x + offset, ds_val, width=bw, color=color, alpha=0.90, edgecolor="#1E293B", linewidth=0.4)

    ax_q.axhline(0.0, color="#334155", linewidth=0.8)
    ax_s.axhline(0.0, color="#334155", linewidth=0.8)
    ax_q.axvline(4.5, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.65)
    ax_s.axvline(4.5, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.65)

    ax_q.set_ylabel(r"$\Delta Q_{AB/F}$ (Stage Step)", fontsize=8.8)
    ax_q.set_title("(a) Stage-by-Stage Component Attribution (Overall Mixture)", loc="left", pad=6)
    ax_q.grid(axis="y", linestyle="--", alpha=0.28)
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)
    ax_q.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)
    plt.setp(ax_q.get_xticklabels(), visible=False)

    ax_s.set_ylabel(r"$\Delta$ SSIM (Stage Step)", fontsize=8.8)
    ax_s.set_xticks(x)
    ax_s.set_xticklabels([s[0] for s in stages], fontsize=7.9)
    ax_s.grid(axis="y", linestyle="--", alpha=0.28)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)

    # Annotate key causal transitions concisely
    ax_s.annotate("Soft S2 boost\n(+0.024 to +0.043 SSIM)", xy=(3.0, 0.043), xytext=(3.15, 0.072),
                  fontsize=7.3, fontweight="bold", color="#0F172A",
                  arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))

    # Right panel: External Generalization Delta (A5-Soft-NewGate minus Training-Free NA-SGF) across all 5 metrics
    xm = np.arange(len(METRICS))
    metric_labels = [r"$Q_{AB/F}$", "SSIM", "MS-SSIM", "VIF", "NMI"]
    for i_ds, (ds_key, ds_lbl, color) in enumerate(datasets):
        offset = (i_ds - 1) * bw
        deltas = [get_val(ds_key, "A5_Soft_NewGate", mk) - get_val(ds_key, "A4_Soft_NewGate", mk) for mk in METRICS]
        bars = ax_r.bar(xm + offset, deltas, width=bw, color=color, alpha=0.90, edgecolor="#1E293B", linewidth=0.4, label=ds_lbl)
        if ds_key == "ixi":
            for b, v in zip(bars, deltas):
                ax_r.text(b.get_x() + b.get_width() / 2.0, v - 0.0007, f"{v:+.4f}", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#047857", rotation=90)
        elif ds_key == "brats_confirmatory":
            for b, v in zip(bars[:1], deltas[:1]):
                ax_r.text(b.get_x() + b.get_width() / 2.0, v + 0.0006, f"{v:+.4f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1D4ED8", rotation=90)

    ax_r.axhline(0.0, color="#0F172A", linewidth=0.9)
    ax_r.set_xticks(xm)
    ax_r.set_xticklabels(metric_labels, fontsize=8.4)
    ax_r.set_ylabel(r"Delta ($\mathrm{A5\text{-}Soft\text{-}NewGate} - \mathrm{NA\text{-}SGF}$)", fontsize=8.8)
    ax_r.set_title("(b) Ridge Generalization Delta vs. Training-Free NA-SGF", loc="left", pad=6)
    ax_r.set_ylim(-0.0325, 0.0175)
    ax_r.grid(axis="y", linestyle="--", alpha=0.28)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)
    ax_r.text(
        0.02,
        0.03,
        "IXI unseen 15% Rician filter_active:\nRidge A5 collapses to 66.7% vs. 100.0% NA-SGF",
        transform=ax_r.transAxes,
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        color="#991B1B",
        va="bottom",
    )

    out_pdf = REPO_ROOT / "manuscript_q1" / "figures" / "fig5_component_attribution.pdf"
    out_png = REPO_ROOT / "manuscript_q1" / "figures" / "fig5_component_attribution.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}", flush=True)


if __name__ == "__main__":
    build_enhanced_paired_csv()
    make_figure5_component_attribution()
