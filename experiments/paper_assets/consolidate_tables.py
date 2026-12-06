"""Consolidate verified paper tables, paired statistical tests, and SUMMARY.md.

Reads only frozen patient-level CSVs from Phase 3B, Phase 4A, Soft-Base, and
Clean-Gate experiments without modifying any prior files, and writes:
  - results/paper_assets/final_paper_tables.csv
  - results/paper_assets/paired_stats_a4_soft_newgate.csv
  - results/paper_assets/SUMMARY.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.statistical_tests import BOOTSTRAP_SEED, apply_holm_correction, paired_stats

METRICS: tuple[str, ...] = ("qabf", "ssim", "ms_ssim", "vif", "nmi")
METRIC_DISPLAY = {
    "qabf": "QAB/F",
    "ssim": "SSIM",
    "ms_ssim": "MS-SSIM",
    "vif": "VIF",
    "nmi": "NMI",
}
DATASET_DISPLAY = {
    "brats_confirmatory": "BraTS Test (n=16)",
    "ixi": "IXI (n=35)",
    "ct_mri": "CT-MRI (n=35)",
}
EXPECTED_N = {"brats_confirmatory": 16, "ixi": 35, "ct_mri": 35}

ABLATION_METHODS: list[tuple[str, str]] = [
    ("A0 (Patel-derived)", "Patel_original"),
    ("A1", "A1_LV_Raw"),
    ("A2", "A2_B2_Raw"),
    ("A3", "A3_B2_GF_Ungated"),
    ("A4 (hard)", "A4_B2_GF_Gated"),
    ("A5 (hard)", "A5_B2_GF_Ridge"),
    ("A5-Soft (old gate)", "A5_Soft_oldGate"),
    ("A4-Soft-NewGate (ours)", "A4_Soft_NewGate"),
    ("A5-Soft-NewGate (Ridge ablation)", "A5_Soft_NewGate"),
]

EXTERNAL_COMPARATORS: list[tuple[str, str]] = [
    ("GFF", "GFF_original"),
    ("Bilateral + GFF", "Bilateral_GFF"),
    ("NLM + GFF", "NLM_GFF"),
    ("IFCNN-MAX", "IFCNN_MAX"),
    ("CDDFuse-MIF", "CDDFuse_MIF"),
    ("EMMA", "EMMA"),
    ("SwinFusion-Med", "SwinFusion_Med"),
    ("NLM + SwinFusion-Med", "NLM_SwinFusion_Med"),
    ("A4-Soft-NewGate (ours)", "A4_Soft_NewGate"),
]

PAIRED_COMPARISONS: list[tuple[str, str, tuple[str, ...]]] = [
    ("GFF", "GFF_original", ("brats_confirmatory", "ixi", "ct_mri")),
    ("NLM + GFF", "NLM_GFF", ("ixi", "ct_mri")),
    ("SwinFusion-Med", "SwinFusion_Med", ("ixi", "ct_mri")),
    ("NLM + SwinFusion-Med", "NLM_SwinFusion_Med", ("ixi", "ct_mri")),
    ("A5 (hard)", "A5_B2_GF_Ridge", ("brats_confirmatory", "ixi", "ct_mri")),
]


def load_unified_patient_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and cross-verify patient-level overall and clean score tables."""
    ps_dir = REPO_ROOT / "results" / "patient_scores"
    cg_dir = REPO_ROOT / "results" / "clean_gate_exp" / "frozen_eval"

    # Phase 4A BraTS
    br_ov = pd.read_csv(ps_dir / "phase4a_brats_patient_overall_scores.csv")
    br_ov = br_ov[br_ov.reference == "clean"][["dataset", "case_id", "method", *METRICS]]
    br_reg = pd.read_csv(ps_dir / "phase4a_brats_patient_regime_scores.csv")
    br_cl = br_reg[(br_reg.reference == "clean") & (br_reg.group == "clean")][
        ["dataset", "case_id", "method", *METRICS]
    ]

    # Phase 4A External (contains A0..A5 and GFF for ixi and ct_mri)
    ex_ov = pd.read_csv(ps_dir / "phase4a_external_patient_overall_scores.csv")
    ex_ov = ex_ov[ex_ov.reference == "clean"][["dataset", "case_id", "method", *METRICS]]
    ex_reg = pd.read_csv(ps_dir / "phase4a_external_patient_regime_scores.csv")
    ex_cl = ex_reg[(ex_reg.reference == "clean") & (ex_reg.group == "clean")][
        ["dataset", "case_id", "method", *METRICS]
    ]

    # Phase 3B External (contains Bilateral_GFF, NLM_GFF, DL models, plus GFF/Patel/A1/A4/A5)
    p3b_parts_ov = []
    p3b_parts_cl = []
    for ds_key, fname in (("ixi", "phase3b_ixi_patient_scores.csv"), ("ct_mri", "phase3b_ct_mri_patient_scores.csv")):
        df3b = pd.read_csv(ps_dir / fname)
        df3b = df3b[df3b.reference == "clean"].copy()
        df3b["dataset"] = ds_key
        p3b_parts_ov.append(df3b[df3b.regime == "overall"][["dataset", "case_id", "method", *METRICS]])
        p3b_parts_cl.append(df3b[df3b.regime == "clean"][["dataset", "case_id", "method", *METRICS]])
    p3b_ov = pd.concat(p3b_parts_ov, ignore_index=True)
    p3b_cl = pd.concat(p3b_parts_cl, ignore_index=True)

    # Verify parity on shared (dataset, case_id, method) between Phase 4A External and Phase 3B
    for label, d4, d3 in (("overall", ex_ov, p3b_ov), ("clean", ex_cl, p3b_cl)):
        m = d4.merge(d3, on=["dataset", "case_id", "method"], suffixes=("_4a", "_3b"))
        assert len(m) > 0
        for mk in METRICS:
            diff = float(np.max(np.abs(m[f"{mk}_4a"] - m[f"{mk}_3b"])))
            assert diff < 1e-6, f"Phase 4A vs Phase 3B mismatch ({label}, {mk}): {diff}"

    # Clean-gate experiment frozen eval
    cg_ov = pd.read_csv(cg_dir / "patient_overall_scores.csv")[["dataset", "case_id", "method", *METRICS]]
    cg_cl = pd.read_csv(cg_dir / "patient_clean_scores.csv")[["dataset", "case_id", "method", *METRICS]]

    # Verify parity between A5_hard (cg) and A5_B2_GF_Ridge (phase4a)
    p4_ov_all = pd.concat([br_ov, ex_ov], ignore_index=True)
    p4_cl_all = pd.concat([br_cl, ex_cl], ignore_index=True)
    for label, p4, cg in (("overall", p4_ov_all, cg_ov), ("clean", p4_cl_all, cg_cl)):
        a5_4 = p4[p4.method == "A5_B2_GF_Ridge"]
        a5_c = cg[cg.method == "A5_hard"].replace({"A5_hard": "A5_B2_GF_Ridge"})
        m = a5_4.merge(a5_c, on=["dataset", "case_id", "method"], suffixes=("_p4", "_cg"))
        assert len(m) == 86
        for mk in METRICS:
            diff = float(np.max(np.abs(m[f"{mk}_p4"] - m[f"{mk}_cg"])))
            assert diff < 1e-6, f"A5_hard vs A5_B2_GF_Ridge mismatch ({label}, {mk}): {diff}"

    # Combine unique rows (prefer Phase 4A + add Phase 3B extra methods + add Clean-Gate new methods)
    p3b_extra_methods = ["Bilateral_GFF", "NLM_GFF", "IFCNN_MAX", "CDDFuse_MIF", "EMMA", "SwinFusion_Med"]
    cg_new_methods = ["A5_Soft_oldGate", "A4_Soft_NewGate", "A5_Soft_NewGate"]

    ov_parts = [
        p4_ov_all,
        p3b_ov[p3b_ov.method.isin(p3b_extra_methods)],
        cg_ov[cg_ov.method.isin(cg_new_methods)],
    ]
    cl_parts = [
        p4_cl_all,
        p3b_cl[p3b_cl.method.isin(p3b_extra_methods)],
        cg_cl[cg_cl.method.isin(cg_new_methods)],
    ]

    # NLM (N2_q25_tau0.015) + SwinFusion-Med (Kaggle T4 GPU evaluation)
    nlm_dir = REPO_ROOT / "results" / "paper_assets" / "nlm_swinfusion"
    if (nlm_dir / "patient_overall_scores.csv").exists() and (nlm_dir / "patient_clean_scores.csv").exists():
        nlm_ov = pd.read_csv(nlm_dir / "patient_overall_scores.csv")[["dataset", "case_id", "method", *METRICS]]
        nlm_cl = pd.read_csv(nlm_dir / "patient_clean_scores.csv")[["dataset", "case_id", "method", *METRICS]]
        ov_parts.append(nlm_ov)
        cl_parts.append(nlm_cl)

    ov_all = pd.concat(ov_parts, ignore_index=True)
    cl_all = pd.concat(cl_parts, ignore_index=True)
    return ov_all, cl_all


def build_master_table(ov_df: pd.DataFrame, cl_df: pd.DataFrame) -> pd.DataFrame:
    """Assemble final_paper_tables.csv covering ablation ladder and external comparators."""
    rows: list[dict[str, Any]] = []
    for section, spec_list in (
        ("ablation_ladder", ABLATION_METHODS),
        ("external_comparator", EXTERNAL_COMPARATORS),
    ):
        for regime_name, df_src in (("overall", ov_df), ("clean", cl_df)):
            for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
                sub_ds = df_src[df_src.dataset == ds_key]
                for display_label, method_key in spec_list:
                    sub_m = sub_ds[sub_ds.method == method_key]
                    if sub_m.empty:
                        continue
                    n_subj = int(sub_m["case_id"].nunique())
                    assert n_subj == EXPECTED_N[ds_key], (
                        f"Subject count mismatch for {ds_key}/{method_key}/{regime_name}: {n_subj}"
                    )
                    rec: dict[str, Any] = {
                        "section": section,
                        "dataset": ds_key,
                        "regime": regime_name,
                        "method_label": display_label,
                        "source_method_key": method_key,
                        "n_subjects": n_subj,
                    }
                    for mk in METRICS:
                        rec[mk] = float(sub_m[mk].mean())
                        rec[f"{mk}_std"] = float(sub_m[mk].std(ddof=1))
                    rows.append(rec)
    return pd.DataFrame(rows)


def compute_paired_tests(ov_df: pd.DataFrame, cl_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Wilcoxon + paired bootstrap 95% CI + Holm-Bonferroni vs key comparators."""
    stat_rows: list[dict[str, Any]] = []
    for regime_name, df_src in (("overall", ov_df), ("clean", cl_df)):
        for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
            sub = df_src[df_src.dataset == ds_key]
            family: list[dict[str, Any]] = []
            for comp_label, comp_key, valid_ds in PAIRED_COMPARISONS:
                if ds_key not in valid_ds:
                    continue
                xa_df = sub[sub.method == "A4_Soft_NewGate"].set_index("case_id")
                xb_df = sub[sub.method == comp_key].set_index("case_id")
                assert set(xa_df.index) == set(xb_df.index)
                for mk in METRICS:
                    sa = xa_df[mk].to_dict()
                    sb = xb_df[mk].to_dict()
                    st = paired_stats(
                        sa,
                        sb,
                        comparison_name=f"A4-Soft-NewGate vs {comp_label}",
                        n_boot=10000,
                    )
                    family.append(
                        {
                            "regime": regime_name,
                            "dataset": ds_key,
                            "comparator": comp_label,
                            "comparator_key": comp_key,
                            "metric": mk,
                            **st,
                        }
                    )
            stat_rows.extend(apply_holm_correction(family, p_key="wilcoxon_p", out_key="holm_p"))
    return pd.DataFrame(stat_rows)


def _fmt_table_md(df_t: pd.DataFrame, section: str, regime: str, ds_key: str) -> str:
    sub = df_t[(df_t.section == section) & (df_t.regime == regime) & (df_t.dataset == ds_key)]
    lines = [
        "| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    best = {mk: float(sub[mk].max()) for mk in METRICS}
    for _, r in sub.iterrows():
        vals = []
        for mk in METRICS:
            v = float(r[mk])
            s = f"{v:.4f}"
            if abs(v - best[mk]) < 1e-12:
                s = f"**{s}**"
            vals.append(s)
        lines.append(f"| {r['method_label']} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_summary_md(master_df: pd.DataFrame, stats_df: pd.DataFrame, out_path: Path) -> None:
    """Write consolidated SUMMARY.md from verified CSVs only."""
    cg_dir = REPO_ROOT / "results" / "clean_gate_exp" / "frozen_eval"
    sb_dir = REPO_ROOT / "results" / "soft_base_exp" / "frozen_eval"

    tm = pd.read_csv(cg_dir / "timing_summary_overall_256x256.csv").set_index("method")
    tm_sb = pd.read_csv(sb_dir / "timing_summary_overall_256x256.csv").set_index("method")
    jp_new = pd.read_csv(cg_dir / "switch_boundary_jump_summary.csv")
    jp_sb = pd.read_csv(sb_dir / "switch_boundary_jump_summary.csv")
    bi_new = pd.read_csv(cg_dir / "asymmetric_bias_summary.csv")
    bi_sb = pd.read_csv(sb_dir / "asymmetric_bias_overall_summary.csv")
    gate_src = pd.read_csv(cg_dir / "gate_activation_by_source.csv")

    lines: list[str] = [
        "# Final Paper Assets & Consolidated Benchmark Summary",
        "",
        "Algorithmic core locked: training-free **`A4-Soft-NewGate`** (`S2_r2_eps1e-3` edge-aligned soft base weights + `N2_q25_tau0.015` Immerkaer 3x3 low-gradient foreground noise gate + fixed-`kappa` excess-noise-gated self-guided detail filter). All numbers below are aggregated directly from verified patient-level CSV outputs (BraTS Test `n=16`, IXI `n=35`, External CT-MRI `n=35`).",
        "",
        "## 1. Publication Figures Generated",
        "- `fig1_qualitative_comparison.pdf/.png`: Two external asymmetric test cases (`IXI002` T1 10% / T2 2% Rician; `CT-MRI sub-01` CT 10% / MRI 2% Rician) with `64x64` ROI zoom insets comparing Clean Ref 1, Corrupted Sources 1 & 2, `GFF`, `SwinFusion-Med`, `A5 (hard)`, and `A4-Soft-NewGate`.",
        "- `fig2_weight_maps_and_jumps.pdf/.png`: Side-by-side base weight maps (`A1 Raw LV`, `A5 Hard WTA`, `A4-Soft-NewGate`) and 1D switch-boundary intensity profiles demonstrating hard-switching artifact elimination and peak jump reductions of 92% (IXI002 slice) and 86% (CT-MRI sub-01 slice).",
        "- `fig3_clean_gate_separation.pdf/.png`: Clean vs. 2%-noise external test slice noise-proxy distributions (`n=105` slices each on IXI T1 & CT-MRI MRI) comparing legacy `N0` against `N2 (q=25%)` at threshold `tau = 0.015`.",
        "",
        "## 2. Ablation Ladder (Overall Noisy Mixture)",
        "",
    ]

    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        lines.extend([f"### {DATASET_DISPLAY[ds_key]} — Overall", "", _fmt_table_md(master_df, "ablation_ladder", "overall", ds_key), ""])

    lines.extend(["## 3. Ablation Ladder (Clean-Only Slices)", ""])
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        lines.extend([f"### {DATASET_DISPLAY[ds_key]} — Clean", "", _fmt_table_md(master_df, "ablation_ladder", "clean", ds_key), ""])

    lines.extend(["## 4. External Baseline & Deep Learning Comparators (IXI n=35, CT-MRI n=35)", ""])
    nlm_timing_path = REPO_ROOT / "results" / "paper_assets" / "nlm_swinfusion" / "timing_summary.json"
    if nlm_timing_path.exists():
        nlm_timing = json.loads(nlm_timing_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"> `NLM + SwinFusion-Med` (NLM gated by `N2_q25_tau0.015` + official `SwinFusion-Med` weights) was executed on Kaggle `{nlm_timing['device']}` GPU (`PyTorch {nlm_timing['torch_version']}`) using identical deterministic Phase 2 external seeds.",
                "",
            ]
        )
    else:
        nlm_timing = None
    for regime in ("overall", "clean"):
        for ds_key in ("ixi", "ct_mri"):
            lines.extend(
                [
                    f"### {DATASET_DISPLAY[ds_key]} — {regime.title()}",
                    "",
                    _fmt_table_md(master_df, "external_comparator", regime, ds_key),
                    "",
                ]
            )

    lines.extend(
        [
            "## 5. Subject-Level Paired Statistics (`A4-Soft-NewGate` minus Comparator)",
            "",
            f"Paired Wilcoxon signed-rank p-values (Holm-Bonferroni corrected within each `(regime, dataset)` family) and 10,000-resample paired bootstrap 95% CIs (`BOOTSTRAP_SEED={BOOTSTRAP_SEED}`).",
            "",
        ]
    )
    for regime in ("overall", "clean"):
        sub_s = stats_df[stats_df.regime == regime]
        lines.extend(
            [
                f"### {regime.title()} Regime",
                "",
                "| Dataset | Comparator | Metric | Mean Delta | 95% Bootstrap CI | Wilcoxon p | Holm p | Wins / n |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in sub_s.iterrows():
            ci_s = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
            lines.append(
                f"| {DATASET_DISPLAY[r['dataset']]} | {r['comparator']} | {METRIC_DISPLAY[r['metric']]} | "
                f"{r['mean_diff']:+.4f} | {ci_s} | {r['wilcoxon_p']:.3e} | {r['holm_p']:.3e} | {int(r['wins'])}/{int(r['n_cases'])} |"
            )
        lines.append("")

    # Section 6: Mechanism diagnostics (clean gate, switch jumps, asymmetric bias, CPU runtime)
    lines.extend(
        [
            "## 6. Clean Gate, Switch-Boundary Jump, Asymmetric Weight & Runtime Diagnostics",
            "",
            "### Clean-Slice Gate Activation Rate (%, threshold tau = 0.015)",
            "| Cohort | Channel | Old Gate (`N0`) | New Gate (`N2_q25`) |",
            "|---|---|---:|---:|",
        ]
    )
    clean_g = gate_src[gate_src.group == "clean"]
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        srcs = sorted(clean_g[clean_g.dataset == ds_key]["source"].unique())
        for src in srcs:
            old_v = 100.0 * float(clean_g[(clean_g.dataset == ds_key) & (clean_g.source == src) & (clean_g.gate == "OldGate_A4")]["gate_exceeded"].iloc[0])
            new_v = 100.0 * float(clean_g[(clean_g.dataset == ds_key) & (clean_g.source == src) & (clean_g.gate == "NewGate_A4")]["gate_exceeded"].iloc[0])
            lines.append(f"| {DATASET_DISPLAY[ds_key]} | {src} | {old_v:.1f}% | {new_v:.1f}% |")
    lines.append("")

    lines.extend(
        [
            "### Switch-Boundary Jump & Asymmetric Foreground Weight (Noisy Source)",
            "| Cohort | Method | Base Jump | Fused Jump | FG Noisy Source Weight |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for ds_key in ("brats_confirmatory", "ixi", "ct_mri"):
        jh = jp_sb[(jp_sb.dataset == ds_key) & (jp_sb.method == "A5_hard")].iloc[0]
        bh = bi_sb[(bi_sb.dataset == ds_key) & (bi_sb.method == "A5_hard")].iloc[0]
        jn = jp_new[(jp_new.dataset == ds_key) & (jp_new.method == "A4_Soft_NewGate")].iloc[0]
        bn = bi_new[(bi_new.dataset == ds_key) & (bi_new.method == "A4_Soft_NewGate")].iloc[0]
        lines.append(
            f"| {DATASET_DISPLAY[ds_key]} | A5 (hard) | {jh['switch_mean_abs_base_jump']:.4f} | {jh['switch_mean_abs_fused_jump']:.4f} | {bh['noisy_weight_mean']:.3f} |"
        )
        lines.append(
            f"| {DATASET_DISPLAY[ds_key]} | A4-Soft-NewGate | {jn['switch_mean_abs_base_jump']:.4f} | {jn['switch_mean_abs_fused_jump']:.4f} | {bn['noisy_weight_mean']:.3f} |"
        )
    lines.append("")

    lines.extend(
        [
            "### Single-Thread CPU Runtime (ms per 256x256 Pair)",
            "| Method | Mean (ms) | Median (ms) |",
            "|---|---:|---:|",
            f"| A5 (hard) | {tm_sb.loc['A5_hard', 'mean_ms']:.2f} | {tm_sb.loc['A5_hard', 'median_ms']:.2f} |",
            f"| A5-Soft (old gate) | {tm_sb.loc['A5_Soft', 'mean_ms']:.2f} | {tm_sb.loc['A5_Soft', 'median_ms']:.2f} |",
            f"| GFF | {tm.loc['GFF_original', 'mean_ms']:.2f} | {tm.loc['GFF_original', 'median_ms']:.2f} |",
            f"| A4-Soft-NewGate (ours) | {tm.loc['A4_Soft_NewGate', 'mean_ms']:.2f} | {tm.loc['A4_Soft_NewGate', 'median_ms']:.2f} |",
            f"| A5-Soft-NewGate | {tm.loc['A5_Soft_NewGate', 'mean_ms']:.2f} | {tm.loc['A5_Soft_NewGate', 'median_ms']:.2f} |",
            "",
        ]
    )

    if nlm_timing is not None:
        lines.extend(
            [
                f"### `NLM (N2_q25_tau0.015) + SwinFusion-Med` GPU Runtime ({nlm_timing['device']}, PyTorch {nlm_timing['torch_version']})",
                "| Cohort | Pairs | Total Wall (s) | NLM+Gate Mean (ms) | SwinFusion GPU Mean (ms) | Combined Mean (ms) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for t in nlm_timing["per_cohort"]:
            lines.append(
                f"| {DATASET_DISPLAY[t['dataset']]} | {t['n_pairs']} | {t['wall_total_sec']:.2f} | "
                f"{t['nlm_gate_mean_ms']:.2f} | {t['swinfusion_gpu_mean_ms']:.2f} | {t['combined_mean_ms']:.2f} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    out_dir = REPO_ROOT / "results" / "paper_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    ov_df, cl_df = load_unified_patient_scores()
    master_df = build_master_table(ov_df, cl_df)
    stats_df = compute_paired_tests(ov_df, cl_df)

    master_df.to_csv(out_dir / "final_paper_tables.csv", index=False)
    stats_df.to_csv(out_dir / "paired_stats_a4_soft_newgate.csv", index=False)
    write_summary_md(master_df, stats_df, out_dir / "SUMMARY.md")

    print(f"Saved {out_dir / 'final_paper_tables.csv'} ({len(master_df)} rows)")
    print(f"Saved {out_dir / 'paired_stats_a4_soft_newgate.csv'} ({len(stats_df)} rows)")
    print(f"Saved {out_dir / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
