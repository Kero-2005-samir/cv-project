"""Step 5: Build programmatic master comparison table and report for A5 (hard) vs A5-Soft, GFF, SwinFusion-Med."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]


def main() -> None:
    res_dir = REPO_ROOT / "results" / "soft_base_exp"
    eval_dir = res_dir / "frozen_eval"
    tbl_dir = REPO_ROOT / "results" / "tables"
    tim_dir = REPO_ROOT / "results" / "timing"

    ov = pd.read_csv(eval_dir / "overall_summary.csv")
    cl = pd.read_csv(eval_dir / "clean_summary.csv")
    jp = pd.read_csv(eval_dir / "switch_boundary_jump_summary.csv")
    bs = pd.read_csv(eval_dir / "asymmetric_bias_overall_summary.csv")
    tm = pd.read_csv(eval_dir / "timing_summary_overall_256x256.csv").set_index("method")
    st = pd.read_csv(eval_dir / "paired_statistics.csv")

    p4a_brats_ov = pd.read_csv(tbl_dir / "phase4a_brats_overall_summary.csv")
    p4a_brats_reg = pd.read_csv(tbl_dir / "phase4a_brats_regime_summary.csv")
    p3b_ixi_ov = pd.read_csv(tbl_dir / "phase3b_ixi_overall.csv")
    p3b_ixi_cl = pd.read_csv(tbl_dir / "phase3b_ixi_clean.csv")
    p3b_ct_ov = pd.read_csv(tbl_dir / "phase3b_ct_mri_overall.csv")
    p3b_ct_cl = pd.read_csv(tbl_dir / "phase3b_ct_mri_clean.csv")
    p3b_tm = pd.read_csv(tim_dir / "phase3b_timing_benchmark.csv").set_index("method")

    rows = []
    for ds in ("brats_confirmatory", "ixi", "ct_mri"):
        for method in ("A5_hard", "A5_Soft", "A4_hard", "A4_Soft", "GFF_original", "SwinFusion_Med"):
            if method == "SwinFusion_Med" and ds == "brats_confirmatory":
                continue

            rec = {"dataset": ds, "method": method}
            if method in ("A5_hard", "A5_Soft", "A4_hard", "A4_Soft"):
                ro = ov[(ov.dataset == ds) & (ov.method == method)].iloc[0]
                rc = cl[(cl.dataset == ds) & (cl.method == method)].iloc[0]
                rj = jp[(jp.dataset == ds) & (jp.method == method)].iloc[0]
                rb = bs[(bs.dataset == ds) & (bs.method == method)].iloc[0]
                rec["switch_base_jump"] = float(rj["switch_mean_abs_base_jump"])
                rec["switch_fused_jump"] = float(rj["switch_mean_abs_fused_jump"])
                rec["asym_noisy_weight"] = float(rb["noisy_weight_mean"])
                rec["runtime_256_ms"] = f"{float(tm.loc[method, 'mean_ms']):.2f} (CPU)"
            elif method == "GFF_original":
                if ds == "brats_confirmatory":
                    ro = p4a_brats_ov[p4a_brats_ov.method == "GFF_original"].iloc[0]
                    rc = p4a_brats_reg[(p4a_brats_reg.group == "clean") & (p4a_brats_reg.method == "GFF_original")].iloc[0]
                elif ds == "ixi":
                    ro = p3b_ixi_ov[p3b_ixi_ov.method == "GFF_original"].iloc[0]
                    rc = p3b_ixi_cl[p3b_ixi_cl.method == "GFF_original"].iloc[0]
                else:
                    ro = p3b_ct_ov[p3b_ct_ov.method == "GFF_original"].iloc[0]
                    rc = p3b_ct_cl[p3b_ct_cl.method == "GFF_original"].iloc[0]
                rj = jp[(jp.dataset == ds) & (jp.method == "GFF_original")].iloc[0]
                rec["switch_base_jump"] = None
                rec["switch_fused_jump"] = float(rj["switch_mean_abs_fused_jump"])
                rec["asym_noisy_weight"] = None
                rec["runtime_256_ms"] = f"{float(tm.loc['GFF_original', 'mean_ms']):.2f} (CPU)"
            else:  # SwinFusion_Med
                if ds == "ixi":
                    ro = p3b_ixi_ov[p3b_ixi_ov.method == "SwinFusion_Med"].iloc[0]
                    rc = p3b_ixi_cl[p3b_ixi_cl.method == "SwinFusion_Med"].iloc[0]
                else:
                    ro = p3b_ct_ov[p3b_ct_ov.method == "SwinFusion_Med"].iloc[0]
                    rc = p3b_ct_cl[p3b_ct_cl.method == "SwinFusion_Med"].iloc[0]
                rec["switch_base_jump"] = None
                rec["switch_fused_jump"] = None
                rec["asym_noisy_weight"] = None
                rec["runtime_256_ms"] = f"{float(p3b_tm.loc['SwinFusion_Med', 'mean_ms']):.2f} (CUDA)"

            for k in ("qabf", "ssim", "ms_ssim", "vif", "nmi"):
                rec[f"overall_{k}"] = float(ro[k])
                rec[f"clean_{k}"] = float(rc[k])
            rows.append(rec)

    master = pd.DataFrame(rows)
    master.to_csv(eval_dir / "master_comparison_table.csv", index=False)

    # Also build concise markdown report
    lines = [
        "# Soft Base-Layer Experiment Report (`S2_r2_eps1e-3`)",
        "",
        "- **Selected Soft Base Rule:** Option S2 (`r_b=2`, `eps_b=1e-3`), shared across domains, frozen strictly from Harvard dev (`n=50`) & BraTS dev (`n=12`).",
        "- **Symmetry Check:** `max |fuse(I1, I2) - fuse(I2, I1)| <= 2.72e-15` across all 14 candidate rules and `4.44e-16` on the frozen winning config.",
        "- **Archive Parity:** `A4_hard` & `A5_hard` match Phase 4A (`<1e-6`) and Phase 4B (`<1e-10`).",
        "",
        "## Frozen Test Comparison (`A5 (hard)` vs `A5-Soft`, `GFF`, `SwinFusion-Med`)",
        "",
        "| Dataset | Method | Overall QAB/F | Overall SSIM | Overall MS-SSIM | Overall VIF | Overall NMI | Clean QAB/F | Clean SSIM | Clean MS-SSIM | Clean VIF | Clean NMI | Switch Base Jump | Switch Fused Jump | Asym Noisy Weight | Runtime (256x256) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in master[master.method.isin(["A5_hard", "A5_Soft", "GFF_original", "SwinFusion_Med"])].iterrows():
        sbj = f"{r['switch_base_jump']:.4f}" if pd.notna(r["switch_base_jump"]) else "—"
        sfj = f"{r['switch_fused_jump']:.4f}" if pd.notna(r["switch_fused_jump"]) else "—"
        anw = f"{r['asym_noisy_weight']:.4f}" if pd.notna(r["asym_noisy_weight"]) else "—"
        lines.append(
            f"| {r['dataset']} | `{r['method']}` | "
            f"{r['overall_qabf']:.4f} | {r['overall_ssim']:.4f} | {r['overall_ms_ssim']:.4f} | {r['overall_vif']:.4f} | {r['overall_nmi']:.4f} | "
            f"{r['clean_qabf']:.4f} | {r['clean_ssim']:.4f} | {r['clean_ms_ssim']:.4f} | {r['clean_vif']:.4f} | {r['clean_nmi']:.4f} | "
            f"{sbj} | {sfj} | {anw} | {r['runtime_256_ms']} |"
        )

    lines.extend([
        "",
        "## Subject-Level Paired Statistics (`A5_Soft` minus `A5_hard`)",
        "",
        "| Regime | Dataset | Metric | Diff | 95% Boot CI | Wilcoxon p | Holm p | Cohen dz | W/L/T |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ])
    sub_st = st[st.comparison == "A5_Soft minus A5_hard"]
    for _, r in sub_st.iterrows():
        hp = f"{r['holm_p']:.3e}" if pd.notna(r["holm_p"]) else "—"
        lines.append(
            f"| {r['regime']} | {r['dataset']} | {r['metric']} | {r['mean_diff']:+.4f} | "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['wilcoxon_p']:.3e} | {hp} | "
            f"{r['cohens_dz']:+.2f} | {int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])} |"
        )

    (res_dir / "SOFT_BASE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved master_comparison_table.csv and SOFT_BASE_REPORT.md")


if __name__ == "__main__":
    main()
