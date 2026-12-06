"""Step 5: Generate CLEAN_GATE_REPORT.md summarizing calibration, dev CV, gate activation, and frozen test comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]


def main() -> None:
    res_dir = REPO_ROOT / "results" / "clean_gate_exp"
    eval_dir = res_dir / "frozen_eval"
    dev_dir = res_dir / "dev"

    cfg = json.loads((res_dir / "frozen_clean_gate_config.json").read_text(encoding="utf-8"))
    master = pd.read_csv(eval_dir / "master_comparison_table.csv")
    gate_src = pd.read_csv(eval_dir / "gate_activation_by_source.csv")
    st = pd.read_csv(eval_dir / "paired_statistics.csv")
    loso = pd.read_csv(dev_dir / "brats_dev_loso_cv_summary.csv")

    lines = [
        "# Clean-Gate Soft-Base GF-Ridge Report (`N2_q25_tau0.015` + `S2_r2_eps1e-3`)",
        "",
        f"- **Selected Clean Gate:** `{cfg['selected_gate']['name']}` (`estimator={cfg['selected_gate']['estimator']}`, `q={cfg['selected_gate']['q']}%`, `tau={cfg['selected_gate']['tau']}`)",
        f"- **Fixed Soft Base:** `{cfg['soft_base_config']['name']}` (`r_b={cfg['soft_base_config']['r_b']}`, `eps_b={cfg['soft_base_config']['eps_b']}`)",
        f"- **Symmetry Check:** `max |fuse(I1, I2) - fuse(I2, I1)| = {cfg['symmetry_check']['max_fused_asymmetry']:.2e}` (< `1e-6`)",
        "",
        "## 1. Clean-Slice Gate Activation Rate (%) by Cohort & Source Modality",
        "",
        "| Cohort | Source | Old Gate (`N0, tau=0.015`) | New Gate (`N2, q=25%, tau=0.015`) | Mean Old `n` | Mean New `n` |",
        "|---|---|---:|---:|---:|---:|",
    ]
    clean_g = gate_src[gate_src.group == "clean"]
    for ds in ("brats_confirmatory", "ixi", "ct_mri"):
        srcs = sorted(clean_g[clean_g.dataset == ds]["source"].unique())
        for src in srcs:
            r_old = clean_g[(clean_g.dataset == ds) & (clean_g.source == src) & (clean_g.gate == "OldGate_A4")].iloc[0]
            r_new = clean_g[(clean_g.dataset == ds) & (clean_g.source == src) & (clean_g.gate == "NewGate_A4")].iloc[0]
            lines.append(
                f"| {ds} | {src} | {100.0 * r_old['gate_exceeded']:.1f}% | {100.0 * r_new['gate_exceeded']:.1f}% | "
                f"{r_old['noise_proxy']:.4f} | {r_new['noise_proxy']:.4f} |"
            )

    lines.extend([
        "",
        "## 2. BraTS Dev 12-Fold LOSO CV vs Frozen Test Delta (`A5-Soft-NewGate` minus `A4-Soft-NewGate`)",
        "",
        "| Split | QAB/F (A4) | QAB/F (A5) | Delta QAB/F | Delta SSIM | Delta MS-SSIM | Delta VIF | Delta NMI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    r4_cv = loso[loso.method == "A4_Soft_NewGate"].iloc[0]
    r5_cv = loso[loso.method == "A5_Soft_NewGate"].iloc[0]
    lines.append(
        f"| BraTS Dev LOSO CV (n=12) | {r4_cv['qabf']:.4f} | {r5_cv['qabf']:.4f} | "
        f"{r5_cv['qabf'] - r4_cv['qabf']:+.4f} | {r5_cv['ssim'] - r4_cv['ssim']:+.4f} | "
        f"{r5_cv['ms_ssim'] - r4_cv['ms_ssim']:+.4f} | {r5_cv['vif'] - r4_cv['vif']:+.4f} | {r5_cv['nmi'] - r4_cv['nmi']:+.4f} |"
    )
    for ds in ("brats_confirmatory", "ixi", "ct_mri"):
        sub = st[(st.regime == "overall") & (st.dataset == ds) & (st.comparison == "A5_Soft_NewGate minus A4_Soft_NewGate")].set_index("metric")
        lines.append(
            f"| {ds} (overall test) | {sub.loc['qabf', 'mean_b']:.4f} | {sub.loc['qabf', 'mean_a']:.4f} | "
            f"{sub.loc['qabf', 'mean_diff']:+.4f} | {sub.loc['ssim', 'mean_diff']:+.4f} | "
            f"{sub.loc['ms_ssim', 'mean_diff']:+.4f} | {sub.loc['vif', 'mean_diff']:+.4f} | {sub.loc['nmi', 'mean_diff']:+.4f} |"
        )

    lines.extend([
        "",
        "## 3. Master Frozen Test Comparison (`A5 (hard)` vs `A5-Soft (old gate)`, `A4-Soft-NewGate`, `A5-Soft-NewGate`, `GFF`, `SwinFusion-Med`)",
        "",
        "| Dataset | Method | Clean Gate % | Clean QAB/F | Clean SSIM | Clean MS-SSIM | Clean VIF | Clean NMI | Overall QAB/F | Overall SSIM | Overall MS-SSIM | Overall VIF | Overall NMI | Switch Base Jump | Switch Fused Jump | Asym Noisy Wt | Runtime (256x256) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in master.iterrows():
        cga = f"{r['clean_gate_act_pct']:.1f}%" if pd.notna(r["clean_gate_act_pct"]) else "—"
        sbj = f"{r['switch_base_jump']:.4f}" if pd.notna(r["switch_base_jump"]) else "—"
        sfj = f"{r['switch_fused_jump']:.4f}" if pd.notna(r["switch_fused_jump"]) else "—"
        anw = f"{r['asym_noisy_weight']:.4f}" if pd.notna(r["asym_noisy_weight"]) else "—"
        lines.append(
            f"| {r['dataset']} | `{r['method']}` | {cga} | "
            f"{r['clean_qabf']:.4f} | {r['clean_ssim']:.4f} | {r['clean_ms_ssim']:.4f} | {r['clean_vif']:.4f} | {r['clean_nmi']:.4f} | "
            f"{r['overall_qabf']:.4f} | {r['overall_ssim']:.4f} | {r['overall_ms_ssim']:.4f} | {r['overall_vif']:.4f} | {r['overall_nmi']:.4f} | "
            f"{sbj} | {sfj} | {anw} | {r['runtime_256_ms']} |"
        )

    lines.extend([
        "",
        "## 4. Clean Subject-Level Win Rates vs GFF (`A4-Soft-NewGate` & `A5-Soft-NewGate` minus `GFF_original`)",
        "",
        "| Dataset | Comparison | Metric | Mean Diff | 95% Boot CI | Wilcoxon p | Holm p | W/L/T |",
        "|---|---|---|---:|---|---:|---:|---|",
    ])
    gff_st = st[(st.regime == "clean") & (st.comparison.str.endswith("minus GFF_original"))]
    for _, r in gff_st.iterrows():
        lines.append(
            f"| {r['dataset']} | `{r['comparison']}` | {r['metric']} | {r['mean_diff']:+.4f} | "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['wilcoxon_p']:.3e} | {r['holm_p']:.3e} | "
            f"{int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])} |"
        )

    (res_dir / "CLEAN_GATE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {res_dir / 'CLEAN_GATE_REPORT.md'}")


if __name__ == "__main__":
    main()
