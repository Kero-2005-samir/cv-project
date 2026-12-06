"""Programmatically build Q1 Elsevier manuscript manuscript_q1/main.tex from verified CSV/JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

MAN_DIR = Path(__file__).resolve().parent
REPO_ROOT = MAN_DIR.parent
PA_DIR = REPO_ROOT / "results" / "paper_assets"
CG_DIR = REPO_ROOT / "results" / "clean_gate_exp"
SB_DIR = REPO_ROOT / "results" / "soft_base_exp"
NLM_DIR = PA_DIR / "nlm_swinfusion_out"
EXD_DIR = PA_DIR / "extra_denoisers"

METRICS = ("qabf", "ssim", "ms_ssim", "vif", "nmi")


def fmt_p(p: float) -> str:
    if p < 1e-4:
        s = f"{p:.2e}"
        base, exp = s.split("e")
        return f"${base}\\times 10^{{{int(exp)}}}$"
    return f"{p:.4f}"


def fmt_w(w: float) -> str:
    return f"{int(round(w))}" if abs(w - round(w)) < 1e-6 else f"{w:.1f}"


def load_all_verified_data() -> dict:
    tbl = pd.read_csv(PA_DIR / "final_paper_tables.csv")
    stats = pd.read_csv(EXD_DIR / "paired_stats_enhanced.csv")
    exd_sum = pd.read_csv(EXD_DIR / "summary_overall_and_clean.csv")
    exd_tm = pd.read_csv(EXD_DIR / "runtime_extra_denoisers.csv").set_index("method_key")
    rev_dir = PA_DIR / "reviewer_followups"
    rev_sum = pd.read_csv(rev_dir / "summary_metrics.csv")
    rev_tm = pd.read_csv(rev_dir / "runtime_followups.csv").set_index("method")
    rev_cis = pd.read_csv(rev_dir / "subject_level_jump_weight_cis.csv")
    nlm_sum = pd.read_csv(NLM_DIR / "summary_overall_and_clean.csv")
    nlm_paired = pd.read_csv(NLM_DIR / "paired_vs_a4_soft_newgate.csv")
    nlm_timing = json.loads((NLM_DIR / "timing_summary.json").read_text(encoding="utf-8"))
    cfg = json.loads((CG_DIR / "frozen_clean_gate_config.json").read_text(encoding="utf-8"))
    gate_src = pd.read_csv(CG_DIR / "frozen_eval" / "gate_activation_by_source.csv")
    loso = pd.read_csv(CG_DIR / "dev" / "brats_dev_loso_cv_summary.csv")
    cal = pd.read_csv(CG_DIR / "dev" / "dev_noise_calibration_real.csv")
    dev_cand = pd.read_csv(CG_DIR / "dev" / "dev_gate_candidates.csv")
    jp_new = pd.read_csv(CG_DIR / "frozen_eval" / "switch_boundary_jump_summary.csv")
    jp_sb = pd.read_csv(SB_DIR / "frozen_eval" / "switch_boundary_jump_summary.csv")
    bi_new = pd.read_csv(CG_DIR / "frozen_eval" / "asymmetric_bias_summary.csv")
    bi_sb = pd.read_csv(SB_DIR / "frozen_eval" / "asymmetric_bias_overall_summary.csv")
    tm_cg = pd.read_csv(CG_DIR / "frozen_eval" / "timing_summary_overall_256x256.csv").set_index("method")
    tm_sb = pd.read_csv(SB_DIR / "frozen_eval" / "timing_summary_overall_256x256.csv").set_index("method")
    tm_p3b = pd.read_csv(REPO_ROOT / "results" / "timing" / "phase3b_timing_benchmark.csv").set_index("method")

    # Cross-check NLM+SwinFusion numbers match consolidated table to 1e-12
    for ds in ("ixi", "ct_mri"):
        for reg in ("overall", "clean"):
            r1 = nlm_sum[(nlm_sum.dataset == ds) & (nlm_sum.regime == reg)].iloc[0]
            r2 = tbl[
                (tbl.section == "external_comparator")
                & (tbl.dataset == ds)
                & (tbl.regime == reg)
                & (tbl.source_method_key == "NLM_SwinFusion_Med")
            ].iloc[0]
            for mk in METRICS:
                assert abs(float(r1[mk]) - float(r2[mk])) < 1e-12

    return {
        "tbl": tbl,
        "stats": stats,
        "exd_sum": exd_sum,
        "exd_tm": exd_tm,
        "rev_sum": rev_sum,
        "rev_tm": rev_tm,
        "rev_cis": rev_cis,
        "nlm_timing": nlm_timing,
        "cfg": cfg,
        "gate_src": gate_src,
        "loso": loso,
        "cal": cal,
        "dev_cand": dev_cand,
        "jp_new": jp_new,
        "jp_sb": jp_sb,
        "bi_new": bi_new,
        "bi_sb": bi_sb,
        "tm_cg": tm_cg,
        "tm_sb": tm_sb,
        "tm_p3b": tm_p3b,
    }


def build_metric_rows(df_sub: pd.DataFrame, method_specs: list[tuple[str, str]]) -> list[str]:
    """Format rows for a cohort subtable, bolding best value per metric."""
    avail = []
    for tex_label, mkey in method_specs:
        m = df_sub[df_sub.source_method_key == mkey]
        if not m.empty:
            avail.append((tex_label, mkey, m.iloc[0]))
    best = {mk: max(float(r[mk]) for _, _, r in avail) for mk in METRICS}
    lines: list[str] = []
    for tex_label, mkey, r in avail:
        cells = []
        for mk in METRICS:
            val = float(r[mk])
            s = f"{val:.4f}"
            if abs(val - best[mk]) < 1e-12:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        name_tex = f"\\textbf{{{tex_label}}}" if mkey == "A4_Soft_NewGate" else tex_label
        lines.append(f"{name_tex} & " + " & ".join(cells) + r" \\")
    return lines


def build_table1(d: dict) -> str:
    cal = d["cal"]
    cfg = d["cfg"]
    c_har = cal[(cal.domain == "harvard") & (cal.estimator == "N2") & (cal.q == 25.0)].iloc[0]
    c_bra = cal[(cal.domain == "brats") & (cal.estimator == "N2") & (cal.q == 25.0)].iloc[0]
    c_h0 = cal[(cal.domain == "harvard") & (cal.estimator == "N0")].iloc[0]
    c_b0 = cal[(cal.domain == "brats") & (cal.estimator == "N0")].iloc[0]
    rows = [
        rf"Harvard CT--MRI ($n=50$) & External CT--MRI ($n=35$) & {cfg['per_domain']['harvard']['params']['gamma']:.2f} & {cfg['per_domain']['harvard']['params']['kappa']:.1f} & {c_har['corr_vs_true_sigma']:.4f} ({c_h0['corr_vs_true_sigma']:.4f}) & {c_har['clean_p95_n']:.4f} / {c_har['sigma02_p05_n']:.4f} \\",
        rf"BraTS MRI ($n=12$) & BraTS ($n=16$), IXI ($n=35$) & {cfg['per_domain']['brats']['params']['gamma']:.2f} & {cfg['per_domain']['brats']['params']['kappa']:.1f} & {c_bra['corr_vs_true_sigma']:.4f} ({c_b0['corr_vs_true_sigma']:.4f}) & {c_bra['clean_p95_n']:.4f} / {c_bra['sigma02_p05_n']:.4f} \\",
    ]
    return "\n".join(rows)


def build_table2(d: dict) -> str:
    tbl = d["tbl"]
    rev_ov = d["rev_sum"][d["rev_sum"].regime == "overall"].copy()
    rev_ov["source_method_key"] = rev_ov["method"]
    specs = [
        ("A0 (Patel-derived)", "Patel_original"),
        ("A1 (Raw LV)", "A1_LV_Raw"),
        ("A2 (B2 noise-corr., hard)", "A2_B2_Raw"),
        ("A3 (B2 + ungated GF)", "A3_B2_GF_Ungated"),
        ("A4 (B2 + gated GF, hard)", "A4_B2_GF_Gated"),
        ("A5 (B2 + Ridge GF, hard)", "A5_B2_GF_Ridge"),
        ("A4-Hard-NewGate ($N_2{+}\\text{Hard}{+}A_4$)", "A4_Hard_NewGate"),
        ("A5-Soft (old $N_0$ gate)", "A5_Soft_oldGate"),
        ("NA-SGF (ours, $N_2{+}S_2{+}A_4$)", "A4_Soft_NewGate"),
        ("A5-Soft-NewGate (Ridge abl.)", "A5_Soft_NewGate"),
    ]
    ds_titles = [
        ("brats_confirmatory", "BraTS Disjoint Test ($n=16$)"),
        ("ixi", "IXI External MRI ($n=35$)"),
        ("ct_mri", "External Head CT--MRI ($n=35$)"),
    ]
    blocks: list[str] = []
    for ds_key, ds_lbl in ds_titles:
        sub_ab = tbl[(tbl.section == "ablation_ladder") & (tbl.regime == "overall") & (tbl.dataset == ds_key)]
        sub_rv = rev_ov[(rev_ov.dataset == ds_key) & (rev_ov.source_method_key == "A4_Hard_NewGate")]
        sub = pd.concat([sub_ab, sub_rv], ignore_index=True)
        blocks.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{ds_lbl}}}}} \\")
        blocks.append(r"\midrule")
        blocks.extend(build_metric_rows(sub, specs))
        blocks.append(r"\midrule")
    if blocks and blocks[-1] == r"\midrule":
        blocks.pop()
    return "\n".join(blocks)


def build_table3(d: dict) -> str:
    gs = d["gate_src"]
    clean_g = gs[gs.group == "clean"]
    order = [
        ("brats_confirmatory", "BraTS ($n=16$, 48)", "T1", "prev_symmetric"),
        ("brats_confirmatory", "BraTS ($n=16$, 48)", "T2", "prev_symmetric"),
        ("ixi", "IXI ($n=35$, 105)", "T1", "prev_symmetric"),
        ("ixi", "IXI ($n=35$, 105)", "T2", "prev_symmetric"),
        ("ct_mri", "CT--MRI ($n=35$, 105)", "CT", "prev_symmetric"),
        ("ct_mri", "CT--MRI ($n=35$, 105)", "MRI", "prev_symmetric"),
    ]
    lines: list[str] = []
    for ds_key, ds_lbl, src, noisy_grp in order:
        ro = clean_g[(clean_g.dataset == ds_key) & (clean_g.source == src) & (clean_g.gate == "OldGate_A4")].iloc[0]
        rn = clean_g[(clean_g.dataset == ds_key) & (clean_g.source == src) & (clean_g.gate == "NewGate_A4")].iloc[0]
        r_noisy = gs[(gs.dataset == ds_key) & (gs.source == src) & (gs.group == noisy_grp) & (gs.gate == "NewGate_A4")].iloc[0]
        lines.append(
            f"{ds_lbl} & {src} & {ro['noise_proxy']:.4f} & {100*ro['gate_exceeded']:.1f}\\% & "
            f"{rn['noise_proxy']:.4f} & {100*rn['gate_exceeded']:.1f}\\% & {100*r_noisy['gate_exceeded']:.1f}\\% \\\\"
        )
    return "\n".join(lines)


def build_table4(d: dict) -> str:
    tbl = d["tbl"]
    exd_sum = d["exd_sum"].copy()
    exd_sum["section"] = "external_comparator"
    exd_sum["method_label"] = exd_sum["display_name"]
    exd_sum["source_method_key"] = exd_sum["method_key"]
    rev_sum = d["rev_sum"].copy()
    rev_sum["source_method_key"] = rev_sum["method"]
    specs = [
        ("A0 (Patel-derived)", "Patel_original"),
        ("GFF", "GFF_original"),
        ("Gaussian 3x3 + GFF", "Gaussian_3x3_GFF"),
        ("Median 3x3 + GFF", "Median_3x3_GFF"),
        ("Wiener 5x5 + GFF", "Wiener_5x5_GFF"),
        ("Bilateral ($N_0$) + GFF", "Bilateral_GFF"),
        ("NLM ($N_0$) + GFF", "NLM_GFF"),
        ("NLM ($N_2$) + GFF (matched)", "N2_NLM_GFF"),
        ("IFCNN-MAX", "IFCNN_MAX"),
        ("CDDFuse-MIF", "CDDFuse_MIF"),
        ("EMMA", "EMMA"),
        ("SwinFusion-Med", "SwinFusion_Med"),
        ("NLM ($N_2$) + SwinFusion-Med", "NLM_SwinFusion_Med"),
        ("NA-SGF (ours, training-free)", "A4_Soft_NewGate"),
    ]
    # Combine ablation A0 row, 3 extra fast classical denoisers, and matched N2+NLM+GFF into Table 5
    blocks: list[str] = []
    for regime, reg_lbl in (("overall", "Overall Noisy Mixture"), ("clean", "Uncorrupted Clean Acquisitions")):
        for ds_key, ds_lbl in (("ixi", "IXI T1/T2 ($n=35$)"), ("ct_mri", "External CT--MRI ($n=35$)")):
            ext_sub = tbl[(tbl.section == "external_comparator") & (tbl.regime == regime) & (tbl.dataset == ds_key)]
            a0_sub = tbl[(tbl.section == "ablation_ladder") & (tbl.regime == regime) & (tbl.dataset == ds_key) & (tbl.source_method_key == "Patel_original")]
            exd_sub = exd_sum[(exd_sum.regime == regime) & (exd_sum.dataset == ds_key)]
            rev_sub = rev_sum[(rev_sum.regime == regime) & (rev_sum.dataset == ds_key) & (rev_sum.source_method_key == "N2_NLM_GFF")]
            sub = pd.concat([a0_sub, ext_sub, exd_sub, rev_sub], ignore_index=True)
            blocks.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{ds_lbl} --- {reg_lbl}}}}} \\")
            blocks.append(r"\midrule")
            blocks.extend(build_metric_rows(sub, specs))
            blocks.append(r"\midrule")
    if blocks and blocks[-1] == r"\midrule":
        blocks.pop()
    return "\n".join(blocks)


def build_table4b_stats(d: dict, regime: str) -> str:
    st = d["stats"]
    comps = ["GFF", "NLM + GFF", "SwinFusion-Med", "NLM + SwinFusion-Med", "A5 (hard)"]
    lines: list[str] = []
    for ds_key, ds_lbl in (("ixi", "IXI"), ("ct_mri", "CT--MRI")):
        for comp in comps:
            sub = st[(st.regime == regime) & (st.dataset == ds_key) & (st.comparator == comp)]
            if sub.empty:
                continue
            for mk, mlbl in (("qabf", r"$Q_{AB/F}$"), ("ssim", "SSIM"), ("ms_ssim", "MS-SSIM"), ("vif", "VIF"), ("nmi", "NMI")):
                r = sub[sub.metric == mk].iloc[0]
                ci_s = f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]"
                lines.append(
                    f"{ds_lbl} & {comp} & {mlbl} & {r['mean_diff']:+.4f} & {ci_s} & "
                    f"{fmt_w(float(r['wilcoxon_W']))} & {int(r['n_eff'])} & {float(r['cohens_dz']):+.2f} & "
                    f"{fmt_p(float(r['holm_p']))} & {r['wlt']} \\\\"
                )
        if ds_key == "ixi":
            lines.append(r"\midrule")
    return "\n".join(lines)


def build_table5(d: dict) -> str:
    rc = d["rev_cis"]
    lines: list[str] = []
    for ds_key, ds_lbl in (
        ("brats_confirmatory", "BraTS ($n=16$)"),
        ("ixi", "IXI ($n=35$)"),
        ("ct_mri", "CT--MRI ($n=35$)"),
    ):
        jh = rc[(rc.dataset == ds_key) & (rc.quantity == "boundary_jump") & (rc.method == "A5_hard")].iloc[0]
        jn = rc[(rc.dataset == ds_key) & (rc.quantity == "boundary_jump") & (rc.method == "A4_Soft_NewGate")].iloc[0]
        jd = rc[(rc.dataset == ds_key) & (rc.quantity == "paired_jump_diff_NA_minus_hard")].iloc[0]
        wh = rc[(rc.dataset == ds_key) & (rc.quantity == "asymmetric_noisy_weight") & (rc.method == "A5_hard")].iloc[0]
        wn = rc[(rc.dataset == ds_key) & (rc.quantity == "asymmetric_noisy_weight") & (rc.method == "A4_Soft_NewGate")].iloc[0]
        base_red = 100.0 * (1.0 - float(jn["base_mean"]) / float(jh["base_mean"]))
        fused_red = 100.0 * (1.0 - float(jn["fused_mean"]) / float(jh["fused_mean"]))
        lines.append(
            f"{ds_lbl} & A5 (hard) & {jh['base_mean']:.4f} [{jh['base_ci_lo']:.3f}, {jh['base_ci_hi']:.3f}] & "
            f"{jh['fused_mean']:.4f} [{jh['fused_ci_lo']:.3f}, {jh['fused_ci_hi']:.3f}] & --- & "
            f"{wh['base_mean']:.3f} [{wh['base_ci_lo']:.3f}, {wh['base_ci_hi']:.3f}] \\\\"
        )
        lines.append(
            f"{ds_lbl} & \\textbf{{NA-SGF}} & \\textbf{{{jn['base_mean']:.4f}}} [{jn['base_ci_lo']:.3f}, {jn['base_ci_hi']:.3f}] & "
            f"\\textbf{{{jn['fused_mean']:.4f}}} [{jn['fused_ci_lo']:.3f}, {jn['fused_ci_hi']:.3f}] & "
            f"$-${base_red:.1f}\\% / $-${fused_red:.1f}\\% ({fmt_p(float(jd['base_wilcoxon_p']))}) & "
            f"\\textbf{{{wn['base_mean']:.3f}}} [{wn['base_ci_lo']:.3f}, {wn['base_ci_hi']:.3f}] \\\\"
        )
    return "\n".join(lines)


def build_table6(d: dict) -> str:
    tc = d["tm_cg"]
    ts = d["tm_sb"]
    tp = d["tm_p3b"]
    et = d["exd_tm"]
    rt = d["rev_tm"]
    nt = d["nlm_timing"]
    nt_ixi = [x for x in nt["per_cohort"] if x["dataset"] == "ixi"][0]
    nt_ct = [x for x in nt["per_cohort"] if x["dataset"] == "ct_mri"][0]

    rows = [
        ("Patel-derived ($A_0$)", "CPU (1-thread)", f"{tp.loc['Patel_original','mean_ms']:.2f}", f"{tp.loc['Patel_original','median_ms']:.2f}", f"{1000.0/tp.loc['Patel_original','mean_ms']:.1f}"),
        ("A5 (hard WTA)", "CPU (1-thread)", f"{ts.loc['A5_hard','mean_ms']:.2f}", f"{ts.loc['A5_hard','median_ms']:.2f}", f"{1000.0/ts.loc['A5_hard','mean_ms']:.1f}"),
        ("A5-Soft (old gate)", "CPU (1-thread)", f"{ts.loc['A5_Soft','mean_ms']:.2f}", f"{ts.loc['A5_Soft','median_ms']:.2f}", f"{1000.0/ts.loc['A5_Soft','mean_ms']:.1f}"),
        ("A4-Hard-NewGate ($N_2$)", "CPU (1-thread)", f"{rt.loc['A4_Hard_NewGate','mean_ms']:.2f}", f"{rt.loc['A4_Hard_NewGate','median_ms']:.2f}", f"{rt.loc['A4_Hard_NewGate','fps']:.1f}"),
        ("GFF", "CPU (1-thread)", f"{tc.loc['GFF_original','mean_ms']:.2f}", f"{tc.loc['GFF_original','median_ms']:.2f}", f"{1000.0/tc.loc['GFF_original','mean_ms']:.1f}"),
        ("Gaussian 3x3 + GFF", "CPU (1-thread)", f"{et.loc['Gaussian_3x3_GFF','mean_ms']:.2f}", f"{et.loc['Gaussian_3x3_GFF','median_ms']:.2f}", f"{et.loc['Gaussian_3x3_GFF','fps']:.1f}"),
        ("Median 3x3 + GFF", "CPU (1-thread)", f"{et.loc['Median_3x3_GFF','mean_ms']:.2f}", f"{et.loc['Median_3x3_GFF','median_ms']:.2f}", f"{et.loc['Median_3x3_GFF','fps']:.1f}"),
        ("Wiener 5x5 + GFF", "CPU (1-thread)", f"{et.loc['Wiener_5x5_GFF','mean_ms']:.2f}", f"{et.loc['Wiener_5x5_GFF','median_ms']:.2f}", f"{et.loc['Wiener_5x5_GFF','fps']:.1f}"),
        ("NLM ($N_2$) + GFF", "CPU (1-thread)", f"{rt.loc['N2_NLM_GFF','mean_ms']:.2f}", f"{rt.loc['N2_NLM_GFF','median_ms']:.2f}", f"{rt.loc['N2_NLM_GFF','fps']:.1f}"),
        ("\\textbf{NA-SGF (ours)}", "CPU (1-thread)", f"\\textbf{{{tc.loc['A4_Soft_NewGate','mean_ms']:.2f}}}", f"\\textbf{{{tc.loc['A4_Soft_NewGate','median_ms']:.2f}}}", f"\\textbf{{{1000.0/tc.loc['A4_Soft_NewGate','mean_ms']:.1f}}}"),
        ("A5-Soft-NewGate (Ridge)", "CPU (1-thread)", f"{tc.loc['A5_Soft_NewGate','mean_ms']:.2f}", f"{tc.loc['A5_Soft_NewGate','median_ms']:.2f}", f"{1000.0/tc.loc['A5_Soft_NewGate','mean_ms']:.1f}"),
        ("IFCNN-MAX", "Tesla T4 CUDA", f"{tp.loc['IFCNN_MAX','mean_ms']:.2f}", f"{tp.loc['IFCNN_MAX','median_ms']:.2f}", f"{tp.loc['IFCNN_MAX','fps']:.1f}"),
        ("EMMA", "Tesla T4 CUDA", f"{tp.loc['EMMA','mean_ms']:.2f}", f"{tp.loc['EMMA','median_ms']:.2f}", f"{tp.loc['EMMA','fps']:.1f}"),
        ("CDDFuse-MIF", "Tesla T4 CUDA", f"{tp.loc['CDDFuse_MIF','mean_ms']:.2f}", f"{tp.loc['CDDFuse_MIF','median_ms']:.2f}", f"{tp.loc['CDDFuse_MIF','fps']:.1f}"),
        ("SwinFusion-Med", "Tesla T4 CUDA", f"{tp.loc['SwinFusion_Med','mean_ms']:.2f}", f"{tp.loc['SwinFusion_Med','median_ms']:.2f}", f"{tp.loc['SwinFusion_Med','fps']:.2f}"),
        ("NLM ($N_2$) + SwinFusion (IXI)", "CPU+T4 CUDA", f"{nt_ixi['combined_mean_ms']:.2f}", f"{nt_ixi['combined_median_ms']:.2f}", f"{1000.0/nt_ixi['combined_mean_ms']:.2f}"),
        ("NLM ($N_2$) + SwinFusion (CT--MRI)", "CPU+T4 CUDA", f"{nt_ct['combined_mean_ms']:.2f}", f"{nt_ct['combined_median_ms']:.2f}", f"{1000.0/nt_ct['combined_mean_ms']:.2f}"),
    ]
    out = []
    for name, dev, m, md, fps in rows:
        m_val = float(m.replace("\\textbf{", "").replace("}", ""))
        rel = f"{m_val / float(tc.loc['A4_Soft_NewGate','mean_ms']):.2f}$\\times$"
        out.append(f"{name} & {dev} & {m} & {md} & {fps} & {rel} \\\\")
    return "\n".join(out)


def build_appendix_a1(d: dict) -> str:
    cfg = d["cfg"]
    feat_names = [
        r"$n_i$", r"$n_j$", r"$c_i$", r"$c_j$", r"$d_i$", r"$d_j$",
        r"$n_i^2$", r"$n_i c_i$", r"$c_i/(n_i+10^{-3})$", r"$\ln(1+100n_i)$", r"$n_i - n_j$",
    ]
    hm = cfg["per_domain"]["harvard"]["a5_ridge_model"]
    bm = cfg["per_domain"]["brats"]["a5_ridge_model"]
    lines = []
    for k, fn in enumerate(feat_names):
        lines.append(
            f"{fn} & {hm['feature_mean'][k]:.4f} & {hm['feature_scale'][k]:.4f} & {hm['coefficients'][k]:+.4f} & "
            f"{bm['feature_mean'][k]:.4f} & {bm['feature_scale'][k]:.4f} & {bm['coefficients'][k]:+.4f} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        rf"Intercept $\theta_0$ / Dev $R^2$ & \multicolumn{{2}}{{c}}{{{hm['intercept']:.4f}}} & $R^2={hm['dev_r2']:.4f}$ & "
        rf"\multicolumn{{2}}{{c}}{{{bm['intercept']:.4f}}} & $R^2={bm['dev_r2']:.4f}$ \\"
    )
    return "\n".join(lines)


def main() -> None:
    d = load_all_verified_data()

    highlights = [
        "Training-free NA-SGF fixes noise pass-through and hard-switch jumps.",
        r"Low-gradient Immerkaer MAD cuts clean IXI T1 activation from 94.3\% to 4.8\%.",
        r"Edge-aligned soft weights cut boundary jumps by 84--88\% and boost SSIM/VIF.",
        "NA-SGF achieves top overall QAB/F across IXI (0.5205) and CT-MRI (0.5278).",
        "Single-thread NA-SGF runs in 36.4 ms CPU, 38--39x faster than NLM+SwinFusion.",
    ]
    for h in highlights:
        rendered_h = h.replace(r"\%", "%").replace("--", "-")
        assert len(rendered_h) <= 85, f"Highlight too long ({len(rendered_h)} chars): {rendered_h}"

    t1 = build_table1(d)
    t2 = build_table2(d)
    t3 = build_table3(d)
    t4 = build_table4(d)
    t4b_ov = build_table4b_stats(d, "overall")
    t4b_cl = build_table4b_stats(d, "clean")
    t5 = build_table5(d)
    t6 = build_table6(d)
    app_a1 = build_appendix_a1(d)

    # Pull dynamic text scalars directly from verified tables
    tbl = d["tbl"]
    loso = d["loso"]
    nt = d["nlm_timing"]
    nt_ixi = [x for x in nt["per_cohort"] if x["dataset"] == "ixi"][0]
    nt_ct = [x for x in nt["per_cohort"] if x["dataset"] == "ct_mri"][0]

    r_l4 = loso[loso.method == "A4_Soft_NewGate"].iloc[0]
    r_l5 = loso[loso.method == "A5_Soft_NewGate"].iloc[0]

    na_ms = float(d["tm_cg"].loc["A4_Soft_NewGate", "mean_ms"])
    sp_ixi = nt_ixi["combined_mean_ms"] / na_ms
    sp_ct = nt_ct["combined_mean_ms"] / na_ms
    n2_nlm_ixi = float(d["rev_sum"][(d["rev_sum"].regime == "overall") & (d["rev_sum"].dataset == "ixi") & (d["rev_sum"].method == "N2_NLM_GFF")]["qabf"].iloc[0])
    n2_nlm_ct = float(d["rev_sum"][(d["rev_sum"].regime == "overall") & (d["rev_sum"].dataset == "ct_mri") & (d["rev_sum"].method == "N2_NLM_GFF")]["qabf"].iloc[0])

    def val(sec, ds, reg, mkey, mk):
        sub = tbl[(tbl.section == sec) & (tbl.dataset == ds) & (tbl.regime == reg) & (tbl.source_method_key == mkey)]
        return float(sub[mk].iloc[0])

    tex = rf"""\documentclass[preprint,12pt]{{elsarticle}}

\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{multirow}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{geometry}}
\geometry{{margin=1in}}
\usepackage{{placeins}}
\usepackage[pdfencoding=auto]{{hyperref}}
\hypersetup{{colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black}}

\journal{{Biomedical Signal Processing and Control}}

\begin{{document}}

\begin{{frontmatter}}

\title{{Noise-Aware Soft Guided Fusion (NA-SGF): A Training-Free, Source-Order-Symmetric Two-Scale Framework for Multimodal Brain Image Fusion under Clean and Noisy Acquisitions}}

\author[hu]{{Mina Montaser}}
\author[hu]{{Pola Samy}}
\author[hu]{{Kerolos Samir}}
\author[hu]{{Mohammed Yasser}}
\author[hu]{{Noha Abdel Hady\corref{{cor1}}}}
\ead{{noha.magdy.0066@csai.hurghada.edu.eg}}

\cortext[cor1]{{Corresponding author.}}
\address[hu]{{Faculty of Computers and Artificial Intelligence, Hurghada University, Egypt}}

\begin{{highlights}}
\item {highlights[0]}
\item {highlights[1]}
\item {highlights[2]}
\item {highlights[3]}
\item {highlights[4]}
\end{{highlights}}

\begin{{abstract}}
Two-scale multimodal brain image fusion methods must reject acquisition corruption without degrading clean anatomical acquisitions or introducing switching artifacts across modality boundaries. Earlier hard-switching guided filtering (GF-Ridge) achieved strong edge transfer under simulated noise but suffered three structural limitations: binary base switching introduced 0.23--0.37 intensity jumps, a texture-sensitive high-pass median absolute deviation (MAD) proxy triggered on 94.3\% of unperturbed IXI T1 slices, and learned Ridge multipliers overfitted unseen 15\% Rician noise. We introduce \textbf{{Noise-Aware Soft Guided Fusion (NA-SGF)}}, a fully training-free, source-order-symmetric two-scale algorithm uniting three fixed-form mechanisms: (i) texture-resistant Immerk\ae r $3\times 3$ Laplacian MAD noise estimation restricted to the smoothest 25\% of foreground pixels ($N_2$, $\tau=0.015$), (ii) noise-corrected local-variance base scores refined via edge-aligned guided-filtered soft weights ($S_2$, $r_b=2$, $\varepsilon_b=10^{{-3}}$), and (iii) excess-noise-gated self-guided detail filtering ($A_4$). Across frozen evaluations on BraTS ($n=16$), IXI T1/T2 MRI ($n=35$), and paired head CT--MRI ($n=35$), NA-SGF lowers clean IXI T1 gate activation from 94.3\% to 4.8\% while retaining 100.0\% detection at $\ge 2\%$ noise, cuts switch-boundary intensity jumps by 84--88\%, and improves SSIM and VIF over hard switching across every cohort (Holm $p \le 6.10 \times 10^{{-4}}$). Under the full corruption mixture, NA-SGF achieves the highest clean-source edge transfer ($Q_{{AB/F}} = {val('external_comparator','ixi','overall','A4_Soft_NewGate','qabf'):.4f}$ on IXI; ${val('external_comparator','ct_mri','overall','A4_Soft_NewGate','qabf'):.4f}$ on CT--MRI), outperforming classical GFF, six single-scale and NLM ($N_0/N_2$) denoise-then-fuse controls, four pretrained neural baselines, and a strong GPU denoise-then-fuse baseline pairing our clean gate with NLM before SwinFusion-Med ($0.4882$ IXI, $35/35$ wins; $0.5041$ CT--MRI, $32/35$ wins) while running on a single CPU thread in {na_ms:.2f} ms---{sp_ct:.1f}--{sp_ixi:.1f}$\times$ faster than NLM+SwinFusion-Med on a Tesla T4 GPU.
\end{{abstract}}

\begin{{keyword}}
Multimodal medical image fusion \sep Noise-aware guided filtering \sep Soft base selection \sep Texture-resistant noise estimation \sep Brain MRI \sep Head CT--MRI
\end{{keyword}}

\end{{frontmatter}}

\section{{Introduction}}
\label{{sec:intro}}

Multimodal brain imaging combines complementary tissue contrasts from T1- and T2-weighted magnetic resonance imaging (MRI) or pairs dense osseous anatomy from computed tomography (CT) with soft-tissue detail from MRI \cite{{Ibrahim2026Survey,Han2026Review}}. Two-scale decomposition methods separate coarse base intensity from fine detail so structural gradients from both sources can be combined accurately \cite{{Li2013GFF,Patel2025SimilarityIFS}}. However, under clinical or simulated noise, high-frequency activity measures preferentially select noisy fluctuations over true anatomy, motivating source-referenced evaluation across both clean and degraded regimes \cite{{Gudbjartsson1995Rician,Xydeas2000QABF}}.

Patel et al.\ \cite{{Patel2025SimilarityIFS}} introduced an intuitionistic fuzzy similarity (IFS) base selector paired with maximum-absolute detail merging. Combining guided filtering \cite{{He2013Guided}} with closed-form Ridge regression \cite{{Hoerl1970Ridge}} in an earlier hard-switching prototype (GF-Ridge) penalized base scores by estimated noise variance and applied a self-guided filter to detail layers whose regularization multiplier $\kappa_i$ was predicted via closed-form Ridge regression. Although that hard-switching framework surpassed deep-learning baselines on clean-source edge transfer ($Q_{{AB/F}}$), systematic failure diagnostics revealed three coupled bottlenecks (the ``GF-Ridge paradox''):
\begin{{enumerate}}
    \item \textbf{{Hard-switching intensity discontinuities:}} Binary winner-take-all (WTA) base selection ($w_1 \in \{{0,1\}}$) produced 0.229--0.369 intensity discontinuities along foreground source-switch boundaries, depressing structural similarity (SSIM) and visual information fidelity (VIF) relative to smooth neural fusion networks \cite{{Ma2022SwinFusion}}.
    \item \textbf{{Texture-confounded clean gating:}} Using an all-foreground $2\times 2$ diagonal wavelet MAD proxy ($N_0$ \cite{{Donoho1994Wavelet}}) mixed flat parenchyma with dense cortical sulci, exceeding the $\tau=0.015$ threshold on 94.3\% of unperturbed IXI T1 slices and 58.1\% of unperturbed CT--MRI MRI channels, causing avoidable detail smoothing relative to guided image fusion (GFF) \cite{{Li2013GFF}}.
    \item \textbf{{Overfitting of learned detail multipliers:}} Once smooth soft base weights and a clean noise gate were in place, replacing fixed-$\kappa$ detail regularization ($A_4$) with an 11-feature Ridge regression predictor ($A_5$) yielded $+0.0056$ in-domain BraTS $Q_{{AB/F}}$ but lost $-0.0074$ $Q_{{AB/F}}$ and $-0.0102$ SSIM on IXI while suffering active-filter drop-off ($66.7\%$) under unseen 15\% Rician noise.
\end{{enumerate}}

To resolve all three issues cleanly without training on external test data, we formulate \textbf{{Noise-Aware Soft Guided Fusion (NA-SGF)}}, a training-free, strictly source-order-symmetric framework evaluated under a locked development-to-test protocol. Our contributions are:
\begin{{itemize}}
    \item \textbf{{Texture-resistant clean gate ($N_2$):}} An Immerk\ae r $3\times 3$ Laplacian MAD estimator \cite{{Immerkaer1996Noise}} evaluated exclusively over the smoothest 25\% of interior foreground pixels as ranked by base-layer gradient magnitude, cutting clean IXI T1 gate activation from 94.3\% to 4.8\% while preserving 100.0\% sensitivity at $\ge 2\%$ simulated noise and near-unit correlation ($r \ge 0.9950$) with true $\sigma$.
    \item \textbf{{Edge-aligned soft base selection ($S_2$):}} Guided refinement of binary noise-corrected winner masks using each modality's own smooth base layer ($r_b=2$, $\varepsilon_b=10^{{-3}}$) with symmetric normalization, reducing foreground switch-boundary jumps by 84--88\% and raising SSIM and VIF across all 86 test subjects while preserving asymmetric suppression of noisier inputs.
    \item \textbf{{Principled rejection of Ridge overfitting:}} Direct ablation under identical soft-base and clean-gate conditions proves that training-free fixed-$\kappa$ gating generalizes more reliably out of distribution than Ridge regression, while remaining a lightweight 36.38 ms single-thread CPU algorithm.
    \item \textbf{{Modular gating of denoise-then-fuse neural baselines:}} Evaluating our $N_2$ gate with non-local means (NLM \cite{{Buades2005NLM}}) ahead of SwinFusion-Med \cite{{Ma2022SwinFusion}} on a Tesla T4 GPU improves SwinFusion-Med's noisy-mixture SSIM and MS-SSIM without clean-slice degradation, yet NA-SGF retains superior overall $Q_{{AB/F}}$ across both IXI ($35/35$ subjects) and CT--MRI ($32/35$ subjects) at 38--39$\times$ lower latency.
\end{{itemize}}

\section{{Related Work}}
\label{{sec:related}}

Classical spatial-domain fusion decomposes source images into base and detail bands using edge-preserving filters, including guided filtering (GFF \cite{{Li2013GFF}}), multilevel guided decompositions \cite{{Moghtaderi2024Multilevel}}, and three-scale structure-similarity optimization \cite{{Zhao2024ThreeScale}}. Intuitionistic fuzzy frameworks \cite{{Atanassov1986IFS,Patel2025SimilarityIFS}} capture local intensity uncertainty via non-overlapping base similarity and detail max-selection rules. Dictionary and robust-norm designs such as truncated Huber filtering (MDHU \cite{{Jie2024Huber}}) target artifact attenuation under noise, though at substantially higher optimization cost.

Deep learning fusion architectures learn cross-modality mappings directly through convolutional fusion (IFCNN \cite{{Zhang2020IFCNN}}), unsupervised unified training (U2Fusion \cite{{Xu2022U2Fusion}}), Swin Transformer attention (SwinFusion \cite{{Ma2022SwinFusion}}), dual-branch correlation decomposition (CDDFuse \cite{{Zhao2023CDDFuse}}), equivariant self-supervision (EMMA \cite{{Zhao2024EMMA}}), dilated graph networks (CGCN-Fusion \cite{{Jin2025CGCN}}), and diffusion feedback (STFO-Diff \cite{{Cheng2026STFODiff}}). Official SHA1-verified checkpoints exist for IFCNN-MAX, SwinFusion-Med, CDDFuse-MIF, and EMMA, whereas CGCN-Fusion lacks publicly released weights and U2Fusion/STFO-Diff serve as literature context. Because neural fusion models trained on clean brain atlases degrade when exposed to clinical or simulated noise, classical pre-denoising controls using bilateral \cite{{Tomasi1998Bilateral}} or non-local means \cite{{Buades2005NLM}} filters provide essential baselines. Unlike learned models or iterative denoisers, NA-SGF embeds noise awareness directly inside closed-form linear-complexity local filters.

\section{{Methodology}}
\label{{sec:method}}

Figure~\ref{{fig:pipeline}} summarizes the complete NA-SGF inference architecture. Let $I_1, I_2 \in [0,1]^{{H \times W}}$ denote a registered 2D multimodal brain slice pair.

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\textwidth]{{figures/fig0_pipeline.pdf}}
    \caption{{End-to-end architecture of the proposed training-free NA-SGF framework ($A_4\text{{-Soft-NewGate}}$). Both modalities undergo shared two-scale Gaussian decomposition and low-gradient Immerk\ae r $3\times 3$ Laplacian MAD noise gating ($N_2$, $q=25\%$, $\tau=0.015$), feeding edge-aligned guided soft base fusion ($S_2$) and excess-noise-gated self-guided detail filtering ($A_4$). Source swapping permutes both branches symmetrically.}}
    \label{{fig:pipeline}}
\end{{figure}}

\subsection{{Two-Scale Decomposition}}
Each normalized input $I_i$ ($i \in \{{1,2\}}$) is decomposed via reflection-padded Gaussian smoothing ($\sigma = 1.0$, $5\times 5$ support):
\begin{{equation}}
B_i = G_\sigma * I_i, \qquad D_i = I_i - B_i.
\label{{eq:twoscale}}
\end{{equation}}
Coarse structure resides in base layer $B_i$, whereas high-frequency edges, sulcal contours, and sensor noise reside in $D_i$.

\subsection{{Texture-Resistant Low-Gradient Foreground Noise Estimator (\texorpdfstring{{$N_2$}}{{N2}})}}
Earlier all-foreground $2\times 2$ Haar diagonal MAD estimation ($N_0$) conflates fine anatomical texture with acquisition noise \cite{{Donoho1994Wavelet}}. To isolate homogeneous parenchyma prior to noise estimation, we first restrict attention to interior foreground pixels $\Omega_i$ whose value and four axial neighbors exceed $0.05$ on base layer $B_i$ (falling back to all interior pixels if $|\Omega_i| < 200$). We compute the base-layer Sobel gradient magnitude
\begin{{equation}}
g_i = \sqrt{{(\nabla_x B_i)^2 + (\nabla_y B_i)^2}},
\label{{eq:sobelgrad}}
\end{{equation}}
and retain only the smoothest quantile subset $\Omega_{{i,q}} = \{{x \in \Omega_i : g_i(x) \le Q_q(g_i|_{{\Omega_i}})\}}$ with $q = 25\%$ (falling back to $\Omega_i$ if $|\Omega_{{i,q}}| < 64$). We then convolve $I_i$ with the Immerk\ae r $3\times 3$ zero-mean Laplacian noise operator \cite{{Immerkaer1996Noise}}:
\begin{{equation}}
M_{{\mathrm{{Imm}}}} = \begin{{bmatrix}} 1 & -2 & 1 \\ -2 & 4 & -2 \\ 1 & -2 & 1 \end{{bmatrix}}, \qquad R_i = I_i * M_{{\mathrm{{Imm}}}}.
\label{{eq:immerkaer}}
\end{{equation}}
Because $\sum M_{{\mathrm{{Imm}}}}^2 = 36$ under i.i.d.\ Gaussian noise $\mathcal{{N}}(0,\sigma^2)$, the robust MAD estimator is scaled by $6\Phi^{{-1}}(0.75) = 6 \times 0.67448975$:
\begin{{equation}}
\hat{{\sigma}}_i = \frac{{\mathrm{{median}}\bigl(|R_i|_{{\Omega_{{i,q}}}} - \mathrm{{median}}(R_i|_{{\Omega_{{i,q}}}})|\bigr)}}{{6 \times 0.67448975}}, \qquad e_i = \max(0,\, \hat{{\sigma}}_i - \tau),
\label{{eq:n2mad}}
\end{{equation}}
with a single development-locked gate threshold $\tau = 0.015$. When $\hat{{\sigma}}_i \le \tau$ (clean acquisitions), $e_i = 0$ disables detail regularization cleanly.

\subsection{{Noise-Corrected Base Score and Guided-Filtered Soft Weights (\texorpdfstring{{$S_2$}}{{S2}})}}
Let $U_5(\cdot)$ denote a $5\times 5$ uniform mean filter with reflection padding. Local base variance $v_i = \max(0, U_5(B_i^2) - U_5(B_i)^2)$ reflects anatomical contrast but is inflated under strong corruption. Subtracting the modality-specific noise penalty yields the noise-corrected score:
\begin{{equation}}
s_i = \max(0,\, v_i - \gamma e_i^2),
\label{{eq:b2score}}
\end{{equation}}
where $\gamma > 0$ is domain-calibrated. Hard WTA switching uses $P_1 = \mathbf{{1}}[s_1 > s_2] + 0.5\mathbf{{1}}[s_1 = s_2]$ and $P_2 = 1 - P_1$, producing step jumps at transition pixels. Examining adjacent foreground pixels $\Delta B_F = B_F(x+1) - B_F(x)$ highlights the exact discontinuity mechanism:
\begin{{equation}}
\Delta B_F = \bar{{w}}_1 \Delta B_1 + (1 - \bar{{w}}_1)\Delta B_2 + \Delta w_1 (\bar{{B}}_1 - \bar{{B}}_2),
\label{{eq:jump_identity}}
\end{{equation}}
where bars denote two-pixel means. Whenever $\Delta w_1 \in \{{-1, +1\}}$ and $B_1 \ne B_2$, the final switching term injects artificial base edges. To eliminate these discontinuities while aligning transitions to true anatomical borders, we refine $P_1$ and $P_2$ using each source's own base image $B_i$ via the 2D guided filter \cite{{He2013Guided}} (window radius $r_b=2$, regularization $\varepsilon_b = 10^{{-3}}$):
\begin{{equation}}
W_i = \mathrm{{clip}}\!\left(\mathrm{{GF}}(B_i,\, P_i;\, r_b,\, \varepsilon_b),\, 0,\, 1\right), \qquad w_1 = \frac{{W_1 + 10^{{-8}}}}{{W_1 + W_2 + 2\times 10^{{-8}}}},
\label{{eq:s2weights}}
\end{{equation}}
and fuse the base layer smoothly as $B_F = w_1 B_1 + (1 - w_1) B_2$. By construction, swapping $(I_1, I_2) \leftrightarrow (I_2, I_1)$ exchanges $(W_1, W_2)$ and yields $w_1' = 1 - w_1$, guaranteeing exact source-order symmetry ($B_F(I_1, I_2) \equiv B_F(I_2, I_1)$).

\subsection{{Training-Free Gated Self-Guided Detail Filtering (\texorpdfstring{{$A_4$}}{{A4}}) and Ridge Ablation (\texorpdfstring{{$A_5$}}{{A5}})}}
For each detail band $D_i$, compute $5\times 5$ local mean $m_i = U_5(D_i)$ and local variance $v_i^d = \max(0, U_5(D_i^2) - m_i^2)$. In our training-free $A_4$ formulation, regularization strength scales quadratically with excess noise via fixed domain multiplier $\kappa_{{\mathrm{{fix}}}}$:
\begin{{equation}}
\varepsilon_i = (\kappa_{{\mathrm{{fix}}}} e_i)^2.
\label{{eq:eps_a4}}
\end{{equation}}
When $\varepsilon_i > 10^{{-12}}$, self-guided detail filtering outputs \cite{{He2013Guided}}:
\begin{{equation}}
a_i = \frac{{v_i^d}}{{v_i^d + \varepsilon_i}}, \qquad b_i = m_i(1 - a_i), \qquad \tilde{{D}}_i = U_5(a_i) D_i + U_5(b_i);
\label{{eq:gfdetail}}
\end{{equation}}
otherwise ($e_i = 0$), the uncorrupted detail passes verbatim ($\tilde{{D}}_i = D_i$). Detail bands merge via pixelwise maximum absolute amplitude: $D_F = \tilde{{D}}_1$ if $|\tilde{{D}}_1| > |\tilde{{D}}_2|$, $\tilde{{D}}_2$ if $|\tilde{{D}}_2| > |\tilde{{D}}_1|$, and $(\tilde{{D}}_1 + \tilde{{D}}_2)/2$ on ties. Final reconstruction gives $F = \mathrm{{clip}}(B_F + D_F, 0, 1)$.

For comparison, the Ridge ablation variant ($A_5\text{{-Soft-NewGate}}$) predicts $\kappa_i = \mathrm{{clip}}(\theta_0 + \theta_{{1:11}}^\top [(\phi_i - \mu)/\sigma],\, 0,\, 8)$ whenever $e_i > 0$, using closed-form $\ell_2$-regularized regression ($\lambda = 0.5$ \cite{{Hoerl1970Ridge}}) fitted on symmetric ordered 11-feature descriptors:
\begin{{equation}}
\phi_i = \Bigl[\hat{{\sigma}}_i,\, \hat{{\sigma}}_j,\, c_i,\, c_j,\, d_i,\, d_j,\, \hat{{\sigma}}_i^2,\, \hat{{\sigma}}_i c_i,\, \frac{{c_i}}{{\hat{{\sigma}}_i + 10^{{-3}}}},\, \ln(1+100\hat{{\sigma}}_i),\, \hat{{\sigma}}_i - \hat{{\sigma}}_j\Bigr]^\top,
\label{{eq:ridge_phi}}
\end{{equation}}
where $c_i = P_{{90}}(I_i) - P_{{10}}(I_i)$ and $d_i = \mathrm{{mean}}(|D_i|)$.

\section{{Experimental Setup and Frozen Protocol}}
\label{{sec:experiments}}

\subsection{{Partitions and Strict Zero-Leakage Development Protocol}}
All algorithmic decisions strictly separated development selection from frozen test evaluation:
\begin{{itemize}}
    \item \textbf{{Development cohorts (tuning only):}} 12 BraTS subjects from MSD Task01 BrainTumour ($240\times 240$, 3 axial slices/subject \cite{{Antonelli2022MSD}}) and 50 Harvard Whole Brain Atlas CT--MRI pairs ($256\times 256$ or $512\times 512$ \cite{{Johnson1999WholeBrainAtlas}}). Because the public Harvard Whole Brain Atlas slices do not carry canonical patient identifiers, Harvard development sweeps are exploratory at the slice level rather than patient-stratified. All soft-base grid candidates ($S_1$ power ratios $p \in \{{1,2\}}$ with/without $U_5$; $S_2$ guided grid $r_b \in \{{2,4,8\}}$, $\varepsilon_b \in \{{10^{{-3}}, 10^{{-2}}, 10^{{-1}}\}}$), noise estimators ($N_0$, $N_1$, $N_2$ across $q \in \{{15,25,35\}}\%$, $\tau \in \{{0.010, 0.015, 0.020, 0.025\}}$), and Ridge weights were locked strictly on these partitions before single-shot test runs.
    \item \textbf{{Independent subject-disjoint test cohorts:}} (1) Disjoint confirmatory BraTS ($n=16$ subjects, 48 slices \cite{{Antonelli2022MSD}}); (2) external IXI T1/T2 brain MRI ($n=35$ subjects, 105 slices \cite{{IXIDataset}}; 26 Guy's, 8 Hammersmith, 1 IOP); and (3) external paired head CT--MRI ($n=35$ subjects, 105 slices \cite{{Yao2025ZenodoCTMRI,Tan2026CTMRI}}; 20 cerebrovascular disease, 15 vestibular schwannoma). By construction, all three evaluation cohorts are strictly subject-disjoint from each other and from the development cohorts.
\end{{itemize}}
External MRI and CT volumes underwent canonical orientation resampling, 3D Mattes mutual-information rigid registration (32 bins, 60 iterations, multi-resolution shrink factors 4/2/1), CT windowing $[-100,300]$ HU, MRI 99.5th-percentile normalization, and central $256\times 256$ padding, passing foreground Dice thresholds of $\ge 0.75$ (IXI) and $\ge 0.70$ (CT--MRI).

\subsection{{Noise Conditions, Baselines, and Statistical Inference}}
Internal BraTS tested 6 conditions equally (clean; symmetric Rician 2\%, 5\%, 10\%; asymmetric 10\%/2\% and 2\%/10\% \cite{{Gudbjartsson1995Rician}}). External cohorts tested 12 conditions on IXI and 14 on CT--MRI, adding unseen symmetric Gaussian (4\%, 8\%), asymmetric Gaussian (10\%/2\%), unseen symmetric Rician (3\%, 7\%, 15\%), and two image-domain compound low-dose CT simulations ($\mathrm{{clip}}(\mathrm{{Poisson}}(I\cdot I_0)/I_0 + \eta, 0, 1)$ with $(I_0,\sigma_e) \in \{{(250, 0.015), (80, 0.025)\}}$ paired with 2\% Rician MRI). Random seeds were deterministic and bit-identical across all methods (\texttt{{SEED\_BASE\_INTERNAL=20261113}}, \texttt{{SEED\_BASE\_EXTERNAL=20261201}}).

We evaluated 22 total pipeline configurations spanning the internal ablation ladder ($A_0$--$A_5$, $A_4\text{{-Hard-NewGate}}$, $A_5\text{{-Soft}}$, NA-SGF, and Ridge ablation $A_5\text{{-Soft-NewGate}}$), classical GFF \cite{{Li2013GFF}}, three fast ungated classical prefilters followed by GFF (Gaussian $3\times 3$ with $\sigma=1.0$, reflection-padded Median $3\times 3$, and adaptive Wiener $5\times 5$), two legacy $N_0$-gated bilateral/NLM denoise-then-fuse controls ($r_s=2.0, \sigma_r=0.06$; NLM $5\times 5$ patch, $11\times 11$ search \cite{{Tomasi1998Bilateral,Buades2005NLM}}), a matched $N_2$-gated \textbf{{NLM ($N_2$) + GFF}} control, four SHA1-verified pretrained deep models (IFCNN-MAX \cite{{Zhang2020IFCNN}}, CDDFuse-MIF \cite{{Zhao2023CDDFuse}}, EMMA \cite{{Zhao2024EMMA}}, SwinFusion-Med \cite{{Ma2022SwinFusion}}), and a modular \textbf{{NLM ($N_2$ gated, $\tau=0.015$) + SwinFusion-Med}} baseline executed on Kaggle Tesla T4 CUDA under identical seeds. Note that $A_0$ (Patel et al.\ \cite{{Patel2025SimilarityIFS}}) is our independent equation-level re-implementation evaluated at fixed $\alpha = 0$ rather than an official author binary; accordingly, all primary performance and statistical claims are anchored strictly to GFF, NLM + GFF, SwinFusion-Med, NLM + SwinFusion-Med, and internal hard-switching GF-Ridge ($A_5$). \ref{{sec:appendix_b}} summarizes full implementation, normalization, clipping, and hardware-separation details for every comparator.

Following Xydeas--Petrovic edge transfer $Q_{{AB/F}}$ \cite{{Xydeas2000QABF}}, structural similarity SSIM \cite{{Wang2004SSIM}}, multiscale MS-SSIM \cite{{Wang2003MSSSIM}}, pixel-domain VIF \cite{{Sheikh2006VIF}}, and 64-bin symmetric NMI \cite{{Shannon1948Entropy}} against uncorrupted reference images, subject-level paired inference used two-sided Wilcoxon signed-rank tests \cite{{Wilcoxon1945SignedRank}}, 10,000-resample percentile bootstrap 95\% confidence intervals (seed 771 \cite{{Efron1979Bootstrap}}), and Holm-Bonferroni correction within each \texttt{{(regime, dataset)}} family \cite{{Holm1979Sequential}}. When one method achieves unanimous $35/35$ subject wins ($W = 0$ over $n_{{\mathrm{{eff}}}} = 35$), the exact two-sided Wilcoxon $p$-value reaches its discrete mathematical floor ($2 \times 2^{{-35}} = 5.82 \times 10^{{-11}}$ prior to Holm adjustment). We therefore report exact Wilcoxon statistics $W$, effective non-zero sample sizes $n_{{\mathrm{{eff}}}}$, paired Cohen's $d_z$, bootstrap 95\% CIs, and $W/L/T$ counts alongside Holm-adjusted $p$-values to convey effect magnitude beyond floor-saturated significance levels. All NA-SGF and comparator fusion runs satisfied automated source-order symmetry verification where symmetric by design ($\max |F(I_1,I_2) - F(I_2,I_1)| = 3.33\times 10^{{-16}} < 10^{{-6}}$ for NA-SGF).

\section{{Results}}
\label{{sec:results}}

\subsection{{Development Parameter Selection and Calibration}}
On development sweeps, soft base rule $S_2$ ($r_b=2, \varepsilon_b=10^{{-3}}$) outperformed power-ratio weighting ($S_1$) on edge transfer while cutting base switching jumps by an order of magnitude (e.g., Harvard $0.3324 \to 0.0567$; BraTS $0.2754 \to 0.0332$) at 37.1 ms CPU latency. Simultaneously, synthetic calibration on Gaussian noise ($\sigma \in \{{0, 0.02, 0.05, 0.10\}}$) confirmed near-exact unbiasedness for $N_2$ ($q=25\%$): estimated $\hat{{\sigma}} = 0.02000$, $0.04885$, and $0.10056$ on flat phantoms. As Table~\ref{{tab:dev_settings}} shows, $N_2$ achieved correlation $r \ge 0.9950$ against true $\sigma$ on real brain slices and cleanly separated clean vs.\ 2\% noise ($P_{{95}}=0.0087$ vs.\ $P_{{05}}=0.0199$ Harvard; $0.0107$ vs.\ $0.0200$ BraTS), locking shared $\tau = 0.015$. BraTS 12-fold leave-one-subject-out CV yielded $Q_{{AB/F}} = {r_l4['qabf']:.4f}$ for NA-SGF vs.\ ${r_l5['qabf']:.4f}$ for Ridge ablation (difference ${float(r_l4['qabf']) - float(r_l5['qabf']):+.4f}$ in-domain).

\begin{{table}}[t]
\centering
\caption{{Development-selected frozen parameters (shared $r_b=2, \varepsilon_b=10^{{-3}}, q=25\%, \tau=0.015$) and real-slice $N_2$ noise calibration ($r$ vs.\ $N_0$ in parentheses).}}
\label{{tab:dev_settings}}
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{llcccc}}
\toprule
Dev.\ Domain & Target Cohorts & $\gamma$ & $\kappa_{{\mathrm{{fix}}}}$ & Corr.\ $r$ ($N_0$) & Clean $P_{{95}}$ / 2\% $P_{{05}}$ \\
\midrule
{t1}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Ablation Ladder, Component Attribution, and Ridge Overfitting}}
Table~\ref{{tab:ablation}} and Figure~\ref{{fig:attribution}} report the complete ablation ladder and stage-by-stage component attribution across all three frozen test cohorts under the full noisy mixture. Stepping from $A_0$ to $A_1$ to $A_4\text{{(hard)}}$ confirms that self-guided detail filtering ($A_3 - A_2$) drives the largest edge-transfer surge, while base noise correction ($A_2$) curbs noisy-source preference. Replacing binary WTA switching with edge-aligned soft base weights ($S_2$) on the fixed-$A_4$ branch raises SSIM across every cohort ($0.2321 \to 0.2587$ BraTS; $0.2722 \to 0.2967$ IXI; $0.3445 \to 0.3872$ CT--MRI; $+0.0246$ to $+0.0427$, matching the $+0.0241$ to $+0.0453$ gain seen between $A_5\text{{(hard)}}$ and $A_5\text{{-Soft}}$), alongside substantial VIF improvements ($+0.0307$ to $+0.0347$). Updating the gate from texture-confounded $N_0$ to low-gradient $N_2$ ($q=25\%$) yields \textbf{{NA-SGF}}, recovering IXI $Q_{{AB/F}}$ ($0.5096 \to 0.5205$, $+0.0109$), SSIM ($0.2967 \to 0.2984$), and VIF ($0.2316 \to 0.2369$) while eliminating false clean-slice triggering. Adding $N_2$ alone on hard switching ($A_4\text{{-Hard-NewGate}}$) improves IXI clean-gate sensitivity but leaves SSIM depressed at $0.1837$ (BraTS), $0.2742$ (IXI), and $0.3397$ (CT--MRI); pairing $N_2$ with soft $S_2$ weights in NA-SGF lifts SSIM by $+0.0755$, $+0.0242$, and $+0.0411$ while elevating VIF by $+0.0394$, $+0.0311$, and $+0.0330$ across the three cohorts. Crucially, as isolated in Figure~\ref{{fig:attribution}}(b), appending learned Ridge multipliers ($A_5\text{{-Soft-NewGate}}$) gains $+0.0056$ $Q_{{AB/F}}$ on in-domain BraTS but degrades every metric on external IXI ($-0.0074$ $Q_{{AB/F}}$, $-0.0102$ SSIM, $-0.0152$ MS-SSIM, $-0.0078$ VIF, and $-0.0197$ NMI) because extrapolated linear weights collapse detail-filter activation to $66.7\%$ under unseen $15\%$ Rician noise (vs.\ $100.0\%$ for training-free NA-SGF).

\begin{{table}}[t]
\centering
\caption{{Sequential ablation ladder (overall noisy-mixture scores, all 5 metrics) across BraTS disjoint test ($n=16$), IXI ($n=35$), and external CT--MRI ($n=35$). Bold denotes best per cohort and metric.}}
\label{{tab:ablation}}
\footnotesize
\setlength{{\tabcolsep}}{{5.5pt}}
\begin{{tabular}}{{lccccc}}
\toprule
Variant & $Q_{{AB/F}}$ & SSIM & MS-SSIM & VIF & NMI \\
\midrule
{t2}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\textwidth]{{figures/fig5_component_attribution.pdf}}
    \caption{{Updated component attribution on the finalized pipeline across BraTS Test ($n=16$), IXI ($n=35$), and CT--MRI ($n=35$). (a)~Stage-by-stage overall $\Delta Q_{{AB/F}}$ and $\Delta\text{{SSIM}}$ increments along the training-free chain ($A_0 \to A_1 \to A_2 \to A_4 \to S_2 \to N_2$), ending with the Ridge ablation step ($A_4 \to A_5$). (b)~External generalization delta ($A_5\text{{-Soft-NewGate}}$ minus training-free NA-SGF) across all five metrics, illustrating Ridge's multi-metric OOD degradation on IXI under unseen $15\%$ Rician corruption.}}
    \label{{fig:attribution}}
\end{{figure}}

\subsection{{Switch-Boundary Discontinuity Suppression and Asymmetric Weighting}}
Table~\ref{{tab:jumps}} and Figure~\ref{{fig:jumps}} quantify hard-switching mitigation across all three test cohorts. Soft edge-aligned base weighting cuts foreground switch-boundary base jumps from $0.3499 \to 0.0407$ on BraTS ($-88.4\%$), $0.2294 \to 0.0357$ on IXI ($-84.4\%$), and $0.3695 \to 0.0544$ on CT--MRI ($-85.3\%$), with corresponding fused-image jump reductions of $-83.8\%$, $-71.4\%$, and $-80.1\%$. Under asymmetric noise, NA-SGF retains or strengthens noisy-source down-weighting ($0.401$, $0.369$, and $0.278$ mean foreground weight vs.\ $0.409$, $0.386$, and $0.325$ for $A_5\text{{(hard)}}$), in contrast to raw local variance $A_1$ which over-weighted corrupted sources ($>0.52$).

\begin{{table}}[t]
\centering
\caption{{Switch-boundary intensity jumps (clean slices, with subject-level 95\% bootstrap CIs and paired Wilcoxon $p$) and foreground weight [95\% CI] assigned to the noisier modality under asymmetric corruption ($A_5$ hard vs.\ NA-SGF).}}
\label{{tab:jumps}}
\tiny
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{llcccc}}
\toprule
Cohort & Method & Base Jump [95\% CI] & Fused Jump [95\% CI] & Red.\ (Base / Fused, $p$) & Noisy Wt [95\% CI] \\
\midrule
{t5}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\textwidth]{{figures/fig2_weight_maps_and_jumps.pdf}}
    \caption{{Base source-weight maps and 1D switch-boundary intensity profiles on \texttt{{IXI002}} (top) and \texttt{{CT-MRI sub-01}} (bottom). $A_1$ (raw LV) over-weights noise in background and parenchyma; $A_5$ (hard WTA) suppresses noise but induces sharp binary seams producing peak 1D boundary jumps of $0.863$ and $0.831$; NA-SGF produces smooth edge-aligned weights cutting peak 1D jumps by $92\%$ ($0.072$) and $86\%$ ($0.115$).}}
    \label{{fig:jumps}}
\end{{figure}}

\subsection{{Clean-Slice Gate Separation}}
Table~\ref{{tab:clean_gate}} and Figure~\ref{{fig:clean_gate}} demonstrate the resolution of false clean-slice triggering. Legacy $N_0$ activated on 94.3\% of unperturbed IXI T1 slices (mean $\hat{{\sigma}}=0.0218 > 0.015$), 58.1\% of clean CT--MRI MRI slices, and 45.8\% of clean BraTS T1 slices. Restricting Immerk\ae r Laplacian MAD to the smoothest 25\% of foreground pixels drops unperturbed triggering to 4.8\% (IXI T1), 2.9\% (CT--MRI MRI), 0.0\% (BraTS T1), and 0.0\% (IXI T2, CT--MRI CT), while maintaining 100.0\% activation across every noisy condition ($\ge 2\%$).

\begin{{table}}[t]
\centering
\caption{{Gate activation rates at $\tau=0.015$ across unperturbed clean slices and noisy external conditions ($\ge 2\%$ noise).}}
\label{{tab:clean_gate}}
\scriptsize
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{llccccc}}
\toprule
Cohort (Slices) & Ch. & Mean $N_0$ $\hat{{\sigma}}$ & $N_0$ Clean \% & Mean $N_2$ $\hat{{\sigma}}$ & $N_2$ Clean \% & $N_2$ Noisy \% \\
\midrule
{t3}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\textwidth]{{figures/fig3_clean_gate_separation.pdf}}
    \caption{{Distribution of noise proxy estimates $\hat{{\sigma}}$ on unperturbed clean vs.\ 2\% Rician test slices ($n=105$ slices each) for IXI T1 MRI (left) and external CT--MRI MRI channel (right) at $\tau=0.015$. $N_2$ ($q=25\%$) eliminates cortical texture inflation and cleanly separates clean anatomy from low-level noise.}}
    \label{{fig:clean_gate}}
\end{{figure}}

\subsection{{External Benchmark Comparison, Modular Gating, and Qualitative Inspection}}
Table~\ref{{tab:external_all}} benchmarks NA-SGF against classical GFF, six classical denoise-then-fuse controls (including matched-gate \textbf{{NLM ($N_2$) + GFF}}), and five neural fusion baselines (including modular NLM + SwinFusion-Med) on both overall mixtures and uncorrupted acquisitions; Table~\ref{{tab:paired_stats_overall}} (overall) and Appendix Table~\ref{{tab:paired_stats_clean}} (clean) list exact subject-level paired statistics including Wilcoxon $W$, $n_{{\mathrm{{eff}}}}$, Cohen's $d_z$, bootstrap 95\% CIs, Holm-adjusted $p$-values, and $W/L/T$ counts.

Under overall noisy mixtures, NA-SGF leads all comparators on edge transfer: $Q_{{AB/F}} = {val('external_comparator','ixi','overall','A4_Soft_NewGate','qabf'):.4f}$ on IXI and ${val('external_comparator','ct_mri','overall','A4_Soft_NewGate','qabf'):.4f}$ on CT--MRI, beating GFF ($+0.0609$ IXI, $+0.1093$ CT--MRI; 35/0/0 wins, $W=0$, Holm $p = 1.46\times 10^{{-9}}$), NLM ($N_0$) + GFF ($+0.0456$ IXI, $+0.0986$ CT--MRI; 35/0/0 wins, $W=0$, Holm $p = 1.46\times 10^{{-9}}$), matched-gate NLM ($N_2$) + GFF (${n2_nlm_ixi:.4f}$ IXI, $+0.0448$; ${n2_nlm_ct:.4f}$ CT--MRI, $+0.0881$), fast ungated classical controls (Gaussian $3\times 3$, Median $3\times 3$, and Wiener $5\times 5$ + GFF, spanning $Q_{{AB/F}} = 0.4530$--$0.4715$ on IXI and $0.3985$--$0.4231$ on CT--MRI), and SwinFusion-Med ($+0.0460$ IXI, $+0.0416$ CT--MRI; 35/0/0 wins, $W=0$, Holm $p = 1.46\times 10^{{-9}}$). Notably, although ungated Wiener $5\times 5$ + GFF achieves strong noisy-mixture IXI VIF ($0.2417$ vs.\ $0.2369$) and MS-SSIM ($0.7533$ vs.\ $0.7365$), all three ungated single-scale denoisers substantially blur uncorrupted acquisitions, dropping clean IXI $Q_{{AB/F}}$ from $0.6653$ down to $0.5397$--$0.5605$ and clean CT--MRI $Q_{{AB/F}}$ from $0.5974$ down to $0.4648$--$0.5044$. By contrast, pairing our $N_2$ clean gate and NLM ahead of SwinFusion-Med (\textbf{{NLM + SwinFusion-Med}}) substantially lifts SwinFusion-Med's overall performance (IXI SSIM $0.3736 \to 0.4541$, MS-SSIM $0.7054 \to 0.7660$, NMI $0.3183 \to 0.3737$; CT--MRI SSIM $0.4058 \to 0.4779$, VIF $0.2019 \to 0.2209$, NMI $0.3415 \to 0.3864$) with zero degradation on uncorrupted slices. Nevertheless, NA-SGF still surpasses NLM + SwinFusion-Med in $Q_{{AB/F}}$ on both IXI ($0.5205$ vs.\ $0.4882$, $W=0$, $d_z=+3.13$, 35/0/0 wins, Holm $p = 1.46\times 10^{{-9}}$) and CT--MRI ($0.5278$ vs.\ $0.5041$, $W=12$, $d_z=+1.36$, 32/3/0 wins, Holm $p = 3.26\times 10^{{-8}}$), as well as IXI VIF ($0.2369$ vs.\ $0.2256$, $W=4$, $d_z=+1.48$, 33/2/0 wins, Holm $p = 2.44\times 10^{{-9}}$). On clean CT--MRI, NA-SGF achieves the highest $Q_{{AB/F}}$ ($0.6315$ vs.\ $0.6154$ SwinFusion-Med and $0.5974$ GFF, Holm $p \le 6.41\times 10^{{-4}}$); on clean IXI, GFF remains superior in $Q_{{AB/F}}$ and VIF due to differences in base-layer scale selection rather than false noise gating. Figure~\ref{{fig:qualitative}} visualizes ROI detail preservation and artifact rejection on representative asymmetric cases.

\begin{{table}}[t]
\centering
\caption{{Expanded external comparison on IXI ($n=35$) and paired CT--MRI ($n=35$) for both overall noisy mixtures and uncorrupted clean slices across all 5 metrics. Bold indicates top score per sub-block.}}
\label{{tab:external_all}}
\scriptsize
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{lccccc}}
\toprule
Method & $Q_{{AB/F}}$ & SSIM & MS-SSIM & VIF & NMI \\
\midrule
{t4}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Subject-level paired statistical inference under the \textbf{{overall noisy mixture}} (\textbf{{NA-SGF minus Comparator}}) on IXI ($n=35$) and CT--MRI ($n=35$), reporting Mean $\Delta$, 10,000-resample bootstrap 95\% CI (seed 771), exact Wilcoxon statistic $W$, effective non-zero $n_{{\mathrm{{eff}}}}$, Cohen's $d_z$, Holm-adjusted $p$-value, and Win/Loss/Tie counts. Clean-regime statistics appear in Table~\ref{{tab:paired_stats_clean}}.}}
\label{{tab:paired_stats_overall}}
\tiny
\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{tabular}}{{lllcrrcrrl}}
\toprule
Cohort & Comparator & Metric & Mean $\Delta$ & 95\% CI & $W$ & $n_{{\mathrm{{eff}}}}$ & $d_z$ & Holm $p$ & W/L/T \\
\midrule
{t4b_ov}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\textwidth]{{figures/fig1_qualitative_comparison.pdf}}
    \caption{{Qualitative comparison with $64\times 64$ zoomed ROI insets (red boxes) on two representative external asymmetric test pairs: Top (\texttt{{IXI002}}, T1 10\% / T2 2\% Rician); Bottom (\texttt{{CT-MRI sub-01}}, CT 10\% / MRI 2\% Rician). GFF and SwinFusion-Med transmit heavy source grain into fused tissue, and $A_5\text{{(hard)}}$ produces hard-switching block/ring artifacts inside the ROI, whereas NA-SGF preserves sharp boundaries smoothly and suppresses corruption.}}
    \label{{fig:qualitative}}
\end{{figure}}

\subsection{{Computational Efficiency}}
Table~\ref{{tab:runtime}} contrasts runtime across CPU and GPU implementations. On a single CPU thread ($256\times 256$), NA-SGF executes in ${na_ms:.2f}$ ms (${1000.0/na_ms:.1f}$ fps; 36.50 ms on cross-check alongside 38.53 ms for GFF), running faster than even single-scale classical denoise-then-fuse controls (Gaussian $3\times 3$ + GFF 41.01 ms, Median $3\times 3$ + GFF 54.67 ms, Wiener $5\times 5$ + GFF 56.28 ms, matched-gate NLM ($N_2$) + GFF {d['rev_tm'].loc['N2_NLM_GFF','mean_ms']:.2f} ms), without requiring GPU hardware, and achieving a \textbf{{{sp_ixi:.1f}$\times$ speedup}} over NLM + SwinFusion-Med on IXI ({nt_ixi['combined_mean_ms']:,.2f} ms total: 305.18 ms NLM + gate and 1,123.69 ms T4 CUDA) and a \textbf{{{sp_ct:.1f}$\times$ speedup}} on CT--MRI ({nt_ct['combined_mean_ms']:,.2f} ms total: 307.65 ms and 1,083.92 ms).

\begin{{table}}[t]
\centering
\caption{{Inference latency per $256\times 256$ pair comparing single-thread CPU execution and NVIDIA Tesla T4 CUDA neural execution.}}
\label{{tab:runtime}}
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{llcccc}}
\toprule
Method & Hardware & Mean (ms) & Median (ms) & FPS & vs.\ NA-SGF \\
\midrule
{t6}
\bottomrule
\end{{tabular}}
\end{{table}}

\FloatBarrier
\section{{Discussion}}
\label{{sec:discussion}}

Resolving the GF-Ridge paradox reveals three actionable insights for robust medical image fusion. First, replacing binary base switching with edge-aligned guided soft weights ($S_2$) addresses the physical root of SSIM/VIF loss---artificial edges injected by $\Delta w_1 (\bar{{B}}_1 - \bar{{B}}_2)$---without sacrificing clean-source edge fidelity or asymmetric noise suppression. Second, spatial decoupling of noise estimation via low-gradient Immerk\ae r MAD ($N_2$) prevents cortical sulci in high-resolution unperturbed T1/MRI slices from falsely triggering detail smoothing. Third, once soft base weights and a clean gate are paired, closed-form learned Ridge regression adds negligible domain-specific benefit ($+0.0056$ $Q_{{AB/F}}$ on BraTS) while degrading out-of-distribution robustness under extreme unseen 15\% Rician noise on IXI, underscoring the value of parsimonious training-free regularization ($A_4$).

Furthermore, our modular $N_2$ gate transfers cleanly beyond our solver: pre-gating NLM ahead of SwinFusion-Med bridges much of SwinFusion-Med's noisy degradation in SSIM, MS-SSIM, and NMI without touching clean slices, establishing a clear accuracy--efficiency Pareto frontier. Applications requiring maximum global contrast/SSIM on GPU servers may opt for NLM + SwinFusion-Med ($1.39$--$1.43\text{{ s}}$/slice), whereas CPU-deployed, real-time, or edge-critical clinical workflows benefit from NA-SGF's leading $Q_{{AB/F}}$ and $38$--$39\times$ speed advantage.

Several limitations bound interpretation. First, noise corruptions (including Poisson-Gaussian CT noise) are simulated in normalized image space rather than projection-domain sinograms or real unperturbed clinical scanner acquisitions. Second, historical Bilateral + GFF and NLM + GFF controls used the earlier $N_0$ gate whereas NLM + SwinFusion-Med used $N_2$, and NA-SGF's architectural refinements ($S_2, N_2$) were designed after diagnosing the earlier GF-Ridge prototype on these same external cohorts (though all parameter tuning remained strictly restricted to development cohorts); therefore, adding the matched-gate NLM ($N_2$) + GFF control addresses gating asymmetry here while truly independent prospective clinical validation on untouched multi-center patients remains future work. Third, Harvard Whole Brain Atlas CT--MRI pairs lack canonical patient identifiers (making Harvard development sweeps exploratory at the slice level, even though confirmatory BraTS, IXI, and external CT--MRI test cohorts are strictly subject-disjoint by construction), only three axial slices per test subject were evaluated, and no radiologist reader study or downstream lesion segmentation benchmark was conducted. Fourth, the Patel et al.\ comparator ($A_0$) is our independent equation-level re-implementation at $\alpha=0$, so primary performance claims are anchored strictly to GFF, NLM + GFF ($N_0/N_2$), SwinFusion-Med, NLM + SwinFusion-Med, and internal hard-switching controls. Fifth, NA-SGF trades lower overall SSIM than GPU NLM + SwinFusion-Med for superior edge preservation and sub-40 ms CPU throughput, while GFF retains higher $Q_{{AB/F}}$ on unperturbed IXI pairs. Future work will explore clinical low-dose raw projections, prospective multi-site cohorts, and task-based diagnostic reader evaluations.

\section{{Conclusion}}
\label{{sec:conclusion}}

We presented Noise-Aware Soft Guided Fusion (NA-SGF), a fully training-free, source-order-symmetric framework integrating low-gradient Immerk\ae r Laplacian MAD noise gating ($N_2$), edge-aligned guided soft base weighting ($S_2$), and excess-noise-gated self-guided detail filtering ($A_4$). Evaluated across BraTS ($n=16$), IXI ($n=35$), and paired head CT--MRI ($n=35$), NA-SGF reduces false clean-slice gate activation on IXI T1 from 94.3\% to 4.8\%, eliminates 84--88\% of switch-boundary base jumps, and achieves the highest noisy-mixture $Q_{{AB/F}}$ among 12 classical and deep comparators---including fast single-scale denoisers and GPU NLM + SwinFusion-Med---at 36.38 ms on a single CPU thread.

\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Mina Montaser:}} Conceptualization, Methodology, Software, Validation, Formal analysis, Writing -- original draft, Writing -- review \& editing. \textbf{{Pola Samy:}} Software, Data curation, Investigation, Validation, Visualization. \textbf{{Kerolos Samir:}} Software, Formal analysis, Investigation, Resources, Writing -- review \& editing. \textbf{{Mohammed Yasser:}} Methodology, Validation, Visualization, Data curation, Writing -- review \& editing. \textbf{{Noha Abdel Hady:}} Supervision, Project administration, Conceptualization, Methodology, Writing -- review \& editing.

\section*{{Declaration of Competing Interest}}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{{Funding}}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\section*{{Ethics Statement}}
This study relies exclusively on publicly available, anonymized retrospective human neuroimaging datasets (MSD Task01 BrainTumour, Harvard Whole Brain Atlas, IXI, and Paired Head CT--MRI Zenodo v1); no new human participants or animal experiments were involved.

\section*{{Declaration of Generative AI and AI-Assisted Technologies in the Writing Process}}
During the preparation of this manuscript, AI assistance was used for manuscript drafting, structural editing, and language refinement. After using this tool, all authors reviewed, verified all experimental code, numerical outputs, and citations, and take full responsibility for the content of the publication.

\section*{{Data and Code Availability}}
All datasets are publicly accessible through their respective repositories \cite{{Antonelli2022MSD,Johnson1999WholeBrainAtlas,IXIDataset,Yao2025ZenodoCTMRI,Tan2026CTMRI}}. Frozen parameters, deterministic seed manifests, Kaggle reproduction notebooks, and per-subject score archives are organized for public release (repository/Zenodo DOI link to be inserted upon final acceptance).

\FloatBarrier
\appendix
\setcounter{{table}}{{0}}
\renewcommand{{\theHtable}}{{A.\arabic{{table}}}}
\section{{Frozen NA-SGF Configuration, Seeds, and Ridge Ablation Parameters}}
\label{{sec:appendix}}

All frozen hyperparameters for NA-SGF are domain-shared for soft base ($r_b=2$, $\varepsilon_b=10^{{-3}}$), low-gradient Immerk\ae r noise gate ($q=25.0\%$, $\tau=0.015$), two-scale Gaussian kernel ($\sigma=1.0$, $5\times 5$), and detail filter window ($5\times 5$), with domain-specific $\gamma=0.25, \kappa_{{\mathrm{{fix}}}}=3.0$ (Harvard $\to$ CT--MRI) and $\gamma=0.75, \kappa_{{\mathrm{{fix}}}}=5.0$ (BraTS $\to$ IXI). Deterministic seeds follow:
\begin{{align*}}
\text{{Internal BraTS seed}} &= 20261113 + 10000\cdot\mathrm{{UID}} + 100\cdot\mathrm{{slice}} + 10\cdot\mathrm{{cond}} + \mathrm{{rep}}, \\
\text{{External seed}} &= 20261201 + \Delta_{{\mathrm{{ds}}}} + 1000\cdot\mathrm{{UID}} + 50\cdot\mathrm{{slice}} + \mathrm{{cond}},
\end{{align*}}
where $\Delta_{{\mathrm{{ds}}}} = 0$ (IXI) and $1{{,}}000{{,}}000$ (CT--MRI). For completeness and reproducibility of the Ridge ablation comparator ($A_5\text{{-Soft-NewGate}}$), Table~\ref{{tab:app_ridge}} provides the fitted standardization statistics and closed-form Ridge weights ($\lambda=0.5$, $\kappa_i \in [0,8]$) fitted on $N_2$-gated development pairs.

\begin{{table}}[h]
\centering
\caption{{Standardization means ($\mu$), scales ($\sigma$), and Ridge coefficients ($\theta$) for the $A_5\text{{-Soft-NewGate}}$ ablation comparator (rounded to 4 decimals; full precision archived in JSON).}}
\label{{tab:app_ridge}}
\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
& \multicolumn{{3}}{{c}}{{Harvard $\to$ CT--MRI}} & \multicolumn{{3}}{{c}}{{BraTS $\to$ IXI}} \\
\cmidrule(lr){{2-4}} \cmidrule(lr){{5-7}}
Feature & Mean $\mu$ & Scale $\sigma$ & Weight $\theta$ & Mean $\mu$ & Scale $\sigma$ & Weight $\theta$ \\
\midrule
{app_a1}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Subject-level paired statistical inference under \textbf{{uncorrupted clean acquisitions}} (\textbf{{NA-SGF minus Comparator}}) on IXI ($n=35$) and CT--MRI ($n=35$), reporting Mean $\Delta$, 10,000-resample bootstrap 95\% CI (seed 771), exact Wilcoxon statistic $W$, effective non-zero $n_{{\mathrm{{eff}}}}$, Cohen's $d_z$, Holm-adjusted $p$-value, and Win/Loss/Tie counts.}}
\label{{tab:paired_stats_clean}}
\tiny
\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{tabular}}{{lllcrrcrrl}}
\toprule
Cohort & Comparator & Metric & Mean $\Delta$ & 95\% CI & $W$ & $n_{{\mathrm{{eff}}}}$ & $d_z$ & Holm $p$ & W/L/T \\
\midrule
{t4b_cl}
\bottomrule
\end{{tabular}}
\end{{table}}

\FloatBarrier
\setcounter{{table}}{{0}}
\renewcommand{{\theHtable}}{{B.\arabic{{table}}}}
\section{{Comparator Implementation and Reporting Checklist}}
\label{{sec:appendix_b}}

Table~\ref{{tab:app_checklist}} documents the implementation provenance, input normalization and channel handling, output clipping/quantization, and hardware execution regime for all evaluated comparators. Single-thread CPU comparators enforced \texttt{{OMP=OPENBLAS=MKL=NUMEXPR=1}} and used the reflection-padded \texttt{{float64}} $[0,1]$ pipeline; official neural comparators ran on NVIDIA Tesla T4 CUDA with \texttt{{torch.cuda.synchronize()}} guards, Git blob SHA1 checkpoint verification, and uint8 rounding matching each repository's published evaluation script. Notice that \texttt{{CGCN-Fusion}} \cite{{Jin2025CGCN}} lacks public code or pretrained weights and was logged as unavailable rather than re-implemented from unverified architecture assumptions.

\begin{{table}}[t]
\centering
\caption{{Comparator implementation provenance, input/channel handling, output clipping/quantization, and hardware execution checklist.}}
\label{{tab:app_checklist}}
\tiny
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{2.4cm}} >{{\raggedright\arraybackslash}}p{{3.5cm}} >{{\raggedright\arraybackslash}}p{{4.0cm}} >{{\raggedright\arraybackslash}}p{{2.5cm}} >{{\raggedright\arraybackslash}}p{{2.1cm}}}}
\toprule
Comparator & Implementation / Checkpoint Source & Input Norm.\ \& Channel / Padding & Output Clip \& Quantization & Hardware / Timing \\
\midrule
Patel ($A_0$) & Independent eq.-level re-impl.\ ($\alpha=0$ \cite{{Patel2025SimilarityIFS}}); primary claims anchored elsewhere & Single-ch.\ \texttt{{float64}} $[0,1]$, even dims & \texttt{{clip(B+D, 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
$A_1$--$A_5$, $A_4\text{{-Hard-NewGate}}$, \textbf{{NA-SGF}} & Proposed internal pipeline ($N_0/N_2$, Hard/$S_2$, $A_4/A_5$) & Single-ch.\ \texttt{{float64}} $[0,1]$, reflect $5\times 5$ & \texttt{{clip(B+D, 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
GFF \cite{{Li2013GFF}} & Exact two-scale GFF ($r_1=45, \varepsilon_1=0.3$; $r_2=7, \varepsilon_2=10^{{-6}}$) & Single-ch.\ \texttt{{float64}} $[0,1]$, reflect pad & \texttt{{clip(..., 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
Gaussian $3\times 3$ + GFF & \texttt{{scipy.ndimage.gaussian\_filter}} ($\sigma=1$, truncate $1$) + GFF & Ungated single-ch.\ $[0,1]$, reflect & \texttt{{clip(..., 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
Median $3\times 3$ + GFF & \texttt{{scipy.ndimage.median\_filter}} ($3\times 3$, reflect) + GFF & Ungated single-ch.\ $[0,1]$, reflect & \texttt{{clip(..., 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
Wiener $5\times 5$ + GFF & \texttt{{scipy.signal.wiener}} ($5\times 5$) + flat-patch zero-var fallback + GFF & Ungated single-ch.\ $[0,1]$, nan$\to x$ & \texttt{{clip(..., 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
Bilateral + GFF & Exact joint bilateral ($r=4, \sigma_s=2, \sigma_r=0.06$, $N_0$-gated) + GFF & $N_0$-gated ($\tau=0.015$) single-ch.\ $[0,1]$ & \texttt{{clip(..., 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
NLM ($N_0/N_2$) + GFF & NLM ($5\times 5$ patch, $11\times 11$ search, $h=\max(\hat{{\sigma}}-\tau,10^{{-3}})$) + GFF & $N_0$- or $N_2$-gated ($\tau=0.015$) single-ch.\ $[0,1]$ & \texttt{{clip(..., 0, 1)}} \texttt{{float64}} & CPU (1-thread) \\
IFCNN-MAX \cite{{Zhang2020IFCNN}} & Official \texttt{{IFCNN-MAX.pth}} (SHA1 \texttt{{93c6324b}}) & 3-ch RGB-replicated \texttt{{float32}} $[0,1]$, rep.\ pad & Clamp $[0,1]$, RGB2GRAY, uint8 & Tesla T4 CUDA \\
CDDFuse-MIF \cite{{Zhao2023CDDFuse}} & Official \texttt{{CDDFuse\_MIF.pth}} (SHA1 \texttt{{072e39ab}}) & Single-ch.\ \texttt{{float32}} $[0,1]$, reflect mult.\ 8 & Per-img min-max, clamp, uint8 & Tesla T4 CUDA \\
EMMA \cite{{Zhao2024EMMA}} & Official \texttt{{EMMA.pth}} (SHA1 \texttt{{46f38247}}) & Single-ch.\ \texttt{{float32}}, $(i,v)$ map, mult.\ 32 & Per-img min-max, clamp, uint8 & Tesla T4 CUDA \\
SwinFusion-Med \cite{{Ma2022SwinFusion}} & Official \texttt{{10000\_E.pth}} (SHA1 \texttt{{aebccd35}}) & Single-ch.\ \texttt{{float32}}, $(\text{{MRI}},\text{{CT}})$ map, flip $8$ & Clamp $[0,1]$, \texttt{{tensor2uint}} & Tesla T4 CUDA \\
NLM ($N_2$) + SwinFusion & $N_2$-gated ($q=25\%, \tau=0.015$) NLM + SwinFusion \texttt{{10000\_E.pth}} & Gated CPU NLM $\to$ \texttt{{clip}}$[0,1]\to$ SwinFusion & Clamp $[0,1]$, \texttt{{tensor2uint}} & CPU + T4 CUDA \\
\bottomrule
\end{{tabular}}
\end{{table}}

\FloatBarrier
\bibliographystyle{{elsarticle-num}}
\bibliography{{references}}

\end{{document}}
"""
    (MAN_DIR / "main.tex").write_text(tex, encoding="utf-8")
    print(f"Successfully generated {MAN_DIR / 'main.tex'} ({len(tex.splitlines())} lines)")


if __name__ == "__main__":
    main()
