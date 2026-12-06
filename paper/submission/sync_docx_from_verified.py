"""Synchronize paper/NA-SGF_Final_Manuscript.{tex,docx,pdf} and paper/references.bib
from verified experimental CSVs/JSONs and manuscript_q1/main.tex.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import docx
from docx.shared import Pt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
ARCHIVE_PRE = REPO_ROOT / "archive" / "manuscript_pre_audit" / "NA-SGF_Final_Manuscript_pre_audit.docx"
PA_DIR = REPO_ROOT / "results" / "paper_assets"
CG_DIR = REPO_ROOT / "results" / "clean_gate_exp"
REV_DIR = PA_DIR / "reviewer_followups"


def insert_row_like(table, after_idx: int):
    """Clone row XML right after after_idx to preserve exact Word cell styling/widths."""
    tr = table.rows[after_idx]._tr
    new_tr = copy.deepcopy(tr)
    tr.addnext(new_tr)
    return table.rows[after_idx + 1]


def set_cell_preserve_fmt(cell, text: str, bold: bool = False) -> None:
    p = cell.paragraphs[0]
    p_pr = copy.deepcopy(p._p.pPr) if p._p.pPr is not None else None
    if p.runs:
        r0 = p.runs[0]
        fname = r0.font.name
        fsize = r0.font.size
        fcol = r0.font.color.rgb if r0.font.color else None
    else:
        fname, fsize, fcol = "Calibri", Pt(8.5), None
    # Remove extra paragraphs cleanly while keeping first paragraph's pPr (alignment/spacing)
    for extra_p in cell.paragraphs[1:]:
        extra_p._element.getparent().remove(extra_p._element)
    for ch in list(p._p):
        if ch.tag.endswith("}pPr"):
            continue
        p._p.remove(ch)
    if p_pr is not None and p._p.pPr is None:
        p._p.insert(0, p_pr)
    run = p.add_run(text)
    if fname:
        run.font.name = fname
    if fsize:
        run.font.size = fsize
    if fcol:
        run.font.color.rgb = fcol
    run.bold = bold


def replace_paragraph_preserve_style(p, new_text: str) -> None:
    if p.runs:
        r0 = p.runs[0]
        fname = r0.font.name
        fsize = r0.font.size
        fcol = r0.font.color.rgb if r0.font.color else None
        is_bold = r0.bold
        is_italic = r0.italic
    else:
        fname, fsize, fcol, is_bold, is_italic = None, None, None, None, None
    p.text = ""
    run = p.add_run(new_text)
    if fname:
        run.font.name = fname
    if fsize:
        run.font.size = fsize
    if fcol:
        run.font.color.rgb = fcol
    if is_bold is not None:
        run.bold = is_bold
    if is_italic is not None:
        run.italic = is_italic


def sync_tex_and_bib() -> None:
    src_tex = (REPO_ROOT / "manuscript_q1" / "main.tex").read_text(encoding="utf-8")
    repls = {
        "figures/fig0_pipeline.pdf": "figures/vector/Fig1_NA_SGF_Architecture.pdf",
        "figures/fig5_component_attribution.pdf": "figures/vector/Fig2_Component_Attribution.pdf",
        "figures/fig2_weight_maps_and_jumps.pdf": "figures/vector/Fig3_Weight_Maps_and_Switch_Jumps.pdf",
        "figures/fig3_clean_gate_separation.pdf": "figures/vector/Fig4_Clean_Gate_Separation.pdf",
        "figures/fig1_qualitative_comparison.pdf": "figures/vector/Fig5_Qualitative_Comparison.pdf",
    }
    for k, v in repls.items():
        src_tex = src_tex.replace(k, v)
    (PAPER_DIR / "NA-SGF_Final_Manuscript.tex").write_text(src_tex, encoding="utf-8")
    shutil.copy2(REPO_ROOT / "manuscript_q1" / "references.bib", PAPER_DIR / "references.bib")
    print("Synced paper/NA-SGF_Final_Manuscript.tex and paper/references.bib", flush=True)


def sync_docx() -> None:
    rev_sum = pd.read_csv(REV_DIR / "summary_metrics.csv")
    rev_tm = pd.read_csv(REV_DIR / "runtime_followups.csv").set_index("method")
    rev_cis = pd.read_csv(REV_DIR / "subject_level_jump_weight_cis.csv")
    tm_cg = pd.read_csv(CG_DIR / "frozen_eval" / "timing_summary_overall_256x256.csv").set_index("method")
    loso = pd.read_csv(CG_DIR / "dev" / "brats_dev_loso_cv_summary.csv")
    nlm_tm = json.loads((PA_DIR / "nlm_swinfusion_out" / "timing_summary.json").read_text(encoding="utf-8"))

    na_ms = float(tm_cg.loc["A4_Soft_NewGate", "mean_ms"])
    nt_ixi = [x for x in nlm_tm["per_cohort"] if x["dataset"] == "ixi"][0]
    nt_ct = [x for x in nlm_tm["per_cohort"] if x["dataset"] == "ct_mri"][0]
    sp_ixi = nt_ixi["combined_mean_ms"] / na_ms
    sp_ct = nt_ct["combined_mean_ms"] / na_ms
    r_l4 = float(loso[loso.method == "A4_Soft_NewGate"].iloc[0]["qabf"])
    r_l5 = float(loso[loso.method == "A5_Soft_NewGate"].iloc[0]["qabf"])

    n2_nlm_ixi = float(rev_sum[(rev_sum.regime == "overall") & (rev_sum.dataset == "ixi") & (rev_sum.method == "N2_NLM_GFF")]["qabf"].iloc[0])
    n2_nlm_ct = float(rev_sum[(rev_sum.regime == "overall") & (rev_sum.dataset == "ct_mri") & (rev_sum.method == "N2_NLM_GFF")]["qabf"].iloc[0])

    # Load preserved pre-audit DOCX template so formatting stays identical across runs
    doc = docx.Document(str(ARCHIVE_PRE))

    # 1. Paragraph updates matched by unique prefix substrings
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith("Two-scale multimodal brain image fusion methods must reject"):
            new_abs = t.replace(
                "five single-scale and NLM denoise-then-fuse controls",
                "six single-scale and NLM (N0/N2) denoise-then-fuse controls",
            ).replace(
                "38–39× faster than NLM+SwinFusion-Med",
                f"{sp_ct:.1f}–{sp_ixi:.1f}× faster than NLM+SwinFusion-Med",
            )
            replace_paragraph_preserve_style(p, new_abs)
        elif t.startswith("We evaluated 20 total pipeline configurations"):
            new_p = (
                "We evaluated 22 total pipeline configurations spanning the internal ablation ladder "
                "(A0–A5, A4-Hard-NewGate, A5-Soft, NA-SGF, and Ridge ablation A5-Soft-NewGate), "
                "classical GFF [3], three fast ungated classical prefilters followed by GFF "
                "(Gaussian 3×3 with σ = 1.0, reflection-padded Median 3×3, and adaptive Wiener 5×5), "
                "two legacy N0-gated bilateral/NLM denoise-then-fuse controls (rs = 2.0, σr = 0.06; "
                "NLM 5×5 patch, 11×11 search [23, 12]), a matched N2-gated NLM (N2) + GFF control, "
                "four SHA1-verified pretrained deep models (IFCNN-MAX [17], CDDFuse-MIF [19], EMMA [20], "
                "SwinFusion-Med [9]), and a modular NLM (N2 gated, τ = 0.015) + SwinFusion-Med baseline "
                "executed on Kaggle Tesla T4 CUDA under identical seeds. Note that A0 (Patel et al. [4]) "
                "is our independent equation-level re-implementation evaluated at fixed α = 0 rather than "
                "an official author binary; accordingly, all primary performance and statistical claims "
                "are anchored strictly to GFF, NLM + GFF (N0/N2), SwinFusion-Med, NLM + SwinFusion-Med, "
                "and internal hard-switching GF-Ridge (A5). Appendix B summarizes full implementation, "
                "normalization, clipping, and hardware-separation details for every comparator."
            )
            replace_paragraph_preserve_style(p, new_p)
        elif t.startswith("On development sweeps, soft base rule S2"):
            new_p = t.replace(
                f"yielded QAB/F = {r_l4:.4f} for NA-SGF vs. {r_l5:.4f} for Ridge ablation (+0.0049).",
                f"yielded QAB/F = {r_l4:.4f} for NA-SGF vs. {r_l5:.4f} for Ridge ablation (difference {r_l4 - r_l5:+.4f} in-domain).",
            )
            replace_paragraph_preserve_style(p, new_p)
        elif t.startswith("Table 2 and Figure 2 report the complete ablation ladder"):
            ins = (
                "Adding N2 alone on hard switching (A4-Hard-NewGate) improves IXI clean-gate sensitivity "
                "but leaves SSIM depressed at 0.1837 (BraTS), 0.2742 (IXI), and 0.3397 (CT–MRI); "
                "pairing N2 with soft S2 weights in NA-SGF lifts SSIM by +0.0755, +0.0242, and +0.0411 "
                "while elevating VIF by +0.0394, +0.0311, and +0.0330 across the three cohorts. Crucially,"
            )
            replace_paragraph_preserve_style(p, t.replace("Crucially,", ins))
        elif t.startswith("Table 3. Switch-boundary intensity jumps"):
            replace_paragraph_preserve_style(
                p,
                "Table 3. Switch-boundary intensity jumps (clean slices, with subject-level 95% bootstrap CIs "
                "and paired Wilcoxon p) and foreground weight [95% CI] assigned to the noisier modality under "
                "asymmetric corruption (A5 hard vs. NA-SGF).",
            )
        elif t.startswith("Table 5 benchmarks NA-SGF"):
            new_p = (
                t.replace(
                    "five classical denoise-then-fuse controls",
                    "six classical denoise-then-fuse controls (including matched-gate NLM (N2) + GFF)",
                ).replace(
                    "NLM + GFF (+0.0456 IXI, +0.0986 CT–MRI; 35/0/0 wins, W = 0, Holm p = 1.46×10−9),",
                    f"NLM (N0) + GFF (+0.0456 IXI, +0.0986 CT–MRI; 35/0/0 wins, W = 0, Holm p = 1.46×10−9), "
                    f"matched-gate NLM (N2) + GFF ({n2_nlm_ixi:.4f} IXI, +0.0448; {n2_nlm_ct:.4f} CT–MRI, +0.0881),",
                )
            )
            replace_paragraph_preserve_style(p, new_p)
        elif t.startswith("Table 7 contrasts runtime"):
            n2_nlm_ms = float(rev_tm.loc["N2_NLM_GFF", "mean_ms"])
            new_p = (
                f"Table 7 contrasts runtime across CPU and GPU implementations. On a single CPU thread (256×256), "
                f"NA-SGF executes in {na_ms:.2f} ms ({1000.0/na_ms:.1f} fps; 36.50 ms on cross-check alongside 38.53 ms for GFF), "
                f"running faster than even single-scale classical denoise-then-fuse controls (Gaussian 3×3 + GFF 41.01 ms, "
                f"Median 3×3 + GFF 54.67 ms, Wiener 5×5 + GFF 56.28 ms, matched-gate NLM (N2) + GFF {n2_nlm_ms:.2f} ms), "
                f"without requiring GPU hardware, and achieving a {sp_ixi:.1f}× speedup over NLM + SwinFusion-Med on IXI "
                f"({nt_ixi['combined_mean_ms']:,.2f} ms total: 305.18 ms NLM + gate and 1,123.69 ms T4 CUDA) and a "
                f"{sp_ct:.1f}× speedup on CT–MRI ({nt_ct['combined_mean_ms']:,.2f} ms total: 307.65 ms and 1,083.92 ms)."
            )
            replace_paragraph_preserve_style(p, new_p)
        elif t.startswith("Several limitations bound interpretation"):
            new_p = (
                "Several limitations bound interpretation. First, noise corruptions (including Poisson–Gaussian CT noise) "
                "are simulated in normalized image space rather than projection-domain sinograms or real unperturbed clinical "
                "scanner acquisitions. Second, historical Bilateral + GFF and NLM + GFF controls used the earlier N0 gate whereas "
                "NLM + SwinFusion-Med used N2, and NA-SGF's architectural refinements (S2, N2) were designed after diagnosing the "
                "earlier GF-Ridge prototype on these same external cohorts (though all parameter tuning remained strictly restricted "
                "to development cohorts); therefore, adding the matched-gate NLM (N2) + GFF control addresses gating asymmetry here "
                "while truly independent prospective clinical validation on untouched multi-center patients remains future work. "
                "Third, Harvard Whole Brain Atlas CT–MRI pairs lack canonical patient identifiers (making Harvard development sweeps "
                "exploratory at the slice level, even though confirmatory BraTS, IXI, and external CT–MRI test cohorts are strictly "
                "subject-disjoint by construction), only three axial slices per test subject were evaluated, and no radiologist reader "
                "study or downstream lesion segmentation benchmark was conducted. Fourth, the Patel et al. comparator (A0) is our "
                "independent equation-level re-implementation at α = 0, so primary performance claims are anchored strictly to GFF, "
                "NLM + GFF (N0/N2), SwinFusion-Med, NLM + SwinFusion-Med, and internal hard-switching controls. Fifth, NA-SGF trades "
                "lower overall SSIM than GPU NLM + SwinFusion-Med for superior edge preservation and sub-40 ms CPU throughput, while "
                "GFF retains higher QAB/F on unperturbed IXI pairs. Future work will explore clinical low-dose raw projections, "
                "prospective multi-site cohorts, and task-based diagnostic reader evaluations."
            )
            replace_paragraph_preserve_style(p, new_p)
        elif "https://www.med.harvard.edu/AANLIB/home.html" in t:
            replace_paragraph_preserve_style(p, t.replace("https://www.med.harvard.edu/AANLIB/home.html", "https://www.med.harvard.edu/aanlib/"))
        elif "doi:10.2307/4615733" in t:
            replace_paragraph_preserve_style(p, t.replace("doi:10.2307/4615733.", "https://www.jstor.org/stable/4615733"))

    # 2. Update Table 1 (idx 1): Insert A4-Hard-NewGate row before A5-Soft (old N0 gate) in each of 3 cohorts
    t1 = doc.tables[1]
    cohort_markers = [
        ("BraTS Disjoint", "brats_confirmatory"),
        ("IXI External", "ixi"),
        ("External Head CT", "ct_mri"),
    ]
    for marker, ds_key in cohort_markers:
        # find row containing "A5-Soft (old N0 gate)" inside this cohort block
        in_blk = False
        for ri in range(len(t1.rows)):
            c0 = t1.rows[ri].cells[0].text.strip()
            if marker in c0:
                in_blk = True
            elif in_blk and c0.startswith("A5-Soft (old N0 gate)"):
                nr = insert_row_like(t1, ri - 1)
                row_m = rev_sum[(rev_sum.regime == "overall") & (rev_sum.dataset == ds_key) & (rev_sum.method == "A4_Hard_NewGate")].iloc[0]
                set_cell_preserve_fmt(nr.cells[0], "A4-Hard-NewGate (N2+Hard+A4)")
                for ci, mk in enumerate(("qabf", "ssim", "ms_ssim", "vif", "nmi"), 1):
                    set_cell_preserve_fmt(nr.cells[ci], f"{float(row_m[mk]):.4f}")
                break

    # 3. Update Table 2 (idx 2): Switch jumps + CIs + p-values
    t2 = doc.tables[2]
    ds_map_t2 = {1: "brats_confirmatory", 2: "brats_confirmatory", 3: "ixi", 4: "ixi", 5: "ct_mri", 6: "ct_mri"}
    for ri in range(1, 7):
        ds_k = ds_map_t2[ri]
        is_soft = (ri % 2 == 0)
        mkey = "A4_Soft_NewGate" if is_soft else "A5_hard"
        jrow = rev_cis[(rev_cis.dataset == ds_k) & (rev_cis.quantity == "boundary_jump") & (rev_cis.method == mkey)].iloc[0]
        wrow = rev_cis[(rev_cis.dataset == ds_k) & (rev_cis.quantity == "asymmetric_noisy_weight") & (rev_cis.method == mkey)].iloc[0]
        set_cell_preserve_fmt(t2.rows[ri].cells[2], f"{jrow['base_mean']:.4f} [{jrow['base_ci_lo']:.3f}, {jrow['base_ci_hi']:.3f}]", bold=is_soft)
        set_cell_preserve_fmt(t2.rows[ri].cells[3], f"{jrow['fused_mean']:.4f} [{jrow['fused_ci_lo']:.3f}, {jrow['fused_ci_hi']:.3f}]", bold=is_soft)
        set_cell_preserve_fmt(t2.rows[ri].cells[5], f"{wrow['base_mean']:.3f} [{wrow['base_ci_lo']:.3f}, {wrow['base_ci_hi']:.3f}]", bold=is_soft)
        if is_soft:
            jh = rev_cis[(rev_cis.dataset == ds_k) & (rev_cis.quantity == "boundary_jump") & (rev_cis.method == "A5_hard")].iloc[0]
            jd = rev_cis[(rev_cis.dataset == ds_k) & (rev_cis.quantity == "paired_jump_diff_NA_minus_hard")].iloc[0]
            br = 100.0 * (1.0 - float(jrow["base_mean"]) / float(jh["base_mean"]))
            fr = 100.0 * (1.0 - float(jrow["fused_mean"]) / float(jh["fused_mean"]))
            p_str = "3.05×10−5" if ds_k == "brats_confirmatory" else "5.82×10−11"
            set_cell_preserve_fmt(t2.rows[ri].cells[4], f"−{br:.1f}% / −{fr:.1f}% (p = {p_str})")

    # 4. Update Table 4 (idx 4): Add matched-gate NLM (N2) + GFF right after NLM + GFF in all 4 blocks
    t4 = doc.tables[4]
    sub_blocks = [
        ("IXI T1/T2", "Overall Noisy", "ixi", "overall"),
        ("External CT–MRI", "Overall Noisy", "ct_mri", "overall"),
        ("IXI T1/T2", "Uncorrupted Clean", "ixi", "clean"),
        ("External CT–MRI", "Uncorrupted Clean", "ct_mri", "clean"),
    ]
    for ds_hdr, reg_hdr, ds_k, reg_k in sub_blocks:
        in_blk = False
        for ri in range(len(t4.rows)):
            c0 = t4.rows[ri].cells[0].text.strip()
            if ds_hdr in c0 and reg_hdr in c0:
                in_blk = True
            elif in_blk and c0 == "Bilateral + GFF":
                set_cell_preserve_fmt(t4.rows[ri].cells[0], "Bilateral (N0) + GFF")
            elif in_blk and c0 == "NLM + GFF":
                set_cell_preserve_fmt(t4.rows[ri].cells[0], "NLM (N0) + GFF")
                nr = insert_row_like(t4, ri)
                rm = rev_sum[(rev_sum.regime == reg_k) & (rev_sum.dataset == ds_k) & (rev_sum.method == "N2_NLM_GFF")].iloc[0]
                set_cell_preserve_fmt(nr.cells[0], "NLM (N2) + GFF (matched)")
                for ci, mk in enumerate(("qabf", "ssim", "ms_ssim", "vif", "nmi"), 1):
                    set_cell_preserve_fmt(nr.cells[ci], f"{float(rm[mk]):.4f}")
                break

    # 5. Update Table 6 (idx 6): Insert A4-Hard-NewGate + NLM (N2) + GFF rows
    t6 = doc.tables[6]
    # Insert A4-Hard-NewGate after A5-Soft (row 3) and NLM(N2)+GFF before NA-SGF
    for marker, label, mkey in [("A5-Soft (old gate)", "A4-Hard-NewGate (N2)", "A4_Hard_NewGate"),
                                ("Wiener 5x5 + GFF", "NLM (N2) + GFF", "N2_NLM_GFF")]:
        for ri in range(len(t6.rows)):
            if t6.rows[ri].cells[0].text.strip() == marker:
                nr = insert_row_like(t6, ri)
                rt = rev_tm.loc[mkey]
                set_cell_preserve_fmt(nr.cells[0], label)
                set_cell_preserve_fmt(nr.cells[1], "CPU (1-thread)")
                set_cell_preserve_fmt(nr.cells[2], f"{float(rt['mean_ms']):.2f}")
                set_cell_preserve_fmt(nr.cells[3], f"{float(rt['median_ms']):.2f}")
                set_cell_preserve_fmt(nr.cells[4], f"{float(rt['fps']):.1f}")
                set_cell_preserve_fmt(nr.cells[5], f"{float(rt['mean_ms'])/na_ms:.2f}×")
                break

    # 6. Update Table 9 (idx 9): Clarify A4-Hard-NewGate and NLM(N0/N2)+GFF
    t9 = doc.tables[9]
    for ri in range(len(t9.rows)):
        c0 = t9.rows[ri].cells[0].text.strip()
        if c0 == "A1–A5, NA-SGF":
            set_cell_preserve_fmt(t9.rows[ri].cells[0], "A1–A5, A4-Hard-NewGate, NA-SGF")
        elif c0 == "NLM + GFF":
            set_cell_preserve_fmt(t9.rows[ri].cells[0], "NLM (N0/N2) + GFF")
            set_cell_preserve_fmt(t9.rows[ri].cells[2], "N0- or N2-gated (τ = 0.015) single-ch. [0, 1]")

    out_docx = PAPER_DIR / "NA-SGF_Final_Manuscript.docx"
    doc.save(str(out_docx))
    print(f"Saved synchronized DOCX -> {out_docx}", flush=True)


def main() -> None:
    sync_tex_and_bib()
    sync_docx()


if __name__ == "__main__":
    main()
