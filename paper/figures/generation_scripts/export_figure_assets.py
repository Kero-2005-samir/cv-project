"""Export all Task 2 figure reproducibility assets for NA-SGF:
- 300+ DPI PNGs -> paper/figures/png/
- Vector PDF + SVG -> paper/figures/vector/
- Raw plotting data CSVs & individual clean image tiles -> paper/figures/source_data/
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import sobel, uniform_filter

REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_ROOT = REPO_ROOT / "paper" / "figures"
PNG_DIR = FIG_ROOT / "png"
VEC_DIR = FIG_ROOT / "vector"
SRC_DIR = FIG_ROOT / "source_data"
PANEL_DIR = SRC_DIR / "panels"
for d in (PNG_DIR, VEC_DIR, SRC_DIR, PANEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
CLEAN_EXP_DIR = REPO_ROOT / "experiments" / "clean_gate_exp"
PA_EXP_DIR = REPO_ROOT / "experiments" / "paper_assets"
for _p in (REPO_ROOT, SOFT_EXP_DIR, CLEAN_EXP_DIR, PA_EXP_DIR, REPO_ROOT / "manuscript_q1"):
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

import generate_pipeline_diagram as gpd
import build_enhanced_stats_and_attribution as bsa


def save_gray_png(arr: np.ndarray, path: Path) -> None:
    arr8 = np.clip(np.round(np.asarray(arr, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr8, mode="L").save(path, dpi=(300, 300))


def save_viridis_png(arr: np.ndarray, path: Path) -> None:
    cmap = plt.get_cmap("viridis")
    rgba = cmap(np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0))
    rgb8 = np.clip(np.round(rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(rgb8, mode="RGB").save(path, dpi=(300, 300))


def deterministic_roi_crop(a: np.ndarray, b: np.ndarray, size: int = 64) -> tuple[int, int, int]:
    h, w = a.shape
    size = min(size, h, w)
    grad = np.hypot(sobel(a, 0), sobel(a, 1)) + np.hypot(sobel(b, 0), sobel(b, 1))
    mask = ((a > 0.05) | (b > 0.05)).astype(np.float64)
    score = uniform_filter(grad * mask, size=size, mode="constant")
    half = size // 2
    valid = score[half : h - (size - half), half : w - (size - half)]
    cy, cx = np.unravel_index(np.argmax(valid), valid.shape)
    return int(cy), int(cx), int(size)


def export_fig1_and_fig2_vectors_pngs() -> None:
    # Fig 1 Pipeline (generate PDF, SVG, PNG cleanly)
    gpd.main()
    # Save SVG directly from matplotlib via tiny wrapper re-render or copy PNG/PDF
    import matplotlib.patches as mpatches
    # Re-run gpd with SVG capture by monkeypatching savefig temporarily
    orig_savefig = plt.Figure.savefig
    def capture_svg(self, fname, *args, **kwargs):
        p = Path(fname)
        if p.name == "fig0_pipeline.pdf":
            orig_savefig(self, str(VEC_DIR / "Fig1_NA_SGF_Architecture.pdf"), *args, **kwargs)
            kw2 = {k: v for k, v in kwargs.items() if k != "dpi"}
            orig_savefig(self, str(VEC_DIR / "Fig1_NA_SGF_Architecture.svg"), format="svg", **kw2)
        elif p.name == "fig0_pipeline.png":
            orig_savefig(self, str(PNG_DIR / "Fig1_NA_SGF_Architecture.png"), dpi=300, bbox_inches="tight")
        elif p.name == "fig5_component_attribution.pdf":
            orig_savefig(self, str(VEC_DIR / "Fig2_Component_Attribution.pdf"), *args, **kwargs)
            kw2 = {k: v for k, v in kwargs.items() if k != "dpi"}
            orig_savefig(self, str(VEC_DIR / "Fig2_Component_Attribution.svg"), format="svg", **kw2)
        elif p.name == "fig5_component_attribution.png":
            orig_savefig(self, str(PNG_DIR / "Fig2_Component_Attribution.png"), dpi=300, bbox_inches="tight")
        return orig_savefig(self, fname, *args, **kwargs)

    plt.Figure.savefig = capture_svg
    try:
        gpd.main()
        bsa.make_figure5_component_attribution()
    finally:
        plt.Figure.savefig = orig_savefig


def export_fig2_source_data() -> None:
    tbl = pd.read_csv(REPO_ROOT / "results" / "paper_assets" / "final_paper_tables.csv")
    soft_ov = pd.read_csv(REPO_ROOT / "results" / "soft_base_exp" / "frozen_eval" / "overall_summary.csv")
    ab = tbl[(tbl["section"] == "ablation_ladder") & (tbl["regime"] == "overall")].copy()

    def get_val(ds: str, mkey: str, metric: str) -> float:
        if mkey == "A4_Soft_oldGate":
            return float(soft_ov[(soft_ov["dataset"] == ds) & (soft_ov["method"] == "A4_Soft")][metric].iloc[0])
        return float(ab[(ab["dataset"] == ds) & (ab["source_method_key"] == mkey)][metric].iloc[0])

    stages = [
        ("A0->A1 (Base LV)", "Patel_original", "A1_LV_Raw"),
        ("A1->A2 (Noise corr.)", "A1_LV_Raw", "A2_B2_Raw"),
        ("A2->A4 (Gated GF)", "A2_B2_Raw", "A4_B2_GF_Gated"),
        ("Hard->Soft Base (S2)", "A4_B2_GF_Gated", "A4_Soft_oldGate"),
        ("OldGate->N2 (q=25%)", "A4_Soft_oldGate", "A4_Soft_NewGate"),
        ("A4->A5 (Ridge abl.)", "A4_Soft_NewGate", "A5_Soft_NewGate"),
    ]
    rows_stage = []
    for st_lbl, m_from, m_to in stages:
        for ds_k, ds_lbl in (("brats_confirmatory", "BraTS Test (n=16)"), ("ixi", "IXI MRI (n=35)"), ("ct_mri", "CT-MRI (n=35)")):
            rows_stage.append({
                "stage": st_lbl,
                "dataset": ds_k,
                "dataset_label": ds_lbl,
                "from_method": m_from,
                "to_method": m_to,
                "delta_qabf": get_val(ds_k, m_to, "qabf") - get_val(ds_k, m_from, "qabf"),
                "delta_ssim": get_val(ds_k, m_to, "ssim") - get_val(ds_k, m_from, "ssim"),
            })
    pd.DataFrame(rows_stage).to_csv(SRC_DIR / "fig2_component_attribution_data.csv", index=False)

    rows_ood = []
    for mk in ("qabf", "ssim", "ms_ssim", "vif", "nmi"):
        for ds_k, ds_lbl in (("brats_confirmatory", "BraTS Test (n=16)"), ("ixi", "IXI MRI (n=35)"), ("ct_mri", "CT-MRI (n=35)")):
            rows_ood.append({
                "metric": mk,
                "dataset": ds_k,
                "dataset_label": ds_lbl,
                "na_sgf": get_val(ds_k, "A4_Soft_NewGate", mk),
                "a5_soft_newgate_ridge": get_val(ds_k, "A5_Soft_NewGate", mk),
                "delta_ridge_minus_nasgf": get_val(ds_k, "A5_Soft_NewGate", mk) - get_val(ds_k, "A4_Soft_NewGate", mk),
            })
    pd.DataFrame(rows_ood).to_csv(SRC_DIR / "fig2_ood_ridge_delta.csv", index=False)


def export_fig3_and_fig5_and_fig4(data_root: Path) -> None:
    gate_cfg = CleanGateConfig(name="N2_q25_tau0.015", estimator="N2", q=25.0, tau=0.015)

    # Copy existing high-res PDFs/PNGs + regenerate SVGs via generate_figures
    import generate_figures as gf
    orig_savefig = plt.Figure.savefig
    def capture_gf(self, fname, *args, **kwargs):
        p = Path(fname)
        mapping = {
            "fig1_qualitative_comparison": "Fig5_Qualitative_Comparison",
            "fig2_weight_maps_and_jumps": "Fig3_Weight_Maps_and_Switch_Jumps",
            "fig3_clean_gate_separation": "Fig4_Clean_Gate_Separation",
        }
        stem = p.stem
        if stem in mapping:
            tgt = mapping[stem]
            if p.suffix == ".pdf":
                orig_savefig(self, str(VEC_DIR / f"{tgt}.pdf"), *args, **kwargs)
                kw2 = {k: v for k, v in kwargs.items() if k != "dpi"}
                orig_savefig(self, str(VEC_DIR / f"{tgt}.svg"), format="svg", **kw2)
            elif p.suffix == ".png":
                orig_savefig(self, str(PNG_DIR / f"{tgt}.png"), dpi=300, bbox_inches="tight")
        return orig_savefig(self, fname, *args, **kwargs)

    # Generate SVGs, PDFs, PNGs cleanly into paper/figures while leaving results/paper_assets intact (same output)
    plt.Figure.savefig = capture_gf
    try:
        gf.main()
    finally:
        plt.Figure.savefig = orig_savefig

    # Extract exact clean source panels + CSV tables for Fig 3 & Fig 5
    specs = [
        ("ixi", "brats", "IXI002", REPO_ROOT / "results" / "figures" / "phase3b" / "ixi_IXI002_asym_rician_10_2_roi_grid.png"),
        ("ct_mri", "harvard", "sub01", REPO_ROOT / "results" / "figures" / "phase3b" / "ct_mri_cerebrovascular-disease__sub-01_asym_rician_10_2_roi_grid.png"),
    ]
    fig3_means = []
    fig5_metrics = []

    for ds, dom, tag, p3b in specs:
        cid, uid, a, b = gf._load_external_case(data_root, ds, idx=0)
        conds = get_external_noise_conditions(ds)
        c_idx, cond = next((i, c) for i, c in enumerate(conds) if c["name"] == "asym_rician_10_2")
        offset = 1_000_000 if ds == "ct_mri" else 0
        rng = np.random.default_rng(SEED_BASE_EXTERNAL + offset + uid * 1000 + 1 * 50 + c_idx)
        an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
        bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)

        y0, x0, crop_sz = deterministic_roi_crop(a, b, size=64)
        em = EdgeMetric(a, b)
        p = FROZEN_PHASE1_9_CONFIG["per_dataset"][dom]["params"]
        fg = (a > 0.05) | (b > 0.05)

        gff = GFFOriginalRunner()(an, bn)
        _, w_a1 = AblationRunner.from_variant("A1_LV_Raw", base_win=p["base_win"]).fuse_with_weights(an, bn)
        a5_hard, w_hard = SoftBaseRunner.from_frozen_domain(dom, "A5", SoftBaseConfig("Hard_WTA", "hard")).fuse_with_weights(an, bn)
        diag_soft = CleanGateSoftRunner.from_domain_params(dom, "A4", gate_cfg).fuse_with_diagnostics(an, bn)
        a4_new, w_soft = diag_soft["fused"], diag_soft["w1"]
        swin_full_rgb, swin_roi_rgb, swin_q = gf._extract_swinfusion_panels(p3b)

        # Save Fig 5 individual clean full & 64x64 ROI panels
        arrays = {
            "clean_ref1": a,
            "noisy_src1": an,
            "noisy_src2": bn,
            "gff": gff,
            "a5_hard": a5_hard,
            "na_sgf": a4_new,
        }
        for name, arr in arrays.items():
            save_gray_png(arr, PANEL_DIR / f"fig5_{tag}_{name}_full.png")
            save_gray_png(arr[y0 : y0 + crop_sz, x0 : x0 + crop_sz], PANEL_DIR / f"fig5_{tag}_{name}_roi.png")
        Image.fromarray(swin_full_rgb).save(PANEL_DIR / f"fig5_{tag}_swinfusion_full.png", dpi=(300, 300))
        Image.fromarray(swin_roi_rgb).save(PANEL_DIR / f"fig5_{tag}_swinfusion_roi.png", dpi=(300, 300))

        fig5_metrics.append({
            "case": tag, "dataset": ds, "case_id": cid, "slice_idx": 1,
            "roi_y0": y0, "roi_x0": x0, "roi_size": crop_sz,
            "qabf_gff": float(em(gff)),
            "qabf_swinfusion": float(swin_q),
            "qabf_a5_hard": float(em(a5_hard)),
            "qabf_na_sgf": float(em(a4_new)),
        })

        # Save Fig 3 clean viridis tiles + 1D switch profile CSV
        for name, wmap in (("a1_raw", w_a1), ("a5_hard", w_hard), ("na_sgf", w_soft)):
            save_viridis_png(wmap, PANEL_DIR / f"fig3_{tag}_w_{name}.png")

        dw_roi = np.abs(np.diff(w_hard[y0 : y0 + crop_sz, x0 : x0 + crop_sz], axis=1))
        df_roi = np.abs(np.diff(a5_hard[y0 : y0 + crop_sz, x0 : x0 + crop_sz], axis=1))
        fg_roi = fg[y0 : y0 + crop_sz, x0 : x0 + crop_sz - 1] & fg[y0 : y0 + crop_sz, x0 + 1 : x0 + crop_sz]
        row_scores = np.where((dw_roi > 0.5) & fg_roi, df_roi, 0.0).max(axis=1)
        prof_y = y0 + int(np.argmax(row_scores))
        xs = np.arange(x0, x0 + crop_sz)
        prof_hard = a5_hard[prof_y, x0 : x0 + crop_sz]
        prof_soft = a4_new[prof_y, x0 : x0 + crop_sz]
        sw_cols = np.where(np.abs(np.diff(w_hard[prof_y, x0 : x0 + crop_sz])) > 0.5)[0]
        max_jh = max([abs(float(prof_hard[sc + 1] - prof_hard[sc])) for sc in sw_cols], default=0.0)
        sc_max = max(sw_cols, key=lambda sc: abs(float(prof_hard[sc + 1] - prof_hard[sc])))
        js_at_max = abs(float(prof_soft[sc_max + 1] - prof_soft[sc_max]))
        pd.DataFrame({
            "col_x": xs,
            "row_y": prof_y,
            "a5_hard_intensity": prof_hard,
            "na_sgf_intensity": prof_soft,
            "w1_hard": w_hard[prof_y, x0 : x0 + crop_sz],
            "w1_na_sgf": w_soft[prof_y, x0 : x0 + crop_sz],
        }).to_csv(SRC_DIR / f"fig3_switch_boundary_profiles_{tag.lower()}.csv", index=False)

        fig3_means.append({
            "case": tag, "dataset": ds, "prof_y": prof_y, "roi_y0": y0, "roi_x0": x0, "roi_size": crop_sz,
            "fg_wt_a1": float(w_a1[fg].mean()),
            "fg_wt_a5_hard": float(w_hard[fg].mean()),
            "fg_wt_na_sgf": float(w_soft[fg].mean()),
            "peak_jump_hard": max_jh,
            "jump_na_sgf_at_peak": js_at_max,
            "peak_jump_reduction_pct": 100.0 * (1.0 - js_at_max / max_jh),
        })

    # Also save a standalone clean vertical viridis colorbar image for Fig 3
    fig_cb, ax_cb = plt.subplots(figsize=(0.55, 3.2), dpi=300)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
    cb = fig_cb.colorbar(sm, cax=ax_cb)
    cb.set_label("Weight $w_1$", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig_cb.savefig(PANEL_DIR / "fig3_colorbar_viridis.png", dpi=300, bbox_inches="tight")
    plt.close(fig_cb)

    pd.DataFrame(fig3_means).to_csv(SRC_DIR / "fig3_weight_map_summary.csv", index=False)
    pd.DataFrame(fig5_metrics).to_csv(SRC_DIR / "fig5_qualitative_metrics.csv", index=False)

    # Save all 840 slice measurements for Fig 4
    rows_f4 = []
    tau = 0.015
    for ds, mod_idx, ds_lbl in (("ixi", 0, "IXI T1 MRI"), ("ct_mri", 1, "CT-MRI MRI Channel")):
        mf_name = "ixi_manifest.json" if ds == "ixi" else "ct_mri_manifest.json"
        entries = json.loads((REPO_ROOT / "data" / "manifests" / mf_name).read_text(encoding="utf-8"))["included"]
        ddir = data_root / "fuzzy_fusion_phase2" / "preprocessed" / ds
        conds = get_external_noise_conditions(ds)
        c2_idx = next(i for i, c in enumerate(conds) if c["name"] == "both_rician_2pct")
        offset = 1_000_000 if ds == "ct_mri" else 0
        for e in entries:
            cid, uid = e["case_id"], int(e["uid"])
            pairs = np.load(ddir / f"{cid}.npz", allow_pickle=False)["pairs"]
            for si in range(pairs.shape[0]):
                a = np.asarray(pairs[si, 0], dtype=np.float64)
                b = np.asarray(pairs[si, 1], dtype=np.float64)
                f_n0_c = extract_features_with_estimator(FusionPair(a, b), "N0", q=100.0)
                f_n2_c = extract_features_with_estimator(FusionPair(a, b), "N2", q=25.0)
                rng = np.random.default_rng(SEED_BASE_EXTERNAL + offset + uid * 1000 + si * 50 + c2_idx)
                an = corrupt_modality(a, "rician", 0.02, rng)
                bn = corrupt_modality(b, "rician", 0.02, rng)
                f_n0_n = extract_features_with_estimator(FusionPair(an, bn), "N0", q=100.0)
                f_n2_n = extract_features_with_estimator(FusionPair(an, bn), "N2", q=25.0)
                for est, reg, val in (
                    ("N0", "Clean", float(f_n0_c[mod_idx][0])),
                    ("N0", "2% Rician", float(f_n0_n[mod_idx][0])),
                    ("N2 (q=25%)", "Clean", float(f_n2_c[mod_idx][0])),
                    ("N2 (q=25%)", "2% Rician", float(f_n2_n[mod_idx][0])),
                ):
                    rows_f4.append({
                        "dataset": ds,
                        "dataset_label": ds_lbl,
                        "case_id": cid,
                        "slice_idx": si,
                        "estimator": est,
                        "condition": reg,
                        "noise_proxy": val,
                        "gate_triggered": int(val > tau),
                    })
    df_f4 = pd.DataFrame(rows_f4)
    df_f4.to_csv(SRC_DIR / "fig4_clean_gate_distributions.csv", index=False)

    sum_f4 = (
        df_f4.groupby(["dataset", "dataset_label", "estimator", "condition"])["noise_proxy"]
        .agg(
            n="count",
            mean="mean",
            std="std",
            median="median",
            p05=lambda s: float(np.percentile(s, 5)),
            p95=lambda s: float(np.percentile(s, 95)),
            pct_gt_tau=lambda s: 100.0 * float((s > tau).mean()),
        )
        .reset_index()
    )
    sum_f4.to_csv(SRC_DIR / "fig4_clean_gate_summary.csv", index=False)
    print("Exported all PNGs, PDFs, SVGs, CSVs, and panel tiles cleanly!", flush=True)


def main() -> None:
    data_root = REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project"
    export_fig1_and_fig2_vectors_pngs()
    export_fig2_source_data()
    export_fig3_and_fig5_and_fig4(data_root)


if __name__ == "__main__":
    main()
