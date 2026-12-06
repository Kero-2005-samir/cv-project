"""Phase 1.8: Noise-Aware Base Fusion Experiment (Harvard CT/MRI & BraTS T1w/T2w).

Evaluates B0..B4 base fusion rules with detail kappa held strictly fixed at the
dev-selected fixed value (Harvard k*=3.0, BraTS k*=4.0) to isolate base-layer
noise bias, alongside Patel_IFS_fixed, GFF_original, and New_Candidate.

All new hyperparameters (gamma for B2/B3; gamma and p for B4) are selected
exclusively on development data. Outputs go strictly to results/phase1_8/
(or results/phase1_8_tiny/ under --tiny).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import csv
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fusion import EPS, EdgeMetric, FusionPair, _max_abs_detail, guided_denoise, nmi
from phase1_6_metrics import compute_all_metrics
from phase1_6_stats import apply_holm_correction, paired_stats
from phase1_common import (
    BOOTSTRAP_SEED,
    FIXED_ALPHA,
    NOISE_FLOOR,
    BaseSelectorWithGFRidgeDetail,
    BenchmarkSpec,
    FixedKappaRunner,
    GFFOriginalRunner,
    iter_case_instances,
    load_benchmark,
)

P16_MODELS = ROOT / "results" / "phase1_6" / "phase1_6_models.json"
METRIC_KEYS = ["qabf", "nmi", "ssim", "ms_ssim", "vif", "fmi_grad", "sf", "entropy"]

# Dev-selected fixed kappa* from Phase 1.6/1.7 (local_variance on dev [0.5..4])
DEV_FIXED_KAPPA = {"harvard": 3.0, "brats": 4.0}

# Compact dev hyperparameter search grids (no test tuning)
B2_GAMMAS = [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]
B3_GAMMAS = [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]
B4_GRID = [(g, p) for g in (0.10, 0.25, 0.50, 1.00) for p in (0.5, 1.0, 2.0)]


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  [CSV] {path.name}", flush=True)


def _local_variance_5x5(base: np.ndarray) -> np.ndarray:
    mean_b = uniform_filter(base, size=5, mode="reflect")
    mean_b2 = uniform_filter(base * base, size=5, mode="reflect")
    return np.maximum(mean_b2 - mean_b * mean_b, 0.0)


def compute_base_weights_and_map(
    pair: FusionPair,
    method_tag: str,
    gamma: float = 0.25,
    power: float = 1.0,
    noise_floor: float = NOISE_FLOOR,
    eps_norm: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused base layer and continuous weight map w_A in [0, 1] (w_B = 1 - w_A).

    Supports B0 (IFS), B1 (Local Variance), B2 (Noise-Corrected LV),
    B3 (Noise-Normalized LV), and B4 (Noise-Aware Soft Weighted Fusion).
    """
    if method_tag == "B0_IFS":
        base, sel = pair.base_layer(FIXED_ALPHA)
        w_a = np.where(sel > 0, 1.0, np.where(sel < 0, 0.0, 0.5))
        return base, w_a

    va = _local_variance_5x5(pair.ba)
    vb = _local_variance_5x5(pair.bb)

    if method_tag == "B1_LV":
        w_a = np.where(va > vb, 1.0, np.where(vb > va, 0.0, 0.5))
        base = np.where(va > vb, pair.ba, np.where(vb > va, pair.bb, 0.5 * (pair.ba + pair.bb)))
        return base, w_a

    f1, f2 = pair.fast_features()
    ea = max(0.0, f1[0] - noise_floor)
    eb = max(0.0, f2[0] - noise_floor)

    if method_tag == "B2_NoiseCorrected_LV":
        sa = np.maximum(0.0, va - gamma * (ea * ea))
        sb = np.maximum(0.0, vb - gamma * (eb * eb))
        w_a = np.where(sa > sb, 1.0, np.where(sb > sa, 0.0, 0.5))
        base = np.where(sa > sb, pair.ba, np.where(sb > sa, pair.bb, 0.5 * (pair.ba + pair.bb)))
        return base, w_a

    if method_tag == "B3_NoiseNormalized_LV":
        sa = va / (gamma * (ea * ea) + eps_norm)
        sb = vb / (gamma * (eb * eb) + eps_norm)
        w_a = np.where(sa > sb, 1.0, np.where(sb > sa, 0.0, 0.5))
        base = np.where(sa > sb, pair.ba, np.where(sb > sa, pair.bb, 0.5 * (pair.ba + pair.bb)))
        return base, w_a

    if method_tag == "B4_NoiseAware_Soft":
        sa = np.maximum(0.0, va - gamma * (ea * ea))
        sb = np.maximum(0.0, vb - gamma * (eb * eb))
        # Symmetric power-weighted soft blending with tiny stabilizer
        delta = 1e-8
        pa = (sa ** power) + delta
        pb = (sb ** power) + delta
        w_a = pa / (pa + pb)
        base = w_a * pair.ba + (1.0 - w_a) * pair.bb
        return base, w_a

    raise ValueError(f"Unknown base fusion method: {method_tag}")


class FixedKappaBaseRunner:
    """Base selector B0..B4 paired with fixed-kappa gated self-guided detail fusion."""

    def __init__(
        self,
        method_tag: str,
        kappa: float,
        gamma: float = 0.25,
        power: float = 1.0,
        noise_floor: float = NOISE_FLOOR,
    ) -> None:
        self.method_tag = method_tag
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        self.power = float(power)
        self.noise_floor = float(noise_floor)

    def fuse_with_weights(self, an: np.ndarray, bn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - self.noise_floor)
        e2 = max(0.0, f2[0] - self.noise_floor)
        eps_a = (self.kappa * e1) ** 2
        eps_b = (self.kappa * e2) ** 2
        da = guided_denoise(pair.da, eps_a) if eps_a > 0.0 else pair.da
        db = guided_denoise(pair.db, eps_b) if eps_b > 0.0 else pair.db
        detail = _max_abs_detail(da, db)
        base, w_a = compute_base_weights_and_map(
            pair, self.method_tag, gamma=self.gamma, power=self.power, noise_floor=self.noise_floor
        )
        return np.clip(base + detail, 0.0, 1.0), w_a

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        fused, _ = self.fuse_with_weights(an, bn)
        return fused


# ---------------------------------------------------------------------------
# Dev Parameter Tuning Worker (Q_AB/F across dev cases, ZERO test leakage)
# ---------------------------------------------------------------------------
def _dev_tune_case_worker(args):
    spec, case_id, kappa, b2_gs, b3_gs, b4_gps = args
    n_cfg = len(b2_gs) + len(b3_gs) + len(b4_gps)
    inst_conds = []
    q_list = []

    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)
        da = guided_denoise(pair.da, (kappa * e1) ** 2) if e1 > 0.0 else pair.da
        db = guided_denoise(pair.db, (kappa * e2) ** 2) if e2 > 0.0 else pair.db
        detail = _max_abs_detail(da, db)
        va = _local_variance_5x5(pair.ba)
        vb = _local_variance_5x5(pair.bb)

        qs = np.zeros(n_cfg, dtype=np.float64)
        idx = 0
        for g in b2_gs:
            sa = np.maximum(0.0, va - g * (e1 * e1))
            sb = np.maximum(0.0, vb - g * (e2 * e2))
            bs = np.where(sa > sb, pair.ba, np.where(sb > sa, pair.bb, 0.5 * (pair.ba + pair.bb)))
            qs[idx] = metric(np.clip(bs + detail, 0.0, 1.0))
            idx += 1
        for g in b3_gs:
            sa = va / (g * (e1 * e1) + 1e-5)
            sb = vb / (g * (e2 * e2) + 1e-5)
            bs = np.where(sa > sb, pair.ba, np.where(sb > sa, pair.bb, 0.5 * (pair.ba + pair.bb)))
            qs[idx] = metric(np.clip(bs + detail, 0.0, 1.0))
            idx += 1
        for g, pw in b4_gps:
            sa = np.maximum(0.0, va - g * (e1 * e1))
            sb = np.maximum(0.0, vb - g * (e2 * e2))
            pa = (sa ** pw) + 1e-8
            pb = (sb ** pw) + 1e-8
            wa = pa / (pa + pb)
            bs = wa * pair.ba + (1.0 - wa) * pair.bb
            qs[idx] = metric(np.clip(bs + detail, 0.0, 1.0))
            idx += 1

        inst_conds.append(cond_name)
        q_list.append(qs)

    q_arr = np.asarray(q_list, dtype=np.float64)
    # Equal 1/6 condition mean for this dev case
    cond_means = []
    for cname, _, _ in spec.conditions:
        mask = [c == cname for c in inst_conds]
        cond_means.append(q_arr[mask].mean(axis=0))
    return case_id, np.mean(cond_means, axis=0)


# ---------------------------------------------------------------------------
# Held-out Test Evaluation Worker (all 8 metrics + asymmetric noisy bias)
# ---------------------------------------------------------------------------
def _test_eval_case_worker(args):
    spec, case_id, named_runners = args
    rows_clean = []
    rows_noisy = []
    bias_rows = []

    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        em_clean = EdgeMetric(a, b)
        em_noisy = EdgeMetric(an, bn)
        pair = FusionPair(an, bn)
        fg_mask = (pair.ba > 0.05) | (pair.bb > 0.05)

        for mname, runner in named_runners:
            if isinstance(runner, FixedKappaBaseRunner):
                fused, w_a = runner.fuse_with_weights(an, bn)
            elif isinstance(runner, BaseSelectorWithGFRidgeDetail):
                fused = runner(an, bn)
                _, w_a = compute_base_weights_and_map(pair, "B1_LV")
            elif isinstance(runner, FixedKappaRunner):
                fused = runner(an, bn)
                _, w_a = compute_base_weights_and_map(pair, "B0_IFS")
            else:
                fused = runner(an, bn)
                w_a = None

            mc = compute_all_metrics(a, b, fused, em_clean)
            mn = compute_all_metrics(an, bn, fused, em_noisy)
            rows_clean.append({"case_id": case_id, "condition": cond_name, "method": mname, **mc})
            rows_noisy.append({"case_id": case_id, "condition": cond_name, "method": mname, **mn})

            if w_a is not None and fg_mask.any():
                fg_wa = w_a[fg_mask]
                fg_wb = 1.0 - fg_wa
                is_asym_a = cond_name in ("CT_high", "T1_high")
                is_asym_b = cond_name in ("MRI_high", "T2_high")
                if is_asym_a or is_asym_b:
                    w_noisy = fg_wa if is_asym_a else fg_wb
                    bias_rows.append(
                        {
                            "case_id": case_id,
                            "condition": cond_name,
                            "method": mname,
                            "noisy_weight_mean": float(np.mean(w_noisy)),
                            "noisy_frac_gt_0.5": float(np.mean(w_noisy > 0.5)),
                            "nmi_clean_src": float(nmi(a, fused)) if is_asym_b else float(nmi(b, fused)),
                            "nmi_noisy_src": float(nmi(a, fused)) if is_asym_a else float(nmi(b, fused)),
                        }
                    )
    return rows_clean, rows_noisy, bias_rows


def aggregate_by_regime(
    spec: BenchmarkSpec,
    case_ids: list[str],
    rows: list[dict],
    methods: list[str],
    cond_subset: list[str],
) -> tuple[dict, list[dict]]:
    case_dict: dict[str, dict[str, dict[str, float]]] = {}
    sum_rows = []
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        cmap = {mk: {} for mk in METRIC_KEYS}
        for cid in sorted(case_ids):
            for mk in METRIC_KEYS:
                c_vals = [float(np.mean([r[mk] for r in sub if r["case_id"] == cid and r["condition"] == cn])) for cn in cond_subset]
                cmap[mk][cid] = float(np.mean(c_vals))
        case_dict[m] = cmap
        srow = {"method": m}
        for mk in METRIC_KEYS:
            srow[mk] = round(float(np.mean(list(cmap[mk].values()))), 6)
        sum_rows.append(srow)
    return case_dict, sum_rows


# ---------------------------------------------------------------------------
# Single-thread CPU timing subprocess
# ---------------------------------------------------------------------------
def run_timing_subprocess(best_params: dict, out_dir: Path, tiny: bool) -> dict:
    timing_path = out_dir / "phase1_8_timing.json"
    code = f"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import gc, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"{str(ROOT)}")
from phase1_common import load_benchmark, iter_case_instances, FixedKappaRunner, GFFOriginalRunner, BaseSelectorWithGFRidgeDetail
from phase1_8_noise_aware_base import FixedKappaBaseRunner, DEV_FIXED_KAPPA

models = json.loads(Path(r"{str(P16_MODELS)}").read_text(encoding="utf-8"))
params = {json.dumps(best_params)}
warmups = {3 if tiny else 20}
repeats = {15 if tiny else 120}

def bench(fn, *args):
    gc.collect()
    ts = []
    for i in range(warmups + repeats):
        t0 = time.perf_counter()
        _ = fn(*args)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmups:
            ts.append(dt)
    arr = np.asarray(ts)
    return {{
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p10_ms": round(float(np.percentile(arr, 10)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "warmups": warmups, "repeats": repeats,
    }}

out = {{"warmups": warmups, "repeats": repeats, "datasets": {{}}}}
for ds in ("harvard", "brats"):
    spec = load_benchmark(ds)
    cid = spec.test_ids[0]
    _, _, _, _, _, _, _, an, bn = next(x for x in iter_case_instances(spec, cid) if x[0]==0 and x[1]==3 and x[3]==0)
    k_fix = DEV_FIXED_KAPPA[ds]
    p_ds = params[ds]
    runners = [
        ("Patel_IFS_fixed", FixedKappaRunner(0.0, 1.0)),
        ("GFF_original", GFFOriginalRunner()),
        ("New_Candidate", BaseSelectorWithGFRidgeDetail(models[ds]["dev_selected_base"], models[ds]["ridge_new_candidate"])),
        ("B0_IFS", FixedKappaBaseRunner("B0_IFS", k_fix)),
        ("B1_LV", FixedKappaBaseRunner("B1_LV", k_fix)),
        ("B2_NoiseCorrected_LV", FixedKappaBaseRunner("B2_NoiseCorrected_LV", k_fix, gamma=p_ds["B2"]["gamma"])),
        ("B3_NoiseNormalized_LV", FixedKappaBaseRunner("B3_NoiseNormalized_LV", k_fix, gamma=p_ds["B3"]["gamma"])),
        ("B4_NoiseAware_Soft", FixedKappaBaseRunner("B4_NoiseAware_Soft", k_fix, gamma=p_ds["B4"]["gamma"], power=p_ds["B4"]["power"])),
    ]
    e2e = {{lbl: bench(rn, an, bn) for lbl, rn in runners}}
    out["datasets"][ds] = {{"shape": f"{{an.shape[0]}}x{{an.shape[1]}}", "sample_case": cid, "end_to_end": e2e}}

Path(r"{str(timing_path)}").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
"""
    sub_env = os.environ.copy()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        sub_env[v] = "1"
    subprocess.run([sys.executable, "-c", code], check=True, env=sub_env)
    return json.loads(timing_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Plots & Visual Comparisons
# ---------------------------------------------------------------------------
def make_plots_and_visuals(summary: dict, best_params: dict, out_dir: Path, p16_models: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )

    # Fig 1: Metric comparison across B0-B4 + GFF + New_Candidate (Overall & Asymmetric)
    methods_plot = ["B0_IFS", "B1_LV", "B2_NoiseCorrected_LV", "B3_NoiseNormalized_LV", "B4_NoiseAware_Soft", "New_Candidate", "GFF_original"]
    short_lbl = ["B0 IFS", "B1 LV", "B2 NC-LV", "B3 NN-LV", "B4 Soft", "NewCand", "GFF"]
    m_show = ["qabf", "nmi", "ssim", "vif"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    for col_i, ds in enumerate(("harvard", "brats")):
        for row_i, (rkey, rtitle) in enumerate([("overall", "Overall (All 6 Conditions)"), ("asymmetric", "Asymmetric Noise (10%/2% & 2%/10%)")]):
            ax = axes[row_i, col_i]
            rows = summary["datasets"][ds]["regimes"][rkey]
            x = np.arange(len(m_show))
            w = 0.11
            for j, (m, lbl) in enumerate(zip(methods_plot, short_lbl)):
                row = next(r for r in rows if r["method"] == m)
                vals = [row[k] for k in m_show]
                ax.bar(x + (j - len(methods_plot) / 2 + 0.5) * w, vals, width=w, label=lbl if (row_i == 0 and col_i == 0) else None)
            ax.set_xticks(x)
            ax.set_xticklabels([k.upper() for k in m_show])
            ax.set_title(f"{ds.upper()} — {rtitle}")
            ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=7, fontsize=8.5, frameon=True)
    fig.suptitle("Phase 1.8: Base Fusion Methods (B0-B4, Fixed Kappa) vs. Baselines", fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_dir / "fig1_8_metrics_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig1_8_metrics_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Asymmetric Noisy-Source Selection Bias (B0-B4)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    b_methods = ["B0_IFS", "B1_LV", "B2_NoiseCorrected_LV", "B3_NoiseNormalized_LV", "B4_NoiseAware_Soft"]
    for ax, ds in zip(axes, ("harvard", "brats")):
        b_rows = summary["datasets"][ds]["asym_bias"]
        conds = sorted({r["condition"] for r in b_rows})
        x = np.arange(len(b_methods))
        w = 0.34
        for ci, cn in enumerate(conds):
            vals = [next(r for r in b_rows if r["method"] == m and r["condition"] == cn)["noisy_weight_mean"] for m in b_methods]
            ax.bar(x + (ci - 0.5) * w, vals, width=w, label=cn)
        ax.axhline(0.5, color="#64748B", ls="--", lw=1.0)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels(["B0 IFS", "B1 LV", "B2 NC-LV", "B3 NN-LV", "B4 Soft"], rotation=15, ha="right")
        ax.set_ylabel("Mean Foreground Weight on Noisier Modality")
        ax.set_title(f"{ds.upper()} — Asymmetric Noise Bias Check")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Phase 1.8: Foreground Base Weight Assigned to the Noisier Modality (Lower = Less Noise Bias)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_8_noisy_selection_bias.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig2_8_noisy_selection_bias.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3 & Fig 4: Visual comparisons on deterministic pre-specified asymmetric test cases
    for fig_idx, (ds, cond_target, fname) in enumerate([
        ("harvard", "CT_high", "fig3_8_visual_harvard_ct_high"),
        ("brats", "T1_high", "fig4_8_visual_brats_t1_high"),
    ]):
        spec = load_benchmark(ds)
        cid = spec.test_ids[0]
        sl_target = 1 if ds == "brats" else 0
        _, _, _, _, _, a, b, an, bn = next(
            x for x in iter_case_instances(spec, cid) if x[0] == sl_target and x[2] == cond_target and x[3] == 0
        )
        k_fix = DEV_FIXED_KAPPA[ds]
        p_ds = best_params[ds]
        r_b1 = FixedKappaBaseRunner("B1_LV", k_fix)
        r_b2 = FixedKappaBaseRunner("B2_NoiseCorrected_LV", k_fix, gamma=p_ds["B2"]["gamma"])
        r_b3 = FixedKappaBaseRunner("B3_NoiseNormalized_LV", k_fix, gamma=p_ds["B3"]["gamma"])
        r_b4 = FixedKappaBaseRunner("B4_NoiseAware_Soft", k_fix, gamma=p_ds["B4"]["gamma"], power=p_ds["B4"]["power"])
        r_gff = GFFOriginalRunner()

        f_b1, w_b1 = r_b1.fuse_with_weights(an, bn)
        f_b2, w_b2 = r_b2.fuse_with_weights(an, bn)
        f_b3, w_b3 = r_b3.fuse_with_weights(an, bn)
        f_b4, w_b4 = r_b4.fuse_with_weights(an, bn)
        f_gff = r_gff(an, bn)

        rot = np.rot90 if ds == "brats" else (lambda x: x)
        fig, axs = plt.subplots(2, 5, figsize=(16.0, 8.2))
        top_panels = [
            (an, f"Noisy {cond_target.split('_')[0]} (10%)"),
            (bn, "Cleaner Counterpart (2%)"),
            (f_b1, f"B1 LV (wA={w_b1.mean():.2f})"),
            (f_b2, f"B2 NC-LV (wA={w_b2.mean():.2f})"),
            (f_b4, f"B4 Soft (wA={w_b4.mean():.2f})"),
        ]
        bot_panels = [
            (f_gff, "GFF Original (Li 2013)", "gray"),
            (f_b3, f"B3 NN-LV (wA={w_b3.mean():.2f})", "gray"),
            (w_b1, "Base Weight w_A: B1 (LV)", "viridis"),
            (w_b2, "Base Weight w_A: B2 (NC-LV)", "viridis"),
            (w_b4, "Base Weight w_A: B4 (Soft)", "viridis"),
        ]
        for j, (arr, tit) in enumerate(top_panels):
            axs[0, j].imshow(rot(arr), cmap="gray", vmin=0, vmax=1)
            axs[0, j].set_title(tit, fontsize=9)
            axs[0, j].axis("off")
        for j, (arr, tit, cm) in enumerate(bot_panels):
            im = axs[1, j].imshow(rot(arr), cmap=cm, vmin=0, vmax=1)
            axs[1, j].set_title(tit, fontsize=9)
            axs[1, j].axis("off")
            if cm == "viridis" and j == 4:
                fig.colorbar(im, ax=axs[1, j], fraction=0.046, pad=0.04)

        fig.suptitle(f"Pre-Specified Visual Check: {ds.upper()} {cid} ({cond_target} — Modality A 10% Noise, Modality B 2%)", fontweight="bold", y=0.97)
        fig.subplots_adjust(left=0.02, right=0.96, top=0.89, bottom=0.03, hspace=0.24, wspace=0.06)
        fig.savefig(out_dir / f"{fname}.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / f"{fname}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------
def build_report(summary: dict, out_dir: Path) -> None:
    lines = [
        "# Phase 1.8 Report: Noise-Aware Base Fusion (Controlled Fixed-Kappa Evaluation)",
        "",
        f"- **Timestamp:** `{summary['timestamp']}` (`jobs={summary['jobs']}`, total elapsed `{summary['total_elapsed_s']}s`, seed base `20261113`, bootstrap seed `{summary['bootstrap_seed']}`)",
        "- **Experimental Controls:** Identical Gaussian $\\sigma=1.0$ decomposition, gated $5\\times 5$ guided detail branch with **fixed $\\kappa$** (`kappa=3.0` Harvard, `kappa=4.0` BraTS; selected on dev in Phase 1.6/1.7), strict zero test-set tuning. All B2/B3/B4 parameters ($\\gamma, p$) selected exclusively on dev splits maximizing clean-reference $Q^{AB/F}$.",
        "",
        "---",
        "",
        "## 1. Dev-Only Hyperparameter Selection (B2, B3, B4)",
        "",
        "| Dataset | Fixed $\\kappa$ | B2 (`gamma`) | B2 Dev $Q$ | B3 (`gamma`) | B3 Dev $Q$ | B4 (`gamma`, `power`) | B4 Dev $Q$ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ds in ("harvard", "brats"):
        d = summary["datasets"][ds]
        p = d["best_params"]
        lines.append(
            f"| {ds.upper()} | {d['fixed_kappa']} | {p['B2']['gamma']} | {p['B2']['dev_qabf']:.5f} | "
            f"{p['B3']['gamma']} | {p['B3']['dev_qabf']:.5f} | ({p['B4']['gamma']}, {p['B4']['power']}) | {p['B4']['dev_qabf']:.5f} |"
        )

    for ds, dlabel in [("harvard", "Harvard CT/MRI"), ("brats", "BraTS T1w/T2w")]:
        d = summary["datasets"][ds]
        lines.extend(["", "---", "", f"## 2. {dlabel} Held-Out Test Results"])
        for reg_key, reg_title in [
            ("overall", "Overall (All 6 Conditions Equally Weighted, Clean Ref)"),
            ("clean", "Clean Condition (`sigma=0`, Clean Preservation)"),
            ("symmetric", "Symmetric Noise (`2%`, `5%`, `10%`, Clean Ref)"),
            ("asymmetric", "Asymmetric Noise (`10%/2%`, `2%/10%`, Clean Ref)"),
            ("overall_vs_noisy", "Overall Evaluated vs. NOISY Inputs `(an, bn)`"),
        ]:
            lines.extend([
                "",
                f"**{reg_title}:**",
                "",
                "| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |",
                "|---|---|---|---|---|---|---|---|---|",
            ])
            for r in d["regimes"][reg_key]:
                lines.append(
                    f"| `{r['method']}` | {r['qabf']:.4f} | {r['nmi']:.4f} | {r['ssim']:.4f} | {r['ms_ssim']:.4f} | "
                    f"{r['vif']:.4f} | {r['fmi_grad']:.4f} | {r['sf']:.4f} | {r['entropy']:.3f} |"
                )

        lines.extend([
            "",
            f"**{dlabel} — Asymmetric Noise-Bias Diagnostic (Foreground Weight on Noisier Modality):**",
            "",
            "| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |",
            "|---|---|---|---|---|---|",
        ])
        for r in d["asym_bias"]:
            lines.append(
                f"| `{r['method']}` | {r['condition']} | {r['noisy_weight_mean']:.3f} | {r['noisy_frac_gt_0.5']:.3f} | "
                f"{r['nmi_clean_src']:.4f} | {r['nmi_noisy_src']:.4f} |"
            )

        lines.extend([
            "",
            f"**{dlabel} — Key Paired Comparisons vs. `B1_LV`, `New_Candidate`, and `GFF_original` (Overall Clean Ref, Full-Family Holm p):**",
            "",
            "| Method | Comparator | Metric | Diff | 95% Boot CI | Raw p | Holm p (Full) | W/L/T |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for r in d["significance"]:
            if r["comparator"] in ("B1_LV", "New_Candidate", "GFF_original") and r["metric"] in ("qabf", "nmi", "ssim", "vif"):
                lines.append(
                    f"| `{r['method']}` | `{r['comparator']}` | {r['metric']} | {r['mean_diff']:+.5f} | "
                    f"[{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] | {r['wilcoxon_p']:.4g} | {r['holm_p_full_family']:.4g} | "
                    f"{r['wins']}/{r['losses']}/{r['ties']} |"
                )

    # Timing section
    if "timing" in summary:
        tim = summary["timing"]
        lines.extend([
            "",
            "---",
            "",
            f"## 3. Clean Single-Process, Single-Thread Timing (`warmups={tim['warmups']}`, `repeats={tim['repeats']}`)",
            "",
            "| Dataset (Shape) | Method | Mean +- Std (ms) | Median (ms) | p10-p90 (ms) |",
            "|---|---|---|---|---|",
        ])
        for ds in ("harvard", "brats"):
            td = tim["datasets"][ds]
            for mlabel, st in td["end_to_end"].items():
                lines.append(
                    f"| {ds.capitalize()} ({td['shape']}) | `{mlabel}` | {st['mean_ms']:.2f} +- {st['std_ms']:.2f} | "
                    f"{st['median_ms']:.2f} | {st['p10_ms']:.2f}-{st['p90_ms']:.2f} |"
                )

    lines.extend(["", "---", "", "## 4. Honest Synthesis & Trade-Offs"])
    for ds, dlabel in [("harvard", "Harvard"), ("brats", "BraTS")]:
        d = summary["datasets"][ds]
        ov = {r["method"]: r for r in d["regimes"]["overall"]}
        b_list = ["B2_NoiseCorrected_LV", "B3_NoiseNormalized_LV", "B4_NoiseAware_Soft"]
        best_q = max(b_list, key=lambda m: ov[m]["qabf"])
        best_v = max(b_list, key=lambda m: ov[m]["vif"])
        lines.append(
            f"- **{dlabel}:** Highest $Q^{{AB/F}}$ among noise-aware bases is `{best_q}` (`Q={ov[best_q]['qabf']:.4f}`, `NMI={ov[best_q]['nmi']:.4f}`, `SSIM={ov[best_q]['ssim']:.4f}`, `VIF={ov[best_q]['vif']:.4f}`) vs `B1_LV` (`Q={ov['B1_LV']['qabf']:.4f}`, `NMI={ov['B1_LV']['nmi']:.4f}`, `SSIM={ov['B1_LV']['ssim']:.4f}`, `VIF={ov['B1_LV']['vif']:.4f}`); highest `VIF` among B2–B4 is `{best_v}` (`VIF={ov[best_v]['vif']:.4f}` vs `GFF_original={ov['GFF_original']['vif']:.4f}`)."
        )

    out_path = out_dir / "REPORT.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true", help="Fast smoke test on 2 dev / 2 test cases")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    out_dir = ROOT / "results" / ("phase1_8_tiny" if args.tiny else "phase1_8")
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p16_models = json.loads(P16_MODELS.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tiny": bool(args.tiny),
        "jobs": args.jobs,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "datasets": {},
    }
    best_params = {}

    b2_gs = [0.25, 1.00] if args.tiny else B2_GAMMAS
    b3_gs = [0.25, 1.00] if args.tiny else B3_GAMMAS
    b4_gps = [(0.25, 1.0), (0.50, 0.5)] if args.tiny else B4_GRID

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for ds in ("harvard", "brats"):
            t_ds = time.perf_counter()
            spec = load_benchmark(ds)
            dev_ids = spec.dev_ids[-2:] if args.tiny else spec.dev_ids
            test_ids = spec.test_ids[:2] if args.tiny else spec.test_ids
            k_fix = DEV_FIXED_KAPPA[ds]

            print(f"\n=== PHASE 1.8: {ds.upper()} (dev={len(dev_ids)}, test={len(test_ids)}, fixed_k={k_fix}, jobs={args.jobs}) ===", flush=True)

            # Step 1: Dev-only hyperparameter tuning for B2, B3, B4
            dev_cache = cache_dir / f"dev_tune_{ds}.json"
            if dev_cache.exists() and not args.tiny:
                dev_data = json.loads(dev_cache.read_text(encoding="utf-8"))
                print(f"  [CACHE] Loaded {dev_cache.name}", flush=True)
            else:
                t0 = time.perf_counter()
                tasks = [(spec, cid, k_fix, b2_gs, b3_gs, b4_gps) for cid in sorted(dev_ids)]
                q_vecs = []
                for cid, qv in ex.map(_dev_tune_case_worker, tasks):
                    q_vecs.append(qv)
                mean_qs = np.mean(q_vecs, axis=0)

                idx = 0
                dev_rows = []
                b2_cands, b3_cands, b4_cands = [], [], []
                for g in b2_gs:
                    r = {"method": "B2_NoiseCorrected_LV", "gamma": g, "power": "N/A", "dev_qabf": round(float(mean_qs[idx]), 6)}
                    b2_cands.append(r); dev_rows.append(r); idx += 1
                for g in b3_gs:
                    r = {"method": "B3_NoiseNormalized_LV", "gamma": g, "power": "N/A", "dev_qabf": round(float(mean_qs[idx]), 6)}
                    b3_cands.append(r); dev_rows.append(r); idx += 1
                for g, pw in b4_gps:
                    r = {"method": "B4_NoiseAware_Soft", "gamma": g, "power": pw, "dev_qabf": round(float(mean_qs[idx]), 6)}
                    b4_cands.append(r); dev_rows.append(r); idx += 1

                best_b2 = max(b2_cands, key=lambda r: r["dev_qabf"])
                best_b3 = max(b3_cands, key=lambda r: r["dev_qabf"])
                best_b4 = max(b4_cands, key=lambda r: r["dev_qabf"])
                dev_data = {"rows": dev_rows, "best": {"B2": best_b2, "B3": best_b3, "B4": best_b4}}
                if not args.tiny:
                    dev_cache.write_text(json.dumps(dev_data, indent=2), encoding="utf-8")
                print(f"  [DONE] Dev tuning in {time.perf_counter()-t0:.1f}s.", flush=True)

            save_csv(out_dir / f"{ds}_dev_tuning.csv", dev_data["rows"])
            bp = dev_data["best"]
            best_params[ds] = bp
            print(
                f"  => DEV SELECTED: B2(gamma={bp['B2']['gamma']}, Q={bp['B2']['dev_qabf']:.5f}), "
                f"B3(gamma={bp['B3']['gamma']}, Q={bp['B3']['dev_qabf']:.5f}), "
                f"B4(gamma={bp['B4']['gamma']}, p={bp['B4']['power']}, Q={bp['B4']['dev_qabf']:.5f})",
                flush=True,
            )

            # Step 2: Held-out Test evaluation
            named_runners = [
                ("B0_IFS", FixedKappaBaseRunner("B0_IFS", k_fix)),
                ("B1_LV", FixedKappaBaseRunner("B1_LV", k_fix)),
                ("B2_NoiseCorrected_LV", FixedKappaBaseRunner("B2_NoiseCorrected_LV", k_fix, gamma=bp["B2"]["gamma"])),
                ("B3_NoiseNormalized_LV", FixedKappaBaseRunner("B3_NoiseNormalized_LV", k_fix, gamma=bp["B3"]["gamma"])),
                ("B4_NoiseAware_Soft", FixedKappaBaseRunner("B4_NoiseAware_Soft", k_fix, gamma=bp["B4"]["gamma"], power=bp["B4"]["power"])),
                ("Patel_IFS_fixed", FixedKappaRunner(0.0, 1.0)),
                ("GFF_original", GFFOriginalRunner()),
                ("New_Candidate", BaseSelectorWithGFRidgeDetail(p16_models[ds]["dev_selected_base"], p16_models[ds]["ridge_new_candidate"])),
            ]
            m_names = [m[0] for m in named_runners]

            test_cache = cache_dir / f"test_eval_{ds}.json"
            if test_cache.exists() and not args.tiny:
                tc = json.loads(test_cache.read_text(encoding="utf-8"))
                rows_clean, rows_noisy, bias_rows = tc["clean"], tc["noisy"], tc["bias"]
                print(f"  [CACHE] Loaded {test_cache.name}", flush=True)
            else:
                t1 = time.perf_counter()
                tasks_t = [(spec, cid, named_runners) for cid in sorted(test_ids)]
                rows_clean, rows_noisy, bias_rows = [], [], []
                for rc, rn, br in ex.map(_test_eval_case_worker, tasks_t):
                    rows_clean.extend(rc)
                    rows_noisy.extend(rn)
                    bias_rows.extend(br)
                if not args.tiny:
                    test_cache.write_text(json.dumps({"clean": rows_clean, "noisy": rows_noisy, "bias": bias_rows}), encoding="utf-8")
                print(f"  [DONE] Test evaluation in {time.perf_counter()-t1:.1f}s.", flush=True)

            all_conds = [c[0] for c in spec.conditions]
            sym_conds = ["both_2pct", "both_5pct", "both_10pct"]
            asym_conds = [c[0] for c in spec.conditions if c[0] not in (["clean"] + sym_conds)]

            c_ov, s_ov = aggregate_by_regime(spec, test_ids, rows_clean, m_names, all_conds)
            c_cl, s_cl = aggregate_by_regime(spec, test_ids, rows_clean, m_names, ["clean"])
            c_sy, s_sy = aggregate_by_regime(spec, test_ids, rows_clean, m_names, sym_conds)
            c_as, s_as = aggregate_by_regime(spec, test_ids, rows_clean, m_names, asym_conds)
            _, s_no = aggregate_by_regime(spec, test_ids, rows_noisy, m_names, all_conds)

            save_csv(out_dir / f"{ds}_test_overall.csv", s_ov)
            save_csv(out_dir / f"{ds}_test_clean.csv", s_cl)
            save_csv(out_dir / f"{ds}_test_symmetric.csv", s_sy)
            save_csv(out_dir / f"{ds}_test_asymmetric.csv", s_as)
            save_csv(out_dir / f"{ds}_test_vs_noisy_inputs.csv", s_no)

            # Aggregate asymmetric noisy bias table per method & condition
            bias_summary = []
            for mname in ("B0_IFS", "B1_LV", "B2_NoiseCorrected_LV", "B3_NoiseNormalized_LV", "B4_NoiseAware_Soft"):
                for cn in asym_conds:
                    sub_b = [r for r in bias_rows if r["method"] == mname and r["condition"] == cn]
                    bias_summary.append(
                        {
                            "method": mname,
                            "condition": cn,
                            "noisy_weight_mean": round(float(np.mean([r["noisy_weight_mean"] for r in sub_b])), 4),
                            "noisy_frac_gt_0.5": round(float(np.mean([r["noisy_frac_gt_0.5"] for r in sub_b])), 4),
                            "nmi_clean_src": round(float(np.mean([r["nmi_clean_src"] for r in sub_b])), 4),
                            "nmi_noisy_src": round(float(np.mean([r["nmi_noisy_src"] for r in sub_b])), 4),
                        }
                    )
            save_csv(out_dir / f"{ds}_asym_noise_bias.csv", bias_summary)

            # Statistical tests (Overall clean ref): {B2, B3, B4} vs {B0, B1, Patel, GFF, New_Candidate} x 8 metrics
            sig_rows = []
            for cand in ("B2_NoiseCorrected_LV", "B3_NoiseNormalized_LV", "B4_NoiseAware_Soft"):
                for comp in ("B1_LV", "New_Candidate", "GFF_original", "Patel_IFS_fixed", "B0_IFS"):
                    for mk in METRIC_KEYS:
                        st = paired_stats(c_ov[cand][mk], c_ov[comp][mk], f"{cand} vs {comp} [{mk}]")
                        sig_rows.append({"method": cand, "comparator": comp, "metric": mk, **st})
            apply_holm_correction(sig_rows, out_key="holm_p_full_family")
            save_csv(out_dir / f"{ds}_significance.csv", sig_rows)

            summary["datasets"][ds] = {
                "fixed_kappa": k_fix,
                "best_params": bp,
                "regimes": {
                    "overall": s_ov,
                    "clean": s_cl,
                    "symmetric": s_sy,
                    "asymmetric": s_as,
                    "overall_vs_noisy": s_no,
                },
                "asym_bias": bias_summary,
                "significance": sig_rows,
                "elapsed_s": round(time.perf_counter() - t_ds, 1),
            }

    print("\n--- Phase 1.8: Single-Thread CPU Timing ---", flush=True)
    summary["timing"] = run_timing_subprocess(best_params, out_dir, args.tiny)
    summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 1)

    (out_dir / "phase1_8_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    make_plots_and_visuals(summary, best_params, out_dir, p16_models)
    build_report(summary, out_dir)
    print(f"\nPHASE 1.8 DONE in {summary['total_elapsed_s']}s -> {out_dir / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
