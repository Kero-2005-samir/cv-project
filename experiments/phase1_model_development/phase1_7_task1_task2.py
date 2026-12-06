"""Phase 1.7 Task 1c (Citation Map Verification) & Task 2 (Q vs kappa curves & regret).

Reads ONLY cached Phase 1.5 / Phase 1.6 outputs (never modifies results/phase1_6).
Outputs CSVs and figures to results/phase1_7/.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from phase1_common import BOOTSTRAP_SEED, bootstrap_ci, load_benchmark

P16 = ROOT / "results" / "phase1_6"
P15 = ROOT / "results" / "phase1"
OUT = ROOT / "results" / "phase1_7"
OUT.mkdir(parents=True, exist_ok=True)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[CSV] {path}", flush=True)


def _read_csv_row(path: Path, **filters) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if all(str(r.get(k)) == str(v) for k, v in filters.items()):
                return r
    raise KeyError(f"Row {filters} not found in {path}")


# ---------------------------------------------------------------------------
# Task 1c: Verified Paper Citation Map
# ---------------------------------------------------------------------------
def build_citation_map() -> list[dict]:
    """Map every key paper metric to its exact verified source CSV/JSON & column."""
    entries = []

    def add(paper_claim: str, dataset: str, rel_file: str, row_filter: dict, col: str, fmt: str = "raw"):
        fpath = ROOT / rel_file
        if rel_file.endswith(".json"):
            data = json.loads(fpath.read_text(encoding="utf-8"))
            val = data
            for k in col.split("."):
                if k.isdigit():
                    val = val[int(k)]
                else:
                    val = val[k]
            row_desc = json.dumps(row_filter) if row_filter else "JSON path"
        else:
            row = _read_csv_row(fpath, **row_filter)
            val = row[col]
            row_desc = ", ".join(f"{k}={v}" for k, v in row_filter.items())
        entries.append(
            {
                "paper_quantity": paper_claim,
                "dataset": dataset,
                "observed_value": val,
                "source_file": rel_file.replace("\\", "/"),
                "row_filter": row_desc,
                "column_or_key": col,
            }
        )

    for ds, label in [("harvard", "Harvard CT/MRI"), ("brats", "BraTS T1w/T2w")]:
        add("Patel_IFS_fixed (alpha=0.0) Q_AB/F", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "Patel_IFS_fixed"}, "qabf")
        add("GF-Ridge (IFS coarse) Q_AB/F", label, f"results/phase1_6/{ds}_2_retrain_per_base.csv", {"base_selector": "ifs_alpha0"}, "test_ridge_qabf")
        add("GF-Ridge vs Patel diff", label, f"results/phase1_6/{ds}_1_significance.csv", {"comparison": "1. GF-Ridge vs Patel fixed (a=0)"}, "mean_diff")
        add("GF-Ridge vs Patel rel %", label, f"results/phase1_6/{ds}_1_significance.csv", {"comparison": "1. GF-Ridge vs Patel fixed (a=0)"}, "rel_pct")
        add("GF-Ridge vs Patel CI lo", label, f"results/phase1_6/{ds}_1_significance.csv", {"comparison": "1. GF-Ridge vs Patel fixed (a=0)"}, "ci_lo")
        add("GF-Ridge vs Patel CI hi", label, f"results/phase1_6/{ds}_1_significance.csv", {"comparison": "1. GF-Ridge vs Patel fixed (a=0)"}, "ci_hi")
        add("GF-Ridge vs Patel Holm p", label, f"results/phase1_6/{ds}_1_significance.csv", {"comparison": "1. GF-Ridge vs Patel fixed (a=0)"}, "holm_p")
        add("Dev-selected fixed kappa* (IFS)", label, f"results/phase1_6/{ds}_2_retrain_per_base.csv", {"base_selector": "ifs_alpha0"}, "dev_selected_fixed_k")
        add("Dev-fixed kappa* Q_AB/F (IFS)", label, f"results/phase1_6/{ds}_2_retrain_per_base.csv", {"base_selector": "ifs_alpha0"}, "test_fixed_qabf")
        add("local_variance + frozen GF-Ridge Q_AB/F", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "local_variance + GF-Ridge"}, "qabf")
        add("local_variance + retrained coarse Ridge Q_AB/F", label, f"results/phase1_6/{ds}_2_retrain_per_base.csv", {"base_selector": "local_variance"}, "test_ridge_qabf")
        add("local_variance dev-selected fixed k* Q_AB/F", label, f"results/phase1_6/{ds}_2_retrain_per_base.csv", {"base_selector": "local_variance"}, "test_fixed_qabf")
        add("New_Candidate Q_AB/F (clean ref)", label, f"results/phase1_6/{ds}_5_candidate_overall.csv", {"comparator": "GFF_original"}, "cand_qabf")
        add("New_Candidate NMI (clean ref)", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "New_Candidate"}, "nmi")
        add("New_Candidate SSIM (clean ref)", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "New_Candidate"}, "ssim")
        add("New_Candidate VIF (clean ref)", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "New_Candidate"}, "vif")
        add("GFF_original Q_AB/F (clean ref)", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "GFF_original"}, "qabf")
        add("GFF_original NMI (clean ref)", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "GFF_original"}, "nmi")
        add("GFF_original VIF (clean ref)", label, f"results/phase1_6/{ds}_4_metrics_vs_clean.csv", {"method": "GFF_original"}, "vif")
        add("New_Candidate - GFF_original diff", label, f"results/phase1_6/{ds}_5_candidate_overall.csv", {"comparator": "GFF_original"}, "delta_qabf")
        add("New_Candidate - GFF_original CI lo", label, f"results/phase1_6/{ds}_5_candidate_overall.csv", {"comparator": "GFF_original"}, "ci_qabf_lo")
        add("New_Candidate - GFF_original CI hi", label, f"results/phase1_6/{ds}_5_candidate_overall.csv", {"comparator": "GFF_original"}, "ci_qabf_hi")
        add("BM3D_blind+Patel Q_AB/F (Phase 1.5)", label, f"results/phase1/{ds}_C_baselines.csv", {"method": "BM3D_blind+Patel"}, "qabf")
        add("BM3D_blind+Patel NMI (Phase 1.5)", label, f"results/phase1/{ds}_C_baselines.csv", {"method": "BM3D_blind+Patel"}, "nmi")
        add("New_Candidate mean CPU ms (1-thread)", label, "results/phase1_6/timing_single_thread.json", {}, f"datasets.{ds}.end_to_end.New_Candidate (local_variance + ext Ridge).mean_ms")
        add("GF-Ridge mean CPU ms (1-thread)", label, "results/phase1_6/timing_single_thread.json", {}, f"datasets.{ds}.end_to_end.GF-Ridge (IFS + 11feat Ridge).mean_ms")
        add("GFF_original mean CPU ms (1-thread)", label, "results/phase1_6/timing_single_thread.json", {}, f"datasets.{ds}.end_to_end.GFF_original (Li 2013).mean_ms")
        add("BM3D_blind+Patel median CPU ms (Phase 1.5)", label, f"results/phase1/{ds}_C_baselines.csv", {"method": "BM3D_blind+Patel"}, "median_ms")

    save_csv(OUT / "CITATION_MAP.csv", entries)
    return entries


# ---------------------------------------------------------------------------
# Task 2: Q vs kappa curves + Regret analysis from cached 1D fixed sweeps
# ---------------------------------------------------------------------------
def _case_curve_matrix(spec, cache_npz: dict, case_ids: list[str], base_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (kappas, Q_matrix shape [n_cases, n_k]) with equal 1/6 condition mean."""
    kappas = np.asarray(cache_npz["kappas"], dtype=np.float64)
    bases = list(cache_npz["base_names"])
    bi = bases.index(base_name)
    cids = cache_npz["case_id"]
    conds = cache_npz["condition"]
    qv = cache_npz["qabf"][:, bi, :]  # (N_inst, n_k)

    mat = np.zeros((len(case_ids), len(kappas)), dtype=np.float64)
    for ci_idx, cid in enumerate(sorted(case_ids)):
        cond_means = []
        for cond_name, _, _ in spec.conditions:
            mask = (cids == cid) & (conds == cond_name)
            cond_means.append(qv[mask].mean(axis=0))
        mat[ci_idx] = np.mean(cond_means, axis=0)
    return kappas, mat


def run_task2() -> tuple[list[dict], list[dict]]:
    summary_rows = []
    per_case_rows = []
    curve_rows = []

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), sharex=True)
    ds_titles = {"harvard": "Harvard CT/MRI (n=15 test)", "brats": "BraTS T1w/T2w (n=12 test)"}
    base_titles = {"ifs_alpha0": "IFS Base (alpha=0.0)", "local_variance": "Local Variance Base (5x5)"}

    for row_i, ds in enumerate(("harvard", "brats")):
        spec = load_benchmark(ds)
        d_dev = dict(np.load(P16 / "cache" / f"fixed_sweep_{ds}_dev.npz", allow_pickle=False))
        d_tst = dict(np.load(P16 / "cache" / f"fixed_sweep_{ds}_test.npz", allow_pickle=False))

        for col_i, bnm in enumerate(("ifs_alpha0", "local_variance")):
            ax = axes[row_i, col_i]
            kappas, q_dev = _case_curve_matrix(spec, d_dev, spec.dev_ids, bnm)
            _, q_tst = _case_curve_matrix(spec, d_tst, spec.test_ids, bnm)

            # Dev-selected fixed kappa* over full cached [0..8] AND Phase 1.5/1.6 [0.5..4]
            dev_mean_all = q_dev.mean(axis=0)
            idx_best_all = int(np.argmax(dev_mean_all))
            k_star_all = float(kappas[idx_best_all])

            mask_4 = (kappas >= 0.5 - 1e-9) & (kappas <= 4.0 + 1e-9)
            idx_sub_4 = int(np.argmax(dev_mean_all[mask_4]))
            k_star_4 = float(kappas[mask_4][idx_sub_4])
            idx_best_4 = int(np.where(np.isclose(kappas, k_star_4))[0][0])

            # Test case-level mean + 95% bootstrap CI band at each kappa
            tst_mean = q_tst.mean(axis=0)
            ci_lo = np.zeros_like(tst_mean)
            ci_hi = np.zeros_like(tst_mean)
            for ki in range(len(kappas)):
                ci_lo[ki], ci_hi[ki] = bootstrap_ci(q_tst[:, ki], n_boot=10000)
                curve_rows.append(
                    {
                        "dataset": ds,
                        "base_selector": bnm,
                        "kappa": float(kappas[ki]),
                        "dev_mean_qabf": round(float(dev_mean_all[ki]), 6),
                        "test_mean_qabf": round(float(tst_mean[ki]), 6),
                        "test_ci_lo": round(float(ci_lo[ki]), 6),
                        "test_ci_hi": round(float(ci_hi[ki]), 6),
                    }
                )

            # Per-case regret: Q(best_k_in_[0,8]) - Q(k*_dev) AND restricted to [0.5,4]
            reg_all = q_tst.max(axis=1) - q_tst[:, idx_best_all]
            reg_4 = q_tst[:, mask_4].max(axis=1) - q_tst[:, idx_best_4]
            mask_2_8 = kappas >= 2.0 - 1e-9
            flat_span_2_8 = q_tst[:, mask_2_8].max(axis=1) - q_tst[:, mask_2_8].min(axis=1)
            flat_span_all = q_tst.max(axis=1) - q_tst.min(axis=1)

            for ci_idx, cid in enumerate(sorted(spec.test_ids)):
                bk_all = float(kappas[int(np.argmax(q_tst[ci_idx]))])
                bk_4 = float(kappas[mask_4][int(np.argmax(q_tst[ci_idx, mask_4]))])
                per_case_rows.append(
                    {
                        "dataset": ds,
                        "base_selector": bnm,
                        "case_id": cid,
                        "best_kappa_0to8": bk_all,
                        "q_best_0to8": round(float(q_tst[ci_idx].max()), 6),
                        "q_at_dev_kstar_0to8": round(float(q_tst[ci_idx, idx_best_all]), 6),
                        "regret_0to8": round(float(reg_all[ci_idx]), 6),
                        "best_kappa_0.5to4": bk_4,
                        "regret_0.5to4": round(float(reg_4[ci_idx]), 6),
                        "span_2to8": round(float(flat_span_2_8[ci_idx]), 6),
                    }
                )

            summary_rows.append(
                {
                    "dataset": ds,
                    "base_selector": bnm,
                    "dev_kstar_0to8": k_star_all,
                    "mean_regret_0to8": round(float(reg_all.mean()), 6),
                    "median_regret_0to8": round(float(np.median(reg_all)), 6),
                    "max_regret_0to8": round(float(reg_all.max()), 6),
                    "dev_kstar_0.5to4": k_star_4,
                    "mean_regret_0.5to4": round(float(reg_4.mean()), 6),
                    "median_regret_0.5to4": round(float(np.median(reg_4)), 6),
                    "max_regret_0.5to4": round(float(reg_4.max()), 6),
                    "mean_case_span_2to8": round(float(flat_span_2_8.mean()), 6),
                    "mean_case_span_all": round(float(flat_span_all.mean()), 6),
                    "mean_curve_span_2to8": round(float(tst_mean[mask_2_8].max() - tst_mean[mask_2_8].min()), 6),
                }
            )

            # Plot individual curves, CI band, mean curve, dev k*
            col_main = "#087F8C" if bnm == "local_variance" else "#2457A7"
            for ci_idx in range(q_tst.shape[0]):
                ax.plot(kappas, q_tst[ci_idx], color=col_main, alpha=0.22, lw=0.9)
            ax.fill_between(kappas, ci_lo, ci_hi, color=col_main, alpha=0.20, label="Mean 95% Boot CI")
            ax.plot(kappas, tst_mean, "o-", color=col_main, lw=2.3, ms=4.5, label="Test Mean")
            ax.axvline(k_star_all, color="#D17A22", ls="--", lw=1.6, label=f"Dev $\\kappa^*_{{0..8}}={k_star_all:g}$")
            if abs(k_star_4 - k_star_all) > 1e-6:
                ax.axvline(k_star_4, color="#64748B", ls=":", lw=1.5, label=f"Dev $\\kappa^*_{{0.5..4}}={k_star_4:g}$")

            info = summary_rows[-1]
            txt = (
                f"Mean regret: {info['mean_regret_0to8']:.5f}\n"
                f"Median regret: {info['median_regret_0to8']:.5f}\n"
                f"Max regret: {info['max_regret_0to8']:.5f}\n"
                f"Span [2..8]: {info['mean_curve_span_2to8']:.5f}"
            )
            ax.text(
                0.97,
                0.06,
                txt,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
            )
            ax.set_title(f"{ds_titles[ds]} — {base_titles[bnm]}")
            ax.set_ylabel("$Q^{AB/F}$")
            ax.grid(alpha=0.25)
            ax.legend(loc="lower left", fontsize=8)
            if row_i == 1:
                ax.set_xlabel("Guided Filter Regularization Multiplier $\\kappa$")

    fig.suptitle("Task 2: $Q^{AB/F}$ vs. $\\kappa$ Curves (Individual Test Cases, Mean & 95% Band) + Dev-$\\kappa^*$ Regret", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_task2_q_vs_kappa.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_task2_q_vs_kappa.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    save_csv(OUT / "task2_regret_summary.csv", summary_rows)
    save_csv(OUT / "task2_regret_per_case.csv", per_case_rows)
    save_csv(OUT / "task2_curve_mean_ci.csv", curve_rows)
    return summary_rows, per_case_rows


def main() -> None:
    print("--- Building Task 1c Citation Map ---", flush=True)
    entries = build_citation_map()
    print(f"  Verified {len(entries)} citations.", flush=True)

    print("--- Running Task 2 (Q vs kappa curves + regret from cached sweeps) ---", flush=True)
    s_rows, _ = run_task2()
    for r in s_rows:
        print(
            f"  [{r['dataset']:7s} | {r['base_selector']:14s}] dev_k*(0..8)={r['dev_kstar_0to8']:g}: "
            f"mean_regret={r['mean_regret_0to8']:.5f}, med={r['median_regret_0to8']:.5f}, max={r['max_regret_0to8']:.5f} | "
            f"mean_curve_span[2..8]={r['mean_curve_span_2to8']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
