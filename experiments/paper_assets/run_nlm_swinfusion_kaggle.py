"""Kaggle/GPU runner: NLM (gated by N2_q25_tau0.015) + SwinFusion-Med baseline.

Evaluates the denoise-then-fuse deep baseline on external cohorts IXI (n=35)
and CT-MRI (n=35) using the exact frozen Phase 2 / Phase 3B noise seeds,
clean-gate NLM pre-filtering (N2_q25_tau0.015), official SwinFusion-Med
checkpoint & SHA verification, and subject-level paired statistics vs
A4-Soft-NewGate.

Usage on Kaggle T4 GPU (from GF-Ridge repo root):
    python experiments/paper_assets/run_nlm_swinfusion_kaggle.py \
        --data-root /kaggle/input/gf-ridge-data \
        --repos-root /kaggle/working/dl_repos \
        --allow-download
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
CLEAN_EXP_DIR = REPO_ROOT / "experiments" / "clean_gate_exp"
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, CLEAN_EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from noise_estimators import extract_features_with_estimator
from src.baselines.deep_learning import DEFAULT_REPO_SUBDIRS, SwinFusionMedAdapter
from src.baselines.denoise_then_fuse import nlm_filter
from src.evaluation.statistical_tests import apply_holm_correction, paired_stats
from src.fusion.gf_ridge import FusionPair

# Load noise_simulation directly to avoid importing nibabel via src.preprocessing.__init__
_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_EXTERNAL = _ns_mod.SEED_BASE_EXTERNAL
corrupt_modality = _ns_mod.corrupt_modality
get_external_noise_conditions = _ns_mod.get_external_noise_conditions

SWINFUSION_REPO_URL = "https://github.com/Linfeng-Tang/SwinFusion.git"
METRIC_COLS = ["qabf", "ssim", "ms_ssim", "vif", "nmi"]
GATE_TAU = 0.015
GATE_Q = 25.0


def nlm_denoise_gated_n2(img: np.ndarray, noise_est: float, tau: float = GATE_TAU) -> np.ndarray:
    """Apply Phase 3A blind NLM denoiser only if N2_q25 noise estimate exceeds tau."""
    h_eff = max(0.0, float(noise_est) - float(tau))
    if h_eff <= 0.0:
        return img
    denoised = nlm_filter(img, h_param=max(h_eff, 1e-3), patch=5, search=11)
    return np.clip(denoised, 0.0, 1.0)


def ensure_swinfusion_repo(repos_root: Path, allow_download: bool) -> Path:
    """Ensure official SwinFusion repository exists locally (clone if allow_download)."""
    repo_dir = repos_root / DEFAULT_REPO_SUBDIRS["SwinFusion_Med"]
    if repo_dir.exists():
        return repo_dir
    if not allow_download:
        raise FileNotFoundError(
            f"SwinFusion repo not found at {repo_dir}. Pass --allow-download to clone {SWINFUSION_REPO_URL}."
        )
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", SWINFUSION_REPO_URL, str(repo_dir)],
        check=True,
    )
    return repo_dir


def resolve_dataset_dir(data_root: Path, dataset_key: str) -> Path:
    """Resolve preprocessed external cohort folder across local and Kaggle layouts."""
    candidates = [
        data_root / "fuzzy_fusion_phase2" / "preprocessed" / dataset_key,
        data_root / "preprocessed" / dataset_key,
        data_root / dataset_key,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find preprocessed {dataset_key} directory under {data_root}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def evaluate_cohort(
    dataset_key: str,
    adapter: SwinFusionMedAdapter,
    data_root: Path,
    smoke: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run NLM (N2_q25_tau0.015) + SwinFusion-Med across all slices and noise conditions."""
    import torch

    use_cuda = str(getattr(adapter, "device_str", "cpu")).startswith("cuda") and torch.cuda.is_available()
    manifest_path = REPO_ROOT / "data" / "manifests" / f"{dataset_key}_manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["included"]
    if smoke:
        entries = entries[:2]

    ddir = resolve_dataset_dir(data_root, dataset_key)
    conditions = get_external_noise_conditions(dataset_key)
    ds_offset = 1_000_000 if dataset_key == "ct_mri" else 0
    modal_names = ("CT", "MRI") if dataset_key == "ct_mri" else ("T1", "T2")

    rows: list[dict[str, Any]] = []
    nlm_ms_list: list[float] = []
    swin_ms_list: list[float] = []
    total_ms_list: list[float] = []
    t0 = time.perf_counter()
    for idx, entry in enumerate(entries, start=1):
        case_id = entry["case_id"]
        uid = int(entry["uid"])
        pairs = np.load(ddir / f"{case_id}.npz", allow_pickle=False)["pairs"]

        for slice_idx in range(pairs.shape[0]):
            a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
            b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
            mcache = FastPairMetricCache(a, b)

            for cond_idx, cond in enumerate(conditions):
                seed = SEED_BASE_EXTERNAL + ds_offset + uid * 1000 + slice_idx * 50 + cond_idx
                rng = np.random.default_rng(seed)
                an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
                bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)

                # N2_q25 noise gate matching frozen A4-Soft-NewGate configuration
                t_a = time.perf_counter()
                f1_new, f2_new = extract_features_with_estimator(FusionPair(an, bn), "N2", q=GATE_Q)
                ad = nlm_denoise_gated_n2(an, f1_new[0], tau=GATE_TAU)
                bd = nlm_denoise_gated_n2(bn, f2_new[0], tau=GATE_TAU)
                t_b = time.perf_counter()

                if use_cuda:
                    torch.cuda.synchronize()
                t_c = time.perf_counter()
                fused = adapter.fuse_pair(ad, bd, dataset=dataset_key, modal_names=modal_names)
                if use_cuda:
                    torch.cuda.synchronize()
                t_d = time.perf_counter()

                nlm_ms = (t_b - t_a) * 1000.0
                swin_ms = (t_d - t_c) * 1000.0
                nlm_ms_list.append(nlm_ms)
                swin_ms_list.append(swin_ms)
                total_ms_list.append(nlm_ms + swin_ms)

                scores = mcache.eval_subset(fused, include_ms_ssim=True, include_nmi=True)

                rows.append(
                    {
                        "dataset": dataset_key,
                        "case_id": case_id,
                        "slice_index": slice_idx,
                        "condition": cond["name"],
                        "group": cond["group"],
                        "method": "NLM_SwinFusion_Med",
                        "gate_a_active": int(f1_new[0] > GATE_TAU),
                        "gate_b_active": int(f2_new[0] > GATE_TAU),
                        "nlm_ms": nlm_ms,
                        "swinfusion_ms": swin_ms,
                        **scores,
                    }
                )
        if idx % 5 == 0 or idx == len(entries):
            print(f"[{dataset_key}] {idx}/{len(entries)} subjects ({time.perf_counter() - t0:.1f}s)", flush=True)

    timing_info = {
        "dataset": dataset_key,
        "n_subjects": len(entries),
        "n_pairs": len(rows),
        "wall_total_sec": float(time.perf_counter() - t0),
        "nlm_gate_mean_ms": float(np.mean(nlm_ms_list)),
        "nlm_gate_median_ms": float(np.median(nlm_ms_list)),
        "swinfusion_gpu_mean_ms": float(np.mean(swin_ms_list)),
        "swinfusion_gpu_median_ms": float(np.median(swin_ms_list)),
        "combined_mean_ms": float(np.mean(total_ms_list)),
        "combined_median_ms": float(np.median(total_ms_list)),
    }
    return rows, timing_info


def run_paired_comparison(
    patient_overall: pd.DataFrame,
    patient_clean: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Compare NLM_SwinFusion_Med vs saved A4_Soft_NewGate subject scores if available."""
    a4_ov_path = REPO_ROOT / "results" / "clean_gate_exp" / "frozen_eval" / "patient_overall_scores.csv"
    a4_cl_path = REPO_ROOT / "results" / "clean_gate_exp" / "frozen_eval" / "patient_clean_scores.csv"
    if not (a4_ov_path.exists() and a4_cl_path.exists()):
        print("A4_Soft_NewGate reference CSVs not found; skipping paired Wilcoxon comparison.")
        return

    a4_ov = pd.read_csv(a4_ov_path)
    a4_ov = a4_ov[a4_ov.method == "A4_Soft_NewGate"]
    a4_cl = pd.read_csv(a4_cl_path)
    a4_cl = a4_cl[a4_cl.method == "A4_Soft_NewGate"]

    stat_rows: list[dict[str, Any]] = []
    for regime, ref_df, new_df in (
        ("overall", a4_ov, patient_overall),
        ("clean", a4_cl, patient_clean),
    ):
        for ds in ("ixi", "ct_mri"):
            sub_ref = ref_df[ref_df.dataset == ds]
            sub_new = new_df[new_df.dataset == ds]
            common = sorted(set(sub_ref.case_id) & set(sub_new.case_id))
            if len(common) < 2:
                continue
            fam_rows: list[dict[str, Any]] = []
            for m in METRIC_COLS:
                sa = {cid: float(sub_ref.loc[sub_ref.case_id == cid, m].iloc[0]) for cid in common}
                sb = {cid: float(sub_new.loc[sub_new.case_id == cid, m].iloc[0]) for cid in common}
                st = paired_stats(sa, sb, comparison_name="A4_Soft_NewGate_vs_NLM_SwinFusion_Med", n_boot=10000)
                st.update({"dataset": ds, "regime": regime, "metric": m})
                fam_rows.append(st)
            apply_holm_correction(fam_rows, p_key="wilcoxon_p", out_key="holm_p")
            stat_rows.extend(fam_rows)

    if stat_rows:
        df_stats = pd.DataFrame(stat_rows)
        df_stats.to_csv(out_dir / "paired_vs_a4_soft_newgate.csv", index=False)
        print(f"Saved paired comparison to {out_dir / 'paired_vs_a4_soft_newgate.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project",
        help="Root directory containing preprocessed IXI and CT-MRI .npz cohorts.",
    )
    parser.add_argument(
        "--repos-root",
        type=Path,
        default=REPO_ROOT / "third_party" / "dl_repos",
        help="Directory containing cloned official DL repositories (SwinFusion subdir).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional explicit path to SwinFusion medical checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "paper_assets" / "nlm_swinfusion",
        help="Output folder for subject scores and statistical comparisons.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Torch device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--allow-download", action="store_true", help="Clone SwinFusion and download weights if missing.")
    parser.add_argument("--no-verify-hash", action="store_true", help="Skip official Git blob SHA1 checkpoint check.")
    parser.add_argument("--smoke", action="store_true", help="Run 2 subjects per cohort for quick sanity check.")
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required to run SwinFusion-Med inference. Run this script on Kaggle T4 GPU (or a PyTorch GPU environment)."
        ) from exc

    print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | device={args.device}")
    repo_dir = ensure_swinfusion_repo(args.repos_root, allow_download=args.allow_download)

    adapter = SwinFusionMedAdapter()
    ckpt_info = adapter.load(
        repo_dir=repo_dir,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        allow_download=args.allow_download,
        verify_hash=not args.no_verify_hash,
    )
    print(f"Loaded SwinFusion-Med: {ckpt_info}")

    # GPU warmup before timed evaluation
    _dummy = np.zeros((256, 256), dtype=np.float32)
    for _ in range(3):
        _ = adapter.fuse_pair(_dummy, _dummy, dataset="ixi", modal_names=("T1", "T2"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    all_rows: list[dict[str, Any]] = []
    timing_per_cohort: list[dict[str, Any]] = []
    for ds_key in ("ixi", "ct_mri"):
        ds_rows, ds_timing = evaluate_cohort(ds_key, adapter, args.data_root, smoke=args.smoke)
        all_rows.extend(ds_rows)
        timing_per_cohort.append(ds_timing)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    timing_payload = {
        "device": gpu_name,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "per_cohort": timing_per_cohort,
    }
    (args.out_dir / "timing_summary.json").write_text(json.dumps(timing_payload, indent=2), encoding="utf-8")
    df_raw = pd.DataFrame(all_rows)
    df_cond = df_raw.groupby(["dataset", "case_id", "method", "group", "condition"], as_index=False)[METRIC_COLS].mean()
    df_overall = df_cond.groupby(["dataset", "case_id", "method"], as_index=False)[METRIC_COLS].mean()
    df_clean = (
        df_cond[df_cond.group == "clean"]
        .groupby(["dataset", "case_id", "method"], as_index=False)[METRIC_COLS]
        .mean()
    )

    df_raw.to_csv(args.out_dir / "slice_condition_scores.csv", index=False)
    df_overall.to_csv(args.out_dir / "patient_overall_scores.csv", index=False)
    df_clean.to_csv(args.out_dir / "patient_clean_scores.csv", index=False)

    summary_rows = []
    for regime, df_p in (("overall", df_overall), ("clean", df_clean)):
        g = df_p.groupby(["dataset", "method"], as_index=False)[METRIC_COLS].mean()
        g["regime"] = regime
        summary_rows.append(g)
    summary_df = pd.concat(summary_rows, ignore_index=True)
    summary_df.to_csv(args.out_dir / "summary_overall_and_clean.csv", index=False)
    print("\nSummary (NLM_q25_tau0.015 + SwinFusion-Med):")
    print(summary_df.to_string(index=False))

    run_paired_comparison(df_overall, df_clean, args.out_dir)


if __name__ == "__main__":
    main()
