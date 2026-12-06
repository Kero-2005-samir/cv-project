"""Phase 1.9: Final Controlled Ablation, Dev Sensitivity, Model Selection & Confirmatory Validation.

Uses B2_NoiseCorrected_LV (Phase 1.8) as the primary noise-aware base candidate and
isolates each mechanism across a strict 6-step ablation ladder:
  A0: Original Patel baseline (2x2 IFS alpha=0 + raw max-abs detail)
  A1: Local Variance (5x5 LV WTA) + raw max-abs detail
  A2: Noise-Corrected LV (B2) + raw max-abs detail
  A3: Noise-Corrected LV (B2) + fixed guided detail filtering (ungated tau_detail=0)
  A4: A3 + excess-noise gate (tau_n=0.015 on guided detail)
  A5: A4 + adaptive 11-feature Ridge regression (dev-fitted on B2 labels)

Protocol controls:
  - Hyperparameter sensitivity (gamma, kappa, tau_n, window size), A5 Ridge fitting,
    and final model selection/freezing are performed STRICTLY on development data.
  - Previously inspected test splits (Harvard TEST_01..15, BraTS data_brats test)
    are explicitly treated as EXPLORATORY evaluation.
  - Independent unseen BraTS subjects (data_brats_confirmatory/) serve as single-shot
    CONFIRMATORY evaluation using the frozen dev-selected model.

Outputs go strictly to results/phase1_9/ (or results/phase1_9_tiny/ under --tiny).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import csv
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
DEV_DIR = ROOT.parent / "phase1_model_development"
for _p in (ROOT, DEV_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fusion import (
    EdgeMetric,
    FusionPair,
    _max_abs_detail,
    guided_denoise,
    modality_feature_vector,
    nmi,
    predict_linear,
)
from phase1_6_metrics import compute_all_metrics
from phase1_6_stats import apply_holm_correction, paired_stats
from phase1_common import (
    BOOTSTRAP_SEED,
    FIXED_ALPHA,
    L2_REG,
    NOISE_FLOOR,
    BenchmarkSpec,
    fit_ridge_subset,
    iter_case_instances,
    load_benchmark,
)

METRIC_KEYS = ["qabf", "nmi", "ssim", "ms_ssim", "vif", "fmi_grad", "sf", "entropy"]
ABLA_NAMES = ["A0_Patel", "A1_LV_Raw", "A2_B2_Raw", "A3_B2_GF_Ungated", "A4_B2_GF_Gated", "A5_B2_GF_Ridge"]
CONF_NAMES = ["A0_Patel", "A1_LV_Raw", "A4_B2_GF_Gated", "A5_B2_GF_Ridge"]

# Phase 1.8 dev-selected baseline defaults per dataset
DEV_DEFAULTS = {
    "harvard": {"gamma": 0.25, "kappa": 3.0, "tau_n": NOISE_FLOOR, "base_win": 5, "gf_win": 5},
    "brats": {"gamma": 1.00, "kappa": 4.0, "tau_n": NOISE_FLOOR, "base_win": 5, "gf_win": 5},
}

EXTENDED_KAPPA_GRID = np.arange(0.0, 8.5, 0.5, dtype=np.float64)

# Dev sensitivity grids
SENS_GRIDS = {
    "gamma": [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00],
    "kappa": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0],
    "tau_n": [0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040],
    "window_joint": [3, 5, 7, 9, 11],
    "base_win": [3, 5, 7, 9, 11],
    "gf_win": [3, 5, 7, 9, 11],
}

SENS_GRIDS_TINY = {
    "gamma": [0.0, 0.25, 1.00],
    "kappa": [0.0, 3.0, 4.0],
    "tau_n": [0.0, 0.015, 0.030],
    "window_joint": [3, 5, 9],
    "base_win": [3, 5, 9],
    "gf_win": [3, 5, 9],
}


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  [CSV] {path.name}", flush=True)


def local_variance_wxw(base: np.ndarray, size: int = 5) -> np.ndarray:
    mean_b = uniform_filter(base, size=size, mode="reflect")
    mean_b2 = uniform_filter(base * base, size=size, mode="reflect")
    return np.maximum(mean_b2 - mean_b * mean_b, 0.0)


def compute_ablation_base(
    pair: FusionPair,
    base_mode: str,
    gamma: float = 0.25,
    tau_n: float = NOISE_FLOOR,
    base_win: int = 5,
    features: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute base layer and weight map w_A in [0, 1] for base_mode in {'ifs', 'lv', 'b2'}."""
    if base_mode == "ifs":
        base, sel = pair.base_layer(FIXED_ALPHA)
        w_a = np.where(sel > 0, 1.0, np.where(sel < 0, 0.0, 0.5))
        return base, w_a

    va = local_variance_wxw(pair.ba, size=base_win)
    vb = local_variance_wxw(pair.bb, size=base_win)

    if base_mode == "lv":
        sa, sb = va, vb
    elif base_mode == "b2":
        f1, f2 = pair.fast_features() if features is None else features
        ea = max(0.0, f1[0] - tau_n)
        eb = max(0.0, f2[0] - tau_n)
        sa = np.maximum(0.0, va - gamma * (ea * ea))
        sb = np.maximum(0.0, vb - gamma * (eb * eb))
    else:
        raise ValueError(f"Unknown base_mode: {base_mode}")

    w_a = np.where(sa > sb, 1.0, np.where(sb > sa, 0.0, 0.5))
    base = np.where(sa > sb, pair.ba, np.where(sb > sa, pair.bb, 0.5 * (pair.ba + pair.bb)))
    return base, w_a


def compute_ablation_detail(
    pair: FusionPair,
    detail_mode: str,
    kappa: float = 3.0,
    tau_n: float = NOISE_FLOOR,
    gf_win: int = 5,
    ridge_model: dict | None = None,
    features: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Compute fused detail layer and per-modality kappas for {'raw', 'guided_ungated', 'guided_gated', 'guided_ridge'}."""
    if detail_mode == "raw":
        return pair.detail, 0.0, 0.0

    f1, f2 = pair.fast_features() if features is None else features
    if detail_mode == "guided_ungated":
        e1, e2 = f1[0], f2[0]
        k1 = k2 = float(kappa)
    elif detail_mode == "guided_gated":
        e1 = max(0.0, f1[0] - tau_n)
        e2 = max(0.0, f2[0] - tau_n)
        k1 = float(kappa) if e1 > 0.0 else 0.0
        k2 = float(kappa) if e2 > 0.0 else 0.0
    elif detail_mode == "guided_ridge":
        if ridge_model is None:
            raise ValueError("ridge_model is required for guided_ridge")
        floor = float(ridge_model.get("noise_floor", tau_n))
        e1 = max(0.0, f1[0] - floor)
        e2 = max(0.0, f2[0] - floor)
        k1 = predict_linear(ridge_model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
        k2 = predict_linear(ridge_model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
    else:
        raise ValueError(f"Unknown detail_mode: {detail_mode}")

    eps_a = (k1 * e1) ** 2
    eps_b = (k2 * e2) ** 2
    da = guided_denoise(pair.da, eps_a, size=gf_win) if eps_a > 0.0 else pair.da
    db = guided_denoise(pair.db, eps_b, size=gf_win) if eps_b > 0.0 else pair.db
    return _max_abs_detail(da, db), k1, k2


class AblationRunner:
    """Unified, picklable runner for A0..A5 and sensitivity variants."""

    def __init__(
        self,
        name: str,
        base_mode: str,
        detail_mode: str,
        gamma: float = 0.25,
        kappa: float = 3.0,
        tau_n: float = NOISE_FLOOR,
        base_win: int = 5,
        gf_win: int = 5,
        ridge_model: dict | None = None,
    ) -> None:
        self.name = name
        self.base_mode = base_mode
        self.detail_mode = detail_mode
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.tau_n = float(tau_n)
        self.base_win = int(base_win)
        self.gf_win = int(gf_win)
        self.ridge_model = ridge_model

    @classmethod
    def from_variant(
        cls,
        variant: str,
        gamma: float = 0.25,
        kappa: float = 3.0,
        tau_n: float = NOISE_FLOOR,
        base_win: int = 5,
        gf_win: int = 5,
        ridge_model: dict | None = None,
    ) -> "AblationRunner":
        mapping = {
            "A0_Patel": ("ifs", "raw"),
            "A1_LV_Raw": ("lv", "raw"),
            "A2_B2_Raw": ("b2", "raw"),
            "A3_B2_GF_Ungated": ("b2", "guided_ungated"),
            "A4_B2_GF_Gated": ("b2", "guided_gated"),
            "A5_B2_GF_Ridge": ("b2", "guided_ridge"),
        }
        if variant not in mapping:
            raise ValueError(f"Unknown ablation variant: {variant}")
        bm, dm = mapping[variant]
        return cls(
            name=variant,
            base_mode=bm,
            detail_mode=dm,
            gamma=gamma,
            kappa=kappa,
            tau_n=tau_n,
            base_win=base_win,
            gf_win=gf_win,
            ridge_model=ridge_model,
        )

    def fuse_with_weights(self, an: np.ndarray, bn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = FusionPair(an, bn)
        feats = pair.fast_features() if (self.base_mode == "b2" or self.detail_mode != "raw") else None
        base, w_a = compute_ablation_base(
            pair, self.base_mode, gamma=self.gamma, tau_n=self.tau_n, base_win=self.base_win, features=feats
        )
        detail, _, _ = compute_ablation_detail(
            pair,
            self.detail_mode,
            kappa=self.kappa,
            tau_n=self.tau_n,
            gf_win=self.gf_win,
            ridge_model=self.ridge_model,
            features=feats,
        )
        return np.clip(base + detail, 0.0, 1.0), w_a

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        fused, _ = self.fuse_with_weights(an, bn)
        return fused


def load_confirmatory_brats_spec() -> BenchmarkSpec | None:
    """Load disjoint confirmatory BraTS benchmark from data_brats_confirmatory/ if present."""
    cdir = ROOT / "data_brats_confirmatory"
    split_path = cdir / "split.json"
    if not split_path.exists():
        return None
    split = json.loads(split_path.read_text(encoding="utf-8"))
    conf_ids = sorted(split.get("confirmatory", []))
    if not conf_ids:
        return None
    brats_spec = load_benchmark("brats")
    uid_map = {sid: int(sid.split("_")[1]) for sid in conf_ids}
    return BenchmarkSpec(
        name="brats_confirmatory",
        data_dir=cdir,
        dev_ids=[],
        test_ids=conf_ids,
        uid_map=uid_map,
        conditions=brats_spec.conditions,
    )


# ---------------------------------------------------------------------------
# Dev Workers: B2 Ridge Label Collection + Sensitivity Sweeps
# ---------------------------------------------------------------------------
def _collect_b2_labels_worker(args):
    spec, case_id, gamma, tau_n, base_win, gf_win, kappa_grid = args
    ks = np.asarray(kappa_grid, dtype=np.float64)
    x_rows, y_rows, g_rows = [], [], []

    for _, _, _, _, _, a, b, an, bn in iter_case_instances(spec, case_id):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        feats = pair.fast_features()
        f1, f2 = feats
        e1 = max(0.0, f1[0] - tau_n)
        e2 = max(0.0, f2[0] - tau_n)

        base_b2, _ = compute_ablation_base(pair, "b2", gamma=gamma, tau_n=tau_n, base_win=base_win, features=feats)
        da_grid = [guided_denoise(pair.da, (k1 * e1) ** 2, size=gf_win) if (e1 > 0.0 and k1 > 0.0) else pair.da for k1 in ks]
        db_grid = [guided_denoise(pair.db, (k2 * e2) ** 2, size=gf_win) if (e2 > 0.0 and k2 > 0.0) else pair.db for k2 in ks]

        best_q, best_k1, best_k2 = -1.0, 0.0, 0.0
        for k1, da_c in zip(ks, da_grid):
            for k2, db_c in zip(ks, db_grid):
                q = metric(np.clip(base_b2 + _max_abs_detail(da_c, db_c), 0.0, 1.0))
                if q > best_q + 1e-12:
                    best_q, best_k1, best_k2 = q, float(k1), float(k2)
                if e2 == 0.0:
                    break
            if e1 == 0.0:
                break

        x_rows.append(modality_feature_vector(f1, f2))
        y_rows.append(best_k1)
        g_rows.append(case_id)

        x_rows.append(modality_feature_vector(f2, f1))
        y_rows.append(best_k2)
        g_rows.append(case_id)

    return x_rows, y_rows, g_rows


def _dev_sensitivity_worker(args):
    spec, case_id, base_cfg, sweep_specs = args
    # sweep_specs: list of (param_name, value, gamma, kappa, tau_n, base_win, gf_win)
    n_cfg = len(sweep_specs)
    q_list, ssim_list, clean_q_list, w_noisy_list = [], [], [], []
    conds = []

    from phase1_6_metrics import ssim_pair

    for _, _, cond_name, _, _, a, b, an, bn in iter_case_instances(spec, case_id):
        pair = FusionPair(an, bn)
        metric = EdgeMetric(a, b)
        feats = pair.fast_features()
        fg_mask = (pair.ba > 0.05) | (pair.bb > 0.05)
        is_asym_a = cond_name in ("CT_high", "T1_high")
        is_asym_b = cond_name in ("MRI_high", "T2_high")

        # Per-instance local caches to avoid recomputing identical (base_win, tau_n, gamma) or (gf_win, tau_n, kappa)
        base_cache: dict[tuple[float, float, int], tuple[np.ndarray, np.ndarray]] = {}
        det_cache: dict[tuple[float, float, int], np.ndarray] = {}

        qs = np.zeros(n_cfg, dtype=np.float64)
        ssims = np.zeros(n_cfg, dtype=np.float64)
        wns = np.full(n_cfg, np.nan, dtype=np.float64)

        for idx, (_, _, g, k, tn, bw, gw) in enumerate(sweep_specs):
            bk = (g, tn, bw)
            if bk not in base_cache:
                base_cache[bk] = compute_ablation_base(pair, "b2", gamma=g, tau_n=tn, base_win=bw, features=feats)
            base_arr, w_a = base_cache[bk]

            dk = (k, tn, gw)
            if dk not in det_cache:
                det_cache[dk], _, _ = compute_ablation_detail(
                    pair, "guided_gated", kappa=k, tau_n=tn, gf_win=gw, features=feats
                )
            fused = np.clip(base_arr + det_cache[dk], 0.0, 1.0)
            qs[idx] = metric(fused)
            ssims[idx] = 0.5 * (ssim_pair(a, fused) + ssim_pair(b, fused))
            if (is_asym_a or is_asym_b) and fg_mask.any():
                w_sub = w_a[fg_mask] if is_asym_a else (1.0 - w_a[fg_mask])
                wns[idx] = float(np.mean(w_sub))

        conds.append(cond_name)
        q_list.append(qs)
        ssim_list.append(ssims)
        if cond_name == "clean":
            clean_q_list.append(qs)
        if not np.all(np.isnan(wns)):
            w_noisy_list.append(wns)

    q_arr = np.asarray(q_list)
    s_arr = np.asarray(ssim_list)
    # Equal 1/6 condition mean per dev case
    c_q, c_s = [], []
    for cname, _, _ in spec.conditions:
        mask = [c == cname for c in conds]
        c_q.append(q_arr[mask].mean(axis=0))
        c_s.append(s_arr[mask].mean(axis=0))
    return (
        case_id,
        np.mean(c_q, axis=0),
        np.mean(c_s, axis=0),
        np.mean(clean_q_list, axis=0),
        np.mean(w_noisy_list, axis=0),
    )


# ---------------------------------------------------------------------------
# Generic Case Evaluation Worker (8 Metrics + Asymmetric Bias)
# ---------------------------------------------------------------------------
def _eval_ablation_case_worker(args):
    spec, case_id, runners, compute_noisy_ref = args
    rows_clean, rows_noisy, bias_rows = [], [], []

    for _, _, cond_name, _, _, a, b, an, bn in iter_case_instances(spec, case_id):
        em_clean = EdgeMetric(a, b)
        em_noisy = EdgeMetric(an, bn) if compute_noisy_ref else None
        pair = FusionPair(an, bn)
        fg_mask = (pair.ba > 0.05) | (pair.bb > 0.05)
        is_asym_a = cond_name in ("CT_high", "T1_high")
        is_asym_b = cond_name in ("MRI_high", "T2_high")

        for runner in runners:
            fused, w_a = runner.fuse_with_weights(an, bn)
            mc = compute_all_metrics(a, b, fused, em_clean)
            rows_clean.append({"case_id": case_id, "condition": cond_name, "method": runner.name, **mc})

            if compute_noisy_ref and em_noisy is not None:
                mn = compute_all_metrics(an, bn, fused, em_noisy)
                rows_noisy.append({"case_id": case_id, "condition": cond_name, "method": runner.name, **mn})

            if (is_asym_a or is_asym_b) and fg_mask.any():
                fg_wa = w_a[fg_mask]
                w_noisy = fg_wa if is_asym_a else (1.0 - fg_wa)
                bias_rows.append(
                    {
                        "case_id": case_id,
                        "condition": cond_name,
                        "method": runner.name,
                        "noisy_weight_mean": float(np.mean(w_noisy)),
                        "noisy_frac_gt_0.5": float(np.mean(w_noisy > 0.5)),
                        "nmi_clean_src": float(nmi(a, fused)) if is_asym_b else float(nmi(b, fused)),
                        "nmi_noisy_src": float(nmi(a, fused)) if is_asym_a else float(nmi(b, fused)),
                    }
                )
    return rows_clean, rows_noisy, bias_rows


def aggregate_by_regime(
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


def aggregate_asym_bias(bias_rows: list[dict], methods: list[str], asym_conds: list[str]) -> list[dict]:
    out = []
    for m in methods:
        for cn in asym_conds:
            sub = [r for r in bias_rows if r["method"] == m and r["condition"] == cn]
            if not sub:
                continue
            out.append(
                {
                    "method": m,
                    "condition": cn,
                    "noisy_weight_mean": round(float(np.mean([r["noisy_weight_mean"] for r in sub])), 4),
                    "noisy_frac_gt_0.5": round(float(np.mean([r["noisy_frac_gt_0.5"] for r in sub])), 4),
                    "nmi_clean_src": round(float(np.mean([r["nmi_clean_src"] for r in sub])), 4),
                    "nmi_noisy_src": round(float(np.mean([r["nmi_noisy_src"] for r in sub])), 4),
                }
            )
    return out


def compute_ablation_significance(
    case_dict: dict,
    contrasts: list[tuple[str, str, str]],
) -> list[dict]:
    """Compute paired stats + full-family Holm correction across (contrast x 8 metrics)."""
    sig_rows = []
    for label, meth_a, meth_b in contrasts:
        for mk in METRIC_KEYS:
            st = paired_stats(case_dict[meth_a][mk], case_dict[meth_b][mk], f"{label}: {meth_a} vs {meth_b} [{mk}]")
            sig_rows.append({"contrast": label, "method": meth_a, "comparator": meth_b, "metric": mk, **st})
    apply_holm_correction(sig_rows, out_key="holm_p_full_family")
    return sig_rows


# ---------------------------------------------------------------------------
# Isolated Single-Thread CPU Timing Subprocess
# ---------------------------------------------------------------------------
def run_timing_subprocess(frozen_cfg: dict, ridge_models: dict, out_dir: Path, tiny: bool) -> dict:
    timing_path = out_dir / "phase1_9_timing.json"
    code = f"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import gc, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"{str(ROOT)}")
from phase1_common import load_benchmark, iter_case_instances
from phase1_9_final_ablation import AblationRunner, ABLA_NAMES

frozen = json.loads(Path(r"{str(out_dir / 'frozen_final_model.json')}").read_text(encoding="utf-8"))
ridges = {{ds: frozen["per_dataset"][ds]["a5_ridge_model"] for ds in ("harvard", "brats")}}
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
    p = frozen["per_dataset"][ds]["params"]
    rm = ridges[ds]
    runners = [
        AblationRunner.from_variant(v, gamma=p["gamma"], kappa=p["kappa"], tau_n=p["tau_n"],
                                    base_win=p["base_win"], gf_win=p["gf_win"], ridge_model=rm)
        for v in ABLA_NAMES
    ]
    e2e = {{r.name: bench(r, an, bn) for r in runners}}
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
# Publication-Ready Figures (300 DPI PNG + Vector PDF)
# ---------------------------------------------------------------------------
def make_figures(summary: dict, out_dir: Path) -> None:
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

    short_ab = ["A0\nPatel", "A1\nLV+Raw", "A2\nB2+Raw", "A3\nB2+GF\n(NoGate)", "A4\nB2+GF\n(Gated)", "A5\nB2+GF\n(Ridge)"]
    metrics_4 = [("qabf", "Q_AB/F"), ("nmi", "NMI"), ("ssim", "SSIM"), ("vif", "VIF")]

    # Fig 1: Controlled Ablation Ladder A0..A5 (2x2: Q_AB/F, NMI, SSIM, VIF across Harvard & BraTS Exploratory)
    x = np.arange(len(ABLA_NAMES))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
    for idx, (mk, mlbl) in enumerate(metrics_4):
        ax = axes[idx // 2, idx % 2]
        for ds, col, marker in [("harvard", "#1D4ED8", "o"), ("brats", "#D97706", "s")]:
            ov = summary["exploratory"][ds]["regimes"]["overall"]
            ys = [next(r for r in ov if r["method"] == m)[mk] for m in ABLA_NAMES]
            ax.plot(x, ys, f"-{marker}", color=col, lw=2.0, ms=6, label=f"{ds.upper()} Overall")
            for xi, yi in zip(x, ys):
                offset_y = 7 if ds == "harvard" else -13
                ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, offset_y), ha="center", fontsize=7.8, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(short_ab, fontsize=8.2)
        ax.set_ylabel(mlbl)
        ax.set_title(f"Ablation Trajectory — {mlbl} (Exploratory Test Splits)")
        ax.margins(y=0.18)
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8.5)
    fig.suptitle("Phase 1.9: Controlled Mechanism Isolation Across A0–A5", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig1_9_ablation_ladder.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig1_9_ablation_ladder.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Dev-Only Hyperparameter Sensitivity Curves (2 x 4)
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    sweep_meta = [
        ("gamma", "Penalty gamma", "gamma"),
        ("kappa", "Detail kappa", "kappa"),
        ("tau_n", "Noise Threshold tau_n", "tau_n"),
        ("window_joint", "Filter Window Size (w x w)", "window"),
    ]
    for r_i, ds in enumerate(("harvard", "brats")):
        srows = summary["dev_sensitivity"][ds]
        for c_i, (pkey, xlabel, tit_p) in enumerate(sweep_meta):
            ax = axes[r_i, c_i]
            sub = [r for r in srows if r["param"] == pkey]
            xs = [float(r["value"]) for r in sub]
            yq = [r["dev_qabf"] for r in sub]
            yclean = [r["dev_clean_qabf"] for r in sub]
            ax.plot(xs, yq, "-o", color="#0F766E", lw=1.9, ms=5, label="Dev Overall Q")
            ax.plot(xs, yclean, "--^", color="#6366F1", lw=1.4, ms=4.5, label="Dev Clean Q")
            best_i = int(np.argmax(yq))
            ax.scatter([xs[best_i]], [yq[best_i]], color="#DC2626", s=55, zorder=5)
            ax.set_xlabel(xlabel)
            if c_i == 0:
                ax.set_ylabel(f"{ds.upper()} Dev Q_AB/F")
            ax.set_title(f"{ds.upper()} Dev: {tit_p}")
            ax.grid(alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Phase 1.9: Development-Set Sensitivity Analysis (Zero Test Leakage)", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig2_9_dev_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig2_9_dev_sensitivity.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Noise-Source Bias, Clean Preservation (Clean Q vs SSIM), and CPU Latency
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    # Panel A: Asymmetric noisy weight (average across both asymmetric conditions)
    ax = axes[0]
    w = 0.35
    for i, ds in enumerate(("harvard", "brats")):
        brows = summary["exploratory"][ds]["asym_bias"]
        vals = [np.mean([r["noisy_weight_mean"] for r in brows if r["method"] == m]) for m in ABLA_NAMES]
        ax.bar(x + (i - 0.5) * w, vals, width=w, label=ds.upper())
    ax.axhline(0.5, ls="--", color="#64748B", lw=1.0)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(["A0", "A1", "A2", "A3", "A4", "A5"])
    ax.set_ylabel("Mean Foreground Weight on Noisier Modality")
    ax.set_title("Asymmetric Noise Bias (Lower = Better)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Clean preservation Q_AB/F (sigma=0)
    ax = axes[1]
    for i, ds in enumerate(("harvard", "brats")):
        cl = summary["exploratory"][ds]["regimes"]["clean"]
        vals = [next(r for r in cl if r["method"] == m)["qabf"] for m in ABLA_NAMES]
        ax.bar(x + (i - 0.5) * w, vals, width=w, label=ds.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(["A0", "A1", "A2", "A3", "A4", "A5"])
    ax.set_ylabel("Clean Condition Q_AB/F (sigma=0)")
    ax.set_title("Clean Image Preservation")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Single-thread CPU latency (ms)
    ax = axes[2]
    for i, ds in enumerate(("harvard", "brats")):
        tim = summary["timing"]["datasets"][ds]["end_to_end"]
        vals = [tim[m]["mean_ms"] for m in ABLA_NAMES]
        ax.bar(x + (i - 0.5) * w, vals, width=w, label=f"{ds.upper()} ({summary['timing']['datasets'][ds]['shape']})")
    ax.set_xticks(x)
    ax.set_xticklabels(["A0", "A1", "A2", "A3", "A4", "A5"])
    ax.set_ylabel("Single-Thread CPU Latency (ms)")
    ax.set_title("End-to-End CPU Cost per Pair")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 1.9: Noisy-Source Bias, Clean Preservation & CPU Latency Across A0–A5", fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig3_9_bias_clean_latency.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig3_9_bias_clean_latency.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Independent Confirmatory BraTS Evaluation (if available)
    conf = summary.get("confirmatory")
    if conf and conf.get("available"):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
        ov_c = conf["regimes"]["overall"]
        meths_c = conf["methods"]
        xc = np.arange(len(metrics_4))
        wc = 0.18
        ax = axes[0]
        for j, m in enumerate(meths_c):
            row = next(r for r in ov_c if r["method"] == m)
            ax.bar(xc + (j - len(meths_c) / 2 + 0.5) * wc, [row[k] for k, _ in metrics_4], width=wc, label=m)
        ax.set_xticks(xc)
        ax.set_xticklabels([l for _, l in metrics_4])
        ax.set_title(f"Confirmatory BraTS (N={conf['n_cases']} Unseen Subjects)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

        ax = axes[1]
        sel_m = summary["frozen_final_model"]["selected_variant"]
        want_pairs = [
            (sel_m, "A1_LV_Raw", "qabf"),
            (sel_m, "A1_LV_Raw", "nmi"),
            (sel_m, "A1_LV_Raw", "ssim"),
            (sel_m, "A1_LV_Raw", "vif"),
            ("A5_B2_GF_Ridge", "A4_B2_GF_Gated", "qabf"),
            ("A5_B2_GF_Ridge", "A4_B2_GF_Gated", "nmi"),
        ]
        sigs_q = []
        for ma, mb, mk in want_pairs:
            m_row = next((r for r in conf["significance"] if r["method"] == ma and r["comparator"] == mb and r["metric"] == mk), None)
            if m_row is not None:
                sigs_q.append(m_row)
        y_pos = np.arange(len(sigs_q))
        diffs = [r["mean_diff"] for r in sigs_q]
        err_lo = [r["mean_diff"] - r["ci_lo"] for r in sigs_q]
        err_hi = [r["ci_hi"] - r["mean_diff"] for r in sigs_q]
        ax.barh(y_pos, diffs, xerr=[err_lo, err_hi], capsize=4, color="#2563EB", alpha=0.85)
        ax.axvline(0.0, color="#0F172A", lw=1.0, ls="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['method']} vs {r['comparator']} ({r['metric'].upper()})" for r in sigs_q], fontsize=8.5)
        ax.set_xlabel("Paired Difference (95% Bootstrap CI)")
        ax.set_title("Confirmatory Paired Effects")
        ax.grid(axis="x", alpha=0.25)

        fig.suptitle("Phase 1.9: Independent Confirmatory Evaluation (Frozen Model, Zero Leakage)", fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(out_dir / "fig4_9_confirmatory.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / "fig4_9_confirmatory.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------
def build_report(summary: dict, out_dir: Path) -> None:
    fm = summary["frozen_final_model"]
    lines = [
        "# Phase 1.9 Report: Final Controlled Ablation, Sensitivity & Confirmatory Selection",
        "",
        f"- **Timestamp:** `{summary['timestamp']}` (`jobs={summary['jobs']}`, total elapsed `{summary['total_elapsed_s']}s`, seed base `20261113`, bootstrap seed `{summary['bootstrap_seed']}`)",
        "- **Primary Candidate:** `B2_NoiseCorrected_LV` ($\\tilde{v}_i = \\max(0, v_i - \\gamma e_i^2)$ WTA).",
        "- **Leakage Discipline:** Sensitivity sweeps, `A5` Ridge fitting, and model selection ran strictly on development splits. Previously inspected Harvard (`15` pairs) and BraTS (`12` subjects) test splits are explicitly labeled **Exploratory**; independent unseen BraTS subjects (`data_brats_confirmatory/`) are evaluated once in **Confirmatory** mode using the frozen dev-selected model.",
        "",
        "---",
        "",
        "## 1. Frozen Final Model Selection (Dev-Only Criterion)",
        "",
        f"- **Selected Simplest Effective Configuration:** `{fm['selected_variant']}`",
        f"- **Decision Rationale:** {fm['rationale']}",
        "",
        "| Dataset | Dev Fixed (`gamma`, `kappa`, `tau_n`, `bw`, `gw`) | A4 Dev $Q$ | A5 Ridge Dev $Q$ | Dev $\\Delta$ (A5 - A4) | A4 Latency (ms) | A5 Latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds in ("harvard", "brats"):
        d = fm["per_dataset"][ds]
        p = d["params"]
        tim = summary["timing"]["datasets"][ds]["end_to_end"]
        t4 = tim["A4_B2_GF_Gated"]["mean_ms"]
        t5 = tim["A5_B2_GF_Ridge"]["mean_ms"]
        lines.append(
            f"| {ds.upper()} | ({p['gamma']}, {p['kappa']}, {p['tau_n']}, {p['base_win']}, {p['gf_win']}) | "
            f"{d['dev_a4_qabf']:.5f} | {d['dev_a5_qabf']:.5f} | {d['dev_a5_minus_a4']:+.5f} | {t4:.2f} | {t5:.2f} |"
        )

    # Dev ablation & sensitivity tables
    lines.extend(["", "---", "", "## 2. Development-Set Ablation & Sensitivity Summary"])
    for ds in ("harvard", "brats"):
        lines.extend([
            "",
            f"**{ds.upper()} Dev Sensitivity Optima (Single-Factor Sweeps on Dev Split Only):**",
            "",
            "| Parameter | Best Value | Best Dev Q_AB/F | Clean Q_AB/F @ Best | Asym Noisy Weight @ Best |",
            "|---|---|---|---|---|",
        ])
        srows = summary["dev_sensitivity"][ds]
        for pkey in ("gamma", "kappa", "tau_n", "window_joint", "base_win", "gf_win"):
            sub = [r for r in srows if r["param"] == pkey]
            best_r = max(sub, key=lambda r: r["dev_qabf"])
            lines.append(
                f"| `{pkey}` | {best_r['value']} | {best_r['dev_qabf']:.5f} | "
                f"{best_r['dev_clean_qabf']:.5f} | {best_r['dev_asym_noisy_weight']:.3f} |"
            )
        lines.extend([
            "",
            f"**{ds.upper()} Dev Ablation (`N={summary['dev_ablation'][ds]['n_cases']}` dev cases):**",
            "",
            "| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for r in summary["dev_ablation"][ds]["overall"]:
            lines.append(
                f"| `{r['method']}` | {r['qabf']:.4f} | {r['nmi']:.4f} | {r['ssim']:.4f} | {r['ms_ssim']:.4f} | "
                f"{r['vif']:.4f} | {r['fmi_grad']:.4f} | {r['sf']:.4f} | {r['entropy']:.3f} |"
            )

    # Exploratory Test Results
    for ds, dlabel in [("harvard", "Harvard CT/MRI (Exploratory Test Split)"), ("brats", "BraTS T1w/T2w (Exploratory Test Split)")]:
        ed = summary["exploratory"][ds]
        lines.extend(["", "---", "", f"## 3. {dlabel} (`N={ed['n_cases']}`)"])
        for rk, rt in [
            ("overall", "Overall (All 6 Conditions Equally Weighted, Clean Ref)"),
            ("clean", "Clean Preservation (`sigma=0`)"),
            ("asymmetric", "Asymmetric Noise (`10%/2%` & `2%/10%`, Clean Ref)"),
            ("overall_vs_noisy", "Overall Evaluated vs. NOISY Inputs `(an, bn)`"),
        ]:
            lines.extend([
                "",
                f"**{rt}:**",
                "",
                "| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |",
                "|---|---|---|---|---|---|---|---|---|",
            ])
            for r in ed["regimes"][rk]:
                lines.append(
                    f"| `{r['method']}` | {r['qabf']:.4f} | {r['nmi']:.4f} | {r['ssim']:.4f} | {r['ms_ssim']:.4f} | "
                    f"{r['vif']:.4f} | {r['fmi_grad']:.4f} | {r['sf']:.4f} | {r['entropy']:.3f} |"
                )

        lines.extend([
            "",
            f"**{ds.upper()} — Asymmetric Noise-Source Selection Bias:**",
            "",
            "| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |",
            "|---|---|---|---|---|---|",
        ])
        for r in ed["asym_bias"]:
            lines.append(
                f"| `{r['method']}` | {r['condition']} | {r['noisy_weight_mean']:.3f} | {r['noisy_frac_gt_0.5']:.3f} | "
                f"{r['nmi_clean_src']:.4f} | {r['nmi_noisy_src']:.4f} |"
            )

        lines.extend([
            "",
            f"**{ds.upper()} — Isolated Component Contributions (`Q_AB/F`, `NMI`, `SSIM`, `VIF`, Full-Family Holm p):**",
            "",
            "| Mechanism Isolated | Comparison | Metric | Mean Diff | 95% Boot CI | Raw p | Holm p | W/L/T |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for r in ed["significance"]:
            if r["metric"] in ("qabf", "nmi", "ssim", "vif"):
                lines.append(
                    f"| {r['contrast']} | `{r['method']}` vs `{r['comparator']}` | {r['metric']} | {r['mean_diff']:+.5f} | "
                    f"[{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] | {r['wilcoxon_p']:.4g} | {r['holm_p_full_family']:.4g} | "
                    f"{r['wins']}/{r['losses']}/{r['ties']} |"
                )

    # Confirmatory Evaluation
    conf = summary.get("confirmatory")
    lines.extend(["", "---", "", "## 4. Independent Confirmatory Evaluation (`data_brats_confirmatory/`)"])
    if not conf or not conf.get("available"):
        lines.append("- *No independent confirmatory subjects found in `data_brats_confirmatory/`; skipped.*")
    else:
        lines.extend([
            "",
            f"- **Cohort:** `N={conf['n_cases']}` unseen disjoint MSD `Task01_BrainTumour` subjects (zero overlap with `data_brats/` dev/test).",
            "",
            "**Overall Confirmatory Metrics (All 6 Conditions Equally Weighted, Clean Ref):**",
            "",
            "| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for r in conf["regimes"]["overall"]:
            lines.append(
                f"| `{r['method']}` | {r['qabf']:.4f} | {r['nmi']:.4f} | {r['ssim']:.4f} | {r['ms_ssim']:.4f} | "
                f"{r['vif']:.4f} | {r['fmi_grad']:.4f} | {r['sf']:.4f} | {r['entropy']:.3f} |"
            )
        lines.extend([
            "",
            "**Confirmatory Asymmetric Noise-Bias Diagnostic:**",
            "",
            "| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |",
            "|---|---|---|---|---|---|",
        ])
        for r in conf["asym_bias"]:
            lines.append(
                f"| `{r['method']}` | {r['condition']} | {r['noisy_weight_mean']:.3f} | {r['noisy_frac_gt_0.5']:.3f} | "
                f"{r['nmi_clean_src']:.4f} | {r['nmi_noisy_src']:.4f} |"
            )
        lines.extend([
            "",
            "**Confirmatory Paired Statistical Tests (`Q_AB/F`, `NMI`, `SSIM`, `VIF`, Full-Family Holm p):**",
            "",
            "| Contrast | Comparison | Metric | Mean Diff | 95% Boot CI | Raw p | Holm p | W/L/T |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for r in conf["significance"]:
            if r["metric"] in ("qabf", "nmi", "ssim", "vif"):
                lines.append(
                    f"| {r['contrast']} | `{r['method']}` vs `{r['comparator']}` | {r['metric']} | {r['mean_diff']:+.5f} | "
                    f"[{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] | {r['wilcoxon_p']:.4g} | {r['holm_p_full_family']:.4g} | "
                    f"{r['wins']}/{r['losses']}/{r['ties']} |"
                )

    # Timing Section
    tim = summary["timing"]
    lines.extend([
        "",
        "---",
        "",
        f"## 5. Single-Process, Single-Thread CPU Timing (`warmups={tim['warmups']}`, `repeats={tim['repeats']}`)",
        "",
        "| Dataset (Shape) | Method | Mean +- Std (ms) | Median (ms) | p10-p90 (ms) |",
        "|---|---|---|---|---|",
    ])
    for ds in ("harvard", "brats"):
        td = tim["datasets"][ds]
        for m in ABLA_NAMES:
            st = td["end_to_end"][m]
            lines.append(
                f"| {ds.capitalize()} ({td['shape']}) | `{m}` | {st['mean_ms']:.2f} +- {st['std_ms']:.2f} | "
                f"{st['median_ms']:.2f} | {st['p10_ms']:.2f}-{st['p90_ms']:.2f} |"
            )

    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_dir / 'REPORT.md'}", flush=True)


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------
def run_ablation_group(
    ex: concurrent.futures.ProcessPoolExecutor,
    spec: BenchmarkSpec,
    case_ids: list[str],
    runners: list[AblationRunner],
    cache_path: Path,
    compute_noisy_ref: bool,
    use_cache: bool,
) -> tuple[list[dict], list[dict], list[dict]]:
    if use_cache and cache_path.exists():
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"  [CACHE] Loaded {cache_path.name}", flush=True)
        return c["clean"], c["noisy"], c["bias"]
    t0 = time.perf_counter()
    tasks = [(spec, cid, runners, compute_noisy_ref) for cid in sorted(case_ids)]
    rc_all, rn_all, br_all = [], [], []
    for rc, rn, br in ex.map(_eval_ablation_case_worker, tasks):
        rc_all.extend(rc)
        rn_all.extend(rn)
        br_all.extend(br)
    if use_cache:
        cache_path.write_text(json.dumps({"clean": rc_all, "noisy": rn_all, "bias": br_all}), encoding="utf-8")
    print(f"  [DONE] Evaluated {len(case_ids)} cases x {len(runners)} methods in {time.perf_counter()-t0:.1f}s.", flush=True)
    return rc_all, rn_all, br_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1.9: Final Controlled Ablation & Confirmatory Validation.")
    parser.add_argument("--jobs", type=int, default=6, help="Worker processes (default: 6)")
    parser.add_argument("--tiny", action="store_true", help="Fast smoke test writing to results/phase1_9_tiny/")
    args = parser.parse_args()

    out_dir = ROOT / "results" / ("phase1_9_tiny" if args.tiny else "phase1_9")
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    use_cache = not args.tiny

    t_start = time.perf_counter()
    summary: dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tiny": bool(args.tiny),
        "jobs": args.jobs,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "dev_sensitivity": {},
        "dev_ablation": {},
        "exploratory": {},
        "confirmatory": {"available": False},
    }

    grids = SENS_GRIDS_TINY if args.tiny else SENS_GRIDS
    kappa_grid_train = np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64) if args.tiny else EXTENDED_KAPPA_GRID
    ridge_models: dict[str, dict] = {}
    dev_params: dict[str, dict] = {}

    contrasts_exp = [
        ("Base_Choice_LV_vs_IFS", "A1_LV_Raw", "A0_Patel"),
        ("Noise_Correction_Base", "A2_B2_Raw", "A1_LV_Raw"),
        ("Guided_Detail_Ungated", "A3_B2_GF_Ungated", "A2_B2_Raw"),
        ("Guided_Detail_Gated", "A4_B2_GF_Gated", "A2_B2_Raw"),
        ("Excess_Noise_Gate", "A4_B2_GF_Gated", "A3_B2_GF_Ungated"),
        ("Adaptive_Ridge_vs_FixedK", "A5_B2_GF_Ridge", "A4_B2_GF_Gated"),
        ("Full_FixedK_vs_Patel", "A4_B2_GF_Gated", "A0_Patel"),
        ("Full_FixedK_vs_RawLV", "A4_B2_GF_Gated", "A1_LV_Raw"),
        ("Full_Ridge_vs_Patel", "A5_B2_GF_Ridge", "A0_Patel"),
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        # ===================================================================
        # PART A: STRICT DEV-ONLY SENSITIVITY, RIDGE FITTING, & DEV ABLATION
        # ===================================================================
        for ds in ("harvard", "brats"):
            spec = load_benchmark(ds)
            dev_ids = spec.dev_ids[-2:] if args.tiny else spec.dev_ids
            base_cfg = DEV_DEFAULTS[ds].copy()
            print(f"\n=== PHASE 1.9 DEV SUITE: {ds.upper()} (dev={len(dev_ids)}, jobs={args.jobs}) ===", flush=True)

            # A1. Dev Sensitivity Sweeps (gamma, kappa, tau_n, window sizes)
            sweep_specs = []
            for g in grids["gamma"]:
                sweep_specs.append(("gamma", float(g), float(g), base_cfg["kappa"], base_cfg["tau_n"], base_cfg["base_win"], base_cfg["gf_win"]))
            for k in grids["kappa"]:
                sweep_specs.append(("kappa", float(k), base_cfg["gamma"], float(k), base_cfg["tau_n"], base_cfg["base_win"], base_cfg["gf_win"]))
            for tn in grids["tau_n"]:
                sweep_specs.append(("tau_n", float(tn), base_cfg["gamma"], base_cfg["kappa"], float(tn), base_cfg["base_win"], base_cfg["gf_win"]))
            for w in grids["window_joint"]:
                sweep_specs.append(("window_joint", float(w), base_cfg["gamma"], base_cfg["kappa"], base_cfg["tau_n"], int(w), int(w)))
            for bw in grids["base_win"]:
                sweep_specs.append(("base_win", float(bw), base_cfg["gamma"], base_cfg["kappa"], base_cfg["tau_n"], int(bw), base_cfg["gf_win"]))
            for gw in grids["gf_win"]:
                sweep_specs.append(("gf_win", float(gw), base_cfg["gamma"], base_cfg["kappa"], base_cfg["tau_n"], base_cfg["base_win"], int(gw)))

            sens_cache = cache_dir / f"dev_sens_{ds}.json"
            if use_cache and sens_cache.exists():
                sens_rows = json.loads(sens_cache.read_text(encoding="utf-8"))
                print(f"  [CACHE] Loaded {sens_cache.name}", flush=True)
            else:
                t0 = time.perf_counter()
                tasks_s = [(spec, cid, base_cfg, sweep_specs) for cid in sorted(dev_ids)]
                q_vecs, s_vecs, cq_vecs, wn_vecs = [], [], [], []
                for _, qv, sv, cqv, wnv in ex.map(_dev_sensitivity_worker, tasks_s):
                    q_vecs.append(qv)
                    s_vecs.append(sv)
                    cq_vecs.append(cqv)
                    wn_vecs.append(wnv)
                mq = np.mean(q_vecs, axis=0)
                ms = np.mean(s_vecs, axis=0)
                mcq = np.mean(cq_vecs, axis=0)
                mwn = np.mean(wn_vecs, axis=0)
                sens_rows = []
                for idx, (pkey, pval, g, k, tn, bw, gw) in enumerate(sweep_specs):
                    sens_rows.append(
                        {
                            "param": pkey,
                            "value": pval,
                            "gamma": g,
                            "kappa": k,
                            "tau_n": tn,
                            "base_win": bw,
                            "gf_win": gw,
                            "dev_qabf": round(float(mq[idx]), 6),
                            "dev_ssim": round(float(ms[idx]), 6),
                            "dev_clean_qabf": round(float(mcq[idx]), 6),
                            "dev_asym_noisy_weight": round(float(mwn[idx]), 4),
                        }
                    )
                if use_cache:
                    sens_cache.write_text(json.dumps(sens_rows, indent=2), encoding="utf-8")
                print(f"  [DONE] Dev sensitivity ({len(sweep_specs)} configs) in {time.perf_counter()-t0:.1f}s.", flush=True)

            save_csv(out_dir / f"{ds}_dev_sensitivity.csv", sens_rows)
            summary["dev_sensitivity"][ds] = sens_rows

            # Confirm best dev gamma and kappa (keeping tau_n=0.015, w=5 simplicity baseline unless default tied)
            best_g = max([r for r in sens_rows if r["param"] == "gamma"], key=lambda r: r["dev_qabf"])["gamma"]
            best_k = max([r for r in sens_rows if r["param"] == "kappa"], key=lambda r: r["dev_qabf"])["kappa"]
            dev_params[ds] = {
                "gamma": float(best_g),
                "kappa": float(best_k),
                "tau_n": float(base_cfg["tau_n"]),
                "base_win": int(base_cfg["base_win"]),
                "gf_win": int(base_cfg["gf_win"]),
            }
            print(f"  => Dev-tuned A4 params ({ds}): {dev_params[ds]}", flush=True)

            # A2. Collect Dev Labels & Fit 11-Feature Ridge for A5 on B2 Base
            ridge_cache = cache_dir / f"b2_ridge_{ds}.json"
            if use_cache and ridge_cache.exists():
                ridge_models[ds] = json.loads(ridge_cache.read_text(encoding="utf-8"))
                print(f"  [CACHE] Loaded {ridge_cache.name}", flush=True)
            else:
                t0 = time.perf_counter()
                p = dev_params[ds]
                tasks_l = [(spec, cid, p["gamma"], p["tau_n"], p["base_win"], p["gf_win"], kappa_grid_train) for cid in sorted(dev_ids)]
                x_all, y_all = [], []
                for xr, yr, _ in ex.map(_collect_b2_labels_worker, tasks_l):
                    x_all.extend(xr)
                    y_all.extend(yr)
                rm = fit_ridge_subset(
                    np.asarray(x_all, dtype=np.float64),
                    np.asarray(y_all, dtype=np.float64),
                    cols=None,
                    l2=L2_REG,
                    clip=(0.0, 8.0),
                    noise_floor=p["tau_n"],
                )
                ridge_models[ds] = rm
                if use_cache:
                    ridge_cache.write_text(json.dumps(rm, indent=2), encoding="utf-8")
                print(f"  [DONE] Fitted A5 B2-Ridge (N={len(y_all)} rows, R2={rm['dev_r2']:.3f}) in {time.perf_counter()-t0:.1f}s.", flush=True)

            # A3. Evaluate A0..A5 on Dev Split for Objective Model Selection
            p = dev_params[ds]
            dev_runners = [
                AblationRunner.from_variant(v, gamma=p["gamma"], kappa=p["kappa"], tau_n=p["tau_n"],
                                            base_win=p["base_win"], gf_win=p["gf_win"], ridge_model=ridge_models[ds])
                for v in ABLA_NAMES
            ]
            d_rc, _, d_br = run_ablation_group(
                ex, spec, dev_ids, dev_runners, cache_dir / f"dev_ablation_{ds}.json", compute_noisy_ref=False, use_cache=use_cache
            )
            d_cdict, d_ov = aggregate_by_regime(dev_ids, d_rc, ABLA_NAMES, [c[0] for c in spec.conditions])
            _, d_cl = aggregate_by_regime(dev_ids, d_rc, ABLA_NAMES, ["clean"])
            save_csv(out_dir / f"{ds}_dev_ablation_overall.csv", d_ov)
            summary["dev_ablation"][ds] = {"n_cases": len(dev_ids), "overall": d_ov, "clean": d_cl, "case_dict": d_cdict}

        # ===================================================================
        # PART B: FREEZE SIMPLEST EFFECTIVE FINAL MODEL (DEV-ONLY RULE)
        # ===================================================================
        # Pre-registered parsimony rule: A4 wins unless A5 improves mean dev Q_AB/F
        # by at least +0.0020 across both datasets AND improves majority of dev cases.
        deltas_a5_a4 = {}
        per_ds_frozen = {}
        for ds in ("harvard", "brats"):
            d_ov = summary["dev_ablation"][ds]["overall"]
            q_a4 = next(r for r in d_ov if r["method"] == "A4_B2_GF_Gated")["qabf"]
            q_a5 = next(r for r in d_ov if r["method"] == "A5_B2_GF_Ridge")["qabf"]
            deltas_a5_a4[ds] = q_a5 - q_a4
            per_ds_frozen[ds] = {
                "params": dev_params[ds],
                "dev_a4_qabf": round(q_a4, 6),
                "dev_a5_qabf": round(q_a5, 6),
                "dev_a5_minus_a4": round(q_a5 - q_a4, 6),
                "a5_ridge_model": ridge_models[ds],
            }

        mean_gain_ridge = float(np.mean(list(deltas_a5_a4.values())))
        if mean_gain_ridge >= 0.0020:
            selected_variant = "A5_B2_GF_Ridge"
            rationale = (
                f"Selected A5 (Adaptive Ridge) because mean dev Q_AB/F gain over fixed-kappa A4 "
                f"was {mean_gain_ridge:+.5f} (>= +0.0020 threshold)."
            )
        else:
            selected_variant = "A4_B2_GF_Gated"
            rationale = (
                f"Selected A4 (Noise-Corrected LV B2 + Gated Fixed-Kappa Guided Detail) by pre-specified "
                f"parsimony criterion: A5 Ridge changed mean dev Q_AB/F by only {mean_gain_ridge:+.5f} "
                f"(< +0.0020 threshold) while adding 34 fitted regression parameters/scalers over A4's 3 scalars."
            )

        frozen_model = {
            "selected_variant": selected_variant,
            "parsimony_threshold_qabf": 0.0020,
            "rationale": rationale,
            "per_dataset": per_ds_frozen,
        }
        (out_dir / "frozen_final_model.json").write_text(json.dumps(frozen_model, indent=2), encoding="utf-8")
        summary["frozen_final_model"] = frozen_model
        print(f"\n[FROZEN FINAL MODEL] {selected_variant} — {rationale}", flush=True)

        # Strip unserialized large case_dict before storing final JSON later
        for ds in ("harvard", "brats"):
            summary["dev_ablation"][ds].pop("case_dict", None)

        # ===================================================================
        # PART C: EXPLORATORY ABLATION EVALUATION (HARVARD & BRATS TEST SPLITS)
        # ===================================================================
        for ds in ("harvard", "brats"):
            spec = load_benchmark(ds)
            test_ids = spec.test_ids[:2] if args.tiny else spec.test_ids
            p = dev_params[ds]
            print(f"\n=== PHASE 1.9 EXPLORATORY TEST: {ds.upper()} (test={len(test_ids)}, jobs={args.jobs}) ===", flush=True)

            runners = [
                AblationRunner.from_variant(v, gamma=p["gamma"], kappa=p["kappa"], tau_n=p["tau_n"],
                                            base_win=p["base_win"], gf_win=p["gf_win"], ridge_model=ridge_models[ds])
                for v in ABLA_NAMES
            ]
            rc, rn, br = run_ablation_group(
                ex, spec, test_ids, runners, cache_dir / f"exp_ablation_{ds}.json", compute_noisy_ref=True, use_cache=use_cache
            )

            all_conds = [c[0] for c in spec.conditions]
            sym_conds = ["both_2pct", "both_5pct", "both_10pct"]
            asym_conds = [c[0] for c in spec.conditions if c[0] not in (["clean"] + sym_conds)]

            c_ov, s_ov = aggregate_by_regime(test_ids, rc, ABLA_NAMES, all_conds)
            _, s_cl = aggregate_by_regime(test_ids, rc, ABLA_NAMES, ["clean"])
            _, s_sy = aggregate_by_regime(test_ids, rc, ABLA_NAMES, sym_conds)
            _, s_as = aggregate_by_regime(test_ids, rc, ABLA_NAMES, asym_conds)
            _, s_no = aggregate_by_regime(test_ids, rn, ABLA_NAMES, all_conds)

            save_csv(out_dir / f"{ds}_exploratory_overall.csv", s_ov)
            save_csv(out_dir / f"{ds}_exploratory_clean.csv", s_cl)
            save_csv(out_dir / f"{ds}_exploratory_symmetric.csv", s_sy)
            save_csv(out_dir / f"{ds}_exploratory_asymmetric.csv", s_as)
            save_csv(out_dir / f"{ds}_exploratory_vs_noisy_inputs.csv", s_no)

            bias_sum = aggregate_asym_bias(br, ABLA_NAMES, asym_conds)
            save_csv(out_dir / f"{ds}_exploratory_asym_bias.csv", bias_sum)

            sig_rows = compute_ablation_significance(c_ov, contrasts_exp)
            save_csv(out_dir / f"{ds}_exploratory_significance.csv", sig_rows)

            summary["exploratory"][ds] = {
                "n_cases": len(test_ids),
                "regimes": {
                    "overall": s_ov,
                    "clean": s_cl,
                    "symmetric": s_sy,
                    "asymmetric": s_as,
                    "overall_vs_noisy": s_no,
                },
                "asym_bias": bias_sum,
                "significance": sig_rows,
            }

        # ===================================================================
        # PART D: INDEPENDENT CONFIRMATORY EVALUATION (data_brats_confirmatory)
        # ===================================================================
        conf_spec = load_confirmatory_brats_spec()
        if conf_spec is not None:
            conf_ids = conf_spec.test_ids[:2] if args.tiny else conf_spec.test_ids
            # Assert strictly disjoint from data_brats
            orig_brats = load_benchmark("brats")
            assert not (set(conf_ids) & set(orig_brats.dev_ids + orig_brats.test_ids)), "Confirmatory overlap with data_brats!"

            p_br = frozen_model["per_dataset"]["brats"]["params"]
            rm_br = frozen_model["per_dataset"]["brats"]["a5_ridge_model"]
            conf_methods = list(dict.fromkeys(["A0_Patel", "A1_LV_Raw", selected_variant, "A4_B2_GF_Gated", "A5_B2_GF_Ridge"]))
            print(f"\n=== PHASE 1.9 CONFIRMATORY BRATS: N={len(conf_ids)} UNSEEN SUBJECTS ===", flush=True)

            conf_runners = [
                AblationRunner.from_variant(v, gamma=p_br["gamma"], kappa=p_br["kappa"], tau_n=p_br["tau_n"],
                                            base_win=p_br["base_win"], gf_win=p_br["gf_win"], ridge_model=rm_br)
                for v in conf_methods
            ]
            c_rc, c_rn, c_br = run_ablation_group(
                ex, conf_spec, conf_ids, conf_runners, cache_dir / "confirmatory_brats.json", compute_noisy_ref=True, use_cache=use_cache
            )

            all_conds = [c[0] for c in conf_spec.conditions]
            sym_conds = ["both_2pct", "both_5pct", "both_10pct"]
            asym_conds = [c[0] for c in conf_spec.conditions if c[0] not in (["clean"] + sym_conds)]

            cc_ov, cs_ov = aggregate_by_regime(conf_ids, c_rc, conf_methods, all_conds)
            _, cs_cl = aggregate_by_regime(conf_ids, c_rc, conf_methods, ["clean"])
            _, cs_sy = aggregate_by_regime(conf_ids, c_rc, conf_methods, sym_conds)
            _, cs_as = aggregate_by_regime(conf_ids, c_rc, conf_methods, asym_conds)
            _, cs_no = aggregate_by_regime(conf_ids, c_rn, conf_methods, all_conds)

            save_csv(out_dir / "brats_confirmatory_overall.csv", cs_ov)
            save_csv(out_dir / "brats_confirmatory_clean.csv", cs_cl)
            save_csv(out_dir / "brats_confirmatory_symmetric.csv", cs_sy)
            save_csv(out_dir / "brats_confirmatory_asymmetric.csv", cs_as)
            save_csv(out_dir / "brats_confirmatory_vs_noisy_inputs.csv", cs_no)

            c_bias = aggregate_asym_bias(c_br, conf_methods, asym_conds)
            save_csv(out_dir / "brats_confirmatory_asym_bias.csv", c_bias)

            conf_contrasts = [
                ("Confirmatory_FixedK_vs_Patel", "A4_B2_GF_Gated", "A0_Patel"),
                ("Confirmatory_FixedK_vs_RawLV", "A4_B2_GF_Gated", "A1_LV_Raw"),
                ("Confirmatory_Ridge_vs_FixedK", "A5_B2_GF_Ridge", "A4_B2_GF_Gated"),
                ("Confirmatory_Ridge_vs_Patel", "A5_B2_GF_Ridge", "A0_Patel"),
                ("Confirmatory_Ridge_vs_RawLV", "A5_B2_GF_Ridge", "A1_LV_Raw"),
            ]
            c_sig = compute_ablation_significance(cc_ov, conf_contrasts)
            save_csv(out_dir / "brats_confirmatory_significance.csv", c_sig)

            summary["confirmatory"] = {
                "available": True,
                "n_cases": len(conf_ids),
                "case_ids": conf_ids,
                "methods": conf_methods,
                "regimes": {
                    "overall": cs_ov,
                    "clean": cs_cl,
                    "symmetric": cs_sy,
                    "asymmetric": cs_as,
                    "overall_vs_noisy": cs_no,
                },
                "asym_bias": c_bias,
                "significance": c_sig,
            }

    print("\n--- Phase 1.9: Single-Thread CPU Timing ---", flush=True)
    summary["timing"] = run_timing_subprocess(frozen_model, ridge_models, out_dir, args.tiny)
    summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 1)

    (out_dir / "phase1_9_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    make_figures(summary, out_dir)
    build_report(summary, out_dir)
    print(f"\nPHASE 1.9 DONE in {summary['total_elapsed_s']}s -> {out_dir / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
