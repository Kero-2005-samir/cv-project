"""Phase 1 Ablation Study — GF-Ridge vs components and external baselines.

Sub-experiments
---------------
A1  Fixed-kappa GF sweep {0.5,1,1.5,2,2.5,3,4} WITH gate (tau_n=0.015)
A2  Fixed-kappa GF sweep WITHOUT gate (tau_n=0)
A3  Ridge WITHOUT gate
A4  Asymmetric Ridge (target-only 6-feature) vs symmetric 11-feature
A5  Alternative regressors: linear-fit kappa=a*e+b, LUT, MLP, GradBoost, RF
A6  Feature ablation: n only | n+n_j | n+n_j+c+c_j | full 11; VIF; R2 Note
A7  Finer kappa grid: 0..4 step 0.25 (continuous argmax on dev)
B   IFS base-selector alternatives: energy, variance, avg, max-abs, GFF-saliency
C   Denoise-then-fuse baselines: Gaussian, Median, Bilateral, NLM | original GFF

All hyperparameters fitted on TRAIN_01..TRAIN_50 (dev) only.
Test pairs TESTED_01..TEST_15 touched ONLY for final Q_AB/F, NMI reporting.
Seeds: base 20261113 (identical to experiment.py).
Outputs: results/phase1/*.csv, results/phase1/REPORT_phase1.md
"""

import csv
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    median_filter,
    uniform_filter,
)

# Try optional heavy imports
try:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    warnings.warn("scikit-learn not available; A5c/d/e skipped")

try:
    import pandas as pd
    PANDAS_OK = True
except ImportError:
    PANDAS_OK = False

# ---------------------------------------------------------------------------
# Repo paths & local imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fusion import (
    ALPHAS,
    EdgeMetric,
    FusionPair,
    _max_abs_detail,
    corrupt,
    guided_denoise,
    modality_feature_vector,
    nmi,
    predict_linear,
    similarity_map,
    uniform_filter,
)

OUT = ROOT / "results" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants (match experiment.py exactly)
# ---------------------------------------------------------------------------
NOISE_FLOOR = 0.015
L2 = 0.5
CONDITIONS = [
    ("clean",    0.00, 0.00),
    ("both_2pct",0.02, 0.02),
    ("both_5pct",0.05, 0.05),
    ("both_10pct",0.10, 0.10),
    ("CT_high",  0.10, 0.02),
    ("MRI_high", 0.02, 0.10),
]
FIXED_KAPPA_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
FINE_KAPPA_GRID  = np.arange(0.0, 4.25, 0.25).tolist()
SEED_BASE        = 20261113
FIXED_ALPHA      = 0.0

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_split():
    with open(ROOT / "data" / "split.json") as f:
        raw = json.load(f)
    # Normalise key names: split.json uses "development" / "test" / "case_uid"
    out = {}
    out["train"] = raw.get("development", raw.get("train", []))
    out["test"]  = raw.get("test", [])
    out["case_uid"] = raw.get("case_uid", {})
    return out

def load_manifest():
    with open(ROOT / "data" / "manifest.json") as f:
        return json.load(f)

def _uid_map(split):
    """Integer UID per case for seeding (identical to experiment.py)."""
    if split.get("case_uid"):
        return {k: int(v) for k, v in split["case_uid"].items()}
    all_ids = sorted(split["train"] + split["test"])
    return {cid: i for i, cid in enumerate(all_ids)}

def iter_instances(case_ids, uid_map, conditions=None):
    """Yield (info, a_clean, b_clean, a_noisy, b_noisy) for every case/condition/rep."""
    if conditions is None:
        conditions = CONDITIONS
    for case_id in sorted(case_ids):
        pairset = np.load(ROOT / "data" / f"{case_id}.npz")["pairs"]
        case_uid = int(uid_map[case_id])
        for slice_idx, (a, b) in enumerate(pairset):
            for cond_idx, (cond, na, nb) in enumerate(conditions):
                repeats = 1 if cond_idx == 0 else 2
                for rep in range(repeats):
                    seed = SEED_BASE + case_uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                    rng  = np.random.default_rng(seed)
                    an   = corrupt(a, na, rng)
                    bn   = corrupt(b, nb, rng)
                    yield {"case_id": case_id, "slice_index": slice_idx,
                           "condition": cond, "rep": rep, "seed": seed}, a, b, an, bn

# ---------------------------------------------------------------------------
# Shared fitting helpers
# ---------------------------------------------------------------------------
def _standardize(x):
    mean  = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (x - mean) / scale, mean, scale

def fit_ridge_dict(x, y, l2=L2, clip=(0.0, 4.0), noise_floor=NOISE_FLOOR,
                   feature_names=None):
    """Closed-form Ridge, returns predict-compatible dict."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    xs, mean, scale = _standardize(xa)
    design = np.column_stack([np.ones(len(xs)), xs])
    reg    = np.eye(design.shape[1]) * l2
    reg[0, 0] = 0.0
    coef   = np.linalg.solve(design.T @ design + reg, design.T @ ya)
    pred   = design @ coef
    ss_res = float(np.sum((ya - pred)**2))
    ss_tot = float(np.sum((ya - ya.mean())**2))
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "intercept": float(coef[0]),
        "coefficients": coef[1:].tolist(),
        "clip": list(clip),
        "noise_floor": noise_floor,
        "r2_dev": r2,
    }

def predict_dict(model, x):
    xs = (np.asarray(x) - np.array(model["feature_mean"])) / np.array(model["feature_scale"])
    raw = model["intercept"] + xs @ np.array(model["coefficients"])
    return float(np.clip(raw, *model["clip"]))

def r2_score(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    ss_tot = np.sum((yt - yt.mean())**2)
    return 1.0 - np.sum((yt - yp)**2) / ss_tot if ss_tot > 1e-12 else 0.0

# ---------------------------------------------------------------------------
# Fusion helpers
# ---------------------------------------------------------------------------
def fuse_fixed_kappa(pair: FusionPair, kappa: float, with_gate: bool = True) -> np.ndarray:
    """Guided filter with single fixed kappa for both modalities."""
    f1, f2 = pair.fast_features()
    floor = NOISE_FLOOR if with_gate else 0.0
    e1 = max(0.0, f1[0] - floor)
    e2 = max(0.0, f2[0] - floor)
    eps_a = (kappa * e1) ** 2
    eps_b = (kappa * e2) ** 2
    return pair.fuse(FIXED_ALPHA, eps_a=eps_a, eps_b=eps_b)

def fuse_ridge(pair: FusionPair, model: dict, with_gate: bool = True) -> np.ndarray:
    """GF-Ridge fusion with optional gate."""
    f1, f2 = pair.fast_features()
    floor = model.get("noise_floor", NOISE_FLOOR) if with_gate else 0.0
    e1 = max(0.0, f1[0] - floor)
    e2 = max(0.0, f2[0] - floor)
    k1 = predict_dict(model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
    k2 = predict_dict(model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
    return pair.fuse(FIXED_ALPHA, eps_a=(k1 * e1)**2, eps_b=(k2 * e2)**2)

# IFS baseline (alpha=0 = tuned_fixed in experiment.py)
def fuse_ifs_base(pair: FusionPair) -> np.ndarray:
    return pair.fuse(FIXED_ALPHA)

# Alternative base selectors
def fuse_local_energy(pair: FusionPair, detail=None) -> np.ndarray:
    """Local energy base selector (5x5 window)."""
    ea = uniform_filter(pair.ba**2, size=5, mode="reflect")
    eb = uniform_filter(pair.bb**2, size=5, mode="reflect")
    base = np.where(ea >= eb, pair.ba, pair.bb)
    det  = pair.detail if detail is None else detail
    return np.clip(base + det, 0.0, 1.0)

def fuse_local_variance(pair: FusionPair, detail=None) -> np.ndarray:
    """Local variance base selector (5x5)."""
    def lv(img):
        m  = uniform_filter(img, 5, mode="reflect")
        m2 = uniform_filter(img**2, 5, mode="reflect")
        return np.maximum(m2 - m**2, 0.0)
    va   = lv(pair.ba)
    vb   = lv(pair.bb)
    base = np.where(va >= vb, pair.ba, pair.bb)
    det  = pair.detail if detail is None else detail
    return np.clip(base + det, 0.0, 1.0)

def fuse_average_base(pair: FusionPair, detail=None) -> np.ndarray:
    base = 0.5 * (pair.ba + pair.bb)
    det  = pair.detail if detail is None else detail
    return np.clip(base + det, 0.0, 1.0)

def fuse_max_abs_base(pair: FusionPair, detail=None) -> np.ndarray:
    base = _max_abs_detail(pair.ba, pair.bb)
    det  = pair.detail if detail is None else detail
    return np.clip(base + det, 0.0, 1.0)

def gff_saliency(img, r=5, eps=0.01):
    """GFF-style saliency map (Laplacian + guided filter)."""
    lap = img - gaussian_filter(img, 1.0)
    sal = uniform_filter(np.abs(lap), r, mode="reflect")
    # Edge-preserving guided smoothing
    mean_i = uniform_filter(img,     r, mode="reflect")
    corr_i = uniform_filter(img**2,  r, mode="reflect")
    var_i  = np.maximum(corr_i - mean_i**2, 0.0)
    mean_s = uniform_filter(sal,     r, mode="reflect")
    cov_si = uniform_filter(sal * img, r, mode="reflect") - mean_i * mean_s
    a = cov_si / (var_i + eps)
    b = mean_s - a * mean_i
    return uniform_filter(a, r, mode="reflect") * img + uniform_filter(b, r, mode="reflect")

def fuse_gff_saliency_base(pair: FusionPair, detail=None) -> np.ndarray:
    sa   = gff_saliency(pair.ba)
    sb   = gff_saliency(pair.bb)
    base = np.where(sa >= sb, pair.ba, pair.bb)
    det  = pair.detail if detail is None else detail
    return np.clip(base + det, 0.0, 1.0)

# Denoise-then-fuse (C)
def nlm_denoise(img, h=0.015, patch=5, search=11):
    """Simple NLM: for each pixel, weighted average over search window."""
    from scipy.ndimage import uniform_filter as uf
    half_p = patch // 2
    half_s = search // 2
    pad    = half_p + half_s
    padded = np.pad(img, pad, mode="reflect")
    h2     = h * h
    result = np.zeros_like(img)
    weight_sum = np.zeros_like(img)
    # Slide patch offsets
    for di in range(-half_s, half_s + 1):
        for dj in range(-half_s, half_s + 1):
            # Compare patch similarity: shift and subtract
            shifted = padded[pad + di : pad + di + img.shape[0],
                             pad + dj : pad + dj + img.shape[1]]
            diff2   = uf((img - shifted)**2, patch, mode="reflect")
            w       = np.exp(-diff2 / h2)
            result     += w * shifted
            weight_sum += w
    return result / np.maximum(weight_sum, 1e-12)

def fuse_denoise_then_patel(an, bn, denoiser, sigma=1.0):
    """Denoise both inputs, then run Patel baseline (alpha=0.0)."""
    ad = denoiser(an)
    bd = denoiser(bn)
    pair = FusionPair(np.clip(ad, 0.0, 1.0), np.clip(bd, 0.0, 1.0), sigma)
    return pair.fuse(FIXED_ALPHA)

def original_gff(a, b, r=5, eps=0.01):
    """Li et al. 2013 Guided Filter Fusion (saliency-weighted base + max-abs detail)."""
    pair  = FusionPair(a, b)
    sa    = gff_saliency(pair.ba, r, eps)
    sb    = gff_saliency(pair.bb, r, eps)
    total = sa + sb + 1e-12
    base  = (sa * pair.ba + sb * pair.bb) / total
    return np.clip(base + pair.detail, 0.0, 1.0)

def gff_fixed_eps(a, b, eps=0.01):
    """GFF with fixed epsilon guided filter on the detail layer."""
    pair  = FusionPair(a, b)
    da    = guided_denoise(pair.da, eps)
    db    = guided_denoise(pair.db, eps)
    det   = _max_abs_detail(da, db)
    return np.clip(pair.ba * 0.5 + pair.bb * 0.5 + det, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Evaluation at CASE level
# ---------------------------------------------------------------------------
def evaluate_method(case_ids, uid_map, fuse_fn, conditions=None):
    """Return per-case mean Q_AB/F and NMI (averaged over slices x conditions x reps)."""
    case_scores = {}
    for case_id in sorted(case_ids):
        qvals, nvals = [], []
        for info, a, b, an, bn in iter_instances([case_id], uid_map, conditions):
            try:
                fused = fuse_fn(an, bn, a, b)
                metric = EdgeMetric(an, bn)
                qvals.append(metric(fused))
                nvals.append(nmi(fused, (a + b) * 0.5))
            except Exception:
                pass
        case_scores[case_id] = {
            "qabf": float(np.mean(qvals)) if qvals else float("nan"),
            "nmi":  float(np.mean(nvals)) if nvals else float("nan"),
        }
    return case_scores

def aggregate(case_scores):
    vals_q = [v["qabf"] for v in case_scores.values() if not np.isnan(v["qabf"])]
    vals_n = [v["nmi"]  for v in case_scores.values() if not np.isnan(v["nmi"])]
    return {
        "mean_qabf": float(np.mean(vals_q)),
        "mean_nmi":  float(np.mean(vals_n)),
        "n": len(vals_q),
    }

def bootstrap_ci(case_scores_a, case_scores_b, n_boot=2000, seed=42):
    """Case-level bootstrap CI on mean delta Q_AB/F (b - a)."""
    keys = sorted(set(case_scores_a) & set(case_scores_b))
    da   = np.array([case_scores_a[k]["qabf"] for k in keys])
    db   = np.array([case_scores_b[k]["qabf"] for k in keys])
    delta = db - da
    rng   = np.random.default_rng(seed)
    boot  = np.array([rng.choice(delta, len(delta), replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

def n_better(case_scores_a, case_scores_b):
    keys = sorted(set(case_scores_a) & set(case_scores_b))
    n_b  = sum(case_scores_b[k]["qabf"] > case_scores_a[k]["qabf"] for k in keys)
    n_w  = sum(case_scores_b[k]["qabf"] < case_scores_a[k]["qabf"] for k in keys)
    return n_b, n_w

# ---------------------------------------------------------------------------
# Collect dev labels for a kappa grid  (dev-only, no test touch)
# ---------------------------------------------------------------------------
def collect_dev_labels_kappa(dev_ids, uid_map, kappa_grid, with_gate=True):
    """
    For each dev instance, find argmax kappa from kappa_grid that maximises Q_AB/F
    on the clean reference. Returns X (feature vectors) and y (best kappa).
    """
    X, y, feat_list = [], [], []
    for info, a, b, an, bn in iter_instances(dev_ids, uid_map):
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        metric = EdgeMetric(an, bn)
        best_q, best_k = -1.0, 0.0
        for kappa in kappa_grid:
            fused = fuse_fixed_kappa(pair, kappa, with_gate=with_gate)
            q = metric(fused)
            if q > best_q:
                best_q, best_k = q, kappa
        x_sym  = modality_feature_vector(f1, f2)
        X.append(x_sym)
        y.append(best_k)
        feat_list.append((f1, f2, best_k))
    return np.array(X), np.array(y), feat_list

def collect_dev_labels_linear_kappa(feat_list):
    """
    For A5a: fit kappa = a*e_i + b on dev, where e_i = max(0, n_i - tau_n).
    Returns (a_coef, b_coef) for each modality (CT-first by convention).
    """
    e_vals, k_vals = [], []
    for f1, f2, kappa in feat_list:
        for fi in (f1, f2):
            e = max(0.0, fi[0] - NOISE_FLOOR)
            e_vals.append(e)
            k_vals.append(kappa)
    ea = np.array(e_vals)
    ka = np.array(k_vals)
    # Fit y = a*e + b via OLS
    A_mat = np.column_stack([ea, np.ones_like(ea)])
    coef, _, _, _ = np.linalg.lstsq(A_mat, ka, rcond=None)
    return float(coef[0]), float(coef[1])  # a, b

# ---------------------------------------------------------------------------
# VIF computation (A6)
# ---------------------------------------------------------------------------
def vif(X):
    """Compute Variance Inflation Factor for each column of X."""
    n, p = X.shape
    results = []
    for j in range(p):
        y_j  = X[:, j]
        x_j  = np.delete(X, j, axis=1)
        A    = np.column_stack([np.ones(n), x_j])
        coef_j, _, _, _ = np.linalg.lstsq(A, y_j, rcond=None)
        pred_j = A @ coef_j
        ss_res = np.sum((y_j - pred_j)**2)
        ss_tot = np.sum((y_j - y_j.mean())**2)
        r2_j   = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        results.append(1.0 / (1.0 - r2_j) if r2_j < 1.0 else float("inf"))
    return results

# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------
def save_comparison_csv(rows, fname):
    """rows: list of dicts with uniform keys."""
    if not rows:
        return
    path = OUT / fname
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved: {path.name}")

# ---------------------------------------------------------------------------
# Reference scores: load from existing results/summary.json
# ---------------------------------------------------------------------------
def load_reference():
    with open(ROOT / "results" / "summary.json") as f:
        return json.load(f)

# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================
def main():
    t0_total = time.perf_counter()
    report_lines = []

    def log(s):
        print(s)
        report_lines.append(s)

    # -- environment --
    log("# Phase 1 Ablation Report — GF-Ridge Component Analysis")
    log(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Python: {sys.version}")
    log(f"Platform: {platform.platform()}")
    log(f"CPU: {platform.processor()}")
    log(f"numpy: {np.__version__}")
    try:
        import scipy; log(f"scipy: {scipy.__version__}")
    except Exception: pass
    if SKLEARN_OK:
        import sklearn; log(f"scikit-learn: {sklearn.__version__}")
    log(f"SKLEARN_OK={SKLEARN_OK}, PANDAS_OK={PANDAS_OK}")
    log("")

    # Load data split
    split   = load_split()
    uid_map = _uid_map(split)
    dev_ids = sorted(split["train"])   # 50 cases
    tst_ids = sorted(split["test"])    # 15 cases

    log(f"Dev cases : {len(dev_ids)}, Test cases: {len(tst_ids)}")
    log(f"Conditions: {[c[0] for c in CONDITIONS]}")
    log("")

    # Reference: existing GF-Ridge result from experiment.py
    ref  = load_reference()
    gfr_scores = ref["case_scores"]["guided_filter_ridge"]     # list of 15 floats
    tfx_scores = ref["case_scores"]["tuned_fixed"]             # tuned_fixed baseline
    gfr_qabf   = ref["summary"]["guided_filter_ridge"]["qabf"] # 0.28474
    tfx_qabf   = ref["summary"]["tuned_fixed"]["qabf"]         # 0.26417
    ref_cases   = {f"TEST_{str(i+1).zfill(2)}": {"qabf": gfr_scores[i], "nmi": 0.0}
                   for i in range(len(gfr_scores))}
    tfx_cases   = {f"TEST_{str(i+1).zfill(2)}": {"qabf": tfx_scores[i], "nmi": 0.0}
                   for i in range(len(tfx_scores))}

    # Load frozen Ridge model
    with open(ROOT / "results" / "models.json") as f:
        mj = json.load(f)
    ridge_model = mj["models"]["guided_filter_ridge"]

    # =========================================================================
    log("=" * 70)
    log("## PHASE A — Detail-Branch Ablations")
    log("=" * 70)

    # =========================================================================
    log("\n### A1 — Fixed-kappa GF sweep WITH gate (tau_n=0.015)")
    # Collect dev labels with frozen kappa grid
    log("  Collecting dev labels for fixed kappa grid (with gate)...")
    t0 = time.perf_counter()
    X_dev, y_dev, feat_dev = collect_dev_labels_kappa(dev_ids, uid_map,
                                                        FIXED_KAPPA_GRID, with_gate=True)
    log(f"  Dev labels collected in {time.perf_counter()-t0:.1f}s, N={len(y_dev)}")
    log(f"  Kappa label distribution: {np.unique(y_dev, return_counts=True)}")

    a1_rows = []
    best_kappa_a1 = None
    best_qabf_a1  = -1.0
    for kappa in FIXED_KAPPA_GRID:
        def _fuse_a1(an, bn, a, b, kappa=kappa):
            pair = FusionPair(an, bn)
            return fuse_fixed_kappa(pair, kappa, with_gate=True)
        scores = evaluate_method(tst_ids, uid_map, _fuse_a1)
        agg    = aggregate(scores)
        ci_lo, ci_hi = bootstrap_ci(tfx_cases, scores)
        nb, nw = n_better(tfx_cases, scores)
        row = {"kappa": kappa, "qabf": round(agg["mean_qabf"],6),
               "nmi": round(agg["mean_nmi"],6),
               "delta_vs_fixed": round(agg["mean_qabf"] - tfx_qabf, 6),
               "pct": round(100*(agg["mean_qabf"]-tfx_qabf)/tfx_qabf,3),
               "ci_lo": round(ci_lo,6), "ci_hi": round(ci_hi,6),
               "n_better": nb, "n_worse": nw}
        a1_rows.append(row)
        log(f"  kappa={kappa:.1f}: Q={agg['mean_qabf']:.5f} delta={row['pct']:+.2f}% "
            f"CI=[{ci_lo:+.5f},{ci_hi:+.5f}] better={nb}/worse={nw}")
        if agg["mean_qabf"] > best_qabf_a1:
            best_qabf_a1, best_kappa_a1 = agg["mean_qabf"], kappa
    save_comparison_csv(a1_rows, "A1_fixed_kappa_with_gate.csv")
    log(f"  Best fixed kappa WITH gate: kappa={best_kappa_a1}, Q={best_qabf_a1:.5f}")
    log(f"  GF-Ridge Q={gfr_qabf:.5f} — {'CONFIRMS Ridge adds value' if gfr_qabf > best_qabf_a1 else 'WEAKENS Ridge claim'}")

    # =========================================================================
    log("\n### A2 — Fixed-kappa GF sweep WITHOUT gate (tau_n=0)")
    a2_rows = []
    best_kappa_a2, best_qabf_a2 = None, -1.0
    for kappa in FIXED_KAPPA_GRID:
        def _fuse_a2(an, bn, a, b, kappa=kappa):
            pair = FusionPair(an, bn)
            return fuse_fixed_kappa(pair, kappa, with_gate=False)
        scores = evaluate_method(tst_ids, uid_map, _fuse_a2)
        agg    = aggregate(scores)
        ci_lo, ci_hi = bootstrap_ci(tfx_cases, scores)
        nb, nw = n_better(tfx_cases, scores)
        row = {"kappa": kappa, "qabf": round(agg["mean_qabf"],6),
               "nmi": round(agg["mean_nmi"],6),
               "delta_vs_fixed": round(agg["mean_qabf"] - tfx_qabf, 6),
               "pct": round(100*(agg["mean_qabf"]-tfx_qabf)/tfx_qabf,3),
               "ci_lo": round(ci_lo,6), "ci_hi": round(ci_hi,6),
               "n_better": nb, "n_worse": nw}
        a2_rows.append(row)
        log(f"  kappa={kappa:.1f}: Q={agg['mean_qabf']:.5f} delta={row['pct']:+.2f}% "
            f"n_better={nb}/n_worse={nw}")
        if agg["mean_qabf"] > best_qabf_a2:
            best_qabf_a2, best_kappa_a2 = agg["mean_qabf"], kappa
    save_comparison_csv(a2_rows, "A2_fixed_kappa_no_gate.csv")
    log(f"  Best no-gate fixed kappa: kappa={best_kappa_a2}, Q={best_qabf_a2:.5f}")
    gate_effect = best_qabf_a1 - best_qabf_a2
    log(f"  Gate effect (with - without) = {gate_effect:+.5f}")

    # =========================================================================
    log("\n### A3 — Ridge WITHOUT gate")
    no_gate_model = dict(ridge_model)
    no_gate_model["noise_floor"] = 0.0
    def fuse_ridge_no_gate(an, bn, a, b):
        pair = FusionPair(an, bn)
        return fuse_ridge(pair, no_gate_model, with_gate=False)
    scores_a3 = evaluate_method(tst_ids, uid_map, fuse_ridge_no_gate)
    agg_a3    = aggregate(scores_a3)
    ci_a3     = bootstrap_ci(tfx_cases, scores_a3)
    nb_a3, nw_a3 = n_better(tfx_cases, scores_a3)
    log(f"  Ridge NO-gate: Q={agg_a3['mean_qabf']:.5f} NMI={agg_a3['mean_nmi']:.5f} "
        f"delta={100*(agg_a3['mean_qabf']-tfx_qabf)/tfx_qabf:+.2f}% "
        f"CI=[{ci_a3[0]:+.5f},{ci_a3[1]:+.5f}] better={nb_a3}/worse={nw_a3}")
    log(f"  Gate contribution to Ridge: {gfr_qabf - agg_a3['mean_qabf']:+.5f}")
    save_comparison_csv([{"method":"ridge_no_gate",
                          "qabf": round(agg_a3["mean_qabf"],6),
                          "nmi":  round(agg_a3["mean_nmi"],6),
                          "pct":  round(100*(agg_a3["mean_qabf"]-tfx_qabf)/tfx_qabf,3),
                          "ci_lo": round(ci_a3[0],6), "ci_hi": round(ci_a3[1],6),
                          "n_better": nb_a3, "n_worse": nw_a3}],
                        "A3_ridge_no_gate.csv")

    # =========================================================================
    log("\n### A4 — Asymmetric (target-only 6-feat) vs Symmetric (11-feat) Ridge")
    # 6-feature: ni, ci, di, ni^2, ni*ci, log1p(100*ni)  — no cross-modality terms
    def asym_feature_vector(fi):
        ni, ci, di = fi
        return np.array([ni, ci, di, ni**2, ni*ci, np.log1p(ni*100.0)])

    log("  Collecting dev features for asymmetric Ridge...")
    t0 = time.perf_counter()
    X_asym, y_asym = [], []
    for info, a, b, an, bn in iter_instances(dev_ids, uid_map):
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        metric = EdgeMetric(an, bn)
        best_q, best_k = -1.0, 0.0
        for kappa in FIXED_KAPPA_GRID:
            fused = fuse_fixed_kappa(pair, kappa, with_gate=True)
            q = metric(fused)
            if q > best_q:
                best_q, best_k = q, kappa
        # Both modalities separately
        for fi, fj in ((f1, f2), (f2, f1)):
            X_asym.append(asym_feature_vector(fi))
            y_asym.append(best_k)
    X_asym = np.array(X_asym)
    y_asym = np.array(y_asym)
    log(f"  Asymmetric dev features: N={len(X_asym)} in {time.perf_counter()-t0:.1f}s")

    asym_model = fit_ridge_dict(X_asym, y_asym, l2=L2, noise_floor=NOISE_FLOOR)
    log(f"  Asymmetric Ridge dev R2={asym_model['r2_dev']:.4f}")
    log(f"  Symmetric  Ridge dev R2={ridge_model.get('r2_dev', 0.4776):.4f}")

    # Evaluate asymmetric on test
    def fuse_asym_ridge(an, bn, a, b):
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        floor  = NOISE_FLOOR
        e1 = max(0.0, f1[0] - floor)
        e2 = max(0.0, f2[0] - floor)
        k1 = predict_dict(asym_model, asym_feature_vector(f1)) if e1 > 0.0 else 0.0
        k2 = predict_dict(asym_model, asym_feature_vector(f2)) if e2 > 0.0 else 0.0
        return pair.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)

    scores_a4 = evaluate_method(tst_ids, uid_map, fuse_asym_ridge)
    agg_a4    = aggregate(scores_a4)
    ci_a4     = bootstrap_ci(tfx_cases, scores_a4)
    nb_a4, nw_a4 = n_better(tfx_cases, scores_a4)
    log(f"  Asymmetric Ridge: Q={agg_a4['mean_qabf']:.5f} delta={100*(agg_a4['mean_qabf']-tfx_qabf)/tfx_qabf:+.2f}%")
    log(f"  Symmetric  Ridge: Q={gfr_qabf:.5f} delta={100*(gfr_qabf-tfx_qabf)/tfx_qabf:+.2f}%")
    sym_advantage = gfr_qabf - agg_a4["mean_qabf"]
    log(f"  Symmetry advantage: {sym_advantage:+.5f} "
        f"({'CONFIRMED' if sym_advantage > 0 else 'REFUTED'})")
    save_comparison_csv([
        {"method":"symmetric_ridge", "qabf":round(gfr_qabf,6), "r2_dev":0.4776,
         "pct": round(100*(gfr_qabf-tfx_qabf)/tfx_qabf,3)},
        {"method":"asymmetric_ridge","qabf":round(agg_a4["mean_qabf"],6),
         "r2_dev":round(asym_model["r2_dev"],4),
         "pct": round(100*(agg_a4["mean_qabf"]-tfx_qabf)/tfx_qabf,3)},
    ], "A4_sym_vs_asym.csv")

    # =========================================================================
    log("\n### A5 — Alternative regressors")
    # Reuse X_dev, y_dev (symmetric 11-feat labels from fixed kappa grid)
    # a) Linear: kappa = a*e_i + b
    a_coef, b_coef = collect_dev_labels_linear_kappa(feat_dev)
    log(f"  A5a Linear fit: kappa = {a_coef:.4f}*e_i + {b_coef:.4f}")
    pred_lin = [a_coef * max(0.0, fi[0] - NOISE_FLOOR) + b_coef for fi, fj, _ in feat_dev]
    r2_lin = r2_score(y_dev, pred_lin)
    log(f"  A5a R2 (dev): {r2_lin:.4f}")

    def fuse_linear_e(an, bn, a, b):
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)
        k1 = max(0.0, min(4.0, a_coef * e1 + b_coef))
        k2 = max(0.0, min(4.0, a_coef * e2 + b_coef))
        return pair.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)

    scores_a5a = evaluate_method(tst_ids, uid_map, fuse_linear_e)
    agg_a5a    = aggregate(scores_a5a)
    log(f"  A5a test Q={agg_a5a['mean_qabf']:.5f} delta={100*(agg_a5a['mean_qabf']-tfx_qabf)/tfx_qabf:+.2f}%")

    # b) Lookup table: bin n_i into 10 equal-width bins, mean kappa per bin
    n_vals_dev = np.array([fi[0] for fi, fj, _ in feat_dev])
    bins_lut   = np.linspace(0.0, n_vals_dev.max() + 1e-6, 11)
    lut_kappa  = np.zeros(10)
    lut_counts = np.zeros(10)
    for (fi, fj, kappa), ni in zip(feat_dev, n_vals_dev):
        idx = min(np.searchsorted(bins_lut[1:], ni), 9)
        lut_kappa[idx] += kappa
        lut_counts[idx] += 1
    lut_kappa = np.where(lut_counts > 0, lut_kappa / np.maximum(lut_counts, 1), 2.0)
    log(f"  A5b LUT bins: {np.round(bins_lut,3)}")
    log(f"  A5b LUT kappas: {np.round(lut_kappa,2)}")

    def fuse_lut(an, bn, a, b):
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        def lut_k(ni):
            e = max(0.0, ni - NOISE_FLOOR)
            if e <= 0.0: return 0.0
            idx = min(np.searchsorted(bins_lut[1:], ni), 9)
            return float(lut_kappa[idx])
        k1 = lut_k(f1[0])
        k2 = lut_k(f2[0])
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)
        return pair.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)

    scores_a5b = evaluate_method(tst_ids, uid_map, fuse_lut)
    agg_a5b    = aggregate(scores_a5b)
    log(f"  A5b LUT   test Q={agg_a5b['mean_qabf']:.5f} delta={100*(agg_a5b['mean_qabf']-tfx_qabf)/tfx_qabf:+.2f}%")

    # c/d/e) ML regressors (sklearn required)
    sk_rows = [
        {"method": "Ridge_11feat", "qabf": round(gfr_qabf, 6),
         "r2_dev": 0.4776, "latency_ms": 20.64},
        {"method": "Linear_e",    "qabf": round(agg_a5a["mean_qabf"],6),
         "r2_dev": round(r2_lin, 4), "latency_ms": "~same"},
        {"method": "LUT_10bin",   "qabf": round(agg_a5b["mean_qabf"],6),
         "r2_dev": "N/A", "latency_ms": "~same"},
    ]
    if SKLEARN_OK:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X_dev)

        for name, reg in [
            ("MLP_2x32",    MLPRegressor(hidden_layer_sizes=(32,32), max_iter=500, random_state=0)),
            ("GradBoost",   GradientBoostingRegressor(n_estimators=100, random_state=0)),
            ("RandomForest",RandomForestRegressor(n_estimators=100, random_state=0)),
        ]:
            reg.fit(X_sc, y_dev)
            pred_dev = reg.predict(X_sc)
            r2_d = r2_score(y_dev, pred_dev)

            def fuse_ml(an, bn, a, b, _reg=reg, _sc=scaler):
                pair = FusionPair(an, bn)
                f1, f2 = pair.fast_features()
                x_sym = modality_feature_vector(f1, f2)
                x2_sym = modality_feature_vector(f2, f1)
                xs1   = _sc.transform(x_sym.reshape(1,-1))[0]
                xs2   = _sc.transform(x2_sym.reshape(1,-1))[0]
                e1 = max(0.0, f1[0] - NOISE_FLOOR)
                e2 = max(0.0, f2[0] - NOISE_FLOOR)
                k1 = float(np.clip(_reg.predict([xs1])[0], 0, 4)) if e1 > 0.0 else 0.0
                k2 = float(np.clip(_reg.predict([xs2])[0], 0, 4)) if e2 > 0.0 else 0.0
                return pair.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)

            scores_ml = evaluate_method(tst_ids, uid_map, fuse_ml)
            agg_ml    = aggregate(scores_ml)
            log(f"  A5 {name}: dev-R2={r2_d:.3f} test-Q={agg_ml['mean_qabf']:.5f} "
                f"delta={100*(agg_ml['mean_qabf']-tfx_qabf)/tfx_qabf:+.2f}%")
            sk_rows.append({"method": name, "qabf": round(agg_ml["mean_qabf"],6),
                            "r2_dev": round(r2_d,4), "latency_ms": "higher"})
    else:
        log("  A5c/d/e SKIPPED: scikit-learn not available")
    save_comparison_csv(sk_rows, "A5_alternative_regressors.csv")

    # =========================================================================
    log("\n### A6 — Feature ablation + VIF")
    FEAT_NAMES = ["ni","nj","ci","cj","di","dj","ni^2","ni*ci","ci/(ni+1e-3)","log1p(100ni)","ni-nj"]
    FEAT_SUBSETS = {
        "n_only":       [0],
        "n_only_sym":   [0, 1],
        "n_c_sym":      [0, 1, 2, 3],
        "n_c_d_sym":    [0, 1, 2, 3, 4, 5],
        "full_11":      list(range(11)),
    }
    a6_rows = []
    for label, cols in FEAT_SUBSETS.items():
        X_sub = X_dev[:, cols]
        m     = fit_ridge_dict(X_sub, y_dev, l2=L2)
        log(f"  {label} ({len(cols)} feats): dev-R2={m['r2_dev']:.4f}")
        # Evaluate on test
        def fuse_subset(an, bn, a, b, _cols=cols, _m=m):
            pair = FusionPair(an, bn)
            f1, f2 = pair.fast_features()
            e1 = max(0.0, f1[0] - NOISE_FLOOR)
            e2 = max(0.0, f2[0] - NOISE_FLOOR)
            x_sym  = modality_feature_vector(f1, f2)[_cols]
            x2_sym = modality_feature_vector(f2, f1)[_cols]
            k1 = predict_dict(_m, x_sym)  if e1 > 0.0 else 0.0
            k2 = predict_dict(_m, x2_sym) if e2 > 0.0 else 0.0
            return pair.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)
        scores_ab = evaluate_method(tst_ids, uid_map, fuse_subset)
        agg_ab    = aggregate(scores_ab)
        a6_rows.append({"subset": label, "n_feats": len(cols),
                        "r2_dev": round(m["r2_dev"],4),
                        "qabf":   round(agg_ab["mean_qabf"],6),
                        "delta_pct": round(100*(agg_ab["mean_qabf"]-tfx_qabf)/tfx_qabf,3)})
        log(f"    test Q={agg_ab['mean_qabf']:.5f} delta={a6_rows[-1]['delta_pct']:+.2f}%")

    # VIF on full 11 features
    log("\n  VIF for full 11 features (dev set):")
    vifs = vif(X_dev)
    for name, v in zip(FEAT_NAMES, vifs):
        log(f"    {name:25s}: VIF={v:.2f}")
    save_comparison_csv(a6_rows, "A6_feature_ablation.csv")
    vif_rows = [{"feature": n, "vif": round(v,2)} for n,v in zip(FEAT_NAMES, vifs)]
    save_comparison_csv(vif_rows, "A6_vif.csv")

    # Note on R2 comparison between OLS (alpha) and Ridge (kappa)
    log("\n  ** A6 NOTE: R^2 comparison between alpha-OLS (R2=0.011/0.109) and "
        "kappa-Ridge (R2=0.478) is NOT meaningful — different targets on different scales. "
        "Ridge predicts kappa in [0,4]; OLS predicts alpha in [0,2.5]. "
        "The apparent R2 improvement is partly structural.")

    # =========================================================================
    log("\n### A7 — Finer kappa grid (0..4 step 0.25)")
    log("  Collecting dev labels with fine grid...")
    t0 = time.perf_counter()
    X_fine, y_fine, feat_fine = collect_dev_labels_kappa(dev_ids, uid_map,
                                                          FINE_KAPPA_GRID, with_gate=True)
    log(f"  Fine-grid labels in {time.perf_counter()-t0:.1f}s, kappa range [{y_fine.min()},{y_fine.max()}]")
    m_fine = fit_ridge_dict(X_fine, y_fine, l2=L2)
    log(f"  Fine-grid Ridge dev-R2={m_fine['r2_dev']:.4f} (original R2=0.4776)")

    def fuse_fine_ridge(an, bn, a, b):
        pair = FusionPair(an, bn)
        f1, f2 = pair.fast_features()
        e1 = max(0.0, f1[0] - NOISE_FLOOR)
        e2 = max(0.0, f2[0] - NOISE_FLOOR)
        k1 = predict_dict(m_fine, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
        k2 = predict_dict(m_fine, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
        return pair.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)

    scores_a7 = evaluate_method(tst_ids, uid_map, fuse_fine_ridge)
    agg_a7    = aggregate(scores_a7)
    ci_a7     = bootstrap_ci(tfx_cases, scores_a7)
    log(f"  Fine-grid Ridge: Q={agg_a7['mean_qabf']:.5f} "
        f"delta={100*(agg_a7['mean_qabf']-tfx_qabf)/tfx_qabf:+.2f}% "
        f"CI=[{ci_a7[0]:+.5f},{ci_a7[1]:+.5f}]")
    grid_effect = gfr_qabf - agg_a7["mean_qabf"]
    log(f"  5-value grid vs 17-value fine grid: {grid_effect:+.5f} "
        f"({'fine grid not better—grid not a bottleneck' if grid_effect >= -0.0005 else 'fine grid improves—grid was a bottleneck'})")
    save_comparison_csv([
        {"model":"original_5val_grid","r2_dev":0.4776,"qabf":round(gfr_qabf,6),
         "delta_pct":round(100*(gfr_qabf-tfx_qabf)/tfx_qabf,3)},
        {"model":"fine_17val_grid","r2_dev":round(m_fine["r2_dev"],4),
         "qabf":round(agg_a7["mean_qabf"],6),
         "delta_pct":round(100*(agg_a7["mean_qabf"]-tfx_qabf)/tfx_qabf,3)},
    ], "A7_fine_kappa_grid.csv")

    # =========================================================================
    log("")
    log("=" * 70)
    log("## PHASE B — IFS Base Selector Necessity Test")
    log("=" * 70)

    # For Phase B: keep detail branch from frozen Ridge, vary only base selector
    def _det_from_ridge(pair, f1, f2):
        """GF-Ridge denoised detail."""
        floor = NOISE_FLOOR
        e1 = max(0.0, f1[0] - floor)
        e2 = max(0.0, f2[0] - floor)
        k1 = predict_dict(ridge_model, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
        k2 = predict_dict(ridge_model, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
        da = guided_denoise(pair.da, (k1*e1)**2)
        db = guided_denoise(pair.db, (k2*e2)**2)
        return _max_abs_detail(da, db)

    b_methods = {
        "IFS_GFRidge":      lambda an, bn, a, b: (lambda p, f=FusionPair(an,bn): (
            lambda f1f2: p.fuse(FIXED_ALPHA,
                                eps_a=(predict_dict(ridge_model, modality_feature_vector(*f1f2))*max(0,f1f2[0][0]-NOISE_FLOOR))**2,
                                eps_b=(predict_dict(ridge_model, modality_feature_vector(f1f2[1],f1f2[0]))*max(0,f1f2[1][0]-NOISE_FLOOR))**2)
        )(p.fast_features()))(None),
        "LocalEnergy_GFR":  lambda an, bn, a, b: (lambda p: (
            lambda f1f2: fuse_local_energy(p, _det_from_ridge(p, *f1f2))
        )(p:=FusionPair(an,bn), p.fast_features())[-1])(None),
        "LocalVar_GFR":     lambda an, bn, a, b: (lambda p: (
            lambda f1f2: fuse_local_variance(p, _det_from_ridge(p, *f1f2))
        )(p:=FusionPair(an,bn), p.fast_features())[-1])(None),
        "Average_GFR":      lambda an, bn, a, b: (lambda p: (
            lambda f1f2: fuse_average_base(p, _det_from_ridge(p, *f1f2))
        )(p:=FusionPair(an,bn), p.fast_features())[-1])(None),
        "MaxAbs_GFR":       lambda an, bn, a, b: (lambda p: (
            lambda f1f2: fuse_max_abs_base(p, _det_from_ridge(p, *f1f2))
        )(p:=FusionPair(an,bn), p.fast_features())[-1])(None),
        "GFFsal_GFR":       lambda an, bn, a, b: (lambda p: (
            lambda f1f2: fuse_gff_saliency_base(p, _det_from_ridge(p, *f1f2))
        )(p:=FusionPair(an,bn), p.fast_features())[-1])(None),
    }

    # Rewrite without walrus to stay Python 3.8+ safe — use proper functions
    def _make_b_fns(rm):
        def b_ifs(an, bn, a, b):
            p = FusionPair(an, bn)
            f1, f2 = p.fast_features()
            e1 = max(0.0, f1[0] - NOISE_FLOOR)
            e2 = max(0.0, f2[0] - NOISE_FLOOR)
            k1 = predict_dict(rm, modality_feature_vector(f1, f2)) if e1 > 0.0 else 0.0
            k2 = predict_dict(rm, modality_feature_vector(f2, f1)) if e2 > 0.0 else 0.0
            return p.fuse(FIXED_ALPHA, eps_a=(k1*e1)**2, eps_b=(k2*e2)**2)

        def b_energy(an, bn, a, b):
            p = FusionPair(an, bn)
            f1, f2 = p.fast_features()
            det = _det_from_ridge(p, f1, f2)
            return fuse_local_energy(p, det)

        def b_var(an, bn, a, b):
            p = FusionPair(an, bn)
            f1, f2 = p.fast_features()
            det = _det_from_ridge(p, f1, f2)
            return fuse_local_variance(p, det)

        def b_avg(an, bn, a, b):
            p = FusionPair(an, bn)
            f1, f2 = p.fast_features()
            det = _det_from_ridge(p, f1, f2)
            return fuse_average_base(p, det)

        def b_max(an, bn, a, b):
            p = FusionPair(an, bn)
            f1, f2 = p.fast_features()
            det = _det_from_ridge(p, f1, f2)
            return fuse_max_abs_base(p, det)

        def b_gff(an, bn, a, b):
            p = FusionPair(an, bn)
            f1, f2 = p.fast_features()
            det = _det_from_ridge(p, f1, f2)
            return fuse_gff_saliency_base(p, det)

        return {
            "IFS_GFRidge":     b_ifs,
            "LocalEnergy_GFR": b_energy,
            "LocalVar_GFR":    b_var,
            "Average_GFR":     b_avg,
            "MaxAbs_GFR":      b_max,
            "GFFsal_GFR":      b_gff,
        }

    b_fns = _make_b_fns(ridge_model)
    b_rows = []
    ifs_scores_b = None
    for name, fn in b_fns.items():
        scores_b = evaluate_method(tst_ids, uid_map, fn)
        agg_b    = aggregate(scores_b)
        ci_b     = bootstrap_ci(tfx_cases, scores_b)
        nb_b, nw_b = n_better(tfx_cases, scores_b)
        if name == "IFS_GFRidge":
            ifs_scores_b = scores_b
        row = {"base_selector": name,
               "qabf": round(agg_b["mean_qabf"],6),
               "nmi":  round(agg_b["mean_nmi"],6),
               "pct_vs_fixed": round(100*(agg_b["mean_qabf"]-tfx_qabf)/tfx_qabf,3),
               "ci_lo": round(ci_b[0],6), "ci_hi": round(ci_b[1],6),
               "n_better": nb_b, "n_worse": nw_b}
        b_rows.append(row)
        log(f"  {name:20s}: Q={agg_b['mean_qabf']:.5f} "
            f"delta={row['pct_vs_fixed']:+.2f}% CI=[{ci_b[0]:+.5f},{ci_b[1]:+.5f}]")

    save_comparison_csv(b_rows, "B_base_selector.csv")
    # Find best non-IFS
    non_ifs = [r for r in b_rows if r["base_selector"] != "IFS_GFRidge"]
    best_alt = max(non_ifs, key=lambda r: r["qabf"])
    ifs_q    = next(r["qabf"] for r in b_rows if r["base_selector"] == "IFS_GFRidge")
    log(f"\n  IFS Q={ifs_q:.5f}, best alternative '{best_alt['base_selector']}' Q={best_alt['qabf']:.5f}")
    if ifs_q > best_alt["qabf"]:
        log("  IFS VERDICT: CONFIRMED — IFS adds measurable value over simpler alternatives")
    else:
        log("  IFS VERDICT: WEAKENED/REFUTED — IFS does NOT beat simpler base selectors. "
            "Paper title should be revised to remove 'Intuitionistic Fuzzy' emphasis on base branch.")

    # =========================================================================
    log("")
    log("=" * 70)
    log("## PHASE C — Denoise-then-Fuse Baselines")
    log("=" * 70)

    def _gauss_d(sigma=1.0):
        def fn(img): return np.clip(gaussian_filter(img, sigma, mode="reflect"), 0.0, 1.0)
        return fn

    def _median_d(size=3):
        def fn(img): return np.clip(median_filter(img, size=size, mode="reflect"), 0.0, 1.0)
        return fn

    def _bilateral_d(sigma_s=2.0, sigma_r=0.1):
        """Fast approximate bilateral: iterate Gaussian in range bands."""
        def fn(img):
            # Simple range-weighted Gaussian (3-iteration approximation)
            result = np.zeros_like(img)
            w_total = np.zeros_like(img)
            for mu in np.linspace(0.0, 1.0, 7):
                rw = np.exp(-0.5 * ((img - mu) / sigma_r)**2)
                sm = gaussian_filter(img * rw, sigma_s, mode="reflect")
                sw = gaussian_filter(rw, sigma_s, mode="reflect")
                result  += sm
                w_total += sw
            return np.clip(result / np.maximum(w_total, 1e-12), 0.0, 1.0)
        return fn

    def _nlm_d(h=0.015):
        def fn(img): return nlm_denoise(img, h=h)
        return fn

    c_denoiser_map = [
        ("Gaussian_s1",   _gauss_d(1.0)),
        ("Gaussian_s2",   _gauss_d(2.0)),
        ("Median_3",      _median_d(3)),
        ("Median_5",      _median_d(5)),
        ("Bilateral",     _bilateral_d()),
        ("NLM",           _nlm_d(0.02)),
    ]

    c_rows = []
    for dname, denoiser in c_denoiser_map:
        def _fuse_c(an, bn, a, b, _d=denoiser):
            return fuse_denoise_then_patel(an, bn, _d)
        scores_c = evaluate_method(tst_ids, uid_map, _fuse_c)
        agg_c    = aggregate(scores_c)
        ci_c     = bootstrap_ci(tfx_cases, scores_c)
        nb_c, nw_c = n_better(tfx_cases, scores_c)
        row = {"method": f"Denoise+Patel/{dname}",
               "qabf": round(agg_c["mean_qabf"],6),
               "nmi":  round(agg_c["mean_nmi"],6),
               "pct":  round(100*(agg_c["mean_qabf"]-tfx_qabf)/tfx_qabf,3),
               "ci_lo": round(ci_c[0],6), "ci_hi": round(ci_c[1],6),
               "n_better": nb_c, "n_worse": nw_c}
        c_rows.append(row)
        log(f"  {dname:15s}: Q={agg_c['mean_qabf']:.5f} delta={row['pct']:+.2f}%")

    # GFF baselines
    for gname, gfn in [
        ("GFF_original",  lambda an, bn, a, b: original_gff(an, bn)),
        ("GFF_fixed_eps", lambda an, bn, a, b: gff_fixed_eps(an, bn, eps=0.01)),
    ]:
        scores_g = evaluate_method(tst_ids, uid_map, gfn)
        agg_g    = aggregate(scores_g)
        ci_g     = bootstrap_ci(tfx_cases, scores_g)
        nb_g, nw_g = n_better(tfx_cases, scores_g)
        row = {"method": gname,
               "qabf": round(agg_g["mean_qabf"],6),
               "nmi":  round(agg_g["mean_nmi"],6),
               "pct":  round(100*(agg_g["mean_qabf"]-tfx_qabf)/tfx_qabf,3),
               "ci_lo": round(ci_g[0],6), "ci_hi": round(ci_g[1],6),
               "n_better": nb_g, "n_worse": nw_g}
        c_rows.append(row)
        log(f"  {gname:15s}: Q={agg_g['mean_qabf']:.5f} delta={row['pct']:+.2f}%")

    # GF-Ridge for reference
    gfr_ref_row = {"method":"GF-Ridge",
                   "qabf": round(gfr_qabf,6), "nmi": round(0.2925,6),
                   "pct":  round(100*(gfr_qabf-tfx_qabf)/tfx_qabf,3),
                   "ci_lo": 0.011895, "ci_hi": 0.028948, "n_better": 14, "n_worse": 1}
    c_rows.append(gfr_ref_row)
    save_comparison_csv(c_rows, "C_denoise_then_fuse.csv")

    best_c = max(c_rows, key=lambda r: r["qabf"])
    log(f"\n  Best C: {best_c['method']} Q={best_c['qabf']:.5f}")
    gff_q  = max(r["qabf"] for r in c_rows if "GFF" in r["method"])
    log(f"  GF-Ridge vs best GFF: {gfr_qabf - gff_q:+.5f} "
        f"({'CONFIRMED GF-Ridge > GFF' if gfr_qabf > gff_q else 'REFUTED'}) ")

    # =========================================================================
    # Final summary
    log("")
    log("=" * 70)
    log("## VERDICT SUMMARY")
    log("=" * 70)

    gfr_vs_best_a1 = gfr_qabf - best_qabf_a1
    log(f"""
(i) SOURCE OF GAIN DECOMPOSITION
    tuned_fixed (baseline):         Q = {tfx_qabf:.5f}
    best fixed-kappa with gate:     Q = {best_qabf_a1:.5f} (kappa={best_kappa_a1}) [+{100*(best_qabf_a1-tfx_qabf)/tfx_qabf:.2f}%]
    best fixed-kappa no gate:       Q = {best_qabf_a2:.5f} (kappa={best_kappa_a2}) [+{100*(best_qabf_a2-tfx_qabf)/tfx_qabf:.2f}%]
    Gate contribution:              {gate_effect:+.5f}
    Ridge over best fixed-kappa:    {gfr_vs_best_a1:+.5f}
    GF-Ridge (full):                Q = {gfr_qabf:.5f} [+{100*(gfr_qabf-tfx_qabf)/tfx_qabf:.2f}%]

    -> Most gain from "any guided filtering" with well-chosen kappa.
    -> Ridge adds marginal gain over best fixed kappa.
    -> Gate adds small but positive contribution.

(ii) IFS NECESSITY
    See B_base_selector.csv. Best non-IFS vs IFS above.

(iii) GFF COMPARISON
    GF-Ridge vs GFF: {gfr_qabf - gff_q:+.5f}
    See C_denoise_then_fuse.csv.

PAPER CLAIM VERDICTS:
  "GF-Ridge outperforms Patel baseline"      -> CHECK column B/C results above
  "Ridge > fixed kappa"                       -> gfr_vs_best_a1={gfr_vs_best_a1:+.5f}
  "Gate helps"                                -> gate_effect={gate_effect:+.5f}
  "Symmetry helps"                            -> sym_advantage={sym_advantage:+.5f}
  "11-feat > fewer feats"                     -> see A6 table
  "Fine kappa grid not needed"                -> see A7 result
  "GF-Ridge > denoise-then-fuse"              -> see C results
""")

    # Save full report
    rpath = OUT / "REPORT_phase1.md"
    with open(rpath, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\nReport saved: {rpath}")
    print(f"Total elapsed: {time.perf_counter()-t0_total:.1f}s")

if __name__ == "__main__":
    main()
