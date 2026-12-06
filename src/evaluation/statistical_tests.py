"""Paired patient-level statistical inference, bootstrap CIs, and Holm correction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon

BOOTSTRAP_SEED = 771


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Compute paired percentile 95% bootstrap confidence interval over 1D differences."""
    arr = np.asarray(diff, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_stats(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    comparison_name: str,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compute paired summary of (scores_a - scores_b) at case/patient level."""
    keys = sorted(scores_b)
    xa = np.array([scores_a[k] for k in keys], dtype=np.float64)
    xb = np.array([scores_b[k] for k in keys], dtype=np.float64)
    diff = xa - xb

    mean_a = float(xa.mean())
    mean_b = float(xb.mean())
    mean_diff = float(diff.mean())
    rel_pct = float(100.0 * mean_diff / mean_b) if abs(mean_b) > 1e-12 else 0.0
    ci_lo, ci_hi = bootstrap_ci(diff, n_boot=n_boot)

    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = float(mean_diff / sd) if sd > 1e-12 else 0.0

    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) == 0:
        w_p = 1.0
        rank_biserial = 0.0
    else:
        res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        w_p = float(res.pvalue)
        ranks = rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        rank_biserial = float((w_plus - w_minus) / (w_plus + w_minus))

    return {
        "comparison": comparison_name,
        "n_cases": len(keys),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "rel_pct": rel_pct,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_includes_zero": bool(ci_lo <= 0.0 <= ci_hi),
        "wilcoxon_p": w_p,
        "cohens_dz": cohens_dz,
        "rank_biserial": rank_biserial,
        "wins": int(np.sum(diff > 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def apply_holm_correction(rows: list[dict[str, Any]], p_key: str = "wilcoxon_p", out_key: str = "holm_p") -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni step-down p-value adjustment in place over a list of rows."""
    m = len(rows)
    if m == 0:
        return rows
    order = np.argsort([float(r[p_key]) for r in rows])
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, row_idx in enumerate(order):
        val = (m - rank_idx) * float(rows[row_idx][p_key])
        running_max = max(running_max, val)
        adjusted[row_idx] = min(1.0, running_max)
    for idx, r in enumerate(rows):
        r[out_key] = float(adjusted[idx])
    return rows


def is_asymmetric_condition(cond: dict[str, Any]) -> str | None:
    """Return 'A' or 'B' when condition applies disproportionate noise to one modality."""
    noisier = cond.get("noisier")
    if noisier in ("A", "B"):
        return str(noisier)
    a_kind, a_param = cond["modA"]
    b_kind, b_param = cond["modB"]
    a_is_noisy = a_kind not in ("clean", "none")
    b_is_noisy = b_kind not in ("clean", "none")
    if a_is_noisy != b_is_noisy:
        return "A" if a_is_noisy else "B"
    if a_kind == b_kind and isinstance(a_param, (int, float)) and isinstance(b_param, (int, float)) and a_param != b_param:
        return "A" if a_param > b_param else "B"
    return None
