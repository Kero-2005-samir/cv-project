"""Paired patient/case-level statistical inference utilities for Phase 1.6."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from phase1_common import BOOTSTRAP_SEED, bootstrap_ci


def paired_stats(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    comparison_name: str,
    n_boot: int = 10000,
) -> dict:
    """Compute paired summary of (scores_a - scores_b) at case/patient level.

    Returns mean_a, mean_b, mean_diff, rel_pct, bootstrap 95% CI [ci_lo, ci_hi],
    Wilcoxon two-sided p-value, Cohen's d_z, rank-biserial correlation, and W/L.
    """
    keys = sorted(scores_b)
    xa = np.array([scores_a[k] for k in keys], dtype=np.float64)
    xb = np.array([scores_b[k] for k in keys], dtype=np.float64)
    diff = xa - xb

    mean_a = float(xa.mean())
    mean_b = float(xb.mean())
    mean_diff = float(diff.mean())
    rel_pct = float(100.0 * mean_diff / mean_b) if abs(mean_b) > 1e-12 else 0.0
    ci_lo, ci_hi = bootstrap_ci(diff, n_boot=n_boot)

    # Paired Cohen's d_z
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = float(mean_diff / sd) if sd > 1e-12 else 0.0

    # Two-sided Wilcoxon signed-rank + matched-pairs rank-biserial correlation
    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) == 0:
        w_p = 1.0
        rank_biserial = 0.0
    else:
        res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        w_p = float(res.pvalue)
        from scipy.stats import rankdata

        ranks = rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        rank_biserial = float((w_plus - w_minus) / (w_plus + w_minus))

    ci_includes_zero = bool(ci_lo <= 0.0 <= ci_hi)
    return {
        "comparison": comparison_name,
        "n_cases": len(keys),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "rel_pct": rel_pct,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ci_includes_zero": ci_includes_zero,
        "wilcoxon_p": w_p,
        "cohens_dz": cohens_dz,
        "rank_biserial": rank_biserial,
        "wins": int(np.sum(diff > 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def apply_holm_correction(rows: list[dict], p_key: str = "wilcoxon_p", out_key: str = "holm_p") -> list[dict]:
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
