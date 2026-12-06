"""Automated source-order symmetry and hard-baseline parity verification.

Checks max(abs(fuse(I1, I2) - fuse(I2, I1))) < 1e-6 and weight complementarity
max(abs(w1(I1, I2) + w1(I2, I1) - 1.0)) < 1e-6 for all candidate soft base
rules across both A4 and A5 detail pipelines and both frozen domains ('harvard', 'brats').
Also verifies bit-exact parity of Hard_WTA against the frozen AblationRunner.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
for _p in (REPO_ROOT, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from soft_base import SoftBaseConfig, SoftBaseRunner, candidate_grid, verify_frozen_sha256
from src.fusion import AblationRunner, FROZEN_PHASE1_9_CONFIG


def _make_test_pairs(data_root: Path | None = None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    a_syn = np.clip(0.45 + 0.35 * np.sin(xx / 7.0) * np.cos(yy / 9.0), 0.0, 1.0)
    b_syn = np.clip(0.45 + 0.35 * np.cos(xx / 6.0) * np.sin(yy / 5.0), 0.0, 1.0)
    pairs = [
        ("synthetic_clean", a_syn, b_syn),
        (
            "synthetic_asym_noisy",
            np.clip(a_syn + rng.normal(0.0, 0.10, a_syn.shape), 0.0, 1.0),
            np.clip(b_syn + rng.normal(0.0, 0.02, b_syn.shape), 0.0, 1.0),
        ),
        ("identical_tie", a_syn.copy(), a_syn.copy()),
        ("flat_zero", np.zeros((64, 64), dtype=np.float64), np.zeros((64, 64), dtype=np.float64)),
    ]
    if data_root is not None:
        h_npz = data_root / "fuzzy_fusion" / "data" / "TRAIN_01.npz"
        b_npz = data_root / "fuzzy_fusion" / "data_brats" / "BRATS_457.npz"
        if h_npz.exists():
            hp = np.load(h_npz)["pairs"][0]
            a_h, b_h = hp[0].astype(np.float64), hp[1].astype(np.float64)
            pairs.append(("harvard_dev_clean", a_h, b_h))
            pairs.append(
                (
                    "harvard_dev_noisy",
                    np.clip(a_h + rng.normal(0.0, 0.08, a_h.shape), 0.0, 1.0),
                    np.clip(b_h + rng.normal(0.0, 0.03, b_h.shape), 0.0, 1.0),
                )
            )
        if b_npz.exists():
            bp = np.load(b_npz)["pairs"][1]
            a_b, b_b = bp[0].astype(np.float64), bp[1].astype(np.float64)
            pairs.append(("brats_dev_clean", a_b, b_b))
    return pairs


def run_symmetry_and_parity_checks(
    configs: list[SoftBaseConfig] | None = None,
    data_root: Path | None = None,
    tol: float = 1e-6,
) -> dict:
    sha = verify_frozen_sha256()
    cfgs = configs if configs is not None else candidate_grid()
    pairs = _make_test_pairs(data_root)

    # 1. Verify Hard_WTA matches frozen AblationRunner bit-for-bit
    hard_cfg = next(c for c in cfgs if c.rule == "hard")
    for dom in ("harvard", "brats"):
        p = FROZEN_PHASE1_9_CONFIG["per_dataset"][dom]["params"]
        rm = FROZEN_PHASE1_9_CONFIG["per_dataset"][dom]["a5_ridge_model"]
        ref_a4 = AblationRunner.from_variant("A4_B2_GF_Gated", **p)
        ref_a5 = AblationRunner.from_variant("A5_B2_GF_Ridge", **p, ridge_model=rm)
        test_a4 = SoftBaseRunner.from_frozen_domain(dom, "A4", hard_cfg)
        test_a5 = SoftBaseRunner.from_frozen_domain(dom, "A5", hard_cfg)
        for pname, i1, i2 in pairs:
            f_ref4, w_ref4 = ref_a4.fuse_with_weights(i1, i2)
            f_tst4, w_tst4 = test_a4.fuse_with_weights(i1, i2)
            assert np.max(np.abs(f_ref4 - f_tst4)) < 1e-14, (dom, "A4", pname)
            assert np.max(np.abs(w_ref4 - w_tst4)) < 1e-14, (dom, "A4", pname)

            f_ref5, w_ref5 = ref_a5.fuse_with_weights(i1, i2)
            f_tst5, w_tst5 = test_a5.fuse_with_weights(i1, i2)
            assert np.max(np.abs(f_ref5 - f_tst5)) < 1e-14, (dom, "A5", pname)
            assert np.max(np.abs(w_ref5 - w_tst5)) < 1e-14, (dom, "A5", pname)

    # 2. Automated symmetry check for ALL variants across BOTH domains and A4/A5
    results = []
    max_overall_fused_diff = 0.0
    max_overall_weight_diff = 0.0
    for cfg in cfgs:
        worst_f = 0.0
        worst_w = 0.0
        for dom in ("harvard", "brats"):
            for det in ("A4", "A5"):
                runner = SoftBaseRunner.from_frozen_domain(dom, det, cfg)
                for _, i1, i2 in pairs:
                    f12, w12 = runner.fuse_with_weights(i1, i2)
                    f21, w21 = runner.fuse_with_weights(i2, i1)
                    assert np.isfinite(f12).all() and 0.0 <= f12.min() <= f12.max() <= 1.0
                    assert np.isfinite(w12).all() and 0.0 <= w12.min() <= w12.max() <= 1.0
                    df = float(np.max(np.abs(f12 - f21)))
                    dw = float(np.max(np.abs(w12 + w21 - 1.0)))
                    worst_f = max(worst_f, df)
                    worst_w = max(worst_w, dw)
                    assert df < tol, f"Symmetry violated for {cfg.name} ({dom}, {det}): df={df}"
                    assert dw < tol, f"Weight complementarity violated for {cfg.name} ({dom}, {det}): dw={dw}"
        max_overall_fused_diff = max(max_overall_fused_diff, worst_f)
        max_overall_weight_diff = max(max_overall_weight_diff, worst_w)
        results.append(
            {
                "config": cfg.name,
                "max_fused_asymmetry": worst_f,
                "max_weight_complementarity_err": worst_w,
                "passed": True,
            }
        )

    return {
        "status": "PASS",
        "frozen_sha256": sha,
        "tolerance": tol,
        "n_configs": len(cfgs),
        "n_test_pairs": len(pairs),
        "max_overall_fused_asymmetry": max_overall_fused_diff,
        "max_overall_weight_err": max_overall_weight_diff,
        "per_config": results,
    }


def main() -> None:
    default_data_root = REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project"
    report = run_symmetry_and_parity_checks(data_root=default_data_root if default_data_root.exists() else None)
    out_dir = REPO_ROOT / "results" / "soft_base_exp"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "symmetry_check_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
