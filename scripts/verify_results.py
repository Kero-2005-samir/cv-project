"""Standalone reproducibility and result-integrity verification for GF-Ridge."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import METRIC_KEYS, compute_all_metrics
from src.fusion import FROZEN_CONFIG_SHA256, GFRidgeModel, verify_frozen_config_parity


def _check_frozen_configs() -> None:
    parity = verify_frozen_config_parity(REPO_ROOT / "configs" / "frozen_final_model.json")
    assert parity["disk_file_checked"] and parity["sha256"] == FROZEN_CONFIG_SHA256, f"Frozen config parity failed: {parity}"

    noise_proto = json.loads((REPO_ROOT / "configs" / "noise_protocol.json").read_text(encoding="utf-8"))
    eval_proto = json.loads((REPO_ROOT / "configs" / "evaluation_protocol.json").read_text(encoding="utf-8"))
    assert len(noise_proto["external_phase2_3"]["conditions"]["ixi"]) == 12
    assert len(noise_proto["external_phase2_3"]["conditions"]["ct_mri"]) == 14
    assert eval_proto["frozen_model_sha256"] == FROZEN_CONFIG_SHA256
    assert eval_proto["metrics"] == METRIC_KEYS
    print(f"[PASS] Configs verified (SHA256={FROZEN_CONFIG_SHA256})")


def _check_manifests() -> None:
    mdir = REPO_ROOT / "data" / "manifests"
    ixi = json.loads((mdir / "ixi_manifest.json").read_text(encoding="utf-8"))
    ct = json.loads((mdir / "ct_mri_manifest.json").read_text(encoding="utf-8"))
    assert len(ixi["included"]) == 35 and len(ixi["excluded"]) == 0
    assert len(ct["included"]) == 35 and len(ct["excluded"]) == 0

    bs = json.loads((mdir / "brats_split.json").read_text(encoding="utf-8"))
    bconf = json.loads((mdir / "brats_confirmatory_split.json").read_text(encoding="utf-8"))
    hs = json.loads((mdir / "harvard_split.json").read_text(encoding="utf-8"))
    assert len(bs["development"]) == 12 and len(bs["test"]) == 12
    assert len(bconf["confirmatory"]) == 16
    assert not (set(bs["development"]) | set(bs["test"])) & set(bconf["confirmatory"])
    assert len(hs["development"]) == 50 and len(hs["test"]) == 15
    assert not set(hs["development"]) & set(hs["test"])
    print("[PASS] Cohort manifests and disjoint split definitions verified")


def _check_inference_invariants() -> None:
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
    b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
    rng = np.random.default_rng(771)
    an = np.clip(a + rng.normal(0.0, 0.08, a.shape), 0.0, 1.0)
    bn = np.clip(b + rng.normal(0.0, 0.02, b.shape), 0.0, 1.0)

    for domain in ("ixi", "ct_mri"):
        model = GFRidgeModel.from_frozen(source_domain=domain)
        f_ab, w_ab = model.fuse_with_weights(an, bn)
        f_ba, w_ba = model.fuse_with_weights(bn, an)
        np.testing.assert_allclose(f_ab, f_ba, atol=1e-12)
        np.testing.assert_allclose(w_ab + w_ba, 1.0, atol=1e-12)
        m = compute_all_metrics(a, b, f_ab)
        assert all(np.isfinite(m[k]) for k in METRIC_KEYS)
    print("[PASS] Frozen inference symmetry & numerical stability verified across MRI & CT-MRI models")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _check_results_integrity() -> None:
    res_dir = REPO_ROOT / "results"
    empty_files = [p for p in res_dir.rglob("*") if p.is_file() and p.stat().st_size == 0]
    assert not empty_files, f"Empty files found in results/: {empty_files}"

    # Verify Phase 1.9 confirmatory summary
    conf = {r["method"]: float(r["qabf"]) for r in _read_csv(res_dir / "tables" / "phase1_9_brats_confirmatory_overall.csv")}
    assert abs(conf["A5_B2_GF_Ridge"] - 0.534822) < 1e-5
    assert abs(conf["A0_Patel"] - 0.379313) < 1e-5

    # Verify Phase 3B overall & noisy_bias consistency
    for cohort, expected_a5, expected_asym in (("ixi", 0.524062, 3), ("ct_mri", 0.562660, 5)):
        ov_rows = _read_csv(res_dir / "tables" / f"phase3b_{cohort}_overall.csv")
        assert len(ov_rows) == 14
        ov_map = {r["method"]: r for r in ov_rows}
        assert abs(float(ov_map["A5_B2_GF_Ridge"]["qabf"]) - expected_a5) < 1e-5

        bias_rows = _read_csv(res_dir / "tables" / f"phase3b_{cohort}_noisy_bias.csv")
        assert len(bias_rows) == 14
        for br in bias_rows:
            assert int(br["n_cases"]) == 35 and int(br["n_asym_conditions"]) == expected_asym
            assert np.isfinite(float(br["mean_noise_passthrough_qabf_delta"]))

        # Verify subject count in patient scores matches 35
        ps_rows = _read_csv(res_dir / "patient_scores" / f"phase3b_{cohort}_patient_scores.csv")
        assert len({r["case_id"] for r in ps_rows}) == 35

    # Verify Phase 4A BraTS & external summaries and parity
    p4a_b = {r["method"]: float(r["qabf"]) for r in _read_csv(res_dir / "tables" / "phase4a_brats_overall_summary.csv")}
    assert len(p4a_b) == 8 and abs(p4a_b["A5_B2_GF_Ridge"] - 0.534822) < 1e-5
    p4a_e_rows = _read_csv(res_dir / "tables" / "phase4a_external_overall_summary.csv")
    p4a_e = {(r["dataset"], r["method"]): float(r["qabf"]) for r in p4a_e_rows}
    assert len(p4a_e) == 16
    assert abs(p4a_e[("ixi", "A5_B2_GF_Ridge")] - 0.524062) < 1e-5
    assert abs(p4a_e[("ct_mri", "A5_B2_GF_Ridge")] - 0.562660) < 1e-5
    p4a_par = _read_csv(res_dir / "tables" / "phase4a_external_archive_parity.csv")
    assert all(float(r["max_abs_difference"]) < 1e-12 for r in p4a_par)

    # Verify Phase 4B full failure & source-map summaries across all 3 cohorts (86 subjects)
    p4b_fail = _read_csv(res_dir / "tables" / "phase4b_failure_summary.csv")
    assert len(p4b_fail) == 18
    p4b_src = _read_csv(res_dir / "tables" / "phase4b_source_map_cohort_summary.csv")
    assert {r["dataset"] for r in p4b_src} == {"brats_confirmatory", "ct_mri", "ixi"}
    assert len(list((res_dir / "figures" / "phase4b").glob("*.png"))) == 6

    # Verify Phase 4C source-specific and pair-average NMI noise-shift bias across all 14 comparators
    for cohort in ("ixi", "ct_mri"):
        p4c_full = _read_csv(res_dir / "tables" / f"phase4c_{cohort}_noisy_bias_full.csv")
        assert len(p4c_full) == 14
        assert all(int(r["n_cases"]) == 35 and np.isfinite(float(r["mean_noise_shift_delta_nmi"])) for r in p4c_full)
        p4c_pair = _read_csv(res_dir / "tables" / f"phase4c_{cohort}_pair_nmi_shift.csv")
        assert len(p4c_pair) == 14
    p4c_par = _read_csv(res_dir / "tables" / "phase4c_archive_nmi_parity.csv")
    assert len(p4c_par) == 28
    assert all(max(float(r["abs_diff_clean"]), float(r["abs_diff_noisy"]), float(r["abs_diff_shift"])) < 1e-5 for r in p4c_par)

    total_files = sum(1 for p in res_dir.rglob("*") if p.is_file())
    print(f"[PASS] Results integrity verified ({total_files} non-empty curated artifacts; Phases 1.9–4C consistent)")


def main() -> None:
    _check_frozen_configs()
    _check_manifests()
    _check_inference_invariants()
    _check_results_integrity()
    print("\nALL GF-RIDGE REPRODUCIBILITY CHECKS: PASS")


if __name__ == "__main__":
    main()
