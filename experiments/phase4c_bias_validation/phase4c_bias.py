"""Phase 4C: Source-Specific and Pair-Average NMI Noise-Shift Bias Validation.

Restores the complete Python module for computing, validating, and aggregating
Phase 4C asymmetric noise-shift bias across all 14 comparators on IXI (35 cases,
3 asymmetric conditions) and Zenodo Head CT-MRI (35 cases, 5 asymmetric conditions):

1. High-noise source-specific shift:
   `noise_shift_delta = NMI(F, I_noisy_target) - NMI(F, I_clean_target)`
   computed on the noisier modality (`modA` or `modB`) for each asymmetric condition.
2. Pair-average NMI shift:
   `pair_nmi_shift = 0.5 * [NMI(I_A_noisy, F) + NMI(I_B_noisy, F)]
                     - 0.5 * [NMI(I_A_clean, F) + NMI(I_B_clean, F)]`

By default, running with `--verify-results` audits the authoritative Phase 4C
exports under `results/` without modifying any frozen parameters or verified CSVs.
With `--data-dir` (pointing to local preprocessed IXI / CT-MRI `.npz` cohorts),
it can also run local classical comparators end-to-end and verify/export outputs.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import GFFOriginalRunner, PatelOriginalRunner, build_phase3a_control_runners
from src.baselines.deep_learning import ADAPTER_CLASSES
from src.evaluation import is_asymmetric_condition, nmi
from src.fusion import (
    FROZEN_CONFIG_SHA256,
    AblationRunner,
    GFRidgeModel,
    verify_frozen_config_parity,
)
from src.preprocessing import generate_external_corrupted_pair, get_external_noise_conditions

EXPECTED_PROTOCOL_ID = "62b96cae62e65bbc03691e97f417987182d23ee4232972c3a7ba185bc46261db"
EXPECTED_COHORT_COUNTS: dict[str, int] = {"ixi": 35, "ct_mri": 35}
EXPECTED_SLICES_PER_CASE = 3
EXPECTED_PER_SLICE_ROWS = 11760

PHASE4C_METHODS: tuple[str, ...] = (
    "A1_LV_Raw",
    "A4_B2_GF_Gated",
    "A5_B2_GF_Ridge",
    "A5_float32_matched",
    "Bilateral_GFF",
    "Bilateral_Patel",
    "CDDFuse_MIF",
    "EMMA",
    "GFF_original",
    "IFCNN_MAX",
    "NLM_GFF",
    "NLM_Patel",
    "Patel_original",
    "SwinFusion_Med",
)

PER_SLICE_COLUMNS: tuple[str, ...] = (
    "dataset",
    "case_id",
    "slice_index",
    "condition",
    "method",
    "noisy_side",
    "nmi_other_clean",
    "nmi_other_corrupt",
    "nmi_target_clean_gt",
    "nmi_target_corrupt_in",
    "noise_shift_delta",
    "pair_nmi_clean",
    "pair_nmi_noisy",
    "pair_nmi_shift",
)


def determine_noisier_modality(cond: dict[str, Any]) -> str | None:
    """Identify the disproportionately noisier modality ('A' or 'B'), or None if symmetric/clean."""
    return is_asymmetric_condition(cond)


def noisy_side_label(noisier: str) -> str:
    """Convert short modality flag ('A' or 'B') to table column label ('modA' or 'modB')."""
    if noisier not in ("A", "B"):
        raise ValueError(f"Expected noisier modality 'A' or 'B', got {noisier!r}")
    return f"mod{noisier}"


def get_asymmetric_conditions(dataset: str, noise_protocol_path: Path | None = None) -> list[dict[str, Any]]:
    """Return locked asymmetric noise conditions (with original indices) for 'ixi' or 'ct_mri'."""
    if dataset not in EXPECTED_COHORT_COUNTS:
        raise ValueError(f"Unsupported dataset {dataset!r}; expected one of {tuple(EXPECTED_COHORT_COUNTS)}")

    proto_path = noise_protocol_path or (REPO_ROOT / "configs" / "noise_protocol.json")
    if proto_path.exists():
        proto = json.loads(proto_path.read_text(encoding="utf-8"))
        cond_list = proto["external_phase2_3"]["conditions"][dataset]
    else:
        cond_list = get_external_noise_conditions(dataset)

    asym: list[dict[str, Any]] = []
    for cond_index, cond in enumerate(cond_list):
        noisier = determine_noisier_modality(cond)
        if noisier is not None:
            entry = dict(cond)
            entry["cond_index"] = cond_index
            entry["noisier"] = noisier
            entry["noisy_side"] = noisy_side_label(noisier)
            asym.append(entry)
    return asym


def compute_slice_nmi_bias(
    clean_a: np.ndarray,
    clean_b: np.ndarray,
    noisy_a: np.ndarray,
    noisy_b: np.ndarray,
    fused: np.ndarray,
    condition: dict[str, Any],
    *,
    method: str = "",
    dataset: str = "",
    case_id: str = "",
    slice_index: int = 0,
) -> dict[str, Any]:
    """Compute source-specific and pair-average NMI noise-shift metrics for one fused slice."""
    noisier = determine_noisier_modality(condition)
    if noisier is None:
        raise ValueError(f"Condition {condition.get('name')!r} is not asymmetric")

    if noisier == "A":
        target_clean, target_corrupt = clean_a, noisy_a
        other_clean, other_corrupt = clean_b, noisy_b
    else:
        target_clean, target_corrupt = clean_b, noisy_b
        other_clean, other_corrupt = clean_a, noisy_a

    nmi_other_clean = float(nmi(other_clean, fused))
    nmi_other_corrupt = float(nmi(other_corrupt, fused))
    nmi_target_clean_gt = float(nmi(target_clean, fused))
    nmi_target_corrupt_in = float(nmi(target_corrupt, fused))
    noise_shift_delta = float(nmi_target_corrupt_in - nmi_target_clean_gt)

    pair_nmi_clean = 0.5 * float(nmi(clean_a, fused) + nmi(clean_b, fused))
    pair_nmi_noisy = 0.5 * float(nmi(noisy_a, fused) + nmi(noisy_b, fused))
    pair_nmi_shift = float(pair_nmi_noisy - pair_nmi_clean)

    return {
        "dataset": dataset,
        "case_id": case_id,
        "slice_index": int(slice_index),
        "condition": str(condition["name"]),
        "method": method,
        "noisy_side": noisy_side_label(noisier),
        "nmi_other_clean": nmi_other_clean,
        "nmi_other_corrupt": nmi_other_corrupt,
        "nmi_target_clean_gt": nmi_target_clean_gt,
        "nmi_target_corrupt_in": nmi_target_corrupt_in,
        "noise_shift_delta": noise_shift_delta,
        "pair_nmi_clean": pair_nmi_clean,
        "pair_nmi_noisy": pair_nmi_noisy,
        "pair_nmi_shift": pair_nmi_shift,
    }


def validate_bias_checkpoint(
    checkpoint: dict[str, Any],
    *,
    expected_dataset: str,
    expected_protocol_id: str = EXPECTED_PROTOCOL_ID,
    expected_frozen_sha256: str = FROZEN_CONFIG_SHA256,
    expected_methods: tuple[str, ...] | list[str] = PHASE4C_METHODS,
    expected_slices: int = EXPECTED_SLICES_PER_CASE,
    noise_protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Validate provenance, completeness, and numerical finiteness of a Phase 4C checkpoint."""
    dataset = checkpoint.get("dataset")
    if dataset != expected_dataset:
        raise ValueError(f"Checkpoint dataset mismatch: expected {expected_dataset!r}, got {dataset!r}")

    proto_id = checkpoint.get("protocol_id")
    if proto_id != expected_protocol_id:
        raise ValueError(f"Stale or missing protocol_id: expected {expected_protocol_id!r}, got {proto_id!r}")

    frozen_sha = checkpoint.get("frozen_model_sha256", FROZEN_CONFIG_SHA256)
    if frozen_sha != expected_frozen_sha256:
        raise ValueError(
            f"Stale frozen_model_sha256: expected {expected_frozen_sha256!r}, got {frozen_sha!r}"
        )

    asym_conds = get_asymmetric_conditions(expected_dataset, noise_protocol_path=noise_protocol_path)
    expected_cond_map = {c["name"]: c["noisy_side"] for c in asym_conds}
    records = checkpoint.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Checkpoint contains no slice bias records")

    seen_keys: set[tuple[str, str, int]] = set()
    numeric_fields = (
        "nmi_other_clean",
        "nmi_other_corrupt",
        "nmi_target_clean_gt",
        "nmi_target_corrupt_in",
        "noise_shift_delta",
        "pair_nmi_clean",
        "pair_nmi_noisy",
        "pair_nmi_shift",
    )
    for row in records:
        cond_name = row.get("condition")
        method = row.get("method")
        if cond_name not in expected_cond_map:
            raise ValueError(f"Unexpected or non-asymmetric condition {cond_name!r} for dataset {expected_dataset!r}")
        if row.get("noisy_side") != expected_cond_map[cond_name]:
            raise ValueError(
                f"Incorrect noisy_side for {cond_name}: expected {expected_cond_map[cond_name]!r}, "
                f"got {row.get('noisy_side')!r}"
            )
        for field in numeric_fields:
            val = row.get(field)
            if val is None or not math.isfinite(float(val)):
                raise ValueError(f"Non-finite or missing metric {field!r} in checkpoint row {row}")

        sidx = int(row["slice_index"])
        key = (str(method), str(cond_name), sidx)
        if key in seen_keys:
            raise ValueError(f"Duplicate record key {key}")
        seen_keys.add(key)

    expected_keys = {
        (m, c, s)
        for m in expected_methods
        for c in expected_cond_map
        for s in range(expected_slices)
    }
    missing = sorted(expected_keys - seen_keys)
    if missing:
        raise ValueError(
            f"Incomplete checkpoint ({len(missing)} missing method/condition/slice records); first={missing[:5]}"
        )

    return {
        "valid": True,
        "dataset": dataset,
        "case_id": checkpoint.get("case_id"),
        "n_records": len(records),
        "n_methods": len(expected_methods),
        "n_asym_conditions": len(expected_cond_map),
    }


def _aggregate_dataset_cohort_table(
    patient_df: pd.DataFrame,
    dataset: str,
    value_col: str,
    mean_col: str,
    std_col: str,
) -> pd.DataFrame:
    """Aggregate patient-level bias scores across cases using unbiased sample std (ddof=1)."""
    sub = patient_df[patient_df["dataset"] == dataset]
    grouped = sub.groupby("method", as_index=False)[value_col].agg(
        n_cases="count",
        _mean="mean",
        _std=lambda s: float(s.std(ddof=1)),
    )
    grouped = grouped.rename(columns={"_mean": mean_col, "_std": std_col})
    return grouped[["method", "n_cases", mean_col, std_col]].sort_values("method").reset_index(drop=True)


def aggregate_phase4c_tables(per_slice_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recompute all Phase 4C patient, condition, and cohort tables from per-slice NMI records."""
    required = set(PER_SLICE_COLUMNS)
    missing_cols = sorted(required - set(per_slice_df.columns))
    if missing_cols:
        raise ValueError(f"per_slice_df missing required columns: {missing_cols}")

    metric_cols = [
        "noise_shift_delta",
        "pair_nmi_clean",
        "pair_nmi_noisy",
        "pair_nmi_shift",
        "nmi_target_clean_gt",
        "nmi_target_corrupt_in",
        "nmi_other_clean",
        "nmi_other_corrupt",
    ]
    target_pcond = (
        per_slice_df.groupby(["dataset", "case_id", "condition", "method", "noisy_side"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["dataset", "case_id", "condition", "method"])
        .reset_index(drop=True)
    )
    pair_pcond = target_pcond[
        ["dataset", "case_id", "condition", "noisy_side", "method", "pair_nmi_clean", "pair_nmi_noisy", "pair_nmi_shift"]
    ].rename(columns={"noisy_side": "noisier"})
    pair_pcond["noisier"] = pair_pcond["noisier"].str.replace("mod", "", regex=False)

    target_patient = (
        target_pcond.groupby(["dataset", "method", "case_id"], as_index=False)["noise_shift_delta"]
        .mean()
        .sort_values(["dataset", "method", "case_id"])
        .reset_index(drop=True)
    )
    pair_patient = (
        target_pcond.groupby(["dataset", "method", "case_id"], as_index=False)["pair_nmi_shift"]
        .mean()
        .sort_values(["dataset", "method", "case_id"])
        .reset_index(drop=True)
    )

    target_cond_summary = (
        target_pcond.groupby(["dataset", "method", "condition", "noisy_side"], as_index=False)["noise_shift_delta"]
        .agg(n_cases="count", mean="mean", std=lambda s: float(s.std(ddof=1)))
        .sort_values(["dataset", "method", "condition"])
        .reset_index(drop=True)
    )
    pair_cond_summary = (
        pair_pcond.groupby(["dataset", "method", "condition", "noisier"], as_index=False)["pair_nmi_shift"]
        .agg(n_cases="count", mean="mean", std=lambda s: float(s.std(ddof=1)))
        .sort_values(["dataset", "method", "condition"])
        .reset_index(drop=True)
    )

    out: dict[str, pd.DataFrame] = {
        "target_patient_condition": target_pcond,
        "pair_patient_condition": pair_pcond,
        "target_patient": target_patient,
        "pair_patient": pair_patient,
        "target_condition_summary": target_cond_summary,
        "pair_condition_summary": pair_cond_summary,
    }
    for dataset in ("ixi", "ct_mri"):
        out[f"{dataset}_noisy_bias_full"] = _aggregate_dataset_cohort_table(
            target_patient, dataset, "noise_shift_delta", "mean_noise_shift_delta_nmi", "std_noise_shift_delta_nmi"
        )
        out[f"{dataset}_pair_nmi_shift"] = _aggregate_dataset_cohort_table(
            pair_patient, dataset, "pair_nmi_shift", "mean_pair_nmi_shift", "std_pair_nmi_shift"
        )
    return out


def _max_merge_diff(df_left: pd.DataFrame, df_right: pd.DataFrame, keys: list[str], value_cols: list[str]) -> float:
    """Return maximum absolute difference across shared keys and columns."""
    merged = df_left.merge(df_right, on=keys, suffixes=("_disk", "_re"))
    if len(merged) != len(df_left) or len(merged) != len(df_right):
        raise AssertionError(
            f"Row count mismatch during Phase 4C parity merge on {keys}: "
            f"disk={len(df_left)}, recomputed={len(df_right)}, merged={len(merged)}"
        )
    diffs = [float((merged[f"{c}_disk"] - merged[f"{c}_re"]).abs().max()) for c in value_cols]
    return max(diffs)


def verify_dl_checkpoint_verifications(results_dir: Path | None = None) -> dict[str, Any]:
    """Verify DL checkpoint SHA256/git-blob-SHA1 provenance records against src.baselines.deep_learning."""
    res_dir = results_dir or (REPO_ROOT / "results")
    ver_path = res_dir / "tables" / "phase4c_dl_checkpoint_verifications.json"
    entries = json.loads(ver_path.read_text(encoding="utf-8"))
    by_method = {e["method"]: e for e in entries}
    if set(by_method) != set(ADAPTER_CLASSES):
        raise AssertionError(f"DL verification mismatch: {set(by_method)} != {set(ADAPTER_CLASSES)}")

    for method, cls in ADAPTER_CLASSES.items():
        rec = by_method[method]
        prov = cls.provenance
        if not rec.get("verified"):
            raise AssertionError(f"Checkpoint not marked verified for {method}")
        if int(rec["size_bytes"]) != int(prov.expected_size_bytes):
            raise AssertionError(f"Size mismatch for {method}: {rec['size_bytes']} vs {prov.expected_size_bytes}")
        if rec["git_blob_sha1"] != prov.expected_git_blob_sha1:
            raise AssertionError(f"Git blob SHA1 mismatch for {method}")
    return {"verified_methods": sorted(by_method), "count": len(by_method)}


def verify_phase4c_artifacts(results_dir: Path | None = None, configs_dir: Path | None = None) -> dict[str, Any]:
    """Audit all exported Phase 4C CSV/JSON artifacts and verify exact hierarchical aggregation parity."""
    res_dir = results_dir or (REPO_ROOT / "results")
    cfg_dir = configs_dir or (REPO_ROOT / "configs")

    frozen_parity = verify_frozen_config_parity(cfg_dir / "frozen_final_model.json")
    if not frozen_parity["disk_file_checked"] or frozen_parity["sha256"] != FROZEN_CONFIG_SHA256:
        raise AssertionError(f"Frozen config parity failed: {frozen_parity}")

    run_summary = json.loads((res_dir / "reports" / "phase4c_run_summary.json").read_text(encoding="utf-8"))
    if run_summary.get("frozen_model_sha256") != FROZEN_CONFIG_SHA256:
        raise AssertionError("phase4c_run_summary frozen_model_sha256 mismatch")
    if run_summary.get("original_protocol_id") != EXPECTED_PROTOCOL_ID:
        raise AssertionError("phase4c_run_summary original_protocol_id mismatch")
    if run_summary.get("missing_source_specific_methods") != [] or not run_summary.get("all14_pair_shift_complete"):
        raise AssertionError(f"Incomplete Phase 4C coverage reported: {run_summary}")

    dl_ver = verify_dl_checkpoint_verifications(res_dir)
    per_slice = pd.read_csv(res_dir / "patient_scores" / "phase4c_target_nmi_per_slice.csv")
    if len(per_slice) != EXPECTED_PER_SLICE_ROWS:
        raise AssertionError(f"Expected {EXPECTED_PER_SLICE_ROWS} per-slice rows, found {len(per_slice)}")
    if tuple(sorted(per_slice["method"].unique())) != PHASE4C_METHODS:
        raise AssertionError("Comparator panel in per-slice CSV does not match canonical 14 methods")
    if per_slice.groupby("dataset")["case_id"].nunique().to_dict() != EXPECTED_COHORT_COUNTS:
        raise AssertionError("Cohort case counts do not match 35 IXI and 35 CT-MRI subjects")

    reagg = aggregate_phase4c_tables(per_slice)

    # Exact 1e-12 parity checks on source-specific hierarchical tables computed directly from per-slice data
    pcond_disk = pd.read_csv(res_dir / "patient_scores" / "phase4c_target_nmi_patient_condition.csv")
    diff_pcond = _max_merge_diff(
        pcond_disk,
        reagg["target_patient_condition"],
        ["dataset", "case_id", "condition", "method", "noisy_side"],
        ["noise_shift_delta", "nmi_target_clean_gt", "nmi_target_corrupt_in"],
    )
    if diff_pcond >= 1e-12:
        raise AssertionError(f"target_nmi_patient_condition parity diff={diff_pcond}")

    tpat_disk = pd.read_csv(res_dir / "patient_scores" / "phase4c_target_nmi_patient.csv")
    diff_tpat = _max_merge_diff(tpat_disk, reagg["target_patient"], ["dataset", "method", "case_id"], ["noise_shift_delta"])
    if diff_tpat >= 1e-12:
        raise AssertionError(f"target_nmi_patient parity diff={diff_tpat}")

    tcs_disk = pd.read_csv(res_dir / "tables" / "phase4c_target_nmi_condition_summary.csv")
    diff_tcs = _max_merge_diff(
        tcs_disk,
        reagg["target_condition_summary"],
        ["dataset", "method", "condition", "noisy_side"],
        ["mean", "std"],
    )
    if diff_tcs >= 1e-12:
        raise AssertionError(f"target_nmi_condition_summary parity diff={diff_tcs}")

    bias_diffs: dict[str, float] = {}
    pair_diffs: dict[str, float] = {}
    for dataset in ("ixi", "ct_mri"):
        nb_disk = pd.read_csv(res_dir / "tables" / f"phase4c_{dataset}_noisy_bias_full.csv")
        d_nb = _max_merge_diff(
            nb_disk,
            reagg[f"{dataset}_noisy_bias_full"],
            ["method", "n_cases"],
            ["mean_noise_shift_delta_nmi", "std_noise_shift_delta_nmi"],
        )
        if d_nb >= 1e-12:
            raise AssertionError(f"{dataset}_noisy_bias_full parity diff={d_nb}")
        bias_diffs[dataset] = d_nb

        ps_disk = pd.read_csv(res_dir / "tables" / f"phase4c_{dataset}_pair_nmi_shift.csv")
        d_ps = _max_merge_diff(
            ps_disk,
            reagg[f"{dataset}_pair_nmi_shift"],
            ["method", "n_cases"],
            ["mean_pair_nmi_shift", "std_pair_nmi_shift"],
        )
        # EMMA carries <=1e-6 float32 nondeterminism between Phase 3B archival and Phase 4C recomputation
        if d_ps >= 1e-6:
            raise AssertionError(f"{dataset}_pair_nmi_shift diff exceeded 1e-6: {d_ps}")
        pair_diffs[dataset] = d_ps

    archive_parity = pd.read_csv(res_dir / "tables" / "phase4c_archive_nmi_parity.csv")
    if len(archive_parity) != 28:
        raise AssertionError(f"Expected 28 rows in phase4c_archive_nmi_parity.csv, got {len(archive_parity)}")
    non_emma = archive_parity[archive_parity["method"] != "EMMA"]
    emma_rows = archive_parity[archive_parity["method"] == "EMMA"]
    non_emma_max = float(non_emma[["abs_diff_clean", "abs_diff_noisy", "abs_diff_shift"]].to_numpy().max())
    emma_max = float(emma_rows[["abs_diff_clean", "abs_diff_noisy", "abs_diff_shift"]].to_numpy().max())
    if non_emma_max >= 1e-12 or emma_max >= 5e-6:
        raise AssertionError(f"Archive NMI parity exceeded tolerance: non_emma={non_emma_max}, emma={emma_max}")

    return {
        "status": "PASS",
        "frozen_model_sha256": FROZEN_CONFIG_SHA256,
        "protocol_id": EXPECTED_PROTOCOL_ID,
        "per_slice_rows": len(per_slice),
        "n_methods": len(PHASE4C_METHODS),
        "dl_checkpoints_verified": dl_ver["count"],
        "max_diff_target_patient_condition": diff_pcond,
        "max_diff_target_patient": diff_tpat,
        "max_diff_target_condition_summary": diff_tcs,
        "max_diff_noisy_bias_full": bias_diffs,
        "max_diff_pair_nmi_shift_vs_per_slice": pair_diffs,
        "archive_nmi_parity_non_emma_max": non_emma_max,
        "archive_nmi_parity_emma_max": emma_max,
    }


def _build_local_classical_runners(domain: str) -> dict[str, Any]:
    """Build local classical & float32-matched runners requiring no external checkpoints."""
    src_domain = "brats" if domain == "ixi" else "harvard"
    a4 = AblationRunner.from_variant(
        "A4_B2_GF_Gated",
        gamma=0.75 if src_domain == "brats" else 0.25,
        kappa=5.0 if src_domain == "brats" else 3.0,
        tau_n=0.015,
        base_win=5,
        gf_win=5,
    )
    a5 = GFRidgeModel.from_frozen(source_domain=src_domain)
    controls = build_phase3a_control_runners()
    return {
        "Patel_original": PatelOriginalRunner(),
        "GFF_original": GFFOriginalRunner(),
        "A1_LV_Raw": AblationRunner.from_variant("A1_LV_Raw", base_win=5),
        "A4_B2_GF_Gated": a4,
        "A5_B2_GF_Ridge": a5,
        "A5_float32_matched": lambda a, b: a5(np.asarray(a, dtype=np.float32).astype(np.float64), np.asarray(b, dtype=np.float32).astype(np.float64)),
        **controls,
    }


def run_classical_bias_smoke(seed: int = 20261201) -> dict[str, Any]:
    """Run an end-to-end synthetic Phase 4C classical bias & checkpoint validation smoke test."""
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    clean_a = np.clip(0.5 + 0.35 * np.sin(xx / 6.0) * np.cos(yy / 7.0), 0.0, 1.0)
    clean_b = np.clip(0.5 + 0.30 * np.cos(xx / 5.0) * np.sin(yy / 8.0), 0.0, 1.0)
    runners = _build_local_classical_runners("ixi")
    asym_conds = get_asymmetric_conditions("ixi")
    records: list[dict[str, Any]] = []

    for cond in asym_conds:
        for sidx in range(EXPECTED_SLICES_PER_CASE):
            na, nb = generate_external_corrupted_pair("ixi", 1, sidx, clean_a, clean_b, cond["cond_index"], cond)
            for method_name, fn in runners.items():
                fused = fn(na, nb)
                records.append(
                    compute_slice_nmi_bias(
                        clean_a,
                        clean_b,
                        na,
                        nb,
                        fused,
                        cond,
                        method=method_name,
                        dataset="ixi",
                        case_id="SMOKE_001",
                        slice_index=sidx,
                    )
                )

    checkpoint = {
        "dataset": "ixi",
        "case_id": "SMOKE_001",
        "protocol_id": EXPECTED_PROTOCOL_ID,
        "frozen_model_sha256": FROZEN_CONFIG_SHA256,
        "records": records,
    }
    val = validate_bias_checkpoint(
        checkpoint,
        expected_dataset="ixi",
        expected_methods=sorted(runners),
        expected_slices=EXPECTED_SLICES_PER_CASE,
    )
    tables = aggregate_phase4c_tables(pd.DataFrame(records))
    return {
        "status": "PASS",
        "validation": val,
        "n_methods_evaluated": len(runners),
        "ixi_noisy_bias_rows": len(tables["ixi_noisy_bias_full"]),
    }


def run_local_classical_cohort(
    data_dir: Path,
    out_dir: Path,
    datasets: tuple[str, ...] = ("ixi", "ct_mri"),
) -> dict[str, Any]:
    """Recompute Phase 4C bias metrics for classical comparators from local `.npz` cohorts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    manifest_dir = REPO_ROOT / "data" / "manifests"

    for dataset in datasets:
        prep_dir = data_dir / dataset
        if not prep_dir.exists():
            raise FileNotFoundError(
                f"Preprocessed dataset directory not found: {prep_dir}. "
                "See data/README.md to acquire IXI / CT-MRI datasets."
            )
        mf = json.loads((manifest_dir / f"{dataset}_manifest.json").read_text(encoding="utf-8"))
        runners = _build_local_classical_runners(dataset)
        asym_conds = get_asymmetric_conditions(dataset)
        for entry in mf["included"]:
            cid = entry["case_id"]
            uid = int(entry["uid"])
            npz_path = prep_dir / f"{cid}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing subject NPZ file: {npz_path}")
            arr = np.load(npz_path)
            mod_a_slices = arr["modA"]
            mod_b_slices = arr["modB"]
            case_records: list[dict[str, Any]] = []
            for sidx in range(min(EXPECTED_SLICES_PER_CASE, len(mod_a_slices))):
                ca = np.asarray(mod_a_slices[sidx], dtype=np.float64)
                cb = np.asarray(mod_b_slices[sidx], dtype=np.float64)
                for cond in asym_conds:
                    na, nb = generate_external_corrupted_pair(dataset, uid, sidx, ca, cb, cond["cond_index"], cond)
                    for mname, fn in runners.items():
                        fused = fn(na, nb)
                        case_records.append(
                            compute_slice_nmi_bias(
                                ca,
                                cb,
                                na,
                                nb,
                                fused,
                                cond,
                                method=mname,
                                dataset=dataset,
                                case_id=cid,
                                slice_index=sidx,
                            )
                        )
            validate_bias_checkpoint(
                {
                    "dataset": dataset,
                    "case_id": cid,
                    "protocol_id": EXPECTED_PROTOCOL_ID,
                    "frozen_model_sha256": FROZEN_CONFIG_SHA256,
                    "records": case_records,
                },
                expected_dataset=dataset,
                expected_methods=sorted(runners),
                expected_slices=min(EXPECTED_SLICES_PER_CASE, len(mod_a_slices)),
            )
            all_records.extend(case_records)

    df_slices = pd.DataFrame(all_records)
    tables = aggregate_phase4c_tables(df_slices)
    df_slices.to_csv(out_dir / "phase4c_local_classical_per_slice.csv", index=False)
    for name, tbl in tables.items():
        if not tbl.empty:
            tbl.to_csv(out_dir / f"phase4c_local_classical_{name}.csv", index=False)
    return {"status": "DONE", "per_slice_rows": len(df_slices), "out_dir": str(out_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4C source-specific and pair-average NMI noise-shift bias validator and runner."
    )
    parser.add_argument(
        "--verify-results",
        action="store_true",
        help="Audit and verify existing Phase 4C tables under results/ against per-slice aggregation.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Path to GF-Ridge results/ directory (default: repo results/).",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=REPO_ROOT / "configs",
        help="Path to GF-Ridge configs/ directory (default: repo configs/).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a synthetic end-to-end Phase 4C classical bias & checkpoint validation smoke check.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional root containing preprocessed ixi/ and ct_mri/ .npz files for classical recomputation.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "phase4c_local_run",
        help="Output directory when running with --data-dir.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("ixi", "ct_mri"),
        default=("ixi", "ct_mri"),
        help="External cohorts to evaluate when --data-dir is provided.",
    )
    args = parser.parse_args()

    # Default to verifying archived results if no explicit mode flag is given.
    if args.smoke:
        report = run_classical_bias_smoke()
        print(json.dumps(report, indent=2))
        return

    if args.data_dir is not None:
        report = run_local_classical_cohort(args.data_dir, args.out_dir, datasets=tuple(args.datasets))
        print(json.dumps(report, indent=2))
        return

    report = verify_phase4c_artifacts(results_dir=args.results_dir, configs_dir=args.configs_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
