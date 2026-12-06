"""Post-hoc GFF source-copy diagnostic on the locked Phase 4C cases; no tuning."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT,
    REPO_ROOT / "experiments" / "phase3b_dl_benchmark",
    REPO_ROOT / "experiments" / "phase2_external_validation",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from phase2_core import build_phase2_runners, frozen_config_sha256
from phase3b_core import corrupted_pair, read_pairset
from src.baselines import gff_saliency_weights
from src.evaluation import nmi
from src.fusion import FROZEN_CONFIG_SHA256


def task(args: tuple[Path, str, dict[str, Any], list[dict[str, Any]], str]) -> list[dict[str, Any]]:
    """Compute per-slice GFF target-copy diagnostics and foreground shifts for one subject."""
    phase2_dir, ds, e, conditions, domain = args
    cid = e["case_id"]
    rows: list[dict[str, Any]] = []
    runner = dict(build_phase2_runners(domain))
    gff = runner["GFF_original"]
    a5 = runner["A5_B2_GF_Ridge"]

    for s, (a, b) in enumerate(read_pairset(phase2_dir, ds, cid)):
        foreground = (a > 0.05) | (b > 0.05)
        for i, cond in enumerate(conditions):
            side = cond.get("noisier")
            if side not in ("A", "B"):
                continue
            an, bn = corrupted_pair(ds, e, s, a, b, i, cond)
            target, clean = (an, a) if side == "A" else (bn, b)
            target = np.clip(target, 0.0, 1.0)
            wb = gff_saliency_weights(an, bn, 45, 0.3)
            wd = gff_saliency_weights(an, bn, 7, 1e-6)
            idx = 0 if side == "A" else 1
            fused = gff(an, bn)
            af = a5(an, bn)
            rows.append(
                {
                    "dataset": ds,
                    "case_id": cid,
                    "slice_index": s,
                    "condition": cond["name"],
                    "gff_nmi": float(nmi(target, fused)),
                    "gff_mae": float(np.mean(np.abs(target - fused))),
                    "gff_pixel_equal_fraction": float(np.mean(np.abs(target - fused) <= 1e-10)),
                    "gff_base_target_weight": float(wb[idx][foreground].mean()),
                    "gff_detail_target_weight": float(wd[idx][foreground].mean()),
                    "gff_fg_shift": float(nmi(target[foreground], fused[foreground]) - nmi(clean[foreground], fused[foreground])),
                    "a5_fg_shift": float(nmi(target[foreground], af[foreground]) - nmi(clean[foreground], af[foreground])),
                }
            )
    return rows


def verify_gff_diagnostic(
    diag_csv: Path | None = None,
    archive_csv: Path | None = None,
) -> dict[str, Any]:
    """Verify exported GF-Ridge_GFF_NMI_Diagnostic.csv against Phase 4C per-slice archive."""
    diag_path = diag_csv or (REPO_ROOT / "results" / "patient_scores" / "GF-Ridge_GFF_NMI_Diagnostic.csv")
    arch_path = archive_csv or (REPO_ROOT / "results" / "patient_scores" / "phase4c_target_nmi_per_slice.csv")

    assert frozen_config_sha256() == FROZEN_CONFIG_SHA256
    key = ["dataset", "case_id", "slice_index", "condition"]
    diag = pd.read_csv(diag_path)
    assert len(diag) == 840 and not diag.duplicated(key).any()

    archive = pd.read_csv(arch_path)
    archive = archive[archive["method"] == "GFF_original"]
    merged = diag.merge(archive[key + ["nmi_target_corrupt_in"]], on=key, suffixes=("_diag", "_arch"), validate="one_to_one")
    assert len(merged) == 840

    max_diff = float(np.abs(merged["gff_nmi"] - merged["nmi_target_corrupt_in_arch"]).max())
    assert max_diff < 1e-12

    near_unity = diag[diag["gff_nmi"] > 0.999999]
    fg_patient = diag.groupby(["dataset", "case_id"])[["gff_fg_shift", "a5_fg_shift"]].mean().groupby("dataset").mean()
    return {
        "status": "PASS",
        "rows": len(diag),
        "max_archive_diff": max_diff,
        "near_unity_counts": near_unity.groupby("dataset").size().to_dict(),
        "mean_patient_fg_shift": {
            ds: {
                "gff_fg_shift": float(fg_patient.loc[ds, "gff_fg_shift"]),
                "a5_fg_shift": float(fg_patient.loc[ds, "a5_fg_shift"]),
            }
            for ds in ("ixi", "ct_mri")
        },
    }


def run_gff_diagnostic(
    phase2_dir: Path,
    out_csv: Path,
    configs_dir: Path = REPO_ROOT / "configs",
    manifests_dir: Path = REPO_ROOT / "data" / "manifests",
    archive_csv: Path = REPO_ROOT / "results" / "patient_scores" / "phase4c_target_nmi_per_slice.csv",
    workers: int = 4,
) -> dict[str, Any]:
    """Recompute Phase 4C GFF source-copy diagnostic across local preprocessed cohorts."""
    frozen_cfg = json.loads((configs_dir / "frozen_final_model.json").read_text(encoding="utf-8"))
    noise_cfg = json.loads((configs_dir / "noise_protocol.json").read_text(encoding="utf-8"))
    assert frozen_config_sha256() == FROZEN_CONFIG_SHA256

    tasks: list[tuple[Path, str, dict[str, Any], list[dict[str, Any]], str]] = []
    for ds in ("ixi", "ct_mri"):
        manifest = json.loads((manifests_dir / f"{ds}_manifest.json").read_text(encoding="utf-8"))
        entries = manifest["included"]
        assert len(entries) == 35
        conds = noise_cfg["external_phase2_3"]["conditions"][ds]
        domain = frozen_cfg["transfer_mapping"][ds]
        tasks.extend((phase2_dir, ds, e, conds, domain) for e in entries)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = pd.DataFrame([r for batch in ex.map(task, tasks) for r in batch])

    key = ["dataset", "case_id", "slice_index", "condition"]
    assert len(out) == 840 and not out.duplicated(key).any()
    archive = pd.read_csv(archive_csv)
    archive = archive[archive["method"] == "GFF_original"]
    out = out.merge(archive[key + ["nmi_target_corrupt_in"]], on=key, validate="one_to_one")
    assert len(out) == 840
    out["abs_archive_diff"] = np.abs(out["gff_nmi"] - out["nmi_target_corrupt_in"])
    assert float(out["abs_archive_diff"].max()) < 1e-6

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return verify_gff_diagnostic(diag_csv=out_csv, archive_csv=archive_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-results",
        action="store_true",
        help="Verify results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv against Phase 4C archive without raw images.",
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Directory containing preprocessed/{ixi,ct_mri}/*.npz (default: repo data/).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "results" / "patient_scores" / "GF-Ridge_GFF_NMI_Diagnostic.csv",
        help="Output diagnostic CSV path.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4).")
    args = parser.parse_args()

    if args.verify_results:
        print(json.dumps(verify_gff_diagnostic(), indent=2))
        return

    if not (args.phase2_dir / "preprocessed").exists():
        raise FileNotFoundError(
            f"Preprocessed folder not found under {args.phase2_dir}. "
            "Acquire datasets per data/README.md or run with --verify-results."
        )

    rep = run_gff_diagnostic(phase2_dir=args.phase2_dir, out_csv=args.out_csv, workers=args.workers)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
