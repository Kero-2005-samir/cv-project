"""Unified CLI runner for frozen GF-Ridge inference, single-thread timing, and archival phase scripts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import GFFOriginalRunner, PatelOriginalRunner, build_phase3a_control_runners
from src.evaluation import bench_callable, collect_hardware_profile, compute_all_metrics
from src.fusion import AblationRunner, GFRidgeModel, verify_frozen_config_parity

ARCHIVE_PHASE_SCRIPTS: dict[str, tuple[str, list[str]]] = {
    "phase1_ablation": (
        "experiments/phase1_model_development/phase1_ablations.py",
        [".", "experiments/phase1_model_development"],
    ),
    "phase1_9": (
        "experiments/phase1_9_ablation_confirmatory/phase1_9_final_ablation.py",
        [".", "experiments/phase1_model_development", "experiments/phase1_9_ablation_confirmatory"],
    ),
    "phase2": (
        "experiments/phase2_external_validation/phase2_core.py",
        [".", "experiments/phase2_external_validation", "experiments/phase1_9_ablation_confirmatory", "experiments/phase1_model_development"],
    ),
    "phase2_data": (
        "experiments/phase2_external_validation/phase2_data.py",
        ["."],
    ),
    "phase3a": (
        "experiments/phase3a_denoising_controls/phase3a.py",
        [
            ".",
            "experiments/phase1_model_development",
            "experiments/phase1_9_ablation_confirmatory",
            "experiments/phase2_external_validation",
            "experiments/phase3a_denoising_controls",
        ],
    ),
    "phase3b": (
        "experiments/phase3b_dl_benchmark/phase3b_core.py",
        [
            ".",
            "experiments/phase1_model_development",
            "experiments/phase1_9_ablation_confirmatory",
            "experiments/phase2_external_validation",
            "experiments/phase3b_dl_benchmark",
        ],
    ),
    "phase3c": (
        "experiments/phase3c_roi_and_timing/phase3c_analysis.py",
        [
            ".",
            "experiments/phase1_model_development",
            "experiments/phase1_9_ablation_confirmatory",
            "experiments/phase2_external_validation",
            "experiments/phase3a_denoising_controls",
            "experiments/phase3c_roi_and_timing",
        ],
    ),
    "phase4a_brats": (
        "experiments/phase4a_extended_ablation/run_brats4a.py",
        [
            ".",
            "experiments/phase1_model_development",
            "experiments/phase1_9_ablation_confirmatory",
            "experiments/phase2_external_validation",
            "experiments/phase4a_extended_ablation",
        ],
    ),
    "phase4b": (
        "experiments/phase4b_failure_analysis/phase4b_failure_analysis.py",
        [
            ".",
            "experiments/phase2_external_validation",
            "experiments/phase4b_failure_analysis",
        ],
    ),
    "phase4c_bias": (
        "experiments/phase4c_bias_validation/phase4c_bias.py",
        [
            ".",
            "experiments/phase4c_bias_validation",
        ],
    ),
    "phase4c_gff_audit": (
        "experiments/phase4c_bias_validation/audit_gff_phase4c.py",
        [
            ".",
            "experiments/phase4c_bias_validation",
            "experiments/phase3b_dl_benchmark",
            "experiments/phase2_external_validation",
        ],
    ),
}


def cmd_check_frozen(_args: argparse.Namespace) -> None:
    report = verify_frozen_config_parity()
    print(json.dumps(report, indent=2))
    if not report["disk_file_checked"]:
        raise SystemExit(1)


def cmd_fuse_pair(args: argparse.Namespace) -> None:
    try:
        from PIL import Image
    except ImportError as err:
        raise ImportError("Pillow is required to load PNG/TIFF images via CLI") from err

    a = np.asarray(Image.open(args.mod_a).convert("L"), dtype=np.float64) / 255.0
    b = np.asarray(Image.open(args.mod_b).convert("L"), dtype=np.float64) / 255.0
    if args.method == "A5_B2_GF_Ridge":
        runner = GFRidgeModel.from_frozen(source_domain=args.domain)
    elif args.method == "A4_B2_GF_Gated":
        gamma = 0.75 if args.domain in ("brats", "ixi") else 0.25
        kappa = 5.0 if args.domain in ("brats", "ixi") else 3.0
        runner = AblationRunner.from_variant("A4_B2_GF_Gated", gamma=gamma, kappa=kappa)
    elif args.method == "GFF_original":
        runner = GFFOriginalRunner()
    elif args.method == "Patel_original":
        runner = PatelOriginalRunner()
    else:
        controls = build_phase3a_control_runners()
        if args.method not in controls:
            raise KeyError(f"Unknown method: {args.method}")
        runner = controls[args.method]

    fused = runner(a, b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(np.round(np.clip(fused, 0.0, 1.0) * 255.0))).save(args.output)
    metrics = compute_all_metrics(a, b, fused)
    print(json.dumps({"output": str(args.output), "method": args.method, "domain": args.domain, "metrics": metrics}, indent=2))


def cmd_timing(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(20261201)
    h = args.size
    a = np.clip(rng.random((h, h)), 0.0, 1.0)
    b = np.clip(rng.random((h, h)), 0.0, 1.0)

    runners = {
        "Patel_original": PatelOriginalRunner(),
        "GFF_original": GFFOriginalRunner(),
        "A5_B2_GF_Ridge": GFRidgeModel.from_frozen(source_domain=args.domain),
    }
    report = {
        "hardware": collect_hardware_profile(device_requested="cpu"),
        "image_shape": [h, h],
        "results": {
            name: bench_callable(fn, a, b, warmups=args.warmups, repeats=args.repeats)
            for name, fn in runners.items()
        },
    }
    print(json.dumps(report, indent=2))


def cmd_run_phase(args: argparse.Namespace) -> None:
    script_rel, path_dirs = ARCHIVE_PHASE_SCRIPTS[args.phase]
    script_path = REPO_ROOT / script_rel
    env = os.environ.copy()
    sep = ";" if os.name == "nt" else ":"
    env["PYTHONPATH"] = sep.join(str((REPO_ROOT / d).resolve()) for d in path_dirs)
    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd = [sys.executable, str(script_path), *extra]
    raise SystemExit(subprocess.call(cmd, cwd=str(REPO_ROOT), env=env))


def main() -> None:
    parser = argparse.ArgumentParser(description="GF-Ridge command-line runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check-frozen", help="Verify frozen model config SHA256 and integrity.")
    p_chk.set_defaults(func=cmd_check_frozen)

    p_fuse = sub.add_parser("fuse-pair", help="Fuse a registered grayscale pair using GF-Ridge or baselines.")
    p_fuse.add_argument("--mod-a", type=Path, required=True)
    p_fuse.add_argument("--mod-b", type=Path, required=True)
    p_fuse.add_argument("--output", type=Path, required=True)
    p_fuse.add_argument("--domain", choices=["brats", "harvard", "ixi", "ct_mri"], default="ixi")
    p_fuse.add_argument("--method", default="A5_B2_GF_Ridge")
    p_fuse.set_defaults(func=cmd_fuse_pair)

    p_time = sub.add_parser("benchmark-timing", help="Measure single-thread CPU latency on synthetic pairs.")
    p_time.add_argument("--domain", choices=["brats", "harvard", "ixi", "ct_mri"], default="ixi")
    p_time.add_argument("--size", type=int, default=256)
    p_time.add_argument("--warmups", type=int, default=5)
    p_time.add_argument("--repeats", type=int, default=25)
    p_time.set_defaults(func=cmd_timing)

    p_phase = sub.add_parser("run-phase", help="Invoke an archival experiment runner script with compatible PYTHONPATH.")
    p_phase.add_argument("phase", choices=sorted(ARCHIVE_PHASE_SCRIPTS))
    p_phase.add_argument("extra_args", nargs=argparse.REMAINDER)
    p_phase.set_defaults(func=cmd_run_phase)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
