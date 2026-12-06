"""CLI helper to verify cohort manifests and selectively download external IXI / CT-MRI datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import prepare_ct_mri_cohort, prepare_ixi_cohort


def verify_manifests(manifests_dir: Path) -> None:
    """Validate that all bundled cohort manifests and split definitions are readable and intact."""
    expected_files = [
        "harvard_manifest.json",
        "harvard_split.json",
        "brats_manifest.json",
        "brats_split.json",
        "brats_dataset.json",
        "brats_confirmatory_manifest.json",
        "brats_confirmatory_split.json",
        "ixi_manifest.json",
        "ct_mri_manifest.json",
    ]
    for name in expected_files:
        p = manifests_dir / name
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty manifest: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if name in ("ixi_manifest.json", "ct_mri_manifest.json"):
            inc = data.get("included", [])
            print(f"  [OK] {name}: {len(inc)} included, {len(data.get('excluded', []))} excluded")
        else:
            print(f"  [OK] {name}: loaded ({len(data)} top-level keys)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify manifests or selectively acquire external neuroimaging cohorts.")
    parser.add_argument("--verify-manifests", action="store_true", help="Validate local cohort manifest JSON files only.")
    parser.add_argument("--dataset", choices=["ixi", "ct_mri", "all"], default=None, help="External dataset to download.")
    parser.add_argument("--target-subjects", type=int, default=35, help="Subjects to extract per cohort (default: 35).")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data", help="Destination data root.")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data" / "_scratch", help="Temporary download scratch dir.")
    args = parser.parse_args()

    manifests_dir = REPO_ROOT / "data" / "manifests"
    if args.verify_manifests or args.dataset is None:
        print(f"Verifying manifests in {manifests_dir}:")
        verify_manifests(manifests_dir)
        if args.dataset is None:
            print("\nNote: Internal Harvard Whole Brain Atlas & MSD BraTS scans must be acquired under their")
            print("upstream data licenses (see data/README.md). Pass --dataset ixi|ct_mri|all to fetch external scans.")
            return

    if args.dataset in ("ixi", "all"):
        print("Downloading and preprocessing IXI T1/T2 cohort...")
        prepare_ixi_cohort(target_subjects=args.target_subjects, work_dir=args.work_dir, out_dir=args.out_dir / "ixi")

    if args.dataset in ("ct_mri", "all"):
        print("Downloading and preprocessing Zenodo 17486320 Paired Head CT-MRI cohort...")
        prepare_ct_mri_cohort(target_subjects=args.target_subjects, work_dir=args.work_dir, out_dir=args.out_dir / "ct_mri")


if __name__ == "__main__":
    main()
