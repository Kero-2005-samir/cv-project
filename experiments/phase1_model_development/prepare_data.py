"""Prepare normalized grayscale CT/MRI pairs from Medical-image-fusion-dataset-master.

Preserves the dataset's native Train (50 pairs) and Test (15 pairs) partition as
development and held-out test splits, saving compressed [0, 1] NPZ pairs and manifests.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_ROOT = DATA_DIR / "Medical-image-fusion-dataset-master" / "Medical image fusion"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _sort_key(path: Path) -> tuple[int, str]:
    return (0, f"{int(path.stem):08d}") if path.stem.isdigit() else (1, path.stem)


def _list_modality_images(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS], key=_sort_key)


def _prepare_split(
    folder_name: str,
    split_name: str,
    prefix: str,
    uid_offset: int,
) -> tuple[list[dict], list[str], dict[str, int]]:
    ct_dir = RAW_ROOT / folder_name / "CT"
    mri_dir = RAW_ROOT / folder_name / "MRI"
    ct_files = _list_modality_images(ct_dir)
    mri_files = _list_modality_images(mri_dir)

    assert len(ct_files) == len(mri_files) and len(ct_files) > 0, f"Invalid pair count in {folder_name}"
    assert [p.stem for p in ct_files] == [p.stem for p in mri_files], f"Mismatched stems in {folder_name}"

    manifest_rows: list[dict] = []
    case_ids: list[str] = []
    uid_map: dict[str, int] = {}

    for idx, (ct_path, mri_path) in enumerate(zip(ct_files, mri_files), start=1):
        with Image.open(ct_path) as img_ct, Image.open(mri_path) as img_mri:
            ct_arr = np.asarray(img_ct.convert("L"), dtype=np.float32) / 255.0
            mri_arr = np.asarray(img_mri.convert("L"), dtype=np.float32) / 255.0

        assert ct_arr.shape == mri_arr.shape, f"Shape mismatch: {ct_path.name} {ct_arr.shape} vs {mri_arr.shape}"
        assert ct_arr.ndim == 2 and all(d % 2 == 0 for d in ct_arr.shape), f"Even 2D shape required: {ct_path.name}"

        pairs = np.stack([np.stack([ct_arr, mri_arr])], axis=0).astype("float32")
        case_id = f"{prefix}_{idx:02d}"
        case_uid = uid_offset + idx
        np.savez_compressed(
            DATA_DIR / f"{case_id}.npz",
            pairs=pairs,
            source_stem=ct_path.stem,
            modalities=np.array(["CT", "MRI"]),
        )

        ct_bytes = ct_path.read_bytes()
        mri_bytes = mri_path.read_bytes()
        manifest_rows.append(
            {
                "case_id": case_id,
                "split": split_name,
                "case_uid": case_uid,
                "source_ct": str(ct_path.relative_to(RAW_ROOT)).replace("\\", "/"),
                "source_mri": str(mri_path.relative_to(RAW_ROOT)).replace("\\", "/"),
                "shape": list(ct_arr.shape),
                "ct_sha256": hashlib.sha256(ct_bytes).hexdigest(),
                "mri_sha256": hashlib.sha256(mri_bytes).hexdigest(),
                "pair_sha256": hashlib.sha256(ct_bytes + mri_bytes).hexdigest(),
            }
        )
        case_ids.append(case_id)
        uid_map[case_id] = case_uid

    return manifest_rows, case_ids, uid_map


def main() -> None:
    assert RAW_ROOT.exists(), f"Missing dataset folder: {RAW_ROOT}"
    DATA_DIR.mkdir(exist_ok=True)

    for old_npz in DATA_DIR.glob("*.npz"):
        old_npz.unlink()

    dev_rows, dev_ids, dev_uids = _prepare_split("Train", "development", "TRAIN", uid_offset=0)
    test_rows, test_ids, test_uids = _prepare_split("Test", "test", "TEST", uid_offset=100)

    all_rows = dev_rows + test_rows
    pair_hashes = [r["pair_sha256"] for r in all_rows]
    assert len(set(pair_hashes)) == len(pair_hashes), "Duplicate CT/MRI pairs detected across splits"

    manifest_doc = {
        "dataset_name": "Medical-image-fusion-dataset-master (Whole Brain Atlas / AANLIB CT-MRI)",
        "source_dir": str(RAW_ROOT.relative_to(DATA_DIR)).replace("\\", "/"),
        "modalities": {"A": "CT", "B": "MRI"},
        "split_policy": "Preserves repository Train (50 pairs) as development and Test (15 pairs) as held-out test",
        "normalization": "uint8 JPEG grayscale luminance / 255.0 into [0, 1]",
        "cases": all_rows,
    }
    split_doc = {
        "development": dev_ids,
        "test": test_ids,
        "case_uid": {**dev_uids, **test_uids},
    }

    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
    (DATA_DIR / "split.json").write_text(json.dumps(split_doc, indent=2), encoding="utf-8")
    print(
        f"Prepared {len(dev_ids)} development (Train) and {len(test_ids)} test (Test) CT/MRI pairs.",
        flush=True,
    )


if __name__ == "__main__":
    main()
