"""Download and preprocess a disjoint confirmatory BraTS cohort from MSD Task01_BrainTumour.

Streams only tar headers via HTTP Range requests to skip the 24 subjects already
present in data_brats/manifest.json, then downloads the next N unseen subjects in
parallel and preprocesses them identically to data_brats (RAS canonical orientation,
T1=ch1, T2=ch3, 99.5th percentile nonzero scaling, 35%/50%/65% brain axial slices).

Outputs strictly to data_brats_confirmatory/ without touching data_brats/ or data/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
EXISTING_MANIFEST = ROOT / "data_brats" / "manifest.json"
OUT_DIR = ROOT / "data_brats_confirmatory"
TAR_URL = "https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar"


def _range_read(offset: int, length: int, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        TAR_URL,
        headers={"Range": f"bytes={offset}-{offset + length - 1}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if len(data) != length:
        raise IOError(f"Short HTTP range read at {offset}: expected {length}, got {len(data)}")
    return data


def _scan_disjoint_members(exclude_subjects: set[str], n_needed: int) -> list[dict]:
    """Walk POSIX tar headers via 512-byte HTTP Range requests until N unseen subjects are indexed."""
    found: list[dict] = []
    offset = 0
    empty_blocks = 0

    while len(found) < n_needed:
        hdr = _range_read(offset, 512, timeout=20)
        if hdr == b"\x00" * 512:
            empty_blocks += 1
            if empty_blocks >= 2:
                break
            offset += 512
            continue
        empty_blocks = 0

        ti = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
        payload_offset = offset + 512
        next_offset = payload_offset + ((ti.size + 511) // 512) * 512

        name = ti.name.replace("\\", "/")
        # Skip directories, AppleDouble metadata files (._*), and PAX headers
        if (
            ti.isfile()
            and name.startswith("Task01_BrainTumour/imagesTr/")
            and "/._" not in name
            and name.endswith(".nii.gz")
        ):
            subj = Path(name).name.replace(".nii.gz", "")
            if subj not in exclude_subjects:
                found.append(
                    {
                        "subject": subj,
                        "archive_member": name,
                        "payload_offset": payload_offset,
                        "size": int(ti.size),
                    }
                )
        offset = next_offset
        if offset > 7_600_000_000:
            break
    return found


def _download_and_extract_one(args: tuple[dict, set[str]]) -> dict:
    item, existing_hashes = args
    subj = item["subject"]
    npz_path = OUT_DIR / f"{subj}.npz"

    raw = _range_read(item["payload_offset"], item["size"], timeout=120)
    sha = hashlib.sha256(raw).hexdigest()
    if sha in existing_hashes:
        raise RuntimeError(f"Duplicate SHA256 detected for {subj}: {sha}")

    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tf:
        tf.write(raw)
        tmp_path = Path(tf.name)

    try:
        img = nib.as_closest_canonical(nib.load(str(tmp_path)))
        arr = img.get_fdata(dtype=np.float32)
        t1 = arr[:, :, :, 1]
        t2 = arr[:, :, :, 3]
        nz = np.where((t1 > 0) | (t2 > 0))[2]
        if len(nz) < 10:
            raise RuntimeError(f"Insufficient nonzero brain slices in {subj}")
        z0, z1 = int(nz.min()), int(nz.max())
        slices = [int(round(z0 + f * (z1 - z0))) for f in (0.35, 0.50, 0.65)]
        s1 = float(np.percentile(t1[t1 > 0], 99.5))
        s2 = float(np.percentile(t2[t2 > 0], 99.5))
        if s1 <= 0.0 or s2 <= 0.0:
            raise RuntimeError(f"Invalid positive scale in {subj}: {s1}, {s2}")

        pairs = np.stack(
            [
                np.stack(
                    [np.clip(t1[:, :, z] / s1, 0.0, 1.0), np.clip(t2[:, :, z] / s2, 0.0, 1.0)],
                    axis=0,
                )
                for z in slices
            ],
            axis=0,
        ).astype("float32")

        assert pairs.shape == (3, 2, 240, 240), f"Unexpected shape {pairs.shape} for {subj}"
        np.savez_compressed(
            npz_path,
            pairs=pairs,
            slices=np.array(slices, dtype=np.int32),
            affine=img.affine,
        )
        return {
            "subject": subj,
            "archive_member": item["archive_member"],
            "sha256": sha,
            "shape": list(arr.shape),
            "slices": slices,
            "scales": [s1, s2],
            "axis_codes": list(nib.aff2axcodes(img.affine)),
            "split": "confirmatory",
        }
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def ensure_confirmatory_cohort(n_subjects: int = 16, jobs: int = 6) -> Path:
    """Ensure at least `n_subjects` disjoint confirmatory BraTS subjects exist on disk."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_manifest = json.loads(EXISTING_MANIFEST.read_text(encoding="utf-8"))
    existing_subjects = {s["subject"] for s in existing_manifest["subjects"]}
    existing_hashes = {s["sha256"] for s in existing_manifest["subjects"]}

    conf_manifest_path = OUT_DIR / "manifest.json"
    conf_split_path = OUT_DIR / "split.json"

    cached_entries: list[dict] = []
    if conf_manifest_path.exists():
        cm = json.loads(conf_manifest_path.read_text(encoding="utf-8"))
        for entry in cm.get("subjects", []):
            sid = entry["subject"]
            if (OUT_DIR / f"{sid}.npz").exists() and sid not in existing_subjects:
                cached_entries.append(entry)

    if len(cached_entries) >= n_subjects:
        selected = sorted(cached_entries[:n_subjects], key=lambda e: e["subject"])
        subj_ids = sorted(e["subject"] for e in selected)
        conf_split_path.write_text(json.dumps({"confirmatory": subj_ids}, indent=2), encoding="utf-8")
        print(f"Confirmatory BraTS cohort ready (cached): {len(subj_ids)} unseen subjects in {OUT_DIR}", flush=True)
        return OUT_DIR

    already_downloaded = {e["subject"] for e in cached_entries}
    need_more = n_subjects - len(cached_entries)
    print(f"Scanning MSD tar headers for {need_more} unseen BraTS confirmatory subjects...", flush=True)
    t0 = time.perf_counter()
    targets = _scan_disjoint_members(existing_subjects | already_downloaded, need_more)
    print(f"Indexed {len(targets)} unseen subjects in {time.perf_counter() - t0:.1f}s.", flush=True)

    t1 = time.perf_counter()
    new_entries: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        for entry in ex.map(_download_and_extract_one, [(it, existing_hashes) for it in targets]):
            new_entries.append(entry)
            print(f"  [CONFIRMATORY OK] {entry['subject']} slices={entry['slices']}", flush=True)
    print(f"Downloaded and prepared {len(new_entries)} subjects in {time.perf_counter() - t1:.1f}s.", flush=True)

    all_entries = sorted(cached_entries + new_entries, key=lambda e: e["subject"])
    subj_ids = sorted(e["subject"] for e in all_entries)

    assert not (set(subj_ids) & existing_subjects), "Overlap detected with data_brats!"
    assert not ({e["sha256"] for e in all_entries} & existing_hashes), "Hash overlap detected with data_brats!"

    manifest_doc = {
        "source_url": TAR_URL,
        "selection": f"First {len(all_entries)} disjoint imagesTr members after existing data_brats subjects",
        "license": "CC-BY-SA 4.0",
        "channels": {"T1": 1, "T2": 3},
        "subjects": all_entries,
    }
    conf_manifest_path.write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
    conf_split_path.write_text(json.dumps({"confirmatory": subj_ids}, indent=2), encoding="utf-8")
    return OUT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare disjoint confirmatory BraTS subjects.")
    parser.add_argument("--n-subjects", type=int, default=16, help="Number of unseen confirmatory subjects (default: 16)")
    parser.add_argument("--jobs", type=int, default=6, help="Concurrent HTTP download threads (default: 6)")
    args = parser.parse_args()
    ensure_confirmatory_cohort(n_subjects=args.n_subjects, jobs=args.jobs)


if __name__ == "__main__":
    main()
