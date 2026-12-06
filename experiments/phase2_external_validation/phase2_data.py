"""Phase 2: Selective External Data Acquisition, 3D Rigid Registration & QC Verification.

Supports:
1. IXI T1/T2 MRI (https://brain-development.org/ixi-dataset/) via selective HTTP Range
   tar header scanning and per-subject downloading (avoids downloading 8.7 GB in full).
2. Paired Head CT-MRI (https://zenodo.org/records/17486320) via HTTP Range ZIP
   central-directory selective extraction (with streaming archive fallback).
3. Canonical RAS conversion, NIfTI affine resampling + optional SimpleITK 3D Euler
   Mattes Mutual Information registration, pre/post foreground Dice & NMI QC,
   deterministic 256x256 axial slicing, exclusion logging, and atomic resume manifests.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import tarfile
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_fill_holes, zoom

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import nmi

DEFAULT_WORK_DIR = REPO_ROOT / "data" / "_scratch"
DEFAULT_OUT_DIR = REPO_ROOT / "data"

IXI_BASE = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI"
IXI_T1_URL = f"{IXI_BASE}/IXI-T1.tar"
IXI_T2_URL = f"{IXI_BASE}/IXI-T2.tar"
ZENODO_API_URL = "https://zenodo.org/api/records/17486320"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _http_range_read(url: str, offset: int, length: int, timeout: int = 45, retries: int = 3) -> bytes:
    headers = {"Range": f"bytes={offset}-{offset + length - 1}", "User-Agent": "Python/3.12 Phase2Research/1.0"}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) != length:
                raise IOError(f"Expected {length} bytes at offset {offset}, got {len(data)}")
            return data
        except Exception as err:
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Range read failed for {url} [{offset}:{offset + length}]: {last_err}")


def _http_head_size(url: str, timeout: int = 25) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Python/3.12 Phase2Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        size = int(resp.headers.get("Content-Length", "0"))
        ranges = "bytes" in (resp.headers.get("Accept-Ranges", "") or "").lower()
    return size, ranges


# ---------------------------------------------------------------------------
# Pure-Python HTTP Range ZIP Selective Extractor (for Zenodo archives)
# ---------------------------------------------------------------------------
class HttpRangeZipReader:
    """List entries and selectively download members from a remote .zip via HTTP Range."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.total_size, self.supports_range = _http_head_size(url)
        if not self.supports_range or self.total_size <= 22:
            raise RuntimeError(f"Remote ZIP does not advertise HTTP Range support: {url}")

    def list_entries(self) -> list[dict[str, Any]]:
        tail_len = min(self.total_size, 65536 + 22)
        tail = _http_range_read(self.url, self.total_size - tail_len, tail_len)
        eocd_idx = tail.rfind(b"PK\x05\x06")
        if eocd_idx < 0:
            raise RuntimeError("ZIP End-of-Central-Directory signature not found")
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd_idx : eocd_idx + 22])

        # Handle ZIP64 EOCD locator if present
        if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
            loc_idx = eocd_idx - 20
            if loc_idx >= 0 and tail[loc_idx : loc_idx + 4] == b"PK\x06\x07":
                _, _, z64_off, _ = struct.unpack("<4sIQI", tail[loc_idx : loc_idx + 20])
                z64 = _http_range_read(self.url, z64_off, 56)
                _, _, _, _, _, _, _, _, cd_size, cd_offset = struct.unpack("<4sQHHIIQQQQ", z64)

        cd_bytes = _http_range_read(self.url, cd_offset, cd_size, timeout=90)
        pos = 0
        entries: list[dict[str, Any]] = []
        while pos < len(cd_bytes):
            if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
                break
            vals = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])
            comp_method = vals[5]
            comp_size = vals[9]
            uncomp_size = vals[10]
            name_len, extra_len, cmt_len = vals[11], vals[12], vals[13]
            local_off = vals[16]
            fname = cd_bytes[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
            extra = cd_bytes[pos + 46 + name_len : pos + 46 + name_len + extra_len]

            # Parse ZIP64 extra field (tag 0x0001) when any 32-bit field is 0xFFFFFFFF
            if 0xFFFFFFFF in (comp_size, uncomp_size, local_off):
                ep = 0
                while ep + 4 <= len(extra):
                    eid, esz = struct.unpack("<HH", extra[ep : ep + 4])
                    edata = extra[ep + 4 : ep + 4 + esz]
                    if eid == 0x0001:
                        u_pos = 0
                        if uncomp_size == 0xFFFFFFFF:
                            uncomp_size = struct.unpack("<Q", edata[u_pos : u_pos + 8])[0]
                            u_pos += 8
                        if comp_size == 0xFFFFFFFF:
                            comp_size = struct.unpack("<Q", edata[u_pos : u_pos + 8])[0]
                            u_pos += 8
                        if local_off == 0xFFFFFFFF:
                            local_off = struct.unpack("<Q", edata[u_pos : u_pos + 8])[0]
                            u_pos += 8
                    ep += 4 + esz

            entries.append(
                {
                    "filename": fname,
                    "compress_type": comp_method,
                    "compress_size": int(comp_size),
                    "file_size": int(uncomp_size),
                    "local_header_offset": int(local_off),
                }
            )
            pos += 46 + name_len + extra_len + cmt_len
        return entries

    def read_member(self, entry: dict[str, Any]) -> bytes:
        lh = _http_range_read(self.url, entry["local_header_offset"], 30)
        if lh[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Bad ZIP local header for {entry['filename']}")
        _, _, _, _, _, _, _, _, _, fname_len, extra_len = struct.unpack("<4sHHHHHIIIHH", lh)
        payload_off = entry["local_header_offset"] + 30 + fname_len + extra_len
        raw = _http_range_read(self.url, payload_off, entry["compress_size"], timeout=120)
        if entry["compress_type"] == zipfile.ZIP_STORED:
            return raw
        if entry["compress_type"] == zipfile.ZIP_DEFLATED:
            return zlib.decompress(raw, -zlib.MAX_WBITS)
        raise RuntimeError(f"Unsupported ZIP compression method: {entry['compress_type']}")


# ---------------------------------------------------------------------------
# 3D Alignment, Registration Verification & Deterministic 256x256 Slicing
# ---------------------------------------------------------------------------
def _foreground_mask(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "ct_hu":
        m = arr > -200.0
    else:
        pos = arr[arr > 0]
        if pos.size < 100:
            return np.zeros_like(arr, dtype=bool)
        thresh = max(1e-6, 0.08 * float(np.percentile(pos, 99.0)))
        m = arr > thresh
    # Fill 2D holes per axial slice cleanly
    out = np.empty_like(m, dtype=bool)
    for z in range(m.shape[2]):
        out[:, :, z] = binary_fill_holes(m[:, :, z])
    return out


def _mask_dice(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.sum(m1 & m2))
    total = int(np.sum(m1) + np.sum(m2))
    return float(2.0 * inter / total) if total > 0 else 0.0


def _normalize_intensity(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "ct_hu":
        # Clinical head CT window [-100, +300] HU -> [0, 1] preserving brain tissue & cranial bone
        return np.clip((arr + 100.0) / 400.0, 0.0, 1.0)
    pos = arr[arr > 0]
    if pos.size == 0:
        return np.zeros_like(arr, dtype=np.float64)
    scale = float(np.percentile(pos, 99.5))
    return np.clip(arr / max(scale, 1e-8), 0.0, 1.0)


def _resample_moving_to_ref(ref_img: nib.Nifti1Image, mov_img: nib.Nifti1Image, use_sitk: bool = True) -> tuple[np.ndarray, str]:
    """Resample moving canonical RAS image to ref voxel grid; refine rigidly if SimpleITK is available."""
    ref_arr = ref_img.get_fdata(dtype=np.float64)
    mov_arr = mov_img.get_fdata(dtype=np.float64)

    # First exact NIfTI world-affine resampling via scipy.ndimage.affine_transform
    mapping = np.linalg.inv(mov_img.affine) @ ref_img.affine
    mov_affine_aligned = affine_transform(
        mov_arr,
        matrix=mapping[:3, :3],
        offset=mapping[:3, 3],
        output_shape=ref_arr.shape,
        order=1,
        mode="constant",
        cval=float(np.min(mov_arr)),
    )
    method_used = "nibabel_world_affine"

    if not use_sitk:
        return mov_affine_aligned, method_used

    try:
        import SimpleITK as sitk  # optional in local minimal venv, installed on Colab
    except ImportError:
        return mov_affine_aligned, method_used

    try:
        ref_sitk = sitk.GetImageFromArray(np.transpose(ref_arr.astype(np.float32), (2, 1, 0)))
        mov_sitk = sitk.GetImageFromArray(np.transpose(mov_affine_aligned.astype(np.float32), (2, 1, 0)))
        spacing = tuple(float(x) for x in ref_img.header.get_zooms()[:3])
        ref_sitk.SetSpacing(spacing)
        mov_sitk.SetSpacing(spacing)

        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.15, 20261201)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=1.0,
            minStep=1e-3,
            numberOfIterations=60,
            relaxationFactor=0.5,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        init_tx = sitk.Euler3DTransform()
        reg.SetInitialTransform(init_tx, inPlace=False)
        reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
        reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

        final_tx = reg.Execute(ref_sitk, mov_sitk)
        out_sitk = sitk.Resample(
            mov_sitk,
            ref_sitk,
            final_tx,
            sitk.sitkLinear,
            float(np.min(mov_affine_aligned)),
            sitk.sitkFloat32,
        )
        mov_rigid = np.transpose(sitk.GetArrayFromImage(out_sitk).astype(np.float64), (2, 1, 0))
        return mov_rigid, "nibabel_affine+SimpleITK_Euler3D_MI"
    except Exception:
        return mov_affine_aligned, "nibabel_world_affine_fallback"


def _fit_slice_256(img2d: np.ndarray, target_hw: int = 256) -> np.ndarray:
    """Deterministically aspect-preserving fit/crop/pad a 2D slice into (256, 256)."""
    h, w = img2d.shape
    if max(h, w) > target_hw:
        scale = float(target_hw) / float(max(h, w))
        img2d = zoom(img2d, zoom=(scale, scale), order=1)
        h, w = img2d.shape
    out = np.zeros((target_hw, target_hw), dtype=np.float32)
    y0 = (target_hw - h) // 2
    x0 = (target_hw - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = img2d.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def align_and_extract_subject(
    ref_path: Path,
    mov_path: Path,
    ref_mode: str,
    mov_mode: str,
    case_id: str,
    uid: int,
    out_npz: Path,
    min_dice: float = 0.75,
    output_swap: bool = False,
    use_sitk: bool = True,
) -> dict[str, Any]:
    """Load 3D pair, align moving->ref, verify Dice/NMI QC, and save (3, 2, 256, 256) NPZ."""
    ref_raw = nib.load(str(ref_path))
    mov_raw = nib.load(str(mov_path))
    ref_can = nib.as_closest_canonical(ref_raw)
    mov_can = nib.as_closest_canonical(mov_raw)

    ref_arr = ref_can.get_fdata(dtype=np.float64)
    if ref_arr.ndim != 3 or mov_can.ndim != 3:
        return {"case_id": case_id, "status": "excluded", "reason": f"Non-3D volume shapes {ref_arr.shape} / {mov_can.shape}"}
    if not np.isfinite(ref_arr).all() or not np.isfinite(mov_can.get_fdata(dtype=np.float64)).all():
        return {"case_id": case_id, "status": "excluded", "reason": "Non-finite voxels"}

    mov_aligned, reg_method = _resample_moving_to_ref(ref_can, mov_can, use_sitk=use_sitk)
    mask_ref = _foreground_mask(ref_arr, ref_mode)
    mask_mov = _foreground_mask(mov_aligned, mov_mode)
    dice = _mask_dice(mask_ref, mask_mov)

    overlap_per_z = np.sum(mask_ref & mask_mov, axis=(0, 1))
    valid_z = np.where(overlap_per_z > 200)[0]
    if valid_z.size < 20:
        return {
            "case_id": case_id,
            "status": "excluded",
            "reason": f"Insufficient overlapping axial slices ({int(valid_z.size)} < 20)",
            "post_reg_dice": round(dice, 4),
        }
    if dice < min_dice:
        return {
            "case_id": case_id,
            "status": "excluded",
            "reason": f"Post-registration Dice {dice:.3f} < {min_dice:.2f}",
            "post_reg_dice": round(dice, 4),
        }

    norm_ref = _normalize_intensity(ref_arr, ref_mode)
    norm_mov = _normalize_intensity(mov_aligned, mov_mode)
    ch0_vol, ch1_vol = (norm_mov, norm_ref) if output_swap else (norm_ref, norm_mov)

    z0, z1 = int(valid_z.min()), int(valid_z.max())
    slices = [int(round(z0 + f * (z1 - z0))) for f in (0.35, 0.50, 0.65)]
    mid_nmi = float(nmi(_fit_slice_256(np.rot90(ch0_vol[:, :, slices[1]])), _fit_slice_256(np.rot90(ch1_vol[:, :, slices[1]]))))

    pairs = np.stack(
        [
            np.stack(
                [
                    _fit_slice_256(np.rot90(ch0_vol[:, :, z])),
                    _fit_slice_256(np.rot90(ch1_vol[:, :, z])),
                ],
                axis=0,
            )
            for z in slices
        ],
        axis=0,
    ).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, pairs=pairs, slices=np.array(slices, dtype=np.int32))
    return {
        "case_id": case_id,
        "uid": int(uid),
        "status": "included",
        "npz_path": str(out_npz),
        "reg_method": reg_method,
        "post_reg_dice": round(dice, 4),
        "mid_slice_nmi": round(mid_nmi, 4),
        "slices": slices,
        "ref_shape": list(ref_arr.shape),
        "mov_shape": list(mov_can.shape),
    }


# ---------------------------------------------------------------------------
# Selective Downloaders for IXI and Zenodo 17486320
# ---------------------------------------------------------------------------
def _scan_tar_entries_range(url: str, max_members: int = 700) -> list[dict[str, Any]]:
    size, supports_range = _http_head_size(url)
    if not supports_range:
        raise RuntimeError(f"Server does not support HTTP Range for {url}")
    entries: list[dict[str, Any]] = []
    offset = 0
    empty_blocks = 0
    while len(entries) < max_members and offset + 512 <= size:
        hdr = _http_range_read(url, offset, 512, timeout=20)
        if hdr == b"\x00" * 512:
            empty_blocks += 1
            if empty_blocks >= 2:
                break
            offset += 512
            continue
        empty_blocks = 0
        ti = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
        payload_off = offset + 512
        next_off = payload_off + ((ti.size + 511) // 512) * 512
        name = ti.name.replace("\\", "/")
        if ti.isfile() and "/._" not in name and not Path(name).name.startswith("._"):
            entries.append({"name": name, "offset": payload_off, "size": int(ti.size)})
        offset = next_off
    return entries


def prepare_ixi_cohort(
    target_subjects: int = 35,
    work_dir: Path = DEFAULT_WORK_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Selectively download matched IXI T1/T2 pairs via HTTP Range, register, verify, and cache."""
    manifest_path = out_dir / "ixi_manifest.json"
    if manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid_inc = [e for e in mf.get("included", []) if Path(e["npz_path"]).exists()]
        if len(valid_inc) >= target_subjects:
            print(f"[IXI] Resumed complete manifest with {len(valid_inc)} verified subjects.", flush=True)
            return mf
    else:
        mf = {
            "dataset": "IXI_T1_T2",
            "provenance": "https://brain-development.org/ixi-dataset/ (IXI-T1.tar & IXI-T2.tar, CC BY-SA 3.0)",
            "included": [],
            "excluded": [],
        }

    done_ids = {e["case_id"] for e in mf["included"]} | {e["case_id"] for e in mf["excluded"]}
    print("[IXI] Indexing T1 & T2 tar headers via HTTP Range (selective download)...", flush=True)
    t1_entries = _scan_tar_entries_range(IXI_T1_URL, max_members=650)
    t2_entries = _scan_tar_entries_range(IXI_T2_URL, max_members=650)

    def _sid(fname: str) -> str | None:
        m = re.search(r"(IXI\d+)", fname)
        return m.group(1) if m else None

    t1_map = {sid: e for e in t1_entries if (sid := _sid(e["name"])) is not None}
    t2_map = {sid: e for e in t2_entries if (sid := _sid(e["name"])) is not None}
    matched_ids = sorted(set(t1_map) & set(t2_map))
    print(f"[IXI] Found {len(matched_ids)} matched T1/T2 pairs in initial tar index.", flush=True)

    raw_dir = work_dir / "raw_ixi"
    prep_dir = out_dir / "preprocessed" / "ixi"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for sid in matched_ids:
        if len(mf["included"]) >= target_subjects:
            break
        if sid in done_ids:
            continue

        uid = int(sid.replace("IXI", ""))
        p_t1 = raw_dir / f"{sid}_T1.nii.gz"
        p_t2 = raw_dir / f"{sid}_T2.nii.gz"
        try:
            if not p_t1.exists():
                p_t1.write_bytes(_http_range_read(IXI_T1_URL, t1_map[sid]["offset"], t1_map[sid]["size"], timeout=120))
            if not p_t2.exists():
                p_t2.write_bytes(_http_range_read(IXI_T2_URL, t2_map[sid]["offset"], t2_map[sid]["size"], timeout=120))

            rec = align_and_extract_subject(
                p_t1, p_t2, "mri", "mri", sid, uid, prep_dir / f"{sid}.npz", min_dice=0.75, output_swap=False, use_sitk=True
            )
            if rec["status"] == "included":
                rec["source_site"] = Path(t1_map[sid]["name"]).name.split("-")[1] if "-" in t1_map[sid]["name"] else "unknown"
                mf["included"].append(rec)
                print(f"  [IXI OK {len(mf['included'])}/{target_subjects}] {sid} dice={rec['post_reg_dice']} nmi={rec['mid_slice_nmi']}", flush=True)
            else:
                mf["excluded"].append(rec)
                print(f"  [IXI EXCLUDED] {sid}: {rec['reason']}", flush=True)
        except Exception as err:
            mf["excluded"].append({"case_id": sid, "status": "excluded", "reason": f"Download/parse error: {err}"})
            print(f"  [IXI ERR] {sid}: {err}", flush=True)
        finally:
            for p in (p_t1, p_t2):
                if p.exists():
                    p.unlink()
        _atomic_write_json(manifest_path, mf)
    return mf


def _pick_zenodo_subject_files(entries: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Group Zenodo Paired Head CT-MRI files by patient ID, selecting CT-BRAIN & T1/T1C NIfTIs."""
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for e in entries:
        fn = e["filename"].replace("\\", "/")
        low = fn.lower()
        if not (low.endswith(".nii.gz") or low.endswith(".nii")):
            continue
        if "/._" in fn or Path(fn).name.startswith("._"):
            continue
        parts = [p for p in fn.split("/") if p]
        subj = next((p for p in parts if re.search(r"(sub|pat|case|p\d|\d{3,})", p, re.I)), parts[-2] if len(parts) >= 2 else None)
        if subj is None:
            continue
        d = grouped.setdefault(subj, {})
        base = Path(fn).name.lower()
        if "ct" in base and ("brain" in base or "soft" in base or "ct_b" not in d):
            if "bone" not in base or "ct" not in d:
                d["ct"] = e
        elif "t1" in base or "mr" in base:
            if "t1c" in base or "mprage" in base or "mr" not in d:
                d["mr"] = e
    return {k: v for k, v in grouped.items() if "ct" in v and "mr" in v}


def prepare_ct_mri_cohort(
    target_subjects: int = 35,
    work_dir: Path = DEFAULT_WORK_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Selectively extract paired Head CT-MRI subjects from Zenodo 17486320, register, verify, and cache."""
    manifest_path = out_dir / "ct_mri_manifest.json"
    if manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid_inc = [e for e in mf.get("included", []) if Path(e["npz_path"]).exists()]
        if len(valid_inc) >= target_subjects:
            print(f"[CT-MRI] Resumed complete manifest with {len(valid_inc)} verified subjects.", flush=True)
            return mf
    else:
        mf = {
            "dataset": "Zenodo_17486320_Head_CT_MRI",
            "provenance": "https://zenodo.org/records/17486320 (Paired Head CT-MRI Dataset, Sun Yat-sen Univ.)",
            "included": [],
            "excluded": [],
        }

    done_ids = {e["case_id"] for e in mf["included"]} | {e["case_id"] for e in mf["excluded"]}

    # Query Zenodo API for direct archive links (with deterministic fallback list)
    try:
        req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": "Python/3.12", "Accept": "application/json"})
        zrec = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        zip_files = [f for f in zrec.get("files", []) if f.get("key", "").endswith(".zip")]
        zip_files.sort(key=lambda f: int(f.get("size", 0)))
    except Exception:
        zip_files = [
            {"key": k, "links": {"self": f"https://zenodo.org/records/17486320/files/{k}?download=1"}}
            for k in ("cerebrovascular-disease.zip", "meningioma.zip", "vestibular-schwannoma.zip", "pituitary-tumor.zip")
        ]

    raw_dir = work_dir / "raw_ct_mri"
    prep_dir = out_dir / "preprocessed" / "ct_mri"
    raw_dir.mkdir(parents=True, exist_ok=True)

    next_uid = len(mf["included"]) + len(mf["excluded"]) + 1
    for zf in zip_files:
        if len(mf["included"]) >= target_subjects:
            break
        zname = zf["key"]
        zurl = zf["links"]["self"]
        cohort_tag = zname.replace(".zip", "")
        print(f"[CT-MRI] Indexing remote ZIP central directory: {zname}...", flush=True)

        local_zip: Path | None = None
        z_local_handle: zipfile.ZipFile | None = None
        reader: HttpRangeZipReader | None = None
        try:
            reader = HttpRangeZipReader(zurl)
            entries = reader.list_entries()
        except Exception as range_err:
            print(f"[CT-MRI] HTTP Range unavailable ({range_err}); falling back to archive download in {raw_dir}...", flush=True)
            local_zip = raw_dir / zname
            urllib.request.urlretrieve(zurl, local_zip)
            z_local_handle = zipfile.ZipFile(local_zip, "r")
            entries = [{"filename": zi.filename} for zi in z_local_handle.infolist()]

        paired = _pick_zenodo_subject_files(entries)
        print(f"[CT-MRI] {zname}: {len(paired)} paired CT+MRI subjects indexed.", flush=True)

        try:
            for subj_key in sorted(paired):
                if len(mf["included"]) >= target_subjects:
                    break
                cid = f"{cohort_tag}__{subj_key}"
                if cid in done_ids:
                    continue

                ct_e = paired[subj_key]["ct"]
                mr_e = paired[subj_key]["mr"]
                ext_ct = ".nii.gz" if ct_e["filename"].endswith(".nii.gz") else ".nii"
                ext_mr = ".nii.gz" if mr_e["filename"].endswith(".nii.gz") else ".nii"
                p_ct = raw_dir / f"{cid}_CT{ext_ct}"
                p_mr = raw_dir / f"{cid}_MR{ext_mr}"
                try:
                    if reader is not None:
                        p_ct.write_bytes(reader.read_member(ct_e))
                        p_mr.write_bytes(reader.read_member(mr_e))
                    else:
                        assert z_local_handle is not None
                        p_ct.write_bytes(z_local_handle.read(ct_e["filename"]))
                        p_mr.write_bytes(z_local_handle.read(mr_e["filename"]))
                    # Register CT (moving) onto high-res 3D MPRAGE T1 (ref); swap channels so ch0=CT, ch1=MRI
                    rec = align_and_extract_subject(
                        p_mr, p_ct, "mri", "ct_hu", cid, next_uid, prep_dir / f"{cid}.npz",
                        min_dice=0.70, output_swap=True, use_sitk=True,
                    )
                    if rec["status"] == "included":
                        rec["pathology_group"] = cohort_tag
                        rec["modalities"] = ["CT", "MRI"]
                        mf["included"].append(rec)
                        print(
                            f"  [CT-MRI OK {len(mf['included'])}/{target_subjects}] {cid} dice={rec['post_reg_dice']} nmi={rec['mid_slice_nmi']}",
                            flush=True,
                        )
                    else:
                        mf["excluded"].append(rec)
                        print(f"  [CT-MRI EXCLUDED] {cid}: {rec['reason']}", flush=True)
                except Exception as err:
                    mf["excluded"].append({"case_id": cid, "status": "excluded", "reason": f"Download/parse error: {err}"})
                    print(f"  [CT-MRI ERR] {cid}: {err}", flush=True)
                finally:
                    for p in (p_ct, p_mr):
                        if p.exists():
                            p.unlink()
                next_uid += 1
                _atomic_write_json(manifest_path, mf)
        finally:
            if z_local_handle is not None:
                z_local_handle.close()
            if local_zip is not None and local_zip.exists():
                local_zip.unlink()
    return mf


def main() -> None:
    """CLI entry point for selective IXI and Zenodo CT-MRI dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Selective HTTP-Range external dataset acquisition and registration (Phase 2)."
    )
    parser.add_argument(
        "--dataset",
        choices=("ixi", "ct_mri", "all"),
        default=None,
        help="Cohort to download and preprocess; omit to print configuration defaults.",
    )
    parser.add_argument("--target-subjects", type=int, default=35, help="Subjects to acquire (default: 35).")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Scratch directory.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory root.")
    args = parser.parse_args()

    if args.dataset is None:
        print(
            json.dumps(
                {
                    "work_dir": str(args.work_dir),
                    "out_dir": str(args.out_dir),
                    "target_subjects": args.target_subjects,
                    "note": "Pass --dataset ixi|ct_mri|all to download external cohorts.",
                },
                indent=2,
            )
        )
        return
    if args.dataset in ("ixi", "all"):
        prepare_ixi_cohort(target_subjects=args.target_subjects, work_dir=args.work_dir, out_dir=args.out_dir)
    if args.dataset in ("ct_mri", "all"):
        prepare_ct_mri_cohort(target_subjects=args.target_subjects, work_dir=args.work_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
