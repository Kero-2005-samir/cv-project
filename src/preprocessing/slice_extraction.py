"""Selective HTTP Range dataset download and 256x256 axial slice extraction."""

from __future__ import annotations

import json
import os
import re
import struct
import tarfile
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

from .registration import align_and_extract_subject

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
    headers = {"Range": f"bytes={offset}-{offset + length - 1}", "User-Agent": "Python/3.12 GF-Ridge/1.0"}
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
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Python/3.12 GF-Ridge/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        size = int(resp.headers.get("Content-Length", "0"))
        ranges = "bytes" in (resp.headers.get("Accept-Ranges", "") or "").lower()
    return size, ranges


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


def scan_tar_entries_range(url: str, max_members: int = 700) -> list[dict[str, Any]]:
    """Scan a remote POSIX tar archive via HTTP Range requests without downloading payloads."""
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
    work_dir: Path = Path("./data/_scratch"),
    out_dir: Path = Path("./data/ixi"),
) -> dict[str, Any]:
    """Selectively download matched IXI T1/T2 pairs via HTTP Range, register, verify, and cache."""
    manifest_path = out_dir / "ixi_manifest.json"
    if manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid_inc = [e for e in mf.get("included", []) if Path(e["npz_path"]).exists()]
        if len(valid_inc) >= target_subjects:
            return mf
    else:
        mf = {
            "dataset": "IXI_T1_T2",
            "provenance": "https://brain-development.org/ixi-dataset/ (IXI-T1.tar & IXI-T2.tar, CC BY-SA 3.0)",
            "included": [],
            "excluded": [],
        }

    done_ids = {e["case_id"] for e in mf["included"]} | {e["case_id"] for e in mf["excluded"]}
    t1_entries = scan_tar_entries_range(IXI_T1_URL, max_members=650)
    t2_entries = scan_tar_entries_range(IXI_T2_URL, max_members=650)

    def _sid(fname: str) -> str | None:
        m = re.search(r"(IXI\d+)", fname)
        return m.group(1) if m else None

    t1_map = {sid: e for e in t1_entries if (sid := _sid(e["name"])) is not None}
    t2_map = {sid: e for e in t2_entries if (sid := _sid(e["name"])) is not None}
    matched_ids = sorted(set(t1_map) & set(t2_map))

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
            else:
                mf["excluded"].append(rec)
        except Exception as err:
            mf["excluded"].append({"case_id": sid, "status": "excluded", "reason": f"Download/parse error: {err}"})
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
    work_dir: Path = Path("./data/_scratch"),
    out_dir: Path = Path("./data/ct_mri"),
) -> dict[str, Any]:
    """Selectively extract paired Head CT-MRI subjects from Zenodo 17486320, register, verify, and cache."""
    manifest_path = out_dir / "ct_mri_manifest.json"
    if manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid_inc = [e for e in mf.get("included", []) if Path(e["npz_path"]).exists()]
        if len(valid_inc) >= target_subjects:
            return mf
    else:
        mf = {
            "dataset": "Zenodo_17486320_Head_CT_MRI",
            "provenance": "https://zenodo.org/records/17486320 (Paired Head CT-MRI Dataset, Sun Yat-sen Univ.)",
            "included": [],
            "excluded": [],
        }

    done_ids = {e["case_id"] for e in mf["included"]} | {e["case_id"] for e in mf["excluded"]}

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

        local_zip: Path | None = None
        z_local_handle: zipfile.ZipFile | None = None
        reader: HttpRangeZipReader | None = None
        try:
            reader = HttpRangeZipReader(zurl)
            entries = reader.list_entries()
        except Exception:
            local_zip = raw_dir / zname
            urllib.request.urlretrieve(zurl, local_zip)
            z_local_handle = zipfile.ZipFile(local_zip, "r")
            entries = [{"filename": zi.filename} for zi in z_local_handle.infolist()]

        paired = _pick_zenodo_subject_files(entries)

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
                    rec = align_and_extract_subject(
                        p_mr, p_ct, "mri", "ct_hu", cid, next_uid, prep_dir / f"{cid}.npz",
                        min_dice=0.70, output_swap=True, use_sitk=True,
                    )
                    if rec["status"] == "included":
                        rec["pathology_group"] = cohort_tag
                        rec["modalities"] = ["CT", "MRI"]
                        mf["included"].append(rec)
                    else:
                        mf["excluded"].append(rec)
                except Exception as err:
                    mf["excluded"].append({"case_id": cid, "status": "excluded", "reason": f"Download/parse error: {err}"})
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
