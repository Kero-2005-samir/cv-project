"""Phase 3B: External Deep Learning Benchmarking for GF-Ridge (A5_B2_GF_Ridge)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import sobel, uniform_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT,
    REPO_ROOT / "experiments" / "phase2_external_validation",
    REPO_ROOT / "experiments" / "phase1_9_ablation_confirmatory",
    REPO_ROOT / "experiments" / "phase1_model_development",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from src.baselines.deep_learning import (
    DEFAULT_DL_METHODS,
    DEFAULT_REPO_SUBDIRS,
    UNAVAILABLE_MODELS,
    DLModelAdapter,
    get_adapter,
    list_provenances,
)
from src.evaluation import (
    BOOTSTRAP_SEED,
    EdgeMetric,
    apply_holm_correction,
    compute_all_metrics,
    nmi,
    paired_stats,
)
from phase2_core import (
    FROZEN_PHASE1_9_CONFIG,
    METRIC_KEYS,
    PHASE2_METHODS,
    SEED_BASE_PHASE2,
    build_phase2_runners,
    corrupt_modality,
    verify_frozen_config_matches_disk,
    verify_numerical_parity_with_phase19,
)

DATASETS: tuple[str, ...] = ("ixi", "ct_mri")
PHASE3A_METHODS: list[str] = ["Bilateral_Patel", "Bilateral_GFF", "NLM_Patel", "NLM_GFF"]
A5_METHOD = "A5_B2_GF_Ridge"
A5_F32_METHOD = "A5_float32_matched"
HYPOTHESIS_METRICS: tuple[str, ...] = ("qabf", "nmi", "ssim", "ms_ssim", "vif", "fmi_grad")
DESCRIPTIVE_METRICS: tuple[str, ...] = ("sf", "entropy")

DEFAULT_REPO_URLS: dict[str, str] = {
    "IFCNN": "https://github.com/uzeful/IFCNN.git",
    "SwinFusion": "https://github.com/Linfeng-Tang/SwinFusion.git",
    "MMIF-CDDFuse": "https://github.com/Zhaozixiang1228/MMIF-CDDFuse.git",
    "MMIF-EMMA": "https://github.com/Zhaozixiang1228/MMIF-EMMA.git",
}


def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, target)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_sha256_obj(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def collect_hardware_info(device_requested: str = "auto") -> dict[str, Any]:
    """Capture CPU, RAM, PyTorch, and GPU hardware details for runtime provenance."""
    info: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "device_requested": device_requested,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_memory_gb"] = round(float(props.total_memory) / (1024 ** 3), 3)
    except Exception as exc:
        info["torch_import_error"] = str(exc)
    return info


def read_pairset(phase2_dir: Path, dataset: str, case_id: str) -> np.ndarray:
    """Read (3, 2, H, W) float64 [0, 1] pair array from cached Phase 2 preprocessed .npz."""
    path = Path(phase2_dir) / "preprocessed" / dataset / f"{case_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed Phase 2 pair file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "pairs" not in archive:
            raise KeyError(f"Expected 'pairs' key inside {path}")
        arr = np.asarray(archive["pairs"], dtype=np.float64)
    if arr.ndim != 4 or arr.shape[1] != 2:
        raise ValueError(f"Unexpected pair array shape {arr.shape} in {path}")
    if np.min(arr) < -1e-6 or np.max(arr) > 1.0 + 1e-6:
        raise ValueError(f"Pair values out of [0, 1] in {path}: [{np.min(arr)}, {np.max(arr)}]")
    return np.clip(arr, 0.0, 1.0)


def corrupted_pair(
    dataset: str,
    entry: dict[str, Any],
    slice_index: int,
    a: np.ndarray,
    b: np.ndarray,
    cond_index: int,
    cond: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic corruption identical to Phase 2 and Phase 3A."""
    offset = 1_000_000 if dataset == "ct_mri" else 0
    seed = SEED_BASE_PHASE2 + offset + int(entry["uid"]) * 1000 + slice_index * 50 + cond_index
    rng = np.random.default_rng(seed)
    an = corrupt_modality(a, cond["modA"][0], cond["modA"][1], rng)
    bn = corrupt_modality(b, cond["modB"][0], cond["modB"][1], rng)
    return an, bn


def validate_rows(
    result: dict[str, Any],
    cid: str,
    conditions: list[dict[str, Any]],
    methods: list[str],
    n_slices: int = 3,
) -> None:
    """Verify exact completeness and finite metric values in a checkpoint dictionary."""
    if result.get("case_id") != cid:
        raise ValueError(f"{cid}: case_id mismatch {result.get('case_id')}")
    expected_n = n_slices * len(conditions) * len(methods)
    for typ in ("clean", "noisy"):
        rows = result.get(typ, [])
        if len(rows) != expected_n:
            raise ValueError(f"{cid}/{typ}: expected {expected_n} rows, found {len(rows)}")
        seen = {(r["slice_index"], r["condition"], r["method"]) for r in rows}
        if len(seen) != expected_n:
            raise ValueError(f"{cid}/{typ}: duplicate or missing condition/slice/method keys")
        for r in rows:
            if r["method"] not in methods:
                raise ValueError(f"{cid}/{typ}: unexpected method {r['method']}")
            for k in METRIC_KEYS:
                if not np.isfinite(r[k]):
                    raise ValueError(f"{cid}/{typ}/{r['method']}: non-finite {k}={r[k]}")


def verify_archived_phase2_scores(
    phase2_dir: Path,
    entries: dict[str, list[dict[str, Any]]],
    phase2_lock: dict[str, Any],
    max_tol: float = 1e-6,
) -> list[dict[str, Any]]:
    """Verify live metric and frozen A5 parity against archived Phase 2 checkpoints."""
    checks: list[dict[str, Any]] = []
    for dataset in DATASETS:
        entry = entries[dataset][0]
        cid = entry["case_id"]
        ckpt_path = Path(phase2_dir) / "checkpoints" / dataset / f"{cid}.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Archived Phase 2 checkpoint missing: {ckpt_path}")
        archived = load_json(ckpt_path)
        conditions = phase2_lock["conditions"][dataset]
        validate_rows(archived, cid, conditions, PHASE2_METHODS)
        pairs = read_pairset(phase2_dir, dataset, cid)
        a, b = pairs[0, 0], pairs[0, 1]
        domain = phase2_lock["transfer_mapping"][dataset]
        a5_runner = dict(build_phase2_runners(domain))[A5_METHOD]
        indexed = {(typ, r["slice_index"], r["condition"], r["method"]): r for typ in ("clean", "noisy") for r in archived[typ]}
        max_err = 0.0
        for cond_idx in (0, min(1, len(conditions) - 1)):
            cond = conditions[cond_idx]
            an, bn = corrupted_pair(dataset, entry, 0, a, b, cond_idx, cond)
            fused = a5_runner(an, bn)
            for typ, ref in (("clean", (a, b)), ("noisy", (an, bn))):
                actual = compute_all_metrics(ref[0], ref[1], fused)
                expected = indexed[typ, 0, cond["name"], A5_METHOD]
                max_err = max(max_err, *(abs(actual[k] - expected[k]) for k in METRIC_KEYS))
        if max_err > max_tol:
            raise RuntimeError(
                f"{dataset}: Archived Phase 2 A5 parity failed (max_error={max_err:.3e} > {max_tol})"
            )
        checks.append({"dataset": dataset, "case_id": cid, "max_absolute_metric_error": float(max_err)})
    return checks


def _resolve_phase3a_checkpoints_dir(phase3a_dir: Path | None) -> Path | None:
    """Resolve Phase 3A checkpoints directory whether user passed results/phase3a or results/phase3a/full."""
    if phase3a_dir is None:
        return None
    p = Path(phase3a_dir)
    for cand in (p / "checkpoints", p.parent / "checkpoints"):
        if (cand / "ixi").exists():
            return cand
    return None


def lock_phase3b_protocol(
    phase2_dir: Path,
    output_dir: Path,
    dl_methods: list[str],
    adapter_infos: list[dict[str, Any]],
    mode: str,
    phase3a_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Verify frozen config/parity and lock the Phase 3B evaluation protocol."""
    disk_check = verify_frozen_config_matches_disk()
    parity_check = verify_numerical_parity_with_phase19()
    p2_lock = load_json(Path(phase2_dir) / "protocol_lock.json")
    if p2_lock["frozen_model_sha256"] != disk_check["sha256"]:
        raise RuntimeError(
            f"Frozen model SHA mismatch vs Phase 2 lock: {disk_check['sha256']} != {p2_lock['frozen_model_sha256']}"
        )
    if int(p2_lock["seed_base"]) != SEED_BASE_PHASE2 or int(p2_lock["bootstrap_seed"]) != BOOTSTRAP_SEED:
        raise RuntimeError("Phase 2 seed constants mismatch protocol_lock.json")

    entries: dict[str, list[dict[str, Any]]] = {}
    for ds in DATASETS:
        manifest = load_json(Path(phase2_dir) / f"{ds}_manifest.json")
        entries[ds] = list(manifest["included"])
        if not entries[ds]:
            raise RuntimeError(f"Empty included cohort in {ds}_manifest.json")

    target_entries = {ds: (entries[ds][:2] if mode == "smoke" else entries[ds]) for ds in DATASETS}
    phase3a_ckpts = _resolve_phase3a_checkpoints_dir(phase3a_dir)
    phase3a_available = phase3a_ckpts is not None
    phase3b_methods = [A5_F32_METHOD] + list(dl_methods)
    lock_payload = {
        "phase": "phase3b_external_dl_benchmarking",
        "mode": mode,
        "locked_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "phase2_frozen_sha256": disk_check["sha256"],
        "seed_base": SEED_BASE_PHASE2,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "transfer_mapping": p2_lock["transfer_mapping"],
        "phase2_methods": list(PHASE2_METHODS),
        "phase3a_included": phase3a_available,
        "phase3a_methods": list(PHASE3A_METHODS) if phase3a_available else [],
        "phase3b_methods": phase3b_methods,
        "dl_provenances": list_provenances(),
        "loaded_checkpoint_verifications": adapter_infos,
        "unavailable_models": UNAVAILABLE_MODELS,
        "conditions": p2_lock["conditions"],
        "cohorts": {ds: [e["case_id"] for e in target_entries[ds]] for ds in DATASETS},
        "parity_check": parity_check,
    }
    lock_payload["protocol_id"] = compute_sha256_obj(
        {
            "phase2_frozen_sha256": lock_payload["phase2_frozen_sha256"],
            "phase3b_methods": phase3b_methods,
            "cohorts": lock_payload["cohorts"],
            "conditions": lock_payload["conditions"],
            "mode": mode,
        }
    )
    write_json(Path(output_dir) / "protocol_lock.json", lock_payload)
    return lock_payload, p2_lock, target_entries


def load_adapters(
    dl_methods: list[str],
    repos_root: Path | None,
    weights_overrides: dict[str, Path] | None = None,
    device: str = "auto",
    allow_download: bool = False,
    verify_hash: bool = True,
) -> tuple[dict[str, DLModelAdapter], list[dict[str, Any]]]:
    """Instantiate and verify all requested official deep learning adapters."""
    loaded: dict[str, DLModelAdapter] = {}
    infos: list[dict[str, Any]] = []
    for method in dl_methods:
        adapter = get_adapter(method)
        repo_subdir = DEFAULT_REPO_SUBDIRS[method]
        repo_dir = Path(repos_root) / repo_subdir if repos_root is not None else None
        ckpt = weights_overrides.get(method) if weights_overrides else None
        info = adapter.load(
            repo_dir=repo_dir,
            checkpoint_path=ckpt,
            device=device,
            allow_download=allow_download,
            verify_hash=verify_hash,
        )
        loaded[method] = adapter
        infos.append(info)
    return loaded, infos


def _is_asymmetric_condition(cond: dict[str, Any]) -> str | None:
    """Return 'A' or 'B' if condition applies stronger corruption to one modality, else None."""
    noisier = cond.get("noisier")
    if noisier in ("A", "B"):
        return str(noisier)
    a_kind, a_param = cond["modA"]
    b_kind, b_param = cond["modB"]
    a_is_noisy = a_kind not in ("clean", "none")
    b_is_noisy = b_kind not in ("clean", "none")
    if a_is_noisy != b_is_noisy:
        return "A" if a_is_noisy else "B"
    if (
        a_kind == b_kind
        and isinstance(a_param, (int, float))
        and isinstance(b_param, (int, float))
        and a_param != b_param
    ):
        return "A" if a_param > b_param else "B"
    return None


def _compute_asymmetric_bias(
    a: np.ndarray,
    b: np.ndarray,
    an: np.ndarray,
    bn: np.ndarray,
    cond: dict[str, Any],
    fused: np.ndarray,
) -> dict[str, float] | None:
    """Measure clean vs noisy source mutual-information attraction under asymmetric noise."""
    noisier = _is_asymmetric_condition(cond)
    if noisier is None:
        return None
    if noisier == "A":
        clean_other, target_clean, target_noisy = b, a, an
        noisy_side = "modA"
    else:
        clean_other, target_clean, target_noisy = a, b, bn
        noisy_side = "modB"
    nmi_other_clean = float(nmi(clean_other, fused))
    nmi_noisy_ref_clean = float(nmi(target_clean, fused))
    nmi_noisy_ref_corrupt = float(nmi(target_noisy, fused))
    return {
        "noisy_side": noisy_side,
        "nmi_uncorrupted_src": nmi_other_clean,
        "nmi_target_clean_gt": nmi_noisy_ref_clean,
        "nmi_target_corrupt_in": nmi_noisy_ref_corrupt,
        "noise_shift_delta": float(nmi_noisy_ref_corrupt - nmi_noisy_ref_clean),
    }


def evaluate_subject(
    dataset: str,
    entry: dict[str, Any],
    phase2_dir: Path,
    output_dir: Path,
    conditions: list[dict[str, Any]],
    lock_id: str,
    transfer_domain: str,
    adapters: dict[str, DLModelAdapter],
    modal_names: tuple[str, str],
) -> dict[str, Any]:
    """Evaluate A5_float32_matched and all loaded DL adapters for one subject with atomic resume."""
    cid = entry["case_id"]
    ckpt_path = Path(output_dir) / "checkpoints" / dataset / f"{cid}.json"
    phase3b_methods = [A5_F32_METHOD] + list(adapters.keys())
    if ckpt_path.exists():
        existing = load_json(ckpt_path)
        if existing.get("protocol_id") != lock_id:
            raise ValueError(f"{dataset}/{cid}: stale protocol_id in checkpoint {ckpt_path}")
        validate_rows(existing, cid, conditions, phase3b_methods)
        return {"dataset": dataset, "case_id": cid, "resumed": True, "elapsed_sec": 0.0}

    start = time.perf_counter()
    a5_runner = dict(build_phase2_runners(transfer_domain))[A5_METHOD]
    pairs = read_pairset(phase2_dir, dataset, cid)
    result: dict[str, Any] = {
        "case_id": cid,
        "dataset": dataset,
        "protocol_id": lock_id,
        "clean": [],
        "noisy": [],
        "asym_bias": [],
    }

    for slice_idx in range(pairs.shape[0]):
        a, b = pairs[slice_idx, 0], pairs[slice_idx, 1]
        clean_em = EdgeMetric(a, b)
        for cond_idx, cond in enumerate(conditions):
            an, bn = corrupted_pair(dataset, entry, slice_idx, a, b, cond_idx, cond)
            noisy_em = EdgeMetric(an, bn)

            # Precision-matched float32 -> float64 A5 control
            an_f32 = an.astype(np.float32).astype(np.float64)
            bn_f32 = bn.astype(np.float32).astype(np.float64)
            outputs: dict[str, np.ndarray] = {A5_F32_METHOD: a5_runner(an_f32, bn_f32)}

            for m_key, adapter in adapters.items():
                outputs[m_key] = adapter.fuse_pair(an, bn, dataset=dataset, modal_names=modal_names)

            for m_key, fused in outputs.items():
                base = {
                    "case_id": cid,
                    "slice_index": slice_idx,
                    "condition": cond["name"],
                    "group": cond["group"],
                    "method": m_key,
                }
                result["clean"].append({**base, **compute_all_metrics(a, b, fused, clean_em)})
                result["noisy"].append({**base, **compute_all_metrics(an, bn, fused, noisy_em)})
                bias = _compute_asymmetric_bias(a, b, an, bn, cond, fused)
                if bias is not None:
                    result["asym_bias"].append({**base, **bias})

    validate_rows(result, cid, conditions, phase3b_methods)
    write_json(ckpt_path, result)
    gc.collect()
    return {
        "dataset": dataset,
        "case_id": cid,
        "resumed": False,
        "elapsed_sec": float(time.perf_counter() - start),
    }


def benchmark_runtime(
    phase2_dir: Path,
    entries: dict[str, list[dict[str, Any]]],
    p2_lock: dict[str, Any],
    adapters: dict[str, DLModelAdapter],
    n_warmup: int = 2,
    n_repeats: int = 10,
) -> list[dict[str, Any]]:
    """Benchmark clean 256x256 per-slice latency across classical A5 and DL adapters."""
    ds = "ct_mri"
    cid = entries[ds][0]["case_id"]
    pair = read_pairset(phase2_dir, ds, cid)[0]
    a, b = pair[0], pair[1]
    domain = p2_lock["transfer_mapping"][ds]
    runners = dict(build_phase2_runners(domain))
    rows: list[dict[str, Any]] = []

    def _bench(name: str, dev_label: str, fn, sync_cuda: bool = False):
        for _ in range(n_warmup):
            _ = fn()
        if sync_cuda:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        times_ms = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            _ = fn()
            if sync_cuda:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        rows.append(
            {
                "method": name,
                "device": dev_label,
                "image_shape": f"{a.shape[0]}x{a.shape[1]}",
                "n_repeats": n_repeats,
                "mean_ms": float(np.mean(times_ms)),
                "std_ms": float(np.std(times_ms, ddof=1)) if n_repeats > 1 else 0.0,
                "median_ms": float(np.median(times_ms)),
                "fps": float(1000.0 / max(np.mean(times_ms), 1e-6)),
            }
        )

    for classical in ("Patel_original", "GFF_original", A5_METHOD):
        fn = runners[classical]
        _bench(classical, "cpu", lambda r=fn: r(a, b), sync_cuda=False)

    for m_key, adapter in adapters.items():
        use_cuda = adapter.device_str.startswith("cuda")
        _bench(
            m_key,
            adapter.device_str,
            lambda ad=adapter: ad.fuse_pair(a, b, dataset=ds, modal_names=("CT", "MRI")),
            sync_cuda=use_cuda,
        )
    return rows


def _collect_pooled_methods(lock: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    p2 = list(lock["phase2_methods"])
    p3a = list(lock["phase3a_methods"]) if lock.get("phase3a_included") else []
    p3b = list(lock["phase3b_methods"])
    # Display A5 last among classical/denoised or first before DL:
    all_methods = []
    for m in p2 + p3a + p3b:
        if m not in all_methods:
            all_methods.append(m)
    return p2, p3a, all_methods


def summarize_phase3b(
    phase2_dir: Path,
    output_dir: Path,
    lock: dict[str, Any],
    entries: dict[str, list[dict[str, Any]]],
    phase3a_dir: Path | None = None,
) -> dict[str, Any]:
    """Pool Phase 2, optional Phase 3A, and Phase 3B checkpoints into full CSVs, stats, and JSON."""
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    p2_methods, p3a_methods, all_methods = _collect_pooled_methods(lock)
    p3b_methods = list(lock["phase3b_methods"])

    summary_datasets: dict[str, Any] = {}
    for dataset in DATASETS:
        cases = entries[dataset]
        conditions = lock["conditions"][dataset]
        groups: dict[str, list[str]] = {"overall": [c["name"] for c in conditions]}
        for g in dict.fromkeys(c["group"] for c in conditions):
            groups[g] = [c["name"] for c in conditions if c["group"] == g]
        for c in conditions:
            groups[f"condition_{c['name']}"] = [c["name"]]

        scores: dict[tuple[str, str, str, str], dict[str, float]] = {}
        bias_rows_raw: dict[tuple[str, str], list[float]] = {}

        for entry in cases:
            cid = entry["case_id"]
            p2_json = load_json(Path(phase2_dir) / "checkpoints" / dataset / f"{cid}.json")
            validate_rows(p2_json, cid, conditions, p2_methods)
            p3b_json = load_json(Path(output_dir) / "checkpoints" / dataset / f"{cid}.json")
            validate_rows(p3b_json, cid, conditions, p3b_methods)

            extra_clean, extra_noisy = [], []
            p3a_ckpts = _resolve_phase3a_checkpoints_dir(phase3a_dir)
            if p3a_methods and p3a_ckpts is not None:
                p3a_path = p3a_ckpts / dataset / f"{cid}.json"
                if p3a_path.exists():
                    p3a_json = load_json(p3a_path)
                    validate_rows(p3a_json, cid, conditions, p3a_methods)
                    extra_clean = p3a_json["clean"]
                    extra_noisy = p3a_json["noisy"]

            for b_row in p3b_json.get("asym_bias", []):
                key_b = (b_row["method"], cid)
                bias_rows_raw.setdefault(key_b, []).append(float(b_row["noise_shift_delta"]))

            for typ, combined in (
                ("clean", p2_json["clean"] + extra_clean + p3b_json["clean"]),
                ("noisy", p2_json["noisy"] + extra_noisy + p3b_json["noisy"]),
            ):
                indexed = {(r["slice_index"], r["condition"], r["method"]): r for r in combined}
                for grp_name, cond_names in groups.items():
                    for method in all_methods:
                        if (0, cond_names[0], method) not in indexed:
                            continue
                        scores[(typ, grp_name, method, cid)] = {
                            m: float(
                                np.mean(
                                    [
                                        indexed[(s, cn, method)][m]
                                        for cn in cond_names
                                        for s in range(3)
                                    ]
                                )
                            )
                            for m in METRIC_KEYS
                        }

        present_methods = [
            m for m in all_methods if ("clean", "overall", m, cases[0]["case_id"]) in scores
        ]
        overall_stats: list[dict[str, Any]] = []
        regime_stats: list[dict[str, Any]] = []

        for typ in ("clean", "noisy"):
            suffix = "" if typ == "clean" else "_vs_noisy"
            for grp_name in groups:
                rows = [
                    {
                        "method": method,
                        **{
                            m: float(
                                np.mean([scores[(typ, grp_name, method, e["case_id"])][m] for e in cases])
                            )
                            for m in METRIC_KEYS
                        },
                    }
                    for method in present_methods
                ]
                save_csv(tables_dir / f"{dataset}_{grp_name}{suffix}.csv", rows)
                if typ == "clean" and grp_name == "overall":
                    summary_datasets[dataset] = {"n_cases": len(cases), "overall": rows}

        # Statistical tests on clean reference scores (matching Phase 2 & 3A convention)
        for grp_name in groups:
            if grp_name.startswith("condition_"):
                continue
            metrics_here = METRIC_KEYS if grp_name == "overall" else ("qabf",)
            for comp in present_methods:
                if comp == A5_METHOD:
                    continue
                for metric in metrics_here:
                    sa = {e["case_id"]: scores[("clean", grp_name, A5_METHOD, e["case_id"])][metric] for e in cases}
                    sb = {e["case_id"]: scores[("clean", grp_name, comp, e["case_id"])][metric] for e in cases}
                    st = paired_stats(sa, sb, f"{A5_METHOD} vs {comp} [{metric}]", n_boot=10000)
                    row = {
                        "regime": grp_name,
                        "method": A5_METHOD,
                        "comparator": comp,
                        "metric": metric,
                        "metric_role": "descriptive_only" if metric in DESCRIPTIVE_METRICS else "confirmatory",
                        **st,
                    }
                    if grp_name == "overall":
                        overall_stats.append(row)
                    else:
                        regime_stats.append(row)

        # Holm-Bonferroni correction across full comparator panel (excluding descriptive sf/entropy)
        hyp_overall = [r for r in overall_stats if r["metric_role"] == "confirmatory"]
        apply_holm_correction(hyp_overall, out_key="holm_p_full_family")
        for r in overall_stats:
            if "holm_p_full_family" not in r:
                r["holm_p_full_family"] = None
        apply_holm_correction(regime_stats, out_key="holm_p_full_family")

        save_csv(tables_dir / f"{dataset}_significance.csv", overall_stats)
        save_csv(tables_dir / f"{dataset}_regime_significance.csv", regime_stats)
        save_csv(
            tables_dir / f"{dataset}_patient_scores.csv",
            [
                {"reference": k[0], "regime": k[1], "method": k[2], "case_id": k[3], **val}
                for k, val in scores.items()
            ],
        )

        # Save asymmetric noisy-source bias & noise pass-through diagnostics across all methods
        asym_cond_names = [c["name"] for c in conditions if _is_asymmetric_condition(c) is not None]
        bias_summary_rows = []
        for method in present_methods:
            if not asym_cond_names:
                continue
            per_case_clean_q = []
            per_case_noisy_q = []
            per_case_clean_nmi = []
            per_case_noisy_nmi = []
            for e in cases:
                cid = e["case_id"]
                clean_q = [scores[("clean", f"condition_{cn}", method, cid)]["qabf"] for cn in asym_cond_names]
                noisy_q = [scores[("noisy", f"condition_{cn}", method, cid)]["qabf"] for cn in asym_cond_names]
                clean_n = [scores[("clean", f"condition_{cn}", method, cid)]["nmi"] for cn in asym_cond_names]
                noisy_n = [scores[("noisy", f"condition_{cn}", method, cid)]["nmi"] for cn in asym_cond_names]
                per_case_clean_q.append(float(np.mean(clean_q)))
                per_case_noisy_q.append(float(np.mean(noisy_q)))
                per_case_clean_nmi.append(float(np.mean(clean_n)))
                per_case_noisy_nmi.append(float(np.mean(noisy_n)))

            q_delta = np.asarray(per_case_noisy_q) - np.asarray(per_case_clean_q)
            nmi_delta = np.asarray(per_case_noisy_nmi) - np.asarray(per_case_clean_nmi)
            row_b: dict[str, Any] = {
                "method": method,
                "n_cases": len(cases),
                "n_asym_conditions": len(asym_cond_names),
                "mean_asym_clean_ref_qabf": float(np.mean(per_case_clean_q)),
                "mean_asym_noisy_ref_qabf": float(np.mean(per_case_noisy_q)),
                "mean_noise_passthrough_qabf_delta": float(np.mean(q_delta)),
                "mean_asym_clean_ref_nmi": float(np.mean(per_case_clean_nmi)),
                "mean_asym_noisy_ref_nmi": float(np.mean(per_case_noisy_nmi)),
                "mean_noise_passthrough_nmi_delta": float(np.mean(nmi_delta)),
                "std_noise_passthrough_nmi_delta": float(np.std(nmi_delta, ddof=1)) if len(cases) > 1 else 0.0,
            }
            direct_vals = [
                float(np.mean(bias_rows_raw[(method, e["case_id"])]))
                for e in cases
                if (method, e["case_id"]) in bias_rows_raw
            ]
            row_b["mean_direct_noise_shift_delta_nmi"] = float(np.mean(direct_vals)) if direct_vals else None
            row_b["std_direct_noise_shift_delta_nmi"] = (
                float(np.std(direct_vals, ddof=1)) if len(direct_vals) > 1 else (0.0 if direct_vals else None)
            )
            bias_summary_rows.append(row_b)

        save_csv(tables_dir / f"{dataset}_noisy_bias.csv", bias_summary_rows)
        summary_datasets[dataset]["overall_significance"] = overall_stats
        summary_datasets[dataset]["regime_significance"] = regime_stats
        summary_datasets[dataset]["noisy_bias"] = bias_summary_rows
        # Store regime leaders (including clean) for transparent non-superiority reporting
        clean_rows = [
            {
                "method": m,
                "qabf": float(np.mean([scores[("clean", "clean", m, e["case_id"])]["qabf"] for e in cases])),
            }
            for m in present_methods
        ]
        summary_datasets[dataset]["clean_regime"] = clean_rows

    return summary_datasets


def deterministic_roi_crop(a: np.ndarray, b: np.ndarray, size: int = 64) -> tuple[int, int, int]:
    """Deterministic Phase 3C 64x64 ROI crop centered on peak gradient density inside foreground."""
    h, w = a.shape
    size = min(size, h, w)
    grad = np.hypot(sobel(a, 0), sobel(a, 1)) + np.hypot(sobel(b, 0), sobel(b, 1))
    mask = ((a > 0.05) | (b > 0.05)).astype(np.float64)
    score = uniform_filter(grad * mask, size=size, mode="constant")
    half = size // 2
    valid = score[half : h - (size - half), half : w - (size - half)]
    if valid.size == 0:
        return 0, 0, size
    cy, cx = np.unravel_index(np.argmax(valid), valid.shape)
    return int(cy), int(cx), int(size)


def generate_phase3b_visuals(
    phase2_dir: Path,
    output_dir: Path,
    lock: dict[str, Any],
    entries: dict[str, list[dict[str, Any]]],
    summary_datasets: dict[str, Any],
    adapters: dict[str, DLModelAdapter],
) -> list[str]:
    """Generate publication figures and identical-ROI multi-model visual comparison grids."""
    vis_dir = Path(output_dir) / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Overall Q_AB/F, VIF, MS-SSIM bar comparison per dataset
    for ds in DATASETS:
        rows = summary_datasets[ds]["overall"]
        methods = [r["method"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180)
        for ax, metric, label in zip(axes, ("qabf", "vif", "ms_ssim"), ("$Q_{AB/F}$", "VIF", "MS-SSIM")):
            vals = [float(r[metric]) for r in rows]
            colors = [
                "#0F766E" if m == A5_METHOD else ("#14B8A6" if m == A5_F32_METHOD else ("#2563EB" if m in adapters else "#94A3B8"))
                for m in methods
            ]
            y_pos = np.arange(len(methods))
            ax.barh(y_pos, vals, color=colors)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(methods, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel(label)
            ax.grid(axis="x", alpha=0.3, linestyle="--")
        fig.suptitle(f"Phase 3B External Benchmark ({ds.upper()}, n={summary_datasets[ds]['n_cases']})", fontsize=11)
        fig.tight_layout()
        p = vis_dir / f"{ds}_overall_panel.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # 2. Deterministic 64x64 ROI visual comparison on clean & noisy representative slice per dataset
    for ds in DATASETS:
        entry = entries[ds][0]
        cid = entry["case_id"]
        pairs = read_pairset(phase2_dir, ds, cid)
        a, b = pairs[1, 0], pairs[1, 1]  # Mid-volume axial slice (index 1 of 3)
        y0, x0, crop_sz = deterministic_roi_crop(a, b, size=64)
        conditions = lock["conditions"][ds]
        target_conds = [0]
        asym_idx = next((i for i, c in enumerate(conditions) if c["group"] == "prev_asymmetric"), None)
        if asym_idx is not None:
            target_conds.append(asym_idx)
        domain = lock["transfer_mapping"][ds]
        runners = dict(build_phase2_runners(domain))
        modal_names = ("CT", "MRI") if ds == "ct_mri" else ("T1", "T2")

        for c_idx in target_conds:
            cond = conditions[c_idx]
            an, bn = corrupted_pair(ds, entry, 1, a, b, c_idx, cond)
            panels: list[tuple[str, np.ndarray]] = [
                (f"{modal_names[0]} (in)", an),
                (f"{modal_names[1]} (in)", bn),
                ("GFF", runners["GFF_original"](an, bn)),
                ("A5_GF_Ridge", runners[A5_METHOD](an, bn)),
            ]
            for m_key, adapter in adapters.items():
                panels.append((m_key, adapter.fuse_pair(an, bn, dataset=ds, modal_names=modal_names)))

            ncols = len(panels)
            fig, axes = plt.subplots(2, ncols, figsize=(2.35 * ncols, 4.9), dpi=180)
            em_clean = EdgeMetric(a, b)
            for idx, (title, img) in enumerate(panels):
                ax_top, ax_bot = axes[0, idx], axes[1, idx]
                ax_top.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
                rect = Rectangle((x0, y0), crop_sz, crop_sz, linewidth=1.2, edgecolor="#EF4444", facecolor="none")
                ax_top.add_patch(rect)
                ax_top.axis("off")
                if idx >= 2:
                    q_val = compute_all_metrics(a, b, img, em_clean)["qabf"]
                    ax_top.set_title(f"{title}\nQ={q_val:.3f}", fontsize=8.5)
                else:
                    ax_top.set_title(title, fontsize=8.5)
                crop = img[y0 : y0 + crop_sz, x0 : x0 + crop_sz]
                ax_bot.imshow(crop, cmap="gray", vmin=0.0, vmax=1.0)
                ax_bot.axis("off")
                ax_bot.set_title(f"ROI 64x64", fontsize=7.5)
            fig.suptitle(f"{ds.upper()} ({cid}, slice 1) - {cond['name']} ({cond['group']})", fontsize=10)
            fig.tight_layout()
            out_img = vis_dir / f"{ds}_{cid}_{cond['name']}_roi_grid.png"
            fig.savefig(out_img, bbox_inches="tight")
            plt.close(fig)
            saved.append(str(out_img))
    return saved


def write_phase3b_report(
    output_dir: Path,
    lock: dict[str, Any],
    parity_checks: list[dict[str, Any]],
    summary_datasets: dict[str, Any],
    timing_rows: list[dict[str, Any]],
    hardware_info: dict[str, Any],
) -> Path:
    """Write human-readable Phase 3B benchmark report (REPORT.md)."""
    tables_dir = Path(output_dir) / "tables"
    save_csv(tables_dir / "model_provenance.csv", list_provenances())
    write_json(tables_dir / "unavailable_models.json", UNAVAILABLE_MODELS)
    save_csv(tables_dir / "timing_benchmark.csv", timing_rows)
    write_json(tables_dir / "hardware_info.json", hardware_info)

    lines: list[str] = [
        f"# Phase 3B Report: External Deep Learning Benchmarking ({lock['mode'].upper()})",
        "",
        "## 1. Experimental Provenance & Unavailable Model Disclosure",
        f"- **Protocol ID**: `{lock['protocol_id']}`",
        f"- **Frozen Phase 1.9 SHA256**: `{lock['phase2_frozen_sha256']}`",
        f"- **Phase 2 Archived Parity Max Error**: "
        + ", ".join(f"{c['dataset']}={c['max_absolute_metric_error']:.3e}" for c in parity_checks),
        f"- **Hardware**: CPU cores={hardware_info.get('cpu_count')}, PyTorch={hardware_info.get('torch_version')}, "
        f"GPU={hardware_info.get('gpu_name') or 'CPU-only'}",
        "",
        "### Replaced / Unavailable 2025 Model Notice",
        f"- **CGCN-Fusion (2025)** (`{UNAVAILABLE_MODELS['CGCN_Fusion_2025']['doi']}`): "
        f"{UNAVAILABLE_MODELS['CGCN_Fusion_2025']['reason']}",
        f"- **Verified Replacements**: `CDDFuse_MIF` (CVPR 2023, dedicated medical weights `CDDFuse_MIF.pth`) "
        f"and `EMMA` (CVPR 2024, equivariant `EMMA.pth`), alongside `IFCNN_MAX` (2020) and `SwinFusion_Med` (2022).",
        "",
        "## 2. Official Deep Learning Checkpoint Provenance",
        "| Method | Year / Venue | Training Data | Potential Domain Overlap | Preprocessing |",
        "|---|---|---|---|---|",
    ]
    for p in list_provenances():
        lines.append(
            f"| `{p['method_key']}` | {p['year']} {p['venue']} | {p['training_datasets']} | "
            f"{p['domain_overlap_note']} | {p['official_preprocessing']} |"
        )

    for ds in DATASETS:
        ds_sum = summary_datasets[ds]
        lines += [
            "",
            f"## 3. Dataset Results: {ds.upper()} (n={ds_sum['n_cases']} subjects, clean references)",
            "| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in ds_sum["overall"]:
            lines.append(
                f"| `{row['method']}` | {row['qabf']:.4f} | {row['nmi']:.4f} | {row['ssim']:.4f} | "
                f"{row['ms_ssim']:.4f} | {row['vif']:.4f} | {row['fmi_grad']:.4f} | "
                f"{row['sf']:.2f} | {row['entropy']:.3f} |"
            )

        sig_qabf = [r for r in ds_sum["overall_significance"] if r["metric"] == "qabf"]
        if sig_qabf:
            lines += [
                "",
                f"### Paired Hypothesis Tests (`{A5_METHOD}` vs Comparators on overall Q_AB/F, {ds.upper()})",
                "| Comparator | Mean Diff | 95% Bootstrap CI | Wilcoxon p | Holm p | Cohen's d_z | W/L/T |",
                "|---|---:|---|---:|---:|---:|:---:|",
            ]
            for r in sig_qabf:
                hp = f"{r['holm_p_full_family']:.3e}" if r["holm_p_full_family"] is not None else "n/a"
                lines.append(
                    f"| `{r['comparator']}` | {r['mean_diff']:+.5f} | [{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] | "
                    f"{r['wilcoxon_p']:.3e} | {hp} | {r['cohens_dz']:+.3f} | "
                    f"{r['wins']}/{r['losses']}/{r['ties']} |"
                )

        # Explicit non-superiority & metric trade-off disclosure (SSIM, VIF, MS-SSIM, and clean inputs)
        a5_overall = next((row for row in ds_sum["overall"] if row["method"] == A5_METHOD), None)
        lines += [
            "",
            f"### Non-Superiority & Metric Trade-Offs ({ds.upper()}: SSIM, VIF, MS-SSIM, Clean Inputs)",
        ]
        if a5_overall is not None:
            for m_key, m_label in (("ssim", "SSIM"), ("vif", "VIF"), ("ms_ssim", "MS-SSIM")):
                best_row = max(ds_sum["overall"], key=lambda r: float(r[m_key]))
                lines.append(
                    f"- **Overall {m_label} Leader**: `{best_row['method']}` ({best_row[m_key]:.4f}) "
                    f"vs `{A5_METHOD}` ({a5_overall[m_key]:.4f})"
                )
        if ds_sum.get("clean_regime"):
            clean_best = max(ds_sum["clean_regime"], key=lambda r: float(r["qabf"]))
            a5_clean = next((r for r in ds_sum["clean_regime"] if r["method"] == A5_METHOD), None)
            if a5_clean is not None:
                lines.append(
                    f"- **Clean-Input (0% Noise) Q_AB/F Leader**: `{clean_best['method']}` ({clean_best['qabf']:.4f}) "
                    f"vs `{A5_METHOD}` ({a5_clean['qabf']:.4f})"
                )

        tradeoff_rows = [
            r for r in ds_sum["overall_significance"]
            if r["metric"] in ("ssim", "vif", "ms_ssim") and float(r["mean_diff"]) < 0.0
        ] + [
            r for r in ds_sum["regime_significance"]
            if r["regime"] == "clean" and float(r["mean_diff"]) < 0.0
        ]
        if tradeoff_rows:
            lines += [
                "",
                "| Scope / Metric | Comparator Exceeding A5 | A5 - Comparator | Holm p | W/L/T (A5) |",
                "|---|---|---:|---:|:---:|",
            ]
            for r in tradeoff_rows:
                hp = f"{r['holm_p_full_family']:.3e}" if r["holm_p_full_family"] is not None else "n/a"
                scope = f"overall {r['metric']}" if r["regime"] == "overall" else f"{r['regime']} {r['metric']}"
                lines.append(
                    f"| {scope} | `{r['comparator']}` | {r['mean_diff']:+.5f} | {hp} | "
                    f"{r['wins']}/{r['losses']}/{r['ties']} |"
                )

        if ds_sum.get("noisy_bias"):
            lines += [
                "",
                f"### Asymmetric Noisy-Source Bias & Noise Pass-Through ({ds.upper()})",
                "| Method | Asym Clean-Ref Q_AB/F | Asym Noisy-Ref Q_AB/F | Q Pass-Through Delta | NMI Pass-Through Delta |",
                "|---|---:|---:|---:|---:|",
            ]
            for br in ds_sum["noisy_bias"]:
                lines.append(
                    f"| `{br['method']}` | {br['mean_asym_clean_ref_qabf']:.4f} | "
                    f"{br['mean_asym_noisy_ref_qabf']:.4f} | {br['mean_noise_passthrough_qabf_delta']:+.4f} | "
                    f"{br['mean_noise_passthrough_nmi_delta']:+.4f} |"
                )

    if timing_rows:
        lines += [
            "",
            "## 4. Clean Inference Runtime Benchmark (256x256)",
            "| Method | Device | Mean Latency (ms) | Std (ms) | Throughput (FPS) |",
            "|---|---|---:|---:|---:|",
        ]
        for tr in timing_rows:
            lines.append(
                f"| `{tr['method']}` | {tr['device']} | {tr['mean_ms']:.2f} | {tr['std_ms']:.2f} | {tr['fps']:.1f} |"
            )

    report_path = Path(output_dir) / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_phase3b_pipeline(
    phase2_dir: Path,
    output_dir: Path,
    repos_root: Path | None = None,
    phase3a_dir: Path | None = None,
    mode: str = "smoke",
    dl_methods: list[str] | None = None,
    weights_overrides: dict[str, Path] | None = None,
    device: str = "auto",
    allow_download: bool = False,
    verify_hash: bool = True,
    adapters_override: dict[str, DLModelAdapter] | None = None,
) -> dict[str, Any]:
    """Run full verified Phase 3B pipeline (parity check -> DL inference -> stats -> visuals -> report)."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be 'smoke' or 'full', got {mode!r}")
    methods = list(dl_methods or DEFAULT_DL_METHODS)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if adapters_override is not None:
        adapters = dict(adapters_override)
        infos = [ad.checkpoint_info or {"method": k, "verified": False} for k, ad in adapters.items()]
    else:
        adapters, infos = load_adapters(
            methods,
            repos_root=repos_root,
            weights_overrides=weights_overrides,
            device=device,
            allow_download=allow_download,
            verify_hash=verify_hash,
        )

    lock, p2_lock, entries = lock_phase3b_protocol(
        phase2_dir=Path(phase2_dir),
        output_dir=out_root,
        dl_methods=list(adapters.keys()),
        adapter_infos=infos,
        mode=mode,
        phase3a_dir=Path(phase3a_dir) if phase3a_dir else None,
    )
    parity_checks = verify_archived_phase2_scores(Path(phase2_dir), entries, p2_lock)

    subject_runs = []
    for ds in DATASETS:
        modal_names = ("CT", "MRI") if ds == "ct_mri" else ("T1", "T2")
        domain = lock["transfer_mapping"][ds]
        conds = lock["conditions"][ds]
        for entry in entries[ds]:
            res = evaluate_subject(
                dataset=ds,
                entry=entry,
                phase2_dir=Path(phase2_dir),
                output_dir=out_root,
                conditions=conds,
                lock_id=lock["protocol_id"],
                transfer_domain=domain,
                adapters=adapters,
                modal_names=modal_names,
            )
            subject_runs.append(res)

    summary_datasets = summarize_phase3b(
        phase2_dir=Path(phase2_dir),
        output_dir=out_root,
        lock=lock,
        entries=entries,
        phase3a_dir=Path(phase3a_dir) if phase3a_dir else None,
    )
    timing_rows = benchmark_runtime(
        phase2_dir=Path(phase2_dir),
        entries=entries,
        p2_lock=p2_lock,
        adapters=adapters,
        n_warmup=1 if mode == "smoke" else 3,
        n_repeats=3 if mode == "smoke" else 15,
    )
    hw_info = collect_hardware_info(device)
    visual_paths = generate_phase3b_visuals(
        phase2_dir=Path(phase2_dir),
        output_dir=out_root,
        lock=lock,
        entries=entries,
        summary_datasets=summary_datasets,
        adapters=adapters,
    )
    report_path = write_phase3b_report(
        output_dir=out_root,
        lock=lock,
        parity_checks=parity_checks,
        summary_datasets=summary_datasets,
        timing_rows=timing_rows,
        hardware_info=hw_info,
    )
    final_summary = {
        "protocol_id": lock["protocol_id"],
        "mode": mode,
        "hardware": hw_info,
        "parity_checks": parity_checks,
        "subject_runs": subject_runs,
        "datasets": summary_datasets,
        "timing_benchmark": timing_rows,
        "visuals": visual_paths,
        "report_path": str(report_path),
        "unavailable_models": UNAVAILABLE_MODELS,
    }
    write_json(out_root / "phase3b_summary.json", final_summary)
    return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3B External DL Benchmarking")
    parser.add_argument("--phase2-dir", type=Path, required=True, help="Directory with preprocessed/, checkpoints/, manifests, protocol_lock.json")
    parser.add_argument("--phase3a-dir", type=Path, default=None, help="Optional completed Phase 3A full/smoke dir for denoising baselines")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory (smoke or full)")
    parser.add_argument("--repos-root", type=Path, default=Path("external_repos"), help="Root containing cloned official DL repositories")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_DL_METHODS)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--no-verify-hash", action="store_true")
    args = parser.parse_args()

    out = run_phase3b_pipeline(
        phase2_dir=args.phase2_dir,
        output_dir=args.output_dir,
        repos_root=args.repos_root,
        phase3a_dir=args.phase3a_dir,
        mode=args.mode,
        dl_methods=args.methods,
        device=args.device,
        allow_download=args.allow_download,
        verify_hash=not args.no_verify_hash,
    )
    print(json.dumps({"protocol_id": out["protocol_id"], "report_path": out["report_path"]}, indent=2))


if __name__ == "__main__":
    main()
