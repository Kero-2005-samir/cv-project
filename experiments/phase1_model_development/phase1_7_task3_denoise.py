"""Phase 1.7 Task 3: Pre-Fusion Lightweight Denoising Robustness Experiment.

Evaluates 3 lightweight gated pre-denoisers (Gaussian, Bilateral, Fast-NLM) x 3
strengths strictly on DEV (reusing frozen Phase 1.6 New_Candidate models), selects
one best (variant, strength) per dataset on DEV ONLY, and evaluates on held-out
TEST against New_Candidate (no pre-denoising), GFF_original, and Patel_IFS_fixed
across all 8 metrics on both noisy and clean inputs, plus Holm-corrected p-values
and isolated single-thread timing.

Does NOT modify results/phase1_6. All outputs go to results/phase1_7/.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import csv
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fusion import EPS, EdgeMetric, FusionPair
from phase1_6_metrics import compute_all_metrics
from phase1_6_stats import apply_holm_correction, paired_stats
from phase1_common import (
    BOOTSTRAP_SEED,
    NOISE_FLOOR,
    BaseSelectorWithGFRidgeDetail,
    FixedKappaRunner,
    GFFOriginalRunner,
    _estimate_noise_mad,
    bilateral_filter_exact,
    iter_case_instances,
    load_benchmark,
)

P16_MODELS = ROOT / "results" / "phase1_6" / "phase1_6_models.json"
METRIC_KEYS = ["qabf", "nmi", "ssim", "ms_ssim", "vif", "fmi_grad", "sf", "entropy"]

# At most 3 variants x 3 strengths = 9 pre-denoiser candidates
DENOISE_CANDIDATES = [
    ("gaussian", 0.6, "gauss_s0.6"),
    ("gaussian", 0.9, "gauss_s0.9"),
    ("gaussian", 1.2, "gauss_s1.2"),
    ("bilateral", 0.06, "bilat_sr0.06"),
    ("bilateral", 0.10, "bilat_sr0.10"),
    ("bilateral", 0.14, "bilat_sr0.14"),
    ("fast_nlm", 0.03, "fastnlm_h0.03"),
    ("fast_nlm", 0.05, "fastnlm_h0.05"),
    ("fast_nlm", 0.08, "fastnlm_h0.08"),
]


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  [CSV] {path.name}", flush=True)


# ---------------------------------------------------------------------------
# Fast lightweight denoisers (gated by excess-noise floor tau_n = 0.015)
# ---------------------------------------------------------------------------
def fast_nlm_denoise(img: np.ndarray, h_param: float, patch: int = 3, search: int = 7) -> np.ndarray:
    """Vectorized small-window Non-Local Means (3x3 patch, 7x7 search window)."""
    hp, hs = patch // 2, search // 2
    pad = hp + hs
    padded = np.pad(img, pad, mode="reflect")
    h2 = max(h_param * h_param, 1e-8)
    acc = img.copy()
    w_sum = np.ones_like(img, dtype=np.float64)
    rows, cols = img.shape
    for dy in range(-hs, hs + 1):
        for dx in range(-hs, hs + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = padded[pad + dy : pad + dy + rows, pad + dx : pad + dx + cols]
            d2 = uniform_filter((img - shifted) ** 2, size=patch, mode="reflect")
            w = np.exp(-d2 / h2)
            acc += w * shifted
            w_sum += w
    return acc / np.maximum(w_sum, EPS)


def _fast_nlm_multi_h(img: np.ndarray, h_list: list[float], patch: int = 3, search: int = 7) -> list[np.ndarray]:
    """Compute fast_nlm for multiple h values sharing patch MSE computation (3x faster)."""
    hp, hs = patch // 2, search // 2
    pad = hp + hs
    padded = np.pad(img, pad, mode="reflect")
    rows, cols = img.shape
    accs = [img.copy() for _ in h_list]
    w_sums = [np.ones_like(img, dtype=np.float64) for _ in h_list]
    inv_h2s = [1.0 / max(h * h, 1e-8) for h in h_list]
    for dy in range(-hs, hs + 1):
        for dx in range(-hs, hs + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = padded[pad + dy : pad + dy + rows, pad + dx : pad + dx + cols]
            d2 = uniform_filter((img - shifted) ** 2, size=patch, mode="reflect")
            for idx, inv_h2 in enumerate(inv_h2s):
                w = np.exp(-d2 * inv_h2)
                accs[idx] += w * shifted
                w_sums[idx] += w
    return [accs[idx] / np.maximum(w_sums[idx], EPS) for idx in range(len(h_list))]


def _bilateral_multi_sr(img: np.ndarray, sr_list: list[float], radius: int = 3, sigma_s: float = 1.5) -> list[np.ndarray]:
    """Compute bilateral filter for multiple range sigmas sharing spatial weights."""
    h, w = img.shape
    pad = np.pad(img, radius, mode="reflect")
    nums = [np.zeros_like(img, dtype=np.float64) for _ in sr_list]
    dens = [np.zeros_like(img, dtype=np.float64) for _ in sr_list]
    inv_2s2 = 0.5 / (sigma_s * sigma_s)
    inv_2r2s = [0.5 / (sr * sr) for sr in sr_list]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = np.exp(-(dy * dy + dx * dx) * inv_2s2)
            nbr = pad[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            diff2 = (nbr - img) ** 2
            for idx, inv_2r2 in enumerate(inv_2r2s):
                wt = ws * np.exp(-diff2 * inv_2r2)
                nums[idx] += wt * nbr
                dens[idx] += wt
    return [nums[idx] / np.maximum(dens[idx], EPS) for idx in range(len(sr_list))]


def apply_single_denoiser(img: np.ndarray, variant: str, strength: float, noise_floor: float = NOISE_FLOOR) -> np.ndarray:
    """Apply gated pre-fusion denoiser on one 2D image."""
    if variant == "none":
        return img
    if _estimate_noise_mad(img) <= noise_floor:
        return img
    if variant == "gaussian":
        out = gaussian_filter(img, sigma=strength, mode="reflect")
    elif variant == "bilateral":
        out = bilateral_filter_exact(img, radius=3, sigma_s=1.5, sigma_r=strength)
    elif variant == "fast_nlm":
        out = fast_nlm_denoise(img, h_param=strength, patch=3, search=7)
    else:
        raise ValueError(variant)
    return np.clip(out, 0.0, 1.0)


def _apply_all_candidates_one_image(img: np.ndarray, noise_floor: float = NOISE_FLOOR) -> dict[str, np.ndarray]:
    """Fast batched evaluation of all 9 denoiser candidates (+ 'no_denoise') on one image."""
    out = {"no_denoise": img}
    n_est = _estimate_noise_mad(img)
    if n_est <= noise_floor:
        for _, _, tag in DENOISE_CANDIDATES:
            out[tag] = img
        return out

    for s in (0.6, 0.9, 1.2):
        out[f"gauss_s{s}"] = np.clip(gaussian_filter(img, sigma=s, mode="reflect"), 0.0, 1.0)

    b_srs = [0.06, 0.10, 0.14]
    b_res = _bilateral_multi_sr(img, b_srs, radius=3, sigma_s=1.5)
    for sr, arr in zip(b_srs, b_res):
        out[f"bilat_sr{sr:.2f}"] = np.clip(arr, 0.0, 1.0)

    n_hs = [0.03, 0.05, 0.08]
    n_res = _fast_nlm_multi_h(img, n_hs, patch=3, search=7)
    for h_p, arr in zip(n_hs, n_res):
        out[f"fastnlm_h{h_p:.2f}"] = np.clip(arr, 0.0, 1.0)

    return out


class PreDenoisedNewCandidateRunner:
    """Optional gated pre-denoiser + frozen New_Candidate fusion."""

    def __init__(self, variant: str, strength: float, base_name: str, model: dict, noise_floor: float = NOISE_FLOOR) -> None:
        self.variant = variant
        self.strength = float(strength)
        self.base_name = base_name
        self.model = model
        self.noise_floor = float(noise_floor)
        self._core = BaseSelectorWithGFRidgeDetail(base_name, model, noise_floor=noise_floor)

    def __call__(self, an: np.ndarray, bn: np.ndarray) -> np.ndarray:
        ad = apply_single_denoiser(an, self.variant, self.strength, self.noise_floor)
        bd = apply_single_denoiser(bn, self.variant, self.strength, self.noise_floor)
        return self._core(ad, bd)


# ---------------------------------------------------------------------------
# Dev Selection Worker (computes 8 metrics on noisy conditions once per case)
# ---------------------------------------------------------------------------
def _dev_case_worker(args):
    spec, case_id, base_name, model, only_noisy = args
    core = BaseSelectorWithGFRidgeDetail(base_name, model, noise_floor=NOISE_FLOOR)
    rows_clean = []
    rows_noisy = []
    tags = ["no_denoise"] + [c[2] for c in DENOISE_CANDIDATES]

    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        if only_noisy and cond_name == "clean":
            continue
        em_clean = EdgeMetric(a, b)
        em_noisy = EdgeMetric(an, bn)
        ads = _apply_all_candidates_one_image(an, NOISE_FLOOR)
        bds = _apply_all_candidates_one_image(bn, NOISE_FLOOR)
        for tag in tags:
            fused = core(ads[tag], bds[tag])
            mc = compute_all_metrics(a, b, fused, em_clean)
            mn = compute_all_metrics(an, bn, fused, em_noisy)
            rows_clean.append({"case_id": case_id, "condition": cond_name, "candidate": tag, **mc})
            rows_noisy.append({"case_id": case_id, "condition": cond_name, "candidate": tag, **mn})
    return rows_clean, rows_noisy


def _test_case_worker(args):
    spec, case_id, named_runners = args
    rows_clean = []
    rows_noisy = []
    for si, ci, cond_name, rep, seed, a, b, an, bn in iter_case_instances(spec, case_id):
        em_clean = EdgeMetric(a, b)
        em_noisy = EdgeMetric(an, bn)
        for mname, runner in named_runners:
            fused = runner(an, bn)
            mc = compute_all_metrics(a, b, fused, em_clean)
            mn = compute_all_metrics(an, bn, fused, em_noisy)
            rows_clean.append({"case_id": case_id, "condition": cond_name, "method": mname, **mc})
            rows_noisy.append({"case_id": case_id, "condition": cond_name, "method": mname, **mn})
    return rows_clean, rows_noisy


def _aggregate_subset(
    rows: list[dict],
    key_col: str,
    names: list[str],
    case_ids: list[str],
    conditions: list[str],
) -> tuple[dict, list[dict]]:
    case_dict: dict[str, dict[str, dict[str, float]]] = {}
    sum_rows = []
    for name in names:
        sub = [r for r in rows if r[key_col] == name]
        c_map = {mk: {} for mk in METRIC_KEYS}
        for cid in sorted(case_ids):
            for mk in METRIC_KEYS:
                cond_vals = [float(np.mean([r[mk] for r in sub if r["case_id"] == cid and r["condition"] == cn])) for cn in conditions]
                c_map[mk][cid] = float(np.mean(cond_vals))
        case_dict[name] = c_map
        row = {key_col: name}
        for mk in METRIC_KEYS:
            row[mk] = round(float(np.mean(list(c_map[mk].values()))), 6)
        sum_rows.append(row)
    return case_dict, sum_rows


def run_timing_subprocess(selected_info: dict, out_dir: Path, tiny: bool) -> dict:
    timing_path = out_dir / "task3_timing_single_thread.json"
    code = f"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import gc, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"{str(ROOT)}")
from phase1_common import load_benchmark, iter_case_instances, FixedKappaRunner, GFFOriginalRunner, BaseSelectorWithGFRidgeDetail
from phase1_7_task3_denoise import PreDenoisedNewCandidateRunner, apply_single_denoiser

models = json.loads(Path(r"{str(P16_MODELS)}").read_text(encoding="utf-8"))
sel = {json.dumps(selected_info)}
warmups = {3 if tiny else 20}
repeats = {15 if tiny else 120}

def bench(fn, *args):
    gc.collect()
    ts = []
    for i in range(warmups + repeats):
        t0 = time.perf_counter()
        _ = fn(*args)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmups:
            ts.append(dt)
    arr = np.asarray(ts)
    return {{
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=1)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p10_ms": round(float(np.percentile(arr, 10)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "warmups": warmups, "repeats": repeats,
    }}

out = {{"warmups": warmups, "repeats": repeats, "datasets": {{}}}}
for ds in ("harvard", "brats"):
    spec = load_benchmark(ds)
    cid = spec.test_ids[0]
    _, _, _, _, _, _, _, an, bn = next(x for x in iter_case_instances(spec, cid) if x[0]==0 and x[1]==3 and x[3]==0)
    m = models[ds]["ridge_new_candidate"]
    bname = models[ds]["dev_selected_base"]
    var, strg, tag = sel[ds]["variant"], sel[ds]["strength"], sel[ds]["tag"]
    def den_pair(a, b):
        return apply_single_denoiser(a, var, strg), apply_single_denoiser(b, var, strg)
    e2e = {{
        "Patel_IFS_fixed": bench(FixedKappaRunner(0.0, 1.0), an, bn),
        "GFF_original": bench(GFFOriginalRunner(), an, bn),
        "New_Candidate": bench(BaseSelectorWithGFRidgeDetail(bname, m), an, bn),
        f"Denoised({{tag}})+New_Candidate": bench(PreDenoisedNewCandidateRunner(var, strg, bname, m), an, bn),
        f"Denoiser_Only({{tag}}_2imgs)": bench(den_pair, an, bn),
    }}
    out["datasets"][ds] = {{"shape": f"{{an.shape[0]}}x{{an.shape[1]}}", "sample_case": cid, "end_to_end": e2e}}

Path(r"{str(timing_path)}").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
"""
    sub_env = os.environ.copy()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        sub_env[v] = "1"
    subprocess.run([sys.executable, "-c", code], check=True, env=sub_env)
    return json.loads(timing_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true", help="Fast smoke test (~<2 min)")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    out_dir = ROOT / "results" / ("phase1_7_tiny" if args.tiny else "phase1_7")
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p16_models = json.loads(P16_MODELS.read_text(encoding="utf-8"))

    t_all = time.perf_counter()
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tiny": bool(args.tiny),
        "jobs": args.jobs,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "datasets": {},
    }
    selected_info = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for ds in ("harvard", "brats"):
            t_ds = time.perf_counter()
            spec = load_benchmark(ds)
            dev_ids = spec.dev_ids[-2:] if args.tiny else spec.dev_ids
            test_ids = spec.test_ids[:2] if args.tiny else spec.test_ids
            base_name = p16_models[ds]["dev_selected_base"]
            model = p16_models[ds]["ridge_new_candidate"]

            noisy_conds = [c[0] for c in spec.conditions if c[0] != "clean"]
            all_tags = ["no_denoise"] + [c[2] for c in DENOISE_CANDIDATES]

            print(f"\n=== TASK 3: {ds.upper()} (dev={len(dev_ids)}, test={len(test_ids)}, jobs={args.jobs}, tiny={args.tiny}) ===", flush=True)

            # 1. DEV sweep over 9 denoisers (+ no_denoise) across the 5 noisy conditions
            dev_cache = cache_dir / f"task3_dev_{ds}.json"
            if dev_cache.exists() and not args.tiny:
                d_dev = json.loads(dev_cache.read_text(encoding="utf-8"))
                dev_rc, dev_rn = d_dev["clean"], d_dev["noisy"]
                print(f"  [CACHE] Loaded {dev_cache.name}", flush=True)
            else:
                t0 = time.perf_counter()
                tasks = [(spec, cid, base_name, model, True) for cid in sorted(dev_ids)]
                dev_rc, dev_rn = [], []
                done = 0
                for rc, rn in ex.map(_dev_case_worker, tasks):
                    done += 1
                    dev_rc.extend(rc)
                    dev_rn.extend(rn)
                    if done % 10 == 0 or done == len(tasks):
                        print(f"  ... DEV noisy sweep: {done}/{len(tasks)} cases ({time.perf_counter()-t0:.1f}s)", flush=True)
                if not args.tiny:
                    dev_cache.write_text(json.dumps({"clean": dev_rc, "noisy": dev_rn}), encoding="utf-8")

            _, dev_sum_clean = _aggregate_subset(dev_rc, "candidate", all_tags, dev_ids, noisy_conds)
            _, dev_sum_noisy = _aggregate_subset(dev_rn, "candidate", all_tags, dev_ids, noisy_conds)

            # Dev selection rule (pre-committed, zero leakage):
            # Best among the 9 pre-denoiser candidates on DEV noisy conditions maximizing clean-ref Q_AB/F
            cand_only_clean = [r for r in dev_sum_clean if r["candidate"] != "no_denoise"]
            best_dev_row = max(cand_only_clean, key=lambda r: r["qabf"])
            best_tag = best_dev_row["candidate"]
            best_var, best_strg, _ = next(c for c in DENOISE_CANDIDATES if c[2] == best_tag)
            selected_info[ds] = {"variant": best_var, "strength": best_strg, "tag": best_tag}

            for r in dev_sum_clean:
                r["dev_selected_denoiser"] = (r["candidate"] == best_tag)
            save_csv(out_dir / f"{ds}_3_dev_selection_vs_clean.csv", dev_sum_clean)
            save_csv(out_dir / f"{ds}_3_dev_selection_vs_noisy.csv", dev_sum_noisy)
            print(f"  => DEV-SELECTED DENOISER: {best_tag} (dev noisy clean-ref Q={best_dev_row['qabf']:.5f})", flush=True)

            # 2. TEST evaluation on ALL 6 conditions (allows clean-only AND noisy-only splits!)
            test_cache = cache_dir / f"task3_test_{ds}_{best_tag}.json"
            test_methods = [
                ("Denoised+New_Candidate", PreDenoisedNewCandidateRunner(best_var, best_strg, base_name, model)),
                ("New_Candidate", BaseSelectorWithGFRidgeDetail(base_name, model)),
                ("GFF_original", GFFOriginalRunner()),
                ("Patel_IFS_fixed", FixedKappaRunner(0.0, 1.0)),
            ]
            m_names = [m[0] for m in test_methods]

            if test_cache.exists() and not args.tiny:
                d_tst = json.loads(test_cache.read_text(encoding="utf-8"))
                tst_rc, tst_rn = d_tst["clean"], d_tst["noisy"]
                print(f"  [CACHE] Loaded {test_cache.name}", flush=True)
            else:
                t1 = time.perf_counter()
                tasks_t = [(spec, cid, test_methods) for cid in sorted(test_ids)]
                tst_rc, tst_rn = [], []
                for rc, rn in ex.map(_test_case_worker, tasks_t):
                    tst_rc.extend(rc)
                    tst_rn.extend(rn)
                if not args.tiny:
                    test_cache.write_text(json.dumps({"clean": tst_rc, "noisy": tst_rn}), encoding="utf-8")
                print(f"  [DONE] Test evaluation (all 6 conds, 4 methods) in {time.perf_counter()-t1:.1f}s.", flush=True)

            # Aggregate 3 test regimes separately:
            # A) Noisy inputs (5 noisy conds) vs clean ground truth (a, b)
            # B) Noisy inputs (5 noisy conds) vs noisy inputs (an, bn)
            # C) Clean inputs (clean cond) vs clean inputs (a, b)
            c_noisy_vs_clean, sum_noisy_vs_clean = _aggregate_subset(tst_rc, "method", m_names, test_ids, noisy_conds)
            c_noisy_vs_noisy, sum_noisy_vs_noisy = _aggregate_subset(tst_rn, "method", m_names, test_ids, noisy_conds)
            c_clean_only, sum_clean_only = _aggregate_subset(tst_rc, "method", m_names, test_ids, ["clean"])

            save_csv(out_dir / f"{ds}_3_test_noisy_vs_clean.csv", sum_noisy_vs_clean)
            save_csv(out_dir / f"{ds}_3_test_noisy_vs_noisy.csv", sum_noisy_vs_noisy)
            save_csv(out_dir / f"{ds}_3_test_clean_inputs.csv", sum_clean_only)

            # Full paired comparison family: Denoised+New_Candidate minus each of 3 comparators x 8 metrics x 3 regimes = 72 tests
            full_sig_rows = []
            for reg_label, cmap in [
                ("Noisy_vs_CleanRef", c_noisy_vs_clean),
                ("Noisy_vs_NoisyInputs", c_noisy_vs_noisy),
                ("Clean_Inputs", c_clean_only),
            ]:
                reg_rows = []
                for comp in ("New_Candidate", "GFF_original", "Patel_IFS_fixed"):
                    for mk in METRIC_KEYS:
                        st = paired_stats(cmap["Denoised+New_Candidate"][mk], cmap[comp][mk], f"{reg_label} | Denoised vs {comp} [{mk}]")
                        reg_rows.append({"regime": reg_label, "comparator": comp, "metric": mk, **st})
                apply_holm_correction(reg_rows, out_key="holm_p_within_regime")
                full_sig_rows.extend(reg_rows)

            apply_holm_correction(full_sig_rows, out_key="holm_p_full_family")
            save_csv(out_dir / f"{ds}_3_test_significance.csv", full_sig_rows)

            summary["datasets"][ds] = {
                "dev_selected_denoiser": selected_info[ds],
                "dev_selection_vs_clean": dev_sum_clean,
                "dev_selection_vs_noisy": dev_sum_noisy,
                "test_noisy_vs_clean": sum_noisy_vs_clean,
                "test_noisy_vs_noisy": sum_noisy_vs_noisy,
                "test_clean_inputs": sum_clean_only,
                "test_significance": full_sig_rows,
                "elapsed_s": round(time.perf_counter() - t_ds, 1),
            }

    print("\n--- Task 3: Clean Single-Thread CPU Timing ---", flush=True)
    summary["timing"] = run_timing_subprocess(selected_info, out_dir, args.tiny)
    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (out_dir / "task3_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nTASK 3 DONE in {summary['total_elapsed_s']}s -> {out_dir / 'task3_summary.json'}", flush=True)
    if not args.tiny:
        from phase1_7_report import build_report

        build_report(out_dir)


if __name__ == "__main__":
    main()
