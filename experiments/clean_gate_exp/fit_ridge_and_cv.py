"""Step 2 (cont.) & Step 3: Fit dev-only Ridge models (A5-Soft-NewGate), run 12-subject
BraTS dev LOSO cross-validation vs A4-Soft-NewGate, and verify source-order symmetry.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SOFT_EXP_DIR = REPO_ROOT / "experiments" / "soft_base_exp"
for _p in (REPO_ROOT, SOFT_EXP_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_metrics import FastPairMetricCache
from noise_estimators import (
    FROZEN_SOFT_BASE_CFG,
    CleanGateConfig,
    CleanGateSoftRunner,
    extract_features_with_estimator,
)
from soft_base import compute_b2_scores, compute_base_weights_from_scores
from src.evaluation.metrics import EPS, edges
from src.fusion.gf_ridge import FusionPair, compute_ablation_detail
from src.fusion.guided_filter import guided_denoise, max_abs_detail
from src.fusion.ridge_regression import (
    FROZEN_PHASE1_9_CONFIG,
    L2_REG,
    fit_ridge_subset,
    modality_feature_vector,
)

_ns_spec = importlib.util.spec_from_file_location(
    "noise_simulation", REPO_ROOT / "src" / "preprocessing" / "noise_simulation.py"
)
_ns_mod = importlib.util.module_from_spec(_ns_spec)
_ns_spec.loader.exec_module(_ns_mod)
SEED_BASE_INTERNAL = _ns_mod.SEED_BASE_INTERNAL
corrupt_rician = _ns_mod.corrupt_rician

EXTENDED_KAPPA_GRID = np.arange(0.0, 8.5, 0.5, dtype=np.float64)

HARVARD_CONDITIONS = [
    ("clean", 0.0, 0.0),
    ("both_2pct", 0.02, 0.02),
    ("both_5pct", 0.05, 0.05),
    ("both_10pct", 0.10, 0.10),
    ("CT_high", 0.10, 0.02),
    ("MRI_high", 0.02, 0.10),
]

BRATS_CONDITIONS = [
    ("clean", 0.0, 0.0),
    ("both_2pct", 0.02, 0.02),
    ("both_5pct", 0.05, 0.05),
    ("both_10pct", 0.10, 0.10),
    ("T1_high", 0.10, 0.02),
    ("T2_high", 0.02, 0.10),
]


class FastEdgeMetric:
    """Exact EdgeMetric restricted to nonzero source-gradient pixels (0.0 numerical diff)."""

    def __init__(self, a: np.ndarray, b: np.ndarray) -> None:
        self.sources = []
        denom = 0.0
        for s in (a, b):
            gs, as_ = edges(np.asarray(s, dtype=np.float64))
            nz = gs > 0.0
            self.sources.append((nz, gs[nz], as_[nz]))
            denom += float(gs.sum())
        self.denom = denom

    def __call__(self, fused: np.ndarray) -> float:
        if self.denom <= EPS:
            return 1.0
        gf, af = edges(np.asarray(fused, dtype=np.float64))
        num = 0.0
        for nz, gs, as_ in self.sources:
            gfn = gf[nz]
            afn = af[nz]
            max_g = np.maximum(gs, gfn)
            ratio = np.divide(np.minimum(gs, gfn), max_g, out=np.ones_like(gs), where=max_g > EPS)
            angle = np.abs((as_ - afn + np.pi / 2.0) % np.pi - np.pi / 2.0)
            aa = 1.0 - angle / (np.pi / 2.0)
            qg = 0.9994 / (1.0 + np.exp(-15.0 * (ratio - 0.5)))
            qa = 0.9879 / (1.0 + np.exp(-22.0 * (aa - 0.8)))
            num += float(np.sum(qg * qa * gs))
        return float(num / self.denom)


def _collect_case_labels_worker(payload: tuple) -> dict[str, Any]:
    domain, npz_path, case_id, uid, conditions, gate_cfg_dict = payload
    gcfg = CleanGateConfig.from_dict(gate_cfg_dict)
    p = FROZEN_PHASE1_9_CONFIG["per_dataset"][domain]["params"]
    ks = EXTENDED_KAPPA_GRID
    pairs = np.load(npz_path, allow_pickle=False)["pairs"]

    x_rows, y_rows, case_rows = [], [], []
    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        metric = FastEdgeMetric(a, b)

        for cond_idx, (cname, na, nb) in enumerate(conditions):
            repeats = 1 if cond_idx == 0 else 2
            for rep in range(repeats):
                seed = SEED_BASE_INTERNAL + uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                rng = np.random.default_rng(seed)
                an = corrupt_rician(a, na, rng)
                bn = corrupt_rician(b, nb, rng)

                pair = FusionPair(an, bn)
                feats = extract_features_with_estimator(pair, gcfg.estimator, q=gcfg.q)
                f1, f2 = feats
                e1 = max(0.0, float(f1[0]) - gcfg.tau)
                e2 = max(0.0, float(f2[0]) - gcfg.tau)

                s1, s2 = compute_b2_scores(
                    pair.ba, pair.bb, feats, gamma=p["gamma"], tau_n=gcfg.tau, base_win=p["base_win"]
                )
                base_soft, _ = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, FROZEN_SOFT_BASE_CFG)

                da_grid = [
                    guided_denoise(pair.da, (k1 * e1) ** 2, size=p["gf_win"]) if (e1 > 0.0 and k1 > 0.0) else pair.da
                    for k1 in ks
                ]
                db_grid = [
                    guided_denoise(pair.db, (k2 * e2) ** 2, size=p["gf_win"]) if (e2 > 0.0 and k2 > 0.0) else pair.db
                    for k2 in ks
                ]

                best_q, best_k1, best_k2 = -1.0, 0.0, 0.0
                for k1, da_c in zip(ks, da_grid):
                    for k2, db_c in zip(ks, db_grid):
                        q = metric(np.clip(base_soft + max_abs_detail(da_c, db_c), 0.0, 1.0))
                        if q > best_q + 1e-12:
                            best_q, best_k1, best_k2 = q, float(k1), float(k2)
                        if e2 == 0.0:
                            break
                    if e1 == 0.0:
                        break

                x_rows.append(modality_feature_vector(f1, f2))
                y_rows.append(best_k1)
                case_rows.append(case_id)

                x_rows.append(modality_feature_vector(f2, f1))
                y_rows.append(best_k2)
                case_rows.append(case_id)

    return {"case_id": case_id, "x": np.asarray(x_rows, dtype=np.float64), "y": np.asarray(y_rows, dtype=np.float64), "c": case_rows}


def _eval_loso_fold_worker(payload: tuple) -> list[dict[str, Any]]:
    npz_path, case_id, uid, gate_cfg_dict, ridge_oof = payload
    gcfg = CleanGateConfig.from_dict(gate_cfg_dict)
    p = FROZEN_PHASE1_9_CONFIG["per_dataset"]["brats"]["params"]
    pairs = np.load(npz_path, allow_pickle=False)["pairs"]

    rows = []
    for slice_idx in range(pairs.shape[0]):
        a = np.asarray(pairs[slice_idx, 0], dtype=np.float64)
        b = np.asarray(pairs[slice_idx, 1], dtype=np.float64)
        mcache = FastPairMetricCache(a, b)

        for cond_idx, (cname, na, nb) in enumerate(BRATS_CONDITIONS):
            repeats = 1 if cond_idx == 0 else 2
            for rep in range(repeats):
                seed = SEED_BASE_INTERNAL + uid * 10000 + slice_idx * 100 + cond_idx * 10 + rep
                rng = np.random.default_rng(seed)
                an = corrupt_rician(a, na, rng)
                bn = corrupt_rician(b, nb, rng)

                pair = FusionPair(an, bn)
                feats = extract_features_with_estimator(pair, gcfg.estimator, q=gcfg.q)
                s1, s2 = compute_b2_scores(
                    pair.ba, pair.bb, feats, gamma=p["gamma"], tau_n=gcfg.tau, base_win=p["base_win"]
                )
                base_soft, _ = compute_base_weights_from_scores(pair.ba, pair.bb, s1, s2, FROZEN_SOFT_BASE_CFG)

                det_a4, _, _ = compute_ablation_detail(
                    pair, "guided_gated", kappa=p["kappa"], tau_n=gcfg.tau, gf_win=p["gf_win"], features=feats
                )
                det_a5, _, _ = compute_ablation_detail(
                    pair,
                    "guided_ridge",
                    kappa=p["kappa"],
                    tau_n=gcfg.tau,
                    gf_win=p["gf_win"],
                    ridge_model=ridge_oof,
                    features=feats,
                )

                for mname, det_arr in (("A4_Soft_NewGate", det_a4), ("A5_Soft_NewGate", det_a5)):
                    fused = np.clip(base_soft + det_arr, 0.0, 1.0)
                    sc = mcache.eval_subset(fused, include_ms_ssim=True, include_nmi=True)
                    rows.append(
                        {
                            "case_id": case_id,
                            "slice_index": slice_idx,
                            "condition": cname,
                            "repeat": rep,
                            "method": mname,
                            **sc,
                        }
                    )
    return rows


def check_symmetry(per_domain_gates: dict[str, CleanGateConfig], ridge_models: dict[str, dict], data_root: Path) -> dict:
    rng = np.random.default_rng(20261206)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    a_syn = np.clip(0.45 + 0.35 * np.sin(xx / 7.0) * np.cos(yy / 9.0), 0.0, 1.0)
    b_syn = np.clip(0.45 + 0.35 * np.cos(xx / 6.0) * np.sin(yy / 5.0), 0.0, 1.0)
    pairs = [
        ("syn_clean", a_syn, b_syn),
        (
            "syn_asym",
            np.clip(a_syn + rng.normal(0.0, 0.10, a_syn.shape), 0.0, 1.0),
            np.clip(b_syn + rng.normal(0.0, 0.02, b_syn.shape), 0.0, 1.0),
        ),
        ("tie", a_syn.copy(), a_syn.copy()),
    ]
    h_npz = data_root / "fuzzy_fusion" / "data" / "TRAIN_01.npz"
    b_npz = data_root / "fuzzy_fusion" / "data_brats" / "BRATS_457.npz"
    if h_npz.exists():
        hp = np.load(h_npz)["pairs"][0]
        pairs.append(("harvard_clean", hp[0].astype(np.float64), hp[1].astype(np.float64)))
    if b_npz.exists():
        bp = np.load(b_npz)["pairs"][1]
        pairs.append(("brats_clean", bp[0].astype(np.float64), bp[1].astype(np.float64)))

    max_f_diff = 0.0
    max_w_err = 0.0
    for dom in ("harvard", "brats"):
        gcfg = per_domain_gates[dom]
        for det in ("A4", "A5"):
            runner = CleanGateSoftRunner.from_domain_params(
                dom, det, gcfg, ridge_model=ridge_models[dom] if det == "A5" else None
            )
            for pname, i1, i2 in pairs:
                f12, w12 = runner.fuse_with_weights(i1, i2)
                f21, w21 = runner.fuse_with_weights(i2, i1)
                df = float(np.max(np.abs(f12 - f21)))
                dw = float(np.max(np.abs(w12 + w21 - 1.0)))
                max_f_diff = max(max_f_diff, df)
                max_w_err = max(max_w_err, dw)
                assert df < 1e-6, f"Symmetry violated: {dom}/{det}/{pname} df={df}"
                assert dw < 1e-6, f"Weight error: {dom}/{det}/{pname} dw={dw}"
    return {"status": "PASS", "max_fused_asymmetry": max_f_diff, "max_weight_err": max_w_err}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-gate-config",
        type=Path,
        default=REPO_ROOT / "results" / "clean_gate_exp" / "frozen_clean_gate_config.json",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg_json = json.loads(args.frozen_gate_config.read_text(encoding="utf-8"))
    per_domain_gates = {
        dom: CleanGateConfig.from_dict(cfg_json["per_domain"][dom]["gate"])
        for dom in ("harvard", "brats")
    }

    ckpt_dir = args.frozen_gate_config.parent / "dev" / "label_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ridge_models: dict[str, dict[str, Any]] = {}
    brats_case_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for dom in ("harvard", "brats"):
        if dom == "harvard":
            ddir = args.data_root / "fuzzy_fusion" / "data"
            split = json.loads((ddir / "split.json").read_text(encoding="utf-8"))
            dev_ids = sorted(split["development"])
            uid_map = {k: int(v) for k, v in split["case_uid"].items()}
            conds = HARVARD_CONDITIONS
        else:
            ddir = args.data_root / "fuzzy_fusion" / "data_brats"
            split = json.loads((ddir / "split.json").read_text(encoding="utf-8"))
            dev_ids = sorted(split["development"])
            uid_map = {sid: int(sid.split("_")[1]) for sid in dev_ids}
            conds = BRATS_CONDITIONS

        dom_ckpt = ckpt_dir / dom
        dom_ckpt.mkdir(parents=True, exist_ok=True)
        pending = []
        case_res = {}
        for cid in dev_ids:
            cp = dom_ckpt / f"{cid}.pkl"
            if cp.exists():
                with open(cp, "rb") as fh:
                    case_res[cid] = pickle.load(fh)
            else:
                pending.append((dom, ddir / f"{cid}.npz", cid, uid_map[cid], conds, per_domain_gates[dom].to_dict()))

        done = len(dev_ids) - len(pending)
        if done:
            print(f"[{dom.upper()}] Resumed {done}/{len(dev_ids)} label caches", flush=True)
        if pending:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_collect_case_labels_worker, t): t[2] for t in pending}
                for fut in concurrent.futures.as_completed(futs):
                    cid = futs[fut]
                    res = fut.result()
                    tmp = dom_ckpt / f"{cid}.pkl.tmp"
                    with open(tmp, "wb") as fh:
                        pickle.dump(res, fh)
                    os.replace(tmp, dom_ckpt / f"{cid}.pkl")
                    case_res[cid] = res
                    done += 1
                    if done % 5 == 0 or done == len(dev_ids):
                        print(f"  [{dom.upper()}] Labels {done}/{len(dev_ids)} done", flush=True)

        x_all = np.concatenate([case_res[cid]["x"] for cid in dev_ids], axis=0)
        y_all = np.concatenate([case_res[cid]["y"] for cid in dev_ids], axis=0)
        if dom == "brats":
            for cid in dev_ids:
                brats_case_data[cid] = (case_res[cid]["x"], case_res[cid]["y"])

        rm = fit_ridge_subset(
            x_all,
            y_all,
            cols=None,
            l2=L2_REG,
            clip=(0.0, 8.0),
            noise_floor=per_domain_gates[dom].tau,
        )
        ridge_models[dom] = rm
        print(f"  [{dom.upper()}] Fitted Ridge (N={len(y_all)}, R2={rm['dev_r2']:.4f}, RMSE={rm['dev_rmse']:.4f})", flush=True)

    # 12-subject BraTS dev LOSO cross-validation: A5-Soft-NewGate vs A4-Soft-NewGate
    print("[BRATS DEV CV] Running 12-fold subject-level LOSO CV...", flush=True)
    bdir = args.data_root / "fuzzy_fusion" / "data_brats"
    dev_brats_ids = sorted(brats_case_data.keys())
    loso_tasks = []
    for held_out in dev_brats_ids:
        x_tr = np.concatenate([brats_case_data[c][0] for c in dev_brats_ids if c != held_out], axis=0)
        y_tr = np.concatenate([brats_case_data[c][1] for c in dev_brats_ids if c != held_out], axis=0)
        rm_oof = fit_ridge_subset(
            x_tr, y_tr, cols=None, l2=L2_REG, clip=(0.0, 8.0), noise_floor=per_domain_gates["brats"].tau
        )
        uid = int(held_out.split("_")[1])
        loso_tasks.append((bdir / f"{held_out}.npz", held_out, uid, per_domain_gates["brats"].to_dict(), rm_oof))

    cv_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(_eval_loso_fold_worker, loso_tasks):
            cv_rows.extend(part)
    cv_df = pd.DataFrame(cv_rows)
    mcols = ["qabf", "ssim", "ms_ssim", "vif", "nmi"]
    cv_case = (
        cv_df.groupby(["method", "case_id", "condition"], as_index=False)[mcols]
        .mean()
        .groupby(["method", "case_id"], as_index=False)[mcols]
        .mean()
    )
    cv_dir = args.frozen_gate_config.parent / "dev"
    cv_case.to_csv(cv_dir / "brats_dev_loso_cv_per_case.csv", index=False)
    cv_summary = cv_case.groupby("method", as_index=False)[mcols].mean()
    cv_summary.to_csv(cv_dir / "brats_dev_loso_cv_summary.csv", index=False)

    # Symmetry check on A4-Soft-NewGate and A5-Soft-NewGate
    sym = check_symmetry(per_domain_gates, ridge_models, args.data_root)
    print(f"[SYMMETRY] PASS (max fused diff={sym['max_fused_asymmetry']:.2e}, max weight err={sym['max_weight_err']:.2e})", flush=True)

    # Save Ridge models & CV summary into frozen_clean_gate_config.json
    for dom in ("harvard", "brats"):
        cfg_json["per_domain"][dom]["a5_ridge_model"] = ridge_models[dom]
    cfg_json["brats_dev_loso_cv"] = cv_summary.to_dict(orient="records")
    cfg_json["symmetry_check"] = sym
    args.frozen_gate_config.write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    print("\n=== BRATS DEV 12-FOLD LOSO CV SUMMARY ===")
    print(cv_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Completed in {time.perf_counter() - t0:.1f}s -> {args.frozen_gate_config}", flush=True)


if __name__ == "__main__":
    main()
