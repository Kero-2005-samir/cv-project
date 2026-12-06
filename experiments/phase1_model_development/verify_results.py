"""Verify saved outputs and leakage controls independently of training."""

import csv
import json
from pathlib import Path

import numpy as np

from experiment import CONDITIONS, METHODS, predict
from fusion import EdgeMetric, FusionPair, corrupt, features, guided_filter_fusion

ROOT = Path(__file__).resolve().parent


def verify_manifest_and_split() -> dict:
    split = json.loads((ROOT / "data/split.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))["cases"]

    expected_total = len(split["development"]) + len(split["test"])
    assert len(manifest) == expected_total and expected_total > 0
    assert len({x["pair_sha256"] for x in manifest}) == expected_total
    assert not set(split["development"]) & set(split["test"])
    assert all(
        x["split"] == ("development" if x["case_id"] in split["development"] else "test")
        for x in manifest
    )
    return split


def verify_test_rows(split: dict, model_doc: dict) -> list[dict]:
    with open(ROOT / "results/test_results.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    draws_per_pair = sum(1 if i == 0 else 2 for i in range(len(CONDITIONS)))
    expected_instances = sum(
        int(np.load(ROOT / "data" / f"{cid}.npz")["pairs"].shape[0]) * draws_per_pair
        for cid in split["test"]
    )
    assert len(rows) == expected_instances * len(METHODS)
    assert {r["case_id"] for r in rows} == set(split["test"])
    assert set(model_doc["development_cases"]) == set(split["development"])

    keys = [(r["case_id"], r["slice_index"], r["condition"], r["rep"], r["method"]) for r in rows]
    assert len(set(keys)) == len(keys)

    for row in rows:
        vals = [float(row["qabf"]), float(row["alpha"]), float(row["mean_intensity_nmi"])]
        assert np.isfinite(vals).all()
        assert 0.0 <= float(row["alpha"]) <= 2.5

    return rows


def verify_seeded_replay(rows: list[dict], model_doc: dict) -> None:
    row_ols = next(r for r in rows if r["condition"] == "CT_high" and r["method"] == "noise_contrast_linear")
    a, b = np.load(ROOT / "data" / f"{row_ols['case_id']}.npz")["pairs"][int(row_ols["slice_index"])]
    rng = np.random.default_rng(int(row_ols["seed"]))
    an = corrupt(a, 0.1, rng)
    bn = corrupt(b, 0.02, rng)

    alpha = predict(model_doc["models"]["noise_contrast_linear"], features(an, bn))
    q_ols = EdgeMetric(a, b)(FusionPair(an, bn).fuse(alpha))
    assert np.isclose(alpha, float(row_ols["alpha"]), atol=1e-12)
    assert np.isclose(q_ols, float(row_ols["qabf"]), atol=1e-12)

    row_gf = next(r for r in rows if r["condition"] == "CT_high" and r["method"] == "guided_filter_ridge")
    fused_gf, k1, k2, _, _ = guided_filter_fusion(
        an,
        bn,
        model_doc["models"]["guided_filter_ridge"],
        alpha=model_doc["fixed_alpha"],
        return_details=True,
    )
    assert np.isclose(k1, float(row_gf["kappa_ct"]), atol=1e-12)
    assert np.isclose(k2, float(row_gf["kappa_mri"]), atol=1e-12)
    assert np.isclose(EdgeMetric(a, b)(fused_gf), float(row_gf["qabf"]), atol=1e-12)


def verify_aggregate_scores(rows: list[dict], split: dict) -> None:
    summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    for method in METHODS:
        per_case = [
            np.mean(
                [
                    np.mean(
                        [
                            float(r["qabf"])
                            for r in rows
                            if r["case_id"] == cid and r["condition"] == cond[0] and r["method"] == method
                        ]
                    )
                    for cond in CONDITIONS
                ]
            )
            for cid in sorted(split["test"])
        ]
        assert np.isclose(np.mean(per_case), summary["summary"][method]["qabf"], atol=1e-12)


def main() -> None:
    split = verify_manifest_and_split()
    model_doc = json.loads((ROOT / "results/models.json").read_text(encoding="utf-8"))
    rows = verify_test_rows(split, model_doc)
    verify_seeded_replay(rows, model_doc)
    verify_aggregate_scores(rows, split)
    print(
        "PASS: unique cases, train/test separation, finite outputs, unique rows, "
        "frozen development IDs, seeded replay and aggregate recomputation."
    )


if __name__ == "__main__":
    main()
