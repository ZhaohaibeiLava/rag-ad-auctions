"""Audit saved experiment artifacts without generating new random samples."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT / "results" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    meta = json.loads((ROOT / "results/metadata.json").read_text())
    for relative, expected in meta["source_sha256"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError("Source changed after experiment: " + relative)
    comparisons = read_csv("fixed_bid_comparisons.csv")
    with np.load(ROOT / "results/heldout_focal_utilities.npz", allow_pickle=False) as raw:
        for row in comparisons:
            method = row["mechanism"]
            suffix = "_analytic_bid_0p2" if row["candidate_rule"] == "analytic_counterexample_bid" else "_train_selected"
            truth = raw[method + "_truthful"]
            candidate = raw[method + suffix]
            assert truth.shape == candidate.shape == (meta["test_draws"],)
            difference = candidate - truth
            mean = float(difference.mean())
            se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
            expected = {
                "paired_mean_gain": mean, "paired_se_gain": se,
                "paired_ci95_lower": mean - 1.96 * se,
                "paired_ci95_upper": mean + 1.96 * se,
                "heldout_truthful_mean_utility": float(truth.mean()),
                "heldout_candidate_mean_utility": float(candidate.mean()),
            }
            for key, value in expected.items():
                np.testing.assert_allclose(float(row[key]), value, atol=2e-14, rtol=0,
                                           err_msg=method + ": " + key)
            if row["candidate_rule"] == "train_selected_fixed_bid":
                assert float(row["bid_a"]) == meta["training_selections"][method]["bid"]

    curves = read_csv("utility_curve.csv")
    assert len(curves) == 2 * 3 * len(meta["bid_grid"])
    for row in curves:
        gross = meta["environment"]["true_ctr"][0] * meta["environment"]["true_values"][0] * float(row["mean_allocation_count"])
        np.testing.assert_allclose(float(row["mean_utility"]), gross - float(row["mean_money"]), atol=2e-14)
    indexed = {(r["split"], r["mechanism"], float(r["bid_a"])): r for r in curves}
    max_gap = 0.
    for bid in meta["bid_grid"]:
        seq = indexed[("test", "sequential_without_replacement", bid)]
        joint = indexed[("test", "joint_top_k", bid)]
        max_gap = max(max_gap, abs(float(seq["exact_allocation_count"]) - float(joint["exact_allocation_count"])))
    assert max_gap < 2e-13
    grid = read_csv("exact_gain_map.csv")
    symmetric = read_csv("symmetric_robustness_exact.csv")
    competitor_size = len(meta["gain_map"]["competitor_value_grid"])
    assert len(grid) == competitor_size ** 2
    assert len(symmetric) == 2 * len(meta["bid_grid"])
    for rows in (comparisons, curves, grid, symmetric):
        assert all("nan" not in str(row).lower() for row in rows)
    summary = {
        "source_hashes_verified": len(meta["source_sha256"]),
        "heldout_paired_comparisons_recomputed": len(comparisons),
        "curve_rows_verified": len(curves),
        "exact_inclusion_probability_max_gap": max_gap,
        "synthetic_grid_cells_verified": len(grid),
        "symmetric_curve_rows_verified": len(symmetric),
        "audit": "Recomputed saved-data statistics and verified experiment source hashes. No new random samples.",
    }
    (ROOT / "results/verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
