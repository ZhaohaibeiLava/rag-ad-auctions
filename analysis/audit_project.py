"""Audit saved project results without changing any experiment artifacts.

Run ``python -B analysis/audit_project.py``. Requires only NumPy and the Python
standard library. No generators or test suites are run. Existing verifiers are
called through their pure verify() functions, so frozen verification.json
files and their timestamps remain unchanged. The only output is JSON on stdout.
"""
from __future__ import annotations

import sys

# Must precede project imports, including the shared integration reference.
sys.dont_write_bytecode = True

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def snapshot(folder):
    """Record content and modification metadata; reads never change mtimes."""
    if not folder.exists():
        return {}
    saved = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            stat = path.stat()
            saved[str(path.relative_to(ROOT))] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            }
    return saved


def audit_original():
    """Recalculate saved statistics, rather than call the writing legacy CLI."""
    metadata = json.loads((RESULTS / "metadata.json").read_text())
    for relative, expected in metadata["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise AssertionError("original source changed: " + relative)
    errors = {"paired_statistics": 0.0, "curve_accounting": 0.0,
              "exact_inclusion_law": 0.0, "counterexample_consistency": 0.0,
              "sensitivity_accounting": 0.0}

    def close(actual, expected, group, label):
        error = abs(float(actual) - float(expected))
        errors[group] = max(errors[group], error)
        if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=2e-13):
            raise AssertionError((label, actual, expected))

    comparisons = read_csv(RESULTS / "fixed_bid_comparisons.csv")
    if len(comparisons) != 6:
        raise AssertionError("expected six saved paired comparisons")
    with np.load(RESULTS / "heldout_focal_utilities.npz", allow_pickle=False) as raw:
        for row in comparisons:
            method = row["mechanism"]
            suffix = ("_analytic_bid_0p2" if row["candidate_rule"] == "analytic_counterexample_bid"
                      else "_train_selected")
            truth = raw[method + "_truthful"]
            candidate = raw[method + suffix]
            if truth.shape != candidate.shape or truth.shape != (metadata["test_draws"],):
                raise AssertionError("unexpected paired utility sample shape")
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
            for field, value in expected.items():
                close(row[field], value, "paired_statistics", method + ":" + field)
            if row["candidate_rule"] == "train_selected_fixed_bid":
                if float(row["bid_a"]) != metadata["training_selections"][method]["bid"]:
                    raise AssertionError("training-selected report differs from metadata")

    curves = read_csv(RESULTS / "utility_curve.csv")
    grid = metadata["bid_grid"]
    if len(curves) != 2 * 3 * len(grid):
        raise AssertionError("unexpected original utility curve size")
    indexed = {(r["split"], r["mechanism"], float(r["bid_a"])): r for r in curves}
    if len(indexed) != len(curves):
        raise AssertionError("duplicate original curve row")
    c = metadata["environment"]["true_ctr"][0]
    v = metadata["environment"]["true_values"][0]
    max_se = {method: 0.0 for method in metadata["seeds"]["test"]}
    for row in curves:
        for prefix in ("mean", "exact"):
            count_key = "mean_allocation_count" if prefix == "mean" else "exact_allocation_count"
            charge_key = "mean_cpc_sum" if prefix == "mean" else "exact_cpc_sum"
            close(row[prefix + "_money"], c * float(row[charge_key]), "curve_accounting", "CTR payment scaling")
            utility = c * v * float(row[count_key]) - float(row[prefix + "_money"])
            close(row[prefix + "_utility"], utility, "curve_accounting", "click value minus payment")
        close(row["ci95_lower"], float(row["mean_utility"]) - 1.96 * float(row["se_utility"]),
              "curve_accounting", "pointwise lower interval")
        close(row["ci95_upper"], float(row["mean_utility"]) + 1.96 * float(row["se_utility"]),
              "curve_accounting", "pointwise upper interval")
        if row["split"] == "test" and float(row["se_utility"]) > 0:
            scaled_error = abs(float(row["mean_utility"]) - float(row["exact_utility"])) / float(row["se_utility"])
            max_se[row["mechanism"]] = max(max_se[row["mechanism"]], scaled_error)
    for method, value in max_se.items():
        if not math.isclose(value, metadata["max_heldout_mc_exact_difference_in_se_units"][method], abs_tol=2e-12):
            raise AssertionError("saved Monte Carlo/exact diagnostic differs from metadata")
    for split in ("train", "test"):
        for report in grid:
            seq = indexed[(split, "sequential_without_replacement", report)]
            joint = indexed[(split, "joint_top_k", report)]
            close(seq["exact_allocation_count"], joint["exact_allocation_count"],
                  "exact_inclusion_law", "joint/sequential exact inclusion")
    exact_rows = read_csv(RESULTS / "counterexample_exact.csv")
    for row in exact_rows:
        source = indexed[("test", row["mechanism"], float(row["bid_a"]))]
        for field, other in (("expected_allocation_count_a", "exact_allocation_count"),
                             ("expected_cpc_sum_a", "exact_cpc_sum"),
                             ("expected_money_a", "exact_money"),
                             ("expected_utility_a", "exact_utility")):
            close(row[field], source[other], "counterexample_consistency", field)
    for row in comparisons:
        method, report = row["mechanism"], float(row["bid_a"])
        expected = float(indexed[("test", method, report)]["exact_utility"]) - float(indexed[("test", method, 1.0)]["exact_utility"])
        close(row["exact_gain"], expected, "counterexample_consistency", "exact paired gain")

    sensitivity = read_csv(RESULTS / "exact_gain_map.csv")
    competitors = metadata["gain_map"]["competitor_value_grid"]
    if len(sensitivity) != len(competitors) ** 2:
        raise AssertionError("unexpected competitor-grid dimensions")
    profiles = {(float(r["value_b"]), float(r["value_c"])) for r in sensitivity}
    if profiles != {(b, c) for b in competitors for c in competitors}:
        raise AssertionError("competitor-grid profiles differ from the declared design")
    relative_gains = []
    for row in sensitivity:
        truth_u, best_u = float(row["truthful_utility_a"]), float(row["best_grid_utility_a"])
        gain = best_u - truth_u
        close(row["best_grid_gain_a"], gain, "sensitivity_accounting", "grid absolute gain")
        close(row["relative_gain"], gain / truth_u, "sensitivity_accounting", "grid relative gain")
        if float(row["best_grid_bid_a"]) not in grid:
            raise AssertionError("undeclared best-grid report")
        relative_gains.append(float(row["relative_gain"]))
    symmetric = read_csv(RESULTS / "symmetric_robustness_exact.csv")
    if len(symmetric) != 2 * len(grid):
        raise AssertionError("unexpected symmetric-curve dimensions")
    return {
        "status": "pass", "original_source_hashes_verified": len(metadata["source_sha256"]),
        "raw_paired_comparisons": len(comparisons), "utility_curve_rows": len(curves),
        "exact_counterexample_rows": len(exact_rows), "sensitivity_settings": len(sensitivity),
        "symmetric_curve_rows": len(symmetric), "max_absolute_discrepancy": errors,
        "max_test_curve_error_in_se_units": max(max_se.values()),
        "positive_sensitivity_settings": sum(gain > 0 for gain in relative_gains),
    }


def largest_gap(value):
    if isinstance(value, dict):
        return max((largest_gap(item) for item in value.values()), default=0.0)
    return float(value)


def audit_extensions():
    # Import only after read-only mode is set. Never invoke these modules' CLIs.
    from verify_opportunity_sweep import verify as opportunity
    from verify_incentive_decomposition import verify as decomposition
    from verify_competition_structure import verify as competition
    from verify_attention_discount import verify as attention

    outputs = {}
    for name, function in (("opportunity_sweep", opportunity),
                           ("incentive_decomposition", decomposition),
                           ("competition_structure", competition),
                           ("attention_discount", attention)):
        result = function(RESULTS / (name + "_2026-12-06"))
        if result.get("status") != "pass":
            raise AssertionError("extension did not pass: " + name)
        output = {"status": "pass", "check_groups": len(result["checks"])}
        for field in ("curve_rows_checked", "summary_rows_checked", "curve_rows", "summary_rows",
                      "numeric_comparisons", "independent_reference_rows", "explicit_two_round_rows",
                      "per_round_rows_checked", "backward_quadrature_outcomes_checked"):
            if field in result:
                output[field] = result[field]
        discrepancy = result.get("max_absolute_discrepancy", result.get("max_absolute_scalar_discrepancy", 0.0))
        output["max_absolute_discrepancy"] = largest_gap(discrepancy)
        outputs[name] = output
    return outputs


def main():
    results_before = snapshot(RESULTS)
    bytecode_before = snapshot(ROOT / "analysis/__pycache__")
    original = audit_original()
    extensions = audit_extensions()
    if snapshot(RESULTS) != results_before:
        raise AssertionError("result contents or modification timestamps changed during the audit")
    if snapshot(ROOT / "analysis/__pycache__") != bytecode_before:
        raise AssertionError("project bytecode changed during the read-only audit")
    print(json.dumps({
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass", "read_only": True, "generated_random_samples": 0,
        "original": original, "extensions": extensions,
        "result_files_unchanged": len(results_before),
        "result_contents_and_mtimes_unchanged": True,
        "project_bytecode_unchanged": True,
        "note": "Saved-data audit only. Original test suites and experiment generators were not run; no verification JSON was rewritten.",
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
