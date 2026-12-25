"""Independent scalar verification of the saved symmetric T-sweep.

Uses only the Python standard library.  It does not import auctions.py, call
its payment helper, or use its active-set recursion.  Equal-opponent survival
probabilities collapse the focal allocation process to the number of rivals.
Run after sweep_opportunities.py; writes only the new verification.json.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/opportunity_sweep_2026-12-06"


def scalar_equal_opponents(report, rounds, replacement=False):
    """Focal expectations from a scalar survival product, not active sets."""
    a = float(report)
    one_count = a / (a + 4.0)
    one_charge = 4.0 * (math.log1p(a / 4.0) - a / (a + 4.0))
    if replacement:
        count, charge = rounds * one_count, rounds * one_charge
    else:
        survival = 1.0
        charges = []
        for t in range(rounds):
            rivals = 4 - t
            charges.append(survival * rivals *
                           (math.log1p(a / rivals) - a / (a + rivals)))
            survival *= rivals / (a + rivals)
        count, charge = 1.0 - survival, math.fsum(charges)
    return {"expected_allocation_count_a": count,
            "expected_cpc_sum_a": charge,
            "expected_money_a": 0.1 * charge,
            "expected_gross_click_value_a": 0.1 * count,
            "expected_utility_a": 0.1 * (count - charge)}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify(output):
    metadata = json.loads((output / "metadata.json").read_text())
    original = json.loads((ROOT / "results/metadata.json").read_text())
    curves = read_csv(output / "curves.csv")
    summary = read_csv(output / "summary.csv")
    grid = original["bid_grid"]
    if metadata["bid_grid"] != grid or len(curves) != 808 or len(summary) != 8:
        raise AssertionError("grid or output dimensions differ from the design")
    checked, errors = [], {}
    grouped = {}
    for row in curves:
        method, rounds, report = row["mechanism"], int(row["rounds"]), float(row["bid_a"])
        grouped.setdefault((method, rounds), {})[report] = row
        count = float(row["expected_allocation_count_a"])
        charge = float(row["expected_cpc_sum_a"])
        count_limit = rounds if method == "sequential_with_replacement" else 1.0
        if not (-2e-14 <= count <= count_limit + 2e-14):
            raise AssertionError("expected counts violate the mechanism's allocation limit")
        if not (-2e-14 <= charge <= report * count + 2e-14):
            raise AssertionError("critical CPC charge violates its winning-bid bound")
        expected = scalar_equal_opponents(report, rounds,
                    replacement=method == "sequential_with_replacement")
        for field, target in expected.items():
            error = abs(float(row[field]) - target)
            errors[field] = max(error, errors.get(field, 0.0))
            if not math.isclose(float(row[field]), target, rel_tol=2e-12, abs_tol=2e-14):
                raise AssertionError((method, rounds, report, field, row[field], target))
    if len(grouped) != 8 or any(sorted(rows) != grid for rows in grouped.values()):
        raise AssertionError("each mechanism/T must contain exactly the inherited reports")
    checked.append("All 808 saved outcomes match independent scalar survival/payment calculations.")
    checked.append("Focal counts satisfy allocation limits and critical CPC charge is bounded by bid times expected wins.")

    for report in grid:
        left = grouped[("sequential_without_replacement", 1)][report]
        right = grouped[("sequential_with_replacement", 1)][report]
        for field in errors:
            if not math.isclose(float(left[field]), float(right[field]), abs_tol=2e-14):
                raise AssertionError("the two mechanisms differ at T=1")
    one_truth = 0.1 * (1.0 - 4.0 * math.log1p(1.0 / 4.0))
    for method in metadata["mechanisms"]:
        value = float(grouped[(method, 1)][1.0]["expected_utility_a"])
        if not math.isclose(value, one_truth, rel_tol=2e-13, abs_tol=2e-15):
            raise AssertionError("T=1 truthful utility fails its independent closed form")
    checked.append("T=1 mechanisms coincide throughout the grid; truthful U=.1[1-4log(1.25)].")

    for row in summary:
        method, rounds = row["mechanism"], int(row["rounds"])
        these = grouped[(method, rounds)]
        truthful, selected = these[1.0], these[float(row["best_grid_bid_a"])]
        if max(float(x["expected_utility_a"]) for x in these.values()) > float(selected["expected_utility_a"]) + 1e-14:
            raise AssertionError("summary report does not maximize the inherited grid")
        for prefix, source in (("truthful", truthful), ("best_grid", selected)):
            for short, full in (("allocation_count_a", "expected_allocation_count_a"),
                                ("money_a", "expected_money_a"),
                                ("gross_click_value_a", "expected_gross_click_value_a"),
                                ("utility_a", "expected_utility_a")):
                if not math.isclose(float(row[prefix + "_" + short]), float(source[full]), abs_tol=2e-14):
                    raise AssertionError("summary outcome differs from its saved curve")
        gain = float(selected["expected_utility_a"]) - float(truthful["expected_utility_a"])
        saving = float(truthful["expected_money_a"]) - float(selected["expected_money_a"])
        loss = float(truthful["expected_gross_click_value_a"]) - float(selected["expected_gross_click_value_a"])
        expected_summary = {"absolute_utility_gain_a": gain,
                            "relative_utility_gain_a": gain / float(truthful["expected_utility_a"]),
                            "payment_saving_a": saving, "gross_click_value_loss_a": loss,
                            "decomposition_residual": gain - saving + loss}
        for field, expected in expected_summary.items():
            if not math.isclose(float(row[field]), expected, rel_tol=2e-12, abs_tol=2e-14):
                raise AssertionError(("incorrect summary/decomposition", field))
        if not math.isclose(float(truthful["expected_allocation_count_a"]), rounds / 5.0, abs_tol=2e-14):
            raise AssertionError("symmetric truthful allocation is not T/n")
        if method == "sequential_with_replacement":
            if float(row["best_grid_bid_a"]) != 1.0 or abs(gain) > 2e-14:
                raise AssertionError("with-replacement control failed truthful optimum")
            if not math.isclose(float(truthful["expected_utility_a"]), rounds * one_truth, abs_tol=2e-14):
                raise AssertionError("with-replacement truthful utility is not T times one-round utility")
        elif rounds == 1:
            if float(row["best_grid_bid_a"]) != 1.0 or abs(gain) > 2e-14:
                raise AssertionError("deduplication T=1 control failed")
        elif not (float(row["best_grid_bid_a"]) < 1.0 and gain > 0):
            raise AssertionError("expected finite-grid shading gain is absent")
    checked.extend(["All 8 summaries maximize their saved finite grid and match curve outcomes.",
                    "Payment saving minus lost gross click value equals utility gain.",
                    "Symmetric truthful expected allocation count equals T/5.",
                    "With-replacement controls select truth for all four T; U scales linearly in T.",
                    "Deduplication T=1 selects truth; T=2,3,4 have profitable fixed grid underbids."])

    for relative, expected in metadata["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise AssertionError("source hash changed: " + relative)
    for name, expected in metadata["frozen_results_before_sha256"].items():
        if hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest() != expected:
            raise AssertionError("an original frozen result changed: " + name)
    for name, expected in metadata["output_sha256"].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise AssertionError("new output hash changed: " + name)
    checked.append("Core/new source, original frozen result, and new CSV hashes match provenance.")
    return {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "status": "pass",
            "verification_implementation": "Standard-library scalar calculations independent of auctions.py.",
            "curve_rows_checked": len(curves), "summary_rows_checked": len(summary),
            "checks": checked, "max_absolute_scalar_discrepancy": errors,
            "scope": "Exact finite-grid verification only; no Monte Carlo or confidence intervals."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == (ROOT / "results").resolve() or not output.is_relative_to((ROOT / "results").resolve()):
        parser.error("output must be the experiment's dedicated results subfolder")
    result = verify(output)
    (output / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
