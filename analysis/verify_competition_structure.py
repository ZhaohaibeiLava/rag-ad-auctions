"""Read saved matched-profile outputs and verify independent scalar references.

No imports from the auction engine. Threshold-CDF integration uses the earlier
standard-library integration reference. Every deduplicated horizon is checked
using a grouped rival-count reference, rather than all-advertiser active sets.
T=2 is additionally checked by explicit first-winner enumeration.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from verify_incentive_decomposition import integral


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEFAULT_OUTPUT = RESULTS / "competition_structure_2026-12-06"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=None)
def one_round(report, competitor_weight):
    if competitor_weight == 0:
        return 1.0, 0.0
    f = lambda z: z / (z + competitor_weight)
    count = f(report)
    charge = report * count - integral(f, 0.0, report)
    return count, charge


@lru_cache(maxsize=None)
def grouped_rivals(report, rounds, small_count, small_weight, big_present, big_weight):
    """Independent focal reference with at most two rival weight types.

    Only the number of exchangeable small rivals and the presence of the large
    rival matter. An own win ends continuation. Current charge comes from
    threshold-CDF quadrature, not the core engine's analytic payment function.
    """
    if rounds == 0:
        return 0.0, 0.0
    competitor_weight = small_count * small_weight + big_present * big_weight
    count, charge = one_round(report, competitor_weight)
    total = report + competitor_weight
    if small_count:
        next_count, next_charge = grouped_rivals(
            report, rounds - 1, small_count - 1, small_weight, big_present, big_weight)
        probability = small_count * small_weight / total
        count += probability * next_count
        charge += probability * next_charge
    if big_present:
        next_count, next_charge = grouped_rivals(
            report, rounds - 1, small_count, small_weight, 0, big_weight)
        probability = big_weight / total
        count += probability * next_count
        charge += probability * next_charge
    return count, charge


def explicit_two_round(report, rival_weights):
    rival_sum = math.fsum(rival_weights)
    count, charge = one_round(report, rival_sum)
    for weight in rival_weights:
        probability = weight / (report + rival_sum)
        next_count, next_charge = one_round(report, rival_sum - weight)
        count += probability * next_count
        charge += probability * next_charge
    return count, charge


def verify(output):
    metadata = json.loads((output / "metadata.json").read_text())
    original = json.loads((RESULTS / "metadata.json").read_text())
    curves, summaries = read_csv(output / "curves.csv"), read_csv(output / "summary.csv")
    if len(curves) != 3232 or len(summaries) != 32 or metadata["bid_grid"] != original["bid_grid"]:
        raise AssertionError("unexpected row count or report grid")
    grouped, max_gap = {}, {"independent_reference": 0.0, "explicit_two_round_reference": 0.0, "matched_profiles": 0.0,
                            "summary_accounting": 0.0}
    counts = {"independent_reference_rows": 0, "explicit_two_round_rows": 0, "matched_profile_rows": 0}

    def close(actual, expected, group, label):
        gap = abs(float(actual) - float(expected))
        max_gap[group] = max(gap, max_gap[group])
        if not math.isclose(float(actual), float(expected), rel_tol=3e-11, abs_tol=2e-13):
            raise AssertionError((label, actual, expected))

    for n in (6, 8):
        uniform = metadata["environments"][f"n{n}_uniform"]
        concentrated = metadata["environments"][f"n{n}_concentrated_70pct"]
        if uniform["q"] != concentrated["q"]:
            raise AssertionError("the two profiles do not have the same relevance weights")
        for env in (uniform, concentrated):
            weights = [q * v for q, v in zip(env["q"][1:], env["true_values"][1:])]
            close(math.fsum(weights), n - 1, "matched_profiles", "aggregate competition")
            expected_weights = ([1.0] * (n - 1) if env["profile"] == "uniform" else
                                [0.7 * (n - 1)] + [0.3 * (n - 1) / (n - 2)] * (n - 2))
            for actual, recorded, expected in zip(weights, env["rival_weighted_bids"], expected_weights):
                close(actual, expected, "matched_profiles", "predefined rival weight")
                close(recorded, expected, "matched_profiles", "recorded rival weight")
            for q, c in zip(env["q"], env["conditional_ctr"]):
                close(c, 0.1 * q, "matched_profiles", "CTR calibration")
                if not 0 < c <= 0.2:
                    raise AssertionError("invalid conditional CTR")
    fields = ("expected_allocation_count_a", "expected_cpc_sum_a", "expected_money_a",
              "expected_gross_click_value_a", "expected_utility_a")
    for row in curves:
        n, rounds = int(row["n"]), int(row["rounds"])
        profile, method, report = row["profile"], row["mechanism"], float(row["bid_a"])
        grouped.setdefault((n, rounds, profile, method), {})[report] = row
        env = metadata["environments"][f"n{n}_{profile}"]
        rivals = env["rival_weighted_bids"]
        if method == "sequential_with_replacement":
            count, charge = one_round(report, math.fsum(rivals))
            count, charge = rounds * count, rounds * charge
        elif profile == "uniform":
            count, charge = grouped_rivals(report, rounds, n - 1, 1.0, 0, 0.0)
        else:
            count, charge = grouped_rivals(report, rounds, n - 2,
                                           0.3 * (n - 1) / (n - 2), 1, 0.7 * (n - 1))
        expected = (count, charge, .1 * charge, .1 * count, .1 * (count - charge))
        for field, value in zip(fields, expected):
            close(row[field], value, "independent_reference", (n, rounds, profile, method, report, field))
        counts["independent_reference_rows"] += 1
        if method == "sequential_without_replacement" and rounds == 2:
            enumerated_count, enumerated_charge = explicit_two_round(report, tuple(rivals))
            close(count, enumerated_count, "explicit_two_round_reference", "grouped vs explicit T=2 count")
            close(charge, enumerated_charge, "explicit_two_round_reference", "grouped vs explicit T=2 charge")
            counts["explicit_two_round_rows"] += 1
        count_actual, charge_actual = float(row[fields[0]]), float(row[fields[1]])
        limit = rounds if method == "sequential_with_replacement" else 1.0
        if not -2e-13 <= count_actual <= limit + 2e-13 or not -2e-13 <= charge_actual <= report * count_actual + 2e-13:
            raise AssertionError("saved counts or critical prices violate bounds")
    if len(grouped) != 32 or any(sorted(group) != metadata["bid_grid"] for group in grouped.values()):
        raise AssertionError("every case must contain the unchanged report grid")
    for (n, rounds, profile, method), rows in grouped.items():
        if profile != "uniform" or not (rounds == 1 or method == "sequential_with_replacement"):
            continue
        other = grouped[n, rounds, "concentrated_70pct", method]
        for report, row in rows.items():
            for field in fields:
                close(row[field], other[report][field], "matched_profiles", (n, rounds, method, report, field))
            counts["matched_profile_rows"] += 1
    for row in summaries:
        n, rounds, profile, method = int(row["n"]), int(row["rounds"]), row["profile"], row["mechanism"]
        rows = grouped[n, rounds, profile, method]
        truth = rows[1.0]
        best = rows[float(row["best_grid_bid_a"])]
        fixed = rows[.8]
        close(best["expected_utility_a"], max(float(x["expected_utility_a"]) for x in rows.values()),
              "summary_accounting", "finite-grid selection")
        for prefix, source in (("truthful", truth), ("best_grid", best)):
            for short, field in (("utility_a", fields[4]), ("allocation_count_a", fields[0]),
                                 ("money_a", fields[2]), ("gross_click_value_a", fields[3])):
                close(row[prefix + "_" + short], source[field], "summary_accounting", prefix + short)
        truth_u, best_u, fixed_u = (float(x["expected_utility_a"]) for x in (truth, best, fixed))
        gain = best_u - truth_u
        saving = float(truth[fields[2]]) - float(best[fields[2]])
        loss = float(truth[fields[3]]) - float(best[fields[3]])
        derived = {"absolute_utility_gain_a": gain, "relative_utility_gain_a": gain / truth_u,
                   "payment_saving_a": saving, "gross_click_value_loss_a": loss,
                   "decomposition_residual": gain - saving + loss,
                   "fixed_0p8_utility_a": fixed_u, "fixed_0p8_absolute_gain_a": fixed_u - truth_u,
                   "fixed_0p8_relative_gain_a": (fixed_u - truth_u) / truth_u}
        for field, value in derived.items():
            close(row[field], value, "summary_accounting", field)
        if method == "sequential_with_replacement" or rounds == 1:
            if float(row["best_grid_bid_a"]) != 1.0:
                raise AssertionError("a one-round or replacement control selected a nontruthful bid")
            close(gain, 0.0, "summary_accounting", "control gain")
    for relative, expected in metadata["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise AssertionError("source hash changed: " + relative)
    for relative, expected in metadata["preserved_result_sha256"].items():
        if hashlib.sha256((RESULTS / relative).read_bytes()).hexdigest() != expected:
            raise AssertionError("an original or named old result changed: " + relative)
    for relative, expected in metadata["output_sha256"].items():
        if hashlib.sha256((output / relative).read_bytes()).hexdigest() != expected:
            raise AssertionError("new CSV hash changed: " + relative)
    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(), "status": "pass",
        "curve_rows": len(curves), "summary_rows": len(summaries), **counts,
        "max_absolute_discrepancy": max_gap,
        "checks": ["Profiles share q, calibrated fixed CTR, and aggregate rival weighted bids.",
                   "One-round threshold-CDF integration independently verifies all replacement rows.",
                   "Grouped small-rival-count/large-rival-presence recursion verifies every deduplicated report at every horizon, including n=8,T=7.",
                   "Explicit first-winner enumeration additionally verifies every deduplicated T=2 report.",
                   "Full focal one-round curves and all replacement curves match across profiles.",
                   "Saved allocation/price bounds and summary/payment decomposition identities hold.",
                   "Original root results, named old extensions, new source, and output hashes match."],
        "scope": "Exact finite cases; no MC, CI, continuous optimum, or general concentration theorem.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == RESULTS.resolve() or not output.is_relative_to(RESULTS.resolve()):
        parser.error("output must be the dedicated results subfolder")
    result = verify(output)
    (output / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
