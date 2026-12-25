"""Verify the saved decomposition with independent threshold-CDF integration.

Standard library only: no imports from auctions.py or the decomposition runner.
This also checks identities against the unchanged original exact-result CSV.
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
RESULTS = ROOT / "results"
DEFAULT_OUTPUT = RESULTS / "incentive_decomposition_2026-12-06"


def integral(f, start, stop, tolerance=1e-13):
    """Adaptive Simpson integration, independent of the engine's log formula."""
    def simpson(a, b, fa, fm, fb):
        return (b - a) * (fa + 4 * fm + fb) / 6.0

    def refine(a, b, fa, fm, fb, whole, tol, depth):
        middle = (a + b) / 2.0
        left_mid, right_mid = (a + middle) / 2.0, (middle + b) / 2.0
        fl, fr = f(left_mid), f(right_mid)
        left = simpson(a, middle, fa, fl, fm)
        right = simpson(middle, b, fm, fr, fb)
        delta = left + right - whole
        if abs(delta) <= 15 * tol:
            return left + right + delta / 15.0
        if depth == 0:
            raise ArithmeticError("independent integration did not meet tolerance")
        return (refine(a, middle, fa, fl, fm, left, tol / 2, depth - 1)
                + refine(middle, b, fm, fr, fb, right, tol / 2, depth - 1))

    middle = (start + stop) / 2.0
    fa, fm, fb = f(start), f(middle), f(stop)
    return refine(start, stop, fa, fm, fb,
                  simpson(start, stop, fa, fm, fb), tolerance, 30)


def one_round_utility(report, competing_weight):
    # v_A=1, q_A=1, c_A=.1; integrate F rather than reuse a payment formula.
    f = lambda z: z / (z + competing_weight)
    return 0.1 * ((1.0 - report) * f(report) + integral(f, 0.0, report))


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify(output):
    summary = json.loads((output / "summary.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    transitions = read_csv(output / "transitions.csv")
    components = {r["component"]: float(r["value"]) for r in read_csv(output / "components.csv")}
    if len(transitions) != 2 or {r["first_winner"] for r in transitions} != {"B", "C"}:
        raise AssertionError("expected both possible opponent-first transitions")
    gaps = []

    def close(actual, expected, label):
        gap = abs(float(actual) - expected)
        gaps.append(gap)
        if not math.isclose(float(actual), expected, rel_tol=2e-12, abs_tol=3e-14):
            raise AssertionError((label, actual, expected))

    close(integral(lambda x: x ** 3, 0.0, 1.0), 0.25, "integration reference polynomial")
    truth, shade = 1.0, 0.2
    current_truth = one_round_utility(truth, 1.01)
    current_shade = one_round_utility(shade, 1.01)
    expected_probability = expected_within = second_truth = second_shade = 0.0
    for row in transitions:
        winner = row["first_winner"]
        first_weight = 1.0 if winner == "B" else 0.01
        remaining_weight = 0.01 if winner == "B" else 1.0
        p_truth = first_weight / (truth + 1.01)
        p_shade = first_weight / (shade + 1.01)
        u_truth = one_round_utility(truth, remaining_weight)
        u_shade = one_round_utility(shade, remaining_weight)
        probability = (p_shade - p_truth) * u_truth
        within = p_shade * (u_shade - u_truth)
        expected = {"p_truth": p_truth, "p_shade": p_shade,
                    "u_cont_truth": u_truth, "u_cont_shade": u_shade,
                    "continuation_truth_contribution": p_truth * u_truth,
                    "continuation_shade_contribution": p_shade * u_shade,
                    "probability_effect": probability, "within_state_effect": within,
                    "round2_gain": p_shade * u_shade - p_truth * u_truth}
        for field, value in expected.items():
            close(row[field], value, winner + ":" + field)
        if probability <= 0 or within > 3e-14:
            raise AssertionError("transition probability gain/within-state loss signs failed")
        expected_probability += probability
        expected_within += within
        second_truth += p_truth * u_truth
        second_shade += p_shade * u_shade
    current = current_shade - current_truth
    total = current + expected_probability + expected_within
    checks = ["Adaptive threshold-CDF integration matches every current and conditional continuation utility.",
              "B/C unconditional entry probabilities and branch-specific effects match independent scalar formulas."]
    expected_components = {"current_round": current,
                           "transition_reweighting": expected_probability,
                           "within_state_report": expected_within,
                           "total_gain": total,
                           "second_round_total": second_shade - second_truth}
    for key, expected in expected_components.items():
        close(components[key], expected, key)
    expected_summary = {
        "truthful_utility_a": current_truth + second_truth,
        "shaded_utility_a": current_shade + second_shade,
        "exact_gain_a": total,
        "relative_gain_a": total / (current_truth + second_truth),
        "current_round_utility_truth": current_truth,
        "current_round_utility_shade": current_shade,
        "first_round_utility_gain": current,
        "truthful_second_round_utility": second_truth,
        "shaded_second_round_utility": second_shade,
        "second_round_utility_gain": second_shade - second_truth,
        "transition_reweighting_effect": expected_probability,
        "within_state_effect": expected_within,
        "decomposition_total": total,
        "decomposition_residual": 0.0, "future_decomposition_residual": 0.0,
    }
    for field, value in expected_summary.items():
        close(summary[field], value, field)
    if not (current < 0 < expected_probability and expected_within <= 0 < total):
        raise AssertionError("the expected decomposition sign pattern failed")
    checks.append("Three additive terms and round-two subtotal recover full-answer utility change with the stated attribution convention.")

    frozen = {(r["mechanism"], float(r["bid_a"])): r
              for r in read_csv(RESULTS / "counterexample_exact.csv")}
    frozen_truth = float(frozen[("sequential_without_replacement", truth)]["expected_utility_a"])
    frozen_shade = float(frozen[("sequential_without_replacement", shade)]["expected_utility_a"])
    close(summary["truthful_utility_a"], frozen_truth, "frozen truthful full utility")
    close(summary["shaded_utility_a"], frozen_shade, "frozen shaded full utility")
    close(total, frozen_shade - frozen_truth, "frozen exact counterexample gain")
    repeat_truth = float(frozen[("sequential_with_replacement", truth)]["expected_utility_a"])
    repeat_shade = float(frozen[("sequential_with_replacement", shade)]["expected_utility_a"])
    close(current_truth, repeat_truth / 2, "truth first round from replacement control")
    close(current_shade, repeat_shade / 2, "shade first round from replacement control")
    checks.append("Full gain matches the frozen exact counterexample; current utility equals half the frozen two-round replacement utility.")
    for source, expected in metadata["source_sha256"].items():
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
            raise AssertionError("source hash changed: " + source)
    for name, expected in metadata["preserved_result_sha256"].items():
        if hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() != expected:
            raise AssertionError("a preserved result changed: " + name)
    for name, expected in metadata["output_sha256"].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != expected:
            raise AssertionError("an output hash changed: " + name)
    checks.append("Source, original simulation, opportunity sweep, and new output hashes match recorded provenance.")
    return {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "status": "pass",
            "method": "Independent standard-library adaptive Simpson integration and scalar transition calculations.",
            "checks": checks, "numeric_comparisons": len(gaps),
            "max_absolute_discrepancy": max(gaps),
            "scope": "No Monte Carlo; attribution terms depend on the explicit reference convention."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == RESULTS.resolve() or not output.is_relative_to(RESULTS.resolve()):
        parser.error("output must be the new dedicated results subfolder")
    result = verify(output)
    (output / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
