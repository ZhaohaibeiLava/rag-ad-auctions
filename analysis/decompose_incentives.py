"""Exact two-round decomposition for the frozen three-advertiser example.

Run ``python analysis/decompose_incentives.py``.  This writes a new results
subfolder, without altering the core, prior simulation, or opportunity sweep.
The attribution convention uses truthful continuation utility in the change
of transition probabilities and shaded transition probability in the change
of within-state utility.  This is an accounting identity, not a new mechanism.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from auctions import exact_sequential


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEFAULT_OUTPUT = RESULTS / "incentive_decomposition_2026-12-06"
TRUTH = 1.0
SHADE = 0.2
Q = np.ones(3)
VALUES = np.array([1.0, 1.0, 0.01])
CTR = np.full(3, 0.1)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_result_hashes(output):
    return {str(p.relative_to(RESULTS)): sha256(p)
            for p in sorted(RESULTS.rglob("*"))
            if p.is_file() and not p.is_relative_to(output)}


def evaluate(report, active=(0, 1, 2), rounds=1):
    """Core exact expectations on a chosen eligible set, with A still active."""
    indices = np.asarray(active, dtype=int)
    bids = VALUES.copy()
    bids[0] = report
    return exact_sequential(Q[indices], bids[indices], VALUES[indices],
                            CTR[indices], rounds)


def calculate():
    first_truth = evaluate(TRUTH)
    first_shade = evaluate(SHADE)
    current = float(first_shade.utility[0] - first_truth.utility[0])
    transitions = []
    for opponent, label in ((1, "B"), (2, "C")):
        active = tuple(j for j in range(3) if j != opponent)
        cont_truth = float(evaluate(TRUTH, active).utility[0])
        cont_shade = float(evaluate(SHADE, active).utility[0])
        p_truth = float(first_truth.counts[opponent])
        p_shade = float(first_shade.counts[opponent])
        probability_effect = (p_shade - p_truth) * cont_truth
        within_state_effect = p_shade * (cont_shade - cont_truth)
        continuation_truth = p_truth * cont_truth
        continuation_shade = p_shade * cont_shade
        transitions.append({
            "first_winner": label,
            "remaining_ads": "+".join("ABC"[j] for j in active),
            "p_truth": p_truth, "p_shade": p_shade,
            "u_cont_truth": cont_truth, "u_cont_shade": cont_shade,
            "continuation_truth_contribution": continuation_truth,
            "continuation_shade_contribution": continuation_shade,
            "probability_effect": probability_effect,
            "within_state_effect": within_state_effect,
            "round2_gain": continuation_shade - continuation_truth,
        })
    probability = sum(row["probability_effect"] for row in transitions)
    within_state = sum(row["within_state_effect"] for row in transitions)
    second_truth = sum(row["continuation_truth_contribution"] for row in transitions)
    second_shade = sum(row["continuation_shade_contribution"] for row in transitions)
    total_truth = float(evaluate(TRUTH, rounds=2).utility[0])
    total_shade = float(evaluate(SHADE, rounds=2).utility[0])
    total_gain = total_shade - total_truth
    components = [
        {"component": "current_round", "value": current, "role": "additive_term"},
        {"component": "transition_reweighting", "value": probability, "role": "additive_term"},
        {"component": "within_state_report", "value": within_state, "role": "additive_term"},
        {"component": "total_gain", "value": total_gain, "role": "net_total"},
        {"component": "second_round_total", "value": second_shade - second_truth, "role": "continuation_subtotal"},
    ]
    summary = {
        "truthful_bid_a": TRUTH, "shaded_bid_a": SHADE,
        "truthful_utility_a": total_truth, "shaded_utility_a": total_shade,
        "exact_gain_a": total_gain, "relative_gain_a": total_gain / total_truth,
        "current_round_utility_truth": float(first_truth.utility[0]),
        "current_round_utility_shade": float(first_shade.utility[0]),
        "first_round_utility_gain": current,
        "truthful_second_round_utility": second_truth,
        "shaded_second_round_utility": second_shade,
        "second_round_utility_gain": second_shade - second_truth,
        "transition_reweighting_effect": probability,
        "within_state_effect": within_state,
        "decomposition_total": current + probability + within_state,
        "decomposition_residual": total_gain - (current + probability + within_state),
        "future_decomposition_residual": second_shade - second_truth - probability - within_state,
    }
    return components, transitions, summary


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == RESULTS.resolve() or not output.is_relative_to(RESULTS.resolve()):
        parser.error("output must be a dedicated results subfolder")
    before = original_result_hashes(output)
    components, transitions, summary = calculate()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "components.csv", components)
    write_csv(output / "transitions.csv", transitions)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if before != original_result_hashes(output):
        raise RuntimeError("an earlier result changed during decomposition")
    source_files = [ROOT / "analysis/auctions.py", Path(__file__).resolve(),
                    ROOT / "analysis/verify_incentive_decomposition.py"]
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__,
        "method": "Exact finite-state expectations in floating-point arithmetic; no Monte Carlo.",
        "environment": {"n": 3, "rounds": 2, "q": Q.tolist(),
                        "values": VALUES.tolist(), "conditional_ctr": CTR.tolist(),
                        "focal_advertiser": "A", "opponents_bid_truthfully": True,
                        "truthful_report_a": TRUTH, "fixed_shaded_report_a": SHADE},
        "decomposition_convention": {
            "identity": "U(a)-U(v) = [u_R(a)-u_R(v)] + sum_j[p_j(a)-p_j(v)]u_-j(v) + sum_j p_j(a)[u_-j(a)-u_-j(v)]",
            "probability_effect_reference": "truthful conditional continuation utility u_-j(v)",
            "within_state_reference": "shaded entry probability p_j(a)",
            "interpretation": "One explicit additive attribution convention; changing the reference convention changes individual terms, not the total.",
            "conditioning": "p_j is the unconditional probability that opponent j wins round1, not a probability conditional on A losing.",
        },
        "units": "Expected synthetic currency units per complete answer; conditional continuation utilities are per reached second-round state.",
        "scope": ["Fixed report chosen before realized auction noise; no per-draw rebidding.",
                  "Not a causal field experiment, new feasible auction, or convention-invariant attribution.",
                  "No new random draws, confidence intervals, market data, or LLM output.",
                  "The nonpositive within-state effect uses one remaining round and single-round truthfulness."],
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
        "preserved_result_sha256": before,
        "previous_results_unchanged": True,
        "output_sha256": {name: sha256(output / name) for name in ("components.csv", "transitions.csv", "summary.json")},
        "verification_command": "python analysis/verify_incentive_decomposition.py",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "summary": summary,
                      "transitions": transitions}, indent=2))


if __name__ == "__main__":
    main()
