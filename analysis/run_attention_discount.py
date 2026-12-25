"""Exact, separate attention-discount sensitivity for sequential RAG auctions.

The original auction allocation and critical CPC rules are unchanged.  The
actual conditional CTR at chronological slot t (zero indexed here) is
c_i * delta**t.  Both click value and actual monetary payment use this CTR.
No joint-auction placement or position-aware payment rule is specified or
tested.  This file does not modify the original experiment or core module.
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

from auctions import exact_sequential, single_round_expectations


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/attention_discount_2026-12-06"
MECHANISMS = ("sequential_without_replacement", "sequential_with_replacement")
CASES = (
    {"case": "main_n3_t2", "n": 3, "rounds": 2,
     "q": [1., 1., 1.], "values": [1., 1., .01],
     "base_ctr": [.1, .1, .1], "fixed_bid": .2},
    {"case": "symmetric_n5_t4", "n": 5, "rounds": 4,
     "q": [1.] * 5, "values": [1.] * 5,
     "base_ctr": [.1] * 5, "fixed_bid": .8},
)
METRICS = ("expected_allocation_count_a", "expected_cpc_sum_a",
           "expected_discounted_allocation_count_a", "expected_discounted_cpc_sum_a",
           "expected_clicks_a", "expected_gross_click_value_a", "expected_money_a",
           "expected_utility_a", "expected_utility_derivative_a")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_hashes():
    """Explicit old-artifact scope; never traverse concurrent new result folders."""
    paths = [ROOT / "requirements.txt", ROOT / "requirements-dev.txt"]
    paths += [p for p in (ROOT / "results").iterdir() if p.is_file()]
    for name in ("opportunity_sweep_2026-12-06", "incentive_decomposition_2026-12-06"):
        folder = ROOT / "results" / name
        if folder.exists():
            paths += [p for p in folder.rglob("*") if p.is_file()]
    paths += [p for p in (ROOT / "analysis").iterdir()
              if p.is_file() and "attention_discount" not in p.name
              and "competition_structure" not in p.name]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def round_coefficients(case, report, replacement):
    """Forward probability/derivative propagation over focal-survival states.

    States where A has already won are pruned because all its later outcomes
    are zero.  State probabilities are unconditional, not conditional on A
    surviving.  Current win counts plus surviving-state mass conserve one.
    """
    q = np.asarray(case["q"], dtype=float)
    bids = np.asarray(case["values"], dtype=float).copy()
    bids[0] = report
    value, ctr = case["values"][0], case["base_ctr"][0]
    states = {tuple(range(case["n"])): (1., 0.)}
    out = []
    cumulative_count = 0.
    for t in range(case["rounds"]):
        count = mass = derivative = 0.
        survival_before = sum(x[0] for x in states.values())
        later = {}
        for active, (prob, dprob) in states.items():
            idx = np.asarray(active, dtype=int)
            p, m = single_round_expectations(q[idx], bids[idx])
            local = active.index(0)
            own_q = float(q[0])
            other = sum(float(q[j] * bids[j]) for j in active if j != 0)
            total = own_q * report + other
            fprime = own_q * other / total**2
            one_utility = ctr * (value * float(p[local]) - float(m[local]))
            one_derivative = ctr * (value - report) * fprime
            count += prob * float(p[local])
            mass += prob * float(m[local])
            derivative += dprob * one_utility + prob * one_derivative
            if not replacement:
                for loc_j, j in enumerate(active):
                    if j == 0:
                        continue
                    next_active = tuple(k for k in active if k != j)
                    pj = float(p[loc_j])
                    dpj = -own_q * float(q[j] * bids[j]) / total**2
                    prev_prob, prev_derivative = later.get(next_active, (0., 0.))
                    later[next_active] = (prev_prob + prob * pj,
                        prev_derivative + dprob * pj + prob * dpj)
        cumulative_count += count
        survival_after = survival_before if replacement else sum(x[0] for x in later.values())
        if not replacement and not np.isclose(cumulative_count + survival_after, 1., atol=2e-14):
            raise AssertionError("unconditional focal-survival mass is not conserved")
        out.append({"round": t + 1, "expected_selection_count_a": count,
                    "expected_cpc_charge_a": mass,
                    "expected_gross_click_value_at_delta1_a": ctr * value * count,
                    "expected_money_at_delta1_a": ctr * mass,
                    "expected_utility_at_delta1_a": ctr * (value * count - mass),
                    "expected_utility_derivative_at_delta1_a": derivative,
                    "focal_survival_before": survival_before,
                    "focal_survival_after": survival_after})
        if not replacement:
            states = later
    return out


def discounted_outcome(case, rounds, delta):
    weights = np.power(delta, np.arange(case["rounds"], dtype=float))
    counts = np.array([r["expected_selection_count_a"] for r in rounds])
    masses = np.array([r["expected_cpc_charge_a"] for r in rounds])
    discounted_count = float(weights @ counts)
    discounted_mass = float(weights @ masses)
    clicks = case["base_ctr"][0] * discounted_count
    money = case["base_ctr"][0] * discounted_mass
    gross = case["values"][0] * clicks
    return {"expected_allocation_count_a": float(np.sum(counts)),
            "expected_cpc_sum_a": float(np.sum(masses)),
            "expected_discounted_allocation_count_a": discounted_count,
            "expected_discounted_cpc_sum_a": discounted_mass,
            "expected_clicks_a": clicks, "expected_gross_click_value_a": gross,
            "expected_money_a": money, "expected_utility_a": gross - money,
            "expected_utility_derivative_a": float(weights @ np.array([
                r["expected_utility_derivative_at_delta1_a"] for r in rounds]))}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_comparison(row, prefix, source, truth):
    for name in ("allocation_count_a", "discounted_allocation_count_a", "clicks_a",
                 "gross_click_value_a", "money_a", "utility_a"):
        row[prefix + "_" + name] = source["expected_" + name]
    if prefix != "truthful":
        gain = source["expected_utility_a"] - truth["expected_utility_a"]
        saving = truth["expected_money_a"] - source["expected_money_a"]
        loss = truth["expected_gross_click_value_a"] - source["expected_gross_click_value_a"]
        row[prefix + "_absolute_utility_gain_a"] = gain
        row[prefix + "_relative_utility_gain_a"] = gain / truth["expected_utility_a"]
        row[prefix + "_payment_saving_a"] = saving
        row[prefix + "_gross_click_value_loss_a"] = loss
        row[prefix + "_decomposition_residual"] = gain - saving + loss


def run(output):
    old_hashes = protected_hashes()
    original = json.loads((ROOT / "results/metadata.json").read_text())
    inherited = original["bid_grid"]
    probes = [1. - 10.**(-k) for k in range(2, 7)]
    grid = sorted(set(inherited + probes))
    deltas = [k / 20. for k in range(21)]
    output.mkdir(parents=True, exist_ok=True)
    per_round, curves, summaries = [], [], []
    cache = {}
    max_delta1_error = 0.
    for case in CASES:
        for method in MECHANISMS:
            repl = method == "sequential_with_replacement"
            for report in grid:
                rounds = round_coefficients(case, report, repl)
                cache[(case["case"], method, report)] = rounds
                for rr in rounds:
                    per_round.append({"case": case["case"], "mechanism": method,
                        "n": case["n"], "rounds": case["rounds"], "bid_a": report, **rr})
                bids = np.asarray(case["values"], dtype=float).copy()
                bids[0] = report
                old = exact_sequential(case["q"], bids, case["values"],
                                       case["base_ctr"], case["rounds"], replacement=repl)
                at_one = discounted_outcome(case, rounds, 1.)
                for actual, expected in ((at_one["expected_utility_a"], old.utility[0]),
                                         (at_one["expected_money_a"], old.money[0]),
                                         (at_one["expected_allocation_count_a"], old.counts[0])):
                    max_delta1_error = max(max_delta1_error, abs(actual - float(expected)))
                    if not np.isclose(actual, expected, rtol=2e-12, atol=2e-14):
                        raise AssertionError("delta=1 differs from frozen whole-answer implementation")
            for delta in deltas:
                outcomes = {a: discounted_outcome(case, cache[(case["case"], method, a)], delta)
                            for a in grid}
                for report, outcome in outcomes.items():
                    curves.append({"case": case["case"], "mechanism": method,
                        "n": case["n"], "rounds": case["rounds"], "delta": delta,
                        "bid_a": report, **outcome})
                truth = outcomes[1.]
                best_bid = max(grid, key=lambda a: outcomes[a]["expected_utility_a"])
                probe_bid = max(probes, key=lambda a: outcomes[a]["expected_utility_a"])
                fixed_bid = case["fixed_bid"]
                row = {"case": case["case"], "mechanism": method,
                       "n": case["n"], "rounds": case["rounds"], "delta": delta,
                       "candidate_count": len(grid), "truthful_bid_a": 1.,
                       "best_grid_bid_a": best_bid, "fixed_bid_a": fixed_bid,
                       "truthful_utility_derivative_a": truth["expected_utility_derivative_a"],
                       "best_local_probe_bid_a": probe_bid,
                       "best_local_probe_gain_a": outcomes[probe_bid]["expected_utility_a"] - truth["expected_utility_a"]}
                add_comparison(row, "truthful", truth, truth)
                add_comparison(row, "best_grid", outcomes[best_bid], truth)
                add_comparison(row, "fixed", outcomes[fixed_bid], truth)
                summaries.append(row)

    main = CASES[0]
    m = "sequential_without_replacement"
    truth_coeff = cache[(main["case"], m, 1.)]
    fixed_coeff = cache[(main["case"], m, main["fixed_bid"])]
    coefficients = [b["expected_utility_at_delta1_a"] - a["expected_utility_at_delta1_a"]
                    for a, b in zip(truth_coeff, fixed_coeff)]
    break_even = {"case": main["case"], "mechanism": m, "truthful_bid_a": 1.,
        "fixed_bid_a": main["fixed_bid"], "gain_formula": "intercept + delta * slope",
        "intercept": coefficients[0], "slope": coefficients[1],
        "break_even_delta": -coefficients[0] / coefficients[1],
        "truthful_derivative_formula": "delta * derivative_coefficient",
        "derivative_coefficient": truth_coeff[1]["expected_utility_derivative_at_delta1_a"],
        "interpretation": "This fixed 0.2 deviation loses below the break-even discount, but positive attention does not restore truthfulness: sufficiently small shading remains profitable."}
    write_csv(output / "curves.csv", curves)
    write_csv(output / "per_round.csv", per_round)
    write_csv(output / "summary.csv", summaries)
    (output / "break_even.json").write_text(json.dumps(break_even, indent=2, allow_nan=False) + "\n")
    (output / "README.txt").write_text(
        "Exact attention-discount sensitivity; no Monte Carlo or LLM calls.\n"
        "CTR in chronological slot t is base_ctr * delta**(t-1). Both actual money and gross click value are discounted.\n"
        "Allocation and nominal critical-CPC rules are unchanged, so allocation counts and unweighted CPC charges do not vary with delta.\n"
        "Two cases, two sequential mechanisms, 21 deltas, 101 inherited bids plus five declared local probes.\n"
        "summary.csv reports truthful, best augmented-grid, and fixed (0.2 main / 0.8 symmetric) outcomes.\n"
        "per_round.csv stores unconditional slot coefficients before attention discount.\n"
        "A best finite-grid report is not a continuous optimum or an equilibrium.\n"
        "Delta zero removes all value after the first opportunity. Positive delta does not restore whole-answer truthfulness under deduplication.\n"
        "Joint auctions are omitted: no position/placement and position-aware payment rule is specified for this extension. No claim about the original joint mechanism is inferred.\n"
        "Run analysis/verify_attention_discount.py for independent scalar/ordered-path and threshold-CDF checks.\n")
    output_names = ("curves.csv", "per_round.csv", "summary.csv", "break_even.json", "README.txt")
    metadata = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "attention_discount_2026-12-06", "python": platform.python_version(),
        "numpy": np.__version__, "cases": list(CASES), "mechanisms": list(MECHANISMS),
        "delta_grid": deltas, "inherited_bid_grid": inherited,
        "predeclared_local_probes": probes,
        "local_probe_rule": "1 - 10**(-k), k=2,3,4,5,6; added before this experiment's outcome evaluation",
        "bid_grid": grid, "candidate_count": len(grid),
        "grid_scope": "Best report on augmented 106-report grid; differs from original 101-report design.",
        "ctr_rule": "c_i,t = base_ctr_i * delta**(t-1); t is chronological sequential slot, starting at one",
        "money_rule": "E[sum_t base_ctr_i * delta**(t-1) * 1{i wins t} * critical_CPC_i,t]",
        "method": "Forward active-set probabilities and derivatives yield per-round coefficients; discount is evaluated as a finite polynomial.",
        "randomness": "Integrated exactly; no random seeds, Monte Carlo intervals, user data, or generated text.",
        "joint_scope": "Excluded because no joint display-position and position-aware payment specification is supplied; no inference about the source paper's joint allocation is made.",
        "attention_scope": "Positive deterministic slot discounts preserve the local shading argument after including time in the state. Delta=0 is a boundary control with no valuable continuation. Fixed-deviation profitability is different from incentive compatibility.",
        "max_delta1_old_exact_discrepancy": max_delta1_error,
        "curve_rows": len(curves), "per_round_rows": len(per_round), "summary_rows": len(summaries),
        "source_sha256": {name: sha(ROOT / name) for name in
            ("analysis/run_attention_discount.py", "analysis/verify_attention_discount.py", "analysis/auctions.py", "results/metadata.json")},
        "protected_original_sha256": old_hashes,
        "protected_scope": "Requirements files, immediate original results, old opportunity/decomposition result folders, and old immediate analysis sources only; excludes stage-private baselines, template archives, root documents, both concurrent new experiment folders/modules, and report files.",
        "output_sha256": {name: sha(output / name) for name in output_names}}
    if protected_hashes() != old_hashes:
        raise AssertionError("an original protected artifact changed during the attention run")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return {"output": str(output), "curve_rows": len(curves), "summary_rows": len(summaries),
            "candidate_count": len(grid), "break_even": break_even,
            "max_delta1_old_exact_discrepancy": max_delta1_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() != OUTPUT.resolve():
        parser.error("this separate run writes only its dedicated attention-discount folder")
    print(json.dumps(run(args.output.resolve()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
