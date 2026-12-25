"""Exact matched-current-incentive comparison of rival competition structures.

Run ``python analysis/run_competition_structure.py``. All cases inherit the
original finite report grid. The two profiles share q and aggregate rival
weighted bids, so their focal one-round incentives must match. No sampling,
global optimization, or new auction solver is introduced.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from auctions import exact_sequential


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEFAULT_OUTPUT = RESULTS / "competition_structure_2026-12-06"
OLD_FOLDERS = ("opportunity_sweep_2026-12-06", "incentive_decomposition_2026-12-06")
METHODS = ("sequential_without_replacement", "sequential_with_replacement")
PROFILES = ("uniform", "concentrated_70pct")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preserved_result_hashes():
    """Exclude all concurrent new experiment folders from preservation checks."""
    paths = [p for p in RESULTS.iterdir() if p.is_file()]
    for name in OLD_FOLDERS:
        paths.extend(p for p in (RESULTS / name).rglob("*") if p.is_file())
    return {str(p.relative_to(RESULTS)): sha256(p) for p in sorted(paths)}


def scenario(n, profile):
    q = np.r_[1.0, [0.5 if j % 2 == 0 else 2.0 for j in range(n - 1)]]
    total = float(n - 1)
    rival_weights = (np.ones(n - 1) if profile == "uniform" else
                     np.r_[0.7 * total, np.full(n - 2, 0.3 * total / (n - 2))])
    values = np.r_[1.0, rival_weights / q[1:]]
    ctr = 0.1 * q
    return q, values, ctr, rival_weights


def evaluate(grid):
    curves, summary, environments = [], [], {}
    for n in (6, 8):
        for profile in PROFILES:
            q, values, ctr, weights = scenario(n, profile)
            concentration = float(np.sum(weights ** 2) / np.sum(weights) ** 2)
            environments[f"n{n}_{profile}"] = {
                "n": n, "profile": profile, "q": q.tolist(),
                "true_values": values.tolist(), "conditional_ctr": ctr.tolist(),
                "rival_weighted_bids": (q[1:] * values[1:]).tolist(),
                "rival_weight_sum": float(np.sum(q[1:] * values[1:])),
                "rival_weight_concentration": concentration,
                "opportunities": [1, 2, n // 2, n - 1],
            }
            for rounds in (1, 2, n // 2, n - 1):
                for method in METHODS:
                    replacement = method == "sequential_with_replacement"
                    local = []
                    for report in grid:
                        bids = values.copy()
                        bids[0] = report
                        out = exact_sequential(q, bids, values, ctr, rounds,
                                               replacement=replacement)
                        if not np.isclose(out.counts.sum(), rounds, atol=3e-13, rtol=0):
                            raise AssertionError("expected allocations must sum to T")
                        limit = rounds if replacement else 1.0
                        if np.any(out.counts < -3e-13) or np.any(out.counts > limit + 3e-13):
                            raise AssertionError("allocation count exceeds mechanism limits")
                        if np.any(out.cpc_sums < -3e-13) or np.any(out.cpc_sums > bids * out.counts + 3e-13):
                            raise AssertionError("critical charge exceeds the winning report bound")
                        local.append({
                            "n": n, "rounds": rounds, "profile": profile,
                            "mechanism": method, "bid_a": float(report), "true_value_a": 1.0,
                            "expected_allocation_count_a": float(out.counts[0]),
                            "expected_cpc_sum_a": float(out.cpc_sums[0]),
                            "expected_money_a": float(out.money[0]),
                            "expected_gross_click_value_a": float(ctr[0] * values[0] * out.counts[0]),
                            "expected_utility_a": float(out.utility[0]),
                        })
                    truth = next(row for row in local if row["bid_a"] == 1.0)
                    fixed = next(row for row in local if row["bid_a"] == 0.8)
                    maximum = max(row["expected_utility_a"] for row in local)
                    tied = [row for row in local
                            if abs(row["expected_utility_a"] - maximum) <= 1e-14]
                    best = min(tied, key=lambda row: abs(row["bid_a"] - 1.0))
                    truth_u = truth["expected_utility_a"]
                    for row in local:
                        row["utility_gain_vs_truthful_a"] = row["expected_utility_a"] - truth_u
                        row["relative_gain_vs_truthful_a"] = row["utility_gain_vs_truthful_a"] / truth_u
                    curves.extend(local)
                    gain = best["expected_utility_a"] - truth_u
                    saving = truth["expected_money_a"] - best["expected_money_a"]
                    loss = truth["expected_gross_click_value_a"] - best["expected_gross_click_value_a"]
                    summary.append({
                        "n": n, "rounds": rounds, "profile": profile, "mechanism": method,
                        "candidate_count": int(grid.size), "opponent_weight_sum": float(weights.sum()),
                        "opponent_weight_concentration": concentration,
                        "truthful_bid_a": 1.0, "best_grid_bid_a": best["bid_a"],
                        "truthful_utility_a": truth_u,
                        "best_grid_utility_a": best["expected_utility_a"],
                        "absolute_utility_gain_a": gain, "relative_utility_gain_a": gain / truth_u,
                        "truthful_allocation_count_a": truth["expected_allocation_count_a"],
                        "best_grid_allocation_count_a": best["expected_allocation_count_a"],
                        "truthful_money_a": truth["expected_money_a"],
                        "best_grid_money_a": best["expected_money_a"],
                        "truthful_gross_click_value_a": truth["expected_gross_click_value_a"],
                        "best_grid_gross_click_value_a": best["expected_gross_click_value_a"],
                        "payment_saving_a": saving, "gross_click_value_loss_a": loss,
                        "decomposition_residual": gain - saving + loss,
                        "fixed_bid_a": 0.8, "fixed_0p8_utility_a": fixed["expected_utility_a"],
                        "fixed_0p8_absolute_gain_a": fixed["expected_utility_a"] - truth_u,
                        "fixed_0p8_relative_gain_a": (fixed["expected_utility_a"] - truth_u) / truth_u,
                        "best_grid_at_boundary": best["bid_a"] in (float(grid[0]), float(grid[-1])),
                    })
    return curves, summary, environments


def write_csv(path, data):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == RESULTS.resolve() or not output.is_relative_to(RESULTS.resolve()):
        parser.error("output must be a dedicated results subfolder")
    before = preserved_result_hashes()
    original_metadata = json.loads((RESULTS / "metadata.json").read_text())
    grid = np.asarray(original_metadata["bid_grid"], dtype=float)
    if len(grid) != 101 or len(np.unique(grid)) != 101 or not {0.8, 1.0}.issubset(set(grid)):
        raise ValueError("expected the inherited 101-report grid including .8 and truth")
    started = time.perf_counter()
    curves, summary, environments = evaluate(grid)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "curves.csv", curves)
    write_csv(output / "summary.csv", summary)
    if before != preserved_result_hashes():
        raise RuntimeError("an original result or named old extension changed")
    sources = [ROOT / "analysis/auctions.py", Path(__file__).resolve(),
               ROOT / "analysis/verify_competition_structure.py",
               ROOT / "analysis/verify_incentive_decomposition.py"]
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "numpy": np.__version__,
        "method": "Exact existing active-set solver; no Monte Carlo or new solver.",
        "environments": environments, "focal_advertiser": "A", "focal_index": 0,
        "opponents_bid_truthfully": True, "one_fixed_report_per_answer": True,
        "bid_grid": grid.tolist(), "grid_source": "unchanged results/metadata.json:bid_grid",
        "grid_provenance": "Inherited analytically informed finite grid; not newly optimized for these cases.",
        "selection": "Maximum exact focal utility among 101 reports; ties within 1e-14 prefer truth.",
        "matched_control_prediction": "At every report, focal one-round outcomes match across profiles; all with-replacement outcomes also match across profiles.",
        "units": {"money_and_utility": "expected synthetic currency per complete answer",
                  "relative_gain": "gain divided by truthful utility in the same mechanism, n, T, and profile",
                  "allocation_count": "expected wins; inclusion probability only without replacement"},
        "scope": ["Finite synthetic cases; no general concentration or monotonicity theorem.",
                  "n=6 and n=8 are moderate exact cases, not a large-market scalability study.",
                  "Both profiles share q and aggregate rival weighted bids; values differ to produce weighted structures.",
                  "CTR is fixed by advertiser at .1*q and is at most .2; no position/history dependence.",
                  "Best-grid results are not continuous optima, equilibria, or confidence intervals."],
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        "preserved_result_sha256": before, "previous_results_unchanged": True,
        "preservation_scope": "Only original root result files and the two named old extensions; concurrent new experiment folders excluded.",
        "output_sha256": {name: sha256(output / name) for name in ("curves.csv", "summary.csv")},
        "verification_command": "python analysis/verify_competition_structure.py",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "curve_rows": len(curves),
                      "summary_rows": len(summary), "elapsed_seconds": metadata["elapsed_seconds"],
                      "dedup_summary": [row for row in summary if row["mechanism"] == METHODS[0]]}, indent=2))


if __name__ == "__main__":
    main()
