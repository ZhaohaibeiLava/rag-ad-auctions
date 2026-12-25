"""Exact opportunity-count sensitivity in a fixed symmetric synthetic auction.

This adds a separate experiment; it never regenerates the original results.
Run with ``python analysis/sweep_opportunities.py``.  The default output is
results/opportunity_sweep_2026-12-06/.  No Monte Carlo or confidence intervals
are used.  A selected report is optimal only among the inherited finite grid.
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
FROZEN = ROOT / "results"
DEFAULT_OUTPUT = FROZEN / "opportunity_sweep_2026-12-06"
METHODS = ("sequential_without_replacement", "sequential_with_replacement")
N = 5
OPPORTUNITIES = (1, 2, 3, 4)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_file_hashes():
    """Root-level frozen files only; the new experiment lives in a subfolder."""
    return {p.name: sha256(p) for p in sorted(FROZEN.iterdir()) if p.is_file()}


def load_frozen_grid():
    source = FROZEN / "metadata.json"
    grid = np.asarray(json.loads(source.read_text())["bid_grid"], dtype=float)
    if grid.size != 101 or np.unique(grid).size != grid.size:
        raise ValueError("expected the unchanged 101-point source grid")
    if not np.all(np.isfinite(grid)) or np.any(grid <= 0) or 1.0 not in grid:
        raise ValueError("the positive source grid must include truthful report 1")
    return grid


def evaluate(grid):
    """Return full focal curves and truthful-versus-best-grid summaries."""
    q = np.ones(N)
    values = np.ones(N)
    ctr = np.full(N, 0.1)
    curves, summary = [], []
    for method in METHODS:
        replacement = method == "sequential_with_replacement"
        for rounds in OPPORTUNITIES:
            local = []
            for report in grid:
                bids = values.copy()
                bids[0] = report
                out = exact_sequential(q, bids, values, ctr, rounds,
                                       replacement=replacement)
                # Mechanism invariants concern all five advertisers, beyond
                # the focal outcomes retained in the report's CSV files.
                if not np.isclose(np.sum(out.counts), rounds, atol=2e-13, rtol=0):
                    raise AssertionError("expected allocations must sum to T")
                if np.any(out.cpc_sums < -2e-13) or np.any(out.cpc_sums > bids * out.counts + 2e-13):
                    raise AssertionError("winning critical CPC cannot exceed its bid")
                if not replacement and np.any(out.counts > 1.0 + 2e-13):
                    raise AssertionError("deduplicated advertisers can win at most once")
                if report == 1.0:
                    for values_at_truth in (out.counts, out.money, out.utility):
                        if not np.allclose(values_at_truth, values_at_truth[0], atol=2e-13, rtol=0):
                            raise AssertionError("the truthful symmetric environment must remain symmetric")
                count = float(out.counts[0])
                local.append({
                    "mechanism": method, "n": N, "rounds": rounds,
                    "bid_a": float(report), "true_value_a": 1.0,
                    "expected_allocation_count_a": count,
                    "expected_cpc_sum_a": float(out.cpc_sums[0]),
                    "expected_money_a": float(out.money[0]),
                    "expected_gross_click_value_a": 0.1 * count,
                    "expected_utility_a": float(out.utility[0]),
                })
            truth = next(row for row in local if row["bid_a"] == 1.0)
            maximum = max(row["expected_utility_a"] for row in local)
            tied = [row for row in local
                    if abs(row["expected_utility_a"] - maximum) <= 1e-14]
            # Truth is the reference choice if exact utilities tie numerically.
            best = min(tied, key=lambda row: abs(row["bid_a"] - 1.0))
            for row in local:
                gain = row["expected_utility_a"] - truth["expected_utility_a"]
                row["utility_gain_vs_truthful_a"] = gain
                row["relative_gain_vs_truthful_a"] = gain / truth["expected_utility_a"]
            curves.extend(local)
            gain = best["expected_utility_a"] - truth["expected_utility_a"]
            saving = truth["expected_money_a"] - best["expected_money_a"]
            loss = (truth["expected_gross_click_value_a"]
                    - best["expected_gross_click_value_a"])
            summary.append({
                "mechanism": method, "n": N, "rounds": rounds,
                "candidate_count": int(grid.size),
                "truthful_bid_a": 1.0, "best_grid_bid_a": best["bid_a"],
                "truthful_allocation_count_a": truth["expected_allocation_count_a"],
                "best_grid_allocation_count_a": best["expected_allocation_count_a"],
                "truthful_money_a": truth["expected_money_a"],
                "best_grid_money_a": best["expected_money_a"],
                "truthful_gross_click_value_a": truth["expected_gross_click_value_a"],
                "best_grid_gross_click_value_a": best["expected_gross_click_value_a"],
                "truthful_utility_a": truth["expected_utility_a"],
                "best_grid_utility_a": best["expected_utility_a"],
                "absolute_utility_gain_a": gain,
                "relative_utility_gain_a": gain / truth["expected_utility_a"],
                "payment_saving_a": saving, "gross_click_value_loss_a": loss,
                "decomposition_residual": gain - (saving - loss),
                "best_grid_at_boundary": best["bid_a"] in (float(grid[0]), float(grid[-1])),
            })
    return curves, summary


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
    if output == FROZEN.resolve() or not output.is_relative_to(FROZEN.resolve()):
        parser.error("output must be a dedicated subfolder of results/")
    before = frozen_file_hashes()
    started = time.perf_counter()
    grid = load_frozen_grid()
    curves, summary = evaluate(grid)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "curves.csv", curves)
    write_csv(output / "summary.csv", summary)
    after = frozen_file_hashes()
    if before != after:
        raise RuntimeError("an original root-level result file changed during the sweep")
    files = [ROOT / "analysis/auctions.py", Path(__file__).resolve(),
             ROOT / "analysis/verify_opportunity_sweep.py"]
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "numpy": np.__version__,
        "method": "exact expectations in floating-point arithmetic; no sampling",
        "environment": {"n": N, "opportunities": list(OPPORTUNITIES),
                        "q": [1.0] * N, "true_values": [1.0] * N,
                        "conditional_ctr": [0.1] * N, "focal_advertiser": 0,
                        "opponents_bid_truthfully": True,
                        "own_report": "one fixed scalar chosen before all rounds"},
        "mechanisms": list(METHODS), "bid_grid": grid.tolist(),
        "grid_source": "results/metadata.json:bid_grid, unchanged 101-point prior grid",
        "grid_provenance": "Inherited analytically informed grid; not newly optimized or preregistered for this extension.",
        "selection": "Maximum exact focal utility on the finite inherited grid; numerical ties within 1e-14 prefer truth.",
        "runtime_invariants": ["All-advertiser expected allocations sum to T at every grid point.",
                               "Unconditional critical CPC charges lie between zero and bid times expected wins.",
                               "Deduplicated expected counts are at most one.",
                               "Truthful counts, payments, and utilities are symmetric across all five advertisers."],
        "units": {"expected_allocation_count": "expected wins; inclusion probability only without replacement",
                  "money_and_utility": "expected synthetic currency units per complete answer",
                  "relative_gain": "(best-grid utility - truthful utility) / truthful utility",
                  "decomposition": "utility gain = payment saving - lost gross click value"},
        "scope": ["Fixed synthetic environment and unilateral deviation against truthful opponents.",
                  "No Monte Carlo, confidence interval, real advertiser data, or LLM call.",
                  "A best-grid report is not a continuous global optimum or a Nash equilibrium.",
                  "Any trend across these four T values is descriptive, not a monotonicity theorem.",
                  "No reserve, organic outside option, or position/set/history-dependent CTR."],
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in files},
        "frozen_results_before_sha256": before,
        "frozen_results_unchanged": before == after,
        "output_sha256": {name: sha256(output / name) for name in ("curves.csv", "summary.csv")},
        "verification_command": "python analysis/verify_opportunity_sweep.py",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "curve_rows": len(curves),
                      "summary_rows": len(summary), "summary": summary,
                      "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
