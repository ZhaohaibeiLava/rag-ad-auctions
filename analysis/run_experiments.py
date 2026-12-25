"""Reproducible preliminary experiments for global deduplication incentives.

Run from any directory with:
  python analysis/run_experiments.py --train-draws 30000 --test-draws 100000

No external API, LLM, organic outside option, reserve, or real click dataset is
used. All values below define a small synthetic mechanism-design experiment.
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

from auctions import exact_joint_counterexample, exact_sequential, simulate_joint, simulate_sequential


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("sequential_with_replacement", "sequential_without_replacement", "joint_top_k")
SEEDS = {
    "train": dict(zip(METHODS, (2026112901, 2026112902, 2026112903))),
    "test": dict(zip(METHODS, (2026113001, 2026113002, 2026113003))),
}
Q = np.ones(3)
VALUES = np.array([1.0, 1.0, 0.01])
CTR = np.full(3, 0.1)
T = 2


def bid_grid():
    """Fixed before inspecting held-out draws; contains truth and the analytic example."""
    return np.unique(np.round(np.r_[np.linspace(.02, 2., 96), [.2, .2346, .8, .8354, 1.]], 10))


def summarize(x):
    x = np.asarray(x, dtype=float)
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0
    return {"mean": mean, "se": se, "ci95_lower": mean - 1.96 * se, "ci95_upper": mean + 1.96 * se}


def save_csv(path, rows):
    if not rows:
        raise ValueError("refusing to write an empty result table")
    keys = list(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    temporary.replace(path)


def run_simulation(method, bid_a, bank):
    bids = VALUES.copy()
    bids[0] = bid_a
    if method == "joint_top_k":
        return simulate_joint(Q, bids, VALUES, CTR, bank, T)
    return simulate_sequential(Q, bids, VALUES, CTR, bank,
                               replacement=method == "sequential_with_replacement")


def exact_focal(method, bid_a):
    if method == "joint_top_k":
        o = exact_joint_counterexample(bid_a)
        return {"counts": o["inclusion_a"], "cpc_sum": o["cpc_sum_a"],
                "money": o["money_a"], "utility": o["utility_a"]}
    bids = VALUES.copy()
    bids[0] = bid_a
    o = exact_sequential(Q, bids, VALUES, CTR, T,
                         replacement=method == "sequential_with_replacement")
    return {"counts": float(o.counts[0]), "cpc_sum": float(o.cpc_sums[0]),
            "money": float(o.money[0]), "utility": float(o.utility[0])}


def make_bank(method, split, draws):
    shape = (draws, 3) if method == "joint_top_k" else (draws, T, 3)
    return np.random.default_rng(SEEDS[split][method]).gumbel(0.0, 1.0, size=shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-draws", type=int, default=30000)
    parser.add_argument("--test-draws", type=int, default=100000)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if min(args.train_draws, args.test_draws) < 100:
        parser.error("use at least 100 independent draws per bank")
    started = time.perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    grid = bid_grid()

    exact_rows = []
    for method in METHODS:
        for bid in (1.0, .2):
            e = exact_focal(method, bid)
            exact_rows.append({"mechanism": method, "bid_a": bid, "value_a": 1.0,
                               "expected_allocation_count_a": e["counts"],
                               "expected_cpc_sum_a": e["cpc_sum"],
                               "expected_money_a": e["money"], "expected_utility_a": e["utility"]})
    save_csv(out / "counterexample_exact.csv", exact_rows)

    curve_rows, comparison_rows = [], []
    selections, raw = {}, {}
    max_scaled_error = {}
    for method in METHODS:
        train_bank = make_bank(method, "train", args.train_draws)
        train_means = []
        for bid in grid:
            o = run_simulation(method, float(bid), train_bank)
            s = summarize(o.utility[:, 0])
            e = exact_focal(method, float(bid))
            train_means.append(s["mean"])
            curve_rows.append({"split": "train", "mechanism": method, "bid_a": float(bid),
                               "draws": args.train_draws, "mean_utility": s["mean"],
                               "se_utility": s["se"], "ci95_lower": s["ci95_lower"],
                               "ci95_upper": s["ci95_upper"],
                               "mean_allocation_count": float(o.counts[:, 0].mean()),
                               "mean_cpc_sum": float(o.cpc_sums[:, 0].mean()),
                               "mean_money": float(o.money[:, 0].mean()),
                               "exact_utility": e["utility"], "exact_allocation_count": e["counts"],
                               "exact_cpc_sum": e["cpc_sum"], "exact_money": e["money"]})
        train_means = np.asarray(train_means)
        # Prefer truth if sampled utilities tie exactly; do not optimize on test draws.
        best = np.flatnonzero(np.isclose(train_means, train_means.max(), atol=1e-15, rtol=0))
        best_index = int(best[np.argmin(np.abs(grid[best] - VALUES[0]))])
        chosen_bid = float(grid[best_index])
        selections[method] = {"bid": chosen_bid, "training_utility": float(train_means[best_index]),
                              "selection_rule": "argmax_training_mean_on_fixed_bid_grid"}
        del train_bank

        test_bank = make_bank(method, "test", args.test_draws)
        retained = {}
        z_errors = []
        for bid in grid:
            o = run_simulation(method, float(bid), test_bank)
            s = summarize(o.utility[:, 0])
            e = exact_focal(method, float(bid))
            if s["se"] > 0:
                z_errors.append(abs(s["mean"] - e["utility"]) / s["se"])
            curve_rows.append({"split": "test", "mechanism": method, "bid_a": float(bid),
                               "draws": args.test_draws, "mean_utility": s["mean"],
                               "se_utility": s["se"], "ci95_lower": s["ci95_lower"],
                               "ci95_upper": s["ci95_upper"],
                               "mean_allocation_count": float(o.counts[:, 0].mean()),
                               "mean_cpc_sum": float(o.cpc_sums[:, 0].mean()),
                               "mean_money": float(o.money[:, 0].mean()),
                               "exact_utility": e["utility"], "exact_allocation_count": e["counts"],
                               "exact_cpc_sum": e["cpc_sum"], "exact_money": e["money"]})
            if any(np.isclose(bid, z, atol=1e-12, rtol=0) for z in (1.0, .2, chosen_bid)):
                retained[float(bid)] = o.utility[:, 0].copy()
        baseline = retained[1.0]
        for label, bid in (("analytic_counterexample_bid", .2), ("train_selected_fixed_bid", chosen_bid)):
            difference = retained[bid] - baseline
            stats = summarize(difference)
            exact_gain = exact_focal(method, bid)["utility"] - exact_focal(method, 1.0)["utility"]
            comparison_rows.append({"mechanism": method, "candidate_rule": label, "bid_a": bid,
                                    "true_bid_a": 1.0, "train_draws": args.train_draws,
                                    "test_draws": args.test_draws,
                                    "heldout_truthful_mean_utility": float(baseline.mean()),
                                    "heldout_candidate_mean_utility": float(retained[bid].mean()),
                                    "paired_mean_gain": stats["mean"], "paired_se_gain": stats["se"],
                                    "paired_ci95_lower": stats["ci95_lower"],
                                    "paired_ci95_upper": stats["ci95_upper"],
                                    "exact_gain": exact_gain})
        raw[method + "_truthful"] = baseline
        raw[method + "_analytic_bid_0p2"] = retained[.2]
        raw[method + "_train_selected"] = retained[chosen_bid]
        max_scaled_error[method] = max(z_errors, default=0.0)
        del test_bank
        print(f"{method}: training-selected bid={chosen_bid:.6g}", flush=True)

    save_csv(out / "utility_curve.csv", curve_rows)
    save_csv(out / "fixed_bid_comparisons.csv", comparison_rows)
    np.savez_compressed(out / "heldout_focal_utilities.npz", **raw)

    map_rows = []
    competitor_grid = np.round(np.linspace(.1, 2.0, 21), 10).tolist()
    for b_value in competitor_grid:
        for c_value in competitor_grid:
            values = np.array([1.0, b_value, c_value])
            truth = exact_sequential(Q, values, values, CTR, T)
            utilities = []
            for report in grid:
                bids = values.copy()
                bids[0] = report
                utilities.append(float(exact_sequential(Q, bids, values, CTR, T).utility[0]))
            best = int(np.argmax(utilities))
            gain = utilities[best] - float(truth.utility[0])
            map_rows.append({"mechanism": "sequential_without_replacement", "n": 3, "rounds": 2,
                             "value_a": 1.0, "value_b": b_value, "value_c": c_value,
                             "truthful_utility_a": float(truth.utility[0]), "best_grid_bid_a": float(grid[best]),
                             "best_grid_utility_a": utilities[best], "best_grid_gain_a": gain,
                             "relative_gain": gain / float(truth.utility[0])})
    save_csv(out / "exact_gain_map.csv", map_rows)

    symmetric_rows, symmetric_summary = [], {}
    ones = np.ones(3)
    for method, replacement in (("sequential_with_replacement", True), ("sequential_without_replacement", False)):
        for report in grid:
            bids = ones.copy()
            bids[0] = report
            e = exact_sequential(ones, bids, ones, CTR, T, replacement=replacement)
            symmetric_rows.append({"mechanism": method, "bid_a": float(report), "value_a": 1.0,
                                   "expected_allocation_count_a": float(e.counts[0]),
                                   "expected_cpc_sum_a": float(e.cpc_sums[0]),
                                   "expected_money_a": float(e.money[0]), "expected_utility_a": float(e.utility[0])})
        these = [x for x in symmetric_rows if x["mechanism"] == method]
        best = max(these, key=lambda x: x["expected_utility_a"])
        truth = next(x for x in these if x["bid_a"] == 1.0)
        shade = next(x for x in these if x["bid_a"] == .8)
        symmetric_summary[method] = {"truthful": truth, "bid_0p8": shade, "best_on_fixed_grid": best}
    save_csv(out / "symmetric_robustness_exact.csv", symmetric_rows)

    code_hashes = {}
    for p in (ROOT / "analysis/auctions.py", Path(__file__).resolve(), ROOT / "requirements.txt"):
        code_hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "numpy": np.__version__,
        "environment": {"n": 3, "rounds": T, "q": Q.tolist(), "true_values": VALUES.tolist(),
                         "true_ctr": CTR.tolist(), "focal_advertiser": 0,
                         "fixed_competitor_bids": VALUES[1:].tolist()},
        "bid_grid": grid.tolist(), "train_draws": args.train_draws, "test_draws": args.test_draws,
        "seeds": SEEDS, "training_selections": selections,
        "confidence_intervals": "Paired normal 95% CIs over independent held-out Gumbel replications, conditional on this fixed synthetic environment. Click randomness is analytically integrated out.",
        "common_random_numbers": "Within each mechanism/split, all bid reports reuse the same Gumbel bank. Distinct mechanisms and train/test use distinct seeds. Sequential rounds use fresh independent draws.",
        "test_curve_use": "The full held-out bid curve is diagnostic; candidate selection uses training means only. The analytic bid 0.2 is fixed before Monte Carlo.",
        "exact_expectations": "Sequential curves use exact active-set recursion; the special joint n=3,k=2 comparator uses analytic inclusion probabilities and the envelope integral.",
        "max_heldout_mc_exact_difference_in_se_units": max_scaled_error,
        "symmetric_robustness": symmetric_summary,
        "gain_map": {"method": "exact expectation plus finite fixed bid grid", "competitor_value_grid": competitor_grid,
                     "interpretation": "A grid of synthetic mechanism settings, not a sample from real advertiser data."},
        "scope": ["No organic/no-ad option or reserve is implemented.",
                  "Relevance and conditional click probability are fixed and independent of bids, position, and previous selections.",
                  "Results concern unilateral deviations against fixed truthful competitor bids, not Nash equilibrium.",
                  "Finite simulation checks do not constitute a proof of incentive compatibility.",
                  "This is independent research/teaching code, not official paper implementation."],
        "source_sha256": code_hashes,
        "files": ["counterexample_exact.csv", "utility_curve.csv", "fixed_bid_comparisons.csv",
                  "heldout_focal_utilities.npz", "exact_gain_map.csv", "symmetric_robustness_exact.csv", "metadata.json"],
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"results": str(out), "exact_counterexample": exact_rows,
                      "heldout_comparisons": comparison_rows,
                      "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
