"""Independent standard-library verification of the attention-discount run.

Does not import auctions.py or run_attention_discount.py.  Uses direct
two-round formulas for the main case, scalar survival products for identical
opponents, and an alternative backward utility recursion whose payments are
calculated by adaptive threshold-CDF quadrature rather than the log formula.
Writes only verification.json in this experiment's separate output folder.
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


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/attention_discount_2026-12-06"
METHODS = ("sequential_without_replacement", "sequential_with_replacement")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def check_close(actual, expected, label, errors, tolerance=4e-13):
    actual, expected = float(actual), float(expected)
    error = abs(actual - expected)
    errors[label] = max(errors.get(label, 0.), error)
    if not math.isclose(actual, expected, rel_tol=3e-11, abs_tol=tolerance):
        raise AssertionError((label, actual, expected, error))


def single(a, other):
    """Independent unit-relevance focal count, charge, and true-v=1 utility."""
    if not other:
        return 1., 0., .1, 0.
    p = a / (a + other)
    m = other * (math.log1p(a / other) - a / (a + other))
    return p, m, .1 * (p - m), .1 * (1. - a) * other / (a + other)**2


def independent_rounds(case, method, a):
    if case == "main_n3_t2":
        p, m, u, du = single(a, 1.01)
        if method == "sequential_with_replacement":
            return [(p, m, du)] * 2
        pb, pc = 1. / (a + 1.01), .01 / (a + 1.01)
        dpb, dpc = -1. / (a + 1.01)**2, -.01 / (a + 1.01)**2
        p_b, m_b, u_b, du_b = single(a, .01)
        p_c, m_c, u_c, du_c = single(a, 1.)
        return [(p, m, du),
                (pb * p_b + pc * p_c, pb * m_b + pc * m_c,
                 dpb * u_b + pb * du_b + dpc * u_c + pc * du_c)]
    if case != "symmetric_n5_t4":
        raise AssertionError("undeclared case")
    if method == "sequential_with_replacement":
        p, m, u, du = single(a, 4.)
        return [(p, m, du)] * 4
    survival, dsurvival, rows = 1., 0., []
    for t in range(4):
        k = 4 - t
        p, m, u, du = single(a, k)
        rows.append((survival * p, survival * m, dsurvival * u + survival * du))
        next_survival = survival * k / (a + k)
        dsurvival = dsurvival * k / (a + k) - survival * k / (a + k)**2
        survival = next_survival
    return rows


def independent_outcome(case, method, a, delta):
    rr = independent_rounds(case, method, a)
    counts = math.fsum(x[0] for x in rr)
    masses = math.fsum(x[1] for x in rr)
    dc = math.fsum(delta**t * x[0] for t, x in enumerate(rr))
    dm = math.fsum(delta**t * x[1] for t, x in enumerate(rr))
    return {"expected_allocation_count_a": counts, "expected_cpc_sum_a": masses,
            "expected_discounted_allocation_count_a": dc,
            "expected_discounted_cpc_sum_a": dm, "expected_clicks_a": .1 * dc,
            "expected_gross_click_value_a": .1 * dc, "expected_money_a": .1 * dm,
            "expected_utility_a": .1 * (dc - dm),
            "expected_utility_derivative_a": math.fsum(delta**t * x[2] for t, x in enumerate(rr))}


def adaptive_integral(f, lo, hi, tol=2e-14):
    mid = (lo + hi) / 2
    fl, fm, fh = f(lo), f(mid), f(hi)
    whole = (hi - lo) * (fl + 4 * fm + fh) / 6

    def recurse(a, b, fa, fc, fb, old, eps, depth):
        c = (a + b) / 2
        l, r = (a + c) / 2, (c + b) / 2
        f_l, f_r = f(l), f(r)
        left = (c - a) * (fa + 4 * f_l + fc) / 6
        right = (b - c) * (fc + 4 * f_r + fb) / 6
        diff = left + right - old
        if abs(diff) <= 15 * eps:
            return left + right + diff / 15
        if depth == 0:
            raise AssertionError("threshold-CDF quadrature did not converge")
        return recurse(a, c, fa, f_l, fc, left, eps / 2, depth - 1) + recurse(c, b, fc, f_r, fb, right, eps / 2, depth - 1)

    return recurse(lo, hi, fl, fm, fh, whole, tol, 28)


@lru_cache(None)
def quadrature_charge(a, other):
    if other == 0:
        return 0.
    f = lambda x: x / (x + other)
    return a * f(a) - adaptive_integral(f, 0., a)


def backward_quadrature(case, method, report, delta):
    """Separate backward recursion; no closed-form payment helper is used."""
    bids = [report, 1., .01] if case == "main_n3_t2" else [report] + [1.] * 4
    horizon = 2 if case == "main_n3_t2" else 4
    if method == "sequential_with_replacement":
        other = math.fsum(bids[1:])
        f, mass = report / (report + other), quadrature_charge(report, other)
        scale = math.fsum(delta**t for t in range(horizon))
        return .1 * scale * (f - mass), .1 * scale * mass, scale * f

    @lru_cache(None)
    def recurse(active, t):
        if t == horizon:
            return 0., 0.
        other = math.fsum(bids[j] for j in active if j != 0)
        total = report + other
        count = delta**t * report / total
        charge = delta**t * quadrature_charge(report, other)
        for j in active:
            if j != 0:
                later_count, later_charge = recurse(tuple(k for k in active if k != j), t + 1)
                count += bids[j] / total * later_count
                charge += bids[j] / total * later_charge
        return count, charge

    dc, dm = recurse(tuple(range(len(bids))), 0)
    return .1 * (dc - dm), .1 * dm, dc


def verify(output):
    meta = json.loads((output / "metadata.json").read_text())
    original = json.loads((ROOT / "results/metadata.json").read_text())
    probes = [1. - 10.**(-k) for k in range(2, 7)]
    grid = sorted(set(original["bid_grid"] + probes))
    deltas = [k / 20 for k in range(21)]
    if meta["bid_grid"] != grid or meta["predeclared_local_probes"] != probes or meta["delta_grid"] != deltas:
        raise AssertionError("the declared inherited-plus-local grid or delta design changed")
    curves = read_csv(output / "curves.csv")
    summaries = read_csv(output / "summary.csv")
    per_round = read_csv(output / "per_round.csv")
    if len(curves) != 8904 or len(summaries) != 84 or len(per_round) != 1272:
        raise AssertionError("unexpected output dimensions")
    errors, checks, lookup, groups = {}, [], {}, {}
    for row in curves:
        case, method = row["case"], row["mechanism"]
        a, delta = float(row["bid_a"]), float(row["delta"])
        key = (case, method, delta, a)
        if key in lookup:
            raise AssertionError("duplicate outcome")
        lookup[key] = row
        groups.setdefault(key[:3], {})[a] = row
        expect = independent_outcome(case, method, a, delta)
        for field, target in expect.items():
            check_close(row[field], target, field, errors)
        count, mass = expect["expected_allocation_count_a"], expect["expected_cpc_sum_a"]
        limit = int(row["rounds"]) if method == "sequential_with_replacement" else 1.
        if not (-2e-14 <= count <= limit + 2e-14) or not (-2e-14 <= mass <= a * count + 2e-14):
            raise AssertionError("count/payment bound violated")
    if len(groups) != 84 or any(sorted(group) != grid for group in groups.values()):
        raise AssertionError("not every case/mechanism/delta has the full augmented grid")
    checks.append("All 8,904 curve rows match independent two-round or scalar-survival formulas, including derivatives and discounted money/clicks.")

    for row in per_round:
        a, t = float(row["bid_a"]), int(row["round"]) - 1
        p, mass, derivative = independent_rounds(row["case"], row["mechanism"], a)[t]
        for field, value in (("expected_selection_count_a", p), ("expected_cpc_charge_a", mass),
            ("expected_utility_at_delta1_a", .1 * (p - mass)),
            ("expected_gross_click_value_at_delta1_a", .1 * p),
            ("expected_money_at_delta1_a", .1 * mass),
            ("expected_utility_derivative_at_delta1_a", derivative)):
            check_close(row[field], value, field, errors)
    checks.append("All 1,272 saved unconditional per-round coefficients match independent calculations.")

    derivative_coefficients = {}
    for row in summaries:
        case, method, delta = row["case"], row["mechanism"], float(row["delta"])
        data = groups[(case, method, delta)]
        best_bid, fixed_bid = float(row["best_grid_bid_a"]), float(row["fixed_bid_a"])
        truth, best = data[1.], data[best_bid]
        if float(best["expected_utility_a"]) < max(float(x["expected_utility_a"]) for x in data.values()) - 2e-14:
            raise AssertionError("summary does not maximize the augmented finite grid")
        if int(row["candidate_count"]) != 106 or fixed_bid != (.2 if case == "main_n3_t2" else .8):
            raise AssertionError("summary design differs from declaration")
        for prefix, source in (("truthful", truth), ("best_grid", best), ("fixed", data[fixed_bid])):
            for short in ("allocation_count_a", "discounted_allocation_count_a", "clicks_a",
                          "gross_click_value_a", "money_a", "utility_a"):
                check_close(row[prefix + "_" + short], source["expected_" + short], prefix + "_" + short, errors)
            if prefix != "truthful":
                gain = float(source["expected_utility_a"]) - float(truth["expected_utility_a"])
                saving = float(truth["expected_money_a"]) - float(source["expected_money_a"])
                loss = float(truth["expected_gross_click_value_a"]) - float(source["expected_gross_click_value_a"])
                for field, target in (("absolute_utility_gain_a", gain),
                    ("relative_utility_gain_a", gain / float(truth["expected_utility_a"])),
                    ("payment_saving_a", saving), ("gross_click_value_loss_a", loss),
                    ("decomposition_residual", gain - saving + loss)):
                    check_close(row[prefix + "_" + field], target, prefix + "_" + field, errors)
        probe = float(row["best_local_probe_bid_a"])
        if probe not in probes:
            raise AssertionError("undeclared local probe")
        check_close(row["best_local_probe_gain_a"], float(data[probe]["expected_utility_a"]) - float(truth["expected_utility_a"]), "local_probe_gain", errors)
        check_close(row["truthful_utility_derivative_a"], truth["expected_utility_derivative_a"], "truthful_derivative", errors)
        if delta == 0 or method == "sequential_with_replacement":
            if best_bid != 1. or abs(float(row["best_grid_absolute_utility_gain_a"])) > 2e-14:
                raise AssertionError("single-valuable-slot or replacement control does not select truth")
        elif float(row["truthful_utility_derivative_a"]) >= 0 or float(row["best_grid_absolute_utility_gain_a"]) <= 0:
            raise AssertionError("positive attention was wrongly interpreted as restoring truthfulness")
    for case in ("main_n3_t2", "symmetric_n5_t4"):
        coeff = [x[2] for x in independent_rounds(case, METHODS[0], 1.)]
        if abs(coeff[0]) > 2e-14 or not all(x < 0 for x in coeff[1:]):
            raise AssertionError("negative derivative polynomial has incorrect coefficients")
        derivative_coefficients[case] = coeff
    checks.extend(["All 84 summaries match curves, maximize the augmented grid, and decompose utility into click value minus money.",
        "Delta=0 and with-replacement controls select truth; every positive declared delta has a negative truthful derivative and profitable finite-grid shading under deduplication.",
        "For both declared cases the truthful derivative polynomial has zero constant and strictly negative later coefficients, supporting the all-positive-delta local conclusion."])

    quadrature_checks = 0
    for case, reports in (("main_n3_t2", [1., .2, .2346, probes[-1]]),
                          ("symmetric_n5_t4", [1., .8, .7077894737, probes[-1]])):
        for method in METHODS:
            for a in reports:
                for delta in (0., .05, .25, .5, .75, 1.):
                    u, money, dc = backward_quadrature(case, method, a, delta)
                    target = lookup[(case, method, delta, a)]
                    for field, expected in (("expected_utility_a", u), ("expected_money_a", money),
                                            ("expected_discounted_allocation_count_a", dc)):
                        check_close(target[field], expected, "backward_quadrature_" + field, errors, 8e-13)
                    quadrature_checks += 1
    checks.append("96 selected outcomes also match an alternative backward recursion with adaptive threshold-CDF payment integration.")

    be = json.loads((output / "break_even.json").read_text())
    coeff = [(.1 * (r[0] - r[1]) - .1 * (t[0] - t[1])) for r, t in zip(
        independent_rounds("main_n3_t2", METHODS[0], .2),
        independent_rounds("main_n3_t2", METHODS[0], 1.))]
    for key, val in (("intercept", coeff[0]), ("slope", coeff[1]),
                     ("break_even_delta", -coeff[0] / coeff[1]),
                     ("derivative_coefficient", derivative_coefficients["main_n3_t2"][1])):
        check_close(be[key], val, "break_even_" + key, errors)
    if not (coeff[0] < 0 < coeff[1] and 0 < be["break_even_delta"] < 1):
        raise AssertionError("fixed-deviation crossing has the wrong sign or location")
    for delta in deltas:
        under = lookup[("main_n3_t2", METHODS[0], delta, .2)]
        truth = lookup[("main_n3_t2", METHODS[0], delta, 1.)]
        check_close(float(under["expected_utility_a"]) - float(truth["expected_utility_a"]),
                    coeff[0] + delta * coeff[1], "main_linear_gain", errors)
    checks.append("The main fixed-0.2 deviation has exact affine gain intercept+delta*slope; its crossing is not an IC-restoration threshold.")

    old_main = read_csv(ROOT / "results/counterexample_exact.csv")
    for old in old_main:
        if old["mechanism"] in METHODS:
            new = lookup[("main_n3_t2", old["mechanism"], 1., float(old["bid_a"]))]
            for field in ("expected_allocation_count_a", "expected_money_a", "expected_utility_a"):
                check_close(new[field], old[field], "published_delta1_" + field, errors)
    for old in read_csv(ROOT / "results/opportunity_sweep_2026-12-06/curves.csv"):
        if int(old["rounds"]) == 4:
            new = lookup[("symmetric_n5_t4", old["mechanism"], 1., float(old["bid_a"]))]
            for field in ("expected_allocation_count_a", "expected_money_a", "expected_utility_a"):
                check_close(new[field], old[field], "published_delta1_" + field, errors)
    checks.append("Delta=1 matches published main-case truthful/fixed reports and every inherited-grid n=5,T=4 opportunity-sweep outcome.")
    for section, base in (("source_sha256", ROOT), ("protected_original_sha256", ROOT), ("output_sha256", output)):
        for name, expected in meta[section].items():
            actual = hashlib.sha256((base / name).read_bytes()).hexdigest()
            if actual != expected:
                raise AssertionError(("provenance hash changed", section, name))
    checks.append("New source/output hashes and all explicitly protected original sources/results match; concurrent new experiment folders are excluded.")
    return {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "status": "pass",
        "verification_implementation": "Python standard library only; independent two-round/scalar-survival formulas plus backward recursion with adaptive threshold-CDF quadrature; no project auction imports.",
        "curve_rows_checked": len(curves), "summary_rows_checked": len(summaries),
        "per_round_rows_checked": len(per_round), "backward_quadrature_outcomes_checked": quadrature_checks,
        "checks": checks, "max_absolute_discrepancy": errors,
        "truthful_derivative_polynomial_coefficients": derivative_coefficients,
        "main_fixed_deviation_break_even": be,
        "scope": "Exact synthetic sequential-attention sensitivity, augmented finite grid; no MC, LLM, joint placement/pricing, continuous optimum, or equilibrium claims."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() != OUTPUT.resolve():
        parser.error("verification writes only the dedicated attention-discount folder")
    result = verify(args.output.resolve())
    (args.output / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
