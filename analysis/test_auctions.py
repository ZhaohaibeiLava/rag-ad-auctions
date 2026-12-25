"""Independent scientific checks for the fixed-relevance auction experiment.

Run from the project directory with ``python -m pytest analysis/test_auctions.py``.
The integration and two-round enumeration below are independent references for
the recursion. Fixed-seed Monte Carlo checks use broad numerical tolerances;
they are diagnostics, not reported significance tests or proofs of DSIC.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from auctions import (
    exact_joint_counterexample,
    exact_sequential,
    simulate_joint,
    simulate_sequential,
)


def _one_round_by_integration(q, bids, i):
    """Threshold CDF and its integral, rather than the engine's log formula."""
    weights = q * bids
    others = float(sum(weights[j] for j in range(len(q)) if j != i))
    if others == 0:
        return 1.0, 0.0

    def threshold_cdf(z):
        return q[i] * z / (others + q[i] * z)

    probability = threshold_cdf(bids[i])
    cpc_mass = bids[i] * probability - quad(
        threshold_cdf, 0, bids[i], epsabs=1e-12, epsrel=1e-12
    )[0]
    return probability, cpc_mass


def _two_round_reference(q, bids):
    """Explicitly enumerate the first winner; no recursive state cache."""
    n = len(q)
    weights = q * bids
    first_probabilities = weights / sum(weights)
    counts = np.zeros(n)
    cpc_mass = np.zeros(n)
    for i in range(n):
        counts[i], cpc_mass[i] = _one_round_by_integration(q, bids, i)
        for first_winner in range(n):
            if first_winner == i:
                continue
            remaining = [j for j in range(n) if j != first_winner]
            local_i = remaining.index(i)
            next_probability, next_cpc = _one_round_by_integration(
                q[remaining], bids[remaining], local_i
            )
            counts[i] += first_probabilities[first_winner] * next_probability
            cpc_mass[i] += first_probabilities[first_winner] * next_cpc
    return counts, cpc_mass


def test_exact_three_bidder_counterexample_has_positive_shading_gain():
    """The project claim is an ex-ante gain, not one lucky noise realization."""
    q = np.ones(3)
    values = np.array([1.0, 1.0, 0.01])
    ctr = np.full(3, 0.1)
    truthful = exact_sequential(q, values, values, ctr, 2)
    shaded_bids = np.array([0.2, 1.0, 0.01])
    shaded = exact_sequential(q, shaded_bids, values, ctr, 2)
    assert_allclose(truthful.utility[0], 0.07810120350321888, atol=2e-13, rtol=0)
    assert_allclose(shaded.utility[0], 0.09208039778106175, atol=2e-13, rtol=0)
    assert shaded.utility[0] - truthful.utility[0] > 0.013
    assert shaded.counts[0] < truthful.counts[0]
    assert shaded.money[0] < truthful.money[0]
    assert_allclose(truthful.counts.sum(), 2.0, atol=2e-14)
    assert np.all(truthful.counts <= 1 + 1e-14)


def test_shading_failure_is_not_confined_to_one_extreme_competitor():
    """A second analytic instance with equal-valued competitors also fails IC."""
    values = np.ones(3)
    ctr = np.full(3, 0.1)
    truthful = exact_sequential(np.ones(3), values, values, ctr, 2)
    shaded = exact_sequential(np.ones(3), [0.8, 1, 1], values, ctr, 2)

    def independent_utility(b):
        first = b / (b + 2) - 2 * (math.log1p(b / 2) - b / (b + 2))
        second = b / (b + 1) - (math.log1p(b) - b / (b + 1))
        return 0.1 * (first + 2 / (b + 2) * second)

    assert_allclose(truthful.utility[0], independent_utility(1.0), atol=2e-14)
    assert_allclose(shaded.utility[0], independent_utility(0.8), atol=2e-14)
    assert shaded.utility[0] > truthful.utility[0] + 0.0005


def test_generic_exact_recursion_matches_explicit_two_round_integration():
    q = np.array([0.7, 1.3, 0.2, 0.9])
    bids = np.array([0.5, 2.0, 0.8, 1.1])
    values = np.array([1.4, 0.9, 1.2, 1.6])
    ctr = np.array([0.11, 0.2, 0.07, 0.18])
    expected_counts, expected_cpc = _two_round_reference(q, bids)
    outcome = exact_sequential(q, bids, values, ctr, 2)
    assert_allclose(outcome.counts, expected_counts, atol=2e-13)
    assert_allclose(outcome.cpc_sums, expected_cpc, atol=2e-13)
    assert_allclose(outcome.money, ctr * expected_cpc, atol=2e-13)
    assert_allclose(outcome.utility, ctr * (values * expected_counts - expected_cpc), atol=2e-13)


def test_with_replacement_truthful_bid_beats_positive_report_grid():
    q = np.array([0.7, 1.3, 0.9])
    values = np.array([1.0, 0.6, 1.5])
    ctr = np.array([0.2, 0.1, 0.3])
    truthful = exact_sequential(q, values, values, ctr, 3, replacement=True)
    for i in range(3):
        probability, cpc_mass = _one_round_by_integration(q, values, i)
        assert_allclose(truthful.counts[i], 3 * probability, atol=2e-13)
        assert_allclose(truthful.cpc_sums[i], 3 * cpc_mass, atol=2e-13)
        for report in [0.01, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 5.0]:
            bids = values.copy()
            bids[i] = report
            alternative = exact_sequential(q, bids, values, ctr, 3, replacement=True)
            assert truthful.utility[i] >= alternative.utility[i] - 2e-13


@pytest.mark.parametrize("bid", [0.0001, 0.01, 0.2, 1.0, 2.0, 10.0])
def test_joint_closed_form_matches_plackett_luce_envelope_integral(bid):
    """Use first/second selection events, not the implemented partial fractions."""
    def inclusion(z):
        total = z + 1 + 0.01
        return z / total + (1 / total) * z / (z + 0.01) + (0.01 / total) * z / (z + 1)

    x = inclusion(bid)
    cpc_mass = bid * x - quad(inclusion, 0, bid, epsabs=1e-12, epsrel=1e-12)[0]
    result = exact_joint_counterexample(bid)
    assert_allclose(result["inclusion_a"], x, atol=2e-12)
    assert_allclose(result["cpc_sum_a"], cpc_mass, atol=2e-12)
    assert_allclose(result["utility_a"], 0.1 * (x - cpc_mass), atol=2e-12)


def test_joint_truthful_utility_is_optimal_for_each_fixed_noise_draw():
    """A sampled universal-IC check, stronger than an average-utility check."""
    q = np.array([0.6, 1.2, 0.8, 1.5])
    values = np.array([1.0, 0.7, 1.4, 0.2])
    ctr = np.array([0.1, 0.2, 0.13, 0.08])
    noises = np.random.default_rng(9274).gumbel(size=(4000, 4))
    truthful = simulate_joint(q, values, values, ctr, noises, 2)
    for i in range(4):
        for report in [0.03, 0.2, 0.7, 1.0, 1.4, 2.5, 5.0]:
            bids = values.copy()
            bids[i] = report
            alternative = simulate_joint(q, bids, values, ctr, noises, 2)
            assert np.all(truthful.utility[:, i] >= alternative.utility[:, i] - 2e-13)


def test_sequential_uses_fresh_round_noise_and_excludes_previous_winner():
    q = bids = values = np.ones(3)
    ctr = np.full(3, 0.1)
    noise = np.array([[[2.0, 1.0, 0.0], [-100.0, -10.0, 10.0]]])
    outcome = simulate_sequential(q, bids, values, ctr, noise)
    assert_allclose(outcome.counts, [[1, 0, 1]])
    assert_allclose(outcome.cpc_sums, [[math.exp(-1), 0, math.exp(-20)]], atol=1e-14)


def test_joint_uses_first_loser_score_not_winner_bid():
    q = bids = values = np.ones(3)
    ctr = np.full(3, 0.1)
    outcome = simulate_joint(q, bids, values, ctr, [[2, 1, 0]], 2)
    assert_allclose(outcome.counts, [[1, 1, 0]])
    assert_allclose(outcome.cpc_sums, [[math.exp(-2), math.exp(-1), 0]], atol=1e-14)


def test_all_ads_selected_joint_auction_has_zero_payments():
    q = np.array([0.7, 1.2, 0.4])
    values = np.array([0.8, 1.1, 0.3])
    ctr = np.array([0.1, 0.2, 0.15])
    noises = np.random.default_rng(35).gumbel(size=(20, 3))
    outcome = simulate_joint(q, values, values, ctr, noises, 3)
    assert_allclose(outcome.counts, np.ones((20, 3)))
    assert_allclose(outcome.money, 0)
    assert_allclose(outcome.utility, np.broadcast_to(ctr * values, (20, 3)))


def test_critical_prices_are_bounded_by_report_and_relevance_scale_cancels():
    q = np.array([0.7, 1.2, 0.4])
    bids = np.array([0.8, 1.1, 0.3])
    values = np.array([1.2, 0.8, 0.6])
    ctr = np.array([0.1, 0.2, 0.15])
    rng = np.random.default_rng(838)
    sequential_noise = rng.gumbel(size=(2000, 3, 3))
    joint_noise = rng.gumbel(size=(2000, 3))
    outcomes = [
        simulate_sequential(q, bids, values, ctr, sequential_noise),
        simulate_sequential(q, bids, values, ctr, sequential_noise, replacement=True),
        simulate_joint(q, bids, values, ctr, joint_noise, 2),
    ]
    for outcome in outcomes:
        assert np.all(np.isfinite(outcome.cpc_sums))
        assert np.all(outcome.cpc_sums >= 0)
        assert np.all(outcome.cpc_sums <= outcome.counts * bids + 2e-13)
    scaled = simulate_joint(q * 173.0, bids, values, ctr, joint_noise, 2)
    assert_allclose(scaled.counts, outcomes[2].counts)
    assert_allclose(scaled.cpc_sums, outcomes[2].cpc_sums, atol=2e-13)


def test_both_samplers_match_the_same_exact_selected_set_law():
    """Check the PL set law; counts alone do not expose selection order."""
    q = np.array([1.0, 2.0, 0.7])
    bids = np.array([0.8, 1.2, 0.4])
    values = np.array([1.0, 1.2, 0.4])
    ctr = np.array([0.1, 0.15, 0.2])
    draws = 40000
    rng = np.random.default_rng(6492)
    sequential = simulate_sequential(q, bids, values, ctr, rng.gumbel(size=(draws, 2, 3)))
    joint = simulate_joint(q, bids, values, ctr, rng.gumbel(size=(draws, 3)), 2)
    weights = q * bids
    total = sum(weights)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        expected = (weights[i] / total) * weights[j] / (total - weights[i])
        expected += (weights[j] / total) * weights[i] / (total - weights[j])
        for outcome in (sequential, joint):
            empirical = np.mean((outcome.counts[:, i] == 1) & (outcome.counts[:, j] == 1))
            assert abs(empirical - expected) < 0.015
    exact = exact_sequential(q, bids, values, ctr, 2)
    assert_allclose(sequential.counts.mean(axis=0), exact.counts, atol=0.012, rtol=0)
    assert_allclose(sequential.money.mean(axis=0), exact.money, atol=0.002, rtol=0)
    assert_allclose(sequential.utility.mean(axis=0), exact.utility, atol=0.002, rtol=0)


def test_zero_rounds_and_last_uncontested_sequential_slot():
    zero = exact_sequential([1, 2], [1, 3], [1, 3], [0.1, 0.2], 0)
    for field in (zero.counts, zero.cpc_sums, zero.money, zero.utility):
        assert_allclose(field, [0, 0])
    one = exact_sequential([2], [4], [5], [0.3], 1)
    assert_allclose(one.counts, [1])
    assert_allclose(one.money, [0])
    assert_allclose(one.utility, [1.5])
