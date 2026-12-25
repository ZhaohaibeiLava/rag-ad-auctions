"""Illustrative simulators for fixed-relevance RAG segment auctions.

This is independent teaching/research code, not the original paper's code.
All bidders have one scalar bid and a fixed value per click. Public relevance
and conditional CTR do not depend on the bid, the slot, or the selected set.
The no-replacement experiment changes only advertiser eligibility after a win;
it does not add an organic outside option or any new reserve rule.

``cpc_sums`` is E[sum_t 1{i wins t} * realized critical CPC], not the
conditional CPC of a winning advertiser. Multiplication by CTR yields actual
expected money per query. The simulators use expected clicks rather than
additional Bernoulli click noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np


@dataclass(frozen=True)
class ExpectedOutcome:
    counts: np.ndarray
    cpc_sums: np.ndarray
    money: np.ndarray
    utility: np.ndarray


@dataclass(frozen=True)
class SimulationOutcome:
    """Arrays have shape (number_of_draws, number_of_advertisers)."""
    counts: np.ndarray
    cpc_sums: np.ndarray
    money: np.ndarray
    utility: np.ndarray


def _inputs(q, bids, values, ctr):
    q, bids, values, ctr = [np.asarray(x, dtype=float) for x in (q, bids, values, ctr)]
    if q.ndim != 1 or not (q.shape == bids.shape == values.shape == ctr.shape) or not q.size:
        raise ValueError("q, bids, values, ctr must be nonempty equal-length vectors")
    if not all(np.all(np.isfinite(x)) for x in (q, bids, values, ctr)):
        raise ValueError("inputs must be finite")
    if np.any(q <= 0) or np.any(bids <= 0):
        raise ValueError("this implementation requires strictly positive relevance and bids")
    if np.any(values < 0) or np.any(ctr <= 0) or np.any(ctr > 1):
        raise ValueError("values must be nonnegative and CTR must lie in (0,1]")
    if not np.all(np.isfinite(q * bids)):
        raise ValueError("weighted bids overflow floating point")
    return q, bids, values, ctr


def _payment_mass(bid: float, own_weighted_bid: float, other_weighted_bids: float) -> float:
    """Stable single-round E[1{win} * critical CPC].

    With r=(q_i*b_i)/W_-i, the formula is
      b_i * [log(1+r) - r/(1+r)] / r.
    A series avoids cancellation near r=0. Log-r arithmetic handles extreme
    dominance without forming exp(log_r) outside the floating-point range.
    """
    if other_weighted_bids <= 0:
        return 0.0
    log_r = math.log(own_weighted_bid) - math.log(other_weighted_bids)
    if log_r < -9.0:
        r = math.exp(log_r)
        h_over_r = r * (0.5 + r * (-2.0 / 3.0 + r * (0.75 + r * (-0.8 + r * 5.0 / 6.0))))
    elif log_r > 35.0:
        inv_r = math.exp(-log_r)
        # log(1+r) = log_r + log(1+1/r).
        h_over_r = inv_r * (log_r + math.log1p(inv_r) - 1.0 / (1.0 + inv_r))
    else:
        r = math.exp(log_r)
        h_over_r = (math.log1p(r) - r / (1.0 + r)) / r
    return max(0.0, bid * h_over_r)


def single_round_expectations(q, bids):
    """Exact selection probabilities and unconditional CPC payment masses."""
    q = np.asarray(q, dtype=float)
    bids = np.asarray(bids, dtype=float)
    if q.ndim != 1 or q.shape != bids.shape or not q.size:
        raise ValueError("q and bids must be equal-length nonempty vectors")
    if np.any(q <= 0) or np.any(bids <= 0) or not np.all(np.isfinite(q * bids)):
        raise ValueError("finite positive weighted bids required")
    w = q * bids
    p = w / np.sum(w)
    masses = np.zeros(q.size)
    for i in range(q.size):
        other = float(np.sum(np.delete(w, i)))
        masses[i] = _payment_mass(float(bids[i]), float(w[i]), other)
    return p, masses


def exact_sequential(q, bids, values, ctr, rounds: int, *, replacement: bool = False) -> ExpectedOutcome:
    """Exact recursion for fresh-noise sequential auctions at small n.

    Winner probabilities are the Plackett--Luce probabilities q_i*b_i/sum(q*b).
    Conditional future Gumbels are independent of this round's scores/prices.
    Cache states by the active advertiser set; no Monte Carlo is used here.
    """
    q, bids, values, ctr = _inputs(q, bids, values, ctr)
    n = q.size
    if not isinstance(rounds, (int, np.integer)) or rounds < 0 or (not replacement and rounds > n):
        raise ValueError("rounds must be a nonnegative integer, no larger than n without replacement")
    if replacement:
        counts, cpc = single_round_expectations(q, bids)
        counts, cpc = rounds * counts, rounds * cpc
    else:
        @lru_cache(maxsize=None)
        def recurse(active: tuple[int, ...], left: int):
            count = np.zeros(n)
            payment = np.zeros(n)
            if left == 0:
                return count, payment
            a = np.asarray(active, dtype=int)
            prob, mass = single_round_expectations(q[a], bids[a])
            count[a] = prob
            payment[a] = mass
            if left > 1:
                for local_i, winner in enumerate(active):
                    later_count, later_payment = recurse(tuple(j for j in active if j != winner), left - 1)
                    count += prob[local_i] * later_count
                    payment += prob[local_i] * later_payment
            return count, payment

        counts, cpc = recurse(tuple(range(n)), int(rounds))
    return ExpectedOutcome(counts, cpc, ctr * cpc, ctr * (values * counts - cpc))


def simulate_sequential(q, bids, values, ctr, gumbels, *, replacement: bool = False) -> SimulationOutcome:
    """Run fresh independent per-round Gumbels supplied as (draws,T,n).

    Supplying the bank externally makes common-random-number comparisons across
    fixed bids explicit. Independent train/test banks are the caller's job.
    """
    q, bids, values, ctr = _inputs(q, bids, values, ctr)
    gumbels = np.asarray(gumbels, dtype=float)
    n = q.size
    if gumbels.ndim != 3 or gumbels.shape[2] != n or not np.all(np.isfinite(gumbels)):
        raise ValueError("gumbels must be a finite (draws,T,n) array")
    draws, rounds, _ = gumbels.shape
    if not replacement and rounds > n:
        raise ValueError("cannot allocate more than n distinct advertisers")
    count = np.zeros((draws, n))
    cpc = np.zeros((draws, n))
    active = np.ones((draws, n), dtype=bool)
    rows = np.arange(draws)
    for t in range(rounds):
        log_alpha = np.log(q)[None, :] + gumbels[:, t, :]
        log_scores = log_alpha + np.log(bids)[None, :]
        log_scores = np.where(active, log_scores, -np.inf)
        winner = np.argmax(log_scores, axis=1)
        competing = log_scores.copy()
        competing[rows, winner] = -np.inf
        highest_other = np.max(competing, axis=1)
        price = np.exp(highest_other - log_alpha[rows, winner])
        count[rows, winner] += 1.0
        cpc[rows, winner] += price
        if not replacement:
            active[rows, winner] = False
    return SimulationOutcome(count, cpc, ctr[None, :] * cpc,
                             ctr[None, :] * (values[None, :] * count - cpc))


def simulate_joint(q, bids, values, ctr, gumbels, k: int) -> SimulationOutcome:
    """One Gumbel vector, top-k allocation, first-losing-score critical CPC.

    This is the original fixed-relevance top-k construction. It has the same
    ordered allocation law as fresh-noise sequential sampling without replacement,
    but it is a different coupling and uses different payments.
    """
    q, bids, values, ctr = _inputs(q, bids, values, ctr)
    gumbels = np.asarray(gumbels, dtype=float)
    n = q.size
    if gumbels.ndim != 2 or gumbels.shape[1] != n or not np.all(np.isfinite(gumbels)):
        raise ValueError("gumbels must be a finite (draws,n) array")
    if not isinstance(k, (int, np.integer)) or not (1 <= k <= n):
        raise ValueError("k must be an integer in [1,n]")
    draws = gumbels.shape[0]
    log_alpha = np.log(q)[None, :] + gumbels
    log_scores = log_alpha + np.log(bids)[None, :]
    order = np.argsort(-log_scores, axis=1, kind="stable")
    winners = order[:, :k]
    rows = np.arange(draws)[:, None]
    count = np.zeros((draws, n))
    cpc = np.zeros((draws, n))
    count[rows, winners] = 1.0
    if k < n:
        loser = log_scores[np.arange(draws), order[:, k]]
        price = np.exp(loser[:, None] - log_alpha[rows, winners])
        cpc[rows, winners] = price
    return SimulationOutcome(count, cpc, ctr[None, :] * cpc,
                             ctr[None, :] * (values[None, :] * count - cpc))


def exact_joint_counterexample(bid_a: float, value_a: float = 1.0, ctr_a: float = 0.1) -> dict[str, float]:
    """Closed-form focal outcomes for q=(1,1,1), b=(bid_a,1,.01), k=2.

    Inclusion probability follows the top-2 Plackett--Luce law. Its integral
    gives the envelope payment mass b*X(b)-integral_0^b X(z)dz. This is an
    independent analytic comparator, not a fitted Monte Carlo estimate.
    """
    b = float(bid_a)
    if b <= 0 or value_a < 0 or not 0 < ctr_a <= 1:
        raise ValueError("positive bid, nonnegative value, valid positive CTR required")
    inclusion = 1.0 - 0.01 / (b + 0.01) - 1.0 / (b + 1.0) + 1.01 / (b + 1.01)
    integral = b - 0.01 * math.log1p(b / 0.01) - math.log1p(b) + 1.01 * math.log1p(b / 1.01)
    cpc = b * inclusion - integral
    return {"inclusion_a": inclusion, "cpc_sum_a": cpc,
            "money_a": ctr_a * cpc, "utility_a": ctr_a * (value_a * inclusion - cpc)}
