# Ad auctions in LLM responses

**Haibei Zhao · UCLA STATS 211**

If a response contains two ad slots, can an advertiser benefit from losing the first auction? In a sequential auction that removes each winner, a lower bid can preserve the chance to win later against weaker competition. This project tests that incentive with exact calculations and paired Monte Carlo simulations.

[Simulation code](analysis/auctions.py) · [Exact results](results/counterexample_exact.csv) · [Held-out comparisons](results/fixed_bid_comparisons.csv) · [Position effects](results/attention_discount_2026-12-06/summary.csv)

![Expected utility across bids under the three auction rules. With no repeat winners, the advertiser benefits from bidding below its value.](figures/utility_by_bid.png)

## A two-slot example

Three advertisers have values per click of 1, 1 and 0.01, equal relevance and a 10% conditional click probability. The first advertiser submits one bid for the whole response. The other two bid their values. The table compares the first advertiser's expected utility at two bids.

| Auction rule | Bid 1 | Bid 0.2 | Change |
| --- | ---: | ---: | ---: |
| Sequential, repeats allowed | 0.060987 | 0.029951 | −0.031036 |
| Sequential, winners removed | 0.078101 | 0.092080 | +0.013979 |
| Joint top-two allocation | 0.095577 | 0.093272 | −0.002305 |

Removing winners makes the lower bid profitable in this example. The **17.9% gain** measures the advertiser's expected utility under that rule. The model uses synthetic auctions with no observed users, queries, generated text or market revenue.

## How the comparison works

- **Separate exploration and evaluation.** The baseline scans a grid of 101 bids using 30,000 draws per mechanism. An independent set of 100,000 draws per mechanism evaluates the selected bid and the fixed bid of 0.2.
- **Pair bids within draws.** Reuse the same auction noise for both bids to estimate their utility difference. For the fixed deviation under winner removal, the held-out gain is 0.013953 with a pointwise 95% interval of [0.013766, 0.014141]. This interval measures simulation uncertainty.
- **Check against exact calculations.** A recursion over the remaining bidders integrates out the Gumbel noise. Numerical integration and direct enumeration provide independent checks.
- **Vary attention by position.** With two sequential slots, the bid of 0.2 beats a bid of 1 only when the second click-through rate exceeds about 52.6% of the first. This threshold applies to that particular deviation. Smaller deviations can still be profitable.

## Reproduce the results

Use Python 3.10 or later. The full numerical workflow needs only NumPy. The reference run was reproduced with Python 3.12 and NumPy 2.3.5.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The command creates a new directory at `runs/baseline/`, copies the analysis scripts there, runs five studies, audits the outputs and compares four CSV tables with the checked-in results. Use a new output directory for each run to preserve earlier results. The raw paired draws are regenerated locally.

To run the 17 numerical tests and regenerate the four figures, install the additional dependencies.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q analysis/test_auctions.py
python reproduce.py --figures --output runs/with-figures
```

To audit an existing run without generating data or modifying the results, run `python -B runs/baseline/analysis/audit_project.py` from the repository root.

| Study | Implementation | Question |
| --- | --- | --- |
| Baseline | [run_experiments.py](analysis/run_experiments.py) | Do exact and simulated utilities agree? |
| Number of slots | [sweep_opportunities.py](analysis/sweep_opportunities.py) | How does the number of opportunities affect bidding? |
| Incentives | [decompose_incentives.py](analysis/decompose_incentives.py) | How much of a gain comes from future opportunities? |
| Competition | [run_competition_structure.py](analysis/run_competition_structure.py) | What changes when rival weights become more concentrated? |
| Attention | [run_attention_discount.py](analysis/run_attention_discount.py) | How much does the value of a later slot matter? |

## Research context

The auction designs follow Hajiaghayi, Lahaie, Rezaei and Shin, [Ad Auctions for LLMs via Retrieval Augmented Generation](https://arxiv.org/abs/2406.09459v2), NeurIPS 2024. This independent implementation studies a fixed bid reused across slots. The analysis concerns one bidder's incentive given fixed competitor bids. It does not estimate equilibrium behavior or measure the performance of a deployed advertising system.
