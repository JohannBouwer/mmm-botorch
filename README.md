# Does exploring pay when an MMM sets the budget?

A marketing mix model (MMM) that picks next week's ad spend can simply take the plan with
the highest expected profit (`greedy`). Or it can also value what a plan would teach it
(knowledge gradient, `kg`). This repo compares the two in simulated markets, where the best
plan is known, and varies how much `kg` values learning.

**A gentle `kg` learns clearly more than `greedy` at about the same profit. It does not
earn more within a year, and at full weight it earns less.**

![Profit over greedy against uncertainty removed](notebooks/profit_vs_knowledge.png)

Means over 12 markets after 52 weekly decisions, profit in thousands, with 90% intervals:

| Policy | Profit | Against `greedy` | Uncertainty left about the best total budget |
|---|---|---|---|
| `greedy` | 6,836 | – | 69% |
| `kg-0.25` | 6,832 | -4 (-78 to +79) | 54% |
| `kg-0.5` | 6,818 | -18 (-84 to +61) | 49% |
| `kg-1` | 6,758 | -78 (-137 to -16) | 41% |
| `hold` (never changes the budget) | 5,792 | -1,044 (-1,248 to -839) | 97% |

All results and charts are in `notebooks/kg_vs_greedy.html`. Download it and open it in a
browser (it loads fonts and scripts from the internet, but needs no Python).

## How `kg` decides

Each week, `kg` scores every plan it considers and takes the best:

```
score = expected profit now + weight * weeks left * what this week would teach
```

*What this week would teach* is the expected gain in weekly profit from seeing its sales:

1. Imagine 256 possible sales results, from the MMM's own uncertainty and noise.
2. For each, reweight the MMM's posterior draws by how well they predicted those sales.
3. With the updated draws, pick the best plan again. How much better is it than the plan
   that looks best today?
4. Average that gain.

*Weeks left* counts the weeks after the next refit, so it falls from 50 to 0. The number in
the policy's name is the *weight*: 0 is `greedy` and 1 is plain KG. A test has to promise
at least 1 / weight times the profit it gives up.

## The experiment

- **Markets:** four channels with known carryover, saturation and noise. Only total sales
  are visible. One year of history with varied spend.
- **Decisions:** 52 weekly budgets, with an MMM refit every two weeks. Each channel may move
  by 15% of the average past budget per week. The total is free, between 50% and 250% of
  that average.
- **Profit:** sales minus ad spend, without the noise. One unit of sales counts as one unit
  of revenue. Policies compare plans by the weekly profit if the plan keeps running.
- All policies face the same markets, history and noise.

## The code

| File in `src/mmm_botorch/` | What it does |
|---|---|
| `simulator.py` | the markets |
| `model.py` | the [pymc-marketing](https://www.pymc-marketing.io/) MMM, and profit per posterior draw |
| `kg.py` | the value of learning |
| `policies.py` | `greedy` (optimised with [BoTorch](https://botorch.org/)), `kg` and its weight, `hold` |
| `metrics.py` | the best plan, and what a fit believes next to the truth |
| `experiment.py` | the weekly loop, and the command to run everything |

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest                                  # about two minutes
uv run marimo edit notebooks/kg_vs_greedy.py   # uses the saved results
uv run python -m mmm_botorch.experiment --out results/rerun   # all 60 runs again, a few hours
```

The saved results are in `notebooks/data/`: one CSV per market and policy, and the fitted
saturation curves in `curves.csv`.

## Limitations

- Twelve markets. The tie hides large differences: `kg-0.25` beats `greedy` in 5 of 12, and
  one market (6) makes up most of its gains.
- The weights 0.25 and 0.5 are too close to call one better.
- The MMM has the same form as the markets. Real data will not fit this well.
- Nothing changes over time: no trend, seasonality or drifting media effects. Drift would
  make old knowledge less useful, but could also leave `greedy` stuck on old beliefs.
- Past budgets were too low in all twelve markets, which explains most of the gap to `hold`.
- One of the 1,620 fits was flagged for poor convergence. It was kept.

This started as a wider set of experiments with more policies and markets. Only the ones
behind this comparison are included.
