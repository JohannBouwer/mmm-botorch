# Explore or exploit? Letting an MMM set the budget

A marketing mix model (MMM) that sets next week's ad budget can follow its best guess, or
sometimes spend money to learn. This repo compares the two in simulated markets, where the
best budget is known. It builds on [a post by PyMC
Labs](https://www.pymc-labs.com/blog-posts/exploration-vs-exploitation-marketing-budget-allocation)
and adds *knowledge gradient* (KG), which weighs what a test would teach against what it
costs.

The write-up is in `notebooks/explore_or_exploit.html`. Download it and open it in a browser
(it loads fonts and scripts from the internet, but needs no Python).

There are two tests:

- **Balanced past:** every channel got a fair share of the past budget.
- **Hidden channel:** the strongest channel got only 3% of it.

**With a balanced past, KG every other month is a tie with greedy. With a hidden channel, it
misses about half as much profit. Real teams don't know which situation they are in, which is
the best argument for exploring a little anyway.**

![Regret against uncertainty left](notebooks/regret_vs_learning.png)

Profit over `greedy`, in thousands: means over 12 markets after 52 weekly decisions, with 90%
intervals. `greedy` earned 6,847 and 9,814. "Learned" is the uncertainty about the best total
budget that is gone after the year.

| Policy | Balanced past | Learned | Hidden channel | Learned |
|---|---|---|---|---|
| `greedy`: always the best guess | – | 29% | – | 22% |
| `ts`: Thompson sampling | -75 (-114 to -34) | 62% | +133 (-108 to +476) | 66% |
| `kg-0.25`: gentle KG | -57 (-89 to -21) | 34% | **+300** (+69 to +613) | 39% |
| `kg-1`: full KG | -35 (-87 to +20) | 50% | **+344** (+52 to +781) | 61% |
| `kg-monthly`: KG every other month | -12 (-65 to +41) | 47% | **+302** (+69 to +629) | 57% |

## How KG decides

In a test week, `kg` (knowledge gradient) scores every plan it considers and takes the best:

```
score = expected profit now + weight * weeks left * what this week would teach
```

*What this week would teach* is the expected gain in weekly profit from seeing its sales:

1. Imagine 256 possible sales results, from the MMM's own uncertainty and noise.
2. For each, reweight the MMM's posterior draws by how well they predicted those sales.
3. With the updated draws, pick the best plan again. How much better is it than the plan
   that looks best today?
4. Average that gain.

*Weeks left* counts the weeks after the next refit, so it falls from 51 to 0. The *weight* is 1,
or 0.25 in `kg-0.25`; 0 would be `greedy`. `kg-monthly` scores plans this way for four weeks,
is `greedy` for four weeks, and so on.

## The experiment

- **Markets:** four channels with known carryover, saturation and noise. Only total sales
  are visible. One year of history with varied spend. With a hidden channel, x4 is stronger
  and got 3% of the past budget; nothing else differs.
- **Decisions:** 52 weekly budgets, with an MMM refit every week. Each channel may move by
  15% of the average past budget per week. The total is free, between 50% and 250% of that
  average.
- **Profit:** sales minus ad spend, without the noise. One unit of sales counts as one unit
  of revenue. Policies compare plans by the weekly profit if the plan keeps running.
- **Regret:** the profit gap to someone who knows the truth and has the same limits.
- All policies face the same markets, history and noise.

## The code

| File in `src/mmm_botorch/` | What it does |
|---|---|
| `simulator.py` | the markets, and the two situations |
| `model.py` | the [pymc-marketing](https://www.pymc-marketing.io/) MMM, and profit per posterior draw |
| `kg.py` | the value of learning |
| `policies.py` | `greedy` (optimised with [BoTorch](https://botorch.org/)), Thompson sampling, `kg` and the monthly switch |
| `metrics.py` | the best plan, and what a fit believes next to the truth |
| `experiment.py` | the weekly loop, and the command to run everything |

## Choosing a test

`src/mmm_botorch/test_selection/` ranks marketing tests before anyone runs them: which
channel to test, how much to change spend, and which test best tells candidate models
apart. The [plan](docs/test-selection-plan.md) has the method and the results.

`notebooks/evoi_and_eig.py` compares EVOI, EIG and a rule of thumb when the MMM is right. It
reads the results that `scripts/showcase_test_selection.py` saved.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest                                        # about four minutes
uv run marimo edit notebooks/explore_or_exploit.py   # uses the saved results
uv run python -m mmm_botorch.experiment --out results/rerun   # all 120 runs again, a few hours
```

The saved results are in `notebooks/data/`, one folder per situation, with a CSV per market and
policy.

## Limitations

- Twelve markets per situation, all variations on one base market. With a hidden channel, one
  market (1) makes up more than half of the gain. Without it, `kg-monthly` still gains 131
  (+40 to +238).
- The three versions of KG are too close to call one better.
- The gain of `ts` with a hidden channel comes from that same market. Without it, `ts` is 47
  behind `greedy` (-143 to +50).
- The neglected channel is always a strong one. Testing a weak one would only cost money.
- The MMM has the same form as the markets. Real data will not fit this well.
- Nothing changes over time: no trend, seasonality or drifting media effects.
- Past budgets were too low in total, at about 60% of the best.
- 14 of the 6,360 fits were flagged for poor convergence. They were kept.
