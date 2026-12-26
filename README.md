# You don't know what your past budget missed. Test a little anyway.

A marketing mix model (MMM) that sets next week's ad budget can simply take the plan with the
highest expected profit (`greedy`). Or it can sometimes spend money to learn (knowledge
gradient, `kg`). This repo compares the two in simulated markets, where the best budget is
known, in two situations:

- **Balanced past:** every channel got a fair share of the past budget.
- **Hidden channel:** the strongest channel got only 3% of it.

**With a balanced past, testing every other month is a tie. With a hidden channel, it earns
clearly more. Real teams don't know which situation they are in, which is the best argument
for testing a little anyway.**

![Missed profit over the year](notebooks/missed_profit.png)

Means over 12 markets after 52 weekly decisions. Profit is in thousands, with 90% intervals
against `greedy`. "Unsure" is the uncertainty left about the best total budget.

| Policy | Balanced past | Unsure | Hidden channel | Unsure |
|---|---|---|---|---|
| `greedy`: always the best guess | 6,847 | 71% | 9,814 | 78% |
| `kg-monthly`: test a month, use a month | -12 (-65 to +41) | 53% | **+302** (+69 to +629) | 43% |
| `kg-0.25`: test gently all year | -57 (-89 to -21) | 66% | **+300** (+69 to +613) | 61% |
| `kg-1`: test hard all year | -35 (-87 to +20) | 50% | **+344** (+52 to +781) | 39% |

The full story is in `notebooks/test_a_little.html`. Download it and open it in a browser (it
loads fonts and scripts from the internet, but needs no Python).

## How testing decides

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
- **Missed profit:** the gap to someone who knows the truth and has the same limits.
- All policies face the same markets, history and noise.

## The code

| File in `src/mmm_botorch/` | What it does |
|---|---|
| `simulator.py` | the markets, and the two situations |
| `model.py` | the [pymc-marketing](https://www.pymc-marketing.io/) MMM, and profit per posterior draw |
| `kg.py` | the value of learning |
| `policies.py` | `greedy` (optimised with [BoTorch](https://botorch.org/)), `kg` and the monthly switch |
| `metrics.py` | the best plan, and what a fit believes next to the truth |
| `experiment.py` | the weekly loop, and the command to run everything |

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest                                   # about three minutes
uv run marimo edit notebooks/test_a_little.py   # uses the saved results
uv run python -m mmm_botorch.experiment --out results/rerun   # all 96 runs again, a few hours
```

The saved results are in `notebooks/data/`, one folder per situation: a CSV per market and
policy, and the fitted saturation curves in `curves.csv`.

## Limitations

- Twelve markets per situation, all variations on one base market. With a hidden channel, one
  market (1) makes up more than half of the gain. Without it, `kg-monthly` still gains 131
  (+40 to +238).
- The three ways of testing are too close to call one better.
- The neglected channel is always a strong one. Testing a weak one would only cost money.
- The MMM has the same form as the markets. Real data will not fit this well.
- Nothing changes over time: no trend, seasonality or drifting media effects.
- Past budgets were too low in total, at about 60% of the best.
- 13 of the 5,088 fits were flagged for poor convergence. They were kept.
