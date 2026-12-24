# mmm-botorch

Compares explore/exploit policies for marketing budgets. Each round, a
[pymc-marketing](https://www.pymc-marketing.io/) MMM is refitted on all data so far,
and [BoTorch](https://botorch.org/) picks the next spend. The market is simulated, so
the true optimum is known.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.13 and all packages are installed by:

```
uv sync
```

## Run

```
uv run pytest                       # tests, a few minutes
uv run python scripts/prior_check.py   # prior sensitivity on `stagnant`
uv run python scripts/run.py        # full comparison, about 3.5 hours with 4 jobs
```

A smaller comparison:

```
uv run python scripts/run.py --scenarios hidden_channel --policies greedy thompson --seeds 3 --rounds 4 --out results/small
```

`--jobs` sets how many runs go in parallel. Each uses 4 threads while sampling.
Output goes to `results/` (not in git): one raw CSV per run, `results.csv`,
`summary.csv`, `config.json` and four plots.

## How it works

1. `simulator.py`: market with known adstock, saturation and noise. It reveals only
   total sales and carries adstock between rounds.
2. `bridge.py`: turns the fitted model's PyTensor graph into a differentiable torch
   function. It compiles once per run; each refit swaps in new draws.
3. `model.py`: MMM settings and priors, and the BoTorch `EnsembleModel`.
4. `kg.py`: knowledge gradient without a GP. It imagines total sales (what a test shows),
   reweights the MMM's draws, and judges the next split on media sales with carryover.
5. `policies.py`: the policies, all `(model, constraints, rng) -> spend`.
6. `loop.py` and `metrics.py`: fit, choose, observe, refit; regret and uncertainty.

| Policy | Choice each round |
|---|---|
| `greedy` | best mean over all posterior draws |
| `random` | greedy plus a random shift of up to 2% of the budget |
| `thompson` | best for one random posterior draw |
| `ucb` | `qUpperConfidenceBound`, `beta=1` |
| `kg` | knowledge gradient: expected sales now + rounds left x what the round would teach |
| `hold` | never changes the budget (baseline) |
| `directed` | greedy, but on 30% of rounds 10% of the budget goes where `log(1 + Var/sigma^2)` is highest |

**Scenarios.** Both have 4 channels and 104 weeks of history, with 15% weekly spend
variation and 0.6 correlation between channels. In `stagnant` the budget split has
stayed equal. In `hidden_channel` a good channel has only had 3% of the budget.
True parameters, history and noise all vary by seed; policies share them within a seed.

**Rules.** The weekly budget is fixed, and a channel moves by at most 5% of the total
budget per round. A round holds spend for 4 weeks.

**Regret** compares true noiseless media sales with the best spend path from the same
start under the same rules. It includes the carryover after the last round. Early
regret can fall again, because the best path may accept a short-term loss.

**Bad fits** have more than 1% divergences or an r-hat above 1.05. They are flagged in
the results, not removed.

## First results

These used the older `--priors narrow_lam`. 5 seeds, 10 rounds. Median final regret in thousand sales, with the
range over seeds. `hold` was added after this run and
computed separately, so it is not in that run's `summary.csv`.

| Policy | `hidden_channel` | `stagnant` |
|---|---|---|
| greedy | 551 (141 to 984) | 316 (104 to 448) |
| random | 591 (201 to 979) | 185 (112 to 426) |
| thompson | 468 (219 to 874) | 272 (168 to 566) |
| ucb | 719 (149 to 1059) | 216 (90 to 376) |
| directed | 534 (230 to 1116) | 184 (42 to 446) |
| hold | 1490 (1060 to 2547) | 300 (93 to 469) |

- With an underfunded channel, refitting and reallocating beats holding in 24 of 25 runs.
- When the split is already reasonable, it beats holding in only 10 of 25 runs.
- The spread between seeds is larger than the gaps between policies, so 5 seeds do not
  show which policy is best.
- None of the 550 logged fits was flagged: no divergences, worst r-hat 1.04.

## Knowledge gradient results

Mean regret as % of the best possible media sales, 5 seeds, 10 rounds of 4 weeks,
`default` priors:

| Scenario | greedy | thompson | ucb | kg | hold |
|---|---|---|---|---|---|
| `hidden_channel` | 5.9 | 6.7 | 5.7 | **2.8** | 16.3 |
| `stagnant` | 2.5 | 2.4 | 2.5 | 2.4 | 3.3 |

KG kept funding the hidden channel when greedy and UCB cut it on two seeds. On
`stagnant` the four are tied, and `hold` beats all of them on 2 of 5 seeds. In 12 of 440
fits, divergences or r-hat were too high. Five seeds is a small sample.

These runs varied the weekly total between 70% and 130% of the budget, known in advance.
`scripts/run.py` keeps it fixed, so it will not reproduce these numbers exactly.

## Known limitations

- The simulator uses the same adstock and saturation form as the MMM. Real data will
  not match the model this well, so expect worse results in practice.
- No seasonality, trend, controls or changing media effects.
- Each decision only looks at its own 4-week window and the carryover after it, assuming
  spend then stops. No policy plans several rounds ahead.
- Spend is scaled by the weekly budget instead of pymc-marketing's default of each
  channel's maximum. With the default, the prior assumes an underfunded channel is
  almost saturated.
- The baseline prior (0.5 ± 0.2 of peak sales) is tighter than the default. The wider
  default let chains drift to implausibly low baselines.
- Policy settings (`beta`, slice, probability, shift size) are untuned first guesses.
- The uncertainty metric mostly measures the split of sales between baseline and media,
  not which budget split is best. It often rises in `stagnant` while uncertainty about
  the split falls, and it can vary noticeably between sampler seeds.
- Few seeds: read differences between policies against the spread between seeds.
