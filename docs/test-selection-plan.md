# MMM test selection: implementation plan

Dec 28, 2026 · @Johann

The package ranks marketing tests before anyone runs them. It answers two questions about a Bayesian marketing mix model (MMM):

- **Part A, standard test selection:** which channel to test, and how much to change spend.
- **Part B, model form decision:** which test best shows which of several candidate models to use.

Both parts share one engine, so Part A is Part B with a single model.

## Kickoff prompt for Claude Code

Save this plan as `docs/test-selection-plan.md` in the `mmm-botorch` repo, start Claude Code there, and paste:

```text
Read docs/test-selection-plan.md in full, then look at what already exists in this repo.
Do not read any folder prefixed ds_. Do not overwrite or delete files without asking.

Build the test_selection subpackage described in the plan, one phase at a time.
Before writing code, show me a short plan and list anything ambiguous, starting with
the open decisions at the end. Wait for my approval.

Stop after phases 1, 4 and 5 and show me the results against the expected values.
If a result misses its expected value, say so. Do not loosen a tolerance to pass.

Use uv, Python 3.13, a src layout, pytest and ruff. Keep code comments to a minimum.
Use BoTorch for the jobs listed under "What comes from BoTorch", and only those.
Import torch only in budgets.py and models.py. The scoring engine stays plain NumPy.
```

## Architecture

The engine never looks inside a model. Each model only reports what a test would show and what a budget would earn, so any number of model forms can be compared.

*Diagram: One engine scores every test, whatever the models inside it (architecture · three inputs, one engine, two parts)*

Candidate models · what a test would show, · what a budget would earn\
Test designs · channel, weekly spend, regions, · and what to measure\
Noise model · standard error of each · measured outcome\
Scoring engine · simulate results, reweight the draws, score every design\
Part A: which channel, how much · EVOI, test cost, net value, EIG\
Part B: which model form · form EIG, confusion table, EVOI across models\
Run the best test · update the model odds, refit the survivors, repeat

### Interfaces

```python
@dataclass(frozen=True)
class Cell:
    changes: tuple[tuple[str, tuple[float, ...]], ...]
    region_share: float
    outcomes: tuple[str, ...] = ("sales",)


@dataclass(frozen=True)
class Design:
    cells: tuple[Cell, ...]


class CandidateModel(Protocol):
    name: str

    def predict(self, design: Design) -> np.ndarray: ...
    def profit(self, budgets: np.ndarray) -> np.ndarray: ...


class NoiseModel(Protocol):
    def standard_errors(self, design: Design) -> np.ndarray: ...
```

- **`Cell`** is one group of test regions. `changes` pairs a channel with its weekly spend, as a share of today’s. A four-week 40% cut to C is `(("C", (0.6, 0.6, 0.6, 0.6)),)`. `outcomes` lists what to measure there.
- **`Design`** is one test. A simple test has one cell. A 2×2 test has three, plus untouched control regions.
- **`predict`** returns one row per draw and one column per outcome of each cell, in order. Values are the true weekly change, without noise. Cuts are negative.
- **`profit`** returns shape (draws, budgets): yearly profit for each candidate budget.
- **`standard_errors`** returns one value per column of `predict`, in the same units.

The class is called `Design`, not `Test`, because pytest tries to collect classes whose names start with `Test`.

### Files

| File in `src/mmm_botorch/test_selection/` | Holds |
| --- | --- |
| `designs.py` | `Cell`, `Design`, and the grid of candidate tests |
| `models.py` | `CandidateModel`, `PymcMarketingModel`, `MediatorModel` |
| `noise.py` | `PlaceboNoise`, `FixedNoise` |
| `budgets.py` | The list of feasible budgets, built with BoTorch. Only this file and `models.py` import torch |
| `engine.py` | Simulate, reweight, score |
| `select.py` | Rank designs, and update after a real result |
| `report.py` | Ranking and confusion tables |

Tests go in `tests/test_selection/`, and the benchmark in `scripts/benchmark_test_selection.py`.

### What comes from BoTorch

BoTorch handles the budgets, and our own code handles the scoring. Tested with BoTorch 0.19.0 on MMM posterior draws. The budget code also works on 0.18.1, the version in this repo, at the same speed.

| Job | Use | Why |
| --- | --- | --- |
| Best budget for a set of draw weights | `EnsembleModel` with `weights`, `PosteriorMean`, `optimize_acqf` | About 0.04 seconds per budget when we supply the starting points. BoTorch’s own starts take over 4 seconds |
| Random feasible budgets | `get_polytope_samples` | Works as is, and respects the total and the channel limits. 500 budgets take about 10 seconds, once per market |
| EVOI | Our engine | `qKnowledgeGradient` needs `fantasize()`, which `EnsembleModel` lacks. Ours is one line once the weights exist |
| EIG | Our engine | `qBayesianActiveLearningByDisagreement` measures the same thing but expects a Gaussian process. Through an adapter it was about 15 times slower and mostly 10% to 15% too low |
| Model form scores | Our engine | Nothing found for this in the package |
| Weight smoothing | ArviZ | BoTorch has no Pareto smoothing |

The code for `budgets.py`:

```python
import torch
from botorch.acquisition.analytic import PosteriorMean
from botorch.models.ensemble import EnsembleModel
from botorch.optim import optimize_acqf
from botorch.utils.sampling import get_polytope_samples


class ProfitEnsemble(EnsembleModel):
    _num_outputs = 1

    def __init__(self, profit_fn, weights=None):
        super().__init__(weights=weights)
        self.profit_fn = profit_fn

    def forward(self, X):
        return self.profit_fn(X).unsqueeze(-1)


def fixed_total(bounds, total):
    n = bounds.shape[1]
    return [(torch.arange(n), torch.ones(n, dtype=bounds.dtype), total)]


def random_budgets(bounds, total, n, seed=0):
    return get_polytope_samples(
        n, bounds, equality_constraints=fixed_total(bounds, total), seed=seed
    )


def best_budget(profit_fn, weights, bounds, total, starts):
    acquisition = PosteriorMean(ProfitEnsemble(profit_fn, weights))
    starts = starts[:, None, :]
    with torch.no_grad():
        best = acquisition(starts).topk(2).indices
    budget, _ = optimize_acqf(
        acquisition,
        bounds=bounds,
        q=1,
        num_restarts=2,
        batch_initial_conditions=starts[best],
        equality_constraints=fixed_total(bounds, total),
    )
    return budget.squeeze(0)
```

- **`profit_fn`** takes budgets of shape (batch, 1, channels) and returns yearly profit of shape (batch, draws, 1). It must be differentiable in torch.
- **`starts`** are feasible budgets of shape (n, channels). Pass the random budgets, which are needed anyway.
- **Where `profit_fn` comes from:** write the saturation curves in torch in `models.py`. `ProfitDraws` in `model.py` already does this for the logistic curve, but in its own units and with spend already subtracted.
- **Use float64 throughout.**
- **Models without a torch version** fall back to random budgets only, with a warning, because EVOI will read slightly low.

## Part A: which channel, and how much

Rank every design by net value: the extra yearly profit its result is expected to unlock, minus what the test costs.

### Formulas

The lift a test would cause, if posterior draw i is true:

```latex
L_i(d) = f_c(x';\theta_i) - f_c(x_c;\theta_i)
```

The weight of draw i after seeing result y:

```latex
w_i(y) = \frac{q_i\,\exp\!\big(-(y-L_i)^2/2\sigma^2\big)}{\sum_j q_j\,\exp\!\big(-(y-L_j)^2/2\sigma^2\big)}
```

Expected value of information, test cost and net value:

```latex
\begin{aligned}
\mathrm{EVOI}(d) &= \mathbb{E}_y\Big[\max_b \sum_i w_i(y)\,\Pi(b,\theta_i)\Big] - \max_b \sum_i q_i\,\Pi(b,\theta_i)\\
K(d) &= \sum_{t=1}^{n} \rho\,\big[(x'_t - x_c) - g\,\bar L_t\big]\\
\mathrm{Net}(d) &= \mathrm{EVOI}(d) - K(d)
\end{aligned}
```

Cost is measured from today’s spend, but EVOI from the best budget under current beliefs. So a test can look good only because it moves spend in a direction that already looks profitable. Report that part separately, as the gain available without testing during the same weeks and regions:

```latex
G(d) = \frac{n\rho}{52}\Big[\max_b \sum_i q_i\,\Pi(b,\theta_i) - \sum_i q_i\,\Pi(b_{\text{today}},\theta_i)\Big]
```

Net(d) − G(d) compares the test with moving to the best current budget straight away. Show it next to net value. If it is negative, changing the budget now beats testing first.

Expected information gain, reported next to net value but not used to rank. Here p(y | θ) is how likely result y is under a draw, and θ\_true is the draw that produced it:

```latex
\mathrm{EIG}(d) = \mathbb{E}_y\Big[\ln\frac{p(y\mid\theta_{\text{true}})}{\sum_i q_i\,p(y\mid\theta_i)}\Big] \approx \tfrac12\ln\!\Big(1+\frac{s^2}{\sigma^2}\Big)
```

| Symbol | Meaning |
| --- | --- |
| d | The test design |
| c | The channel being tested |
| x\_c, x′ | Today’s weekly spend, and weekly spend during the test |
| θ\_i | Posterior draw i: one plausible version of the market |
| f\_c | Channel c’s weekly sales at a given spend |
| L\_i, L̄\_t | Lift under draw i, and the average lift in test week t |
| s | Standard deviation of L\_i across draws |
| y | A test result: L\_i plus noise |
| σ | The test’s standard error |
| q\_i, w\_i | Weight of draw i before and after the result |
| b | A budget: spend per channel, same total as today |
| Π(b, θ\_i) | Yearly profit from budget b under draw i |
| E\_y | Average over simulated results |
| n, ρ, g | Test weeks, share of the market in the test, gross margin |

### Steps

1. **Build the grid.** Default: each channel, spend at 0% to 200% of today’s in steps of 20%, for 2, 4, 6 or 8 weeks, in 10%, 20% or 30% of the market.
2. **Get σ for each design.** Run the geo estimator on past windows where no test ran, with the same length and regions. The spread of those false lifts is σ, rescaled to the whole market. Longer and wider tests then cost more but measure better. Until that data exists, scale a reference value: σ = σ\_ref × √(4/n) × √(0.30/ρ), where σ\_ref is the standard error of a 4-week test in 30% of the market. This assumes weeks and regions are independent.
3. **Predict** the lift for every draw, including the ramp-up from carryover. With normalised geometric adstock weights a_l, week t of a test shows only R_t of the change in spend, and the result is the average over the test weeks:

   ```latex
   L_{it} = f_c\big(x_c + R_{it}(x'-x_c);\theta_i\big) - f_c(x_c;\theta_i),\qquad R_{it}=\sum_{l=0}^{t-1} a_{il}
   ```

   This is for a constant spend level during the test. At a carryover of 0.5, only about 64% of the settled change in effective spend shows up on average over 2 weeks, and 78% over 4. Without this, short tests look too good. The cost must then also count the sales that change after the test ends, or cuts look too cheap: they save money at once but lose sales later. Keep a switch for the settled lift, because the phase 4 table was made with it.
4. **Simulate results,** using the same draws and noise for every design so close rankings don’t flip by chance.
5. **Reweight** the draws. Use Pareto-smoothed weights and record k-hat.
6. **Re-optimise** the budget for each result over a fixed list of feasible budgets.
7. **Average the gain** and subtract the cost. Results that change nothing count as zero.
8. **Return** the ranked table. Recommend a test only if its net value is above zero.

### Details that are easy to get wrong

- **Score the gain under the updated weights,** not under the one true draw. Both average to the same value, but this needs 2 to 4 times fewer simulations.
- **Never test for a “significant” budget change.** Average the profit gain.
- **Use at least 2,000 draws.** In our checks, 200 draws overstated one test’s EVOI by almost half (14.8 against 10.0).
- **Compute s from the lift, not from ROI.** With ROI, a pause and a doubling look identical at equal noise.
- **Budget list:** combine 500 random feasible budgets, today’s best budget and 240 optimised ones. (With 120, one ramp-up test was 3.6% off a full grid.) For each optimised one, pick a random design, simulate one result, reweight the draws and call best\_budget. Build the list once per market and reuse it for every design. Random budgets alone are not enough: 2,000 of them gave an EVOI of 23.6 for doubling A, against 24.3 from a full grid. With more than three channels, double the optimised budgets and check that EVOI moves by less than 5%.
- **Fading evidence:** offer an optional half-life τ in weeks, the time for a result to lose half its value. It multiplies the yearly gain by (1 − 2^(−52/τ)) / (ln 2 × 52/τ). Always show net value with τ = 52 next to the default. That factor is 0.72.

## Part B: which model form

Given M candidate models, find the test whose result best shows which one to use. It works whenever the models predict different results for at least one affordable test.

### Formulas

How well model m explains result y, averaged over its draws and multiplied over the K things measured:

```latex
p(y\mid m,d) = \frac1{S_m}\sum_{i\in m}\prod_{k=1}^{K}\frac{1}{\sigma_k\sqrt{2\pi}}\exp\!\Big(-\frac{(y_k-X_{ik})^2}{2\sigma_k^2}\Big)
```

The probability of model m after the result:

```latex
p_m(y) = \frac{p_m\,p(y\mid m,d)}{\sum_{m'} p_{m'}\,p(y\mid m',d)}
```

How much the test is expected to teach you about the model form:

```latex
\mathrm{EIG}_{\text{form}}(d) = H(p) - \mathbb{E}_y\big[H(p(y))\big],\qquad H(p) = -\sum_m p_m\ln p_m
```

| Symbol | Meaning |
| --- | --- |
| M, m | Number of candidate models, and one of them |
| p\_m, p\_m(y) | Probability of model m before and after result y. Start at 1/M unless there is a reason not to |
| S\_m | Number of posterior draws from model m |
| i ∈ m | The draws that belong to model m |
| K, k | Number of outcomes measured, and one of them |
| X\_ik | Outcome k as predicted by draw i |
| σ\_k | Standard error of outcome k |
| H(p) | Entropy: how undecided you are. It is ln M when all models are equally likely, and 0 when one is certain |

EVOI needs no new formula. Pool the draws of all models with q\_i = p\_m / S\_m and use the Part A formula. It then values a test only if the models recommend different budgets.

### Steps

1. **Fit every model** to the same data, and check that each one converged.
2. **Score the models on past tests first,** if any exist. That is free, and beats choosing by fit.
3. **List tests that could separate them,** including what to measure besides sales.
4. **Simulate** each test from each model, then compute `EIG_form`, the confusion table and EVOI.
5. **Read the confusion table.** Rows are the true model and columns the average probability given to each model. Equal columns mean the test can’t separate that pair.
6. **Pick the test** with the highest net value. If the goal is learning only, pick the highest `EIG_form`.
7. **Run it and update** the probabilities, using draws fitted before the test.
8. **Decide.** Above 0.9, use that model. Otherwise average the models’ expected profits by probability and keep testing. Expect to average often: in the first case below, the true model was still under 0.9 after one test in about a third of simulated runs.
9. **Refit the surviving models** with the result in the likelihood, using `add_lift_test_measurements`.

### First case: is a channel a mediator?

Take any two channels, A and B. B is a mediator for A if A drives B and B drives sales: A → B → sales in the DAG. Past data often can’t settle whether A → B exists, because the two also move together when something else drives both. So compare two models, one with the link and one without, and test it by changing A. The numbers are illustrative average predictions, not client data.

| Model | DAG | Pause B: sales | Pause A: sales | Pause A: B’s volume |
| --- | --- | --- | --- | --- |
| No link | A → sales, B → sales | −40k | −20k | 0% |
| Link | A → sales, B → sales, A → B | −40k | −32k | −31% |

- **Pausing A and measuring B’s volume** tests the link directly. It picks the right model 89% of the time.
- **Pausing A and measuring only sales** is much weaker, at 69%. Both models predict a drop, and only its size differs.
- **Pausing B** says nothing about A → B. It tests B → sales, which must also hold for B to be a mediator. If that link is in doubt too, compare models with and without it in the same way.

Rules for this case:

- Change A in randomly chosen regions. That rules out a shared driver, such as seasonal demand.
- Fix B’s budget in every region, or spend shifts to the regions where A still runs.
- Measure B’s volume, such as impressions, clicks or searches, not its spend. Include organic volume if B has any.
- Never control for B when analysing the test on A. Under the link model it is an outcome.
- Run long enough for the effect to pass through B, or the link looks too weak.

What to do with the answer:

- **Link above 0.9:** add A → B to the DAG and fit B as a mediator, so A gets credit for the sales it drives through B.
- **No link above 0.9:** leave it out. This rules out only links strong enough for the test to detect.
- **Anything between:** average the two models and test again.

### Second case: saturation or drifting effectiveness?

Both can look the same in ordinary spend data. Add two weekly spend patterns from Dew et al. to the design grid:

- **Maximal separation:** each week, use the spend level where the two models’ predicted sales differ most.
- **Seesaw:** alternate between the highest and lowest level. Easier to run, but weaker when carryover is strong.

Keep both inside the historical spend range, so the result doesn’t rest on extrapolation.

### When there is no usable likelihood

If noise isn’t normal, or many outcomes are measured, use the classifier method of Hainy et al. Simulate 5,000 results per model, train a random forest to guess the model, and rank tests by out-of-bag error. Also run it as a cross-check on the main method.

### Details that are easy to get wrong

- **“No link” means exactly zero effect,** so a precise test will always reject it. Set the smallest effect that would move budget, and report the probability of exceeding it.
- **The true model may not be on the list.** After a real result, compute how often each model produces something at least that extreme. If every model is below 5%, report “no model fits” instead of a winner.
- **Include one flexible model,** such as a mediator model whose link strength can take any value from zero up.

## Build order

Build the engine first and prove it on cases with exact answers, before any MMM is involved.

| Phase | Build | Done when |
| --- | --- | --- |
| 1. Engine | `engine.py`, from the reference code below | Every exact check passes. **Stop for review** |
| 2. Inputs | `designs.py`, `budgets.py`, `noise.py` | Every budget, random or optimised, keeps the total and the limits. σ falls as tests get longer or wider |
| 3. Models | `PymcMarketingModel`, `MediatorModel` | Signs are right, and predictions match the fitted saturation curve at average spend within 2%. The torch and NumPy profits agree to six significant figures. The lift of a longer test approaches the settled lift |
| 4. Part A | `select.py`, `report.py` | The simulated market reproduces the expected ranking, and the BoTorch budget list gives an EVOI within 3% of a full grid plus today’s best budget, for every test. **Stop for review** |
| 5. Part B | Model comparison, confusion table, classifier check | The link test matches the expected values. **Stop for review** |
| 6. After a test | Update probabilities, “no model fits” check, refit | Pausing A and measuring both outcomes puts the true model at 0.9 or higher in about 65% of runs after one test, and 86% after three |
| 7. Benchmark | `scripts/benchmark_test_selection.py` | The go or no-go question below is answered |

### Phase 3: calls to use

Checked against pymc-marketing 1.6.1, PyMC 6.5.1, ArviZ 1.4.0, BoTorch 0.19.0 and Python 3.13. This repo has BoTorch 0.18.1.

- **Sales lift:** `mmm.incrementality.compute_incremental_contribution`, with `counterfactual_spend_factor` set to the test’s spend ratio. It sums over the whole period and returns a positive number for cuts and increases alike, so divide by the number of weeks and negate it for cuts. On the simulated market below, that matched the saturation curve at average spend within 2%.
- **Mediator volume:** `mmm.incrementality.compute_incremental_mediator`, with the same argument and the same sign rule. A model without a mediator predicts zero change. For a cell that changes two channels, these calls aren’t enough: they move one channel at a time, or all together. Compute that cell from the model’s own equations.
- **Scaling, if you evaluate curves directly:** divide spend by `mmm.data.get_channel_scale()` and multiply sales by `mmm.data.get_target_scale()`.
- **Smoothed weights:** `az.base.array_stats.psislw(-loglik)`. It negates its input internally. It accepts a batch of shape (results, draws) and returns log weights and k-hat. It takes about 1.7 ms per result with 2,000 draws. When σ is tiny it can return invalid weights: use the plain weights for those results and count them as unreliable. With fewer than five draws it can’t smooth, and returns the plain weights. If draws have unequal starting weights, add ln q\_i and renormalise.
- **Unreliable weights:** k-hat above 0.7. Report the share per design. If it exceeds 1%, refit the model on a few of those simulated results to check the score.

### Phase 7: is EVOI worth the complexity?

Compare it with the common rule of thumb: test the channel with the largest uncertainty × budget.

1. Simulate 200 markets with different channel counts, curves and noise.
2. In half of them, give the MMM the wrong curve form or a hidden confounder, such as demand that drives both a channel and sales.
3. Let each rule choose one test, simulate its result from the true market, and refit.
4. Compare the true yearly profit of the budgets each rule ends up with, minus test costs. Report the spread, not just the mean.

If the simple rule captures 95% or more of EVOI’s profit gain, recommend the simple rule and keep the engine for Part B only.

Time one market first and estimate the full run before launching it, because each market needs several MCMC fits.

## Expected values

The reference engine below reproduces every number in this section. Use them as test targets.

### Exact checks, no MMM needed (phase 1)

For the cases with normally distributed lifts, use 2,000 evenly spaced normal quantiles as draws and 20,000 simulated results. With 2,000 random draws and 2,000 results, about 60% of runs missed the ±0.1 tolerance on EVOI although the code was correct.

| Case | Expected | Tolerance |
| --- | --- | --- |
| Lift \~ N(0, 10²), σ = 5: EIG | 0.805 | ±0.02 |
| Two budgets earning 0 and θ, θ \~ N(0, 10²), σ = 5: EVOI | 3.568 | ±0.1 |
| Same, but θ \~ N(6, 10²) | 1.342 | ±0.1 |
| σ close to 0 (first two-budget case) | EVOI approaches 3.99, the value of perfect information | ±0.15 |
| σ very large | EVOI and EIG approach 0 | below 0.02 |
| Two models predicting exactly 0 and 2, σ = 1: right model picked | 84.1% | ±1.5 points |
| Same case: form EIG | 0.337 | ±0.02 |
| Two models with identical predictions: form EIG | 0 | below 0.01 |
| Three models predicting exactly 0, 2 and 4, σ = 1: right model picked | 78.8% | ±1.5 points |
| Same three models: form EIG | 0.619 | ±0.02 |

### Part A on the simulated market (phase 4)

Fit logistic and Michaelis-Menten MMMs to the simulated data below and pool their draws 50/50. Use the settled lift (no ramp-up), σ = 3k a week, 4 weeks, 30% of the market, a 70% margin and budgets within ±60% of today per channel. The table uses a full grid of 961 budgets. The BoTorch list of 621 matched that grid within 2% on six of these tests.

| Test | EVOI (k a year) | Cost (k) | Net (k) | EIG (nats) |
| --- | --- | --- | --- | --- |
| Double A | 25.1 | −2.0 | 27.1 | 1.13 |
| Cut C by 40% | 17.8 | −4.0 | 21.8 | 0.74 |
| Pause C | 10.1 | 13.6 | −3.5 | 2.28 |
| Double B | 13.8 | 20.4 | −6.6 | 1.12 |
| Pause B | 5.9 | 13.7 | −7.8 | 2.01 |
| Pause A | 13.4 | 25.7 | −12.3 | 2.11 |
| Double C | 7.7 | 35.7 | −28.0 | 1.50 |

The ranking by net value matters most. Expect EVOI to vary by up to 2k between runs, because the fits are random.

### Part B on the link test (phase 5)

| Test | σ | Form EIG (max 0.69) | Right model picked |
| --- | --- | --- | --- |
| Pause B: sales | 10 | 0.00 | 50% |
| Pause A: sales | 10 | 0.12 | 69% |
| Pause A: B’s volume | 10 | 0.43 | 89% |
| Pause A: sales and B’s volume | 10, 10 | 0.45 | 90% |

Tolerance: ±0.04 on form EIG and ±3 points on accuracy. A random forest scored by out-of-bag error lands within two points (49%, 68%, 89%, 90%).

This case has its own draws and doesn’t use the simulated market above. Draw 3,000 per model. In both models, A’s direct sales are v\_A \~ N(20, 6²) and sales through B are v\_B \~ N(40, 8²), both in k per week. σ is in k per week for sales and percentage points for B’s volume.

- **h, the share of B’s volume that A drives:** exactly 0 with no link, Beta(4, 9) with a link.
- **Pause B:** sales change by −v\_B in both models.
- **Pause A:** sales change by −(v\_A + h × v\_B), and B’s volume by −100h percent.

## Reference code

Tested against every expected value above. It uses plain weights. Add Pareto smoothing and k-hat in phase 1, and check that the exact cases still pass.

### engine.py

```python
import numpy as np


def simulate_results(X, noise, q, n_sim, rng):
    truth = rng.choice(len(q), n_sim, p=q)
    return truth, X[truth] + noise * rng.standard_normal((n_sim, X.shape[1]))


def update_weights(Y, X, noise, q):
    loglik = -0.5 * (((Y[:, None, :] - X[None]) / noise) ** 2).sum(-1)
    joint = loglik + np.log(q)
    peak = joint.max(1, keepdims=True)
    evidence = np.exp(joint - peak).sum(1, keepdims=True)
    W = np.exp(joint - peak) / evidence
    log_evidence = (peak + np.log(evidence))[:, 0]
    return W, loglik, log_evidence


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-300, 1))).sum(-1)


def score_design(X, noise, q, form, profit, cost, rng, n_sim=4000, batch=500):
    today = (q @ profit).argmax()
    gain_table = profit - profit[:, [today]]
    M = form.max() + 1
    prior_form = np.bincount(form, q, M)
    gains, info, post_form, true_form, ess = [], [], [], [], []
    for start in range(0, n_sim, batch):
        n = min(batch, n_sim - start)
        truth, Y = simulate_results(X, noise, q, n, rng)
        W, loglik, log_ev = update_weights(Y, X, noise, q)
        gains.append((W @ gain_table).max(1))
        info.append(loglik[np.arange(n), truth] - log_ev)
        post_form.append(np.stack([W[:, form == m].sum(1) for m in range(M)], 1))
        true_form.append(form[truth])
        ess.append(1 / (W**2).sum(1))
    gains, info, ess = map(np.concatenate, (gains, info, ess))
    post_form, true_form = np.concatenate(post_form), np.concatenate(true_form)
    return {
        "evoi": gains.mean(),
        "evoi_se": gains.std() / np.sqrt(n_sim),
        "cost": cost,
        "net": gains.mean() - cost,
        "eig": info.mean(),
        "eig_form": entropy(prior_form) - entropy(post_form).mean(),
        "p_correct_form": (post_form.argmax(1) == true_form).mean(),
        "confusion": np.stack([post_form[true_form == m].mean(0) for m in range(M)]),
        "share_low_ess": (ess < 50).mean(),
    }


def eig_gaussian(s, sigma):
    return 0.5 * np.log1p((s / sigma) ** 2)
```

| Argument | Shape and meaning |
| --- | --- |
| `X` | (draws, outcomes): predictions of all models, stacked |
| `noise` | (outcomes,): standard error of each outcome |
| `q` | (draws,): starting weight of each draw, summing to 1 |
| `form` | (draws,): which model each draw came from, 0 to M − 1. All zeros for Part A |
| `profit` | (draws, budgets): yearly profit |
| `cost` | Cost of the test |

### Simulated market for phase 4

Fit each model with `GeometricAdstock(l_max=6)`, an intercept prior of Normal(0.6, 0.15), 4 chains, 2,000 tuning steps, 1,500 draws, `target_accept=0.98` and the nutpie sampler. Money is in thousands.

```python
def simulate_history(n=130):
    rng = np.random.default_rng(7)
    mean = np.array([10, 35, 55.0])
    spend = np.clip(mean * (1 + 0.18 * rng.standard_normal((n, 3))), 0.3 * mean, None)
    beta, k, alpha = [45, 110, 150], [12, 38, 50], [0.2, 0.4, 0.5]
    sales = 300 + 10 * rng.standard_normal(n)
    for i in range(3):
        w = alpha[i] ** np.arange(6)
        x = np.convolve(spend[:, i], w / w.sum())[:n]
        sales += beta[i] * np.tanh(x / k[i] / 2)
    df = pd.DataFrame(spend, columns=["A", "B", "C"])
    df["date"] = pd.date_range("2024-06-03", periods=n, freq="W-MON")
    return df, pd.Series(sales, name="y")
```

## What each source contributes

| Source | What it adds | Used in |
| --- | --- | --- |
| [pymc-marketing lift test notebook](https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_roas_experimentation.html) | Simulate results from posterior draws and reweight with Pareto smoothing, without refitting. It stops at ROAS uncertainty, so profit and cost are new here | Engine, Part A |
| [mmm-framework docs](https://redam94.github.io/mmm-framework/measurement-calibration.html) | EVOI by re-optimising the budget after each simulated result, and the closed-form EIG. Reference only: development is closed after version 1.5.0 | Part A |
| [Hainy et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924111) | Choosing tests that separate models by how often a classifier picks the right one, when the likelihood is hard to compute | Part B fallback |
| [Dew et al. 2024](https://arxiv.org/abs/2408.07678) | The maximal separation and seesaw spend patterns, for telling saturation from drifting effectiveness | Part B, second case |
| [Chen and Lim 2026](https://arxiv.org/abs/2611.06111) (abstract only) | Choosing MMM specifications by experiment recovers ROAS better than choosing by fit, even with imprecise experiments | Part B, step 2 |
| [Meridian full-funnel docs](https://developers.google.com/meridian/docs/advanced-modeling/full-funnel) | How a mediator can also be a confounder (their example is brand search volume), and how two linked models handle it | Part B, first case |
| [Strong et al. 2015](https://eprints.whiterose.ac.uk/id/eprint/87841) (abstract only) | A regression method for EVOI that needs no posterior updating | Backup if reweighting proves unreliable |

Related work to track: an open [pymc-marketing pull request](https://github.com/pymc-labs/pymc-marketing/pull/2356) adds an experiment designer. Its September 2026 review says it scores only detectability and cost efficiency, so EVOI and model form are not covered.

## Limits

- **A wrong MMM gives wrong scores.** Part B helps only if a better model is on the list.
- **Each test is scored alone.** Two tests that pay off only together will look too weak.
- **Carryover is only partly covered.** The ramp-up is in the predictions, and the sales that change after the test are in the cost. A real test’s analysis would have to measure the test weeks only.
- **The total budget is fixed.** The scores don’t say whether to spend more overall.

## Open decisions

Each has a default, so work can start before they are settled.

- [ ] **Location.** Default: a subpackage in `mmm-botorch`. Alternative: its own repo.
- [ ] **Real test noise.** Default: a reference σ per outcome, scaled for test length and region share as in Part A. Needed: past geo data to estimate σ directly.
- [ ] **Mediator volume by region.** Is the possible mediator’s volume available each week, separately from its spend? Without it, a link test loses most of its power.
- [ ] **Smallest mediator effect that matters.** What share of B’s volume must A drive before budget would move? Default: 10%.
- [ ] **Ranking rule.** Default: net value. Alternative: the weighted score from the mmm-framework docs, which blends EIG and EVOI but gives no recommended weights.
- [ ] **Fading evidence.** Default: off, with net value at a 52-week half-life shown next to it. mmm-framework assumes a half-life of 26 to 52 weeks, which would cut EVOI by roughly 30% to 45%.
- [ ] **Mediator budget.** Is the mediator’s spend a choice, or does it follow demand? Default: treat it as a capped budget the optimiser can move.

## Results so far

Built on the `test-selection` branch. Expected values are from the tables above.

- **Phase 1:** every exact check passes, with plain and with smoothed weights. EVOI is 3.60 (expected 3.568) and 1.35 (1.342), and EIG is 0.806 (0.805).
- **Phase 2:** passes.
- **Phase 3:** passes. Lifts match pymc-marketing within 1.3%. There is one profit function, in torch, so there is no NumPy version to compare it with.
- **Phase 4:** mostly reproduced. The top two tests, the only two worth running and the last one are as expected. “Pause B” and “Double B” swap places. They are near-ties: 0.2k and 1.0k apart with two fit seeds, against 1.2k expected. EVOI is within 2k for every test with one seed. With the other, “Pause A” is 2.5k off (15.9 against 13.4).
- **Unreliable weights:** about 4% to 9% of simulated results for full pauses have k-hat above 0.7. Two of them were checked with a real refit. The lift was right both times, but in one the gain was 12.2k by reweighting and 4.7k after the refit. EVOI for full pauses is probably a little high.
- **Phase 5:** passes, and so does the random forest check.
- **Phase 6:** the true model reaches 0.9 as often as expected, within three points.
- **Phase 7:** keep EVOI. The simple rule captured 44% (pausing the channel) or 29% (doubling it) of EVOI’s gain, against the 95% needed to prefer it.

With the ramp-up included, the same market ranks the tests differently (k):

| Test | EVOI | Cost | Net | Net against moving now |
| --- | --- | --- | --- | --- |
| Double A | 24.7 | −3.0 | 27.7 | 23.5 |
| Cut C by 40% | 9.5 | −5.4 | 14.9 | 10.7 |
| Pause C | 7.1 | 3.1 | 4.0 | −0.2 |
| Pause A | 15.3 | 19.6 | −4.3 | −8.5 |
| Pause B | 3.5 | 8.8 | −5.4 | −9.6 |
| Double B | 9.6 | 19.9 | −10.3 | −14.5 |
| Double C | 4.2 | 33.3 | −29.2 | −33.4 |

The benchmark, over 200 markets. Gains are true yearly profit over running no test, after test costs, in weeks of total ad spend, with one standard error:

| Rule | All markets | MMM right (100) | Wrong curve (50) | Hidden driver (50) | Worse than no test |
| --- | --- | --- | --- | --- | --- |
| EVOI minus cost | 0.48 ± 0.10 | 0.40 ± 0.11 | 0.61 ± 0.19 | 0.51 ± 0.25 | 29% |
| Simple rule, pause | 0.21 ± 0.14 | 0.10 ± 0.09 | −0.18 ± 0.24 | 0.83 ± 0.44 | 48% |
| Simple rule, double | 0.14 ± 0.09 | −0.10 ± 0.06 | 0.05 ± 0.13 | 0.70 ± 0.30 | 59% |

- The lead over pausing is 0.27 ± 0.14, with a 90% interval for the simple rule’s share of −1% to 91%. About half of that lead comes from cheaper tests, not better information. The lead over doubling is 0.34 ± 0.11.
- With a hidden driver of spend and sales, EVOI has no clear edge.
- EVOI recommended a test in every market, and its predicted net value did not tell good markets from bad ones (correlation −0.07 with the true gain). Use it to choose between tests, not as a forecast of profit.
- Two markets had more than 1% divergences. Without them the result is the same.
- Every test ran 4 weeks in 30% of the market. Weights were not smoothed, and each updated model was a real refit with the test in the likelihood.

Not built:

- The link strength in `MediatorModel` is an input. Nothing estimates it from data yet.
- The maximal separation and seesaw patterns can be scored with `Cell`, but nothing generates them, and there is no model of drifting effectiveness.
- The refit through `add_lift_test_measurements` compares a result with the settled lift, so it suits long tests.
