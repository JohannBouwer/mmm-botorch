"""Is EVOI worth it? Compare it with "test the channel with most uncertainty x budget".

Each rule picks one test (4 weeks, 30% of the market), sees a result from the true
market, refits the MMM, and moves the budget. The score is the true yearly profit of
that budget, minus what the test cost. In half of the markets the MMM is wrong.

    uv run python scripts/benchmark_test_selection.py --out results/benchmark.csv
"""

import argparse
import time
from pathlib import Path

import numpy as np
import nutpie
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import torch

from mmm_botorch.model import _compiled, build_mmm
from mmm_botorch.simulator import L_MAX
from mmm_botorch.test_selection.budgets import best_budget, random_budgets
from mmm_botorch.test_selection.designs import simple_test
from mmm_botorch.test_selection.models import PymcMarketingModel
from mmm_botorch.test_selection.noise import FixedNoise
from mmm_botorch.test_selection.select import rank, test_cost

WEEKS, TEST_WEEKS, MARGIN, MAX_CHANGE = 104, 4, 0.7, 0.6
KINDS = ["right", "wrong curve", "right", "confounder"]


class TrueMarket(PymcMarketingModel):
    """One draw: the truth. With `slope` above 1 its curves are S-shaped (Hill)."""

    slope = 1.0

    def channel_sales(self, spend):
        if self.slope == 1:
            return super().channel_sales(spend)
        powered = spend**self.slope
        return self.height * powered / (self.lam**self.slope + powered)


def make_market(seed):
    """The truth, its history and its test noise. Today's total spend is 1 per week."""
    rng, kind = np.random.default_rng(seed), KINDS[seed % 4]
    d = 3 + (seed // 4) % 3
    today = rng.dirichlet(np.full(d, 4))
    today = np.maximum(today, 0.05) / np.maximum(today, 0.05).sum()
    half = today * rng.lognormal(0, 0.5, d)  # spend at half of the largest effect
    slope = rng.uniform(1.5, 2.5) if kind == "wrong curve" else 1.0
    truth = TrueMarket(
        name=kind,
        curve="logistic",
        height=torch.ones(1, d, dtype=torch.float64),
        lam=torch.from_numpy((np.log(3) / half if slope == 1 else half)[None]),
        alpha=torch.from_numpy(rng.uniform(0.1, 0.6, (1, d))),
        l_max=L_MAX,
        channels=[f"x{i + 1}" for i in range(d)],
        current=today,
        margin=MARGIN,
    )
    truth.slope = slope
    sales_today = today * rng.lognormal(np.log(1.7), 0.4, d)
    truth.height = torch.from_numpy(sales_today) / truth.channel_sales(
        torch.from_numpy(today)
    )

    demand = rng.standard_normal(WEEKS)
    spread = rng.uniform(0.15, 0.4)
    log_spend = spread * rng.standard_normal((WEEKS, d))
    if kind == "confounder":
        log_spend[:, 0] = spread * (0.8 * demand + 0.6 * rng.standard_normal(WEEKS))
    spend = today * np.exp(log_spend)
    weights = truth.alpha.numpy() ** np.arange(L_MAX)[:, None]
    weights /= weights.sum(0)
    before = np.vstack([np.tile(today, (L_MAX - 1, 1)), spend])
    carried = sum(
        weights[lag] * before[L_MAX - 1 - lag : len(before) - lag]
        for lag in range(L_MAX)
    )
    media = truth.sales(torch.from_numpy(carried)[:, None])[:, 0].numpy()
    base = 2 * sales_today.sum()
    sales = base + media
    sales = sales + sales.mean() * rng.uniform(0.02, 0.04) * rng.standard_normal(WEEKS)
    if kind == "confounder":
        sales = sales + 0.05 * sales.mean() * demand
    history = pd.DataFrame(spend, columns=truth.channels)
    history["date"] = pd.date_range("2024-01-01", periods=WEEKS, freq="7D")
    history["sales"] = sales
    return (
        truth,
        history,
        FixedNoise({"sales": sales.mean() * rng.uniform(0.004, 0.015)}),
    )


def fit(history, truth, seed, test=None):
    """Posterior draws, with a test result in the likelihood if there is one.

    The likelihood always holds a test, so the model compiles once per channel count.
    Without a result its standard error is so large that it says nothing.
    """
    channels, scale = truth.channels, history["sales"].max()
    data = history.assign(sales=history["sales"] / scale)
    mmm = build_mmm(data, channels, 1.0, 1.0)
    change, lift, sigma = np.zeros((TEST_WEEKS, len(channels))), 0.0, 1e6
    if test:
        design, lift, sigma = test
        change = (design.cells[0].ratios(channels) - 1) * truth.current
        lift, sigma = lift / scale, sigma / scale

    def parameter(name):
        variable = mmm.model[name]
        return getattr(variable, "values", variable)

    with mmm.model:
        today = pm.Data("test_today", truth.current)
        change = pm.Data("test_change", change)
        lift, sigma = pm.Data("test_lift", lift), pm.Data("test_sigma", sigma)
        lam, beta = parameter("saturation_lam"), parameter("saturation_beta")
        weights = parameter("adstock_alpha") ** np.arange(L_MAX)[:, None]
        weights = weights / weights.sum(0)
        weeks = [
            sum(weights[lag] * change[week - lag] for lag in range(week + 1))
            for week in range(TEST_WEEKS)
        ]
        during = pt.tanh(lam * (today + pt.stack(weeks)) / 2)
        predicted = (beta * (during - pt.tanh(lam * today / 2))).sum(1).mean()
        pm.Normal("test", predicted, sigma, observed=lift)
    names = [variable.name for variable in mmm.model.free_RVs]
    trace = nutpie.sample(
        _compiled(mmm, names, ("benchmark", len(channels))),
        draws=500,
        tune=500,
        chains=4,
        cores=4,
        target_accept=0.95,
        seed=seed,
        progress_bar=False,
    )
    stacked = trace["posterior"].to_dataset().stack(sample=("chain", "draw"))

    def draws(name):
        return torch.from_numpy(
            np.array(stacked[name].transpose("sample", "channel").values, float)
        )

    return PymcMarketingModel(
        name="mmm",
        curve="logistic",
        height=draws("saturation_beta") * scale,
        lam=draws("saturation_lam"),
        alpha=draws("adstock_alpha"),
        l_max=L_MAX,
        channels=channels,
        current=truth.current,
        margin=MARGIN,
    ), int(trace["sample_stats"]["diverging"].sum())


def run_market(seed):
    started = time.time()
    truth, history, noise = make_market(seed)
    today, one = truth.current, np.ones(1)
    bounds = torch.from_numpy(np.stack([(1 - MAX_CHANGE), (1 + MAX_CHANGE)])[:, None])
    bounds = bounds * torch.from_numpy(today)
    starts = random_budgets(bounds, 1.0, 300, seed)

    def choose(model, weights=None):
        """The budget with the highest expected profit."""
        if weights is None:
            weights = np.full(len(model.lam), 1 / len(model.lam))
        weights = torch.from_numpy(weights)
        return best_budget(model.profit_torch, weights, bounds, 1.0, starts).numpy()

    def true_profit(budget):
        return truth.profit(budget[None])[0, 0]

    model, divergences = fit(history, truth, seed)
    designs = [
        simple_test(channel, level, TEST_WEEKS)
        for channel in truth.channels
        for level in (0.0, 0.5, 1.5, 2.0)
    ]
    budgets = [starts.numpy(), choose(model)[None]]
    # The best budget of single draws covers the corners that random budgets miss.
    for index in np.linspace(0, len(model.lam) - 1, 60).round().astype(int):
        budgets.append(choose(model, np.eye(1, len(model.lam), index)[0])[None])
    ranked = rank(
        designs,
        [model],
        noise,
        np.vstack(budgets),
        today,
        MARGIN,
        n_sim=1000,
        smooth=False,
    )
    effect = model.channel_sales(torch.from_numpy(today)).numpy()
    widest = truth.channels[effect.std(0).argmax()]  # sd of ROAS x budget
    picks = {
        "evoi": ranked["design"][0],
        "simple, pause": simple_test(widest, 0.0, TEST_WEEKS),
        "simple, double": simple_test(widest, 2.0, TEST_WEEKS),
    }
    no_test = true_profit(choose(model))
    row = {
        "seed": seed,
        "kind": truth.name,
        "channels": len(today),
        "best": true_profit(choose(truth)),
        "today": true_profit(today),
        "no test": no_test,
        "divergences": divergences,
        "best_net": ranked["net"][0],
    }
    luck = np.random.default_rng([seed, 1]).standard_normal()  # the same for each rule
    for rule, design in picks.items():
        sigma = noise.standard_errors(design)[0]
        lift = truth.predict(design)[0, 0] + sigma * luck
        updated, bad = fit(history, truth, seed, (design, lift, sigma))
        cost = test_cost([truth], design, one, today, MARGIN)
        row[rule] = true_profit(choose(updated)) - cost
        row |= {f"{rule}: test": str(design), f"{rule}: cost": cost}
        row["divergences"] += bad
    row["evoi, or no test"] = row["evoi"] if row["best_net"] > 0 else no_test
    return row | {"seconds": time.time() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markets", type=int, nargs=2, default=(0, 200))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    # Markets with the same number of channels share one compiled model.
    seeds = sorted(range(*args.markets), key=lambda seed: (seed // 4) % 3)
    rows = []
    for seed in seeds:
        rows.append(run_market(seed))
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(seed, round(rows[-1]["seconds"]), "s", flush=True)


if __name__ == "__main__":
    main()
