"""EVOI, EIG and a simple rule each pick one geo test. Which leads to the best budget?

The MMM matches the world: every true market is a draw from the MMM's own priors, and
its sales come from the MMM's own formula. See `notebooks/evoi_and_eig.py`.

Run with `python -m mmm_botorch.test_selection.experiment`.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import arviz as az
import numpy as np
import nutpie
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import torch
from pymc_extras.prior import Prior

from mmm_botorch.model import _compiled, build_mmm
from mmm_botorch.simulator import L_MAX
from mmm_botorch.test_selection.budgets import best_budget, budget_list, random_budgets
from mmm_botorch.test_selection.engine import score_test
from mmm_botorch.test_selection.geo_test import GeoTest, MMMDraws

# Spend is in weekly ad budgets, sales in typical weeks of sales.
CONFIG = {
    "channels": 4,
    "history_weeks": 52,
    "test_weeks": 4,
    "region_share": 0.2,
    "mde": 0.10,
    "se_per_mde": 1 / 2.8,  # 80% power, 5% two-sided significance
    "levels": [0.0, 0.5, 1.5, 2.0],
    "max_change": 0.6,
    "margin": 2.0,  # a week of sales earns twice the weekly ad budget before ads
}
CHANNELS = [f"x{i + 1}" for i in range(CONFIG["channels"])]

# The market is drawn from these, and the MMM is fitted with them.
INTERCEPT = (0.2, 0.04)  # normal
LAM = (np.log(3.5), 0.8)  # lognormal
BETA = (4.0, 8.0)  # gamma: shape, rate
ALPHA = (1.0, 3.0)  # beta
NOISE = (np.log(0.05), 0.3)  # lognormal, weekly sales noise
PRIORS = {
    "intercept": Prior("Normal", mu=INTERCEPT[0], sigma=INTERCEPT[1]),
    "saturation_lam": Prior("LogNormal", mu=LAM[0], sigma=LAM[1], dims="channel"),
    "saturation_beta": Prior("Gamma", alpha=BETA[0], beta=BETA[1], dims="channel"),
    "adstock_alpha": Prior("Beta", alpha=ALPHA[0], beta=ALPHA[1], dims="channel"),
    "likelihood": Prior(
        "Normal",
        sigma=Prior("LogNormal", mu=NOISE[0], sigma=NOISE[1]),
        dims="date",
    ),
}


def as_draws(height, lam, alpha, today):
    height, lam, alpha = (torch.from_numpy(x) for x in (height, lam, alpha))
    return MMMDraws(height, lam, alpha, today, CONFIG["margin"])


def make_market(seed):
    """The truth, and its sales in the history plus four more normal weeks."""
    rng, d = np.random.default_rng(seed), len(CHANNELS)
    weeks = CONFIG["history_weeks"] + CONFIG["test_weeks"]
    today = np.maximum(rng.dirichlet(np.full(d, 4)), 0.05)
    today /= today.sum()
    truth = as_draws(
        rng.gamma(BETA[0], 1 / BETA[1], (1, d)),
        rng.lognormal(*LAM, (1, d)),
        rng.beta(*ALPHA, (1, d)),
        today,
    )
    intercept, sd = rng.normal(*INTERCEPT), rng.lognormal(*NOISE)
    spend = today * np.exp(0.3 * rng.standard_normal((weeks, d)))
    weights = truth.alpha.numpy() ** np.arange(L_MAX)[:, None]
    weights /= weights.sum(0)
    # Like the MMM: no ads before the first week.
    before = np.vstack([np.zeros((L_MAX - 1, d)), spend])
    carried = sum(
        weights[lag] * before[L_MAX - 1 - lag : len(before) - lag]
        for lag in range(L_MAX)
    )
    mean = intercept + truth.sales(torch.from_numpy(carried)[:, None])[:, 0].numpy()
    data = pd.DataFrame(spend, columns=CHANNELS)
    data["date"] = pd.date_range("2024-01-01", periods=weeks, freq="7D")
    data["sales"] = mean + sd * rng.standard_normal(weeks)
    return truth, data, {"intercept": intercept, "sd": sd, "mean": mean}


def build(data, today):
    """The MMM, with room for one test result in the likelihood."""
    mmm = build_mmm(data, CHANNELS, 1.0, 1.0, PRIORS)

    def parameter(name):
        variable = mmm.model[name]
        return getattr(variable, "values", variable)

    n = CONFIG["test_weeks"]
    with mmm.model:
        today = pm.Data("test_today", today)
        change = pm.Data("test_change", np.zeros((n, len(CHANNELS))))
        # Without a test, the standard error is so large that the result says nothing.
        lift, sigma = pm.Data("test_lift", 0.0), pm.Data("test_sigma", 1e6)
        lam, beta = parameter("saturation_lam"), parameter("saturation_beta")
        weights = parameter("adstock_alpha") ** np.arange(L_MAX)[:, None]
        weights = weights / weights.sum(0)
        effective = [
            sum(weights[lag] * change[week - lag] for lag in range(week + 1))
            for week in range(n)
        ]
        during = pt.tanh(lam * (today + pt.stack(effective)) / 2)
        predicted = (beta * (during - pt.tanh(lam * today / 2))).sum(1).mean()
        pm.Normal("test", predicted, sigma, observed=lift)
    return mmm


def fit(data, today, seed, test=None):
    """Posterior draws, divergences and the largest r-hat."""
    mmm = build(data, today)
    if test:
        geo_test, lift, sigma = test
        change = np.zeros((geo_test.weeks, len(CHANNELS)))
        change[:, geo_test.channel] = (geo_test.level - 1) * today[geo_test.channel]
        with mmm.model:
            pm.set_data({"test_change": change, "test_lift": lift, "test_sigma": sigma})
    names = [variable.name for variable in mmm.model.free_RVs]
    trace = nutpie.sample(
        _compiled(mmm, names, ("geo test",)),
        draws=500,
        tune=500,
        chains=4,
        cores=4,
        target_accept=0.95,
        seed=seed,
        progress_bar=False,
    )
    posterior = trace["posterior"].to_dataset()[names].load()
    stacked = posterior.stack(sample=("chain", "draw"))

    def draws(name):
        return np.array(stacked[name].transpose("sample", "channel").values, float)

    model = as_draws(
        draws("saturation_beta"),
        draws("saturation_lam"),
        draws("adstock_alpha"),
        today,
    )
    rhat = az.rhat(posterior)
    return (
        model,
        int(trace["sample_stats"]["diverging"].sum()),
        max(float(rhat[name].max()) for name in names),
    )


def run_market(seed):
    truth, data, _ = make_market(seed)
    today = truth.current
    history = data.iloc[: CONFIG["history_weeks"]]
    low, high = 1 - CONFIG["max_change"], 1 + CONFIG["max_change"]
    bounds = torch.from_numpy(np.stack([low * today, high * today]))
    starts = random_budgets(bounds, 1.0, 300, seed)

    def choose(model):
        """The budget with the highest expected profit."""
        weights = torch.full((len(model.lam),), 1 / len(model.lam), dtype=torch.float64)
        return best_budget(model.profit_torch, weights, bounds, 1.0, starts).numpy()

    # 1. Fit the MMM to one year, and score every test.
    model, divergences, rhat = fit(history, today, seed)
    sigma = CONFIG["mde"] * CONFIG["se_per_mde"] * history["sales"].mean()
    tests = [
        GeoTest(channel, level, CONFIG["test_weeks"], CONFIG["region_share"])
        for channel in range(len(CHANNELS))
        for level in CONFIG["levels"]
    ]
    lifts = [model.lift(test) for test in tests]
    profit = model.profit(budget_list(model, lifts, sigma, bounds, seed=seed))
    scores = []
    for test, lift in zip(tests, lifts, strict=True):
        # The same imagined worlds for every test, so they compare fairly.
        score = score_test(lift, sigma, profit, np.random.default_rng(0))
        cost = model.cost(test)
        scores.append(
            {
                "seed": seed,
                "channel": CHANNELS[test.channel],
                "level": test.level,
                "evoi": score["evoi"],
                "evoi_se": score["evoi_se"],
                "cost": cost,
                "net": score["evoi"] - cost,
                "eig": score["eig"],
                "lift": lift.mean(),
                "lift_sd": lift.std(),
                "true_lift": truth.lift(test)[0],
                "sigma": sigma,
            }
        )
    scores = pd.DataFrame(scores)

    # 2. Each rule picks one test.
    uncertainty = model.channel_sales(torch.from_numpy(today)).numpy().std(0)
    picks = {
        "evoi": tests[scores["net"].idxmax()],
        "eig": tests[scores["eig"].idxmax()],
        "simple": tests[
            [(t.channel, t.level) for t in tests].index((uncertainty.argmax(), 0.0))
        ],
    }

    # 3. Every arm refits on 56 weeks. The test arms also see their lift.
    luck = np.random.default_rng([seed, 1]).standard_normal()  # the same for each rule
    fitted = {}
    for test in (None, *picks.values()):
        if test in fitted:
            continue
        result = (test, truth.lift(test)[0] + sigma * luck, sigma) if test else None
        updated, bad, worst = fit(data, today, seed, result)
        divergences, rhat = divergences + bad, max(rhat, worst)
        fitted[test] = choose(updated)

    # 4. Score each budget with the truth.
    arms = {"no test": fitted[None]} | {rule: fitted[t] for rule, t in picks.items()}
    arms |= {"today": today, "one year": choose(model), "best": choose(truth)}
    media = truth.sales(torch.from_numpy(today)).item()
    rows = []
    for arm, budget in arms.items():
        test = picks.get(arm)
        rows.append(
            {
                "seed": seed,
                "arm": arm,
                "profit": truth.profit(budget[None])[0, 0],
                "cost": truth.cost(test) if test else 0.0,
                "channel": CHANNELS[test.channel] if test else None,
                "level": test.level if test else np.nan,
                **{f"budget_{c}": b for c, b in zip(CHANNELS, budget, strict=True)},
                "media_share": media / data["sales"].mean(),
                "divergences": divergences,
                "max_rhat": rhat,
            }
        )
    return pd.DataFrame(rows), scores


def run(out, markets, jobs):
    out.mkdir(parents=True, exist_ok=True)
    config = json.dumps(CONFIG | {"markets": markets}, indent=2)
    (out / "config.json").write_text(config + "\n")
    done = {}
    with ProcessPoolExecutor(
        jobs, initializer=torch.set_num_threads, initargs=(1,)
    ) as p:
        futures = {p.submit(run_market, seed): seed for seed in range(markets)}
        for future in as_completed(futures):
            done[futures[future]] = future.result()
            print(f"{len(done)} of {markets} markets", flush=True)
            for i, name in enumerate(("arms", "scores")):
                table = pd.concat([done[seed][i] for seed in sorted(done)])
                table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/test_selection"))
    parser.add_argument("--markets", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.markets, args.jobs)
