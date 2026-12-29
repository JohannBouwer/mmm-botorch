"""EVOI, EIG and a simple rule each pick one geo test. Which leads to the best budget?

The MMM matches the world: every true market is a draw from the MMM's own priors, and
its sales come from the MMM's own formula. The notebook `notebooks/evoi_and_eig.py`
reads the results.

    uv run python scripts/showcase_test_selection.py --markets 0 50 --part 0
    uv run python scripts/showcase_test_selection.py --join
"""

import argparse
import json
import time
from pathlib import Path

import arviz as az
import numpy as np
import nutpie
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import torch
from pymc_extras.prior import Prior
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.scaling import FixedScaling, Scaling

from mmm_botorch.model import _compiled
from mmm_botorch.simulator import L_MAX
from mmm_botorch.test_selection.budgets import (
    best_budget,
    budget_list,
    random_budgets,
)
from mmm_botorch.test_selection.designs import simple_test
from mmm_botorch.test_selection.models import PymcMarketingModel
from mmm_botorch.test_selection.noise import FixedNoise
from mmm_botorch.test_selection.select import rank, test_cost

OUT = Path(__file__).parents[1] / "notebooks" / "data" / "test_selection"
PARTS = Path(__file__).parents[1] / "results" / "showcase"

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
RULES = ["evoi", "eig", "simple"]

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


def as_model(name, height, lam, alpha, today):
    return PymcMarketingModel(
        name=name,
        curve="logistic",
        height=torch.from_numpy(height),
        lam=torch.from_numpy(lam),
        alpha=torch.from_numpy(alpha),
        l_max=L_MAX,
        channels=CHANNELS,
        current=today,
        margin=CONFIG["margin"],
    )


def make_market(seed):
    """The truth, and its sales in the history plus four more normal weeks."""
    rng, d = np.random.default_rng(seed), len(CHANNELS)
    weeks = CONFIG["history_weeks"] + CONFIG["test_weeks"]
    today = np.maximum(rng.dirichlet(np.full(d, 4)), 0.05)
    today /= today.sum()
    truth = as_model(
        "truth",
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
    mmm = MMM(
        date_column="date",
        target_column="sales",
        channel_columns=CHANNELS,
        adstock=GeometricAdstock(l_max=L_MAX),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            target=FixedScaling(dims=(), value=1.0),
            channel=FixedScaling(dims=(), value=1.0),
        ),
        model_config=PRIORS,
    )
    mmm.build_model(data[["date", *CHANNELS]], data["sales"])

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
        design, lift, sigma = test
        with mmm.model:
            change = (design.cells[0].ratios(CHANNELS) - 1) * today
            pm.set_data({"test_change": change, "test_lift": lift, "test_sigma": sigma})
    names = [variable.name for variable in mmm.model.free_RVs]
    trace = nutpie.sample(
        _compiled(mmm, names, ("showcase",)),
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

    model = as_model(
        "mmm",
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
    started, one = time.time(), np.ones(1)
    truth, data, _ = make_market(seed)
    today, n_test = truth.current, CONFIG["test_weeks"]
    history = data.iloc[: CONFIG["history_weeks"]]
    low, high = 1 - CONFIG["max_change"], 1 + CONFIG["max_change"]
    bounds = torch.from_numpy(np.stack([low * today, high * today]))
    starts = random_budgets(bounds, 1.0, 300, seed)

    def choose(model):
        """The budget with the highest expected profit."""
        weights = torch.full((len(model.lam),), 1 / len(model.lam), dtype=torch.float64)
        return best_budget(model.profit_torch, weights, bounds, 1.0, starts).numpy()

    def true_profit(budget):
        return truth.profit(budget[None])[0, 0]

    # 1. Fit the MMM to one year, and score every test.
    model, divergences, rhat = fit(history, today, seed)
    sigma = CONFIG["mde"] * CONFIG["se_per_mde"] * history["sales"].mean()
    # `FixedNoise` starts from 30% of the market, and here the error is set directly.
    noise = FixedNoise({"sales": sigma / np.sqrt(0.3 / CONFIG["region_share"])})
    designs = {
        (channel, level): simple_test(channel, level, n_test, CONFIG["region_share"])
        for channel in CHANNELS
        for level in CONFIG["levels"]
    }
    q = np.full(len(model.lam), 1 / len(model.lam))
    tests = [(model.predict(d), noise.standard_errors(d)) for d in designs.values()]
    budgets = budget_list(
        [model], tests, q, today, CONFIG["max_change"], n_optimised=160, seed=seed
    )
    ranked = rank(
        list(designs.values()),
        [model],
        noise,
        budgets,
        today,
        CONFIG["margin"],
        n_sim=2000,
        smooth=False,
    ).set_index("design")
    effect = model.channel_sales(torch.from_numpy(today)).numpy()
    scores = pd.DataFrame(
        [
            {
                "seed": seed,
                "channel": channel,
                "level": level,
                **ranked.loc[design, ["evoi", "evoi_se", "cost", "net", "eig"]],
                "lift": model.predict(design).mean(),
                "lift_sd": model.predict(design).std(),
                "true_lift": truth.predict(design)[0, 0],
                "sigma": sigma,
                "effect_sd": effect[:, CHANNELS.index(channel)].std(),
            }
            for (channel, level), design in designs.items()
        ]
    )

    # 2. Each rule picks one test.
    picks = {
        "evoi": tuple(scores.loc[scores["net"].idxmax(), ["channel", "level"]]),
        "eig": tuple(scores.loc[scores["eig"].idxmax(), ["channel", "level"]]),
        "simple": (CHANNELS[effect.std(0).argmax()], 0.0),
    }

    # 3. Every arm refits on 56 weeks. The test arms also see their lift.
    updated, bad, worst = fit(data, today, seed)
    divergences, rhat = divergences + bad, max(rhat, worst)
    arms = {"no test": choose(updated)}
    luck = np.random.default_rng([seed, 1]).standard_normal()  # the same for each rule
    fitted, costs = {}, {}
    for rule, pick in picks.items():
        design = designs[pick]
        if pick not in fitted:
            lift = truth.predict(design)[0, 0] + sigma * luck
            updated, bad, worst = fit(data, today, seed, (design, lift, sigma))
            divergences, rhat = divergences + bad, max(rhat, worst)
            fitted[pick] = choose(updated)
        arms[rule] = fitted[pick]
        costs[rule] = test_cost([truth], design, one, today, CONFIG["margin"])

    # 4. Score each budget with the truth.
    arms |= {"today": today, "one year": choose(model), "best": choose(truth)}
    media = truth.sales(torch.from_numpy(today)).item()
    rows = []
    for arm, budget in arms.items():
        channel, level = picks.get(arm, (None, np.nan))
        rows.append(
            {
                "seed": seed,
                "arm": arm,
                "profit": true_profit(budget),
                "cost": costs.get(arm, 0.0),
                "channel": channel,
                "level": level,
                **{f"budget_{c}": b for c, b in zip(CHANNELS, budget, strict=True)},
                "media_share": media / data["sales"].mean(),
                "divergences": divergences,
                "max_rhat": rhat,
                "seconds": time.time() - started,
            }
        )
    return pd.DataFrame(rows), scores


def join():
    """Puts the parts together where the notebook reads them."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("arms", "scores"):
        parts = [pd.read_csv(file) for file in sorted(PARTS.glob(f"{name}_*.csv"))]
        table = pd.concat(parts, ignore_index=True).sort_values("seed", kind="stable")
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
    markets = int(table["seed"].nunique())
    config = json.dumps(CONFIG | {"markets": markets}, indent=2)
    (OUT / "config.json").write_text(config + "\n")
    print(markets, "markets saved in", OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markets", type=int, nargs=2, default=(0, 200))
    parser.add_argument("--part", default="0")
    parser.add_argument("--join", action="store_true")
    args = parser.parse_args()
    if args.join:
        return join()
    PARTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    arms, scores = [], []
    for seed in range(*args.markets):
        rows, table = run_market(seed)
        arms.append(rows)
        scores.append(table)
        pd.concat(arms).to_csv(PARTS / f"arms_{args.part}.csv", index=False)
        pd.concat(scores).to_csv(PARTS / f"scores_{args.part}.csv", index=False)
        print(seed, round(rows["seconds"].iloc[0]), "s", flush=True)


if __name__ == "__main__":
    main()
