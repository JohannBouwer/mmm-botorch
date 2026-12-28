"""Rank tests before they run, and update the models after a real result."""

import numpy as np
import pandas as pd

from mmm_botorch.test_selection.designs import Cell, Design
from mmm_botorch.test_selection.engine import (
    score_design,
    simulate_results,
    update_weights,
)

WEEKS_PER_YEAR = 52
AFTER_TEST = (1.0,) * 12


def pool(models, budgets, probabilities=None):
    """Starting weights, model index and yearly profit of all draws, stacked."""
    profits = [model.profit(budgets) for model in models]
    if probabilities is None:
        probabilities = np.full(len(models), 1 / len(models))
    sizes = [len(profit) for profit in profits]
    q = np.repeat(np.divide(probabilities, sizes), sizes)
    return q, np.repeat(np.arange(len(models)), sizes), np.vstack(profits)


def predict_all(models, design):
    return np.vstack([model.predict(design) for model in models])


def test_cost(models, design, q, current, margin):
    """Extra spend minus the margin on the extra sales, during the test and after it.

    Weeks at today's spend follow the test, so sales that carryover delays still count.
    """
    channels, cost = models[0].channels, 0.0
    for cell in design.cells:
        changes = tuple((c, (*weekly, *AFTER_TEST)) for c, weekly in cell.changes)
        longer = Cell(changes, cell.region_share)
        lift = q @ predict_all(models, Design((longer,)))[:, 0]
        extra_spend = ((cell.ratios(channels) - 1) @ current).sum()
        cost += cell.region_share * (extra_spend - margin * lift * longer.weeks)
    return cost


test_cost.__test__ = False  # not a pytest test


def fading_factor(half_life):
    """Share of the yearly gain left if a result loses half its value in this time."""
    x = np.log(2) * WEEKS_PER_YEAR / half_life
    return -np.expm1(-x) / x


def rank(
    designs,
    models,
    noise_model,
    budgets,
    current,
    margin,
    probabilities=None,
    half_life=None,
    seed=0,
    **settings,
) -> pd.DataFrame:
    """One row per design, best net value first.

    `net_vs_moving_now` subtracts what the best current budget would already earn in
    the same weeks and regions. If it is negative, changing the budget beats testing.
    """
    current = np.asarray(current, float)
    q, form, profit = pool(models, budgets, probabilities)
    today = q @ np.vstack([model.profit(current[None]) for model in models])[:, 0]
    move_now = max((q @ profit).max() - today, 0) / WEEKS_PER_YEAR
    keep = fading_factor(half_life) if half_life else 1.0
    rows = []
    for design in designs:
        score = score_design(
            predict_all(models, design),
            noise_model.standard_errors(design),
            q,
            form,
            profit,
            test_cost(models, design, q, current, margin),
            np.random.default_rng(seed),
            **settings,
        )
        exposure = sum(cell.weeks * cell.region_share for cell in design.cells)
        net = keep * score["evoi"] - score["cost"]
        rows.append(
            {
                "test": str(design),
                "design": design,
                **score,
                "net": net,
                "net_52w_half_life": fading_factor(52) * score["evoi"] - score["cost"],
                "net_vs_moving_now": net - move_now * exposure,
                "recommended": net > 0,
            }
        )
    return pd.DataFrame(rows).sort_values("net", ascending=False, ignore_index=True)


def update_models(predictions, result, noise, probabilities=None, n_sim=2000, seed=0):
    """Model probabilities after a real result, and whether any model fits it.

    `predictions` holds one (draws, outcomes) array per model, from before the test.
    `surprise` is how often each model produces a result at least as unlikely as this
    one. If it is below 5% for every model, none of them fits.
    """
    n = len(predictions)
    prior = np.full(n, 1 / n) if probabilities is None else np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    result = np.atleast_2d(np.asarray(result, float))
    evidence, surprise = [], []
    for X in predictions:
        q = np.full(len(X), 1 / len(X))
        _, _, observed = update_weights(result, X, noise, q)
        simulated = np.concatenate(
            [
                update_weights(simulate_results(X, noise, q, 100, rng)[1], X, noise, q)[
                    2
                ]
                for _ in range(n_sim // 100)
            ]
        )
        evidence.append(observed[0])
        surprise.append((simulated <= observed[0]).mean())
    with np.errstate(divide="ignore"):
        log_posterior = np.log(prior) + evidence
    posterior = np.exp(log_posterior - log_posterior.max())
    return {
        "probabilities": posterior / posterior.sum(),
        "surprise": np.array(surprise),
        "some_model_fits": max(surprise) >= 0.05,
    }


def lift_test_row(cell, lift, sigma, channels, current) -> pd.DataFrame:
    """A one-channel sales result, for `mmm.add_lift_test_measurements` and a refit.

    pymc-marketing compares it with the settled lift, so use tests that ran long enough
    for carryover to build up.
    """
    ((channel, weekly),) = cell.changes
    x = current[channels.index(channel)]
    return pd.DataFrame(
        {
            "channel": [channel],
            "x": [x],
            "delta_x": [(np.mean(weekly) - 1) * x],
            "delta_y": [lift],
            "sigma": [sigma],
        }
    )
