import numpy as np
import pandas as pd
import pymc as pm
import torch
from conftest import SALES, UNIT

from mmm_botorch import model
from mmm_botorch.metrics import beliefs, best_spend
from mmm_botorch.model import FitSettings, ProfitDraws, build_mmm, fit_mmm
from mmm_botorch.simulator import make_market


def test_profit_matches_the_simulator(certain, market):
    shares = np.array([[0.2, 0.5, 0.3, 0.4]])
    held = np.tile(shares * UNIT, (20, 1))
    settled = market.truth.media_response(held, market.past_spend)[-1]
    ours = certain.profit(torch.from_numpy(shares)).mean() * SALES
    np.testing.assert_allclose(ours, settled - shares.sum() * UNIT, rtol=1e-4)

    first = market.truth.media_response(shares * UNIT, market.past_spend)[0]
    ours = (certain.sales(torch.from_numpy(shares)) - 0.6).mean() * SALES
    np.testing.assert_allclose(ours, first, rtol=1e-4)


def test_fits_and_draws():
    market = make_market(0)
    first, channels, past = market.history, market.channels, market.past_spend
    spend = np.array([10_000.0, 40_000.0, 20_000.0, 30_000.0])
    longer = pd.concat([first, market.step(spend)], ignore_index=True)
    scale = float(first["sales"].max())
    settings = FitSettings(draws=50, tune=100, chains=2, target_accept=0.8)

    def fit(data):
        return fit_mmm(data, channels, 1e5, scale, settings, seed=1)[0]

    # A reused compiled model gives the same draws as a fresh one.
    old = fit(first)
    reused = fit(longer)
    model._COMPILED.clear()
    fresh = fit(longer)
    for name in fresh:
        np.testing.assert_allclose(reused[name], fresh[name], rtol=1e-6)
    assert not np.allclose(old["y_sigma"], reused["y_sigma"])

    # Our expected sales in the last week are those of the MMM itself.
    with build_mmm(longer, channels, 1e5, scale).model:
        name = "channel_contribution"
        media = pm.compute_deterministics(fresh, var_names=[name], progressbar=False)
    expected = media[name].isel(date=-1).sum("channel") + fresh.intercept_contribution
    draws = ProfitDraws(fresh, past, 1e5, scale, UNIT)
    ours = draws.sales(torch.from_numpy(spend / UNIT))
    expected = expected.stack(sample=("chain", "draw")).values
    np.testing.assert_allclose(ours, expected, rtol=1e-9)

    # Beliefs centred on the truth report it back, without uncertainty.
    truth, exact = market.truth, old.copy(deep=True)
    exact["saturation_lam"][:] = truth.lam * 1e5
    exact["saturation_beta"][:] = truth.beta / scale
    exact["intercept_contribution"][:] = truth.baseline / scale
    row = beliefs(exact, truth, 1e5, scale)
    assert row["kpi_sd"] < 1
    best = best_spend(truth.lam, truth.beta).sum()
    np.testing.assert_allclose(row["best_total_q05"], best)
    np.testing.assert_allclose(row["best_total_q95"], best)


def test_best_spend_is_the_maximum():
    for seed in range(4):
        truth = make_market(seed).truth
        best = best_spend(truth.lam, truth.beta)

        def profit(spend, truth=truth):
            return (truth.beta * np.tanh(truth.lam * spend / 2) - spend).sum()

        for step in np.vstack([np.eye(4), -np.eye(4)]) * 1_000:
            assert profit(best + step) < profit(best)
    assert best_spend(np.array([1e-5]), np.array([1e5])) == 0  # never pays
