from statistics import NormalDist

import numpy as np
import pymc as pm
import pytest
import torch

from mmm_botorch.test_selection.budgets import budget_list
from mmm_botorch.test_selection.engine import score_test
from mmm_botorch.test_selection.experiment import CHANNELS, build, make_market
from mmm_botorch.test_selection.geo_test import GeoTest, MMMDraws

TODAY = np.array([0.1, 0.35, 0.55])


@pytest.fixture(scope="module")
def model():
    rng, size = np.random.default_rng(0), (200, 3)
    return MMMDraws(
        height=torch.from_numpy([0.45, 1.1, 1.5] * rng.lognormal(0, 0.3, size)),
        lam=torch.from_numpy(rng.lognormal(0, 0.3, size) / [0.12, 0.38, 0.5]),
        alpha=torch.from_numpy(rng.beta(4, 6, size)),
        current=TODAY,
        margin=0.7,
    )


@pytest.mark.parametrize(
    "mean, noise, evoi",
    [
        (0, 5, 3.568),
        (6, 5, 1.342),  # a clear favourite leaves less to gain
        (0, 0.05, 3.99),  # a perfect test
        (0, 1e5, 0),  # a useless one
    ],
)
def test_matches_known_answers(mean, noise, evoi):
    """Two budgets earn 0 and theta, with theta ~ N(mean, 10^2) measured directly."""
    middles = (np.arange(2000) + 0.5) / 2000
    theta = np.array([NormalDist(mean, 10).inv_cdf(p) for p in middles])
    profit = np.stack([np.zeros(2000), theta], 1)
    score = score_test(theta, noise, profit, np.random.default_rng(0), n_sim=20_000)
    assert score["evoi"] == pytest.approx(evoi, abs=0.15)
    if noise > 1:  # with 2000 draws, EIG can't exceed log(2000)
        exact = 0.5 * np.log1p((10 / noise) ** 2)
        assert score["eig"] == pytest.approx(exact, abs=0.02)


def test_budgets_keep_the_total_and_the_limits(model):
    bounds = torch.from_numpy(np.stack([0.4 * TODAY, 1.6 * TODAY]))
    lifts = [model.lift(GeoTest(0, 0.0))]
    budgets = budget_list(model, lifts, 0.03, bounds, n_random=50, n_optimised=5)
    assert budgets.shape == (56, 3)
    np.testing.assert_allclose(budgets.sum(1), 1)
    assert (np.abs(budgets / TODAY - 1) <= 0.6 + 1e-6).all()


def test_lifts_have_the_right_sign_and_build_up(model):
    for channel in range(3):
        assert (model.lift(GeoTest(channel, 0.0)) < 0).all()
        assert (model.lift(GeoTest(channel, 2.0)) > 0).all()
    settled = -model.channel_sales(torch.from_numpy(TODAY))[:, 2].mean().item()
    lifts = [model.lift(GeoTest(2, 0.0, weeks)).mean() for weeks in (2, 8, 200)]
    assert lifts[0] > lifts[1] > lifts[2]
    assert lifts[2] == pytest.approx(settled, rel=0.01)


def test_cost_counts_sales_lost_after_the_test(model):
    # A tiny cut, so the curve is straight and carryover only delays the loss.
    today = torch.from_numpy(TODAY)
    cut = today * torch.tensor([1, 1, 0.999])
    lost = 2 * (model.sales(today) - model.sales(cut)).mean().item()
    saved = 2 * 0.001 * TODAY[2]
    cost = model.cost(GeoTest(2, 0.999, weeks=2))
    assert cost == pytest.approx(0.2 * (0.7 * lost - saved), rel=0.01)


def test_the_world_matches_the_mmm():
    """At the true parameters, the MMM gives the sales and lift of the simulator."""
    truth, data, other = make_market(3)
    model, test = build(data, truth.current).model, GeoTest(1, 0.0)
    change = np.zeros((test.weeks, len(CHANNELS)))
    change[:, 1] = -truth.current[1]
    with model:
        pm.set_data({"test_change": change})
    known = {
        "saturation_lam": truth.lam[0].numpy(),
        "saturation_beta": truth.height[0].numpy(),
        "adstock_alpha": truth.alpha[0].numpy(),
        "intercept_contribution": other["intercept"],
        "y_sigma": other["sd"],
    }
    fixed = pm.do(model, known)
    sales, lift = pm.draw([fixed[name].owner.inputs[-2] for name in ("y", "test")])
    np.testing.assert_allclose(sales, other["mean"])
    np.testing.assert_allclose(lift, truth.lift(test)[0])
