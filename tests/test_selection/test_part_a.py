"""Part A on the simulated market of docs/test-selection-plan.md. Fits two MMMs."""

import numpy as np
import pytest
from market import CHANNELS, fit, simulate_history

from mmm_botorch.test_selection.budgets import budget_list
from mmm_botorch.test_selection.designs import simple_test
from mmm_botorch.test_selection.models import PymcMarketingModel
from mmm_botorch.test_selection.noise import FixedNoise
from mmm_botorch.test_selection.select import predict_all, rank

TODAY = np.array([10, 35, 55.0])
NOISE = FixedNoise({"sales": 3.0})
LEVELS = [("A", 2), ("C", 0.6), ("C", 0), ("B", 2), ("B", 0), ("A", 0), ("C", 2)]
DESIGNS = [simple_test(channel, float(level)) for channel, level in LEVELS]


@pytest.fixture(scope="module")
def mmms():
    return {curve: fit(curve) for curve in ("logistic", "michaelis_menten")}


def settled(mmms, current, n_draws=None):
    return [
        PymcMarketingModel.from_mmm(
            curve, mmm, curve, current, 0.7, n_draws=n_draws, ramp_up=False
        )
        for curve, mmm in mmms.items()
    ]


def test_lifts_match_pymc_marketing(mmms):
    history, _ = simulate_history()
    models = settled(mmms, history[CHANNELS].mean())
    for mmm, model in zip(mmms.values(), models, strict=True):
        for level, sign in ((0.0, -1), (0.6, -1), (2.0, 1)):
            total = mmm.incrementality.compute_incremental_contribution(
                frequency="all_time", counterfactual_spend_factor=level
            )
            expected = sign * total.mean(("chain", "draw")).values / len(history)
            ours = [model.predict(simple_test(c, level)).mean() for c in CHANNELS]
            np.testing.assert_allclose(ours, expected.ravel(), rtol=0.02)


def test_ranking_and_budget_list(mmms):
    models = settled(mmms, TODAY, 1500)
    tests = [(predict_all(models, d), NOISE.standard_errors(d)) for d in DESIGNS]
    q = np.full(3000, 1 / 3000)
    budgets = budget_list(models, tests, q, TODAY)

    a, b = np.meshgrid(np.linspace(4, 16, 31), np.linspace(14, 56, 31))
    grid = np.stack([a, b, 100 - a - b], -1).reshape(-1, 3)
    # Without today's best budget, a grid this coarse overstates EVOI by up to 2%.
    profit = np.vstack([model.profit(budgets) for model in models])
    grid = np.vstack([grid, budgets[(q @ profit).argmax()]])

    ranked = rank(DESIGNS, models, NOISE, grid, TODAY, 0.7, smooth=False)
    order = list(ranked["design"])
    assert order[:2] == DESIGNS[:2]
    assert order[-1] == DESIGNS[-1]
    assert list(ranked["recommended"]) == [True] * 2 + [False] * 5

    listed = rank(DESIGNS, models, NOISE, budgets, TODAY, 0.7, smooth=False)
    evoi = listed.set_index("test")["evoi"].reindex(ranked["test"])
    np.testing.assert_allclose(evoi, ranked["evoi"], rtol=0.03)
