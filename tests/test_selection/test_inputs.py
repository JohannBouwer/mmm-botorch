import numpy as np
import pandas as pd
import pytest
import torch

from mmm_botorch.test_selection.budgets import budget_list
from mmm_botorch.test_selection.designs import Cell, Design, design_grid, simple_test
from mmm_botorch.test_selection.models import MediatorModel, PymcMarketingModel
from mmm_botorch.test_selection.noise import FixedNoise, PlaceboNoise
from mmm_botorch.test_selection.report import confusion_table, ranking_table
from mmm_botorch.test_selection.select import rank, test_cost

CHANNELS, CURRENT = ["A", "B", "C"], np.array([10, 35, 55.0])
BOTH = ("sales", "B_volume")


@pytest.fixture(scope="module")
def model():
    rng, size = np.random.default_rng(0), (200, 3)
    return PymcMarketingModel(
        name="no link",
        curve="logistic",
        height=torch.from_numpy([45, 110, 150] * rng.lognormal(0, 0.3, size)),
        lam=torch.from_numpy(rng.lognormal(0, 0.3, size) / [12, 38, 50]),
        alpha=torch.from_numpy(rng.beta(4, 6, size)),
        l_max=6,
        channels=CHANNELS,
        current=CURRENT,
        margin=0.7,
    )


@pytest.fixture(scope="module")
def linked(model):
    share = np.random.default_rng(1).beta(4, 9, 200)
    return MediatorModel.from_model("link", model, "A", "B", share)


def test_the_grid_leaves_out_todays_spend():
    grid = design_grid(CHANNELS)
    assert len(grid) == len(set(grid)) == 3 * 10 * 4 * 3
    assert all(design.cells[0].changes[0][1][0] != 1 for design in grid)


def test_longer_and_wider_tests_measure_better():
    rng = np.random.default_rng(0)
    sales = pd.DataFrame(100 + 10 * rng.standard_normal((150, 40)))
    for noise in (FixedNoise({"sales": 3.0}), PlaceboNoise({"sales": sales})):

        def error(weeks, share, noise=noise):
            return noise.standard_errors(simple_test("A", 0.0, weeks, share))[0]

        assert error(8, 0.3) < error(4, 0.3) < error(2, 0.3)
        assert error(4, 0.3) < error(4, 0.2) < error(4, 0.1)


def test_placebo_noise_matches_theory():
    rng = np.random.default_rng(0)
    sales = pd.DataFrame(100 + 10 * rng.standard_normal((400, 40)))
    error = PlaceboNoise({"sales": sales}).standard_errors(simple_test("A", 0.0))
    expected = 4000 * 0.1 * np.sqrt(2 / 4 * (1 / 12 + 1 / 28))
    assert error[0] == pytest.approx(expected, rel=0.1)


def test_budgets_keep_the_total_and_the_limits(model, linked):
    X = np.vstack([m.predict(simple_test("A", 0.0)) for m in (model, linked)])
    q = np.full(400, 1 / 400)
    budgets = budget_list(
        [model, linked], [(X, np.array([3.0]))], q, CURRENT, 0.6, 50, 5
    )
    assert budgets.shape == (56, 3)
    np.testing.assert_allclose(budgets.sum(1), 100)
    assert (np.abs(budgets / CURRENT - 1) <= 0.6 + 1e-6).all()


def test_signs(model, linked):
    for candidate in (model, linked):
        for channel in CHANNELS:
            assert (candidate.predict(simple_test(channel, 0.0)) < 0).all()
            assert (candidate.predict(simple_test(channel, 2.0)) > 0).all()


def test_longer_tests_approach_the_settled_lift(model):
    settled = PymcMarketingModel(**{**vars(model), "ramp_up": False})
    target = settled.predict(simple_test("C", 0.0)).mean()
    lifts = [
        model.predict(simple_test("C", 0.0, w)).mean() / target for w in (2, 8, 200)
    ]
    assert lifts[0] < lifts[1] < lifts[2]
    assert lifts[2] == pytest.approx(1, abs=0.01)


def test_only_the_link_moves_the_mediator(model, linked):
    pause = simple_test("A", 0.0, 200, outcomes=BOTH)
    np.testing.assert_allclose(model.predict(pause)[:, 1], 0)
    volume = linked.predict(pause)[:, 1]
    np.testing.assert_allclose(volume, -100 * linked.share, rtol=0.05)
    assert (linked.predict(pause)[:, 0] < model.predict(pause)[:, 0]).all()
    pause_b = simple_test("B", 0.0, outcomes=BOTH)
    np.testing.assert_allclose(linked.predict(pause_b), model.predict(pause_b))


def test_cells_can_change_two_channels(model):
    both = Design((Cell((("A", (0.0,) * 4), ("B", (0.0,) * 4)), 0.3),))
    apart = [model.predict(simple_test(c, 0.0)) for c in "AB"]
    np.testing.assert_allclose(model.predict(both), sum(apart))


def test_cost_counts_sales_lost_after_the_test(model):
    settled = PymcMarketingModel(**{**vars(model), "ramp_up": False})
    q = np.full(200, 1 / 200)
    small_cut = simple_test("C", 0.999, 2)  # so the curve is straight
    costs = [test_cost([m], small_cut, q, CURRENT, 0.7) for m in (model, settled)]
    assert costs[0] == pytest.approx(costs[1], rel=0.01)


def test_ranks_and_reports(model, linked):
    designs = [simple_test(c, 0.0, outcomes=BOTH) for c in "AB"]
    budgets = np.array([[10, 35, 55], [14, 40, 46], [5, 30, 65.0]])
    noise = FixedNoise({"sales": 3.0, "B_volume": 10.0})
    ranked = rank(designs, [model, linked], noise, budgets, CURRENT, 0.7, n_sim=500)
    assert ranked["net"].is_monotonic_decreasing
    assert (ranked["net_52w_half_life"] <= ranked["net"]).all()
    table = ranking_table(ranked, forms=True).set_index("Test")["Form EIG"]
    assert table[str(designs[0])] > table[str(designs[1])] + 0.1
    confusion = confusion_table(ranked.iloc[0], ["no link", "link"])
    np.testing.assert_allclose(confusion.sum(axis=1), 1)
