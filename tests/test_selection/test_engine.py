"""Cases with known answers, from docs/test-selection-plan.md."""

from statistics import NormalDist

import numpy as np
import pytest

from mmm_botorch.test_selection.engine import (
    eig_gaussian,
    score_design,
    smooth_weights,
    update_weights,
)

N_SIM = 20_000
SMOOTH = pytest.mark.parametrize("smooth", [False, True], ids=["plain", "smoothed"])


def two_budgets(mean, sigma, smooth, n_sim=N_SIM):
    """Budgets earning 0 and theta, with theta ~ N(mean, 10^2) measured directly."""
    quantiles = [NormalDist(mean, 10).inv_cdf((i + 0.5) / 2000) for i in range(2000)]
    theta = np.array(quantiles)
    return score_design(
        X=theta[:, None],
        noise=np.array([sigma]),
        q=np.full(2000, 1 / 2000),
        form=np.zeros(2000, int),
        profit=np.stack([np.zeros(2000), theta], 1),
        cost=1.0,
        rng=np.random.default_rng(0),
        n_sim=n_sim,
        smooth=smooth,
    )


def exact_models(predictions, smooth):
    n = len(predictions)
    return score_design(
        X=np.array(predictions, float)[:, None],
        noise=np.ones(1),
        q=np.full(n, 1 / n),
        form=np.arange(n),
        profit=np.zeros((n, 1)),
        cost=0.0,
        rng=np.random.default_rng(0),
        n_sim=N_SIM,
        smooth=smooth,
    )


@SMOOTH
def test_two_budgets(smooth):
    score = two_budgets(0, 5, smooth)
    assert score["evoi"] == pytest.approx(3.568, abs=0.1)
    assert score["eig"] == pytest.approx(0.805, abs=0.02)
    assert score["net"] == pytest.approx(score["evoi"] - 1)


@SMOOTH
def test_two_budgets_with_a_favourite(smooth):
    assert two_budgets(6, 5, smooth)["evoi"] == pytest.approx(1.342, abs=0.1)


@SMOOTH
def test_a_perfect_test_gives_the_value_of_perfect_information(smooth):
    score = two_budgets(0, 0.05, smooth)
    assert score["evoi"] == pytest.approx(3.99, abs=0.15)
    if smooth:
        assert score["share_high_khat"] > 0.5


@SMOOTH
def test_a_useless_test_is_worth_nothing(smooth):
    score = two_budgets(0, 1e5, smooth, n_sim=2000)
    assert abs(score["evoi"]) < 0.02
    assert abs(score["eig"]) < 0.02


@SMOOTH
@pytest.mark.parametrize(
    "predictions, picked, eig", [([0, 2], 0.841, 0.337), ([0, 2, 4], 0.788, 0.619)]
)
def test_picks_the_right_model(predictions, picked, eig, smooth):
    score = exact_models(predictions, smooth)
    assert score["p_correct_form"] == pytest.approx(picked, abs=0.015)
    assert score["eig_form"] == pytest.approx(eig, abs=0.02)
    np.testing.assert_allclose(score["confusion"].sum(1), 1)


@SMOOTH
def test_identical_models_cannot_be_told_apart(smooth):
    assert abs(exact_models([1, 1], smooth)["eig_form"]) < 0.01


def test_smoothing_keeps_unequal_starting_weights():
    X, q = np.zeros((100, 1)), np.arange(1, 101) / 5050
    W, loglik, _ = update_weights(np.zeros((3, 1)), X, np.ones(1), q)
    smoothed, _ = smooth_weights(W, loglik, q)
    np.testing.assert_allclose(smoothed, np.tile(q, (3, 1)))


def test_closed_form_eig():
    assert eig_gaussian(10, 5) == pytest.approx(0.805, abs=0.001)
