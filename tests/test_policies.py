import numpy as np
import pytest
import torch
from conftest import WEEKS

from mmm_botorch.kg import DrawResponse
from mmm_botorch.model import ResponseModel
from mmm_botorch.policies import POLICIES, Constraints, directed, project
from mmm_botorch.simulator import L_MAX

BUDGET = 100_000.0


@pytest.fixture(scope="module")
def model(bridge, kg_posterior, market):
    draws = DrawResponse(kg_posterior, market.past_spend, WEEKS, BUDGET, L_MAX)
    return ResponseModel(
        bridge, BUDGET, 500_000.0, noise_var=0.001, draws=draws, rounds_left=5
    )


def test_model_shape_and_exact_moments(model):
    X = torch.rand(3, 2, 2, dtype=torch.float64)
    values = model(X)
    assert values.shape == (3, model.bridge.n_draws, 2, 1)
    torch.testing.assert_close(model.posterior(X).mean, values.mean(dim=1))


@pytest.mark.parametrize("max_move", [0.05, 1.0])
def test_greedy_matches_grid_search(model, max_move):
    current = np.array([70_000.0, 30_000.0])
    constraints = Constraints(current, BUDGET, max_move)
    lower, upper = constraints.bounds
    first = np.linspace(lower[0], upper[0], 2001)
    grid = np.column_stack([first, 1 - first])
    mean = model.bridge(torch.from_numpy(grid * BUDGET)).mean(dim=-1).numpy()
    spend = POLICIES["greedy"](model, constraints, np.random.default_rng(0))
    np.testing.assert_allclose(spend / BUDGET, grid[mean.argmax()], atol=2e-3)


@pytest.mark.parametrize("name", POLICIES)
@pytest.mark.parametrize("current", [[70_000.0, 30_000.0], [98_000.0, 2_000.0]])
def test_policies_respect_budget_and_move_limits(model, name, current):
    current = np.array(current)
    constraints = Constraints(current, BUDGET)
    for seed in range(5):
        spend = POLICIES[name](model, constraints, np.random.default_rng(seed))
        assert spend.sum() == pytest.approx(BUDGET, abs=1e-3)
        assert (spend >= 0).all()
        assert np.abs(spend - current).max() <= 0.05 * BUDGET + 1e-3


def test_directed_only_redirects_its_slice(model):
    constraints = Constraints(np.array([50_000.0, 50_000.0]), BUDGET, 1.0)
    base = POLICIES["greedy"](model, constraints, np.random.default_rng(0))
    explored = directed(model, constraints, np.random.default_rng(0), probability=1.0)
    assert (explored >= 0.9 * base - 100).all()
    assert not np.allclose(explored, base, atol=100)


def test_hold_keeps_the_current_spend(model):
    current = np.array([70_000.0, 30_000.0])
    constraints = Constraints(current, BUDGET)
    spend = POLICIES["hold"](model, constraints, np.random.default_rng(0))
    np.testing.assert_array_equal(spend, current)


def test_project_stays_feasible():
    lower, upper = np.array([0.0, 0.2, 0.1]), np.array([0.3, 0.6, 0.4])
    shares = project(np.array([0.9, 0.1, -0.2]), lower, upper)
    assert shares.sum() == pytest.approx(1)
    assert (shares >= lower).all() and (shares <= upper).all()
