import numpy as np
import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler
from conftest import WEEKS

from mmm_botorch.kg import (
    OBJECTIVE,
    OBSERVED,
    DrawResponse,
    ReweightedDraws,
    kg_on_grid,
    with_kind,
)
from mmm_botorch.model import ResponseModel
from mmm_botorch.policies import Constraints, greedy, knowledge_gradient
from mmm_botorch.simulator import L_MAX

FIRST = np.linspace(0, 1, 21)
GRID = np.column_stack([FIRST, 1 - FIRST])


@pytest.fixture(scope="module")
def response(kg_posterior, market):
    return DrawResponse(
        kg_posterior, market.past_spend, WEEKS, market.weekly_budget, L_MAX
    )


def test_objective_matches_the_pymc_graph(response, bridge, built_mmm, market):
    ours = response(with_kind(GRID, OBJECTIVE))
    spend = torch.from_numpy(GRID * market.weekly_budget)
    theirs = bridge(spend) / float(built_mmm.model["target_scale"].get_value())
    torch.testing.assert_close(ours, theirs)


def test_reweighting_follows_bayes_rule(response):
    x, decisions = with_kind(GRID[[5]], OBSERVED), with_kind(GRID, OBJECTIVE)
    sales = torch.tensor([[2.5]], dtype=torch.float64)
    updated = ReweightedDraws(response).condition_on_sales(x, sales)
    density = torch.distributions.Normal(response(x)[0], response.noise_sd)
    weights = density.log_prob(sales[0]).softmax(-1)
    expected = response(decisions) @ weights
    torch.testing.assert_close(updated.posterior(decisions).mean.squeeze(), expected)


def test_grid_kg_agrees_with_fantasies(response):
    model, n = ReweightedDraws(response), 512
    x, decisions = with_kind(GRID[[5]], OBSERVED), with_kind(GRID, OBJECTIVE)
    sampler = SobolQMCNormalSampler(torch.Size([n]), seed=0)
    kg = kg_on_grid(model, x, decisions, sampler)
    with torch.no_grad():
        best = model.posterior(decisions).mean.argmax()
        fantasy = model.fantasize(x[None], sampler)
        means = fantasy.posterior(decisions.expand(n, 1, -1, -1)).mean[:, 0, :, 0]
    assert kg[0] > 0
    torch.testing.assert_close(kg[0], (means.amax(-1) - means[:, best]).mean())


def test_kg_is_greedy_in_the_last_round(response, bridge):
    model = ResponseModel(bridge, 1e5, 5e5, 0.001, draws=response, rounds_left=0)
    constraints = Constraints(np.array([70_000.0, 30_000.0]), 1e5)
    last = knowledge_gradient(model, constraints, np.random.default_rng(0))
    expected = greedy(model, constraints, np.random.default_rng(0))
    np.testing.assert_allclose(last, expected)
