import numpy as np
import pytest
import torch
from conftest import UNIT

from mmm_botorch.kg import learning_value
from mmm_botorch.metrics import best_spend
from mmm_botorch.model import ProfitModel
from mmm_botorch.policies import (
    POLICIES,
    Constraints,
    greedy,
    knowledge_gradient,
    project,
    thompson,
)

START, FREE = np.full(4, UNIT / 4), (0.5, 2.5)


def pick(policy, model, constraints, **settings):
    return policy(model, constraints, np.random.default_rng(0), **settings)


@pytest.mark.parametrize("name", ["greedy", "ts", "kg-0.25", "kg-1"])
def test_finds_the_best_plan_when_the_model_is_right(certain, market, name):
    model, spend = ProfitModel(certain, rounds_left=10), START
    for _ in range(12):
        before = spend
        spend = pick(POLICIES[name], model, Constraints(before, UNIT, 0.05, FREE))
        assert np.abs(spend - before).max() <= 0.05 * UNIT + 1e-6
    best = best_spend(market.truth.lam, market.truth.beta)
    np.testing.assert_allclose(spend, best, atol=0.03 * UNIT)


@pytest.mark.parametrize("name", POLICIES)
def test_respects_the_limits(uncertain, name):
    model = ProfitModel(uncertain, rounds_left=10)
    current = np.array([0.55, 0.02, 0.3, 0.2]) * UNIT
    spend = pick(POLICIES[name], model, Constraints(current, UNIT, 0.15, (0.5, 1.1)))
    assert (spend >= 0).all()
    assert np.abs(spend - current).max() <= 0.15 * UNIT + 1e-6
    assert spend.sum() <= 1.1 * UNIT + 1e-6


def test_thompson_takes_the_best_plan_of_one_draw(uncertain):
    limits = Constraints(START, UNIT, 1.0, FREE)
    model, plans = ProfitModel(uncertain), []
    for seed in range(5):
        index = int(np.random.default_rng(seed).integers(uncertain.n_draws))
        plan = thompson(model, limits, np.random.default_rng(seed)) / UNIT
        one = uncertain.only(index)
        tried = np.random.default_rng(9).dirichlet(np.ones(4), 2_000)
        tried *= np.random.default_rng(8).uniform(*FREE, (2_000, 1))
        tried = np.array([project(t, *limits.bounds, FREE) for t in tried])
        earned = one.profit(torch.from_numpy(np.vstack([plan, tried])))[:, 0]
        assert earned[0] >= earned[1:].max() - 1e-6
        plans.append(plan)
    assert np.std(plans, axis=0).max() > 0.01
    assert uncertain.n_draws == len(uncertain.lam) > 1  # the original is untouched


def test_monthly_switch_explores_in_every_other_month(uncertain):
    limits = Constraints(START, UNIT, 0.15, FREE)
    plans = {name: [] for name in ("greedy", "kg-1", "kg-monthly")}
    for name, found in plans.items():
        for week in (0, 3, 4, 7, 8):
            model = ProfitModel(uncertain, rounds_left=40, week=week)
            found.append(pick(POLICIES[name], model, limits))
    greedy_, kg, switch = plans.values()
    assert not np.allclose(greedy_[0], kg[0])
    np.testing.assert_array_equal(switch, [kg[0], kg[1], *greedy_[2:4], kg[4]])


def test_weight_moves_kg_from_greedy_to_exploring(uncertain):
    model, limits = ProfitModel(uncertain, 50), Constraints(START, UNIT, 0.15, FREE)
    best = pick(greedy, model, limits)
    zero = pick(knowledge_gradient, model, limits, weight=0)
    np.testing.assert_array_equal(zero, best)
    # A tiny weight still picks the greedy plan, but through the full calculation.
    tiny = pick(knowledge_gradient, model, limits, weight=1e-9)
    np.testing.assert_allclose(tiny, best, atol=1)

    def profit_now(name):
        spend = pick(POLICIES[name], model, limits)
        return uncertain.profit(torch.from_numpy(spend / UNIT)).mean()

    # More weight on learning never means more expected profit this week.
    earned = [profit_now(name) for name in ("greedy", "kg-0.25", "kg-1")]
    assert earned[0] >= earned[1] - 1e-9 >= earned[2] - 2e-9
    assert earned[2] < earned[0]


def test_kg_is_greedy_when_nothing_can_be_learned_in_time(uncertain):
    model, limits = ProfitModel(uncertain, 0), Constraints(START, UNIT, 0.15, FREE)
    expected = pick(greedy, model, limits)
    np.testing.assert_array_equal(pick(POLICIES["kg-1"], model, limits), expected)


def test_learning_value_agrees_with_plain_simulation(uncertain):
    """Bayes' rule written out for one test, with ordinary random numbers."""
    rng = np.random.default_rng(1)
    test = torch.tensor([[0.4, 0.1, 0.4, 0.1]], dtype=torch.float64)
    decisions = torch.from_numpy(rng.uniform(0, 0.8, (50, 4)))
    expected = uncertain.sales(test[0]).numpy()
    profit, sd = uncertain.profit(decisions).numpy(), uncertain.noise_sd.numpy()
    today, gains = profit.mean(axis=1).argmax(), []
    for _ in range(20_000):
        true = rng.integers(len(expected))
        sales = rng.normal(expected[true], sd[true])
        weights = np.exp(-0.5 * ((sales - expected) / sd) ** 2) / sd
        updated = profit @ (weights / weights.sum())
        gains.append(updated.max() - updated[today])
    ours = learning_value(uncertain, test, decisions, num_fantasies=8192)
    assert ours[0] > 0
    np.testing.assert_allclose(ours[0], np.mean(gains), rtol=0.05)


def test_project_only_moves_the_total_when_needed():
    lower, upper = np.zeros(3), np.ones(3)
    inside = np.array([0.5, 0.4, 0.3])
    np.testing.assert_allclose(project(inside, lower, upper, (0.5, 2.0)), inside)
    assert project(inside, lower, upper, (1.5, 2.0)).sum() == pytest.approx(1.5)
    assert project(inside, lower, upper, (0.5, 1.0)).sum() == pytest.approx(1.0)
