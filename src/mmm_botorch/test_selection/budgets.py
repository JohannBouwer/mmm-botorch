"""The budgets to choose from after a test, built with BoTorch."""

import numpy as np
import torch
from botorch.acquisition.analytic import PosteriorMean
from botorch.models.ensemble import EnsembleModel
from botorch.optim import optimize_acqf
from botorch.utils.sampling import get_polytope_samples

from mmm_botorch.test_selection.engine import simulate_results, update_weights


class ProfitEnsemble(EnsembleModel):
    _num_outputs = 1

    def __init__(self, profit_fn, weights):
        super().__init__(weights=weights)
        self.profit_fn = profit_fn

    def forward(self, X):
        return self.profit_fn(X).unsqueeze(-1)


def fixed_total(bounds, total):
    n = bounds.shape[1]
    return [(torch.arange(n), torch.ones(n, dtype=bounds.dtype), total)]


def random_budgets(bounds, total, n, seed=0):
    return get_polytope_samples(
        n, bounds, equality_constraints=fixed_total(bounds, total), seed=seed
    )


def best_budget(profit_fn, weights, bounds, total, starts):
    """`starts` are feasible budgets; BoTorch's own starts take seconds."""
    acquisition = PosteriorMean(ProfitEnsemble(profit_fn, weights))
    starts = starts[:, None, :]
    with torch.no_grad():
        best = acquisition(starts).topk(2).indices
    budget, _ = optimize_acqf(
        acquisition,
        bounds=bounds,
        q=1,
        num_restarts=2,
        batch_initial_conditions=starts[best],
        equality_constraints=fixed_total(bounds, total),
    )
    return budget.squeeze(0)


def budget_list(model, lifts, noise, bounds, n_random=500, n_optimised=160, seed=0):
    """Random budgets, today's best, and the best after imagined test results.

    `lifts` has one array per test: the lift each draw predicts.
    """
    total = float(model.current.sum())
    random = random_budgets(bounds, total, n_random, seed)
    rng, draws = np.random.default_rng(seed), len(model.lam)
    weights = [np.full(draws, 1 / draws)]
    for _ in range(n_optimised):
        X = lifts[rng.integers(len(lifts))]
        _, Y = simulate_results(X, noise, 1, rng)
        weights.append(update_weights(Y, X, noise)[0][0])
    best = [
        best_budget(model.profit_torch, torch.from_numpy(w), bounds, total, random)
        for w in weights
    ]
    return torch.cat([random, torch.stack(best)]).numpy()
