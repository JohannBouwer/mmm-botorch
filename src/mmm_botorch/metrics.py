import numpy as np
import torch
from scipy.optimize import minimize

from mmm_botorch.model import ResponseModel
from mmm_botorch.simulator import Truth


def path_response(
    truth: Truth, path: np.ndarray, past: np.ndarray, weeks: int
) -> np.ndarray:
    """Noiseless media sales per round (`rounds x d` spend), plus the final tail."""
    rounds, d = path.shape
    spend = np.vstack([np.repeat(path, weeks, axis=0), np.zeros((truth.l_max - 1, d))])
    weekly = truth.media_response(spend, past)
    in_rounds = weekly[: rounds * weeks].reshape(rounds, weeks).sum(axis=1)
    return np.append(in_rounds, weekly[rounds * weeks :].sum())


def optimal_path(
    truth: Truth,
    past: np.ndarray,
    initial_spend: np.ndarray,
    rounds: int,
    weeks: int,
    max_move: float,
) -> np.ndarray:
    """Best spend path under the budget and move limits, knowing the truth.

    Response is concave in spend and the constraints are linear, so SLSQP finds the
    global optimum.
    """
    budget, d = initial_spend.sum(), len(initial_spend)
    start = initial_spend / budget
    scale = path_response(truth, np.tile(initial_spend, (rounds, 1)), past, weeks).sum()
    size = rounds * d
    difference = np.eye(size) - np.eye(size, k=-d)
    offset = np.concatenate([start, np.zeros(size - d)])
    totals = np.kron(np.eye(rounds), np.ones(d))

    def loss(x):
        path = x.reshape(rounds, d) * budget
        return -path_response(truth, path, past, weeks).sum() / scale

    result = minimize(
        loss,
        np.tile(start, rounds),
        method="SLSQP",
        bounds=[(0, 1)] * size,
        constraints=[
            {"type": "eq", "fun": lambda x: totals @ x - 1, "jac": lambda x: totals},
            {
                "type": "ineq",
                "fun": lambda x: max_move - (difference @ x - offset),
                "jac": lambda x: -difference,
            },
            {
                "type": "ineq",
                "fun": lambda x: max_move + (difference @ x - offset),
                "jac": lambda x: difference,
            },
        ],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"optimal path failed: {result.message}")
    return result.x.reshape(rounds, d) * budget


def remaining_uncertainty(model: ResponseModel, initial_spend: np.ndarray) -> float:
    """Mean posterior sd of window sales over fixed reference budgets.

    The references are the initial split, an equal split, and one split per channel
    that gives it 40%. Past spend is set to zero so policies are comparable.
    """
    d = len(initial_spend)
    focused = np.full((d, d), 0.6 / (d - 1))
    np.fill_diagonal(focused, 0.4)
    shares = np.vstack(
        [initial_spend / initial_spend.sum(), np.full(d, 1 / d), focused]
    )
    bridge, past = model.bridge, model.bridge.past
    bridge.past = np.zeros_like(past)
    try:
        variance = model.posterior(torch.from_numpy(shares)[:, None, :]).variance
    finally:
        bridge.past = past
    return float(variance.sqrt().mean()) * model.sales_scale
