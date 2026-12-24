from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from botorch.acquisition import (
    AcquisitionFunction,
    qSimpleRegret,
    qUpperConfidenceBound,
)
from botorch.optim import optimize_acqf
from botorch.sampling.base import MCSampler
from botorch.sampling.normal import SobolQMCNormalSampler

from mmm_botorch.kg import OBJECTIVE, OBSERVED, ReweightedDraws, kg_on_grid, with_kind
from mmm_botorch.model import ResponseModel


@dataclass(frozen=True)
class Constraints:
    """Fixed weekly budget and a maximum move per channel, as a share of the budget."""

    current: np.ndarray
    weekly_budget: float
    max_move: float = 0.05

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        shares = self.current / self.weekly_budget
        lower = np.maximum(shares - self.max_move, 0.0)
        return lower, np.minimum(shares + self.max_move, 1.0)


Policy = Callable[[ResponseModel, Constraints, np.random.Generator], np.ndarray]


class AllDraws(MCSampler):
    """Uses every ensemble member exactly once, so means over samples are exact."""

    def __init__(self):
        super().__init__(sample_shape=torch.Size([1]))

    def forward(self, posterior):
        return posterior.values.movedim(-3, 0)


class InformationGain(AcquisitionFunction):
    """log(1 + Var / sigma^2) over the posterior draws."""

    def forward(self, X):
        variance = self.model.posterior(X).variance[..., 0, 0]
        return torch.log1p(variance / self.model.noise_var)


def project(shares: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Closest point within the bounds that sums to one."""
    low, high = (lower - shares).min(), (upper - shares).max()
    for _ in range(100):
        shift = (low + high) / 2
        if np.clip(shares + shift, lower, upper).sum() < 1:
            low = shift
        else:
            high = shift
    return np.clip(shares + high, lower, upper)


def maximise(
    acquisition: AcquisitionFunction,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    raw_samples: int = 64,
    num_restarts: int = 4,
) -> np.ndarray:
    d = len(lower)
    # BoTorch's own starts use hit-and-run sampling, which takes seconds per call here.
    raw = [
        project(p, lower, upper) for p in rng.uniform(lower, upper, (raw_samples, d))
    ]
    starts = torch.from_numpy(np.stack(raw))[:, None, :]
    with torch.no_grad():
        best = acquisition(starts).topk(num_restarts).indices
    candidate, _ = optimize_acqf(
        acquisition,
        bounds=torch.from_numpy(np.stack([lower, upper])),
        q=1,
        num_restarts=num_restarts,
        batch_initial_conditions=starts[best],
        equality_constraints=[(torch.arange(d), torch.ones(d).double(), 1.0)],
    )
    return project(candidate.numpy()[0], lower, upper)


def greedy(model, constraints, rng):
    acquisition = qSimpleRegret(model, sampler=AllDraws())
    shares = maximise(acquisition, *constraints.bounds, rng)
    return shares * constraints.weekly_budget


def random_shift(model, constraints, rng, size: float = 0.02):
    """Greedy plus a random budget shift of at most `size` per channel."""
    shares = greedy(model, constraints, rng) / constraints.weekly_budget
    shift = rng.standard_normal(len(shares))
    shift -= shift.mean()
    shift *= size / np.abs(shift).max()
    return project(shares + shift, *constraints.bounds) * constraints.weekly_budget


def thompson(model, constraints, rng):
    draw = int(rng.integers(model.bridge.n_draws))
    return greedy(model.single_draw(draw), constraints, rng)


def ucb(model, constraints, rng, beta: float = 1.0):
    acquisition = qUpperConfidenceBound(model, beta=beta, sampler=AllDraws())
    shares = maximise(acquisition, *constraints.bounds, rng)
    return shares * constraints.weekly_budget


def directed(
    model, constraints, rng, budget_slice: float = 0.1, probability: float = 0.3
):
    """Greedy, but sometimes spends a slice of the budget where it teaches most."""
    explore = rng.random() < probability
    spend = greedy(model, constraints, rng)
    if not explore:
        return spend
    kept = (1 - budget_slice) * spend / constraints.weekly_budget
    lower, upper = constraints.bounds
    lower, upper = np.maximum(lower, kept), np.minimum(upper, kept + budget_slice)
    shares = maximise(InformationGain(model), lower, upper, rng)
    return shares * constraints.weekly_budget


def knowledge_gradient(
    model, constraints, rng, num_fantasies: int = 256, num_decisions: int = 400
):
    """Expected sales now plus, for every round left, what this round would teach.

    Tests are the greedy split and all moves of 0 or the full limit per channel. Next
    decisions are random splits that can still be reached in the rounds left.
    """
    best_now = greedy(model, constraints, rng) / constraints.weekly_budget
    if model.rounds_left == 0:
        return best_now * constraints.weekly_budget
    current, move = (
        constraints.current / constraints.weekly_budget,
        constraints.max_move,
    )
    signs = product((-1, 0, 1), repeat=len(current))
    moves = [project(current + move * np.array(s), *constraints.bounds) for s in signs]
    tests = np.unique(np.round([best_now, *moves], 9), axis=0)
    reach = move * (model.rounds_left + 1)
    lower, upper = np.maximum(current - reach, 0), np.minimum(current + reach, 1)
    random = rng.dirichlet(np.ones(len(current)), num_decisions)
    decisions = np.vstack([tests, *(project(r, lower, upper) for r in random)])

    draws = ReweightedDraws(model.draws)
    sampler = SobolQMCNormalSampler(torch.Size([num_fantasies]), seed=0)
    gain = kg_on_grid(
        draws, with_kind(tests, OBSERVED), with_kind(decisions, OBJECTIVE), sampler
    )
    now = model.draws(with_kind(tests, OBJECTIVE)).mean(-1)
    shares = tests[int((now + model.rounds_left * gain).argmax())]
    return project(shares, *constraints.bounds) * constraints.weekly_budget


def hold(model, constraints, rng):
    """Baseline that never changes the budget."""
    return constraints.current.copy()


POLICIES: dict[str, Policy] = {
    "greedy": greedy,
    "random": random_shift,
    "thompson": thompson,
    "ucb": ucb,
    "directed": directed,
    "kg": knowledge_gradient,
    "hold": hold,
}
