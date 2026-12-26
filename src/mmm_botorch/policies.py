"""The policies: `(model, constraints, rng) -> next week's spend per channel`."""

from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
import torch
from botorch.acquisition import AcquisitionFunction, qSimpleRegret
from botorch.optim import optimize_acqf
from botorch.sampling.base import MCSampler

from mmm_botorch.kg import learning_value
from mmm_botorch.model import ProfitModel


@dataclass(frozen=True)
class Constraints:
    """How far next week's plan may move. Shares are spend divided by `unit`.

    No channel may spend more than `unit`.
    """

    current: np.ndarray  # this week's spend
    unit: float  # average weekly total in the history
    max_move: float  # per channel, as a share of `unit`
    total_range: tuple[float, float]  # smallest and largest total, same share

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        shares = self.current / self.unit
        lower = np.maximum(shares - self.max_move, 0.0)
        return lower, np.minimum(shares + self.max_move, 1.0)


class AllDraws(MCSampler):
    """Uses every ensemble member exactly once, so means over samples are exact."""

    def __init__(self):
        super().__init__(sample_shape=torch.Size([1]))

    def forward(self, posterior):
        return posterior.values.movedim(-3, 0)


def project(
    shares: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    total_range: tuple[float, float],
) -> np.ndarray:
    """Closest point within the bounds whose sum is in the range."""
    least, most = total_range
    clipped = np.clip(shares, lower, upper)
    if least < clipped.sum() < most:
        return clipped
    target = least if clipped.sum() <= least else most
    low, high = (lower - shares).min(), (upper - shares).max()
    for _ in range(100):
        shift = (low + high) / 2
        if np.clip(shares + shift, lower, upper).sum() < target:
            low = shift
        else:
            high = shift
    return np.clip(shares + high, lower, upper)


def maximise(
    acquisition: AcquisitionFunction,
    lower: np.ndarray,
    upper: np.ndarray,
    total_range: tuple[float, float],
    rng: np.random.Generator,
    raw_samples: int = 64,
    num_restarts: int = 4,
) -> np.ndarray:
    d, (least, most) = len(lower), total_range
    every, ones = torch.arange(d), torch.ones(d).double()
    # BoTorch's own starts use hit-and-run sampling, which takes seconds per call here.
    raw = [
        project(p, lower, upper, total_range)
        for p in rng.uniform(lower, upper, (raw_samples, d))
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
        inequality_constraints=[(every, ones, least), (every, -ones, -most)],
    )
    return project(candidate.numpy()[0], lower, upper, total_range)


def greedy(model, constraints, rng):
    """The plan with the highest expected profit, averaged over all draws."""
    acquisition = qSimpleRegret(model, sampler=AllDraws())
    shares = maximise(acquisition, *constraints.bounds, constraints.total_range, rng)
    return shares * constraints.unit


def thompson(model, constraints, rng):
    """Thompson sampling: the best plan if one random draw were the truth."""
    one = model.draws.only(int(rng.integers(model.draws.n_draws)))
    return greedy(ProfitModel(one), constraints, rng)


def knowledge_gradient(
    model,
    constraints,
    rng,
    weight: float = 1.0,
    sizes: tuple[float, ...] = (1 / 3, 1.0),
    num_decisions: int = 1200,
):
    """Picks the plan with the highest

        expected profit now + weight * rounds left * what this week would teach

    `weight` scales the value of learning: 0 is `greedy`, 1 is plain KG. The plans it
    considers are the greedy one and all small and large moves: every channel goes down,
    stays or goes up by one of `sizes`, as shares of the largest move. The next decision
    is picked from random plans that can still be reached in the rounds left.
    """
    best_now = greedy(model, constraints, rng) / constraints.unit
    if model.rounds_left == 0 or weight == 0:
        return best_now * constraints.unit
    current, move = constraints.current / constraints.unit, constraints.max_move
    total, d = constraints.total_range, len(current)
    moves = [
        project(current + size * move * np.array(s), *constraints.bounds, total)
        for size in sizes
        for s in product((-1, 0, 1), repeat=d)
    ]
    tests = np.unique(np.round([best_now, *moves], 9), axis=0)
    reach = move * (model.rounds_left + 1)
    lower, upper = np.maximum(current - reach, 0), np.minimum(current + reach, 1.0)
    random = rng.dirichlet(np.ones(d), num_decisions)
    random *= rng.uniform(*total, (num_decisions, 1))
    decisions = np.vstack([tests, *(project(r, lower, upper, total) for r in random)])

    plans = torch.from_numpy(tests)
    now = model.draws.profit(plans).mean(-1)
    gain = learning_value(model.draws, plans, torch.from_numpy(decisions))
    shares = tests[int((now + weight * model.rounds_left * gain).argmax())]
    return project(shares, *constraints.bounds, total) * constraints.unit


def monthly_switch(model, constraints, rng):
    """Four weeks of full KG to learn, four weeks of `greedy` to use it, and so on."""
    exploring = (model.week // 4) % 2 == 0
    return (knowledge_gradient if exploring else greedy)(model, constraints, rng)


POLICIES = {
    "greedy": greedy,
    "ts": thompson,
    "kg-monthly": monthly_switch,
    "kg-0.25": partial(knowledge_gradient, weight=0.25),
    "kg-1": knowledge_gradient,
}
