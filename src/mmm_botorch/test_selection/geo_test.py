"""A geo test, and what a fitted MMM says it would show and cost."""

from dataclasses import dataclass

import numpy as np
import torch

from mmm_botorch.simulator import L_MAX

WEEKS_PER_YEAR = 52
WEEKS_AFTER = 12  # sales that carryover delays still count towards the cost


@dataclass(frozen=True)
class GeoTest:
    """Some regions spend `level` times today's budget on one channel."""

    channel: int
    level: float
    weeks: int = 4
    region_share: float = 0.2


@dataclass
class MMMDraws:
    """Posterior draws of an MMM, or a single draw: the truth.

    `height`, `lam` and `alpha` are (draws, channels). `current` is today's spend.
    """

    height: torch.Tensor
    lam: torch.Tensor
    alpha: torch.Tensor
    current: np.ndarray
    margin: float

    def channel_sales(self, spend: torch.Tensor) -> torch.Tensor:
        """Settled weekly sales per channel for (..., draws or 1, channels) spend."""
        return self.height * torch.tanh(self.lam * spend / 2)

    def sales(self, spend: torch.Tensor) -> torch.Tensor:
        return self.channel_sales(spend).sum(-1)

    def weekly_lift(self, test: GeoTest, weeks_after: int = 0) -> np.ndarray:
        """Extra weekly sales, as if all regions took part: (weeks, draws)."""
        today = torch.from_numpy(self.current)
        change = torch.zeros(test.weeks + weeks_after, len(today), dtype=torch.float64)
        change[: test.weeks, test.channel] = (test.level - 1) * today[test.channel]
        weights = self.alpha ** torch.arange(L_MAX)[:, None, None]
        weights = weights / weights.sum(0)
        carried = [
            sum(
                weights[lag] * change[week - lag] for lag in range(min(week + 1, L_MAX))
            )
            for week in range(len(change))
        ]
        return (self.sales(today + torch.stack(carried)) - self.sales(today)).numpy()

    def lift(self, test: GeoTest) -> np.ndarray:
        """What the test measures, per draw: the average weekly lift."""
        return self.weekly_lift(test).mean(0)

    def cost(self, test: GeoTest) -> float:
        """Extra spend minus the margin on extra sales, during the test and after it."""
        lift = self.weekly_lift(test, WEEKS_AFTER).mean(1).sum()
        spend = test.weeks * (test.level - 1) * self.current[test.channel]
        return test.region_share * (spend - self.margin * lift)

    def profit_torch(self, X: torch.Tensor) -> torch.Tensor:
        """(budgets, 1, channels) -> (budgets, draws, 1), per year."""
        weekly = self.margin * self.sales(X)[..., None] - X.sum(-1, keepdim=True)
        return WEEKS_PER_YEAR * weekly

    def profit(self, budgets: np.ndarray) -> np.ndarray:
        """(budgets, channels) -> (draws, budgets), per year."""
        X = torch.from_numpy(budgets)[:, None]
        return torch.cat([self.profit_torch(x) for x in X.split(100)])[..., 0].T.numpy()
