"""A market with a known truth, so every plan can be compared with the best one."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

L_MAX = 8  # weeks an ad keeps working, the week it runs included
WEEKLY_BUDGET = 100_000.0  # typical weekly total in the history

# Weekly spend variation in the history (log sd) and its correlation between channels:
# about 20% on the total budget and, on top, 30% on each channel's part.
SPEND_SD, SPEND_CORRELATION = 0.36, 0.31


@dataclass(frozen=True)
class Situation:
    """What the past looks like. `strength` and `appetite` change x4 only."""

    past_shares: np.ndarray  # of the past budget, per channel
    strength: float = 1.0  # multiplies its largest effect
    appetite: float = 1.0  # multiplies `lam`: above 1 it saturates earlier


SITUATIONS = {
    # Every channel got a fair share, so nothing important was missed.
    "balanced": Situation(np.full(4, 0.25)),
    # x4 is the strongest channel, but got only 3% of the budget.
    "hidden": Situation(np.array([0.97 / 3] * 3 + [0.03]), 180 / 110, 1.2),
}


@dataclass(frozen=True)
class Truth:
    """Weekly sales = baseline + sum(beta * tanh(lam * adstock(spend) / 2)) + noise.

    `lam` is per unit of raw currency; `beta`, `baseline` and `noise_sd` are in sales.
    """

    alpha: np.ndarray
    lam: np.ndarray
    beta: np.ndarray
    baseline: float = 400_000.0
    noise_sd: float = 8_000.0

    def media_response(self, spend: np.ndarray, past: np.ndarray) -> np.ndarray:
        """Noiseless weekly media sales for `spend`, with carryover from `past`."""
        lags = L_MAX - 1
        padded = np.vstack([np.zeros((lags, spend.shape[1])), past, spend])
        weights = self.alpha ** np.arange(L_MAX)[:, None]
        weights = weights / weights.sum(axis=0)
        start = len(padded) - len(spend)
        carried = sum(
            weights[lag] * padded[start - lag : len(padded) - lag]
            for lag in range(L_MAX)
        )
        return (self.beta * np.tanh(self.lam * carried / 2)).sum(axis=1)


class Market:
    """Known-truth market that only reveals total sales."""

    def __init__(
        self,
        truth: Truth,
        history_spend: np.ndarray,
        past_shares: np.ndarray,
        noise_rng: np.random.Generator,
    ):
        self.truth, self.past_shares = truth, past_shares
        self.channels = [f"x{i + 1}" for i in range(history_spend.shape[1])]
        self._rng = noise_rng
        self._next_date = pd.Timestamp("2022-01-03")
        self._past = np.zeros((L_MAX - 1, len(self.channels)))
        self.history = self._advance(history_spend)

    @property
    def past_spend(self) -> np.ndarray:
        return self._past.copy()

    def step(self, spend: np.ndarray) -> pd.DataFrame:
        """Play one week and return its date, spend and sales."""
        spend = np.asarray(spend, dtype=float)
        if spend.shape != (len(self.channels),):
            raise ValueError(f"expected {len(self.channels)} channel spends")
        if not np.isfinite(spend).all() or (spend < 0).any():
            raise ValueError("spend must be finite and non-negative")
        return self._advance(spend[None])

    def _advance(self, spend: np.ndarray) -> pd.DataFrame:
        noise = self.truth.noise_sd * self._rng.standard_normal(len(spend))
        media = self.truth.media_response(spend, self._past)
        dates = pd.date_range(self._next_date, periods=len(spend), freq="7D")
        self._next_date = dates[-1] + pd.Timedelta(days=7)
        self._past = np.vstack([self._past, spend])[-(L_MAX - 1) :]
        frame = pd.DataFrame(spend, columns=self.channels)
        frame.insert(0, "date", dates)
        frame["sales"] = self.truth.baseline + media + noise
        return frame


def make_market(
    seed: int, situation: str = "balanced", history_weeks: int = 52
) -> Market:
    """Build a market. Truth, history and noise use separate streams of `seed`.

    The same seed gives the same random draws in both situations.
    """
    case = SITUATIONS[situation]
    only_x4 = np.array([0, 0, 0, 1])
    truth_rng, history_rng, noise_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )
    alpha = np.array([0.3, 0.5, 0.4, 0.6])
    beta = np.array([90_000.0, 130_000.0, 70_000.0, 110_000.0])
    channel_budget = WEEKLY_BUDGET / 4
    half_saturation = np.array([0.7, 1.3, 0.8, 1.2]) * channel_budget
    half_saturation = half_saturation * truth_rng.lognormal(0, 0.15, 4)
    truth = Truth(
        alpha=np.clip(alpha + truth_rng.normal(0, 0.05, 4), 0.05, 0.9),
        lam=np.log(3) / half_saturation * np.where(only_x4, case.appetite, 1),
        beta=beta
        * truth_rng.lognormal(0, 0.15, 4)
        * np.where(only_x4, case.strength, 1),
    )
    common_sd = SPEND_SD * np.sqrt(SPEND_CORRELATION)
    own_sd = SPEND_SD * np.sqrt(1 - SPEND_CORRELATION)
    common = history_rng.normal(0, common_sd, (history_weeks, 1))
    own = history_rng.normal(0, own_sd, (history_weeks, 4))
    spend = channel_budget * np.exp(common + own) * case.past_shares * 4
    return Market(truth, spend, case.past_shares, noise_rng)
