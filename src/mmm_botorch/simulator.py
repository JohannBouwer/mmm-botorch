from dataclasses import dataclass

import numpy as np
import pandas as pd

L_MAX = 8
SCENARIOS = ("stagnant", "hidden_channel")


@dataclass(frozen=True)
class Truth:
    """Weekly sales = baseline + sum(beta * logistic(lam * adstock(spend))) + noise.

    `lam` is per unit of raw currency; `beta`, `baseline` and `noise_sd` are in sales.
    """

    alpha: np.ndarray
    lam: np.ndarray
    beta: np.ndarray
    baseline: float
    noise_sd: float
    l_max: int = L_MAX

    def media_response(self, spend: np.ndarray, past: np.ndarray) -> np.ndarray:
        """Noiseless weekly media sales for `spend`, with carryover from `past`."""
        lags = self.l_max - 1
        padded = np.vstack([np.zeros((lags, spend.shape[1])), past, spend])
        weights = self.alpha ** np.arange(self.l_max)[:, None]
        weights = weights / weights.sum(axis=0)
        start = len(padded) - len(spend)
        carried = sum(
            weights[lag] * padded[start - lag : len(padded) - lag]
            for lag in range(self.l_max)
        )
        return (self.beta * np.tanh(self.lam * carried / 2)).sum(axis=1)


class Market:
    """Known-truth market that only reveals total sales."""

    def __init__(
        self,
        truth: Truth,
        history_spend: np.ndarray,
        initial_spend: np.ndarray,
        noise_rng: np.random.Generator,
        start: str = "2022-01-03",
    ):
        self.truth = truth
        self.channels = [f"x{i + 1}" for i in range(history_spend.shape[1])]
        self.initial_spend = initial_spend
        self.weekly_budget = float(initial_spend.sum())
        self._rng = noise_rng
        self._next_date = pd.Timestamp(start)
        self._past = np.zeros((truth.l_max - 1, len(self.channels)))
        self.history = self._advance(history_spend)

    @property
    def past_spend(self) -> np.ndarray:
        return self._past.copy()

    def step(self, weekly_spend: np.ndarray, weeks: int) -> pd.DataFrame:
        """Hold `weekly_spend` for `weeks` and return dates, spend and total sales."""
        weekly_spend = np.asarray(weekly_spend, dtype=float)
        if weekly_spend.shape != (len(self.channels),):
            raise ValueError(f"expected {len(self.channels)} channel spends")
        if not np.isfinite(weekly_spend).all() or (weekly_spend < 0).any():
            raise ValueError("spend must be finite and non-negative")
        return self._advance(np.tile(weekly_spend, (weeks, 1)))

    def _advance(self, spend: np.ndarray) -> pd.DataFrame:
        noise = self.truth.noise_sd * self._rng.standard_normal(len(spend))
        media = self.truth.media_response(spend, self._past)
        dates = pd.date_range(self._next_date, periods=len(spend), freq="7D")
        self._next_date = dates[-1] + pd.Timedelta(days=7)
        self._past = np.vstack([self._past, spend])[-(self.truth.l_max - 1) :]
        frame = pd.DataFrame(spend, columns=self.channels)
        frame.insert(0, "date", dates)
        frame["sales"] = self.truth.baseline + media + noise
        return frame


def make_market(
    scenario: str,
    n_channels: int = 4,
    seed: int = 0,
    history_weeks: int = 104,
    weekly_budget: float = 100_000.0,
    noise_sd: float = 8_000.0,
    spend_sd: float = 0.15,
    spend_corr: float = 0.6,
) -> Market:
    """Build a market. Truth, history and noise use separate streams of `seed`."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}, use one of {SCENARIOS}")
    if not 2 <= n_channels <= 4:
        raise ValueError("n_channels must be between 2 and 4")
    truth_rng, history_rng, noise_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )

    alpha = np.array([0.3, 0.5, 0.4, 0.6])[:n_channels]
    beta = np.array([90_000.0, 130_000.0, 70_000.0, 110_000.0])[:n_channels]
    half_saturation = np.array([0.7, 1.3, 0.8, 1.2])[:n_channels]
    shares = np.full(n_channels, 1 / n_channels)
    if scenario == "hidden_channel":
        beta[-1], half_saturation[-1] = 180_000.0, 1.0
        shares = np.append(np.full(n_channels - 1, 0.97 / (n_channels - 1)), 0.03)

    half_saturation = half_saturation * weekly_budget / n_channels
    half_saturation = half_saturation * truth_rng.lognormal(0, 0.15, n_channels)
    truth = Truth(
        alpha=np.clip(alpha + truth_rng.normal(0, 0.05, n_channels), 0.05, 0.9),
        lam=np.log(3) / half_saturation,
        beta=beta * truth_rng.lognormal(0, 0.15, n_channels),
        baseline=400_000.0,
        noise_sd=noise_sd,
    )

    common_sd = spend_sd * np.sqrt(spend_corr)
    own_sd = spend_sd * np.sqrt(1 - spend_corr)
    common = history_rng.normal(0, common_sd, (history_weeks, 1))
    own = history_rng.normal(0, own_sd, (history_weeks, n_channels))
    initial_spend = shares * weekly_budget
    return Market(truth, initial_spend * np.exp(common + own), initial_spend, noise_rng)
