"""What each candidate model says a test would show and a budget would earn."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from mmm_botorch.test_selection.designs import Cell, Design


class CandidateModel(Protocol):
    name: str

    def predict(self, design: Design) -> np.ndarray: ...
    def profit(self, budgets: np.ndarray) -> np.ndarray: ...


CURVES = {
    "logistic": lambda x, lam: torch.tanh(lam * x / 2),
    "michaelis_menten": lambda x, lam: x / (lam + x),
}
HEIGHT = {"logistic": "saturation_beta", "michaelis_menten": "saturation_alpha"}


@dataclass
class PymcMarketingModel:
    """A fitted MMM with geometric adstock, as one saturation curve per draw.

    `height`, `lam` and `alpha` are (draws, channels), in raw units of spend and sales.
    `current` is today's weekly spend. With `ramp_up`, the effect of a test builds up
    through carryover; without it, every week shows the settled effect.
    """

    name: str
    curve: str
    height: torch.Tensor
    lam: torch.Tensor
    alpha: torch.Tensor
    l_max: int
    channels: list[str]
    current: np.ndarray
    margin: float
    ramp_up: bool = True

    @classmethod
    def from_mmm(cls, name, mmm, curve, current, margin, n_draws=None, **settings):
        """Uses `n_draws` evenly spaced posterior draws, or all of them."""
        stacked = mmm.idata["posterior"].to_dataset().stack(sample=("chain", "draw"))
        size = stacked.sizes["sample"]
        keep = np.linspace(0, size - 1, n_draws or size).round().astype(int)
        channels = list(mmm.channel_columns)

        def draws(variable):
            values = stacked[variable].sel(channel=channels)
            return values.transpose("sample", "channel").values[keep].astype(float)

        spend_scale = np.asarray(mmm.data.get_channel_scale(), float)
        sales_scale = float(np.asarray(mmm.data.get_target_scale()))
        lam = draws("saturation_lam")
        return cls(
            name=name,
            curve=curve,
            height=torch.from_numpy(draws(HEIGHT[curve]) * sales_scale),
            # Per unit of spend for the logistic curve, in spend for the other one.
            lam=torch.from_numpy(
                lam / spend_scale if curve == "logistic" else lam * spend_scale
            ),
            alpha=torch.from_numpy(draws("adstock_alpha")),
            l_max=mmm.adstock.l_max,
            channels=channels,
            current=np.array(current, float),
            margin=margin,
            **settings,
        )

    def channel_sales(self, spend: torch.Tensor) -> torch.Tensor:
        """Settled weekly sales per channel for (..., draws or 1, channels) spend."""
        return self.height * CURVES[self.curve](spend, self.lam)

    def sales(self, spend: torch.Tensor) -> torch.Tensor:
        return self.channel_sales(spend).sum(-1)

    def effective_spend(self, cell: Cell) -> torch.Tensor:
        """Spend after carryover in each test week: (weeks, draws, channels)."""
        today = torch.from_numpy(self.current)
        change = torch.from_numpy(cell.ratios(self.channels) - 1) * today
        if not self.ramp_up:
            return (today + change)[:, None].expand(-1, len(self.lam), -1)
        weights = self.alpha ** torch.arange(self.l_max)[:, None, None]
        weights = weights / weights.sum(0)
        weeks = [
            sum(
                weights[lag] * change[week - lag]
                for lag in range(min(week + 1, self.l_max))
            )
            for week in range(cell.weeks)
        ]
        return today + torch.stack(weeks)

    def volume_change(self, cell: Cell, channel: str) -> torch.Tensor:
        """Average change in a channel's volume, in percent, per draw."""
        ratio = cell.ratios(self.channels)[:, self.channels.index(channel)].mean()
        return torch.full((len(self.lam),), 100 * (ratio - 1), dtype=torch.float64)

    def predict(self, design: Design) -> np.ndarray:
        columns = []
        for cell in design.cells:
            for outcome in cell.outcomes:
                if outcome == "sales":
                    today = self.sales(torch.from_numpy(self.current))
                    lift = self.sales(self.effective_spend(cell)) - today
                    columns.append(lift.mean(0))
                else:
                    channel = outcome.removesuffix("_volume")
                    columns.append(self.volume_change(cell, channel))
        return torch.stack(columns, 1).numpy()

    def profit_torch(self, X: torch.Tensor) -> torch.Tensor:
        """(budgets, 1, channels) -> (budgets, draws, 1), per year."""
        return 52 * (self.margin * self.sales(X)[..., None] - X.sum(-1, keepdim=True))

    def profit(self, budgets: np.ndarray) -> np.ndarray:
        X = torch.from_numpy(np.asarray(budgets, float))[:, None]
        return torch.cat([self.profit_torch(x) for x in X.split(100)])[..., 0].T.numpy()


@dataclass
class MediatorModel(PymcMarketingModel):
    """The same MMM, but part of one channel's volume is driven by another channel.

    `share` holds, per draw, the share of the mediator's volume today that `source`
    drives. That part moves in proportion to the direct sales effect of `source`.
    """

    source: str = ""
    mediator: str = ""
    share: torch.Tensor | None = None

    @classmethod
    def from_model(cls, name, model: PymcMarketingModel, source, mediator, share):
        fields = {**vars(model), "name": name}
        share = torch.as_tensor(np.array(share, float))
        return cls(**fields, source=source, mediator=mediator, share=share)

    def _volume_factor(self, spend):
        source = self.channels.index(self.source)
        today = self.channel_sales(torch.from_numpy(self.current))[..., source]
        ratio = self.channel_sales(spend)[..., source] / today
        return 1 - self.share + self.share * ratio

    def sales(self, spend):
        is_mediator = torch.tensor([c == self.mediator for c in self.channels])
        factor = self._volume_factor(spend)[..., None]
        return super().sales(torch.where(is_mediator, spend * factor, spend))

    def volume_change(self, cell, channel):
        change = super().volume_change(cell, channel)
        if channel != self.mediator:
            return change
        own = torch.from_numpy(cell.ratios(self.channels))
        own = own[:, self.channels.index(channel), None]
        factor = self._volume_factor(self.effective_spend(cell))
        return 100 * ((own * factor).mean(0) - 1)
