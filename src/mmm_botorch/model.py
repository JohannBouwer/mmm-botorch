"""The MMM, and what its posterior draws say about sales and profit of a plan."""

from copy import copy
from dataclasses import dataclass

import arviz as az
import numpy as np
import nutpie
import pandas as pd
import torch
import xarray as xr
from botorch.models.ensemble import EnsembleModel
from pymc_extras.prior import Prior
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.scaling import FixedScaling, Scaling
from torch import Tensor

from mmm_botorch.simulator import L_MAX

# Sales are divided by the best week of the history. Weekly spend is divided by the
# typical total budget, so `lam` = log(3) / half-saturation share.
PRIORS = {
    "intercept": Prior("Normal", mu=0.5, sigma=0.2),
    # 90% on a half-saturation between 5% and 200% of the budget.
    "saturation_lam": Prior("LogNormal", mu=np.log(3.5), sigma=1.1, dims="channel"),
    # A channel is unlikely to sell more than half of the best week, and weekly noise is
    # unlikely to be more than a fifth of it.
    "saturation_beta": Prior("HalfNormal", sigma=0.25, dims="channel"),
    "adstock_alpha": Prior("Beta", alpha=1, beta=3, dims="channel"),
    "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=0.1), dims="date"),
}


@dataclass(frozen=True)
class FitSettings:
    draws: int = 500
    tune: int = 500
    chains: int = 4
    target_accept: float = 0.95
    max_divergence_rate: float = 0.01
    max_rhat: float = 1.05


def build_mmm(
    data: pd.DataFrame,
    channels: list[str],
    spend_scale: float,
    sales_scale: float,
    priors: dict = PRIORS,
) -> MMM:
    """The scales are fixed, so priors mean the same thing at every refit."""
    mmm = MMM(
        date_column="date",
        target_column="sales",
        channel_columns=channels,
        adstock=GeometricAdstock(l_max=L_MAX),
        saturation=LogisticSaturation(),
        scaling=Scaling(
            target=FixedScaling(dims=(), value=sales_scale),
            channel=FixedScaling(dims=(), value=spend_scale),
        ),
        model_config=priors,
    )
    mmm.build_model(data[["date", *channels]], data["sales"])
    return mmm


_COMPILED = {}


def _compiled(mmm: MMM, names: list[str], key: tuple):
    """Compile once per market: refits only change the data, compiling takes ~40 s."""
    if key not in _COMPILED:
        _COMPILED.clear()
        _COMPILED[key] = nutpie.compile_pymc_model(mmm.model, var_names=names)
    compiled = _COMPILED[key]
    used = {var.name for var in compiled.shared_var_keys}
    values = {
        name: var.get_value()
        for name, var in mmm.model.named_vars.items()
        if name in used
    }
    if set(values) != used:
        raise RuntimeError(f"cannot refresh model data: {used - set(values)}")
    return compiled.with_data(**values)


def fit_mmm(
    data: pd.DataFrame,
    channels: list[str],
    spend_scale: float,
    sales_scale: float,
    settings: FitSettings,
    seed: int,
) -> tuple[xr.Dataset, dict]:
    """Posterior draws and convergence diagnostics."""
    mmm = build_mmm(data, channels, spend_scale, sales_scale)
    names = [rv.name for rv in mmm.model.free_RVs]
    # Everything the compiled code may hold fixed is part of the key.
    key = (tuple(channels), spend_scale, sales_scale)
    idata = nutpie.sample(
        _compiled(mmm, names, key),
        draws=settings.draws,
        tune=settings.tune,
        chains=settings.chains,
        cores=settings.chains,
        target_accept=settings.target_accept,
        seed=seed,
        progress_bar=False,
    )
    posterior = idata["posterior"].to_dataset()[names].load()
    rhat = az.rhat(posterior)
    divergences = int(idata["sample_stats"]["diverging"].sum())
    max_rhat = max(float(rhat[name].max()) for name in names)
    rate = divergences / (settings.draws * settings.chains)
    healthy = rate <= settings.max_divergence_rate and max_rhat <= settings.max_rhat
    diagnostics = {
        "divergences": divergences,
        "max_rhat": max_rhat,
        "bad_fit": not healthy,
    }
    return posterior, diagnostics


class ProfitDraws:
    """Sales and profit of a plan under every posterior draw, in pure torch.

    A plan is a `... x channels` tensor of shares: spend divided by `unit`, the average
    weekly total of the history. Results are `... x n_draws`, divided by `sales_scale`.
    """

    def __init__(
        self,
        posterior: xr.Dataset,
        past_spend: np.ndarray,
        spend_scale: float,
        sales_scale: float,
        unit: float,
    ):
        stacked = posterior.stack(sample=("chain", "draw"))

        def draws(name):
            values = stacked[name].transpose("sample", ...).values
            return torch.tensor(np.array(values), dtype=torch.float64)

        self.lam = draws("saturation_lam")
        self.beta = draws("saturation_beta")
        self.intercept = draws("intercept_contribution")
        self.noise_sd = draws("y_sigma")
        self.n_draws = len(self.lam)
        self.per_share = unit / spend_scale
        self.cost = unit / sales_scale
        weights = draws("adstock_alpha")[:, None, :] ** torch.arange(L_MAX)[:, None]
        weights = weights / weights.sum(dim=1, keepdim=True)
        # The latest week comes first, to line up with lags 1, 2, ...
        past = torch.tensor(past_spend[::-1][: L_MAX - 1] / spend_scale)
        self.carryover = (weights[:, 1:] * past).sum(dim=1)
        self.first_weight = weights[:, 0]

    def only(self, index: int) -> "ProfitDraws":
        """The same, but with a single draw: one version of the truth."""
        one = copy(self)
        for name, value in vars(self).items():
            if isinstance(value, Tensor):
                setattr(one, name, value[index : index + 1])
        one.n_draws = 1
        return one

    def sales(self, shares: Tensor) -> Tensor:
        """Expected sales this week, baseline and carryover from the past included.

        This is what a test shows, apart from noise.
        """
        spend = self.first_weight * self.per_share * shares[..., None, :]
        media = self.beta * torch.tanh(self.lam * (self.carryover + spend) / 2)
        return media.sum(-1) + self.intercept

    def profit(self, shares: Tensor) -> Tensor:
        """Media sales minus spend per week, if the plan keeps running."""
        curve = torch.tanh(self.lam * self.per_share * shares[..., None, :] / 2)
        return (self.beta * curve).sum(-1) - self.cost * shares.sum(-1, keepdim=True)


class ProfitModel(EnsembleModel):
    """BoTorch model of settled weekly profit, with one ensemble member per draw.

    `week` counts from 0, and `rounds_left` is the number of weeks that can still use
    what this one teaches.
    """

    def __init__(self, draws: ProfitDraws, rounds_left: int = 0, week: int = 0):
        super().__init__()
        self._num_outputs = 1
        self.draws, self.rounds_left, self.week = draws, rounds_left, week

    def forward(self, X: Tensor) -> Tensor:
        return self.draws.profit(X).transpose(-1, -2).unsqueeze(-1)
