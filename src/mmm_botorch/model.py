import time
from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
import torch
import xarray as xr
from botorch.models.ensemble import EnsembleModel
from pymc_extras.prior import Prior
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.mmm.scaling import FixedScaling, Scaling

from mmm_botorch.bridge import ResponseBridge
from mmm_botorch.kg import DrawResponse
from mmm_botorch.simulator import L_MAX


def _priors(baseline_sd, lam, beta_sd, alpha):
    return {
        "intercept": Prior("Normal", mu=0.5, sigma=baseline_sd),
        "saturation_lam": Prior("Gamma", alpha=lam[0], beta=lam[1], dims="channel"),
        "saturation_beta": Prior("HalfNormal", sigma=beta_sd, dims="channel"),
        "adstock_alpha": Prior("Beta", alpha=alpha[0], beta=alpha[1], dims="channel"),
    }


# Weekly spend is divided by the total budget, so `lam` = log(3) / half-saturation
# share. The default puts 90% on a half-saturation between 5% and 200% of the budget.
_WIDE_LAM = Prior("LogNormal", mu=np.log(3.5), sigma=1.1, dims="channel")

# "narrow_lam" keeps the pymc-marketing channel priors and was too sure of itself.
PRIORS = {
    "default": _priors(0.2, (3, 1), 2.0, (1, 3)) | {"saturation_lam": _WIDE_LAM},
    "narrow_lam": _priors(0.2, (3, 1), 2.0, (1, 3)),
    "tight": _priors(0.1, (9, 3), 0.5, (3, 6)),
    "wide": _priors(0.4, (1.5, 0.5), 4.0, (1, 1)),
}


@dataclass(frozen=True)
class FitSettings:
    draws: int = 500
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.95
    priors: str = "default"
    max_divergence_rate: float = 0.01
    max_rhat: float = 1.05


@dataclass
class Fit:
    mmm: MMM
    posterior: xr.Dataset
    diagnostics: dict


def fit_mmm(
    data: pd.DataFrame,
    channels: list[str],
    spend_scale: float,
    sales_scale: float,
    settings: FitSettings,
    seed: int,
) -> Fit:
    """Fit the MMM with fixed scales, so priors mean the same thing at every refit."""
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
        model_config=PRIORS[settings.priors],
    )
    started = time.perf_counter()
    idata = mmm.fit(
        data.drop(columns="sales"),
        data["sales"],
        draws=settings.draws,
        tune=settings.tune,
        chains=settings.chains,
        target_accept=settings.target_accept,
        nuts_sampler="nutpie",
        random_seed=seed,
        progressbar=False,
    )
    seconds = time.perf_counter() - started
    names = [rv.name for rv in mmm.model.free_RVs]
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
        "fit_seconds": seconds,
    }
    return Fit(mmm, posterior, diagnostics)


class ResponseModel(EnsembleModel):
    """Posterior over window media sales as a function of budget shares.

    Inputs are shares of the weekly budget and outputs are multiples of
    `sales_scale`, which keeps the optimiser well conditioned. Only knowledge gradient
    needs `draws` and `rounds_left` (rounds that can still use what this one teaches).
    """

    def __init__(
        self,
        bridge: ResponseBridge,
        weekly_budget: float,
        sales_scale: float,
        noise_var: float,
        draw: int | None = None,
        draws: DrawResponse | None = None,
        rounds_left: int = 0,
    ):
        super().__init__()
        self._num_outputs = 1
        self.bridge = bridge
        self.weekly_budget = weekly_budget
        self.sales_scale = sales_scale
        self.noise_var = noise_var
        self.draw = draw
        self.draws = draws
        self.rounds_left = rounds_left

    def single_draw(self, draw: int) -> "ResponseModel":
        return ResponseModel(
            self.bridge, self.weekly_budget, self.sales_scale, self.noise_var, draw
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        values = self.bridge(X * self.weekly_budget) / self.sales_scale
        if self.draw is not None:
            values = values[..., [self.draw]]
        return values.transpose(-1, -2).unsqueeze(-1)


def window_noise_var(posterior: xr.Dataset, weeks: int) -> float:
    """Noise variance of sales summed over the window, in scaled units."""
    return weeks * float(np.mean(posterior["y_sigma"].values ** 2))
