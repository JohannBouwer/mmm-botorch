import numpy as np
import pytest
import xarray as xr

from mmm_botorch.model import ProfitDraws
from mmm_botorch.simulator import make_market

SCALE, SALES, UNIT = 1e5, 6e5, 1.1e5


@pytest.fixture(scope="session")
def market():
    return make_market(0)


def make_draws(market, n, lam_sd, beta_sd, noise_sd):
    """Hand-made posterior draws around the truth, so most tests need no sampling."""
    truth, rng = market.truth, np.random.default_rng(0)
    dims, size = ("chain", "draw", "channel"), (2, n, 4)
    lam = truth.lam * SCALE * rng.lognormal(0, lam_sd, size)
    beta = truth.beta / SALES * rng.lognormal(0, beta_sd, size)
    posterior = xr.Dataset(
        {
            "saturation_lam": (dims, lam),
            "saturation_beta": (dims, beta),
            "adstock_alpha": (dims, np.broadcast_to(truth.alpha, size)),
            "intercept_contribution": (dims[:2], np.full(size[:2], 0.6)),
            "y_sigma": (dims[:2], np.full(size[:2], noise_sd)),
        },
        coords={"channel": market.channels},
    )
    return ProfitDraws(posterior, market.past_spend, SCALE, SALES, UNIT)


@pytest.fixture(scope="session")
def certain(market):
    """Draws that all equal the truth, apart from rounding."""
    return make_draws(market, 20, 1e-6, 1e-6, noise_sd=0.015)


@pytest.fixture(scope="session")
def uncertain(market):
    """Draws that disagree about saturation, so there is something to learn."""
    return make_draws(market, 200, 0.5, 0.3, noise_sd=0.005)
