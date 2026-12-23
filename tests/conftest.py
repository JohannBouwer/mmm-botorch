import numpy as np
import pytest
import xarray as xr
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

from mmm_botorch.bridge import ResponseBridge
from mmm_botorch.simulator import L_MAX, make_market

WEEKS = 4


@pytest.fixture(scope="session")
def market():
    return make_market("hidden_channel", n_channels=2, seed=1)


@pytest.fixture(scope="session")
def built_mmm(market):
    mmm = MMM(
        date_column="date",
        target_column="sales",
        channel_columns=market.channels,
        adstock=GeometricAdstock(l_max=L_MAX),
        saturation=LogisticSaturation(),
    )
    mmm.build_model(market.history.drop(columns="sales"), market.history["sales"])
    return mmm


@pytest.fixture(scope="session")
def posterior(market):
    """Hand-made draws, so the bridge tests need no sampling."""
    rng = np.random.default_rng(0)
    shape = (2, 5, len(market.channels))
    dims = ("chain", "draw", "channel")
    return xr.Dataset(
        {
            "adstock_alpha": (dims, rng.uniform(0.1, 0.8, shape)),
            "saturation_lam": (dims, rng.uniform(0.3, 3.0, shape)),
            "saturation_beta": (dims, rng.uniform(0.1, 0.6, shape)),
        },
        coords={"chain": range(2), "draw": range(5), "channel": market.channels},
    )


@pytest.fixture(scope="session")
def bridge(built_mmm, posterior, market):
    return ResponseBridge(built_mmm, posterior, market.past_spend, WEEKS)
