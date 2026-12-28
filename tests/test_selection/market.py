"""The simulated market of phase 4 in docs/test-selection-plan.md, in thousands."""

import numpy as np
import pandas as pd
from pymc_extras.prior import Prior
from pymc_marketing.mmm import (
    MMM,
    GeometricAdstock,
    LogisticSaturation,
    MichaelisMentenSaturation,
)

CHANNELS = ["A", "B", "C"]
SATURATION = {
    "logistic": LogisticSaturation,
    "michaelis_menten": MichaelisMentenSaturation,
}


def simulate_history(n=130):
    rng = np.random.default_rng(7)
    mean = np.array([10, 35, 55.0])
    spend = np.clip(mean * (1 + 0.18 * rng.standard_normal((n, 3))), 0.3 * mean, None)
    beta, k, alpha = [45, 110, 150], [12, 38, 50], [0.2, 0.4, 0.5]
    sales = 300 + 10 * rng.standard_normal(n)
    for i in range(3):
        w = alpha[i] ** np.arange(6)
        x = np.convolve(spend[:, i], w / w.sum())[:n]
        sales += beta[i] * np.tanh(x / k[i] / 2)
    df = pd.DataFrame(spend, columns=CHANNELS)
    df["date"] = pd.date_range("2024-06-03", periods=n, freq="W-MON")
    return df, pd.Series(sales, name="y")


def fit(curve, tune=2000, draws=1500, seed=0):
    X, y = simulate_history()
    mmm = MMM(
        date_column="date",
        target_column="y",
        channel_columns=CHANNELS,
        adstock=GeometricAdstock(l_max=6),
        saturation=SATURATION[curve](),
        model_config={"intercept": Prior("Normal", mu=0.6, sigma=0.15)},
    )
    mmm.fit(
        X,
        y,
        chains=4,
        tune=tune,
        draws=draws,
        target_accept=0.98,
        nuts_sampler="nutpie",
        random_seed=seed,
        progressbar=False,
    )
    return mmm
