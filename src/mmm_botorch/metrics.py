"""The best plan, and what a fit believes next to the truth."""

import numpy as np
import xarray as xr

from mmm_botorch.simulator import WEEKLY_BUDGET, Truth


def best_spend(lam, beta) -> np.ndarray:
    """Settled spend per channel where one more unit of spend brings one of sales."""
    steepest = np.maximum(lam * beta / 2, 1.0)  # slope at zero; below 1 it never pays
    return 2 / lam * np.arccosh(np.sqrt(steepest))


def best_path(truth: Truth, start: np.ndarray, rounds: int, step: float) -> np.ndarray:
    """Spend of someone who knows the truth: go to the best plan and stay there."""
    target, path = best_spend(truth.lam, truth.beta), [start]
    for _ in range(rounds):
        path.append(np.clip(target, path[-1] - step, path[-1] + step))
    return np.array(path[1:])


def reference_shares(d: int) -> np.ndarray:
    """An equal split, twice (once as the starting split), and one 40% split each."""
    focused = np.full((d, d), 0.6 / (d - 1))
    np.fill_diagonal(focused, 0.4)
    return np.vstack([np.full((2, d), 1 / d), focused])


def beliefs(
    posterior: xr.Dataset, truth: Truth, spend_scale: float, sales_scale: float
) -> dict:
    """What a fit believes, next to the truth.

    `kpi_sd` is the uncertainty about expected weekly sales, baseline included, averaged
    over fixed budget splits. `lam` is per `spend_scale`, `beta` is in sales, and
    `best_total` is the total budget with the highest settled profit.
    """
    stacked = posterior.stack(sample=("chain", "draw"))
    lam = stacked["saturation_lam"].transpose("sample", "channel").values
    beta = stacked["saturation_beta"].transpose("sample", "channel").values
    beta = beta * sales_scale
    baseline = stacked["intercept_contribution"].values * sales_scale
    shares = reference_shares(lam.shape[1]) * WEEKLY_BUDGET / spend_scale
    media = (beta[:, None] * np.tanh(lam[:, None] * shares / 2)).sum(-1)
    row = {"kpi_sd": (baseline[:, None] + media).std(axis=0).mean()}
    for name, draws, true in (
        ("lam", lam, truth.lam * spend_scale),
        ("beta", beta, truth.beta),
    ):
        for i, channel in enumerate(posterior["channel"].values):
            low, high = np.quantile(draws[:, i], [0.05, 0.95])
            row |= {
                f"{name}_mean_{channel}": draws[:, i].mean(),
                f"{name}_q05_{channel}": low,
                f"{name}_q95_{channel}": high,
                f"{name}_true_{channel}": true[i],
            }
    total = best_spend(lam / spend_scale, beta).sum(axis=1)
    low, middle, high = np.quantile(total, [0.05, 0.5, 0.95])
    return row | {
        "best_total_q05": low,
        "best_total_q50": middle,
        "best_total_q95": high,
        "best_total_true": best_spend(truth.lam, truth.beta).sum(),
    }
