"""How much do the priors drive the first decision on the stagnant scenario?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mmm_botorch.bridge import ResponseBridge
from mmm_botorch.metrics import optimal_path, path_response, remaining_uncertainty
from mmm_botorch.model import (
    PRIORS,
    FitSettings,
    ResponseModel,
    fit_mmm,
    window_noise_var,
)
from mmm_botorch.policies import Constraints, greedy
from mmm_botorch.simulator import make_market


def check(priors, seed, weeks=4):
    torch.set_num_threads(1)
    market = make_market("stagnant", seed=seed)
    data, start = market.history, market.initial_spend
    budget, scale = market.weekly_budget, float(data["sales"].max())
    settings = FitSettings(priors=priors)
    fit = fit_mmm(data, market.channels, budget, scale, settings, seed)
    bridge = ResponseBridge(fit.mmm, fit.posterior, market.past_spend, weeks)
    noise_var = window_noise_var(fit.posterior, weeks)
    model = ResponseModel(bridge, budget, scale, noise_var)

    # No move limit, so the choice shows what the model believes.
    free = Constraints(start, budget, max_move=1.0)
    choice = greedy(model, free, np.random.default_rng(seed))
    best = optimal_path(market.truth, market.past_spend, start, 1, weeks, 1.0)

    def true_sales(spend):
        path = np.atleast_2d(spend)
        return path_response(market.truth, path, market.past_spend, weeks).sum()

    predicted = bridge.forward_numpy(start, bridge.past)
    baseline = fit.posterior["intercept_contribution"].values * scale
    row = {
        "priors": priors,
        "seed": seed,
        "baseline_mean": baseline.mean(),
        "baseline_true": market.truth.baseline,
        "media_mean": predicted.mean(),
        "media_q05": np.quantile(predicted, 0.05),
        "media_q95": np.quantile(predicted, 0.95),
        "media_true": true_sales(start),
        "uncertainty": remaining_uncertainty(model, start),
        "loss_vs_best_pct": 100 * (1 - true_sales(choice) / true_sales(best)),
        "hold_loss_pct": 100 * (1 - true_sales(start) / true_sales(best)),
    }
    row |= {
        f"greedy_{c}": v for c, v in zip(market.channels, choice / budget, strict=True)
    }
    row |= {
        f"best_{c}": v for c, v in zip(market.channels, best[0] / budget, strict=True)
    }
    return row | fit.diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/prior_check"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    priors, seeds = zip(*product(PRIORS, range(args.seeds)), strict=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = pd.DataFrame(pool.map(check, priors, seeds))
    results.to_csv(args.out / "results.csv", index=False)
    print(results.round(3).T.to_string())


if __name__ == "__main__":
    main()
