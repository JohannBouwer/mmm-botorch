from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mmm_botorch.bridge import ResponseBridge
from mmm_botorch.kg import DrawResponse
from mmm_botorch.metrics import optimal_path, path_response, remaining_uncertainty
from mmm_botorch.model import FitSettings, ResponseModel, fit_mmm, window_noise_var
from mmm_botorch.policies import POLICIES, Constraints
from mmm_botorch.simulator import L_MAX, make_market


@dataclass(frozen=True)
class Experiment:
    scenario: str
    n_channels: int = 4
    rounds: int = 10
    weeks: int = 4
    max_move: float = 0.05
    fit: FitSettings = field(default_factory=FitSettings)


def run_policies(
    experiment: Experiment, policies: list[str], seed: int
) -> pd.DataFrame:
    """Run each policy on the same market. One row per policy and round.

    Row `rounds` is the closing state: the refit after the last observation, with the
    carryover that arrives once spending stops. The first fit is shared.
    """
    weeks = experiment.weeks
    rows = []
    first_fit = bridge = None
    for name in policies:
        market = make_market(experiment.scenario, experiment.n_channels, seed)
        start, budget = market.initial_spend, market.weekly_budget
        first_past, data = market.past_spend, market.history
        sales_scale = float(data["sales"].max())
        rng = np.random.default_rng([seed, 1])
        spend, path, states = start, [], []
        for round_ in range(experiment.rounds + 1):
            if round_ == 0 and first_fit is not None:
                fit = first_fit
            else:
                fit = fit_mmm(
                    data,
                    market.channels,
                    budget,
                    sales_scale,
                    experiment.fit,
                    seed=1000 * seed + round_,
                )
                first_fit = first_fit or fit
            if bridge is None:
                bridge = ResponseBridge(
                    fit.mmm, fit.posterior, market.past_spend, weeks
                )
            bridge.update(fit.posterior, market.past_spend)
            noise_var = window_noise_var(fit.posterior, weeks)
            model = ResponseModel(
                bridge,
                budget,
                sales_scale,
                noise_var,
                draws=DrawResponse(
                    fit.posterior, market.past_spend, weeks, budget, L_MAX
                ),
                rounds_left=max(experiment.rounds - 1 - round_, 0),
            )
            uncertainty = remaining_uncertainty(model, start)
            states.append({"uncertainty": uncertainty, **fit.diagnostics})
            print(
                f"{experiment.scenario} seed={seed} {name} round={round_} "
                f"divergences={fit.diagnostics['divergences']} "
                f"rhat={fit.diagnostics['max_rhat']:.3f}",
                flush=True,
            )
            if round_ == experiment.rounds:
                break
            constraints = Constraints(spend, budget, experiment.max_move)
            spend = POLICIES[name](model, constraints, rng)
            path.append(spend)
            observed = market.step(spend, weeks)
            data = pd.concat([data, observed], ignore_index=True)

        best = optimal_path(
            market.truth, first_past, start, len(path), weeks, experiment.max_move
        )
        achieved = path_response(market.truth, np.array(path), first_past, weeks)
        possible = path_response(market.truth, best, first_past, weeks)
        regret = np.cumsum(possible - achieved)
        closing = np.full(len(start), np.nan)
        for round_, state in enumerate(states):
            row = {
                "scenario": experiment.scenario,
                "seed": seed,
                "policy": name,
                "round": round_,
                "media_sales": achieved[round_],
                "optimal_media_sales": possible[round_],
                "cumulative_regret": regret[round_],
                **state,
            }
            spends = (path + [closing])[round_], np.vstack([best, closing])[round_]
            for prefix, values in zip(("spend", "optimal"), spends, strict=True):
                pairs = zip(market.channels, values, strict=True)
                row |= {f"{prefix}_{c}": v for c, v in pairs}
            rows.append(row)
    return pd.DataFrame(rows)
