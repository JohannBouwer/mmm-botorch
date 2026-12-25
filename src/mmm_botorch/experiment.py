"""Does exploring pay? `kg` with different weights on learning against `greedy`.

Every week a policy sets the spend per channel, and with it the total budget. It sees
the sales, and the MMM is refitted every two weeks. One unit of sales counts as one unit
of revenue, and profit is revenue minus ad spend.

Run with `python -m mmm_botorch.experiment`. Finished runs are kept and skipped.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mmm_botorch.metrics import beliefs, best_path
from mmm_botorch.model import FitSettings, ProfitDraws, ProfitModel, fit_mmm
from mmm_botorch.policies import POLICIES, Constraints
from mmm_botorch.simulator import L_MAX, WEEKLY_BUDGET, make_market


@dataclass(frozen=True)
class Experiment:
    history_weeks: int = 52
    rounds: int = 52  # weekly decisions
    refit_every: int = 2
    # As shares of the average weekly total in the history:
    max_move: float = 0.15  # per channel and week
    total_range: tuple[float, float] = (0.5, 2.5)
    fit: FitSettings = FitSettings()


CURVE_SPEND = np.linspace(0, 100_000, 41)  # per channel and week


def fit_seed(seed: int, round_: int) -> int:
    return 1000 * seed + round_


def run_policy(experiment: Experiment, name: str, seed: int) -> pd.DataFrame:
    """One policy on one market: one row per week, and a closing row with the tail."""
    market = make_market(seed, experiment.history_weeks)
    truth, data, channels = market.truth, market.history, market.channels
    sales_scale = float(data["sales"].max())
    unit = float(data[channels].sum(axis=1).mean())
    start = np.full(len(channels), unit / len(channels))
    first_past, rounds = market.past_spend, experiment.rounds
    rng = np.random.default_rng([seed, 1])
    spend, path, states = start, [], []
    for round_ in range(rounds + 1):
        refitted = round_ % experiment.refit_every == 0 or round_ == rounds
        if refitted:
            posterior, diagnostics = fit_mmm(
                data,
                channels,
                WEEKLY_BUDGET,
                sales_scale,
                experiment.fit,
                fit_seed(seed, round_),
            )
            state = beliefs(posterior, truth, WEEKLY_BUDGET, sales_scale) | diagnostics
            rate = f"rhat={state['max_rhat']:.3f}"
            print(f"seed={seed} {name} round={round_} {rate}", flush=True)
        states.append({"refitted": refitted, **state})
        if round_ == rounds:
            break
        # What this week teaches can only be used after the next refit.
        next_refit = (round_ // experiment.refit_every + 1) * experiment.refit_every
        draws = ProfitDraws(
            posterior, market.past_spend, WEEKLY_BUDGET, sales_scale, unit
        )
        model = ProfitModel(draws, rounds_left=max(rounds - next_refit, 0))
        constraints = Constraints(
            spend, unit, experiment.max_move, experiment.total_range
        )
        spend = POLICIES[name](model, constraints, rng)
        path.append(spend)
        data = pd.concat([data, market.step(spend)], ignore_index=True)

    def weekly(plan):
        """Real profit per week without noise; the last entry is the carryover tail."""
        padded = np.vstack([plan, np.zeros((L_MAX - 1, len(channels)))])
        sales = truth.media_response(padded, first_past)
        return np.append(sales[:rounds] - plan.sum(axis=1), sales[rounds:].sum())

    path = np.array(path)
    best = best_path(truth, start, rounds, experiment.max_move * unit)
    frame = pd.DataFrame(states)
    frame.insert(0, "round", range(rounds + 1))
    frame.insert(0, "policy", name)
    frame.insert(0, "seed", seed)
    frame["average_total"] = unit
    frame["profit"], frame["best_profit"] = weekly(path), weekly(best)
    closing = np.full((1, len(channels)), np.nan)
    frame[[f"spend_{c}" for c in channels]] = np.vstack([path, closing])
    return frame


def run_one(seed: int, policy: str, out: Path) -> str:
    torch.set_num_threads(1)
    frame = run_policy(Experiment(), policy, seed)
    frame.to_csv(out / f"results_{seed}_{policy}.csv", index=False)
    return f"seed {seed} {policy}"


def saturation_curves(out: Path, seed: int) -> pd.DataFrame:
    """Saturation curves of one market before the test and after it, per policy.

    The runs do not store their draws. Everything is seeded, so the saved spend rebuilds
    the data and a refit gives the same model. Raises if it does not match the run.
    """
    torch.set_num_threads(1)
    experiment, frames = Experiment(), []
    for policy in ("all", *POLICIES):  # "all" is before the test, the same for each
        before = policy == "all"
        market = make_market(seed, experiment.history_weeks)
        data, channels, truth = market.history, market.channels, market.truth
        sales_scale = float(data["sales"].max())
        saved = pd.read_csv(out / f"results_{seed}_{'hold' if before else policy}.csv")
        round_ = 0 if before else experiment.rounds
        for spend in saved[[f"spend_{c}" for c in channels]].to_numpy()[:round_]:
            data = pd.concat([data, market.step(spend)], ignore_index=True)
        posterior, _ = fit_mmm(
            data,
            channels,
            WEEKLY_BUDGET,
            sales_scale,
            experiment.fit,
            fit_seed(seed, round_),
        )
        stacked = posterior.stack(sample=("chain", "draw"))
        for i, channel in enumerate(channels):
            lam = stacked["saturation_lam"].sel(channel=channel).values
            beta = stacked["saturation_beta"].sel(channel=channel).values * sales_scale
            expected = saved[f"beta_mean_{channel}"].iloc[round_]
            if not np.isclose(beta.mean(), expected, rtol=1e-3):
                raise RuntimeError(f"refit differs: seed {seed} {policy}")
            curves = np.tanh(lam[:, None] * CURVE_SPEND / WEEKLY_BUDGET / 2)
            low, middle, high = np.quantile(
                beta[:, None] * curves, [0.05, 0.5, 0.95], axis=0
            )
            true = truth.beta[i] * np.tanh(truth.lam[i] * CURVE_SPEND / 2)
            columns = {"spend": CURVE_SPEND, "q05": low, "q50": middle, "q95": high}
            labels = {"seed": seed, "policy": policy, "channel": channel}
            frames.append(pd.DataFrame(labels | columns | {"true": true}))
    return pd.concat(frames)


def run(out: Path, seeds: int, jobs: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    config = asdict(Experiment()) | {"policies": list(POLICIES), "seeds": seeds}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    todo = [
        (seed, policy)
        for seed in range(seeds)
        for policy in POLICIES
        if not (out / f"results_{seed}_{policy}.csv").exists()
    ]
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(run_one, *t, out) for t in todo]):
            print(f"finished {future.result()}", flush=True)
        if todo or not (out / "curves.csv").exists():
            frames = pool.map(saturation_curves, [out] * seeds, range(seeds))
            pd.concat(frames).round(1).to_csv(out / "curves.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("notebooks/data"))
    parser.add_argument("--seeds", type=int, default=12, help="number of markets")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.seeds, args.jobs)
