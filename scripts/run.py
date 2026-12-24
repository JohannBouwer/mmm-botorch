import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from mmm_botorch.loop import Experiment, run_policies
from mmm_botorch.model import PRIORS, FitSettings
from mmm_botorch.policies import POLICIES
from mmm_botorch.simulator import SCENARIOS

COLORS = dict(
    zip(
        POLICIES,
        ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#666666"],
        strict=True,
    )
)
MARKERS = dict(zip(POLICIES, "osD^vPX", strict=True))
TIE = 100.0  # sales; smaller regret differences count as a tie
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def parse_args():
    parser = argparse.ArgumentParser(description="Compare budget policies.")
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    parser.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--weeks", type=int, default=4)
    parser.add_argument("--priors", default="default", choices=PRIORS)
    parser.add_argument("--jobs", type=int, default=4, help="runs in parallel")
    parser.add_argument("--out", type=Path, default=Path("results/comparison"))
    return parser.parse_args()


def run_one(experiment, policies, seed):
    torch.set_num_threads(1)
    return run_policies(experiment, policies, seed)


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def line_plot(results, column, title, ylabel, path, reference=None):
    scenarios = list(results["scenario"].unique())
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(5.2 * len(scenarios) + 1, 4.2), squeeze=False
    )
    for ax, scenario in zip(axes[0], scenarios, strict=True):
        part = results[results["scenario"] == scenario].dropna(subset=column)
        for policy, group in part.groupby("policy", sort=False):
            median = group.groupby("round")[column].median()
            ax.plot(
                median.index + 1,
                median / 1000,
                color=COLORS[policy],
                marker=MARKERS[policy],
                markersize=5,
                linewidth=2,
                label=policy,
            )
        if reference:
            median = part.groupby("round")[reference].median()
            ax.plot(
                median.index + 1, median / 1000, "--", color=INK, label="true optimum"
            )
        style(ax, scenario, ylabel)
        ax.set_xlabel("Round (last point: after the final refit)", color=MUTED)
        if column.startswith("spend"):
            ax.set_xlabel("Round", color=MUTED)
        ax.set_xticks(range(1, int(part["round"].max()) + 2))
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    save(fig, axes[0][-1], title, path)


def final_regret_plot(results, path):
    scenarios = list(results["scenario"].unique())
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(5.2 * len(scenarios) + 1, 4.2), squeeze=False
    )
    last = results[results["round"] == results["round"].max()]
    for ax, scenario in zip(axes[0], scenarios, strict=True):
        part = last[last["scenario"] == scenario]
        policies = list(part["policy"].unique())
        for i, policy in enumerate(policies):
            values = part.loc[part["policy"] == policy, "cumulative_regret"] / 1000
            ax.scatter(
                [i] * len(values),
                values,
                s=55,
                color=COLORS[policy],
                edgecolor="white",
                linewidth=1.5,
                label="one seed" if i == 0 else None,
                zorder=3,
            )
            ax.hlines(values.median(), i - 0.25, i + 0.25, color=INK, linewidth=2)
            ax.annotate(
                f"{values.median():.0f}",
                (i + 0.28, values.median()),
                color=INK,
                va="center",
                fontsize=9,
            )
        style(ax, scenario, "Cumulative regret (thousand sales)")
        ax.set_xticks(range(len(policies)), policies)
        ax.set_xlim(-0.5, len(policies) - 0.2)
        ax.set_ylim(bottom=0)
    save(fig, None, "Final regret: one dot per seed, bar at the median", path)


def save(fig, legend_ax, title, path):
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    if legend_ax is not None:
        legend_ax.legend(
            frameon=False, labelcolor=MUTED, loc="center left", bbox_to_anchor=(1, 0.5)
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarise(results):
    last = results[results["round"] == results["round"].max()]
    keys = ["scenario", "policy"]
    summary = last.groupby(keys, sort=False).agg(
        regret_median=("cumulative_regret", "median"),
        regret_mean=("cumulative_regret", "mean"),
        regret_sd=("cumulative_regret", "std"),
        regret_min=("cumulative_regret", "min"),
        regret_max=("cumulative_regret", "max"),
        uncertainty_median=("uncertainty", "median"),
    )
    pivot = last.pivot(
        index=["scenario", "seed"], columns="policy", values="cumulative_regret"
    )
    if "greedy" in pivot:
        paired = pivot.sub(pivot["greedy"], axis=0)
        wins = (paired < -TIE).groupby("scenario").sum().stack()
        summary["mean_regret_vs_greedy"] = paired.groupby("scenario").mean().stack()
        summary["seeds_better_than_greedy"] = wins
    summary["bad_fits"] = results.groupby(keys)["bad_fit"].sum()
    summary["fits"] = results.groupby(keys)["bad_fit"].size()
    return summary


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    experiments = [
        Experiment(
            scenario,
            args.channels,
            args.rounds,
            args.weeks,
            fit=FitSettings(priors=args.priors),
        )
        for scenario in args.scenarios
    ]
    config = {
        "experiments": [asdict(e) for e in experiments],
        "policies": list(args.policies),
        "seeds": args.seeds,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))

    frames = []
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as pool:
        futures = {
            pool.submit(run_one, experiment, list(args.policies), seed): (
                experiment.scenario,
                seed,
            )
            for seed in range(args.seeds)
            for experiment in experiments
        }
        for future in as_completed(futures):
            scenario, seed = futures[future]
            frame = future.result()
            frame.to_csv(args.out / f"raw_{scenario}_{seed}.csv", index=False)
            frames.append(frame)
            print(f"finished {scenario} seed={seed}", flush=True)

    results = pd.concat(frames)
    results["policy"] = pd.Categorical(results["policy"], list(args.policies))
    results = results.sort_values(["scenario", "seed", "policy", "round"])
    results["policy"] = results["policy"].astype(str)
    results.to_csv(args.out / "results.csv", index=False)
    summary = summarise(results)
    summary.to_csv(args.out / "summary.csv")
    print(summary.round(2).to_string())

    line_plot(
        results,
        "cumulative_regret",
        "Cumulative regret, median over seeds",
        "Thousand sales",
        args.out / "regret_by_round.png",
    )
    line_plot(
        results,
        "uncertainty",
        "Remaining posterior uncertainty, median over seeds",
        "Posterior sd (thousand sales)",
        args.out / "uncertainty_by_round.png",
    )
    last_channel = f"x{args.channels}"
    line_plot(
        results,
        f"spend_{last_channel}",
        f"Weekly spend on {last_channel}, median over seeds",
        "Thousand per week",
        args.out / "last_channel_spend.png",
        reference=f"optimal_{last_channel}",
    )
    final_regret_plot(results, args.out / "final_regret.png")


if __name__ == "__main__":
    main()
