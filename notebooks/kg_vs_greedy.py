import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="KG against greedy")


@app.cell(hide_code=True)
def _():
    import json
    import subprocess
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    HERE = mo.notebook_dir()
    DATA = HERE / "data"
    plt.style.use(HERE / "paper.mplstyle")
    INK, STONE = "#1F1B16", "#B5AB9C"
    CLARET, BLUE = "#9E2F28", "#1F5A73"
    CHANNELS = ["x1", "x2", "x3", "x4"]
    POLICIES = ["greedy", "kg-0.25", "kg-0.5", "kg-1", "hold"]
    ACTIVE = POLICIES[:-1]
    return (
        ACTIVE,
        BLUE,
        CHANNELS,
        CLARET,
        DATA,
        HERE,
        INK,
        POLICIES,
        STONE,
        json,
        mo,
        np,
        pd,
        plt,
        subprocess,
        sys,
    )


@app.cell(hide_code=True)
def _(CHANNELS, DATA, POLICIES, json, np, pd, subprocess, sys):
    # Runs the experiment only if results are missing. Finished runs are reused.
    config = json.loads((DATA / "config.json").read_text())
    WEEKS, SEEDS = config["rounds"], config["seeds"]
    _files = [DATA / f"results_{s}_{p}.csv" for s in range(SEEDS) for p in POLICIES]
    if not all(f.exists() for f in [*_files, DATA / "curves.csv"]):
        command = [sys.executable, "-m", "mmm_botorch.experiment"]
        subprocess.run([*command, "--out", str(DATA)], check=True)

    results = pd.concat(map(pd.read_csv, _files))
    results["policy"] = pd.Categorical(results["policy"], POLICIES)
    results["total_width"] = results["best_total_q95"] - results["best_total_q05"]
    for _name in ("lam", "beta"):
        _widths = [
            np.log(results[f"{_name}_q95_{c}"] - results[f"{_name}_q05_{c}"])
            for c in CHANNELS
        ]
        results[f"{_name}_width"] = np.exp(np.mean(_widths, axis=0))
    results = results.sort_values(["seed", "policy", "round"], ignore_index=True)

    def bootstrap(values, n=10_000):
        """90% interval of the mean over markets."""
        picks = np.random.default_rng(0).integers(len(values), size=(n, len(values)))
        return np.quantile(np.asarray(values)[picks].mean(axis=1), [0.05, 0.95])

    def interval(values, digits=0):
        low, high = bootstrap(values)
        return f"{np.mean(values):+,.{digits}f} ({low:+,.{digits}f} to {high:+,.{digits}f})"

    def earned(first=0, last=10_000, column="profit"):
        """Profit per market and policy over some weeks, in thousand."""
        part = results[results["round"].between(first, last)]
        sums = part.groupby(["seed", "policy"], observed=True)[column].sum()
        return sums.unstack("policy") / 1000

    return SEEDS, WEEKS, bootstrap, config, earned, interval, results


@app.cell(hide_code=True)
def _(POLICIES, WEEKS, bootstrap, earned, interval, np, pd, results):
    profit, best = earned(), earned(column="best_profit")["hold"]
    main_table = pd.DataFrame(
        {
            "Profit, 52 weeks": profit.mean().round(0).astype(int),
            "% of best plan": (100 * profit.div(best, axis=0)).mean().round(1),
            "Against greedy": [
                "–" if p == "greedy" else interval(profit[p] - profit["greedy"])
                for p in POLICIES
            ],
            "Better than greedy in": [
                "–"
                if p == "greedy"
                else f"{(profit[p] > profit['greedy']).sum()} of {len(profit)}"
                for p in POLICIES
            ],
            "Against kg-1": [
                "–" if p == "kg-1" else interval(profit[p] - profit["kg-1"])
                for p in POLICIES
            ],
        }
    ).rename_axis("Policy")

    quarters = []
    for _start in range(0, WEEKS, 13):
        _part = earned(_start, _start + 12) / 13
        for _policy in POLICIES[1:4]:
            _gap = _part[_policy] - _part["greedy"]
            _low, _high = bootstrap(_gap)
            quarters.append((_policy, _start // 13 + 1, _gap.mean(), _low, _high))
    quarters = pd.DataFrame(
        quarters, columns=["policy", "quarter", "mean", "low", "high"]
    )

    MEASURES = {
        "kpi_sd": "Expected sales",
        "lam_width": "lam",
        "beta_width": "beta",
        "total_width": "Best total budget",
    }
    _columns = list(MEASURES)
    _first = results.groupby(["seed", "policy"], observed=True)[_columns].transform(
        "first"
    )
    relative = results[["seed", "policy", "round"]].copy()
    relative[_columns] = 100 * results[_columns] / _first
    _end = relative[relative["round"] == WEEKS]
    left_table = (
        _end.groupby("policy", observed=True)[_columns].mean().round(0).astype(int)
    )
    left_table = left_table.rename(columns=MEASURES).rename_axis("Policy")
    _wide = _end.pivot(index="seed", columns="policy", values="total_width")
    left_table["Best total, against greedy (points)"] = [
        "–" if p == "greedy" else interval(_wide[p] - _wide["greedy"]) for p in POLICIES
    ]

    # Budget moved per week, summed over channels.
    _played = results[results["round"] < WEEKS]
    _moves = [
        (_played[f"spend_{c}"] / _played["average_total"])
        .groupby([_played["seed"], _played["policy"]], observed=True)
        .diff()
        .abs()
        for c in ("x1", "x2", "x3", "x4")
    ]
    _total = 100 * np.sum(_moves, axis=0)
    _by = [_played["policy"], _played["round"] // 13 + 1]
    moved_table = (
        pd.Series(_total, index=_played.index).groupby(_by, observed=True).mean()
    )
    moved_table = moved_table.unstack().round(1).drop("hold")
    moved_table.columns = [f"Quarter {int(q)}" for q in moved_table]
    moved_table = moved_table.rename_axis("Policy")
    return best, left_table, main_table, moved_table, profit, quarters, relative


@app.cell(hide_code=True)
def _(
    BLUE, CLARET, HERE, INK, STONE, bootstrap, np, plt, profit, relative, results, WEEKS
):
    STYLE = {
        "kg-0.25": (CLARET, "-"),
        "kg-0.5": (CLARET, "--"),
        "kg-1": ("#7D7366", "-"),
    }

    def _tradeoff():
        end = relative[relative["round"] == WEEKS].groupby("policy", observed=True)
        left = end["total_width"].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axhline(0, color=STONE, lw=1)
        spots = {"greedy": (0, 10), "kg-1": (-10, 12)}
        for policy in ("greedy", *STYLE):
            gap = profit[policy] - profit["greedy"]
            low, high = bootstrap(gap)
            color = BLUE if policy == "greedy" else STYLE[policy][0]
            x = 100 - left[policy]
            ax.plot([x, x], [low, high], color=color, lw=2)
            ax.plot(x, gap.mean(), "o", color=color, ms=9)
            ax.annotate(
                policy,
                (x, gap.mean()),
                spots.get(policy, (10, -3)),
                textcoords="offset points",
                fontsize=10,
                ha="right" if policy in ("kg-1", "greedy") else "left",
            )
        ax.set_xlim(25, 66)
        ax.set_xlabel("Uncertainty about the best total removed after 52 weeks, %")
        ax.set_ylabel("Profit over greedy,\nthousand")
        fig.tight_layout()
        return fig

    def _running():
        wide = results[results["round"] < WEEKS].pivot_table(
            index="round", columns="policy", values="profit", observed=True
        )
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        for policy, (color, line) in STYLE.items():
            gap = (wide[policy] - wide["greedy"]).cumsum() / 1000
            ax.plot(gap.index + 1, gap, color=color, ls=line, lw=2.2, label=policy)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xlabel("Week")
        ax.set_ylabel("Running profit over greedy,\nthousand")
        ax.legend(fontsize=9, loc="lower left", ncols=2)
        fig.tight_layout()
        return fig

    def _markets():
        gap = (profit["kg-0.25"] - profit["greedy"]).sort_values()
        fig, ax = plt.subplots(figsize=(8, 3.1))
        colors = [BLUE if v > 0 else CLARET for v in gap]
        ax.bar(range(len(gap)), gap, color=colors, width=0.65)
        ax.set_xticks(range(len(gap)), gap.index)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xlabel("Market")
        ax.set_ylabel("Profit of kg-0.25\nover greedy, thousand")
        fig.tight_layout()
        return fig

    def _learning():
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
        for ax, column, title in zip(
            axes,
            ("total_width", "beta_width"),
            ("Best total budget", "Saturation ceiling (beta)"),
            strict=True,
        ):
            mean = relative.groupby(["policy", "round"], observed=True)[column].mean()
            ax.plot(mean["hold"], color=INK, ls="--", lw=1.6, label="hold")
            ax.plot(mean["greedy"], color=BLUE, lw=2.2, label="greedy")
            for policy, (color, line) in STYLE.items():
                ax.plot(mean[policy], color=color, ls=line, lw=2, label=policy)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Weeks since start")
            ax.set_ylim(0, 110)
        axes[0].set_ylabel("Interval width, % of week 0")
        axes[0].legend(fontsize=9, loc="lower left", ncols=2)
        fig.tight_layout()
        return fig

    fig_tradeoff, fig_running = _tradeoff(), _running()
    fig_tradeoff.savefig(HERE / "profit_vs_knowledge.png", dpi=150)  # for the README
    fig_markets, fig_learning = _markets(), _learning()
    _gap = np.delete((profit["kg-0.25"] - profit["greedy"]).to_numpy(), 6)
    without_six = (_gap.mean(), *bootstrap(_gap))
    return fig_learning, fig_markets, fig_running, fig_tradeoff, without_six


@app.cell(hide_code=True)
def _(CLARET, INK, plt, quarters):
    def _plot():
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for ax, policy in zip(axes, ("kg-0.25", "kg-0.5", "kg-1"), strict=True):
            for _, row in quarters[quarters["policy"] == policy].iterrows():
                clear = row["low"] > 0 or row["high"] < 0
                color = CLARET if clear else INK
                ax.plot([row["quarter"]] * 2, [row["low"], row["high"]], color=color)
                ax.plot(row["quarter"], row["mean"], "o", color=color, ms=8)
            ax.axhline(0, color=INK, lw=1)
            ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
            ax.set_xlim(0.5, 4.5)
            ax.set_title(policy, fontsize=11)
        axes[0].set_ylabel("Extra weekly profit\nover greedy, thousand")
        fig.tight_layout()
        return fig

    fig_quarters = _plot()
    return (fig_quarters,)


@app.cell(hide_code=True)
def _(
    CHANNELS, CLARET, DATA, INK, POLICIES, SEEDS, STONE, config, pd, plt, results, mo
):
    import io

    from mmm_botorch.simulator import make_market

    curves = pd.read_csv(DATA / "curves.csv")
    _past = pd.concat(
        make_market(s, config["history_weeks"]).history.assign(seed=s)
        for s in range(SEEDS)
    )

    def curve_panels(seeds):
        """Curves before and after the test, averaged over the given markets."""
        part = curves[curves["seed"].isin(seeds)]
        columns = ["q05", "q50", "q95", "true"]
        mean = part.groupby(["policy", "channel", "spend"])[columns].mean() / 1000
        top = 1.08 * mean["q95"].max()
        fig, axes = plt.subplots(
            len(POLICIES), 4, figsize=(11, 12.5), sharex=True, sharey=True
        )
        for row, policy in zip(axes, POLICIES, strict=True):
            for ax, channel in zip(row, CHANNELS, strict=True):
                for name, color, alpha, label in (
                    ("all", STONE, 0.45, "before the test"),
                    (policy, CLARET, 0.25, "after 52 weeks"),
                ):
                    c = mean.loc[name, channel]
                    x = c.index / 1000
                    ax.fill_between(
                        x, c["q05"], c["q95"], color=color, alpha=alpha, lw=0
                    )
                    dark = "#7D7366" if name == "all" else color
                    ax.plot(x, c["q50"], color=dark, lw=2, label=label)
                ax.plot(x, c["true"], color=INK, ls="--", lw=1.5, label="truth")
                played = results[
                    results["seed"].isin(seeds) & (results["policy"] == policy)
                ][f"spend_{channel}"].dropna()
                past = _past[_past["seed"].isin(seeds)][channel]
                for values, color, height in (
                    (past, "#7D7366", 0.045),
                    (played, CLARET, 0.015),
                ):
                    low, high = values.quantile([0.05, 0.95]) / 1000
                    ax.plot(
                        [low, max(high, low + 1)],
                        [height * top] * 2,
                        color=color,
                        lw=4,
                        solid_capstyle="butt",
                    )
                ax.set_xlim(0, 100)
                ax.set_ylim(0, top)
                if policy == POLICIES[0]:
                    ax.set_title(channel, fontsize=11)
            row[0].set_ylabel(f"{policy}\n\nWeekly sales, thousand")
        for ax in axes[-1]:
            ax.set_xlabel("Weekly spend, thousand")
        axes[0][0].legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        return fig

    fig_curves = curve_panels(range(SEEDS))

    def _small(fig):
        """A light PNG: marimo refuses to show a cell with twelve full-size figures."""
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=90, pil_kwargs={"optimize": True})
        plt.close(fig)
        return mo.image(buffer.getvalue())

    market_curves = {f"Market {s}": _small(curve_panels([s])) for s in range(SEEDS)}

    # Interval width and miss of the curves at 50 thousand, mean over channels, markets.
    _at = curves[curves["spend"] == 50_000]
    _width = 100 * (_at["q95"] - _at["q05"]) / _at["true"]
    _miss = 100 * (_at["q50"] / _at["true"] - 1).abs()
    curve_table = pd.DataFrame(
        {
            "90% interval width, % of truth": _width.groupby(_at["policy"]).mean(),
            "Estimate off by, %": _miss.groupby(_at["policy"]).mean(),
        }
    )
    curve_table = curve_table.loc[["all", *POLICIES]].round(0).astype(int)
    curve_table = curve_table.rename(index={"all": "before the test"}).rename_axis(
        "Policy"
    )
    return curve_table, fig_curves, market_curves


@app.cell(hide_code=True)
def _(left_table, mo, profit):
    _u = left_table["Best total budget"]
    mo.md(f"""
    # A gentler `kg` learns more than `greedy` at about the same profit

    Each week a policy sets the ad spend of four channels, using an MMM that is refitted
    every two weeks. `greedy` picks the plan with the highest expected profit. `kg`
    (knowledge gradient) also counts what a plan would teach the MMM. The number in its name is
    the weight on that: 0 would be `greedy`, 1 is plain KG. `hold` never changes the budget.
    Twelve simulated markets, one year of history, one year of decisions.

    - **Does exploring beat `greedy` on profit? No, at best it ties.** `greedy` earned
      {profit["greedy"].mean():,.0f} thousand, `kg-0.25` {profit["kg-0.25"].mean():,.0f} and
      `kg-0.5` {profit["kg-0.5"].mean():,.0f}. These differences are well within chance.
    - **Does the weight matter? Yes.** At full weight, `kg-1` earned only
      {profit["kg-1"].mean():,.0f}.
    - **What do you get for exploring? Knowledge.** `kg-0.25` is left with {_u["kg-0.25"]}% of its
      starting uncertainty about the best total budget, `greedy` with {_u["greedy"]}%.
    """)
    return


@app.cell(hide_code=True)
def _(fig_tradeoff, main_table, mo):
    mo.vstack(
        [
            mo.md("""
    ## Profit against knowledge

    Up is more profit, right is more learned. Lines are 90% intervals of the mean over
    twelve markets.
    """),
            fig_tradeoff,
            mo.md("Profit in thousand, gaps with 90% interval:"),
            mo.md(main_table.to_markdown()),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_quarters, fig_running, mo, moved_table):
    mo.vstack(
        [
            mo.md("""
    ## Less weight makes the early tests much cheaper

    Running total of profit compared with `greedy`, average over markets:
    """),
            fig_running,
            mo.md("""
    Per quarter, extra weekly profit over `greedy`. Red means the 90% interval excludes
    zero:
    """),
            fig_quarters,
            mo.md("""
    All versions pay in the first quarter and tend to earn more at the end. With less
    weight the first bill is smaller, while the later gain is about the same. So the
    extra tests of `kg-1` bought little.

    How much budget each policy moves per week, in % of the average budget, summed over
    channels:
    """),
            mo.md(moved_table.to_markdown()),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_markets, mo, without_six):
    _m, _l, _h = without_six
    mo.vstack(
        [
            mo.md("""
    ## The tie hides big differences between markets
    """),
            fig_markets,
            mo.md(f"""
    `kg-0.25` earned more in five markets and less in seven. One market (6) makes up most of
    the gains: there `greedy`
    stayed at about 74% of the best total all year, while `kg-0.25` found its way to 94%. Without it the
    average would be {_m:+.0f} thousand ({_l:+.0f} to {_h:+.0f}).

    Exploring is no guarantee against getting stuck. In market 8 it was the other way round:
    `kg-0.25` stayed at about 89% of the best total, while `greedy` reached 97%. Twelve
    markets are too few to say which happens more often.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_learning, left_table, mo):
    mo.vstack(
        [
            mo.md("""
    ## Even a little exploring teaches the MMM a lot

    Uncertainty as a share of its level before the test, mean over markets.
    """),
            fig_learning,
            mo.md("Left after 52 weeks, % of week 0:"),
            mo.md(left_table.to_markdown()),
        ]
    )
    return


@app.cell(hide_code=True)
def _(curve_table, fig_curves, mo):
    mo.vstack(
        [
            mo.md("""
    ## Saturation curves before and after the test

    Grey is before the test, red after a year of that policy, dashed the truth. Bands are 90%
    intervals. Bars at the bottom show where 90% of weekly spend fell: grey in the history,
    red in the test. Averages over the twelve markets.
    """),
            fig_curves,
            mo.md("The same at 50 thousand a week, mean over channels and markets:"),
            mo.md(curve_table.to_markdown()),
        ]
    )
    return


@app.cell(hide_code=True)
def _(market_curves, mo):
    mo.vstack([mo.md("**Each market on its own:**"), mo.accordion(market_curves)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## What this suggests

    - **If knowledge has value beyond the test, use a low weight.** `kg-0.25` costs about
      nothing compared with `greedy` here and leaves a better MMM.
    - **If only this year's profit counts, `greedy` is simpler and as good.**
    - **Plain `kg` overvalues learning.** One likely reason: it assumes nothing would
      be learned without the test, while ordinary weeks teach something too.
    - In the first weeks a weight of 0.25 acts like a planning horizon of about 12 weeks,
      not the full 50. For a continuous business, a fixed horizon of roughly a quarter would be similar.

    ## How far to trust this

    - **Do not pick a winner between 0.25 and 0.5.** They are too close, and trying several
      versions on the same markets makes the best one look a little too good.
    - **Nothing changes over the year.** In a drifting market knowledge goes stale, but `greedy`
      would also get stuck on old beliefs. Either could win.
    - **The MMM has the right structure.** It uses the same curves as the simulated markets.
      Real data will not fit this well, and exploring cannot fix a wrong model.
    - One of the 1,620 fits was flagged for poor convergence.
    """)
    return


@app.cell(hide_code=True)
def _(config, json, mo):
    mo.accordion(
        {"Exact settings": mo.md(f"```json\n{json.dumps(config, indent=2)}\n```")}
    )
    return


if __name__ == "__main__":
    app.run()
