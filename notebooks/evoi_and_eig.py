import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="EVOI and EIG")


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    HERE = mo.notebook_dir()
    DATA = HERE / "data" / "test_selection"
    plt.style.use(HERE / "paper.mplstyle")
    INK, STONE = "#1F1B16", "#8A8174"
    BUDGET = 100  # weekly ad budget, thousand: turns the script's units into money
    # name in the code: (name in the text, colour)
    STYLE = {
        "evoi": ("EVOI", "#A3312A"),
        "eig": ("EIG", "#1F5A73"),
        "simple": ("Uncertainty × budget", "#B07A1E"),
    }
    return BUDGET, DATA, INK, STONE, STYLE, json, mo, np, pd, plt


@app.cell(hide_code=True)
def _(BUDGET, DATA, STYLE, json, np, pd):
    # Only reads saved results. To make them: scripts/showcase_test_selection.py
    config = json.loads((DATA / "config.json").read_text())
    arms = pd.read_csv(DATA / "arms.csv")
    scores = pd.read_csv(DATA / "scores.csv")
    for _column in ("evoi", "cost", "net"):
        scores[_column] *= BUDGET

    profit = arms.pivot(index="seed", columns="arm", values="profit") * BUDGET
    cost = arms.pivot(index="seed", columns="arm", values="cost") * BUDGET
    # Yearly gain over the arm without a test, before and after what the test cost.
    before_cost = profit[list(STYLE)].sub(profit["no test"], axis=0)
    after_cost = before_cost - cost[list(STYLE)]
    picks = arms[arms["arm"].isin(STYLE)].merge(scores, on=["seed", "channel", "level"])

    def interval(values, n=10_000):
        """90% interval of the mean over markets."""
        values = np.asarray(values)
        rng = np.random.default_rng(0)
        means = [
            values[rng.integers(len(values), size=len(values))].mean() for _ in range(n)
        ]
        return np.quantile(means, [0.05, 0.95])

    def show(values):
        low, high = interval(values)
        return f"{np.mean(values):+.0f}k ({low:+.0f} to {high:+.0f})"

    return (
        after_cost,
        arms,
        before_cost,
        config,
        cost,
        interval,
        picks,
        profit,
        scores,
        show,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Which marketing test should you run?

    A geo test costs money, so you want the one that helps the most. Here I compare two ways to
    choose it, EVOI and EIG, with a simple rule of thumb.

    ## 1. What EIG and EVOI are

    After fitting an MMM you don't have one answer but thousands of plausible ones, called
    posterior draws. Write one draw as $\theta$. Before running test $d$, you can use the draws to
    simulate the results $y$ it might give, and how each result would change what you believe.
    The two scores differ in what they do with that.

    **Expected information gain (EIG)** asks: *how much will I learn?*

    $$
    \mathrm{EIG}(d) = \mathbb{E}_{\theta,\,y}\left[\log \frac{p(y \mid \theta, d)}{p(y \mid d)}\right]
    $$

    In plain words:

    $$
    \text{EIG} = \text{uncertainty before the test} - \text{average uncertainty after it}
    $$

    It is high when the plausible answers disagree about the result by more than the noise of
    the test. It counts all learning the same, whether or not it changes the budget.

    **Expected value of information (EVOI)** asks: *how much more will I earn?*

    $$
    \mathrm{EVOI}(d) = \mathbb{E}_{y}\left[\max_b \, \mathbb{E}\big[\mathrm{profit}(b) \mid y, d\big]\right] -
    \max_b \, \mathbb{E}\big[\mathrm{profit}(b)\big]
    $$

    In plain words:

    $$
    \text{EVOI} = \text{average profit if you test, then set the budget} -
    \text{profit if you set the budget now}
    $$

    Here $b$ is a budget. The first term is the profit if you pick the best budget *after* seeing
    the result, and the second is the profit of the best budget *today*. If no result would
    change the budget, EVOI is zero. EVOI is in money, so you can subtract what the test costs:

    $$
    \mathrm{net\ value}(d) = \mathrm{EVOI}(d) - \mathrm{cost}(d)
    $$
    """)
    return


@app.cell(hide_code=True)
def _(STONE, STYLE, picks, plt, scores):
    # The example: the first market where the two scores choose different channels.
    _channels = picks.pivot(index="seed", columns="arm", values="channel")
    example = int(_channels.index[_channels["evoi"] != _channels["eig"]][0])
    example_picks = picks.query("seed == @example").set_index("arm")

    def _example():
        market = scores.query("seed == @example").reset_index(drop=True)
        names = [
            f"{row.channel} at {row.level:.0%}"
            for row in market.itertuples(index=False)
        ]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
        for ax, column, rule, label in (
            (axes[0], "eig", "eig", "EIG: how much you learn (nats)"),
            (
                axes[1],
                "net",
                "evoi",
                "EVOI minus cost: what you earn (thousand a year)",
            ),
        ):
            colors = [STONE] * len(market)
            colors[market[column].idxmax()] = STYLE[rule][1]
            ax.barh(names, market[column], color=colors, height=0.66)
            ax.axvline(0, color="#CBBFAD", lw=0.8)
            ax.set_title(label, fontsize=11)
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
        axes[0].invert_yaxis()
        fig.tight_layout()
        return fig

    fig_example = _example()
    return example, example_picks, fig_example


@app.cell(hide_code=True)
def _(example, example_picks, fig_example, mo):
    def _name(rule):
        return f"{example_picks.loc[rule, 'channel']} at {example_picks.loc[rule, 'level']:.0%}"

    mo.vstack(
        [
            mo.md(f"""
    ### An example where they disagree

    This is simulated market {example}, with every test you could run. The percentage is
    the spend during the test compared with today, so 0% means pausing the channel.
    """),
            fig_example,
            mo.md(f"""
    EIG picks **{_name("eig")}**, and EVOI picks **{_name("evoi")}**. EIG's pick teaches the most
    about the market
    ({example_picks.loc["eig", "eig"]:.2f} against {example_picks.loc["evoi", "eig"]:.2f}), but
    after costs it is expected to add {example_picks.loc["eig", "net"]:.0f}k a year, against
    {example_picks.loc["evoi", "net"]:.0f}k for EVOI's pick.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(arms, config, mo):
    _media = arms.drop_duplicates("seed")["media_share"].mean()
    mo.md(f"""
    ## 2. Test setup

    I simulated {config["markets"]} markets, where the true profit of every budget is known. In
    each market:

    1. **Train** an MMM on {config["history_weeks"]} weeks of sales and ad spend.
    2. **Choose a test** with each rule. All of them choose from the same options: one of
       {config["channels"]} channels, at 0%, 50%, 150% or 200% of today's spend.
    3. **Run it** for {config["test_weeks"]} weeks in {config["region_share"]:.0%} of the
       market, and add the measured lift to the MMM.
    4. **Set the best budget** with the updated MMM. The total stays the same, and each channel
       can move by up to {config["max_change"]:.0%}.
    5. **Score it** with the true yearly profit, minus what the test cost.

    The comparison is an MMM that got **{config["test_weeks"]} more weeks of normal spend and no
    test**. The other arms see those same weeks too, so the only difference is the test.

    | Rule | How it picks a test |
    |---|---|
    | **EVOI** | highest EVOI minus expected cost |
    | **EIG** | highest EIG, ignoring cost |
    | **Uncertainty × budget** | pause the channel whose total effect on sales is most uncertain |

    **Assumptions**

    - **The MMM matches the world.** Every true market is drawn from the MMM's own priors and
      uses its exact formula (geometric carryover and saturation). So nothing here comes from a
      wrong model.
    - **Ads drive about {_media:.0%} of sales** on average.
    - **The tests have a minimum detectable effect (MDE) of {config["mde"]:.0%}** of sales in the
      test regions. At 80% power that is a standard error of
      {config["mde"] * config["se_per_mde"]:.1%}. It is the same for every test.
    - **Same luck for everyone.** Within a market, all rules get the same random test noise.
    - **Money:** the weekly ad budget is 100k, and an average week of sales brings in about 200k
      before ad spend.
    """)
    return


@app.cell(hide_code=True)
def _(INK, STONE, STYLE, after_cost, before_cost, interval, np, picks, plt, profit):
    def _gains():
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.7), sharex=True, sharey=True)
        for ax, gains, title in (
            (axes[0], before_cost, "Before test cost"),
            (axes[1], after_cost, "After test cost"),
        ):
            for y, (rule, (_name, color)) in enumerate(STYLE.items()):
                low, high = interval(gains[rule])
                mean = gains[rule].mean()
                ax.plot([low, high], [y, y], color=color, lw=3)
                ax.scatter(mean, y, s=80, color=color, zorder=3)
                ax.annotate(
                    f"{mean:+.0f}k",
                    (mean, y),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=INK,
                )
            ax.axvline(0, color=STONE, lw=1)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Extra yearly profit over no test, thousand")
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
        axes[0].set_yticks(range(len(STYLE)), [name for name, _ in STYLE.values()])
        axes[0].set_ylim(len(STYLE) - 0.5, -0.6)
        fig.tight_layout()
        return fig

    def _missed():
        """Profit still missed against the best budget."""
        bars = {
            "One year of data": ("one year", STONE),
            "+ 4 weeks, no test": ("no test", STONE),
        } | {f"+ {name} test": (rule, color) for rule, (name, color) in STYLE.items()}
        fig, ax = plt.subplots(figsize=(10, 2.7))
        for name, (arm, color) in bars.items():
            value = (profit["best"] - profit[arm]).mean()
            ax.barh(name, value, color=color, height=0.62)
            ax.annotate(
                f"{value:.0f}k",
                (value, name),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.grid(False)
        ax.set_xlabel("Yearly profit missed, before test cost (lower is better)")
        fig.tight_layout()
        return fig

    def _forecast():
        """Predicted EVOI against the actual gain, in five groups of equal size."""
        gain = before_cost.stack().rename("gain").rename_axis(["seed", "arm"])
        table = picks.merge(gain.reset_index(), on=["seed", "arm"])
        group = table["evoi"].rank(method="first") * 5 // (len(table) + 1)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        top = 0
        for _, part in table.groupby(group):
            low, high = interval(part["gain"])
            x, y = part["evoi"].mean(), part["gain"].mean()
            ax.plot([x, x], [low, high], color=STYLE["evoi"][1], lw=2)
            ax.scatter(x, y, s=70, color=STYLE["evoi"][1], zorder=3)
            top = max(top, x, high)
        ax.plot([0, top], [0, top], color=STONE, lw=1, ls="--")
        ax.annotate(
            "forecast = actual",
            (0.52 * top, 0.52 * top),
            xytext=(8, -8),
            textcoords="offset points",
            ha="left",
            fontsize=9,
            color=STONE,
        )
        ax.set_xlabel("Predicted EVOI, thousand a year")
        ax.set_ylabel("Actual gain, thousand a year")
        fig.tight_layout()
        return fig, np.corrcoef(table["evoi"], table["gain"])[0, 1], table

    fig_gains, fig_missed = _gains(), _missed()
    fig_forecast, correlation, forecast = _forecast()
    return correlation, fig_forecast, fig_gains, fig_missed, forecast


@app.cell(hide_code=True)
def _(STYLE, after_cost, before_cost, config, cost, fig_gains, mo, show):
    _rows = "\n".join(
        f"    | {name} | {show(before_cost[rule])} | {cost[rule].mean():.0f}k "
        f"| {show(after_cost[rule])} | {(after_cost[rule] < 0).mean():.0%} |"
        for rule, (name, _) in STYLE.items()
    )
    mo.vstack(
        [
            mo.md(f"""
    ## 3. Results

    ### The short answer

    **EVOI wins.** Its tests add {after_cost["evoi"].mean():.0f}k a year after costs. EIG and
    the rule of thumb roughly break even: they learn something useful, but their tests cost
    about as much as the learning is worth.

    ### Does the test pay off?

    Average over {config["markets"]} markets, with 90% intervals.
    """),
            fig_gains,
            mo.md(f"""
    | Rule | Gain before cost | Test cost | Gain after cost | Worse than no test |
    |---|---|---|---|---|
{_rows}

    EVOI's lead over EIG is {show(after_cost["evoi"] - after_cost["eig"])}, and over
    uncertainty × budget {show(after_cost["evoi"] - after_cost["simple"])}. Only about a third
    of that comes from learning more useful things
    ({show(before_cost["evoi"] - before_cost["eig"])} and
    {show(before_cost["evoi"] - before_cost["simple"])} before costs). The rest comes from
    cheaper tests. A negative cost means the test earns money while it runs, for example
    by pausing a channel that was getting too much.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_missed, mo):
    mo.vstack(
        [
            mo.md("""
    ### How close does each budget get to the best one?

    The best budget is what you would choose if you knew the truth.
    """),
            fig_missed,
        ]
    )
    return


@app.cell(hide_code=True)
def _(STYLE, mo, picks, scores):
    # 1 is the channel with the largest sales effect in the MMM.
    _size = scores.query("level == 0").assign(
        rank=lambda t: t["lift"].groupby(t["seed"]).rank()
    )
    _table = picks.merge(_size[["seed", "channel", "rank"]], on=["seed", "channel"])
    _best = _table.query("arm == 'evoi'").set_index("seed")
    _rows = []
    for _rule, (_name, _) in STYLE.items():
        _part = _table[_table["arm"] == _rule].set_index("seed")
        _same = (_part["channel"] == _best["channel"]) & (
            _part["level"] == _best["level"]
        )
        _shares = [f"{(_part['level'] == x).mean():.0%}" for x in (0, 0.5, 1.5, 2)]
        _rows.append(
            f"    | {_name} | {' | '.join(_shares)} | {(_part['rank'] == 1).mean():.0%} "
            f"| {_same.mean():.0%} |"
        )
    _rows = "\n".join(_rows)
    mo.md(f"""
    ### Which tests did they choose?

    | Rule | Pause | Cut to 50% | Raise to 150% | Double | Tests the channel with most sales | Same test as EVOI |
    |---|---|---|---|---|---|---|
{_rows}
    """)
    return


@app.cell(hide_code=True)
def _(correlation, fig_forecast, forecast, mo):
    mo.vstack(
        [
            mo.md("""
    ### Can you trust the EVOI forecast?

    Each dot is a fifth of all tests that were run, by any rule, sorted by predicted EVOI. The
    bars are 90% intervals.
    """),
            fig_forecast,
            mo.md(f"""
    On average EVOI predicted {forecast["evoi"].mean():.0f}k and the tests delivered
    {forecast["gain"].mean():.0f}k. For a single market the forecast is rough (correlation
    {correlation:.2f}), because one result can be lucky or unlucky.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(config, mo):
    mo.md(f"""
    ### What to take from this

    - **A well-chosen test beats waiting.** Four more weeks of normal spend barely improved
      the budget. But a badly chosen test costs as much as it brings in.
    - **The most uncertain channel is often the wrong one to test.** EIG and the rule of thumb
      mostly pause big channels. That is expensive, and often doesn't change the budget.
    - **EVOI is still a bet.** It pays off on average, not every time.

    **Keep in mind**

    - The MMM is right here by design, which helps EVOI. With real data the MMM is always a
      bit wrong, so expect less.
    - EVOI takes the test cost into account and the other two don't. The gains before cost
      are the fairer comparison of what each test teaches.
    - Every test had the same length, size and MDE ({config["mde"]:.0%}). A more precise test
      could change the ranking.
    """)
    return


if __name__ == "__main__":
    app.run()
