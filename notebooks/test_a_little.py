import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Test a little anyway")


@app.cell(hide_code=True)
def _():
    import json
    import subprocess
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from mmm_botorch.metrics import best_spend
    from mmm_botorch.simulator import SITUATIONS, make_market

    HERE = mo.notebook_dir()
    DATA = HERE / "data"
    plt.style.use(HERE / "paper.mplstyle")
    INK, STONE, GREY = "#1F1B16", "#B5AB9C", "#7D7366"
    CLARET, BLUE = "#9E2F28", "#1F5A73"
    CHANNELS = ["x1", "x2", "x3", "x4"]
    SPEND = [f"spend_{c}" for c in CHANNELS]
    TITLES = {"balanced": "Balanced past", "hidden": "Hidden channel"}
    # name in the code: (name in the text, colour, line)
    STYLE = {
        "greedy": ("Best guess", BLUE, "-"),
        "kg-monthly": ("Test a month, use a month", CLARET, "-"),
        "kg-0.25": ("Test gently all year", GREY, "--"),
        "kg-1": ("Test hard all year", GREY, ":"),
    }
    return (
        BLUE,
        CHANNELS,
        CLARET,
        DATA,
        GREY,
        HERE,
        INK,
        SITUATIONS,
        SPEND,
        STONE,
        STYLE,
        TITLES,
        best_spend,
        json,
        make_market,
        mo,
        np,
        pd,
        plt,
        subprocess,
        sys,
    )


@app.cell(hide_code=True)
def _(DATA, STYLE, TITLES, json, np, pd, subprocess, sys):
    # Runs the experiment only if results are missing. Finished runs are reused.
    config = json.loads((DATA / "config.json").read_text())
    WEEKS, SEEDS = config["rounds"], config["seeds"]
    _files = {
        (situation, seed, policy): DATA / situation / f"results_{seed}_{policy}.csv"
        for situation in TITLES
        for seed in range(SEEDS)
        for policy in STYLE
    }
    _curves = [DATA / situation / "curves.csv" for situation in TITLES]
    if not all(f.exists() for f in [*_files.values(), *_curves]):
        _command = [sys.executable, "-m", "mmm_botorch.experiment", "--out", str(DATA)]
        subprocess.run(_command, check=True)

    results = pd.concat(
        pd.read_csv(file).assign(situation=key[0]) for key, file in _files.items()
    )
    results["width"] = results["best_total_q95"] - results["best_total_q05"]
    results["regret"] = (results["best_profit"] - results["profit"]) / 1000
    results = results.reset_index(drop=True)

    def by_market(situation, column):
        """Total over the year per market (rows) and policy (columns), in thousand."""
        part = results[results["situation"] == situation]
        return part.pivot_table(column, "seed", "policy", "sum")[list(STYLE)] / 1000

    def weekly(situation, column, policy):
        """Weeks (columns) by market (rows)."""
        part = results.query("situation == @situation and policy == @policy")
        return part.pivot(index="seed", columns="week", values=column)

    def bootstrap(values, n=10_000):
        """90% interval of the mean over markets."""
        values = np.asarray(values)
        picks = np.random.default_rng(0).integers(len(values), size=(n, len(values)))
        return np.quantile(values[picks].mean(axis=1), [0.05, 0.95], axis=0)

    def gain(situation, policy="kg-monthly"):
        """Extra profit over `greedy` per market, in thousand."""
        profit = by_market(situation, "profit")
        return (profit[policy] - profit["greedy"]).to_numpy()

    def left(situation, policy):
        """Uncertainty about the best total budget, % of its level before the test."""
        width = weekly(situation, "width", policy)
        return 100 * width.div(width[0], axis=0)

    return SEEDS, WEEKS, bootstrap, by_market, config, gain, left, results, weekly


@app.cell(hide_code=True)
def _(
    CHANNELS,
    CLARET,
    HERE,
    INK,
    SEEDS,
    SITUATIONS,
    STONE,
    STYLE,
    TITLES,
    WEEKS,
    best_spend,
    bootstrap,
    gain,
    left,
    make_market,
    np,
    plt,
    weekly,
):
    def _best_shares(situation):
        plans = []
        for seed in range(SEEDS):
            truth = make_market(seed, situation).truth
            plan = best_spend(truth.lam, truth.beta)
            plans.append(plan / plan.sum())
        return np.mean(plans, axis=0)

    def _shares():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), sharex=True, sharey=True)
        y = np.arange(4)
        for ax, situation in zip(axes, TITLES, strict=True):
            past = 100 * SITUATIONS[situation].past_shares
            best = 100 * _best_shares(situation)
            ax.barh(y - 0.19, past, 0.34, color=STONE, label="past budget")
            ax.barh(y + 0.19, best, 0.34, color=CLARET, label="best budget")
            for values, shift in ((past, -0.19), (best, 0.19)):
                for i, value in enumerate(values):
                    ax.text(
                        value + 0.8, i + shift, f"{value:.0f}%", va="center", size=9
                    )
            ax.set_yticks(y, CHANNELS)
            ax.set_ylim(3.6, -0.6)
            ax.set_xlim(0, 50)
            ax.grid(False)
            ax.set_xticks([])
            ax.set_title(TITLES[situation], fontsize=11)
        axes[0].legend(fontsize=9, loc="lower right")
        fig.tight_layout()
        return fig

    def _lines(values, ylabel, note):
        """One panel per situation, one line per policy: the mean over markets."""
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, situation in zip(axes, TITLES, strict=True):
            for policy, (label, color, line) in STYLE.items():
                mean = values(situation, policy).mean()
                width = 2.4 if policy in ("greedy", "kg-monthly") else 1.6
                ax.plot(mean, color=color, ls=line, lw=width, label=label)
            ax.set_title(TITLES[situation], fontsize=11)
            ax.set_xlabel("Week of the test")
            ax.set_xlim(0, WEEKS)
        axes[0].set_ylim(0)  # after both panels, as they share the axis
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=9, loc=note)
        fig.tight_layout()
        return fig

    def _regret(situation, policy):
        """Running total, starting from 0. The carryover after the year is left out."""
        total = weekly(situation, "regret", policy).loc[:, : WEEKS - 1].cumsum(axis=1)
        total.columns = total.columns + 1
        total.insert(0, 0, 0.0)
        return total

    def _insurance():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, situation in zip(axes, TITLES, strict=True):
            values = np.sort(gain(situation))
            order = np.argsort(gain(situation))
            colors = [CLARET if v > 0 else STONE for v in values]
            ax.bar(range(SEEDS), values, color=colors, width=0.7)
            for i, value in enumerate(values):
                place = "bottom" if value > 0 else "top"
                shift = 15 if value > 0 else -25
                ax.text(
                    i, value + shift, f"{value:+.0f}", ha="center", va=place, size=8
                )
            ax.axhline(0, color=INK, lw=1)
            ax.set_xticks(range(SEEDS), order)
            ax.set_xlabel("Market")
            ax.set_title(TITLES[situation], fontsize=11)
            ax.margins(y=0.08)
        axes[0].set_ylabel("Extra profit from testing\nover the year, thousand")
        fig.tight_layout()
        return fig

    def _odds():
        chance = np.linspace(0, 1, 101)[:, None]
        mixed = (1 - chance) * gain("balanced") + chance * gain("hidden")
        low, high = bootstrap(mixed.T)
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        x = 100 * chance[:, 0]
        ax.fill_between(x, low, high, color=CLARET, alpha=0.18, lw=0)
        ax.plot(x, mixed.mean(axis=1), color=CLARET, lw=2.4)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Chance that your past budget hides a strong channel, %")
        ax.set_ylabel("Expected extra profit\nfrom testing, thousand")
        fig.tight_layout()
        return fig

    fig_shares, fig_insurance, fig_odds = _shares(), _insurance(), _odds()
    fig_regret = _lines(_regret, "Missed profit so far, thousand", "upper left")
    fig_left = _lines(left, "Uncertainty left, % of week 0", "lower left")
    fig_regret.savefig(HERE / "missed_profit.png", dpi=150)  # for the README
    return fig_insurance, fig_left, fig_odds, fig_regret, fig_shares


@app.cell(hide_code=True)
def _(
    BLUE,
    CLARET,
    DATA,
    INK,
    STONE,
    STYLE,
    TITLES,
    WEEKS,
    best_spend,
    make_market,
    pd,
    plt,
    weekly,
):
    curves = {name: pd.read_csv(DATA / name / "curves.csv") for name in TITLES}

    def _band(ax, curve, color, label, alpha=0.22):
        x = curve["spend"] / 1000
        ax.fill_between(
            x, curve["q05"] / 1000, curve["q95"] / 1000, color=color, alpha=alpha, lw=0
        )
        ax.plot(x, curve["q50"] / 1000, color=color, lw=2.2, label=label)

    def _truth(ax, curve):
        x, true = curve["spend"] / 1000, curve["true"] / 1000
        ax.plot(x, true, color=INK, ls="--", lw=1.6, label="truth")

    def _x4(situation, policy, seed=None):
        part = curves[situation].query("channel == 'x4' and policy == @policy")
        if seed is not None:
            return part.query("seed == @seed")
        columns = ["q05", "q50", "q95", "true"]
        return part.groupby("spend", as_index=False)[columns].mean()

    def _before():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, situation in zip(axes, TITLES, strict=True):
            curve = _x4(situation, "before")
            _band(ax, curve, STONE, "what the MMM believes", 0.5)
            _truth(ax, curve)
            past = pd.concat(
                make_market(seed, situation).history["x4"] for seed in range(12)
            )
            low, high = past.quantile([0.05, 0.95]) / 1000
            ax.axvspan(low, high, color=BLUE, alpha=0.12, lw=0, label="past spend")
            ax.set_title(TITLES[situation], fontsize=11)
            ax.set_xlabel("Weekly spend on x4, thousand")
            ax.set_xlim(0, 100)
        axes[0].set_ylim(0)
        axes[0].set_ylabel("Weekly sales from x4,\nthousand")
        axes[0].legend(fontsize=9, loc="upper left")
        fig.tight_layout()
        return fig

    # The market where the best guess ends furthest below what x4 deserves.
    _last = weekly("hidden", "spend_x4", "greedy")[WEEKS - 1]
    LOST = int(_last.idxmin())
    lost_truth = make_market(LOST, "hidden").truth
    lost_best = best_spend(lost_truth.lam, lost_truth.beta)[3] / 1000

    def _gave_up():
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for policy in ("greedy", "kg-monthly"):
            label, color, _ = STYLE[policy]
            spend = weekly("hidden", "spend_x4", policy).loc[LOST].dropna() / 1000
            axes[0].plot(spend.index + 1, spend, color=color, lw=2.4, label=label)
            _band(axes[1], _x4("hidden", policy, LOST), color, label)
        axes[0].axhline(lost_best, color=INK, ls="--", lw=1.6, label="best plan")
        axes[0].set_xlabel("Week of the test")
        axes[0].set_ylabel("Weekly spend on x4, thousand")
        axes[0].legend(fontsize=9, loc="center right")
        _truth(axes[1], _x4("hidden", "greedy", LOST))
        axes[1].set_xlabel("Weekly spend on x4, thousand")
        axes[1].set_ylabel("Weekly sales from x4, thousand")
        axes[1].set_xlim(0, 100)
        axes[1].set_ylim(0)
        axes[1].legend(fontsize=9, loc="upper left")
        axes[0].set_title("What they spent", fontsize=11)
        axes[1].set_title("What they believed after the year", fontsize=11)
        fig.tight_layout()
        return fig

    fig_before, fig_gave_up = _before(), _gave_up()
    return LOST, fig_before, fig_gave_up, lost_best


@app.cell(hide_code=True)
def _(STYLE, WEEKS, bootstrap, by_market, gain, left, np, pd):
    def mean(situation, policy="kg-monthly"):
        return gain(situation, policy).mean()

    def span(situation, policy="kg-monthly"):
        low, high = bootstrap(gain(situation, policy))
        return f"{low:+,.0f} to {high:+,.0f}"

    def unsure(situation, policy):
        return left(situation, policy)[WEEKS].mean()

    def _row(situation, policy):
        profit = by_market(situation, "profit")[policy].mean()
        first = policy == "greedy"
        values = gain(situation, policy)
        return {
            "Policy": f"{STYLE[policy][0]} (`{policy}`)",
            "Profit": f"{profit:,.0f}",
            "Against the best guess": "–"
            if first
            else f"{values.mean():+,.0f} ({span(situation, policy)})",
            "Better in": "–" if first else f"{(values > 0).sum()} of {len(values)}",
            "Uncertainty left": f"{unsure(situation, policy):.0f}%",
        }

    tables = {
        situation: pd.DataFrame([_row(situation, p) for p in STYLE]).to_markdown(
            index=False, disable_numparse=True
        )
        for situation in ("balanced", "hidden")
    }
    hold = {s: by_market(s, "hold_profit")["greedy"].mean() for s in tables}
    # From which chance of a hidden channel does testing earn more on average?
    _balanced, _hidden = mean("balanced"), mean("hidden")
    break_even = 100 * -_balanced / (_hidden - _balanced)
    typical = np.median(gain("hidden"))
    return break_even, hold, mean, span, tables, typical, unsure


@app.cell(hide_code=True)
def _(mean, mo, span):
    mo.md(f"""
    # You don't know what your past budget missed. Test a little anyway.

    A marketing mix model (MMM) tells you where to put next week's ad budget. The obvious thing to do
    is follow its best guess. But that guess comes from *your own past spending*. If you hardly
    ever funded a channel, the model has hardly seen it work.

    So should you sometimes spend money just to learn? I tested this with **knowledge gradient**
    (KG), a method that puts a value on what each budget would teach the model. The markets are
    simulated, so the best budget is known:

    - **If the past budget was balanced, testing changed little.** Over a year it ended
      {abs(mean("balanced")):.0f} thousand behind following the best guess, out of a profit of
      6.8 million. That is a tie (90% interval {span("balanced")}).
    - **If the past budget hid a strong channel, testing paid.** It earned
      {mean("hidden"):.0f} thousand more ({span("hidden")}).

    A real team doesn't know which of the two it is in. That is the best argument for testing a little
    anyway: it costs little when you didn't need it, and pays when you did.
    """)
    return


@app.cell(hide_code=True)
def _(fig_shares, mo):
    mo.vstack(
        [
            mo.md("""
    ## Two companies

    Both companies have four ad channels, one year of data and the same kind of MMM. They differ in
    one thing: channel x4.
    """),
            fig_shares,
            mo.md("""
    - **Balanced past:** every channel got a quarter of the budget. Not perfect, but nothing
      important was missed.
    - **Hidden channel:** x4 is the strongest channel, but it only ever got 3% of the budget. It
      should get about a third.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_before, mo):
    mo.vstack(
        [
            mo.md("""
    ## From the inside, you can't tell

    You can see that a channel got little money. You can't see whether it deserved more. This is
    what the MMM knows about x4 before the test:
    """),
            fig_before,
            mo.md("""
    The wide band is the range the MMM thinks is likely (90%), and the blue strip is what was
    spent on x4 in the past. For the hidden channel that range runs from
    nearly useless to excellent. The MMM can tell you that it *doesn't know*. It can't tell you which
    one is true, and its middle guess is far too low.

    The best guess uses only the average of that range. How wide it is gets ignored, and that width is
    exactly the reason to test.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Two ways to use the model

    For the next year, a budget is set every week and the MMM is refitted with the new data.

    - **Best guess:** always take the plan with the highest expected profit.
    - **Test a month, use a month:** for four weeks, use knowledge gradient: also count what a plan would *teach* the
      model, and accept a somewhat worse week if the lesson is worth it. Then follow the best guess for four
      weeks. Repeat.

    ### How knowledge gradient picks a test

    For each plan, knowledge gradient asks: if I run this and see the sales, how much better will my
    later budgets be? It imagines many possible sales results, updates the MMM's beliefs for each,
    and checks how much more the new best plan would earn. That gain is what the week would teach.

    ```
    score = expected profit now + weeks left × what this week would teach
    ```
    """)
    return


@app.cell(hide_code=True)
def _(fig_regret, mo):
    mo.vstack(
        [
            mo.md("""
    ## What it costs, and what it saves

    Missed profit is the gap to someone who knows the truth from day one. Lower is better, and a flat
    line means the budget is now right. Averages over twelve markets:
    """),
            fig_regret,
            mo.md("""
    - **Balanced past:** testing is behind from the first weeks. Those are the tests. Later its line is flatter,
      because its budgets are better, and by the end of the year it has almost caught up.
    - **Hidden channel:** the best guess keeps losing money all year. With testing, it loses
      about a third as much per week after week 20.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_left, mo, unsure):
    mo.vstack(
        [
            mo.md("""
    ## You also end up with a better model

    How unsure the MMM still is about the best total budget, compared with before the test:
    """),
            fig_left,
            mo.md(f"""
    Following the best guess teaches the model surprisingly little: after a year
    {unsure("balanced", "greedy"):.0f}% of the uncertainty is left with a balanced past and
    {unsure("hidden", "greedy"):.0f}% with a hidden channel. It
    settles on a budget early, so it keeps seeing the same thing. With test months,
    {unsure("balanced", "kg-monthly"):.0f}% and {unsure("hidden", "kg-monthly"):.0f}% are left.

    This knowledge is worth having even with a balanced past, where the profit is a tie.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(fig_insurance, mo, typical):
    mo.vstack(
        [
            mo.md("""
    ## Testing works like insurance

    The averages hide a lot. This is the extra profit from testing in each of the twelve markets:
    """),
            fig_insurance,
            mo.md(f"""
    - **Balanced past:** small wins and small losses, on both sides of zero.
    - **Hidden channel:** a modest gain in most markets ({typical:+.0f} thousand in the typical one),
      and a rescue in one.

    That one market makes up more than half of the total gain, so it deserves a closer look.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(LOST, fig_gave_up, lost_best, mo):
    mo.vstack(
        [
            mo.md(f"""
    ## The market where the best guess gave up

    In market {LOST}, x4 deserved about {lost_best:.0f} thousand a week.
    """),
            fig_gave_up,
            mo.md("""
    The best guess tried x4 for a few weeks, saw nothing special in the noisy sales, and cut it to
    zero. For the next nine months it spent nothing on x4, so **it never got the data that would have
    proved it wrong**. After a year it still expects less than half of what x4 can really do.

    Testing kept x4 funded long enough to see what it does. It still guesses a bit low, but
    close enough to spend the right amount.

    This happened in one market of twelve. In another, the best guess needed 16 weeks to
    fund x4 properly. In the other ten it found x4 by itself within six weeks. An MMM that is
    refitted every week does correct many of its mistakes. Just not all of them.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(break_even, fig_odds, mo):
    mo.vstack(
        [
            mo.md("""
    ## How sure must you be that nothing is hidden?

    You don't know which company you are. But you can ask how likely a hidden channel has to be before
    testing is the better bet:
    """),
            fig_odds,
            mo.md(f"""
    On average, testing already earns more if there is a **{break_even:.0f}% chance** that a strong
    channel is hidden. The band shows how uncertain that is with twelve markets: to be fairly sure of a
    gain, the chance has to be nearer 30%.

    Have you ever funded a channel at 3% because "it doesn't work", without really trying it? Then your
    chance isn't zero.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(hold, mo, tables):
    mo.vstack(
        [
            mo.md("""
    ## Does it matter how you test?

    All three ways of testing use knowledge gradient. Besides alternating months, I tried it all
    year, at full strength and gently. With the gentle version, learning counts for only a quarter
    as much. Profit is in thousands over the year, with 90% intervals.

    **Hidden channel**
    """),
            mo.md(tables["hidden"]),
            mo.md("**Balanced past**"),
            mo.md(tables["balanced"]),
            mo.md(f"""
    - **With a hidden channel, all three ways of testing work.** They can't be told apart.
    - **With a balanced past, testing all year tends to cost a little.** Alternating months comes
      closest to free, though its lead over the other two is within chance.
    - **The biggest win is using the model at all.** Never changing the budget would have earned
      {hold["hidden"]:,.0f} and {hold["balanced"]:,.0f}.

    I would pick the alternating months, mostly because they are easy to explain: *test one month, use
    it the next*.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## If you want to try this

    1. **List the channels you have never really tested.** Low past spend is a question, not an
       answer.
    2. **Agree on test months up front.** A worse week in a test month is the price, not a failure.
    3. **Move budgets enough to see something.** Here a channel could move by up to 15% of the
       total budget per week.
    4. **Refit often and use what you learned** in the months between.
    5. **Don't write off a channel after a few noisy weeks.** At zero spend you will never find
       out you were wrong.

    ## How far to trust this

    - **These are simulations.** The MMM has the right structure for these markets. Real data
      fits less well, and testing can't fix a wrong model.
    - **Twelve markets per company, all variations on one.** The averages with a hidden channel
      depend a lot on a single market. Without it, testing still gains about 130 thousand
      (+40 to +238).
    - **I only tried a neglected channel that was strong.** If yours is neglected because it is
      truly weak, testing it costs money and only confirms what you thought.
    - **Both companies spent too little in total,** about 60% of the best budget. With the
      balanced past, that explains most of the gain over never changing the budget. With the hidden
      channel, it is mostly the split.
    - **Nothing changes over the year:** no seasons, trends or competitors.
    - 13 of the 5,088 model fits were flagged for poor convergence. They were kept.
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
