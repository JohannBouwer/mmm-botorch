# Learning with a marketing mix model

A marketing mix model (MMM) sets the ad budget from what it has learnt so far. This repo
asks two questions about teaching it more, in simulated markets where the best budget is
known.

## 1. Should the budget explore?

**Yes, with knowledge gradient (KG).** It weighs what a budget would teach against what it
costs. After a balanced past it ties with always following the best guess (greedy). When the
past budget missed a strong channel, it misses about half as much profit. It beats Thompson
sampling in both.

![Yearly profit missed by greedy, Thompson sampling and KG](notebooks/kg_result.png)

Method, setup and results: [`notebooks/explore_or_exploit.py`](notebooks/explore_or_exploit.py)

## 2. Which geo test should you run?

**The one with the highest expected value of information (EVOI) minus its cost.** That adds
46k a year on a weekly budget of 100k. Tests picked by expected information gain (EIG), or
by pausing the most uncertain channel, roughly break even.

![Yearly profit gained by tests picked with EVOI, EIG and a rule of thumb](notebooks/evoi_result.png)

Method, setup and results: [`notebooks/evoi_and_eig.py`](notebooks/evoi_and_eig.py)

Both are simulations with an MMM of the right form. Each notebook lists its limits.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The notebooks only read the saved results in
`notebooks/data/`. Each has an `.html` version that opens in a browser without Python.

```
uv sync
uv run marimo run notebooks/explore_or_exploit.py
uv run marimo run notebooks/evoi_and_eig.py
uv run pytest
```

To run the experiments again, which takes hours:

```
uv run python -m mmm_botorch.experiment --out results/budgets
uv run python -m mmm_botorch.test_selection.experiment --out results/test_selection
```

## The code

| In `src/mmm_botorch/` | What it does |
|---|---|
| `model.py` | the [PyMC-Marketing](https://www.pymc-marketing.io/) MMM, and profit per posterior draw |
| `simulator.py`, `metrics.py` | the markets of question 1, and the best budget in each |
| `kg.py`, `policies.py` | the value of learning, and greedy, Thompson sampling and KG, with [BoTorch](https://botorch.org/) |
| `experiment.py` | question 1: a year of weekly budgets |
| `test_selection/engine.py` | EVOI and EIG of a test |
| `test_selection/geo_test.py`, `budgets.py` | what a test would show and cost, and the budgets to choose from |
| `test_selection/experiment.py` | question 2: one test per market |
