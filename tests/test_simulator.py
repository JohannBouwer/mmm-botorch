import numpy as np
import pandas as pd
import pytest

from mmm_botorch.simulator import SCENARIOS, make_market


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_reproducible_from_seed(scenario):
    runs = []
    for seed in (3, 3, 4):
        market = make_market(scenario, seed=seed)
        rounds = [market.step(market.initial_spend, 4) for _ in range(2)]
        runs.append(pd.concat([market.history, *rounds]))
    pd.testing.assert_frame_equal(runs[0], runs[1])
    assert not np.allclose(runs[0]["sales"], runs[2]["sales"])


def test_noise_does_not_depend_on_spend():
    noise = []
    for shift in (0.0, 5_000.0):
        market = make_market("stagnant", n_channels=2, seed=0)
        spend = market.initial_spend + np.array([shift, -shift])
        past = market.past_spend
        sales = market.step(spend, 4)["sales"].to_numpy()
        media = market.truth.media_response(np.tile(spend, (4, 1)), past)
        noise.append(sales - media)
    np.testing.assert_allclose(noise[0], noise[1])


def test_adstock_state_carries_between_rounds():
    split = make_market("hidden_channel", seed=2)
    joint = make_market("hidden_channel", seed=2)
    spend = joint.initial_spend[::-1].copy()
    parts = pd.concat([split.step(spend, 3), split.step(spend, 5)], ignore_index=True)
    pd.testing.assert_frame_equal(parts, joint.step(spend, 8))


def test_reveals_only_total_sales():
    market = make_market("stagnant", seed=0)
    expected = ["date", *market.channels, "sales"]
    assert list(market.history) == expected
    assert list(market.step(market.initial_spend, 2)) == expected


def test_scenarios_have_their_intended_history():
    stagnant = make_market("stagnant", seed=0)
    spend = stagnant.history[stagnant.channels]
    assert (spend.std() / spend.mean()).max() < 0.05
    assert spend.corr().to_numpy().min() > 0.7

    hidden = make_market("hidden_channel", seed=0)
    spend = hidden.history[hidden.channels]
    assert spend.iloc[:, -1].sum() / spend.to_numpy().sum() < 0.05
