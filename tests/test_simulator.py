import numpy as np
import pandas as pd
import pytest

from mmm_botorch.metrics import best_spend
from mmm_botorch.simulator import SPEND_CORRELATION, SPEND_SD, make_market

EQUAL = np.full(4, 25_000.0)


def test_reproducible_from_seed():
    runs = []
    for seed in (3, 3, 4):
        market = make_market(seed)
        runs.append(pd.concat([market.history, market.step(EQUAL), market.step(EQUAL)]))
    pd.testing.assert_frame_equal(runs[0], runs[1])
    assert not np.allclose(runs[0]["sales"], runs[2]["sales"])


def test_noise_does_not_depend_on_spend():
    noise = []
    for shift in (0.0, 5_000.0):
        market = make_market(0)
        spend = EQUAL + np.array([shift, -shift, 0, 0])
        past = market.past_spend
        sales = market.step(spend)["sales"].to_numpy()
        noise.append(sales - market.truth.media_response(spend[None], past))
    np.testing.assert_allclose(noise[0], noise[1])


def test_carryover_from_past_weeks_counts():
    market = make_market(2)
    plan = np.random.default_rng(0).uniform(0, 50_000, (5, 4))
    past, weeks = market.past_spend, []
    for spend in plan:
        weeks.append(market.truth.media_response(spend[None], market.past_spend)[0])
        market.step(spend)
    np.testing.assert_allclose(weeks, market.truth.media_response(plan, past))


def test_reveals_only_total_sales():
    market = make_market(0)
    expected = ["date", *market.channels, "sales"]
    assert list(market.history) == expected
    assert list(market.step(EQUAL)) == expected


def test_history_varies_as_intended():
    market = make_market(0, history_weeks=5_000)
    spend = market.history[market.channels]
    np.testing.assert_allclose(spend.std() / spend.mean(), SPEND_SD, atol=0.03)
    corr = spend.corr().to_numpy()[np.triu_indices(4, 1)]
    np.testing.assert_allclose(corr, SPEND_CORRELATION, atol=0.04)
    share = spend.sum() / spend.to_numpy().sum()
    np.testing.assert_allclose(share, 0.25, atol=0.005)


@pytest.mark.parametrize("spend", [np.zeros(3), np.full(4, -1.0), np.full(4, np.nan)])
def test_rejects_impossible_spend(spend):
    with pytest.raises(ValueError):
        make_market(0).step(spend)


def test_hidden_channel_is_strong_but_hardly_used():
    for seed in range(12):
        usual, market = make_market(seed), make_market(seed, "hidden")
        spend = market.history[market.channels].sum()
        assert spend["x4"] / spend.sum() == pytest.approx(0.03, abs=0.005)
        best = best_spend(market.truth.lam, market.truth.beta)
        assert best[3] / best.sum() > 0.27
        # Nothing else differs between the two situations.
        np.testing.assert_array_equal(market.truth.beta[:3], usual.truth.beta[:3])
        np.testing.assert_array_equal(market.truth.lam[:3], usual.truth.lam[:3])
