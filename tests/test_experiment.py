import numpy as np
import pytest

from mmm_botorch.experiment import Experiment, run_policy
from mmm_botorch.model import FitSettings
from mmm_botorch.simulator import make_market


@pytest.mark.parametrize("situation", ["balanced", "hidden"])
def test_short_run_adds_up(situation):
    fit = FitSettings(draws=25, tune=50, chains=2, target_accept=0.8)
    frame = run_policy(Experiment(rounds=3, fit=fit), situation, "kg-0.25", 0)
    channels = ["x1", "x2", "x3", "x4"]
    market = make_market(0, situation)
    average = market.history[channels].sum(axis=1).mean()
    np.testing.assert_allclose(frame["average_total"], average)
    spend = frame[[f"spend_{c}" for c in channels]].to_numpy()[:-1]
    path = np.vstack([market.past_shares * average, spend])
    assert np.abs(np.diff(path, axis=0)).max() <= 0.15 * average + 1
    assert (frame["profit"] + 1 < frame["best_profit"]).any()
    assert np.isfinite(frame[["profit", "best_profit", "hold_profit"]]).all(axis=None)
    assert (frame["best_total_q05"] < frame["best_total_q95"]).all()
