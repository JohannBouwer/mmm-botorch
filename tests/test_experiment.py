import numpy as np

from mmm_botorch.experiment import Experiment, run_policy
from mmm_botorch.model import FitSettings
from mmm_botorch.simulator import make_market


def test_short_run_adds_up():
    fit = FitSettings(draws=25, tune=50, chains=2, target_accept=0.8)
    frame = run_policy(Experiment(rounds=3, fit=fit), "kg-0.25", 0)
    channels = ["x1", "x2", "x3", "x4"]
    assert list(frame["refitted"]) == [True, False, True, True]
    average = make_market(0).history[channels].sum(axis=1).mean()
    np.testing.assert_allclose(frame["average_total"], average)
    spend = frame[[f"spend_{c}" for c in channels]].to_numpy()[:-1]
    path = np.vstack([np.full(4, average / 4), spend])
    assert np.abs(np.diff(path, axis=0)).max() <= 0.15 * average + 1
    assert np.isfinite(frame["profit"]).all()
    assert (frame["best_total_q05"] < frame["best_total_q95"]).all()
