import numpy as np

from mmm_botorch.loop import Experiment, run_policies
from mmm_botorch.model import FitSettings


def test_end_to_end_two_rounds():
    fit = FitSettings(draws=25, tune=50, chains=2, target_accept=0.8)
    experiment = Experiment("hidden_channel", n_channels=2, rounds=2, fit=fit)
    results = run_policies(experiment, ["greedy", "thompson"], seed=0)
    assert len(results) == 2 * 3
    spend = results.loc[results["round"] < 2, ["spend_x1", "spend_x2"]].to_numpy()
    np.testing.assert_allclose(spend.sum(axis=1), 100_000)
    assert np.isfinite(results["cumulative_regret"]).all()
    assert (results.groupby("policy")["cumulative_regret"].last() >= -1).all()
    assert (results["uncertainty"] > 0).all()
    assert results.loc[results["round"] == 0, "uncertainty"].nunique() == 1
    assert {"divergences", "max_rhat", "bad_fit"} <= set(results)
