import numpy as np

from mmm_botorch.metrics import optimal_path, path_response
from mmm_botorch.policies import project
from mmm_botorch.simulator import make_market


def test_optimal_path_is_feasible_and_beats_random_paths():
    market = make_market("hidden_channel", seed=0)
    start, past = market.initial_spend, market.past_spend
    best = optimal_path(market.truth, past, start, rounds=5, weeks=4, max_move=0.05)
    assert np.abs(np.diff(np.vstack([start, best]), axis=0)).max() <= 5_000 + 0.1
    np.testing.assert_allclose(best.sum(axis=1), market.weekly_budget)
    top = path_response(market.truth, best, past, 4).sum()

    rng = np.random.default_rng(0)
    for scale in (0.002, 0.01, 0.05):
        for _ in range(30):
            shares, path = start / 1e5, []
            for target in best / 1e5:
                bounds = np.maximum(shares - 0.05, 0), np.minimum(shares + 0.05, 1)
                shares = project(target + rng.normal(0, scale, 4), *bounds)
                path.append(shares * 1e5)
            other = path_response(market.truth, np.array(path), past, 4).sum()
            assert other <= top * (1 + 1e-7)
