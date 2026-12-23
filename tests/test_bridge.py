import numpy as np
import pytest
import torch
from conftest import WEEKS
from pymc_marketing.pytensor_utils import extract_response_distribution
from pytensor.graph.replace import graph_replace
from pytensor.xtensor import as_xtensor

from mmm_botorch.bridge import ResponseBridge
from mmm_botorch.simulator import L_MAX, Truth

BUDGETS = np.array([[60_000.0, 40_000.0], [97_000.0, 3_000.0], [0.0, 100_000.0]])


def test_gradcheck(bridge):
    # Raw spend is ~1e5, so check in units of 100k to keep finite differences sound.
    X = torch.tensor(BUDGETS[:2] / 1e5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: bridge(x * 1e5) / 1e5, (X,), eps=1e-6)


def test_matches_direct_pytensor(bridge, built_mmm, posterior, market):
    graph = extract_response_distribution(
        built_mmm.model, posterior, "channel_contribution"
    )
    channel_data = built_mmm.model["channel_data"]
    scale = float(built_mmm.model["target_scale"].get_value())
    for budget in BUDGETS:
        tail = np.zeros((L_MAX - 1, 2))
        spend = np.vstack([market.past_spend, np.tile(budget, (WEEKS, 1)), tail])
        replacement = as_xtensor(spend, dims=channel_data.dims)
        direct = graph_replace(graph, {channel_data: replacement})
        direct = direct.transpose("sample", "date", "channel").values.eval()
        expected = direct[:, L_MAX - 1 :].sum(axis=(1, 2)) * scale
        actual = bridge(torch.from_numpy(budget)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_matches_simulator_response(bridge, built_mmm, posterior, market):
    channel_scale = built_mmm.model["channel_scale"].get_value()
    target_scale = float(built_mmm.model["target_scale"].get_value())
    draws = posterior.stack(sample=("chain", "draw")).transpose("sample", "channel")
    spend = np.vstack([np.tile(BUDGETS[0], (WEEKS, 1)), np.zeros((L_MAX - 1, 2))])
    expected = [
        Truth(
            alpha=draws["adstock_alpha"].values[s],
            lam=draws["saturation_lam"].values[s] / channel_scale,
            beta=draws["saturation_beta"].values[s] * target_scale,
            baseline=0.0,
            noise_sd=0.0,
        )
        .media_response(spend, market.past_spend)
        .sum()
        for s in range(draws.sizes["sample"])
    ]
    np.testing.assert_allclose(bridge(torch.from_numpy(BUDGETS[0])), expected)


def test_batch_shape_and_dtype(bridge):
    X = torch.from_numpy(np.stack([BUDGETS, BUDGETS]))
    out = bridge(X)
    assert out.shape == (2, 3, bridge.n_draws)
    torch.testing.assert_close(out[1, 2], bridge(X[1, 2]))
    with pytest.raises(TypeError):
        bridge(X.float())


def test_update_matches_a_fresh_bridge(built_mmm, posterior, market, bridge):
    past = market.past_spend[:, ::-1] * 1.5
    updated = ResponseBridge(built_mmm, posterior, market.past_spend, WEEKS)
    updated.update(posterior * 0.7, past)
    fresh = ResponseBridge(built_mmm, posterior * 0.7, past, WEEKS)
    X = torch.from_numpy(BUDGETS)
    torch.testing.assert_close(updated(X), fresh(X))
    assert not torch.allclose(updated(X), bridge(X))
