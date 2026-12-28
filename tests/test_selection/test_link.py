"""Is B a mediator for A? The first case of Part B in docs/test-selection-plan.md."""

import numpy as np
import pytest

from mmm_botorch.test_selection.classifier import classifier_accuracy
from mmm_botorch.test_selection.engine import (
    score_design,
    simulate_results,
    update_weights,
)
from mmm_botorch.test_selection.select import update_models

N = 3000


@pytest.fixture(scope="module")
def predictions():
    """Per test, the predictions of the models without and with the link."""
    rng = np.random.default_rng(0)
    tests = {"B: sales": [], "A: sales": [], "A: volume": [], "A: both": []}
    for share in (np.zeros(N), rng.beta(4, 9, N)):
        direct, through_b = rng.normal(20, 6, N), rng.normal(40, 8, N)
        sales = -(direct + share * through_b)
        volume = -100 * share
        tests["B: sales"].append(-through_b[:, None])
        tests["A: sales"].append(sales[:, None])
        tests["A: volume"].append(volume[:, None])
        tests["A: both"].append(np.stack([sales, volume], 1))
    return tests


@pytest.mark.parametrize(
    "test, eig, picked",
    [
        ("B: sales", 0.00, 0.50),
        ("A: sales", 0.12, 0.69),
        ("A: volume", 0.43, 0.89),
        ("A: both", 0.45, 0.90),
    ],
)
def test_matches_the_plan(predictions, test, eig, picked):
    X = predictions[test]
    noise = np.full(X[0].shape[1], 10.0)
    score = score_design(
        np.vstack(X),
        noise,
        np.full(2 * N, 0.5 / N),
        np.repeat([0, 1], N),
        np.zeros((2 * N, 1)),
        0.0,
        np.random.default_rng(0),
        smooth=False,
    )
    assert score["eig_form"] == pytest.approx(eig, abs=0.04)
    assert score["p_correct_form"] == pytest.approx(picked, abs=0.03)
    assert classifier_accuracy(X, noise) == pytest.approx(picked, abs=0.03)


@pytest.mark.parametrize("repeats, expected", [(1, 0.65), (3, 0.86)])
def test_probability_of_the_true_model(predictions, repeats, expected):
    X, q = np.vstack(predictions["A: both"]), np.full(2 * N, 0.5 / N)
    noise = np.full(2, 10 / np.sqrt(repeats))  # the average of the repeated tests
    sure, runs = 0, 4000
    rng = np.random.default_rng(1)
    for _ in range(runs // 500):
        truth, results = simulate_results(X, noise, q, 500, rng)
        link = update_weights(results, X, noise, q)[0][:, N:].sum(1)
        sure += (np.where(truth >= N, link, 1 - link) >= 0.9).sum()
    assert sure / runs == pytest.approx(expected, abs=0.03)


def test_update_agrees_with_the_engine(predictions):
    X, noise, result = predictions["A: both"], np.full(2, 10.0), [-30.0, -20.0]
    W = update_weights(np.array([result]), np.vstack(X), noise, np.full(2 * N, 0.5 / N))
    update = update_models(X, result, noise)
    assert update["probabilities"][1] == pytest.approx(W[0][0, N:].sum())


def test_says_when_no_model_fits(predictions):
    X, noise = predictions["A: both"], np.full(2, 10.0)
    assert update_models(X, [-20, 0], noise)["some_model_fits"]
    assert not update_models(X, [60, 40], noise)["some_model_fits"]
