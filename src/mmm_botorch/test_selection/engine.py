"""EVOI and EIG of a geo test, from what each posterior draw predicts."""

import numpy as np


def simulate_results(X, noise, n_sim, rng):
    """Imagined results: pick a draw as the truth, and add the test's noise."""
    truth = (rng.random(n_sim) * len(X)).astype(int)
    return truth, X[truth] + noise * rng.standard_normal(n_sim)


def update_weights(Y, X, noise):
    """Bayes' rule on the draws: (results, draws) weights, and the log likelihoods."""
    loglik = -0.5 * ((Y[:, None] - X) / noise) ** 2
    W = np.exp(loglik - loglik.max(1, keepdims=True))
    return W / W.sum(1, keepdims=True), loglik


def score_test(X, noise, profit, rng, n_sim=2000, batch=500):
    """EVOI, its standard error, and EIG.

    X: the lift each draw predicts. noise: standard error of the test. profit: yearly
    profit, (draws, budgets).
    """
    today = profit.mean(0).argmax()
    gain_table = profit - profit[:, [today]]
    gains, info = [], []
    for _ in range(n_sim // batch):
        truth, Y = simulate_results(X, noise, batch, rng)
        W, loglik = update_weights(Y, X, noise)
        gains.append((W @ gain_table).max(1))
        peak = loglik.max(1, keepdims=True)
        log_evidence = peak[:, 0] + np.log(np.exp(loglik - peak).mean(1))
        info.append(loglik[np.arange(batch), truth] - log_evidence)
    gains = np.concatenate(gains)
    return {
        "evoi": gains.mean(),
        "evoi_se": gains.std() / np.sqrt(len(gains)),
        "eig": np.concatenate(info).mean(),
    }
