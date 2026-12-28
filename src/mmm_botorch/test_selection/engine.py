"""Scores a marketing test before it runs, from what each posterior draw predicts."""

import warnings

import arviz as az
import numpy as np

MAX_KHAT = 0.7
MIN_ESS = 50


def simulate_results(X, noise, q, n_sim, rng):
    truth = rng.choice(len(q), n_sim, p=q)
    return truth, X[truth] + noise * rng.standard_normal((n_sim, X.shape[1]))


def update_weights(Y, X, noise, q):
    """Weights of the draws after each result, log likelihoods and log evidence."""
    loglik = -0.5 * (((Y[:, None, :] - X[None]) / noise) ** 2).sum(-1)
    joint = loglik + np.log(q)
    peak = joint.max(1, keepdims=True)
    evidence = np.exp(joint - peak).sum(1, keepdims=True)
    W = np.exp(joint - peak) / evidence
    log_evidence = (peak + np.log(evidence))[:, 0]
    return W, loglik, log_evidence


def smooth_weights(W, loglik, q):
    """Pareto-smoothed weights and k-hat, one per result.

    Where smoothing breaks down, the plain weights stay and k-hat is infinite. k-hat is
    NaN where there is no tail to fit: very few draws, or equal weights.
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        log_weights, khat = az.base.array_stats.psislw(-loglik)
        joint = log_weights + np.log(q)
        smoothed = np.exp(joint - joint.max(1, keepdims=True))
        smoothed /= smoothed.sum(1, keepdims=True)
    failed = ~np.isfinite(smoothed).all(1)
    return np.where(failed[:, None], W, smoothed), np.where(failed, np.inf, khat)


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-300, 1))).sum(-1)


def score_design(
    X, noise, q, form, profit, cost, rng, n_sim=4000, batch=500, smooth=True
):
    """Value of one test.

    X: (draws, outcomes) predictions of all models, stacked. noise: (outcomes,) standard
    errors. q: (draws,) starting weights, summing to 1. form: (draws,) model of each
    draw, from 0. profit: (draws, budgets) per year.
    """
    today = (q @ profit).argmax()
    gain_table = profit - profit[:, [today]]
    M = form.max() + 1
    prior_form = np.bincount(form, q, M)
    gains, info, post_form, true_form, ess, khat = [], [], [], [], [], []
    for start in range(0, n_sim, batch):
        n = min(batch, n_sim - start)
        truth, Y = simulate_results(X, noise, q, n, rng)
        W, loglik, log_ev = update_weights(Y, X, noise, q)
        info.append(loglik[np.arange(n), truth] - log_ev)
        if smooth:
            W, k = smooth_weights(W, loglik, q)
            khat.append(k)
        gains.append((W @ gain_table).max(1))
        post_form.append(np.stack([W[:, form == m].sum(1) for m in range(M)], 1))
        true_form.append(form[truth])
        ess.append(1 / (W**2).sum(1))
    gains, info, ess = map(np.concatenate, (gains, info, ess))
    post_form, true_form = np.concatenate(post_form), np.concatenate(true_form)
    return {
        "evoi": gains.mean(),
        "evoi_se": gains.std() / np.sqrt(n_sim),
        "cost": cost,
        "net": gains.mean() - cost,
        "eig": info.mean(),
        "eig_form": entropy(prior_form) - entropy(post_form).mean(),
        "p_correct_form": (post_form.argmax(1) == true_form).mean(),
        "confusion": np.stack([post_form[true_form == m].mean(0) for m in range(M)]),
        "share_low_ess": (ess < MIN_ESS).mean(),
        "share_high_khat": (
            (np.concatenate(khat) > MAX_KHAT).mean() if smooth else np.nan
        ),
    }


def eig_gaussian(s, sigma):
    return 0.5 * np.log1p((s / sigma) ** 2)
