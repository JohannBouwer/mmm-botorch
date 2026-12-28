"""Model comparison without a likelihood, after Hainy et al. (2022)."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def classifier_accuracy(predictions, noise, n_sim=5000, seed=0) -> float:
    """How often a random forest names the right model, from out-of-bag results.

    `predictions` holds one (draws, outcomes) array per model.
    """
    rng = np.random.default_rng(seed)
    draws = [X[rng.integers(len(X), size=n_sim)] for X in predictions]
    results = np.vstack(draws)
    results = results + noise * rng.standard_normal(results.shape)
    model = np.repeat(np.arange(len(predictions)), n_sim)
    forest = RandomForestClassifier(
        300, min_samples_leaf=50, oob_score=True, n_jobs=4, random_state=seed
    )
    return forest.fit(results, model).oob_score_
