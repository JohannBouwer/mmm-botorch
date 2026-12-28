"""How precisely a test measures each outcome, in weekly units of the whole market."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from mmm_botorch.test_selection.designs import Design


class NoiseModel(Protocol):
    def standard_errors(self, design: Design) -> np.ndarray: ...


@dataclass(frozen=True)
class FixedNoise:
    """`reference` is the standard error per outcome of 4 weeks in 30% of the market."""

    reference: dict[str, float]

    def standard_errors(self, design):
        return np.array(
            [
                self.reference[outcome]
                * np.sqrt(4 / cell.weeks * 0.3 / cell.region_share)
                for cell in design.cells
                for outcome in cell.outcomes
            ]
        )


@dataclass(frozen=True)
class PlaceboNoise:
    """Spread of the lifts measured in the past, when no test ran.

    `history` holds a (weeks, regions) table per outcome. The lift is a difference in
    differences: the change in random test regions minus the change in the others, each
    against the same number of weeks before. Volumes are in percent, as in `predict`.
    """

    history: dict[str, pd.DataFrame]
    n_placebos: int = 2000
    seed: int = 0

    def standard_errors(self, design):
        return np.array(
            [
                self._spread(outcome, cell.weeks, cell.region_share)
                for cell in design.cells
                for outcome in cell.outcomes
            ]
        )

    def _spread(self, outcome, weeks, region_share):
        table = self.history[outcome].to_numpy(float)
        n_weeks, n_regions = table.shape
        n_test = round(region_share * n_regions)
        if not 0 < n_test < n_regions or n_weeks < 2 * weeks:
            raise ValueError("not enough regions or weeks for this test")
        rng = np.random.default_rng(self.seed)
        lifts = []
        for _ in range(self.n_placebos):
            start = rng.integers(weeks, n_weeks - weeks + 1)
            before = table[start - weeks : start].mean(0)
            during = table[start : start + weeks].mean(0)
            test = np.zeros(n_regions, bool)
            test[rng.choice(n_regions, n_test, replace=False)] = True
            growth = during[test].sum() / before[test].sum()
            control = during[~test].sum() / before[~test].sum()
            scale = 100 if outcome != "sales" else before.sum()
            lifts.append((growth - control) * scale)
        return np.std(lifts)
