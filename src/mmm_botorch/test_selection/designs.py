"""The tests that can be run, and the grid of candidates."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Cell:
    """One group of test regions.

    `changes` pairs a channel with its weekly spend, as a share of today's. `outcomes`
    are "sales" or "<channel>_volume".
    """

    changes: tuple[tuple[str, tuple[float, ...]], ...]
    region_share: float
    outcomes: tuple[str, ...] = ("sales",)

    @property
    def weeks(self) -> int:
        return len(self.changes[0][1])

    def ratios(self, channels: list[str]) -> np.ndarray:
        """Weekly spend as a share of today's: (weeks, channels)."""
        ratios = np.ones((self.weeks, len(channels)))
        for channel, weekly in self.changes:
            ratios[:, channels.index(channel)] = weekly
        return ratios


@dataclass(frozen=True)
class Design:
    cells: tuple[Cell, ...]

    def __str__(self) -> str:
        parts = []
        for cell in self.cells:
            levels = ", ".join(
                f"{channel} at " + "/".join(f"{x:.0%}" for x in dict.fromkeys(weekly))
                for channel, weekly in cell.changes
            )
            parts.append(f"{levels}, {cell.weeks} weeks, {cell.region_share:.0%}")
        return " | ".join(parts)


def simple_test(channel, level, weeks=4, region_share=0.3, outcomes=("sales",)):
    """One channel at a constant level."""
    return Design((Cell(((channel, (level,) * weeks),), region_share, outcomes),))


def design_grid(
    channels,
    levels=tuple(i / 5 for i in range(11) if i != 5),
    weeks=(2, 4, 6, 8),
    region_shares=(0.1, 0.2, 0.3),
    outcomes=("sales",),
) -> list[Design]:
    return [
        simple_test(*settings, outcomes)
        for settings in product(channels, levels, weeks, region_shares)
    ]
