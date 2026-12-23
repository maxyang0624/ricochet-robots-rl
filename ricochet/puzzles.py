"""Pools of one-robot puzzles, each graded by its shortest solution."""
import numpy as np

from .game import make_walls
from .solver import UNREACHABLE, distances, slide_table

# Separate random seeds keep training boards apart from the ones used for scoring.
SEEDS = {"train": 1, "validation": 2, "test": 3}


class PuzzlePool:
    def __init__(self, split, boards, n=8, min_per_level=500):
        rng = np.random.default_rng(SEEDS[split])
        self.n = n
        self.walls = make_walls(rng, boards, n)
        dest = slide_table(self.walls, n)
        # Target: a random cell where a sliding robot can actually stop.
        stops = np.zeros((boards, n * n), dtype=bool)
        moved = dest != np.arange(n * n)[None, :, None]
        b, cell, d = np.nonzero(moved)
        stops[b, dest[b, cell, d]] = True
        self.target = np.where(stops, rng.random(stops.shape), -1).argmax(1)
        self.dist = distances(dest, self.target)

        solvable = (self.dist > 0) & (self.dist < UNREACHABLE)
        self.all_starts = np.argwhere(solvable)  # rows of (board, start cell)
        level = self.dist[solvable]
        self.by_level = {}
        for k in range(1, level.max() + 1):
            rows = self.all_starts[level == k]
            if len(rows) < min_per_level:
                break
            self.by_level[k] = rows
        self.max_level = len(self.by_level)

    def sample(self, rng, count):
        """Puzzles as they naturally occur: returns (boards, start cells)."""
        rows = self.all_starts[rng.integers(len(self.all_starts), size=count)]
        return rows[:, 0], rows[:, 1]

    def sample_levels(self, rng, levels):
        """One random puzzle for each requested shortest-solution length."""
        rows = np.empty((len(levels), 2), dtype=np.int64)
        for k in np.unique(levels):
            where = levels == k
            pool = self.by_level[k]
            rows[where] = pool[rng.integers(len(pool), size=where.sum())]
        return rows[:, 0], rows[:, 1]
