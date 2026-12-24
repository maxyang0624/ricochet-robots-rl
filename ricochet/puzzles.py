"""Pools of puzzles, each graded by its shortest solution.

Both pools share one interface: sample() and sample_levels() return
(board numbers, robot cells [puzzle, robot], shortest solution lengths).
"""
import numpy as np

from .game import make_walls
from .solver import UNREACHABLE, distances, slide_table

# Separate random seeds keep training boards apart from the ones used for scoring.
SEEDS = {"train": 1, "validation": 2, "test": 3}


def make_pool(split, boards, robots):
    return {1: PuzzlePool, 2: TwoRobotPool}[robots](split, boards)


class PuzzlePool:
    """One robot."""
    robots = 1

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
        """Puzzles as they naturally occur."""
        rows = self.all_starts[rng.integers(len(self.all_starts), size=count)]
        return rows[:, 0], rows[:, 1:2], self.dist[rows[:, 0], rows[:, 1]]

    def sample_levels(self, rng, levels):
        """One random puzzle for each requested shortest-solution length."""
        rows = np.empty((len(levels), 2), dtype=np.int64)
        for k in np.unique(levels):
            where = levels == k
            pool = self.by_level[k]
            rows[where] = pool[rng.integers(len(pool), size=where.sum())]
        return rows[:, 0], rows[:, 1:2], np.asarray(levels)


class TwoRobotPool:
    """Two robots; robot 0 must reach the target. The target can be any cell, so
    many puzzles can only be solved by moving robot 1 into place as a blocker.

    Puzzles that need more than `longest` moves are left out: the hardest need over
    40, which is more than a game allows (MAX_MOVES in env.py)."""
    robots = 2

    def __init__(self, split, boards, n=8, min_per_level=2000, keep_per_level=1_000_000,
                 keep_natural=500_000, longest=12, chunk=500, device="cuda"):
        import torch

        from .solver2 import grade
        rng = np.random.default_rng(SEEDS[split])
        pick = torch.Generator(device).manual_seed(SEEDS[split])
        self.n, cells = n, n * n
        self.walls = make_walls(rng, boards, n)
        self.target = rng.integers(cells, size=boards)

        def some(mask, limit):
            """Up to `limit` random positions where mask is true."""
            index = mask.reshape(-1).nonzero()[:, 0]
            if len(index) <= limit:
                return index
            return index[torch.randint(len(index), (limit,), generator=pick, device=device)]

        chunks = -(-boards // chunk)
        natural, levels = [], {}
        for first in range(0, boards, chunk):
            both, alone = grade(self.walls[first:first + chunk], self.target[first:first + chunk], n, device)
            flat, stuck = both.reshape(-1), alone.reshape(-1) == UNREACHABLE

            def rows(index):
                a_b = index % cells ** 2
                return torch.stack([index // cells ** 2 + first, a_b // cells, a_b % cells,
                                    flat[index].long(), stuck[index].long()], 1).int().cpu().numpy()

            solvable = (both > 0) & (both <= longest)
            natural.append(rows(some(solvable, -(-keep_natural // chunks))))
            for k in range(1, int(both[solvable].max()) + 1):
                levels.setdefault(k, []).append(rows(some(both == k, -(-keep_per_level // chunks))))
        # Rows of (board, robot 0, robot 1, shortest solution, 1 if robot 1 has to move)
        self.natural = np.concatenate(natural)
        self.by_level = {}
        for k in sorted(levels):
            found = np.concatenate(levels[k])
            if len(found) < min_per_level:
                break
            self.by_level[k] = found
        self.max_level = len(self.by_level)

    @staticmethod
    def _split(rows):
        rows = rows.astype(np.int64)
        return rows[:, 0], rows[:, 1:3], rows[:, 3]

    def sample(self, rng, count, needs_blocker=None):
        """Puzzles as they naturally occur. needs_blocker=True keeps only those that
        robot 0 cannot solve alone, however many moves it makes; False keeps the rest."""
        rows = self.natural
        if needs_blocker is not None:
            rows = rows[rows[:, 4] == needs_blocker]
        return self._split(rows[rng.integers(len(rows), size=count)])

    def sample_levels(self, rng, levels):
        """One random puzzle for each requested shortest-solution length."""
        out = np.empty((len(levels), 5), dtype=np.int32)
        for k in np.unique(levels):
            where = levels == k
            pool = self.by_level[k]
            out[where] = pool[rng.integers(len(pool), size=where.sum())]
        return self._split(out)
