"""Pools of puzzles, each graded by its shortest solution.

All pools share one interface: sample() and sample_levels() return
(board numbers, robot cells [puzzle, robot], target cells, shortest solution lengths).
"""
import hashlib
import os
from pathlib import Path

import numpy as np

from .fast_solver import solve_many
from .game import make_game_boards, make_walls, slide
from .solver import UNREACHABLE, distances, slide_table

# Separate random seeds keep training boards apart from the ones used for scoring.
SEEDS = {"train": 1, "validation": 2, "test": 3}


def make_pool(split, boards, robots, size=8, anywhere=0.0):
    if size == 16:
        return GamePool(split, boards, robots, anywhere=anywhere)
    assert not anywhere, "only the full-size game has a choice of targets"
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
        return rows[:, 0], rows[:, 1:2], self.target[rows[:, 0]], self.dist[rows[:, 0], rows[:, 1]]

    def sample_levels(self, rng, levels):
        """One random puzzle for each requested shortest-solution length."""
        rows = np.empty((len(levels), 2), dtype=np.int64)
        for k in np.unique(levels):
            where = levels == k
            pool = self.by_level[k]
            rows[where] = pool[rng.integers(len(pool), size=where.sum())]
        return rows[:, 0], rows[:, 1:2], self.target[rows[:, 0]], np.asarray(levels)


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

    def _split(self, rows):
        rows = rows.astype(np.int64)
        return rows[:, 0], rows[:, 1:3], self.target[rows[:, 0]], rows[:, 3]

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


class GamePool:
    """The real board game's size and layout: 16x16, up to 4 robots, targets in corners.

    One random puzzle per board, solved exactly by fast_solver. Puzzles that need more
    than `longest` moves are left out; `kept` is the share that remains. For training,
    every position along each solution is used as well: its distance is known for free.

    `anywhere` is the share of boards whose target can be any cell instead of a corner.

    Finished pools are saved in cache/, because big ones take minutes to make."""
    n = 16

    def __init__(self, split, boards, robots, min_per_level=300, longest=14, anywhere=0.0):
        self.robots = robots
        here = Path(__file__).parent
        code = b"".join((here / name).read_bytes() for name in ("game.py", "puzzles.py", "fast_solver.c"))
        extra = f"_any{anywhere:g}" if anywhere else ""
        name = f"{split}_{boards}_{robots}_{longest}{extra}_{hashlib.sha1(code).hexdigest()[:10]}.npz"
        saved = here.parent / "cache" / name
        if not saved.exists():
            walls, starts, steps = self._make(split, boards, robots, longest, anywhere)
            saved.parent.mkdir(exist_ok=True)
            temporary = saved.with_suffix(f".{os.getpid()}")
            with open(temporary, "wb") as file:
                np.savez(file, walls=np.packbits(walls, axis=1), starts=starts, steps=steps)
            temporary.rename(saved)
        with np.load(saved) as data:
            self.walls = np.unpackbits(data["walls"], axis=1).astype(bool)
            self.natural, steps = data["starts"], data["steps"]
        self.kept = len(self.natural) / boards
        rows = np.concatenate([self.natural, steps])
        self.by_level = {}
        for k in range(1, longest + 1):
            found = rows[rows[:, -2] == k]
            if len(found) < min_per_level:
                break
            self.by_level[k] = found
        self.max_level = len(self.by_level)

    def _make(self, split, boards, robots, longest, anywhere=0.0, chunk=50_000):
        rng = np.random.default_rng(SEEDS[split])
        block = np.array([119, 120, 135, 136])  # the closed 2x2 middle
        outside = np.setdiff1d(np.arange(256), block)
        all_walls = np.empty((boards, 256, 4), dtype=bool)
        starts, steps = [], []  # rows of (board, robots..., target, shortest solution, 1 if a blocker has to move)
        for first in range(0, boards, chunk):
            count = min(chunk, boards - first)
            walls, corners = make_game_boards(rng, count)
            all_walls[first:first + count] = walls
            board = np.arange(count)
            target = corners[board, rng.integers(17, size=count)]
            if anywhere:
                target = np.where(rng.random(count) < anywhere, rng.choice(outside, size=count), target)
            cells = rng.integers(256, size=(count, robots))
            while True:  # redraw robots that share a cell, or sit on the target or in the middle
                taken = np.sort(np.column_stack([cells, target]), 1)
                bad = (taken[:, 1:] == taken[:, :-1]).any(1) | np.isin(cells, block).any(1)
                if not bad.any():
                    break
                cells[bad] = rng.integers(256, size=(bad.sum(), robots))
            # Many targets outside corners are out of reach. Proving that is slow, so training skips the slowest puzzles.
            limit = 1_000_000 if anywhere and split == "train" else 3_000_000
            length, _, path = solve_many(walls, board, cells, target, self.n, max_moves=longest, max_positions=limit)
            alone = solve_many(walls, board, cells, target, self.n, max_moves=31, movers=1)[0]
            good = np.flatnonzero(length > 0)
            rows = np.column_stack([good + first, cells[good], target[good], length[good], alone[good] < 0])
            starts.append(rows.astype(np.int32))
            for move in range(longest):  # play every solution, which also proves that it works
                robot, direction = np.divmod(path[good, move].astype(np.int64), 4)
                rows[np.arange(len(rows)), 1 + robot] = slide(walls[good], rows[:, 1:1 + robots], robot, direction, self.n)
                rows[:, -2] -= 1
                home = rows[:, 1] == rows[:, -3]
                if (home != (rows[:, -2] == 0)).any():
                    raise RuntimeError("a solution does not reach its target in the promised number of moves")
                rows, good = rows[~home], good[~home]
                if split == "train":
                    steps.append(rows.astype(np.int32))
        starts = np.concatenate(starts)
        return all_walls, starts, np.concatenate(steps) if steps else starts[:0]

    def _split(self, rows):
        rows = rows.astype(np.int64)
        return rows[:, 0], rows[:, 1:-3], rows[:, -3], rows[:, -2]

    def sample(self, rng, count, needs_blocker=None):
        """Random starting positions. needs_blocker works as in TwoRobotPool."""
        rows = self.natural
        if needs_blocker is not None:
            rows = rows[rows[:, -1] == needs_blocker]
        return self._split(rows[rng.integers(len(rows), size=count)])

    def sample_levels(self, rng, levels):
        """One random puzzle for each requested shortest-solution length."""
        out = np.empty((len(levels), self.robots + 4), dtype=np.int32)
        for k in np.unique(levels):
            where = levels == k
            pool = self.by_level[k]
            out[where] = pool[rng.integers(len(pool), size=where.sum())]
        return self._split(out)
