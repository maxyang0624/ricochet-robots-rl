"""Perfect solvers, used to grade puzzles and to judge the agent."""
from collections import deque

import numpy as np

from .game import DOWN, LEFT, RIGHT, UP

UNREACHABLE = 99


def solve(walls, robots, target, n, max_depth=20):
    """Shortest solution for one board as [(robot, direction), ...], or None.

    Plain breadth-first search; works with any number of robots. It has its own
    slide code on purpose, so tests can compare it with the fast version.
    """
    def move(state, i, d):
        r, c = divmod(state[i], n)
        others = {divmod(p, n) for j, p in enumerate(state) if j != i}
        dr, dc = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}[d]
        while not walls[r * n + c, d] and (r + dr, c + dc) not in others:
            r, c = r + dr, c + dc
        return state[:i] + (r * n + c,) + state[i + 1:]

    start = tuple(int(p) for p in robots)
    came_from = {start: None}
    queue = deque([(start, 0)])
    while queue:
        state, depth = queue.popleft()
        if state[0] == target:
            path = []
            while came_from[state] is not None:
                state, action = came_from[state]
                path.append(action)
            return path[::-1]
        if depth == max_depth:
            continue
        for i in range(len(state)):
            for d in range(4):
                nxt = move(state, i, d)
                if nxt not in came_from:
                    came_from[nxt] = (state, (i, d))
                    queue.append((nxt, depth + 1))
    return None


def slide_table(walls, n):
    """dest[board, cell, direction] for a robot alone on the board."""
    count = len(walls)
    w = walls.reshape(count, n, n, 4)
    own = np.broadcast_to(np.arange(n * n).reshape(n, n), (count, n, n))
    dest = np.empty((count, n, n, 4), dtype=np.int64)
    for k in range(n):
        for d, line, previous in [(UP, (slice(None), k), (slice(None), k - 1)),
                                  (LEFT, (slice(None), slice(None), k), (slice(None), slice(None), k - 1)),
                                  (DOWN, (slice(None), n - 1 - k), (slice(None), n - k)),
                                  (RIGHT, (slice(None), slice(None), n - 1 - k), (slice(None), slice(None), n - k))]:
            here = own[line]
            dest[line + (Ellipsis, d)] = here if k == 0 else np.where(
                w[line + (Ellipsis, d)], here, dest[previous + (Ellipsis, d)])
    return dest.reshape(count, n * n, 4)


def distances(dest, target):
    """dist[board, cell]: fewest moves from each cell to the target (one robot)."""
    count, cells, _ = dest.shape
    dist = np.full((count, cells), UNREACHABLE, dtype=np.int64)
    dist[np.arange(count), target] = 0
    while True:
        best = np.take_along_axis(dist, dest.reshape(count, -1), 1).reshape(dest.shape).min(2) + 1
        new = np.minimum(dist, best)
        if (new == dist).all():
            return dist
        dist = new
