"""Rules of Ricochet Robots, written to run on many boards at once.

A cell is a single number: row * n + column.
walls[board, cell, direction] is True if a robot cannot leave `cell` that way.
A robot slides until a wall or another robot stops it. Robot 0 must STOP on the
target; sliding over it does not count.
"""
import numpy as np

UP, DOWN, LEFT, RIGHT = range(4)
DIR_NAMES = ["up", "down", "left", "right"]
OPPOSITE = np.array([DOWN, UP, RIGHT, LEFT])


def deltas(n):
    return np.array([-n, n, -1, 1])


def make_walls(rng, count, n=8, corners=6, singles=3):
    """Random boards: L-shaped corners (as in the real game) plus a few single walls."""
    walls = np.zeros((count, n, n, 4), dtype=bool)
    walls[:, 0, :, UP] = walls[:, -1, :, DOWN] = True
    walls[:, :, 0, LEFT] = walls[:, :, -1, RIGHT] = True
    walls = walls.reshape(count, n * n, 4)

    def add(cell, direction):
        b = np.arange(count)
        inside = ~walls[b, cell, direction]  # an existing wall needs no change
        walls[b, cell, direction] = True
        neighbour = cell + deltas(n)[direction]
        walls[b[inside], neighbour[inside], OPPOSITE[direction[inside]]] = True

    for _ in range(corners):
        cell = rng.integers(n * n, size=count)
        add(cell, rng.integers(0, 2, size=count))  # up or down
        add(cell, rng.integers(2, 4, size=count))  # left or right
    for _ in range(singles):
        add(rng.integers(n * n, size=count), rng.integers(0, 4, size=count))
    return walls


def slide(walls, robots, robot, direction, n):
    """Final cell of the moved robot, for each board. robots: [board, robot] cells."""
    b = np.arange(len(robots))
    cell = robots[b, robot].copy()
    step = deltas(n)[direction]
    moving = np.ones(len(robots), dtype=bool)
    for _ in range(n - 1):
        moving &= ~walls[b, cell, direction]
        moving &= ~(robots == (cell + step)[:, None]).any(1)
        cell = np.where(moving, cell + step, cell)
    return cell


def to_text(walls, robots, target, n):
    """Draw one board as text."""
    lines = []
    for r in range(n):
        top, mid = "", ""
        for c in range(n):
            cell = r * n + c
            here = np.flatnonzero(np.asarray(robots) == cell)
            mark = str(here[0]) if len(here) else ("*" if cell == target else ".")
            top += "+" + ("--" if walls[cell, UP] else "  ")
            mid += ("|" if walls[cell, LEFT] else " ") + mark + " "
        lines += [top + "+", mid + "|"]
    return "\n".join(lines + ["+--" * n + "+"])
