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


def make_game_boards(rng, count):
    """Random 16x16 boards laid out like the real board game: a closed 2x2 block in the
    middle, two short walls on every edge, and 17 L-shaped corners that do not touch.
    Returns the walls and the 17 corner cells, which are where targets go."""
    n = 16
    walls = make_walls(rng, count, n, corners=0, singles=0)
    b = np.arange(count)

    def add(cell, direction):  # never called for a wall on the edge of the board
        walls[b, cell, direction] = True
        walls[b, cell + deltas(n)[direction], OPPOSITE[direction]] = True

    for r, c, sides in [(7, 7, (UP, LEFT)), (7, 8, (UP, RIGHT)), (8, 7, (DOWN, LEFT)), (8, 8, (DOWN, RIGHT))]:
        for d in sides:
            add(np.full(count, r * n + c), np.full(count, d))
    for low, high in [(1, 7), (8, 14)]:  # one wall in each half of each edge
        for line in (0, n - 1):
            add(line * n + rng.integers(low, high, size=count), np.full(count, RIGHT))
            add(rng.integers(low, high, size=count) * n + line, np.full(count, DOWN))

    row, col = np.divmod(np.arange(n * n), n)
    inside = (row > 0) & (row < n - 1) & (col > 0) & (col < n - 1)
    free = np.tile(inside & ~((abs(row - 7.5) < 2) & (abs(col - 7.5) < 2)), (count, 1))
    quarter = (row >= 8) * 2 + (col >= 8)
    order = rng.random((count, n * n), dtype=np.float32)
    corners = np.empty((count, 17), dtype=np.int64)
    for k in range(17):  # one corner of each shape in each quarter, then one anywhere
        cell = np.where(free & ((quarter == k // 4) | (k == 16)), order, -1).argmax(1)
        corners[:, k] = cell
        shape = np.full(count, k % 4) if k < 16 else rng.integers(4, size=count)
        add(cell, shape // 2)      # up or down
        add(cell, 2 + shape % 2)   # left or right
        free &= (abs(row - row[cell][:, None]) > 1) | (abs(col - col[cell][:, None]) > 1)
    return walls, corners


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
