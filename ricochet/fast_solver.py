"""Python side of fast_solver.c, which is compiled with gcc the first time it is used."""
import ctypes
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

MAX_PATH = 32
TOO_LONG, GAVE_UP = -1, -2  # needs over max_moves; needed over max_positions


@lru_cache(None)
def _library(wide):
    source = Path(__file__).with_suffix(".c")
    built = source.parent / "_build" / f"fast_solver_{'wide_' * wide}{hashlib.sha1(source.read_bytes()).hexdigest()[:12]}.so"
    if not built.exists():
        built.parent.mkdir(exist_ok=True)
        temporary = built.with_suffix(f".{os.getpid()}")
        subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", *["-DWIDE"] * wide, source, "-o", temporary], check=True)
        temporary.rename(built)  # safe when several runs start together
    return ctypes.CDLL(str(built))


def solve_many(walls, board, robots, target, n, max_moves=20, max_positions=3_000_000, threads=16, movers=None):
    """Returns (length, positions examined, actions [puzzle, MAX_PATH]) for each puzzle.

    walls [board, cell, direction]; board, target [puzzle]; robots [puzzle, robot].
    An action is robot * 4 + direction. movers=1 lets only robot 0 move. length can also be TOO_LONG or GAVE_UP."""
    walls = np.ascontiguousarray(walls, dtype=np.uint8)
    board = np.ascontiguousarray(board, dtype=np.int64)
    robots = np.ascontiguousarray(robots, dtype=np.uint8)
    target = np.ascontiguousarray(target, dtype=np.uint8)
    count, n_robots = robots.shape
    assert n <= 16 and n_robots <= 8 and max_moves < MAX_PATH and walls.shape[1:] == (n * n, 4)
    assert len(board) == len(target) == count and (count == 0 or 0 <= board.min() <= board.max() < len(walls))
    length, examined = np.empty(count, np.int32), np.empty(count, np.int32)
    path = np.zeros((count, MAX_PATH), np.uint8)
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    _library(n_robots > 4).solve_many(pointer(walls), pointer(board), pointer(robots), pointer(target), ctypes.c_int64(count),
                          n_robots, movers or n_robots, n, max_moves, max_positions, threads,
                          pointer(length), pointer(examined), pointer(path))
    return length, examined, path
