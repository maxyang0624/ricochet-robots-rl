"""Checks that the game is right before any training.  Run: python tests/test_game.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ricochet.env import MAX_MOVES, MOVE_COST, RicochetVecEnv
from ricochet.game import DOWN, LEFT, OPPOSITE, RIGHT, UP, deltas, make_walls, slide
from ricochet.puzzles import PuzzlePool
from ricochet.solver import UNREACHABLE, slide_table, solve


def test_hand_made_board():
    n = 8
    walls = np.zeros((1, 64, 4), dtype=bool)
    walls[0, :8, UP] = walls[0, 56:, DOWN] = True
    walls[0, ::8, LEFT] = walls[0, 7::8, RIGHT] = True
    walls[0, 3, RIGHT] = walls[0, 4, LEFT] = True  # wall between columns 3 and 4, top row
    go = lambda robots, i, d: slide(walls, np.array([robots]), np.array([i]), np.array([d]), n)[0]
    assert go([0], 0, RIGHT) == 3          # stopped by the wall
    assert go([7], 0, LEFT) == 4           # same wall from the other side
    assert go([0], 0, DOWN) == 56          # stopped by the edge
    assert go([0], 0, UP) == 0             # cannot move
    assert go([0, 24], 0, DOWN) == 16      # stopped by another robot
    assert go([0, 24], 1, UP) == 8         # and the other way round


def test_walls_have_two_sides():
    walls, d8 = make_walls(np.random.default_rng(0), 500), deltas(8)
    for b, cell, d in np.argwhere(walls):
        r, c = divmod(cell, 8)
        edge = (d == UP and r == 0) or (d == DOWN and r == 7) or (d == LEFT and c == 0) or (d == RIGHT and c == 7)
        assert edge or walls[b, cell + d8[d], OPPOSITE[d]]


def test_fast_table_matches_slide():
    walls = make_walls(np.random.default_rng(1), 300)
    table = slide_table(walls, 8)
    for cell in range(64):
        for d in range(4):
            got = slide(walls, np.full((300, 1), cell), np.zeros(300, int), np.full(300, d), 8)
            assert (got == table[:, cell, d]).all()


def test_distances_match_independent_search():
    pool = PuzzlePool("test", 2000)
    rng = np.random.default_rng(2)
    for b, cell in zip(rng.integers(2000, size=1500), rng.integers(64, size=1500)):
        path = solve(pool.walls[b], [cell], pool.target[b], 8, max_depth=60)
        assert (UNREACHABLE if path is None else len(path)) == pool.dist[b, cell]


def test_two_robot_solutions_work_in_the_game():
    rng, solved = np.random.default_rng(3), 0
    walls = make_walls(rng, 60)
    for b in range(60):
        cells = rng.choice(64, size=3, replace=False)
        robots, target = cells[:2].copy(), cells[2]
        path = solve(walls[b], robots, target, 8, max_depth=8)
        if path is None:
            continue
        for i, d in path:
            robots[i] = slide(walls[b:b + 1], robots[None], np.array([i]), np.array([d]), 8)[0]
        assert robots[0] == target
        solved += 1
    assert solved > 10


def test_env_with_perfect_player():
    """Playing the shortest solution must always win, in exactly that many moves."""
    pool = PuzzlePool("validation", 5000, min_per_level=50)
    env = RicochetVecEnv(pool, 256, curriculum=False)
    env.reset()
    finished = 0
    for _ in range(60):
        actions = [solve(env.walls[i], env.robots[i], env.target[i], 8, 60)[0][1] for i in range(256)]
        shortest = env.shortest.copy()
        obs, reward, done, infos = env.step(np.array(actions))
        assert obs.shape == (256, 6, 8, 8)
        for i in np.flatnonzero(done):
            assert not infos[i]["TimeLimit.truncated"] and infos[i]["episode"]["l"] == shortest[i]
            assert np.isclose(reward[i], 1 - MOVE_COST)
            final = infos[i]["terminal_observation"]
            assert final[4].argmax() == final[5].argmax()
            finished += 1
    assert finished > 1000


def test_env_time_limit():
    pool = PuzzlePool("validation", 5000, min_per_level=50)
    env = RicochetVecEnv(pool, 64, curriculum=False)
    env.reset()
    longest = 0
    for _ in range(100):
        _, _, done, infos = env.step(env.rng.integers(4, size=64))
        for i in np.flatnonzero(done):
            longest = max(longest, infos[i]["episode"]["l"])
    assert longest == MAX_MOVES


def test_splits_share_no_boards():
    boards = {s: {w.tobytes() for w in PuzzlePool(s, 20_000).walls} for s in ("train", "validation", "test")}
    assert not boards["train"] & boards["test"]
    assert not boards["train"] & boards["validation"]


if __name__ == "__main__":
    names = sys.argv[1:] or [k for k in dict(globals()) if k.startswith("test_")]
    for name in names:
        globals()[name]()
        print("ok ", name, flush=True)
