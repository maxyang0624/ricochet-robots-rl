"""Checks that the game is right before any training.  Run: python tests/test_game.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ricochet.env import MAX_MOVES, MOVE_COST, RicochetVecEnv
from ricochet.fast_solver import TOO_LONG, solve_many
from ricochet.game import DOWN, LEFT, OPPOSITE, RIGHT, UP, deltas, make_game_boards, make_walls, slide
from ricochet.puzzles import GamePool, PuzzlePool, TwoRobotPool
from ricochet.solver import UNREACHABLE, slide_table, solve
from ricochet.solver2 import grade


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


def test_batched_timeout_value_matches_sb3():
    """The batched bonus must equal what Stable-Baselines3 would add itself."""
    pool = PuzzlePool("validation", 5000, min_per_level=50)
    plain, batched = (RicochetVecEnv(pool, 64, seed=5, curriculum=False) for _ in range(2))
    value = lambda obs: obs.reshape(len(obs), -1) @ np.linspace(0, 1, 6 * 64, dtype=np.float32)
    batched.value_after_timeout = lambda obs: 0.97 * value(obs)
    assert (plain.reset() == batched.reset()).all()
    rng, seen = np.random.default_rng(6), 0
    for _ in range(80):
        actions = rng.integers(4, size=64)
        obs1, r1, d1, i1 = plain.step(actions)
        obs2, r2, d2, i2 = batched.step(actions)
        for i in np.flatnonzero(d1):
            if i1[i]["TimeLimit.truncated"]:
                r1[i] += 0.97 * value(i1[i]["terminal_observation"][None])[0]
                seen += 1
            assert not i2[i]["TimeLimit.truncated"]
        assert (obs1 == obs2).all() and (d1 == d2).all() and np.allclose(r1, r2)
    assert seen > 50


def test_look_ahead_agrees_with_solver():
    """Keeping every line must find exactly the shortest solution, and never cheat."""
    from ricochet.search import play_look_ahead
    pool = TwoRobotPool("validation", 500, min_per_level=20)
    boards, robots, target, shortest = pool.sample(np.random.default_rng(7), 60)
    used, _, routes = play_look_ahead(None, pool, boards, robots, target, 10 ** 6, np.random.default_rng(0))
    assert (used == shortest).all()
    for b, r, route, length in zip(boards, robots, routes, used):  # replay each solution
        r = r.copy()
        for action in route:
            r[action // 4] = slide(pool.walls[b:b + 1], r[None], np.array([action // 4]), np.array([action % 4]), 8)[0]
        assert r[0] == pool.target[b] and len(route) == length
    used, _, _ = play_look_ahead(None, pool, boards, robots, target, 3, np.random.default_rng(0))
    assert ((used == 0) | (used >= shortest)).all()


def test_splits_share_no_boards():
    boards = {s: {w.tobytes() for w in PuzzlePool(s, 20_000).walls} for s in ("train", "validation", "test")}
    assert not boards["train"] & boards["test"]
    assert not boards["train"] & boards["validation"]


def test_two_robot_grades_match_independent_search():
    rng = np.random.default_rng(4)
    walls, target = make_walls(rng, 150), rng.integers(64, size=150)
    both, alone = (g.cpu().numpy() for g in grade(walls, target, 8))
    lengths = []
    for b in range(150):
        for _ in range(2):
            a0, a1 = rng.choice(64, size=2, replace=False)
            path = solve(walls[b], [a0, a1], target[b], 8, max_depth=60)
            assert (UNREACHABLE if path is None else len(path)) == both[b, a0, a1]
            # Robot 0 alone: search again with robot 1 turned into walls.
            boxed = walls[b].copy()
            for d in range(4):
                boxed[a1, d] = True
                r, c = divmod(a1, 8)
                r, c = r + [-1, 1, 0, 0][d], c + [0, 0, -1, 1][d]
                if 0 <= r < 8 and 0 <= c < 8:
                    boxed[r * 8 + c, OPPOSITE[d]] = True
            path = solve(boxed, [a0], target[b], 8, max_depth=60)
            assert (UNREACHABLE if path is None else len(path)) == alone[b, a0, a1]
            lengths.append(both[b, a0, a1])
    assert len(set(lengths)) > 5  # the check covered easy and hard positions


def test_two_robot_env_with_perfect_player():
    """Playing the solver's grades downhill must win in exactly the promised moves."""
    pool = TwoRobotPool("validation", 1000, min_per_level=20)
    env = RicochetVecEnv(pool, 128, curriculum=False)
    env.reset()
    b, finished = np.arange(128), 0
    for _ in range(40):
        dist = grade(env.walls, env.target, 8)[0].cpu().numpy()
        best, actions = np.full(128, 200), np.zeros(128, dtype=int)
        for action in range(8):
            robot, direction = np.full(128, action // 4), np.full(128, action % 4)
            after = env.robots.copy()
            after[b, robot] = slide(env.walls, env.robots, robot, direction, 8)
            d = dist[b, after[:, 0], after[:, 1]].astype(int)
            best, actions = np.where(d < best, d, best), np.where(d < best, action, actions)
        shortest = env.shortest.copy()
        obs, _, done, infos = env.step(actions)
        assert obs.shape == (128, 7, 8, 8)
        assert (env.robots[:, 0] != env.robots[:, 1]).all()
        for i in np.flatnonzero(done):
            assert not infos[i]["TimeLimit.truncated"] and infos[i]["episode"]["l"] == shortest[i]
            finished += 1
    assert finished > 500


def replay(walls, robots, target, actions, n):
    """Do these actions, played by the game's own rules, end with robot 0 on the target?"""
    robots = robots.copy()
    for action in actions:
        robots[action // 4] = slide(walls[None], robots[None], np.array([action // 4]), np.array([action % 4]), n)[0]
    return robots[0] == target


def test_game_boards_follow_the_layout():
    walls, corners = make_game_boards(np.random.default_rng(8), 3000)
    for b in range(300):
        for cell, d in np.argwhere(walls[b]):  # every wall has two sides
            r, c = divmod(cell, 16)
            edge = (d == UP and r == 0) or (d == DOWN and r == 15) or (d == LEFT and c == 0) or (d == RIGHT and c == 15)
            assert edge or walls[b, cell + deltas(16)[d], OPPOSITE[d]]
    r, c = np.divmod(corners, 16)
    near = (abs(r[:, :, None] - r[:, None]) <= 1) & (abs(c[:, :, None] - c[:, None]) <= 1)
    assert (near.sum((1, 2)) == 17).all()  # each corner is near itself only
    assert (walls[np.arange(3000)[:, None], corners].sum(2) == 2).all()
    # 64 edge sides, and two sides for each of 8 middle, 8 edge and 34 corner walls
    assert (walls.sum((1, 2)) == 64 + 2 * (8 + 8 + 34)).all()


def test_fast_solver_matches_every_two_robot_grade():
    """Compare with the separate GPU solver, which works in a completely different way."""
    rng = np.random.default_rng(10)
    walls, target = make_walls(rng, 200), rng.integers(64, size=200)
    both, alone = (g.cpu().numpy().astype(int) for g in grade(walls, target, 8))
    board = np.repeat(np.arange(200), 100)
    robots = np.stack([rng.choice(64, 2, replace=False) for _ in board])
    for grades, movers in ((both, 2), (alone, 1)):
        length, _, path = solve_many(walls, board, robots, target[board], 8, max_moves=30, movers=movers)
        truth = grades[board, robots[:, 0], robots[:, 1]]
        assert (length == np.where(truth > 30, TOO_LONG, truth)).all()
        for i in rng.integers(len(board), size=500):
            assert length[i] < 0 or replay(walls[board[i]], robots[i], target[board[i]], path[i, :length[i]], 8)


def test_fast_solver_matches_independent_search():
    """Three to six robots, against the plain breadth-first search."""
    rng, lengths = np.random.default_rng(11), []
    small, (big, corners) = make_walls(rng, 60, 6, corners=4, singles=2), make_game_boards(rng, 60)
    for walls, n, robots, depth in ((small, 6, 3, 9), (small, 6, 4, 6), (big, 16, 3, 5), (big, 16, 4, 4),
                                    (small, 6, 5, 5), (small, 6, 6, 4), (big, 16, 6, 3)):
        cells = np.stack([rng.choice(n * n, robots + 1, replace=False) for _ in range(60)])
        target = corners[:, 0] if n == 16 else cells[:, -1]
        length, _, path = solve_many(walls, np.arange(60), cells[:, :-1], target, n, max_moves=depth)
        for b in range(60):
            truth = solve(walls[b], cells[b, :-1], target[b], n, max_depth=depth)
            assert length[b] == (TOO_LONG if truth is None else len(truth))
            assert truth is None or replay(walls[b], cells[b, :-1], target[b], path[b, :length[b]], n)
            lengths.append(length[b])
    assert len(set(lengths)) > 7


def test_game_pool_grades():
    """Positions taken from along a solution must have exactly the claimed length."""
    pool = GamePool("train", 3000, 4, min_per_level=20)
    levels = np.random.default_rng(12).integers(1, pool.max_level + 1, size=3000)
    board, robots, target, shortest = pool.sample_levels(np.random.default_rng(13), levels)
    assert (solve_many(pool.walls, board, robots, target, 16)[0] == shortest).all() and (shortest == levels).all()
    assert (np.sort(robots, 1)[:, 1:] != np.sort(robots, 1)[:, :-1]).all()


def test_network_landing_cells_match_slide():
    import torch

    from ricochet.env import make_obs
    from ricochet.model import landing_cells
    pool = GamePool("validation", 2000, 4)
    board, robots, target, _ = pool.sample(np.random.default_rng(14), 2000)
    obs = torch.as_tensor(make_obs(pool.walls[board], robots, target, 16))
    end = landing_cells(obs[:, :4] > 0, obs[:, 4:8].sum(1) > 0).numpy()
    for robot in range(4):
        for d in range(4):
            got = slide(pool.walls[board], robots, np.full(2000, robot), np.full(2000, d), 16)
            assert (got == end[np.arange(2000), robots[:, robot], d]).all()


def test_four_robot_look_ahead_agrees_with_solver():
    from ricochet.search import play_look_ahead
    pool = GamePool("validation", 3000, 4, min_per_level=20)
    board, robots, target, shortest = pool.sample_levels(np.random.default_rng(15), np.repeat([1, 2, 3, 4], 5))
    used, _, routes = play_look_ahead(None, pool, board, robots, target, 10 ** 6, np.random.default_rng(0))
    assert (used == shortest).all()
    assert all(replay(pool.walls[b], r, t, route, 16) for b, r, t, route in zip(board, robots, target, routes))


def test_turned_boards_keep_their_solutions():
    from ricochet.gpu_search import Boards
    pool, rng = GamePool("validation", 3000, 4, min_per_level=20), np.random.default_rng(16)
    boards = Boards(pool.walls, 16, turned=True, device="cpu")
    board, robots, target, shortest = pool.sample(rng, 1000)
    board, robots, target = boards.turn(rng, board, robots, target)
    walls = boards.walls(board).transpose(1, 2).numpy()
    assert len(set(board // boards.count)) == 8
    assert (solve_many(walls, np.arange(1000), robots, target, 16)[0] == shortest).all()


def test_gpu_search_and_its_lessons():
    """With every line kept, the search must be exact, and so must the lessons it teaches."""
    import torch

    from ricochet.env import make_obs
    from ricochet.gpu_search import GAMMA, Boards, search
    pool, rng = GamePool("validation", 3000, 4, min_per_level=20), np.random.default_rng(17)
    board, robots, target, shortest = pool.sample_levels(rng, np.repeat([1, 2, 3, 4], 5))
    boards = Boards(pool.walls, 16)
    b, r, t = (torch.as_tensor(x, device="cuda") for x in (board, robots, target))
    assert (boards.observe(b, r, t).cpu().numpy() == make_obs(pool.walls[board], robots, target, 16)).all()
    after = boards.all_moves(b, r).cpu().numpy()
    for action in range(16):
        there = robots.copy()
        there[np.arange(20), action // 4] = slide(pool.walls[board], robots, np.full(20, action // 4), np.full(20, action % 4), 16)
        assert (after[:, action] == there).all()
    pessimist = lambda obs: torch.full((len(obs), 17), -5.0, device="cuda")  # so only proven results count
    used, (_, at, _, worth) = search(pessimist, boards, b, r, t, 10 ** 6, lessons=True)
    assert (used.cpu().numpy() == shortest).all()
    value = lambda moves: GAMMA ** (moves - 1) - MOVE_COST * sum(GAMMA ** k for k in range(moves))
    for i in range(20):
        first = (at == r[i]).all(1).nonzero()[0, 0]
        assert np.isclose(worth[first].max().item(), value(shortest[i]), atol=1e-4)


if __name__ == "__main__":
    names = sys.argv[1:] or [k for k in dict(globals()) if k.startswith("test_")]
    for name in names:
        globals()[name]()
        print("ok ", name, flush=True)
