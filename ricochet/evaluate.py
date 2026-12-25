"""Score a policy on puzzles it has never seen, next to random play and the perfect solver."""
import argparse

import numpy as np

from .env import MAX_MOVES, make_obs
from .game import slide
from .puzzles import make_pool


def random_policy(robots=1, seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.integers(4 * robots, size=len(obs))


def model_policy(model, deterministic=True):
    return lambda obs: model.predict(obs, deterministic=deterministic)[0]


class LookAhead:
    def __init__(self, model, width):
        self.model, self.width = model, width

    def play(self, pool, boards, robots, target):
        from .search import play_look_ahead
        return play_look_ahead(self.model, pool, boards, robots, target, self.width)[0]


def play(policy, pool, boards, robots, target):
    """Moves used on each puzzle, or 0 if it was not solved in MAX_MOVES."""
    if hasattr(policy, "play"):  # a planner that plays whole games itself
        return policy.play(pool, boards, robots, target)
    walls = pool.walls[boards]
    robots = robots.copy()
    used = np.zeros(len(boards), dtype=np.int64)
    active = np.arange(len(boards))
    for move in range(1, MAX_MOVES + 1):
        w, r, t = walls[active], robots[active], target[active]
        action = policy(make_obs(w, r, t, pool.n))
        robot, direction = np.divmod(action, 4)
        robots[active, robot] = slide(w, r, robot, direction, pool.n)
        solved = robots[active, 0] == t
        used[active[solved]] = move
        active = active[~solved]
        if not len(active):
            break
    return used


def score(policy, pool, boards, robots, target, shortest):
    used = play(policy, pool, boards, robots, target)
    solved = used > 0
    return {"solved": solved.mean(), "perfect": (used == shortest).mean(),
            "extra_moves": (used - shortest)[solved].mean() if solved.any() else float("nan")}


def report(policies, pool, count=10_000, per_level=2_000, seed=0):
    rng = np.random.default_rng(seed)
    sets = [("natural mix", *pool.sample(rng, count))]
    if pool.robots > 1:
        sets.append(("no blocker", *pool.sample(rng, count, needs_blocker=False)))
        sets.append(("needs blocker", *pool.sample(rng, count, needs_blocker=True)))
    for k in range(1, pool.max_level + 1):
        sets.append((f"{k} moves", *pool.sample_levels(rng, np.full(per_level, k))))
    print(f"{'puzzles':14}" + "".join(f"| {name:^29}" for name in policies))
    print(f"{'':14}" + "| solved  perfect  extra moves " * len(policies))
    results = {}
    for label, *puzzles in sets:
        row = f"{label:14}"
        for name, policy in policies.items():
            s = results[label, name] = score(policy, pool, *puzzles)
            row += f"| {s['solved']:6.1%}  {s['perfect']:7.1%}  {s['extra_moves']:11.2f} "
        print(row, flush=True)
    return results


if __name__ == "__main__":
    from stable_baselines3 import PPO
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", help="path to a saved model; leave out for random play only")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--robots", type=int, default=1, help="only needed without a model")
    parser.add_argument("--size", type=int, default=8, choices=[8, 16], help="only needed without a model")
    parser.add_argument("--look-ahead", type=int, default=16, help="lines of play to keep when looking ahead")
    parser.add_argument("--anywhere", type=float, default=0, help="share of boards with the target in any cell, not a corner")
    parser.add_argument("--count", type=int, default=10_000, help="puzzles in each mix; a fifth as many for each length")
    args = parser.parse_args()
    robots, size, policies = args.robots, args.size, {}
    if args.model:
        model = PPO.load(args.model, device="cuda")
        robots, size = model.action_space.n // 4, model.observation_space.shape[1]
        policies["agent (best guess)"] = model_policy(model)
        policies["agent (sampled)"] = model_policy(model, deterministic=False)
        policies[f"agent (looks ahead, {args.look_ahead})"] = LookAhead(model, args.look_ahead)
    policies = {"random": random_policy(robots), **policies}
    report(policies, make_pool(args.split, 20_000 if size == 8 else 100_000, robots, size, args.anywhere), args.count, args.count // 5)
