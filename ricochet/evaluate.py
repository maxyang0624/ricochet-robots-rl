"""Score a policy on puzzles it has never seen, next to random play and the perfect solver."""
import argparse

import numpy as np

from .env import MAX_MOVES, make_obs
from .game import slide
from .puzzles import PuzzlePool


def random_policy(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.integers(4, size=len(obs))


def model_policy(model, deterministic=True):
    return lambda obs: model.predict(obs, deterministic=deterministic)[0]


def play(policy, pool, boards, starts):
    """Moves used on each puzzle, or 0 if it was not solved in MAX_MOVES."""
    walls, target = pool.walls[boards], pool.target[boards]
    robots = starts[:, None].copy()
    used = np.zeros(len(boards), dtype=np.int64)
    active = np.arange(len(boards))
    for move in range(1, MAX_MOVES + 1):
        w, r, t = walls[active], robots[active], target[active]
        action = policy(make_obs(w, r, t, pool.n))
        robots[active, 0] = slide(w, r, np.zeros(len(active), dtype=np.int64), action, pool.n)
        solved = robots[active, 0] == t
        used[active[solved]] = move
        active = active[~solved]
        if not len(active):
            break
    return used


def score(policy, pool, boards, starts):
    used = play(policy, pool, boards, starts)
    shortest = pool.dist[boards, starts]
    solved = used > 0
    return {"solved": solved.mean(), "perfect": (used == shortest).mean(),
            "extra_moves": (used - shortest)[solved].mean() if solved.any() else float("nan")}


def report(policies, pool, count=10_000, per_level=2_000, seed=0):
    rng = np.random.default_rng(seed)
    sets = [("natural mix", *pool.sample(rng, count))]
    for k in range(1, pool.max_level + 1):
        sets.append((f"{k} moves", *pool.sample_levels(rng, np.full(per_level, k))))
    print(f"{'puzzles':12}" + "".join(f"| {name:^29}" for name in policies))
    print(f"{'':12}" + "| solved  perfect  extra moves " * len(policies))
    results = {}
    for label, boards, starts in sets:
        row = f"{label:12}"
        for name, policy in policies.items():
            s = results[label, name] = score(policy, pool, boards, starts)
            row += f"| {s['solved']:6.1%}  {s['perfect']:7.1%}  {s['extra_moves']:11.2f} "
        print(row, flush=True)
    return results


if __name__ == "__main__":
    from stable_baselines3 import PPO
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", help="path to a saved model; leave out for random play only")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    args = parser.parse_args()
    policies = {"random": random_policy()}
    if args.model:
        model = PPO.load(args.model, device="cuda")
        policies["agent (best guess)"] = model_policy(model)
        policies["agent (sampled)"] = model_policy(model, deterministic=False)
    report(policies, PuzzlePool(args.split, 20_000))
