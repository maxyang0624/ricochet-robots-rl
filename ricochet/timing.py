"""How long does each player take per puzzle?  Example: python -m ricochet.timing runs/four/best

Run it on an otherwise idle machine. "One at a time" is what you would feel when playing:
the solver uses one CPU core, the agent uses the GPU. "In bulk" gives each its best case:
the solver uses many cores, the agent plays thousands of puzzles side by side."""
import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from .evaluate import LookAhead, model_policy, play
from .fast_solver import solve_many
from .puzzles import make_pool


def one_at_a_time(run, puzzles):
    """Milliseconds for each puzzle, after a warm-up."""
    times = []
    for i in [0] * 10 + list(range(len(puzzles[0]))):
        start = time.perf_counter()
        run(*(p[i:i + 1] for p in puzzles))
        times.append(1000 * (time.perf_counter() - start))
    return np.array(times[10:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--look-ahead", type=int, default=16)
    parser.add_argument("--levels", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--count", type=int, default=100, help="puzzles played one at a time, for each row")
    parser.add_argument("--bulk", type=int, default=4000)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    model = PPO.load(args.model, device="cuda")
    robots, size = model.action_space.n // 4, model.observation_space.shape[1]
    pool = make_pool("test", 20_000 if size == 8 else 100_000, robots, size)
    players = {
        "perfect solver": lambda b, r, t, threads=1: solve_many(pool.walls[b], np.arange(len(b)), r, t, size, threads=threads),
        "agent, best guess": lambda b, r, t: play(model_policy(model), pool, b, r, t),
        f"agent, looks ahead {args.look_ahead}": lambda b, r, t: play(LookAhead(model, args.look_ahead), pool, b, r, t)}
    print(f"{size}x{size}, {robots} robots. Milliseconds per puzzle.")
    print(f"{'puzzles':12}{'player':24}{'typical':>9}{'average':>9}{'slowest 1%':>12}{'in bulk':>10}")
    rng = np.random.default_rng(0)
    for level in [None] + [k for k in args.levels if k <= pool.max_level]:
        draw = lambda count: (pool.sample(rng, count) if level is None else pool.sample_levels(rng, np.full(count, level)))[:3]
        few, many = draw(args.count), draw(args.bulk)
        for name, run in players.items():
            ms = one_at_a_time(run, few)
            start = time.perf_counter()
            run(*many, **({"threads": args.threads} if name == "perfect solver" else {}))
            torch.cuda.synchronize()
            bulk = 1000 * (time.perf_counter() - start) / args.bulk
            print(f"{'mix' if level is None else f'{level} moves':12}{name:24}{np.median(ms):9.2f}{ms.mean():9.2f}"
                  f"{np.percentile(ms, 99):12.2f}{bulk:10.3f}", flush=True)
