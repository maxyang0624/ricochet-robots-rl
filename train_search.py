"""Improve a trained agent with its own look-ahead, the main idea behind AlphaZero.
Example: python train_search.py --name better --resume runs/four/best.zip

1. Look ahead on practice puzzles with the current network.
2. Teach the network what the search found: the best move and the worth of each position.
3. Repeat. A better network makes a better search, which gives better lessons.

The perfect solver is only used to pick puzzles of a wanted length, as in train.py."""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter

from ricochet.gpu_search import Boards, evaluate, search
from ricochet.puzzles import make_pool

ONE_MOVE = 0.05  # about how much one extra move changes the value


def to_gpu(*arrays):
    return [torch.as_tensor(a, device="cuda", dtype=torch.long) for a in arrays]


class Exam:
    """Look-ahead results on validation boards."""

    def __init__(self, robots, size, levels=(8, 10, 12, 14), count=500, anywhere=0.0):
        self.sets = {}
        for share in sorted({0.0, float(anywhere > 0)}):  # corners, then targets anywhere if those are practised
            pool, rng = make_pool("validation", 100_000, robots, size, share), np.random.default_rng(0)
            sets = {"mix": pool.sample(rng, 2 * count)}
            sets.update({str(k): pool.sample_levels(rng, np.full(count, k)) for k in levels if k <= pool.max_level})
            boards = Boards(pool.walls, size)
            self.sets.update({"any " * (share > 0) + name: (boards, puzzles) for name, puzzles in sets.items()})

    def take(self, net, width=16):
        out = {}
        for name, (boards, puzzles) in self.sets.items():
            board, robots, target, shortest = to_gpu(*puzzles)
            used, _ = search(net, boards, board, robots, target, width)
            guess = evaluate(net, boards, board, robots, target)
            out[name] = ((used > 0).float().mean().item(), (used == shortest).float().mean().item(), guess.mean().item())
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="results go to runs/<name>")
    p.add_argument("--resume", required=True, help="the trained agent to improve")
    p.add_argument("--positions", type=float, default=50e6, help="positions to learn from, counting repeats")
    p.add_argument("--repeats", type=float, default=2, help="how often each position is used, on average")
    p.add_argument("--width", type=int, default=16, help="lines of play kept while looking ahead")
    p.add_argument("--random-lines", type=int, default=2, help="how many of those are kept by chance")
    p.add_argument("--puzzles", type=int, default=1024, help="puzzles searched in each round")
    p.add_argument("--boards", type=int, default=600_000)
    p.add_argument("--anywhere", type=float, default=0, help="share of boards with the target in any cell, not a corner")
    p.add_argument("--memory", type=int, default=1_000_000, help="positions remembered from earlier rounds")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--sharpness", type=float, default=0.02, help="lower makes the lessons favour the best move more")
    p.add_argument("--check-every", type=float, default=2.5e6, help="positions between exams")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    folder = Path("runs") / args.name
    folder.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    log = SummaryWriter(folder)
    model = PPO.load(args.resume, device="cuda")
    student = model.policy.features_extractor  # outputs a score per action, then the value
    robots, size = model.action_space.n // 4, model.observation_space.shape[1]
    # The searches use a slow-moving average of the student, which keeps the lessons steady.
    teacher = copy.deepcopy(student).requires_grad_(False)
    pairs = list(teacher.parameters()), list(student.parameters())
    pool, rng = make_pool("train", args.boards, robots, size, args.anywhere), np.random.default_rng(args.seed)
    boards, exam = Boards(pool.walls, size, turned=True), Exam(robots, size, anywhere=args.anywhere)
    # Favour long puzzles, but not lengths with so few puzzles that they would be memorised.
    lengths = np.arange(1, pool.max_level + 1)
    chance = lengths * np.minimum(1, [len(pool.by_level[k]) * 8 / 50_000 for k in lengths])
    chance = chance / chance.sum()

    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr, fused=True)
    student.compile(dynamic=False)
    teacher.compile(dynamic=False)
    memory, filled, spot = None, 0, 0
    learned, owed, best, next_check, start = 0, 0.0, -1.0, 0.0, time.time()
    solved_recent = []

    def check():
        global best
        results = exam.take(teacher)
        for name, (solved, perfect, value) in results.items():
            log.add_scalar(f"look_ahead_solved/{name}", solved, learned)
            log.add_scalar(f"look_ahead_perfect/{name}", perfect, learned)
            log.add_scalar(f"value/{name}", value, learned)
        total = sum(perfect for _, perfect, _ in results.values())
        if total > best:
            best = total
            keep = copy.deepcopy({k: v for k, v in student.state_dict().items()})
            student.load_state_dict(teacher.state_dict())
            model.save(folder / "best")
            student.load_state_dict(keep)
        print(f"{learned / 1e6:6.2f}M positions {time.time() - start:5.0f}s | look ahead 16, solved/perfect: "
              + "  ".join(f"{k} {s:.1%}/{q:.1%}" for k, (s, q, _) in results.items())
              + f" | practice solved {np.mean(solved_recent[-50:] or [0]):.1%}", flush=True)

    while learned < args.positions:
        if learned >= next_check:
            check()
            next_check += args.check_every
        levels = rng.choice(lengths, size=args.puzzles, p=chance)
        board, robot, target, _ = pool.sample_levels(rng, levels)
        puzzles = to_gpu(*boards.turn(rng, board, robot, target))
        used, lessons = search(teacher, boards, *puzzles, args.width, args.random_lines, lessons=True)
        solved_recent.append((used > 0).float().mean().item())
        if memory is None:
            memory = [torch.empty((args.memory, *x.shape[1:]), dtype=x.dtype, device="cuda") for x in lessons]
        count = len(lessons[0])
        where = (spot + torch.arange(count, device="cuda")) % args.memory
        for store, x in zip(memory, lessons):
            store[where] = x
        spot, filled = (spot + count) % args.memory, min(args.memory, filled + count)

        owed += count * args.repeats / args.batch
        sums = torch.zeros(2, device="cuda")
        batches = int(owed)
        for _ in range(batches):
            pick = torch.randint(filled, (args.batch,), device="cuda")
            b, r, t, worth = (x[pick] for x in memory)
            out = student(boards.observe(b, r, t))
            policy_loss = -(F.softmax(worth / args.sharpness, 1) * F.log_softmax(out[:, :-1], 1)).sum(1).mean()
            value_loss = F.smooth_l1_loss(out[:, -1] / ONE_MOVE, worth.amax(1) / ONE_MOVE)
            optimizer.zero_grad()
            (policy_loss + value_loss).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * max(0.03, 1 - learned / args.positions)
            optimizer.step()
            torch._foreach_lerp_(*pairs, 0.002)
            sums += torch.stack([policy_loss.detach(), value_loss.detach()])
            learned += args.batch
        owed -= batches
        if batches:
            for name, x in zip(("policy", "value"), (sums / batches).tolist()):
                log.add_scalar(f"loss/{name}", x, learned)
    check()
    student.load_state_dict(teacher.state_dict())
    model.save(folder / "final")
