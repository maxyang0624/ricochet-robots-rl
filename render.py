"""Animate the agent next to the perfect solver on unseen boards.
Example: python render.py runs/seed0/best.zip --out solutions.gif"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from ricochet.env import MAX_MOVES
from ricochet.evaluate import make_obs, model_policy
from ricochet.game import DOWN, LEFT, RIGHT, UP, slide
from ricochet.puzzles import PuzzlePool
from ricochet.solver import solve

CELL, PAD, HEAD = 44, 16, 58
INK, GRID, WALL = "#22303c", "#dfe5ea", "#22303c"
ROBOT, TARGET = "#1f77d0", "#f2a33a"
FONT, BIG = ImageFont.load_default(13), ImageFont.load_default(16)


def draw_board(walls, position, target, n, title, subtitle):
    """position is (row, column) and may be fractional while the robot slides."""
    size = n * CELL
    img = Image.new("RGB", (size + 2 * PAD, size + HEAD + PAD), "white")
    d = ImageDraw.Draw(img)
    d.text((PAD, 10), title, INK, font=BIG)
    d.text((PAD, 32), subtitle, INK, font=FONT)
    for k in range(n + 1):
        d.line([PAD + k * CELL, HEAD, PAD + k * CELL, HEAD + size], GRID)
        d.line([PAD, HEAD + k * CELL, PAD + size, HEAD + k * CELL], GRID)
    x, y = PAD + target % n * CELL, HEAD + target // n * CELL
    d.rectangle([x + 9, y + 9, x + CELL - 9, y + CELL - 9], TARGET)
    x, y = PAD + position[1] * CELL, HEAD + position[0] * CELL
    d.ellipse([x + 7, y + 7, x + CELL - 7, y + CELL - 7], ROBOT, outline="white", width=2)
    for cell in range(n * n):
        x, y = PAD + cell % n * CELL, HEAD + cell // n * CELL
        ends = {UP: (x, y, x + CELL, y), DOWN: (x, y + CELL, x + CELL, y + CELL),
                LEFT: (x, y, x, y + CELL), RIGHT: (x + CELL, y, x + CELL, y + CELL)}
        for side, line in ends.items():
            if walls[cell, side]:
                d.line(line, WALL, 4)
    return img


def follow(walls, start, target, n, choose):
    """Cells visited, one per move, until the target or the move limit."""
    cells = [start]
    while cells[-1] != target and len(cells) <= MAX_MOVES:
        robots = np.array([[cells[-1]]])
        action = choose(len(cells) - 1, robots)
        cells.append(int(slide(walls[None], robots, np.array([0]), np.array([action]), n)[0]))
    return cells


def positions(cells, n, per_move=5, rest=2):
    """(row, column, moves made) for every frame."""
    out = [(*divmod(cells[0], n), 0)] * 6
    for i, (a, b) in enumerate(zip(cells, cells[1:]), 1):
        a, b = np.array(divmod(a, n)), np.array(divmod(b, n))
        out += [(*(a + (b - a) * t), i) for t in np.linspace(0, 1, per_move + 1)[1:]] + [(*b, i)] * rest
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--out", default="solutions.gif")
    p.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--seed", type=int, default=0, help="which random puzzles to show")
    args = p.parse_args()

    pool = PuzzlePool("test", 20_000)
    n = pool.n
    policy = model_policy(PPO.load(args.model, device="cpu"))
    boards, starts = pool.sample_levels(np.random.default_rng(args.seed), np.array(args.levels))
    frames = []
    for b, start in zip(boards, starts):
        walls, target = pool.walls[b], pool.target[b]
        path = solve(walls, [start], target, n)
        agent = follow(walls, int(start), target, n, lambda i, r: policy(
            make_obs(walls[None], r, np.array([target]), n))[0])
        perfect = follow(walls, int(start), target, n, lambda i, r: path[i][1])
        won = agent[-1] == target
        print(f"shortest {len(path)}, agent {len(agent) - 1 if won else 'failed'}")
        runs = [positions(agent, n), positions(perfect, n)]
        length = max(map(len, runs)) + 12
        for k in range(length):
            pair = []
            for name, run in zip(("Agent", "Perfect solver"), runs):
                row, col, moves = run[min(k, len(run) - 1)]
                note = "" if k < len(run) else ("  solved" if name != "Agent" or won else "  gave up")
                pair.append(draw_board(walls, (row, col), target, n, name, f"moves: {moves}{note}"))
            frame = Image.new("RGB", (pair[0].width * 2, pair[0].height), "white")
            frame.paste(pair[0], (0, 0))
            frame.paste(pair[1], (pair[0].width, 0))
            frames.append(frame.quantize(32))
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=70, loop=0)
    print("wrote", args.out, len(frames), "frames")
