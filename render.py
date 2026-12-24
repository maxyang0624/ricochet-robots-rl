"""Animate the agent next to the perfect solver on unseen boards.
Example: python render.py runs/seed0/best.zip --out solutions.gif"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from ricochet.env import MAX_MOVES
from ricochet.evaluate import make_obs, model_policy
from ricochet.game import DOWN, LEFT, RIGHT, UP, slide
from ricochet.puzzles import make_pool
from ricochet.search import play_look_ahead
from ricochet.fast_solver import solve_many

CELL, PAD, HEAD = 44, 16, 58  # CELL is made smaller for bigger boards
INK, GRID, WALL = "#22303c", "#dfe5ea", "#22303c"
ROBOTS, TARGET = ["#1f77d0", "#8a949e", "#3f9b5f", "#c0504d"], "#f2a33a"  # the blue robot must reach the target
FONT, BIG = ImageFont.load_default(13), ImageFont.load_default(16)


def draw_board(walls, robots, target, n, title, subtitle):
    """robots is a list of (row, column), which may be fractional while one slides."""
    size = n * CELL
    img = Image.new("RGB", (size + 2 * PAD, size + HEAD + PAD), "white")
    d = ImageDraw.Draw(img)
    d.text((PAD, 10), title, INK, font=BIG)
    d.text((PAD, 32), subtitle, INK, font=FONT)
    for k in range(n + 1):
        d.line([PAD + k * CELL, HEAD, PAD + k * CELL, HEAD + size], GRID)
        d.line([PAD, HEAD + k * CELL, PAD + size, HEAD + k * CELL], GRID)
    x, y = PAD + target % n * CELL, HEAD + target // n * CELL
    gap = CELL // 5
    d.rectangle([x + gap, y + gap, x + CELL - gap, y + CELL - gap], TARGET)
    gap = CELL // 6
    for (row, col), color in list(zip(robots, ROBOTS))[::-1]:
        x, y = PAD + col * CELL, HEAD + row * CELL
        d.ellipse([x + gap, y + gap, x + CELL - gap, y + CELL - gap], color, outline="white", width=2)
    for cell in range(n * n):
        x, y = PAD + cell % n * CELL, HEAD + cell // n * CELL
        ends = {UP: (x, y, x + CELL, y), DOWN: (x, y + CELL, x + CELL, y + CELL),
                LEFT: (x, y, x, y + CELL), RIGHT: (x + CELL, y, x + CELL, y + CELL)}
        for side, line in ends.items():
            if walls[cell, side]:
                d.line(line, WALL, 4)
    return img


def follow(walls, start, target, n, choose):
    """Robot cells after every move, until the target or the move limit."""
    states = [np.array(start)]
    while states[-1][0] != target and len(states) <= MAX_MOVES:
        robot, direction = divmod(int(choose(len(states) - 1, states[-1][None])), 4)
        after = states[-1].copy()
        after[robot] = slide(walls[None], after[None], np.array([robot]), np.array([direction]), n)[0]
        states.append(after)
    return states


def positions(states, n, per_move=5, rest=2):
    """([(row, column) of each robot], moves made) for every frame."""
    points = [np.stack(np.divmod(s, n), 1).astype(float) for s in states]
    out = [(points[0], 0)] * 6
    for i, (a, b) in enumerate(zip(points, points[1:]), 1):
        out += [(a + (b - a) * t, i) for t in np.linspace(0, 1, per_move + 1)[1:]] + [(b, i)] * rest
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--out", default="solutions.gif")
    p.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--seed", type=int, default=0, help="which random puzzles to show")
    p.add_argument("--look-ahead", type=int, default=0, help="lines of play to keep; 0 plays the best guess")
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    policy = model_policy(model)
    n = model.observation_space.shape[1]
    CELL = 352 // n
    pool = make_pool("test", 20_000, model.action_space.n // 4, n)
    boards, starts, targets, _ = pool.sample_levels(np.random.default_rng(args.seed), np.array(args.levels))
    frames = []
    agent_name = f"Agent, looking ahead ({args.look_ahead} lines)" if args.look_ahead else "Agent"
    routes = [None] * len(boards)
    if args.look_ahead:
        routes = play_look_ahead(model, pool, boards, starts, targets, args.look_ahead)[2]
    for b, start, target, route in zip(boards, starts, targets, routes):
        walls = pool.walls[b]
        length, _, path = solve_many(walls[None], [0], start[None], [target], n)
        path = path[0, :length[0]]
        agent = follow(walls, start, target, n, lambda i, r: route[i] if route is not None else policy(
            make_obs(walls[None], r, np.array([target]), n))[0])
        perfect = follow(walls, start, target, n, lambda i, r: path[i])
        won = agent[-1][0] == target
        print(f"shortest {len(path)}, agent {len(agent) - 1 if won else 'failed'}")
        runs = [positions(agent, n), positions(perfect, n)]
        length = max(map(len, runs)) + 12
        for k in range(length):
            pair = []
            for name, run in zip((agent_name, "Perfect solver"), runs):
                robots, moves = run[min(k, len(run) - 1)]
                note = "" if k < len(run) else ("  solved" if name != agent_name or won else "  gave up")
                pair.append(draw_board(walls, robots, target, n, name, f"moves: {moves}{note}"))
            frame = Image.new("RGB", (pair[0].width * 2, pair[0].height), "white")
            frame.paste(pair[0], (0, 0))
            frame.paste(pair[1], (pair[0].width, 0))
            frames.append(frame.quantize(32))
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=70, loop=0)
    print("wrote", args.out, len(frames), "frames")
