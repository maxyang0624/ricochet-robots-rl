"""Ways to play better with an agent that is already trained.

play_no_repeat: follow the agent, but never return to a position already visited.
play_look_ahead: imagine several lines of play at once, and keep the ones the agent's
own value network likes best. It uses the game rules, but never the perfect solver.
"""
import numpy as np
import torch

from .env import MAX_MOVES, make_obs
from .game import slide


def _code(robots, cells):
    code = np.zeros(len(robots), dtype=np.int64)
    for i in range(robots.shape[1]):
        code = code * cells + robots[:, i]
    return code


def _all_moves(walls, robots, n):
    """Positions after each possible action: [position * action, robot]."""
    actions = 4 * robots.shape[1]
    after = np.repeat(robots, actions, 0)
    robot, direction = np.divmod(np.tile(np.arange(actions), len(robots)), 4)
    after[np.arange(len(after)), robot] = slide(np.repeat(walls, actions, 0), after, robot, direction, n)
    return after


@torch.no_grad()
def _network(model, walls, robots, target, n, value):
    out = []
    for i in range(0, len(robots), 16384):
        obs = torch.as_tensor(make_obs(walls[i:i + 16384], robots[i:i + 16384], target[i:i + 16384], n), device=model.device)
        out.append(model.policy.predict_values(obs)[:, 0] if value else model.policy.get_distribution(obs).distribution.probs)
    return torch.cat(out).float().cpu().numpy()


def play_no_repeat(model, pool, boards, robots):
    """Moves used on each puzzle, or 0 if not solved in MAX_MOVES."""
    n, cells, count = pool.n, pool.n ** 2, len(boards)
    walls, target, robots = pool.walls[boards], pool.target[boards], robots.copy()
    seen = np.zeros((count, cells ** robots.shape[1]), dtype=bool)
    used, active = np.zeros(count, dtype=np.int64), np.arange(count)
    for move in range(1, MAX_MOVES + 1):
        r = robots[active]
        seen[active, _code(r, cells)] = True
        after = _all_moves(walls[active], r, n)
        actions = len(after) // len(active)
        old = seen[np.repeat(active, actions), _code(after, cells)].reshape(-1, actions)
        chance = _network(model, walls[active], r, target[active], n, value=False)
        action = (chance - 10.0 * old).argmax(1)  # an old position only if there is nothing new
        robots[active] = after.reshape(len(active), actions, -1)[np.arange(len(active)), action]
        solved = robots[active, 0] == target[active]
        used[active[solved]] = move
        active = active[~solved]
        if not len(active):
            break
    return used


def play_look_ahead(model, pool, boards, robots, width, rng=None):
    """Keep the `width` most promising lines per puzzle. Returns (moves used or 0,
    positions examined, actions of the solution found). With rng, lines are kept at random: a check that the
    agent's judgement matters, not just the amount of searching."""
    n, cells, count = pool.n, pool.n ** 2, len(boards)
    walls, target = pool.walls[boards], pool.target[boards]
    seen = np.zeros((count, cells ** robots.shape[1]), dtype=bool)
    seen[np.arange(count), _code(robots, cells)] = True
    used, examined = np.zeros(count, dtype=np.int64), np.zeros(count, dtype=np.int64)
    owner, line = np.arange(count), robots.copy()
    history, routes = np.zeros((count, 0), dtype=np.int64), [None] * count
    for move in range(1, MAX_MOVES + 1):
        after = _all_moves(walls[owner], line, n)
        actions = len(after) // len(line)
        owner = np.repeat(owner, actions)
        history = np.column_stack([np.repeat(history, actions, 0), np.tile(np.arange(actions), len(line))])
        _, keep = np.unique(owner * seen.shape[1] + _code(after, cells), return_index=True)
        keep = keep[~seen[owner[keep], _code(after[keep], cells)]]
        owner, line, history = owner[keep], after[keep], history[keep]
        seen[owner, _code(line, cells)] = True
        examined += np.bincount(owner, minlength=count)
        for i in np.flatnonzero(line[:, 0] == target[owner]):
            used[owner[i]], routes[owner[i]] = move, history[i]
        going = used[owner] == 0
        owner, line, history = owner[going], line[going], history[going]
        if not len(owner):
            break
        worth = rng.random(len(owner)) if rng else _network(model, walls[owner], line, target[owner], n, value=True)
        order = np.lexsort((-worth, owner))
        owner, line, history = owner[order], line[order], history[order]
        first = np.searchsorted(owner, owner)
        best = np.arange(len(owner)) - first < width
        owner, line, history = owner[best], line[best], history[best]
    return used, examined, routes
