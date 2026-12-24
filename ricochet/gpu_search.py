"""Look-ahead on the GPU, for thousands of puzzles at once. It plays like
search.play_look_ahead, and can also turn each search into lessons for the network."""
import numpy as np
import torch

from .env import MAX_MOVES, MOVE_COST
from .model import landing_cells

GAMMA = 0.97  # the same as in train.py
NEVER = -1e9


def symmetries(n):
    """The 8 ways to turn or mirror a board: (new cell of each cell, new direction of each direction)."""
    row, col = np.divmod(np.arange(n * n), n)
    out = []
    for mirror in (False, True):
        for turns in range(4):
            r, c = row, (n - 1 - col if mirror else col)
            d = np.array([0, 1, 3, 2] if mirror else [0, 1, 2, 3])  # up, down, left, right
            for _ in range(turns):  # a quarter turn clockwise
                r, c = c, n - 1 - r
                d = np.array([3, 2, 0, 1])[d]
            out.append((r * n + c, d))
    return out


class Boards:
    """All boards of a pool on the GPU, one byte per cell. A board number b with
    symmetry s is stored as s * count + b."""

    def __init__(self, walls, n, turned=False, device="cuda"):
        self.n, self.count, self.device = n, len(walls), device
        self.cells = [cells for cells, _ in symmetries(n)]
        versions = []
        for cells, directions in symmetries(n)[:8 if turned else 1]:
            packed = np.zeros(walls.shape[:2], dtype=np.uint8)
            for d in range(4):
                packed[:, cells] |= walls[:, :, d].astype(np.uint8) << np.uint8(directions[d])
            versions.append(torch.as_tensor(packed, device=device))
        self.packed = torch.cat(versions)

    def turn(self, rng, board, robots, target):
        """Turn or mirror each puzzle at random; its solution length stays the same."""
        s, cells = rng.integers(8, size=len(board)), np.stack(self.cells)
        return s * self.count + board, cells[s[:, None], robots], cells[s, target]

    def walls(self, board):
        """[position, direction, cell] as bool."""
        bits = torch.tensor([1, 2, 4, 8], dtype=torch.uint8, device=self.device)
        return (self.packed[board][:, None] & bits[None, :, None]) > 0

    def observe(self, board, robots, target):
        """The same picture as env.make_obs."""
        b, r = robots.shape
        obs = torch.zeros(b, 5 + r, self.n ** 2, device=self.device)
        obs[:, :4] = self.walls(board)
        obs[:, 4:].scatter_(2, torch.column_stack([robots, target]).long()[:, :, None], 1.0)
        return obs.view(b, 5 + r, self.n, self.n)

    def all_moves(self, board, robots):
        """Positions after each action: [position, action, robot]."""
        b, r = robots.shape
        there = torch.zeros(b, self.n ** 2, dtype=torch.bool, device=self.device).scatter_(1, robots, True)
        end = landing_cells(self.walls(board).view(b, 4, self.n, self.n), there.view(b, self.n, self.n))
        land = end.gather(1, robots[:, :, None].expand(b, r, 4))  # [position, robot, direction]
        after = robots[:, None].repeat(1, 4 * r, 1)
        action = torch.arange(4 * r, device=self.device)
        after[:, action, action // 4] = land.reshape(b, 4 * r)
        return after


@torch.no_grad()
def evaluate(net, boards, board, robots, target, chunk=16384):
    """The network's value of each position. Batches are padded to one size, so that a
    compiled network is only compiled once."""
    out = []
    for i in range(0, len(board), chunk):
        obs = boards.observe(board[i:i + chunk], robots[i:i + chunk], target[i:i + chunk])
        if len(obs) < chunk:
            obs = torch.cat([obs, obs[:1].expand(chunk - len(obs), -1, -1, -1)])
        out.append(net(obs)[:len(board) - i, -1])
    return torch.cat(out) if out else torch.zeros(0, device=board.device)


def _best(owner, worth, keep):
    """Mark the `keep` highest `worth` for each owner."""
    order = torch.argsort(worth, descending=True, stable=True)
    order = order[torch.argsort(owner[order], stable=True)]
    grouped = owner[order]
    rank = torch.arange(len(order), device=owner.device) - torch.searchsorted(grouped, grouped)
    mark = torch.zeros(len(order), dtype=torch.bool, device=owner.device)
    mark[order[rank < keep]] = True
    return mark


@torch.no_grad()
def search(net, boards, board, robots, target, width, random_lines=0, lessons=False):
    """Look ahead on every puzzle. Returns (moves used or 0, lessons or None).

    random_lines: how many of the `width` lines are kept by chance, to find good
    positions that the network underrates.

    Lessons are (board, robots, target, worth of every action) for each position that
    was explored. An action is worth its reward plus what the network expects next, or
    the true result when the search found a solution that way, whichever is higher."""
    count, r = robots.shape
    n2, dev = boards.n ** 2, robots.device
    scale = n2 ** torch.arange(r - 1, -1, -1, device=dev)
    key = lambda owner, x: owner * n2 ** r + (torch.cat([x[:, :1], x[:, 1:].sort(1)[0]], 1) * scale).sum(1)
    owner, line = torch.arange(count, device=dev), robots
    seen, used, levels = key(owner, line), torch.zeros(count, dtype=torch.long, device=dev), []
    for move in range(1, MAX_MOVES + 1):
        after = boards.all_moves(board[owner], line).flatten(0, 1)
        actions = 4 * r
        after_owner = owner.repeat_interleave(actions)
        keys, which = torch.unique(key(after_owner, after), return_inverse=True)
        one = torch.empty_like(keys).scatter_(0, which, torch.arange(len(which), device=dev))
        new_owner, new = after_owner[one], after[one]
        goal = new[:, 0] == target[new_owner]
        fresh = seen[torch.searchsorted(seen, keys).clamp(max=len(seen) - 1)] != keys
        used[new_owner[goal]] = move
        going = fresh & (used[new_owner] == 0)
        ask = ~goal if lessons else going
        worth = torch.full((len(keys),), NEVER, device=dev)
        asked = ask.nonzero()[:, 0]
        worth[asked] = evaluate(net, boards, board[new_owner[asked]], new[asked], target[new_owner[asked]])
        choice = going.nonzero()[:, 0]
        keep = _best(new_owner[choice], worth[choice], width - random_lines)
        if random_lines:
            chance = torch.rand(len(choice), device=dev) - 10.0 * keep
            keep |= _best(new_owner[choice], chance, random_lines) & ~keep
        choice = choice[keep]
        if lessons:
            levels.append((owner, line, which.view(-1, actions), worth, goal, choice))
        seen = torch.cat([seen, keys[fresh]]).sort()[0]
        owner, line = new_owner[choice], new[choice]
        if not len(owner):
            break
    if not lessons:
        return used, None
    out, proven = [], None  # proven: the best result actually reached from each line
    for owner, line, which, worth, goal, choice in reversed(levels):
        sure = torch.full_like(worth, NEVER)
        if proven is not None:
            sure[choice] = proven
        value = torch.where(goal, 0.0, torch.maximum(worth, sure))
        sure = torch.where(goal, 0.0, sure)
        reward = goal.float() - MOVE_COST
        out.append((board[owner], line, target[owner], (reward + GAMMA * value)[which]))
        proven = (reward + GAMMA * sure)[which].amax(1)
        proven = torch.where(proven < -100, NEVER, proven)
    return used, tuple(torch.cat(x) for x in zip(*out))
