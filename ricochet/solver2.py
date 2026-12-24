"""Perfect two-robot solver that grades every position of many boards on the GPU.

A position is (a, b): robot 0 on cell a, robot 1 on cell b. Robot 0 must reach the
target; robot 1 can be moved to act as a blocker.
"""
import torch

from .game import deltas
from .solver import UNREACHABLE, slide_table


def _ahead(n, device):
    """steps[a, b, d]: how far b lies straight ahead of a in direction d (large if it does not)."""
    cells = torch.arange(n * n, device=device)
    row, col = cells // n, cells % n
    dr, dc = row[None] - row[:, None], col[None] - col[:, None]
    far = torch.full((n * n, n * n), 10 * n, device=device)
    return torch.stack([
        torch.where((dc == 0) & (dr < 0), -dr, far), torch.where((dc == 0) & (dr > 0), dr, far),
        torch.where((dr == 0) & (dc < 0), -dc, far), torch.where((dr == 0) & (dc > 0), dc, far)], 2)


@torch.no_grad()
def grade(walls, target, n, device="cuda"):
    """Fewest moves from every position, as two arrays [board, a, b]:
    using both robots, and moving robot 0 only."""
    count, cells = len(walls), n * n
    step = torch.as_tensor(deltas(n), device=device)
    here = torch.arange(cells, device=device)
    solo = torch.as_tensor(slide_table(walls, n), device=device)
    reach = (solo - here[None, :, None]) // step  # cells travelled with no other robot
    travel = torch.minimum(reach[:, :, None], _ahead(n, device)[None] - 1)  # [board, a, b, d]
    dest = here[None, :, None, None] + step * travel
    move0 = dest * cells + here[None, None, :, None]  # position after robot 0 moves
    move1 = here[None, :, None, None] * cells + dest.transpose(1, 2)  # after robot 1 moves
    results = []
    for moves in (torch.cat([move0, move1], 3), move0):
        moves = moves.reshape(count, -1)
        dist = torch.full((count, cells, cells), UNREACHABLE, dtype=torch.uint8, device=device)
        dist[torch.arange(count, device=device), torch.as_tensor(target, device=device)] = 0
        same = torch.eye(cells, dtype=torch.bool, device=device)
        dist[:, same] = UNREACHABLE  # two robots cannot share a cell
        dist = dist.reshape(count, -1)
        while True:
            best = dist.gather(1, moves).reshape(count, cells * cells, -1).amin(2) + 1
            new = torch.minimum(dist, best)
            new.reshape(count, cells, cells)[:, same] = UNREACHABLE
            if torch.equal(new, dist):
                break
            dist = new
        results.append(dist.reshape(count, cells, cells))
    return results
