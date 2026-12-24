"""Two networks.

BoardCNN: a small residual CNN. It keeps the grid at full size, and is deep enough for
every cell to see the whole 8x8 board, because slides cross the whole board.

SlidePolicy: made for bigger boards. It knows where a slide from each cell would end, so
one layer can pass information along a whole slide instead of one cell at a time. Each
move is judged from the cell where the robot would land. It has no layer tied to the
board size or the number of robots.
"""
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return torch.relu(x + self.net(x))


class BoardCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256, channels=64, blocks=4):
        super().__init__(observation_space, features_dim)
        c, h, w = observation_space.shape
        self.net = nn.Sequential(
            nn.Conv2d(c, channels, 3, padding=1), nn.ReLU(),
            *[Block(channels) for _ in range(blocks)],
            nn.Flatten(), nn.Linear(channels * h * w, features_dim),
            nn.LayerNorm(features_dim), nn.ReLU())  # without the norm, features can blow up and learning stops

    def forward(self, obs):
        # Half precision on the GPU makes training about twice as fast.
        with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
            features = self.net(obs)
        return features.float()


def landing_cells(walls, robots):
    """end[board, cell, direction]: where a slide from each cell ends, with the robots
    in the way. walls [board, 4, n, n] and robots [board, n, n] are bool."""
    count, _, n, _ = walls.shape
    cells = torch.arange(n * n, device=walls.device)
    step = torch.tensor([-n, n, -1, 1], device=walls.device)
    beyond = cells[:, None] + step  # wrong at the edges, but there is always a wall there
    stop = walls.flatten(2).transpose(1, 2) | robots.flatten(1)[:, beyond.clamp(0, n * n - 1)]
    end = torch.where(stop, cells[:, None], beyond)
    reach = 1
    while reach < n:  # each round doubles the distance covered
        end = end.gather(1, end)
        reach *= 2
    return end


class SlideBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.near = nn.Conv2d(ch, ch, 3, padding=1)
        self.far = nn.Linear(4 * ch, ch)
        self.out = nn.Linear(ch, ch)
        self.norm = nn.LayerNorm(ch)

    def forward(self, x, end):
        """x [board, cell, channel]; end: landing cells, numbered across the whole batch."""
        b, cells, ch = x.shape
        n = int(cells ** 0.5)
        y = self.norm(x)
        near = self.near(y.transpose(1, 2).reshape(b, ch, n, n)).flatten(2).transpose(1, 2)
        far = self.far(y.reshape(-1, ch).index_select(0, end).view(b, cells, 4 * ch))
        return x + self.out(torch.relu(near + far))


class SlideNet(BaseFeaturesExtractor):
    """Outputs one score per action, then the value of the position."""

    def __init__(self, observation_space, channels=64, blocks=6):
        self.robots = observation_space.shape[0] - 5
        super().__init__(observation_space, 4 * self.robots + 1)
        self.first = nn.Conv2d(7, channels, 3, padding=1)
        self.blocks = nn.ModuleList([SlideBlock(channels) for _ in range(blocks)])
        self.norm = nn.LayerNorm(channels)
        self.score = nn.Sequential(nn.Linear(5 * channels, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(4 * channels, 128), nn.ReLU(), nn.Linear(128, 1))
        nn.init.zeros_(self.score[-1].weight)  # start by trying every move equally often
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, obs):
        with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
            b, r, n = len(obs), self.robots, obs.shape[-1]
            walls, robots, target = obs[:, :4], obs[:, 4:4 + r], obs[:, 4 + r:]
            end = landing_cells(walls > 0, robots.sum(1) > 0)
            offset = torch.arange(b, device=obs.device)[:, None, None] * n * n
            flat_end = (end + offset).view(-1)
            blockers = robots[:, 1:].sum(1, keepdim=True)  # which blocker is which does not matter
            x = self.first(torch.cat([walls, robots[:, :1], blockers, target], 1)).flatten(2).transpose(1, 2)
            for block in self.blocks:
                x = block(x, flat_end)
            x = torch.relu(self.norm(x))
            at = robots.flatten(2).argmax(2)  # [board, robot]
            goal = target.flatten(1).argmax(1)
            rows = torch.arange(b, device=obs.device)
            whole, x_goal, x_at = x.mean(1), x[rows, goal], x[rows[:, None], at]
            land = x[rows[:, None, None], end[rows[:, None], at]]  # [board, robot, direction, channel]
            wide = lambda v: v[:, None, None].expand_as(land)
            score = self.score(torch.cat([land, x_at[:, :, None].expand_as(land), wide(x_at[:, 0]), wide(x_goal), wide(whole)], 3))
            best_land = land.flatten(1, 2).amax(1)
            value = self.value(torch.cat([x_at[:, 0], x_goal, whole, best_land], 1))
        return torch.cat([score.reshape(b, 4 * r), value], 1).float()


class Part(nn.Module):
    """Passes on some of the columns."""

    def __init__(self, first, last):
        super().__init__()
        self.first, self.last = first, last

    def forward(self, x):
        return x[:, self.first:self.last]


class SlidePolicy(ActorCriticPolicy):
    """Fits SlideNet into Stable-Baselines3, which expects a policy and a value layer."""

    def __init__(self, *args, channels=64, blocks=6, **kwargs):
        kwargs.update(net_arch=[], ortho_init=False, features_extractor_class=SlideNet,
                      features_extractor_kwargs=dict(channels=channels, blocks=blocks))
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        actions = self.action_space.n
        self.action_net, self.value_net = Part(0, actions), Part(actions, actions + 1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
