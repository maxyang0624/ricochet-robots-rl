"""A small residual CNN. It keeps the 8x8 grid at full size, and is deep enough
for every cell to see the whole board, because slides cross the whole board."""
import torch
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
