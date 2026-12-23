"""Train PPO on one-robot Ricochet Robots.  Example: python train.py --name first"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from ricochet.env import RicochetVecEnv
from ricochet.evaluate import model_policy, score
from ricochet.model import BoardCNN
from ricochet.puzzles import PuzzlePool


class Progress(BaseCallback):
    """Every few rollouts, score on validation boards and keep the best model."""

    def __init__(self, folder, every):
        super().__init__()
        self.folder, self.every, self.best, self.rollouts = folder, every, -1.0, 0
        self.pool = PuzzlePool("validation", 20_000)
        self.puzzles = self.pool.sample(np.random.default_rng(0), 4000)

    def _on_training_start(self):
        self.start = time.time()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        env = self.training_env
        self.logger.record("curriculum/level", env.level)
        self.rollouts += 1
        if self.rollouts % self.every == 0:
            self.check()

    def check(self):
        s = score(model_policy(self.model), self.pool, *self.puzzles)
        for key, value in s.items():
            self.logger.record(f"validation/{key}", value)
        if s["perfect"] > self.best:
            self.best = s["perfect"]
            self.model.save(self.folder / "best")
        seconds = time.time() - self.start
        print(f"{self.num_timesteps / 1e6:6.2f}M steps {seconds:5.0f}s | level {self.training_env.level}"
              f"/{self.training_env.pool.max_level} | unseen boards: solved {s['solved']:.1%}"
              f" perfect {s['perfect']:.1%} extra moves {s['extra_moves']:.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="results go to runs/<name>")
    p.add_argument("--steps", type=float, default=20e6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--boards", type=int, default=100_000)
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--check-every", type=int, default=20)
    args = p.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    folder = Path("runs") / args.name
    folder.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    pool = PuzzlePool("train", args.boards)
    env = RicochetVecEnv(pool, args.envs, seed=args.seed, curriculum=not args.no_curriculum)
    model = PPO(
        "MlpPolicy", env, seed=args.seed, device="cuda", tensorboard_log=str(folder),
        n_steps=32, batch_size=4096, n_epochs=4, gamma=0.97, gae_lambda=0.95,
        learning_rate=lambda left: 5e-4 * max(left, 0.05), ent_coef=0.01, clip_range=0.2,
        policy_kwargs=dict(features_extractor_class=BoardCNN, net_arch=[128], activation_fn=torch.nn.ReLU))
    progress = Progress(folder, args.check_every)
    model.learn(int(args.steps), callback=progress)
    progress.check()
    model.save(folder / "final")
