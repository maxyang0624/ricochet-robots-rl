"""Train PPO on Ricochet Robots.  Example: python train.py --name first --robots 2"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from ricochet.env import RicochetVecEnv
from ricochet.evaluate import model_policy, score
from ricochet.model import BoardCNN, SlidePolicy
from ricochet.puzzles import make_pool


class Progress(BaseCallback):
    """Every few rollouts, score on validation boards and keep the best model."""

    def __init__(self, folder, every, robots, size):
        super().__init__()
        self.folder, self.every, self.best, self.rollouts = folder, every, -1.0, 0
        self.pool = make_pool("validation", 20_000, robots, size)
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
        with torch.compiler.set_stance("force_eager"):  # batch sizes vary here; compiling each would be slow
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
    p.add_argument("--robots", type=int, default=1, choices=[1, 2, 3, 4])
    p.add_argument("--size", type=int, default=8, choices=[8, 16], help="16 is the real board game")
    p.add_argument("--network", default="cnn", choices=["cnn", "slide"])
    p.add_argument("--steps", type=float, default=20e6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--boards", type=int, default=100_000)
    p.add_argument("--start-level", type=int, default=1, help="longest puzzles at the start")
    p.add_argument("--favour-long", action="store_true", help="practise long puzzles more often")
    p.add_argument("--resume", help="continue from this saved model (keeps its network size)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--channels", type=int, default=64, help="network width")
    p.add_argument("--blocks", type=int, default=4, help="network depth")
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--pass-rate", type=float, default=0.9, help="solve rate needed for longer puzzles")
    p.add_argument("--check-every", type=int, default=20)
    args = p.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    folder = Path("runs") / args.name
    folder.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    pool = make_pool("train", args.boards, args.robots, args.size)
    env = RicochetVecEnv(pool, args.envs, seed=args.seed, curriculum=not args.no_curriculum,
                         pass_rate=args.pass_rate, start_level=args.start_level,
                         favour_long=args.favour_long)
    learning_rate = lambda left: args.lr * max(left, 0.05)
    model = PPO.load(
        args.resume, env=env, device="cuda", seed=args.seed, tensorboard_log=str(folder),
        custom_objects=dict(learning_rate=learning_rate, lr_schedule=learning_rate, clip_range=0.2),
    ) if args.resume else PPO(
        SlidePolicy if args.network == "slide" else "MlpPolicy", env, seed=args.seed, device="cuda", tensorboard_log=str(folder),
        n_steps=32, batch_size=4096, n_epochs=4, gamma=0.97, gae_lambda=0.95,
        learning_rate=learning_rate, ent_coef=0.01, clip_range=0.2,
        policy_kwargs=dict(channels=args.channels, blocks=args.blocks) if args.network == "slide" else
        dict(features_extractor_class=BoardCNN,
             features_extractor_kwargs=dict(channels=args.channels, blocks=args.blocks), net_arch=[128], activation_fn=torch.nn.ReLU))

    def value_after_timeout(obs):
        with torch.no_grad(), torch.compiler.set_stance("force_eager"):
            return model.gamma * model.policy.predict_values(torch.as_tensor(obs, device="cuda")).cpu().numpy()[:, 0]

    env.value_after_timeout = value_after_timeout
    model.policy.features_extractor.compile(dynamic=False)  # about twice as fast
    torch.distributions.Distribution.set_default_validate_args(False)  # skips slow checks
    progress = Progress(folder, args.check_every, args.robots, args.size)
    model.learn(int(args.steps), callback=progress)
    progress.check()
    model.save(folder / "final")
