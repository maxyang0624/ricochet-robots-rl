"""Ricochet Robots as a Stable-Baselines3 vectorised environment.

An action is robot * 4 + direction."""
from collections import deque

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from .game import slide

MAX_MOVES = 20
MOVE_COST = 0.05
SOLVE_REWARD = 1.0


def make_obs(walls, robots, target, n):
    """[board, channel, row, column]: 4 wall channels, 1 per robot, 1 for the target."""
    count, n_robots = robots.shape
    obs = np.zeros((count, 5 + n_robots, n * n), dtype=np.float32)
    obs[:, :4] = walls.transpose(0, 2, 1)
    b = np.arange(count)
    for i in range(n_robots):
        obs[b, 4 + i, robots[:, i]] = 1
    obs[b, 4 + n_robots, target] = 1
    return obs.reshape(count, -1, n, n)


class RicochetVecEnv(VecEnv):
    """Many games in one object, stepped together with numpy.

    With curriculum=True, puzzles start at 1 move long. The limit goes up by one
    each time the agent solves enough of the recent puzzles (pass_rate) at the current limit.
    """
    render_mode = None

    def __init__(self, pool, num_envs, seed=0, curriculum=True, window=2000, pass_rate=0.9,
                 start_level=1, favour_long=False):
        self.pool, self.n = pool, pool.n
        self.rng = np.random.default_rng(seed)
        self.curriculum, self.pass_rate = curriculum, pass_rate
        self.level = min(start_level, pool.max_level) if curriculum else pool.max_level
        self.favour_long = favour_long  # pick a puzzle length with chance proportional to it
        self.recent = deque(maxlen=window)
        self.value_after_timeout = None
        n = self.n
        r = pool.robots
        super().__init__(num_envs, spaces.Box(0, 1, (5 + r, n, n), np.float32), spaces.Discrete(4 * r))
        self.walls = np.zeros((num_envs, n * n, 4), dtype=bool)
        self.robots = np.zeros((num_envs, r), dtype=np.int64)
        self.target = np.zeros(num_envs, dtype=np.int64)
        self.shortest = np.zeros(num_envs, dtype=np.int64)
        self.moves = np.zeros(num_envs, dtype=np.int64)

    def _new_puzzles(self, idx):
        if self.favour_long:
            lengths = np.arange(1, self.level + 1)
            levels = self.rng.choice(lengths, size=len(idx), p=lengths / lengths.sum())
        else:
            levels = self.rng.integers(1, self.level + 1, size=len(idx))
        board, robots, _ = self.pool.sample_levels(self.rng, levels)
        self.walls[idx] = self.pool.walls[board]
        self.robots[idx] = robots
        self.target[idx] = self.pool.target[board]
        self.shortest[idx] = levels
        self.moves[idx] = 0

    def _obs(self):
        return make_obs(self.walls, self.robots, self.target, self.n)

    def reset(self):
        self._new_puzzles(np.arange(self.num_envs))
        return self._obs()

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        robot, direction = np.divmod(self._actions, 4)
        self.robots[np.arange(self.num_envs), robot] = slide(self.walls, self.robots, robot, direction, self.n)
        self.moves += 1
        solved = self.robots[:, 0] == self.target
        done = solved | (self.moves >= MAX_MOVES)
        reward = np.where(solved, SOLVE_REWARD, 0.0).astype(np.float32) - MOVE_COST
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        finished = np.flatnonzero(done)
        # A game cut off by the move limit is not a real ending, so PPO adds the value
        # the network expects from there. Stable-Baselines3 does that one game at a
        # time, which is slow; if train.py supplies this function, do it in one batch.
        batched = self.value_after_timeout is not None
        timed_out = np.flatnonzero(done & ~solved)
        if batched and len(timed_out):
            reward[timed_out] += self.value_after_timeout(obs[timed_out])
        if len(finished):
            for i in finished:
                length = int(self.moves[i])
                infos[i] = {
                    "terminal_observation": obs[i].copy(),
                    "TimeLimit.truncated": bool(not solved[i]) and not batched,
                    "episode": {"r": float(solved[i]) * SOLVE_REWARD - MOVE_COST * length, "l": length, "t": 0},
                }
                if self.shortest[i] == self.level:
                    self.recent.append(bool(solved[i]))
            self._update_level()
            self._new_puzzles(finished)
            obs = self._obs()
        return obs, reward, done, infos

    def _update_level(self):
        if (self.curriculum and self.level < self.pool.max_level
                and len(self.recent) == self.recent.maxlen
                and np.mean(self.recent) >= self.pass_rate):
            self.level += 1
            self.recent.clear()

    # The rest is bookkeeping that Stable-Baselines3 asks for.
    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [getattr(self, name)] * len(list(self._get_indices(indices)))

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        return [getattr(self, name)(*args, **kwargs)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))
