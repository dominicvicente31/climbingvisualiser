"""Gymnasium wrapper around ClimbSim. Thin on purpose: all logic lives in sim.py."""
from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .boulder import Boulder, make_boulder
from .sim import SPEC, N_ACTIONS, OBS_DIM, ClimbSim, InfeasibleStart
from .splits import TRAIN_SEEDS


MAX_SKIPS = 50


class ClimbEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        seed_range: tuple[int, int] = TRAIN_SEEDS,
        boulder_fn: Callable[[int], Boulder] | None = None,
        n_holds: int = SPEC["default_n_holds"],
    ):
        super().__init__()
        self.seed_range = seed_range
        self.boulder_fn = boulder_fn or (lambda s: make_boulder(s, n_holds=n_holds))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.sim: ClimbSim | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "boulder_seed" in options:
            bseed = int(options["boulder_seed"])
        else:
            bseed = int(self.np_random.integers(*self.seed_range))
        # A boulder with no feasible start pose is skipped deterministically: try bseed+1, bseed+2, ...
        for attempt in range(MAX_SKIPS):
            b = self.boulder_fn(bseed)
            try:
                self.sim = ClimbSim(b.positions, b.normals, b.quality, rng=lambda: float(self.np_random.random()))
                break
            except InfeasibleStart:
                bseed += 1
        else:
            raise InfeasibleStart(f"{MAX_SKIPS} consecutive boulders had no feasible start pose")
        return self.sim.observation(), {"boulder_seed": bseed}

    def step(self, action):
        assert self.sim is not None, "call reset() first"
        r, terminated, truncated, info = self.sim.step(int(action))
        return self.sim.observation(), r, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        assert self.sim is not None
        return self.sim.valid_mask()
