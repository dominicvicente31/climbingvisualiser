"""Gymnasium wrapper around ClimbSim. Thin on purpose: all logic lives in sim.py."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .boulder import Boulder, make_boulder
from .sim import SPEC, N_ACTIONS, OBS_DIM, ClimbSim, InfeasibleStart
from .splits import TRAIN_SEEDS
from .web_boulders import load_web_split, split_for_range


MAX_SKIPS = 50


class ClimbEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        seed_range: tuple[int, int] = TRAIN_SEEDS,
        boulder_fn: Callable[[int], Boulder] | None = None,
        n_holds: int = SPEC["default_n_holds"],
        boulders: Literal["procedural", "web"] = "procedural",
        web_dir: Path | None = None,
    ):
        """boulders="procedural": make_boulder(seed) (or boulder_fn). boulders="web": the baked demo
        boulders of the split that seed_range names (climb/web_boulders.py). For the train split the
        baked pool is drawn uniformly; for val/heldout a seed in seed_range is drawn and looked up."""
        super().__init__()
        self.seed_range = seed_range
        self.boulders = boulders
        self.web = None
        if boulders == "web":
            if boulder_fn is not None:
                raise ValueError("boulder_fn and boulders='web' are mutually exclusive")
            self.web = load_web_split(split_for_range(seed_range), web_dir)
        elif boulders != "procedural":
            raise ValueError(f"unknown boulders={boulders!r}")
        self.boulder_fn = boulder_fn or (lambda s: make_boulder(s, n_holds=n_holds))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.sim: ClimbSim | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.web is not None:
            return self._reset_web(options)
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

    def _reset_web(self, options):
        rng = lambda: float(self.np_random.random())
        pool = self.web.split == "train"
        if options and "boulder_seed" in options:
            bseed, pool = int(options["boulder_seed"]), False
        elif not pool:
            bseed = int(self.np_random.integers(*self.seed_range))
        # The bake already applied the demo's skip rule, so InfeasibleStart should not happen. If
        # float32 storage (train pool) flips a borderline start, redraw; for val/heldout, seed + 1.
        for attempt in range(MAX_SKIPS):
            if pool:
                i = int(self.np_random.integers(len(self.web)))
                b, req = self.web.at(i), int(self.web.index[i, 0])
            else:
                b, req = self.web.get(bseed), bseed
            try:
                self.sim = ClimbSim(b.positions, b.normals, b.quality, rng=rng)
                break
            except InfeasibleStart:
                bseed = req + 1
        else:
            raise InfeasibleStart(f"{MAX_SKIPS} consecutive baked boulders had no feasible start pose")
        return self.sim.observation(), {"boulder_seed": b.seed, "requested_seed": req}

    def step(self, action):
        assert self.sim is not None, "call reset() first"
        r, terminated, truncated, info = self.sim.step(int(action))
        return self.sim.observation(), r, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        assert self.sim is not None
        return self.sim.valid_mask()
