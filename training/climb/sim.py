"""Pure climbing simulation (no gym, no torch). Mirrored 1:1 by web/src/sim/ClimbSim.ts.

If you change ANY logic here, change the TS twin and regenerate the parity fixture:
    python scripts/make_parity_fixture.py
Constants live in shared/sim_spec.json so they cannot drift.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

SPEC_PATH = Path(__file__).resolve().parents[2] / "shared" / "sim_spec.json"
SPEC = json.loads(SPEC_PATH.read_text())

LIMBS: int = SPEC["limbs"]
K: int = SPEC["k"]
OBS_DIM: int = SPEC["obs_dim"]
N_ACTIONS: int = SPEC["n_actions"]
REACH: float = SPEC["reach"]
BODY_OFFSET: float = SPEC["body_offset"]
MAX_STEPS: int = SPEC["max_steps"]

assert OBS_DIM == 13 + 7 * K and N_ACTIONS == LIMBS * K, "sim_spec.json is internally inconsistent"


class ClimbSim:
    """Abstract climber: 4 limbs, each attached to a hold. One action = move one limb to
    one of the K nearest free holds. Moves beyond REACH are invalid (masked at inference)."""

    def __init__(self, positions: np.ndarray, normals: np.ndarray, quality: np.ndarray, rng: Callable[[], float]):
        assert len(positions) >= K + LIMBS, "need at least K + LIMBS holds"
        self.pos = np.asarray(positions, dtype=np.float64)
        self.nrm = np.asarray(normals, dtype=np.float64)
        self.q = np.asarray(quality, dtype=np.float64)
        self.rng = rng
        self.base_y = float(self.pos[:, 1].min())
        self.top_y = float(self.pos[:, 1].max())
        self.attached = [-1] * LIMBS
        self.steps = 0
        self.reset()

    # ---- state -------------------------------------------------------------
    def reset(self) -> None:
        seed_i = int(np.argmin(self.pos[:, 1]))
        d = np.linalg.norm(self.pos - self.pos[seed_i], axis=1)
        d[seed_i] = np.inf
        near = np.argsort(d, kind="stable")[: LIMBS - 1]
        group = sorted([seed_i, *[int(i) for i in near]], key=lambda i: self.pos[i, 1])  # stable
        # limb order: LH, RH, LF, RF -> feet take the two lowest holds
        self.attached = [group[2], group[3], group[0], group[1]]
        self.steps = 0

    def com(self, attached: list[int] | None = None) -> np.ndarray:
        att = self.attached if attached is None else attached
        idx = [i for i in att if i >= 0]
        p = self.pos[idx].mean(axis=0)
        n = self.nrm[idx].mean(axis=0)
        norm = float(np.linalg.norm(n))
        n = n / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0])
        return p + n * BODY_OFFSET

    def candidates(self, com: np.ndarray) -> list[int]:
        d = np.linalg.norm(self.pos - com, axis=1)
        for i in self.attached:
            if i >= 0:
                d[i] = np.inf
        return [int(i) for i in np.argsort(d, kind="stable")[:K]]

    def valid_mask(self) -> np.ndarray:
        com = self.com()
        cand = self.candidates(com)
        ok = np.array([np.linalg.norm(self.pos[c] - com) <= REACH for c in cand])
        return np.tile(ok, LIMBS)  # action = limb * K + slot

    def observation(self) -> np.ndarray:
        com = self.com()
        cand = self.candidates(com)
        o = np.zeros(OBS_DIM, dtype=np.float32)
        for l, h in enumerate(self.attached):
            if h >= 0:
                o[l * 3 : l * 3 + 3] = (self.pos[h] - com) / REACH
        o[12 : 12 + 3 * K] = ((self.pos[cand] - com) / REACH).ravel()
        o[12 + 3 * K : 12 + 4 * K] = self.q[cand]
        o[12 + 4 * K : 12 + 7 * K] = self.nrm[cand].ravel()
        o[-1] = (com[1] - self.base_y) / max(self.top_y - self.base_y, 1e-6)
        return o

    # ---- dynamics ----------------------------------------------------------
    def step(self, action: int) -> tuple[float, bool, bool, dict]:
        limb, slot = divmod(int(action), K)
        com = self.com()
        target = self.candidates(com)[slot]
        self.steps += 1
        truncated = self.steps >= MAX_STEPS

        if np.linalg.norm(self.pos[target] - com) > REACH:
            return SPEC["invalid_penalty"], False, truncated, {"event": "invalid"}

        remaining = [i for l, i in enumerate(self.attached) if l != limb and i >= 0]
        mean_q = float(np.mean(self.q[remaining])) if remaining else 0.0
        p_fall = SPEC["fall_base"] * (1.0 - mean_q) + (SPEC["fall_unstable"] if len(remaining) < 3 else 0.0)
        if self.rng() < p_fall:
            return SPEC["fall_penalty"], True, False, {"event": "fall"}

        old_y = float(com[1])
        self.attached[limb] = target
        new_y = float(self.com()[1])
        reward = SPEC["height_reward"] * (new_y - old_y)
        if new_y >= self.top_y - SPEC["topout_margin"]:
            return reward + SPEC["topout_bonus"], True, False, {"event": "topout"}
        return reward, False, truncated, {"event": "move"}

    # ---- reference policy (baseline + web fallback) --------------------------
    def heuristic_action(self) -> int:
        com = self.com()
        cand = self.candidates(com)
        best, best_a = -np.inf, 0
        for l in range(LIMBS):
            cur_y = self.pos[self.attached[l], 1]
            for s, c in enumerate(cand):
                if np.linalg.norm(self.pos[c] - com) > REACH:
                    continue
                score = (self.pos[c, 1] - cur_y) + 0.3 * self.q[c]
                if score > best + 1e-9:
                    best, best_a = score, l * K + s
        return best_a
