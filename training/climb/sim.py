"""Pure climbing simulation (no gym, no torch). Mirrored 1:1 by web/src/sim/ClimbSim.ts.

If you change ANY logic here, change the TS twin and regenerate the parity fixture:
    python scripts/make_parity_fixture.py
Constants live in shared/sim_spec.json so they cannot drift.

Spec v3 = feasible moves. The body (shared/sim_spec.json "body") has fixed-length limbs and
bend limits. `body_frame(attached)` is the ONE definition of the torso pose (COM, facing, up,
right, shoulder/hip anchors); the web Skeleton draws exactly this frame. A move (limb, slot)
is valid iff the candidate is within REACH of the current COM AND the resulting pose is
feasible: every limb's hold lies within [min_fold, max_ext] of its anchor and the left hand/foot
is not to the right of the right hand/foot. If no move is valid the climber is "stuck".
"""
from __future__ import annotations

import json
import math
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
BODY: dict = SPEC["body"]
FEAS_EPS: float = SPEC["feas_eps"]
CROSS_TOL: float = SPEC["cross_tol"]

assert OBS_DIM == 13 + 7 * K and N_ACTIONS == LIMBS * K, "sim_spec.json is internally inconsistent"

H: float = REACH * BODY["h_per_reach"]  # figure height


def _extent(a: float, b: float, bend_deg: float) -> float:
    return math.sqrt(a * a + b * b + 2 * a * b * math.cos(bend_deg * math.pi / 180.0))


# per-limb allowed root(anchor)-to-hold distance, world units. Order LH, RH, LF, RF.
_ARM = (BODY["upper_arm"] * H, BODY["forearm"] * H)
_LEG = (BODY["thigh"] * H, BODY["shin"] * H)
LIMB_MAX = [_extent(*(_ARM if l < 2 else _LEG), BODY["bend_min_deg"]) for l in range(LIMBS)]
LIMB_MIN = [_extent(*(_ARM if l < 2 else _LEG), BODY["bend_max_deg"]) for l in range(LIMBS)]

_WORLD_UP = (0.0, 1.0, 0.0)


def _norm(v, fallback):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-9 else fallback


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class InfeasibleStart(ValueError):
    """No feasible start pose with a valid move exists on this boulder."""


class ClimbSim:
    """Abstract climber: 4 limbs, each attached to a hold. One action = move one limb to
    one of the K nearest free holds. Only feasible moves are valid (see module docstring)."""

    def __init__(self, positions: np.ndarray, normals: np.ndarray, quality: np.ndarray, rng: Callable[[], float]):
        assert len(positions) >= K + LIMBS, "need at least K + LIMBS holds"
        self.pos = np.asarray(positions, dtype=np.float64)
        self.nrm = np.asarray(normals, dtype=np.float64)
        self.q = np.asarray(quality, dtype=np.float64)
        self._pl = self.pos.tolist()
        self._nl = self.nrm.tolist()
        self.rng = rng
        self.base_y = float(self.pos[:, 1].min())
        self.top_y = float(self.pos[:, 1].max())
        self.attached = [-1] * LIMBS
        self.steps = 0
        self.visited: set[tuple[int, ...]] = set()  # poses reached this episode (heuristic anti-cycling only)
        self._mask_cache: tuple[tuple[int, ...], np.ndarray] | None = None
        self.reset()

    # ---- body ----------------------------------------------------------------
    def _frame(self, att):
        """(com, fwd, up, right, anchors) as tuples. anchors = left shoulder, right shoulder,
        left hip, right hip (= limb order LH, RH, LF, RF)."""
        pl, nl = self._pl, self._nl
        idx = [i for i in att if i >= 0]
        m = len(idx)
        p = [sum(pl[i][c] for i in idx) / m for c in range(3)]
        n = [sum(nl[i][c] for i in idx) / m for c in range(3)]
        ln = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        u = (n[0] / ln, n[1] / ln, n[2] / ln) if ln > 1e-6 else _WORLD_UP
        com = (p[0] + u[0] * BODY_OFFSET, p[1] + u[1] * BODY_OFFSET, p[2] + u[2] * BODY_OFFSET)
        # torso frame (identical to what the Skeleton draws): face the rock, up = world up
        # projected on the tangent plane, blended toward world up on near-horizontal surfaces
        nn = _norm(n, (0.0, 0.0, 1.0))
        d = _dot(_WORLD_UP, nn)
        t = (_WORLD_UP[0] - nn[0] * d, _WORLD_UP[1] - nn[1] * d, _WORLD_UP[2] - nn[2] * d)
        blend = max(0.0, BODY["horizontal_blend"] - math.sqrt(_dot(t, t)))
        up = _norm((t[0], t[1] + blend, t[2]), _WORLD_UP)
        fr = (-nn[0], -nn[1], -nn[2])
        k = _dot(fr, up)
        fwd = _norm((fr[0] - up[0] * k, fr[1] - up[1] * k, fr[2] - up[2] * k), (0.0, 0.0, -1.0))
        right = (
            fwd[1] * up[2] - fwd[2] * up[1],
            fwd[2] * up[0] - fwd[0] * up[2],
            fwd[0] * up[1] - fwd[1] * up[0],
        )
        sh, sw = BODY["shoulder_up"] * H, BODY["shoulder_half"] * H
        hd, hw = BODY["hip_down"] * H, BODY["hip_half"] * H
        neck = (com[0] + up[0] * sh, com[1] + up[1] * sh, com[2] + up[2] * sh)
        pel = (com[0] - up[0] * hd, com[1] - up[1] * hd, com[2] - up[2] * hd)
        anchors = (
            (neck[0] - right[0] * sw, neck[1] - right[1] * sw, neck[2] - right[2] * sw),
            (neck[0] + right[0] * sw, neck[1] + right[1] * sw, neck[2] + right[2] * sw),
            (pel[0] - right[0] * hw, pel[1] - right[1] * hw, pel[2] - right[2] * hw),
            (pel[0] + right[0] * hw, pel[1] + right[1] * hw, pel[2] + right[2] * hw),
        )
        return com, fwd, up, right, anchors

    def body_frame(self, attached: list[int] | None = None) -> dict:
        com, fwd, up, right, anchors = self._frame(self.attached if attached is None else attached)
        return {
            "com": np.array(com),
            "forward": np.array(fwd),
            "up": np.array(up),
            "right": np.array(right),
            "anchors": np.array(anchors),
        }

    def pose_feasible(self, attached: list[int]) -> bool:
        """Every limb within [min_fold, max_ext] of its anchor, and no hand/foot crossing."""
        com, _fwd, _up, right, anchors = self._frame(attached)
        pl = self._pl
        rc = []
        for l in range(LIMBS):
            p, a = pl[attached[l]], anchors[l]
            dx, dy, dz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist > LIMB_MAX[l] + FEAS_EPS or dist < LIMB_MIN[l] - FEAS_EPS:
                return False
            rc.append((p[0] - com[0]) * right[0] + (p[1] - com[1]) * right[1] + (p[2] - com[2]) * right[2])
        return rc[0] <= rc[1] + CROSS_TOL and rc[2] <= rc[3] + CROSS_TOL

    # ---- state -------------------------------------------------------------
    def reset(self) -> None:
        """Start pose rule (deterministic). For each seed hold in ascending height (stable):
        group = seed + its 3 nearest holds, sorted by height; feet take the two lowest, hands the
        two highest (LH, RH, LF, RF = group[2], group[3], group[0], group[1]). Try the 4
        left/right swap variants (none, swap hands, swap feet, swap both) and take the first pose
        that is feasible AND has at least one valid move. The lowest seed with no swap is the v1/v2
        rule, so it is kept whenever it works. Raises InfeasibleStart if nothing works."""
        for seed_i in np.argsort(self.pos[:, 1], kind="stable"):
            seed_i = int(seed_i)
            d = np.linalg.norm(self.pos - self.pos[seed_i], axis=1)
            d[seed_i] = np.inf
            near = np.argsort(d, kind="stable")[: LIMBS - 1]
            group = sorted([seed_i, *[int(i) for i in near]], key=lambda i: self.pos[i, 1])  # stable
            for swap_h, swap_f in ((0, 0), (1, 0), (0, 1), (1, 1)):
                hands = [group[3], group[2]] if swap_h else [group[2], group[3]]
                feet = [group[1], group[0]] if swap_f else [group[0], group[1]]
                att = hands + feet
                if self.pose_feasible(att) and self._mask(att).any():
                    self.attached = att
                    self.visited = {tuple(att)}
                    self.steps = 0
                    return
        raise InfeasibleStart("no feasible start pose with a valid move")

    def com(self, attached: list[int] | None = None) -> np.ndarray:
        return np.array(self._frame(self.attached if attached is None else attached)[0])

    def candidates(self, com: np.ndarray, attached: list[int] | None = None) -> list[int]:
        att = self.attached if attached is None else attached
        d = np.linalg.norm(self.pos - com, axis=1)
        for i in att:
            if i >= 0:
                d[i] = np.inf
        return [int(i) for i in np.argsort(d, kind="stable")[:K]]

    def _mask(self, att: list[int]) -> np.ndarray:
        key = tuple(att)
        if self._mask_cache is not None and self._mask_cache[0] == key:
            return self._mask_cache[1]
        com = self.com(att)
        cand = self.candidates(com, att)
        mask = np.zeros(N_ACTIONS, dtype=bool)
        for s, c in enumerate(cand):
            if np.linalg.norm(self.pos[c] - com) > REACH:
                continue
            for l in range(LIMBS):
                trial = list(att)
                trial[l] = c
                mask[l * K + s] = self.pose_feasible(trial)
        self._mask_cache = (key, mask)
        return mask

    def valid_mask(self) -> np.ndarray:
        """Per-limb: action = limb * K + slot is valid iff the slot hold is within REACH of the
        current COM and the pose after the move is feasible (see module docstring).
        Moves back to a pose already visited this episode are masked out unless every feasible
        move is a revisit, so neither the policy (which has no memory) nor the heuristic can
        ping-pong between two poses. step() still accepts any feasible move."""
        mask = self._mask(self.attached).copy()
        cand = self.candidates(self.com())
        fresh = mask.copy()
        for a in np.flatnonzero(mask):
            limb, slot = divmod(int(a), K)
            nxt = list(self.attached)
            nxt[limb] = cand[slot]
            if tuple(nxt) in self.visited:
                fresh[a] = False
        return fresh if fresh.any() else mask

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
        action = int(action)
        self.steps += 1
        truncated = self.steps >= MAX_STEPS

        if action < 0 or action >= N_ACTIONS or not self._mask(self.attached)[action]:
            return SPEC["invalid_penalty"], False, truncated, {"event": "invalid"}
        limb, slot = divmod(action, K)
        com = self.com()
        target = self.candidates(com)[slot]

        remaining = [i for l, i in enumerate(self.attached) if l != limb and i >= 0]
        mean_q = float(np.mean(self.q[remaining])) if remaining else 0.0
        p_fall = SPEC["fall_base"] * (1.0 - mean_q) + (SPEC["fall_unstable"] if len(remaining) < 3 else 0.0)
        if self.rng() < p_fall:
            return SPEC["fall_penalty"], True, False, {"event": "fall"}

        old_y = float(com[1])
        self.attached[limb] = target
        self.visited.add(tuple(self.attached))
        new_y = float(self.com()[1])
        reward = SPEC["height_reward"] * (new_y - old_y)
        if new_y >= self.top_y - SPEC["topout_margin"]:
            return reward + SPEC["topout_bonus"], True, False, {"event": "topout"}
        if not self._mask(self.attached).any():  # no legal move left: the climber lets go
            return SPEC["fall_penalty"], True, False, {"event": "stuck"}
        return reward, False, truncated, {"event": "move"}

    # ---- reference policy (baseline + web fallback) --------------------------
    def heuristic_action(self) -> int:
        """Greedy over valid_mask() (which already excludes revisits when it can).
        Only call while valid_mask().any() (stuck ends the episode)."""
        com = self.com()
        cand = self.candidates(com)
        mask = self.valid_mask()
        best, best_a = -np.inf, 0
        for l in range(LIMBS):
            cur_y = self.pos[self.attached[l], 1]
            for s, c in enumerate(cand):
                if not mask[l * K + s]:
                    continue
                score = (self.pos[c, 1] - cur_y) + 0.3 * self.q[c]
                if score > best + 1e-9:
                    best, best_a = score, l * K + s
        return best_a
