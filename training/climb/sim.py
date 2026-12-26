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

Spec v5 = dynamic moves (see docs/ARCHITECTURE.md "Dynamic moves (spec v5)"):
  * K = K_NEAR + K_FAR + K_FOOT candidate slots: the K_NEAR nearest free holds to the COM; the
    K_FAR highest free holds (largest y, ties by index) within DYNO_REACH_COM of the COM not
    already listed; the K_FOOT free holds nearest the foot-zone point COM - up * FOOT_ZONE_DROP not
    already listed. Empty slots hold the sentinel hold index -1: masked out, all features zero.
    `reach` is no longer a filter (it only scales H and the observation positions).
  * A move is STATIC (target within the limb's bend-limited extension of its CURRENT anchor) or a
    DYNO (hands only: beyond static extension, within DYNO_REACH_FACTOR * extension of the
    shoulder anchor). Both need the resulting pose to be feasible. Feet never dyno.
  * Move difficulty D in [0, 1] (dyno: 1) drives the energy cost and the fall probability.
  * Energy E in [0, 1] (reset 1.0): moves cost energy, every move regenerates a little, low energy
    adds a fall term, E <= 0 after paying a move = event 'pumped'.
  * Foot rule: feet at least FOOT_BELOW_HIP below their hip anchor along the torso up axis.
  * rng draw order inside step(): invalid action -> no draw; otherwise draw 1 = fall check (always
    drawn); draw 2 = dyno landing check (only for dynos, only if draw 1 did not fall).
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
K_NEAR: int = SPEC["k_near"]
K_FAR: int = SPEC["k_far"]
K_FOOT: int = SPEC["k_foot"]
OBS_DIM: int = SPEC["obs_dim"]
N_ACTIONS: int = SPEC["n_actions"]
REACH: float = SPEC["reach"]
BODY_OFFSET: float = SPEC["body_offset"]
MAX_STEPS: int = SPEC["max_steps"]
BODY: dict = SPEC["body"]
FEAS_EPS: float = SPEC["feas_eps"]
CROSS_TOL: float = SPEC["cross_tol"]
DYNO_REACH_COM: float = SPEC["dyno_reach_com"]
DYNO_REACH_FACTOR: float = SPEC["dyno_reach_factor"]
FALL_SCALE: float = SPEC["fall_scale"]
FALL_EXP: float = float(SPEC["fall_exp"])
FALL_UNSTABLE: float = SPEC["fall_unstable"]
FATIGUE_FALL: float = SPEC["fatigue_fall"]
E_MOVE_BASE: float = SPEC["energy_move_base"]
E_MOVE_DIFF: float = SPEC["energy_move_diff"]
E_REGEN: float = SPEC["energy_regen"]
E_DYNO_BASE: float = SPEC["energy_dyno_base"]
E_DYNO_DIFF: float = SPEC["energy_dyno_diff"]
DIFF_W_REACH: float = SPEC["diff_w_reach"]
DIFF_W_HOLD: float = SPEC["diff_w_hold"]
DIFF_W_STEEP: float = SPEC["diff_w_steep"]
FAIL_DIFF: float = SPEC["fail_diff"]
FATIGUE_GAIN: float = SPEC["fatigue_gain"]
DYNO_FAIL_BASE: float = SPEC["dyno_fail_base"]
DYNO_FAIL_POOR: float = SPEC["dyno_fail_poor"]

assert K == K_NEAR + K_FAR + K_FOOT, "sim_spec.json: k != k_near + k_far + k_foot"
assert OBS_DIM == 15 + 13 * K and N_ACTIONS == LIMBS * K, "sim_spec.json is internally inconsistent"

H: float = REACH * BODY["h_per_reach"]  # figure height
FOOT_BELOW_HIP: float = BODY["foot_below_hip"] * H  # feet must be at least this far below the hip anchor
# foot-zone point = COM - up * FOOT_ZONE_DROP: hip drop + foot_zone_leg_frac of a full (thigh + shin) leg
FOOT_ZONE_DROP: float = (BODY["hip_down"] + SPEC["foot_zone_leg_frac"] * (BODY["thigh"] + BODY["shin"])) * H
# torso posture grid: t in units of H along the frame's up axis, fixed iteration order (integer steps)
_KMIN = int(round(BODY["posture_min"] / BODY["posture_step"]))
_KN = int(round((BODY["posture_max"] - BODY["posture_min"]) / BODY["posture_step"])) + 1
POSTURE_GRID: list[float] = [(_KMIN + k) * BODY["posture_step"] for k in range(_KN)]
POSTURE_TARGET: float = BODY["posture_target"]
_SH, _SW = BODY["shoulder_up"] * H, BODY["shoulder_half"] * H
_HD, _HW = BODY["hip_down"] * H, BODY["hip_half"] * H
START_HAND_RISE: float = SPEC["start_hand_rise"] * H  # reset: hands are picked this far above the foot seed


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
    one of the K candidate holds (static or hand dyno). Only feasible moves are valid (see module docstring)."""

    def __init__(self, positions: np.ndarray, normals: np.ndarray, quality: np.ndarray, rng: Callable[[], float]):
        assert len(positions) >= K_NEAR + LIMBS, "need at least K_NEAR + LIMBS holds"
        self.pos = np.asarray(positions, dtype=np.float64)
        self.nrm = np.asarray(normals, dtype=np.float64)
        self.q = np.asarray(quality, dtype=np.float64)
        self._pl = self.pos.tolist()
        self._ql = self.q.tolist()
        self._nl = self.nrm.tolist()
        self.rng = rng
        self.base_y = float(self.pos[:, 1].min())
        self.top_y = float(self.pos[:, 1].max())
        self.attached = [-1] * LIMBS
        self.steps = 0
        self.visited: set[tuple[int, ...]] = set()  # poses reached this episode (heuristic anti-cycling only)
        self.energy = 1.0  # E in [0, 1]
        self._mask_cache: tuple | None = None
        self._frame_cache: dict = {}
        self.reset()

    # ---- body ----------------------------------------------------------------
    def _base_frame(self, att):
        """(base_com, fwd, up, right): orientation plus the un-postured COM (mean of the holds +
        normal * body_offset)."""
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
        return com, fwd, up, right

    @staticmethod
    def _anchors(com, up, right):
        sh, sw = _SH, _SW
        hd, hw = _HD, _HW
        neck = (com[0] + up[0] * sh, com[1] + up[1] * sh, com[2] + up[2] * sh)
        pel = (com[0] - up[0] * hd, com[1] - up[1] * hd, com[2] - up[2] * hd)
        return (
            (neck[0] - right[0] * sw, neck[1] - right[1] * sw, neck[2] - right[2] * sw),
            (neck[0] + right[0] * sw, neck[1] + right[1] * sw, neck[2] + right[2] * sw),
            (pel[0] - right[0] * hw, pel[1] - right[1] * hw, pel[2] - right[2] * hw),
            (pel[0] + right[0] * hw, pel[1] + right[1] * hw, pel[2] + right[2] * hw),
        )

    def _frame_ok(self, att):
        """((com, fwd, up, right, anchors), feasible). Torso posture solve: com = base_com + up * t * H
        for t on POSTURE_GRID (fixed order). Among the t whose pose is feasible (every limb within
        [min_fold, max_ext] of its anchor, foot rule, no hand/foot crossing) pick the one minimising
        sum_l (d_l / LIMB_MAX_l - POSTURE_TARGET)^2; ties: smaller |t|, then lower t. If none is
        feasible the pose is infeasible and the frame is the t = 0 frame. Cached per attached tuple."""
        key = tuple(att)
        hit = self._frame_cache.get(key)
        if hit is not None:
            return hit
        com0, fwd, up, right = self._base_frame(att)
        pl = self._pl
        best = None  # (cost, |t|, t, com, anchors)
        for t in POSTURE_GRID:
            sh = t * H
            com = (com0[0] + up[0] * sh, com0[1] + up[1] * sh, com0[2] + up[2] * sh)
            anchors = self._anchors(com, up, right)
            cost = 0.0
            ok = True
            rc = []
            for l in range(LIMBS):
                p, a = pl[att[l]], anchors[l]
                dx, dy, dz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist > LIMB_MAX[l] + FEAS_EPS or dist < LIMB_MIN[l] - FEAS_EPS:
                    ok = False
                    break
                if l >= 2 and dx * up[0] + dy * up[1] + dz * up[2] > -FOOT_BELOW_HIP + FEAS_EPS:
                    ok = False
                    break
                e = dist / LIMB_MAX[l] - POSTURE_TARGET
                cost = cost + e * e
                rc.append((p[0] - com[0]) * right[0] + (p[1] - com[1]) * right[1] + (p[2] - com[2]) * right[2])
            if not ok or not (rc[0] <= rc[1] + CROSS_TOL and rc[2] <= rc[3] + CROSS_TOL):
                continue
            cand = (cost, abs(t), t)
            if best is None or cand < best[0]:
                best = (cand, com, anchors)
        if best is None:
            com = com0
            res = ((com, fwd, up, right, self._anchors(com, up, right)), False)
        else:
            res = ((best[1], fwd, up, right, best[2]), True)
        if len(self._frame_cache) > 20000:
            self._frame_cache.clear()
        self._frame_cache[key] = res
        return res

    def _frame(self, att):
        """(com, fwd, up, right, anchors) as tuples. anchors = left shoulder, right shoulder,
        left hip, right hip (= limb order LH, RH, LF, RF). The com is the postured com (see _frame_ok)."""
        return self._frame_ok(att)[0]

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
        """Every limb within [min_fold, max_ext] of its anchor, feet at least FOOT_BELOW_HIP below their
        hip anchor along `up`, and no hand/foot crossing."""
        return self._frame_ok(attached)[1]

    # ---- state -------------------------------------------------------------
    def reset(self) -> None:
        """Start pose rule (deterministic, v5: the v1-v4 "seed + 3 nearest holds" group is too
        compact for the foot rule). For each seed hold in ascending height (stable): feet = the
        seed and its nearest hold; hands = the two holds nearest (excluding the feet) to the point
        START_HAND_RISE straight above the seed. Each pair is sorted by height (stable). Try the 4
        left/right swap variants (none, swap hands, swap feet, swap both) and take the first pose
        that is feasible AND has at least one valid move. Raises InfeasibleStart if nothing works."""
        for seed_i in np.argsort(self.pos[:, 1], kind="stable"):
            seed_i = int(seed_i)
            d = np.linalg.norm(self.pos - self.pos[seed_i], axis=1)
            d[seed_i] = np.inf
            foot2 = int(np.argsort(d, kind="stable")[0])
            above = self.pos[seed_i] + np.array([0.0, START_HAND_RISE, 0.0])
            dh = np.linalg.norm(self.pos - above, axis=1)
            dh[seed_i] = np.inf
            dh[foot2] = np.inf
            h2 = [int(i) for i in np.argsort(dh, kind="stable")[:2]]
            feet_s = sorted([seed_i, foot2], key=lambda i: self.pos[i, 1])  # stable
            hands_s = sorted(h2, key=lambda i: self.pos[i, 1])
            for swap_h, swap_f in ((0, 0), (1, 0), (0, 1), (1, 1)):
                hands = [hands_s[1], hands_s[0]] if swap_h else hands_s
                feet = [feet_s[1], feet_s[0]] if swap_f else feet_s
                att = hands + feet
                if self.pose_feasible(att) and self._moves(att)[0].any():
                    self.attached = att
                    self.visited = {tuple(att)}
                    self.steps = 0
                    self.energy = 1.0
                    return
        raise InfeasibleStart("no feasible start pose with a valid move")

    def com(self, attached: list[int] | None = None) -> np.ndarray:
        return np.array(self._frame(self.attached if attached is None else attached)[0])

    def _cand_d(self, com: np.ndarray, up, att: list[int]) -> tuple[list[int], np.ndarray]:
        """(slots, distance of every hold to com). slots has K entries, -1 = empty (sentinel)."""
        d = np.linalg.norm(self.pos - com, axis=1)
        free = d.copy()
        for i in att:
            if i >= 0:
                free[i] = np.inf
        order = np.argsort(free, kind="stable")[:K_NEAR]
        near = [int(i) if np.isfinite(free[i]) else -1 for i in order]
        taken = {i for i in near if i >= 0}
        for i in att:
            if i >= 0:
                taken.add(i)
        ok = [int(i) for i in np.flatnonzero(d <= DYNO_REACH_COM) if int(i) not in taken]
        ok = np.array(ok, dtype=np.int64)
        if len(ok):
            ok = ok[np.argsort(-self.pos[ok, 1], kind="stable")][:K_FAR]  # highest first, ties by index
        far = [int(i) for i in ok] + [-1] * (K_FAR - len(ok))
        taken.update(i for i in far if i >= 0)
        # foot zone: free holds nearest the point where a naturally extended foot lands
        zone = np.array(com) - np.array(up) * FOOT_ZONE_DROP
        dz = np.linalg.norm(self.pos - zone, axis=1)
        for i in taken:
            dz[i] = np.inf
        forder = np.argsort(dz, kind="stable")[:K_FOOT]
        foot = [int(i) if np.isfinite(dz[i]) else -1 for i in forder]
        return near + far + foot, d

    def candidates(self, com: np.ndarray, attached: list[int] | None = None) -> list[int]:
        """K candidate slots: K_NEAR nearest free holds to com, then K_FAR highest free holds within
        DYNO_REACH_COM not already listed, then K_FOOT free holds nearest the foot-zone point.
        Empty slot = -1."""
        att = self.attached if attached is None else attached
        return self._cand_d(com, self._frame(att)[2], att)[0]

    def _moves(self, att: list[int]):
        """(mask, kind, dist, cand, diff) for pose `att`. kind: 0 = not allowed, 1 = static, 2 = dyno.
        dist = anchor-to-target distance of each allowed move; diff = difficulty D in [0, 1] of every
        (limb, slot) with a candidate (1.0 for dyno-range moves)."""
        key = tuple(att)
        if self._mask_cache is not None and self._mask_cache[0] == key:
            return self._mask_cache[1]
        com_t, _f, up_t, _r, anchors = self._frame(att)
        com = np.array(com_t)
        cand, d = self._cand_d(com, up_t, att)
        pl = self._pl
        mask = np.zeros(N_ACTIONS, dtype=bool)
        kind = np.zeros(N_ACTIONS, dtype=np.int8)
        dist = np.zeros(N_ACTIONS, dtype=np.float64)
        diff = np.zeros(N_ACTIONS, dtype=np.float64)
        for s, c in enumerate(cand):
            if c < 0:
                continue
            p = pl[c]
            steep = max(0.0, -self._nl[c][1])
            for l in range(LIMBS):
                a = anchors[l]
                dx, dy, dz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
                dd = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dd <= LIMB_MAX[l] + FEAS_EPS:
                    k = 1
                else:
                    k = 2 if (l < 2 and dd <= DYNO_REACH_FACTOR * LIMB_MAX[l]) else 0
                # difficulty D in [0, 1] (reported for every limb/slot, also for moves that are not allowed)
                if k == 2:
                    diff[l * K + s] = 1.0
                else:
                    r = dd / LIMB_MAX[l]
                    dv = DIFF_W_REACH * (r * r) + DIFF_W_HOLD * (1.0 - self._ql[c]) + DIFF_W_STEEP * steep
                    diff[l * K + s] = min(1.0, max(0.0, dv))
                if k == 0:
                    continue
                trial = list(att)
                trial[l] = c
                if self.pose_feasible(trial):
                    mask[l * K + s] = True
                    kind[l * K + s] = k
                    dist[l * K + s] = dd
        res = (mask, kind, dist, cand, diff)
        self._mask_cache = (key, res)
        return res

    def move_kind(self, action: int) -> str | None:
        """'move' (static), 'dyno' or None (not allowed) for an action in the current pose."""
        return (None, "move", "dyno")[int(self._moves(self.attached)[1][action])]

    def valid_mask(self) -> np.ndarray:
        """Per-limb: action = limb * K + slot is valid iff the slot holds a candidate, the move is
        static or a (hand) dyno (see module docstring) and the pose after the move is feasible.
        Moves back to a pose already visited this episode are masked out unless every feasible
        move is a revisit, so neither the policy (which has no memory) nor the heuristic can
        ping-pong between two poses. step() still accepts any feasible move."""
        m, _kind, _dist, cand, _diff = self._moves(self.attached)
        mask = m.copy()
        fresh = mask.copy()
        for a in np.flatnonzero(mask):
            limb, slot = divmod(int(a), K)
            nxt = list(self.attached)
            nxt[limb] = cand[slot]
            if tuple(nxt) in self.visited:
                fresh[a] = False
        return fresh if fresh.any() else mask

    def observation(self) -> np.ndarray:
        """Layout (OBS_DIM = 15 + 13K): [0:12] limb holds rel. to COM / REACH; [12:12+3K] candidate
        rel. pos / REACH; then K qualities; 3K normals; K LH-dyno flags; K RH-dyno flags; 4K move
        difficulties D (limb-major: limb * K + slot); E; steps / MAX_STEPS; COM height fraction.
        Empty (-1) slots are all zeros."""
        com = self.com()
        _m, kind, _dist, cand, diff = self._moves(self.attached)
        o = np.zeros(OBS_DIM, dtype=np.float32)
        for l, h in enumerate(self.attached):
            if h >= 0:
                o[l * 3 : l * 3 + 3] = (self.pos[h] - com) / REACH
        for s, c in enumerate(cand):
            if c < 0:
                continue
            o[12 + 3 * s : 15 + 3 * s] = (self.pos[c] - com) / REACH
            o[12 + 3 * K + s] = self.q[c]
            o[12 + 4 * K + 3 * s : 15 + 4 * K + 3 * s] = self.nrm[c]
            o[12 + 7 * K + s] = 1.0 if kind[s] == 2 else 0.0
            o[12 + 8 * K + s] = 1.0 if kind[K + s] == 2 else 0.0
            for l in range(LIMBS):
                o[12 + 9 * K + l * K + s] = diff[l * K + s]
        o[12 + 13 * K] = self.energy
        o[13 + 13 * K] = self.steps / MAX_STEPS
        o[-1] = (com[1] - self.base_y) / max(self.top_y - self.base_y, 1e-6)
        return o

    # ---- dynamics ----------------------------------------------------------
    def step(self, action: int) -> tuple[float, bool, bool, dict]:
        action = int(action)
        self.steps += 1
        truncated = self.steps >= MAX_STEPS

        mask, kind, dist, cand, diff = self._moves(self.attached)
        if action < 0 or action >= N_ACTIONS or not mask[action]:
            return SPEC["invalid_penalty"], False, truncated, {"event": "invalid"}
        limb, slot = divmod(action, K)
        target = cand[slot]
        is_dyno = int(kind[action]) == 2
        com = self.com()

        remaining = [i for l, i in enumerate(self.attached) if l != limb and i >= 0]
        q_min = min(self._ql[i] for i in remaining) if remaining else 0.0
        d_move = float(diff[action])
        tired = 1.0 - self.energy
        p_fall = FALL_SCALE * math.pow(1.0 - q_min, FALL_EXP)
        p_fall = p_fall + FAIL_DIFF * d_move * (1.0 + FATIGUE_GAIN * tired)
        p_fall = p_fall + FATIGUE_FALL * (tired * tired)
        p_fall = p_fall + (FALL_UNSTABLE if len(remaining) < 3 else 0.0)
        if self.rng() < p_fall:  # rng draw 1 (always)
            return SPEC["fall_penalty"], True, False, {"event": "fall"}
        if is_dyno:
            q_t = self._ql[target]
            p_fail = DYNO_FAIL_BASE + DYNO_FAIL_POOR * ((1.0 - q_t) * (1.0 - q_t))
            if self.rng() < p_fail:  # rng draw 2 (dynos only)
                return SPEC["fall_penalty"], True, False, {"event": "dyno_fail"}

        cost = (E_DYNO_BASE + E_DYNO_DIFF * d_move) if is_dyno else (E_MOVE_BASE + E_MOVE_DIFF * d_move)
        e = self.energy - cost
        if e <= 0.0:
            self.energy = 0.0
            return SPEC["fall_penalty"], True, False, {"event": "pumped"}

        old_y = float(com[1])
        self.attached[limb] = target
        self.visited.add(tuple(self.attached))
        a = self.attached
        mean_q = (self._ql[a[0]] + self._ql[a[1]] + self._ql[a[2]] + self._ql[a[3]]) / 4.0
        self.energy = min(1.0, max(0.0, e + E_REGEN * mean_q))
        new_y = float(self.com()[1])
        reward = SPEC["height_reward"] * (new_y - old_y)
        if new_y >= self.top_y - SPEC["topout_margin"]:
            return reward + SPEC["topout_bonus"], True, False, {"event": "topout"}
        if not self._moves(self.attached)[0].any():  # no legal move left: the climber lets go
            return SPEC["fall_penalty"], True, False, {"event": "stuck"}
        return reward, False, truncated, {"event": "dyno" if is_dyno else "move"}

    # ---- reference policy (baseline + web fallback) --------------------------
    def heuristic_action(self) -> int:
        """Greedy over valid_mask() (which already excludes revisits when it can).
        Only call while valid_mask().any() (stuck ends the episode)."""
        cand = self._moves(self.attached)[3]
        mask = self.valid_mask()
        best, best_a = -np.inf, 0
        for l in range(LIMBS):
            cur_y = self.pos[self.attached[l], 1]
            for s, c in enumerate(cand):
                if c < 0 or not mask[l * K + s]:
                    continue
                score = (self.pos[c, 1] - cur_y) + 0.3 * self.q[c]
                if score > best + 1e-9:
                    best, best_a = score, l * K + s
        return best_a
