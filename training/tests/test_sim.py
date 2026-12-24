import numpy as np

from climb.boulder import make_boulder
from climb.env import ClimbEnv
import pytest

from climb.sim import H, K, LIMB_MAX, LIMB_MIN, LIMBS, SPEC, ClimbSim, InfeasibleStart, N_ACTIONS, OBS_DIM


def _sim(seed=1, rng=lambda: 1.0):
    b = make_boulder(seed)
    return ClimbSim(b.positions, b.normals, b.quality, rng)


def test_obs_shape_and_finite():
    o = _sim().observation()
    assert o.shape == (OBS_DIM,) and np.isfinite(o).all()


def test_valid_mask_shape_and_some_valid():
    m = _sim().valid_mask()
    assert m.shape == (N_ACTIONS,) and m.any()


def test_env_api():
    env = ClimbEnv()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, r, term, trunc, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert env.observation_space.contains(obs)


def test_mask_is_per_limb_and_matches_step():
    s = _sim(2)
    m = s.valid_mask()
    assert not (m.reshape(LIMBS, K) == m.reshape(LIMBS, K)[0]).all(), "mask should differ between limbs"
    bad = int(np.flatnonzero(~m)[0])
    before = list(s.attached)
    r, term, _, info = s.step(bad)
    assert info["event"] == "invalid" and r == SPEC["invalid_penalty"] and not term and s.attached == before


def test_body_frame_orthonormal_and_left_is_left():
    f = _sim(4).body_frame()
    for k in ("forward", "up", "right"):
        assert abs(np.linalg.norm(f[k]) - 1) < 1e-9
    assert abs(f["forward"] @ f["up"]) < 1e-9 and abs(f["right"] @ f["up"]) < 1e-9
    assert (f["anchors"][1] - f["anchors"][0]) @ f["right"] > 0  # RH shoulder is on the right


def test_deterministic_given_rng():
    a, b = _sim(3), _sim(3)
    for _ in range(10):
        act = a.heuristic_action()
        assert a.step(act)[0] == b.step(act)[0]


def _expect_feasible(s: ClimbSim):
    """Independent re-check of the pose (does not call pose_feasible), including the foot rule."""
    f = s.body_frame()
    rc = []
    for l in range(LIMBS):
        p = s.pos[s.attached[l]]
        d = float(np.linalg.norm(p - f["anchors"][l]))
        assert LIMB_MIN[l] - 1e-8 <= d <= LIMB_MAX[l] + 1e-8, (l, d)
        if l >= 2:
            below = float((p - f["anchors"][l]) @ f["up"])
            assert below <= -SPEC["body"]["foot_below_hip"] * H + 1e-8, (l, below)
        rc.append(float((p - f["com"]) @ f["right"]))
    assert rc[0] <= rc[1] + SPEC["cross_tol"] and rc[2] <= rc[3] + SPEC["cross_tol"]


def _anchor_dist(s: ClimbSim, l: int, hold: int) -> float:
    return float(np.linalg.norm(s.pos[hold] - s.body_frame()["anchors"][l]))


def _difficulty(s: ClimbSim, l: int, hold: int, dyno: bool) -> float:
    """Independent copy of the difficulty formula in the spec."""
    if dyno:
        return 1.0
    r = _anchor_dist(s, l, hold) / LIMB_MAX[l]
    v = SPEC["diff_w_reach"] * r * r + SPEC["diff_w_hold"] * (1 - s.q[hold]) + SPEC["diff_w_steep"] * max(0.0, -s.nrm[hold][1])
    return min(1.0, max(0.0, v))


def _climbs(n=20):
    for seed in range(n):
        try:
            yield seed, _sim(seed)
        except InfeasibleStart:
            continue


def test_every_pose_of_heuristic_climbs_is_feasible():
    poses = 0
    for seed, s in _climbs():
        _expect_feasible(s)
        for _ in range(200):
            assert s.valid_mask().any()
            _, term, trunc, info = s.step(s.heuristic_action())
            assert info["event"] != "invalid"
            poses += 1
            if info["event"] == "stuck":
                break
            _expect_feasible(s)  # also true after fall / dyno_fail / pumped: the pose is unchanged
            if term or trunc:
                break
    assert poses > 100


def test_feet_never_dyno_and_dyno_needs_hand_beyond_static_within_dyno_reach_and_energy_accounting():
    dynos = statics = 0
    for seed, s in _climbs():
        for _ in range(200):
            cand = s.candidates(s.com())
            for a in range(N_ACTIONS):
                kind = s.move_kind(a)
                if kind is None:
                    continue
                l = a // K
                d = _anchor_dist(s, l, cand[a % K])
                if kind == "dyno":
                    assert l < 2, "feet never dyno"
                    assert LIMB_MAX[l] < d <= SPEC["dyno_reach_factor"] * LIMB_MAX[l] + 1e-9
                else:
                    assert d <= LIMB_MAX[l] + 1e-8
            a = s.heuristic_action()
            l, target = a // K, cand[a % K]
            is_dyno = s.move_kind(a) == "dyno"
            dmove = _difficulty(s, l, target, is_dyno)
            e0 = s.energy
            _, term, trunc, info = s.step(a)
            assert 0.0 <= s.energy <= 1.0
            if info["event"] in ("move", "dyno", "topout", "stuck"):
                cost = SPEC["energy_dyno_base"] + SPEC["energy_dyno_diff"] * dmove if is_dyno else SPEC["energy_move_base"] + SPEC["energy_move_diff"] * dmove
                q = float(np.mean(s.q[s.attached]))
                assert abs(s.energy - min(1.0, max(0.0, e0 - cost + SPEC["energy_regen"] * q))) < 1e-9
                dynos += is_dyno
                statics += not is_dyno
            if term or trunc:
                break
    assert statics > 50 and dynos > 0


def test_pumped_path():
    s = _sim(3)
    s.energy = 0.001
    before = list(s.attached)
    r, term, _, info = s.step(s.heuristic_action())
    assert info["event"] == "pumped" and term and r == SPEC["fall_penalty"] and s.energy == 0.0 and s.attached == before


def test_dyno_landing_failure_uses_second_draw():
    for seed, s in _climbs():
        draws = [1.0, 0.0]  # fall check passes, landing check fails
        s.rng = lambda: draws.pop(0) if draws else 1.0
        for _ in range(200):
            a = s.heuristic_action()
            if s.move_kind(a) == "dyno":
                _, term, _, info = s.step(a)
                assert info["event"] == "dyno_fail" and term
                return
            s.rng = lambda: 1.0
            _, term, trunc, _ = s.step(a)
            if term or trunc:
                break
            draws[:] = [1.0, 0.0]
            s.rng = lambda: draws.pop(0) if draws else 1.0
    raise AssertionError("no dyno found on 20 boulders")


def test_observation_layout_energy_steps_and_sentinels():
    s = _sim(3)
    s.step(s.heuristic_action())
    o = s.observation()
    assert o.shape == (OBS_DIM,) and OBS_DIM == 15 + 13 * K
    assert abs(o[12 + 13 * K] - s.energy) < 1e-6 and abs(o[13 + 13 * K] - s.steps / SPEC["max_steps"]) < 1e-6
    cand = s.candidates(s.com())
    assert len(cand) == K == SPEC["k_near"] + SPEC["k_far"] + SPEC["k_foot"]
    for slot, c in enumerate(cand):
        if c < 0:
            assert o[12 + 3 * slot : 15 + 3 * slot].tolist() == [0, 0, 0] and o[12 + 3 * K + slot] == 0
            assert not s.valid_mask().reshape(LIMBS, K)[:, slot].any()
        assert len(set(c for c in cand if c >= 0)) == len([c for c in cand if c >= 0]), "a hold appears in two slots"


@pytest.mark.xfail(strict=False, reason="v5 defaults: heuristic with fall/dyno_fail randomness OFF but energy ON tops out < 50%; see docs/ARCHITECTURE.md")
def test_heuristic_topout_rate_with_energy_on_and_randomness_off():
    wins = n = 0
    for seed, s in _climbs(20):
        n += 1
        for _ in range(200):
            _, term, trunc, info = s.step(s.heuristic_action())
            if term or trunc:
                wins += info["event"] == "topout"
                break
    print(f"heuristic topout (randomness off, energy on): {wins}/{n}")
    assert wins >= n / 2
