import numpy as np

from climb.boulder import make_boulder
from climb.env import ClimbEnv
from climb.sim import K, LIMB_MAX, LIMB_MIN, LIMBS, SPEC, ClimbSim, N_ACTIONS, OBS_DIM


def _sim(seed=1, rng=lambda: 1.0):
    b = make_boulder(seed)
    return ClimbSim(b.positions, b.normals, b.quality, rng)


def test_obs_shape_and_finite():
    o = _sim().observation()
    assert o.shape == (OBS_DIM,) and np.isfinite(o).all()


def test_valid_mask_shape_and_some_valid():
    m = _sim().valid_mask()
    assert m.shape == (N_ACTIONS,) and m.any()


def test_heuristic_makes_progress_without_falls():
    wins = 0
    for seed in range(20):
        s = _sim(seed)
        for _ in range(200):
            _, term, trunc, info = s.step(s.heuristic_action())
            if term or trunc:
                wins += info["event"] == "topout"
                break
    assert wins >= 10, f"heuristic topped out only {wins}/20 boulders; sim or spec is too hard"


def test_env_api():
    env = ClimbEnv()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, r, term, trunc, _ = env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert env.observation_space.contains(obs)


def _expect_feasible(s: ClimbSim):
    """Independent re-check of the pose (does not call pose_feasible)."""
    f = s.body_frame()
    rc = []
    for l in range(LIMBS):
        p = s.pos[s.attached[l]]
        d = float(np.linalg.norm(p - f["anchors"][l]))
        assert LIMB_MIN[l] - 1e-8 <= d <= LIMB_MAX[l] + 1e-8, (l, d)
        rc.append(float((p - f["com"]) @ f["right"]))
    assert rc[0] <= rc[1] + SPEC["cross_tol"] and rc[2] <= rc[3] + SPEC["cross_tol"]


def test_every_pose_of_heuristic_climbs_is_feasible():
    poses = 0
    for seed in range(20):
        s = _sim(seed)
        _expect_feasible(s)
        for _ in range(200):
            assert s.valid_mask().any()
            _, term, trunc, info = s.step(s.heuristic_action())
            assert info["event"] != "invalid"
            poses += 1
            if info["event"] == "stuck":
                break
            _expect_feasible(s)
            if term or trunc:
                break
    assert poses > 100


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
