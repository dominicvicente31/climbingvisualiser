import numpy as np

from climb.boulder import make_boulder
from climb.env import ClimbEnv
from climb.sim import ClimbSim, N_ACTIONS, OBS_DIM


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


def test_deterministic_given_rng():
    a, b = _sim(3), _sim(3)
    for _ in range(10):
        act = a.heuristic_action()
        assert a.step(act)[0] == b.step(act)[0]
