"""Baked web boulders (climb/web_boulders.py). The fixture is written by the TS bake script and checked
against generateBoulder by web/src/boulder/bake.test.ts; here we check the Python side reads the same
layout and that ClimbEnv(boulders="web") uses it."""
import base64
import json
from pathlib import Path

import numpy as np
import pytest

from climb import web_boulders
from climb.env import ClimbEnv
from climb.sim import ClimbSim
from climb.splits import TRAIN_SEEDS, VAL_SEEDS

FIXTURE = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "web_boulders_v1.json"


def _fixture_arrays():
    fx = json.loads(FIXTURE.read_text())
    rows, index, off = [], [], 0
    for b in fx["boulders"]:
        h = np.frombuffer(base64.b64decode(b["holds_f32_b64"]), dtype="<f4").reshape(-1, 7)
        assert len(h) == b["count"]
        rows.append(h)
        index.append([b["requested"], b["used"], off, b["count"]])
        off += b["count"]
    return fx, np.concatenate(rows), np.array(index, dtype=np.int32)


def _write_split(root: Path, split: str, holds, index, seed_range):
    np.save(root / f"{split}.holds.npy", holds)
    np.save(root / f"{split}.index.npy", index)
    meta = {"format": web_boulders.FORMAT, "split": split, "seed_range": list(seed_range)}
    (root / f"{split}.meta.json").write_text(json.dumps(meta))


def test_baked_set_roundtrip():
    fx, holds, index = _fixture_arrays()
    s = web_boulders.BakedSet("val", holds, index, {})
    for i, b in enumerate(fx["boulders"]):
        bo = s.get(b["requested"])
        assert bo.seed == b["used"] and bo.positions.dtype == np.float64
        np.testing.assert_array_equal(bo.positions, holds[index[i, 2] : index[i, 2] + b["count"], :3])
        assert np.allclose(np.linalg.norm(bo.normals, axis=1), 1.0, atol=1e-6)
        ClimbSim(bo.positions, bo.normals, bo.quality, rng=lambda: 1.0)  # feasible start (bake checked it in TS)


def test_env_web_mode(tmp_path):
    fx, holds, index = _fixture_arrays()
    val_index = index.copy()
    val_index[:, 0] = np.arange(VAL_SEEDS[0], VAL_SEEDS[0] + len(index))  # pretend these are val seeds
    _write_split(tmp_path, "val", holds, val_index, VAL_SEEDS)
    _write_split(tmp_path, "train", holds, index, TRAIN_SEEDS)

    env = ClimbEnv(seed_range=VAL_SEEDS, boulders="web", web_dir=tmp_path)
    _, info = env.reset(seed=0, options={"boulder_seed": VAL_SEEDS[0]})
    assert info == {"boulder_seed": int(index[0, 1]), "requested_seed": VAL_SEEDS[0]}
    with pytest.raises(KeyError):  # not baked
        env.reset(seed=0, options={"boulder_seed": VAL_SEEDS[1] - 1})

    tr = ClimbEnv(seed_range=TRAIN_SEEDS, boulders="web", web_dir=tmp_path)
    seen = {tr.reset(seed=k)[1]["requested_seed"] for k in range(20)}
    assert seen <= set(int(r) for r in index[:, 0])
    obs, *_ = tr.step(int(np.flatnonzero(tr.action_masks())[0]))
    assert np.isfinite(obs).all()


def test_seed_range_mismatch_is_rejected(tmp_path):
    _, holds, index = _fixture_arrays()
    _write_split(tmp_path, "val", holds, index, (0, 10))
    with pytest.raises(ValueError, match="seed_range"):
        web_boulders.load_web_split("val", tmp_path)


def test_procedural_is_default():
    assert ClimbEnv().web is None
    with pytest.raises(ValueError):
        ClimbEnv(seed_range=(3, 7), boulders="web")


@pytest.mark.skipif(not (web_boulders.DEFAULT_DIR / "val.meta.json").exists(), reason="web boulders not baked")
def test_real_bake_matches_fixture():
    """End to end: the .npy files from `npm run bake:boulders` agree with the TS-checked fixture."""
    fx, holds, _ = _fixture_arrays()
    s = web_boulders.load_web_split("val")
    off = 0
    for b in fx["boulders"]:
        if b["requested"] in s.row_of:
            got = s.get(b["requested"])
            want = holds[off : off + b["count"]].astype(np.float64)
            assert got.seed == b["used"]
            np.testing.assert_allclose(got.positions, want[:, :3], atol=1e-6)
            np.testing.assert_allclose(got.normals, want[:, 3:6], atol=1e-6)
            np.testing.assert_allclose(got.quality, want[:, 6], atol=1e-6)
        off += b["count"]
