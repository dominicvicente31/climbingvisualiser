import json
import sys
import types

import pytest

from climb import hub
from climb.sim import SPEC


def _fake_hub(monkeypatch, tmp_path, spec_version):
    """Stand-in for huggingface_hub.hf_hub_download that serves a local checkpoint (no network)."""
    (tmp_path / "checkpoint").mkdir()
    (tmp_path / hub.TRAIN_INFO).write_text(json.dumps({"spec_version": spec_version, "total_timesteps": 10}))
    (tmp_path / hub.CHECKPOINT).write_bytes(b"zip")
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda repo, filename, revision=None: str(tmp_path / filename)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)


def test_fetch_checkpoint_returns_model_and_info(monkeypatch, tmp_path):
    _fake_hub(monkeypatch, tmp_path, SPEC["version"])
    path, info = hub.fetch_checkpoint("someone/boulder-climber")
    assert path.name == "model.zip" and info["total_timesteps"] == 10


def test_fetch_checkpoint_refuses_other_spec_version(monkeypatch, tmp_path):
    _fake_hub(monkeypatch, tmp_path, SPEC["version"] - 1)
    with pytest.raises(SystemExit, match="spec v"):
        hub.fetch_checkpoint("someone/boulder-climber")
