"""The Hugging Face Hub copy of the climber is the current best model; training builds on it.

    python -m climb.train --resume-hf domvicente31/boulder-climber --timesteps 1000000 --boulders web ...

The model repo holds the browser files (climber.onnx, climber.meta.json) plus the training checkpoint
(checkpoint/model.zip, checkpoint/train_info.json). scripts/publish_hf.py writes them.
"""
from __future__ import annotations

import json
from pathlib import Path

from .sim import SPEC

CHECKPOINT = "checkpoint/model.zip"
TRAIN_INFO = "checkpoint/train_info.json"


def fetch_checkpoint(repo: str, revision: str | None = None) -> tuple[Path, dict]:
    """Download the published checkpoint. Refuses one trained on another sim spec: its
    observation/action layout (or move rules) would not match this code."""
    from huggingface_hub import hf_hub_download

    info_path = hf_hub_download(repo, TRAIN_INFO, revision=revision)
    info = json.loads(Path(info_path).read_text())
    if info.get("spec_version") != SPEC["version"]:
        raise SystemExit(
            f"{repo} holds a spec v{info.get('spec_version')} checkpoint; this code is spec v{SPEC['version']}. "
            "Train from scratch (drop --resume-hf) and publish the new model."
        )
    model_path = hf_hub_download(repo, CHECKPOINT, revision=revision)
    return Path(model_path), info
