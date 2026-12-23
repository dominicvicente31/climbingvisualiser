"""Loads baked scanned-rock boulders (JSON) and splits them train / held-out."""
from __future__ import annotations

from pathlib import Path

from .boulder import Boulder
from .splits import is_heldout_name


def load_split(rocks_dir: Path, heldout_frac: float = 0.2) -> tuple[list[Boulder], list[Boulder]]:
    train, held = [], []
    for f in sorted(Path(rocks_dir).glob("*.json")):
        (held if is_heldout_name(f.stem, heldout_frac) else train).append(Boulder.load(f))
    return train, held


def picker(boulders: list[Boulder]):
    """boulder_fn for ClimbEnv: deterministic pick by seed."""
    if not boulders:
        raise ValueError("no boulders to pick from")
    return lambda seed: boulders[seed % len(boulders)]
