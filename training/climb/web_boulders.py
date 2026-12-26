"""Baked web boulders: the exact boulders the browser demo shows, loaded for training/eval.

Produced by `cd web && npm run bake:boulders` (web/scripts/bake-boulders.ts) into
assets/boulders/web/. Per split:

    <split>.holds.npy   (H, 7)  px py pz nx ny nz quality  (float32 train, float64 val/heldout)
    <split>.index.npy   (B, 4)  int32 requested_seed, used_seed, row_offset, hold_count
    <split>.meta.json   params, seed_range, dtype, skips, bake time

The demo's InfeasibleStart skip rule (seed, seed + 1, ...) is already applied by the bake:
`used_seed` is what embed.ts would show for `requested_seed`. See docs/ARCHITECTURE.md,
"Boulders: procedural vs baked web".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .boulder import Boulder
from .splits import HELDOUT_SEEDS, TRAIN_SEEDS, VAL_SEEDS

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "assets" / "boulders" / "web"
SPLIT_RANGES = {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "heldout": HELDOUT_SEEDS}
FORMAT = "web-boulders-v1"


class BakedSet:
    """One baked split, kept as the raw arrays (float32 train pool ~200 MB stays ~200 MB in RAM);
    a Boulder (float64, like make_boulder) is built per request, which costs microseconds."""

    def __init__(self, split: str, holds: np.ndarray, index: np.ndarray, meta: dict):
        self.split, self.holds, self.meta = split, holds, meta
        self.index = index.astype(np.int64)
        self.row_of = {int(r): i for i, r in enumerate(self.index[:, 0])}  # requested_seed -> row

    def __len__(self) -> int:
        return len(self.index)

    def at(self, i: int) -> Boulder:
        _, used, off, cnt = self.index[i]
        rows = np.asarray(self.holds[off : off + cnt], dtype=np.float64)
        return Boulder(int(used), rows[:, 0:3].copy(), rows[:, 3:6].copy(), rows[:, 6].copy(), "web")

    def get(self, requested_seed: int) -> Boulder:
        """The boulder the demo shows for this seed (skip rule already applied)."""
        if requested_seed not in self.row_of:
            raise KeyError(f"seed {requested_seed} not baked in split {self.split!r}")
        return self.at(self.row_of[requested_seed])


_CACHE: dict[tuple[str, str], BakedSet] = {}


def load_web_split(split: str, root: Path | None = None) -> BakedSet:
    """Loads (once per process) a baked split. Raises FileNotFoundError with the bake command if missing."""
    root = Path(root or DEFAULT_DIR)
    key = (str(root.resolve()), split)
    if key in _CACHE:
        return _CACHE[key]
    meta_path = root / f"{split}.meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} missing; run `cd web && npm run bake:boulders`")
    meta = json.loads(meta_path.read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{meta_path}: format {meta.get('format')!r}, expected {FORMAT!r}")
    if tuple(meta["seed_range"]) != tuple(SPLIT_RANGES[split]):
        raise ValueError(f"{meta_path}: seed_range {meta['seed_range']} != splits.py {SPLIT_RANGES[split]}; re-bake")
    holds = np.load(root / f"{split}.holds.npy")
    index = np.load(root / f"{split}.index.npy")
    s = BakedSet(split, holds, index, meta)
    _CACHE[key] = s
    return s


def split_for_range(seed_range: tuple[int, int]) -> str:
    for name, r in SPLIT_RANGES.items():
        if tuple(seed_range) == tuple(r):
            return name
    raise ValueError(f"seed_range {seed_range} is not a known split; web boulders exist only for {SPLIT_RANGES}")
