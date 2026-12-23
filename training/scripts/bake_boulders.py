"""Bake procedural boulders to JSON so the web viewer can load exactly what Python trained on.

    python scripts/bake_boulders.py --seeds 1000000 1000001 1000002 --out ../web/public/boulders
"""
import argparse
from pathlib import Path

from climb.boulder import make_boulder

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[1_000_000, 1_000_001, 1_000_002])
ap.add_argument("--out", type=Path, default=Path("../web/public/boulders"))
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
for s in args.seeds:
    make_boulder(s).save(args.out / f"procedural-{s}.json")
    print("baked", s)
