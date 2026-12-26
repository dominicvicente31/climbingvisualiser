"""Evaluate a policy on held-out boulders. Works for a trained model or the heuristic baseline."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .env import ClimbEnv
from .splits import HELDOUT_SEEDS, VAL_SEEDS


def evaluate(model, n_episodes: int = 100, seed_range=HELDOUT_SEEDS, boulder_fn=None, boulders: str = "procedural") -> dict:
    """model=None -> heuristic baseline from sim.py. boulders="web" -> baked demo boulders (env.py)."""
    env = ClimbEnv(seed_range=seed_range, boulder_fn=boulder_fn, boulders=boulders)
    topouts, steps_to_top, returns, endings = 0, [], [], Counter()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        done, ret, n = False, 0.0, 0
        while not done:
            if model is None:
                a = env.sim.heuristic_action()
            else:
                a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, r, term, trunc, info = env.step(int(a))
            ret += r
            n += 1
            done = term or trunc
        returns.append(ret)
        endings[info.get("event") if term else "timeout"] += 1
        if info.get("event") == "topout":
            topouts += 1
            steps_to_top.append(n)
    return {
        "episodes": n_episodes,
        "success_rate": topouts / n_episodes,
        "mean_steps_to_top": float(np.mean(steps_to_top)) if steps_to_top else None,
        "mean_return": float(np.mean(returns)),
        "boulders": boulders,
        "endings": dict(sorted(endings.items())),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=None, help="omit for heuristic baseline")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--split", choices=["val", "heldout"], default="heldout", help="tune on val, report heldout")
    ap.add_argument("--boulders", choices=["procedural", "web"], default="procedural",
                    help="web = boulders baked from the browser demo (cd web && npm run bake:boulders)")
    args = ap.parse_args()
    m = None
    if args.model:
        from sb3_contrib import MaskablePPO

        m = MaskablePPO.load(args.model)
    seeds = VAL_SEEDS if args.split == "val" else HELDOUT_SEEDS
    print(json.dumps(evaluate(m, args.episodes, seed_range=seeds, boulders=args.boulders), indent=2))
