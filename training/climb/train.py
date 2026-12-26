"""Train a MaskablePPO climber.

    python -m climb.train --timesteps 500000 --out runs/v0
Build on the published best model:  --resume-hf domvicente31/boulder-climber
Optionally mix in scanned rocks:   --rocks-dir ../assets/rocks/baked
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from .dataset import load_split, picker
from .env import ClimbEnv
from .eval import evaluate
from .hub import fetch_checkpoint
from .sim import SPEC
from .splits import HELDOUT_SEEDS, TRAIN_SEEDS, VAL_SEEDS


def make_env(boulder_fn=None, boulders="procedural"):
    env = ClimbEnv(seed_range=TRAIN_SEEDS, boulder_fn=boulder_fn, boulders=boulders)
    return ActionMasker(env, lambda e: e.unwrapped.action_masks())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("runs/v0"))
    ap.add_argument("--rocks-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vec", choices=["dummy", "subproc"], default="dummy")
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--resume", type=Path, default=None, help="model.zip to keep training for --timesteps more")
    ap.add_argument("--resume-hf", default=None, metavar="REPO",
                    help="keep training the checkpoint published on the Hugging Face Hub (e.g. domvicente31/boulder-climber)")
    ap.add_argument("--val-episodes", type=int, default=1000)
    ap.add_argument("--heldout", action="store_true",
                    help="also evaluate held-out; only for the final, already-selected model")
    ap.add_argument("--boulders", choices=["procedural", "web"], default="procedural",
                    help="web = train on the baked demo boulder pool and evaluate on baked val "
                         "(cd web && npm run bake:boulders)")
    args = ap.parse_args()
    if args.rocks_dir and args.boulders == "web":
        ap.error("--rocks-dir and --boulders web are mutually exclusive")
    if args.resume and args.resume_hf:
        ap.error("--resume and --resume-hf are mutually exclusive")
    torch.set_num_threads(args.torch_threads)
    args.out.mkdir(parents=True, exist_ok=True)

    boulder_fn, eval_fn = None, None
    if args.rocks_dir:
        train, held = load_split(args.rocks_dir)
        print(f"scanned rocks: {len(train)} train / {len(held)} held-out")
        boulder_fn, eval_fn = picker(train), (picker(held) if held else None)

    venv = make_vec_env(lambda: make_env(boulder_fn, args.boulders), n_envs=args.n_envs, seed=args.seed,
                         vec_env_cls=SubprocVecEnv if args.vec == "subproc" else None)
    resume_path, parent = args.resume, str(args.resume) if args.resume else None
    if args.resume_hf:
        resume_path, hub_info = fetch_checkpoint(args.resume_hf)
        parent = f"hf:{args.resume_hf}"
        print(f"resuming {parent}: {hub_info.get('total_timesteps')} steps, val {hub_info.get('val', {}).get('success_rate')}")
    if resume_path:
        model = MaskablePPO.load(resume_path, env=venv, device="cpu", tensorboard_log=str(args.out / "tb"))
    else:
        model = MaskablePPO("MlpPolicy", venv, verbose=1, seed=args.seed, tensorboard_log=str(args.out / "tb"))
    model.learn(total_timesteps=args.timesteps, reset_num_timesteps=resume_path is None)
    model.save(args.out / "model")

    val = evaluate(model, n_episodes=args.val_episodes, seed_range=VAL_SEEDS, boulders=args.boulders)
    print("VAL:", val)
    (args.out / "val.json").write_text(json.dumps(val, indent=2))
    # what scripts/publish_hf.py uploads beside the checkpoint, and what --resume-hf checks
    info = {"spec_version": SPEC["version"], "total_timesteps": int(model.num_timesteps),
            "boulders": args.boulders, "resumed_from": parent, "val": val}
    (args.out / "train_info.json").write_text(json.dumps(info, indent=2))

    if not args.heldout:  # selection happens on val; held-out is looked at once, for the chosen model
        return
    stats = evaluate(model, n_episodes=200, seed_range=HELDOUT_SEEDS, boulder_fn=eval_fn,
                     boulders=args.boulders)
    print("HELD-OUT:", stats)
    (args.out / "heldout.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
