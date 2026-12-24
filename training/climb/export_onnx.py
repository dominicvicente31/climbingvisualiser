"""Export a trained MaskablePPO policy to ONNX for the browser.

    python -m climb.export_onnx --model runs/v0/model.zip --out ../web/public/models/climber.onnx

The ONNX graph maps obs[B, OBS_DIM] -> logits[B, N_ACTIONS]. Action masking is applied in the
browser (ClimbSim.validMask), exactly as during training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from .sim import N_ACTIONS, OBS_DIM, SPEC


class _Logits(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        # MlpPolicy + FlattenExtractor: obs goes straight into the actor MLP, then the action head
        return self.policy.action_net(self.policy.mlp_extractor.forward_actor(obs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("../web/public/models/climber.onnx"))
    ap.add_argument("--heldout-json", type=Path, default=None, help="runs/<x>/heldout.json to embed in metadata")
    ap.add_argument("--baseline-json", type=Path, default=None,
                    help="heuristic held-out eval (python -m climb.eval --split heldout) to show next to the model")
    args = ap.parse_args()

    model = MaskablePPO.load(args.model, device="cpu")
    net = _Logits(model.policy).eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, OBS_DIM)
    torch.onnx.export(
        net, dummy, str(args.out), input_names=["obs"], output_names=["logits"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    meta = {"spec_version": SPEC["version"], "obs_dim": OBS_DIM, "n_actions": N_ACTIONS}
    if args.heldout_json:
        meta["heldout"] = json.loads(args.heldout_json.read_text())
    if args.baseline_json:
        meta["baseline_heldout"] = json.loads(args.baseline_json.read_text())
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
