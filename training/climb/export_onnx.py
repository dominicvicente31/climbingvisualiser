"""Export a trained MaskablePPO policy to ONNX for the browser.

    python -m climb.export_onnx --model runs/v0/model.zip --out ../web/public/models/climber.onnx

The ONNX graph maps obs[B, OBS_DIM] -> logits[B, N_ACTIONS]. Action masking is applied in the
browser (ClimbSim.validMask), exactly as during training. climber.weights.json beside it holds the same
actor MLP as plain weights: the widget runs that directly (no onnxruntime) and only falls back to ONNX.
"""
from __future__ import annotations

import argparse
import base64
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


def mlp_weights(policy) -> dict:
    """The actor MLP as plain weights, for the browser's dependency-free forward pass
    (web/src/agent/mlp.ts). Same network the ONNX graph exports: Linear+Tanh layers, then the
    linear action head. Weights are float32, row-major [out, in], base64."""
    layers, act = [], None
    for m in policy.mlp_extractor.policy_net:
        if isinstance(m, torch.nn.Linear):
            layers.append({"w": m.weight, "b": m.bias, "act": "linear"})
        elif isinstance(m, torch.nn.Tanh) and layers:
            layers[-1]["act"] = "tanh"
        else:
            raise SystemExit(f"unsupported actor layer {m!r}: extend mlp_weights and web/src/agent/mlp.ts")
    layers.append({"w": policy.action_net.weight, "b": policy.action_net.bias, "act": "linear"})

    def b64(t):
        return base64.b64encode(t.detach().cpu().numpy().astype("<f4").tobytes()).decode()

    return {
        "format": "mlp-v1",
        "spec_version": SPEC["version"],
        "obs_dim": OBS_DIM,
        "n_actions": N_ACTIONS,
        "layers": [
            {"in": l["w"].shape[1], "out": l["w"].shape[0], "act": l["act"], "w": b64(l["w"]), "b": b64(l["b"])}
            for l in layers
        ],
    }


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
    args.out.with_suffix(".weights.json").write_text(json.dumps(mlp_weights(model.policy)))
    print("wrote", args.out, "+ .meta.json + .weights.json")


if __name__ == "__main__":
    main()
