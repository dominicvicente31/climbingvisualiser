"""Write shared/fixtures/mlp_v1.json: a small seeded network in the climber.weights.json format, some
inputs and the logits numpy computes for them. web/src/agent/mlp.test.ts checks the browser's
forward pass against it, so the format and the maths can't drift.

    python scripts/make_mlp_fixture.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "mlp_v1.json"
SIZES = [(7, 5, "tanh"), (5, 5, "tanh"), (5, 4, "linear")]  # (in, out, act), same shape family as the climber


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.astype("<f4").tobytes()).decode()


def main() -> None:
    rng = np.random.default_rng(1234)
    layers, params = [], []
    for n_in, n_out, act in SIZES:
        w = rng.normal(0, 0.6, (n_out, n_in)).astype(np.float32)
        b = rng.normal(0, 0.2, n_out).astype(np.float32)
        layers.append({"in": n_in, "out": n_out, "act": act, "w": b64(w), "b": b64(b)})
        params.append((w, b, act))
    inputs = rng.normal(0, 1, (6, SIZES[0][0])).astype(np.float32)
    outputs = []
    for x in inputs:
        h = x.astype(np.float64)
        for w, b, act in params:
            h = w.astype(np.float64) @ h + b
            if act == "tanh":
                h = np.tanh(h)
        outputs.append(h.tolist())
    weights = {"format": "mlp-v1", "spec_version": 0, "obs_dim": SIZES[0][0], "n_actions": SIZES[-1][1], "layers": layers}
    OUT.write_text(json.dumps({"weights": weights, "inputs": inputs.tolist(), "logits": outputs}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
