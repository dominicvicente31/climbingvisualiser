"""Publish the exported climber model to the Hugging Face Hub.

    hf auth login                     # once, with a write token from huggingface.co/settings/tokens
    python scripts/publish_hf.py --repo <user>/boulder-climber --checkpoint runs/<name> [--private] [--license mit]

Uploads web/public/models/climber.onnx, climber.weights.json, climber.meta.json, a generated model card (README.md) and, with
--checkpoint, the training checkpoint (checkpoint/model.zip + train_info.json) that the next run resumes
from with `python -m climb.train --resume-hf <repo>`. It refuses to replace a hosted checkpoint unless the
new run's VAL success is higher (--force overrides), so the Hub copy only ever gets better.
The browser then loads the model from
    https://huggingface.co/<user>/boulder-climber/resolve/main/climber.onnx
(the widget fetches climber.meta.json from the same folder and rejects a model trained on another spec).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "web" / "public" / "models"
CHECKPOINT, TRAIN_INFO = "checkpoint/model.zip", "checkpoint/train_info.json"  # same paths as climb/hub.py


def hosted_val(repo: str) -> float | None:
    """VAL success of the checkpoint currently on the Hub, or None if there is none yet."""
    try:
        info = json.loads(Path(hf_hub_download(repo, TRAIN_INFO, force_download=True)).read_text())
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    return info.get("val", {}).get("success_rate")


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def model_card(repo: str, meta: dict, license_id: str) -> str:
    held, base = meta.get("heldout"), meta.get("baseline_heldout")
    results = ""
    if held:
        results = (
            "| Policy | Held-out top-out | Mean moves to top |\n| --- | --- | --- |\n"
            + (f"| Greedy heuristic | {pct(base['success_rate'])} | {base['mean_steps_to_top']:.1f} |\n" if base else "")
            + f"| This model | {pct(held['success_rate'])} | {held['mean_steps_to_top']:.1f} |\n\n"
            + f"{held['episodes']} climbs each on held-out boulders ({held.get('boulders', 'procedural')} generator), "
            "never used for training or tuning. The model was selected on a separate validation set.\n"
        )
    url = f"https://huggingface.co/{repo}/resolve/main/climber.onnx"
    return f"""---
license: {license_id}
library_name: onnx
tags:
- reinforcement-learning
- onnx
- maskable-ppo
- climbing
- threejs
---

# Boulder Climber

A small climber policy that learned to climb generated boulders with reinforcement learning
(MaskablePPO). It runs entirely in the browser with onnxruntime-web, inside the Boulder Climber widget.

## Results

{results}
## Model

- Input `obs`: float32 `[batch, {meta['obs_dim']}]`, output `logits`: float32 `[batch, {meta['n_actions']}]`.
- One action moves one limb (left hand, right hand, left foot, right foot) to one of the candidate holds.
  Invalid moves are masked in the browser with the simulator's `validMask()`, exactly as in training.
- Trained against simulator spec version **{meta['spec_version']}**: a fixed-length body (reach measured from
  shoulders and hips, feet below the hips), fall risk that rises steeply on poor holds, energy drained by move
  difficulty, fatigue, and dynos. The widget refuses a model whose `climber.meta.json` names another spec version.

## Use

```html
<div id="climber" style="height:520px"></div>
<script type="module">
  import {{ mountBoulderClimber }} from '/assets/boulder-climber.js';
  mountBoulderClimber(document.getElementById('climber'), {{
    modelUrl: '{url}',
  }});
</script>
```

Without the model the widget falls back to a greedy heuristic climber.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="<user or org>/<name>, e.g. dvicente/boulder-climber")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--license", default="mit")
    ap.add_argument("--models-dir", type=Path, default=MODELS)
    ap.add_argument("--checkpoint", type=Path, default=None, metavar="RUN_DIR",
                    help="runs/<name> with model.zip + train_info.json; uploaded so the next run can --resume-hf it")
    ap.add_argument("--force", action="store_true", help="publish even if VAL success is not higher than the hosted run's")
    args = ap.parse_args()

    onnx, meta_path = args.models_dir / "climber.onnx", args.models_dir / "climber.meta.json"
    for p in (onnx, meta_path):
        if not p.exists():
            raise SystemExit(f"missing {p}: export a model first (python -m climb.export_onnx ...)")
    meta = json.loads(meta_path.read_text())

    uploads = [(onnx, "climber.onnx"), (meta_path, "climber.meta.json")]
    weights = args.models_dir / "climber.weights.json"  # what the widget actually runs (plain JS, no onnxruntime)
    if not weights.exists():
        raise SystemExit(f"missing {weights}: re-export with climb.export_onnx (it writes .weights.json)")
    uploads.append((weights, "climber.weights.json"))
    if args.checkpoint:
        ckpt, info_path = args.checkpoint / "model.zip", args.checkpoint / "train_info.json"
        for p in (ckpt, info_path):
            if not p.exists():
                raise SystemExit(f"missing {p}: train with climb.train (it writes train_info.json)")
        info = json.loads(info_path.read_text())
        if info.get("spec_version") != meta["spec_version"]:
            raise SystemExit(f"checkpoint is spec v{info.get('spec_version')} but the ONNX is v{meta['spec_version']}")
        hosted = hosted_val(args.repo)
        new = info.get("val", {}).get("success_rate")
        if hosted is not None and not args.force and not (new is not None and new > hosted):
            raise SystemExit(f"not publishing: VAL success {new} does not beat the hosted model's {hosted} (--force to override)")
        uploads += [(ckpt, CHECKPOINT), (info_path, TRAIN_INFO)]

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    card = args.models_dir / "README.hf.md"
    card.write_text(model_card(args.repo, meta, args.license), encoding="utf-8")
    for local, remote in (*uploads, (card, "README.md")):
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=args.repo, repo_type="model")
    card.unlink()
    print(f"published: https://huggingface.co/{args.repo}")
    print(f"modelUrl:  https://huggingface.co/{args.repo}/resolve/main/climber.onnx")


if __name__ == "__main__":
    main()
