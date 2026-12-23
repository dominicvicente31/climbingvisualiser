# Boulder Climber

A generative 3D boulder viewer with a small climber that learns to climb it (RL), shipped to a personal website.

## Layout
- `shared/` contract between languages: `sim_spec.json` (constants), `boulder.schema.json`, `fixtures/parity_v2.json`
- `training/` Python: `climb/sim.py` (pure sim), `env.py` (gym wrapper), `train.py`, `eval.py`, `export_onnx.py`
- `web/` TypeScript + Three.js: `sim/ClimbSim.ts` (twin of sim.py), `scene/`, `climber/`, `agent/policy.ts`, `embed.ts` (public API)
- `assets/rocks/` open-source meshes + `manifest.json` (license per rock)
- `docs/` ARCHITECTURE.md, ROADMAP.md, AGENTS.md

## Invariants (do not break)
1. `sim.py` and `ClimbSim.ts` must stay identical. After any sim change: `python scripts/make_parity_fixture.py`, then `pytest` and `npm test`.
2. Constants live only in `shared/sim_spec.json`. Changing obs/action layout means bumping `version`; old ONNX models become invalid.
3. Held-out boulders are never trained or tuned on. Report held-out success rate next to the heuristic baseline.
4. Every shipped rock mesh has a license entry in `assets/rocks/manifest.json`.

## Commands
- `cd training && python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`
- `cd training && pytest` / `python -m climb.train --timesteps 500000 --out runs/v1`
- `cd web && npm install && npm run dev` / `npm test` / `npm run build:lib`

## Subagents (`.claude/agents/`)
`sim-parity-guardian`, `rl-trainer`, `rock-curator`, `web-viewer-dev`. See `docs/AGENTS.md`.
