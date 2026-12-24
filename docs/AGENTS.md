# Agents and connections

"Agent" means two things in this project. Both are covered here.

## 1. The climber (the RL agent)

| Stage | Algorithm | Why |
|---|---|---|
| v0 (scaffolded) | MaskablePPO over a discrete "move limb L to nearby hold S" action | Invalid reaches are masked, so no samples are wasted; exports cleanly to ONNX |
| v1 | Same, trained on a curriculum (easy to hard boulders) plus scanned rocks | Generalization is the point of the project |
| v2 (optional) | Physics humanoid (MuJoCo) with a continuous-control policy (SAC/PPO) | Impressive, but weeks of tuning. Only after v0/v1 ship |
| Baselines | Greedy heuristic (`sim.heuristic_action`), random-valid | A model that does not beat these is not a result |

Do not start with a physics humanoid. The abstract hold-to-hold climber gets you a working, shippable demo; physics is a later upgrade behind the same `Policy` interface (`web/src/agent/policy.ts`).

## 2. Claude Code subagents (`.claude/agents/`)

These are development helpers, scoped to the parts of the repo that are easy to break.

| Agent | Owns | Why it exists |
|---|---|---|
| `sim-parity-guardian` | `shared/`, `sim.py` vs `ClimbSim.ts` | The Python and TS sims must match exactly or the browser policy misbehaves. This is the highest-risk seam in the project |
| `rl-trainer` | `training/` experiments | Runs one-change-at-a-time experiments, enforces the held-out split, always reports the baseline |
| `rock-curator` | `assets/rocks/` | Finds open-source rock meshes, checks licenses, ingests and filters them |
| `web-viewer-dev` | `web/` | Rendering, animation, embed API, performance; verifies by screenshot |

Typical flows:
- Reward change: `rl-trainer` proposes it, edits `sim_spec.json`/`sim.py`, then hands off to `sim-parity-guardian` before any export.
- New rock set: `rock-curator` ingests, `rl-trainer` retrains and evaluates on held-out rocks, `web-viewer-dev` ships the new ONNX.

## 3. Connections (`.mcp.json`)

| Connection | Use |
|---|---|
| Playwright MCP | `web-viewer-dev` loads the built site in a real browser, screenshots it, checks console errors |
| Context7 | Up-to-date Three.js / onnxruntime-web / sb3-contrib docs while coding (these APIs change often) |
| GitHub | PRs, CI status, releases. Needs `GITHUB_PERSONAL_ACCESS_TOKEN` in your environment |

Worth adding later:
- **Hugging Face Hub** (hosted MCP at huggingface.co/mcp): publish the ONNX model and baked rock dataset with a model card, and link it from your portfolio.
- **Weights & Biases** or TensorBoard (already wired via `--out runs/x/tb`) for experiment tracking once you have more than a handful of runs.
- **GitHub Actions** (not an MCP): run `pytest` and `npm test` on every push so parity cannot silently break.

## 4. Runtime connections (system, not agents)

```
Python training ──(ONNX file + meta.json)──▶ web/public/models/climber.onnx ──▶ browser (onnxruntime-web)
Python baker    ──(boulder JSON)──────────▶ web/public/boulders/*.json      ──▶ ClimbSim
shared/sim_spec.json ──▶ both sims        shared/fixtures/parity_v5.json ──▶ both test suites
```
