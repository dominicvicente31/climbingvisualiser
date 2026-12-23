# Architecture

## Goal
A website widget: a generated 3D boulder with a small climber that has learned to climb it. Visitors generate new boulders and watch the policy attempt them.

## System diagram

```
                 ┌─────────────────────── shared/ ───────────────────────┐
                 │ sim_spec.json   boulder.schema.json   fixtures/parity │
                 └───────────┬──────────────────────────────┬────────────┘
                             │                              │
        ┌────────────────────▼───────────┐      ┌───────────▼─────────────────────┐
        │ training/ (Python)             │      │ web/ (TypeScript, Three.js)     │
        │  boulder.py  procedural + mesh │      │  boulder/generator.ts  mesh+holds│
        │  sim.py      pure simulation   │ twin │  sim/ClimbSim.ts       pure sim │
        │  env.py      gym wrapper       │◀────▶│  agent/policy.ts   ONNX|heuristic│
        │  train.py    MaskablePPO       │      │  scene/ climber/   rendering    │
        │  eval.py     held-out metrics  │      │  embed.ts   mountBoulderClimber │
        │  export_onnx.py ───────────────┼─────▶│  public/models/climber.onnx     │
        └────────────────────────────────┘      └─────────────────────────────────┘
                     ▲
        assets/rocks/ (manifest.json + raw → baked JSON)
```

## Key decisions

1. **The simulator sees holds, not meshes.** A boulder is a list of `(position, normal, quality)`. Meshes are only for rendering. This keeps training fast (thousands of steps/sec), and lets procedural boulders and scanned rocks share one path. Hold detection is the only place a mesh matters.
2. **Abstract climber first, physics later.** One action moves one limb to one of the K nearest free holds. A physics humanoid is a separate, optional upgrade behind the same `Policy` interface.
3. **Two sims, one contract.** The browser needs to compute observations and apply moves, so the sim exists in Python (training) and TypeScript (inference). Drift is the main risk, so: constants live in `shared/sim_spec.json`, and a fixture generated from Python is replayed by a TS test. CI should fail on any mismatch.
4. **Action masking at inference.** The model exports raw logits; the browser masks invalid reaches with `ClimbSim.validMask()` exactly as training did.
5. **ONNX in the browser.** No server, no GPU, nothing to host except static files. onnxruntime-web is lazy-loaded only when a model URL is given.
6. **Honest evaluation.** Held-out boulders (seed range or file-name hash) are never trained or tuned on. The headline number is held-out success rate vs the heuristic baseline.
7. **License discipline.** Every scanned rock needs a manifest entry; the ingest script refuses anything else.

## Data contracts

| Contract | Defined in | Producers | Consumers |
|---|---|---|---|
| Sim constants + obs/action layout (versioned) | `shared/sim_spec.json` | you | `sim.py`, `ClimbSim.ts` |
| Boulder JSON | `shared/boulder.schema.json` | `boulder.py`, `bake_boulders.py`, `ingest_meshes.py` | `ClimbSim.ts`, `dataset.py` |
| Policy file | `climber.onnx` (`obs[B,69] -> logits[B,32]`) + `climber.meta.json` | `export_onnx.py` | `policy.ts` |
| Parity fixture | `shared/fixtures/parity_v2.json` | `make_parity_fixture.py` | `pytest`, `vitest` |

## Embedding in your website

`npm run build:lib` produces `web/dist-lib/boulder-climber.js` (+ css). On any site:

```html
<div id="climber" style="height:520px"></div>
<script type="module">
  import { mountBoulderClimber } from '/assets/boulder-climber.js';
  mountBoulderClimber(document.getElementById('climber'), { modelUrl: '/models/climber.onnx' });
</script>
```
In React/Next: call `mountBoulderClimber` in `useEffect` and return the handle's `dispose` as the cleanup. Note the lib build emits a lazy onnxruntime chunk (large); it only loads when `modelUrl` resolves, and you can self-host the `.wasm` files for production.

## Known simplifications (intentional for v0)
- Procedural hold placement in Python (ellipsoid dome) and TS (displaced icosphere) differ. Fine because training and the viewer can share baked boulders (`bake_boulders.py`); unify later with mesh-based hold detection in both.
- Falls are probabilistic (hold quality + stability), not physical.
- The climber is a stick figure; limb motion is eased, not IK.

## Risks
| Risk | Mitigation |
|---|---|
| Sim drift between Python and TS | Shared spec + parity test in CI + `sim-parity-guardian` |
| RL does not beat the heuristic | Baseline is always reported; tune reward/curriculum; masking is already on |
| Policy memorizes boulders | Seeded infinite procedural set + held-out evaluation |
| Mesh licensing | Manifest-gated ingest, `ATTRIBUTION.md` shown on the site |
| Large wasm payload | Lazy import, cache headers, show heuristic until model loads |
