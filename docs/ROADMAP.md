# Roadmap

Each phase ends with something demoable.

## Phase 0: scaffold (done)
- [x] Shared sim spec, Python sim + gym env, TS twin, parity test
- [x] MaskablePPO training, held-out eval, ONNX export verified against PyTorch
- [x] Three.js viewer: procedural boulder, holds, stick-figure climber, heuristic fallback
- [x] `mountBoulderClimber()` embed API + library build

## Phase 1: first trained climber (done)
- [x] Train 500k+ steps; beat heuristic on held-out boulders (spec v5: 74.5% vs 62.0% on held-out demo boulders)
- [x] Reward/difficulty tuning (one change per run; see `training/EXPERIMENTS.md`)
- [x] Export, drop `climber.onnx` into `web/public/models/`, confirm the badge says "trained policy"
- [x] Show a held-out success-rate stat in the UI (read `climber.meta.json`)
- [x] Train and evaluate on the exact boulders the demo shows (`--boulders web`)

## Phase 2: real rocks (≈1-2 weeks)
- [ ] Collect 30+ licensed meshes (`rock-curator`), fill `manifest.json`
- [ ] Replace v0 hold sampling with curvature-based hold detection
- [ ] Retrain on scanned + procedural; evaluate on held-out scanned rocks
- [ ] Render the real mesh in the viewer instead of the procedural one

## Phase 3: polish for the website
- [ ] Limb reach arcs (fall animation, camera follow and the dyno arc are done)
- [ ] Difficulty slider, "watch it fail then succeed" replay
- [ ] Mobile performance (panel collapses on phones; reduced motion and lazy-loaded wasm are done)
- [ ] Host model on Hugging Face; link from portfolio; write a short project page with the held-out results

## Phase 4 (stretch): physics humanoid
- [ ] MuJoCo humanoid + contact holds, curriculum, continuous-control policy
- [ ] Same `Policy` interface in the browser, or pre-rendered replays if inference is too heavy
