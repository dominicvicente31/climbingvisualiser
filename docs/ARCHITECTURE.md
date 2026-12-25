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
2. **Abstract climber first, physics later.** One action moves one limb to one of the K candidate holds (spec v5: near, high and foot-zone slots), if the resulting body pose is feasible (see "Feasible moves"). A physics humanoid is a separate, optional upgrade behind the same `Policy` interface.
3. **Two sims, one contract.** The browser needs to compute observations and apply moves, so the sim exists in Python (training) and TypeScript (inference). Drift is the main risk, so: constants live in `shared/sim_spec.json`, and a fixture generated from Python is replayed by a TS test. CI should fail on any mismatch.
4. **Action masking at inference.** The model exports raw logits; the browser masks invalid moves with the per-limb `ClimbSim.validMask()` exactly as training did.
5. **The policy runs in plain JS.** No server, no GPU, no wasm. The actor is a small MLP (327 -> 64 tanh -> 64 tanh -> 96), so export writes its weights to `climber.weights.json` (~170 KB, float32 base64) beside `climber.onnx`, and `web/src/agent/mlp.ts` runs the forward pass directly; export checks it matches ONNX to ~5e-6 and `mlp.test.ts` checks the maths against a numpy fixture (`shared/fixtures/mlp_v1.json`, `scripts/make_mlp_fixture.py`). onnxruntime-web is only a fallback for a model published without weights; the library build loads it from jsDelivr (pinned 1.31.1, single-threaded) so `dist-lib` never bundles it.
6. **Honest evaluation.** Held-out boulders (seed range or file-name hash) are never trained or tuned on. The headline number is held-out success rate vs the heuristic baseline.
7. **License discipline.** Every scanned rock needs a manifest entry; the ingest script refuses anything else.

## Data contracts

| Contract | Defined in | Producers | Consumers |
|---|---|---|---|
| Sim constants + obs/action layout (versioned) | `shared/sim_spec.json` | you | `sim.py`, `ClimbSim.ts` |
| Boulder JSON | `shared/boulder.schema.json` | `boulder.py`, `bake_boulders.py`, `ingest_meshes.py` | `ClimbSim.ts`, `dataset.py` |
| Policy file | `climber.onnx` (`obs[B,327] -> logits[B,96]`) + `climber.meta.json` | `export_onnx.py` | `policy.ts` |
| Parity fixture | `shared/fixtures/parity_v5.json` | `make_parity_fixture.py` | `pytest`, `vitest` |
| Baked web boulders (holds only, `.npy`) | `web/scripts/bake-boulders.ts` header | `npm run bake:boulders` | `climb/web_boulders.py` |
| Web boulder fixture | `shared/fixtures/web_boulders_v1.json` | `npm run bake:boulders -- --fixture ...` | `bake.test.ts`, `test_web_boulders.py` |

## Boulders: procedural vs baked web

There are two boulder generators. `training/climb/boulder.py` `make_boulder` (a lumpy ellipsoid dome) is what training has used so far; `web/src/boulder/generator.ts` `generateBoulder` (a displaced icosphere with area-weighted hold sampling) is what the demo shows. They do not produce the same holds: on the 200 val seeds the web boulders are taller (mean max hold height 1.30 vs 1.11, 90th-percentile hold height 1.18 vs 0.98), start higher off the ground (lowest hold 0.09 vs -0.01), and have much less spread in hold quality (sd 0.10 vs 0.23, same 0.60 mean).

To train and evaluate on the demo's own boulders, `cd web && npm run bake:boulders` (`web/scripts/bake-boulders.ts`, about 5 minutes) calls `generateBoulder({ ...DEFAULT_PARAMS, seed })` exactly as `embed.ts` does and writes holds only to `assets/boulders/web/` (git-ignored):

| File | Content |
|---|---|
| `<split>.holds.npy` | `(H, 7)` rows `px py pz nx ny nz quality`; float32 for `train`, float64 for `val`/`heldout` (exactly what the demo simulates) |
| `<split>.index.npy` | `(B, 4)` int32 `requested_seed, used_seed, row_offset, hold_count` |
| `<split>.meta.json` | `format: web-boulders-v1`, params, `seed_range`, dtype, skipped seeds, bake time |

Splits: all of `VAL_SEEDS` and `HELDOUT_SEEDS` (200 each), and a train pool of 15,000 seeds evenly spread over `TRAIN_SEEDS` (197 MB; 20,000 would be 263 MB). The seed ranges are copied from `splits.py`, and the loader refuses a meta whose `seed_range` differs.

**Skip rule.** The bake applies `embed.ts`'s InfeasibleStart rule (try seed, seed + 1, ... with the TS `ClimbSim`) and records `used_seed`, so Python never regenerates or skips: a lookup by `requested_seed` returns the boulder the demo shows for that seed. (For the current spec, none of the 15,400 baked seeds needed a skip, and none of the float32 train boulders became infeasible in Python.) If one ever does, `ClimbEnv` redraws from the pool (train) or moves to seed + 1 (val/heldout).

**Python.** `climb/web_boulders.py` `load_web_split(split)` loads the arrays once per process and builds a float64 `Boulder` per request (about 0.01 ms). `ClimbEnv(boulders="web")` takes the split from `seed_range`. For the train split it draws a pool index uniformly with `np_random`; for val/heldout it draws a seed in the range, as procedural mode does, and looks it up. `train.py` and `eval.py` take `--boulders web|procedural` (default `procedural`). Env reset is about 3 ms with web boulders, against 68 ms procedural (54 ms of that is `make_boulder`).

**Parity.** `shared/fixtures/web_boulders_v1.json` holds two baked val seeds in the float32 layout. `web/src/boulder/bake.test.ts` regenerates them and compares every value to within 1e-6, and `training/tests/test_web_boulders.py` reads the same fixture, checks the env's web mode, and, when a bake is present, checks that the `.npy` files agree with it. After any change to the generator or `DEFAULT_PARAMS`, re-bake and regenerate the fixture (`npm run bake:boulders -- --fixture ../shared/fixtures/web_boulders_v1.json --fixture-seeds 500000,500001`).

Heuristic baseline on VAL (1,000 episodes each): procedural 53.9% top-out (35.3 steps to top), web 65.2% (29.9 steps). So the fall tuning does not carry over one to one: web boulders are easier for the heuristic, with fewer falls (205 vs 254) and fewer pumped endings (50 vs 90), which fits their narrower quality spread.

## Embedding in your website

`npm run build:lib` produces `web/dist-lib/boulder-climber.js` (+ css). On any site:

```html
<div id="climber" style="height:520px"></div>
<script type="module">
  import { mountBoulderClimber } from '/assets/boulder-climber.js';
  mountBoulderClimber(document.getElementById('climber'), {
    modelUrl: 'https://huggingface.co/domvicente31/boulder-climber/resolve/main/climber.onnx',
  });
</script>
```
In React/Next: call `mountBoulderClimber` in `useEffect` and return the handle's `dispose` as the cleanup. The lib build is one ES module (~700 KB, ~165 KB gzipped, three.js included) plus `style.css`; it runs the model from `climber.weights.json` next to `modelUrl` and needs no wasm.

## Feasible moves (spec v3)

Impossible movements cannot be performed. The body is defined once, in `shared/sim_spec.json` `body` (fractions of the figure height H = reach * `h_per_reach`; bend limits in degrees). `ClimbSim.bodyFrame(attached)` (Python `body_frame`) is the **single definition** of the torso pose: COM, forward (facing the rock), up (world up on the tangent plane, blended toward world up on near-horizontal surfaces), right (`forward x up`, so "left" is the climber's left) and the four anchors (LH = left shoulder, RH = right shoulder, LF = left hip, RF = right hip). The sim uses it to decide what is allowed; the web `Skeleton` takes the same frame as its target pose (easing only interpolates between frames) and reads its proportions from the same spec keys.

A pose is **feasible** (spec v5: for some torso posture offset, see "Dynamic moves") when, for every limb, the anchor-to-hold distance d satisfies `min_fold <= d <= max_ext`, where `max_ext = sqrt(a^2 + b^2 + 2ab cos(bend_min))` (limb nearly straight, bend 10 degrees) and `min_fold` is the same with `bend_max` (170 degrees); `a`, `b` are the upper and lower bone lengths. The bend angle is the angle between the upper and lower bone directions (0 = straight), the Skeleton's convention; `feas_eps` = 1e-9 absorbs rounding. And limbs may not cross: in the torso frame, the left hand's hold is not to the right of the right hand's hold (`cross_tol` = 0), and likewise for the feet.

A move (limb, slot) is **valid** iff the candidate (one of the K nearest free holds to the COM) is within `reach` of the current COM AND the pose after the move, with the COM and frame recomputed, is feasible for all four limbs. `valid_mask` is therefore per limb. `step()` treats an infeasible action like an invalid one (`invalid_penalty`, no state change). If no move is valid after a move, the episode terminates with event `stuck` and `fall_penalty` (the climber lets go; the web view plays the fall).

`reset()` starts from the lowest hold plus its 3 nearest holds (feet = the two lowest, hands = the two highest) and tries the four left/right swap variants; if none is feasible with at least one valid move it moves on to the next-lowest seed hold. If a boulder has no feasible start, the constructor raises `InfeasibleStart` / `InfeasibleStartError`; `ClimbEnv` and the web `embed.ts` skip to the next seed (seed + 1) deterministically.

The heuristic baseline keeps its scoring (height gain + 0.3 * quality) but only over valid moves, and it first skips moves that lead to a pose already visited this episode. Without that, the greedy rule ping-pongs one limb between two holds once the feasibility rule removes its upward options (heuristic top-out on 200 train seeds with falls off: 21% without it, 96% with it, K = 8). The visited set is sim state mirrored in both languages. The heuristic must not be called when no move is valid (the episode has already ended as `stuck`).

Spec v3 changes move semantics (per-limb mask, `stuck`), so **v2 models are invalid**; `policy.ts` already rejects a model whose `spec_version` differs and falls back to the heuristic.

Spec v4 moves that anti-revisit rule into `valid_mask` itself: a move back to a pose already visited this episode is masked unless every feasible move is a revisit. The heuristic is then plain greedy over the mask (same choices as before, val success unchanged at 0.755), and the trained policy, which has no memory, gets the same protection. The first v3 model (1M steps) showed why: deterministic play revisited poses 11,800 times over 200 val climbs and topped out 31.5%, versus 70.0% when sampling. `step()` still accepts any feasible move. **v3 models are invalid.**

## Dynamic moves (spec v5)

**v4 models are invalid** (obs 69 -> 327, actions 32 -> 96, new move semantics); `policy.ts` rejects them by `spec_version`. Goal of v5: a task where planning beats greedy play (energy, risk, dynos), plus bodies that look right (extended legs, feet below the hips).

**Candidates (K = 24 slots = `k_near` 8 + `k_far` 8 + `k_foot` 8; n_actions = 4 x 24 = 96).**
- Slots 0..7: the 8 free holds nearest the (postured) COM. `reach` is **no longer a filter** (v5 owner request: "legs can be extended"): per-limb anchor feasibility alone decides static reach. `reach` stays in the spec only as the figure scale (H = reach * `h_per_reach` = 0.4545, so Skeleton is unchanged) and as the unit that observation positions are divided by.
- Slots 8..15: the 8 highest free holds (largest y, ties by index, stable) within `dyno_reach_com` (0.45) of the COM that are not in slots 0..7.
- Slots 16..23 (foot zone): the 8 free holds nearest the point `COM - up * (hip_down + foot_zone_leg_frac * (thigh + shin)) * H` (`foot_zone_leg_frac` 0.75, roughly where a naturally extended foot lands), not in any earlier slot, ties by index.
- Empty slots hold hold-index **-1** (sentinel): every move into them is masked, and their observation features are all zero.

**Static vs dyno.** Let d = distance from the moving limb's anchor *in the current pose* to the target and `static_max` = the limb's bend-limited max extension.
- STATIC: d <= `static_max` and the resulting pose is feasible.
- DYNO (hands only): d > `static_max`, d <= `dyno_reach_factor` (1.6) * `static_max`, and the resulting pose is feasible. Feet never dyno.
- Feasible = v3 rules + the **foot rule**: for LF and RF, `(foot_hold - hip_anchor) . up <= -foot_below_hip * H` (`body.foot_below_hip` = 0.12, half a thigh, about midway between hip and knee), everywhere feasibility is used: valid moves, the reset pose and the stuck check.
- Revisit masking is unchanged from v4.

**Move difficulty D in [0, 1].** r = d / static_max, steep = max(0, -n_target.y). D = clip(`diff_w_reach` r^2 + `diff_w_hold` (1 - q_target) + `diff_w_steep` steep, 0, 1) with weights 0.5 / 0.3 / 0.2; D = 1 for a dyno. D is reported for every (limb, slot) that has a candidate, also for moves that are not allowed.

**Energy E in [0, 1]** (`sim.energy` / `ClimbSim.energy`, 1.0 at reset).
- cost = `energy_move_base` + `energy_move_diff` * D for a static move; `energy_dyno_base` + `energy_dyno_diff` * D for a dyno.
- After a successful move: E = clamp(E - cost + `energy_regen` * mean q of the 4 attached holds, 0, 1).
- If E - cost <= 0: event `pumped`, reward `fall_penalty`, terminated, E = 0, the pose is unchanged.

**Fall probability** (E = energy before the move, tired = 1 - E, q_min = minimum quality of the 3 holds that stay attached):
`p_fall = fall_scale * (1 - q_min)^fall_exp + fail_diff * D * (1 + fatigue_gain * tired) + fatigue_fall * tired^2 + fall_unstable` (the last term only if fewer than 3 holds remain, which never happens in practice). `fall_base` is removed. The same move is up to 1 + `fatigue_gain` = 3x riskier at E = 0, so risk rises over a climb and with hard moves.
Dyno landing: after surviving the fall check, a dyno fails with `dyno_fail_base` + `dyno_fail_poor` * (1 - q_target)^2 (event `dyno_fail`).

**rng draw order in `step()`** (parity depends on it): an invalid or masked action draws nothing. Otherwise draw 1 = fall check `rng() < p_fall` (always drawn); draw 2 = landing check (only for dynos, only if draw 1 did not fall). Then pumped check, move applied, regen, topout, stuck. Events: `move | dyno | fall | dyno_fail | pumped | stuck | topout | invalid`.

**Observation (OBS_DIM = 15 + 13K = 327).** `[0:12]` limb holds relative to the COM / reach; `[12:12+3K]` candidate relative positions / reach; K qualities; 3K normals; K LH-dyno flags then K RH-dyno flags (1 if that hand's move to the slot is an allowed dyno); 4K move difficulties D (index limb * K + slot; 96 values, kept because the policy needs the per-limb cost of each slot, a compact alternative would be D per hand plus the min over the feet); E; steps / `max_steps`; COM height fraction (last). Empty slots are zeros.

**Reset.** The v1-v4 start group (seed + 3 nearest holds) is too compact for the foot rule, so the start is now: for each seed hold in ascending height, feet = the seed and its nearest hold, hands = the two holds nearest (excluding the feet) to the point `start_hand_rise` (0.7) * H straight above the seed; the 4 swap variants are tried (feasibility includes the posture solve); first feasible pose with a valid move wins.

**Heuristic** is unchanged (greedy over `valid_mask`, score dy + 0.3 q); it dynos whenever a dyno scores best, which is the myopic baseline.

**Torso posture solve (why the torso is no longer pinned to the hold mean).** Through v4 the COM was always the mean of the 4 holds (+ normal * `body_offset`). Combined with the foot rule that is over-constrained: no real climber keeps the pelvis at the average of hands and feet, and with `foot_below_hip` 0.12 a BFS over poses reached only about 240 poses per boulder and valid moves per state fell from 12.7 to 2.7. So `body_frame` / `computeBodyFrame` now solves the posture: orientation (fwd, up, right) and `base_com` are unchanged; the COM is `base_com + up * t * H` for t on a fixed grid (`body.posture_min` -0.25 to `body.posture_max` 0.25 in `body.posture_step` 0.05 steps, 11 values, iterated in ascending order with integer step counts so both languages produce identical floats). Shoulder and hip anchors follow the COM. Among the t whose pose is feasible (limb extension and min fold, foot rule, no crossing) the sim picks the one minimising `sum over limbs (d_l / LIMB_MAX_l - posture_target)^2` (`body.posture_target` 0.85, so limbs are comfortably extended); ties go to smaller |t|, then lower t. If no t is feasible the pose is infeasible (the frame then falls back to t = 0). The chosen COM is THE COM everywhere: observations, height reward, topout, candidate selection, and the anchors used for static/dyno range, difficulty and energy; the Skeleton already draws the sim's frame, so no view change was needed (its pin test passes). Frames are cached per attached tuple. `foot_below_hip` stays 0.12.

**Measured effect (VAL, heuristic).** Valid moves per state 2.7 -> 8.2; heuristic top-out with randomness off and energy off 94%; with randomness off and energy ON 81% after retuning only the energy numbers (the starting energy numbers gave 7.5% because dynos at 0.12 + 0.05 D drained E in about 4 dynos; now dyno 0.04 + 0.04 D, move 0.006 + 0.012 D, regen 0.012). Median hip-to-foot distance as a fraction of full leg extension: 0.83 in v5 (56% of poses above 0.8) versus 0.65 in v4 (26%). `fall_scale`, `fail_diff`, fatigue and dyno-fail numbers are the starting values and still untuned: with falls on the heuristic tops out only about 7%.

## Rendering: dot mode and the climber figure

Rendering never contains sim logic: `ClimbSim -> BoulderScene.syncClimber -> ClimberRig -> Skeleton`, and both views read the skeleton's joints.

| File | Role |
|---|---|
| `web/src/scene/dots.ts` | `DOT_STYLE`, `dotBudget()`, pure seeded samplers (rock surface, ground, hold marks) |
| `web/src/scene/dotMaterial.ts` | round, world-sized point sprite shader |
| `web/src/climber/Skeleton.ts` | pure skeleton: proportions, two-bone IK, easing, rigid falls, topout sequence (no Three.js) |
| `web/src/climber/topout.ts` | `findSummit()`: highest rock vertex near the climber (pure) |
| `web/src/scene/TopoutBurst.ts` | topout burst: seeded dot spray (dot and solid mode) plus an expanding ring (solid mode) |
| `web/src/climber/climberDots.ts` | 800 bone-bound climber dots (pure) |
| `web/src/climber/ClimberViews.ts` | solid view (cylinders + spheres) and dot view |

`mountBoulderClimber(el, { style: 'dots' | 'solid', dots: Partial<DotStyle> })`. `'dots'` is the default; a "Solid view / Dot view" button in the panel toggles at runtime.

**Embed options** (all optional, additive): `modelUrl`, `seed`, `showControls` (true), `stepMs` (450), `style` ('dots'), `dots`, `showEnergy` (true), `showReach` (false), `difficulty` ('easy' | 'normal' | 'hard', default 'normal'), `celebrate` (true). The handle stays `{ newBoulder, restart, dispose }`.

**Reach arcs** (`showReach`). Before each move, for 250 ms × stepMs / 450 (at most 80% of stepMs), the scene rings every hold that some action in `sim.validMask()` moves a limb onto, and marks the chosen target brighter and larger. `agent/reach.ts` `reachTargets(sim, action)` maps the mask onto `sim.candidates(sim.com())` using ClimbSim's public API only; `scene/ReachMarks.ts` just draws the holds it is given. Dot mode: rings of 8 climber-orange dots (`reachColor`), the chosen ring 14 bright yellow dots (`reachChosenColor`), 1.35× wider; the worst case (one ring per candidate slot, 198 points) is reserved in `dotBudget()` so the 25,000 cap holds (470 holds now get 9 hold dots each instead of 10). Solid mode: flat rings on the hold's tangent plane. Rings grow in and spin slowly; under `prefers-reduced-motion` they appear at full size with no animation.

**Topout sequence** (`celebrate`). When `sim.step()` returns event `'topout'`, the view plays a short celebration instead of resetting at once. It is view-only: the sim has already ended the episode and nothing feeds back into it.
1. *Mantle* (0.7 s). `BoulderScene.topout()` finds the summit once: the highest vertex of the boulder mesh within 0.5 (horizontal distance) of the climber's COM, else the global top vertex (`findSummit`). `Skeleton.startTopout(summit, facing, durations, instant)` then drives the pose itself: the COM arcs up, then in (height eases out early, horizontal travel eases in late, plus a small lift over the lip) to a crouch over the summit; the torso uprights; the hands move onto the lip and press down; then the feet step up (left, then right, each with a lifted arc) to ±0.08 H either side of the summit.
2. *Stand* (1.6 s). The figure rises to standing (torso up = world up), turns on the spot to face outward toward the camera (the feet pivot with it, so the legs never cross), raises the arms in a V (targets beyond reach, so the IK points each arm straight at full extension), and bounces twice at the knees. Feet are planted on the summit, ±0.08 H apart.
3. *Burst*, when the feet land. Dot mode: 200 dots (`burstDots`, half `burstColor` orange, half `burstAltColor` white) from a fixed seed (`sampleBurst`, mulberry32, no `Math.random()`), launched upward, drag-damped with a little gravity, fading out over 0.6 to 1.0 s. They are reserved in `dotBudget()` (`burst`), so the 25,000 cap holds; 470 holds still get 9 hold dots each. Solid mode: the same spray plus a flat ring that expands over the summit and fades over 1 s.
4. The status reads "Topped out in N moves!" (N = `sim.steps`) from the end of the mantle while the summit pose holds; after 2.5 s in total the climb resets as before.
- Every joint is still rebuilt by `solve()` from fixed bone lengths, so bones stay within 1e-6 of the spec through the whole sequence (`topout.test.ts` drives a real heuristic topout frame by frame and also checks the feet end on the summit, the head above the hips, and the arms above the head).
- Pause holds it (pose, burst and the reset timer). New boulder, Restart, difficulty, sliders, Compare and `dispose()` cancel it: the generation counter drops the pending reset and the next snapped sync ends the pose and clears the burst. Compare's topouts play a short version (0.4 s mantle + 0.6 s stand, 1.2 s in total).
- Under `prefers-reduced-motion` the figure snaps straight to the final standing pose, with no burst, and holds it for the same 2.5 s.
- `celebrate: false` restores the old behaviour (reset 1.5 s after the topout, pose unchanged).

**Difficulty** (`difficulty`, panel Easy / Normal / Hard). `new ClimbSim(holds, rng, { fallScale })` multiplies the five fall terms (`fall_scale`, `fail_diff`, `fatigue_fall`, `dyno_fail_base`, `dyno_fail_poor`) by 0.5 / 1 / 1.6. The default 1 is bit-identical to the spec (x × 1 is exact; the parity fixture replays unchanged, and a test replays it again with `fallScale: 1`); `fallScale: 0` never falls (tested with every rng draw 0). This is a web-only display knob: `sim.py` has no such option, and **the model was trained on Normal**, so Easy and Hard show it outside its training distribution. Changing the level restarts the climb; the status line names the active level.

**Compare** (panel button, shown only when an ONNX policy loaded). Replays one boulder twice with the same fall dice: a fresh `ClimbSim` seeded `mulberry32(seed + 12345)` for the heuristic, then another with the same seed for the trained policy. Before playing, both climbs are simulated off-screen on the current boulder and up to 5 following seeds (at most 2.5 s); the first boulder where the trained climber tops out and the heuristic does not is used, else the current one. A label shows who is climbing and each outcome ("Heuristic: fell at move 14", "Trained: topped out in 31 moves"). New boulder, Restart, difficulty, sliders and `dispose()` cancel it through a generation counter that drops any pending step; all policy calls go through one queue because an onnxruntime session must not run concurrently.

### DOT_STYLE

Everything is a round dot on a flat background. Density carries the shading, not brightness. The climber is a separate cloud with a different hue.

| Element | Dots | Color | Size (world) | Rule |
|---|---|---|---|---|
| Background | none | `#14161a` | n/a | flat fill |
| Boulder | 16,000 (8,000 when container < 700 px wide) | `#d0dae6` | 0.013 | area-weighted surface samples kept with p = 0.08 + 0.92 * max(0, n·L), L = normalize(0.5, 0.8, 0.35); lifted 0.004 along the normal |
| Climber | 800, fixed seed | `#ffa94d` | 0.010 | same hue and size for every part and both sides |
| Ground | 3,500 | `#59606b` | 0.011 | only where the rock meets the ground: a band up to 0.35 beyond the boulder footprint, kept with p = exp(-(s/0.15)^2), s = distance past the footprint edge |
| Topout burst | 200 (reserved), only during a topout | `#ffa94d` / `#f4f8fc` | 0.018 | seeded spray from the summit, fades out over 0.6 to 1.0 s |
| Reach rings | up to 198 (reserved) | `#ffa94d`, chosen `#ffe066` | 0.013 (chosen 1.3×) | 8 dots per reachable hold on a 0.036 circle in its tangent plane, chosen 14 dots, 1.35× wider; shown only just before a move |
| Hold marks | floor(remaining / holds), at most 20, dropped if < 2 | `#f4f8fc` | 0.013 | disc on the hold's tangent plane, radius 0.035 * (1.2 - 0.8 q): better holds give tighter clusters |

- Hard budget is 25,000 points (`HARD_POINT_CAP`). `dotBudget()` clamps any override. "Remaining" for hold marks is what the wide layout leaves (25,000 - 16,000 - 3,500 - 800 - 198 reach reserve - 200 burst reserve = 4,302), so 470 holds get 9 dots each, and narrow screens don't get more.
- A depth-only copy of the rock mesh (`colorWrite: false`, polygon offset, drawn first) hides far-side dots. No lines, meshes or outlines are visible in dot mode.
- Rock, ground and hold dots are seeded from the boulder seed (mulberry32): same seed gives the same dots, with no shimmer. There is no `Math.random()` in rendering.

### Climber figure (fixed build)

H = `reach / 0.55`, with `reach` taken from `shared/sim_spec.json` (spec v3: reach 0.25, so H = 0.4545; all proportions live in `shared/sim_spec.json` `body`). Procedural boulders are 1.23 to 1.39 tall, so figure/boulder height is about 0.35 (0.33 to 0.37). At the old reach of 0.7 it was 0.97.

| Part | Size (fraction of H) | Joint rule |
|---|---|---|
| Head | radius 0.07, center 0.13 above the neck | rigid on torso |
| Torso | 0.30 long (pelvis to neck), radius 0.09; neck 0.15 above the COM | COM (`sim.com()`) is the torso center |
| Shoulders | 0.15 above the COM, 0.115 either side | fixed on torso |
| Hips | 0.15 below the COM, 0.075 either side | fixed on torso |
| Arm | upper 0.20 + forearm 0.20 | elbow bends 10° to 170° toward back off the wall, outward and down (never in line with a reach, so it cannot flip) |
| Leg | thigh 0.24 + shin 0.24 | knee bends 10° to 170° turned out, slightly up and toward the wall (never backward, never into the rock) |

- **Bones are fixed.** Every bone stays within 1e-6 of the table on every frame (tested over 500 frames of a heuristic climb, including falls).
- **Reach.** A limb reaches by bending, never by lengthening. Full extension is the 10° bend (0.9962 × the limb length). Since spec v3 the sim only allows poses where every limb can reach its hold, so after easing settles every limb sits exactly on its hold (tested). The point-straight-at-it fallback only shows while easing, or for a pose set by hand.
- **Torso frame.** Computed once, by `ClimbSim.bodyFrame()` (Python `body_frame()`), and only eased by the Skeleton. Forward is the negative mean normal of the attached holds. Up is world up projected onto the surface tangent plane, with some world up blended back in when that projection is shorter than 0.3, so the head always stays above the hips.
- **Symmetry.** Left and right are mirror images; only the limb order (LH, RH, LF, RF) tells them apart.
- **Easing.** The COM, the torso frame and the IK *targets* are eased (rate 10/s; hands and feet at most 4 H/s, COM at most 2.5 H/s). Bones are re-solved from IK every frame, so easing never changes a length. Under `prefers-reduced-motion`, poses snap instead.
- **Falls are rigid.** On `event === 'fall'`, the frozen skeleton rotates up to 0.9 rad away from the rock about the COM, drifts outward and drops under gravity until it reaches the ground. It does this for 1.1 s before the climb resets. This is skipped under reduced motion.
- **Dot allocation.** The 800 dots are stored as (bone, t, offset in the bone frame) and drawn from a fixed seed, so they are the same on every boulder. Shares: head 12% (sphere shell, r 0.07 H), torso 28% (cylinder shell, r 0.09 H), each arm 12% (r 0.025 H), each leg 18% (r 0.035 H). The last 15% of each limb gets 1.3× density, and the total stays exactly 800.
- **Camera.** The orbit target pans toward the point halfway between the boulder center and the climber. A new boulder starts on a three-quarter view of the climber's side, pulled back for portrait containers.

## Known simplifications (intentional for v0)
- Procedural hold placement in Python (ellipsoid dome) and TS (displaced icosphere) differ. Fine because training and the viewer can share baked boulders (`bake_boulders.py`); unify later with mesh-based hold detection in both.
- Falls are probabilistic (hold quality + stability), not physical.
- The climber is a fixed-proportion skeleton with analytic two-bone IK, not a physics body. The sim, not the view, guarantees reachability (see "Feasible moves").

## Risks
| Risk | Mitigation |
|---|---|
| Sim drift between Python and TS | Shared spec + parity test in CI + `sim-parity-guardian` |
| RL does not beat the heuristic | Baseline is always reported; tune reward/curriculum; masking is already on |
| Policy memorizes boulders | Seeded infinite procedural set + held-out evaluation |
| Mesh licensing | Manifest-gated ingest, `ATTRIBUTION.md` shown on the site |
| Large wasm payload | Avoided: the policy runs in plain JS from `climber.weights.json`; onnxruntime is a CDN-loaded fallback only |
