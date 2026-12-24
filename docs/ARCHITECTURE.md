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
5. **ONNX in the browser.** No server, no GPU, nothing to host except static files. onnxruntime-web is lazy-loaded only when a model URL is given.
6. **Honest evaluation.** Held-out boulders (seed range or file-name hash) are never trained or tuned on. The headline number is held-out success rate vs the heuristic baseline.
7. **License discipline.** Every scanned rock needs a manifest entry; the ingest script refuses anything else.

## Data contracts

| Contract | Defined in | Producers | Consumers |
|---|---|---|---|
| Sim constants + obs/action layout (versioned) | `shared/sim_spec.json` | you | `sim.py`, `ClimbSim.ts` |
| Boulder JSON | `shared/boulder.schema.json` | `boulder.py`, `bake_boulders.py`, `ingest_meshes.py` | `ClimbSim.ts`, `dataset.py` |
| Policy file | `climber.onnx` (`obs[B,327] -> logits[B,96]`) + `climber.meta.json` | `export_onnx.py` | `policy.ts` |
| Parity fixture | `shared/fixtures/parity_v5.json` | `make_parity_fixture.py` | `pytest`, `vitest` |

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

## Feasible moves (spec v3)

Impossible movements cannot be performed. The body is defined once, in `shared/sim_spec.json` `body` (fractions of the figure height H = reach * `h_per_reach`; bend limits in degrees). `ClimbSim.bodyFrame(attached)` (Python `body_frame`) is the **single definition** of the torso pose: COM, forward (facing the rock), up (world up on the tangent plane, blended toward world up on near-horizontal surfaces), right (`forward x up`, so "left" is the climber's left) and the four anchors (LH = left shoulder, RH = right shoulder, LF = left hip, RF = right hip). The sim uses it to decide what is allowed; the web `Skeleton` takes the same frame as its target pose (easing only interpolates between frames) and reads its proportions from the same spec keys.

A pose is **feasible** when, for every limb, the anchor-to-hold distance d satisfies `min_fold <= d <= max_ext`, where `max_ext = sqrt(a^2 + b^2 + 2ab cos(bend_min))` (limb nearly straight, bend 10 degrees) and `min_fold` is the same with `bend_max` (170 degrees); `a`, `b` are the upper and lower bone lengths. The bend angle is the angle between the upper and lower bone directions (0 = straight), the Skeleton's convention; `feas_eps` = 1e-9 absorbs rounding. And limbs may not cross: in the torso frame, the left hand's hold is not to the right of the right hand's hold (`cross_tol` = 0), and likewise for the feet.

A move (limb, slot) is **valid** iff the candidate (one of the K nearest free holds to the COM) is within `reach` of the current COM AND the pose after the move, with the COM and frame recomputed, is feasible for all four limbs. `valid_mask` is therefore per limb. `step()` treats an infeasible action like an invalid one (`invalid_penalty`, no state change). If no move is valid after a move, the episode terminates with event `stuck` and `fall_penalty` (the climber lets go; the web view plays the fall).

`reset()` starts from the lowest hold plus its 3 nearest holds (feet = the two lowest, hands = the two highest) and tries the four left/right swap variants; if none is feasible with at least one valid move it moves on to the next-lowest seed hold. If a boulder has no feasible start, the constructor raises `InfeasibleStart` / `InfeasibleStartError`; `ClimbEnv` and the web `embed.ts` skip to the next seed (seed + 1) deterministically.

The heuristic baseline keeps its scoring (height gain + 0.3 * quality) but only over valid moves, and it first skips moves that lead to a pose already visited this episode. Without that, the greedy rule ping-pongs one limb between two holds once the feasibility rule removes its upward options (heuristic top-out on 200 train seeds with falls off: 21% without it, 96% with it, K = 8). The visited set is sim state mirrored in both languages. The heuristic must not be called when no move is valid (the episode has already ended as `stuck`).

Spec v3 changes move semantics (per-limb mask, `stuck`), so **v2 models are invalid**; `policy.ts` already rejects a model whose `spec_version` differs and falls back to the heuristic.

Spec v4 moves that anti-revisit rule into `valid_mask` itself: a move back to a pose already visited this episode is masked unless every feasible move is a revisit. The heuristic is then plain greedy over the mask (same choices as before, val success unchanged at 0.755), and the trained policy, which has no memory, gets the same protection. The first v3 model (1M steps) showed why: deterministic play revisited poses 11,800 times over 200 val climbs and topped out 31.5%, versus 70.0% when sampling. `step()` still accepts any feasible move. **v3 models are invalid.**

## Dynamic moves (spec v5)

**v4 models are invalid** (obs 69 -> 327, actions 32 -> 96, new move semantics); `policy.ts` rejects them by `spec_version`. Goal of v5: a task where planning beats greedy play (energy, risk, dynos), plus bodies that look right (extended legs, feet below the hips).

**Candidates (K = 24 slots = `k_near` 8 + `k_far` 8 + `k_foot` 8; n_actions = 4 x 24 = 96).**
- Slots 0..7: the 8 free holds nearest the COM. `reach` is **no longer a filter** (v5 owner request: "legs can be extended"): per-limb anchor feasibility alone decides static reach. `reach` stays in the spec only as the figure scale (H = reach * `h_per_reach` = 0.4545, so Skeleton is unchanged) and as the unit that observation positions are divided by.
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

**Reset.** The v1-v4 start group (seed + 3 nearest holds) is too compact for the foot rule, so the start is now: for each seed hold in ascending height, feet = the seed and its nearest hold, hands = the two holds nearest (excluding the feet) to the point `start_hand_rise` (0.7) * H straight above the seed; the 4 swap variants are tried; first feasible pose with a valid move wins.

**Heuristic** is unchanged (greedy over `valid_mask`, score dy + 0.3 q); it dynos whenever a dyno scores best, which is the myopic baseline.

**Known issue with the starting values (not retuned).** With `foot_below_hip` 0.12 the pose graph of a boulder is tiny: a BFS over poses from the start reaches only about 240 poses and a mean max height of 33% of the boulder (1 of 20 boulders reaches the top), versus about 4,000+ poses and 10 of 20 tops at 0.06. The foot rule alone cuts valid moves per state from 12.7 to 2.7, so the heuristic stalls near the bottom and, with the starting energy numbers, ends `pumped` (about 96% with randomness off). Heuristic top-out is therefore about 0% in v5 with the starting values; `test_heuristic_topout_rate_with_energy_on_and_randomness_off` is an xfail until the owner picks a lower `foot_below_hip` (0.03 to 0.06 helps most), denser holds, or cheaper energy. Extended legs: median hip-to-foot distance is 0.67 of full extension in both v4 and v5 (the greedy score drags feet up to the foot-rule limit).

## Rendering: dot mode and the climber figure

Rendering never contains sim logic: `ClimbSim -> BoulderScene.syncClimber -> ClimberRig -> Skeleton`, and both views read the skeleton's joints.

| File | Role |
|---|---|
| `web/src/scene/dots.ts` | `DOT_STYLE`, `dotBudget()`, pure seeded samplers (rock surface, ground, hold marks) |
| `web/src/scene/dotMaterial.ts` | round, world-sized point sprite shader |
| `web/src/climber/Skeleton.ts` | pure skeleton: proportions, two-bone IK, easing, rigid falls (no Three.js) |
| `web/src/climber/climberDots.ts` | 800 bone-bound climber dots (pure) |
| `web/src/climber/ClimberViews.ts` | solid view (cylinders + spheres) and dot view |

`mountBoulderClimber(el, { style: 'dots' | 'solid', dots: Partial<DotStyle> })`. `'dots'` is the default; a "Solid view / Dot view" button in the panel toggles at runtime.

### DOT_STYLE

Everything is a round dot on a flat background. Density carries the shading, not brightness. The climber is a separate cloud with a different hue.

| Element | Dots | Color | Size (world) | Rule |
|---|---|---|---|---|
| Background | none | `#14161a` | n/a | flat fill |
| Boulder | 16,000 (8,000 when container < 700 px wide) | `#d0dae6` | 0.013 | area-weighted surface samples kept with p = 0.08 + 0.92 * max(0, n·L), L = normalize(0.5, 0.8, 0.35); lifted 0.004 along the normal |
| Climber | 800, fixed seed | `#ffa94d` | 0.010 | same hue and size for every part and both sides |
| Ground | 3,500 | `#59606b` | 0.011 | only where the rock meets the ground: a band up to 0.35 beyond the boulder footprint, kept with p = exp(-(s/0.15)^2), s = distance past the footprint edge |
| Hold marks | floor(remaining / holds), at most 20, dropped if < 2 | `#f4f8fc` | 0.013 | disc on the hold's tangent plane, radius 0.035 * (1.2 - 0.8 q): better holds give tighter clusters |

- Hard budget is 25,000 points (`HARD_POINT_CAP`). `dotBudget()` clamps any override. "Remaining" for hold marks is what the wide layout leaves (25,000 - 16,000 - 3,500 - 800 = 4,700), so 470 holds get 10 dots each, and narrow screens don't get more.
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
| Large wasm payload | Lazy import, cache headers, show heuristic until model loads |
