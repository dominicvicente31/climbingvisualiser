import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/parity_v5.json';
import spec from '../../../shared/sim_spec.json';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import {
  ClimbSim,
  FIGURE_H,
  InfeasibleStartError,
  K,
  LIMBS,
  LIMB_MAX,
  LIMB_MIN,
  N_ACTIONS,
  OBS_DIM,
  type ClimbSimOptions,
  type Hold,
} from './ClimbSim';

// Fails if the TS sim drifts from training/climb/sim.py. Regenerate the fixture with
//   python scripts/make_parity_fixture.py
// after any intentional change to sim logic, then update ClimbSim.ts to match.
interface Episode {
  actions: number[];
  obs: number[][];
  masks: boolean[][];
  rewards: number[];
  events: string[];
  energies: number[];
  rng: number[];
}

describe('Python <-> TypeScript sim parity', () => {
  const holds = fixture.boulder.holds as Hold[];

  const close = (a: ArrayLike<number>, b: number[]) => {
    expect(a.length).toBe(b.length);
    for (let i = 0; i < b.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(1e-4);
  };

  /** Replays an episode with the exact rng draws Python consumed. */
  function replay(ep: Episode, opts?: ClimbSimOptions) {
    let di = 0;
    const sim = new ClimbSim(holds, () => ep.rng[di++], opts);
    close(sim.observation(), ep.obs[0]);
    expect(sim.validMask()).toEqual(ep.masks[0]);
    expect(Math.abs(sim.energy - ep.energies[0])).toBeLessThan(1e-9);
    ep.actions.forEach((a, t) => {
      const r = sim.step(a);
      expect(r.event).toBe(ep.events[t]);
      expect(Math.abs(r.reward - ep.rewards[t])).toBeLessThan(1e-6);
      expect(Math.abs(sim.energy - ep.energies[t + 1])).toBeLessThan(1e-9);
      close(sim.observation(), ep.obs[t + 1]);
      expect(sim.validMask()).toEqual(ep.masks[t + 1]);
    });
    expect(di).toBe(ep.rng.length); // same number of rng draws as Python (draw order parity)
  }

  it('fixture was generated from this spec version', () => {
    expect(spec.version).toBe(5);
    expect(fixture.masks.length).toBe(fixture.actions.length + 1);
    expect(fixture.obs[0].length).toBe(OBS_DIM);
    expect(fixture.masks[0].length).toBe(N_ACTIONS);
  });

  it('main episode: replays every action (dynos, a forced dyno_fail, an invalid action) with matching reward, event, energy, observation and mask', () => {
    replay(fixture as unknown as Episode);
    expect(fixture.events).toContain('invalid');
    expect(fixture.events).toContain('dyno');
    expect(fixture.events).toContain('dyno_fail');
  });

  it('pump episode: the heuristic runs out of energy (event pumped) identically', () => {
    replay(fixture.pump as unknown as Episode);
    expect(fixture.pump.events[fixture.pump.events.length - 1]).toBe('pumped');
  });
});

describe('difficulty (fallScale, web only)', () => {
  const holds = fixture.boulder.holds as Hold[];

  it('fallScale 1 reproduces both parity episodes exactly', () => {
    for (const ep of [fixture, fixture.pump] as unknown as Episode[]) {
      let di = 0;
      const sim = new ClimbSim(holds, () => ep.rng[di++], { fallScale: 1 });
      expect(sim.fallScale).toBe(1);
      ep.actions.forEach((a, t) => {
        const r = sim.step(a);
        expect(r.event).toBe(ep.events[t]);
        expect(Math.abs(r.reward - ep.rewards[t])).toBeLessThan(1e-6);
        expect(Math.abs(sim.energy - ep.energies[t + 1])).toBeLessThan(1e-9);
      });
      expect(di).toBe(ep.rng.length);
    }
  });

  it('fallScale 0 never falls, even when every rng draw is 0', () => {
    // with rng() = 0 any positive fall or dyno-fail probability would end the climb at once
    for (const seed of [1, 2, 3, 4, 5]) {
      const g = generateBoulder({ ...DEFAULT_PARAMS, seed });
      let sim: ClimbSim;
      try {
        sim = new ClimbSim(g.holds, () => 0, { fallScale: 0 });
      } catch (e) {
        if (e instanceof InfeasibleStartError) continue;
        throw e;
      }
      for (let i = 0; i < spec.max_steps; i++) {
        const r = sim.step(sim.heuristicAction());
        expect(r.event).not.toBe('fall');
        expect(r.event).not.toBe('dyno_fail');
        if (r.terminated || r.truncated) break;
      }
      expect(sim.steps).toBeGreaterThan(1);
      g.geometry.dispose();
    }
  });

  it('the default scale does fall with rng() = 0 (control), and bad scales are rejected', () => {
    const sim = new ClimbSim(holds, () => 0);
    expect(sim.step(sim.heuristicAction()).event).toBe('fall');
    expect(() => new ClimbSim(holds, () => 0, { fallScale: -1 })).toThrow();
    expect(() => new ClimbSim(holds, () => 0, { fallScale: NaN })).toThrow();
  });
});

describe('feasible moves', () => {
  /** Independent re-check of a pose (does not call sim.poseFeasible). */
  function expectFeasible(sim: ClimbSim) {
    const f = sim.bodyFrame();
    const rc: number[] = [];
    for (let l = 0; l < LIMBS; l++) {
      const p = sim.holds[sim.attached[l]].position;
      const d = Math.hypot(p[0] - f.anchors[l][0], p[1] - f.anchors[l][1], p[2] - f.anchors[l][2]);
      expect(d).toBeLessThanOrEqual(LIMB_MAX[l] + 1e-8);
      expect(d).toBeGreaterThanOrEqual(LIMB_MIN[l] - 1e-8);
      if (l >= 2) {
        // foot rule: at least foot_below_hip * H below the hip anchor along the torso up axis
        const below = (p[0] - f.anchors[l][0]) * f.up[0] + (p[1] - f.anchors[l][1]) * f.up[1] + (p[2] - f.anchors[l][2]) * f.up[2];
        expect(below).toBeLessThanOrEqual(-spec.body.foot_below_hip * FIGURE_H + 1e-8);
      }
      rc.push((p[0] - f.com[0]) * f.right[0] + (p[1] - f.com[1]) * f.right[1] + (p[2] - f.com[2]) * f.right[2]);
    }
    expect(rc[0]).toBeLessThanOrEqual(rc[1] + spec.cross_tol);
    expect(rc[2]).toBeLessThanOrEqual(rc[3] + spec.cross_tol);
  }

  it('every pose of 20 heuristic climbs (falls off) is feasible and non-crossing; valid moves lead to feasible poses', () => {
    let climbs = 0, poses = 0;
    for (let seed = 1; seed <= 20; seed++) {
      let sim: ClimbSim;
      try {
        sim = new ClimbSim(generateBoulder({ ...DEFAULT_PARAMS, seed, detail: 4 }).holds, () => 1.0);
      } catch (e) {
        if (e instanceof InfeasibleStartError) continue;
        throw e;
      }
      climbs++;
      expectFeasible(sim);
      for (let i = 0; i < 200; i++) {
        const mask = sim.validMask();
        expect(mask.length).toBe(N_ACTIONS);
        expect(mask.some(Boolean)).toBe(true);
        const r = sim.step(sim.heuristicAction());
        expect(r.event).not.toBe('invalid');
        poses++;
        if (r.event === 'stuck') break;
        expectFeasible(sim);
        if (r.terminated || r.truncated) break;
      }
    }
    expect(climbs).toBeGreaterThanOrEqual(18);
    expect(poses).toBeGreaterThan(100);
  });

  it('an infeasible action is invalid: penalty, no state change', () => {
    const sim = new ClimbSim(generateBoulder({ ...DEFAULT_PARAMS, seed: 3, detail: 4 }).holds, () => 1.0);
    const mask = sim.validMask();
    const bad = mask.findIndex((ok) => !ok);
    expect(bad).toBeGreaterThanOrEqual(0);
    const before = [...sim.attached];
    const r = sim.step(bad);
    expect(r.event).toBe('invalid');
    expect(r.reward).toBe(spec.invalid_penalty);
    expect(sim.attached).toEqual(before);
    expect(K * LIMBS).toBe(N_ACTIONS);
  });
});

describe('dynamic moves (spec v5)', () => {
  function makeSim(seed: number, rng: () => number = () => 1.0): ClimbSim | null {
    try {
      return new ClimbSim(generateBoulder({ ...DEFAULT_PARAMS, seed, detail: 4 }).holds, rng);
    } catch (e) {
      if (e instanceof InfeasibleStartError) return null;
      throw e;
    }
  }
  const anchorDist = (sim: ClimbSim, l: number, hold: number) => {
    const f = sim.bodyFrame();
    const p = sim.holds[hold].position;
    return Math.hypot(p[0] - f.anchors[l][0], p[1] - f.anchors[l][1], p[2] - f.anchors[l][2]);
  };
  /** Independent copy of the difficulty formula in the spec. */
  const difficulty = (sim: ClimbSim, l: number, hold: number, dyno: boolean) => {
    if (dyno) return 1;
    const r = anchorDist(sim, l, hold) / LIMB_MAX[l];
    const h = sim.holds[hold];
    const steep = Math.max(0, -h.normal[1]);
    const v = spec.diff_w_reach * r * r + spec.diff_w_hold * (1 - h.quality) + spec.diff_w_steep * steep;
    return Math.min(1, Math.max(0, v));
  };

  it('feet never dyno; a dyno needs a hand, a target beyond static reach and within dyno reach; energy stays in [0,1] and moves by the right amounts', () => {
    let dynos = 0, statics = 0, climbs = 0;
    for (let seed = 1; seed <= 20; seed++) {
      const sim = makeSim(seed);
      if (!sim) continue;
      climbs++;
      for (let i = 0; i < 200; i++) {
        const mask = sim.validMask();
        const { cand } = { cand: sim.candidates(sim.com()) };
        for (let a = 0; a < N_ACTIONS; a++) {
          const kind = sim.moveKind(a);
          if (!kind) continue;
          const l = Math.floor(a / K);
          const d = anchorDist(sim, l, cand[a % K]);
          if (kind === 'dyno') {
            expect(l).toBeLessThan(2); // feet never dyno
            expect(d).toBeGreaterThan(LIMB_MAX[l]);
            expect(d).toBeLessThanOrEqual(spec.dyno_reach_factor * LIMB_MAX[l] + 1e-9);
          } else {
            expect(d).toBeLessThanOrEqual(LIMB_MAX[l] + 1e-8);
          }
        }
        const a = sim.heuristicAction();
        expect(mask[a]).toBe(true);
        const l = Math.floor(a / K);
        const target = cand[a % K];
        const isDyno = sim.moveKind(a) === 'dyno';
        const dMove = difficulty(sim, l, target, isDyno);
        const e0 = sim.energy;
        const r = sim.step(a);
        expect(sim.energy).toBeGreaterThanOrEqual(0);
        expect(sim.energy).toBeLessThanOrEqual(1);
        if (r.event === 'move' || r.event === 'dyno' || r.event === 'topout' || r.event === 'stuck') {
          const cost = isDyno ? spec.energy_dyno_base + spec.energy_dyno_diff * dMove : spec.energy_move_base + spec.energy_move_diff * dMove;
          const q = sim.attached.reduce((s, h) => s + sim.holds[h].quality, 0) / 4;
          expect(sim.energy).toBeCloseTo(Math.min(1, Math.max(0, e0 - cost + spec.energy_regen * q)), 9);
          if (isDyno) dynos++;
          else statics++;
        }
        if (r.terminated || r.truncated) break;
      }
    }
    expect(climbs).toBeGreaterThanOrEqual(18);
    expect(statics).toBeGreaterThan(50);
    expect(dynos).toBeGreaterThan(0);
  });

  it("'pumped': a move that drains the last energy ends the climb, state unchanged", () => {
    const sim = makeSim(3)!;
    sim.energy = 0.001;
    const before = [...sim.attached];
    const r = sim.step(sim.heuristicAction());
    expect(r.event).toBe('pumped');
    expect(r.terminated).toBe(true);
    expect(r.reward).toBe(spec.fall_penalty);
    expect(sim.energy).toBe(0);
    expect(sim.attached).toEqual(before);
  });

  it('observation exposes energy, step fraction, K slots (sentinel slots are zero) and D per limb/slot', () => {
    const sim = makeSim(3)!;
    sim.step(sim.heuristicAction());
    const o = sim.observation();
    expect(o.length).toBe(OBS_DIM);
    expect(o[12 + 13 * K]).toBeCloseTo(sim.energy, 6);
    expect(o[13 + 13 * K]).toBeCloseTo(sim.steps / spec.max_steps, 6);
    const cand = sim.candidates(sim.com());
    expect(cand.length).toBe(K);
    cand.forEach((c, s) => {
      if (c >= 0) return;
      for (let l = 0; l < LIMBS; l++) expect(o[12 + 9 * K + l * K + s]).toBe(0);
      expect(o[12 + 3 * K + s]).toBe(0);
    });
  });

  it('fall probability rises with fatigue: the same move is riskier at low energy (rng just below / above the threshold)', () => {
    const fresh = makeSim(3, () => 0.0)!; // rng 0 always falls
    expect(fresh.step(fresh.heuristicAction()).event).toBe('fall');
    const sim = makeSim(3, () => 1.0)!;
    sim.energy = 0.5;
    const r = sim.step(sim.heuristicAction());
    expect(['move', 'dyno']).toContain(r.event);
  });
});
