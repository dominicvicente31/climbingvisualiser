import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/parity_v3.json';
import spec from '../../../shared/sim_spec.json';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import { ClimbSim, InfeasibleStartError, K, LIMBS, LIMB_MAX, LIMB_MIN, N_ACTIONS, type Hold } from './ClimbSim';

// Fails if the TS sim drifts from training/climb/sim.py. Regenerate the fixture with
//   python scripts/make_parity_fixture.py
// after any intentional change to sim logic, then update ClimbSim.ts to match.
describe('Python <-> TypeScript sim parity', () => {
  const holds = fixture.boulder.holds as Hold[];
  const sim = new ClimbSim(holds, () => 1.0);

  const close = (a: ArrayLike<number>, b: number[]) => {
    expect(a.length).toBe(b.length);
    for (let i = 0; i < b.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(1e-4);
  };

  it('fixture was generated from this spec version', () => {
    expect(spec.version).toBe(3);
    expect(fixture.masks.length).toBe(fixture.actions.length + 1);
  });

  it('initial observation and mask match', () => {
    close(sim.observation(), fixture.obs[0]);
    expect(sim.validMask()).toEqual(fixture.masks[0]);
  });

  it('replays every action with matching reward, event, observation and per-limb valid mask', () => {
    fixture.actions.forEach((a, t) => {
      const r = sim.step(a);
      expect(r.event).toBe(fixture.events[t]);
      expect(Math.abs(r.reward - fixture.rewards[t])).toBeLessThan(1e-6);
      close(sim.observation(), fixture.obs[t + 1]);
      expect(sim.validMask()).toEqual(fixture.masks[t + 1]);
    });
    expect(fixture.events).toContain('invalid');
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
