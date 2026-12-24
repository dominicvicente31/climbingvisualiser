import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/parity_v5.json';
import { mulberry32 } from '../boulder/noise';
import { ClimbSim, K, type Hold } from '../sim/ClimbSim';
import { reachTargets } from './reach';

describe('reachTargets', () => {
  it('lists exactly the holds valid actions move onto, marks the chosen one, and changes no sim state', () => {
    const sim = new ClimbSim(fixture.boulder.holds as Hold[], mulberry32(7));
    for (let t = 0; t < 30; t++) {
      const a = sim.heuristicAction();
      const before = { att: [...sim.attached], e: sim.energy, steps: sim.steps, obs: Array.from(sim.observation()) };
      const r = reachTargets(sim, a);
      expect(sim.attached).toEqual(before.att);
      expect(sim.energy).toBe(before.e);
      expect(sim.steps).toBe(before.steps);
      expect(Array.from(sim.observation())).toEqual(before.obs);

      const mask = sim.validMask();
      const expected = new Set<number>();
      const cand = sim.candidates(sim.com());
      mask.forEach((ok, act) => ok && expected.add(cand[act % K]));
      expect(new Set(r.holds)).toEqual(expected);
      expect(r.holds.length).toBe(expected.size);
      expect(r.holds).toContain(r.chosen);

      const res = sim.step(a);
      if (['move', 'dyno', 'topout', 'stuck'].includes(res.event)) expect(sim.attached[Math.floor(a / K)]).toBe(r.chosen);
      if (res.terminated || res.truncated) break;
    }
  });

  it('an invalid action has no chosen hold', () => {
    const sim = new ClimbSim(fixture.boulder.holds as Hold[], mulberry32(1));
    const bad = sim.validMask().findIndex((ok) => !ok);
    expect(reachTargets(sim, bad).chosen).toBe(-1);
  });
});
