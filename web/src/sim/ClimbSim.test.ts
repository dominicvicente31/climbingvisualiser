import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/parity_v2.json';
import { ClimbSim, type Hold } from './ClimbSim';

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

  it('initial observation matches', () => close(sim.observation(), fixture.obs[0]));

  it('replays every action with matching reward, event and observation', () => {
    fixture.actions.forEach((a, t) => {
      const r = sim.step(a);
      expect(r.event).toBe(fixture.events[t]);
      expect(Math.abs(r.reward - fixture.rewards[t])).toBeLessThan(1e-6);
      close(sim.observation(), fixture.obs[t + 1]);
    });
  });
});
