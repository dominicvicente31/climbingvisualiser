import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/web_boulders_v1.json';
import spec from '../../../shared/sim_spec.json';
import { bakeSeed, float32FromBase64, HOLD_COLS, unpackHolds } from './bake';
import { DEFAULT_PARAMS, generateBoulder } from './generator';

// The baked web boulders that Python trains/evaluates on (assets/boulders/web/, written by
// scripts/bake-boulders.ts) must be exactly what the demo generates. The committed fixture holds a few
// seeds in the same float32 layout as the train pool. Regenerate it with
//   npm run bake:boulders -- --fixture ../shared/fixtures/web_boulders_v1.json --fixture-seeds <seeds>
describe('baked web boulders == generateBoulder', () => {
  it('fixture was baked with the demo params and current spec', () => {
    const { seed: _seed, ...params } = DEFAULT_PARAMS;
    expect(fixture.params).toEqual(params);
    expect(fixture.spec_version).toBe(spec.version);
  });

  for (const b of fixture.boulders) {
    it(`seed ${b.requested} (used ${b.used})`, () => {
      // embed.ts skip rule: the requested seed resolves to the same used seed
      expect(bakeSeed(b.requested).used).toBe(b.used);
      const data = float32FromBase64(b.holds_f32_b64);
      expect(data.length).toBe(b.count * HOLD_COLS);
      const baked = unpackHolds(data, b.count);
      const live = generateBoulder({ ...DEFAULT_PARAMS, seed: b.used }).holds;
      expect(live.length).toBe(b.count);
      // float32 storage: |x| < 2, so rounding error < 2^-23 * 2 ~ 2.4e-7
      for (let i = 0; i < live.length; i++) {
        const want = [...live[i].position, ...live[i].normal, live[i].quality];
        const got = [...baked[i].position, ...baked[i].normal, baked[i].quality];
        for (let k = 0; k < HOLD_COLS; k++) expect(Math.abs(got[k] - want[k])).toBeLessThan(1e-6);
      }
    });
  }
});
