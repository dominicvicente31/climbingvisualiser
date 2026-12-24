import { describe, expect, it } from 'vitest';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import { DOT_STYLE, HARD_POINT_CAP, dotBudget, resolveDotStyle, sampleGroundDots, sampleHoldDots, sampleSurfaceDots } from './dots';
import { buildClimberDots } from '../climber/climberDots';
import { figureHeight } from '../climber/Skeleton';

function rockAndGround(seed: number) {
  const b = generateBoulder({ ...DEFAULT_PARAMS, seed });
  const g = b.geometry;
  const surf = { positions: g.getAttribute('position').array, normals: g.getAttribute('normal').array, index: g.index?.array };
  const rock = sampleSurfaceDots(surf, 4000, seed ^ 0x5eed, DOT_STYLE.light, DOT_STYLE.rockFloor, DOT_STYLE.rockLift);
  const ground = sampleGroundDots(2000, seed + 0x9a0d, DOT_STYLE.groundRadius, DOT_STYLE.groundFalloff, { cx: 0, cz: 0, rx: 0.8, rz: 0.8 });
  return { b, rock, ground };
}

describe('dot sampling', () => {
  it('same boulder seed -> identical rock and ground dots (no shimmer)', () => {
    const a = rockAndGround(42);
    const b = rockAndGround(42);
    expect(a.rock.length).toBe(4000 * 3);
    expect(a.ground.length).toBe(2000 * 3);
    expect(Array.from(a.rock)).toEqual(Array.from(b.rock));
    expect(Array.from(a.ground)).toEqual(Array.from(b.ground));
    const c = rockAndGround(43);
    expect(Array.from(c.rock)).not.toEqual(Array.from(a.rock));
  });

  it('rock density follows the light: lit faces get more dots than shaded ones', () => {
    const { b, rock } = rockAndGround(7);
    const L = DOT_STYLE.light;
    const g = b.geometry;
    g.computeBoundingBox();
    const bb = g.boundingBox!;
    const c = { x: (bb.min.x + bb.max.x) / 2, y: (bb.min.y + bb.max.y) / 2, z: (bb.min.z + bb.max.z) / 2 };
    let lit = 0, dark = 0;
    for (let i = 0; i < rock.length; i += 3) {
      const d = (rock[i] - c.x) * L[0] + (rock[i + 1] - c.y) * L[1] + (rock[i + 2] - c.z) * L[2];
      if (d > 0) lit++;
      else dark++;
    }
    expect(lit).toBeGreaterThan(dark * 1.5);
  });

  it('ground dots only cover a band around where the rock meets the ground', () => {
    const { ground } = rockAndGround(3);
    for (let i = 0; i < ground.length; i += 3) {
      const r = Math.hypot(ground[i], ground[i + 2]);
      expect(r).toBeLessThanOrEqual(0.8 + DOT_STYLE.groundRadius + 1e-6);
      expect(r).toBeGreaterThanOrEqual(0.8 - 1e-6);
    }
  });
});

describe('point budget', () => {
  it('never exceeds 25,000 points for any width / hold count / override', () => {
    const styles = [DOT_STYLE, resolveDotStyle({ rockCount: 40_000, groundCount: 20_000 }), resolveDotStyle({ maxPoints: 99_999 })];
    for (const style of styles)
      for (const w of [320, 699, 700, 1920])
        for (const holds of [0, 60, 470, 600, 2000]) {
          const bud = dotBudget(w, holds, style);
          expect(bud.total).toBeLessThanOrEqual(HARD_POINT_CAP);
          expect(bud.rock + bud.ground + bud.climber + bud.holdsEach * holds).toBe(bud.total);
        }
  });

  it('uses 16k rock dots on wide containers and 8k on narrow ones', () => {
    expect(dotBudget(1200, 470).rock).toBe(16_000);
    expect(dotBudget(500, 470).rock).toBe(8_000);
    expect(dotBudget(1200, 470).holdsEach).toBe(10); // 4,700 left / 470 holds
    expect(dotBudget(1200, 60).holdsEach).toBe(20); // capped at holdDotsMax
    expect(dotBudget(500, 470).holdsEach).toBe(10); // narrow screens don't get more hold dots
  });

  it('the dot arrays actually built for a real boulder sum to <= 25,000', () => {
    const b = generateBoulder(DEFAULT_PARAMS);
    const bud = dotBudget(1280, b.holds.length);
    const g = b.geometry;
    const surf = { positions: g.getAttribute('position').array, normals: g.getAttribute('normal').array, index: g.index?.array };
    const rock = sampleSurfaceDots(surf, bud.rock, 1, DOT_STYLE.light, DOT_STYLE.rockFloor);
    const ground = sampleGroundDots(bud.ground, 2, DOT_STYLE.groundRadius, DOT_STYLE.groundFalloff, { cx: 0, cz: 0, rx: 0.8, rz: 0.8 });
    const holds = sampleHoldDots(b.holds, bud.holdsEach, 3, DOT_STYLE.holdSpread);
    const climber = buildClimberDots(DOT_STYLE.climberCount, figureHeight());
    const total = (rock.length + ground.length + holds.length) / 3 + climber.count;
    expect(total).toBe(bud.total);
    expect(total).toBeLessThanOrEqual(HARD_POINT_CAP);
  });
});
