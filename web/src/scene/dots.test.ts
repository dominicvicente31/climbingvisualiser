import { describe, expect, it } from 'vitest';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import {
  DOT_STYLE,
  HARD_POINT_CAP,
  REACH_MAX_TARGETS,
  dotBudget,
  reachReserve,
  resolveDotStyle,
  sampleGroundDots,
  sampleHoldDots,
  sampleSurfaceDots,
  sampleBurst,
  writeRingDots,
} from './dots';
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
          expect(bud.rock + bud.ground + bud.climber + bud.reach + bud.burst + bud.holdsEach * holds).toBe(bud.total);
        }
  });

  it('uses 16k rock dots on wide containers and 8k on narrow ones', () => {
    expect(dotBudget(1200, 470).rock).toBe(16_000);
    expect(dotBudget(500, 470).rock).toBe(8_000);
    expect(dotBudget(1200, 470).reach).toBe(198); // 23 rings of 8 + the chosen ring of 14
    expect(dotBudget(1200, 470).burst).toBe(200); // topout burst reserve
    expect(dotBudget(1200, 470).holdsEach).toBe(9); // (4,700 - 198 - 200) left / 470 holds
    expect(dotBudget(1200, 60).holdsEach).toBe(20); // capped at holdDotsMax
    expect(dotBudget(500, 470).holdsEach).toBe(9); // narrow screens don't get more hold dots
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
    const total = (rock.length + ground.length + holds.length) / 3 + climber.count + bud.reach + bud.burst;
    expect(total).toBe(bud.total);
    expect(total).toBeLessThanOrEqual(HARD_POINT_CAP);
  });
});

describe('reach rings', () => {
  it('writes n dots on a circle of the given radius in the hold tangent plane, lifted along the normal', () => {
    const h = { position: [0.1, 0.5, -0.2] as [number, number, number], normal: [0, 0.6, 0.8] as [number, number, number] };
    const out = new Float32Array(8 * 3);
    expect(writeRingDots(h, 0.03, 8, out, 0, 0, 0.01)).toBe(8);
    for (let i = 0; i < 8; i++) {
      const d = [0, 1, 2].map((j) => out[i * 3 + j] - h.position[j] - h.normal[j] * 0.01);
      expect(Math.hypot(...d)).toBeCloseTo(0.03, 6);
      expect(d[0] * h.normal[0] + d[1] * h.normal[1] + d[2] * h.normal[2]).toBeCloseTo(0, 6);
    }
  });

  it('the reserve covers one ring per candidate slot', () => {
    expect(reachReserve()).toBe(DOT_STYLE.reachRingDots * (REACH_MAX_TARGETS - 1) + DOT_STYLE.reachChosenDots);
    expect(reachReserve(resolveDotStyle({ reachRingDots: 0, reachChosenDots: 0 }))).toBe(0);
  });
});

describe('topout burst', () => {
  it('is seeded (same particles every time), in range, half orange / half white, and fits the budget', () => {
    const a = sampleBurst(DOT_STYLE.burstDots), b = sampleBurst(DOT_STYLE.burstDots);
    expect(a.count).toBe(200);
    expect(Array.from(a.dir)).toEqual(Array.from(b.dir));
    for (let i = 0; i < a.count; i++) {
      expect(Math.hypot(a.dir[i * 3], a.dir[i * 3 + 1], a.dir[i * 3 + 2])).toBeCloseTo(1, 5);
      expect(a.dir[i * 3 + 1]).toBeGreaterThan(0);
      expect(a.life[i]).toBeGreaterThanOrEqual(0.6);
      expect(a.life[i]).toBeLessThanOrEqual(1);
    }
    expect(Array.from(a.alt).reduce((s, x) => s + x, 0)).toBe(100);
    expect(dotBudget(1200, 470, resolveDotStyle({ burstDots: 0 })).burst).toBe(0);
    expect(dotBudget(1200, 470).total).toBeLessThanOrEqual(HARD_POINT_CAP);
  });
});
