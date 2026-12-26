// Dot look: one style object plus pure, seeded samplers (no Three.js, no Math.random).
// Same boulder seed + same geometry -> same dots, every time. Tested in dots.test.ts.
import { mulberry32 } from '../boulder/noise';
import spec from '../../../shared/sim_spec.json';

/** Most distinct holds a reach overlay can show at once: one per candidate slot (spec.k). */
export const REACH_MAX_TARGETS: number = spec.k;

export interface DotStyle {
  background: string;
  /** rock surface dots */
  rockColor: string;
  rockSize: number;
  rockCount: number;
  /** rock dot count when the container is narrower than narrowWidthPx */
  rockCountNarrow: number;
  narrowWidthPx: number;
  /** keep probability = rockFloor + (1 - rockFloor) * max(0, n·L) */
  rockFloor: number;
  light: [number, number, number];
  /** dots are pushed this far out along the normal so they sit just in front of the depth mask */
  rockLift: number;
  climberColor: string;
  climberSize: number;
  climberCount: number;
  groundColor: string;
  groundSize: number;
  groundCount: number;
  /** how far (world units) the ground extends beyond the boulder's footprint: only where rock meets ground */
  groundRadius: number;
  /** keep probability = exp(-(s / groundFalloff)^2), s = distance beyond the footprint edge */
  groundFalloff: number;
  /** hold marks: small brighter clusters of rock-hued dots. holdDotsMax = 0 disables them. */
  holdColor: string;
  holdSize: number;
  holdDotsMax: number;
  holdDotsMin: number;
  /** cluster radius for a quality-0 hold; quality-1 holds are tighter */
  holdSpread: number;
  /** reach overlay: a ring of climber-hued dots around each hold the climber can move to next */
  reachColor: string;
  /** the chosen target's ring */
  reachChosenColor: string;
  reachSize: number;
  reachRingDots: number;
  reachChosenDots: number;
  /** ring radius (world units); the chosen ring is 1.35x */
  reachRadius: number;
  /** topout burst: a short seeded spray of dots from the summit, half burstColor, half burstAltColor. 0 disables it. */
  burstDots: number;
  burstColor: string;
  burstAltColor: string;
  burstSize: number;
  /** total point budget; clamped to HARD_POINT_CAP */
  maxPoints: number;
}

export const HARD_POINT_CAP = 25_000;

export const DOT_STYLE: DotStyle = {
  background: '#14161a',
  rockColor: '#d0dae6',
  rockSize: 0.013,
  rockCount: 16_000,
  rockCountNarrow: 8_000,
  narrowWidthPx: 700,
  rockFloor: 0.08,
  light: [0.5, 0.8, 0.35],
  rockLift: 0.004,
  climberColor: '#ffa94d',
  climberSize: 0.01,
  climberCount: 800,
  groundColor: '#59606b',
  groundSize: 0.011,
  groundCount: 3_500,
  groundRadius: 0.35,
  groundFalloff: 0.15,
  holdColor: '#f4f8fc',
  holdSize: 0.013,
  holdDotsMax: 20,
  holdDotsMin: 2,
  holdSpread: 0.035,
  reachColor: '#ffa94d',
  reachChosenColor: '#ffe066',
  reachSize: 0.013,
  reachRingDots: 8,
  reachChosenDots: 14,
  reachRadius: 0.036,
  burstDots: 200,
  burstColor: '#ffa94d',
  burstAltColor: '#f4f8fc',
  burstSize: 0.018,
  maxPoints: HARD_POINT_CAP,
};

export function resolveDotStyle(overrides: Partial<DotStyle> = {}): DotStyle {
  return { ...DOT_STYLE, ...overrides };
}

export interface DotBudget {
  rock: number;
  ground: number;
  climber: number;
  /** points reserved for the reach overlay (its worst case: REACH_MAX_TARGETS rings) */
  reach: number;
  /** points reserved for the topout burst */
  burst: number;
  holdsEach: number;
  holdTotal: number;
  total: number;
}

/** Worst-case reach overlay size: every candidate slot a distinct hold, one of them chosen. */
export function reachReserve(style: DotStyle = DOT_STYLE): number {
  return Math.max(0, style.reachRingDots) * (REACH_MAX_TARGETS - 1) + Math.max(0, style.reachChosenDots);
}

/**
 * Dot counts for a container width and hold count. Never exceeds min(maxPoints, 25,000):
 * climber first (fixed), then the reach overlay and topout burst reserves, then ground, then rock are scaled down if overrides ask for too much;
 * hold marks get what the wide layout leaves, floor(remaining / holds), and are dropped entirely when that
 * falls below holdDotsMin (e.g. ~470 holds leave 1,200 / 470 = 2 each; more holds -> none).
 */
export function dotBudget(widthPx: number, holdCount: number, style: DotStyle = DOT_STYLE): DotBudget {
  const cap = Math.min(style.maxPoints, HARD_POINT_CAP);
  const climber = Math.min(style.climberCount, cap);
  const reach = Math.min(reachReserve(style), cap - climber);
  const burst = Math.min(Math.max(0, Math.floor(style.burstDots)), cap - climber - reach);
  const fixed = climber + reach + burst;
  const ground = Math.min(style.groundCount, cap - fixed);
  const wanted = widthPx < style.narrowWidthPx ? style.rockCountNarrow : style.rockCount;
  const rock = Math.max(0, Math.min(wanted, cap - fixed - ground));
  // hold marks are sized from the wide-layout remainder so narrow screens don't get *more* of them
  const wideRock = Math.max(0, Math.min(style.rockCount, cap - fixed - ground));
  const remaining = cap - fixed - ground - Math.max(rock, wideRock);
  let holdsEach = holdCount > 0 ? Math.min(style.holdDotsMax, Math.floor(remaining / holdCount)) : 0;
  if (holdsEach < style.holdDotsMin) holdsEach = 0;
  const holdTotal = holdsEach * holdCount;
  return { rock, ground, climber, reach, burst, holdsEach, holdTotal, total: rock + ground + fixed + holdTotal };
}

export interface SurfaceArrays {
  /** xyz per vertex */
  positions: ArrayLike<number>;
  /** xyz per vertex (smooth vertex normals) */
  normals: ArrayLike<number>;
  /** triangle vertex indices; omit for non-indexed geometry */
  index?: ArrayLike<number> | null;
}

/**
 * Area-weighted surface samples, each kept with probability floor + (1 - floor) * max(0, n·L),
 * until exactly `count` dots are kept. Density carries the shading; every dot is the same color.
 */
export function sampleSurfaceDots(
  surf: SurfaceArrays,
  count: number,
  seed: number,
  light: [number, number, number],
  floor: number,
  lift = 0,
): Float32Array {
  const P = surf.positions, N = surf.normals;
  const triCount = surf.index ? surf.index.length / 3 : P.length / 9;
  const vi = (t: number, k: number) => (surf.index ? surf.index[t * 3 + k] : t * 3 + k);
  const cdf = new Float64Array(triCount);
  let total = 0;
  for (let t = 0; t < triCount; t++) {
    const a = vi(t, 0) * 3, b = vi(t, 1) * 3, c = vi(t, 2) * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const wx = P[c] - P[a], wy = P[c + 1] - P[a + 1], wz = P[c + 2] - P[a + 2];
    total += 0.5 * Math.hypot(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx);
    cdf[t] = total;
  }
  const ll = Math.hypot(...light);
  const L = [light[0] / ll, light[1] / ll, light[2] / ll];
  const rng = mulberry32(seed);
  const out = new Float32Array(count * 3);
  let kept = 0;
  const maxTries = count * 400;
  for (let tries = 0; kept < count && tries < maxTries && total > 0; tries++) {
    const r = rng() * total;
    let lo = 0, hi = triCount - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < r) lo = mid + 1;
      else hi = mid;
    }
    let u = rng(), v = rng();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;
    const a = vi(lo, 0) * 3, b = vi(lo, 1) * 3, c = vi(lo, 2) * 3;
    let nx = N[a] * w + N[b] * u + N[c] * v;
    let ny = N[a + 1] * w + N[b + 1] * u + N[c + 1] * v;
    let nz = N[a + 2] * w + N[b + 2] * u + N[c + 2] * v;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl;
    ny /= nl;
    nz /= nl;
    const keep = floor + (1 - floor) * Math.max(0, nx * L[0] + ny * L[1] + nz * L[2]);
    if (rng() >= keep) continue;
    out[kept * 3] = P[a] * w + P[b] * u + P[c] * v + nx * lift;
    out[kept * 3 + 1] = P[a + 1] * w + P[b + 1] * u + P[c + 1] * v + ny * lift;
    out[kept * 3 + 2] = P[a + 2] * w + P[b + 2] * u + P[c + 2] * v + nz * lift;
    kept++;
  }
  return kept === count ? out : out.slice(0, kept * 3);
}

/** Ellipse (xz) the ground sampler skips: the boulder's footprint, where ground dots would be hidden. */
export interface Footprint {
  cx: number;
  cz: number;
  rx: number;
  rz: number;
}

/**
 * Ground dots on y = `y` in a band around the boulder's `footprint`: only the ground the rock stands on.
 * A dot sits `s` in [0, margin] beyond the footprint edge and is kept with probability
 * exp(-(s / falloff)^2), so the band fades out a short way from the rock.
 */
export function sampleGroundDots(
  count: number,
  seed: number,
  margin: number,
  falloff: number,
  footprint: Footprint,
  y = 0.002,
): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(count * 3);
  let kept = 0;
  const maxTries = count * 400;
  for (let tries = 0; kept < count && tries < maxTries; tries++) {
    const s = margin * rng();
    const a = rng() * Math.PI * 2;
    if (rng() >= Math.exp(-((s / falloff) ** 2))) continue;
    const x = footprint.cx + (footprint.rx + s) * Math.cos(a);
    const z = footprint.cz + (footprint.rz + s) * Math.sin(a);
    out[kept * 3] = x;
    out[kept * 3 + 1] = y;
    out[kept * 3 + 2] = z;
    kept++;
  }
  return kept === count ? out : out.slice(0, kept * 3);
}

export interface HoldLike {
  position: [number, number, number];
  normal: [number, number, number];
  quality: number;
}

/** Two unit vectors spanning the plane perpendicular to the unit normal n. */
function tangentBasis(n: readonly number[]): [number[], number[]] {
  const [nx, ny, nz] = n;
  const ref = Math.abs(ny) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let e1 = [ref[1] * nz - ref[2] * ny, ref[2] * nx - ref[0] * nz, ref[0] * ny - ref[1] * nx];
  const l1 = Math.hypot(e1[0], e1[1], e1[2]) || 1;
  e1 = e1.map((c) => c / l1);
  const e2 = [ny * e1[2] - nz * e1[1], nz * e1[0] - nx * e1[2], nx * e1[1] - ny * e1[0]];
  return [e1, e2];
}

/**
 * `n` evenly spaced dots on a circle of `radius` in the hold's tangent plane, lifted along its normal,
 * written to `out` starting at dot `offset`. `phase` (radians) rotates the ring. Returns the next offset.
 */
export function writeRingDots(
  h: Pick<HoldLike, 'position' | 'normal'>,
  radius: number,
  n: number,
  out: Float32Array,
  offset: number,
  phase = 0,
  lift = 0.008,
): number {
  const [e1, e2] = tangentBasis(h.normal);
  for (let i = 0; i < n; i++) {
    const a = phase + (i / n) * Math.PI * 2;
    const c = radius * Math.cos(a), s = radius * Math.sin(a);
    for (let j = 0; j < 3; j++) out[(offset + i) * 3 + j] = h.position[j] + h.normal[j] * lift + e1[j] * c + e2[j] * s;
  }
  return offset + n;
}

/** A small disc of dots on each hold's tangent plane; better holds are tighter clusters. */
export function sampleHoldDots(holds: HoldLike[], perHold: number, seed: number, spread: number, lift = 0.006): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(holds.length * perHold * 3);
  let k = 0;
  for (const h of holds) {
    const [e1, e2] = tangentBasis(h.normal);
    const rad = spread * (1.2 - 0.8 * Math.min(1, Math.max(0, h.quality)));
    for (let i = 0; i < perHold; i++) {
      const r = rad * Math.sqrt(rng());
      const a = rng() * Math.PI * 2;
      const c = r * Math.cos(a), s = r * Math.sin(a);
      for (let j = 0; j < 3; j++) out[k * 3 + j] = h.position[j] + h.normal[j] * lift + e1[j] * c + e2[j] * s;
      k++;
    }
  }
  return out;
}

/** Fixed seed for the topout burst: the same spray on every topout. */
export const BURST_SEED = 0xb0a57;

export interface BurstParticles {
  count: number;
  /** unit launch direction per particle (upper hemisphere), xyz */
  dir: Float32Array;
  /** launch speed, world units / s */
  speed: Float32Array;
  /** lifetime in seconds (the particle fades out over it) */
  life: Float32Array;
  /** 1 = alternate color (white), 0 = main color (orange) */
  alt: Float32Array;
}

/** Seeded topout burst: directions biased upward, speeds 0.6-1.4, lifetimes 0.6-1.0 s, alternating colors. */
export function sampleBurst(count: number, seed = BURST_SEED): BurstParticles {
  const rng = mulberry32(seed);
  const n = Math.max(0, Math.floor(count));
  const dir = new Float32Array(n * 3), speed = new Float32Array(n), life = new Float32Array(n), alt = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const y = 0.25 + 0.75 * rng();
    const a = rng() * Math.PI * 2;
    const r = Math.sqrt(1 - y * y);
    dir.set([r * Math.cos(a), y, r * Math.sin(a)], i * 3);
    speed[i] = 0.6 + 0.8 * rng();
    life[i] = 0.6 + 0.4 * rng();
    alt[i] = i % 2;
  }
  return { count: n, dir, speed, life, alt };
}

/** Burst particle offset from the origin at time t (s): drag-damped launch plus a little gravity. */
export function burstOffset(dir: ArrayLike<number>, i: number, speed: number, t: number): [number, number, number] {
  const k = 3.5, g = 0.35;
  const d = (speed * (1 - Math.exp(-k * t))) / k;
  return [dir[i * 3] * d, dir[i * 3 + 1] * d - 0.5 * g * t * t, dir[i * 3 + 2] * d];
}
