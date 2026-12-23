// Climber dot cloud, pure (no Three.js). Each dot is fixed once in bone-local coordinates
// (bone index, t along the bone, offset in the bone frame) from a fixed seed, then re-posed
// every frame from the skeleton's joints. Dots are never resampled, so they never shimmer.
import { mulberry32 } from '../boulder/noise';
import { BONES, FIGURE, LIMB_DEFS, type Skeleton, type V3 } from './Skeleton';

/** Fixed seed: the figure is identical on every boulder. */
export const CLIMBER_DOT_SEED = 0xc11b3e;

/** Shares of the dot budget per body part (sum = 1). */
export const CLIMBER_SHARES = { head: 0.12, torso: 0.28, arm: 0.12, leg: 0.18 } as const;
/** Hands/feet: this much extra density over the last `endFraction` of each limb. */
export const END_DENSITY_BOOST = 0.3;
export const END_FRACTION = 0.15;

const HEAD_BONE = 1;
const TORSO_BONE = 0;

export interface ClimberDots {
  count: number;
  /** bone index per dot (into BONES) */
  bone: Uint8Array;
  /** parameter along the bone, 0 = `from` joint, 1 = `to` joint */
  t: Float32Array;
  /** offset per dot in the bone frame (e1, e2, axis), world units */
  offset: Float32Array;
}

/** Split `total` across parts by share; rounding remainder goes to the torso so the sum is exact. */
export function climberDotCounts(total: number) {
  const head = Math.round(total * CLIMBER_SHARES.head);
  const arm = Math.round(total * CLIMBER_SHARES.arm);
  const leg = Math.round(total * CLIMBER_SHARES.leg);
  const torso = total - head - 2 * arm - 2 * leg;
  return { head, torso, arm, leg };
}

export function buildClimberDots(total: number, H: number, seed = CLIMBER_DOT_SEED): ClimberDots {
  const rng = mulberry32(seed);
  const bone = new Uint8Array(total);
  const t = new Float32Array(total);
  const offset = new Float32Array(total * 3);
  let k = 0;
  const push = (b: number, tt: number, o: V3) => {
    bone[k] = b;
    t[k] = tt;
    offset.set(o, k * 3);
    k++;
  };
  const ring = (r: number): V3 => {
    const a = rng() * Math.PI * 2;
    const rr = r * (0.85 + 0.15 * rng());
    return [rr * Math.cos(a), rr * Math.sin(a), 0];
  };
  const counts = climberDotCounts(total);

  // head: sphere shell around the HEAD joint (t = 1 on the neck->head bone)
  const hr = FIGURE.headRadius * H;
  for (let i = 0; i < counts.head; i++) {
    const z = 2 * ((i + rng()) / counts.head) - 1; // stratified in z for an even shell
    const a = rng() * Math.PI * 2;
    const s = Math.sqrt(1 - z * z);
    const r = hr * (0.85 + 0.15 * rng());
    push(HEAD_BONE, 1, [r * s * Math.cos(a), r * s * Math.sin(a), r * z]);
  }
  // torso: cylinder shell pelvis -> neck
  for (let i = 0; i < counts.torso; i++) push(TORSO_BONE, (i + rng()) / counts.torso, ring(FIGURE.torsoRadius * H));
  // limbs: walk the whole limb (upper + lower) with extra density near the hand / foot
  const mass = 1 - END_FRACTION + END_FRACTION * (1 + END_DENSITY_BOOST);
  for (const L of LIMB_DEFS) {
    const n = L.arm ? counts.arm : counts.leg;
    const a = BONES[L.upperBone].length, b = BONES[L.lowerBone].length;
    const radius = (L.arm ? FIGURE.armRadius : FIGURE.legRadius) * H;
    for (let i = 0; i < n; i++) {
      const u = ((i + rng()) / n) * mass;
      const s = u < 1 - END_FRACTION ? u : 1 - END_FRACTION + (u - (1 - END_FRACTION)) / (1 + END_DENSITY_BOOST);
      const along = s * (a + b);
      if (along < a) push(L.upperBone, along / a, ring(radius));
      else push(L.lowerBone, Math.min(1, (along - a) / b), ring(radius));
    }
  }
  return { count: total, bone, t, offset };
}

/** Write world positions of every dot for the skeleton's current pose into `out` (count * 3). */
export function poseClimberDots(sk: Skeleton, dots: ClimberDots, out: Float32Array): void {
  // per-bone frame: axis along the bone, e1 = body right made orthogonal, e2 = axis x e1
  const frames = BONES.map((B) => {
    const a = sk.joint(B.from), b = sk.joint(B.to);
    let ax: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const l = Math.hypot(ax[0], ax[1], ax[2]);
    ax = l > 1e-12 ? [ax[0] / l, ax[1] / l, ax[2] / l] : [...sk.up]; // before the first pose all joints coincide
    let ref = sk.right;
    if (Math.abs(ref[0] * ax[0] + ref[1] * ax[1] + ref[2] * ax[2]) > 0.95) ref = sk.fwd;
    const d = ref[0] * ax[0] + ref[1] * ax[1] + ref[2] * ax[2];
    let e1: V3 = [ref[0] - d * ax[0], ref[1] - d * ax[1], ref[2] - d * ax[2]];
    const l1 = Math.hypot(e1[0], e1[1], e1[2]);
    e1 = l1 > 1e-12 ? [e1[0] / l1, e1[1] / l1, e1[2] / l1] : [...sk.fwd];
    const e2: V3 = [ax[1] * e1[2] - ax[2] * e1[1], ax[2] * e1[0] - ax[0] * e1[2], ax[0] * e1[1] - ax[1] * e1[0]];
    return { a, b, ax, e1, e2 };
  });
  for (let i = 0; i < dots.count; i++) {
    const f = frames[dots.bone[i]];
    const t = dots.t[i];
    const ox = dots.offset[i * 3], oy = dots.offset[i * 3 + 1], oz = dots.offset[i * 3 + 2];
    for (let c = 0; c < 3; c++) {
      out[i * 3 + c] = f.a[c] + (f.b[c] - f.a[c]) * t + f.e1[c] * ox + f.e2[c] * oy + f.ax[c] * oz;
    }
  }
}

