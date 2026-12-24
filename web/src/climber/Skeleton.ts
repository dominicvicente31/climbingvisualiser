// Pure climber skeleton: fixed bone lengths, two-bone IK, eased targets, rigid falls.
// No Three.js here (plain number arrays) so vitest can check it headless. Both the dot
// view and the solid view read joint positions from this class; neither owns any pose logic.
//
// The skeleton never decides where limbs go: targets (COM, hold positions, hold normals) come
// from ClimbSim via BoulderScene.syncClimber. It only turns those targets into a body.
import { BODY, REACH, type BodyFrame } from '../sim/ClimbSim';

export type V3 = [number, number, number];

/**
 * Body proportions as fractions of figure height H. Read from shared/sim_spec.json "body"
 * (single source of truth, also used by the sim's feasibility rule). See docs/ARCHITECTURE.md,
 * "Climber figure".
 */
export const FIGURE = {
  /** sim reach = reachFraction * H, so H = REACH / reachFraction. */
  reachFraction: 1 / BODY.h_per_reach,
  headRadius: BODY.head_radius,
  neckToHead: BODY.neck_to_head,
  comToNeck: BODY.shoulder_up,
  torsoLength: BODY.shoulder_up + BODY.hip_down,
  torsoRadius: BODY.torso_radius,
  shoulderUp: BODY.shoulder_up,
  shoulderHalf: BODY.shoulder_half,
  hipDown: BODY.hip_down,
  hipHalf: BODY.hip_half,
  upperArm: BODY.upper_arm,
  forearm: BODY.forearm,
  thigh: BODY.thigh,
  shin: BODY.shin,
  armRadius: BODY.arm_radius,
  legRadius: BODY.leg_radius,
  minBendDeg: BODY.bend_min_deg,
  maxBendDeg: BODY.bend_max_deg,
} as const;

/** Figure height for a given sim reach (default: reach from shared/sim_spec.json). */
export const figureHeight = (reach: number = REACH): number => reach * BODY.h_per_reach;

export const J = {
  COM: 0,
  NECK: 1,
  HEAD: 2,
  PELVIS: 3,
  L_SHOULDER: 4,
  R_SHOULDER: 5,
  L_ELBOW: 6,
  R_ELBOW: 7,
  L_HAND: 8,
  R_HAND: 9,
  L_HIP: 10,
  R_HIP: 11,
  L_KNEE: 12,
  R_KNEE: 13,
  L_FOOT: 14,
  R_FOOT: 15,
} as const;
export const JOINT_COUNT = 16;

export type BodyPart = 'torso' | 'head' | 'girdle' | 'arm' | 'leg';
export interface BoneDef {
  from: number;
  to: number;
  /** length as a fraction of H */
  length: number;
  /** visual radius as a fraction of H */
  radius: number;
  part: BodyPart;
}

export const BONES: readonly BoneDef[] = [
  { from: J.PELVIS, to: J.NECK, length: FIGURE.torsoLength, radius: FIGURE.torsoRadius, part: 'torso' }, // 0
  { from: J.NECK, to: J.HEAD, length: FIGURE.neckToHead, radius: FIGURE.headRadius, part: 'head' }, // 1
  { from: J.L_SHOULDER, to: J.R_SHOULDER, length: 2 * FIGURE.shoulderHalf, radius: FIGURE.armRadius, part: 'girdle' }, // 2
  { from: J.L_HIP, to: J.R_HIP, length: 2 * FIGURE.hipHalf, radius: FIGURE.legRadius, part: 'girdle' }, // 3
  { from: J.L_SHOULDER, to: J.L_ELBOW, length: FIGURE.upperArm, radius: FIGURE.armRadius, part: 'arm' }, // 4
  { from: J.L_ELBOW, to: J.L_HAND, length: FIGURE.forearm, radius: FIGURE.armRadius, part: 'arm' }, // 5
  { from: J.R_SHOULDER, to: J.R_ELBOW, length: FIGURE.upperArm, radius: FIGURE.armRadius, part: 'arm' }, // 6
  { from: J.R_ELBOW, to: J.R_HAND, length: FIGURE.forearm, radius: FIGURE.armRadius, part: 'arm' }, // 7
  { from: J.L_HIP, to: J.L_KNEE, length: FIGURE.thigh, radius: FIGURE.legRadius, part: 'leg' }, // 8
  { from: J.L_KNEE, to: J.L_FOOT, length: FIGURE.shin, radius: FIGURE.legRadius, part: 'leg' }, // 9
  { from: J.R_HIP, to: J.R_KNEE, length: FIGURE.thigh, radius: FIGURE.legRadius, part: 'leg' }, // 10
  { from: J.R_KNEE, to: J.R_FOOT, length: FIGURE.shin, radius: FIGURE.legRadius, part: 'leg' }, // 11
];

export interface LimbDef {
  root: number;
  mid: number;
  end: number;
  upperBone: number;
  lowerBone: number;
  /** -1 = left, +1 = right. Left/right differ only by this sign. */
  side: -1 | 1;
  arm: boolean;
}

/** Sim limb order: LH, RH, LF, RF. */
export const LIMB_DEFS: readonly LimbDef[] = [
  { root: J.L_SHOULDER, mid: J.L_ELBOW, end: J.L_HAND, upperBone: 4, lowerBone: 5, side: -1, arm: true },
  { root: J.R_SHOULDER, mid: J.R_ELBOW, end: J.R_HAND, upperBone: 6, lowerBone: 7, side: 1, arm: true },
  { root: J.L_HIP, mid: J.L_KNEE, end: J.L_FOOT, upperBone: 8, lowerBone: 9, side: -1, arm: false },
  { root: J.R_HIP, mid: J.R_KNEE, end: J.R_FOOT, upperBone: 10, lowerBone: 11, side: 1, arm: false },
];

// ---------- small vector helpers (plain arrays) ----------
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const madd = (a: V3, b: V3, s: number): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const vdist = (a: V3, b: V3) => len(sub(a, b));
function norm(a: V3, fallback: V3 = [0, 1, 0]): V3 {
  const l = len(a);
  return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : [...fallback];
}
/** Rotate v about unit axis k by angle (Rodrigues). */
function rotate(v: V3, k: V3, angle: number): V3 {
  const c = Math.cos(angle), s = Math.sin(angle);
  return add(add(scale(v, c), scale(cross(k, v), s)), scale(k, dot(k, v) * (1 - c)));
}

export interface TwoBoneResult {
  mid: V3;
  end: V3;
  /** true when the end effector sits exactly on the target */
  reached: boolean;
}

/** Closest / farthest root-to-end distance allowed by the joint bend limits. */
export function limbExtent(a: number, b: number, minBendDeg = FIGURE.minBendDeg, maxBendDeg = FIGURE.maxBendDeg) {
  const ext = (deg: number) => Math.sqrt(a * a + b * b + 2 * a * b * Math.cos((deg * Math.PI) / 180));
  return { max: ext(minBendDeg), min: ext(maxBendDeg) };
}

/**
 * Analytic two-bone IK. Bone lengths a, b are never changed. The joint bends toward `pole`,
 * one direction only, between minBend and maxBend degrees. A target outside that range is not
 * reached: the limb points straight at it at its maximum (or minimum) extension.
 */
export function solveTwoBone(root: V3, target: V3, a: number, b: number, pole: V3, fallbackPole: V3): TwoBoneResult {
  const { max, min } = limbExtent(a, b);
  const toT = sub(target, root);
  const d0 = len(toT);
  const dir = norm(toT, norm(scale(pole, -1), [0, -1, 0]));
  const d = Math.min(max, Math.max(min, d0));
  let perp = sub(pole, scale(dir, dot(pole, dir)));
  if (len(perp) < 1e-6) perp = sub(fallbackPole, scale(dir, dot(fallbackPole, dir)));
  perp = norm(perp, [1, 0, 0]);
  const cosA = Math.min(1, Math.max(-1, (a * a + d * d - b * b) / (2 * a * d)));
  const sinA = Math.sqrt(1 - cosA * cosA);
  const mid = add(root, add(scale(dir, a * cosA), scale(perp, a * sinA)));
  const end = madd(root, dir, d);
  return { mid, end, reached: d === d0 };
}

export interface SkeletonOptions {
  /** figure height in world units; default REACH / 0.55 */
  height?: number;
  /** exponential ease rate (1/s) for COM, torso frame and IK targets */
  easeRate?: number;
  /** max end-effector speed, in H per second */
  maxLimbSpeed?: number;
  /** max COM speed, in H per second */
  maxComSpeed?: number;
}

interface PoseTarget {
  com: V3;
  fwd: V3;
  up: V3;
  eff: V3[];
}

const HOP_UP = 0.22; // dyno arc height, in H
const HOP_AWAY = 0.08; // dyno arc distance off the wall, in H
const HOP_SPEEDUP = 2.5; // limbs and torso move this much faster during a dyno
const FALL_TILT = 0.9; // rad, figure tips away from the rock
const FALL_GRAVITY = 6; // world units / s^2

export class Skeleton {
  readonly H: number;
  /** joint positions, JOINT_COUNT * 3, world units */
  readonly joints = new Float64Array(JOINT_COUNT * 3);
  /** current torso frame (unit vectors) */
  fwd: V3 = [0, 0, -1];
  up: V3 = [0, 1, 0];
  right: V3 = [1, 0, 0];
  /** which limbs currently have the end effector exactly on their eased target */
  readonly reached = [false, false, false, false];

  private cur?: PoseTarget;
  private tgt?: PoseTarget;
  private easeRate: number;
  private maxLimbSpeed: number;
  private maxComSpeed: number;
  private snapNext = true;
  private fall?: { t: number; pivot: V3; axis: V3; away: V3; frozen: Float64Array; floor: number };
  /** dyno in progress: the torso arcs up and off the wall while the limbs move faster */
  private hop?: { t: number; duration: number };
  private hopOffset: V3 = [0, 0, 0];

  constructor(opts: SkeletonOptions = {}) {
    this.H = opts.height ?? figureHeight();
    this.easeRate = opts.easeRate ?? 10;
    this.maxLimbSpeed = (opts.maxLimbSpeed ?? 4) * this.H;
    this.maxComSpeed = (opts.maxComSpeed ?? 2.5) * this.H;
  }

  /** Bone length in world units. */
  boneLength(i: number): number {
    return BONES[i].length * this.H;
  }

  joint(i: number): V3 {
    return [this.joints[i * 3], this.joints[i * 3 + 1], this.joints[i * 3 + 2]];
  }

  get falling(): boolean {
    return !!this.fall;
  }

  /** Next setTarget jumps straight to the pose (new boulder, reset). Also ends a fall. */
  snap(): void {
    this.snapNext = true;
    this.fall = undefined;
    this.hop = undefined;
    this.hopOffset = [0, 0, 0];
  }

  /**
   * New targets from the sim: the torso frame (ClimbSim.bodyFrame, the single definition shared
   * with the feasibility rule) and the attached hold positions (LH, RH, LF, RF).
   */
  setTarget(frame: BodyFrame, effectors: V3[]): void {
    const { com, fwd, up } = frame;
    this.tgt = { com: [...com], fwd: [...fwd], up: [...up], eff: effectors.map((e) => [...e] as V3) };
    if (this.snapNext || !this.cur) {
      this.cur = { com: [...com], fwd: [...fwd], up: [...up], eff: effectors.map((e) => [...e] as V3) };
      this.snapNext = false;
      this.fall = undefined;
      this.solve();
    }
  }

  /** A dyno: over `duration` seconds the torso arcs up and away from the wall and back, and the
   * limbs travel faster. Bones are still rebuilt by IK every frame, so nothing stretches. */
  startHop(duration = 0.4): void {
    if (this.cur) this.hop = { t: 0, duration };
  }

  get hopping(): boolean {
    return !!this.hop;
  }

  /** Start a rigid fall from the current pose. The body moves as one piece; nothing deforms. */
  startFall(floorY = 0): void {
    if (!this.cur) return;
    this.fall = {
      t: 0,
      pivot: this.joint(J.COM),
      axis: [...this.right],
      away: scale(this.fwd, -1),
      frozen: Float64Array.from(this.joints),
      floor: floorY,
    };
  }

  /** Advance easing (or the fall) by dt seconds and recompute joints. */
  update(dt: number): void {
    if (!this.cur || !this.tgt) return;
    if (this.fall) return this.updateFall(dt);
    const c = this.cur, t = this.tgt;
    let speed = 1;
    this.hopOffset = [0, 0, 0];
    if (this.hop) {
      this.hop.t += dt;
      const s = Math.min(1, this.hop.t / this.hop.duration);
      const lift = Math.sin(Math.PI * s);
      this.hopOffset = add(scale(c.up, HOP_UP * this.H * lift), scale(c.fwd, -HOP_AWAY * this.H * lift));
      speed = HOP_SPEEDUP;
      if (s >= 1) this.hop = undefined;
    }
    const k = 1 - Math.exp(-this.easeRate * speed * dt);
    c.com = approach(c.com, t.com, k, this.maxComSpeed * speed * dt);
    c.eff = c.eff.map((e, i) => approach(e, t.eff[i], k, this.maxLimbSpeed * speed * dt));
    c.up = norm(add(c.up, scale(sub(t.up, c.up), k)));
    c.fwd = norm(add(c.fwd, scale(sub(t.fwd, c.fwd), k)), t.fwd);
    this.solve();
  }

  private set(i: number, p: V3): void {
    this.joints[i * 3] = p[0];
    this.joints[i * 3 + 1] = p[1];
    this.joints[i * 3 + 2] = p[2];
  }

  /** Rebuild every joint from the current (eased) targets. Bone lengths come only from FIGURE. */
  private solve(): void {
    const c = this.cur!;
    const H = this.H;
    const up = c.up;
    const fwd = norm(sub(c.fwd, scale(up, dot(c.fwd, up))), [0, 0, -1]);
    const right = cross(fwd, up);
    this.up = up;
    this.fwd = fwd;
    this.right = right;
    const com = add(c.com, this.hopOffset);
    const neck = madd(com, up, FIGURE.comToNeck * H);
    const pelvis = madd(com, up, -FIGURE.hipDown * H);
    this.set(J.COM, com);
    this.set(J.NECK, neck);
    this.set(J.HEAD, madd(neck, up, FIGURE.neckToHead * H));
    this.set(J.PELVIS, pelvis);
    this.set(J.L_SHOULDER, madd(neck, right, -FIGURE.shoulderHalf * H));
    this.set(J.R_SHOULDER, madd(neck, right, FIGURE.shoulderHalf * H));
    this.set(J.L_HIP, madd(pelvis, right, -FIGURE.hipHalf * H));
    this.set(J.R_HIP, madd(pelvis, right, FIGURE.hipHalf * H));
    const away = scale(fwd, -1);
    LIMB_DEFS.forEach((L, i) => {
      const side = scale(right, L.side);
      // Bend directions are chosen so they can never line up with a reach (that is what flips a joint):
      // holds lie on the wall in front, so elbows point back off the wall (plus out and down), and
      // knees turn out (plus a little up and toward the wall) — never backward, never into the rock.
      const pole = L.arm
        ? add(away, add(scale(side, 0.5), scale(up, -0.5)))
        : add(side, add(scale(up, 0.3), scale(fwd, 0.3)));
      const fallback = L.arm ? away : side;
      const r = solveTwoBone(
        this.joint(L.root),
        c.eff[i],
        this.boneLength(L.upperBone),
        this.boneLength(L.lowerBone),
        pole,
        fallback,
      );
      this.set(L.mid, r.mid);
      this.set(L.end, r.end);
      this.reached[i] = r.reached;
    });
  }

  private updateFall(dt: number): void {
    const f = this.fall!;
    f.t += dt;
    const s = Math.min(1, f.t / 0.8);
    const angle = FALL_TILT * s * s * (3 - 2 * s);
    // rigid transform: rotate about the pivot, then translate (drift off the wall + gravity)
    let minY = Infinity;
    const rotated: V3[] = [];
    for (let i = 0; i < JOINT_COUNT; i++) {
      const p: V3 = [f.frozen[i * 3], f.frozen[i * 3 + 1], f.frozen[i * 3 + 2]];
      const q = add(f.pivot, rotate(sub(p, f.pivot), f.axis, angle));
      rotated.push(q);
      minY = Math.min(minY, q[1]);
    }
    const drop = Math.min(0.5 * FALL_GRAVITY * f.t * f.t, Math.max(0, minY - f.floor));
    const T = add(scale(f.away, 0.35 * this.H * s), [0, -drop, 0]);
    rotated.forEach((q, i) => this.set(i, add(q, T)));
    const R = (v: V3) => rotate(v, f.axis, angle);
    this.up = R(this.cur!.up);
    this.fwd = R(norm(sub(this.cur!.fwd, scale(this.cur!.up, dot(this.cur!.fwd, this.cur!.up)))));
    this.right = cross(this.fwd, this.up);
  }
}

function approach(cur: V3, tgt: V3, k: number, maxStep: number): V3 {
  const d = sub(tgt, cur);
  const l = len(d);
  if (l < 1e-7) return [...tgt];
  const step = Math.min(l * k, maxStep);
  return madd(cur, d, step / l);
}
