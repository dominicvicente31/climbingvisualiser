// TS twin of training/climb/sim.py. Keep them identical; ClimbSim.test.ts enforces it
// against shared/fixtures/parity_v5.json. Constants come from shared/sim_spec.json.
//
// Spec v3 = feasible moves. The body (spec.body) has fixed-length limbs and bend limits.
// bodyFrame() is the ONE definition of the torso pose (COM, facing, up, right, shoulder/hip
// anchors); the Skeleton draws exactly this frame. A pose is feasible iff every limb's hold lies
// within [min_fold, max_ext] of its anchor, feet are at least FOOT_BELOW_HIP below their hip
// anchor along `up`, and the left hand/foot is not right of the right one.
// If no move is valid the climber is "stuck" (episode ends).
//
// Spec v5 = dynamic moves (see docs/ARCHITECTURE.md "Dynamic moves (spec v5)"):
//  * K = K_NEAR + K_FAR + K_FOOT candidate slots (near | highest within dyno_reach_com | foot zone);
//    empty slots hold hold-index -1 (masked, zero features). `reach` only scales H and the obs.
//  * STATIC move: target within the limb's max extension of its CURRENT anchor. DYNO (hands only):
//    beyond that but within dyno_reach_factor * max extension. Both need a feasible resulting pose.
//  * Difficulty D in [0, 1] per (limb, slot) drives energy cost and fall probability.
//  * Energy E in [0, 1]; E <= 0 after paying a move = 'pumped'.
//  * rng draws in step(): invalid action -> none; else draw 1 = fall check (always), draw 2 = dyno
//    landing check (dynos only, only if draw 1 did not fall).
import spec from '../../../shared/sim_spec.json';

export const LIMBS = spec.limbs;
export const K = spec.k;
export const K_NEAR = spec.k_near;
export const K_FAR = spec.k_far;
export const K_FOOT = spec.k_foot;
export const OBS_DIM = spec.obs_dim;
export const N_ACTIONS = spec.n_actions;
if (K !== K_NEAR + K_FAR + K_FOOT || OBS_DIM !== 15 + 13 * K || N_ACTIONS !== LIMBS * K) {
  throw new Error('sim_spec.json is internally inconsistent');
}
export const REACH = spec.reach;
export const BODY_OFFSET = spec.body_offset;
export const MAX_STEPS = spec.max_steps;
export const BODY = spec.body;
/** Figure height in world units. */
export const FIGURE_H = REACH * BODY.h_per_reach;
/** Feet must be at least this far below their hip anchor along the torso up axis. */
const FOOT_BELOW_HIP = BODY.foot_below_hip * FIGURE_H;
/** Foot-zone point = COM - up * FOOT_ZONE_DROP. */
const FOOT_ZONE_DROP = (BODY.hip_down + spec.foot_zone_leg_frac * (BODY.thigh + BODY.shin)) * FIGURE_H;
const START_HAND_RISE = spec.start_hand_rise * FIGURE_H;
/** Torso posture grid (units of H along the frame's up axis), fixed iteration order, integer steps. */
const POSTURE_KMIN = Math.round(BODY.posture_min / BODY.posture_step);
const POSTURE_N = Math.round((BODY.posture_max - BODY.posture_min) / BODY.posture_step) + 1;
const POSTURE_GRID: number[] = Array.from({ length: POSTURE_N }, (_, k) => (POSTURE_KMIN + k) * BODY.posture_step);
const POSTURE_TARGET = BODY.posture_target;

const extent = (a: number, b: number, bendDeg: number) =>
  Math.sqrt(a * a + b * b + 2 * a * b * Math.cos((bendDeg * Math.PI) / 180));
const ARM: [number, number] = [BODY.upper_arm * FIGURE_H, BODY.forearm * FIGURE_H];
const LEG: [number, number] = [BODY.thigh * FIGURE_H, BODY.shin * FIGURE_H];
/** Per-limb allowed anchor-to-hold distance (LH, RH, LF, RF). */
export const LIMB_MAX = [0, 1, 2, 3].map((l) => extent(...(l < 2 ? ARM : LEG), BODY.bend_min_deg));
export const LIMB_MIN = [0, 1, 2, 3].map((l) => extent(...(l < 2 ? ARM : LEG), BODY.bend_max_deg));

export type Vec3 = [number, number, number];
export interface Hold {
  position: Vec3;
  normal: Vec3;
  quality: number;
}
export type Rng = () => number;
export interface StepResult {
  reward: number;
  terminated: boolean;
  truncated: boolean;
  event: 'invalid' | 'fall' | 'move' | 'dyno' | 'dyno_fail' | 'pumped' | 'topout' | 'stuck';
}
/** Torso pose for a set of attached holds. anchors = left shoulder, right shoulder, left hip, right hip (limb order). */
export interface BodyFrame {
  com: Vec3;
  fwd: Vec3;
  up: Vec3;
  right: Vec3;
  anchors: [Vec3, Vec3, Vec3, Vec3];
  /** False when no posture offset on the grid gives a feasible pose (frame is then at offset 0). */
  feasible: boolean;
}

/** Cached move table for one pose (see ClimbSim.movesFor). */
interface Moves {
  mask: boolean[];
  kind: number[];
  dist: number[];
  cand: number[];
  diff: number[];
}

/** Indices sorted ascending by value, ties by index (stable); Infinity-safe. */
function argsortStable(v: number[]): number[] {
  return v.map((_, i) => i).sort((a, b) => (v[a] < v[b] ? -1 : v[a] > v[b] ? 1 : a - b));
}

/** Thrown by the ClimbSim constructor / reset() when a boulder has no feasible start pose. */
export class InfeasibleStartError extends Error {
  constructor(message = 'no feasible start pose with a valid move') {
    super(message);
    this.name = 'InfeasibleStartError';
  }
}

const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const WORLD_UP: Vec3 = [0, 1, 0];
const dot3 = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function norm3(v: Vec3, fallback: Vec3): Vec3 {
  const l = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  return l > 1e-9 ? [v[0] / l, v[1] / l, v[2] / l] : [...fallback];
}

/** The torso frame of the climber for `attached` holds. Pure function: used by the sim AND the Skeleton. */
export function computeBodyFrame(holds: Hold[], attached: number[]): BodyFrame {
  const idx = attached.filter((i) => i >= 0);
  const m = idx.length;
  const p: Vec3 = [0, 0, 0];
  const n: Vec3 = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    let sp = 0, sn = 0;
    for (const i of idx) {
      sp += holds[i].position[c];
      sn += holds[i].normal[c];
    }
    p[c] = sp / m;
    n[c] = sn / m;
  }
  const ln = Math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  const u: Vec3 = ln > 1e-6 ? [n[0] / ln, n[1] / ln, n[2] / ln] : WORLD_UP;
  const com0: Vec3 = [p[0] + u[0] * BODY_OFFSET, p[1] + u[1] * BODY_OFFSET, p[2] + u[2] * BODY_OFFSET];
  // face the rock; up = world up projected on the tangent plane, blended toward world up on
  // near-horizontal surfaces so the head stays above the hips
  const nn = norm3(n, [0, 0, 1]);
  const d = dot3(WORLD_UP, nn);
  const t: Vec3 = [WORLD_UP[0] - nn[0] * d, WORLD_UP[1] - nn[1] * d, WORLD_UP[2] - nn[2] * d];
  const blend = Math.max(0, BODY.horizontal_blend - Math.sqrt(dot3(t, t)));
  const up = norm3([t[0], t[1] + blend, t[2]], WORLD_UP);
  const fr: Vec3 = [-nn[0], -nn[1], -nn[2]];
  const k = dot3(fr, up);
  const fwd = norm3([fr[0] - up[0] * k, fr[1] - up[1] * k, fr[2] - up[2] * k], [0, 0, -1]);
  const right: Vec3 = [
    fwd[1] * up[2] - fwd[2] * up[1],
    fwd[2] * up[0] - fwd[0] * up[2],
    fwd[0] * up[1] - fwd[1] * up[0],
  ];
  // Torso posture solve: com = base_com + up * tp * H for tp on POSTURE_GRID (fixed order). Among the tp
  // whose pose is feasible (limb extension / min fold, foot rule, no crossing) pick the one minimising
  // sum_l (d_l / LIMB_MAX_l - posture_target)^2; ties: smaller |tp|, then lower tp. None feasible =>
  // infeasible pose, frame at tp = 0. Mirrors ClimbSim._frame_ok in sim.py exactly.
  let best: { cost: number; abs: number; tp: number; com: Vec3; anchors: [Vec3, Vec3, Vec3, Vec3] } | null = null;
  for (const tp of POSTURE_GRID) {
    const off = tp * FIGURE_H;
    const c: Vec3 = [com0[0] + up[0] * off, com0[1] + up[1] * off, com0[2] + up[2] * off];
    const anchors = anchorsFor(c, up, right);
    let cost = 0;
    let ok = true;
    const rc: number[] = [];
    for (let l = 0; l < LIMBS; l++) {
      const pp = holds[attached[l]].position;
      const a = anchors[l];
      const dx = pp[0] - a[0], dy = pp[1] - a[1], dz = pp[2] - a[2];
      const d2 = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d2 > LIMB_MAX[l] + spec.feas_eps || d2 < LIMB_MIN[l] - spec.feas_eps) { ok = false; break; }
      if (l >= 2 && dx * up[0] + dy * up[1] + dz * up[2] > -FOOT_BELOW_HIP + spec.feas_eps) { ok = false; break; }
      const e = d2 / LIMB_MAX[l] - POSTURE_TARGET;
      cost = cost + e * e;
      rc.push((pp[0] - c[0]) * right[0] + (pp[1] - c[1]) * right[1] + (pp[2] - c[2]) * right[2]);
    }
    if (!ok || !(rc[0] <= rc[1] + spec.cross_tol && rc[2] <= rc[3] + spec.cross_tol)) continue;
    const ab = Math.abs(tp);
    if (best === null || cost < best.cost || (cost === best.cost && (ab < best.abs || (ab === best.abs && tp < best.tp)))) {
      best = { cost, abs: ab, tp, com: c, anchors };
    }
  }
  if (best === null) return { com: com0, fwd, up, right, anchors: anchorsFor(com0, up, right), feasible: false };
  return { com: best.com, fwd, up, right, anchors: best.anchors, feasible: true };
}

function anchorsFor(com: Vec3, up: Vec3, right: Vec3): [Vec3, Vec3, Vec3, Vec3] {
  const sh = BODY.shoulder_up * FIGURE_H, sw = BODY.shoulder_half * FIGURE_H;
  const hd = BODY.hip_down * FIGURE_H, hw = BODY.hip_half * FIGURE_H;
  const neck: Vec3 = [com[0] + up[0] * sh, com[1] + up[1] * sh, com[2] + up[2] * sh];
  const pel: Vec3 = [com[0] - up[0] * hd, com[1] - up[1] * hd, com[2] - up[2] * hd];
  return [
    [neck[0] - right[0] * sw, neck[1] - right[1] * sw, neck[2] - right[2] * sw],
    [neck[0] + right[0] * sw, neck[1] + right[1] * sw, neck[2] + right[2] * sw],
    [pel[0] - right[0] * hw, pel[1] - right[1] * hw, pel[2] - right[2] * hw],
    [pel[0] + right[0] * hw, pel[1] + right[1] * hw, pel[2] + right[2] * hw],
  ];
}

export interface ClimbSimOptions {
  /**
   * Multiplies every fall term (fall_scale, fail_diff, fatigue_fall, dyno_fail_base, dyno_fail_poor).
   * Default 1 = the spec exactly (what models are trained on); x * 1 is exact, so behaviour is bit-identical.
   * Web-only difficulty knob: training/climb/sim.py has no equivalent and always runs at 1.
   */
  fallScale?: number;
}

export class ClimbSim {
  attached: number[] = [-1, -1, -1, -1];
  steps = 0;
  readonly baseY: number;
  readonly topY: number;
  /** poses reached this episode (heuristic anti-cycling only) */
  private visited = new Set<string>();
  /** Energy E in [0, 1]; 1 at reset. */
  energy = 1.0;
  private maskCache?: { key: string; moves: Moves };
  private frameCache = new Map<string, BodyFrame>();

  /** Fall-term multiplier this sim was built with (1 = spec). */
  readonly fallScale: number;
  private readonly fallK: { scale: number; diff: number; fatigue: number; dynoBase: number; dynoPoor: number };

  constructor(readonly holds: Hold[], private rng: Rng, opts: ClimbSimOptions = {}) {
    const fs = opts.fallScale ?? 1;
    if (!(fs >= 0) || !Number.isFinite(fs)) throw new Error('fallScale must be a finite number >= 0');
    this.fallScale = fs;
    this.fallK = {
      scale: spec.fall_scale * fs,
      diff: spec.fail_diff * fs,
      fatigue: spec.fatigue_fall * fs,
      dynoBase: spec.dyno_fail_base * fs,
      dynoPoor: spec.dyno_fail_poor * fs,
    };
    if (holds.length < K_NEAR + LIMBS) throw new Error('need at least K_NEAR + LIMBS holds');
    const ys = holds.map((h) => h.position[1]);
    this.baseY = Math.min(...ys);
    this.topY = Math.max(...ys);
    this.reset();
  }

  /** Torso frame for `attached` (default: current). Single definition shared by sim and Skeleton. */
  bodyFrame(attached: number[] = this.attached): BodyFrame {
    const key = attached.join(',');
    let f = this.frameCache.get(key);
    if (!f) {
      f = computeBodyFrame(this.holds, attached);
      if (this.frameCache.size > 20000) this.frameCache.clear();
      this.frameCache.set(key, f);
    }
    return f;
  }

  /**
   * Some torso posture offset makes the pose feasible: every limb within [min_fold, max_ext] of its
   * anchor, feet at least FOOT_BELOW_HIP below their hip anchor along `up`, no hand/foot crossing.
   */
  poseFeasible(attached: number[]): boolean {
    return this.bodyFrame(attached).feasible;
  }

  /**
   * Start pose rule (deterministic, v5). For each seed hold in ascending height (stable): feet = the
   * seed and its nearest hold; hands = the two holds nearest (excluding the feet) to the point
   * START_HAND_RISE straight above the seed. Each pair is sorted by height (stable). Try the 4
   * left/right swap variants (none, swap hands, swap feet, swap both) and take the first pose that is
   * feasible AND has at least one valid move. Throws InfeasibleStartError if nothing works.
   */
  reset(): void {
    const ys = this.holds.map((h) => h.position[1]);
    const order = argsortStable(ys);
    for (const seedI of order) {
      const d = this.holds.map((h, i) => (i === seedI ? Infinity : dist(h.position, this.holds[seedI].position)));
      const foot2 = argsortStable(d)[0];
      const sp = this.holds[seedI].position;
      const above: Vec3 = [sp[0], sp[1] + START_HAND_RISE, sp[2]];
      const dh = this.holds.map((h, i) => (i === seedI || i === foot2 ? Infinity : dist(h.position, above)));
      const h2 = argsortStable(dh).slice(0, 2);
      const feetS = [seedI, foot2].sort((a, b) => ys[a] - ys[b]);
      const handsS = [...h2].sort((a, b) => ys[a] - ys[b]);
      for (const [swapH, swapF] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const hands = swapH ? [handsS[1], handsS[0]] : handsS;
        const feet = swapF ? [feetS[1], feetS[0]] : feetS;
        const att = [...hands, ...feet];
        if (this.poseFeasible(att) && this.movesFor(att).mask.some(Boolean)) {
          this.attached = att;
          this.visited = new Set([att.join(',')]);
          this.steps = 0;
          this.energy = 1.0;
          return;
        }
      }
    }
    throw new InfeasibleStartError();
  }

  com(attached: number[] = this.attached): Vec3 {
    return this.bodyFrame(attached).com;
  }

  /** Candidate slots and the distance of every hold to `com`. Slots hold -1 when empty (sentinel). */
  private candD(com: Vec3, up: Vec3, att: number[]): { cand: number[]; d: number[] } {
    const d = this.holds.map((h) => dist(h.position, com));
    const free = d.slice();
    for (const i of att) if (i >= 0) free[i] = Infinity;
    const near = argsortStable(free)
      .slice(0, K_NEAR)
      .map((i) => (Number.isFinite(free[i]) ? i : -1));
    const taken = new Set<number>(near.filter((i) => i >= 0));
    for (const i of att) if (i >= 0) taken.add(i);
    const ok: number[] = [];
    for (let i = 0; i < d.length; i++) if (d[i] <= spec.dyno_reach_com && !taken.has(i)) ok.push(i);
    ok.sort((a, b) => this.holds[b].position[1] - this.holds[a].position[1] || a - b); // highest first, ties by index
    const far = ok.slice(0, K_FAR);
    while (far.length < K_FAR) far.push(-1);
    for (const i of far) if (i >= 0) taken.add(i);
    // foot zone: free holds nearest the point where a naturally extended foot lands
    const zone: Vec3 = [com[0] - up[0] * FOOT_ZONE_DROP, com[1] - up[1] * FOOT_ZONE_DROP, com[2] - up[2] * FOOT_ZONE_DROP];
    const dz = this.holds.map((h, i) => (taken.has(i) ? Infinity : dist(h.position, zone)));
    const foot = argsortStable(dz)
      .slice(0, K_FOOT)
      .map((i) => (Number.isFinite(dz[i]) ? i : -1));
    return { cand: [...near, ...far, ...foot], d };
  }

  /** K candidate slots: near | highest within dyno_reach_com | foot zone. Empty slot = -1. */
  candidates(com: Vec3, attached: number[] = this.attached): number[] {
    return this.candD(com, this.bodyFrame(attached).up, attached).cand;
  }

  /**
   * For pose `att`: mask (allowed moves), kind (0 none, 1 static, 2 dyno), dist (anchor-to-target
   * distance of each allowed move), cand (K slots, -1 empty), diff (difficulty D in [0, 1] for every
   * limb/slot with a candidate; 1 for dyno-range moves).
   */
  private movesFor(att: number[]): Moves {
    const key = att.join(',');
    if (this.maskCache && this.maskCache.key === key) return this.maskCache.moves;
    const f = this.bodyFrame(att);
    const { cand } = this.candD(f.com, f.up, att);
    const mask = new Array<boolean>(N_ACTIONS).fill(false);
    const kind = new Array<number>(N_ACTIONS).fill(0);
    const dists = new Array<number>(N_ACTIONS).fill(0);
    const diff = new Array<number>(N_ACTIONS).fill(0);
    cand.forEach((c, s) => {
      if (c < 0) return;
      const p = this.holds[c].position;
      const steep = Math.max(0, -this.holds[c].normal[1]);
      for (let l = 0; l < LIMBS; l++) {
        const a = f.anchors[l];
        const dx = p[0] - a[0], dy = p[1] - a[1], dz = p[2] - a[2];
        const dd = Math.sqrt(dx * dx + dy * dy + dz * dz);
        let k: number;
        if (dd <= LIMB_MAX[l] + spec.feas_eps) k = 1;
        else k = l < 2 && dd <= spec.dyno_reach_factor * LIMB_MAX[l] ? 2 : 0;
        if (k === 2) diff[l * K + s] = 1;
        else {
          const r = dd / LIMB_MAX[l];
          const dv = spec.diff_w_reach * (r * r) + spec.diff_w_hold * (1 - this.holds[c].quality) + spec.diff_w_steep * steep;
          diff[l * K + s] = Math.min(1, Math.max(0, dv));
        }
        if (k === 0) continue;
        const trial = [...att];
        trial[l] = c;
        if (this.poseFeasible(trial)) {
          mask[l * K + s] = true;
          kind[l * K + s] = k;
          dists[l * K + s] = dd;
        }
      }
    });
    const moves: Moves = { mask, kind, dist: dists, cand, diff };
    this.maskCache = { key, moves };
    return moves;
  }

  /** 'move' (static), 'dyno' or null (not allowed) for an action in the current pose. */
  moveKind(action: number): 'move' | 'dyno' | null {
    const k = this.movesFor(this.attached).kind[action];
    return k === 1 ? 'move' : k === 2 ? 'dyno' : null;
  }

  /**
   * Per-limb: action = limb * K + slot is valid iff the slot holds a candidate, the move is static or a
   * (hand) dyno and the pose after the move is feasible.
   * Moves back to a pose already visited this episode are masked out unless every feasible move is a revisit,
   * so neither the policy (no memory) nor the heuristic can ping-pong. step() still accepts any feasible move.
   */
  validMask(): boolean[] {
    const { mask: m, cand } = this.movesFor(this.attached);
    const mask = m.slice();
    const fresh = mask.map((ok, a) => {
      if (!ok) return false;
      const nxt = [...this.attached];
      nxt[Math.floor(a / K)] = cand[a % K];
      return !this.visited.has(nxt.join(','));
    });
    return fresh.some(Boolean) ? fresh : mask;
  }

  /**
   * Layout (OBS_DIM = 15 + 13K): [0:12] limb holds rel. to COM / REACH; [12:12+3K] candidate rel. pos / REACH;
   * K qualities; 3K normals; K LH-dyno flags; K RH-dyno flags; 4K move difficulties D (limb * K + slot);
   * E; steps / MAX_STEPS; COM height fraction. Empty (-1) slots are all zeros.
   */
  observation(): Float32Array {
    const com = this.com();
    const { kind, cand, diff } = this.movesFor(this.attached);
    const o = new Float32Array(OBS_DIM);
    this.attached.forEach((h, l) => {
      if (h < 0) return;
      for (let c = 0; c < 3; c++) o[l * 3 + c] = (this.holds[h].position[c] - com[c]) / REACH;
    });
    cand.forEach((h, s) => {
      if (h < 0) return;
      for (let c = 0; c < 3; c++) {
        o[12 + s * 3 + c] = (this.holds[h].position[c] - com[c]) / REACH;
        o[12 + 4 * K + s * 3 + c] = this.holds[h].normal[c];
      }
      o[12 + 3 * K + s] = this.holds[h].quality;
      o[12 + 7 * K + s] = kind[s] === 2 ? 1 : 0;
      o[12 + 8 * K + s] = kind[K + s] === 2 ? 1 : 0;
      for (let l = 0; l < LIMBS; l++) o[12 + 9 * K + l * K + s] = diff[l * K + s];
    });
    o[12 + 13 * K] = this.energy;
    o[13 + 13 * K] = this.steps / MAX_STEPS;
    o[OBS_DIM - 1] = (com[1] - this.baseY) / Math.max(this.topY - this.baseY, 1e-6);
    return o;
  }

  step(action: number): StepResult {
    this.steps += 1;
    const truncated = this.steps >= MAX_STEPS;
    const { mask, kind, cand, diff } = this.movesFor(this.attached);
    if (!Number.isInteger(action) || action < 0 || action >= N_ACTIONS || !mask[action]) {
      return { reward: spec.invalid_penalty, terminated: false, truncated, event: 'invalid' };
    }
    const limb = Math.floor(action / K);
    const slot = action % K;
    const target = cand[slot];
    const isDyno = kind[action] === 2;
    const com = this.com();

    const remaining = this.attached.filter((i, l) => l !== limb && i >= 0);
    const qMin = remaining.length ? Math.min(...remaining.map((i) => this.holds[i].quality)) : 0;
    const dMove = diff[action];
    const tired = 1 - this.energy;
    const fk = this.fallK;
    let pFall = fk.scale * Math.pow(1 - qMin, spec.fall_exp);
    pFall = pFall + fk.diff * dMove * (1 + spec.fatigue_gain * tired);
    pFall = pFall + fk.fatigue * (tired * tired);
    pFall = pFall + (remaining.length < 3 ? spec.fall_unstable : 0);
    if (this.rng() < pFall) return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'fall' }; // draw 1 (always)
    if (isDyno) {
      const qT = this.holds[target].quality;
      const pFail = this.fallK.dynoBase + this.fallK.dynoPoor * ((1 - qT) * (1 - qT));
      if (this.rng() < pFail) return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'dyno_fail' }; // draw 2 (dynos only)
    }

    const cost = isDyno
      ? spec.energy_dyno_base + spec.energy_dyno_diff * dMove
      : spec.energy_move_base + spec.energy_move_diff * dMove;
    const e = this.energy - cost;
    if (e <= 0) {
      this.energy = 0;
      return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'pumped' };
    }

    const oldY = com[1];
    this.attached[limb] = target;
    this.visited.add(this.attached.join(','));
    const a = this.attached;
    const meanQ =
      (this.holds[a[0]].quality + this.holds[a[1]].quality + this.holds[a[2]].quality + this.holds[a[3]].quality) / 4;
    this.energy = Math.min(1, Math.max(0, e + spec.energy_regen * meanQ));
    const newY = this.com()[1];
    const reward = spec.height_reward * (newY - oldY);
    if (newY >= this.topY - spec.topout_margin) {
      return { reward: reward + spec.topout_bonus, terminated: true, truncated: false, event: 'topout' };
    }
    if (!this.movesFor(this.attached).mask.some(Boolean)) {
      return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'stuck' };
    }
    return { reward, terminated: false, truncated, event: isDyno ? 'dyno' : 'move' };
  }

  /**
   * Greedy baseline over valid moves; also the fallback policy until a trained ONNX model exists.
   * Greedy over validMask(), which already excludes revisits when it can.
   * Only call while validMask() has a true entry (stuck ends the episode).
   */
  heuristicAction(): number {
    const cand = this.movesFor(this.attached).cand;
    const mask = this.validMask();
    let best = -Infinity;
    let bestA = 0;
    for (let l = 0; l < LIMBS; l++) {
      const curY = this.holds[this.attached[l]].position[1];
      cand.forEach((c, s) => {
        if (c < 0 || !mask[l * K + s]) return;
        const score = this.holds[c].position[1] - curY + 0.3 * this.holds[c].quality;
        if (score > best + 1e-9) {
          best = score;
          bestA = l * K + s;
        }
      });
    }
    return bestA;
  }
}
