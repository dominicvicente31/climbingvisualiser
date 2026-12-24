// TS twin of training/climb/sim.py. Keep them identical; ClimbSim.test.ts enforces it
// against shared/fixtures/parity_v4.json. Constants come from shared/sim_spec.json.
//
// Spec v3 = feasible moves. The body (spec.body) has fixed-length limbs and bend limits.
// bodyFrame() is the ONE definition of the torso pose (COM, facing, up, right, shoulder/hip
// anchors); the Skeleton draws exactly this frame. A move (limb, slot) is valid iff the candidate
// is within REACH of the current COM AND the resulting pose is feasible: every limb's hold lies
// within [min_fold, max_ext] of its anchor and the left hand/foot is not right of the right one.
// If no move is valid the climber is "stuck" (episode ends).
import spec from '../../../shared/sim_spec.json';

export const LIMBS = spec.limbs;
export const K = spec.k;
export const OBS_DIM = spec.obs_dim;
export const N_ACTIONS = spec.n_actions;
export const REACH = spec.reach;
export const BODY_OFFSET = spec.body_offset;
export const MAX_STEPS = spec.max_steps;
export const BODY = spec.body;
/** Figure height in world units. */
export const FIGURE_H = REACH * BODY.h_per_reach;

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
  event: 'invalid' | 'fall' | 'move' | 'topout' | 'stuck';
}
/** Torso pose for a set of attached holds. anchors = left shoulder, right shoulder, left hip, right hip (limb order). */
export interface BodyFrame {
  com: Vec3;
  fwd: Vec3;
  up: Vec3;
  right: Vec3;
  anchors: [Vec3, Vec3, Vec3, Vec3];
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
  const com: Vec3 = [p[0] + u[0] * BODY_OFFSET, p[1] + u[1] * BODY_OFFSET, p[2] + u[2] * BODY_OFFSET];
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
  const sh = BODY.shoulder_up * FIGURE_H, sw = BODY.shoulder_half * FIGURE_H;
  const hd = BODY.hip_down * FIGURE_H, hw = BODY.hip_half * FIGURE_H;
  const neck: Vec3 = [com[0] + up[0] * sh, com[1] + up[1] * sh, com[2] + up[2] * sh];
  const pel: Vec3 = [com[0] - up[0] * hd, com[1] - up[1] * hd, com[2] - up[2] * hd];
  const anchors: [Vec3, Vec3, Vec3, Vec3] = [
    [neck[0] - right[0] * sw, neck[1] - right[1] * sw, neck[2] - right[2] * sw],
    [neck[0] + right[0] * sw, neck[1] + right[1] * sw, neck[2] + right[2] * sw],
    [pel[0] - right[0] * hw, pel[1] - right[1] * hw, pel[2] - right[2] * hw],
    [pel[0] + right[0] * hw, pel[1] + right[1] * hw, pel[2] + right[2] * hw],
  ];
  return { com, fwd, up, right, anchors };
}

export class ClimbSim {
  attached: number[] = [-1, -1, -1, -1];
  steps = 0;
  readonly baseY: number;
  readonly topY: number;
  /** poses reached this episode (heuristic anti-cycling only) */
  private visited = new Set<string>();
  private maskCache?: { key: string; mask: boolean[] };

  constructor(readonly holds: Hold[], private rng: Rng) {
    if (holds.length < K + LIMBS) throw new Error('need at least K + LIMBS holds');
    const ys = holds.map((h) => h.position[1]);
    this.baseY = Math.min(...ys);
    this.topY = Math.max(...ys);
    this.reset();
  }

  /** Torso frame for `attached` (default: current). Single definition shared by sim and Skeleton. */
  bodyFrame(attached: number[] = this.attached): BodyFrame {
    return computeBodyFrame(this.holds, attached);
  }

  /** Every limb within [min_fold, max_ext] of its anchor, and no hand/foot crossing. */
  poseFeasible(attached: number[]): boolean {
    const f = this.bodyFrame(attached);
    const rc: number[] = [];
    for (let l = 0; l < LIMBS; l++) {
      const p = this.holds[attached[l]].position;
      const a = f.anchors[l];
      const dx = p[0] - a[0], dy = p[1] - a[1], dz = p[2] - a[2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > LIMB_MAX[l] + spec.feas_eps || d < LIMB_MIN[l] - spec.feas_eps) return false;
      rc.push((p[0] - f.com[0]) * f.right[0] + (p[1] - f.com[1]) * f.right[1] + (p[2] - f.com[2]) * f.right[2]);
    }
    return rc[0] <= rc[1] + spec.cross_tol && rc[2] <= rc[3] + spec.cross_tol;
  }

  /**
   * Start pose rule (deterministic). For each seed hold in ascending height (stable): group = seed
   * + its 3 nearest holds, sorted by height; feet take the two lowest, hands the two highest
   * (LH, RH, LF, RF = group[2], group[3], group[0], group[1]). Try the 4 left/right swap variants
   * (none, swap hands, swap feet, swap both) and take the first pose that is feasible AND has at
   * least one valid move. Throws InfeasibleStartError if nothing works.
   */
  reset(): void {
    const ys = this.holds.map((h) => h.position[1]);
    const order = this.holds.map((_, i) => i).sort((a, b) => ys[a] - ys[b]);
    for (const seedI of order) {
      const d = this.holds.map((h, i) => (i === seedI ? Infinity : dist(h.position, this.holds[seedI].position)));
      const near = this.holds.map((_, i) => i).sort((a, b) => d[a] - d[b]).slice(0, LIMBS - 1);
      const group = [seedI, ...near].sort((a, b) => ys[a] - ys[b]);
      for (const [swapH, swapF] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const hands = swapH ? [group[3], group[2]] : [group[2], group[3]];
        const feet = swapF ? [group[1], group[0]] : [group[0], group[1]];
        const att = [...hands, ...feet];
        if (this.poseFeasible(att) && this.maskFor(att).some(Boolean)) {
          this.attached = att;
          this.visited = new Set([att.join(',')]);
          this.steps = 0;
          return;
        }
      }
    }
    throw new InfeasibleStartError();
  }

  com(attached: number[] = this.attached): Vec3 {
    return this.bodyFrame(attached).com;
  }

  candidates(com: Vec3, attached: number[] = this.attached): number[] {
    const d = this.holds.map((h) => dist(h.position, com));
    for (const i of attached) if (i >= 0) d[i] = Infinity;
    return this.holds.map((_, i) => i).sort((a, b) => d[a] - d[b]).slice(0, K);
  }

  private maskFor(att: number[]): boolean[] {
    const key = att.join(',');
    if (this.maskCache && this.maskCache.key === key) return this.maskCache.mask;
    const com = this.com(att);
    const mask = new Array<boolean>(N_ACTIONS).fill(false);
    this.candidates(com, att).forEach((c, s) => {
      if (dist(this.holds[c].position, com) > REACH) return;
      for (let l = 0; l < LIMBS; l++) {
        const trial = [...att];
        trial[l] = c;
        mask[l * K + s] = this.poseFeasible(trial);
      }
    });
    this.maskCache = { key, mask };
    return mask;
  }

  /**
   * Per-limb: action = limb * K + slot is valid iff the slot hold is within REACH of the COM and the pose after the move is feasible.
   * Moves back to a pose already visited this episode are masked out unless every feasible move is a revisit,
   * so neither the policy (no memory) nor the heuristic can ping-pong. step() still accepts any feasible move.
   */
  validMask(): boolean[] {
    const mask = this.maskFor(this.attached).slice();
    const cand = this.candidates(this.com());
    const fresh = mask.map((ok, a) => {
      if (!ok) return false;
      const nxt = [...this.attached];
      nxt[Math.floor(a / K)] = cand[a % K];
      return !this.visited.has(nxt.join(','));
    });
    return fresh.some(Boolean) ? fresh : mask;
  }

  observation(): Float32Array {
    const com = this.com();
    const cand = this.candidates(com);
    const o = new Float32Array(OBS_DIM);
    this.attached.forEach((h, l) => {
      if (h < 0) return;
      for (let c = 0; c < 3; c++) o[l * 3 + c] = (this.holds[h].position[c] - com[c]) / REACH;
    });
    cand.forEach((h, s) => {
      for (let c = 0; c < 3; c++) {
        o[12 + s * 3 + c] = (this.holds[h].position[c] - com[c]) / REACH;
        o[12 + 4 * K + s * 3 + c] = this.holds[h].normal[c];
      }
      o[12 + 3 * K + s] = this.holds[h].quality;
    });
    o[OBS_DIM - 1] = (com[1] - this.baseY) / Math.max(this.topY - this.baseY, 1e-6);
    return o;
  }

  step(action: number): StepResult {
    this.steps += 1;
    const truncated = this.steps >= MAX_STEPS;
    if (!Number.isInteger(action) || action < 0 || action >= N_ACTIONS || !this.maskFor(this.attached)[action]) {
      return { reward: spec.invalid_penalty, terminated: false, truncated, event: 'invalid' };
    }
    const limb = Math.floor(action / K);
    const slot = action % K;
    const com = this.com();
    const target = this.candidates(com)[slot];

    const remaining = this.attached.filter((i, l) => l !== limb && i >= 0);
    const meanQ = remaining.length ? remaining.reduce((s, i) => s + this.holds[i].quality, 0) / remaining.length : 0;
    const pFall = spec.fall_base * (1 - meanQ) + (remaining.length < 3 ? spec.fall_unstable : 0);
    if (this.rng() < pFall) return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'fall' };

    const oldY = com[1];
    this.attached[limb] = target;
    this.visited.add(this.attached.join(','));
    const newY = this.com()[1];
    const reward = spec.height_reward * (newY - oldY);
    if (newY >= this.topY - spec.topout_margin) {
      return { reward: reward + spec.topout_bonus, terminated: true, truncated: false, event: 'topout' };
    }
    if (!this.maskFor(this.attached).some(Boolean)) {
      return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'stuck' };
    }
    return { reward, terminated: false, truncated, event: 'move' };
  }

  /**
   * Greedy baseline over valid moves; also the fallback policy until a trained ONNX model exists.
   * Greedy over validMask(), which already excludes revisits when it can.
   * Only call while validMask() has a true entry (stuck ends the episode).
   */
  heuristicAction(): number {
    const com = this.com();
    const cand = this.candidates(com);
    const mask = this.validMask();
    let best = -Infinity;
    let bestA = 0;
    for (let l = 0; l < LIMBS; l++) {
      const curY = this.holds[this.attached[l]].position[1];
      cand.forEach((c, s) => {
        if (!mask[l * K + s]) return;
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
