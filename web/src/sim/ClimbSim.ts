// TS twin of training/climb/sim.py. Keep them identical; ClimbSim.test.ts enforces it
// against shared/fixtures/parity_v2.json. Constants come from shared/sim_spec.json.
import spec from '../../../shared/sim_spec.json';

export const LIMBS = spec.limbs;
export const K = spec.k;
export const OBS_DIM = spec.obs_dim;
export const N_ACTIONS = spec.n_actions;
export const REACH = spec.reach;
export const BODY_OFFSET = spec.body_offset;
export const MAX_STEPS = spec.max_steps;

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
  event: 'invalid' | 'fall' | 'move' | 'topout';
}

const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export class ClimbSim {
  attached: number[] = [-1, -1, -1, -1];
  steps = 0;
  readonly baseY: number;
  readonly topY: number;

  constructor(readonly holds: Hold[], private rng: Rng) {
    if (holds.length < K + LIMBS) throw new Error('need at least K + LIMBS holds');
    const ys = holds.map((h) => h.position[1]);
    this.baseY = Math.min(...ys);
    this.topY = Math.max(...ys);
    this.reset();
  }

  reset(): void {
    let seedI = 0;
    this.holds.forEach((h, i) => {
      if (h.position[1] < this.holds[seedI].position[1]) seedI = i;
    });
    const d = this.holds.map((h, i) => (i === seedI ? Infinity : dist(h.position, this.holds[seedI].position)));
    const near = this.holds.map((_, i) => i).sort((a, b) => d[a] - d[b]).slice(0, LIMBS - 1);
    const group = [seedI, ...near].sort((a, b) => this.holds[a].position[1] - this.holds[b].position[1]);
    this.attached = [group[2], group[3], group[0], group[1]]; // LH, RH, LF, RF
    this.steps = 0;
  }

  com(attached: number[] = this.attached): Vec3 {
    const idx = attached.filter((i) => i >= 0);
    const p: Vec3 = [0, 0, 0];
    const n: Vec3 = [0, 0, 0];
    for (const i of idx) for (let c = 0; c < 3; c++) {
      p[c] += this.holds[i].position[c] / idx.length;
      n[c] += this.holds[i].normal[c] / idx.length;
    }
    const norm = Math.hypot(n[0], n[1], n[2]);
    const u: Vec3 = norm > 1e-6 ? [n[0] / norm, n[1] / norm, n[2] / norm] : [0, 1, 0];
    return [p[0] + u[0] * BODY_OFFSET, p[1] + u[1] * BODY_OFFSET, p[2] + u[2] * BODY_OFFSET];
  }

  candidates(com: Vec3): number[] {
    const d = this.holds.map((h) => dist(h.position, com));
    for (const i of this.attached) if (i >= 0) d[i] = Infinity;
    return this.holds.map((_, i) => i).sort((a, b) => d[a] - d[b]).slice(0, K);
  }

  validMask(): boolean[] {
    const com = this.com();
    const ok = this.candidates(com).map((c) => dist(this.holds[c].position, com) <= REACH);
    return Array.from({ length: N_ACTIONS }, (_, a) => ok[a % K]);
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
    const limb = Math.floor(action / K);
    const slot = action % K;
    const com = this.com();
    const target = this.candidates(com)[slot];
    this.steps += 1;
    const truncated = this.steps >= MAX_STEPS;

    if (dist(this.holds[target].position, com) > REACH) {
      return { reward: spec.invalid_penalty, terminated: false, truncated, event: 'invalid' };
    }
    const remaining = this.attached.filter((i, l) => l !== limb && i >= 0);
    const meanQ = remaining.length ? remaining.reduce((s, i) => s + this.holds[i].quality, 0) / remaining.length : 0;
    const pFall = spec.fall_base * (1 - meanQ) + (remaining.length < 3 ? spec.fall_unstable : 0);
    if (this.rng() < pFall) return { reward: spec.fall_penalty, terminated: true, truncated: false, event: 'fall' };

    const oldY = com[1];
    this.attached[limb] = target;
    const newY = this.com()[1];
    const reward = spec.height_reward * (newY - oldY);
    if (newY >= this.topY - spec.topout_margin) {
      return { reward: reward + spec.topout_bonus, terminated: true, truncated: false, event: 'topout' };
    }
    return { reward, terminated: false, truncated, event: 'move' };
  }

  /** Greedy baseline; also the fallback policy until a trained ONNX model exists. */
  heuristicAction(): number {
    const com = this.com();
    const cand = this.candidates(com);
    let best = -Infinity;
    let bestA = 0;
    for (let l = 0; l < LIMBS; l++) {
      const curY = this.holds[this.attached[l]].position[1];
      cand.forEach((c, s) => {
        if (dist(this.holds[c].position, com) > REACH) return;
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
