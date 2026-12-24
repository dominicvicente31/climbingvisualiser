/**
 * Baking web boulders for Python training/eval (see web/scripts/bake-boulders.ts and
 * docs/ARCHITECTURE.md, "Boulders: procedural vs baked web").
 *
 * A baked boulder is exactly what the demo shows for a seed: generateBoulder({...DEFAULT_PARAMS, seed})
 * with embed.ts's InfeasibleStart skip rule (seed, seed + 1, ...) already applied. Only holds are kept.
 */
import { ClimbSim, InfeasibleStartError, type Hold } from '../sim/ClimbSim';
import { DEFAULT_PARAMS, generateBoulder } from './generator';
import { mulberry32 } from './noise';

/** Columns per hold row: px, py, pz, nx, ny, nz, quality. */
export const HOLD_COLS = 7;
/** Same limit as embed.ts / env.py MAX_SKIPS. */
export const MAX_SKIPS = 50;

export interface BakedBoulder {
  requested: number; // seed asked for
  used: number; // seed actually shown by the demo (first feasible of requested, requested + 1, ...)
  holds: Hold[];
}

/** Mirrors embed.ts build(): generate, try to start a ClimbSim, skip to seed + 1 on InfeasibleStartError. */
export function bakeSeed(seed: number): BakedBoulder {
  let s = seed;
  for (let attempt = 0; attempt < MAX_SKIPS; attempt++) {
    const g = generateBoulder({ ...DEFAULT_PARAMS, seed: s });
    g.geometry.dispose();
    try {
      new ClimbSim(g.holds, mulberry32(s + 12345));
      return { requested: seed, used: s, holds: g.holds };
    } catch (e) {
      if (!(e instanceof InfeasibleStartError)) throw e;
      s += 1;
    }
  }
  throw new Error(`no climbable boulder in ${MAX_SKIPS} seeds from ${seed}`);
}

/** Flattens holds into rows of HOLD_COLS values. */
export function packHolds(holds: Hold[], out: Float32Array | Float64Array, offset = 0): void {
  holds.forEach((h, i) => {
    const o = offset + i * HOLD_COLS;
    out[o] = h.position[0]; out[o + 1] = h.position[1]; out[o + 2] = h.position[2];
    out[o + 3] = h.normal[0]; out[o + 4] = h.normal[1]; out[o + 5] = h.normal[2];
    out[o + 6] = h.quality;
  });
}

export function unpackHolds(data: ArrayLike<number>, count: number, offset = 0): Hold[] {
  const holds: Hold[] = [];
  for (let i = 0; i < count; i++) {
    const o = offset + i * HOLD_COLS;
    holds.push({
      position: [data[o], data[o + 1], data[o + 2]],
      normal: [data[o + 3], data[o + 4], data[o + 5]],
      quality: data[o + 6],
    });
  }
  return holds;
}

/** Little-endian bytes <-> base64 (atob/btoa exist in browsers and Node 16+). */
export function toBase64(arr: Float32Array | Float64Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

export function float32FromBase64(b64: string): Float32Array {
  const s = atob(b64);
  const bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}
