/**
 * Bakes the demo's boulders (holds only) for Python training/eval.
 *
 *   npm run bake:boulders                          # train pool + val + heldout -> ../assets/boulders/web/
 *   npm run bake:boulders -- --splits val --train-n 2000 --out somewhere
 *   npm run bake:boulders -- --fixture ../shared/fixtures/web_boulders_v1.json   # small parity fixture
 *
 * Per split it writes (format documented in docs/ARCHITECTURE.md, "Boulders: procedural vs baked web"):
 *   <split>.holds.npy  (H, 7)  px py pz nx ny nz quality   float32 (train) / float64 (val, heldout)
 *   <split>.index.npy  (B, 4)  int32: requested_seed, used_seed, row_offset, hold_count
 *   <split>.meta.json  params, seed ranges, dtype, skips, bake time
 * The InfeasibleStart skip rule of embed.ts is applied here: used_seed is the seed the demo would show.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import spec from '../../shared/sim_spec.json';
import { DEFAULT_PARAMS } from '../src/boulder/generator';
import { HOLD_COLS, bakeSeed, packHolds, toBase64, type BakedBoulder } from '../src/boulder/bake';

// Must match training/climb/splits.py (the Python loader checks meta.seed_range against it).
const SPLITS = {
  train: [0, 100_000],
  val: [500_000, 500_200],
  heldout: [1_000_000, 1_000_200],
} as const;
type Split = keyof typeof SPLITS;

/** 15,000 x 470 holds x 7 float32 = 197 MB. 20,000 would be 263 MB. */
const DEFAULT_TRAIN_N = 15_000;

function arg(name: string, fallback?: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

/** Minimal .npy v1.0 writer (little-endian, C order). */
function npy(data: Float32Array | Float64Array | Int32Array, shape: number[]): Buffer {
  const descr = data instanceof Float32Array ? '<f4' : data instanceof Float64Array ? '<f8' : '<i4';
  let header = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${shape.join(', ')}${shape.length === 1 ? ',' : ''}), }`;
  const pre = 10; // magic(6) + version(2) + header_len(2)
  header += ' '.repeat(64 - ((pre + header.length + 1) % 64)) + '\n';
  const head = Buffer.alloc(pre);
  head.write('\x93NUMPY', 0, 'latin1');
  head[6] = 1;
  head[7] = 0;
  head.writeUInt16LE(header.length, 8);
  return Buffer.concat([head, Buffer.from(header, 'latin1'), Buffer.from(data.buffer, data.byteOffset, data.byteLength)]);
}

function seedsFor(split: Split, trainN: number): number[] {
  const [lo, hi] = SPLITS[split];
  if (split !== 'train') return Array.from({ length: hi - lo }, (_, i) => lo + i);
  const n = Math.min(trainN, hi - lo);
  return Array.from({ length: n }, (_, i) => lo + Math.floor((i * (hi - lo)) / n)); // evenly spread
}

function bakeAll(seeds: number[], label: string): BakedBoulder[] {
  const out: BakedBoulder[] = [];
  const t0 = performance.now();
  for (const s of seeds) {
    out.push(bakeSeed(s));
    if (out.length % 1000 === 0) {
      const el = (performance.now() - t0) / 1000;
      console.log(`  ${label}: ${out.length}/${seeds.length}  ${el.toFixed(0)}s`);
    }
  }
  return out;
}

function writeSplit(outDir: string, split: Split, trainN: number): void {
  const seeds = seedsFor(split, trainN);
  const t0 = performance.now();
  const baked = bakeAll(seeds, split);
  const bakeSeconds = (performance.now() - t0) / 1000;
  const totalHolds = baked.reduce((a, b) => a + b.holds.length, 0);
  const dtype = split === 'train' ? 'float32' : 'float64';
  const holds = dtype === 'float32' ? new Float32Array(totalHolds * HOLD_COLS) : new Float64Array(totalHolds * HOLD_COLS);
  const index = new Int32Array(baked.length * 4);
  let row = 0;
  baked.forEach((b, i) => {
    packHolds(b.holds, holds, row * HOLD_COLS);
    index.set([b.requested, b.used, row, b.holds.length], i * 4);
    row += b.holds.length;
  });
  const holdsBuf = npy(holds, [totalHolds, HOLD_COLS]);
  writeFileSync(join(outDir, `${split}.holds.npy`), holdsBuf);
  writeFileSync(join(outDir, `${split}.index.npy`), npy(index, [baked.length, 4]));
  const skipped = baked.filter((b) => b.used !== b.requested).map((b) => [b.requested, b.used]);
  const meta = {
    format: 'web-boulders-v1',
    split,
    spec_version: spec.version,
    params: { ...DEFAULT_PARAMS, seed: undefined },
    seed_range: SPLITS[split],
    n_boulders: baked.length,
    n_holds_total: totalHolds,
    dtype,
    columns: ['px', 'py', 'pz', 'nx', 'ny', 'nz', 'quality'],
    skipped,
    bake_seconds: Math.round(bakeSeconds * 10) / 10,
  };
  writeFileSync(join(outDir, `${split}.meta.json`), JSON.stringify(meta, null, 1));
  console.log(
    `${split}: ${baked.length} boulders, ${totalHolds} holds, ${(holdsBuf.length / 1e6).toFixed(1)} MB, ` +
      `${skipped.length} infeasible-start skips, ${bakeSeconds.toFixed(1)}s`,
  );
}

/** Small committed fixture: a few seeds, float32 holds as base64, for the TS and Python parity tests. */
function writeFixture(path: string, seeds: number[]): void {
  const boulders = seeds.map((s) => {
    const b = bakeSeed(s);
    const arr = new Float32Array(b.holds.length * HOLD_COLS);
    packHolds(b.holds, arr);
    return { requested: b.requested, used: b.used, count: b.holds.length, holds_f32_b64: toBase64(arr) };
  });
  const fixture = {
    _comment: 'Regenerate with: cd web && npm run bake:boulders -- --fixture ../shared/fixtures/web_boulders_v1.json',
    format: 'web-boulders-v1',
    spec_version: spec.version,
    params: { ...DEFAULT_PARAMS, seed: undefined },
    columns: ['px', 'py', 'pz', 'nx', 'ny', 'nz', 'quality'],
    boulders,
  };
  writeFileSync(path, JSON.stringify(fixture, null, 1) + '\n');
  console.log(`fixture: ${seeds.join(', ')} -> ${path}`);
}

const fixture = arg('fixture');
if (fixture) {
  writeFixture(resolve(fixture), (arg('fixture-seeds', '500000') as string).split(',').map(Number));
} else {
  const outDir = resolve(arg('out', '../assets/boulders/web') as string);
  mkdirSync(outDir, { recursive: true });
  const trainN = Number(arg('train-n', String(DEFAULT_TRAIN_N)));
  const splits = (arg('splits', 'val,heldout,train') as string).split(',') as Split[];
  for (const s of splits) {
    if (!(s in SPLITS)) throw new Error(`unknown split ${s}`);
    writeSplit(outDir, s, trainN);
  }
}
