import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import spec from '../../../shared/sim_spec.json';
import type { Hold } from '../sim/ClimbSim';
import { fbm3, mulberry32 } from './noise';

export interface BoulderParams {
  seed: number;
  roughness: number; // 0..1  surface lumpiness
  elongation: number; // 0.7..1.6  stretch along x
  holdCount: number; // number of climbable holds
  detail: number; // icosphere subdivision (4 = fast, 6 = pretty)
}

export const DEFAULT_PARAMS: BoulderParams = { seed: 1, roughness: 0.35, elongation: 1.1, holdCount: spec.default_n_holds, detail: 5 };

export interface GeneratedBoulder {
  params: BoulderParams;
  geometry: THREE.BufferGeometry;
  holds: Hold[];
}

/**
 * Procedural boulder for the live demo: a displaced icosphere with a flattened base.
 * Hold detection here is a placeholder (Poisson-ish sampling of surface vertices);
 * replace with curvature-based detection when moving to scanned rocks.
 *
 * NOTE: training uses its own boulders (Python). The web demo can also load baked ones
 * (see loadBakedBoulder) so what you watch is what the policy trained on.
 */
export function generateBoulder(params: BoulderParams): GeneratedBoulder {
  const { seed, roughness, elongation, holdCount, detail } = params;
  let geo: THREE.BufferGeometry = new THREE.IcosahedronGeometry(1, detail);
  geo.deleteAttribute('normal');
  geo.deleteAttribute('uv');
  geo = mergeVertices(geo);

  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const v = new THREE.Vector3();
  const sx = elongation, sy = 0.9, sz = 1 / Math.sqrt(elongation);
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).normalize();
    const lumps = fbm3(v.x * 1.6 + 5, v.y * 1.6 + 5, v.z * 1.6 + 5, seed, 2) - 0.5;
    const detailN = fbm3(v.x * 5 + 9, v.y * 5 + 9, v.z * 5 + 9, seed + 7, 4) - 0.5;
    const r = 1 + roughness * (1.2 * lumps + 0.5 * detailN);
    let y = v.y * r * sy;
    if (y < -0.35) y = -0.35 + (y + 0.35) * 0.05; // flat-ish base
    pos.setXYZ(i, v.x * r * sx, y, v.z * r * sz);
  }
  geo.computeBoundingBox();
  geo.translate(0, -geo.boundingBox!.min.y, 0);
  geo.computeVertexNormals();
  pos.needsUpdate = true;

  return { params, geometry: geo, holds: sampleHolds(geo, seed, holdCount) };
}

/**
 * Candidate hold points are random points on the triangle surface (area-weighted, normals
 * interpolated), NOT mesh vertices: an icosphere has only a few hundred vertices, far fewer
 * than the ~470 holds the climber-scale sim needs. Then greedy min-separation selection.
 */
function sampleHolds(geo: THREE.BufferGeometry, seed: number, count: number): Hold[] {
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const nor = geo.getAttribute('normal') as THREE.BufferAttribute;
  const index = geo.getIndex();
  const nTri = index ? index.count / 3 : pos.count / 3;
  const vi = (t: number, c: number) => (index ? index.getX(t * 3 + c) : t * 3 + c);
  const rng = mulberry32(seed ^ 0x9e3779b9);
  const minY = 0.05 * (geo.boundingBox!.max.y);

  const cum = new Float64Array(nTri);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  let total = 0;
  for (let t = 0; t < nTri; t++) {
    a.fromBufferAttribute(pos, vi(t, 0));
    b.fromBufferAttribute(pos, vi(t, 1));
    c.fromBufferAttribute(pos, vi(t, 2));
    total += b.clone().sub(a).cross(c.clone().sub(a)).length() / 2;
    cum[t] = total;
  }
  const cand: { p: [number, number, number]; n: [number, number, number] }[] = [];
  const nCand = count * 12;
  for (let s = 0; s < nCand; s++) {
    const target = rng() * total;
    let lo = 0, hi = nTri - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cum[mid] < target) lo = mid + 1; else hi = mid;
    }
    let u = rng(), v = rng();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const w = 1 - u - v;
    const i0 = vi(lo, 0), i1 = vi(lo, 1), i2 = vi(lo, 2);
    const p: [number, number, number] = [0, 0, 0];
    const n: [number, number, number] = [0, 0, 0];
    const get = (at: THREE.BufferAttribute, k: number) => [at.getX(k), at.getY(k), at.getZ(k)];
    const A = get(pos, i0), B = get(pos, i1), C = get(pos, i2);
    const NA = get(nor, i0), NB = get(nor, i1), NC = get(nor, i2);
    for (let k = 0; k < 3; k++) {
      p[k] = w * A[k] + u * B[k] + v * C[k];
      n[k] = w * NA[k] + u * NB[k] + v * NC[k];
    }
    const len = Math.hypot(n[0], n[1], n[2]) || 1;
    n[0] /= len; n[1] /= len; n[2] /= len;
    if (p[1] > minY && n[1] > -0.3) cand.push({ p, n });
  }
  const holds: Hold[] = [];
  let minSep = spec.hold_min_sep;
  while (holds.length < count && minSep > spec.hold_min_sep_floor) {
    for (const { p, n } of cand) {
      if (holds.length >= count) break;
      if (holds.some((h) => Math.hypot(h.position[0] - p[0], h.position[1] - p[1], h.position[2] - p[2]) < minSep)) continue;
      holds.push({
        position: p,
        normal: n,
        quality: 0.2 + 0.8 * fbm3(p[0] * 4, p[1] * 4, p[2] * 4, seed + 31, 3),
      });
    }
    minSep *= 0.85;
  }
  return holds;
}

/** Load a boulder baked by training/scripts/bake_boulders.py (holds only; mesh is regenerated for looks). */
export async function loadBakedBoulder(url: string): Promise<Hold[]> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`failed to load ${url}`);
  const json = (await res.json()) as { holds: Hold[] };
  return json.holds;
}
