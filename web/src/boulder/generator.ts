import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Hold } from '../sim/ClimbSim';
import { fbm3, mulberry32 } from './noise';

export interface BoulderParams {
  seed: number;
  roughness: number; // 0..1  surface lumpiness
  elongation: number; // 0.7..1.6  stretch along x
  holdCount: number; // number of climbable holds
  detail: number; // icosphere subdivision (4 = fast, 6 = pretty)
}

export const DEFAULT_PARAMS: BoulderParams = { seed: 1, roughness: 0.35, elongation: 1.1, holdCount: 60, detail: 5 };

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

function sampleHolds(geo: THREE.BufferGeometry, seed: number, count: number): Hold[] {
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const nor = geo.getAttribute('normal') as THREE.BufferAttribute;
  const rng = mulberry32(seed ^ 0x9e3779b9);
  const minY = 0.05 * (geo.boundingBox!.max.y);
  const idx = Array.from({ length: pos.count }, (_, i) => i).filter((i) => pos.getY(i) > minY && nor.getY(i) > -0.3);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const holds: Hold[] = [];
  let minSep = 0.22;
  while (holds.length < count && minSep > 0.03) {
    for (const i of idx) {
      if (holds.length >= count) break;
      const p: [number, number, number] = [pos.getX(i), pos.getY(i), pos.getZ(i)];
      if (holds.some((h) => Math.hypot(h.position[0] - p[0], h.position[1] - p[1], h.position[2] - p[2]) < minSep)) continue;
      holds.push({
        position: p,
        normal: [nor.getX(i), nor.getY(i), nor.getZ(i)],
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
