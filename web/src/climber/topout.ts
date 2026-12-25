// Pure topout helpers (no Three.js). The sequence itself lives in Skeleton.startTopout().
import type { V3 } from './Skeleton';

/** How far (world units, horizontally) from the climber's COM the summit point is searched for. */
export const SUMMIT_RADIUS = 0.5;

/**
 * Summit point near the climber: the highest mesh vertex within `radius` (horizontal distance) of `com`.
 * Falls back to the highest vertex of the whole mesh when none is that close.
 */
export function findSummit(positions: ArrayLike<number>, com: V3, radius = SUMMIT_RADIUS): V3 {
  const r2 = radius * radius;
  let best = -1, bestY = -Infinity, top = -1, topY = -Infinity;
  for (let i = 0; i + 2 < positions.length; i += 3) {
    const y = positions[i + 1];
    if (y > topY) {
      topY = y;
      top = i;
    }
    const dx = positions[i] - com[0], dz = positions[i + 2] - com[2];
    if (dx * dx + dz * dz <= r2 && y > bestY) {
      bestY = y;
      best = i;
    }
  }
  const k = best >= 0 ? best : top;
  if (k < 0) return [com[0], com[1], com[2]];
  return [positions[k], positions[k + 1], positions[k + 2]];
}
