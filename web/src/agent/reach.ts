import { K, type ClimbSim } from '../sim/ClimbSim';

/** Holds the climber may legally move to now, and the one `action` picks. Read-only: uses ClimbSim's public API. */
export interface ReachTargets {
  /** distinct hold indices that some currently valid action (sim.validMask()) moves a limb onto */
  holds: number[];
  /** hold index the chosen action moves to, or -1 if that action is not valid */
  chosen: number;
}

export function reachTargets(sim: ClimbSim, action: number): ReachTargets {
  const cand = sim.candidates(sim.com());
  const mask = sim.validMask();
  const seen = new Set<number>();
  for (let a = 0; a < mask.length; a++) {
    const h = cand[a % K];
    if (mask[a] && h >= 0) seen.add(h);
  }
  const chosen = mask[action] && cand[action % K] >= 0 ? cand[action % K] : -1;
  return { holds: [...seen], chosen };
}
