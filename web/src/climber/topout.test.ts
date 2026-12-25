import { describe, expect, it } from 'vitest';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import { mulberry32 } from '../boulder/noise';
import { ClimbSim, InfeasibleStartError, type Vec3 } from '../sim/ClimbSim';
import { BONES, J, Skeleton, TOPOUT_DURATIONS, TOPOUT_STANCE, vdist, type V3 } from './Skeleton';
import { findSummit } from './topout';

function expectFixedBones(sk: Skeleton) {
  BONES.forEach((b) => {
    const l = vdist(sk.joint(b.from), sk.joint(b.to));
    expect(Math.abs(l - b.length * sk.H)).toBeLessThan(1e-6);
  });
}

/** A heuristic climb (falls off) that tops out, with the skeleton eased along it. */
function climbToTop() {
  for (let seed = 1; seed < 60; seed++) {
    const b = generateBoulder({ ...DEFAULT_PARAMS, seed });
    let sim: ClimbSim;
    try {
      sim = new ClimbSim(b.holds, mulberry32(seed), { fallScale: 0 });
    } catch (e) {
      if (e instanceof InfeasibleStartError) continue;
      throw e;
    }
    const sk = new Skeleton();
    const drive = () => sk.setTarget(sim.bodyFrame(), sim.attached.map((i) => sim.holds[i].position as Vec3));
    drive();
    for (;;) {
      const r = sim.step(sim.heuristicAction());
      drive();
      for (let f = 0; f < 6; f++) sk.update(1 / 60);
      if (r.event === 'topout') return { sk, sim, positions: b.geometry.getAttribute('position').array };
      if (r.terminated || r.truncated) break;
    }
  }
  throw new Error('no heuristic topout found');
}

describe('topout sequence', () => {
  it('findSummit: highest vertex within the radius, else the global top', () => {
    const pos = [0, 1, 0, 0.3, 1.2, 0, 2, 5, 0, 0.6, 3, 0];
    expect(findSummit(pos, [0, 0.5, 0], 0.5)).toEqual([0.3, 1.2, 0]);
    expect(findSummit(pos, [10, 0, 10], 0.5)).toEqual([2, 5, 0]);
  });

  it('mantle, stand and hold keep every bone fixed; feet end on the summit, head above hips', () => {
    const { sk, positions } = climbToTop();
    const summit = findSummit(positions, sk.joint(J.COM));
    const facing: V3 = [0.3, 0, 1];
    sk.startTopout(summit, facing);
    const phases = new Set<string>();
    const total = TOPOUT_DURATIONS.mantle + TOPOUT_DURATIONS.stand + 0.3;
    for (let t = 0; t < total; t += 1 / 60) {
      sk.update(1 / 60);
      phases.add(sk.topoutPhase!);
      expectFixedBones(sk);
      expect(sk.joint(J.HEAD)[1]).toBeGreaterThan(sk.joint(J.PELVIS)[1]);
    }
    expect([...phases]).toEqual(['mantle', 'stand', 'hold']);
    const stance = TOPOUT_STANCE * sk.H;
    for (const foot of [J.L_FOOT, J.R_FOOT]) {
      const p = sk.joint(foot);
      expect(Math.abs(p[1] - summit[1])).toBeLessThan(1e-6);
      expect(Math.abs(vdist(p, summit) - stance)).toBeLessThan(1e-6);
    }
    expect(sk.reached[2] && sk.reached[3]).toBe(true);
    // standing upright, facing out, arms up above the head
    expect(sk.up[1]).toBeCloseTo(1, 9);
    const f = Math.hypot(facing[0], facing[2]);
    expect(sk.fwd[0]).toBeCloseTo(facing[0] / f, 9);
    expect(sk.fwd[2]).toBeCloseTo(facing[2] / f, 9);
    expect(sk.joint(J.L_HAND)[1]).toBeGreaterThan(sk.joint(J.HEAD)[1]);
    expect(sk.joint(J.R_HAND)[1]).toBeGreaterThan(sk.joint(J.HEAD)[1]);
    // left foot on the left, in the final frame
    const lr = (j: number) => (sk.joint(j)[0] - summit[0]) * sk.right[0] + (sk.joint(j)[2] - summit[2]) * sk.right[2];
    expect(lr(J.L_FOOT)).toBeLessThan(0);
    expect(lr(J.R_FOOT)).toBeGreaterThan(0);
    // snap() ends it
    sk.snap();
    expect(sk.topoutPhase).toBeNull();
  });

  it('short (Compare) timing and instant (reduced motion) end in the same summit pose', () => {
    const a = climbToTop(), b = climbToTop();
    const summit = findSummit(a.positions, a.sk.joint(J.COM));
    a.sk.startTopout(summit, [1, 0, 0], { mantle: 0.4, stand: 0.6 });
    for (let t = 0; t < 1.2; t += 1 / 60) {
      a.sk.update(1 / 60);
      expectFixedBones(a.sk);
    }
    b.sk.startTopout(summit, [1, 0, 0], TOPOUT_DURATIONS, true);
    expect(b.sk.topoutPhase).toBe('hold');
    expectFixedBones(b.sk);
    for (let j = 0; j < 16; j++) for (let c = 0; c < 3; c++) expect(b.sk.joints[j * 3 + c]).toBeCloseTo(a.sk.joints[j * 3 + c], 9);
  });
});
