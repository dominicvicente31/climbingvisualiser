import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/parity_v2.json';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import { mulberry32 } from '../boulder/noise';
import { ClimbSim, REACH, type Hold, type Vec3 } from '../sim/ClimbSim';
import { BONES, FIGURE, J, LIMB_DEFS, Skeleton, figureHeight, limbExtent, solveTwoBone, vdist, type V3 } from './Skeleton';
import { CLIMBER_SHARES, buildClimberDots, climberDotCounts, poseClimberDots } from './climberDots';

function drive(sk: Skeleton, sim: ClimbSim, snap = false) {
  if (snap) sk.snap();
  sk.setTarget(
    sim.com(),
    sim.attached.map((i) => sim.holds[i].position as Vec3),
    sim.attached.map((i) => sim.holds[i].normal as Vec3),
  );
}

function expectFixedBones(sk: Skeleton) {
  BONES.forEach((b, i) => {
    const l = vdist(sk.joint(b.from), sk.joint(b.to));
    expect(Math.abs(l - b.length * sk.H)).toBeLessThan(1e-6);
  });
}

describe('figure build', () => {
  it('H comes from sim reach: H = reach / 0.55', () => {
    expect(new Skeleton().H).toBeCloseTo(REACH / FIGURE.reachFraction, 12);
    expect(figureHeight(0.25)).toBeCloseTo(0.4545, 4);
  });

  it('fixed bones: 500 frames of the heuristic climb (including rigid falls) never change a bone length', () => {
    const b = generateBoulder({ ...DEFAULT_PARAMS, seed: 11 });
    const sim = new ClimbSim(b.holds, mulberry32(99));
    const sk = new Skeleton();
    drive(sk, sim, true);
    let falls = 0, moves = 0, fallFrames = 0;
    for (let frame = 0; frame < 500; frame++) {
      if (fallFrames > 0) {
        if (--fallFrames === 0) {
          sim.reset();
          drive(sk, sim, true);
        }
      } else if (frame % 5 === 0) {
        const r = sim.step(sim.heuristicAction());
        if (r.event === 'move') moves++;
        drive(sk, sim);
        if (r.event === 'fall') {
          falls++;
          sk.startFall(0);
          fallFrames = 40;
        } else if (r.terminated || r.truncated) {
          sim.reset();
          drive(sk, sim, true);
        }
      }
      sk.update(1 / 60);
      expectFixedBones(sk);
      // head always above hips (falls tip the body but stay well short of upside down)
      expect(sk.joint(J.HEAD)[1]).toBeGreaterThan(sk.joint(J.PELVIS)[1]);
    }
    expect(moves).toBeGreaterThan(10);
    expect(falls).toBeGreaterThan(0);
  });

  it('no stretching: every fixture pose keeps limbs within full extension and pins reachable holds', () => {
    const holds = fixture.boulder.holds as Hold[];
    const sim = new ClimbSim(holds, () => 1.0);
    const sk = new Skeleton();
    let pinned = 0, total = 0;
    const check = () => {
      drive(sk, sim, true);
      expectFixedBones(sk);
      LIMB_DEFS.forEach((L, i) => {
        const a = sk.boneLength(L.upperBone), b = sk.boneLength(L.lowerBone);
        const { max, min } = limbExtent(a, b);
        const root = sk.joint(L.root), end = sk.joint(L.end);
        const hold = sim.holds[sim.attached[i]].position as V3;
        const ext = vdist(root, end);
        expect(ext).toBeLessThanOrEqual(a + b + 1e-9);
        expect(ext).toBeLessThanOrEqual(max + 1e-9);
        const dh = vdist(root, hold);
        total++;
        if (dh <= max && dh >= min) {
          expect(vdist(end, hold)).toBeLessThan(1e-9);
          pinned++;
        } else {
          // out of range: limb points straight at the hold
          const toHold = hold.map((c, k) => (c - root[k]) / dh);
          const toEnd = end.map((c, k) => (c - root[k]) / ext);
          expect(toHold[0] * toEnd[0] + toHold[1] * toEnd[1] + toHold[2] * toEnd[2]).toBeGreaterThan(1 - 1e-9);
        }
      });
    };
    check();
    for (const a of fixture.actions) {
      sim.step(a);
      check();
    }
    expect(total).toBeGreaterThan(0);
    // most limbs should actually be on their hold at the v2 scale
    expect(pinned / total).toBeGreaterThan(0.5);
  });

  it('two-bone IK respects the bend limits and never lengthens bones', () => {
    const a = 0.2, b = 0.2;
    const root: V3 = [0, 0, 0];
    for (const target of [[0.3, 0.1, 0], [1, 1, 1], [0.01, 0, 0], [0, -0.39, 0.02]] as V3[]) {
      const r = solveTwoBone(root, target, a, b, [0, -1, 0], [1, 0, 0]);
      expect(Math.abs(vdist(root, r.mid) - a)).toBeLessThan(1e-12);
      expect(Math.abs(vdist(r.mid, r.end) - b)).toBeLessThan(1e-12);
      const u = r.mid.map((c, k) => c - root[k]), v = r.end.map((c, k) => c - r.mid[k]);
      const bend = (Math.acos((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (a * b)) * 180) / Math.PI;
      expect(bend).toBeGreaterThanOrEqual(FIGURE.minBendDeg - 1e-6);
      expect(bend).toBeLessThanOrEqual(FIGURE.maxBendDeg + 1e-6);
    }
  });

  it('left and right are mirror images', () => {
    const sk = new Skeleton();
    // symmetric pose on a vertical wall facing +z: holds mirrored across x = 0
    const n: Vec3 = [0, 0, 1];
    sk.setTarget([0, 1, 0.09], [[-0.12, 1.2, 0], [0.12, 1.2, 0], [-0.08, 0.8, 0], [0.08, 0.8, 0]], [n, n, n, n]);
    const pairs = [[J.L_ELBOW, J.R_ELBOW], [J.L_HAND, J.R_HAND], [J.L_KNEE, J.R_KNEE], [J.L_FOOT, J.R_FOOT]];
    for (const [l, r] of pairs) {
      const L = sk.joint(l), R = sk.joint(r);
      expect(L[0]).toBeCloseTo(-R[0], 9);
      expect(L[1]).toBeCloseTo(R[1], 9);
      expect(L[2]).toBeCloseTo(R[2], 9);
    }
    // elbows point down and out; knees out and away from the rock
    expect(sk.joint(J.L_ELBOW)[0]).toBeLessThan(sk.joint(J.L_SHOULDER)[0]);
    expect(sk.joint(J.L_KNEE)[2]).toBeGreaterThan(0);
  });
});

describe('climber dot cloud', () => {
  it('stable dot identity: count and bone assignment identical across frames and rebuilds', () => {
    const H = figureHeight();
    const a = buildClimberDots(800, H);
    const b = buildClimberDots(800, H);
    expect(a.count).toBe(800);
    expect(Array.from(a.bone)).toEqual(Array.from(b.bone));
    expect(Array.from(a.t)).toEqual(Array.from(b.t));
    expect(Array.from(a.offset)).toEqual(Array.from(b.offset));

    const sim = new ClimbSim(generateBoulder(DEFAULT_PARAMS).holds, mulberry32(5));
    const sk = new Skeleton();
    drive(sk, sim, true);
    const before = Array.from(a.bone);
    const out = new Float32Array(800 * 3);
    for (let f = 0; f < 60; f++) {
      if (f % 6 === 0) {
        const r = sim.step(sim.heuristicAction());
        if (r.terminated || r.truncated) sim.reset();
        drive(sk, sim);
      }
      sk.update(1 / 60);
      poseClimberDots(sk, a, out);
      expect(a.count).toBe(800);
      expect(Array.from(a.bone)).toEqual(before);
      expect(out.every(Number.isFinite)).toBe(true);
    }
  });

  it('allocates exactly 800 dots with the specified shares and denser hands/feet', () => {
    const c = climberDotCounts(800);
    expect(c.head + c.torso + 2 * c.arm + 2 * c.leg).toBe(800);
    expect(c.head).toBe(800 * CLIMBER_SHARES.head);
    expect(c.arm).toBe(800 * CLIMBER_SHARES.arm);
    expect(c.leg).toBe(800 * CLIMBER_SHARES.leg);
    const d = buildClimberDots(800, 1);
    // forearm (lower bone of LH): last 15% of the limb is the last 30% of the forearm
    const ts = Array.from(d.t).filter((_, i) => d.bone[i] === LIMB_DEFS[0].lowerBone);
    const tip = ts.filter((t) => t >= 0.7).length / 0.3;
    const rest = ts.filter((t) => t < 0.7).length / 0.7;
    expect(tip / rest).toBeGreaterThan(1.15);
  });
});
