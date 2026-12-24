import { describe, expect, it } from 'vitest';
import fixture from '../../../shared/fixtures/parity_v5.json';
import spec from '../../../shared/sim_spec.json';
import { DEFAULT_PARAMS, generateBoulder } from '../boulder/generator';
import { mulberry32 } from '../boulder/noise';
import { ClimbSim, InfeasibleStartError, REACH, computeBodyFrame, type Hold, type Vec3 } from '../sim/ClimbSim';
import { BONES, FIGURE, J, LIMB_DEFS, Skeleton, figureHeight, limbExtent, solveTwoBone, vdist, type V3 } from './Skeleton';
import { CLIMBER_SHARES, buildClimberDots, climberDotCounts, poseClimberDots } from './climberDots';

function drive(sk: Skeleton, sim: ClimbSim, snap = false) {
  if (snap) sk.snap();
  sk.setTarget(
    sim.bodyFrame(),
    sim.attached.map((i) => sim.holds[i].position as Vec3),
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
    // spec v3: the sim only allows reachable poses, so EVERY limb is on its hold (was ~78% at v2)
    expect(pinned).toBe(total);
  });

  it('heuristic replays: after easing settles the skeleton pins every limb exactly to its hold (100%)', () => {
    let pinned = 0, total = 0, climbs = 0;
    for (const seed of [1, 2, 3, 4, 5, 6]) {
      let sim: ClimbSim;
      try {
        sim = new ClimbSim(generateBoulder({ ...DEFAULT_PARAMS, seed, detail: 4 }).holds, () => 1.0);
      } catch (e) {
        if (e instanceof InfeasibleStartError) continue;
        throw e;
      }
      climbs++;
      const sk = new Skeleton();
      drive(sk, sim, true);
      for (let step = 0; step < 40; step++) {
        const r = sim.step(sim.heuristicAction());
        if (r.event === 'stuck') break;
        drive(sk, sim);
        for (let f = 0; f < 240; f++) sk.update(1 / 60); // easing settles
        expectFixedBones(sk);
        LIMB_DEFS.forEach((L, i) => {
          const hold = sim.holds[sim.attached[i]].position as V3;
          expect(vdist(sk.joint(L.end), hold)).toBeLessThan(1e-6);
          total++;
          pinned++;
        });
        if (r.terminated || r.truncated) break;
      }
    }
    expect(climbs).toBeGreaterThanOrEqual(5);
    expect(total).toBeGreaterThan(100);
    expect(pinned).toBe(total);
  });

  it('single source of truth: Skeleton proportions come from shared/sim_spec.json body', () => {
    expect(FIGURE.upperArm).toBe(spec.body.upper_arm);
    expect(FIGURE.minBendDeg).toBe(spec.body.bend_min_deg);
    expect(new Skeleton().H).toBeCloseTo(REACH * spec.body.h_per_reach, 12);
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
    const wall: Hold[] = ([[-0.12, 1.2, 0], [0.12, 1.2, 0], [-0.08, 0.8, 0], [0.08, 0.8, 0]] as Vec3[]).map((position) => ({ position, normal: n, quality: 1 }));
    sk.setTarget(computeBodyFrame(wall, [0, 1, 2, 3]), wall.map((h) => h.position));
    const pairs = [[J.L_ELBOW, J.R_ELBOW], [J.L_HAND, J.R_HAND], [J.L_KNEE, J.R_KNEE], [J.L_FOOT, J.R_FOOT]];
    for (const [l, r] of pairs) {
      const L = sk.joint(l), R = sk.joint(r);
      expect(L[0]).toBeCloseTo(-R[0], 9);
      expect(L[1]).toBeCloseTo(R[1], 9);
      expect(L[2]).toBeCloseTo(R[2], 9);
    }
    // elbows point out and back off the wall; knees turn out, never backward and never into the rock
    const mid = (a: V3, b: V3) => a.map((c, k) => (c + b[k]) / 2);
    expect(sk.joint(J.L_ELBOW)[0]).toBeLessThan(mid(sk.joint(J.L_SHOULDER), sk.joint(J.L_HAND))[0]);
    expect(sk.joint(J.L_ELBOW)[2]).toBeGreaterThan(mid(sk.joint(J.L_SHOULDER), sk.joint(J.L_HAND))[2]);
    expect(sk.joint(J.L_KNEE)[0]).toBeLessThan(mid(sk.joint(J.L_HIP), sk.joint(J.L_FOOT))[0]);
    expect(sk.joint(J.L_KNEE)[2]).toBeLessThanOrEqual(mid(sk.joint(J.L_HIP), sk.joint(J.L_FOOT))[2] + 1e-9);
    expect(sk.joint(J.L_KNEE)[2]).toBeGreaterThan(0);
  });

  it('a dyno arcs the torso up and off the wall without changing any bone length', () => {
    const n: Vec3 = [0, 0, 1];
    const wall: Hold[] = ([[-0.12, 1.2, 0], [0.12, 1.2, 0], [-0.08, 0.8, 0], [0.08, 0.8, 0]] as Vec3[]).map((position) => ({ position, normal: n, quality: 1 }));
    const sk = new Skeleton();
    const frame = computeBodyFrame(wall, [0, 1, 2, 3]);
    sk.setTarget(frame, wall.map((h) => h.position));
    const rest = sk.joint(J.COM);
    sk.startHop(0.4);
    let peakUp = 0, peakOut = 0;
    for (let f = 0; f < 30; f++) {
      sk.update(1 / 60);
      expectFixedBones(sk);
      peakUp = Math.max(peakUp, sk.joint(J.COM)[1] - rest[1]);
      peakOut = Math.max(peakOut, sk.joint(J.COM)[2] - rest[2]);
    }
    expect(sk.hopping).toBe(false);
    expect(peakUp).toBeGreaterThan(0.15 * sk.H); // visibly airborne
    expect(peakOut).toBeGreaterThan(0.03 * sk.H); // and off the wall
    expect(vdist(sk.joint(J.COM), rest)).toBeLessThan(1e-9); // lands back on the pose
  });

  it('elbows and knees never flip while a hand or foot sweeps across the wall', () => {
    const n: Vec3 = [0, 0, 1];
    const base: Vec3[] = [[-0.12, 1.2, 0], [0.12, 1.2, 0], [-0.08, 0.8, 0], [0.08, 0.8, 0]];
    const wall = base.map((position) => ({ position, normal: n, quality: 1 }));
    const frame = computeBodyFrame(wall, [0, 1, 2, 3]);
    const sweep = (limb: number, joint: number, from: Vec3, to: Vec3) => {
      const sk = new Skeleton();
      let prev: V3 | null = null;
      for (let t = 0; t <= 1.0001; t += 0.01) {
        const eff = base.map((p) => [...p] as Vec3);
        eff[limb] = from.map((c, k) => c + (to[k] - c) * t) as Vec3;
        sk.setTarget(frame, eff);
        const j = sk.joint(joint);
        if (prev) expect(vdist(prev, j)).toBeLessThan(0.02); // continuous: no sudden swap to the other side
        prev = j;
      }
    };
    sweep(0, J.L_ELBOW, [-0.35, 1.35, 0], [-0.25, 0.85, 0]); // left hand from high-out to low, past the shoulder
    sweep(0, J.L_ELBOW, [-0.4, 1.05, 0], [0.05, 1.3, 0]); // left hand from far out to across the body
    sweep(2, J.L_KNEE, [-0.3, 0.85, 0], [0.0, 0.72, 0]); // left foot from out wide to under the body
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
