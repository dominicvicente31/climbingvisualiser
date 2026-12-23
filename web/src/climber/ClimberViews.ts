// View code for the climber. Both views only read Skeleton joint positions; no pose logic here.
import * as THREE from 'three';
import { BONES, FIGURE, J, LIMB_DEFS, type Skeleton } from './Skeleton';
import { buildClimberDots, poseClimberDots, type ClimberDots } from './climberDots';
import { createDotMaterial, makePoints, type ViewportUniform } from '../scene/dotMaterial';

const LIMB_COLORS = [0xff6b6b, 0xffa94d, 0x4dabf7, 0x69db7c]; // LH, RH, LF, RF (solid mode only)
const Y_AXIS = new THREE.Vector3(0, 1, 0);

/** Solid mode: one cylinder per bone, spheres on joints, head sphere. Sizes from FIGURE, never stretched. */
export class ClimberSolidView {
  readonly group = new THREE.Group();
  private cyl = new THREE.CylinderGeometry(1, 1, 1, 14);
  private sph = new THREE.SphereGeometry(1, 16, 12);
  private bodyMat = new THREE.MeshStandardMaterial({ color: 0xffa94d, roughness: 0.6 });
  private skinMat = new THREE.MeshStandardMaterial({ color: 0xffd8a8, roughness: 0.6 });
  private endMats = LIMB_COLORS.map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.5 }));
  private bones: THREE.Mesh[] = [];
  private joints: { mesh: THREE.Mesh; joint: number }[] = [];
  private tmp = new THREE.Vector3();
  private tmp2 = new THREE.Vector3();

  constructor(private sk: Skeleton) {
    const H = sk.H;
    BONES.forEach((b, i) => {
      if (b.part === 'head') {
        this.bones.push(new THREE.Mesh()); // placeholder: the head is a sphere below
        return;
      }
      const m = new THREE.Mesh(this.cyl, this.bodyMat);
      m.scale.set(b.radius * H, sk.boneLength(i), b.radius * H);
      this.bones.push(m);
      this.group.add(m);
    });
    const addJoint = (joint: number, radius: number, mat: THREE.Material) => {
      const m = new THREE.Mesh(this.sph, mat);
      m.scale.setScalar(radius * H);
      this.joints.push({ mesh: m, joint });
      this.group.add(m);
    };
    addJoint(J.HEAD, FIGURE.headRadius, this.skinMat);
    addJoint(J.NECK, FIGURE.torsoRadius, this.bodyMat);
    addJoint(J.PELVIS, FIGURE.torsoRadius, this.bodyMat);
    LIMB_DEFS.forEach((L, i) => {
      const r = L.arm ? FIGURE.armRadius : FIGURE.legRadius;
      addJoint(L.root, r, this.bodyMat);
      addJoint(L.mid, r, this.bodyMat);
      addJoint(L.end, r * 1.4, this.endMats[i]);
    });
  }

  update(): void {
    const sk = this.sk;
    BONES.forEach((b, i) => {
      if (b.part === 'head') return;
      const m = this.bones[i];
      const a = this.tmp.fromArray(sk.joints, b.from * 3);
      const c = this.tmp2.fromArray(sk.joints, b.to * 3);
      m.position.copy(a).add(c).multiplyScalar(0.5);
      m.quaternion.setFromUnitVectors(Y_AXIS, c.sub(a).normalize());
    });
    for (const j of this.joints) j.mesh.position.fromArray(sk.joints, j.joint * 3);
  }

  dispose(): void {
    this.cyl.dispose();
    this.sph.dispose();
    this.bodyMat.dispose();
    this.skinMat.dispose();
    this.endMats.forEach((m) => m.dispose());
  }
}

/** Dot mode: a fixed cloud of dots bound to bones, re-posed every frame. */
export class ClimberDotView {
  readonly dots: ClimberDots;
  readonly points: THREE.Points;
  private positions: Float32Array;
  private material: THREE.ShaderMaterial;

  constructor(private sk: Skeleton, count: number, color: string, size: number, viewport: ViewportUniform) {
    this.dots = buildClimberDots(count, sk.H);
    this.positions = new Float32Array(count * 3);
    poseClimberDots(sk, this.dots, this.positions);
    this.material = createDotMaterial(color, size, viewport);
    this.points = makePoints(this.positions, this.material, true);
  }

  update(): void {
    poseClimberDots(this.sk, this.dots, this.positions);
    this.points.geometry.getAttribute('position').needsUpdate = true;
  }

  dispose(): void {
    this.points.geometry.dispose();
    this.material.dispose();
  }
}
