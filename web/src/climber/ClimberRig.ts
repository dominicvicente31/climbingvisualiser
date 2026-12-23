import * as THREE from 'three';
import type { Vec3 } from '../sim/ClimbSim';

const LIMB_COLORS = [0xff6b6b, 0xffa94d, 0x4dabf7, 0x69db7c]; // LH, RH, LF, RF

/** Visual stick-figure climber. Pure rendering: all state comes from ClimbSim via setPose(). */
export class ClimberRig {
  readonly group = new THREE.Group();
  private torso = new THREE.Mesh(new THREE.SphereGeometry(0.07, 16, 16), new THREE.MeshStandardMaterial({ color: 0xf8f9fa }));
  private head = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 16), new THREE.MeshStandardMaterial({ color: 0xffd8a8 }));
  private hands: THREE.Mesh[] = LIMB_COLORS.map(
    (c) => new THREE.Mesh(new THREE.SphereGeometry(0.035, 12, 12), new THREE.MeshStandardMaterial({ color: c })),
  );
  private lines: THREE.LineSegments;
  private cur = { com: new THREE.Vector3(), limbs: LIMB_COLORS.map(() => new THREE.Vector3()) };
  private tgt = { com: new THREE.Vector3(), limbs: LIMB_COLORS.map(() => new THREE.Vector3()) };
  private first = true;

  constructor() {
    this.group.add(this.torso, this.head, ...this.hands);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(LIMB_COLORS.length * 6), 3));
    this.lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0xdee2e6 }));
    this.lines.frustumCulled = false;
    this.group.add(this.lines);
  }

  setPose(com: Vec3, limbs: Vec3[]): void {
    this.tgt.com.set(...com);
    limbs.forEach((p, i) => this.tgt.limbs[i].set(...p));
    if (this.first) {
      this.cur.com.copy(this.tgt.com);
      this.cur.limbs.forEach((v, i) => v.copy(this.tgt.limbs[i]));
      this.first = false;
    }
  }

  snap(): void {
    this.first = true;
  }

  /** Call every frame; eases the figure toward the latest pose. */
  update(dt: number): void {
    const k = 1 - Math.exp(-12 * dt);
    this.cur.com.lerp(this.tgt.com, k);
    this.cur.limbs.forEach((v, i) => v.lerp(this.tgt.limbs[i], k));
    this.torso.position.copy(this.cur.com);
    this.head.position.copy(this.cur.com).add(new THREE.Vector3(0, 0.1, 0));
    const attr = this.lines.geometry.getAttribute('position') as THREE.BufferAttribute;
    this.cur.limbs.forEach((p, i) => {
      this.hands[i].position.copy(p);
      attr.setXYZ(i * 2, this.cur.com.x, this.cur.com.y, this.cur.com.z);
      attr.setXYZ(i * 2 + 1, p.x, p.y, p.z);
    });
    attr.needsUpdate = true;
  }
}
