import * as THREE from 'three';
import type { ClimberStyle } from '../climber/ClimberRig';
import { createDotMaterial, makePoints, type ViewportUniform } from './dotMaterial';
import { REACH_MAX_TARGETS, writeRingDots, type DotStyle, type HoldLike } from './dots';

/** A hold to mark: position and outward normal. */
export type ReachMark = Pick<HoldLike, 'position' | 'normal'>;

const CHOSEN_SCALE = 1.35;
const LIFT = 0.008;
const Z_AXIS = new THREE.Vector3(0, 0, 1);

/**
 * "Reach arcs": before a move, rings around every hold the climber could move to, the chosen target
 * brighter and larger. Pure view: callers pass the holds (from the sim's mask); no move rules here.
 * Dot mode draws rings of climber-hued dots (reserved in dotBudget); solid mode draws flat rings.
 * Under reduced motion the rings appear at full size with no grow / spin animation.
 */
export class ReachMarks {
  readonly group = new THREE.Group();
  private style: ClimberStyle = 'dots';
  private targets: ReachMark[] = [];
  private chosen: ReachMark | null = null;
  private t = 0;
  private dur = 0;

  // dots
  private ringPos: Float32Array;
  private chosenPos: Float32Array;
  private ringPts: THREE.Points;
  private chosenPts: THREE.Points;
  private ringMat: THREE.ShaderMaterial;
  private chosenMat: THREE.ShaderMaterial;

  // solid
  private ringGeo = new THREE.RingGeometry(0.72, 1, 28);
  private ringMeshMat: THREE.MeshBasicMaterial;
  private chosenMeshMat: THREE.MeshBasicMaterial;
  private rings: THREE.InstancedMesh;
  private chosenRing: THREE.Mesh;
  private tmp = new THREE.Object3D();
  private nrm = new THREE.Vector3();

  constructor(private s: DotStyle, viewport: ViewportUniform, private reducedMotion = false) {
    this.ringPos = new Float32Array(Math.max(1, REACH_MAX_TARGETS * s.reachRingDots) * 3);
    this.chosenPos = new Float32Array(Math.max(1, s.reachChosenDots) * 3);
    this.ringMat = createDotMaterial(s.reachColor, s.reachSize, viewport);
    this.chosenMat = createDotMaterial(s.reachChosenColor, s.reachSize * 1.3, viewport);
    this.ringPts = makePoints(this.ringPos, this.ringMat, true);
    this.chosenPts = makePoints(this.chosenPos, this.chosenMat, true);

    this.ringMeshMat = new THREE.MeshBasicMaterial({ color: s.reachColor, side: THREE.DoubleSide });
    this.chosenMeshMat = new THREE.MeshBasicMaterial({ color: s.reachChosenColor, side: THREE.DoubleSide });
    this.rings = new THREE.InstancedMesh(this.ringGeo, this.ringMeshMat, REACH_MAX_TARGETS);
    this.rings.frustumCulled = false;
    this.chosenRing = new THREE.Mesh(this.ringGeo, this.chosenMeshMat);
    this.group.add(this.ringPts, this.chosenPts, this.rings, this.chosenRing);
    this.group.visible = false;
  }

  setStyle(style: ClimberStyle): void {
    this.style = style;
    this.ringPts.visible = this.chosenPts.visible = style === 'dots';
    this.rings.visible = this.chosenRing.visible = style === 'solid';
    if (this.group.visible) this.draw();
  }

  /** Show rings for `targets` (the chosen one may be among them; it is drawn once, highlighted) for `ms`. */
  show(targets: ReachMark[], chosen: ReachMark | null, ms: number): void {
    this.targets = targets.filter((h) => h !== chosen).slice(0, REACH_MAX_TARGETS - (chosen ? 1 : 0));
    this.chosen = chosen;
    this.t = 0;
    this.dur = Math.max(1, ms) / 1000;
    this.group.visible = true;
    this.setStyle(this.style);
  }

  clear(): void {
    this.group.visible = false;
    this.targets = [];
    this.chosen = null;
  }

  update(dt: number): void {
    if (!this.group.visible || this.reducedMotion) return;
    this.t += dt;
    this.draw();
  }

  /** Grow-in over the first 35% of the window (static under reduced motion). */
  private grow(): number {
    if (this.reducedMotion) return 1;
    const p = Math.min(1, this.t / (0.35 * this.dur));
    return 0.55 + 0.45 * (1 - (1 - p) ** 3);
  }

  private draw(): void {
    const g = this.grow();
    const spin = this.reducedMotion ? 0 : this.t * 2.2;
    const r = this.s.reachRadius * g;
    if (this.style === 'dots') {
      let k = 0;
      for (const h of this.targets) k = writeRingDots(h, r, this.s.reachRingDots, this.ringPos, k, spin, LIFT);
      this.ringPts.geometry.setDrawRange(0, k);
      this.ringPts.geometry.getAttribute('position').needsUpdate = true;
      const n = this.chosen ? writeRingDots(this.chosen, r * CHOSEN_SCALE, this.s.reachChosenDots, this.chosenPos, 0, -spin, LIFT) : 0;
      this.chosenPts.geometry.setDrawRange(0, n);
      this.chosenPts.geometry.getAttribute('position').needsUpdate = true;
      return;
    }
    this.targets.forEach((h, i) => {
      this.place(this.tmp, h, r);
      this.rings.setMatrixAt(i, this.tmp.matrix);
    });
    this.rings.count = this.targets.length;
    this.rings.instanceMatrix.needsUpdate = true;
    this.chosenRing.visible = !!this.chosen;
    if (this.chosen) {
      this.place(this.chosenRing, this.chosen, r * CHOSEN_SCALE);
      this.chosenRing.matrixAutoUpdate = false;
    }
  }

  private place(o: THREE.Object3D, h: ReachMark, radius: number): void {
    this.nrm.set(h.normal[0], h.normal[1], h.normal[2]).normalize();
    o.position.set(h.position[0], h.position[1], h.position[2]).addScaledVector(this.nrm, LIFT);
    o.quaternion.setFromUnitVectors(Z_AXIS, this.nrm);
    o.scale.setScalar(radius);
    o.updateMatrix();
  }

  dispose(): void {
    this.ringPts.geometry.dispose();
    this.chosenPts.geometry.dispose();
    this.ringMat.dispose();
    this.chosenMat.dispose();
    this.ringGeo.dispose();
    this.ringMeshMat.dispose();
    this.chosenMeshMat.dispose();
    this.rings.dispose();
  }
}
