import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ClimberRig, type ClimberStyle } from '../climber/ClimberRig';
import { J, type TopoutDurations, type V3 } from '../climber/Skeleton';
import { findSummit } from '../climber/topout';
import type { GeneratedBoulder } from '../boulder/generator';
import type { ClimbSim, Vec3 } from '../sim/ClimbSim';
import { createDotMaterial, makePoints, type ViewportUniform } from './dotMaterial';
import { ReachMarks, type ReachMark } from './ReachMarks';
import { TopoutBurst } from './TopoutBurst';
import { dotBudget, resolveDotStyle, sampleGroundDots, sampleHoldDots, sampleSurfaceDots, type DotBudget, type DotStyle } from './dots';

export interface BoulderSceneOptions {
  style?: ClimberStyle;
  dots?: Partial<DotStyle>;
  reducedMotion?: boolean;
  /** wheel / pinch zoom (default true). Off on scrolling pages so the wheel scrolls the page. */
  zoom?: boolean;
  /** drag to orbit the camera (default true). Off lets touch swipes scroll the page. */
  orbit?: boolean;
}

/** Owns the renderer, camera, lights and meshes. Knows nothing about policies or UI. */
export class BoulderScene {
  readonly rig: ClimberRig;
  private reach: ReachMarks;
  private burst: TopoutBurst;
  /** summit where the burst starts once the mantle is over */
  private pendingBurst?: V3;
  /** pause holds the topout celebration (pose and burst) where it is */
  private celebrationPaused = false;
  readonly dotStyle: DotStyle;
  private renderer = new THREE.WebGLRenderer({ antialias: true });
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(40, 1, 0.02, 50);
  private controls: OrbitControls;
  private viewport: ViewportUniform = { value: 480 };
  private style: ClimberStyle;

  // solid mode
  private solidGroup = new THREE.Group();
  private rockMat = new THREE.MeshStandardMaterial({ color: 0x8d8a82, roughness: 0.95 });
  private rock?: THREE.Mesh;
  private holdMarkers?: THREE.InstancedMesh;
  private ground: THREE.Mesh;

  // dot mode
  private dotGroup = new THREE.Group();
  private depthMat = new THREE.MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  private depthRock?: THREE.Mesh;
  private rockDotMat: THREE.ShaderMaterial;
  private groundDotMat: THREE.ShaderMaterial;
  private holdDotMat: THREE.ShaderMaterial;
  private dotLayers: THREE.Points[] = [];
  private boulder?: GeneratedBoulder;
  private budget?: DotBudget;

  // camera follow: orbit target pans toward the climber; new boulders frame the climber's side
  private center = new THREE.Vector3(0, 0.6, 0);
  private frameNext = true;
  private reducedMotion: boolean;
  private tmpV = new THREE.Vector3();

  private raf = 0;
  private running = true;
  private last = performance.now();
  private ro: ResizeObserver;

  constructor(private container: HTMLElement, opts: BoulderSceneOptions = {}) {
    this.dotStyle = resolveDotStyle(opts.dots);
    this.style = opts.style ?? 'dots';
    this.reducedMotion = !!opts.reducedMotion;
    this.scene.background = new THREE.Color(this.dotStyle.background);
    this.camera.position.set(1.2, 1.5, 3.0);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = 'block';

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.6, 0);
    this.controls.enableDamping = !opts.reducedMotion;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 0.6;
    this.controls.maxDistance = 8;
    this.controls.enableZoom = opts.zoom !== false;
    this.controls.enabled = opts.orbit !== false;
    // without orbit, let the browser handle touch (page scroll) instead of OrbitControls
    if (opts.orbit === false) this.renderer.domElement.style.touchAction = 'auto';

    // lights only affect solid-mode meshes; dot materials are unlit
    this.scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x2a2118, 1.1));
    const sun = new THREE.DirectionalLight(0xfff1d6, 2.2);
    sun.position.set(3, 5, 2);
    this.scene.add(sun);
    // unit disc, scaled per boulder to its footprint plus groundRadius; edge fades via alphaMap
    this.ground = new THREE.Mesh(
      new THREE.CircleGeometry(1, 64),
      new THREE.MeshStandardMaterial({ color: 0x2b2f36, roughness: 1, transparent: true, depthWrite: false }),
    );
    this.ground.rotation.x = -Math.PI / 2;
    this.solidGroup.add(this.ground);

    const s = this.dotStyle;
    this.rockDotMat = createDotMaterial(s.rockColor, s.rockSize, this.viewport);
    this.groundDotMat = createDotMaterial(s.groundColor, s.groundSize, this.viewport);
    this.holdDotMat = createDotMaterial(s.holdColor, s.holdSize, this.viewport);

    this.rig = new ClimberRig(s, this.viewport, opts.reducedMotion);
    this.reach = new ReachMarks(s, this.viewport, opts.reducedMotion);
    this.burst = new TopoutBurst(s, this.viewport);
    this.scene.add(this.solidGroup, this.dotGroup, this.rig.group, this.reach.group, this.burst.group);

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.resize();
    this.setStyle(this.style);
    this.raf = requestAnimationFrame(this.tick);
  }

  getStyle(): ClimberStyle {
    return this.style;
  }

  setStyle(style: ClimberStyle): void {
    this.style = style;
    this.solidGroup.visible = style === 'solid';
    this.dotGroup.visible = style === 'dots';
    this.rig.setStyle(style);
    this.reach.setStyle(style);
    this.burst.setStyle(style);
  }

  /** Total points currently drawn in dot mode (rock + ground + holds + climber). */
  pointCount(): number {
    return this.dotLayers.reduce((n, p) => n + p.geometry.getAttribute('position').count, 0) + this.rig.dotCount;
  }

  setBoulder(b: GeneratedBoulder): void {
    this.reach.clear();
    this.cancelTopout();
    if (this.boulder && this.boulder.geometry !== b.geometry) this.boulder.geometry.dispose();
    this.boulder = b;
    if (this.rock) this.solidGroup.remove(this.rock);
    if (this.depthRock) this.dotGroup.remove(this.depthRock);
    this.rock = new THREE.Mesh(b.geometry, this.rockMat);
    this.solidGroup.add(this.rock);
    // depth-only copy hides far-side dots; drawn first, pushed back slightly to avoid z-fighting
    this.depthRock = new THREE.Mesh(b.geometry, this.depthMat);
    this.depthRock.renderOrder = -1;
    this.dotGroup.add(this.depthRock);

    if (this.holdMarkers) {
      this.solidGroup.remove(this.holdMarkers);
      this.holdMarkers.geometry.dispose();
      (this.holdMarkers.material as THREE.Material).dispose();
      this.holdMarkers.dispose();
    }
    const m = new THREE.InstancedMesh(new THREE.SphereGeometry(0.012, 8, 8), new THREE.MeshBasicMaterial(), b.holds.length);
    const tmp = new THREE.Object3D();
    const col = new THREE.Color();
    b.holds.forEach((h, i) => {
      tmp.position.set(...h.position);
      tmp.updateMatrix();
      m.setMatrixAt(i, tmp.matrix);
      m.setColorAt(i, col.setHSL(0.02 + 0.3 * h.quality, 0.8, 0.5)); // red (bad) -> green (jug)
    });
    this.holdMarkers = m;
    this.solidGroup.add(m);

    const bb = b.geometry.boundingBox ?? (b.geometry.computeBoundingBox(), b.geometry.boundingBox!);
    this.center.set((bb.min.x + bb.max.x) / 2, (bb.max.y - bb.min.y) * 0.45, (bb.min.z + bb.max.z) / 2);
    this.controls.target.copy(this.center);
    this.frameNext = true;
    this.fitGround(bb);
    this.buildDots();
  }

  /** Solid-mode ground covers only where the rock meets it: the footprint plus groundRadius, fading out. */
  private fitGround(bb: THREE.Box3): void {
    const margin = this.dotStyle.groundRadius;
    const rx = 0.85 * (bb.max.x - bb.min.x) / 2, rz = 0.85 * (bb.max.z - bb.min.z) / 2;
    this.ground.position.set((bb.min.x + bb.max.x) / 2, 0, (bb.min.z + bb.max.z) / 2);
    this.ground.scale.set(rx + margin, rz + margin, 1); // disc is rotated flat: local y is world z
    const mat = this.ground.material as THREE.MeshStandardMaterial;
    mat.alphaMap?.dispose();
    mat.alphaMap = radialFade(Math.min(rx / (rx + margin), rz / (rz + margin)));
    mat.needsUpdate = true;
  }

  /** (Re)sample rock, ground and hold dots for the current boulder and container width. Seeded: no shimmer. */
  private buildDots(): void {
    const b = this.boulder;
    if (!b) return;
    const budget = dotBudget(this.container.clientWidth || 640, b.holds.length, this.dotStyle);
    this.budget = budget;
    for (const p of this.dotLayers) {
      this.dotGroup.remove(p);
      p.geometry.dispose();
    }
    this.dotLayers = [];
    const s = this.dotStyle;
    const seed = b.params.seed;
    const g = b.geometry;
    const rockPts = sampleSurfaceDots(
      { positions: g.getAttribute('position').array, normals: g.getAttribute('normal').array, index: g.index?.array },
      budget.rock,
      (seed ^ 0x5eed) >>> 0,
      s.light,
      s.rockFloor,
      s.rockLift,
    );
    const bb = g.boundingBox!;
    const cx = (bb.min.x + bb.max.x) / 2, cz = (bb.min.z + bb.max.z) / 2;
    const groundPts = sampleGroundDots(budget.ground, (seed + 0x9a0d) >>> 0, s.groundRadius, s.groundFalloff, {
      cx,
      cz,
      rx: 0.85 * (bb.max.x - bb.min.x) / 2,
      rz: 0.85 * (bb.max.z - bb.min.z) / 2,
    });
    this.dotLayers.push(makePoints(rockPts, this.rockDotMat), makePoints(groundPts, this.groundDotMat));
    if (budget.holdsEach > 0) {
      this.dotLayers.push(makePoints(sampleHoldDots(b.holds, budget.holdsEach, (seed + 0x401d) >>> 0, s.holdSpread), this.holdDotMat));
    }
    this.dotGroup.add(...this.dotLayers);
  }

  /** Push the sim's current pose to the rig. */
  syncClimber(sim: ClimbSim, snap = false): void {
    const frame = sim.bodyFrame();
    const limbs = sim.attached.map((i) => sim.holds[i].position as Vec3);
    const normals = sim.attached.map((i) => sim.holds[i].normal as Vec3);
    if (snap) {
      this.rig.snap();
      this.cancelTopout();
    }
    this.rig.setPose(frame, limbs);
    if (this.frameNext) this.frameClimber(normals);
  }

  /** Point the camera at the climber's side of the rock (three-quarter view, slightly above). */
  private frameClimber(normals: Vec3[]): void {
    this.frameNext = false;
    let nx = 0, nz = 0;
    for (const n of normals) {
      nx += n[0];
      nz += n[2];
    }
    const l = Math.hypot(nx, nz);
    const yaw = (l > 1e-6 ? Math.atan2(nx, nz) : 0) + 0.45;
    const target = this.followTarget(this.tmpV);
    this.controls.target.copy(target);
    const dist = 2.5 * Math.max(1, 0.9 / this.camera.aspect); // portrait containers need more room
    this.camera.position.set(target.x + dist * Math.sin(yaw), target.y + 0.36 * dist, target.z + dist * Math.cos(yaw));
    this.controls.update();
  }

  /** Halfway between the boulder center and the climber's torso. */
  private followTarget(out: THREE.Vector3): THREE.Vector3 {
    const sk = this.rig.skeleton;
    return out.fromArray(sk.joints, J.COM * 3).lerp(this.center, 0.5);
  }

  /**
   * Reach arcs: ring every hold in `targets` (the holds the sim's valid moves lead to), highlight `chosen`,
   * for about `ms`. The caller decides what is reachable; the scene only draws it.
   */
  showReach(targets: ReachMark[], chosen: ReachMark | null, ms: number): void {
    this.reach.show(targets, chosen, ms);
  }

  clearReach(): void {
    this.reach.clear();
  }

  /** Dyno arc for the move just synced. */
  hop(): void {
    this.rig.hop();
  }

  /** Rigid fall animation from the current pose. */
  fall(): void {
    this.rig.fall();
  }

  /**
   * Topout celebration (view-only; the sim has already ended the climb). The summit is the highest
   * rock vertex within 0.5 (horizontally) of the climber's COM, computed once here; the figure mantles
   * onto it, turns to face the camera side and raises its arms, and the burst fires from the summit
   * when the feet land. Under reduced motion it snaps to the standing pose with no burst. Ended by
   * the next snapped sync (reset, new boulder, restart, difficulty, compare) or dispose().
   */
  topout(durations?: TopoutDurations): void {
    const b = this.boulder;
    if (!b) return;
    const sk = this.rig.skeleton;
    const summit = findSummit(b.geometry.getAttribute('position').array, sk.joint(J.COM));
    // face outward toward the camera side (fall back to away from the boulder center)
    let fx = this.camera.position.x - summit[0], fz = this.camera.position.z - summit[2];
    if (Math.hypot(fx, fz) < 1e-6) {
      fx = summit[0] - this.center.x;
      fz = summit[2] - this.center.z;
    }
    this.rig.topout(summit, [fx, 0, fz], durations);
    this.pendingBurst = this.reducedMotion || this.dotStyle.burstDots <= 0 ? undefined : summit;
  }

  /** Hold (true) or resume the topout celebration. Other animation is unaffected. */
  pauseCelebration(paused: boolean): void {
    this.celebrationPaused = paused;
  }

  private cancelTopout(): void {
    this.pendingBurst = undefined;
    this.burst.clear();
  }

  private resize(): void {
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 480;
    this.renderer.setSize(w, h);
    this.viewport.value = this.renderer.getDrawingBufferSize(new THREE.Vector2()).y;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    // crossing the narrow-width threshold changes the rock dot budget
    if (this.boulder && this.budget && dotBudget(w, this.boulder.holds.length, this.dotStyle).rock !== this.budget.rock) this.buildDots();
  }

  /** Stop or restart the render loop (e.g. while the widget is off-screen). */
  setRunning(on: boolean): void {
    if (on === this.running) return;
    this.running = on;
    cancelAnimationFrame(this.raf);
    if (on) {
      this.last = performance.now(); // no catch-up jump after a pause
      this.raf = requestAnimationFrame(this.tick);
    }
  }

  private tick = (): void => {
    const now = performance.now();
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    const held = this.celebrationPaused && this.rig.topoutPhase !== null;
    this.rig.update(held ? 0 : dt);
    this.reach.update(dt);
    if (this.pendingBurst && this.rig.topoutPhase !== 'mantle') {
      this.burst.start(this.pendingBurst);
      this.pendingBurst = undefined;
    }
    this.burst.update(held ? 0 : dt);
    // pan (move target and camera together) so the user's orbit angle is kept
    const desired = this.followTarget(this.tmpV);
    const k = this.reducedMotion ? 1 : 1 - Math.exp(-1.5 * dt);
    const delta = desired.sub(this.controls.target).multiplyScalar(k);
    this.controls.target.add(delta);
    this.camera.position.add(delta);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.raf = requestAnimationFrame(this.tick);
  };

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.controls.dispose();
    for (const p of this.dotLayers) p.geometry.dispose();
    this.boulder?.geometry.dispose();
    this.holdMarkers?.geometry.dispose();
    (this.holdMarkers?.material as THREE.Material | undefined)?.dispose();
    this.holdMarkers?.dispose();
    this.ground.geometry.dispose();
    (this.ground.material as THREE.MeshStandardMaterial).alphaMap?.dispose();
    (this.ground.material as THREE.Material).dispose();
    [this.rockMat, this.depthMat, this.rockDotMat, this.groundDotMat, this.holdDotMat].forEach((m) => m.dispose());
    this.rig.dispose();
    this.reach.dispose();
    this.burst.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}

/** Alpha texture for the ground disc: opaque out to `inner` (0..1 of the radius), then fading to clear at the rim. */
function radialFade(inner: number): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, '#fff');
  g.addColorStop(inner, '#fff');
  g.addColorStop(1, '#000');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(canvas);
}
