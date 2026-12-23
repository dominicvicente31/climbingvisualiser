import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ClimberRig, type ClimberStyle } from '../climber/ClimberRig';
import type { GeneratedBoulder } from '../boulder/generator';
import type { ClimbSim, Vec3 } from '../sim/ClimbSim';
import { createDotMaterial, makePoints, type ViewportUniform } from './dotMaterial';
import { dotBudget, resolveDotStyle, sampleGroundDots, sampleHoldDots, sampleSurfaceDots, type DotBudget, type DotStyle } from './dots';

export interface BoulderSceneOptions {
  style?: ClimberStyle;
  dots?: Partial<DotStyle>;
  reducedMotion?: boolean;
}

/** Owns the renderer, camera, lights and meshes. Knows nothing about policies or UI. */
export class BoulderScene {
  readonly rig: ClimberRig;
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

  private raf = 0;
  private last = performance.now();
  private ro: ResizeObserver;

  constructor(private container: HTMLElement, opts: BoulderSceneOptions = {}) {
    this.dotStyle = resolveDotStyle(opts.dots);
    this.style = opts.style ?? 'dots';
    this.scene.background = new THREE.Color(this.dotStyle.background);
    this.camera.position.set(2.4, 1.5, 2.6);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = 'block';

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.6, 0);
    this.controls.enableDamping = !opts.reducedMotion;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 0.6;
    this.controls.maxDistance = 8;

    // lights only affect solid-mode meshes; dot materials are unlit
    this.scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x2a2118, 1.1));
    const sun = new THREE.DirectionalLight(0xfff1d6, 2.2);
    sun.position.set(3, 5, 2);
    this.scene.add(sun);
    this.ground = new THREE.Mesh(new THREE.CircleGeometry(6, 48), new THREE.MeshStandardMaterial({ color: 0x2b2f36, roughness: 1 }));
    this.ground.rotation.x = -Math.PI / 2;
    this.solidGroup.add(this.ground);

    const s = this.dotStyle;
    this.rockDotMat = createDotMaterial(s.rockColor, s.rockSize, this.viewport);
    this.groundDotMat = createDotMaterial(s.groundColor, s.groundSize, this.viewport);
    this.holdDotMat = createDotMaterial(s.holdColor, s.holdSize, this.viewport);

    this.rig = new ClimberRig(s, this.viewport, opts.reducedMotion);
    this.scene.add(this.solidGroup, this.dotGroup, this.rig.group);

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
  }

  /** Total points currently drawn in dot mode (rock + ground + holds + climber). */
  pointCount(): number {
    return this.dotLayers.reduce((n, p) => n + p.geometry.getAttribute('position').count, 0) + this.rig.dotCount;
  }

  setBoulder(b: GeneratedBoulder): void {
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
    this.controls.target.set((bb.min.x + bb.max.x) / 2, (bb.max.y - bb.min.y) * 0.45, (bb.min.z + bb.max.z) / 2);
    this.buildDots();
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
    const groundPts = sampleGroundDots(budget.ground, (seed + 0x9a0d) >>> 0, s.groundRadius, s.groundFalloff, [cx, cz], {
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
    const com = sim.com();
    const limbs = sim.attached.map((i) => sim.holds[i].position as Vec3);
    const normals = sim.attached.map((i) => sim.holds[i].normal as Vec3);
    if (snap) this.rig.snap();
    this.rig.setPose(com, limbs, normals);
  }

  /** Rigid fall animation from the current pose. */
  fall(): void {
    this.rig.fall();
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

  private tick = (): void => {
    const now = performance.now();
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    this.rig.update(dt);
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
    (this.ground.material as THREE.Material).dispose();
    [this.rockMat, this.depthMat, this.rockDotMat, this.groundDotMat, this.holdDotMat].forEach((m) => m.dispose());
    this.rig.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}
