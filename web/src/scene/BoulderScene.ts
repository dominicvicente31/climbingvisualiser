import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ClimberRig } from '../climber/ClimberRig';
import type { GeneratedBoulder } from '../boulder/generator';
import type { ClimbSim, Vec3 } from '../sim/ClimbSim';

/** Owns the renderer, camera, lights and meshes. Knows nothing about policies or UI. */
export class BoulderScene {
  readonly rig = new ClimberRig();
  private renderer = new THREE.WebGLRenderer({ antialias: true });
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(45, 1, 0.05, 50);
  private controls: OrbitControls;
  private rock?: THREE.Mesh;
  private holdMarkers?: THREE.InstancedMesh;
  private raf = 0;
  private last = performance.now();
  private ro: ResizeObserver;

  constructor(private container: HTMLElement) {
    this.scene.background = new THREE.Color(0x14161a);
    this.camera.position.set(2.6, 1.6, 2.8);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = 'block';

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.6, 0);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;

    this.scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x2a2118, 1.1));
    const sun = new THREE.DirectionalLight(0xfff1d6, 2.2);
    sun.position.set(3, 5, 2);
    this.scene.add(sun);
    const ground = new THREE.Mesh(new THREE.CircleGeometry(6, 48), new THREE.MeshStandardMaterial({ color: 0x2b2f36, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2;
    this.scene.add(ground, this.rig.group);

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.resize();
    this.raf = requestAnimationFrame(this.tick);
  }

  setBoulder(b: GeneratedBoulder): void {
    if (this.rock) {
      this.scene.remove(this.rock);
      this.rock.geometry.dispose();
    }
    this.rock = new THREE.Mesh(b.geometry, new THREE.MeshStandardMaterial({ color: 0x8d8a82, roughness: 0.95, flatShading: false }));
    this.scene.add(this.rock);

    if (this.holdMarkers) {
      this.scene.remove(this.holdMarkers);
      this.holdMarkers.dispose();
    }
    const m = new THREE.InstancedMesh(new THREE.SphereGeometry(0.02, 8, 8), new THREE.MeshBasicMaterial(), b.holds.length);
    const tmp = new THREE.Object3D();
    const col = new THREE.Color();
    b.holds.forEach((h, i) => {
      tmp.position.set(...h.position);
      tmp.updateMatrix();
      m.setMatrixAt(i, tmp.matrix);
      m.setColorAt(i, col.setHSL(0.02 + 0.3 * h.quality, 0.8, 0.5)); // red (bad) -> green (jug)
    });
    this.holdMarkers = m;
    this.scene.add(m);
  }

  /** Push the sim's current pose to the rig. */
  syncClimber(sim: ClimbSim, snap = false): void {
    const com = sim.com();
    const limbs = sim.attached.map((i) => sim.holds[i].position as Vec3);
    if (snap) this.rig.snap();
    this.rig.setPose(com, limbs);
  }

  private resize(): void {
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 480;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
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
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
