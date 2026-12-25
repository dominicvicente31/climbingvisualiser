import * as THREE from 'three';
import type { ClimberStyle } from '../climber/ClimberRig';
import type { ViewportUniform } from './dotMaterial';
import { burstOffset, sampleBurst, type BurstParticles, type DotStyle } from './dots';

/** Seconds the burst plays. */
export const BURST_SECONDS = 1;
const RING_MAX = 0.32; // solid mode: ring radius at the end, world units

/**
 * Topout burst. Pure view: the caller says where (the summit) and when. Dot mode: a seeded spray of
 * orange and white dots (their count is reserved in dotBudget) that expands and fades over ~1 s.
 * Solid mode: the same spray plus a flat ring expanding over the summit.
 */
export class TopoutBurst {
  readonly group = new THREE.Group();
  private p: BurstParticles;
  private pos: Float32Array;
  private fade: Float32Array;
  private points: THREE.Points;
  private mat: THREE.ShaderMaterial;
  private ringGeo = new THREE.RingGeometry(0.86, 1, 48);
  private ringMat: THREE.MeshBasicMaterial;
  private ring: THREE.Mesh;
  private origin = new THREE.Vector3();
  private t = 0;
  private style: ClimberStyle = 'dots';

  constructor(s: DotStyle, viewport: ViewportUniform) {
    this.p = sampleBurst(s.burstDots);
    const n = Math.max(1, this.p.count);
    this.pos = new Float32Array(n * 3);
    this.fade = new Float32Array(n);
    const a = new THREE.Color(s.burstColor), b = new THREE.Color(s.burstAltColor);
    const col = new Float32Array(n * 3);
    for (let i = 0; i < this.p.count; i++) (this.p.alt[i] ? b : a).toArray(col, i * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('aFade', new THREE.BufferAttribute(this.fade, 1).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('aColor', new THREE.BufferAttribute(col, 3));
    geo.setDrawRange(0, this.p.count);
    this.mat = new THREE.ShaderMaterial({
      uniforms: { uSize: { value: s.burstSize }, uViewportH: viewport },
      transparent: true,
      depthWrite: false,
      vertexShader: /* glsl */ `
        uniform float uSize;
        uniform float uViewportH;
        attribute float aFade;
        attribute vec3 aColor;
        varying float vFade;
        varying vec3 vColor;
        void main() {
          vFade = aFade;
          vColor = aColor;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = aFade <= 0.0 ? 0.0 : max(1.0, (0.6 + 0.4 * aFade) * uSize * projectionMatrix[1][1] * 0.5 * uViewportH / max(-mv.z, 1e-3));
        }`,
      fragmentShader: /* glsl */ `
        varying float vFade;
        varying vec3 vColor;
        void main() {
          vec2 c = gl_PointCoord - 0.5;
          if (vFade <= 0.0 || dot(c, c) > 0.25) discard;
          gl_FragColor = vec4(vColor, vFade);
          #include <colorspace_fragment>
        }`,
    });
    this.points = new THREE.Points(geo, this.mat);
    this.points.frustumCulled = false;
    this.ringMat = new THREE.MeshBasicMaterial({ color: s.burstColor, transparent: true, depthWrite: false, side: THREE.DoubleSide });
    this.ring = new THREE.Mesh(this.ringGeo, this.ringMat);
    this.ring.rotation.x = -Math.PI / 2;
    this.group.add(this.points, this.ring);
    this.group.visible = false;
  }

  get active(): boolean {
    return this.group.visible;
  }

  setStyle(style: ClimberStyle): void {
    this.style = style;
    this.ring.visible = style === 'solid';
  }

  start(origin: readonly number[]): void {
    this.origin.set(origin[0], origin[1], origin[2]);
    this.t = 0;
    this.group.visible = true;
    this.setStyle(this.style);
    this.draw();
  }

  clear(): void {
    this.group.visible = false;
  }

  update(dt: number): void {
    if (!this.group.visible) return;
    this.t += dt;
    if (this.t >= BURST_SECONDS) return this.clear();
    this.draw();
  }

  private draw(): void {
    const o = this.origin, p = this.p, t = this.t;
    for (let i = 0; i < p.count; i++) {
      const d = burstOffset(p.dir, i, p.speed[i], t);
      this.pos[i * 3] = o.x + d[0];
      this.pos[i * 3 + 1] = o.y + d[1];
      this.pos[i * 3 + 2] = o.z + d[2];
      const f = Math.min(1, t / p.life[i]);
      this.fade[i] = 1 - f * f * f; // stays bright, then fades out quickly
    }
    const g = this.points.geometry;
    g.getAttribute('position').needsUpdate = true;
    g.getAttribute('aFade').needsUpdate = true;
    if (this.style === 'solid') {
      const s = t / BURST_SECONDS;
      const r = 0.03 + (RING_MAX - 0.03) * (1 - (1 - s) ** 3);
      this.ring.position.set(o.x, o.y + 0.01, o.z);
      this.ring.scale.set(r, r, 1);
      this.ringMat.opacity = 1 - s;
    }
  }

  dispose(): void {
    this.points.geometry.dispose();
    this.mat.dispose();
    this.ringGeo.dispose();
    this.ringMat.dispose();
  }
}
