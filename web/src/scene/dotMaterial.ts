import * as THREE from 'three';

/** Shared per-scene uniform: drawing-buffer height in pixels (updated on resize). */
export type ViewportUniform = { value: number };

/**
 * Round, world-sized point sprites. gl_PointSize is the projected diameter of a sphere of
 * `size` world units at the point's depth, so dots shrink with distance like real geometry.
 * Fragments outside the circle are discarded (equivalent to alphaTest 0.5 on a round sprite),
 * so dots stay opaque and depth-sorted for free.
 */
export function createDotMaterial(color: string, size: number, viewport: ViewportUniform): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(color) },
      uSize: { value: size },
      uViewportH: viewport,
    },
    vertexShader: /* glsl */ `
      uniform float uSize;
      uniform float uViewportH;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = max(1.0, uSize * projectionMatrix[1][1] * 0.5 * uViewportH / max(-mv.z, 1e-3));
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      void main() {
        vec2 c = gl_PointCoord - 0.5;
        if (dot(c, c) > 0.25) discard;
        gl_FragColor = vec4(uColor, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

export function makePoints(positions: Float32Array, material: THREE.Material, dynamic = false): THREE.Points {
  const geo = new THREE.BufferGeometry();
  const attr = new THREE.BufferAttribute(positions, 3);
  if (dynamic) attr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', attr);
  if (!dynamic) geo.computeBoundingSphere();
  const pts = new THREE.Points(geo, material);
  if (dynamic) pts.frustumCulled = false;
  return pts;
}
