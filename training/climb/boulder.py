"""Boulder representation + generators.

A Boulder is just a set of holds (position, surface normal, quality). The simulator
never sees a mesh; meshes are only for rendering. That keeps training fast and lets
procedural boulders and scanned rocks share one code path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sim import SPEC


@dataclass
class Boulder:
    seed: int
    positions: np.ndarray  # (N, 3) float64, y is up
    normals: np.ndarray  # (N, 3) unit vectors
    quality: np.ndarray  # (N,) in [0, 1]; 1 = jug, 0 = slopey nothing
    source: str = "procedural"

    def to_json(self) -> dict:
        return {
            "seed": int(self.seed),
            "source": self.source,
            "holds": [
                {"position": p.tolist(), "normal": n.tolist(), "quality": float(q)}
                for p, n, q in zip(self.positions, self.normals, self.quality)
            ],
        }

    @staticmethod
    def from_json(d: dict) -> "Boulder":
        h = d["holds"]
        return Boulder(
            seed=int(d["seed"]),
            positions=np.array([x["position"] for x in h], dtype=np.float64),
            normals=np.array([x["normal"] for x in h], dtype=np.float64),
            quality=np.array([x["quality"] for x in h], dtype=np.float64),
            source=d.get("source", "unknown"),
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @staticmethod
    def load(path: Path) -> "Boulder":
        return Boulder.from_json(json.loads(Path(path).read_text()))


def make_boulder(seed: int, n_holds: int = SPEC["default_n_holds"], elongation: float = 1.0, roughness: float = 0.25) -> Boulder:
    """PLACEHOLDER procedural boulder: holds scattered on a lumpy ellipsoid dome.

    Good enough to develop the sim/RL loop. Replace with mesh-based hold detection
    (see boulder_from_mesh) once the loop works end to end.
    """
    rng = np.random.default_rng(seed)
    a, b, c = 1.0 * elongation, 0.9, 1.0 / np.sqrt(elongation)
    phases = rng.uniform(0, 2 * np.pi, size=(3, 3))
    freqs = rng.uniform(1.0, 3.0, size=3)

    pts: list[np.ndarray] = []
    nrm: list[np.ndarray] = []
    min_sep, fails = SPEC["hold_min_sep"], 0
    buf = np.empty((n_holds, 3))  # placed holds, for a vectorised separation check
    while len(pts) < n_holds:
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if v[1] < -0.2:  # skip the underside
            continue
        lump = sum(np.sin(freqs[i] * 2.0 * v[i % 3] + phases[i, 0]) * np.cos(freqs[i] * v[(i + 1) % 3] + phases[i, 1]) for i in range(3))
        r = 1.0 + roughness * lump / 3.0
        p = v * r * np.array([a, b, c])
        p[1] += 0.2 * b
        if len(pts) and (np.linalg.norm(buf[: len(pts)] - p, axis=1) < min_sep).any():
            fails += 1
            if fails % 2000 == 0:
                min_sep *= 0.9
            continue
        n = np.array([v[0] / a, v[1] / b, v[2] / c])  # ellipsoid gradient
        buf[len(pts)] = p
        pts.append(p)
        nrm.append(n / np.linalg.norm(n))
    quality = rng.uniform(0.2, 1.0, size=n_holds)
    return Boulder(seed, np.array(pts), np.array(nrm), quality, "procedural")


def boulder_from_mesh(path: Path, n_holds: int = SPEC["mesh_n_holds"], seed: int = 0, target_height: float = 1.4, source_id: str = "mesh") -> Boulder:
    """Turn a scanned/downloaded rock mesh into a Boulder.

    v0 hold detection = even surface sampling + face normals; quality is a roughness
    proxy (normal variation among nearby samples). TODO: real curvature analysis.
    """
    import trimesh  # lazy: only needed for the mesh pipeline

    mesh = trimesh.load(str(path), force="mesh")
    mesh.apply_translation(-mesh.bounds[0] * np.array([0, 1, 0]) - mesh.centroid * np.array([1, 0, 1]))
    height = mesh.bounds[1][1] - mesh.bounds[0][1]
    mesh.apply_scale(target_height / max(height, 1e-9))
    pts, face_idx = trimesh.sample.sample_surface_even(mesh, n_holds * 3, seed=seed)
    nrm = mesh.face_normals[face_idx]
    keep = pts[:, 1] > 0.05 * target_height  # drop ground-level points
    pts, nrm = pts[keep], nrm[keep]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pts))[:n_holds]
    pts, nrm = pts[order], nrm[order]
    # roughness proxy: how much do neighbouring normals disagree?
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    quality = np.empty(len(pts))
    for i in range(len(pts)):
        nb = np.argsort(d[i])[1:6]
        quality[i] = np.clip(0.3 + 2.0 * (1 - np.mean(nrm[nb] @ nrm[i])), 0.0, 1.0)
    return Boulder(seed, pts, nrm, quality, f"mesh:{source_id}")
