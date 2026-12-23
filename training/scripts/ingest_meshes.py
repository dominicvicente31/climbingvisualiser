"""Turn downloaded rock meshes (assets/rocks/raw/*.glb|obj|ply|stl) into baked Boulder JSON.

Refuses any mesh that is not listed in assets/rocks/manifest.json with a license. That keeps
the website legally clean: every rock you ship has a recorded source + license.

    python scripts/ingest_meshes.py
"""
import json
from pathlib import Path

from climb.boulder import boulder_from_mesh

ROOT = Path(__file__).resolve().parents[2] / "assets" / "rocks"
manifest = {r["file"]: r for r in json.loads((ROOT / "manifest.json").read_text())["rocks"]}
out = ROOT / "baked"
out.mkdir(exist_ok=True)

for f in sorted((ROOT / "raw").glob("*")):
    if f.suffix.lower() not in {".glb", ".gltf", ".obj", ".ply", ".stl"}:
        continue
    entry = manifest.get(f.name)
    if not entry or not entry.get("license"):
        print(f"SKIP {f.name}: not in manifest.json with a license")
        continue
    b = boulder_from_mesh(f, source_id=entry["id"])
    b.save(out / f"{entry['id']}.json")
    print(f"baked {f.name} -> {entry['id']}.json ({len(b.positions)} holds, {entry['license']})")
