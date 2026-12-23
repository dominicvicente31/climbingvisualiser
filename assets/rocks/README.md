# Rock meshes

1. Download a licensed mesh into `raw/` (glb, obj, ply, stl).
2. Add an entry to `manifest.json`:
   ```json
   { "id": "rock-001", "file": "rock_001.glb", "source_url": "https://...", "author": "Name", "license": "CC0", "attribution_required": false }
   ```
3. `cd training && python scripts/ingest_meshes.py` writes `baked/rock-001.json`.
4. Train with `--rocks-dir ../assets/rocks/baked`.

Sources to check: Poly Haven (CC0), Objaverse / Objaverse-XL (per-asset license), Sketchfab (CC-licensed downloads only). `raw/` and `baked/` are git-ignored; keep `manifest.json` and `ATTRIBUTION.md` in git.
