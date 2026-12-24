# Rock candidates (proposal, NOT approved)

Research only. Nothing here has been downloaded, nothing was added to `manifest.json`, `raw/` or `baked/`.
Researched 2026-12-24. Each row needs the owner's approval before download.

## Summary

Counts by license (47 candidates listed):

| License | Count | In manifest block below? |
|---|---|---|
| CC0-1.0 (Poly Haven) | 15 (8 rocks + 7 small "moon rock" tier-C) | yes |
| CC-BY-4.0 (Sketchfab) | 31 | yes |
| CC-BY-SA-4.0 (Sketchfab) | 1 (rock-040) | no, needs a decision: ShareAlike may apply to the baked hold data |
| Excluded, NC / ND | see "Excluded" | no |

### How licenses were verified
- Poly Haven: asset page opened for boulder_01, namaqualand_boulder_02..06, rock_07, coast_rocks_05, moon_rock_01/02/04 (each shows "CC0"), plus https://polyhaven.com/license ("all licensed as CC0", no credit needed). moon_rock_03/05/06/07 were confirmed from the Poly Haven API only (api.polyhaven.com), not the page: treat as verified-by-API.
- Sketchfab: the model pages are JavaScript-rendered and return empty to a text fetch, so the license could NOT be read from the rendered HTML. The license was read from Sketchfab's own public API record for each model (`api.sketchfab.com/v3/models/<uid>`: `license.slug`, `license.url`, `isDownloadable: true`), which is the data the page displays. Re-check the license badge in the browser when downloading. 31 of 32 were fetched from the detail endpoint; rock-028 (Bogdan Georgescu) came from the search record only (license `by`) because the detail call hit a rate limit.
- Objaverse / Objaverse-XL: not queried separately. Its Sketchfab-derived assets are the same models with the same per-asset license, so it would add no new rocks; its download route may be easier for bulk use. Not verified.
- Quixel Megascans, other libraries: not included (terms not verified; Megascans license is restricted).
- Geometry was NOT inspected (no downloads). Notes come from page descriptions, tags, and Poly Haven bounding boxes. Poly Haven bbox axis order is not confirmed to be [x,y,z] with Y up; confirm height after ingest.

### Recommended first batch of 10
Chosen on merit (CC0 first, varied shapes, 28K-205K tris), before computing the split:

| id | Source | License | Split |
|---|---|---|---|
| rock-001 | Poly Haven Boulder 01 | CC0-1.0 | train |
| rock-002 | Poly Haven Namaqualand Boulder 02 (low, wide) | CC0-1.0 | train |
| rock-003 | Poly Haven Namaqualand Boulder 03 (large, rough) | CC0-1.0 | HELD-OUT |
| rock-004 | Poly Haven Namaqualand Boulder 04 (cubic) | CC0-1.0 | train |
| rock-005 | Poly Haven Namaqualand Boulder 05 (small, low) | CC0-1.0 | train |
| rock-006 | Poly Haven Namaqualand Boulder 06 (tall, narrow) | CC0-1.0 | train |
| rock-009 | Sketchfab Big Boulder (3dhdscan) | CC-BY-4.0 | train |
| rock-010 | Sketchfab Gray Big Rock (3dhdscan) | CC-BY-4.0 | HELD-OUT |
| rock-012 | Sketchfab Mossy Beach Boulder (sixonetwo) | CC-BY-4.0 | train |
| rock-022 | Sketchfab Cloughmore Stone erratic (MCG 3D) | CC-BY-4.0 | train |

6 CC0 + 4 CC-BY. The batch contains 2 held-out rocks (003, 010) and 8 training rocks.

### Split (held-out) assignment
Computed with `climb.splits.is_heldout_name` on the proposed file names `rock_NNN.glb` (ids assigned in table order before hashing, never reordered). The split is keyed on the file name INCLUDING the extension, so every file must be stored as `.glb` under exactly these names; renaming (for example `.gltf`) would change the split. Never reassign after seeing results.

Held-out (13 of 47): rock_003, rock_010, rock_014, rock_021, rock_023, rock_030, rock_031, rock_032, rock_033, rock_034, rock_038, rock_039, rock_046.
Everything else is train. Note rock-030..034 are all held-out, and held-out rocks are 28 percent of this list (target 20 percent), which only shrinks the training pool slightly. Rock-021 (Kummakivi, extreme overhang) being held-out is a hard test case.

### What ingest must handle (`training/scripts/ingest_meshes.py`, `climb/boulder.py::boulder_from_mesh`)
- Scale: `boulder_from_mesh` rescales height to 1.4 m, so real-world size is discarded. Hand-sized stones (rock-007, tier C moon rocks) therefore become "1.4 m boulders" with unrealistically smooth/fine features; judge by shape only.
- Up axis: the loader assumes Y-up and uses `bounds[1][1]-bounds[0][1]` as height. glTF is Y-up (Poly Haven, Sketchfab glTF/GLB OK). Sketchfab "source" exports, LiDAR/drone scans and any OBJ/PLY may be Z-up and must be rotated first. Check each baked height and spread; a lying-down rock would show as short and wide.
- Multiple meshes per file: `trimesh.load(force="mesh")` concatenates all meshes. Poly Haven sets (not listed) and scans with attached ground/props would be merged in. Some Sketchfab scans include ground plates, sand or asphalt (flagged in the notes); trim before use.
- Ground cut: the loader drops points below 5 percent of height only. Scans with a large flat skirt or open (hole-y) underside need cropping/closing.
- Huge geometry: several Sketchfab scans are 450K-1M tris (rock-015, 019, 021, 026, 027, 030, 039, 040). `sample_surface_even` is slow at that size; decimate to about 100-200K first.
- Textures: ignore them. Poly Haven glTF ships 1k textures (1-3 MB) and Sketchfab zips include 4k-8k textures (tens of MB). Convert each model to a geometry-only `.glb` (no textures) before putting it in `raw/`.
- Normals/orientation: scanned meshes can have flipped faces; the hold normals come from `face_normals`, so check that normals point outward (`mesh.fix_normals()`).
- Rotation of the rocks about Y is not handled; fine for rocks.
- Sizes: Poly Haven sizes below are the real 1k glTF package sizes from the API. Sketchfab download sizes are not visible without login; the figures are estimates of geometry-only size (32 B/vertex + 12 B/face).

### Excluded (not in the table)
- **NC (non-commercial), excluded: lower bound of 148 distinct downloadable boulder/rock models** found with 4 short searches on Sketchfab (`by-nc` 83, `by-nc-sa` 65). Examples, listed only so the owner knows what was passed over: Gneiss Boulder (Ron Schott, uid eedb8c77...), Granite Boulder (Ron Schott, ed9c5bac...), Welsh Mountain Boulder (Sam Skirrow, 4c1a2919...), Bouldering rock (Josep Giribet, 7849d9d1...), Selatangar bouldering spot (robaskew, 3bb4e79f...), Glacial erratic boulder Germany (Sara Carena, 4ffb9965...). The search capped each query at 24 results, so the true number is higher.
- **ND (no derivatives), excluded: at least 81 models** (`by-nd` 13, `by-nc-nd` 68; same caveat). Baking derives hold data from the mesh, so ND is not safe.
- **Ambiguous, excluded (rule 4):** CC-BY models tagged `noai` (an AI-training opt-out; the intended reading for RL training is unclear): Erratic boulder, Germany (Sara Carena, a2d4aa1a), Boulder (Terrie Simmons-Ehrhardt, 2332c112), Lion Rock Scan (Francis Lee, 58ff6df8).
- **CC0 but unsuitable:** Sketchfab CC0 results for boulder/rock were only carved or heritage stones and a fountain (Kerry3D/Mayo3D rock art, Loughatorick prayer stone, Marchenbrunnen, Apollo lunar samples, a 64-tri low-poly boulder): not climbing rocks. Poly Haven cliffs, terrain, sets and clusters (coast_*, coastal_cliff_*, mountainside, rock_face_*, namaqualand_cliff_*, namaqualand_boulders_01, namaqualand_rocks_01, namaqualand_stones_01, rock_moss_set_*) and hand-sized pebbles rock_09 and stone_01 (0.1 m, pages show CC0) were skipped.
- **Indoor climbing walls / crag route maps / drone terrain** (Ugens Bison, CragMap, anderson0088, etc., all CC-BY) were skipped as walls or terrain, not boulders.
- Not checked at all: Smithsonian 3D, NASA 3D, OpenGameArt, Scan the World, Objaverse metadata.
- Skipped total: roughly 229 NC/ND hits plus ~140 CC-BY search hits that were buildings, art, gym walls, gravel, cliffs, rock faces or tiny stones.

### Shortfall / caveats
Only 8 Poly Haven rocks are real free-standing boulders; the other 7 CC0 rows are hand-sized lunar samples (tier C). Real CC0 boulders beyond Poly Haven were not found. The 30+ target is met (47) only by leaning on CC-BY (31), so the website must display attribution. A reasonable tiering: tier A = rock-001..006 and CC-BY rows 009-039 after visual check; tier B = 007, 008, 021, 019; tier C = 041-047.

## Candidates

Attribution text for CC-BY rows follows Sketchfab's suggested format. "n/a" size = login required.

| id | name (link) | author | license | attribution required | format; size | tris | split | suitability note |
|---|---|---|---|---|---|---|---|---|
| rock-001 | [Boulder 01](https://polyhaven.com/a/boulder_01) | Rico Cilliers | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 5.8 MB (geometry .bin 2.9 MB) | 124K | train | bbox 1.27 x 1.83 x 1.00 m. Single lichen-covered boulder, ~1.8 m; compact, chunky; base probably flat-cut by the scanner. Tagged 'cliff/rock face' too, so check it is a free-standing block. |
| rock-002 | [Namaqualand Boulder 02](https://polyhaven.com/a/namaqualand_boulder_02) | Greg Zaal (photography), Rico Cilliers (modelling) | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 5.1 MB (geometry .bin 2.3 MB) | 184K | train | bbox 2.53 x 1.23 x 0.88 m. Low, wide desert boulder (~2.5 m); likely a slab/dome with limited height; good for a slab-style test. |
| rock-003 | [Namaqualand Boulder 03](https://polyhaven.com/a/namaqualand_boulder_03) | Dario Barresi (photography), Jenelle van Heerden (modelling) | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 3.8 MB (geometry .bin 1.5 MB) | 122K | HELD-OUT | bbox 2.41 x 3.07 x 1.47 m. Large (~3 m) rough desert boulder; tallest of the Namaqualand set; rough surface gives many hold candidates. |
| rock-004 | [Namaqualand Boulder 04](https://polyhaven.com/a/namaqualand_boulder_04) | Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 3.7 MB (geometry .bin 1.3 MB) | 111K | train | bbox 2.52 x 2.50 x 1.90 m. Roughly cubic ~2.5 m boulder; most 'classic boulder problem' proportions of the set. |
| rock-005 | [Namaqualand Boulder 05](https://polyhaven.com/a/namaqualand_boulder_05) | Dario Barresi (photography), Jenelle van Heerden (modelling) | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 4.7 MB (geometry .bin 2.0 MB) | 118K | train | bbox 1.36 x 0.75 x 0.54 m. Small, low (~0.5-0.75 m) boulder; may be too short once scaled to 1.4 m (will look steep/bulgy); check for a vertical wall. |
| rock-006 | [Namaqualand Boulder 06](https://polyhaven.com/a/namaqualand_boulder_06) | Greg Zaal (photography), Jenelle van Heerden (modelling) | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 5.2 MB (geometry .bin 2.5 MB) | 205K | train | bbox 0.68 x 1.21 x 0.65 m. Tall narrow ~1.2 m boulder, near-pillar; likely steep and overhung on some faces; highest tri count of the batch. |
| rock-007 | [Rock 07](https://polyhaven.com/a/rock_07) | Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 2.2 MB (geometry .bin 0.5 MB) | 28K | train | bbox 0.17 x 0.32 x 0.14 m (hand-sized). Hand-sized stone; only usable because ingest rescales to 1.4 m. Lowest-priority CC0; lumpy, rounded, light mesh. |
| rock-008 | [Coast Rocks 05](https://polyhaven.com/a/coast_rocks_05) | Rob Tuytel | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 25.3 MB (geometry .bin 22.1 MB) | 1.45M | train | bbox 3.04 x 2.82 x 1.00 m. Large shoreline rock shelf with seaweed, ~1 m high and 3 m across: terrain-tile-like and 1.4M tris. Borderline; decimate or skip. |
| rock-009 | [Big Boulder](https://sketchfab.com/3d-models/big-boulder-d25c7784bc68468d88add544db970e3f) | 3dhdscan | CC-BY-4.0 | yes: "Big Boulder" by 3dhdscan is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/big-boulder-d25c7784bc68468d88add544db970e3f | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~1.8 MB | 65K | train | Park boulder (CZ), 116 photos, 4k maps; clean, light mesh; ground-level crop likely rounded/closed base. |
| rock-010 | [Gray Big Rock](https://sketchfab.com/3d-models/gray-big-rock-70b586d54a1e46ab9398f25369a39df3) | 3dhdscan | CC-BY-4.0 | yes: "Gray Big Rock" by 3dhdscan is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/gray-big-rock-70b586d54a1e46ab9398f25369a39df3 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~1.0 MB | 35K | HELD-OUT | Gray boulder, 164 photos, 35K tris (lightest decent scan); most-liked rock in the set (1.3K likes). |
| rock-011 | [Granite brown stone](https://sketchfab.com/3d-models/granite-brown-stone-bca05a88c6d243bfab9494468045156b) | 3dhdscan | CC-BY-4.0 | yes: "Granite brown stone" by 3dhdscan is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/granite-brown-stone-bca05a88c6d243bfab9494468045156b | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~2.3 MB | 98K | train | Granite brown stone, 129 photos; size not stated, check scale/height after ingest. |
| rock-012 | [Mossy Beach Boulder Photoscan](https://sketchfab.com/3d-models/mossy-beach-boulder-photoscan-26d9808f1ff64dc2a7e2d27bc9ab6ffe) | sixonetwo | CC-BY-4.0 | yes: "Mossy Beach Boulder Photoscan" by sixonetwo is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/mossy-beach-boulder-photoscan-26d9808f1ff64dc2a7e2d27bc9ab6ffe | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~2.0 MB | 73K | train | Polycam beach boulder (France), mossy, repaired in Blender; high-detail prop, ~73K tris. |
| rock-013 | [Orange Moss Boulder Photoscan](https://sketchfab.com/3d-models/orange-moss-boulder-photoscan-bf8c1853b87249219833ba9621f7b120) | sixonetwo | CC-BY-4.0 | yes: "Orange Moss Boulder Photoscan" by sixonetwo is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/orange-moss-boulder-photoscan-bf8c1853b87249219833ba9621f7b120 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~0.7 MB | 23K | train | Polycam beach boulder with cave-like undercut look per description; 23K tris; may have overhangs (good test). |
| rock-014 | [Forest Boulder](https://sketchfab.com/3d-models/forest-boulder-aa08e2291bc149198beb9ec8b4e39598) | Gaby4545 | CC-BY-4.0 | yes: "Forest Boulder" by Gaby4545 is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/forest-boulder-aa08e2291bc149198beb9ec8b4e39598 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~0.7 MB | 25K | HELD-OUT | Forest boulder, Meshroom + Blender decimation; 25K tris, light. |
| rock-015 | [Lone granite boulder stone](https://sketchfab.com/3d-models/lone-granite-boulder-stone-76c1bf834494466fa836fa75e355661a) | 333DDD | CC-BY-4.0 | yes: "Lone granite boulder stone" by 333DDD is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/lone-granite-boulder-stone-76c1bf834494466fa836fa75e355661a | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~12.8 MB | 457K | train | Lone isolated granite boulder in a forest, 36MP photos; 457K tris, decimate to ~100K first. |
| rock-016 | [Forest Rock Scan](https://sketchfab.com/3d-models/forest-rock-scan-240fc9abbcf64f44b2c1b540707b7d18) | nik1420 | CC-BY-4.0 | yes: "Forest Rock Scan" by nik1420 is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/forest-rock-scan-240fc9abbcf64f44b2c1b540707b7d18 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~1.6 MB | 55K | train | Forest rock, retopologised, 55K tris; mossy. |
| rock-017 | [Rock  #RCearthday](https://sketchfab.com/3d-models/rock-rcearthday-ccbdedb9ca9d411fba5659d82fcfba29) | matousekfoto | CC-BY-4.0 | yes: "Rock  #RCearthday" by matousekfoto is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/rock-rcearthday-ccbdedb9ca9d411fba5659d82fcfba29 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~9.6 MB | 317K | train | Boulder at a children's playground (real boulder in situ); raw RealityCapture scan, 317K tris; ground clutter may be attached. |
| rock-018 | [Granite block](https://sketchfab.com/3d-models/granite-block-ffb822afb855487885addfa7dfe13ac2) | matousekfoto | CC-BY-4.0 | yes: "Granite block" by matousekfoto is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/granite-block-ffb822afb855487885addfa7dfe13ac2 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~2.5 MB | 90K | train | Large granite block used as a road blocker; blocky with flat faces, probably flat-based and near-vertical sides; 90K tris. |
| rock-019 | [Large Beach Rock](https://sketchfab.com/3d-models/large-beach-rock-3d45c932270e4bbfa7aa7961ef771aed) | TheBanditOfRed | CC-BY-4.0 | yes: "Large Beach Rock" by TheBanditOfRed is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/large-beach-rock-3d45c932270e4bbfa7aa7961ef771aed | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~23.5 MB | 838K | train | Large beach rock, RealityCapture; 838K tris, needs decimation; likely includes sand around base. |
| rock-020 | [Photoscanned Large Boulder01](https://sketchfab.com/3d-models/photoscanned-large-boulder01-7bbf7aa5697a42adb972192b7952c905) | chrisg4919 | CC-BY-4.0 | yes: "Photoscanned Large Boulder01" by chrisg4919 is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/photoscanned-large-boulder01-7bbf7aa5697a42adb972192b7952c905 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~4.3 MB | 155K | train | Large boulder found hiking in Texas; 155K tris. |
| rock-021 | [Kummakivi](https://sketchfab.com/3d-models/kummakivi-d8e3b15292df46f096faf488eeeb5ca0) | Lassi Kaukonen | CC-BY-4.0 | yes: "Kummakivi" by Lassi Kaukonen is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/kummakivi-d8e3b15292df46f096faf488eeeb5ca0 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~28.6 MB | 1001K | HELD-OUT | Kummakivi balancing boulder (Finland, ~500 t, rests on a small base): strong overhang by design, 1M tris. Very hard shape; a stress test, not a first batch rock. |
| rock-022 | [Glacial Erratic. The Cloughmore Stone Rostrover.](https://sketchfab.com/3d-models/glacial-erratic-the-cloughmore-stone-rostrover-9a74494d93024599ae1655d908f34c03) | MCG 3D | CC-BY-4.0 | yes: "Glacial Erratic. The Cloughmore Stone Rostrover." by MCG 3D is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/glacial-erratic-the-cloughmore-stone-rostrover-9a74494d93024599ae1655d908f34c03 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~4.8 MB | 171K | train | Cloughmore Stone, glacial erratic ~5 x 3.2 x 2.3 m granite (per description); 171K tris; real-world scale big, rounded. |
| rock-023 | [Granite Glacial Erratic](https://sketchfab.com/3d-models/granite-glacial-erratic-683730ee213c4232bc85fa8319536667) | timfedak | CC-BY-4.0 | yes: "Granite Glacial Erratic" by timfedak is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/granite-glacial-erratic-683730ee213c4232bc85fa8319536667 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~3.3 MB | 113K | HELD-OUT | Glacial erratic granite beside a school car park; 113K tris; ground/asphalt may be attached. |
| rock-024 | [Glacial Erratic Boulder (Keele Uni)](https://sketchfab.com/3d-models/glacial-erratic-boulder-keele-uni-3d87060ef24c4b15accc70134ae78059) | l.hobson | CC-BY-4.0 | yes: "Glacial Erratic Boulder (Keele Uni)" by l.hobson is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/glacial-erratic-boulder-keele-uni-3d87060ef24c4b15accc70134ae78059 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~0.5 MB | 19K | train | Glacial erratic on a university campus; 18.6K tris, very light; no description. |
| rock-025 | ["The Bellwood Boulder" Glacial Erratic](https://sketchfab.com/3d-models/the-bellwood-boulder-glacial-erratic-45c83f8b4c7a4fcebd5069ac62328671) | Aussiemandias | CC-BY-4.0 | yes: ""The Bellwood Boulder" Glacial Erratic" by Aussiemandias is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/the-bellwood-boulder-glacial-erratic-45c83f8b4c7a4fcebd5069ac62328671 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~0.5 MB | 19K | train | Bellwood Boulder (Ottawa park erratic); 18.9K tris; large rock behind a bus shelter. |
| rock-026 | [Bellingham Arboretum BLM Boulder](https://sketchfab.com/3d-models/bellingham-arboretum-blm-boulder-9ef689bf15a448489a26c6be8316d278) | zanesterling | CC-BY-4.0 | yes: "Bellingham Arboretum BLM Boulder" by zanesterling is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/bellingham-arboretum-blm-boulder-9ef689bf15a448489a26c6be8316d278 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~20.4 MB | 692K | train | Real climbing boulder (Bellingham Arboretum, tagged climbing); 692K tris, needs decimation; likely has real holds and some steep faces. |
| rock-027 | [playground climbing rock](https://sketchfab.com/3d-models/playground-climbing-rock-5c2a1fc1c96f428bb5066b3674e854c6) | gaja | CC-BY-4.0 | yes: "playground climbing rock" by gaja is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/playground-climbing-rock-5c2a1fc1c96f428bb5066b3674e854c6 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~18.3 MB | 655K | train | Playground climbing rock, RealityScan; 655K tris; may be an artificial play rock, check shape. |
| rock-028 | [Boulder Scan](https://sketchfab.com/3d-models/boulder-scan-b3558e019a1b4070896c40b4ceffac1b) | Bogdan Georgescu | CC-BY-4.0 | yes: "Boulder Scan" by Bogdan Georgescu is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/boulder-scan-b3558e019a1b4070896c40b4ceffac1b | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~2.8 MB | 100K | train | Bouldering-tagged scan, RealityCapture; 100K tris. |
| rock-029 | [Beach Rock/Boulder In Greece, Scan](https://sketchfab.com/3d-models/beach-rockboulder-in-greece-scan-7008682ed9e94377a615b46decf1ed33) | MUSHROOM_BUILDS | CC-BY-4.0 | yes: "Beach Rock/Boulder In Greece, Scan" by MUSHROOM_BUILDS is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/beach-rockboulder-in-greece-scan-7008682ed9e94377a615b46decf1ed33 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~4.5 MB | 161K | train | Beach boulder in Greece, 120 photos, Metashape; 161K tris. |
| rock-030 | [Boulder from Peniche, Portugal](https://sketchfab.com/3d-models/boulder-from-peniche-portugal-0de640b1d95046fab552c166c6ce1938) | Marcos Silva | CC-BY-4.0 | yes: "Boulder from Peniche, Portugal" by Marcos Silva is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/boulder-from-peniche-portugal-0de640b1d95046fab552c166c6ce1938 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~17.9 MB | 636K | HELD-OUT | Boulder from Peniche, Portugal; 636K tris, needs decimation. |
| rock-031 | [Le Carosse boulder Fontainebleau](https://sketchfab.com/3d-models/le-carosse-boulder-fontainebleau-572ffb0e33464191bc47a387d34b3e84) | tecto.ipgp | CC-BY-4.0 | yes: "Le Carosse boulder Fontainebleau" by tecto.ipgp is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/le-carosse-boulder-fontainebleau-572ffb0e33464191bc47a387d34b3e84 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~12.5 MB | 437K | HELD-OUT | Le Carosse, a real Fontainebleau sandstone climbing boulder (iPhone LiDAR/3dScannerApp); 437K tris; likely overhang and slab faces. |
| rock-032 | [Rock](https://sketchfab.com/3d-models/rock-9365f82e332a4583901cf5bc614b9c84) | Albn | CC-BY-4.0 | yes: "Rock" by Albn is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/rock-9365f82e332a4583901cf5bc614b9c84 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~0.7 MB | 24K | HELD-OUT | Mossy rock scanned for a school project; 24K tris. |
| rock-033 | [Rock Garden](https://sketchfab.com/3d-models/rock-garden-7715af84dd434a8ea1637e74d0c7e7b1) | VibrantNebula | CC-BY-4.0 | yes: "Rock Garden" by VibrantNebula is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/rock-garden-7715af84dd434a8ea1637e74d0c7e7b1 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~2.5 MB | 89K | HELD-OUT | Roadside boulder ~1 m on long axis (per description), 117 photos; small. |
| rock-034 | [Boulder photogrammetry sample #1](https://sketchfab.com/3d-models/boulder-photogrammetry-sample-1-9d5b75c54e4841b1857655d71b2ce09e) | coralclimb | CC-BY-4.0 | yes: "Boulder photogrammetry sample #1" by coralclimb is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/boulder-photogrammetry-sample-1-9d5b75c54e4841b1857655d71b2ce09e | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~5.5 MB | 195K | HELD-OUT | Drone-mapped climbing boulder (Murrieta, CA); 195K tris; drone data may include ground and be coarse on undersides/overhangs. |
| rock-035 | [Granite Boulder](https://sketchfab.com/3d-models/granite-boulder-2388acd5da1f4bea9754a3224f02424f) | STONE CURATORS | CC-BY-4.0 | yes: "Granite Boulder" by STONE CURATORS is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/granite-boulder-2388acd5da1f4bea9754a3224f02424f | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~1.1 MB | 38K | train | Granite boulder, roughly 4 x 6 x 4 ft, ~3 t (per description); 38K tris. |
| rock-036 | [Granite Boulder](https://sketchfab.com/3d-models/granite-boulder-a470d6acb10547c39d7c59663ee6fc17) | Dave Rogers | CC-BY-4.0 | yes: "Granite Boulder" by Dave Rogers is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/granite-boulder-a470d6acb10547c39d7c59663ee6fc17 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~9.3 MB | 329K | train | Granite boulder on the summit of Slieve Snaght (Donegal), video-based Pix4D; 329K tris. |
| rock-037 | [dry creekbed boulder](https://sketchfab.com/3d-models/dry-creekbed-boulder-b504e7d1437e451cbedccd76d7b2d584) | Fastlearner | CC-BY-4.0 | yes: "dry creekbed boulder" by Fastlearner is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/dry-creekbed-boulder-b504e7d1437e451cbedccd76d7b2d584 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~8.5 MB | 304K | train | Large rock in a dry creek bed, 50 photos, 3DF Zephyr; 304K tris; probably noisy underside. |
| rock-038 | [Boulder at Liscannor, Ireland](https://sketchfab.com/3d-models/boulder-at-liscannor-ireland-e7f561ed8f6c47b6a38d3fb400eb9283) | MartinNF | CC-BY-4.0 | yes: "Boulder at Liscannor, Ireland" by MartinNF is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/boulder-at-liscannor-ireland-e7f561ed8f6c47b6a38d3fb400eb9283 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~1.5 MB | 53K | HELD-OUT | Sandstone boulder with cross-bedding (Liscannor, Ireland); 53K tris; layered/ledged surface good for holds. |
| rock-039 | [Interesting moss-covered rock - MTSU Animation](https://sketchfab.com/3d-models/interesting-moss-covered-rock-mtsu-animation-bf8ba1285b424e559906136d8640caf4) | MTSU Animation Virtual Production | CC-BY-4.0 | yes: "Interesting moss-covered rock - MTSU Animation" by MTSU Animation Virtual Production is licensed under CC BY 4.0 (http://creativecommons.org/licenses/by/4.0/). Source: https://sketchfab.com/3d-models/interesting-moss-covered-rock-mtsu-animation-bf8ba1285b424e559906136d8640caf4 | Sketchfab glTF/GLB zip (login needed; owner downloads manually); n/a without login; est. geometry-only ~15.8 MB | 562K | HELD-OUT | Large flat triangular moss-covered rock; 562K tris; probably slab-like and low (check height). |
| rock-040 | [Big Rock](https://sketchfab.com/3d-models/big-rock-aec3f5ecf96d40e88649bc9c746becdc) | Cat O. | CC-BY-SA-4.0 | yes: "Big Rock" by Cat O. is licensed under CC BY-SA 4.0 (http://creativecommons.org/licenses/by-sa/4.0/). Source: https://sketchfab.com/3d-models/big-rock-aec3f5ecf96d40e88649bc9c746becdc | Sketchfab glTF/GLB zip (login needed); n/a without login | 751K | train | Big Rock, a local park landmark in Sale, Manchester; 751K tris; chiselled/sculpted look. CC BY-SA: derived data may need to be shared alike; owner decision needed. |
| rock-041 | [Moon Rock 01](https://polyhaven.com/a/moon_rock_01) | Greg Zaal, Rico Cilliers, Jenelle van Heerden, Dario Barresi | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.7 MB (geometry .bin 0.45 MB) | 19K | train | bbox 0.21 x 0.11 x 0.08 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |
| rock-042 | [Moon Rock 02](https://polyhaven.com/a/moon_rock_02) | Rico Cilliers, Greg Zaal, Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.5 MB (geometry .bin 0.08 MB) | 6K | train | bbox 0.25 x 0.25 x 0.20 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |
| rock-043 | [Moon Rock 03](https://polyhaven.com/a/moon_rock_03) | Greg Zaal, Rico Cilliers, Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.5 MB (geometry .bin 0.13 MB) | 10K | train | bbox 0.11 x 0.09 x 0.06 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |
| rock-044 | [Moon Rock 04](https://polyhaven.com/a/moon_rock_04) | Greg Zaal, Rico Cilliers, Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.5 MB (geometry .bin 0.18 MB) | 14K | train | bbox 0.12 x 0.17 x 0.05 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |
| rock-045 | [Moon Rock 05](https://polyhaven.com/a/moon_rock_05) | Greg Zaal, Rico Cilliers, Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.5 MB (geometry .bin 0.23 MB) | 18K | train | bbox 0.07 x 0.08 x 0.07 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |
| rock-046 | [Moon Rock 06](https://polyhaven.com/a/moon_rock_06) | Greg Zaal, Jenelle van Heerden, Rico Cilliers | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.5 MB (geometry .bin 0.17 MB) | 13K | HELD-OUT | bbox 0.09 x 0.09 x 0.06 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |
| rock-047 | [Moon Rock 07](https://polyhaven.com/a/moon_rock_07) | Greg Zaal, Rico Cilliers, Jenelle van Heerden | CC0-1.0 | no (credit appreciated) | glTF 1k (.gltf + .bin + 1k textures); 1.4 MB (geometry .bin 0.16 MB) | 13K | train | bbox 0.10 x 0.07 x 0.06 m. Lunar sample scan, hand-sized; tier C, only if scale-normalised rocks are acceptable; likely smooth/rounded. |

## Manifest entries (CC0 and CC-BY only, ready to paste into `assets/rocks/manifest.json` after approval)

`file` values are the names the split hash is computed on; store the converted geometry-only models under exactly these names. rock-040 (CC-BY-SA) is deliberately omitted.

```json
[
  {
    "id": "rock-001",
    "file": "rock_001.glb",
    "source_url": "https://polyhaven.com/a/boulder_01",
    "author": "Rico Cilliers",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-002",
    "file": "rock_002.glb",
    "source_url": "https://polyhaven.com/a/namaqualand_boulder_02",
    "author": "Greg Zaal (photography), Rico Cilliers (modelling)",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-003",
    "file": "rock_003.glb",
    "source_url": "https://polyhaven.com/a/namaqualand_boulder_03",
    "author": "Dario Barresi (photography), Jenelle van Heerden (modelling)",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-004",
    "file": "rock_004.glb",
    "source_url": "https://polyhaven.com/a/namaqualand_boulder_04",
    "author": "Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-005",
    "file": "rock_005.glb",
    "source_url": "https://polyhaven.com/a/namaqualand_boulder_05",
    "author": "Dario Barresi (photography), Jenelle van Heerden (modelling)",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-006",
    "file": "rock_006.glb",
    "source_url": "https://polyhaven.com/a/namaqualand_boulder_06",
    "author": "Greg Zaal (photography), Jenelle van Heerden (modelling)",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-007",
    "file": "rock_007.glb",
    "source_url": "https://polyhaven.com/a/rock_07",
    "author": "Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-008",
    "file": "rock_008.glb",
    "source_url": "https://polyhaven.com/a/coast_rocks_05",
    "author": "Rob Tuytel",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-009",
    "file": "rock_009.glb",
    "source_url": "https://sketchfab.com/3d-models/big-boulder-d25c7784bc68468d88add544db970e3f",
    "author": "3dhdscan",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-010",
    "file": "rock_010.glb",
    "source_url": "https://sketchfab.com/3d-models/gray-big-rock-70b586d54a1e46ab9398f25369a39df3",
    "author": "3dhdscan",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-011",
    "file": "rock_011.glb",
    "source_url": "https://sketchfab.com/3d-models/granite-brown-stone-bca05a88c6d243bfab9494468045156b",
    "author": "3dhdscan",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-012",
    "file": "rock_012.glb",
    "source_url": "https://sketchfab.com/3d-models/mossy-beach-boulder-photoscan-26d9808f1ff64dc2a7e2d27bc9ab6ffe",
    "author": "sixonetwo",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-013",
    "file": "rock_013.glb",
    "source_url": "https://sketchfab.com/3d-models/orange-moss-boulder-photoscan-bf8c1853b87249219833ba9621f7b120",
    "author": "sixonetwo",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-014",
    "file": "rock_014.glb",
    "source_url": "https://sketchfab.com/3d-models/forest-boulder-aa08e2291bc149198beb9ec8b4e39598",
    "author": "Gaby4545",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-015",
    "file": "rock_015.glb",
    "source_url": "https://sketchfab.com/3d-models/lone-granite-boulder-stone-76c1bf834494466fa836fa75e355661a",
    "author": "333DDD",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-016",
    "file": "rock_016.glb",
    "source_url": "https://sketchfab.com/3d-models/forest-rock-scan-240fc9abbcf64f44b2c1b540707b7d18",
    "author": "nik1420",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-017",
    "file": "rock_017.glb",
    "source_url": "https://sketchfab.com/3d-models/rock-rcearthday-ccbdedb9ca9d411fba5659d82fcfba29",
    "author": "matousekfoto",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-018",
    "file": "rock_018.glb",
    "source_url": "https://sketchfab.com/3d-models/granite-block-ffb822afb855487885addfa7dfe13ac2",
    "author": "matousekfoto",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-019",
    "file": "rock_019.glb",
    "source_url": "https://sketchfab.com/3d-models/large-beach-rock-3d45c932270e4bbfa7aa7961ef771aed",
    "author": "TheBanditOfRed",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-020",
    "file": "rock_020.glb",
    "source_url": "https://sketchfab.com/3d-models/photoscanned-large-boulder01-7bbf7aa5697a42adb972192b7952c905",
    "author": "chrisg4919",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-021",
    "file": "rock_021.glb",
    "source_url": "https://sketchfab.com/3d-models/kummakivi-d8e3b15292df46f096faf488eeeb5ca0",
    "author": "Lassi Kaukonen",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-022",
    "file": "rock_022.glb",
    "source_url": "https://sketchfab.com/3d-models/glacial-erratic-the-cloughmore-stone-rostrover-9a74494d93024599ae1655d908f34c03",
    "author": "MCG 3D",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-023",
    "file": "rock_023.glb",
    "source_url": "https://sketchfab.com/3d-models/granite-glacial-erratic-683730ee213c4232bc85fa8319536667",
    "author": "timfedak",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-024",
    "file": "rock_024.glb",
    "source_url": "https://sketchfab.com/3d-models/glacial-erratic-boulder-keele-uni-3d87060ef24c4b15accc70134ae78059",
    "author": "l.hobson",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-025",
    "file": "rock_025.glb",
    "source_url": "https://sketchfab.com/3d-models/the-bellwood-boulder-glacial-erratic-45c83f8b4c7a4fcebd5069ac62328671",
    "author": "Aussiemandias",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-026",
    "file": "rock_026.glb",
    "source_url": "https://sketchfab.com/3d-models/bellingham-arboretum-blm-boulder-9ef689bf15a448489a26c6be8316d278",
    "author": "zanesterling",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-027",
    "file": "rock_027.glb",
    "source_url": "https://sketchfab.com/3d-models/playground-climbing-rock-5c2a1fc1c96f428bb5066b3674e854c6",
    "author": "gaja",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-028",
    "file": "rock_028.glb",
    "source_url": "https://sketchfab.com/3d-models/boulder-scan-b3558e019a1b4070896c40b4ceffac1b",
    "author": "Bogdan Georgescu",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-029",
    "file": "rock_029.glb",
    "source_url": "https://sketchfab.com/3d-models/beach-rockboulder-in-greece-scan-7008682ed9e94377a615b46decf1ed33",
    "author": "MUSHROOM_BUILDS",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-030",
    "file": "rock_030.glb",
    "source_url": "https://sketchfab.com/3d-models/boulder-from-peniche-portugal-0de640b1d95046fab552c166c6ce1938",
    "author": "Marcos Silva",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-031",
    "file": "rock_031.glb",
    "source_url": "https://sketchfab.com/3d-models/le-carosse-boulder-fontainebleau-572ffb0e33464191bc47a387d34b3e84",
    "author": "tecto.ipgp",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-032",
    "file": "rock_032.glb",
    "source_url": "https://sketchfab.com/3d-models/rock-9365f82e332a4583901cf5bc614b9c84",
    "author": "Albn",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-033",
    "file": "rock_033.glb",
    "source_url": "https://sketchfab.com/3d-models/rock-garden-7715af84dd434a8ea1637e74d0c7e7b1",
    "author": "VibrantNebula",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-034",
    "file": "rock_034.glb",
    "source_url": "https://sketchfab.com/3d-models/boulder-photogrammetry-sample-1-9d5b75c54e4841b1857655d71b2ce09e",
    "author": "coralclimb",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-035",
    "file": "rock_035.glb",
    "source_url": "https://sketchfab.com/3d-models/granite-boulder-2388acd5da1f4bea9754a3224f02424f",
    "author": "STONE CURATORS",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-036",
    "file": "rock_036.glb",
    "source_url": "https://sketchfab.com/3d-models/granite-boulder-a470d6acb10547c39d7c59663ee6fc17",
    "author": "Dave Rogers",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-037",
    "file": "rock_037.glb",
    "source_url": "https://sketchfab.com/3d-models/dry-creekbed-boulder-b504e7d1437e451cbedccd76d7b2d584",
    "author": "Fastlearner",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-038",
    "file": "rock_038.glb",
    "source_url": "https://sketchfab.com/3d-models/boulder-at-liscannor-ireland-e7f561ed8f6c47b6a38d3fb400eb9283",
    "author": "MartinNF",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-039",
    "file": "rock_039.glb",
    "source_url": "https://sketchfab.com/3d-models/interesting-moss-covered-rock-mtsu-animation-bf8ba1285b424e559906136d8640caf4",
    "author": "MTSU Animation Virtual Production",
    "license": "CC-BY-4.0",
    "attribution_required": true
  },
  {
    "id": "rock-041",
    "file": "rock_041.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_01",
    "author": "Greg Zaal, Rico Cilliers, Jenelle van Heerden, Dario Barresi",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-042",
    "file": "rock_042.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_02",
    "author": "Rico Cilliers, Greg Zaal, Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-043",
    "file": "rock_043.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_03",
    "author": "Greg Zaal, Rico Cilliers, Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-044",
    "file": "rock_044.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_04",
    "author": "Greg Zaal, Rico Cilliers, Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-045",
    "file": "rock_045.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_05",
    "author": "Greg Zaal, Rico Cilliers, Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-046",
    "file": "rock_046.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_06",
    "author": "Greg Zaal, Jenelle van Heerden, Rico Cilliers",
    "license": "CC0-1.0",
    "attribution_required": false
  },
  {
    "id": "rock-047",
    "file": "rock_047.glb",
    "source_url": "https://polyhaven.com/a/moon_rock_07",
    "author": "Greg Zaal, Rico Cilliers, Jenelle van Heerden",
    "license": "CC0-1.0",
    "attribution_required": false
  }
]
```
