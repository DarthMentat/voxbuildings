# VoxBuildings

**Turn real-world buildings anywhere on Earth into stylized pixel-art voxel architecture (`.vox` and greedy-meshed PBR `.glb`) from OpenStreetMap, airborne LiDAR, and 3D Gaussian Splats.**

`voxbuildings` is a standalone Python CLI and library that replaces boring flat 2D footprint extrusions with **multi-wing 3D architectural massing, pitched/mansard/cross-gable roofs, recessed windows, shutters, balconies, dormers, and curated 64-color PBR pixel-art palettes**, at **any voxel size** (from `6 cm` fine architectural detail to `1 m` distant LODs).

![Hero gallery of 6 real-world pixel-art voxel buildings generated from OpenStreetMap and public airborne LiDAR across Switzerland, the USA, and Saint Lucia](docs/images/hero_gallery.png)
*Real-world buildings generated automatically from OpenStreetMap footprints and public airborne LiDAR (`swisstopo`, `USGS 3DEP`), exported to `.vox` and greedy-meshed PBR `.glb`.*

---

## Inspiration & Artistic Method

This project's core aesthetic and voxel-to-pixel-art workflow is directly inspired by **Jonas Hietala's** blog post [**"Pixel Art for an Incompetent Artist"**](https://www.jonashietala.se/blog/2026/12/14/pixel_art_for_an_incompetent_artist/) (as well as real-world 3D mapping projects like Arnis, OSM2World, F4map, Orthofacade, 3DBAG/Roofer, and Streets GL).

Jonas Hietala showed how procedural architectural recipes, quantized color ramps, directional bevel highlights, crevice ambient occlusion, and deliberate micro-detail can turn simple 3D building geometry into rich, hand-crafted-looking pixel art. `voxbuildings` adapts that **9-stage methodology** to real-world geospatial footprints, airborne LiDAR, and 3D scans to produce true 3D voxel assets that hold up from every camera angle:

![9-stage pixel-art voxel pipeline shown on Mürren Palace distilled from real swisstopo airborne LiDAR](docs/images/pipeline_9stage_steps.png)
*The 9-stage progression adapted from Jonas Hietala's method (shown on Mürren Palace, distilled from real `swisstopo` airborne LiDAR at `0.25 m`): Silhouette → Voxelization → Material ID → Surface Normals → Directional Light → Ray Shadow + AO → Convex/Concave Edges → 6-Step Quantization → Final Pixel-Art Voxel.*

---

## Quick Start (Standalone, Any Location on Earth)

No external game engine or API keys required.

```sh
# 1. Install into a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Fish shell: source .venv/bin/activate.fish
pip install -e .

# 2. Generate .vox + PBR .glb models (with LOD1 & LOD2) for any lat/lon + radius
voxbuildings generate --lat 46.5935 --lon 7.9091 --radius 150 \
    --name lauterbrunnen --voxel-size 0.25 --format both --lods 1,2 --limit 10

# 3. Go ultra-detailed (6 cm voxels!) or ground buildings onto your own GeoTIFF terrain DEM
voxbuildings generate --bbox 7.905,46.590,7.912,46.596 --dem terrain.tif \
    --voxel-size 0.06 --format glb --lods 1,2
```

Exports land in `output/standalone/<name>/`:
- **`*.vox`**: MagicaVoxel `VOX 200` with 64-entry `RGBA` + `MATL` PBR chunks and automatic `>256³` scene-graph tiling (`nTRN`/`nGRP`/`nSHP`), plus sibling `.vox.json` placement manifests.
- **`*.glb`**: Zero-dependency binary glTF 2.0 with **2D greedy rectangle meshing** across all 6 face directions (10–30× fewer triangles than naive voxel cubes), exact CCW outward normals, linear-RGB PBR materials, and real-world meter scaling, ready for **Blender, Godot, Unity, Unreal, or Three.js**.
- **`*_lod1.*` / `*_lod2.*`**: Optional coarser LODs that double voxel pitch while preserving exact real-world dimensions and silhouette.

---

## Arbitrary Voxel Pitch & Automatic LODs

Every building is first compiled into a **continuous metric `ArchitecturePlan`** (`dsl.py`) and sampled directly at whatever voxel pitch your project uses (`--voxel-size`):

![Same building sampled at 6 cm fine detail, 25 cm standard, 50 cm LOD1, and 1.00 m LOD2](docs/images/voxel_resolutions_lods.png)
*Exact same metric building plan sampled from `6 cm` (4.27M voxels) down to `1.00 m` LOD2 (988 voxels) while keeping identical real-world dimensions (`~15 × 9 × 11 m`).*

- At **fine voxel pitches (`<= 0.14 m`)**, physical brick/stone/shingle course sizes stay true to life and a **fine-detail architectural tier** automatically unlocks: multi-pane divided-light window mullions & muntins, stepped window headers & deeper sills, louvered shutters, paneled doors with handles, projecting cornice lips, and individual balcony balusters & porch posts.
- At **standard pitches (`0.25 m`)**, buildings keep the bold, readable proportions of classic pixel-art voxel architecture.
- With **`--lods 1,2`**, coarser levels preserve silhouette and meter scale while cutting voxel and triangle counts by 6–8× per level.

---

## Why Not Just Extrude 2D Footprints?

OpenStreetMap and government GIS datasets usually give only a flat 2D footprint polygon, even for iconic landmarks like **The Fairmont Chateau Lake Louise** (15,811 m², 96 vertices, **0** `building:part`s) or **The Ahwahnee** (4,672 m², 119 vertices, **0** `building:part`s). Extruding that polygon straight upward produces a flat prism, not a recognizable building.

`voxbuildings` treats the 2D footprint as a **site boundary, never the silhouette of every floor**, combining a **4-tier 3D shape evidence hierarchy**:

1. **Airborne LiDAR & 3D Gaussian Splat Distillation (`ingest_3d.py`, `lidar.py`)**: Ingests public airborne LiDAR (`.las`/`.laz` or DSM/DTM GeoTIFFs via USGS 3DEP, swisstopo, Austria VoGIS, LINZ New Zealand, Scottish SRSP) as well as **3D Gaussian Splats** (`.ply` with SH0 `f_dc_0..2` / `opacity` / `scale`, `.splat`) and `.npz` height grids. Filters floaters and overhanging trees, builds a denoised 0.5 m nDSM, segments persistent height tiers (≥2.5 m), classifies flat vs. pitched roofs from interior slopes, and matches wall/roof RGB colors into the artist palette via OKLab.
2. **OSM `building:part` 3D Parts (`sources.py`, `graph.py`)**: Uses explicit real-world 3D sub-volumes when mapped in OpenStreetMap.
3. **Grounded Landmark Blueprints (`massing.py`)**: Code-defined multi-wing architectural recipes (inspired by Jonas Hietala's Lua building recipes) anchored directly onto real GIS footprints.
4. **Automatic Voronoi Medial-Axis Multi-Wing Decomposition (`massing.py`)**: For every other L/T/U/Y/H or large building anywhere on Earth, extracts structural wing centerlines, decomposes into nested floor plates (`podium → wings → stepped core`), and evaluates overlapping per-wing `RoofPatch` heightfields (hipped, cross-gabled, mansard, and flat-parapet roofs).

### Before vs. After: Flat 2D Extrusion vs. Multi-Wing Voxels

![Before vs After: flat 2D footprint extrusions compared with multi-wing pixel-art voxel buildings for Rim Village Cafe, Murren Palace, and Bryce Canyon Lodge](docs/images/before_after_showcase.png)
*Left: naive 2D footprint extrusion ("extrude & cap"). Center & Right: `voxbuildings` automatic multi-wing decomposition and airborne LiDAR distillation (`Rim Village Cafe` at Crater Lake, `Mürren Palace`, and `Bryce Canyon Lodge`).*

### 3D Gaussian Splat (`.ply` / `.splat`) Distillation

![3D Gaussian Splat .ply distilled into denoised 3-tier pixel-art voxel architecture](docs/images/3dgs_distillation.png)
*Distilling a noisy 3D Gaussian Splat `.ply` (30k splats with floaters & foliage) into a clean 3-tier architectural model with OKLab-matched limewash walls and oxidized copper patina roofs.*

---

## Export Formats

| Format | Flag | Best For | Key Features |
| --- | --- | --- | --- |
| **glTF 2.0 Binary (`.glb`)** | `--format glb` | Blender, Godot, Unity, Unreal, Three.js | 2D greedy rectangle meshing (6 face dirs), exact CCW outward normals, linear-RGB PBR (`baseColorFactor`, `roughnessFactor`, `metallicFactor`, `emissiveFactor`), meter units, `_lod1`/`_lod2` siblings |
| **MagicaVoxel (`.vox`)** | `--format vox` | MagicaVoxel, voxel engines, raytracers | `VOX 200` with 64-entry `RGBA` + `MATL` PBR chunks, automatic `>256³` multi-model tiling (`nTRN`/`nGRP`/`nSHP`), sibling `.vox.json` manifest |
| **Both `.vox` + `.glb`** | `--format both` | Mixed asset pipelines | Single voxelization pass writes both `.vox` and `.glb` (plus LODs) |
| **VoxWorld Overlay (`.bld`)** | `build-all` / `build` | Optional **VoxWorld** engine integration | World-space `0.25 m` sparse 8×8×8 brick overlay (`VOXBLD06`) grounded into `VOXDEM01` terrain |

---

## Optional Engine Integration: VoxWorld

`voxbuildings` was originally built to power real-world Earth maps in **VoxWorld** (a compute-shader realtime voxel raytracing engine), and retains full first-class support for VoxWorld's `VOXDEM01` terrain heightmaps, 15 built-in Earth site presets, `VOXBLD06` sparse 8×8×8 brick overlays (2-cell `0.50 m` thick shells, architectural `MaterialId`s `30..43, 45, 67..69` incl. `69 = WindowGlass`, 600k brick cap), and native C++ validation (`tools/validate_voxworld.cpp`).

If you are using `voxbuildings` with a local `voxworld` checkout, see:
- **[`SETUP.md`](SETUP.md)**: Full fresh-machine setup, GIS + LiDAR dataset downloading, 15-site regeneration, and C++ verification.
- **[`VOXWORLD_INTEGRATION.md`](VOXWORLD_INTEGRATION.md)**: `.bld` drop-in deployment, `.vox` + `.vox.json` transforms, and loader invariants.

---

## Running Tests

```sh
# Works out-of-the-box on a standalone clone (no VoxWorld checkout required)
python3 tests/test_pipeline.py
# Or with pytest (pip install -e ".[dev]"):
pytest -v
```

---

## Repository Layout

- `voxbuildings/cli.py`: Unified CLI (`generate` for standalone use; `fetch`, `fetch-lidar`, `build`, `build-all`, `distill-3d`, `showcase`, `sites`).
- `voxbuildings/sites.py`: Standalone `create_standalone_site()` + auto-UTM CRS selection, `FlatDEM` / `GeoTiffDEM` / `VOXDEM01` terrain samplers, and optional VoxWorld site registry.
- `voxbuildings/sources.py`: Cached multi-source GIS acquisition (OSM v0.6 tiled API, NPS ArcGIS, optional Overture GeoJSON).
- `voxbuildings/graph.py`: Canonical `BuildingRecord` graph, road frontage ranking, party-wall occlusion intervals, and neighborhood inference.
- `voxbuildings/massing.py`: Voronoi medial-axis multi-wing decomposition, nested setbacks, grounded landmark blueprints, and vectorized `RoofPatch` heightfields.
- `voxbuildings/ingest_3d.py`: Pure-NumPy `.ply` (3DGS & RGB), `.splat`, `.las`/`.laz`, and `.npz` point cloud / Gaussian splat / raster nDSM distillation and QA guards.
- `voxbuildings/lidar.py`: Multi-provider public airborne LiDAR fetcher (`USGS 3DEP`, `swisstopo`, `Land Vorarlberg VoGIS`, `LINZ NZ`, `Scottish SRSP`).
- `voxbuildings/dsl.py`: Jonas Hietala-inspired architectural geometry DSL (`VolumeMass`, `FacadeOpening`, `FacadeAttachment`, `RoofFixture`, `ArchitecturePlan`) and 11 regional/typological kits.
- `voxbuildings/palette.py`: 64-entry artist-curated pixel-art PBR palette and OKLab perceptual color matcher.
- `voxbuildings/voxelize.py`: Continuous-to-voxel sampler supporting arbitrary `--voxel-size` (including fine-detail `<= 0.14 m` tier), LODs, and DEM-grounded world bricks.
- `voxbuildings/export_glb.py`: Zero-dependency glTF 2.0 `.glb` writer with 2D greedy rectangle meshing and linear-RGB PBR materials.
- `voxbuildings/export_vox.py`: MagicaVoxel `VOX 200` writer with `RGBA`/`MATL` and automatic 256³ multi-model chunking.
- `voxbuildings/export_bld.py`: Optional VoxWorld `VOXBLD06` sparse brick writer.
- `voxbuildings/render.py`: Jonas Hietala 9-stage orthographic voxel DDA pixel-art renderer and BEFORE/AFTER + LOD contact sheets.
- `SETUP.md`, `PROCESS.md`, `CREDITS.md`, `VOXWORLD_INTEGRATION.md`: Setup guide, design notes, data/methodology credits, and optional VoxWorld integration reference.

---

## Credits & License

- **Source code:** Licensed under the **[MIT License](LICENSE)**.
- **Pixel-art architectural methodology:** Inspired by **Jonas Hietala's** [*Pixel Art for an Incompetent Artist*](https://www.jonashietala.se/blog/2026/12/14/pixel_art_for_an_incompetent_artist/).
- **Geospatial & LiDAR data:** Generated models and overlays built from external OpenStreetMap, airborne LiDAR, or DEM datasets inherit the upstream open-data licenses and required attributions documented in **[`CREDITS.md`](CREDITS.md)**.
