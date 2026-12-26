# Real-World Map Buildings -> Pixel-Art Voxels: Process & Architecture

This document summarizes the research, design decisions, and 6-stage pipeline co-designed with `gpt-6.3-astra` to bridge [Jonas Hietala's procedural voxel-to-pixel-art workflow](https://www.jonashietala.se/blog/2026/12/14/pixel_art_for_an_incompetent_artist/) with real-world GIS, 3D point clouds / Gaussian splats, and `voxworld`'s realtime compute-shader raytracing engine.

---

## 1. Research Synthesis: How Real-World Map Projects Make Great Buildings

From surveying open-source real-world 3D map & voxel building projects (**Arnis**, **Orthofacade**, **F4map**, **OSM2World**, **Streets GL**, **3DBAG / Roofer**, **CityEngine CGA**, **OpenFACADES**, **Mapbox Standard**, **Blosm**) alongside Hietala's pixel-art blog:

| Technique | Origin | How `voxbuildings` Uses It |
|---|---|---|
| Code-defined composable architectural geometry (`box`, `windows`, `terraces`, `tank`, `dish`) | Jonas Hietala | Continuous metric `ArchitecturePlan` DSL (`VolumeMass`, `FacadeOpening`, `FacadeAttachment`, `RoofFixture`) |
| 9-stage voxel shading (normals, ray shadow + AO, convex/concave edges, 6-step ramp) | Jonas Hietala | Built-in `render.py` orthographic DDA previewer + clustered masonry/shingle palette design |
| Inverse-distance weighted neighborhood inference (`1 / (d + 10)`) | Arnis | `graph.py` infers missing levels, roof shapes, and wall palettes from nearby tagged OSM buildings |
| Fitted window bays + party-wall occlusion + road frontage ranking | OSM2World / CityEngine | `graph.py` + `dsl.py` place doors on road-facing facades, avoid buried party walls, and evenly fit window bays |
| Multi-wing decomposition & per-wing roofs instead of flat extrusion | 3DBAG / Roofer / F4map | `massing.py` decomposes footprints into nested podium/wing/core tiers with overlapping `RoofPatch` roofs |
| Real 3D shape + color distillation from LiDAR / photogrammetry / 3DGS | 3DBAG / OpenFACADES | `ingest_3d.py` distills `.ply` (3DGS or RGB), `.splat`, and `.las` clouds into clean tiers + OKLab palette colors |

---

## 2. The 6-Stage Pipeline

```text
[Stage 1: Multi-Source Acquisition]
  OSM v0.6 API + NPS Yosemite ArcGIS + VOXMAT01 aerial albedo + Optional 3D Point Cloud / 3DGS (.ply/.splat/.las)
        │
        ▼
[Stage 2: Canonical Building Graph (`graph.py`)]
  OBB local frame, road-frontage ranking, party-wall occlusion intervals,
  neighborhood inference, OSM Simple 3D Buildings height/roof/color reconciliation
        │
        ▼
[Stage 3: 3D Massing & Architectural DSL (`massing.py`, `ingest_3d.py`, `dsl.py`)]
  Priority per building:
    1) Registered 3D Point Cloud / Gaussian Splat nDSM distillation
    2) Explicit OSM `building:part` volumes
    3) Grounded Landmark Architectural Blueprints (Chateau Lake Louise, The Ahwahnee)
    4) Automatic Voronoi Medial-Axis Multi-Wing Decomposition + Stepped Setbacks
  -> Emits one continuous metric `ArchitecturePlan` with exposed tier openings & roof fixtures
        │
        ├──────────────────────────────┐
        ▼                              ▼
[Stage 4a: OBB Local Grid]      [Stage 4b: World 0.25m DEM Bricks]
  Crisp local `SemanticGrid`      Direct world-space sampling grounded into
  (no grid rotation blur!)        `VOXDEM01` DEM + interior shell hollowing
        │                              │
        ▼                              ▼
[Stage 5a: MagicaVoxel `.vox`]  [Stage 5b: `VOXBLD06` `.bld` Overlay]
  `VOX 200`, `RGBA` + `MATL`,     Exact `16 + 524 * brick_count` binary,
  256³ `nTRN`/`nGRP`/`nSHP`,      MaterialId `30..43, 45, 67..69`, drop-in for `voxworld`
  verified `water_voxel_count=0`
        │
        ▼
[Stage 6: 9-Stage Pixel-Art Render & C++ Engine Verification]
  Before/After contact sheets (`render.py`) + real `libvox_core.a` loader check (`validate_voxworld`)
```

---

## 3. Sourcing Real 3D Point Clouds & Gaussian Splats for Landmarks

When you want an exact real-world building shape without hand-authoring a landmark recipe, pass a point cloud or 3D Gaussian splat to `voxbuildings distill-3d`:

- **LiDAR Point Clouds (`.las`)**:
  - **US sites** (Yosemite, Yellowstone, Crater Lake, Zion, Bryce, Mount St. Helens): USGS 3DEP / OpenTopography (ASPRS class `6 = Building` is filtered automatically).
  - **Switzerland** (Lauterbrunnen): swisstopo `swissSURFACE3D` (0.5 m LiDAR).
  - **Canada** (Lake Louise): NRCan HRDEM / Alberta LiDAR.
  - **New Zealand** (Milford Sound / Fiordland): LINZ Elevation Data.
- **3D Gaussian Splats (`.ply` / `.splat`)**:
  - Export standard 3DGS `.ply` (from Luma AI, Polycam, Scaniverse, Nerfstudio, Postshot, or drone photogrammetry) or compact Antimatter15 `.splat`.
  - `ingest_3d.py` automatically decodes SH0 DC colors (`rgb = clip(0.5 + 0.28209479 * f_dc, 0, 1)`), strips low-opacity floaters (`sigmoid(opacity) < 0.35`), rejects bright green foliage while preserving muted verdigris copper roofs, aligns unreferenced scans onto the OSM footprint via PCA + 4-way IoU search, segments height tiers, and maps wall/roof albedos via OKLab into the crisp pixel-art palette.

---

## 4. Verified `voxworld` Engine Compatibility Invariants

Every `.vox` and `.bld` produced by `voxbuildings` is validated directly through `tools/validate_voxworld` linked against `~/git/voxworld/build/libvox_core.a`:

1. **Zero Water Misclassification (`water_voxel_count == 0`)**: `VoxScene::is_water_material()` classifies `_glass` / `_blend` materials as water if `alpha < 0.92` or bluish. All window glass in `palette.py` uses low-roughness `_metal` (`win_glass_dark`, `win_glass_sky`) or warm `_emit` (`win_glass_warm`).
2. **Exact Multi-Model Chunk Centering**: For models larger than 256 voxels on any axis (e.g., Fairmont Chateau Lake Louise at `623 × 83 × 307` across 6 chunks, The Ahwahnee at `331 × 78 × 260` across 3 chunks), each `nTRN` translation is set to `tile_origin + floor(tile_size / 2)` to match `vox_loader.cpp`.
3. **Exact `VOXBLD06` Binary Contract**: Header `<8sIf` (`b"VOXBLD06"`, `brick_count`, `0.0f`), sorted unique 21-bit signed `<iii` coordinates, 512-byte bricks indexed `lx + 8*(ly + 8*lz)`, 2-cell (`0.50 m`) thick shells, every non-zero byte in architectural `MaterialId` `{30..43, 45, 67, 68, 69}` (`< 70`), `1 <= brick_count <= 600,000`, and exact size `16 + 524 * brick_count`.
4. **Drop-In Filenames**: `yosemite_village.bld` for `usgs_yosemite_valley`, and `<site_name>.bld` for all other 14 Earth sites in `~/git/voxworld/data/generated/`.
