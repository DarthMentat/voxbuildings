# VoxWorld Integration Guide

This document explains how **`voxworld`** (`~/git/voxworld`) consumes, ingests, and renders the buildings generated in `<voxbuildings>/output/all_sites/`.

> Looking to install `voxbuildings` and regenerate everything from scratch on a new machine? See **[`SETUP.md`](SETUP.md)**.

All outputs are verified against `voxworld/build/libvox_core.a` (`tools/validate_voxworld`: **14/14 `.bld` PASS**, **897/897 `.vox` PASS**, **`water_voxel_count == 0`** on every `.vox`).

---

## 1. Two Consumption Paths (Pick One or Combine)

| Path | Assets | Count | Engine Changes Required | Best For |
|---|---|---|---|---|
| **Path A: Drop-In `VOXBLD06` `.bld` Overlays** | `output/all_sites/bld/*.bld` | **14 sites / 8,668 whole buildings** (1,852,810 bricks; **2,116** real airborne LiDAR-distilled) | **None** (auto-loaded by `native_vk/vk_world_gpu.cpp`) | Immediate full-world buildings on all 14 populated Earth sites |
| **Path B: Standalone PBR `.vox` Models** | `output/all_sites/vox/<site>/*.vox` + `.vox.json` | **897 curated models** (100% of 9 smaller sites + top 50 landmarks on 5 large towns) | Instancing / scene loader via `vox::load_vox_file()` | Full 64-entry custom PBR `MATL` palettes (warm emissive windows, verdigris copper, shutters, awnings) & MagicaVoxel editing |

> **Important:** Site **#11** (`opencastle_bridge`) is intentionally excluded, and `usgs_yellowstone_gorge` (preset #3) has **0** real-world OSM buildings inside its 3 km gorge DEM.

---

## 2. Path A: Drop-In `VOXBLD06` `.bld` Overlays (Zero Code Changes)

`native_vk/vk_world_gpu.cpp` already resolves and loads each Earth site's `.bld` overlay automatically when GIS buildings are enabled:

```cpp
// native_vk/vk_world_gpu.cpp
const auto file = preset_.durable_id == "yosemite_valley"
    ? "yosemite_village.bld"
    : gis_stem + ".bld";
struct_path = resolve_asset("data/generated/" + file);
```

### Exact Filename Mapping (`output/all_sites/bld/` -> `~/git/voxworld/data/generated/`)

| Preset ID | Durable ID | Drop-In `.bld` File | Buildings | LiDAR Accepted | Bricks | Size |
|---:|---|---|---:|---:|---:|---:|
| 5 | `crater_lake_wizard` | `usgs_crater_lake_wizard.bld` | 12 | 7 | 4,025 | 2.1 MB |
| 6 | `crater_lake_caldera` | `usgs_crater_lake_caldera.bld` | 18 | 7 | 7,441 | 3.9 MB |
| 7 | `yosemite_valley` | **`yosemite_village.bld`** | 1,545 | 0* | 182,557 | 95.7 MB |
| 8 | `mount_st_helens` | `usgs_mount_st_helens.bld` | 3 | 1 | 2,253 | 1.2 MB |
| 9 | `lauterbrunnen` | `swiss_lauterbrunnen.bld` | 1,433 | 1,347 | 246,468 | 129.1 MB |
| 10 | `milford_sound` | `linz_milford_sound.bld` | 110 | 102 | 21,742 | 11.4 MB |
| 12 | `zion_canyon` | `usgs_zion_canyon.bld` | 61 | 0* | 16,721 | 8.8 MB |
| 13 | `bryce_amphitheater` | `usgs_bryce_amphitheater.bld` | 104 | 80 | 27,626 | 14.5 MB |
| 15 | `lake_louise` | `lake_louise.bld` | 223 | - | 144,700 | 75.8 MB |
| 16 | `st_lucia_pitons` | `st_lucia_pitons.bld` | 2,554 | - | 599,972 | 314.4 MB |
| 17 | `cairngorms` | `cairngorms.bld` | 112 | 1 | 33,116 | 17.4 MB |
| 18 | `vorarlberg` | `vorarlberg.bld` | 621 | 571 | 169,126 | 88.6 MB |
| 19 | `fiordland` | `fiordland.bld` | 4 | - | 2,100 | 1.1 MB |
| 20 | `seychelles` | `seychelles.bld` | 1,868 | - | 394,963 | 207.0 MB |

*\*`usgs_yosemite_valley` and `usgs_zion_canyon` have wired USGS 3DEP providers (`fetch-lidar`) ready for optional incremental top-up; `lake_louise`, `st_lucia_pitons`, `fiordland`, and `seychelles` have no open airborne LiDAR published.*

### Install Command (Bash / Zsh / Fish)

```sh
# From the voxbuildings repo root (adjust ~/git/voxworld if cloned elsewhere)
cp output/all_sites/bld/*.bld* ~/git/voxworld/data/generated/
```

### Verified `.bld` Guarantees
- **Format**: `VOXBLD06` (`geometry_only() == true`, `brick_dim() == 8`, 0.25 m world voxels, single `.bld` per site; `CoarseClipmap64` auto-builds LOD1/LOD2).
- **2-cell (0.50 m) thick shells**: Interior hollowing preserves at least 2 cells on every wall, roof, gable, eave, and recessed window backing so `CoarseClipmap64` LOD2 (`>= 32` solid cells per 2 m brick) and `compute_roof_normal()` never Swiss-cheese.
- **Brick cap**: Every file is strictly `<= 600,000` bricks (matching `core/world/structure_map.cpp`). No building is ever partially clipped.
- **Materials**: Every non-zero voxel byte is strictly a `voxworld` architectural `MaterialId` in **`30..43, 45, 67, 68, 69`** (`69 = WindowGlass` for dark/reflective windows and solar panels; `45 = WarmLantern` restricted strictly to recessed window panes, while outer door lanterns are `.vox`-only; flower boxes remap to `41`/`43`).
- **Terrain grounding**: Sampled directly against each site's `data/generated/<site>_far.dem` (`VOXDEM01`), extending stone plinths down to `min_terrain_y - 1.25 m` so buildings sit solidly on steep alpine slopes without floating.
- **Coexistence**: Does **not** overwrite `.features.bld` or `.bridges.bld`, which `vk_world_gpu.cpp` loads separately.

---

## 3. Path B: Consuming Standalone PBR `.vox` Models (897 Shortlist)

Use this path if you want `voxworld` to load individual hero/landmark `.vox` buildings with their full **64-entry custom MagicaVoxel PBR palette** (`MATL` roughness/metallic/emission, warm glowing windows, shutters, awnings, trim) via `core/io/vox_loader.hpp`.

### Directory & Manifest Structure

```text
output/all_sites/
  catalog.json                          # Per-site summary counts, brick totals, LiDAR stats, filenames
  lidar_qa_report.json                  # Aggregate & per-site LiDAR acceptance/rejection QA audit
  manifests/<site>_buildings.json       # Complete ranked list of EVERY building on <site>
  vox/<site>/
    000_<Name>.vox                      # VOX 200 binary (RGBA + MATL, auto-chunked <= 256^3)
    000_<Name>.vox.json                 # Exact world placement & scale metadata
```

### `.vox.json` Placement Schema

Example (`output/all_sites/vox/lake_louise/000_The_Fairmont_Chateau_Lake_Louise.vox.json`):

```json
{
  "building_id": "relation/18238906",
  "site_name": "lake_louise",
  "name": "The Fairmont Chateau Lake Louise",
  "provenance": "landmark_recipe",
  "vox_file": "000_The_Fairmont_Chateau_Lake_Louise.vox",
  "voxel_size_m": 0.5,
  "dimensions_xyz_yup": [623, 83, 307],
  "dimensions_mv_zup": [623, 307, 83],
  "solid_voxels": 2139234,
  "models": 6,
  "world_center_xz": [-193.921, -176.987],
  "world_origin_y": 22.843,
  "yaw_deg": 6.539
}
```

### Exact C++ Loading & World-Space Transform (`core/io/vox_loader.hpp`)

1. **Choose `voxel_scale` from `voxel_size_m`**:
   `vox_loader.hpp` defines `VOXEL_SIZE_M = 0.125f` (`voxel_size_m() = voxel_scale * 0.125f`):
   - `voxel_size_m == 0.25` -> `voxel_scale = 2` (most buildings)
   - `voxel_size_m == 0.35` -> `voxel_scale = 3` (0.375 m) or scale instance matrix by `0.35f / scene.voxel_size_m()`
   - `voxel_size_m == 0.50` -> `voxel_scale = 4` (mega-landmarks >5,000 m², e.g. Chateau Lake Louise)

   ```cpp
   #include "core/io/vox_loader.hpp"

   vox::VoxScene scene;
   std::string err;
   const int32_t scale = std::max(1, static_cast<int32_t>(std::lround(voxel_size_m / 0.125)));
   bool ok = vox::load_vox_file(vox_path, scene, &err, scale);
   // Guarantees:
   //   scene.valid() == true
   //   scene.dim_x/y/z == dimensions_xyz_yup (already Y-up, right-handed, no mirroring needed!)
   //   scene.water_voxel_count == 0 (all window glass uses low-roughness Metal or warm Emit)
   auto gpu_palette = scene.build_gpu_palette_bytes(); // 16,384 bytes (512 float4: [0..255] albedo+roughness, [256..511] metallic+emission+alpha+type)
   ```

2. **Exact Local-to-World Coordinate Transform**:
   - In `VoxScene`, voxel `(vx, vy, vz)` has local metric position relative to the OBB footprint center:
     ```cpp
     const float vs = static_cast<float>(voxel_size_m);
     const float lx = (vx + 0.5f - 0.5f * scene.dim_x) * vs;
     const float lz = (vz + 0.5f - 0.5f * scene.dim_z) * vs;
     const float wy = static_cast<float>(world_origin_y) + (vy + 0.5f) * vs;
     ```
   - Rotate `(lx, lz)` into VoxWorld world space (`+X` East, `+Y` Up, `+Z` South) by `yaw = yaw_deg * (pi / 180.0)`:
     ```cpp
     const float c = std::cos(yaw_rad);
     const float s = std::sin(yaw_rad);
     const float wx = world_center_x + lx * c - lz * s;
     const float wz = world_center_z + lx * s + lz * c;
     ```
   - **Terrain seating note**: `.vox` models are OBB-aligned with flat `world_origin_y = ground_floor_y - 0.5 m` (for clean asset inspection & arbitrary rotation). When placing a `.vox` instance onto sloped DEM terrain in `voxworld`, either keep the `.bld` foundation plinth or extend a stone foundation pad down to `min_terrain_y` beneath its footprint.

   - **Optional Multi-Resolution `.vox` LODs (`--lods`)**:
     Pass `--lods` (defaults to `1,2`) or `--lods 1,2,3` to `build`, `build-all`, `distill-3d`, or `showcase` to emit coarser same-world-size sibling `.vox` models (`<slug>_lod1.vox`, `<slug>_lod2.vox`, …) at exact integer `VoxScene::voxel_scale` multiples (`2×` / `4×` / `8×` voxel pitch → ~6–8× / ~35–64× fewer voxels) with sub-voxel trim pruned cleanly. When enabled, `<slug>.vox.json` includes a `"lods"` array listing each level's `vox_file`, `voxel_size_m`, `voxworld_voxel_scale`, `world_size_xyz_m`, `solid_voxels`, and `reduction_ratio`, and `<site>_lods.png` renders a visual LOD comparison sheet.

3. **Avoiding Double-Geometry When Mixing `.bld` + `.vox`**:
   - If you use **Path A (`.bld`)** for all buildings, do **not** also spawn the `.vox` files at the same coordinates (they represent the same buildings!).
   - If you upgrade specific hero landmarks (e.g., `relation/18238906` Fairmont Chateau Lake Louise or `nps/268` The Ahwahnee) to native `.vox` instances for full 64-color PBR palettes, either:
     - Stamp/clear the hero's world bounding box out of the site's `StructureMap`, or
     - Re-bake that site's `.bld` excluding that `building_id`.

---

## 4. Re-generating, Updating, or Distilling New 3D Scans

With `voxbuildings` installed in a virtual environment (see [`SETUP.md`](SETUP.md)):

```sh
# Fetch/top-up real airborne LiDAR nDSMs for a site (incremental cache; supports --max-tiles)
voxbuildings fetch-lidar usgs_yosemite_valley --offline-gis --max-tiles 2

# Rebuild all 15 sites from cached GIS + cached LiDAR (offline, with QA guards; add --lods for LOD1/LOD2 .vox)
voxbuildings build-all --use-lidar --offline
voxbuildings build-all --use-lidar --lods 1,2 --offline --only swiss_lauterbrunnen

# Rebuild a single site (e.g. swiss_lauterbrunnen)
voxbuildings build-all --use-lidar --offline --only swiss_lauterbrunnen

# Distill a real 3D Gaussian Splat or LiDAR scan onto a specific landmark
voxbuildings distill-3d lake_louise relation/18238906 /path/to/scan.ply --offline

# Re-validate any .vox or .bld directly against libvox_core.a
./tools/validate_voxworld /path/to/file.bld /path/to/model.vox
```

## 5. Visual QA Contact Sheets & Open-Data Attribution

Before/after renders for every populated site live in:
- `output/all_sites/renders/<site>_before_after.png`
- `output/all_sites/renders/<site>_lidar_qa.png` (OSM-only heuristic vs. real airborne LiDAR front & back views)
- `output/all_sites/renders/<site>_hero_9stage.png`

When bundling or distributing generated `.bld`/`.vox` assets with `voxworld`, include the open-data attributions and licenses documented in [`CREDITS.md`](CREDITS.md) (OSM ODbL, swisstopo OGD, Land Vorarlberg CC BY 4.0, LINZ NZ CC BY 4.0, USGS 3DEP / NPS Public Domain, Scottish SRSP OGL v3).
