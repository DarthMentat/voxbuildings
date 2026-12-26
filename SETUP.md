# Setup & Full Regeneration Guide

This guide walks you step-by-step through setting up **`voxbuildings`** on a fresh machine and regenerating **every dataset, `.bld` world overlay, `.vox` PBR model, QA render, C++ validation check, and pipeline infographic** from scratch.

Nothing generated (`cache/`, `output/`, compiled binaries, or rendered infographic files) is committed to Git. Everything can be reproduced deterministically from this repository plus your `voxworld` terrain DEMs.

---

## 1. Prerequisites

### Required
- **Linux or macOS** (tested on Linux x86_64 with Python 3.11)
- **Python 3.10+** with `venv` and `pip`
- **A `voxworld` checkout with generated Earth site terrain DEMs** (`data/generated/<site>_far.dem` and `<site>.dem.manifest.json` for the 15 Earth sites). `voxbuildings` uses those DEMs to align coordinates and ground stone plinths into slopes.
- **Disk space**: ~3 GB free (GIS + compact `.npz` LiDAR cache is ~150 MB; all 15 `.bld` overlays + 897 `.vox` models + renders total ~1.4 GB; temporary `.laz` downloads peak at ~1 GB during `fetch-lidar` and are auto-deleted after cropping).
- **Internet access** for the initial `fetch` and `fetch-lidar` steps (all upstream APIs are free and require **zero API keys**). Once `cache/` is populated, every build step can run 100% `--offline`.

### Optional
- **C++20 compiler (`g++` or `clang++`) + `zlib` dev headers** and a compiled `voxworld/build/libvox_core.a`: needed only to compile and run the native C++ validator (`tools/validate_voxworld`).
- **Google Chrome or Chromium** (`google-chrome` or `chromium`): needed only to render `docs/pipeline_infographic.png` and `.pdf` via `tools/build_infographic.py`.

---

## 2. Clone & Locate `voxworld`

Clone `voxbuildings` alongside `voxworld` (recommended layout):

```sh
mkdir -p ~/git
cd ~/git
git clone <your-voxbuildings-repo-url> voxbuildings
cd voxbuildings
```

### How `voxbuildings` finds `voxworld`

`voxbuildings` searches for `voxworld` (specifically `data/generated/<site>_far.dem`) in this order:
1. CLI flag: `voxbuildings --voxworld-root /path/to/voxworld ...`
2. Environment variable: `VOXWORLD_ROOT=/path/to/voxworld`
3. Sibling directory: `../voxworld` next to `voxbuildings`
4. Default fallback: `~/git/voxworld`

If your `voxworld` checkout lives somewhere else, export `VOXWORLD_ROOT`:

- **Bash / Zsh:**
  ```bash
  export VOXWORLD_ROOT=/path/to/voxworld
  ```
- **Fish:**
  ```fish
  set -gx VOXWORLD_ROOT /path/to/voxworld
  ```

---

## 3. Create Python Environment & Install Dependencies

Create a dedicated virtual environment inside the repo and install `voxbuildings` in editable mode (this installs `numpy`, `shapely`, `rasterio`, `pillow`, `laspy[lazrs]` and exposes the `voxbuildings` CLI):

- **Bash / Zsh:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -e .
  ```
- **Fish:**
  ```fish
  python3 -m venv .venv
  source .venv/bin/activate.fish
  python -m pip install --upgrade pip
  pip install -e .
  ```

> **Note:** On standard Linux/macOS x86_64/arm64, `rasterio`, `shapely`, `pillow`, and `laspy[lazrs]` install from prebuilt binary wheels with no extra system packages needed. If your platform has no wheel for `rasterio`, install your distro's GDAL development package first (e.g. `sudo apt install libgdal-dev` or `brew install gdal`).

### Verify your setup

```sh
voxbuildings sites
```

You should see a table of all **15 Earth sites** with `YES` in both the `DEM` and `Man` columns. If any site reports `Missing far DEM` or `Missing manifest`, generate those site DEMs in `voxworld` first or double-check `VOXWORLD_ROOT`.

---

## 4. Download & Cache Geospatial Data (GIS + Airborne LiDAR)

All external downloads are cached under `cache/` so you only fetch them once.

### 4a. Fetch building footprints, parts, and street networks (OSM + NPS)

```sh
# Full DEM extents for all 15 sites (used by build-all)
voxbuildings fetch all --full-dem

# Also cache the smaller showcase focus bboxes (used by showcase & unit tests)
voxbuildings fetch all
```

- Pulls OpenStreetMap Overpass data (automatically subdividing dense regions if Overpass returns HTTP 400) and U.S. National Park Service ArcGIS footprints for Yosemite Valley.
- Takes roughly **2–5 minutes** depending on Overpass API load. If a site hits a transient Overpass rate limit, simply re-run `voxbuildings fetch <site_name> --full-dem`; already-cached sites return instantly.

### 4b. Fetch public airborne LiDAR height grids (nDSMs)

`voxbuildings` supports **10 public-LiDAR sites across 5 countries** (zero auth / zero API keys):
- **Switzerland (`swiss_lauterbrunnen`)**: swisstopo `swissSURFACE3D`
- **Austria (`vorarlberg`)**: Land Vorarlberg VoGIS 50 cm DSM/DTM
- **New Zealand (`linz_milford_sound`)**: LINZ Southland 1 m COGs on AWS S3
- **Scotland (`cairngorms`)**: Scottish SRSP 1 m COGs on AWS S3
- **United States (`usgs_bryce_amphitheater`, `usgs_crater_lake_wizard`, `usgs_crater_lake_caldera`, `usgs_mount_st_helens`, `usgs_yosemite_valley`, `usgs_zion_canyon`)**: USGS 3DEP (AWS EPT + National Map `.laz`)

To fetch the fast, verified production LiDAR set (matching our standard 2,116-building LiDAR build, ~5–10 minutes):

```sh
for site in swiss_lauterbrunnen vorarlberg linz_milford_sound cairngorms \
            usgs_bryce_amphitheater usgs_crater_lake_wizard \
            usgs_crater_lake_caldera usgs_mount_st_helens; do
    voxbuildings fetch-lidar "$site" --offline-gis
done
```

*(Fish loop equivalent:)*
```fish
for site in swiss_lauterbrunnen vorarlberg linz_milford_sound cairngorms \
            usgs_bryce_amphitheater usgs_crater_lake_wizard \
            usgs_crater_lake_caldera usgs_mount_st_helens
    voxbuildings fetch-lidar $site --offline-gis
end
```

> **Optional (Yosemite & Zion LiDAR):** `voxbuildings fetch-lidar all --offline-gis` also fetches USGS 3DEP `.laz` tiles for `usgs_yosemite_valley` and `usgs_zion_canyon`. Those tiles are large (hundreds of MB each on USGS RockyWeb); you can test incrementally with `--max-tiles 2` (tiles are sorted by most buildings first).
>
> **Tip:** Raw `.laz`/`.las` files are deleted automatically after extracting compact 0.5 m per-building `.npz` grids into `cache/lidar/<site>/ndsm/`. Pass `--keep-raw` if you want to inspect the raw point clouds.

---

## 5. Regenerate All Buildings (`.bld`, `.vox`, Manifests & QA Renders)

### 5a. Full 15-site production build

```sh
voxbuildings build-all --use-lidar --offline
```

What this writes to `output/all_sites/`:
- `bld/*.bld` + `*.bld.json`: **14 drop-in `VOXBLD06` world overlays** (`usgs_yellowstone_gorge` has 0 buildings inside its gorge DEM):
  - Single `.bld` per site (`CoarseClipmap64` in `voxworld` derives LOD1/LOD2 automatically)
  - **2-cell (0.50 m) thick shells** (prevents LOD2 Swiss-cheesing and preserves roof normals)
  - **Architecture-only `MaterialId`s** (`30..43, 45, 67, 68, 69` with `69 = WindowGlass`; `45 = WarmLantern` on recessed window panes only)
  - **600,000-brick cap** (`14/15` sites at 100% coverage; `st_lucia_pitons` packs top 2,554 of 4,144 buildings)
- `vox/<site>/*.vox` + `*.vox.json`: **897 standalone PBR MagicaVoxel models** (100% of sites with ≤250 buildings, top 50 landmarks on large village sites).
- `manifests/<site>_buildings.json`, `catalog.json`, `lidar_qa_report.json`: full build & LiDAR QA metadata.
- `renders/<site>_{before_after,lidar_qa,hero_9stage}.png`: visual QA contact sheets.

**Runtime:** ~5–8 minutes on a modern laptop/NUC (CPU-only, single-process, thermal-friendly).

### 5b. Useful build variations

```sh
# Rebuild only one or two sites
voxbuildings build-all --use-lidar --offline --only swiss_lauterbrunnen lake_louise

# Also export greedy-meshed PBR .glb alongside .vox (works on build, build-all, distill-3d)
voxbuildings build swiss_lauterbrunnen --limit 10 --format both --voxel-size 0.06 --lods 1,2 --offline

# Also generate optional coarser LOD1 (2x) and LOD2 (4x) hero .vox models
# (Writes <slug>_lod1.vox, <slug>_lod2.vox, adds a "lods" chain to .vox.json,
#  and renders <site>_lods.png. Note: only affects Path B .vox/.glb; .bld stays single-file.)
voxbuildings build-all --use-lidar --lods 1,2 --offline --only swiss_lauterbrunnen

# Quick single-site preview (top 15 buildings only)
voxbuildings build lake_louise --limit 15 --offline
```

### 5b-2. Standalone mode (no `voxworld` required: any location, `.vox` + `.glb`, any voxel size!)

Use `voxbuildings generate` to export `.vox` and/or `.glb` models for any lat/lon or bounding box on Earth, without cloning `voxworld`:

```sh
# High-detail 6 cm voxel buildings (.vox + greedy-meshed PBR .glb + LOD1/LOD2)
voxbuildings generate --lat 46.5935 --lon 7.9091 --radius 150 \
    --name lauterbrunnen_6cm --voxel-size 0.06 --format both --lods 1,2 --limit 10

# Explicit WGS84 bbox with an optional GeoTIFF elevation raster
voxbuildings generate --bbox 7.905,46.590,7.912,46.596 --dem /path/to/terrain.tif \
    --voxel-size 0.10 --format glb --lods 1,2
```

- Omit `--dem` for flat ground at `y = 0`, or pass any GeoTIFF (`.tif`/`.tiff`) or `VOXDEM01` `.dem`.
- `--voxel-size` accepts any pitch in meters (e.g. `0.06` for 6 cm games, `0.10`, `0.125`, `0.25`). Pitches `<= 0.14 m` unlock fine architectural detail (divided-light window mullions/muntins, stepped lintels, louvered shutters, paneled doors, projecting cornices, physical balcony balusters).
- Add `--strict-voxel-size` to prevent automatic coarsening on extra-large buildings, or `--snap-voxworld` to snap LODs to `0.125 m` VoxWorld integer scales.

### 5c. Build the multi-site & 3D Gaussian Splat showcase

Required if you also plan to regenerate the visual pipeline infographic in Step 8:

```sh
voxbuildings showcase --offline
```

Writes `output/showcase/` (Fairmont Chateau Lake Louise, The Ahwahnee, Lauterbrunnen alpine village, plus the synthetic 3DGS `.ply` distillation demo).

### 5d. Distill your own 3D Gaussian Splat or LiDAR scan onto a building

```sh
voxbuildings distill-3d lake_louise relation/18238906 /path/to/scan.ply --offline
# Add --format both for .vox + .glb, --voxel-size 0.10, --georeferenced, or --lods 1,2
```

---

## 6. Run the Automated Test Suite

```sh
python tests/test_pipeline.py
```

Expect **16/16 `PASS`** (palette water safety & architecture-only IDs, multi-wing Chateau Lake Louise & Ahwahnee massing, Voronoi medial-axis decomposition, 3DGS `.ply` distillation, `.vox`/`VOXBLD06` binary round-trip, LiDAR flat-roof & canopy-rejection QA, flush rotated window sills, `.vox` `--lods`, 2-cell `.bld` shells + `WindowGlass=69`, standalone `FlatDEM`/`GeoTiffDEM` sites, greedy-meshed PBR `.glb` winding & LODs, and 6 cm fine-detail voxelization).

*(Note: tests read cached GIS data from `cache/` for `lake_louise`, `usgs_yosemite_valley`, `swiss_lauterbrunnen`, and `usgs_mount_st_helens`, so run Step 4a before running the tests on a fresh clone.)*

---

## 7. Compile & Run Native C++ Validation Against `voxworld`

This proves every `.bld` and `.vox` file parses cleanly through `voxworld`'s actual C++ `StructureMap::load()` and `vox::load_vox_file()` with zero water-material misclassifications.

1. First, ensure `libvox_core.a` is built in your `voxworld` checkout (e.g. `cmake --build build --target vox_core` inside `voxworld`).
2. Compile `tools/validate_voxworld`:

   - **Bash / Zsh:**
     ```bash
     VOXWORLD_DIR="${VOXWORLD_ROOT:-../voxworld}"
     g++ -std=c++20 -O2 -I"$VOXWORLD_DIR" tools/validate_voxworld.cpp \
         "$VOXWORLD_DIR/build/libvox_core.a" -lz -pthread -o tools/validate_voxworld
     ```
   - **Fish:**
     ```fish
     set VOXWORLD_DIR (test -n "$VOXWORLD_ROOT"; and echo $VOXWORLD_ROOT; or echo ../voxworld)
     g++ -std=c++20 -O2 -I$VOXWORLD_DIR tools/validate_voxworld.cpp \
         $VOXWORLD_DIR/build/libvox_core.a -lz -pthread -o tools/validate_voxworld
     ```

3. Validate all generated `.bld` overlays and `.vox` models:

   ```sh
   ./tools/validate_voxworld output/all_sites/bld/*.bld
   ./tools/validate_voxworld output/all_sites/vox/*/*.vox
   ```

Every file should print `[PASS .bld]` or `[PASS .vox]` with `water=0` and exit code `0`.

---

## 8. Deploy `.bld` Overlays into `voxworld`

Copy the generated world overlays into `voxworld`'s `data/generated/` folder (`yosemite_village.bld` is already named to match `vk_world_gpu.cpp`, and existing `.bridges.bld` / `.features.bld` files are untouched):

- **Bash / Zsh:**
  ```bash
  cp output/all_sites/bld/*.bld* "${VOXWORLD_ROOT:-../voxworld}/data/generated/"
  ```
- **Fish:**
  ```fish
  set VOXWORLD_DIR (test -n "$VOXWORLD_ROOT"; and echo $VOXWORLD_ROOT; or echo ../voxworld)
  cp output/all_sites/bld/*.bld* $VOXWORLD_DIR/data/generated/
  ```

For loading Path B standalone `.vox` hero models with `vox::load_vox_file()`, see [`VOXWORLD_INTEGRATION.md`](VOXWORLD_INTEGRATION.md).

---

## 9. Regenerate the Visual Pipeline Infographic (Optional)

Requires **Step 5a** (`output/all_sites/`), **Step 5c** (`output/showcase/`), and **Chrome or Chromium** installed (`google-chrome`, `chromium`, or `CHROME_BIN=/path/to/chrome`):

```sh
python tools/build_infographic.py
```

Generates:
- `docs/pipeline_infographic.html` (self-contained HTML with embedded renders and live counts from `catalog.json`, `lidar_qa_report.json`, and `palette.py`)
- `docs/pipeline_infographic.png` (2880 px wide @2x poster)
- `docs/pipeline_infographic.pdf` (single-page vector-text PDF)

---

## 10. Reproducible Transfers & Troubleshooting

- **Moving `cache/` between machines (100% deterministic offline rebuilds):**
  If you want identical footprints and LiDAR grids on a second machine without re-querying Overpass or government servers, copy the `cache/` directory (`rsync -a cache/ newhost:~/git/voxbuildings/cache/`) and run Steps 5–9 with `--offline`.
- **`Missing far DEM` / `Missing manifest`:**
  Verify `VOXWORLD_ROOT` points to your `voxworld` repo and that `<VOXWORLD_ROOT>/data/generated/<site>_far.dem` exists.
- **Overpass API HTTP 429 / 504 timeouts during `fetch`:**
  Overpass occasionally rate-limits burst requests. Wait 30–60 seconds and re-run `voxbuildings fetch <site> --full-dem`; cached tiles are skipped automatically.
- **`validate_voxworld` rejects `MaterialId 69` or brick count `> 250000`:**
  Your `voxworld/build/libvox_core.a` is older than the `WindowGlass = 69` / `600,000`-brick update. Pull/rebuild `vox_core` in `voxworld`, then recompile `tools/validate_voxworld`.
- **`Headless Chrome/Chromium is required` when running `build_infographic.py`:**
  Install `google-chrome` or `chromium`, or export `CHROME_BIN=/path/to/chromium`.
- **Open-data attribution:**
  If you share or distribute generated `.bld`/`.vox` files or renders, keep the open-data credits listed in [`CREDITS.md`](CREDITS.md).
