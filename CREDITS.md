# Credits & Data Sources

The `voxbuildings` source code is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

`voxbuildings` combines open public geospatial datasets, government airborne LiDAR, terrain elevation models, and open-source software libraries to transform real-world buildings into pixel-art voxel architecture (`.vox`, `.glb`, and optional **VoxWorld** `.bld` overlays).

Outputs generated from external GIS, LiDAR, or DEM datasets inherit the upstream open-data licenses below. If you redistribute generated `.vox` / `.glb` models, `.bld` world overlays, renders, or fork this toolset, please retain the required attributions.

---

## 1. Building Footprints, Parts & Street Vector Data

| Source | Agency / Maintainer | Sites Used | Endpoint / URL | License & Required Attribution |
| --- | --- | --- | --- | --- |
| **OpenStreetMap** (`building`, `building:part`, `highway`, `height`, `roof:*`, `building:colour`, `building:material`) | OpenStreetMap Contributors | All 15 Earth sites | Overpass API (`https://overpass-api.de/api/interpreter`, `https://overpass.kumi.systems/api/interpreter`), [openstreetmap.org](https://www.openstreetmap.org/copyright) | **ODbL 1.0** (Open Database License). Required attribution: *"© OpenStreetMap contributors"*. |
| **NPS Buildings (Public)** (National Park Service ArcGIS FeatureServer) | U.S. National Park Service (NPS) | U.S. National Park sites (`usgs_yosemite_valley`, `usgs_bryce_amphitheater`, `usgs_zion_canyon`, `usgs_crater_lake_caldera`, `usgs_crater_lake_wizard`, `usgs_mount_st_helens`) | [NPS ArcGIS FeatureServer](https://services1.arcgis.com/fBc8EJBxQRMcHlei/arcgis/rest/services/NPS_Buildings_Public/FeatureServer/0) | **U.S. Federal Government Work (Public Domain)** (17 U.S.C. § 105). Credit: *"U.S. National Park Service (NPS)"*. |

---

## 2. Airborne LiDAR Point Clouds & High-Resolution Surface Models (nDSM)

Used by `voxbuildings fetch-lidar` and `--use-lidar` to distill true building heights, flat vs. pitched roof geometry, and stepped multi-tier massing directly from laser elevation measurements.

| Source | Agency / Provider | Sites Covered | API / Data Access | License & Required Attribution |
| --- | --- | --- | --- | --- |
| **USGS 3D Elevation Program (3DEP) Lidar Point Cloud (LPC / EPT)** (`.laz` QL1/QL2) | U.S. Geological Survey (USGS) & Hobu Entwine (AWS Registry of Open Data) | `usgs_yosemite_valley`, `usgs_bryce_amphitheater`, `usgs_zion_canyon`, `usgs_crater_lake_caldera`, `usgs_crater_lake_wizard`, `usgs_mount_st_helens` | [The National Map (TNM) API](https://tnmaccess.nationalmap.gov/api/v1/products) & [USGS 3DEP AWS S3 EPT (`usgs-lidar-public`)](https://registry.opendata.aws/usgs-lidar/), [usgs.gov/3dep](https://www.usgs.gov/3d-elevation-program) | **Public Domain** (U.S. Government Work, no copyright restrictions). Credit: *"U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)"*. |
| **swissSURFACE3D** (Airborne LiDAR `.las.zip`, ASPRS Class 6 Buildings, EPSG:2056) | Federal Office of Topography **swisstopo** (Switzerland) | `swiss_lauterbrunnen` (Mürren, Wengen, Lauterbrunnen, Stechelberg, Gimmelwald) | [swisstopo STAC API](https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d), [swisstopo.admin.ch](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d) | **swisstopo Open Government Data (OGD)** (free commercial & non-commercial use with attribution). Required attribution: *"Source: Federal Office of Topography swisstopo (swissSURFACE3D)"*. |
| **VoGIS Geländemodell & Oberflächenmodell 2023 (50 cm Float32 DSM & DTM)** | **Land Vorarlberg**, Landesamt für Vermessung und Geoinformation (VoGIS, Austria) | `vorarlberg` (Lünersee / Brandnertal / Bürserberg / Bürs) | [VoGIS GeoServer WCS 2.0](https://vogis.cnv.at/geoserver/vogis/ows) (`vogis__gs2023_50cm`, `vogis__gt2023_50cm`), [data.gv.at](https://www.data.gv.at/) | **CC BY 4.0** (Creative Commons Attribution 4.0 International). Required attribution: *"Datenquelle: Land Vorarlberg – data.vorarlberg.gv.at (VoGIS 2023)"*. |
| **LINZ New Zealand Elevation: Southland LiDAR 2020–2023 (1 m DSM & DEM COGs)** | **Toitū Te Whenua Land Information New Zealand (LINZ)** & Environment Southland | `linz_milford_sound` | [NZ Elevation Registry of Open Data on AWS](https://nz-elevation.s3.ap-southeast-2.amazonaws.com/), [data.linz.govt.nz](https://data.linz.govt.nz/) | **CC BY 4.0** (Creative Commons Attribution 4.0 International). Required attribution: *"Sourced from Toitū Te Whenua Land Information New Zealand (LINZ) and Environment Southland, licensed under CC BY 4.0"*. |
| **Scottish Public Sector LiDAR Phase 1 (1 m DSM & DTM GeoTIFFs)** | **Scottish Government** / Scottish Remote Sensing Portal (SRSP) | `cairngorms` (Glenmore / Loch Morlich / CairnGorm Mountain) | [SRSP Open Data on AWS S3](https://srsp-open-data.s3.eu-west-2.amazonaws.com/), [remotesensingdata.gov.scot](https://remotesensingdata.gov.scot/) | **Open Government Licence v3.0 (OGL v3)** (Crown Copyright). Required attribution: *"Contains public sector information licensed under the Open Government Licence v3.0 (Scottish Government / Scottish Remote Sensing Portal)"*. |

### Sites Without Free Public Airborne LiDAR Coverage (Fallbacks Used)

For completeness, the remaining 4 populated VoxWorld sites were audited and currently have no free public airborne LiDAR covering their building coordinates:
- **`lake_louise`** (Banff National Park, Alberta, Canada): NRCan HRDEM currently ends west of the BC/Alberta border; uses OpenStreetMap `building:part` + bespoke Fairmont Chateau Lake Louise landmark recipe.
- **`fiordland`** (Deep Cove / Doubtful Sound, NZ): Buildings lie ~3.5 km west of the LINZ Southland 2020–2023 LiDAR tile coverage; uses OpenStreetMap + architectural kit rules.
- **`st_lucia_pitons`** (Soufrière, Saint Lucia) & **`seychelles`** (Mahé, Seychelles): No public open airborne LiDAR catalog available; uses OpenStreetMap + regional architectural kits.

---

## 3. Terrain Elevation (DEM)

Used for per-building terrain grounding (`GeoTiffDEM` in standalone mode, or `VOXDEM01` heightmaps when integrated with VoxWorld).

| Source | Agency / Provider | Purpose | URL / Reference | License & Attribution |
| --- | --- | --- | --- | --- |
| **User-supplied GeoTIFF DEMs (`--dem`)** | Any open elevation provider (e.g., USGS 3DEP, Copernicus GLO-30, LINZ, swisstopo) | Optional standalone terrain grounding & hillside plinth skirts | Passed via `voxbuildings generate --dem <file.tif>` | Inherits the upstream license of the user-supplied DEM. |
| **VoxWorld `VOXDEM01` Site Terrain Heightmaps** | Compiled in `voxworld` from **USGS 3DEP**, **swisstopo swissALTI3D**, **LINZ NZ Elevation**, **Land Vorarlberg VoGIS**, **NRCan CDEM/HRDEM**, **Scottish Government LiDAR**, and **Copernicus GLO-30 DEM** | Terrain grounding, hillside plinth skirt depth, and LiDAR slope-preserving ground normalization | Optional VoxWorld checkout (`$VOXWORLD_ROOT/data/*.dem`) | Inherits upstream open-data licenses of each regional elevation provider listed above (plus ESA/Airbus **Copernicus DEM** license where GLO-30 is used). |

---

## 4. Artistic Methodology, References & File Formats

| Reference | Author / Creator | Contribution to `voxbuildings` | Link |
| --- | --- | --- | --- |
| **"Pixel art for an incompetent artist"** (Dec 2026) | **Jonas Hietala** | Core 9-stage pixel-art architectural workflow adapted to 3D voxels: 1×1m silhouette/massing blockout → 25cm detail subdivision → 5-value hue-shifted color ramps → directional top-light bevels & warm shadow undersides → procedural masonry/timber/slate/roof-tile micro-texture → corner-pillar framing, ground plinth & cornice trim → recessed window frames/lintels/sills → subtle ambient occlusion & roof weathering. | [jonashietala.se/blog/2026/12/14/pixel_art_for_an_incompetent_artist/](https://www.jonashietala.se/blog/2026/12/14/pixel_art_for_an_incompetent_artist/) |
| **MagicaVoxel `.vox` File Format** (with `nTRN`/`nGRP`/`nSHP` scene graph & `MATL` PBR chunks) | **ephtracy** | Binary `.vox` export specification enabling multi-model (>256³) buildings and material PBR attributes. | [ephtracy/voxel-model](https://github.com/ephtracy/voxel-model/blob/master/MagicaVoxel-file-format-vox.txt) |
| **glTF 2.0 `.glb` Specification** | **The Khronos Group** | Binary glTF 2.0 container format used by `export_glb.py` for greedy-meshed PBR triangle meshes. | [KhronosGroup/glTF](https://github.com/KhronosGroup/glTF/tree/main/specification/2.0) |
| **VoxWorld `VOXBLD06` Brick Overlay & Material Palette** | VoxWorld Engine (optional integration) | 8³ sparse brick overlay binary format, 600k brick streaming cap, and architectural MaterialId palette (`30..43, 45, 67..69`, incl. `69 = WindowGlass`). | Optional `$VOXWORLD_ROOT` |

---

## 5. Open-Source Software & Python Libraries

`voxbuildings` is built on the following permissively licensed open-source libraries (all MIT / BSD / Apache-2.0):

- **NumPy** (BSD-3-Clause): array math, nDSM rasterization, built-in pure-NumPy binary `.ply`/`.splat` parsing, and voxel grid operations
- **Shapely** (BSD-3-Clause): polygon geometry, OBB framing, skeletonization, and tier nesting
- **Pillow (PIL)** (HPND / MIT-CMU): image decoding, contact sheets, and isometric renders
- **rasterio** & **GDAL** (BSD-3-Clause / MIT): GeoTIFF / Cloud-Optimized GeoTIFF (COG) reading and geodetic CRS transforms (WGS84, UTM, EPSG:3857, EPSG:2056, EPSG:31254, EPSG:2193, EPSG:27700)
- **laspy** & **lazrs** (BSD-2-Clause / Apache-2.0 / MIT): reading ASPRS `.las` and LAZ-compressed `.laz` airborne LiDAR point clouds
- **pytest** (MIT): automated pipeline and geometry QA test suite
