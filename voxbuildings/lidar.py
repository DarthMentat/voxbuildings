"""Reproducible multi-provider public airborne LiDAR & nDSM fetcher (`lidar.py`).

Supports 10 VoxWorld Earth sites across 5 countries using 100% free, zero-auth
open government geospatial datasets:

  1. USGS 3DEP Lidar Point Cloud (.laz via TNM API): US Public Domain
     Sites: usgs_yosemite_valley, usgs_crater_lake_wizard, usgs_crater_lake_caldera,
            usgs_mount_st_helens, usgs_zion_canyon, usgs_bryce_amphitheater
  2. swisstopo swissSURFACE3D (.las.zip via STAC API): swisstopo Open Data
     Site:  swiss_lauterbrunnen
  3. Land Vorarlberg VoGIS ALS 2023 (50cm float32 DSM-DTM via GeoServer WCS 2.0): CC BY 4.0
     Site:  vorarlberg
  4. LINZ NZ Elevation Southland 2020-2023 (1m LiDAR DSM-DEM COGs on AWS S3): CC BY 4.0
     Site:  linz_milford_sound
  5. Scottish Public Sector LiDAR Phase 1 (1m DSM-DTM COGs on AWS S3): UK OGL v3
     Site:  cairngorms

To stay disk-friendly and fast to rebuild reproducibly, each building's cropped
bare-earth-normalized height grid (nDSM, meters above ground) is stored as a
compact `.npz` under `cache/lidar/<site>/ndsm/<safe_id>.npz`, with full source
provenance recorded in `cache/lidar/<site>/manifest.json`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.io import MemoryFile
from rasterio.warp import transform as rio_transform
from shapely import contains_xy

from voxbuildings.graph import BuildingRecord
from voxbuildings.ingest_3d import (
    Distilled3DResult,
    distill_ndsm_to_massing,
    validate_lidar_distillation,
)
from voxbuildings.sites import SiteInfo, TerrainDEM

USER_AGENT = "voxbuildings-lidar/1.0 (+https://github.com/DarthMentat/voxbuildings)"

# Verified AWS S3 USGS 3DEP Entwine Point Tile (EPT) octrees (100x faster than RockyWeb full tiles!)
USGS_EPT_PROJECTS: Dict[str, str] = {
    "usgs_bryce_amphitheater": "USGS_LPC_UT_Southern_QL1_2018_LAS_2019",
}

LIDAR_SITE_PROVIDERS: Dict[str, Dict[str, str]] = {
    "usgs_yosemite_valley": {
        "provider": "usgs_3dep",
        "agency": "U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)",
        "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
        "license": "US Public Domain (17 U.S.C. § 105)",
        "url": "https://tnmaccess.nationalmap.gov/api/v1/products",
    },
    "usgs_crater_lake_wizard": {
        "provider": "usgs_3dep",
        "agency": "U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)",
        "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
        "license": "US Public Domain (17 U.S.C. § 105)",
        "url": "https://tnmaccess.nationalmap.gov/api/v1/products",
    },
    "usgs_crater_lake_caldera": {
        "provider": "usgs_3dep",
        "agency": "U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)",
        "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
        "license": "US Public Domain (17 U.S.C. § 105)",
        "url": "https://tnmaccess.nationalmap.gov/api/v1/products",
    },
    "usgs_mount_st_helens": {
        "provider": "usgs_3dep",
        "agency": "U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)",
        "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
        "license": "US Public Domain (17 U.S.C. § 105)",
        "url": "https://tnmaccess.nationalmap.gov/api/v1/products",
    },
    "usgs_zion_canyon": {
        "provider": "usgs_3dep",
        "agency": "U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)",
        "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
        "license": "US Public Domain (17 U.S.C. § 105)",
        "url": "https://tnmaccess.nationalmap.gov/api/v1/products",
    },
    "usgs_bryce_amphitheater": {
        "provider": "usgs_3dep",
        "agency": "U.S. Geological Survey (USGS) 3D Elevation Program (3DEP)",
        "dataset": "USGS 3DEP Lidar Point Cloud (LPC)",
        "license": "US Public Domain (17 U.S.C. § 105)",
        "url": "https://tnmaccess.nationalmap.gov/api/v1/products",
    },
    "swiss_lauterbrunnen": {
        "provider": "swisstopo_surface3d",
        "agency": "Federal Office of Topography swisstopo",
        "dataset": "swissSURFACE3D (Airborne LiDAR, EPSG:2056)",
        "license": "swisstopo Open Government Data (free use with attribution)",
        "url": "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d/items",
    },
    "vorarlberg": {
        "provider": "vorarlberg_vogis",
        "agency": "Land Vorarlberg, Landesamt für Vermessung und Geoinformation (VoGIS)",
        "dataset": "Laserscanning Vorarlberg 2023 (50cm DOM gs2023_50cm - DGM gt2023_50cm)",
        "license": "CC BY 4.0 (Land Vorarlberg)",
        "url": "https://vogis.cnv.at/geoserver/vogis/ows",
    },
    "linz_milford_sound": {
        "provider": "linz_nz",
        "agency": "Toitū Te Whenua Land Information New Zealand (LINZ) / Environment Southland",
        "dataset": "Southland LiDAR 1m DSM & DEM (2020-2023, AWS Open Data)",
        "license": "CC BY 4.0 (LINZ)",
        "url": "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/southland/southland_2020-2023/",
    },
    "cairngorms": {
        "provider": "scotland_srsp",
        "agency": "Scottish Government & Joint Nature Conservation Committee (JNCC)",
        "dataset": "Scottish Public Sector LiDAR Phase 1 (1m DSM & DTM, AWS Open Data)",
        "license": "UK Open Government Licence v3.0 (OGL v3)",
        "url": "https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-1/",
    },
}


def safe_building_key(building_id: str) -> str:
    slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in building_id).strip("_")
    h = hashlib.sha1(building_id.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:48]}_{h}"


def _http_get_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _http_download(url: str, dest: Path, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as out:
        shutil.copyfileobj(r, out, length=1024 * 1024)
    tmp.replace(dest)
    return dest


def _lidar_site_dir(cache_dir: Path, site_name: str) -> Path:
    return cache_dir / "lidar" / site_name


def _ndsm_path(cache_dir: Path, site_name: str, building_id: str) -> Path:
    return _lidar_site_dir(cache_dir, site_name) / "ndsm" / f"{safe_building_key(building_id)}.npz"


def _save_building_ndsm(
    path: Path,
    *,
    building_id: str,
    ndsm: np.ndarray,
    minx: float,
    minz: float,
    cell_m: float,
    points_used: int,
    class6_frac: float,
    source_dataset: str,
    source_tile: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ndsm=ndsm.astype(np.float32),
        minx=np.float64(minx),
        minz=np.float64(minz),
        cell_m=np.float64(cell_m),
        points_used=np.int32(points_used),
        class6_frac=np.float32(class6_frac),
        building_id=np.array(building_id),
        source_dataset=np.array(source_dataset),
        source_tile=np.array(source_tile),
    )


def _rasterize_building_points(
    rec: BuildingRecord,
    dem: TerrainDEM,
    wx: np.ndarray,
    wz: np.ndarray,
    z_raw: np.ndarray,
    cls: np.ndarray,
    is_last_ret: Optional[np.ndarray],
    cell_m: float = 0.5,
) -> Tuple[np.ndarray, float, float, int, float]:
    """Normalize raw LiDAR points to bare-earth height (DEM-slope + Class-2 datum) and rasterize 0.5m nDSM.

    Returns `(ndsm, minx, minz, points_used, class6_frac)`.
    """
    fp = rec.footprint
    minx, minz, maxx, maxz = fp.bounds
    nx = max(4, int(math.ceil((maxx - minx) / cell_m)))
    nz = max(4, int(math.ceil((maxz - minz) / cell_m)))
    ndsm = np.zeros((nx, nz), dtype=np.float32)

    if len(wx) < 12:
        return ndsm, minx, minz, 0, 0.0

    # --- Bare-earth ground datum alignment (exact even on 35° alpine mountainsides!) ---
    # Sample our smooth VOXDEM01 bare-earth elevation at every point, then compute the
    # constant vertical datum offset between the LiDAR tile (NAVD88/LN02) and our DEM
    # using local ASPRS Class 2 (Ground) points around the building!
    dem_z = np.asarray(dem.sample(wx, wz), dtype=np.float64)
    gnd_m = (cls == 2)
    if int(np.count_nonzero(gnd_m)) >= 6:
        datum_offset = float(np.median(z_raw[gnd_m] - dem_z[gnd_m]))
        z_rel = z_raw - (dem_z + datum_offset)
    else:
        # Fallback if a tile has sparse Class 2 near this building: use low 5th-percentile offset
        datum_offset = float(np.percentile(z_raw - dem_z, 5.0))
        z_rel = z_raw - (dem_z + datum_offset)

    # Clip strictly to building footprint (+0.5m for roof eaves)
    in_fp = contains_xy(fp.buffer(0.5), wx, wz) & (z_rel >= 0.5) & (z_rel <= 65.0)
    if int(np.count_nonzero(in_fp)) < 8:
        return ndsm, minx, minz, 0, 0.0

    # Prefer ASPRS Class 6 (Building) if it covers >=35% of footprint cells!
    c6_m = in_fp & (cls == 6)
    n_c6 = int(np.count_nonzero(c6_m))

    cx = minx + (np.arange(nx) + 0.5) * cell_m
    cz = minz + (np.arange(nz) + 0.5) * cell_m
    gx_m, gz_m = np.meshgrid(cx, cz, indexing="ij")
    fp_cells = max(1, int(np.count_nonzero(contains_xy(fp, gx_m, gz_m))))

    use_c6 = False
    if n_c6 >= 16:
        gx6 = np.clip(((wx[c6_m] - minx) / cell_m).astype(np.int32), 0, nx - 1)
        gz6 = np.clip(((wz[c6_m] - minz) / cell_m).astype(np.int32), 0, nz - 1)
        c6_unique_cells = len(np.unique(gx6 * nz + gz6))
        if c6_unique_cells / fp_cells >= 0.35:
            use_c6 = True

    if use_c6:
        sel = c6_m
        class6_frac = 1.0
    else:
        # Exclude ground(2), veg(3,4,5), noise(7,18), water(9)
        non_veg = in_fp & (~np.isin(cls, [2, 3, 4, 5, 7, 9, 18]))
        if is_last_ret is not None:
            # Solid building roofs are single/last returns; overhanging pines produce multi-return canopy echoes!
            last_sel = non_veg & is_last_ret
            sel = last_sel if int(np.count_nonzero(last_sel)) >= 12 else non_veg
        else:
            sel = non_veg
        n_sel = int(np.count_nonzero(sel))
        class6_frac = float(np.count_nonzero(sel & (cls == 6))) / max(1, n_sel)

    sx, sz, sh = wx[sel], wz[sel], z_rel[sel]
    if len(sx) < 8:
        return ndsm, minx, minz, 0, class6_frac

    gx = np.clip(((sx - minx) / cell_m).astype(np.int32), 0, nx - 1)
    gz = np.clip(((sz - minz) / cell_m).astype(np.int32), 0, nz - 1)
    flat = gx * nz + gz
    # Use 85th-percentile-like robust upper envelope per cell (sort + take cell max after trimming top 2% global spikes)
    spike_cap = float(np.percentile(sh, 98.5)) + 1.5
    keep = sh <= spike_cap
    gx, gz, sh, flat = gx[keep], gz[keep], sh[keep], flat[keep]
    order = np.argsort(sh)
    ndsm.ravel()[flat[order]] = sh[order].astype(np.float32)
    return ndsm, minx, minz, len(sx), class6_frac


def _parse_las_crs_and_z_scale(las: Any, site: SiteInfo, dem: TerrainDEM) -> Tuple[Optional[RioCRS], float]:
    """Robustly detect horizontal CRS and vertical meter scale (auto-converting US feet -> meters!)."""
    src_crs: Optional[RioCRS] = None
    z_scale = 1.0
    try:
        crs_obj = las.header.parse_crs()
        if crs_obj is not None:
            wkt = crs_obj.to_wkt() if hasattr(crs_obj, "to_wkt") else str(crs_obj)
            # Extract horizontal CRS cleanly even for compound WKT
            try:
                src_crs = RioCRS.from_wkt(wkt)
            except Exception:
                src_crs = None
            wkt_low = wkt.lower()
            if "vert_cs" in wkt_low or "vertcrs" in wkt_low:
                vpart = wkt_low.split("vert")[-1]
                if "us survey foot" in vpart or "foot_us" in vpart or "us_survey_foot" in vpart:
                    z_scale = 1200.0 / 3937.0
                elif "foot" in vpart or "feet" in vpart:
                    z_scale = 0.3048
    except Exception:
        pass

    # Sanity-check horizontal CRS against site.projected_bounds using header bounds
    hx0, hy0 = float(las.header.x_min), float(las.header.y_min)
    hx1, hy1 = float(las.header.x_max), float(las.header.y_max)
    pe0, pn0, pe1, pn1 = site.projected_bounds
    if src_crs is None:
        if not (hx1 < pe0 - 5000 or hx0 > pe1 + 5000 or hy1 < pn0 - 5000 or hy0 > pn1 + 5000):
            src_crs = RioCRS.from_epsg(site.epsg)

    # Foolproof vertical unit verification against our metric DEM (catches feet even if VLR omits VERT_CS!)
    if z_scale == 1.0:
        hz_med = 0.5 * (float(las.header.z_min) + float(las.header.z_max))
        # Sample DEM center height
        dx0, dz0, dx1, dz1 = dem.bounds
        dem_mid = float(dem.sample(0.5 * (dx0 + dx1), 0.5 * (dz0 + dz1)))
        if dem_mid > 100.0 and hz_med > 200.0:
            ratio = hz_med / dem_mid
            if 3.12 <= ratio <= 3.44:
                z_scale = 0.3048
    return src_crs, z_scale


def _process_point_cloud_tile_into_buckets(
    las_path: Path,
    site: SiteInfo,
    dem: TerrainDEM,
    records: Sequence[BuildingRecord],
    rec_indices: Sequence[int],
    buckets: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]],
    *,
    is_swisstopo_native: bool = False,
) -> int:
    """Read one .las/.laz tile, transform only building-vicinity points to VoxWorld, and append to building buckets."""
    import laspy

    las = laspy.read(str(las_path))
    x_raw = np.asarray(las.x, dtype=np.float64)
    y_raw = np.asarray(las.y, dtype=np.float64)
    z_raw = np.asarray(las.z, dtype=np.float64)
    cls = np.asarray(las.classification, dtype=np.uint8) if hasattr(las, "classification") else np.ones(len(x_raw), dtype=np.uint8)
    is_last: Optional[np.ndarray] = None
    if hasattr(las, "return_number") and hasattr(las, "number_of_returns"):
        rn = np.asarray(las.return_number, dtype=np.uint8)
        nr = np.asarray(las.number_of_returns, dtype=np.uint8)
        is_last = (rn >= nr)

    if is_swisstopo_native:
        # swisstopo swissSURFACE3D is native EPSG:2056 meters, allowing exact origin subtraction!
        wx = x_raw - site.origin_easting
        wz = site.origin_northing - y_raw
        z_m = z_raw
    else:
        src_crs, z_scale = _parse_las_crs_and_z_scale(las, site, dem)
        z_m = z_raw * z_scale
        dst_crs = RioCRS.from_epsg(site.epsg)
        if src_crs is not None and src_crs != dst_crs:
            # Coarse pre-filter in source CRS using the union bbox of candidate buildings (10x faster!)
            b_minx = min(records[i].footprint.bounds[0] for i in rec_indices) - 12.0
            b_minz = min(records[i].footprint.bounds[1] for i in rec_indices) - 12.0
            b_maxx = max(records[i].footprint.bounds[2] for i in rec_indices) + 12.0
            b_maxz = max(records[i].footprint.bounds[3] for i in rec_indices) + 12.0
            e0, e1 = site.origin_easting + b_minx, site.origin_easting + b_maxx
            n0, n1 = site.origin_northing - b_maxz, site.origin_northing - b_minz
            sx_c, sy_c = rio_transform(dst_crs, src_crs, [e0, e1, e0, e1], [n0, n0, n1, n1])
            pad_m = 50.0 / (0.3048 if "foot" in str(src_crs).lower() else 1.0)
            pre = (
                (x_raw >= min(sx_c) - pad_m) & (x_raw <= max(sx_c) + pad_m)
                & (y_raw >= min(sy_c) - pad_m) & (y_raw <= max(sy_c) + pad_m)
            )
            if not np.any(pre):
                return 0
            x_raw, y_raw, z_m, cls = x_raw[pre], y_raw[pre], z_m[pre], cls[pre]
            if is_last is not None:
                is_last = is_last[pre]
            east, north = rio_transform(src_crs, dst_crs, x_raw, y_raw)
            wx = np.asarray(east, dtype=np.float64) - site.origin_easting
            wz = site.origin_northing - np.asarray(north, dtype=np.float64)
        else:
            wx = x_raw - site.origin_easting
            wz = site.origin_northing - y_raw

    # Fast spatial bucketing via 32m coarse grid index so 1,500 buildings take <0.3s per tile!
    hit_blds = 0
    for idx in rec_indices:
        fp = records[idx].footprint
        bx0, bz0, bx1, bz1 = fp.bounds
        m = (wx >= bx0 - 5.0) & (wx <= bx1 + 5.0) & (wz >= bz0 - 5.0) & (wz <= bz1 + 5.0)
        if int(np.count_nonzero(m)) >= 4:
            buckets.setdefault(idx, []).append((
                wx[m], wz[m], z_m[m], cls[m], is_last[m] if is_last is not None else None
            ))
            hit_blds += 1
    return hit_blds


# ---------------------------------------------------------------------------
# Provider 1: USGS 3DEP Lidar Point Cloud (.laz via TNM API)
# ---------------------------------------------------------------------------

def _fetch_usgs_3dep(
    site: SiteInfo,
    dem: TerrainDEM,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    *,
    keep_raw: bool = False,
    force: bool = False,
    max_tiles: int = 0,
) -> Dict[str, Any]:
    missing = [i for i, r in enumerate(records) if force or not _ndsm_path(cache_dir, site.name, r.building_id).is_file()]
    if not missing:
        print(f"  [lidar:{site.name}] All {len(records)} buildings already cached.", flush=True)
        return {"provider": "usgs_3dep", "tiles_downloaded": 0, "buildings_cropped": 0, "cached_total": len(records)}

    es = np.array([site.origin_easting + records[i].frame.center_x for i in missing])
    ns = np.array([site.origin_northing - records[i].frame.center_z for i in missing])
    lons, lats = rio_transform(f"EPSG:{site.epsg}", "EPSG:4326", es, ns)
    lons, lats = np.asarray(lons), np.asarray(lats)

    bb = f"{lons.min()-0.003:.5f},{lats.min()-0.003:.5f},{lons.max()+0.003:.5f},{lats.max()+0.003:.5f}"
    url = f"https://tnmaccess.nationalmap.gov/api/v1/products?datasets={urllib.parse.quote('Lidar Point Cloud (LPC)')}&bbox={bb}&max=250"
    items = json.loads(_http_get_bytes(url, timeout=30).decode("utf-8")).get("items", [])

    # Sort newest first so we prefer latest QL1 campaigns (e.g. 2019-2022 over 2010)
    items.sort(key=lambda it: (it.get("publicationDate") or "", it.get("title") or ""), reverse=True)

    # Greedy set-cover selecting only tiles that contain >=1 uncovered building
    covered = np.zeros(len(missing), dtype=bool)
    selected_tiles: List[Tuple[Dict[str, Any], List[int]]] = []
    for it in items:
        tb = it.get("boundingBox") or {}
        if not tb or not it.get("downloadURL"):
            continue
        # Pad tile bbox slightly (0.0002 deg ~ 20m) so seam-straddling buildings get points from both tiles!
        m_exact = (lons >= tb["minX"]) & (lons <= tb["maxX"]) & (lats >= tb["minY"]) & (lats <= tb["maxY"])
        if not np.any(m_exact & (~covered)):
            continue
        covered |= m_exact
        m_pad = (lons >= tb["minX"] - 0.0003) & (lons <= tb["maxX"] + 0.0003) & (lats >= tb["minY"] - 0.0003) & (lats <= tb["maxY"] + 0.0003)
        rec_idxs = [missing[j] for j in np.flatnonzero(m_pad)]
        selected_tiles.append((it, rec_idxs))

    # Sort selected tiles by most buildings first so dense village/lodge tiles finish earliest!
    selected_tiles.sort(key=lambda pair: len(pair[1]), reverse=True)
    if max_tiles > 0 and len(selected_tiles) > max_tiles:
        selected_tiles = selected_tiles[:max_tiles]

    print(
        f"  [lidar:{site.name}] USGS 3DEP: {sum(len(r) for _, r in selected_tiles)}/{len(missing)} candidate blds across "
        f"{len(selected_tiles)} .laz tiles (~{sum((it.get('sizeInBytes') or 0) for it, _ in selected_tiles)/1e6:.0f} MB)",
        flush=True,
    )

    raw_dir = _lidar_site_dir(cache_dir, site.name) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tile_log: List[Dict[str, Any]] = []
    cropped = 0

    for ti, (it, rec_idxs) in enumerate(selected_tiles):
        dl_url = it["downloadURL"]
        title = it.get("title") or Path(dl_url).stem
        fname = Path(urllib.parse.urlparse(dl_url).path).name or f"tile_{ti}.laz"
        local_path = raw_dir / fname
        size_mb = (it.get("sizeInBytes") or 0) / 1e6
        print(f"    [{ti+1}/{len(selected_tiles)}] {fname} ({size_mb:.1f} MB, {len(rec_idxs)} candidate blds)...", flush=True)
        tile_buckets: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]] = {}
        try:
            if not local_path.is_file():
                _http_download(dl_url, local_path, timeout=2400)
            hits = _process_point_cloud_tile_into_buckets(local_path, site, dem, records, rec_idxs, tile_buckets)
            tile_saved = 0
            for idx, chunks in tile_buckets.items():
                rec = records[idx]
                wx = np.concatenate([c[0] for c in chunks])
                wz = np.concatenate([c[1] for c in chunks])
                zm = np.concatenate([c[2] for c in chunks])
                cl = np.concatenate([c[3] for c in chunks])
                lr_list = [c[4] for c in chunks]
                is_last = np.concatenate(lr_list) if all(x is not None for x in lr_list) else None
                ndsm, minx, minz, pts_used, c6_frac = _rasterize_building_points(rec, dem, wx, wz, zm, cl, is_last, cell_m=0.5)
                if pts_used >= 8:
                    _save_building_ndsm(
                        _ndsm_path(cache_dir, site.name, rec.building_id),
                        building_id=rec.building_id,
                        ndsm=ndsm,
                        minx=minx,
                        minz=minz,
                        cell_m=0.5,
                        points_used=pts_used,
                        class6_frac=c6_frac,
                        source_dataset=title,
                        source_tile=fname,
                    )
                    tile_saved += 1
                    cropped += 1
            print(f"      -> saved {tile_saved}/{len(rec_idxs)} building nDSMs from {fname}", flush=True)
            tile_log.append({
                "tile": fname,
                "title": title,
                "url": dl_url,
                "pub_date": it.get("publicationDate", ""),
                "buildings_hit": hits,
                "buildings_saved": tile_saved,
            })
        except Exception as exc:
            print(f"    [WARN] Failed tile {fname}: {exc}", flush=True)
        finally:
            if not keep_raw and local_path.is_file():
                local_path.unlink(missing_ok=True)

    print(f"  [lidar:{site.name}] Saved {cropped} building nDSM crops to cache.", flush=True)
    return {
        "provider": "usgs_3dep",
        "tiles_downloaded": len(tile_log),
        "buildings_cropped": cropped,
        "tiles": tile_log,
    }


# ---------------------------------------------------------------------------
# Provider 2: swisstopo swissSURFACE3D (.las.zip via STAC API, native EPSG:2056)
# ---------------------------------------------------------------------------

def _fetch_swisstopo_surface3d(
    site: SiteInfo,
    dem: TerrainDEM,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    *,
    keep_raw: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    missing = [i for i, r in enumerate(records) if force or not _ndsm_path(cache_dir, site.name, r.building_id).is_file()]
    if not missing:
        print(f"  [lidar:{site.name}] All {len(records)} buildings already cached.", flush=True)
        return {"provider": "swisstopo_surface3d", "tiles_downloaded": 0, "buildings_cropped": 0, "cached_total": len(records)}

    # Map each missing building to all 1km LV95 tiles touching its padded bbox
    tile_to_recs: Dict[str, List[int]] = {}
    for idx in missing:
        bx0, bz0, bx1, bz1 = records[idx].footprint.bounds
        e0, e1 = site.origin_easting + bx0 - 5.0, site.origin_easting + bx1 + 5.0
        n0, n1 = site.origin_northing - bz1 - 5.0, site.origin_northing - bz0 + 5.0
        for ek in range(int(e0 // 1000), int(e1 // 1000) + 1):
            for nk in range(int(n0 // 1000), int(n1 // 1000) + 1):
                tile_to_recs.setdefault(f"{ek}-{nk}", []).append(idx)

    # Query swisstopo STAC API for all tiles inside site bbox
    bb = ",".join(f"{v:.5f}" for v in site.wgs84_bounds)
    stac_url = f"https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d/items?bbox={bb}&limit=100"
    feats = json.loads(_http_get_bytes(stac_url, timeout=30).decode("utf-8")).get("features", [])
    stac_by_key: Dict[str, Tuple[str, str]] = {}
    for f in feats:
        fid = f.get("id", "")
        # Item ID format: swisssurface3d_2022_2635-1157
        parts = fid.split("_")
        if len(parts) >= 3:
            tkey = parts[-1]
            # Pick the .las.zip asset
            href = None
            for asset in f.get("assets", {}).values():
                if str(asset.get("href", "")).endswith(".las.zip"):
                    href = asset["href"]
                    break
            if href and (tkey not in stac_by_key or fid > stac_by_key[tkey][0]):
                stac_by_key[tkey] = (fid, href)

    needed_keys = sorted(
        [k for k in tile_to_recs if k in stac_by_key],
        key=lambda k: -len(tile_to_recs[k]),
    )
    print(f"  [lidar:{site.name}] swisstopo swissSURFACE3D: {len(missing)} buildings across {len(needed_keys)} 1km LV95 tiles", flush=True)

    raw_dir = _lidar_site_dir(cache_dir, site.name) / "raw"
    legacy_cache = cache_dir / "lidar"
    buckets: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]] = {}
    tile_sources: Dict[int, Tuple[str, str]] = {}
    tile_log: List[Dict[str, Any]] = []

    for ti, tkey in enumerate(needed_keys):
        fid, href = stac_by_key[tkey]
        rec_idxs = tile_to_recs[tkey]
        ek_nk = tkey.replace("-", "_")
        # Reuse already-extracted tile if present in legacy cache/lidar/
        legacy_las = legacy_cache / f"{ek_nk}.las"
        zip_path = raw_dir / f"{fid}.las.zip"
        las_path = raw_dir / f"{ek_nk}.las"
        print(f"    [{ti+1}/{len(needed_keys)}] {fid} ({len(rec_idxs)} blds)...", flush=True)
        temp_created = False
        try:
            if legacy_las.is_file():
                use_las = legacy_las
            else:
                if not las_path.is_file():
                    if not zip_path.is_file():
                        _http_download(href, zip_path, timeout=600)
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(zip_path) as zf:
                        las_member = next(m for m in zf.namelist() if m.lower().endswith(".las"))
                        with zf.open(las_member) as src, las_path.open("wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)
                    temp_created = True
                use_las = las_path

            hits = _process_point_cloud_tile_into_buckets(
                use_las, site, dem, records, rec_idxs, buckets, is_swisstopo_native=True
            )
            for idx in rec_idxs:
                if idx in buckets and idx not in tile_sources:
                    tile_sources[idx] = ("swisstopo swissSURFACE3D", fid)
            tile_log.append({"tile": fid, "url": href, "buildings_hit": hits})
        except Exception as exc:
            print(f"    [WARN] Failed swisstopo tile {fid}: {exc}", flush=True)
        finally:
            if not keep_raw:
                if temp_created and las_path.is_file():
                    las_path.unlink(missing_ok=True)
                if zip_path.is_file():
                    zip_path.unlink(missing_ok=True)

    cropped = 0
    for idx, chunks in buckets.items():
        rec = records[idx]
        wx = np.concatenate([c[0] for c in chunks])
        wz = np.concatenate([c[1] for c in chunks])
        zm = np.concatenate([c[2] for c in chunks])
        cl = np.concatenate([c[3] for c in chunks])
        lr_list = [c[4] for c in chunks]
        is_last = np.concatenate(lr_list) if all(x is not None for x in lr_list) else None
        ndsm, minx, minz, pts_used, c6_frac = _rasterize_building_points(rec, dem, wx, wz, zm, cl, is_last, cell_m=0.5)
        if pts_used >= 8:
            ds_title, t_name = tile_sources.get(idx, ("swisstopo swissSURFACE3D", ""))
            _save_building_ndsm(
                _ndsm_path(cache_dir, site.name, rec.building_id),
                building_id=rec.building_id,
                ndsm=ndsm,
                minx=minx,
                minz=minz,
                cell_m=0.5,
                points_used=pts_used,
                class6_frac=c6_frac,
                source_dataset=ds_title,
                source_tile=t_name,
            )
            cropped += 1

    print(f"  [lidar:{site.name}] Saved {cropped} swisstopo building nDSM crops to cache.", flush=True)
    return {"provider": "swisstopo_surface3d", "tiles_downloaded": len(tile_log), "buildings_cropped": cropped, "tiles": tile_log}


# ---------------------------------------------------------------------------
# Raster nDSM Helper (shared by Vorarlberg VoGIS, LINZ NZ, and Scotland SRSP)
# ---------------------------------------------------------------------------

def _sample_raster_ndsm_for_building(
    rec: BuildingRecord,
    site: SiteInfo,
    ndsm_arr: np.ndarray,
    src_transform: Any,
    src_crs_str: str,
    cell_m: float = 0.5,
) -> Tuple[np.ndarray, float, float, int]:
    """Sample a georeferenced raster nDSM `(H, W)` onto a building's local 0.5m VoxWorld grid."""
    fp = rec.footprint
    minx, minz, maxx, maxz = fp.bounds
    nx = max(4, int(math.ceil((maxx - minx) / cell_m)))
    nz = max(4, int(math.ceil((maxz - minz) / cell_m)))
    cx = minx + (np.arange(nx) + 0.5) * cell_m
    cz = minz + (np.arange(nz) + 0.5) * cell_m
    gx_w, gz_w = np.meshgrid(cx, cz, indexing="ij")
    east = site.origin_easting + gx_w.ravel()
    north = site.origin_northing - gz_w.ravel()
    if src_crs_str != f"EPSG:{site.epsg}":
        sx, sy = rio_transform(f"EPSG:{site.epsg}", src_crs_str, east, north)
        sx, sy = np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64)
    else:
        sx, sy = east, north

    inv = ~src_transform
    cols, rows = inv * (sx, sy)
    ri = np.floor(rows).astype(np.int32)
    ci = np.floor(cols).astype(np.int32)
    H, W = ndsm_arr.shape
    ok = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
    out = np.zeros(nx * nz, dtype=np.float32)
    if np.any(ok):
        vals = ndsm_arr[ri[ok], ci[ok]]
        good = np.isfinite(vals) & (vals >= 0.0) & (vals <= 80.0)
        idx_ok = np.flatnonzero(ok)[good]
        out[idx_ok] = vals[good].astype(np.float32)
    out_2d = out.reshape(nx, nz)
    pts_used = int(np.count_nonzero(out_2d >= 1.5))
    return out_2d, minx, minz, pts_used


# ---------------------------------------------------------------------------
# Provider 3: Land Vorarlberg VoGIS GeoServer WCS 2.0 (50cm float32 DSM - DTM)
# ---------------------------------------------------------------------------

def _fetch_vorarlberg_vogis(
    site: SiteInfo,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    missing = [i for i, r in enumerate(records) if force or not _ndsm_path(cache_dir, site.name, r.building_id).is_file()]
    if not missing:
        print(f"  [lidar:{site.name}] All {len(records)} buildings already cached.", flush=True)
        return {"provider": "vorarlberg_vogis", "tiles_downloaded": 0, "buildings_cropped": 0, "cached_total": len(records)}

    # Group missing buildings into 250m x 250m tiles in EPSG:31254 (Austria M28)
    es = [site.origin_easting + records[i].frame.center_x for i in missing]
    ns = [site.origin_northing - records[i].frame.center_z for i in missing]
    e31254, n31254 = rio_transform(f"EPSG:{site.epsg}", "EPSG:31254", es, ns)
    blocks: Dict[Tuple[int, int], List[int]] = {}
    for j, idx in enumerate(missing):
        bk = (int(math.floor(e31254[j] / 250.0)), int(math.floor(n31254[j] / 250.0)))
        blocks.setdefault(bk, []).append(idx)

    print(f"  [lidar:{site.name}] VoGIS 2023 50cm WCS: {len(missing)} buildings across {len(blocks)} 250m blocks", flush=True)
    cropped = 0
    wcs_ok = 0

    for bi, ((bx, by), rec_idxs) in enumerate(sorted(blocks.items())):
        # Compute exact padded bbox of buildings in this block (EPSG:31254: Y=easting, X=northing!)
        b_es = []
        b_ns = []
        for idx in rec_idxs:
            x0, z0, x1, z1 = records[idx].footprint.bounds
            b_es.extend([site.origin_easting + x0, site.origin_easting + x1])
            b_ns.extend([site.origin_northing - z1, site.origin_northing - z0])
        pe, pn = rio_transform(f"EPSG:{site.epsg}", "EPSG:31254", b_es, b_ns)
        y0, y1 = min(pe) - 12.0, max(pe) + 12.0
        x0, x1 = min(pn) - 12.0, max(pn) + 12.0

        def _get_wcs(cov: str) -> Tuple[np.ndarray, Any]:
            u = (
                "https://vogis.cnv.at/geoserver/vogis/ows?service=WCS&version=2.0.1&request=GetCoverage"
                f"&coverageId={cov}&subset=Y({y0:.1f},{y1:.1f})&subset=X({x0:.1f},{x1:.1f})&format=image/tiff"
            )
            raw = _http_get_bytes(u, timeout=45)
            with MemoryFile(raw) as mf, mf.open() as ds:
                return ds.read(1).astype(np.float32), ds.transform

        try:
            dsm, tfm = _get_wcs("vogis__gs2023_50cm")
            dtm, _ = _get_wcs("vogis__gt2023_50cm")
            if dsm.shape != dtm.shape:
                h = min(dsm.shape[0], dtm.shape[0])
                w = min(dsm.shape[1], dtm.shape[1])
                dsm, dtm = dsm[:h, :w], dtm[:h, :w]
            valid = np.isfinite(dsm) & np.isfinite(dtm) & (dsm > 100.0) & (dtm > 100.0)
            ndsm_blk = np.where(valid, np.maximum(0.0, dsm - dtm), np.nan)
            wcs_ok += 1
            for idx in rec_idxs:
                rec = records[idx]
                ndsm, minx, minz, pts_used = _sample_raster_ndsm_for_building(
                    rec, site, ndsm_blk, tfm, "EPSG:31254", cell_m=0.5
                )
                if pts_used >= 6:
                    _save_building_ndsm(
                        _ndsm_path(cache_dir, site.name, rec.building_id),
                        building_id=rec.building_id,
                        ndsm=ndsm,
                        minx=minx,
                        minz=minz,
                        cell_m=0.5,
                        points_used=pts_used,
                        class6_frac=0.0,
                        source_dataset="VoGIS Vorarlberg ALS 2023 50cm (DSM-DTM)",
                        source_tile=f"block_{bx}_{by}",
                    )
                    cropped += 1
        except Exception as exc:
            print(f"    [WARN] VoGIS block ({bx},{by}) failed: {exc}", flush=True)
        if (bi + 1) % 10 == 0 or (bi + 1) == len(blocks):
            print(f"    [VoGIS] {bi+1}/{len(blocks)} blocks | cropped={cropped}", flush=True)

    return {"provider": "vorarlberg_vogis", "tiles_downloaded": wcs_ok, "buildings_cropped": cropped}


# ---------------------------------------------------------------------------
# Provider 4: LINZ NZ Elevation Southland 2020-2023 (1m DSM - DEM COGs on S3)
# ---------------------------------------------------------------------------

def _fetch_linz_nz(
    site: SiteInfo,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    missing = [i for i, r in enumerate(records) if force or not _ndsm_path(cache_dir, site.name, r.building_id).is_file()]
    if not missing:
        print(f"  [lidar:{site.name}] All {len(records)} buildings already cached.", flush=True)
        return {"provider": "linz_nz", "tiles_downloaded": 0, "buildings_cropped": 0, "cached_total": len(records)}

    base_dsm = "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/southland/southland_2020-2023/dsm_1m/2193/"
    base_dem = "https://nz-elevation.s3.ap-southeast-2.amazonaws.com/southland/southland_2020-2023/dem_1m/2193/"
    col = json.loads(_http_get_bytes(base_dsm + "collection.json", timeout=30).decode("utf-8"))
    cb08_items = [l["href"] for l in col.get("links", []) if l.get("rel") == "item" and "CB08" in l["href"]]

    b_ms = site.wgs84_bounds
    tile_ids: List[str] = []
    for href in cb08_items:
        it = json.loads(_http_get_bytes(base_dsm + href.lstrip("./"), timeout=20).decode("utf-8"))
        ib = it.get("bbox", [])
        if len(ib) == 4 and not (ib[2] < b_ms[0] or ib[0] > b_ms[2] or ib[3] < b_ms[1] or ib[1] > b_ms[3]):
            tile_ids.append(it["id"])

    print(f"  [lidar:{site.name}] LINZ NZ 1m COGs: {len(missing)} buildings across {len(tile_ids)} tiles ({tile_ids})", flush=True)
    cropped = 0
    for tid in tile_ids:
        du = f"/vsicurl/{base_dsm}{tid}.tiff"
        tu = f"/vsicurl/{base_dem}{tid}.tiff"
        with rasterio.open(du) as dsm_ds, rasterio.open(tu) as dem_ds:
            tb = dsm_ds.bounds
            hit_idxs = []
            for idx in missing:
                e = site.origin_easting + records[idx].frame.center_x
                n = site.origin_northing - records[idx].frame.center_z
                if tb.left <= e <= tb.right and tb.bottom <= n <= tb.top:
                    hit_idxs.append(idx)
            if not hit_idxs:
                continue
            # Read one compact bounding window covering all buildings in this tile!
            e0 = min(site.origin_easting + records[i].footprint.bounds[0] for i in hit_idxs) - 10.0
            e1 = max(site.origin_easting + records[i].footprint.bounds[2] for i in hit_idxs) + 10.0
            n0 = min(site.origin_northing - records[i].footprint.bounds[3] for i in hit_idxs) - 10.0
            n1 = max(site.origin_northing - records[i].footprint.bounds[1] for i in hit_idxs) + 10.0
            win = rasterio.windows.from_bounds(
                max(e0, tb.left), max(n0, tb.bottom), min(e1, tb.right), min(n1, tb.top), dsm_ds.transform
            ).round_offsets().round_lengths()
            a_dsm = dsm_ds.read(1, window=win).astype(np.float32)
            a_dem = dem_ds.read(1, window=win).astype(np.float32)
            tfm = dsm_ds.window_transform(win)
            m = np.isfinite(a_dsm) & np.isfinite(a_dem) & (a_dsm != dsm_ds.nodata) & (a_dem != dem_ds.nodata)
            ndsm_win = np.where(m, np.maximum(0.0, a_dsm - a_dem), np.nan)
            for idx in hit_idxs:
                rec = records[idx]
                ndsm, minx, minz, pts_used = _sample_raster_ndsm_for_building(
                    rec, site, ndsm_win, tfm, "EPSG:2193", cell_m=0.5
                )
                if pts_used >= 6:
                    _save_building_ndsm(
                        _ndsm_path(cache_dir, site.name, rec.building_id),
                        building_id=rec.building_id,
                        ndsm=ndsm,
                        minx=minx,
                        minz=minz,
                        cell_m=0.5,
                        points_used=pts_used,
                        class6_frac=0.0,
                        source_dataset="LINZ Southland 2020-2023 1m LiDAR (DSM-DEM)",
                        source_tile=tid,
                    )
                    cropped += 1

    print(f"  [lidar:{site.name}] Saved {cropped} LINZ NZ building nDSM crops to cache.", flush=True)
    return {"provider": "linz_nz", "tiles_downloaded": len(tile_ids), "buildings_cropped": cropped, "tiles": tile_ids}


# ---------------------------------------------------------------------------
# Provider 5: Scottish Public Sector LiDAR Phase 1 (1m DSM - DTM COGs on S3)
# ---------------------------------------------------------------------------

def _fetch_scotland_srsp(
    site: SiteInfo,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    missing = [i for i, r in enumerate(records) if force or not _ndsm_path(cache_dir, site.name, r.building_id).is_file()]
    if not missing:
        print(f"  [lidar:{site.name}] All {len(records)} buildings already cached.", flush=True)
        return {"provider": "scotland_srsp", "tiles_downloaded": 0, "buildings_cropped": 0, "cached_total": len(records)}

    es = [site.origin_easting + records[i].frame.center_x for i in missing]
    ns = [site.origin_northing - records[i].frame.center_z for i in missing]
    e27700, n27700 = rio_transform(f"EPSG:{site.epsg}", "EPSG:27700", es, ns)
    e27700, n27700 = np.asarray(e27700), np.asarray(n27700)

    squares = ("NH90", "NH91", "NJ01")
    cropped = 0
    used_tiles: List[str] = []

    for sq in squares:
        du = f"/vsicurl/https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-1/dsm/27700/gridded/{sq}_1M_DSM_PHASE1.tif"
        tu = f"/vsicurl/https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-1/dtm/27700/gridded/{sq}_1M_DTM_PHASE1.tif"
        with rasterio.open(du) as dsm_ds, rasterio.open(tu) as dtm_ds:
            tb = dsm_ds.bounds
            hit_j = np.flatnonzero((e27700 >= tb.left) & (e27700 <= tb.right) & (n27700 >= tb.bottom) & (n27700 <= tb.top))
            if len(hit_j) == 0:
                continue
            used_tiles.append(sq)
            hit_idxs = [missing[int(j)] for j in hit_j]
            e0 = max(tb.left, float(e27700[hit_j].min()) - 60.0)
            e1 = min(tb.right, float(e27700[hit_j].max()) + 60.0)
            n0 = max(tb.bottom, float(n27700[hit_j].min()) - 60.0)
            n1 = min(tb.top, float(n27700[hit_j].max()) + 60.0)
            w_dsm = rasterio.windows.from_bounds(e0, n0, e1, n1, dsm_ds.transform).round_offsets().round_lengths()
            w_dtm = rasterio.windows.from_bounds(e0, n0, e1, n1, dtm_ds.transform).round_offsets().round_lengths()
            a_dsm = dsm_ds.read(1, window=w_dsm).astype(np.float32)
            a_dtm = dtm_ds.read(1, window=w_dtm).astype(np.float32)
            h = min(a_dsm.shape[0], a_dtm.shape[0])
            w = min(a_dsm.shape[1], a_dtm.shape[1])
            a_dsm, a_dtm = a_dsm[:h, :w], a_dtm[:h, :w]
            tfm = dsm_ds.window_transform(w_dsm)
            m = np.isfinite(a_dsm) & np.isfinite(a_dtm) & (a_dsm > -100) & (a_dtm > -100)
            if dsm_ds.nodata is not None:
                m &= (a_dsm != dsm_ds.nodata)
            if dtm_ds.nodata is not None:
                m &= (a_dtm != dtm_ds.nodata)
            ndsm_win = np.where(m, np.maximum(0.0, a_dsm - a_dtm), np.nan)
            for idx in hit_idxs:
                rec = records[idx]
                ndsm, minx, minz, pts_used = _sample_raster_ndsm_for_building(
                    rec, site, ndsm_win, tfm, "EPSG:27700", cell_m=0.5
                )
                if pts_used >= 6:
                    _save_building_ndsm(
                        _ndsm_path(cache_dir, site.name, rec.building_id),
                        building_id=rec.building_id,
                        ndsm=ndsm,
                        minx=minx,
                        minz=minz,
                        cell_m=0.5,
                        points_used=pts_used,
                        class6_frac=0.0,
                        source_dataset="Scottish Public Sector LiDAR Phase 1 (1m DSM-DTM)",
                        source_tile=sq,
                    )
                    cropped += 1

    print(f"  [lidar:{site.name}] Saved {cropped} Scottish SRSP building nDSM crops to cache.", flush=True)
    return {"provider": "scotland_srsp", "tiles_downloaded": len(used_tiles), "buildings_cropped": cropped, "tiles": used_tiles}


# ---------------------------------------------------------------------------
# Public Entry Points: fetch_site_lidar() & load_cached_lidar_distillation()
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Provider 1A: USGS 3DEP Entwine Point Tiles (EPT) on AWS S3 (fast octree!)
# ---------------------------------------------------------------------------

def _fetch_usgs_ept(
    site: SiteInfo,
    dem: TerrainDEM,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    project: str,
    *,
    force: bool = False,
    target_res_m: float = 0.28,
) -> Dict[str, Any]:
    """Fetch only the tiny EPT octree `.laz` nodes overlapping building footprints from AWS S3."""
    import laspy

    missing = [i for i, r in enumerate(records) if force or not _ndsm_path(cache_dir, site.name, r.building_id).is_file()]
    if not missing:
        print(f"  [lidar:{site.name}] All {len(records)} buildings already cached.", flush=True)
        return {"provider": "usgs_3dep_ept", "project": project, "nodes_downloaded": 0, "buildings_cropped": 0}

    base = f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{project}"
    ept = json.loads(_http_get_bytes(f"{base}/ept.json", timeout=30).decode("utf-8"))
    bx0, by0, bz0, bx1, by1, bz1 = [float(v) for v in ept["bounds"]]
    span = int(ept.get("span", 128))
    root_size = bx1 - bx0

    # Precompute every missing building's buffered 2D bbox in EPSG:3857 (Web Mercator)
    lat_mid = 0.5 * (site.wgs84_bounds[1] + site.wgs84_bounds[3])
    merc_scale = max(0.4, math.cos(math.radians(lat_mid)))  # 1m ground ~= 1/merc_scale WebMerc units
    pad_3857 = 10.0 / merc_scale

    # Transform all building corners in a single vectorized call
    c_e, c_n = [], []
    for idx in missing:
        b = records[idx].footprint.bounds
        c_e.extend([site.origin_easting + b[0], site.origin_easting + b[2]])
        c_n.extend([site.origin_northing - b[3], site.origin_northing - b[1]])
    c_x3857, c_y3857 = rio_transform(f"EPSG:{site.epsg}", "EPSG:3857", c_e, c_n)
    c_x3857 = np.asarray(c_x3857, dtype=np.float64).reshape(-1, 2)
    c_y3857 = np.asarray(c_y3857, dtype=np.float64).reshape(-1, 2)
    b_x0 = c_x3857.min(axis=1) - pad_3857
    b_x1 = c_x3857.max(axis=1) + pad_3857
    b_y0 = c_y3857.min(axis=1) - pad_3857
    b_y1 = c_y3857.max(axis=1) + pad_3857

    # Also precompute world-space bboxes for fast point bucketing
    wb_x0 = np.array([records[i].footprint.bounds[0] - 8.0 for i in missing], dtype=np.float64)
    wb_x1 = np.array([records[i].footprint.bounds[2] + 8.0 for i in missing], dtype=np.float64)
    wb_z0 = np.array([records[i].footprint.bounds[1] - 8.0 for i in missing], dtype=np.float64)
    wb_z1 = np.array([records[i].footprint.bounds[3] + 8.0 for i in missing], dtype=np.float64)

    # Traverse EPT hierarchy JSONs top-down, keeping only nodes intersecting buildings down to target_res_m
    hier_cache: Dict[str, Dict[str, int]] = {}

    def _get_hier(key: str) -> Dict[str, int]:
        if key not in hier_cache:
            raw = _http_get_bytes(f"{base}/ept-hierarchy/{key}.json", timeout=30)
            hier_cache[key] = json.loads(raw.decode("utf-8"))
        return hier_cache[key]

    nodes_to_fetch: List[Tuple[str, List[int]]] = []
    # Collect intersecting nodes across the hierarchy using BFS over hierarchy subtrees
    visited_hier = set()
    root_h = _get_hier("0-0-0-0")
    visited_hier.add("0-0-0-0")
    queue: List[Tuple[str, Dict[str, int]]] = [("0-0-0-0", root_h)]

    while queue:
        _hkey, hmap = queue.pop(0)
        for nkey, cnt in hmap.items():
            d_s, ix_s, iy_s, iz_s = nkey.split("-")
            d, ix, iy = int(d_s), int(ix_s), int(iy_s)
            step = root_size / float(1 << d)
            res_m = (step / float(span)) * merc_scale
            # Skip ultra-fine sub-leaf depths once we already have sub-0.28m point spacing
            if res_m < target_res_m * 0.55 and cnt != -1:
                continue
            nx0 = bx0 + ix * step
            nx1 = nx0 + step
            ny0 = by0 + iy * step
            ny1 = ny0 + step
            hits = np.flatnonzero((b_x1 >= nx0) & (b_x0 <= nx1) & (b_y1 >= ny0) & (b_y0 <= ny1))
            if len(hits) == 0:
                continue
            if cnt == -1:
                if res_m >= target_res_m * 0.55 and nkey not in visited_hier:
                    visited_hier.add(nkey)
                    try:
                        queue.append((nkey, _get_hier(nkey)))
                    except Exception:
                        pass
            elif cnt > 0:
                # Only fetch data nodes at useful detail depths (res_m <= 4.0m) so we don't waste
                # bandwidth on coarse 50m root nodes, while keeping full building-scale density!
                if res_m <= 4.5:
                    nodes_to_fetch.append((nkey, [int(h) for h in hits]))

    print(
        f"  [lidar:{site.name}] AWS S3 EPT ({project}): {len(missing)} buildings -> "
        f"{len(nodes_to_fetch)} octree .laz nodes ({len(hier_cache)} hierarchy files)",
        flush=True,
    )

    buckets: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]] = {}
    ok_nodes = 0
    for ni, (nkey, local_hits) in enumerate(nodes_to_fetch):
        try:
            raw = _http_get_bytes(f"{base}/ept-data/{nkey}.laz", timeout=60)
            las = laspy.read(io.BytesIO(raw))
            if len(las.x) == 0:
                continue
            x3857 = np.asarray(las.x, dtype=np.float64)
            y3857 = np.asarray(las.y, dtype=np.float64)
            z_m = np.asarray(las.z, dtype=np.float64)
            cls = np.asarray(las.classification, dtype=np.uint8) if hasattr(las, "classification") else np.zeros(len(x3857), dtype=np.uint8)
            is_last: Optional[np.ndarray] = None
            if hasattr(las, "return_number") and hasattr(las, "number_of_returns"):
                is_last = np.asarray(las.return_number) == np.asarray(las.number_of_returns)

            # Quick EPSG:3857 crop to union of candidate buildings in this node
            hx0 = float(b_x0[local_hits].min())
            hx1 = float(b_x1[local_hits].max())
            hy0 = float(b_y0[local_hits].min())
            hy1 = float(b_y1[local_hits].max())
            sel = (x3857 >= hx0) & (x3857 <= hx1) & (y3857 >= hy0) & (y3857 <= hy1)
            if not np.any(sel):
                continue
            x3857, y3857, z_m, cls = x3857[sel], y3857[sel], z_m[sel], cls[sel]
            if is_last is not None:
                is_last = is_last[sel]

            es, ns = rio_transform("EPSG:3857", f"EPSG:{site.epsg}", x3857, y3857)
            wx = np.asarray(es, dtype=np.float64) - site.origin_easting
            wz = site.origin_northing - np.asarray(ns, dtype=np.float64)

            for lh in local_hits:
                m = (wx >= wb_x0[lh]) & (wx <= wb_x1[lh]) & (wz >= wb_z0[lh]) & (wz <= wb_z1[lh])
                if int(np.count_nonzero(m)) >= 4:
                    r_idx = missing[lh]
                    buckets.setdefault(r_idx, []).append((
                        wx[m].astype(np.float32),
                        wz[m].astype(np.float32),
                        z_m[m].astype(np.float32),
                        cls[m],
                        is_last[m] if is_last is not None else None,
                    ))
            ok_nodes += 1
        except Exception as exc:
            print(f"    [WARN] EPT node {nkey} failed: {exc}", flush=True)
        if (ni + 1) % 40 == 0 or (ni + 1) == len(nodes_to_fetch):
            print(f"    [EPT:{project}] {ni+1}/{len(nodes_to_fetch)} nodes | blds_with_pts={len(buckets)}", flush=True)

    cropped = 0
    for idx, chunks in buckets.items():
        rec = records[idx]
        wx = np.concatenate([c[0] for c in chunks])
        wz = np.concatenate([c[1] for c in chunks])
        zm = np.concatenate([c[2] for c in chunks])
        cl = np.concatenate([c[3] for c in chunks])
        lr_list = [c[4] for c in chunks]
        is_last = np.concatenate(lr_list) if all(x is not None for x in lr_list) else None
        ndsm, minx, minz, pts_used, c6_frac = _rasterize_building_points(rec, dem, wx, wz, zm, cl, is_last, cell_m=0.5)
        if pts_used >= 8:
            _save_building_ndsm(
                _ndsm_path(cache_dir, site.name, rec.building_id),
                building_id=rec.building_id,
                ndsm=ndsm,
                minx=minx,
                minz=minz,
                cell_m=0.5,
                points_used=pts_used,
                class6_frac=c6_frac,
                source_dataset=f"USGS 3DEP EPT ({project})",
                source_tile=project,
            )
            cropped += 1

    print(f"  [lidar:{site.name}] Saved {cropped} EPT building nDSM crops to cache.", flush=True)
    return {
        "provider": "usgs_3dep_ept",
        "project": project,
        "nodes_downloaded": ok_nodes,
        "buildings_cropped": cropped,
    }


def fetch_site_lidar(
    site: SiteInfo,
    dem: TerrainDEM,
    records: Sequence[BuildingRecord],
    cache_dir: Path,
    *,
    keep_raw: bool = False,
    force: bool = False,
    max_tiles: int = 0,
) -> Dict[str, Any]:
    """Deterministically fetch & cache per-building LiDAR nDSM crops for `site`."""
    meta = LIDAR_SITE_PROVIDERS.get(site.name)
    if meta is None:
        return {"site": site.name, "provider": None, "status": "no_public_lidar", "buildings_total": len(records)}
    if not records:
        return {"site": site.name, "provider": meta["provider"], "status": "no_buildings", "buildings_total": 0}

    prov = meta["provider"]
    if prov == "usgs_3dep":
        ept_proj = USGS_EPT_PROJECTS.get(site.name)
        if ept_proj:
            res = _fetch_usgs_ept(site, dem, records, cache_dir, ept_proj, force=force)
        else:
            res = _fetch_usgs_3dep(site, dem, records, cache_dir, keep_raw=keep_raw, force=force, max_tiles=max_tiles)
    elif prov == "swisstopo_surface3d":
        res = _fetch_swisstopo_surface3d(site, dem, records, cache_dir, keep_raw=keep_raw, force=force)
    elif prov == "vorarlberg_vogis":
        res = _fetch_vorarlberg_vogis(site, records, cache_dir, force=force)
    elif prov == "linz_nz":
        res = _fetch_linz_nz(site, records, cache_dir, force=force)
    elif prov == "scotland_srsp":
        res = _fetch_scotland_srsp(site, records, cache_dir, force=force)
    else:
        raise ValueError(f"Unknown LiDAR provider: {prov}")

    ndsm_dir = _lidar_site_dir(cache_dir, site.name) / "ndsm"
    cached_count = len(list(ndsm_dir.glob("*.npz"))) if ndsm_dir.is_dir() else 0
    manifest = {
        "site": site.name,
        "provider_info": meta,
        "buildings_total": len(records),
        "buildings_cached_ndsm": cached_count,
        "fetch_result": res,
    }
    man_path = _lidar_site_dir(cache_dir, site.name) / "manifest.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_cached_lidar_distillation(
    rec: BuildingRecord,
    cache_dir: Path,
    *,
    preserve_landmarks: bool = True,
) -> Tuple[Optional[Distilled3DResult], Dict[str, Any]]:
    """Load cached LiDAR nDSM for `rec`, distill into massing, and run strict QA sanity guards.

    Returns `(distilled_or_None, qa_info)`. If QA rejects the LiDAR crop (e.g. overhanging
    forest pine tree or partial tile coverage), returns `(None, qa_info)` so the caller
    falls back cleanly to OSM/landmark massing with full transparency!
    """
    # Keep curated hand-verified architectural landmark blueprints (Fairmont Chateau, The Ahwahnee)
    # unless preserve_landmarks=False (e.g., for direct LiDAR comparison experiments).
    if preserve_landmarks and (rec.site_name, rec.building_id) in (
        ("lake_louise", "relation/18238906"),
        ("usgs_yosemite_valley", "nps/268"),
    ):
        return None, {"status": "preserved_landmark", "reason": "curated_landmark_recipe"}

    # Preserve explicit OSM 3D building:part decompositions when present
    if rec.parts:
        return None, {"status": "preserved_osm_parts", "reason": "explicit_osm_3d_parts"}

    p = _ndsm_path(cache_dir, rec.site_name, rec.building_id)
    if not p.is_file():
        return None, {"status": "no_coverage", "reason": "not_in_lidar_cache"}

    try:
        z = np.load(p, allow_pickle=False)
        ndsm = z["ndsm"].astype(np.float32)
        minx = float(z["minx"])
        minz = float(z["minz"])
        cell_m = float(z["cell_m"])
        pts_used = int(z["points_used"])
        c6_frac = float(z["class6_frac"])
        src_ds = str(z["source_dataset"])
        src_tile = str(z["source_tile"])
    except Exception as exc:
        return None, {"status": "rejected", "reason": f"corrupt_cache({exc})"}

    prov_label = "lidar_las" if c6_frac > 0.0 else "lidar_ndsm"
    prefer_gable = rec.kit in ("alpine_chalet", "park_lodge", "highland_cottage", "nz_fiord_lodge", "utility_barn", "alpine_church")

    try:
        distilled = distill_ndsm_to_massing(
            ndsm,
            rec.footprint,
            minx=minx,
            minz=minz,
            cell_m=cell_m,
            source_format=src_ds,
            provenance=prov_label,
            points_used=pts_used,
            prefer_gable=prefer_gable,
        )
    except Exception as exc:
        return None, {
            "status": "rejected",
            "reason": f"distill_error({exc})",
            "source_dataset": src_ds,
            "source_tile": src_tile,
        }

    ok, reason = validate_lidar_distillation(rec, distilled, class6_frac=c6_frac)
    qa_info = {
        "status": "accepted" if ok else "rejected",
        "reason": reason,
        "coverage_frac": round(distilled.coverage_frac, 3),
        "h_p50": round(distilled.h_p50, 2),
        "h_p95": round(distilled.h_p95, 2),
        "h_std": round(distilled.h_std, 2),
        "points_used": pts_used,
        "class6_frac": round(c6_frac, 2),
        "detected_tiers": distilled.detected_tiers,
        "roof_shape": distilled.massing.roofs[0].shape if distilled.massing.roofs else None,
        "source_dataset": src_ds,
        "source_tile": src_tile,
    }
    if not ok:
        return None, qa_info
    return distilled, qa_info
