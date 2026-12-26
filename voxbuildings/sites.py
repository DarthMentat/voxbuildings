"""Registry of all 15 VoxWorld Earth sites, DEM reader (VOXDEM01), and CRS transforms."""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import transform, transform_bounds

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_voxworld_root(explicit: Path | str | None = None) -> Path:
    """Locate the `voxworld` repository containing `data/generated/*.dem`.

    Resolution order:
      1. Explicit `voxworld_root` argument (or CLI `--voxworld-root`)
      2. `VOXWORLD_ROOT` environment variable
      3. Sibling `../voxworld` directory next to `voxbuildings`
      4. `~/git/voxworld`
    """
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("VOXWORLD_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    sibling = REPO_ROOT.parent / "voxworld"
    if (sibling / "data/generated").is_dir():
        return sibling
    return (Path.home() / "git" / "voxworld").resolve()


DEFAULT_VOXWORLD_ROOT = resolve_voxworld_root()

# Matches extract_world_sites.CROPS and bake_gis_buildings.EARTH_SITES + usgs_yosemite_valley.
WORLD_CROP_SPANS = {
    "lake_louise": 5000,
    "st_lucia_pitons": 4000,
    "cairngorms": 5100,
    "vorarlberg": 5000,
    "fiordland": 6000,
    "seychelles": 4000,
}

EARTH_SITES: tuple[str, ...] = (
    "usgs_yosemite_valley",
    "usgs_yellowstone_gorge",
    "usgs_crater_lake_wizard",
    "usgs_crater_lake_caldera",
    "usgs_mount_st_helens",
    "swiss_lauterbrunnen",
    "linz_milford_sound",
    "usgs_zion_canyon",
    "usgs_bryce_amphitheater",
    "lake_louise",
    "st_lucia_pitons",
    "cairngorms",
    "vorarlberg",
    "fiordland",
    "seychelles",
)

# Focused village / landmark areas (lon_min, lat_min, lon_max, lat_max) for fast showcase fetches
# when full 10km×10km OSM tiling would pull thousands of rural tiles.
SITE_FOCUS_BBOXES: dict[str, tuple[float, float, float, float]] = {
    "swiss_lauterbrunnen": (7.901, 46.588, 7.915, 46.598),     # Lauterbrunnen village & church
    "lake_louise": (-116.224, 51.412, -116.208, 51.422),      # Fairmont Chateau Lake Louise & boathouse
    "usgs_yosemite_valley": (-119.596, 37.742, -119.570, 37.754),  # Yosemite Village & Ahwahnee
    "usgs_zion_canyon": (-112.968, 37.245, -112.948, 37.260), # Zion Lodge & canyon floor
    "usgs_bryce_amphitheater": (-112.178, 37.618, -112.156, 37.634),  # Bryce Canyon Lodge & cabins
    "usgs_yellowstone_gorge": (-110.505, 44.715, -110.485, 44.745),   # Canyon Village area
    "usgs_crater_lake_caldera": (-122.156, 42.905, -122.134, 42.918), # Rim Village & Crater Lake Lodge
    "usgs_crater_lake_wizard": (-122.156, 42.909, -122.134, 42.918),
    "usgs_mount_st_helens": (-122.220, 46.265, -122.185, 46.288),     # Johnston Ridge area
    "linz_milford_sound": (167.915, -44.682, 167.938, -44.666),       # Milford Sound village/terminal
    "st_lucia_pitons": (-61.072, 13.845, -61.050, 13.862),    # Soufrière town & Pitons coast
    "cairngorms": (-3.695, 57.162, -3.660, 57.180),           # Glenmore / Loch Morlich
    "vorarlberg": (9.740, 47.048, 9.770, 47.068),             # Douglasshütte / Lünersee
    "fiordland": (167.145, -45.468, 167.175, -45.448),        # Deep Cove hostel & power station
    "seychelles": (55.822, -4.365, 55.840, -4.346),           # La Passe / La Digue village
}


def site_region_profile(site_name: str) -> str:
    s = site_name.lower()
    if any(k in s for k in ("lauterbrunnen", "vorarlberg")):
        return "alpine_euro"
    if any(k in s for k in ("zion", "bryce")):
        return "us_southwest"
    if any(k in s for k in ("yosemite", "yellowstone", "crater_lake", "mount_st_helens")):
        return "us_park"
    if "lake_louise" in s:
        return "rockies_canada"
    if "cairngorms" in s:
        return "scotland"
    if any(k in s for k in ("milford", "fiordland")):
        return "nz_fiord"
    if any(k in s for k in ("st_lucia", "seychelles")):
        return "tropical"
    return "generic"


def site_bld_filename(site_name: str) -> str:
    """Exact .bld filename auto-loaded by native_vk/vk_world_gpu.cpp."""
    if site_name == "usgs_yosemite_valley":
        return "yosemite_village.bld"
    return f"{site_name}.bld"


class TerrainDEM:
    """Memory-mapped VOXDEM01 reader with bilinear height sampling in VoxWorld coordinates."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as dem:
            hdr = dem.read(40)
            if len(hdr) < 40:
                raise ValueError(f"Truncated VOXDEM01 header: {path}")
            magic, w, h, self.x, self.z, sx, sz, self.base, self.scale = struct.unpack(
                "<8sIIffffff", hdr
            )
        if magic != b"VOXDEM01" or min(w, h) < 2 or min(sx, sz) <= 0:
            raise ValueError(f"Invalid VOXDEM01 DEM: {path}")
        self.width = int(w)
        self.height = int(h)
        self.sx = float(sx)
        self.sz = float(sz)
        self.samples = np.memmap(path, dtype="<f4", mode="r", offset=40, shape=(self.height, self.width))
        self.dx = self.sx / (self.width - 1)
        self.dz = self.sz / (self.height - 1)
        self.bounds = (self.x, self.z, self.x + self.sx, self.z + self.sz)

    def sample(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        u = (xa - self.x) / self.dx
        v = (za - self.z) / self.dz
        h, w = self.samples.shape
        u = np.clip(u, 0.0, w - 1.000001)
        v = np.clip(v, 0.0, h - 1.000001)
        ix = np.minimum(u.astype(np.int64), w - 2)
        iz = np.minimum(v.astype(np.int64), h - 2)
        a = u - ix
        b = v - iz
        val = (
            (self.samples[iz, ix] * (1.0 - a) + self.samples[iz, ix + 1] * a) * (1.0 - b)
            + (self.samples[iz + 1, ix] * (1.0 - a) + self.samples[iz + 1, ix + 1] * a) * b
        )
        return self.base + self.scale * val

    def contains_xy(self, x: float, z: float, margin: float = 0.0) -> bool:
        x0, z0, x1, z1 = self.bounds
        return (x0 + margin) <= x <= (x1 - margin) and (z0 + margin) <= z <= (z1 - margin)

    sample_world_xz = sample


class FlatDEM:
    """Flat constant-elevation DEM fallback for standalone builds without a terrain file."""

    def __init__(
        self,
        elevation: float = 0.0,
        bounds: tuple[float, float, float, float] = (-1e6, -1e6, 1e6, 1e6),
    ):
        self.elevation = float(elevation)
        self.bounds = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        self.base = self.elevation
        self.scale = 1.0

    def sample(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        bshape = np.broadcast_shapes(xa.shape, za.shape)
        if bshape == ():
            return np.float64(self.elevation)
        return np.full(bshape, self.elevation, dtype=np.float64)

    def contains_xy(self, x: float, z: float, margin: float = 0.0) -> bool:
        x0, z0, x1, z1 = self.bounds
        return (x0 + margin) <= x <= (x1 - margin) and (z0 + margin) <= z <= (z1 - margin)

    sample_world_xz = sample


class GeoTiffDEM:
    """Standard GeoTIFF elevation raster reader projected into a site's local metric world frame."""

    def __init__(
        self,
        path: Path,
        *,
        site_epsg: int,
        origin_easting: float,
        origin_northing: float,
        world_bounds: tuple[float, float, float, float] | None = None,
        default_elevation: float = 0.0,
    ):
        self.path = Path(path)
        self.site_epsg = int(site_epsg)
        self.origin_easting = float(origin_easting)
        self.origin_northing = float(origin_northing)
        self.default_elevation = float(default_elevation)
        self._ds = rasterio.open(self.path)
        self._band = self._ds.read(1).astype(np.float64)
        self._nodata = self._ds.nodata
        self._crs = self._ds.crs
        self._inv_transform = ~self._ds.transform
        self.base = 0.0
        self.scale = 1.0
        if world_bounds is not None:
            self.bounds = world_bounds
        else:
            b = self._ds.bounds
            if self._crs is not None and self._crs.to_epsg() != self.site_epsg:
                e0, n0, e1, n1 = transform_bounds(self._crs, f"EPSG:{self.site_epsg}", b.left, b.bottom, b.right, b.top)
            else:
                e0, n0, e1, n1 = b.left, b.bottom, b.right, b.top
            self.bounds = (e0 - self.origin_easting, self.origin_northing - n1, e1 - self.origin_easting, self.origin_northing - n0)

    def sample(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        bshape = np.broadcast_shapes(xa.shape, za.shape)
        xf = np.broadcast_to(xa, bshape).ravel()
        zf = np.broadcast_to(za, bshape).ravel()
        east = self.origin_easting + xf
        north = self.origin_northing - zf
        if self._crs is not None and self._crs.to_epsg() != self.site_epsg:
            rx, ry = transform(f"EPSG:{self.site_epsg}", self._crs, east.tolist(), north.tolist())
            rx_a = np.asarray(rx, dtype=np.float64)
            ry_a = np.asarray(ry, dtype=np.float64)
        else:
            rx_a, ry_a = east, north

        # Convert raster CRS coords -> continuous pixel coords (col, row) for bilinear sampling
        col, row = self._inv_transform * (rx_a, ry_a)
        col = np.asarray(col, dtype=np.float64) - 0.5
        row = np.asarray(row, dtype=np.float64) - 0.5
        h, w = self._band.shape
        col = np.clip(col, 0.0, max(0.0, w - 1.000001))
        row = np.clip(row, 0.0, max(0.0, h - 1.000001))
        ix = np.minimum(col.astype(np.int64), max(0, w - 2))
        iz = np.minimum(row.astype(np.int64), max(0, h - 2))
        a = col - ix
        b = row - iz
        if w == 1 or h == 1:
            val = self._band[np.clip(iz, 0, h - 1), np.clip(ix, 0, w - 1)]
        else:
            v00 = self._band[iz, ix]
            v01 = self._band[iz, ix + 1]
            v10 = self._band[iz + 1, ix]
            v11 = self._band[iz + 1, ix + 1]
            val = (v00 * (1.0 - a) + v01 * a) * (1.0 - b) + (v10 * (1.0 - a) + v11 * a) * b

        if self._nodata is not None:
            bad = (~np.isfinite(val)) | np.isclose(val, self._nodata)
        else:
            bad = ~np.isfinite(val)
        if np.any(bad):
            val = np.where(bad, self.default_elevation, val)
        if bshape == ():
            return np.float64(val[0])
        return val.reshape(bshape)

    def contains_xy(self, x: float, z: float, margin: float = 0.0) -> bool:
        x0, z0, x1, z1 = self.bounds
        return (x0 + margin) <= x <= (x1 - margin) and (z0 + margin) <= z <= (z1 - margin)

    sample_world_xz = sample


def utm_epsg_for_lonlat(lon: float, lat: float) -> int:
    """Return the standard WGS84 UTM EPSG code (326xx north / 327xx south) for `(lon, lat)`."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 if lat >= 0.0 else 32700) + zone


def infer_region_profile(lon: float, lat: float) -> str:
    """Best-effort architectural region profile from WGS84 `(lon, lat)` for standalone sites."""
    if 5.5 <= lon <= 16.5 and 45.2 <= lat <= 48.2:
        return "alpine_euro"
    if -7.5 <= lon <= -1.0 and 55.0 <= lat <= 59.5:
        return "scotland"
    if 165.0 <= lon <= 179.0 and -47.5 <= lat <= -34.0:
        return "nz_fiord"
    if -115.0 <= lon <= -103.0 and 31.0 <= lat <= 39.5:
        return "us_southwest"
    if -120.0 <= lon <= -113.0 and 49.0 <= lat <= 54.5:
        return "rockies_canada"
    if -23.5 <= lat <= 23.5:
        return "tropical"
    return "generic"


@dataclass(frozen=True)
class SiteInfo:
    name: str
    region: str
    epsg: int
    origin_easting: float
    origin_northing: float
    dem_path: Path | None
    manifest_path: Path | None
    mat_path: Path | None
    world_bounds: tuple[float, float, float, float]      # (x0, z0, x1, z1) meters
    projected_bounds: tuple[float, float, float, float]  # (e0, n0, e1, n1) CRS meters
    wgs84_bounds: tuple[float, float, float, float]      # (lon0, lat0, lon1, lat1)
    focus_wgs84: tuple[float, float, float, float] | None

    def wgs84_to_world(self, lons: list[float] | np.ndarray, lats: list[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        east, north = transform("EPSG:4326", f"EPSG:{self.epsg}", lons, lats)
        wx = np.asarray(east, dtype=np.float64) - self.origin_easting
        wz = self.origin_northing - np.asarray(north, dtype=np.float64)
        return wx, wz

    def projected_to_world(self, east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        wx = np.asarray(east, dtype=np.float64) - self.origin_easting
        wz = self.origin_northing - np.asarray(north, dtype=np.float64)
        return wx, wz

    def open_terrain(self) -> TerrainDEM | GeoTiffDEM | FlatDEM:
        if self.dem_path is None:
            return FlatDEM(0.0, bounds=self.world_bounds)
        suf = self.dem_path.suffix.lower()
        if suf in (".tif", ".tiff", ".geotiff", ".vrt"):
            return GeoTiffDEM(
                self.dem_path,
                site_epsg=self.epsg,
                origin_easting=self.origin_easting,
                origin_northing=self.origin_northing,
                world_bounds=self.world_bounds,
            )
        return TerrainDEM(self.dem_path)

    load_dem = open_terrain

    @property
    def bld_filename(self) -> str:
        return site_bld_filename(self.name)


def create_standalone_site(
    *,
    name: str | None = None,
    bbox_wgs84: tuple[float, float, float, float] | None = None,
    lat: float | None = None,
    lon: float | None = None,
    radius_m: float = 250.0,
    region: str = "auto",
    dem_path: Path | str | None = None,
    epsg: int | None = None,
) -> SiteInfo:
    """Create a standalone `SiteInfo` for ANY location on Earth without requiring `voxworld`.

    Supply either `bbox_wgs84=(lon_min, lat_min, lon_max, lat_max)` OR `(lat, lon, radius_m)`.
    """
    if bbox_wgs84 is not None:
        lon0, lat0, lon1, lat1 = (float(v) for v in bbox_wgs84)
        if lon0 >= lon1 or lat0 >= lat1:
            raise ValueError(f"Invalid bbox {bbox_wgs84}: expected (lon_min, lat_min, lon_max, lat_max)")
        c_lon = 0.5 * (lon0 + lon1)
        c_lat = 0.5 * (lat0 + lat1)
        site_epsg = int(epsg) if epsg is not None else utm_epsg_for_lonlat(c_lon, c_lat)
        e0, n0, e1, n1 = transform_bounds("EPSG:4326", f"EPSG:{site_epsg}", lon0, lat0, lon1, lat1)
        origin_e = 0.5 * (e0 + e1)
        origin_n = 0.5 * (n0 + n1)
        wgs84 = (lon0, lat0, lon1, lat1)
    elif lat is not None and lon is not None:
        c_lat, c_lon = float(lat), float(lon)
        r = max(10.0, float(radius_m))
        site_epsg = int(epsg) if epsg is not None else utm_epsg_for_lonlat(c_lon, c_lat)
        east_arr, north_arr = transform("EPSG:4326", f"EPSG:{site_epsg}", [c_lon], [c_lat])
        origin_e = float(east_arr[0])
        origin_n = float(north_arr[0])
        e0, n0, e1, n1 = origin_e - r, origin_n - r, origin_e + r, origin_n + r
        wgs84 = tuple(float(v) for v in transform_bounds(f"EPSG:{site_epsg}", "EPSG:4326", e0, n0, e1, n1))
    else:
        raise ValueError("Specify either bbox_wgs84=(lon0, lat0, lon1, lat1) or both lat and lon.")

    x0, z0 = e0 - origin_e, origin_n - n1
    x1, z1 = e1 - origin_e, origin_n - n0
    resolved_region = infer_region_profile(c_lon, c_lat) if (not region or region == "auto") else region
    resolved_name = name.strip() if name else f"area_{c_lat:+.4f}_{c_lon:+.4f}".replace("+", "N").replace("-", "S").replace(".", "p")
    # Keep site folder names filesystem-safe
    safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in resolved_name).strip("_") or "standalone"
    resolved_dem = Path(dem_path).expanduser().resolve() if dem_path is not None else None
    if resolved_dem is not None and not resolved_dem.is_file():
        raise FileNotFoundError(f"DEM file not found: {resolved_dem}")

    return SiteInfo(
        name=safe_name,
        region=resolved_region,
        epsg=site_epsg,
        origin_easting=origin_e,
        origin_northing=origin_n,
        dem_path=resolved_dem,
        manifest_path=None,
        mat_path=None,
        world_bounds=(float(x0), float(z0), float(x1), float(z1)),
        projected_bounds=(float(e0), float(n0), float(e1), float(n1)),
        wgs84_bounds=wgs84,
        focus_wgs84=wgs84,
    )


def list_all_sites(voxworld_root: Path | str | None = None) -> list[SiteInfo]:
    root = resolve_voxworld_root(voxworld_root)
    return [load_site(name, voxworld_root=root) for name in EARTH_SITES]


def load_site(site_name: str, voxworld_root: Path | str | None = None) -> SiteInfo:
    if site_name not in EARTH_SITES:
        raise ValueError(f"Unknown site {site_name!r}; expected one of: {', '.join(EARTH_SITES)}")
    root = resolve_voxworld_root(voxworld_root)
    gen = root / "data/generated"
    meta_path = gen / f"{site_name}.dem.manifest.json"
    if not meta_path.is_file():
        meta_path = root / f"godot/project/assets/dem/{site_name}.veg.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing manifest for {site_name}: {meta_path}\n"
            f"Looked in voxworld root {root}. Set VOXWORLD_ROOT or pass --voxworld-root /path/to/voxworld."
        )
    dem_path = gen / f"{site_name}_far.dem"
    if not dem_path.is_file():
        raise FileNotFoundError(
            f"Missing far DEM for {site_name}: {dem_path}\n"
            f"Looked in voxworld root {root}. Set VOXWORLD_ROOT or pass --voxworld-root /path/to/voxworld."
        )

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    origin = meta.get("world_zero_projected_sample_center") or meta["world_zero_utm_sample_center"]
    origin_e, origin_n = float(origin[0]), float(origin[1])
    epsg = int(str(meta["crs"]).split(":")[-1])

    terrain = TerrainDEM(dem_path)
    x0, z0, x1, z1 = terrain.bounds
    proj_bounds = (origin_e + x0, origin_n - z1, origin_e + x1, origin_n - z0)
    wgs84 = tuple(float(v) for v in transform_bounds(f"EPSG:{epsg}", "EPSG:4326", *proj_bounds))
    mat_candidate = gen / f"{site_name}.mat"

    focus = SITE_FOCUS_BBOXES.get(site_name)
    if focus is not None:
        # Clamp focus bbox to the actual DEM extent so every fetched building lands on valid terrain.
        focus = (
            max(focus[0], wgs84[0]),
            max(focus[1], wgs84[1]),
            min(focus[2], wgs84[2]),
            min(focus[3], wgs84[3]),
        )
        if focus[0] >= focus[2] or focus[1] >= focus[3]:
            focus = wgs84

    return SiteInfo(
        name=site_name,
        region=site_region_profile(site_name),
        epsg=epsg,
        origin_easting=origin_e,
        origin_northing=origin_n,
        dem_path=dem_path,
        manifest_path=meta_path,
        mat_path=mat_candidate if mat_candidate.is_file() else None,
        world_bounds=(x0, z0, x1, z1),
        projected_bounds=proj_bounds,
        wgs84_bounds=wgs84,
        focus_wgs84=focus,
    )
