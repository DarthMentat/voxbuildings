"""Multi-source real-world GIS data acquisition & caching:
  - OpenStreetMap v0.6 tiled map API (buildings, building:parts, multipolygons, roads, entrances)
  - NPS YOSE_Buildings ArcGIS FeatureServer (authoritative Yosemite footprints & types)
  - Optional VOXMAT01 aerial albedo roof-color sampling
  - Optional Overture Maps GeoJSON enrichment hook
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely import contains_xy, make_valid
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import polygonize, unary_union

from voxbuildings.sites import SiteInfo

USER_AGENT = "VoxBuildings/0.1 (https://github.com/DarthMentat/voxbuildings)"
OSM_V06_URL = "https://api.openstreetmap.org/api/0.6/map.json"
NPS_YOSE_URL = (
    "https://services1.arcgis.com/fBc8EJBxQRMcHlei/arcgis/rest/services/"
    "YOSE_Buildings/FeatureServer/1/query"
)
NPS_YOSE_WHERE = "ISEXTANT = 'True' AND BLDGSTATUS = 'Existing'"


@dataclass
class RawBuildingFeature:
    source_id: str
    source: str                      # "osm", "nps", "overture"
    kind: str                        # OSM building=* or NPS BLDGTYPE
    geometry: Polygon                # World coordinates (x east, z south), meters
    tags: dict[str, Any] = field(default_factory=dict)
    is_part: bool = False
    parent_hint: str | None = None


@dataclass
class SourceBundle:
    site: SiteInfo
    buildings: list[RawBuildingFeature]
    parts: list[RawBuildingFeature]
    roads: list[LineString]
    entrances: list[Point]
    provenance: dict[str, Any]
    aerial_map: Any | None = None


class AerialAlbedoSampler:
    """Read-only VOXMAT01 linear RGB roof sampler (compatible with voxworld .mat files)."""

    def __init__(self, path: Path):
        import struct
        with path.open("rb") as f:
            hdr = f.read(40)
        magic, w, h, ox, oz, sx, sz, flags, _ = struct.unpack("<8sIIffffII", hdr)
        if magic != b"VOXMAT01" or min(w, h) < 2 or min(sx, sz) <= 0:
            raise ValueError(f"Invalid VOXMAT01: {path}")
        self.path = path
        self.width, self.height = int(w), int(h)
        self.ox, self.oz, self.sx, self.sz = float(ox), float(oz), float(sx), float(sz)
        self.dx = self.sx / (self.width - 1)
        self.dz = self.sz / (self.height - 1)
        self.pitch = max(self.dx, self.dz)
        self.rgba = np.memmap(path, dtype=np.uint8, mode="r", offset=40, shape=(self.height, self.width, 4))

    @classmethod
    def try_open(cls, path: Path | None) -> AerialAlbedoSampler | None:
        if path is None or not path.is_file():
            return None
        try:
            return cls(path)
        except (OSError, ValueError):
            return None

    def sample_roof_srgb(self, poly: Polygon) -> tuple[int, int, int] | None:
        if self.pitch > 2.5 and poly.area < (3.5 * self.pitch) ** 2:
            return None
        inset = min(1.5, max(0.4, 0.65 * self.pitch))
        sp = poly.buffer(-inset)
        if sp.is_empty or sp.area < 0.5:
            sp = poly
        x0, z0, x1, z1 = sp.bounds
        step = max(0.5, min(self.pitch, 1.0))
        xs = np.arange(x0 + 0.5 * step, x1, step)
        zs = np.arange(z0 + 0.5 * step, z1, step)
        if xs.size == 0 or zs.size == 0:
            pt = sp.representative_point()
            xs, zs = np.array([pt.x]), np.array([pt.y])
        else:
            gx, gz = np.meshgrid(xs, zs)
            mask = contains_xy(sp, gx, gz)
            if not np.any(mask):
                pt = sp.representative_point()
                xs, zs = np.array([pt.x]), np.array([pt.y])
            else:
                xs, zs = gx[mask], gz[mask]
        u = np.rint((xs - self.ox) / self.dx).astype(np.int64)
        v = np.rint((zs - self.oz) / self.dz).astype(np.int64)
        valid = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        if not np.any(valid):
            return None
        rgb = self.rgba[v[valid], u[valid], :3].astype(np.float32) / 255.0
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        foliage = (g > r * 1.18) & (g > b * 1.32) & (lum < 0.16)
        if foliage.mean() > 0.70:
            return None
        keep = ~foliage
        sunlit = keep & (lum >= 0.03)
        if np.any(sunlit):
            keep = sunlit
        rgb_k = rgb[keep]
        lum_k = lum[keep]
        if rgb_k.shape[0] >= 4:
            lo, hi = float(np.percentile(lum_k, 45)), float(np.percentile(lum_k, 88))
            band = (lum_k >= lo) & (lum_k <= max(hi, lo + 1e-4))
            if np.any(band):
                rgb_k = rgb_k[band]
        med = np.median(rgb_k, axis=0)
        # Convert linear [0..1] -> sRGB [0..255]
        srgb = tuple(
            int(round(max(0.0, min(1.0, (12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055))) * 255.0))
            for c in med
        )
        return srgb


def _http_get_cached(
    url: str,
    cache_file: Path,
    *,
    offline: bool,
    timeout: int = 45,
    reraise_http_400: bool = False,
) -> bytes:
    if cache_file.is_file():
        return cache_file.read_bytes()
    if offline:
        raise FileNotFoundError(f"Offline cache miss: {cache_file}")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(cache_file)
            time.sleep(0.25)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and reraise_http_400:
                raise
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP fetch failed after retries ({url}): {last_err}") from last_err


def _tile_bbox(bbox: tuple[float, float, float, float], tile_deg: float) -> list[tuple[float, float, float, float]]:
    w, s, e, n = bbox
    nx = max(1, math.ceil((e - w) / tile_deg))
    ny = max(1, math.ceil((n - s) / tile_deg))
    dx = (e - w) / nx
    dy = (n - s) / ny
    out = []
    for iy in range(ny):
        for ix in range(nx):
            out.append((w + ix * dx, s + iy * dy, w + (ix + 1) * dx, s + (iy + 1) * dy))
    return out


def fetch_osm_elements(
    site: SiteInfo,
    bbox_wgs84: tuple[float, float, float, float],
    cache_dir: Path,
    *,
    offline: bool = False,
    tile_deg: float = 0.045,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch tiled OSM v0.6 JSON covering bbox_wgs84 with disk caching, deduplication,
    and automatic quadtree subdivision if a dense tile exceeds OSM's 50k-node limit."""
    queue: list[tuple[tuple[float, float, float, float], int]] = [
        (t, 0) for t in _tile_bbox(bbox_wgs84, tile_deg)
    ]
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    tile_hashes: list[str] = []
    fetched_tiles = 0

    while queue:
        (tw, ts, te, tn), depth = queue.pop(0)
        bbox_str = f"{tw:.6f},{ts:.6f},{te:.6f},{tn:.6f}"
        key = hashlib.sha256(f"osm_v06:{bbox_str}".encode()).hexdigest()[:16]
        cache_file = cache_dir / site.name / f"osm_{key}.json"
        url = f"{OSM_V06_URL}?bbox={bbox_str}"
        try:
            raw = _http_get_cached(
                url, cache_file, offline=offline, reraise_http_400=(depth < 3)
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and depth < 3:
                mx, my = 0.5 * (tw + te), 0.5 * (ts + tn)
                queue[:0] = [
                    ((tw, ts, mx, my), depth + 1),
                    ((mx, ts, te, my), depth + 1),
                    ((tw, my, mx, tn), depth + 1),
                    ((mx, my, te, tn), depth + 1),
                ]
                continue
            raise
        fetched_tiles += 1
        tile_hashes.append(hashlib.sha256(raw).hexdigest()[:12])
        payload = json.loads(raw)
        for el in payload.get("elements", []):
            seen[(el["type"], int(el["id"]))] = el

    return list(seen.values()), {
        "provider": "osm_v06",
        "url": OSM_V06_URL,
        "bbox_wgs84": [round(v, 6) for v in bbox_wgs84],
        "tile_count": fetched_tiles,
        "element_count": len(seen),
        "tile_sha256_prefixes": tile_hashes,
        "credit": "OpenStreetMap contributors (ODbL 1.0)",
    }


def _iter_polygons(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    g = make_valid(geom)
    if g.geom_type == "Polygon":
        return [g] if g.area >= 3.0 else []
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        out = []
        for sub in g.geoms:
            out.extend(_iter_polygons(sub))
        return out
    return []


def parse_osm_elements(
    elements: list[dict[str, Any]],
    site: SiteInfo,
) -> tuple[list[RawBuildingFeature], list[RawBuildingFeature], list[LineString], list[Point]]:
    """Extract buildings, building:parts, roads, and entrance nodes in VoxWorld coordinates."""
    nodes = {int(e["id"]): (float(e["lon"]), float(e["lat"])) for e in elements if e["type"] == "node"}
    ways = {int(e["id"]): e for e in elements if e["type"] == "way"}
    relations = {int(e["id"]): e for e in elements if e["type"] == "relation"}

    # Batch-transform all referenced nodes once for speed.
    all_node_ids = sorted(nodes.keys())
    world_nodes: dict[int, tuple[float, float]] = {}
    if all_node_ids:
        lons = [nodes[nid][0] for nid in all_node_ids]
        lats = [nodes[nid][1] for nid in all_node_ids]
        wx, wz = site.wgs84_to_world(lons, lats)
        for nid, x, z in zip(all_node_ids, wx, wz):
            world_nodes[nid] = (float(x), float(z))

    def way_points(way: dict[str, Any]) -> list[tuple[float, float]]:
        refs = way.get("nodes", [])
        if len(refs) < 2 or not all(int(n) in world_nodes for n in refs):
            return []
        return [world_nodes[int(n)] for n in refs]

    def is_valid_building(tags: dict[str, Any]) -> bool:
        b = str(tags.get("building") or "").strip().lower()
        return b not in ("", "no", "ruins", "construction", "demolished")

    def is_valid_part(tags: dict[str, Any]) -> bool:
        bp = str(tags.get("building:part") or "").strip().lower()
        return bp not in ("", "no")

    buildings: list[RawBuildingFeature] = []
    parts: list[RawBuildingFeature] = []
    roads: list[LineString] = []
    entrances: list[Point] = []

    # 1. Entrance nodes
    for e in elements:
        if e["type"] == "node":
            tags = e.get("tags", {})
            if tags.get("entrance") and int(e["id"]) in world_nodes:
                entrances.append(Point(world_nodes[int(e["id"])]))

    # 2. Roads (for street frontage ranking)
    for wid, way in sorted(ways.items()):
        tags = way.get("tags", {})
        hw = str(tags.get("highway") or "").strip().lower()
        if hw in (
            "primary", "secondary", "tertiary", "residential", "unclassified",
            "living_street", "pedestrian", "service", "footway", "path", "track",
        ):
            pts = way_points(way)
            if len(pts) >= 2:
                roads.append(LineString(pts))

    # 3. Building relations & multipolygons
    used_building_ways: set[int] = set()
    used_part_ways: set[int] = set()
    building_part_membership: dict[int, str] = {}

    for rid, rel in sorted(relations.items()):
        tags = rel.get("tags", {})
        rtype = str(tags.get("type") or "").lower()
        if rtype == "building":
            for m in rel.get("members", []):
                if m.get("type") == "way" and m.get("role") == "part":
                    building_part_membership[int(m["ref"])] = f"relation/{rid}"
            continue
        if rtype != "multipolygon":
            continue
        is_bld = is_valid_building(tags)
        is_prt = is_valid_part(tags)
        if not (is_bld or is_prt):
            continue
        rings: dict[str, list[LineString]] = {"outer": [], "inner": []}
        member_ways: list[int] = []
        ok = True
        for m in rel.get("members", []):
            role = (m.get("role") or "outer").lower()
            if m.get("type") != "way" or role not in rings:
                continue
            ref = int(m["ref"])
            if ref not in ways:
                ok = False
                break
            pts = way_points(ways[ref])
            if len(pts) < 2:
                ok = False
                break
            rings[role].append(LineString(pts))
            member_ways.append(ref)
        if not ok or not rings["outer"]:
            continue
        outer = unary_union(list(polygonize(rings["outer"])))
        inner = unary_union(list(polygonize(rings["inner"]))) if rings["inner"] else None
        geom = outer.difference(inner) if (inner is not None and not inner.is_empty) else outer
        polys = _iter_polygons(geom)
        if not polys:
            continue
        primary = max(polys, key=lambda p: p.area)
        if is_bld:
            used_building_ways.update(member_ways)
            buildings.append(RawBuildingFeature(
                source_id=f"relation/{rid}",
                source="osm",
                kind=str(tags.get("building") or "yes"),
                geometry=primary,
                tags=dict(tags),
                is_part=False,
            ))
        elif is_prt:
            used_part_ways.update(member_ways)
            parts.append(RawBuildingFeature(
                source_id=f"relation/{rid}",
                source="osm",
                kind=str(tags.get("building:part") or "yes"),
                geometry=primary,
                tags=dict(tags),
                is_part=True,
            ))

    # 4. Closed building ways & building:part ways
    for wid, way in sorted(ways.items()):
        tags = way.get("tags", {})
        is_bld = wid not in used_building_ways and is_valid_building(tags)
        is_prt = wid not in used_part_ways and is_valid_part(tags)
        if not (is_bld or is_prt):
            continue
        pts = way_points(way)
        if len(pts) < 4 or pts[0] != pts[-1]:
            continue
        polys = _iter_polygons(Polygon(pts))
        if not polys:
            continue
        primary = max(polys, key=lambda p: p.area)
        if is_bld:
            buildings.append(RawBuildingFeature(
                source_id=f"way/{wid}",
                source="osm",
                kind=str(tags.get("building") or "yes"),
                geometry=primary,
                tags=dict(tags),
                is_part=False,
            ))
        if is_prt:
            parts.append(RawBuildingFeature(
                source_id=f"way/{wid}:part",
                source="osm",
                kind=str(tags.get("building:part") or "yes"),
                geometry=primary,
                tags=dict(tags),
                is_part=True,
                parent_hint=building_part_membership.get(wid),
            ))

    return buildings, parts, roads, entrances


def fetch_nps_yosemite(
    site: SiteInfo,
    bbox_wgs84: tuple[float, float, float, float],
    cache_dir: Path,
    *,
    offline: bool = False,
) -> tuple[list[RawBuildingFeature], dict[str, Any]]:
    """Fetch authoritative Yosemite NPS building footprints in the Yosemite DEM CRS (paginated)."""
    bbox_str = f"{bbox_wgs84[0]:.5f},{bbox_wgs84[1]:.5f},{bbox_wgs84[2]:.5f},{bbox_wgs84[3]:.5f}"
    key = hashlib.sha256(f"nps_yose:{bbox_str}:{site.epsg}".encode()).hexdigest()[:16]
    all_features: list[dict[str, Any]] = []
    offset = 0
    page_size = 1000
    for page in range(10):
        cache_file = cache_dir / site.name / (
            f"nps_{key}.geojson" if page == 0 else f"nps_{key}_p{page}.geojson"
        )
        params = dict(
            f="geojson",
            where=NPS_YOSE_WHERE,
            geometry=bbox_str,
            inSR=4326,
            outSR=site.epsg,
            geometryType="esriGeometryEnvelope",
            outFields="OBJECTID,BLDGTYPE,BLDGNAME",
            orderByFields="OBJECTID",
            resultOffset=offset,
            resultRecordCount=page_size,
        )
        url = f"{NPS_YOSE_URL}?{urllib.parse.urlencode(params)}"
        raw = _http_get_cached(url, cache_file, offline=offline)
        data = json.loads(raw)
        batch = data.get("features", [])
        all_features.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size

    feats: list[RawBuildingFeature] = []
    for f in all_features:
        props = f.get("properties") or {}
        oid = props.get("OBJECTID")
        kind = str(props.get("BLDGTYPE") or "building").strip()
        name = str(props.get("BLDGNAME") or "").strip()
        geom_proj = shape(f["geometry"])
        geom_world = affine_transform(
            geom_proj, [1.0, 0.0, 0.0, -1.0, -site.origin_easting, site.origin_northing]
        )
        polys = _iter_polygons(geom_world)
        if not polys:
            continue
        tags: dict[str, Any] = {"building": kind}
        if name:
            tags["name"] = name
        feats.append(RawBuildingFeature(
            source_id=f"nps/{oid}",
            source="nps",
            kind=kind,
            geometry=max(polys, key=lambda p: p.area),
            tags=tags,
        ))
    return feats, {
        "provider": "nps_arcgis",
        "url": NPS_YOSE_URL,
        "bbox_wgs84": [round(v, 6) for v in bbox_wgs84],
        "feature_count": len(feats),
        "credit": "Yosemite National Park GIS",
    }


def load_overture_geojson(path: Path, site: SiteInfo) -> list[RawBuildingFeature]:
    """Optional loader for Overture Maps GeoJSON building extracts."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[RawBuildingFeature] = []
    for idx, feat in enumerate(data.get("features", [])):
        props = feat.get("properties") or {}
        geom_wgs = shape(feat["geometry"])
        if geom_wgs.geom_type == "Polygon":
            rings = [geom_wgs.exterior] + list(geom_wgs.interiors)
        elif geom_wgs.geom_type == "MultiPolygon":
            largest = max(geom_wgs.geoms, key=lambda p: p.area)
            rings = [largest.exterior] + list(largest.interiors)
        else:
            continue
        w_rings = []
        for ring in rings:
            xs, ys = zip(*ring.coords)
            wx, wz = site.wgs84_to_world(list(xs), list(ys))
            w_rings.append(list(zip(wx.tolist(), wz.tolist())))
        polys = _iter_polygons(Polygon(w_rings[0], w_rings[1:]))
        if not polys:
            continue
        tags: dict[str, Any] = {}
        if props.get("height"):
            tags["height"] = str(props["height"])
        if props.get("num_floors"):
            tags["building:levels"] = str(props["num_floors"])
        if props.get("roof_shape"):
            tags["roof:shape"] = str(props["roof_shape"])
        if props.get("roof_material"):
            tags["roof:material"] = str(props["roof_material"])
        if props.get("facade_color"):
            tags["building:colour"] = str(props["facade_color"])
        if props.get("facade_material"):
            tags["building:material"] = str(props["facade_material"])
        if props.get("subtype") or props.get("class"):
            tags["building"] = str(props.get("class") or props.get("subtype"))
        out.append(RawBuildingFeature(
            source_id=f"overture/{props.get('id', idx)}",
            source="overture",
            kind=str(tags.get("building") or "yes"),
            geometry=max(polys, key=lambda p: p.area),
            tags=tags,
        ))
    return out


def fetch_site_bundle(
    site: SiteInfo,
    cache_dir: Path,
    *,
    bbox_wgs84: tuple[float, float, float, float] | None = None,
    full_dem: bool = False,
    offline: bool = False,
    overture_path: Path | None = None,
) -> SourceBundle:
    """Acquire and merge all available real-world building sources for a site."""
    target_bbox = bbox_wgs84 or (site.wgs84_bounds if full_dem else (site.focus_wgs84 or site.wgs84_bounds))
    prov: dict[str, Any] = {"site": site.name, "sources": []}

    osm_buildings: list[RawBuildingFeature] = []
    osm_parts: list[RawBuildingFeature] = []
    roads: list[LineString] = []
    entrances: list[Point] = []

    try:
        elements, osm_prov = fetch_osm_elements(site, target_bbox, cache_dir, offline=offline)
        osm_buildings, osm_parts, roads, entrances = parse_osm_elements(elements, site)
        prov["sources"].append(osm_prov)
    except Exception as exc:
        prov["osm_error"] = str(exc)

    buildings = list(osm_buildings)

    # Yosemite: prefer authoritative NPS footprints and enrich them with matched OSM tags!
    if site.name == "usgs_yosemite_valley":
        try:
            nps_feats, nps_prov = fetch_nps_yosemite(site, target_bbox, cache_dir, offline=offline)
            prov["sources"].append(nps_prov)
            if nps_feats:
                # Merge OSM tags onto overlapping NPS footprints; retain non-overlapping OSM buildings.
                matched_osm: set[int] = set()
                for nf in nps_feats:
                    for i, ob in enumerate(osm_buildings):
                        if nf.geometry.intersects(ob.geometry):
                            inter = nf.geometry.intersection(ob.geometry).area
                            if inter / max(min(nf.geometry.area, ob.geometry.area), 1e-6) > 0.35:
                                merged_tags = dict(ob.tags)
                                merged_tags.update(nf.tags)
                                nf.tags = merged_tags
                                matched_osm.add(i)
                buildings = nps_feats + [ob for i, ob in enumerate(osm_buildings) if i not in matched_osm]
        except Exception as exc:
            prov["nps_error"] = str(exc)

    if overture_path is not None and overture_path.is_file():
        ov = load_overture_geojson(overture_path, site)
        # Conflate: add only non-overlapping Overture footprints (IoU < 0.35), enrich heights on matches.
        added = 0
        for feat in ov:
            overlap = False
            for existing in buildings:
                if existing.geometry.intersects(feat.geometry):
                    inter = existing.geometry.intersection(feat.geometry).area
                    union = existing.geometry.union(feat.geometry).area
                    if inter / max(union, 1e-6) > 0.35:
                        overlap = True
                        for k in ("height", "building:levels", "roof:shape", "facade_color"):
                            if k in feat.tags and k not in existing.tags:
                                existing.tags[k] = feat.tags[k]
                        break
            if not overlap:
                buildings.append(feat)
                added += 1
        prov["sources"].append({"provider": "overture_geojson", "path": str(overture_path), "added": added})

    aerial = AerialAlbedoSampler.try_open(site.mat_path)
    if aerial is not None:
        prov["aerial_albedo"] = str(aerial.path.name)

    return SourceBundle(
        site=site,
        buildings=buildings,
        parts=osm_parts,
        roads=roads,
        entrances=entrances,
        provenance=prov,
        aerial_map=aerial,
    )
