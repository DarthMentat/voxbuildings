"""Stage 2: Canonical Building Graph & Evidence Resolution.

Transforms raw multi-source footprints, building:parts, roads, and entrances into
evidence-backed canonical BuildingRecords with:
  - Oriented Bounding Box (OBB) local coordinate frames
  - Street frontage ranking & entrance matching
  - Neighbor party-wall interval detection (with neighbor height tracking)
  - Arnis-style inverse-distance weighted neighborhood priors (height, roof, style)
  - OSM Simple 3D Buildings height / level / roof / colour / material reconciliation
  - Verified landmark overrides (Fairmont Chateau Lake Louise, Ahwahnee, Lauterbrunnen Church)
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.strtree import STRtree

from voxbuildings.palette import match_color_to_family, parse_osm_color_rgb
from voxbuildings.sites import SiteInfo, TerrainDEM
from voxbuildings.sources import RawBuildingFeature, SourceBundle

_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")

WALL_FAMILY_CANDIDATES = (
    "limewash", "buff_render", "ochre_render", "ashlar_stone", "red_brick",
    "dark_timber", "weathered_timber", "painted_red", "painted_blue", "painted_green",
    "tropical_pastel", "tropical_coral",
)
ROOF_FAMILY_CANDIDATES = (
    "slate", "clay", "weathered_clay", "cedar_shake", "copper_patina",
    "weathered_iron", "flat_tar", "flat_gravel", "flat_adobe",
)


@dataclass
class Evidence:
    value: Any
    source: str       # "landmark", "osm_tag", "aerial", "neighborhood", "regional_prior"
    confidence: float


@dataclass
class FacadeEdge:
    index: int
    p0: tuple[float, float]
    p1: tuple[float, float]
    length: float
    tangent: tuple[float, float]        # unit (tx, tz)
    outward_normal: tuple[float, float] # unit (nx, nz)
    frontage_score: float = 0.0
    is_front: bool = False
    is_rear: bool = False
    has_entrance: bool = False
    entrance_u: float | None = None
    # List of (u_start, u_end, neighbor_eave_y) blocked by an adjacent building
    party_intervals: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class LocalFrame:
    center_x: float
    center_z: float
    yaw: float          # radians; local +X = (cos yaw, sin yaw) in world (x, z)
    length_x: float     # OBB extent along local X (typically long axis)
    width_z: float      # OBB extent along local Z (typically short axis)

    def world_to_local(self, wx: np.ndarray | float, wz: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        dx = np.asarray(wx, dtype=np.float64) - self.center_x
        dz = np.asarray(wz, dtype=np.float64) - self.center_z
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return dx * c + dz * s, -dx * s + dz * c

    def local_to_world(self, lx: np.ndarray | float, lz: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        lxa = np.asarray(lx, dtype=np.float64)
        lza = np.asarray(lz, dtype=np.float64)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.center_x + lxa * c - lza * s, self.center_z + lxa * s + lza * c


@dataclass
class BuildingPartRecord:
    part_id: str
    footprint: Polygon
    min_height_m: float
    wall_height_m: float
    roof_shape: str
    roof_height_m: float
    roof_family: str
    wall_family: str
    upper_wall_family: str
    levels: int


@dataclass
class BuildingRecord:
    building_id: str
    site_name: str
    region: str
    kind: str
    name: str
    footprint: Polygon
    frame: LocalFrame
    ground_min_y: float
    ground_floor_y: float
    ground_max_y: float
    ground_slope_m: float
    levels: int
    wall_height_m: float
    min_height_m: float
    roof_shape: str
    roof_height_m: float
    roof_ridge_along_x: bool
    kit: str
    plinth_family: str
    wall_family: str
    upper_wall_family: str
    roof_family: str
    trim_family: str
    shutter_color: str | None
    facades: list[FacadeEdge]
    parts: list[BuildingPartRecord]
    tags: dict[str, Any]
    evidence: dict[str, Evidence]
    is_landmark: bool = False
    priority_rank: float = 0.0


# Verified landmarks keyed by (site_name, source_id) or verified name keyword.
LANDMARK_RECIPES: dict[str, dict[str, dict[str, Any]]] = {
    "lake_louise": {
        "relation/18238906": {
            "name": "Fairmont Chateau Lake Louise",
            "kit": "grand_chateau",
            "wall_height_m": 25.6,
            "levels": 8,
            "roof_shape": "mansard",
            "roof_height_m": 6.8,
            "plinth_family": "ashlar_stone",
            "wall_family": "buff_render",
            "upper_wall_family": "limewash",
            "roof_family": "copper_patina",
            "trim_family": "limewash",
        },
    },
    "usgs_yosemite_valley": {
        "nps/268": {
            "name": "The Ahwahnee",
            "kit": "park_lodge",
            "wall_height_m": 20.2,
            "levels": 6,
            "roof_shape": "gabled",
            "roof_height_m": 5.0,
            "plinth_family": "ashlar_stone",
            "wall_family": "ashlar_stone",
            "upper_wall_family": "dark_timber",
            "roof_family": "slate",
            "trim_family": "dark_timber",
        },
    },
    "usgs_crater_lake_caldera": {
        "way/146403389": {
            "name": "Crater Lake Lodge",
            "kit": "park_lodge",
            "wall_height_m": 13.5,
            "levels": 4,
            "roof_shape": "gabled",
            "roof_height_m": 4.8,
            "plinth_family": "ashlar_stone",
            "wall_family": "weathered_timber",
            "upper_wall_family": "dark_timber",
            "roof_family": "cedar_shake",
            "trim_family": "dark_timber",
        },
    },
    "usgs_crater_lake_wizard": {
        "way/146403389": {
            "name": "Crater Lake Lodge",
            "kit": "park_lodge",
            "wall_height_m": 13.5,
            "levels": 4,
            "roof_shape": "gabled",
            "roof_height_m": 4.8,
            "plinth_family": "ashlar_stone",
            "wall_family": "weathered_timber",
            "upper_wall_family": "dark_timber",
            "roof_family": "cedar_shake",
            "trim_family": "dark_timber",
        },
    },
    "usgs_mount_st_helens": {
        "way/53166846": {
            "name": "Johnston Ridge Observatory",
            "kit": "commercial_shop",
            "wall_height_m": 7.5,
            "levels": 2,
            "roof_shape": "flat",
            "roof_height_m": 0.9,
            "plinth_family": "plinth_stone",
            "wall_family": "ashlar_stone",
            "upper_wall_family": "ashlar_stone",
            "roof_family": "flat_gravel",
            "trim_family": "dark_timber",
        },
    },
    "usgs_zion_canyon": {
        "way/490576116": {
            "name": "Zion Lodge",
            "kit": "park_lodge",
            "wall_height_m": 10.2,
            "levels": 3,
            "roof_shape": "gabled",
            "roof_height_m": 3.8,
            "plinth_family": "ashlar_stone",
            "wall_family": "buff_render",
            "upper_wall_family": "dark_timber",
            "roof_family": "copper_patina",
            "trim_family": "dark_timber",
        },
        "way/446076460": {
            "name": "Zion Lodge Wing",
            "kit": "park_lodge",
            "wall_height_m": 9.2,
            "levels": 3,
            "roof_shape": "gabled",
            "roof_height_m": 3.4,
            "plinth_family": "ashlar_stone",
            "wall_family": "buff_render",
            "upper_wall_family": "dark_timber",
            "roof_family": "copper_patina",
            "trim_family": "dark_timber",
        },
    },
    "usgs_bryce_amphitheater": {
        "relation/7206418": {
            "name": "Bryce Canyon Lodge",
            "kit": "park_lodge",
            "wall_height_m": 9.8,
            "levels": 3,
            "roof_shape": "gabled",
            "roof_height_m": 4.4,
            "plinth_family": "ashlar_stone",
            "wall_family": "dark_timber",
            "upper_wall_family": "weathered_timber",
            "roof_family": "copper_patina",
            "trim_family": "dark_timber",
        },
    },
    "swiss_lauterbrunnen": {
        "way/223029249": {
            "name": "Mürren Palace",
            "kit": "grand_chateau",
            "wall_height_m": 16.5,
            "levels": 5,
            "roof_shape": "mansard",
            "roof_height_m": 4.8,
            "plinth_family": "ashlar_stone",
            "wall_family": "limewash",
            "upper_wall_family": "buff_render",
            "roof_family": "slate",
            "trim_family": "limewash",
        },
    },
    "cairngorms": {
        "way/196821737": {
            "name": "Glenmore Lodge",
            "kit": "highland_cottage",
            "wall_height_m": 10.2,
            "levels": 3,
            "roof_shape": "gabled",
            "roof_height_m": 3.6,
            "plinth_family": "plinth_stone",
            "wall_family": "ashlar_stone",
            "upper_wall_family": "weathered_timber",
            "roof_family": "slate",
            "trim_family": "ashlar_stone",
        },
    },
    "linz_milford_sound": {
        "way/99468373": {
            "name": "Milford Sound Visitor Terminal",
            "kit": "nz_fiord_lodge",
            "wall_height_m": 7.6,
            "levels": 2,
            "roof_shape": "skillion",
            "roof_height_m": 2.8,
            "plinth_family": "plinth_stone",
            "wall_family": "weathered_timber",
            "upper_wall_family": "dark_timber",
            "roof_family": "weathered_iron",
            "trim_family": "dark_timber",
        },
    },
    "st_lucia_pitons": {
        "way/551444603": {
            "name": "Jade Mountain Resort",
            "kit": "tropical_villa",
            "wall_height_m": 12.8,
            "levels": 4,
            "roof_shape": "hipped",
            "roof_height_m": 3.2,
            "plinth_family": "ashlar_stone",
            "wall_family": "ochre_render",
            "upper_wall_family": "buff_render",
            "roof_family": "clay",
            "trim_family": "dark_timber",
        },
        "way/255421183": {
            "name": "Church of Our Lady of the Assumption",
            "kit": "alpine_church",
            "wall_height_m": 12.5,
            "levels": 3,
            "roof_shape": "gabled",
            "roof_height_m": 4.2,
            "plinth_family": "ashlar_stone",
            "wall_family": "limewash",
            "upper_wall_family": "limewash",
            "roof_family": "clay",
            "trim_family": "limewash",
        },
    },
    "seychelles": {
        "way/114425710": {
            "name": "Notre Dame de L'Assomption",
            "kit": "alpine_church",
            "wall_height_m": 8.4,
            "levels": 2,
            "roof_shape": "gabled",
            "roof_height_m": 4.0,
            "plinth_family": "ashlar_stone",
            "wall_family": "limewash",
            "upper_wall_family": "limewash",
            "roof_family": "clay",
            "trim_family": "limewash",
        },
    },
}


def stable_hash_unit(key: str) -> float:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") / float(1 << 64)


def pick_weighted(u: float, items: tuple[tuple[float, Any], ...]) -> Any:
    total = sum(w for w, _ in items)
    t = u * total
    acc = 0.0
    for w, val in items:
        acc += w
        if t <= acc:
            return val
    return items[-1][1]


def _parse_length_m(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    m = _NUM_RE.search(s)
    if not m:
        return None
    val = float(m.group(1))
    if "ft" in s or "'" in s:
        val *= 0.3048
    return val


def _parse_levels(raw: Any) -> int | None:
    if raw is None:
        return None
    m = _NUM_RE.search(str(raw).strip())
    if not m:
        return None
    val = int(round(float(m.group(1))))
    return val if 1 <= val <= 30 else None


def _compute_obb_frame(poly: Polygon, roof_dir_deg: float | None = None) -> LocalFrame:
    rect = poly.minimum_rotated_rectangle
    coords = np.array(rect.exterior.coords[:4], dtype=np.float64)
    edges = np.roll(coords, -1, axis=0) - coords
    lengths = np.linalg.norm(edges, axis=1)
    # Use the longer edge as local +X axis (deterministic direction: positive X or positive Z).
    long_idx = 0 if lengths[0] >= lengths[1] else 1
    short_idx = 1 - long_idx
    v_long = edges[long_idx]
    len_x = max(float(lengths[long_idx]), 0.5)
    len_z = max(float(lengths[short_idx]), 0.5)
    vx, vz = float(v_long[0] / len_x), float(v_long[1] / len_x)
    if vx < -1e-6 or (abs(vx) <= 1e-6 and vz < 0):
        vx, vz = -vx, -vz
    yaw = math.atan2(vz, vx)
    cx, cz = float(np.mean(coords[:, 0])), float(np.mean(coords[:, 1]))
    return LocalFrame(center_x=cx, center_z=cz, yaw=yaw, length_x=len_x, width_z=len_z)


def _extract_facade_edges(poly: Polygon) -> list[FacadeEdge]:
    # Simplify tiny sub-25cm collinear jags while preserving corners.
    simp = poly.simplify(0.20, preserve_topology=True)
    if simp.is_empty or simp.geom_type != "Polygon":
        simp = poly
    coords = list(simp.exterior.coords)
    # Ensure CCW orientation in (x, z) so outward normal is cleanly (+dz, -dx) or (-dz, +dx).
    # Compute signed area in (x, z):
    area2 = sum(
        coords[i][0] * coords[i + 1][1] - coords[i + 1][0] * coords[i][1]
        for i in range(len(coords) - 1)
    )
    ccw = area2 > 0
    edges: list[FacadeEdge] = []
    for i in range(len(coords) - 1):
        x0, z0 = float(coords[i][0]), float(coords[i][1])
        x1, z1 = float(coords[i + 1][0]), float(coords[i + 1][1])
        dx, dz = x1 - x0, z1 - z0
        L = math.hypot(dx, dz)
        if L < 0.75:
            continue
        tx, tz = dx / L, dz / L
        # For CCW ring in standard (x,y), right-hand normal (tz, -tx) points outward.
        nx, nz = (tz, -tx) if ccw else (-tz, tx)
        # Double-check outwardness by testing a tiny midpoint offset.
        mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        if poly.contains(Point(mx + nx * 0.15, mz + nz * 0.15)):
            nx, nz = -nx, -nz
        edges.append(FacadeEdge(
            index=len(edges),
            p0=(x0, z0),
            p1=(x1, z1),
            length=L,
            tangent=(tx, tz),
            outward_normal=(nx, nz),
        ))
    return edges


def _classify_wall_material_tag(tags: dict[str, Any], u: float) -> tuple[str | None, str]:
    # 1. Explicit building:colour takes highest color-identity priority when present.
    rgb = parse_osm_color_rgb(tags.get("building:colour") or tags.get("building:color"))
    mat = str(tags.get("building:material") or tags.get("material") or "").strip().lower()
    if mat:
        if any(k in mat for k in ("wood", "timber", "log")):
            return ("dark_timber" if u < 0.7 else "weathered_timber"), "osm_tag"
        if any(k in mat for k in ("brick",)):
            return "red_brick", "osm_tag"
        if any(k in mat for k in ("stone", "granite", "limestone", "masonry", "sandstone")):
            return "ashlar_stone", "osm_tag"
        if any(k in mat for k in ("plaster", "stucco", "render", "lime")):
            if rgb is not None:
                return match_color_to_family(rgb, ("limewash", "buff_render", "ochre_render", "tropical_pastel", "tropical_coral")), "osm_tag"
            return ("limewash" if u < 0.55 else "buff_render"), "osm_tag"
        if any(k in mat for k in ("concrete", "cement")):
            return "ashlar_stone", "osm_tag"
    if rgb is not None:
        return match_color_to_family(rgb, WALL_FAMILY_CANDIDATES), "osm_tag"
    return None, "none"


def _classify_roof_material_tag(tags: dict[str, Any]) -> tuple[str | None, str]:
    mat = str(tags.get("roof:material") or "").strip().lower()
    rgb = parse_osm_color_rgb(tags.get("roof:colour") or tags.get("roof:color"))
    if mat:
        if "copper" in mat:
            return "copper_patina", "osm_tag"
        if any(k in mat for k in ("tile", "clay", "terracotta", "ceramic")):
            return "clay", "osm_tag"
        if any(k in mat for k in ("metal", "tin", "zinc", "steel", "iron", "alumin", "corrugated")):
            return "weathered_iron", "osm_tag"
        if any(k in mat for k in ("thatch", "wood", "cedar", "shake")):
            return "cedar_shake", "osm_tag"
        if any(k in mat for k in ("slate", "shingle", "asphalt", "bitumen", "tar")):
            return "slate", "osm_tag"
        if any(k in mat for k in ("gravel", "concrete", "stone")):
            return "flat_gravel", "osm_tag"
    if rgb is not None:
        return match_color_to_family(rgb, ROOF_FAMILY_CANDIDATES), "osm_tag"
    return None, "none"


def _parse_roof_shape(tags: dict[str, Any]) -> str | None:
    s = str(tags.get("roof:shape") or "").strip().lower().replace("-", "_")
    mapping = {
        "flat": "flat",
        "gabled": "gabled",
        "gable": "gabled",
        "hipped": "hipped",
        "half_hipped": "hipped",
        "pyramidal": "pyramidal",
        "skillion": "skillion",
        "lean_to": "skillion",
        "mansard": "mansard",
        "gambrel": "gabled",
        "dome": "dome",
        "onion": "dome",
        "round": "dome",
        "saltbox": "gabled",
    }
    return mapping.get(s)


def _select_kit(region: str, kind: str, tags: dict[str, Any], area: float, levels: int, is_attached: bool) -> str:
    k = kind.lower()
    amenity = str(tags.get("amenity") or "").lower()
    tourism = str(tags.get("tourism") or "").lower()
    shop = str(tags.get("shop") or "").lower()
    name = str(tags.get("name") or "").lower()

    if any(w in (k, amenity, name) for w in ("church", "chapel", "cathedral", "kirche", "place_of_worship")):
        return "alpine_church"
    if "chateau" in name or "ahwahnee" in name or (tourism == "hotel" and area > 900.0):
        return "grand_chateau"
    if shop or k in ("retail", "commercial", "supermarket", "kiosk") or amenity in ("restaurant", "cafe", "bar", "pub", "bank", "pharmacy"):
        return "commercial_shop"
    if k in ("barn", "shed", "garage", "garages", "warehouse", "industrial", "farm_auxiliary", "stable", "hangar", "service", "utility", "outbuilding", "roof"):
        return "utility_barn"
    if k in ("terrace", "rowhouse") or (is_attached and area < 220.0 and region in ("alpine_euro", "scotland")):
        return "terrace_row"

    if region == "alpine_euro":
        return "alpine_chalet"
    if region == "us_park":
        return "park_lodge"
    if region == "rockies_canada":
        return "park_lodge"
    if region == "us_southwest":
        return "southwest_adobe"
    if region == "tropical":
        return "tropical_villa"
    if region == "scotland":
        return "highland_cottage"
    if region == "nz_fiord":
        return "nz_fiord_lodge"
    return "alpine_chalet"


def _regional_defaults(region: str, kit: str, u_wall: float, u_roof: float, u_var: float, area: float) -> tuple[str, str, str, str, str, str | None, str]:
    """Return (plinth, wall, upper_wall, roof, trim, shutter_color, default_roof_shape)."""
    if kit == "grand_chateau":
        return "ashlar_stone", "buff_render", "buff_render", "copper_patina", "limewash", None, "mansard"
    if kit == "alpine_church":
        return "ashlar_stone", "limewash", "limewash", "slate", "ashlar_stone", None, "gabled"
    if kit == "utility_barn":
        wall = "dark_timber" if region in ("alpine_euro", "us_park", "rockies_canada", "nz_fiord") else "weathered_timber"
        roof = "weathered_iron" if u_roof < 0.55 else "slate"
        shape = "flat" if area > 450.0 else "gabled"
        return "plinth_stone", wall, wall, roof, "dark_timber", None, shape

    if region == "alpine_euro":
        plinth = "ashlar_stone"
        wall = pick_weighted(u_wall, ((0.52, "limewash"), (0.28, "buff_render"), (0.20, "dark_timber")))
        upper = "dark_timber" if (kit == "alpine_chalet" and u_var < 0.80) else wall
        roof = pick_weighted(u_roof, ((0.44, "slate"), (0.30, "weathered_clay"), (0.16, "clay"), (0.10, "weathered_iron")))
        shutter = pick_weighted(u_var, ((0.40, "paint_green"), (0.35, "paint_red"), (0.25, "timber_deep")))
        return plinth, wall, upper, roof, "dark_timber", shutter, "gabled"

    if region == "us_park":
        plinth = "plinth_stone"
        wall = pick_weighted(u_wall, ((0.60, "dark_timber"), (0.20, "weathered_timber"), (0.12, "ashlar_stone"), (0.08, "painted_green")))
        upper = "dark_timber" if (wall == "ashlar_stone" and u_var < 0.60) else wall
        roof = pick_weighted(u_roof, ((0.48, "cedar_shake"), (0.36, "slate"), (0.16, "weathered_iron")))
        return plinth, wall, upper, roof, "dark_timber", None, "gabled"

    if region == "rockies_canada":
        plinth = "ashlar_stone"
        wall = pick_weighted(u_wall, ((0.48, "dark_timber"), (0.30, "buff_render"), (0.22, "ashlar_stone")))
        upper = "dark_timber" if (wall != "dark_timber" and u_var < 0.50) else wall
        roof = pick_weighted(u_roof, ((0.45, "slate"), (0.25, "weathered_iron"), (0.18, "cedar_shake"), (0.12, "copper_patina")))
        return plinth, wall, upper, roof, "limewash", None, "gabled"

    if region == "us_southwest":
        plinth = "ashlar_stone"
        wall = pick_weighted(u_wall, ((0.44, "buff_render"), (0.34, "ochre_render"), (0.14, "ashlar_stone"), (0.08, "dark_timber")))
        roof = "flat_adobe" if kit == "southwest_adobe" else pick_weighted(u_roof, ((0.50, "clay"), (0.30, "weathered_clay"), (0.20, "flat_adobe")))
        shape = "flat" if kit == "southwest_adobe" else "hipped"
        return plinth, wall, wall, roof, "dark_timber", None, shape

    if region == "tropical":
        plinth = "ashlar_stone"
        wall = pick_weighted(u_wall, (
            (0.32, "limewash"), (0.22, "buff_render"), (0.16, "ochre_render"),
            (0.14, "tropical_pastel"), (0.10, "tropical_coral"), (0.06, "painted_blue"),
        ))
        roof = pick_weighted(u_roof, ((0.42, "weathered_iron"), (0.28, "clay"), (0.18, "weathered_clay"), (0.12, "copper_patina")))
        shutter = pick_weighted(u_var, ((0.40, "paint_blue"), (0.35, "paint_green"), (0.25, "lime_bright")))
        return plinth, wall, wall, roof, "limewash", shutter, "hipped"

    if region == "scotland":
        plinth = "plinth_stone"
        wall = pick_weighted(u_wall, ((0.42, "ashlar_stone"), (0.38, "limewash"), (0.20, "buff_render")))
        roof = pick_weighted(u_roof, ((0.76, "slate"), (0.16, "weathered_iron"), (0.08, "weathered_clay")))
        return plinth, wall, wall, roof, "ashlar_stone", None, "gabled"

    if region == "nz_fiord":
        plinth = "plinth_stone"
        wall = pick_weighted(u_wall, ((0.50, "weathered_timber"), (0.28, "dark_timber"), (0.22, "buff_render")))
        roof = pick_weighted(u_roof, ((0.60, "weathered_iron"), (0.32, "slate"), (0.08, "copper_patina")))
        shape = "skillion" if u_var < 0.35 else "gabled"
        return plinth, wall, wall, roof, "dark_timber", None, shape

    return "plinth_stone", "buff_render", "buff_render", "slate", "limewash", None, "gabled"


def build_canonical_graph(
    bundle: SourceBundle,
    terrain: TerrainDEM,
    *,
    max_slope_m: float = 12.0,
) -> list[BuildingRecord]:
    """Build evidence-backed canonical BuildingRecords with spatial neighborhood & road analysis."""
    site = bundle.site
    dem_area = box(*terrain.bounds).buffer(-2.0)
    site_landmarks = LANDMARK_RECIPES.get(site.name, {})

    # 1. Filter valid footprints inside DEM bounds.
    valid_raw: list[RawBuildingFeature] = []
    for feat in bundle.buildings:
        if not feat.geometry.intersects(dem_area):
            continue
        clipped = feat.geometry.intersection(dem_area)
        if clipped.is_empty:
            continue
        if clipped.geom_type == "MultiPolygon":
            clipped = max(clipped.geoms, key=lambda p: p.area)
        if clipped.geom_type != "Polygon" or clipped.area < 4.5:
            continue
        valid_raw.append(RawBuildingFeature(
            source_id=feat.source_id,
            source=feat.source,
            kind=feat.kind,
            geometry=clipped,
            tags=feat.tags,
        ))

    if not valid_raw:
        return []

    # 2. Build spatial indices for roads, entrances, and neighboring footprints.
    road_tree = STRtree(bundle.roads) if bundle.roads else None
    entrance_tree = STRtree(bundle.entrances) if bundle.entrances else None
    poly_list = [f.geometry for f in valid_raw]
    bld_tree = STRtree(poly_list)

    # 3. Pre-pass: gather observed (explicit OSM tag) levels, wall materials, and roof shapes
    #    for Arnis-style inverse-distance weighted neighborhood inference (1 / (d + 10)).
    obs_centroids: list[tuple[float, float]] = []
    obs_levels: list[int | None] = []
    obs_roof: list[str | None] = []
    obs_wall: list[str | None] = []
    for feat in valid_raw:
        c = feat.geometry.centroid
        obs_centroids.append((float(c.x), float(c.y)))
        obs_levels.append(_parse_levels(feat.tags.get("building:levels")))
        obs_roof.append(_parse_roof_shape(feat.tags))
        wm, _ = _classify_wall_material_tag(feat.tags, 0.5)
        obs_wall.append(wm)

    def infer_neighborhood(idx: int) -> tuple[int | None, str | None, str | None]:
        cx, cz = obs_centroids[idx]
        lvl_weights: dict[int, float] = {}
        roof_weights: dict[str, float] = {}
        wall_weights: dict[str, float] = {}
        for j, (ox, oz) in enumerate(obs_centroids):
            if j == idx:
                continue
            d = math.hypot(cx - ox, cz - oz)
            if d > 120.0:
                continue
            w = 1.0 / (d + 10.0)
            if obs_levels[j] is not None:
                lvl_weights[obs_levels[j]] = lvl_weights.get(obs_levels[j], 0.0) + w
            if obs_roof[j] is not None:
                roof_weights[obs_roof[j]] = roof_weights.get(obs_roof[j], 0.0) + w
            if obs_wall[j] is not None:
                wall_weights[obs_wall[j]] = wall_weights.get(obs_wall[j], 0.0) + w

        def top_if_strong(weights: dict[Any, float], min_count_weight: float = 0.08) -> Any | None:
            tot = sum(weights.values())
            if tot < min_count_weight:
                return None
            best_k, best_w = max(weights.items(), key=lambda kv: kv[1])
            return best_k if (best_w / tot) >= 0.55 else None

        return top_if_strong(lvl_weights), top_if_strong(roof_weights), top_if_strong(wall_weights)

    # 4. Assemble preliminary BuildingRecords (before party-wall neighbor height pass).
    records: list[BuildingRecord] = []
    dem_center = dem_area.centroid

    for idx, feat in enumerate(valid_raw):
        poly = feat.geometry
        tags = feat.tags
        bid = feat.source_id
        landmark = site_landmarks.get(bid)
        is_landmark = landmark is not None

        # Sample terrain elevation across footprint vertices + interior grid.
        coords = np.array(poly.exterior.coords, dtype=np.float64)
        sample_xs = list(coords[:, 0]) + [poly.centroid.x, poly.representative_point().x]
        sample_zs = list(coords[:, 1]) + [poly.centroid.y, poly.representative_point().y]
        g_vals = terrain.sample(sample_xs, sample_zs)
        if not np.isfinite(g_vals).all():
            continue
        g_min = float(np.min(g_vals))
        g_max = float(np.max(g_vals))
        g_slope = g_max - g_min
        if not is_landmark and g_slope > max_slope_m:
            continue
        # Level main floor sits near upper ground quartile so downhill side gets a solid stone plinth
        # and uphill side never gets buried by terrain!
        g_floor = float(np.percentile(g_vals, 78))

        u_wall = stable_hash_unit(f"{site.name}:{bid}:wall")
        u_roof = stable_hash_unit(f"{site.name}:{bid}:roof")
        u_var = stable_hash_unit(f"{site.name}:{bid}:var")
        u_lvl = stable_hash_unit(f"{site.name}:{bid}:lvl")

        # Check attachment (neighbor within 0.6 m).
        nearby_idxs = list(bld_tree.query(poly.buffer(0.65)))
        is_attached = any(
            j != idx and poly.distance(poly_list[j]) < 0.60
            for j in nearby_idxs
        )

        # Neighborhood priors
        nb_lvl, nb_roof, nb_wall = infer_neighborhood(idx)

        # Reconcile height & levels (OSM Simple 3D Buildings: `height` includes roof!).
        evidence: dict[str, Evidence] = {}
        min_height = _parse_length_m(tags.get("min_height")) or 0.0
        explicit_levels = _parse_levels(tags.get("building:levels"))
        explicit_height = _parse_length_m(tags.get("height") or tags.get("building:height") or tags.get("est_height"))
        explicit_roof_h = _parse_length_m(tags.get("roof:height"))
        roof_levels = _parse_levels(tags.get("roof:levels"))

        floor_h = 3.0
        if landmark and "levels" in landmark:
            levels = int(landmark["levels"])
            evidence["levels"] = Evidence(levels, "landmark", 1.0)
        elif explicit_levels is not None:
            levels = explicit_levels
            evidence["levels"] = Evidence(levels, "osm_tag", 0.95)
        elif explicit_height is not None:
            est_r = explicit_roof_h if explicit_roof_h is not None else min(3.5, explicit_height * 0.22)
            levels = max(1, min(14, int(round(max(2.5, explicit_height - est_r) / floor_h))))
            evidence["levels"] = Evidence(levels, "osm_tag", 0.85)
        elif nb_lvl is not None:
            levels = nb_lvl
            evidence["levels"] = Evidence(levels, "neighborhood", 0.65)
        else:
            area = poly.area
            kind_l = feat.kind.lower()
            if kind_l in ("shed", "hut", "garage", "garages", "cabin", "kiosk", "bungalow"):
                levels = 1
            elif area < 85.0:
                levels = 1 if u_lvl < 0.55 else 2
            elif area < 280.0:
                levels = 2 if u_lvl < 0.72 else 3
            elif area < 700.0:
                levels = 3 if u_lvl < 0.65 else 2
            else:
                levels = 3 if u_lvl < 0.55 else 4
            evidence["levels"] = Evidence(levels, "regional_prior", 0.45)

        kit = landmark["kit"] if (landmark and "kit" in landmark) else _select_kit(
            site.region, feat.kind, tags, poly.area, levels, is_attached
        )
        evidence["kit"] = Evidence(kit, "landmark" if landmark else "regional_prior", 1.0 if landmark else 0.7)

        # Compute OBB local frame
        frame = _compute_obb_frame(poly)

        # Resolve roof shape
        osm_roof_shape = _parse_roof_shape(tags)
        (def_plinth, def_wall, def_upper, def_roof, def_trim, def_shutter, def_roof_shape) = _regional_defaults(
            site.region, kit, u_wall, u_roof, u_var, poly.area
        )
        if landmark and "roof_shape" in landmark:
            roof_shape = landmark["roof_shape"]
            evidence["roof_shape"] = Evidence(roof_shape, "landmark", 1.0)
        elif osm_roof_shape is not None:
            roof_shape = osm_roof_shape
            evidence["roof_shape"] = Evidence(roof_shape, "osm_tag", 0.95)
        elif nb_roof is not None and kit not in ("southwest_adobe", "utility_barn", "alpine_church", "grand_chateau"):
            roof_shape = nb_roof
            evidence["roof_shape"] = Evidence(roof_shape, "neighborhood", 0.62)
        else:
            # Only default to a flat roof when the footprint is genuinely a compact, wide
            # commercial/utility box; L/T/U/multi-wing lodges & hotels get per-wing pitched roofs.
            box_area = max(frame.length_x * frame.width_z, 1.0)
            compactness = poly.area / box_area
            is_big_box = (
                frame.width_z > 24.0
                and compactness >= 0.72
                and kit in ("commercial_shop", "utility_barn", "southwest_adobe")
            )
            roof_shape = "flat" if is_big_box else def_roof_shape
            evidence["roof_shape"] = Evidence(roof_shape, "regional_prior", 0.50)

        # Compute roof height & wall height cleanly without double-counting.
        if landmark and "roof_height_m" in landmark:
            roof_height = float(landmark["roof_height_m"])
        elif roof_shape == "flat":
            roof_height = 0.75  # parapet height
        elif explicit_roof_h is not None:
            roof_height = max(1.0, min(explicit_roof_h, 10.0))
        elif roof_levels is not None:
            roof_height = max(1.5, min(roof_levels * 2.5, 8.0))
        else:
            pitch_factor = {
                "gabled": 0.34 if site.region == "alpine_euro" else 0.40,
                "hipped": 0.36,
                "pyramidal": 0.48,
                "mansard": 0.42,
                "skillion": 0.22,
                "dome": 0.45,
            }.get(roof_shape, 0.35)
            roof_height = max(1.5, min(frame.width_z * 0.5 * pitch_factor, 6.5))

        if landmark and "wall_height_m" in landmark:
            wall_height = float(landmark["wall_height_m"])
            evidence["height"] = Evidence(wall_height, "landmark", 1.0)
        elif explicit_height is not None:
            wall_height = max(2.75, min(explicit_height - (0.0 if roof_shape == "flat" else roof_height), 38.0))
            evidence["height"] = Evidence(wall_height, "osm_tag", 0.92)
        else:
            ground_bonus = 0.5 if kit in ("commercial_shop", "grand_chateau", "park_lodge") else 0.25
            wall_height = max(2.75, min(levels * floor_h + ground_bonus, 36.0))
            evidence["height"] = Evidence(wall_height, evidence["levels"].source, evidence["levels"].confidence)

        # Resolve materials: landmark -> OSM tag -> aerial albedo -> neighborhood -> regional prior
        if landmark:
            plinth_fam = landmark.get("plinth_family", def_plinth)
            wall_fam = landmark.get("wall_family", def_wall)
            upper_fam = landmark.get("upper_wall_family", wall_fam)
            roof_fam = landmark.get("roof_family", def_roof)
            trim_fam = landmark.get("trim_family", def_trim)
            evidence["wall_material"] = Evidence(wall_fam, "landmark", 1.0)
            evidence["roof_material"] = Evidence(roof_fam, "landmark", 1.0)
        else:
            plinth_fam = def_plinth
            trim_fam = def_trim
            osm_wall, wall_src = _classify_wall_material_tag(tags, u_wall)
            if osm_wall is not None:
                wall_fam = osm_wall
                upper_fam = "dark_timber" if (kit == "alpine_chalet" and wall_fam in ("limewash", "buff_render") and u_var < 0.70) else wall_fam
                evidence["wall_material"] = Evidence(wall_fam, wall_src, 0.92)
            elif nb_wall is not None and kit not in ("utility_barn",):
                wall_fam = nb_wall
                upper_fam = def_upper if kit == "alpine_chalet" else wall_fam
                evidence["wall_material"] = Evidence(wall_fam, "neighborhood", 0.60)
            else:
                wall_fam = def_wall
                upper_fam = def_upper
                evidence["wall_material"] = Evidence(wall_fam, "regional_prior", 0.50)

            osm_roof, roof_src = _classify_roof_material_tag(tags)
            aerial_srgb = bundle.aerial_map.sample_roof_srgb(poly) if bundle.aerial_map is not None else None
            if osm_roof is not None:
                roof_fam = osm_roof
                evidence["roof_material"] = Evidence(roof_fam, roof_src, 0.92)
            elif aerial_srgb is not None:
                cands = ("flat_tar", "flat_gravel", "flat_adobe") if roof_shape == "flat" else (
                    "slate", "clay", "weathered_clay", "cedar_shake", "copper_patina", "weathered_iron"
                )
                roof_fam = match_color_to_family(aerial_srgb, cands)
                evidence["roof_material"] = Evidence(roof_fam, "aerial", 0.80)
            else:
                roof_fam = ("flat_adobe" if kit == "southwest_adobe" else "flat_gravel") if roof_shape == "flat" else def_roof
                evidence["roof_material"] = Evidence(roof_fam, "regional_prior", 0.50)

        # Extract facades & score street frontage + entrances
        facades = _extract_facade_edges(poly)
        if facades:
            best_score = -1e9
            best_fidx = 0
            for fi, fe in enumerate(facades):
                mid = Point(0.5 * (fe.p0[0] + fe.p1[0]), 0.5 * (fe.p0[1] + fe.p1[1]))
                probe = Point(mid.x + fe.outward_normal[0] * 3.0, mid.y + fe.outward_normal[1] * 3.0)
                score = min(fe.length, 20.0) * 0.25
                if road_tree is not None:
                    nearest_r_idx = road_tree.nearest(probe)
                    if nearest_r_idx is not None:
                        d_road = probe.distance(bundle.roads[int(nearest_r_idx)])
                        score += 20.0 / (d_road + 2.0)
                if entrance_tree is not None:
                    seg = LineString([fe.p0, fe.p1])
                    cand_e = entrance_tree.query(seg.buffer(1.2))
                    for ei in cand_e:
                        ep = bundle.entrances[int(ei)]
                        if seg.distance(ep) < 1.2:
                            fe.has_entrance = True
                            fe.entrance_u = seg.project(ep)
                            score += 40.0
                            break
                fe.frontage_score = score
                if score > best_score:
                    best_score = score
                    best_fidx = fi
            facades[best_fidx].is_front = True
            # Rear facade is the one facing most opposite to front.
            fnx, fnz = facades[best_fidx].outward_normal
            worst_dot = 1.0
            rear_idx = None
            for fi, fe in enumerate(facades):
                if fi == best_fidx:
                    continue
                d = fe.outward_normal[0] * fnx + fe.outward_normal[1] * fnz
                if d < worst_dot:
                    worst_dot = d
                    rear_idx = fi
            if rear_idx is not None and worst_dot < -0.5:
                facades[rear_idx].is_rear = True

        # Match OSM building:parts contained inside this building footprint.
        matched_parts: list[BuildingPartRecord] = []
        for pfeat in bundle.parts:
            if not poly.intersects(pfeat.geometry):
                continue
            inter_area = poly.intersection(pfeat.geometry).area
            if inter_area / max(pfeat.geometry.area, 1e-6) < 0.65:
                continue
            p_tags = pfeat.tags
            p_min_h = _parse_length_m(p_tags.get("min_height")) or 0.0
            p_lvl = _parse_levels(p_tags.get("building:levels")) or levels
            p_h = _parse_length_m(p_tags.get("height") or p_tags.get("building:height"))
            p_rshape = _parse_roof_shape(p_tags) or roof_shape
            p_rh = _parse_length_m(p_tags.get("roof:height")) or (0.75 if p_rshape == "flat" else min(roof_height, 4.5))
            p_wall_h = max(2.5, (p_h - (0.0 if p_rshape == "flat" else p_rh)) if p_h else p_lvl * floor_h)
            p_wm, _ = _classify_wall_material_tag(p_tags, u_wall)
            p_rm, _ = _classify_roof_material_tag(p_tags)
            matched_parts.append(BuildingPartRecord(
                part_id=pfeat.source_id,
                footprint=pfeat.geometry,
                min_height_m=p_min_h,
                wall_height_m=p_wall_h,
                roof_shape=p_rshape,
                roof_height_m=p_rh,
                roof_family=p_rm or roof_fam,
                wall_family=p_wm or wall_fam,
                upper_wall_family=p_wm or upper_fam,
                levels=p_lvl,
            ))

        # Roof ridge orientation: honor roof:orientation=across if tagged, otherwise along long axis.
        orient = str(tags.get("roof:orientation") or "").strip().lower()
        ridge_along_x = (orient != "across")

        # Priority rank: landmarks first, then named/large/central buildings.
        dist_center = float(poly.distance(dem_center))
        rank = (-1e6 if is_landmark else 0.0) - (500.0 if tags.get("name") else 0.0) - min(poly.area, 1500.0) * 0.2 + dist_center * 0.05

        records.append(BuildingRecord(
            building_id=bid,
            site_name=site.name,
            region=site.region,
            kind=feat.kind,
            name=str(tags.get("name") or ""),
            footprint=poly,
            frame=frame,
            ground_min_y=g_min,
            ground_floor_y=g_floor,
            ground_max_y=g_max,
            ground_slope_m=g_slope,
            levels=levels,
            wall_height_m=wall_height,
            min_height_m=min_height,
            roof_shape=roof_shape,
            roof_height_m=roof_height,
            roof_ridge_along_x=ridge_along_x,
            kit=kit,
            plinth_family=plinth_fam,
            wall_family=wall_fam,
            upper_wall_family=upper_fam,
            roof_family=roof_fam,
            trim_family=trim_fam,
            shutter_color=def_shutter,
            facades=facades,
            parts=matched_parts,
            tags=tags,
            evidence=evidence,
            is_landmark=is_landmark,
            priority_rank=rank,
        ))

    # 5. Party-wall detection pass: compute which intervals along each facade are occluded
    #    by an adjacent building (and up to what elevation!).
    if len(records) > 1:
        rec_polys = [r.footprint for r in records]
        rec_tree = STRtree(rec_polys)
        for i, rec in enumerate(records):
            nearby = [int(j) for j in rec_tree.query(rec.footprint.buffer(0.8)) if int(j) != i]
            if not nearby:
                continue
            for fe in rec.facades:
                seg = LineString([fe.p0, fe.p1])
                probe_poly = seg.buffer(0.55)
                for j in nearby:
                    nb = records[j]
                    if not probe_poly.intersects(nb.footprint):
                        continue
                    # Project neighbor vertices within 0.85m of this wall onto [0, fe.length]
                    nb_eave_y = nb.ground_floor_y + nb.wall_height_m
                    # Check 8 samples along segment to find blocked span
                    steps = max(4, int(math.ceil(fe.length / 0.75)))
                    us = []
                    for s in range(steps + 1):
                        u = (s / steps) * fe.length
                        px = fe.p0[0] + fe.tangent[0] * u + fe.outward_normal[0] * 0.45
                        pz = fe.p0[1] + fe.tangent[1] * u + fe.outward_normal[1] * 0.45
                        if nb.footprint.contains(Point(px, pz)) or nb.footprint.distance(Point(px, pz)) < 0.35:
                            us.append(u)
                    if len(us) >= 2:
                        fe.party_intervals.append((min(us), max(us), nb_eave_y))

    records.sort(key=lambda r: (r.priority_rank, r.building_id))
    return records
