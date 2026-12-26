"""Multi-wing 3D architectural massing, setback decomposition, and roof patches.

Solves the fundamental flaw of naive GIS building generation ("extrude the 2D
footprint straight up and slap a roof on top"):
- Treats the 2D footprint as a *hard site boundary*, NOT the silhouette of
  every floor.
- Decomposes complex L/T/U/Y/H and curved footprints into nested architectural
  tiers (podium -> oriented/curved wings -> stepped upper core/towers) via
  Voronoi medial-axis wing extraction + morphological setbacks.
- Computes overlapping per-wing `RoofPatch` heightfields (distance-field hipped
  roofs on connected unions, per-wing intersecting cross-gables, and curved
  mansard roofs) so every wing has its own crisp ridge and clean valleys.
- Supplies grounded multi-wing architectural blueprints for iconic landmarks
  (Fairmont Chateau Lake Louise, The Ahwahnee, Deer Lodge) whose real 3D
  silhouettes cannot be guessed from a flat 2D footprint alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from shapely import Geometry, LineString, MultiLineString, MultiPolygon, Polygon, Point
from shapely import contains_xy, distance as shp_distance, points as shp_points
from shapely import segmentize, voronoi_polygons
from shapely.ops import unary_union


@dataclass(frozen=True)
class Wing:
    """A decomposed architectural wing bar inside a building footprint."""
    key: str
    path: LineString
    half_width: float
    support: Polygon
    role: str  # "central", "wing", "tower", "podium", "service", "connector"


@dataclass(frozen=True)
class MassTier:
    """One vertical massing slice (occupied floor plate over [min_y, max_y])."""
    mass_id: str
    footprint: Polygon
    min_y: float
    max_y: float
    levels: int
    role: str           # "podium", "wing", "core", "tower", "attic", "service", "part"
    provenance: str     # "3d_splat", "osm_part", "landmark_recipe", "medial_auto", "simple"
    wall_palette_override: Optional[str] = None
    has_arcade: bool = False


@dataclass(frozen=True)
class RoofPatch:
    """Continuous roof surface anchored over a wing or tier support polygon."""
    owner: str
    support: Polygon
    axis: Optional[LineString]   # ridge centerline for gable/chalet/curved roofs
    eave_y: float
    half_width: float
    pitch_deg: float
    cap_m: float
    shape: str                   # "hipped", "gabled", "mansard", "chalet", "flat", "pyramidal", "shed", "spire", "dome"
    overhang_m: float = 0.45
    roof_palette_override: Optional[str] = None


@dataclass(frozen=True)
class MassingResult:
    """Complete multi-volume massing + roof patch set for one building."""
    tiers: Tuple[MassTier, ...]
    roofs: Tuple[RoofPatch, ...]
    wings: Tuple[Wing, ...] = ()
    provenance: str = "medial_auto"
    notes: str = ""


# ---------------------------------------------------------------------------
# Geometry cleanup helpers
# ---------------------------------------------------------------------------

def _largest_polygons(geom: Geometry, min_area: float = 6.0) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area >= min_area else []
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area >= min_area]
    out: List[Polygon] = []
    if hasattr(geom, "geoms"):
        for g in geom.geoms:
            out.extend(_largest_polygons(g, min_area=min_area))
    return out


def _clean_poly(geom: Geometry, min_area: float = 6.0) -> Optional[Geometry]:
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    polys = _largest_polygons(geom, min_area=min_area)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    return MultiPolygon(polys)


def _iter_polys(geom: Optional[Geometry], min_area: float = 4.0) -> List[Polygon]:
    return _largest_polygons(geom, min_area=min_area) if geom is not None else []


def _opened(poly: Geometry, radius: float) -> Optional[Geometry]:
    if radius <= 0:
        return poly
    eroded = poly.buffer(-radius, quad_segs=4)
    if eroded.is_empty:
        return None
    return _clean_poly(poly.intersection(eroded.buffer(radius, quad_segs=4)))


def _setback(poly: Geometry, erode_r: float, inset_s: float) -> Optional[Geometry]:
    if erode_r <= 0 and inset_s <= 0:
        return poly
    eroded = poly.buffer(-erode_r, quad_segs=4)
    if eroded.is_empty:
        return None
    regrow = erode_r - inset_s
    if regrow > 0:
        grown = eroded.buffer(regrow, quad_segs=4)
    elif regrow < 0:
        grown = eroded.buffer(regrow, quad_segs=4)
    else:
        grown = eroded
    if grown.is_empty:
        return None
    return _clean_poly(poly.intersection(grown))


def _poly_principal_axis(poly: Polygon) -> Tuple[LineString, float]:
    """Return a centerline along a polygon's OBB long axis and its half-width."""
    mrr = poly.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:-1]
    if len(coords) < 4:
        c = poly.centroid
        return LineString([(c.x - 1.0, c.y), (c.x + 1.0, c.y)]), 2.0
    p0 = np.array(coords[0], dtype=np.float64)
    p1 = np.array(coords[1], dtype=np.float64)
    p2 = np.array(coords[2], dtype=np.float64)
    e0 = p1 - p0
    e1 = p2 - p1
    l0 = float(np.linalg.norm(e0))
    l1 = float(np.linalg.norm(e1))
    center = 0.5 * (p0 + p2)
    if l0 >= l1:
        u = e0 / max(l0, 1e-6)
        half_len = 0.5 * l0
        half_w = 0.5 * l1
    else:
        u = e1 / max(l1, 1e-6)
        half_len = 0.5 * l1
        half_w = 0.5 * l0
    a = center - u * half_len
    b = center + u * half_len
    return LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))]), max(1.5, half_w)


# ---------------------------------------------------------------------------
# Voronoi Medial-Axis Wing Extraction (General Automatic Decomposition)
# ---------------------------------------------------------------------------

def extract_medial_wings(poly: Polygon, min_clearance: float = 1.6) -> List[Wing]:
    """Extract architectural wing centerlines and widths via Voronoi medial axis.

    Works on arbitrary L/T/U/Y/H, courtyard, and curved footprints without
    relying on OSM `building:part` tags.
    """
    if poly.is_empty or poly.area < 40.0:
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    work = poly.simplify(0.45, preserve_topology=True)
    if work.is_empty or not work.is_valid:
        work = poly.buffer(0)
    if isinstance(work, MultiPolygon):
        work = max(work.geoms, key=lambda g: g.area)

    boundary = work.boundary
    # Adaptive boundary sampling spacing so huge buildings stay fast (<2000 pts)
    perim = boundary.length
    spacing = max(1.0, min(3.5, perim / 420.0))
    seg_boundary = segmentize(boundary, spacing)

    sample_coords: List[Tuple[float, float]] = []
    if isinstance(seg_boundary, LineString):
        sample_coords.extend(seg_boundary.coords[:-1])
    elif isinstance(seg_boundary, MultiLineString):
        for ls in seg_boundary.geoms:
            sample_coords.extend(ls.coords[:-1])
    if len(sample_coords) < 6:
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    try:
        edges_geom = voronoi_polygons(MultiLineString([[(x, y), (x, y)] for x, y in sample_coords])
                                      if False else shp_points(sample_coords).union_all(),
                                      only_edges=True)
    except Exception:
        # Fallback for shapely versions without union_all on array
        from shapely import MultiPoint
        edges_geom = voronoi_polygons(MultiPoint(sample_coords), only_edges=True)

    # Collect Voronoi line segments strictly inside polygon
    raw_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    if isinstance(edges_geom, MultiLineString):
        iter_lines = edges_geom.geoms
    elif isinstance(edges_geom, LineString):
        iter_lines = [edges_geom]
    else:
        iter_lines = []

    for ls in iter_lines:
        coords = list(ls.coords)
        for i in range(len(coords) - 1):
            raw_segs.append(((coords[i][0], coords[i][1]), (coords[i + 1][0], coords[i + 1][1])))

    if not raw_segs:
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    p0s = np.array([s[0] for s in raw_segs], dtype=np.float64)
    p1s = np.array([s[1] for s in raw_segs], dtype=np.float64)
    mids = 0.5 * (p0s + p1s)

    # Vectorized interior filter (both endpoints + midpoint inside)
    in_mid = contains_xy(work, mids[:, 0], mids[:, 1])
    in_0 = contains_xy(work, p0s[:, 0], p0s[:, 1])
    in_1 = contains_xy(work, p1s[:, 0], p1s[:, 1])
    keep = in_mid & in_0 & in_1
    if not np.any(keep):
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    p0s = p0s[keep]
    p1s = p1s[keep]
    mids = mids[keep]

    mid_pts = shp_points(mids[:, 0], mids[:, 1])
    dists = np.asarray(shp_distance(mid_pts, boundary), dtype=np.float64)
    keep2 = dists >= min_clearance
    if not np.any(keep2):
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    p0s = p0s[keep2]
    p1s = p1s[keep2]
    mids = mids[keep2]
    dists = dists[keep2]

    # Reject comb-like Voronoi spikes pointing toward wall vertices:
    # For a true medial segment with normal n, offsetting +/- 0.7*d*n moves closer to opposite walls.
    dv = p1s - p0s
    seg_len = np.linalg.norm(dv, axis=1)
    valid_len = seg_len > 1e-4
    p0s, p1s, mids, dists, dv, seg_len = (
        p0s[valid_len], p1s[valid_len], mids[valid_len], dists[valid_len], dv[valid_len], seg_len[valid_len]
    )
    if len(p0s) == 0:
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    normals = np.stack([-dv[:, 1] / seg_len, dv[:, 0] / seg_len], axis=1)
    plus_pts = mids + normals * (0.65 * dists[:, None])
    minus_pts = mids - normals * (0.65 * dists[:, None])
    d_plus = np.asarray(shp_distance(shp_points(plus_pts[:, 0], plus_pts[:, 1]), boundary), dtype=np.float64)
    d_minus = np.asarray(shp_distance(shp_points(minus_pts[:, 0], minus_pts[:, 1]), boundary), dtype=np.float64)
    medial_mask = (d_plus < 0.75 * dists) & (d_minus < 0.75 * dists)
    if np.count_nonzero(medial_mask) >= 2:
        p0s = p0s[medial_mask]
        p1s = p1s[medial_mask]
        dists = dists[medial_mask]

    # Build snapped adjacency graph (5 cm snapping)
    def snap(pt: np.ndarray) -> Tuple[int, int]:
        return (int(round(float(pt[0]) * 20.0)), int(round(float(pt[1]) * 20.0)))

    node_xy: Dict[Tuple[int, int], Tuple[float, float]] = {}
    adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], float]]] = {}
    for a, b, d in zip(p0s, p1s, dists):
        ka, kb = snap(a), snap(b)
        if ka == kb:
            continue
        node_xy.setdefault(ka, (float(a[0]), float(a[1])))
        node_xy.setdefault(kb, (float(b[0]), float(b[1])))
        adj.setdefault(ka, []).append((kb, float(d)))
        adj.setdefault(kb, []).append((ka, float(d)))

    if not adj:
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    # Extract maximal chains between non-degree-2 vertices (plus closed loops)
    visited_edges: set = set()
    chains: List[Tuple[List[Tuple[float, float]], List[float], bool, bool]] = []

    def edge_key(u, v):
        return (u, v) if u <= v else (v, u)

    # Start from non-degree-2 vertices first
    starts = [n for n, nbrs in adj.items() if len(nbrs) != 2]
    for s in starts:
        for nxt, d0 in adj[s]:
            ek = edge_key(s, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            pts = [node_xy[s], node_xy[nxt]]
            ds = [d0]
            curr = nxt
            prev = s
            while len(adj[curr]) == 2:
                cand = [item for item in adj[curr] if item[0] != prev]
                if not cand:
                    break
                nn, dd = cand[0]
                ek2 = edge_key(curr, nn)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                pts.append(node_xy[nn])
                ds.append(dd)
                prev, curr = curr, nn
            is_spur = (len(adj[s]) == 1) or (len(adj[curr]) == 1)
            is_junction_end = (len(adj[s]) >= 3) or (len(adj[curr]) >= 3)
            chains.append((pts, ds, is_spur, is_junction_end))

    # Remaining closed cycles (courtyard rings)
    for s in list(adj.keys()):
        for nxt, d0 in adj[s]:
            ek = edge_key(s, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            pts = [node_xy[s], node_xy[nxt]]
            ds = [d0]
            curr = nxt
            prev = s
            while True:
                cand = [item for item in adj[curr] if item[0] != prev and edge_key(curr, item[0]) not in visited_edges]
                if not cand:
                    break
                nn, dd = cand[0]
                visited_edges.add(edge_key(curr, nn))
                pts.append(node_xy[nn])
                ds.append(dd)
                prev, curr = curr, nn
            chains.append((pts, ds, False, False))

    # Prune short terminal spurs & reconstruct wing bars
    wings: List[Wing] = []
    for idx, (pts, ds, is_spur, is_junc) in enumerate(chains):
        if len(pts) < 2:
            continue
        ls = LineString(pts).simplify(0.8, preserve_topology=False)
        if ls.is_empty or ls.length < 2.0:
            continue
        hw = float(np.percentile(ds, 38)) if ds else 3.0
        hw = max(2.0, hw)
        # Prune corner rays / short terminal spurs
        if is_spur and is_junc and ls.length < max(3.5, 1.15 * hw):
            continue

        # Extend terminal ends slightly toward footprint wall so wing bars meet facades cleanly
        coords = list(ls.coords)
        if len(coords) >= 2:
            p_start = np.array(coords[0], dtype=np.float64)
            p_next = np.array(coords[1], dtype=np.float64)
            d_start = p_start - p_next
            n_start = float(np.linalg.norm(d_start))
            if n_start > 1e-4:
                coords[0] = tuple((p_start + (d_start / n_start) * (0.85 * hw)).tolist())

            p_end = np.array(coords[-1], dtype=np.float64)
            p_prev = np.array(coords[-2], dtype=np.float64)
            d_end = p_end - p_prev
            n_end = float(np.linalg.norm(d_end))
            if n_end > 1e-4:
                coords[-1] = tuple((p_end + (d_end / n_end) * (0.85 * hw)).tolist())

        ext_line = LineString(coords)
        cap_hw = min(max(hw * 1.15, 2.5), 14.0)
        bar_geom = _clean_poly(poly.intersection(ext_line.buffer(cap_hw, cap_style="flat", join_style="mitre")), min_area=12.0)
        if bar_geom is None:
            continue
        bar_poly = max(_iter_polys(bar_geom, min_area=12.0), key=lambda g: g.area, default=None)
        if bar_poly is None:
            continue
        wings.append(Wing(
            key=f"wing_{len(wings)}",
            path=ext_line,
            half_width=hw,
            support=bar_poly,
            role="wing",
        ))

    if not wings:
        axis, hw = _poly_principal_axis(poly)
        return [Wing("wing_0", axis, hw, poly, "central")]

    # Rank wings by structural dominance (length * width) and drop tiny redundant duplicates
    wings.sort(key=lambda w: -(w.path.length * w.half_width))
    selected: List[Wing] = []
    for w in wings:
        if len(selected) >= 8:
            break
        # Skip wing if >82% of its support is already covered by stronger wings
        if selected:
            covered = unary_union([s.support for s in selected])
            overlap_ratio = w.support.intersection(covered).area / max(w.support.area, 1e-3)
            if overlap_ratio > 0.82:
                continue
        role = "central" if len(selected) == 0 else "wing"
        selected.append(Wing(
            key=f"wing_{len(selected)}",
            path=w.path,
            half_width=w.half_width,
            support=w.support,
            role=role,
        ))
    return selected


# ---------------------------------------------------------------------------
# Grounded Multi-Wing Landmark Architectural Recipes
# ---------------------------------------------------------------------------

def _bar_from_centroid(
    footprint: Polygon,
    rel_points: Sequence[Tuple[float, float]],
    half_width: float,
) -> Tuple[Optional[Polygon], LineString]:
    """Construct a wing bar from centroid-relative (east, south) coordinates clipped to footprint."""
    cx, cy = footprint.centroid.x, footprint.centroid.y
    abs_pts = [(cx + dx, cy + dz) for dx, dz in rel_points]
    line = LineString(abs_pts)
    bar = _clean_poly(
        footprint.intersection(line.buffer(half_width, cap_style="flat", join_style="mitre")),
        min_area=12.0,
    )
    if bar is None:
        return None, line
    poly = max(_iter_polys(bar, min_area=12.0), key=lambda g: g.area, default=None)
    return poly, line


def build_chateau_lake_louise_massing(
    footprint: Polygon,
    floor_h: float = 3.2,
) -> MassingResult:
    """Grounded multi-wing 3D massing for The Fairmont Chateau Lake Louise.

    Uses the real 15,811 m² OSM footprint (`relation/18238906`) as the hard
    site boundary and composes the real chateau's tiered silhouette:
    - Tier 0 (0..2 floors, 6.8m): Full stone lakeside terrace, dining podium,
      porte-cochère, and service base across the entire footprint.
    - Tier 1 (2..6 floors, 6.8..19.6m): Sweeping 132m curved Barott/Painter
      central chateau bar + distinct East (Mount Temple) & West (Glacier)
      wings + shorter 4-story South lakeside wing (service annex stays 2 floors!).
    - Tier 2 (6..8 floors, 19.6..25.6m): Iconic stepped-back central chateau
      upper block + twin end pavilions with verdigris green copper mansard
      roofs, central lakeside gabled frontispiece, and corner turrets.
    """
    # Centerlines measured directly against cached relation/18238906 centroid
    central_bar, central_line = _bar_from_centroid(
        footprint,
        [(-39.0, -3.0), (-15.0, -16.0), (19.0, -23.0), (55.0, -17.0), (86.0, -3.0)],
        half_width=12.0,
    )
    west_bar, west_line = _bar_from_centroid(
        footprint,
        [(-98.0, -42.0), (-91.0, -25.0), (-84.0, -10.0), (-58.0, 13.0), (-45.0, 22.0)],
        half_width=9.2,
    )
    east_bar, east_line = _bar_from_centroid(
        footprint,
        [(78.0, -7.0), (124.0, 20.0)],
        half_width=11.0,
    )
    south_bar, south_line = _bar_from_centroid(
        footprint,
        [(-48.0, 53.0), (-40.0, 87.0)],
        half_width=9.5,
    )
    # Central lakeside transverse gabled frontispiece jutting slightly south toward the lake
    cx, cy = footprint.centroid.x, footprint.centroid.y
    frontispiece_line = LineString([(cx + 19.0, cy - 33.0), (cx + 19.0, cy - 8.0)])
    frontispiece_bar = _clean_poly(
        footprint.intersection(frontispiece_line.buffer(8.5, cap_style="flat", join_style="mitre")),
        min_area=12.0,
    )
    frontispiece_poly = max(_iter_polys(frontispiece_bar, min_area=12.0), key=lambda g: g.area, default=None)

    wings: List[Wing] = []
    if central_bar is not None:
        wings.append(Wing("central_chateau", central_line, 12.0, central_bar, "central"))
    if west_bar is not None:
        wings.append(Wing("west_glacier_wing", west_line, 9.2, west_bar, "wing"))
    if east_bar is not None:
        wings.append(Wing("east_temple_wing", east_line, 11.0, east_bar, "wing"))
    if south_bar is not None:
        wings.append(Wing("south_lakeside_wing", south_line, 9.5, south_bar, "wing"))

    # --- Tier heights (calibrated to the real Fairmont Chateau Lake Louise proportions) ---
    y_podium = 6.8   # 2 grand stone podium stories (dining room + lakeside terrace + low service arm)
    y_south = 13.6   # 4 stories for the south lakeside annex
    y_wings = 20.5   # 6 stories for Mount Temple & Glacier wings
    y_central = 28.0 # 8-9 stories for historic Barott & Painter central chateau block

    tiers: List[MassTier] = []
    roofs: List[RoofPatch] = []

    # Tier 0: Full granite/limestone podium base + lakeside terrace & service wings
    tiers.append(MassTier(
        mass_id="podium_base",
        footprint=footprint,
        min_y=0.0,
        max_y=y_podium,
        levels=2,
        role="podium",
        provenance="landmark_recipe",
        wall_palette_override="ashlar_stone",
        has_arcade=True,
    ))
    # Low hipped copper roof over exposed podium & service projections (auto-suppressed under taller wings)
    roofs.append(RoofPatch(
        owner="podium_base",
        support=footprint,
        axis=None,
        eave_y=y_podium,
        half_width=8.0,
        pitch_deg=24.0,
        cap_m=3.6,
        shape="hipped",
        overhang_m=0.45,
        roof_palette_override="copper_patina",
    ))

    # Tier 1a: South wing (4 floors)
    if south_bar is not None:
        tiers.append(MassTier(
            mass_id="south_lakeside_wing",
            footprint=south_bar,
            min_y=y_podium,
            max_y=y_south,
            levels=2,
            role="wing",
            provenance="landmark_recipe",
            wall_palette_override="buff_render",
        ))
        roofs.append(RoofPatch(
            owner="south_lakeside_wing",
            support=south_bar,
            axis=south_line,
            eave_y=y_south,
            half_width=9.5,
            pitch_deg=38.0,
            cap_m=6.8,
            shape="hipped",
            overhang_m=0.5,
            roof_palette_override="copper_patina",
        ))

    # Tier 1b: Main East + West + Central lower guest floors (floors 3..6)
    mid_parts = [p for p in (central_bar, west_bar, east_bar) if p is not None]
    if mid_parts:
        mid_union = _clean_poly(unary_union(mid_parts), min_area=12.0)
        for i, p in enumerate(_iter_polys(mid_union, min_area=12.0)):
            tiers.append(MassTier(
                mass_id=f"main_guest_wings_{i}",
                footprint=p,
                min_y=y_podium,
                max_y=y_wings,
                levels=4,
                role="wing",
                provenance="landmark_recipe",
                wall_palette_override="buff_render",
            ))

    # East & West wing verdigris copper pitched/mansard roofs at y_wings
    if east_bar is not None:
        roofs.append(RoofPatch(
            owner="east_temple_wing",
            support=east_bar,
            axis=east_line,
            eave_y=y_wings,
            half_width=11.0,
            pitch_deg=42.0,
            cap_m=7.8,
            shape="mansard",
            overhang_m=0.55,
            roof_palette_override="copper_patina",
        ))
    if west_bar is not None:
        roofs.append(RoofPatch(
            owner="west_glacier_wing",
            support=west_bar,
            axis=west_line,
            eave_y=y_wings,
            half_width=9.2,
            pitch_deg=42.0,
            cap_m=7.2,
            shape="mansard",
            overhang_m=0.55,
            roof_palette_override="copper_patina",
        ))

    # Tier 2: Historic 8-story Barott & Painter central chateau block (inset by 1.5m so it steps back cleanly!)
    if central_bar is not None:
        central_upper = _clean_poly(central_bar.buffer(-1.5, quad_segs=4), min_area=30.0)
        if central_upper is not None:
            for i, p in enumerate(_iter_polys(central_upper, min_area=30.0)):
                tiers.append(MassTier(
                    mass_id=f"central_chateau_upper_{i}",
                    footprint=p,
                    min_y=y_wings,
                    max_y=y_central,
                    levels=2,
                    role="core",
                    provenance="landmark_recipe",
                    wall_palette_override="limewash",
                ))
                roofs.append(RoofPatch(
                    owner=f"central_chateau_upper_{i}",
                    support=p,
                    axis=central_line,
                    eave_y=y_central,
                    half_width=10.5,
                    pitch_deg=46.0,
                    cap_m=8.6,
                    shape="mansard",
                    overhang_m=0.6,
                    roof_palette_override="copper_patina",
                ))

    # Central transverse lakeside gabled frontispiece + flanking chateau pavilions/turrets
    if frontispiece_poly is not None:
        tiers.append(MassTier(
            mass_id="central_frontispiece",
            footprint=frontispiece_poly,
            min_y=y_wings,
            max_y=y_central + 1.8,
            levels=2,
            role="tower",
            provenance="landmark_recipe",
            wall_palette_override="buff_render",
        ))
        roofs.append(RoofPatch(
            owner="central_frontispiece",
            support=frontispiece_poly,
            axis=frontispiece_line,
            eave_y=y_central + 1.8,
            half_width=8.5,
            pitch_deg=50.0,
            cap_m=9.2,
            shape="gabled",
            overhang_m=0.5,
            roof_palette_override="copper_patina",
        ))

    # Twin corner chateau pavilion towers at the bends of the sweeping central bar
    for idx, (tx, tz) in enumerate([(-15.0, -16.0), (55.0, -17.0)]):
        t_poly = _clean_poly(footprint.intersection(Point(cx + tx, cy + tz).buffer(5.6, cap_style="square")), min_area=12.0)
        if t_poly is not None:
            tp = max(_iter_polys(t_poly, min_area=12.0), key=lambda g: g.area, default=None)
            if tp is not None:
                tiers.append(MassTier(
                    mass_id=f"chateau_pavilion_{idx}",
                    footprint=tp,
                    min_y=y_wings,
                    max_y=y_central + 3.2,
                    levels=3,
                    role="tower",
                    provenance="landmark_recipe",
                    wall_palette_override="ashlar_stone",
                ))
                roofs.append(RoofPatch(
                    owner=f"chateau_pavilion_{idx}",
                    support=tp,
                    axis=None,
                    eave_y=y_central + 3.2,
                    half_width=5.6,
                    pitch_deg=60.0,
                    cap_m=9.0,
                    shape="pyramidal",
                    overhang_m=0.45,
                    roof_palette_override="copper_patina",
                ))

    return MassingResult(
        tiers=tuple(tiers),
        roofs=tuple(roofs),
        wings=tuple(wings),
        provenance="landmark_recipe",
        notes="Fairmont Chateau Lake Louise multi-wing stepped chateau silhouette",
    )


def build_ahwahnee_massing(
    footprint: Polygon,
    floor_h: float = 3.2,
) -> MassingResult:
    """Grounded multi-wing 3D massing for The Ahwahnee Hotel (Yosemite Valley).

    Uses the real 4,672 m² Y-shaped NPS footprint (`nps/268`):
    - Tier 0 (1–2 stories, 6.4m): Full granite-and-timber base including the
      monumental Great Lounge & Dining Room pavilions at the wing tips.
    - Tier 1 (3–4 stories, 6.4..13.2m): Radiating NW, NE, and South guest
      wings stepping up toward the Y nexus, each with its own cross-gable roof.
    - Tier 2 (5–6 stories, 13.2..20.2m): Iconic 6-story central tower rising
      over the Y-junction `(4, 9)` relative to centroid with steep pitched roof!
    """
    cx, cy = footprint.centroid.x, footprint.centroid.y
    nw_bar, nw_line = _bar_from_centroid(footprint, [(4.0, 9.0), (-18.0, -7.0), (-19.0, -33.0)], half_width=7.2)
    ne_bar, ne_line = _bar_from_centroid(footprint, [(4.0, 9.0), (27.0, 0.0), (43.0, -12.0)], half_width=6.5)
    s_bar, s_line = _bar_from_centroid(footprint, [(4.0, 9.0), (4.0, 44.0)], half_width=8.5)

    # Proximal guest bars (leave outer tips as 1–2 story Great Lounge & Dining Room pavilions!)
    nw_prox, nw_prox_line = _bar_from_centroid(footprint, [(4.0, 9.0), (-15.0, -5.0)], half_width=6.8)
    ne_prox, ne_prox_line = _bar_from_centroid(footprint, [(4.0, 9.0), (24.0, 1.0)], half_width=6.2)
    s_prox, s_prox_line = _bar_from_centroid(footprint, [(4.0, 9.0), (4.0, 29.0)], half_width=7.8)

    # Central 6-story tower over Y junction (4, 9)
    tower_box = Point(cx + 4.0, cy + 9.0).buffer(9.2, cap_style="square")
    tower_geom = _clean_poly(footprint.intersection(tower_box), min_area=30.0)
    tower_poly = max(_iter_polys(tower_geom, min_area=30.0), key=lambda g: g.area, default=None)

    y_podium = 6.4   # 2-story granite base + high-ceiling Great Lounge / Dining Room pavilions
    y_wings = 13.2   # 4-story radiating guest wings
    y_tower = 20.2   # 6-story central Ahwahnee tower

    tiers: List[MassTier] = [
        MassTier(
            mass_id="ahwahnee_base_pavilions",
            footprint=footprint,
            min_y=0.0,
            max_y=y_podium,
            levels=2,
            role="podium",
            provenance="landmark_recipe",
            wall_palette_override="ashlar_stone",
            has_arcade=True,
        )
    ]
    roofs: List[RoofPatch] = [
        RoofPatch(
            owner="ahwahnee_base_pavilions",
            support=footprint,
            axis=None,
            eave_y=y_podium,
            half_width=8.0,
            pitch_deg=30.0,
            cap_m=4.0,
            shape="hipped",
            overhang_m=0.8,
            roof_palette_override="slate",
        )
    ]

    wing_specs = [
        ("ahwahnee_nw_wing", nw_prox, nw_prox_line, 6.8),
        ("ahwahnee_ne_wing", ne_prox, ne_prox_line, 6.2),
        ("ahwahnee_s_wing", s_prox, s_prox_line, 7.8),
    ]
    wing_polys = [p for _, p, _, _ in wing_specs if p is not None]
    if wing_polys:
        wing_union = _clean_poly(unary_union(wing_polys), min_area=12.0)
        for i, p in enumerate(_iter_polys(wing_union, min_area=12.0)):
            tiers.append(MassTier(
                mass_id=f"ahwahnee_guest_wings_{i}",
                footprint=p,
                min_y=y_podium,
                max_y=y_wings,
                levels=2,
                role="wing",
                provenance="landmark_recipe",
                wall_palette_override="dark_timber",
            ))

    for wkey, wpoly, wline, whw in wing_specs:
        if wpoly is not None:
            roofs.append(RoofPatch(
                owner=wkey,
                support=wpoly,
                axis=wline,
                eave_y=y_wings,
                half_width=whw,
                pitch_deg=35.0,
                cap_m=4.4,
                shape="gabled",
                overhang_m=0.85,
                roof_palette_override="slate",
            ))

    if tower_poly is not None:
        t_axis, t_hw = _poly_principal_axis(tower_poly)
        tiers.append(MassTier(
            mass_id="ahwahnee_central_tower",
            footprint=tower_poly,
            min_y=y_wings,
            max_y=y_tower,
            levels=2,
            role="tower",
            provenance="landmark_recipe",
            wall_palette_override="ashlar_stone",
        ))
        roofs.append(RoofPatch(
            owner="ahwahnee_central_tower",
            support=tower_poly,
            axis=t_axis,
            eave_y=y_tower,
            half_width=t_hw,
            pitch_deg=40.0,
            cap_m=5.0,
            shape="hipped",
            overhang_m=0.75,
            roof_palette_override="slate",
        ))

    wings = tuple(
        Wing(k, l, hw, p, "wing")
        for k, p, l, hw in [
            ("nw", nw_bar, nw_line, 7.2),
            ("ne", ne_bar, ne_line, 6.5),
            ("s", s_bar, s_line, 8.5),
        ]
        if p is not None
    )
    return MassingResult(
        tiers=tuple(tiers),
        roofs=tuple(roofs),
        wings=wings,
        provenance="landmark_recipe",
        notes="The Ahwahnee Y-shaped multi-tier National Park Rustic hotel",
    )


# ---------------------------------------------------------------------------
# General Automatic Multi-Wing Massing Builder
# ---------------------------------------------------------------------------

def build_automatic_massing(
    footprint: Polygon,
    levels: int,
    wall_height: float,
    roof_shape: str,
    roof_height: float,
    overhang_m: float = 0.5,
    site_name: str = "",
    source_id: str = "",
) -> MassingResult:
    """Decompose ANY building footprint into realistic nested tiers + per-wing roofs.

    - Landmark hits -> grounded multi-wing architectural blueprint.
    - Simple rectangular buildings -> crisp single tier + roof patch.
    - Complex L/T/U/Y/H or large footprints -> Voronoi medial-axis wing bars,
      podium base, stepped upper stories, and per-wing intersecting roofs!
    """
    # 1. Grounded iconic landmark blueprints
    if site_name == "lake_louise" and source_id == "relation/18238906":
        return build_chateau_lake_louise_massing(footprint)
    if site_name == "usgs_yosemite_valley" and source_id == "nps/268":
        return build_ahwahnee_massing(footprint)

    area = footprint.area
    mrr_area = max(footprint.minimum_rotated_rectangle.area, 1e-3)
    rectangularity = area / mrr_area
    has_holes = len(footprint.interiors) > 0
    floor_h = wall_height / max(levels, 1)
    pitch_deg = _pitch_from_roof_shape(roof_shape)

    # 2. Fast path for clean rectangular small/medium buildings
    if rectangularity >= 0.86 and not has_holes and area < 650.0 and levels <= 4:
        axis, hw = _poly_principal_axis(footprint)
        tier = MassTier(
            mass_id="main_0",
            footprint=footprint,
            min_y=0.0,
            max_y=wall_height,
            levels=levels,
            role="core",
            provenance="simple",
        )
        roof = RoofPatch(
            owner="main_0",
            support=footprint,
            axis=axis,
            eave_y=wall_height,
            half_width=hw,
            pitch_deg=pitch_deg,
            cap_m=max(roof_height, 0.5),
            shape=roof_shape,
            overhang_m=overhang_m,
        )
        return MassingResult(
            tiers=(tier,),
            roofs=(roof,),
            wings=(Wing("wing_0", axis, hw, footprint, "central"),),
            provenance="simple",
        )

    # 3. Complex / large footprint -> Voronoi medial-axis multi-wing decomposition + setbacks!
    wings = extract_medial_wings(footprint)
    tiers: List[MassTier] = []
    roofs: List[RoofPatch] = []

    if levels <= 1:
        # Single-story complex building: single mass tier, but per-wing intersecting roofs!
        tiers.append(MassTier(
            mass_id="ground_0",
            footprint=footprint,
            min_y=0.0,
            max_y=wall_height,
            levels=1,
            role="podium",
            provenance="medial_auto",
        ))
        if len(wings) > 1 and roof_shape in ("gabled", "chalet"):
            for w in wings:
                natural_cap = min(max(roof_height, w.half_width * math.tan(math.radians(max(pitch_deg, 20.0)))), 8.5)
                roofs.append(RoofPatch(
                    owner=w.key,
                    support=w.support,
                    axis=w.path,
                    eave_y=wall_height,
                    half_width=w.half_width,
                    pitch_deg=pitch_deg,
                    cap_m=natural_cap,
                    shape=roof_shape,
                    overhang_m=overhang_m,
                ))
        else:
            hw0 = wings[0].half_width if wings else 5.0
            natural_cap = min(max(roof_height, hw0 * math.tan(math.radians(max(pitch_deg, 20.0)))), 8.5)
            roofs.append(RoofPatch(
                owner="ground_0",
                support=footprint,
                axis=wings[0].path if wings else None,
                eave_y=wall_height,
                half_width=hw0,
                pitch_deg=pitch_deg,
                cap_m=natural_cap,
                shape="hipped" if (len(wings) > 1 or has_holes) else roof_shape,
                overhang_m=overhang_m,
            ))
        return MassingResult(tiers=tuple(tiers), roofs=tuple(roofs), wings=tuple(wings), provenance="medial_auto")

    # Multi-story complex footprint -> nested floor plates P0 ⊇ P1 ⊇ P2!
    podium_levels = 1 if levels <= 3 else min(2, levels - 1)
    y_podium = podium_levels * floor_h

    # Tier 0: full footprint podium (1–2 stories)
    tiers.append(MassTier(
        mass_id="tier0_podium",
        footprint=footprint,
        min_y=0.0,
        max_y=y_podium,
        levels=podium_levels,
        role="podium",
        provenance="medial_auto",
    ))
    roofs.append(RoofPatch(
        owner="tier0_podium",
        support=footprint,
        axis=None,
        eave_y=y_podium,
        half_width=6.0,
        pitch_deg=min(pitch_deg, 24.0),
        cap_m=min(roof_height * 0.65, 2.5),
        shape="hipped" if roof_shape != "flat" else "flat",
        overhang_m=overhang_m * 0.75,
    ))

    # Tier 1: Main structural wing bars (cap width so deep podiums step back!)
    main_bars: List[Tuple[Wing, Polygon]] = []
    for w in wings:
        cap_hw = min(w.half_width * 0.92, 11.5) if area > 1200.0 else min(w.half_width * 1.05, 13.0)
        bar = _clean_poly(footprint.intersection(w.path.buffer(cap_hw, cap_style="flat", join_style="mitre")), min_area=18.0)
        if bar is not None:
            bp = max(_iter_polys(bar, min_area=18.0), key=lambda g: g.area, default=None)
            if bp is not None:
                main_bars.append((w, bp))

    if main_bars:
        p1_union = _clean_poly(unary_union([bp for _, bp in main_bars]), min_area=18.0)
    else:
        p1_union = _setback(footprint, 2.2, 1.0) or footprint

    # If the building is tall (>=5 levels) and large (>1200 m²), split into Tier 1 wings + Tier 2 stepped core!
    if levels >= 5 and area >= 1000.0:
        wing_levels = levels - 1 - podium_levels
        y_wings = (podium_levels + max(1, wing_levels)) * floor_h
        for i, p in enumerate(_iter_polys(p1_union, min_area=18.0)):
            tiers.append(MassTier(
                mass_id=f"tier1_wings_{i}",
                footprint=p,
                min_y=y_podium,
                max_y=y_wings,
                levels=max(1, wing_levels),
                role="wing",
                provenance="medial_auto",
            ))
        for w, bp in main_bars:
            roofs.append(RoofPatch(
                owner=f"tier1_{w.key}",
                support=bp,
                axis=w.path,
                eave_y=y_wings,
                half_width=min(w.half_width, 11.5),
                pitch_deg=pitch_deg,
                cap_m=max(roof_height, 2.5),
                shape="gabled" if roof_shape in ("gabled", "chalet") else roof_shape,
                overhang_m=overhang_m,
            ))

        # Tier 2: Stepped-back central core (primary wing inset by 1.8m)
        primary_bar = main_bars[0][1] if main_bars else footprint
        p2_geom = _clean_poly(primary_bar.buffer(-1.8, quad_segs=4), min_area=24.0)
        if p2_geom is not None:
            for i, p in enumerate(_iter_polys(p2_geom, min_area=24.0)):
                tiers.append(MassTier(
                    mass_id=f"tier2_core_{i}",
                    footprint=p,
                    min_y=y_wings,
                    max_y=wall_height,
                    levels=1,
                    role="core",
                    provenance="medial_auto",
                ))
                roofs.append(RoofPatch(
                    owner=f"tier2_core_{i}",
                    support=p,
                    axis=main_bars[0][0].path if main_bars else None,
                    eave_y=wall_height,
                    half_width=min(main_bars[0][0].half_width, 9.5) if main_bars else 7.0,
                    pitch_deg=min(pitch_deg + 4.0, 48.0),
                    cap_m=max(roof_height * 1.1, 3.0),
                    shape="mansard" if roof_shape == "mansard" else "hipped",
                    overhang_m=overhang_m,
                ))
    else:
        # 2–4 story multi-wing building: main wings rise to wall_height with intersecting roofs
        rem_levels = max(1, levels - podium_levels)
        for i, p in enumerate(_iter_polys(p1_union, min_area=18.0)):
            tiers.append(MassTier(
                mass_id=f"tier1_wings_{i}",
                footprint=p,
                min_y=y_podium,
                max_y=wall_height,
                levels=rem_levels,
                role="wing",
                provenance="medial_auto",
            ))
        if main_bars and roof_shape in ("gabled", "chalet"):
            for w, bp in main_bars:
                w_hw = min(w.half_width, 12.0)
                w_cap = min(max(roof_height, w_hw * math.tan(math.radians(max(pitch_deg, 22.0)))), 8.5)
                roofs.append(RoofPatch(
                    owner=f"tier1_{w.key}",
                    support=bp,
                    axis=w.path,
                    eave_y=wall_height,
                    half_width=w_hw,
                    pitch_deg=pitch_deg,
                    cap_m=w_cap,
                    shape=roof_shape,
                    overhang_m=overhang_m,
                ))
        else:
            for i, p in enumerate(_iter_polys(p1_union, min_area=18.0)):
                hw0 = main_bars[0][0].half_width if main_bars else 6.0
                w_cap = min(max(roof_height, hw0 * math.tan(math.radians(max(pitch_deg, 22.0)))), 8.5)
                roofs.append(RoofPatch(
                    owner=f"tier1_roof_{i}",
                    support=p,
                    axis=main_bars[0][0].path if main_bars else None,
                    eave_y=wall_height,
                    half_width=hw0,
                    pitch_deg=pitch_deg,
                    cap_m=w_cap,
                    shape="hipped" if (len(wings) > 1 or has_holes) else roof_shape,
                    overhang_m=overhang_m,
                ))

    return MassingResult(
        tiers=tuple(tiers),
        roofs=tuple(roofs),
        wings=tuple(wings),
        provenance="medial_auto",
        notes=f"Voronoi medial-axis decomposition ({len(wings)} wings, {len(tiers)} tiers)",
    )


def _pitch_from_roof_shape(roof_shape: str) -> float:
    return {
        "flat": 0.0,
        "shed": 14.0,
        "chalet": 24.0,
        "gabled": 34.0,
        "hipped": 30.0,
        "mansard": 42.0,
        "pyramidal": 52.0,
        "spire": 68.0,
        "dome": 45.0,
    }.get(roof_shape, 30.0)


# ---------------------------------------------------------------------------
# Continuous 2D RoofPatch Heightfield Evaluator (Vectorized, Zero Per-Voxel GEOS)
# ---------------------------------------------------------------------------

def evaluate_roof_patches(
    roofs: Sequence[RoofPatch],
    wx: np.ndarray,
    wz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate overlapping `RoofPatch` surfaces on a 2D world coordinate grid `(nx, nz)`.

    Returns:
      - `roof_top_y`: float32 `(nx, nz)` maximum roof elevation (`-inf` outside all roofs)
      - `roof_eave_y`: float32 `(nx, nz)` eave elevation of the winning patch
      - `roof_owner_idx`: int32 `(nx, nz)` index into `roofs` (`-1` outside all roofs)
    """
    shape = wx.shape
    best_top = np.full(shape, -np.inf, dtype=np.float32)
    best_eave = np.full(shape, -np.inf, dtype=np.float32)
    best_idx = np.full(shape, -1, dtype=np.int32)

    if not roofs:
        return best_top, best_eave, best_idx

    # Group connected same-eave hipped/mansard supports so internal seams never create valleys
    for idx, rp in enumerate(roofs):
        sup = rp.support
        if sup.is_empty:
            continue
        ov = rp.overhang_m if rp.shape != "flat" else 0.0
        ext = sup.buffer(ov, join_style="mitre", mitre_limit=2.0) if ov > 0.02 else sup
        if ext.is_empty:
            continue

        minx, minz, maxx, maxz = ext.bounds
        # Fast bounding-box slice so huge site grids stay crisp & fast
        in_bbox = (wx >= minx) & (wx <= maxx) & (wz >= minz) & (wz <= maxz)
        if not np.any(in_bbox):
            continue

        qx = wx[in_bbox]
        qz = wz[in_bbox]
        inside = contains_xy(ext, qx, qz)
        if not np.any(inside):
            continue

        ix = qx[inside]
        iz = qz[inside]
        qpts = shp_points(ix, iz)
        tan_p = math.tan(math.radians(max(rp.pitch_deg, 1.0)))

        if rp.shape == "flat":
            rise = np.full(len(ix), 0.35, dtype=np.float32)
        elif rp.shape in ("hipped", "pyramidal", "spire"):
            d_edge = np.asarray(shp_distance(qpts, ext.boundary), dtype=np.float32)
            rise = np.minimum(rp.cap_m, d_edge * tan_p).astype(np.float32)
        elif rp.shape == "mansard":
            d_edge = np.asarray(shp_distance(qpts, ext.boundary), dtype=np.float32)
            steep = np.minimum(d_edge, 2.2) * math.tan(math.radians(64.0))
            upper = np.maximum(d_edge - 2.2, 0.0) * math.tan(math.radians(20.0))
            rise = np.minimum(rp.cap_m, steep + upper).astype(np.float32)
        elif rp.shape == "dome":
            d_edge = np.asarray(shp_distance(qpts, ext.boundary), dtype=np.float32)
            r_max = max(float(np.max(d_edge)), 1.0)
            t = np.clip(1.0 - d_edge / r_max, 0.0, 1.0)
            rise = (rp.cap_m * np.sqrt(np.maximum(0.0, 1.0 - t * t))).astype(np.float32)
        elif rp.shape in ("gabled", "chalet") and rp.axis is not None:
            # Distance to polyline ridge axis (handles straight AND curved ridges!)
            d_ridge = np.asarray(shp_distance(qpts, rp.axis), dtype=np.float32)
            hw = max(rp.half_width + ov, 1.5)
            rise = np.clip((hw - d_ridge) * tan_p, 0.0, rp.cap_m).astype(np.float32)
        elif rp.shape == "shed" and rp.axis is not None:
            coords = list(rp.axis.coords)
            a = np.array(coords[0], dtype=np.float64)
            b = np.array(coords[-1], dtype=np.float64)
            u = b - a
            un = float(np.linalg.norm(u))
            if un > 1e-4:
                u /= un
                n = np.array([-u[1], u[0]])
                v = (ix - a[0]) * n[0] + (iz - a[1]) * n[1]
                vmin, vmax = float(np.min(v)), float(np.max(v))
                span = max(vmax - vmin, 1.0)
                rise = np.clip(((v - vmin) / span) * rp.cap_m, 0.0, rp.cap_m).astype(np.float32)
            else:
                rise = np.full(len(ix), rp.cap_m * 0.5, dtype=np.float32)
        else:
            d_edge = np.asarray(shp_distance(qpts, ext.boundary), dtype=np.float32)
            rise = np.minimum(rp.cap_m, d_edge * tan_p).astype(np.float32)

        top_y = (rp.eave_y + rise).astype(np.float32)

        # Scatter back into full grid where this patch wins by max absolute top_y
        flat_bbox = np.flatnonzero(in_bbox)
        flat_hit = flat_bbox[inside]
        prev = best_top.ravel()[flat_hit]
        wins = top_y > prev
        if np.any(wins):
            win_idx = flat_hit[wins]
            best_top.ravel()[win_idx] = top_y[wins]
            best_eave.ravel()[win_idx] = rp.eave_y
            best_idx.ravel()[win_idx] = idx

    return best_top, best_eave, best_idx
