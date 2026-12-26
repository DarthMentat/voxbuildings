"""Focused regression tests for the `voxbuildings` multi-wing + 3DGS + VoxWorld pipeline."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile

import numpy as np
from shapely.geometry import LineString, Polygon

try:
    import pytest
except ImportError:  # pragma: no cover - allow `python tests/test_pipeline.py` without dev extras
    pytest = None

from voxbuildings.dsl import compile_architecture_plan
from voxbuildings.export_bld import VOXBLD_MAGIC, export_bld
from voxbuildings.export_vox import export_vox
from voxbuildings.graph import build_canonical_graph
from voxbuildings.ingest_3d import (
    distill_3d_to_massing,
    distill_ndsm_to_massing,
    load_point_cloud,
    validate_lidar_distillation,
    write_synthetic_gsplat_ply,
)
from voxbuildings.massing import (
    build_automatic_massing,
    build_chateau_lake_louise_massing,
    build_ahwahnee_massing,
)
from voxbuildings.palette import verify_palette_water_safety
from voxbuildings.sites import create_standalone_site, list_all_sites, load_site
from voxbuildings.sources import RawBuildingFeature, SourceBundle, fetch_site_bundle
from voxbuildings.voxelize import voxelize_local_grid, voxelize_world_bricks

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def _skipif(condition: bool, reason: str):
    """Apply pytest.mark.skipif when pytest is installed, and tag for direct script execution."""
    def _decorate(fn):
        if condition:
            fn._skip_reason = reason
        if pytest is not None:
            return pytest.mark.skipif(condition, reason=reason)(fn)
        return fn
    return _decorate


def _has_voxworld_checkout() -> bool:
    try:
        return len(list_all_sites()) == 15
    except Exception:
        return False


def _has_voxworld_site_cache(site_name: str, *, full_dem: bool = False) -> bool:
    try:
        site = load_site(site_name)
        if not site.dem_path or not site.dem_path.is_file():
            return False
        fetch_site_bundle(site, CACHE_DIR, full_dem=full_dem, offline=True)
        return True
    except Exception:
        return False


def _requires_voxworld_site(site_name: str, *, full_dem: bool = False):
    ok = _has_voxworld_site_cache(site_name, full_dem=full_dem)
    return _skipif(
        not ok,
        reason=f"Requires local VoxWorld DEM and offline GIS cache for '{site_name}'",
    )


def _make_standalone_chalet_record():
    """Build a realistic alpine chalet BuildingRecord with zero VoxWorld or network files."""
    site = create_standalone_site(name="standalone_alps", lat=46.5935, lon=7.9091, radius_m=150.0)
    dem = site.open_terrain()
    poly = Polygon([(-6.0, -4.5), (6.0, -4.5), (6.0, 4.5), (-6.0, 4.5), (-6.0, -4.5)])
    feat = RawBuildingFeature(
        source_id="way/synthetic_chalet",
        source="osm",
        kind="chalet",
        geometry=poly,
        tags={
            "building": "chalet",
            "building:levels": "2",
            "roof:shape": "gabled",
            "roof:material": "slate",
        },
    )
    bundle = SourceBundle(
        site=site,
        buildings=[feat],
        parts=[],
        roads=[LineString([(-20.0, 12.0), (20.0, 12.0)])],
        entrances=[],
        provenance={"synthetic": True},
    )
    return build_canonical_graph(bundle, dem)[0], dem


def test_palette_water_safety() -> None:
    issues = verify_palette_water_safety()
    assert issues == [], f"Water-safety violations: {issues}"


@_skipif(not _has_voxworld_checkout(), reason="Requires local VoxWorld checkout")
def test_all_15_sites_registered() -> None:
    sites = list_all_sites()
    assert len(sites) == 15
    names = {s.name for s in sites}
    assert {"lake_louise", "swiss_lauterbrunnen", "usgs_yosemite_valley"} <= names


@_requires_voxworld_site("lake_louise")
def test_chateau_lake_louise_is_tiered_not_flat_extrusion() -> None:
    """Critical regression: Chateau Lake Louise's highest floor must NEVER resemble its full 2D footprint!"""
    site = load_site("lake_louise")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, offline=True)
    recs = build_canonical_graph(bundle, dem)
    chateau = next(r for r in recs if r.building_id == "relation/18238906")

    massing = build_chateau_lake_louise_massing(chateau.footprint)
    assert len(massing.tiers) >= 4
    assert len(massing.roofs) >= 4

    full_area = chateau.footprint.area
    max_y = max(t.max_y for t in massing.tiers)
    top_area = sum(t.footprint.area for t in massing.tiers if t.max_y >= max_y - 3.0)
    assert top_area < full_area * 0.45, (
        f"Top tier area {top_area:.0f}m2 is too close to full footprint {full_area:.0f}m2 (cake extrusion!)"
    )

    plan = compile_architecture_plan(chateau)
    assert plan.massing_provenance == "landmark_recipe"
    assert len(plan.openings) > 50


@_requires_voxworld_site("usgs_yosemite_valley")
def test_ahwahnee_y_shaped_tiered_massing() -> None:
    site = load_site("usgs_yosemite_valley")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, offline=True)
    recs = build_canonical_graph(bundle, dem)
    ahw = next(r for r in recs if r.building_id == "nps/268")

    massing = build_ahwahnee_massing(ahw.footprint)
    assert len(massing.tiers) >= 3
    top_tiers = [t for t in massing.tiers if t.role == "tower"]
    assert len(top_tiers) == 1
    assert top_tiers[0].footprint.area < ahw.footprint.area * 0.25


def test_automatic_medial_decomposition_on_l_shape() -> None:
    # Complex L-shaped 5-story hotel with no landmark recipe -> must decompose into tiered wings!
    l_poly = Polygon([
        (0, 0), (45, 0), (45, 14), (16, 14), (16, 40), (0, 40), (0, 0)
    ])
    m = build_automatic_massing(
        l_poly, levels=5, wall_height=16.0, roof_shape="gabled", roof_height=4.0
    )
    assert m.provenance == "medial_auto"
    assert len(m.wings) >= 2
    assert len(m.tiers) >= 2
    assert len(m.roofs) >= 2


@_requires_voxworld_site("lake_louise")
def test_3d_gaussian_splat_distillation_recovers_tiers_and_colors() -> None:
    """End-to-end test: noisy 3DGS .ply (with floaters + trees) -> denoised multi-tier massing + OKLab colors."""
    site = load_site("lake_louise")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, offline=True)
    recs = build_canonical_graph(bundle, dem)
    chateau = next(r for r in recs if r.building_id == "relation/18238906")
    ref_massing = build_chateau_lake_louise_massing(chateau.footprint)

    with tempfile.TemporaryDirectory() as td:
        ply_path = Path(td) / "chateau_test_3dgs.ply"
        write_synthetic_gsplat_ply(
            ply_path,
            ref_massing,
            wall_rgb=(218, 200, 170),
            roof_rgb=(68, 134, 116),
            add_floaters=300,
            add_trees=200,
        )
        cloud = load_point_cloud(ply_path, up_axis="y", georeferenced=True)
        assert cloud.source_format == "ply_3dgs"
        res = distill_3d_to_massing(cloud, chateau.footprint, cell_m=1.25)
        assert res.detected_tiers >= 2, f"Expected >=2 tiers from 3DGS, got {res.detected_tiers}"
        assert res.roof_family == "copper_patina", f"Expected copper_patina roof from 3DGS, got {res.roof_family}"
        assert res.wall_family in ("buff_render", "limewash", "ochre_render"), f"Unexpected wall family {res.wall_family}"


@_requires_voxworld_site("swiss_lauterbrunnen")
def test_vox_and_bld_binary_formats_roundtrip() -> None:
    site = load_site("swiss_lauterbrunnen")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, offline=True)
    recs = build_canonical_graph(bundle, dem)
    rec = recs[0]
    plan = compile_architecture_plan(rec)

    grid = voxelize_local_grid(plan, voxel_size=0.25)
    bricks = voxelize_world_bricks(plan, dem, voxel_size=0.25)

    with tempfile.TemporaryDirectory() as td:
        vox_path = Path(td) / "test.vox"
        meta = export_vox(grid, vox_path)
        data = vox_path.read_bytes()
        assert data[:4] == b"VOX "
        assert struct.unpack_from("<I", data, 4)[0] == 200
        assert meta["solid_voxels"] > 0

        bld_path = Path(td) / "test.bld"
        bld_meta = export_bld(bricks, bld_path)
        raw = bld_path.read_bytes()
        magic, bc, wl = struct.unpack_from("<8sIf", raw, 0)
        assert magic == VOXBLD_MAGIC
        assert bc == bld_meta["brick_count"]
        assert len(raw) == 16 + 524 * bc


@_requires_voxworld_site("swiss_lauterbrunnen")
def test_lidar_ndsm_flat_roof_beats_osm_guessed_gable() -> None:
    """Flat-roofed station must stay 'flat' (interior slope ~0) and align DSL facade/parapet to LiDAR."""
    poly = Polygon([(0, 0), (24, 0), (24, 12), (0, 12), (0, 0)])
    cell_m = 0.5
    nx, nz = 48, 24
    # Uniform 7.5m flat roof inside footprint
    ndsm = np.full((nx, nz), 7.5, dtype=np.float32)
    distilled = distill_ndsm_to_massing(ndsm, poly, 0.0, 0.0, cell_m, points_used=nx * nz)
    assert distilled.massing.roofs[0].shape == "flat", f"Expected flat roof, got {distilled.massing.roofs[0].shape}"
    assert distilled.detected_tiers == 1

    # Compile through DSL with an OSM record that mistakenly guessed 'gabled' & 3.5m height
    site = load_site("swiss_lauterbrunnen")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, offline=True)
    rec = build_canonical_graph(bundle, dem)[0]
    import dataclasses
    fake_rec = dataclasses.replace(rec, footprint=poly, roof_shape="gabled", wall_height_m=3.5, levels=1)
    plan = compile_architecture_plan(fake_rec, distilled_3d=distilled)
    assert plan.masses[0].roof_shape == "flat"
    assert plan.masses[0].has_parapet is True
    assert abs((plan.masses[0].eave_y - fake_rec.ground_floor_y) - 7.5) < 0.8


@_requires_voxworld_site("usgs_yosemite_valley")
def test_lidar_qa_rejects_forest_canopy_over_cabin() -> None:
    """A 32m redwood tree overhanging a 1-story park cabin must be rejected by validate_lidar_distillation."""
    site = load_site("usgs_yosemite_valley")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, offline=True)
    rec = next(r for r in build_canonical_graph(bundle, dem) if r.footprint.area < 120.0)
    b = rec.footprint.bounds
    cell_m = 0.5
    nx = max(8, int(np.ceil((b[2] - b[0]) / cell_m)))
    nz = max(8, int(np.ceil((b[3] - b[1]) / cell_m)))
    # Simulate half cabin at 4.0m + half giant tree canopy at 28.0m
    ndsm = np.full((nx, nz), 4.0, dtype=np.float32)
    ndsm[nx // 2 :, :] = 28.0
    distilled = distill_ndsm_to_massing(ndsm, rec.footprint, b[0], b[1], cell_m, points_used=nx * nz)
    ok, reason = validate_lidar_distillation(rec, distilled, class6_frac=0.0)
    assert not ok, f"Expected forest canopy rejection, got ok ({reason})"


def test_lidar_ndsm_stepped_two_tier_no_slivers() -> None:
    """Stepped 2-tier building (7m lower wing + 16m upper core) must recover 2 clean nested tiers."""
    poly = Polygon([(0, 0), (24, 0), (24, 16), (0, 16), (0, 0)])
    cell_m = 0.5
    nx, nz = 48, 32
    ndsm = np.full((nx, nz), 7.0, dtype=np.float32)
    # Upper 16m core over right half (11m x 12m centered inside footprint)
    ndsm[22:44, 4:28] = 16.0
    # Add a tiny 1m x 1m noise spike on left edge (must be ignored, never a sliver tier!)
    ndsm[2:4, 2:4] = 21.0
    distilled = distill_ndsm_to_massing(ndsm, poly, 0.0, 0.0, cell_m, points_used=nx * nz)
    assert distilled.detected_tiers == 2, f"Expected 2 clean tiers, got {distilled.detected_tiers}"
    for t in distilled.massing.tiers:
        assert t.footprint.area >= 12.0, f"Sliver tier detected: area={t.footprint.area:.1f}m2"


@_requires_voxworld_site("usgs_mount_st_helens", full_dem=True)
def test_rotated_building_no_floating_window_sills() -> None:
    """Protruding sills/lintels/shutters must stay flush with solid walls (no 1-voxel air gap)."""
    from collections import deque

    site = load_site("usgs_mount_st_helens")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, full_dem=True, offline=True)
    rec = next(r for r in build_canonical_graph(bundle, dem) if r.building_id == "way/893424663")
    plan = compile_architecture_plan(rec)
    grid = voxelize_local_grid(plan)
    occ = grid.voxels > 0
    sx, sy, sz = occ.shape
    visited = np.zeros_like(occ, dtype=bool)
    comp_sizes = []
    for x in range(sx):
        for y in range(sy):
            for z in range(sz):
                if occ[x, y, z] and not visited[x, y, z]:
                    q = deque([(x, y, z)])
                    visited[x, y, z] = True
                    sz_c = 0
                    while q:
                        cx, cy, cz = q.popleft()
                        sz_c += 1
                        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                            nx_, ny_, nz_ = cx + dx, cy + dy, cz + dz
                            if 0 <= nx_ < sx and 0 <= ny_ < sy and 0 <= nz_ < sz and occ[nx_, ny_, nz_] and not visited[nx_, ny_, nz_]:
                                visited[nx_, ny_, nz_] = True
                                q.append((nx_, ny_, nz_))
                    comp_sizes.append(sz_c)
    comp_sizes.sort(reverse=True)
    # Main building must hold >99.5% of all voxels; no floating 7-voxel sill bars!
    assert comp_sizes[0] / int(occ.sum()) > 0.995, f"Floating facade trim detected: components={comp_sizes}"
    assert all(c != 7 for c in comp_sizes[1:]), f"Floating sill bar still present: {comp_sizes}"


@_requires_voxworld_site("swiss_lauterbrunnen", full_dem=True)
def test_optional_lods_preserve_world_size_and_reduce_voxels() -> None:
    """Optional LOD1/LOD2 must keep the same world size, use integer 0.125m scales, and slash voxel counts."""
    import json
    import tempfile
    from voxbuildings.cli import parse_lods_arg
    from voxbuildings.export_vox import export_vox_with_lods
    from voxbuildings.voxelize import lod_voxel_size, voxelize_local_lods

    assert parse_lods_arg(None) == ()
    assert parse_lods_arg("off") == ()
    assert parse_lods_arg("1,2") == (1, 2)
    assert parse_lods_arg("0,2,1") == (1, 2)
    assert parse_lods_arg("1,2,3") == (1, 2, 3)

    assert lod_voxel_size(0.25, 0) == (2, 0.25)
    assert lod_voxel_size(0.25, 1) == (4, 0.50)
    assert lod_voxel_size(0.25, 2) == (8, 1.00)
    assert lod_voxel_size(0.50, 1) == (8, 1.00)
    assert lod_voxel_size(0.50, 2) == (16, 2.00)

    site = load_site("swiss_lauterbrunnen")
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, CACHE_DIR, full_dem=True, offline=True)
    rec = next(r for r in build_canonical_graph(bundle, dem) if r.building_id == "way/307158317")
    plan = compile_architecture_plan(rec)

    lod0 = voxelize_local_grid(plan, voxel_size=0.25, lod_level=0)
    lod_grids = voxelize_local_lods(plan, base_voxel_size=lod0.voxel_size, lod_levels=(1, 2))
    assert len(lod_grids) == 2
    lod1, lod2 = lod_grids

    with tempfile.TemporaryDirectory() as td:
        out_vox = Path(td) / "chalet.vox"
        meta = export_vox_with_lods(lod0, out_vox, lod_grids=lod_grids)
        assert out_vox.is_file()
        assert (Path(td) / "chalet_lod1.vox").is_file()
        assert (Path(td) / "chalet_lod2.vox").is_file()
        assert (Path(td) / "chalet_lod1.vox.json").is_file()
        assert (Path(td) / "chalet_lod2.vox.json").is_file()

        manifest = json.loads((Path(td) / "chalet.vox.json").read_text())
        lods = manifest["lods"]
        assert [e["lod_level"] for e in lods] == [0, 1, 2]
        assert [e["voxworld_voxel_scale"] for e in lods] == [2, 4, 8]
        assert [e["voxel_size_m"] for e in lods] == [0.25, 0.5, 1.0]

        # Solid voxels must drop substantially at each coarser LOD (~6-8x per doubling)
        s0, s1, s2 = (e["solid_voxels"] for e in lods)
        assert s0 > s1 * 4, f"Expected LOD1 >=4x fewer voxels than LOD0: {s0} vs {s1}"
        assert s1 > s2 * 4, f"Expected LOD2 >=4x fewer voxels than LOD1: {s1} vs {s2}"
        assert lods[1]["reduction_ratio"] >= 4.0
        assert lods[2]["reduction_ratio"] >= 16.0

        # Real-world dimensions (meters) must stay within <= 2 coarse voxels of LOD0!
        w0 = lods[0]["world_size_xyz_m"]
        for entry in lods[1:]:
            tol = 2.0 * entry["voxel_size_m"]
            for axis_i in range(3):
                diff = abs(entry["world_size_xyz_m"][axis_i] - w0[axis_i])
                assert diff <= tol, (
                    f"LOD{entry['lod_level']} axis {axis_i} drifted {diff:.2f}m > {tol:.2f}m: "
                    f"{entry['world_size_xyz_m']} vs {w0}"
                )


def test_bld_architecture_ids_window_glass_and_two_cell_shells() -> None:
    """Verify `.bld` uses only VoxWorld architectural IDs (incl. WindowGlass=69),
    keeps WarmLantern=45 strictly off outer door lanterns, enforces 600k cap, and
    hollows interiors to exact 2-cell (0.50 m) thick shells for CoarseClipmap64 LOD2."""
    from voxbuildings.export_bld import MAX_BLD_BRICKS
    from voxbuildings.palette import ALLOWED_BLD_MATERIAL_IDS, PALETTE_BY_NAME, VoxMat
    from voxbuildings.voxelize import _hollow_interior

    assert MAX_BLD_BRICKS == 600_000
    assert int(VoxMat.WINDOW_GLASS) == 69
    assert PALETTE_BY_NAME["win_glass_dark"].voxworld_id == VoxMat.WINDOW_GLASS
    assert PALETTE_BY_NAME["win_glass_sky"].voxworld_id == VoxMat.WINDOW_GLASS
    assert PALETTE_BY_NAME["solar_cell"].voxworld_id == VoxMat.WINDOW_GLASS
    assert PALETTE_BY_NAME["win_glass_warm"].voxworld_id == VoxMat.WARM_LANTERN
    assert PALETTE_BY_NAME["warm_lantern"].voxworld_id != VoxMat.WARM_LANTERN

    # Exact 2-cell thick shell check on a 10x10x10 solid block and a thin 4x4x4 spire
    cube = np.full((10, 10, 10), 30, dtype=np.uint8)
    shelled = _hollow_interior(cube, shell_cells=2)
    assert np.all(shelled[:2, :, :] == 30) and np.all(shelled[-2:, :, :] == 30)
    assert np.all(shelled[:, :2, :] == 30) and np.all(shelled[:, -2:, :] == 30)
    assert np.all(shelled[:, :, :2] == 30) and np.all(shelled[:, :, -2:] == 30)
    assert np.all(shelled[2:-2, 2:-2, 2:-2] == 0)

    thin = np.full((4, 4, 4), 36, dtype=np.uint8)
    assert np.all(_hollow_interior(thin, shell_cells=2) == 36)

    # Emitted .bld bricks must use ONLY ALLOWED_BLD_MATERIAL_IDS (incl. WindowGlass=69)
    rec, dem = _make_standalone_chalet_record()
    plan = compile_architecture_plan(rec)
    bricks = voxelize_world_bricks(plan, dem, voxel_size=0.25, hollow=True, shell_cells=2)
    emitted = {b for buf in bricks.values() for b in buf if b != 0}
    assert emitted <= ALLOWED_BLD_MATERIAL_IDS, f"Non-architecture IDs emitted: {sorted(emitted - ALLOWED_BLD_MATERIAL_IDS)}"
    assert int(VoxMat.WINDOW_GLASS) in emitted, f"Expected WindowGlass (69) in emitted .bld IDs, got {sorted(emitted)}"

    # export_bld must reject terrain/bark MaterialIds (e.g. Granite=62, WoodBark=15)
    with tempfile.TemporaryDirectory() as td:
        bad_buf = bytearray(512)
        bad_buf[0] = int(VoxMat.GRANITE)
        try:
            export_bld({(0, 0, 0): bad_buf}, Path(td) / "bad.bld")
            assert False, "Expected ValueError for non-architecture MaterialId"
        except ValueError:
            pass


def test_standalone_site_flat_and_geotiff_dem() -> None:
    """Verify standalone site creation works with zero `voxworld` files using FlatDEM or GeoTIFF."""
    import rasterio
    from rasterio.transform import from_origin
    from voxbuildings.sites import FlatDEM, GeoTiffDEM, create_standalone_site, utm_epsg_for_lonlat

    assert utm_epsg_for_lonlat(7.909, 46.593) == 32632
    assert utm_epsg_for_lonlat(167.92, -44.67) == 32758

    s_pt = create_standalone_site(name="alps_demo", lat=46.5935, lon=7.9091, radius_m=200.0)
    assert s_pt.region == "alpine_euro"
    assert s_pt.epsg == 32632
    assert s_pt.dem_path is None
    flat = s_pt.open_terrain()
    assert isinstance(flat, FlatDEM)
    assert float(flat.sample(0.0, 0.0)) == 0.0
    assert flat.contains_xy(0.0, 0.0)

    # Create a sloped synthetic GeoTIFF in EPSG:32632 and verify bilinear sampling in local world frame
    with tempfile.TemporaryDirectory() as td:
        tif = Path(td) / "slope.tif"
        e0, n0, e1, n1 = s_pt.projected_bounds
        w, h = 20, 20
        px = (e1 - e0) / w
        py = (n1 - n0) / h
        # Elevation ramps smoothly from 800 m at west edge to 820 m at east edge
        arr = np.broadcast_to(np.linspace(800.0, 820.0, w, dtype=np.float32), (h, w)).copy()
        with rasterio.open(
            tif,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="float32",
            crs=f"EPSG:{s_pt.epsg}",
            transform=from_origin(e0, n1, px, py),
        ) as dst:
            dst.write(arr, 1)

        s_tif = create_standalone_site(bbox_wgs84=s_pt.wgs84_bounds, dem_path=tif, region="generic")
        tdem = s_tif.open_terrain()
        assert isinstance(tdem, GeoTiffDEM)
        z_west = float(tdem.sample(-150.0, 0.0))
        z_mid = float(tdem.sample(0.0, 0.0))
        z_east = float(tdem.sample(150.0, 0.0))
        assert 800.0 <= z_west < z_mid < z_east <= 820.0


def test_glb_export_greedy_mesh_pbr_winding_and_lods() -> None:
    """Verify binary glTF 2.0 `.glb` structure, greedy-mesh reduction, exact CCW outward winding, PBR & LODs."""
    import json
    import struct
    from voxbuildings.export_glb import export_glb, export_glb_with_lods
    from voxbuildings.voxelize import voxelize_local_lods

    rec, _ = _make_standalone_chalet_record()
    plan = compile_architecture_plan(rec)
    g0 = voxelize_local_grid(plan, voxel_size=0.25, max_axis_voxels=384, lod_level=0)
    lods = voxelize_local_lods(plan, base_voxel_size=g0.voxel_size, lod_levels=(1, 2), max_axis_voxels=384)

    with tempfile.TemporaryDirectory() as td:
        glb_path = Path(td) / "chalet.glb"
        meta = export_glb_with_lods(g0, glb_path, lod_grids=lods)
        raw = glb_path.read_bytes()

        # 1. Valid GLB 2.0 header and chunk alignment
        magic, version, total_len = struct.unpack_from("<III", raw, 0)
        assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
        json_len, json_type = struct.unpack_from("<II", raw, 12)
        assert json_type == 0x4E4F534A and json_len % 4 == 0
        doc = json.loads(raw[20:20 + json_len].decode("utf-8"))
        bin_off = 20 + json_len
        bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
        assert bin_type == 0x004E4942 and bin_len % 4 == 0
        bin_data = raw[bin_off + 8:bin_off + 8 + bin_len]

        assert doc["asset"]["version"] == "2.0"
        assert len(doc["materials"]) == meta["materials"] >= 4
        # Every material must have valid linear-RGB baseColorFactor in [0, 1]
        for mat in doc["materials"]:
            pbr = mat["pbrMetallicRoughness"]
            assert len(pbr["baseColorFactor"]) == 4
            assert all(0.0 <= c <= 1.0 for c in pbr["baseColorFactor"])
            assert 0.0 <= pbr["roughnessFactor"] <= 1.0
            assert 0.0 <= pbr["metallicFactor"] <= 1.0

        # 2. Verify EVERY triangle's CCW outward winding matches its declared NORMAL!
        bvs = doc["bufferViews"]
        accs = doc["accessors"]
        checked_tris = 0
        for prim in doc["meshes"][0]["primitives"]:
            pa = accs[prim["attributes"]["POSITION"]]
            na = accs[prim["attributes"]["NORMAL"]]
            ia = accs[prim["indices"]]
            pbv, nbv, ibv = bvs[pa["bufferView"]], bvs[na["bufferView"]], bvs[ia["bufferView"]]
            pos = np.frombuffer(bin_data, dtype="<f4", count=pa["count"] * 3, offset=pbv["byteOffset"]).reshape(-1, 3)
            nrm = np.frombuffer(bin_data, dtype="<f4", count=na["count"] * 3, offset=nbv["byteOffset"]).reshape(-1, 3)
            idtype = "<u2" if ia["componentType"] == 5123 else "<u4"
            idx = np.frombuffer(bin_data, dtype=idtype, count=ia["count"], offset=ibv["byteOffset"]).reshape(-1, 3)

            v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
            cross = np.cross(v1 - v0, v2 - v0)
            dots = np.sum(cross * nrm[idx[:, 0]], axis=1)
            assert np.all(dots > 0.0), f"Found inverted triangle winding in .glb primitive!"
            checked_tris += len(idx)

        assert checked_tris == meta["triangles"] > 100
        # Greedy meshing must produce dramatically fewer triangles than naive 12 tris/voxel
        assert meta["triangles"] < meta["solid_voxels"] * 2, (
            f"Greedy meshing underperformed: {meta['triangles']} tris for {meta['solid_voxels']} voxels"
        )

        # 3. Verify LOD .glb siblings exist and shrink triangle count
        assert (Path(td) / "chalet_lod1.glb").is_file()
        assert (Path(td) / "chalet_lod2.glb").is_file()
        assert meta["lods"][0]["triangles"] < meta["triangles"]
        assert meta["lods"][1]["triangles"] < meta["lods"][0]["triangles"]


def test_fine_voxel_size_6cm_and_standalone_lods() -> None:
    """Verify arbitrary fine voxel sizes (6 cm!) keep world scale, unlock higher detail, and
    support exact standalone LOD doubling without breaking VoxWorld 0.125 m LOD snapping."""
    from voxbuildings.voxelize import lod_voxel_size, voxelize_local_lods

    # Standalone LODs double exact user pitch; VoxWorld default still snaps to 0.125 m multiples
    assert abs(lod_voxel_size(0.06, 1, snap_voxworld=False)[1] - 0.12) < 1e-9
    assert abs(lod_voxel_size(0.06, 2, snap_voxworld=False)[1] - 0.24) < 1e-9
    assert lod_voxel_size(0.25, 1, snap_voxworld=True) == (4, 0.50)
    assert lod_voxel_size(0.25, 2, snap_voxworld=True) == (8, 1.00)

    # Compact alpine chalet voxelized at 25 cm vs 6 cm (standalone, zero VoxWorld dependency)
    rec, _ = _make_standalone_chalet_record()
    plan = compile_architecture_plan(rec)

    g_25 = voxelize_local_grid(plan, voxel_size=0.25, max_axis_voxels=384)
    g_06 = voxelize_local_grid(plan, voxel_size=0.06, max_axis_voxels=512)
    assert abs(g_06.voxel_size - 0.06) < 1e-6

    # Tight occupied world dimensions must agree within ~0.5 m across 4.17x pitch change
    def tight_world_size(g):
        pts = np.argwhere(g.voxels > 0)
        return (pts.max(axis=0) - pts.min(axis=0) + 1) * g.voxel_size

    s25 = tight_world_size(g_25)
    s06 = tight_world_size(g_06)
    for ax in range(3):
        assert abs(float(s06[ax]) - float(s25[ax])) <= 0.85, f"Axis {ax} mismatch: 6cm={s06} vs 25cm={s25}"

    # 6 cm grid must have dramatically more solid voxels (~(25/6)^3 ≈ 72x, allow >= 30x)
    v25 = int((g_25.voxels > 0).sum())
    v06 = int((g_06.voxels > 0).sum())
    assert v06 >= v25 * 30, f"Expected >=30x voxel detail at 6cm vs 25cm, got {v06} vs {v25}"

    # Standalone LODs from 6 cm must cleanly produce 0.12 m and 0.24 m grids
    lods_06 = voxelize_local_lods(plan, base_voxel_size=0.06, lod_levels=(1, 2), max_axis_voxels=512, snap_voxworld=False)
    assert abs(lods_06[0].voxel_size - 0.12) < 1e-6
    assert abs(lods_06[1].voxel_size - 0.24) < 1e-6


if __name__ == "__main__":
    passed = 0
    skipped = 0
    for fn in (
        test_palette_water_safety,
        test_all_15_sites_registered,
        test_chateau_lake_louise_is_tiered_not_flat_extrusion,
        test_ahwahnee_y_shaped_tiered_massing,
        test_automatic_medial_decomposition_on_l_shape,
        test_3d_gaussian_splat_distillation_recovers_tiers_and_colors,
        test_vox_and_bld_binary_formats_roundtrip,
        test_lidar_ndsm_flat_roof_beats_osm_guessed_gable,
        test_lidar_qa_rejects_forest_canopy_over_cabin,
        test_lidar_ndsm_stepped_two_tier_no_slivers,
        test_rotated_building_no_floating_window_sills,
        test_optional_lods_preserve_world_size_and_reduce_voxels,
        test_bld_architecture_ids_window_glass_and_two_cell_shells,
        test_standalone_site_flat_and_geotiff_dem,
        test_glb_export_greedy_mesh_pbr_winding_and_lods,
        test_fine_voxel_size_6cm_and_standalone_lods,
    ):
        reason = getattr(fn, "_skip_reason", None)
        if reason is not None:
            print(f"SKIP: {fn.__name__} ({reason})")
            skipped += 1
            continue
        fn()
        print(f"PASS: {fn.__name__}")
        passed += 1
    print(f"Summary: {passed} passed, {skipped} skipped")
