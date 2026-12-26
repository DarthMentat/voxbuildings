"""Command-line interface for `voxbuildings`.

Commands:
  generate    Standalone mode (no `voxworld` needed!): build `.vox` and/or `.glb` at ANY
              voxel size (e.g. 6 cm, 12.5 cm, 25 cm) for any lat/lon or bbox on Earth
  sites       List all 15 Earth sites in `voxworld` and their DEM/manifest status
  fetch       Download & cache OSM/NPS/aerial GIS inputs for one or more sites
  fetch-lidar Download & cache public airborne LiDAR height grids (nDSMs)
  build       Generate `.vox`, optional `.glb`, `VOXBLD06` `.bld`, & renders for a site
  build-all   Full 15-site production build for `voxworld` (`.bld`, `.vox`, optional `.glb`)
  distill-3d  Ingest a 3D point cloud (`.las`/`.ply`) or 3D Gaussian Splat (`.ply`/`.splat`)
              and distill it into a crisp pixel-art `.vox` / `.glb` + comparison PNG
  showcase    Build real-world showcase outputs (Fairmont Chateau Lake Louise, The Ahwahnee,
              Lauterbrunnen alpine village, plus 3D Gaussian Splat distillation demo!)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Set, Tuple

from voxbuildings.dsl import compile_architecture_plan
from voxbuildings.export_bld import MAX_BLD_BRICKS, export_bld
from voxbuildings.export_glb import export_glb, export_glb_with_lods
from voxbuildings.export_vox import export_vox, export_vox_with_lods
from voxbuildings.graph import BuildingRecord, build_canonical_graph
from voxbuildings.ingest_3d import (
    distill_3d_to_massing,
    load_point_cloud,
    write_synthetic_gsplat_ply,
)
from voxbuildings.lidar import (
    LIDAR_SITE_PROVIDERS,
    fetch_site_lidar,
    load_cached_lidar_distillation,
)
from voxbuildings.render import (
    render_before_after_sheet,
    render_isometric_stages,
    render_lod_sheet,
    render_nine_stage_sheet,
)
from voxbuildings.sites import create_standalone_site, list_all_sites, load_site
from voxbuildings.sources import fetch_site_bundle
from voxbuildings.voxelize import (
    voxelize_legacy_extrude,
    voxelize_local_grid,
    voxelize_local_lods,
    voxelize_world_bricks,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = REPO_ROOT / "cache"
DEFAULT_OUT = REPO_ROOT / "output"


def _safe_slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text).strip("_") or "building"


def parse_formats_arg(raw: Optional[str], default: str = "vox") -> Set[str]:
    """Parse `--format` into a subset of `{"vox", "glb"}`.

    Accepts `"vox"`, `"glb"`, `"both"`, or comma-separated `"vox,glb"`.
    """
    s = (raw or default).strip().lower()
    if s in ("both", "all"):
        return {"vox", "glb"}
    out: Set[str] = set()
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "both":
            out.update({"vox", "glb"})
        elif tok in ("vox", "glb"):
            out.add(tok)
        else:
            raise ValueError(f"Unsupported --format {tok!r}: expected 'vox', 'glb', 'both', or 'vox,glb'")
    if not out:
        raise ValueError(f"Empty --format value {raw!r}: expected 'vox', 'glb', or 'both'")
    return out


def parse_bbox_arg(raw: str) -> Tuple[float, float, float, float]:
    """Parse `--bbox lon_min,lat_min,lon_max,lat_max`."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid --bbox {raw!r}: expected 4 comma-separated floats 'lon_min,lat_min,lon_max,lat_max'")
    try:
        lon0, lat0, lon1, lat1 = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid --bbox {raw!r}: all 4 values must be numbers") from exc
    if lon0 >= lon1 or lat0 >= lat1:
        raise ValueError(f"Invalid --bbox {raw!r}: require lon_min < lon_max and lat_min < lat_max")
    return (lon0, lat0, lon1, lat1)


def parse_lods_arg(raw: Optional[str]) -> Tuple[int, ...]:
    """Parse `--lods` CLI value into sorted unique positive LOD levels (1..3).

    - `None` or `""` / `"off"` / `"none"` -> `()` (disabled; default LOD0 only)
    - `"1,2"` or `"0,1,2"` -> `(1, 2)`
    - `"1,2,3"` -> `(1, 2, 3)`
    """
    if raw is None:
        return ()
    s = str(raw).strip().lower()
    if not s or s in ("none", "off", "0"):
        return ()
    levels: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            lvl = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid --lods value {raw!r}: expected comma-separated integers in 0..3") from exc
        if lvl < 0 or lvl > 3:
            raise ValueError(f"Invalid LOD level {lvl} in --lods {raw!r}: supported range is 0..3")
        if lvl >= 1 and lvl not in levels:
            levels.append(lvl)
    return tuple(sorted(levels))


def cmd_sites(_args: argparse.Namespace) -> int:
    sites = list_all_sites()
    print(f"{'Site Name':26s} {'Region':16s} {'DEM':4s} {'Man':4s} {'Target .bld'}")
    print("-" * 82)
    for s in sites:
        dem_ok = "YES" if s.dem_path and s.dem_path.exists() else "no"
        man_ok = "YES" if s.manifest_path and s.manifest_path.exists() else "no"
        print(f"{s.name:26s} {s.region:16s} {dem_ok:4s} {man_ok:4s} {s.bld_filename}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache)
    names = [s.name for s in list_all_sites()] if args.site == "all" else [args.site]
    for name in names:
        site = load_site(name)
        bundle = fetch_site_bundle(site, cache_dir, full_dem=args.full_dem, offline=args.offline)
        print(f"[{name}] {len(bundle.buildings)} buildings, {len(bundle.parts)} parts, {len(bundle.roads)} roads")
    return 0


def cmd_fetch_lidar(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache)
    if args.site == "all":
        names = list(LIDAR_SITE_PROVIDERS.keys())
    else:
        names = [args.site]

    results = {}
    for name in names:
        site = load_site(name)
        dem = site.load_dem()
        bundle = fetch_site_bundle(site, cache_dir, full_dem=True, offline=args.offline_gis)
        records = build_canonical_graph(bundle, dem)
        res = fetch_site_lidar(
            site,
            dem,
            records,
            cache_dir,
            keep_raw=args.keep_raw,
            force=args.force,
            max_tiles=args.max_tiles,
        )
        results[name] = res
        print(
            f"[fetch-lidar:{name}] cached={res.get('buildings_cached_ndsm', 0)}/{res.get('buildings_total', len(records))} "
            f"provider={res.get('provider_info', {}).get('provider', res.get('provider'))}",
            flush=True,
        )
    summary_path = cache_dir / "lidar" / "all_sites_lidar_index.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote LiDAR cache index: {summary_path}", flush=True)
    return 0


def _verify_grid_sanity(grid: object, rec: BuildingRecord, max_height_m: float = 52.0) -> Tuple[bool, str]:
    """Post-voxelization sanity check guaranteeing zero empty, clipped, or absurdly tall voxel grids."""
    vox = grid.voxels
    solid = int((vox > 0).sum())
    if solid < 64:
        return False, f"too_few_voxels({solid})"
    h_m = vox.shape[1] * float(grid.voxel_size)
    if h_m < 2.0 or h_m > max_height_m:
        return False, f"out_of_range_height({h_m:.1f}m)"
    # Check ground-layer continuity: bottom 2m must contain actual wall/plinth voxels (not floating!)
    low_y = max(1, int(round(2.5 / float(grid.voxel_size))))
    if int((vox[:, :min(low_y, vox.shape[1]), :] > 0).sum()) < 16:
        return False, "floating_building_no_base"
    return True, "ok"


def _build_site_records(
    site_name: str,
    cache_dir: Path,
    offline: bool = False,
    limit: int = 12,
    building_id: Optional[str] = None,
    full_dem: bool = False,
) -> Tuple[object, object, List[BuildingRecord]]:
    site = load_site(site_name)
    dem = site.load_dem()
    bundle = fetch_site_bundle(site, cache_dir, full_dem=full_dem, offline=offline)
    records = build_canonical_graph(bundle, dem)
    if building_id:
        records = [r for r in records if r.building_id == building_id]
        if not records:
            raise ValueError(f"Building {building_id!r} not found in site {site_name!r}")
    elif limit > 0:
        records = records[:limit]
    return site, dem, records


def _merge_building_bricks(
    target: Dict[Tuple[int, int, int], bytearray],
    incoming: Dict[Tuple[int, int, int], bytearray],
    max_bricks: int = MAX_BLD_BRICKS,
) -> bool:
    """Atomically merge `incoming` building bricks into `target` if within `max_bricks`."""
    new_keys = sum(1 for k in incoming if k not in target)
    if len(target) + new_keys > max_bricks:
        return False
    for key, src in incoming.items():
        dst = target.get(key)
        if dst is None:
            target[key] = src
        else:
            for i, v in enumerate(src):
                if v:
                    dst[i] = v
    return True


def _build_single_site_production(
    site_name: str,
    *,
    cache_dir: Path,
    out_root: Path,
    offline: bool = False,
    full_dem: bool = True,
    max_vox_per_site: int = 250,
    large_site_vox_cap: int = 50,
    max_bricks: int = MAX_BLD_BRICKS,
    render_top: int = 5,
    use_lidar: bool = False,
    lod_levels: Tuple[int, ...] = (),
    formats: Set[str] = frozenset({"vox"}),
) -> Dict[str, object]:
    """Run the complete pipeline for one Earth site:
      - All valid buildings compiled into ArchitecturePlans (with cached LiDAR nDSM when `--use-lidar`)
      - All buildings (up to VoxWorld's 600k brick C++ cap) baked into VOXBLD06 .bld
      - Individual PBR MagicaVoxel .vox (and optional .glb) exported for 100% of buildings on sites
        <= max_vox_per_site, or top `large_site_vox_cap` hero/landmark buildings on massive village sites
      - BEFORE/AFTER contact sheet + LiDAR QA contact sheet (OSM-only vs LiDAR) + hero 9-stage PNG
    """
    site, dem, records = _build_site_records(
        site_name,
        cache_dir=cache_dir,
        offline=offline,
        limit=0,
        full_dem=full_dem,
    )
    vox_dir = out_root / "vox" / site_name
    glb_dir = out_root / "glb" / site_name
    bld_dir = out_root / "bld"
    render_dir = out_root / "renders"
    manifest_dir = out_root / "manifests"
    for d in (bld_dir, render_dir, manifest_dir):
        d.mkdir(parents=True, exist_ok=True)

    lidar_stats: Dict[str, object] = {
        "enabled": use_lidar,
        "provider": LIDAR_SITE_PROVIDERS.get(site_name, {}).get("provider"),
        "accepted": 0,
        "rejected": 0,
        "no_coverage": 0,
        "preserved": 0,
        "rejection_reasons": {},
    }

    summary: Dict[str, object] = {
        "site": site_name,
        "region": site.region,
        "bld_filename": site.bld_filename,
        "total_buildings": len(records),
        "bld_buildings_included": 0,
        "bld_buildings_skipped_budget": 0,
        "vox_exported": 0,
        "lod_vox_exported": 0,
        "lod_levels": list(lod_levels),
        "brick_count": 0,
        "solid_voxels": 0,
        "bld_bytes": 0,
        "lidar": lidar_stats,
        "errors": [],
    }
    if not records:
        (manifest_dir / f"{site_name}_buildings.json").write_text(json.dumps({"site": site_name, "buildings": []}, indent=2))
        print(f"[{site_name}] 0 buildings inside DEM bounds (wilderness site).", flush=True)
        return summary

    vox_dir.mkdir(parents=True, exist_ok=True)
    vox_limit = len(records) if len(records) <= max_vox_per_site else large_site_vox_cap

    site_bricks: Dict[Tuple[int, int, int], bytearray] = {}
    building_entries: List[Dict[str, object]] = []
    ba_pairs = []
    lod_rows = []
    lidar_qa_candidates: List[Tuple[int, BuildingRecord, object, Dict[str, object]]] = []
    budget_exhausted = False

    lod_desc = ",".join(str(k) for k in lod_levels) if lod_levels else "off"
    print(
        f"[{site_name}] Processing {len(records)} buildings "
        f"(exporting {vox_limit} .vox, lods={lod_desc}, lidar={'ON' if use_lidar else 'off'}, full VOXBLD06 -> {site.bld_filename})...",
        flush=True,
    )

    for idx, rec in enumerate(records):
        entry: Dict[str, object] = {
            "rank": idx,
            "building_id": rec.building_id,
            "name": rec.name,
            "kind": rec.kind,
            "kit": rec.kit,
            "area_m2": round(rec.footprint.area, 1),
            "levels": rec.levels,
            "wall_height_m": round(rec.wall_height_m, 2),
            "roof_shape": rec.roof_shape,
            "wall_family": rec.wall_family,
            "roof_family": rec.roof_family,
            "world_center_xz": [round(rec.frame.center_x, 2), round(rec.frame.center_z, 2)],
            "yaw_deg": round(rec.frame.yaw * 57.2957795, 2),
            "in_bld": False,
            "vox_file": None,
        }
        try:
            distilled = None
            qa_info: Optional[Dict[str, object]] = None
            if use_lidar:
                distilled, qa_info = load_cached_lidar_distillation(rec, cache_dir)
                entry["lidar_qa"] = qa_info
                st = qa_info.get("status")
                if st == "accepted":
                    lidar_stats["accepted"] = int(lidar_stats["accepted"]) + 1
                elif st == "rejected":
                    lidar_stats["rejected"] = int(lidar_stats["rejected"]) + 1
                    r_key = str(qa_info.get("reason", "unknown")).split("(")[0]
                    rr = lidar_stats["rejection_reasons"]
                    rr[r_key] = rr.get(r_key, 0) + 1
                elif st == "no_coverage":
                    lidar_stats["no_coverage"] = int(lidar_stats["no_coverage"]) + 1
                else:
                    lidar_stats["preserved"] = int(lidar_stats["preserved"]) + 1

            plan = compile_architecture_plan(rec, distilled_3d=distilled)

            # 1. Export crisp OBB-local MagicaVoxel .vox for selected/all buildings
            if idx < vox_limit:
                is_mega = rec.footprint.area > 5000.0
                vs = 0.50 if is_mega else (0.35 if rec.footprint.area > 2200.0 else 0.25)
                max_ax = 640 if is_mega else 384
                grid = voxelize_local_grid(plan, voxel_size=vs, max_axis_voxels=max_ax)
                if distilled is not None:
                    sane, sane_reason = _verify_grid_sanity(grid, rec)
                    if not sane:
                        # Automatic safety fallback to OSM if post-vox grid ever looks degenerate!
                        distilled = None
                        lidar_stats["accepted"] = max(0, int(lidar_stats["accepted"]) - 1)
                        lidar_stats["rejected"] = int(lidar_stats["rejected"]) + 1
                        rr = lidar_stats["rejection_reasons"]
                        rr[f"post_vox_{sane_reason}"] = rr.get(f"post_vox_{sane_reason}", 0) + 1
                        entry["lidar_qa"] = {"status": "rejected", "reason": f"post_vox_{sane_reason}"}
                        plan = compile_architecture_plan(rec, distilled_3d=None)
                        grid = voxelize_local_grid(plan, voxel_size=vs, max_axis_voxels=max_ax)

                slug = _safe_slug(f"{idx:03d}_{rec.name or rec.building_id}")[:72]
                lod_grids = (
                    voxelize_local_lods(plan, base_voxel_size=grid.voxel_size, lod_levels=lod_levels, max_axis_voxels=max_ax)
                    if lod_levels else []
                )
                if "vox" in formats:
                    vox_path = vox_dir / f"{slug}.vox"
                    meta = export_vox_with_lods(grid, vox_path, lod_grids=lod_grids)
                    entry["vox_file"] = str(vox_path.relative_to(out_root))
                    entry["vox_dims"] = meta["dimensions_xyz_yup"]
                    entry["vox_models"] = meta["models"]
                    if lod_grids:
                        entry["lods"] = meta.get("lods", [])
                        summary["lod_vox_exported"] = int(summary["lod_vox_exported"]) + len(lod_grids)
                    summary["vox_exported"] = int(summary["vox_exported"]) + 1
                if "glb" in formats:
                    glb_path = glb_dir / f"{slug}.glb"
                    gmeta = export_glb_with_lods(grid, glb_path, lod_grids=lod_grids)
                    entry["glb_file"] = str(glb_path.relative_to(out_root))
                    entry["glb_triangles"] = gmeta["triangles"]
                    summary["glb_exported"] = int(summary.get("glb_exported", 0)) + 1

                if distilled is not None and qa_info is not None:
                    lidar_qa_candidates.append((idx, rec, grid, qa_info))

                if idx < render_top:
                    before = voxelize_legacy_extrude(rec, voxel_size=grid.voxel_size, max_axis_voxels=max_ax)
                    label = (
                        f"{rec.name or rec.building_id} | {rec.kit} | {plan.massing_provenance} | "
                        f"masses={len(plan.masses)} roofs={len(plan.roof_patches)} openings={len(plan.openings)}"
                    )
                    ba_pairs.append((before, grid, label))
                    if lod_grids:
                        lod_rows.append(([grid] + lod_grids, f"{rec.name or rec.building_id} | {rec.kit} | {plan.massing_provenance}"))
                    if idx == 0:
                        render_nine_stage_sheet(grid, render_dir / f"{site_name}_hero_9stage.png")

            entry["provenance"] = plan.massing_provenance
            entry["masses"] = len(plan.masses)
            entry["roof_patches"] = len(plan.roof_patches)
            entry["openings"] = len(plan.openings)
            if plan.masses:
                entry["final_eave_m"] = round(max(m.eave_y - rec.ground_floor_y for m in plan.masses), 2)
                entry["final_roof_shape"] = plan.masses[0].roof_shape

            # 2. Bake into world-space 0.25m DEM-grounded VOXBLD06 overlay (respecting 250k brick engine cap)
            if not budget_exhausted:
                b_bricks = voxelize_world_bricks(plan, dem, voxel_size=0.25, bricks={}, hollow=True)
                if _merge_building_bricks(site_bricks, b_bricks, max_bricks=max_bricks):
                    entry["in_bld"] = True
                    summary["bld_buildings_included"] = int(summary["bld_buildings_included"]) + 1
                else:
                    summary["bld_buildings_skipped_budget"] = int(summary["bld_buildings_skipped_budget"]) + 1
                    if len(site_bricks) >= max_bricks - 64:
                        budget_exhausted = True
            else:
                summary["bld_buildings_skipped_budget"] = int(summary["bld_buildings_skipped_budget"]) + 1
        except Exception as exc:
            err_msg = f"{rec.building_id}: {type(exc).__name__}: {exc}"
            summary["errors"].append(err_msg)
            entry["error"] = err_msg

        building_entries.append(entry)
        if (idx + 1) % 250 == 0 or (idx + 1) == len(records):
            print(
                f"  [{site_name}] {idx+1}/{len(records)} | bricks={len(site_bricks):,} | "
                f"vox={summary['vox_exported']} | lidar_ok={lidar_stats['accepted']} rej={lidar_stats['rejected']} | "
                f"errors={len(summary['errors'])}",
                flush=True,
            )

    if ba_pairs:
        render_before_after_sheet(
            ba_pairs,
            render_dir / f"{site_name}_before_after.png",
            title=f"VoxBuildings [{site_name}] - BEFORE (Flat Extrusion) vs AFTER ({'LiDAR + ' if use_lidar and lidar_stats['accepted'] else ''}Pixel-Art Voxels)",
        )
    if lod_rows:
        render_lod_sheet(
            lod_rows,
            render_dir / f"{site_name}_lods.png",
            title=f"VoxBuildings [{site_name}] - Optional Multi-Resolution LODs (Same World Size, Larger Voxels)",
        )

    # Render dedicated OSM-only vs Real Airborne LiDAR visual QA contact sheet (up to 6 diverse buildings!)
    if use_lidar and lidar_qa_candidates:
        # Pick diverse sample: top 3 hero buildings + 3 spread across medium/smaller ranks
        n_c = len(lidar_qa_candidates)
        if n_c <= 6:
            chosen = lidar_qa_candidates
        else:
            pick_idxs = sorted({0, 1, 2, n_c // 3, (2 * n_c) // 3, n_c - 1})
            chosen = [lidar_qa_candidates[i] for i in pick_idxs]
        qa_pairs = []
        for _rank, rec, lidar_grid, qa in chosen:
            osm_plan = compile_architecture_plan(rec, distilled_3d=None)
            max_ax = 640 if rec.footprint.area > 5000.0 else 384
            osm_grid = voxelize_local_grid(osm_plan, voxel_size=lidar_grid.voxel_size, max_axis_voxels=max_ax)
            label = (
                f"{rec.name or rec.building_id} | OSM: {rec.roof_shape} {rec.wall_height_m:.1f}m "
                f"-> LiDAR: {qa.get('roof_shape')} p95={qa.get('h_p95')}m tiers={qa.get('detected_tiers')} "
                f"cov={int(float(qa.get('coverage_frac', 0))*100)}%"
            )
            qa_pairs.append((osm_grid, lidar_grid, label))
        render_before_after_sheet(
            qa_pairs,
            render_dir / f"{site_name}_lidar_qa.png",
            title=f"LiDAR QA [{site_name}] - OSM-Only Heuristic vs Real Airborne LiDAR ({lidar_stats['accepted']} accepted, {lidar_stats['rejected']} QA-filtered)",
            subtitle="Left: OSM-Only Heuristic | Center: Real Airborne LiDAR (Front) | Right: Real Airborne LiDAR (Opposite angle)",
        )

    if site_bricks:
        bld_path = bld_dir / site.bld_filename
        bld_info = export_bld(
            site_bricks,
            bld_path,
            metadata={
                "site_name": site.name,
                "region": site.region,
                "total_buildings_on_site": len(records),
                "buildings_included": summary["bld_buildings_included"],
                "buildings_skipped_budget": summary["bld_buildings_skipped_budget"],
                "generator": "voxbuildings",
            },
        )
        summary["brick_count"] = bld_info["brick_count"]
        summary["solid_voxels"] = bld_info["solid_voxels"]
        summary["bld_bytes"] = bld_info["file_bytes"]

    (manifest_dir / f"{site_name}_buildings.json").write_text(
        json.dumps({"summary": summary, "buildings": building_entries}, indent=2)
    )
    print(
        f"  [DONE {site_name}] bld={summary['bld_buildings_included']}/{len(records)} "
        f"({summary['brick_count']:,} bricks, {summary['bld_bytes']:,} bytes) | "
        f"vox={summary['vox_exported']} | errors={len(summary['errors'])}",
        flush=True,
    )
    return summary


def cmd_build_all(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache)
    out_root = Path(args.out) / "all_sites"
    out_root.mkdir(parents=True, exist_ok=True)

    sites = list_all_sites()
    if args.only:
        allowed = set(args.only)
        sites = [s for s in sites if s.name in allowed]

    catalog_path = out_root / "catalog.json"
    catalog: Dict[str, object] = {}
    if catalog_path.is_file() and args.only:
        try:
            catalog = json.loads(catalog_path.read_text())
        except Exception:
            catalog = {}

    lod_levels = parse_lods_arg(getattr(args, "lods", None))
    formats = parse_formats_arg(getattr(args, "format", None), default="vox")
    for s in sites:
        res = _build_single_site_production(
            s.name,
            cache_dir=cache_dir,
            out_root=out_root,
            offline=args.offline,
            full_dem=True,
            max_vox_per_site=args.max_vox_full,
            large_site_vox_cap=args.large_site_vox,
            max_bricks=args.max_bricks,
            render_top=args.render_top,
            use_lidar=args.use_lidar,
            lod_levels=lod_levels,
            formats=formats,
        )
        catalog[s.name] = res
        catalog_path.write_text(json.dumps(catalog, indent=2))

    # Write aggregate LiDAR QA report across all sites in catalog
    lidar_report = {
        "total_accepted": sum(int((v.get("lidar") or {}).get("accepted", 0)) for v in catalog.values()),
        "total_rejected": sum(int((v.get("lidar") or {}).get("rejected", 0)) for v in catalog.values()),
        "sites_with_lidar": [k for k, v in catalog.items() if int((v.get("lidar") or {}).get("accepted", 0)) > 0],
        "per_site": {k: v.get("lidar") for k, v in catalog.items() if v.get("lidar")},
    }
    qa_path = out_root / "lidar_qa_report.json"
    qa_path.write_text(json.dumps(lidar_report, indent=2))
    print(f"\nWrote all-sites catalog: {catalog_path}", flush=True)
    print(f"Wrote LiDAR QA report:   {qa_path} (accepted={lidar_report['total_accepted']}, rejected={lidar_report['total_rejected']})", flush=True)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Standalone building generator for ANY location on Earth (no `voxworld` checkout required!)."""
    cache_dir = Path(args.cache)
    bbox = parse_bbox_arg(args.bbox) if args.bbox else None
    if bbox is None and (args.lat is None or args.lon is None):
        raise ValueError("Provide either --bbox LON_MIN,LAT_MIN,LON_MAX,LAT_MAX or both --lat and --lon.")
    if args.voxel_size <= 0:
        raise ValueError(f"--voxel-size must be > 0, got {args.voxel_size}")

    site = create_standalone_site(
        name=args.name,
        bbox_wgs84=bbox,
        lat=args.lat,
        lon=args.lon,
        radius_m=args.radius,
        region=args.region,
        dem_path=args.dem,
    )
    dem = site.open_terrain()
    bundle = fetch_site_bundle(site, cache_dir, full_dem=True, offline=args.offline)
    records = build_canonical_graph(bundle, dem)
    if args.building_id:
        records = [r for r in records if r.building_id == args.building_id]
        if not records:
            raise ValueError(f"Building {args.building_id!r} not found in standalone site {site.name!r}")
    elif args.limit > 0:
        records = records[:args.limit]

    formats = parse_formats_arg(args.format, default="both")
    lod_levels = parse_lods_arg(args.lods)
    allow_coarsen = not args.strict_voxel_size
    max_axis = args.max_axis if args.max_axis > 0 else (768 if args.voxel_size < 0.20 else 384)
    snap_vw = bool(args.snap_voxworld)

    out_root = Path(args.out) / "standalone" / site.name
    vox_dir = out_root / "vox"
    glb_dir = out_root / "glb"
    render_dir = out_root / "renders"
    out_root.mkdir(parents=True, exist_ok=True)

    fmt_desc = ",".join(sorted(formats))
    lod_desc = ",".join(str(k) for k in lod_levels) if lod_levels else "off"
    print(
        f"[generate:{site.name}] {len(records)} buildings | region={site.region} EPSG:{site.epsg} | "
        f"voxel_size={args.voxel_size}m (max_axis={max_axis}, strict={'yes' if not allow_coarsen else 'no'}) | "
        f"formats={fmt_desc} | lods={lod_desc}",
        flush=True,
    )

    manifest_entries: List[Dict[str, object]] = []
    ba_pairs = []
    lod_rows = []

    for idx, rec in enumerate(records):
        plan = compile_architecture_plan(rec)
        grid = voxelize_local_grid(
            plan,
            voxel_size=args.voxel_size,
            max_axis_voxels=max_axis,
            allow_coarsen=allow_coarsen,
        )
        slug = _safe_slug(f"{idx:02d}_{rec.name or rec.building_id}")[:72]
        lod_grids = (
            voxelize_local_lods(
                plan,
                base_voxel_size=grid.voxel_size,
                lod_levels=lod_levels,
                max_axis_voxels=max_axis,
                snap_voxworld=snap_vw,
                allow_coarsen=allow_coarsen,
            )
            if lod_levels else []
        )

        entry: Dict[str, object] = {
            "building_id": rec.building_id,
            "name": rec.name,
            "kit": rec.kit,
            "provenance": plan.massing_provenance,
            "requested_voxel_size_m": float(args.voxel_size),
            "voxel_size_m": round(float(grid.voxel_size), 4),
            "dimensions_xyz_yup": list(grid.voxels.shape),
        }
        parts_log: List[str] = []

        if "vox" in formats:
            vox_path = vox_dir / f"{slug}.vox"
            vmeta = export_vox_with_lods(grid, vox_path, lod_grids=lod_grids)
            entry["vox"] = vmeta
            parts_log.append(f"vox={vmeta['dimensions_xyz_yup']}({vmeta['models']}m)")
        if "glb" in formats:
            glb_path = glb_dir / f"{slug}.glb"
            gmeta = export_glb_with_lods(grid, glb_path, lod_grids=lod_grids)
            entry["glb"] = gmeta
            parts_log.append(f"glb={gmeta['triangles']:,}tris/{gmeta['glb_bytes']//1024}KB")

        manifest_entries.append(entry)

        if idx < args.render_top:
            before_grid = voxelize_legacy_extrude(rec, voxel_size=grid.voxel_size, max_axis_voxels=max_axis)
            label = (
                f"{rec.name or rec.building_id} | vs={grid.voxel_size:.3f}m | kit={rec.kit} | "
                f"masses={len(plan.masses)} openings={len(plan.openings)}"
            )
            ba_pairs.append((before_grid, grid, label))
            if lod_grids:
                lod_rows.append(([grid] + lod_grids, f"{rec.name or rec.building_id} | vs={grid.voxel_size:.3f}m"))
            if idx == 0:
                render_nine_stage_sheet(grid, render_dir / f"{slug}_9stage.png")

        coarsen_note = f" [coarsened->{grid.voxel_size:.2f}m]" if abs(grid.voxel_size - args.voxel_size) > 1e-4 else ""
        print(
            f"  [{idx+1}/{len(records)}] {rec.building_id:18s} {rec.name[:28]:28s} "
            f"{' '.join(parts_log)}{coarsen_note}",
            flush=True,
        )

    summary = {
        "site": site.name,
        "region": site.region,
        "epsg": site.epsg,
        "wgs84_bounds": list(site.wgs84_bounds),
        "dem": str(site.dem_path) if site.dem_path else "flat(0.0m)",
        "requested_voxel_size_m": float(args.voxel_size),
        "formats": sorted(formats),
        "lod_levels": list(lod_levels),
        "building_count": len(manifest_entries),
        "buildings": manifest_entries,
    }
    (out_root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if ba_pairs:
        ba_path = render_dir / f"{site.name}_before_after.png"
        render_before_after_sheet(ba_pairs, ba_path, title=f"VoxBuildings Standalone [{site.name}] (vs={args.voxel_size}m)")
        print(f"  Rendered contact sheet: {ba_path}")
    if lod_rows:
        lod_path = render_dir / f"{site.name}_lods.png"
        render_lod_sheet(lod_rows, lod_path, title=f"VoxBuildings Standalone [{site.name}] - Multi-Resolution LODs")
        print(f"  Rendered LOD sheet:     {lod_path}")
    print(f"  Wrote manifest:         {out_root / 'manifest.json'}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache)
    out_root = Path(args.out) / args.site
    vox_dir = out_root / "vox"
    glb_dir = out_root / "glb"
    render_dir = out_root / "renders"
    out_root.mkdir(parents=True, exist_ok=True)

    site, dem, records = _build_site_records(
        args.site,
        cache_dir=cache_dir,
        offline=args.offline,
        limit=args.limit,
        building_id=args.building_id,
    )
    formats = parse_formats_arg(getattr(args, "format", None), default="vox")
    lod_levels = parse_lods_arg(getattr(args, "lods", None))
    allow_coarsen = not bool(getattr(args, "strict_voxel_size", False))
    snap_vw = not bool(getattr(args, "no_voxworld_snap", False))
    lod_desc = ",".join(str(k) for k in lod_levels) if lod_levels else "off"
    fmt_desc = ",".join(sorted(formats))
    print(
        f"[{args.site}] Compiling {len(records)} buildings "
        f"(voxel_size={args.voxel_size}m, formats={fmt_desc}, lods={lod_desc}, lidar={'ON' if args.use_lidar else 'off'})..."
    )

    bricks: Dict[Tuple[int, int, int], bytearray] = {}
    vox_manifest: List[Dict[str, object]] = []
    ba_pairs = []
    lod_rows = []

    for idx, rec in enumerate(records):
        distilled = None
        if args.use_lidar:
            distilled, _qa = load_cached_lidar_distillation(rec, cache_dir)
        plan = compile_architecture_plan(rec, distilled_3d=distilled)
        grid = voxelize_local_grid(
            plan,
            voxel_size=args.voxel_size,
            max_axis_voxels=args.max_axis,
            allow_coarsen=allow_coarsen,
        )
        slug = _safe_slug(f"{idx:02d}_{rec.name or rec.building_id}")
        lod_grids = (
            voxelize_local_lods(
                plan,
                base_voxel_size=grid.voxel_size,
                lod_levels=lod_levels,
                max_axis_voxels=args.max_axis,
                snap_voxworld=snap_vw,
                allow_coarsen=allow_coarsen,
            )
            if lod_levels else []
        )
        meta: Dict[str, object] = {}
        if "vox" in formats:
            vox_path = vox_dir / f"{slug}.vox"
            meta = export_vox_with_lods(grid, vox_path, lod_grids=lod_grids)
        if "glb" in formats:
            glb_path = glb_dir / f"{slug}.glb"
            gmeta = export_glb_with_lods(grid, glb_path, lod_grids=lod_grids)
            if not meta:
                meta = gmeta
            else:
                meta["glb_file"] = gmeta["glb_file"]
                meta["glb_triangles"] = gmeta["triangles"]
        vox_manifest.append(meta)

        if not args.skip_bld:
            voxelize_world_bricks(plan, dem, voxel_size=0.25, bricks=bricks, hollow=True)

        if idx < args.render_top:
            before_grid = voxelize_legacy_extrude(rec, voxel_size=grid.voxel_size, max_axis_voxels=args.max_axis)
            label = (
                f"{rec.name or rec.building_id} | kit={rec.kit} | "
                f"provenance={plan.massing_provenance} | masses={len(plan.masses)} | "
                f"openings={len(plan.openings)} | roof_patches={len(plan.roof_patches)}"
            )
            ba_pairs.append((before_grid, grid, label))
            if lod_grids:
                lod_rows.append(([grid] + lod_grids, f"{rec.name or rec.building_id} | {rec.kit} | {plan.massing_provenance}"))
            if idx == 0:
                render_nine_stage_sheet(grid, render_dir / f"{slug}_9stage.png")

        lod_note = ""
        if lod_grids and meta.get("lods"):
            lods_info = meta["lods"]
            start_i = 1 if ("vox" in formats and len(lods_info) > len(lod_grids)) else 0
            lod_note = " lods=[" + ", ".join(
                f"L{e['lod_level']}:{e['solid_voxels']}"
                + (f"({e['reduction_ratio']}x)" if "reduction_ratio" in e else "")
                for e in lods_info[start_i:]
            ) + "]"
        glb_note = f" glb_tris={meta['glb_triangles']:,}" if "glb_triangles" in meta else (f" tris={meta['triangles']:,}" if "triangles" in meta else "")
        models_note = f" models={meta['models']}" if "models" in meta else ""
        print(
            f"  [{idx+1}/{len(records)}] {rec.building_id:18s} {rec.name[:30]:30s} "
            f"kit={rec.kit:15s} prov={plan.massing_provenance:15s} "
            f"masses={len(plan.masses)} dims={meta['dimensions_xyz_yup']}{models_note}{glb_note}{lod_note}"
        )

    (out_root / "placement_manifest.json").write_text(json.dumps(vox_manifest, indent=2))

    if ba_pairs:
        ba_path = render_dir / f"{args.site}_before_after.png"
        render_before_after_sheet(ba_pairs, ba_path, title=f"VoxBuildings [{args.site}] - BEFORE vs AFTER")
        print(f"  Rendered contact sheet: {ba_path}")
    if lod_rows:
        lod_path = render_dir / f"{args.site}_lods.png"
        render_lod_sheet(lod_rows, lod_path, title=f"VoxBuildings [{args.site}] - Multi-Resolution LOD Comparison")
        print(f"  Rendered LOD sheet:     {lod_path}")

    if not args.skip_bld and bricks:
        bld_path = out_root / site.bld_filename
        bld_info = export_bld(
            bricks,
            bld_path,
            metadata={
                "site_name": site.name,
                "building_count": len(records),
                "generator": "voxbuildings",
            },
        )
        print(
            f"  Wrote VOXBLD06: {bld_path} ({bld_info['brick_count']:,} bricks, "
            f"{bld_info['solid_voxels']:,} voxels, {bld_info['file_bytes']:,} bytes)"
        )

    return 0


def cmd_distill_3d(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache)
    out_dir = Path(args.out) / "distill_3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    site, dem, records = _build_site_records(
        args.site,
        cache_dir=cache_dir,
        offline=args.offline,
        limit=1,
        building_id=args.building_id,
    )
    rec = records[0]

    cloud_path = Path(args.input)
    cloud = load_point_cloud(cloud_path, up_axis=args.up_axis, georeferenced=args.georeferenced)
    distilled = distill_3d_to_massing(cloud, rec.footprint, cell_m=args.cell)
    plan = compile_architecture_plan(rec, distilled_3d=distilled)
    allow_coarsen = not bool(getattr(args, "strict_voxel_size", False))
    snap_vw = not bool(getattr(args, "no_voxworld_snap", False))
    formats = parse_formats_arg(getattr(args, "format", None), default="vox")
    grid = voxelize_local_grid(
        plan,
        voxel_size=args.voxel_size,
        max_axis_voxels=args.max_axis,
        allow_coarsen=allow_coarsen,
    )

    slug = _safe_slug(f"{args.site}_{rec.name or rec.building_id}_from_3d")
    lod_levels = parse_lods_arg(getattr(args, "lods", None))
    lod_grids = (
        voxelize_local_lods(
            plan,
            base_voxel_size=grid.voxel_size,
            lod_levels=lod_levels,
            max_axis_voxels=args.max_axis,
            snap_voxworld=snap_vw,
            allow_coarsen=allow_coarsen,
        )
        if lod_levels else []
    )
    written: List[str] = []
    meta: Dict[str, object] = {}
    if "vox" in formats:
        vox_path = out_dir / f"{slug}.vox"
        meta = export_vox_with_lods(grid, vox_path, lod_grids=lod_grids)
        written.append(str(vox_path))
    if "glb" in formats:
        glb_path = out_dir / f"{slug}.glb"
        gmeta = export_glb_with_lods(grid, glb_path, lod_grids=lod_grids)
        if not meta:
            meta = gmeta
        written.append(str(glb_path))
    if lod_grids:
        render_lod_sheet([([grid] + lod_grids, f"{rec.name or rec.building_id} (3D distilled)")], out_dir / f"{slug}_lods.png")

    before = voxelize_legacy_extrude(rec, voxel_size=grid.voxel_size, max_axis_voxels=args.max_axis)
    sheet_path = out_dir / f"{slug}_comparison.png"
    render_before_after_sheet(
        [(before, grid, f"{rec.name or rec.building_id} | 3DGS/PointCloud Distilled ({distilled.points_used:,} pts, {distilled.detected_tiers} tiers, wall={distilled.wall_family}, roof={distilled.roof_family})")],
        sheet_path,
        title=f"3D Point Cloud / Gaussian Splat Distillation - {rec.name or rec.building_id}",
    )
    print(f"Distilled {cloud_path.name} -> {', '.join(written)} ({meta['dimensions_xyz_yup']}, {distilled.detected_tiers} tiers)")
    print(f"  wall_rgb={distilled.wall_rgb} -> {distilled.wall_family} | roof_rgb={distilled.roof_rgb} -> {distilled.roof_family}")
    print(f"  Rendered: {sheet_path}")
    return 0


def cmd_showcase(args: argparse.Namespace) -> int:
    """Run the full real-world showcase across Lake Louise, Yosemite (Ahwahnee), Lauterbrunnen + 3DGS demo."""
    cache_dir = Path(args.cache)
    out_root = Path(args.out) / "showcase"
    out_root.mkdir(parents=True, exist_ok=True)

    showcase_targets = [
        ("lake_louise", "relation/18238906", 0.50),       # Fairmont Chateau Lake Louise (310m grand chateau!)
        ("usgs_yosemite_valley", "nps/268", 0.35),        # The Ahwahnee (Y-shaped rustic landmark!)
        ("usgs_yosemite_valley", "nps/259", 0.25),        # Yosemite Village Store & Grill (automatic medial-axis!)
        ("swiss_lauterbrunnen", "way/307158317", 0.25),   # Günschmatte complex (57-vertex alpine multi-wing!)
        ("swiss_lauterbrunnen", "way/346430909", 0.25),   # Jungfrau Garage / Alpine chalet
    ]

    lod_levels = parse_lods_arg(getattr(args, "lods", None))
    pairs = []
    lod_rows = []
    manifest = []
    for site_name, bid, vs in showcase_targets:
        site, dem, records = _build_site_records(site_name, cache_dir, offline=args.offline, building_id=bid)
        rec = records[0]
        plan = compile_architecture_plan(rec)
        max_ax = 640 if bid == "relation/18238906" else 384
        grid = voxelize_local_grid(plan, voxel_size=vs, max_axis_voxels=max_ax)
        before = voxelize_legacy_extrude(rec, voxel_size=grid.voxel_size, max_axis_voxels=max_ax)
        slug = _safe_slug(f"{site_name}_{rec.name or bid}")
        vox_path = out_root / "vox" / f"{slug}.vox"
        lod_grids = (
            voxelize_local_lods(plan, base_voxel_size=grid.voxel_size, lod_levels=lod_levels, max_axis_voxels=max_ax)
            if lod_levels else []
        )
        meta = export_vox_with_lods(grid, vox_path, lod_grids=lod_grids)
        manifest.append(meta)

        if bid in ("relation/18238906", "nps/268"):
            render_nine_stage_sheet(grid, out_root / "renders" / f"{slug}_9stage.png")

        label = (
            f"{site_name} :: {rec.name or bid} | {plan.massing_provenance} | "
            f"masses={len(plan.masses)} roof_patches={len(plan.roof_patches)} openings={len(plan.openings)}"
        )
        pairs.append((before, grid, label))
        if lod_grids:
            lod_rows.append(([grid] + lod_grids, f"{site_name} :: {rec.name or bid} | {plan.massing_provenance}"))
        print(f"  [showcase] {label} -> {vox_path.name} ({meta['dimensions_xyz_yup']}, {meta['models']} models)")

    render_before_after_sheet(pairs, out_root / "renders" / "showcase_before_after.png")
    if lod_rows:
        render_lod_sheet(lod_rows, out_root / "renders" / "showcase_lods.png")

    # End-to-end 3D Gaussian Splat (.ply) distillation demo on Fairmont Chateau Lake Louise!
    site_ll, dem_ll, recs_ll = _build_site_records("lake_louise", cache_dir, offline=args.offline, building_id="relation/18238906")
    chateau_rec = recs_ll[0]
    from voxbuildings.massing import build_chateau_lake_louise_massing
    ref_massing = build_chateau_lake_louise_massing(chateau_rec.footprint)
    splat_ply = out_root / "demo_3dgs" / "chateau_lake_louise_3dgs.ply"
    write_synthetic_gsplat_ply(
        splat_ply,
        ref_massing,
        wall_rgb=(218, 202, 174),
        roof_rgb=(68, 134, 116),
        add_floaters=400,
        add_trees=300,
    )
    cloud = load_point_cloud(splat_ply, up_axis="y", georeferenced=True)
    distilled = distill_3d_to_massing(cloud, chateau_rec.footprint, cell_m=1.25)
    plan_3dgs = compile_architecture_plan(chateau_rec, distilled_3d=distilled)
    grid_3dgs = voxelize_local_grid(plan_3dgs, voxel_size=0.50, max_axis_voxels=640)
    vox_3dgs = out_root / "demo_3dgs" / "chateau_from_3dgs.vox"
    meta_3dgs = export_vox(grid_3dgs, vox_3dgs)
    before_ll = voxelize_legacy_extrude(chateau_rec, voxel_size=grid_3dgs.voxel_size, max_axis_voxels=640)
    render_before_after_sheet(
        [(before_ll, grid_3dgs, f"Fairmont Chateau Lake Louise - Distilled from 3DGS .ply ({distilled.points_used:,} splats, {distilled.detected_tiers} height tiers, wall={distilled.wall_family}, roof={distilled.roof_family})")],
        out_root / "renders" / "chateau_3dgs_distillation.png",
        title="3D Gaussian Splat (.ply) -> Denoised nDSM -> Crisp Pixel-Art Voxel Architecture",
    )
    print(f"  [3dgs demo] {splat_ply.name} -> {vox_3dgs.name} (tiers={distilled.detected_tiers}, wall={distilled.wall_family}, roof={distilled.roof_family})")

    # Build a real drop-in VOXBLD06 .bld overlay for Lake Louise (top 15 buildings) & Lauterbrunnen (top 25)!
    for bsite, blim in (("lake_louise", 15), ("swiss_lauterbrunnen", 25)):
        s_obj, s_dem, s_recs = _build_site_records(bsite, cache_dir, offline=args.offline, limit=blim)
        s_bricks: Dict[Tuple[int, int, int], bytearray] = {}
        for r in s_recs:
            p = compile_architecture_plan(r)
            voxelize_world_bricks(p, s_dem, voxel_size=0.25, bricks=s_bricks, hollow=True)
        bld_path = out_root / "bld" / s_obj.bld_filename
        bld_info = export_bld(s_bricks, bld_path, metadata={"site_name": bsite, "building_count": len(s_recs)})
        print(f"  [bld] {bld_path.name}: {bld_info['brick_count']:,} bricks, {bld_info['solid_voxels']:,} voxels, {bld_info['file_bytes']:,} bytes")

    (out_root / "showcase_manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voxbuildings", description="Real-world GIS + 3DGS/PointCloud -> Pixel-Art Voxel Buildings for VoxWorld")
    p.add_argument("--cache", default=str(DEFAULT_CACHE), help="GIS/LiDAR cache directory (default: <repo>/cache)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output root directory (default: <repo>/output)")
    p.add_argument(
        "--voxworld-root",
        default=None,
        help="Path to the voxworld repository containing data/generated/*.dem (default: $VOXWORLD_ROOT, ../voxworld, or ~/git/voxworld)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_gen = sub.add_parser(
        "generate",
        help="Standalone generator (no voxworld needed): export .vox and/or .glb at any voxel size for any lat/lon or bbox",
    )
    sp_gen.add_argument("--bbox", default=None, help="WGS84 bounding box 'lon_min,lat_min,lon_max,lat_max'")
    sp_gen.add_argument("--lat", type=float, default=None, help="Center latitude (WGS84 degrees; pair with --lon)")
    sp_gen.add_argument("--lon", type=float, default=None, help="Center longitude (WGS84 degrees; pair with --lat)")
    sp_gen.add_argument("--radius", type=float, default=250.0, help="Half-size in meters around --lat/--lon (default: 250)")
    sp_gen.add_argument("--name", default=None, help="Optional project/area name for cache & output directory")
    sp_gen.add_argument("--dem", default=None, help="Optional terrain DEM (.tif/.tiff GeoTIFF or .dem); defaults to flat ground at y=0")
    sp_gen.add_argument(
        "--region",
        default="auto",
        choices=["auto", "alpine_euro", "us_park", "us_southwest", "rockies_canada", "scotland", "nz_fiord", "tropical", "generic"],
        help="Architectural style profile (default: auto-inferred from lat/lon)",
    )
    sp_gen.add_argument("--format", default="both", help="Output format(s): 'vox', 'glb', 'both', or 'vox,glb' (default: both)")
    sp_gen.add_argument("--voxel-size", type=float, default=0.25, help="Voxel pitch in meters (e.g. 0.06 for 6 cm high-detail, 0.125, 0.25)")
    sp_gen.add_argument("--max-axis", type=int, default=0, help="Max horizontal voxels before graceful coarsening (0=auto: 768 for <0.20m, 384 otherwise)")
    sp_gen.add_argument("--strict-voxel-size", action="store_true", help="Never auto-coarsen large buildings; always use exact --voxel-size")
    sp_gen.add_argument(
        "--lods",
        nargs="?",
        const="1,2",
        default=None,
        metavar="LEVELS",
        help="Optional coarser same-size LODs (e.g. --lods or --lods 1,2 or --lods 1,2,3; default off)",
    )
    sp_gen.add_argument("--snap-voxworld", action="store_true", help="Snap LOD pitches to VoxWorld 0.125 m integer scales")
    sp_gen.add_argument("--limit", type=int, default=20, help="Max buildings to export ranked by priority (0=all; default: 20)")
    sp_gen.add_argument("--building-id", default=None, help="Specific OSM building source_id (e.g. way/307158317)")
    sp_gen.add_argument("--render-top", type=int, default=5, help="Number of buildings in isometric QA contact sheet (0=skip)")
    sp_gen.add_argument("--offline", action="store_true", help="Use cached OSM files only without network requests")
    sp_gen.set_defaults(func=cmd_generate)

    sp_sites = sub.add_parser("sites", help="List all 15 Earth sites in voxworld")
    sp_sites.set_defaults(func=cmd_sites)

    sp_fetch = sub.add_parser("fetch", help="Fetch and cache GIS data for a site or 'all'")
    sp_fetch.add_argument("site", help="Site name or 'all'")
    sp_fetch.add_argument("--full-dem", action="store_true", help="Fetch the full DEM extent (used by build-all) instead of the smaller showcase focus bbox")
    sp_fetch.add_argument("--offline", action="store_true")
    sp_fetch.set_defaults(func=cmd_fetch)

    sp_fl = sub.add_parser("fetch-lidar", help="Fetch and cache public airborne LiDAR nDSM crops for a site or 'all'")
    sp_fl.add_argument("site", help="Site name or 'all' (10 public-LiDAR sites)")
    sp_fl.add_argument("--keep-raw", action="store_true", help="Keep raw .laz/.las tiles on disk after cropping")
    sp_fl.add_argument("--force", action="store_true", help="Re-fetch and overwrite cached per-building nDSMs")
    sp_fl.add_argument("--max-tiles", type=int, default=0, help="Optional cap on USGS .laz tiles (sorted by most buildings first; 0=all)")
    sp_fl.add_argument("--offline-gis", action="store_true", help="Use cached OSM/NPS GIS inputs without re-querying Overpass")
    sp_fl.set_defaults(func=cmd_fetch_lidar)

    sp_build = sub.add_parser("build", help="Build .vox, optional .glb, .bld, and before/after renders for a voxworld site")
    sp_build.add_argument("site", help="Site name (e.g. lake_louise, swiss_lauterbrunnen, usgs_yosemite_valley)")
    sp_build.add_argument("--limit", type=int, default=12, help="Max buildings to build (ranked by priority)")
    sp_build.add_argument("--building-id", default=None, help="Specific building source_id (e.g. relation/18238906)")
    sp_build.add_argument("--format", default="vox", help="Local model format(s): 'vox' (default), 'glb', 'both', or 'vox,glb'")
    sp_build.add_argument("--voxel-size", type=float, default=0.25, help="Voxel pitch in meters for .vox/.glb (e.g. 0.06, 0.125, 0.25)")
    sp_build.add_argument("--max-axis", type=int, default=384)
    sp_build.add_argument("--strict-voxel-size", action="store_true", help="Never auto-coarsen large buildings")
    sp_build.add_argument("--no-voxworld-snap", action="store_true", help="Double user --voxel-size for LODs instead of snapping to 0.125 m")
    sp_build.add_argument("--render-top", type=int, default=5)
    sp_build.add_argument("--skip-bld", action="store_true")
    sp_build.add_argument("--use-lidar", action="store_true", help="Use cached public airborne LiDAR nDSMs with QA guards")
    sp_build.add_argument(
        "--lods",
        nargs="?",
        const="1,2",
        default=None,
        metavar="LEVELS",
        help="Optional coarser same-size .vox/.glb LODs (e.g. --lods or --lods 1,2 or --lods 1,2,3; default off)",
    )
    sp_build.add_argument("--offline", action="store_true")
    sp_build.set_defaults(func=cmd_build)

    sp_3d = sub.add_parser("distill-3d", help="Distill a 3D point cloud (.las/.ply) or Gaussian splat (.ply/.splat) into pixel-art voxels")
    sp_3d.add_argument("site", help="Target voxworld site name")
    sp_3d.add_argument("building_id", help="Target building source_id")
    sp_3d.add_argument("input", help="Path to .ply (3DGS or RGB), .splat, .las, or .npz")
    sp_3d.add_argument("--up-axis", choices=["auto", "y", "z"], default="auto")
    sp_3d.add_argument("--georeferenced", action="store_true", help="Input coords are already in VoxWorld world meters")
    sp_3d.add_argument("--cell", type=float, default=1.0, help="nDSM rasterization cell size (m)")
    sp_3d.add_argument("--format", default="vox", help="Output format(s): 'vox' (default), 'glb', 'both', or 'vox,glb'")
    sp_3d.add_argument("--voxel-size", type=float, default=0.35)
    sp_3d.add_argument("--max-axis", type=int, default=384)
    sp_3d.add_argument("--strict-voxel-size", action="store_true", help="Never auto-coarsen large buildings")
    sp_3d.add_argument("--no-voxworld-snap", action="store_true", help="Double user --voxel-size for LODs instead of snapping to 0.125 m")
    sp_3d.add_argument(
        "--lods",
        nargs="?",
        const="1,2",
        default=None,
        metavar="LEVELS",
        help="Optional coarser same-size .vox/.glb LODs (e.g. --lods or --lods 1,2; default off)",
    )
    sp_3d.add_argument("--offline", action="store_true")
    sp_3d.set_defaults(func=cmd_distill_3d)

    sp_show = sub.add_parser("showcase", help="Run full multi-site + 3DGS showcase & build VOXBLD06 overlays")
    sp_show.add_argument(
        "--lods",
        nargs="?",
        const="1,2",
        default=None,
        metavar="LEVELS",
        help="Optional coarser same-size .vox LODs (e.g. --lods or --lods 1,2; default off)",
    )
    sp_show.add_argument("--offline", action="store_true")
    sp_show.set_defaults(func=cmd_showcase)

    sp_all = sub.add_parser("build-all", help="Build .vox, optional .glb, VOXBLD06 .bld, manifests, and renders for all 15 Earth sites")
    sp_all.add_argument("--only", nargs="*", default=None, help="Optional subset of site names")
    sp_all.add_argument("--format", default="vox", help="Individual building model format(s): 'vox' (default), 'glb', 'both', or 'vox,glb'")
    sp_all.add_argument("--max-vox-full", type=int, default=250, help="Export 100% .vox when site has <= this many buildings")
    sp_all.add_argument("--large-site-vox", type=int, default=50, help="Max hero .vox files on massive village/town sites")
    sp_all.add_argument(
        "--max-bricks",
        type=int,
        default=MAX_BLD_BRICKS,
        help=f"Max VOXBLD06 bricks per site (VoxWorld C++ limit = {MAX_BLD_BRICKS})",
    )
    sp_all.add_argument("--render-top", type=int, default=5)
    sp_all.add_argument("--use-lidar", action="store_true", help="Use cached public airborne LiDAR nDSMs with QA guards")
    sp_all.add_argument(
        "--lods",
        nargs="?",
        const="1,2",
        default=None,
        metavar="LEVELS",
        help="Optional coarser same-size .vox/.glb LODs for every exported building (e.g. --lods or --lods 1,2,3; default off)",
    )
    sp_all.add_argument("--offline", action="store_true")
    sp_all.set_defaults(func=cmd_build_all)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.voxworld_root:
        os.environ["VOXWORLD_ROOT"] = str(Path(args.voxworld_root).expanduser().resolve())
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
