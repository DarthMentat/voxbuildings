"""Stage 4: Dual-Frame Continuous-to-Voxel Sampler (`voxelize.py`).

Samples one continuous metric `ArchitecturePlan` independently into two crisp
voxel representations WITHOUT ever rotating an already-voxelized grid:

1. `voxelize_local_grid(plan, voxel_size=0.25)` -> OBB-aligned `SemanticGrid`
   (uint8 palette indices 0..64) for crisp MagicaVoxel `.vox` export and
   Jonas Hietala 9-stage isometric pixel-art rendering.
2. `voxelize_world_bricks(plan, dem, voxel_size=0.25)` -> world-coordinate
   0.25m DEM-grounded sparse 8×8×8 `MaterialId` (0..68) bricks for direct
   drop-in `VOXBLD06` `.bld` overlays in `voxworld`.
3. `voxelize_legacy_extrude(rec, voxel_size=0.25)` -> faithful replica of
   `voxworld`'s previous flat-extrude-and-cap pipeline for honest BEFORE/AFTER
   visual comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely import contains_xy, distance as shp_distance, points as shp_points

from voxbuildings.dsl import (
    ArchitecturePlan,
    FacadeAttachment,
    FacadeOpening,
    RoofFixture,
    VolumeMass,
)
from voxbuildings.graph import BuildingRecord, FacadeEdge
from voxbuildings.massing import evaluate_roof_patches
from voxbuildings.palette import (
    MATERIAL_FAMILIES,
    PALETTE_BY_NAME,
    palette_index_to_voxworld_mat,
)
from voxbuildings.sites import TerrainDEM


VOXWORLD_BASE_CELL_M = 0.125


def lod_voxel_size(
    base_voxel_size: float,
    lod_level: int,
    *,
    snap_voxworld: bool = True,
) -> Tuple[int, float]:
    """Return `(voxworld_voxel_scale, voxel_size_m)` for a given `lod_level`.

    When `snap_voxworld=True` (default, for `voxworld` `VoxScene`), each LOD doubles
    the voxel pitch snapped to exact integer multiples of `VOXWORLD_BASE_CELL_M = 0.125 m`.
    When `snap_voxworld=False` (standalone exports at arbitrary pitches like 0.06 m),
    each LOD cleanly doubles `base_voxel_size` (`0.06 -> 0.12 -> 0.24 m`).
    """
    if not snap_voxworld:
        lod_vs = float(base_voxel_size) * (1 << max(0, int(lod_level)))
        lod_scale = max(1, int(round(lod_vs / VOXWORLD_BASE_CELL_M)))
        return lod_scale, lod_vs
    base_scale = max(1, int(round(base_voxel_size / VOXWORLD_BASE_CELL_M)))
    if lod_level <= 0:
        return base_scale, float(base_voxel_size)
    # Snap base scale to an even cell count when base_vs >= 0.25m so LOD1/2/3
    # land on clean 0.50m / 1.00m / 2.00m (or 0.75m / 1.50m) engine scales.
    lod_scale = base_scale * (1 << int(lod_level))
    return lod_scale, float(lod_scale) * VOXWORLD_BASE_CELL_M


@dataclass
class SemanticGrid:
    """OBB-aligned 3D voxel grid storing artist palette indices (0 = air, 1..64 = material)."""
    voxels: np.ndarray        # uint8 (nx, ny, nz) where X=length, Y=up, Z=width
    voxel_size: float
    origin_local: Tuple[float, float, float]   # (lx0, world_y0, lz0)
    center_world_xz: Tuple[float, float]
    yaw_rad: float
    building_id: str
    site_name: str
    name: str = ""
    provenance: str = ""
    lod_level: int = 0


def _pal(name: str) -> int:
    return PALETTE_BY_NAME[name].index


def _family(name: str) -> Tuple[int, int, int, int]:
    return MATERIAL_FAMILIES.get(name, MATERIAL_FAMILIES["buff_render"])


def _clustered_wall_pattern(
    nx: int, ny: int, nz: int,
    family_name: str,
    seed: int = 0,
    voxel_size: float = 0.25,
) -> np.ndarray:
    """Generate clustered architectural masonry/timber coursing (zero TV-static speckle!).

    Returns uint8 `(nx, ny, nz)` palette indices using `(dark, base, light, accent)`
    grouped into realistic physical courses (byte-identical at `voxel_size=0.25`, and
    metric-scaled with crisp 1-voxel mortar/plank shadow joints at fine pitches like 6 cm).
    """
    dark, base, light, accent = _family(family_name)
    scale = max(1, int(round(0.25 / max(float(voxel_size), 0.01))))
    ix = np.arange(nx, dtype=np.int32)[:, None, None]
    iy = np.arange(ny, dtype=np.int32)[None, :, None]
    iz = np.arange(nz, dtype=np.int32)[None, None, :]
    ix_s = ix if scale == 1 else (ix // scale)
    iy_s = iy if scale == 1 else (iy // scale)
    iz_s = iz if scale == 1 else (iz // scale)

    if "timber" in family_name:
        h = ((iy_s + seed) % 4)
        out = np.full((nx, ny, nz), base, dtype=np.uint8)
        out = np.where(h == 0, dark, out)
        out = np.where((h == 2) & (((ix_s + iz_s) // 4 + iy_s) % 5 == 0), light, out)
        if scale >= 2:
            # Fine-voxel horizontal log/plank shadow seam every ~0.25 m
            out = np.where((iy % (2 * scale)) == 0, dark, out)
        return out

    # Stone / brick / stucco running-bond 3x2 clusters (~0.75 m × 0.50 m physical blocks)
    bx = (ix_s + (iy_s // 2) * 2) // 3
    bz = (iz_s + (iy_s // 2) * 2) // 3
    by = iy_s // 2
    s_mix = int((seed * 2654435761) & 0x7FFFFFFF)
    h = ((bx * 73856093) ^ (by * 19349663) ^ (bz * 83492791) ^ s_mix) & 0xFF
    out = np.full((nx, ny, nz), base, dtype=np.uint8)
    out = np.where(h < 34, dark, out)
    out = np.where((h >= 34) & (h < 68), light, out)
    if family_name in ("ashlar_stone", "plinth_stone", "red_brick"):
        if scale == 1:
            out = np.where((iy % 4 == 0) & (h < 85), dark, out)
        else:
            # Crisp 1-voxel horizontal mortar course joints on fine grids
            course_px = max(2, int(round((0.25 if family_name == "red_brick" else 0.45) / max(voxel_size, 0.01))))
            out = np.where((iy % course_px == 0) & (h < 130), dark, out)
    return out


def _clustered_roof_pattern(
    nx: int, nz: int,
    family_name: str,
    seed: int = 0,
    voxel_size: float = 0.25,
) -> np.ndarray:
    """Clustered shingle/tile/standing-seam roof texture `(nx, nz)` scaled to physical meters."""
    dark, base, light, accent = _family(family_name)
    scale = max(1, int(round(0.25 / max(float(voxel_size), 0.01))))
    ix = np.arange(nx, dtype=np.int32)[:, None]
    iz = np.arange(nz, dtype=np.int32)[None, :]
    ix_s = ix if scale == 1 else (ix // scale)
    iz_s = iz if scale == 1 else (iz // scale)
    if family_name in ("copper_patina", "weathered_iron"):
        # Standing-seam ribs every ~1.0 m + weathered patina bands
        out = np.full((nx, nz), base, dtype=np.uint8)
        seam_step = 4 * scale
        out = np.where((ix % seam_step == 0), dark, out)
        h = ((ix_s // 4) * 31 + (iz_s // 4) * 17 + seed) & 15
        out = np.where((h < 3) & (ix % seam_step != 0), light, out)
        return out
    bx = ix_s // 2
    bz = iz_s // 2
    s_mix = int(seed & 0x7FFFFFFF)
    h = ((bx * 374761393) ^ (bz * 668265263) ^ s_mix) & 0xFF
    out = np.full((nx, nz), base, dtype=np.uint8)
    out = np.where(h < 42, dark, out)
    out = np.where((h >= 42) & (h < 82), light, out)
    if scale >= 2:
        # Fine-voxel shingle course overlap line every ~0.35 m
        shingle_px = max(2, int(round(0.35 / max(voxel_size, 0.01))))
        out = np.where((iz % shingle_px == 0) & (h < 110), dark, out)
    return out


def _rasterize_openings_and_attachments(
    vox: np.ndarray,
    plan: ArchitecturePlan,
    world_to_grid_fn,
    voxel_size: float,
    y0: float,
    lod_level: int = 0,
    include_exterior_lanterns: bool = True,
) -> None:
    """Carve recessed windows/doors and place protruding frames, sills, shutters, balconies, awnings.

    At `lod_level >= 1`, sub-voxel micro-trim (sills, lintels, shutters, mullions,
    flower boxes, lanterns, small awnings) is cleanly pruned so coarser LODs read
    as crisp architectural forms rather than 1-voxel speckle.
    """
    if lod_level >= 3:
        return
    nx, ny, nz = vox.shape
    rec = plan.record
    facades = plan.facades if plan.facades else rec.facades

    def is_solid_world(wx: float, wy: float, wz: float) -> bool:
        gx, gy, gz = world_to_grid_fn(wx, wy, wz)
        if 0 <= gx < nx and 0 <= gy < ny and 0 <= gz < nz:
            return bool(vox[gx, gy, gz] > 0)
        return False

    def set_world(wx: float, wy: float, wz: float, val: int, only_if_solid: bool = False) -> None:
        gx, gy, gz = world_to_grid_fn(wx, wy, wz)
        if 0 <= gx < nx and 0 <= gy < ny and 0 <= gz < nz:
            if only_if_solid and vox[gx, gy, gz] == 0:
                return
            vox[gx, gy, gz] = val

    def paint_outer_wall(px: float, wy: float, pz: float, onx: float, onz: float, val: int) -> None:
        """Paint the outermost solid wall voxel along the facade normal (no carving holes at coarse LOD)."""
        for d_mul in (0.0, -0.5, -1.0, -1.5):
            wx = px + onx * (d_mul * vs)
            wz = pz + onz * (d_mul * vs)
            if is_solid_world(wx, wy, wz):
                set_world(wx, wy, wz, val, only_if_solid=True)
                return

    def set_attached(
        px: float,
        wy: float,
        pz: float,
        onx: float,
        onz: float,
        val: int,
        outward_steps: int = 1,
    ) -> bool:
        """Place a facade trim voxel directly attached to the outermost solid wall cell.

        Prevents floating sills, lintels, shutters, flower boxes, and lanterns when
        polygon rasterization places the outer wall 0.5–1.0 voxel inside the edge.
        """
        wall_d: float | None = None
        for d_mul in (0.0, -0.5, -1.0, -1.5):
            if is_solid_world(px + onx * (d_mul * vs), wy, pz + onz * (d_mul * vs)):
                wall_d = d_mul
                break
        if wall_d is None:
            return False
        for step_i in range(1, outward_steps + 1):
            tx_w = px + onx * ((wall_d + step_i * 0.85) * vs)
            tz_w = pz + onz * ((wall_d + step_i * 0.85) * vs)
            set_world(tx_w, wy, tz_w, val)
        return True

    vs = voxel_size
    step = vs * 0.72
    fine = (lod_level == 0) and (vs <= 0.14)

    # 1. Recessed windows & doors with crisp frames, glass panes, sills, lintels & shutters!
    for op in plan.openings:
        if op.facade_idx >= len(facades):
            continue
        if lod_level == 1 and (op.width < 0.75 or op.height < 0.90):
            continue
        if lod_level >= 2 and (op.width < 1.40 or op.height < 1.50):
            continue

        fe = facades[op.facade_idx]
        tx, tz = fe.tangent
        onx, onz = fe.outward_normal
        u0 = op.u_center - 0.5 * op.width
        u1 = op.u_center + 0.5 * op.width
        v0 = rec.ground_floor_y + op.v_bottom
        v1 = v0 + op.height

        us = np.arange(u0, u1 + 1e-4, step)
        vs_arr = np.arange(v0, v1 + 1e-4, step)

        # Coarse LODs (1 & 2): crisp flush window/door accents without carving holes or merging bays
        if lod_level >= 1:
            pane_mat = _pal("win_glass_dark") if (lod_level >= 2 and op.kind == "window") else op.glass_palette
            inset = min(vs * 0.35, 0.25 * min(op.width, op.height))
            u_lo = u0 + inset
            u_hi = u1 - inset
            v_lo = v0 + inset
            v_hi = v1 - inset
            c_us = np.arange(u_lo, u_hi + 1e-4, vs * 0.9) if u_hi >= u_lo else np.array([op.u_center])
            c_vs = np.arange(v_lo, v_hi + 1e-4, vs * 0.9) if v_hi >= v_lo else np.array([0.5 * (v0 + v1)])
            for u in c_us:
                px = fe.p0[0] + tx * u
                pz = fe.p0[1] + tz * u
                for wy in c_vs:
                    paint_outer_wall(px, wy, pz, onx, onz, pane_mat)
            continue

        recess_steps = max(1, int(round(op.recess_m / vs)))

        if not fine:
            # Standard VoxWorld (0.25 m) frame, sill, lintel, shutters & recess
            for u in np.arange(u0 - vs, u1 + vs + 1e-4, step):
                px = fe.p0[0] + tx * u
                pz = fe.p0[1] + tz * u
                if op.sill_proj_m > 0.05:
                    set_attached(px, v0 - vs * 0.5, pz, onx, onz, op.frame_palette, outward_steps=1)
                set_world(px, v0 - vs * 0.5, pz, op.frame_palette, only_if_solid=True)
                if op.lintel_proj_m > 0.05:
                    set_attached(px, v1 + vs * 0.5, pz, onx, onz, op.frame_palette, outward_steps=1)
                set_world(px, v1 + vs * 0.5, pz, op.frame_palette, only_if_solid=True)

            for wy in vs_arr:
                for side_u in (u0 - vs * 0.6, u1 + vs * 0.6):
                    px = fe.p0[0] + tx * side_u
                    pz = fe.p0[1] + tz * side_u
                    set_world(px, wy, pz, op.frame_palette, only_if_solid=True)
                    if op.shutter_palette is not None and op.kind == "window":
                        for su in (0.6, 1.3):
                            s_u = (u0 - vs * su) if side_u < op.u_center else (u1 + vs * su)
                            spx = fe.p0[0] + tx * s_u
                            spz = fe.p0[1] + tz * s_u
                            set_attached(spx, wy, spz, onx, onz, op.shutter_palette, outward_steps=1)

            for ui, u in enumerate(us):
                px = fe.p0[0] + tx * u
                pz = fe.p0[1] + tz * u
                is_mullion_u = (op.width >= 1.15 and abs(u - op.u_center) < vs * 0.55 and op.kind in ("window", "shopfront"))
                for wy in vs_arr:
                    if op.kind == "lancet" and wy > v1 - 0.5 * op.width:
                        t = (wy - (v1 - 0.5 * op.width)) / max(0.5 * op.width, 0.25)
                        if abs(u - op.u_center) > 0.5 * op.width * (1.0 - t):
                            continue
                    for d in range(recess_steps):
                        set_world(px - onx * (d * vs), wy, pz - onz * (d * vs), 0)
                    is_mullion_v = (op.height >= 1.3 and abs(wy - (v0 + 0.55 * op.height)) < vs * 0.45 and op.kind == "window")
                    pane_mat = op.frame_palette if (is_mullion_u or is_mullion_v) else op.glass_palette
                    set_world(px - onx * (recess_steps * vs), wy, pz - onz * (recess_steps * vs), pane_mat)
                    set_world(px - onx * ((recess_steps + 1) * vs), wy, pz - onz * ((recess_steps + 1) * vs), op.interior_palette)

            if op.has_flower_box:
                for u in np.arange(u0, u1 + 1e-4, step):
                    px = fe.p0[0] + tx * u
                    pz = fe.p0[1] + tz * u
                    if set_attached(px, v0 - vs * 0.5, pz, onx, onz, _pal("timber_deep"), outward_steps=1):
                        set_attached(
                            px,
                            v0 + vs * 0.5,
                            pz,
                            onx,
                            onz,
                            _pal("flower_red") if int(u * 3) % 2 == 0 else _pal("foliage_bright"),
                            outward_steps=1,
                        )
        else:
            # Fine-voxel detail tier (<= 0.14 m, e.g. 6 cm): metric-scaled casings, projecting sills/lintels,
            # louvered shutters, true multi-pane divided-light grilles, and paneled doors with brass handles!
            frame_w = max(vs, 0.12)
            sill_steps = min(4, max(1, int(round(max(op.sill_proj_m, 0.12) / vs))))
            lintel_steps = min(3, max(1, int(round(max(op.lintel_proj_m, 0.10) / vs))))
            sill_h = max(vs, 0.10)
            lintel_h = max(vs, 0.14)

            for u in np.arange(u0 - frame_w, u1 + frame_w + 1e-4, step):
                px = fe.p0[0] + tx * u
                pz = fe.p0[1] + tz * u
                for dy in np.arange(0.0, sill_h + 1e-4, step):
                    wy_s = v0 - vs * 0.5 - dy
                    if op.sill_proj_m > 0.05:
                        set_attached(px, wy_s, pz, onx, onz, op.frame_palette, outward_steps=sill_steps)
                    set_world(px, wy_s, pz, op.frame_palette, only_if_solid=True)
                for dy in np.arange(0.0, lintel_h + 1e-4, step):
                    wy_l = v1 + vs * 0.5 + dy
                    if op.lintel_proj_m > 0.05:
                        # Stepped header molding: wider top cap
                        l_steps = lintel_steps + (1 if dy >= lintel_h - vs else 0)
                        set_attached(px, wy_l, pz, onx, onz, op.frame_palette, outward_steps=min(4, l_steps))
                    set_world(px, wy_l, pz, op.frame_palette, only_if_solid=True)

            shutter_w = max(vs * 2.0, min(0.42, 0.35 * op.width))
            louver_step = max(2, int(round(0.16 / vs)))
            for wi, wy in enumerate(vs_arr):
                for sign in (-1.0, 1.0):
                    edge_u = u0 if sign < 0 else u1
                    for du in np.arange(vs * 0.5, frame_w + 1e-4, step):
                        fu = edge_u + sign * du
                        set_world(fe.p0[0] + tx * fu, wy, fe.p0[1] + tz * fu, op.frame_palette, only_if_solid=True)
                    if op.shutter_palette is not None and op.kind == "window":
                        shutter_mat = _pal("timber_deep") if (wi % louver_step == 0) else op.shutter_palette
                        for du in np.arange(frame_w + vs * 0.4, frame_w + shutter_w + 1e-4, step):
                            su = edge_u + sign * du
                            set_attached(fe.p0[0] + tx * su, wy, fe.p0[1] + tz * su, onx, onz, shutter_mat, outward_steps=1)

            # Multi-pane divided-light grilles + paneled doors
            mullion_half = max(vs * 0.55, 0.035)
            v_bars = []
            h_bars = []
            if op.kind in ("window", "shopfront"):
                if op.width >= 0.85:
                    v_bars.append(op.u_center)
                if op.width >= 1.75:
                    v_bars.extend([u0 + op.width / 3.0, u0 + 2.0 * op.width / 3.0])
            if op.kind == "window":
                if op.height >= 1.10:
                    h_bars.append(v0 + 0.58 * op.height)
                if op.height >= 1.65:
                    h_bars.append(v0 + 0.28 * op.height)

            handle_u = u1 - 0.16
            handle_y = v0 + min(0.95, 0.48 * op.height)
            handle_mat = _pal("warm_lantern") if op.has_lantern else _pal("metal_brass") if "metal_brass" in PALETTE_BY_NAME else op.frame_palette

            for u in us:
                px = fe.p0[0] + tx * u
                pz = fe.p0[1] + tz * u
                is_mullion_u = any(abs(u - ub) < mullion_half for ub in v_bars)
                for wy in vs_arr:
                    if op.kind == "lancet" and wy > v1 - 0.5 * op.width:
                        t = (wy - (v1 - 0.5 * op.width)) / max(0.5 * op.width, 0.25)
                        if abs(u - op.u_center) > 0.5 * op.width * (1.0 - t):
                            continue
                    for d in range(recess_steps):
                        set_world(px - onx * (d * vs), wy, pz - onz * (d * vs), 0)
                    is_mullion_v = any(abs(wy - yb) < mullion_half for yb in h_bars)
                    if op.kind == "door":
                        # Paneled door leaf: raised outer frame border + recessed inner panel + door handle
                        in_upper_panel = (u0 + 0.16 <= u <= u1 - 0.16) and (v0 + 0.52 * op.height <= wy <= v1 - 0.18)
                        in_lower_panel = (u0 + 0.16 <= u <= u1 - 0.16) and (v0 + 0.18 <= wy <= v0 + 0.44 * op.height)
                        if abs(u - handle_u) < vs * 0.7 and abs(wy - handle_y) < vs * 0.7:
                            pane_mat = handle_mat
                        elif in_upper_panel or in_lower_panel:
                            pane_mat = op.frame_palette
                        else:
                            pane_mat = op.glass_palette
                    else:
                        pane_mat = op.frame_palette if (is_mullion_u or is_mullion_v) else op.glass_palette
                    # Place mullion slightly proud of glass for crisp 3D shadow relief at fine voxel sizes
                    if (is_mullion_u or is_mullion_v) and recess_steps >= 2:
                        set_world(px - onx * ((recess_steps - 1) * vs), wy, pz - onz * ((recess_steps - 1) * vs), op.frame_palette)
                    set_world(px - onx * (recess_steps * vs), wy, pz - onz * (recess_steps * vs), pane_mat)
                    set_world(px - onx * ((recess_steps + 1) * vs), wy, pz - onz * ((recess_steps + 1) * vs), op.interior_palette)

            if op.has_flower_box:
                box_out = min(4, max(2, int(round(0.20 / vs))))
                box_h = max(vs, 0.16)
                for u in np.arange(u0, u1 + 1e-4, step):
                    px = fe.p0[0] + tx * u
                    pz = fe.p0[1] + tz * u
                    ok_box = False
                    for dy in np.arange(0.0, box_h + 1e-4, step):
                        if set_attached(px, v0 - vs * 0.5 - dy, pz, onx, onz, _pal("timber_deep"), outward_steps=box_out):
                            ok_box = True
                    if ok_box:
                        for dy in np.arange(0.0, 0.14 + 1e-4, step):
                            set_attached(
                                px,
                                v0 + vs * 0.5 + dy,
                                pz,
                                onx,
                                onz,
                                _pal("flower_red") if int(u * 4.5 + dy * 8.0) % 2 == 0 else _pal("foliage_bright"),
                                outward_steps=box_out,
                            )

        # Warm glowing entrance lantern beside doors (skipped for .bld so WarmLantern=45
        # stays strictly on recessed window panes and never blooms outer corners in LOD1)
        if op.has_lantern and include_exterior_lanterns:
            lu = u1 + max(vs * 1.3, 0.25)
            lx = fe.p0[0] + tx * lu
            lz = fe.p0[1] + tz * lu
            l_out = max(1, int(round(0.14 / vs))) if fine else 1
            set_attached(lx, v0 + op.height * 0.78, lz, onx, onz, _pal("warm_lantern"), outward_steps=l_out)

    # 2. Balconies, striped shop awnings & timber porches!
    if lod_level >= 2:
        return
    for att in plan.attachments:
        if att.facade_idx >= len(facades):
            continue
        if lod_level == 1:
            if att.kind == "awning" or att.depth_m < 1.0 or (att.u1 - att.u0) < 2.5:
                continue
        fe = facades[att.facade_idx]
        tx, tz = fe.tangent
        onx, onz = fe.outward_normal
        v0 = rec.ground_floor_y + att.v_bottom
        us = np.arange(att.u0, att.u1 + 1e-4, step)
        ds = np.arange(vs, att.depth_m + 1e-4, step)

        if att.kind == "balcony":
            # Floor slab + front/side railings + flower accent
            slab_h = max(vs, 0.16) if fine else vs * 0.5
            for u in us:
                for d in ds:
                    px = fe.p0[0] + tx * u + onx * d
                    pz = fe.p0[1] + tz * u + onz * d
                    if fine:
                        for sy in np.arange(0.0, slab_h, step):
                            set_world(px, v0 - sy, pz, att.primary_palette)
                    else:
                        set_world(px, v0, pz, att.primary_palette)
            if lod_level >= 1:
                continue
            # Railing along outer lip + ends
            for u in us:
                px = fe.p0[0] + tx * u + onx * att.depth_m
                pz = fe.p0[1] + tz * u + onz * att.depth_m
                if not fine:
                    for hv in np.arange(vs, att.height + 1e-4, step):
                        if hv >= att.height - vs * 1.2 or int(round(u / vs)) % 2 == 0:
                            set_world(px, v0 + hv, pz, att.primary_palette)
                    if int(round(u / vs)) % 3 == 0:
                        set_world(px, v0 + att.height + vs * 0.6, pz, att.secondary_palette)
                else:
                    # Physical baluster spacing (~0.32 m) + top handrail + bottom curb
                    is_post = ((u - att.u0) % 0.32) < max(vs * 1.15, 0.08)
                    for hv in np.arange(vs, att.height + 1e-4, step):
                        if hv >= att.height - max(vs * 1.4, 0.10) or hv <= max(vs * 1.4, 0.10) or is_post:
                            set_world(px, v0 + hv, pz, att.primary_palette)
                    if ((u - att.u0) % 0.72) < 0.28:
                        set_world(px, v0 + att.height + vs * 0.8, pz, att.secondary_palette)
            for end_u in (att.u0, att.u1):
                for d in ds:
                    px = fe.p0[0] + tx * end_u + onx * d
                    pz = fe.p0[1] + tz * end_u + onz * d
                    set_world(px, v0 + att.height, pz, att.primary_palette)

        elif att.kind == "awning":
            # Sloped striped pixel-art shop awning!
            stripe_w = max(vs * 2.0, 0.45) if fine else (vs * 2.0)
            for u in us:
                stripe = att.primary_palette if (int(round(u / stripe_w)) % 2 == 0) else att.secondary_palette
                for d in ds:
                    drop = (d / max(att.depth_m, 0.25)) * att.height
                    px = fe.p0[0] + tx * u + onx * d
                    pz = fe.p0[1] + tz * u + onz * d
                    set_world(px, v0 + att.height - drop, pz, stripe)

        elif att.kind == "porch":
            # Timber/masonry porch columns + sloped porch canopy
            for u in us:
                for d in ds:
                    drop = (d / max(att.depth_m, 0.25)) * 0.5
                    px = fe.p0[0] + tx * u + onx * d
                    pz = fe.p0[1] + tz * u + onz * d
                    set_world(px, v0 + att.height - drop, pz, att.secondary_palette)
                    set_world(px, v0, pz, att.primary_palette)
            # Columns along outer edge (physical ~0.22 m post thickness at fine voxel sizes)
            n_cols = max(2, int(round((att.u1 - att.u0) / 2.2)) + 1)
            col_half = 0.11 if fine else 0.0
            col_offsets = np.arange(-col_half, col_half + 1e-4, step) if fine else [0.0]
            for cu in np.linspace(att.u0, att.u1, n_cols):
                for du in col_offsets:
                    for dd in col_offsets:
                        px = fe.p0[0] + tx * (float(cu) + float(du)) + onx * (att.depth_m + float(dd))
                        pz = fe.p0[1] + tz * (float(cu) + float(du)) + onz * (att.depth_m + float(dd))
                        for hv in np.arange(0.0, att.height - 0.3, step):
                            set_world(px, v0 + hv, pz, att.primary_palette)


def _rasterize_fixtures(
    vox: np.ndarray,
    plan: ArchitecturePlan,
    world_to_grid_fn,
    voxel_size: float,
    lod_level: int = 0,
) -> None:
    """Stamp chimneys, dormers, bell towers, turrets, HVAC, water tanks, dishes & solar arrays."""
    nx, ny, nz = vox.shape
    f = plan.record.frame
    vs = voxel_size
    step = vs * 0.78

    def set_local(lx: float, wy: float, lz: float, val: int) -> None:
        wx, wz = f.local_to_world(lx, lz)
        gx, gy, gz = world_to_grid_fn(float(wx), wy, float(wz))
        if 0 <= gx < nx and 0 <= gy < ny and 0 <= gz < nz:
            vox[gx, gy, gz] = val

    for fix in plan.fixtures:
        if lod_level == 1:
            if fix.kind in ("hvac", "tank", "dish", "solar"):
                continue
            if fix.kind == "dormer" and fix.size_x < 1.6:
                continue
        elif lod_level >= 2:
            if fix.kind not in ("bell_tower", "turret") or fix.size_y < 3.0:
                continue

        hx, hz = 0.5 * fix.size_x, 0.5 * fix.size_z
        lxs = np.arange(fix.local_x - hx, fix.local_x + hx + 1e-4, step)
        lzs = np.arange(fix.local_z - hz, fix.local_z + hz + 1e-4, step)
        wys = np.arange(fix.base_y, fix.base_y + fix.size_y + 1e-4, step)

        if fix.kind == "chimney":
            for wy in wys:
                is_cap = wy >= fix.base_y + fix.size_y - vs * 1.4
                for lx in lxs:
                    for lz in lzs:
                        set_local(lx, wy, lz, fix.secondary_palette if is_cap else fix.primary_palette)
            # Chimney flue rim overhang (LOD0 only; at >=0.5m voxels a 1-voxel overhang balloons)
            if lod_level == 0:
                for lx in np.arange(fix.local_x - hx - vs, fix.local_x + hx + vs + 1e-4, step):
                    for lz in np.arange(fix.local_z - hz - vs, fix.local_z + hz + vs + 1e-4, step):
                        set_local(lx, fix.base_y + fix.size_y - vs * 1.8, lz, fix.secondary_palette)

        elif fix.kind == "dormer":
            eave_h = fix.size_y * 0.62
            for wy in wys:
                dy = wy - fix.base_y
                for lx in lxs:
                    for lz in lzs:
                        dx_n = abs(lx - fix.local_x) / max(hx, 0.25)
                        if dy <= eave_h:
                            # Front window pane in center of dormer
                            is_win = (dx_n < 0.48 and 0.18 * eave_h < dy < 0.85 * eave_h and abs(lz - fix.local_z) > hz * 0.55)
                            set_local(lx, wy, lz, fix.accent_palette if is_win else fix.primary_palette)
                        else:
                            # Pitched gable roof on dormer
                            t = (dy - eave_h) / max(fix.size_y - eave_h, 0.25)
                            if dx_n <= max(0.0, 1.0 - t) + 0.18:
                                set_local(lx, wy, lz, fix.secondary_palette)

        elif fix.kind in ("bell_tower", "turret"):
            shaft_h = fix.size_y * (0.58 if fix.kind == "bell_tower" else 0.48)
            for wy in wys:
                dy = wy - fix.base_y
                if dy <= shaft_h:
                    for lx in lxs:
                        for lz in lzs:
                            dx_n = abs(lx - fix.local_x) / max(hx, 0.25)
                            dz_n = abs(lz - fix.local_z) / max(hz, 0.25)
                            # Cylindrical turret vs square bell tower
                            if fix.kind == "turret" and (dx_n * dx_n + dz_n * dz_n) > 1.05:
                                continue
                            # Belfry arches near top of shaft
                            is_arch = (0.72 * shaft_h < dy < 0.92 * shaft_h and (dx_n < 0.35 or dz_n < 0.35) and max(dx_n, dz_n) > 0.72)
                            set_local(lx, wy, lz, fix.accent_palette if is_arch else fix.primary_palette)
                else:
                    # Tapered pyramidal/conical spire!
                    t = (dy - shaft_h) / max(fix.size_y - shaft_h, 0.25)
                    rad = max(0.05, 1.0 - t)
                    for lx in lxs:
                        for lz in lzs:
                            dx_n = abs(lx - fix.local_x) / max(hx, 0.25)
                            dz_n = abs(lz - fix.local_z) / max(hz, 0.25)
                            inside = (dx_n * dx_n + dz_n * dz_n <= rad * rad) if fix.kind == "turret" else (max(dx_n, dz_n) <= rad)
                            if inside:
                                set_local(lx, wy, lz, fix.secondary_palette)

        elif fix.kind == "hvac":
            for wy in wys:
                for lx in lxs:
                    for lz in lzs:
                        is_vent = (wy >= fix.base_y + fix.size_y - vs * 1.2 and abs(lx - fix.local_x) < hx * 0.6 and abs(lz - fix.local_z) < hz * 0.6)
                        set_local(lx, wy, lz, fix.secondary_palette if is_vent else fix.primary_palette)

        elif fix.kind == "tank":
            # Cylindrical rooftop water tank on legs (Jonas Hietala's `tank()`!)
            leg_h = fix.size_y * 0.30
            for wy in wys:
                dy = wy - fix.base_y
                for lx in lxs:
                    for lz in lzs:
                        dx_n = abs(lx - fix.local_x) / max(hx, 0.25)
                        dz_n = abs(lz - fix.local_z) / max(hz, 0.25)
                        if dy < leg_h:
                            if dx_n > 0.55 and dz_n > 0.55:
                                set_local(lx, wy, lz, fix.secondary_palette)
                        elif dx_n * dx_n + dz_n * dz_n <= 1.0:
                            set_local(lx, wy, lz, fix.primary_palette)

        elif fix.kind == "dish":
            # Mast + tilted parabolic dish (Jonas Hietala's `dish()`!)
            for wy in wys:
                set_local(fix.local_x, wy, fix.local_z, fix.primary_palette)
            top_y = fix.base_y + fix.size_y
            for lx in lxs:
                for lz in lzs:
                    r2 = ((lx - fix.local_x) / max(hx, 0.2)) ** 2 + ((lz - fix.local_z) / max(hz, 0.2)) ** 2
                    if r2 <= 1.0:
                        set_local(lx, top_y - 0.3 * (1.0 - r2), lz, fix.secondary_palette)

        elif fix.kind == "solar":
            for lx in lxs:
                for lz in lzs:
                    is_frame = abs(lx - fix.local_x) > hx - vs or abs(lz - fix.local_z) > hz - vs
                    set_local(lx, fix.base_y + vs, lz, fix.secondary_palette if is_frame else fix.primary_palette)


def _voxelize_plan_on_grid(
    plan: ArchitecturePlan,
    wx_2d: np.ndarray,
    wz_2d: np.ndarray,
    y0: float,
    ny: int,
    voxel_size: float,
    world_to_grid_fn,
    terrain_y_2d: Optional[np.ndarray] = None,
    lod_level: int = 0,
    include_exterior_lanterns: bool = True,
) -> np.ndarray:
    """Core shared continuous-to-voxel rasterizer for BOTH local OBB grids and world grids."""
    nx, nz = wx_2d.shape
    vox = np.zeros((nx, ny, nz), dtype=np.uint8)
    rec = plan.record
    vs = voxel_size
    seed = abs(hash(f"{rec.site_name}:{rec.building_id}")) & 0xFFFF

    # Track highest solid wall elevation per column so lower roofs NEVER bleed through taller wings!
    wall_top_2d = np.full((nx, nz), -np.inf, dtype=np.float32)

    # --- 1. Fill all VolumeMass tiers (podium, wings, stepped upper core, towers) ---
    for mi, mass in enumerate(plan.masses):
        inside = contains_xy(mass.footprint, wx_2d, wz_2d)
        if not np.any(inside):
            continue

        wall_top_2d = np.where(inside & (mass.eave_y > wall_top_2d), np.float32(mass.eave_y), wall_top_2d)

        # Compute vertical voxel bounds for this mass
        if terrain_y_2d is not None and mi == 0:
            base_2d = np.minimum(np.float32(mass.base_y), terrain_y_2d - 1.0)
        else:
            base_2d = np.full((nx, nz), np.float32(mass.base_y), dtype=np.float32)

        iy_lo = max(0, int(math.floor((float(np.min(base_2d[inside])) - y0) / vs)))
        iy_hi = min(ny, int(math.ceil((mass.eave_y - y0) / vs)))
        if iy_hi <= iy_lo:
            continue

        # Generate clustered material arrays for plinth, lower wall, upper wall
        sl_h = iy_hi - iy_lo
        plinth_pat = _clustered_wall_pattern(nx, sl_h, nz, mass.plinth_family, seed + mi * 7, voxel_size=vs)
        lower_pat = _clustered_wall_pattern(nx, sl_h, nz, mass.wall_family, seed + mi * 13 + 3, voxel_size=vs)
        upper_pat = _clustered_wall_pattern(nx, sl_h, nz, mass.upper_wall_family, seed + mi * 19 + 5, voxel_size=vs)

        plinth_top_y = rec.ground_floor_y + mass.plinth_height_m
        trim_base = _family(mass.trim_family)[1]
        trim_light = _family(mass.trim_family)[2]
        fine = (lod_level == 0) and (vs <= 0.14)
        cornice_half = max(vs * 0.75, 0.16) if fine else (vs * 0.75)
        belt_half = max(vs * 0.65, 0.12) if fine else (vs * 0.65)
        cornice_lip = contains_xy(mass.footprint.buffer(max(vs * 1.2, 0.12)), wx_2d, wz_2d) & (~inside) if (fine and mass.has_cornice) else None

        ys = y0 + (np.arange(iy_lo, iy_hi, dtype=np.float32) + 0.5) * vs
        for k, wy in enumerate(ys):
            iy = iy_lo + k
            col_ok = inside & (wy >= base_2d) & (wy <= mass.eave_y)
            if not np.any(col_ok):
                continue

            if wy <= plinth_top_y and mass.plinth_height_m > 0.05:
                mat_slice = plinth_pat[:, k, :]
            elif wy >= mass.upper_split_y:
                mat_slice = upper_pat[:, k, :]
            else:
                mat_slice = lower_pat[:, k, :]

            # Cornice band at top of each mass & belt course between stories
            is_cornice = (lod_level <= 1) and mass.has_cornice and (abs(wy - (mass.eave_y - vs * 0.6)) < cornice_half)
            is_belt = (lod_level == 0) and mass.has_belt_course and (wy > plinth_top_y + 1.5) and (abs((wy - rec.ground_floor_y) % 3.2) < belt_half)
            if is_cornice:
                mat_slice = np.full((nx, nz), trim_light, dtype=np.uint8)
            elif is_belt:
                mat_slice = np.full((nx, nz), trim_base, dtype=np.uint8)

            vox[:, iy, :] = np.where(col_ok, mat_slice, vox[:, iy, :])
            if is_cornice and cornice_lip is not None and (wy >= mass.eave_y - vs * 1.6):
                vox[:, iy, :] = np.where(cornice_lip & (vox[:, iy, :] == 0), trim_light, vox[:, iy, :])

        # Southwest adobe vigas (protruding roof beam stubs near eave, LOD0 only)
        if lod_level == 0 and mass.has_vigas:
            viga_iy = int(round((mass.eave_y - 0.5 - y0) / vs))
            if 0 <= viga_iy < ny:
                dil = contains_xy(mass.footprint.buffer(vs * 1.4), wx_2d, wz_2d) & (~inside)
                beam_mask = dil & (((np.arange(nx)[:, None] + np.arange(nz)[None, :]) % 5) == 0)
                vox[:, viga_iy, :] = np.where(beam_mask, _pal("timber_deep"), vox[:, viga_iy, :])

    # --- 2. Stamp multi-wing RoofPatch surfaces (suppressed where buried under upper tiers!) ---
    if plan.roof_patches:
        roof_top, roof_eave, owner_idx = evaluate_roof_patches(plan.roof_patches, wx_2d, wz_2d)
        has_roof = (owner_idx >= 0) & np.isfinite(roof_top)
        # CRITICAL: never bury a lower podium roof inside a taller wing!
        exposed_roof = has_roof & (roof_top >= wall_top_2d - 0.15)

        if np.any(exposed_roof):
            # Precompute clustered texture per unique roof palette family
            fam_patterns: Dict[str, np.ndarray] = {}
            for rp in plan.roof_patches:
                fam = rp.roof_palette_override or rec.roof_family
                if fam not in fam_patterns:
                    fam_patterns[fam] = _clustered_roof_pattern(nx, nz, fam, seed + 101, voxel_size=vs)

            # Build winning roof material 2D map + subtle ridge cap (using roof's own dark/light shade, NEVER wall color!)
            roof_mat_2d = np.zeros((nx, nz), dtype=np.uint8)
            ridge_mat_2d = np.zeros((nx, nz), dtype=np.uint8)
            for idx, rp in enumerate(plan.roof_patches):
                m = exposed_roof & (owner_idx == idx)
                if not np.any(m):
                    continue
                fam = rp.roof_palette_override or rec.roof_family
                roof_mat_2d = np.where(m, fam_patterns[fam], roof_mat_2d)
                # Use the roof family's own dark shade (index 0) for crisp ridge tiles!
                ridge_mat_2d = np.where(m, _family(fam)[0], ridge_mat_2d)

            # Detect true local ridge lines (not wide flat plateaus!)
            rt_pad = np.pad(np.where(exposed_roof, roof_top, -1e6), 1, mode="edge")
            local_max = np.maximum.reduce([
                rt_pad[:-2, 1:-1], rt_pad[2:, 1:-1], rt_pad[1:-1, :-2], rt_pad[1:-1, 2:]
            ])
            local_min = np.minimum.reduce([
                rt_pad[:-2, 1:-1], rt_pad[2:, 1:-1], rt_pad[1:-1, :-2], rt_pad[1:-1, 2:]
            ])
            is_true_ridge_2d = exposed_roof & (roof_top >= local_max - 0.05) & ((roof_top - local_min) > vs * 0.25)

            # Close gable ends under pitched roofs with upper wall material!
            gable_wall_base = _family(rec.upper_wall_family)[1]
            # Roof shell thickness stays watertight without inflating building height on coarse LODs
            shell_thick = max(vs * (2.1 if lod_level == 0 else 1.45), 0.55)
            top_pad = vs * (0.30 if lod_level == 0 else 0.15)
            max_r_y = float(np.max(roof_top[exposed_roof]))
            min_r_y = float(np.min(roof_eave[exposed_roof]))
            ry_lo = max(0, int(math.floor((min_r_y - y0) / vs)))
            ry_hi = min(ny, int(math.ceil((max_r_y + vs - y0) / vs)))

            for iy in range(ry_lo, ry_hi):
                wy = y0 + (iy + 0.5) * vs
                # Roof cladding shell
                in_shell = exposed_roof & (wy >= roof_eave - vs * 0.4) & (wy <= roof_top + top_pad) & (wy >= roof_top - shell_thick)
                # Gable/attic solid fill beneath roof inside the building footprint
                in_gable = exposed_roof & (wy >= roof_eave - vs * 0.2) & (wy < roof_top - shell_thick) & (wall_top_2d > -1e5)
                if np.any(in_gable):
                    vox[:, iy, :] = np.where(in_gable & (vox[:, iy, :] == 0), gable_wall_base, vox[:, iy, :])
                if np.any(in_shell):
                    is_ridge = (lod_level <= 1) and in_shell & is_true_ridge_2d & (wy >= roof_top - vs * 0.85)
                    col_mat = np.where(is_ridge, ridge_mat_2d, roof_mat_2d)
                    vox[:, iy, :] = np.where(in_shell, col_mat, vox[:, iy, :])

            # Flat roof parapet wall along exposed perimeter (constant ~0.75m world height across all LODs)
            parapet_vox = max(1, int(round(0.75 / vs)))
            for idx, rp in enumerate(plan.roof_patches):
                if rp.shape != "flat":
                    continue
                m = exposed_roof & (owner_idx == idx)
                if not np.any(m):
                    continue
                # Perimeter = inside m with at least one 4-neighbor outside m
                p = np.pad(m, 1, mode="constant", constant_values=False)
                edge = m & (~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]))
                parapet_base = int(round((rp.eave_y + 0.35 - y0) / vs))
                parapet_mat = _family(rec.trim_family)[2]
                for dy in range(parapet_vox):
                    iy = parapet_base + dy
                    if 0 <= iy < ny:
                        vox[:, iy, :] = np.where(edge, parapet_mat, vox[:, iy, :])

    # --- 3. Openings (recessed windows, doors, frames, sills, shutters) & attachments ---
    _rasterize_openings_and_attachments(
        vox,
        plan,
        world_to_grid_fn,
        vs,
        y0,
        lod_level=lod_level,
        include_exterior_lanterns=include_exterior_lanterns,
    )

    # --- 4. Roof fixtures (chimneys, dormers, turrets, bell towers, HVAC, tanks, dishes, solar) ---
    _rasterize_fixtures(vox, plan, world_to_grid_fn, vs, lod_level=lod_level)

    return vox


# ---------------------------------------------------------------------------
# Public Entrypoint 1: OBB-Aligned Local Semantic Grid (for .vox & Pixel Art)
# ---------------------------------------------------------------------------

def voxelize_local_grid(
    plan: ArchitecturePlan,
    voxel_size: float = 0.25,
    max_axis_voxels: int = 512,
    lod_level: int = 0,
    allow_coarsen: bool = True,
) -> SemanticGrid:
    """Sample an `ArchitecturePlan` into a crisp OBB-aligned local `SemanticGrid`.

    Accepts any positive `voxel_size` in meters (e.g. `0.06` for 6 cm high-detail
    voxels, `0.125`, `0.25`, `0.50`). When `allow_coarsen=True` (default), mega-landmarks
    exceeding `max_axis_voxels` automatically adapt their pitch to keep RAM bounded.
    """
    if voxel_size <= 0:
        raise ValueError(f"voxel_size must be > 0, got {voxel_size}")
    rec = plan.record
    f = rec.frame
    margin_xz = 3.0 if lod_level == 0 else max(2.0, voxel_size * 2.0)

    # Adaptive voxel pitch only for giant 100m+ resorts so we never blow RAM
    span_x = f.length_x + 2.0 * margin_xz
    span_z = f.width_z + 2.0 * margin_xz
    eff_vs = float(voxel_size)
    if allow_coarsen and max_axis_voxels > 0 and max(span_x, span_z) / eff_vs > max_axis_voxels:
        eff_vs = max(span_x, span_z) / float(max_axis_voxels)
        if voxel_size < 0.20:
            # Fine voxel sizes degrade gracefully to the nearest 1 cm instead of jumping to 25 cm
            eff_vs = math.ceil(eff_vs * 100.0) / 100.0
        else:
            # Snap to clean VoxWorld architectural pitch (0.5m, 0.75m, 1.0m)
            eff_vs = math.ceil(eff_vs * 4.0) / 4.0

    # Determine world Y bounds across masses, roofs, and fixtures
    y0 = rec.ground_floor_y - 0.5
    max_y = rec.ground_floor_y + rec.wall_height_m + rec.roof_height_m + 3.0
    for m in plan.masses:
        max_y = max(max_y, m.eave_y + m.roof_height_m + 2.0)
    for rp in plan.roof_patches:
        max_y = max(max_y, rp.eave_y + rp.cap_m + 2.0)
    for fix in plan.fixtures:
        max_y = max(max_y, fix.base_y + fix.size_y + 1.5)

    lx0 = -0.5 * f.length_x - margin_xz
    lz0 = -0.5 * f.width_z - margin_xz
    nx = max(4, int(math.ceil(span_x / eff_vs)))
    nz = max(4, int(math.ceil(span_z / eff_vs)))
    ny = max(4, int(math.ceil((max_y - y0) / eff_vs)))

    lxs = lx0 + (np.arange(nx, dtype=np.float64) + 0.5) * eff_vs
    lzs = lz0 + (np.arange(nz, dtype=np.float64) + 0.5) * eff_vs
    gx_l, gz_l = np.meshgrid(lxs, lzs, indexing="ij")
    wx_2d, wz_2d = f.local_to_world(gx_l, gz_l)

    c, s = math.cos(f.yaw), math.sin(f.yaw)
    inv_vs = 1.0 / eff_vs

    def world_to_grid(wx: float, wy: float, wz: float) -> Tuple[int, int, int]:
        dx = wx - f.center_x
        dz = wz - f.center_z
        lx = dx * c + dz * s
        lz = -dx * s + dz * c
        return (
            int(math.floor((lx - lx0) * inv_vs)),
            int(math.floor((wy - y0) * inv_vs)),
            int(math.floor((lz - lz0) * inv_vs)),
        )

    vox = _voxelize_plan_on_grid(
        plan, wx_2d, wz_2d, y0, ny, eff_vs, world_to_grid, terrain_y_2d=None, lod_level=lod_level
    )

    # Tiny-building safeguard at coarse LODs (e.g. a 2.5m shed sampled at 1.0m–2.0m):
    # guarantee at least a minimal proxy mass instead of an empty grid.
    if not np.any(vox > 0):
        wall_mat = _family(rec.wall_family)[1]
        roof_mat = _family(rec.roof_family)[1]
        cx_i = nx // 2
        cz_i = nz // 2
        h_vox = max(2, int(round((rec.wall_height_m + rec.roof_height_m) / eff_vs)))
        h_vox = min(h_vox, ny)
        vox[cx_i, :max(1, h_vox - 1), cz_i] = wall_mat
        vox[cx_i, max(1, h_vox - 1):h_vox, cz_i] = roof_mat

    return SemanticGrid(
        voxels=vox,
        voxel_size=eff_vs,
        origin_local=(lx0, y0, lz0),
        center_world_xz=(f.center_x, f.center_z),
        yaw_rad=f.yaw,
        building_id=rec.building_id,
        site_name=rec.site_name,
        name=rec.name,
        provenance=plan.massing_provenance,
        lod_level=lod_level,
    )


def voxelize_local_lods(
    plan: ArchitecturePlan,
    base_voxel_size: float = 0.25,
    lod_levels: Tuple[int, ...] = (1, 2),
    max_axis_voxels: int = 512,
    snap_voxworld: bool = True,
    allow_coarsen: bool = True,
) -> List[SemanticGrid]:
    """Generate coarser same-world-size LOD `SemanticGrid`s for `lod_levels` (e.g. `(1, 2)`)."""
    grids: List[SemanticGrid] = []
    for lvl in sorted({int(k) for k in lod_levels if int(k) >= 1}):
        _scale, lod_vs = lod_voxel_size(base_voxel_size, lvl, snap_voxworld=snap_voxworld)
        grids.append(
            voxelize_local_grid(
                plan,
                voxel_size=lod_vs,
                max_axis_voxels=max_axis_voxels,
                lod_level=lvl,
                allow_coarsen=allow_coarsen,
            )
        )
    return grids


# ---------------------------------------------------------------------------
# Public Entrypoint 2: World-Space 0.25m DEM-Grounded Sparse 8x8x8 Bricks
# ---------------------------------------------------------------------------

def _erode_6(mask: np.ndarray) -> np.ndarray:
    """One 6-connected morphological erosion step (boundary voxels are treated as exposed)."""
    if mask.shape[0] < 3 or mask.shape[1] < 3 or mask.shape[2] < 3:
        return np.zeros_like(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    out[1:-1, 1:-1, 1:-1] = (
        mask[1:-1, 1:-1, 1:-1]
        & mask[:-2, 1:-1, 1:-1] & mask[2:, 1:-1, 1:-1]
        & mask[1:-1, :-2, 1:-1] & mask[1:-1, 2:, 1:-1]
        & mask[1:-1, 1:-1, :-2] & mask[1:-1, 1:-1, 2:]
    )
    return out


def _hollow_interior(vox: np.ndarray, shell_cells: int = 2) -> np.ndarray:
    """Hollow buried interior voxels while preserving a `shell_cells`-thick exterior shell.

    Default `shell_cells=2` keeps every `.bld` wall, roof, gable, and eave at least
    0.50 m (2 cells) thick so VoxWorld's CoarseClipmap64 LOD2 (>=32 solid cells per
    2 m brick) and `compute_roof_normal()` never Swiss-cheese, while still discarding
    deep buried bricks inside large hotels and resorts.
    """
    if shell_cells <= 0:
        return vox
    eroded = vox > 0
    for _ in range(shell_cells):
        eroded = _erode_6(eroded)
        if not np.any(eroded):
            return vox
    out = vox.copy()
    out[eroded] = 0
    return out


_PALETTE_TO_VOXWORLD_LUT = np.array(
    [palette_index_to_voxworld_mat(i) for i in range(256)], dtype=np.uint8
)


def voxelize_world_bricks(
    plan: ArchitecturePlan,
    dem: TerrainDEM,
    voxel_size: float = 0.25,
    bricks: Optional[Dict[Tuple[int, int, int], bytearray]] = None,
    hollow: bool = True,
    shell_cells: int = 2,
) -> Dict[Tuple[int, int, int], bytearray]:
    """Sample `plan` directly in world 0.25m voxels grounded into `dem` and pack into 8×8×8 bricks.

    Every non-zero voxel byte is strictly a VoxWorld architectural `MaterialId`
    (`30..43, 45, 67, 68, 69`), with 2-cell (0.50 m) thick shells and `WarmLantern (45)`
    restricted to recessed window panes.
    """
    if bricks is None:
        bricks = {}
    rec = plan.record
    vs = voxel_size
    inv_vs = 1.0 / vs

    minx, minz, maxx, maxz = rec.footprint.bounds
    margin = 2.5
    ix0 = int(math.floor((minx - margin) * inv_vs))
    ix1 = int(math.ceil((maxx + margin) * inv_vs))
    iz0 = int(math.floor((minz - margin) * inv_vs))
    iz1 = int(math.ceil((maxz + margin) * inv_vs))
    nx = max(1, ix1 - ix0)
    nz = max(1, iz1 - iz0)

    wxs = (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * vs
    wzs = (np.arange(iz0, iz1, dtype=np.float64) + 0.5) * vs
    wx_2d, wz_2d = np.meshgrid(wxs, wzs, indexing="ij")
    terrain_y_2d = dem.sample_world_xz(wx_2d, wz_2d).astype(np.float32)

    min_ty = float(np.min(terrain_y_2d)) - 1.25
    max_y = rec.ground_floor_y + rec.wall_height_m + rec.roof_height_m + 3.0
    for m in plan.masses:
        max_y = max(max_y, m.eave_y + m.roof_height_m + 2.0)
    for rp in plan.roof_patches:
        max_y = max(max_y, rp.eave_y + rp.cap_m + 2.0)
    for fix in plan.fixtures:
        max_y = max(max_y, fix.base_y + fix.size_y + 1.5)

    iy0 = int(math.floor(min_ty * inv_vs))
    iy1 = int(math.ceil(max_y * inv_vs))
    ny = max(1, iy1 - iy0)
    y0 = iy0 * vs

    def world_to_grid(wx: float, wy: float, wz: float) -> Tuple[int, int, int]:
        return (
            int(math.floor(wx * inv_vs)) - ix0,
            int(math.floor(wy * inv_vs)) - iy0,
            int(math.floor(wz * inv_vs)) - iz0,
        )

    # Chunk very large world footprints into 256x256 XZ tiles so we stay fast & low-RAM
    tile = 256
    for tx0 in range(0, nx, tile):
        tx1 = min(nx, tx0 + tile)
        for tz0 in range(0, nz, tile):
            tz1 = min(nz, tz0 + tile)
            sub_wx = wx_2d[tx0:tx1, tz0:tz1]
            sub_wz = wz_2d[tx0:tx1, tz0:tz1]
            sub_ty = terrain_y_2d[tx0:tx1, tz0:tz1]
            # Skip tiles with zero footprint overlap
            if not np.any(contains_xy(rec.footprint.buffer(margin), sub_wx, sub_wz)):
                continue

            def sub_w2g(wx: float, wy: float, wz: float, _tx0=tx0, _tz0=tz0) -> Tuple[int, int, int]:
                gx, gy, gz = world_to_grid(wx, wy, wz)
                return gx - _tx0, gy, gz - _tz0

            sub_vox = _voxelize_plan_on_grid(
                plan,
                sub_wx,
                sub_wz,
                y0,
                ny,
                vs,
                sub_w2g,
                terrain_y_2d=sub_ty,
                include_exterior_lanterns=False,
            )
            if hollow:
                sub_vox = _hollow_interior(sub_vox, shell_cells=shell_cells)

            # Map artist palette indices -> voxworld architectural MaterialId (30..43, 45, 67..69)
            mat_vox = _PALETTE_TO_VOXWORLD_LUT[sub_vox]

            # Pack non-zero voxels into 8x8x8 bricks using exact `lx + 8*(ly + 8*lz)` layout
            nz_coords = np.argwhere(mat_vox > 0)
            if len(nz_coords) == 0:
                continue
            vals = mat_vox[nz_coords[:, 0], nz_coords[:, 1], nz_coords[:, 2]]
            gx_all = nz_coords[:, 0] + ix0 + tx0
            gy_all = nz_coords[:, 1] + iy0
            gz_all = nz_coords[:, 2] + iz0 + tz0

            bx_all = gx_all >> 3
            by_all = gy_all >> 3
            bz_all = gz_all >> 3
            lx_all = gx_all & 7
            ly_all = gy_all & 7
            lz_all = gz_all & 7
            cell_all = lx_all + 8 * (ly_all + 8 * lz_all)

            # Group by brick for fast bulk insertion
            for bx, by, bz, cell, v in zip(
                bx_all.tolist(), by_all.tolist(), bz_all.tolist(), cell_all.tolist(), vals.tolist()
            ):
                key = (bx, by, bz)
                buf = bricks.get(key)
                if buf is None:
                    buf = bytearray(512)
                    bricks[key] = buf
                buf[cell] = v

    return bricks


# ---------------------------------------------------------------------------
# Public Entrypoint 3: Naive Legacy Extrude-and-Cap Baseline (for BEFORE/AFTER)
# ---------------------------------------------------------------------------

def voxelize_legacy_extrude(
    rec: BuildingRecord,
    voxel_size: float = 0.25,
    max_axis_voxels: int = 512,
) -> SemanticGrid:
    """Faithful replica of `voxworld`'s old naive 'extrude 2D polygon up & cap' pipeline.

    Used purely for honest side-by-side BEFORE vs AFTER contact sheets so the
    leap from flat extruded prisms to multi-wing pixel-art architecture is clear.
    """
    f = rec.frame
    margin = 2.0
    span_x = f.length_x + 2.0 * margin
    span_z = f.width_z + 2.0 * margin
    eff_vs = voxel_size
    if max(span_x, span_z) / eff_vs > max_axis_voxels:
        eff_vs = math.ceil((max(span_x, span_z) / float(max_axis_voxels)) * 4.0) / 4.0

    # Old bake_gis_buildings.py simply extruded the entire footprint uniformly to wall_h + flat/simple roof
    wall_h = min(rec.wall_height_m, 14.0 if rec.footprint.area > 3000.0 else rec.wall_height_m)
    roof_h = 2.5 if rec.roof_shape != "flat" else 0.5
    lx0 = -0.5 * f.length_x - margin
    lz0 = -0.5 * f.width_z - margin
    nx = max(8, int(math.ceil(span_x / eff_vs)))
    nz = max(8, int(math.ceil(span_z / eff_vs)))
    ny = max(8, int(math.ceil((wall_h + roof_h + 1.5) / eff_vs)))

    lxs = lx0 + (np.arange(nx, dtype=np.float64) + 0.5) * eff_vs
    lzs = lz0 + (np.arange(nz, dtype=np.float64) + 0.5) * eff_vs
    gx_l, gz_l = np.meshgrid(lxs, lzs, indexing="ij")
    wx_2d, wz_2d = f.local_to_world(gx_l, gz_l)

    inside = contains_xy(rec.footprint, wx_2d, wz_2d)
    vox = np.zeros((nx, ny, nz), dtype=np.uint8)
    wall_mat = _family(rec.wall_family)[1]
    roof_mat = _family(rec.roof_family)[1]

    wall_iy = min(ny - 1, max(1, int(round(wall_h / eff_vs))))
    for iy in range(wall_iy):
        vox[:, iy, :] = np.where(inside, wall_mat, 0)

    # Flat/simple uniform cap on top
    cap_iy = min(ny, wall_iy + max(1, int(round(roof_h * 0.45 / eff_vs))))
    for iy in range(wall_iy, cap_iy):
        vox[:, iy, :] = np.where(inside, roof_mat, 0)

    return SemanticGrid(
        voxels=vox,
        voxel_size=eff_vs,
        origin_local=(lx0, rec.ground_floor_y, lz0),
        center_world_xz=(f.center_x, f.center_z),
        yaw_rad=f.yaw,
        building_id=rec.building_id,
        site_name=rec.site_name,
        name=f"{rec.name} (Legacy Extrude)",
        provenance="legacy_extrude",
    )
