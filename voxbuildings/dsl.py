"""Stage 3: Jonas Hietala-inspired Architectural Geometry DSL & 10 Regional Kits.

Like the blog post's Lua primitives (`box`, `tube`, `ball`, `slab`) and helpers
(`block`, `windows`, `tank`, `dish`, `greenhouse`, `courtyard`, `shop`, `terraces`),
this module compiles each canonical BuildingRecord into an immutable metric
`ArchitecturePlan` made of continuous 3D architectural elements.

That single continuous plan is then sampled independently into:
  1. An OBB-aligned local semantic voxel grid -> crisp MagicaVoxel `.vox`
  2. A world-coordinate DEM-grounded sparse brick grid -> drop-in `VOXBLD06` `.bld`
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from shapely.geometry import LineString, Point, Polygon

from voxbuildings.graph import BuildingRecord, FacadeEdge, _extract_facade_edges, stable_hash_unit
from voxbuildings.massing import MassingResult, RoofPatch, build_automatic_massing, evaluate_roof_patches
from voxbuildings.palette import MATERIAL_FAMILIES, PALETTE_BY_NAME, Role


@dataclass(frozen=True)
class VolumeMass:
    """Extruded polygonal mass with a parametric roof profile & optional overhang."""
    footprint: Polygon               # World coordinates (x, z)
    base_y: float                    # Absolute world Y (meters), floor base
    eave_y: float                    # Absolute world Y, top of vertical wall
    roof_shape: str                  # flat, gabled, hipped, pyramidal, mansard, skillion, dome
    roof_height_m: float
    eave_overhang_m: float
    roof_thickness_m: float
    ridge_along_x: bool
    plinth_height_m: float
    plinth_family: str
    wall_family: str
    upper_wall_family: str
    upper_split_y: float             # World Y where upper wall material begins
    roof_family: str
    trim_family: str
    has_parapet: bool = False
    has_belt_course: bool = False
    has_cornice: bool = True
    has_corner_quoins: bool = False
    has_vigas: bool = False


@dataclass(frozen=True)
class FacadeOpening:
    """A single architectural window or door defined in continuous facade (u, v) coordinates."""
    facade_idx: int
    kind: str                        # "window", "door", "shopfront", "lancet", "barn_door"
    u_center: float                  # meters along facade edge
    v_bottom: float                  # meters above building ground_floor_y
    width: float
    height: float
    recess_m: float                  # depth carved into wall (>= 0.25m = 1 voxel)
    sill_proj_m: float               # outward sill projection
    lintel_proj_m: float             # outward lintel projection
    frame_palette: int
    glass_palette: int
    interior_palette: int
    is_lit: bool
    shutter_palette: int | None = None
    has_flower_box: bool = False
    has_lantern: bool = False


@dataclass(frozen=True)
class FacadeAttachment:
    """Balcony, porch, striped shop awning, or timber bracket attached to a facade."""
    facade_idx: int
    kind: str                        # "balcony", "awning", "porch", "signboard"
    u0: float
    u1: float
    v_bottom: float
    height: float
    depth_m: float                   # projection outward from wall
    primary_palette: int
    secondary_palette: int


@dataclass(frozen=True)
class RoofFixture:
    """Chimney, dormer, cupola/turret, bell tower, HVAC unit, water tank, dish, or solar array."""
    kind: str                        # "chimney", "dormer", "bell_tower", "turret", "hvac", "tank", "dish", "solar"
    local_x: float                   # building OBB local X (meters)
    local_z: float                   # building OBB local Z (meters)
    base_y: float                    # absolute world Y
    size_x: float
    size_y: float
    size_z: float
    primary_palette: int
    secondary_palette: int
    accent_palette: int = 0


@dataclass
class ArchitecturePlan:
    record: BuildingRecord
    masses: list[VolumeMass] = field(default_factory=list)
    roof_patches: list[RoofPatch] = field(default_factory=list)
    facades: list[FacadeEdge] = field(default_factory=list)
    openings: list[FacadeOpening] = field(default_factory=list)
    attachments: list[FacadeAttachment] = field(default_factory=list)
    fixtures: list[RoofFixture] = field(default_factory=list)
    massing_provenance: str = "simple"
    massing_notes: str = ""


def _pal(name: str) -> int:
    return PALETTE_BY_NAME[name].index


def _family_base(family: str) -> int:
    return MATERIAL_FAMILIES[family][1]


def _family_light(family: str) -> int:
    return MATERIAL_FAMILIES[family][3]


def _is_occluded_by_party_wall(fe: FacadeEdge, u0: float, u1: float, world_y_top: float) -> bool:
    for pu0, pu1, nb_eave in fe.party_intervals:
        overlap = min(u1, pu1) - max(u0, pu0)
        if overlap > 0.25 and world_y_top <= nb_eave + 0.5:
            return True
    return False


def _fit_bays(wall_length: float, corner_margin: float, desired_bay: float) -> list[float]:
    """OSM2World / CityEngine fitted bay centers (avoids ugly asymmetrical edge remainders)."""
    usable = wall_length - 2.0 * corner_margin
    if usable < desired_bay * 0.65:
        return [0.5 * wall_length] if wall_length >= 2.2 else []
    count = max(1, int(round(usable / desired_bay)))
    step = usable / count
    return [corner_margin + (i + 0.5) * step for i in range(count)]


def _generate_facades_for_kit(rec: BuildingRecord, plan: ArchitecturePlan) -> None:
    """Populate windows, doors, shutters, awnings, balconies, flower boxes & lanterns."""
    kit = rec.kit
    floor_h = rec.wall_height_m / max(1, rec.levels)
    frame_pal = _pal("win_frame_white") if rec.wall_family in ("dark_timber", "red_brick", "painted_red", "painted_blue", "painted_green") else _pal("win_frame_dark")
    if kit in ("southwest_adobe", "park_lodge", "utility_barn", "nz_fiord_lodge"):
        frame_pal = _pal("timber_deep")
    elif kit in ("grand_chateau", "tropical_villa", "highland_cottage"):
        frame_pal = _pal("win_frame_white")

    shutter_pal = _pal(rec.shutter_color) if rec.shutter_color and rec.shutter_color in PALETTE_BY_NAME else None
    door_pal = _pal("timber_deep")
    if kit == "highland_cottage":
        door_pal = _pal("paint_red_dark") if stable_hash_unit(f"{rec.building_id}:door") < 0.5 else _pal("paint_blue_dark")
    elif kit == "tropical_villa":
        door_pal = _pal("paint_blue")
    elif kit == "commercial_shop":
        door_pal = _pal("win_glass_dark")

    lit_seed_base = f"{rec.site_name}:{rec.building_id}:lit"

    # Kit-specific rhythm parameters
    bay_w = {
        "alpine_chalet": 2.75,
        "park_lodge": 3.0,
        "grand_chateau": 2.85,
        "alpine_church": 3.4,
        "tropical_villa": 2.8,
        "highland_cottage": 2.7,
        "southwest_adobe": 3.2,
        "commercial_shop": 2.8,
        "utility_barn": 4.2,
        "terrace_row": 2.6,
        "nz_fiord_lodge": 3.0,
    }.get(kit, 2.8)

    win_w = {
        "alpine_church": 1.0,
        "southwest_adobe": 1.0,
        "utility_barn": 1.0,
        "grand_chateau": 1.25,
        "commercial_shop": 1.35,
    }.get(kit, 1.25)

    win_h = {
        "alpine_church": min(floor_h * 1.45, rec.wall_height_m - 1.5),
        "southwest_adobe": 1.25,
        "utility_barn": 1.0,
        "grand_chateau": 1.75,
        "alpine_chalet": 1.5,
    }.get(kit, 1.5)

    corner_margin = 0.90 if kit != "utility_barn" else 1.25

    for fi, fe in enumerate(rec.facades):
        if fe.length < 2.2:
            continue
        bays = _fit_bays(fe.length, corner_margin, bay_w)
        if not bays:
            continue

        # Determine entrance bay on the front facade
        door_bay_idx: int | None = None
        if fe.is_front:
            if fe.entrance_u is not None:
                door_bay_idx = min(range(len(bays)), key=lambda i: abs(bays[i] - fe.entrance_u))
            elif kit in ("terrace_row",):
                door_bay_idx = 0
            else:
                door_bay_idx = len(bays) // 2

        # Ground-floor attachments: shop awning, chalet/villa balcony, porch
        if fe.is_front and kit == "commercial_shop" and fe.length >= 4.5:
            awn_u0 = max(0.5, bays[0] - 0.9)
            awn_u1 = min(fe.length - 0.5, bays[-1] + 0.9)
            if not _is_occluded_by_party_wall(fe, awn_u0, awn_u1, rec.ground_floor_y + 3.2):
                stripe_c = (
                    _pal("paint_red"),
                    _pal("paint_blue"),
                    _pal("paint_green"),
                )[int(stable_hash_unit(f"{rec.building_id}:awn") * 3) % 3]
                plan.attachments.append(FacadeAttachment(
                    facade_idx=fi,
                    kind="awning",
                    u0=awn_u0,
                    u1=awn_u1,
                    v_bottom=min(2.75, floor_h - 0.35),
                    height=0.75,
                    depth_m=1.25,
                    primary_palette=stripe_c,
                    secondary_palette=_pal("lime_bright"),
                ))

        if kit == "alpine_chalet" and rec.levels >= 2 and (fe.is_front or fe.length >= 6.5):
            # Iconic Swiss wooden balcony on upper floor!
            balc_u0 = max(0.75, bays[0] - 0.65)
            balc_u1 = min(fe.length - 0.75, bays[-1] + 0.65)
            balc_v = floor_h
            if balc_u1 - balc_u0 >= 2.2 and not _is_occluded_by_party_wall(fe, balc_u0, balc_u1, rec.ground_floor_y + balc_v + 1.5):
                plan.attachments.append(FacadeAttachment(
                    facade_idx=fi,
                    kind="balcony",
                    u0=balc_u0,
                    u1=balc_u1,
                    v_bottom=balc_v,
                    height=1.0,
                    depth_m=1.0,
                    primary_palette=_pal("timber_base"),
                    secondary_palette=_pal("flower_red") if fe.is_front else _pal("foliage_bright"),
                ))

        if kit == "tropical_villa" and fe.is_front and fe.length >= 5.0:
            plan.attachments.append(FacadeAttachment(
                facade_idx=fi,
                kind="porch",
                u0=max(0.5, bays[0] - 0.75),
                u1=min(fe.length - 0.5, bays[-1] + 0.75),
                v_bottom=0.0,
                height=min(2.75, floor_h - 0.25),
                depth_m=1.5,
                primary_palette=_pal("lime_bright"),
                secondary_palette=_family_base(rec.roof_family),
            ))

        if kit == "park_lodge" and fe.is_front and door_bay_idx is not None and fe.length >= 5.5:
            du = bays[door_bay_idx]
            plan.attachments.append(FacadeAttachment(
                facade_idx=fi,
                kind="porch",
                u0=max(0.5, du - 1.75),
                u1=min(fe.length - 0.5, du + 1.75),
                v_bottom=0.0,
                height=min(2.75, floor_h - 0.25),
                depth_m=1.5,
                primary_palette=_pal("timber_deep"),
                secondary_palette=_family_base(rec.roof_family),
            ))

        # Place openings per floor
        num_floors_open = 1 if kit == "alpine_church" else rec.levels
        for lvl in range(num_floors_open):
            floor_base_v = lvl * floor_h
            # Utility barns: ground floor gets 1 big barn door on front + sparse loft windows
            if kit == "utility_barn":
                if lvl == 0 and fe.is_front and door_bay_idx is not None:
                    du = bays[door_bay_idx]
                    if not _is_occluded_by_party_wall(fe, du - 1.25, du + 1.25, rec.ground_floor_y + 2.75):
                        plan.openings.append(FacadeOpening(
                            facade_idx=fi,
                            kind="barn_door",
                            u_center=du,
                            v_bottom=0.0,
                            width=min(2.5, fe.length * 0.45),
                            height=min(2.5, floor_h - 0.4),
                            recess_m=0.25,
                            sill_proj_m=0.0,
                            lintel_proj_m=0.25,
                            frame_palette=_pal("timber_deep"),
                            glass_palette=_pal("timber_warm"),
                            interior_palette=_pal("win_interior"),
                            is_lit=False,
                            has_lantern=True,
                        ))
                elif lvl >= 1 or (not fe.is_front and fe.length >= 6.0):
                    for bi, u in enumerate(bays):
                        if bi % 2 == 1:
                            continue
                        v0 = floor_base_v + max(1.0, floor_h * 0.45)
                        if v0 + 1.0 > rec.wall_height_m - 0.35:
                            continue
                        if _is_occluded_by_party_wall(fe, u - 0.6, u + 0.6, rec.ground_floor_y + v0 + 1.0):
                            continue
                        plan.openings.append(FacadeOpening(
                            facade_idx=fi,
                            kind="window",
                            u_center=u,
                            v_bottom=v0,
                            width=1.0,
                            height=1.0,
                            recess_m=0.25,
                            sill_proj_m=0.0,
                            lintel_proj_m=0.0,
                            frame_palette=_pal("timber_deep"),
                            glass_palette=_pal("win_glass_dark"),
                            interior_palette=_pal("win_interior"),
                            is_lit=False,
                        ))
                continue

            for bi, u in enumerate(bays):
                # Front ground-floor entrance door
                if lvl == 0 and door_bay_idx is not None and bi == door_bay_idx:
                    dw = 1.25 if kit not in ("grand_chateau", "alpine_church") else 1.75
                    dh = min(2.25, floor_h - 0.45)
                    if not _is_occluded_by_party_wall(fe, u - dw * 0.5, u + dw * 0.5, rec.ground_floor_y + dh):
                        plan.openings.append(FacadeOpening(
                            facade_idx=fi,
                            kind="door",
                            u_center=u,
                            v_bottom=0.0,
                            width=dw,
                            height=dh,
                            recess_m=0.50 if kit in ("grand_chateau", "alpine_church", "southwest_adobe") else 0.25,
                            sill_proj_m=0.25,
                            lintel_proj_m=0.25,
                            frame_palette=frame_pal,
                            glass_palette=door_pal,
                            interior_palette=_pal("win_interior"),
                            is_lit=False,
                            has_lantern=True,
                        ))
                    continue

                # Commercial shop ground floor -> wide glazed display windows!
                if lvl == 0 and fe.is_front and kit == "commercial_shop":
                    sw = min(2.0, bay_w * 0.72)
                    sh = min(2.0, floor_h - 0.85)
                    v0 = 0.50
                    if _is_occluded_by_party_wall(fe, u - sw * 0.5, u + sw * 0.5, rec.ground_floor_y + v0 + sh):
                        continue
                    is_lit = stable_hash_unit(f"{lit_seed_base}:shop:{fi}:{bi}") < 0.55
                    plan.openings.append(FacadeOpening(
                        facade_idx=fi,
                        kind="shopfront",
                        u_center=u,
                        v_bottom=v0,
                        width=sw,
                        height=sh,
                        recess_m=0.25,
                        sill_proj_m=0.25,
                        lintel_proj_m=0.25,
                        frame_palette=_pal("timber_deep"),
                        glass_palette=_pal("win_glass_warm") if is_lit else _pal("win_glass_sky"),
                        interior_palette=_pal("win_interior"),
                        is_lit=is_lit,
                    ))
                    continue

                # Standard / lancet window
                sill_v = floor_base_v + (1.25 if kit == "alpine_church" else 0.85)
                actual_h = min(win_h, max(0.75, rec.wall_height_m - sill_v - 0.45))
                if sill_v + actual_h > rec.wall_height_m - 0.30 or actual_h < 0.75:
                    continue
                if _is_occluded_by_party_wall(fe, u - win_w * 0.5 - 0.25, u + win_w * 0.5 + 0.25, rec.ground_floor_y + sill_v + actual_h):
                    continue
                is_lit = stable_hash_unit(f"{lit_seed_base}:{fi}:{lvl}:{bi}") < (0.28 if kit == "grand_chateau" else 0.20)
                glass_p = _pal("win_glass_warm") if is_lit else (
                    _pal("win_glass_sky") if stable_hash_unit(f"{lit_seed_base}:sky:{fi}:{lvl}:{bi}") < 0.45 else _pal("win_glass_dark")
                )
                has_flower = (kit == "alpine_chalet" and lvl >= 1 and fe.is_front)
                plan.openings.append(FacadeOpening(
                    facade_idx=fi,
                    kind="lancet" if kit == "alpine_church" else "window",
                    u_center=u,
                    v_bottom=sill_v,
                    width=win_w,
                    height=actual_h,
                    recess_m=0.50 if kit == "southwest_adobe" else 0.25,
                    sill_proj_m=0.25,
                    lintel_proj_m=0.25 if kit in ("grand_chateau", "highland_cottage", "alpine_church") else 0.0,
                    frame_palette=frame_pal,
                    glass_palette=glass_p,
                    interior_palette=_pal("win_interior"),
                    is_lit=is_lit,
                    shutter_palette=shutter_pal if (kit in ("alpine_chalet", "tropical_villa") and (fe.is_front or fe.length >= 6.0)) else None,
                    has_flower_box=has_flower,
                ))


def _generate_roof_fixtures(rec: BuildingRecord, plan: ArchitecturePlan) -> None:
    """Add chimneys, dormers, bell towers, turrets, HVAC, water tanks, dishes & solar arrays."""
    kit = rec.kit
    f = rec.frame
    eave_y = rec.ground_floor_y + rec.wall_height_m
    u_fix = stable_hash_unit(f"{rec.site_name}:{rec.building_id}:fix")
    u_fix2 = stable_hash_unit(f"{rec.site_name}:{rec.building_id}:fix2")

    # 1. Alpine Church -> iconic square stone bell tower + tapered slate spire!
    if kit == "alpine_church":
        tw = min(4.5, max(3.0, f.width_z * 0.42))
        tower_h = max(9.0, rec.wall_height_m * 1.15)
        tx = -f.length_x * 0.34
        plan.fixtures.append(RoofFixture(
            kind="bell_tower",
            local_x=tx,
            local_z=0.0,
            base_y=rec.ground_floor_y,
            size_x=tw,
            size_y=rec.wall_height_m + tower_h,
            size_z=tw,
            primary_palette=_family_base(rec.wall_family),
            secondary_palette=_family_base(rec.roof_family),
            accent_palette=_pal("win_interior"),
        ))
        return

    # 2. Grand Chateau (Fairmont Chateau Lake Louise & iconic alpine hotels) ->
    #    corner copper turrets + rhythmic roof dormers + grand stone chimneys!
    if kit == "grand_chateau":
        # Corner turrets along the facade ends
        for sx in (-1.0, 1.0):
            plan.fixtures.append(RoofFixture(
                kind="turret",
                local_x=sx * max(2.0, f.length_x * 0.38),
                local_z=f.width_z * 0.25,
                base_y=eave_y - 1.0,
                size_x=4.0,
                size_y=rec.roof_height_m + 5.5,
                size_z=4.0,
                primary_palette=_family_base(rec.wall_family),
                secondary_palette=_family_base(rec.roof_family),
                accent_palette=_pal("win_glass_warm"),
            ))
        # Row of dormers along both long roof faces
        n_dormers = max(3, min(10, int(f.length_x / 7.0)))
        for i in range(n_dormers):
            lx = -f.length_x * 0.36 + (i + 0.5) * (f.length_x * 0.72 / n_dormers)
            for sz in (-1.0, 1.0):
                plan.fixtures.append(RoofFixture(
                    kind="dormer",
                    local_x=lx,
                    local_z=sz * (f.width_z * 0.32),
                    base_y=eave_y + 0.5,
                    size_x=1.75,
                    size_y=2.25,
                    size_z=2.0,
                    primary_palette=_pal("lime_base"),
                    secondary_palette=_family_base(rec.roof_family),
                    accent_palette=_pal("win_glass_warm") if (i % 3 == 0) else _pal("win_glass_sky"),
                ))
        return

    # 3. Flat roofs -> HVAC units, staircase bulkhead, water tank / dish (Jonas Hietala & Arnis!)
    if rec.roof_shape == "flat":
        if f.length_x >= 7.0 and f.width_z >= 6.0:
            # Mechanical penthouse / HVAC unit
            plan.fixtures.append(RoofFixture(
                kind="hvac",
                local_x=-f.length_x * 0.18,
                local_z=-f.width_z * 0.15,
                base_y=eave_y + 0.25,
                size_x=min(3.0, f.length_x * 0.22),
                size_y=1.25,
                size_z=min(2.25, f.width_z * 0.22),
                primary_palette=_pal("iron_base"),
                secondary_palette=_pal("iron_dark"),
                accent_palette=_pal("iron_light"),
            ))
            if u_fix < 0.65 and kit in ("commercial_shop", "utility_barn"):
                plan.fixtures.append(RoofFixture(
                    kind="tank",
                    local_x=f.length_x * 0.22,
                    local_z=-f.width_z * 0.18,
                    base_y=eave_y + 0.25,
                    size_x=1.5,
                    size_y=1.75,
                    size_z=1.5,
                    primary_palette=_pal("iron_light"),
                    secondary_palette=_pal("iron_dark"),
                ))
            if u_fix2 < 0.45 and kit in ("commercial_shop",):
                plan.fixtures.append(RoofFixture(
                    kind="dish",
                    local_x=f.length_x * 0.15,
                    local_z=f.width_z * 0.18,
                    base_y=eave_y + 0.25,
                    size_x=1.25,
                    size_y=1.5,
                    size_z=1.25,
                    primary_palette=_pal("iron_dark"),
                    secondary_palette=_pal("lime_bright"),
                ))
        return

    # 4. Pitched roofs -> chimneys (stone/brick) + occasional dormers or rooftop solar panels!
    chimney_prob = {
        "highland_cottage": 0.92,
        "park_lodge": 0.85,
        "alpine_chalet": 0.78,
        "terrace_row": 0.80,
        "nz_fiord_lodge": 0.65,
        "commercial_shop": 0.40,
        "tropical_villa": 0.10,
        "utility_barn": 0.15,
    }.get(kit, 0.50)

    if u_fix < chimney_prob and f.length_x >= 4.5 and f.width_z >= 4.0:
        chim_pal = _pal("stone_base") if kit in ("park_lodge", "highland_cottage", "alpine_chalet") else _pal("chimney_brick")
        if kit == "highland_cottage" and f.length_x >= 7.5:
            # Twin gable-end Scottish stone chimneys (only if inside footprint, e.g. non-concave)
            for sx in (-1.0, 1.0):
                lx = sx * (f.length_x * 0.40)
                wx, wz = f.local_to_world(lx, 0.0)
                if not rec.footprint.contains(Point(float(wx), float(wz))):
                    continue
                plan.fixtures.append(RoofFixture(
                    kind="chimney",
                    local_x=lx,
                    local_z=0.0,
                    base_y=eave_y,
                    size_x=1.0,
                    size_y=rec.roof_height_m + 1.5,
                    size_z=1.0,
                    primary_palette=chim_pal,
                    secondary_palette=_pal("plinth_dark"),
                ))
        else:
            cx = (0.24 if u_fix2 < 0.5 else -0.24) * f.length_x
            cz = (0.14 if u_fix < 0.4 else -0.14) * f.width_z
            wx, wz = f.local_to_world(cx, cz)
            if not rec.footprint.contains(Point(float(wx), float(wz))):
                rp_pt = rec.footprint.representative_point()
                wx, wz = rp_pt.x, rp_pt.y
                cx, cz = f.world_to_local(wx, wz)
            # Anchor chimney top strictly 1.25m above the ACTUAL roof surface at (wx, wz)!
            chim_h = min(rec.roof_height_m, 4.0) + 1.25
            if plan.roof_patches:
                import numpy as _np
                ry, _reave, _owner = evaluate_roof_patches(plan.roof_patches, _np.array([float(wx)]), _np.array([float(wz)]))
                if _np.isfinite(ry[0]) and ry[0] >= eave_y:
                    chim_h = float(min(ry[0] - eave_y, 5.0)) + 1.25
            plan.fixtures.append(RoofFixture(
                kind="chimney",
                local_x=float(cx),
                local_z=float(cz),
                base_y=eave_y,
                size_x=1.0 if kit != "park_lodge" else 1.25,
                size_y=chim_h,
                size_z=1.0 if kit != "park_lodge" else 1.25,
                primary_palette=chim_pal,
                secondary_palette=_pal("iron_dark"),
            ))

    # Dormers on larger alpine chalets / park lodges / highland houses
    if kit in ("alpine_chalet", "park_lodge", "highland_cottage") and f.length_x >= 10.0 and f.width_z >= 7.0 and rec.roof_height_m >= 2.2:
        if u_fix2 < 0.55:
            n_d = 2 if f.length_x >= 13.0 else 1
            for i in range(n_d):
                lx = 0.0 if n_d == 1 else (-0.22 + 0.44 * i) * f.length_x
                plan.fixtures.append(RoofFixture(
                    kind="dormer",
                    local_x=lx,
                    local_z=f.width_z * 0.25,
                    base_y=eave_y + 0.25,
                    size_x=1.75,
                    size_y=1.75,
                    size_z=1.75,
                    primary_palette=_family_base(rec.upper_wall_family),
                    secondary_palette=_family_base(rec.roof_family),
                    accent_palette=_pal("win_glass_sky"),
                ))

    # Subtle solar array on modern Swiss/Alpine/NZ roofs (realistic modern map detail!)
    if rec.region in ("alpine_euro", "nz_fiord") and kit in ("alpine_chalet", "commercial_shop", "utility_barn"):
        if f.length_x >= 8.0 and f.width_z >= 6.0 and 0.72 < u_fix2 < 0.90:
            plan.fixtures.append(RoofFixture(
                kind="solar",
                local_x=0.0,
                local_z=-f.width_z * 0.18,
                base_y=eave_y,
                size_x=min(4.5, f.length_x * 0.42),
                size_y=0.25,
                size_z=min(2.0, f.width_z * 0.26),
                primary_palette=_pal("solar_cell"),
                secondary_palette=_pal("iron_light"),
            ))


def _generate_tier_facades(rec: BuildingRecord, plan: ArchitecturePlan) -> None:
    """Populate windows/openings on ALL exposed vertical walls across multi-tier masses.

    Unlike single-footprint facade generation, this extracts facade edges from
    every `VolumeMass` (podium, recessed upper wings, central towers) and checks
    whether each opening is genuinely exposed to exterior air (not buried inside
    another mass at that elevation!).
    """
    if len(plan.masses) <= 1:
        plan.facades = list(rec.facades)
        _generate_facades_for_kit(rec, plan)
        return

    kit = rec.kit
    frame_pal = _pal("win_frame_white") if rec.wall_family in ("dark_timber", "red_brick", "painted_red", "painted_blue", "painted_green") else _pal("win_frame_dark")
    if kit in ("southwest_adobe", "park_lodge", "utility_barn", "nz_fiord_lodge"):
        frame_pal = _pal("timber_deep")
    elif kit in ("grand_chateau", "tropical_villa", "highland_cottage"):
        frame_pal = _pal("win_frame_white")

    shutter_pal = _pal(rec.shutter_color) if rec.shutter_color and rec.shutter_color in PALETTE_BY_NAME else None
    lit_seed_base = f"{rec.site_name}:{rec.building_id}:tier_lit"
    bay_w = 2.85 if kit == "grand_chateau" else 3.0

    # First keep the ground-level facades (with street frontage / party-wall intervals!)
    plan.facades = []
    for mi, m in enumerate(plan.masses):
        m_h = m.eave_y - m.base_y
        if m_h < 2.2:
            continue
        m_levels = max(1, int(round(m_h / 3.2)))
        floor_h = m_h / m_levels
        edges = list(rec.facades) if (mi == 0 and m.base_y <= rec.ground_floor_y + 0.5) else _extract_facade_edges(m.footprint)

        for fe in edges:
            if fe.length < 2.2:
                continue
            fi = len(plan.facades)
            plan.facades.append(fe)
            bays = _fit_bays(fe.length, 0.9, bay_w)
            if not bays:
                continue

            for lvl in range(m_levels):
                v_base_rel = (m.base_y - rec.ground_floor_y) + lvl * floor_h
                sill_v = v_base_rel + (0.65 if (mi == 0 and lvl == 0 and kit == "grand_chateau") else 0.85)
                win_w = 1.50 if (mi == 0 and lvl == 0 and kit in ("grand_chateau", "park_lodge")) else 1.25
                win_h = min(2.0 if (mi == 0 and lvl == 0 and kit in ("grand_chateau", "park_lodge")) else 1.65, max(0.85, floor_h - 1.0))
                top_world_y = rec.ground_floor_y + sill_v + win_h
                if top_world_y > m.eave_y - 0.30:
                    continue

                for bi, u in enumerate(bays):
                    # Check party-wall occlusion on ground tier
                    if mi == 0 and _is_occluded_by_party_wall(fe, u - win_w * 0.5, u + win_w * 0.5, top_world_y):
                        continue
                    # Check whether the outward probe point is buried inside any overlapping mass at this height!
                    px = fe.p0[0] + fe.tangent[0] * u + fe.outward_normal[0] * 0.75
                    pz = fe.p0[1] + fe.tangent[1] * u + fe.outward_normal[1] * 0.75
                    probe = Point(px, pz)
                    mid_y = rec.ground_floor_y + sill_v + 0.5 * win_h
                    buried = False
                    for oi, om in enumerate(plan.masses):
                        if oi == mi:
                            continue
                        if om.base_y - 0.1 <= mid_y <= om.eave_y + 0.25 and om.footprint.contains(probe):
                            buried = True
                            break
                    if buried:
                        continue

                    # Ground-floor grand entrance on front facade
                    if mi == 0 and lvl == 0 and fe.is_front and bi == len(bays) // 2:
                        plan.openings.append(FacadeOpening(
                            facade_idx=fi,
                            kind="door",
                            u_center=u,
                            v_bottom=v_base_rel,
                            width=min(2.0, win_w + 0.5),
                            height=min(2.5, floor_h - 0.5),
                            recess_m=0.50,
                            sill_proj_m=0.25,
                            lintel_proj_m=0.25,
                            frame_palette=frame_pal,
                            glass_palette=_pal("timber_deep"),
                            interior_palette=_pal("win_interior"),
                            is_lit=False,
                            has_lantern=True,
                        ))
                        continue

                    is_lit = stable_hash_unit(f"{lit_seed_base}:{mi}:{fi}:{lvl}:{bi}") < (0.30 if kit == "grand_chateau" else 0.22)
                    glass_p = _pal("win_glass_warm") if is_lit else (
                        _pal("win_glass_sky") if stable_hash_unit(f"{lit_seed_base}:sky:{mi}:{fi}:{lvl}:{bi}") < 0.48 else _pal("win_glass_dark")
                    )
                    plan.openings.append(FacadeOpening(
                        facade_idx=fi,
                        kind="window",
                        u_center=u,
                        v_bottom=sill_v,
                        width=win_w,
                        height=win_h,
                        recess_m=0.25,
                        sill_proj_m=0.25,
                        lintel_proj_m=0.25 if kit in ("grand_chateau", "park_lodge", "highland_cottage") else 0.0,
                        frame_palette=frame_pal,
                        glass_palette=glass_p,
                        interior_palette=_pal("win_interior"),
                        is_lit=is_lit,
                        shutter_palette=shutter_pal if (kit in ("alpine_chalet", "tropical_villa") and fe.length >= 6.0) else None,
                    ))


def _generate_multi_tier_fixtures(rec: BuildingRecord, plan: ArchitecturePlan) -> None:
    """Anchor dormers & stone chimneys directly onto actual multi-wing RoofPatch surfaces."""
    if not plan.roof_patches:
        _generate_roof_fixtures(rec, plan)
        return

    kit = rec.kit
    f = rec.frame
    # For grand chateaus & large lodges, place rhythmic dormers along upper mansard/pitched roofs
    # and iconic stone chimneys along wing ridges!
    dormer_count = 0
    chimney_count = 0
    for rp in plan.roof_patches:
        if rp.shape == "flat" or rp.cap_m < 2.2:
            continue
        # Only add dormers/chimneys on upper wing/core roofs (not low podium aprons)
        if rp.eave_y < rec.ground_floor_y + 5.0 and len(plan.roof_patches) > 1:
            continue

        if kit == "grand_chateau" and rp.shape in ("mansard", "gabled") and rp.axis is not None and rp.axis.length >= 16.0:
            # Place dormers along both flanks of the wing centerline
            n_d = max(2, min(8, int(rp.axis.length / 11.0)))
            for i in range(n_d):
                frac = (i + 0.5) / n_d
                pt = rp.axis.interpolate(frac, normalized=True)
                p_prev = rp.axis.interpolate(max(0.0, frac - 0.02), normalized=True)
                p_next = rp.axis.interpolate(min(1.0, frac + 0.02), normalized=True)
                dx, dz = p_next.x - p_prev.x, p_next.y - p_prev.y
                ln = max(math.hypot(dx, dz), 1e-4)
                nx, nz = -dz / ln, dx / ln
                for side in (-1.0, 1.0):
                    wx = pt.x + nx * side * max(2.0, rp.half_width * 0.62)
                    wz = pt.y + nz * side * max(2.0, rp.half_width * 0.62)
                    if not rp.support.contains(Point(wx, wz)):
                        continue
                    lx, lz = f.world_to_local(wx, wz)
                    plan.fixtures.append(RoofFixture(
                        kind="dormer",
                        local_x=float(lx),
                        local_z=float(lz),
                        base_y=rp.eave_y + 0.4,
                        size_x=1.75,
                        size_y=2.25,
                        size_z=2.0,
                        primary_palette=_pal("lime_base"),
                        secondary_palette=_family_base(rp.roof_palette_override or rec.roof_family),
                        accent_palette=_pal("win_glass_warm") if (dormer_count % 3 == 0) else _pal("win_glass_sky"),
                    ))
                    dormer_count += 1

        # Massive granite/brick chimneys on wing ridges (Ahwahnee, Park Lodges, Chateau, Alpine)
        if kit in ("park_lodge", "grand_chateau", "alpine_chalet", "highland_cottage") and chimney_count < 6:
            c = rp.support.representative_point()
            lx, lz = f.world_to_local(c.x, c.y)
            import numpy as _np
            ry, _reave, _owner = evaluate_roof_patches([rp], _np.array([float(c.x)]), _np.array([float(c.y)]))
            actual_rise = float(ry[0] - rp.eave_y) if (_np.isfinite(ry[0]) and ry[0] >= rp.eave_y) else min(rp.cap_m, 3.5)
            plan.fixtures.append(RoofFixture(
                kind="chimney",
                local_x=float(lx),
                local_z=float(lz),
                base_y=rp.eave_y,
                size_x=1.5 if kit in ("park_lodge", "grand_chateau") else 1.0,
                size_y=min(actual_rise, 5.5) + 1.4,
                size_z=1.5 if kit in ("park_lodge", "grand_chateau") else 1.0,
                primary_palette=_pal("stone_base") if kit in ("park_lodge", "highland_cottage") else _pal("chimney_brick"),
                secondary_palette=_pal("plinth_dark"),
            ))
            chimney_count += 1

    if not plan.fixtures and len(plan.masses) <= 1:
        _generate_roof_fixtures(rec, plan)


def compile_architecture_plan(
    rec: BuildingRecord,
    distilled_3d: object | None = None,
) -> ArchitecturePlan:
    """Compile a canonical BuildingRecord into a complete continuous ArchitecturePlan.

    4-tier 3D shape evidence hierarchy:
      1. Registered 3D Point Cloud / Gaussian Splat (`distilled_3d`)
      2. OSM `building:part` 3D sub-volumes (`rec.parts`)
      3. Grounded Landmark Multi-Wing Blueprints (Chateau Lake Louise, The Ahwahnee)
      4. Automatic Voronoi Medial-Axis Multi-Wing Decomposition + Stepped Setbacks
    """
    plan = ArchitecturePlan(record=rec)
    kit = rec.kit

    kit_overhang = {
        "alpine_chalet": 1.00,
        "park_lodge": 0.75,
        "tropical_villa": 0.85,
        "nz_fiord_lodge": 0.75,
        "grand_chateau": 0.50,
        "alpine_church": 0.50,
        "highland_cottage": 0.35,
        "southwest_adobe": 0.0,
        "commercial_shop": 0.25,
        "utility_barn": 0.50,
        "terrace_row": 0.35,
    }.get(kit, 0.50)

    overhang = 0.0 if rec.roof_shape == "flat" else kit_overhang

    plinth_h = 0.75 if kit in ("alpine_chalet", "park_lodge", "grand_chateau", "tropical_villa") else 0.50
    has_parapet = (rec.roof_shape == "flat")
    has_belt = kit in ("grand_chateau", "commercial_shop", "terrace_row") and rec.levels >= 2
    has_quoins = kit in ("highland_cottage", "grand_chateau", "alpine_church")
    has_vigas = kit == "southwest_adobe"

    wall_family = rec.wall_family
    upper_wall_family = rec.upper_wall_family
    roof_family = rec.roof_family

    # --- Tier 1: Registered 3D Point Cloud / Gaussian Splat / Airborne LiDAR distillation ---
    if distilled_3d is not None and getattr(distilled_3d, "massing", None) is not None:
        massing: MassingResult = distilled_3d.massing
        if getattr(distilled_3d, "wall_family", None):
            wall_family = distilled_3d.wall_family
            upper_wall_family = distilled_3d.wall_family
        if getattr(distilled_3d, "roof_family", None):
            roof_family = distilled_3d.roof_family
        # Keep roof material coherent with the LiDAR-measured roof shape!
        # (Prevents OSM's speckled flat_tar / flat_gravel from painting a LiDAR-discovered pitched roof.)
        if massing.roofs:
            lidar_rshape = massing.roofs[0].shape
            if lidar_rshape != "flat" and roof_family in ("flat_tar", "flat_gravel", "flat_adobe"):
                roof_family = "weathered_iron" if kit in ("nz_fiord_lodge", "commercial_shop", "utility_barn") else "slate"
            elif lidar_rshape == "flat" and roof_family not in ("flat_tar", "flat_gravel", "flat_adobe", "copper_patina"):
                roof_family = "flat_gravel" if kit != "southwest_adobe" else "flat_adobe"
        _apply_massing_to_plan(
            plan, rec, massing,
            wall_family=wall_family,
            upper_wall_family=upper_wall_family,
            roof_family=roof_family,
            plinth_h=plinth_h,
            overhang=kit_overhang,
            has_belt=has_belt,
            has_quoins=has_quoins,
            has_vigas=has_vigas,
        )
        # Align facade windows and roof fixtures to the LiDAR-measured geometry (not OSM guesses!).
        eff_rec = rec
        if plan.masses:
            m0 = plan.masses[0]
            eff_wall_h = max(2.4, m0.eave_y - m0.base_y)
            eff_levels = max(1, int(round(eff_wall_h / 3.1)))
            eff_rec = replace(
                rec,
                wall_height_m=eff_wall_h,
                levels=eff_levels,
                roof_shape=m0.roof_shape,
                roof_height_m=m0.roof_height_m,
                wall_family=wall_family,
                upper_wall_family=upper_wall_family,
                roof_family=roof_family,
            )
        _generate_tier_facades(eff_rec, plan)
        _generate_multi_tier_fixtures(eff_rec, plan)
        return plan

    # --- Tier 2: Explicit OSM building:parts ---
    if rec.parts:
        plan.massing_provenance = "osm_part"
        for prt in rec.parts:
            base_y = rec.ground_floor_y + prt.min_height_m
            eave_y = rec.ground_floor_y + prt.wall_height_m
            split_y = base_y + max(2.75, (eave_y - base_y) * 0.45)
            ov = 0.0 if prt.roof_shape == "flat" else min(overhang, 0.5)
            plan.masses.append(VolumeMass(
                footprint=prt.footprint,
                base_y=base_y,
                eave_y=eave_y,
                roof_shape=prt.roof_shape,
                roof_height_m=prt.roof_height_m,
                eave_overhang_m=ov,
                roof_thickness_m=0.50,
                ridge_along_x=rec.roof_ridge_along_x,
                plinth_height_m=plinth_h if prt.min_height_m < 0.5 else 0.0,
                plinth_family=rec.plinth_family,
                wall_family=prt.wall_family,
                upper_wall_family=prt.upper_wall_family,
                upper_split_y=split_y,
                roof_family=prt.roof_family,
                trim_family=rec.trim_family,
                has_parapet=(prt.roof_shape == "flat"),
                has_belt_course=has_belt,
                has_cornice=True,
                has_corner_quoins=has_quoins,
                has_vigas=has_vigas,
            ))
            # Emit a matching RoofPatch for every OSM building:part so its roof renders properly!
            pr = prt.footprint.minimum_rotated_rectangle
            p_coords = list(pr.exterior.coords)[:4]
            e0 = math.hypot(p_coords[1][0] - p_coords[0][0], p_coords[1][1] - p_coords[0][1])
            e1 = math.hypot(p_coords[2][0] - p_coords[1][0], p_coords[2][1] - p_coords[1][1])
            if e0 >= e1:
                m0 = (0.5 * (p_coords[0][0] + p_coords[3][0]), 0.5 * (p_coords[0][1] + p_coords[3][1]))
                m1 = (0.5 * (p_coords[1][0] + p_coords[2][0]), 0.5 * (p_coords[1][1] + p_coords[2][1]))
            else:
                m0 = (0.5 * (p_coords[0][0] + p_coords[1][0]), 0.5 * (p_coords[0][1] + p_coords[1][1]))
                m1 = (0.5 * (p_coords[2][0] + p_coords[3][0]), 0.5 * (p_coords[2][1] + p_coords[3][1]))
            half_w = max(1.5, 0.5 * min(e0, e1) + ov)
            support = prt.footprint.buffer(ov, join_style=2) if ov > 0 else prt.footprint
            pitch = 0.0 if prt.roof_shape == "flat" else math.degrees(math.atan2(max(1.2, prt.roof_height_m), half_w))
            plan.roof_patches.append(RoofPatch(
                owner=prt.part_id,
                support=support,
                axis=LineString([m0, m1]),
                shape=prt.roof_shape,
                eave_y=eave_y,
                pitch_deg=min(55.0, max(18.0, pitch)) if prt.roof_shape != "flat" else 0.0,
                cap_m=0.4 if prt.roof_shape == "flat" else max(1.5, prt.roof_height_m + 0.4),
                half_width=half_w,
                roof_palette_override=prt.roof_family,
            ))
        _generate_tier_facades(rec, plan)
        _generate_multi_tier_fixtures(rec, plan)
        return plan

    # --- Tier 3 & 4: Grounded Landmark Recipes & Automatic Multi-Wing Decomposition ---
    massing = build_automatic_massing(
        footprint=rec.footprint,
        levels=rec.levels,
        wall_height=rec.wall_height_m,
        roof_shape=rec.roof_shape,
        roof_height=rec.roof_height_m,
        overhang_m=overhang,
        site_name=rec.site_name,
        source_id=rec.building_id,
    )
    _apply_massing_to_plan(
        plan, rec, massing,
        wall_family=wall_family,
        upper_wall_family=upper_wall_family,
        roof_family=roof_family,
        plinth_h=plinth_h,
        overhang=overhang,
        has_belt=has_belt,
        has_quoins=has_quoins,
        has_vigas=has_vigas,
    )
    _generate_tier_facades(rec, plan)
    if len(plan.masses) > 1:
        _generate_multi_tier_fixtures(rec, plan)
    else:
        _generate_roof_fixtures(rec, plan)
    return plan


def _apply_massing_to_plan(
    plan: ArchitecturePlan,
    rec: BuildingRecord,
    massing: MassingResult,
    *,
    wall_family: str,
    upper_wall_family: str,
    roof_family: str,
    plinth_h: float,
    overhang: float,
    has_belt: bool,
    has_quoins: bool,
    has_vigas: bool,
) -> None:
    """Populate `plan.masses` and world-Y-shifted `plan.roof_patches` from a `MassingResult`."""
    plan.massing_provenance = massing.provenance
    plan.massing_notes = massing.notes
    g0 = rec.ground_floor_y
    roof_by_owner = {rp.owner: rp for rp in massing.roofs}

    for tier in massing.tiers:
        w_fam = tier.wall_palette_override or (wall_family if tier.min_y < 0.5 else upper_wall_family)
        u_fam = tier.wall_palette_override or upper_wall_family
        base_y = g0 + tier.min_y
        eave_y = g0 + tier.max_y
        rp = roof_by_owner.get(tier.mass_id)
        t_roof_shape = rp.shape if rp is not None else rec.roof_shape
        t_roof_h = rp.cap_m if rp is not None else rec.roof_height_m
        t_overhang = 0.0 if t_roof_shape == "flat" else (rp.overhang_m if rp is not None else overhang)
        tier_h = max(2.4, tier.max_y - tier.min_y)
        split_y = g0 + (tier_h / max(1, tier.levels) if rec.kit == "alpine_chalet" else 0.5 * (tier.min_y + tier.max_y))
        plan.masses.append(VolumeMass(
            footprint=tier.footprint,
            base_y=base_y,
            eave_y=eave_y,
            roof_shape=t_roof_shape,
            roof_height_m=t_roof_h,
            eave_overhang_m=t_overhang,
            roof_thickness_m=0.50,
            ridge_along_x=rec.roof_ridge_along_x,
            plinth_height_m=plinth_h if tier.min_y < 0.5 else 0.0,
            plinth_family=rec.plinth_family,
            wall_family=w_fam,
            upper_wall_family=u_fam,
            upper_split_y=split_y,
            roof_family=roof_family,
            trim_family=rec.trim_family,
            has_parapet=(t_roof_shape == "flat"),
            has_belt_course=has_belt or (tier.role in ("podium", "wing")),
            has_cornice=True,
            has_corner_quoins=has_quoins,
            has_vigas=has_vigas,
        ))

    # Shift RoofPatch eave elevations from building-local to world Y
    for rp in massing.roofs:
        plan.roof_patches.append(RoofPatch(
            owner=rp.owner,
            support=rp.support,
            axis=rp.axis,
            eave_y=g0 + rp.eave_y,
            half_width=rp.half_width,
            pitch_deg=rp.pitch_deg,
            cap_m=rp.cap_m,
            shape=rp.shape,
            overhang_m=0.0 if rp.shape == "flat" else rp.overhang_m,
            roof_palette_override=rp.roof_palette_override or roof_family,
        ))
