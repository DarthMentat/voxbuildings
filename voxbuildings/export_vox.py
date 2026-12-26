"""Stage 5a: MagicaVoxel `.vox` (`VOX 200`) Writer with Full PBR `MATL` & 256³ Chunking.

Strictly conforms to `~/git/voxworld/core/io/vox_loader.cpp` and `vox_loader.hpp`:
  - Axis mapping: MagicaVoxel is Z-up and `vox_loader.cpp` maps
    `(mv_x, mv_y, mv_z) -> (vx=mv_x, vy=mv_z, vz=max_y - mv_y)`, so we write
    `(x, nz - 1 - z, y)` for a `(nx, ny, nz)` Y-up `SemanticGrid`.
  - Multi-model 256³ tiling: whenever any axis exceeds 256, tiles into <=256³
    `SIZE`/`XYZI` chunks linked via `nTRN(0) -> nGRP(1) -> child nTRN -> nSHP`.
    Because `vox_loader.cpp` centers each chunk around `floor(size / 2)` before
    applying `_t`, identity-rotation tile translation is set to:
      `_t = tile_origin + floor(tile_size / 2)`.
  - Water safety: emits explicit `RGBA` + `MATL` chunks verified against
    `VoxScene::is_water_material()` so window panes NEVER turn into water!
  - Dense loader safety: enforces occupied bbox volume <= 268,435,456 cells.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Dict, List, Sequence, Tuple

import numpy as np

from voxbuildings.palette import (
    PALETTE_BY_INDEX,
    PALETTE_ENTRIES,
    verify_palette_water_safety,
)
from voxbuildings.voxelize import SemanticGrid, VOXWORLD_BASE_CELL_M

MAX_CHUNK_AXIS = 256
MAX_DENSE_VOLUME = 256 * 1024 * 1024  # 268,435,456 cells


def _pack_chunk(tag: bytes, content: bytes, children: bytes = b"") -> bytes:
    assert len(tag) == 4
    return tag + struct.pack("<II", len(content), len(children)) + content + children


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _pack_dict(d: Dict[str, str]) -> bytes:
    out = [struct.pack("<I", len(d))]
    for k, v in d.items():
        out.append(_pack_string(k))
        out.append(_pack_string(v))
    return b"".join(out)


def _pack_rgba_chunk() -> bytes:
    """Pack 1024-byte `RGBA` chunk: palette index i (1..255) sits at slot i-1."""
    buf = bytearray(1024)
    for i in range(1, 256):
        e = PALETTE_BY_INDEX.get(i)
        r, g, b, a = (e.srgb[0], e.srgb[1], e.srgb[2], 255) if e is not None else (0, 0, 0, 255)
        off = (i - 1) * 4
        buf[off:off + 4] = bytes((r, g, b, a))
    return _pack_chunk(b"RGBA", bytes(buf))


def _pack_matl_chunks() -> bytes:
    """Pack `MATL` PBR chunks (`_diffuse`, `_metal`, `_emit`) for all defined palette entries."""
    chunks: List[bytes] = []
    for e in PALETTE_ENTRIES:
        props: Dict[str, str] = {
            "_type": e.matl_type,
            "_rough": f"{e.rough:.3f}",
        }
        if e.matl_type == "_metal":
            props["_weight"] = f"{max(0.1, e.metal):.3f}"
            props["_metal"] = f"{e.metal:.3f}"
        elif e.matl_type == "_emit":
            props["_weight"] = f"{max(0.1, e.emit):.3f}"
            props["_emit"] = f"{e.emit:.3f}"
            props["_flux"] = f"{e.flux:.2f}"
        content = struct.pack("<I", e.index) + _pack_dict(props)
        chunks.append(_pack_chunk(b"MATL", content))
    return b"".join(chunks)


def _pack_ntrn(node_id: int, child_id: int, translation: Tuple[int, int, int] | None = None) -> bytes:
    frame: Dict[str, str] = {}
    if translation is not None:
        frame["_t"] = f"{translation[0]} {translation[1]} {translation[2]}"
    content = (
        struct.pack("<I", node_id)
        + _pack_dict({})              # node attrs
        + struct.pack("<iiiI", child_id, -1, 0, 1)  # child, reserved, layer, num_frames=1
        + _pack_dict(frame)
    )
    return _pack_chunk(b"nTRN", content)


def _pack_ngrp(node_id: int, child_ids: List[int]) -> bytes:
    content = (
        struct.pack("<I", node_id)
        + _pack_dict({})
        + struct.pack("<I", len(child_ids))
        + b"".join(struct.pack("<I", cid) for cid in child_ids)
    )
    return _pack_chunk(b"nGRP", content)


def _pack_nshp(node_id: int, model_id: int) -> bytes:
    content = (
        struct.pack("<I", node_id)
        + _pack_dict({})
        + struct.pack("<I", 1)       # num_models = 1
        + struct.pack("<I", model_id)
        + _pack_dict({})             # model attrs
    )
    return _pack_chunk(b"nSHP", content)


def export_vox(
    grid: SemanticGrid,
    out_path: Path,
    write_manifest: bool = True,
) -> Dict[str, object]:
    """Write a `SemanticGrid` to a MagicaVoxel `VOX 200` file compatible with `voxworld`."""
    safety = verify_palette_water_safety()
    if safety:
        raise RuntimeError("Palette water-safety check failed: " + "; ".join(safety))

    vox = grid.voxels
    nz_pts = np.argwhere(vox > 0)
    if len(nz_pts) == 0:
        raise ValueError(f"Cannot export empty SemanticGrid for {grid.building_id}")

    # Trim to tight non-zero bounding box
    mins = nz_pts.min(axis=0)
    maxs = nz_pts.max(axis=0) + 1
    trimmed = vox[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]
    tx, ty, tz = trimmed.shape

    # Convert VoxWorld Y-up `(x, y, z)` -> MagicaVoxel Z-up `(mx=x, my=tz-1-z, mz=y)`
    # so `vox_loader.cpp`'s `(vx=mx, vy=mz, vz=max_y-my)` recovers `(x, y, z)` identically!
    mv = np.transpose(trimmed[:, :, ::-1], (0, 2, 1))  # shape (mx=tx, my=tz, mz=ty)
    mx, my, mz = mv.shape

    if mx * my * mz > MAX_DENSE_VOLUME:
        raise ValueError(f"Model dense volume {mx*my*mz:,} exceeds vox_loader limit {MAX_DENSE_VOLUME:,}")

    model_chunks: List[bytes] = []
    tile_records: List[Tuple[int, Tuple[int, int, int]]] = []

    if mx <= MAX_CHUNK_AXIS and my <= MAX_CHUNK_AXIS and mz <= MAX_CHUNK_AXIS:
        pts = np.argwhere(mv > 0)
        vals = mv[pts[:, 0], pts[:, 1], pts[:, 2]]
        xyzi_body = bytearray(4 + 4 * len(pts))
        struct.pack_into("<I", xyzi_body, 0, len(pts))
        packed = np.empty((len(pts), 4), dtype=np.uint8)
        packed[:, 0] = pts[:, 0].astype(np.uint8)
        packed[:, 1] = pts[:, 1].astype(np.uint8)
        packed[:, 2] = pts[:, 2].astype(np.uint8)
        packed[:, 3] = vals
        xyzi_body[4:] = packed.tobytes()
        model_chunks.append(_pack_chunk(b"SIZE", struct.pack("<III", mx, my, mz)))
        model_chunks.append(_pack_chunk(b"XYZI", bytes(xyzi_body)))
        scene_chunks: List[bytes] = []
        n_models = 1
    else:
        # Multi-model 256^3 tiling with exact `vox_loader.cpp` center-offset translations!
        model_idx = 0
        for x0 in range(0, mx, MAX_CHUNK_AXIS):
            x1 = min(mx, x0 + MAX_CHUNK_AXIS)
            sx = x1 - x0
            for y0 in range(0, my, MAX_CHUNK_AXIS):
                y1 = min(my, y0 + MAX_CHUNK_AXIS)
                sy = y1 - y0
                for z0 in range(0, mz, MAX_CHUNK_AXIS):
                    z1 = min(mz, z0 + MAX_CHUNK_AXIS)
                    sz = z1 - z0
                    sub = mv[x0:x1, y0:y1, z0:z1]
                    pts = np.argwhere(sub > 0)
                    if len(pts) == 0:
                        continue
                    vals = sub[pts[:, 0], pts[:, 1], pts[:, 2]]
                    xyzi_body = bytearray(4 + 4 * len(pts))
                    struct.pack_into("<I", xyzi_body, 0, len(pts))
                    packed = np.empty((len(pts), 4), dtype=np.uint8)
                    packed[:, 0] = pts[:, 0].astype(np.uint8)
                    packed[:, 1] = pts[:, 1].astype(np.uint8)
                    packed[:, 2] = pts[:, 2].astype(np.uint8)
                    packed[:, 3] = vals
                    xyzi_body[4:] = packed.tobytes()
                    model_chunks.append(_pack_chunk(b"SIZE", struct.pack("<III", sx, sy, sz)))
                    model_chunks.append(_pack_chunk(b"XYZI", bytes(xyzi_body)))
                    # `vox_loader.cpp` subtracts floor(size / 2) before adding `_t`!
                    t_vec = (x0 + (sx // 2), y0 + (sy // 2), z0 + (sz // 2))
                    tile_records.append((model_idx, t_vec))
                    model_idx += 1

        n_models = model_idx
        # Scene graph: nTRN(0) -> nGRP(1) -> [child nTRN -> nSHP]
        child_trn_ids: List[int] = []
        child_nodes: List[bytes] = []
        next_id = 2
        for mid, t_vec in tile_records:
            trn_id = next_id
            shp_id = next_id + 1
            next_id += 2
            child_trn_ids.append(trn_id)
            child_nodes.append(_pack_ntrn(trn_id, shp_id, translation=t_vec))
            child_nodes.append(_pack_nshp(shp_id, mid))
        scene_chunks = [_pack_ntrn(0, 1), _pack_ngrp(1, child_trn_ids)] + child_nodes

    children = b"".join(model_chunks) + b"".join(scene_chunks) + _pack_rgba_chunk() + _pack_matl_chunks()
    payload = b"VOX " + struct.pack("<I", 200) + _pack_chunk(b"MAIN", b"", children)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(out_path)

    voxel_scale = max(1, int(round(grid.voxel_size / VOXWORLD_BASE_CELL_M)))
    meta: Dict[str, object] = {
        "building_id": grid.building_id,
        "site_name": grid.site_name,
        "name": grid.name,
        "provenance": grid.provenance,
        "lod_level": int(grid.lod_level),
        "vox_file": out_path.name,
        "voxel_size_m": round(float(grid.voxel_size), 4),
        "voxworld_voxel_scale": voxel_scale,
        "dimensions_xyz_yup": [int(tx), int(ty), int(tz)],
        "dimensions_mv_zup": [int(mx), int(my), int(mz)],
        "world_size_xyz_m": [
            round(tx * grid.voxel_size, 3),
            round(ty * grid.voxel_size, 3),
            round(tz * grid.voxel_size, 3),
        ],
        "solid_voxels": int(np.count_nonzero(trimmed)),
        "models": n_models,
        "world_center_xz": [round(grid.center_world_xz[0], 3), round(grid.center_world_xz[1], 3)],
        "world_origin_y": round(grid.origin_local[1] + mins[1] * grid.voxel_size, 3),
        "yaw_deg": round(math.degrees(grid.yaw_rad), 3),
    }
    if write_manifest:
        out_path.with_suffix(".vox.json").write_text(json.dumps(meta, indent=2))
    return meta


def export_vox_with_lods(
    base_grid: SemanticGrid,
    out_path: Path,
    lod_grids: Sequence[SemanticGrid] = (),
    write_manifest: bool = True,
) -> Dict[str, object]:
    """Export LOD0 `.vox` plus optional coarser `_lod{k}.vox` siblings and unified manifest."""
    if not lod_grids:
        return export_vox(base_grid, out_path, write_manifest=write_manifest)

    base_meta = export_vox(base_grid, out_path, write_manifest=False)
    base_solids = max(1, int(base_meta["solid_voxels"]))
    lod_entries: List[Dict[str, object]] = [
        {
            "lod_level": int(base_grid.lod_level),
            "vox_file": out_path.name,
            "voxel_size_m": base_meta["voxel_size_m"],
            "voxworld_voxel_scale": base_meta["voxworld_voxel_scale"],
            "dimensions_xyz_yup": base_meta["dimensions_xyz_yup"],
            "world_size_xyz_m": base_meta["world_size_xyz_m"],
            "solid_voxels": base_meta["solid_voxels"],
            "models": base_meta["models"],
            "reduction_ratio": 1.0,
        }
    ]

    stem = out_path.stem
    for lg in sorted(lod_grids, key=lambda g: g.lod_level):
        lod_path = out_path.with_name(f"{stem}_lod{lg.lod_level}{out_path.suffix}")
        lm = export_vox(lg, lod_path, write_manifest=write_manifest)
        solids = max(1, int(lm["solid_voxels"]))
        lod_entries.append(
            {
                "lod_level": int(lg.lod_level),
                "vox_file": lod_path.name,
                "voxel_size_m": lm["voxel_size_m"],
                "voxworld_voxel_scale": lm["voxworld_voxel_scale"],
                "dimensions_xyz_yup": lm["dimensions_xyz_yup"],
                "world_size_xyz_m": lm["world_size_xyz_m"],
                "solid_voxels": lm["solid_voxels"],
                "models": lm["models"],
                "reduction_ratio": round(base_solids / float(solids), 2),
            }
        )

    base_meta["lods"] = lod_entries
    if write_manifest:
        out_path.with_suffix(".vox.json").write_text(json.dumps(base_meta, indent=2))
    return base_meta
