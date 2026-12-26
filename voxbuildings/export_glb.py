"""Stage 5c: Self-Contained PBR glTF 2.0 Binary (`.glb`) Exporter with 2D Greedy Meshing.

Converts any `SemanticGrid` (at any voxel size, e.g. 0.06 m, 0.125 m, 0.25 m, 0.50 m)
into a standard glTF 2.0 `.glb` mesh ready for Blender, Godot, Unity, Unreal, Three.js,
and any other 3D engine, with ZERO extra Python dependencies beyond `numpy`.

Key properties:
  - 2D greedy rectangle meshing across all 6 axis directions (`+X, -X, +Y, -Y, +Z, -Z`),
    merging coplanar same-material faces into minimal quads (10–30× fewer triangles than
    naive per-voxel cubes, critical at fine voxel sizes like 6 cm).
  - Exact outward CCW winding and unit face normals (`POSITION`, `NORMAL`, `indices`).
  - Full PBR materials mapped from `PALETTE_ENTRIES`: sRGB -> linear `baseColorFactor`,
    `roughnessFactor`, `metallicFactor`, and `emissiveFactor` for glowing windows/lanterns.
  - Real-world metric scale (`voxel_size` meters per voxel) in glTF's native Y-up
    right-handed coordinate system, optionally centered in XZ with ground at `y = 0`.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from voxbuildings.palette import PALETTE_BY_INDEX
from voxbuildings.voxelize import SemanticGrid

GLB_MAGIC = 0x46546C67       # b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A      # b"JSON"
CHUNK_BIN = 0x004E4942       # b"BIN\0"

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
COMPONENT_UNSIGNED_SHORT = 5123
COMPONENT_UNSIGNED_INT = 5125
COMPONENT_FLOAT = 5126


def _srgb_to_linear(c: int) -> float:
    x = max(0.0, min(1.0, c / 255.0))
    if x <= 0.04045:
        return x / 12.92
    return ((x + 0.055) / 1.055) ** 2.4


def _greedy_rects_2d(mask_2d: np.ndarray) -> List[Tuple[int, int, int, int, int]]:
    """Decompose a 2D uint8 material grid `(nu, nv)` into maximal same-material rectangles.

    Returns a list of `(u0, v0, du, dv, mat_id)` tuples with `mat_id > 0`.
    """
    nu, nv = mask_2d.shape
    work = mask_2d.copy()
    rects: List[Tuple[int, int, int, int, int]] = []

    nz_rows = np.flatnonzero(work.any(axis=1))
    for u in nz_rows:
        row = work[u]
        v = 0
        while v < nv:
            mat = int(row[v])
            if mat == 0:
                v += 1
                continue
            # Maximal width along V
            v1 = v + 1
            while v1 < nv and int(row[v1]) == mat:
                v1 += 1
            dv = v1 - v
            # Maximal height along U where entire [v:v1] span equals `mat`
            u1 = u + 1
            while u1 < nu:
                span = work[u1, v:v1]
                if not np.all(span == mat):
                    break
                u1 += 1
            du = u1 - u
            work[u:u1, v:v1] = 0
            rects.append((int(u), int(v), int(du), int(dv), mat))
            v = v1
    return rects


def _greedy_mesh_voxels(
    trimmed: np.ndarray,
    voxel_size: float,
    offset_xyz: Tuple[float, float, float],
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Greedy-mesh a trimmed `(tx, ty, tz)` uint8 voxel grid grouped by palette index.

    Returns `mat_id -> (positions[N,3] float32, normals[N,3] float32, indices[M] uint32)`.
    All quads have exact CCW outward winding verified against `(v1-v0) x (v2-v0) // normal`.
    """
    tx, ty, tz = trimmed.shape
    ox, oy, oz = offset_xyz
    vs = float(voxel_size)

    per_mat_pos: Dict[int, List[Tuple[float, float, float]]] = {}
    per_mat_nrm: Dict[int, List[Tuple[float, float, float]]] = {}
    per_mat_idx: Dict[int, List[int]] = {}

    def add_quad(
        mat: int,
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
        nrm: Tuple[float, float, float],
    ) -> None:
        plist = per_mat_pos.setdefault(mat, [])
        nlist = per_mat_nrm.setdefault(mat, [])
        ilist = per_mat_idx.setdefault(mat, [])
        base = len(plist)
        plist.extend((p0, p1, p2, p3))
        nlist.extend((nrm, nrm, nrm, nrm))
        ilist.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    # 1. +X faces: neighbor at x+1 is air; plane at x = i+1; U=y, V=z; CCW: (y0,z0)->(y1,z0)->(y1,z1)->(y0,z1)
    # Check: (0,du,0) x (0,du,dv) = (du*dv, 0, 0) => +X!
    for x in range(tx):
        sl = trimmed[x]
        if x + 1 < tx:
            exposed = np.where((sl > 0) & (trimmed[x + 1] == 0), sl, 0)
        else:
            exposed = sl
        if not np.any(exposed):
            continue
        px = ox + (x + 1) * vs
        for y0, z0, dy, dz, mat in _greedy_rects_2d(exposed):
            py0, py1 = oy + y0 * vs, oy + (y0 + dy) * vs
            pz0, pz1 = oz + z0 * vs, oz + (z0 + dz) * vs
            add_quad(mat, (px, py0, pz0), (px, py1, pz0), (px, py1, pz1), (px, py0, pz1), (1.0, 0.0, 0.0))

    # 2. -X faces: neighbor at x-1 is air; plane at x = i; CCW: (y0,z0)->(y0,z1)->(y1,z1)->(y1,z0)
    # Check: (0,0,dv) x (0,du,dv) = (-du*dv, 0, 0) => -X!
    for x in range(tx):
        sl = trimmed[x]
        if x > 0:
            exposed = np.where((sl > 0) & (trimmed[x - 1] == 0), sl, 0)
        else:
            exposed = sl
        if not np.any(exposed):
            continue
        px = ox + x * vs
        for y0, z0, dy, dz, mat in _greedy_rects_2d(exposed):
            py0, py1 = oy + y0 * vs, oy + (y0 + dy) * vs
            pz0, pz1 = oz + z0 * vs, oz + (z0 + dz) * vs
            add_quad(mat, (px, py0, pz0), (px, py0, pz1), (px, py1, pz1), (px, py1, pz0), (-1.0, 0.0, 0.0))

    # 3. +Y faces: neighbor at y+1 is air; plane at y = j+1; U=x, V=z; CCW: (x0,z0)->(x0,z1)->(x1,z1)->(x1,z0)
    # Check: (0,0,dv) x (du,0,dv) = (0, du*dv, 0) => +Y!
    for y in range(ty):
        sl = trimmed[:, y, :]
        if y + 1 < ty:
            exposed = np.where((sl > 0) & (trimmed[:, y + 1, :] == 0), sl, 0)
        else:
            exposed = sl
        if not np.any(exposed):
            continue
        py = oy + (y + 1) * vs
        for x0, z0, dx, dz, mat in _greedy_rects_2d(exposed):
            px0, px1 = ox + x0 * vs, ox + (x0 + dx) * vs
            pz0, pz1 = oz + z0 * vs, oz + (z0 + dz) * vs
            add_quad(mat, (px0, py, pz0), (px0, py, pz1), (px1, py, pz1), (px1, py, pz0), (0.0, 1.0, 0.0))

    # 4. -Y faces: neighbor at y-1 is air; plane at y = j; CCW: (x0,z0)->(x1,z0)->(x1,z1)->(x0,z1)
    # Check: (du,0,0) x (du,0,dv) = (0, -du*dv, 0) => -Y!
    for y in range(ty):
        sl = trimmed[:, y, :]
        if y > 0:
            exposed = np.where((sl > 0) & (trimmed[:, y - 1, :] == 0), sl, 0)
        else:
            exposed = sl
        if not np.any(exposed):
            continue
        py = oy + y * vs
        for x0, z0, dx, dz, mat in _greedy_rects_2d(exposed):
            px0, px1 = ox + x0 * vs, ox + (x0 + dx) * vs
            pz0, pz1 = oz + z0 * vs, oz + (z0 + dz) * vs
            add_quad(mat, (px0, py, pz0), (px1, py, pz0), (px1, py, pz1), (px0, py, pz1), (0.0, -1.0, 0.0))

    # 5. +Z faces: neighbor at z+1 is air; plane at z = k+1; U=x, V=y; CCW: (x0,y0)->(x1,y0)->(x1,y1)->(x0,y1)
    # Check: (du,0,0) x (du,dv,0) = (0, 0, du*dv) => +Z!
    for z in range(tz):
        sl = trimmed[:, :, z]
        if z + 1 < tz:
            exposed = np.where((sl > 0) & (trimmed[:, :, z + 1] == 0), sl, 0)
        else:
            exposed = sl
        if not np.any(exposed):
            continue
        pz = oz + (z + 1) * vs
        for x0, y0, dx, dy, mat in _greedy_rects_2d(exposed):
            px0, px1 = ox + x0 * vs, ox + (x0 + dx) * vs
            py0, py1 = oy + y0 * vs, oy + (y0 + dy) * vs
            add_quad(mat, (px0, py0, pz), (px1, py0, pz), (px1, py1, pz), (px0, py1, pz), (0.0, 0.0, 1.0))

    # 6. -Z faces: neighbor at z-1 is air; plane at z = k; CCW: (x0,y0)->(x0,y1)->(x1,y1)->(x1,y0)
    # Check: (0,dv,0) x (du,dv,0) = (0, 0, -du*dv) => -Z!
    for z in range(tz):
        sl = trimmed[:, :, z]
        if z > 0:
            exposed = np.where((sl > 0) & (trimmed[:, :, z - 1] == 0), sl, 0)
        else:
            exposed = sl
        if not np.any(exposed):
            continue
        pz = oz + z * vs
        for x0, y0, dx, dy, mat in _greedy_rects_2d(exposed):
            px0, px1 = ox + x0 * vs, ox + (x0 + dx) * vs
            py0, py1 = oy + y0 * vs, oy + (y0 + dy) * vs
            add_quad(mat, (px0, py0, pz), (px0, py1, pz), (px1, py1, pz), (px1, py0, pz), (0.0, 0.0, -1.0))

    out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mat in sorted(per_mat_pos.keys()):
        pos = np.asarray(per_mat_pos[mat], dtype=np.float32)
        nrm = np.asarray(per_mat_nrm[mat], dtype=np.float32)
        idx = np.asarray(per_mat_idx[mat], dtype=np.uint32)
        out[mat] = (pos, nrm, idx)
    return out


def _material_gltf(mat_idx: int) -> Dict[str, object]:
    e = PALETTE_BY_INDEX.get(mat_idx)
    if e is None:
        return {
            "name": f"mat_{mat_idx}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.5, 0.5, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
        }
    lr = round(_srgb_to_linear(e.srgb[0]), 5)
    lg = round(_srgb_to_linear(e.srgb[1]), 5)
    lb = round(_srgb_to_linear(e.srgb[2]), 5)
    metallic = round(float(e.metal), 4) if e.matl_type == "_metal" else 0.0
    roughness = round(max(0.04, min(1.0, float(e.rough))), 4)
    mat: Dict[str, object] = {
        "name": e.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [lr, lg, lb, 1.0],
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        },
    }
    if e.matl_type == "_emit" and e.emit > 0.0:
        scale = min(1.0, float(e.emit))
        mat["emissiveFactor"] = [
            round(lr * scale, 5),
            round(lg * scale, 5),
            round(lb * scale, 5),
        ]
    return mat


def export_glb(
    grid: SemanticGrid,
    out_path: Path,
    *,
    write_manifest: bool = True,
    center_xz: bool = True,
    ground_y0: bool = True,
) -> Dict[str, object]:
    """Write a `SemanticGrid` to a greedy-meshed PBR glTF 2.0 `.glb` file."""
    vox = grid.voxels
    nz_pts = np.argwhere(vox > 0)
    if len(nz_pts) == 0:
        raise ValueError(f"Cannot export empty SemanticGrid to .glb for {grid.building_id}")

    mins = nz_pts.min(axis=0)
    maxs = nz_pts.max(axis=0) + 1
    trimmed = vox[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]
    tx, ty, tz = trimmed.shape
    vs = float(grid.voxel_size)

    ox = -0.5 * tx * vs if center_xz else 0.0
    oy = 0.0 if ground_y0 else (grid.origin_local[1] + mins[1] * vs)
    oz = -0.5 * tz * vs if center_xz else 0.0

    mesh_by_mat = _greedy_mesh_voxels(trimmed, vs, (ox, oy, oz))

    bin_chunks: List[bytes] = []
    bin_offset = 0
    buffer_views: List[Dict[str, object]] = []
    accessors: List[Dict[str, object]] = []
    materials: List[Dict[str, object]] = []
    primitives: List[Dict[str, object]] = []

    def append_buffer(raw: bytes, target: int) -> int:
        nonlocal bin_offset
        pad = (4 - (len(raw) % 4)) % 4
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": bin_offset,
            "byteLength": len(raw),
            "target": target,
        })
        bin_chunks.append(raw + (b"\x00" * pad))
        bin_offset += len(raw) + pad
        return bv_idx

    total_verts = 0
    total_tris = 0

    for mat_id, (pos, nrm, idx) in mesh_by_mat.items():
        mat_slot = len(materials)
        materials.append(_material_gltf(mat_id))

        pos_bv = append_buffer(np.ascontiguousarray(pos, dtype="<f4").tobytes(), ARRAY_BUFFER)
        nrm_bv = append_buffer(np.ascontiguousarray(nrm, dtype="<f4").tobytes(), ARRAY_BUFFER)

        n_verts = int(pos.shape[0])
        if n_verts <= 65535:
            idx_raw = np.ascontiguousarray(idx, dtype="<u2").tobytes()
            idx_comp = COMPONENT_UNSIGNED_SHORT
        else:
            idx_raw = np.ascontiguousarray(idx, dtype="<u4").tobytes()
            idx_comp = COMPONENT_UNSIGNED_INT
        idx_bv = append_buffer(idx_raw, ELEMENT_ARRAY_BUFFER)

        pmin = [float(v) for v in pos.min(axis=0)]
        pmax = [float(v) for v in pos.max(axis=0)]

        pos_acc = len(accessors)
        accessors.append({
            "bufferView": pos_bv,
            "componentType": COMPONENT_FLOAT,
            "count": n_verts,
            "type": "VEC3",
            "min": pmin,
            "max": pmax,
        })
        nrm_acc = len(accessors)
        accessors.append({
            "bufferView": nrm_bv,
            "componentType": COMPONENT_FLOAT,
            "count": n_verts,
            "type": "VEC3",
        })
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": idx_comp,
            "count": int(idx.shape[0]),
            "type": "SCALAR",
        })

        primitives.append({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
            },
            "indices": idx_acc,
            "material": mat_slot,
        })
        total_verts += n_verts
        total_tris += int(idx.shape[0]) // 3

    bin_data = b"".join(bin_chunks)
    mesh_name = grid.name or grid.building_id
    gltf_doc: Dict[str, object] = {
        "asset": {
            "version": "2.0",
            "generator": "voxbuildings-glb-greedy",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh_name}],
        "meshes": [{"name": mesh_name, "primitives": primitives}],
        "materials": materials,
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_data)
    glb_payload = (
        struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len)
        + struct.pack("<II", len(json_chunk), CHUNK_JSON)
        + json_chunk
        + struct.pack("<II", len(bin_data), CHUNK_BIN)
        + bin_data
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(glb_payload)
    tmp.replace(out_path)

    meta: Dict[str, object] = {
        "building_id": grid.building_id,
        "site_name": grid.site_name,
        "name": grid.name,
        "provenance": grid.provenance,
        "lod_level": int(grid.lod_level),
        "glb_file": out_path.name,
        "voxel_size_m": round(vs, 4),
        "dimensions_xyz_yup": [int(tx), int(ty), int(tz)],
        "world_size_xyz_m": [
            round(tx * vs, 3),
            round(ty * vs, 3),
            round(tz * vs, 3),
        ],
        "solid_voxels": int(np.count_nonzero(trimmed)),
        "materials": len(materials),
        "vertices": total_verts,
        "triangles": total_tris,
        "glb_bytes": len(glb_payload),
        "world_center_xz": [round(grid.center_world_xz[0], 3), round(grid.center_world_xz[1], 3)],
        "world_origin_y": round(grid.origin_local[1] + mins[1] * vs, 3),
        "yaw_deg": round(math.degrees(grid.yaw_rad), 3),
    }
    if write_manifest:
        out_path.with_suffix(".glb.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def export_glb_with_lods(
    base_grid: SemanticGrid,
    out_path: Path,
    lod_grids: Sequence[SemanticGrid] = (),
    *,
    write_manifest: bool = True,
    center_xz: bool = True,
    ground_y0: bool = True,
) -> Dict[str, object]:
    """Write a base LOD0 `.glb` plus optional `_lod1.glb`, `_lod2.glb`, ... siblings."""
    meta = export_glb(
        base_grid,
        out_path,
        write_manifest=False,
        center_xz=center_xz,
        ground_y0=ground_y0,
    )
    lod_entries: List[Dict[str, object]] = []
    for lg in lod_grids:
        lod_path = out_path.with_name(f"{out_path.stem}_lod{int(lg.lod_level)}{out_path.suffix}")
        lm = export_glb(
            lg,
            lod_path,
            write_manifest=False,
            center_xz=center_xz,
            ground_y0=ground_y0,
        )
        lod_entries.append({
            "lod_level": lm["lod_level"],
            "glb_file": lm["glb_file"],
            "voxel_size_m": lm["voxel_size_m"],
            "dimensions_xyz_yup": lm["dimensions_xyz_yup"],
            "world_size_xyz_m": lm["world_size_xyz_m"],
            "solid_voxels": lm["solid_voxels"],
            "triangles": lm["triangles"],
            "glb_bytes": lm["glb_bytes"],
        })
    if lod_entries:
        meta["lods"] = lod_entries
    if write_manifest:
        out_path.with_suffix(".glb.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
