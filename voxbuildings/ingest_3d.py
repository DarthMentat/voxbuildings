"""3D Point Cloud & Gaussian Splat Shape Distillation (`ingest_3d.py`).

Point clouds (LiDAR `.las`/`.laz`, photogrammetry `.ply`, `.npz`/`.csv`) and
3D Gaussian Splats (`.ply` 3DGS with SH0 `f_dc_0..2`, `opacity`, `scale_0..2`,
or compact Antimatter15 `.splat`) exist for many real-world landmarks and
towns. Raw splats/clouds are noisy, full of floaters & trees, and look blobby
if naively voxelized.

Instead, this module **distills** a point cloud or Gaussian splat into clean,
crisp architectural massing (`MassingResult`) + real-world OKLab-matched wall
and roof palette families:
  1. Parse `.ply` (3DGS or RGB point cloud), `.splat`, `.las` (ASPRS class
     filtering), or `.npz`/`.csv` with pure NumPy (zero heavy dependencies).
  2. Filter Gaussian floaters (low sigmoid opacity / giant scale), outliers,
     and green foliage (ExG vegetation index) when RGB is present.
  3. Register onto the 2D building footprint (either direct georeferenced
     world coords OR automatic PCA/OBB + 4-way IoU alignment for unreferenced
     Luma / Polycam / Scaniverse splats).
  4. Rasterize a footprint-clipped Normalized Digital Surface Model (nDSM)
     `H(x, z)` + wall/roof RGB maps at 0.5 m resolution.
  5. Segment persistent architectural height tiers (>=2.5 m steps) via
     multi-modal quantile/connected-component clustering -> crisp nested
     `MassTier` polygons + `RoofPatch` surfaces with measured roof slopes!
  6. Match real wall & roof colors into the artist pixel-art palette via OKLab!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely import Polygon, MultiPolygon, contains_xy
from shapely.affinity import affine_transform, rotate, scale, translate
from shapely.ops import unary_union

from .massing import MassTier, MassingResult, RoofPatch, _clean_poly, _iter_polys, _poly_principal_axis
from .palette import match_rgb_to_roof_family, match_rgb_to_wall_family

SH_C0 = 0.28209479177387814


@dataclass
class PointCloud3D:
    """Unified in-memory representation of a point cloud or 3D Gaussian Splat."""
    xyz: np.ndarray                     # float64 (N, 3)
    rgb: Optional[np.ndarray] = None    # uint8 (N, 3) in [0, 255]
    opacity: Optional[np.ndarray] = None  # float32 (N,) in [0, 1]
    scale: Optional[np.ndarray] = None    # float32 (N,) max linear radius
    classification: Optional[np.ndarray] = None  # uint8 (N,) ASPRS class
    up_axis: str = "y"                  # "y" (VoxWorld/3DGS OpenGL) or "z" (LiDAR/Blender)
    georeferenced: bool = False         # True if xyz is already in VoxWorld world meters
    source_format: str = "ply"
    y_already_relative: bool = False    # True if elevation is already height-above-ground (nDSM)


@dataclass
class Distilled3DResult:
    """Architectural shape + color distilled from a 3D point cloud or Gaussian splat."""
    massing: MassingResult
    wall_family: Optional[str]
    roof_family: Optional[str]
    wall_rgb: Optional[Tuple[int, int, int]]
    roof_rgb: Optional[Tuple[int, int, int]]
    ndsm: np.ndarray             # float32 (nx, nz) height above ground in meters
    ndsm_rgb: np.ndarray         # uint8 (nx, nz, 3) top-down denoised color
    points_used: int
    alignment_iou: float
    detected_tiers: int
    coverage_frac: float = 1.0
    h_p50: float = 0.0
    h_p95: float = 0.0
    h_std: float = 0.0


# ---------------------------------------------------------------------------
# Pure-NumPy Readers: PLY (3DGS & RGB Point Cloud), .splat, .las, .npz
# ---------------------------------------------------------------------------

_PLY_DTYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def load_ply(path: Path, up_axis: str = "y", georeferenced: bool = False) -> PointCloud3D:
    """Load ASCII or binary `.ply`; auto-detects 3D Gaussian Splat (`f_dc_0..2`, `opacity`)."""
    with path.open("rb") as f:
        fmt = "ascii"
        vertex_count = 0
        in_vertex = False
        props: List[Tuple[str, str]] = []
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = (parts[1] == "vertex")
                if in_vertex:
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List vertex properties unsupported in {path}")
                props.append((parts[2], _PLY_DTYPE_MAP[parts[1]]))

        if vertex_count <= 0:
            raise ValueError(f"PLY has 0 vertices: {path}")

        if fmt == "ascii":
            text = f.read().decode("ascii", errors="ignore").splitlines()
            arr = np.loadtxt(text[:vertex_count], dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            names = [p[0] for p in props]
            cols = {name: arr[:, i] for i, name in enumerate(names)}
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + dt) for name, dt in props])
            raw = np.fromfile(f, dtype=dtype, count=vertex_count)
            cols = {name: raw[name] for name, _ in props}

    xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1).astype(np.float64)

    rgb: Optional[np.ndarray] = None
    opacity: Optional[np.ndarray] = None
    scale_arr: Optional[np.ndarray] = None
    src_fmt = "ply_pointcloud"

    if "f_dc_0" in cols and "f_dc_1" in cols and "f_dc_2" in cols:
        # 3D Gaussian Splat! Decode spherical harmonic DC term -> sRGB [0, 255]
        src_fmt = "ply_3dgs"
        dc = np.stack([cols["f_dc_0"], cols["f_dc_1"], cols["f_dc_2"]], axis=1).astype(np.float32)
        rgb = np.clip((0.5 + SH_C0 * dc) * 255.0, 0.0, 255.0).astype(np.uint8)
        if "opacity" in cols:
            op = cols["opacity"].astype(np.float32)
            # Standard 3DGS stores logit(opacity); sigmoid maps to (0, 1)
            opacity = (1.0 / (1.0 + np.exp(-np.clip(op, -20.0, 20.0)))).astype(np.float32)
        if "scale_0" in cols and "scale_1" in cols and "scale_2" in cols:
            sc = np.stack([cols["scale_0"], cols["scale_1"], cols["scale_2"]], axis=1).astype(np.float32)
            scale_arr = np.exp(np.clip(np.max(sc, axis=1), -15.0, 6.0)).astype(np.float32)
    elif "red" in cols and "green" in cols and "blue" in cols:
        r = cols["red"].astype(np.float32)
        g = cols["green"].astype(np.float32)
        b = cols["blue"].astype(np.float32)
        if float(np.max(r)) <= 1.0 and float(np.max(g)) <= 1.0 and float(np.max(b)) <= 1.0:
            r, g, b = r * 255.0, g * 255.0, b * 255.0
        rgb = np.clip(np.stack([r, g, b], axis=1), 0.0, 255.0).astype(np.uint8)

    return PointCloud3D(
        xyz=xyz,
        rgb=rgb,
        opacity=opacity,
        scale=scale_arr,
        up_axis=up_axis,
        georeferenced=georeferenced,
        source_format=src_fmt,
    )


def load_splat(path: Path, up_axis: str = "y", georeferenced: bool = False) -> PointCloud3D:
    """Load compact Antimatter15 `.splat` binary 3D Gaussian Splat (32 bytes/splat)."""
    dt = np.dtype([
        ("pos", "<3f4"),
        ("scale", "<3f4"),
        ("rgba", "4u1"),
        ("rot", "4u1"),
    ])
    raw = np.fromfile(path, dtype=dt)
    xyz = raw["pos"].astype(np.float64)
    rgb = raw["rgba"][:, :3].astype(np.uint8)
    opacity = (raw["rgba"][:, 3].astype(np.float32) / 255.0)
    scale_arr = np.max(raw["scale"].astype(np.float32), axis=1)
    return PointCloud3D(
        xyz=xyz,
        rgb=rgb,
        opacity=opacity,
        scale=scale_arr,
        up_axis=up_axis,
        georeferenced=georeferenced,
        source_format="splat_3dgs",
    )


def load_las(path: Path, georeferenced: bool = True) -> PointCloud3D:
    """Load ASPRS `.las` or compressed `.laz` v1.2–1.4 LiDAR point cloud (Z-up)."""
    if path.suffix.lower() == ".laz":
        import laspy
        las = laspy.read(str(path))
        xyz = np.stack([np.asarray(las.x, dtype=np.float64),
                        np.asarray(las.y, dtype=np.float64),
                        np.asarray(las.z, dtype=np.float64)], axis=1)
        classification = np.asarray(las.classification, dtype=np.uint8) if hasattr(las, "classification") else None
        rgb: Optional[np.ndarray] = None
        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            r16 = np.asarray(las.red, dtype=np.float32)
            g16 = np.asarray(las.green, dtype=np.float32)
            b16 = np.asarray(las.blue, dtype=np.float32)
            scale_c = 256.0 if float(np.max(r16)) > 255.0 else 1.0
            rgb = np.clip(np.stack([r16 / scale_c, g16 / scale_c, b16 / scale_c], axis=1), 0, 255).astype(np.uint8)
        return PointCloud3D(
            xyz=xyz,
            rgb=rgb,
            classification=classification,
            up_axis="z",
            georeferenced=georeferenced,
            source_format="laz_lidar",
        )

    data = path.read_bytes()
    if len(data) < 227 or data[:4] != b"LASF":
        raise ValueError(f"Not a valid LAS file: {path}")
    ver_major, ver_minor = data[24], data[25]
    offset_pts = struct.unpack_from("<I", data, 96)[0]
    pt_fmt = data[104] & 0x3F
    pt_len = struct.unpack_from("<H", data, 105)[0]
    legacy_count = struct.unpack_from("<I", data, 107)[0]
    sx, sy, sz = struct.unpack_from("<ddd", data, 131)
    ox, oy, oz = struct.unpack_from("<ddd", data, 155)
    if ver_major == 1 and ver_minor >= 4 and len(data) >= 255:
        n_pts = struct.unpack_from("<Q", data, 247)[0]
    else:
        n_pts = legacy_count

    buf = np.frombuffer(data, dtype=np.uint8, offset=offset_pts, count=n_pts * pt_len).reshape(n_pts, pt_len)
    ix = np.frombuffer(buf[:, 0:4].tobytes(), dtype="<i4")
    iy = np.frombuffer(buf[:, 4:8].tobytes(), dtype="<i4")
    iz = np.frombuffer(buf[:, 8:12].tobytes(), dtype="<i4")
    xyz = np.stack([ix * sx + ox, iy * sy + oy, iz * sz + oz], axis=1)

    cls_offset = 15 if pt_fmt <= 5 else 16
    classification = (buf[:, cls_offset] & 0x1F) if pt_fmt <= 5 else buf[:, cls_offset]

    rgb = None
    rgb_offsets = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30}
    if pt_fmt in rgb_offsets and pt_len >= rgb_offsets[pt_fmt] + 6:
        ro = rgb_offsets[pt_fmt]
        r16 = np.frombuffer(buf[:, ro:ro + 2].tobytes(), dtype="<u2")
        g16 = np.frombuffer(buf[:, ro + 2:ro + 4].tobytes(), dtype="<u2")
        b16 = np.frombuffer(buf[:, ro + 4:ro + 6].tobytes(), dtype="<u2")
        scale_c = 256.0 if int(np.max(r16)) > 255 else 1.0
        rgb = np.clip(np.stack([r16 / scale_c, g16 / scale_c, b16 / scale_c], axis=1), 0, 255).astype(np.uint8)

    return PointCloud3D(
        xyz=xyz,
        rgb=rgb,
        classification=classification,
        up_axis="z",
        georeferenced=georeferenced,
        source_format="las_lidar",
    )


def load_point_cloud(path: Path, up_axis: str = "auto", georeferenced: bool = False) -> PointCloud3D:
    """Auto-detect and load `.ply` (3DGS or RGB), `.splat`, `.las`, `.laz`, or `.npz`."""
    ext = path.suffix.lower()
    if ext == ".ply":
        return load_ply(path, up_axis="y" if up_axis == "auto" else up_axis, georeferenced=georeferenced)
    if ext == ".splat":
        return load_splat(path, up_axis="y" if up_axis == "auto" else up_axis, georeferenced=georeferenced)
    if ext in (".las", ".laz"):
        return load_las(path, georeferenced=True if not georeferenced else georeferenced)
    if ext == ".npz":
        z = np.load(path)
        return PointCloud3D(
            xyz=z["xyz"].astype(np.float64),
            rgb=z["rgb"].astype(np.uint8) if "rgb" in z else None,
            opacity=z["opacity"].astype(np.float32) if "opacity" in z else None,
            up_axis="y" if up_axis == "auto" else up_axis,
            georeferenced=georeferenced,
            source_format="npz",
        )
    raise ValueError(f"Unsupported 3D input format: {path.suffix} (supported: .ply, .splat, .las, .laz, .npz)")


# ---------------------------------------------------------------------------
# Denoising, Registration & Architectural Distillation
# ---------------------------------------------------------------------------

def _to_xz_y(cloud: PointCloud3D) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert cloud coordinates to `(x_east, z_south, y_up)`."""
    if cloud.up_axis == "z":
        return cloud.xyz[:, 0], -cloud.xyz[:, 1], cloud.xyz[:, 2]
    return cloud.xyz[:, 0], cloud.xyz[:, 2], cloud.xyz[:, 1]


def _filter_cloud(
    cloud: PointCloud3D,
    min_opacity: float = 0.35,
    max_scale_m: float = 2.5,
    filter_vegetation: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Strip 3DGS floaters, oversized blobs, non-building LiDAR classes, and foliage."""
    x, z, y = _to_xz_y(cloud)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    if cloud.opacity is not None:
        mask &= cloud.opacity >= min_opacity
    if cloud.scale is not None:
        mask &= cloud.scale <= max_scale_m
    if cloud.classification is not None:
        # Keep Building (6) if present, else exclude vegetation (3,4,5) & noise (7,18)
        has_bldg = np.any(cloud.classification == 6)
        if has_bldg:
            mask &= (cloud.classification == 6) | (cloud.classification == 2)
        else:
            mask &= ~np.isin(cloud.classification, [3, 4, 5, 7, 18])

    rgb = cloud.rgb
    if filter_vegetation and rgb is not None:
        rf = rgb[:, 0].astype(np.float32)
        gf = rgb[:, 1].astype(np.float32)
        bf = rgb[:, 2].astype(np.float32)
        # Excess Green index filters bright foliage trees while keeping muted verdigris copper roofs!
        # Verdigris copper has blue close to green (b >= 0.78*g), whereas foliage has g >> b and g > r.
        exg = 2.0 * gf - rf - bf
        is_foliage = (exg > 48.0) & (gf > bf * 1.28) & (gf > rf * 1.12)
        mask &= ~is_foliage

    x, z, y = x[mask], z[mask], y[mask]
    rgb_out = rgb[mask] if rgb is not None else None
    return x, z, y, rgb_out


def _align_cloud_to_footprint(
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    footprint: Polygon,
    georeferenced: bool,
    y_already_relative: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Align `(x, z, y)` point cloud to the target footprint `(x east, z south)` and ground `y=0`."""
    if len(x) < 16:
        return x, z, y, 0.0

    if y_already_relative:
        y_rel = np.maximum(0.0, y)
    else:
        y0 = float(np.percentile(y, 4.0))
        y_rel = np.maximum(0.0, y - y0)

    if georeferenced:
        inside = contains_xy(footprint.buffer(1.5), x, z)
        iou = float(np.mean(inside))
        return x, z, y_rel, iou

    # Unreferenced Gaussian splat / photogrammetry scan:
    # Align dense above-ground points' 2D OBB to footprint's OBB across 4 canonical 90°/180° flips
    elev_mask = y_rel >= max(1.0, float(np.percentile(y_rel, 20.0)))
    px, pz = x[elev_mask], z[elev_mask]
    if len(px) < 16:
        px, pz = x, z

    # PCA principal axis of cloud 2D points
    c_mean = np.array([float(np.mean(px)), float(np.mean(pz))])
    pts = np.stack([px - c_mean[0], pz - c_mean[1]], axis=1)
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    cloud_u = eigvecs[:, 1]  # major axis
    cloud_v = eigvecs[:, 0]  # minor axis
    proj_u = pts @ cloud_u
    proj_v = pts @ cloud_v
    c_len = max(float(np.percentile(proj_u, 97) - np.percentile(proj_u, 3)), 1.0)
    c_wid = max(float(np.percentile(proj_v, 97) - np.percentile(proj_v, 3)), 1.0)
    c_ang = math.atan2(float(cloud_u[1]), float(cloud_u[0]))

    # Footprint OBB
    f_axis, f_hw = _poly_principal_axis(footprint)
    fc = list(f_axis.coords)
    f_dir = np.array([fc[1][0] - fc[0][0], fc[1][1] - fc[0][1]])
    f_len = max(float(np.linalg.norm(f_dir)), 1.0)
    f_ang = math.atan2(float(f_dir[1]), float(f_dir[0]))
    f_center = np.array([footprint.centroid.x, footprint.centroid.y])

    scale_factor = float(np.clip(f_len / c_len, 0.05, 50.0))
    # Subsample for fast alignment IoU search
    sub = np.arange(0, len(px), max(1, len(px) // 2500))
    s_pts = np.stack([px[sub] - c_mean[0], pz[sub] - c_mean[1]], axis=1)

    best_score = -1.0
    best_params = (0.0, 1.0)
    for flip in (1.0, -1.0):
        for delta in (0.0, math.pi):
            rot = f_ang - c_ang * flip + delta
            ca, sa = math.cos(rot), math.sin(rot)
            rx = (s_pts[:, 0] * ca - (s_pts[:, 1] * flip) * sa) * scale_factor + f_center[0]
            rz = (s_pts[:, 0] * sa + (s_pts[:, 1] * flip) * ca) * scale_factor + f_center[1]
            hit = float(np.mean(contains_xy(footprint.buffer(1.0), rx, rz)))
            if hit > best_score:
                best_score = hit
                best_params = (rot, flip)

    rot, flip = best_params
    ca, sa = math.cos(rot), math.sin(rot)
    dx = x - c_mean[0]
    dz = (z - c_mean[1]) * flip
    ax = (dx * ca - dz * sa) * scale_factor + f_center[0]
    az = (dx * sa + dz * ca) * scale_factor + f_center[1]
    ay = y_rel * scale_factor
    return ax, az, ay, best_score


def _mask_to_polygons(
    mask: np.ndarray,
    x0: float,
    z0: float,
    cell: float,
    clip_poly: Polygon,
    min_area: float = 14.0,
) -> List[Polygon]:
    """Convert a 2D boolean raster mask into clean orthogonalized Shapely polygons."""
    nx, nz = mask.shape
    boxes = []
    # Run-length merge along Z for speed before unary_union
    for i in range(nx):
        col = mask[i]
        if not np.any(col):
            continue
        x_lo = x0 + i * cell
        x_hi = x_lo + cell
        padded = np.concatenate([[False], col, [False]])
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            z_lo = z0 + s * cell
            z_hi = z0 + e * cell
            boxes.append(Polygon([(x_lo, z_lo), (x_hi, z_lo), (x_hi, z_hi), (x_lo, z_hi)]))
    if not boxes:
        return []
    merged = unary_union(boxes)
    # Morphological smooth + simplify to remove stair-stepping while staying crisp
    smooth = merged.buffer(cell * 0.65, join_style="mitre").buffer(-cell * 0.65, join_style="mitre")
    smooth = smooth.simplify(cell * 0.9, preserve_topology=True)
    clipped = _clean_poly(clip_poly.intersection(smooth), min_area=min_area)
    return _iter_polys(clipped, min_area=min_area)


def _interior_slope_median(ndsm: np.ndarray, mask: np.ndarray, cell_m: float) -> float:
    """Compute median roof slope strictly across interior cell pairs (never across 0-height edges!)."""
    nx, nz = ndsm.shape
    if nx < 3 or nz < 3:
        return 0.0
    m = mask & (ndsm >= 1.5)
    # Interior cells where all 4 cardinal neighbors are also valid roof cells
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    if int(np.count_nonzero(inner)) >= 4:
        gx = (ndsm[2:, 1:-1] - ndsm[:-2, 1:-1]) / (2.0 * cell_m)
        gz = (ndsm[1:-1, 2:] - ndsm[1:-1, :-2]) / (2.0 * cell_m)
        return float(np.median(np.hypot(gx[inner], gz[inner])))
    # Fallback for narrow buildings: one-sided valid adjacent differences
    diffs: List[np.ndarray] = []
    mx = m[1:, :] & m[:-1, :]
    if np.any(mx):
        diffs.append(np.abs(ndsm[1:, :][mx] - ndsm[:-1, :][mx]) / cell_m)
    mz = m[:, 1:] & m[:, :-1]
    if np.any(mz):
        diffs.append(np.abs(ndsm[:, 1:][mz] - ndsm[:, :-1][mz]) / cell_m)
    if not diffs:
        return 0.0
    return float(np.median(np.concatenate(diffs)))


def _erode_mask(mask: np.ndarray) -> np.ndarray:
    """4-connected 1-cell binary erosion to suppress overhanging perimeter tree branches."""
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return mask
    out = np.zeros_like(mask)
    out[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1] & mask[2:, 1:-1]
        & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    return out


def distill_ndsm_to_massing(
    ndsm_raw: np.ndarray,
    footprint: Polygon,
    minx: float,
    minz: float,
    cell_m: float,
    *,
    ndsm_rgb: Optional[np.ndarray] = None,
    floor_h: float = 3.1,
    max_tiers: int = 3,
    source_format: str = "lidar_ndsm",
    provenance: str = "lidar_ndsm",
    points_used: int = 0,
    alignment_iou: float = 1.0,
    wall_rgb: Optional[Tuple[int, int, int]] = None,
    roof_rgb: Optional[Tuple[int, int, int]] = None,
    wall_family: Optional[str] = None,
    roof_family: Optional[str] = None,
    prefer_gable: bool = True,
) -> Distilled3DResult:
    """Distill a footprint-aligned Normalized DSM `(nx, nz)` (meters above ground) into crisp massing.

    Shared by BOTH airborne point clouds (`.las`/`.laz`), 3D Gaussian Splats (`.ply`/`.splat`),
    and raster LiDAR `DSM - DTM` nDSM cutouts (LINZ NZ, Scotland SRSP, Vorarlberg VoGIS).
    """
    ndsm = np.where(np.isfinite(ndsm_raw), np.maximum(0.0, ndsm_raw), 0.0).astype(np.float32)
    nx, nz = ndsm.shape
    if ndsm_rgb is None:
        ndsm_rgb = np.zeros((nx, nz, 3), dtype=np.uint8)

    # Mask to footprint interior
    cx = minx + (np.arange(nx) + 0.5) * cell_m
    cz = minz + (np.arange(nz) + 0.5) * cell_m
    gx_m, gz_m = np.meshgrid(cx, cz, indexing="ij")
    fp_mask = contains_xy(footprint, gx_m, gz_m)
    n_fp_cells = int(np.count_nonzero(fp_mask))
    if n_fp_cells < 4:
        raise ValueError("Footprint covers fewer than 4 nDSM cells.")

    # Measure raw valid coverage BEFORE hole-filling so QA catches partial/empty tiles!
    raw_valid_cells = int(np.count_nonzero(fp_mask & (ndsm >= 1.8)))
    coverage_frac = raw_valid_cells / max(1, n_fp_cells)

    # Fill isolated interior holes via 3x3 max-neighbor pass (2 iterations)
    for _ in range(2):
        zero_in = fp_mask & (ndsm <= 0.5)
        if not np.any(zero_in):
            break
        padded = np.pad(ndsm, 1, mode="edge")
        nbr = np.maximum.reduce([
            padded[:-2, 1:-1], padded[2:, 1:-1],
            padded[1:-1, :-2], padded[1:-1, 2:],
        ])
        ndsm[zero_in] = nbr[zero_in]

    # Smooth 3x3 median ONLY inside footprint (ignore 0s outside footprint so edges don't droop!)
    ndsm_in = np.where(fp_mask, ndsm, np.nan)
    p = np.pad(ndsm_in, 1, mode="constant", constant_values=np.nan)
    stack = np.stack([
        p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
        p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
        p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
    ], axis=0)
    med = np.zeros_like(ndsm)
    fp_vals = stack[:, fp_mask]
    med[fp_mask] = np.nanmedian(fp_vals, axis=0)
    ndsm = np.where(fp_mask & np.isfinite(med), med, 0.0).astype(np.float32)

    # Use eroded interior when enough cells exist so overhanging perimeter trees don't bias stats
    core_mask = _erode_mask(fp_mask)
    stat_mask = core_mask if int(np.count_nonzero(core_mask & (ndsm >= 1.8))) >= 12 else fp_mask
    valid_h = ndsm[stat_mask & (ndsm >= 1.8)]
    if len(valid_h) < 6:
        raise ValueError("nDSM has insufficient elevation signal inside footprint.")

    h_p50 = float(np.percentile(valid_h, 50.0))
    h_p95 = float(np.percentile(valid_h, 95.0))
    h_std = float(np.std(valid_h))

    # --- Detect persistent architectural height tiers (>=3.2m steps) ---
    h_max = float(np.percentile(valid_h, 98.5))
    bins = np.arange(0.0, h_max + 2.0, 1.0)
    hist, edges = np.histogram(valid_h, bins=bins)
    if len(hist) >= 3:
        sh = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
    else:
        sh = hist.astype(np.float64)

    peaks: List[float] = []
    peak_order = np.argsort(-sh)
    min_peak_count = max(5.0, 0.04 * len(valid_h))
    # Tiny footprints (< 85 m2) should stay cleanly single-tier to prevent noisy micro-steps
    eff_max_tiers = 1 if footprint.area < 85.0 else (2 if footprint.area < 240.0 else max_tiers)
    for bi in peak_order:
        if sh[bi] < min_peak_count:
            break
        h_val = float(edges[bi] + 0.5)
        if h_val < 2.6:
            continue
        if all(abs(h_val - prev) >= 3.4 for prev in peaks):
            peaks.append(h_val)
        if len(peaks) >= eff_max_tiers:
            break
    if not peaks:
        peaks = [h_p50]
    peaks.sort()

    # Build nested architectural MassTiers + RoofPatches for each detected height tier
    tiers: List[MassTier] = []
    roofs: List[RoofPatch] = []
    prev_eave = 0.0
    prev_geom = footprint
    min_upper_area = max(18.0, 0.08 * footprint.area)

    for ti, tier_top in enumerate(peaks):
        if ti == 0:
            tier_polys = [footprint]
            tier_mask = fp_mask
        else:
            thresh = 0.5 * (peaks[ti - 1] + tier_top)
            tier_mask = fp_mask & (ndsm >= thresh)
            raw_polys = _mask_to_polygons(tier_mask, minx, minz, cell_m, prev_geom, min_area=min_upper_area)
            # Zero-sliver filter: every upper tier must have >= ~2.2m structural thickness!
            tier_polys = [
                tp for tp in raw_polys
                if tp.is_valid and not tp.is_empty and tp.area >= min_upper_area and tp.buffer(-1.1).area >= 4.0
            ]
            if not tier_polys:
                continue

        # Sample interior tier heights (eroded if large enough) + interior-only slope!
        eroded_tm = _erode_mask(tier_mask)
        sample_tm = eroded_tm if int(np.count_nonzero(eroded_tm & (ndsm >= prev_eave + 1.5))) >= 8 else tier_mask
        t_heights = ndsm[sample_tm & (ndsm >= prev_eave + 1.5)]
        if len(t_heights) < 4:
            continue

        # For tier 0 of a multi-tier building, use heights belonging to tier 0 (not the upper tower!)
        if ti == 0 and len(peaks) > 1:
            t0_cap = 0.5 * (peaks[0] + peaks[1])
            t0_only = t_heights[t_heights <= t0_cap + 0.5]
            if len(t0_only) >= 6:
                t_heights = t0_only

        upper_95 = float(np.percentile(t_heights, 95.0))
        h_p90_t = float(np.percentile(t_heights, 90.0))
        h_p25_t = float(np.percentile(t_heights, 25.0))
        h_p35_t = float(np.percentile(t_heights, 35.0))
        med_slope = _interior_slope_median(ndsm, tier_mask, cell_m)

        # Typical half-width of this tier to bound realistic roof rise (no wizard hats!)
        rep_axis, rep_hw = _poly_principal_axis(tier_polys[0])
        rep_len = max(rep_axis.length, 2.0)
        aspect = rep_len / max(rep_hw * 2.0, 1.0)
        max_sane_rise = min(7.2, max(1.4, 0.92 * rep_hw))

        is_flat = ((h_p90_t - h_p25_t) < 1.15 and med_slope < 0.16) or (upper_95 - prev_eave < 3.4)
        if not is_flat and med_slope >= 0.15:
            roof_rise = float(np.clip(upper_95 - h_p35_t, 1.2, max_sane_rise))
            # Never let wall height drop below 2.4m (or prev_eave + 2.5m) because of roof_rise!
            avail_for_roof = upper_95 - (prev_eave + 2.5)
            if avail_for_roof < 1.1:
                is_flat = True
            else:
                roof_rise = min(roof_rise, avail_for_roof)
                pitch_deg = float(np.clip(math.degrees(math.atan(med_slope)), 18.0, 46.0))
                if pitch_deg >= 38.0 and tier_top >= 16.0:
                    roof_shape = "mansard"
                elif prefer_gable and aspect >= 1.22:
                    roof_shape = "gabled"
                else:
                    roof_shape = "hipped"
        if is_flat or med_slope < 0.15:
            roof_rise = 0.45
            pitch_deg = 0.0
            roof_shape = "flat"

        eave_y = max(prev_eave + 2.5, upper_95 - roof_rise)
        if ti > 0 and eave_y - prev_eave < 2.4:
            continue
        levels = max(1, int(round((eave_y - prev_eave) / floor_h)))
        role = "podium" if ti == 0 else ("tower" if ti == len(peaks) - 1 and tier_top >= 16.0 else "wing")

        next_union_parts: List[Polygon] = []
        for pi, tp in enumerate(tier_polys):
            mid = f"lidar_t{ti}_{pi}"
            axis, hw = _poly_principal_axis(tp)
            tier_rise = min(roof_rise, max(1.2, 0.95 * hw)) if roof_shape != "flat" else 0.45
            tiers.append(MassTier(
                mass_id=mid,
                footprint=tp,
                min_y=prev_eave,
                max_y=eave_y,
                levels=levels,
                role=role,
                provenance=provenance,
            ))
            roofs.append(RoofPatch(
                owner=mid,
                support=tp,
                axis=axis,
                eave_y=eave_y,
                half_width=hw,
                pitch_deg=pitch_deg,
                cap_m=max(tier_rise, 0.45),
                shape=roof_shape,
                overhang_m=0.45 if roof_shape != "flat" else 0.0,
            ))
            next_union_parts.append(tp)

        prev_eave = eave_y
        if next_union_parts:
            prev_geom = unary_union(next_union_parts)

    if not tiers:
        raise ValueError("No valid architectural tiers survived nDSM distillation.")

    massing = MassingResult(
        tiers=tuple(tiers),
        roofs=tuple(roofs),
        wings=(),
        provenance=provenance,
        notes=f"Distilled from {source_format} (cov={coverage_frac:.0%}, p95={h_p95:.1f}m, {len(tiers)} tiers)",
    )
    return Distilled3DResult(
        massing=massing,
        wall_family=wall_family,
        roof_family=roof_family,
        wall_rgb=wall_rgb,
        roof_rgb=roof_rgb,
        ndsm=ndsm,
        ndsm_rgb=ndsm_rgb,
        points_used=points_used if points_used > 0 else raw_valid_cells,
        alignment_iou=alignment_iou,
        detected_tiers=len({t.min_y for t in tiers}),
        coverage_frac=coverage_frac,
        h_p50=h_p50,
        h_p95=h_p95,
        h_std=h_std,
    )


def validate_lidar_distillation(
    rec: object,
    distilled: Distilled3DResult,
    *,
    class6_frac: float = 0.0,
) -> Tuple[bool, str]:
    """Strict QA sanity guard preventing malformed / tree-occluded / partial-tile LiDAR buildings.

    Returns `(is_valid, reason)` where `reason == "ok"` when accepted.
    """
    area = float(getattr(rec, "footprint").area)
    kit = str(getattr(rec, "kit", ""))
    osm_h = float(getattr(rec, "wall_height_m", 0.0)) + float(getattr(rec, "roof_height_m", 0.0))
    osm_explicit = bool(getattr(rec, "tags", {}).get("height") or getattr(rec, "tags", {}).get("building:levels"))
    is_tall_type = kit in ("alpine_church", "grand_chateau") or getattr(rec, "kind", "") in ("church", "chapel", "tower", "cathedral")

    # 1. Coverage check: reject partial tile boundaries or unbuilt/demolished footprints
    if distilled.coverage_frac < 0.45:
        return False, f"low_coverage({distilled.coverage_frac:.2f})"

    # 2. Minimum real building height: reject flat pads / ruins / ground-only noise
    if distilled.h_p95 < 2.5 or distilled.h_p50 < 1.8:
        return False, f"too_low(p50={distilled.h_p50:.1f}m,p95={distilled.h_p95:.1f}m)"

    # 3. Footprint-area plausible height ceiling (catches 30m pines overhanging forest cabins!)
    if area < 50.0:
        max_plausible = 11.5
    elif area < 140.0:
        max_plausible = 17.5
    elif area < 400.0:
        max_plausible = 25.0
    else:
        max_plausible = 40.0
    if is_tall_type:
        max_plausible = max(max_plausible, 36.0)
    if osm_explicit:
        max_plausible = max(max_plausible, osm_h * 1.45)

    # ASPRS Class 6 pre-classified building returns are far more trustworthy than unclassified DSM!
    if class6_frac >= 0.70:
        max_plausible *= 1.15

    if distilled.h_p95 > max_plausible:
        return False, f"tree_spike_height(p95={distilled.h_p95:.1f}m>cap={max_plausible:.1f}m,area={area:.0f}m2)"

    # 4. Tree-canopy bimodal corruption check on unclassified DSM / non-Class-6 returns:
    #    A small/medium cabin half-covered by a tall pine shows extreme variance & p95-p50 jump.
    if class6_frac < 0.50 and area < 180.0 and not is_tall_type:
        if (distilled.h_p95 - distilled.h_p50) > 6.5:
            return False, f"tree_canopy_bimodal(p95-p50={distilled.h_p95-distilled.h_p50:.1f}m)"
        if distilled.h_p50 > 0.1 and distilled.h_std > 0.42 * distilled.h_p50 and distilled.h_std > 2.4:
            return False, f"tree_canopy_variance(std={distilled.h_std:.1f}m,p50={distilled.h_p50:.1f}m)"

    # 5. Geometry validity check on distilled tiers & roofs
    tiers = distilled.massing.tiers
    roofs = distilled.massing.roofs
    if not tiers or len(tiers) != len(roofs):
        return False, "invalid_tier_count"
    max_top = 0.0
    for t, r in zip(tiers, roofs):
        if not t.footprint.is_valid or t.footprint.is_empty or t.footprint.area < 4.0:
            return False, "invalid_tier_polygon"
        if t.max_y - t.min_y < 2.0:
            return False, f"degenerate_tier_height({t.max_y-t.min_y:.2f}m)"
        max_top = max(max_top, r.eave_y + r.cap_m)
    if max_top > 48.0:
        return False, f"excessive_total_height({max_top:.1f}m)"

    return True, "ok"


def distill_3d_to_massing(
    cloud: PointCloud3D,
    footprint: Polygon,
    cell_m: float = 1.0,
    floor_h: float = 3.2,
    max_tiers: int = 4,
    provenance: str = "3d_splat",
) -> Distilled3DResult:
    """Distill a 3D point cloud or Gaussian Splat into crisp `MassingResult` + real palette colors."""
    x, z, y, rgb = _filter_cloud(cloud)
    ax, az, ay, iou = _align_cloud_to_footprint(
        x, z, y, footprint,
        georeferenced=cloud.georeferenced,
        y_already_relative=cloud.y_already_relative,
    )

    # Clip strictly to footprint (with tiny 0.75m margin for eaves)
    in_fp = contains_xy(footprint.buffer(0.75), ax, az)
    ax, az, ay = ax[in_fp], az[in_fp], ay[in_fp]
    if rgb is not None:
        rgb = rgb[in_fp]

    minx, minz, maxx, maxz = footprint.bounds
    nx = max(4, int(math.ceil((maxx - minx) / cell_m)))
    nz = max(4, int(math.ceil((maxz - minz) / cell_m)))
    ndsm = np.zeros((nx, nz), dtype=np.float32)
    ndsm_rgb = np.zeros((nx, nz, 3), dtype=np.uint8)

    if len(ax) < 20:
        raise ValueError("Too few points inside footprint after filtering/alignment.")

    gx = np.clip(((ax - minx) / cell_m).astype(np.int32), 0, nx - 1)
    gz = np.clip(((az - minz) / cell_m).astype(np.int32), 0, nz - 1)

    flat = gx * nz + gz
    order = np.argsort(ay)
    ndsm.ravel()[flat[order]] = ay[order].astype(np.float32)
    if rgb is not None:
        ndsm_rgb.reshape(-1, 3)[flat[order]] = rgb[order]

    # Sample real wall & roof colors from point cloud / Gaussian splat RGB!
    wall_rgb: Optional[Tuple[int, int, int]] = None
    roof_rgb: Optional[Tuple[int, int, int]] = None
    wall_family: Optional[str] = None
    roof_family: Optional[str] = None

    if rgb is not None and len(rgb) > 0:
        local_top = ndsm[gx, gz]
        is_roof_pt = (ay >= local_top - 1.5) & (local_top >= 2.5)
        is_wall_pt = (ay >= 1.5) & (ay < local_top - 1.8)
        if np.count_nonzero(is_roof_pt) >= 12:
            med_r = np.median(rgb[is_roof_pt], axis=0)
            roof_rgb = (int(med_r[0]), int(med_r[1]), int(med_r[2]))
            roof_family = match_rgb_to_roof_family(roof_rgb)
        if np.count_nonzero(is_wall_pt) >= 12:
            med_w = np.median(rgb[is_wall_pt], axis=0)
            wall_rgb = (int(med_w[0]), int(med_w[1]), int(med_w[2]))
            wall_family = match_rgb_to_wall_family(wall_rgb)

    return distill_ndsm_to_massing(
        ndsm,
        footprint,
        minx=minx,
        minz=minz,
        cell_m=cell_m,
        ndsm_rgb=ndsm_rgb,
        floor_h=floor_h,
        max_tiers=max_tiers,
        source_format=cloud.source_format,
        provenance=provenance,
        points_used=len(ax),
        alignment_iou=iou,
        wall_rgb=wall_rgb,
        roof_rgb=roof_rgb,
        wall_family=wall_family,
        roof_family=roof_family,
    )


# ---------------------------------------------------------------------------
# Synthetic 3D Gaussian Splat Generator (for deterministic verification/demos)
# ---------------------------------------------------------------------------

def write_synthetic_gsplat_ply(
    out_path: Path,
    massing: MassingResult,
    wall_rgb: Tuple[int, int, int] = (214, 198, 174),
    roof_rgb: Tuple[int, int, int] = (74, 134, 118),
    add_floaters: int = 350,
    add_trees: int = 250,
    seed: int = 42,
) -> Path:
    """Write a realistic binary 3D Gaussian Splat `.ply` (`f_dc_0..2`, `opacity`, `scale_0..2`).

    Used to verify and showcase the end-to-end 3DGS -> denoised nDSM ->
    distilled pixel-art voxel architecture pipeline (including floater and
    vegetation rejection).
    """
    from .massing import evaluate_roof_patches

    rng = np.random.default_rng(seed)
    pts_x: List[np.ndarray] = []
    pts_y: List[np.ndarray] = []
    pts_z: List[np.ndarray] = []
    pts_rgb: List[np.ndarray] = []
    pts_op: List[np.ndarray] = []
    pts_sc: List[np.ndarray] = []

    # Sample roof & wall surfaces from true massing
    fp = massing.tiers[0].footprint
    minx, minz, maxx, maxz = fp.bounds
    step = 0.85
    xs = np.arange(minx, maxx, step)
    zs = np.arange(minz, maxz, step)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")

    roof_top, roof_eave, _ = evaluate_roof_patches(massing.roofs, gx, gz)
    max_tier_y = np.full(gx.shape, -np.inf, dtype=np.float32)
    for t in massing.tiers:
        m = contains_xy(t.footprint, gx, gz)
        max_tier_y = np.where(m & (t.max_y > max_tier_y), t.max_y, max_tier_y)

    # Top roof splats
    valid_top = np.isfinite(roof_top) & (roof_top >= max_tier_y - 0.5)
    rx = gx[valid_top] + rng.normal(0, 0.12, np.count_nonzero(valid_top))
    rz = gz[valid_top] + rng.normal(0, 0.12, np.count_nonzero(valid_top))
    ry = roof_top[valid_top] + rng.normal(0, 0.15, np.count_nonzero(valid_top))
    n_r = len(rx)
    r_col = np.clip(np.array(roof_rgb, dtype=np.float32) + rng.normal(0, 10, (n_r, 3)), 0, 255)
    pts_x.append(rx); pts_y.append(ry); pts_z.append(rz); pts_rgb.append(r_col)
    pts_op.append(rng.uniform(1.8, 3.5, n_r))       # logit opacity (~0.86..0.97)
    pts_sc.append(rng.uniform(-2.0, -0.8, n_r))     # log scale (~0.13..0.45m)

    # Exterior wall splats for each tier
    for t in massing.tiers:
        b = t.footprint.boundary
        n_edge = max(40, int(b.length / 1.2))
        ds = np.linspace(0, b.length, n_edge, endpoint=False)
        ex = np.array([b.interpolate(float(d)).x for d in ds])
        ez = np.array([b.interpolate(float(d)).y for d in ds])
        ys = np.arange(t.min_y + 0.6, t.max_y - 0.3, 1.4)
        for yv in ys:
            n_w = len(ex)
            pts_x.append(ex + rng.normal(0, 0.10, n_w))
            pts_y.append(np.full(n_w, yv) + rng.normal(0, 0.10, n_w))
            pts_z.append(ez + rng.normal(0, 0.10, n_w))
            w_col = np.clip(np.array(wall_rgb, dtype=np.float32) + rng.normal(0, 12, (n_w, 3)), 0, 255)
            pts_rgb.append(w_col)
            pts_op.append(rng.uniform(1.5, 3.2, n_w))
            pts_sc.append(rng.uniform(-2.0, -0.9, n_w))

    # Realistic 3DGS noise: low-opacity sky floaters + green trees near the building!
    if add_floaters > 0:
        pts_x.append(rng.uniform(minx - 5, maxx + 5, add_floaters))
        pts_y.append(rng.uniform(5, 45, add_floaters))
        pts_z.append(rng.uniform(minz - 5, maxz + 5, add_floaters))
        pts_rgb.append(rng.uniform(150, 240, (add_floaters, 3)))
        pts_op.append(rng.uniform(-2.5, -0.9, add_floaters))  # sigmoid < 0.29 -> filtered!
        pts_sc.append(rng.uniform(0.5, 1.8, add_floaters))

    if add_trees > 0:
        pts_x.append(rng.uniform(minx, maxx, add_trees))
        pts_y.append(rng.uniform(3, 16, add_trees))
        pts_z.append(rng.uniform(minz, maxz, add_trees))
        pts_rgb.append(np.stack([
            rng.uniform(30, 65, add_trees),
            rng.uniform(120, 165, add_trees),
            rng.uniform(25, 55, add_trees),
        ], axis=1))
        pts_op.append(rng.uniform(1.5, 3.0, add_trees))
        pts_sc.append(rng.uniform(-1.5, -0.5, add_trees))

    all_x = np.concatenate(pts_x).astype(np.float32)
    all_y = np.concatenate(pts_y).astype(np.float32)
    all_z = np.concatenate(pts_z).astype(np.float32)
    all_rgb = np.concatenate(pts_rgb).astype(np.float32) / 255.0
    all_dc = ((all_rgb - 0.5) / SH_C0).astype(np.float32)
    all_op = np.concatenate(pts_op).astype(np.float32)
    all_sc = np.concatenate(pts_sc).astype(np.float32)

    n = len(all_x)
    dt = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
    ])
    rec = np.empty(n, dtype=dt)
    rec["x"] = all_x
    rec["y"] = all_y
    rec["z"] = all_z
    rec["f_dc_0"] = all_dc[:, 0]
    rec["f_dc_1"] = all_dc[:, 1]
    rec["f_dc_2"] = all_dc[:, 2]
    rec["opacity"] = all_op
    rec["scale_0"] = all_sc
    rec["scale_1"] = all_sc
    rec["scale_2"] = all_sc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "end_header\n"
    ).encode("ascii")
    with out_path.open("wb") as f:
        f.write(header)
        rec.tofile(f)
    return out_path
