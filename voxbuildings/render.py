"""Stage 6: Jonas Hietala 9-Stage Isometric Pixel-Art Renderer & Contact Sheets.

Implements the exact 9-stage voxel-to-pixel-art shading pipeline from
Jonas Hietala's blog post directly on our `SemanticGrid`:
  1. Geometry silhouette
  2. Voxelization depth/slices
  3. Material ID map
  4. Crisp face normals (top / left / right)
  5. Directional key light + sky fill
  6. Voxel-ray cast shadows + crevice ambient occlusion
  7. Convex edge highlight & concave crease outline
  8. 6-step luminance ramp quantization
  9. Artist-curated palette shading + warm emissive window glow!

Also renders:
  - 9-stage pipeline visual breakdown strip
  - BEFORE (naive extruded prism) vs AFTER (multi-wing pixel-art voxel building)
    contact sheets so quality improvements are immediately verifiable!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from voxbuildings.palette import PALETTE_BY_INDEX
from voxbuildings.voxelize import SemanticGrid


# Build fast 256x3 sRGB + emissive lookup tables
_PAL_RGB = np.zeros((256, 3), dtype=np.float32)
_PAL_EMIT = np.zeros(256, dtype=np.float32)
for _idx, _entry in PALETTE_BY_INDEX.items():
    _PAL_RGB[_idx] = np.array(_entry.srgb, dtype=np.float32) / 255.0
    if _entry.matl_type == "_emit":
        _PAL_EMIT[_idx] = _entry.emit


def render_isometric_stages(
    grid: SemanticGrid,
    img_w: int = 520,
    img_h: int = 400,
    yaw_deg: float = 38.0,
    pitch_deg: float = 30.0,
    bg_rgb: Tuple[int, int, int] = (232, 236, 240),
) -> Dict[str, np.ndarray]:
    """Orthographic voxel DDA raymarcher producing all 9 Hietala shading stages!

    Pure NumPy vectorized DDA across all image pixels (~40–150 ms per frame).
    Returns dict mapping stage names -> uint8 RGB `(H, W, 3)` images.
    """
    vox = grid.voxels
    nz_pts = np.argwhere(vox > 0)
    if len(nz_pts) == 0:
        blank = np.full((img_h, img_w, 3), bg_rgb, dtype=np.uint8)
        return {"final": blank}

    mins = nz_pts.min(axis=0)
    maxs = nz_pts.max(axis=0) + 1
    sub = vox[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]
    sx, sy, sz = sub.shape

    # Camera orthonormal basis looking from (+cam_dir) toward building center
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    # Ray direction goes FROM camera TOWARD scene
    fwd = np.array([
        -math.cos(pitch) * math.cos(yaw),
        -math.sin(pitch),
        -math.cos(pitch) * math.sin(yaw),
    ], dtype=np.float32)
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    # Project all 8 bbox corners onto (right, up) to tightly fit the building in frame
    center = np.array([sx * 0.5, sy * 0.5, sz * 0.5], dtype=np.float32)
    corners = np.array([
        [cx, cy, cz]
        for cx in (0.0, float(sx))
        for cy in (0.0, float(sy))
        for cz in (0.0, float(sz))
    ], dtype=np.float32) - center[None, :]
    cu = corners @ right
    cv = corners @ up
    span_u = float(cu.max() - cu.min()) * 1.14
    span_v = float(cv.max() - cv.min()) * 1.16
    scale = max(span_u / max(img_w, 1), span_v / max(img_h, 1))

    # Pixel coordinates centered on projected bbox midpoint
    mid_u = 0.5 * float(cu.min() + cu.max())
    mid_v = 0.5 * float(cv.min() + cv.max())
    px = (np.arange(img_w, dtype=np.float32) - (img_w - 1) * 0.5) * scale + mid_u
    py = ((img_h - 1) * 0.5 - np.arange(img_h, dtype=np.float32)) * scale + mid_v
    pu, pv = np.meshgrid(px, py)  # (H, W)

    # Ray origins placed safely behind the bbox along -fwd
    diag = math.sqrt(sx * sx + sy * sy + sz * sz) + 4.0
    ox = center[0] + pu * right[0] + pv * up[0] - fwd[0] * diag
    oy = center[1] + pu * right[1] + pv * up[1] - fwd[1] * diag
    oz = center[2] + pu * right[2] + pv * up[2] - fwd[2] * diag

    # Ray-AABB intersection to jump straight to bbox entry!
    inv_d = np.where(np.abs(fwd) > 1e-6, 1.0 / np.where(np.abs(fwd) > 1e-6, fwd, 1.0), 1e9)
    t0x = (0.0 - ox) * inv_d[0]; t1x = (sx - ox) * inv_d[0]
    t0y = (0.0 - oy) * inv_d[1]; t1y = (sy - oy) * inv_d[1]
    t0z = (0.0 - oz) * inv_d[2]; t1z = (sz - oz) * inv_d[2]
    tmin = np.maximum.reduce([np.minimum(t0x, t1x), np.minimum(t0y, t1y), np.minimum(t0z, t1z)])
    tmax = np.minimum.reduce([np.maximum(t0x, t1x), np.maximum(t0y, t1y), np.maximum(t0z, t1z)])

    active_mask = (tmax > tmin) & (tmax > 0.0)
    ay, ax = np.nonzero(active_mask)
    n_act = len(ay)

    hit_mat = np.zeros((img_h, img_w), dtype=np.uint8)
    hit_face = np.zeros((img_h, img_w), dtype=np.int8)   # 1=X, 2=Y(top), 3=Z
    hit_pos = np.zeros((img_h, img_w, 3), dtype=np.int32)
    hit_depth = np.full((img_h, img_w), np.inf, dtype=np.float32)

    if n_act > 0:
        t_cur = np.maximum(tmin[ay, ax] + 1e-3, 0.0)
        t_end = tmax[ay, ax]
        rx0 = ox[ay, ax]; ry0 = oy[ay, ax]; rz0 = oz[ay, ax]

        # 3D Amanatides-Woo DDA only on active pixels
        px_c = rx0 + fwd[0] * t_cur
        py_c = ry0 + fwd[1] * t_cur
        pz_c = rz0 + fwd[2] * t_cur

        ix = np.clip(np.floor(px_c).astype(np.int32), 0, sx - 1)
        iy = np.clip(np.floor(py_c).astype(np.int32), 0, sy - 1)
        iz = np.clip(np.floor(pz_c).astype(np.int32), 0, sz - 1)

        step_x = 1 if fwd[0] >= 0 else -1
        step_y = 1 if fwd[1] >= 0 else -1
        step_z = 1 if fwd[2] >= 0 else -1

        dt_x = abs(float(inv_d[0])) if abs(fwd[0]) > 1e-6 else 1e9
        dt_y = abs(float(inv_d[1])) if abs(fwd[1]) > 1e-6 else 1e9
        dt_z = abs(float(inv_d[2])) if abs(fwd[2]) > 1e-6 else 1e9

        nx_b = ix + (1 if step_x > 0 else 0)
        ny_b = iy + (1 if step_y > 0 else 0)
        nz_b = iz + (1 if step_z > 0 else 0)

        tm_x = np.where(abs(fwd[0]) > 1e-6, (nx_b - rx0) * inv_d[0], 1e9)
        tm_y = np.where(abs(fwd[1]) > 1e-6, (ny_b - ry0) * inv_d[1], 1e9)
        tm_z = np.where(abs(fwd[2]) > 1e-6, (nz_b - rz0) * inv_d[2], 1e9)

        # Entry face normal
        last_face = np.full(n_act, 2, dtype=np.int8)
        ex_entry = np.minimum(t0x[ay, ax], t1x[ay, ax])
        ey_entry = np.minimum(t0y[ay, ax], t1y[ay, ax])
        ez_entry = np.minimum(t0z[ay, ax], t1z[ay, ax])
        last_face = np.where((ex_entry >= ey_entry) & (ex_entry >= ez_entry), 1, last_face)
        last_face = np.where((ez_entry >= ex_entry) & (ez_entry >= ey_entry), 3, last_face)

        alive = np.arange(n_act, dtype=np.int32)
        max_steps = sx + sy + sz + 4

        for _ in range(max_steps):
            if len(alive) == 0:
                break
            cix = ix[alive]; ciy = iy[alive]; ciz = iz[alive]
            in_b = (cix >= 0) & (cix < sx) & (ciy >= 0) & (ciy < sy) & (ciz >= 0) & (ciz < sz)
            alive = alive[in_b]
            if len(alive) == 0:
                break
            cix = ix[alive]; ciy = iy[alive]; ciz = iz[alive]
            vals = sub[cix, ciy, ciz]
            hits = vals > 0
            if np.any(hits):
                h_idx = alive[hits]
                hy = ay[h_idx]; hx = ax[h_idx]
                hit_mat[hy, hx] = vals[hits]
                hit_face[hy, hx] = last_face[h_idx]
                hit_pos[hy, hx, 0] = ix[h_idx]
                hit_pos[hy, hx, 1] = iy[h_idx]
                hit_pos[hy, hx, 2] = iz[h_idx]
                hit_depth[hy, hx] = t_cur[h_idx]
                alive = alive[~hits]
                if len(alive) == 0:
                    break

            # Advance DDA step along smallest tmax
            txa = tm_x[alive]; tya = tm_y[alive]; tza = tm_z[alive]
            mx_min = (txa <= tya) & (txa <= tza)
            my_min = (~mx_min) & (tya <= tza)
            mz_min = (~mx_min) & (~my_min)

            if np.any(mx_min):
                k = alive[mx_min]
                t_cur[k] = tm_x[k]
                ix[k] += step_x
                tm_x[k] += dt_x
                last_face[k] = 1
            if np.any(my_min):
                k = alive[my_min]
                t_cur[k] = tm_y[k]
                iy[k] += step_y
                tm_y[k] += dt_y
                last_face[k] = 2
            if np.any(mz_min):
                k = alive[mz_min]
                t_cur[k] = tm_z[k]
                iz[k] += step_z
                tm_z[k] += dt_z
                last_face[k] = 3

    hit = hit_mat > 0
    bg = np.array(bg_rgb, dtype=np.float32) / 255.0

    # --- Stage 1: Silhouette ---
    s1 = np.where(hit[:, :, None], np.array([0.24, 0.27, 0.32]), bg)

    # --- Stage 2: Depth / Voxelization ---
    if np.any(hit):
        d_vals = hit_depth[hit]
        d_lo, d_hi = float(np.percentile(d_vals, 2)), float(np.percentile(d_vals, 98))
        d_norm = np.clip(1.0 - (hit_depth - d_lo) / max(d_hi - d_lo, 1.0), 0.15, 0.95)
    else:
        d_norm = np.zeros((img_h, img_w), dtype=np.float32)
    s2 = np.where(hit[:, :, None], d_norm[:, :, None] * np.array([0.78, 0.84, 0.92]), bg)

    # --- Stage 3: Flat Material ID Color ---
    albedo = _PAL_RGB[hit_mat]
    s3 = np.where(hit[:, :, None], albedo, bg)

    # --- Stage 4: Crisp Surface Normals ---
    nx_sign = -step_x
    ny_sign = -step_y
    nz_sign = -step_z
    normals = np.zeros((img_h, img_w, 3), dtype=np.float32)
    normals[hit_face == 1] = np.array([nx_sign, 0.0, 0.0], dtype=np.float32)
    normals[hit_face == 2] = np.array([0.0, ny_sign, 0.0], dtype=np.float32)
    normals[hit_face == 3] = np.array([0.0, 0.0, nz_sign], dtype=np.float32)
    s4 = np.where(hit[:, :, None], normals * 0.45 + 0.52, bg)

    # --- Stage 5: Directional Key Sun + Sky Fill ---
    sun = np.array([0.52, 0.78, 0.35], dtype=np.float32)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(np.sum(normals * sun[None, None, :], axis=2), 0.0, 1.0)
    direct = 0.34 + 0.66 * ndotl
    s5 = np.where(hit[:, :, None], direct[:, :, None], bg)

    # --- Stage 6: Voxel-Ray Cast Shadows + Crevice Ambient Occlusion ---
    shadow = np.ones((img_h, img_w), dtype=np.float32)
    hy, hx = np.nonzero(hit)
    if len(hy) > 0:
        sp = hit_pos[hy, hx].astype(np.float32) + 0.5 + normals[hy, hx] * 0.65
        occ = np.zeros(len(hy), dtype=bool)
        # March 36 voxel steps along sun ray (clean crisp pixel-art cast shadows!)
        max_sh = min(48, int(max(sx, sy, sz) * 0.6))
        for st in range(1, max_sh):
            q = sp + sun[None, :] * (st * 1.15)
            qx = np.floor(q[:, 0]).astype(np.int32)
            qy = np.floor(q[:, 1]).astype(np.int32)
            qz = np.floor(q[:, 2]).astype(np.int32)
            inb = (qx >= 0) & (qx < sx) & (qy >= 0) & (qy < sy) & (qz >= 0) & (qz < sz)
            if not np.any(inb):
                break
            idx_in = np.flatnonzero(inb & (~occ))
            if len(idx_in) == 0:
                break
            blocked = sub[qx[idx_in], qy[idx_in], qz[idx_in]] > 0
            occ[idx_in[blocked]] = True
        shadow[hy, hx] = np.where(occ, 0.52, 1.0)

        # Fast 6-neighbor crevice AO on hit voxels (pad by 2 so normal offset + neighbor stay in bounds)
        p_sub = np.pad(sub > 0, 2, mode="constant", constant_values=False)
        px0 = hit_pos[hy, hx, 0] + 2
        py0 = hit_pos[hy, hx, 1] + 2
        pz0 = hit_pos[hy, hx, 2] + 2
        # Sample neighbors slightly outside the surface normal for concave corners
        oxn = np.round(normals[hy, hx, 0]).astype(np.int32)
        oyn = np.round(normals[hy, hx, 1]).astype(np.int32)
        ozn = np.round(normals[hy, hx, 2]).astype(np.int32)
        cx0 = px0 + oxn; cy0 = py0 + oyn; cz0 = pz0 + ozn
        nbr_count = (
            p_sub[cx0 - 1, cy0, cz0].astype(np.int32)
            + p_sub[cx0 + 1, cy0, cz0].astype(np.int32)
            + p_sub[cx0, cy0 - 1, cz0].astype(np.int32)
            + p_sub[cx0, cy0 + 1, cz0].astype(np.int32)
            + p_sub[cx0, cy0, cz0 - 1].astype(np.int32)
            + p_sub[cx0, cy0, cz0 + 1].astype(np.int32)
        )
        ao = np.clip(1.0 - 0.10 * np.maximum(0, nbr_count - 1), 0.68, 1.0)
        shadow[hy, hx] *= ao

    lit = np.clip(0.32 + 0.68 * ndotl * shadow, 0.18, 1.05)
    s6 = np.where(hit[:, :, None], lit[:, :, None], bg)

    # --- Stage 7: Jonas Hietala Edge Detection (Convex Highlight + Concave Crease + Silhouette) ---
    d_pad = np.pad(np.where(hit, hit_depth, 1e6), 1, mode="edge")
    f_pad = np.pad(hit_face, 1, mode="constant", constant_values=0)
    d_up = d_pad[:-2, 1:-1] - hit_depth
    d_lt = d_pad[1:-1, :-2] - hit_depth
    face_diff = (f_pad[:-2, 1:-1] != hit_face) | (f_pad[1:-1, :-2] != hit_face)
    convex_edge = hit & ((d_up > 1.8) | (d_lt > 1.8) | (face_diff & (hit_face == 2)))
    concave_crease = hit & ((d_up < -1.8) | (d_lt < -1.8))

    # Crisp 1-pixel exterior dark outline around silhouette
    h_pad = np.pad(hit, 1, mode="constant", constant_values=False)
    outline = (~hit) & (h_pad[:-2, 1:-1] | h_pad[2:, 1:-1] | h_pad[1:-1, :-2] | h_pad[1:-1, 2:])

    edge_mod = np.zeros((img_h, img_w), dtype=np.float32)
    edge_mod = np.where(convex_edge, 0.13, edge_mod)
    edge_mod = np.where(concave_crease, -0.16, edge_mod)
    s7 = np.where(hit[:, :, None], np.clip(0.5 + edge_mod * 2.5, 0.0, 1.0)[:, :, None], bg)

    # --- Stage 8: 6-Step Pixel-Art Luminance Ramp Quantization ---
    lum_raw = np.clip(lit + edge_mod, 0.16, 1.12)
    # 6 crisp stepped tonal bands (classic pixel-art ramp!)
    lum_q = np.floor(lum_raw * 6.0) / 6.0 + (0.5 / 6.0)
    lum_q = np.clip(lum_q, 0.22, 1.08)
    s8 = np.where(hit[:, :, None], lum_q[:, :, None], bg)

    # --- Stage 9: Final Hue-Shifted Artist Palette Shading + Warm Emissive Windows ---
    # Warm sunlit highlights (+yellow/cream) and cool shadows (+indigo/blue) like hand-painted pixel art!
    warm_tint = np.array([1.05, 1.02, 0.94], dtype=np.float32)[None, None, :]
    cool_tint = np.array([0.84, 0.90, 1.08], dtype=np.float32)[None, None, :]
    t_warm = np.clip((lum_q - 0.35) / 0.65, 0.0, 1.0)[:, :, None]
    tint = cool_tint * (1.0 - t_warm) + warm_tint * t_warm

    emit_w = _PAL_EMIT[hit_mat][:, :, None]
    shaded = np.clip(albedo * lum_q[:, :, None] * tint, 0.0, 1.0)
    shaded = np.clip(shaded * (1.0 - emit_w * 0.65) + albedo * (1.18 * emit_w), 0.0, 1.0)

    final = np.where(hit[:, :, None], shaded, bg)
    # Apply subtle charcoal silhouette outline
    outline_col = np.array([0.16, 0.18, 0.22], dtype=np.float32)
    final = np.where(outline[:, :, None], outline_col, final)

    def to_u8(arr: np.ndarray) -> np.ndarray:
        return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)

    return {
        "1_silhouette": to_u8(s1),
        "2_voxel_depth": to_u8(s2),
        "3_material_id": to_u8(s3),
        "4_normals": to_u8(s4),
        "5_direct_light": to_u8(s5),
        "6_shadow_ao": to_u8(s6),
        "7_edges": to_u8(s7),
        "8_6step_ramp": to_u8(s8),
        "9_final": to_u8(final),
    }


def _draw_banner(img: Image.Image, title: str, subtitle: str = "", bar_h: int = 44) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + bar_h), (28, 32, 40))
    out.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(out)
    draw.text((12, 6), title, fill=(244, 240, 232))
    if subtitle:
        draw.text((12, 23), subtitle, fill=(176, 188, 204))
    return out


def render_nine_stage_sheet(grid: SemanticGrid, out_path: Path, yaw_deg: float = 38.0) -> Path:
    """Render Jonas Hietala's 9-stage pixel-art breakdown as a 3×3 labeled contact sheet."""
    stages = render_isometric_stages(grid, img_w=340, img_h=260, yaw_deg=yaw_deg)
    order = [
        ("1_silhouette", "1. Silhouette"),
        ("2_voxel_depth", "2. Voxelization"),
        ("3_material_id", "3. Material ID"),
        ("4_normals", "4. Surface Normals"),
        ("5_direct_light", "5. Directional Light"),
        ("6_shadow_ao", "6. Ray Shadow + AO"),
        ("7_edges", "7. Convex/Concave Edges"),
        ("8_6step_ramp", "8. 6-Step Quantization"),
        ("9_final", "9. Final Pixel-Art Voxel"),
    ]
    cw, ch = 340, 286
    canvas = Image.new("RGB", (cw * 3 + 24, ch * 3 + 64), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 14), f"9-Stage Pixel-Art Voxel Pipeline - {grid.name or grid.building_id} ({grid.site_name})", fill=(244, 240, 232))
    draw.text((14, 34), f"Provenance: {grid.provenance} | Pitch: {grid.voxel_size:.2f}m | Grid: {grid.voxels.shape}", fill=(166, 182, 200))

    for i, (key, label) in enumerate(order):
        r, c = divmod(i, 3)
        tile = Image.fromarray(stages[key])
        x0 = 8 + c * (cw + 4)
        y0 = 56 + r * (ch + 2)
        canvas.paste(tile, (x0, y0 + 22))
        draw.text((x0 + 6, y0 + 4), label, fill=(224, 230, 238))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_before_after_sheet(
    pairs: Sequence[Tuple[SemanticGrid, SemanticGrid, str]],
    out_path: Path,
    title: str = "VoxBuildings - BEFORE (Flat Extrude & Cap) vs AFTER (Multi-Wing Pixel-Art Voxels)",
    yaw_deg: float = 38.0,
    subtitle: str = "Left: Legacy flat 2D footprint extrusion | Center: New multi-wing pixel-art (Front) | Right: New multi-wing (Opposite angle)",
) -> Path:
    """Render side-by-side BEFORE vs AFTER isometric views (plus rear-angle AFTER view)."""
    w, h = 420, 310
    row_h = h + 38
    canvas = Image.new("RGB", (w * 3 + 28, len(pairs) * row_h + 58), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 14), title, fill=(248, 242, 232))
    draw.text((14, 34), subtitle, fill=(168, 184, 204))

    for row_idx, (before_g, after_g, label) in enumerate(pairs):
        y0 = 54 + row_idx * row_h
        img_before = Image.fromarray(render_isometric_stages(before_g, img_w=w, img_h=h, yaw_deg=yaw_deg)["9_final"])
        img_after1 = Image.fromarray(render_isometric_stages(after_g, img_w=w, img_h=h, yaw_deg=yaw_deg)["9_final"])
        img_after2 = Image.fromarray(render_isometric_stages(after_g, img_w=w, img_h=h, yaw_deg=yaw_deg + 145.0)["9_final"])

        draw.text((12, y0 + 4), label, fill=(238, 234, 224))
        canvas.paste(img_before, (8, y0 + 24))
        canvas.paste(img_after1, (14 + w, y0 + 24))
        canvas.paste(img_after2, (20 + w * 2, y0 + 24))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_lod_sheet(
    rows: Sequence[Tuple[Sequence[SemanticGrid], str]],
    out_path: Path,
    title: str = "VoxBuildings - Multi-Resolution LOD Comparison (Same World Size, Larger Voxels)",
    yaw_deg: float = 38.0,
) -> Path:
    """Render side-by-side LOD0 / LOD1 / LOD2 ... isometric panels with voxel-count reductions."""
    if not rows:
        return out_path
    max_cols = max(len(grids) for grids, _ in rows)
    w, h = 380, 290
    row_h = h + 56
    canvas = Image.new("RGB", (w * max_cols + 16 + 6 * max_cols, len(rows) * row_h + 58), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 14), title, fill=(248, 242, 232))
    draw.text(
        (14, 34),
        "Each column doubles voxel pitch (VoxScene::voxel_scale) while preserving exact real-world dimensions and silhouette",
        fill=(168, 184, 204),
    )

    for r_idx, (grids, label) in enumerate(rows):
        y0 = 54 + r_idx * row_h
        draw.text((12, y0 + 4), label, fill=(238, 234, 224))
        base_solids = max(1, int(np.count_nonzero(grids[0].voxels > 0)))
        for c_idx, g in enumerate(grids):
            x0 = 8 + c_idx * (w + 6)
            img = Image.fromarray(render_isometric_stages(g, img_w=w, img_h=h, yaw_deg=yaw_deg)["9_final"])
            solids = int(np.count_nonzero(g.voxels > 0))
            pts = np.argwhere(g.voxels > 0)
            if len(pts):
                dims = pts.max(axis=0) - pts.min(axis=0) + 1
                ws = dims * g.voxel_size
                size_txt = f"{ws[0]:.1f}x{ws[1]:.1f}x{ws[2]:.1f}m"
            else:
                size_txt = "0m"
            red = base_solids / float(max(1, solids))
            red_txt = "1.0x (full)" if c_idx == 0 else f"{red:.1f}x fewer"
            sub = f"LOD{g.lod_level} | {g.voxel_size:.2f}m | {solids:,} vox ({red_txt}) | {size_txt}"
            draw.text((x0 + 4, y0 + 22), sub, fill=(154, 214, 198) if c_idx > 0 else (238, 210, 152))
            canvas.paste(img, (x0, y0 + 40))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
