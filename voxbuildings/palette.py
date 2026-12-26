"""Semantic material roles, artist-curated MagicaVoxel pixel-art palette,
and exact VoxWorld MaterialId (0..68) mapping.

CRITICAL ENGINE INVARIANT (verified in voxworld/core/io/vox_loader.hpp::is_water_material):
  VoxWorld classifies a .vox palette entry as WATER if:
    type in {Glass, Blend} AND (alpha < 0.92 OR (albedo_linear.z >= albedo_linear.x * 1.15 && albedo_linear.z >= 0.06))
  Therefore ALL architectural window glass entries in our .vox palette use either:
    - neutral/warm dark _diffuse or _metal with low roughness, OR
    - neutral charcoal _glass with _alpha=0.04 (loader alpha = 1.0 - 0.04 = 0.96 >= 0.92)
      and non-bluish linear albedo so zero window voxels are ever misclassified as water!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum


class Role(IntEnum):
    AIR = 0
    PLINTH = 1
    WALL = 2
    WALL_UPPER = 3
    WALL_ACCENT = 4
    TRIM = 5
    CORNICE = 6
    ROOF = 7
    ROOF_RIDGE = 8
    ROOF_EAVE = 9
    WINDOW_FRAME = 10
    WINDOW_GLASS = 11
    WINDOW_INTERIOR = 12
    WINDOW_LIT = 13
    SHUTTER = 14
    DOOR = 15
    BALCONY = 16
    CHIMNEY = 17
    ROOF_EQUIP = 18
    AWNING = 19
    GREENERY = 20
    LANTERN = 21
    SOLAR = 22
    METAL_TRIM = 23


# Exact MaterialId values from voxworld/core/world/materials.hpp (0..69).
class VoxMat(IntEnum):
    AIR = 0
    BASALT = 2
    BEDROCK = 4
    ICE = 7
    WILDFLOWER = 9
    SANDSTONE = 10
    CANYON_SHALE = 11
    PINE_FOLIAGE = 13
    WOOD_BARK = 15
    BIRCH_BARK = 22
    OAK_FOLIAGE = 24
    DEAD_WOOD_BARK = 28
    MOSSY_FOLIAGE = 29
    MASONRY = 30
    MASONRY_LIGHT = 31
    MASONRY_DARK = 32
    LIMEWASH = 33
    TIMBER = 34
    CLAY_ROOF = 35
    SLATE_ROOF = 36
    THATCH_ROOF = 37
    BUFF_RENDER = 38
    OCHRE_RENDER = 39
    WEATHERED_CLAY_ROOF = 40
    PAINTED_TIMBER_RED = 41
    PAINTED_TIMBER_BLUE = 42
    PAINTED_TIMBER_GREEN = 43
    TORCH_FLAME = 44
    WARM_LANTERN = 45
    ASPHALT = 59
    GRAVEL_TRAIL = 61
    GRANITE = 62
    LIMESTONE = 63
    VOLCANIC_TUFF = 64
    GLACIAL_ICE = 65
    WEATHERED_IRON = 67
    COPPER_PATINA = 68
    WINDOW_GLASS = 69


MAX_VOXWORLD_MATERIAL_ID = 69

# Strict set of VoxWorld architectural MaterialIds permitted inside VOXBLD06 (.bld) files.
# Staying inside this set ensures proper architectural masonry/plaster/roof/glass shaders,
# smooth wall/roof normals, no DEM far-albedo blending, and no false tree snow/puddle flags.
ALLOWED_BLD_MATERIAL_IDS: frozenset[int] = frozenset({*range(30, 44), 45, 67, 68, 69})


@dataclass(frozen=True)
class PaletteEntry:
    index: int                     # 1..255 MagicaVoxel palette index
    name: str
    srgb: tuple[int, int, int]     # 0..255 artist pixel-art color
    matl_type: str                 # "_diffuse", "_metal", "_emit", "_glass"
    rough: float = 0.85
    metal: float = 0.0
    emit: float = 0.0
    flux: float = 0.0
    alpha: float = 0.0             # MagicaVoxel _alpha = transparency (0 = opaque)
    voxworld_id: int = int(VoxMat.MASONRY)


# Artist-curated architectural pixel-art material ramps (3-4 cohesive shades per family,
# designed for cluster readability, inspired by Jonas Hietala & Saint11).
PALETTE_ENTRIES: tuple[PaletteEntry, ...] = (
    # 1..4: Granite & Dark Stone Plinth
    PaletteEntry(1, "plinth_dark", (64, 63, 66), "_diffuse", 0.90, voxworld_id=VoxMat.MASONRY_DARK),
    PaletteEntry(2, "plinth_mid", (88, 86, 84), "_diffuse", 0.90, voxworld_id=VoxMat.MASONRY),
    PaletteEntry(3, "plinth_warm", (108, 102, 95), "_diffuse", 0.90, voxworld_id=VoxMat.MASONRY),
    PaletteEntry(4, "plinth_light", (134, 128, 118), "_diffuse", 0.88, voxworld_id=VoxMat.MASONRY_LIGHT),

    # 5..8: Warm Ashlar Stone / Masonry
    PaletteEntry(5, "stone_shadow", (118, 108, 96), "_diffuse", 0.90, voxworld_id=VoxMat.MASONRY_DARK),
    PaletteEntry(6, "stone_base", (148, 138, 124), "_diffuse", 0.88, voxworld_id=VoxMat.MASONRY),
    PaletteEntry(7, "stone_warm", (170, 158, 140), "_diffuse", 0.88, voxworld_id=VoxMat.MASONRY_LIGHT),
    PaletteEntry(8, "stone_trim", (198, 188, 168), "_diffuse", 0.86, voxworld_id=VoxMat.MASONRY_LIGHT),

    # 9..12: Alpine Limewash / Cream Plaster
    PaletteEntry(9, "lime_shadow", (196, 186, 166), "_diffuse", 0.92, voxworld_id=VoxMat.BUFF_RENDER),
    PaletteEntry(10, "lime_base", (226, 218, 198), "_diffuse", 0.92, voxworld_id=VoxMat.LIMEWASH),
    PaletteEntry(11, "lime_bright", (240, 234, 218), "_diffuse", 0.92, voxworld_id=VoxMat.LIMEWASH),
    PaletteEntry(12, "lime_trim", (246, 242, 232), "_diffuse", 0.90, voxworld_id=VoxMat.LIMEWASH),

    # 13..16: Buff / Sandstone / Chateau Render
    PaletteEntry(13, "buff_dark", (164, 136, 102), "_diffuse", 0.92, voxworld_id=VoxMat.BUFF_RENDER),
    PaletteEntry(14, "buff_base", (196, 168, 130), "_diffuse", 0.92, voxworld_id=VoxMat.BUFF_RENDER),
    PaletteEntry(15, "buff_light", (216, 190, 152), "_diffuse", 0.92, voxworld_id=VoxMat.BUFF_RENDER),
    PaletteEntry(16, "buff_weathered", (180, 154, 118), "_diffuse", 0.92, voxworld_id=VoxMat.MASONRY_LIGHT),

    # 17..20: Ochre / Terracotta / Southwest Adobe
    PaletteEntry(17, "ochre_dark", (152, 96, 54), "_diffuse", 0.92, voxworld_id=VoxMat.OCHRE_RENDER),
    PaletteEntry(18, "ochre_base", (186, 126, 72), "_diffuse", 0.92, voxworld_id=VoxMat.OCHRE_RENDER),
    PaletteEntry(19, "ochre_light", (210, 154, 96), "_diffuse", 0.92, voxworld_id=VoxMat.OCHRE_RENDER),
    PaletteEntry(20, "brick_red", (156, 78, 58), "_diffuse", 0.90, voxworld_id=VoxMat.PAINTED_TIMBER_RED),

    # 21..25: Dark & Weathered Timber (Swiss chalets, Parkitecture lodges, barns)
    PaletteEntry(21, "timber_deep", (66, 42, 26), "_diffuse", 0.88, voxworld_id=VoxMat.TIMBER),
    PaletteEntry(22, "timber_base", (92, 58, 34), "_diffuse", 0.88, voxworld_id=VoxMat.TIMBER),
    PaletteEntry(23, "timber_warm", (118, 76, 44), "_diffuse", 0.88, voxworld_id=VoxMat.TIMBER),
    PaletteEntry(24, "timber_aged", (128, 112, 94), "_diffuse", 0.90, voxworld_id=VoxMat.TIMBER),
    PaletteEntry(25, "timber_pale", (174, 146, 108), "_diffuse", 0.88, voxworld_id=VoxMat.TIMBER),

    # 26..31: Painted Timber & Shutters / Awnings / Doors
    PaletteEntry(26, "paint_red_dark", (122, 42, 34), "_diffuse", 0.86, voxworld_id=VoxMat.PAINTED_TIMBER_RED),
    PaletteEntry(27, "paint_red", (162, 58, 44), "_diffuse", 0.86, voxworld_id=VoxMat.PAINTED_TIMBER_RED),
    PaletteEntry(28, "paint_blue_dark", (44, 72, 104), "_diffuse", 0.86, voxworld_id=VoxMat.PAINTED_TIMBER_BLUE),
    PaletteEntry(29, "paint_blue", (68, 106, 146), "_diffuse", 0.86, voxworld_id=VoxMat.PAINTED_TIMBER_BLUE),
    PaletteEntry(30, "paint_green_dark", (44, 84, 56), "_diffuse", 0.86, voxworld_id=VoxMat.PAINTED_TIMBER_GREEN),
    PaletteEntry(31, "paint_green", (66, 116, 76), "_diffuse", 0.86, voxworld_id=VoxMat.PAINTED_TIMBER_GREEN),

    # 32..35: Slate Roof Ramp
    PaletteEntry(32, "slate_dark", (54, 64, 76), "_diffuse", 0.82, voxworld_id=VoxMat.SLATE_ROOF),
    PaletteEntry(33, "slate_base", (72, 86, 102), "_diffuse", 0.82, voxworld_id=VoxMat.SLATE_ROOF),
    PaletteEntry(34, "slate_light", (94, 108, 124), "_diffuse", 0.82, voxworld_id=VoxMat.SLATE_ROOF),
    PaletteEntry(35, "slate_ridge", (116, 126, 138), "_diffuse", 0.80, voxworld_id=VoxMat.MASONRY),

    # 36..39: Clay & Terracotta Roof Ramp
    PaletteEntry(36, "clay_dark", (128, 56, 38), "_diffuse", 0.85, voxworld_id=VoxMat.WEATHERED_CLAY_ROOF),
    PaletteEntry(37, "clay_base", (166, 74, 48), "_diffuse", 0.82, voxworld_id=VoxMat.CLAY_ROOF),
    PaletteEntry(38, "clay_bright", (192, 92, 58), "_diffuse", 0.82, voxworld_id=VoxMat.CLAY_ROOF),
    PaletteEntry(39, "clay_ridge", (204, 116, 76), "_diffuse", 0.82, voxworld_id=VoxMat.CLAY_ROOF),

    # 40..42: Cedar Shake / Thatch Roof Ramp
    PaletteEntry(40, "shake_dark", (114, 84, 52), "_diffuse", 0.92, voxworld_id=VoxMat.THATCH_ROOF),
    PaletteEntry(41, "shake_base", (146, 112, 68), "_diffuse", 0.92, voxworld_id=VoxMat.THATCH_ROOF),
    PaletteEntry(42, "shake_light", (174, 138, 86), "_diffuse", 0.92, voxworld_id=VoxMat.THATCH_ROOF),

    # 43..45: Verdigris Copper Patina Roof (Chateau Lake Louise, Alpine Churches!)
    PaletteEntry(43, "copper_dark", (68, 118, 102), "_metal", 0.52, metal=0.55, voxworld_id=VoxMat.COPPER_PATINA),
    PaletteEntry(44, "copper_base", (92, 152, 132), "_metal", 0.48, metal=0.60, voxworld_id=VoxMat.COPPER_PATINA),
    PaletteEntry(45, "copper_bright", (122, 180, 158), "_metal", 0.45, metal=0.62, voxworld_id=VoxMat.COPPER_PATINA),

    # 46..49: Weathered Iron / Galvanized Zinc / HVAC Metal
    PaletteEntry(46, "iron_dark", (86, 80, 76), "_metal", 0.55, metal=0.70, voxworld_id=VoxMat.WEATHERED_IRON),
    PaletteEntry(47, "iron_base", (122, 114, 108), "_metal", 0.50, metal=0.72, voxworld_id=VoxMat.WEATHERED_IRON),
    PaletteEntry(48, "iron_light", (158, 154, 150), "_metal", 0.46, metal=0.75, voxworld_id=VoxMat.WEATHERED_IRON),
    PaletteEntry(49, "tar_roof", (66, 68, 72), "_diffuse", 0.86, voxworld_id=VoxMat.SLATE_ROOF),

    # 50..56: Windows, Dark Interior, Specular Glaze (WATER-SAFE!), & Warm Emissive Lights
    # Note: Window glass uses _metal (low roughness, subtle reflection) or neutral _diffuse
    # so VoxScene::is_water_material() NEVER classifies window panes as water!
    # For VOXBLD06 (.bld), dark panes map to MaterialId::WindowGlass (69), and WarmLantern (45)
    # is restricted strictly to recessed window panes (53); outer door lanterns (54) remap to MasonryDark.
    PaletteEntry(50, "win_interior", (30, 34, 40), "_diffuse", 0.92, voxworld_id=VoxMat.MASONRY_DARK),
    PaletteEntry(51, "win_glass_dark", (58, 68, 78), "_metal", 0.16, metal=0.35, voxworld_id=VoxMat.WINDOW_GLASS),
    PaletteEntry(52, "win_glass_sky", (112, 128, 140), "_metal", 0.14, metal=0.45, voxworld_id=VoxMat.WINDOW_GLASS),
    PaletteEntry(53, "win_glass_warm", (222, 184, 112), "_emit", 0.30, emit=0.35, flux=1.0, voxworld_id=VoxMat.WARM_LANTERN),
    PaletteEntry(54, "warm_lantern", (255, 206, 118), "_emit", 0.22, emit=0.70, flux=1.5, voxworld_id=VoxMat.MASONRY_DARK),
    PaletteEntry(55, "win_frame_white", (232, 228, 218), "_diffuse", 0.86, voxworld_id=VoxMat.MASONRY_LIGHT),
    PaletteEntry(56, "win_frame_dark", (58, 44, 34), "_diffuse", 0.86, voxworld_id=VoxMat.TIMBER),

    # 57..62: Greenery, Flower Boxes, Chimney Brick, Solar Panels, Tropical Accents
    PaletteEntry(57, "foliage_dark", (44, 82, 42), "_diffuse", 0.82, voxworld_id=VoxMat.PAINTED_TIMBER_GREEN),
    PaletteEntry(58, "foliage_bright", (76, 122, 56), "_diffuse", 0.80, voxworld_id=VoxMat.PAINTED_TIMBER_GREEN),
    PaletteEntry(59, "flower_red", (196, 68, 64), "_diffuse", 0.82, voxworld_id=VoxMat.PAINTED_TIMBER_RED),
    PaletteEntry(60, "solar_cell", (42, 52, 74), "_metal", 0.18, metal=0.55, voxworld_id=VoxMat.WINDOW_GLASS),
    PaletteEntry(61, "chimney_brick", (134, 72, 54), "_diffuse", 0.90, voxworld_id=VoxMat.WEATHERED_CLAY_ROOF),
    PaletteEntry(62, "tropical_pastel", (166, 206, 200), "_diffuse", 0.90, voxworld_id=VoxMat.LIMEWASH),
    PaletteEntry(63, "tropical_coral", (222, 162, 136), "_diffuse", 0.90, voxworld_id=VoxMat.BUFF_RENDER),
    PaletteEntry(64, "gravel_roof", (132, 128, 120), "_diffuse", 0.92, voxworld_id=VoxMat.MASONRY),
)

PALETTE_BY_NAME: dict[str, PaletteEntry] = {e.name: e for e in PALETTE_ENTRIES}
PALETTE_BY_INDEX: dict[int, PaletteEntry] = {e.index: e for e in PALETTE_ENTRIES}

# Map material family names -> (dark, base, light, accent) palette indices.
MATERIAL_FAMILIES: dict[str, tuple[int, int, int, int]] = {
    "plinth_stone": (1, 2, 3, 4),
    "ashlar_stone": (5, 6, 7, 8),
    "limewash": (9, 10, 11, 12),
    "buff_render": (13, 14, 15, 16),
    "ochre_render": (17, 18, 19, 15),
    "red_brick": (17, 20, 61, 8),
    "dark_timber": (21, 22, 23, 24),
    "weathered_timber": (22, 24, 25, 21),
    "painted_red": (26, 27, 26, 55),
    "painted_blue": (28, 29, 28, 55),
    "painted_green": (30, 31, 30, 55),
    "tropical_pastel": (10, 62, 11, 55),
    "tropical_coral": (14, 63, 15, 55),
    # Roof families
    "slate": (32, 33, 34, 35),
    "clay": (36, 37, 38, 39),
    "weathered_clay": (36, 36, 37, 39),
    "cedar_shake": (40, 41, 42, 22),
    "copper_patina": (43, 44, 45, 43),
    "weathered_iron": (46, 47, 48, 46),
    "flat_tar": (49, 49, 64, 8),
    "flat_gravel": (64, 64, 4, 8),
    "flat_adobe": (13, 14, 15, 17),
}


def srgb_to_linear(c: float) -> float:
    s = c / 255.0
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def rgb_to_oklab(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert linear RGB [0..1] to perceptual OKLab for color-family matching."""
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = math.copysign(abs(l) ** (1.0 / 3.0), l)
    m_ = math.copysign(abs(m) ** (1.0 / 3.0), m)
    s_ = math.copysign(abs(s) ** (1.0 / 3.0), s)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


CSS_COLOR_NAMES: dict[str, tuple[int, int, int]] = {
    "white": (240, 236, 226),
    "ivory": (242, 236, 218),
    "cream": (236, 224, 198),
    "beige": (214, 198, 168),
    "tan": (198, 172, 136),
    "sand": (204, 182, 146),
    "yellow": (214, 182, 108),
    "ochre": (188, 130, 74),
    "orange": (196, 114, 62),
    "red": (162, 64, 48),
    "maroon": (122, 48, 40),
    "brown": (112, 72, 44),
    "darkbrown": (76, 48, 30),
    "grey": (132, 132, 130),
    "gray": (132, 132, 130),
    "lightgrey": (182, 180, 174),
    "lightgray": (182, 180, 174),
    "darkgrey": (76, 78, 82),
    "darkgray": (76, 78, 82),
    "black": (48, 52, 58),
    "charcoal": (58, 64, 72),
    "blue": (68, 104, 144),
    "green": (66, 116, 78),
    "darkgreen": (44, 82, 56),
    "teal": (86, 146, 128),
    "turquoise": (92, 156, 138),
    "copper": (92, 152, 132),
    "terracotta": (176, 82, 52),
    "pink": (216, 166, 148),
    "salmon": (214, 144, 118),
    "silver": (166, 164, 160),
}


def parse_osm_color_rgb(raw: str | None) -> tuple[int, int, int] | None:
    if not raw:
        return None
    s = raw.strip().lower().replace("_", "").replace(" ", "").replace("-", "")
    if s in CSS_COLOR_NAMES:
        return CSS_COLOR_NAMES[s]
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) == 6:
            try:
                return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            except ValueError:
                return None
    return None


def match_color_to_family(rgb: tuple[int, int, int], candidates: tuple[str, ...]) -> str:
    """Match an observed sRGB color to the closest curated material family in OKLab space."""
    target = rgb_to_oklab(*(srgb_to_linear(c) for c in rgb))
    best_family = candidates[0]
    best_dist = float("inf")
    for fam in candidates:
        base_idx = MATERIAL_FAMILIES[fam][1]
        cand_srgb = PALETTE_BY_INDEX[base_idx].srgb
        cand_lab = rgb_to_oklab(*(srgb_to_linear(c) for c in cand_srgb))
        d = sum((a - b) ** 2 for a, b in zip(target, cand_lab))
        if d < best_dist:
            best_dist = d
            best_family = fam
    return best_family


WALL_FAMILY_POOL: tuple[str, ...] = (
    "limewash", "buff_render", "ochre_render", "ashlar_stone", "red_brick",
    "dark_timber", "weathered_timber", "painted_red", "painted_blue", "painted_green",
    "tropical_pastel", "tropical_coral",
)

ROOF_FAMILY_POOL: tuple[str, ...] = (
    "slate", "clay", "weathered_clay", "cedar_shake", "copper_patina",
    "weathered_iron", "flat_tar", "flat_gravel", "flat_adobe",
)


def match_rgb_to_wall_family(rgb: tuple[int, int, int]) -> str:
    return match_color_to_family(rgb, WALL_FAMILY_POOL)


def match_rgb_to_roof_family(rgb: tuple[int, int, int]) -> str:
    return match_color_to_family(rgb, ROOF_FAMILY_POOL)


def palette_index_to_voxworld_mat(idx: int) -> int:
    if idx <= 0:
        return 0
    entry = PALETTE_BY_INDEX.get(int(idx))
    if entry is None:
        return int(VoxMat.MASONRY)
    return int(entry.voxworld_id)


def verify_palette_water_safety() -> list[str]:
    """Verify no palette entry triggers VoxScene::is_water_material() or emits non-architecture `.bld` IDs."""
    issues = []
    for e in PALETTE_ENTRIES:
        if e.voxworld_id < 0 or e.voxworld_id > MAX_VOXWORLD_MATERIAL_ID:
            issues.append(f"Palette {e.name} has out-of-range voxworld_id {e.voxworld_id}")
        elif e.voxworld_id not in ALLOWED_BLD_MATERIAL_IDS:
            issues.append(
                f"Palette {e.name} uses non-architecture voxworld_id {e.voxworld_id} "
                f"(allowed: {sorted(ALLOWED_BLD_MATERIAL_IDS)})"
            )
        if e.matl_type in ("_glass", "_blend"):
            loader_alpha = max(0.15, min(1.0, 1.0 - e.alpha)) if e.matl_type == "_glass" else e.alpha
            lin_r = srgb_to_linear(e.srgb[0])
            lin_b = srgb_to_linear(e.srgb[2])
            bluish = (lin_b >= lin_r * 1.15) and (lin_b >= 0.06)
            if loader_alpha < 0.92 or bluish:
                issues.append(
                    f"Palette {e.name} ({e.matl_type}) would be misclassified as WATER by vox_loader.hpp!"
                )
    return issues
