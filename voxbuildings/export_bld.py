"""Stage 5b: Atomic `VOXBLD06` `.bld` Exporter for `voxworld`.

Matches `~/git/voxworld/core/world/structure_map.cpp` byte-for-byte:
  - Header (16 bytes): `<8sIf` = `(b"VOXBLD06", brick_count, 0.0f)`
  - Records (524 bytes each, sorted unique `(bx, by, bz)`):
      `<iii` (12 bytes, 21-bit signed range) + `512` bytes (`8×8×8` brick)
      indexed as `lx + 8 * (ly + 8 * lz)`.
  - Exact file length: `16 + 524 * brick_count`.
  - Invariants enforced before writing:
      - `1 <= brick_count <= 600_000`
      - Every non-zero voxel byte is in `ALLOWED_BLD_MATERIAL_IDS` (`30..43, 45, 67, 68, 69`)
        (`MaterialId::Count == 70`, with `69 = WindowGlass`)
      - Atomic write via `.tmp` + rename.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Dict, Tuple

from voxbuildings.palette import ALLOWED_BLD_MATERIAL_IDS, MAX_VOXWORLD_MATERIAL_ID

VOXBLD_MAGIC = b"VOXBLD06"
MAX_BLD_BRICKS = 600_000
COORD_MIN = -(1 << 20)
COORD_MAX = (1 << 20) - 1


def export_bld(
    bricks: Dict[Tuple[int, int, int], bytearray],
    out_path: Path,
    metadata: Dict[str, object] | None = None,
    water_level: float = 0.0,
) -> Dict[str, object]:
    """Write sparse 8×8×8 `MaterialId` bricks to a `VOXBLD06` `.bld` overlay."""
    # Filter out any all-zero bricks
    non_empty = [(k, v) for k, v in bricks.items() if any(v)]
    non_empty.sort(key=lambda item: item[0])

    brick_count = len(non_empty)
    if brick_count < 1:
        raise ValueError("Refusing to write VOXBLD06 with 0 bricks (voxworld requires >= 1).")
    if brick_count > MAX_BLD_BRICKS:
        raise ValueError(f"Brick count {brick_count:,} exceeds voxworld limit {MAX_BLD_BRICKS:,}.")

    total_voxels = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")

    allowed_with_air = ALLOWED_BLD_MATERIAL_IDS | {0}
    with tmp.open("wb") as f:
        f.write(struct.pack("<8sIf", VOXBLD_MAGIC, brick_count, float(water_level)))
        for (bx, by, bz), buf in non_empty:
            if not (COORD_MIN <= bx <= COORD_MAX and COORD_MIN <= by <= COORD_MAX and COORD_MIN <= bz <= COORD_MAX):
                raise ValueError(f"Brick coordinate {(bx, by, bz)} out of 21-bit signed range.")
            if len(buf) != 512:
                raise ValueError(f"Brick {(bx, by, bz)} has length {len(buf)}, expected 512.")
            bad_ids = set(buf) - allowed_with_air
            if bad_ids:
                raise ValueError(
                    f"Brick {(bx, by, bz)} contains disallowed non-architecture MaterialId(s) {sorted(bad_ids)} "
                    f"(max={MAX_VOXWORLD_MATERIAL_ID}, allowed={sorted(ALLOWED_BLD_MATERIAL_IDS)})."
                )
            total_voxels += sum(1 for b in buf if b != 0)
            f.write(struct.pack("<iii", bx, by, bz))
            f.write(buf)

    expected_size = 16 + 524 * brick_count
    actual_size = tmp.stat().st_size
    if actual_size != expected_size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"VOXBLD06 size mismatch: wrote {actual_size}, expected {expected_size}")

    tmp.replace(out_path)

    info: Dict[str, object] = {
        "format": "VOXBLD06",
        "file": out_path.name,
        "brick_count": brick_count,
        "solid_voxels": total_voxels,
        "file_bytes": actual_size,
        "water_level": float(water_level),
    }
    if metadata:
        info.update(metadata)
    out_path.with_suffix(".bld.json").write_text(json.dumps(info, indent=2))
    return info
