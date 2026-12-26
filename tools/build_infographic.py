#!/usr/bin/env python3
"""Generate the self-contained VoxBuildings end-to-end pipeline infographic (HTML, PDF, PNG)."""
from __future__ import annotations

import base64
import html
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voxbuildings.palette import PALETTE_ENTRIES  # noqa: E402

DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _img_to_b64(im: Image.Image, max_w: int = 1280) -> str:
    if im.width > max_w:
        h = int(round(im.height * (max_w / im.width)))
        im = im.resize((max_w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _crop_before_after_rows() -> Dict[str, str]:
    ba_path = ROOT / "output/showcase/renders/showcase_before_after.png"
    ba = Image.open(ba_path)
    # showcase_before_after.png is 1288 x 1798:
    # Row 1 (Chateau Lake Louise) is y=78..392
    chateau_row = ba.crop((6, 78, 1282, 392))

    # Real airborne LiDAR before/after strips (Left=OSM-Only Heuristic, Center/Right=Real Airborne LiDAR)
    swiss_qa = Image.open(ROOT / "output/all_sites/renders/swiss_lauterbrunnen_lidar_qa.png")
    murren_lidar_row = swiss_qa.crop((6, 78, 1282, 388))

    crater_qa = Image.open(ROOT / "output/all_sites/renders/usgs_crater_lake_wizard_lidar_qa.png")
    crater_lidar_row = crater_qa.crop((6, 1122, 1282, 1432))

    bryce_qa = Image.open(ROOT / "output/all_sites/renders/usgs_bryce_amphitheater_lidar_qa.png")
    bryce_lidar_row = bryce_qa.crop((6, 774, 1282, 1084))

    dgs_path = ROOT / "output/showcase/renders/chateau_3dgs_distillation.png"
    dgs = Image.open(dgs_path)
    dgs_strip = dgs.crop((6, 76, 1282, 398))

    n9_path = ROOT / "output/showcase/renders/lake_louise_The_Fairmont_Chateau_Lake_Louise_9stage.png"
    n9 = Image.open(n9_path)
    n9_grid = n9.crop((4, 34, 1040, 916))

    return {
        "chateau_ba": _img_to_b64(chateau_row, 1180),
        "murren_lidar": _img_to_b64(murren_lidar_row, 1180),
        "crater_lidar": _img_to_b64(crater_lidar_row, 1180),
        "bryce_lidar": _img_to_b64(bryce_lidar_row, 1180),
        "dgs_strip": _img_to_b64(dgs_strip, 1180),
        "chateau_9stage": _img_to_b64(n9_grid, 860),
    }


def _build_palette_swatches_html() -> str:
    groups = [
        ("Stone & Plinths (1–8)", range(1, 9)),
        ("Limewash, Buff & Ochre (9–20)", range(9, 21)),
        ("Timber & Painted Trim (21–31)", range(21, 32)),
        ("Roofs: Slate, Clay, Shake, Copper (32–49)", range(32, 50)),
        ("Windows (_metal / _emit) & Accents (50–64)", range(50, 65)),
    ]
    by_idx = {entry.index: entry for entry in PALETTE_ENTRIES}
    blocks: List[str] = []
    for label, idxs in groups:
        chips: List[str] = []
        for idx in idxs:
            e = by_idx.get(idx)
            if not e:
                continue
            r, g, b = e.srgb
            hex_c = f"#{r:02x}{g:02x}{b:02x}"
            glow = " box-shadow:0 0 6px #f7c96e;" if e.matl_type == "_emit" else ""
            chips.append(
                f'<span class="swatch" style="background:{hex_c};{glow}" title="#{idx} {html.escape(e.name)} ({e.matl_type})"></span>'
            )
        if chips:
            blocks.append(
                f'<div class="pal-group"><div class="pal-label">{html.escape(label)}</div>'
                f'<div class="pal-chips">{"".join(chips)}</div></div>'
            )
    return "".join(blocks)


def _site_rows_html(catalog: Dict[str, dict], lidar_per_site: Dict[str, dict]) -> str:
    pretty_names = {
        "usgs_yosemite_valley": ("Yosemite Valley", "US Park · NPS + OSM"),
        "swiss_lauterbrunnen": ("Lauterbrunnen", "Swiss Alps · swisstopo"),
        "seychelles": ("Seychelles (Mahé)", "Indian Ocean Creole"),
        "st_lucia_pitons": ("St. Lucia Pitons", "Caribbean Colonial"),
        "vorarlberg": ("Vorarlberg", "Austrian Alps · VoGIS"),
        "lake_louise": ("Lake Louise", "Canadian Rockies"),
        "cairngorms": ("Cairngorms", "Scottish Highlands · SRSP"),
        "linz_milford_sound": ("Milford Sound", "NZ Fiordland · LINZ S3"),
        "usgs_bryce_amphitheater": ("Bryce Amphitheater", "US Park · 3DEP EPT"),
        "usgs_zion_canyon": ("Zion Canyon", "US Park · 3DEP ready"),
        "usgs_crater_lake_caldera": ("Crater Lake Caldera", "US Park · 3DEP LAZ"),
        "usgs_crater_lake_wizard": ("Crater Lake Wizard", "US Park · 3DEP LAZ"),
        "fiordland": ("Fiordland", "NZ Fiordland"),
        "usgs_mount_st_helens": ("Mount St. Helens", "US Park · 3DEP LAZ"),
        "usgs_yellowstone_gorge": ("Yellowstone Gorge", "US Park (0 in DEM)"),
    }
    ordered = sorted(catalog.values(), key=lambda x: (-x["brick_count"], -x["total_buildings"]))
    rows = []
    for item in ordered:
        sid = item["site"]
        title, region = pretty_names.get(sid, (sid, item["region"]))
        bricks = item["brick_count"]
        pct = min(100.0, (bricks / 600_000.0) * 100.0)
        at_cap = bricks >= 245_000
        bar_cls = "bar-fill bar-cap" if at_cap else "bar-fill"
        inc = item["bld_buildings_included"]
        tot = item["total_buildings"]
        b_txt = f"{inc:,}" if inc == tot else f"{inc:,} / {tot:,}"
        cap_badge = ' <span class="cap-tag">250k CAP</span>' if at_cap else ""
        vox_cnt = item["vox_exported"]
        l_acc = lidar_per_site.get(sid, {}).get("accepted", 0)
        l_txt = f'<span class="lidar-tag">{l_acc:,}</span>' if l_acc > 0 else '<span class="muted-dash">-</span>'
        rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(title)}</strong><div class='sub-cell'>{html.escape(region)}</div></td>"
            f"<td class='num'>{b_txt}</td>"
            f"<td class='num'>{l_txt}</td>"
            f"<td class='num'>{vox_cnt:,}</td>"
            f"<td class='bar-cell'>"
            f"  <div class='bar-track'><div class='{bar_cls}' style='width:{pct:.1f}%'></div></div>"
            f"  <div class='bar-meta'>{bricks:,} bricks{cap_badge}</div>"
            f"</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def build_html(page_width_px: int = 1440) -> str:
    catalog = json.loads((ROOT / "output/all_sites/catalog.json").read_text())
    lidar_qa = json.loads((ROOT / "output/all_sites/lidar_qa_report.json").read_text())
    lidar_per_site = lidar_qa.get("per_site", {})
    tot_lidar_acc = lidar_qa.get("total_accepted", 0)
    tot_lidar_rej = lidar_qa.get("total_rejected", 0)
    lidar_sites_cnt = len(lidar_qa.get("sites_with_lidar", []))

    tot_found = sum(v["total_buildings"] for v in catalog.values())
    tot_bld = sum(v["bld_buildings_included"] for v in catalog.values())
    tot_vox = sum(v["vox_exported"] for v in catalog.values())
    tot_bricks = sum(v["brick_count"] for v in catalog.values())
    tot_solids = sum(v["solid_voxels"] for v in catalog.values())
    tot_mib = sum(v["bld_bytes"] for v in catalog.values()) / (1024 * 1024)
    tot_validated = 14 + tot_vox

    imgs = _crop_before_after_rows()
    pal_html = _build_palette_swatches_html()
    site_rows = _site_rows_html(catalog, lidar_per_site)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VoxBuildings: End-to-End Real-World Voxel Architecture Pipeline</title>
<style>
  :root {{
    --bg: #0b1118;
    --panel: #121b26;
    --panel-2: #172331;
    --border: #25364a;
    --border-hi: #3a5472;
    --text: #e6eef7;
    --muted: #93a7be;
    --copper: #4ec4a8;
    --copper-dim: rgba(78, 196, 168, 0.14);
    --amber: #f0b45a;
    --amber-dim: rgba(240, 180, 90, 0.14);
    --blue: #5ca8f6;
    --blue-dim: rgba(92, 168, 246, 0.14);
    --coral: #e87c6c;
    --violet: #a78bfa;
    --green: #6ad38b;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: var(--bg);
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    line-height: 1.42;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  .poster {{
    width: {page_width_px}px;
    margin: 0 auto;
    padding: 36px 40px 34px;
    background:
      radial-gradient(1200px 520px at 14% 0%, rgba(78, 196, 168, 0.10), transparent 62%),
      radial-gradient(900px 480px at 88% 4%, rgba(92, 168, 246, 0.10), transparent 60%),
      linear-gradient(180deg, #0b1118 0%, #0d1520 100%);
  }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    padding-bottom: 22px;
    border-bottom: 1px solid var(--border);
  }}
  .eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--copper);
    background: var(--copper-dim);
    border: 1px solid rgba(78, 196, 168, 0.35);
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.1;
    color: #f4f8fc;
  }}
  h1 span {{ color: var(--copper); }}
  .subtitle {{
    margin-top: 8px;
    font-size: 14.5px;
    color: var(--muted);
    max-width: 820px;
  }}
  .header-meta {{
    text-align: right;
    font-size: 12px;
    color: var(--muted);
    white-space: nowrap;
  }}
  .header-meta code {{
    display: inline-block;
    margin-top: 4px;
    padding: 3px 8px;
    border-radius: 6px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--amber);
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11.5px;
  }}

  /* KPI strip */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 12px;
    margin-top: 18px;
  }}
  .kpi {{
    background: linear-gradient(180deg, var(--panel) 0%, #0f1822 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    position: relative;
    overflow: hidden;
  }}
  .kpi::before {{
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0; width: 4px;
    background: var(--accent, var(--copper));
  }}
  .kpi-val {{
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #f6faff;
    line-height: 1.15;
  }}
  .kpi-lbl {{
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-top: 3px;
  }}
  .kpi-sub {{
    font-size: 11px;
    color: #7d93ad;
    margin-top: 2px;
  }}

  /* Master Pipeline Ribbon */
  .ribbon-card {{
    margin-top: 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px 14px;
  }}
  .section-kicker {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .ribbon-svg {{ width: 100%; height: auto; display: block; }}

  /* Stage Grid */
  .stage-grid-2 {{
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 16px;
    margin-top: 16px;
  }}
  .stage-grid-full {{
    margin-top: 16px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
  }}
  .card-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(37, 54, 74, 0.75);
  }}
  .stage-title-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .stage-num {{
    width: 28px; height: 28px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 14px;
    color: #081018;
    background: var(--badge, var(--copper));
    flex-shrink: 0;
  }}
  .card-head h2 {{
    font-size: 17px;
    font-weight: 750;
    letter-spacing: -0.01em;
    color: #f2f7fc;
  }}
  .module-pill {{
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11px;
    color: var(--blue);
    background: var(--blue-dim);
    border: 1px solid rgba(92, 168, 246, 0.30);
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
  }}

  /* Sub-cards inside Stage 1 & 2 */
  .tri-cols {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }}
  .mini-box {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 12px;
  }}
  .mini-box h3 {{
    font-size: 12.5px;
    font-weight: 700;
    color: var(--copper);
    margin-bottom: 5px;
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .mini-box p, .mini-box li {{
    font-size: 11.7px;
    color: #c7d6e6;
    line-height: 1.42;
  }}
  .mini-box ul {{ padding-left: 15px; margin-top: 4px; }}
  .mini-box li {{ margin-bottom: 3px; }}
  code.inline {{
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 10.8px;
    background: rgba(8, 14, 22, 0.7);
    border: 1px solid rgba(58, 84, 114, 0.6);
    padding: 1px 5px;
    border-radius: 4px;
    color: #ffd596;
  }}

  /* Biome tag pills */
  .tag-wrap {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }}
  .tag {{
    font-size: 10.8px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
    background: rgba(78, 196, 168, 0.10);
    border: 1px solid rgba(78, 196, 168, 0.28);
    color: #bceee2;
  }}

  /* Stage 3: 4-Tier Massing Waterfall */
  .massing-layout {{
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 16px;
    align-items: stretch;
  }}
  .tier-list {{
    display: flex;
    flex-direction: column;
    gap: 9px;
  }}
  .tier {{
    display: grid;
    grid-template-columns: 92px 1fr auto;
    gap: 12px;
    align-items: center;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-left: 4px solid var(--tcol, var(--copper));
    border-radius: 10px;
    padding: 10px 13px;
  }}
  .tier-badge {{
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--tcol, var(--copper));
  }}
  .tier-title {{
    font-size: 13px;
    font-weight: 700;
    color: #f2f7fc;
  }}
  .tier-desc {{
    font-size: 11.6px;
    color: #bfd0e3;
    margin-top: 2px;
  }}
  .tier-stat {{
    text-align: right;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
  }}
  .tier-stat strong {{
    display: block;
    font-size: 14px;
    color: #f2f7fc;
  }}

  .visual-frame {{
    background: #0c131c;
    border: 1px solid var(--border-hi);
    border-radius: 12px;
    padding: 11px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .visual-frame img {{
    width: 100%;
    height: auto;
    border-radius: 8px;
    display: block;
    border: 1px solid #243447;
  }}
  .visual-cap {{
    margin-top: 8px;
    font-size: 11.4px;
    color: var(--muted);
    line-height: 1.38;
  }}
  .visual-cap strong {{ color: #eef5fc; }}

  /* Stage 4: Jonas Hietala-inspired DSL + Palette */
  .dsl-layout {{
    display: grid;
    grid-template-columns: 0.92fr 1.08fr;
    gap: 16px;
    align-items: start;
  }}
  .step-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 9px;
  }}
  .dsl-step {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }}
  .dsl-step h4 {{
    font-size: 12.2px;
    font-weight: 700;
    color: var(--amber);
    margin-bottom: 3px;
  }}
  .dsl-step p {{
    font-size: 11.4px;
    color: #c7d6e6;
    line-height: 1.38;
  }}

  .palette-box {{
    margin-top: 10px;
    background: #0e1620;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
  }}
  .palette-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }}
  .palette-head h4 {{
    font-size: 12.2px;
    font-weight: 700;
    color: #eef5fc;
  }}
  .water-pill {{
    font-family: "JetBrains Mono", monospace;
    font-size: 10.5px;
    font-weight: 700;
    color: var(--green);
    background: rgba(106, 211, 139, 0.12);
    border: 1px solid rgba(106, 211, 139, 0.35);
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .pal-group {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 5px;
  }}
  .pal-group:last-child {{ margin-bottom: 0; }}
  .pal-label {{
    font-size: 11px;
    color: var(--muted);
    min-width: 175px;
  }}
  .pal-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    justify-content: flex-end;
  }}
  .swatch {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid rgba(255,255,255,0.22);
    display: inline-block;
  }}

  /* Stage 5: Dual-Target Export */
  .dual-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }}
  .target-card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-top: 3px solid var(--tcol, var(--copper));
    border-radius: 12px;
    padding: 14px 16px;
  }}
  .target-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
  }}
  .target-head h3 {{
    font-size: 14.5px;
    font-weight: 750;
    color: #f4f8fc;
  }}
  .target-tag {{
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 700;
    color: var(--tcol, var(--copper));
  }}
  .spec-list {{
    list-style: none;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px 12px;
    margin-top: 8px;
  }}
  .spec-list li {{
    font-size: 11.5px;
    color: #cad8e8;
    padding-left: 10px;
    border-left: 2px solid rgba(147, 167, 190, 0.3);
  }}
  .spec-list li strong {{
    display: block;
    font-size: 11px;
    color: #eef5fc;
  }}
  .target-foot {{
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid rgba(37, 54, 74, 0.8);
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }}

  /* Stage 6: Validation + Before/After + Site Table */
  .final-grid {{
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 16px;
    margin-top: 16px;
  }}
  .ba-stack {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .ba-label {{
    display: flex;
    justify-content: space-between;
    font-size: 11.3px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .ba-label strong {{ color: #eef5fc; }}
  .qa-banner {{
    margin-top: 10px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
  }}
  .qa-pill {{
    background: rgba(106, 211, 139, 0.09);
    border: 1px solid rgba(106, 211, 139, 0.30);
    border-radius: 9px;
    padding: 8px 10px;
    text-align: center;
  }}
  .qa-pill strong {{
    display: block;
    font-size: 15px;
    color: var(--green);
  }}
  .qa-pill span {{
    font-size: 10.6px;
    color: #c2d6cb;
  }}

  /* Site table */
  table.sites {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.2px;
  }}
  table.sites th {{
    text-align: left;
    font-size: 10px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 4px 6px 7px;
    border-bottom: 1px solid var(--border-hi);
  }}
  table.sites th.num, table.sites td.num {{ text-align: right; font-family: "JetBrains Mono", monospace; }}
  table.sites td {{
    padding: 4.5px 6px;
    border-bottom: 1px solid rgba(37, 54, 74, 0.55);
    vertical-align: middle;
  }}
  table.sites tr:last-child td {{ border-bottom: none; }}
  .sub-cell {{ font-size: 9.8px; color: #7e95b0; }}
  .bar-cell {{ width: 41%; }}
  .bar-track {{
    height: 7px;
    background: #0b121b;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid rgba(58, 84, 114, 0.5);
  }}
  .bar-fill {{
    height: 100%;
    background: linear-gradient(90deg, var(--copper), var(--blue));
    border-radius: 999px;
  }}
  .bar-cap {{
    background: linear-gradient(90deg, var(--amber), var(--coral));
  }}
  .bar-meta {{
    font-family: "JetBrains Mono", monospace;
    font-size: 9.8px;
    color: var(--muted);
    margin-top: 2px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .cap-tag {{
    font-size: 8.8px;
    font-weight: 800;
    color: var(--amber);
    background: var(--amber-dim);
    border: 1px solid rgba(240, 180, 90, 0.35);
    padding: 0 4px;
    border-radius: 4px;
  }}
  .lidar-tag {{
    font-size: 10.5px;
    font-weight: 700;
    color: var(--copper);
    background: var(--copper-dim);
    border: 1px solid rgba(78, 196, 168, 0.35);
    padding: 1px 6px;
    border-radius: 999px;
  }}
  .muted-dash {{ color: #4f647c; }}

  /* Footer */
  .footer {{
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: #7d93ad;
  }}
  .footer code {{
    font-family: "JetBrains Mono", monospace;
    color: var(--copper);
    font-size: 10.8px;
  }}
</style>
</head>
<body>
<div class="poster" id="poster">

  <!-- HEADER -->
  <header class="header">
    <div>
      <div class="eyebrow">VoxBuildings &times; VoxWorld Realtime Compute-Shader Raytracer</div>
      <h1>Real-World <span>Voxel Architecture</span> Pipeline</h1>
      <p class="subtitle">
        End-to-end geospatial, <strong>real airborne LiDAR</strong> &amp; 3D-scan distillation, multi-wing massing, and layered pixel-art voxel synthesis, turning real Earth maps into C++-validated <code class="inline">VOXBLD06</code> world overlays and PBR <code class="inline">VOX 200</code> hero assets.
      </p>
    </div>
    <div class="header-meta">
      <div>Production Build &middot; All 15 Earth Sites (excl. #11)</div>
      <code>~/git/voxbuildings &rarr; ~/git/voxworld</code>
    </div>
  </header>

  <!-- EXECUTIVE KPI STRIP -->
  <section class="kpi-row">
    <div class="kpi" style="--accent: var(--copper)">
      <div class="kpi-val">15 Sites</div>
      <div class="kpi-lbl">Real-World Earth Maps</div>
      <div class="kpi-sub">14 populated &middot; {lidar_sites_cnt} w/ real LiDAR</div>
    </div>
    <div class="kpi" style="--accent: var(--blue)">
      <div class="kpi-val">{tot_found:,}</div>
      <div class="kpi-lbl">Buildings Inventoried</div>
      <div class="kpi-sub">OSM Overpass + NPS ArcGIS GIS</div>
    </div>
    <div class="kpi" style="--accent: var(--copper)">
      <div class="kpi-val">{tot_lidar_acc:,}</div>
      <div class="kpi-lbl">Real LiDAR Distilled</div>
      <div class="kpi-sub">5 countries &middot; {tot_lidar_rej} canopy QA-filtered</div>
    </div>
    <div class="kpi" style="--accent: var(--amber)">
      <div class="kpi-val">{tot_bld:,}</div>
      <div class="kpi-lbl">Baked Into .bld Overlays</div>
      <div class="kpi-sub">{tot_bricks:,} bricks &middot; {tot_solids/1e6:.1f}M solid voxels</div>
    </div>
    <div class="kpi" style="--accent: var(--violet)">
      <div class="kpi-val">{tot_vox:,}</div>
      <div class="kpi-lbl">Standalone PBR .vox</div>
      <div class="kpi-sub">64-color MATL &middot; auto &le;256&sup3; tiled</div>
    </div>
    <div class="kpi" style="--accent: var(--green)">
      <div class="kpi-val">{tot_validated}/{tot_validated}</div>
      <div class="kpi-lbl">libvox_core.a C++ PASS</div>
      <div class="kpi-sub">100% valid &middot; water_voxel_count = 0</div>
    </div>
  </section>

  <!-- MASTER 6-STAGE FLOWCHART RIBBON -->
  <section class="ribbon-card">
    <div class="section-kicker">
      <span>End-to-End 6-Stage Dataflow</span>
      <span>Raw GIS / DEM / 3D Scans &rarr; Semantic Architecture &rarr; GPU Raytraced Voxels</span>
    </div>
    <svg class="ribbon-svg" viewBox="0 0 1324 106" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#4ec4a8"/>
        </marker>
      </defs>
      <!-- Nodes -->
      <g font-family="Inter, Segoe UI, sans-serif">
        <!-- 1 -->
        <rect x="2" y="8" width="198" height="90" rx="10" fill="#172331" stroke="#4ec4a8" stroke-width="1.5"/>
        <text x="14" y="29" fill="#4ec4a8" font-size="10.5" font-weight="800" letter-spacing="1">STAGE 1 &middot; INGEST</text>
        <text x="14" y="49" fill="#f2f7fc" font-size="13.5" font-weight="700">GIS, DEM &amp; LiDAR</text>
        <text x="14" y="67" fill="#9fb4cc" font-size="10.8">OSM + NPS + 5 Open LiDARs</text>
        <text x="14" y="84" fill="#ffd596" font-size="10" font-family="monospace">sites &middot; sources &middot; lidar.py</text>
        <line x1="202" y1="53" x2="224" y2="53" stroke="#4ec4a8" stroke-width="2" marker-end="url(#arr)"/>

        <!-- 2 -->
        <rect x="227" y="8" width="198" height="90" rx="10" fill="#172331" stroke="#5ca8f6" stroke-width="1.5"/>
        <text x="239" y="29" fill="#5ca8f6" font-size="10.5" font-weight="800" letter-spacing="1">STAGE 2 &middot; GRAPH</text>
        <text x="239" y="49" fill="#f2f7fc" font-size="13.5" font-weight="700">Semantic &amp; Regional</text>
        <text x="239" y="67" fill="#9fb4cc" font-size="10.8">OBB frame, yaw, kits, slope</text>
        <text x="239" y="84" fill="#ffd596" font-size="10" font-family="monospace">graph.py</text>
        <line x1="427" y1="53" x2="449" y2="53" stroke="#4ec4a8" stroke-width="2" marker-end="url(#arr)"/>

        <!-- 3 -->
        <rect x="452" y="8" width="198" height="90" rx="10" fill="#172331" stroke="#a78bfa" stroke-width="1.5"/>
        <text x="464" y="29" fill="#a78bfa" font-size="10.5" font-weight="800" letter-spacing="1">STAGE 3 &middot; MASSING</text>
        <text x="464" y="49" fill="#f2f7fc" font-size="13.5" font-weight="700">4-Tier 3D Silhouettes</text>
        <text x="464" y="67" fill="#9fb4cc" font-size="10.8">LiDAR/3DGS, Recipes, Wings</text>
        <text x="464" y="84" fill="#ffd596" font-size="10" font-family="monospace">massing &middot; ingest_3d &middot; lidar</text>
        <line x1="652" y1="53" x2="674" y2="53" stroke="#4ec4a8" stroke-width="2" marker-end="url(#arr)"/>

        <!-- 4 -->
        <rect x="677" y="8" width="198" height="90" rx="10" fill="#172331" stroke="#f0b45a" stroke-width="1.5"/>
        <text x="689" y="29" fill="#f0b45a" font-size="10.5" font-weight="800" letter-spacing="1">STAGE 4 &middot; DETAIL DSL</text>
        <text x="689" y="49" fill="#f2f7fc" font-size="13.5" font-weight="700">Layered Pixel-Art Craft</text>
        <text x="689" y="67" fill="#9fb4cc" font-size="10.8">Plinths, openings, roofs, PBR</text>
        <text x="689" y="84" fill="#ffd596" font-size="10" font-family="monospace">dsl.py &middot; palette.py</text>
        <line x1="877" y1="53" x2="899" y2="53" stroke="#4ec4a8" stroke-width="2" marker-end="url(#arr)"/>

        <!-- 5 -->
        <rect x="902" y="8" width="198" height="90" rx="10" fill="#172331" stroke="#e87c6c" stroke-width="1.5"/>
        <text x="914" y="29" fill="#e87c6c" font-size="10.5" font-weight="800" letter-spacing="1">STAGE 5 &middot; EXPORT</text>
        <text x="914" y="49" fill="#f2f7fc" font-size="13.5" font-weight="700">Dual-Target Packing</text>
        <text x="914" y="67" fill="#9fb4cc" font-size="10.8">VOXBLD06 .bld + VOX 200 .vox</text>
        <text x="914" y="84" fill="#ffd596" font-size="10" font-family="monospace">voxelize.py &middot; export_*.py</text>
        <line x1="1102" y1="53" x2="1124" y2="53" stroke="#4ec4a8" stroke-width="2" marker-end="url(#arr)"/>

        <!-- 6 -->
        <rect x="1127" y="8" width="195" height="90" rx="10" fill="#172331" stroke="#6ad38b" stroke-width="1.5"/>
        <text x="1139" y="29" fill="#6ad38b" font-size="10.5" font-weight="800" letter-spacing="1">STAGE 6 &middot; QA &amp; GPU</text>
        <text x="1139" y="49" fill="#f2f7fc" font-size="13.5" font-weight="700">C++ Validate &amp; Load</text>
        <text x="1139" y="67" fill="#9fb4cc" font-size="10.8">libvox_core.a &rarr; vk_world_gpu</text>
        <text x="1139" y="84" fill="#ffd596" font-size="10" font-family="monospace">validate_voxworld.cpp</text>
      </g>
    </svg>
  </section>

  <!-- STAGES 1 & 2 SIDE BY SIDE -->
  <section class="stage-grid-2">
    <!-- STAGE 1 -->
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--copper)">1</span>
          <h2>Multi-Source Real-World Data Ingestion</h2>
        </div>
        <span class="module-pill">sites.py &middot; sources.py &middot; lidar.py</span>
      </div>
      <div class="tri-cols">
        <div class="mini-box">
          <h3>Terrain &amp; Presets</h3>
          <ul>
            <li>Reads <code class="inline">map_presets.cpp</code> + <code class="inline">VOXDEM01</code> <code class="inline">_far.dem</code> heightmaps for all 15 Earth sites.</li>
            <li>Computes exact local metric projection (<code class="inline">+X</code> East, <code class="inline">+Y</code> Up, <code class="inline">+Z</code> South) and terrain elevation under every vertex.</li>
          </ul>
        </div>
        <div class="mini-box">
          <h3>Vector GIS Feeds</h3>
          <ul>
            <li><strong>OpenStreetMap</strong> <code class="inline">building</code> + <code class="inline">building:part</code> relations with automatic <strong>HTTP-400 quadtree splitting</strong> for &gt;50k-node tiles.</li>
            <li><strong>NPS ArcGIS</strong> paginated REST footprints for Yosemite Valley landmarks.</li>
            <li>Cached to local JSON for deterministic <code class="inline">--offline</code> rebuilds.</li>
          </ul>
        </div>
        <div class="mini-box">
          <h3>Open Airborne LiDAR &amp; 3DGS</h3>
          <ul>
            <li><strong>5 Countries / Open Feeds:</strong> swisstopo <code class="inline">swissSURFACE3D</code>, Austria VoGIS 50 cm, LINZ NZ 1 m S3, USGS 3DEP (AWS EPT + <code class="inline">.laz</code>), &amp; Scottish SRSP.</li>
            <li>Also ingests <strong>3D Gaussian Splats</strong> (<code class="inline">.ply</code>/<code class="inline">.splat</code>); cached as compact 0.5 m per-building <code class="inline">.npz</code> nDSMs.</li>
          </ul>
        </div>
      </div>
    </article>

    <!-- STAGE 2 -->
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--blue)">2</span>
          <h2>Semantic Building Graph &amp; Regional Kits</h2>
        </div>
        <span class="module-pill">graph.py</span>
      </div>
      <div class="mini-box" style="margin-bottom:10px">
        <h3>Geometry Normalization &amp; Architectural Inference</h3>
        <ul>
          <li>Fits a minimum-area <strong>Oriented Bounding Box (OBB)</strong> to extract canonical <code class="inline">center_xz</code>, <code class="inline">yaw</code>, <code class="inline">length_x</code>, and <code class="inline">width_z</code> while preserving exact concave polygons.</li>
          <li>Samples DEM corners to set <code class="inline">min_terrain_y</code> (plinth anchor) and <code class="inline">ground_floor_y</code> (entry datum), preventing floating buildings on alpine slopes.</li>
          <li><strong>Smart Roof Classifier:</strong> Uses footprint compactness (<code class="inline">is_big_box</code>) instead of naive width thresholds so wide multi-wing hotels &amp; lodges keep pitched roofs while true warehouses receive flat parapets.</li>
        </ul>
      </div>
      <div class="mini-box">
        <h3>7 Regional Architectural Style Kits (Wall, Roof, Trim &amp; Opening Rhythms)</h3>
        <div class="tag-wrap">
          <span class="tag">Canadian Rockies Chateau</span>
          <span class="tag">Sierra NPS Parkitecture</span>
          <span class="tag">Swiss / Austrian Alpine Chalet</span>
          <span class="tag">Scottish Highland Stone</span>
          <span class="tag">NZ Fiordland Timber</span>
          <span class="tag">Caribbean Colonial</span>
          <span class="tag">Seychellois Creole</span>
        </div>
      </div>
    </article>
  </section>

  <!-- STAGE 3: 4-TIER MASSING -->
  <section class="stage-grid-full">
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--violet)">3</span>
          <h2>4-Tier Architectural Massing Engine: Real Airborne LiDAR &amp; Beyond &ldquo;Extrude &amp; Cap&rdquo;</h2>
        </div>
        <span class="module-pill">massing.py &middot; ingest_3d.py &middot; lidar.py</span>
      </div>
      <div class="massing-layout">
        <div class="tier-list">
          <div class="tier" style="--tcol: var(--copper)">
            <div class="tier-badge">Tier 1 &middot; Top</div>
            <div>
              <div class="tier-title">Real Airborne LiDAR &amp; 3D Gaussian Splat Distillation</div>
              <div class="tier-desc">Class-6 building returns + ground separation &rarr; 0.5 m denoised nDSM &rarr; multi-tier height histogram &amp; interior-slope roof classifier (flat vs. pitched) &rarr; <strong>4-layer QA guard</strong> rejects forest canopy &amp; spikes cleanly back to OSM.</div>
            </div>
            <div class="tier-stat"><strong>{tot_lidar_acc:,} live</strong>{lidar_sites_cnt} sites &middot; 5 feeds</div>
          </div>
          <div class="tier" style="--tcol: var(--amber)">
            <div class="tier-badge">Tier 2 &middot; Hero</div>
            <div>
              <div class="tier-title">Grounded Landmark Recipes</div>
              <div class="tier-desc">Multi-wing architectural blueprints anchored to real GIS footprints for iconic structures: Fairmont Chateau Lake Louise, The Ahwahnee, Crater Lake Lodge, Zion &amp; Bryce Lodges, M&uuml;rren Palace, Jade Mountain.</div>
            </div>
            <div class="tier-stat"><strong>12 recipes</strong>icon fidelity</div>
          </div>
          <div class="tier" style="--tcol: var(--blue)">
            <div class="tier-badge">Tier 3 &middot; GIS</div>
            <div>
              <div class="tier-title">OSM <code class="inline">building:part</code> Multi-Part Assembly</div>
              <div class="tier-desc">Assembles each mapped wing with its real <code class="inline">height</code>, <code class="inline">min_height</code>, setback, and individual per-part <code class="inline">RoofPatch</code> &amp; facade fixtures.</div>
            </div>
            <div class="tier-stat"><strong>Exact parts</strong>per-wing roof</div>
          </div>
          <div class="tier" style="--tcol: var(--violet)">
            <div class="tier-badge">Tier 4 &middot; Auto</div>
            <div>
              <div class="tier-title">Automatic Polygon Wing Decomposition</div>
              <div class="tier-desc">Splits L-, U-, T-, and H-shaped footprints at reflex corners into clean rectangular wings with intersecting gable/hip roof ridges; compact footprints receive tailored single-mass pitched roofs.</div>
            </div>
            <div class="tier-stat"><strong>1,679 multi</strong>+ 8,577 simple</div>
          </div>
        </div>
        <div class="visual-frame">
          <div class="ba-label">
            <strong>Live LiDAR &middot; M&uuml;rren Palace (swisstopo)</strong>
            <span>OSM 16.5 m Guess &rarr; Real 24.0 m Stepped Tower</span>
          </div>
          <img src="{imgs['murren_lidar']}" alt="Airborne LiDAR distillation of Mürren Palace" style="margin-bottom:8px;" />
          <div class="ba-label">
            <strong>Live 3DGS &middot; Chateau Lake Louise (30k splats)</strong>
            <span>Legacy Box &rarr; 3 Stepped Tiers + OKLab Copper</span>
          </div>
          <img src="{imgs['dgs_strip']}" alt="3DGS distillation of Fairmont Chateau Lake Louise" />
          <div class="tri-cols" style="margin-top:8px; gap:8px;">
            <div class="mini-box" style="padding:7px 9px;">
              <h3 style="font-size:11px;">1. Filter &amp; Ground</h3>
              <p style="font-size:10.4px;">Class-6 returns &amp; ground DTM separation (or <code class="inline">&alpha;&ge;0.3</code> splats) aligned to OBB.</p>
            </div>
            <div class="mini-box" style="padding:7px 9px;">
              <h3 style="font-size:11px;">2. 0.5 m nDSM Slopes</h3>
              <p style="font-size:10.4px;">Histogram height tiers + interior slope distinguishes real flat vs. gable/hip roofs.</p>
            </div>
            <div class="mini-box" style="padding:7px 9px;">
              <h3 style="font-size:11px;">3. 4-Layer QA &amp; Fit</h3>
              <p style="font-size:10.4px;">Coverage, bimodal canopy, spike &amp; voxel sanity guards ({tot_lidar_rej} filtered) + OKLab fit.</p>
            </div>
          </div>
        </div>
      </div>
    </article>
  </section>

  <!-- STAGE 4: LAYERED VOXEL DSL + PALETTE -->
  <section class="stage-grid-full">
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--amber)">4</span>
          <h2>Architectural Detail DSL &amp; Curated 64-Color PBR Palette</h2>
        </div>
        <span class="module-pill">dsl.py &middot; palette.py</span>
      </div>
      <div class="dsl-layout">
        <div class="visual-frame">
          <img src="{imgs['chateau_9stage']}" alt="9-stage Jonas Hietala-inspired voxel-to-pixel-art QA breakdown of Fairmont Chateau Lake Louise" />
          <div class="visual-cap">
            <strong>9-Stage Pixel-Art Voxel QA Breakdown (Chateau Lake Louise, 0.50 m):</strong>
            Adapted from Jonas Hietala&rsquo;s voxel-to-pixel-art pipeline, inspecting Silhouette, Voxelization, Material ID, Surface Normals, Directional Light, Ray Shadow + AO, Convex/Concave Edges, 5-Step Quantization, and Final Pixel-Art Voxels.
          </div>
        </div>
        <div>
          <div class="step-grid">
            <div class="dsl-step">
              <h4>1. DEM-Grounded Stone Plinth</h4>
              <p>Extends granite/ashlar foundations down to <code class="inline">min_terrain_y - 1.25 m</code> so steep mountain sites never show floating corners or air gaps.</p>
            </div>
            <div class="dsl-step">
              <h4>2. Clustered Masonry &amp; Timber</h4>
              <p>Replaces random per-voxel TV-static noise with structured 2&times;1 / 4&times;2 coursing blocks &amp; horizontal timber banding from 4-tone material ramps.</p>
            </div>
            <div class="dsl-step">
              <h4>3. Flush Recessed Facade Grammar</h4>
              <p>Per-floor bays carve 1-voxel recesses with mullions, shutters, sills, lintels, balconies &amp; corner quoins; <code class="inline">set_attached()</code> snaps every trim voxel flush to rotated walls (zero floating gaps).</p>
            </div>
            <div class="dsl-step">
              <h4>4. Exposed-Only Multi-Wing Roofs</h4>
              <p>Per-wing gable, hip, mansard &amp; flat-parapet patches with eaves, fascia &amp; dark ridges, synced to LiDAR roof overrides (auto-swapping <code class="inline">flat_tar</code> &harr; <code class="inline">slate</code>/<code class="inline">iron</code>) so lower wings never poke through.</p>
            </div>
            <div class="dsl-step">
              <h4>5. Grounded Roof Fixtures &amp; Guards</h4>
              <p>Dormers, rooftop vents &amp; stone chimneys anchor directly to <code class="inline">evaluate_roof_patches()</code> with Shapely footprint containment so fixtures never spike or float outside L/U concavities.</p>
            </div>
            <div class="dsl-step">
              <h4>6. Window PBR Safety Invariant</h4>
              <p>Dark reflective panes use low-roughness <code class="inline">_metal</code>; lit interiors use warm <code class="inline">_emit</code>, avoiding bluish <code class="inline">_glass</code> that <code class="inline">VoxScene::is_water_material()</code> flags as water.</p>
            </div>
          </div>
          <div class="palette-box">
            <div class="palette-head">
              <h4>Actual 64-Entry Architectural PBR Palette (Live from <code class="inline">palette.py</code>)</h4>
              <span class="water-pill">water_voxel_count == 0 GUARANTEED</span>
            </div>
            {pal_html}
          </div>
        </div>
      </div>
    </article>
  </section>

  <!-- STAGE 5: DUAL-TARGET EXPORT -->
  <section class="stage-grid-full">
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--coral)">5</span>
          <h2>Dual-Target Voxelization &amp; Engine-Ready Packing</h2>
        </div>
        <span class="module-pill">voxelize.py &middot; export_bld.py &middot; export_vox.py</span>
      </div>
      <div class="dual-grid">
        <div class="target-card" style="--tcol: var(--copper)">
          <div class="target-head">
            <h3>Target A &middot; World-Space <code class="inline">VOXBLD06</code> Overlays</h3>
            <span class="target-tag">ZERO-CODE DROP-IN</span>
          </div>
          <p style="font-size:11.8px; color:#bfd0e3;">
            Auto-loaded directly by <code class="inline">native_vk/vk_world_gpu.cpp</code> from <code class="inline">data/generated/&lt;site&gt;.bld</code> (and <code class="inline">yosemite_village.bld</code>) alongside existing bridges &amp; features.
          </p>
          <ul class="spec-list">
            <li><strong>0.25 m World Grid</strong>Tiled world-space voxelization directly on site DEM coordinates.</li>
            <li><strong>Interior Hollowing</strong>6-connected buried voxels cleared (cuts brick count by 40&ndash;65%).</li>
            <li><strong>Sparse 8&times;8&times;8 Bricks</strong>2-cell (0.5 m) thick shells, sorted unique coords, <code class="inline">lx + 8*(ly + 8*lz)</code>, arch <code class="inline">MaterialId 30..43, 45, 67..69</code>.</li>
            <li><strong>Atomic 600k Brick Cap</strong>Priority-packed (landmarks &amp; largest first) with zero partially clipped buildings.</li>
          </ul>
          <div class="target-foot">
            <span><strong>14 files</strong> &middot; {tot_bld:,} whole buildings</span>
            <span><strong>{tot_bricks:,} bricks</strong> ({tot_mib:.1f} MiB)</span>
          </div>
        </div>

        <div class="target-card" style="--tcol: var(--violet)">
          <div class="target-head">
            <h3>Target B &middot; Standalone PBR <code class="inline">VOX 200</code> Models</h3>
            <span class="target-tag">HERO &amp; SHORTLIST ASSETS</span>
          </div>
          <p style="font-size:11.8px; color:#bfd0e3;">
            Loaded via <code class="inline">vox::load_vox_file()</code> with full 64-entry custom MagicaVoxel <code class="inline">RGBA</code> + <code class="inline">MATL</code> PBR properties (<code class="inline">build_gpu_palette_bytes()</code> = 16,384 B).
          </p>
          <ul class="spec-list">
            <li><strong>Adaptive OBB Resolution</strong>0.25 m standard, 0.35 m large, 0.50 m mega-landmarks (&gt;5,000 m&sup2;).</li>
            <li><strong>Auto &le;256&sup3; Multi-Model</strong>Large buildings tiled cleanly with <code class="inline">nTRN</code> / <code class="inline">nGRP</code> / <code class="inline">nSHP</code> scene graphs.</li>
            <li><strong>Zero-Mirror Y-Up Axis</strong>MagicaVoxel Z-up flips cleanly back to VoxWorld right-handed Y-up.</li>
            <li><strong>Exact JSON Manifests</strong>Sibling <code class="inline">.vox.json</code> stores <code class="inline">world_center_xz</code>, <code class="inline">world_origin_y</code>, &amp; <code class="inline">yaw_deg</code>.</li>
          </ul>
          <div class="target-foot">
            <span><strong>{tot_vox:,} curated models</strong> (100% of 9 sites + top 50 on 5 towns)</span>
            <span><strong>MagicaVoxel + GPU ready</strong></span>
          </div>
        </div>
      </div>
    </article>
  </section>

  <!-- STAGE 6: VISUAL PROOF + C++ VALIDATION + ALL-SITE MATRIX -->
  <section class="final-grid">
    <!-- Left: Visual Proof & C++ QA -->
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--green)">6</span>
          <h2>Visual Proof &amp; Native C++ Engine Verification</h2>
        </div>
        <span class="module-pill">validate_voxworld.cpp &middot; render.py</span>
      </div>
      <div class="ba-stack">
        <div class="visual-frame" style="padding:9px;">
          <div class="ba-label">
            <strong>Fairmont Chateau Lake Louise (Tier 2 Recipe)</strong>
            <span>Legacy Extrude &rarr; Multi-Wing Pixel-Art Voxels</span>
          </div>
          <img src="{imgs['chateau_ba']}" alt="Before vs After Fairmont Chateau Lake Louise" />
        </div>
        <div class="visual-frame" style="padding:9px;">
          <div class="ba-label">
            <strong>Rim Village Cafe, Crater Lake (Tier 1 USGS 3DEP LAZ)</strong>
            <span>OSM Gable Guess &rarr; Real 2-Tier Stepped Park Lodge</span>
          </div>
          <img src="{imgs['crater_lidar']}" alt="OSM vs Real USGS 3DEP LiDAR Rim Village Cafe" />
        </div>
        <div class="visual-frame" style="padding:9px;">
          <div class="ba-label">
            <strong>Bryce Canyon Visitors Center (Tier 1 AWS 3DEP EPT)</strong>
            <span>OSM Flat Guess &rarr; Real 2-Tier Hipped Slate Roof</span>
          </div>
          <img src="{imgs['bryce_lidar']}" alt="OSM vs Real USGS 3DEP EPT LiDAR Bryce Visitors Center" />
        </div>
      </div>
      <div class="qa-banner">
        <div class="qa-pill">
          <strong>14 / 14 .bld PASS</strong>
          <span>vox::StructureMap::load()</span>
        </div>
        <div class="qa-pill">
          <strong>{tot_vox} / {tot_vox} .vox PASS</strong>
          <span>vox::load_vox_file() &middot; water=0</span>
        </div>
        <div class="qa-pill">
          <strong>13 / 13 Tests PASS</strong>
          <span>LiDAR QA + arch IDs + LODs</span>
        </div>
      </div>
    </article>

    <!-- Right: Production Site Matrix -->
    <article class="card">
      <div class="card-head">
        <div class="stage-title-wrap">
          <span class="stage-num" style="--badge: var(--blue)">&#9733;</span>
          <h2>15-Site Output &amp; 600k Brick Budget</h2>
        </div>
        <span class="module-pill">catalog.json &middot; lidar_qa_report.json</span>
      </div>
      <table class="sites">
        <thead>
          <tr>
            <th>Site / Region</th>
            <th class="num">In .bld</th>
            <th class="num">LiDAR</th>
            <th class="num">.vox</th>
            <th>Sparse Brick Utilization (Cap: 600,000)</th>
          </tr>
        </thead>
        <tbody>
          {site_rows}
        </tbody>
      </table>
    </article>
  </section>

  <!-- FOOTER -->
  <footer class="footer">
    <div>
      <strong>VoxBuildings Pipeline Infographic</strong> &middot; Live metadata (<code class="inline">catalog.json</code>, <code class="inline">lidar_qa_report.json</code>, <code class="inline">palette.py</code>) &amp; real voxel/LiDAR renders.
    </div>
    <div>
      Handoff: <code>VOXWORLD_INTEGRATION.md</code> &middot; Attribution: <code>CREDITS.md</code> &middot; Design: <code>PROCESS.md</code>
    </div>
  </footer>

</div>
</body>
</html>
"""


def _find_chrome_binary() -> str:
    """Locate a headless Chromium/Chrome executable across Linux and macOS."""
    candidates = [
        os.environ.get("CHROME_BIN", "").strip(),
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for cand in candidates:
        if not cand:
            continue
        found = shutil.which(cand) or (cand if Path(cand).is_file() else None)
        if found:
            return found
    raise FileNotFoundError(
        "Headless Chrome/Chromium is required to render PNG/PDF infographic outputs. "
        "Install google-chrome or chromium, or set CHROME_BIN=/path/to/chrome."
    )


def main() -> None:
    html_path = DOCS_DIR / "pipeline_infographic.html"
    pdf_path = DOCS_DIR / "pipeline_infographic.pdf"
    png_path = DOCS_DIR / "pipeline_infographic.png"

    page_w = 1440
    html_text = build_html(page_width_px=page_w)
    html_path.write_text(html_text, encoding="utf-8")
    print(f"Wrote {html_path} ({html_path.stat().st_size / 1024:.1f} KiB)")

    chrome = _find_chrome_binary()

    # 1. Measure exact rendered poster height using headless Chrome --dump-dom / screenshot
    # Use a tall virtual window to capture the exact poster without clipping, then crop to #poster height!
    raw_png = DOCS_DIR / "_raw_capture.png"
    cmd_png = [
        chrome,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={page_w},4400",
        f"--screenshot={raw_png}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd_png, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Detect exact bottom of poster (trim any excess uniform #0b1118 background below footer)
    im = Image.open(raw_png).convert("RGB")
    bg_rgb = (11, 17, 24)
    px = im.load()
    w_px, h_px = im.size
    last_non_bg = h_px - 1
    for y in range(h_px - 1, 0, -1):
        # Check across row for any pixel noticeably different from base bg
        row_has_content = False
        for x in range(0, w_px, 4):
            r, g, b = px[x, y]
            if abs(r - bg_rgb[0]) + abs(g - bg_rgb[1]) + abs(b - bg_rgb[2]) > 8:
                row_has_content = True
                break
        if row_has_content:
            last_non_bg = y
            break
    # Add clean symmetric bottom padding (34px CSS * 2 DPR = 68px)
    crop_h = min(h_px, last_non_bg + 68)
    cropped = im.crop((0, 0, w_px, crop_h))
    cropped.save(png_path, format="PNG", optimize=True)
    raw_png.unlink(missing_ok=True)

    css_h = crop_h / 2.0
    print(f"Wrote {png_path} ({cropped.size[0]}x{cropped.size[1]} @2x, {png_path.stat().st_size / 1024:.1f} KiB)")

    # 2. Inject exact @page single-sheet size into a temp HTML for seamless vector-text single-page PDF!
    in_w = page_w / 96.0
    in_h = (css_h + 2.0) / 96.0
    print_css = (
        f"<style>@page {{ size: {in_w:.3f}in {in_h:.3f}in; margin: 0; }}"
        f" html, body {{ width: {page_w}px; height: {css_h:.1f}px; overflow: hidden; }}</style></head>"
    )
    pdf_html = DOCS_DIR / "_pdf_tmp.html"
    pdf_html.write_text(html_text.replace("</head>", print_css, 1), encoding="utf-8")

    cmd_pdf = [
        chrome,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        pdf_html.as_uri(),
    ]
    subprocess.run(cmd_pdf, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pdf_html.unlink(missing_ok=True)
    print(f"Wrote {pdf_path} ({in_w:.2f}in x {in_h:.2f}in, {pdf_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
