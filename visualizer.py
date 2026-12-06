"""Zero-dependency SVG and ASCII terminal visualizer for solved pixel maps.

Generates standalone interactive-ready SVG diagrams (showing both the unrolled
2D net wiring diagram, 360-degree polar top-down view for columns, and confidence/interpolation
status) as well as compact ASCII grid previews for CLI inspection.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import List, Optional, Union

from solver import SolveResult


def render_ascii_preview(result: SolveResult, max_cols: int = 72) -> str:
    """Render a compact ASCII preview of the unrolled 2D xLights grid."""
    grid = result.to_grid()
    lines: List[str] = []
    header = (
        f"=== Pixel Map ({result.mode}) | "
        f"Nodes: {result.num_pixels} (Observed: {result.observed_count}, "
        f"Interpolated: {result.interpolated_count}) | "
        f"Grid: {result.grid_width}x{result.grid_height} ==="
    )
    lines.append(header)

    interp_nodes = {p.pixel_id + 1 for p in result.pixels if p.interpolated}
    step_c = max(1, math.ceil(result.grid_width / max_cols))

    for r_idx, row in enumerate(grid):
        cells: List[str] = []
        for c_idx in range(0, len(row), step_c):
            val = row[c_idx]
            if val is None:
                cells.append("  . ")
            elif val in interp_nodes:
                cells.append(f"~{val:03d}")
            else:
                cells.append(f" {val:03d}")
        lines.append(f"R{r_idx:02d} |" + "".join(cells) + "|")

    lines.append("Legend:  NNN = Camera-decoded node, ~NNN = Interpolated node,   .  = Empty cell")
    return "\n".join(lines)


def render_svg_diagram(
    result: SolveResult,
    title: str = "xLights Pixel Map",
    width: int = 1000,
    height: int = 640,
) -> str:
    """Render a standalone SVG diagram showing the unrolled 2D net and wiring path."""
    pad_l, pad_r, pad_t, pad_b = 70, 60, 70, 60
    plot_w = max(100, width - pad_l - pad_r)
    plot_h = max(100, height - pad_t - pad_b)

    def _col_x(col: int) -> float:
        if result.grid_width <= 1:
            return pad_l + plot_w / 2.0
        return pad_l + (col / (result.grid_width - 1)) * plot_w

    def _row_y(row: int) -> float:
        if result.grid_height <= 1:
            return pad_t + plot_h / 2.0
        return pad_t + (row / (result.grid_height - 1)) * plot_h

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="36" fill="#f8fafc" font-family="monospace" font-size="18" font-weight="bold">{html.escape(title)} ({html.escape(result.mode)})</text>',
        f'<text x="{pad_l}" y="55" fill="#94a3b8" font-family="monospace" font-size="12">Pixels: {result.num_pixels} | Observed: {result.observed_count} | Interpolated: {result.interpolated_count} | Grid: {result.grid_width}x{result.grid_height}</text>',
    ]

    # Grid lines
    for c in range(result.grid_width):
        x = _col_x(c)
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="#1e293b" stroke-width="1"/>'
        )
    for r in range(result.grid_height):
        y = _row_y(r)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )

    # Wiring polyline connecting consecutive nodes
    if len(result.pixels) >= 2:
        pts: List[str] = []
        for p in sorted(result.pixels, key=lambda px: px.pixel_id):
            pts.append(f"{_col_x(p.grid_col):.1f},{_row_y(p.grid_row):.1f}")
        parts.append(
            f'<polyline fill="none" stroke="#38bdf8" stroke-opacity="0.45" stroke-width="2" points="{" ".join(pts)}"/>'
        )

    # Pixel nodes
    for p in result.pixels:
        cx = _col_x(p.grid_col)
        cy = _row_y(p.grid_row)
        fill = "#f59e0b" if p.interpolated else "#22c55e"
        stroke = "#fef08a" if p.interpolated else "#dcfce7"
        node_num = p.pixel_id + 1
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5">'
            f"<title>Node {node_num} (theta={p.theta_deg:.1f} deg, y={p.y:.2f}, interp={p.interpolated})</title>"
            f"</circle>"
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 3.5:.1f}" fill="#0f172a" font-family="monospace" font-size="8" font-weight="bold" text-anchor="middle">{node_num}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def write_svg_file(
    output_path: Union[str, Path],
    result: SolveResult,
    title: str = "xLights Pixel Map",
) -> Path:
    """Write an SVG visualization to disk."""
    path = Path(output_path)
    svg_text = render_svg_diagram(result=result, title=title)
    path.write_text(svg_text, encoding="utf-8")
    return path
