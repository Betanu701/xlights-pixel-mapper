"""xLights `.xmodel` and CustomModel exporter for 2D nets and 3D cylindrical columns.

Generates valid XML `.xmodel` files (both 2D unrolled CustomModel grids and 3D voxel
CustomModel grids for xLights 3D view) plus JSON/CSV reports using only Python's
standard library.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import xml.etree.ElementTree as ET

from solver import (
    MappedPixel,
    PIXEL_STATUS_HIDDEN_NULL_SPLICE,
    SolveResult,
)


def format_custom_model_2d_string(result: SolveResult) -> str:
    """Format a 2D `CustomModel` string for xLights (`;` separates rows, `,` separates cols)."""
    grid = result.to_grid()
    row_strs: List[str] = []
    for row in grid:
        row_strs.append(",".join(str(cell) if cell is not None else "" for cell in row))
    return ";".join(row_strs)


def format_custom_model_3d_string(
    result: SolveResult,
    depth: Optional[int] = None,
) -> str:
    """Format a 3D `CustomModel` string for xLights (`|` separates depth layers, `;` rows, `,` cols)."""
    w = result.grid_width
    h = result.grid_height
    d = depth if depth is not None else (w if result.mode == "cylinder_360" else 1)
    d = max(1, d)

    # 3D voxel grid: layers[z][row][col]
    voxels: List[List[List[Optional[int]]]] = [
        [[None for _ in range(w)] for _ in range(h)] for _ in range(d)
    ]

    xs = [p.x for p in result.pixels]
    ys = [p.y for p in result.pixels]
    zs = [p.z for p in result.pixels]
    min_x, max_x = (min(xs), max(xs)) if xs else (0.0, 1.0)
    min_y, max_y = (min(ys), max(ys)) if ys else (0.0, 1.0)
    min_z, max_z = (min(zs), max(zs)) if zs else (0.0, 1.0)
    span_x = max(1e-9, max_x - min_x)
    span_y = max(1e-9, max_y - min_y)
    span_z = max(1e-9, max_z - min_z)

    occupied = set()
    active_pixels = [
        p for p in result.pixels if p.status != PIXEL_STATUS_HIDDEN_NULL_SPLICE
    ]
    for p in sorted(active_pixels, key=lambda px: (px.interpolated, -px.confidence, px.pixel_id)):
        cx = int(round(((p.x - min_x) / span_x) * (w - 1))) if w > 1 else 0
        ry = int(round((1.0 - (p.y - min_y) / span_y) * (h - 1))) if h > 1 else 0
        lz = int(round((1.0 - (p.z - min_z) / span_z) * (d - 1))) if d > 1 else 0
        cx = max(0, min(w - 1, cx))
        ry = max(0, min(h - 1, ry))
        lz = max(0, min(d - 1, lz))

        if (lz, ry, cx) not in occupied:
            voxels[lz][ry][cx] = p.pixel_id + 1
            occupied.add((lz, ry, cx))
        else:
            # Find nearest available voxel in 3D neighborhood
            placed = False
            max_rad = max(w, h, d)
            for rad in range(1, max_rad + 1):
                for dz in range(-rad, rad + 1):
                    for dr in range(-rad, rad + 1):
                        for dc in range(-rad, rad + 1):
                            if max(abs(dz), abs(dr), abs(dc)) != rad:
                                continue
                            nlz, nry, ncx = lz + dz, ry + dr, cx + dc
                            if (
                                0 <= nlz < d
                                and 0 <= nry < h
                                and 0 <= ncx < w
                                and (nlz, nry, ncx) not in occupied
                            ):
                                voxels[nlz][nry][ncx] = p.pixel_id + 1
                                occupied.add((nlz, nry, ncx))
                                placed = True
                                break
                        if placed:
                            break
                    if placed:
                        break
                if placed:
                    break

    layer_strs: List[str] = []
    for layer in voxels:
        row_strs = [
            ",".join(str(cell) if cell is not None else "" for cell in row)
            for row in layer
        ]
        layer_strs.append(";".join(row_strs))
    return "|".join(layer_strs)


def build_xmodel_xml(
    result: SolveResult,
    model_name: str = "MappedPixelModel",
    start_channel: str = "1",
    controller_port: int = 1,
    protocol: str = "ws2811",
    export_3d: bool = False,
) -> str:
    """Generate an xLights `.xmodel` XML document string."""
    attrs: Dict[str, str] = {
        "name": model_name,
        "DisplayAs": "Custom",
        "StringType": "RGB Nodes",
        "Transparency": "0",
        "PixelSize": "2",
        "Antialias": "1",
        "StrandNames": "",
        "NodeNames": "",
        "parm1": str(result.grid_width),
        "parm2": str(result.grid_height),
        "Depth": str(result.grid_width if (export_3d and result.mode == "cylinder_360") else 1),
        "CustomModel": (
            format_custom_model_3d_string(result)
            if export_3d
            else format_custom_model_2d_string(result)
        ),
        "StartChannel": str(start_channel),
        "ControllerProtocol": protocol,
        "ControllerPort": str(controller_port),
        "LayoutGroup": "Default",
    }

    root = ET.Element("custommodel", attrs)

    # Include SubModels for 360 cylinder quadrants (Front, Right, Back, Left),
    # excluding HIDDEN_NULL_SPLICE pixels and placing them in Null_Splice_Pixels instead.
    if result.mode == "cylinder_360":
        quadrants = [
            ("Front_90", -45.0, 45.0),
            ("Right_90", 45.0, 135.0),
            ("Back_90", 135.0, 225.0),
            ("Left_90", 225.0, 315.0),
        ]
        for q_name, start_deg, end_deg in quadrants:
            nodes: List[int] = []
            for p in result.pixels:
                if p.status == PIXEL_STATUS_HIDDEN_NULL_SPLICE:
                    continue
                # Normalize angle relative to start_deg
                rel = (p.theta_deg - start_deg) % 360.0
                span = (end_deg - start_deg) % 360.0
                if rel < span:
                    nodes.append(p.pixel_id + 1)
            if nodes:
                ET.SubElement(
                    root,
                    "subModel",
                    {
                        "name": q_name,
                        "layout": "horizontal",
                        "type": "ranges",
                        "line0": ",".join(str(n) for n in sorted(nodes)),
                    },
                )

    null_nodes = sorted(
        p.pixel_id + 1
        for p in result.pixels
        if p.status == PIXEL_STATUS_HIDDEN_NULL_SPLICE
    )
    if null_nodes:
        ET.SubElement(
            root,
            "subModel",
            {
                "name": "Null_Splice_Pixels",
                "layout": "horizontal",
                "type": "ranges",
                "line0": ",".join(str(n) for n in null_nodes),
            },
        )

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return xml_bytes.decode("utf-8")


def write_xmodel_file(
    output_path: Union[str, Path],
    result: SolveResult,
    model_name: str = "MappedPixelModel",
    start_channel: str = "1",
    controller_port: int = 1,
    export_3d: bool = False,
) -> Path:
    """Write an `.xmodel` file to disk."""
    path = Path(output_path)
    xml_content = build_xmodel_xml(
        result=result,
        model_name=model_name,
        start_channel=start_channel,
        controller_port=controller_port,
        export_3d=export_3d,
    )
    path.write_text(xml_content, encoding="utf-8")
    return path


def export_csv_string(result: SolveResult) -> str:
    """Export solved pixel coordinates to a CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "pixel_id",
            "xlights_node",
            "x",
            "y",
            "z",
            "theta_deg",
            "net_x",
            "net_y",
            "grid_col",
            "grid_row",
            "interpolated",
            "confidence",
            "status",
        ]
    )
    for p in result.pixels:
        writer.writerow(
            [
                p.pixel_id,
                p.pixel_id + 1,
                f"{p.x:.4f}",
                f"{p.y:.4f}",
                f"{p.z:.4f}",
                f"{p.theta_deg:.2f}",
                f"{p.net_x:.4f}",
                f"{p.net_y:.4f}",
                p.grid_col,
                p.grid_row,
                int(p.interpolated),
                f"{p.confidence:.4f}",
                p.status,
            ]
        )
    return buf.getvalue()
