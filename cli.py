"""Command-line interface for the zero-dependency xLights + Universal FPP Pixel Mapper.

Works with any hardware running FPP (Falcon Player):
- BeagleBone / PocketBeagle capes (`co-bbbStrings.json`: Falcon, Kulp, Hanson, etc.)
- Raspberry Pi pixel hats & direct GPIO (`co-pixelStrings.json`: `RPIWS281X`, `DPIPixels`)
- FPP Universe / Network controllers (`co-universes.json`: `DDP`, `E1.31` / sACN)

Supports:
1. `generate-fseq`: Generate calibration `.fseq` + FPP channel output JSON configs.
2. `solve`: Solve 360-degree cylindrical column or 2D net/matrix pixel maps from
   camera observation JSON files and export `.xmodel`, `.csv`, and `.svg`.
3. `simulate`: End-to-end synthetic multi-camera simulation for testing/verification.
4. `discover`: Zero-config "Light Up Everything" all-ports 23-slot DDP discovery mode.
5. `extract-video`: Extract pixel observations and auto-discovered FPP configs from
   a video file or raw RGB/PPM camera frames.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence

from codebook import CodebookConfig, SixColorCodebookConfig
from fpp_generator import (
    ControllerPortConfig,
    build_discovered_fpp_config_from_solve,
    build_discovered_kulp_config_from_solve,
    generate_discovery_all_ports_config,
    generate_fpp_discovery_all_ports_config,
    generate_fpp_outputs_json,
    generate_fpp_playlist_json,
    generate_kulp_outputs_json,
    stream_discovery_all_ports_ddp,
    write_calibration_fseq,
)
from solver import Observation2D, SolveResult, solve_cylinder_360, solve_matrix_2d
from video_extractor import (
    extract_observations_from_rgb_frames,
    load_video_frames,
    render_synthetic_calibration_video_frames,
)
from visualizer import render_ascii_preview, write_svg_file
from xlights_exporter import export_csv_string, write_xmodel_file


def load_observations_json(path: Path) -> List[Observation2D]:
    """Load camera observations from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("observations", data) if isinstance(data, dict) else data
    obs_list: List[Observation2D] = []
    for item in records:
        obs_list.append(
            Observation2D(
                pixel_id=int(item["pixel_id"]),
                u=float(item["u"]),
                v=float(item["v"]),
                view_angle_deg=float(item.get("view_angle_deg", 0.0)),
                confidence=float(item.get("confidence", 1.0)),
                is_buried_overlap=bool(item.get("is_buried_overlap", False)),
            )
        )
    return obs_list


def generate_synthetic_cylinder_observations(
    num_pixels: int = 100,
    radius: float = 1.0,
    turns: float = 5.0,
    height: float = 10.0,
    camera_angles_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
    drop_every: int = 0,
) -> List[Observation2D]:
    """Generate synthetic multi-view camera observations of a helical 360-degree column."""
    observations: List[Observation2D] = []
    for pid in range(num_pixels):
        if drop_every > 0 and (pid % drop_every == 0) and 0 < pid < num_pixels - 1:
            continue
        frac = pid / max(1, num_pixels - 1)
        true_theta_deg = (frac * turns * 360.0) % 360.0
        true_y = frac * height

        for cam_deg in camera_angles_deg:
            rel_deg = (true_theta_deg - cam_deg + 180.0) % 360.0 - 180.0
            # Pixel is visible on the front hemisphere of the cylinder if |rel_deg| <= 75 deg
            if abs(rel_deg) <= 75.0:
                u = radius * math.sin(math.radians(rel_deg))
                v = true_y
                conf = math.cos(math.radians(rel_deg))
                observations.append(
                    Observation2D(
                        pixel_id=pid,
                        u=u,
                        v=v,
                        view_angle_deg=cam_deg,
                        confidence=conf,
                    )
                )
    return observations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xlights-pixel-mapper",
        description="Zero-dependency 360 cylindrical column & 2D net pixel mapper for xLights + any FPP (Falcon Player) device",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. generate-fseq
    p_fseq = sub.add_parser("generate-fseq", help="Generate calibration FSEQ v2.0 and FPP output config")
    p_fseq.add_argument("--num-pixels", type=int, required=True, help="Total pixels in string/model")
    p_fseq.add_argument("--output-fseq", type=Path, required=True, help="Output .fseq file path")
    p_fseq.add_argument(
        "--output-fpp-json",
        "--output-kulp-json",
        dest="output_fpp_json",
        type=Path,
        default=None,
        help="Optional FPP output JSON path (co-bbbStrings / co-pixelStrings / co-universes)",
    )
    p_fseq.add_argument(
        "--target-type",
        choices=["bbb", "pi", "dpipixels", "ddp", "e131"],
        default="bbb",
        help="FPP output target type: bbb (BeagleBone/PocketBeagle), pi (RPIWS281X), dpipixels (DPIPixels), ddp, or e131",
    )
    p_fseq.add_argument("--start-channel", type=int, default=1, help="1-based start channel")
    p_fseq.add_argument("--port", type=int, default=1, help="Controller port/output number (1-based)")
    p_fseq.add_argument("--step-ms", type=int, default=250, help="Duration per calibration frame in ms")
    p_fseq.add_argument("--model-name", type=str, default="Column360", help="Model name")

    # 2. solve
    p_solve = sub.add_parser("solve", help="Solve pixel coordinates from observations JSON")
    p_solve.add_argument("--mode", choices=["cylinder_360", "matrix_2d"], default="cylinder_360")
    p_solve.add_argument("--observations", type=Path, required=True, help="Input JSON observations file")
    p_solve.add_argument("--num-pixels", type=int, required=True, help="Total number of pixels")
    p_solve.add_argument("--radius", type=float, default=1.0, help="Cylinder radius (for cylinder_360)")
    p_solve.add_argument("--grid-width", type=int, default=36, help="xLights CustomModel grid width")
    p_solve.add_argument("--grid-height", type=int, default=30, help="xLights CustomModel grid height")
    p_solve.add_argument("--model-name", type=str, default="Column360", help="xLights Model Name")
    p_solve.add_argument("--output-xmodel", type=Path, required=True, help="Output .xmodel path")
    p_solve.add_argument("--output-svg", type=Path, default=None, help="Optional SVG visualization path")
    p_solve.add_argument("--output-csv", type=Path, default=None, help="Optional CSV export path")
    p_solve.add_argument("--export-3d", action="store_true", help="Export 3D voxel CustomModel")
    p_solve.add_argument("--quiet", action="store_true", help="Suppress ASCII preview")

    # 3. simulate
    p_sim = sub.add_parser("simulate", help="Run synthetic 360 cylinder simulation and export artifacts")
    p_sim.add_argument("--num-pixels", type=int, default=72, help="Number of simulated pixels")
    p_sim.add_argument("--grid-width", type=int, default=24, help="Grid width")
    p_sim.add_argument("--grid-height", type=int, default=18, help="Grid height")
    p_sim.add_argument("--output-dir", type=Path, required=True, help="Directory for generated artifacts")
    p_sim.add_argument("--quiet", action="store_true", help="Suppress ASCII preview")

    # 4. discover
    p_disc = sub.add_parser(
        "discover",
        help="Zero-config 'Light Up Everything' all-ports 23-slot DDP discovery mode for any FPP controller",
    )
    p_disc.add_argument(
        "--controllers",
        type=str,
        default="192.168.1.50",
        help="Comma-separated list of FPP controller IPs/hosts (e.g. fpp.local,192.168.1.50)",
    )
    p_disc.add_argument("--num-ports", type=int, default=16, help="Number of output ports per controller")
    p_disc.add_argument("--max-pixels-per-port", type=int, default=1600, help="Max pixels per port (1600 @ 20fps WS281x FPP ceiling)")
    p_disc.add_argument(
        "--target-type",
        choices=["bbb", "pi", "dpipixels", "ddp", "e131"],
        default="bbb",
        help="FPP output target type: bbb, pi, dpipixels, ddp, or e131",
    )
    p_disc.add_argument(
        "--sub-type",
        "--board-type",
        dest="board_type",
        type=str,
        default="K16A-B",
        help="FPP cape/hat subType (e.g. K16A-B, F16-B, PiHat, DPIPixels-24)",
    )
    p_disc.add_argument(
        "--output-fpp-config",
        "--output-kulp-config",
        dest="output_fpp_config",
        type=Path,
        default=None,
        help="Output path for all-ports discovery FPP config JSON (co-bbbStrings / co-pixelStrings / co-universes)",
    )
    p_disc.add_argument("--dry-run", action="store_true", help="Generate packets without sending UDP socket traffic")

    # 5. extract-video
    p_ext = sub.add_parser(
        "extract-video",
        help="Extract pixel observations and auto-discovered FPP config from video or raw RGB frames",
    )
    p_ext.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Input video file (.mp4/.mov via ffmpeg) or directory of .ppm frames / .json frame bundle",
    )
    p_ext.add_argument("--fps", type=float, default=30.0, help="Camera frame rate in FPS")
    p_ext.add_argument(
        "--include-header",
        action="store_true",
        help="Decode 23-slot (controller_id, port_id, pixel_id) header",
    )
    p_ext.add_argument("--num-pixels", type=int, default=1600, help="Max pixels per port in codebook (1600 @ 20fps)")
    p_ext.add_argument("--view-angle-deg", type=float, default=0.0, help="Camera azimuth view angle in degrees")
    p_ext.add_argument(
        "--target-type",
        choices=["bbb", "pi", "dpipixels", "ddp", "e131"],
        default="bbb",
        help="FPP output target type: bbb, pi, dpipixels, ddp, or e131",
    )
    p_ext.add_argument(
        "--sub-type",
        "--board-type",
        dest="board_type",
        type=str,
        default="K16A-B",
        help="FPP cape/hat subType for auto-config",
    )
    p_ext.add_argument(
        "--output-observations",
        type=Path,
        required=True,
        help="Output observations JSON file path",
    )
    p_ext.add_argument(
        "--output-discovered-fpp-json",
        "--output-discovered-kulp-json",
        dest="output_discovered_fpp_json",
        type=Path,
        default=None,
        help="Optional output path for auto-discovered FPP config JSON and xmodel bindings",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-fseq":
        cfg = CodebookConfig(num_pixels=args.num_pixels)
        write_calibration_fseq(
            output_path=args.output_fseq,
            config=cfg,
            step_time_ms=args.step_ms,
            start_channel=args.start_channel,
        )
        if args.output_fpp_json is not None:
            port_cfg = ControllerPortConfig(
                port=args.port,
                start_channel=args.start_channel,
                pixel_count=args.num_pixels,
                model_name=args.model_name,
            )
            fpp_outputs = generate_fpp_outputs_json(
                [port_cfg],
                target_type=args.target_type,
                sub_type="K8-B",
            )
            payload = {
                "fppChannelOutputs": fpp_outputs,
                "kulpChannelOutputs": fpp_outputs,
                "fppPlaylist": generate_fpp_playlist_json(
                    playlist_name=f"Calibrate_{args.model_name}",
                    fseq_filename=args.output_fseq.name,
                ),
            }
            args.output_fpp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    if args.command == "solve":
        obs = load_observations_json(args.observations)
        if args.mode == "cylinder_360":
            res: SolveResult = solve_cylinder_360(
                observations=obs,
                num_pixels=args.num_pixels,
                radius=args.radius,
                grid_width=args.grid_width,
                grid_height=args.grid_height,
            )
        else:
            res = solve_matrix_2d(
                observations=obs,
                num_pixels=args.num_pixels,
                grid_width=args.grid_width,
                grid_height=args.grid_height,
            )

        write_xmodel_file(
            output_path=args.output_xmodel,
            result=res,
            model_name=args.model_name,
            export_3d=args.export_3d,
        )
        if args.output_svg is not None:
            write_svg_file(args.output_svg, res, title=args.model_name)
        if args.output_csv is not None:
            args.output_csv.write_text(export_csv_string(res), encoding="utf-8")
        if not args.quiet:
            print(render_ascii_preview(res))
        return 0

    if args.command == "simulate":
        out_dir: Path = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = CodebookConfig(num_pixels=args.num_pixels)
        write_calibration_fseq(out_dir / "calibration.fseq", cfg)
        obs = generate_synthetic_cylinder_observations(
            num_pixels=args.num_pixels,
            drop_every=7,
        )
        res = solve_cylinder_360(
            observations=obs,
            num_pixels=args.num_pixels,
            grid_width=args.grid_width,
            grid_height=args.grid_height,
        )
        write_xmodel_file(out_dir / "column_2d.xmodel", res, model_name="Column360_2D", export_3d=False)
        write_xmodel_file(out_dir / "column_3d.xmodel", res, model_name="Column360_3D", export_3d=True)
        write_svg_file(out_dir / "column_map.svg", res, title="Column360")
        (out_dir / "column_map.csv").write_text(export_csv_string(res), encoding="utf-8")
        if not args.quiet:
            print(render_ascii_preview(res))
        return 0

    if args.command == "discover":
        controller_ips = [ip.strip() for ip in args.controllers.split(",") if ip.strip()]
        fpp_cfg = generate_fpp_discovery_all_ports_config(
            num_ports=args.num_ports,
            max_pixels_per_port=args.max_pixels_per_port,
            target_type=args.target_type,
            sub_type=args.board_type,
            unicast_address=controller_ips[0] if controller_ips else "192.168.1.50",
        )
        if args.output_fpp_config is not None:
            args.output_fpp_config.write_text(json.dumps(fpp_cfg, indent=2), encoding="utf-8")
        stream_discovery_all_ports_ddp(
            controller_ips=controller_ips,
            num_ports_per_controller=args.num_ports,
            max_pixels_per_port=args.max_pixels_per_port,
            dry_run=args.dry_run,
        )
        return 0

    if args.command == "extract-video":
        if args.video is not None:
            frames, det_fps = load_video_frames(args.video, fps=args.fps)
        else:
            det_fps = float(args.fps)
            default_spots = [
                {"x": 20, "y": 20, "controller_id": 1, "port_id": 2, "pixel_id": 0},
                {"x": 50, "y": 40, "controller_id": 1, "port_id": 2, "pixel_id": 49},
                {"x": 80, "y": 60, "controller_id": 1, "port_id": 5, "pixel_id": 99},
            ]
            frames = render_synthetic_calibration_video_frames(
                spots_spec=default_spots,
                fps=int(round(det_fps)),
                include_header=args.include_header,
                num_pixels=args.num_pixels,
            )

        cfg = SixColorCodebookConfig(
            num_pixels=args.num_pixels,
            include_controller_port_header=args.include_header,
        )
        ext_res = extract_observations_from_rgb_frames(
            frames=frames,
            config=cfg,
            fps=det_fps,
            include_header=args.include_header,
            num_pixels=args.num_pixels,
            view_angle_deg=args.view_angle_deg,
        )

        obs_payload = {
            "t_zero_frame": ext_res.t_zero_frame,
            "fps": ext_res.fps,
            "frames_per_state": ext_res.frames_per_state,
            "total_states": ext_res.total_states,
            "observations": [r.to_dict() for r in ext_res.records],
        }
        args.output_observations.write_text(json.dumps(obs_payload, indent=2), encoding="utf-8")

        if args.output_discovered_fpp_json is not None:
            discovered_fpp = build_discovered_fpp_config_from_solve(
                discovered_observations=[r.to_dict() for r in ext_res.records],
                target_type=args.target_type,
                sub_type=args.board_type,
            )
            serializable_fpp = {
                "target_type": args.target_type,
                "fpp_config": discovered_fpp["fpp_config"],
                "kulp_config": discovered_fpp["kulp_config"],
                "xmodel_bindings": discovered_fpp["xmodel_bindings"],
            }
            args.output_discovered_fpp_json.write_text(
                json.dumps(serializable_fpp, indent=2), encoding="utf-8"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
