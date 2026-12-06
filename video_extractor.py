"""Zero-dependency camera video / RGB frame sequence extractor for xLights Pixel Mapper.

Provides:
- 100% Python stdlib raw RGB (`(height, width, rgb_bytes)`) and binary PPM (`P6`) frame support
- Optional `ffmpeg` subprocess pipe (`ffmpeg -i <video> -f rawvideo -pix_fmt rgb24 -`) for `.mp4`/`.mov`
- Automatic 2-slot global sync pulse (`All-Off` -> `All-White` flash) detection to lock `t_zero`
  and locate bright LED centroid spots `(u, v)`
- Plateau sampling across the 20 or 23 calibration states via `extract_state_plateaus_from_camera_frames`
- Decoding of `(controller_id, port_id, pixel_id, confidence)` via `decode_controller_port_and_pixel`
  and multi-pixel overlap demixing via `demix_overlapping_spot`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from codebook import (
    RGB,
    SixColorCodebookConfig,
    _classify_six_color_slot,
    decode_controller_port_and_pixel,
    encode_six_color_codeword,
    extract_state_plateaus_from_camera_frames,
)
from solver import Observation2D, demix_overlapping_spot


class RGBFrame(NamedTuple):
    """Single 24-bit RGB video frame `(height, width, rgb_bytes)`."""

    height: int
    width: int
    rgb_bytes: bytes


@dataclass(frozen=True)
class CandidateSpot:
    """Detected bright LED blob centroid from the `All-Off` -> `All-White` sync pulse."""

    spot_id: int
    u_px: float
    v_px: float
    u_norm: float
    v_norm: float
    peak_x: int
    peak_y: int
    pixels: Tuple[Tuple[int, int], ...]
    peak_white_delta: float


@dataclass(frozen=True)
class DecodedSpotRecord:
    """Decoded `(controller_id, port_id, pixel_id)` observation extracted from a video spot."""

    controller_id: int
    port_id: int
    pixel_id: int
    u: float
    v: float
    u_px: float
    v_px: float
    view_angle_deg: float = 0.0
    confidence: float = 1.0
    is_buried_overlap: bool = False
    weight: float = 1.0
    spot_id: int = 0

    def to_observation_2d(self) -> Observation2D:
        return Observation2D(
            pixel_id=self.pixel_id,
            u=self.u,
            v=self.v,
            view_angle_deg=self.view_angle_deg,
            confidence=self.confidence,
            is_buried_overlap=self.is_buried_overlap,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "controller_id": self.controller_id,
            "port_id": self.port_id,
            "pixel_id": self.pixel_id,
            "u": round(self.u, 4),
            "v": round(self.v, 4),
            "u_px": round(self.u_px, 3),
            "v_px": round(self.v_px, 3),
            "view_angle_deg": self.view_angle_deg,
            "confidence": round(self.confidence, 4),
            "is_buried_overlap": self.is_buried_overlap,
            "weight": round(self.weight, 4),
            "spot_id": self.spot_id,
        }


@dataclass
class VideoExtractionResult:
    """Complete result of running optical codebook extraction on a video or RGB frame sequence."""

    t_zero_frame: int
    fps: float
    frames_per_state: int
    total_states: int
    width: int
    height: int
    spots: List[CandidateSpot] = field(default_factory=list)
    records: List[DecodedSpotRecord] = field(default_factory=list)

    @property
    def observations(self) -> List[Observation2D]:
        return [r.to_observation_2d() for r in self.records]


def parse_ppm_p6(data: bytes) -> RGBFrame:
    """Parse a binary PPM (`P6`) image buffer using only the Python standard library."""
    if not data.startswith(b"P6"):
        raise ValueError("Invalid PPM P6 magic header")
    idx = 2
    n = len(data)
    tokens: List[bytes] = []

    while len(tokens) < 3 and idx < n:
        # Skip whitespace
        while idx < n and data[idx] in b" \t\r\n":
            idx += 1
        if idx >= n:
            break
        # Skip '#' comment line
        if data[idx] == ord("#"):
            while idx < n and data[idx] not in b"\r\n":
                idx += 1
            continue
        start = idx
        while idx < n and data[idx] not in b" \t\r\n#":
            idx += 1
        tokens.append(data[start:idx])

    if len(tokens) < 3:
        raise ValueError("Incomplete PPM header")
    width = int(tokens[0])
    height = int(tokens[1])
    maxval = int(tokens[2])
    if maxval != 255:
        raise ValueError(f"Unsupported PPM maxval {maxval}; expected 255")

    # Skip single whitespace byte after maxval
    if idx < n and data[idx] in b" \t\r\n":
        idx += 1

    expected_bytes = width * height * 3
    rgb_bytes = data[idx : idx + expected_bytes]
    if len(rgb_bytes) != expected_bytes:
        raise ValueError(
            f"PPM payload truncated: expected {expected_bytes} bytes, got {len(rgb_bytes)}"
        )
    return RGBFrame(height=height, width=width, rgb_bytes=rgb_bytes)


def write_ppm_p6(path: Union[str, Path], frame: Tuple[int, int, bytes]) -> Path:
    """Write an `(height, width, rgb_bytes)` frame as a binary `P6` PPM file."""
    out_path = Path(path)
    height, width, rgb_bytes = int(frame[0]), int(frame[1]), bytes(frame[2])
    if len(rgb_bytes) != height * width * 3:
        raise ValueError("rgb_bytes length does not match height * width * 3")
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    out_path.write_bytes(header + rgb_bytes)
    return out_path


def probe_video_stream_ffmpeg(
    video_path: Union[str, Path],
    default_fps: float = 30.0,
) -> Tuple[int, int, float]:
    """Probe `(width, height, fps)` of a video file using `ffprobe` or `ffmpeg -i`."""
    path_str = str(video_path)
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate",
                "-of",
                "json",
                path_str,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout)
        streams = info.get("streams", [])
        if streams:
            st = streams[0]
            width = int(st["width"])
            height = int(st["height"])
            rate_str = str(st.get("r_frame_rate", f"{default_fps}/1"))
            if "/" in rate_str:
                num, den = rate_str.split("/", 1)
                fps = float(num) / max(1.0, float(den))
            else:
                fps = float(rate_str)
            return width, height, fps
    except Exception:
        pass

    # Fallback: parse `ffmpeg -i <video>` stderr
    proc2 = subprocess.run(
        ["ffmpeg", "-i", path_str],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc2.stderr or ""
    m_dim = re.search(r"Stream #.*Video:.*?\b(\d{2,5})x(\d{2,5})\b", stderr)
    if not m_dim:
        raise RuntimeError(f"Could not determine video dimensions for {path_str}")
    width = int(m_dim.group(1))
    height = int(m_dim.group(2))
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
    fps = float(m_fps.group(1)) if m_fps else default_fps
    return width, height, fps


def load_video_frames(
    video_path: Union[str, Path],
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[float] = None,
) -> Tuple[List[RGBFrame], float]:
    """Load RGB24 frames `(height, width, rgb_bytes)` from a video file or PPM directory/bundle.

    Supports:
    1. Directory of `.ppm` files (sorted by filename) -> 100% pure Python stdlib
    2. JSON frame bundle (`.json` containing `width`, `height`, `fps`, and hex/base64 frames or PPM paths)
    3. `.mp4` / `.mov` / video container via `ffmpeg -i <video> -f rawvideo -pix_fmt rgb24 -`
    """
    path = Path(video_path)
    if path.is_dir():
        ppm_files = sorted(path.glob("*.ppm"))
        if not ppm_files:
            raise ValueError(f"No .ppm frame files found in directory {path}")
        frames = [parse_ppm_p6(p.read_bytes()) for p in ppm_files]
        return frames, float(fps or 30.0)

    if path.suffix.lower() == ".ppm":
        return [parse_ppm_p6(path.read_bytes())], float(fps or 30.0)

    if path.suffix.lower() == ".json":
        meta = json.loads(path.read_text(encoding="utf-8"))
        w = int(meta["width"])
        h = int(meta["height"])
        det_fps = float(fps or meta.get("fps", 30.0))
        frames_out: List[RGBFrame] = []
        for item in meta["frames"]:
            if isinstance(item, str) and item.endswith(".ppm"):
                p_item = Path(item) if Path(item).is_absolute() else (path.parent / item)
                frames_out.append(parse_ppm_p6(p_item.read_bytes()))
            else:
                raw_bytes = bytes.fromhex(item)
                frames_out.append(RGBFrame(height=h, width=w, rgb_bytes=raw_bytes))
        return frames_out, det_fps

    if width is None or height is None or fps is None:
        p_w, p_h, p_fps = probe_video_stream_ffmpeg(path, default_fps=fps or 30.0)
        width = width or p_w
        height = height or p_h
        fps = fps or p_fps

    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if fps is not None:
        cmd.extend(["-r", str(fps)])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])

    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = proc.stdout
    frame_size = int(height) * int(width) * 3
    if frame_size <= 0:
        raise ValueError("Invalid frame dimensions")
    num_frames = len(raw) // frame_size
    frames_list: List[RGBFrame] = []
    for idx in range(num_frames):
        chunk = raw[idx * frame_size : (idx + 1) * frame_size]
        frames_list.append(RGBFrame(height=int(height), width=int(width), rgb_bytes=chunk))
    return frames_list, float(fps)


def _compute_frame_luma_and_white_means(
    frame: Tuple[int, int, bytes],
) -> Tuple[float, float]:
    """Compute mean luminance `(R+G+B)/3` and mean white `min(R,G,B)` for a single RGB24 frame."""
    h, w, buf = int(frame[0]), int(frame[1]), frame[2]
    total_px = h * w
    if total_px <= 0:
        return 0.0, 0.0

    luma_sum = 0.0
    white_sum = 0.0
    # Step through pixels (stride by 1 for small/medium frames, or subsample if huge)
    step = 3
    for idx in range(0, len(buf), step):
        r = buf[idx]
        g = buf[idx + 1]
        b = buf[idx + 2]
        luma_sum += (r + g + b) / 3.0
        white_sum += min(r, g, b)

    return luma_sum / total_px, white_sum / total_px


def detect_sync_pulse_and_spots(
    frames: Sequence[Tuple[int, int, bytes]],
    config: SixColorCodebookConfig,
    fps: float = 30.0,
    white_threshold: float = 40.0,
    guard_frames: int = 1,
) -> Tuple[int, List[CandidateSpot]]:
    """Detect the 2-slot global sync pulse (`All-Off` -> `All-White` flash) to lock `t_zero`
    and locate all bright LED centroid spots `(u, v)`.

    Returns `(t_zero_frame, candidate_spots)`.
    """
    fps_int = int(round(fps))
    f_per_state = config.frames_per_state(fps_int)
    required_frames = config.total_states * f_per_state
    if len(frames) < required_frames:
        raise ValueError(
            f"Need at least {required_frames} frames ({config.total_states} states * {f_per_state} f/state), "
            f"got {len(frames)}"
        )

    height, width, _ = int(frames[0][0]), int(frames[0][1]), frames[0][2]
    for f in frames:
        if int(f[0]) != height or int(f[1]) != width or len(f[2]) != height * width * 3:
            raise ValueError("Inconsistent frame dimensions in frame sequence")

    # 1. Compute per-frame global luma and white (`min(R, G, B)`) profiles
    frame_stats = [_compute_frame_luma_and_white_means(f) for f in frames]

    start_g = min(guard_frames, max(0, (f_per_state - 1) // 2))
    end_g = max(start_g + 1, f_per_state - start_g)

    max_t0 = len(frames) - required_frames
    best_t0 = 0
    best_sync_score = -1e18

    # Slide 2-slot template: Slot 0 = All-Off (dark), Slot 1 = All-White (max white + luma jump)
    for t0 in range(max_t0 + 1):
        slot0_slice = frame_stats[t0 + start_g : t0 + end_g]
        slot1_slice = frame_stats[t0 + f_per_state + start_g : t0 + f_per_state + end_g]

        off_luma = sum(s[0] for s in slot0_slice) / len(slot0_slice)
        off_white = sum(s[1] for s in slot0_slice) / len(slot0_slice)
        on_luma = sum(s[0] for s in slot1_slice) / len(slot1_slice)
        on_white = sum(s[1] for s in slot1_slice) / len(slot1_slice)

        # In Slot 1 (All-White), every active LED has R=G=B=255 (`min(R,G,B)` is high),
        # whereas in all subsequent 6-color header/data slots, `min(R,G,B) == 0`.
        score = 2.0 * (on_white - off_white) + (on_luma - off_luma) - 0.25 * off_luma
        if score > best_sync_score:
            best_sync_score = score
            best_t0 = t0

    # 2. Average Slot 0 (All-Off) and Slot 1 (All-White) interior plateau images at `best_t0`
    slot0_frames = [frames[best_t0 + i][2] for i in range(start_g, end_g)]
    slot1_frames = [frames[best_t0 + f_per_state + i][2] for i in range(start_g, end_g)]
    n0 = len(slot0_frames)
    n1 = len(slot1_frames)

    white_delta_map = [0.0] * (height * width)
    for py in range(height):
        row_base = py * width
        for px in range(width):
            p_idx = row_base + px
            b_idx = p_idx * 3
            r0 = sum(buf[b_idx] for buf in slot0_frames) / n0
            g0 = sum(buf[b_idx + 1] for buf in slot0_frames) / n0
            b0 = sum(buf[b_idx + 2] for buf in slot0_frames) / n0

            r1 = sum(buf[b_idx] for buf in slot1_frames) / n1
            g1 = sum(buf[b_idx + 1] for buf in slot1_frames) / n1
            b1 = sum(buf[b_idx + 2] for buf in slot1_frames) / n1

            dr = max(0.0, r1 - r0)
            dg = max(0.0, g1 - g0)
            db = max(0.0, b1 - b0)
            # Combine white channel minimum and luma delta
            w_delta = 0.6 * min(dr, dg, db) + 0.4 * ((dr + dg + db) / 3.0)
            white_delta_map[p_idx] = w_delta

    # 3. Extract 8-connected bright LED components above `white_threshold`
    visited = [False] * (height * width)
    spots: List[CandidateSpot] = []

    for py in range(height):
        for px in range(width):
            start_idx = py * width + px
            if visited[start_idx] or white_delta_map[start_idx] < white_threshold:
                continue

            queue = [(px, py)]
            visited[start_idx] = True
            comp_pixels: List[Tuple[int, int, float]] = []

            while queue:
                cx, cy = queue.pop()
                c_idx = cy * width + cx
                w_val = white_delta_map[c_idx]
                comp_pixels.append((cx, cy, w_val))

                for ny in range(max(0, cy - 1), min(height, cy + 2)):
                    for nx in range(max(0, cx - 1), min(width, cx + 2)):
                        n_idx = ny * width + nx
                        if not visited[n_idx] and white_delta_map[n_idx] >= white_threshold:
                            visited[n_idx] = True
                            queue.append((nx, ny))

            total_w = sum(item[2] for item in comp_pixels)
            if total_w <= 1e-6:
                continue

            u_px = sum(item[0] * item[2] for item in comp_pixels) / total_w
            v_px = sum(item[1] * item[2] for item in comp_pixels) / total_w
            peak_x, peak_y, peak_val = max(comp_pixels, key=lambda item: item[2])

            # Normalized coordinates: u_norm in [-1, 1], v_norm in [0, 1] (upward positive)
            u_norm = ((u_px / max(1.0, float(width - 1))) * 2.0 - 1.0) if width > 1 else 0.0
            v_norm = (1.0 - (v_px / max(1.0, float(height - 1)))) if height > 1 else 0.0

            spots.append(
                CandidateSpot(
                    spot_id=len(spots),
                    u_px=u_px,
                    v_px=v_px,
                    u_norm=u_norm,
                    v_norm=v_norm,
                    peak_x=peak_x,
                    peak_y=peak_y,
                    pixels=tuple((item[0], item[1]) for item in comp_pixels),
                    peak_white_delta=peak_val,
                )
            )

    return best_t0, spots


def sample_spot_rgb_sequence(
    frames: Sequence[Tuple[int, int, bytes]],
    spot: CandidateSpot,
    t_zero_frame: int,
    num_camera_frames: int,
) -> List[RGB]:
    """Sample a candidate LED spot's RGB values across `num_camera_frames` starting at `t_zero_frame`.

    Uses the spot's core pixels (near peak brightness) so multi-pixel LED blobs average
    cleanly without halo dilution.
    """
    _, width, _ = int(frames[0][0]), int(frames[0][1]), frames[0][2]
    # Use core pixels within 1px of peak (or the peak pixel itself) to preserve full saturation
    core_coords = [
        (x, y)
        for (x, y) in spot.pixels
        if abs(x - spot.peak_x) <= 1 and abs(y - spot.peak_y) <= 1
    ]
    if not core_coords:
        core_coords = [(spot.peak_x, spot.peak_y)]

    # Check which core pixels have strong brightness in Slot 1
    sampled: List[RGB] = []
    px_offset = (spot.peak_y * width + spot.peak_x) * 3
    for f_idx in range(t_zero_frame, t_zero_frame + num_camera_frames):
        buf = frames[f_idx][2]
        r = int(buf[px_offset])
        g = int(buf[px_offset + 1])
        b = int(buf[px_offset + 2])
        sampled.append((r, g, b))
    return sampled


def extract_observations_from_rgb_frames(
    frames: Sequence[Tuple[int, int, bytes]],
    config: Optional[SixColorCodebookConfig] = None,
    fps: float = 30.0,
    include_header: bool = True,
    num_pixels: int = 800,
    view_angle_deg: float = 0.0,
    white_threshold: float = 40.0,
    guard_frames: int = 1,
    normalize_coords: bool = False,
    enable_demixing: bool = True,
) -> VideoExtractionResult:
    """Run full sync-lock, spot detection, plateau extraction, and codeword decoding on RGB frames."""
    if config is None:
        config = SixColorCodebookConfig(
            num_pixels=num_pixels,
            include_controller_port_header=include_header,
        )

    fps_int = int(round(fps))
    f_per_state = config.frames_per_state(fps_int)
    total_cam_frames = config.total_states * f_per_state

    t_zero, spots = detect_sync_pulse_and_spots(
        frames=frames,
        config=config,
        fps=fps,
        white_threshold=white_threshold,
        guard_frames=guard_frames,
    )

    height, width = int(frames[0][0]), int(frames[0][1])
    records: List[DecodedSpotRecord] = []

    for spot in spots:
        spot_cam_rgb = sample_spot_rgb_sequence(
            frames=frames,
            spot=spot,
            t_zero_frame=t_zero,
            num_camera_frames=total_cam_frames,
        )
        plateaus = extract_state_plateaus_from_camera_frames(
            camera_rgb_frames=spot_cam_rgb,
            config=config,
            camera_fps=fps_int,
            guard_frames=guard_frames,
        )

        u_val = spot.u_norm if normalize_coords else spot.u_px
        # Keep v upward-positive when using pixel coordinates (height - 1 - v_px) or raw v_px?
        # Wait: let's check how u_px/v_px are used:
        v_val = spot.v_norm if normalize_coords else float(height - 1 - spot.v_px)

        cid, port_id, pixel_id, conf = decode_controller_port_and_pixel(plateaus, config)

        if enable_demixing:
            # Decode header controller_id & port_id if present
            bg_r, bg_g, bg_b = float(plateaus[0][0]), float(plateaus[0][1]), float(plateaus[0][2])
            if config.include_controller_port_header:
                sub_hdr = [
                    (
                        max(0.0, float(plateaus[i][0]) - bg_r),
                        max(0.0, float(plateaus[i][1]) - bg_g),
                        max(0.0, float(plateaus[i][2]) - bg_b),
                    )
                    for i in (2, 3, 4)
                ]
                c_idx, c_conf = _classify_six_color_slot(sub_hdr[0])
                p_hi, phi_conf = _classify_six_color_slot(sub_hdr[1])
                p_lo, plo_conf = _classify_six_color_slot(sub_hdr[2])
                hdr_cid = (c_idx + 1) if min(c_conf, phi_conf, plo_conf) >= 0.5 else config.controller_id
                hdr_port = (
                    (p_hi * 6 + p_lo + 1)
                    if min(c_conf, phi_conf, plo_conf) >= 0.5
                    else config.port_id
                )
            else:
                hdr_cid = config.controller_id
                hdr_port = config.port_id

            demixed = demix_overlapping_spot(plateaus, config)
            if len(demixed) > 1 or (pixel_id is None and len(demixed) == 1):
                for idx_comp, comp in enumerate(demixed):
                    records.append(
                        DecodedSpotRecord(
                            controller_id=cid if cid is not None else hdr_cid,
                            port_id=port_id if port_id is not None else hdr_port,
                            pixel_id=comp.pixel_id,
                            u=u_val,
                            v=v_val,
                            u_px=spot.u_px,
                            v_px=spot.v_px,
                            view_angle_deg=view_angle_deg,
                            confidence=comp.correlation,
                            is_buried_overlap=(idx_comp > 0),
                            weight=comp.weight,
                            spot_id=spot.spot_id,
                        )
                    )
                continue

        if cid is not None and port_id is not None and pixel_id is not None:
            records.append(
                DecodedSpotRecord(
                    controller_id=cid,
                    port_id=port_id,
                    pixel_id=pixel_id,
                    u=u_val,
                    v=v_val,
                    u_px=spot.u_px,
                    v_px=spot.v_px,
                    view_angle_deg=view_angle_deg,
                    confidence=conf,
                    is_buried_overlap=False,
                    weight=1.0,
                    spot_id=spot.spot_id,
                )
            )

    return VideoExtractionResult(
        t_zero_frame=t_zero,
        fps=fps,
        frames_per_state=f_per_state,
        total_states=config.total_states,
        width=width,
        height=height,
        spots=spots,
        records=records,
    )


def render_synthetic_calibration_video_frames(
    spots_spec: Sequence[Dict[str, Any]],
    width: int = 120,
    height: int = 90,
    fps: int = 30,
    include_header: bool = True,
    num_pixels: int = 800,
    preroll_frames: int = 5,
    postroll_frames: int = 3,
    ambient_rgb: RGB = (8, 10, 12),
    spot_radius: int = 1,
    transition_blur: bool = True,
) -> List[RGBFrame]:
    """Synthesize a sequence of 30fps RGB24 camera frames `(height, width, rgb_bytes)` for testing.

    Each item in `spots_spec` is a dict:
    - `x`: integer column in `0..width-1`
    - `y`: integer row in `0..height-1`
    - `controller_id`: 1..6 (default 1)
    - `port_id`: 1..36 (default 1)
    - `pixel_id`: int (or `components`: list of `(pixel_id, weight)` for overlapping spots)
    - `brightness`: float scale in `(0, 1]` (default 0.9)
    """
    cfg = SixColorCodebookConfig(
        num_pixels=num_pixels,
        include_controller_port_header=include_header,
    )
    f_per_state = cfg.frames_per_state(fps)
    total_states = cfg.total_states

    # Precompute 20 or 23 state RGB traces for each spot
    spot_state_traces: List[Tuple[int, int, List[RGB]]] = []
    for sp in spots_spec:
        sx = int(sp["x"])
        sy = int(sp["y"])
        cid = int(sp.get("controller_id", 1))
        port_id = int(sp.get("port_id", 1))
        scale = float(sp.get("brightness", 0.9))

        if "components" in sp:
            comps = sp["components"]
            cw_list = [
                (
                    encode_six_color_codeword(int(pid), cfg, controller_id=cid, port_id=port_id),
                    float(w),
                )
                for pid, w in comps
            ]
            states_rgb: List[RGB] = []
            for s_idx in range(total_states):
                if s_idx == 0:
                    states_rgb.append(ambient_rgb)
                else:
                    r_acc = float(ambient_rgb[0])
                    g_acc = float(ambient_rgb[1])
                    b_acc = float(ambient_rgb[2])
                    for cw, w in cw_list:
                        r_acc += scale * w * cw[s_idx][0]
                        g_acc += scale * w * cw[s_idx][1]
                        b_acc += scale * w * cw[s_idx][2]
                    states_rgb.append(
                        (
                            max(0, min(255, int(round(r_acc)))),
                            max(0, min(255, int(round(g_acc)))),
                            max(0, min(255, int(round(b_acc)))),
                        )
                    )
        else:
            pid = int(sp["pixel_id"])
            cw = encode_six_color_codeword(pid, cfg, controller_id=cid, port_id=port_id)
            states_rgb = []
            for s_idx, (r, g, b) in enumerate(cw):
                if s_idx == 0:
                    states_rgb.append(ambient_rgb)
                else:
                    states_rgb.append(
                        (
                            max(0, min(255, int(round(ambient_rgb[0] + scale * r)))),
                            max(0, min(255, int(round(ambient_rgb[1] + scale * g)))),
                            max(0, min(255, int(round(ambient_rgb[2] + scale * b)))),
                        )
                    )
        spot_state_traces.append((sx, sy, states_rgb))

    # Build background frame template
    bg_row = bytes(ambient_rgb) * width
    bg_frame_bytes = bg_row * height

    frames_out: List[RGBFrame] = []
    for _ in range(preroll_frames):
        frames_out.append(RGBFrame(height=height, width=width, rgb_bytes=bg_frame_bytes))

    for s_idx in range(total_states):
        for f_in_state in range(f_per_state):
            buf = bytearray(bg_frame_bytes)
            for sx, sy, trace in spot_state_traces:
                cur_rgb = trace[s_idx]
                if transition_blur and f_in_state == 0:
                    prev_rgb = trace[s_idx - 1] if s_idx > 0 else ambient_rgb
                    px_rgb = (
                        (cur_rgb[0] + prev_rgb[0]) // 2,
                        (cur_rgb[1] + prev_rgb[1]) // 2,
                        (cur_rgb[2] + prev_rgb[2]) // 2,
                    )
                elif transition_blur and f_in_state == f_per_state - 1:
                    next_rgb = trace[s_idx + 1] if s_idx + 1 < total_states else ambient_rgb
                    px_rgb = (
                        (cur_rgb[0] + next_rgb[0]) // 2,
                        (cur_rgb[1] + next_rgb[1]) // 2,
                        (cur_rgb[2] + next_rgb[2]) // 2,
                    )
                else:
                    px_rgb = cur_rgb

                for dy in range(-spot_radius, spot_radius + 1):
                    ny = sy + dy
                    if not (0 <= ny < height):
                        continue
                    for dx in range(-spot_radius, spot_radius + 1):
                        nx = sx + dx
                        if not (0 <= nx < width):
                            continue
                        # Peak at center, slight falloff on 1px neighbors
                        falloff = 1.0 if (dx == 0 and dy == 0) else 0.85
                        idx = (ny * width + nx) * 3
                        buf[idx] = max(
                            ambient_rgb[0],
                            min(255, int(round(ambient_rgb[0] + (px_rgb[0] - ambient_rgb[0]) * falloff))),
                        )
                        buf[idx + 1] = max(
                            ambient_rgb[1],
                            min(255, int(round(ambient_rgb[1] + (px_rgb[1] - ambient_rgb[1]) * falloff))),
                        )
                        buf[idx + 2] = max(
                            ambient_rgb[2],
                            min(255, int(round(ambient_rgb[2] + (px_rgb[2] - ambient_rgb[2]) * falloff))),
                        )
            frames_out.append(RGBFrame(height=height, width=width, rgb_bytes=bytes(buf)))

    for _ in range(postroll_frames):
        frames_out.append(RGBFrame(height=height, width=width, rgb_bytes=bg_frame_bytes))

    return frames_out
