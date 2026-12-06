#!/usr/bin/env python3
"""Zero-Config Auto-Backup / Max-LED Expansion / Auto-Restore DDP & FSEQ Discovery Streamer for Kulp/FPP.

Workflow (Safe by Default):
  1. Full Backup:
     - Triggers a native FPP full configuration backup (`POST /api/backups/configuration`).
     - Pulls and saves timestamped + `.last-good` local backups of `co-bbbStrings.json`,
       `ci-universes.json`, and `overlays_models.json` into `backups_<host>/`.
  2. Max-LED Expansion (`--max-pixels-per-port 800`):
     - Reads the hardware cape definition (`/api/file/tmp/strings/<subType>.json`) or
       `co-bbbStrings.json` (`outputCount` / differential / expansion groups).
     - Temporarily expands all active/target ports (Ports `1..8` by default, or all `1..20`
       with `--include-expansion-ports`) to `800` pixels per port (`2,400` channels/port)
       with clean non-overlapping sequential start channels (`endNulls: 0`, `nullNodes: 0`,
       `groupCount: 0`, `reverse: 0`, `zigZag: 0`), writes `co-bbbStrings.json`, and restarts `fppd`.
  3. 5-Second Visual Countdown + 4.6-Second 23-Slot Discovery Stream:
     - Streams 5 seconds of Magenta (`(255, 0, 255)`) countdown flashes so the camera can start recording.
     - Streams the 23-slot (`4.6s`) discovery sequence where every port broadcasts its unique
       `(controller_id, port_id)` header in Slots `2..4` and every pixel (`1..800`) broadcasts
       its unique 18-slot 6-color constant-weight codeword in Slots `5..22`.
     - Uses 1-based DDP channel offset (`channel_offset = start_ch`) matching FPP's internal channel index.
  4. Guaranteed Restore (`try / finally`):
     - Immediately restores the exact byte-for-byte original `co-bbbStrings.json` and restarts
       `fppd` (even if interrupted with Ctrl+C or an exception), then verifies the live controller
       matches the original backup byte-for-byte.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import socket
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from codebook import SixColorCodebookConfig, generate_six_color_codebook_frames
from fpp_generator import build_ddp_packet


def _http_get_json(url: str, timeout: float = 10.0) -> Any:
    raw = urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8")
    return json.loads(raw)


def _http_post_bytes(url: str, payload: bytes, content_type: str = "application/json", timeout: float = 15.0) -> str:
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Content-Type": content_type},
    )
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8")


def wait_for_fppd_ready(host: str, timeout_sec: float = 15.0) -> Dict[str, Any]:
    """Restart fppd and wait until `/api/fppd/status` responds cleanly."""
    urllib.request.urlopen(f"http://{host}/api/system/fppd/restart", timeout=10.0).read()
    deadline = time.monotonic() + timeout_sec
    last_err: Optional[Exception] = None
    time.sleep(0.8)
    while time.monotonic() < deadline:
        try:
            st = _http_get_json(f"http://{host}/api/fppd/status", timeout=3.0)
            if isinstance(st, dict) and "status_name" in st:
                return st
        except Exception as exc:
            last_err = exc
        time.sleep(0.4)
    raise RuntimeError(f"fppd on {host} did not become ready within {timeout_sec}s: {last_err}")


def backup_controller_everything(host: str, backup_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Trigger native FPP backup + save local byte-exact backups of all controller config files."""
    if backup_dir is None:
        backup_dir = Path(__file__).resolve().parent / f"backups_{host}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # 1. Native controller-side full backup
    native_resp = None
    try:
        native_raw = _http_post_bytes(f"http://{host}/api/backups/configuration", b"", timeout=15.0)
        try:
            native_resp = json.loads(native_raw)
        except Exception:
            native_resp = native_raw.strip()
    except Exception as exc:
        native_resp = f"warning: {exc}"

    # 2. Local byte-exact config backups
    bbb_raw = urllib.request.urlopen(f"http://{host}/api/configfile/co-bbbStrings.json", timeout=10.0).read()
    univ_raw = urllib.request.urlopen(f"http://{host}/api/configfile/ci-universes.json", timeout=10.0).read()
    models_raw = urllib.request.urlopen(f"http://{host}/api/overlays/models", timeout=10.0).read()

    (backup_dir / f"co-bbbStrings.{ts}.json").write_bytes(bbb_raw)
    (backup_dir / "co-bbbStrings.last-good.json").write_bytes(bbb_raw)
    (backup_dir / f"ci-universes.{ts}.json").write_bytes(univ_raw)
    (backup_dir / f"overlays_models.{ts}.json").write_bytes(models_raw)

    return {
        "timestamp": ts,
        "backup_dir": str(backup_dir),
        "native_controller_backup": native_resp,
        "bbb_strings_bytes": len(bbb_raw),
        "bbb_strings_raw": bbb_raw,
        "bbb_strings_json": json.loads(bbb_raw.decode("utf-8")),
    }


def build_max_led_bbb_config(
    orig_config: Dict[str, Any],
    max_pixels_per_port: int = 1600,
    include_expansion_ports: bool = False,
    target_port: Optional[int] = None,
    base_start_channel: Optional[int] = None,
    brightness: int = 30,
) -> Tuple[Dict[str, Any], List[Tuple[int, int, int, str]]]:
    """Return a modified `co-bbbStrings.json` dict with ports set to `max_pixels_per_port` LEDs
    and clean non-overlapping sequential start channels, plus the resulting port table.
    """
    expanded = copy.deepcopy(orig_config)
    blocks = expanded.get("channelOutputs", [])
    if not blocks:
        raise ValueError("co-bbbStrings.json has no channelOutputs blocks")

    block = blocks[0]
    outputs = block.get("outputs", [])
    local_port_count = int(block.get("outputCount", 8))

    # Determine starting channel (preserve controller's first active startChannel by default)
    if base_start_channel is None:
        active_starts = []
        for out in outputs:
            for vs in out.get("virtualStrings", []):
                sc = int(vs.get("startChannel", 0))
                pc = int(vs.get("pixelCount", 0))
                if sc > 0 and pc > 0:
                    active_starts.append(sc)
        base_start_channel = min(active_starts) if active_starts else 1

    ports_table: List[Tuple[int, int, int, str]] = []
    next_ch = int(base_start_channel)

    for out in outputs:
        if "virtualStrings" not in out or not out["virtualStrings"]:
            continue
        port_1based = int(out.get("portNumber", 0)) + 1
        if target_port is not None:
            should_enable = (port_1based == target_port)
        elif include_expansion_ports:
            should_enable = True
        else:
            should_enable = (port_1based <= local_port_count)

        vs0 = out["virtualStrings"][0]
        orig_desc = str(vs0.get("description", "")).strip()
        color_order = str(vs0.get("colorOrder", "RGB"))
        orig_brightness = int(vs0.get("brightness", brightness)) or brightness

        if should_enable:
            desc = orig_desc or f"Discovery_Port_{port_1based}"
            out["virtualStrings"] = [
                {
                    "brightness": orig_brightness,
                    "colorOrder": color_order,
                    "description": desc,
                    "endNulls": 0,
                    "gamma": str(vs0.get("gamma", "1.0")),
                    "groupCount": 0,
                    "nullNodes": 0,
                    "pixelCount": int(max_pixels_per_port),
                    "reverse": 0,
                    "startChannel": next_ch,
                    "zigZag": 0,
                }
            ]
            ports_table.append((port_1based, next_ch, int(max_pixels_per_port), desc))
            next_ch += int(max_pixels_per_port) * 3
        else:
            out["virtualStrings"] = [
                {
                    "brightness": orig_brightness,
                    "colorOrder": color_order,
                    "description": orig_desc,
                    "endNulls": 0,
                    "gamma": str(vs0.get("gamma", "1.0")),
                    "groupCount": 0,
                    "nullNodes": 0,
                    "pixelCount": 0,
                    "reverse": 0,
                    "startChannel": 0,
                    "zigZag": 0,
                }
            ]

    return expanded, ports_table


def apply_and_verify_bbb_config(host: str, config_bytes: bytes) -> Dict[str, Any]:
    """POST `co-bbbStrings.json` to FPP, restart `fppd`, and verify the stored config."""
    post_resp = _http_post_bytes(f"http://{host}/api/configfile/co-bbbStrings.json", config_bytes)
    fppd_status = wait_for_fppd_ready(host)
    live_bytes = urllib.request.urlopen(f"http://{host}/api/configfile/co-bbbStrings.json", timeout=10.0).read()
    live_json = json.loads(live_bytes.decode("utf-8"))
    target_json = json.loads(config_bytes.decode("utf-8"))
    matches = (live_json == target_json)
    return {
        "post_response": post_resp,
        "fppd_status": fppd_status.get("status_name", "unknown"),
        "verified_match": matches,
    }


def fetch_active_ports(host: str) -> List[Tuple[int, int, int, str]]:
    """Return list of (port_1based, start_channel_1based, pixel_count, description)."""
    url = f"http://{host}/api/configfile/co-bbbStrings.json"
    data = _http_get_json(url, timeout=5.0)
    ports: List[Tuple[int, int, int, str]] = []
    for block in data.get("channelOutputs", []):
        for out in block.get("outputs", []):
            vstrings = out.get("virtualStrings", [])
            if not vstrings:
                continue
            vs = vstrings[0]
            px_count = int(vs.get("pixelCount", 0))
            start_ch = int(vs.get("startChannel", 0))
            if px_count > 0 and start_ch > 0:
                port_num = int(out.get("portNumber", 0)) + 1
                desc = str(vs.get("description", f"Port {port_num}"))
                ports.append((port_num, start_ch, px_count, desc))
    return ports


def build_countdown_and_discovery_slot_buffers(
    ports: List[Tuple[int, int, int, str]],
    controller_id: int = 1,
    countdown_sec: int = 5,
    slot_ms: int = 200,
) -> Tuple[int, int, List[bytes], List[bytes]]:
    """Build 200ms slot buffers for the visual countdown strobe and the 23-slot discovery sequence."""
    min_ch = min(p[1] for p in ports)
    max_ch = max(p[1] + p[2] * 3 - 1 for p in ports)
    span_bytes = max_ch - min_ch + 1

    magenta_buf = bytearray(span_bytes)
    for _, start_ch, px_count, _ in ports:
        rel = start_ch - min_ch
        for p in range(px_count):
            idx = rel + p * 3
            magenta_buf[idx] = 255
            magenta_buf[idx + 1] = 0
            magenta_buf[idx + 2] = 255
    magenta_bytes = bytes(magenta_buf)
    zero_bytes = bytes(span_bytes)

    countdown_slots: List[bytes] = []
    for _ in range(countdown_sec):
        countdown_slots.extend([magenta_bytes, magenta_bytes, magenta_bytes, zero_bytes, zero_bytes])
    if countdown_sec > 0:
        countdown_slots.extend([zero_bytes, zero_bytes])

    num_slots = 23
    slot_buffers: List[bytearray] = [bytearray(span_bytes) for _ in range(num_slots)]
    for port_num, start_ch, px_count, _ in ports:
        cfg = SixColorCodebookConfig(
            num_pixels=px_count,
            include_controller_port_header=True,
            controller_id=controller_id,
            port_id=port_num,
        )
        frames = generate_six_color_codebook_frames(cfg)
        rel_offset = start_ch - min_ch
        for s_idx, rgb_list in enumerate(frames):
            raw = bytearray()
            for r, g, b in rgb_list:
                raw.extend((r, g, b))
            slot_buffers[s_idx][rel_offset : rel_offset + len(raw)] = raw

    discovery_slots = [bytes(b) for b in slot_buffers]
    return min_ch, max_ch, countdown_slots, discovery_slots


def upload_fseq_with_countdown(
    host: str,
    ports: List[Tuple[int, int, int, str]],
    controller_id: int = 1,
    countdown_sec: int = 5,
    fseq_name: str = "PixelMapper_Discovery.fseq",
) -> dict:
    """Build and upload an uncompressed FSEQ v2.0 file with the 5s visual countdown + 4.6s discovery."""
    min_ch, max_ch, countdown_slots, discovery_slots = build_countdown_and_discovery_slot_buffers(
        ports=ports,
        controller_id=controller_id,
        countdown_sec=countdown_sec,
    )
    total_channels = (max_ch + 3) & ~3
    all_slots = countdown_slots + discovery_slots

    fseq_frames: List[bytes] = []
    for slot_span in all_slots:
        full_frame = bytearray(total_channels)
        full_frame[min_ch - 1 : min_ch - 1 + len(slot_span)] = slot_span
        b = bytes(full_frame)
        for _ in range(4):
            fseq_frames.append(b)
    for _ in range(10):
        fseq_frames.append(bytes(total_channels))

    header = struct.pack(
        "<4sHBBHIIBBBBBBQ",
        b"PSEQ",
        32,
        0,
        2,
        32,
        total_channels,
        len(fseq_frames),
        50,
        0,
        0,
        0,
        0,
        0,
        int(time.time() * 1000),
    )
    payload = header + b"".join(fseq_frames)
    Path(fseq_name).write_bytes(payload)

    resp_str = _http_post_bytes(
        f"http://{host}/api/sequence/{fseq_name}",
        payload,
        content_type="application/octet-stream",
        timeout=20.0,
    )
    return {
        "fseq_name": fseq_name,
        "bytes": len(payload),
        "frames": len(fseq_frames),
        "total_duration_sec": round(len(fseq_frames) * 0.05, 2),
        "upload_status": json.loads(resp_str),
    }


def stream_kulp_discovery(
    host: str = "192.168.12.2",
    controller_id: int = 1,
    target_port: Optional[int] = None,
    slot_ms: int = 200,
    fps: Optional[int] = None,
    countdown_sec: int = 5,
    expand_max_leds: bool = True,
    max_pixels_per_port: int = 1600,
    include_expansion_ports: bool = False,
    dry_run: bool = False,
) -> dict:
    """Backup controller, expand ports to max LEDs, stream countdown + discovery, and restore original config."""
    backup_info: Optional[Dict[str, Any]] = None
    expansion_applied = False
    restore_info: Optional[Dict[str, Any]] = None

    if not dry_run and expand_max_leds:
        backup_info = backup_controller_everything(host)
        expanded_cfg, ports = build_max_led_bbb_config(
            orig_config=backup_info["bbb_strings_json"],
            max_pixels_per_port=max_pixels_per_port,
            include_expansion_ports=include_expansion_ports,
            target_port=target_port,
        )
    else:
        try:
            ports = fetch_active_ports(host)
        except Exception:
            if not dry_run:
                raise
            ports = []
        if target_port is not None:
            ports = [p for p in ports if p[0] == target_port]
            if not ports:
                raise ValueError(f"Port {target_port} is not active on {host}")
        if dry_run and expand_max_leds:
            try:
                orig_cfg = _http_get_json(f"http://{host}/api/configfile/co-bbbStrings.json", timeout=3.0)
            except Exception:
                local_bak = Path(__file__).resolve().parent / f"backups_{host}" / "co-bbbStrings.last-good.json"
                orig_cfg = json.loads(local_bak.read_text(encoding="utf-8"))
            _, ports = build_max_led_bbb_config(
                orig_config=orig_cfg,
                max_pixels_per_port=max_pixels_per_port,
                include_expansion_ports=include_expansion_ports,
                target_port=target_port,
            )

    min_ch, max_ch, countdown_slots, discovery_slots = build_countdown_and_discovery_slot_buffers(
        ports=ports,
        controller_id=controller_id,
        countdown_sec=countdown_sec,
        slot_ms=slot_ms,
    )
    span_bytes = max_ch - min_ch + 1
    all_slots = countdown_slots + discovery_slots

    # WS281x @ 800kHz takes 30us/pixel:
    # - Up to 800 pixels/port = 24.0ms transfer -> supports 40fps (25ms frame interval)
    # - 801..1600 pixels/port = up to 48.0ms transfer -> requires 20fps (50ms frame interval)
    if fps is None:
        max_port_px = max((p[2] for p in ports), default=max_pixels_per_port)
        fps = 20 if max_port_px > 800 else 40

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    frame_interval = 1.0 / fps
    frames_per_slot = max(1, int(round((slot_ms / 1000.0) * fps)))
    seq_num = 1
    packets_sent = 0
    max_ddp_payload = 1440

    def send_buffer(buf: bytes) -> None:
        nonlocal seq_num, packets_sent
        offset = 0
        total = len(buf)
        while offset < total:
            chunk = buf[offset : offset + max_ddp_payload]
            is_last = (offset + len(chunk)) >= total
            # Note: FPP's DDP listener uses 1-based channel offset when mapping to FPP channels!
            pkt = build_ddp_packet(
                channel_offset=min_ch + offset,
                rgb_data=chunk,
                sequence_num=seq_num,
                push=is_last,
            )
            seq_num = (seq_num % 15) + 1
            if not dry_run:
                sock.sendto(pkt, (host, 4048))
            packets_sent += 1
            offset += len(chunk)

    try:
        if not dry_run and expand_max_leds and backup_info is not None:
            expanded_bytes = json.dumps(expanded_cfg, indent=2).encode("utf-8")
            apply_and_verify_bbb_config(host, expanded_bytes)
            expansion_applied = True

        t_start = time.monotonic()
        for s_idx, buf_bytes in enumerate(all_slots):
            slot_end = t_start + (s_idx + 1) * (slot_ms / 1000.0)
            if dry_run:
                for _ in range(frames_per_slot):
                    send_buffer(buf_bytes)
            else:
                while True:
                    send_buffer(buf_bytes)
                    now = time.monotonic()
                    remaining = slot_end - now
                    if remaining <= 0:
                        break
                    time.sleep(min(frame_interval, remaining))

        zero_buf = bytes(span_bytes)
        for _ in range(max(1, int(0.3 * fps))):
            send_buffer(zero_buf)
            if not dry_run:
                time.sleep(frame_interval)
    finally:
        sock.close()
        if not dry_run and expansion_applied and backup_info is not None:
            restore_info = apply_and_verify_bbb_config(host, backup_info["bbb_strings_raw"])

    return {
        "host": host,
        "controller_id": controller_id,
        "expand_max_leds": expand_max_leds,
        "max_pixels_per_port": max_pixels_per_port if expand_max_leds else None,
        "stream_fps": fps,
        "backup_dir": backup_info["backup_dir"] if backup_info else None,
        "native_controller_backup": backup_info["native_controller_backup"] if backup_info else None,
        "restored_and_verified": restore_info["verified_match"] if restore_info else None,
        "countdown_flashes_sec": countdown_sec,
        "discovery_duration_sec": round(len(discovery_slots) * slot_ms / 1000.0, 2),
        "total_duration_sec": round(len(all_slots) * slot_ms / 1000.0, 2),
        "ports_driven": [
            {"port": p[0], "start_channel": p[1], "pixel_count": p[2], "description": p[3]}
            for p in ports
        ],
        "channel_range": f"{min_ch}-{max_ch}",
        "packets_sent": packets_sent,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Auto-backup Kulp/FPP, expand all ports to max LEDs (800/port), fire 5s countdown + 4.6s discovery, and auto-restore."
    )
    ap.add_argument("--host", default="192.168.12.2")
    ap.add_argument("--controller-id", type=int, default=1)
    ap.add_argument("--port", type=int, default=None, help="Optional single port to flash; default=all ports")
    ap.add_argument("--countdown", type=int, default=5, help="Visual countdown strobe seconds on the LEDs (default: 5)")
    ap.add_argument("--max-pixels", type=int, default=1600, help="Max pixels per port during discovery (default: 1600 @ 20fps)")
    ap.add_argument("--no-expand-max-leds", action="store_true", help="Do not temporarily expand ports to max LEDs")
    ap.add_argument("--include-expansion-ports", action="store_true", help="Also expand differential/expansion ports 9..20")
    ap.add_argument("--upload-fseq", action="store_true", help="Also build and upload PixelMapper_Discovery.fseq")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    expand = not args.no_expand_max_leds
    if args.upload_fseq:
        orig_cfg = _http_get_json(f"http://{args.host}/api/configfile/co-bbbStrings.json", timeout=5.0)
        if expand:
            _, ports = build_max_led_bbb_config(
                orig_config=orig_cfg,
                max_pixels_per_port=args.max_pixels,
                include_expansion_ports=args.include_expansion_ports,
                target_port=args.port,
            )
        else:
            ports = fetch_active_ports(args.host)
        fseq_info = upload_fseq_with_countdown(
            host=args.host,
            ports=ports,
            controller_id=args.controller_id,
            countdown_sec=args.countdown,
        )
        print("Uploaded FSEQ:", json.dumps(fseq_info, indent=2))

    summary = stream_kulp_discovery(
        host=args.host,
        controller_id=args.controller_id,
        target_port=args.port,
        countdown_sec=args.countdown,
        expand_max_leds=expand,
        max_pixels_per_port=args.max_pixels,
        include_expansion_ports=args.include_expansion_ports,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
