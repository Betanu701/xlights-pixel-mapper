#!/usr/bin/env python3
"""Universal FPP (Falcon Player) Zero-Config Auto-Backup / Max-LED Expansion / Auto-Restore Discovery Streamer.

Works with ANYTHING running FPP (Falcon Player):
  - BeagleBone / PocketBeagle Capes (`co-bbbStrings.json`: Falcon, Kulp, Hanson, etc.)
  - Raspberry Pi Pixel Hats & GPIO (`co-pixelStrings.json`: `RPIWS281X`, `DPIPixels`, PiCap, etc.)
  - FPP Master / Bridge Universe Controllers (`co-universes.json`: DDP, E1.31 / sACN, WLED, SanDevices, etc.)

Workflow (Safe by Default):
  1. Platform Auto-Detection & Full Backup:
     - Triggers a native FPP full configuration backup (`POST /api/backups/configuration`).
     - Auto-detects active FPP channel output configs (`co-bbbStrings.json`, `co-pixelStrings.json`,
       `co-universes.json`, `ci-universes.json`, `overlays_models.json`) and saves timestamped +
       `.last-good.json` byte-exact local backups into `backups_<host>/`.
  2. Max-LED Expansion (`--max-pixels 1600` @ `20fps`):
     - Temporarily expands all active/target ports or universe outputs to `1,600` pixels per port
       (`4,800` channels/port, `20fps` / `50ms` frame period to fit the `48.0ms` WS281x wire transfer
       ceiling) with clean non-overlapping sequential start channels (`endNulls: 0`, `nullNodes: 0`,
       `groupCount: 0`, `reverse: 0`, `zigZag: 0`), writes the config, and restarts `fppd`.
  3. 5-Second Visual Countdown + 4.6-Second 23-Slot Discovery Stream:
     - Streams 5 seconds of Magenta (`(255, 0, 255)`) countdown flashes so the camera can start recording.
     - Streams the 23-slot (`4.6s`) discovery sequence via DDP (UDP 4048), E1.31 sACN (UDP 5568), or
       native onboard FSEQ playback, where every port broadcasts its unique `(controller_id, port_id)`
       header in Slots `2..4` and every pixel (`1..1,600`) broadcasts its unique 18-slot 6-color
       constant-weight codeword in Slots `5..22`.
  4. Guaranteed Restore (`try / finally`):
     - Immediately restores the exact byte-for-byte original FPP config file(s) and restarts `fppd`
       (even if interrupted with Ctrl+C or an exception), then verifies the live FPP controller
       matches the original backup.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import socket
import struct
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from codebook import SixColorCodebookConfig, generate_six_color_codebook_frames
from fpp_generator import DDP_PORT, E131_PORT, build_ddp_packet, build_e131_sacn_packet

FPP_OUTPUT_CONFIG_FILES: Tuple[str, ...] = (
    "co-bbbStrings.json",
    "co-pixelStrings.json",
    "co-universes.json",
)

FPP_ALL_CONFIG_FILES: Tuple[str, ...] = (
    "co-bbbStrings.json",
    "co-pixelStrings.json",
    "co-universes.json",
    "ci-universes.json",
)


def _http_get_bytes(url: str, timeout: float = 10.0) -> bytes:
    return urllib.request.urlopen(url, timeout=timeout).read()


def _http_get_json(url: str, timeout: float = 10.0) -> Any:
    raw = _http_get_bytes(url, timeout=timeout).decode("utf-8")
    return json.loads(raw)


def _http_post_bytes(
    url: str,
    payload: bytes,
    content_type: str = "application/json",
    timeout: float = 15.0,
) -> str:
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


def detect_fpp_platform_and_configs(
    host: str,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Probe an FPP instance to auto-detect its hardware platform and active output config files."""
    status_info: Dict[str, Any] = {}
    try:
        st = _http_get_json(f"http://{host}/api/fppd/status", timeout=timeout)
        if isinstance(st, dict):
            status_info = st
    except Exception:
        pass

    configs_raw: Dict[str, bytes] = {}
    configs_json: Dict[str, Dict[str, Any]] = {}

    for cfg_name in FPP_ALL_CONFIG_FILES:
        try:
            raw = _http_get_bytes(f"http://{host}/api/configfile/{cfg_name}", timeout=timeout)
            if raw and raw.strip():
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict):
                    configs_raw[cfg_name] = raw
                    configs_json[cfg_name] = parsed
        except Exception:
            continue

    # Select primary output config file:
    # 1. Any output config file that has non-empty channelOutputs with outputs or universes
    # 2. Any present output config file
    # 3. Default to co-bbbStrings.json
    primary_config_name = "co-bbbStrings.json"
    for candidate in FPP_OUTPUT_CONFIG_FILES:
        parsed = configs_json.get(candidate)
        if not parsed:
            continue
        blocks = parsed.get("channelOutputs", [])
        if blocks and isinstance(blocks, list):
            b0 = blocks[0]
            if b0.get("outputs") or b0.get("universes"):
                primary_config_name = candidate
                break
    else:
        for candidate in FPP_OUTPUT_CONFIG_FILES:
            if candidate in configs_json:
                primary_config_name = candidate
                break

    platform_str = str(status_info.get("platform", status_info.get("type", "FPP")))
    return {
        "host": host,
        "platform": platform_str,
        "fppd_status": status_info,
        "primary_config_name": primary_config_name,
        "configs_raw": configs_raw,
        "configs_json": configs_json,
    }


def backup_fpp_controller_everything(
    host: str,
    backup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Trigger native FPP backup + save local byte-exact backups of all FPP controller config files."""
    if backup_dir is None:
        safe_host = host.replace(":", "_").replace("/", "_")
        backup_dir = Path(__file__).resolve().parent / f"backups_{safe_host}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # 1. Native controller-side full backup
    native_resp: Any = None
    try:
        native_raw = _http_post_bytes(f"http://{host}/api/backups/configuration", b"", timeout=15.0)
        try:
            native_resp = json.loads(native_raw)
        except Exception:
            native_resp = native_raw.strip()
    except Exception as exc:
        native_resp = f"warning: {exc}"

    # 2. Probe and save all available FPP config files (`co-bbbStrings.json`, `co-pixelStrings.json`,
    #    `co-universes.json`, `ci-universes.json`, and `overlays_models.json`)
    detected = detect_fpp_platform_and_configs(host, timeout=10.0)
    configs_raw: Dict[str, bytes] = detected["configs_raw"]
    configs_json: Dict[str, Dict[str, Any]] = detected["configs_json"]
    primary_name: str = detected["primary_config_name"]

    for cfg_name, raw_bytes in configs_raw.items():
        stem = cfg_name[:-5] if cfg_name.endswith(".json") else cfg_name
        (backup_dir / f"{stem}.{ts}.json").write_bytes(raw_bytes)
        (backup_dir / f"{stem}.last-good.json").write_bytes(raw_bytes)

    try:
        models_raw = _http_get_bytes(f"http://{host}/api/overlays/models", timeout=10.0)
        (backup_dir / f"overlays_models.{ts}.json").write_bytes(models_raw)
    except Exception:
        pass

    primary_raw = configs_raw.get(primary_name, b"{}")
    primary_json = configs_json.get(primary_name, {})

    return {
        "timestamp": ts,
        "backup_dir": str(backup_dir),
        "platform": detected["platform"],
        "native_controller_backup": native_resp,
        "primary_config_name": primary_name,
        "primary_config_bytes": len(primary_raw),
        "primary_config_raw": primary_raw,
        "primary_config_json": primary_json,
        "configs_raw": configs_raw,
        "configs_json": configs_json,
        # Backward-compatible keys for callers expecting bbb_strings_*
        "bbb_strings_bytes": len(primary_raw),
        "bbb_strings_raw": primary_raw,
        "bbb_strings_json": primary_json,
    }


# Backward-compatible alias
backup_controller_everything = backup_fpp_controller_everything


def extract_ports_from_fpp_config(
    config_data: Dict[str, Any],
) -> List[Tuple[int, int, int, str]]:
    """Extract active `(port_1based, start_channel_1based, pixel_count, description)` from any FPP output config.

    Supports:
    - `co-bbbStrings.json` (`BBB48String`)
    - `co-pixelStrings.json` (`RPIWS281X`, `DPIPixels`)
    - `co-universes.json` (`universes`: DDP / E1.31)
    """
    ports: List[Tuple[int, int, int, str]] = []
    for block in config_data.get("channelOutputs", []):
        # Case 1: String outputs (BBB48String, RPIWS281X, DPIPixels)
        if "outputs" in block:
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

        # Case 2: Universe outputs (DDP / E1.31 in co-universes.json)
        elif "universes" in block:
            for idx, univ in enumerate(block.get("universes", [])):
                if int(univ.get("active", 1)) == 0:
                    continue
                start_ch = int(univ.get("startChannel", 1))
                ch_count = int(univ.get("channelCount", 0))
                if ch_count <= 0:
                    u_count = max(1, int(univ.get("universeCount", 1)))
                    u_size = int(univ.get("size", 510))
                    ch_count = u_count * u_size
                px_count = max(1, ch_count // 3)
                port_num = idx + 1
                desc = str(univ.get("description", f"Universe_Output_{port_num}"))
                ports.append((port_num, start_ch, px_count, desc))

    return ports


def build_max_led_fpp_config(
    orig_config: Dict[str, Any],
    max_pixels_per_port: int = 1600,
    include_expansion_ports: bool = False,
    target_port: Optional[int] = None,
    base_start_channel: Optional[int] = None,
    brightness: int = 30,
) -> Tuple[Dict[str, Any], List[Tuple[int, int, int, str]]]:
    """Return a modified FPP channel output config (`co-bbbStrings.json`, `co-pixelStrings.json`,
    or `co-universes.json`) with ports/outputs set to `max_pixels_per_port` LEDs and clean
    non-overlapping sequential start channels, plus the resulting port table.
    """
    expanded = copy.deepcopy(orig_config)
    blocks = expanded.get("channelOutputs", [])
    if not blocks:
        raise ValueError("FPP output config has no channelOutputs blocks")

    block = blocks[0]

    # Case A: Universe outputs (`co-universes.json`)
    if "universes" in block and "outputs" not in block:
        universes = block.get("universes", [])
        if base_start_channel is None:
            active_starts = [
                int(u.get("startChannel", 0))
                for u in universes
                if int(u.get("active", 1)) != 0 and int(u.get("startChannel", 0)) > 0
            ]
            base_start_channel = min(active_starts) if active_starts else 1

        ports_table: List[Tuple[int, int, int, str]] = []
        next_ch = int(base_start_channel)
        ch_per_port = int(max_pixels_per_port) * 3

        for idx, univ in enumerate(universes):
            port_1based = idx + 1
            if target_port is not None:
                should_enable = port_1based == target_port
            else:
                should_enable = int(univ.get("active", 1)) != 0 or include_expansion_ports

            orig_desc = str(univ.get("description", "")).strip() or f"Discovery_Universe_{port_1based}"
            if should_enable:
                univ["active"] = 1
                univ["startChannel"] = next_ch
                univ["channelCount"] = ch_per_port
                u_type = int(univ.get("type", 4))
                if u_type == 4 or str(univ.get("protocol", "")).upper() == "DDP":
                    univ["size"] = ch_per_port
                    univ["universeCount"] = 1
                else:
                    u_size = int(univ.get("size", 510)) or 510
                    univ["size"] = u_size
                    univ["universeCount"] = max(1, (ch_per_port + u_size - 1) // u_size)
                ports_table.append((port_1based, next_ch, int(max_pixels_per_port), orig_desc))
                next_ch += ch_per_port
            else:
                univ["active"] = 0

        return expanded, ports_table

    # Case B: Pixel string outputs (`co-bbbStrings.json` or `co-pixelStrings.json`)
    outputs = block.get("outputs", [])
    local_port_count = int(block.get("outputCount", len(outputs) or 8))

    if base_start_channel is None:
        active_starts = []
        for out in outputs:
            for vs in out.get("virtualStrings", []):
                sc = int(vs.get("startChannel", 0))
                pc = int(vs.get("pixelCount", 0))
                if pc > 0:
                    active_starts.append(sc if sc >= 1 else 1)
        base_start_channel = min(active_starts) if active_starts else 1

    ports_table = []
    next_ch = int(base_start_channel)

    for out in outputs:
        if "virtualStrings" not in out or not out["virtualStrings"]:
            continue
        port_1based = int(out.get("portNumber", 0)) + 1
        if target_port is not None:
            should_enable = port_1based == target_port
        elif include_expansion_ports:
            should_enable = True
        else:
            should_enable = port_1based <= local_port_count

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


# Backward-compatible alias
build_max_led_bbb_config = build_max_led_fpp_config


def apply_and_verify_fpp_config(
    host: str,
    config_bytes: bytes,
    config_filename: str = "co-bbbStrings.json",
) -> Dict[str, Any]:
    """POST an FPP channel output config file to FPP, restart `fppd`, and verify the stored config."""
    post_resp = _http_post_bytes(
        f"http://{host}/api/configfile/{config_filename}", config_bytes
    )
    fppd_status = wait_for_fppd_ready(host)
    live_bytes = _http_get_bytes(
        f"http://{host}/api/configfile/{config_filename}", timeout=10.0
    )
    live_json = json.loads(live_bytes.decode("utf-8"))
    target_json = json.loads(config_bytes.decode("utf-8"))
    matches = live_json == target_json
    return {
        "config_filename": config_filename,
        "post_response": post_resp,
        "fppd_status": fppd_status.get("status_name", "unknown"),
        "verified_match": matches,
    }


def apply_and_verify_bbb_config(host: str, config_bytes: bytes) -> Dict[str, Any]:
    """Backward-compatible wrapper for `apply_and_verify_fpp_config`."""
    return apply_and_verify_fpp_config(
        host=host, config_bytes=config_bytes, config_filename="co-bbbStrings.json"
    )


def fetch_active_ports(
    host: str,
    config_filename: Optional[str] = None,
) -> List[Tuple[int, int, int, str]]:
    """Return list of `(port_1based, start_channel_1based, pixel_count, description)` from FPP."""
    candidates = (
        (config_filename,) if config_filename is not None else FPP_OUTPUT_CONFIG_FILES
    )
    for cfg_name in candidates:
        try:
            data = _http_get_json(f"http://{host}/api/configfile/{cfg_name}", timeout=5.0)
            if isinstance(data, dict):
                ports = extract_ports_from_fpp_config(data)
                if ports:
                    return ports
        except Exception:
            continue
    return []


def build_countdown_and_discovery_slot_buffers(
    ports: List[Tuple[int, int, int, str]],
    controller_id: int = 1,
    countdown_sec: int = 5,
    slot_ms: int = 200,
) -> Tuple[int, int, List[bytes], List[bytes]]:
    """Build 200ms slot buffers for the visual countdown strobe and the 23-slot discovery sequence."""
    if not ports:
        raise ValueError("ports list must not be empty")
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
    play_immediately: bool = False,
) -> Dict[str, Any]:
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
    try:
        upload_status = json.loads(resp_str)
    except Exception:
        upload_status = resp_str

    play_status = None
    if play_immediately:
        try:
            quoted = urllib.parse.quote(fseq_name)
            play_status = _http_get_bytes(
                f"http://{host}/api/command/Start%20Sequence/{quoted}/false/false",
                timeout=5.0,
            ).decode("utf-8", errors="replace")
        except Exception as exc:
            play_status = f"warning: {exc}"

    return {
        "fseq_name": fseq_name,
        "bytes": len(payload),
        "frames": len(fseq_frames),
        "total_duration_sec": round(len(fseq_frames) * 0.05, 2),
        "upload_status": upload_status,
        "play_status": play_status,
    }


def _find_local_backup_config(host: str) -> Tuple[str, Dict[str, Any]]:
    """Locate a local `.last-good.json` or `.backup.json` fallback for dry-run mode."""
    safe_host = host.replace(":", "_").replace("/", "_")
    base_dir = Path(__file__).resolve().parent
    search_dirs = [base_dir / f"backups_{safe_host}", base_dir / "backups_192.168.12.2"]
    for bdir in search_dirs:
        if not bdir.exists():
            continue
        for cfg_name in FPP_OUTPUT_CONFIG_FILES:
            stem = cfg_name[:-5]
            for suffix in (".last-good.json", ".backup.json"):
                cand = bdir / f"{stem}{suffix}"
                if cand.exists():
                    return cfg_name, json.loads(cand.read_text(encoding="utf-8"))
    # Synthetic fallback if no local backup exists on disk
    fallback = {
        "channelOutputs": [
            {
                "type": "BBB48String",
                "subType": "K16A-B",
                "enabled": 1,
                "outputCount": 8,
                "outputs": [
                    {
                        "portNumber": i,
                        "virtualStrings": [
                            {
                                "brightness": 30,
                                "colorOrder": "RGB",
                                "description": f"Port_{i + 1}",
                                "pixelCount": 100,
                                "startChannel": i * 300 + 1,
                            }
                        ],
                    }
                    for i in range(8)
                ],
            }
        ]
    }
    return "co-bbbStrings.json", fallback


def stream_fpp_discovery(
    host: str = "192.168.12.2",
    controller_id: int = 1,
    target_port: Optional[int] = None,
    slot_ms: int = 200,
    fps: Optional[int] = None,
    countdown_sec: int = 5,
    expand_max_leds: bool = True,
    max_pixels_per_port: int = 1600,
    include_expansion_ports: bool = False,
    protocol: str = "ddp",
    config_filename: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Auto-detect FPP config, backup controller, expand ports to 1600 pixels/port @ 20fps,
    stream 5s countdown + 4.6s discovery via DDP or E1.31, and restore original config in `finally`.
    """
    backup_info: Optional[Dict[str, Any]] = None
    expansion_applied = False
    restore_info: Optional[Dict[str, Any]] = None
    active_config_name = config_filename or "co-bbbStrings.json"
    detected_platform = "FPP"

    if not dry_run and expand_max_leds:
        backup_info = backup_fpp_controller_everything(host)
        detected_platform = backup_info.get("platform", "FPP")
        active_config_name = config_filename or backup_info["primary_config_name"]
        orig_cfg = backup_info["configs_json"].get(
            active_config_name, backup_info["primary_config_json"]
        )
        expanded_cfg, ports = build_max_led_fpp_config(
            orig_config=orig_cfg,
            max_pixels_per_port=max_pixels_per_port,
            include_expansion_ports=include_expansion_ports,
            target_port=target_port,
        )
    elif dry_run and expand_max_leds:
        active_config_name, orig_cfg = _find_local_backup_config(host)
        if config_filename is not None:
            active_config_name = config_filename
        _, ports = build_max_led_fpp_config(
            orig_config=orig_cfg,
            max_pixels_per_port=max_pixels_per_port,
            include_expansion_ports=include_expansion_ports,
            target_port=target_port,
        )
    else:
        try:
            ports = fetch_active_ports(host, config_filename=config_filename)
        except Exception:
            if not dry_run:
                raise
            ports = []
        if not ports and dry_run:
            active_config_name, orig_cfg = _find_local_backup_config(host)
            ports = extract_ports_from_fpp_config(orig_cfg)
        if target_port is not None:
            ports = [p for p in ports if p[0] == target_port]
            if not ports:
                raise ValueError(f"Port {target_port} is not active on {host}")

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

    proto_norm = protocol.strip().lower().replace(".", "")
    use_e131 = proto_norm in ("e131", "sacn")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    frame_interval = 1.0 / fps
    frames_per_slot = max(1, int(round((slot_ms / 1000.0) * fps)))
    seq_num = 1
    packets_sent = 0
    max_ddp_payload = 1440
    e131_universe_channels = 510  # 170 RGB pixels per universe

    def send_buffer(buf: bytes) -> None:
        nonlocal seq_num, packets_sent
        if use_e131:
            offset = 0
            total = len(buf)
            univ = max(1, ((min_ch - 1) // e131_universe_channels) + 1)
            while offset < total:
                chunk = buf[offset : offset + e131_universe_channels]
                pkt = build_e131_sacn_packet(
                    dmx_channels=chunk,
                    universe=univ,
                    sequence_num=seq_num,
                )
                if not dry_run:
                    sock.sendto(pkt, (host, E131_PORT))
                packets_sent += 1
                offset += len(chunk)
                univ += 1
            seq_num = (seq_num + 1) & 0xFF
        else:
            offset = 0
            total = len(buf)
            while offset < total:
                chunk = buf[offset : offset + max_ddp_payload]
                is_last = (offset + len(chunk)) >= total
                # FPP's DDP listener uses 1-based channel offset when mapping to FPP channels
                pkt = build_ddp_packet(
                    channel_offset=min_ch + offset,
                    rgb_data=chunk,
                    sequence_num=seq_num,
                    push=is_last,
                )
                seq_num = (seq_num % 15) + 1
                if not dry_run:
                    sock.sendto(pkt, (host, DDP_PORT))
                packets_sent += 1
                offset += len(chunk)

    try:
        if not dry_run and expand_max_leds and backup_info is not None:
            expanded_bytes = json.dumps(expanded_cfg, indent=2).encode("utf-8")
            apply_and_verify_fpp_config(
                host=host,
                config_bytes=expanded_bytes,
                config_filename=active_config_name,
            )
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
            orig_raw = backup_info["configs_raw"].get(
                active_config_name, backup_info["primary_config_raw"]
            )
            restore_info = apply_and_verify_fpp_config(
                host=host,
                config_bytes=orig_raw,
                config_filename=active_config_name,
            )

    return {
        "host": host,
        "platform": detected_platform,
        "config_file": active_config_name,
        "protocol": "E1.31" if use_e131 else "DDP",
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


# Backward-compatible alias
stream_kulp_discovery = stream_fpp_discovery


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Universal FPP Discovery Streamer: Auto-detect any FPP device (BeagleBone/PocketBeagle, "
            "Raspberry Pi, or Universe/DDP/E1.31 controller), backup configs, expand ports to "
            "1600 LEDs/port @ 20fps, fire 5s countdown + 4.6s discovery, and auto-restore."
        )
    )
    ap.add_argument("--host", default="192.168.12.2", help="FPP hostname or IP address (e.g. fpp.local or 192.168.1.50)")
    ap.add_argument("--controller-id", type=int, default=1, help="Controller ID (1..6) encoded in 3-slot header")
    ap.add_argument("--port", type=int, default=None, help="Optional single port/output to flash; default=all ports")
    ap.add_argument("--protocol", choices=["ddp", "e131"], default="ddp", help="Streaming protocol: ddp (UDP 4048) or e131 (sACN UDP 5568)")
    ap.add_argument("--config-file", default=None, help="Optional explicit FPP config file (co-bbbStrings.json, co-pixelStrings.json, co-universes.json)")
    ap.add_argument("--countdown", type=int, default=5, help="Visual countdown strobe seconds on the LEDs (default: 5)")
    ap.add_argument("--max-pixels", type=int, default=1600, help="Max pixels per port during discovery (default: 1600 @ 20fps)")
    ap.add_argument("--no-expand-max-leds", action="store_true", help="Do not temporarily expand ports to max LEDs")
    ap.add_argument("--include-expansion-ports", action="store_true", help="Also expand differential/expansion ports")
    ap.add_argument("--upload-fseq", action="store_true", help="Also build and upload PixelMapper_Discovery.fseq to FPP")
    ap.add_argument("--play-fseq", action="store_true", help="Trigger native onboard FSEQ playback on FPP after uploading")
    ap.add_argument("--dry-run", action="store_true", help="Build packets without modifying live FPP or sending network traffic")
    args = ap.parse_args(argv)

    expand = not args.no_expand_max_leds
    if args.upload_fseq or args.play_fseq:
        det = detect_fpp_platform_and_configs(args.host, timeout=5.0)
        cfg_name = args.config_file or det["primary_config_name"]
        orig_cfg = det["configs_json"].get(cfg_name) or _http_get_json(
            f"http://{args.host}/api/configfile/{cfg_name}", timeout=5.0
        )
        if expand:
            _, ports = build_max_led_fpp_config(
                orig_config=orig_cfg,
                max_pixels_per_port=args.max_pixels,
                include_expansion_ports=args.include_expansion_ports,
                target_port=args.port,
            )
        else:
            ports = fetch_active_ports(args.host, config_filename=cfg_name)
        fseq_info = upload_fseq_with_countdown(
            host=args.host,
            ports=ports,
            controller_id=args.controller_id,
            countdown_sec=args.countdown,
            play_immediately=args.play_fseq,
        )
        print("Uploaded FSEQ:", json.dumps(fseq_info, indent=2))

    summary = stream_fpp_discovery(
        host=args.host,
        controller_id=args.controller_id,
        target_port=args.port,
        countdown_sec=args.countdown,
        expand_max_leds=expand,
        max_pixels_per_port=args.max_pixels,
        include_expansion_ports=args.include_expansion_ports,
        protocol=args.protocol,
        config_filename=args.config_file,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
