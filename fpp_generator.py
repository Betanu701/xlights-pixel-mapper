"""Universal FPP (Falcon Player) sequence, protocol, and channel output generator.

Works with any hardware running FPP (Falcon Player):
- BeagleBone / PocketBeagle capes (`co-bbbStrings.json`: `BBB48String` — Falcon, Kulp, Hanson, etc.)
- Raspberry Pi pixel hats & direct GPIO (`co-pixelStrings.json`: `RPIWS281X`, `DPIPixels`)
- FPP Network / Universe controllers (`co-universes.json`: `DDP`, `E1.31` / sACN)

Generates uncompressed FSEQ v2.0 binary sequences, DDP / E1.31 UDP packets, and FPP
channel output JSON configs using only the Python standard library.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
import socket
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from codebook import (
    CodebookConfig,
    RGB,
    SixColorCodebookConfig,
    encode_full_port_discovery_frames,
    generate_codebook_frames,
    generate_six_color_codebook_frames,
)


@dataclass(frozen=True)
class ControllerPortConfig:
    """Configuration for a single Kulp/FPP pixel output port."""

    port: int
    start_channel: int  # 1-based xLights/FPP absolute channel
    pixel_count: int
    model_name: str
    protocol: str = "ws2811"
    color_order: str = "RGB"
    brightness: int = 30

    @property
    def channel_count(self) -> int:
        return self.pixel_count * 3

    @property
    def end_channel(self) -> int:
        return self.start_channel + self.channel_count - 1


def build_fseq_v2_bytes(
    frames: Sequence[Sequence[RGB]],
    step_time_ms: int = 250,
    channel_offset_pad: int = 0,
) -> bytes:
    """Build an uncompressed FSEQ v2.0 binary file payload from RGB frames.

    FSEQ v2.0 Header specification (32 bytes when no variable headers are used):
    - 0..3:   Magic 'PSEQ'
    - 4..5:   Channel data start offset (uint16 LE, 32)
    - 6:      Minor version (uint8, 0)
    - 7:      Major version (uint8, 2)
    - 8..9:   Standard header length (uint16 LE, 32)
    - 10..13: Channel count per frame (uint32 LE, padded to 4-byte boundary)
    - 14..17: Number of frames (uint32 LE)
    - 18:     Step time in ms (uint8, e.g. 50ms; for slow calibration we repeat frames)
    - 19:     Flags (uint8, 0)
    - 20:     Compression type (uint8, 0 = uncompressed)
    - 21:     Number of compression blocks (uint8, 0)
    - 22:     Number of sparse ranges (uint8, 0)
    - 23:     Flags2 (uint8, 0)
    - 24..31: Unique ID / timestamp (uint64 LE)
    """
    if not frames:
        raise ValueError("frames must not be empty")
    num_pixels = len(frames[0])
    raw_channels = channel_offset_pad + num_pixels * 3
    # Align channel count to 4 bytes for clean FPP DMA transfers
    channels_per_frame = (raw_channels + 3) & ~3

    # FSEQ step_time_ms is uint8 (typically 25 or 50 ms). If caller wants e.g. 250ms per
    # calibration state, we emit multiple 50ms hardware frames per logical codebook frame.
    base_step_ms = 50 if step_time_ms >= 50 else max(10, step_time_ms)
    repeat_count = max(1, round(step_time_ms / base_step_ms))
    total_hw_frames = len(frames) * repeat_count

    header = struct.pack(
        "<4sHBBHIIBBBBBBQ",
        b"PSEQ",
        32,                     # channel data offset
        0,                      # minor version 0
        2,                      # major version 2
        32,                     # standard header len
        channels_per_frame,
        total_hw_frames,
        base_step_ms,
        0,                      # flags
        0,                      # compression = none
        0,                      # compression blocks = 0
        0,                      # sparse ranges = 0
        0,                      # flags2
        0x584C4D4150323032,     # deterministic 64-bit ID
    )

    body = bytearray()
    pad_prefix = b"\x00" * channel_offset_pad
    pad_suffix = b"\x00" * (channels_per_frame - raw_channels)

    for logical_frame in frames:
        if len(logical_frame) != num_pixels:
            raise ValueError("Inconsistent pixel count across frames")
        frame_bytes = bytearray(pad_prefix)
        for r, g, b in logical_frame:
            frame_bytes.extend((r & 0xFF, g & 0xFF, b & 0xFF))
        frame_bytes.extend(pad_suffix)
        for _ in range(repeat_count):
            body.extend(frame_bytes)

    return header + bytes(body)


def write_calibration_fseq(
    output_path: Union[str, Path],
    config: Union[CodebookConfig, SixColorCodebookConfig],
    step_time_ms: int = 200,
    start_channel: int = 1,
) -> Path:
    """Generate and write a calibration FSEQ v2.0 file for a CodebookConfig or SixColorCodebookConfig."""
    path = Path(output_path)
    if isinstance(config, SixColorCodebookConfig):
        frames = generate_six_color_codebook_frames(config)
        step_time_ms = config.state_duration_ms
    else:
        frames = generate_codebook_frames(config)
    payload = build_fseq_v2_bytes(
        frames=frames,
        step_time_ms=step_time_ms,
        channel_offset_pad=max(0, start_channel - 1),
    )
    path.write_bytes(payload)
    return path


DDP_PORT = 4048
E131_PORT = 5568
DDP_MAX_DATALEN = 1440  # 480 RGB pixels per standard UDP MTU packet


def build_ddp_packet(
    rgb_data: bytes,
    channel_offset: int = 0,
    sequence_num: int = 1,
    push: bool = True,
) -> bytes:
    """Build a Distributed Display Protocol (DDP, port 4048) v1 UDP packet for FPP/Kulp.

    10-byte DDP Header:
    - Byte 0: Flags1 (`0x40` = version 1, `0x01` = PUSH flag)
    - Byte 1: Sequence number (1..15, or 0 to disable sequence checking)
    - Byte 2: Data type (`0x01` = standard 8-bit RGB channels)
    - Byte 3: Destination ID (`0x01` = default output device)
    - Bytes 4..7: 32-bit big-endian byte offset from channel 0
    - Bytes 8..9: 16-bit big-endian payload data length in bytes
    """
    flags1 = 0x40 | (0x01 if push else 0x00)
    seq = sequence_num & 0x0F
    data_type = 0x01
    dest_id = 0x01
    data_len = len(rgb_data)
    header = struct.pack(">BBBBII", flags1, seq, data_type, dest_id, channel_offset, data_len)[
        :10
    ]
    # Re-pack exact 10-byte header (>BBBBIH)
    header = struct.pack(">BBBBIH", flags1, seq, data_type, dest_id, channel_offset, data_len)
    return header + rgb_data


def build_ddp_frame_packets(
    frame: Sequence[RGB],
    start_channel: int = 1,
    sequence_num: int = 1,
    max_datalen: int = DDP_MAX_DATALEN,
) -> List[bytes]:
    """Split a full RGB frame into one or more MTU-safe DDP UDP packets."""
    raw = bytearray()
    for r, g, b in frame:
        raw.extend((r & 0xFF, g & 0xFF, b & 0xFF))
    payload = bytes(raw)
    base_offset = max(0, start_channel - 1)

    if not payload:
        return [build_ddp_packet(b"", channel_offset=base_offset, sequence_num=sequence_num, push=True)]

    packets: List[bytes] = []
    total = len(payload)
    for offset in range(0, total, max_datalen):
        chunk = payload[offset : offset + max_datalen]
        is_last = (offset + max_datalen) >= total
        packets.append(
            build_ddp_packet(
                rgb_data=chunk,
                channel_offset=base_offset + offset,
                sequence_num=sequence_num,
                push=is_last,
            )
        )
    return packets


def build_e131_sacn_packet(
    dmx_channels: bytes,
    universe: int = 1,
    sequence_num: int = 1,
    source_name: str = "xLightsPixelMapper",
    cid: bytes = b"XLIGHTSPIXELMAP!",
) -> bytes:
    """Build an ANSI E1.31 (sACN, port 5568) UDP DMX packet (up to 512 channels)."""
    if len(dmx_channels) > 512:
        raise ValueError("E1.31 universe payload cannot exceed 512 channels")
    if len(cid) != 16:
        cid = (cid + b"\x00" * 16)[:16]

    prop_val_count = 1 + len(dmx_channels)  # Start code (0x00) + DMX slots
    dmp_len = 11 + prop_val_count
    framing_len = 77 + dmp_len
    root_len = 22 + framing_len

    # Root Layer (38 bytes)
    root_layer = struct.pack(
        ">HH12sH16sI",
        0x0010,
        0x0000,
        b"ASC-E1.17\x00\x00\x00",
        0x7000 | (root_len & 0x0FFF),
        cid,
        0x00000004,  # VECTOR_ROOT_E131_DATA
    )

    # Framing Layer (77 bytes)
    src_bytes = source_name.encode("utf-8")[:63].ljust(64, b"\x00")
    framing_layer = struct.pack(
        ">HI64sBBHBH",
        0x7000 | (framing_len & 0x0FFF),
        0x00000002,  # VECTOR_E131_DATA_PACKET
        src_bytes,
        100,         # Priority
        0,           # Sync address
        sequence_num & 0xFF,
        0,           # Options
        universe & 0xFFFF,
    )

    # DMP Layer (11 bytes + start code + channels)
    dmp_layer = (
        struct.pack(
            ">HBBHHHB",
            0x7000 | (dmp_len & 0x0FFF),
            0x02,    # VECTOR_DMP_SET_PROPERTY
            0xA1,    # Address & Data Type
            0x0000,  # First Property Address
            0x0001,  # Address Increment
            prop_val_count,
            0x00,    # DMX512-A START Code
        )
        + dmx_channels
    )

    return root_layer + framing_layer + dmp_layer


def stream_ddp_frames(
    host: str,
    frames: Sequence[Sequence[RGB]],
    port: int = DDP_PORT,
    start_channel: int = 1,
) -> int:
    """Stream a sequence of RGB frames to an FPP controller via UDP DDP (port 4048).

    Returns total number of UDP packets sent.
    """
    sent = 0
    seq = 1
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for frame in frames:
            packets = build_ddp_frame_packets(
                frame=frame,
                start_channel=start_channel,
                sequence_num=seq,
            )
            for pkt in packets:
                sock.sendto(pkt, (host, port))
                sent += 1
            seq = (seq % 15) + 1
    return sent


def build_e131_frame_packets(
    frame: Sequence[RGB],
    start_universe: int = 1,
    sequence_num: int = 1,
    pixels_per_universe: int = 170,
    source_name: str = "xLightsPixelMapper",
) -> List[bytes]:
    """Split a full RGB frame into 510-channel (170-pixel) ANSI E1.31 sACN universe packets."""
    if pixels_per_universe <= 0 or pixels_per_universe > 170:
        raise ValueError("pixels_per_universe must be in 1..170 (max 510 DMX channels)")

    if not frame:
        return [
            build_e131_sacn_packet(
                dmx_channels=b"",
                universe=start_universe,
                sequence_num=sequence_num,
                source_name=source_name,
            )
        ]

    packets: List[bytes] = []
    total_px = len(frame)
    univ = start_universe
    for px_offset in range(0, total_px, pixels_per_universe):
        chunk_px = frame[px_offset : px_offset + pixels_per_universe]
        raw = bytearray()
        for r, g, b in chunk_px:
            raw.extend((r & 0xFF, g & 0xFF, b & 0xFF))
        packets.append(
            build_e131_sacn_packet(
                dmx_channels=bytes(raw),
                universe=univ,
                sequence_num=sequence_num,
                source_name=source_name,
            )
        )
        univ += 1
    return packets


def stream_e131_frames(
    host: str,
    frames: Sequence[Sequence[RGB]],
    port: int = E131_PORT,
    start_universe: int = 1,
    pixels_per_universe: int = 170,
    dry_run: bool = False,
) -> int:
    """Stream a sequence of RGB frames to an FPP / E1.31 controller via UDP sACN (port 5568).

    Returns total number of UDP packets sent.
    """
    sent = 0
    seq = 1
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for frame in frames:
            packets = build_e131_frame_packets(
                frame=frame,
                start_universe=start_universe,
                sequence_num=seq,
                pixels_per_universe=pixels_per_universe,
            )
            for pkt in packets:
                if not dry_run:
                    sock.sendto(pkt, (host, port))
                sent += 1
            seq = (seq + 1) & 0xFF
    return sent


def _build_fpp_virtual_string_outputs(
    ports: Sequence[ControllerPortConfig],
) -> List[Dict[str, Any]]:
    """Build standard FPP `outputs` array with `virtualStrings` (shared by BBB and Pi string outputs)."""
    outputs: List[Dict[str, Any]] = []
    for p in ports:
        outputs.append(
            {
                "portNumber": p.port - 1,
                "virtualStrings": [
                    {
                        "description": p.model_name,
                        "startChannel": p.start_channel - 1,  # FPP internal 0-based
                        "pixelCount": p.pixel_count,
                        "groupCount": 1,
                        "reverse": 0,
                        "colorOrder": p.color_order,
                        "nullNodes": 0,
                        "zigZag": 0,
                        "brightness": p.brightness,
                        "gamma": "1.0",
                    }
                ],
            }
        )
    return outputs


def generate_fpp_bbb_strings_json(
    ports: Sequence[ControllerPortConfig],
    sub_type: str = "K16A-B",
    output_type: str = "BBB48String",
) -> Dict[str, Any]:
    """Generate FPP BeagleBone / PocketBeagle `co-bbbStrings.json` configuration payload.

    Works with any BBB/PB cape supported by FPP (Falcon F8-B/F16-B/F32-B, Kulp, Hanson, etc.).
    """
    return {
        "channelOutputs": [
            {
                "type": output_type,
                "subType": sub_type,
                "enabled": 1,
                "startChannel": min(p.start_channel for p in ports) if ports else 1,
                "channelCount": sum(p.channel_count for p in ports),
                "outputs": _build_fpp_virtual_string_outputs(ports),
            }
        ]
    }


def generate_fpp_pi_pixel_strings_json(
    ports: Sequence[ControllerPortConfig],
    driver_type: str = "RPIWS281X",
    sub_type: str = "PiHat",
) -> Dict[str, Any]:
    """Generate FPP Raspberry Pi `co-pixelStrings.json` configuration payload.

    Supports both `RPIWS281X` (2-port PiHat / Falcon PiCap / Hanson RPI-28D+) and
    `DPIPixels` (up to 24-port Raspberry Pi DPI pixel capes).
    """
    norm_driver = "DPIPixels" if driver_type.lower() in ("dpipixels", "dpi") else "RPIWS281X"
    return {
        "channelOutputs": [
            {
                "type": norm_driver,
                "subType": sub_type,
                "enabled": 1,
                "startChannel": min(p.start_channel for p in ports) if ports else 1,
                "channelCount": sum(p.channel_count for p in ports),
                "outputs": _build_fpp_virtual_string_outputs(ports),
            }
        ]
    }


def generate_fpp_universes_json(
    ports: Sequence[ControllerPortConfig],
    protocol: str = "DDP",
    unicast_address: str = "192.168.1.50",
    universe_size: int = 510,
) -> Dict[str, Any]:
    """Generate FPP `co-universes.json` network channel output payload for DDP or E1.31 controllers.

    In FPP `co-universes.json`:
    - `type: 4` = DDP (one entry per logical output/controller or port range)
    - `type: 1` = Unicast E1.31 sACN (`universeCount` universes of `universe_size` channels)
    - `type: 0` = Multicast E1.31 sACN
    """
    proto_norm = protocol.strip().upper().replace(".", "")
    is_ddp = proto_norm == "DDP"
    universes: List[Dict[str, Any]] = []
    cur_univ_id = 1

    for p in ports:
        if is_ddp:
            universes.append(
                {
                    "active": 1,
                    "description": p.model_name,
                    "id": p.port,
                    "startChannel": p.start_channel,
                    "channelCount": p.channel_count,
                    "universeCount": 1,
                    "size": p.channel_count,
                    "type": 4,  # FPP DDP output type
                    "protocol": "DDP",
                    "address": unicast_address,
                    "priority": 0,
                    "deDuplicate": 0,
                }
            )
        else:
            u_size = max(1, min(512, int(universe_size)))
            u_count = max(1, (p.channel_count + u_size - 1) // u_size)
            universes.append(
                {
                    "active": 1,
                    "description": p.model_name,
                    "id": cur_univ_id,
                    "startChannel": p.start_channel,
                    "channelCount": p.channel_count,
                    "universeCount": u_count,
                    "size": u_size,
                    "type": 1 if unicast_address else 0,  # 1=Unicast E1.31, 0=Multicast E1.31
                    "protocol": "E1.31",
                    "address": unicast_address,
                    "priority": 100,
                    "deDuplicate": 0,
                }
            )
            cur_univ_id += u_count

    return {
        "channelOutputs": [
            {
                "type": "universes",
                "enabled": 1,
                "startChannel": min(p.start_channel for p in ports) if ports else 1,
                "channelCount": sum(p.channel_count for p in ports),
                "universes": universes,
            }
        ]
    }


def generate_fpp_outputs_json(
    ports: Sequence[ControllerPortConfig],
    target_type: str = "bbb",
    sub_type: str = "K16A-B",
    unicast_address: str = "192.168.1.50",
    universe_size: int = 510,
) -> Dict[str, Any]:
    """Universal FPP output config generator dispatching across all FPP output architectures:
    - `target_type="bbb"` -> `co-bbbStrings.json` (`BBB48String`)
    - `target_type="pi"` / `"rpiws281x"` -> `co-pixelStrings.json` (`RPIWS281X`)
    - `target_type="dpipixels"` / `"dpi"` -> `co-pixelStrings.json` (`DPIPixels`)
    - `target_type="ddp"` -> `co-universes.json` (DDP network output)
    - `target_type="e131"` / `"e1.31"` / `"universes"` -> `co-universes.json` (E1.31 sACN output)
    """
    t = target_type.strip().lower()
    if t in ("pi", "rpi", "rpiws281x", "pihat", "picap"):
        effective_sub = "PiHat" if sub_type == "K16A-B" else sub_type
        return generate_fpp_pi_pixel_strings_json(
            ports=ports, driver_type="RPIWS281X", sub_type=effective_sub
        )
    if t in ("dpipixels", "dpi"):
        effective_sub = "DPIPixels-24" if sub_type == "K16A-B" else sub_type
        return generate_fpp_pi_pixel_strings_json(
            ports=ports, driver_type="DPIPixels", sub_type=effective_sub
        )
    if t in ("ddp",):
        return generate_fpp_universes_json(
            ports=ports,
            protocol="DDP",
            unicast_address=unicast_address,
            universe_size=universe_size,
        )
    if t in ("e131", "e1.31", "sacn", "universes"):
        return generate_fpp_universes_json(
            ports=ports,
            protocol="E1.31",
            unicast_address=unicast_address,
            universe_size=universe_size,
        )
    return generate_fpp_bbb_strings_json(ports=ports, sub_type=sub_type)


def generate_kulp_outputs_json(
    ports: Sequence[ControllerPortConfig],
    board_type: str = "K8-B",
) -> Dict[str, Any]:
    """Backward-compatible alias for `generate_fpp_bbb_strings_json`."""
    return generate_fpp_bbb_strings_json(ports=ports, sub_type=board_type)


def generate_fpp_playlist_json(
    playlist_name: str,
    fseq_filename: str,
) -> Dict[str, Any]:
    """Generate an FPP playlist JSON object for triggering calibration playback."""
    return {
        "name": playlist_name,
        "version": 3,
        "repeat": 0,
        "loopCount": 1,
        "mainPlaylist": [
            {
                "type": "sequence",
                "enabled": 1,
                "playOnce": 0,
                "sequenceName": fseq_filename,
                "videoOut": "--Default--",
            }
        ],
    }


def generate_fpp_discovery_all_ports_config(
    num_ports: int = 16,
    max_pixels_per_port: int = 1600,
    target_type: str = "bbb",
    sub_type: str = "K16A-B",
    brightness: int = 30,
    color_order: str = "RGB",
    unicast_address: str = "192.168.1.50",
) -> Dict[str, Any]:
    """Generate a temporary 'light up everything' FPP channel output configuration.

    Works across all FPP output types (`bbb`, `pi` / `rpiws281x`, `dpipixels`, `ddp`, `e131`).
    Maps every port `1..num_ports` sequentially to `max_pixels_per_port` pixels
    (channels `1 .. num_ports * max_pixels_per_port * 3`) so the user can plug pixels
    into any port without pre-configuring xLights or FPP.
    """
    if num_ports <= 0:
        raise ValueError("num_ports must be positive")
    if max_pixels_per_port <= 0:
        raise ValueError("max_pixels_per_port must be positive")

    ports: List[ControllerPortConfig] = []
    cur_channel = 1
    for port_num in range(1, num_ports + 1):
        p_cfg = ControllerPortConfig(
            port=port_num,
            start_channel=cur_channel,
            pixel_count=max_pixels_per_port,
            model_name=f"AutoDiscovery_Port_{port_num}",
            color_order=color_order,
            brightness=brightness,
        )
        ports.append(p_cfg)
        cur_channel += p_cfg.channel_count

    return generate_fpp_outputs_json(
        ports=ports,
        target_type=target_type,
        sub_type=sub_type,
        unicast_address=unicast_address,
    )


def generate_discovery_all_ports_config(
    num_ports: int = 16,
    max_pixels_per_port: int = 1600,
    board_type: str = "K16A-B",
    brightness: int = 30,
    color_order: str = "RGB",
    target_type: str = "bbb",
) -> Dict[str, Any]:
    """Backward-compatible wrapper for `generate_fpp_discovery_all_ports_config`."""
    return generate_fpp_discovery_all_ports_config(
        num_ports=num_ports,
        max_pixels_per_port=max_pixels_per_port,
        target_type=target_type,
        sub_type=board_type,
        brightness=brightness,
        color_order=color_order,
    )


def build_discovery_all_ports_frames(
    controller_id: int = 1,
    num_ports: int = 16,
    max_pixels_per_port: int = 1600,
) -> List[List[RGB]]:
    """Build the 23-state full-controller RGB frame matrix (`23` states x `num_ports * max_pixels_per_port` pixels).

    Each port `1..num_ports` simultaneously transmits its unique `(controller_id, port_id)`
    3-slot header followed by the `0..max_pixels_per_port-1` constant-weight 6-color pixel codewords.
    """
    port_pairs = [(controller_id, p) for p in range(1, num_ports + 1)]
    per_port_frames = encode_full_port_discovery_frames(
        controllers_ports=port_pairs,
        pixels_per_port=max_pixels_per_port,
    )
    total_states = 23
    combined_frames: List[List[RGB]] = []
    for s_idx in range(total_states):
        frame_row: List[RGB] = []
        for p in range(1, num_ports + 1):
            frame_row.extend(per_port_frames[(controller_id, p)][s_idx])
        combined_frames.append(frame_row)
    return combined_frames


def build_discovery_all_ports_ddp_packets(
    controller_id: int = 1,
    num_ports: int = 16,
    max_pixels_per_port: int = 1600,
    start_channel: int = 1,
    max_datalen: int = DDP_MAX_DATALEN,
) -> List[List[bytes]]:
    """Build the 23-state sequence of DDP UDP packet batches for zero-config full-port discovery.

    Returns a list of 23 packet batches (`packets_by_state[state_idx] -> List[bytes]`).
    """
    frames = build_discovery_all_ports_frames(
        controller_id=controller_id,
        num_ports=num_ports,
        max_pixels_per_port=max_pixels_per_port,
    )
    batches: List[List[bytes]] = []
    seq = 1
    for frame in frames:
        pkts = build_ddp_frame_packets(
            frame=frame,
            start_channel=start_channel,
            sequence_num=seq,
            max_datalen=max_datalen,
        )
        batches.append(pkts)
        seq = (seq % 15) + 1
    return batches


def stream_discovery_all_ports_ddp(
    controller_ips: Sequence[str],
    num_ports_per_controller: int = 16,
    max_pixels_per_port: int = 1600,
    port: int = DDP_PORT,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Stream (or dry-run generate) 23-slot multi-controller, multi-port discovery DDP packets.

    Each controller in `controller_ips` receives its own unique `controller_id` (`1..len(controller_ips)`)
    and lights up all `1..num_ports_per_controller` ports simultaneously.
    """
    summary: Dict[str, Any] = {
        "controllers": {},
        "total_packets": 0,
        "states_per_controller": 23,
    }
    for idx, ip in enumerate(controller_ips):
        cid = idx + 1
        batches = build_discovery_all_ports_ddp_packets(
            controller_id=cid,
            num_ports=num_ports_per_controller,
            max_pixels_per_port=max_pixels_per_port,
        )
        pkt_count = sum(len(b) for b in batches)
        if not dry_run:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                for batch in batches:
                    for pkt in batch:
                        sock.sendto(pkt, (ip, port))
        summary["controllers"][ip] = {
            "controller_id": cid,
            "num_ports": num_ports_per_controller,
            "max_pixels_per_port": max_pixels_per_port,
            "packets_sent": pkt_count,
            "packet_batches": batches if dry_run else None,
        }
        summary["total_packets"] += pkt_count
    return summary


def build_discovered_fpp_config_from_solve(
    discovered_observations: Sequence[Any],
    target_type: str = "bbb",
    sub_type: str = "K16A-B",
    board_type: Optional[str] = None,
    base_start_channel: int = 1,
    model_prefix: str = "DiscoveredModel",
    unicast_address: str = "192.168.1.50",
) -> Dict[str, Any]:
    """Automatically build exact trimmed FPP channel output configs (`co-bbbStrings.json`,
    `co-pixelStrings.json`, or `co-universes.json`) and `.xmodel` port/channel bindings
    from camera-decoded `(controller_id, port_id, pixel_id)` observations.

    Accepts either:
    - tuples of `(controller_id, port_id, pixel_id)` (0-based `pixel_id`), or
    - dicts with `controller_id`, `port_id`, and `pixel_id` (or `max_pixel_id` / `pixel_count`).

    Returns a dictionary containing:
    - `controllers`: mapping of `controller_id` -> `{fpp_config, kulp_config, ports, xmodel_bindings}`
    - `fpp_config`: the primary controller's FPP channel output JSON dict
    - `kulp_config`: alias to `fpp_config` for backward compatibility
    - `xmodel_bindings`: list of `{controller_id, port_id, model_name, pixel_count, start_channel, end_channel, ControllerPort, StartChannel}`
    """
    effective_sub_type = board_type if board_type is not None else sub_type

    # Track highest 0-based pixel_id observed on each (controller_id, port_id)
    max_pixel_by_ctrl_port: Dict[Tuple[int, int], int] = {}
    model_name_overrides: Dict[Tuple[int, int], str] = {}

    for rec in discovered_observations:
        if isinstance(rec, dict):
            cid = int(rec.get("controller_id", 1))
            pid_port = int(rec["port_id"])
            if "pixel_count" in rec:
                max_pid = int(rec["pixel_count"]) - 1
            elif "max_seen_pixel_id" in rec:
                max_pid = int(rec["max_seen_pixel_id"])
            elif "max_pixel_id" in rec:
                max_pid = int(rec["max_pixel_id"])
            else:
                max_pid = int(rec["pixel_id"])
            if "model_name" in rec:
                model_name_overrides[(cid, pid_port)] = str(rec["model_name"])
        else:
            cid, pid_port, max_pid = int(rec[0]), int(rec[1]), int(rec[2])

        key = (cid, pid_port)
        if key not in max_pixel_by_ctrl_port or max_pid > max_pixel_by_ctrl_port[key]:
            max_pixel_by_ctrl_port[key] = max_pid

    # Group by controller_id and assign contiguous 1-based xLights start channels
    cur_channel = base_start_channel
    controllers_out: Dict[int, Dict[str, Any]] = {}
    all_bindings: List[Dict[str, Any]] = []

    all_cids = sorted({cid for (cid, _) in max_pixel_by_ctrl_port})
    for cid in all_cids:
        active_ports = sorted(p for (c, p) in max_pixel_by_ctrl_port if c == cid)
        port_configs: List[ControllerPortConfig] = []
        ctrl_bindings: List[Dict[str, Any]] = []

        for p_num in active_ports:
            max_pid = max_pixel_by_ctrl_port[(cid, p_num)]
            pixel_count = max_pid + 1
            m_name = model_name_overrides.get(
                (cid, p_num), f"{model_prefix}_C{cid}_P{p_num}"
            )
            p_cfg = ControllerPortConfig(
                port=p_num,
                start_channel=cur_channel,
                pixel_count=pixel_count,
                model_name=m_name,
            )
            port_configs.append(p_cfg)
            binding = {
                "controller_id": cid,
                "port_id": p_num,
                "model_name": m_name,
                "pixel_count": pixel_count,
                "start_channel": p_cfg.start_channel,
                "end_channel": p_cfg.end_channel,
                "ControllerPort": str(p_num),
                "StartChannel": str(p_cfg.start_channel),
            }
            ctrl_bindings.append(binding)
            all_bindings.append(binding)
            cur_channel += p_cfg.channel_count

        fpp_json = generate_fpp_outputs_json(
            ports=port_configs,
            target_type=target_type,
            sub_type=effective_sub_type,
            unicast_address=unicast_address,
        )
        controllers_out[cid] = {
            "controller_id": cid,
            "ports": port_configs,
            "fpp_config": fpp_json,
            "kulp_config": fpp_json,
            "xmodel_bindings": ctrl_bindings,
        }

    first_cid = all_cids[0] if all_cids else 1
    primary_fpp = (
        controllers_out[first_cid]["fpp_config"]
        if first_cid in controllers_out
        else generate_fpp_outputs_json(
            [],
            target_type=target_type,
            sub_type=effective_sub_type,
            unicast_address=unicast_address,
        )
    )

    return {
        "target_type": target_type,
        "controllers": controllers_out,
        "fpp_config": primary_fpp,
        "kulp_config": primary_fpp,
        "xmodel_bindings": all_bindings,
    }


def build_discovered_kulp_config_from_solve(
    discovered_observations: Sequence[Any],
    board_type: str = "K16A-B",
    base_start_channel: int = 1,
    model_prefix: str = "DiscoveredModel",
) -> Dict[str, Any]:
    """Backward-compatible alias for `build_discovered_fpp_config_from_solve`."""
    return build_discovered_fpp_config_from_solve(
        discovered_observations=discovered_observations,
        target_type="bbb",
        sub_type=board_type,
        base_start_channel=base_start_channel,
        model_prefix=model_prefix,
    )
