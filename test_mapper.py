"""Comprehensive unit tests for the zero-dependency xLights + FPP + Kulp Pixel Mapper."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cli import generate_synthetic_cylinder_observations, main as cli_main
from codebook import (
    CodebookConfig,
    SixColorCodebookConfig,
    decode_controller_port_and_pixel,
    decode_pixel_samples,
    encode_controller_port_header,
    encode_full_port_discovery_frames,
    encode_pixel_id,
    encode_six_color_codeword,
    extract_state_plateaus_from_camera_frames,
    generate_codebook_frames,
    generate_six_color_codebook_frames,
    gray_to_int,
    int_to_gray,
)
from fpp_discovery import (
    build_countdown_and_discovery_slot_buffers,
    build_max_led_fpp_config,
    extract_ports_from_fpp_config,
    stream_fpp_discovery,
)
from fpp_generator import (
    ControllerPortConfig,
    DDP_PORT,
    E131_PORT,
    build_ddp_frame_packets,
    build_ddp_packet,
    build_discovered_fpp_config_from_solve,
    build_discovered_kulp_config_from_solve,
    build_discovery_all_ports_ddp_packets,
    build_e131_frame_packets,
    build_e131_sacn_packet,
    build_fseq_v2_bytes,
    generate_discovery_all_ports_config,
    generate_fpp_bbb_strings_json,
    generate_fpp_discovery_all_ports_config,
    generate_fpp_outputs_json,
    generate_fpp_pi_pixel_strings_json,
    generate_fpp_playlist_json,
    generate_fpp_universes_json,
    generate_kulp_outputs_json,
    stream_discovery_all_ports_ddp,
    stream_e131_frames,
    write_calibration_fseq,
)
from solver import (
    Observation2D,
    PIXEL_STATUS_BURIED_OVERLAP,
    PIXEL_STATUS_HIDDEN_NULL_SPLICE,
    PIXEL_STATUS_OCCLUDED_BACK_ARC,
    PIXEL_STATUS_VISIBLE,
    demix_overlapping_spot,
    solve_cylinder_360,
    solve_matrix_2d,
)
from video_extractor import (
    extract_observations_from_rgb_frames,
    load_video_frames,
    parse_ppm_p6,
    render_synthetic_calibration_video_frames,
    write_ppm_p6,
)
from visualizer import render_ascii_preview, render_svg_diagram, write_svg_file
from xlights_exporter import (
    build_xmodel_xml,
    export_csv_string,
    format_custom_model_2d_string,
    format_custom_model_3d_string,
    write_xmodel_file,
)


class TestCodebook(unittest.TestCase):
    def test_gray_code_roundtrip(self) -> None:
        for i in range(512):
            g = int_to_gray(i)
            # Adjacent integers must differ by exactly 1 bit in Gray code
            if i > 0:
                diff = g ^ int_to_gray(i - 1)
                self.assertEqual(diff & (diff - 1), 0)
            self.assertEqual(gray_to_int(g), i)

    def test_encode_decode_all_pixels_with_noise(self) -> None:
        cfg = CodebookConfig(num_pixels=150)
        for pid in range(cfg.num_pixels):
            clean_frames = encode_pixel_id(pid, cfg)
            # Add synthetic camera sensor noise and attenuation
            noisy_frames = [
                (
                    max(0, min(255, int(r * 0.75 + 12))),
                    max(0, min(255, int(g * 0.75 + 8))),
                    max(0, min(255, int(b * 0.75 + 15))),
                )
                for (r, g, b) in clean_frames
            ]
            decoded_id, conf = decode_pixel_samples(noisy_frames, cfg)
            self.assertEqual(decoded_id, pid)
            self.assertGreater(conf, 0.5)

    def test_parity_rejects_corrupted_bit(self) -> None:
        cfg = CodebookConfig(num_pixels=64)
        samples = list(encode_pixel_id(27, cfg))
        # Flip the first data bit pair
        s0 = samples[cfg.sync_frames]
        s1 = samples[cfg.sync_frames + 1]
        samples[cfg.sync_frames] = s1
        samples[cfg.sync_frames + 1] = s0
        decoded_id, conf = decode_pixel_samples(samples, cfg)
        self.assertIsNone(decoded_id)
        self.assertEqual(conf, 0.0)

    def test_six_color_200ms_codebook_and_30fps_plateau_extraction(self) -> None:
        cfg = SixColorCodebookConfig(num_pixels=200)
        self.assertEqual(cfg.data_slots, 18)
        self.assertEqual(cfg.active_slots, 8)
        self.assertEqual(cfg.inactive_slots, 10)
        self.assertEqual(cfg.sync_slots, 2)
        self.assertEqual(cfg.total_states, 20)
        self.assertEqual(cfg.state_duration_ms, 200)
        self.assertAlmostEqual(cfg.data_duration_sec, 3.6)
        self.assertAlmostEqual(cfg.total_duration_sec, 4.0)
        self.assertEqual(cfg.frames_per_state(20), 4)
        self.assertEqual(cfg.frames_per_state(40), 8)
        self.assertEqual(cfg.frames_per_state(30), 6)

        # Verify constant weight (8 ON, 10 OFF in the 18 data slots) and base-6 parity
        palette_to_idx = {
            (255, 0, 0): 0,
            (0, 255, 0): 1,
            (0, 0, 255): 2,
            (255, 255, 0): 3,
            (0, 255, 255): 4,
            (255, 0, 255): 5,
        }
        for pid in range(50):
            states = encode_six_color_codeword(pid, cfg)
            self.assertEqual(len(states), 20)
            self.assertEqual(states[0], (0, 0, 0))
            self.assertEqual(states[1], (255, 255, 255))
            data_slots = states[2:]
            on_slots = [c for c in data_slots if c != (0, 0, 0)]
            off_slots = [c for c in data_slots if c == (0, 0, 0)]
            self.assertEqual(len(on_slots), 8)
            self.assertEqual(len(off_slots), 10)
            digit_sum = sum(palette_to_idx[c] for c in on_slots)
            self.assertEqual(digit_sum % 6, 0)

        # Simulate a 30fps camera capture (20 states * 6 frames = 120 frames)
        # with frame-boundary transition blur on frame 0 and frame 5 of each 6-frame window
        true_states = encode_six_color_codeword(42, cfg)
        camera_frames = []
        for s_idx, rgb in enumerate(true_states):
            prev_rgb = true_states[s_idx - 1] if s_idx > 0 else (0, 0, 0)
            next_rgb = true_states[s_idx + 1] if s_idx + 1 < len(true_states) else (0, 0, 0)
            for f_in_state in range(6):
                if f_in_state == 0:
                    # 50/50 transition blur at rising edge
                    blended = tuple((rgb[c] + prev_rgb[c]) // 2 for c in range(3))
                    camera_frames.append(blended)
                elif f_in_state == 5:
                    # 50/50 transition blur at falling edge
                    blended = tuple((rgb[c] + next_rgb[c]) // 2 for c in range(3))
                    camera_frames.append(blended)
                else:
                    camera_frames.append(rgb)

        extracted_plateaus = extract_state_plateaus_from_camera_frames(
            camera_frames, cfg, camera_fps=30, guard_frames=1
        )
        self.assertEqual(extracted_plateaus, true_states)

    def test_1600_pixels_per_port_codebook_and_20fps_timing(self) -> None:
        cfg = SixColorCodebookConfig(num_pixels=1600, include_controller_port_header=True, controller_id=2, port_id=8)
        self.assertEqual(cfg.frames_per_state(20), 4)
        self.assertEqual(cfg.frames_per_state(30), 6)
        self.assertEqual(cfg.frames_per_state(40), 8)
        frames = generate_six_color_codebook_frames(cfg)
        self.assertEqual(len(frames), 23)
        self.assertEqual(len(frames[0]), 1600)
        # Verify decoding at the very end of the 1600-pixel string (pixel 1599, 0-based)
        trace_1599 = [frames[s][1599] for s in range(23)]
        cid, pid_port, px_id, conf = decode_controller_port_and_pixel(trace_1599, config=cfg)
        self.assertEqual((cid, pid_port, px_id), (2, 8, 1599))
        self.assertGreater(conf, 0.95)

    def test_controller_port_header_23_slots_and_full_port_discovery_roundtrip(self) -> None:
        cfg = SixColorCodebookConfig(
            num_pixels=800,
            include_controller_port_header=True,
            controller_id=3,
            port_id=29,
        )
        self.assertEqual(cfg.header_slots, 3)
        self.assertAlmostEqual(cfg.header_duration_sec, 0.6)
        self.assertEqual(cfg.total_states, 23)
        self.assertAlmostEqual(cfg.total_duration_sec, 4.6)

        # Verify all 6 controllers x 36 ports header combinations and sample pixels across 0..799
        for cid in (1, 3, 6):
            for port_num in (1, 6, 7, 16, 29, 36):
                for pid in (0, 1, 142, 511, 799):
                    trace = encode_six_color_codeword(pid, cfg, controller_id=cid, port_id=port_num)
                    self.assertEqual(len(trace), 23)
                    # Add realistic camera attenuation + ambient offset
                    ambient = (10, 12, 8)
                    noisy_trace = [
                        ambient if s_idx == 0 else (
                            min(255, int(ambient[0] + r * 0.82)),
                            min(255, int(ambient[1] + g * 0.82)),
                            min(255, int(ambient[2] + b * 0.82)),
                        )
                        for s_idx, (r, g, b) in enumerate(trace)
                    ]
                    dec_c, dec_p, dec_px, conf = decode_controller_port_and_pixel(noisy_trace, cfg)
                    self.assertEqual((dec_c, dec_p, dec_px), (cid, port_num, pid))
                    self.assertGreater(conf, 0.75)

        # Test encode_full_port_discovery_frames across multiple (controller, port) pairs
        port_map = encode_full_port_discovery_frames([(1, 1), (1, 16), (2, 8)], pixels_per_port=800)
        self.assertEqual(len(port_map[(1, 16)]), 23)
        self.assertEqual(len(port_map[(1, 16)][0]), 800)
        sample_trace = [port_map[(2, 8)][s][654] for s in range(23)]
        self.assertEqual(decode_controller_port_and_pixel(sample_trace, cfg)[:3], (2, 8, 654))


class TestFppGenerator(unittest.TestCase):
    def test_fseq_v2_header_and_payload(self) -> None:
        cfg = CodebookConfig(num_pixels=10)
        frames = generate_codebook_frames(cfg)
        fseq = build_fseq_v2_bytes(frames, step_time_ms=100)

        magic, data_offset, minor, major, hdr_len, ch_per_frame, num_frames, step_ms = struct.unpack(
            "<4sHBBHIIB", fseq[:19]
        )
        self.assertEqual(magic, b"PSEQ")
        self.assertEqual(data_offset, 32)
        self.assertEqual(minor, 0)
        self.assertEqual(major, 2)
        self.assertEqual(hdr_len, 32)
        # 10 pixels * 3 = 30 channels -> 4-byte aligned to 32
        self.assertEqual(ch_per_frame, 32)
        # 100ms step with 50ms base_step_ms -> 2x repeat
        self.assertEqual(step_ms, 50)
        self.assertEqual(num_frames, cfg.total_frames * 2)
        self.assertEqual(len(fseq), 32 + ch_per_frame * num_frames)

    def test_kulp_and_fpp_json_configs(self) -> None:
        port = ControllerPortConfig(port=1, start_channel=1, pixel_count=200, model_name="Pillar_Left")
        kulp = generate_kulp_outputs_json([port], board_type="K16A-B")
        co = kulp["channelOutputs"][0]
        self.assertEqual(co["subType"], "K16A-B")
        self.assertEqual(co["channelCount"], 600)
        vs = co["outputs"][0]["virtualStrings"][0]
        self.assertEqual(vs["pixelCount"], 200)
        self.assertEqual(vs["description"], "Pillar_Left")

        pl = generate_fpp_playlist_json("Calibrate", "cal.fseq")
        self.assertEqual(pl["mainPlaylist"][0]["sequenceName"], "cal.fseq")

    def test_ddp_and_e131_packet_construction(self) -> None:
        rgb_payload = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255])  # 3 RGB pixels = 9 bytes
        ddp_pkt = build_ddp_packet(
            rgb_data=rgb_payload,
            channel_offset=60,
            sequence_num=7,
            push=True,
        )
        self.assertEqual(len(ddp_pkt), 10 + 9)
        flags1, seq, dtype, dest, offset, dlen = struct.unpack(">BBBBIH", ddp_pkt[:10])
        self.assertEqual(flags1, 0x41)  # v1 (0x40) | PUSH (0x01)
        self.assertEqual(seq, 7)
        self.assertEqual(dtype, 1)
        self.assertEqual(dest, 1)
        self.assertEqual(offset, 60)
        self.assertEqual(dlen, 9)
        self.assertEqual(ddp_pkt[10:], rgb_payload)

        # Multi-packet DDP frame splitting (500 pixels = 1500 bytes > 1440 max_datalen)
        large_frame = [(i & 0xFF, (i * 2) & 0xFF, (i * 3) & 0xFF) for i in range(500)]
        pkts = build_ddp_frame_packets(large_frame, start_channel=1, sequence_num=3)
        self.assertEqual(len(pkts), 2)
        # First packet has PUSH=0 and length 1440; second packet has PUSH=1 and length 60
        f0, _, _, _, off0, len0 = struct.unpack(">BBBBIH", pkts[0][:10])
        f1, _, _, _, off1, len1 = struct.unpack(">BBBBIH", pkts[1][:10])
        self.assertEqual(f0, 0x40)
        self.assertEqual(off0, 0)
        self.assertEqual(len0, 1440)
        self.assertEqual(f1, 0x41)
        self.assertEqual(off1, 1440)
        self.assertEqual(len1, 60)

        # E1.31 sACN packet construction
        e131_pkt = build_e131_sacn_packet(rgb_payload, universe=5, sequence_num=12)
        self.assertEqual(len(e131_pkt), 126 + 9)
        self.assertEqual(e131_pkt[4:16], b"ASC-E1.17\x00\x00\x00")
        self.assertEqual(e131_pkt[-9:], rgb_payload)

    def test_zero_config_all_ports_discovery_and_auto_kulp_builder(self) -> None:
        # 1. Verify "light up everything" 16-port x 800-pixel Kulp config
        disc_kulp = generate_discovery_all_ports_config(
            num_ports=16, max_pixels_per_port=800, board_type="K16A-B"
        )
        co = disc_kulp["channelOutputs"][0]
        self.assertEqual(co["subType"], "K16A-B")
        self.assertEqual(co["channelCount"], 16 * 800 * 3)
        self.assertEqual(len(co["outputs"]), 16)
        self.assertEqual(co["outputs"][0]["portNumber"], 0)
        self.assertEqual(co["outputs"][0]["virtualStrings"][0]["startChannel"], 0)
        self.assertEqual(co["outputs"][0]["virtualStrings"][0]["pixelCount"], 800)
        self.assertEqual(co["outputs"][15]["portNumber"], 15)
        self.assertEqual(co["outputs"][15]["virtualStrings"][0]["startChannel"], 15 * 800 * 3)

        # 2. Verify DDP discovery packet batches for 23 states across ports
        batches = build_discovery_all_ports_ddp_packets(
            controller_id=2, num_ports=4, max_pixels_per_port=100
        )
        self.assertEqual(len(batches), 23)
        # 4 ports * 100 pixels * 3 bytes = 1200 bytes -> fits in 1 DDP packet per state
        self.assertEqual(len(batches[0]), 1)
        self.assertEqual(len(batches[0][0]), 10 + 1200)

        dry = stream_discovery_all_ports_ddp(
            controller_ips=["192.168.1.50", "192.168.1.51"],
            num_ports_per_controller=4,
            max_pixels_per_port=100,
            dry_run=True,
        )
        self.assertEqual(dry["total_packets"], 46)
        self.assertEqual(dry["controllers"]["192.168.1.51"]["controller_id"], 2)

        # 3. Verify auto-generating trimmed Kulp co-bbbStrings.json and xLights bindings from solved observations
        # Suppose the user plugged:
        # - a 150-pixel column into Controller 1, Port 3 (indices 0..149 seen by camera)
        # - a 220-pixel column into Controller 1, Port 7 (indices 0..219 seen by camera)
        discovered_obs = [
            (1, 3, 0),
            (1, 3, 85),
            (1, 3, 149),
            (1, 7, 0),
            (1, 7, 219),
        ]
        auto_cfg = build_discovered_kulp_config_from_solve(
            discovered_obs, board_type="K16A-B", model_prefix="Column"
        )
        bindings = auto_cfg["xmodel_bindings"]
        self.assertEqual(len(bindings), 2)
        self.assertEqual(bindings[0]["port_id"], 3)
        self.assertEqual(bindings[0]["pixel_count"], 150)
        self.assertEqual(bindings[0]["StartChannel"], "1")
        self.assertEqual(bindings[0]["ControllerPort"], "3")
        self.assertEqual(bindings[1]["port_id"], 7)
        self.assertEqual(bindings[1]["pixel_count"], 220)
        # Port 3 took 150 * 3 = 450 channels (1..450), so Port 7 starts at channel 451
        self.assertEqual(bindings[1]["StartChannel"], "451")
        self.assertEqual(bindings[1]["ControllerPort"], "7")

        kulp_out = auto_cfg["kulp_config"]["channelOutputs"][0]
        self.assertEqual(kulp_out["channelCount"], (150 + 220) * 3)
        self.assertEqual(len(kulp_out["outputs"]), 2)
        self.assertEqual(kulp_out["outputs"][0]["portNumber"], 2)  # 0-based for Port 3
        self.assertEqual(kulp_out["outputs"][0]["virtualStrings"][0]["pixelCount"], 150)
        self.assertEqual(kulp_out["outputs"][1]["portNumber"], 6)  # 0-based for Port 7
        self.assertEqual(kulp_out["outputs"][1]["virtualStrings"][0]["pixelCount"], 220)
        self.assertEqual(kulp_out["outputs"][1]["virtualStrings"][0]["startChannel"], 450)

    def test_universal_fpp_outputs_pi_dpipixels_and_universes(self) -> None:
        ports = [
            ControllerPortConfig(port=1, start_channel=1, pixel_count=300, model_name="Col_1"),
            ControllerPortConfig(port=2, start_channel=901, pixel_count=200, model_name="Col_2"),
        ]

        # 1. Raspberry Pi RPIWS281X (co-pixelStrings.json)
        pi_cfg = generate_fpp_pi_pixel_strings_json(ports, driver_type="RPIWS281X", sub_type="PiHat")
        pi_co = pi_cfg["channelOutputs"][0]
        self.assertEqual(pi_co["type"], "RPIWS281X")
        self.assertEqual(pi_co["subType"], "PiHat")
        self.assertEqual(pi_co["channelCount"], 1500)
        self.assertEqual(pi_co["outputs"][1]["virtualStrings"][0]["pixelCount"], 200)

        # 2. Raspberry Pi DPIPixels (co-pixelStrings.json)
        dpi_cfg = generate_fpp_outputs_json(ports, target_type="dpipixels", sub_type="DPIPixels-24")
        dpi_co = dpi_cfg["channelOutputs"][0]
        self.assertEqual(dpi_co["type"], "DPIPixels")
        self.assertEqual(dpi_co["subType"], "DPIPixels-24")
        self.assertEqual(len(dpi_co["outputs"]), 2)

        # 3. FPP Universe Outputs: DDP and E1.31 (co-universes.json)
        ddp_univ = generate_fpp_universes_json(ports, protocol="DDP", unicast_address="192.168.1.80")
        u_block = ddp_univ["channelOutputs"][0]
        self.assertEqual(u_block["type"], "universes")
        self.assertEqual(len(u_block["universes"]), 2)
        self.assertEqual(u_block["universes"][0]["type"], 4)
        self.assertEqual(u_block["universes"][0]["protocol"], "DDP")
        self.assertEqual(u_block["universes"][0]["channelCount"], 900)

        e131_univ = generate_fpp_outputs_json(
            ports, target_type="e131", unicast_address="192.168.1.81"
        )
        e_list = e131_univ["channelOutputs"][0]["universes"]
        self.assertEqual(e_list[0]["type"], 1)
        self.assertEqual(e_list[0]["protocol"], "E1.31")
        # 900 channels / 510 channels per universe = 2 universes
        self.assertEqual(e_list[0]["universeCount"], 2)
        self.assertEqual(e_list[1]["id"], 3)

        # 4. E1.31 frame packet splitting (300 pixels = 2 universes of 170 + 130 pixels)
        rgb_frame = [(255, 0, 128) for _ in range(300)]
        e131_pkts = build_e131_frame_packets(rgb_frame, start_universe=10, sequence_num=4)
        self.assertEqual(len(e131_pkts), 2)
        self.assertEqual(stream_e131_frames("127.0.0.1", [rgb_frame], dry_run=True), 2)

        # 5. Universal discovery all-ports and solved config builder for Pi & Universes
        pi_disc = generate_fpp_discovery_all_ports_config(
            num_ports=2, max_pixels_per_port=1600, target_type="pi"
        )
        self.assertEqual(pi_disc["channelOutputs"][0]["type"], "RPIWS281X")
        self.assertEqual(pi_disc["channelOutputs"][0]["channelCount"], 2 * 1600 * 3)

        solved_pi = build_discovered_fpp_config_from_solve(
            [(1, 1, 299), (1, 2, 149)], target_type="pi"
        )
        self.assertEqual(solved_pi["fpp_config"]["channelOutputs"][0]["type"], "RPIWS281X")
        self.assertEqual(solved_pi["xmodel_bindings"][0]["pixel_count"], 300)
        self.assertEqual(solved_pi["xmodel_bindings"][1]["pixel_count"], 150)

    def test_fpp_discovery_expansion_and_dry_run_across_platforms(self) -> None:
        # 1. Expand Raspberry Pi co-pixelStrings.json to 1600 pixels/port
        orig_pi = generate_fpp_pi_pixel_strings_json(
            [
                ControllerPortConfig(port=1, start_channel=1, pixel_count=100, model_name="PiPort1"),
                ControllerPortConfig(port=2, start_channel=301, pixel_count=100, model_name="PiPort2"),
            ],
            driver_type="RPIWS281X",
        )
        exp_pi, pi_ports = build_max_led_fpp_config(orig_pi, max_pixels_per_port=1600)
        self.assertEqual(len(pi_ports), 2)
        self.assertEqual(pi_ports[0], (1, 1, 1600, "PiPort1"))
        self.assertEqual(pi_ports[1], (2, 4801, 1600, "PiPort2"))
        self.assertEqual(extract_ports_from_fpp_config(exp_pi), pi_ports)

        # 2. Expand FPP co-universes.json to 1600 pixels/port
        orig_univ = generate_fpp_universes_json(
            [
                ControllerPortConfig(port=1, start_channel=1, pixel_count=150, model_name="WLED_1"),
                ControllerPortConfig(port=2, start_channel=451, pixel_count=150, model_name="WLED_2"),
            ],
            protocol="E1.31",
        )
        exp_univ, univ_ports = build_max_led_fpp_config(orig_univ, max_pixels_per_port=1600)
        self.assertEqual(len(univ_ports), 2)
        self.assertEqual(univ_ports[0], (1, 1, 1600, "WLED_1"))
        self.assertEqual(univ_ports[1], (2, 4801, 1600, "WLED_2"))
        # 4800 channels / 510 channels per universe = 10 E1.31 universes
        self.assertEqual(exp_univ["channelOutputs"][0]["universes"][0]["universeCount"], 10)
        self.assertEqual(extract_ports_from_fpp_config(exp_univ), univ_ports)

        # 3. Verify countdown + 23-slot discovery buffer builder and dry-run streamer (DDP & E1.31)
        min_ch, max_ch, cd_slots, disc_slots = build_countdown_and_discovery_slot_buffers(
            ports=[(1, 1, 50, "TestPort1")],
            controller_id=1,
            countdown_sec=1,
        )
        self.assertEqual(min_ch, 1)
        self.assertEqual(max_ch, 150)
        self.assertEqual(len(cd_slots), 7)  # 5 slots for 1s strobe + 2 dark guard slots
        self.assertEqual(len(disc_slots), 23)

        ddp_summary = stream_fpp_discovery(
            host="127.0.0.1",
            target_port=1,
            countdown_sec=1,
            max_pixels_per_port=1600,
            protocol="ddp",
            dry_run=True,
        )
        self.assertEqual(ddp_summary["protocol"], "DDP")
        self.assertEqual(ddp_summary["stream_fps"], 20)
        self.assertGreater(ddp_summary["packets_sent"], 0)

        e131_summary = stream_fpp_discovery(
            host="127.0.0.1",
            target_port=1,
            countdown_sec=1,
            max_pixels_per_port=1600,
            protocol="e131",
            dry_run=True,
        )
        self.assertEqual(e131_summary["protocol"], "E1.31")
        self.assertEqual(e131_summary["stream_fps"], 20)
        self.assertGreater(e131_summary["packets_sent"], 0)


class TestSolverAndExporters(unittest.TestCase):
    def test_solve_cylinder_360_with_missing_pixels(self) -> None:
        num_pixels = 60
        obs = generate_synthetic_cylinder_observations(
            num_pixels=num_pixels,
            radius=2.0,
            turns=3.0,
            height=12.0,
            camera_angles_deg=(0.0, 90.0, 180.0, 270.0),
            drop_every=5,  # Drop every 5th interior pixel to test helical interpolation
        )
        res = solve_cylinder_360(
            observations=obs,
            num_pixels=num_pixels,
            radius=2.0,
            grid_width=24,
            grid_height=18,
        )
        self.assertEqual(len(res.pixels), num_pixels)
        self.assertGreater(res.interpolated_count, 0)
        self.assertEqual(res.observed_count + res.interpolated_count, num_pixels)

        # Verify angular and vertical accuracy against ground truth helix
        for p in res.pixels:
            frac = p.pixel_id / (num_pixels - 1)
            expected_theta = (frac * 3.0 * 360.0) % 360.0
            expected_y = frac * 12.0
            ang_err = abs((p.theta_deg - expected_theta + 180.0) % 360.0 - 180.0)
            self.assertLess(ang_err, 5.0)
            self.assertAlmostEqual(p.y, expected_y, delta=0.25)

        # Verify every single node 1..num_pixels appears in the exported 2D xLights grid
        grid = res.to_grid()
        present_nodes = {
            cell for row in grid for cell in row if cell is not None
        }
        self.assertEqual(present_nodes, set(range(1, num_pixels + 1)))

    def test_solve_matrix_2d_with_interpolation(self) -> None:
        # 5x4 serpentine matrix (20 pixels) with pixel 7 and 14 occluded
        obs = []
        for pid in range(20):
            if pid in (7, 14):
                continue
            row = pid // 5
            col = (pid % 5) if (row % 2 == 0) else (4 - (pid % 5))
            obs.append(Observation2D(pixel_id=pid, u=float(col * 10), v=float((3 - row) * 10)))

        res = solve_matrix_2d(obs, num_pixels=20, grid_width=5, grid_height=4)
        self.assertEqual(res.interpolated_count, 2)
        self.assertTrue(res.pixels[7].interpolated)
        self.assertTrue(res.pixels[14].interpolated)
        grid = res.to_grid()
        present = {cell for row in grid for cell in row if cell is not None}
        self.assertEqual(present, set(range(1, 21)))

    def test_xmodel_2d_and_3d_xml_export(self) -> None:
        obs = generate_synthetic_cylinder_observations(num_pixels=24, drop_every=6)
        res = solve_cylinder_360(obs, num_pixels=24, grid_width=12, grid_height=8)

        xml_2d = build_xmodel_xml(res, model_name="TestCol2D", export_3d=False)
        root_2d = ET.fromstring(xml_2d)
        self.assertEqual(root_2d.attrib["name"], "TestCol2D")
        self.assertEqual(root_2d.attrib["Depth"], "1")
        submodels = root_2d.findall("subModel")
        self.assertEqual(len(submodels), 4)

        xml_3d = build_xmodel_xml(res, model_name="TestCol3D", export_3d=True)
        root_3d = ET.fromstring(xml_3d)
        self.assertEqual(root_3d.attrib["Depth"], "12")
        layers = root_3d.attrib["CustomModel"].split("|")
        self.assertEqual(len(layers), 12)

    def test_demix_three_overlapping_pixels_at_same_spot(self) -> None:
        cfg = SixColorCodebookConfig(num_pixels=120)
        # 3 pixels physically overlapping on the exact same (u, v) camera spot:
        # Pixel 11 (surface, w=1.0), Pixel 47 (partially buried, w=0.55), Pixel 93 (deep spool, w=0.30)
        true_components = [(11, 1.0), (47, 0.55), (93, 0.30)]
        cw_11 = encode_six_color_codeword(11, cfg)
        cw_47 = encode_six_color_codeword(47, cfg)
        cw_93 = encode_six_color_codeword(93, cfg)

        ambient_bg = (8, 10, 12)
        composite_trace = []
        for s_idx in range(cfg.total_states):
            if s_idx == 0:
                composite_trace.append(ambient_bg)
            else:
                r = ambient_bg[0] + 1.0 * cw_11[s_idx][0] + 0.55 * cw_47[s_idx][0] + 0.30 * cw_93[s_idx][0]
                g = ambient_bg[1] + 1.0 * cw_11[s_idx][1] + 0.55 * cw_47[s_idx][1] + 0.30 * cw_93[s_idx][1]
                b = ambient_bg[2] + 1.0 * cw_11[s_idx][2] + 0.55 * cw_47[s_idx][2] + 0.30 * cw_93[s_idx][2]
                composite_trace.append((int(round(r)), int(round(g)), int(round(b))))

        demixed = demix_overlapping_spot(composite_trace, cfg, max_components=4)
        self.assertEqual(len(demixed), 3)
        extracted_ids = [c.pixel_id for c in demixed]
        self.assertEqual(extracted_ids, [11, 47, 93])
        for comp, (_, expected_w) in zip(demixed, true_components):
            self.assertAlmostEqual(comp.weight, expected_w, delta=0.05)

    def test_distinguish_hidden_null_splice_vs_occluded_back_arc(self) -> None:
        # 24-pixel loop around a column of radius 1.0 viewed from a single front camera (0 deg):
        # - Pixels 0..4 are visible on the front face near u=0.0..0.2
        # - Pixels 5, 6, 7 are 3 taped/hidden null splice jumper pixels right in the middle of the front face
        # - Pixels 8..11 continue immediately adjacent to Pixel 4 on the front face (u=0.24..0.85)
        # - Pixels 12..17 wrap around the occluded back of the column (from right limb u=+0.85 to left limb u=-0.85)
        # - Pixels 18..23 return from the left limb (-0.85) back toward the front center (-0.10)
        radius = 1.0
        obs = [
            Observation2D(pixel_id=0, u=-0.20, v=1.00, view_angle_deg=0.0),
            Observation2D(pixel_id=1, u=-0.10, v=1.05, view_angle_deg=0.0),
            Observation2D(pixel_id=2, u=0.00, v=1.10, view_angle_deg=0.0),
            Observation2D(pixel_id=3, u=0.10, v=1.15, view_angle_deg=0.0),
            Observation2D(pixel_id=4, u=0.20, v=1.20, view_angle_deg=0.0),
            # Pixels 5, 6, 7 are unseen dark splice jumper pixels between (0.20, 1.20) and (0.25, 1.22)
            Observation2D(pixel_id=8, u=0.25, v=1.22, view_angle_deg=0.0),
            Observation2D(pixel_id=9, u=0.45, v=1.30, view_angle_deg=0.0),
            Observation2D(pixel_id=10, u=0.68, v=1.40, view_angle_deg=0.0),
            Observation2D(pixel_id=11, u=0.88, v=1.50, view_angle_deg=0.0),
            # Pixels 12..17 are unseen because they wrap around the back of the cylinder
            # from right limb (u=+0.88) to left limb (u=-0.88)
            Observation2D(pixel_id=18, u=-0.88, v=2.10, view_angle_deg=0.0),
            Observation2D(pixel_id=19, u=-0.70, v=2.20, view_angle_deg=0.0),
            Observation2D(pixel_id=20, u=-0.50, v=2.30, view_angle_deg=0.0),
            Observation2D(pixel_id=21, u=-0.35, v=2.40, view_angle_deg=0.0),
            Observation2D(pixel_id=22, u=-0.20, v=2.50, view_angle_deg=0.0),
            Observation2D(pixel_id=23, u=-0.05, v=2.60, view_angle_deg=0.0),
        ]

        res = solve_cylinder_360(obs, num_pixels=24, radius=radius, grid_width=24, grid_height=16)

        # 1. Verify Pixels 5, 6, 7 are classified as HIDDEN_NULL_SPLICE
        for pid in (5, 6, 7):
            self.assertEqual(res.pixels[pid].status, PIXEL_STATUS_HIDDEN_NULL_SPLICE)

        # 2. Verify Pixels 12..17 are classified as OCCLUDED_BACK_ARC and wrap across the back (theta near 180 deg)
        for pid in range(12, 18):
            self.assertEqual(res.pixels[pid].status, PIXEL_STATUS_OCCLUDED_BACK_ARC)
        # Midpoint of back arc (pixel 14/15) must be on the back hemisphere (z < 0, theta in 90..270)
        self.assertGreater(res.pixels[14].theta_deg, 90.0)
        self.assertLess(res.pixels[14].theta_deg, 270.0)
        self.assertLess(res.pixels[14].z, 0.0)

        # 3. Verify HIDDEN_NULL_SPLICE nodes (1-based nodes 6, 7, 8) are excluded from active CustomModel grid
        # and placed into the dedicated Null_Splice_Pixels subModel
        grid = res.to_grid()
        grid_nodes = {cell for row in grid for cell in row if cell is not None}
        for null_node in (6, 7, 8):
            self.assertNotIn(null_node, grid_nodes)
        for back_node in range(13, 19):
            self.assertIn(back_node, grid_nodes)

        xml_str = build_xmodel_xml(res, model_name="SpliceColumn")
        root = ET.fromstring(xml_str)
        submodels = {sm.attrib["name"]: sm.attrib["line0"] for sm in root.findall("subModel")}
        self.assertIn("Null_Splice_Pixels", submodels)
        self.assertEqual(submodels["Null_Splice_Pixels"], "6,7,8")
        # Ensure active quadrant subModels do not contain nodes 6, 7, 8
        for q_name in ("Front_90", "Right_90", "Back_90", "Left_90"):
            if q_name in submodels:
                q_nodes = [int(x) for x in submodels[q_name].split(",") if x]
                for null_node in (6, 7, 8):
                    self.assertNotIn(null_node, q_nodes)

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fseq_path = tmp_path / "cal.fseq"
            kulp_path = tmp_path / "kulp.json"

            rc1 = cli_main(
                [
                    "generate-fseq",
                    "--num-pixels",
                    "32",
                    "--output-fseq",
                    str(fseq_path),
                    "--output-kulp-json",
                    str(kulp_path),
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertTrue(fseq_path.exists())
            self.assertTrue(kulp_path.exists())

            obs = generate_synthetic_cylinder_observations(num_pixels=32, drop_every=8)
            obs_path = tmp_path / "obs.json"
            obs_path.write_text(
                json.dumps(
                    {
                        "observations": [
                            {
                                "pixel_id": o.pixel_id,
                                "u": o.u,
                                "v": o.v,
                                "view_angle_deg": o.view_angle_deg,
                                "confidence": o.confidence,
                            }
                            for o in obs
                        ]
                    }
                ),
                encoding="utf-8",
            )
            xmodel_path = tmp_path / "solved.xmodel"
            svg_path = tmp_path / "solved.svg"
            csv_path = tmp_path / "solved.csv"

            rc2 = cli_main(
                [
                    "solve",
                    "--mode",
                    "cylinder_360",
                    "--observations",
                    str(obs_path),
                    "--num-pixels",
                    "32",
                    "--output-xmodel",
                    str(xmodel_path),
                    "--output-svg",
                    str(svg_path),
                    "--output-csv",
                    str(csv_path),
                    "--quiet",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue(xmodel_path.exists())
            self.assertIn("<svg", svg_path.read_text(encoding="utf-8"))
            self.assertIn("xlights_node", csv_path.read_text(encoding="utf-8"))

    def test_video_extractor_sync_lock_spot_finding_and_23_slot_decoding(self) -> None:
        # Synthesize 30fps RGB frame buffer (23-slot header + 800-pixel codebook)
        # with 7 dark pre-roll frames, frame-boundary transition blur, and 4 LED spots
        # (including 1 spot with 2 overlapping pixels at the exact same location).
        spots_spec = [
            {"x": 18, "y": 15, "controller_id": 1, "port_id": 3, "pixel_id": 0},
            {"x": 55, "y": 32, "controller_id": 1, "port_id": 3, "pixel_id": 149},
            {"x": 92, "y": 48, "controller_id": 2, "port_id": 11, "pixel_id": 312},
            {
                "x": 40,
                "y": 68,
                "controller_id": 1,
                "port_id": 3,
                "components": [(42, 1.0), (88, 0.55)],
            },
        ]
        frames = render_synthetic_calibration_video_frames(
            spots_spec=spots_spec,
            width=120,
            height=90,
            fps=30,
            include_header=True,
            num_pixels=400,
            preroll_frames=7,
            postroll_frames=4,
            spot_radius=1,
            transition_blur=True,
        )
        # 7 preroll + 23 * 6 + 4 postroll = 149 frames
        self.assertEqual(len(frames), 149)

        ext = extract_observations_from_rgb_frames(
            frames=frames,
            fps=30.0,
            include_header=True,
            num_pixels=400,
            enable_demixing=True,
        )
        # Verify exact automatic sync lock on t_zero_frame == 7
        self.assertEqual(ext.t_zero_frame, 7)
        self.assertEqual(len(ext.spots), 4)
        # 3 single-pixel spots + 1 spot demixed into 2 records = 5 decoded records
        self.assertEqual(len(ext.records), 5)

        by_key = {(r.controller_id, r.port_id, r.pixel_id): r for r in ext.records}
        self.assertIn((1, 3, 0), by_key)
        self.assertIn((1, 3, 149), by_key)
        self.assertIn((2, 11, 312), by_key)
        self.assertIn((1, 3, 42), by_key)
        self.assertIn((1, 3, 88), by_key)

        self.assertAlmostEqual(by_key[(1, 3, 0)].u_px, 18.0, delta=0.25)
        self.assertAlmostEqual(by_key[(1, 3, 0)].v_px, 15.0, delta=0.25)
        self.assertFalse(by_key[(1, 3, 42)].is_buried_overlap)
        self.assertTrue(by_key[(1, 3, 88)].is_buried_overlap)

    def test_cli_discover_dry_run_and_extract_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            disc_kulp_path = tmp_path / "discovery_kulp.json"

            # 1. Test `discover --dry-run`
            rc_disc = cli_main(
                [
                    "discover",
                    "--controllers",
                    "192.168.1.50,192.168.1.51",
                    "--num-ports",
                    "8",
                    "--max-pixels-per-port",
                    "200",
                    "--board-type",
                    "K16A-B",
                    "--output-kulp-config",
                    str(disc_kulp_path),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_disc, 0)
            self.assertTrue(disc_kulp_path.exists())
            disc_data = json.loads(disc_kulp_path.read_text(encoding="utf-8"))
            self.assertEqual(len(disc_data["channelOutputs"][0]["outputs"]), 8)
            self.assertEqual(disc_data["channelOutputs"][0]["channelCount"], 8 * 200 * 3)

            # 2. Test PPM frame directory + `extract-video` CLI subcommand
            ppm_dir = tmp_path / "ppm_frames"
            ppm_dir.mkdir()
            spots_spec = [
                {"x": 15, "y": 12, "controller_id": 1, "port_id": 4, "pixel_id": 0},
                {"x": 45, "y": 28, "controller_id": 1, "port_id": 4, "pixel_id": 74},
            ]
            synth_frames = render_synthetic_calibration_video_frames(
                spots_spec=spots_spec,
                width=64,
                height=48,
                fps=30,
                include_header=True,
                num_pixels=100,
                preroll_frames=3,
                postroll_frames=2,
            )
            for idx, frm in enumerate(synth_frames):
                write_ppm_p6(ppm_dir / f"frame_{idx:04d}.ppm", frm)

            obs_out = tmp_path / "video_obs.json"
            auto_kulp_out = tmp_path / "auto_kulp.json"
            rc_ext = cli_main(
                [
                    "extract-video",
                    "--video",
                    str(ppm_dir),
                    "--fps",
                    "30.0",
                    "--include-header",
                    "--num-pixels",
                    "100",
                    "--output-observations",
                    str(obs_out),
                    "--output-discovered-kulp-json",
                    str(auto_kulp_out),
                ]
            )
            self.assertEqual(rc_ext, 0)
            self.assertTrue(obs_out.exists())
            self.assertTrue(auto_kulp_out.exists())

            obs_json = json.loads(obs_out.read_text(encoding="utf-8"))
            self.assertEqual(obs_json["t_zero_frame"], 3)
            self.assertEqual(len(obs_json["observations"]), 2)

            auto_kulp_json = json.loads(auto_kulp_out.read_text(encoding="utf-8"))
            bindings = auto_kulp_json["xmodel_bindings"]
            self.assertEqual(len(bindings), 1)
            self.assertEqual(bindings[0]["controller_id"], 1)
            self.assertEqual(bindings[0]["port_id"], 4)
            self.assertEqual(bindings[0]["pixel_count"], 75)


if __name__ == "__main__":
    unittest.main()
