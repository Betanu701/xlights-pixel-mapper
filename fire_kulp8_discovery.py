#!/usr/bin/env python3
"""Backward-compatible wrapper around `fpp_discovery.py`.

All discovery, backup, 1600-pixel/port @ 20fps expansion, countdown streaming,
and auto-restore functionality now supports ANY FPP (Falcon Player) device via `fpp_discovery.py`.
"""

from __future__ import annotations

from fpp_discovery import (
    FPP_ALL_CONFIG_FILES,
    FPP_OUTPUT_CONFIG_FILES,
    apply_and_verify_bbb_config,
    apply_and_verify_fpp_config,
    backup_controller_everything,
    backup_fpp_controller_everything,
    build_countdown_and_discovery_slot_buffers,
    build_max_led_bbb_config,
    build_max_led_fpp_config,
    detect_fpp_platform_and_configs,
    extract_ports_from_fpp_config,
    fetch_active_ports,
    main,
    stream_fpp_discovery,
    stream_kulp_discovery,
    upload_fseq_with_countdown,
    wait_for_fppd_ready,
)

__all__ = [
    "FPP_ALL_CONFIG_FILES",
    "FPP_OUTPUT_CONFIG_FILES",
    "apply_and_verify_bbb_config",
    "apply_and_verify_fpp_config",
    "backup_controller_everything",
    "backup_fpp_controller_everything",
    "build_countdown_and_discovery_slot_buffers",
    "build_max_led_bbb_config",
    "build_max_led_fpp_config",
    "detect_fpp_platform_and_configs",
    "extract_ports_from_fpp_config",
    "fetch_active_ports",
    "main",
    "stream_fpp_discovery",
    "stream_kulp_discovery",
    "upload_fseq_with_countdown",
    "wait_for_fppd_ready",
]


if __name__ == "__main__":
    raise SystemExit(main())
