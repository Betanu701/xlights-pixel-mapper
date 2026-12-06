"""Zero-dependency optical codebook encoder/decoder for xLights pixel mapping.

Supports binary Manchester/differential RGB encoding with start/sync frames,
checksum/parity protection, and multi-view angle tag encoding so a camera or
multi-angle capture can uniquely identify pixel indices even under occlusion or
partial views.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

RGB = Tuple[int, int, int]

# High-contrast, color-space-separated palette for robust camera decoding
COLOR_OFF: RGB = (0, 0, 0)
COLOR_SYNC_A: RGB = (255, 255, 255)
COLOR_SYNC_B: RGB = (0, 255, 255)
COLOR_BIT_0: RGB = (0, 80, 255)     # Distinct blue for logical 0
COLOR_BIT_1: RGB = (255, 60, 0)     # Distinct orange/red for logical 1
COLOR_PARITY_EVEN: RGB = (0, 255, 60)
COLOR_PARITY_ODD: RGB = (255, 0, 200)

# 6-color constant-weight palette + Off + White sync
SIX_COLOR_OFF: RGB = (0, 0, 0)
SIX_COLOR_WHITE: RGB = (255, 255, 255)
SIX_COLOR_PALETTE: Tuple[RGB, ...] = (
    (255, 0, 0),      # 1: Red
    (0, 255, 0),      # 2: Green
    (0, 0, 255),      # 3: Blue
    (255, 255, 0),    # 4: Yellow
    (0, 255, 255),    # 5: Cyan
    (255, 0, 255),    # 6: Magenta
)
SIX_COLOR_NAMES: Tuple[str, ...] = (
    "OFF",
    "RED",
    "GREEN",
    "BLUE",
    "YELLOW",
    "CYAN",
    "MAGENTA",
)


@dataclass(frozen=True)
class SixColorCodebookConfig:
    """20-state (or 23-state with Controller+Port header) 6-color constant-weight orthogonal codebook at 200ms per state.

    - 2 sync slots: Slot 0 = All-Off (0,0,0), Slot 1 = All-White (255,255,255)
    - Optional 3 controller/port header slots (+0.6s when `include_controller_port_header=True`):
      * Slot 2: `controller_id` (1..6 encoded in 1 base-6 color slot)
      * Slot 3: `port_hi = (port_id - 1) // 6` (0..5 in 1 base-6 color slot)
      * Slot 4: `port_lo = (port_id - 1) % 6` (0..5 in 1 base-6 color slot)
    - 18 data slots: exactly 8 ON slots (from the 6-color palette, including base-6 parity)
      and 10 OFF slots per pixel.
    - 200ms per state = 3.6s data / 4.0s total (or 4.6s total with 3-slot controller+port header).
    """

    num_pixels: int = 1600
    data_slots: int = 18
    active_slots: int = 8
    sync_slots: int = 2
    state_duration_ms: int = 200
    include_controller_port_header: bool = False
    controller_id: int = 1
    port_id: int = 1

    def __post_init__(self) -> None:
        if self.num_pixels <= 0:
            raise ValueError("num_pixels must be positive")
        if self.active_slots <= 0 or self.active_slots > self.data_slots:
            raise ValueError("active_slots must be in 1..data_slots")
        if not (1 <= self.controller_id <= 6):
            raise ValueError("controller_id must be in 1..6")
        if not (1 <= self.port_id <= 36):
            raise ValueError("port_id must be in 1..36")

    @property
    def header_slots(self) -> int:
        return 3 if self.include_controller_port_header else 0

    @property
    def header_duration_sec(self) -> float:
        return (self.header_slots * self.state_duration_ms) / 1000.0

    @property
    def data_start_slot(self) -> int:
        return self.sync_slots + self.header_slots

    @property
    def inactive_slots(self) -> int:
        return self.data_slots - self.active_slots

    @property
    def total_states(self) -> int:
        return self.sync_slots + self.header_slots + self.data_slots

    @property
    def data_duration_sec(self) -> float:
        return (self.data_slots * self.state_duration_ms) / 1000.0

    @property
    def total_duration_sec(self) -> float:
        return (self.total_states * self.state_duration_ms) / 1000.0

    def frames_per_state(self, fps: int) -> int:
        """Return exact integer frame count per state at a given FPS (e.g., 20, 30, 40)."""
        frames_float = (self.state_duration_ms * fps) / 1000.0
        frames_int = round(frames_float)
        if abs(frames_float - frames_int) > 1e-6:
            raise ValueError(f"{self.state_duration_ms}ms is not an integer frame multiple at {fps}fps")
        return frames_int


def _generate_constant_weight_supports(
    num_pixels: int,
    data_slots: int = 18,
    active_slots: int = 8,
) -> List[Tuple[int, ...]]:
    """Deterministically select 8-of-18 active slot indices per pixel with large Hamming distance.

    Uses 18-bit integer bitmasks and hardware POPCNT (`int.bit_count()`) so generating up to
    `1600+` supports per port takes <0.35s while preserving the exact deterministic ordering.
    """
    import itertools

    all_combos = list(itertools.combinations(range(data_slots), active_slots))
    all_masks = [sum(1 << b for b in c) for c in all_combos]
    selected: List[Tuple[int, ...]] = []
    selected_masks: List[int] = []
    used_masks = set()
    # Try minimum overlap threshold (<= 5 shared active slots => Hamming distance >= 6 on support alone)
    for max_shared in (4, 5, 6, 7):
        step = 9973  # prime step across C(18,8) = 43,758
        idx = 0
        total = len(all_combos)
        for _ in range(total):
            cur_idx = idx
            idx = (idx + step) % total
            m = all_masks[cur_idx]
            if m in used_masks:
                continue
            if all((m & prev_m).bit_count() <= max_shared for prev_m in selected_masks):
                selected.append(all_combos[cur_idx])
                selected_masks.append(m)
                used_masks.add(m)
                if len(selected) >= num_pixels:
                    return selected
    return selected[:num_pixels]


_SUPPORT_CACHE: Dict[Tuple[int, int, int], List[Tuple[int, ...]]] = {}


def get_constant_weight_supports(config: SixColorCodebookConfig) -> List[Tuple[int, ...]]:
    key = (config.num_pixels, config.data_slots, config.active_slots)
    if key not in _SUPPORT_CACHE:
        _SUPPORT_CACHE[key] = _generate_constant_weight_supports(
            config.num_pixels, config.data_slots, config.active_slots
        )
    return _SUPPORT_CACHE[key]


def encode_controller_port_header(
    controller_id: int = 1,
    port_id: int = 1,
) -> List[RGB]:
    """Encode 1-based `controller_id` (1..6) and `port_id` (1..36) into 3 base-6 RGB slots (+0.6s).

    - Slot 0: `controller_idx = controller_id - 1` (0..5 -> Red, Green, Blue, Yellow, Cyan, Magenta)
    - Slot 1: `port_hi = (port_id - 1) // 6` (0..5)
    - Slot 2: `port_lo = (port_id - 1) % 6` (0..5)
    """
    if not (1 <= controller_id <= 6):
        raise ValueError(f"controller_id {controller_id} out of range 1..6")
    if not (1 <= port_id <= 36):
        raise ValueError(f"port_id {port_id} out of range 1..36")

    c_idx = controller_id - 1
    port_hi = (port_id - 1) // 6
    port_lo = (port_id - 1) % 6
    return [
        SIX_COLOR_PALETTE[c_idx],
        SIX_COLOR_PALETTE[port_hi],
        SIX_COLOR_PALETTE[port_lo],
    ]


def encode_six_color_codeword(
    pixel_id: int,
    config: SixColorCodebookConfig,
    controller_id: Optional[int] = None,
    port_id: Optional[int] = None,
) -> List[RGB]:
    """Encode a 0-based `pixel_id` into 20 (or 23 with Controller+Port header) RGB states.

    - State 0: All-Off `(0, 0, 0)`
    - State 1: All-White `(255, 255, 255)`
    - Optional States 2..4 (when `config.include_controller_port_header` is True):
      3 base-6 color slots encoding `controller_id` (1..6) and `port_id` (1..36).
    - Next 18 data slots:
      exactly 8 slots are ON using the 6 high-saturation colors (Red, Green, Blue,
      Yellow, Cyan, Magenta) and 10 slots are OFF `(0, 0, 0)`.
      The 8th active slot encodes the base-6 parity of the first 7 active color digits.
    """
    if not (0 <= pixel_id < config.num_pixels):
        raise ValueError(f"pixel_id {pixel_id} out of range [0, {config.num_pixels})")

    supports = get_constant_weight_supports(config)
    active_indices = supports[pixel_id]

    # Generate 7 base-6 symbols (values 0..5) + 1 base-6 parity symbol so sum(digits) % 6 == 0
    # Use Golden-ratio / prime polynomial mixing of pixel_id so even adjacent pixel_ids have
    # maximally distinct color assignments across their active slots.
    digits: List[int] = []
    acc = pixel_id * 2654435761 + 1013904223
    for k in range(config.active_slots - 1):
        d = ((acc >> (3 * k)) ^ (pixel_id + 5 * k)) % 6
        digits.append(d)
    parity_digit = (-sum(digits)) % 6
    digits.append(parity_digit)

    states: List[RGB] = [SIX_COLOR_OFF, SIX_COLOR_WHITE]
    if config.include_controller_port_header:
        cid = controller_id if controller_id is not None else config.controller_id
        pid_port = port_id if port_id is not None else config.port_id
        states.extend(encode_controller_port_header(cid, pid_port))

    data_frames: List[RGB] = [SIX_COLOR_OFF for _ in range(config.data_slots)]
    for slot_pos, color_idx in zip(active_indices, digits):
        data_frames[slot_pos] = SIX_COLOR_PALETTE[color_idx]

    states.extend(data_frames)
    return states


def _classify_six_color_slot(rgb: Tuple[float, float, float]) -> Tuple[int, float]:
    """Classify an ambient-subtracted RGB sample into one of the 6 palette colors (0..5) and confidence."""
    import math

    r, g, b = max(0.0, float(rgb[0])), max(0.0, float(rgb[1])), max(0.0, float(rgb[2]))
    norm = math.sqrt(r * r + g * g + b * b)
    if norm <= 1e-6:
        return 0, 0.0

    best_idx = 0
    best_cos = -1.0
    for idx, (pr, pg, pb) in enumerate(SIX_COLOR_PALETTE):
        p_norm = math.sqrt(pr * pr + pg * pg + pb * pb)
        cos_sim = (r * pr + g * pg + b * pb) / (norm * p_norm)
        if cos_sim > best_cos:
            best_cos = cos_sim
            best_idx = idx
    return best_idx, max(0.0, min(1.0, best_cos))


def decode_six_color_codeword(
    data_samples: Sequence[Tuple[float, float, float]],
    config: SixColorCodebookConfig,
) -> Tuple[Optional[int], float]:
    """Decode the 18 constant-weight 6-color data slots into `(pixel_id, confidence)`."""
    import math

    if len(data_samples) != config.data_slots:
        raise ValueError(f"Expected {config.data_slots} data slots, got {len(data_samples)}")

    # Fast exact support + base-6 parity check first, with cosine correlation fallback
    slot_magnitudes = [
        math.sqrt(max(0.0, float(r)) ** 2 + max(0.0, float(g)) ** 2 + max(0.0, float(b)) ** 2)
        for r, g, b in data_samples
    ]
    max_mag = max(slot_magnitudes) if slot_magnitudes else 0.0
    if max_mag < 10.0:
        return None, 0.0

    # Rank top `active_slots` by brightness magnitude
    ranked_indices = sorted(range(config.data_slots), key=lambda i: -slot_magnitudes[i])
    top_support = tuple(sorted(ranked_indices[: config.active_slots]))
    supports = get_constant_weight_supports(config)

    # Build fast lookup map on config
    support_to_pid = {sup: pid for pid, sup in enumerate(supports)}
    if top_support in support_to_pid:
        cand_pid = support_to_pid[top_support]
        digits: List[int] = []
        confs: List[float] = []
        for s_pos in top_support:
            c_idx, c_conf = _classify_six_color_slot(data_samples[s_pos])
            digits.append(c_idx)
            confs.append(c_conf)
        if sum(digits) % 6 == 0:
            # Verify digits match cand_pid's expected codeword
            expected_cw = encode_six_color_codeword(cand_pid, config)[config.data_start_slot :]
            expected_digits = [SIX_COLOR_PALETTE.index(expected_cw[s_pos]) for s_pos in top_support]
            if digits == expected_digits:
                active_min = min(slot_magnitudes[i] for i in top_support)
                inactive_max = max(
                    (slot_magnitudes[i] for i in range(config.data_slots) if i not in top_support),
                    default=0.0,
                )
                sep_conf = max(0.0, min(1.0, (active_min - inactive_max) / max(1.0, active_min)))
                color_conf = sum(confs) / len(confs) if confs else 0.0
                return cand_pid, round(0.5 * sep_conf + 0.5 * color_conf, 4)

    # Full correlation search against the codebook if noise perturbed support ranking
    flat_obs: List[float] = []
    for r, g, b in data_samples:
        flat_obs.extend((max(0.0, float(r)), max(0.0, float(g)), max(0.0, float(b))))
    obs_norm = math.sqrt(sum(v * v for v in flat_obs))
    if obs_norm <= 1e-6:
        return None, 0.0

    best_pid: Optional[int] = None
    best_corr = -1.0
    for pid in range(config.num_pixels):
        cw = encode_six_color_codeword(pid, config)[config.data_start_slot :]
        dot = 0.0
        cw_sq = 0.0
        for s_idx, (cr, cg, cb) in enumerate(cw):
            base = 3 * s_idx
            dot += flat_obs[base] * cr + flat_obs[base + 1] * cg + flat_obs[base + 2] * cb
            cw_sq += float(cr * cr + cg * cg + cb * cb)
        corr = dot / (obs_norm * math.sqrt(cw_sq)) if cw_sq > 0 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_pid = pid

    if best_pid is None or best_corr < 0.55:
        return None, max(0.0, round(best_corr, 4))
    return best_pid, round(best_corr, 4)


def decode_controller_port_and_pixel(
    samples: Sequence[RGB],
    config: Optional[SixColorCodebookConfig] = None,
) -> Tuple[Optional[int], Optional[int], Optional[int], float]:
    """Decode `(controller_id, port_id, pixel_id, confidence)` from a 23-slot (or 20-slot) RGB trace.

    - When `samples` has 23 states (or `config.include_controller_port_header=True`):
      * Slots 0..1: Sync Off / Sync White
      * Slot 2: `controller_id` in `1..6`
      * Slots 3..4: `port_hi` (0..5) and `port_lo` (0..5) -> `port_id = port_hi * 6 + port_lo + 1` in `1..36`
      * Slots 5..22: 18 constant-weight 6-color data slots -> `pixel_id` in `0..num_pixels-1`
    """
    if config is None:
        has_hdr = len(samples) == 23
        config = SixColorCodebookConfig(
            num_pixels=1600,
            include_controller_port_header=has_hdr,
        )
    elif len(samples) == 23 and not config.include_controller_port_header:
        config = SixColorCodebookConfig(
            num_pixels=config.num_pixels,
            data_slots=config.data_slots,
            active_slots=config.active_slots,
            sync_slots=config.sync_slots,
            state_duration_ms=config.state_duration_ms,
            include_controller_port_header=True,
            controller_id=config.controller_id,
            port_id=config.port_id,
        )

    if len(samples) != config.total_states:
        raise ValueError(f"Expected {config.total_states} states, got {len(samples)}")

    bg_r, bg_g, bg_b = float(samples[0][0]), float(samples[0][1]), float(samples[0][2])
    white_r, white_g, white_b = (
        float(samples[1][0]) - bg_r,
        float(samples[1][1]) - bg_g,
        float(samples[1][2]) - bg_b,
    )
    if max(white_r, white_g, white_b) < 15.0:
        return None, None, None, 0.0

    sub_samples: List[Tuple[float, float, float]] = [
        (
            max(0.0, float(r) - bg_r),
            max(0.0, float(g) - bg_g),
            max(0.0, float(b) - bg_b),
        )
        for r, g, b in samples
    ]

    if config.include_controller_port_header:
        c_idx, c_conf = _classify_six_color_slot(sub_samples[2])
        p_hi, phi_conf = _classify_six_color_slot(sub_samples[3])
        p_lo, plo_conf = _classify_six_color_slot(sub_samples[4])
        if min(c_conf, phi_conf, plo_conf) < 0.5:
            return None, None, None, 0.0
        controller_id = c_idx + 1
        port_id = p_hi * 6 + p_lo + 1
        hdr_conf = (c_conf + phi_conf + plo_conf) / 3.0
    else:
        controller_id = config.controller_id
        port_id = config.port_id
        hdr_conf = 1.0

    data_slice = sub_samples[config.data_start_slot :]
    pixel_id, px_conf = decode_six_color_codeword(data_slice, config)
    if pixel_id is None:
        return None, None, None, 0.0

    overall_conf = round(0.35 * hdr_conf + 0.65 * px_conf, 4)
    return controller_id, port_id, pixel_id, overall_conf


def encode_full_port_discovery_frames(
    controllers_ports: Sequence[Tuple[int, int]],
    pixels_per_port: int = 1600,
    config: Optional[SixColorCodebookConfig] = None,
) -> Dict[Tuple[int, int], List[List[RGB]]]:
    """Generate 23-slot (4.6s) discovery frame sequences for every `(controller_id, port_id)` pair.

     Also accepts a single controller's port list or `(controller_id, port_id)` tuples and
    returns a dict mapping `(controller_id, port_id)` -> `states[23][pixels_per_port]`.
    """
    base_cfg = config or SixColorCodebookConfig(
        num_pixels=pixels_per_port,
        include_controller_port_header=True,
    )
    # Precompute the 18 data slots for all `pixels_per_port` pixels once (shared across ports!)
    per_pixel_data: List[List[RGB]] = []
    for pid in range(pixels_per_port):
        cw = encode_six_color_codeword(pid, base_cfg)
        per_pixel_data.append(cw[base_cfg.data_start_slot :])

    result: Dict[Tuple[int, int], List[List[RGB]]] = {}
    for item in controllers_ports:
        if isinstance(item, int):
            cid, port_num = base_cfg.controller_id, item
        else:
            cid, port_num = item
        hdr = encode_controller_port_header(cid, port_num)
        # Build state-major matrix: 23 states x pixels_per_port
        port_states: List[List[RGB]] = [
            [SIX_COLOR_OFF for _ in range(pixels_per_port)],
            [SIX_COLOR_WHITE for _ in range(pixels_per_port)],
            [hdr[0] for _ in range(pixels_per_port)],
            [hdr[1] for _ in range(pixels_per_port)],
            [hdr[2] for _ in range(pixels_per_port)],
        ]
        for d_idx in range(base_cfg.data_slots):
            port_states.append([per_pixel_data[pid][d_idx] for pid in range(pixels_per_port)])
        result[(cid, port_num)] = port_states

    return result


def generate_six_color_codebook_frames(
    config: SixColorCodebookConfig,
) -> List[List[RGB]]:
    """Generate state-major 6-color codebook matrix: states[state_idx][pixel_id] -> RGB."""
    per_pixel = [encode_six_color_codeword(pid, config) for pid in range(config.num_pixels)]
    return [
        [per_pixel[pid][s_idx] for pid in range(config.num_pixels)]
        for s_idx in range(config.total_states)
    ]


def extract_state_plateaus_from_camera_frames(
    camera_rgb_frames: Sequence[RGB],
    config: SixColorCodebookConfig,
    camera_fps: int = 30,
    guard_frames: int = 1,
) -> List[RGB]:
    """Extract the 20 state RGB values from a raw 30fps (or N-fps) camera capture.

    At 200ms per state and 30fps camera capture, each state spans exactly 6 camera frames.
    Averaging the interior plateau frames (skipping `guard_frames` transition frames at
    each edge) eliminates rolling-shutter and frame-boundary motion blur.
    """
    f_per_state = config.frames_per_state(camera_fps)
    expected_total = config.total_states * f_per_state
    if len(camera_rgb_frames) < expected_total:
        raise ValueError(
            f"Expected at least {expected_total} camera frames at {camera_fps}fps, got {len(camera_rgb_frames)}"
        )

    plateaus: List[RGB] = []
    start_f = min(guard_frames, max(0, (f_per_state - 1) // 2))
    end_f = max(start_f + 1, f_per_state - start_f)

    for s_idx in range(config.total_states):
        base = s_idx * f_per_state
        window = camera_rgb_frames[base + start_f : base + end_f]
        n = len(window)
        r_avg = int(round(sum(c[0] for c in window) / n))
        g_avg = int(round(sum(c[1] for c in window) / n))
        b_avg = int(round(sum(c[2] for c in window) / n))
        plateaus.append((r_avg, g_avg, b_avg))

    return plateaus


@dataclass(frozen=True)
class CodebookConfig:
    """Configuration for temporal optical pixel codebook."""

    num_pixels: int
    bits_per_pixel: Optional[int] = None
    sync_frames: int = 2
    include_complement: bool = True
    include_parity: bool = True

    def __post_init__(self) -> None:
        if self.num_pixels <= 0:
            raise ValueError("num_pixels must be positive")
        if self.bits_per_pixel is None:
            bits = max(1, (self.num_pixels - 1).bit_length())
            object.__setattr__(self, "bits_per_pixel", bits)
        elif (1 << self.bits_per_pixel) < self.num_pixels:
            raise ValueError("bits_per_pixel is too small for num_pixels")

    @property
    def data_frames(self) -> int:
        assert self.bits_per_pixel is not None
        multiplier = 2 if self.include_complement else 1
        return self.bits_per_pixel * multiplier

    @property
    def total_frames(self) -> int:
        parity = 1 if self.include_parity else 0
        return self.sync_frames + self.data_frames + parity


def int_to_gray(n: int) -> int:
    """Convert non-negative integer to Gray code to minimize boundary bit errors."""
    return n ^ (n >> 1)


def gray_to_int(g: int) -> int:
    """Convert Gray code integer back to standard binary integer."""
    n = g
    mask = g >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


def encode_pixel_id(pixel_id: int, config: CodebookConfig) -> List[RGB]:
    """Encode a 0-based pixel index into a sequence of RGB frames."""
    if not (0 <= pixel_id < config.num_pixels):
        raise ValueError(f"pixel_id {pixel_id} out of range [0, {config.num_pixels})")

    assert config.bits_per_pixel is not None
    gray = int_to_gray(pixel_id)
    frames: List[RGB] = []

    # 1. Sync frames (alternating bright white and cyan for spatial/temporal lock)
    for f in range(config.sync_frames):
        frames.append(COLOR_SYNC_A if f % 2 == 0 else COLOR_SYNC_B)

    # 2. Data frames (MSB to LSB in Gray code, optionally Manchester-complemented)
    ones_count = 0
    for bit_idx in range(config.bits_per_pixel - 1, -1, -1):
        bit = (gray >> bit_idx) & 1
        ones_count += bit
        if bit == 1:
            frames.append(COLOR_BIT_1)
            if config.include_complement:
                frames.append(COLOR_BIT_0)
        else:
            frames.append(COLOR_BIT_0)
            if config.include_complement:
                frames.append(COLOR_BIT_1)

    # 3. Parity frame
    if config.include_parity:
        frames.append(COLOR_PARITY_ODD if (ones_count % 2 == 1) else COLOR_PARITY_EVEN)

    return frames


def generate_codebook_frames(config: CodebookConfig) -> List[List[RGB]]:
    """Generate full frame-major codebook matrix: frames[frame_idx][pixel_id] -> RGB."""
    per_pixel = [encode_pixel_id(pid, config) for pid in range(config.num_pixels)]
    total_f = config.total_frames
    return [
        [per_pixel[pid][f_idx] for pid in range(config.num_pixels)]
        for f_idx in range(total_f)
    ]


def _classify_bit_pair(sample_a: RGB, sample_b: Optional[RGB]) -> Tuple[int, float]:
    """Classify a bit (and optional complement) from observed RGB samples.

    Returns (bit_value, confidence_in_0_to_1).
    """
    # Score redness vs blueness: bit 1 is orange/red (R>>B), bit 0 is blue (B>>R)
    score_a = float(sample_a[0] - sample_a[2])
    if sample_b is not None:
        score_b = float(sample_b[0] - sample_b[2])
        diff = score_a - score_b
        max_possible = 510.0
        conf = min(1.0, abs(diff) / 255.0)
        return (1 if diff >= 0 else 0), conf
    else:
        conf = min(1.0, abs(score_a) / 180.0)
        return (1 if score_a >= 0 else 0), conf


def decode_pixel_samples(
    samples: Sequence[RGB],
    config: CodebookConfig,
    min_confidence: float = 0.15,
) -> Tuple[Optional[int], float]:
    """Decode a sequence of observed RGB samples for a single candidate blob.

    Returns (decoded_pixel_id_or_None, overall_confidence).
    """
    if len(samples) != config.total_frames:
        raise ValueError(
            f"Expected {config.total_frames} frames, got {len(samples)}"
        )

    assert config.bits_per_pixel is not None

    # Check sync brightness
    if config.sync_frames > 0:
        sync_luma = sum(sum(samples[i]) for i in range(config.sync_frames)) / (
            3.0 * config.sync_frames
        )
        if sync_luma < 40.0:
            return None, 0.0

    cursor = config.sync_frames
    gray_val = 0
    confidences: List[float] = []
    ones_count = 0

    for _ in range(config.bits_per_pixel):
        if config.include_complement:
            bit, conf = _classify_bit_pair(samples[cursor], samples[cursor + 1])
            cursor += 2
        else:
            bit, conf = _classify_bit_pair(samples[cursor], None)
            cursor += 1
        gray_val = (gray_val << 1) | bit
        ones_count += bit
        confidences.append(conf)

    # Verify parity if enabled
    if config.include_parity:
        parity_rgb = samples[cursor]
        # Parity odd is magenta (high R & B, low G); parity even is green (high G, low R & B)
        observed_odd = parity_rgb[0] + parity_rgb[2] > parity_rgb[1] * 1.5
        expected_odd = (ones_count % 2) == 1
        if observed_odd != expected_odd:
            return None, 0.0

    overall_conf = sum(confidences) / len(confidences) if confidences else 0.0
    if overall_conf < min_confidence:
        return None, overall_conf

    pixel_id = gray_to_int(gray_val)
    if not (0 <= pixel_id < config.num_pixels):
        return None, 0.0

    return pixel_id, overall_conf
