"""3D Cylindrical Column and 2D Net/Matrix solver for xLights Pixel Mapper.

Reconstructs full 360-degree cylindrical coordinates (theta, y, x, z) from multi-view
camera detections (e.g., 3 to 8 views around a pillar/column) or solves 2D net/matrix
grids with automatic missing-pixel spline/linear interpolation and strand wiring inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from codebook import RGB, SixColorCodebookConfig, encode_six_color_codeword


PIXEL_STATUS_VISIBLE = "VISIBLE"
PIXEL_STATUS_BURIED_OVERLAP = "BURIED_OVERLAP"
PIXEL_STATUS_HIDDEN_NULL_SPLICE = "HIDDEN_NULL_SPLICE"
PIXEL_STATUS_OCCLUDED_BACK_ARC = "OCCLUDED_BACK_ARC"


@dataclass(frozen=True)
class DemixedComponent:
    """Single demixed pixel extracted from a potentially overlapping/spooled 2D spot."""

    pixel_id: int
    weight: float
    correlation: float


def _flatten_normalized_trace(trace_data_slots: Sequence[Tuple[float, float, float]]) -> Tuple[List[float], float]:
    """Flatten 18 RGB data slots into a 54-D vector and return (unit_vec, l2_norm)."""
    vec: List[float] = []
    for r, g, b in trace_data_slots:
        vec.extend((float(r), float(g), float(b)))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-9:
        return [0.0] * len(vec), 0.0
    return [v / norm for v in vec], norm


def _solve_positive_least_squares(
    basis_vectors: Sequence[Sequence[float]],
    target_vector: Sequence[float],
) -> List[float]:
    """Solve small (k <= 6) non-negative linear least squares `min ||B^T w - y||^2` with `w >= 0`.

    Uses exact Gram matrix Cholesky/Gaussian elimination with active-set clamping.
    """
    k = len(basis_vectors)
    if k == 0:
        return []
    dim = len(target_vector)

    # Build k x k Gram matrix G = B B^T and k-vector rhs = B y
    gram = [[0.0] * k for _ in range(k)]
    rhs = [0.0] * k
    for i in range(k):
        bi = basis_vectors[i]
        rhs[i] = sum(bi[d] * target_vector[d] for d in range(dim))
        for j in range(i, k):
            bj = basis_vectors[j]
            val = sum(bi[d] * bj[d] for d in range(dim))
            gram[i][j] = val
            gram[j][i] = val

    # Gaussian elimination with partial pivoting on augmented matrix
    aug = [gram[i][:] + [rhs[i]] for i in range(k)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, k + 1):
            aug[col][j] /= div
        for r in range(k):
            if r != col and abs(aug[r][col]) > 1e-12:
                factor = aug[r][col]
                for j in range(col, k + 1):
                    aug[r][j] -= factor * aug[col][j]

    weights = [max(0.0, aug[i][k]) for i in range(k)]
    return weights


def demix_overlapping_spot(
    temporal_rgb_trace: Sequence[RGB],
    codebook_cfg: SixColorCodebookConfig,
    max_components: int = 4,
    min_weight: float = 0.08,
    min_correlation: float = 0.45,
) -> List[DemixedComponent]:
    """Deterministically demix 1 to 4 overlapping/spooled pixels at the exact same (u, v) spot.

    Uses Orthogonal Matching Pursuit (OMP) / NNLS peeling against the 6-color
    constant-weight codebook so that if multiple pixels share the same camera blob
    (e.g., a tight wrap or buried overlap with brightness weights `w_1, w_2, ...`),
    every constituent `pixel_id` and its relative weight `w_i` is recovered without AI.
    """
    if len(temporal_rgb_trace) == codebook_cfg.total_states:
        slot0 = temporal_rgb_trace[0]
        slot1 = temporal_rgb_trace[1]
        data_slots_raw = temporal_rgb_trace[codebook_cfg.data_start_slot :]
        # Subtract ambient baseline from Slot 0 (All-Off)
        bg_r, bg_g, bg_b = float(slot0[0]), float(slot0[1]), float(slot0[2])
        white_peak = max(
            float(slot1[0]) - bg_r,
            float(slot1[1]) - bg_g,
            float(slot1[2]) - bg_b,
        )
        if white_peak < 15.0:
            return []
        residual_vec: List[float] = []
        for r, g, b in data_slots_raw:
            residual_vec.extend(
                (
                    max(0.0, float(r) - bg_r),
                    max(0.0, float(g) - bg_g),
                    max(0.0, float(b) - bg_b),
                )
            )
    elif len(temporal_rgb_trace) in (20, 23):
        slot0 = temporal_rgb_trace[0]
        slot1 = temporal_rgb_trace[1]
        data_slots_raw = temporal_rgb_trace[-codebook_cfg.data_slots :]
        bg_r, bg_g, bg_b = float(slot0[0]), float(slot0[1]), float(slot0[2])
        white_peak = max(
            float(slot1[0]) - bg_r,
            float(slot1[1]) - bg_g,
            float(slot1[2]) - bg_b,
        )
        if white_peak < 15.0:
            return []
        residual_vec = []
        for r, g, b in data_slots_raw:
            residual_vec.extend(
                (
                    max(0.0, float(r) - bg_r),
                    max(0.0, float(g) - bg_g),
                    max(0.0, float(b) - bg_b),
                )
            )
    elif len(temporal_rgb_trace) == codebook_cfg.data_slots:
        bg_r = bg_g = bg_b = 0.0
        residual_vec = []
        for r, g, b in temporal_rgb_trace:
            residual_vec.extend((max(0.0, float(r)), max(0.0, float(g)), max(0.0, float(b))))
    else:
        raise ValueError(
            f"Expected {codebook_cfg.total_states} total states or {codebook_cfg.data_slots} data slots, "
            f"got {len(temporal_rgb_trace)}"
        )

    dim = len(residual_vec)
    initial_energy = math.sqrt(sum(v * v for v in residual_vec))
    if initial_energy <= 1e-6:
        return []

    # Precompute raw and unit basis vectors for all candidate pixels in the codebook
    raw_codewords: List[List[float]] = []
    unit_codewords: List[List[float]] = []
    cw_norms: List[float] = []

    for pid in range(codebook_cfg.num_pixels):
        states = encode_six_color_codeword(pid, codebook_cfg)[codebook_cfg.data_start_slot :]
        raw_v: List[float] = []
        for r, g, b in states:
            raw_v.extend((float(r), float(g), float(b)))
        u_v, nrm = _flatten_normalized_trace(states)
        raw_codewords.append(raw_v)
        unit_codewords.append(u_v)
        cw_norms.append(nrm)

    selected_pids: List[int] = []
    selected_corrs: Dict[int, float] = {}
    target_vec = residual_vec[:]

    for _ in range(max_components):
        res_norm = math.sqrt(sum(v * v for v in residual_vec))
        if res_norm / initial_energy < 0.05:
            break

        best_pid = -1
        best_corr = -1.0
        best_proj = 0.0

        for pid in range(codebook_cfg.num_pixels):
            if pid in selected_pids:
                continue
            u_v = unit_codewords[pid]
            dot = sum(u_v[d] * residual_vec[d] for d in range(dim))
            corr = dot / res_norm if res_norm > 1e-9 else 0.0
            if corr > best_corr:
                best_corr = corr
                best_pid = pid
                best_proj = dot / cw_norms[pid] if cw_norms[pid] > 1e-9 else 0.0

        if best_pid < 0 or best_corr < min_correlation or best_proj < min_weight:
            break

        selected_pids.append(best_pid)
        selected_corrs[best_pid] = best_corr

        # Re-solve joint non-negative least squares over all selected basis vectors (OMP step)
        basis = [raw_codewords[p] for p in selected_pids]
        weights = _solve_positive_least_squares(basis, target_vec)

        # Update residual = target - sum(w_i * raw_codeword_i)
        residual_vec = target_vec[:]
        for p, w in zip(selected_pids, weights):
            rcw = raw_codewords[p]
            for d in range(dim):
                residual_vec[d] = max(0.0, residual_vec[d] - w * rcw[d])

    if not selected_pids:
        return []

    final_basis = [raw_codewords[p] for p in selected_pids]
    final_weights = _solve_positive_least_squares(final_basis, target_vec)

    results: List[DemixedComponent] = []
    for pid, w in zip(selected_pids, final_weights):
        if w >= min_weight:
            results.append(
                DemixedComponent(
                    pixel_id=pid,
                    weight=round(w, 4),
                    correlation=round(selected_corrs[pid], 4),
                )
            )

    results.sort(key=lambda c: -c.weight)
    return results


@dataclass(frozen=True)
class Observation2D:
    """Single 2D camera observation of a decoded pixel from a known view angle."""

    pixel_id: int          # 0-based pixel index
    u: float               # Horizontal image coordinate (normalized [-1, 1] or pixels)
    v: float               # Vertical image coordinate (upward positive or image y)
    view_angle_deg: float = 0.0  # Camera azimuth angle around column in degrees [0, 360)
    confidence: float = 1.0
    is_buried_overlap: bool = False


@dataclass
class MappedPixel:
    """Solved 2D/3D and unrolled net coordinates for a single pixel."""

    pixel_id: int          # 0-based index (xLights uses pixel_id + 1 as node number)
    x: float               # 3D X or 2D horizontal coordinate
    y: float               # Vertical height coordinate (upward positive)
    z: float = 0.0         # 3D Z depth coordinate (0 for flat 2D matrix)
    theta_deg: float = 0.0 # Cylindrical azimuth angle [0, 360)
    net_x: float = 0.0     # Unrolled 2D net horizontal position
    net_y: float = 0.0     # Unrolled 2D net vertical position
    grid_col: int = 0      # Quantized integer column in xLights Custom Model grid
    grid_row: int = 0      # Quantized integer row in xLights Custom Model grid (0 = top)
    interpolated: bool = False
    confidence: float = 1.0
    status: str = PIXEL_STATUS_VISIBLE


@dataclass
class SolveResult:
    """Complete solved mapping result ready for xLights export and visualization."""

    mode: str              # "cylinder_360" or "matrix_2d"
    num_pixels: int
    grid_width: int
    grid_height: int
    radius: float
    pixels: List[MappedPixel] = field(default_factory=list)

    @property
    def observed_count(self) -> int:
        return sum(1 for p in self.pixels if not p.interpolated)

    @property
    def interpolated_count(self) -> int:
        return sum(1 for p in self.pixels if p.interpolated)

    @property
    def null_splice_pixels(self) -> List[MappedPixel]:
        return [p for p in self.pixels if p.status == PIXEL_STATUS_HIDDEN_NULL_SPLICE]

    def to_grid(self) -> List[List[Optional[int]]]:
        """Build 2D grid[row][col] containing 1-based xLights node indices.

        Pixels classified as `HIDDEN_NULL_SPLICE` (taped/spliced dark jumper pixels)
        are excluded from the active xLights CustomModel grid so effects do not
        render into dark splice jumpers.
        """
        grid: List[List[Optional[int]]] = [
            [None for _ in range(self.grid_width)] for _ in range(self.grid_height)
        ]
        # Place highest-confidence active pixels first, resolving any cell collisions cleanly
        occupied = set()
        active_pixels = [
            p for p in self.pixels if p.status != PIXEL_STATUS_HIDDEN_NULL_SPLICE
        ]
        for p in sorted(active_pixels, key=lambda px: (px.interpolated, -px.confidence, px.pixel_id)):
            r = max(0, min(self.grid_height - 1, p.grid_row))
            c = max(0, min(self.grid_width - 1, p.grid_col))
            if (r, c) not in occupied:
                grid[r][c] = p.pixel_id + 1
                p.grid_row, p.grid_col = r, c
                occupied.add((r, c))
            else:
                # Spiral search for nearest free cell so no active pixel is ever dropped
                placed = False
                max_rad = max(self.grid_width, self.grid_height)
                for dist in range(1, max_rad + 1):
                    for dr in range(-dist, dist + 1):
                        for dc in range(-dist, dist + 1):
                            if abs(dr) != dist and abs(dc) != dist:
                                continue
                            nr, nc = r + dr, c + dc
                            if (
                                0 <= nr < self.grid_height
                                and 0 <= nc < self.grid_width
                                and (nr, nc) not in occupied
                            ):
                                grid[nr][nc] = p.pixel_id + 1
                                p.grid_row, p.grid_col = nr, nc
                                occupied.add((nr, nc))
                                placed = True
                                break
                        if placed:
                            break
                    if placed:
                        break
        return grid


def _circular_mean_deg(angles_weights: Sequence[Tuple[float, float]]) -> float:
    """Compute weighted circular mean of angles in degrees within [0, 360)."""
    sin_sum = sum(w * math.sin(math.radians(a)) for a, w in angles_weights)
    cos_sum = sum(w * math.cos(math.radians(a)) for a, w in angles_weights)
    if abs(sin_sum) < 1e-12 and abs(cos_sum) < 1e-12:
        return 0.0
    angle = math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0
    return angle


def _shortest_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """Return signed shortest angular difference (b - a) in [-180, 180)."""
    return (b_deg - a_deg + 180.0) % 360.0 - 180.0


def _is_front_hidden_null_splice(
    obs_a: Sequence[Observation2D],
    obs_b: Sequence[Observation2D],
    radius: float,
    max_front_angle_deg: float = 65.0,
    max_normalized_chord: float = 0.45,
) -> bool:
    """Return True if an unseen gap between seen pixels `a` and `b` is a hidden null splice.

    When both bounding seen neighbors `a` and `b` are observed in a common camera view
    well inside the front visible face (`|rel_angle| < 65 deg`) and are physically close
    together (`hypot(du, dv)` small relative to radius), the unseen interior pixels are
    taped/spliced dark jumper pixels (`HIDDEN_NULL_SPLICE`) rather than a wrap around
    the occluded back of the column (`OCCLUDED_BACK_ARC`).
    """
    by_view_a = {round(o.view_angle_deg, 3): o for o in obs_a}
    by_view_b = {round(o.view_angle_deg, 3): o for o in obs_b}
    common_views = set(by_view_a.keys()).intersection(by_view_b.keys())

    for v_key in common_views:
        oa = by_view_a[v_key]
        ob = by_view_b[v_key]
        ratio_a = max(-0.999, min(0.999, oa.u / radius))
        ratio_b = max(-0.999, min(0.999, ob.u / radius))
        rel_angle_a = abs(math.degrees(math.asin(ratio_a)))
        rel_angle_b = abs(math.degrees(math.asin(ratio_b)))
        if rel_angle_a < max_front_angle_deg and rel_angle_b < max_front_angle_deg:
            du = oa.u - ob.u
            dv = oa.v - ob.v
            dist = math.hypot(du, dv)
            if dist <= max_normalized_chord * radius:
                return True
    return False


def solve_cylinder_360(
    observations: Sequence[Observation2D],
    num_pixels: int,
    radius: float = 1.0,
    grid_width: int = 36,
    grid_height: int = 30,
    invert_v: bool = False,
) -> SolveResult:
    """Solve 360-degree cylindrical pixel mapping from multi-view 2D camera observations.

    For each view at `view_angle_deg`, horizontal offset `u` normalized by `radius`
    gives local angle `arcsin(clamp(u / radius, -1, 1))`. Views where a pixel is near
    the cylinder silhouette (`|u/radius|` high) are weighted down relative to frontal views.
    Unseen gaps are classified as either:
    - `HIDDEN_NULL_SPLICE`: when bounding seen neighbors `a` and `b` are both well inside
      the front visible face (`|rel_angle| < 65 deg`) and physically close (`hypot(du, dv)` small).
    - `OCCLUDED_BACK_ARC`: when the strand exits one side of the column and wraps around the back,
      interpolated helically across the back arc of the cylinder.
    """
    if num_pixels <= 0:
        raise ValueError("num_pixels must be positive")
    if radius <= 0:
        raise ValueError("radius must be positive")

    by_pixel: Dict[int, List[Observation2D]] = {}
    for obs in observations:
        if 0 <= obs.pixel_id < num_pixels and obs.confidence > 0:
            by_pixel.setdefault(obs.pixel_id, []).append(obs)

    known_thetas: Dict[int, float] = {}
    known_ys: Dict[int, float] = {}
    known_confs: Dict[int, float] = {}
    known_status: Dict[int, str] = {}

    for pid, obs_list in by_pixel.items():
        angle_weights: List[Tuple[float, float]] = []
        y_sum = 0.0
        w_sum = 0.0
        any_buried = any(obs.is_buried_overlap for obs in obs_list)
        for obs in obs_list:
            ratio = max(-0.999, min(0.999, obs.u / radius))
            local_theta_deg = math.degrees(math.asin(ratio))
            global_theta_deg = (obs.view_angle_deg + local_theta_deg) % 360.0
            # Frontal views have higher cos(local_theta) and less foreshortening
            frontal_weight = math.cos(math.radians(local_theta_deg))
            w = max(0.05, obs.confidence * frontal_weight)
            angle_weights.append((global_theta_deg, w))
            y_val = -obs.v if invert_v else obs.v
            y_sum += y_val * w
            w_sum += w

        known_thetas[pid] = _circular_mean_deg(angle_weights)
        known_ys[pid] = y_sum / w_sum
        known_confs[pid] = min(1.0, w_sum / len(obs_list))
        known_status[pid] = (
            PIXEL_STATUS_BURIED_OVERLAP if any_buried else PIXEL_STATUS_VISIBLE
        )

    # Interpolate any missing pixels along the physical strand order
    known_ids = sorted(known_thetas.keys())
    all_thetas: List[float] = [0.0] * num_pixels
    all_ys: List[float] = [0.0] * num_pixels
    is_interp: List[bool] = [False] * num_pixels
    confs: List[float] = [1.0] * num_pixels
    statuses: List[str] = [PIXEL_STATUS_VISIBLE] * num_pixels

    if not known_ids:
        # Fallback helical layout if zero observations provided
        for pid in range(num_pixels):
            frac = pid / max(1, num_pixels - 1)
            all_thetas[pid] = (pid * (360.0 / max(1, grid_width))) % 360.0
            all_ys[pid] = frac
            is_interp[pid] = True
            confs[pid] = 0.0
            statuses[pid] = PIXEL_STATUS_OCCLUDED_BACK_ARC
    else:
        for pid in known_ids:
            all_thetas[pid] = known_thetas[pid]
            all_ys[pid] = known_ys[pid]
            confs[pid] = known_confs[pid]
            statuses[pid] = known_status[pid]

        # Estimate natural helical angular step direction from adjacent visible pairs
        adjacent_steps = [
            _shortest_angle_diff_deg(known_thetas[known_ids[i]], known_thetas[known_ids[i + 1]])
            for i in range(len(known_ids) - 1)
            if known_ids[i + 1] - known_ids[i] == 1
        ]
        mean_step_dir = (
            sum(adjacent_steps) / len(adjacent_steps) if adjacent_steps else 1.0
        )

        # Fill leading missing pixels
        first_k = known_ids[0]
        if first_k > 0:
            if len(known_ids) >= 2:
                second_k = known_ids[1]
                span = second_k - first_k
                d_theta = _shortest_angle_diff_deg(known_thetas[first_k], known_thetas[second_k]) / span
                d_y = (known_ys[second_k] - known_ys[first_k]) / span
            else:
                d_theta, d_y = 0.0, 0.0
            for pid in range(first_k - 1, -1, -1):
                steps = first_k - pid
                all_thetas[pid] = (known_thetas[first_k] - steps * d_theta) % 360.0
                all_ys[pid] = known_ys[first_k] - steps * d_y
                is_interp[pid] = True
                confs[pid] = 0.5
                statuses[pid] = PIXEL_STATUS_OCCLUDED_BACK_ARC

        # Fill interior gaps: distinguish front HIDDEN_NULL_SPLICE vs OCCLUDED_BACK_ARC
        for idx in range(len(known_ids) - 1):
            a = known_ids[idx]
            b = known_ids[idx + 1]
            if b - a > 1:
                span = b - a
                is_null_splice = _is_front_hidden_null_splice(
                    by_pixel[a], by_pixel[b], radius=radius
                )
                short_diff = _shortest_angle_diff_deg(known_thetas[a], known_thetas[b])

                if is_null_splice:
                    d_theta = short_diff
                    gap_status = PIXEL_STATUS_HIDDEN_NULL_SPLICE
                else:
                    gap_status = PIXEL_STATUS_OCCLUDED_BACK_ARC
                    # If only a single camera view is used and the strand exited one limb
                    # and re-entered the opposite limb around the back of the cylinder,
                    # ensure we wrap around the occluded back arc rather than cutting across the front face.
                    distinct_views = {round(o.view_angle_deg, 1) for o in observations}
                    if len(distinct_views) == 1 and abs(short_diff) > 35.0:
                        if mean_step_dir >= 0 and short_diff < 0:
                            d_theta = short_diff + 360.0
                        elif mean_step_dir < 0 and short_diff > 0:
                            d_theta = short_diff - 360.0
                        else:
                            d_theta = short_diff
                    else:
                        d_theta = short_diff

                for pid in range(a + 1, b):
                    t = (pid - a) / span
                    all_thetas[pid] = (known_thetas[a] + t * d_theta) % 360.0
                    all_ys[pid] = known_ys[a] + t * (known_ys[b] - known_ys[a])
                    is_interp[pid] = True
                    confs[pid] = 0.0 if is_null_splice else 0.5 * (known_confs[a] + known_confs[b])
                    statuses[pid] = gap_status

        # Fill trailing missing pixels
        last_k = known_ids[-1]
        if last_k < num_pixels - 1:
            if len(known_ids) >= 2:
                prev_k = known_ids[-2]
                span = last_k - prev_k
                d_theta = _shortest_angle_diff_deg(known_thetas[prev_k], known_thetas[last_k]) / span
                d_y = (known_ys[last_k] - known_ys[prev_k]) / span
            else:
                d_theta, d_y = 0.0, 0.0
            for pid in range(last_k + 1, num_pixels):
                steps = pid - last_k
                all_thetas[pid] = (known_thetas[last_k] + steps * d_theta) % 360.0
                all_ys[pid] = known_ys[last_k] + steps * d_y
                is_interp[pid] = True
                confs[pid] = 0.5
                statuses[pid] = PIXEL_STATUS_OCCLUDED_BACK_ARC

    min_y = min(all_ys)
    max_y = max(all_ys)
    y_span = max(1e-9, max_y - min_y)
    circumference = 2.0 * math.pi * radius

    mapped_pixels: List[MappedPixel] = []
    for pid in range(num_pixels):
        theta_deg = all_thetas[pid] % 360.0
        theta_rad = math.radians(theta_deg)
        y_val = all_ys[pid]

        x_3d = radius * math.sin(theta_rad)
        z_3d = radius * math.cos(theta_rad)
        net_x = (theta_deg / 360.0) * circumference
        net_y = y_val - min_y

        col = int(round((theta_deg / 360.0) * grid_width)) % grid_width
        # Row 0 is top of model in xLights Custom Model grid
        norm_y = (y_val - min_y) / y_span
        row = int(round((1.0 - norm_y) * (grid_height - 1)))
        row = max(0, min(grid_height - 1, row))

        mapped_pixels.append(
            MappedPixel(
                pixel_id=pid,
                x=x_3d,
                y=y_val,
                z=z_3d,
                theta_deg=theta_deg,
                net_x=net_x,
                net_y=net_y,
                grid_col=col,
                grid_row=row,
                interpolated=is_interp[pid],
                confidence=confs[pid],
                status=statuses[pid],
            )
        )

    result = SolveResult(
        mode="cylinder_360",
        num_pixels=num_pixels,
        grid_width=grid_width,
        grid_height=grid_height,
        radius=radius,
        pixels=mapped_pixels,
    )
    # Trigger collision-free grid assignment so grid_col/grid_row match to_grid()
    result.to_grid()
    return result


def solve_matrix_2d(
    observations: Sequence[Observation2D],
    num_pixels: int,
    grid_width: int = 20,
    grid_height: int = 20,
    invert_v: bool = False,
) -> SolveResult:
    """Solve a 2D flat net/matrix layout with automatic missing-pixel interpolation."""
    if num_pixels <= 0:
        raise ValueError("num_pixels must be positive")

    by_pixel: Dict[int, List[Observation2D]] = {}
    for obs in observations:
        if 0 <= obs.pixel_id < num_pixels and obs.confidence > 0:
            by_pixel.setdefault(obs.pixel_id, []).append(obs)

    known_xs: Dict[int, float] = {}
    known_ys: Dict[int, float] = {}
    known_confs: Dict[int, float] = {}

    for pid, obs_list in by_pixel.items():
        w_sum = sum(obs.confidence for obs in obs_list)
        u_mean = sum(obs.u * obs.confidence for obs in obs_list) / w_sum
        v_mean = sum(obs.v * obs.confidence for obs in obs_list) / w_sum
        known_xs[pid] = u_mean
        known_ys[pid] = -v_mean if invert_v else v_mean
        known_confs[pid] = min(1.0, w_sum / len(obs_list))

    known_ids = sorted(known_xs.keys())
    all_xs = [0.0] * num_pixels
    all_ys = [0.0] * num_pixels
    is_interp = [False] * num_pixels
    confs = [1.0] * num_pixels

    if not known_ids:
        for pid in range(num_pixels):
            r = pid // max(1, grid_width)
            c = pid % max(1, grid_width)
            if r % 2 == 1:
                c = max(1, grid_width) - 1 - c
            all_xs[pid] = float(c)
            all_ys[pid] = float(grid_height - 1 - r)
            is_interp[pid] = True
            confs[pid] = 0.0
    else:
        for pid in known_ids:
            all_xs[pid] = known_xs[pid]
            all_ys[pid] = known_ys[pid]
            confs[pid] = known_confs[pid]

        first_k = known_ids[0]
        if first_k > 0:
            if len(known_ids) >= 2:
                second_k = known_ids[1]
                span = second_k - first_k
                dx = (known_xs[second_k] - known_xs[first_k]) / span
                dy = (known_ys[second_k] - known_ys[first_k]) / span
            else:
                dx, dy = 1.0, 0.0
            for pid in range(first_k - 1, -1, -1):
                steps = first_k - pid
                all_xs[pid] = known_xs[first_k] - steps * dx
                all_ys[pid] = known_ys[first_k] - steps * dy
                is_interp[pid] = True
                confs[pid] = 0.5

        for idx in range(len(known_ids) - 1):
            a = known_ids[idx]
            b = known_ids[idx + 1]
            if b - a > 1:
                span = b - a
                for pid in range(a + 1, b):
                    t = (pid - a) / span
                    all_xs[pid] = known_xs[a] + t * (known_xs[b] - known_xs[a])
                    all_ys[pid] = known_ys[a] + t * (known_ys[b] - known_ys[a])
                    is_interp[pid] = True
                    confs[pid] = 0.5 * (known_confs[a] + known_confs[b])

        last_k = known_ids[-1]
        if last_k < num_pixels - 1:
            if len(known_ids) >= 2:
                prev_k = known_ids[-2]
                span = last_k - prev_k
                dx = (known_xs[last_k] - known_xs[prev_k]) / span
                dy = (known_ys[last_k] - known_ys[prev_k]) / span
            else:
                dx, dy = 1.0, 0.0
            for pid in range(last_k + 1, num_pixels):
                steps = pid - last_k
                all_xs[pid] = known_xs[last_k] + steps * dx
                all_ys[pid] = known_ys[last_k] + steps * dy
                is_interp[pid] = True
                confs[pid] = 0.5

    min_x, max_x = min(all_xs), max(all_xs)
    min_y, max_y = min(all_ys), max(all_ys)
    x_span = max(1e-9, max_x - min_x)
    y_span = max(1e-9, max_y - min_y)

    mapped_pixels: List[MappedPixel] = []
    for pid in range(num_pixels):
        x_val = all_xs[pid]
        y_val = all_ys[pid]
        norm_x = (x_val - min_x) / x_span
        norm_y = (y_val - min_y) / y_span

        col = int(round(norm_x * (grid_width - 1)))
        row = int(round((1.0 - norm_y) * (grid_height - 1)))
        col = max(0, min(grid_width - 1, col))
        row = max(0, min(grid_height - 1, row))

        mapped_pixels.append(
            MappedPixel(
                pixel_id=pid,
                x=x_val,
                y=y_val,
                z=0.0,
                theta_deg=norm_x * 360.0,
                net_x=x_val - min_x,
                net_y=y_val - min_y,
                grid_col=col,
                grid_row=row,
                interpolated=is_interp[pid],
                confidence=confs[pid],
            )
        )

    result = SolveResult(
        mode="matrix_2d",
        num_pixels=num_pixels,
        grid_width=grid_width,
        grid_height=grid_height,
        radius=0.0,
        pixels=mapped_pixels,
    )
    result.to_grid()
    return result
