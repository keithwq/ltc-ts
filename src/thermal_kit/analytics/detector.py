"""Physics-aware thermal human detector for MI1602 (160x120 LWIR) frames.

Pure-NumPy implementation featuring:
- Vectorized 3x3 median denoising (eliminates MI1602 single-pixel spikes)
- Dual-path foreground segmentation (radiometric human core + selective adaptive background)
  so a motionless bedridden patient is NEVER absorbed into the background
- Static non-human heat-source rejection (ceiling lamps, heaters, routers)
- Pure-NumPy RLE 8-connected components (< 0.5 ms per 160x120 frame)
- Head-peak guided multi-person blob splitting (critical when caregiver leans over patient)
- Second-moment PCA orientation & bed-ROI overlap computation
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..protocol import HEIGHT, WIDTH
from .config import AnalyticsConfig, BedROI


@dataclass(slots=True)
class Detection:
    """One detected human thermal silhouette in 160x120 sensor coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int
    cx: float
    cy: float
    head_x: float
    head_y: float
    area: int
    max_temp_c: float
    p95_temp_c: float
    mean_temp_c: float
    aspect_ratio: float      # bbox width / height
    orientation_deg: float   # 0 deg = vertical upright, 90 deg = horizontal lying
    bed_overlap: float       # fraction of detection pixels inside BedROI (0..1)
    confidence: float        # 0..1 detection plausibility
    contour_score: float = 1.0  # 0..1 human silhouette/contour plausibility
    is_split: bool = False   # True if separated from a merged multi-person blob
    ml_bed_overlap: float = 0.0  # model-predicted bed support contact/overlap (0..1)

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0 + 1)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0 + 1)

    def to_dict(self) -> dict:
        return {
            "bbox": [self.x0, self.y0, self.x1, self.y1],
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
            "head": [round(self.head_x, 1), round(self.head_y, 1)],
            "area": self.area,
            "max_temp_c": round(self.max_temp_c, 2),
            "p95_temp_c": round(self.p95_temp_c, 2),
            "mean_temp_c": round(self.mean_temp_c, 2),
            "aspect_ratio": round(self.aspect_ratio, 2),
            "orientation_deg": round(self.orientation_deg, 1),
            "bed_overlap": round(self.bed_overlap, 3),
            "confidence": round(self.confidence, 3),
            "contour_score": round(self.contour_score, 3),
            "is_split": self.is_split,
            "ml_bed_overlap": round(self.ml_bed_overlap, 3),
        }


_MEDIAN9_SWAPS: tuple[tuple[int, int], ...] = (
    (1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8),
    (0, 3), (3, 6), (0, 3), (2, 5), (5, 8), (2, 5), (1, 4), (4, 7), (1, 4),
    (2, 4), (4, 6), (2, 4),
)


def median_filter_3x3(img: np.ndarray) -> np.ndarray:
    """Bit-exact pure-NumPy 3x3 median via 21-comparator sorting network (~0.65 ms on 120x160)."""
    padded = np.pad(img, 1, mode="edge")
    h, w = img.shape
    s = [
        padded[dy : dy + h, dx : dx + w].copy()
        for dy in range(3)
        for dx in range(3)
    ]
    for i, j in _MEDIAN9_SWAPS:
        mn = np.minimum(s[i], s[j])
        s[j] = np.maximum(s[i], s[j])
        s[i] = mn
    return s[4]


def gaussian_smooth_5x5(img: np.ndarray) -> np.ndarray:
    """Fast separable 5x5 Gaussian smoothing ([1, 4, 6, 4, 1] / 16)."""
    p = np.pad(img, ((0, 0), (2, 2)), mode="edge")
    tmp = (p[:, :-4] + 4.0 * p[:, 1:-3] + 6.0 * p[:, 2:-2] + 4.0 * p[:, 3:-1] + p[:, 4:]) * 0.0625
    q = np.pad(tmp, ((2, 2), (0, 0)), mode="edge")
    return (q[:-4, :] + 4.0 * q[1:-3, :] + 6.0 * q[2:-2, :] + 4.0 * q[3:-1, :] + q[4:, :]) * 0.0625


def binary_dilate_3x3(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    tmp = mask.copy()
    if w > 1:
        tmp[:, :-1] |= mask[:, 1:]
        tmp[:, 1:] |= mask[:, :-1]
    out = tmp.copy()
    if h > 1:
        out[:-1, :] |= tmp[1:, :]
        out[1:, :] |= tmp[:-1, :]
    return out


def binary_erode_3x3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    out = p[1 : h + 1, 1 : w + 1].copy()
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            out &= p[dy : dy + h, dx : dx + w]
    return out


def max_filter_2d(img: np.ndarray, radius: int = 4) -> np.ndarray:
    """Separable 2D sliding-window maximum filter in pure NumPy."""
    h, w = img.shape
    row_max = img.copy()
    for d in range(1, min(radius + 1, w)):
        np.maximum(row_max[:, d:], img[:, :-d], out=row_max[:, d:])
        np.maximum(row_max[:, :-d], img[:, d:], out=row_max[:, :-d])
    out = row_max.copy()
    for d in range(1, min(radius + 1, h)):
        np.maximum(out[d:, :], row_max[:-d, :], out=out[d:, :])
        np.maximum(out[:-d, :], row_max[d:, :], out=out[:-d, :])
    return out


def connected_components_rle(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Fast 8-connected component labeling via scanline run-length union-find.

    Returns (labels_int32[H, W], num_labels) where background is 0 and components are 1..num_labels.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if not mask.any():
        return labels, 0

    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = mask.view(np.int8)
    diff = np.diff(padded, axis=1)
    sy, sx = np.where(diff == 1)
    _ey, ex = np.where(diff == -1)

    num_runs = len(sy)
    if num_runs == 0:
        return labels, 0

    parent = list(range(num_runs))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Group run indices by row
    row_runs: list[list[tuple[int, int, int]]] = [[] for _ in range(h)]
    for idx in range(num_runs):
        y = int(sy[idx])
        row_runs[y].append((idx, int(sx[idx]), int(ex[idx])))

    # Connect 8-adjacent overlapping runs between consecutive rows
    for y in range(1, h):
        prev_r = row_runs[y - 1]
        curr_r = row_runs[y]
        if not prev_r or not curr_r:
            continue
        i = 0
        j = 0
        n_prev = len(prev_r)
        n_curr = len(curr_r)
        while i < n_prev and j < n_curr:
            p_idx, px0, px1 = prev_r[i]
            c_idx, cx0, cx1 = curr_r[j]
            # 8-connectivity: [px0, px1) overlaps [cx0-1, cx1+1) iff px0 <= cx1 and cx0 <= px1
            if px0 <= cx1 and cx0 <= px1:
                union(p_idx, c_idx)
            if px1 < cx1:
                i += 1
            else:
                j += 1

    # Compress roots to contiguous 1..K labels
    root_to_id: dict[int, int] = {}
    next_id = 0
    for idx in range(num_runs):
        r = find(idx)
        cid = root_to_id.get(r)
        if cid is None:
            next_id += 1
            cid = next_id
            root_to_id[r] = cid
        labels[int(sy[idx]), int(sx[idx]) : int(ex[idx])] = cid

    return labels, next_id


def _compute_orientation_deg(ys: np.ndarray, xs: np.ndarray) -> float:
    """Return principal-axis tilt angle in degrees from vertical (0=upright, 90=horizontal)."""
    if len(xs) < 6:
        return 0.0
    dx = xs.astype(np.float64) - float(xs.mean())
    dy = ys.astype(np.float64) - float(ys.mean())
    cxx = float(np.dot(dx, dx))
    cyy = float(np.dot(dy, dy))
    cxy = float(np.dot(dx, dy))
    # Skip nearly circular blobs (angle unreliable)
    trace = cxx + cyy
    if trace < 1e-6:
        return 0.0
    disc = math.hypot(cxx - cyy, 2.0 * cxy)
    lam1 = 0.5 * (trace + disc)
    lam2 = max(1e-6, 0.5 * (trace - disc))
    if lam1 / lam2 < 1.25:
        return 45.0
    # Eigenvector for largest eigenvalue lam1
    angle_from_x = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    # Convert angle from x-axis to angle from y-axis (vertical) in [0, 90]
    vx = math.cos(angle_from_x)
    vy = math.sin(angle_from_x)
    tilt_rad = math.atan2(abs(vx), abs(vy))
    return math.degrees(tilt_rad)


def _bed_mask_from_roi(bed_roi: BedROI | None) -> np.ndarray | None:
    if bed_roi is None:
        return None
    return bed_roi.build_mask()


def evaluate_human_contour(
    comp_mask: np.ndarray,
    t_med: np.ndarray,
    *,
    mount_mode: str,
    floor_zone_y_ratio: float,
    bed_overlap: float,
    core_floor: float,
    mean_still_age: float = 0.0,
    mean_motion: float = 1.0,
) -> tuple[bool, float, str]:
    """Evaluate whether a thermal blob conforms to a plausible human silhouette & anatomy.

    Distinguishes genuine humans (standing, sitting, head+shoulders close-up, outstretched arms,
    lying in bed, fallen on floor) from non-human thermal interferences such as:
    - Ceiling LED strips / fluorescent light bars (elongated upper-frame horizontal/tilted bars)
    - Recessed ceiling downlights / spotlights (shallow top-glued uniform warm spots)
    - Rigid boxy appliances / monitors / heaters (high rectangular extent, flat width profile,
      uniform internal temperature, motionless)
    - Thin heating pipes / structural beams

    Returns (accepted, contour_score_0_to_1, reject_reason).
    """
    ys, xs = np.where(comp_mask)
    area = len(xs)
    if area < 12:
        return False, 0.0, "too_small"

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    ar = bw / float(bh)
    extent = area / float(bw * bh)
    orient = _compute_orientation_deg(ys, xs)
    cy = float(ys.mean())
    cy_norm = cy / float(HEIGHT)
    y1_norm = y1 / float(HEIGHT)

    # Row-width silhouette profile: top 25% (head crown), middle 33% (torso), bottom 25% (shoulders/base)
    sub = comp_mask[y0 : y1 + 1, x0 : x1 + 1]
    row_w = sub.sum(axis=1).astype(np.float32)
    h = len(row_w)
    w_top = float(row_w[: max(1, h // 4)].mean()) / bw
    w_mid = float(row_w[h // 3 : max(h // 3 + 1, (2 * h) // 3)].mean()) / bw
    w_bot = float(row_w[max(0, (3 * h) // 4) :].mean()) / bw

    temps = t_med[ys, xs]
    max_t = float(temps.max())
    p95_t = float(np.percentile(temps, 95))
    p25_t = float(np.percentile(temps, 25))
    t_spread = p95_t - p25_t

    # Universal extreme thin strip / pipe / slit rejection
    if min(bw, bh) < 6 and max(bw, bh) > 22:
        return False, 0.05, "thin_linear_strip"
    if ar > 4.2 or ar < 0.14:
        return False, 0.08, "extreme_aspect_ratio"

    if mount_mode == "top_down":
        # Overhead view: humans appear as compact ovals/head+shoulders (not long rigid bars)
        if ar > 3.2 or ar < 0.30:
            return False, 0.12, "topdown_elongated_bar"
        if bed_overlap < 0.15 and extent >= 0.84 and min(w_top, w_mid, w_bot) >= 0.78 and t_spread < 2.2 and mean_still_age > 5.0:
            return False, 0.15, "topdown_rigid_box_fixture"
        shape_s = 1.0 - min(0.6, abs(math.log(max(0.25, ar))) * 0.45)
        therm_s = float(np.clip((t_spread - 1.0) / 4.0, 0.2, 1.0))
        score = float(np.clip(0.55 * shape_s + 0.45 * therm_s, 0.0, 1.0))
        return True, score, ""

    # ---- side_angled camera geometry & anatomical human silhouette verification ----
    floor_y = floor_zone_y_ratio * HEIGHT
    is_bed = bed_overlap >= 0.18
    is_floor_lying = (y1 >= floor_y) and (cy >= 0.54 * HEIGHT)
    can_be_horizontal = is_bed or is_floor_lying
    # Head-above-shoulder/arm taper: genuine upright/seated human extending an arm sideways
    # has a distinct narrow head crown on top and wider shoulder/arm body below (low extent)
    has_head_shoulder_taper = (w_top <= max(w_mid, w_bot) * 0.72) and (extent <= 0.74)

    # Rule C1: Ceiling / upper-half non-human fixtures (LED strips, fluorescent tubes, downlights)
    # Ceiling fixtures are static rigid heat sources; actively moving humans passing near the top
    # border of the room have significant frame motion, near-zero still age, and organic silhouette.
    is_moving_human_cue = (mean_motion >= 0.55) and (mean_still_age < 2.0) and (extent < 0.84)
    if not is_bed and y1_norm < 0.56:
        # C1a: Horizontal / tilted bar hovering in upper half of room (ceiling light strips / AC vents)
        if (ar >= 1.52 or (orient >= 58.0 and not (is_moving_human_cue and area >= 300))) and not (
            y1_norm >= 0.48 and has_head_shoulder_taper
        ):
            return False, 0.06, "upper_horizontal_bar"
        # C1b: Top-heavy inverted profile pinned near ceiling
        if y0 <= 14 and w_top >= 0.62 and w_top > w_bot * 1.22 and not is_moving_human_cue:
            return False, 0.10, "ceiling_top_heavy_fixture"
        # C1c: Compact ceiling-glued downlight / spotlight (shallow top blob with flat/cooler profile
        # or static fixture behavior; preserves a tall/occluded person's hot 33C+ head with facial contrast!)
        if y0 <= 8 and y1_norm < 0.42 and bh <= 44 and not (is_moving_human_cue and area >= 220):
            is_flat_or_cool_lamp = (max_t < 31.8) or (t_spread < 2.4) or (w_top >= 0.72)
            is_static_lamp = (mean_still_age > 3.5) and (mean_motion < 0.45)
            if is_flat_or_cool_lamp or is_static_lamp:
                return False, 0.08, "ceiling_glued_fixture"
        # C1d: Small uniform-temperature spotlight/downlight floating in upper ceiling band
        if y1_norm < 0.40 and t_spread < 2.6 and area < 620 and not (is_moving_human_cue and area >= 220):
            return False, 0.14, "ceiling_uniform_downlight"

    # Rule C2: Non-bed, non-floor wide horizontal bar without human head-shoulder taper
    if not can_be_horizontal and ar >= 2.15 and not has_head_shoulder_taper:
        return False, 0.14, "midair_horizontal_bar"

    # Rule C3: Rigid rectangular slab/box appliance (monitor, panel heater, router)
    is_boxy_slab = extent >= 0.78 and min(w_top, w_mid, w_bot) >= 0.72 and w_top >= 0.74
    if not is_bed and is_boxy_slab and t_spread < 2.6:
        if y1_norm < 0.64 or (mean_still_age > 5.0 and mean_motion < 0.45):
            return False, 0.16, "rigid_rectangular_appliance"

    # Rule C4: Multi-cue human contour score (0..1)
    # 1) Silhouette profile score
    if can_be_horizontal and ar >= 1.15:
        # Lying in bed or fallen on floor: allow horizontal aspect ratio
        profile_score = 0.82 if extent <= 0.82 else 0.65
    elif has_head_shoulder_taper:
        profile_score = 0.96
    elif 0.28 <= ar <= 1.45:
        # Upright standing / close-up head+shoulders / seated torso
        taper_bonus = 0.15 if w_top < max(w_mid, w_bot) * 0.92 else 0.0
        profile_score = min(1.0, 0.74 + taper_bonus - (0.22 if is_boxy_slab else 0.0))
    else:
        profile_score = 0.45

    if y0 <= 10 and y1_norm < 0.55 and w_top > w_bot * 1.15:
        profile_score *= 0.45

    # 2) Internal anatomical thermal structure score (skin core vs clothing/hair gradient)
    # Note: small/distant faces or synthetic uniform blobs have moderate spread (~1.5-2.5C)
    spread_score = float(np.clip((t_spread - 0.6) / 4.2, 0.22, 1.0))
    core_bonus = float(np.clip((max_t - (core_floor - 1.0)) / 5.0, 0.25, 1.0))
    thermal_score = 0.60 * spread_score + 0.40 * core_bonus

    # 3) Vertical room plausibility (penalize hovering near top ceiling without lower-body support)
    if is_bed or y1_norm >= 0.55:
        spatial_score = 1.0
    elif y1_norm >= 0.42:
        spatial_score = 0.72
    else:
        spatial_score = 0.35

    # 4) Organic extent score (penalize ultra-sparse speckles or rigid full rectangles)
    if 0.30 <= extent <= 0.78:
        extent_score = 1.0
    elif extent > 0.78:
        extent_score = max(0.35, 1.0 - (extent - 0.78) * 2.5)
    else:
        extent_score = max(0.45, extent / 0.30)

    contour_score = float(
        np.clip(
            0.38 * profile_score + 0.28 * thermal_score + 0.22 * spatial_score + 0.12 * extent_score,
            0.0,
            1.0,
        )
    )

    # Extra guard: borderline contour shape that stays completely rigid for > 8s outside bed
    if not is_bed and contour_score < 0.60 and mean_still_age > 8.0 and mean_motion < 0.38 and y1_norm < 0.70:
        return False, contour_score * 0.5, "static_borderline_fixture"

    return True, contour_score, ""


class ThermalHumanDetector:
    """Stateful physics-aware human detector with adaptive background & static-heat suppression."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self.bg: np.ndarray | None = None
        self.prev_temp: np.ndarray | None = None
        self.prev_ambient: float | None = None
        self._prev_raw: np.ndarray | None = None
        self._ema_temp: np.ndarray | None = None
        self._noise_samples: int = 0
        self.last_estimated_noise_c: float = 0.0
        self.last_sw_denoise_active: bool = False
        self.last_camera_handling: bool = False
        self._cached_bed_key: tuple | None = None
        self._cached_bed_mask: np.ndarray | None = None
        self.elapsed_s: float = 0.0
        self.static_hot_age: np.ndarray = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.raw_still_age: np.ndarray = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.last_ambient_c: float = 20.0
        self.last_fg_pixel_count: int = 0
        self.last_rejected_contour_count: int = 0
        self.last_t_med: np.ndarray | None = None
        self.last_frame_diff: np.ndarray | None = None
        self.last_confirmed_human_mask: np.ndarray | None = None

    def reset(self) -> None:
        self.bg = None
        self.prev_temp = None
        self.prev_ambient = None
        self._prev_raw = None
        self._ema_temp = None
        self._noise_samples = 0
        self.last_estimated_noise_c = 0.0
        self.last_sw_denoise_active = False
        self.last_camera_handling = False
        self._cached_bed_key = None
        self._cached_bed_mask = None
        self.elapsed_s = 0.0
        self.static_hot_age.fill(0.0)
        self.raw_still_age.fill(0.0)
        self.last_ambient_c = 20.0
        self.last_fg_pixel_count = 0
        self.last_rejected_contour_count = 0
        self.last_t_med = None
        self.last_frame_diff = None
        self.last_confirmed_human_mask = None

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self._cached_bed_key = None
        self._cached_bed_mask = None

    def _get_bed_mask(self) -> np.ndarray | None:
        roi = self.cfg.bed_roi
        if roi is None:
            self._cached_bed_key = None
            self._cached_bed_mask = None
            return None
        key = (roi.x0, roi.y0, roi.x1, roi.y1, tuple(roi.polygon) if roi.polygon else None)
        if key != self._cached_bed_key:
            self._cached_bed_key = key
            self._cached_bed_mask = _bed_mask_from_roi(roi)
        return self._cached_bed_mask

    def detect(self, temp_c: np.ndarray, dt_s: float = 0.2) -> list[Detection]:
        """Run human thermal detection on one (120, 160) float32 Celsius frame."""
        dt = float(np.clip(dt_s, 0.02, 2.0))
        self.elapsed_s += dt

        # 1. Raw median denoise + close-up camera-handling guard BEFORE noise estimation or bg init
        raw_f32 = temp_c.astype(np.float32, copy=False)
        t_med = median_filter_3x3(raw_f32)
        t_amb = float(np.percentile(t_med, 25))
        self.last_ambient_c = t_amb

        # Guard against close-up handheld camera mounting / lens-covering frames (e.g. startup face close-up)
        # BEFORE updating noise stats, temporal EMA, or the room background model.
        hot_frac = float((t_med >= 29.0).mean())
        if self.cfg.camera_handling_hot_frac > 0.0 and hot_frac >= self.cfg.camera_handling_hot_frac:
            self.last_camera_handling = True
            self._prev_raw = None
            self._ema_temp = None
            self.last_t_med = t_med
            self.last_frame_diff = np.zeros_like(t_med)
            self.last_fg_pixel_count = 0
            self.last_rejected_contour_count = 0
            self.last_confirmed_human_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
            self.prev_temp = t_med
            return []
        self.last_camera_handling = False

        # Estimate raw temporal noise floor: when hardware MI48 filtering is OFF (~1.5C snow),
        # engage motion-adaptive temporal EMA automatically; bypass cleanly once hardware filter is ON (<0.45C).
        if self._prev_raw is not None:
            mad = float(np.median(np.abs(raw_f32[::2, ::2] - self._prev_raw[::2, ::2])))
            inst_noise = (mad / 0.67448975) / 1.41421356
            self._noise_samples += 1
            if self._noise_samples <= 3:
                self.last_estimated_noise_c = inst_noise
            else:
                self.last_estimated_noise_c = 0.85 * self.last_estimated_noise_c + 0.15 * inst_noise
            if self.cfg.auto_denoise_high_noise:
                if not self.last_sw_denoise_active and max(inst_noise, self.last_estimated_noise_c) >= 0.70:
                    self.last_sw_denoise_active = True
                elif self.last_sw_denoise_active and self.last_estimated_noise_c < 0.45:
                    self.last_sw_denoise_active = False
            else:
                self.last_sw_denoise_active = False
        self._prev_raw = raw_f32.copy()

        if self.last_sw_denoise_active:
            if self._ema_temp is None:
                self._ema_temp = t_med.copy()
            else:
                ema_diff = np.abs(t_med - self._ema_temp)
                ema_alpha = np.where(ema_diff > 2.4, 0.85, 0.35).astype(np.float32)
                self._ema_temp = (1.0 - ema_alpha) * self._ema_temp + ema_alpha * t_med
            t_med = self._ema_temp
            t_amb = float(np.percentile(t_med, 25))
            self.last_ambient_c = t_amb
        else:
            self._ema_temp = t_med

        # 2. Initialize background safely: clamp warm pixels so anyone already in frame
        #    (e.g. a bedridden elderly patient present at boot) is NOT baked into background.
        if self.bg is None:
            self.bg = np.minimum(t_med, t_amb + 3.0).astype(np.float32)
            self.prev_temp = t_med.copy()
            self.prev_ambient = t_amb
        else:
            # Track global room temperature / sensor Tdie drift uniformly without absorbing humans
            if self.prev_ambient is not None:
                amb_delta = t_amb - self.prev_ambient
                if abs(amb_delta) < 1.5:
                    self.bg += 0.25 * amb_delta
            self.prev_ambient = t_amb

        bed_mask = self._get_bed_mask()

        # 3. Dual-path thermal foreground segmentation with winter cold-room adaptation (<19C)
        delta_bg = t_med - self.bg
        valid_upper = t_med <= self.cfg.human_temp_max_c

        cold_shift = max(0.0, 19.0 - t_amb)
        if cold_shift > 0.0:
            # Cold winter rooms (e.g. 14C unheated rural bedroom): hair, winter coats & thick quilts
            # drop to 23-28C while staying +8..14C above the cold floor/mattress.
            torso_floor = max(16.0, min(self.cfg.human_temp_min_c, t_amb + 2.4))
            base_core = self.cfg.head_core_min_c - min(4.2, cold_shift * 0.78)
            base_bed = self.cfg.bed_blanket_core_min_c - min(4.5, cold_shift * 0.88)
        else:
            torso_floor = max(min(self.cfg.human_temp_min_c, t_amb + 2.2), 19.5)
            base_core = self.cfg.head_core_min_c
            base_bed = self.cfg.bed_blanket_core_min_c

        core_floor = min(max(base_core, t_amb + 6.5), 31.8)

        # Absolute radiometric skin-core path: guarantees exposed faces/heads (e.g. seated/distant person
        # whose background drifted) are NEVER lost even if bg partially warmed.
        abs_core_floor = min(max(base_core + 0.4, t_amb + 7.5), 32.5)
        abs_core_mask = (t_med >= abs_core_floor) & valid_upper & (self.static_hot_age < self.cfg.static_fixture_age_s)

        torso_mask = (t_med >= torso_floor) & valid_upper & (delta_bg >= self.cfg.delta_bg_thresh_c)
        core_mask = (
            ((t_med >= core_floor) & valid_upper & (delta_bg >= max(1.2, self.cfg.delta_bg_thresh_c * 0.55)))
            | abs_core_mask
        )

        # Blanket-covered bedridden mode inside Bed ROI
        bed_core_floor = min(max(base_bed, t_amb + (6.2 if cold_shift > 0.0 else 4.2)), 29.8)
        if bed_mask is not None:
            bed_core_mask = bed_mask & (t_med >= bed_core_floor) & valid_upper & (delta_bg >= 1.6)
            core_mask = core_mask | bed_core_mask

        fg_raw = torso_mask | core_mask

        # Morphological open (kill 1-px noise) then close (bridge eyeglasses/collar gaps)
        fg_clean = binary_dilate_3x3(binary_erode_3x3(fg_raw))
        fg_clean = binary_erode_3x3(binary_dilate_3x3(fg_clean))

        # 4. Connected components & human-plausibility verification
        labels, n_comp = connected_components_rle(fg_clean)
        # Two-pass 5x5 Gaussian creates a smooth head dome (bridges eyeglasses cold spots cleanly)
        t_smooth = gaussian_smooth_5x5(gaussian_smooth_5x5(t_med)) if n_comp > 0 else t_med
        frame_diff = np.abs(t_med - self.prev_temp) if self.prev_temp is not None else np.zeros_like(t_med)

        confirmed_human_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        rejected_fixture_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        rejected_contour_count = 0
        detections: list[Detection] = []
        valid_components: list[dict] = []

        for cid in range(1, n_comp + 1):
            comp_mask = labels == cid
            area = int(comp_mask.sum())
            if area < self.cfg.min_blob_area or area > self.cfg.max_blob_area:
                continue

            comp_temps = t_med[comp_mask]
            max_t = float(comp_temps.max())
            p95_t = float(np.percentile(comp_temps, 95))
            core_px = int((core_mask & comp_mask).sum())
            bed_ov = float((comp_mask & bed_mask).sum() / area) if bed_mask is not None else 0.0

            mean_age = float(self.static_hot_age[comp_mask].mean())
            mean_raw_still = float(self.raw_still_age[comp_mask].mean())
            mean_motion = float(frame_diff[comp_mask].mean())

            # Reject static non-human warm fixtures (e.g. ceiling lamp max~26.5C, p95~24.5C)
            has_head_core = (core_px >= 4 and max_t >= core_floor) or (p95_t >= core_floor - 0.4)
            bed_p95_floor = min(max(base_bed, t_amb + (6.0 if cold_shift > 0.0 else 4.0)), 29.5)
            has_bed_blanket_core = bed_ov >= 0.25 and (
                (p95_t >= bed_p95_floor - 0.5 and max_t >= bed_p95_floor)
                or (core_px >= 6 and max_t >= bed_p95_floor)
            )
            # Cold winter-room (<17C) thick-coated off-bed human path: when a person in a winter
            # down jacket turns away from the camera or falls face-down, outer garment temperature
            # is ~22.5-25.2C (+8..10.5C above a 14.5C room) with a large organic human silhouette.
            # Strictly off-bed (bed_ov < 0.25) so freshly vacated cooling mattresses never trigger.
            has_winter_clothed_body = (
                cold_shift >= 2.0
                and bed_ov < 0.25
                and area >= 450
                and max_t >= t_amb + 7.8
                and p95_t >= t_amb + 5.6
                and (mean_motion >= 0.35 or mean_raw_still < 6.0 or max_t >= t_amb + 9.2)
            )

            if not has_head_core and not has_bed_blanket_core and not has_winter_clothed_body:
                continue

            ys_c, xs_c = np.where(comp_mask)
            x0_c, x1_c = int(xs_c.min()), int(xs_c.max())
            y0_c, y1_c = int(ys_c.min()), int(ys_c.max())

            # Reject overly rigid, low-peak non-bed fixtures that have stayed completely still
            # for > static_fixture_age_s without genuine human face-core temperature (>= 31.0C).
            # Preserve large floor-zone tracked humans (e.g. an unconscious fallen patient in winter
            # clothes whose static_hot_age stays 0 because they were already tracked!).
            is_large_floor_tracked = (
                y1_c >= self.cfg.floor_zone_y_ratio * HEIGHT
                and area >= 550
                and mean_age < 2.0
                and max_t >= core_floor - 1.2
            )
            still_metric = mean_age if is_large_floor_tracked else max(mean_age, mean_raw_still)
            if (
                bed_ov < 0.15
                and max_t < 31.0
                and still_metric > self.cfg.static_fixture_age_s
                and mean_motion < 0.45
            ):
                rejected_fixture_mask |= comp_mask
                continue

            # Human Silhouette & Contour Verifier (filters out ceiling LED bars, downlights,
            # rigid boxy monitors/appliances & non-human heat interferences)
            contour_score = 1.0
            if self.cfg.contour_filter_enabled:
                ok_contour, contour_score, _reason = evaluate_human_contour(
                    comp_mask,
                    t_med,
                    mount_mode=self.cfg.mount_mode,
                    floor_zone_y_ratio=self.cfg.floor_zone_y_ratio,
                    bed_overlap=bed_ov,
                    core_floor=core_floor,
                    mean_still_age=mean_raw_still,
                    mean_motion=mean_motion,
                )
                if not ok_contour or contour_score < self.cfg.min_contour_score:
                    rejected_fixture_mask |= comp_mask
                    rejected_contour_count += 1
                    continue

            valid_components.append({
                "mask": comp_mask,
                "area": area,
                "x0": x0_c,
                "y0": y0_c,
                "x1": x1_c,
                "y1": y1_c,
                "cx": float(xs_c.mean()),
                "cy": float(ys_c.mean()),
                "max_t": max_t,
                "bed_ov": bed_ov,
                "contour_score": contour_score,
            })

        # Merge same-person detached limb/hand fragments (especially a solo patient's exposed warm
        # hand in bed or a clothing-fold split torso) BEFORE multi-person splitting so a single
        # lying patient is never miscounted as "patient + caregiver" (反假服务 critical guard!).
        merged_components = self._merge_same_person_fragments(valid_components, bed_mask)

        for comp in merged_components:
            comp_mask = comp["mask"]
            area = comp["area"]
            bw = comp["x1"] - comp["x0"] + 1
            contour_score = comp["contour_score"]
            bed_ov = comp["bed_ov"]

            # 5. Head-peak guided splitting for merged multi-person blobs
            if area >= self.cfg.split_min_area and bw >= 34:
                split_dets = self._split_if_multi_person(
                    comp_mask, t_med, t_smooth, bed_mask, core_floor, t_amb, bed_ov=bed_ov
                )
            else:
                split_dets = []

            if split_dets:
                for sd in split_dets:
                    sd.contour_score = contour_score
                detections.extend(split_dets)
                confirmed_human_mask |= comp_mask
            else:
                det = self._build_detection(
                    comp_mask, t_med, t_smooth, bed_mask, t_amb, is_split=False, contour_score=contour_score
                )
                if det is not None:
                    detections.append(det)
                    confirmed_human_mask |= comp_mask

        self.last_fg_pixel_count = int(confirmed_human_mask.sum())
        self.last_rejected_contour_count = rejected_contour_count
        self.last_t_med = t_med
        self.last_frame_diff = frame_diff
        self.last_confirmed_human_mask = confirmed_human_mask

        # 6. Selective background & static-heat age update
        # Dilate confirmed human mask twice (~2 px halo) so clothed torsos/shoulders around
        # a seated or bedridden human NEVER bleed into the background model!
        protected_mask = binary_dilate_3x3(binary_dilate_3x3(confirmed_human_mask))
        # Protect warm cores EXCEPT explicitly contour-rejected non-human fixtures so ceiling
        # lights/bars quickly absorb into bg instead of staying deadlocked forever!
        fixture_dilated = binary_dilate_3x3(rejected_fixture_mask) if rejected_fixture_mask.any() else rejected_fixture_mask
        warm_protect = protected_mask | (((t_med >= core_floor) & valid_upper) & (~fixture_dilated))

        still_mask = frame_diff < 0.55
        self.raw_still_age = np.where(
            (frame_diff < 0.48) & (t_med > t_amb + 2.5),
            np.minimum(self.raw_still_age + dt, 120.0),
            np.maximum(self.raw_still_age - dt * 2.5, 0.0),
        )
        self.static_hot_age = np.where(
            still_mask & (t_med > t_amb + 2.5) & (~protected_mask),
            np.minimum(self.static_hot_age + dt, 120.0),
            np.maximum(self.static_hot_age - dt * 2.0, 0.0),
        )
        # Accelerate static_hot_age on contour-rejected fixtures so abs_core_mask drops them cleanly
        if fixture_dilated.any():
            self.static_hot_age = np.where(
                fixture_dilated & still_mask,
                np.minimum(self.static_hot_age + dt * 4.0, 120.0),
                self.static_hot_age,
            )

        # Background adapts ONLY on non-human pixels; rejected fixtures adapt faster up to +15C.
        # Inside BedROI, cap background target tightly near ambient (+2.8C) so a motionless
        # blanket-covered patient can NEVER be absorbed into the background model!
        alpha = 0.08 if self.elapsed_s < self.cfg.bg_warmup_s else self.cfg.bg_alpha_steady
        adapt_mask = ~warm_protect
        normal_bg_target = np.minimum(t_med, t_amb + 9.0)
        if bed_mask is not None:
            normal_bg_target = np.where(bed_mask, np.minimum(t_med, t_amb + 2.8), normal_bg_target)
        bg_target = np.where(
            fixture_dilated,
            np.minimum(t_med, t_amb + 15.0),
            normal_bg_target,
        )
        eff_alpha = np.where(fixture_dilated & adapt_mask, max(alpha, 0.16), alpha)
        if bed_mask is not None:
            eff_alpha = np.where(bed_mask & (~fixture_dilated) & (t_med > t_amb + 2.5), alpha * 0.25, eff_alpha)
        self.bg = np.where(adapt_mask, (1.0 - eff_alpha) * self.bg + eff_alpha * bg_target, self.bg)
        self.prev_temp = t_med

        # Sort deterministically left-to-right for stable ordering
        detections.sort(key=lambda d: (d.cx, d.cy))
        return detections

    def _merge_same_person_fragments(
        self,
        components: list[dict],
        bed_mask: np.ndarray | None,
    ) -> list[dict]:
        """Merge detached limbs (e.g. a solo patient's exposed hand in bed) and clothing-fold
        split fragments back into their parent body component.
        """
        if len(components) <= 1:
            return components

        ordered = sorted(components, key=lambda c: c["area"], reverse=True)
        merged: list[dict] = []
        for comp in ordered:
            target_idx: int | None = None
            best_dist = math.inf
            for i, parent in enumerate(merged):
                gx = max(0, max(parent["x0"] - comp["x1"], comp["x0"] - parent["x1"]))
                gy = max(0, max(parent["y0"] - comp["y1"], comp["y0"] - parent["y1"]))
                box_gap = math.hypot(float(gx), float(gy))
                c_dist = math.hypot(parent["cx"] - comp["cx"], parent["cy"] - comp["cy"])

                # M1: Small in-bed limb / hand / forearm beside primary in-bed person
                is_in_bed_limb = (
                    parent["bed_ov"] >= 0.35
                    and comp["bed_ov"] >= 0.55
                    and comp["area"] <= 280
                    and box_gap <= 22.0
                    and c_dist <= 48.0
                    and (comp["max_t"] <= parent["max_t"] - 1.4 or comp["area"] <= parent["area"] * 0.35)
                )
                # M2: Winter clothing-fold / zipper splitting one body into overlapping halves
                is_fold_split = (
                    box_gap <= 4.0
                    and c_dist < max(18.0, float(self.cfg.min_head_sep_px) * 0.85)
                )
                # M3: Tiny detached outstretched hand/foot right next to a larger human body
                is_tiny_limb = (
                    comp["area"] <= 140
                    and comp["area"] <= parent["area"] * 0.22
                    and box_gap <= 14.0
                    and comp["max_t"] <= parent["max_t"] - 1.2
                )
                if (is_in_bed_limb or is_fold_split or is_tiny_limb) and c_dist < best_dist:
                    best_dist = c_dist
                    target_idx = i

            if target_idx is None:
                merged.append(comp)
            else:
                p = merged[target_idx]
                new_mask = p["mask"] | comp["mask"]
                new_area = int(new_mask.sum())
                p["mask"] = new_mask
                p["x0"] = min(p["x0"], comp["x0"])
                p["y0"] = min(p["y0"], comp["y0"])
                p["x1"] = max(p["x1"], comp["x1"])
                p["y1"] = max(p["y1"], comp["y1"])
                tot_a = float(max(1, p["area"] + comp["area"]))
                p["cx"] = (p["cx"] * p["area"] + comp["cx"] * comp["area"]) / tot_a
                p["cy"] = (p["cy"] * p["area"] + comp["cy"] * comp["area"]) / tot_a
                p["area"] = new_area
                p["max_t"] = max(p["max_t"], comp["max_t"])
                p["bed_ov"] = float((new_mask & bed_mask).sum() / new_area) if bed_mask is not None else 0.0
                p["contour_score"] = max(p["contour_score"], comp["contour_score"])

        return merged

    def _split_if_multi_person(
        self,
        comp_mask: np.ndarray,
        t_med: np.ndarray,
        t_smooth: np.ndarray,
        bed_mask: np.ndarray | None,
        core_floor: float,
        t_amb: float,
        *,
        bed_ov: float = 0.0,
    ) -> list[Detection]:
        """Split a merged thermal blob when >= 2 distinct human head peaks exist.

        Uses anatomical constraints for side-angled views so one person's hands/chest/glasses
        directly underneath their own face are NEVER misclassified as a second person.
        """
        ys, xs = np.where(comp_mask)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bh = max(1, y1 - y0 + 1)
        area = len(xs)

        sub_smooth = t_smooth[y0 : y1 + 1, x0 : x1 + 1]
        sub_mask = comp_mask[y0 : y1 + 1, x0 : x1 + 1]
        masked_temp = np.where(sub_mask, sub_smooth, -100.0)

        local_max = max_filter_2d(masked_temp, radius=6)
        comp_peak_t = float(masked_temp.max())
        peak_thresh = max(core_floor - 0.5, comp_peak_t - 3.2, t_amb + 7.0)

        cand_y, cand_x = np.where(
            sub_mask & (masked_temp >= peak_thresh) & (masked_temp >= local_max - 1e-4)
        )
        if len(cand_y) < 2:
            return []

        # Guard against splitting a single winter-clothed person inside the bed into 2 people
        # (warm shoulder/arm vs head): a merged patient + caregiver on bed either exceeds 1550 px
        # OR exhibits 2 distinct exposed-skin face peaks (>= 29.2C).
        if bed_ov >= 0.45 and area < 1550:
            hot_face_thresh = max(29.2, core_floor + 2.0)
            if int((masked_temp[cand_y, cand_x] >= hot_face_thresh).sum()) < 2:
                return []

        # Sort candidates by smoothed temperature descending
        vals = masked_temp[cand_y, cand_x]
        order = np.argsort(-vals)

        min_sep = float(self.cfg.min_head_sep_px)
        min_sep_sq = min_sep * min_sep
        selected: list[tuple[int, int, float]] = []

        for idx in order:
            py = int(cand_y[idx]) + y0
            px = int(cand_x[idx]) + x0
            pt = float(vals[idx])

            # In side_angled view, ignore low-altitude hotspots at the very bottom of a tall blob
            # (typically warm hands/lap/chest rather than a second head) unless far horizontally
            rel_y = (py - y0) / float(bh)

            too_close_or_same_body = False
            for sx, sy, st in selected:
                dx = abs(px - sx)
                dy = py - sy
                dist_sq = dx * dx + dy * dy
                if dist_sq < min_sep_sq:
                    too_close_or_same_body = True
                    break

                if self.cfg.mount_mode == "side_angled":
                    # Same-person vertical suppression: hands/neck/chest below an already-found head
                    # have small horizontal separation (dx < 20) and sit below the primary head.
                    if dx < max(20, int(min_sep * 0.9)):
                        too_close_or_same_body = True
                        break
                    # Hands held out to the side at lower torso height (much lower & cooler than head)
                    if rel_y > 0.72 and dy > 16 and pt < st - 0.8:
                        too_close_or_same_body = True
                        break

                # Require a genuine thermal valley OR background gap along the line between two heads
                n_steps = max(8, int(math.hypot(dx, dy)))
                line_x = np.linspace(sx, px, n_steps).round().astype(int)
                line_y = np.linspace(sy, py, n_steps).round().astype(int)
                line_vals = t_smooth[line_y, line_x]
                has_bg_gap = bool(np.any(~comp_mask[line_y, line_x]))
                valley_t = float(line_vals.min())
                drop = min(pt, st) - valley_t
                if not has_bg_gap and drop < self.cfg.head_valley_drop_c:
                    too_close_or_same_body = True
                    break

            if not too_close_or_same_body:
                selected.append((px, py, pt))
                if len(selected) >= 4:
                    break

        if len(selected) < 2:
            return []

        # Anisotropic Voronoi assignment: in side_angled view a torso hangs below its head
        y_weight = 0.35 if self.cfg.mount_mode == "side_angled" else 1.0
        n_peaks = len(selected)
        dists = np.empty((n_peaks, len(xs)), dtype=np.float32)
        xf = xs.astype(np.float32)
        yf = ys.astype(np.float32)
        for k, (hx, hy, _ht) in enumerate(selected):
            dx = xf - float(hx)
            dy = (yf - float(hy)) * y_weight
            if self.cfg.mount_mode == "side_angled":
                above_pen = np.where(yf < float(hy) - 8.0, 180.0, 0.0)
            else:
                above_pen = 0.0
            dists[k] = dx * dx + dy * dy + above_pen

        assign = np.argmin(dists, axis=0)
        results: list[Detection] = []
        for k in range(n_peaks):
            sel = assign == k
            if int(sel.sum()) < max(self.cfg.min_blob_area, 45):
                continue
            sub_full = np.zeros((HEIGHT, WIDTH), dtype=bool)
            sub_full[ys[sel], xs[sel]] = True
            det = self._build_detection(
                sub_full, t_med, t_smooth, bed_mask, t_amb,
                is_split=True,
                head_override=(float(selected[k][0]), float(selected[k][1])),
            )
            if det is not None:
                results.append(det)

        # Only accept split if at least 2 valid persons survived
        return results if len(results) >= 2 else []

    def _build_detection(
        self,
        mask: np.ndarray,
        t_med: np.ndarray,
        t_smooth: np.ndarray,
        bed_mask: np.ndarray | None,
        t_amb: float,
        *,
        is_split: bool,
        head_override: tuple[float, float] | None = None,
        contour_score: float = 1.0,
    ) -> Detection | None:
        ys, xs = np.where(mask)
        area = len(xs)
        if area < self.cfg.min_blob_area:
            return None

        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)

        temps = t_med[ys, xs]
        max_t = float(temps.max())
        p95_t = float(np.percentile(temps, 95))
        mean_t = float(temps.mean())

        # Thermal-weighted centroid focuses stably on core body rather than noisy periphery
        weights = np.maximum(0.2, temps - t_amb)
        w_sum = float(weights.sum())
        cx = float(np.dot(xs, weights) / w_sum)
        cy = float(np.dot(ys, weights) / w_sum)

        if head_override is not None:
            hx, hy = head_override
        else:
            sm_vals = t_smooth[ys, xs]
            # Prefer hottest pixel in upper 55% of blob in side_angled view if close to max
            top_cut = y0 + bh * 0.58
            upper_idx = np.where(ys <= top_cut)[0]
            best_all = int(np.argmax(sm_vals))
            if self.cfg.mount_mode == "side_angled" and len(upper_idx) > 0:
                best_up_rel = int(np.argmax(sm_vals[upper_idx]))
                best_up = int(upper_idx[best_up_rel])
                if sm_vals[best_up] >= sm_vals[best_all] - 1.2:
                    hx, hy = float(xs[best_up]), float(ys[best_up])
                else:
                    hx, hy = float(xs[best_all]), float(ys[best_all])
            else:
                hx, hy = float(xs[best_all]), float(ys[best_all])

        aspect = bw / float(bh)
        orient = _compute_orientation_deg(ys, xs)
        bed_ov = float((mask & bed_mask).sum() / area) if bed_mask is not None else 0.0

        # Plausibility confidence from thermal contrast + core temperature + area
        contrast_score = min(1.0, max(0.0, (p95_t - t_amb - 2.5) / 10.0))
        core_score = min(1.0, max(0.0, (max_t - 26.0) / 8.0))
        area_score = min(1.0, area / 180.0)
        conf = float(np.clip(0.45 * core_score + 0.35 * contrast_score + 0.20 * area_score, 0.1, 0.99))

        return Detection(
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            cx=cx,
            cy=cy,
            head_x=hx,
            head_y=hy,
            area=area,
            max_temp_c=max_t,
            p95_temp_c=p95_t,
            mean_temp_c=mean_t,
            aspect_ratio=aspect,
            orientation_deg=orient,
            bed_overlap=bed_ov,
            confidence=conf,
            contour_score=contour_score,
            is_split=is_split,
        )
