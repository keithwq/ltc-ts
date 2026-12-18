"""Configuration dataclasses and JSON persistence for thermal analytics and LTC anti-fraud rules."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from ..protocol import HEIGHT, WIDTH


VALID_BED_ROI_SOURCES: tuple[str, ...] = (
    "manual",
    "auto_install_check",
    "auto_live",
    "auto_replay",
)

VALID_PERCEPTION_BACKENDS: tuple[str, ...] = ("auto", "ml", "heuristic")
VALID_DEVICE_PROFILES: tuple[str, ...] = ("fixed_dual_modal", "portable_ir_service")


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len_sq))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _point_in_polygon(px: float, py: float, poly: list[tuple[int, int]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)):
            denom = float(yj - yi) if abs(yj - yi) > 1e-9 else 1e-9
            if px < (xj - xi) * (py - yi) / denom + xi:
                inside = not inside
        j = i
    return inside


@dataclass
class BedROI:
    """Calibrated bed zone in 160x120 sensor pixel coordinates (axis-aligned or optional polygon)."""

    x0: int
    y0: int
    x1: int
    y1: int
    polygon: list[tuple[int, int]] | None = None
    source: str = "manual"

    def normalized(self) -> "BedROI":
        clean_source = self.source if self.source in VALID_BED_ROI_SOURCES else "manual"
        clean_poly: list[tuple[int, int]] | None = None
        if self.polygon and len(self.polygon) >= 3:
            clean_poly = [
                (max(0, min(WIDTH - 1, int(p[0]))), max(0, min(HEIGHT - 1, int(p[1]))))
                for p in self.polygon
            ]
            xs = [p[0] for p in clean_poly]
            ys = [p[1] for p in clean_poly]
            lx0, lx1 = min(xs), max(xs)
            ly0, ly1 = min(ys), max(ys)
        else:
            lx0 = max(0, min(WIDTH - 1, int(min(self.x0, self.x1))))
            lx1 = max(0, min(WIDTH - 1, int(max(self.x0, self.x1))))
            ly0 = max(0, min(HEIGHT - 1, int(min(self.y0, self.y1))))
            ly1 = max(0, min(HEIGHT - 1, int(max(self.y0, self.y1))))
        return BedROI(lx0, ly0, lx1, ly1, polygon=clean_poly, source=clean_source)

    @property
    def has_polygon(self) -> bool:
        return bool(self.polygon and len(self.polygon) >= 3)

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0 + 1)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0 + 1)

    @property
    def area(self) -> int:
        if self.has_polygon:
            return int(self.build_mask().sum())
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        if self.has_polygon and self.polygon:
            return (
                sum(p[0] for p in self.polygon) / float(len(self.polygon)),
                sum(p[1] for p in self.polygon) / float(len(self.polygon)),
            )
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    def build_mask(self) -> np.ndarray:
        """Rasterize this BedROI (rectangle or polygon) into a (HEIGHT, WIDTH) boolean mask."""
        n = self.normalized()
        m = np.zeros((HEIGHT, WIDTH), dtype=bool)
        if not n.has_polygon or not n.polygon:
            m[n.y0 : n.y1 + 1, n.x0 : n.x1 + 1] = True
            return m
        # Vectorized ray-casting inside the polygon bounding box (< 0.15 ms)
        yy, xx = np.mgrid[n.y0 : n.y1 + 1, n.x0 : n.x1 + 1]
        px = xx.astype(np.float32) + 0.5
        py = yy.astype(np.float32) + 0.5
        inside = np.zeros_like(px, dtype=bool)
        poly = n.polygon
        num = len(poly)
        j = num - 1
        for i in range(num):
            xi, yi = float(poly[i][0]), float(poly[i][1])
            xj, yj = float(poly[j][0]), float(poly[j][1])
            cond = (yi > py) != (yj > py)
            denom = (yj - yi) if abs(yj - yi) > 1e-6 else 1e-6
            x_int = (xj - xi) * (py - yi) / denom + xi
            inside ^= cond & (px < x_int)
            j = i
        m[n.y0 : n.y1 + 1, n.x0 : n.x1 + 1] = inside
        return m

    def distance_to_point(self, cx: float, cy: float) -> float:
        """Return Euclidean pixel distance from (cx, cy) to the interior/boundary of this BedROI."""
        n = self.normalized()
        if not n.has_polygon or not n.polygon:
            dx = max(n.x0 - cx, 0.0, cx - n.x1)
            dy = max(n.y0 - cy, 0.0, cy - n.y1)
            return math.hypot(dx, dy)
        if _point_in_polygon(cx, cy, n.polygon):
            return 0.0
        best = math.inf
        poly = n.polygon
        num = len(poly)
        for i in range(num):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % num]
            d = _point_to_segment_dist(cx, cy, float(ax), float(ay), float(bx), float(by))
            if d < best:
                best = d
        return best

    def to_dict(self) -> dict[str, Any]:
        n = self.normalized()
        d: dict[str, Any] = {"x0": n.x0, "y0": n.y0, "x1": n.x1, "y1": n.y1}
        if n.has_polygon and n.polygon:
            d["polygon"] = [[int(p[0]), int(p[1])] for p in n.polygon]
        if n.source != "manual":
            d["source"] = n.source
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BedROI | None":
        if not data or not isinstance(data, dict):
            return None
        try:
            raw_src = data.get("source", "manual")
            src = str(raw_src).strip() if isinstance(raw_src, str) else "manual"
            if src not in VALID_BED_ROI_SOURCES:
                src = "manual"
            raw_poly = data.get("polygon")
            poly: list[tuple[int, int]] | None = None
            if isinstance(raw_poly, (list, tuple)) and len(raw_poly) >= 3:
                poly = [(int(round(float(pt[0]))), int(round(float(pt[1])))) for pt in raw_poly]
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                roi = cls(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), polygon=poly, source=src).normalized()
            else:
                roi = cls(
                    x0=int(data["x0"]),
                    y0=int(data["y0"]),
                    x1=int(data["x1"]),
                    y1=int(data["y1"]),
                    source=src,
                ).normalized()
            if roi.width < 4 or roi.height < 4:
                return None
            if roi.has_polygon and roi.area < 16:
                return None
            return roi
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            return None


@dataclass
class AnalyticsConfig:
    """Full configurable parameters for thermal detection, tracking, bed/fall & LTC anti-fraud."""

    enabled: bool = True

    # Perception Backend & Product SKU Profile
    perception_backend: str = "auto"         # "auto" | "ml" | "heuristic"
    device_profile: str = "fixed_dual_modal" # "fixed_dual_modal" | "portable_ir_service"
    ml_person_thresh: float = 0.45
    ml_bed_thresh: float = 0.40
    ml_center_thresh: float = 0.35

    # Mounting & Scene Geometry
    mount_mode: str = "side_angled"  # "side_angled" | "top_down"
    bed_roi: BedROI | None = None
    floor_zone_y_ratio: float = 0.62  # In side_angled view, bottom >= 62% of height is floor region

    # Physics-aware Human Detector
    human_temp_min_c: float = 22.0
    human_temp_max_c: float = 41.5
    head_core_min_c: float = 28.6
    bed_blanket_core_min_c: float = 26.5
    delta_bg_thresh_c: float = 2.0
    min_blob_area: int = 28
    max_blob_area: int = 12500
    split_min_area: int = 520
    min_head_sep_px: int = 22
    head_valley_drop_c: float = 1.8
    bg_warmup_s: float = 3.0
    bg_alpha_steady: float = 0.012
    static_fixture_age_s: float = 10.0
    contour_filter_enabled: bool = True
    min_contour_score: float = 0.42
    auto_denoise_high_noise: bool = True    # Engage motion-adaptive temporal EMA only when raw noise >= 0.70C
    camera_handling_hot_frac: float = 0.18  # Suppress close-up handheld mounting frames (>=18% pixels >=29C; normal close-up <=6%)

    # Multi-Object Tracker
    track_max_dist_px: float = 32.0
    track_min_confirm_frames: int = 3
    track_max_lost_s: float = 0.85
    trajectory_max_points: int = 36

    # Bed Occupancy State Machine
    bed_enter_overlap: float = 0.34
    bed_exit_overlap: float = 0.14
    bed_edge_overlap: float = 0.18
    bed_debounce_s: float = 1.0
    posture_debounce_s: float = 0.35      # Short temporal stability window for track.posture (0 = raw)

    # Fall Detection (Multi-Cue Temporal)
    fall_enabled: bool = True
    fall_drop_vy_px_s: float = 22.0       # Downward velocity threshold in side_angled view
    fall_height_drop_ratio: float = 0.66  # Current bbox height <= 66% of pre-fall upright height
    fall_aspect_lying: float = 1.15       # w/h >= 1.15 considered horizontal/collapsed
    fall_angle_lying_deg: float = 52.0    # Principal axis tilt from vertical
    fall_immobility_px_s: float = 5.5     # Low motion speed post-fall
    fall_confirm_s: float = 1.6           # Must stay collapsed/immobile for confirm duration
    fall_recovery_s: float = 2.0          # Continuous upright duration to clear fall alarm
    fall_score_threshold: float = 0.62    # Combined multi-cue threshold
    fall_max_immobile_step_s: float = 0.5 # Cap single-frame immobile credit under frame drops/4G stalls
    fall_min_confirm_hits: int = 2        # Minimum fresh collapsed hits before confirming fall

    # Long-Term Care Insurance (长护险) "三假" Anti-Fraud Business Rules
    # 1) 假失能 (Fake Disability): daily mobility inconsistent with declared disability level
    disability_level: str = "severe_bedridden"  # "severe_bedridden" | "moderate" | "mild"
    fake_disability_walk_s: float = 7.0         # Autonomous off-bed upright activity duration
    fake_disability_speed_px_s: float = 11.0    # Autonomous walking peak speed threshold
    fake_disability_bed_exit_limit: int = 1     # Max allowed autonomous bed-exits for severe_bedridden
    fake_disability_min_bed_pct: float = 55.0   # Expected minimum bed occupancy % for severe_bedridden
    bed_chain_empty_grace_s: float = 1.5        # Brief empty-frame grace before breaking bed-linked solo chain

    # 2) 假评估 (Fake Assessment): assessment session integrity & post-assessment rebound ("演戏装失能")
    assess_min_duration_s: float = 12.0         # Minimum onsite multi-person assessment duration (demo default; prod e.g. 600s)
    assess_min_exam_ratio: float = 0.25         # Minimum fraction of assessment with close bedside physical check
    assess_rebound_window_s: float = 45.0       # Watch window after assessor leaves for sudden "instant recovery"
    assess_rebound_walk_s: float = 3.5          # Autonomous upright walk duration inside rebound window -> staged assessment!

    # 3) 假服务 (Fake Service): home-care visit verification thresholds
    service_min_duration_s: float = 15.0        # Demo/test friendly default; production can set 1800s (30 min)
    service_min_bedside_ratio: float = 0.35     # At least 35% of co-presence spent actively near bed/patient
    service_auto_gap_close_s: float = 10.0      # Auto-visit dropout tolerance before closing a multi-person visit
    bedside_proximity_px: float = 38.0          # Max distance from caregiver/assessor to bed ROI / patient
    caregiver_min_motion_px_s: float = 2.5      # Minimal motion to count as active care/exam (not static idle)

    # 4) Thermal x K6 (ADT6101, <=1.5m) Dual-Modal Fusion guard
    radar_require_range_verified: bool = False  # Strict mode: require live K6 vitals before arming non-living spoof alert

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bed_roi"] = self.bed_roi.to_dict() if self.bed_roi else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AnalyticsConfig":
        if not data or not isinstance(data, dict):
            return cls()
        base = cls()
        for key, value in data.items():
            if key == "bed_roi":
                base.bed_roi = BedROI.from_dict(value)
            elif hasattr(base, key) and value is not None:
                cur = getattr(base, key)
                try:
                    if isinstance(cur, bool):
                        setattr(base, key, bool(value))
                    elif isinstance(cur, int):
                        setattr(base, key, int(value))
                    elif isinstance(cur, float):
                        setattr(base, key, float(value))
                    elif isinstance(cur, str):
                        setattr(base, key, str(value))
                except (TypeError, ValueError):
                    pass
        if base.mount_mode not in ("side_angled", "top_down"):
            base.mount_mode = "side_angled"
        if base.disability_level not in ("severe_bedridden", "moderate", "mild"):
            base.disability_level = "severe_bedridden"
        if base.perception_backend not in VALID_PERCEPTION_BACKENDS:
            base.perception_backend = "auto"
        if base.device_profile not in VALID_DEVICE_PROFILES:
            base.device_profile = "fixed_dual_modal"
        base.ml_person_thresh = float(max(0.1, min(0.95, base.ml_person_thresh)))
        base.ml_bed_thresh = float(max(0.1, min(0.95, base.ml_bed_thresh)))
        base.ml_center_thresh = float(max(0.1, min(0.95, base.ml_center_thresh)))
        return base

    def updated(self, patch: dict[str, Any]) -> "AnalyticsConfig":
        merged = self.to_dict()
        for k, v in patch.items():
            if k in merged:
                merged[k] = v
        return AnalyticsConfig.from_dict(merged)


class AnalyticsConfigStore:
    """Persists per-scope (device_id or dataset_id) analytics & Bed ROI configurations on disk."""

    def __init__(self, data_root: Path) -> None:
        self.path = Path(data_root) / "analytics_configs.json"
        self._store: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._store = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._store = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            self._store = {}

    def _save(self, candidate: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False)
        try:
            with tmp:
                json.dump(candidate, tmp, ensure_ascii=False, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
            # Close the temporary file before replacing the destination on Windows.
            os.replace(tmp.name, self.path)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise

    def get(self, scope_id: str) -> AnalyticsConfig:
        raw = self._store.get(scope_id)
        if raw is None:
            return AnalyticsConfig()
        return AnalyticsConfig.from_dict(raw)

    def set(self, scope_id: str, cfg: AnalyticsConfig) -> AnalyticsConfig:
        candidate = self._store.copy()
        candidate[scope_id] = cfg.to_dict()
        self._save(candidate)
        self._store = candidate
        return cfg

    def patch(self, scope_id: str, updates: dict[str, Any]) -> AnalyticsConfig:
        cur = self.get(scope_id)
        nxt = cur.updated(updates)
        return self.set(scope_id, nxt)

    def list_scopes(self) -> list[str]:
        return sorted(self._store.keys())
