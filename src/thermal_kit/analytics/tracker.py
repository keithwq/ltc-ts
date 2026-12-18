"""Multi-object thermal tracker with pure-NumPy Hungarian assignment and dt-aware kinematics."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import AnalyticsConfig
from .detector import Detection


@dataclass(slots=True)
class TrackSample:
    """Single historical kinematic snapshot for temporal posture & fall reasoning."""

    t_s: float
    cx: float
    cy: float
    head_x: float
    head_y: float
    x0: int
    y0: int
    x1: int
    y1: int
    width: int
    height: int
    area: int
    aspect_ratio: float
    orientation_deg: float
    max_temp_c: float
    bed_overlap: float
    speed_px_s: float
    vy_px_s: float
    ml_bed_overlap: float = 0.0
    ambient_c: float = 20.0
    is_hit: bool = True


@dataclass
class Track:
    """Persistent multi-frame tracked human target."""

    track_id: int
    created_at_s: float
    last_seen_s: float
    x0: int
    y0: int
    x1: int
    y1: int
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    head_x: float = 0.0
    head_y: float = 0.0
    area: int = 0
    max_temp_c: float = 30.0
    p95_temp_c: float = 28.0
    mean_temp_c: float = 25.0
    aspect_ratio: float = 1.0
    orientation_deg: float = 0.0
    bed_overlap: float = 0.0
    confidence: float = 0.5
    hits: int = 1
    missed_frames: int = 0
    lost_s: float = 0.0
    confirmed: bool = False
    is_split: bool = False

    # High-level attributes populated by behavior/fall/LTC engines
    posture: str = "UNKNOWN"       # STANDING | SITTING | LYING_IN_BED | LYING_FLOOR | UNKNOWN
    raw_posture: str = "UNKNOWN"   # Unsmoothed per-frame posture for diagnostics & evaluation
    _posture_pending: str | None = None
    _posture_pending_s: float = 0.0
    role: str = "UNKNOWN"          # PATIENT | CAREGIVER | VISITOR
    fall_state: str = "NORMAL"     # NORMAL | FALL_SUSPECTED | FALL_CONFIRMED
    fall_confidence: float = 0.0
    fall_cues: dict = field(default_factory=dict)

    # Rolling history & trajectory
    history: deque[TrackSample] = field(default_factory=lambda: deque(maxlen=90))
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=36))

    # Cumulative behavioral stats
    in_bed_total_s: float = 0.0
    out_bed_total_s: float = 0.0
    ever_in_bed: bool = False
    peak_speed_px_s: float = 0.0
    ml_bed_overlap: float = 0.0
    posture_probs: dict[str, float] | None = None
    action_probs: dict[str, float] | None = None

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0 + 1)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0 + 1)

    @property
    def speed_px_s(self) -> float:
        return math.hypot(self.vx, self.vy)

    def to_dict(self) -> dict:
        return {
            "id": self.track_id,
            "bbox": [int(self.x0), int(self.y0), int(self.x1), int(self.y1)],
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
            "vx": round(self.vx, 1),
            "vy": round(self.vy, 1),
            "speed_px_s": round(self.speed_px_s, 1),
            "head": [round(self.head_x, 1), round(self.head_y, 1)],
            "area": int(self.area),
            "max_temp_c": round(self.max_temp_c, 1),
            "p95_temp_c": round(self.p95_temp_c, 1),
            "aspect_ratio": round(self.aspect_ratio, 2),
            "orientation_deg": round(self.orientation_deg, 1),
            "bed_overlap": round(self.bed_overlap, 2),
            "confidence": round(self.confidence, 2),
            "confirmed": self.confirmed,
            "occluded": self.missed_frames > 0,
            "posture": self.posture,
            "raw_posture": self.raw_posture,
            "role": self.role,
            "fall_state": self.fall_state,
            "fall_confidence": round(self.fall_confidence, 2),
            "fall_cues": self.fall_cues,
            "trail": [[round(x, 1), round(y, 1)] for x, y in self.trail],
        }


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0, ix1 - ix0 + 1)
    ih = max(0, iy1 - iy0 + 1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, a[2] - a[0] + 1) * max(1, a[3] - a[1] + 1)
    area_b = max(1, b[2] - b[0] + 1) * max(1, b[3] - b[1] + 1)
    return inter / float(area_a + area_b - inter)


def linear_sum_assignment_pure(cost: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact Hungarian (Jonker-Volgenant / Kuhn-Munkres) min-cost assignment without SciPy.

    Works on rectangular (n_rows, n_cols) float matrices; runs in < 0.05 ms for N <= 20.
    """
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], []

    transposed = False
    mat = cost.astype(np.float64, copy=True)
    if n_rows > n_cols:
        mat = mat.T
        transposed = True
    r_cnt, c_cnt = mat.shape  # r_cnt <= c_cnt

    # Standard O(r_cnt^2 * c_cnt) potential-based Hungarian algorithm (1-indexed)
    u = np.zeros(r_cnt + 1, dtype=np.float64)
    v = np.zeros(c_cnt + 1, dtype=np.float64)
    p = np.zeros(c_cnt + 1, dtype=np.int32)
    way = np.zeros(c_cnt + 1, dtype=np.int32)

    for i in range(1, r_cnt + 1):
        p[0] = i
        j0 = 0
        minv = np.full(c_cnt + 1, np.inf, dtype=np.float64)
        used = np.zeros(c_cnt + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = math.inf
            j1 = 0
            row = mat[i0 - 1]
            for j in range(1, c_cnt + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(c_cnt + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind: list[int] = []
    col_ind: list[int] = []
    for j in range(1, c_cnt + 1):
        if p[j] > 0:
            if transposed:
                row_ind.append(j - 1)
                col_ind.append(int(p[j]) - 1)
            else:
                row_ind.append(int(p[j]) - 1)
                col_ind.append(j - 1)
    return row_ind, col_ind


class MultiPersonTracker:
    """dt-aware multi-object tracker tailored to 160x120 thermal silhouettes."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self._tracks: dict[int, Track] = {}
        self._next_id: int = 1
        self._clock_s: float = 0.0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._clock_s = 0.0

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config

    @property
    def active_tracks(self) -> list[Track]:
        return sorted(self._tracks.values(), key=lambda t: t.track_id)

    @property
    def confirmed_tracks(self) -> list[Track]:
        return [t for t in self.active_tracks if t.confirmed]

    def update(self, detections: list[Detection], dt_s: float, *, ambient_c: float = 20.0) -> list[Track]:
        """Advance track predictions by dt_s, match detections, and return confirmed tracks."""
        dt = float(np.clip(dt_s, 0.02, 2.0))
        self._clock_s += dt

        # 1. Predict next state (damped constant-velocity so coasting tracks don't fly off screen)
        tracks_list = list(self._tracks.values())
        predicted: dict[int, tuple[float, float]] = {}
        for tr in tracks_list:
            damp = 0.75 if tr.missed_frames > 0 else 0.90
            pred_cx = float(np.clip(tr.cx + tr.vx * dt * damp, 0.0, 159.0))
            pred_cy = float(np.clip(tr.cy + tr.vy * dt * damp, 0.0, 119.0))
            predicted[tr.track_id] = (pred_cx, pred_cy)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # 2. Build association cost matrix and solve exact Hungarian assignment
        if tracks_list and detections:
            n_t = len(tracks_list)
            n_d = len(detections)
            gate = self.cfg.track_max_dist_px
            big_cost = 1e6
            cost = np.full((n_t, n_d), big_cost, dtype=np.float64)

            for i, tr in enumerate(tracks_list):
                pcx, pcy = predicted[tr.track_id]
                # Slightly relax gate when a track was briefly occluded or dt is large
                eff_gate = gate * (1.0 + 0.35 * min(dt, 1.0) + 0.15 * min(tr.missed_frames, 3))
                tr_box = (tr.x0, tr.y0, tr.x1, tr.y1)
                for j, det in enumerate(detections):
                    dist = math.hypot(det.cx - pcx, det.cy - pcy)
                    iou = bbox_iou(tr_box, (det.x0, det.y0, det.x1, det.y1))
                    if dist > eff_gate and iou < 0.12:
                        continue
                    dist_norm = dist / max(1.0, eff_gate)
                    temp_diff = abs(det.max_temp_c - tr.max_temp_c) / 10.0
                    area_ratio = abs(math.log((det.area + 10.0) / (tr.area + 10.0)))
                    cost[i, j] = 0.55 * dist_norm + 0.25 * (1.0 - iou) + 0.10 * temp_diff + 0.10 * area_ratio

            row_ind, col_ind = linear_sum_assignment_pure(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1.25:
                    tr = tracks_list[r]
                    det = detections[c]
                    self._update_matched(tr, det, dt, ambient_c=ambient_c)
                    matched_tracks.add(tr.track_id)
                    matched_dets.add(c)

        # 3. Coast unmatched tracks and expire stale ones
        expired: list[int] = []
        for tr in tracks_list:
            if tr.track_id in matched_tracks:
                continue
            tr.missed_frames += 1
            tr.lost_s += dt
            # Gentle coasting
            pcx, pcy = predicted[tr.track_id]
            shift_x = pcx - tr.cx
            shift_y = pcy - tr.cy
            tr.cx, tr.cy = pcx, pcy
            tr.vx *= 0.65
            tr.vy *= 0.65
            tr.x0 = int(np.clip(round(tr.x0 + shift_x), 0, 159))
            tr.x1 = int(np.clip(round(tr.x1 + shift_x), 0, 159))
            tr.y0 = int(np.clip(round(tr.y0 + shift_y), 0, 119))
            tr.y1 = int(np.clip(round(tr.y1 + shift_y), 0, 119))

            max_lost = self.cfg.track_max_lost_s if tr.confirmed else min(0.5, self.cfg.track_max_lost_s)
            if tr.lost_s > max_lost:
                expired.append(tr.track_id)

        for tid in expired:
            self._tracks.pop(tid, None)

        # 4. Spawn new tentative tracks for unmatched detections
        for j, det in enumerate(detections):
            if j in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = Track(
                track_id=tid,
                created_at_s=self._clock_s,
                last_seen_s=self._clock_s,
                x0=det.x0,
                y0=det.y0,
                x1=det.x1,
                y1=det.y1,
                cx=det.cx,
                cy=det.cy,
                head_x=det.head_x,
                head_y=det.head_y,
                area=det.area,
                max_temp_c=det.max_temp_c,
                p95_temp_c=det.p95_temp_c,
                mean_temp_c=det.mean_temp_c,
                aspect_ratio=det.aspect_ratio,
                orientation_deg=det.orientation_deg,
                bed_overlap=det.bed_overlap,
                confidence=det.confidence,
                hits=1,
                confirmed=(self.cfg.track_min_confirm_frames <= 1),
                is_split=det.is_split,
                ml_bed_overlap=det.ml_bed_overlap,
                trail=deque([(det.cx, det.cy)], maxlen=self.cfg.trajectory_max_points),
            )
            tr.history.append(
                TrackSample(
                    t_s=self._clock_s,
                    cx=det.cx,
                    cy=det.cy,
                    head_x=det.head_x,
                    head_y=det.head_y,
                    x0=det.x0,
                    y0=det.y0,
                    x1=det.x1,
                    y1=det.y1,
                    width=det.width,
                    height=det.height,
                    area=det.area,
                    aspect_ratio=det.aspect_ratio,
                    orientation_deg=det.orientation_deg,
                    max_temp_c=det.max_temp_c,
                    bed_overlap=det.bed_overlap,
                    speed_px_s=0.0,
                    vy_px_s=0.0,
                    ml_bed_overlap=det.ml_bed_overlap,
                    ambient_c=float(ambient_c),
                    is_hit=True,
                )
            )
            self._tracks[tid] = tr

        return self.confirmed_tracks

    def _update_matched(self, tr: Track, det: Detection, dt: float, *, ambient_c: float = 20.0) -> None:
        raw_vx = (det.cx - tr.cx) / dt
        raw_vy = (det.cy - tr.cy) / dt
        # Clamp unrealistic spike velocity from blob splitting jitter
        raw_vx = float(np.clip(raw_vx, -120.0, 120.0))
        raw_vy = float(np.clip(raw_vy, -120.0, 120.0))

        # α-β kinematic smoothing
        beta = 0.45
        tr.vx = (1.0 - beta) * tr.vx + beta * raw_vx
        tr.vy = (1.0 - beta) * tr.vy + beta * raw_vy

        alpha_pos = 0.72
        tr.cx = (1.0 - alpha_pos) * tr.cx + alpha_pos * det.cx
        tr.cy = (1.0 - alpha_pos) * tr.cy + alpha_pos * det.cy
        tr.head_x = 0.3 * tr.head_x + 0.7 * det.head_x
        tr.head_y = 0.3 * tr.head_y + 0.7 * det.head_y

        tr.x0, tr.y0, tr.x1, tr.y1 = det.x0, det.y0, det.x1, det.y1
        tr.area = det.area
        tr.max_temp_c = 0.3 * tr.max_temp_c + 0.7 * det.max_temp_c
        tr.p95_temp_c = 0.3 * tr.p95_temp_c + 0.7 * det.p95_temp_c
        tr.mean_temp_c = 0.3 * tr.mean_temp_c + 0.7 * det.mean_temp_c
        tr.aspect_ratio = 0.35 * tr.aspect_ratio + 0.65 * det.aspect_ratio
        tr.orientation_deg = 0.35 * tr.orientation_deg + 0.65 * det.orientation_deg
        tr.bed_overlap = det.bed_overlap
        tr.ml_bed_overlap = det.ml_bed_overlap
        tr.confidence = det.confidence
        tr.is_split = det.is_split

        tr.hits += 1
        tr.missed_frames = 0
        tr.lost_s = 0.0
        tr.last_seen_s = self._clock_s
        if tr.hits >= self.cfg.track_min_confirm_frames:
            tr.confirmed = True

        spd = tr.speed_px_s
        if spd > tr.peak_speed_px_s:
            tr.peak_speed_px_s = spd

        tr.trail.append((tr.cx, tr.cy))
        tr.history.append(
            TrackSample(
                t_s=self._clock_s,
                cx=tr.cx,
                cy=tr.cy,
                head_x=tr.head_x,
                head_y=tr.head_y,
                x0=det.x0,
                y0=det.y0,
                x1=det.x1,
                y1=det.y1,
                width=det.width,
                height=det.height,
                area=det.area,
                aspect_ratio=tr.aspect_ratio,
                orientation_deg=tr.orientation_deg,
                max_temp_c=det.max_temp_c,
                bed_overlap=det.bed_overlap,
                speed_px_s=spd,
                vy_px_s=tr.vy,
                ml_bed_overlap=det.ml_bed_overlap,
                ambient_c=float(ambient_c),
                is_hit=True,
            )
        )
