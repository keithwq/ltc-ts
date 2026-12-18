"""Posture classification, Bed Occupancy State Machine, Multi-Cue Fall Detector,
and Long-Term Care Insurance (长护险) '三假' Anti-Fraud Audit Engine:
  1. 反假失能 (Fake Disability): daily autonomous mobility vs declared disability level
  2. 反假评估 (Fake Assessment): onsite assessment integrity & post-departure rebound ('演戏装失能')
  3. 反假服务 (Fake Service): home-care multi-person co-presence & active bedside care verification
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..protocol import HEIGHT, WIDTH
from .config import AnalyticsConfig, BedROI
from .tracker import Track


@dataclass(slots=True)
class AnalyticsEvent:
    """Structured domain event emitted by bed, fall, or LTC anti-fraud engines."""

    event_id: int
    timestamp_s: float
    frame_index: int
    category: str       # "bed" | "fall" | "fake_disability" | "fake_assessment" | "fake_service" | "presence"
    event_type: str     # e.g. BED_EXIT, FALL_CONFIRMED, FAKE_DISABILITY_RISK, FAKE_ASSESSMENT_STAGED, ...
    severity: str       # "info" | "warn" | "critical" | "ok"
    title: str
    detail: str
    track_id: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp_s": round(self.timestamp_s, 2),
            "frame_index": self.frame_index,
            "category": self.category,
            "event_type": self.event_type,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "track_id": self.track_id,
            "metrics": self.metrics,
        }


def _point_to_bed_distance(cx: float, cy: float, bed_roi: BedROI) -> float:
    return bed_roi.distance_to_point(cx, cy)


def _point_to_bed_mask_distance(cx: float, cy: float, bed_mask: np.ndarray) -> float:
    """Euclidean distance in pixels from (cx, cy) to the nearest True pixel in bed_mask."""
    if bed_mask is None or not np.any(bed_mask):
        return math.inf
    iy = int(min(bed_mask.shape[0] - 1, max(0, round(cy))))
    ix = int(min(bed_mask.shape[1] - 1, max(0, round(cx))))
    if bool(bed_mask[iy, ix]):
        return 0.0
    ys, xs = np.nonzero(bed_mask)
    d2 = (xs.astype(np.float32) - float(cx)) ** 2 + (ys.astype(np.float32) - float(cy)) ** 2
    return float(math.sqrt(float(d2.min())))


def classify_posture(track: Track, cfg: AnalyticsConfig) -> str:
    """Classify a tracked person's posture in sensor space."""
    if cfg.bed_roi is not None and track.bed_overlap >= cfg.bed_enter_overlap:
        # In side view, sitting upright on the edge of the bed has low aspect and small tilt
        if (
            cfg.mount_mode == "side_angled"
            and track.aspect_ratio < 0.78
            and track.orientation_deg < 34.0
            and track.bed_overlap < 0.68
        ):
            return "SITTING"
        return "LYING_IN_BED"

    if cfg.mount_mode == "top_down":
        elong = max(track.aspect_ratio, 1.0 / max(0.05, track.aspect_ratio))
        if elong >= 1.55 and track.area >= 420:
            return "LYING_FLOOR"
        return "STANDING"

    # Side / angled view
    if track.fall_state in ("FALL_SUSPECTED", "FALL_CONFIRMED"):
        return "LYING_FLOOR"

    bottom_ratio = track.y1 / float(HEIGHT)
    cy_ratio = track.cy / float(HEIGHT)
    # Bottom-border cropped close-up seated/peeking head+shoulders guard:
    # consistent with FallDetector's edge-crop guard so close-up seated desk/bedside
    # users are not mislabeled LYING_FLOOR.
    is_bottom_edge_cropped_head = (
        track.y1 >= HEIGHT - 3
        and track.height < 42
        and track.fall_state == "NORMAL"
        and track.orientation_deg < 68.0
        and track.aspect_ratio < 1.85
    )
    if (
        not is_bottom_edge_cropped_head
        and (track.aspect_ratio >= cfg.fall_aspect_lying or track.orientation_deg >= cfg.fall_angle_lying_deg)
        and bottom_ratio >= cfg.floor_zone_y_ratio - 0.04
        and cy_ratio >= cfg.floor_zone_y_ratio - 0.18
    ):
        return "LYING_FLOOR"

    if track.aspect_ratio <= 0.88 and track.orientation_deg <= 42.0:
        return "STANDING"

    return "SITTING"


def update_track_posture(
    track: Track,
    cfg: AnalyticsConfig,
    dt_s: float,
    ml_posture_probs: dict[str, float] | None = None,
) -> str:
    """Update raw_posture and debounced posture on a Track without delaying FallDetector cues."""
    if ml_posture_probs:
        probs = {str(k): float(v) for k, v in ml_posture_probs.items()}
        if cfg.bed_roi is not None:
            if track.bed_overlap >= cfg.bed_enter_overlap:
                in_bed_shift = probs.get("LYING_FLOOR", 0.0)
                if in_bed_shift > 0.0:
                    probs["LYING_IN_BED"] = probs.get("LYING_IN_BED", 0.0) + in_bed_shift
                    probs["LYING_FLOOR"] = 0.0
            elif track.bed_overlap < max(0.08, cfg.bed_exit_overlap * 0.5):
                off_bed_shift = probs.get("LYING_IN_BED", 0.0)
                if off_bed_shift > 0.0:
                    probs["LYING_FLOOR"] = probs.get("LYING_FLOOR", 0.0) + off_bed_shift
                    probs["LYING_IN_BED"] = 0.0
        track.posture_probs = probs
        best_label, best_prob = max(probs.items(), key=lambda kv: kv[1])
        raw = best_label if best_prob >= 0.45 else classify_posture(track, cfg)
    else:
        raw = classify_posture(track, cfg)
    track.raw_posture = raw
    # Do not switch stabilized posture on coasting / unmeasured frames
    if track.missed_frames > 0:
        return track.posture

    debounce_s = max(0.0, float(cfg.posture_debounce_s))
    if track.posture == "UNKNOWN" or debounce_s <= 0.0:
        track.posture = raw
        track._posture_pending = None
        track._posture_pending_s = 0.0
        return track.posture

    if raw == track.posture:
        track._posture_pending = None
        track._posture_pending_s = 0.0
        return track.posture

    if track._posture_pending == raw:
        track._posture_pending_s += dt_s
    else:
        track._posture_pending = raw
        track._posture_pending_s = dt_s

    if track._posture_pending_s >= debounce_s:
        track.posture = raw
        track._posture_pending = None
        track._posture_pending_s = 0.0
    return track.posture


def assign_roles(tracks: list[Track], cfg: AnalyticsConfig, assess_active: bool = False) -> None:
    """Assign LTC domain roles: PATIENT (被照护人) vs CAREGIVER (护理员) / ASSESSOR (评估员)."""
    if not tracks:
        return

    patient_track: Track | None = None
    if cfg.bed_roi is not None:
        # Highest priority: someone currently in bed
        in_bed = [t for t in tracks if t.bed_overlap >= cfg.bed_enter_overlap]
        if in_bed:
            patient_track = max(in_bed, key=lambda t: (t.bed_overlap, t.in_bed_total_s, -t.created_at_s))
        else:
            # Next priority: someone who was previously in bed
            ever_bed = [t for t in tracks if t.ever_in_bed]
            if ever_bed:
                patient_track = max(ever_bed, key=lambda t: (t.in_bed_total_s, -t.created_at_s))
    else:
        ml_in_bed = [t for t in tracks if getattr(t, "ml_bed_overlap", 0.0) >= cfg.bed_enter_overlap]
        if ml_in_bed:
            patient_track = max(ml_in_bed, key=lambda t: (t.ml_bed_overlap, -t.created_at_s))

    if patient_track is None:
        # Fallback: earliest persistent track in the room is treated as primary resident
        patient_track = min(tracks, key=lambda t: t.created_at_s)

    secondary_role = "ASSESSOR" if assess_active else "CAREGIVER"
    for tr in tracks:
        if tr.track_id == patient_track.track_id:
            tr.role = "PATIENT"
        else:
            tr.role = secondary_role


# ---------------------------------------------------------------------------
# 1. Bed Occupancy State Machine (在离床状态机)
# ---------------------------------------------------------------------------
class BedOccupancyEngine:
    """Debounced room-level bed occupancy state machine with autonomous bed-exit accounting."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self.state: str = "NO_BED_ROI" if config.bed_roi is None else "EMPTY"
        self._pending_state: str | None = None
        self._pending_s: float = 0.0
        self.state_duration_s: float = 0.0

        self.in_bed_total_s: float = 0.0
        self.bed_edge_total_s: float = 0.0
        self.out_of_bed_total_s: float = 0.0
        self.empty_total_s: float = 0.0
        self.monitored_total_s: float = 0.0

        self.bed_exit_count: int = 0
        self.autonomous_bed_exit_count: int = 0
        self.self_exit_room_leave_count: int = 0
        self._last_exit_was_autonomous: bool = False
        self._was_ever_in_bed: bool = False
        self._border_exit_recent_s: float = 0.0

    def reset(self) -> None:
        self.state = "NO_BED_ROI" if self.cfg.bed_roi is None else "EMPTY"
        self._pending_state = None
        self._pending_s = 0.0
        self.state_duration_s = 0.0
        self.in_bed_total_s = 0.0
        self.bed_edge_total_s = 0.0
        self.out_of_bed_total_s = 0.0
        self.empty_total_s = 0.0
        self.monitored_total_s = 0.0
        self.bed_exit_count = 0
        self.autonomous_bed_exit_count = 0
        self.self_exit_room_leave_count = 0
        self._last_exit_was_autonomous = False
        self._was_ever_in_bed = False
        self._border_exit_recent_s = 0.0

    def update_config(self, config: AnalyticsConfig) -> None:
        had_bed = self.cfg.bed_roi is not None
        has_bed = config.bed_roi is not None
        self.cfg = config
        if not has_bed:
            self.state = "NO_BED_ROI"
            self._pending_state = None
            self._pending_s = 0.0
        elif not had_bed and has_bed:
            self.state = "EMPTY"
            self._pending_state = None
            self._pending_s = 0.0
            self.state_duration_s = 0.0

    def update(
        self,
        tracks: list[Track],
        dt_s: float,
        emit_fn,
    ) -> dict[str, Any]:
        self.monitored_total_s += dt_s

        if self.cfg.bed_roi is None:
            self.state = "NO_BED_ROI"
            return self.summary()

        # Update per-track bed timers
        for tr in tracks:
            if tr.bed_overlap >= self.cfg.bed_enter_overlap:
                tr.in_bed_total_s += dt_s
                tr.ever_in_bed = True
            elif tr.bed_overlap < self.cfg.bed_exit_overlap:
                tr.out_bed_total_s += dt_s

        # Determine instantaneous candidate bed state using hysteresis
        patient_tracks = [t for t in tracks if t.role == "PATIENT"]
        primary = patient_tracks[0] if patient_tracks else (tracks[0] if tracks else None)

        # Track whether a solo patient in a border-adjacent BedROI is actively stepping out of
        # the camera frame edge (distinguishes rapid border departure from in-bed quilt occlusion).
        if len(tracks) >= 2:
            self._border_exit_recent_s = 0.0
        elif (
            self.state in ("IN_BED", "BED_EDGE")
            and len(tracks) == 1
            and primary is not None
            and primary.missed_frames == 0
        ):
            at_frame_edge = (
                primary.x0 <= 2
                or primary.y0 <= 2
                or primary.x1 >= WIDTH - 3
                or primary.y1 >= HEIGHT - 3
            )
            hist_shift = 0.0
            if len(primary.history) >= 2:
                now_t = primary.history[-1].t_s
                ref_s = next((s for s in primary.history if (now_t - s.t_s) <= 2.5), primary.history[0])
                hist_shift = math.hypot(primary.cx - ref_s.cx, primary.cy - ref_s.cy)
            if (
                at_frame_edge
                and primary.bed_overlap < 0.78
                and (primary.speed_px_s >= 5.0 or hist_shift >= 8.0 or primary.bed_overlap < 0.50)
            ):
                self._border_exit_recent_s = 2.8
            else:
                self._border_exit_recent_s = max(0.0, self._border_exit_recent_s - dt_s)
        else:
            self._border_exit_recent_s = max(0.0, self._border_exit_recent_s - dt_s)

        if not tracks or primary is None:
            raw_state = "EMPTY"
        else:
            ov = primary.bed_overlap
            # Hysteresis on exiting bed
            in_bed_thresh = self.cfg.bed_exit_overlap if self.state == "IN_BED" else self.cfg.bed_enter_overlap
            if ov >= in_bed_thresh:
                if (
                    self.cfg.mount_mode == "side_angled"
                    and primary.posture == "SITTING"
                    and ov < 0.65
                ):
                    raw_state = "BED_EDGE"
                else:
                    raw_state = "IN_BED"
            elif ov >= self.cfg.bed_edge_overlap:
                raw_state = "BED_EDGE"
            else:
                # Also check if any OTHER confirmed track is in bed (in case role swapped briefly)
                if any(t.bed_overlap >= self.cfg.bed_enter_overlap for t in tracks):
                    raw_state = "IN_BED"
                else:
                    raw_state = "OUT_OF_BED"

        # Debounce transitions so 1-frame noise never causes spurious bed-exit alarms
        if raw_state == self.state:
            self._pending_state = None
            self._pending_s = 0.0
            self.state_duration_s += dt_s
        else:
            if self._pending_state == raw_state:
                self._pending_s += dt_s
            else:
                self._pending_state = raw_state
                self._pending_s = dt_s

            # Allow quicker entry into IN_BED/EMPTY on cold start, full debounce on state flips
            req_s = 0.35 if (self.state == "EMPTY" and self.monitored_total_s < 2.0) else self.cfg.bed_debounce_s
            if self._pending_s >= req_s:
                prev = self.state
                self.state = raw_state
                self.state_duration_s = self._pending_s
                self._pending_state = None
                self._pending_s = 0.0
                self._on_transition(prev, raw_state, tracks, primary, emit_fn)
            else:
                self.state_duration_s += dt_s

        # Accumulate confirmed state durations
        if self.state == "IN_BED":
            self.in_bed_total_s += dt_s
            self._was_ever_in_bed = True
        elif self.state == "BED_EDGE":
            self.bed_edge_total_s += dt_s
            self._was_ever_in_bed = True
        elif self.state == "OUT_OF_BED":
            self.out_of_bed_total_s += dt_s
        elif self.state == "EMPTY":
            self.empty_total_s += dt_s

        return self.summary()

    def _on_transition(
        self,
        prev: str,
        curr: str,
        tracks: list[Track],
        primary: Track | None,
        emit_fn,
    ) -> None:
        tid = primary.track_id if primary else None
        n_people = len(tracks)

        if curr == "IN_BED":
            self._last_exit_was_autonomous = False
            self._border_exit_recent_s = 0.0
            emit_fn(
                category="bed",
                event_type="BED_ENTER",
                severity="info",
                title="进入床区（在床）",
                detail=f"目标 ID#{tid} 进入床区（此前状态：{prev}）",
                track_id=tid,
                metrics={"prev_state": prev, "person_count": n_people},
            )
        elif curr == "BED_EDGE" and prev == "IN_BED":
            emit_fn(
                category="bed",
                event_type="BED_EDGE_RISE",
                severity="warn",
                title="床边坐起 / 准备离床",
                detail=f"目标 ID#{tid} 由卧床转为床边坐起（在场人数：{n_people}）",
                track_id=tid,
                metrics={"person_count": n_people},
            )
        elif curr == "OUT_OF_BED" and prev in ("IN_BED", "BED_EDGE"):
            self.bed_exit_count += 1
            autonomous = n_people <= 1
            self._last_exit_was_autonomous = autonomous
            if autonomous:
                self.autonomous_bed_exit_count += 1
                emit_fn(
                    category="bed",
                    event_type="AUTONOMOUS_BED_EXIT",
                    severity="warn",
                    title="单人自主离床",
                    detail=f"无陪护人员在场，目标 ID#{tid} 自主离开床区（累计自主离床 {self.autonomous_bed_exit_count} 次）",
                    track_id=tid,
                    metrics={"bed_exit_count": self.bed_exit_count, "autonomous_bed_exit_count": self.autonomous_bed_exit_count},
                )
            else:
                emit_fn(
                    category="bed",
                    event_type="ASSISTED_BED_EXIT",
                    severity="info",
                    title="陪护协助离床",
                    detail=f"在场 {n_people} 人，目标 ID#{tid} 离开床区",
                    track_id=tid,
                    metrics={"person_count": n_people, "bed_exit_count": self.bed_exit_count},
                )
        elif curr == "EMPTY" and prev in ("OUT_OF_BED", "BED_EDGE", "IN_BED"):
            # Only count autonomous room departure when an actual OUT_OF_BED autonomous exit
            # was observed first, OR when a solo person in a border-adjacent bed was actively
            # crossing out of the frame edge right before the room became empty.
            # Direct center-bed IN_BED/BED_EDGE -> EMPTY dropouts (e.g. pulling a thick winter
            # quilt over the head) must NEVER fabricate fake-disability room leaves!
            if prev == "OUT_OF_BED" and self._last_exit_was_autonomous:
                self.self_exit_room_leave_count += 1
                self._last_exit_was_autonomous = False
                self._border_exit_recent_s = 0.0
                emit_fn(
                    category="bed",
                    event_type="SELF_ROOM_LEAVE",
                    severity="warn",
                    title="自主离床后独自离开房间",
                    detail=f"被照护人自主离床后离开监测视野，房间变为空房（累计 {self.self_exit_room_leave_count} 次）",
                    track_id=tid,
                    metrics={"self_exit_room_leave_count": self.self_exit_room_leave_count},
                )
            elif prev in ("IN_BED", "BED_EDGE") and self._border_exit_recent_s > 0.0:
                self._border_exit_recent_s = 0.0
                self._last_exit_was_autonomous = False
                self.bed_exit_count += 1
                self.autonomous_bed_exit_count += 1
                self.self_exit_room_leave_count += 1
                emit_fn(
                    category="bed",
                    event_type="AUTONOMOUS_BED_EXIT",
                    severity="warn",
                    title="单人自主离床（边缘快速离场）",
                    detail=f"无陪护人员在场，目标从靠边床区起身并走出画面边界（累计自主离床 {self.autonomous_bed_exit_count} 次）",
                    track_id=tid,
                    metrics={
                        "bed_exit_count": self.bed_exit_count,
                        "autonomous_bed_exit_count": self.autonomous_bed_exit_count,
                        "border_exit": True,
                    },
                )
                emit_fn(
                    category="bed",
                    event_type="SELF_ROOM_LEAVE",
                    severity="warn",
                    title="自主离床后独自离开房间",
                    detail=f"被照护人起身穿过画面边界离开房间，监测视野变为空房（累计 {self.self_exit_room_leave_count} 次）",
                    track_id=tid,
                    metrics={"self_exit_room_leave_count": self.self_exit_room_leave_count, "border_exit": True},
                )
            else:
                emit_fn(
                    category="bed",
                    event_type="ROOM_EMPTY",
                    severity="info",
                    title="房间无人 / 遮挡暂失" if prev in ("IN_BED", "BED_EDGE") else "房间无人",
                    detail=(
                        f"目标在床态（{prev}）直接消失（可能为厚被遮挡，不计自主离房）"
                        if prev in ("IN_BED", "BED_EDGE")
                        else f"目标离开视野（此前状态：{prev}）"
                    ),
                    track_id=tid,
                )

    def summary(self) -> dict[str, Any]:
        occupied_s = self.in_bed_total_s + self.bed_edge_total_s
        bed_pct = (100.0 * occupied_s / self.monitored_total_s) if self.monitored_total_s > 0.5 else 0.0
        return {
            "state": self.state,
            "state_duration_s": round(self.state_duration_s, 1),
            "bed_calibrated": self.cfg.bed_roi is not None,
            "in_bed_s": round(self.in_bed_total_s, 1),
            "bed_edge_s": round(self.bed_edge_total_s, 1),
            "out_of_bed_s": round(self.out_of_bed_total_s, 1),
            "empty_s": round(self.empty_total_s, 1),
            "bed_occupancy_pct": round(bed_pct, 1),
            "bed_exit_count": self.bed_exit_count,
            "autonomous_bed_exit_count": self.autonomous_bed_exit_count,
            "self_exit_room_leave_count": self.self_exit_room_leave_count,
        }


# ---------------------------------------------------------------------------
# 2. Multi-Cue Temporal Fall Detector (多特征时序跌倒识别)
# ---------------------------------------------------------------------------
@dataclass
class _FallTrackMem:
    state: str = "NORMAL"          # NORMAL | FALL_SUSPECTED | FALL_CONFIRMED
    suspected_s: float = 0.0
    immobile_s: float = 0.0
    immobile_hits: int = 0
    recovery_s: float = 0.0
    peak_descent_score: float = 0.0
    peak_drop_vy: float = 0.0
    recent_ml_descent: float = 0.0
    pre_aspect: float = 0.6
    pre_height: float = 40.0
    ever_upright_or_bed: bool = False
    foreshortened_fall: bool = False
    confirmed_count: int = 0


class FallDetector:
    """Multi-cue temporal fall detector with Bed-ROI exclusion and post-fall immobility confirmation."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self._mem: dict[int, _FallTrackMem] = {}
        self.confirmed_falls_total: int = 0

    def reset(self) -> None:
        self._mem.clear()
        self.confirmed_falls_total = 0

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config

    def update(self, tracks: list[Track], dt_s: float, emit_fn) -> dict[str, Any]:
        active_ids = {t.track_id for t in tracks}
        for stale_id in [tid for tid in self._mem if tid not in active_ids]:
            del self._mem[stale_id]

        overall_state = "NORMAL"
        max_conf = 0.0
        active_fall_tracks: list[int] = []

        for tr in tracks:
            if not self.cfg.fall_enabled:
                tr.fall_state = "NORMAL"
                tr.fall_confidence = 0.0
                tr.fall_cues = {}
                continue

            mem = self._mem.setdefault(tr.track_id, _FallTrackMem())
            self._eval_track(tr, mem, dt_s, emit_fn)

            if tr.fall_state == "FALL_CONFIRMED":
                overall_state = "FALL_CONFIRMED"
                active_fall_tracks.append(tr.track_id)
            elif tr.fall_state == "FALL_SUSPECTED" and overall_state != "FALL_CONFIRMED":
                overall_state = "FALL_SUSPECTED"
                active_fall_tracks.append(tr.track_id)
            if tr.fall_confidence > max_conf:
                max_conf = tr.fall_confidence

        return {
            "state": overall_state,
            "max_confidence": round(max_conf, 2),
            "active_track_ids": active_fall_tracks,
            "confirmed_falls_total": self.confirmed_falls_total,
        }

    def _eval_track(self, tr: Track, mem: _FallTrackMem, dt_s: float, emit_fn) -> None:
        # 0. Coasting / missing-detection guard: NEVER accumulate immobility/recovery time
        #    or confirm/clear a fall on unmeasured predicted frames!
        if tr.missed_frames > 0:
            tr.fall_state = mem.state
            cues = dict(tr.fall_cues) if isinstance(tr.fall_cues, dict) else {}
            cues["coasting"] = True
            cues["immobile_s"] = round(mem.immobile_s, 1)
            cues["immobile_hits"] = mem.immobile_hits
            tr.fall_cues = cues
            return

        # Track whether this person was ever seen upright or on bed (guards against static floor warm objects)
        ml_upright_or_bed = False
        if isinstance(tr.posture_probs, dict):
            ml_upright_or_bed = (
                float(tr.posture_probs.get("STANDING", 0.0)) >= 0.45
                or float(tr.posture_probs.get("SITTING", 0.0)) >= 0.45
                or float(tr.posture_probs.get("LYING_IN_BED", 0.0)) >= 0.45
            )
        if (
            tr.aspect_ratio < 0.92
            or tr.orientation_deg < 40.0
            or tr.bed_overlap >= 0.25
            or getattr(tr, "ml_bed_overlap", 0.0) >= 0.25
            or ml_upright_or_bed
        ):
            mem.ever_upright_or_bed = True

        # 1. Bed ROI Exclusion: lying in bed is NEVER a fall! (Aligned with cfg.bed_enter_overlap)
        if self.cfg.bed_roi is not None and tr.bed_overlap >= self.cfg.bed_enter_overlap:
            if mem.state == "FALL_CONFIRMED":
                emit_fn(
                    category="fall",
                    event_type="FALL_RECOVERED",
                    severity="ok",
                    title="跌倒预警解除（已回到床区）",
                    detail=f"目标 ID#{tr.track_id} 已回到床区，跌倒状态解除",
                    track_id=tr.track_id,
                )
            mem.state = "NORMAL"
            mem.suspected_s = 0.0
            mem.immobile_s = 0.0
            mem.immobile_hits = 0
            mem.recovery_s = 0.0
            mem.peak_descent_score = 0.0
            mem.recent_ml_descent = 0.0
            mem.foreshortened_fall = False
            tr.fall_state = "NORMAL"
            tr.fall_confidence = 0.0
            tr.fall_cues = {"excluded_in_bed": True}
            return

        # 2. Extract pre-fall kinematics from sliding history window [t-5.5s .. t-0.25s]
        now_t = tr.history[-1].t_s if tr.history else tr.last_seen_s
        pre_samples = [s for s in tr.history if 0.25 <= (now_t - s.t_s) <= 5.5]
        recent_samples = [s for s in tr.history if (now_t - s.t_s) <= 1.2]

        if pre_samples:
            pre_max_h = max(s.height for s in pre_samples)
            pre_min_aspect = min(s.aspect_ratio for s in pre_samples)
            pre_min_y0 = min(s.y0 for s in pre_samples)
            pre_min_cy = min(s.cy for s in pre_samples)
            pre_min_head_y = min(s.head_y for s in pre_samples)
            pre_min_area = min(s.area for s in pre_samples)
            was_upright_or_bed = (
                pre_min_aspect < 0.94
                or any(s.orientation_deg < 42.0 for s in pre_samples)
                or any(s.bed_overlap >= 0.22 for s in pre_samples)
            )
        else:
            pre_max_h = tr.height
            pre_min_aspect = tr.aspect_ratio
            pre_min_y0 = tr.y0
            pre_min_cy = tr.cy
            pre_min_head_y = tr.head_y
            pre_min_area = tr.area
            was_upright_or_bed = mem.ever_upright_or_bed

        peak_vy = max((s.vy_px_s for s in recent_samples), default=tr.vy)
        avg_recent_speed = (
            sum(s.speed_px_s for s in recent_samples[-5:]) / max(1, len(recent_samples[-5:]))
            if recent_samples
            else tr.speed_px_s
        )
        # Also compute net displacement over last ~0.8s (more noise-immune than instantaneous speed)
        disp_samples = [s for s in tr.history if (now_t - s.t_s) <= 0.9]
        if len(disp_samples) >= 2:
            span_t = max(0.15, disp_samples[-1].t_s - disp_samples[0].t_s)
            net_speed = math.hypot(
                disp_samples[-1].cx - disp_samples[0].cx,
                disp_samples[-1].cy - disp_samples[0].cy,
            ) / span_t
        else:
            net_speed = tr.speed_px_s
        eff_speed = min(avg_recent_speed, net_speed * 1.25)

        # 3. Compute the 4 transparent physical fall cues
        is_foreshortened_cand = False
        ref_pre_h = max(float(pre_max_h), mem.pre_height) if mem.state != "NORMAL" else float(pre_max_h)
        ref_pre_aspect = min(pre_min_aspect, mem.pre_aspect) if mem.state != "NORMAL" else pre_min_aspect

        if self.cfg.mount_mode == "side_angled":
            # Guard: a person whose silhouette is cropped at the bottom border BOTH before and now
            # with small vertical drop is merely close to the camera (upper torso view), NOT falling!
            border_cropped_before = bool(pre_samples) and all(s.y1 >= HEIGHT - 3 for s in pre_samples[-4:])
            border_cropped_now = tr.y1 >= HEIGHT - 3

            # Cue A: True downward drop of centroid & head (not just bbox-bottom flicker)
            vy_cue = max(0.0, min(1.0, peak_vy / max(1.0, self.cfg.fall_drop_vy_px_s)))
            cy_drop_px = tr.cy - pre_min_cy
            head_drop_px = tr.head_y - pre_min_head_y
            y0_drop_px = tr.y0 - pre_min_y0
            cy_drop = cy_drop_px / max(16.0, ref_pre_h * 0.45)
            head_drop = head_drop_px / max(18.0, ref_pre_h * 0.55)
            # Require genuine downward travel of body/head (at least 12px centroid or 16px head drop)
            if cy_drop_px < 12.0 and head_drop_px < 16.0:
                inst_descent = 0.0
            elif border_cropped_before and border_cropped_now and cy_drop_px < 22.0 and head_drop_px < 24.0:
                inst_descent = 0.0
            else:
                inst_descent = max(
                    0.5 * vy_cue + 0.5 * min(1.0, max(0.0, cy_drop)),
                    min(1.0, max(0.0, 0.5 * (cy_drop + head_drop))),
                )

            # Cue C: Floor zone presence (lower region of side-angled view)
            # A close-up seated/standing person whose upper torso fills >48% of frame height
            # while cropped at the bottom border (y1 >= HEIGHT-3) is NOT lying flat on a floor!
            bottom_ratio = tr.y1 / float(HEIGHT)
            top_ratio = tr.y0 / float(HEIGHT)
            cy_ratio = tr.cy / float(HEIGHT)
            height_ratio = tr.height / float(HEIGHT)
            floor_y = self.cfg.floor_zone_y_ratio
            if height_ratio > 0.48 or (border_cropped_now and top_ratio < 0.48):
                floor_score = 0.0
            else:
                bot_cue = max(0.0, min(1.0, (bottom_ratio - (floor_y - 0.06)) / 0.14))
                cy_cue = max(0.0, min(1.0, (cy_ratio - (floor_y - 0.08)) / 0.16))
                top_cue = max(0.0, min(1.0, (top_ratio - 0.44) / 0.18))
                floor_score = 0.40 * bot_cue + 0.35 * cy_cue + 0.25 * top_cue

            # Cue B: Posture collapse — supports BOTH sideways horizontal falls (ar >= 1.05 or angle >= 50)
            # AND foreshortened/curled falls along the camera depth axis (sharp vertical height collapse,
            # strong relative aspect expansion vs pre-fall standing, deep floor landing, and sustained immobility).
            aspect_cue = max(0.0, min(1.0, (tr.aspect_ratio - 0.95) / max(0.15, self.cfg.fall_aspect_lying - 0.95)))
            angle_cue = max(0.0, min(1.0, (tr.orientation_deg - 42.0) / max(10.0, self.cfg.fall_angle_lying_deg - 42.0)))
            h_ratio = tr.height / max(1.0, ref_pre_h)
            height_collapse_cue = (
                max(0.0, min(1.0, (0.90 - h_ratio) / max(0.12, 0.90 - self.cfg.fall_height_drop_ratio)))
                if ref_pre_h >= 24.0
                else 0.0
            )
            if tr.aspect_ratio < 1.05 and tr.orientation_deg < 50.0:
                foreshortened_ok = (
                    floor_score >= 0.75
                    and ref_pre_h >= 40.0
                    and h_ratio <= 0.72
                    and tr.aspect_ratio >= 0.64
                    and tr.aspect_ratio >= ref_pre_aspect * 1.50
                    and tr.orientation_deg >= 18.0
                    and (
                        mem.foreshortened_fall
                        or (was_upright_or_bed and cy_drop_px >= 24.0 and y0_drop_px >= 28.0)
                    )
                )
                if foreshortened_ok:
                    rel_ar_cue = max(0.0, min(1.0, ((tr.aspect_ratio / max(0.20, ref_pre_aspect)) - 1.35) / 0.75))
                    tilt_cue = max(0.0, min(1.0, (tr.orientation_deg - 14.0) / 22.0))
                    posture_score = 0.42 * height_collapse_cue + 0.35 * rel_ar_cue + 0.23 * tilt_cue
                    is_foreshortened_cand = posture_score >= 0.55
                else:
                    # Visually upright silhouette -> never collapsed posture!
                    posture_score = 0.0
            else:
                geom_flat = 0.60 * aspect_cue + 0.40 * angle_cue
                posture_score = 0.65 * geom_flat + 0.35 * height_collapse_cue
        else:
            # Top-down mount mode: fall = sudden silhouette expansion & elongation outside bed
            elong = max(tr.aspect_ratio, 1.0 / max(0.05, tr.aspect_ratio))
            pre_elong = max(pre_min_aspect, 1.0 / max(0.05, pre_min_aspect)) if pre_samples else 1.0
            area_exp = (tr.area / float(max(1, pre_min_area))) - 1.0
            inst_descent = max(0.0, min(1.0, area_exp / 0.55))
            posture_score = max(0.0, min(1.0, (elong - 1.25) / 0.50))
            if pre_elong > 1.55 and mem.state == "NORMAL":
                posture_score *= 0.5  # Already elongated before; require transition
            floor_score = 1.0 if tr.bed_overlap < 0.15 else 0.0

        use_ml_cues = isinstance(tr.action_probs, dict) and isinstance(tr.posture_probs, dict)
        p_upright = 0.0
        p_lying_floor = 0.0
        p_fall_down = 0.0
        if use_ml_cues:
            p_act = tr.action_probs or {}
            p_pos = tr.posture_probs or {}
            p_fall_impact = float(p_act.get("fall_impact", 0.0))
            p_fall_down = float(p_act.get("fall_down", 0.0))
            p_bed_care = float(p_act.get("bed_care", 0.0))
            p_lying_floor = float(p_pos.get("LYING_FLOOR", 0.0))
            p_upright = float(p_pos.get("STANDING", 0.0)) + 0.70 * float(p_pos.get("SITTING", 0.0))
            p_safe_posture = (
                float(p_pos.get("STANDING", 0.0))
                + 0.85 * float(p_pos.get("SITTING", 0.0))
                + float(p_pos.get("LYING_IN_BED", 0.0))
            )
            eff_bed = (
                float(tr.bed_overlap)
                if self.cfg.bed_roi is not None
                else max(float(tr.bed_overlap), float(getattr(tr, "ml_bed_overlap", 0.0)))
            )

            mem.recent_ml_descent = max(p_fall_impact, max(0.0, mem.recent_ml_descent - dt_s * 0.28))
            ml_descent = max(p_fall_impact, mem.recent_ml_descent)
            ml_posture = max(p_lying_floor, 0.90 * p_fall_down)
            if p_bed_care >= 0.65 and eff_bed >= 0.25:
                ml_descent *= 0.25
                ml_posture *= 0.25

            geo_descent = inst_descent
            geo_posture = posture_score
            is_foreshortened_active = is_foreshortened_cand or mem.foreshortened_fall
            if (p_safe_posture >= 0.72 and p_lying_floor < 0.20) and not is_foreshortened_active:
                inst_descent = min(1.0, 0.70 * ml_descent + 0.30 * geo_descent)
                posture_score = min(1.0, 0.70 * ml_posture + 0.30 * geo_posture)
            else:
                inst_descent = min(1.0, max(0.75 * geo_descent, 0.58 * ml_descent + 0.42 * geo_descent))
                posture_score = min(1.0, max(0.75 * geo_posture, 0.60 * ml_posture + 0.40 * geo_posture))

            # Physical corroboration guards: prevent stationary seated/upright people from
            # accumulating ML fall cues when visual kinematics show zero downward drop or collapse.
            if mem.state == "NORMAL" and geo_descent < 0.12:
                inst_descent = min(inst_descent, 0.35)
            if geo_posture < 0.12:
                posture_score = min(posture_score, 0.45)

            ml_off_bed = 1.0 - min(1.0, max(0.0, (eff_bed - 0.15) / 0.35))
            floor_score = min(1.0, floor_score * ml_off_bed)

        if self.cfg.mount_mode == "side_angled":
            if mem.foreshortened_fall:
                is_upright_now = (
                    floor_score < 0.25
                    or tr.height >= mem.pre_height * 0.78
                    or (tr.aspect_ratio < 0.60 and tr.orientation_deg < 22.0)
                )
            else:
                is_upright_now = tr.aspect_ratio < 0.90 and tr.orientation_deg < 44.0
        else:
            is_upright_now = max(tr.aspect_ratio, 1.0 / max(0.05, tr.aspect_ratio)) < 1.32

        if (
            use_ml_cues
            and not (is_foreshortened_cand or mem.foreshortened_fall)
            and p_upright >= 0.72
            and p_lying_floor < 0.20
            and p_fall_down < 0.20
        ):
            is_upright_now = True

        is_collapsed_now = posture_score >= 0.55 and floor_score >= 0.50
        is_immobile_now = eff_speed <= self.cfg.fall_immobility_px_s

        # 4. State machine transitions (require stable non-occluded track & bounded dt_s credit)
        max_step = max(0.1, float(self.cfg.fall_max_immobile_step_s))
        immobile_step = min(dt_s, max_step)
        min_confirm_hits = max(1, int(self.cfg.fall_min_confirm_hits))

        if mem.state == "NORMAL":
            impact_score = 0.38 * inst_descent + 0.37 * posture_score + 0.25 * floor_score
            stable_track = tr.hits >= 6 and tr.missed_frames == 0 and len(pre_samples) >= 2
            if stable_track and was_upright_or_bed and inst_descent >= 0.48 and is_collapsed_now and impact_score >= 0.56:
                mem.state = "FALL_SUSPECTED"
                mem.suspected_s = immobile_step
                mem.immobile_s = immobile_step if is_immobile_now else 0.0
                mem.immobile_hits = 1 if is_immobile_now else 0
                mem.recovery_s = 0.0
                mem.peak_descent_score = inst_descent
                mem.peak_drop_vy = peak_vy
                mem.pre_aspect = pre_min_aspect
                mem.pre_height = float(pre_max_h)
                mem.foreshortened_fall = is_foreshortened_cand
                emit_fn(
                    category="fall",
                    event_type="FALL_SUSPECTED",
                    severity="warn",
                    title="疑似跌倒（进入倒地滞留确认）",
                    detail=f"目标 ID#{tr.track_id} 出现快速下坠与倒地姿态（下坠评分 {inst_descent:.2f}，姿态 {posture_score:.2f}）",
                    track_id=tr.track_id,
                    metrics={
                        "descent_score": round(inst_descent, 2),
                        "posture_score": round(posture_score, 2),
                        "floor_score": round(floor_score, 2),
                        "aspect_ratio": round(tr.aspect_ratio, 2),
                        "foreshortened": mem.foreshortened_fall,
                    },
                )

        elif mem.state == "FALL_SUSPECTED":
            mem.suspected_s += min(dt_s, 1.0)
            mem.peak_descent_score = max(mem.peak_descent_score, inst_descent)
            mem.peak_drop_vy = max(mem.peak_drop_vy, peak_vy)

            if is_upright_now or floor_score < 0.25:
                # False alarm (e.g., bent down to pick up slippers and stood back up)
                mem.state = "NORMAL"
                mem.suspected_s = 0.0
                mem.immobile_s = 0.0
                mem.immobile_hits = 0
                mem.peak_descent_score = 0.0
                mem.foreshortened_fall = False
            else:
                if is_collapsed_now and is_immobile_now:
                    mem.immobile_s += immobile_step
                    mem.immobile_hits += 1
                elif is_collapsed_now:
                    mem.immobile_s = max(0.0, mem.immobile_s - immobile_step * 0.25)

                req_confirm_s = max(self.cfg.fall_confirm_s, 2.0) if mem.foreshortened_fall else self.cfg.fall_confirm_s
                req_hits = max(min_confirm_hits, 4) if mem.foreshortened_fall else min_confirm_hits
                immob_score = min(1.0, mem.immobile_s / max(0.3, req_confirm_s))
                total_conf = (
                    0.28 * mem.peak_descent_score
                    + 0.28 * posture_score
                    + 0.18 * floor_score
                    + 0.26 * immob_score
                )
                if (
                    mem.immobile_s >= req_confirm_s
                    and mem.immobile_hits >= req_hits
                    and total_conf >= self.cfg.fall_score_threshold
                ):
                    mem.state = "FALL_CONFIRMED"
                    mem.confirmed_count += 1
                    self.confirmed_falls_total += 1
                    emit_fn(
                        category="fall",
                        event_type="FALL_CONFIRMED",
                        severity="critical",
                        title="⚠ 确认跌倒告警！",
                        detail=(
                            f"目标 ID#{tr.track_id} 跌倒后在地面滞留 {mem.immobile_s:.1f}s 未起身"
                            f"（综合置信度 {total_conf * 100:.0f}%，长宽比 {mem.pre_aspect:.2f}→{tr.aspect_ratio:.2f}）"
                        ),
                        track_id=tr.track_id,
                        metrics={
                            "confidence": round(total_conf, 2),
                            "immobile_s": round(mem.immobile_s, 1),
                            "immobile_hits": mem.immobile_hits,
                            "descent_score": round(mem.peak_descent_score, 2),
                            "posture_score": round(posture_score, 2),
                            "floor_score": round(floor_score, 2),
                            "pre_aspect": round(mem.pre_aspect, 2),
                            "post_aspect": round(tr.aspect_ratio, 2),
                            "foreshortened": mem.foreshortened_fall,
                        },
                    )
                elif mem.suspected_s > req_confirm_s * 3.5 and mem.immobile_s < req_confirm_s * 0.5:
                    # Person is moving actively on floor (e.g., exercising/crawling), don't stay stuck in suspected forever
                    mem.state = "NORMAL"
                    mem.suspected_s = 0.0
                    mem.immobile_s = 0.0
                    mem.immobile_hits = 0
                    mem.foreshortened_fall = False

        elif mem.state == "FALL_CONFIRMED":
            if is_upright_now:
                mem.recovery_s += min(dt_s, 0.8)
                if mem.recovery_s >= self.cfg.fall_recovery_s:
                    mem.state = "NORMAL"
                    mem.suspected_s = 0.0
                    mem.immobile_s = 0.0
                    mem.immobile_hits = 0
                    mem.recovery_s = 0.0
                    mem.peak_descent_score = 0.0
                    mem.foreshortened_fall = False
                    emit_fn(
                        category="fall",
                        event_type="FALL_RECOVERED",
                        severity="ok",
                        title="跌倒告警恢复（目标已自行站起）",
                        detail=f"目标 ID#{tr.track_id} 已连续直立恢复 {self.cfg.fall_recovery_s:.1f}s",
                        track_id=tr.track_id,
                    )
            else:
                mem.recovery_s = 0.0
                if is_immobile_now:
                    mem.immobile_s += immobile_step
                    mem.immobile_hits += 1

        # Final confidence & cue snapshot
        immob_score = min(1.0, mem.immobile_s / max(0.3, self.cfg.fall_confirm_s))
        eff_descent = mem.peak_descent_score if mem.state != "NORMAL" else inst_descent
        total_conf = (
            0.28 * eff_descent
            + 0.28 * posture_score
            + 0.18 * floor_score
            + 0.26 * immob_score
        )
        if mem.state == "NORMAL":
            total_conf = min(total_conf, 0.45)

        tr.fall_state = mem.state
        tr.fall_confidence = float(min(0.99, max(0.0, total_conf)))
        tr.fall_cues = {
            "descent": round(eff_descent, 2),
            "posture": round(posture_score, 2),
            "floor": round(floor_score, 2),
            "immobility": round(immob_score, 2),
            "immobile_s": round(mem.immobile_s, 1),
            "immobile_hits": mem.immobile_hits,
            "coasting": False,
            "ml_backend": use_ml_cues,
        }


# ---------------------------------------------------------------------------
# 3. 长护险“三假”反欺诈审计引擎 (反假失能 · 反假评估 · 反假服务)
# ---------------------------------------------------------------------------
@dataclass
class _OrderSession:
    """Tracks either an explicit or auto-detected home-care service / assessment session."""

    kind: str                  # "service" | "assessment"
    active: bool = False
    manual: bool = False
    started_at_s: float = 0.0
    ended_at_s: float = 0.0
    total_s: float = 0.0
    single_person_s: float = 0.0
    multi_person_s: float = 0.0
    empty_s: float = 0.0
    bedside_interaction_s: float = 0.0
    patient_in_bed_co_s: float = 0.0
    max_persons: int = 0
    caregiver_motion_sum: float = 0.0
    caregiver_motion_samples: int = 0
    patient_response_s: float = 0.0
    # Coarse per-second timeline buckets: (rel_t_s, multi_s, bedside_s)
    segment_samples: list[tuple[float, float, float]] = field(default_factory=list)
    verdict: str = "NO_SESSION"
    verdict_label: str = "待核验"
    reasons: list[str] = field(default_factory=list)


class LtcTriFraudEngine:
    """Long-Term Care Insurance (长护险) '三假' Anti-Fraud Supervision Engine.

    Simultaneously evaluates:
      1. 反假失能 (Fake Disability): daily autonomous mobility vs declared disability level
      2. 反假评估 (Fake Assessment): onsite assessment visit compliance + post-departure staged rebound
      3. 反假服务 (Fake Service): caregiver co-presence, visit duration & active bedside interaction
    """

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self.reset()

    def reset(self) -> None:
        self.clock_s: float = 0.0
        self.monitored_s: float = 0.0

        # --- Pillar 1: Anti-Fake-Disability (反假失能) ---
        self.autonomous_upright_s: float = 0.0
        self.bed_linked_upright_s: float = 0.0
        self.unlinked_solo_upright_s: float = 0.0
        self.autonomous_off_bed_s: float = 0.0
        self.autonomous_distance_px: float = 0.0
        self.peak_autonomous_speed_px_s: float = 0.0
        self._visited_grid: set[tuple[int, int]] = set()  # 16x12 coarse room grid cells covered autonomously
        self._solo_since_bed_exit: bool = False
        self._empty_chain_s: float = 0.0
        self._fake_disability_alerted: bool = False
        self.fake_disability_verdict: str = "NORMAL_CONSISTENT"
        self.fake_disability_score: int = 0
        self.fake_disability_reasons: list[str] = []

        # --- Pillar 2: Anti-Fake-Assessment (反假评估) ---
        self.assessment_session = _OrderSession(kind="assessment", verdict="NO_ASSESSMENT", verdict_label="未启动评估核验")
        # Automatic "演戏装失能" rebound detector (works continuously even without manual start)
        self._co_bed_streak_s: float = 0.0
        self._co_visit_peak_persons: int = 0
        self._rebound_watch_remaining_s: float = 0.0
        self._rebound_elapsed_since_leave_s: float = 0.0
        self._rebound_walk_s: float = 0.0
        self._rebound_bed_exit_seen: bool = False
        self.staged_assessment_detected: bool = False
        self.staged_assessment_detail: str = ""
        self._staged_alerted: bool = False

        # --- Pillar 3: Anti-Fake-Service (反假服务) ---
        self.service_session = _OrderSession(kind="service", verdict="NO_SERVICE", verdict_label="暂无护理入场")
        self._auto_visit_active: bool = False
        self._auto_visit_pending_s: float = 0.0
        self._auto_visit_gap_s: float = 0.0
        self._service_final_alerted: bool = False
        self._assess_final_alerted: bool = False
        self.completed_service_audits: list[dict[str, Any]] = []
        self.completed_assessment_audits: list[dict[str, Any]] = []
        self._best_auto_service_summary: dict[str, Any] | None = None

        # General multi-person telemetry
        self.total_multi_person_s: float = 0.0
        self.total_bedside_care_s: float = 0.0
        self.max_concurrent_persons: int = 0

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config

    # ---- Explicit Work-Order Session Controls (工单核验开关) ----
    def start_service_session(self, emit_fn=None) -> dict[str, Any]:
        self.service_session = _OrderSession(
            kind="service",
            active=True,
            manual=True,
            started_at_s=self.clock_s,
            verdict="IN_PROGRESS",
            verdict_label="护理履约核验中",
        )
        self._service_final_alerted = False
        if emit_fn:
            emit_fn(
                category="fake_service",
                event_type="SERVICE_ORDER_STARTED",
                severity="info",
                title="启动上门护理工单核验",
                detail=f"核验标准：共现 ≥ {self.cfg.service_min_duration_s:.0f}s，床边有效护理占比 ≥ {self.cfg.service_min_bedside_ratio * 100:.0f}%",
            )
        return self._service_summary()

    def stop_service_session(self, emit_fn=None) -> dict[str, Any]:
        if self.service_session.active:
            self.service_session.active = False
            self.service_session.ended_at_s = self.clock_s
            self._evaluate_service_verdict(final=True, emit_fn=emit_fn)
            self.completed_service_audits.append(self._service_summary())
        return self._service_summary()

    def start_assessment_session(self, emit_fn=None) -> dict[str, Any]:
        self.assessment_session = _OrderSession(
            kind="assessment",
            active=True,
            manual=True,
            started_at_s=self.clock_s,
            verdict="IN_PROGRESS",
            verdict_label="失能评估核验中",
        )
        self._assess_final_alerted = False
        if emit_fn:
            emit_fn(
                category="fake_assessment",
                event_type="ASSESSMENT_ORDER_STARTED",
                severity="info",
                title="启动失能等级评估核验",
                detail=f"核验标准：现场多人在场 ≥ {self.cfg.assess_min_duration_s:.0f}s，近身查体占比 ≥ {self.cfg.assess_min_exam_ratio * 100:.0f}%",
            )
        return self._assessment_summary()

    def stop_assessment_session(self, emit_fn=None) -> dict[str, Any]:
        if self.assessment_session.active:
            self.assessment_session.active = False
            self.assessment_session.ended_at_s = self.clock_s
            self._evaluate_assessment_verdict(final=True, emit_fn=emit_fn)
            self.completed_assessment_audits.append(self._assessment_summary())
            # Automatically open post-assessment rebound watch window ("演戏装失能"跟踪!)
            if self.assessment_session.patient_in_bed_co_s >= 3.0:
                self._rebound_watch_remaining_s = self.cfg.assess_rebound_window_s
                self._rebound_elapsed_since_leave_s = 0.0
                self._rebound_walk_s = 0.0
                self._rebound_bed_exit_seen = False
        return self._assessment_summary()

    def _trim_auto_visit_trailing_gap(self) -> None:
        """Trim artificial trailing gap timeout from an auto-detected visit before final evaluation."""
        gap = self._auto_visit_gap_s
        s = self.service_session
        if gap <= 0.0:
            return
        s.total_s = max(s.multi_person_s, s.total_s - gap)
        s.single_person_s = max(0.0, s.single_person_s - gap)
        # Drop trailing zero-multi buckets produced only by the auto-close timeout tail
        while len(s.segment_samples) > 1 and s.segment_samples[-1][1] <= 1e-6:
            s.segment_samples.pop()

    def _record_completed_auto_service(self) -> None:
        summary = self._service_summary()
        self.completed_service_audits.append(summary)
        if not self.service_session.manual:
            prev = self._best_auto_service_summary
            if prev is None or (
                float(summary.get("multi_person_s", 0.0)),
                float(summary.get("bedside_care_s", 0.0)),
            ) >= (
                float(prev.get("multi_person_s", 0.0)),
                float(prev.get("bedside_care_s", 0.0)),
            ):
                self._best_auto_service_summary = summary

    def finalize_offline_audit(self, emit_fn=None) -> dict[str, Any]:
        """Finalize open auto-sessions at the end of an offline dataset batch audit."""
        if self.service_session.active or (
            self.service_session.verdict in ("NO_SERVICE", "IN_PROGRESS") and self.monitored_s >= 5.0
        ):
            was_auto_active = self.service_session.active and not self.service_session.manual
            if was_auto_active:
                self._trim_auto_visit_trailing_gap()
            self.service_session.active = False
            self.service_session.ended_at_s = self.clock_s
            self._evaluate_service_verdict(final=True, emit_fn=emit_fn)
            if was_auto_active:
                self._record_completed_auto_service()
            self._auto_visit_active = False
            self._auto_visit_gap_s = 0.0
        if self.assessment_session.active:
            self.assessment_session.active = False
            self.assessment_session.ended_at_s = self.clock_s
            self._evaluate_assessment_verdict(final=True, emit_fn=emit_fn)
        return self.summary(bed_summary=None)

    def update(
        self,
        tracks: list[Track],
        bed_summary: dict[str, Any],
        dt_s: float,
        emit_fn,
        fall_confirmed_total: int = 0,
        ml_bed_mask: Any | None = None,
    ) -> dict[str, Any]:
        self.clock_s += dt_s
        self.monitored_s += dt_s
        # Use visible (non-coasting) tracks for sharper presence & departure transitions
        vis_tracks = [t for t in tracks if t.missed_frames == 0]
        eff_tracks = vis_tracks if vis_tracks else tracks
        n_people = len(eff_tracks)
        if n_people > self.max_concurrent_persons:
            self.max_concurrent_persons = n_people

        patient = next((t for t in eff_tracks if t.role == "PATIENT"), eff_tracks[0] if eff_tracks else None)
        others = [t for t in eff_tracks if patient is None or t.track_id != patient.track_id]

        # Compute bedside / patient proximity & active care interaction
        # Require >= 2 freshly observed (non-coasting) tracks so leaving the room never credits ghost care time
        credit_dt = min(dt_s, 1.0)
        bedside_active = False
        caregiver_speed = 0.0
        if len(vis_tracks) >= 2:
            self.total_multi_person_s += credit_dt
            for cg in others:
                if cg.missed_frames > 0:
                    continue
                dist_to_target = math.inf
                if self.cfg.bed_roi is not None:
                    dist_to_target = min(dist_to_target, _point_to_bed_distance(cg.cx, cg.cy, self.cfg.bed_roi))
                elif ml_bed_mask is not None:
                    dist_to_target = min(dist_to_target, _point_to_bed_mask_distance(cg.cx, cg.cy, ml_bed_mask))
                if patient is not None:
                    dist_to_target = min(dist_to_target, math.hypot(cg.cx - patient.cx, cg.cy - patient.cy))
                caregiver_speed = max(caregiver_speed, cg.speed_px_s)
                if dist_to_target <= self.cfg.bedside_proximity_px:
                    # Either caregiver is moving actively or is physically leaning/touching patient/bed
                    if cg.speed_px_s >= self.cfg.caregiver_min_motion_px_s or dist_to_target <= self.cfg.bedside_proximity_px * 0.65:
                        bedside_active = True
            if bedside_active:
                self.total_bedside_care_s += credit_dt

        # ------------------------------------------------------------------
        # Pillar 1: 反假失能 (Anti-Fake-Disability) — Autonomous Mobility
        # ------------------------------------------------------------------
        is_autonomous = (n_people == 1 and patient is not None)
        if n_people >= 2:
            # Multi-person entered -> immediately break continuous solo-from-bed chain
            self._solo_since_bed_exit = False
            self._empty_chain_s = 0.0
        elif n_people == 0:
            # Allow brief empty-frame grace (< bed_chain_empty_grace_s) for 1-2 frame detector dropouts,
            # while still clearing the chain on genuine room departure to prevent accusing family members.
            self._empty_chain_s += dt_s
            if self._empty_chain_s >= max(0.0, float(self.cfg.bed_chain_empty_grace_s)):
                self._solo_since_bed_exit = False
        else:
            self._empty_chain_s = 0.0

        if is_autonomous and patient is not None and patient.missed_frames == 0:
            if self.cfg.bed_roi is not None and patient.bed_overlap >= self.cfg.bed_enter_overlap:
                self._solo_since_bed_exit = True
            off_bed = (
                patient.bed_overlap < self.cfg.bed_exit_overlap
                if self.cfg.bed_roi is not None
                else True
            )
            if off_bed:
                self.autonomous_off_bed_s += credit_dt
                if patient.posture in ("STANDING", "SITTING") and patient.fall_state == "NORMAL":
                    if patient.posture == "STANDING" or patient.speed_px_s >= 5.0:
                        self.autonomous_upright_s += credit_dt
                        bed_linked = (
                            self.cfg.bed_roi is not None
                            and (patient.ever_in_bed or self._solo_since_bed_exit)
                        )
                        if bed_linked:
                            self.bed_linked_upright_s += credit_dt
                        else:
                            self.unlinked_solo_upright_s += credit_dt
                    step_dist = patient.speed_px_s * credit_dt
                    if step_dist > 0.35:
                        self.autonomous_distance_px += step_dist
                    if patient.speed_px_s > self.peak_autonomous_speed_px_s:
                        self.peak_autonomous_speed_px_s = patient.speed_px_s
                    gx = int(min(15, max(0, patient.cx // 10)))
                    gy = int(min(11, max(0, patient.cy // 10)))
                    self._visited_grid.add((gx, gy))

        self._evaluate_fake_disability(bed_summary, emit_fn, fall_confirmed_total=fall_confirmed_total)

        # ------------------------------------------------------------------
        # Pillar 2: 反假评估 (Anti-Fake-Assessment) — Process & Rebound Watch
        # ------------------------------------------------------------------
        patient_in_bed_now = bool(
            patient is not None
            and (
                (self.cfg.bed_roi is not None and patient.bed_overlap >= self.cfg.bed_enter_overlap)
                or (
                    self.cfg.device_profile == "portable_ir_service"
                    and getattr(patient, "ml_bed_overlap", 0.0) >= self.cfg.bed_enter_overlap
                )
            )
        )
        patient_responding = bool(
            bedside_active
            and patient is not None
            and (patient.speed_px_s >= 1.2 or abs(patient.vy) >= 1.2)
        )

        # Explicit assessment session accounting
        if self.assessment_session.active:
            self._accum_session(
                self.assessment_session,
                n_people,
                bedside_active,
                patient_in_bed_now,
                caregiver_speed,
                dt_s,
                patient_responding=patient_responding,
            )
            self._evaluate_assessment_verdict(final=False, emit_fn=emit_fn)

        # Automatic "演戏装失能" (staged assessment rebound) detector:
        # Phase A: visitor/assessor is present while patient lies in bed
        if n_people >= 2 and patient_in_bed_now:
            self._co_bed_streak_s += dt_s
            self._co_visit_peak_persons = max(self._co_visit_peak_persons, n_people)
            self._rebound_watch_remaining_s = 0.0
        elif n_people <= 1:
            # Visitor/assessor just left after a sustained bedside visit -> arm rebound watch!
            if self._co_bed_streak_s >= 3.0:
                self._rebound_watch_remaining_s = self.cfg.assess_rebound_window_s
                self._rebound_elapsed_since_leave_s = 0.0
                self._rebound_walk_s = 0.0
                self._rebound_bed_exit_seen = False
            self._co_bed_streak_s = 0.0
            self._co_visit_peak_persons = 0

            # Phase B: monitor immediate autonomous recovery right after visitor leaves
            if self._rebound_watch_remaining_s > 0.0:
                self._rebound_watch_remaining_s = max(0.0, self._rebound_watch_remaining_s - dt_s)
                self._rebound_elapsed_since_leave_s += dt_s
                if (
                    patient is not None
                    and patient.missed_frames == 0
                    and self.cfg.bed_roi is not None
                    and patient.bed_overlap < self.cfg.bed_exit_overlap
                    and patient.fall_state == "NORMAL"
                ):
                    self._rebound_bed_exit_seen = True
                    if patient.posture == "STANDING" or patient.speed_px_s >= 5.0:
                        self._rebound_walk_s += credit_dt

                if (
                    self.cfg.disability_level == "severe_bedridden"
                    and fall_confirmed_total == 0
                    and self._rebound_bed_exit_seen
                    and self._rebound_walk_s >= self.cfg.assess_rebound_walk_s
                    and not self.staged_assessment_detected
                ):
                    self.staged_assessment_detected = True
                    self.staged_assessment_detail = (
                        f"评估/访客离开仅 {self._rebound_elapsed_since_leave_s:.1f}s 后，"
                        f"卧床对象即自主离床并直立活动 {self._rebound_walk_s:.1f}s（疑似现场演戏装失能）"
                    )
                    if not self._staged_alerted:
                        self._staged_alerted = True
                        emit_fn(
                            category="fake_assessment",
                            event_type="FAKE_ASSESSMENT_STAGED",
                            severity="critical",
                            title="⚠ 疑似假评估（评估后瞬间自主下床活动）",
                            detail=self.staged_assessment_detail,
                            track_id=patient.track_id if patient else None,
                            metrics={
                                "elapsed_after_leave_s": round(self._rebound_elapsed_since_leave_s, 1),
                                "rebound_walk_s": round(self._rebound_walk_s, 1),
                            },
                        )

        # ------------------------------------------------------------------
        # Pillar 3: 反假服务 (Anti-Fake-Service) — Explicit or Auto Care Visit
        # ------------------------------------------------------------------
        if self.service_session.active and self.service_session.manual:
            self._accum_session(
                self.service_session,
                n_people,
                bedside_active,
                patient_in_bed_now,
                caregiver_speed,
                dt_s,
                patient_responding=patient_responding,
            )
            self._evaluate_service_verdict(final=False, emit_fn=emit_fn)
        else:
            # Auto-detect caregiver visit episodes when no manual work order is open.
            # Debounce entry (2.0s continuous >=2 persons) so transient split flickers don't spam alerts.
            if n_people >= 2:
                if not self._auto_visit_active:
                    self._auto_visit_pending_s += dt_s
                    if self._auto_visit_pending_s >= 2.0:
                        self._auto_visit_active = True
                        self._auto_visit_gap_s = 0.0
                        self.service_session = _OrderSession(
                            kind="service",
                            active=True,
                            manual=False,
                            started_at_s=max(0.0, self.clock_s - self._auto_visit_pending_s),
                            total_s=self._auto_visit_pending_s,
                            multi_person_s=self._auto_visit_pending_s,
                            bedside_interaction_s=self._auto_visit_pending_s if bedside_active else 0.0,
                            max_persons=n_people,
                            segment_samples=[(self._auto_visit_pending_s, self._auto_visit_pending_s, self._auto_visit_pending_s if bedside_active else 0.0)],
                            verdict="IN_PROGRESS",
                            verdict_label="检测到多人入场·服务核验中",
                        )
                        self._service_final_alerted = False
                        emit_fn(
                            category="fake_service",
                            event_type="CAREGIVER_VISIT_START",
                            severity="info",
                            title="检测到护理员/多人入场",
                            detail=f"房间持续出现 {n_people} 人共现，自动开启护理履约计时核验",
                            metrics={"person_count": n_people},
                        )
                else:
                    self._auto_visit_gap_s = 0.0
                    self._accum_session(
                        self.service_session,
                        n_people,
                        bedside_active,
                        patient_in_bed_now,
                        caregiver_speed,
                        dt_s,
                        patient_responding=patient_responding,
                    )
                    self._evaluate_service_verdict(final=False, emit_fn=emit_fn)
            else:
                self._auto_visit_pending_s = 0.0
                if self._auto_visit_active:
                    self._auto_visit_gap_s += dt_s
                    self._accum_session(
                        self.service_session,
                        n_people,
                        False,
                        patient_in_bed_now,
                        0.0,
                        dt_s,
                        patient_responding=False,
                    )
                    # Close auto-visit after configurable single-person / empty-room gap
                    gap_close_s = max(2.0, float(self.cfg.service_auto_gap_close_s))
                    if self._auto_visit_gap_s >= gap_close_s:
                        self._trim_auto_visit_trailing_gap()
                        self._auto_visit_active = False
                        self._auto_visit_gap_s = 0.0
                        self.service_session.active = False
                        self.service_session.ended_at_s = self.clock_s
                        self._evaluate_service_verdict(final=True, emit_fn=emit_fn)
                        self._record_completed_auto_service()

        return self.summary(bed_summary=bed_summary)

    @staticmethod
    def _accum_session(
        sess: _OrderSession,
        n_people: int,
        bedside_active: bool,
        patient_in_bed: bool,
        caregiver_speed: float,
        dt_s: float,
        *,
        patient_responding: bool = False,
    ) -> None:
        sess.total_s += dt_s
        if n_people > sess.max_persons:
            sess.max_persons = n_people
        multi_dt = dt_s if n_people >= 2 else 0.0
        bedside_dt = dt_s if (n_people >= 2 and bedside_active) else 0.0
        if n_people >= 2:
            sess.multi_person_s += dt_s
            if bedside_active:
                sess.bedside_interaction_s += dt_s
                if patient_responding:
                    sess.patient_response_s += dt_s
            if patient_in_bed:
                sess.patient_in_bed_co_s += dt_s
            sess.caregiver_motion_sum += caregiver_speed
            sess.caregiver_motion_samples += 1
        elif n_people == 1:
            sess.single_person_s += dt_s
        else:
            sess.empty_s += dt_s

        # Aggregate into ~1.0s coarse buckets (keeps memory tiny even over 2-hour care visits)
        if sess.segment_samples and (sess.total_s - sess.segment_samples[-1][0]) < 1.0:
            t0, m0, b0 = sess.segment_samples[-1]
            sess.segment_samples[-1] = (t0, m0 + multi_dt, b0 + bedside_dt)
        else:
            sess.segment_samples.append((sess.total_s, multi_dt, bedside_dt))

    def _evaluate_fake_disability(
        self,
        bed_summary: dict[str, Any],
        emit_fn,
        *,
        fall_confirmed_total: int = 0,
    ) -> None:
        lvl = self.cfg.disability_level
        exits = int(bed_summary.get("autonomous_bed_exit_count", 0))
        leaves = int(bed_summary.get("self_exit_room_leave_count", 0))
        bed_pct = float(bed_summary.get("bed_occupancy_pct", 0.0))
        bed_cal = bool(bed_summary.get("bed_calibrated", False))

        # ADL Mobility Index (0..100): objective physical mobility score
        walk_term = min(40.0, (self.autonomous_upright_s / max(1.0, self.cfg.fake_disability_walk_s)) * 32.0)
        speed_term = min(25.0, (self.peak_autonomous_speed_px_s / max(1.0, self.cfg.fake_disability_speed_px_s)) * 18.0)
        exit_term = min(20.0, exits * 12.0 + leaves * 15.0)
        area_term = min(15.0, (len(self._visited_grid) / 14.0) * 15.0)
        adl_score = int(round(min(100.0, walk_term + speed_term + exit_term + area_term)))
        self.fake_disability_score = adl_score

        # Safety/clinical guard: if a real fall occurred, do NOT mislabel a struggling patient as fake disability!
        if fall_confirmed_total > 0:
            self.fake_disability_verdict = "NORMAL_CONSISTENT"
            self.fake_disability_reasons = ["检测到真实跌倒事件，自动豁免假失能判定（高危失能需重点照护）"]
            return

        reasons: list[str] = []
        verdict = "NORMAL_CONSISTENT"

        if lvl == "severe_bedridden":
            if exits >= self.cfg.fake_disability_bed_exit_limit:
                reasons.append(f"无陪护自主离床 {exits} 次")
            if leaves >= 1:
                reasons.append(f"自主离床后独自离开房间 {leaves} 次")
            if self.autonomous_upright_s >= self.cfg.fake_disability_walk_s:
                reasons.append(f"单人直立/行走累计 {self.autonomous_upright_s:.1f}s（峰值移速 {self.peak_autonomous_speed_px_s:.1f} px/s）")
            if bed_cal and self.monitored_s >= 25.0 and bed_pct < self.cfg.fake_disability_min_bed_pct and self.autonomous_upright_s >= 3.5:
                reasons.append(f"在床率仅 {bed_pct:.1f}%（低于重度卧床基线 {self.cfg.fake_disability_min_bed_pct:.0f}%）")

            if (
                self.autonomous_upright_s >= self.cfg.fake_disability_walk_s
                or leaves >= 1
                or (exits >= self.cfg.fake_disability_bed_exit_limit and self.autonomous_upright_s >= self.cfg.fake_disability_walk_s * 0.8)
            ):
                verdict = "SUSPECT_FAKE_DISABILITY"
            elif exits >= 1 or self.autonomous_upright_s >= 3.5 or adl_score >= 42:
                verdict = "WATCH_BORDERLINE"

        elif lvl == "moderate":
            if self.autonomous_upright_s >= self.cfg.fake_disability_walk_s * 2.5 and self.peak_autonomous_speed_px_s >= self.cfg.fake_disability_speed_px_s * 1.25:
                verdict = "SUSPECT_FAKE_DISABILITY"
                reasons.append(f"中度失能但持续自主高速行走 {self.autonomous_upright_s:.1f}s（峰值 {self.peak_autonomous_speed_px_s:.1f} px/s）")
            elif adl_score >= 65:
                verdict = "WATCH_BORDERLINE"
                reasons.append(f"日常自主机动指数偏高（{adl_score}/100），建议复核失能等级")
        else:
            # Mild disability allows independent indoor locomotion
            verdict = "NORMAL_CONSISTENT"

        self.fake_disability_verdict = verdict
        self.fake_disability_reasons = reasons

        if verdict == "SUSPECT_FAKE_DISABILITY" and not self._fake_disability_alerted:
            self._fake_disability_alerted = True
            emit_fn(
                category="fake_disability",
                event_type="FAKE_DISABILITY_RISK",
                severity="critical",
                title="⚠ 疑似假失能（日常自主行动能力远超申报等级）",
                detail="；".join(reasons) if reasons else f"自主机动指数 {adl_score}/100 与申报等级({lvl})显著不符",
                metrics={
                    "disability_level": lvl,
                    "adl_mobility_index": adl_score,
                    "autonomous_upright_s": round(self.autonomous_upright_s, 1),
                    "autonomous_bed_exits": exits,
                    "peak_speed_px_s": round(self.peak_autonomous_speed_px_s, 1),
                },
            )

    def _evaluate_service_verdict(self, *, final: bool, emit_fn=None) -> None:
        s = self.service_session
        ratio = (s.bedside_interaction_s / s.multi_person_s) if s.multi_person_s > 0.2 else 0.0
        reasons: list[str] = []

        if not final:
            if s.multi_person_s >= self.cfg.service_min_duration_s and ratio >= self.cfg.service_min_bedside_ratio:
                s.verdict = "VERIFIED_GENUINE"
                s.verdict_label = "核验达标·真实床边护理"
                reasons.append(f"多人共现 {s.multi_person_s:.1f}s，床边有效照护 {s.bedside_interaction_s:.1f}s ({ratio*100:.0f}%)")
            elif s.manual and s.total_s >= max(10.0, self.cfg.service_min_duration_s * 0.6) and s.multi_person_s < 2.0:
                s.verdict = "SUSPECT_FAKE_SERVICE_NO_CAREGIVER"
                s.verdict_label = "疑似假服务·单人/无人空跑"
                reasons.append(f"工单运行 {s.total_s:.1f}s 但未检测到护理员入场共现（多人共现 {s.multi_person_s:.1f}s）")
            else:
                s.verdict = "IN_PROGRESS"
                s.verdict_label = "护理履约核验中"
            s.reasons = reasons
            return

        # Final audit verdict when visit/order ends
        if s.multi_person_s < 2.0:
            s.verdict = "SUSPECT_FAKE_SERVICE_NO_CAREGIVER"
            s.verdict_label = "疑似假服务·无护理员入户"
            reasons.append(f"全程未检测到 ≥2 人有效共现（仅 {s.multi_person_s:.1f}s），疑似代打卡/未上门")
        elif s.multi_person_s < self.cfg.service_min_duration_s:
            s.verdict = "SUSPECT_FAKE_SERVICE_SHORT_VISIT"
            s.verdict_label = "疑似假服务·快进快出时长不足"
            reasons.append(
                f"有效多人共现仅 {s.multi_person_s:.1f}s（低于标准 {self.cfg.service_min_duration_s:.0f}s），"
                f"床边照护 {s.bedside_interaction_s:.1f}s"
            )
        elif ratio < self.cfg.service_min_bedside_ratio:
            s.verdict = "SUSPECT_FAKE_SERVICE_NO_INTERACTION"
            s.verdict_label = "疑似假服务·在场无床边照护"
            reasons.append(
                f"虽共现 {s.multi_person_s:.1f}s，但床边有效护理仅 {s.bedside_interaction_s:.1f}s"
                f"（占比 {ratio*100:.0f}% < 标准 {self.cfg.service_min_bedside_ratio*100:.0f}%），疑似挂机刷时长"
            )
        else:
            s.verdict = "VERIFIED_GENUINE"
            s.verdict_label = "核验通过·真实有效护理"
            reasons.append(
                f"多人共现 {s.multi_person_s:.1f}s，床边有效护理 {s.bedside_interaction_s:.1f}s（占比 {ratio*100:.0f}%）"
            )

        s.reasons = reasons
        if emit_fn and not self._service_final_alerted:
            self._service_final_alerted = True
            is_ok = s.verdict == "VERIFIED_GENUINE"
            emit_fn(
                category="fake_service",
                event_type=s.verdict,
                severity="ok" if is_ok else "critical",
                title=f"护理核验结论：{s.verdict_label}",
                detail="；".join(reasons),
                metrics={
                    "multi_person_s": round(s.multi_person_s, 1),
                    "bedside_care_s": round(s.bedside_interaction_s, 1),
                    "bedside_ratio_pct": round(ratio * 100.0, 1),
                },
            )

    def _evaluate_assessment_verdict(self, *, final: bool, emit_fn=None) -> None:
        s = self.assessment_session
        ratio = (s.bedside_interaction_s / s.multi_person_s) if s.multi_person_s > 0.2 else 0.0
        reasons: list[str] = []

        if self.staged_assessment_detected:
            s.verdict = "SUSPECT_FAKE_ASSESSMENT_STAGED"
            s.verdict_label = "疑似假评估·评估后瞬间自主活动"
            s.reasons = [self.staged_assessment_detail]
            return

        if not final:
            if s.multi_person_s >= self.cfg.assess_min_duration_s and ratio >= self.cfg.assess_min_exam_ratio:
                s.verdict = "VERIFIED_ASSESSMENT"
                s.verdict_label = "评估过程达标"
                reasons.append(f"现场多人在场 {s.multi_person_s:.1f}s，近身查体 {s.bedside_interaction_s:.1f}s")
            else:
                s.verdict = "IN_PROGRESS"
                s.verdict_label = "失能评估核验中"
            s.reasons = reasons
            return

        if s.multi_person_s < 2.0:
            s.verdict = "SUSPECT_FAKE_ASSESSMENT_NO_ASSESSOR"
            s.verdict_label = "疑似假评估·无评估员到场"
            reasons.append(f"评估工单全程无多人在场（共现仅 {s.multi_person_s:.1f}s），疑似远程虚评")
        elif s.multi_person_s < self.cfg.assess_min_duration_s:
            s.verdict = "SUSPECT_FAKE_ASSESSMENT_RUSHED"
            s.verdict_label = "疑似假评估·走过场秒评"
            reasons.append(f"现场评估仅 {s.multi_person_s:.1f}s（低于最低标准 {self.cfg.assess_min_duration_s:.0f}s）")
        elif ratio < self.cfg.assess_min_exam_ratio:
            s.verdict = "SUSPECT_FAKE_ASSESSMENT_NO_EXAM"
            s.verdict_label = "疑似假评估·未近身查体"
            reasons.append(f"近身床边查体仅 {s.bedside_interaction_s:.1f}s（占比 {ratio*100:.0f}% < {self.cfg.assess_min_exam_ratio*100:.0f}%）")
        else:
            s.verdict = "VERIFIED_ASSESSMENT"
            s.verdict_label = "评估过程合规（持续监测反差中）"
            reasons.append(f"现场评估 {s.multi_person_s:.1f}s，近身查体 {s.bedside_interaction_s:.1f}s（{ratio*100:.0f}%）")

        s.reasons = reasons
        if emit_fn and not self._assess_final_alerted:
            self._assess_final_alerted = True
            is_ok = s.verdict == "VERIFIED_ASSESSMENT"
            emit_fn(
                category="fake_assessment",
                event_type=s.verdict,
                severity="ok" if is_ok else "critical",
                title=f"评估核验结论：{s.verdict_label}",
                detail="；".join(reasons),
                metrics={
                    "multi_person_s": round(s.multi_person_s, 1),
                    "bedside_exam_s": round(s.bedside_interaction_s, 1),
                    "exam_ratio_pct": round(ratio * 100.0, 1),
                },
            )

    @staticmethod
    def _quartile_coverage(sess: _OrderSession) -> dict[str, Any]:
        """Split a care/assessment session into 4 equal time quarters to detect 'front-loaded photo-op + idle'."""
        if sess.total_s < 4.0 or not sess.segment_samples:
            return {"active_quarters": 0, "bedside_quarters": 0, "quarters_bedside_s": [0.0, 0.0, 0.0, 0.0]}
        q_dur = sess.total_s / 4.0
        q_multi = [0.0, 0.0, 0.0, 0.0]
        q_bed = [0.0, 0.0, 0.0, 0.0]
        for rel_t, m_dt, b_dt in sess.segment_samples:
            qi = min(3, max(0, int(rel_t / max(1e-6, q_dur))))
            q_multi[qi] += m_dt
            q_bed[qi] += b_dt
        min_q = max(0.5, q_dur * 0.12)
        return {
            "active_quarters": sum(1 for v in q_multi if v >= min_q),
            "bedside_quarters": sum(1 for v in q_bed if v >= max(0.4, q_dur * 0.08)),
            "quarters_bedside_s": [round(v, 1) for v in q_bed],
        }

    def _service_summary(self) -> dict[str, Any]:
        s = self.service_session
        ratio = (s.bedside_interaction_s / s.multi_person_s) if s.multi_person_s > 0.2 else 0.0
        avg_motion = (s.caregiver_motion_sum / s.caregiver_motion_samples) if s.caregiver_motion_samples > 0 else 0.0
        qcov = self._quartile_coverage(s)
        return {
            "active": s.active,
            "manual": s.manual,
            "verdict": s.verdict,
            "verdict_label": s.verdict_label,
            "reasons": list(s.reasons),
            "session_s": round(s.total_s, 1),
            "multi_person_s": round(s.multi_person_s, 1),
            "single_person_s": round(s.single_person_s, 1),
            "bedside_care_s": round(s.bedside_interaction_s, 1),
            "bedside_ratio_pct": round(ratio * 100.0, 1),
            "patient_response_s": round(s.patient_response_s, 1),
            "caregiver_avg_speed": round(avg_motion, 1),
            "max_persons": s.max_persons,
            "active_quarters": qcov["active_quarters"],
            "bedside_quarters": qcov["bedside_quarters"],
            "quarters_bedside_s": qcov["quarters_bedside_s"],
            "min_duration_req_s": self.cfg.service_min_duration_s,
            "min_bedside_ratio_pct": round(self.cfg.service_min_bedside_ratio * 100.0, 0),
        }

    def _assessment_summary(self) -> dict[str, Any]:
        s = self.assessment_session
        ratio = (s.bedside_interaction_s / s.multi_person_s) if s.multi_person_s > 0.2 else 0.0
        verdict = "SUSPECT_FAKE_ASSESSMENT_STAGED" if self.staged_assessment_detected else s.verdict
        label = (
            "疑似假评估·现场演戏装失能"
            if self.staged_assessment_detected
            else s.verdict_label
        )
        reasons = [self.staged_assessment_detail] if self.staged_assessment_detected else list(s.reasons)
        return {
            "active": s.active,
            "verdict": verdict,
            "verdict_label": label,
            "reasons": reasons,
            "staged_rebound_detected": self.staged_assessment_detected,
            "rebound_watch_remaining_s": round(self._rebound_watch_remaining_s, 1),
            "rebound_walk_s": round(self._rebound_walk_s, 1),
            "session_s": round(s.total_s, 1),
            "multi_person_s": round(s.multi_person_s, 1),
            "bedside_exam_s": round(s.bedside_interaction_s, 1),
            "exam_ratio_pct": round(ratio * 100.0, 1),
            "min_duration_req_s": self.cfg.assess_min_duration_s,
        }

    def summary(self, bed_summary: dict[str, Any] | None) -> dict[str, Any]:
        fd_labels = {
            "NORMAL_CONSISTENT": "失能表现吻合",
            "WATCH_BORDERLINE": "活动偏强·建议复评",
            "SUSPECT_FAKE_DISABILITY": "疑似假失能（行动超标）",
        }
        # In auto mode (no manual work order open and no active visit currently running),
        # keep the primary (longest multi-person) completed care visit visible so a brief
        # trailing doorway glance does not overwrite an earlier genuine 30-min care session.
        cur_service = self._service_summary()
        if (
            not self.service_session.manual
            and not self.service_session.active
            and self._best_auto_service_summary is not None
            and float(self._best_auto_service_summary.get("multi_person_s", 0.0))
            > float(cur_service.get("multi_person_s", 0.0))
        ):
            cur_service = dict(self._best_auto_service_summary)
        return {
            "monitored_s": round(self.monitored_s, 1),
            "max_concurrent_persons": self.max_concurrent_persons,
            "total_multi_person_s": round(self.total_multi_person_s, 1),
            "total_bedside_care_s": round(self.total_bedside_care_s, 1),
            "fake_disability": {
                "disability_level": self.cfg.disability_level,
                "verdict": self.fake_disability_verdict,
                "verdict_label": fd_labels.get(self.fake_disability_verdict, self.fake_disability_verdict),
                "adl_mobility_index": self.fake_disability_score,
                "autonomous_upright_s": round(self.autonomous_upright_s, 1),
                "bed_linked_upright_s": round(self.bed_linked_upright_s, 1),
                "unlinked_solo_upright_s": round(self.unlinked_solo_upright_s, 1),
                "autonomous_off_bed_s": round(self.autonomous_off_bed_s, 1),
                "autonomous_distance_px": round(self.autonomous_distance_px, 0),
                "peak_autonomous_speed_px_s": round(self.peak_autonomous_speed_px_s, 1),
                "spatial_cells_covered": len(self._visited_grid),
                "reasons": list(self.fake_disability_reasons),
            },
            "fake_assessment": self._assessment_summary(),
            "fake_service": cur_service,
            "completed_service_count": len(self.completed_service_audits),
            "completed_assessment_count": len(self.completed_assessment_audits),
        }
